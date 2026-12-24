"""Phase 22-FIX · P0-3 折缓存指纹补全与读取强校验（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：成本感知训练的交易项用基准成本档回放，但按折完成标记的指纹漏了生效基准费率——8 bp 改 15 bp 预测全变，重跑却命中
旧标记；读取又过度依赖文件名，把 seed 42 fold 0 的标记复制成 seed 1042 fold 1 的名字居然能读回。

修复：指纹纳入生效基准费率（只在成本感知训练时计入，其余运行的指纹逐位不变）、训练期生效的执行模块源码与边界版本；标记文件里
持久化元数据（种子、折号、测试段首末决策时点与首末行号、行号哈希与长度、预测长度、并行选轮），读回时逐项强校验并对照当前样本表
这一折的测试段；旧版来源不明的标记与指纹不同的标记单独保留、不静默续接；``--reuse-preds`` 的六段核对纳入交易项权重与训练基准
成本档，登记里显式区分 ``train_config`` 与 ``eval_config``（db03 训练 → db06 复验的合法路径保持）。这里全部用内存合成面板。
"""
from __future__ import annotations

import dataclasses
import functools
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

import test_phase10_ai_r15 as T10
from src.config import REPO_ROOT
from src.indep_ai import pipeline as ai
from src.indep_ai import train_schedule as ts

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
TREE, NET = "p9_ai_b2_lgbm", "p16_c1_fee"  # 带早停的树模型（快）/ 成本感知的多任务 MLP（C1：λ_f = 0.1）


class Recorder:
    """只记录 print 文本的控制台。"""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *items: Any, **_kwargs: Any) -> None:
        self.lines.append(" ".join(str(item) for item in items))


def _cfg(name: str, **changes: Any) -> dict[str, Any]:
    cfg = yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for section, values in changes.items():
        cfg[section].update(values)
    return cfg


def _params(name: str) -> ai.AiParams:
    """冒烟参数，但运行名不以 ``smoke_`` 开头且打开 ``run.fold_cache``：按折完成标记才会启用（与 :func:`ai.seed_predictions` 同一口径）。"""
    return dataclasses.replace(ai.smoke_params(ai.load_params(_cfg(name))), run_id="unit_cache", fold_cache=True)


@functools.lru_cache(maxsize=None)
def _world(name: str) -> ai.World:
    params = _params(name)
    return ai.with_label_horizon(ai.build_world(params, smoke=True), params)


def _cache(root: Path, world: ai.World, params: ai.AiParams) -> ai.FoldCache:
    cache = ai.FoldCache.open(root, world, params, False, False)
    assert cache is not None
    return cache


def _meta(payload: dict[str, Any]) -> dict[str, Any]:
    return json.loads(str(payload["meta"]))


def _set_meta(payload: dict[str, Any], meta: dict[str, Any]) -> None:
    payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))


def _rewrite(path: Path, change: Any) -> None:
    with np.load(path, allow_pickle=False) as data:
        payload = {name: np.array(data[name]) for name in data.files}
    change(payload)
    np.savez(path, **payload)


@pytest.fixture(scope="module")
def tree_world() -> ai.World:
    return _world(TREE)


@pytest.fixture(scope="module")
def template(tree_world: ai.World, tmp_path_factory: pytest.TempPathFactory) -> tuple[ai.AiParams, Path, dict[str, Any]]:
    """落过一套完整标记的运行目录（只训练一次），后面的用例各自拷一份来改。"""
    params = _params(TREE)
    root = tmp_path_factory.mktemp("fold_cache_template")
    out = ai.seed_predictions(tree_world, params, 42, con=Recorder(), out_dir=root)
    return params, root, out


def _copy(template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> tuple[ai.AiParams, Path]:
    params, root, _ = template
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    return params, tmp_path


# ======================================================================================
# 一、文件内元数据：持久化、强校验、对照当前样本表
# ======================================================================================
def test_markers_carry_in_file_metadata_and_resume_bit_identically(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root, first = template
    folds = len(tree_world.folds)
    assert first["fold_cache"] == {
        "format": ai.FOLD_CACHE_FORMAT, "fingerprint": ai.world_fingerprint(tree_world, params, (False, False)), "hits": 0, "trained": folds, "retired": [],
    }
    cache = _cache(root, tree_world, params)
    for fold in range(folds):
        with np.load(cache.path(42, fold), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            assert str(data["fingerprint"]) == cache.fingerprint
        rows = ai.split_indices(tree_world.table, tree_world.codes, fold)[2]
        assert meta["format"] == ai.FOLD_CACHE_FORMAT and meta["seed"] == 42 and meta["fold"] == fold
        assert meta["n_rows"] == rows.size == meta["n_pred"] and meta["rows_hash"] == ai._rows_digest(rows)
        assert (meta["rows_first"], meta["rows_last"]) == (int(rows[0]), int(rows[-1]))
        assert (meta["test_start"], meta["test_end"]) == (tree_world.folds[fold].test_start.isoformat(), tree_world.folds[fold].test_end.isoformat())
        assert meta["has_alt"] is False and meta["alt_selection"] is False
    second = ai.seed_predictions(tree_world, params, 42, con=Recorder(), out_dir=root)
    assert second["fold_cache"] == {**first["fold_cache"], "hits": folds, "trained": 0}  # 同一份配置续跑：全部命中
    assert np.array_equal(second["rows"], first["rows"]) and np.array_equal(second["pred"], first["pred"]) and second["pred"].dtype == np.float64
    assert second["training"] == first["training"]


def test_a_marker_copied_under_another_seed_and_fold_name_is_refused(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    misplaced = cache.path(1042, 1)
    misplaced.write_bytes(cache.path(42, 0).read_bytes())  # 复查单的反例：seed 42 fold 0 的标记顶着 seed 1042 fold 1 的名字
    with pytest.raises(ValueError, match="放错了位置") as refused:
        cache.load(1042, 1)
    assert "seed 1042 fold 1" in str(refused.value) and "seed 42 fold 0" in str(refused.value)
    assert misplaced.exists() and cache.load(42, 0) is not None  # 拒绝时不改动文件（由人移走）；原位置的标记照常可用


TAMPERING: dict[str, tuple[str, Any]] = {
    "nan_pred": ("有限的 float64", lambda p: p["pred"].__setitem__(0, np.nan)),
    "inf_pred": ("有限的 float64", lambda p: p["pred"].__setitem__(0, np.inf)),
    "short_pred": ("预测长度", lambda p: p.update(pred=p["pred"][:-1])),
    "n_pred": ("预测长度", lambda p: _set_meta(p, {**_meta(p), "n_pred": 1})),
    "shuffled_rows": ("行号与当前样本表这一折的测试段不一致", lambda p: p.update(rows=p["rows"][::-1])),
    "truncated_rows": ("行号的长度或哈希", lambda p: p.update(rows=p["rows"][:-1])),
    "wrong_rows_hash": ("行号的长度或哈希", lambda p: _set_meta(p, {**_meta(p), "rows_hash": "0" * 32})),
    "first_row": ("首末行号", lambda p: _set_meta(p, {**_meta(p), "rows_first": -5})),
    "test_window": ("首末决策时点", lambda p: _set_meta(p, {**_meta(p), "test_end": "2000-01-01T00:00:00"})),
    "extra_alt": ("对照预测的有无", lambda p: p.update(pred_alt=np.zeros(int(_meta(p)["n_rows"])))),
    "alt_nan": ("对照预测不是", lambda p: _set_meta(p, {**_meta(p), "has_alt": True}) or p.update(pred_alt=np.full(int(_meta(p)["n_rows"]), np.nan))),
    "wrong_format": ("格式版本", lambda p: _set_meta(p, {**_meta(p), "format": 1})),
    "meta_fold": ("放错了位置", lambda p: _set_meta(p, {**_meta(p), "fold": 7})),
}


@pytest.mark.parametrize("defect", sorted(TAMPERING))
def test_tampered_markers_are_refused(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path, defect: str) -> None:
    message, change = TAMPERING[defect]
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    _rewrite(cache.path(42, 0), change)
    with pytest.raises(ValueError, match=message) as refused:
        cache.load(42, 0)
    assert "拒绝续用" in str(refused.value) and cache.path(42, 0).exists()  # 拒绝时不改动文件


def test_a_self_consistent_marker_whose_rows_belong_to_another_fold_is_refused(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    if len(tree_world.folds) < 2:
        pytest.skip("冒烟世界只有一折")
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    with np.load(cache.path(42, 1), allow_pickle=False) as data:  # 第 1 折的行号与预测，元数据换成第 0 折的名字与测试段时点
        payload = {name: np.array(data[name]) for name in data.files}
    meta = {**json.loads(str(payload["meta"])), "fold": 0}
    meta.update(test_start=tree_world.folds[0].test_start.isoformat(), test_end=tree_world.folds[0].test_end.isoformat())
    _set_meta(payload, meta)
    np.savez(cache.path(42, 0), **payload)
    assert ai.fold_marker_problems(meta, payload["rows"], payload["pred"], None, seed=42, fold=0, fingerprint=cache.fingerprint) == []  # 文件内自洽
    with pytest.raises(ValueError, match="行号与当前样本表这一折的测试段不一致"):
        cache.load(42, 0)  # 但不是当前样本表这一折的测试段


def test_parallel_selection_requires_the_alternate_predictions(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    assert cache.load_alt(42, 0) is None  # 没有对照预测的标记：load_alt 返回 None
    with pytest.raises(ValueError, match="并行选轮"):
        dataclasses.replace(cache, alt_required=True).load(42, 0)  # 并行选轮的运行不能拿它续跑


def test_a_marker_with_alternate_predictions_reads_them_back_bit_identically(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    """带并行选轮对照预测的标记：读回逐位相同；对照预测长度不对 / 不是一维 / 含 NaN 时写入前就被拒绝（阶段二十二-FIX 返工 11：写入前与读回
    同一套校验，不合法的标记根本不落盘，文件里仍是上一份合法的标记；两个读取口读的都是强校验后的同一份内容）。"""
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    rows, pred, row = cache.load(42, 0)
    alt = np.linspace(-0.01, 0.01, rows.size)
    cache.store(42, 0, rows, pred, row, pred_alt=alt)
    assert json.loads(str(cache._read(42, 0)["meta"]))["has_alt"] is True
    assert cache.load(42, 0)[0].shape == rows.shape and np.array_equal(cache.load_alt(42, 0), alt)
    for bad in (alt[:-1], alt.reshape(-1, 1), np.full(rows.size, np.nan)):
        with pytest.raises(ValueError, match="并行选轮对照预测不是"):
            cache.store(42, 0, rows, pred, row, pred_alt=bad)
        assert np.array_equal(cache.load_alt(42, 0), alt) and not list(cache.folder.glob("*.writing*"))  # 没有落盘、没有半截的临时文件


def test_a_corrupt_marker_file_is_refused_not_silently_retrained(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root = _copy(template, tmp_path)
    cache = _cache(root, tree_world, params)
    cache.path(42, 0).write_bytes(b"PK\x03\x04 half written")
    for reader in (lambda: cache.load(42, 0), lambda: cache.load_alt(42, 0)):
        with pytest.raises(ValueError, match="损坏或半截"):
            reader()


# ======================================================================================
# 二、旧标记与指纹不同的标记：单独保留、不静默续接
# ======================================================================================
def test_a_legacy_marker_without_metadata_is_kept_apart_and_never_continued(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root, first = template
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    folds = len(tree_world.folds)
    cache = _cache(tmp_path, tree_world, params)
    path = cache.path(42, 0)
    with np.load(path, allow_pickle=False) as data:  # 旧格式：只有四个键，没有元数据
        np.savez(path, **{name: np.array(data[name]) for name in ("rows", "pred", "row", "fingerprint")})
    console = Recorder()
    again = ai.seed_predictions(tree_world, params, 42, con=console, out_dir=tmp_path)
    assert again["fold_cache"] == {**first["fold_cache"], "hits": folds - 1, "trained": 1, "retired": [
        f"{path.name} → {ai.LEGACY_CACHE_DIR}/{path.name}：旧版来源不明的标记（没有文件内元数据，无法核验种子 / 折号 / 行号）",
    ]}
    assert (cache.folder / ai.LEGACY_CACHE_DIR / path.name).exists() and not (cache.folder / ai.STALE_CACHE_DIR).exists()
    assert "不再续用" in " ".join(console.lines) and sum("不再续用" in line for line in console.lines) == 1
    assert np.array_equal(again["rows"], first["rows"]) and np.array_equal(again["pred"], first["pred"])  # 重训与首次逐位相同
    with np.load(path, allow_pickle=False) as data:  # 新写出的标记带元数据
        assert "meta" in data.files


def test_a_marker_with_another_fingerprint_moves_to_stale_and_the_folds_are_retrained(tree_world: ai.World, template: tuple[ai.AiParams, Path, dict[str, Any]], tmp_path: Path) -> None:
    params, root, _ = template
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    folds = len(tree_world.folds)
    old = _cache(tmp_path, tree_world, params)
    changed = dataclasses.replace(params, window=dataclasses.replace(params.window, table_clip=params.window.table_clip + 1.0))
    console = Recorder()
    out = ai.seed_predictions(tree_world, changed, 42, con=console, out_dir=tmp_path)
    assert out["fold_cache"] == {
        "format": ai.FOLD_CACHE_FORMAT, "fingerprint": ai.world_fingerprint(tree_world, changed, (False, False)), "hits": 0, "trained": folds,
        "retired": [f"seed42_fold{k:02d}.npz → {ai.STALE_CACHE_DIR}/seed42_fold{k:02d}.{old.fingerprint[:8]}.npz：输入指纹不同（标记来自另一个实验或参数改过：{old.fingerprint[:8]} ≠ 本次 {out['fold_cache']['fingerprint'][:8]}）" for k in range(folds)],
    }
    stale = tmp_path / ai.FOLD_CACHE_DIR / ai.STALE_CACHE_DIR
    assert sorted(path.name for path in stale.iterdir()) == sorted(f"seed42_fold{k:02d}.{old.fingerprint[:8]}.npz" for k in range(folds))
    assert not (tmp_path / ai.FOLD_CACHE_DIR / ai.LEGACY_CACHE_DIR).exists()
    for fold in range(folds):  # 旧配置回来读新标记：同样逐折当作指纹不同移走
        assert old.load(42, fold) is None
    assert len(old.retired) == folds and len(list(stale.iterdir())) == 2 * folds


# ======================================================================================
# 三、指纹：生效基准费率、交易项权重、训练期执行模块、边界版本
# ======================================================================================
def test_the_fingerprint_tracks_the_training_base_fee_only_for_cost_aware_runs(tree_world: ai.World) -> None:
    net_world = _world(NET)
    tree, net = _params(TREE), _params(NET)
    assert net.cost_aware is not None and net.cost_aware.lambda_fee > 0 and tree.cost_aware is None

    def refee(params: ai.AiParams) -> ai.AiParams:
        return dataclasses.replace(params, cost=dataclasses.replace(params.cost, fee_one_way=0.0010))

    assert ai.world_fingerprint(tree_world, refee(tree)) == ai.world_fingerprint(tree_world, tree)  # 非成本感知：训练不读成本档，指纹逐位不变
    assert ai.world_fingerprint(net_world, refee(net)) != ai.world_fingerprint(net_world, net)  # 8 bp → 10 bp：旧标记一律作废
    assert ai._training_cost(refee(net)) == {"training_cost": {"base_tag": "0.1000%", **dataclasses.asdict(refee(net).cost.levels["0.1000%"])}}
    assert ai._training_cost(tree) == {} and ai._training_signature(tree) == {"cost_aware": None, "training_cost": None}
    heavier = dataclasses.replace(net, cost_aware=dataclasses.replace(net.cost_aware, lambda_fee=net.cost_aware.lambda_fee + 0.1))
    assert ai.world_fingerprint(net_world, heavier) != ai.world_fingerprint(net_world, net)  # 交易项权重
    reviewed = dataclasses.replace(net, rules=dataclasses.replace(net.rules, order_risk_review=True))
    assert ai._training_execution_modules(reviewed) == ("cost_aware.py", "backtester.py", "order_review.py")
    assert ai._training_execution_modules(net) == ("cost_aware.py", "backtester.py") and ai._training_execution_modules(tree) == ("cost_aware.py", "backtester.py")
    assert ai.world_fingerprint(net_world, reviewed) != ai.world_fingerprint(net_world, net)  # 训练期生效的订单复核：源码计入指纹
    strict = dataclasses.replace(net, train_schedule=ts.TrainSchedule(boundary_version=ts.BOUNDARY_STRICT_V2))
    assert ai.world_fingerprint(net_world, strict) != ai.world_fingerprint(net_world, net)  # 边界版本


def test_a_changed_base_fee_makes_a_cost_aware_marker_stale(tmp_path: Path) -> None:
    """复查单的反例端到端：成本感知运行里把基准费率从 8 bp 改成 10 bp，旧标记不得命中（这里不训练：直接按合法行号写一份标记）。"""
    net_world = _world(NET)
    params = _params(NET)
    cache = _cache(tmp_path, net_world, params)
    rows = ai.split_indices(net_world.table, net_world.codes, 0)[2]
    cache.store(42, 0, rows, np.zeros(rows.size), {"best_epoch": 1})
    assert cache.load(42, 0) is not None and np.array_equal(cache.load(42, 0)[0], rows)
    refee = dataclasses.replace(params, cost=dataclasses.replace(params.cost, fee_one_way=0.0010))
    new = _cache(tmp_path, net_world, refee)
    assert new.load(42, 0) is None and len(new.retired) == 1 and "输入指纹不同" in new.retired[0]
    assert (cache.folder / ai.STALE_CACHE_DIR / f"seed42_fold00.{cache.fingerprint[:8]}.npz").exists()


# ======================================================================================
# 四、--reuse-preds：训练配置逐键核对 + train_config / eval_config
# ======================================================================================
@pytest.mark.slow
def test_reuse_keeps_the_db03_to_db06_path_and_labels_train_versus_eval(tmp_path: Path) -> None:
    cfg = T10.redirected(AI_DIR / f"{TREE}.yaml", tmp_path)
    trained = ai.run_indep_ai(cfg, smoke=True, console=T10.quiet())
    assert "reused_predictions_from" not in trained
    source = tmp_path / "outputs" / str(trained["run_id"])
    # (a) 合法路径：只改执行参数（开仓门槛 20 → 30 bps、死区 0.03 → 0.06），冻结的预测照常复用
    db06 = T10.redirected(AI_DIR / f"{TREE}.yaml", tmp_path / "db06", trading={"entry_thresh": 0.0030, "rebalance_deadband": 0.06})
    replayed = ai.run_indep_ai(db06, smoke=True, console=T10.quiet(), reuse_preds=source)
    info = replayed["reused_predictions_from"]
    assert info["mode"] == ai.REUSE_MODE == "frozen_predictions_replay" and info["config_sections"] == list(ai.REUSE_SECTIONS)
    assert info["execution_differences"] == {
        "rules.entry_thresh": {"train": 0.002, "eval": 0.003}, "rules.rebalance_deadband": {"train": 0.03, "eval": 0.06},
    }
    assert info["train_config"]["model"]["kind"] == "lgbm" and info["train_config"]["cost_aware"] is None and info["train_config"]["training_cost"] is None
    assert info["eval_config"]["rules"]["entry_thresh"] == 0.003 and info["eval_config"]["fee_one_way"] == 0.0008
    saved = json.loads((tmp_path / "db06" / "outputs" / str(replayed["run_id"]) / "summary.json").read_text(encoding="utf-8"))
    assert saved["reused_predictions_from"] == info  # 落盘的汇总同样登记
    # (b) 同一份执行参数回放：差异为空
    same = ai.run_indep_ai(T10.redirected(AI_DIR / f"{TREE}.yaml", tmp_path / "same"), smoke=True, console=T10.quiet(), reuse_preds=source)
    assert same["reused_predictions_from"]["execution_differences"] == {}


def test_reuse_refuses_a_changed_training_base_fee_or_trade_weight(tmp_path: Path) -> None:
    cfg = T10.redirected(AI_DIR / f"{NET}.yaml", tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config_snapshot.yaml").write_text(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))), encoding="utf-8")  # 只读配置快照，不跑训练
    ai.check_reuse_config(ai.load_params(cfg), source)  # 同一份配置：放行
    evaled = T10.redirected(AI_DIR / f"{NET}.yaml", tmp_path, cost={"fee_one_way": 0.0010})
    with pytest.raises(ValueError, match="model.training_cost.base_tag"):
        ai.check_reuse_config(ai.load_params(evaled), source)  # 8 bp 训练的预测不能当成 10 bp 训练的来复用
    heavier = T10.redirected(AI_DIR / f"{NET}.yaml", tmp_path)
    heavier["model"]["params"]["cost_aware"]["lambda_fee"] = 0.3
    with pytest.raises(ValueError, match="model.cost_aware.lambda_fee"):
        ai.check_reuse_config(ai.load_params(heavier), source)  # 交易项权重变了 = 另一场训练
    execution_only = T10.redirected(AI_DIR / f"{NET}.yaml", tmp_path, trading={"entry_thresh": 0.0030})
    ai.check_reuse_config(ai.load_params(execution_only), source)  # 只改执行参数：放行（db03 → db06）
