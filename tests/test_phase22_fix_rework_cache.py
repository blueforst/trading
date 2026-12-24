"""阶段二十二-FIX 返工批 4 · 11（千 U 执行与缓存）：按折完成标记绑定行号 / 主预测 / 并行选轮对照预测 / 逐折训练登记，读写同一套校验。

反例（研发团队复验清单 11）：格式 2 的标记只给行号做了哈希——主预测换成别的同样长度的有限数组、打乱顺序、整体缩放，``load``
照常命中（"有限的、等长的" 就算数）；``load_alt`` 更只看长度与有限性，主预测被换过、行号被改过的标记也照样交出对照预测；
逐折训练登记（最佳轮、拟合行数）没有任何校验；写入也不校验，不合法的标记可以先落盘、下一次启动才报错。

修复（格式 3）：元数据另记主预测 / 对照预测 / 逐折训练登记三样内容的哈希，文件里另存的输入指纹也要与元数据一致；写入前与读回时
走同一个 ``fold_marker_problems``，``load`` 与 ``load_alt`` 只有一个读口 ``_validated``。旧格式 2 的标记不是损坏、不报错——移到
``legacy_unknown/`` 保留、不再续用。``--reuse-preds`` 冻结预测后以改过的执行参数重放的合法路径不受影响（它不读折缓存；
折缓存自己遇到改过的执行参数是指纹不同 → ``stale/``，绝不静默命中）。合成面板与测试设施沿用 tests/test_phase22_fix_fold_cache.py。
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import test_phase10_ai_r15 as T10
import test_phase22_fix_fold_cache as FC
from src.indep_ai import pipeline as ai

Template = tuple[ai.AiParams, Path, dict[str, Any]]


@pytest.fixture(scope="module")
def tree_world() -> ai.World:
    return FC._world(FC.TREE)


@pytest.fixture(scope="module")
def template(tree_world: ai.World, tmp_path_factory: pytest.TempPathFactory) -> Template:
    """落过一套完整格式 3 标记的运行目录（只训练一次），后面的用例各自拷一份来改。"""
    params = FC._params(FC.TREE)
    root = tmp_path_factory.mktemp("rework_fold_cache")
    return params, root, ai.seed_predictions(tree_world, params, 42, con=FC.Recorder(), out_dir=root)


def _armed(root: Path, world: ai.World, params: ai.AiParams) -> tuple[ai.FoldCache, np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    """带并行选轮对照预测的一份标记（第 0 折）：返回 (缓存, 行号, 主预测, 训练登记, 对照预测)。"""
    cache = FC._cache(root, world, params)
    rows, pred, row = cache.load(42, 0)
    alt = np.linspace(-0.01, 0.01, rows.size)
    cache.store(42, 0, rows, pred, row, pred_alt=alt)
    return cache, rows, pred, row, alt


# ======================================================================================
# 一、绑定：三样内容的哈希进元数据；读回逐位相同
# ======================================================================================
def test_markers_bind_the_main_and_alternate_predictions_and_the_training_registry_by_hash(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    params, root = FC._copy(template, tmp_path)
    cache, rows, pred, row, alt = _armed(root, tree_world, params)
    assert ai.FOLD_CACHE_FORMAT == 3 and ai.RETIRED_FORMATS == (2,)
    meta = json.loads(str(cache._read(42, 0)["meta"]))
    assert meta["pred_hash"] == ai._float_digest(pred) and meta["alt_hash"] == ai._float_digest(alt) and meta["row_hash"] == ai._text_digest(str(cache._read(42, 0)["row"]))
    assert meta["has_alt"] is True and meta["rows_hash"] == ai._rows_digest(rows) and str(cache._read(42, 0)["fingerprint"]) == cache.fingerprint
    back_rows, back_pred, back_row = cache.load(42, 0)
    assert np.array_equal(back_rows, rows) and np.array_equal(back_pred, pred) and back_row == row and np.array_equal(cache.load_alt(42, 0), alt)
    assert np.array_equal(pred.astype(np.float64), pred) and ai._float_digest(pred[::-1]) != meta["pred_hash"]  # 顺序一变哈希就变
    plain = FC._cache(FC._copy(template, tmp_path / "plain")[1], tree_world, params)  # 没有对照预测的标记：对照预测的哈希是 None
    assert json.loads(str(plain._read(42, 0)["meta"]))["alt_hash"] is None and plain.load_alt(42, 0) is None


# ======================================================================================
# 二、失败优先：换成别的有限数组 / 打乱顺序 / 缩放 / 改登记 / 改另存的指纹——两个读取口都拒绝
# ======================================================================================
CONTENT_TAMPERING: dict[str, tuple[str, Any]] = {
    "replaced_pred": ("主预测被改过", lambda p: p.update(pred=np.full_like(p["pred"], 1e-3))),  # 换成同样长度的别的有限数组
    "reordered_pred": ("主预测被改过", lambda p: p.update(pred=p["pred"][::-1])),  # 有限值、等长、只是顺序被打乱（finite_reordering）
    "scaled_pred": ("主预测被改过", lambda p: p.update(pred=p["pred"] * 1.01)),
    "replaced_alt": ("并行选轮对照预测被改过", lambda p: p.update(pred_alt=np.zeros_like(p["pred_alt"]))),
    "reordered_alt": ("并行选轮对照预测被改过", lambda p: p.update(pred_alt=p["pred_alt"][::-1])),
    "stored_fingerprint": ("另存的输入指纹", lambda p: p.update(fingerprint=np.array("0" * 32))),
    "row_best_epoch": ("逐折训练登记被改过", lambda p: p.update(row=np.array(json.dumps({**json.loads(str(p["row"])), "best_epoch": 999})))),
    "row_n_fit": ("逐折训练登记被改过", lambda p: p.update(row=np.array(json.dumps({**json.loads(str(p["row"])), "n_fit": 7})))),
}


@pytest.mark.parametrize("defect", sorted(CONTENT_TAMPERING))
def test_tampered_content_is_refused_by_both_readers(tree_world: ai.World, template: Template, tmp_path: Path, defect: str) -> None:
    message, change = CONTENT_TAMPERING[defect]
    params, root = FC._copy(template, tmp_path)
    cache, *_ = _armed(root, tree_world, params)
    before = cache.path(42, 0).read_bytes()
    FC._rewrite(cache.path(42, 0), change)
    for reader in (lambda: cache.load(42, 0), lambda: cache.load_alt(42, 0)):
        with pytest.raises(ValueError, match=message) as refused:
            reader()
        assert "拒绝续用" in str(refused.value)
    assert cache.path(42, 0).read_bytes() != before and cache.path(42, 0).exists()  # 拒绝时不改动文件（由人移走）


def test_load_alt_no_longer_reads_a_marker_whose_rows_or_main_predictions_were_swapped(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    """返工前的 ``load_alt`` 只看对照预测的长度与有限性：行号被打乱、主预测被换过的标记照样交出对照预测。"""
    params, root = FC._copy(template, tmp_path)
    cache, *_ = _armed(root, tree_world, params)
    FC._rewrite(cache.path(42, 0), lambda p: p.update(rows=p["rows"][::-1]))
    with pytest.raises(ValueError, match="行号的长度或哈希"):
        cache.load_alt(42, 0)
    assert cache.retired == []  # 被改过的标记是拒绝，不是移走


# ======================================================================================
# 三、旧格式 2：不报错、单独保留、不再续用
# ======================================================================================
def test_a_format_2_marker_is_kept_apart_and_never_continued(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    params, root, first = template
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    folds = len(tree_world.folds)
    cache = FC._cache(tmp_path, tree_world, params)
    path = cache.path(42, 0)

    def to_format_2(payload: dict[str, Any]) -> None:  # 返工之前的格式：元数据里没有三样内容的哈希
        meta = {key: value for key, value in FC._meta(payload).items() if key not in ("pred_hash", "alt_hash", "row_hash")}
        FC._set_meta(payload, {**meta, "format": 2})

    FC._rewrite(path, to_format_2)
    console = FC.Recorder()
    again = ai.seed_predictions(tree_world, params, 42, con=console, out_dir=tmp_path)
    assert again["fold_cache"] == {
        "format": 3, "fingerprint": ai.world_fingerprint(tree_world, params, (False, False)), "hits": folds - 1, "trained": 1,
        "retired": [f"{path.name} → {ai.LEGACY_CACHE_DIR}/{path.name}：旧格式 2 的标记（没有主预测 / 对照预测 / 逐折训练登记的哈希，无法核验内容没被换过）"],
    }
    assert (cache.folder / ai.LEGACY_CACHE_DIR / path.name).exists() and not (cache.folder / ai.STALE_CACHE_DIR).exists()
    assert sum("不再续用" in line for line in console.lines) == 1 and np.array_equal(again["pred"], first["pred"])  # 重训与首次逐位相同
    assert FC._meta(cache._read(42, 0))["format"] == 3  # 新写出的标记带内容哈希


def test_an_unknown_format_is_still_refused_outright(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    params, root = FC._copy(template, tmp_path)
    cache = FC._cache(root, tree_world, params)
    FC._rewrite(cache.path(42, 0), lambda p: FC._set_meta(p, {**FC._meta(p), "format": 4}))
    with pytest.raises(ValueError, match="格式版本 4"):
        cache.load(42, 0)
    assert cache.retired == [] and cache.path(42, 0).exists()


# ======================================================================================
# 四、写入前校验：不合法的标记根本不落盘
# ======================================================================================
def test_store_refuses_to_write_an_untrusted_marker(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    params, root = FC._copy(template, tmp_path)
    cache = FC._cache(root, tree_world, params)
    rows, pred, row = cache.load(42, 0)
    (tmp_path / ai.FOLD_CACHE_DIR / "seed7_fold00.npz").unlink(missing_ok=True)
    for bad_rows, bad_pred, message in (
        (rows, np.full(rows.size, np.nan), "预测不全是有限的 float64"),
        (rows, pred[:-1], "预测长度"),
        (rows + 1, pred, "行号与当前样本表这一折的测试段不一致"),
        (rows[::-1], pred, "行号与当前样本表这一折的测试段不一致"),
    ):
        with pytest.raises(ValueError, match="写入前校验不通过") as refused:
            cache.store(7, 0, bad_rows, bad_pred, row)
        assert message in str(refused.value)
    assert not cache.path(7, 0).exists() and not list(cache.folder.glob("*.writing*")) and cache.load(7, 0) is None  # 没有落盘、没有半截的临时文件
    cache.store(7, 0, rows, pred, row)
    assert cache.load(7, 0) is not None  # 同样的内容原样写入就通过
    blind = ai.FoldCache(folder=tmp_path / "blind", fingerprint="f")  # 直接构造、没有当前样本表：只剩文件内自洽校验
    with pytest.raises(ValueError, match="预测长度"):
        blind.store(7, 0, rows, pred[:-1], row)
    blind.store(7, 0, rows + 1, pred, row)  # 行号对不对当前样本表无从核对，但存下来的哈希与行号逐位对应
    assert np.array_equal(blind.load(7, 0)[0], rows + 1)


# ======================================================================================
# 五、冻结预测后以改过的执行参数重放：合法路径照常；折缓存绝不静默命中
# ======================================================================================
def _frozen_source(params: ai.AiParams, tree_world: ai.World, out: dict[str, Any], folder: Path) -> Path:
    """按 save_outputs 的口径把一份种子级预测写成 ``predictions_seed42.parquet`` + 最小汇总 + 配置快照。"""
    folder.mkdir(parents=True, exist_ok=True)
    table = tree_world.table
    rows = out["rows"]
    pl.DataFrame({
        "timestamp": pl.Series([table.start + int(hour) * ai.HOUR for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
        "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": out["fold_ids"], "y_true": table.y[rows],
        "y_hat": out["pred"], "sigma_day": table.sigma_day[rows],
    }).write_parquet(folder / "predictions_seed42.parquet")
    (folder / "summary.json").write_text(json.dumps({"smoke": True, "run_id": "unit_cache", "created_at": None, "runs": {"42": {"training": {"folds": out["training"]}}}}), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(ai.snapshot(FC._cfg(FC.TREE), params), encoding="utf-8")
    return folder


def test_hits_and_a_frozen_replay_read_the_same_rows_and_predictions(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    """命中标记读回的行号 / 预测与 ``--reuse-preds`` 按当前样本表算出的测试段逐位相同——两条路径校验的是同一份内容。"""
    params, root, out = template
    cache = FC._cache(root, tree_world, params)
    hit_rows = np.concatenate([cache.load(42, fold)[0] for fold in range(len(tree_world.folds))])
    hit_pred = np.concatenate([cache.load(42, fold)[1] for fold in range(len(tree_world.folds))])
    source = _frozen_source(params, tree_world, out, tmp_path / "frozen")
    single = dataclasses.replace(params, seeds=(42,))  # 模板只训练了 seed 42：重放只核对这一个种子的文件
    reused, info = ai.load_reused_predictions(tree_world, single, source, smoke=True)
    assert np.array_equal(reused[42]["rows"], hit_rows) and np.array_equal(reused[42]["pred"], hit_pred) and reused[42]["training"] == out["training"]
    assert info["mode"] == ai.REUSE_MODE and info["execution_differences"] == {}


def test_frozen_predictions_replay_under_changed_execution_rules_while_the_cache_retires(tree_world: ai.World, template: Template, tmp_path: Path) -> None:
    params, root, out = template
    changed = dataclasses.replace(params, rules=dataclasses.replace(params.rules, entry_thresh=params.rules.entry_thresh + 0.001))
    source = _frozen_source(params, tree_world, out, tmp_path / "frozen")
    reused, info = ai.load_reused_predictions(tree_world, dataclasses.replace(changed, seeds=(42,)), source, smoke=True)  # 合法路径：冻结预测后按改过的执行参数回放
    assert np.array_equal(reused[42]["pred"], out["pred"]) and info["execution_differences"] == {
        "rules.entry_thresh": {"train": params.rules.entry_thresh, "eval": changed.rules.entry_thresh},
    }
    assert ai.world_fingerprint(tree_world, changed, (False, False)) != ai.world_fingerprint(tree_world, params, (False, False))
    moved = FC._cache(FC._copy(template, tmp_path / "cache")[1], tree_world, changed)
    for fold in range(len(tree_world.folds)):
        assert moved.load(42, fold) is None and moved.load_alt(42, fold) is None  # 折缓存：执行参数改过 = 指纹不同，绝不静默命中
    assert len(moved.retired) == len(tree_world.folds) and all("输入指纹不同" in note for note in moved.retired)
    old = ai.world_fingerprint(tree_world, params, (False, False))[:8]
    assert sorted(path.name for path in (moved.folder / ai.STALE_CACHE_DIR).iterdir()) == sorted(f"seed42_fold{fold:02d}.{old}.npz" for fold in range(len(tree_world.folds)))


def test_reuse_config_gate_still_admits_execution_only_changes(tmp_path: Path) -> None:
    """第一道闸（六段逐键核对）不受本轮影响：只改执行参数放行，改训练常数拒绝。"""
    plain = ai.load_params(T10.redirected(FC.AI_DIR / f"{FC.TREE}.yaml", tmp_path))
    source = tmp_path / "source"
    source.mkdir()
    (source / "config_snapshot.yaml").write_text(ai.snapshot(T10.redirected(FC.AI_DIR / f"{FC.TREE}.yaml", tmp_path), plain), encoding="utf-8")
    assert ai.check_reuse_config(plain, source) == tuple(plain.seeds)
    execution_only = ai.load_params(T10.redirected(FC.AI_DIR / f"{FC.TREE}.yaml", tmp_path, trading={"entry_thresh": plain.rules.entry_thresh + 0.001}))
    ai.check_reuse_config(execution_only, source)  # 只改执行参数：放行
    retrained = ai.load_params(T10.redirected(FC.AI_DIR / f"{FC.TREE}.yaml", tmp_path, model={"params": {"learning_rate": 0.05}}))
    with pytest.raises(ValueError, match="--reuse-preds 拒绝"):
        ai.check_reuse_config(retrained, source)  # 改了训练常数 = 另一场训练
