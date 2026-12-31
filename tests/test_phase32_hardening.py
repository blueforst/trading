"""阶段三十三返工（docs/PHASE33_REWORK_TICKET.md 第二节）· 修订 01 Part B 工程可靠性加固的故障注入用例。

每一项都用真实行为锁死（先在返工前的代码 ``bb4cbc8`` 上取失败签名，再在修后代码上通过）：

* **P0-1** 一次训练指纹锁定：9 个集成成员里注入 1 个不同 ``fold_cache.fingerprint`` / 1 个没有登记 → 集成组装前直接 ``RuntimeError``；
  ``FoldCache.open`` 给了指纹就不现算；``parallel_seeds`` 把主进程的指纹随作业下发；``required_cache_arrays`` 的声明。
* **P0-2** fail-closed：``verify_landed_cell`` 对完成标记 / 汇总 / 报告 / 明细任一字节的篡改拒绝读取；``compare_p33.build_p33_report`` 与
  ``scripts/compare_phase33.py`` 在被篡改的格上拒绝出报告、旧正式报告一个字节不动；``run_phase32_cells.main`` 缺退化核对记录或非
  IDENTICAL 一律退出 2；``run_phase32_fast_fit_record.main`` 在 pkl 没比 / 有差异 / 汇总缺 / 计时种子不全时退出 1 且不落盘。
* **P0-3** 写格单写者互斥：预先占住 ``.lock`` → ``p32_write_cell`` / ``p33_write_cell`` / 公用 ``write_cell`` 立即 ``CellLockBusy``、目标目录不动；
  原子落盘（明细哈希进完成标记、孤儿明细目录挪开保留、渲染失败只留 ``.failed-*`` 现场）；``update_matrix`` 并发写不丢记录、锁被占时
  ``wait=0`` 立即报错。
* **P1-1** 折缓存必检必需数组：``mlp_asym_ls`` 的标记缺 ``squeeze_alt`` / ``squeeze_alt`` 含 NaN / 1.5 / 长度不对 / 不是 float64 → 判 cache miss
  （移到 ``stale/``）；``store`` 缺必需数组拒绝落盘；``ensemble_predictions`` 成员概率不齐直接报错。
* **P1-2** 主键对齐与完整日历：整份文件随机打乱行序 → 预测两两相关与 18 格偏秩相关逐位相同；缺格 / 重键 / 非有限 / 缺键一律报错；
  ``compare_p32._seal_check`` 与 ``compare_p33._seal_check`` 对 ``[]`` / 截断 2 天 / 乱序 / 首部藏 ``2026-06-01`` 全部 ``sealed is False``。
* **P2** 运行器遵循格声明的 ``groups``：``groups=("g2",)`` 跑格只跑、只写 ``g2``，且 ``g2`` 块与已落盘的全组汇总逐位相同（慢用例，真实开发面板）；
  未登记的组名直接报错。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pickle
import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from scripts import compare_phase32 as entry32
from scripts import compare_phase33 as entry33
from scripts import run_phase32_cells as r32
from scripts import run_phase32_fast_fit_record as ffr
from scripts import run_phase33_joint as rj
from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai import pipeline as ai
from src.joint import compare_p32 as cp
from src.joint import compare_p33 as cp33
from tests.p33_synthetic import registered_t2_summary, synthetic_matrix

WINDOW_FULL = {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00", "n_days": 1918, "n_folds": 21}


# ======================================================================================
# 公用：合成格汇总 / 篡改一个字节
# ======================================================================================
def _flip_byte(path: Path, *, needle: bytes | None = None) -> None:
    """把 ``path`` 里的一个字节翻转（``needle`` 给出时只翻它第一次出现之后的那一个字节——例如完成标记里登记的 SHA-256 十六进制位）。"""
    blob = bytearray(path.read_bytes())
    at = blob.find(needle) + len(needle) if needle else len(blob) // 2
    assert needle is None or at >= len(needle), path
    assert at < len(blob) and blob[at] not in (0x0A, 0x0D), path
    blob[at] ^= 0x01
    path.write_bytes(bytes(blob))


def _p32_summary(cell: str = "p32_mlp_asym_dir", track: str = "2") -> dict[str, Any]:
    """能被 ``p32_cell_markdown`` 渲染的最小格汇总。"""
    level = {"metrics": {"sharpe": 1.0, "max_drawdown": -0.10, "ann_return": 0.20}, "turnover_annual": 100.0, "traded_multiple": 120.0, "counts": {"n_fills": 10}}
    return {
        "cell": cell, "track": track, "label": None, "prediction_run": "p32_mlp_asym_ls", "alt": False, "asym_mode": "dir", "sources": {"sides": {}, "groups": {g: {} for g in cp.GROUPS}},
        "rules_source": "configs/indep_ai/p23_blend_base_v2_r1.yaml", "tier": {"entry": 0.003, "exit": 0.0006, "deadband": 0.06}, "switches": {}, "cost": {}, "window": dict(WINDOW_FULL),
        "n_rows": 30, "rules": {"initial_equity": 1000.0}, "groups": {g: {"levels": {"0.0800%": level, "0.1500%": level}, "phases": {}} for g in cp.GROUPS},
        "execution": {}, "execution_watch": {}, "selloff": {}, "identity": False, "capital": 1000.0, "constrained": False, "min_notional": None, "min_notional_strict": False,
        "qty_step": None, "margin_rate": None, "reduce_exempt": None, "groups_evaluated": list(cp.GROUPS),
        "path_switch": {"phase_budget": None, "phase_budget_allow_regime_resize": False, "resize_fraction": 0.5, "regime_scale_mode": "none", "regime_defillama_lag": 1,
                        "selloff_open_fraction": None, "selloff_btc_7d_thresh": None},
        "elapsed_sec": 1.0,
    }


def _p33_summary(cell: str) -> dict[str, Any]:
    """能被 ``p33_cell_markdown`` 渲染的最小格汇总。"""
    level = {"metrics": {"sharpe": 1.0, "max_drawdown": -0.10, "ann_return": 0.20}, "turnover_annual": 100.0, "traded_multiple": 120.0, "counts": {"n_fills": 10}}
    return {
        "cell": cell, "stage": ce.P33_STAGE, "track": "2a", "label": "合成", "prediction_run": ce.P33_BLEND_RUN, "rules_source": ce.P32_RULES_CONFIG, "primary_tag": ce.P33_PRIMARY,
        "tier": {"entry": 0.003, "exit": 0.0006, "deadband": 0.06}, "switches": {}, "cost": {}, "window": dict(WINDOW_FULL), "rules": {"initial_equity": 1000.0},
        "groups": {g: {"levels": {tag: level for tag in ce.P33_TIERS}, "phases": {}, "rank_ic": 0.01} for g in cp.GROUPS}, "constrained": {}, "rank_ic": {}, "orth": {},
        "path_switch": {"resize_fraction": 0.5}, "gate": None, "control_of": None, "n_rows": 30, "sources": {}, "elapsed_sec": 1.0,
    }


def _details() -> dict[str, pl.DataFrame]:
    return {"fills_g1": pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC)] * 3, "symbol": ["BTC", "ETH", "SOL"], "qty_delta": [1.0, -2.0, 3.0]}),
            "ledger_g1": pl.DataFrame({"equity": [1000.0, 1001.0, 1002.0]})}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _landed(root: Path, runs: Path, detail: Path, summary: dict[str, Any], markdown: str = "# 合成格\n") -> Path:
    return ce.write_cell_atomic(root, runs, detail, summary, _details(), markdown, "cell:\n  id: synthetic\n")


# ======================================================================================
# 一、P0-1 一次训练指纹锁定 + 9 成员一致断言
# ======================================================================================
def _members(fingerprints: dict[int, Any], *, size: int = 9) -> dict[int, dict[str, Any]]:
    """``size`` 个集成成员的登记块：``fingerprints[seed]`` 是 None（复用预测 / 没开折缓存，没有登记）或登记里的指纹。"""
    out = {}
    for seed in range(1, size + 1):
        print = fingerprints.get(seed, "fp" * 16)
        out[seed] = {"rows": np.arange(3), "pred": np.zeros(3), "fold_ids": np.zeros(3, dtype=np.int64), "training": []}
        if print is not None:
            out[seed]["fold_cache"] = {"format": ai.FOLD_CACHE_FORMAT, "fingerprint": print, "hits": 0, "trained": 1, "retired": []}
    return out


def test_p01_assert_member_fingerprints_nine_members_one_different_raises() -> None:
    group = list(range(1, 10))
    members = _members({})
    assert ai.assert_member_fingerprints(members, group, what="集成组 g1") == "fp" * 16  # 九个成员同一指纹：返回那个共同指纹
    mixed = _members({7: "ab" * 16})  # 向模拟 9 成员注入 1 个不同 fingerprint
    with pytest.raises(RuntimeError, match="集成组 g1：成员的 fold_cache.fingerprint 不一致") as refused:
        ai.assert_member_fingerprints(mixed, group, what="集成组 g1")
    assert "7" in str(refused.value) and "'abababab" in str(refused.value)
    with pytest.raises(RuntimeError, match="没有按折完成标记登记，而其余成员有"):
        ai.assert_member_fingerprints(_members({3: None}), group, what="集成组 g1")  # 一个成员来自复用预测（没有登记）→ 混来源
    assert ai.assert_member_fingerprints(_members({seed: None for seed in group}), group, what="集成组 g1") is None  # 全部没有登记（--reuse-preds）：不报错、返回 None


def test_p01_fold_cache_open_uses_the_given_fingerprint_and_never_recomputes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[Any] = []

    def fake_world_fingerprint(world: Any, params: Any, flags: Any = ()) -> str:  # 签名与真函数一致：二次返工 V2-P0-1 查实旧替身的 *extra 吞掉了 run_indep_ai 传错的第 4 个位置参数
        calls.append(flags)
        return "computed" * 4

    monkeypatch.setattr(ai, "world_fingerprint", fake_world_fingerprint)
    monkeypatch.setattr(ai, "split_indices", lambda table, codes, fold: (np.arange(0), np.arange(0), np.arange(12)))  # 每折的测试段行号 0 ~ 11
    fold = SimpleNamespace(index=0, test_start=datetime(2024, 1, 1, tzinfo=UTC), test_end=datetime(2024, 1, 31, tzinfo=UTC))
    world = SimpleNamespace(table=None, codes=[], folds=[fold])
    params = SimpleNamespace(fold_cache=True, run_id="p32_mlp_asym_ls", model_kind=ai.ASYM_LS, parallel_selection=True)
    locked = ai.FoldCache.open(tmp_path, world, params, False, False, fingerprint="locked" * 8)
    assert calls == [] and locked is not None and locked.fingerprint == "locked" * 8  # 给了指纹：一次都不现算（运行中途改源码也不会混进别的指纹）
    assert locked.required_arrays == ("squeeze", "squeeze_alt") and locked.alt_required is True
    fresh = ai.FoldCache.open(tmp_path, world, params, False, False)
    assert fresh is not None and fresh.fingerprint == "computed" * 4 and calls == [(False, False)]  # 没给指纹才现算一次
    assert ai.FoldCache.open(None, world, params) is None
    params.fold_cache = False
    assert ai.FoldCache.open(tmp_path, world, params) is None and len(calls) == 1  # 没开折缓存：不碰指纹


def test_p01_required_cache_arrays_declaration() -> None:
    assert ai.required_cache_arrays(SimpleNamespace(model_kind=ai.ASYM_LS, parallel_selection=False)) == ("squeeze",)
    assert ai.required_cache_arrays(SimpleNamespace(model_kind=ai.ASYM_LS, parallel_selection=True)) == ("squeeze", "squeeze_alt")
    assert ai.required_cache_arrays(SimpleNamespace(model_kind="mlp_multitask", parallel_selection=True)) == ()
    assert ai.required_cache_arrays(SimpleNamespace(model_kind="tcn_ca", parallel_selection=False)) == ()


def test_p01_parallel_seeds_hands_the_locked_fingerprint_to_every_job(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs: list[dict[str, Any]] = []

    class FakePool:
        def __init__(self, max_workers: int, mp_context: Any) -> None:
            pass

        def __enter__(self) -> FakePool:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        @staticmethod
        def map(fn: Any, submitted: list[dict[str, Any]]) -> list[dict[Any, dict[str, Any]]]:
            jobs.extend(submitted)
            return [{seed: {"fold_cache": {"fingerprint": job["fingerprints"]["mlp_asym_ls"]}} for seed in job["seeds"]} for job in submitted]

    monkeypatch.setattr(ai, "ProcessPoolExecutor", FakePool)
    params = SimpleNamespace(seeds=tuple(range(1, 10)), run_id="p32_x")
    out = ai.parallel_seeds({"run": {}}, params, smoke=True, workers=3, kind="ensemble", save=False, fingerprints={"mlp_asym_ls": "locked" * 8})
    assert [job["seeds"] for job in jobs] == [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    assert all(job["fingerprints"] == {"mlp_asym_ls": "locked" * 8} for job in jobs)  # 每个子进程作业都拿到主进程锁定的同一个指纹
    assert sorted(out) == list(range(1, 10)) and all(member["fold_cache"]["fingerprint"] == "locked" * 8 for member in out.values())
    assert ai.assert_member_fingerprints(out, list(range(1, 10)), what="集成组 g1") == "locked" * 8


# ======================================================================================
# 二、P1-1 折缓存必检必需 NPZ 数组
# ======================================================================================
ROWS = np.arange(100, 112, dtype=np.int64)
GOOD = np.linspace(0.1, 0.9, ROWS.size)


def _cache(folder: Path, *, required: tuple[str, ...], fingerprint: str = "fp" * 16) -> ai.FoldCache:
    return ai.FoldCache(folder=folder / ai.FOLD_CACHE_DIR, fingerprint=fingerprint, expected=(ROWS,), windows=((datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 31, tzinfo=UTC)),),
                        alt_required=True, required_arrays=required)


def _store_marker(cache: ai.FoldCache, *, squeeze: np.ndarray | None = None, squeeze_alt: np.ndarray | None = None) -> None:
    rng = np.random.default_rng(11)
    cache.store(42, 0, ROWS, rng.standard_normal(ROWS.size), {"best_epoch": 3, "seconds": 1.5}, pred_alt=rng.standard_normal(ROWS.size), squeeze=squeeze, squeeze_alt=squeeze_alt)


def _rewrite(path: Path, **arrays: np.ndarray) -> None:
    """把标记 npz 里的数组换成 ``arrays``（内容哈希同步改写，让「必需数组校验」成为唯一能拦住它的闸门）。"""
    with np.load(path, allow_pickle=False) as data:
        payload = {name: np.array(data[name]) for name in data.files}
    payload.update({name: np.asarray(value) for name, value in arrays.items()})
    meta = json.loads(str(payload["meta"]))
    for name in ("squeeze", "squeeze_alt"):
        if name in payload:
            meta[f"{name}_hash"] = ai._float_digest(payload[name])
    payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez(path, **payload)


def test_p11_marker_missing_squeeze_alt_is_a_cache_miss_and_retired(tmp_path: Path) -> None:
    _store_marker(_cache(tmp_path, required=()), squeeze=GOOD)  # 旧写法（没有声明必需数组）落下的标记：只有主检查点的 squeeze、没有 squeeze_alt
    relaxed = _cache(tmp_path, required=("squeeze",))
    assert relaxed.load(42, 0) is not None and relaxed.load_squeeze(42, 0)[1] is None  # 只要求主检查点的：照常命中
    cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
    assert cache.load(42, 0) is None  # 并行选轮的运行：缺 squeeze_alt → cache miss，拒绝复用
    assert len(cache.retired) == 1 and "缺必需数组 squeeze_alt" in cache.retired[0]
    assert not cache.path(42, 0).exists() and len(list((cache.folder / ai.STALE_CACHE_DIR).glob("seed42_fold00.*.npz"))) == 1  # 移到 stale/ 保留，不静默续用


def test_p11_marker_with_nan_out_of_range_or_wrong_length_squeeze_is_a_cache_miss(tmp_path: Path) -> None:
    for bad, reason in (
        (np.where(np.arange(ROWS.size) == 4, np.nan, GOOD), "含非有限值"),
        (np.where(np.arange(ROWS.size) == 4, 1.5, GOOD), "落在 [0, 1] 之外"),
        (GOOD[:-1], "不是与测试段行号等长的一维数组"),
        (GOOD.astype(np.float32), "不是 float64"),
    ):
        shutil.rmtree(tmp_path, ignore_errors=True)
        tmp_path.mkdir()
        _store_marker(_cache(tmp_path, required=()), squeeze=GOOD, squeeze_alt=GOOD)
        cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
        assert cache.load(42, 0) is not None and cache.load_squeeze(42, 0)[1] is not None  # 完好的标记先能命中
        _rewrite(cache.path(42, 0), squeeze_alt=bad)  # 故障注入：并行检查点的挤空概率被改坏（NaN / 1.5 / 长度不对 / 不是 float64）
        cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
        assert cache.load(42, 0) is None and cache.load_squeeze(42, 0) == (None, None) and cache.load_alt(42, 0) is None
        assert len(cache.retired) == 1 and f"必需数组 squeeze_alt {reason}" in cache.retired[0], reason
        assert not cache.path(42, 0).exists() and len(list((cache.folder / ai.STALE_CACHE_DIR).glob("*.npz"))) == 1
    shutil.rmtree(tmp_path, ignore_errors=True)
    tmp_path.mkdir()
    _store_marker(_cache(tmp_path, required=()), squeeze=GOOD, squeeze_alt=GOOD)
    cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
    assert cache.load(42, 0) is not None
    with np.load(cache.path(42, 0), allow_pickle=False) as data:  # 删掉 squeeze_alt 整个数组
        payload = {name: np.array(data[name]) for name in data.files if name != "squeeze_alt"}
    meta = json.loads(str(payload["meta"]))
    meta.pop("squeeze_alt_hash")
    payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    cache.path(42, 0).unlink()
    np.savez(cache.path(42, 0), **payload)
    cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
    assert cache.load(42, 0) is None and "缺必需数组 squeeze_alt" in cache.retired[0]  # 整个数组不在同样是 cache miss


def test_p11_store_refuses_to_land_a_marker_without_the_required_arrays(tmp_path: Path) -> None:
    cache = _cache(tmp_path, required=("squeeze", "squeeze_alt"))
    with pytest.raises(ValueError, match="缺必需数组 squeeze"):
        _store_marker(cache)  # 这一类模型没有产出挤空概率：拒绝落盘（否则下次启动必然 cache miss）
    with pytest.raises(ValueError, match="缺必需数组 squeeze_alt"):
        _store_marker(cache, squeeze=GOOD)
    with pytest.raises(ValueError, match="落在 \\[0, 1\\] 之外"):
        _store_marker(cache, squeeze=np.where(np.arange(ROWS.size) == 4, 1.5, GOOD), squeeze_alt=GOOD)
    with pytest.raises(ValueError, match="必须与测试段同行数"):  # 长度不对：原有的形状闸门先拦下
        _store_marker(cache, squeeze=GOOD, squeeze_alt=GOOD[:-1])
    assert not cache.path(42, 0).exists() and not list(cache.folder.glob("*.writing*")) and cache.load(42, 0) is None  # 一个字节都没落
    _store_marker(cache, squeeze=GOOD, squeeze_alt=GOOD)
    assert np.array_equal(cache.load_squeeze(42, 0)[1], GOOD)  # 齐全的照常落盘、读回


def _table() -> SimpleNamespace:
    return SimpleNamespace(sigma_day=np.full(24, 0.02), hour_idx=np.repeat(np.arange(2), 12), symbol_idx=np.tile(np.arange(12), 2), symbols=[f"S{k}" for k in range(12)])


def test_p11_ensemble_with_one_member_missing_squeeze_prob_raises_instead_of_dropping_it() -> None:
    table = _table()
    members = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        member = {"rows": np.arange(24), "pred": rng.standard_normal(24), "fold_ids": np.zeros(24, dtype=np.int64), "training": [], "squeeze_prob": rng.uniform(size=24)}
        if seed == 1:
            member.pop("squeeze_prob")  # 故障注入：种子 1 的预测没有挤空概率（命中过残缺标记）
        members.append(member)
    with pytest.raises(RuntimeError, match="集成拒绝：成员 \\[1\\] 缺 squeeze_prob"):
        ai.ensemble_predictions(table, members, seeds=[0, 1, 2])  # 不静默省略地拼装
    members[1]["squeeze_prob"] = np.full(24, 0.5)
    out = ai.ensemble_predictions(table, members, seeds=[0, 1, 2])
    expected = np.array([math.fsum(member["squeeze_prob"][k] for member in members) / 3 for k in out["rows"]])
    assert np.array_equal(out["squeeze_prob"], expected) and "squeeze_prob_alt" not in out  # 全部带概率：按主键排序后的行序、按成员顺序 fsum 等权平均
    bare = [{k: v for k, v in member.items() if k != "squeeze_prob"} for member in members]
    assert "squeeze_prob" not in ai.ensemble_predictions(table, bare, seeds=[0, 1, 2])  # 其余模型（都没有概率）照旧没有这个键


# ======================================================================================
# 三、P0-2 fail-closed：格的消费端核验、入口脚本退出码、旧报告不覆写
# ======================================================================================
@pytest.fixture
def landed_cell(tmp_path: Path) -> tuple[Path, Path, Path]:
    runs = tmp_path / ce.P33_T2A_DIR / "p33_ai_base_sc"
    detail = tmp_path / ce.P33_T2A_DETAIL / "p33_ai_base_sc"
    _landed(tmp_path, runs, detail, _p33_summary("p33_ai_base_sc"))
    return tmp_path, runs, detail


def test_p02_verify_landed_cell_passes_then_rejects_any_single_byte_tamper(landed_cell: tuple[Path, Path, Path]) -> None:
    root, runs, detail = landed_cell
    assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc") == runs  # 完好的格：通过
    marker = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    assert set(marker["artifacts"]) == set(ce.CELL_ARTIFACTS) and set(marker["details"]) == {"fills_g1.csv", "ledger_g1.csv"} and marker["detail_dir"] == f"{ce.P33_T2A_DETAIL}/p33_ai_base_sc"  # 登记的是格自己的明细目录
    for name, needle in ((ce.COMPLETE_MARK, b'"sha256": "'), ("summary.json", None), ("summary.md", None), ("config_snapshot.yaml", None)):  # _source.json 不在登记清单里：完成标记才是信任根
        saved = (runs / name).read_bytes()
        _flip_byte(runs / name, needle=needle)  # 篡改任意 1 字节（完成标记：翻它登记的一个 SHA-256 十六进制位）
        with pytest.raises(ValueError, match="p33_ai_base_sc"):
            cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
        (runs / name).write_bytes(saved)
        assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc") == runs
    saved = (detail / "fills_g1.csv").read_bytes()
    _flip_byte(detail / "fills_g1.csv")
    with pytest.raises(ValueError, match="明细 fills_g1.csv 与登记的 SHA-256 / 大小不符"):
        cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
    assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc", details=False) == runs  # 显式不核明细时只核三件套
    (detail / "fills_g1.csv").write_bytes(saved)
    (detail / "ledger_g1.csv").unlink()
    with pytest.raises(ValueError, match="明细 ledger_g1.csv（完成依据里登记过）不在"):
        cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
    (runs / ce.COMPLETE_MARK).unlink()
    with pytest.raises(ValueError, match="落盘状态是 recoverable"):
        cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc")  # 删掉完成标记：只剩生成依据（recoverable）= 缺证，拒绝读取


def _t2_tree(root: Path) -> None:
    """十格按登记方案铺满（二次返工 V2-P0-4：compare_p33 读入时按登记核验资金档 / 费率档 / 组 / 时点，最小汇总不再能通过读入）。"""
    for cell_id in (*cp33.T2A_CELLS, *cp33.T2B_CELLS):
        cell = ce.p33_find_cell(cell_id)
        summary = registered_t2_summary(cell_id)
        summary["track"] = cell.track
        _landed(root, root / cell.directory / cell_id, root / cell.detail_dir / cell_id, summary, ce.p33_cell_markdown(summary))


def test_p02_build_p33_report_refuses_a_tampered_cell_and_keeps_the_old_report(tmp_path: Path) -> None:
    (tmp_path / cp33.MATRIX_PATH).parent.mkdir(parents=True)
    (tmp_path / cp33.MATRIX_PATH).write_text(json.dumps(synthetic_matrix()), encoding="utf-8")
    _t2_tree(tmp_path)
    # 没被篡改：十格全部通过核验，往下走到连续联合运行的读取才因为合成树没有它们而停（缺证报错，不是核验错误）
    with pytest.raises(ValueError, match="连续联合运行 p33_q3_vip0_recent 的 summary.json 不在（缺证）"):
        cp33.build_p33_report(tmp_path, extra_diagnostics=False)
    target = tmp_path / ce.P33_T2B_DIR / "p33_tcn_zscore"
    _flip_byte(target / "summary.json")
    with pytest.raises(ValueError, match="p33_tcn_zscore"):
        cp33.build_p33_report(tmp_path, extra_diagnostics=False)  # 被篡改的格：在读入阶段就拒绝，不出判决
    out_dir = tmp_path / cp33.OUT_DIR
    (out_dir / "comparison.md").write_text("上一版正式报告\n", encoding="utf-8")
    (out_dir / "comparison.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="p33_tcn_zscore"):
        entry33.main(["--root", str(tmp_path)])
    assert (out_dir / "comparison.md").read_text(encoding="utf-8") == "上一版正式报告\n" and (out_dir / "comparison.json").read_text(encoding="utf-8") == "{}"  # 旧正式报告一个字节不动
    assert not list(out_dir.glob("*.writing"))  # 也没有半截的临时文件


def test_p02_compare_p32_entry_keeps_the_old_report_when_the_build_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / cp.OUT_DIR
    out_dir.mkdir(parents=True)
    (out_dir / "comparison.md").write_text("上一版正式报告\n", encoding="utf-8")

    def refuse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("封存核验失败：['x 组 g1 档 0.0800% 日收益日历为空']")

    monkeypatch.setattr(entry32.cp, "build_p32_report", refuse)
    with pytest.raises(ValueError, match="封存核验失败"):
        entry32.main(["--root", str(tmp_path), "--gate-1-note", "合成"])
    assert (out_dir / "comparison.md").read_text(encoding="utf-8") == "上一版正式报告\n" and not (out_dir / "comparison.json").exists()


def _tranche1_tree(root: Path, *, break_value: bool = False) -> None:
    for runs, cell, mine in ((root / ce.P32_TRACK_DIRS["1a"] / "runs" / r32.P32_TRANCHE1, r32.P32_TRANCHE1, True), (root / r32.P32_REGIME_D_DIR / r32.P32_REGIME_D, r32.P32_REGIME_D, False)):
        def level_of(sharpe: float) -> dict[str, Any]:
            return {"metrics": {"sharpe": sharpe}, "daily_returns": [0.0, 0.0], "daily_dates": ["2024-01-01", "2024-01-02"]}

        summary = {"groups": {g: {"levels": {"0.0800%": level_of(1.4 if mine and break_value and g == "g1" else 1.5)}} for g in cp.GROUPS}}  # break_value：只把 mine 的 g1 净夏普改掉
        runs.mkdir(parents=True, exist_ok=True)
        (runs / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        details = root / (Path(ce.LOCAL_ROOT) / ce.P32_TRACK_DETAILS["1a"] if mine else Path(r32.P32_REGIME_D_DETAIL))
        (details / cell).mkdir(parents=True, exist_ok=True)
        frame = pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC)] * 4, "price": [100.0, 101.0, 102.0, 103.0]})
        for group in cp.GROUPS:
            frame.write_csv(details / cell / f"fills_{group}.csv")
            frame.write_csv(details / cell / f"ledger_{group}.csv")


def test_p02_run_phase32_cells_refuses_to_run_without_a_valid_tranche1_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "docs").mkdir()
    shutil.copy(REPO_ROOT / ce.P32_MATRIX_PATH, tmp_path / ce.P32_MATRIX_PATH)
    reached: list[str] = []

    def sentinel(root: Path) -> None:
        reached.append("worlds")
        raise RuntimeError("合成树：到这一步说明退化核对已放行")

    monkeypatch.setattr(ce, "P32Worlds", sentinel)
    with pytest.raises(SystemExit) as stopped:  # 退化核对记录缺失（删掉检查文件）：无条件退出 2，不靠「只在文件存在时才核验」放行
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and reached == []
    (tmp_path / r32.P32_CHECK_PATH).parent.mkdir(parents=True)
    for broken in ({"verdict": "DIFFERENT", "identical": False, "groups": {}}, {"verdict": "IDENTICAL", "identical": True, "groups": {"g1": {}}},
                   {"verdict": "IDENTICAL", "identical": False, "groups": {g: {} for g in cp.GROUPS}}):
        (tmp_path / r32.P32_CHECK_PATH).write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(SystemExit) as stopped:
            r32.main(["--root", str(tmp_path), "--track", "1b"])
        assert stopped.value.code == 2 and reached == []
    _tranche1_tree(tmp_path)
    assert r32.main(["--root", str(tmp_path), "--check-tranche1"]) == 0  # 真做一次核对：三组汇总 / 成交 / 账本逐位相同 → IDENTICAL
    record = json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))
    assert record["verdict"] == "IDENTICAL" and record["identical"] is True and sorted(record["groups"]) == ["g1", "g2", "g3"]
    with pytest.raises(RuntimeError, match="退化核对已放行"):
        r32.main(["--root", str(tmp_path), "--track", "1b"])  # 记录合格：放行到建世界（合成树在这里被哨兵拦下）
    assert reached == ["worlds"]
    _tranche1_tree(tmp_path, break_value=True)  # 已落盘的格被改过一个数：核对非 IDENTICAL → 退出 2
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--check-tranche1"])
    assert stopped.value.code == 2
    record = json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))
    assert record["verdict"] == "DIFFERENT" and record["groups"]["g1"]["n_differences"] == 1 and record["groups"]["g1"]["identical"] is False
    assert record["groups"]["g2"]["identical"] is True and record["groups"]["g3"]["identical"] is True


def _bench(bench: Path, *, pkl: str = "identical", drop_seed: int | None = None, drop_summary: str | None = None) -> None:
    """合成 bench 产物：汇总指纹用真 bench 的五个键名，pkl 是真 bench 的七元指纹元组（二次返工 V2-P0-3 按显式契约校验完整性）。"""
    bench.mkdir(parents=True, exist_ok=True)
    seed, fold = ffr.PARITY_SEED, ffr.PARITY_FOLD
    fingerprints = {"rows": "r", "pred": "p", "alt": "a", "diag": "g", "params": "n"}
    tag_map: dict[str, Any] = {}
    for model in ffr.MODELS:
        for tag_b, tag_c, _ in ffr.PARITY_TAGS[model]:
            summary = {"hashes": {str(seed): {str(fold): fingerprints}}, "fold_seconds": {str(seed): {str(fold): 10.0}}, "peak_gpu_mb_max": 100}
            (bench / f"summary_{model}_B_{tag_b}.json").write_text(json.dumps(summary), encoding="utf-8")
            if drop_summary != tag_c:
                (bench / f"summary_{model}_C_{tag_c}.json").write_text(json.dumps(summary), encoding="utf-8")
            for mode, tag in (("B", tag_b), ("C", tag_c)):
                if pkl == "missing":
                    continue
                probs = None if not ffr.PKL_REQUIRES_PROBABILITY[model] else np.full(12, 0.5)
                payload = (np.arange(12), np.zeros(12), np.ones(12), {"best_epoch": 1}, {"head.weight": ("f4", (4,), b"\x00" * 16)}, probs, probs)
                if pkl == "differ" and mode == "C":
                    payload = (payload[0], np.ones(12), *payload[2:])
                name = f"fp_{model}_{mode}_{tag}_{seed}_fold{fold}.pkl"
                with (bench / name).open("wb") as handle:
                    pickle.dump(payload, handle)
                tag_map[name] = {"parity": True}
    (bench / "tag_map.json").write_text(json.dumps(tag_map), encoding="utf-8")
    seconds = {str(s): {str(f): 20.0 + f for f in ffr.GATE_FOLDS} for s in ffr.GATE_SEEDS if s != drop_seed}
    (bench / f"summary_{ffr.MODELS[1]}_tcn_warmup.json").write_text(json.dumps({"fold_seconds": seconds, "n_procs": 3, "peak_gpu_mb_max": 5000}), encoding="utf-8")
    (bench / f"summary_{ffr.MODELS[1]}_tcn_B1.json").write_text(json.dumps({"fold_seconds": {"42": {"10": 40.0}}, "peak_gpu_mb_max": 3000}), encoding="utf-8")


def test_p02_fast_fit_record_exit_codes_are_fail_closed_and_never_overwrite_on_failure(tmp_path: Path) -> None:
    root = tmp_path / "root"
    out = root / ffr.OUT_PATH
    out.parent.mkdir(parents=True)
    good = tmp_path / "good"
    _bench(good)
    assert ffr.main(["--bench", str(good), "--root", str(root)]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [item["verdict"] for item in record["parity"]] == ["ALL IDENTICAL"] * 3 and record["timing_gate"]["seeds_complete"] is True
    weighted = 0.1519 * 20.0 + 0.3407 * 30.0 + 0.5075 * 40.0  # 三折各 (20 / 30 / 40 秒) × 早 / 中 / 晚折权重
    assert record["timing_gate"]["t_proj_6ph_hours"] == pytest.approx(189 * weighted * (ffr.AVG_EPOCHS / 2) / 3 / 3600) and record["timing_gate"]["branch"] == "Branch A"
    landed = out.read_bytes()
    for name, kwargs, verdict in (("missing", {"pkl": "missing"}, "PKL_NOT_COMPARED"), ("differ", {"pkl": "differ"}, "DIFFERENT"), ("nosummary", {"drop_summary": "asym_C"}, "MISSING")):
        bad = tmp_path / name
        _bench(bad, **kwargs)
        assert ffr.main(["--bench", str(bad), "--root", str(root)]) == 1, name  # pkl 没比 / 有差异 / 汇总缺：退出 1
        assert out.read_bytes() == landed and not list(out.parent.glob("*.writing")), name  # 不合格就不落盘：上一版正式记录原样保留
        assert verdict in [item["verdict"] for item in ffr.build(bad, root)["parity"]], name
    partial = tmp_path / "partial"
    _bench(partial, drop_seed=2042)
    assert ffr.main(["--bench", str(partial), "--root", str(root)]) == 1  # 计时门少一个种子：不成立
    timing = ffr.build(partial, root)["timing_gate"]
    assert timing["seeds_complete"] is False and timing["t_proj_6ph_hours"] is None
    assert out.read_bytes() == landed
    assert ffr.main(["--bench", str(tmp_path / "empty"), "--root", str(root)]) == 1  # bench 目录整个不在：退出 1，不崩在格式化上
    assert out.read_bytes() == landed


# ======================================================================================
# 四、P0-3 写格单写者互斥 + 临时目录 + 原子切换
# ======================================================================================
def test_p03_writers_refuse_double_write_while_the_lock_is_held_and_touch_nothing(tmp_path: Path) -> None:
    summary32, summary33 = _p32_summary("p32_mlp_asym_dir"), _p33_summary("p33_ai_base_sc")
    runs32 = tmp_path / ce.P32_TRACK_DIRS["2"] / "runs" / "p32_mlp_asym_dir"
    runs33 = tmp_path / ce.P33_T2A_DIR / "p33_ai_base_sc"
    orphan = tmp_path / ce.P32_TRACK_DETAILS["2"] / "p32_mlp_asym_dir" / "half.csv"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("另一个写者正在写的半截明细\n", encoding="utf-8")
    with ce.exclusive_lock(ce.cell_lock_path(tmp_path, f"{ce.LOCAL_ROOT}/{ce.P32_TRACK_DETAILS['2']}", "p32_mlp_asym_dir"), who="另一个写者"):
        with pytest.raises(ce.CellLockBusy, match="p32_mlp_asym_dir.lock 正被另一个写者持有"):
            ce.p32_write_cell(tmp_path, summary32, _details(), "cell: x\n")  # 立即拒绝双写
        assert ce.p33_write_cell(tmp_path, summary33, _details(), "cell: x\n") == runs33  # 不同格各有各的锁：这个格的锁没被占，照常落盘
    with ce.exclusive_lock(ce.cell_lock_path(tmp_path, ce.P33_T2A_DETAIL, "p33_ai_base_sc"), who="另一个写者"):
        with pytest.raises(ce.CellLockBusy, match="p33_ai_base_sc.lock"):
            ce.p33_write_cell(tmp_path, summary33, _details(), "cell: x\n")  # 已落盘 + 锁被占：先报锁冲突，一个文件都不动
    with ce.exclusive_lock(ce.cell_lock_path(tmp_path, ce.DETAIL_DIR, "p22_cell"), who="另一个写者"):
        with pytest.raises(ce.CellLockBusy, match="p22_cell.lock"):
            ce.write_cell(tmp_path, {"cell": "p22_cell"}, _details(), "cell: x\n")  # 公用落盘器同样先拿锁
    assert not runs32.exists() and not (tmp_path / ce.RUNS_DIR).exists() and not (tmp_path / ce.DETAIL_DIR / "p22_cell").exists()
    assert orphan.read_text(encoding="utf-8").startswith("另一个写者") and not list(orphan.parent.parent.glob("*.landing-*")) and not list(orphan.parent.parent.glob("*.failed-*"))
    assert not list((tmp_path / ce.P33_T2A_DETAIL).glob("p33_ai_base_sc.landing-*"))
    assert ce.cell_state(runs33)["state"] == ce.STATE_COMPLETED and (tmp_path / ce.P33_T2A_DETAIL / "p33_ai_base_sc.lock").is_file()  # 锁文件留在盘上、不删
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.p33_write_cell(tmp_path, summary33, _details(), "cell: x\n")  # 已落盘：拒绝覆写
    assert ce.p32_write_cell(tmp_path, summary32, _details(), "cell: x\n") == runs32  # 锁释放后 p32 格照常落盘
    assert ce.cell_state(runs32)["state"] == ce.STATE_COMPLETED


def test_p03_atomic_landing_records_detail_hashes_and_retires_an_orphan_detail_dir(tmp_path: Path) -> None:
    root = tmp_path / "root"
    runs = root / ce.P33_T2B_DIR / "p33_tcn_zscore"
    detail = root / ce.P33_T2B_DETAIL / "p33_tcn_zscore"
    detail.mkdir(parents=True)
    (detail / "half.csv").write_text("上一轮中途死掉的半截明细\n", encoding="utf-8")
    summary = _p33_summary("p33_tcn_zscore")
    _landed(root, runs, detail, summary, ce.p33_cell_markdown(summary))
    retired = list(detail.parent.glob("p33_tcn_zscore.retired-*"))
    assert len(retired) == 1 and (retired[0] / "half.csv").read_text(encoding="utf-8").startswith("上一轮")  # 孤儿明细目录挪开保留、不删
    assert sorted(p.name for p in detail.iterdir()) == ["fills_g1.csv", "ledger_g1.csv"]
    marker = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    assert marker["details"] == {p.name: {"sha256": _sha(p), "size": p.stat().st_size} for p in detail.iterdir()} and marker["detail_dir"] == f"{ce.P33_T2B_DETAIL}/p33_tcn_zscore"
    assert set(marker["artifacts"]) == set(ce.CELL_ARTIFACTS) and json.loads((runs / ce.SOURCE_MARK).read_text(encoding="utf-8"))["source"] == marker["source"]
    assert ce.cell_state(runs) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"} and cp.verify_landed_cell(root, ce.P33_T2B_DIR, "p33_tcn_zscore") == runs
    assert not list(detail.parent.glob("*.landing-*")) and not list(detail.parent.glob("*.failed-*"))  # 临时目录的两个子目录都已改名挪走，只剩空壳被删


def test_p03_render_failure_leaves_a_failed_landing_and_no_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    runs = root / ce.P32_TRACK_DIRS["1b"] / "runs" / "p32_selloff_x"
    detail = root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1b"] / "p32_selloff_x"
    real = ce._artifact_problems
    monkeypatch.setattr(ce, "_artifact_problems", lambda folder: ["summary.md：报告是空的"] if (folder / "summary.md").exists() else real(folder))
    summary = _p32_summary("p32_selloff_x", "1b")
    with pytest.raises(ValueError, match="入库产物不成器，不切换落盘"):
        ce.p32_write_cell(root, summary, _details(), "cell: x\n")
    failed = list(detail.parent.glob("p32_selloff_x.landing-*.failed-*"))
    assert len(failed) == 1 and (failed[0] / "p32_selloff_x" / "summary.json").is_file() and (failed[0] / "detail" / "fills_g1.csv").is_file()  # 现场留在 outputs/（不入库）
    assert not runs.exists() and not detail.exists() and not [q for q in detail.parent.glob("*.landing-*") if ".failed-" not in q.name]  # 只留 .failed-* 现场
    monkeypatch.setattr(ce, "_artifact_problems", real)
    assert ce.p32_write_cell(root, summary, _details(), "cell: x\n") == runs and ce.cell_state(runs)["state"] == ce.STATE_COMPLETED  # 渲染修好、锁已释放：重跑照常落盘
    assert (detail.parent / "p32_selloff_x.lock").is_file()  # 锁文件留在盘上、不删


def test_p03_update_matrix_concurrent_writers_lose_no_record_and_wait_zero_fails_fast(tmp_path: Path) -> None:
    records = {f"r{k:02d}": {"id": f"r{k:02d}", "value": k} for k in range(24)}
    errors: list[BaseException] = []
    bars = threading.Barrier(6)

    def writer(part: list[str]) -> None:
        bars.wait()
        try:
            rj.update_matrix(tmp_path, {key: records[key] for key in part}, wait=10.0, poll=0.02)
        except BaseException as error:  # noqa: BLE001  -- 任何线程的异常都让用例失败
            errors.append(error)

    parts = [sorted(records)[k::6] for k in range(6)]
    threads = [threading.Thread(target=writer, args=(part,)) for part in parts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    final = json.loads((tmp_path / rj.MATRIX_PATH).read_text(encoding="utf-8"))
    assert final["runs"] == records and final["n_runs"] == 24  # 6 个写者各写 4 条：一条都不丢
    with ce.exclusive_lock(tmp_path / rj.MATRIX_LOCK, who="另一个写者"):
        with pytest.raises(ce.CellLockBusy, match="update_matrix"):
            rj.update_matrix(tmp_path, {"late": {"id": "late"}}, wait=0.0)  # 锁被占且不等待：立即报错
    assert "late" not in json.loads((tmp_path / rj.MATRIX_PATH).read_text(encoding="utf-8"))["runs"] and (tmp_path / rj.MATRIX_LOCK).is_file()


# ======================================================================================
# 五、P1-2 主键对齐的预测相关 / 18 格偏秩相关 + 完整日历封存核验
# ======================================================================================
def _write_predictions(root: Path, run: str, rng: np.random.Generator, *, drop_hour: int | None = None) -> None:
    """合成一份组级预测：30 天 × 6 个决策时点 × 12 个合约；``drop_hour`` 给出时 g2 组去掉该时点。"""
    stamps = [datetime(2024, 1, 1, h, tzinfo=UTC) + timedelta(days=d) for d in range(30) for h in (0, 4, 8, 12, 16, 20)]
    for group in cp.GROUPS:
        n = len(stamps) * 12
        frame = pl.DataFrame({
            "timestamp": [s for s in stamps for _ in range(12)], "symbol": [f"S{m}" for _ in stamps for m in range(12)], "fold": [0] * n,
            "y_true": rng.standard_normal(n), "y_hat": rng.standard_normal(n),
        })
        if group == "g2" and drop_hour is not None:
            frame = frame.filter(pl.col("timestamp").dt.hour() != drop_hour)
        (root / ce.LOCAL_ROOT / run).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(root / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet")


def test_p12_key_aligned_correlations_are_row_order_invariant_and_need_all_18_cells(tmp_path: Path) -> None:
    rng = np.random.default_rng(121)
    _write_predictions(tmp_path, "probe", rng)
    _write_predictions(tmp_path, "ctrl", rng)
    runs = {"probe": "probe", "ctrl": "ctrl"}
    corr = cp.prediction_corr_18(tmp_path, runs)
    partial = cp.partial_rank_18(tmp_path, "probe", ("ctrl",))
    assert len(corr["pairs"]) == 1 and corr["pairs"]["probe|ctrl"]["n_cells"] == 18 and partial["full"]["n_cells"] == 18
    assert all(cell["n_timestamps"] == 30 for cell in partial["cells"].values())
    for run in ("probe", "ctrl"):  # 故障注入：两份文件各自整份随机打乱行序（跨文件行序完全不同；同一时点内合约顺序也变）
        for group in cp.GROUPS:
            path = tmp_path / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet"
            pl.read_parquet(path).sample(fraction=1.0, shuffle=True, seed=7).write_parquet(path)
    corr2 = cp.prediction_corr_18(tmp_path, runs)
    partial2 = cp.partial_rank_18(tmp_path, "probe", ("ctrl",))
    cells, cells2 = corr["pairs"]["probe|ctrl"]["cells"], corr2["pairs"]["probe|ctrl"]["cells"]
    assert list(cells) == list(cells2) and max(abs(cells[k] - cells2[k]) for k in cells) < 1e-12  # 按 (组, 折, 时点, 合约) 主键对齐：与行序无关
    assert max(abs(partial["cells"][k]["full"] - partial2["cells"][k]["full"]) for k in partial["cells"]) < 1e-12
    assert partial["recent"]["n_cells"] == 18 and partial["early"]["n_cells"] == 0  # 合成数据全在 2024-01（近期段）
    _write_predictions(tmp_path, "probe", np.random.default_rng(1), drop_hour=4)  # 探针的 g2 缺一个时点 → 只凑齐 17 格 → 两处都拒绝出判决
    with pytest.raises(ValueError, match="不对称"):  # 二次返工 V2-P1-2：两侧主键集合不对称先被拦下（缺 360 条），不再等到凑格时才报 17 / 18
        cp.prediction_corr_18(tmp_path, runs)
    with pytest.raises(ValueError, match="不对称"):
        cp.partial_rank_18(tmp_path, "probe", ("ctrl",))
    _write_predictions(tmp_path, "probe", np.random.default_rng(1))
    path = tmp_path / ce.LOCAL_ROOT / "ctrl" / "predictions_g1.parquet"
    frame = pl.read_parquet(path)
    for broken, message in (
        (pl.concat([frame, frame[:1]]), "有重复"),  # 重键
        (frame.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(float("nan")).otherwise(pl.col("y_hat")).alias("y_hat")), "非有限值"),  # 非有限预测
        (frame[:100], "与探针不对称"),  # 缺键
    ):
        broken.write_parquet(path)
        with pytest.raises(ValueError, match=message):
            cp.prediction_corr_18(tmp_path, runs)
        with pytest.raises(ValueError, match=message):
            cp.partial_rank_18(tmp_path, "probe", ("ctrl",))


def _sealed_summary(window: str) -> dict[str, Any]:
    days = cp.expected_calendar(window)
    first, last, _ = cp.DEV_WINDOWS[window]
    level = {"daily_dates": list(days), "daily_returns": [0.0] * len(days)}
    return {"cell": "synthetic", "window": {"start": f"{first}T00:00:00+00:00", "end": f"{last}T23:00:00+00:00"},
            "groups": {g: {"levels": {"0.0800%": level}} for g in cp.GROUPS},
            "constrained": {"1000": {"groups": {g: {"levels": {"maker": level}} for g in cp.GROUPS}}},
            "vip0_maker": {"groups": {g: level for g in cp.GROUPS}}}


def _inject(summary: dict[str, Any], where: str, bad_dates: list[str]) -> dict[str, Any]:
    summary = json.loads(json.dumps(summary))
    if where == "groups":
        summary["groups"]["g2"]["levels"]["0.0800%"]["daily_dates"] = bad_dates
    elif where == "constrained":
        summary["constrained"]["1000"]["groups"]["g3"]["levels"]["maker"]["daily_dates"] = bad_dates
    else:
        summary["vip0_maker"]["groups"]["g1"]["daily_dates"] = bad_dates
    return summary


@pytest.mark.parametrize("window", ["full", "recent"])
@pytest.mark.parametrize("where", ["groups", "constrained", "vip0"])
def test_p12_seal_checks_reject_empty_truncated_unsorted_and_hidden_post_seal_dates(window: str, where: str) -> None:
    good = _sealed_summary(window)
    assert cp33._seal_check({"a": good})["sealed"] is True  # 正例：逐组、逐档（含受限档与 VIP0）与登记日历逐日相同
    days = cp.expected_calendar(window)
    for label, bad in (("空", []), ("截断 2 天", days[:-2]), ("乱序", [*days[1:], days[0]]), ("首部藏 2026-06-01", ["2026-06-01", *days[1:]])):
        result = cp33._seal_check({"a": _inject(good, where, bad)})
        assert result["sealed"] is False, (window, where, label)
        assert result["problems"] and all(f"a {'1000 U 组 g3 档 maker' if where == 'constrained' else ('VIP0 组 g1' if where == 'vip0' else '组 g2 档 0.0800%')}" in problem for problem in result["problems"]), label  # 只有被注入的那一档报问题
    assert any("任意位置越界" in problem for problem in cp33._seal_check({"a": _inject(good, where, ["2026-06-01", *days[1:]])})["problems"])  # 藏在首部的越界日被点名
    if where == "groups":  # compare_p32 的封存核验只看 groups / runs：同一组注入
        assert cp._seal_check({"a": good})["sealed"] is True
        for bad in ([], days[:-2], [*days[1:], days[0]], ["2026-06-01", *days[1:]]):
            result = cp._seal_check({"a": _inject(good, "groups", bad)})
            assert result["sealed"] is False and result["problems"]


# ======================================================================================
# 六、P2 运行器严格遵循格声明的 groups 范围（真实开发面板，慢用例）
# ======================================================================================
def _assert_same(a: Any, b: Any, path: str = "") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert sorted(a) == sorted(b), path
        for key in a:
            _assert_same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert a == b or (np.isnan(a) and np.isnan(b)), path
    else:
        assert a == b, path


@pytest.mark.slow
def test_p2_p32_run_cell_with_groups_g2_runs_and_writes_only_g2_bit_identical_to_the_landed_block() -> None:
    matrix = ce.p32_load_matrix(REPO_ROOT)
    full = ce.p32_find_cell(ce.p32_asym_cells(matrix, alt=False), "p32_mlp_asym_dir")
    worlds = ce.P32Worlds(REPO_ROOT)
    with pytest.raises(ValueError, match=r"\['g9'\] 没有预测成员"):
        ce.p32_run_cell(REPO_ROOT, dataclasses.replace(full, groups=("g9",)), worlds, log=lambda _line: None)  # 未登记的组名：报错，不静默跑全部
    summary, details = ce.p32_run_cell(REPO_ROOT, dataclasses.replace(full, groups=("g2",)), worlds, log=lambda _line: None)
    assert summary["groups_evaluated"] == ["g2"] and list(summary["groups"]) == ["g2"] and "g1" not in summary["groups"] and "g3" not in summary["groups"]
    assert sorted(details) == ["execution_watch_g2", "fills_g2", "ledger_g2"]
    landed = json.loads((REPO_ROOT / ce.P32_TRACK_DIRS["2"] / "runs" / "p32_mlp_asym_dir" / "summary.json").read_text(encoding="utf-8"))
    _assert_same(summary["groups"]["g2"], landed["groups"]["g2"], "groups.g2")  # 只跑 g2 的那一块与已落盘的全组汇总逐位相同（返工单 R4 的执行改动对连续格零数值影响）
    _assert_same(summary["sources"]["groups"]["g2"], landed["sources"]["groups"]["g2"], "sources.groups.g2")
    assert summary["n_rows"] == landed["n_rows"] // 3 and landed["groups_evaluated"] == ["g1", "g2", "g3"]


@pytest.mark.slow
def test_p2_p33_run_cell_with_groups_g2_runs_and_writes_only_g2_bit_identical_to_the_landed_block() -> None:
    full = ce.p33_find_cell("p33_tcn_zscore")
    worlds = ce.P32Worlds(REPO_ROOT)
    with pytest.raises(ValueError, match="未登记的集成组"):
        ce.p33_run_cell(REPO_ROOT, dataclasses.replace(full, groups=("g9",)), worlds, log=lambda _line: None)  # 未登记的组名：报错，不静默跑全部
    summary, details = ce.p33_run_cell(REPO_ROOT, dataclasses.replace(full, groups=("g2",)), worlds, log=lambda _line: None)
    assert list(summary["groups"]) == ["g2"] and "g1" not in summary["groups"] and "g3" not in summary["groups"] and summary["constrained"] == {}
    assert sorted(details) == ["fills_g2", "ledger_g2"]
    landed = json.loads((REPO_ROOT / ce.P33_T2B_DIR / "p33_tcn_zscore" / "summary.json").read_text(encoding="utf-8"))
    _assert_same(summary["groups"]["g2"], landed["groups"]["g2"], "groups.g2")
    assert list(landed["groups"]) == ["g1", "g2", "g3"]
