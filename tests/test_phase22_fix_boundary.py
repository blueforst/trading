"""Phase 22-FIX · P0-1 训练与验证边界的严格切分（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：旧口径把验证末时点定在测试起点前 24h 且包含末时点，标签用 ``open[t + 24h] / open[t]``，于是验证段最后一个决策时点的
标签恰好用到测试首小时的开盘价；该 K 线是否有效又取决于它整小时的成交额（`universe.valid_bars`）。只把测试首小时单个合约的成交额
置 0，验证样本数就会变、验证损失跟着变。拟合末端对验证起点是同一结构。

修复：``model.params.boundary_version: strict_v2``（缺省 ``legacy`` = 历史口径，逐位不变），锁定的 ``dataset.py`` 一行不改；全部训练入口经
:func:`src.indep_ai.train_schedule.split_rows` 取行。这里全部用内存合成面板。
"""
from __future__ import annotations

import functools
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import dataset as ds
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import train_schedule as ts

AI_DIR = REPO_ROOT / "configs/indep_ai"
HOLD = 24
TREE, NET = "p9_ai_b2_lgbm", "p16_c0_seq"  # 带早停的树模型 / 时间块的多任务 MLP（C0-seq：λ_f = λ_g = 0 的纯监督路径）
BOUNDARIES: dict[str, str] = {"fit→val": "val_start", "val→test": "test_start"}  # 分界 → 下一段的起点字段
PERTURBATIONS = ("open", "volume_zero", "missing")


def _cfg(name: str, *, strict: bool = False) -> dict[str, Any]:
    cfg = yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    if strict:
        cfg["model"]["params"][ts.BOUNDARY_KEY] = ts.BOUNDARY_STRICT_V2
    return cfg


def _params(name: str, *, strict: bool = False) -> ai.AiParams:
    return ai.smoke_params(ai.load_params(_cfg(name, strict=strict)))


def _hour_of(world: ai.World, stamp: datetime) -> int:
    return int((stamp - world.table.start) / ds.HOUR)


def _panel(hour: datetime | None, kind: str, symbols: list[str] | None = None) -> pl.DataFrame:
    """合成面板（种子固定）+ 对 ``hour`` 这一小时 K 线的一种扰动。"""
    panel = make_synthetic_panel(**ai.SMOKE_PANEL)
    if hour is None:
        return panel
    hit = (pl.col("timestamp") == hour) & (pl.lit(True) if symbols is None else pl.col("symbol").is_in(symbols))
    if kind == "missing":  # 缺失状态：这一小时的整根 K 线不在
        return panel.filter(~hit)
    if kind == "volume_zero":  # 成交额置 0：valid_bars 判该 K 线无效（开盘价按 NaN 处理）
        return panel.with_columns(pl.when(hit).then(0.0).otherwise(pl.col("quote_volume")).alias("quote_volume"))
    if kind == "open":  # 只动开盘价
        return panel.with_columns(pl.when(hit).then(pl.col("open") * 1.5).otherwise(pl.col("open")).alias("open"))
    raise ValueError(kind)


@functools.lru_cache(maxsize=None)
def _world(hour: datetime | None, kind: str, victim: str | None) -> ai.World:
    """合成世界：同一份参数，只换面板。"""
    params = ai.smoke_params(ai.load_params(_cfg(TREE)))
    return ai.build_world(params, smoke=True, panel=_panel(hour, kind, [victim] if victim else None))


def _victim(world: ai.World, segment: str, fold: int) -> str:
    """在旧口径的分界时点上有带标签样本的第一个合约（扰动它就会改变前一段的样本）。"""
    rows = dict(zip(("fit", "val", "test"), ds_split(world, fold), strict=True))[segment]
    leaking = rows[world.table.hour_idx[rows] == _leak_hour(world, fold, segment)]
    finite = leaking[np.isfinite(world.table.y_fit[leaking])]
    assert finite.size, "合成世界里旧口径的分界时点上应当有带标签的样本"
    return world.table.symbols[int(world.table.symbol_idx[finite[0]])]


def ds_split(world: ai.World, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return ts.split_rows(world.table, world.codes, world.folds[fold], None, HOLD)  # legacy


def _leak_hour(world: ai.World, fold: int, segment: str) -> int:
    """旧口径下该段最后一个决策时点：它的标签 ``open[t + 24h]`` 正落在下一段的首根 K 线上。"""
    next_start = getattr(world.folds[fold], BOUNDARIES[{"fit": "fit→val", "val": "val→test"}[segment]])
    return _hour_of(world, next_start) - HOLD


def _schedule(strict: bool) -> ts.TrainSchedule | None:
    return None if not strict else ts.TrainSchedule(boundary_version=ts.BOUNDARY_STRICT_V2)


def _split(world: ai.World, fold: int, strict: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return ts.split_rows(world.table, world.codes, world.folds[fold], _schedule(strict), world.table and HOLD)


def _same_samples(world_a: ai.World, rows_a: np.ndarray, world_b: ai.World, rows_b: np.ndarray) -> bool:
    keys_a = np.stack([world_a.table.symbol_idx[rows_a], world_a.table.hour_idx[rows_a]], axis=1)
    keys_b = np.stack([world_b.table.symbol_idx[rows_b], world_b.table.hour_idx[rows_b]], axis=1)
    return keys_a.shape == keys_b.shape and bool(np.array_equal(keys_a, keys_b))


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """NaN 对 NaN 视为相同；其余逐值比较。"""
    both_nan = np.isnan(a) & np.isnan(b)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    return float(np.max(np.abs(np.asarray(a)[~both_nan] - np.asarray(b)[~both_nan]), initial=0.0))


# ======================================================================================
# 一、开关本身：解析、登记、剥离、快照
# ======================================================================================
def test_boundary_version_switch_parses_declares_and_strips() -> None:
    assert ts.parse({}) is None and ts.TrainSchedule().boundary_version == ts.BOUNDARY_LEGACY and ts.TrainSchedule().is_default
    strict = ts.parse({ts.BOUNDARY_KEY: "strict_v2"})
    assert strict == ts.TrainSchedule(boundary_version=ts.BOUNDARY_STRICT_V2) and strict.is_default is False
    assert ts.declared(strict) == {ts.BOUNDARY_KEY: "strict_v2"} and ts.declared(None) == {} and ts.declared(ts.TrainSchedule()) == {}
    assert ts.declared_cost_aware(strict) == {}
    assert ts.strip({ts.BOUNDARY_KEY: "strict_v2", "lr": 1.0}) == {"lr": 1.0}
    with pytest.raises(ValueError, match="boundary_version"):
        ts.TrainSchedule(boundary_version="strict_v3")
    with pytest.raises(ValueError, match="boundary_version"):
        ai.load_params({**_cfg(TREE), "model": {**_cfg(TREE)["model"], "params": {**_cfg(TREE)["model"]["params"], ts.BOUNDARY_KEY: "v9"}}})
    for name in (TREE, NET):  # 新配置的快照能原样读回；关闭时快照里没有这个键
        params = ai.load_params(_cfg(name, strict=True))
        assert params.train_schedule == strict
        again = ai.load_params(yaml.safe_load(ai.snapshot(_cfg(name, strict=True), params))["config"], run_id=params.run_id)
        assert again == params and ts.BOUNDARY_KEY in yaml.safe_dump(ai.snapshot(_cfg(name, strict=True), params), allow_unicode=True)
        plain = ai.load_params(_cfg(name))
        assert plain.train_schedule is None and ts.BOUNDARY_KEY not in yaml.safe_dump(ai.snapshot(_cfg(name), plain), allow_unicode=True)


# ======================================================================================
# 二、切分本身：strict_v2 只丢掉「标签落到下一段首根 K 线」的那一个决策时点
# ======================================================================================
@pytest.mark.slow
def test_strict_v2_drops_exactly_the_leaking_timestamp_and_never_touches_the_test_rows() -> None:
    world = _world(None, "clean", None)
    table = world.table
    for fold in range(len(world.folds)):
        legacy_fit, legacy_val, legacy_test = _split(world, fold, strict=False)
        fit, val, test = _split(world, fold, strict=True)
        assert np.array_equal(test, legacy_test) and np.array_equal(legacy_fit, ds.split_indices(table, world.codes, fold)[0])
        for before, after, segment in ((legacy_fit, fit, "fit"), (legacy_val, val, "val")):
            leak = _leak_hour(world, fold, segment)
            dropped = np.setdiff1d(before, after)
            assert dropped.size and set(table.hour_idx[dropped]) == {leak} and np.array_equal(np.sort(np.concatenate([after, dropped])), np.sort(before))
            next_start = getattr(world.folds[fold], BOUNDARIES[{"fit": "fit→val", "val": "val→test"}[segment]])
            assert int(table.hour_idx[after].max()) + HOLD < _hour_of(world, next_start)  # 标签所依赖的最后一根 K 线严格早于下一段首根 K 线
            assert int(table.hour_idx[before].max()) + HOLD == _hour_of(world, next_start)  # 旧口径：恰好落在下一段的首根 K 线上（反例）


# ======================================================================================
# 三、两处分界 × 三种扰动：前一段的样本、标签、标准化统计量逐值不变
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("boundary", sorted(BOUNDARIES))
@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_strict_boundary_shields_the_previous_segment_from_the_next_segments_first_hour(boundary: str, kind: str) -> None:
    base = _world(None, "clean", None)
    fold, segment = len(base.folds) - 1, boundary.split("→")[0]
    next_start = getattr(base.folds[fold], BOUNDARIES[boundary])
    symbols = None if kind == "open" else _victim(base, segment, fold)  # 开盘价：全部合约；成交额 / 缺失：单个合约（复查单的复现方式）
    other = _world(next_start, kind, symbols)
    for strict in (True, False):
        fit_a, val_a, _ = _split(base, fold, strict)
        fit_b, val_b, _ = _split(other, fold, strict)
        rows_a, rows_b = (fit_a, fit_b) if segment == "fit" else (val_a, val_b)
        same_rows = _same_samples(base, rows_a, other, rows_b)
        labels_same = rows_a.size == rows_b.size and np.array_equal(base.table.y_fit[rows_a], other.table.y_fit[rows_b], equal_nan=True)
        if not strict:  # 旧口径：下一段首小时的扰动会漏进前一段（样本数或标签至少一样变了）
            assert not (same_rows and labels_same), (boundary, kind)
            continue
        assert same_rows and labels_same, (boundary, kind)
        assert _max_abs_diff(base.table.y_fit[rows_a], other.table.y_fit[rows_b]) == 0.0
        assert _max_abs_diff(base.table.tab[rows_a], other.table.tab[rows_b]) == 0.0
        clip = base.table and float(ai.load_params(_cfg(NET)).window.table_clip)
        scaled_a = mlp.TableScaler.fit(base.table.tab, fit_a, clip, zero_unestimatable=True).transform(base.table.tab[rows_a])
        scaled_b = mlp.TableScaler.fit(other.table.tab, fit_b, clip, zero_unestimatable=True).transform(other.table.tab[rows_b])
        assert _max_abs_diff(scaled_a, scaled_b) == 0.0  # 折内标准化只用拟合段估计：逐值不变
        for name_a, name_b in zip(ds.seq_statistics(base.table.seq, fit_a), ds.seq_statistics(other.table.seq, fit_b), strict=True):
            assert np.array_equal(name_a, name_b)


# ======================================================================================
# 四、只扰动测试首小时：验证损失与早停选轮完全不变；测试输入固定后预测完全不变
# ======================================================================================
@pytest.mark.slow  # 每个世界约 1 秒、MLP 的一折十几秒
@pytest.mark.parametrize("name", (TREE, NET))
@pytest.mark.parametrize("strict", (True, False))
def test_test_first_hour_never_reaches_validation_loss_or_early_stopping(name: str, strict: bool) -> None:
    params = _params(name, strict=strict)  # 两个世界用同一份参数（标签口径 / 窗口 / 币池都相同），只换面板
    base = ai.build_world(params, smoke=True, panel=_panel(None, "clean"))
    fold = len(base.folds) - 1
    test_start = base.folds[fold].test_start
    victim = _victim(base, "val", fold)
    other = ai.build_world(params, smoke=True, panel=_panel(test_start, "open", None).with_columns(  # 全部合约开盘价 × 1.5，再把一个合约的成交额置 0
        pl.when((pl.col("timestamp") == test_start) & (pl.col("symbol") == victim)).then(0.0).otherwise(pl.col("quote_volume")).alias("quote_volume")
    ))
    test_a, pred_a, row_a, model_a = ai.fit_fold(base, params, fold, 42, importance=True)
    test_b, pred_b, row_b, model_b = ai.fit_fold(other, params, fold, 42, importance=True)
    same = (row_a["n_fit"], row_a["n_val"], row_a["best_epoch"], row_a["val_loss"]) == (row_b["n_fit"], row_b["n_val"], row_b["best_epoch"], row_b["val_loss"])
    if strict:
        assert same and row_a["train_schedule"][ts.BOUNDARY_KEY] == "strict_v2", (row_a, row_b)
    else:  # 旧口径：验证样本数或验证损失至少一样变了（反例）
        assert not same or row_a["n_val"] != row_b["n_val"], (row_a, row_b)
        return
    # 测试输入固定：第一个测试决策时点的特征只看它之前的 K 线，两个世界里逐值相同 → 两个模型的预测逐位相同
    first = _hour_of(base, test_start)
    pick_a = np.flatnonzero(base.table.hour_idx[test_a] == first)
    pick_b = np.flatnonzero(other.table.hour_idx[test_b] == first)
    assert _same_samples(base, test_a[pick_a], other, test_b[pick_b]) and pick_a.size
    assert np.array_equal(base.table.tab[test_a[pick_a]], other.table.tab[test_b[pick_b]], equal_nan=True)
    assert np.array_equal(pred_a[pick_a], pred_b[pick_b])
    if model_a is not None:  # 树模型回传模型：两个世界在同一份拟合段上训练，逐特征 gain 占比逐值相同（此前这里写的是「… or True」，恒真）
        assert model_b is not None and row_a["feature_importance"] == row_b["feature_importance"]
    else:  # torch 模型不回传模型（没有 gain 占比可比）：上面已断言两个模型的预测逐位相同
        assert model_b is None


# ======================================================================================
# 五、返工 06：H = 72 的主标签 + 隔离带恰好等于跨度——只扰动测试首小时，验证损失与早停选轮完全不变
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("strict", (True, False))
def test_with_a_72h_label_and_the_purge_equal_to_it_the_test_first_hour_stays_out_of_validation(strict: bool) -> None:
    """反例：strict_v2 曾按 ``max(hold_hours, 24)`` 算跨度，H = 72 时验证段末端 72h 标签落到测试段里的样本照留——验证损失随测试首小时变。"""
    cfg = _cfg(NET, strict=strict)
    cfg["folds"]["purge_hours"], cfg["model"]["params"]["label_horizon_hours"] = 72, 72
    params = ai.smoke_params(ai.load_params(cfg))
    base = ai.with_label_horizon(ai.build_world(params, smoke=True, panel=_panel(None, "clean")), params)
    fold = len(base.folds) - 1
    test_start = base.folds[fold].test_start
    leak = _hour_of(base, test_start) - 72  # 旧口径验证段的最后一个决策时点：它的 72h 标签正落在测试首小时那根 K 线上
    val = ds_split(base, fold)[1]
    leaking = val[(base.table.hour_idx[val] == leak) & np.isfinite(base.table.y_fit[val])]
    assert leaking.size
    victim = base.table.symbols[int(base.table.symbol_idx[leaking[0]])]
    other = ai.with_label_horizon(ai.build_world(params, smoke=True, panel=_panel(test_start, "open", None).with_columns(  # 全部合约开盘价 × 1.5，再把一个合约的成交额置 0
        pl.when((pl.col("timestamp") == test_start) & (pl.col("symbol") == victim)).then(0.0).otherwise(pl.col("quote_volume")).alias("quote_volume")
    )), params)
    _, _, row_a, _ = ai.fit_fold(base, params, fold, 42, importance=True)
    _, _, row_b, _ = ai.fit_fold(other, params, fold, 42, importance=True)
    same = (row_a["n_fit"], row_a["n_val"], row_a["best_epoch"], row_a["val_loss"]) == (row_b["n_fit"], row_b["n_val"], row_b["best_epoch"], row_b["val_loss"])
    if strict:
        assert same and row_a["train_schedule"][ts.BOUNDARY_KEY] == "strict_v2", (row_a, row_b)
    else:  # 旧口径：验证样本数或验证损失至少一样变了（反例）
        assert not same or row_a["n_val"] != row_b["n_val"], (row_a, row_b)
