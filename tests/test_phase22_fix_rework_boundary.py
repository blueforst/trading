"""阶段二十二-FIX 返工批 3 · 06（数据与模型边界）：``strict_v2`` 按主标签的**实际**跨度切分；决策线 D1 校准按已知信息截止。

反例（研发团队复验）：

* :func:`src.indep_ai.train_schedule.split_rows` 的严格边界按 ``max(window.hold_hours, 24)`` 算跨度，没有用 ``model.params.label_horizon_hours``
  ——H = 72 的配置在 ``strict_v2`` 下仍留着 72h 标签落到下一段里的样本（隔离带恰好等于跨度时，旧口径分界时点上的那一个决策时点）；
* D1 校准的截止 ``t + hold_hours <= T_test(k)`` 恰好放进了 ``t + H == T_test(k)`` 的那个决策时点：它的标签用到第 k 折首小时那根 K 线的开盘价，
  是否有效又取决于那整小时的成交额。

修复全部只影响 ``strict_v2`` 打开的路径：``legacy``（缺省）逐位不变。这里全部用内存合成面板与手造的最小样本表，不碰显卡。
"""
from __future__ import annotations

import dataclasses
import functools
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import dataset as ds
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import train_schedule as ts

AI_DIR = REPO_ROOT / "configs/indep_ai"
HORIZONS = (24, 48, 72)
PURGES: dict[str, int] = {"隔离带恰好等于跨度": 0, "隔离带留余量 76": 76}  # 0 = 与跨度相等
SEGMENTS: dict[str, str] = {"fit": "val_start", "val": "test_start"}  # 前一段 → 下一段的起点字段
PERTURBATIONS = ("open", "volume_zero", "missing")
HOLD = 24


def _cfg(horizon: int, purge: int, *, strict: bool = True) -> dict[str, Any]:
    cfg = yaml.safe_load((AI_DIR / "p18_h72.yaml").read_text(encoding="utf-8"))
    cfg["folds"]["purge_hours"] = int(purge)
    cfg["model"]["params"]["label_horizon_hours"] = int(horizon)
    cfg["model"]["params"][ts.BOUNDARY_KEY] = ts.BOUNDARY_STRICT_V2 if strict else ts.BOUNDARY_LEGACY
    return cfg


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


def _purge(horizon: int, purge: int) -> int:
    return horizon if purge == 0 else purge


@functools.lru_cache(maxsize=None)
def _world(horizon: int, purge: int, strict: bool, hour: datetime | None, kind: str, victim: str | None) -> tuple[ai.AiParams, ai.World]:
    """合成世界：H 小时主标签 + 给定隔离带 + 边界口径，只换面板。"""
    params = ai.smoke_params(ai.load_params(_cfg(horizon, purge, strict=strict)))
    world = ai.with_label_horizon(ai.build_world(params, smoke=True, panel=_panel(hour, kind, [victim] if victim else None)), params)
    return params, world


def _hour_of(world: ai.World, stamp: datetime) -> int:
    return int((stamp - world.table.start) / ds.HOUR)


def _split(world: ai.World, fold: int, schedule: ts.TrainSchedule | None) -> dict[str, np.ndarray]:
    return dict(zip(("fit", "val", "test"), ts.split_rows(world.table, world.codes, world.folds[fold], schedule, HOLD), strict=True))


def _schedule(horizon: int) -> ts.TrainSchedule:
    return ts.TrainSchedule(label_horizon_hours=horizon, boundary_version=ts.BOUNDARY_STRICT_V2)


def _victim(world: ai.World, segment: str, fold: int, horizon: int) -> str:
    """旧口径分界时点（下一段起点前恰好 H 小时）上带 H 标签样本的第一个合约：扰动它在下一段首小时的 K 线，它的标签就会变。"""
    rows = _split(world, fold, None)[segment]
    leaking = rows[world.table.hour_idx[rows] == _hour_of(world, getattr(world.folds[fold], SEGMENTS[segment])) - horizon]
    finite = leaking[np.isfinite(world.table.y_fit[leaking])]
    assert finite.size, "合成世界里旧口径的分界时点上应当有带标签的样本"
    return world.table.symbols[int(world.table.symbol_idx[finite[0]])]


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
# 一、跨度：主标签的实际跨度、辅助头的最晚右端、24h 窗口取大
# ======================================================================================
def test_label_reach_follows_the_actual_main_label_horizon() -> None:
    assert ts.label_reach(None, HOLD) == 24 and ts.label_reach(ts.TrainSchedule(), HOLD) == 24
    assert ts.label_reach(ts.TrainSchedule(label_horizon_hours=24, boundary_version=ts.BOUNDARY_STRICT_V2), HOLD) == 24
    for horizon in (48, 72):
        assert ts.label_reach(ts.TrainSchedule(label_horizon_hours=horizon, boundary_version=ts.BOUNDARY_STRICT_V2), HOLD) == horizon
    assert ts.label_reach(ts.TrainSchedule(label_horizon_hours=48), 60) == 60  # 防御：hold_hours 更长时取大
    assert ts.label_reach(None, HOLD) == max(ds.LABEL_WINDOW_HOURS, *ds.AUX_LABEL_HORIZONS.values())  # 辅助头的最晚右端（24h）永远在跨度之内


# ======================================================================================
# 二、切分：三个登记跨度 × 隔离带恰好等于跨度 / 留余量——标签所依赖的最后一根 K 线严格早于下一段首根 K 线
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("purge_name", sorted(PURGES))
@pytest.mark.parametrize("horizon", HORIZONS)
def test_strict_v2_holds_for_every_label_horizon_whether_the_purge_equals_it_or_leaves_a_margin(horizon: int, purge_name: str) -> None:
    params, world = _world(horizon, _purge(horizon, PURGES[purge_name]), True, None, "clean", None)
    table, schedule = world.table, params.train_schedule
    assert schedule == _schedule(horizon) and params.folds.purge_hours == _purge(horizon, PURGES[purge_name])
    for fold in range(len(world.folds)):
        legacy, strict = _split(world, fold, None), _split(world, fold, schedule)
        assert np.array_equal(strict["test"], legacy["test"])
        for segment, next_field in SEGMENTS.items():
            rows, old = strict[segment], legacy[segment]
            next_idx = _hour_of(world, getattr(world.folds[fold], next_field))
            assert rows.size and int(table.hour_idx[rows].max()) + horizon < next_idx
            leaking = old[table.hour_idx[old] + horizon >= next_idx]  # H 标签落到下一段首根 K 线或更晚的样本
            assert not np.intersect1d(rows, leaking).size and np.array_equal(np.sort(np.concatenate([rows, leaking])), np.sort(old))
            if purge_name == "隔离带恰好等于跨度":  # 返工 06 的反例：旧口径分界时点上的那一个决策时点，标签正落在下一段首根 K 线上
                assert leaking.size and set(table.hour_idx[leaking]) == {next_idx - horizon}
            else:  # 留余量：旧口径本来就没有越界样本，strict_v2 一行也不多丢
                assert leaking.size == 0 and np.array_equal(rows, old)


# ======================================================================================
# 三、两处分界 × 三种扰动 × 三个跨度（隔离带恰好等于跨度）：前一段的样本、标签、标准化统计量逐值不变
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("segment", sorted(SEGMENTS))
@pytest.mark.parametrize("kind", PERTURBATIONS)
@pytest.mark.parametrize("horizon", HORIZONS)
def test_strict_v2_by_the_actual_horizon_shields_the_previous_segment_from_the_next_segments_first_hour(horizon: int, kind: str, segment: str) -> None:
    _, base = _world(horizon, horizon, True, None, "clean", None)
    fold = len(base.folds) - 1
    next_start = getattr(base.folds[fold], SEGMENTS[segment])
    schedule = _schedule(horizon)
    rows_a = _split(base, fold, schedule)[segment]
    victim = None if kind == "open" else _victim(base, segment, fold, horizon)  # 开盘价：全部合约；成交额 / 缺失：单个合约
    _, other = _world(horizon, horizon, True, next_start, kind, victim)
    rows_b = _split(other, fold, schedule)[segment]
    assert _same_samples(base, rows_a, other, rows_b), (horizon, kind, segment)
    assert _max_abs_diff(base.table.y_fit[rows_a], other.table.y_fit[rows_b]) == 0.0 and _max_abs_diff(base.table.tab[rows_a], other.table.tab[rows_b]) == 0.0
    clip = float(ai.load_params(_cfg(horizon, horizon)).window.table_clip)
    scaled_a = mlp.TableScaler.fit(base.table.tab, rows_a, clip, zero_unestimatable=True).transform(base.table.tab[rows_a])
    scaled_b = mlp.TableScaler.fit(other.table.tab, rows_b, clip, zero_unestimatable=True).transform(other.table.tab[rows_b])
    assert _max_abs_diff(scaled_a, scaled_b) == 0.0  # 折内标准化只用前一段估计：逐值不变
    for stats_a, stats_b in zip(ds.seq_statistics(base.table.seq, rows_a), ds.seq_statistics(other.table.seq, rows_b), strict=True):
        assert np.array_equal(stats_a, stats_b)
    if horizon == 24:
        return
    # 反例的牙齿：仍按旧跨度 max(hold_hours, 24) 切的话，前一段会随下一段首小时的扰动而变（样本数或标签至少一样变了）
    legacy_a, legacy_b = _split(base, fold, None)[segment], _split(other, fold, None)[segment]
    old_a, old_b = (ts._strict_rows(world.table, legacy, next_start, HOLD) for world, legacy in ((base, legacy_a), (other, legacy_b)))
    assert not (_same_samples(base, old_a, other, old_b) and _max_abs_diff(base.table.y_fit[old_a], other.table.y_fit[old_b]) == 0.0), (horizon, kind, segment)


@pytest.mark.slow
@pytest.mark.parametrize("segment", sorted(SEGMENTS))
def test_with_a_margin_even_the_legacy_split_is_shielded_from_the_next_segments_first_hour(segment: str) -> None:
    """隔离带 76 > 72：旧口径本来就没有样本的标签碰到下一段首小时，扰动它两个口径都不变（留余量的对照组）。"""
    _, base = _world(72, 76, False, None, "clean", None)
    fold = len(base.folds) - 1
    next_start = getattr(base.folds[fold], SEGMENTS[segment])
    _, other = _world(72, 76, False, next_start, "open", None)
    rows_a, rows_b = _split(base, fold, None)[segment], _split(other, fold, None)[segment]
    assert rows_a.size and _same_samples(base, rows_a, other, rows_b)
    assert _max_abs_diff(base.table.y_fit[rows_a], other.table.y_fit[rows_b]) == 0.0


# ======================================================================================
# 四、决策线 D1：因果截止严格 t + H < T_test(k)；冷启动不足显式回退；登记 d1_calibration
# ======================================================================================
def _cal_table(start: datetime, days: int, outcome: Any) -> ds.SampleTable:
    """手造的最小样本表：每天 00:00 一个截面、两个合约（去均值后 s = ±d、y_res = ±r）。只有校准用得到的字段。"""
    hours, syms, ys = [], [], []
    for day in range(days):
        for index, sign in enumerate((1, -1)):
            hours.append(day * 24)
            syms.append(index)
            ys.append(outcome(day, sign))
    n = len(hours)
    return ds.SampleTable(
        symbols=("A", "B"), start=start, month_starts=(start,), symbol_idx=np.asarray(syms, dtype=np.int32),
        hour_idx=np.asarray(hours, dtype=np.int64), month_idx=np.zeros(n, dtype=np.int32), n_valid=np.full(n, 200),
        eligible=np.ones(n, dtype=bool), y=np.asarray(ys, dtype=float), sigma_day=np.full(n, 0.05), seq=np.zeros((n, 6, 168), dtype=np.float32),
        tab=np.zeros((n, 28)),
    )


def _member(table: ds.SampleTable, spread: float = 0.016) -> dict[str, Any]:
    n = table.hour_idx.size
    pred = np.where(np.arange(n) % 2 == 0, spread, -spread)  # 与 y 的符号同向
    return {"rows": np.arange(n), "pred": pred, "fold_ids": np.asarray(table.hour_idx // (24 * 50), dtype=np.int64)}


def _folds(start: datetime) -> list[Any]:
    return [SimpleNamespace(test_start=start + timedelta(hours=k * 24 * 50)) for k in range(3)]  # 第 0 / 50 / 100 天换折


def test_d1_calibration_strict_cutoff_leaves_out_the_timestamp_whose_label_sits_on_the_folds_first_bar() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    folds, cal = _folds(start), bt.Calibration(min_days=40, min_samples=60)
    clean = _cal_table(start, 100, lambda day, sign: 0.01 + sign * 0.02)
    poisoned = _cal_table(start, 100, lambda day, sign: 0.01 + sign * (1.0 if day == 49 else 0.02))  # 第 49 天：t + 24h == T_test(1)
    beta_clean = (0.016 * 0.02) / (0.016**2 + bt.CALIBRATION_EPS)  # 逐时点 s·y_res = d·r、s² = d² → beta = r / d（分母带登记的小常数）

    legacy_clean, legacy_info = ai.calibrate_fold_betas(clean, folds, _member(clean), cal, hold_hours=24, hours=(0,))
    legacy_poison, _ = ai.calibrate_fold_betas(poisoned, folds, _member(poisoned), cal, hold_hours=24, hours=(0,))
    assert legacy_info["by_hour"]["0"]["folds"][1]["n_days"] == 50  # 历史口径把第 49 天也收了
    assert legacy_clean[(1, 0)] == pytest.approx(beta_clean, rel=1e-12) and legacy_poison[(1, 0)] != pytest.approx(beta_clean)  # 它的标签漏进估计（反例）
    assert "cutoff" not in legacy_info and set(legacy_info["by_hour"]["0"]["folds"][1]) == {"fold", "beta", "n_days", "n_samples"}  # 关闭时登记逐键不变

    strict_clean, info_clean = ai.calibrate_fold_betas(clean, folds, _member(clean), cal, hold_hours=24, horizon_hours=24, strict=True, hours=(0,))
    strict_poison, info_poison = ai.calibrate_fold_betas(poisoned, folds, _member(poisoned), cal, hold_hours=24, horizon_hours=24, strict=True, hours=(0,))
    assert strict_clean[(1, 0)] == strict_poison[(1, 0)] == pytest.approx(beta_clean, rel=1e-12)
    assert info_poison["by_hour"]["0"]["folds"][1] == {
        "fold": 1, "beta": pytest.approx(beta_clean, rel=1e-12), "n_days": 49, "n_samples": 98, "fitted": True, "fallback": "", "n_cutoff_rows": 2,
    }
    assert info_poison["by_hour"]["0"]["folds"][0]["fallback"] == "cold_start" and strict_poison[(0, 0)] == 1.0  # 没有更早的折：冷启动
    assert info_poison["cutoff"] == {"code": "d1_calibration", "boundary_version": ts.BOUNDARY_STRICT_V2, "rule": "t + 24h < T_test(k)", "horizon_hours": 24, "n_cutoff_rows": 4}
    assert info_clean["cutoff"] == info_poison["cutoff"] and info_clean["by_hour"]["0"]["folds"][1] == info_poison["by_hour"]["0"]["folds"][1]


def test_d1_calibration_falls_back_explicitly_when_the_strict_cut_leaves_too_little_to_fit_on() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    folds = _folds(start)
    poisoned = _cal_table(start, 100, lambda day, sign: 0.01 + sign * (1.0 if day == 49 else 0.02))
    tight = bt.Calibration(min_days=50, min_samples=60)
    strict, info = ai.calibrate_fold_betas(poisoned, folds, _member(poisoned), tight, hold_hours=24, horizon_hours=24, strict=True, hours=(0,))
    entry = info["by_hour"]["0"]["folds"][1]
    assert entry["n_days"] == 49 and entry["fitted"] is False and entry["fallback"] == "cold_start" and strict[(1, 0)] == 1.0
    assert info["by_hour"]["0"]["coverage_folds"] == [2] and info["by_hour"]["0"]["folds"][2]["fitted"] is True  # 折 2 有 99 天：照常拟合
    legacy, legacy_info = ai.calibrate_fold_betas(poisoned, folds, _member(poisoned), tight, hold_hours=24, hours=(0,))
    assert legacy_info["by_hour"]["0"]["folds"][1]["n_days"] == 50 and legacy_info["by_hour"]["0"]["coverage_folds"] == [1, 2] and legacy[(1, 0)] != 1.0


def test_d1_calibration_uses_the_actual_label_horizon_for_its_cutoff() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    folds, cal = _folds(start), bt.Calibration(min_days=40, min_samples=60)
    clean = _cal_table(start, 100, lambda day, sign: 0.01 + sign * 0.02)
    for horizon, days in ((24, 49), (48, 48), (72, 47)):  # t + H < T_test(1) = 1200：第 (50 − H/24) 天起都不收
        _, info = ai.calibrate_fold_betas(clean, folds, _member(clean), cal, hold_hours=24, horizon_hours=horizon, strict=True, hours=(0,))
        assert info["by_hour"]["0"]["folds"][1]["n_days"] == days and info["cutoff"]["rule"] == f"t + {horizon}h < T_test(k)" and info["cutoff"]["horizon_hours"] == horizon
    _, legacy = ai.calibrate_fold_betas(clean, folds, _member(clean), cal, hold_hours=24, hours=(0,))
    assert legacy["by_hour"]["0"]["folds"][1]["n_days"] == 50  # 历史口径与主标签跨度无关：逐位不变


def test_calibration_cutoff_follows_the_boundary_switch_and_the_actual_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    def params_of(name: str, *, strict: bool, calibrated: bool = False) -> ai.AiParams:
        cfg = yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        if strict:
            cfg["model"]["params"][ts.BOUNDARY_KEY] = ts.BOUNDARY_STRICT_V2
        params = ai.smoke_params(ai.load_params(cfg))
        return params if not calibrated else dataclasses.replace(params, rules=dataclasses.replace(params.rules, calibration=bt.Calibration()))

    for name, reach in (("p16_c0_seq", 24), ("p18_h72", 72)):
        assert ai.calibration_cutoff(params_of(name, strict=False)) == (False, reach)  # 没开 strict_v2：历史口径（reach 只作登记）
        assert ai.calibration_cutoff(params_of(name, strict=True)) == (True, reach)
    seen: list[dict[str, Any]] = []

    def recorder(table: Any, folds: Any, member: Any, calibration: Any, **kwargs: Any) -> tuple[Any, Any]:
        seen.append(kwargs)
        return {"(0, 0)": 1.0}, {"recorded": True}

    monkeypatch.setattr(ai, "calibrate_fold_betas", recorder)
    assert ai.calibration_for(params_of("p18_h72", strict=True), _cal_table(datetime(2024, 1, 1, tzinfo=UTC), 4, lambda d, s: 0.0), [], {}) == (None, None)
    assert seen == []  # D1 没开：不校准
    for strict, horizon in ((True, 72), (False, 24)):
        assert ai.calibration_for(params_of("p18_h72", strict=strict, calibrated=True), None, [], {}) == ({"(0, 0)": 1.0}, {"recorded": True})
        assert seen[-1] == {"hold_hours": 24, "hours": bt.PHASE_HOURS, "horizon_hours": horizon, "strict": strict}
