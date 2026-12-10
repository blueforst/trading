"""防泄露扰动测试（强制闸门）：篡改截断时刻 t+1 及之后的全部数据，t 时刻及之前的因子必须逐元素完全一致。

覆盖两层：
1. 原始 18 个因子（全部行）；
2. 调仓截面上的截面预处理结果（MAD 去极值 + Rank-ZScore）。

同时检查“前缀不变性”：只提供 t 及之前的数据，算出的因子必须与用全量数据算出的完全相同。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from src.data.synthetic import make_synthetic_panel
from src.factors.phase1_seed import PHASE1_FACTORS
from src.factors.registry import PreprocessParams, compute_factors, cross_sectional_transform
from src.judge.labels import rebalance_mask

PRICE_COLS = ["open", "high", "low", "close", "mark_close"]
VOLUME_COLS = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]


def tamper_future(panel: pl.DataFrame, cutoff: dt.datetime, rng: np.random.Generator) -> pl.DataFrame:
    """篡改 ``cutoff`` 及之后所有行的 OHLCV 与资金费率（不动 timestamp / symbol 与行序）。"""
    future = (panel["timestamp"] >= cutoff).to_numpy()
    n_future = int(future.sum())

    def shock(sigma: float) -> np.ndarray:
        multiplier = np.ones(panel.height)
        multiplier[future] = np.exp(rng.normal(0.0, sigma, n_future))
        return multiplier

    funding = panel["funding_rate"].to_numpy().copy()
    funding[future] = rng.uniform(-0.005, 0.005, n_future)  # 把非结算小时的 0 也改成随机值
    count = panel["count"].to_numpy().copy()
    count[future] = rng.integers(1, 99999, n_future)
    return panel.with_columns(
        [(pl.col(col) * shock(0.3)).alias(col) for col in PRICE_COLS]
        + [(pl.col(col) * shock(1.0)).alias(col) for col in VOLUME_COLS]
        + [
            pl.Series("funding_rate", funding, dtype=pl.Float64),
            pl.Series("count", count, dtype=pl.Int64),
        ]
    )


def assert_identical(expected: pl.DataFrame, actual: pl.DataFrame, cols: list[str]) -> None:
    """逐元素完全一致：null 位置相同，非 null 数值误差为 0（NaN 视为缺失）。"""
    assert expected.height == actual.height
    for name in ("timestamp", "symbol"):
        assert expected[name].to_list() == actual[name].to_list()
    for col in cols:
        left, right = expected[col].to_numpy(), actual[col].to_numpy()
        left_missing, right_missing = ~np.isfinite(left), ~np.isfinite(right)
        assert np.array_equal(left_missing, right_missing), f"{col}: 缺失位置不一致"
        np.testing.assert_array_equal(left[~left_missing], right[~right_missing], err_msg=f"{col}")  # 误差为 0


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    # 40 个合约 × 100 天：含 BTC、稳定币、中途上市 / 下架、随机缺线、4H 结算等情形
    return make_synthetic_panel(n_symbols=40, n_hours=24 * 100, seed=11).sort(["symbol", "timestamp"])


def _cutoffs(panel: pl.DataFrame, rng: np.random.Generator, k: int = 4) -> list[dt.datetime]:
    stamps = panel.filter(rebalance_mask(8, 0))["timestamp"].unique().sort().to_list()
    return [stamps[i] for i in rng.choice(np.arange(60 * 3, len(stamps) - 8), size=k, replace=False)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_raw_factors_unchanged_by_future_tampering(panel: pl.DataFrame, seed: int):
    rng = np.random.default_rng(seed)
    base = compute_factors(panel)
    assert base.columns == ["timestamp", "symbol", *PHASE1_FACTORS]
    for cutoff in _cutoffs(panel, rng):
        tampered = compute_factors(tamper_future(panel, cutoff, rng))
        assert_identical(
            base.filter(pl.col("timestamp") < cutoff),
            tampered.filter(pl.col("timestamp") < cutoff),
            list(PHASE1_FACTORS),
        )
        # 正向对照：截断时刻当根及之后的因子值确实被改动（测试不是空转）
        future_base = base.filter(pl.col("timestamp") >= cutoff).sort(["symbol", "timestamp"])["ret_4h"].to_numpy()
        future_tampered = tampered.filter(pl.col("timestamp") >= cutoff).sort(["symbol", "timestamp"])["ret_4h"].to_numpy()
        assert future_base.size > 0
        assert (np.nan_to_num(future_base, nan=1e9) != np.nan_to_num(future_tampered, nan=1e9)).any()


@pytest.mark.parametrize("offset_hours", [0, 4])
def test_cross_sectional_transform_unchanged_by_future_tampering(panel: pl.DataFrame, offset_hours: int):
    rng = np.random.default_rng(42)

    def transform(frame: pl.DataFrame) -> pl.DataFrame:
        grid = frame.filter(rebalance_mask(8, offset_hours)).sort(["timestamp", "symbol"])
        return cross_sectional_transform(grid, list(PHASE1_FACTORS), PreprocessParams())

    base = transform(compute_factors(panel))
    for cutoff in _cutoffs(panel, rng):
        tampered = transform(compute_factors(tamper_future(panel, cutoff, rng)))
        assert_identical(
            base.filter(pl.col("timestamp") < cutoff),
            tampered.filter(pl.col("timestamp") < cutoff),
            list(PHASE1_FACTORS),
        )


def test_prefix_invariance(panel: pl.DataFrame):
    """只给 t 及之前的数据，因子与标签之前的全部中间量都必须与全量计算一致。"""
    full = compute_factors(panel)
    for cutoff in _cutoffs(panel, np.random.default_rng(7), k=3):
        truncated = compute_factors(panel.filter(pl.col("timestamp") <= cutoff))
        assert_identical(
            full.filter(pl.col("timestamp") <= cutoff),
            truncated,
            list(PHASE1_FACTORS),
        )


def test_tampering_itself_changes_future_rows(panel: pl.DataFrame):
    cutoff = panel["timestamp"][int(panel.height * 0.8)]
    tampered = tamper_future(panel, cutoff, np.random.default_rng(5))
    for col in (*PRICE_COLS, *VOLUME_COLS, "funding_rate", "count"):
        future_only = pl.col("timestamp") >= cutoff
        assert not tampered.filter(future_only)[col].equals(panel.filter(future_only)[col]), col
    # 截断时刻之前的行未被触碰
    past = pl.col("timestamp") < cutoff
    assert tampered.filter(past).equals(panel.filter(past))
