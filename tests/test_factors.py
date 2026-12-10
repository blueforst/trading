"""因子数值与截面预处理的单元测试：18 个因子逐个与独立的 numpy 参考实现对照。"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.factors.phase1_seed import PHASE1_FACTORS, PHASE1_SPECS
from src.factors.registry import (
    REGISTRY,
    PreprocessParams,
    compute_factors,
    cross_sectional_transform,
)

EPS = 1e-8
N_HOURS = 900
SYMBOLS = [BTC_SYMBOL, "AAA/USDT:USDT", "BBB/USDT:USDT"]


def _panel(seed: int = 3) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """3 个合约 × 900 小时的无缺线面板；返回面板与各合约的原始数组（供参考实现使用）。"""
    rng = np.random.default_rng(seed)
    data: dict[str, dict[str, np.ndarray]] = {}
    frames = []
    for k, symbol in enumerate(SYMBOLS):
        n = N_HOURS
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01 if k == 0 else 0.02, n)))
        open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0.0, 0.002, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, 0.003, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, 0.003, n)))
        volume = rng.lognormal(10.0, 0.5, n)
        vwap = np.sqrt(open_ * close)
        taker_buy_volume = volume * rng.uniform(0.2, 0.8, n)
        funding = np.zeros(n)
        settlement = np.arange(0, n, 8 if k != 1 else 4)
        funding[settlement] = rng.normal(0.0001, 0.0001, settlement.size)
        arrays = {
            "open": open_, "high": high, "low": low, "close": close, "volume": volume,
            "quote_volume": volume * vwap, "count": rng.integers(50, 5000, n),
            "taker_buy_volume": taker_buy_volume, "taker_buy_quote_volume": taker_buy_volume * vwap,
            "mark_close": close * (1 + rng.normal(0.0, 1e-4, n)), "funding_rate": funding,
        }
        data[symbol] = arrays
        frames.append(
            pl.DataFrame(
                {
                    "timestamp": pl.datetime_range(
                        dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc),
                        dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(hours=n - 1),
                        interval="1h",
                        time_unit="ms",
                        eager=True,
                    ),
                    "symbol": pl.Series([symbol] * n, dtype=pl.String),
                    **{key: pl.Series(value, dtype=PANEL_SCHEMA[key]) for key, value in arrays.items()},
                }
            )
        )
    return pl.concat(frames).sort(["symbol", "timestamp"]), data


def _reference(arrays: dict[str, np.ndarray], btc: dict[str, np.ndarray], t: int = N_HOURS - 1) -> dict[str, float]:
    """独立实现的参考值：只用下标 ``<= t`` 的数据。"""
    close = arrays["close"][: t + 1]
    log_close = np.log(close)
    log_ret = np.diff(log_close)  # 长度 t
    btc_log_ret = np.diff(np.log(btc["close"][: t + 1]))
    take = lambda key, w: arrays[key][t + 1 - w : t + 1]

    ret = lambda h: float(log_close[-1] - log_close[-1 - h])
    vol = lambda w: float(log_ret[-w:].std(ddof=1))
    wick = (
        (take("high", 8) - np.maximum(take("open", 8), take("close", 8)))
        - (np.minimum(take("open", 8), take("close", 8)) - take("low", 8))
    ) / (take("high", 8) - take("low", 8) + EPS)
    ratio_8 = take("taker_buy_quote_volume", 8) / (take("quote_volume", 8) + EPS)
    ratio_24 = take("taker_buy_quote_volume", 24) / (take("quote_volume", 24) + EPS)
    trade_size_8 = take("quote_volume", 8) / (take("count", 8) + 1.0)
    trade_size_72 = take("quote_volume", 72) / (take("count", 72) + 1.0)

    funding = arrays["funding_rate"][: t + 1]
    last_settlement = np.flatnonzero(funding)  # 最近一次非零结算
    funding_last = float(funding[last_settlement[-1]])
    # funding_last 的逐行前向填充序列（窗口 720）
    fl = np.where(funding != 0, funding, np.nan)
    last_index = np.where(np.isnan(fl), -1, np.arange(fl.size))
    last_index = np.maximum.accumulate(last_index)
    fl = np.where(last_index >= 0, funding[np.maximum(last_index, 0)], np.nan)
    fl_window = fl[-720:]

    x, y = btc_log_ret[-168:], log_ret[-168:]
    beta = float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))
    return {
        "ret_4h": ret(4),
        "ret_12h": ret(12),
        "ret_24h": ret(24),
        "ret_72h": ret(72),
        "ret_168h": ret(168),
        "res_mom_24h": ret(24) - beta * (np.log(btc["close"][t]) - np.log(btc["close"][t - 24])),
        "vol_24h": vol(24),
        "vol_168h": vol(168),
        "vol_ratio_24_168": vol(24) / (vol(168) + EPS),
        "wick_asym_8h": float(wick.mean()),
        "taker_buy_ratio_8h": float(ratio_8.mean()),
        "taker_buy_ratio_24h": float(ratio_24.mean()),
        "net_taker_flow_24h": float(
            np.sum(2 * take("taker_buy_quote_volume", 24) - take("quote_volume", 24))
            / (np.sum(take("quote_volume", 24)) + EPS)
        ),
        "avg_trade_size_chg_24h": float(np.log(trade_size_8.mean() / trade_size_72.mean())),
        "funding_last": funding_last,
        "funding_sum_72h": float(funding[-72:].sum()),
        "funding_sum_168h": float(funding[-168:].sum()),
        "funding_zscore_30d": float((fl_window[-1] - np.nanmean(fl_window)) / np.nanstd(fl_window, ddof=1)),
    }


class TestFactorValues:
    def test_all_eighteen_match_reference_implementation(self):
        panel, data = _panel()
        factors = compute_factors(panel)
        assert factors.columns == ["timestamp", "symbol", *PHASE1_FACTORS]
        for symbol in SYMBOLS:
            row = factors.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == factors["timestamp"].max()))
            expected = _reference(data[symbol], data[BTC_SYMBOL])
            actual = {name: row[name][0] for name in PHASE1_FACTORS}
            assert all(value is not None and np.isfinite(value) for value in actual.values()), (symbol, actual)
            for name in PHASE1_FACTORS:
                assert actual[name] == pytest.approx(expected[name], rel=1e-10, abs=1e-14), (symbol, name)

    def test_warmup_rows_are_null(self):
        panel, _ = _panel()
        factors = compute_factors(panel).filter(pl.col("symbol") == "AAA/USDT:USDT")
        for name, first_valid_index in {
            "ret_4h": 4, "ret_12h": 12, "ret_24h": 24, "ret_72h": 72, "ret_168h": 168,
            "res_mom_24h": 168, "vol_24h": 24, "vol_168h": 168, "vol_ratio_24_168": 168,
            "wick_asym_8h": 7, "taker_buy_ratio_8h": 7, "taker_buy_ratio_24h": 23, "net_taker_flow_24h": 23,
            "avg_trade_size_chg_24h": 71, "funding_last": 0, "funding_sum_72h": 71, "funding_sum_168h": 167,
            "funding_zscore_30d": 719,
        }.items():
            nulls = factors[name].is_null()
            assert nulls[:first_valid_index].all(), f"{name}: 前 {first_valid_index} 行应为 null"
            assert nulls[first_valid_index:].sum() == 0, f"{name}: 之后的行不应为 null"

    def test_non_finite_results_become_null(self):
        # 没有任何成交的合约：avg_trade_size 的 8 根 / 72 根均值都是 0 → log(0/0) 置为 null；其余比率型因子保持有限
        panel, _ = _panel()
        dead = panel.filter(pl.col("symbol") == "AAA/USDT:USDT").with_columns(
            pl.lit(0.0).alias("volume"), pl.lit(0.0).alias("quote_volume"), pl.lit(0.0).alias("taker_buy_volume"),
            pl.lit(0.0).alias("taker_buy_quote_volume"), pl.lit(0, dtype=pl.Int64).alias("count"),
        )
        row = compute_factors(pl.concat([panel.filter(pl.col("symbol") != "AAA/USDT:USDT"), dead])).filter(
            (pl.col("symbol") == "AAA/USDT:USDT") & (pl.col("timestamp") == pl.col("timestamp").max())
        )
        assert row["avg_trade_size_chg_24h"][0] is None
        assert row["taker_buy_ratio_24h"][0] == 0.0 and row["net_taker_flow_24h"][0] == 0.0
        assert row["vol_ratio_24_168"][0] is None or np.isfinite(row["vol_ratio_24_168"][0])

    def test_missing_btc_symbol_gives_null_residual(self):
        panel, _ = _panel()
        factors = compute_factors(panel.filter(pl.col("symbol") != BTC_SYMBOL))
        assert factors["res_mom_24h"].null_count() == factors.height

    def test_subset_of_factors(self):
        panel, _ = _panel()
        factors = compute_factors(panel, names=["ret_24h", "funding_last"])
        assert factors.columns == ["timestamp", "symbol", "ret_24h", "funding_last"]
        assert factors.sort(["symbol", "timestamp"]).equals(factors)

    def test_unknown_factor_name(self):
        with pytest.raises(ValueError, match="未注册的因子"):
            compute_factors(_panel()[0], names=["ret_24h", "not_a_factor"])


class TestRegistry:
    def test_eighteen_registered_factors_in_four_groups(self):
        assert len(PHASE1_SPECS) == 18 and len(set(PHASE1_FACTORS)) == 18
        groups = [spec.group for spec in PHASE1_SPECS]
        assert [groups.count(g) for g in "ABCD"] == [6, 4, 4, 4]
        table = REGISTRY.describe()
        assert table.height >= 18 and set(table.columns) == {"name", "group", "description"}
        assert REGISTRY.resolve(None) == list(REGISTRY.names())
        assert REGISTRY.resolve(["ret_24h", "ret_24h"]) == ["ret_24h"]

    def test_config_style_names(self):
        """配置里的 ``names: all`` / 单个因子名是字符串，不能被当成字符序列拆开。"""
        all_names = list(REGISTRY.names())
        assert REGISTRY.resolve("all") == all_names
        assert REGISTRY.resolve(["all"]) == all_names
        assert REGISTRY.resolve("ret_24h") == ["ret_24h"]
        assert REGISTRY.resolve(["ret_4h", "ret_12h"]) == ["ret_4h", "ret_12h"]
        with pytest.raises(ValueError):
            REGISTRY.resolve("nope")
        with pytest.raises(ValueError):
            REGISTRY.resolve(["nope"])


class TestCrossSectionalTransform:
    def test_winsorize_then_rank_zscore_by_hand(self):
        frame = pl.DataFrame(
            {
                "timestamp": [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)] * 5,
                "symbol": ["A", "B", "C", "D", "E"],
                "f": [1.0, 2.0, 3.0, 4.0, 100.0],
            }
        )
        out = cross_sectional_transform(frame, ["f"])
        # median = 3, MAD = 1 → 截断到 [0, 6] → [1, 2, 3, 4, 6] → 秩 1..5 → z = (rank - 3) / sqrt(2)
        std = np.sqrt(2.0)
        assert out["f"].to_list() == pytest.approx([(r - 3.0) / std for r in (1, 2, 3, 4, 5)])

    def test_zero_mad_skips_clipping(self):
        frame = pl.DataFrame(
            {
                "timestamp": [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)] * 5,
                "symbol": ["A", "B", "C", "D", "E"],
                "f": [1.0, 1.0, 1.0, 1.0, 9.0],
            }
        )
        out = cross_sectional_transform(frame, ["f"])
        # 超过半数取值相同 → MAD = 0 → 不截断；四个并列取平均秩 2.5、离群值秩 5 → 均值 3、总体标准差 1
        assert out["f"].to_list() == pytest.approx([-0.5, -0.5, -0.5, -0.5, 2.0])

    def test_missing_and_constant_columns(self):
        frame = pl.DataFrame(
            {
                "timestamp": [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)] * 4,
                "symbol": ["A", "B", "C", "D"],
                "f": [None, 1.0, 2.0, 3.0],
                "g": [5.0, 5.0, 5.0, 5.0],
            }
        )
        out = cross_sectional_transform(frame, ["f", "g"])
        assert out["f"][0] == 0.0  # 缺失填 0
        assert out["f"].to_list()[1:] == pytest.approx([-1.224744871, 0.0, 1.224744871])  # 秩 1..3：(r - 2) / sqrt(2/3)
        assert out["g"].to_list() == [0.0, 0.0, 0.0, 0.0]  # 全部并列 → 0
        assert "timestamp" in out.columns and "__winsor_f" not in out.columns

    def test_each_timestamp_is_independent(self):
        frame = pl.DataFrame(
            {
                "timestamp": [dt.datetime(2024, 1, 1, h, tzinfo=dt.timezone.utc) for h in (0, 0, 0, 8, 8, 8)],
                "symbol": ["A", "B", "C"] * 2,
                "f": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            }
        )
        out = cross_sectional_transform(frame, ["f"])
        first = out.filter(pl.col("timestamp") == dt.datetime(2024, 1, 1, 0, tzinfo=dt.timezone.utc))["f"].to_list()
        second = out.filter(pl.col("timestamp") == dt.datetime(2024, 1, 1, 8, tzinfo=dt.timezone.utc))["f"].to_list()
        assert first == pytest.approx(second)  # 只与同一时间戳内的相对次序有关

    def test_on_synthetic_grid(self):
        panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 60, seed=2).sort(["symbol", "timestamp"])
        grid = compute_factors(panel).filter((pl.col("timestamp").dt.hour() % 8) == 0)
        out = cross_sectional_transform(grid, list(PHASE1_FACTORS), PreprocessParams())
        assert out.height == grid.height
        for name in PHASE1_FACTORS:
            assert out[name].null_count() == 0
            assert np.isfinite(out[name].to_numpy()).all()
            later = out.filter(pl.col("timestamp") >= pl.col("timestamp").max() - dt.timedelta(hours=64))
            means = later.group_by("timestamp").agg(pl.col(name).mean())[name]
            assert means.abs().max() < 1e-9  # 秩 z 分数在截面内均值为 0

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            PreprocessParams(n_mad=0)
        with pytest.raises(ValueError):
            cross_sectional_transform(pl.DataFrame({"timestamp": [1]}), ["missing_col"])
