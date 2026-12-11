"""裁判层规则测试：动态币池、标签、Purged Walk-Forward 切分与指标（含裁判层的防泄露检查）。"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from panel_factory import T0, frame_from_bars, regular_bars
from src.judge.labels import LabelParams, add_rank_labels, add_volatility_scale, rebalance_mask
from src.judge.metrics import (
    ic_summary,
    long_short_spread,
    performance_metrics,
    quantile_monotonic,
    quantile_returns,
    quantile_summary,
    rank_ic_table,
)
from src.judge import splitter
from src.judge.splitter import Fold, WalkForwardParams, add_months, walk_forward_folds
from src.judge.universe import UniverseParams, add_symbol_history, add_universe_mask, bars_in_window

N = 720 + 168  # 888 根：最后一根 t 上正好满足 720 根上市时长，缺线窗口为最后 168 小时
LAST_HOUR = N - 1


def _history(**quote_volumes: float) -> tuple[pl.DataFrame, dict[str, float]]:
    """7 个合约的逐合约历史；``quote_volumes`` 里的合约在最后一根 K 线成交额置 0。"""
    bars = {
        "GOOD/USDT:USDT": regular_bars(N),
        "GAP8/USDT:USDT": regular_bars(N, skip=range(879, 887)),  # 窗口内缺 8 根（保留 t 时刻的 K 线）→ 4.76%
        "GAP9/USDT:USDT": regular_bars(N, skip=range(878, 887)),  # 缺 9 根 → 5.36%
        "YOUNG/USDT:USDT": regular_bars(N, start_hour=169),  # 只有 719 根
        "USDC/USDT:USDT": regular_bars(N),
        "LOWADV/USDT:USDT": regular_bars(N),
        "DEAD/USDT:USDT": regular_bars(N),
    }
    base = {"GAP8/USDT:USDT": 1.1e6, "LOWADV/USDT:USDT": 5e5}

    def quote_volume(symbol: str, hour: int) -> float:
        if symbol in quote_volumes and hour == LAST_HOUR:
            return 0.0
        return base.get(symbol, 1e6)

    return add_symbol_history(frame_from_bars(bars, quote_volume_of=quote_volume), UniverseParams()), base


class TestUniverse:
    def test_rules_at_last_bar(self):
        history, _ = _history(**{"DEAD/USDT:USDT": 0.0})
        grid = history.filter(pl.col("timestamp") == T0 + dt.timedelta(hours=LAST_HOUR))
        out = add_universe_mask(grid, history, UniverseParams())
        tradable = dict(zip(out["symbol"], out["tradable"], strict=True))
        assert tradable == {
            "GOOD/USDT:USDT": True,
            "GAP8/USDT:USDT": True,  # 缺线 8/168 = 4.76% <= 5%
            "GAP9/USDT:USDT": False,  # 缺线 9/168 = 5.36% > 5%
            "YOUNG/USDT:USDT": False,  # 上市 719 根 < 720
            "USDC/USDT:USDT": False,  # 稳定币
            "LOWADV/USDT:USDT": False,  # 日均成交额 1200 万 < 2000 万
            "DEAD/USDT:USDT": False,  # t 时刻成交额为 0
        }
        by_symbol = {row["symbol"]: row for row in out.rows(named=True)}
        assert by_symbol["GOOD/USDT:USDT"]["n_bars_cum"] == N
        assert by_symbol["GOOD/USDT:USDT"]["adv_usd"] == pytest.approx(720 * 1e6 / 30)  # 2400 万
        assert by_symbol["GAP8/USDT:USDT"]["bars_in_window"] == 160
        assert by_symbol["GAP9/USDT:USDT"]["bars_in_window"] == 159
        assert by_symbol["GAP9/USDT:USDT"]["missing_ratio"] == pytest.approx(9 / 168)

    def test_liquidity_top_n_rank(self):
        history, _ = _history()
        grid = history.filter(pl.col("timestamp") == T0 + dt.timedelta(hours=LAST_HOUR))
        out = add_universe_mask(grid, history, UniverseParams(top_n=1))
        ranks = dict(zip(out["symbol"], out["adv_rank"], strict=True))
        assert ranks["GAP8/USDT:USDT"] == 1  # 2640 万最高；GOOD / USDC / DEAD 都是 2400 万（并列，按行序确定名次）
        assert ranks["GOOD/USDT:USDT"] in (2, 3, 4)
        assert out.filter(pl.col("tradable"))["symbol"].to_list() == ["GAP8/USDT:USDT"]

    def test_missing_window_is_time_exact(self):
        bars = {
            "EDGE_IN/USDT:USDT": regular_bars(N, skip=(720,)),  # 缺的这根在窗口 (t-168h, t] 之内
            "EDGE_OUT/USDT:USDT": regular_bars(N, skip=(719,)),  # 恰在窗口左端点之外
        }
        history = add_symbol_history(frame_from_bars(bars), UniverseParams())
        grid = history.filter(pl.col("timestamp") == T0 + dt.timedelta(hours=LAST_HOUR))
        counts = dict(zip(grid["symbol"], bars_in_window(history, grid, 168), strict=True))
        assert counts == {"EDGE_IN/USDT:USDT": 167, "EDGE_OUT/USDT:USDT": 168}

    def test_mask_uses_only_past_data(self):
        history, _ = _history()
        t = T0 + dt.timedelta(hours=LAST_HOUR - 48)
        before = add_universe_mask(history.filter(pl.col("timestamp") == t), history, UniverseParams())
        tampered = history.with_columns(
            pl.when(pl.col("timestamp") > t)
            .then(pl.lit(5e9))
            .otherwise(pl.col("quote_volume"))
            .alias("quote_volume"),
            pl.when(pl.col("timestamp") > t).then(None).otherwise(pl.col("close")).alias("close"),
        ).with_columns(
            ((pl.col("close") > 0) & (pl.col("quote_volume") > 0)).fill_null(False).alias("price_valid")
        )
        after = add_universe_mask(tampered.filter(pl.col("timestamp") == t), tampered, UniverseParams())
        assert before["tradable"].to_list() == after["tradable"].to_list()
        assert before["adv_usd"].to_list() == after["adv_usd"].to_list()
        assert before["bars_in_window"].to_list() == after["bars_in_window"].to_list()

    def test_params_validation(self):
        with pytest.raises(ValueError):
            UniverseParams(max_missing_ratio=1.5)
        with pytest.raises(ValueError):
            UniverseParams(top_n=0)


class TestRebalanceMask:
    def test_offset_grid(self):
        hours = pl.DataFrame({"timestamp": [T0 + dt.timedelta(hours=h) for h in range(48)]})
        at = lambda offset: hours.filter(rebalance_mask(8, offset))["timestamp"].dt.hour().unique().sort().to_list()
        assert at(0) == [0, 8, 16]
        assert at(4) == [4, 12, 20]
        with pytest.raises(ValueError):
            rebalance_mask(8, 8)


class TestLabels:
    @staticmethod
    def _frame() -> pl.DataFrame:
        rows = [  # (symbol, fwd_ret, sigma_vol, tradable)
            ("A", 0.10, 0.02, True),
            ("B", 0.02, 0.01, True),
            ("C", -0.01, 0.01, True),
            ("D", -0.04, 0.02, True),
            ("E", None, 0.01, True),  # 收益缺失
            ("F", 5.0, 0.01, False),  # 不可交易：极端收益不得影响截面中位数
            ("G", 0.03, None, True),  # 波动率缺失
        ]
        return pl.DataFrame(
            {"symbol": [r[0] for r in rows], "timestamp": [T0] * len(rows)},
            schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC")},
        ).with_columns(
            pl.Series("fwd_ret", [r[1] for r in rows], dtype=pl.Float64),
            pl.Series("sigma_vol", [r[2] for r in rows], dtype=pl.Float64),
            pl.Series("tradable", [r[3] for r in rows], dtype=pl.Boolean),
        )

    def test_rank_norm_matches_hand_computation(self):
        out = add_rank_labels(self._frame(), LabelParams())
        label = dict(zip(out["symbol"], out["label"], strict=True))
        # z = (r - median(r)) / sigma，median = 0.005 → z = [4.75, 1.5, -1.5, -2.25]
        # 秩（升序）= [4, 3, 2, 1] → y = 2 (rank - 0.5) / 4 - 1
        assert label == {
            "A": pytest.approx(0.75),
            "B": pytest.approx(0.25),
            "C": pytest.approx(-0.25),
            "D": pytest.approx(-0.75),
            "E": None,
            "F": None,
            "G": None,
        }
        valid = out["label"].drop_nulls()
        assert valid.mean() == pytest.approx(0.0) and valid.abs().max() == pytest.approx(0.75)

    def test_volatility_floor_eps(self):
        frame = pl.DataFrame(
            {"symbol": ["A", "B", "C"], "timestamp": [T0] * 3},
            schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC")},
        ).with_columns(
            pl.Series("fwd_ret", [0.02, 0.01, -0.01]),
            pl.Series("sigma_vol", [0.0, 0.0, 0.0]),  # max(sigma, eps) = eps
            pl.Series("tradable", [True, True, True]),
        )
        out = add_rank_labels(frame, LabelParams(eps=1e-8))
        assert out["label"].to_list() == pytest.approx([2 / 3, 0.0, -2 / 3])  # n=3：y = 2 (rank - 0.5) / 3 - 1

    def test_volatility_scale_from_prices(self):
        # 对数收益率交替 +1% / -1%：168 个值的样本标准差 = 0.01 * sqrt(168 / 167)
        closes = np.exp(np.cumsum([0.0, *[0.01 if h % 2 else -0.01 for h in range(1, 200)]]))
        bars = [(h, float(closes[h]), float(closes[h + 1]), 0.0) for h in range(199)]
        frame = add_volatility_scale(frame_from_bars({"A/USDT:USDT": bars}), LabelParams(vol_window_bars=168))
        sigma = frame["sigma_vol"]
        assert sigma[:168].null_count() == 168  # 不满 168 个收益率之前为 null
        expected = 0.01 * np.sqrt(168 / 167)
        np.testing.assert_allclose(sigma[168:].to_numpy(), expected, rtol=1e-12)


class TestSplitter:
    def test_folds_follow_calendar_months(self):
        start = dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)
        stamps = [start + dt.timedelta(hours=h) for h in range(24 * 456)]  # 2023-01 … 2024-03
        folds = walk_forward_folds(stamps, WalkForwardParams(train_months=12, embargo_hours=24), hold_hours=8)
        assert [f.test_start for f in folds] == [
            dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc),
            dt.datetime(2024, 2, 1, tzinfo=dt.timezone.utc),
            dt.datetime(2024, 3, 1, tzinfo=dt.timezone.utc),
        ]
        assert folds[0].train_start == start
        assert folds[0].train_end == dt.datetime(2023, 12, 31, tzinfo=dt.timezone.utc)  # 测试窗起点前 24h
        assert folds[0].test_end == dt.datetime(2024, 2, 1, tzinfo=dt.timezone.utc)
        assert folds[2].train_start == dt.datetime(2023, 3, 1, tzinfo=dt.timezone.utc)
        assert all(f.n_test_months == 1 for f in folds)

    def test_multi_month_test_window_and_step(self):
        stamps = [dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=d) for d in range(440)]  # 到 2024-03-15
        folds = walk_forward_folds(stamps, WalkForwardParams(test_months=2, step_months=2), hold_hours=8)
        assert [(f.n_test_months, f.test_start.month) for f in folds] == [(2, 1), (1, 3)]  # 最后一段只有 1 个月

    def test_not_enough_history(self):
        stamps = [dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=d) for d in range(300)]
        assert walk_forward_folds(stamps, WalkForwardParams(), hold_hours=8) == []

    def test_embargo_must_cover_hold_hours(self):
        stamps = [dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)]
        with pytest.raises(ValueError):
            walk_forward_folds(stamps, WalkForwardParams(embargo_hours=7), hold_hours=8)

    def test_masks_and_purge(self):
        utc = dt.timezone.utc
        stamps = [
            dt.datetime(2023, 12, 30, 16, tzinfo=utc),
            dt.datetime(2023, 12, 30, 23, tzinfo=utc),
            dt.datetime(2023, 12, 31, 0, tzinfo=utc),  # 落在 24h 隔离期内
            dt.datetime(2024, 1, 1, 0, tzinfo=utc),  # 测试窗第一个样本
        ]
        frame = pl.DataFrame({"timestamp": stamps}, schema={"timestamp": pl.Datetime("ms", "UTC")}).with_columns(
            (pl.col("timestamp") + dt.timedelta(hours=9)).alias("label_end_ts")
        )
        fold = Fold(
            index=0,
            train_start=dt.datetime(2023, 1, 1, tzinfo=utc),
            train_end=dt.datetime(2023, 12, 31, tzinfo=utc),
            test_start=dt.datetime(2024, 1, 1, tzinfo=utc),
            test_end=dt.datetime(2024, 2, 1, tzinfo=utc),
            n_test_months=1,
        )
        assert frame.filter(splitter.train_mask(fold))["timestamp"].to_list() == stamps[:2]
        assert frame.filter(splitter.test_mask(fold))["timestamp"].to_list() == stamps[3:]
        # 标签跨界（右端不早于测试窗起点）的样本即使信号时刻在训练窗内也要剔除
        leaked = frame.with_columns(
            pl.when(pl.col("timestamp") == stamps[1]).then(dt.datetime(2024, 1, 1, 1, tzinfo=utc)).otherwise(pl.col("label_end_ts")).alias("label_end_ts")
        )
        assert leaked.filter(splitter.train_mask(fold))["timestamp"].to_list() == stamps[:1]

    def test_add_months(self):
        assert add_months(2023, 12, 1) == (2024, 1)
        assert add_months(2024, 1, -12) == (2023, 1)
        assert add_months(2023, 1, -1) == (2022, 12)


class TestMetrics:
    def test_performance_metrics(self):
        ppy = 1095.0
        perf = performance_metrics(np.array([0.01, -0.02, 0.03]), ppy)
        total = 1.01 * 0.98 * 1.03
        assert perf["ann_return"] == pytest.approx(total ** (ppy / 3) - 1.0)
        r = np.array([0.01, -0.02, 0.03])
        assert perf["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(ppy))
        assert perf["max_drawdown"] == pytest.approx(0.98 - 1.0)  # 第二期从 1.01 回落到 0.9898 → -2%
        assert perf["win_rate"] == pytest.approx(2 / 3)
        assert performance_metrics(np.array([]), ppy)["n_periods"] == 0

    def test_rank_ic(self):
        preds = pl.DataFrame(
            {"timestamp": [T0] * 4, "score": [1.0, 2.0, 3.0, 4.0], "fwd_ret": [1.0, 2.0, 4.0, 3.0]}
        )
        table = rank_ic_table(preds)
        assert table["rank_ic"][0] == pytest.approx(0.8)  # 秩 [1,2,3,4] vs [1,2,4,3]
        summary = ic_summary(table["rank_ic"], 1095.0)
        assert summary["mean_rank_ic"] == pytest.approx(0.8) and summary["n_periods"] == 1

    def test_quantiles(self):
        scores = [float(i) for i in range(10)]
        rets = [0.01 * (i - 4.5) for i in range(10)]  # 与分数同向
        preds = pl.DataFrame({"timestamp": [T0] * 10, "score": scores, "fwd_ret": rets})
        quantiles = quantile_returns(preds, n_groups=5)
        assert quantiles["group"].to_list() == [1, 2, 3, 4, 5]  # 每个 (截面, 组) 一行：10 个合约每组 2 个
        assert quantiles.filter(pl.col("group") == 1)["ret"][0] == pytest.approx(-0.040)  # 分数最低的 2 个：-0.045, -0.035
        assert quantiles["cs_mean"][0] == pytest.approx(0.0)
        summary = quantile_summary(quantiles, 1095.0)
        assert summary["group"].to_list() == [1, 2, 3, 4, 5]
        assert summary["mean_ret"].to_list() == pytest.approx([-0.040, -0.020, 0.0, 0.020, 0.040])
        assert summary["mean_excess"].to_list() == pytest.approx([-0.040, -0.020, 0.0, 0.020, 0.040])  # 截面均值为 0
        assert quantile_monotonic(summary) is True
        assert long_short_spread(quantiles)[0] == pytest.approx(0.080)
        # 反向样本：不单调
        reversed_preds = pl.DataFrame({"timestamp": [T0] * 10, "score": scores, "fwd_ret": rets[::-1]})
        assert quantile_monotonic(quantile_summary(quantile_returns(reversed_preds, 5), 1095.0)) is False

    def test_empty_inputs(self):
        empty = pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), "score": pl.Float64, "fwd_ret": pl.Float64})
        assert rank_ic_table(empty).height == 0
        assert ic_summary(np.array([]), 1095.0)["mean_rank_ic"] != ic_summary(np.array([]), 1095.0)["mean_rank_ic"]
        assert quantile_summary(quantile_returns(empty), 1095.0).height == 0
        assert long_short_spread(quantile_returns(empty)).size == 0
