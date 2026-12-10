"""裁判层账务单元测试：资金费率方向、持仓期资金费率窗口、漂移权重、换手与扣费公式、账本与压力测试。

期望值全部用独立的 Python 算术从公式手工推出，不借助被测模块。
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from panel_factory import T0, frame_from_bars, outcomes_frame
from src.judge.backtester import CostParams, drift_weights, period_pnl, run_backtest, turnover
from src.judge.labels import LabelParams, add_forward_returns, rebalance_mask
from src.judge.metrics import performance_metrics, periods_per_year, stress_table
from src.judge.portfolio import PortfolioParams, build_target_weights

H8 = dt.timedelta(hours=8)


# --------------------------------------------------------------------------------------
# 资金费率方向
# --------------------------------------------------------------------------------------
class TestFundingDirection:
    def test_long_pays_positive_funding(self):
        gross, funding = period_pnl(np.array([0.1]), np.array([0.0]), np.array([0.001]))
        assert gross == pytest.approx(0.0)
        assert funding == pytest.approx(1e-4)  # 资金费率收支为正 → 净损益 = gross - funding 为负：多头付息
        assert gross - funding == pytest.approx(-1e-4)

    def test_short_receives_positive_funding(self):
        gross, funding = period_pnl(np.array([-0.1]), np.array([0.0]), np.array([0.001]))
        assert funding == pytest.approx(-1e-4)  # 空头收息
        assert gross - funding == pytest.approx(1e-4)

    def test_negative_funding_reversed(self):
        assert period_pnl(np.array([0.1]), np.array([0.0]), np.array([-0.002]))[1] == pytest.approx(-2e-4)
        assert period_pnl(np.array([-0.1]), np.array([0.0]), np.array([-0.002]))[1] == pytest.approx(2e-4)

    def test_dollar_neutral_book_pays_the_funding_spread(self):
        weights = np.array([0.5, -0.5])
        gross, funding = period_pnl(weights, np.array([0.0, 0.0]), np.array([0.0001, 0.0003]))
        assert funding == pytest.approx(0.5 * 0.0001 - 0.5 * 0.0003)  # 多头付 0.01%，空头收 0.03%


class TestFundingWindow:
    """F_{i,t} = 持仓周期 (t+1, t+1+H] 内结算的累计资金费率（K 线时间戳 = 开盘时间）。"""

    @staticmethod
    def _funding_at(offset_hours: int, signal_hour: int, *, hold_hours: int = 8) -> tuple[float, float]:
        rates = {h: 0.001 * (h // 8 + 1) for h in range(0, 64, 8)}  # 00:00 → 0.001, 08:00 → 0.002, ...
        bars = [(h, 100.0 + h, 101.0 + h, rates.get(h, 0.0)) for h in range(64)]
        history = frame_from_bars({"A/USDT:USDT": bars})
        grid = history.filter(rebalance_mask(8, offset_hours) & (pl.col("timestamp") == T0 + dt.timedelta(hours=signal_hour)))
        out = add_forward_returns(grid, history, LabelParams(hold_hours=hold_hours))
        return out["fwd_ret"][0], out["funding_hold"][0]

    def test_offset0_signal_at_0000_captures_0800_settlement_only(self):
        r, funding = self._funding_at(0, 0)
        assert funding == pytest.approx(0.002)  # (01:00, 09:00]：不含 00:00 的结算，含 08:00 的结算
        assert r == pytest.approx(109.0 / 101.0 - 1.0)

    def test_offset0_signal_at_0800(self):
        assert self._funding_at(0, 8)[1] == pytest.approx(0.003)

    def test_offset4_signal_at_0400(self):
        assert self._funding_at(4, 4)[1] == pytest.approx(0.002)  # (05:00, 13:00]

    def test_hold_24h_captures_three_settlements(self):
        assert self._funding_at(0, 0, hold_hours=24)[1] == pytest.approx(0.002 + 0.003 + 0.004)


class TestForwardReturn:
    def test_entry_and_exit_are_exact_timestamps(self):
        bars = [(h, 100.0 + h, 100.5 + h, 0.0) for h in range(24)]
        history = frame_from_bars({"A/USDT:USDT": bars})
        grid = history.filter(pl.col("timestamp") == T0)
        out = add_forward_returns(grid, history, LabelParams(hold_hours=8))
        assert out["fwd_ret"][0] == pytest.approx(109.0 / 101.0 - 1.0)  # t+1 开盘建仓，t+9 开盘平仓
        assert out["label_end_ts"][0] == T0 + dt.timedelta(hours=9)

    def test_missing_entry_or_exit_bar_gives_null(self):
        full = [(h, 100.0 + h, 100.5 + h, 0.0) for h in range(24)]
        for missing_hour in (1, 9):
            history = frame_from_bars({"A/USDT:USDT": [b for b in full if b[0] != missing_hour]})
            grid = history.filter(pl.col("timestamp") == T0)
            out = add_forward_returns(grid, history, LabelParams())
            assert out["fwd_ret"][0] is None

    def test_missing_interior_bar_does_not_change_return(self):
        full = [(h, 100.0 + h, 100.5 + h, 0.0001 if h in (2, 5, 9) else 0.0) for h in range(24)]
        history = frame_from_bars({"A/USDT:USDT": [b for b in full if b[0] != 5]})
        grid = history.filter(pl.col("timestamp") == T0)
        out = add_forward_returns(grid, history, LabelParams())
        assert out["fwd_ret"][0] == pytest.approx(109.0 / 101.0 - 1.0)
        assert out["funding_hold"][0] == pytest.approx(0.0001 + 0.0001)  # 只累计实际存在的结算（05:00 的那根缺失）

    def test_vwap_execution(self):
        bars = [(h, 100.0 + h, 101.0 + h, 0.0) for h in range(12)]
        # volume = 1、quote_volume = close → vwap = close：第 h 小时的 close 为 101 + h
        history = frame_from_bars({"A/USDT:USDT": bars}, quote_volume_of=lambda symbol, hour: 101.0 + hour)
        grid = history.filter(pl.col("timestamp") == T0)
        out = add_forward_returns(grid, history, LabelParams(exec_price="vwap"))
        assert out["fwd_ret"][0] == pytest.approx(110.0 / 102.0 - 1.0)  # t+1 的 vwap 建仓，t+9 的 vwap 平仓

    def test_invalid_exec_price_mode(self):
        with pytest.raises(ValueError):
            LabelParams(exec_price="close")


# --------------------------------------------------------------------------------------
# 漂移权重 / 换手 / 扣费
# --------------------------------------------------------------------------------------
class TestDriftAndTurnover:
    W = np.array([0.05, 0.05, -0.05, -0.05])
    R = np.array([0.10, -0.02, 0.04, -0.06])

    def test_drift_weights_formula(self):
        gross = 0.05 * 0.10 + 0.05 * (-0.02) + (-0.05) * 0.04 + (-0.05) * (-0.06)
        expected = np.array([0.05 * 1.10, 0.05 * 0.98, -0.05 * 1.04, -0.05 * 0.94]) / (1.0 + gross)
        assert gross == pytest.approx(0.005)
        np.testing.assert_allclose(drift_weights(self.W, self.R), expected, rtol=0, atol=1e-15)
        assert drift_weights(self.W, self.R).sum() == pytest.approx(gross / (1.0 + gross))  # 漂移后净敞口

    def test_zero_returns_leave_weights_unchanged(self):
        np.testing.assert_array_equal(drift_weights(self.W, np.zeros(4)), self.W)

    def test_turnover_from_flat_is_gross_exposure(self):
        new_w = np.array([0.5, -0.5])
        assert turnover([], np.array([]), ["A", "B"], new_w) == pytest.approx(1.0)

    def test_turnover_is_sum_of_absolute_weight_changes_on_union(self):
        turn = turnover(["A", "B"], np.array([0.6, -0.4]), ["A", "C"], np.array([0.5, -0.5]))
        assert turn == pytest.approx(0.1 + 0.4 + 0.5)

    def test_no_rebalance_has_zero_turnover(self):
        assert turnover(["A", "B"], np.array([0.6, -0.4]), ["A", "B"], np.array([0.6, -0.4])) == pytest.approx(0.0)


# --------------------------------------------------------------------------------------
# 账本
# --------------------------------------------------------------------------------------
class TestLedger:
    C = 0.0008

    def _run(self):
        t0, t1, t2 = T0, T0 + H8, T0 + 2 * H8
        targets = pl.DataFrame(
            {"timestamp": [t0, t0, t2, t2], "symbol": ["A", "B", "A", "C"], "weight": [0.5, -0.5, 0.5, -0.5]},
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "weight": pl.Float64},
        )
        outcomes = outcomes_frame(
            [
                (t0, "A", 0.10, 0.001),
                (t0, "B", -0.04, 0.002),
                (t1, "A", 0.0, 0.001),  # t1 不调仓：延续漂移后的持仓
                (t1, "B", 0.0, 0.001),
                (t2, "A", 0.01, 0.0),
                (t2, "C", 0.0, 0.0),
            ]
        )
        return run_backtest(targets, outcomes, CostParams(self.C, (0.0005, 0.0008, 0.0010, 0.0015)), freq_hours=8)

    def test_ledger_matches_hand_computed_numbers(self):
        result = self._run()
        ledger = result.ledger
        assert ledger.height == 4  # 3 个调仓时刻 + 最后一期的期末入账

        # 期 0：A +0.5 (r=+10%, F=+0.1%), B -0.5 (r=-4%, F=+0.2%)
        gross_0 = 0.5 * 0.10 - 0.5 * (-0.04)
        funding_0 = 0.5 * 0.001 - 0.5 * 0.002  # 多头付 0.01%，空头收 0.02%
        assert gross_0 == pytest.approx(0.07)
        assert funding_0 == pytest.approx(-0.0005)
        drifted_a = 0.5 * 1.10 / 1.07
        drifted_b = -0.5 * 0.96 / 1.07
        # 期 1（延续持仓，r=0）：只承担资金费率
        funding_1 = drifted_a * 0.001 + drifted_b * 0.001
        # 期 2 调仓：A 加回 0.5，B 平仓，C 开空 0.5
        turn_2 = abs(0.5 - drifted_a) + abs(0.0 - drifted_b) + abs(-0.5 - 0.0)  # A 加回、B 平仓、C 开空

        rows = ledger.rows(named=True)
        assert rows[0]["gross_ret"] == pytest.approx(0.0) and rows[0]["funding_ret"] == pytest.approx(0.0)
        assert rows[0]["turnover"] == pytest.approx(1.0) and rows[0]["rebalanced"] is True
        assert rows[1]["gross_ret"] == pytest.approx(gross_0)
        assert rows[1]["funding_ret"] == pytest.approx(funding_0)
        assert rows[1]["turnover"] == pytest.approx(0.0) and rows[1]["rebalanced"] is False
        assert rows[2]["gross_ret"] == pytest.approx(0.0)
        assert rows[2]["funding_ret"] == pytest.approx(funding_1)
        assert rows[2]["turnover"] == pytest.approx(turn_2)
        assert rows[3]["timestamp"] == T0 + 3 * H8  # 最后一期在期末入账
        assert rows[3]["gross_ret"] == pytest.approx(0.5 * 0.01)
        assert rows[3]["turnover"] == pytest.approx(0.0)

        # 净值：PnL_t = gross_t - funding_t - c * turnover_t，逐期复利
        expected_nav = 1.0
        for row in rows:
            expected_nav *= 1.0 + row["gross_ret"] - row["funding_ret"] - self.C * row["turnover"]
        assert ledger["nav"][-1] == pytest.approx(expected_nav, rel=1e-12)
        np.testing.assert_allclose(result.nav[self.C], ledger["nav"].to_numpy())

    def test_cost_formula_is_linear_in_turnover(self):
        result = self._run()
        table = stress_table(result)
        assert table["cost_one_way"].to_list() == [0.0005, 0.0008, 0.0010, 0.0015]
        base = table.filter(pl.col("cost_one_way") == 0.0008).row(0, named=True)
        stress = table.filter(pl.col("cost_one_way") == 0.0015).row(0, named=True)
        # 0.15% 档比 0.08% 档每期多扣 (0.0015 - 0.0008) * 换手
        avg_turn = result.ledger["turnover"].mean()
        assert base["avg_turnover"] == pytest.approx(avg_turn)
        assert stress["ann_return"] < base["ann_return"]
        # 用逐期净收益独立重算夏普
        ledger = result.ledger
        net = ledger["gross_ret"].to_numpy() - ledger["funding_ret"].to_numpy() - 0.0015 * ledger["turnover"].to_numpy()
        ppy = periods_per_year(8)
        assert ppy == pytest.approx(1095.0)
        assert stress["sharpe"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(ppy))
        assert stress["total_return"] == pytest.approx(np.prod(1.0 + net))

    def test_higher_cost_never_improves_performance(self):
        table = stress_table(self._run())
        returns = table["ann_return"].to_list()
        assert returns == sorted(returns, reverse=True)

    def test_zero_cost_removes_only_turnover_charge(self):
        result = self._run()
        ledger = result.ledger
        zero = ledger["gross_ret"].to_numpy() - ledger["funding_ret"].to_numpy()
        assert performance_metrics(zero, periods_per_year(8))["ann_return"] > performance_metrics(
            ledger["net_ret"].to_numpy(), periods_per_year(8)
        )["ann_return"]

    def test_empty_outcomes(self):
        empty = outcomes_frame([])
        result = run_backtest(pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "weight": pl.Float64}), empty, CostParams(), freq_hours=8)
        assert result.ledger.height == 0 and result.nav[0.0008].size == 0

    def test_gap_in_timeline_resets_positions(self):
        # 两个截面相隔 16h（≠ 调仓周期）：视为期间已清仓，第二次建仓按全额换手计
        t0, t2 = T0, T0 + 2 * H8
        targets = pl.DataFrame(
            {"timestamp": [t0, t2], "symbol": ["A", "A"], "weight": [0.5, 0.5]},
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "weight": pl.Float64},
        )
        outcomes = outcomes_frame([(t0, "A", 0.0, 0.0), (t2, "A", 0.0, 0.0)])
        ledger = run_backtest(targets, outcomes, CostParams(), freq_hours=8).ledger
        assert ledger["turnover"].to_list() == pytest.approx([1.0 * 0.5, 0.5, 0.0])  # 首次 0.5；时间轴断裂后重新建仓 0.5；期末 0

    def test_explicit_timeline_carries_positions_through_empty_cross_section(self):
        # 显式时间轴上 t1 没有任何样本（如全市场停摆）：不调仓、换手 0、该期损益按 0 计，
        # 持仓按漂移权重延续到 t2；t2 的换手相对漂移后的权重计算，而不是推倒重来
        t0, t1, t2 = T0, T0 + H8, T0 + 2 * H8
        targets = pl.DataFrame(
            {"timestamp": [t0, t2], "symbol": ["A", "A"], "weight": [0.5, 0.5]},
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "weight": pl.Float64},
        )
        outcomes = outcomes_frame([(t0, "A", 0.10, 0.001), (t2, "A", 0.0, 0.0)])
        ledger = run_backtest(targets, outcomes, CostParams(), freq_hours=8, timeline=[t0, t1, t2]).ledger
        rows = ledger.rows(named=True)
        assert [r["rebalanced"] for r in rows] == [True, False, True, False]
        assert [r["timestamp"] for r in rows] == [t0, t1, t2, t2 + H8]
        assert rows[1]["gross_ret"] == pytest.approx(0.5 * 0.10)  # t0 建仓的持仓在 (t0, t1] 的损益
        assert rows[1]["funding_ret"] == pytest.approx(0.5 * 0.001)
        assert rows[1]["turnover"] == pytest.approx(0.0)
        assert rows[2]["gross_ret"] == pytest.approx(0.0)  # 延续持仓期间没有行情：损益按 0 计
        drifted = 0.5 * 1.10 / (1.0 + 0.5 * 0.10)  # w_drift = w (1 + r) / (1 + Σ w r)
        assert rows[2]["turnover"] == pytest.approx(abs(0.5 - drifted))
        assert rows[2]["n_long"] == 1 and rows[2]["gross_exposure"] == pytest.approx(0.5)
        # 不给时间轴时，t0 → t2 相隔 16h 视为时间轴断裂（清仓后重建）
        gap = run_backtest(targets, outcomes, CostParams(), freq_hours=8).ledger
        assert gap.height == 3 and gap["turnover"].to_list() == pytest.approx([0.5, 0.5, 0.0])


class TestPortfolioWeights:
    def _scores(self, timestamps, scores: dict[str, list[float | None]], **extra):
        frame = pl.DataFrame(
            [(ts, s, v) for i, ts in enumerate(timestamps) for s, values in scores.items() for v in [values[i]]],
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64},
            orient="row",
        )
        n = frame.height
        return frame.with_columns(
            pl.Series("tradable", [True] * n, dtype=pl.Boolean),
            pl.Series("exec_ok", [True] * n, dtype=pl.Boolean),
            pl.Series("sigma_vol", [extra.get("sigma", 0.01)] * n, dtype=pl.Float64),
        )

    def test_dollar_neutral_top_bottom_k(self):
        names = [f"S{i:02d}/USDT:USDT" for i in range(30)]
        scores = {s: [float(i)] for i, s in enumerate(names)}
        result = build_target_weights(self._scores([T0], scores), PortfolioParams())
        weights = result.weights
        assert weights.height == 20
        longs = weights.filter(pl.col("side") == 1)
        shorts = weights.filter(pl.col("side") == -1)
        assert set(longs["symbol"]) == set(names[-10:])  # 分数最高的 10 个做多
        assert set(shorts["symbol"]) == set(names[:10])  # 分数最低的 10 个做空
        assert longs["weight"].sum() == pytest.approx(0.5)
        assert shorts["weight"].sum() == pytest.approx(-0.5)
        assert set(longs["weight"].unique().to_list()) == pytest.approx([0.05])

    def test_buffer_keeps_positions_until_rank_exit_k(self):
        names = [f"S{i:02d}/USDT:USDT" for i in range(30)]
        # 第一期分数 = i：S29 … S20 为多头，S09 … S00 为空头。
        # 第二期只动三个合约：S19（原第 11 名，未持有）升到第 3 名 → 进入前 10，开仓；
        # S29（原第 1 名）跌到第 12 名（<= exit_k=15）→ 继续持有；S28（原第 2 名）跌到第 16 名 → 平仓。
        moved = {19: 25.5, 29: 16.5, 28: 13.5}
        scores = {s: [float(i), moved.get(i, float(i))] for i, s in enumerate(names)}
        result = build_target_weights(
            self._scores([T0, T0 + H8], scores), PortfolioParams(k=10, enter_k=10, exit_k=15)
        )
        longs_t1 = set(result.weights.filter((pl.col("timestamp") == T0 + H8) & (pl.col("side") == 1))["symbol"])
        assert names[29] in longs_t1  # 第 12 名：保留
        assert names[28] not in longs_t1  # 第 16 名：平仓
        assert names[19] in longs_t1  # 第 3 名：新开
        assert len(longs_t1) == 10
        assert result.log["n_long"].to_list() == [10, 10]

    def test_missing_score_or_not_tradable_forces_exit(self):
        names = [f"S{i:02d}/USDT:USDT" for i in range(30)]
        scores = {s: [float(i), float(i)] for i, s in enumerate(names)}
        frame = self._scores([T0, T0 + H8], scores)
        frame = frame.with_columns(
            pl.when((pl.col("timestamp") == T0 + H8) & (pl.col("symbol") == names[29])).then(None).otherwise(pl.col("score")).alias("score"),
            pl.when((pl.col("symbol") == names[28])).then(False).otherwise(pl.col("tradable")).alias("tradable"),
        )
        result = build_target_weights(frame, PortfolioParams())
        longs_t1 = set(result.weights.filter((pl.col("timestamp") == T0 + H8) & (pl.col("side") == 1))["symbol"])
        assert names[29] not in longs_t1 and names[28] not in longs_t1  # 分数缺失 / 不可交易 → 强制平仓
        assert len(longs_t1) == 10

    def test_small_universe_skips_rebalance(self):
        names = [f"S{i:02d}/USDT" + ":USDT" for i in range(30)]
        scores = {s: [float(i), float(i)] for i, s in enumerate(names)}
        frame = self._scores([T0, T0 + H8], scores)
        # 第二期只有一个合约可交易（如全市场停摆小时）→ 不调仓
        frame = frame.with_columns(
            pl.when((pl.col("timestamp") == T0 + H8) & (pl.col("symbol") != names[0])).then(False).otherwise(pl.col("tradable")).alias("tradable")
        )
        result = build_target_weights(frame, PortfolioParams())
        assert result.weights.filter(pl.col("timestamp") == T0 + H8).height == 0
        assert result.log["rebalanced"].to_list() == [True, False]

    def test_inv_vol_weights_respect_cap(self):
        names = [f"S{i:02d}/USDT:USDT" for i in range(30)]
        scores = {s: [float(i)] for i, s in enumerate(names)}
        frame = self._scores([T0], scores)
        # 多头侧：一个合约波动率极低（1/σ 很大）→ 触及 10% 上限；空头侧波动率相同 → 等权
        frame = frame.with_columns(
            pl.when(pl.col("symbol") == names[29]).then(1e-6).otherwise(0.01).alias("sigma_vol")
        )
        weights = build_target_weights(frame, PortfolioParams(weighting="inv_vol", max_abs_weight=0.10)).weights
        longs = weights.filter(pl.col("side") == 1)
        assert longs.filter(pl.col("symbol") == names[29])["weight"][0] == pytest.approx(0.10)
        others = longs.filter(pl.col("symbol") != names[29])["weight"]
        assert others.max() == pytest.approx(0.4 / 9)  # 剩余 0.4 在其余 9 个等波动合约间均分
        assert longs["weight"].sum() == pytest.approx(0.5)
        shorts = weights.filter(pl.col("side") == -1)
        assert shorts["weight"].to_list() == pytest.approx([-0.05] * 10)

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            PortfolioParams(weighting="sqrt_vol")
        with pytest.raises(ValueError):  # inv_vol 模式缺少 sigma_vol 列
            build_target_weights(
                self._scores([T0], {"A": [1.0]}).drop("sigma_vol"), PortfolioParams(weighting="inv_vol")
            )
        with pytest.raises(ValueError):  # 缺少必需列
            build_target_weights(self._scores([T0], {"A": [1.0]}).drop("exec_ok"), PortfolioParams())