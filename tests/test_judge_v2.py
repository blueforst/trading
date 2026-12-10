"""阶段一 v2 裁判层扩展的单元测试（docs/PHASE1_V2_SPEC.md 1.1 / 1.2）。

* ``target_mode="net_funding"``：``net_fwd_ret = fwd_ret − funding_hold`` 与秩归一化的手工算术核对，账本口径不受影响；
* ``score_ema_alpha``：平滑递推的手工核对、未调仓截面 / 上一期缺失的口径，以及篡改未来不改变历史（前缀不变性）；
* ``short_min_funding``：边界（严格小于才拦）、已持空头按 ``exit_k`` 管理、候选不足时的权重，以及防泄露。

期望值全部用独立的 Python 算术从公式手工推出，不借助被测模块。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from panel_factory import T0, frame_from_bars
from src.judge.backtester import CostParams, run_backtest
from src.judge.labels import LabelParams, add_forward_returns, add_rank_labels, rebalance_mask
from src.judge.portfolio import PortfolioParams, build_target_weights, ema_update, select_side

H8 = dt.timedelta(hours=8)
A, B = "A/USDT:USDT", "B/USDT:USDT"
NAMES = [f"S{i:02d}/USDT:USDT" for i in range(30)]  # 命名顺序与分数顺序一致：S00 最低 … S29 最高


def make_scores(
    timestamps: list[dt.datetime],
    scores: dict[str, list[float | None]],
    *,
    funding_last: dict[str, list[float | None]] | None = None,
    tradable: dict[str, list[bool]] | None = None,
    sigma: float | dict[str, list[float]] = 0.01,
) -> pl.DataFrame:
    """每个截面每个合约一行：``score``（``None`` 表示缺失）、``funding_last``（缺省全为 null）、``tradable``、``exec_ok``、``sigma_vol``。"""
    rows = []
    for i, ts in enumerate(timestamps):
        for symbol, values in scores.items():
            sig = sigma[symbol][i] if isinstance(sigma, dict) else sigma
            rows.append(
                (
                    ts,
                    symbol,
                    values[i],
                    (tradable or {}).get(symbol, [True] * len(timestamps))[i],
                    True,
                    sig,
                    None if funding_last is None else funding_last[symbol][i],
                )
            )
    return pl.DataFrame(
        rows,
        orient="row",
        schema={
            "timestamp": pl.Datetime("ms", "UTC"),
            "symbol": pl.String,
            "score": pl.Float64,
            "tradable": pl.Boolean,
            "exec_ok": pl.Boolean,
            "sigma_vol": pl.Float64,
            "funding_last": pl.Float64,
        },
    )


def side_of(result, ts: dt.datetime, side: int) -> list[str]:
    return sorted(result.weights.filter((pl.col("timestamp") == ts) & (pl.col("side") == side))["symbol"])


def constant_scores(value_of: dict[str, float], periods: int) -> dict[str, list[float]]:
    """每个合约在各个截面取同一个分数；``value_of`` 缺省为合约的序号。"""
    return {s: [float(value_of.get(s, i))] * periods for i, s in enumerate(NAMES)}


# --------------------------------------------------------------------------------------
# target_mode = net_funding
# --------------------------------------------------------------------------------------
class TestNetFundingTarget:
    @staticmethod
    def _rates() -> dict[int, float]:
        return {h: 0.001 * (h // 8 + 1) for h in range(0, 64, 8)}  # 00:00 → 0.001, 08:00 → 0.002, 16:00 → 0.003 …

    @classmethod
    def _history(cls) -> pl.DataFrame:
        bars = [(h, 100.0 + h, 101.0 + h, cls._rates().get(h, 0.0)) for h in range(64)]
        return frame_from_bars({A: bars})

    @classmethod
    def _returns(cls, signal_hour: int, hold_hours: int = 8, **params) -> pl.DataFrame:
        history = cls._history()
        grid = history.filter(rebalance_mask(8, 0) & (pl.col("timestamp") == T0 + dt.timedelta(hours=signal_hour)))
        return add_forward_returns(grid, history, LabelParams(hold_hours=hold_hours, **params))

    def test_net_return_is_price_return_minus_funding(self):
        out = self._returns(0, target_mode="net_funding")
        price_return = 109.0 / 101.0 - 1.0  # t+1 开盘 101 建仓，t+9 开盘 109 平仓
        assert out["funding_hold"][0] == pytest.approx(0.002)  # (01:00, 09:00] 内只有 08:00 一次结算
        assert out["net_fwd_ret"][0] == pytest.approx(price_return - 0.002)
        assert out["net_fwd_ret"][0] != pytest.approx(price_return)  # 确实扣掉了资金费率

    def test_signal_at_0800(self):
        out = self._returns(8, target_mode="net_funding")
        assert out["funding_hold"][0] == pytest.approx(0.003)  # (09:00, 17:00]：16:00 的结算
        assert out["net_fwd_ret"][0] == pytest.approx(117.0 / 109.0 - 1.0 - 0.003)

    def test_hold_24h_sums_three_settlements(self):
        out = self._returns(0, hold_hours=24, target_mode="net_funding")
        funding = 0.002 + 0.003 + 0.004  # 08:00 / 16:00 / 次日 00:00
        assert out["funding_hold"][0] == pytest.approx(funding)
        assert out["net_fwd_ret"][0] == pytest.approx(125.0 / 101.0 - 1.0 - funding)
        assert out["label_end_ts"][0] == T0 + dt.timedelta(hours=25)

    def test_price_mode_is_unchanged_and_adds_no_column(self):
        price = self._returns(0, target_mode="price")
        default = self._returns(0)
        net = self._returns(0, target_mode="net_funding")
        assert "net_fwd_ret" not in price.columns and "net_fwd_ret" not in default.columns
        assert_frame_equal(price, default, check_exact=True)
        # 两种口径下 fwd_ret / funding_hold / label_end_ts 完全相同，只是多了一列
        assert_frame_equal(net.select(price.columns), price, check_exact=True)
        assert net.columns == price.columns + ["net_fwd_ret"]

    def test_missing_entry_or_exit_bar_gives_null_net_return(self):
        for missing_hour in (1, 9):
            history = self._history().filter(pl.col("timestamp") != T0 + dt.timedelta(hours=missing_hour))
            grid = history.filter(pl.col("timestamp") == T0)
            out = add_forward_returns(grid, history, LabelParams(target_mode="net_funding"))
            assert out["fwd_ret"][0] is None and out["net_fwd_ret"][0] is None

    def test_missing_interior_settlement_bar_is_not_counted(self):
        # 08:00 那根 K 线缺失：其结算不计入（与账本的口径一致）
        history = self._history().filter(pl.col("timestamp") != T0 + dt.timedelta(hours=8))
        grid = history.filter(pl.col("timestamp") == T0)
        out = add_forward_returns(grid, history, LabelParams(target_mode="net_funding"))
        assert out["funding_hold"][0] == pytest.approx(0.0)
        assert out["net_fwd_ret"][0] == pytest.approx(109.0 / 101.0 - 1.0)

    @staticmethod
    def _frame() -> pl.DataFrame:
        rows = [  # (symbol, fwd_ret, funding_hold, sigma_vol, tradable)
            (A, 0.10, 0.00, 0.02, True),
            (B, 0.02, 0.05, 0.01, True),
            ("C/USDT:USDT", -0.01, -0.04, 0.01, True),
            ("D/USDT:USDT", -0.04, 0.00, 0.02, True),
            ("E/USDT:USDT", None, 0.01, 0.01, True),  # 收益缺失：即使有资金费率，净收益同样缺失
            ("F/USDT:USDT", 5.0, -0.5, 0.01, False),  # 不可交易：极端值不得影响截面中位数
            ("G/USDT:USDT", 0.03, 0.00, None, True),  # 波动率缺失
        ]
        frame = pl.DataFrame(
            {"symbol": [r[0] for r in rows], "timestamp": [T0] * len(rows)},
            schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC")},
        ).with_columns(
            pl.Series("fwd_ret", [r[1] for r in rows], dtype=pl.Float64),
            pl.Series("funding_hold", [r[2] for r in rows], dtype=pl.Float64),
            pl.Series("sigma_vol", [r[3] for r in rows], dtype=pl.Float64),
            pl.Series("tradable", [r[4] for r in rows], dtype=pl.Boolean),
        )
        # 手工算出的净收益列 r − F（r 缺失时仍为缺失）
        return frame.with_columns(
            pl.when(pl.col("fwd_ret").is_not_null())
            .then(pl.col("fwd_ret") - pl.col("funding_hold"))
            .otherwise(None)
            .alias("net_fwd_ret")
        )

    NET_LABEL = {A: 0.75, B: -0.75, "C/USDT:USDT": 0.25, "D/USDT:USDT": -0.25}
    PRICE_LABEL = {A: 0.75, B: 0.25, "C/USDT:USDT": -0.25, "D/USDT:USDT": -0.75}

    def test_label_uses_net_return(self):
        out = add_rank_labels(self._frame(), LabelParams(target_mode="net_funding"))
        # 净收益 = [0.10, -0.03, 0.03, -0.04]，截面中位数 = 0 → z = [5, -3, 3, -2]
        # 升序秩 B=1, D=2, C=3, A=4 → y = 2 (rank - 0.5) / 4 - 1
        label = dict(zip(out["symbol"], out["label"], strict=True))
        assert label == {**{k: pytest.approx(v) for k, v in self.NET_LABEL.items()},
                         "E/USDT:USDT": None, "F/USDT:USDT": None, "G/USDT:USDT": None}

    def test_price_label_unchanged_and_funding_reorders_it(self):
        price = add_rank_labels(self._frame(), LabelParams())
        net = add_rank_labels(self._frame(), LabelParams(target_mode="net_funding"))
        # 标的收益 = [0.10, 0.02, -0.01, -0.04]，中位数 0.005 → z = [4.75, 1.5, -1.5, -2.25]
        by_symbol = dict(zip(price["symbol"], price["label"], strict=True))
        assert {k: by_symbol[k] for k in self.PRICE_LABEL} == pytest.approx(self.PRICE_LABEL)
        assert price.columns == net.columns == ["symbol", "timestamp", "fwd_ret", "funding_hold", "sigma_vol", "tradable",
                                                "net_fwd_ret", "label"]
        # 资金费率把 B 与 C、D 的次序打乱：净口径下 B 排到最后
        net_by_symbol = dict(zip(net["symbol"], net["label"], strict=True))
        assert net_by_symbol[B] < net_by_symbol["D/USDT:USDT"] < net_by_symbol["C/USDT:USDT"] < net_by_symbol[A]
        assert net_by_symbol[B] != pytest.approx(by_symbol[B])

    def test_volatility_scaling_and_cross_sectional_median_use_net_return(self):
        out = add_rank_labels(self._frame(), LabelParams(target_mode="net_funding"))
        got = dict(zip(out["symbol"], out["label"], strict=True))
        # 把净收益整体乘 2：截面中位数、z 与秩都不变 → 标签不变
        doubled = self._frame().with_columns(pl.col("net_fwd_ret") * 2.0)
        assert dict(zip(doubled["symbol"], add_rank_labels(doubled, LabelParams(target_mode="net_funding"))["label"], strict=True)) == got
        # 把 F 的资金费率改成 +5（仍不可交易）：不进截面，标签不变
        moved = self._frame().with_columns(
            pl.when(pl.col("symbol") == "F/USDT:USDT").then(-4.95).otherwise(pl.col("funding_hold")).alias("funding_hold"),
            pl.when(pl.col("symbol") == "F/USDT:USDT").then(5.0 + 4.95).otherwise(pl.col("net_fwd_ret")).alias("net_fwd_ret"),
        )
        assert dict(zip(moved["symbol"], add_rank_labels(moved, LabelParams(target_mode="net_funding"))["label"], strict=True)) == got

    def test_explicit_ret_col_overrides_target_mode(self):
        price = add_rank_labels(self._frame(), LabelParams())
        override = add_rank_labels(self._frame(), LabelParams(target_mode="net_funding"), ret_col="fwd_ret")
        assert_frame_equal(override, price, check_exact=True)

    def test_invalid_target_mode_is_rejected(self):
        with pytest.raises(ValueError, match="target_mode"):
            LabelParams(target_mode="net")


class TestLedgerUnaffectedByTargetMode:
    """账本永远用真实的 ``fwd_ret`` 与 ``funding_hold`` 分别核算，与训练目标的口径无关。"""

    def test_ledger_uses_price_return_and_funding_separately_in_both_modes(self):
        rates = {h: 0.001 * (h // 8 + 1) for h in range(0, 48, 8)}
        bars_a = [(h, 100.0 + h, 101.0 + h, rates.get(h, 0.0)) for h in range(48)]  # 每小时涨 1，正费率
        bars_b = [(h, 300.0 - h, 299.0 - h, -0.002 if h in rates else 0.0) for h in range(48)]  # 每小时跌 1，负费率
        history = frame_from_bars({A: bars_a, B: bars_b})
        grid = history.filter(rebalance_mask(8, 0) & (pl.col("timestamp") <= T0 + 2 * H8))
        outcomes = {
            mode: add_forward_returns(grid, history, LabelParams(target_mode=mode)).select(
                "timestamp", "symbol", "fwd_ret", "funding_hold"
            )
            for mode in ("price", "net_funding")
        }
        assert_frame_equal(outcomes["price"], outcomes["net_funding"], check_exact=True)
        targets = pl.DataFrame(
            {"timestamp": [T0, T0], "symbol": [A, B], "weight": [0.5, -0.5]},
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "weight": pl.Float64},
        )
        ledgers = {
            mode: run_backtest(targets, outcomes[mode], CostParams(), freq_hours=8).ledger for mode in outcomes
        }
        assert_frame_equal(ledgers["price"], ledgers["net_funding"], check_exact=True)
        # 期 0：A 多 0.5（r = 109/101 − 1，F = +0.002），B 空 0.5（r = 291/299 − 1，F = −0.002）
        r_a, f_a = 109.0 / 101.0 - 1.0, 0.002
        r_b, f_b = 291.0 / 299.0 - 1.0, -0.002
        row = ledgers["net_funding"].rows(named=True)[1]
        assert row["gross_ret"] == pytest.approx(0.5 * r_a - 0.5 * r_b)  # 标的收益
        assert row["funding_ret"] == pytest.approx(0.5 * f_a - 0.5 * f_b)  # 资金费率收支
        assert row["net_ret"] == pytest.approx(0.5 * r_a - 0.5 * r_b - (0.5 * f_a - 0.5 * f_b))  # 未扣成本
        as_if_net = 0.5 * (r_a - f_a) - 0.5 * (r_b - f_b)  # 若把净收益当成“标的收益”入账会得到的数
        assert row["gross_ret"] != pytest.approx(as_if_net) and as_if_net == pytest.approx(row["net_ret"])


# --------------------------------------------------------------------------------------
# score_ema_alpha
# --------------------------------------------------------------------------------------
class TestScoreEma:
    def test_ema_update_recursion(self):
        first = ema_update({}, {A: 1.0, B: -1.0}, 0.5)
        assert first == {A: 1.0, B: -1.0}  # 首次出现：取本期分数
        second = ema_update(first, {A: 0.0, "C": 2.0}, 0.5)
        assert second == {A: 0.5, "C": 2.0}  # A = 0.5×0 + 0.5×1；C 首次出现；B 本期没有分数
        third = ema_update(second, {A: 0.4, B: 1.0, "C": 2.0}, 0.5)
        assert third == {A: 0.45, B: 1.0, "C": 2.0}  # A = 0.5×0.4 + 0.5×0.5；B 上一期缺失 → 重新起算
        assert ema_update({A: 0.8}, {A: 0.2}, 0.25) == {A: 0.25 * 0.2 + (1.0 - 0.25) * 0.8}

    def test_first_appearance_is_exactly_the_raw_score(self):
        # α s + (1 − α) s 在浮点下不一定恰好等于 s：首次出现必须直接取 s
        for alpha in (0.3, 0.5, 0.7):
            scores = {s: float(i) / 7 for i, s in enumerate(NAMES)}
            assert ema_update({}, scores, alpha) == scores

    def test_alpha_one_is_identical_to_no_smoothing(self):
        rng = np.random.default_rng(1)
        stamps = [T0 + i * H8 for i in range(8)]
        frame = make_scores(stamps, {s: rng.normal(size=8).tolist() for s in NAMES})
        base = build_target_weights(frame, PortfolioParams(k=3, enter_k=3, exit_k=5))
        same = build_target_weights(frame, PortfolioParams(k=3, enter_k=3, exit_k=5, score_ema_alpha=1.0))
        assert_frame_equal(same.weights, base.weights, check_exact=True)
        assert_frame_equal(same.log, base.log, check_exact=True)
        assert base.rank_scores is None and same.rank_scores is None  # 默认不产出诊断表，输出与 v1 相同

    def test_smoothing_keeps_a_dropped_leader_and_ignores_a_spike(self):
        stamps = [T0, T0 + H8]
        scores = constant_scores({}, 2)
        scores[NAMES[29]] = [29.0, 22.0]  # 多头领头羊一期内跌到第 8 名
        scores[NAMES[5]] = [5.0, 29.0]  # 中游合约一期内冲到第 1 名
        frame = make_scores(stamps, scores)
        params = PortfolioParams(k=2, enter_k=2, exit_k=5)

        raw = build_target_weights(frame, params)
        assert side_of(raw, T0, 1) == sorted(NAMES[28:30]) and side_of(raw, T0, -1) == NAMES[:2]
        # 原始分数：S29 跌到第 8 名（> exit_k=5）→ 平仓；S05 升到第 1 名 → 开仓
        assert side_of(raw, T0 + H8, 1) == sorted([NAMES[28], NAMES[5]])

        smooth = build_target_weights(frame, replace(params, score_ema_alpha=0.5))
        # 平滑分数：S29 = 0.5×22 + 0.5×29 = 25.5（第 4 名，≤ exit_k → 继续持有）；S05 = 0.5×29 + 0.5×5 = 17（第 14 名，不进入前 2）
        ranked = {
            row["symbol"]: (row["score"], row["rank_score"])
            for row in smooth.rank_scores.filter(pl.col("timestamp") == T0 + H8).rows(named=True)
        }
        assert ranked[NAMES[29]] == pytest.approx((22.0, 25.5))
        assert ranked[NAMES[5]] == pytest.approx((29.0, 17.0))
        assert ranked[NAMES[28]] == pytest.approx((28.0, 28.0))  # 分数未变：平滑后仍恰好是 28
        assert side_of(smooth, T0 + H8, 1) == sorted(NAMES[28:30])
        assert side_of(smooth, T0, 1) == sorted(NAMES[28:30])  # 首个截面的平滑分数就是原始分数
        first = smooth.rank_scores.filter(pl.col("timestamp") == T0)
        assert first["rank_score"].to_list() == first["score"].to_list()
        assert smooth.log["n_long"].to_list() == [2, 2] and smooth.log["n_short"].to_list() == [2, 2]

    def test_symbol_missing_last_period_restarts_from_raw_score(self):
        stamps = [T0, T0 + H8, T0 + 2 * H8]
        scores = constant_scores({}, 3)
        scores[NAMES[5]] = [5.0, None, 27.6]  # 第二期没有分数（如不可交易），第三期以 27.6 回到第 3 名
        scores[NAMES[27]] = [27.0, 27.0, 0.0]  # 第三期跌到最后 → 腾出一个多头名额
        result = build_target_weights(
            make_scores(stamps, scores), PortfolioParams(k=3, enter_k=3, exit_k=4, score_ema_alpha=0.5)
        )
        assert side_of(result, T0, 1) == sorted(NAMES[27:30])
        assert side_of(result, T0 + H8, 1) == sorted(NAMES[27:30])
        # 上一期缺失 → 第三期的平滑分数就是 27.6（第 3 名，进入 enter_k）而不是 0.5×27.6 + 0.5×5 = 16.3
        assert side_of(result, T0 + 2 * H8, 1) == sorted([NAMES[29], NAMES[28], NAMES[5]])
        ranked = {
            row["symbol"]: row["rank_score"]
            for row in result.rank_scores.filter(pl.col("timestamp") == T0 + 2 * H8).rows(named=True)
        }
        assert ranked[NAMES[5]] == 27.6
        assert ranked[NAMES[27]] == pytest.approx(13.5)  # 0.5×0 + 0.5×27

    def test_skipped_cross_section_does_not_touch_the_ema_state(self):
        # 口径：可交易池不足而未调仓的截面不更新平滑状态（与 Buffer 的持仓状态一样原样延续），
        # 下一个调仓截面仍与上一个“调仓过”的截面衔接
        stamps = [T0, T0 + H8, T0 + 2 * H8]
        scores = constant_scores({}, 3)
        scores[NAMES[29]] = [29.0, 29.0, 22.0]
        only_one = {s: [True, s == NAMES[0], True] for s in NAMES}
        result = build_target_weights(
            make_scores(stamps, scores, tradable=only_one), PortfolioParams(k=2, enter_k=2, exit_k=5, score_ema_alpha=0.5)
        )
        assert result.log["rebalanced"].to_list() == [True, False, True]
        assert result.weights.filter(pl.col("timestamp") == T0 + H8).height == 0
        # S29 = 0.5×22 + 0.5×29 = 25.5（第 4 名，继续持有）；若未调仓截面把状态清空，S29 会以 22 排到第 8 名而被平仓
        assert side_of(result, T0 + 2 * H8, 1) == sorted(NAMES[28:30])

    def test_future_scores_do_not_change_earlier_weights(self):
        """防泄露：篡改 cutoff 之后截面的分数，cutoff 及之前的平滑分数与持仓权重逐元素不变；只给前缀数据结果相同。"""
        rng = np.random.default_rng(3)
        stamps = [T0 + i * H8 for i in range(12)]
        scores = {s: rng.normal(size=12).tolist() for s in NAMES}
        params = PortfolioParams(k=3, enter_k=3, exit_k=5, score_ema_alpha=0.5)
        cutoff = stamps[6]
        full = build_target_weights(make_scores(stamps, scores), params)
        before = lambda frame: frame.filter(pl.col("timestamp") <= cutoff)  # noqa: E731

        prefix = build_target_weights(make_scores(stamps[:7], {s: v[:7] for s, v in scores.items()}), params)
        assert_frame_equal(prefix.weights, before(full.weights), check_exact=True)
        assert_frame_equal(prefix.rank_scores, before(full.rank_scores), check_exact=True)

        tampered = build_target_weights(
            make_scores(stamps, {s: v[:7] + rng.normal(size=5).tolist() for s, v in scores.items()}), params
        )
        assert_frame_equal(before(tampered.weights), before(full.weights), check_exact=True)
        assert_frame_equal(before(tampered.rank_scores), before(full.rank_scores), check_exact=True)
        # 正向对照：之后的权重与平滑分数确实变了
        after = lambda frame: frame.filter(pl.col("timestamp") > cutoff)  # noqa: E731
        assert after(tampered.weights).height > 0
        assert not after(tampered.weights).equals(after(full.weights))
        assert not after(tampered.rank_scores).select("symbol", "rank_score").equals(after(full.rank_scores).select("symbol", "rank_score"))

    def test_invalid_alpha_is_rejected(self):
        with pytest.raises(ValueError, match="score_ema_alpha"):
            PortfolioParams(score_ema_alpha=0.0)
        with pytest.raises(ValueError, match="score_ema_alpha"):
            PortfolioParams(score_ema_alpha=1.2)


# --------------------------------------------------------------------------------------
# short_min_funding
# --------------------------------------------------------------------------------------
class TestShortFundingGuard:
    THRESHOLD = -0.0005
    PARAMS = PortfolioParams(k=2, enter_k=4, exit_k=3, short_min_funding=THRESHOLD)

    @staticmethod
    def funding(overrides: dict[str, float | None] | None = None) -> dict[str, list[float | None]]:
        """单个截面的 ``funding_last``：缺省 +0.01%，``overrides`` 按合约覆盖。"""
        return {s: [(overrides or {}).get(s, 0.0001)] for s in NAMES}

    def test_select_side_no_enter_only_affects_new_positions(self):
        rank = {A: 1, B: 2, "C": 3, "D": 4}
        assert select_side(rank, set(), 2, 4, 3, set(), {A}) == [B, "C"]  # 被拦的 A 让位给 B、C
        assert select_side(rank, {A}, 2, 4, 3, set(), {A}) == [A, B]  # 已持有的 A 不受影响（名次 1 ≤ exit_k）
        assert select_side(rank, {A}, 2, 4, 3, set(), {A, B}) == [A, "C"]
        assert select_side({"A": 5, B: 1}, {A}, 2, 4, 3, set(), {A}) == [B]  # A 名次 5 > exit_k → 平仓
        assert select_side(rank, set(), 2, 4, 3, set()) == [A, B]  # 不拦截时与 v1 相同

    def test_strictly_below_threshold_is_banned(self):
        funding = self.funding({NAMES[0]: -0.001, NAMES[1]: -0.0006, NAMES[2]: -0.0005})
        result = build_target_weights(make_scores([T0], constant_scores({}, 1), funding_last=funding), self.PARAMS)
        # 名次 1、2 的 S00、S01 低于门槛被拦；S02 恰等于门槛不拦（严格小于才拦）；S03 递补
        assert side_of(result, T0, -1) == sorted(NAMES[2:4])
        assert side_of(result, T0, 1) == sorted(NAMES[28:30])
        # 只有 2 个空头：等权本是 0.5 / 2 = 0.25，超过 10% 的单币上限 → 各取上限，空头合计 0.20
        assert result.weights.filter(pl.col("side") == -1)["weight"].to_list() == pytest.approx([-0.10, -0.10])
        assert result.weights.filter(pl.col("side") == 1)["weight"].to_list() == pytest.approx([0.25, 0.25])  # 多头侧不受影响
        banned = {row["symbol"] for row in result.rank_scores.rows(named=True) if row["no_enter_short"]}
        assert banned == set(NAMES[:2])
        assert result.rank_scores["rank_score"].to_list() == result.rank_scores["score"].to_list()  # 未平滑

    def test_held_short_follows_exit_k_after_its_funding_turns_negative(self):
        stamps = [T0, T0 + H8]
        scores = constant_scores({}, 2)
        scores[NAMES[3]] = [3.0, 100.0]  # 第二期分数跳到最高：跌出空头侧 exit_k → 平仓
        funding = {s: [0.0001, 0.0001] for s in NAMES}
        funding[NAMES[0]] = [-0.001, -0.001]
        funding[NAMES[1]] = [-0.001, -0.001]
        funding[NAMES[2]] = [-0.0005, -0.002]  # 第二期转为极端负费率，但已是持有的空头
        result = build_target_weights(make_scores(stamps, scores, funding_last=funding), self.PARAMS)
        assert side_of(result, T0, -1) == sorted(NAMES[2:4])
        # S02 仍持有（名次 3 ≤ exit_k=3，不因费率转负而平仓）；S03 平仓后由 S04 递补（S00、S01 被拦）
        assert side_of(result, T0 + H8, -1) == sorted([NAMES[2], NAMES[4]])
        flagged = result.rank_scores.filter((pl.col("timestamp") == T0 + H8) & pl.col("no_enter_short"))["symbol"].to_list()
        assert set(flagged) == set(NAMES[:3])  # S02 被标记为“禁止新开”，但作为已持空头继续保留
        assert side_of(result, T0 + H8, 1) == sorted(NAMES[28:30])

    def test_all_candidates_banned_leaves_no_shorts(self):
        funding = self.funding({s: -0.01 for s in NAMES[:10]})
        for weighting in ("equal", "inv_vol"):
            params = PortfolioParams(k=10, enter_k=10, exit_k=15, weighting=weighting, short_min_funding=self.THRESHOLD)
            result = build_target_weights(make_scores([T0], constant_scores({}, 1), funding_last=funding), params)
            assert result.weights.filter(pl.col("side") == -1).height == 0
            longs = result.weights.filter(pl.col("side") == 1)
            assert longs.height == 10 and longs["weight"].sum() == pytest.approx(0.5)
            assert result.log["n_short"].to_list() == [0] and result.log["n_long"].to_list() == [10]

    def test_fewer_shorts_keep_the_gross_target_and_respect_the_cap(self):
        params = PortfolioParams(k=10, enter_k=12, exit_k=15, short_min_funding=self.THRESHOLD)
        # 做空侧前 12 名里有 8 个被拦：只剩 S08 ~ S11 共 4 个，0.5 / 4 = 0.125 触及 10% 的单币上限 →
        # 每个取上限，空头合计 0.40（不足 short_gross）
        banned = self.funding({s: -0.01 for s in NAMES[:8]})
        result = build_target_weights(make_scores([T0], constant_scores({}, 1), funding_last=banned), params)
        shorts = result.weights.filter(pl.col("side") == -1).sort("symbol")
        assert shorts["symbol"].to_list() == NAMES[8:12]
        assert shorts["weight"].to_list() == pytest.approx([-0.10] * 4)
        # 合格的空头足够多（≥ 5 个）时：仍凑满 10 个、每个 0.05，与 v1 的等权完全一致
        one_banned = self.funding({NAMES[0]: -0.01})
        enough = build_target_weights(make_scores([T0], constant_scores({}, 1), funding_last=one_banned), params)
        v1 = build_target_weights(
            make_scores([T0], {**constant_scores({}, 1), NAMES[0]: [100.0]}), replace(params, short_min_funding=None)
        )
        assert side_of(enough, T0, -1) == NAMES[1:11] == side_of(v1, T0, -1)
        assert enough.weights.filter(pl.col("side") == -1).sort("symbol")["weight"].to_list() == pytest.approx([-0.05] * 10)
        assert enough.weights.filter(pl.col("side") == -1)["weight"].sum() == pytest.approx(-0.5)

    def test_inv_vol_with_few_shorts_respects_the_cap(self):
        params = PortfolioParams(k=10, enter_k=10, exit_k=15, weighting="inv_vol", short_min_funding=self.THRESHOLD)
        sigma = {s: [1e-6] if s == NAMES[8] else [0.01] for s in NAMES}
        banned = self.funding({s: -0.01 for s in NAMES[:8]})
        result = build_target_weights(
            make_scores([T0], constant_scores({}, 1), funding_last=banned, sigma=sigma), params
        )
        shorts = result.weights.filter(pl.col("side") == -1)
        assert sorted(shorts["symbol"].to_list()) == NAMES[8:10]
        # S08 的 1/σ 极大：若不设上限会吃掉几乎全部空头预算
        assert shorts["weight"].to_list() == pytest.approx([-0.10, -0.10])
        assert shorts["weight"].abs().max() <= 0.10 + 1e-12

    def test_null_funding_last_is_not_banned(self):
        funding = self.funding({NAMES[0]: None})
        result = build_target_weights(make_scores([T0], constant_scores({}, 1), funding_last=funding), self.PARAMS)
        assert side_of(result, T0, -1) == NAMES[:2]

    def test_enabled_guard_caps_equal_short_weights(self):
        # 口径：保护一旦启用，空头侧即使等权也受 max_abs_weight 约束（规格书 1.2“受 max_abs_weight 约束”）。
        # k=3 → 0.5 / 3 = 16.7% 超过 10% 上限 → 每个 10%、空头合计 0.30；v1 的等权（保护关闭）不设上限
        scores = constant_scores({}, 1)
        frame = make_scores([T0], scores, funding_last=self.funding({s: -0.01 for s in NAMES[:7]}))
        params = PortfolioParams(k=3, enter_k=10, exit_k=15, short_min_funding=self.THRESHOLD)
        capped = build_target_weights(frame, params).weights.filter(pl.col("side") == -1)
        assert capped["symbol"].to_list() == NAMES[7:10]  # 前 7 名被拦，递补到第 8 ~ 10 名
        assert capped["weight"].to_list() == pytest.approx([-0.10, -0.10, -0.10])
        uncapped = build_target_weights(make_scores([T0], scores), replace(params, short_min_funding=None))
        assert uncapped.weights.filter(pl.col("side") == -1)["weight"].to_list() == pytest.approx([-0.5 / 3] * 3)

    def test_inactive_guard_matches_v1_and_v1_needs_no_funding_column(self):
        rng = np.random.default_rng(5)
        stamps = [T0 + i * H8 for i in range(6)]
        frame = make_scores(stamps, {s: rng.normal(size=6).tolist() for s in NAMES})
        params = PortfolioParams(k=10, enter_k=10, exit_k=15)  # 每个权重 0.05：上限不触及
        v1 = build_target_weights(frame.drop("funding_last"), params)
        assert_frame_equal(build_target_weights(frame, params).weights, v1.weights, check_exact=True)
        assert v1.rank_scores is None
        # 门槛低到没有任何合约被拦：权重与 v1 完全一致
        inactive = build_target_weights(frame, replace(params, short_min_funding=-1.0))
        assert_frame_equal(inactive.weights, v1.weights, check_exact=True)
        assert not inactive.rank_scores["no_enter_short"].any()

    def test_missing_funding_last_column_is_rejected(self):
        with pytest.raises(ValueError, match="funding_last"):
            build_target_weights(make_scores([T0], constant_scores({}, 1)).drop("funding_last"), self.PARAMS)

    def test_future_funding_cannot_leak_into_the_guard(self):
        """组合层只读当期截面的 ``funding_last``：未来的 ``funding_hold`` 或之后截面的 ``funding_last`` 都不影响此前权重。"""
        rng = np.random.default_rng(8)
        stamps = [T0 + i * H8 for i in range(8)]
        scores = {s: rng.normal(size=8).tolist() for s in NAMES}
        draw = lambda rng_, n: [None if x is None else float(x) for x in rng_.choice([-0.002, -0.0005, 0.0001, None], size=n)]  # noqa: E731
        funding = {s: draw(rng, 8) for s in NAMES}
        params = PortfolioParams(k=3, enter_k=3, exit_k=5, short_min_funding=self.THRESHOLD)
        frame = make_scores(stamps, scores, funding_last=funding)
        full = build_target_weights(frame, params)
        # ① 另带一列“未来资金费率”并随意改动：权重逐元素不变
        poisoned = frame.with_columns(pl.Series("funding_hold", rng.uniform(-0.05, 0.05, frame.height)))
        assert_frame_equal(build_target_weights(poisoned, params).weights, full.weights, check_exact=True)
        # ② 篡改 cutoff 之后截面的 funding_last（全部改成极端负值）：此前权重不变；只给前缀数据结果相同
        cutoff = stamps[4]
        before = lambda frame_: frame_.filter(pl.col("timestamp") <= cutoff)  # noqa: E731
        later = {s: v[:5] + [-0.01] * 3 for s, v in funding.items()}
        tampered = build_target_weights(make_scores(stamps, scores, funding_last=later), params)
        assert_frame_equal(before(tampered.weights), before(full.weights), check_exact=True)
        prefix = build_target_weights(frame.filter(pl.col("timestamp") <= cutoff), params)
        assert_frame_equal(prefix.weights, before(full.weights), check_exact=True)
        # 正向对照：之后至少有一个截面的空头持仓改变了
        changed = tampered.weights.filter(pl.col("timestamp") > cutoff).select("timestamp", "symbol", "side")
        original = full.weights.filter(pl.col("timestamp") > cutoff).select("timestamp", "symbol", "side")
        assert original.height > 0 and not changed.equals(original)
