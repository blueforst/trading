"""阶段五支柱 A（连续预测 + 惰性缓冲带 CTA）的规则、账务、防泄露与配置测试（docs/PHASE5_DUAL_PILLAR_SPEC.md 2.2、第 5 节）。

覆盖：
1. **三个纯函数**（:func:`src.cta.continuous.forecast` / :func:`target_weight` / :func:`rebalance_delta`）逐项与手算一致；
2. **信号—成交时间错位**：4H 柱闭合后决策，成交用下一根有效 1H ``open``，按“权重 × 决策时点权益”的名义额成交，
   费用只落在实际成交的名义额上；
3. **惰性缓冲带**：目标与当前权重之差不超过 ``max(15% × |w_target|, 2.5%)`` 时不动；目标不足 2% 时清仓（空仓则不开）；
4. **两道杠杆约束**：总杠杆上限把全部目标同乘缩放；掉出当月币池的持仓不许同向加仓，但照常衰减；
5. **灾难保护止损**：吊灯线只朝有利方向移动，跳空时按更差的开盘价成交并按 Taker 费率扣费，止损后同向冷静期只挡同向；
6. **账务闭环**：反手记为旧方向一段（``reverse``）加新方向一段；加仓更新 VWAP、减仓落袋；一段持仓的 ``net_pnl`` 加总
   恰好等于期末权益减初始净值；资金费率方向（多头付正费、空头收正费）；
7. **缺线**：没有有效 K 线时指令顺延，到下一个决策点仍未成交则作废；连续缺线满 ``stale_hours`` 按最后有效价强平；
8. **零前视**：篡改截断时刻之后一根 K 线起的全部行情与资金费率，币池 / 信号 / 账本 / 成交 / 止损线 / 已平仓记录逐元素不变；
9. **配置与落盘**：C1 相对 R2 只收紧上市天数，C2 相对 C1 只切换规则模式；默认模式仍是 ``discrete``；集中度审计的上市天数
   不低于 180 天；连续模式另存 ``fills.csv``。

撮合测试里的 1H K 线与 4H 信号柱都是手工构造的（不经过指标公式），σ 与 er_20 直接给定，便于逐笔核对。
"""
from __future__ import annotations

import ast
import datetime as dt
import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.run_phase4_cta import main as cta_cli
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import continuous as cc
from src.cta import pipeline as cp
from src.data.synthetic import make_synthetic_panel
from test_phase4_cta import HOUR, T0, bar, panel_from, signal_frame
from test_phase4_meta_ai import SHARED, imported_modules, src_roots
from test_phase5_carry import assert_identical, assert_tables_well_formed, tamper

SYM, OTHER = "S/USDT:USDT", "T/USDT:USDT"
FEE, TAKER = 0.0008, 0.001
K = 0.06 / (0.01 * math.sqrt(6 * 365))  # σ_4h = 1% 时的满信度目标权重：0.06 / (0.01 × √(6 × 365))
R2_CONFIG = "configs/cta/p4s2_cta_r2_micro.yaml"
C1_CONFIG = "configs/cta/p5_cta_c1_mature_r2.yaml"
C2_CONFIG = "configs/cta/p5_cta_c2_continuous.yaml"


def strength(score: float) -> float:
    """手算用的预测值：er_20 = 0.25（不再阻尼）、资金费率不拥挤时 ``f = clip((|S| − 0.15) / 0.60, 0, 1)``。"""
    return min(max(abs(score) - 0.15, 0.0), 0.60) / 0.60


def weight(score: float) -> float:
    return K * strength(score)


# --------------------------------------------------------------------------------------
# 手工构造行情与信号
# --------------------------------------------------------------------------------------
def cont_frame(bars: list[tuple], sigma: list[float], er: list[float], symbol: str = SYM) -> pl.DataFrame:
    """手工 4H 信号柱 + 每根柱的 ``sigma``（60 根 4H 柱对数收益的滚动标准差）与 ``er_20`` → 连续引擎读取的信号表。"""
    return signal_frame(symbol, bars).with_columns(
        pl.Series("sigma", sigma, dtype=pl.Float64), pl.Series("er_20", er, dtype=pl.Float64)
    )


def flat(n: int, value: float) -> list[float]:
    return [value] * n


def level(price: float, hours) -> dict[int, tuple]:
    return {hour: (price, price, price, price) for hour in hours}


def run_cont(
    n_hours: int, frames: list[pl.DataFrame], *, prices: dict | None = None, funding: dict | None = None, missing=(), rules=None,
    sizing=None, pools=None, fee: float = FEE, fee_taker: float | None = None, continuous=None,
) -> cc.ContinuousResult:
    """各合约共用一条价格路径（缺省恒为 100）的连续模式回放：``prices`` 是 ``小时 -> (open, high, low, close)``，
    ``missing`` 里的小时整根 K 线缺失，``funding`` 是各小时的资金费率。"""
    symbols = [frame["symbol"][0] for frame in frames]
    end = T0 + (n_hours - 1) * HOUR
    rows = {}
    for symbol in symbols:
        table = {}
        for hour in range(n_hours):
            if hour not in missing:
                table[hour] = (*(prices or {}).get(hour, (100.0,) * 4), (funding or {}).get(hour, 0.0))
        rows[symbol] = table
    bars = cta.build_hourly_bars(panel_from(rows, start=T0), symbols, T0, end)
    return cta.run_engine(
        bars, frames[0] if len(frames) == 1 else pl.concat(frames), pools or {T0: symbols},
        rules or cta.RuleParams(mode="continuous"), sizing or cta.SizingParams(), cta.EngineParams(btc_symbol="BTC/USDT:USDT"),
        fee, fee_taker=fee_taker, continuous=continuous,
    )


def at(frame: pl.DataFrame, hour: int) -> dict:
    return frame.filter(pl.col("time" if "time" in frame.columns else "timestamp") == T0 + hour * HOUR).row(0, named=True)


# ======================================================================================
# 一、常数与三个纯函数
# ======================================================================================
def test_default_mode_is_still_discrete_and_the_continuous_constants_are_the_locked_ones():
    assert cta.MODES == ("discrete", "continuous") and cta.RuleParams().mode == "discrete"
    assert cc.ContinuousParams() == cc.ContinuousParams(
        dead_zone=0.15, ramp=0.60, er_scale=0.25, er_floor=0.40, fund_damping=0.50, vol_floor=0.15, coin_vol_target=0.06,
        buffer_rel=0.15, buffer_abs=0.025, min_target_weight=0.02, disaster_k_atr=6.0,
    )
    assert cc.BARS_PER_YEAR == 6 * 365 and (cc.CROWD_LONG_THRESHOLD, cc.CROWD_SHORT_THRESHOLD) == (0.0005, -0.0003)
    for bad in ({"dead_zone": 0.0}, {"er_floor": 0.0}, {"er_floor": 1.2}, {"fund_damping": 1.5}, {"buffer_abs": -0.01}, {"vol_floor": 0.0}):
        with pytest.raises(ValueError):
            cc.ContinuousParams(**bad)


def test_forecast_matches_hand_calculations():
    ramp = (0.5 - 0.15) / 0.60
    assert cc.forecast(0.5, 0.25, 0.0) == pytest.approx(ramp)
    assert cc.forecast(0.15, 0.25, 0.0) == 0.0 and cc.forecast(-0.15, 0.25, 0.0) == 0.0  # 死区边缘
    assert cc.forecast(0.10, 0.25, 0.0) == 0.0 and cc.forecast(0.0, 0.25, 0.0) == 0.0
    assert cc.forecast(0.75, 0.25, 0.0) == 1.0 and cc.forecast(1.0, 0.25, 0.0) == 1.0 and cc.forecast(-3.0, 0.25, 0.0) == -1.0
    assert cc.forecast(0.5, float("nan"), 0.0) == pytest.approx(ramp * 0.40)  # er_20 缺失取下限
    assert cc.forecast(0.5, 0.10, 0.0) == pytest.approx(ramp * 0.40) and cc.forecast(0.5, 0.0, 0.0) == pytest.approx(ramp * 0.40)
    assert cc.forecast(0.5, 0.20, 0.0) == pytest.approx(ramp * 0.80) and cc.forecast(0.5, 0.50, 0.0) == pytest.approx(ramp)
    assert cc.forecast(0.5, 0.25, 0.0006) == pytest.approx(ramp * 0.5)  # 做多且资金费率拥挤 → 阻尼
    assert cc.forecast(0.5, 0.25, 0.0005) == pytest.approx(ramp)  # 阈值本身不算拥挤
    assert cc.forecast(0.5, 0.25, -0.0004) == pytest.approx(ramp)  # 做多遇负费率不阻尼
    assert cc.forecast(-0.5, 0.25, -0.0004) == pytest.approx(-ramp * 0.5)  # 做空且资金费率为负 → 阻尼
    assert cc.forecast(-0.5, 0.25, -0.0003) == pytest.approx(-ramp)
    assert cc.forecast(-0.5, 0.25, 0.0006) == pytest.approx(-ramp)
    assert cc.forecast(0.5, 0.25, float("nan")) == pytest.approx(ramp)  # 资金费率缺失不阻尼
    assert cc.forecast(float("nan"), 0.25, 0.0) == 0.0
    assert cc.forecast(-0.5, 0.25, 0.0, allow_short=False) == 0.0  # 纯多头：负预测置 0
    assert cc.forecast(0.5, 0.25, 0.0006, allow_short=False) == pytest.approx(ramp * 0.5)


def test_target_weight_matches_hand_calculations():
    vol = 0.01 * math.sqrt(6 * 365)  # σ_ann = σ_4h × √(6 × 365)
    assert cc.target_weight(1.0, 0.01, 1.0, w_max=0.25) == pytest.approx(0.06 / vol)
    assert cc.target_weight(-1.0, 0.01, 1.0, w_max=0.25) == pytest.approx(-0.06 / vol)
    assert cc.target_weight(0.5, 0.01, 1.0, w_max=0.25) == pytest.approx(0.5 * 0.06 / vol)
    assert cc.target_weight(1.0, 0.01, 0.5, w_max=0.25) == pytest.approx(0.5 * 0.06 / vol)  # 乘 s_vol(t)
    assert cc.target_weight(1.0, 0.001, 1.0, w_max=0.5) == pytest.approx(0.06 / 0.15)  # 年化波动不足 15%：分母取下限
    assert cc.target_weight(1.0, 0.001, 1.0, w_max=0.25) == 0.25  # 再截断到 ±w_max
    assert cc.target_weight(-1.0, 0.001, 1.0, w_max=0.25) == -0.25
    assert cc.target_weight(1.0, 0.001, 0.5, w_max=0.25) == pytest.approx(0.5 * 0.25)  # 先截断到 ±w_max，再乘 s_vol
    assert cc.target_weight(0.0, 0.01, 1.0, w_max=0.25) == 0.0


def test_lazy_buffer_matches_hand_calculations():
    delta = cc.rebalance_delta
    assert delta(0.10, 0.095) == 0.0  # 差 0.5%：绝对缓冲带 2.5% 之内不动
    assert delta(0.10, 0.080) == 0.0  # 差 2%
    assert delta(0.10, 0.0751) == 0.0  # 差 2.49% < 带宽 2.5%
    assert delta(0.10, 0.070) == pytest.approx(0.030)
    assert delta(0.30, 0.27) == 0.0 and delta(0.30, 0.2551) == 0.0  # 差 3% / 4.49% < 相对缓冲带 15% × 0.30 = 4.5%
    assert delta(0.30, 0.25) == pytest.approx(0.05)
    assert delta(-0.30, -0.27) == 0.0 and delta(-0.30, -0.25) == pytest.approx(-0.05)
    assert delta(0.30, -0.10) == pytest.approx(0.40)  # 反手：整段差额
    assert delta(0.015, 0.0) == 0.0 and delta(0.019, 0.0) == 0.0  # 目标不足最小权重 2%：视为 0，空仓不开
    assert delta(0.015, 0.05) == pytest.approx(-0.05) and delta(0.02, 0.05) == pytest.approx(-0.03)  # 已持仓：照常减到目标
    assert delta(0.0, 0.05) == pytest.approx(-0.05)
    assert delta(0.0, 0.01) == 0.0  # 碎仓与目标之差不超过 2.5%：字面规则下不动
    assert delta(0.0, 0.0251) == pytest.approx(-0.0251)


# ======================================================================================
# 二、撮合与账务
# ======================================================================================
def test_entry_fills_at_the_next_hour_open_at_the_target_weight_and_fees_only_hit_traded_notional():
    w = weight(0.5)
    # 柱 [0, 4) 收盘 100，第 4 小时开盘跳到 101 并一直保持：成交必须用第 4 小时的 open（101），不是柱收盘价
    result = run_cont(12, [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))], prices=level(101.0, range(4, 12)))
    qty = w / 101.0
    assert result.fills.height == 1 and result.trades.height == 1
    fill = at(result.fills, 4)
    assert fill["symbol"] == SYM and fill["position_side"] == "long" and fill["action"] == "open" and fill["trade_side"] == "buy"
    assert fill["decision_time"] == T0 + 4 * HOUR and fill["equity_at_decision"] == 1.0 and fill["reason"] is None
    assert fill["price"] == 101.0 and fill["qty"] == pytest.approx(qty, rel=1e-15)
    assert fill["notional"] == pytest.approx(w, rel=1e-15) and fill["fee"] == pytest.approx(w * FEE, rel=1e-15)
    assert fill["weight_after"] == pytest.approx(w, rel=1e-15)
    assert result.fee == FEE and result.fee_taker == FEE  # 没有另给 Taker 费率时紧急平仓也用同一个费率
    row = result.ledger.row(4, named=True)
    assert row["n_long"] == 1 and row["n_short"] == 0
    assert row["cash"] == pytest.approx(1.0 - w * FEE, rel=1e-15) and row["equity"] == pytest.approx(row["cash"], rel=1e-15)
    assert row["unrealized"] == 0.0 and row["gross_notional"] == pytest.approx(w, rel=1e-15)
    assert row["gross_leverage"] == pytest.approx(w / row["equity"], rel=1e-15)
    assert row["traded_notional"] == pytest.approx(w, rel=1e-15) and row["realized_pnl"] == 0.0 and row["funding_pnl"] == 0.0
    assert (result.ledger["fees"].to_list()[5:] == [0.0] * 7) and (result.ledger["traded_notional"].to_list()[5:] == [0.0] * 7)
    assert result.ledger["fees"].to_list()[:4] == [0.0] * 4 and result.ledger["equity"].to_list()[:4] == [1.0] * 4
    assert result.ledger["fees"].sum() == pytest.approx(w * FEE, rel=1e-15)  # 只对实际成交的名义额收一次单边费用
    trade = result.trades.row(0, named=True)
    assert trade["is_open"] and trade["exit_reason"] == cta.EXIT_OPEN and trade["side"] == "long"
    assert trade["signal_time"] == trade["entry_time"] == T0 + 4 * HOUR and trade["exit_time"] == T0 + 12 * HOUR
    assert trade["entry_price"] == 101.0 and trade["exit_price"] == 101.0 and trade["weight"] == pytest.approx(w, rel=1e-15)
    assert trade["notional"] == pytest.approx(w, rel=1e-15) and trade["stop_initial"] == pytest.approx(101.0 - 6.0 * 2.0)
    assert trade["fee_open"] == pytest.approx(w * FEE, rel=1e-15) and trade["fee_exit"] == 0.0 and trade["partial_tp_hit"] is False
    assert trade["price_pnl"] == 0.0 and trade["funding_pnl"] == 0.0 and trade["net_pnl"] == pytest.approx(-w * FEE, rel=1e-15)
    assert result.counts["n_decisions"] == 1 and result.counts["n_targets"] == 1 and result.counts["n_orders"] == 1
    assert result.counts["n_opens"] == 1 and result.max_alloc_gross_leverage == pytest.approx(w, rel=1e-15)


def test_lazy_buffer_skips_small_changes_and_a_target_below_the_minimum_closes_or_never_opens():
    w = weight(0.5)
    frames = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, 0.45), bar(12, 100.0, 0.2)], flat(3, 0.01), flat(3, 0.25))]
    result = run_cont(16, frames)
    # 第 8 小时：目标从 7.48% 降到 6.37%，差额 1.1% 在 2.5% 的缓冲带内 → 不成交
    gap = abs(weight(0.45) - w / (1.0 - w * FEE))  # 当前权重 = 数量 × 100 /（1 − 开仓费）
    assert gap == pytest.approx(0.010688821232870849, rel=1e-12) and gap < 0.025
    assert result.fills["time"].to_list() == [T0 + 4 * HOUR, T0 + 12 * HOUR]
    assert result.fills["action"].to_list() == ["open", "close"]
    # 第 12 小时：得分 0.2 的目标只有 1.07%（< 2%）→ 目标置 0，全额清仓（常规费率）
    close = result.fills.row(1, named=True)
    assert close["trade_side"] == "sell" and close["reason"] == cta.EXIT_DECAY and close["weight_after"] == 0.0
    assert close["notional"] == pytest.approx(w, rel=1e-15) and close["fee"] == pytest.approx(w * FEE, rel=1e-15)
    counts = result.counts
    assert counts["n_decisions"] == 3 and counts["n_targets"] == 3 and counts["n_in_buffer"] == 1 and counts["n_below_min_weight"] == 0
    assert counts["n_orders"] == 2 and counts["n_opens"] == 1 and counts["n_flat_closes"] == 1 and counts["n_increases"] == 0
    trade = result.trades.row(0, named=True)
    assert trade["is_open"] is False and trade["exit_reason"] == cta.EXIT_DECAY and trade["exit_time"] == T0 + 12 * HOUR
    assert trade["weight"] == pytest.approx(w, rel=1e-15) and trade["holding_hours"] == 8.0
    assert trade["net_pnl"] == pytest.approx(-2.0 * w * FEE, rel=1e-12) == pytest.approx(result.equity[-1] - 1.0, rel=1e-12)
    # 空仓时目标不足 2%：不开仓
    small = run_cont(12, [cont_frame([bar(4, 100.0, 0.2)], flat(1, 0.01), flat(1, 0.25))])
    assert small.fills.height == 0 and small.trades.height == 0 and small.fills.schema == cc.FILL_SCHEMA
    assert small.counts["n_targets"] == 1 and small.counts["n_below_min_weight"] == 1 and small.counts["n_orders"] == 0
    assert (small.ledger["equity"] == 1.0).all()


def test_gross_leverage_cap_scales_every_target_by_the_same_factor():
    # σ 很小 → 单币目标先截断到 w_max = 25%，两个合约合计 50% > 总杠杆上限 30% → 全部目标同乘 0.6
    frames = [cont_frame([bar(4, 100.0, 1.0)], flat(1, 0.001), flat(1, 0.25), symbol) for symbol in (SYM, OTHER)]
    result = run_cont(8, frames, sizing=cta.SizingParams(max_gross_leverage=0.30))
    assert result.fills["symbol"].to_list() == [SYM, OTHER] and result.fills["action"].to_list() == ["open", "open"]
    assert result.fills["weight_after"].to_list() == pytest.approx([0.15, 0.15], rel=1e-15)
    assert result.fills["notional"].to_list() == pytest.approx([0.15, 0.15], rel=1e-15)
    assert result.counts["n_scaled_decisions"] == 1 and result.counts["n_scaled_by_account"] == 0
    assert result.max_alloc_gross_leverage == pytest.approx(0.30, rel=1e-15)
    assert result.ledger.row(4, named=True)["gross_leverage"] == pytest.approx(0.30 / (1.0 - 2 * 0.15 * FEE), rel=1e-15)
    loose = run_cont(8, frames)  # 缺省上限 1.5 ×：不缩放
    assert loose.fills["weight_after"].to_list() == pytest.approx([0.25, 0.25], rel=1e-15) and loose.counts["n_scaled_decisions"] == 0


def test_dropping_out_of_the_monthly_pool_never_adds_and_still_allows_decaying():
    feb = dt.datetime(2024, 2, 1, tzinfo=T0.tzinfo)
    frames = [
        cont_frame([bar(4, 100.0, 0.5), bar(748, 100.0, 0.9), bar(752, 100.0, 0.2)], flat(3, 0.01), flat(3, 0.25)),
        cont_frame([bar(4, 100.0, 0.0), bar(748, 100.0, 1.0), bar(752, 100.0, 1.0)], flat(3, 0.01), flat(3, 0.25), symbol=OTHER),
    ]
    result = run_cont(770, frames, pools={T0: [SYM, OTHER], feb: []})  # 2 月两个合约都掉出币池
    fills = result.fills.select("time", "symbol", "action", "weight_after", "reason")
    assert fills.to_dicts() == [
        {"time": T0 + 4 * HOUR, "symbol": SYM, "action": "open", "weight_after": pytest.approx(weight(0.5), rel=1e-15), "reason": None},
        {"time": feb + 8 * HOUR, "symbol": SYM, "action": "close", "weight_after": 0.0, "reason": cta.EXIT_DECAY},
    ]
    # S 持仓掉出币池后：满信度目标 12.8% > 当前 7.5%，但不许同向加仓；得分衰减到死区附近后照常清仓
    # T 没有持仓且已掉出币池：满信度信号也不开仓，甚至不参与决策
    assert result.counts["n_decisions"] == 4 and result.counts["n_targets"] == 3 and result.counts["n_orders"] == 2
    assert result.trades["symbol"].to_list() == [SYM] and result.trades["exit_time"].to_list() == [feb + 8 * HOUR]


def test_disaster_stop_ratchets_fills_conservatively_charges_taker_and_starts_a_cooldown():
    w, qty = weight(0.5), weight(0.5) / 100.0
    frames = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, 0.5, high=104.0), bar(12, 100.0, 0.5), bar(16, 100.0, 0.5),
                          bar(20, 100.0, 0.5), bar(24, 100.0, 0.5)], flat(6, 0.01), flat(6, 0.25))]
    result = run_cont(
        28, frames, prices={10: (93.0, 95.0, 91.0, 94.0)}, rules=cta.RuleParams(mode="continuous", cooldown_bars=3), fee_taker=TAKER,
    )
    stops = result.stops.drop("symbol", "side")
    assert stops["time"].to_list() == [T0 + 4 * HOUR, T0 + 8 * HOUR, T0 + 24 * HOUR]
    assert stops["stop"].to_list() == [88.0, 92.0, 88.0]  # 6 × ATR(2) = 12：建仓 100 − 12；第 8 小时极值上移到 104 → 104 − 12
    assert stops["extreme"].to_list() == [100.0, 104.0, 100.0] and (stops["atr"] == 2.0).all()
    fills = result.fills
    assert fills["action"].to_list() == ["open", "stop", "open"] and fills["time"].to_list() == [
        T0 + 4 * HOUR, T0 + 10 * HOUR, T0 + 24 * HOUR,
    ]
    # 第 10 小时 open 93、low 91 ≤ 止损线 92：按 min(open, stop) = 92 成交，Taker 费率
    stop = fills.row(1, named=True)
    assert stop["price"] == 92.0 and stop["qty"] == pytest.approx(qty, rel=1e-15) and stop["trade_side"] == "sell"
    assert stop["fee"] == pytest.approx(qty * 92.0 * TAKER, rel=1e-15) and stop["reason"] == cta.EXIT_STOP
    first = result.trades.row(0, named=True)
    assert first["exit_reason"] == cta.EXIT_STOP and first["exit_time"] == T0 + 10 * HOUR and first["exit_price"] == 92.0
    assert first["stop_initial"] == 88.0 and first["stop_final"] == 92.0 and first["extreme_final"] == 104.0
    assert first["price_pnl"] == pytest.approx(qty * (92.0 - 100.0), rel=1e-15)
    assert first["fee_open"] == pytest.approx(w * FEE, rel=1e-15) and first["fee_exit"] == pytest.approx(qty * 92.0 * TAKER, rel=1e-15)
    assert first["net_pnl"] == pytest.approx(first["price_pnl"] - first["fee_open"] - first["fee_exit"], rel=1e-15)
    # 冷静期 3 根柱 = 12 小时：第 12 / 16 / 20 小时的同向预测被挡，第 24 小时才能再开
    counts = result.counts
    assert counts["n_blocked_cooldown"] == 3 and counts["n_disaster_stops"] == 1 and counts["n_opens"] == 2 and counts["n_in_buffer"] == 1
    equity_at_reopen = 1.0 - w * FEE + qty * (92.0 - 100.0) - qty * 92.0 * TAKER
    assert fills.row(2, named=True)["notional"] == pytest.approx(w * equity_at_reopen, rel=1e-15)
    assert result.ledger.row(10, named=True)["equity"] == pytest.approx(equity_at_reopen, rel=1e-15)
    # 跳空穿线：open 84 已在止损线 88 之下，按更差的开盘价 84 成交
    gapped = run_cont(12, [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))], prices={8: (84.0, 90.0, 83.0, 85.0)})
    gap = gapped.fills.row(1, named=True)
    assert gap["price"] == 84.0 and gap["action"] == "stop" and gap["fee"] == pytest.approx(qty * 84.0 * FEE, rel=1e-15)
    assert gapped.counts["n_blocked_cooldown"] == 0 and gapped.trades.row(0, named=True)["stop_final"] == 88.0


def test_cooldown_blocks_only_the_stopped_direction_and_the_maker_tier_charges_taker_on_stops():
    frames = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, -0.5)], flat(2, 0.01), flat(2, 0.25))]
    prices = {6: (95.0, 96.0, 80.0, 90.0), **level(100.0, range(7, 20))}
    result = run_cont(20, frames, prices=prices, rules=cta.RuleParams(mode="continuous", cooldown_bars=3), fee=0.0003, fee_taker=TAKER)
    w, qty = weight(0.5), weight(0.5) / 100.0
    fills = result.fills.select("time", "position_side", "action", "trade_side", "price", "notional", "fee", "reason")
    assert fills["position_side"].to_list() == ["long", "long", "short"] and fills["action"].to_list() == ["open", "stop", "open"]
    assert fills["trade_side"].to_list() == ["buy", "sell", "sell"]  # 冷静期内反向（做空）不受限
    assert fills["reason"].to_list()[:2] == [None, cta.EXIT_STOP] and fills["reason"][2] is None
    assert fills.row(0, named=True)["fee"] == pytest.approx(w * 0.0003, rel=1e-15)  # 常规开仓按 Maker 费率
    assert fills.row(1, named=True)["fee"] == pytest.approx(qty * 88.0 * TAKER, rel=1e-15)  # 止损按 Taker 费率
    assert result.fee == 0.0003 and result.fee_taker == TAKER
    assert result.counts["n_blocked_cooldown"] == 0 and result.counts["n_disaster_stops"] == 1
    assert result.trades["exit_reason"].to_list() == [cta.EXIT_STOP, cta.EXIT_OPEN]


def test_stale_bars_close_the_position_at_the_last_valid_price():
    w, qty = weight(0.5), weight(0.5) / 100.0
    result = run_cont(40, [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))], missing=range(8, 40), fee_taker=TAKER)
    stale = result.fills.row(1, named=True)
    assert result.fills.height == 2 and stale["time"] == T0 + 31 * HOUR  # 连续缺线满 24 小时的那一刻强平
    assert stale["action"] == "stale" and stale["price"] == 100.0 and stale["fee"] == pytest.approx(qty * 100.0 * TAKER, rel=1e-15)
    assert stale["reason"] == cta.EXIT_STALE and stale["weight_after"] == 0.0
    trade = result.trades.row(0, named=True)
    assert trade["exit_reason"] == cta.EXIT_STALE and trade["exit_time"] == T0 + 31 * HOUR and trade["is_open"] is False
    assert trade["price_pnl"] == 0.0 and trade["net_pnl"] == pytest.approx(-w * FEE - qty * 100.0 * TAKER, rel=1e-15)
    assert result.counts["n_stale_closes"] == 1 and result.counts["n_orders"] == 1
    ledger = result.ledger
    assert (ledger["n_long"].to_list()[8:31] == [1] * 23) and (ledger["n_long"].to_list()[31:] == [0] * 9)
    equity = ledger["equity"].to_list()
    assert equity[31] == pytest.approx(trade["net_pnl"] + 1.0, rel=1e-15) and equity[31:] == [equity[31]] * 9
    assert (ledger["fees"].to_list()[8:31] == [0.0] * 23)


def test_reverse_books_one_episode_per_direction_and_the_episode_pnl_closes():
    prices = {**level(102.0, range(8, 12)), **level(104.0, range(12, 16)), **level(103.0, range(16, 40))}
    frames = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, -0.5), bar(12, 102.0, 0.5), bar(16, 104.0, 0.2)], flat(4, 0.01), flat(4, 0.25))]
    result = run_cont(40, frames, prices=prices, funding={5: 0.0001, 9: 0.0001})
    fills = result.fills
    assert fills.select("time", "position_side", "action", "trade_side").to_dicts() == [
        {"time": T0 + 4 * HOUR, "position_side": "long", "action": "open", "trade_side": "buy"},
        {"time": T0 + 8 * HOUR, "position_side": "long", "action": "reverse", "trade_side": "sell"},  # 多 → 空：先平旧方向
        {"time": T0 + 8 * HOUR, "position_side": "short", "action": "reverse", "trade_side": "sell"},
        {"time": T0 + 12 * HOUR, "position_side": "short", "action": "reverse", "trade_side": "buy"},  # 空 → 多
        {"time": T0 + 12 * HOUR, "position_side": "long", "action": "reverse", "trade_side": "buy"},
        {"time": T0 + 16 * HOUR, "position_side": "long", "action": "close", "trade_side": "sell"},
    ]
    assert fills["reason"].to_list() == [None, cc.EXIT_REVERSE, None, cc.EXIT_REVERSE, None, cta.EXIT_DECAY]
    non_open = fills.filter(pl.col("action") != "open")
    assert non_open.height == 5 and non_open["fee"].to_list() == pytest.approx(  # 反手与清仓都是常规调仓，不是紧急平仓
        [notional * FEE for notional in non_open["notional"]], rel=1e-15
    )
    w = weight(0.5)
    # 手工账本：决策时点的权益用柱收盘价盯市（浮盈为 0），成交在下一小时开盘
    cash, qty_long = 1.0, w / 100.0
    cash -= w * FEE
    cash += -qty_long * 100.0 * 0.0001  # 多头付正资金费
    equity_8 = cash
    cash += qty_long * (102.0 - 100.0) - qty_long * 102.0 * FEE
    qty_short = w * equity_8 / 102.0
    cash -= w * equity_8 * FEE
    cash += qty_short * 102.0 * 0.0001  # 空头收正资金费
    equity_12 = cash
    cash += -qty_short * (104.0 - 102.0) - qty_short * 104.0 * FEE
    qty_last = w * equity_12 / 104.0
    cash -= w * equity_12 * FEE
    cash += qty_last * (103.0 - 104.0) - qty_last * 103.0 * FEE
    expected = [
        ("long", 100.0, 102.0, qty_long * 2.0, w * FEE, qty_long * 102.0 * FEE, -qty_long * 100.0 * 0.0001, cc.EXIT_REVERSE),
        ("short", 102.0, 104.0, -qty_short * 2.0, w * equity_8 * FEE, qty_short * 104.0 * FEE, qty_short * 102.0 * 0.0001, cc.EXIT_REVERSE),
        ("long", 104.0, 103.0, -qty_last * 1.0, w * equity_12 * FEE, qty_last * 103.0 * FEE, 0.0, cta.EXIT_DECAY),
    ]
    for trade, (side, entry, exit_, price_pnl, fee_open, fee_exit, funding, reason) in zip(result.trades.iter_rows(named=True), expected, strict=True):
        assert (trade["side"], trade["entry_price"], trade["exit_price"], trade["exit_reason"]) == (side, entry, exit_, reason)
        assert trade["price_pnl"] == pytest.approx(price_pnl, rel=1e-12) and trade["funding_pnl"] == pytest.approx(funding, rel=1e-12)
        assert trade["fee_open"] == pytest.approx(fee_open, rel=1e-12) and trade["fee_exit"] == pytest.approx(fee_exit, rel=1e-12)
        assert trade["net_pnl"] == pytest.approx(price_pnl - fee_open - fee_exit + funding, rel=1e-12)
        assert trade["holding_hours"] == 4.0
    assert result.trades["net_pnl"].sum() == pytest.approx(cash - 1.0, rel=1e-12) == pytest.approx(result.equity[-1] - 1.0, rel=1e-12)
    counts = result.counts
    assert counts["n_flips"] == 2 and counts["n_opens"] == 1 and counts["n_flat_closes"] == 1 and counts["n_orders"] == 4
    assert result.trades.filter(pl.col("is_open")).height == 0


def test_increases_update_the_vwap_and_the_episode_keeps_its_peak_weight():
    prices = {**level(104.0, range(8, 12)), **level(106.0, range(12, 16)), **level(103.0, range(16, 40))}
    frames = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, 1.0), bar(12, 104.0, 0.4), bar(16, 106.0, 0.2)], flat(4, 0.01), flat(4, 0.25))]
    result = run_cont(40, frames, prices=prices)
    assert result.fills["action"].to_list() == ["open", "increase", "reduce", "close"]
    assert result.fills["price"].to_list() == [100.0, 104.0, 106.0, 103.0]
    assert result.fills["trade_side"].to_list() == ["buy", "buy", "sell", "sell"]
    # 手工账本（决策时点用柱收盘价盯市；加仓名义 = 权重差 × 决策时点权益，减仓 / 清仓按实际持仓数量）
    w_first = weight(0.5)
    qty_a = w_first / 100.0
    cash = 1.0 - w_first * FEE
    equity_8 = cash
    added = weight(1.0) - qty_a * 100.0 / equity_8
    qty_b = added * equity_8 / 104.0
    cash -= added * equity_8 * FEE
    equity_12 = cash + qty_a * (104.0 - 100.0)
    peak_qty, vwap = qty_a + qty_b, (qty_a * 100.0 + qty_b * 104.0) / (qty_a + qty_b)
    qty_reduced = (peak_qty * 104.0 / equity_12 - weight(0.4)) * equity_12 / 106.0
    realized = qty_reduced * (106.0 - vwap)
    cash += realized - qty_reduced * 106.0 * FEE
    qty_left = peak_qty - qty_reduced
    equity_16 = cash + qty_left * (106.0 - vwap)
    assert qty_left * 106.0 / equity_16 > 0.025  # 清仓指令超出缓冲带
    realized += qty_left * (103.0 - vwap)
    cash += qty_left * (103.0 - vwap) - qty_left * 103.0 * FEE
    fees = (w_first + added * equity_8) * FEE + qty_reduced * 106.0 * FEE + qty_left * 103.0 * FEE
    traded = w_first + added * equity_8 + qty_reduced * 106.0 + qty_left * 103.0
    assert result.fills["qty"].to_list() == pytest.approx([qty_a, qty_b, qty_reduced, qty_left], rel=1e-12)
    trade = result.trades.row(0, named=True)
    assert trade["is_open"] is False and trade["exit_reason"] == cta.EXIT_DECAY and trade["holding_hours"] == 12.0
    assert trade["qty"] == pytest.approx(peak_qty, rel=1e-12) and trade["entry_price"] == pytest.approx(vwap, rel=1e-12)
    assert trade["weight"] == pytest.approx(peak_qty * 104.0 / equity_8, rel=1e-12)  # 这段持仓到达过的峰值权重
    assert trade["notional"] == pytest.approx(peak_qty * 104.0, rel=1e-12) and trade["equity_at_entry"] == 1.0
    assert trade["price_pnl"] == pytest.approx(realized, rel=1e-12)
    assert trade["fee_open"] == pytest.approx((w_first + added * equity_8) * FEE, rel=1e-12)
    assert trade["fee_exit"] == pytest.approx((qty_reduced * 106.0 + qty_left * 103.0) * FEE, rel=1e-12)
    assert trade["net_pnl"] == pytest.approx(realized - fees, rel=1e-12) == pytest.approx(cash - 1.0, rel=1e-12)
    assert result.equity[-1] == pytest.approx(cash, rel=1e-12)
    assert result.ledger["fees"].sum() == pytest.approx(fees, rel=1e-12)  # 费用只落在实际成交的名义额上
    assert result.ledger["traded_notional"].sum() == pytest.approx(traded, rel=1e-12)
    counts = result.counts
    assert counts["n_opens"] == 1 and counts["n_increases"] == 1 and counts["n_reduces"] == 1 and counts["n_flat_closes"] == 1


def test_orders_defer_on_missing_bars_and_expire_at_the_next_decision():
    frame = [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))]
    # 第 4、5 小时没有有效 K 线：指令顺延到之后第一根有效 K 线（第 6 小时）的 open 成交，决策时刻仍是第 4 小时
    deferred = run_cont(12, frame, missing=range(4, 6))
    assert deferred.fills["time"].to_list() == [T0 + 6 * HOUR] and deferred.fills["decision_time"].to_list() == [T0 + 4 * HOUR]
    assert deferred.fills["price"].to_list() == [100.0] and deferred.counts["n_expired"] == 0 and deferred.n_expired_opens == 0
    # 一直到下一个决策点都没有有效 K 线：旧指令作废，新决策点按最新目标重新下单
    two = [cont_frame([bar(4, 100.0, 0.5), bar(8, 100.0, 0.5)], flat(2, 0.01), flat(2, 0.25))]
    expired = run_cont(12, two, missing=range(4, 8))
    assert expired.fills["time"].to_list() == [T0 + 8 * HOUR] and expired.fills["decision_time"].to_list() == [T0 + 8 * HOUR]
    assert expired.counts["n_expired"] == 1 and expired.n_expired_opens == 1 and expired.counts["n_orders"] == 2
    assert expired.counts["n_opens"] == 2 and expired.trades.height == 1
    # 之后再也没有有效 K 线：指令一直挂到窗口结束也没有成交
    never = run_cont(8, frame, missing=range(4, 8))
    assert never.fills.height == 0 and never.trades.height == 0 and (never.ledger["equity"] == 1.0).all()


def test_missing_sigma_or_a_one_sided_config_blocks_the_order():
    no_sigma = run_cont(12, [cont_frame([bar(4, 100.0, 0.5)], [float("nan")], flat(1, 0.25))])
    assert no_sigma.fills.height == 0 and no_sigma.counts["n_blocked_no_sigma"] == 1 and no_sigma.counts["n_targets"] == 1
    no_atr = run_cont(12, [cont_frame([bar(4, 100.0, 0.5, atr=float("nan"))], flat(1, 0.01), flat(1, 0.25))])
    assert no_atr.fills.height == 0 and no_atr.counts["n_blocked_no_sigma"] == 1  # 没有止损线可设：不下单
    long_only = cta.RuleParams(mode="continuous", allow_short=False)
    assert run_cont(12, [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))], rules=long_only).fills.height == 1
    short = run_cont(12, [cont_frame([bar(4, 100.0, -0.5)], flat(1, 0.01), flat(1, 0.25))], rules=long_only)
    assert short.fills.height == 0 and short.counts["n_targets"] == 0 and short.counts["n_orders"] == 0
    assert short.counts["n_decisions"] == 1


def test_continuous_mode_runs_on_the_default_constants_and_the_discrete_mode_keeps_its_own_result():
    frame = [cont_frame([bar(4, 100.0, 0.5)], flat(1, 0.01), flat(1, 0.25))]
    default = run_cont(12, frame)  # continuous=None：取 ContinuousParams() 的锁定缺省值
    explicit = run_cont(12, frame, continuous=cc.ContinuousParams())
    assert_identical(default.fills, explicit.fills) and assert_identical(default.ledger, explicit.ledger)
    assert_identical(default.trades, explicit.trades) and default.counts == explicit.counts
    assert list(default.counts) == list(cc.COUNT_KEYS) and default.fills.schema == cc.FILL_SCHEMA
    assert default.trades.schema == cta.TRADE_SCHEMA and default.stops.schema == cta.STOP_SCHEMA
    assert default.vol_history.height == 0  # 没开波动率目标时为空表
    assert default.entry_counts["n_candidates"] == 1 and default.entry_counts["n_blocked_cooldown"] == 0
    with pytest.raises(ValueError, match="continuous"):
        cc.ContinuousRunner(
            cta.build_hourly_bars(panel_from({SYM: {0: (100.0,) * 4 + (0.0,)}}, start=T0), [SYM], T0, T0), frame[0], {T0: [SYM]},
            cta.RuleParams(), cta.SizingParams(), cta.EngineParams(), FEE,
        )
    # 离散模式（默认）的结果没有成交明细与决策点计数
    panel = panel_from({SYM: {hour: (100.0, 100.0, 100.0, 100.0, 0.0) for hour in range(12)}}, start=T0)
    bars = cta.build_hourly_bars(panel, [SYM], T0, T0 + 11 * HOUR)
    discrete = cta.run_engine(bars, frame[0], {T0: [SYM]}, cta.RuleParams(), cta.SizingParams(), cta.EngineParams(), FEE)
    assert type(discrete) is cta.EngineResult and discrete.fills is None and not hasattr(discrete, "counts")


# ======================================================================================
# 三、合成面板上的零前视
# ======================================================================================
@pytest.fixture(scope="module")
def cont_world() -> SimpleNamespace:
    """合成面板上的连续模式全链路（C2 配置）：月度币池 → 4H 信号（σ / er_20 来自 compute_signals）→ 逐小时账本。"""
    params = cp.load_cta_params(load_config(C2_CONFIG), run_id="unit_c2")
    panel = make_synthetic_panel(n_symbols=cp.SMOKE_SYMBOLS, n_hours=24 * (params.smoke_warmup_days + cp.SMOKE_OOS_DAYS), seed=5)
    first, last = panel["timestamp"].min(), panel["timestamp"].max()
    params = replace(
        params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=params.smoke_warmup_days), oos_end=last,
    )
    inputs = cp.prepare_cta_inputs(panel, params)
    result = cta.run_engine(
        inputs.bars, inputs.signals, inputs.members, params.rules, params.sizing, params.engine, FEE,
        bar_hours=params.signals.bar_hours, continuous=params.continuous,
    )
    return SimpleNamespace(panel=panel, params=params, inputs=inputs, result=result, oos_start=params.oos_start)


@pytest.mark.slow
def test_continuous_world_trades_keeps_the_leverage_cap_and_reconciles_with_its_fills(cont_world):
    result, inputs, params = cont_world.result, cont_world.inputs, cont_world.params
    counts = result.counts
    assert counts["n_decisions"] > 1000 and counts["n_targets"] > 500 and counts["n_opens"] > 10 and result.fills.height > 50
    closed = result.trades.filter(~pl.col("is_open"))
    assert closed.height > 10 and set(result.trades["exit_reason"]) <= {
        cta.EXIT_OPEN, cta.EXIT_STOP, cta.EXIT_DECAY, cta.EXIT_STALE, cc.EXIT_REVERSE,
    }
    assert counts["n_in_buffer"] > 0 and counts["n_below_min_weight"] > 0  # 缓冲带与最小权重确实拦下了一部分目标
    assert set(result.fills["action"]) <= {"open", "increase", "reduce", "close", "reverse", "stop", "stale"}
    ledger = result.ledger
    assert ledger.height == 24 * cp.SMOKE_OOS_DAYS == inputs.bars.n_hours
    assert result.vol_history.height == ledger.height // params.signals.bar_hours  # 每个 4H 决策点一行 s_vol(t)
    assert result.max_alloc_gross_leverage <= params.sizing.max_gross_leverage
    assert result.max_mtm_gross_leverage == pytest.approx(ledger["gross_leverage"].max(), rel=1e-15)
    # 账务闭环：每段持仓（含期末未平仓的）的净损益加总恰好等于期末权益减初始净值
    assert result.trades["net_pnl"].sum() == pytest.approx(result.equity[-1] - 1.0, rel=1e-12, abs=1e-15)
    # 每段持仓与它的成交明细对得上：开仓侧 / 平仓侧的费用之和、到达过的峰值权重、首尾成交时刻
    fills = result.fills.to_dicts()
    for trade in result.trades.iter_rows(named=True):
        mine = [
            fill for fill in fills if fill["symbol"] == trade["symbol"] and fill["position_side"] == trade["side"]
            and trade["entry_time"] <= fill["time"] <= trade["exit_time"]
        ]
        assert mine and mine[0]["time"] == trade["entry_time"], trade["symbol"]
        opening = "buy" if trade["side"] == "long" else "sell"
        assert sum(fill["fee"] for fill in mine if fill["trade_side"] == opening) == pytest.approx(trade["fee_open"], rel=1e-12, abs=1e-15)
        assert sum(fill["fee"] for fill in mine if fill["trade_side"] != opening) == pytest.approx(trade["fee_exit"], rel=1e-12, abs=1e-15)
        assert max(fill["weight_after"] for fill in mine) == pytest.approx(trade["weight"], rel=1e-12)
        assert trade["is_open"] or mine[-1]["time"] == trade["exit_time"]


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (70, 1), (110, 2)])
@pytest.mark.slow
def test_zero_lookahead_at_three_cutoffs(cont_world, cutoff_day: int, seed: int):
    cutoff = cont_world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H 决策点或月初上
    tampered, future = tamper(cont_world.panel, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改全部行情与资金费率
    assert future.any() and (~future).sum() > 0
    params = cont_world.params
    inputs = cp.prepare_cta_inputs(tampered, params)
    result = cta.run_engine(
        inputs.bars, inputs.signals, inputs.members, params.rules, params.sizing, params.engine, FEE,
        bar_hours=params.signals.bar_hours, continuous=params.continuous,
    )
    # 1) 动态币池：cutoff 所在月及之前的月初不变
    assert inputs.pools.filter(pl.col("month_start") <= cutoff).equals(cont_world.inputs.pools.filter(pl.col("month_start") <= cutoff))
    assert {m: v for m, v in inputs.members.items() if m <= cutoff} == {m: v for m, v in cont_world.inputs.members.items() if m <= cutoff}
    # 2) 4H 信号（得分、σ、er_20 …）：cutoff 及之前闭合的柱逐位不变
    closed = pl.col("close_time") <= cutoff
    assert inputs.signals.filter(closed).height > 0
    assert_identical(inputs.signals.filter(closed), cont_world.inputs.signals.filter(closed))
    # 3) 账本、净值、成交明细与止损线：cutoff 及之前的每个小时逐位不变
    kept = pl.col("timestamp") <= cutoff
    hours = int((cutoff - cont_world.oos_start) / HOUR) + 1
    assert result.ledger.filter(kept).height == hours == cont_world.result.ledger.filter(kept).height
    assert_identical(result.ledger.filter(kept), cont_world.result.ledger.filter(kept))
    np.testing.assert_array_equal(result.equity[:hours], cont_world.result.equity[:hours])
    time = pl.col("time") <= cutoff
    assert_identical(result.fills.filter(time), cont_world.result.fills.filter(time))
    assert result.stops.filter(time).height > 0
    assert_identical(result.stops.filter(time), cont_world.result.stops.filter(time))
    # 4) 成交记录：cutoff 之前已平仓的整条记录不变（交易表按入表时间排序，比较前按开仓时刻重排）
    done = pl.col("exit_time") < cutoff + HOUR
    assert result.trades.filter(done).height == cont_world.result.trades.filter(done).height
    assert_identical(
        result.trades.filter(done).sort(["entry_time", "symbol"]), cont_world.result.trades.filter(done).sort(["entry_time", "symbol"]),
    )
    # 正向对照：篡改确实改变了 cutoff 之后的世界（测试不是空转）
    assert result.equity[-1] != cont_world.result.equity[-1] or result.fills.height != cont_world.result.fills.height


# ======================================================================================
# 四、配置、汇总与落盘
# ======================================================================================
def load(config: str) -> cp.CtaParams:
    return cp.load_cta_params(load_config(config), run_id="x")


def test_c1_only_tightens_the_listing_age_of_r2_and_c2_only_switches_the_rule_mode():
    r2, c1, c2 = load(R2_CONFIG), load(C1_CONFIG), load(C2_CONFIG)
    # C1 相对 R2：只把上市门槛 30 天收紧到 180 天，另开两项不改规则的诊断（集中度审计、Maker 专项档）
    assert replace(c1.universe, min_list_bars=720) == r2.universe and c1.universe.min_list_bars == 4320 == 180 * 24
    for name in ("signals", "rules", "sizing", "engine", "cost"):
        assert getattr(c1, name) == getattr(r2, name), name
    for name in ("panel_start", "panel_end", "oos_start", "oos_end"):
        assert getattr(c1, name) == getattr(r2, name), name
    assert c1.continuous is None and c1.rules.mode == "discrete" and c1.audit_concentration and c1.maker_cost == cp.MakerCost()
    assert r2.maker_cost is None and not r2.audit_concentration and r2.continuous is None
    assert (c1.maker_cost.fee_one_way, c1.maker_cost.fee_taker_one_way) == (0.0003, 0.0008)
    # C2 相对 C1：只切换规则模式；数据、币池、信号、定仓、成本逐字相同
    for name in ("universe", "signals", "sizing", "engine", "cost", "maker_cost", "audit_concentration", "panel_start", "oos_start", "oos_end"):
        assert getattr(c2, name) == getattr(c1, name), name
    assert c2.rules == replace(c1.rules, mode="continuous", funding_crowd_guard=False, crowd_multiplier=0.5, require_delta_confirm=False,
                               min_er_20=None, max_extension_atr=None)
    assert c2.continuous == cc.ContinuousParams() and c2.rules.mode == "continuous"
    assert c2.sizing.max_coin_weight == 0.25 and c2.sizing.max_gross_leverage == 1.5 and c2.rules.cooldown_bars == 6
    assert "连续" in cp.config_line(c2) and "连续" not in cp.config_line(c1)
    # 规则模式只能二选一；连续模式必须给出连续常数段
    with pytest.raises(ValueError, match="mode"):
        cta.RuleParams(mode="breakout")
    cfg = load_config(C2_CONFIG)
    with pytest.raises(ValueError, match="不应出现 continuous"):
        cp.load_cta_params({**cfg, "rules": {**cfg["rules"], "mode": "discrete"}})  # 离散模式不得带 continuous 段
    assert cp.load_cta_params({**cfg, "continuous": None}).continuous == cc.ContinuousParams()  # 缺省即锁定值


def test_config_loader_treats_the_continuous_section_as_optional_locked_defaults():
    cfg = load_config(C1_CONFIG)
    assert cp.load_cta_params(cfg).continuous is None
    with pytest.raises(ValueError, match="不应出现 continuous"):
        cp.load_cta_params({**cfg, "continuous": {"dead_zone": 0.2}})  # 离散模式不得出现 continuous 段
    turned_on = {**cfg, "rules": {**cfg["rules"], "mode": "continuous"}}
    assert cp.load_cta_params(turned_on).continuous == cc.ContinuousParams()  # 连续模式缺省取锁定常数
    switched = cp.load_cta_params({**turned_on, "continuous": {"dead_zone": 0.2, "ramp": 0.5}})
    assert switched.continuous == cc.ContinuousParams(dead_zone=0.2, ramp=0.5) and switched.continuous.er_floor == 0.40
    with pytest.raises(ValueError, match="不认识"):
        cp.load_cta_params({**turned_on, "continuous": {"no_such_knob": 1.0}})
    with pytest.raises(ValueError):
        cp.load_cta_params({**turned_on, "continuous": {"er_floor": 0.0}})  # 越界常数由数据类校验拦下


@pytest.mark.parametrize("config, mode, files", [
    (C1_CONFIG, "discrete", sorted([*cp.REPORT_FILES, *cp.DETAIL_FILES, cp.VOL_HISTORY_FILE])),
    (C2_CONFIG, "continuous", sorted([*cp.REPORT_FILES, *cp.DETAIL_FILES, cp.VOL_HISTORY_FILE, cp.FILLS_FILE])),
])
@pytest.mark.slow
def test_phase5_smoke_writes_the_audit_the_maker_tier_and_the_fills(tmp_path, config: str, mode: str, files: list[str]):
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    summary = cp.run_phase4_cta(cfg, smoke=True, run_id=f"unit_{mode}", console=cp.make_console())
    assert summary["smoke"] and summary["data"]["source"] == "synthetic" and summary["window"]["n_days"] == cp.SMOKE_OOS_DAYS
    assert ("phase5" in summary) == (mode == "continuous")  # 离散模式的汇总键集不多出 phase5
    assert set(summary["concentration"]) == {
        "n_symbols", "n_trades", "sum_net_pnl", "gross_profit", "gross_loss", "top_symbol", "top5_symbols_share_of_gross_profit",
        "top_trade", "top5_trades_share_of_net", "top_symbols", "top_trades", "min_listing_days_at_entry", "median_listing_days_at_entry",
    }
    audit = summary["concentration"]
    assert audit["n_trades"] == summary["trades"]["n_trades"] and audit["n_trades"] > 0
    assert audit["min_listing_days_at_entry"] >= 180.0  # 剔除 180 天内次新币后，每笔开仓距首根 K 线都不低于 180 天
    assert audit["median_listing_days_at_entry"] >= audit["min_listing_days_at_entry"]
    assert "listing_days" in audit["top_trade"] and "listing_days" in audit["top_trades"][0]
    if mode == "continuous":
        phase5 = summary["phase5"]
        assert phase5["params"] == asdict(cc.ContinuousParams()) and list(phase5["counts"]) == list(cc.COUNT_KEYS)
        assert 0.0 <= phase5["in_buffer_share"] <= 1.0 and phase5["n_fills"] > 0 and phase5["n_expired_opens"] >= 0
    maker = summary["maker_stress"]
    assert (maker["fee_one_way"], maker["fee_taker_one_way"]) == (0.0003, 0.0008) and len(summary["stress"]) == 4
    assert [row["cost_one_way"] for row in summary["stress"]] == [0.0005, 0.0008, 0.001, 0.0015]
    assert maker["n_trades"] <= summary["trades"]["n_trades"] and set(maker) >= set(cp.PERFORMANCE_KEYS)
    assert summary["flows"]["sum_fees"] > 0.0 and summary["flows"]["sum_traded_notional"] > 0.0
    out_dir = tmp_path / "outputs" / f"unit_{mode}"
    assert sorted(path.name for path in out_dir.iterdir()) == files
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    snapshot = (out_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    assert "min_list_bars: 4320" in snapshot and "maker_cost:" in snapshot and "audit_concentration: true" in snapshot
    assert ("continuous:" in snapshot) == (mode == "continuous")
    if mode == "continuous":
        fills = pl.read_csv(out_dir / cp.FILLS_FILE)
        assert fills.columns == list(cc.FILL_SCHEMA) and fills.height == summary["phase5"]["n_fills"]
        assert set(fills["action"]) <= {"open", "increase", "reduce", "close", "reverse", "stop", "stale"}
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    for title in ("小资金 Maker 调仓专项档", "利润集中度审计"):
        assert title in text, title
    assert ("阶段五连续预测 + 惰性缓冲带" in text) == (mode == "continuous")
    assert_tables_well_formed(text)


@pytest.mark.slow
def test_continuous_cli_smoke_test(capsys):
    assert cta_cli(["--smoke-test", "--no-save", "--config", C2_CONFIG, "--run-id", "cli_cont_smoke"]) == 0
    assert "冒烟模式" in capsys.readouterr().out
    assert cta_cli(["--smoke-test", "--no-save", "--config", C1_CONFIG, "--run-id", "cli_c1_smoke"]) == 0


def test_continuous_module_only_depends_on_the_cta_branch_and_has_no_hardcoded_paths():
    path = REPO_ROOT / "src" / "cta" / "continuous.py"
    assert src_roots(imported_modules(path)) <= SHARED | {"src.cta"} and "src.cta" in src_roots(imported_modules(path))
    assert "src.meta_ai" not in src_roots(imported_modules(path)) and "src.carry" not in src_roots(imported_modules(path))
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value[:3] not in {"E:/", "E:\\", "C:/", "C:\\"}, f"硬编码绝对路径 {node.value}"
            assert "archive/" not in node.value and "route_a" not in node.value, node.value[:60]
