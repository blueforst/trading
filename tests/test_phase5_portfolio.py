"""阶段五统一账户双支柱组合层的账务、防泄露、配置与隔离测试（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 4、5 节）。

覆盖：
1. **统一账户现金恒等式**：``Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL`` 每小时误差为 0，``equity = E0 + CTA 累计损益 +
   Carry 累计损益`` 的归因恒等式，``Futures_Equity`` 全程为正（保证金率跌破 30% 就在下一小时开盘把 Carry 配对减半）；
2. **等价性**：不带 CTA 的统一账户与单支柱 Carry 账本、逐配对记录、逐腿成交逐位相同；
3. **两条腿各自全额扣费**：Carry 做空与 CTA 做多同一个永续时两边都按名义额收足费用；
4. **账户级闸门**：永续名义上限（测试里把 2.2× 调低以便触发）按成交后的权益算，只约束新增加仓；
   保证金警戒把 Carry 配对减半后保证金率回到线以上；
5. **零前视**：篡改截断时刻之后一根 K 线起的永续 / 现货 / 资金费率，统一账户账本与两条腿已了结的记录逐元素不变；
6. **配置**：P1 / P2 的两条腿与 C1 / C2、Y1 只差规格书指明的三项常数；分支隔离（AST）：cta / carry / meta_ai 互不导入，
   portfolio 只能调用 cta 与 carry、不得导入 meta_ai；配置里不得出现 macro 段；
7. 编排与命令行冒烟、横向对比只读已落盘的汇总。
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from landed_paths import needs_dev_window_reports
from scripts import compare_phase5 as compare_script
from scripts.compare_phase5 import main as compare_cli
from scripts.run_phase5_portfolio import main as portfolio_cli
from src.config import REPO_ROOT, load_config
from src.carry import backtester as cb
from src.carry import pipeline as lv
from src.carry import signals as cs
from src.carry import universe as cu
from src.carry.spot_data import SMOKE_HOURS, make_synthetic_markets
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta.signals import SignalParams
from src.judge import backtester as bt
from src.judge.universe import UniverseParams
from src.portfolio import compare_p5
from src.portfolio import dual_pillar as dp
from src.portfolio import pipeline as pp
from test_phase4_cta import bar, breakout, panel_from, signal_frame
from test_phase4_meta_ai import SHARED, imported_modules, src_roots
from test_phase5_carry import COST, HOUR, T0, assert_identical, assert_tables_well_formed, make_bars, tamper

SYM = "S/USDT:USDT"
FEE = 0.0008
P1_CONFIG = "configs/portfolio/p5_port_p1_carry_c1.yaml"
P2_CONFIG = "configs/portfolio/p5_port_p2_carry_c2.yaml"
C1_CONFIG = "configs/cta/p5_cta_c1_mature_r2.yaml"
C2_CONFIG = "configs/cta/p5_cta_c2_continuous.yaml"
Y1_CONFIG = "configs/carry/p5_carry_y1_baseline.yaml"
SUMMARIES = (
    ("cta", "p4s2_cta_r2_micro"), ("cta", "p5_cta_c1_mature_r2"), ("cta", "p5_cta_c2_continuous"),
    ("carry", "p5_carry_y1_baseline"), ("portfolio", "p5_port_p1_carry_c1"), ("portfolio", "p5_port_p2_carry_c2"),
)


# --------------------------------------------------------------------------------------
# 手工构造两条腿的输入
# --------------------------------------------------------------------------------------
def hand_cta(end: dt.datetime, rules: cta.RuleParams, sizing: cta.SizingParams | None = None) -> cp.CtaParams:
    """只有窗口与规则有意义的 CTA 参数（行情与信号另外手工给出）。"""
    root = REPO_ROOT
    return cp.CtaParams(
        run_id="unit_cta", run_name="unit_cta", seed=1, output_dir=root / "outputs", reports_dir=root / "reports",
        panel_dir=root / "data", panel_start=T0, panel_end=end, oos_start=T0, oos_end=end, smoke_warmup_days=1,
        universe=UniverseParams(), signals=SignalParams(), rules=rules, sizing=sizing or cta.SizingParams(),
        engine=cta.EngineParams(btc_symbol="BTC/USDT:USDT"), cost=bt.CostParams(),
    )


def hand_carry(end: dt.datetime, account: cb.AccountParams) -> lv.CarryParams:
    """双支柱的 Carry 参数：单配对 9%、现货上限 45%（规格书第 4 节）。"""
    root = REPO_ROOT
    return lv.CarryParams(
        run_id="unit_carry", run_name="unit_carry", seed=1, output_dir=root / "outputs", reports_dir=root / "reports",
        perp_panel_dir=root / "data", spot_panel_dir=root / "data", panel_start=T0, panel_end=end, oos_start=T0, oos_end=end,
        smoke_warmup_days=1, btc_symbol="BTC/USDT:USDT", periods_per_year=365, universe=cu.CarryUniverseParams(),
        signals=cs.SignalParams(), rules=cb.CarryRules(pair_spot_weight=0.09, max_total_spot_weight=0.45), account=account,
        cost=lv.CarryCostParams(), audit_concentration=False,
    )


def no_btc() -> pl.DataFrame:
    return pl.DataFrame({"date": pl.Series([], dtype=pl.Date), "btc_ret": pl.Series([], dtype=pl.Float64)})


def hand_cta_inputs(n_hours: int, signals: list[tuple], *, funding: dict[int, float] | None = None) -> cp.CtaInputs:
    """价格恒定在 100 的 1H 行情 + 手工给定的 4H 信号柱；``funding`` 是各小时的资金费率。"""
    end = T0 + (n_hours - 1) * HOUR
    panel = panel_from({SYM: {hour: (100.0, 100.0, 100.0, 100.0, (funding or {}).get(hour, 0.0)) for hour in range(n_hours)}}, start=T0)
    return cp.CtaInputs(
        pools=pl.DataFrame(), members={T0: [SYM]}, signals=signal_frame(SYM, signals, start=T0),
        bars=cta.build_hourly_bars(panel, [SYM], T0, end), btc_bars=cta.build_hourly_bars(panel, [], T0, end), btc_ret=no_btc(),
    )


def hand_carry_inputs(bars: cb.PairBars) -> lv.CarryInputs:
    return lv.CarryInputs(
        pairs_all=bars.pairs, universes=pl.DataFrame(schema=cu.POOL_SCHEMA), pools={T0: bars.pairs["perp_symbol"].to_list()},
        bars=bars, btc_ret=no_btc(),
    )


def pair(symbol: str) -> tuple[str, str, int]:
    return (symbol, symbol.replace(":USDT", ""), 1)


def five_pairs() -> tuple[tuple[str, str, int], ...]:
    return tuple(pair(f"P{i:02d}/USDT:USDT") for i in range(5))


def row(ledger: pl.DataFrame, hour: int) -> dict:
    return ledger.row(hour, named=True)


def run_unified(n_hours: int, signals: list[tuple], carry_bars: cb.PairBars, *, leverage: float = 2.2, rules=None, sizing=None,
                cta_funding: dict[int, float] | None = None) -> dp.UnifiedResult:
    end = T0 + (n_hours - 1) * HOUR
    return dp.run_unified_account(
        hand_cta_inputs(n_hours, signals, funding=cta_funding), hand_cta(end, rules or cta.RuleParams(), sizing),
        hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams(max_futures_leverage=leverage)), COST, cta_cost=FEE,
    )


# ======================================================================================
# 一、统一账户的账务
# ======================================================================================
def test_unified_account_without_cta_reproduces_the_standalone_carry_ledger():
    hours = np.arange(120)
    bars = make_bars(
        120, pairs=(pair("S/USDT:USDT"), pair("T/USDT:USDT")), basis=np.where(hours >= 30, 0.04, 0.0),
        ann3=np.where(hours < 40, 0.30, -0.10), funding={16: 0.0002, 48: -0.0003}, invalid=(70, 71),
    )
    end = T0 + 119 * HOUR
    carry_params = hand_carry(end, cb.AccountParams(max_futures_leverage=0.2))  # 上限压到 16.7%：只够开 1 个配对，让额度检查真的被触发
    alone = cb.run_carry_backtest(bars, {T0: bars.pairs["perp_symbol"].to_list()}, carry_params.rules, carry_params.account, COST)
    solo = dp.run_unified_account(
        hand_cta_inputs(120, [bar(4, 100.0, 0.0)]), hand_cta(end, cta.RuleParams()), hand_carry_inputs(bars), carry_params, COST, with_cta=False
    )
    assert solo.cta_result is None and solo.cta_cost == FEE
    assert_identical(solo.ledger.select(list(cb.ACCOUNT_LEDGER_SCHEMA)), alone.ledger)  # 逐位相同
    assert solo.carry_result.trades.equals(alone.trades) and solo.carry_result.fills.equals(alone.fills)
    assert solo.carry_result.counts == alone.counts and alone.counts["n_blocked_margin"] > 0 and alone.counts["n_halvings"] == 0
    assert (solo.ledger["cta_gross_notional"] == 0.0).all() and (solo.ledger["n_long"] == 0).all()
    assert solo.ledger["cta_gross_leverage"].is_nan().all()


def test_unified_account_books_both_legs_and_keeps_the_cash_identities():
    carry_bars = make_bars(160, pairs=(pair("S/USDT:USDT"), pair("T/USDT:USDT")), funding={16: 0.0001})
    result = run_unified(160, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars, cta_funding={16: 0.0001})
    ledger = result.ledger
    # 资产负债表恒等式：每小时误差为 0；永续浮盈与名义是两条腿的合计
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    np.testing.assert_array_equal(ledger["perp_upnl"].to_numpy(), (ledger["cta_unrealized"] + ledger["carry_unrealized"]).to_numpy())
    np.testing.assert_array_equal(
        ledger["perp_gross_notional"].to_numpy(), (ledger["cta_gross_notional"] + ledger["carry_perp_notional"]).to_numpy()
    )
    assert (ledger["futures_equity"] > 0.0).all() and (ledger["usdt_cash"] > 0.0).all()
    # CTA 腿：第 4 小时开盘做多（ATR 定仓 0.008 / (3 × 2%) = 13.33%），第 100 小时开盘趋势衰减平仓
    trade = result.cta_result.trades.row(0, named=True)
    weight = 0.008 / (3.0 * 0.02)
    assert trade["entry_time"] == T0 + 4 * HOUR and trade["exit_time"] == T0 + 100 * HOUR and trade["exit_reason"] == cta.EXIT_DECAY
    assert trade["weight"] == pytest.approx(weight, rel=1e-15) and trade["fee_open"] == pytest.approx(weight * FEE, rel=1e-15)
    assert trade["fee_exit"] == pytest.approx(weight * FEE, rel=1e-15)
    assert trade["funding_pnl"] == pytest.approx(-weight * 0.0001, rel=1e-15)  # 多头付正资金费
    assert trade["net_pnl"] == pytest.approx(-2 * weight * FEE - weight * 0.0001, rel=1e-12)
    assert result.cta_result.ledger["equity"].to_list() == ledger["equity"].to_list()  # CTA 腿账本的权益列是账户口径
    assert result.cta_result.ledger["cash"].to_list() == ledger["usdt_cash"].to_list()
    # Carry 腿：第 8 小时开盘建 2 个配对，现货本金与四条腿的费用实扣
    at_open = row(ledger, 8)
    notional = 0.09 * (1.0 - weight * FEE)  # 决策时点权益 = 1 − CTA 的开仓费
    assert at_open["n_pairs"] == 2 and at_open["n_long"] == 1 and at_open["n_short"] == 0
    assert at_open["spot_mv"] == pytest.approx(2 * notional, rel=1e-15)
    assert at_open["usdt_cash"] == pytest.approx(1.0 - weight * FEE - 2 * notional * (1.0 + 0.001 + 0.0008), rel=1e-15)
    assert at_open["spot_weight"] == pytest.approx(2 * notional / at_open["equity"], rel=1e-15)
    assert row(ledger, 15)["spot_mv"] == pytest.approx(2 * notional, rel=1e-15) and row(ledger, 15)["carry_funding_pnl"] == 0.0
    assert row(ledger, 16)["carry_funding_pnl"] == pytest.approx(2 * notional * 0.0001, rel=1e-15)  # 结算小时开盘才建仓的不计当小时
    perp_fees = result.carry_result.fills.filter((pl.col("leg") == "perp") & (pl.col("action") == "open"))["fee"].to_list()
    assert perp_fees == [pytest.approx(notional * FEE, rel=1e-15)] * 2  # Carry 做空 S 的同时 CTA 做多 S：两边各自全额扣费
    assert result.carry_result.fills.filter(pl.col("perp_symbol") == SYM).height == 2
    assert result.carry_result.trades.filter(pl.col("is_open")).height == 2  # Carry 配对持有到窗口末
    # 归因恒等式：equity = E0 + CTA 累计损益 + Carry 累计损益
    check = dp.account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    attribution = dp.pillar_attribution(ledger, initial_equity=1.0)
    cta_pnl = -2 * weight * FEE - weight * 0.0001
    carry_pnl = -2 * notional * (0.001 + 0.0008) + 2 * notional * 0.0001
    assert attribution["cta_pnl"] == pytest.approx(cta_pnl, rel=1e-12) and attribution["carry_pnl"] == pytest.approx(carry_pnl, rel=1e-12)
    assert attribution["total_pnl"] == pytest.approx(cta_pnl + carry_pnl, rel=1e-12) == pytest.approx(result.equity[-1] - 1.0, rel=1e-12)
    assert attribution["funding_net_total"] == pytest.approx(-weight * 0.0001 + 2 * notional * 0.0001, rel=1e-12)
    assert attribution["fees_total"] == pytest.approx(2 * weight * FEE + 2 * notional * 0.0018, rel=1e-12)
    daily = dp.daily_pillar_returns(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert daily.height == 7 and daily["date"].to_list()[0] == T0.date()  # 160 小时 = 7 个自然日的最后一小时
    correlation = dp.pillar_correlation(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert correlation["n_days"] == 7 and -1.0 <= correlation["rho"] <= 1.0 and correlation["by_year"] == [
        {"year": 2024, "rho": correlation["rho"], "n_days": 7}
    ]
    years = dp.yearly_pillars(result.timestamps, ledger, initial_equity=1.0)
    assert len(years) == 1 and years[0]["nav"] == pytest.approx(result.equity[-1], rel=1e-15)
    assert years[0]["cta_contribution"] == pytest.approx(cta_pnl, rel=1e-12) and years[0]["carry_contribution"] == pytest.approx(carry_pnl, rel=1e-12)


def test_margin_guard_halves_carry_at_the_next_open_and_the_margin_ratio_recovers():
    hours = np.arange(80)
    # 5 个配对 × 9% = 45% 现货；第 20 小时永续相对现货跳涨 100%：Carry 空头浮亏 45%，期货保证金权益被压到警戒线以下
    carry_bars = make_bars(80, pairs=five_pairs(), basis=np.where(hours >= 20, 1.0, 0.0), signal_basis=0.0)
    result = run_unified(80, [bar(4, 100.0, 0.0)], carry_bars)
    ledger = result.ledger
    assert ledger.filter(pl.col("margin_guard"))["timestamp"].to_list() == [T0 + 20 * HOUR]
    assert row(ledger, 21)["carry_n_halvings"] == 5 and result.carry_result.counts["n_halvings"] == 5
    ratio = ledger["margin_ratio"].to_numpy()
    assert ratio[20] < 0.30 < ratio[21] and ratio[21:].min() > 0.30  # 卖出一半现货回笼现金补保证金后回到线以上
    assert row(ledger, 20)["spot_mv"] == pytest.approx(2 * row(ledger, 21)["spot_mv"], rel=1e-12)
    assert (ledger["futures_equity"] > 0.0).all()
    assert row(ledger, 20)["futures_equity"] == pytest.approx(1.0 - 0.45 - 5 * 0.09 * 0.0018 - 0.45, rel=1e-12)  # 现金 − 空头浮亏
    fees = 0.225 * 0.001 + 0.45 * 0.0008  # 减半的 5 个配对：卖出现货 0.225（Maker 0.1%）+ 买回永续 0.45（Taker 0.08%）
    assert row(ledger, 21)["carry_n_halvings"] == 5 and row(ledger, 21)["carry_realized_pnl"] == pytest.approx(-0.225, rel=1e-12)
    assert row(ledger, 21)["usdt_cash"] == pytest.approx(row(ledger, 20)["usdt_cash"] - fees, rel=1e-12)  # 卖币回款 0.225 − 买回空头 0.45 + 已在浮亏里的 0.225
    # 期货保证金权益 = 现金 + 永续浮盈：现货不在其中，卖出一半现货的回款 0.225 全部变成保证金；买回空头只是把浮亏变成实亏
    assert row(ledger, 21)["futures_equity"] == pytest.approx(row(ledger, 20)["futures_equity"] + 0.225 - fees, rel=1e-12)
    assert row(ledger, 21)["equity"] == pytest.approx(row(ledger, 20)["equity"] - fees, rel=1e-12)  # 总权益只少手续费
    assert row(ledger, 21)["perp_gross_notional"] == pytest.approx(0.45, rel=1e-12)  # 空头名义减半
    assert row(ledger, 21)["margin_ratio"] == pytest.approx((row(ledger, 20)["futures_equity"] + 0.225 - fees) / 0.45, rel=1e-12)
    assert row(ledger, 21)["spot_weight"] == pytest.approx(0.225 / row(ledger, 21)["equity"], rel=1e-12)
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0


def test_account_level_cap_holds_after_the_fill_and_only_limits_new_exposure():
    carry_bars = make_bars(80, pairs=five_pairs())
    sizing = cta.SizingParams(min_alloc_weight=0.01)
    inputs = [breakout(12, 100.0, score=0.5)]  # CTA 在 Carry 建仓（第 8 小时）之后才想开仓
    capped = run_unified(80, inputs, carry_bars, leverage=0.9, sizing=sizing)  # 把账户上限调低到 0.9× 以便触发
    ledger = capped.ledger
    assert (ledger["perp_gross_notional"].to_numpy() <= 0.9 * ledger["futures_equity"].to_numpy() + 1e-12).all()  # 成交后也不超上限
    assert row(ledger, 12)["perp_gross_notional"] == pytest.approx(0.9 * row(ledger, 12)["futures_equity"], rel=1e-9)  # 正好顶在上限
    futures_equity = 1.0 - 0.45 - 5 * 0.09 * 0.0018  # CTA 开仓前的期货保证金权益（手算）
    assert row(ledger, 11)["futures_equity"] == pytest.approx(futures_equity, rel=1e-12)
    assert row(ledger, 12)["cta_gross_notional"] == pytest.approx((0.9 * futures_equity - 0.45) / (1.0 + 0.9 * FEE), rel=1e-9)
    assert row(ledger, 11)["carry_perp_notional"] == pytest.approx(0.45, rel=1e-9)  # 已有的 Carry 仓位不受影响
    blocked = run_unified(80, inputs, carry_bars, leverage=0.83, sizing=sizing)
    assert blocked.cta_result.trades.height == 0  # Carry 把账户额度占满：CTA 的新开仓直接跳过
    assert (blocked.ledger["cta_gross_notional"] == 0.0).all() and blocked.ledger["n_pairs"].to_list()[8:] == [5] * 72
    carry_limited = run_unified(12, [bar(4, 100.0, 0.0)], make_bars(12, pairs=five_pairs()), leverage=0.5)  # 只经历第 8 小时这一个决策点
    assert row(carry_limited.ledger, 8)["n_pairs"] == 3 and carry_limited.carry_result.counts["n_blocked_margin"] == 2  # 超出可开额度的配对跳过
    assert row(carry_limited.ledger, 8)["perp_gross_notional"] <= 0.5 * row(carry_limited.ledger, 8)["futures_equity"]
    assert cb.perp_room(1.0, 0.0, 0.0, 2.2, COST, -0.001) == pytest.approx(2.2 / (1.0 + 2.2 * 0.0008 + 2.2 * 1.001 / 0.999), rel=1e-15)
    assert cb.perp_room(0.4, 0.9, 0.0, 2.2, COST, 0.0) < 0.0  # 已超限：新开额度为负，任何配对都开不出来


# ======================================================================================
# 二、合成行情上的统一账户与零前视
# ======================================================================================
@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成行情上的完整链路：两条腿各自的币池 / 信号 / 行情 + 统一账户回放（离散 CTA 腿）。"""
    params = pp.load_portfolio_params(load_config(P1_CONFIG), run_id="unit_p1")
    perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=11)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    warm = dt.timedelta(days=params.carry.smoke_warmup_days)
    params = replace(
        params,
        cta=replace(params.cta, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        carry=replace(params.carry, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
    )
    cta_inputs, carry_inputs = cp.prepare_cta_inputs(perp, params.cta), lv.prepare_carry_inputs(perp, spot, params.carry)
    cost = params.carry.cost.at(FEE)
    result = dp.run_unified_account(cta_inputs, params.cta, carry_inputs, params.carry, cost, cta_cost=FEE)
    return SimpleNamespace(
        perp=perp, spot=spot, params=params, cta_inputs=cta_inputs, carry_inputs=carry_inputs, result=result, cost=cost,
        oos_start=params.carry.oos_start,
    )


@pytest.mark.slow
def test_synthetic_world_keeps_every_identity_and_the_futures_equity_positive(world):
    ledger = world.result.ledger
    assert ledger.height == SMOKE_HOURS - 24 * 200 == world.carry_inputs.bars.n_hours == world.cta_inputs.bars.n_hours
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    assert dp.account_check(ledger, initial_equity=1.0)["max_attribution_error"] < 1e-12
    assert (ledger["futures_equity"] > 0.0).all()
    assert (ledger["cta_gross_leverage"].drop_nans() <= 1.0 + 1e-12).all()  # CTA 总杠杆上限 1.0 × s_vol ≤ 1.0
    # Carry 现货总配置上限 45% 约束的是每个开仓决策时点的配额（上一小时收盘的现货市值 + 新开 9% × 个数，除以决策时点权益）；
    # 开仓之后随价格漂移可以略高于 45%（不强制再平衡）
    n_pairs, spot_mv, equity = ledger["n_pairs"].to_numpy(), ledger["spot_mv"].to_numpy(), ledger["equity"].to_numpy()
    opened = n_pairs[1:] > n_pairs[:-1]
    assert opened.any() and n_pairs.max() <= 5
    quota = (spot_mv[:-1] / equity[:-1] + 0.09 * (n_pairs[1:] - n_pairs[:-1]))[opened]
    assert (quota <= 0.45 + 1e-12).all() and quota.max() > 0.44  # 配额顶在上限内，并且确实用满过
    assert world.result.carry_result.counts["n_blocked_spot_quota"] > 0
    assert ledger["cta_fees"].sum() > 0.0 and ledger["carry_fees_spot"].sum() > 0.0 and ledger["carry_fees_perp"].sum() > 0.0
    assert world.result.cta_result.trades.height > 0 and world.result.carry_result.trades.height > 0
    assert world.cta_inputs.btc_ret.height > 0 and world.params.cta.sizing.max_gross_leverage == 1.0


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (60, 1), (90, 2)])
@pytest.mark.slow
def test_zero_lookahead_at_three_cutoffs(world, cutoff_day: int, seed: int):
    cutoff = world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H / 8H 决策点或月初上
    perp, _ = tamper(world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    spot, _ = tamper(world.spot, cutoff + HOUR, seed + 100, funding=False)  # 以及现货行情
    params = world.params
    cta_inputs, carry_inputs = cp.prepare_cta_inputs(perp, params.cta), lv.prepare_carry_inputs(perp, spot, params.carry)
    result = dp.run_unified_account(cta_inputs, params.cta, carry_inputs, params.carry, world.cost, cta_cost=FEE)
    first = int((cutoff + HOUR - world.oos_start) / HOUR)
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), world.result.ledger.filter(kept))  # 统一账户账本：误差为 0
    stamp = pl.col("month_start")
    assert carry_inputs.universes.filter(stamp <= cutoff).equals(world.carry_inputs.universes.filter(stamp <= cutoff))
    assert cta_inputs.pools.filter(stamp <= cutoff).equals(world.cta_inputs.pools.filter(stamp <= cutoff))
    done = pl.col("exit_time") < cutoff + HOUR
    assert world.result.carry_result.trades.filter(done).height >= 3 and world.result.cta_result.trades.filter(done).height >= 3
    for mine, theirs in (
        (result.carry_result.trades, world.result.carry_result.trades), (result.cta_result.trades, world.result.cta_result.trades),
    ):
        key = "perp_symbol" if "perp_symbol" in mine.columns else "symbol"
        assert_identical(mine.filter(done).sort([key, "entry_time"]), theirs.filter(done).sort([key, "entry_time"]))


# ======================================================================================
# 三、配置
# ======================================================================================
def load(config: str, run_id: str = "x") -> pp.PortfolioParams | cp.CtaParams | lv.CarryParams:
    loader = pp.load_portfolio_params if "portfolio" in config else cp.load_cta_params if "/cta/" in config else lv.load_carry_params
    return loader(load_config(config), run_id=run_id)


@pytest.mark.parametrize("portfolio_config, cta_config", [(P1_CONFIG, C1_CONFIG), (P2_CONFIG, C2_CONFIG)])
def test_portfolio_legs_differ_from_single_pillar_runs_only_where_the_spec_says(portfolio_config: str, cta_config: str):
    portfolio, cta, carry = load(portfolio_config), load(cta_config), load(Y1_CONFIG)
    # CTA 腿与单支柱 C1 / C2：只差 CTA 总杠杆上限 1.5 → 1.0
    for name in ("universe", "signals", "rules", "engine", "continuous"):
        assert getattr(portfolio.cta, name) == getattr(cta, name), name
    assert replace(portfolio.cta.sizing, max_gross_leverage=1.5) == cta.sizing and portfolio.cta.sizing.max_gross_leverage == 1.0
    assert portfolio.cta_maker_cost == cta.maker_cost and portfolio.cta.maker_cost is None and cta.maker_cost is not None
    assert portfolio.cta.cost == cta.cost and portfolio.carry.cost == carry.cost
    # Carry 腿与单支柱 Y1：只差现货配额 12% / 60% → 9% / 45%
    assert replace(portfolio.carry.rules, pair_spot_weight=0.12, max_total_spot_weight=0.60) == carry.rules
    assert (portfolio.carry.rules.pair_spot_weight, portfolio.carry.rules.max_total_spot_weight) == (0.09, 0.45)
    for name in ("universe", "signals", "account"):
        assert getattr(portfolio.carry, name) == getattr(carry, name), name
    # 窗口、初始净值与样本外区间完全一致
    for name in ("panel_start", "panel_end", "oos_start", "oos_end"):
        assert getattr(portfolio.cta, name) == getattr(portfolio.carry, name) == getattr(cta, name) == getattr(carry, name), name
    assert portfolio.cta.engine.initial_equity == portfolio.carry.account.initial_equity == 1.0
    assert portfolio.n_months == 36 and portfolio.audit_concentration
    assert "统一账户" in pp.config_line(portfolio)


def test_portfolio_configs_reject_inconsistent_or_unknown_sections():
    cfg = load_config(P1_CONFIG)
    assert sorted(cfg) == ["carry", "cost", "cta", "data", "run"]
    with pytest.raises(ValueError, match="不认识"):
        pp.load_portfolio_params({**cfg, "macro": {"file": "x.parquet"}})
    with pytest.raises(ValueError, match="不认识"):
        pp.load_portfolio_params({**cfg, "cta": {**cfg["cta"], "data": {}}})
    with pytest.raises(ValueError, match="不认识"):
        pp.load_portfolio_params({**cfg, "carry": {**cfg["carry"], "cost": {}}})
    shifted = {**cfg, "cta": {**cfg["cta"], "engine": {**cfg["cta"]["engine"], "initial_equity": 2.0}}}
    with pytest.raises(ValueError, match="初始净值"):
        pp.load_portfolio_params(shifted)
    no_maker = {**cfg, "cost": {key: value for key, value in cfg["cost"].items() if key != "maker"}}
    quiet = pp.load_portfolio_params(no_maker)
    assert quiet.cta_maker_cost is None and quiet.carry.cost.maker is None
    with pytest.raises(ValueError, match="continuous"):
        pp.load_portfolio_params({**cfg, "cta": {**cfg["cta"], "continuous": {"dead_zone": 0.2}}})


def test_new_configs_have_no_macro_and_no_absolute_paths():
    for folder in ("configs/cta", "configs/carry", "configs/portfolio"):
        for path in sorted((REPO_ROOT / folder).glob("p5_*.yaml")):
            assert "macro" not in load_config(path), path
            text = path.read_text(encoding="utf-8")
            assert "E:\\" not in text and "C:\\" not in text and "http" not in text and "api_key" not in text.lower(), path
    for config in (P1_CONFIG, P2_CONFIG):
        assert "macro" not in load_config(config)["cta"] and "macro" not in load_config(config)["carry"]


def test_run_unified_account_rejects_mismatched_legs():
    carry_bars = make_bars(40, pairs=(pair("S/USDT:USDT"),))
    end = T0 + 39 * HOUR
    with pytest.raises(ValueError, match="窗口"):
        dp.run_unified_account(
            hand_cta_inputs(30, [bar(4, 100.0, 0.0)]), hand_cta(T0 + 29 * HOUR, cta.RuleParams()), hand_carry_inputs(carry_bars),
            hand_carry(end, cb.AccountParams()), COST,
        )
    with pytest.raises(ValueError, match="样本外窗口"):
        dp.run_unified_account(
            hand_cta_inputs(40, [bar(4, 100.0, 0.0)]),
            replace(hand_cta(end, cta.RuleParams()), oos_start=T0 + HOUR), hand_carry_inputs(carry_bars),
            hand_carry(end, cb.AccountParams()), COST,
        )


# ======================================================================================
# 四、编排、命令行与横向对比
# ======================================================================================
DETAILS = (
    "hourly_ledger.csv", "daily_nav.csv", "cta_trades.csv", "cta_stop_history.csv", "carry_trades.csv", "carry_fills.csv",
    "cta_monthly_pools.csv", "carry_monthly_pools.csv",
)


@pytest.mark.parametrize("config, mode", [(P1_CONFIG, "discrete"), (P2_CONFIG, "continuous")])
@pytest.mark.slow
def test_portfolio_smoke_writes_outputs_and_reports(tmp_path, config: str, mode: str):
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    summary = pp.run_phase5_portfolio(cfg, smoke=True, run_id="unit_smoke", console=lv.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "unit_smoke"
    assert summary["trades"]["cta"]["n_trades"] > 0 and summary["trades"]["carry"]["n_trades"] > 0
    assert summary["account"]["max_balance_sheet_error"] == 0.0 and summary["account"]["max_attribution_error"] < 1e-12
    assert summary["pillars"]["total_pnl"] == pytest.approx(summary["metrics"]["total_return"], abs=1e-12)
    assert -1.0 <= summary["pillars"]["correlation"]["rho"] <= 1.0
    assert summary["maker_stress"]["tag"] == "maker" and len(summary["stress"]) == 4
    assert (summary["phase5"] is not None) == (mode == "continuous")
    assert set(summary["concentration"]) == {"cta", "carry"}
    assert summary["yearly"] and {"cta_contribution", "carry_contribution"} <= set(summary["yearly"][0])
    out_dir = tmp_path / "outputs" / "unit_smoke"
    expected = [*pp.REPORT_FILES, *DETAILS, *(["cta_fills.csv"] if mode == "continuous" else [])]
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(expected)
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "两支柱收益归因与日收益相关性" in text and "Gate 3 正式判定" in text
    assert_tables_well_formed(text)
    snapshot = (out_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    assert "max_gross_leverage: 1.0" in snapshot and "pair_spot_weight: 0.09" in snapshot


@pytest.mark.slow
def test_portfolio_cli_smoke_test(capsys):
    assert portfolio_cli(["--smoke-test", "--no-save", "--config", P2_CONFIG]) == 0
    assert "冒烟模式" in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# 四、横向对比（只读汇总）：合成输入上的读取 / 排版 / 拒绝 / 命令行；真实入库汇总的复现另列历史档（第三轮独立验收 §4）
# --------------------------------------------------------------------------------------
P5_KINDS = {"cta": "cta", "carry": "carry", "portfolio": "portfolio"}


def fake_summary(folder: str, index: int) -> dict[str, Any]:
    """一场实验的最小合成汇总：阶段六测试同一个生成器的输出（数值由序号决定），补上阶段五对比另要读的键——各腿的利润集中度审计、
    两支柱相关系数里共同为负的占比。生成器在调用时才导入（阶段六的测试文件在模块级导入本文件，两边不能在模块级互相导入）。"""
    from test_phase6_tri_pillar import fake_summary as p6_fake_summary

    summary = p6_fake_summary(SimpleNamespace(code="P1", kind=P5_KINDS[folder]), index)
    audit = p6_fake_summary(SimpleNamespace(code="T1", kind="oi_rev"), index)["concentration"]
    if folder == "portfolio":
        summary["concentration"] = {"cta": audit, "carry": audit}
        summary["pillars"]["correlation"]["both_negative_share"] = 0.1
    else:
        summary["concentration"] = audit
    return summary


def write_fake_summaries(root) -> dict[str, Path]:
    """六场实验的合成汇总写到 ``<root>/reports/<branch>/<run_id>/summary.json``（对比模块的取数位置）。"""
    paths = {}
    for index, (folder, run_id) in enumerate(SUMMARIES):
        path = root / "reports" / folder / run_id / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fake_summary(folder, index)), encoding="utf-8")
        paths[run_id] = path
    return paths


def test_comparison_reads_synthetic_summaries_and_renders(tmp_path):
    """对比模块只读汇总、不重跑：六场窗口一致、取数完整、各节标题齐全、表格排版无误、报告可落盘（合成输入）。"""
    write_fake_summaries(tmp_path)
    report = compare_p5.build_comparison(tmp_path, gate_1="unknown")
    assert [run["code"] for run in report["runs"]] == ["R2", "C1", "C2", "Y1", "P1", "P2"]
    assert len({(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_days"]) for run in report["runs"]}) == 1
    assert report["btc_buy_and_hold"]["source_run"] == "p5_cta_c1_mature_r2" and report["btc_buy_and_hold"]["stress"]
    for code in ("C1", "C2", "Y1", "P1", "P2"):
        run = next(row for row in report["runs"] if row["code"] == code)
        assert run["maker_stress"] is not None and run["concentration"] is not None and run["acceptance"] is not None
    for code in ("P1", "P2"):
        run = next(row for row in report["runs"] if row["code"] == code)
        assert run["pillars"]["correlation"]["rho"] is not None and run["account"]["min_margin_ratio"] is not None
    text = compare_p5.comparison_markdown(report)
    for title in ("核心 OOS 绩效", "统一账户诊断", "成本压力测试与小资金 Maker 调仓专项档", "分年度净值倍数", "分年度两支柱贡献与相关性",
                  "单币 / 单笔利润集中度审计", "Gate 3 正式判定"):
        assert f"## {title}" in text, title
    assert_tables_well_formed(text)
    path = compare_p5.write_report(report, tmp_path / "comparison")
    assert path.name == "comparison.md"
    assert json.loads((tmp_path / "comparison" / "comparison.json").read_text(encoding="utf-8"))["title"] == report["title"]


@needs_dev_window_reports(*(f"reports/{folder}/{run_id}" for folder, run_id in SUMMARIES))
def test_comparison_reads_the_committed_summaries(tmp_path):
    """历史档 · 真实归档复现：入库的六场正式汇总让同一个对比模块取数完整、排版无误。适用范围：六场入库运行的配置快照都登记在开发窗内的检出上
    才运行——本机登记到 2026-11-30（含封存期），按 ``needs_dev_window_reports`` 的元数据核验 skip、不读取；skip 不计入 passed。"""
    report = compare_p5.build_comparison(REPO_ROOT, gate_1="unknown")
    assert [run["code"] for run in report["runs"]] == ["R2", "C1", "C2", "Y1", "P1", "P2"]
    assert len({(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_days"]) for run in report["runs"]}) == 1
    assert report["btc_buy_and_hold"]["source_run"] == "p5_cta_c1_mature_r2" and report["btc_buy_and_hold"]["stress"]
    for code in ("C1", "C2", "Y1", "P1", "P2"):
        run = next(row for row in report["runs"] if row["code"] == code)
        assert run["maker_stress"] is not None and run["concentration"] is not None and run["acceptance"] is not None
    for code in ("P1", "P2"):
        run = next(row for row in report["runs"] if row["code"] == code)
        assert run["pillars"]["correlation"]["rho"] is not None and run["account"]["min_margin_ratio"] is not None
    text = compare_p5.comparison_markdown(report)
    for title in ("核心 OOS 绩效", "统一账户诊断", "成本压力测试与小资金 Maker 调仓专项档", "分年度净值倍数", "分年度两支柱贡献与相关性",
                  "单币 / 单笔利润集中度审计", "Gate 3 正式判定"):
        assert f"## {title}" in text, title
    assert_tables_well_formed(text)
    path = compare_p5.write_report(report, tmp_path / "comparison")
    assert path.name == "comparison.md"
    assert json.loads((tmp_path / "comparison" / "comparison.json").read_text(encoding="utf-8"))["title"] == report["title"]


def test_comparison_rejects_smoke_or_missing_summaries(tmp_path):
    root = tmp_path  # 仓库根目录的替身：对比模块按 <root>/reports/<branch>/<run_id>/summary.json 取数（合成汇总）
    paths = write_fake_summaries(root)
    report = compare_p5.build_comparison(root)
    assert len(report["runs"]) == 6
    assert [row["summary_path"] for row in report["runs"]] == [f"reports/{folder}/{run_id}/summary.json" for folder, run_id in SUMMARIES]
    smoke = paths["p5_carry_y1_baseline"]
    smoke.write_text(json.dumps({**json.loads(smoke.read_text(encoding="utf-8")), "smoke": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="冒烟测试"):
        compare_p5.build_comparison(root)
    smoke.unlink()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        compare_p5.build_comparison(root)
    with pytest.raises(ValueError, match="gate_1"):  # gate_1 的取值检查在读任何汇总之前
        compare_p5.build_comparison(REPO_ROOT, gate_1="maybe")


def test_comparison_cli_writes_into_a_given_directory(tmp_path, capsys, monkeypatch):
    write_fake_summaries(tmp_path)
    monkeypatch.setattr(compare_script, "REPO_ROOT", tmp_path)  # 命令行入口只认模块里的 REPO_ROOT：指向合成汇总所在的替身根目录
    assert compare_cli(["--out-dir", "comparison", "--gate-1", "unknown"]) == 0
    assert (tmp_path / "comparison" / "comparison.md").exists() and (tmp_path / "comparison" / "comparison.json").exists()
    assert "对比报告已写入" in capsys.readouterr().out
# ======================================================================================
# 五、分支隔离（AST 静态断言）
# ======================================================================================
BRANCH_RULES: dict[str, set[str]] = {
    "cta": SHARED | {"src.cta"},
    "carry": SHARED | {"src.carry"},
    "meta_ai": SHARED | {"src.meta_ai"},
    "portfolio": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"},  # 只有组合层可以调用三条策略腿，且不得导入 meta_ai
}
SCRIPTS: dict[str, set[str]] = {
    "build_spot.py": SHARED | {"src.carry"},
    "run_phase5_carry.py": SHARED | {"src.carry"},
    "run_phase5_portfolio.py": SHARED | {"src.cta", "src.carry", "src.portfolio"},
    "compare_phase5.py": SHARED | {"src.cta", "src.carry", "src.portfolio"},
}


@pytest.mark.parametrize("branch, allowed", sorted(BRANCH_RULES.items()))
@pytest.mark.slow
def test_branches_only_depend_on_the_shared_base_and_their_own_modules(branch: str, allowed: set[str]):
    files = sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    assert files
    for path in files:
        roots = src_roots(imported_modules(path))
        assert "src.meta_ai" not in roots or branch == "meta_ai", f"{path} 导入了分支二"
        assert roots <= allowed, f"{path} 的依赖超出允许范围：{roots}"


@pytest.mark.parametrize("script, allowed", sorted(SCRIPTS.items()))
def test_phase5_entry_scripts_each_touch_only_allowed_branches(script: str, allowed: set[str]):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= allowed


@pytest.mark.slow
def test_importing_the_new_modules_never_loads_meta_ai():
    code = (
        "import sys, src.portfolio.pipeline, src.portfolio.compare_p5, src.carry.pipeline, src.cta.continuous, "
        "src.portfolio.dual_pillar; print(sorted(m for m in sys.modules if m.startswith('src.meta_ai')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"


def test_new_modules_have_no_hardcoded_absolute_paths_or_data_writes():
    new_modules = [REPO_ROOT / "src" / "cta" / "continuous.py"]
    for branch in ("carry", "portfolio"):
        new_modules += sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    for path in new_modules:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert not node.value[:3] in {"E:/", "E:\\", "C:/", "C:\\"}, f"{path}: 硬编码绝对路径 {node.value}"
                    assert "archive/" not in node.value and "route_a" not in node.value, f"{path}: {node.value}"
    for script in SCRIPTS:
        text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert "E:\\" not in text and "C:\\" not in text and "archive/" not in text, script
