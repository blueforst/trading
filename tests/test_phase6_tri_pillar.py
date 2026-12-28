"""阶段六统一账户三支柱组合层的账务、额度、防泄露、配置与隔离测试（docs/PHASE6_TRI_PILLAR_SPEC.md 第 4、5 节）。

覆盖：
1. **三条腿共用一张资产负债表**：``Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL(CTA + Carry + OI_Rev)`` 每小时误差为 0，
   ``equity = E0 + CTA + Carry + OI_Rev`` 的归因恒等式误差 < 1e-12；日收益分解、3×3 相关系数矩阵与分年度贡献自洽；
2. **独立计费**：CTA 与 OI_Rev 做多、Carry 做空同一个永续时，三条腿各自按名义额收足手续费、各自结算资金费率，不轧差；
3. **等价性**：不挂 OI 腿时账户与阶段五双支柱逐位相同（账本、CTA 逐笔 / 止损线、Carry 逐配对 / 成交），端到端汇总也相同；
4. **账户级闸门**：永续名义上限（测试里调低以便触发）对三条腿的新开仓都按“其它腿已成交 + 仍在排队”扣减，成交后正好顶在上限，
   只缩减 / 跳过新增加仓、不强平已有仓位；保证金率跌破 30% 时只把 Carry 配对减半，CTA 与 OI_Rev 仓位不动；
5. **零前视**：篡改截断时刻之后一根 K 线起的永续 / 现货 / metrics / 资金费率，统一账户账本、三腿币池与已了结的记录逐元素不变；
6. **配置**：T1 / T2 的三条腿与 C1、Y1、O1 / O2 只差规格书第 4 节的三项常数；分支隔离（AST）：cta / carry / meta_ai / oi_rev
   互不导入，portfolio 只能调用 cta、carry 与 oi_rev、不得导入 meta_ai；
7. 编排与命令行冒烟、横向对比只读已落盘的汇总。
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import needs_dev_window_reports

from scripts.compare_phase6 import main as compare_cli
from scripts.run_phase6_tri_pillar import main as tri_cli
from src.carry import backtester as cb
from src.carry import metrics as cm
from src.carry import pipeline as lv
from src.carry.spot_data import SMOKE_HOURS, make_synthetic_markets
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.oi_rev import backtester as ob
from src.oi_rev import metrics_data as md
from src.oi_rev import pipeline as ov
from src.oi_rev import signals as osig
from src.oi_rev import universe as ou
from src.portfolio import compare_p6
from src.portfolio import dual_pillar as dp
from src.portfolio import pipeline as pp
from src.portfolio import tri_pillar as tp
from src.portfolio import tri_pipeline as tq
from test_phase4_cta import bar, breakout, panel_from
from test_phase4_meta_ai import SHARED, imported_modules, src_roots
from test_phase5_carry import COST, HOUR, T0, assert_identical, assert_tables_well_formed, make_bars, tamper
from test_phase5_portfolio import five_pairs, hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, no_btc, pair, row
from test_phase6_oi import LONG_SIGNAL, signals as oi_signals, sig as oi_sig, tamper_metrics

SYM, OI_SYM = "S/USDT:USDT", "O/USDT:USDT"
FEE = 0.0008
SPOT_FEE, PERP_FEE = COST.spot_one_way, COST.fee_perp_one_way  # Carry 现货 0.1%、永续 0.08%
OI_WEIGHT = 0.12  # OI 腿单笔权重：0.6% / (2.5 × 2%)，价格 100、ATR 2
CTA_WEIGHT = 0.008 / (3.0 * 0.02)  # CTA 腿单笔权重：0.8% / (3 × 2%)
T1_CONFIG = "configs/portfolio/p6_port_t1_tri_pillar_o1.yaml"
T2_CONFIG = "configs/portfolio/p6_port_t2_tri_pillar_o2.yaml"
P1_CONFIG = "configs/portfolio/p5_port_p1_carry_c1.yaml"
C1_CONFIG = "configs/cta/p5_cta_c1_mature_r2.yaml"
Y1_CONFIG = "configs/carry/p5_carry_y1_baseline.yaml"
O1_CONFIG = "configs/oi_rev/p6_oirev_o1_baseline.yaml"
O2_CONFIG = "configs/oi_rev/p6_oirev_o2_long_only.yaml"
OI = "oi_rev"  # 汇总里 OI 腿各统计的键名
PAIR_KEYS = ["cta|carry", "cta|oi", "carry|oi"]
DETAILS = (
    "hourly_ledger.csv", "daily_nav.csv", "cta_trades.csv", "cta_stop_history.csv", "carry_trades.csv", "carry_fills.csv",
    "cta_monthly_pools.csv", "carry_monthly_pools.csv",
)
OI_DETAILS = ("oi_trades.csv", "oi_vol_scale_history.csv", "oi_monthly_pools.csv")


# --------------------------------------------------------------------------------------
# 手工构造三条腿的输入
# --------------------------------------------------------------------------------------
def hand_oi(end: dt.datetime) -> ov.OiParams:
    """只有窗口与规则有意义的 OI 反转腿参数（行情与信号另外手工给出）。"""
    root = REPO_ROOT
    return ov.OiParams(
        run_id="unit_oi", run_name="unit_oi", seed=1, output_dir=root / "outputs", reports_dir=root / "reports",
        perp_panel_dir=root / "data", metrics_panel_dir=root / "data", panel_start=T0, panel_end=end, oos_start=T0, oos_end=end,
        smoke_warmup_days=1, btc_symbol="BTC/USDT:USDT", periods_per_year=365, universe=ou.OiUniverseParams(),
        signals=osig.OiSignalParams(), rules=ob.OiRules(), sizing=ob.OiSizing(), engine=ob.OiEngineParams(btc_symbol="BTC/USDT:USDT"),
        cost=ov.OiCostParams(), audit_concentration=False,
    )


def hand_oi_inputs(
    n_hours: int, rows: list[dict], symbols: tuple[str, ...] = (SYM,), *, prices: dict[int, float] | None = None,
    funding: dict[int, float] | None = None,
) -> ov.OiInputs:
    """价格缺省恒定在 100 的 1H 行情 + 手工给定的 4H 信号柱；``prices`` / ``funding`` 是各小时的价格与资金费率（各合约共用）。"""
    end = T0 + (n_hours - 1) * HOUR
    panel = panel_from(
        {symbol: {h: ((prices or {}).get(h, 100.0),) * 4 + ((funding or {}).get(h, 0.0),) for h in range(n_hours)} for symbol in symbols},
        start=T0,
    )
    return ov.OiInputs(
        universes=pl.DataFrame(schema=ou.POOL_SCHEMA), pools={T0: list(symbols)}, signals=oi_signals(rows),
        bars=ob.build_oi_bars(panel, list(symbols), T0, end), btc_ret=no_btc(),
    )


def oi_signal(close_hour: int, symbol: str = SYM, **overrides) -> dict:
    return oi_sig(close_hour, symbol=symbol, **overrides)


def run_tri(
    n_hours: int, cta_signals: list[tuple], carry_bars: cb.PairBars, oi_rows: list[dict], oi_symbols: tuple[str, ...] = (SYM,), *,
    leverage: float = 2.2, cta_sizing: cta.SizingParams | None = None, prices: dict[int, float] | None = None,
    funding: dict[int, float] | None = None, cta_funding: dict[int, float] | None = None,
) -> tp.TriPillarResult:
    """CTA 腿在 SYM 上按 ``cta_signals`` 交易、Carry 腿按 ``carry_bars``、OI 腿在 ``oi_symbols`` 上按 ``oi_rows`` 的三支柱回放。"""
    end = T0 + (n_hours - 1) * HOUR
    return tp.run_tri_pillar(
        hand_cta_inputs(n_hours, cta_signals, funding=cta_funding), hand_cta(end, cta.RuleParams(), cta_sizing),
        hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams(max_futures_leverage=leverage)), COST,
        hand_oi_inputs(n_hours, oi_rows, oi_symbols, prices=prices, funding=funding), hand_oi(end), cta_cost=FEE, oi_cost=FEE,
    )


# ======================================================================================
# 一、账务：三条腿共用一张资产负债表，各自全额计费
# ======================================================================================
def test_three_legs_on_one_coin_each_pay_full_fees_and_keep_the_identities():
    n = 160
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), funding={16: 0.0001})
    # CTA 第 4 小时做多 S、第 100 小时趋势衰减离场；OI 腿第 4 小时做多 S、第 60 小时回归 EMA20 止盈（开盘价 101）；
    # Carry 第 8 小时做空 S 与 T——同一个永续上两条腿做多、一条腿做空
    result = run_tri(
        n, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars,
        [oi_signal(4, **LONG_SIGNAL), oi_signal(60, close=102.0, ema_20=101.0)], prices={h: 101.0 for h in range(60, n)},
        funding={16: 0.0001}, cta_funding={16: 0.0001},
    )
    ledger = result.ledger
    assert ledger.columns == list(tp.TRI_LEDGER_SCHEMA) == [*dp.UNIFIED_LEDGER_SCHEMA, *tp.OI_LEDGER_COLUMNS]
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    np.testing.assert_array_equal(  # 永续浮盈与名义是三条腿的合计
        ledger["perp_upnl"].to_numpy(), (ledger["carry_unrealized"] + (ledger["cta_unrealized"] + ledger["oi_unrealized"])).to_numpy()
    )
    np.testing.assert_array_equal(
        ledger["perp_gross_notional"].to_numpy(),
        (ledger["carry_perp_notional"] + (ledger["cta_gross_notional"] + ledger["oi_gross_notional"])).to_numpy(),
    )
    check = tp.account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    # 第 4 小时：CTA 与 OI_Rev 同时做多 S，各按自己的名义额付开仓费
    cta_trade, oi_trade = result.cta_result.trades.row(0, named=True), result.oi_result.trades.row(0, named=True)
    assert (cta_trade["side"], cta_trade["entry_time"], cta_trade["exit_time"], cta_trade["exit_reason"]) == (
        "long", T0 + 4 * HOUR, T0 + 100 * HOUR, cta.EXIT_DECAY,
    )
    assert cta_trade["weight"] == pytest.approx(CTA_WEIGHT, rel=1e-15) and cta_trade["fee_open"] == pytest.approx(CTA_WEIGHT * FEE, rel=1e-15)
    assert (oi_trade["side"], oi_trade["mechanism"], oi_trade["entry_time"], oi_trade["exit_time"]) == ("long", "A", T0 + 4 * HOUR, T0 + 60 * HOUR)
    assert oi_trade["weight"] == pytest.approx(OI_WEIGHT, rel=1e-15) and oi_trade["fee_open"] == pytest.approx(OI_WEIGHT * FEE, rel=1e-15)
    at_open = row(ledger, 4)
    assert (at_open["n_long"], at_open["n_oi_long"], at_open["n_oi_short"], at_open["n_pairs"]) == (1, 1, 0, 0)
    assert at_open["perp_gross_notional"] == pytest.approx(CTA_WEIGHT + OI_WEIGHT, rel=1e-15)
    assert at_open["equity"] == pytest.approx(1.0 - (CTA_WEIGHT + OI_WEIGHT) * FEE, rel=1e-15)
    # 第 8 小时：Carry 做空 S（与 CTA、OI_Rev 的多头方向相反）和 T：现货本金与四条腿的费用实扣，同一币种上不轧差省费
    notional = 0.09 * at_open["equity"]  # 决策时点权益 = 1 − CTA 与 OI 的开仓费
    at_carry = row(ledger, 8)
    assert at_carry["n_pairs"] == 2 and at_carry["spot_mv"] == pytest.approx(2 * notional, rel=1e-15)
    assert at_carry["usdt_cash"] == pytest.approx(at_open["equity"] - 2 * notional * (1.0 + SPOT_FEE + PERP_FEE), rel=1e-15)
    fills = result.carry_result.fills.filter(pl.col("perp_symbol") == SYM).sort("leg")
    assert fills["leg"].to_list() == ["perp", "spot"]
    assert fills["fee"].to_list() == [
        pytest.approx(notional * PERP_FEE, rel=1e-15), pytest.approx(notional * SPOT_FEE, rel=1e-15),
    ]
    # 第 16 小时资金费结算：多头付、空头收，三条腿各算各的
    at_settle = row(ledger, 16)
    assert at_settle["cta_funding_pnl"] == pytest.approx(-CTA_WEIGHT * 0.0001, rel=1e-15)
    assert at_settle["oi_funding_pnl"] == pytest.approx(-OI_WEIGHT * 0.0001, rel=1e-15)
    assert at_settle["carry_funding_pnl"] == pytest.approx(2 * notional * 0.0001, rel=1e-15)
    assert row(ledger, 15)["oi_funding_pnl"] == 0.0 and ledger["oi_funding_pnl"].sum() == at_settle["oi_funding_pnl"]
    # OI 腿第 60 小时开盘 101 止盈：价格损益与平仓费都按自己的名义额
    qty = OI_WEIGHT / 100.0
    assert (oi_trade["exit_price"], oi_trade["exit_reason"], oi_trade["holding_hours"]) == (101.0, ob.EXIT_TP, 56.0)
    assert oi_trade["price_pnl"] == pytest.approx(qty * 1.0, rel=1e-15) and oi_trade["fee_exit"] == pytest.approx(qty * 101.0 * FEE, rel=1e-15)
    # 全账户手续费 = 三条腿各自费用之和
    expected_fees = 2 * CTA_WEIGHT * FEE + (OI_WEIGHT + qty * 101.0) * FEE + 2 * notional * (SPOT_FEE + PERP_FEE)
    assert sum(ledger.select("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees").sum().row(0)) == pytest.approx(expected_fees, rel=1e-12)
    # 归因恒等式：equity = E0 + CTA 累计损益 + Carry 累计损益 + OI_Rev 累计损益
    attribution = tp.pillar_attribution(ledger, initial_equity=1.0)
    cta_pnl = -2 * CTA_WEIGHT * FEE - CTA_WEIGHT * 0.0001
    carry_pnl = -2 * notional * (SPOT_FEE + PERP_FEE) + 2 * notional * 0.0001
    oi_pnl = qty * 1.0 - (OI_WEIGHT + qty * 101.0) * FEE - OI_WEIGHT * 0.0001
    for key, value in (("cta_pnl", cta_pnl), ("carry_pnl", carry_pnl), ("oi_pnl", oi_pnl)):
        assert attribution[key] == pytest.approx(value, rel=1e-12), key
    assert attribution["total_pnl"] == pytest.approx(cta_pnl + carry_pnl + oi_pnl, rel=1e-12)
    assert attribution["total_pnl"] == pytest.approx(result.equity[-1] - 1.0, rel=1e-12)
    assert attribution["fees_total"] == pytest.approx(expected_fees, rel=1e-12)
    assert attribution["funding_net_total"] == pytest.approx(-(CTA_WEIGHT + OI_WEIGHT) * 0.0001 + 2 * notional * 0.0001, rel=1e-12)
    assert attribution["oi_sum_fees"] == pytest.approx((OI_WEIGHT + qty * 101.0) * FEE, rel=1e-12) and attribution["oi_unrealized_end"] == 0.0
    assert (
        attribution["cta_share_of_pnl"] + attribution["carry_share_of_pnl"] + attribution["oi_share_of_pnl"] == pytest.approx(1.0, abs=1e-12)
    )
    # 日收益分解：三条腿的日收益之和 = 账户的日收益；相关系数矩阵与 numpy 的逐对皮尔逊系数一致
    daily = tp.daily_pillar_returns(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert daily.height == 7 and daily["date"].to_list()[0] == T0.date()
    account_ret = (daily["equity"] / daily["equity"].shift(1).fill_null(1.0) - 1.0).to_numpy()
    np.testing.assert_allclose((daily["cta_ret"] + daily["carry_ret"] + daily["oi_ret"]).to_numpy(), account_ret, rtol=0, atol=1e-12)
    corr = tp.correlation_matrix(daily)
    assert corr["labels"] == ["CTA", "Carry", "OI_Rev"] and corr["n_days"] == 7 and list(corr["pairs"]) == PAIR_KEYS
    matrix = np.array(corr["matrix"], dtype=float)
    np.testing.assert_allclose(matrix, np.corrcoef(daily.select("cta_ret", "carry_ret", "oi_ret").to_numpy().T), rtol=1e-9, atol=1e-12)
    assert np.array_equal(matrix, matrix.T) and (np.diag(matrix) == 1.0).all()
    assert corr["pairs"] == {"cta|carry": matrix[0, 1], "cta|oi": matrix[0, 2], "carry|oi": matrix[1, 2]}
    full = tp.pillar_correlation(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert full["by_year"] == [{"year": 2024, "n_days": 7, "matrix": corr["matrix"], "pairs": corr["pairs"]}]
    assert 0.0 <= full["all_negative_share"] <= 1.0
    years = tp.yearly_pillars(result.timestamps, ledger, initial_equity=1.0)
    assert len(years) == 1 and (years[0]["year"], years[0]["start_date"], years[0]["end_date"]) == (2024, "2024-01-01", "2024-01-07")
    assert years[0]["nav"] == pytest.approx(result.equity[-1], rel=1e-15)
    for key, value in (("cta_contribution", cta_pnl), ("carry_contribution", carry_pnl), ("oi_contribution", oi_pnl)):
        assert years[0][key] == pytest.approx(value, rel=1e-12), key


def test_a_pillar_without_any_pnl_leaves_its_row_of_the_correlation_matrix_blank():
    end = T0 + 47 * HOUR
    result = tp.run_tri_pillar(  # OI 腿挂上了但窗口里没有任何信号：全程零损益
        hand_cta_inputs(48, [breakout(4, 100.0, score=0.5)]), hand_cta(end, cta.RuleParams()),
        hand_carry_inputs(make_bars(48, pairs=(pair(SYM),))), hand_carry(end, cb.AccountParams()), COST,
        hand_oi_inputs(48, []), hand_oi(end), cta_cost=FEE, oi_cost=FEE,
    )
    assert result.oi_result.trades.height == 0 and result.oi_result.counts["n_decisions"] == 12
    corr = tp.pillar_correlation(result.timestamps, result.equity, result.ledger, initial_equity=1.0)
    assert corr["matrix"] == [[1.0, pytest.approx(1.0), None], [pytest.approx(1.0), 1.0, None], [None, None, None]]
    assert corr["pairs"]["cta|oi"] is None and corr["pairs"]["carry|oi"] is None
    assert corr["pairs"]["cta|carry"] == pytest.approx(1.0)  # CTA 与 Carry 都只在第一天付开仓费：日收益完全同向
    assert corr["all_negative_share"] == 0.0 and corr["n_days"] == 2
    assert tp.pillar_attribution(result.ledger, initial_equity=1.0)["oi_pnl"] == 0.0
    assert tp.account_check(result.ledger, initial_equity=1.0)["max_attribution_error"] < 1e-12


# ======================================================================================
# 二、账户级闸门
# ======================================================================================
def test_margin_guard_halves_only_carry_and_leaves_the_oi_position_alone():
    hours = np.arange(80)
    # 5 个配对 × 9% 现货；第 20 小时永续相对现货跳涨 100%：Carry 空头浮亏 45%，期货保证金权益被压到警戒线以下
    result = run_tri(
        80, [bar(4, 100.0, 0.0)], make_bars(80, pairs=five_pairs(), basis=np.where(hours >= 20, 1.0, 0.0), signal_basis=0.0),
        [oi_signal(4, OI_SYM, **LONG_SIGNAL)], (OI_SYM,),
    )
    ledger = result.ledger
    pair_notional = 0.09 * (1.0 - OI_WEIGHT * FEE)  # Carry 决策时点的权益 = 1 − OI 腿的开仓费
    assert row(ledger, 19)["spot_mv"] == pytest.approx(5 * pair_notional, rel=1e-15)
    assert ledger.filter(pl.col("margin_guard"))["timestamp"].to_list() == [T0 + 20 * HOUR]
    assert row(ledger, 20)["futures_equity"] == pytest.approx(
        1.0 - OI_WEIGHT * FEE - 5 * pair_notional * (1.0 + SPOT_FEE + PERP_FEE) - 5 * pair_notional, rel=1e-12
    )  # 现金 − 空头浮亏
    ratio = ledger["margin_ratio"].to_numpy()
    assert ratio[20] < 0.30 < ratio[21] and ratio[21:].min() > 0.30
    assert row(ledger, 21)["carry_n_halvings"] == 5 and result.carry_result.counts["n_halvings"] == 5
    spot_half, perp_half = row(ledger, 20)["spot_mv"] / 2, row(ledger, 20)["carry_perp_notional"] / 2
    fees = spot_half * SPOT_FEE + perp_half * PERP_FEE  # 卖出一半现货 + 买回一半空头
    futures_after = row(ledger, 20)["futures_equity"] + spot_half - fees  # 卖币回款补进保证金；买回空头只是把浮亏变成实亏
    assert row(ledger, 21)["usdt_cash"] == pytest.approx(row(ledger, 20)["usdt_cash"] - fees, rel=1e-12)
    assert row(ledger, 21)["futures_equity"] == pytest.approx(futures_after, rel=1e-12)
    assert row(ledger, 21)["equity"] == pytest.approx(row(ledger, 20)["equity"] - fees, rel=1e-12)  # 总权益只少手续费
    assert row(ledger, 21)["carry_realized_pnl"] == pytest.approx(-spot_half, rel=1e-12)  # 翻倍后买回的空头：亏掉全部买回名义
    # 保证金警戒只动 Carry：OI 腿的仓位、已实现损益与费用在第 21 小时原封不动
    after = row(ledger, 21)
    assert (after["n_oi_long"], after["oi_gross_notional"], after["oi_realized_pnl"], after["oi_fees"], after["oi_traded_notional"]) == (
        1, OI_WEIGHT, 0.0, 0.0, 0.0,
    )
    assert after["margin_ratio"] == pytest.approx(futures_after / (after["carry_perp_notional"] + after["oi_gross_notional"]), rel=1e-12)
    oi_trade = result.oi_result.trades.row(0, named=True)
    assert (oi_trade["exit_time"], oi_trade["exit_reason"], oi_trade["is_open"]) == (T0 + 76 * HOUR, ob.EXIT_TIME, False)  # 只在 72 小时时间止损离场
    assert result.oi_result.counts["n_exit_stop"] == result.oi_result.counts["n_exit_stale"] == 0
    assert (ledger["futures_equity"] > 0.0).all()
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    assert tp.account_check(ledger, initial_equity=1.0)["max_attribution_error"] < 1e-12


def test_account_cap_cuts_the_last_leg_to_the_remaining_room_and_skips_the_rest():
    # (a) CTA（第 4 小时）与 Carry（第 8 小时）先成交，OI 腿第 12 小时两个合约同时给出信号；账户上限调低到 1.1× 以便触发
    carry_bars = make_bars(48, pairs=five_pairs())
    result = run_tri(
        48, [breakout(4, 100.0, score=0.5)], carry_bars, [oi_signal(12, SYM, **LONG_SIGNAL), oi_signal(12, OI_SYM, **LONG_SIGNAL)],
        (SYM, OI_SYM), leverage=1.1,
    )
    ledger = result.ledger
    before, at_fill = row(ledger, 11), row(ledger, 12)
    # 可开额度 = 1.1 × 期货保证金权益 − Carry 空头名义 − CTA 已成交名义，再预留本腿开仓费对权益的影响
    cap = (1.1 * before["futures_equity"] - before["carry_perp_notional"] - before["cta_gross_notional"]) / ((1.0 + 1.1 * FEE) * before["equity"])
    assert 0.0 < cap < OI_WEIGHT  # 额度不够开一笔完整的：截到剩余额度
    assert result.oi_result.trades["symbol"].to_list() == [SYM]  # 两个合约的 |dist| 并列：币池名次在前的先拿额度
    trade = result.oi_result.trades.row(0, named=True)
    assert trade["weight"] == pytest.approx(cap, rel=1e-12) and trade["notional"] == pytest.approx(cap * before["equity"], rel=1e-12)
    assert result.oi_result.counts["n_signal_long"] == 2 and result.oi_result.counts["n_blocked_leverage"] == 1  # 第二个合约没有额度：跳过
    assert at_fill["perp_gross_notional"] == pytest.approx(1.1 * at_fill["futures_equity"], rel=1e-9)  # 成交后正好顶在上限
    assert at_fill["carry_perp_notional"] == before["carry_perp_notional"] and at_fill["cta_gross_notional"] == before["cta_gross_notional"]
    assert (at_fill["n_pairs"], at_fill["n_long"], at_fill["n_oi_long"]) == (5, 1, 1)  # 已有的 Carry 与 CTA 仓位不受影响
    assert (ledger["perp_gross_notional"].to_numpy() <= 1.1 * ledger["futures_equity"].to_numpy() + 1e-12).all()
    # (b) OI 腿（第 4 小时）与 Carry 先成交，CTA 第 12 小时才想开仓；账户上限 1.25×：剩余额度高于最小分配权重、低于 CTA 想要的权重
    result = run_tri(
        48, [breakout(12, 100.0, score=0.5)], carry_bars, [oi_signal(4, OI_SYM, **LONG_SIGNAL)], (OI_SYM,), leverage=1.25,
        cta_sizing=cta.SizingParams(min_alloc_weight=0.01),
    )
    ledger = result.ledger
    before, at_fill = row(ledger, 11), row(ledger, 12)
    cap = (1.25 * before["futures_equity"] - before["carry_perp_notional"] - before["oi_gross_notional"]) / ((1.0 + 1.25 * FEE) * before["equity"])
    assert 0.01 < cap < CTA_WEIGHT
    trade = result.cta_result.trades.row(0, named=True)
    assert trade["weight"] == pytest.approx(cap, rel=1e-12) and at_fill["cta_gross_notional"] == pytest.approx(cap * before["equity"], rel=1e-12)
    assert at_fill["perp_gross_notional"] == pytest.approx(1.25 * at_fill["futures_equity"], rel=1e-9)
    assert (at_fill["n_pairs"], at_fill["n_oi_long"], at_fill["oi_gross_notional"]) == (5, 1, OI_WEIGHT)
    assert (ledger["perp_gross_notional"].to_numpy() <= 1.25 * ledger["futures_equity"].to_numpy() + 1e-12).all()
    assert tp.account_check(ledger, initial_equity=1.0)["max_attribution_error"] < 1e-12
    # 缺省的 2.2× 账户上限下三条腿都拿满自己想要的权重
    free = run_tri(48, [breakout(4, 100.0, score=0.5)], carry_bars, [oi_signal(12, **LONG_SIGNAL)])
    assert free.oi_result.trades.row(0, named=True)["weight"] == pytest.approx(OI_WEIGHT, rel=1e-15)
    assert free.cta_result.trades.row(0, named=True)["weight"] == pytest.approx(CTA_WEIGHT, rel=1e-15)
    assert free.oi_result.counts["n_blocked_leverage"] == 0 and row(free.ledger, 12)["perp_gross_notional"] < 2.2 * row(free.ledger, 12)["futures_equity"]


def test_run_tri_pillar_rejects_mismatched_legs():
    carry_bars, end = make_bars(40, pairs=(pair(SYM),)), T0 + 39 * HOUR
    legs = (hand_cta_inputs(40, [bar(4, 100.0, 0.0)]), hand_cta(end, cta.RuleParams()), hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams()), COST)
    with pytest.raises(ValueError, match="窗口"):
        tp.run_tri_pillar(*legs, hand_oi_inputs(30, [oi_signal(4, **LONG_SIGNAL)]), hand_oi(T0 + 29 * HOUR), cta_cost=FEE)
    with pytest.raises(ValueError, match="样本外窗口"):
        tp.run_tri_pillar(*legs, hand_oi_inputs(40, []), replace(hand_oi(end), oos_start=T0 + HOUR), cta_cost=FEE)
    with pytest.raises(ValueError, match="初始净值"):
        tp.run_tri_pillar(*legs, hand_oi_inputs(40, []), replace(hand_oi(end), engine=ob.OiEngineParams(initial_equity=2.0)), cta_cost=FEE)
    with pytest.raises(ValueError, match="同时给出"):
        tp.run_tri_pillar(*legs, None, hand_oi(end), cta_cost=FEE)
    with pytest.raises(ValueError, match="样本外窗口"):  # CTA 与 Carry 的样本外窗口本身也必须一致
        tp.run_tri_pillar(legs[0], replace(legs[1], oos_start=T0 + HOUR), *legs[2:], cta_cost=FEE)


# ======================================================================================
# 三、合成行情上的三支柱统一账户与零前视
# ======================================================================================
@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成行情上的完整链路（T1 配置）：三条腿各自的币池 / 信号 / 行情 + 三支柱统一账户回放。"""
    params = tq.load_tri_params(load_config(T1_CONFIG), run_id="unit_t1")
    perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
    perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    spot = spot.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    metrics = md.make_synthetic_metrics(perp, seed=params.seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    warm = dt.timedelta(days=params.carry.smoke_warmup_days)
    params = replace(
        params,
        cta=replace(params.cta, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        carry=replace(params.carry, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        oi=replace(params.oi, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
    )
    cta_inputs, carry_inputs = cp.prepare_cta_inputs(perp, params.cta), lv.prepare_carry_inputs(perp, spot, params.carry)
    oi_inputs = ov.prepare_oi_inputs(perp, metrics, params.oi)
    cost = params.carry.cost.at(FEE)
    result = tp.run_tri_pillar(cta_inputs, params.cta, carry_inputs, params.carry, cost, oi_inputs, params.oi, cta_cost=FEE, oi_cost=FEE)
    return SimpleNamespace(
        perp=perp, spot=spot, metrics=metrics, params=params, cta_inputs=cta_inputs, carry_inputs=carry_inputs, oi_inputs=oi_inputs,
        cost=cost, result=result, oos_start=params.carry.oos_start,
    )


@pytest.mark.slow
def test_synthetic_world_trades_all_three_legs_and_keeps_every_identity(world):
    ledger, oi_res = world.result.ledger, world.result.oi_result
    assert ledger.height == SMOKE_HOURS - 24 * world.params.carry.smoke_warmup_days == world.oi_inputs.bars.n_hours == world.cta_inputs.bars.n_hours
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    check = tp.account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    assert (ledger["futures_equity"] > 0.0).all() and (ledger["usdt_cash"] > 0.0).all()
    for column in ("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees"):
        assert ledger[column].sum() > 0.0, column  # 三条腿都在真实扣费
    assert world.result.cta_result.trades.height > 0 and world.result.carry_result.trades.height > 0 and oi_res.trades.height > 0
    # OI 腿自己的账：账本里的费用、资金费与成交额流量等于逐笔记录的合计；期末权益 = 初始净值 + 三条腿逐笔净损益
    trades, closed = oi_res.trades, ov.closed_trades(oi_res.trades)
    assert ledger["oi_fees"].sum() == pytest.approx((trades["fee_open"] + trades["fee_exit"]).sum(), rel=1e-12)
    assert ledger["oi_funding_pnl"].sum() == pytest.approx(trades["funding_pnl"].sum(), rel=1e-12)
    assert ledger["oi_traded_notional"].sum() == pytest.approx(
        trades["notional"].sum() + (closed["qty"] * closed["exit_price"]).sum(), rel=1e-12
    )  # 全部开仓名义 + 已平仓记录的平仓名义
    attribution = tp.pillar_attribution(ledger, initial_equity=1.0)
    assert attribution["oi_pnl"] == pytest.approx(
        trades["price_pnl"].sum() - (trades["fee_open"] + trades["fee_exit"]).sum() + trades["funding_pnl"].sum(), rel=1e-12
    )
    # 名义杠杆上限：OI 腿 0.60 × s_vol ≤ 0.60 × 1.5，CTA 腿 0.90 × s_vol ≤ 0.90；账户全部永续名义不超过 2.2 × 总权益
    assert oi_res.max_alloc_gross_leverage <= 0.60 * world.params.oi.sizing.vol_scale_max + 1e-12
    assert (ledger["oi_gross_leverage"].drop_nans() <= 0.60 * world.params.oi.sizing.vol_scale_max + 1e-12).all()
    assert (ledger["cta_gross_leverage"].drop_nans() <= 0.90 * world.params.cta.sizing.vol_scale_max + 1e-12).all()
    assert (ledger["perp_gross_notional"].to_numpy() <= 2.2 * ledger["equity"].to_numpy() + 1e-12).all()
    for trade in trades.to_dicts():  # 决策在柱收盘时刻，成交不早于决策、不晚于下一个决策点
        assert trade["signal_time"] <= trade["entry_time"] < trade["signal_time"] + 4 * HOUR and trade["entry_time"] <= trade["exit_time"]
    corr = tp.pillar_correlation(world.result.timestamps, world.result.equity, ledger, initial_equity=1.0)
    assert corr["labels"] == ["CTA", "Carry", "OI_Rev"] and list(corr["pairs"]) == PAIR_KEYS and corr["n_days"] == tp.daily_pillar_returns(
        world.result.timestamps, world.result.equity, ledger, initial_equity=1.0
    ).height > 100
    matrix = np.array(corr["matrix"], dtype=float)
    assert matrix.shape == (3, 3) and np.array_equal(matrix, matrix.T) and (np.abs(matrix[np.triu_indices(3, 1)]) <= 1.0).all()
    years = tp.yearly_pillars(world.result.timestamps, ledger, initial_equity=1.0)
    assert [entry["year"] for entry in years] == [entry["year"] for entry in corr["by_year"]]
    nav = 1.0
    for entry in years:  # 各支柱当年贡献之和 = 当年净值倍数 − 1；逐年净值连乘 = 期末权益
        assert entry["cta_contribution"] + entry["carry_contribution"] + entry["oi_contribution"] == pytest.approx(entry["nav"] - 1.0, abs=1e-12)
        nav *= entry["nav"]
    assert nav == pytest.approx(world.result.equity[-1], rel=1e-12)


@pytest.mark.parametrize("cta_cost, cta_fee_taker", [(FEE, None), (0.0003, FEE)])
@pytest.mark.slow
def test_disabling_the_oi_leg_reproduces_the_phase5_dual_pillar_bit_for_bit(world, cta_cost, cta_fee_taker):
    """基准档与 Maker 专项档各一遍：不挂 OI 腿时每个钩子、每条公式都与阶段五 UnifiedAccount 相同。"""
    params = replace(world.params, oi=None)
    carry_cost = world.cost if cta_fee_taker is None else params.carry.cost.maker_cost
    mine = tp.run_tri_pillar(
        world.cta_inputs, params.cta, world.carry_inputs, params.carry, carry_cost, None, None, cta_cost=cta_cost, cta_fee_taker=cta_fee_taker
    )
    theirs = dp.run_unified_account(
        world.cta_inputs, params.cta, world.carry_inputs, params.carry, carry_cost, cta_cost=cta_cost, cta_fee_taker=cta_fee_taker
    )
    assert mine.oi_result is None and mine.oi_cost is None and mine.oi_fee_taker is None
    assert mine.ledger.columns == list(tp.TRI_LEDGER_SCHEMA)
    assert_identical(mine.ledger.select(list(dp.UNIFIED_LEDGER_SCHEMA)), theirs.ledger)  # 阶段五账本的 28 列逐位相同
    for name in ("trades", "stops", "ledger"):
        assert_identical(getattr(mine.cta_result, name), getattr(theirs.cta_result, name))
    assert mine.carry_result.trades.equals(theirs.carry_result.trades) and mine.carry_result.fills.equals(theirs.carry_result.fills)
    assert mine.carry_result.counts == theirs.carry_result.counts and theirs.cta_result.trades.height > 0
    for name in ("oi_gross_notional", "oi_unrealized", "oi_realized_pnl", "oi_fees", "oi_funding_pnl", "oi_traded_notional"):
        assert (mine.ledger[name] == 0.0).all(), name
    assert (mine.ledger["n_oi_long"] == 0).all() and (mine.ledger["n_oi_short"] == 0).all() and mine.ledger["oi_gross_leverage"].is_nan().all()
    assert tp.account_check(mine.ledger, initial_equity=1.0) == dp.account_check(theirs.ledger, initial_equity=1.0)


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (60, 1), (90, 2)])
@pytest.mark.slow
def test_zero_lookahead_at_three_cutoffs(world, cutoff_day: int, seed: int):
    cutoff = world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H / 8H 决策点或月初上
    perp, _ = tamper(world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    spot, _ = tamper(world.spot, cutoff + HOUR, seed + 100, funding=False)  # 以及现货行情
    metrics = tamper_metrics(world.metrics, cutoff + HOUR, seed + 200)  # 以及 metrics
    params = world.params
    cta_inputs, carry_inputs = cp.prepare_cta_inputs(perp, params.cta), lv.prepare_carry_inputs(perp, spot, params.carry)
    oi_inputs = ov.prepare_oi_inputs(perp, metrics, params.oi)
    result = tp.run_tri_pillar(cta_inputs, params.cta, carry_inputs, params.carry, world.cost, oi_inputs, params.oi, cta_cost=FEE, oi_cost=FEE)
    first = int((cutoff + HOUR - world.oos_start) / HOUR)
    # 1) 统一账户账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), world.result.ledger.filter(kept))
    # 2) 三条腿的月初截面：cutoff 所在月及之前不变
    stamp = pl.col("month_start") <= cutoff
    assert carry_inputs.universes.filter(stamp).equals(world.carry_inputs.universes.filter(stamp))
    assert cta_inputs.pools.filter(stamp).equals(world.cta_inputs.pools.filter(stamp))
    assert oi_inputs.universes.filter(stamp).equals(world.oi_inputs.universes.filter(stamp))
    # 3) OI 腿的 4H 信号：在第一根被篡改的 K 线之前闭合的柱逐元素相同
    shut = pl.col("close_time") <= cutoff
    assert oi_inputs.signals.filter(shut).equals(world.oi_inputs.signals.filter(shut))
    # 4) 三条腿已了结的整条记录不变
    done = pl.col("exit_time") < cutoff + HOUR
    for mine, theirs in (
        (result.carry_result.trades, world.result.carry_result.trades), (result.cta_result.trades, world.result.cta_result.trades),
        (result.oi_result.trades, world.result.oi_result.trades),
    ):
        key = "perp_symbol" if "perp_symbol" in mine.columns else "symbol"
        assert theirs.filter(done).height >= 1
        assert_identical(mine.filter(done).sort([key, "entry_time"]), theirs.filter(done).sort([key, "entry_time"]))


# ======================================================================================
# 四、配置
# ======================================================================================
def load(config: str, run_id: str = "x"):
    loader = {"portfolio/": tq.load_tri_params, "cta/": cp.load_cta_params, "carry/": lv.load_carry_params, "oi_rev/": ov.load_oi_params}
    folder = next(key for key in loader if f"/{key}" in config)
    return loader[folder](load_config(config), run_id=run_id)


@pytest.mark.parametrize("tri_config, oi_config", [(T1_CONFIG, O1_CONFIG), (T2_CONFIG, O2_CONFIG)])
def test_tri_pillar_legs_differ_from_single_pillar_runs_only_where_the_spec_says(tri_config: str, oi_config: str):
    tri, cta_run, carry, oi = load(tri_config), load(C1_CONFIG), load(Y1_CONFIG), load(oi_config)
    # CTA 腿与单支柱 C1：只差 CTA 总杠杆上限 1.5 → 0.90
    for name in ("universe", "signals", "rules", "engine", "continuous"):
        assert getattr(tri.cta, name) == getattr(cta_run, name), name
    assert replace(tri.cta.sizing, max_gross_leverage=1.5) == cta_run.sizing and tri.cta.sizing.max_gross_leverage == 0.90
    assert tri.cta_maker_cost == cta_run.maker_cost and tri.cta.maker_cost is None and tri.cta.cost == cta_run.cost
    # Carry 腿与单支柱 Y1：只差现货配额 12% / 60% → 9% / 45%
    assert replace(tri.carry.rules, pair_spot_weight=0.12, max_total_spot_weight=0.60) == carry.rules
    for name in ("universe", "signals", "account", "cost"):
        assert getattr(tri.carry, name) == getattr(carry, name), name
    # OI 腿与单支柱 O1 / O2：只差 OI 总杠杆上限 0.90 → 0.60
    assert replace(tri.oi.sizing, max_gross_leverage=0.90) == oi.sizing and tri.oi.sizing.max_gross_leverage == 0.60
    for name in ("universe", "signals", "rules", "engine", "cost"):
        assert getattr(tri.oi, name) == getattr(oi, name), name
    assert tri.oi.rules.allow_short == (oi_config == O1_CONFIG)
    # 窗口、初始净值与样本外区间在全部实验里完全一致
    for leg in (tri.cta, tri.carry, tri.oi, cta_run, carry, oi):
        for name in ("panel_start", "panel_end", "oos_start", "oos_end"):
            assert getattr(leg, name) == getattr(carry, name), name
    assert tri.cta.engine.initial_equity == tri.carry.account.initial_equity == tri.oi.engine.initial_equity == 1.0
    assert (tri.carry.account.max_futures_leverage, tri.carry.account.margin_ratio_floor) == (2.2, 0.30)
    assert (tri.carry.rules.max_positions, tri.oi.rules.max_positions) == (5, 6)
    assert tri.n_months == 36 and tri.audit_concentration and tri.oi.audit_concentration is False
    assert "统一账户" in tq.config_line(tri) and ("只做多" in tq.config_line(tri)) == (oi_config == O2_CONFIG)


def test_a_config_without_the_oi_section_is_the_phase5_dual_pillar():
    cfg = load_config(T1_CONFIG)
    dual = tq.load_tri_params({**cfg, "oi_rev": None}, run_id="x")
    assert dual.oi is None and "OI 反转腿未挂载" in tq.config_line(dual)
    assert dual.cta == load(T1_CONFIG).cta and dual.carry == load(T1_CONFIG).carry
    tri_from_p1, p1 = tq.load_tri_params(load_config(P1_CONFIG), run_id="x"), pp.load_portfolio_params(load_config(P1_CONFIG), run_id="x")
    assert tri_from_p1.oi is None and tri_from_p1.cta_maker_cost == p1.cta_maker_cost
    assert tri_from_p1.cta == p1.cta and tri_from_p1.carry == p1.carry  # P1 的配置原样读入：两条腿的解析结果与阶段五完全相同
    assert (tri_from_p1.output_dir, tri_from_p1.reports_dir, tri_from_p1.seed, tri_from_p1.audit_concentration) == (
        p1.output_dir, p1.reports_dir, p1.seed, p1.audit_concentration,
    )


def test_tri_configs_reject_inconsistent_or_unknown_sections():
    cfg = load_config(T1_CONFIG)
    assert sorted(cfg) == ["carry", "cost", "cta", "data", "oi_rev", "run"]
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "macro": {"file": "x.parquet"}})
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "oi_rev": {**cfg["oi_rev"], "stop_k_atr_2": 3.0}})
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "oi_rev": {**cfg["oi_rev"], "data": {}}})  # OI 腿没有自己的 run / data / cost 段
    with pytest.raises(ValueError, match="不认识"):
        tq.load_tri_params({**cfg, "data": {**cfg["data"], "resample": "4H"}})  # 数据口径不能在分支配置里改写
    shifted = {**cfg, "oi_rev": {**cfg["oi_rev"], "engine": {**cfg["oi_rev"]["engine"], "initial_equity": 2.0}}}
    with pytest.raises(ValueError, match="初始净值"):
        tq.load_tri_params(shifted)
    no_maker = {**cfg, "cost": {key: value for key, value in cfg["cost"].items() if key != "maker"}}
    quiet = tq.load_tri_params(no_maker)
    assert quiet.cta_maker_cost is None and quiet.carry.cost.maker is None and quiet.oi.cost.maker is None
    with pytest.raises(RuntimeError, match="metrics"):
        tq.prepare_oi_leg(pl.DataFrame({"symbol": [], "timestamp": []}), None, load(T1_CONFIG))  # 配了 OI 腿却没有 metrics 面板
    assert tq.prepare_oi_leg(None, None, replace(load(T1_CONFIG), oi=None)) is None


def test_new_configs_have_no_macro_and_no_absolute_paths():
    for config in (T1_CONFIG, T2_CONFIG, O1_CONFIG, O2_CONFIG, "configs/metrics.yaml"):
        text = (REPO_ROOT / config).read_text(encoding="utf-8")
        assert "macro" not in text and "E:\\" not in text and "C:\\" not in text and "api_key" not in text.lower(), config
    for config in (T1_CONFIG, T2_CONFIG):  # 策略配置里不得有任何网址
        assert "http" not in (REPO_ROOT / config).read_text(encoding="utf-8").lower()


# ======================================================================================
# 五、编排、命令行与横向对比
# ======================================================================================
def redirected(config: str, tmp_path) -> dict:
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    return cfg


@pytest.mark.parametrize("config, oi_on", [(T1_CONFIG, True), (T2_CONFIG, True), (P1_CONFIG, False)])
@pytest.mark.slow
def test_tri_pillar_smoke_writes_outputs_but_never_reports(tmp_path, config: str, oi_on: bool):
    summary = tq.run_phase6_tri_pillar(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=lv.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "unit_smoke" and summary["window"]["oi_leg_enabled"] is oi_on
    assert summary["trades"]["cta"]["n_trades"] > 0 and summary["trades"]["carry"]["n_trades"] > 0
    assert summary["account"]["max_balance_sheet_error"] == 0.0 and summary["account"]["max_attribution_error"] < 1e-12
    assert summary["pillars"]["total_pnl"] == pytest.approx(summary["metrics"]["total_return"], abs=1e-12)
    assert summary["maker_stress"]["tag"] == "maker" and len(summary["stress"]) == 4
    corr = summary["pillars"]["correlation"]
    assert corr["labels"] == ["CTA", "Carry", "OI_Rev"] and len(corr["matrix"]) == 3 and list(corr["pairs"]) == PAIR_KEYS
    assert corr["n_days"] == summary["metrics"]["n_days"] > 100
    shares = [summary["pillars"][key] for key in ("cta_share_of_pnl", "carry_share_of_pnl", "oi_share_of_pnl")]
    assert sum(shares) == pytest.approx(1.0, abs=1e-12)
    assert set(summary["concentration"]) == {"cta", "carry", OI}
    assert {"cta_contribution", "carry_contribution", "oi_contribution", "correlation"} <= set(summary["yearly"][0])
    assert summary["gates"] == {"gate_3": summary["acceptance"]["passed"]}
    assert set(summary["acceptance"]) == {"sharpe_ge_1.5", "max_drawdown_within_20pct", "passed"}
    assert summary["acceptance"]["passed"] == (summary["metrics"]["sharpe"] >= 1.5 and summary["metrics"]["max_drawdown"] >= -0.20)
    legs = summary["legs"][OI]
    assert set(legs) == {"all", "long", "short"}
    out_dir = tmp_path / "outputs" / "unit_smoke"
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    snapshot = (out_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    if oi_on:
        assert summary["trades"][OI]["n_trades"] > 0 and summary["stress"][1]["n_trades_oi_rev"] > 0
        assert legs["long"]["n_trades"] > 0 and summary["trades"][OI]["n_trades"] == legs["all"]["n_trades"]
        if config == T1_CONFIG:
            assert legs["short"]["n_trades"] > 0
        else:  # T2：纯多头
            assert legs["short"]["n_trades"] == 0 and summary["trades"][OI]["n_trades"] == legs["long"]["n_trades"]
        assert [entry["exit_reason"] for entry in summary["exits"][OI]] == list(ov.EXITS)
        assert sorted(path.name for path in out_dir.iterdir()) == sorted([*tq.REPORT_FILES, *DETAILS, *OI_DETAILS])
        assert "OI 反转腿：离场方式与多空分腿" in text and "三支柱日收益相关系数矩阵" in text
        assert "max_gross_leverage: 0.9" in snapshot and "max_gross_leverage: 0.6" in snapshot and OI + ":" in snapshot
        assert f"allow_short: {str(config == T1_CONFIG).lower()}" in snapshot
    else:  # 没挂 OI 腿：OI 的各格为空，报告照常生成
        assert all(leg == dict.fromkeys(ov.LEG_KEYS) for leg in legs.values())
        assert summary["trades"][OI] == dict.fromkeys(ov.TRADE_KEYS) and summary["exits"] == {OI: []} and summary["pnl"][OI] == dict.fromkeys(ov.PNL_KEYS)
        assert summary["pillars"]["oi_pnl"] == 0.0 and corr["matrix"][2] == [None, None, None]
        assert corr["pairs"]["cta|oi"] is None and corr["pairs"]["carry|oi"] is None and summary["concentration"][OI] is None
        assert summary["stress"][1]["n_trades_oi_rev"] == 0 and summary["leverage"][OI] == dict.fromkeys(ov.LEVERAGE_KEYS)
        assert sorted(path.name for path in out_dir.iterdir()) == sorted([*tq.REPORT_FILES, *DETAILS])
        assert "OI 反转腿未挂载" in text and "OI 反转腿：离场方式与多空分腿" not in text
        assert "max_gross_leverage: 1.0" in snapshot and OI + ":" not in snapshot
    for title in ("样本外表现", "费率压力测试", "三支柱收益归因", "账户与保证金", "分年度净值倍数与三支柱贡献", "Gate 3 正式判定"):
        assert title in text, title
    assert "合成行情" in text and "冒烟测试" in text
    assert_tables_well_formed(text)
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["run_id"] == "unit_smoke"
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/


@pytest.mark.slow
def test_dual_pillar_summary_matches_the_phase5_pipeline_on_identical_inputs(tmp_path):
    """同一份合成行情分别走阶段六编排（不挂 OI 腿）与阶段五编排：基准档、四档压力、Maker 档与账户诊断逐项相同。"""
    cfg = redirected(P1_CONFIG, tmp_path)
    perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=pp.load_portfolio_params(cfg).seed)
    quiet = lv.make_quiet_console()
    tri = tq.run_phase6_tri_pillar(cfg, perp=perp, spot=spot, smoke=True, save=False, console=quiet)
    p5 = pp.run_phase5_portfolio(cfg, perp=perp, spot=spot, smoke=True, save=False, console=quiet)
    assert tri["metrics"] == p5["metrics"] and tri["acceptance"] == p5["acceptance"]
    assert tri["window"] == {**p5["window"], "n_oi_pool_symbols": 0, "oi_pool_size_min": 0, "oi_pool_size_max": 0, "oi_leg_enabled": False}
    for mine, theirs in zip(tri["stress"], p5["stress"], strict=True):
        assert {key: value for key, value in mine.items() if key != "n_trades_oi_rev"} == theirs and mine["n_trades_oi_rev"] == 0
    assert {key: value for key, value in tri["maker_stress"].items() if key != "n_trades_oi_rev"} == p5["maker_stress"]
    assert tri["trades"]["cta"] == p5["trades"]["cta"] and tri["trades"]["carry"] == p5["trades"]["carry"] and tri["pnl"]["cta"] == p5["pnl"]["cta"]
    assert tri["pnl"]["carry"] == p5["pnl"]["carry"] and tri["concentration"] == {**p5["concentration"], OI: None}
    assert {key: tri["account"][key] for key in p5["account"]} == p5["account"] and "max_attribution_error" in tri["account"]
    assert [{key: mine[key] for key in theirs} for mine, theirs in zip(tri["yearly"], p5["yearly"], strict=True)] == p5["yearly"]
    assert tri["pillars"]["correlation"]["pairs"]["cta|carry"] == p5["pillars"]["correlation"]["rho"]
    assert tri["pillars"]["correlation"]["n_days"] == p5["pillars"]["correlation"]["n_days"]
    shared = [key for key in p5["pillars"] if key != "correlation"]
    assert {key: tri["pillars"][key] for key in shared} == {key: p5["pillars"][key] for key in shared} and tri["pillars"]["oi_pnl"] == 0.0
    assert tri["config_line"] != p5["config_line"] and "OI 反转腿未挂载" in tri["config_line"]


@pytest.mark.slow
def test_tri_pillar_cli_smoke_test(capsys):
    assert tri_cli(["--smoke-test", "--no-save", "--config", T2_CONFIG]) == 0
    out = capsys.readouterr().out
    assert "冒烟模式" in out and "OI 反转腿：月度 Top 20 币池" in out and "统一账户逐小时联合回放 × 5 档费率" in out


# ---- 横向对比：用手工捏造的汇总核对取数、排版与拒收 ----
WINDOW = {
    "panel_start": "2022-11-01T00:00:00+00:00", "panel_end": "2026-11-30T23:00:00+00:00", "oos_start": "2023-12-01T00:00:00+00:00",
    "oos_end": "2026-11-30T23:00:00+00:00", "n_hours": 26304, "n_days": 1096, "n_months": 36,
}
MATRIX = [[1.0, 0.1, -0.2], [0.1, 1.0, 0.05], [-0.2, 0.05, 1.0]]
HEALTH = {
    "n_symbols": 20, "n_rows": 26304, "first_ts": "2022-11-01T00:00:00+00:00", "last_ts": "2026-11-30T23:00:00+00:00", "n_duplicate_keys": 0,
    "n_invalid_oi_rows": 0, "missing_rate": 0.0123, "kline_missing_rate": 0.0456, "n_raw_rows": 631296, "n_duplicates_removed": 1500,
    "n_cross_day_duplicates": 500, "n_outside_window": 7, "monthly": [{"month": "2024-01"}], "per_symbol": [{"symbol": "X/USDT:USDT"}],
    "boundary": {
        "date": "2026-06-25",
        **{key: {"n_hours": 168, "share_12_samples": 0.99, "share_lt_11_samples": 0.01, "kline_missing_rate": 0.0} for key in ("week_before", "week_after", "seam_pm2h")},
    },
}


def _numbers(keys: tuple[str, ...], seed: int) -> dict[str, float]:
    values = np.random.default_rng(seed).uniform(0.01, 0.99, len(keys))
    return {key: float(value) for key, value in zip(keys, values, strict=True)}


def _metrics(seed: int) -> dict[str, Any]:
    return {**_numbers(cm.PERFORMANCE_KEYS, seed), "n_days": WINDOW["n_days"], "max_drawdown": -0.12, "max_drawdown_hourly": -0.13}


def _oi_block(seed: int) -> dict[str, Any]:
    """OI 腿的一套统计（单支柱 O1 / O2 的顶层，或统一账户汇总的 oi_rev 键下）。"""
    empty = pl.DataFrame(schema=ob.TRADE_SCHEMA)
    trades = ov.trade_statistics(empty, pl.DataFrame(schema=ob.LEDGER_SCHEMA), n_months=36, initial_equity=1.0)
    trades.update(n_trades=300, n_open_end=2, win_rate=0.42, profit_factor=1.25, payoff_ratio=1.7, avg_holding_hours=31.5, max_positions_held=5)
    return {
        "pnl": {**ov.pnl_breakdown(empty), "sum_net_pnl": 0.03, "sum_funding_pnl": -0.004, "sum_fees": 0.02, "open_net_pnl_end": 0.001},
        "legs": {label: {**_numbers(ov.LEG_KEYS, seed + k), "n_trades": 120 if label == "short" else 180} for k, label in enumerate(("all", "long", "short"))},
        "exits": [
            {"exit_reason": reason, "label": ov.EXIT_LABELS[reason], "n": 100, "share": 0.25, "sum_net_pnl": 0.01, "win_rate": 0.5} for reason in ov.EXITS
        ],
        "trades": trades, "leverage": _numbers(ov.LEVERAGE_KEYS, seed),
        "concentration": {
            **ov.concentration_audit(empty), "top_symbol": {"symbol": "X/USDT:USDT", "sum_net_pnl": 0.02, "share_of_net": 0.21},
            "top5_symbols_share_of_gross_profit": 0.55,
        },
    }


def fake_summary(run: compare_p6.P6Run, seed: int) -> dict[str, Any]:
    """一场实验的最小汇总：只含对比模块读取的键，数值由种子生成。"""
    metrics, oi = _metrics(seed), _oi_block(seed)
    summary: dict[str, Any] = {
        "smoke": False, "config_line": f"{run.code} 的规则摘要", "window": dict(WINDOW), "metrics": metrics,
        "stress": [{**metrics, "cost_one_way": cost} for cost in compare_p6.STRESS_COSTS], "maker_stress": {**metrics, "cost_one_way": 0.0003},
        "yearly": [{"period": period, "nav": nav} for period, nav in zip(compare_p6.PERIODS, (1.1, 0.95, 1.2, 1.05), strict=True)],
        "acceptance": {"sharpe_ge_1.5": True, "max_drawdown_within_20pct": True, "passed": True}, "gates": {"gate_3": True},
    }
    if run.kind == "cta":
        summary.update(
            flows={"sum_realized_pnl": 0.5, "sum_funding_pnl": -0.01, "sum_fees": 0.1, "unrealized_end": 0.0}, concentration=None, account=None,
            btc_buy_and_hold={
                "stress": [{**_metrics(seed + 50), "cost_one_way": cost} for cost in compare_p6.STRESS_COSTS],
                "yearly": [{"period": period, "nav": nav} for period, nav in zip(compare_p6.PERIODS, (1.5, 0.7, 0.6, 0.5), strict=True)],
            },
        )
    elif run.kind == "carry":
        summary.update(pnl={"sum_net_pnl_all": 0.08, "sum_funding_pnl_all": 0.09, "sum_fees_all": 0.01}, concentration=None, account=None)
    elif run.kind == "oi_rev":
        summary.update(oi)
        summary["yearly"] = [
            {"period": period, "nav": nav, "n_trades": 75, "long_net_pnl": 0.05, "short_net_pnl": -0.01, "win_rate": 0.45}
            for period, nav in zip(compare_p6.PERIODS, (1.1, 0.95, 1.2, 1.05), strict=True)
        ]
    else:
        tri_pillar = run.code != "P1"
        summary.update(
            pnl={"cta": {}, "carry": {}, OI: oi["pnl"] if tri_pillar else None}, trades={"cta": {}, "carry": {}, OI: oi["trades"] if tri_pillar else None},
            legs={OI: oi["legs"] if tri_pillar else None}, exits={OI: oi["exits"] if tri_pillar else []},
            leverage={OI: oi["leverage"] if tri_pillar else None},
            concentration={"cta": None, "carry": None, **({OI: oi["concentration"]} if tri_pillar else {})},
            account=_numbers(tq.ACCOUNT_KEYS, seed),
            pillars={
                "cta_pnl": 0.4, "carry_pnl": 0.08, **({"oi_pnl": 0.03} if tri_pillar else {}), "funding_net_total": 0.07, "fees_total": 0.13,
                "cta_sum_funding_pnl": -0.01, "cta_sum_fees": 0.1, "carry_sum_funding_pnl": 0.09,
                "carry_sum_fees_spot": 0.003, "carry_sum_fees_perp": 0.0025, **({"oi_sum_funding_pnl": -0.004, "oi_sum_fees": 0.02} if tri_pillar else {}),
                "correlation": (
                    {"labels": ["CTA", "Carry", "OI_Rev"], "matrix": MATRIX, "pairs": {"cta|carry": 0.1, "cta|oi": -0.2, "carry|oi": 0.05},
                     "n_days": 1096, "all_negative_share": 0.08, "by_year": []}
                    if tri_pillar else {"labels": ["CTA", "Carry"], "rho": 0.12, "n_days": 1096, "by_year": []}
                ),
            },
        )
        summary["yearly"] = [
            {"period": period, "nav": nav, "cta_contribution": 0.1, "carry_contribution": 0.02, **({"oi_contribution": 0.01} if tri_pillar else {}),
             "correlation": {"pairs": {"cta|carry": 0.2, "cta|oi": -0.1, "carry|oi": 0.0}}}
            for period, nav in zip(compare_p6.PERIODS, (1.1, 0.95, 1.2, 1.05), strict=True)
        ]
    return summary


def write_fake_summaries(root) -> dict[str, Any]:
    paths = {}
    for index, run in enumerate(compare_p6.RUNS):
        path = root / run.folder / run.run_id / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fake_summary(run, index)), encoding="utf-8")
        paths[run.code] = path
    return paths


def test_comparison_reads_summaries_without_rerunning_and_renders(tmp_path):
    paths = write_fake_summaries(tmp_path)
    (tmp_path / compare_p6.HEALTH_FILE).parent.mkdir(parents=True)
    (tmp_path / compare_p6.HEALTH_FILE).write_text(json.dumps(HEALTH), encoding="utf-8")
    report = compare_p6.build_comparison(tmp_path, gate_1="passed", gate_1_note="pytest 全绿")
    assert [run["code"] for run in report["runs"]] == ["C1", "Y1", "P1", "O1", "O2", "T1", "T2"]
    assert report["gate_1"] == {"status": "passed", "note": "pytest 全绿"} and report["window"] == WINDOW
    assert report["btc_buy_and_hold"]["source_run"] == "p5_cta_c1_mature_r2" and report["btc_buy_and_hold"]["label"] == compare_p6.BTC_LABEL
    assert report["metrics_health"]["n_symbols"] == 20 and "monthly" not in report["metrics_health"] and "per_symbol" not in report["metrics_health"]
    assert [run["summary_path"] for run in report["runs"]] == [path.relative_to(tmp_path).as_posix() for path in paths.values()]
    by_code = {run["code"]: run for run in report["runs"]}
    assert by_code["O1"]["oi"]["trades"]["n_trades"] == 300 and by_code["O1"]["oi"]["legs"]["short"]["n_trades"] == 120
    assert by_code["P1"]["oi"]["pnl"] is None and "oi_pnl" not in by_code["P1"]["pillars"]
    assert by_code["T1"]["pillars"]["correlation"]["matrix"] == MATRIX and by_code["C1"]["flows"]["sum_fees"] == 0.1
    text = compare_p6.comparison_markdown(report)
    for title in (
        "实验矩阵", "支柱 C 数据底座：metrics 面板体检摘要", "核心 OOS 绩效", "统一账户诊断：三支柱归因", "三支柱日收益相关系数矩阵",
        "分年度三支柱贡献", "成本压力测试与小资金 Maker 调仓专项档", "分年度净值倍数", "支柱 C 独立质量：O1（多空双向）vs O2（纯多头）",
        "单币 / 单笔利润集中度审计", "Gate 3 正式判定", "口径说明",
    ):
        assert f"## {title}" in text, title
    assert "Gate 1（防泄露与账务单元测试全绿）：**通过**（passed；pytest 全绿）" in text
    assert "- 样本外窗口（各场与 BTC 买入持有相同）：2023-12-01 00:00 ~ 2026-11-30 23:00 UTC，1096 天" in text
    # metrics 面板体检摘要（含 2026-06-25 边界前后三段）
    assert "| 首末行之间的小时格缺线率 | 1.2300% |" in text and "| 原始 5 分钟行数 / 去重去掉 / 其中跨日重复 | 631296 / 1500 / 500 |" in text
    assert "| 边界前 7 天（2026-06-25）metrics 小时数 / 12 个样本占比 / 不足 11 个样本占比 / K 线有而 metrics 缺的占比 | 168 / 99.00% / 1.0000% / 0.0000% |" in text
    # O1 vs O2 质量、三支柱矩阵、2025 / 2026 单独对照、全期倍数连乘
    assert text.count("300（180 / 120）") == 2 and "已平仓笔数（多 / 空）" in text
    assert "**T1（全样本，1096 天）**" in text and "**P1（全样本，1096 天）**" in text and "ρ(Carry, OI_Rev)" in text
    assert text.count("| CTA | 1.000 | 0.100 | -0.200 |") == 2 and text.count("| OI_Rev | -0.200 | 0.050 | 1.000 |") == 2  # T1 / T2 的 3×3 矩阵
    assert "| O1 | 2025 | 75 | 5.00% | -1.00% | 45.00% | 1.2000x |" in text and "| O2 | 2026-01~11 | 75 |" in text
    assert "| T1 | 2025 | - | 10.00% | 2.00% | 1.00% | 1.2000x |" in text and "| T2 | 2026-01~11 | - |" in text
    # 分年度的两两相关系数取自各年度行
    assert "| T1 | 2025 | 0.200 | -0.100 | 0.000 |" in text and "| P1 | 2023-12 | 0.200 | -0.100 | 0.000 |" in text
    assert text.count("| T2 | 2026-01~11 | 0.200 | -0.100 | 0.000 |") == 1 and "分年度的两两相关系数" in text
    assert "| P1 · CTA 腿 |" in text and "| T2 · OI_Rev 腿 |" in text and "P1 · OI_Rev 腿" not in text
    assert "| 1.3167x |" in text and "| 0.3150x |" in text  # 全期 = 各段连乘：七场实验 1.1 × 0.95 × 1.2 × 1.05；BTC 1.5 × 0.7 × 0.6 × 0.5
    assert_tables_well_formed(text)
    path = compare_p6.write_report(report, tmp_path / "comparison")
    assert path.name == "comparison.md" and sorted(entry.name for entry in path.parent.iterdir()) == sorted(compare_p6.REPORT_FILES)
    assert json.loads((path.parent / "comparison.json").read_text(encoding="utf-8"))["title"] == report["title"]
    # 没有体检文件时该节从略
    (tmp_path / compare_p6.HEALTH_FILE).unlink()
    bare = compare_p6.build_comparison(tmp_path)
    assert bare["metrics_health"] is None and "体检文件" in compare_p6.comparison_markdown(bare)
    assert compare_p6.build_comparison(tmp_path, gate_1="failed")["gate_1"] == {"status": "failed", "note": ""}


def test_yearly_correlation_falls_back_to_the_dual_pillar_block(tmp_path):
    """阶段五的双支柱汇总：年度行里没有相关系数时从 pillars.correlation.by_year 取 ρ(CTA, Carry)，没有的年度记 None。"""
    path = write_fake_summaries(tmp_path)["P1"]
    summary = json.loads(path.read_text(encoding="utf-8"))
    for year, entry in enumerate(summary["yearly"], start=2023):
        entry.pop("correlation")
        entry["year"] = year
    summary["pillars"]["correlation"]["by_year"] = [{"year": 2023, "rho": -0.25, "n_days": 31}, {"year": 2024, "n_days": 366}]
    path.write_text(json.dumps(summary), encoding="utf-8")
    run = compare_p6.load_run(next(entry for entry in compare_p6.RUNS if entry.code == "P1"), tmp_path)
    assert [entry["correlation"] for entry in run["yearly"]] == [{"cta|carry": -0.25}, None, None, None]


def test_comparison_rejects_smoke_missing_or_inconsistent_summaries(tmp_path):
    paths = write_fake_summaries(tmp_path)
    assert len(compare_p6.build_comparison(tmp_path)["runs"]) == 7
    smoke = paths["O2"]
    smoke.write_text(json.dumps({**json.loads(smoke.read_text(encoding="utf-8")), "smoke": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="冒烟测试"):
        compare_p6.build_comparison(tmp_path)
    smoke.unlink()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        compare_p6.build_comparison(tmp_path)
    paths = write_fake_summaries(tmp_path)  # 补回 O2
    shifted = paths["T2"]
    shifted.write_text(json.dumps({**json.loads(shifted.read_text(encoding="utf-8")), "window": {**WINDOW, "n_days": 1095}}), encoding="utf-8")
    with pytest.raises(ValueError, match="样本外窗口不一致"):
        compare_p6.build_comparison(tmp_path)
    with pytest.raises(ValueError, match="gate_1"):
        compare_p6.build_comparison(tmp_path, gate_1="maybe")
    assert compare_p6.load_health(tmp_path) is None


@needs_dev_window_reports(*(f"{run.folder}/{run.run_id}" for run in compare_p6.RUNS))
def test_comparison_reads_the_committed_summaries_and_the_cli_writes_the_report(tmp_path, capsys):
    """历史档 · 真实归档复现：七场实验已落盘的正式汇总让同一个对比模块窗口一致、取数完整、表格排版无误，命令行只读汇总并写出对比报告。
    适用范围：七场入库运行的配置快照都登记在开发窗内的检出上才运行——本机登记到 2026-11-30（含封存期），按 ``needs_dev_window_reports`` 的
    元数据核验 skip、不读取；读取 / 排版 / 落盘与拒绝路径另有合成汇总上的用例（``write_fake_summaries``，见上；第三轮独立验收 §4）。"""
    report = compare_p6.build_comparison(REPO_ROOT, gate_1="passed", gate_1_note="单元测试")
    assert [run["code"] for run in report["runs"]] == ["C1", "Y1", "P1", "O1", "O2", "T1", "T2"]
    assert len({(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_days"]) for run in report["runs"]}) == 1
    assert report["btc_buy_and_hold"]["source_run"] == "p5_cta_c1_mature_r2" and report["btc_buy_and_hold"]["stress"]
    for code in ("C1", "Y1", "P1", "O1", "O2", "T1", "T2"):
        run = next(entry for entry in report["runs"] if entry["code"] == code)
        assert run["metrics"]["sharpe"] is not None and run["acceptance"] is not None and run["maker_stress"] is not None
        assert sorted(run["stress"]) == sorted(compare_p6._cost_key(cost) for cost in compare_p6.STRESS_COSTS)
    for code in ("O1", "O2", "T1", "T2"):
        run = next(entry for entry in report["runs"] if entry["code"] == code)
        assert run["concentration"] is not None and run["oi"]["trades"]["n_trades"] > 0
        assert [entry["period"] for entry in run["yearly"]] == list(compare_p6.PERIODS)
    for code in ("T1", "T2"):
        corr = next(entry for entry in report["runs"] if entry["code"] == code)["pillars"]["correlation"]
        assert corr["labels"] == ["CTA", "Carry", "OI_Rev"] and len(corr["matrix"]) == 3 and len(corr["by_year"]) == 4
        assert [entry["correlation"] for entry in next(entry for entry in report["runs"] if entry["code"] == code)["yearly"]] == [
            block["pairs"] for block in corr["by_year"]
        ]
    p1 = next(entry for entry in report["runs"] if entry["code"] == "P1")  # 阶段五的双支柱汇总：分年度只有 ρ(CTA, Carry)
    assert [entry["correlation"] for entry in p1["yearly"]] == [{"cta|carry": block["rho"]} for block in p1["pillars"]["correlation"]["by_year"]]
    text = compare_p6.comparison_markdown(report)
    assert_tables_well_formed(text)
    assert "ρ(CTA, OI_Rev)" in text and "| T1 | 2025 | -0.050 | -0.162 | -0.263 |" in text and "| P1 | 2023-12 | -0.238 | - | - |" in text
    assert compare_cli(["--out-dir", str(tmp_path / "cmp"), "--gate-1", "unknown"]) == 0
    assert (tmp_path / "cmp" / "comparison.md").exists() and (tmp_path / "cmp" / "comparison.json").exists()
    assert "对比报告已写入" in capsys.readouterr().out


# ======================================================================================
# 六、分支隔离（AST 静态断言）
# ======================================================================================
BRANCH_RULES: dict[str, set[str]] = {
    "cta": SHARED | {"src.cta"},
    "carry": SHARED | {"src.carry"},
    "meta_ai": SHARED | {"src.meta_ai"},
    "oi_rev": SHARED | {"src.oi_rev"},  # 支柱 C 只依赖共享底座
    "portfolio": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"},  # 只有组合层可以调用三条策略腿，且不得导入 meta_ai
}
SCRIPTS: dict[str, set[str]] = {
    "build_metrics.py": SHARED | {"src.oi_rev"},
    "run_phase6_oirev.py": SHARED | {"src.oi_rev"},
    "run_phase6_tri_pillar.py": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"},
    "compare_phase6.py": SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio"},
}


@pytest.mark.parametrize("branch, allowed", sorted(BRANCH_RULES.items()))
@pytest.mark.slow
def test_four_branches_only_depend_on_the_shared_base_and_their_own_modules(branch: str, allowed: set[str]):
    files = sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    assert files
    for path in files:
        roots = src_roots(imported_modules(path))
        assert "src.meta_ai" not in roots or branch == "meta_ai", f"{path} 导入了分支二"
        assert roots <= allowed, f"{path} 的依赖超出允许范围：{roots}"


@pytest.mark.parametrize("script, allowed", sorted(SCRIPTS.items()))
def test_phase6_entry_scripts_each_touch_only_allowed_branches(script: str, allowed: set[str]):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= allowed


@pytest.mark.slow
def test_importing_the_phase6_modules_never_loads_another_strategy_branch():
    code = (
        "import sys, src.oi_rev.pipeline, src.oi_rev.metrics_data; "
        "print(sorted(m for m in sys.modules if m.startswith(('src.cta', 'src.carry', 'src.meta_ai', 'src.portfolio'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    assert out == "[]"  # 支柱 C 的任何模块都不会顺手加载别的策略分支


def test_phase6_modules_have_no_hardcoded_absolute_paths_or_data_writes():
    modules = sorted((REPO_ROOT / "src" / "oi_rev").rglob("*.py")) + [REPO_ROOT / "src" / "portfolio" / name for name in ("tri_pillar.py", "tri_pipeline.py", "compare_p6.py", "regime.py", "barbell.py")]  # regime.py：阶段二十四 Track 2；barbell.py：阶段二十九 Track 3
    assert len(modules) == 13
    for path in modules:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value[:3] not in {"E:/", "E:\\", "C:/", "C:\\"}, f"{path}: 硬编码绝对路径 {node.value}"
                assert "archive/" not in node.value and "route_a" not in node.value, f"{path}: {node.value}"
    for script in SCRIPTS:
        text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert "E:\\" not in text and "C:\\" not in text and "archive/" not in text, script
