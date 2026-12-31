"""阶段三十三单元测试：千 U 纯永续实盘化与小资金专属增益（docs/PHASE33_REGISTER.md 口径 K33-1 ~ K33-10）+

返工单（``PHASE33_REWORK_TICKET``）之后全部是**真实行为测试**：每一条都调用目标函数、验证真实行为；旧版里的 ``isinstance(..., bool)`` /
``inspect.getsource`` / 不调用被测函数的纯算术断言一律删除。覆盖：保守修正净值的累计扣除（R1）、``carry.enabled`` 端到端（K33-1）、
逐币离散成交（R4）、``exclude_top_adv_k`` 的因果与退池（K33-4）、``short_weight_scale``（K33-5）、正交化（K33-6）、横向对比的门禁
（R2）、P32-FIX 的逐日对账与空头隔离（R3）以及修订 01 Part A 的合成回归。"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from src.carry import metrics as cm
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex
from src.indep_ai import exchange_filters as xfi
from src.indep_ai import models_asym_ls as als
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un
from src.joint import compare_p33 as cp33
from src.joint import exchange_filters as xf
from src.joint import p32fix
from src.joint import quad_pillar as qp
from tests.p33_synthetic import SIGMA_DAILY, synthetic_matrix

HOUR = timedelta(hours=1)
P33_CFG = REPO_ROOT / "configs" / "joint" / "p33_q3_perp_recent.yaml"
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
COST = bt.CostSpec(0.0008, 0.0008)
MAPPED = {"signal_mode": bt.CS_DEMEAN, "weight_state_mode": bt.MTM, "decision_hours": 24}


def mapped(**switches: object) -> bt.TradingRules:
    """统一 P0 执行基线（缩放后死区 / 订单复核 / 保守订单复核）+ 阶段十映射 + 给定开关。"""
    return bt.TradingRules(deadband_post_scale=True, order_risk_review=True, order_review_conservative=True, **MAPPED, **switches)


@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    """合成面板上的世界（与阶段三十二的冒烟世界同一构法）：月度币池按因果 ADV 排名、UTC 00 决策的随机预测。"""
    params = ai.smoke_params(ai.load_params(yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    rng = np.random.default_rng(7)
    hours = np.arange(dense.hour_index(world.oos_start), dense.hour_index(world.oos_end) + 1, 24)
    members = list(dense.symbols)
    rows = [(int(h), j) for h in hours for j in range(len(members)) if rng.random() < 0.85]
    preds = bt.Predictions(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), rng.normal(0.0, 0.004, len(rows)), np.full(len(rows), 0.05))
    return SimpleNamespace(params=params, world=world, dense=dense, pools=pools, preds=preds, start=dense.time_of(0), end=dense.time_of(dense.n_hours - 1))


def run(smoke: SimpleNamespace, preds: bt.Predictions, trading: bt.TradingRules, pools=None) -> bt.BacktestResult:
    return bt.run_backtest(smoke.dense, smoke.pools if pools is None else pools, preds, trading, COST, start=smoke.start, end=smoke.end)


def assert_same(a: bt.BacktestResult, b: bt.BacktestResult) -> None:
    assert a.ledger.equals(b.ledger) and a.fills.equals(b.fills)
    assert a.counts == b.counts and a.pnl == b.pnl
    assert np.array_equal(a.equity, b.equity)


# ======================================================================================
# 一、R1 · 保守实盘修正净值：严格累计扣除、期末未平仓、下界保护与恒等式
# ======================================================================================
def _hourly_ledger(day_closes: list[float]) -> pl.DataFrame:
    """每个 UTC 自然日 24 行、当日各小时权益都等于当日收盘权益的合成账本（``daily_equity`` 取每日最后一行）。"""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    stamps = [start + timedelta(days=day, hours=hour) for day in range(len(day_closes)) for hour in range(24)]
    return pl.DataFrame({"timestamp": stamps, "equity": [value for value in day_closes for _ in range(24)]})


def _cta_trades(rows: list[tuple[str, datetime, datetime | None, float, float, float, bool]]) -> pl.DataFrame:
    """CTA / OI 逐笔交易表的最小列集：``(合约, 开仓时间, 离场时间, 数量, 开仓价, 净盈亏, 是否未平仓)``。"""
    return pl.DataFrame({
        "symbol": [r[0] for r in rows], "entry_time": [r[1] for r in rows], "exit_time": [r[2] for r in rows],
        "qty": [r[3] for r in rows], "entry_price": [r[4] for r in rows], "price_pnl": [r[5] for r in rows],
        "funding_pnl": [0.0] * len(rows), "fee_open": [0.0] * len(rows), "fee_exit": [0.0] * len(rows), "is_open": [r[6] for r in rows],
    }, schema={"symbol": pl.String, "entry_time": pl.Datetime("ms", "UTC"), "exit_time": pl.Datetime("ms", "UTC"), "qty": pl.Float64, "entry_price": pl.Float64,
               "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fee_open": pl.Float64, "fee_exit": pl.Float64, "is_open": pl.Boolean})


def _blocked(entry_day: int, exit_day: int | None, net: float, *, symbol: str = "BTC/USDT:USDT", qty: float = 0.001, price: float = 50_000.0) -> tuple:
    entry = datetime(2024, 1, 1, 8, tzinfo=UTC) + timedelta(days=entry_day)
    exit_ = None if exit_day is None else datetime(2024, 1, 1, 8, tzinfo=UTC) + timedelta(days=exit_day)
    return (symbol, entry, exit_, qty, price, net, exit_day is None)


def test_conservative_equity_is_cumulative_and_handles_open_trades():
    audit = qp._SmallcapFilterAudit("binance_usdm", 1000.0)
    ledger = _hourly_ledger([1000.0, 1000.0, 1200.0, 1200.0, 1200.0])
    closed = _blocked(0, 1, 200.0)  # 开仓名义 50 U < BTC 100 U：第 2 日离场、净盈亏 +200
    opened = _blocked(2, None, 50.0)  # 期末未平仓：净盈亏 +50（按末日计入）
    assert audit.blocked_trades({"cta": _cta_trades([closed, opened])}) and len(audit.blocked_trades({"cta": _cta_trades([closed, opened])})) == 2
    out = audit.conservative_equity(ledger, {"cta": _cta_trades([closed, opened])}, initial_equity=1000.0)
    # 期末 1200 − (200 + 50) = 950 → total_return −5%；累计剔除在末日恰好等于被拦交易净盈亏合计
    assert out["conservative"]["total_return"] == pytest.approx(-0.05)
    assert out["removed_cumulative_end"] == pytest.approx(250.0) and out["identity_error"] <= 1e-9
    assert out["n_blocked_rule_trades"] == 2 and out["n_open_removed"] == 1 and not out["insolvent"]
    assert out["removed_by_leg"] == {"cta": {"n": 2, "net_pnl": pytest.approx(250.0)}}
    # 累计路径：第 2 日起一直带着 −200，第 5 日起带着 −250（返工前只在第 2 日减一次、次日弹回 1200）
    corrected = _corrected_path(out, ledger)
    assert corrected == pytest.approx([1000.0, 800.0, 1000.0, 1000.0, 950.0])
    # 只有那笔已平仓交易、而它的 +200 已经体现在账本里：修正净值恒为 1000、total_return 恰为 0
    only = audit.conservative_equity(_hourly_ledger([1000.0, 1200.0, 1200.0, 1200.0, 1200.0]), {"cta": _cta_trades([closed])}, initial_equity=1000.0)
    assert _corrected_path(only, _hourly_ledger([1000.0, 1200.0, 1200.0, 1200.0, 1200.0])) == pytest.approx([1000.0] * 5)
    assert only["conservative"]["total_return"] == 0.0 and only["n_open_removed"] == 0
    # 原始读数与修正读数分列：原始 total_return = +20%
    assert out["original"]["total_return"] == pytest.approx(0.20) and out["original"]["sharpe"] is not None


def _corrected_path(out: dict, ledger: pl.DataFrame) -> list[float]:
    """由返回体还原逐日修正净值（账本日权益 − 到该日为止的累计剔除）。"""
    dates, daily = cm.daily_equity(ledger["timestamp"], ledger["equity"].to_numpy())
    cum: dict = {}
    for item in out["blocked_trades"]:
        day = item["exit_time"][:10] if item["exit_time"] is not None else str(dates[-1])
        cum[day] = cum.get(day, 0.0) + item["net_pnl"]
    path, running = [], 0.0
    for day, value in zip(dates.to_list(), daily.tolist(), strict=True):
        running += cum.get(str(day), 0.0)
        path.append(value - running)
    return path


def test_conservative_equity_flags_insolvency_and_rejects_off_calendar_exits():
    audit = qp._SmallcapFilterAudit("binance_usdm", 1000.0)
    ledger = _hourly_ledger([1000.0, 1010.0, 1010.0, 1010.0, 1010.0])
    # 被拦交易赚了 2000：修正净值 ≤ 0 → 如实记破产，夏普 / 年化 / 回撤记 None，不拿负净值去算复利年化
    out = audit.conservative_equity(ledger, {"cta": _cta_trades([_blocked(0, 1, 2000.0)])}, initial_equity=1000.0)
    assert out["insolvent"] is True and out["conservative"]["sharpe"] is None and out["conservative"]["ann_return"] is None
    assert out["conservative"]["max_drawdown"] is None
    # 离场日不在账本日历内 → 拒绝（不静默丢掉这笔交易）
    with pytest.raises(ValueError):
        audit.conservative_equity(_hourly_ledger([1000.0] * 3), {"cta": _cta_trades([_blocked(0, 9, 5.0)])}, initial_equity=1000.0)
    # 开仓名义 ≥ 该币 min_notional 的交易不剔除；ETH 门槛 20 U：名义 19 U 的剔除
    keep = _blocked(0, 1, -7.0, qty=0.003, price=50_000.0)  # 150 U ≥ 100 U
    small_eth = _blocked(1, 2, 3.0, symbol="ETH/USDT:USDT", qty=0.001, price=19_000.0)  # 19 U < 20 U
    picked = audit.blocked_trades({"cta": _cta_trades([keep, small_eth])})
    assert [item["symbol"] for item in picked] == ["ETH/USDT:USDT"] and picked[0]["net_pnl"] == 3.0


def test_smallcap_filter_audit_summary_separates_all_fills_from_blocked_entries_and_uses_engine_stats_for_ai():
    audit = qp._SmallcapFilterAudit("binance_usdm", 1000.0)
    # 规则腿：BTC 一笔 30 U 开仓方向成交 + 一笔 60 U 只减仓平仓（都低于 BTC 100 U）、一笔 250 U 常规成交；ETH 一笔 25 U
    for args in (("cta", "BTC/USDT:USDT", 1, 0.0003, 100_000.0), ("cta", "BTC/USDT:USDT", -1, 0.0006, 100_000.0), ("cta", "BTC/USDT:USDT", 1, 0.0025, 100_000.0),
                 ("oi", "ETH/USDT:USDT", -1, 0.0125, 2_000.0)):
        audit.record(*args, 0.0008, True, args[4], 0.0, 0.0002)
    # AI 腿的成交（已按步长取整）不再混入逐币统计
    audit.record("ai", "BTC/USDT:USDT", 1, 0.001, 100_000.0, 0.0008, True, 100_000.0, 100.0, 0.0002)
    assert "ai" not in audit.by_leg and not hasattr(audit, "_entries")
    # CTA 两笔被拦：BTC 50 U 已平仓（+5）、山寨 3 U 期末未平仓（−2）；OI 一笔 ETH 19 U 已平仓（+1）
    trades = {"cta": _cta_trades([_blocked(0, 1, 5.0), _blocked(0, None, -2.0, symbol="SOL/USDT:USDT", qty=1.0, price=3.0)]),
              "oi": _cta_trades([_blocked(1, 2, 1.0, symbol="ETH/USDT:USDT", qty=0.001, price=19_000.0)])}
    engine_stats = {
        "BTC/USDT:USDT": {"n_orders": 40, "n_filled": 30, "n_rejected_min_notional": 10, "n_rejected_min_notional_reduce": 2, "rejected_notional": 900.0,
                          "rounded_notional_lost": 300.0, "n_step_rounded": 30, "step_dev_median": 20.0, "step_dev_p95": 60.0, "step_dev_max": 90.0, "residual_hours": 4},
        "ALT/USDT:USDT": {"n_orders": 5, "n_filled": 5, "n_rejected_min_notional": 0, "n_rejected_min_notional_reduce": 0, "rejected_notional": 0.0,
                          "rounded_notional_lost": 0.0, "n_step_rounded": 0, "step_dev_median": None, "step_dev_p95": None, "step_dev_max": None, "residual_hours": 0},
    }
    out = audit.summary(ai_by_symbol=engine_stats, trades=trades)
    cta = out["legs"]["cta"]
    # 全部成交里低于门槛的 2 笔（含只减仓的平仓）与被拦开仓 1 笔分列，互不冒充
    assert cta["BTC"]["n_fills"] == 3 and cta["BTC"]["n_all_fills_below_min"] == 2 and cta["BTC"]["all_notional_below_min"] == pytest.approx(90.0)
    assert cta["BTC"]["step_dev_median"] == pytest.approx(40.0)  # BTC 步长 0.001 = 100 U：到最近整数倍的距离 30 / 40 / 50 U，中位 40
    assert cta["blocked_entries"]["BTC"] == {"n": 1, "notional": pytest.approx(50.0), "n_open": 0}
    assert cta["blocked_entries"]["total"]["n"] == 2 and cta["blocked_entries"]["other"]["n"] == 1 and cta["blocked_entries"]["other"]["n_open"] == 1
    assert cta["total"]["below_min_share"] == pytest.approx(90.0 / 340.0)
    assert out["legs"]["oi"]["ETH"]["n_all_fills_below_min"] == 0 and out["legs"]["oi"]["blocked_entries"]["ETH"]["n"] == 1
    # AI 腿：唯一来源是离散引擎的 symbol_stats —— 真实拒单笔数 / 被拒名义 / 步长舍入差额 / 残仓小时，跨币种汇总按币相加
    ai_block = out["ai"]
    assert ai_block["source"] == "DiscreteExecution.symbol_stats()"
    assert ai_block["BTC"]["n_rejected_min_notional"] == 10 and ai_block["BTC"]["rejected_notional"] == pytest.approx(900.0) and ai_block["BTC"]["residual_hours"] == 4
    assert "n_all_fills_below_min" not in ai_block["BTC"] and "n_all_fills_below_min" not in ai_block["total"]
    assert ai_block["total"]["n_orders"] == 45 and ai_block["total"]["n_filled"] == 35 and ai_block["total"]["n_rejected_min_notional"] == 10
    assert ai_block["other"]["n_symbols"] == 1 and ai_block["total"]["rejected_notional"] == pytest.approx(900.0)
    assert out["ai"] is not None and set(out["legs"]) == {"cta", "carry", "oi"}


# ======================================================================================
# 二、K33-1 · carry.enabled 端到端（真实四支柱回放）
# ======================================================================================
def test_carry_enabled_false_end_to_end():
    import test_phase4_cta as T4
    import test_phase6_oi as T6
    from src.carry import backtester as cb
    from src.cta import backtester as cta
    from test_phase5_carry import COST as CARRY_COST, make_bars
    from test_phase5_portfolio import hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, pair
    from test_phase6_tri_pillar import FEE, OI_SYM, SYM, hand_oi, hand_oi_inputs, oi_signal

    n = 160
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), funding={16: 0.0001})
    oi_rows = [oi_signal(4, OI_SYM, **T6.LONG_SIGNAL), oi_signal(60, OI_SYM, close=102.0, ema_20=101.0)]
    prices, funding, cta_funding = {h: 101.0 for h in range(60, n)}, {16: 0.0001}, {16: 0.0001}
    cta_signals = [T4.breakout(4, 100.0, score=0.5), T4.bar(100, 100.0, -0.5)]
    end = T4.T0 + (n - 1) * HOUR

    def run_quad(carry_enabled: bool | None):
        kwargs = {} if carry_enabled is None else {"carry_enabled": carry_enabled}
        return qp.run_quad(
            hand_cta_inputs(n, cta_signals, funding=cta_funding), hand_cta(end, cta.RuleParams()),
            hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams(max_futures_leverage=2.2)), CARRY_COST,
            hand_oi_inputs(n, oi_rows, (OI_SYM,), prices=prices, funding=funding), hand_oi(end), cta_cost=FEE, oi_cost=FEE, ai=None, **kwargs,
        )

    on, default, off = run_quad(True), run_quad(None), run_quad(False)
    assert on.carry_result.trades.height > 0 and on.carry_result.fills.height > 0  # Carry 真的在交易，对照才有意义
    assert on.ledger.equals(default.ledger) and np.array_equal(on.equity, default.equity) and on.carry_result.fills.equals(default.carry_result.fills)
    assert on.oi_result.trades.equals(default.oi_result.trades) and on.cta_result.trades.equals(default.cta_result.trades)
    # 关掉 Carry：零 Carry 成交、零 Carry 损益、零现货、100% 现金留在 usdt_cash；账务恒等式 ≤ 1e-13
    assert off.carry_result.trades.height == 0 and off.carry_result.fills.height == 0
    assert all(value == 0 for value in off.carry_result.counts.values())
    attribution = qp.quad_attribution(off.ledger, initial_equity=1.0)
    assert attribution["carry_pnl"] == 0.0
    for column in ("spot_mv", "spot_weight", "n_pairs", "carry_perp_notional", "carry_unrealized"):  # 零现货、零配对、零永续对冲腿
        assert float(off.ledger[column].abs().sum()) == 0.0, column
    for column in ("carry_realized_pnl", "carry_funding_pnl", "carry_fees_spot", "carry_fees_perp", "carry_traded", "carry_n_halvings"):
        assert float(off.ledger[column].abs().sum()) == 0.0, column
    assert (off.ledger["usdt_cash"] > 0.0).all()
    check = qp.quad_account_check(off.ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] <= 1e-13 and check["max_attribution_error"] <= 1e-13
    # 其余两条规则腿在 Carry 缺席时的账目自成一体（CTA / OI 仍逐笔可对账）
    assert off.cta_result.trades.height > 0 and off.oi_result.trades.height > 0
    assert not off.ledger.equals(on.ledger)  # 少了 Carry 的现金占用与损益，账户权益路径确实不同


# ======================================================================================
# 三、R4 · 逐币离散成交：最小名义 / 步长 / reduceOnly 豁免 / 严格模式 / 触价回退计价标签
# ======================================================================================
NAMES = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT", 2: "ALT/USDT:USDT"}


@dataclass
class Pos:
    qty: float = 0.0
    last_price: float = 0.0


@dataclass(frozen=True)
class Order:
    kind: str
    weight: float
    target_notional: float


class Book:
    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def __call__(self, pos, j, kind, price, target_qty, rate, priced_by, weight, flows):
        delta = target_qty - pos.qty
        pos.qty = target_qty
        self.rows.append((j, kind, price, delta, rate, priced_by, weight))
        flows[3] += abs(delta * price)


def _rules(**overrides):
    base = dict(min_notional=5.0, qty_step=None, margin_rate=None, reduce_exempt=True, min_notional_strict=False, net_cap=None, gross_cap=1e9,
                symbol_filters={"BTC/USDT:USDT": xfi.SymbolFilter(100.0, 0.001), "ETH/USDT:USDT": xfi.SymbolFilter(20.0, 0.001)}, filter_default=(5.0, None))
    return ex.ExecRules(**{**base, **overrides})


def _fill(rules, orders, positions, *, prices, validation=None, terms=None):
    prices = {**{j: 10.0 for j in NAMES}, **prices}
    validation = prices if validation is None else {**prices, **validation}
    engine, booker, flows = ex.DiscreteExecution(rules), Book(), [0.0, 0.0, 0.0, 0.0]
    fills = engine.fill_hour(0, None, orders, positions, 1000.0, 0.0008, symbol_of=lambda j: NAMES[j], open_of=lambda j: prices[j], mark_of=lambda j: prices[j],
                             validation_price=lambda j: validation[j], book=booker, flows=flows, terms_of=terms)
    return engine, booker.rows, fills


def test_discrete_execution_per_symbol_filters_strict_and_fallback():
    btc, eth, alt = 0, 1, 2
    price = {btc: 100_000.0, eth: 2_000.0, alt: 10.0}
    # (a) BTC：50 U < 100 U 的新开被拒；250 U 向零取整到 0.002（200 U），步长舍掉 50 U
    engine, rows, fills = _fill(_rules(), [(btc, Order("open", 0.25, 250.0))], {btc: Pos()}, prices=price)
    assert fills == 1 and rows[0][3] == pytest.approx(0.002) and rows[0][1] == "open"
    stats = engine.symbol_stats()[NAMES[btc]]
    assert stats["n_filled"] == 1 and stats["step_dev_median"] == pytest.approx(50.0)
    engine, rows, fills = _fill(_rules(), [(btc, Order("open", 0.00095, 95.0))], {btc: Pos()}, prices={btc: 90_000.0})  # 0.001 步长 = 90 U < 100 U：最小名义拒单
    assert fills == 0 and rows == [] and engine.symbol_stats()[NAMES[btc]]["n_rejected_min_notional"] == 1 and engine.counts["rejected_notional"] == pytest.approx(90.0)
    engine, rows, fills = _fill(_rules(), [(btc, Order("open", 0.0005, 50.0))], {btc: Pos()}, prices=price)  # 取整到 0：按步长记「舍到零」，不是最小名义拒单
    assert fills == 0 and engine.counts["n_rounded_to_zero"] == 1 and engine.symbol_stats()[NAMES[btc]]["n_rejected_min_notional"] == 0
    # (b) ETH 20 U 门槛与山寨 5 U 默认门槛各管各的：ETH 15 U 拒、25 U 成交（0.0125 → 0.012）；山寨 8 U 成交、4 U 拒（同一合约一小时只保留最后一版指令，逐笔分开下）
    engine, rows, fills = _fill(_rules(), [(eth, Order("open", 0.015, 15.0))], {eth: Pos()}, prices=price)
    assert fills == 0 and engine.symbol_stats()[NAMES[eth]]["n_rejected_min_notional"] == 1
    engine, rows, fills = _fill(_rules(), [(eth, Order("open", 0.025, 25.0))], {eth: Pos()}, prices=price)
    assert fills == 1 and rows[0][3] == pytest.approx(0.012) and engine.symbol_stats()[NAMES[eth]]["n_rejected_min_notional"] == 0
    engine, rows, fills = _fill(_rules(), [(alt, Order("open", 0.008, 8.0))], {alt: Pos()}, prices=price)
    assert fills == 1 and rows[0][3] == pytest.approx(0.8)
    engine, rows, fills = _fill(_rules(), [(alt, Order("open", 0.004, 4.0))], {alt: Pos()}, prices=price)
    assert fills == 0 and engine.symbol_stats()[NAMES[alt]]["n_rejected_min_notional"] == 1 and engine.counts["rejected_notional"] == pytest.approx(4.0)
    # (c) reduceOnly 豁免：山寨持仓 0.8（8 U）只减 0.3（3 U < 5 U）——豁免时照常成交，严格模式下被拒
    reduce_order = [(alt, Order("exit", 0.0, 5.0))]  # 目标名义 5 U ÷ 10 = 目标数量 0.5：从 0.8 只减 0.3（名义 3 U < 5 U）
    engine, rows, fills = _fill(_rules(), reduce_order, {alt: Pos(0.8, 10.0)}, prices=price)
    assert fills == 1 and rows[0][3] == pytest.approx(-0.3)
    engine, rows, fills = _fill(_rules(min_notional_strict=True, min_notional=5.0), reduce_order, {alt: Pos(0.8, 10.0)}, prices=price)
    assert fills == 0 and engine.symbol_stats()[NAMES[alt]]["n_rejected_min_notional_reduce"] == 1
    # (d) R4-1：严格模式下反手平旧腿的门槛必须取该合约的逐币值——BTC 平旧 90 U < 100 U → 整张反手作废（旧代码拿全局 5 U 比较、放行）
    engine, rows, fills = _fill(_rules(min_notional_strict=True, min_notional=5.0), [(btc, Order("reverse", -0.2, -200.0))], {btc: Pos(0.0009, 100_000.0)}, prices=price)
    assert fills == 0 and rows == [] and engine.symbol_stats()[NAMES[btc]]["n_rejected_min_notional_reduce"] == 1
    # 不豁免时 ETH 的平旧腿（门槛 20 U）：平旧 24 U ≥ 20 U 可下，新腿按逐币门槛审查后成交
    engine, rows, fills = _fill(_rules(min_notional_strict=True, min_notional=5.0), [(eth, Order("reverse", -0.2, -40.0))], {eth: Pos(0.012, 2_000.0)}, prices=price)
    assert fills == 1 and rows[0][1] == "reverse" and engine.symbol_stats()[NAMES[eth]]["n_rejected_min_notional_reduce"] == 0
    # (e) R4-2：触价回退按收盘价成交的离散成交，计价标签必须是 close（旧代码四处硬编码 open）；按开盘价成交仍是 open
    close_price = {btc: 99_000.0, eth: 1_980.0, alt: 9.9}
    terms = lambda j, side: (close_price[j], 0.0008, False)  # noqa: E731
    engine, rows, fills = _fill(_rules(), [(btc, Order("open", 0.25, 250.0))], {btc: Pos()}, prices=price, terms=terms)
    assert fills == 1 and rows[0][2] == pytest.approx(99_000.0) and rows[0][5] == "close" and rows[0][3] == pytest.approx(0.002)
    engine, rows, fills = _fill(_rules(), [(btc, Order("open", 0.25, 250.0))], {btc: Pos()}, prices=price, terms=lambda j, side: (price[j], 0.0002, True))
    assert rows[0][5] == "open" and rows[0][4] == pytest.approx(0.0002)
    # 反手的新腿入账（_fill_new）同样带正确的计价标签
    engine, rows, fills = _fill(_rules(min_notional_strict=True, min_notional=5.0), [(btc, Order("reverse", 0.2, 200.0))], {btc: Pos(-0.002, 100_000.0)}, prices=price, terms=terms)
    assert fills == 1 and rows[0][1] == "reverse" and rows[0][5] == "close" and rows[0][2] == pytest.approx(99_000.0)
    # 反手新腿被最小名义拒掉、只成交平旧（_close_only）：平旧那一笔按回退收盘价成交，标签 close
    engine, rows, fills = _fill(_rules(min_notional_strict=True, min_notional=5.0), [(btc, Order("reverse", -0.2, 50.0))], {btc: Pos(-0.002, 100_000.0)}, prices=price, terms=terms)
    assert fills == 1 and rows[0][1] == "exit_flip" and rows[0][5] == "close" and rows[0][3] == pytest.approx(0.002)
    # 成交之后复核的必要减仓（_cut）同样带正确的计价标签：两腿新开把净敞口顶过 0.15，复核按比例减仓
    engine, rows, fills = _fill(_rules(net_cap=0.15), [(btc, Order("open", 0.2, 200.0)), (1, Order("open", 0.1, 100.0))], {btc: Pos(), 1: Pos()}, prices=price, terms=terms)
    assert any(r[1] == "risk_reduce" for r in rows) and all(r[5] == "close" for r in rows)


# ======================================================================================
# 四、K33-4 / K33-5 · exclude_top_adv_k 的因果与退池、short_weight_scale 的端到端行为
# ======================================================================================
def _held_at(fills: pl.DataFrame, when: datetime) -> set[str]:
    """由成交明细还原 ``when`` 之前的净持仓：数量不为 0 的合约（二次返工第三节 3：按 ``QTY_TOLERANCE`` 判零——Linux Polars 下已平仓合约会留 1-ULP 尾差）。"""
    if fills.height == 0:
        return set()
    before = fills.filter(pl.col("time") < when)
    return set(
        before.group_by("symbol").agg(pl.col("qty_delta").sum().alias("net")).filter(pl.col("net").abs() > bt.QTY_TOLERANCE)["symbol"].to_list()
    )


def test_exclude_top_adv_k_causal_and_pool_exit(smoke: SimpleNamespace):
    dense, pools = smoke.dense, smoke.pools
    months = sorted(pools)
    assert len(months) >= 2 and all(len(pools[month]) > 5 for month in months)
    base = run(smoke, smoke.preds, mapped())
    assert_same(base, run(smoke, smoke.preds, mapped(exclude_top_adv_k=0)))  # k = 0 与默认逐位相同
    excluded = {month: set(pools[month][:5]) for month in months}
    picked = run(smoke, smoke.preds, mapped(exclude_top_adv_k=5))
    for fill in picked.fills.iter_rows(named=True):  # 当月被剔除的大市值合约只剩退池平仓，不再有开仓 / 加仓
        month = max(stamp for stamp in months if stamp <= fill["time"])
        if fill["symbol"] in excluded[month]:
            assert fill["kind"] == "exit_pool", (fill["symbol"], fill["kind"])
    fresh = picked.fills.filter(pl.col("kind").is_in(("open", "reverse")))
    assert fresh.height > 0 and all(symbol not in excluded[max(stamp for stamp in months if stamp <= when)] for symbol, when in zip(fresh["symbol"], fresh["time"], strict=True))
    # 原持仓进入前 5 名 → 退池：把第二个月初仍持仓的某个合约挪到次月榜首，k = 5 时它在次月第一个决策时点被 EXIT_POOL 平掉，k = 0 时不动
    second = months[1]
    held = _held_at(base.fills, second) & {s for s in pools[second] if s not in excluded[second]}
    assert held, "合成世界里第二个月初没有任何仍持仓的合约，退池用例无从构造"
    victim = sorted(held)[0]
    crafted = {month: list(pools[month]) for month in months}
    crafted[second] = [victim, *[s for s in pools[second] if s != victim]]
    off, on = run(smoke, smoke.preds, mapped(), pools=crafted), run(smoke, smoke.preds, mapped(exclude_top_adv_k=5), pools=crafted)
    exits = on.fills.filter((pl.col("symbol") == victim) & (pl.col("kind") == "exit_pool"))
    assert exits.height == 1 and exits["time"][0] == second and float(exits["qty_delta"][0]) != 0.0
    assert off.fills.filter((pl.col("symbol") == victim) & (pl.col("kind") == "exit_pool") & (pl.col("time") == second)).height == 0  # 不剔除时次月第一个决策点不动它
    assert victim in _held_at(off.fills, second + HOUR) and victim not in _held_at(on.fills, second + HOUR)
    # 因果：篡改截断时刻之后的成交额（逐合约不同倍数，排名必变），截断之前各月的币池零变化（排名只用月初之前的历史）
    cut_hour = dense.hour_index(second)
    scale = np.random.default_rng(3).uniform(0.1, 10.0, size=(dense.n_symbols, 1))
    volume = dense.quote_volume.copy()
    volume[:, cut_hour:] = volume[:, cut_hour:] * scale
    tampered = dataclasses.replace(dense, quote_volume=volume, _cum_qv=None, _cum_valid=None, _cum_funding=None)
    before = un.monthly_pools(dense, months[0], months[-1], smoke.params.universe).pools
    after = un.monthly_pools(tampered, months[0], months[-1], smoke.params.universe).pools
    assert before[months[0]] == after[months[0]] and any(before[month] != after[month] for month in months[1:])


def test_short_weight_scale_runs_end_to_end():
    import test_phase4_cta as T4
    from test_phase12a_quad_and_tcn import hand_dense, hand_predictions

    symbols = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")
    dense = hand_dense(96, symbols)
    scores = {0: {symbols[0]: 0.02, symbols[1]: -0.02, symbols[2]: 0.0}, 24: {s: 0.0 for s in symbols}, 48: {symbols[0]: -0.03, symbols[1]: 0.01, symbols[2]: 0.02}}
    preds = hand_predictions(dense, scores)
    pools = {T4.T0: list(symbols)}
    end = T4.T0 + 95 * HOUR
    base = bt.run_backtest(dense, pools, preds, mapped(), COST, start=T4.T0, end=end)
    half = bt.run_backtest(dense, pools, preds, mapped(short_weight_scale=0.5), COST, start=T4.T0, end=end)
    assert base.fills.height > 0 and base.fills.height == half.fills.height
    direction: dict[str, int] = {}
    for a, b in zip(base.fills.iter_rows(named=True), half.fills.iter_rows(named=True), strict=True):
        assert a["time"] == b["time"] and a["symbol"] == b["symbol"] and a["kind"] == b["kind"]
        if a["kind"] in ("open", "reverse"):
            direction[a["symbol"]] = 1 if a["qty_delta"] > 0.0 else -1
            assert a["weight"] != 0.0
        # 目标权重：多头每一笔都不变、空头恰好减半；平仓的权重都是 0。成交数量之比同样是 1 / 0.5（只差两本账之间权益路径的 1e-4 量级漂移）
        expected = 0.5 * a["weight"] if direction[a["symbol"]] < 0 and a["kind"] in ("open", "reverse") else a["weight"]
        assert b["weight"] == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert b["qty_delta"] == pytest.approx(expected / a["weight"] * a["qty_delta"] if a["weight"] else (0.5 if direction[a["symbol"]] < 0 else 1.0) * a["qty_delta"], rel=1e-3)
    assert set(direction.values()) == {1, -1}  # 多空两个方向都真的开了仓
    assert_same(base, bt.run_backtest(dense, pools, preds, mapped(short_weight_scale=1.0), COST, start=T4.T0, end=end))


# ======================================================================================
# 五、K33-6 · 正交化与门控因子（纯函数）
# ======================================================================================
def test_phase33_p_sq_orth_residual_is_cross_sectional_and_causal():
    rng = np.random.default_rng(7)
    hours = np.repeat(np.arange(20), 6)
    vol = rng.standard_normal(hours.size)
    p = 0.3 + 0.4 * vol + rng.standard_normal(hours.size) * 0.1
    resid = ce.p33_orth_residual(p, vol, hours)
    for h in np.unique(hours):
        m = hours == h
        assert abs(np.corrcoef(resid[m], vol[m])[0, 1]) < 1e-10
    p2 = p.copy()
    p2[hours >= 10] += 5.0
    r2 = ce.p33_orth_residual(p2, vol, hours)
    assert np.allclose(resid[hours < 10], r2[hours < 10], equal_nan=True)


def test_phase33_orth_factors_thresholds_and_bounds():
    p = np.array([0.0, 0.05, 0.1, 0.2, 1.0])
    f = ce.p33_orth_factors(p, np.array([1, 1, 1, 1, 1], dtype=np.int32), {1: 0.1}, kappa=0.75)
    assert np.all((f >= 0.25 - 1e-12) & (f <= 1.0 + 1e-12))
    assert f[0] == 1.0 and f[4] == pytest.approx(0.25)
    # 阈值只用严格更早各折：首折没有更早样本 → None（不触发），后续折取更早各折有效残差的分位
    folds = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    thresholds = ce.p33_orth_thresholds(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), folds, quantile=0.8, min_tail=1)
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert thresholds[0] is None and thresholds[1] == pytest.approx(float(np.quantile(values[:2], 0.8))) and thresholds[2] == pytest.approx(float(np.quantile(values[:4], 0.8)))
    # 更早各折的有效样本不足 min_tail → 该折不触发；NaN 残差不参与
    assert ce.p33_orth_thresholds(np.array([np.nan, 0.2]), np.array([0, 0], dtype=np.int32), min_tail=2)[0] is None


# ======================================================================================
# 六、默认关闭 & 配置契约
# ======================================================================================
def test_phase33_new_trading_rules_defaults_are_closed_and_validated():
    r = bt.TradingRules()
    assert r.exchange_filter_profile is None and r.exclude_top_adv_k == 0 and r.short_weight_scale == 1.0
    with pytest.raises(ValueError):
        bt.TradingRules(signal_mode=bt.CS_DEMEAN, exclude_top_adv_k=-1)
    with pytest.raises(ValueError):
        bt.TradingRules(exclude_top_adv_k=5)  # 只配阶段十交易映射
    for bad in (0.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            bt.TradingRules(signal_mode=bt.CS_DEMEAN, short_weight_scale=bad)
    with pytest.raises(ValueError):
        bt.TradingRules(short_weight_scale=0.8)
    with pytest.raises(ValueError):
        bt.TradingRules(signal_mode=bt.CS_DEMEAN, short_weight_scale=0.8, phase_budget=(0,))  # 不与六时点组合账户同用


def test_phase33_exchange_filters_profiles_and_normalization():
    assert xf.filter_for("binance_usdm", "BTC/USDT:USDT").min_notional == 100.0
    assert xf.filter_for("binance_usdm", "BTCUSDT").qty_step == 0.001
    assert xf.filter_for("binance_usdm", "ETH/USDT:USDT").min_notional == 20.0
    assert xf.filter_for("binance_usdm", "XYZ/USDT:USDT").min_notional == 5.0
    assert xf.filter_for("binance_usdm", "XYZ/USDT:USDT").qty_step is None
    assert xf.filter_for("binance_usdm_u10", "XYZ/USDT:USDT").min_notional == 10.0
    assert xf.filter_for("binance_usdm_u10", "BTC/USDT:USDT").min_notional == 100.0
    assert xf.filter_for("binance_usdm_u10", "ETH/USDT:USDT").min_notional == 20.0
    assert xf.check_profile(None) is None
    with pytest.raises(ValueError):
        xf.filter_for("bad_profile", "BTC/USDT:USDT")
    assert xf.normalize_symbol("BTC/USDT") == "BTC/USDT:USDT"


def test_phase33_carry_enabled_default_true_in_config_and_engine():
    import inspect

    from src.carry import backtester as cb
    from src.portfolio import tri_pillar as tp

    assert yaml.safe_load(P33_CFG.read_text(encoding="utf-8"))["carry"]["enabled"] is False
    vip0 = yaml.safe_load((REPO_ROOT / "configs" / "joint" / "p33_q3_vip0_recent.yaml").read_text(encoding="utf-8"))  # Q_v3（含 Carry）：配置里不写这个键
    assert "enabled" not in vip0["carry"]
    from src.joint import quad_pipeline as qd

    assert qd._pop_carry_enabled({"carry": {"account": {}}})[1] is True and qd._pop_carry_enabled({"carry": {"enabled": False, "account": {}}})[1] is False
    assert inspect.signature(tp.TriPillarAccount.__init__).parameters["carry_enabled"].default is True
    assert tp.TriPillarAccount(SimpleNamespace(), cb.AccountParams()).carry_enabled is True
    assert tp.TriPillarAccount(SimpleNamespace(), cb.AccountParams(), carry_enabled=False).carry_enabled is False
    with pytest.raises(ValueError):
        tp.TriPillarAccount(SimpleNamespace(), cb.AccountParams(), carry_enabled="no")


# ======================================================================================
# 九、返工单 R2 / R3 · 横向对比的门禁（K_SC_AI33 / K_SMALLCAP_JOINT33）与 P32-FIX 对账（真实行为）
# ======================================================================================
T2_TAGS = ("0.0800%", "0.1500%", "maker", "maker_002")


def _daily_series(sharpe_by_year: dict[int, float]) -> tuple[list[str], list[float]]:
    """按年精确命中目标夏普的合成日收益：``r = mu + sigma·sqrt(2)·cos(2πt/n)``（整周期余弦均值恰 0、方差恰 1）→ 年化夏普 = mu / sigma·sqrt(365)。"""
    dates: list[str] = []
    returns: list[float] = []
    for year, target in sharpe_by_year.items():
        n = 366 if year % 4 == 0 else 365
        t = np.arange(n)
        mu = target * SIGMA_DAILY / np.sqrt(365.0)
        part = mu + SIGMA_DAILY * np.sqrt(2.0) * np.cos(2.0 * np.pi * t / n)
        returns.extend(part.tolist())
        dates.extend((datetime(year, 1, 1, tzinfo=UTC) + timedelta(days=int(k))).date().isoformat() for k in t)
    return dates, returns


def _as_groups(dates: list[str], returns: list[float]) -> dict[str, tuple[list[str], list[float]]]:
    return {g: (list(dates), list(returns)) for g in cp33.GROUPS}


def _t2_summary(*, daily: dict[str, tuple[list[str], list[float]]], phases: dict[str, list[float]], cap_sharpe: float, cap_mdd: float, cap_rejected: float,
                sharpe_cont: float = 1.5, mdd_cont: float = -0.10, caps: tuple[int, ...] = (1000, 2000, 3000), rank_ic: float = 0.1,
                cell: str = "p33_ai_no_halfstep") -> dict:
    """一个阶段三十三 Track 2 格的合成汇总（连续 + 受限资金档；每档带日收益）。二次返工 V2-P0-4：``_gate_t2`` / ``_t2_facts`` 按登记方案核验，
    所以合成汇总必须铺满登记的资金档（T2A 三档）/ 费率档 / 组 / 时点，``cell`` 必须是登记的格 id。"""
    dates, returns = daily["g1"]
    levels = {tag: {"metrics": {"sharpe": sharpe_cont, "max_drawdown": mdd_cont, "ann_return": 0.3, "total_return": 0.5}, "daily_dates": dates, "daily_returns": returns} for tag in T2_TAGS}
    groups = {g: {"levels": levels, "phases": {str(h): {"metrics": {"sharpe": phases[g][i]}} for i, h in enumerate(cp33.HOURS)}, "rank_ic": rank_ic} for g in cp33.GROUPS}
    cap_levels = {tag: {"metrics": {"sharpe": cap_sharpe, "max_drawdown": cap_mdd, "ann_return": 0.3, "total_return": 0.5}, "daily_dates": dates, "daily_returns": returns} for tag in T2_TAGS}
    constrained = {str(cap): {"profile": "binance_usdm", "capital": float(cap), "groups": {g: {"levels": cap_levels, "execution": {tag: {"rejected": {"share_of_requested": cap_rejected}} for tag in ("0.0800%", "maker_002")}} for g in cp33.GROUPS}} for cap in caps}
    return {"cell": cell, "stage": "阶段三十三", "track": "2a", "label": None, "prediction_run": ce.P33_BLEND_RUN, "rules_source": "x.yaml", "primary_tag": "0.0800%", "tier": {}, "switches": {},
            "cost": {}, "window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00"}, "rules": {"initial_equity": 1.0, "max_gross_leverage": 1.0, "exclude_top_adv_k": 0},
            "groups": groups, "constrained": constrained, "rank_ic": rank_ic, "orth": {}, "path_switch": {}, "sources": {}}


# 逐时点跨组中位 = [2, 2, 2, 2, 2, 2]（中位 2.0 / 最差 2.0）；「三组各自中位的中位」= 2.75、「18 格全局最小」= 0.5 —— 两种旧算式都算不出 2.0 / 2.0
PHASES_SYNTH = {"g1": [5.0, 0.5, 5.0, 0.5, 5.0, 0.5], "g2": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0], "g3": [0.5, 5.0, 0.5, 5.0, 0.5, 5.0]}


def test_compare_p33_gate_t2_mdd_sign_phases_and_loyo():
    base_daily = _as_groups(*_daily_series({2022: -1.0, 2023: 1.0, 2024: 4.0}))
    cand_daily = _as_groups(*_daily_series({2022: 1.0, 2023: 1.5, 2024: 4.5}))
    base = _t2_summary(daily=base_daily, phases=PHASES_SYNTH, cap_sharpe=1.60, cap_mdd=-0.126, cap_rejected=0.02)
    # (a) 回撤 -12.6% → -10.6%：cand − base = +0.02 = 改善；ΔSharpe = 0 → 走「MDD 改善 ≥ 1.0% 且夏普不降」分支，判过
    better = _t2_summary(daily=cand_daily, phases=PHASES_SYNTH, cap_sharpe=1.60, cap_mdd=-0.106, cap_rejected=0.01)
    gate = cp33._gate_t2(better, base, cell_id="p33_ai_no_halfstep", base_id="p33_ai_no_halfstep")
    assert gate["n_checks"] == gate["expected_checks"] == 9 and gate["gate_capitals"] == [1000, 2000]
    check = next(c for c in gate["checks"] if "MDD 改善" in c["name"])
    assert check["mdd_improvement"] == pytest.approx(0.02, abs=1e-12) and check["value"] == pytest.approx(0.0, abs=1e-12) and check["ok"] is True
    assert gate["mdd_improvement"] == pytest.approx(0.02, abs=1e-12)
    # (b) 回撤 -12.6% → -14.6%：cand − base = -0.02 = 恶化，夏普也不降 → 判不过（旧版符号写反会把它判成过）
    worse = _t2_summary(daily=cand_daily, phases=PHASES_SYNTH, cap_sharpe=1.60, cap_mdd=-0.146, cap_rejected=0.01)
    gate = cp33._gate_t2(worse, base, cell_id="p33_ai_no_halfstep", base_id="p33_ai_no_halfstep")
    check = next(c for c in gate["checks"] if "MDD 改善" in c["name"])
    assert check["mdd_improvement"] == pytest.approx(-0.02, abs=1e-12) and check["ok"] is False
    # 规格书未登记的 c > 1.0 已删：候选 2k 0.08% 夏普 0.90 对基准 0.80 严格优于，四条配对判据都过（不因绝对水平 < 1 被判负）
    low = _t2_summary(daily=cand_daily, phases=PHASES_SYNTH, cap_sharpe=0.90, cap_mdd=-0.10, cap_rejected=0.001)
    base_low = _t2_summary(daily=base_daily, phases=PHASES_SYNTH, cap_sharpe=0.80, cap_mdd=-0.126, cap_rejected=0.02)
    pairs = [c for c in cp33._gate_t2(low, base_low, cell_id="p33_ai_no_halfstep", base_id="p33_ai_no_halfstep")["checks"] if "严格优于基准" in c["name"]]
    assert len(pairs) == 4 and all(c["ok"] for c in pairs)
    # (c) 六时点：先按时点取三组中位 → 每个时点都是 2.0 → 中位 2.0、最差 2.0；不是「三组各自中位的中位」2.75、更不是「18 格全局最小」0.5
    facts = cp33._t2_facts(better, "p33_ai_no_halfstep")
    assert facts["phases_by_hour"] == {h: 2.0 for h in cp33.HOURS}
    assert facts["phases_median"] == pytest.approx(2.0) and facts["phases_min"] == pytest.approx(2.0)
    assert np.median([np.median(v) for v in PHASES_SYNTH.values()]) == pytest.approx(2.75) and min(min(v) for v in PHASES_SYNTH.values()) == 0.5
    median_check = next(c for c in gate["checks"] if "中位" in c["name"])
    worst = next(c for c in gate["checks"] if "最差" in c["name"])
    assert median_check["value"] == pytest.approx(2.0) and median_check["ok"] is True
    assert worst["value"] == pytest.approx(2.0) and worst["ok"] is True  # 旧算式拿 18 格全局最小 0.5 去比 0.959 的门槛，基准自己都过不了
    # (d) LOYO 剔除的是 Δ_year = cand − base 最大的那一年（2022：+1.0 对 -1.0），候选与基准剔同一年；不是两者各自绝对夏普最大的 2024
    lo = cp33.loyo_after_drop_best(cand_daily, base_daily)
    assert lo["dropped_year"] == "2022" and lo["max_delta_year"] == pytest.approx(2.0, abs=0.01)
    assert lo["delta_year"]["2024"] == pytest.approx(0.5, abs=0.01) and lo["delta_year"]["2023"] == pytest.approx(0.5, abs=0.01)
    assert lo["loyo_delta"] == pytest.approx(lo["cand_loyo"]["2022"] - lo["base_loyo"]["2022"], abs=1e-12)
    assert lo["loyo_by_year"]["2024"] > lo["loyo_delta"] > 0.0  # 若按绝对最优年 2024 剔，差会更大——证明剔的不是它
    gate = cp33._gate_t2(better, base, cell_id="p33_ai_no_halfstep", base_id="p33_ai_no_halfstep")
    loyo_check = next(c for c in gate["checks"] if "LOYO" in c["name"])
    assert loyo_check["continuous"]["dropped_year"] == "2022" and loyo_check["cap_2000"]["dropped_year"] == "2022"
    assert loyo_check["continuous"]["loyo_delta"] == pytest.approx(lo["loyo_delta"], abs=1e-12) and loyo_check["cap_2000"]["loyo_delta"] == pytest.approx(lo["loyo_delta"], abs=1e-12)
    # 候选相对基准每年都更差时：剔任何一年 LOYO 差都 < 0，判不过
    neg = cp33.loyo_after_drop_best(base_daily, cand_daily)
    assert max(neg["loyo_by_year"].values()) < 0.0


_synthetic_matrix = synthetic_matrix


def test_compare_p33_joint_gate_all_5_criteria():
    gate = cp33._joint_gate(_synthetic_matrix())
    assert [c["id"] for c in gate["criteria"]] == [1, 2, 3, 4, 5] and gate["n_passed"] == 5 and gate["passed"] is True
    assert gate["conservative"]["n"] == 24 and gate["conservative"]["wins"] == 24  # 8 格 × 三档费率
    assert [len(c["items"]) for c in gate["criteria"]] == [10, 8, 8, 2, 8]
    for kwargs, failed in (
        ({"perp_delta": -0.01}, 1), ({"margin": 0.35}, 2), ({"deleverage": 4}, 2), ({"margin": 0.60, "perp_delta": 0.0}, 1),  # 保证金率 0.60 高于 0.40 但必须比 Q_v3 宽裕：两边相同 → 标准 1 的「保守胜出」也救不了 perp_delta = 0
        ({"mdd_recent": -0.13}, 3), ({"mdd_5y": -0.14}, 3), ({"rejected": 0.031}, 4), ({"drift": -1e-4, "perp_delta": 0.10}, 5),
    ):
        gate = cp33._joint_gate(_synthetic_matrix(**kwargs))
        assert [c["id"] for c in gate["criteria"] if not c["ok"]] == [failed], kwargs
        assert gate["passed"] is False and gate["n_passed"] == 4
    # fail-closed：场次不全 / 日历截断 / 右边界越界 / 恒等式误差 / AI 腿统计来源不对，一律拒绝
    good = _synthetic_matrix()
    cp33._verify_matrix(good)
    fifteen = {**good, "runs": {k: v for k, v in list(good["runs"].items())[:15]}}
    with pytest.raises(ValueError, match="场次集合不符"):
        cp33._verify_matrix(fifteen)
    truncated = _synthetic_matrix()
    level = truncated["runs"]["t1b_5y_perp_k1000_binance_usdm"]["groups"]["g1"]["levels"]["maker"]
    level["daily_dates"] = level["daily_dates"][:-2]
    with pytest.raises(ValueError, match="登记日历 full 不符"):
        cp33._verify_matrix(truncated)
    sealed = _synthetic_matrix()
    sealed["runs"]["t1b_recent_q3_k2000_binance_usdm"]["right_boundary"] = "2026-06-01"
    assert any("right_boundary" in p for p in cp33._matrix_problems(sealed))
    broken = _synthetic_matrix()
    broken["runs"]["t1b_5y_q3_k3000_binance_usdm"]["vip0_maker"]["g2"]["filter_audit"]["conservative_equity"]["identity_error"] = 1e-6
    assert any("恒等式误差" in p for p in cp33._matrix_problems(broken))
    broken = _synthetic_matrix()
    broken["runs"]["t1b_5y_q3_k3000_binance_usdm"]["groups"]["g3"]["levels"]["0.0800%"]["filter_audit"]["ai"]["source"] = "note_fill"
    assert any("symbol_stats" in p for p in cp33._matrix_problems(broken))
    assert cp33._matrix_problems(_synthetic_matrix()) == []


def test_p32_leg_pnl_actually_called_empty_and_boundary():
    from test_phase12a_quad_and_tcn import hand_dense

    symbols = ("AAA/USDT:USDT",)
    dense = hand_dense(72, symbols)  # 价格恒 100、零资金费
    fills = pl.DataFrame({
        "time": [dense.time_of(0), dense.time_of(24)], "symbol": list(symbols) * 2, "kind": ["open", "exit"], "price": [100.0, 100.0], "qty_delta": [2.0, -2.0],
        "notional": [200.0, 200.0], "fee_rate": [0.0008, 0.0008], "fee": [0.16, 0.16], "weight": [0.2, 0.0], "priced_by": ["open", "open"],
    })
    legs = ce.p32_leg_table(dense, fills)
    assert len(legs) == 1 and legs[0]["entry_hour"] == 0 and legs[0]["exit_hour"] == 24
    cache: dict = {}
    zero = {"price_pnl": 0.0, "funding_pnl": 0.0, "fees": 0.0, "net_pnl": 0.0, "notional": 0.0}
    assert ce.p32_leg_pnl(dense, 0, legs[0]["legs"], 0, 0, 24, 24, cache) == zero  # [24, 24) 空窗口全零
    first = ce.p32_leg_pnl(dense, 0, legs[0]["legs"], 0, 0, 0, 24, cache)
    assert first["price_pnl"] == 0.0 and first["notional"] == pytest.approx(200.0)
    assert first["fees"] == pytest.approx(0.32, abs=1e-12) and first["net_pnl"] == pytest.approx(-0.32, abs=1e-12)  # 建仓费 0.16 + 24h 平仓费 0.16
    assert first["fees"] - fills["fee"][0] == pytest.approx(0.16, abs=1e-12)
    assert ce.p32_leg_pnl(dense, 0, legs[0]["legs"], 0, 0, 24, 48, cache) == zero  # 平仓那一笔已归 [0, 24)：[24, 48) 为 0.0，不重复计
    assert ce.p32_leg_pnl(dense, 0, legs[0]["legs"], 0, 0, 0, 48, cache)["fees"] == pytest.approx(0.32, abs=1e-12) == first["fees"]


def test_p32fix_reconciliation_and_short_isolation(monkeypatch):
    import test_phase4_cta as T4
    from test_phase12a_quad_and_tcn import hand_dense, hand_predictions

    symbols = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")
    n = 120
    rng = np.random.default_rng(3)
    prices = {h: 100.0 * (1.0 + 0.001 * h) * (1.0 + 0.003 * rng.standard_normal()) for h in range(n)}
    funding = {h: (0.0001 if h % 8 == 0 else 0.0) for h in range(n)}
    dense = hand_dense(n, symbols, funding=funding, prices=prices)
    scores = {h: ({symbols[0]: 0.03, symbols[1]: -0.03, symbols[2]: 0.0} if (h // 24) % 2 == 0 else {symbols[0]: -0.02, symbols[1]: 0.02, symbols[2]: 0.01}) for h in range(0, n - 1, 24)}
    preds = hand_predictions(dense, scores)
    rules = mapped()
    res = bt.run_backtest(dense, {T4.T0: list(symbols)}, preds, rules, COST, start=T4.T0, end=T4.T0 + (n - 1) * HOUR)
    assert res.fills.height >= 6 and res.ledger.height == n and set(res.fills["kind"].to_list()) >= {"open", "exit"}
    start_hour, end_hour = dense.hour_index(T4.T0), dense.hour_index(T4.T0 + (n - 1) * HOUR)
    legs = p32fix.ledger_hourly_legs(dense, res.fills, start_hour, end_hour)
    assert {leg["direction"] for leg in legs} == {-1, 1}
    total = np.zeros(n)
    for leg in legs:
        assert leg["hourly_pnl"].shape == (n,)
        total += leg["hourly_pnl"]
    equity = res.ledger["equity"].to_numpy().astype(np.float64)
    hourly = np.diff(np.concatenate(([rules.initial_equity], equity)))
    assert np.abs(total - hourly).max() <= 1e-12  # 修复 3：逐小时 Σ 段损益 = equity[t] − equity[t−1]
    hours = list(range(start_hour, end_hour + 1, 24))
    days = {"hours": hours, "dates": [dense.time_of(h).date().isoformat() for h in hours], "trigger": [True] * len(hours), "v_day": [False] * len(hours), "n_days": len(hours), "n_trigger": len(hours), "n_v": 0, "n_non_v": len(hours), "rule": {}}
    recon = p32fix._daily_reconcile(dense, days, {"g1": res.fills}, {"g1": res.ledger}, rules.initial_equity)
    assert recon["groups"]["g1"]["max_abs_err_usdt"] <= 1e-12 and recon["groups"]["g1"]["n_days"] == len(hours)
    assert set(recon["groups"]["g1"]["buckets_bp"]) == {"CARRIED", "OPEN_LONG", "OPEN_SHORT", "FLIP_NEW", "EXIT_AT_H"}
    # 同一条账本上按旧口径（equity[h+24] − equity[h]、段损益按窗口终点成交价了结）对账，误差远大于 1e-10 —— 对齐与归因都是必要的
    stamps = [dense.hour_index(t) for t in res.ledger["timestamp"].to_list()]
    eq = dict(zip(stamps, equity.tolist(), strict=True))
    old_cache: dict = {}
    old_errors = []
    for h in hours:
        if h + 24 not in eq:
            continue
        same = 0.0
        for leg in ce.p32_leg_table(dense, res.fills):
            entry, exit_hour = leg["entry_hour"], leg["exit_hour"]
            if entry < h and (exit_hour is None or exit_hour > h):
                pass
            elif not (h <= entry < h + 24):
                continue
            end = dense.n_hours if exit_hour is None else exit_hour
            same += ce.p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], h, min(h + 24, end), old_cache)["net_pnl"]
        old_errors.append(abs(same - (eq[h + 24] - eq[h])))
    assert max(old_errors) > 1e-6
    # 修复 4 之一：预测级翻号（原始 y_hat 与缩放后 y_scaled 各自截面去均值后比较）
    y_hat = np.array([-0.10, -0.06, -0.05])
    p_sq = np.array([1.0, 0.0, 0.0])  # 只有第一行被门控（p_sq = 1 → 因子 1 − 0.75 = 0.25）
    world = SimpleNamespace(table=SimpleNamespace(hour_idx=np.zeros(3, dtype=np.int64)))
    worlds = SimpleNamespace(members_for=lambda run, alt, world: {"g1": {"rows": np.arange(3), "pred": y_hat, "fold_ids": np.zeros(3, dtype=np.int64)}},
                             squeeze_probs=lambda run, alt, world: {"g1": {"p_sq": p_sq}})
    monkeypatch.setattr(ce, "p32_asym_constants", lambda root, run, group, alt=False: {0: {"tau_fit": 0.0, "c_fit": 0.25}})
    flips = p32fix.prediction_flip_counts(Path("."), world, worlds, entry_thresh=0.012, exit_thresh=0.003)
    g = flips["modes"]["sqgate"]["groups"]["g1"]
    y_scaled = als.sqgate(y_hat, p_sq, 0.0)
    d0, d1 = y_hat - y_hat.mean(), y_scaled - y_scaled.mean()
    assert y_scaled[0] == pytest.approx(-0.025) and np.array_equal(y_scaled[1:], y_hat[1:])
    assert d0[0] < -0.012 <= d1[0] and d0[1] > 0 > d1[1] and d0[2] > 0 > d1[2] and d1[1] <= -0.012  # 手算对照
    assert g["pos_to_neg"] == 2 and g["pos_to_neg_own_row_untouched"] == 2 and g["pos_to_neg_own_row_scaled"] == 0
    assert g["neg_to_pos"] == 1 and g["neg_to_pos_own_row_scaled"] == 1 and g["neg_to_pos_own_row_untouched"] == 0
    assert g["short_entry_to_long_entry"] == 1 and g["no_entry_to_short_entry"] == 1 and g["long_entry_to_short_entry"] == 0 and g["short_entry_to_no_entry"] == 0
    assert flips["modes"]["sqgate"]["totals"]["sign_flips_total"] == 3
    # 修复 4 之三：敞口严格除以逐小时权益，与账本自己的 gross_notional / equity 逐位相同、≤ max_gross_leverage + 容差；上限给小了就报错
    exposure = p32fix._exposure_series(dense, res.fills, res.ledger, start_hour, end_hour, max_gross_leverage=rules.max_gross_leverage)
    ledger_gross = (res.ledger["gross_notional"].to_numpy() / equity)
    assert exposure["max_gross"] == pytest.approx(float(ledger_gross.max()), rel=1e-12, abs=1e-15)
    assert exposure["max_gross"] <= rules.max_gross_leverage + p32fix.EXPOSURE_TOL and exposure["max_gross"] > 0.0
    assert np.nanmax(exposure["short"] + exposure["long"] - ledger_gross) <= 1e-12
    with pytest.raises(ValueError, match="超过 max_gross_leverage"):
        p32fix._exposure_series(dense, res.fills, res.ledger, start_hour, end_hour, max_gross_leverage=0.001)
    with pytest.raises(ValueError, match="max_mtm_leverage"):
        p32fix._exposure_series(dense, res.fills, res.ledger, start_hour, end_hour, max_gross_leverage=1.0, engine_max=0.5 * exposure["max_gross"])
