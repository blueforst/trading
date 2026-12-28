"""【宏观择时 · 交易映射与账本】滞后状态机 / 宏观门控趋势规则 → 480h 波动率倒数定仓 → 逐小时净仓位与资金费账本
（docs/PHASE29_REGISTER.md 第 3.3 节、口径 K29-11 / K29-12）。

账本模型、事件顺序、撮合与资金费规则与既有纯规则子包的账本同一口径（分支隔离不允许导入，这里独立实现）：

* **状态机**（每个决策点；``score`` 是合成得分 ``M_t`` / ``D_t``，状态是账户级的方向 ``−1 / 0 / +1``，与实际持仓分开记）：
  ``liq_long_short`` / ``deriv_long_short``：空仓 ``score >= long_enter`` 转多、``score <= short_enter`` 转空；持多 ``score < long_exit`` 转空仓、
  持空 ``score > short_exit`` 转空仓（平仓决策只平不开，下一个决策点按空仓规则重新判断）。``liq_long_only``：空仓 ``score >= long_enter`` 转多、
  持多 ``score <= long_exit`` 转空仓。``hybrid_macro_trend``（逐合约，各自的趋势得分 ``T``）：空仓 ``T >= entry_trend_score`` 且 ``score >= macro_long_min``
  转多、``T <= −entry_trend_score`` 且 ``score <= macro_short_max`` 转空；持多 ``T < exit_trend_score`` 转空仓、持空 ``T > exit_trend_score`` 转空仓；
  ``T`` 缺失时该合约状态不变；
* **定仓** ``|w_s| = min(max_single_weight, (target_vol_ann / 2) / σ_s)``，方向由状态机给；``σ_s`` 缺失（不足 480 个有效收益）的合约不开新仓、
  已有持仓按原账面权重持有；两腿名义之和超过 ``max_gross_leverage`` 时等比缩到上限；新旧目标同号且 ``|Δw| < rebalance_deadband`` 不调仓；
  状态为空仓的合约目标权重 0；
* **追踪止损**（只有 ``hybrid_macro_trend``）：每个整点 ``t`` 用最近一根闭合 K 线的收盘对持仓期间的最高 / 最低收盘判定——持多
  ``close_{t−1} <= peak − mult × ATR_t``、持空 ``close_{t−1} >= trough + mult × ATR_t``——触发即在 ``t`` 的开盘平仓（缺线顺延）并把状态置回空仓；
  ``ATR`` 缺失时不判定；反手 / 新开仓时最高 / 最低收盘重新起算；
* **逐小时事件驱动账本**（初始权益 1.0）：``t`` 时刻的指令在该小时 1H ``open`` 成交并计单边费用，缺线顺延到之后第一根有效 ``open``；
  结算小时结束时仍持仓则 ``funding_pnl = −qty × close_t × funding_rate_t``；连续 24 小时缺线按最后有效 ``close`` 强平并计 **Taker** 费用、状态置回空仓；
  逐小时按 ``close`` 盯市，恒等式 ``E_end − E0 = Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动``；
* **Maker 档（1H 触价回退）**：买（数量增加）在该小时 ``low < open`` 严格成立时按 ``open`` 以 Maker 费成交，卖在 ``high > open`` 严格成立时同理；
  否则按该小时 ``close`` 以 Taker 费成交；缺线强平一律 Taker。四档 Taker 档不受影响；
* **每个小时 ``t`` 的事件顺序**：1. 决策点；1b. 追踪止损；2. 开盘成交；3. 资金费结算；4. 盯市与缺线保护；5. 记一行账本。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .signals import (
    DERIV_LONG_SHORT, HYBRID_MACRO_TREND, LIQ_LONG_ONLY, LIQ_LONG_SHORT, MarketPanel, PHASES, SignalTable, Strategy,
)

OPEN, REVERSE, EXIT, STOP, RESIZE, HOLD, KEPT, STALE_CLOSE = "open", "reverse", "exit", "stop", "resize", "hold", "kept", "stale_close"
MAKER = "maker"
EXIT_KINDS: tuple[str, ...] = (EXIT, STOP, STALE_CLOSE)
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_open_fills", "n_reverse_fills", "n_exit_fills", "n_stop_fills", "n_resize_fills", "n_stops", "n_stale_closes", "n_deferred",
    "n_maker_fills",
)
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "cash": pl.Float64, "unrealized": pl.Float64, "gross": pl.Float64, "net": pl.Float64,
    "n_long": pl.Int64, "n_short": pl.Int64, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "traded": pl.Float64,
    "w_btc": pl.Float64, "w_eth": pl.Float64,
}
FILL_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64, "notional": pl.Float64,
    "rate": pl.Float64, "fee": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
}
TRACE_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"), "score": pl.Float64, "n_active": pl.Int64, "state_btc": pl.Int64, "state_eth": pl.Int64,
    "w_btc": pl.Float64, "w_eth": pl.Float64, "sigma_btc": pl.Float64, "sigma_eth": pl.Float64, "trend_btc": pl.Float64, "trend_eth": pl.Float64,
    "atr_btc": pl.Float64, "atr_eth": pl.Float64, "gross_target": pl.Float64, "n_orders": pl.Int64,
}


@dataclass(frozen=True)
class TradingRules:
    """定仓、防抖与账户常数（全部来自参数矩阵，事前锁定）。"""

    decision_hours: int = 24
    vol_lookback_hours: int = 480
    target_vol_ann: float = 0.12
    max_single_weight: float = 0.60
    max_gross_leverage: float = 1.00
    rebalance_deadband: float = 0.05
    stale_hours: int = 24
    initial_equity: float = 1.0
    maker_fill_model: str = "bar_touch_fallback"

    def __post_init__(self) -> None:
        if self.decision_hours != 24:
            raise ValueError("宏观择时锁定每日决策：decision_hours 只能是 24")
        if self.vol_lookback_hours < 2 or self.target_vol_ann <= 0.0:
            raise ValueError("波动率回看必须 >= 2 小时，目标波动必须 > 0")
        if min(self.max_single_weight, self.max_gross_leverage, self.rebalance_deadband, self.stale_hours, self.initial_equity) <= 0:
            raise ValueError("单币上限、杠杆上限、死区、缺线小时数与初始权益必须 > 0")
        if self.maker_fill_model != "bar_touch_fallback":
            raise ValueError(f"Maker 撮合模型只登记了 bar_touch_fallback，得到 {self.maker_fill_model!r}")

    @property
    def phases(self) -> tuple[int, ...]:
        return PHASES


@dataclass(frozen=True)
class CostSpec:
    fee_one_way: float
    taker_one_way: float
    tag: str = ""


def cost_levels(fee_one_way: float, stress_levels: tuple[float, ...], maker_fee: float, maker_taker: float) -> dict[str, CostSpec]:
    """四档永续单边（含基准）+ Maker 专项档，键是 ``f"{cost:.4%}"``（Maker 档为 ``maker``）。"""
    levels = {f"{cost:.4%}": CostSpec(cost, cost) for cost in sorted({*stress_levels, fee_one_way})}
    levels[MAKER] = CostSpec(maker_fee, maker_taker, MAKER)
    return levels


def is_decision(now: datetime, phase: int = 0) -> bool:
    """``now`` 是否是决策点：每日 ``phase:00 UTC``。"""
    return now.hour == int(phase)


# --------------------------------------------------------------------------------------
# 状态机与定仓（纯函数）
# --------------------------------------------------------------------------------------
def next_state(state: int, score: float, strategy: Strategy, *, trend: float | None = None) -> int:
    """一个决策点后的新方向状态（``−1`` 空、``0`` 空仓、``+1`` 多；见模块文档）。"""
    th = strategy.thresholds
    if strategy.mode == HYBRID_MACRO_TREND:
        if trend is None or not math.isfinite(trend):
            return state
        if state == 0:
            if trend >= th["entry_trend_score"] and score >= th["macro_long_min"]:
                return 1
            if trend <= -th["entry_trend_score"] and score <= th["macro_short_max"]:
                return -1
            return 0
        if state == 1:
            return 0 if trend < th["exit_trend_score"] else 1
        return 0 if trend > th["exit_trend_score"] else -1
    if strategy.mode == LIQ_LONG_ONLY:
        if state == 0:
            return 1 if score >= th["long_enter"] else 0
        return 0 if score <= th["long_exit"] else 1
    if strategy.mode in (LIQ_LONG_SHORT, DERIV_LONG_SHORT):
        if state == 0:
            if score >= th["long_enter"]:
                return 1
            if score <= th["short_enter"]:
                return -1
            return 0
        if state == 1:
            return 0 if score < th["long_exit"] else 1
        return 0 if score > th["short_exit"] else -1
    raise ValueError(f"模式 {strategy.mode!r} 未登记")


def base_weight(sigma: float, rules: TradingRules) -> float:
    """单币权重上限 ``min(max_single_weight, (target_vol_ann / 2) / σ)``（每个币一半风险预算）。"""
    return min(rules.max_single_weight, 0.5 * rules.target_vol_ann / sigma)


def decide_targets(
    states: Mapping[int, int], book: Mapping[int, float], sigmas: Mapping[int, float], rules: TradingRules, *, symbols: Sequence[str],
) -> tuple[dict[int, float], dict[int, str]]:
    """状态机方向 + 盯市账面权重 ``book`` + 逐合约 ``σ`` → ``(目标权重, 指令类型)``；返回的目标已经过总杠杆上限与同向防抖死区。"""
    targets: dict[int, float] = {}
    kinds: dict[int, str] = {}
    for j in range(len(tuple(symbols))):
        state, current = states.get(j, 0), book.get(j, 0.0)
        sigma = sigmas.get(j, float("nan"))
        if state == 0:
            targets[j], kinds[j] = 0.0, EXIT if current != 0.0 else HOLD
        elif not (isinstance(sigma, float) and math.isfinite(sigma) and sigma > 0.0):
            targets[j], kinds[j] = current, KEPT  # σ 缺失：不开新仓、已有持仓按原权重持有
        else:
            weight = state * base_weight(sigma, rules)
            if current == 0.0:
                kind = OPEN
            elif current * weight < 0.0:
                kind = REVERSE
            else:
                kind = RESIZE
            targets[j], kinds[j] = weight, kind
    gross = math.fsum(abs(value) for value in targets.values())
    if gross > rules.max_gross_leverage and gross > 0.0:
        scale = rules.max_gross_leverage / gross
        targets = {j: value * scale for j, value in targets.items()}
    for j, kind in kinds.items():  # 同向调仓死区：新旧目标同号且 |Δw| < deadband → 不调仓，持仓顺延
        current = book.get(j, 0.0)
        if kind == RESIZE and targets[j] * current > 0.0 and abs(targets[j] - current) < rules.rebalance_deadband:
            targets[j], kinds[j] = current, HOLD
    return targets, kinds


# --------------------------------------------------------------------------------------
# 逐小时账本
# --------------------------------------------------------------------------------------
@dataclass
class _Pos:
    """一个合约的净持仓（数量带符号：多头为正）；``peak`` / ``trough`` 是持仓期间（含反手后的新仓）最高 / 最低的小时收盘。"""

    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0
    peak: float = float("-inf")
    trough: float = float("inf")


@dataclass(frozen=True)
class _Order:
    target_notional: float
    decision_time: datetime
    weight: float
    kind: str


@dataclass(frozen=True)
class BacktestResult:
    start: datetime
    end: datetime
    cost: CostSpec
    rules: TradingRules
    phase: int
    strategy: Strategy
    ledger: pl.DataFrame
    fills: pl.DataFrame
    symbols: pl.DataFrame
    equity: np.ndarray
    timestamps: pl.Series
    counts: dict[str, int]
    pnl: dict[str, float]
    identity_error: float
    max_target_leverage: float
    max_mtm_leverage: float
    trace: pl.DataFrame


def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到成交后的目标数量 ``target``：更新数量与平均成本，返回这笔成交了结的已实现价格损益。"""
    old, new = pos.qty, target
    realized = 0.0
    if old == 0.0 or old * new > 0.0 and abs(new) >= abs(old):
        pos.avg_cost = price if old == 0.0 else (pos.avg_cost * old + price * (new - old)) / new
    elif old * new > 0.0:
        realized = (price - pos.avg_cost) * (old - new)
    else:
        realized = (price - pos.avg_cost) * old
        pos.avg_cost = price
    pos.qty = new
    if pos.qty == 0.0:
        pos.avg_cost = 0.0
    return realized


def _unrealized(positions: Mapping[int, _Pos]) -> float:
    return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in positions.values() if pos.qty != 0.0)


def _book_weights(positions: Mapping[int, _Pos], equity_dec: float) -> dict[int, float]:
    """状态机读真实盯市权重 ``qty × last_price / E_dec``。"""
    return {j: pos.qty * pos.last_price / equity_dec for j, pos in positions.items() if pos.qty != 0.0 and equity_dec > 0.0}


def run_backtest(
    dense: MarketPanel, table: SignalTable, strategy: Strategy, rules: TradingRules, cost: CostSpec, *, start: datetime, end: datetime, phase: int = 0,
) -> BacktestResult:
    """在 ``[start, end]`` 的 1H 整点网格上逐小时回放（事件顺序见模块文档）。``table`` 是相位 ``phase`` 下的信号表。"""
    if start < dense.start or end >= dense.end or start >= end:
        raise ValueError(f"回放窗口 [{start}, {end}] 必须落在面板 [{dense.start}, {dense.end}] 内")
    if table.hour_idx.size and (phase != dense.time_of(int(table.hour_idx[0])).hour):
        raise ValueError("信号表的相位与回放相位不一致")
    lookup = {int(h): (m, float(table.score[m])) for m, h in enumerate(table.hour_idx)}
    n_sym = dense.n_symbols
    positions = {j: _Pos() for j in range(n_sym)}
    pending: dict[int, _Order] = {}
    states = [0] * n_sym
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []
    counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
    cash = rules.initial_equity
    max_target = max_mtm = 0.0
    hybrid = strategy.mode == HYBRID_MACRO_TREND

    def book(pos: _Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = _apply_fill(pos, price, target_qty)
        if pos.qty != 0.0 and (pos.qty * (pos.qty - qty_delta) <= 0.0):  # 新开仓或反手：最高 / 最低收盘重新起算
            pos.peak, pos.trough = float("-inf"), float("inf")
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        flows[0] += pnl - fee
        flows[1] += pnl
        flows[2] += fee
        flows[3] += abs(notional)
        fill_rows.append((now, dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))
        counts["n_open_fills"] += int(kind == OPEN)
        counts["n_reverse_fills"] += int(kind == REVERSE)
        counts["n_exit_fills"] += int(kind == EXIT)
        counts["n_stop_fills"] += int(kind == STOP)
        counts["n_resize_fills"] += int(kind == RESIZE)
        counts["n_maker_fills"] += int(priced_by == "open" and cost.tag == MAKER and rate == cost.fee_one_way)

    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        flows = [0.0, 0.0, 0.0, 0.0]  # [现金收支, 价格损益, 费用, 成交名义]
        funding_flow = 0.0
        hit = lookup.get(i)
        if is_decision(now, phase) and hit is not None:  # 1) 决策点：状态机 → 定仓 → 发指令
            m, score = hit
            for j in range(n_sym):
                states[j] = next_state(states[j], score, strategy, trend=float(table.trend[m, j]) if hybrid else None)
            equity_dec = cash + _unrealized(positions)
            book_w = _book_weights(positions, equity_dec)
            sigmas = {j: float(table.sigma_hourly[j, i]) for j in range(n_sym)}
            targets, kinds = decide_targets(dict(enumerate(states)), book_w, sigmas, rules, symbols=dense.symbols)
            n_orders = 0
            for j in range(n_sym):
                weight, kind = targets[j], kinds[j]
                if kind not in (HOLD, KEPT):
                    pending[j] = _Order(weight * equity_dec, now, weight, kind)
                    n_orders += 1
            gross_target = math.fsum(abs(value) for value in targets.values())
            max_target = max(max_target, gross_target)
            counts["n_decisions"] += 1
            counts["n_orders"] += n_orders
            trace_rows.append((now, score, int(table.n_active[m]), states[0], states[1], targets[0], targets[1], sigmas[0], sigmas[1], float(table.trend[m, 0]),
                               float(table.trend[m, 1]), float(table.atr_hourly[0, i]), float(table.atr_hourly[1, i]), gross_target, n_orders))
        if hybrid:  # 1b) 追踪止损：最近一根闭合 K 线的收盘对持仓期间的最高 / 最低收盘
            for j in range(n_sym):
                pos = positions[j]
                atr = float(table.atr_hourly[j, i])
                if pos.qty != 0.0 and math.isfinite(atr) and atr > 0.0 and math.isfinite(pos.last_price):
                    triggered = pos.qty > 0.0 and pos.last_price <= pos.peak - strategy.trailing_stop_atr_mult * atr
                    triggered = triggered or (pos.qty < 0.0 and pos.last_price >= pos.trough + strategy.trailing_stop_atr_mult * atr)
                    if triggered:
                        pending[j] = _Order(0.0, now, 0.0, STOP)
                        states[j] = 0
                        counts["n_stops"] += 1
        for j in sorted(pending):  # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open；Maker 档按 1H 触价回退
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            price = float(dense.open[j, i])
            target_qty = order.target_notional / price
            if abs((target_qty - positions[j].qty) * price) > 1e-12:
                rate, fill_price, priced_by = cost.fee_one_way, price, "open"
                if cost.tag == MAKER:
                    touched = float(dense.low[j, i]) < price if target_qty > positions[j].qty else float(dense.high[j, i]) > price
                    if not touched:
                        rate, fill_price, priced_by = cost.taker_one_way, float(dense.close[j, i]), "close"
                book(positions[j], j, order.kind, fill_price, target_qty, rate, priced_by, order.weight, flows)
                counts["n_fills"] += 1
        for j, pos in positions.items():  # 3) 资金费结算：结算小时结束时仍持仓的合约
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
        for j, pos in positions.items():  # 4) 盯市与缺线保护
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                pos.stale = 0
                if pos.qty != 0.0:
                    pos.peak, pos.trough = max(pos.peak, pos.last_price), min(pos.trough, pos.last_price)
            else:
                pos.stale += 1
            if pos.stale >= rules.stale_hours and (pos.qty != 0.0 or j in pending):
                if pos.qty != 0.0:
                    book(pos, j, STALE_CLOSE, pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows)
                    states[j] = 0
                    counts["n_stale_closes"] += 1
                pending.pop(j, None)
        cash += flows[0]  # 5) 记一行账本
        unrealized = _unrealized(positions)
        equity = cash + unrealized
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        net = math.fsum(pos.qty * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
        rows.append(
            (
                now, equity, cash, unrealized, gross, net, sum(1 for p in positions.values() if p.qty > 0.0), sum(1 for p in positions.values() if p.qty < 0.0),
                flows[1], funding_flow, flows[2], flows[3],
                positions[0].qty * positions[0].last_price / equity if positions[0].qty != 0.0 and equity > 0.0 else 0.0,
                positions[1].qty * positions[1].last_price / equity if n_sym > 1 and positions[1].qty != 0.0 and equity > 0.0 else 0.0,
            )
        )
    ledger = pl.DataFrame(rows, schema=LEDGER_SCHEMA, orient="row")
    equity = ledger["equity"].to_numpy()
    symbol_rows = [
        (
            dense.symbols[j], pos.realized, pos.funding, pos.fees,
            pos.qty * (pos.last_price - pos.avg_cost) if pos.qty != 0.0 else 0.0,
        )
        for j, pos in sorted(positions.items())
        if pos.qty != 0.0 or pos.realized or pos.funding or pos.fees
    ]
    symbols = pl.DataFrame(
        [(symbol, a, b, c, d, a + b - c + d) for symbol, a, b, c, d in symbol_rows],
        schema={"symbol": pl.String, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "unrealized_end": pl.Float64, "net_pnl": pl.Float64},
        orient="row",
    )
    pnl = {
        "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
        "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": _unrealized(positions),
    }
    pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
    return BacktestResult(
        start=start, end=end, cost=cost, rules=rules, phase=phase, strategy=strategy, ledger=ledger, fills=pl.DataFrame(fill_rows, schema=FILL_SCHEMA, orient="row"),
        symbols=symbols, equity=equity, timestamps=ledger["timestamp"], counts=dict(counts), pnl=pnl,
        identity_error=abs(float(equity[-1]) - rules.initial_equity - pnl["net"]), max_target_leverage=max_target, max_mtm_leverage=max_mtm,
        trace=pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, orient="row"),
    )


# --------------------------------------------------------------------------------------
# 绩效、分年度、分段与一次重放的完整评价
# --------------------------------------------------------------------------------------
PERFORMANCE_KEYS: tuple[str, ...] = ("n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate")
DAYS_PER_YEAR = 365.25


def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[list[date], np.ndarray]:
    """日权益：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return [], values
    days = timestamps.dt.date().to_list()
    is_last = np.append(np.array(days[:-1], dtype=object) != np.array(days[1:], dtype=object), True)
    return [day for day, last in zip(days, is_last, strict=True) if last], values[is_last]


def daily_returns(daily: np.ndarray, *, initial_equity: float) -> np.ndarray:
    """日简单收益 ``r_d = E_d / E_{d−1} − 1``（首日的前值取 ``initial_equity``）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.concatenate(([initial_equity], values[:-1])) - 1.0 if values.size else values


def performance(dates: list[date], daily: np.ndarray, *, hourly_equity: np.ndarray, initial_equity: float) -> dict[str, Any]:
    """日权益序列上的绩效指标（年化 / 夏普 / 回撤走锁定裁判层；小时级最大回撤另按逐小时权益、含初始权益点）。"""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(PERFORMANCE_KEYS)
    returns = daily_returns(values, initial_equity=initial_equity)
    base = mt.performance_metrics(returns, 365)
    return {
        "n_days": int(values.size), "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([initial_equity], np.asarray(hourly_equity, dtype=float)))),
    }


def segment(dates: list[date], daily: np.ndarray, start: date, end: date, *, initial_equity: float) -> dict[str, Any]:
    """一段 ``[start, end]`` 的指标：段内日权益按段初权益重新基化（段初权益 = 段起点之前最后一个日权益，段从首日开始时取初始权益）。"""
    picked = [k for k, day in enumerate(dates) if start <= day <= end]
    if not picked:
        return dict.fromkeys(PERFORMANCE_KEYS, None) | {"n_days": 0}
    first = picked[0]
    base = initial_equity if first == 0 else float(daily[first - 1])
    returns = daily[picked] / np.concatenate(([base], daily[picked][:-1])) - 1.0
    metrics = mt.performance_metrics(returns, 365)
    return {
        "start": start.isoformat(), "end": end.isoformat(), "n_days": len(picked), "initial_equity": base, "total_return": float(daily[picked[-1]] / base - 1.0),
        **{key: metrics[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "calmar", "win_rate")},
        "max_drawdown": mt.max_drawdown(np.concatenate(([base], daily[picked]))),
    }


def yearly_multiples(dates: list[date], daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    if not dates:
        return []
    rows: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for year in sorted({day.year for day in dates}):
        picked = [k for k, day in enumerate(dates) if day.year == year]
        end_equity = float(daily[picked[-1]])
        rows.append({"year": year, "n_days": len(picked), "nav": end_equity / start_equity, "start_date": dates[picked[0]].isoformat(), "end_date": dates[picked[-1]].isoformat()})
        start_equity = end_equity
    return rows


def _longest_run(flags: np.ndarray, value: bool) -> int:
    best = current = 0
    for flag in flags.tolist():
        current = current + 1 if flag == value else 0
        best = max(best, current)
    return best


def evaluate(result: BacktestResult, *, segments: Sequence[tuple[str, date, date]] = ()) -> dict[str, Any]:
    """一条账本的绩效、登记的分段指标、分年度净值倍数、换手、敞口、损益拆解与日收益序列。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    initial = result.rules.initial_equity
    returns = daily_returns(daily, initial_equity=initial)
    traded, n_days = math.fsum(result.ledger["traded"]), len(dates)
    years = n_days / DAYS_PER_YEAR if n_days else float("nan")
    gross = result.ledger["gross"].to_numpy()
    held = (result.ledger["n_long"].to_numpy() + result.ledger["n_short"].to_numpy()) > 0
    return {
        "metrics": performance(dates, daily, hourly_equity=result.equity, initial_equity=initial),
        "segments": {name: segment(dates, daily, start, end, initial_equity=initial) for name, start, end in segments},
        "pnl": dict(result.pnl),
        "yearly": yearly_multiples(dates, daily, initial_equity=initial),
        "turnover": {
            "one_way_traded_multiple": traded, "annual_one_way_turnover": traded / initial / years if n_days else None, "n_fills": int(result.counts["n_fills"]),
            "n_open_fills": int(result.counts["n_open_fills"]), "n_reverse_fills": int(result.counts["n_reverse_fills"]), "n_exit_fills": int(result.counts["n_exit_fills"]),
            "n_stop_fills": int(result.counts["n_stop_fills"]), "n_resize_fills": int(result.counts["n_resize_fills"]),
        },
        "exposure": {
            "n_hours": int(gross.size), "hours_held": int(held.sum()), "held_share": float(held.mean()) if held.size else None,
            "mean_gross_when_held": float(gross[held].mean()) if held.any() else None, "mean_gross": float(gross.mean()) if gross.size else None,
            "longest_flat_hours": _longest_run(held, False), "longest_held_hours": _longest_run(held, True),
        },
        "counts": dict(result.counts), "identity_error": result.identity_error,
        "max_target_leverage": result.max_target_leverage, "max_mtm_leverage": result.max_mtm_leverage,
        "sum_price_pnl": result.pnl["sum_price_pnl"], "sum_funding": result.pnl["sum_funding"], "sum_fees": result.pnl["sum_fees"],
        "daily_dates": [day.isoformat() for day in dates], "daily_returns": returns.tolist(),
    }


def replay(
    dense: MarketPanel, build_table: Callable[[int], SignalTable], strategy: Strategy, rules: TradingRules, levels: Mapping[str, CostSpec], *, base_tag: str,
    start: datetime, end: datetime, segments: Sequence[tuple[str, date, date]] = (), phases: Sequence[int] = PHASES,
) -> dict[str, Any]:
    """5 档成本各做一次完整独立重放（相位 0），另在基准档上做全部相位的敏感性重放——每个相位由 ``build_table(phase)`` 重建信号
    （因果百分位按该相位的日度序列重算，趋势 / σ / ATR 取对应下标），状态机常数不变。"""
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    table = build_table(0)
    for tag, cost in levels.items():
        result = run_backtest(dense, table, strategy, rules, cost, start=start, end=end)
        out["levels"][tag] = evaluate(result, segments=segments)
        if tag == base_tag:
            out["ledger"], out["fills"], out["trace"] = result.ledger, result.fills, result.trace
    for phase in phases:
        shifted = table if phase == 0 else build_table(phase)
        result = run_backtest(dense, shifted, strategy, rules, levels[base_tag], start=start, end=end, phase=phase)
        out["phases"][str(phase)] = evaluate(result, segments=segments)
    return out
