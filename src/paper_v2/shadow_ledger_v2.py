"""【模拟盘 v2 · shadow_ledger_v2】动态腿集合的统一订单流 + 逐币离散成交裁决 + 双影子账本（docs/PHASE34_REGISTER.md 口径 K34-6）。

* **动态腿集合**：``legs_enabled`` 由配置推导（纯永续 ``("cta", "oi", "ai")`` 或 4 支柱 ``("cta", "carry", "oi", "ai")``）；纯永续下 ``carry_pnl == 0.0``
  且没有现货腿；4 支柱下 Carry 腿按「空永续 + 多现货」配对记账（离线合成行情没有真实现货 K 线时现货价 = 永续价 × (1 + 合成溢价)）。
* **逐币离散裁决**（与 ``src/indep_ai/exchange_filters.py`` 的 ``(min_notional, qty_step)`` 同一口径）：目标名义 ÷ 开盘价 → 新开 / 加仓向零取整到步长
  → 最小名义 ``minNotional``（只减仓 / 全平豁免）→ 成交之后复核；逐单记录拒单原因与步长偏差。反手降级为先精确平掉旧仓（新腿留给下一次决策）。
  可选的因果可执行预算守卫 ``affordability_mode`` 与独立 AI 线同一算式（:func:`src.indep_ai.backtester.affordability_floor`）：按**实际新增名义**（空仓新开的全额、
  同向加仓的增量）与严格因果参考价（最近一根已闭合小时的收盘价 ``prev_close``，绝不读当小时 open）判定，不可执行即跳过（``skip_unaffordable``）或把跳过的
  预算按 ``(leg, side)`` 分腿独立再分配给同腿同侧仍在增加风险的指令、单币不超过 ``max_single_weight``（``skip_and_reallocate``）；减仓永不被拦。
* **双影子账本**：账本 A = ``0.08%`` Taker 逐币离散执行（全部按开盘价成交）；账本 B = ``0.02%`` VIP0 ``bar_touch_fallback`` 触价回退 Maker 逐币离散
  执行（同一小时买单 ``low < open`` / 卖单 ``high > open`` 严格击穿按开盘价 Maker 成交，否则按 ``close`` + Taker 回退）。
* **会计恒等式**：每小时 ``权益_t = 权益_{t−1} + 旧仓盯市 + 成交后盯市 + 资金费 − 手续费``，误差断言 ``<= 1e-10``（:data:`IDENTITY_TOL`）。
  权益 = 本金 + 已实现 − 累计手续费 + 累计资金费 + Σ 永续 (数量 × 收盘 − 累计入场名义) + Σ 现货 (数量 × 现货收盘 − 累计成本)；缺线合约按最后有效收盘价盯市。

只有纯函数与数据类；零网络、零 ``src/paper`` 依赖。
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Iterable, Mapping

from src.indep_ai import backtester as bt
from src.indep_ai import exchange_filters as xf
from src.paper_v2 import config_v2 as cf

IDENTITY_TOL = 1e-10
MODE_TAKER, MODE_VIP0 = "0.0800%_taker_discrete", "0.0200%_vip0_bar_touch_fallback_discrete"
FUNDING_HOURS = 8  # 每 8 小时结算一次（00 / 08 / 16 UTC）
SPOT_PREMIUM_AMPLITUDE = 1e-4  # 合成现货溢价振幅（离线合成行情没有真实现货 K 线）


@dataclasses.dataclass(frozen=True)
class FeeScheduleV2:
    taker_one_way: float
    maker_one_way: float


@dataclasses.dataclass(frozen=True)
class OrderV2:
    """一笔指令：把 ``(leg, symbol)`` 的永续仓位调到 ``target_weight``（相对决策时点本账本权益；带符号）。"""

    hour: int
    leg: str
    symbol: str
    target_weight: float
    reason: str = "resize"  # open / resize / close / forced


@dataclasses.dataclass(frozen=True)
class FillV2:
    hour: int
    leg: str
    symbol: str
    side: int  # +1 买 / −1 卖
    qty: float  # 带符号的成交数量增量
    price: float
    fee: float
    how: str  # maker / taker_open / taker_close
    step_deviation_usd: float  # 取整丢掉的名义（≥ 0）


@dataclasses.dataclass(frozen=True)
class RejectV2:
    hour: int
    leg: str
    symbol: str
    reason: str  # min_notional / rounded_to_zero / afford_skip / missing_bar
    notional: float  # 请求的名义


@dataclasses.dataclass(frozen=True)
class BarsV2:
    """某一小时的行情：``open / high / low / close``、资金费率与合成现货价（``None`` = 该小时缺线）。"""

    open: float | None
    high: float | None
    low: float | None
    close: float | None
    funding_rate: float = 0.0
    spot_open: float | None = None
    spot_close: float | None = None

    @classmethod
    def synthetic(cls, open_: float, high: float, low: float, close: float, hour: int, funding_rate: float = 0.0) -> BarsV2:
        premium = SPOT_PREMIUM_AMPLITUDE * math.sin(hour / 37.0)
        return cls(open=float(open_), high=float(high), low=float(low), close=float(close), funding_rate=float(funding_rate),
                   spot_open=float(open_) * (1.0 + premium), spot_close=float(close) * (1.0 + premium))


@dataclasses.dataclass
class LegBlockV2:
    price_pnl: float = 0.0  # 本腿永续的旧仓盯市 + 成交后盯市
    spot_pnl: float = 0.0  # Carry 现货配对腿的盯市（纯永续下恒 0）
    funding_pnl: float = 0.0
    fees: float = 0.0
    notional_traded: float = 0.0
    n_fills: int = 0
    n_maker: int = 0
    n_taker: int = 0
    n_rejected: int = 0
    rejected_notional: float = 0.0

    @property
    def pnl(self) -> float:
        return self.price_pnl + self.spot_pnl + self.funding_pnl - self.fees

    def as_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "pnl": self.pnl}


@dataclasses.dataclass
class HourAccountingV2:
    hour: int
    equity_prev: float
    equity_close: float
    mark_pnl: float
    spot_pnl: float
    funding_pnl: float
    fees: float
    identity_error: float
    fills: list[FillV2]
    rejects: list[RejectV2]
    by_leg: dict[str, LegBlockV2]
    gross_exposure: float
    n_maker: int
    n_taker: int


def discrete_qty(delta: float, price: float, filt: xf.SymbolFilter, *, reduce_exempt: bool, exact_close_qty: float | None = None) -> tuple[float | None, float, str | None]:
    """离散成交裁决：返回 ``(成交数量增量, 步长偏差名义, 拒单原因)``。``exact_close_qty`` 给出时（全平）直接用它，不受步长 / 最小名义约束。"""
    if exact_close_qty is not None:
        return exact_close_qty, 0.0, None
    if not math.isfinite(delta) or delta == 0.0:
        return 0.0, 0.0, None
    if filt.qty_step is None:
        rounded = delta
    else:
        rounded = math.trunc(abs(delta) / filt.qty_step) * filt.qty_step * (1.0 if delta > 0 else -1.0)
    deviation = abs(delta - rounded) * price
    if rounded == 0.0:
        return None, deviation, "rounded_to_zero"
    if not reduce_exempt and abs(rounded) * price < filt.min_notional:
        return None, deviation, "min_notional"
    return rounded, deviation, None


def _spot_print(bar: BarsV2, at_close: bool, perp_price: float) -> float:
    """Carry 现货配对腿的成交价与永续腿同一时点（返工 P0-2d）：永续按开盘价成交 → ``spot_open``；触价回退按 ``close`` 成交 → ``spot_close``；
    对应的现货价缺失时退到另一个现货价，再没有才退到永续成交价。"""
    first, second = (bar.spot_close, bar.spot_open) if at_close else (bar.spot_open, bar.spot_close)
    return float(first) if first is not None else float(second) if second is not None else float(perp_price)


def risk_increment(target: float, current: float, equity: float) -> tuple[bool, float]:
    """一笔指令是否在增加风险以及它**实际新增**的名义（返工 P0-2c）：空仓新开（``current == 0``）看 ``|target| × equity``；同向加仓（同号且 ``|target| > |current|``）
    看实际增量 ``|target − current| × equity``；减仓、反手（本账本的反手只精确平旧仓、新腿留给下一次决策）与不动都不是增加风险。"""
    if current == 0.0:
        return target != 0.0, abs(target) * equity
    if target * current > 0.0 and abs(target) > abs(current):
        return True, abs(target - current) * equity
    return False, 0.0


def apply_affordability(
    orders: Iterable[OrderV2], *, equity: float, price_of: Callable[[str], float], filter_of: Callable[[str], xf.SymbolFilter], mode: str | None,
    max_single_weight: float, position_weight: Mapping[tuple[str, str], float],
) -> tuple[list[OrderV2], list[RejectV2]]:
    """因果可执行预算守卫（与独立 AI 线同一算式）：**实际新增**的名义（:func:`risk_increment`：空仓新开的全额、同向加仓的增量）低于该合约的可执行下限
    ``M_j = max(min_notional, ceil((min_notional − 1e-12) / (step · P_j)) · step · P_j)`` 时——``skip_unaffordable`` 跳过（保持原仓）；
    ``skip_and_reallocate`` 另把跳过的预算按 ``(leg, side)`` **分腿独立**再分配给同腿同侧仍在增加风险的指令（返工 P0-2a / P0-2b：预算取绝对值、空头侧同样分配；
    严禁跨支柱串流），单币目标权重不超过 ``max_single_weight``。减仓永不拦。``price_of`` 没有历史收盘价（``NaN``）时无法判定、保持原流程。"""
    everything = list(orders)
    if mode is None:
        return everything, []
    if mode not in bt.AFFORDABILITY_MODES:
        raise ValueError(f"affordability_mode 只能是 None 或 {bt.AFFORDABILITY_MODES}，得到 {mode!r}")
    skipped: list[tuple[OrderV2, float]] = []
    kept: list[OrderV2] = []
    for order in everything:
        current = position_weight.get((order.leg, order.symbol), 0.0)
        increasing, notional = risk_increment(order.target_weight, current, equity)
        price = price_of(order.symbol)
        filt = filter_of(order.symbol)
        if not increasing or not math.isfinite(price) or not notional < bt.affordability_floor(filt.min_notional, filt.qty_step, price):
            kept.append(order)  # 不增加风险 / 无法判定（没有历史收盘价）/ 可成交：保持原流程
        else:
            skipped.append((order, notional))
    rejects = [RejectV2(hour=order.hour, leg=order.leg, symbol=order.symbol, reason="afford_skip", notional=notional) for order, notional in skipped]
    if not skipped or mode == bt.AFFORD_SKIP:
        return kept, rejects
    for leg, side in sorted({(order.leg, 1.0 if order.target_weight > 0.0 else -1.0) for order, _ in skipped}):  # 分腿独立、同侧再分配
        freed = math.fsum(abs(order.target_weight) for order, _ in skipped if order.leg == leg and order.target_weight * side > 0.0)
        pool = [order for order in kept if order.leg == leg and order.target_weight * side > 0.0 and risk_increment(order.target_weight, position_weight.get((order.leg, order.symbol), 0.0), equity)[0]]
        if not pool or freed <= 0.0:
            continue
        total = math.fsum(abs(order.target_weight) for order in pool)
        scaled = {id(order): min(abs(order.target_weight) + freed * abs(order.target_weight) / total, max_single_weight) * side for order in pool}
        kept = [dataclasses.replace(order, target_weight=scaled[id(order)]) if id(order) in scaled else order for order in kept]
    return kept, rejects


class ShadowLedgerV2:
    """一本影子账本的状态机（逐小时推进）。``mode`` 是 :data:`MODE_TAKER`（账本 A）或 :data:`MODE_VIP0`（账本 B）。"""

    def __init__(
        self, *, capital: float, legs: tuple[str, ...], filter_of: Callable[[str], xf.SymbolFilter], fees: FeeScheduleV2, mode: str, affordability_mode: str | None,
        max_single_weight: float,
    ) -> None:
        if mode not in (MODE_TAKER, MODE_VIP0):
            raise ValueError(f"账本模式只能是 {MODE_TAKER} / {MODE_VIP0}，得到 {mode!r}")
        if affordability_mode is not None and affordability_mode not in bt.AFFORDABILITY_MODES:
            raise ValueError(f"affordability_mode 只能是 None 或 {bt.AFFORDABILITY_MODES}，得到 {affordability_mode!r}")
        if tuple(legs) not in (cf.LEGS_PERP, cf.LEGS_QUAD):
            raise ValueError(f"腿集合只能是 {cf.LEGS_PERP} / {cf.LEGS_QUAD}，得到 {tuple(legs)!r}")
        self.capital = float(capital)
        self.legs = tuple(legs)
        self.filter_of, self.fees, self.mode, self.affordability_mode, self.max_single_weight = filter_of, fees, mode, affordability_mode, float(max_single_weight)
        self.perp_qty: dict[tuple[str, str], float] = {}
        self.perp_entry: dict[tuple[str, str], float] = {}  # Σ 成交数量 × 成交价（全平后归零）
        self.spot_qty: dict[str, float] = {}
        self.spot_cost: dict[str, float] = {}
        self.fees_paid = 0.0
        self.funding_total = 0.0
        self.realized = 0.0  # 全平落袋的已实现盈亏（永续 + 现货）
        self.equity_prev = float(capital)
        self.last_close: dict[tuple[str, str], float] = {}
        self.last_spot: dict[str, float] = {}
        self.prev_close: dict[str, float] = {}  # 全币种最近一根**已闭合**小时的收盘价（只由 < hour 的 K 线更新）：守卫的严格因果参考价（返工 P0-2c）

    def equity(self, close_of: Callable[[str], float | None], spot_close_of: Callable[[str], float | None]) -> float:
        total = self.capital + self.realized - self.fees_paid + self.funding_total
        for key, qty in self.perp_qty.items():
            if qty == 0.0:
                continue
            close = close_of(key[1])
            total += qty * (close if close is not None else self.last_close[key]) - self.perp_entry.get(key, 0.0)
        for symbol, qty in self.spot_qty.items():
            if qty == 0.0:
                continue
            close = spot_close_of(symbol)
            total += qty * (close if close is not None else self.last_spot[symbol]) - self.spot_cost.get(symbol, 0.0)
        return total

    def on_hour(self, hour: int, orders: Iterable[OrderV2], bars: Mapping[str, BarsV2], *, equity_ref: float | None = None) -> HourAccountingV2:
        equity_prev = self.equity_prev

        def open_of(symbol: str) -> float:
            bar = bars.get(symbol)
            if bar is None or bar.open is None:
                raise KeyError(symbol)
            return float(bar.open)

        # 缺线合约的持仓按最后有效收盘价盯市；有本小时收盘价的更新缓存
        held = {key: qty for key, qty in self.perp_qty.items() if qty != 0.0}  # 成交前的持仓（资金费与旧仓盯市都按它算）
        spot_held = {symbol: qty for symbol, qty in self.spot_qty.items() if qty != 0.0}
        marks = {key: self.last_close[key] for key in held}  # 上一小时收盘 = 成交前盯市基准
        spot_marks = {symbol: self.last_spot[symbol] for symbol in spot_held}
        for key in marks:  # 本小时有收盘价的更新缓存（缺线合约继续按最后有效收盘价盯市）
            bar = bars.get(key[1])
            if bar is not None and bar.close is not None:
                self.last_close[key] = bar.close
        for symbol in spot_marks:
            bar = bars.get(symbol)
            if bar is not None and bar.spot_close is not None:
                self.last_spot[symbol] = bar.spot_close
        funding_by_leg = {leg: 0.0 for leg in self.legs}
        funding = 0.0
        if hour % FUNDING_HOURS == 0:  # 1) 资金费（结算小时；按前一小时收盘的持仓与标记价，多头在正费率下付息）
            for (leg, symbol), mark in marks.items():
                bar = bars.get(symbol)
                rate = 0.0 if bar is None else bar.funding_rate
                amount = -held[(leg, symbol)] * mark * rate
                funding += amount
                funding_by_leg[leg] += amount
        self.funding_total += funding
        # 2) 指令 → 离散成交（决策权益 = 本账本上一小时收盘权益，或调用方指定的共享权益）
        decision_equity = equity_prev if equity_ref is None else float(equity_ref)
        decisions = [order for order in orders if order.leg in self.legs]
        weights_now = {key: self.perp_qty[key] * marks[key] / decision_equity for key in marks}
        # 返工 P0-2c：守卫的参考价只取严格早于本小时的已闭合收盘价（prev_close），绝不读 bars[symbol].open；没有历史收盘价即 NaN → 无法判定、保持原流程
        price_of = lambda symbol: self.prev_close.get(symbol, float("nan"))  # noqa: E731
        kept, rejects = apply_affordability(
            decisions, equity=decision_equity, price_of=price_of, filter_of=self.filter_of, mode=self.affordability_mode, max_single_weight=self.max_single_weight,
            position_weight=weights_now,
        )
        rejects = list(rejects)
        fills: list[FillV2] = []
        by_leg: dict[str, LegBlockV2] = {leg: LegBlockV2(funding_pnl=funding_by_leg[leg]) for leg in self.legs}
        for reject in rejects:
            by_leg[reject.leg].n_rejected += 1
            by_leg[reject.leg].rejected_notional += reject.notional
        for order in kept:
            block = by_leg[order.leg]
            bar = bars.get(order.symbol)
            if bar is None or bar.open is None or bar.close is None:
                rejects.append(RejectV2(hour, order.leg, order.symbol, "missing_bar", abs(order.target_weight) * decision_equity))
                block.n_rejected += 1
                block.rejected_notional += abs(order.target_weight) * decision_equity
                continue
            key = (order.leg, order.symbol)
            current = self.perp_qty.get(key, 0.0)
            desired = order.target_weight * decision_equity / bar.open
            delta = desired - current
            reducing = current != 0.0 and (desired == 0.0 or abs(desired) < abs(current) or desired * current < 0.0)
            exact = -current if reducing and (desired == 0.0 or desired * current < 0.0) else None  # 全平 / 反手：先按手数精确平掉旧仓
            qty, deviation, reason = discrete_qty(delta, bar.open, self.filter_of(order.symbol), reduce_exempt=reducing, exact_close_qty=exact)
            if qty is None:
                rejects.append(RejectV2(hour, order.leg, order.symbol, str(reason), abs(delta) * bar.open))
                block.n_rejected += 1
                block.rejected_notional += abs(delta) * bar.open
                continue
            if qty == 0.0:
                continue
            side = 1 if qty > 0 else -1
            maker = self.mode == MODE_VIP0 and ((side > 0 and bar.low is not None and bar.low < bar.open) or (side < 0 and bar.high is not None and bar.high > bar.open))
            price = bar.close if (self.mode == MODE_VIP0 and not maker) else bar.open  # 触价回退：未击穿按 close + Taker
            how = "taker_open" if self.mode == MODE_TAKER else ("maker" if maker else "taker_close")
            fee = abs(qty) * price * (self.fees.taker_one_way if how.startswith("taker") else self.fees.maker_one_way)
            entry_before = self.perp_entry.get(key, 0.0)
            self.perp_qty[key] = new_qty = current + qty
            self.perp_entry[key] = entry_before + qty * price
            if new_qty == 0.0:  # 全平：未实现转已实现
                self.perp_entry[key] = 0.0
                self.realized += current * price - entry_before
            self.last_close[key] = bar.close  # 本小时成交的仓位：下一小时的盯市基准就是本小时收盘
            if order.leg == cf.LEG_CARRY:  # Carry 腿的现货配对腿：与永续腿方向相反、数量相同；现货成交价与永续腿同一时点（开盘价成交 → spot_open、回退 close 成交 → spot_close；返工 P0-2d）
                spot_price = _spot_print(bar, how == "taker_close", price)
                spot_before, cost_before = self.spot_qty.get(order.symbol, 0.0), self.spot_cost.get(order.symbol, 0.0)
                self.spot_qty[order.symbol] = spot_before - qty
                self.spot_cost[order.symbol] = cost_before - qty * spot_price
                if self.spot_qty[order.symbol] == 0.0:
                    self.spot_cost[order.symbol] = 0.0
                    self.realized += spot_before * spot_price - cost_before
                self.last_spot[order.symbol] = bar.spot_close if bar.spot_close is not None else spot_price
            self.fees_paid += fee
            fills.append(FillV2(hour, order.leg, order.symbol, side, qty, price, fee, how, deviation))
            block.fees += fee
            block.notional_traded += abs(qty) * price
            block.n_fills += 1
            if maker:
                block.n_maker += 1
            else:
                block.n_taker += 1
        # 3) 收盘盯市与会计恒等式
        close_of = lambda symbol: None if bars.get(symbol) is None else bars[symbol].close  # noqa: E731
        spot_close_of = lambda symbol: None if bars.get(symbol) is None else bars[symbol].spot_close  # noqa: E731
        equity_close = self.equity(close_of, spot_close_of)
        spot_now = {symbol: (bars[symbol].spot_close if bars.get(symbol) and bars[symbol].spot_close is not None else spot_marks.get(symbol, self.last_spot[symbol]))
                    for symbol in set(self.spot_qty) | set(spot_marks)}
        mark_pnl = 0.0
        for fill in fills:
            mark_pnl += fill.qty * (bars[fill.symbol].close - fill.price)
            by_leg[fill.leg].price_pnl += fill.qty * (bars[fill.symbol].close - fill.price)
        for key, mark in marks.items():
            move = held[key] * (self._close_now(key, bars) - mark)
            mark_pnl += move
            by_leg[key[0]].price_pnl += move
        spot_pnl = 0.0
        if cf.LEG_CARRY in self.legs:
            for fill in fills:
                if fill.leg == cf.LEG_CARRY:
                    spot_price = _spot_print(bars[fill.symbol], fill.how == "taker_close", fill.price)  # 与成交时同一个现货成交价（返工 P0-2d）
                    spot_pnl += -fill.qty * (spot_now[fill.symbol] - spot_price)
            for symbol, mark in spot_marks.items():
                spot_pnl += spot_held[symbol] * (spot_now[symbol] - mark)
            by_leg[cf.LEG_CARRY].spot_pnl = spot_pnl
        fees_now = sum(fill.fee for fill in fills)
        identity_error = equity_close - (equity_prev + mark_pnl + spot_pnl + funding - fees_now)
        if not math.isfinite(identity_error) or abs(identity_error) > IDENTITY_TOL:
            raise AssertionError(f"第 {hour} 小时会计恒等式误差 {identity_error!r} > {IDENTITY_TOL}")
        gross = sum(abs(qty) * self._close_now(key, bars) for key, qty in self.perp_qty.items())
        for symbol, bar in bars.items():  # 本小时至此已闭合：它的收盘价成为之后各小时决策的严格因果参考价（缺线的小时不更新）
            if bar is not None and bar.close is not None:
                self.prev_close[symbol] = float(bar.close)
        self.equity_prev = equity_close
        return HourAccountingV2(hour, equity_prev, equity_close, mark_pnl, spot_pnl, funding, fees_now, identity_error, fills, rejects, by_leg, gross,
                                sum(1 for fill in fills if fill.how == "maker"), sum(1 for fill in fills if fill.how.startswith("taker")))

    def _close_now(self, key: tuple[str, str], bars: Mapping[str, BarsV2]) -> float:
        bar = bars.get(key[1])
        return bar.close if bar is not None and bar.close is not None else self.last_close[key]


__all__ = [
    "IDENTITY_TOL", "MODE_TAKER", "MODE_VIP0", "FUNDING_HOURS", "FeeScheduleV2", "OrderV2", "FillV2", "RejectV2", "BarsV2", "LegBlockV2", "HourAccountingV2",
    "discrete_qty", "risk_increment", "apply_affordability", "ShadowLedgerV2",
]
