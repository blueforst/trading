"""【Q1_GUARD 只读前瞻模拟盘 · 双影子账本】同一套因果目标仓位序列上的两条虚拟账本
（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 3 节第 3 条）。

账本 A（``baseline_taker``）
---------------------------
就是 ``Q1_GUARD`` 的基准回放本身（联合层 ``quad_level``，基准费率档 + 全永续腿保证金警戒）：决策下一小时开盘价即时成交，永续单边
0.08%、现货单边 0.10%，实算资金费率与保证金率，盘后 ``Perp_Gross / Futures_Equity > 2.50`` 或保证金率 ``< 30%`` 时下一小时开盘把四条
永续腿等比降到 ``2.00×``。它由既有引擎原样产出，本模块不碰。

统一订单流
----------
:func:`order_stream` 把账本 A 的四条腿的成交整理成同一张订单表（小时、腿、市场、合约、方向、数量、账本 A 的成交价、类别、
是否紧急单）。Carry 与 AI 腿本来就是逐笔成交；CTA 与 OI_Rev 引擎只记「一段持仓一笔成交」，所以由持仓表 + 主动降杠杆事件逐段重建，
每一段都用引擎自己记的 ``price_pnl`` / ``fee_open`` / ``fee_exit`` 对账（对不上即报错，不带着错位的订单往下走）。
紧急单 = 全永续腿降杠杆、止损、缺线强平、基差紧急平仓，以及任何按最后有效收盘价成交的缺线腿。

账本 B（``staggered_maker_sim``）
--------------------------------
重放同一张订单表，数量与账本 A 相同：
* 紧急单一律 Taker，价格与费率同账本 A；
* 常规单先被动挂单：挂单价 = 实时 ``bookTicker`` 的买一 / 卖一（有快照时），否则该小时开盘价（= 账本 A 的成交价）；该小时 K 线
  ``low < 挂单价``（买）/ ``high > 挂单价``（卖）才算被动 Maker 成交（严格穿透，不占等号便宜），按永续 0.03% / 现货 0.075% 计费；
* 未穿透则在收盘价转市价 Taker 补齐（永续 0.08% / 现货 0.10%），追价滑点 ``|close − open|`` 自然计入；
* 账本 B 自己盘后触发保证金警戒而账本 A 没有降杠杆时（两边权益的细小差异所致），下一小时开盘自己按同一规则等比降杠杆（Taker）。

账本 B 以初始净值 1.0 记账（与账本 A 同一尺度，恒等式的浮点误差在 1e-15 量级），展示时乘初始虚拟权益（10,000 USDT）。
自检恒等式（任何一条不成立都报错）：``权益 − E0 = Σ(已实现 + 资金费 − 费用) + 期末浮动``；没有自有降杠杆时另有
``B 期末权益 − A 期末权益 = Σ 成交价差 × 数量 + (A 费用 − B 费用)``。
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..carry import backtester as cb
from ..cta import backtester as cta
from ..indep_ai import universe as un
from ..joint import quad_pillar as qp
from ..joint import quad_pipeline as qd
from ..oi_rev import backtester as ob

HOUR = timedelta(hours=1)
PERP, SPOT = "perp", "spot"
DELEVERAGE, STALE = qp.DELEVERAGE, "stale_close"
RECON_TOL = 1e-12  # 订单流对账的容差（初始净值单位）
IDENTITY_TOL = 1e-10  # 影子账本恒等式的容差（初始净值单位）
BookKey = tuple[str, str, str]  # 影子账本的持仓簿：(腿, 市场, 合约)


@dataclass(frozen=True)
class Order:
    """账本 A 的一笔成交（数量是初始净值单位）。"""

    time: datetime  # 成交小时
    leg: str  # cta / carry / oi / ai
    market: str  # perp / spot
    symbol: str  # 永续或现货的统一符号
    side: int  # +1 买 / −1 卖
    qty: float  # 数量（正数）
    price: float  # 账本 A 的成交价
    kind: str  # open / reverse / resize / exit / 止损 / 缺线强平 / deleverage ...
    emergency: bool  # 紧急风控单：影子账本一律 Taker
    rank: int  # 同一小时内先减后加：0 降杠杆、1 平仓 / 减仓、2 开仓 / 加仓 / 反手


# --------------------------------------------------------------------------------------
# 行情查找
# --------------------------------------------------------------------------------------
class Bars:
    """按 ``(市场, 合约)`` 排好的有效 1H K 线与资金费率（只读 ``qd.Markets``）。"""

    def __init__(self, perp: pl.DataFrame, spot: pl.DataFrame) -> None:
        self._data: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        stamps = pl.col("timestamp").cast(pl.Datetime("ms", "UTC")).dt.replace_time_zone(None).cast(pl.Int64)  # 距纪元的毫秒数（与 dtype 的时间单位无关）
        for (symbol,), part in perp.filter(un.is_valid_bar()).group_by("symbol", maintain_order=True):
            part = part.sort("timestamp")
            self._data[(PERP, symbol)] = {
                "ts": part.select(stamps).to_series().to_numpy(), **{
                    name: part[name].to_numpy().astype(np.float64) for name in ("open", "high", "low", "close", "funding_rate")
                },
            }
        for (symbol,), part in spot.group_by("spot_symbol", maintain_order=True) if "spot_symbol" in spot.columns else ():
            part = part.sort("timestamp")
            self._data[(SPOT, symbol)] = {
                "ts": part.select(stamps).to_series().to_numpy(),
                **{name: part[name].to_numpy().astype(np.float64) for name in ("open", "high", "low", "close")},
            }

    @staticmethod
    def _ms(t: datetime) -> int:
        """带时区的时刻 → 距纪元的毫秒数（按 UTC 算，与本机时区无关）。"""
        if t.tzinfo is None:
            raise ValueError(f"行情查找的时刻必须带时区（一律 UTC），收到 {t!r}")
        return int(t.timestamp() * 1000)

    def _at(self, market: str, symbol: str, t: datetime) -> dict[str, Any] | None:
        data = self._data.get((market, symbol))
        if data is None:
            return None
        stamp = self._ms(t)
        hit = int(np.searchsorted(data["ts"], stamp, side="right")) - 1
        if hit < 0 or data["ts"][hit] != stamp:
            return None
        return {"index": hit, **data}

    def bar(self, market: str, symbol: str, t: datetime) -> tuple[float, float, float, float] | None:
        """``t`` 这一小时的 ``(open, high, low, close)``；缺线返回 ``None``。"""
        found = self._at(market, symbol, t)
        return None if found is None else (float(found["open"][found["index"]]), float(found["high"][found["index"]]),
                                           float(found["low"][found["index"]]), float(found["close"][found["index"]]))

    def funding(self, symbol: str, t: datetime) -> float | None:
        """``t`` 这一小时的资金费率；K 线缺线时没有结算（``None``）。"""
        found = self._at(PERP, symbol, t)
        if found is None:
            return None
        value = float(found["funding_rate"][found["index"]])
        return None if not math.isfinite(value) else value

    def last_close_before(self, market: str, symbol: str, t: datetime) -> float | None:
        """``t`` 之前最后一根有效 K 线的收盘价（降杠杆时缺线合约的定价）。"""
        data = self._data.get((market, symbol))
        if data is None:
            return None
        stamp = self._ms(t)
        hit = int(np.searchsorted(data["ts"], stamp, side="left")) - 1
        return float(data["close"][hit]) if hit >= 0 else None


# --------------------------------------------------------------------------------------
# 账本 A 的成交 → 统一订单流
# --------------------------------------------------------------------------------------
EXIT_KINDS: frozenset[str] = frozenset({"exit", "exit_pool", "stale_close"})


def _side(text: str) -> int:
    if text not in ("buy", "long", "sell", "short"):
        raise ValueError(f"无法识别的方向 {text!r}")
    return 1 if text in ("buy", "long") else -1


def _carry_orders(fills: pl.DataFrame) -> list[Order]:
    """Carry 的逐腿成交（现货多头腿 / 永续空头腿）：减半、基差或停牌紧急平仓、按非开盘价成交的缺线腿都是紧急单。"""
    orders: list[Order] = []
    for row in fills.iter_rows(named=True):
        action, reason, priced_by = row["action"], row["reason"], row["priced_by"]
        market = row["leg"]
        symbol = row["spot_symbol"] if market == SPOT else row["perp_symbol"]
        emergency = action == cb.HALVE or reason in (cb.EXIT_BASIS, cb.EXIT_STALE) or priced_by != "open"
        orders.append(Order(
            time=row["time"], leg="carry", market=market, symbol=symbol, side=_side(row["side"]), qty=float(row["qty"]),
            price=float(row["price"]), kind=action if action != cb.CLOSE else f"{cb.CLOSE}:{reason}", emergency=emergency,
            rank=2 if action == cb.OPEN else 0 if action == cb.HALVE else 1,
        ))
    return orders


def _ai_orders(fills: pl.DataFrame) -> list[Order]:
    """AI 腿的逐笔成交（净数量口径：反手是一笔成交）。缺线强平、主动降杠杆、按最后有效收盘价成交的都是紧急单。"""
    orders: list[Order] = []
    for row in fills.iter_rows(named=True):
        qty, kind = float(row["qty_delta"]), row["kind"]
        if qty == 0.0:
            continue
        orders.append(Order(
            time=row["time"], leg="ai", market=PERP, symbol=row["symbol"], side=1 if qty > 0.0 else -1, qty=abs(qty),
            price=float(row["price"]), kind=kind, emergency=kind in (STALE, DELEVERAGE) or row["priced_by"] != "open",
            rank=0 if kind == DELEVERAGE else 1 if kind in EXIT_KINDS else 2,
        ))
    return orders


def position_cuts(trades: pl.DataFrame, events: Sequence[dict[str, Any]]) -> dict[tuple[str, Any], list[tuple[datetime, float]]]:
    """CTA / OI_Rev 每段持仓经历的降杠杆切割：``{(合约, 入场时刻): [(时刻, 切掉的数量), ...]}``（只做算术，不查行情）。

    每次降杠杆对当时仍持有的每一段仓位按同一系数等比切；降杠杆发生在开盘的第一步，所以这一小时才开仓的仓位不在内、此前已平掉的不在内。
    """
    if not trades.height:
        return {}
    positions = {(row["symbol"], row["entry_time"]): row for row in trades.iter_rows(named=True)}
    left = {key: float(row["qty"]) for key, row in positions.items()}
    cuts: dict[tuple[str, Any], list[tuple[datetime, float]]] = defaultdict(list)
    for event in sorted(events, key=lambda item: item["time"]):
        moment, factor = event["time"], float(event["factor"])
        for key, row in positions.items():
            if not row["entry_time"] < moment <= row["exit_time"] or left[key] <= 0.0:
                continue
            cut = left[key] * (1.0 - factor)
            left[key] -= cut
            cuts[key].append((moment, cut))
    return dict(cuts)


def _position_orders(
    leg: str, trades: pl.DataFrame, urgent: frozenset[str], events: Sequence[dict[str, Any]], bars: Bars, *, fee: float, fee_taker: float
) -> list[Order]:
    """CTA / OI_Rev：由「一段持仓一笔成交」的持仓表重建逐笔成交——开仓一笔、平仓一笔，中间的每一次主动降杠杆各一笔。

    每段持仓重建出的价格损益与费用都要与引擎自己记的 ``price_pnl`` / ``fee_exit`` 对账（容差 :data:`RECON_TOL`），对不上即报错。
    """
    if not trades.height:
        return []
    if "partial_tp_hit" in trades.columns and bool(trades["partial_tp_hit"].any()):
        raise NotImplementedError("分批止盈的持仓不在模拟盘的支持范围内（Q1_GUARD 未开启分批止盈）")
    positions = {(row["symbol"], row["entry_time"]): row for row in trades.iter_rows(named=True)}
    left = {key: float(row["qty"]) for key, row in positions.items()}
    cut_pnl, cut_fee = defaultdict(float), defaultdict(float)
    orders: list[Order] = []
    cuts = position_cuts(trades, events)
    for key, row in positions.items():
        sign = _side(row["side"])
        for moment, cut in cuts.get(key, []):
            left[key] -= cut
            bar = bars.bar(PERP, row["symbol"], moment)
            price = bar[0] if bar is not None else bars.last_close_before(PERP, row["symbol"], moment)
            if price is None:
                raise RuntimeError(f"{leg} 降杠杆时找不到 {row['symbol']} 在 {moment.isoformat()} 的可用价格")
            cut_pnl[key] += sign * cut * (price - float(row["entry_price"]))
            cut_fee[key] += cut * price * fee_taker
            orders.append(Order(moment, leg, PERP, row["symbol"], -sign, cut, price, DELEVERAGE, True, 0))
    for key, row in positions.items():
        sign, reason = _side(row["side"]), str(row["exit_reason"])
        # 未平仓的持仓段：引擎把 price_pnl 记成剩余数量按最新价的浮动损益（exit_price / exit_time 是末根 K 线的收盘价与其右端），fee_exit 为 0
        exit_pnl = sign * left[key] * (float(row["exit_price"]) - float(row["entry_price"]))
        exit_fee = 0.0 if row["is_open"] or left[key] <= 0.0 else left[key] * float(row["exit_price"]) * (fee_taker if reason in urgent else fee)
        gap_pnl, gap_fee = cut_pnl[key] + exit_pnl - float(row["price_pnl"]), cut_fee[key] + exit_fee - float(row["fee_exit"])
        if abs(gap_pnl) > RECON_TOL or abs(gap_fee) > RECON_TOL:
            raise RuntimeError(
                f"{leg} 腿 {row['symbol']}（{row['entry_time'].isoformat()}）的订单流对不上引擎记录：损益差 {gap_pnl:.3e}、费用差 {gap_fee:.3e}；"
                f"重建 开仓 {float(row['qty']):.6f}@{float(row['entry_price']):.6f}、剩余 {left[key]:.6f}、切割损益 {cut_pnl[key]:.6e} / 费用 {cut_fee[key]:.6e}、"
                f"了结损益 {exit_pnl:.6e} / 费用 {exit_fee:.6e}；引擎 {row}"
            )
        if not row["is_open"] and left[key] > 0.0:
            orders.append(Order(row["exit_time"], leg, PERP, row["symbol"], -sign, left[key], float(row["exit_price"]), reason, reason in urgent, 1))
        orders.append(Order(row["entry_time"], leg, PERP, row["symbol"], sign, float(row["qty"]), float(row["entry_price"]), "open", False, 2))
    return orders


def order_stream(result: Any, markets: qd.Markets) -> list[Order]:
    """账本 A（一遍 :class:`src.joint.quad_pillar.QuadResult`）的四条腿成交 → 按小时、先减后加排好序的统一订单流。"""
    bars = Bars(markets.perp, markets.spot)
    events = list(((result.deleverage or {}).get("events")) or [])
    orders = _carry_orders(result.carry_result.fills)
    if result.ai_result is not None:
        orders += _ai_orders(result.ai_result.fills)
    if result.cta_result is not None:
        orders += _position_orders(
            "cta", result.cta_result.trades, cta.URGENT_EXITS, events, bars, fee=result.cta_cost, fee_taker=result.cta_fee_taker
        )
    if result.oi_result is not None:
        orders += _position_orders(
            "oi", result.oi_result.trades, ob.URGENT_EXITS, events, bars, fee=result.oi_cost, fee_taker=result.oi_fee_taker
        )
    return sorted(orders, key=lambda order: (order.time, order.rank, order.leg, order.market, order.symbol))


# --------------------------------------------------------------------------------------
# 账本 B：分批被动 Maker 模拟
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fees:
    """账本 B 的费率：被动 Maker 成交与 Taker（未成交兜底、紧急单）各两个市场的单边费率。"""

    perp_taker: float
    spot_taker: float
    perp_maker: float
    spot_maker: float

    def rate(self, market: str, *, maker: bool) -> float:
        if maker:
            return self.perp_maker if market == PERP else self.spot_maker
        return self.perp_taker if market == PERP else self.spot_taker


@dataclass(frozen=True)
class Guard:
    """与账本 A 相同的盘后保证金警戒：保证金率低于下限或盘后杠杆超过触发线即降杠杆。"""

    trigger_leverage: float = 2.50
    target_leverage: float = 2.00
    margin_ratio_floor: float = 0.30


@dataclass
class _Book:
    """一本持仓簿（腿 × 市场 × 合约）的净数量与平均成本；平均成本口径与各引擎的成交入账相同。"""

    qty: float = 0.0
    avg: float = 0.0
    last: float = math.nan
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0

    def apply(self, price: float, target: float) -> float:
        old, new = self.qty, target
        realized = 0.0
        if old == 0.0 or old * new > 0.0 and abs(new) >= abs(old):  # 建仓或加仓：平均成本按数量加权，不了结任何仓位
            self.avg = price if old == 0.0 else (self.avg * old + price * (new - old)) / new
        elif old * new > 0.0:  # 减仓：只了结减掉的那一部分
            realized = (price - self.avg) * (old - new)
        else:  # 平仓或反手：旧仓位全部了结，反手的剩余部分以成交价重新建仓
            realized = (price - self.avg) * old
            self.avg = price
        self.qty = new
        if new == 0.0:
            self.avg = 0.0
        return realized


Limit = Callable[[Order], "tuple[float, str] | None"]  # (挂单价, 来源) 或 None（回落到账本 A 的成交价 = 该小时开盘价）
SHADOW_LEDGER: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "equity": pl.Float64, "cash": pl.Float64, "spot_mv": pl.Float64, "perp_upnl": pl.Float64,
    "perp_gross_notional": pl.Float64, "futures_equity": pl.Float64, "margin_ratio": pl.Float64, "leverage": pl.Float64,
    "cta_upnl": pl.Float64, "cta_gross": pl.Float64, "carry_upnl": pl.Float64, "carry_perp_gross": pl.Float64, "carry_spot_mv": pl.Float64,
    "oi_upnl": pl.Float64, "oi_gross": pl.Float64, "ai_upnl": pl.Float64, "ai_gross": pl.Float64,
    "n_long": pl.UInt32, "n_short": pl.UInt32,
    # 以下各列是该小时内的流量（不是累计值）
    "realized_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "traded": pl.Float64, "chase_cost": pl.Float64,
    "n_orders": pl.UInt32, "n_maker": pl.UInt32, "n_fallback": pl.UInt32,
}
FILL_COLUMNS: tuple[str, ...] = (
    "time", "leg", "market", "symbol", "side", "qty", "price", "price_a", "notional", "rate", "fee", "how", "kind", "emergency",
)
STAT_KEYS: tuple[str, ...] = (
    "n_orders", "n_maker", "n_fallback", "n_emergency", "n_own_deleverage", "notional_maker", "notional_fallback", "chase_cost",
    "price_effect", "fee_saved", "fallback_fee_effect", "fees_total", "realized", "funding",
)


@dataclass
class Shadow:
    """账本 B 的重放结果：逐小时账本、逐笔成交、汇总统计与期末持仓簿。"""

    ledger: pl.DataFrame
    fills: pl.DataFrame
    stats: dict[str, Any]
    books: dict[BookKey, _Book]


def simulate(
    orders: Sequence[Order], bars: Bars, *, start: datetime, end: datetime, fees: Fees, guard: Guard | None = None,
    initial_equity: float = 1.0, limit: Limit | None = None,
) -> Shadow:
    """重放统一订单流得到账本 B（``[start, end]`` 的 1H 整点网格）。``limit`` 给出实时盘口的挂单价；缺省用账本 A 的成交价。

    每个小时：降杠杆（账本 A 的，或账本 B 自有而账本 A 没有触发的）→ 其余成交（先减后加）→ 资金费结算 → 盯市 → 记一行账本 →
    盘后保证金警戒检查。结束后校验恒等式 ``期末权益 − E0 = Σ(已实现 + 资金费 − 费用) + 期末浮动``（误差不超过 :data:`IDENTITY_TOL`）。
    """
    guard = guard or Guard()
    if initial_equity <= 0 or end < start:
        raise ValueError("initial_equity 必须 > 0 且 end 不早于 start")
    schedule: dict[datetime, list[Order]] = defaultdict(list)
    for order in orders:
        if not start <= order.time <= end:
            raise ValueError(f"订单 {order.leg} {order.symbol} {order.time.isoformat()} 落在回放窗口 [{start.isoformat()}, {end.isoformat()}] 之外")
        schedule[order.time].append(order)
    books: dict[BookKey, _Book] = {}
    opened_at: dict[BookKey, datetime] = {}
    cash = initial_equity
    stats = dict.fromkeys(STAT_KEYS, 0.0)
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    pending: dict[str, Any] | None = None

    def book_of(order_or_key: Any) -> _Book:
        key = order_or_key if isinstance(order_or_key, tuple) else (order_or_key.leg, order_or_key.market, order_or_key.symbol)
        return books.setdefault(key, _Book())

    def fill(book: _Book, key: BookKey, moment: datetime, side: int, qty: float, price: float, rate: float, how: str, flow: dict[str, Any],
             order: Order | None = None) -> None:
        notional = qty * price
        was_flat = book.qty == 0.0
        realized = book.apply(price, book.qty + side * qty)
        fee = notional * rate
        book.last, book.fees = price, book.fees + fee
        book.realized += realized
        if was_flat and book.qty != 0.0:
            opened_at[key] = moment  # 记下建仓小时：Carry 引擎不给本小时开盘才建仓的配对计当小时结算
        cash_change = realized - fee if key[1] == PERP else -(side * notional + fee)  # 现货腿是真实的现金收付
        nonlocal cash
        cash += cash_change
        flow["realized"] += realized
        flow["fees"] += fee
        flow["traded"] += notional
        stats["fees_total"] += fee
        fill_rows.append((moment, *key, side, qty, price, order.price if order else price, notional, rate, fee, how,
                          order.kind if order else "own_deleverage", bool(order.emergency) if order else True))

    moment = start
    while moment <= end:
        flow = {"realized": 0.0, "funding": 0.0, "fees": 0.0, "traded": 0.0, "chase": 0.0, "n_orders": 0, "n_maker": 0, "n_fallback": 0}
        todays = schedule.get(moment, [])
        if pending is not None and not any(order.kind == DELEVERAGE for order in todays):
            # 账本 B 自己触发的降杠杆（账本 A 在同一小时没有降杠杆时才执行：两边数量相同，A 降过就不再重复减）
            stats["n_own_deleverage"] += 1
            for key, book in list(books.items()):
                if key[1] == PERP and book.qty != 0.0:
                    bar = bars.bar(PERP, key[2], moment)
                    fill(book, key, moment, -1 if book.qty > 0.0 else 1, abs(book.qty) * (1.0 - float(pending["factor"])),
                         bar[0] if bar is not None else book.last, fees.rate(PERP, maker=False), "own_deleverage", flow)
        pending = None
        for order in sorted(todays, key=lambda item: item.rank):
            key, book = (order.leg, order.market, order.symbol), book_of(order)
            flow["n_orders"] += 1
            stats["n_orders"] += 1
            if order.emergency:
                stats["n_emergency"] += 1
                fill(book, key, moment, order.side, order.qty, order.price, fees.rate(order.market, maker=False), "taker_emergency", flow, order)
                continue
            bar = bars.bar(order.market, order.symbol, moment)
            if bar is None:
                raise RuntimeError(f"账本 A 在 {moment.isoformat()} 成交了 {order.leg} {order.symbol}，行情里却没有这一小时的 K 线")
            quote = limit(order) if limit is not None else None
            resting = order.price if quote is None else float(quote[0])
            if bar[2] < resting if order.side > 0 else bar[1] > resting:  # 严格穿透才算被动成交，不占等号的便宜
                price, how, maker = resting, "maker" if quote is None else f"maker:{quote[1]}", True
                stats["n_maker"] += 1
                stats["notional_maker"] += order.qty * price
                stats["fee_saved"] += order.qty * price * (fees.rate(order.market, maker=False) - fees.rate(order.market, maker=True))
                flow["n_maker"] += 1
            else:
                price, how, maker = bar[3], "taker_fallback", False
                stats["n_fallback"] += 1
                stats["notional_fallback"] += order.qty * price
                flow["chase"] += order.qty * abs(bar[3] - bar[0])
                # 两账本的权益差核对用：追价单的 Taker 费按收盘价名义计，账本 A 的同一笔按开盘价名义计
                stats["fallback_fee_effect"] += order.qty * (order.price - price) * fees.rate(order.market, maker=False)
                flow["n_fallback"] += 1
            stats["price_effect"] += order.side * order.qty * (order.price - price)
            fill(book, key, moment, order.side, order.qty, price, fees.rate(order.market, maker=maker), how, flow, order)
        stats["chase_cost"] += flow["chase"]
        for key, book in books.items():  # 资金费：结算小时结束时仍持仓的永续仓位（K 线缺线的小时没有结算）
            rate = bars.funding(key[2], moment) if key[1] == PERP and book.qty != 0.0 else None
            if rate and key[0] == "carry" and opened_at.get(key) == moment:
                continue  # Carry 引擎的口径：本小时开盘才建仓的配对不计当小时结算（CTA / OI_Rev / AI 三条腿都计）
            if rate:
                pnl = -book.qty * bars.bar(PERP, key[2], moment)[3] * rate
                book.funding += pnl
                cash += pnl
                flow["funding"] += pnl
        for key, book in books.items():  # 盯市：缺线小时沿用最后有效收盘价
            bar = bars.bar(key[1], key[2], moment)
            if bar is not None:
                book.last = bar[3]
        spot = {key: book for key, book in books.items() if key[1] == SPOT}
        perps = {key: book for key, book in books.items() if key[1] == PERP}
        spot_mv = math.fsum(book.qty * book.last for book in spot.values())
        upnl = {leg: math.fsum(book.qty * (book.last - book.avg) for key, book in perps.items() if key[0] == leg) for leg in ("cta", "carry", "oi", "ai")}
        gross = {leg: math.fsum(abs(book.qty) * book.last for key, book in perps.items() if key[0] == leg) for leg in ("cta", "carry", "oi", "ai")}
        perp_upnl, perp_gross = math.fsum(upnl.values()), math.fsum(gross.values())
        equity, futures = cash + spot_mv + perp_upnl, cash + perp_upnl
        ratio = futures / perp_gross if perp_gross > 0.0 else math.nan
        leverage = perp_gross / futures if futures > 0.0 else math.inf
        rows.append((
            moment, equity, cash, spot_mv, perp_upnl, perp_gross, futures, ratio, leverage,
            upnl["cta"], gross["cta"], upnl["carry"] + math.fsum(b.qty * (b.last - b.avg) for b in spot.values()), gross["carry"], spot_mv,
            upnl["oi"], gross["oi"], upnl["ai"], gross["ai"],
            sum(1 for b in perps.values() if b.qty > 0.0), sum(1 for b in perps.values() if b.qty < 0.0),
            flow["realized"], flow["funding"], flow["fees"], flow["traded"], flow["chase"], flow["n_orders"], flow["n_maker"], flow["n_fallback"],
        ))
        if perp_gross > 0.0 and (ratio < guard.margin_ratio_floor or leverage > guard.trigger_leverage):
            pending = {"factor": min(1.0, guard.target_leverage * futures / perp_gross) if futures > 0.0 else 0.0}
        moment += HOUR
    # ---- 恒等式：期末权益 − E0 = Σ(已实现 + 资金费 − 费用) + 期末浮动 ----
    total = math.fsum(book.realized + book.funding - book.fees for book in books.values())
    floating = perp_upnl + math.fsum(book.qty * (book.last - book.avg) for book in spot.values())
    identity = abs(cash + spot_mv + perp_upnl - initial_equity - total - floating)
    if identity > IDENTITY_TOL * max(1.0, initial_equity):
        raise RuntimeError(f"影子账本的现金 / 保证金 / 权益恒等式不成立：误差 {identity:.3e}")
    stats.update(identity_error=identity, equity_end=cash + spot_mv + perp_upnl, n_open_end=sum(1 for b in books.values() if b.qty != 0.0))
    stats["realized"], stats["funding"] = (math.fsum(book.realized for book in books.values()), math.fsum(book.funding for book in books.values()))
    return Shadow(
        ledger=pl.DataFrame(rows, schema=SHADOW_LEDGER, orient="row"),
        fills=pl.DataFrame(fill_rows, schema={name: dtype for name, dtype in zip(FILL_COLUMNS, (
            pl.Datetime("ms", "UTC"), pl.String, pl.String, pl.String, pl.Int8, pl.Float64, pl.Float64, pl.Float64, pl.Float64, pl.Float64,
            pl.Float64, pl.String, pl.String, pl.Boolean,
        ), strict=True)}, orient="row"),
        stats=stats, books=books,
    )


def fees_from(cost: Any) -> Fees:
    """从联合配置解析出的成本参数取账本 B 的四个费率：Taker = 基准档（现货 = 永续 × 现货倍数），Maker = 小资金专项档。"""
    base = cost.at(cost.fee_perp_one_way)
    maker_cost = cost.maker_cost or base
    return Fees(
        perp_taker=base.perp_taker_one_way, spot_taker=base.spot_taker_one_way, perp_maker=maker_cost.fee_perp_one_way, spot_maker=maker_cost.spot_one_way
    )


__all__ = ["Bars", "Fees", "Guard", "Order", "Shadow", "fees_from", "order_stream", "position_cuts", "simulate"]
