"""【实验层 · 阶段四】逐小时事件驱动回测引擎（docs/PHASE4_CTA_SPEC.md 第 3 节）。

账本模型（现金 + 持仓浮盈的绝对金额账本，初始权益 ``E0 = 1.0``，单位即初始净值）
------------------------------------------------------------------------------
* 开仓：``notional = w * E_dec``（``E_dec`` 是决策时点的权益，同一批开仓共用），``qty = notional / exec_price``，
  开仓费 ``notional * fee_one_way`` 立即从现金里扣除；逐笔记录里的 ``equity_at_entry`` 就是定仓用的决策时点权益
  ``E_dec``（不是成交瞬间的权益——同一批里排在前面的开平仓会改变现金），所以 ``notional == weight * equity_at_entry``；
* 平仓：``price_pnl = side * qty * (exec_price - entry_price)`` 入现金，另扣平仓费 ``qty * exec_price * fee_one_way``；
* 资金费：结算小时结束时仍持仓，则 ``funding_pnl = -side * qty * close_t * funding_rate_t``
  （正费率下多头付息、空头收息）。与裁判层的持仓期口径一致：在 ``t`` 开盘建仓的仓位承担 ``t`` 那根 K 线上的结算，
  在 ``t`` 开盘平仓的仓位不承担；
* 权益：``E_t = cash + sum(side * qty * (last_price - entry_price))``，逐小时按 ``close`` 盯市；
  持仓合约某小时没有有效 K 线时沿用最后有效 ``close``。

每个小时 ``t``（1H 柱 ``[t, t+1h)``）内的事件顺序
------------------------------------------------
0. **4H 决策点**（``t`` 是 4H 边界时）：只对恰在此刻闭合的 4H 柱做决策（缺线被跳过的柱不触发任何决策）
   (a) 持仓：更新入场以来极值，吊灯止损线只朝有利方向移动；趋势衰减（``S_t`` 穿过 0）→ 排队主动平仓；
   (b) 空仓且在当月币池内：突破与动量同向 → 生成开仓指令，按当月 ADV 降序分配剩余杠杆额度；
1. **开盘事件**：先成交排队的主动平仓，再成交新开仓，均按该小时 1H ``open`` 成交并扣单边费用。
   该小时没有有效 K 线时委托顺延到之后第一根有效 1H K 线的 ``open``；开仓指令若到下一个 4H 决策点仍未成交则作废
   （跳过开仓，等下一根闭合柱重新判定），平仓委托一直保留到成交；
2. **盘中止损**：持多 ``low <= P_stop`` 按 ``min(open, P_stop)`` 平仓，持空 ``high >= P_stop`` 按 ``max(open, P_stop)``
   平仓（跳空时按更差的开盘价成交）；刚在本小时开盘建仓的仓位同样适用；
3. **资金费结算**（本小时结束时仍持仓的合约）；
4. **盯市与缺线保护**：连续 ``stale_hours``（24）小时没有有效 K 线 → 按最后有效 ``close`` 强制平仓并扣 ``fee_one_way``，
   ``exit_reason = "delisted_or_stale"``。

杠杆上限 ``max_gross_leverage`` 约束的是**决策时点的分配**：已有持仓按最后有效 ``close`` 计的名义 / 权益，加上本批新开仓
权重，合计不超过上限。持仓不随行情再平衡，两次决策之间盯市名义杠杆会随价格漂移（引擎另报 ``max_mtm_gross_leverage``）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .signals import is_valid_bar

LONG, SHORT = "long", "short"
EXIT_STOP, EXIT_DECAY, EXIT_STALE, EXIT_OPEN = "stop", "trend_decay", "delisted_or_stale", "open"
EXIT_REASONS: tuple[str, ...] = (EXIT_STOP, EXIT_DECAY, EXIT_STALE, EXIT_OPEN)
HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")

TRADE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "side": pl.String,
    "signal_time": TS,  # 产生开仓指令的 4H 柱闭合时刻
    "entry_time": TS,
    "entry_price": pl.Float64,
    "exit_time": TS,  # 未平仓时为窗口末尾
    "exit_price": pl.Float64,
    "qty": pl.Float64,
    "notional": pl.Float64,  # = weight * equity_at_entry（决策时点权益 E_dec）
    "weight": pl.Float64,
    "equity_at_entry": pl.Float64,  # 定仓用的决策时点权益 E_dec（4H 决策点的权益，同一批开仓共用）
    "crowd_mult": pl.Float64,
    "adv_rank": pl.Int64,
    "atr_signal": pl.Float64,
    "atr_frac": pl.Float64,
    "stop_initial": pl.Float64,
    "stop_final": pl.Float64,
    "extreme_final": pl.Float64,
    "holding_hours": pl.Float64,
    "exit_reason": pl.String,
    "is_open": pl.Boolean,
    "price_pnl": pl.Float64,
    "fee_open": pl.Float64,
    "fee_exit": pl.Float64,
    "funding_pnl": pl.Float64,
    "net_pnl": pl.Float64,
}
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": TS,
    "equity": pl.Float64,
    "cash": pl.Float64,
    "unrealized": pl.Float64,
    "gross_notional": pl.Float64,
    "gross_leverage": pl.Float64,
    "n_long": pl.UInt32,
    "n_short": pl.UInt32,
    # 以下四列是该小时内的流量（不是累计值）
    "realized_pnl": pl.Float64,
    "fees": pl.Float64,
    "funding_pnl": pl.Float64,
    "traded_notional": pl.Float64,
}
STOP_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "side": pl.String,
    "time": TS,
    "stop": pl.Float64,
    "extreme": pl.Float64,
    "atr": pl.Float64,
}
_PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate",
    "max_drawdown_hourly", "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
)
_NO_EXPOSURE: dict[str, Any] = {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleParams:
    """交易规则（docs/PHASE4_CTA_SPEC.md 2.3）。"""

    allow_short: bool = True
    k_atr: float = 3.0
    funding_crowd_guard: bool = False
    crowd_long_threshold: float = 0.0005
    crowd_short_threshold: float = -0.0003
    crowd_multiplier: float = 0.5

    def __post_init__(self) -> None:
        if self.k_atr <= 0:
            raise ValueError("k_atr 必须 > 0")
        if self.crowd_long_threshold <= 0 or self.crowd_short_threshold >= 0:
            raise ValueError("crowd_long_threshold 必须 > 0，crowd_short_threshold 必须 < 0")
        if not 0.0 < self.crowd_multiplier <= 1.0:
            raise ValueError("crowd_multiplier 必须在 (0, 1] 内")


@dataclass(frozen=True)
class SizingParams:
    """ATR 等风险定仓与杠杆约束（docs/PHASE4_CTA_SPEC.md 3.1）。"""

    risk_per_trade: float = 0.008
    max_coin_weight: float = 0.25
    max_gross_leverage: float = 1.5
    min_alloc_weight: float = 0.05

    def __post_init__(self) -> None:
        if self.risk_per_trade <= 0 or self.max_coin_weight <= 0:
            raise ValueError("risk_per_trade 与 max_coin_weight 必须 > 0")
        if self.max_gross_leverage <= 0 or not 0 < self.min_alloc_weight <= self.max_gross_leverage:
            raise ValueError("需要 max_gross_leverage > 0 且 0 < min_alloc_weight <= max_gross_leverage")


@dataclass(frozen=True)
class EngineParams:
    stale_hours: int = 24
    initial_equity: float = 1.0
    btc_symbol: str = "BTC/USDT:USDT"
    periods_per_year: int = 365

    def __post_init__(self) -> None:
        if self.stale_hours < 1:
            raise ValueError("stale_hours 必须 >= 1")
        if self.initial_equity <= 0:
            raise ValueError("initial_equity 必须 > 0")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year 必须 >= 1")


# --------------------------------------------------------------------------------------
# 1H K 线的稠密数组
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HourlyBars:
    """逐合约 1H K 线的稠密数组 ``[合约, 小时]``（从 ``start`` 起每小时一格）；缺失或无效的 K 线为 NaN。"""

    symbols: tuple[str, ...]
    start: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    funding: np.ndarray

    @property
    def symbol_index(self) -> dict[str, int]:
        return {symbol: j for j, symbol in enumerate(self.symbols)}

    @property
    def n_hours(self) -> int:
        return int(self.close.shape[1])

    @property
    def end(self) -> datetime:
        return self.start + timedelta(hours=self.n_hours - 1)

    @property
    def timestamps(self) -> pl.Series:
        """逐小时时间戳（1H K 线开盘时间）。"""
        return pl.Series(
            "timestamp",
            [self.start + timedelta(hours=i) for i in range(self.n_hours)],
            dtype=TS,
        )


def _whole_hour(ts: datetime, name: str) -> None:
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{name} 必须是 UTC 整点: {ts}")


def build_hourly_bars(
    panel: pl.DataFrame, symbols: list[str] | tuple[str, ...], start: datetime, end: datetime
) -> HourlyBars:
    """把 ``[start, end]``（含两端，UTC 整点）内 ``symbols`` 的有效 1H K 线铺成稠密数组；``symbols`` 的顺序即数组行序。"""
    _whole_hour(start, "start")
    _whole_hour(end, "end")
    if end < start:
        raise ValueError(f"end ({end}) 不能早于 start ({start})")
    index = {symbol: j for j, symbol in enumerate(symbols)}
    if len(index) != len(symbols):
        raise ValueError("symbols 不能重复")
    n_hours = int((end - start) / HOUR) + 1
    arrays = {name: np.full((len(symbols), n_hours), np.nan) for name in ("open", "high", "low", "close", "funding")}
    rows = panel.filter(
        pl.col("symbol").is_in(list(symbols)) & is_valid_bar() & (pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)
    ).select(
        "symbol",
        ((pl.col("timestamp") - pl.lit(start)).dt.total_hours()).cast(pl.Int64).alias("_hour"),
        "open",
        "high",
        "low",
        "close",
        "funding_rate",
    )
    if rows.height:
        if rows.select(pl.struct("symbol", "_hour").n_unique()).item() != rows.height:
            raise ValueError("面板里存在重复的 (symbol, timestamp) 行")
        j = rows["symbol"].replace_strict(index, default=None, return_dtype=pl.Int64).to_numpy()
        hour = rows["_hour"].to_numpy()
        for name, column in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("funding", "funding_rate")):
            arrays[name][j, hour] = rows[column].fill_null(float("nan")).to_numpy()
    return HourlyBars(tuple(symbols), start, arrays["open"], arrays["high"], arrays["low"], arrays["close"], arrays["funding"])


def btc_daily_returns(panel: pl.DataFrame, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
    """``[start, end]`` 内参照合约的日收益 ``(date, btc_ret)``：每个 UTC 自然日最后一根有效 1H K 线的 ``close`` 对前一日。

    首日的前值取 ``start`` 前一天的日收盘，所以首日也有收益。
    """
    day = pl.col("timestamp").dt.date()
    daily_close = (
        panel.filter(
            (pl.col("symbol") == symbol) & is_valid_bar()
            & (pl.col("timestamp") >= start - timedelta(days=1)) & (pl.col("timestamp") <= end)
        )
        .sort("timestamp")
        .group_by(day.alias("date"))
        .agg(pl.col("close").last())
        .sort("date")
        .with_columns(btc_ret=pl.col("close") / pl.col("close").shift(1) - 1.0)
    )
    return daily_close.filter(pl.col("date") >= start.date()).select("date", "btc_ret")


# --------------------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------------------
@dataclass
class _Position:
    symbol: str
    side: int
    qty: float
    entry_price: float
    entry_time: datetime
    signal_time: datetime
    notional: float
    weight: float
    equity_at_entry: float
    crowd_mult: float
    adv_rank: int
    atr_signal: float
    atr_frac: float
    stop_initial: float
    stop: float
    extreme: float
    last_price: float
    fee_open: float
    funding_pnl: float = 0.0
    stale_hours: int = 0


@dataclass(frozen=True)
class _Order:
    symbol: str
    side: int
    notional: float
    weight: float
    decision_equity: float  # 定仓用的决策时点权益 E_dec（notional = weight * decision_equity）
    atr: float
    atr_frac: float
    crowd_mult: float
    adv_rank: int
    signal_time: datetime
    expire_time: datetime


@dataclass
class _SymbolSignals:
    """某合约保留下来的 4H 柱（只含在窗口起点及之后闭合的）；``k`` 指向第一根闭合时刻不早于当前决策点的柱。"""

    close_hour: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    score: np.ndarray
    donchian_high: np.ndarray
    donchian_low: np.ndarray
    atr: np.ndarray
    funding_last: np.ndarray
    k: int = 0


@dataclass(frozen=True)
class EngineResult:
    fee: float
    start: datetime
    end: datetime
    initial_equity: float
    timestamps: pl.Series  # 逐小时时间戳（Datetime(ms, UTC)）
    equity: np.ndarray  # 逐小时权益（各小时收盘后）
    ledger: pl.DataFrame
    trades: pl.DataFrame
    stops: pl.DataFrame
    max_alloc_gross_leverage: float  # 有新开仓的决策时点“已有持仓 + 本批新开仓”的名义杠杆最大值（<= max_gross_leverage；无开仓时为 0）
    max_mtm_gross_leverage: float  # 逐小时盯市名义杠杆的最大值（不随行情再平衡，会漂移）
    n_expired_opens: int  # 到下一个决策点仍未成交而作废的开仓指令数

    @property
    def dates(self) -> pl.Series:
        return self.timestamps.dt.date()


def _index_signals(signals: pl.DataFrame, bars: HourlyBars) -> dict[str, _SymbolSignals]:
    out: dict[str, _SymbolSignals] = {}
    if signals.height == 0:
        return out
    frame = signals.filter(
        pl.col("symbol").is_in(list(bars.symbols)) & (pl.col("close_time") >= bars.start)
    ).with_columns(((pl.col("close_time") - pl.lit(bars.start)).dt.total_hours()).cast(pl.Int64).alias("_hour"))
    names = ("high", "low", "close", "score", "donchian_high", "donchian_low", "atr", "funding_last")
    for (symbol,), part in frame.sort("_hour").group_by("symbol", maintain_order=True):
        columns = [part[name].fill_null(float("nan")).to_numpy().astype(float) for name in names]
        out[symbol] = _SymbolSignals(part["_hour"].to_numpy(), *columns)
    return out


def _side_name(side: int) -> str:
    return LONG if side == 1 else SHORT


class _Runner:
    def __init__(
        self,
        bars: HourlyBars,
        signals: pl.DataFrame,
        pools: dict[datetime, list[str]],
        rules: RuleParams,
        sizing: SizingParams,
        engine: EngineParams,
        fee: float,
        bar_hours: int,
        entry_score: float,
        exit_score: float,
    ) -> None:
        if fee < 0:
            raise ValueError("fee 必须 >= 0")
        if bar_hours < 1 or 24 % bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时")
        self.bars, self.rules, self.sizing, self.engine, self.fee = bars, rules, sizing, engine, fee
        self.bar_hours, self.entry_score, self.exit_score = bar_hours, entry_score, exit_score
        self.index = bars.symbol_index
        self.sig = _index_signals(signals, bars)
        self.month_stamps = sorted(pools)
        self.pools = pools
        self.current_pool: list[str] = []
        self.cash = engine.initial_equity
        self.positions: dict[str, _Position] = {}
        self.pending_exits: list[str] = []
        self.pending_opens: list[_Order] = []
        self.ledger_rows: list[tuple] = []
        self.trade_rows: list[tuple] = []
        self.stop_rows: list[tuple] = []
        self.max_alloc_gross = 0.0
        self.n_expired = 0
        # 本小时的资金流（逐小时账本用）
        self.flow_realized = 0.0
        self.flow_fees = 0.0
        self.flow_funding = 0.0
        self.flow_traded = 0.0

    # ---- 权益与名义 ----
    def unrealized(self) -> float:
        return sum(p.side * p.qty * (p.last_price - p.entry_price) for p in self.positions.values())

    def equity(self) -> float:
        return self.cash + self.unrealized()

    def gross_notional(self) -> float:
        return sum(abs(p.qty) * p.last_price for p in self.positions.values())

    # ---- 成交 ----
    def open_position(self, order: _Order, t: datetime, price: float) -> None:
        fee = order.notional * self.fee
        stop = price - self.rules.k_atr * order.atr if order.side == 1 else price + self.rules.k_atr * order.atr
        self.cash -= fee
        self.flow_fees += fee
        self.flow_traded += order.notional
        self.positions[order.symbol] = _Position(
            symbol=order.symbol, side=order.side, qty=order.notional / price, entry_price=price, entry_time=t,
            signal_time=order.signal_time, notional=order.notional, weight=order.weight,
            equity_at_entry=order.decision_equity,
            crowd_mult=order.crowd_mult, adv_rank=order.adv_rank, atr_signal=order.atr, atr_frac=order.atr_frac,
            stop_initial=stop, stop=stop, extreme=price, last_price=price, fee_open=fee,
        )
        self.stop_rows.append((order.symbol, _side_name(order.side), t, stop, price, order.atr))

    def close_position(self, pos: _Position, t: datetime, price: float, reason: str) -> None:
        price_pnl = pos.side * pos.qty * (price - pos.entry_price)
        fee = pos.qty * price * self.fee
        self.cash += price_pnl - fee
        self.flow_realized += price_pnl
        self.flow_fees += fee
        self.flow_traded += pos.qty * price
        del self.positions[pos.symbol]
        self.pending_exits = [symbol for symbol in self.pending_exits if symbol != pos.symbol]
        self.trade_rows.append((
            pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.entry_price, t, price, pos.qty,
            pos.notional, pos.weight, pos.equity_at_entry, pos.crowd_mult, pos.adv_rank, pos.atr_signal, pos.atr_frac,
            pos.stop_initial, pos.stop, pos.extreme, (t - pos.entry_time) / HOUR, reason, False, price_pnl,
            pos.fee_open, fee, pos.funding_pnl, price_pnl - pos.fee_open - fee + pos.funding_pnl,
        ))

    # ---- 4H 决策点 ----
    def _bar_closing_now(self, symbol: str, i: int) -> int | None:
        """合约恰在时刻 ``i`` 闭合的 4H 柱的下标；没有则返回 None。"""
        sg = self.sig[symbol]
        while sg.k < sg.close_hour.size and sg.close_hour[sg.k] < i:
            sg.k += 1
        if sg.k < sg.close_hour.size and sg.close_hour[sg.k] == i:
            return sg.k
        return None

    def _manage_positions(self, t: datetime, i: int) -> None:
        """(a) 持仓合约的新闭合柱：更新极值与吊灯止损线；趋势衰减 → 排队主动平仓。"""
        rules = self.rules
        for symbol in list(self.positions):
            pos = self.positions[symbol]
            if symbol not in self.sig:
                continue
            b = self._bar_closing_now(symbol, i)
            if b is None:
                continue
            sg = self.sig[symbol]
            pos.extreme = max(pos.extreme, sg.high[b]) if pos.side == 1 else min(pos.extreme, sg.low[b])
            atr = sg.atr[b]
            if atr == atr and atr > 0:  # ATR 缺失时只更新极值，止损线保持不动
                candidate = pos.extreme - rules.k_atr * atr if pos.side == 1 else pos.extreme + rules.k_atr * atr
                pos.stop = max(pos.stop, candidate) if pos.side == 1 else min(pos.stop, candidate)
            self.stop_rows.append((symbol, _side_name(pos.side), t, pos.stop, pos.extreme, atr))
            score = sg.score[b]
            decay = score == score and (score < self.exit_score if pos.side == 1 else score > self.exit_score)
            if decay and symbol not in self.pending_exits:
                self.pending_exits.append(symbol)
            elif not decay and symbol in self.pending_exits:
                self.pending_exits.remove(symbol)

    def _size_entries(self, t: datetime, i: int) -> None:
        """(b) 空仓且在当月币池内的合约：新闭合柱上的开仓信号，按 ADV 降序分配剩余杠杆。"""
        rules, sizing = self.rules, self.sizing
        equity = self.equity()
        if not self.current_pool or equity <= 0:
            return
        gross = self.gross_notional() / equity
        allocated = 0.0
        for rank, symbol in enumerate(self.current_pool, start=1):
            if symbol in self.positions or symbol not in self.sig:
                continue
            b = self._bar_closing_now(symbol, i)
            if b is None:
                continue
            sg = self.sig[symbol]
            close, score, atr = sg.close[b], sg.score[b], sg.atr[b]
            if not (close > 0 and score == score and atr == atr and atr > 0):
                continue
            crowd = 1.0
            funding = sg.funding_last[b]
            if close > sg.donchian_high[b] and score > self.entry_score:
                side = 1
                if rules.funding_crowd_guard and funding == funding and funding > rules.crowd_long_threshold:
                    crowd = rules.crowd_multiplier
            elif rules.allow_short and close < sg.donchian_low[b] and score < -self.entry_score:
                side = -1
                if rules.funding_crowd_guard and funding == funding and funding < rules.crowd_short_threshold:
                    crowd = rules.crowd_multiplier
            else:
                continue
            atr_frac = atr / close
            target = min(sizing.risk_per_trade / (rules.k_atr * atr_frac) * crowd, sizing.max_coin_weight)
            avail = sizing.max_gross_leverage - gross - allocated
            if avail < sizing.min_alloc_weight:
                continue
            weight = min(target, avail)
            allocated += weight
            self.pending_opens.append(
                _Order(
                    symbol=symbol, side=side, notional=weight * equity, weight=weight, decision_equity=equity,
                    atr=atr, atr_frac=atr_frac,
                    crowd_mult=crowd, adv_rank=rank, signal_time=t, expire_time=t + timedelta(hours=self.bar_hours),
                )
            )
        if allocated > 0:  # 只记确有新开仓的决策点：已有持仓 + 本批新开仓的名义杠杆，受 max_gross_leverage 约束
            self.max_alloc_gross = max(self.max_alloc_gross, gross + allocated)

    def decide(self, t: datetime, i: int) -> None:
        kept = [order for order in self.pending_opens if order.expire_time > t]
        self.n_expired += len(self.pending_opens) - len(kept)
        self.pending_opens = kept
        self._manage_positions(t, i)
        self._size_entries(t, i)

    # ---- 主循环 ----
    def run(self) -> EngineResult:
        bars, index = self.bars, self.index
        open_, high, low, close, funding = bars.open, bars.high, bars.low, bars.close, bars.funding
        valid = ~np.isnan(close)
        pool_ptr = 0
        for i in range(bars.n_hours):
            t = bars.start + timedelta(hours=i)
            self.flow_realized = self.flow_fees = self.flow_funding = self.flow_traded = 0.0
            while pool_ptr < len(self.month_stamps) and self.month_stamps[pool_ptr] <= t:
                self.current_pool = self.pools[self.month_stamps[pool_ptr]]
                pool_ptr += 1
            # 0) 4H 决策点
            if t.hour % self.bar_hours == 0:
                self.decide(t, i)
            # 1) 开盘事件：先主动平仓，再新开仓
            for symbol in list(self.pending_exits):
                j = index[symbol]
                if valid[j, i]:
                    self.close_position(self.positions[symbol], t, open_[j, i], EXIT_DECAY)
            for order in list(self.pending_opens):
                j = index[order.symbol]
                if valid[j, i]:
                    self.open_position(order, t, open_[j, i])
                    self.pending_opens.remove(order)
            # 2) 盘中止损（跳空时按更差的开盘价成交）
            for symbol in list(self.positions):
                pos = self.positions[symbol]
                j = index[symbol]
                if not valid[j, i]:
                    continue
                if pos.side == 1 and low[j, i] <= pos.stop:
                    self.close_position(pos, t, min(open_[j, i], pos.stop), EXIT_STOP)
                elif pos.side == -1 and high[j, i] >= pos.stop:
                    self.close_position(pos, t, max(open_[j, i], pos.stop), EXIT_STOP)
            # 3) 资金费结算
            for pos in self.positions.values():
                f = funding[index[pos.symbol], i]
                if f == f and f != 0.0:
                    pnl = -pos.side * pos.qty * close[index[pos.symbol], i] * f
                    pos.funding_pnl += pnl
                    self.cash += pnl
                    self.flow_funding += pnl
            # 4) 盯市与缺线保护
            for symbol in list(self.positions):
                pos = self.positions[symbol]
                j = index[symbol]
                if valid[j, i]:
                    pos.last_price = close[j, i]
                    pos.stale_hours = 0
                else:
                    pos.stale_hours += 1
                if pos.stale_hours >= self.engine.stale_hours:
                    self.close_position(pos, t, pos.last_price, EXIT_STALE)
            equity, gross = self.equity(), self.gross_notional()
            self.ledger_rows.append((
                t, equity, self.cash, equity - self.cash, gross, gross / equity if equity > 0 else float("nan"),
                sum(1 for p in self.positions.values() if p.side == 1),
                sum(1 for p in self.positions.values() if p.side == -1),
                self.flow_realized, self.flow_fees, self.flow_funding, self.flow_traded,
            ))
        # 窗口结束时仍未平仓：按最后有效 close 入表（is_open），不计平仓费
        end_time = bars.end + HOUR
        for pos in self.positions.values():
            price_pnl = pos.side * pos.qty * (pos.last_price - pos.entry_price)
            self.trade_rows.append((
                pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.entry_price, end_time, pos.last_price,
                pos.qty, pos.notional, pos.weight, pos.equity_at_entry, pos.crowd_mult, pos.adv_rank, pos.atr_signal,
                pos.atr_frac, pos.stop_initial, pos.stop, pos.extreme, (end_time - pos.entry_time) / HOUR, EXIT_OPEN, True,
                price_pnl, pos.fee_open, 0.0, pos.funding_pnl, price_pnl - pos.fee_open + pos.funding_pnl,
            ))
        ledger = pl.DataFrame(self.ledger_rows, schema=LEDGER_SCHEMA, orient="row")
        leverage = ledger["gross_leverage"].to_numpy() if ledger.height else np.array([], dtype=float)
        finite = leverage[np.isfinite(leverage)]
        return EngineResult(
            fee=self.fee, start=bars.start, end=bars.end, initial_equity=self.engine.initial_equity,
            timestamps=ledger["timestamp"] if ledger.height else bars.timestamps,
            equity=ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, self.engine.initial_equity),
            ledger=ledger,
            trades=pl.DataFrame(self.trade_rows, schema=TRADE_SCHEMA, orient="row"),
            stops=pl.DataFrame(self.stop_rows, schema=STOP_SCHEMA, orient="row"),
            max_alloc_gross_leverage=self.max_alloc_gross,
            max_mtm_gross_leverage=float(finite.max()) if finite.size else float("nan"),
            n_expired_opens=self.n_expired,
        )


def run_engine(
    bars: HourlyBars,
    signals: pl.DataFrame,
    pools: dict[datetime, list[str]],
    rules: RuleParams,
    sizing: SizingParams,
    engine: EngineParams,
    fee: float,
    *,
    bar_hours: int = 4,
    entry_score: float = 0.25,
    exit_score: float = 0.0,
) -> EngineResult:
    """在 1H 整点网格上逐小时推进的 CTA 回测（事件顺序见模块文档）。

    Args:
        bars: 样本外窗口内各合约的有效 1H K 线（:func:`build_hourly_bars`），须覆盖币池成员与参照合约。
        signals: 4H 信号表（:func:`src.cta.signals.compute_signals`），只用 ``close_time`` 不早于窗口起点的柱。
        pools: ``month_start -> 当月币池成员``（按 ADV 降序；:func:`src.cta.universe.pool_members`）。
        rules / sizing / engine: 交易规则、仓位定额与引擎参数。
        fee: 单边综合摩擦（手续费 + 滑点）。
        bar_hours: 信号柱长度（决策点间隔）。
        entry_score / exit_score: 开仓动量阈值与趋势衰减平仓阈值（与信号表同一套参数）。
    """
    return _Runner(bars, signals, pools, rules, sizing, engine, fee, bar_hours, entry_score, exit_score).run()


# --------------------------------------------------------------------------------------
# 指标与参照
# --------------------------------------------------------------------------------------
def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[pl.Series, np.ndarray]:
    """日权益序列：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return pl.Series("date", [], dtype=pl.Date), values
    days = timestamps.dt.date()
    is_last = (days != days.shift(-1)).fill_null(True)
    return days.filter(is_last), values[is_last.to_numpy()]


def btc_exposure(portfolio_ret: np.ndarray, btc_ret: np.ndarray) -> dict[str, Any]:
    """组合日收益对 BTC 日收益的 OLS 回归斜率（``realized_btc_beta``）与相关系数；两者都有值的日子参与回归。"""
    x, y = np.asarray(btc_ret, dtype=float), np.asarray(portfolio_ret, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(x.size)
    if n < 2:
        return {**_NO_EXPOSURE, "n_btc_days": n}
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return {
        "realized_btc_beta": sxy / sxx if sxx > 0 else None,
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None,
        "n_btc_days": n,
    }


def performance(
    dates: pl.Series | np.ndarray,
    daily: np.ndarray,
    *,
    initial_equity: float,
    hourly_equity: np.ndarray | None = None,
    btc_ret: pl.DataFrame | None = None,
    periods_per_year: int = 365,
) -> dict[str, Any]:
    """由日权益序列计算绩效指标（年化、夏普、回撤、Calmar 与裁判层 :func:`src.judge.metrics.performance_metrics` 同一定义）。

    日收益 ``r_d = E_d / E_{d-1} - 1``（首日的前值取初始权益），每年按 ``periods_per_year``（365）天年化。
    ``hourly_equity`` 给出时另报逐小时权益的最大回撤 ``max_drawdown_hourly``（含初始权益点）；``btc_ret`` 是
    :func:`btc_daily_returns` 的 ``(date, btc_ret)`` 表，给出时另报 ``realized_btc_beta`` 与日收益相关系数。
    """
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(_PERFORMANCE_KEYS)
    returns = values / np.r_[initial_equity, values[:-1]] - 1.0
    base = mt.performance_metrics(returns, periods_per_year)
    hourly = mt.max_drawdown(np.r_[initial_equity, np.asarray(hourly_equity, dtype=float)]) if hourly_equity is not None else None
    if btc_ret is not None and btc_ret.height:
        aligned = pl.DataFrame({"date": dates}).join(btc_ret, on="date", how="left")["btc_ret"].to_numpy()
        exposure = btc_exposure(returns, aligned)
    else:
        exposure = dict(_NO_EXPOSURE)
    return {
        "n_days": int(values.size),
        "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": hourly,
        **exposure,
    }


def evaluate(
    result: EngineResult, btc_ret: pl.DataFrame | None = None, *, periods_per_year: int = 365
) -> dict[str, Any]:
    """一次回测的绩效指标（日权益序列 → :func:`performance`）。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    return performance(
        dates, daily, initial_equity=result.initial_equity, hourly_equity=result.equity,
        btc_ret=btc_ret, periods_per_year=periods_per_year,
    )


def run_buy_and_hold(bars: HourlyBars, fee: float, *, initial_equity: float = 1.0) -> dict[str, Any]:
    """1× 买入持有的参照曲线（单合约的 :class:`HourlyBars`，如 BTC 永续）。

    在窗口内第一根有效 1H K 线的 ``open`` 以 ``initial_equity`` 的名义买入（首付一次 ``fee``），每个结算小时按
    :func:`run_engine` 同一口径入账资金费，逐小时盯市；窗口末按最后有效 ``close`` 再计一次 ``fee``（首尾各一次成本）。
    返回逐小时权益 ``equity``、累计资金费收支 ``sum_funding_pnl``（+ 为收入）、累计费用 ``sum_fees`` 与成交价。
    """
    if fee < 0:
        raise ValueError("fee 必须 >= 0")
    if bars.close.shape[0] != 1:
        raise ValueError("买入持有参照只支持单个合约")
    open_, close, funding = bars.open[0], bars.close[0], bars.funding[0]
    equity = np.full(bars.n_hours, initial_equity)
    cash, qty, entry, last = initial_equity, 0.0, None, None
    funding_sum, fees = 0.0, 0.0
    for i in range(bars.n_hours):
        price = close[i]
        if price == price:
            if qty == 0.0:
                entry, qty = float(open_[i]), initial_equity / float(open_[i])
                fees += initial_equity * fee
                cash -= initial_equity * fee
            last = float(price)
            rate = funding[i]
            if rate == rate and rate != 0.0:
                funding_sum -= qty * last * rate
                cash -= qty * last * rate
        if qty > 0.0:
            equity[i] = cash + qty * (last - entry)
    if qty > 0.0:
        equity[-1] -= qty * last * fee
        fees += qty * last * fee
    return {
        "equity": equity, "sum_funding_pnl": funding_sum, "sum_fees": fees, "entry_price": entry, "exit_price": last,
        "holding_hours": float(bars.n_hours) if qty > 0.0 else 0.0,
    }
