"""【分支一 · 阶段五】连续预测 + 惰性缓冲带 CTA（docs/PHASE5_DUAL_PILLAR_SPEC.md 2.2）。

``rules.mode == "continuous"`` 时启用：不再等突破才开仓，而是在每个 4H 柱闭合决策点 ``t`` 给每个合约一个连续的目标权重，
只有**目标与当前权重的偏差超出惰性缓冲带**才调仓。执行仍在下一根有效 1H ``open``（信号—成交时间错位）。

每个 4H 决策点 ``t``
--------------------
1. **连续趋势预测** :func:`forecast`：``f_raw = sign(S) · clip((|S| − 0.15) / 0.60, 0, 1)``，再乘两道软阻尼——
   效率阻尼 ``g_er = clip(er_20 / 0.25, 0.40, 1.0)``（``er_20`` 缺失取 0.40）、资金费率拥挤阻尼 ``g_fund = 0.5``
   （``f_raw > 0`` 且 ``funding_last > +0.0005``，或 ``f_raw < 0`` 且 ``funding_last < −0.0003``；否则 1.0）；
   ``allow_short=false`` 时负值置 0。止损后的同向冷静期内 ``f`` 取 0（反向不受限）；
2. **连续波动率定仓** :func:`target_weight`：``w = clip(0.06 / max(σ_ann, 0.15) · f, −w_max, +w_max) · s_vol(t)``，
   ``σ_ann = σ · sqrt(6 × 365)``（``σ`` 是信号表里 60 根 4H 柱对数收益的滚动标准差），``w_max = sizing.max_coin_weight``，
   ``s_vol(t)`` 与 Stage 2 完全同口径；
3. **掉出当月 Top 10 币池**：无仓位则 ``f = 0``；有仓位且同向则目标绝对权重不高于当前绝对权重（不许新开或同向加仓，
   衰减或反向时照常减仓 / 平仓）；
4. **总杠杆上限**：若 ``Σ|w_target| > max_gross_leverage · s_vol(t)``，全部目标按比例同乘缩放至上限；
5. **`±15%` 惰性缓冲带** :func:`rebalance_delta`：``|w_target| < 0.02`` 的目标置 0（清理碎仓）；
   仅当 ``|Δw| > max(0.15 · |w_target|, 0.025)`` 才生成调仓指令，未超缓冲带则一股不动；
6. **灾难保护宽止损**：只设 ``6.0 × ATR_14`` 吊灯止损线，每小时盘中检查；触发后按保守跳空价全平
   （Taker 费率）并进入同向冷静期 ``cooldown_bars`` 根柱。

撮合与账务
----------
* 调仓指令在下一根有效 1H ``open`` 按差额成交，**只对实际成交的名义额**收单边费用；该小时没有有效 K 线则顺延，
  到下一个 4H 决策点仍未成交则作废（新决策点会按最新目标重新生成）；
* 一段持仓（从空仓到再次空仓，或反手）记一条 :data:`TRADE_SCHEMA` 记录：加仓按成交量加权平均价更新入场价，
  减仓按 ``side · qty · (成交价 − 均价)`` 落袋；``qty`` / ``weight`` 记这段持仓到达过的**峰值**数量与权重；
  ``fee_open`` 是全部加仓费用，``fee_exit`` 是全部减仓费用；反手记为旧方向一段（``exit_reason = "reverse"``）加新方向一段；
* 逐笔成交明细另存 :data:`FILL_SCHEMA`（``result.fills``）。

现金收支统一走 ``_post``：独立账本加减自身现金；接入统一账户（``account``）时记入共享 USDT 现金池、定仓用账户总权益，
并在每个小时的固定位置调用账户钩子（与离散引擎同一组钩子名，见 ``src/cta/backtester.py``）。统一账户的期货保证金上限
只约束**加仓部分**（新开 / 加仓 / 反手后的新方向按比例缩减或跳过），减仓、清仓与反手里平掉旧仓的那一半不受影响。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from .backtester import (
    ENTRY_COUNT_KEYS,
    EXIT_DECAY,
    EXIT_OPEN,
    EXIT_STALE,
    EXIT_STOP,
    HOUR,
    LEDGER_SCHEMA,
    STOP_SCHEMA,
    TRADE_SCHEMA,
    TS,
    URGENT_EXITS,
    VOL_HISTORY_SCHEMA,
    EngineParams,
    EngineResult,
    HourlyBars,
    RuleParams,
    SizingParams,
    _SymbolSignals,
    _index_signals,
    _side_name,
    vol_scale,
)

EXIT_REVERSE = "reverse"  # 反手：旧方向的一段持仓被平掉
BARS_PER_YEAR = 6 * 365  # 4H 柱的年化因子：sqrt(6 × 365)
CROWD_LONG_THRESHOLD, CROWD_SHORT_THRESHOLD = 0.0005, -0.0003  # 资金费率拥挤阻尼阈值（与 Stage 2 的防拥挤阈值相同）
FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": TS,
    "symbol": pl.String,
    "position_side": pl.String,  # 这次成交所属持仓的方向（long / short）
    "action": pl.String,  # open / increase / reduce / close / reverse / stop / stale
    "trade_side": pl.String,  # buy / sell
    "qty": pl.Float64,
    "price": pl.Float64,
    "notional": pl.Float64,
    "fee": pl.Float64,
    "weight_after": pl.Float64,  # 成交后该合约持仓的权重（成交价 × 数量 / 决策时点权益）
    "equity_at_decision": pl.Float64,
    "decision_time": TS,  # 产生调仓指令的决策时刻（止损 / 缺线强平记触发时刻）
    "reason": pl.String,  # 平掉一段持仓时的原因；加仓 / 减仓为 null
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions",  # 有新闭合柱、且在当月币池内或仍有持仓的 (合约, 决策点) 数
    "n_targets",  # 其中预测值 f != 0 的（缓冲带与冷静期之前）
    "n_blocked_cooldown",  # 因同向冷静期把 f 置 0
    "n_blocked_no_sigma",  # σ 或 ATR 缺失，无法定仓 / 设止损
    "n_below_min_weight",  # 预测值非零但目标权重不足最小权重、且当前空仓（按规格不开仓）
    "n_in_buffer",  # 目标与当前权重不同、但偏差在缓冲带内（不动）
    "n_scaled_decisions",  # 因策略总杠杆上限被按比例缩放的决策点数
    "n_scaled_by_account",  # 因统一账户期货保证金上限而缩减加仓的决策点数（独立账本恒为 0）
    "n_orders",  # 生成的调仓指令数
    "n_opens", "n_increases", "n_reduces", "n_flips", "n_flat_closes",  # 指令分类：新开 / 加仓 / 减仓 / 反手 / 清仓
    "n_expired",  # 到下一个决策点仍未成交而作废的指令
    "n_disaster_stops",  # 灾难止损离场的持仓段数
    "n_stale_closes",  # 缺线强平的持仓段数
)
ORDER_COUNTS: dict[str, str] = {"increase": "n_increases", "reduce": "n_reduces", "close": "n_flat_closes", "flip": "n_flips"}


# --------------------------------------------------------------------------------------
# 参数与三个纯函数（便于手算核对）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ContinuousParams:
    """连续模式的常数（规格书 2.2 的锁定值）。"""

    dead_zone: float = 0.15  # 得分死区：|S| 不超过它时预测为 0
    ramp: float = 0.60  # 线性斜坡：|S| 越过死区 ramp 之后到满信度
    er_scale: float = 0.25  # 效率阻尼：er_20 达到它即不再阻尼
    er_floor: float = 0.40  # 效率阻尼下限（er_20 缺失时也取它）
    fund_damping: float = 0.50  # 资金费率拥挤阻尼系数
    vol_floor: float = 0.15  # 单币年化波动下限（定仓时分母不被过低的波动放大）
    coin_vol_target: float = 0.06  # 单币满信度年化波动预算
    buffer_rel: float = 0.15  # 惰性缓冲带：目标权重的相对宽度
    buffer_abs: float = 0.025  # 惰性缓冲带：绝对宽度
    min_target_weight: float = 0.02  # 目标权重低于它即视为 0（清理碎仓）
    disaster_k_atr: float = 6.0  # 灾难止损：k × ATR_14 吊灯线

    def __post_init__(self) -> None:
        if min(self.dead_zone, self.ramp, self.er_scale, self.vol_floor, self.coin_vol_target) <= 0:
            raise ValueError("dead_zone / ramp / er_scale / vol_floor / coin_vol_target 必须 > 0")
        if not 0.0 < self.er_floor <= 1.0:
            raise ValueError("er_floor 必须在 (0, 1] 内")
        if not 0.0 < self.fund_damping <= 1.0:
            raise ValueError("fund_damping 必须在 (0, 1] 内")
        if min(self.buffer_rel, self.buffer_abs, self.min_target_weight, self.disaster_k_atr) <= 0:
            raise ValueError("buffer_rel / buffer_abs / min_target_weight / disaster_k_atr 必须 > 0")


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def forecast(
    score: float, er_20: float, funding_last: float, params: ContinuousParams = ContinuousParams(), *, allow_short: bool = True
) -> float:
    """连续趋势预测值 ``f ∈ [-1, 1]``（规格书 2.2 第 1 条）。``score`` 缺失（NaN）或为 0 时返回 0。"""
    if score != score or score == 0.0:
        return 0.0
    f_raw = math.copysign(_clip((abs(score) - params.dead_zone) / params.ramp, 0.0, 1.0), score)
    g_er = params.er_floor if er_20 != er_20 else _clip(er_20 / params.er_scale, params.er_floor, 1.0)  # er_20 缺失：阻尼到下限
    crowded = funding_last == funding_last and (
        (f_raw > 0.0 and funding_last > CROWD_LONG_THRESHOLD) or (f_raw < 0.0 and funding_last < CROWD_SHORT_THRESHOLD)
    )
    value = f_raw * g_er * (params.fund_damping if crowded else 1.0)
    return max(value, 0.0) if not allow_short else value


def target_weight(
    f: float, sigma_4h: float, s_vol: float, params: ContinuousParams = ContinuousParams(), *, w_max: float
) -> float:
    """连续波动率定仓（规格书 2.2 第 2 条）：``clip(coin_vol_target / max(σ_ann, vol_floor) · f, ±w_max) · s_vol``。"""
    sigma_ann = sigma_4h * math.sqrt(BARS_PER_YEAR)
    return _clip(params.coin_vol_target / max(sigma_ann, params.vol_floor) * f, -w_max, w_max) * s_vol


def rebalance_delta(w_target: float, w_cur: float, params: ContinuousParams = ContinuousParams()) -> float:
    """惰性缓冲带（规格书 2.2 第 3 条）：返回要成交的权重差 ``w_target − w_cur``；目标不足最小权重先置 0，偏差在缓冲带内返回 0。"""
    if abs(w_target) < params.min_target_weight:
        w_target = 0.0
    delta = w_target - w_cur
    return delta if abs(delta) > max(params.buffer_rel * abs(w_target), params.buffer_abs) else 0.0


# --------------------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------------------
@dataclass
class _Position:
    symbol: str
    side: int
    qty: float  # 当前数量（恒为正）
    vwap: float  # 加权平均入场价
    entry_time: datetime
    signal_time: datetime
    equity_at_entry: float
    adv_rank: int
    atr_signal: float
    atr_frac: float
    stop_initial: float
    stop: float
    extreme: float
    last_price: float
    peak_qty: float  # 这段持仓到达过的最大数量
    peak_notional: float  # 最大数量那次成交的名义额
    peak_weight: float  # 最大数量那次成交后的权重（名义额 / 当时的决策时点权益）
    fee_open: float = 0.0
    fee_exit: float = 0.0
    realized: float = 0.0
    funding_pnl: float = 0.0
    stale_hours: int = 0


@dataclass(frozen=True)
class _Target:
    """某合约在一个决策点上的 ``(目标权重, 当前盯市权重, ATR)``。"""

    w: float
    w_cur: float
    atr: float


@dataclass(frozen=True)
class _Rebalance:
    """一条调仓指令；止损 / 缺线强平用 :func:`_book_order` 造一条占位指令，只为了在成交明细里记下触发时刻与权益。"""

    symbol: str
    kind: str  # increase / reduce / close / flip（止损与缺线强平记 close）
    side: int  # 这次调仓在加的那一侧的方向（reduce / close 为被平仓位原来的方向）
    weight: float  # increase：加仓的权重差；flip：反手后新方向的权重；reduce：减仓的权重差；close：0
    decision_equity: float
    atr: float
    adv_rank: int
    signal_time: datetime


def _book_order(symbol: str, t: datetime, equity: float) -> _Rebalance:
    return _Rebalance(symbol, "close", 0, 0.0, equity, float("nan"), 0, t)


@dataclass(frozen=True)
class ContinuousResult(EngineResult):
    """连续模式的回测结果：在 :class:`src.cta.backtester.EngineResult` 之上多出 Taker 费率与决策点计数。"""

    fee_taker: float | None = None
    counts: dict[str, int] = field(default_factory=dict)


def _sigma_index(signals: pl.DataFrame, bars: HourlyBars, sig: dict[str, _SymbolSignals]) -> dict[str, np.ndarray]:
    """各合约保留的 4H 柱上的 ``sigma``（与 ``_index_signals`` 同一套过滤与排序，下标一一对应）。"""
    out: dict[str, np.ndarray] = {}
    if signals.height == 0 or "sigma" not in signals.columns:
        return out
    frame = signals.filter(pl.col("symbol").is_in(list(bars.symbols)) & (pl.col("close_time") >= bars.start)).with_columns(
        ((pl.col("close_time") - pl.lit(bars.start)).dt.total_hours()).cast(pl.Int64).alias("_hour")
    )
    for (symbol,), part in frame.sort("_hour").group_by("symbol", maintain_order=True):
        if symbol not in sig:
            continue
        if not np.array_equal(part["_hour"].to_numpy(), sig[symbol].close_hour):
            raise RuntimeError(f"{symbol} 的 sigma 与信号柱没有对齐")
        out[symbol] = part["sigma"].fill_null(float("nan")).to_numpy().astype(float)
    return out


class ContinuousRunner:
    def __init__(
        self,
        bars: HourlyBars,
        signals: pl.DataFrame,
        pools: dict[datetime, list[str]],
        rules: RuleParams,
        sizing: SizingParams,
        engine: EngineParams,
        fee: float,
        continuous: ContinuousParams = ContinuousParams(),
        bar_hours: int = 4,
        *,
        account: Any = None,
        fee_taker: float | None = None,
    ) -> None:
        if rules.mode != "continuous":
            raise ValueError("ContinuousRunner 只用于 rules.mode == 'continuous'")
        if fee < 0 or (fee_taker is not None and fee_taker < 0):
            raise ValueError("fee 必须 >= 0")
        if bar_hours < 1 or 24 % bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时")
        self.bars, self.rules, self.sizing, self.engine = bars, rules, sizing, engine
        self.cont, self.bar_hours, self.fee = continuous, bar_hours, fee
        self.fee_taker = fee if fee_taker is None else fee_taker  # 紧急平仓（止损 / 缺线强平）的费率
        self.account = account  # 统一账户（None = 独立账本）
        if account is not None and hasattr(account, "bind_runner"):  # 统一账户要读取本腿的实时持仓与逐小时流量
            account.bind_runner(self)
        self.w_max = sizing.max_coin_weight  # 单币权重上限 w_max
        self.index = bars.symbol_index
        self.sig: dict[str, _SymbolSignals] = _index_signals(signals, bars)
        self.sigma: dict[str, np.ndarray] = _sigma_index(signals, bars, self.sig)
        self.month_stamps = sorted(pools)
        self.pools = pools
        self.current_pool: list[str] = []
        self.cash = engine.initial_equity
        self.positions: dict[str, _Position] = {}
        self.orders: dict[str, _Rebalance] = {}
        self.cooldown_until: dict[tuple[str, str], datetime] = {}  # (symbol, side) -> 该方向最早可再开仓的时刻
        self.ledger_rows: list[tuple] = []
        self.trade_rows: list[tuple] = []
        self.stop_rows: list[tuple] = []
        self.fill_rows: list[tuple] = []
        self.max_alloc_gross = 0.0
        self.n_expired = 0
        self.flow_realized = self.flow_fees = self.flow_funding = self.flow_traded = 0.0
        self.vol_on = sizing.vol_target_ann is not None
        self.daily_returns: list[float] = []  # 已结束的完整 UTC 日的日简单收益（时间升序）
        self.day_close_prev = engine.initial_equity
        self.day_is_full = False
        self.scale_now = 1.0
        self.vol_rows: list[tuple] = []
        self.counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)

    # ---- 现金、权益与名义 ----
    def _post(self, amount: float) -> None:
        if self.account is None:
            self.cash += amount
        else:
            self.account.post(amount)

    def unrealized(self) -> float:
        return sum(p.side * p.qty * (p.last_price - p.vwap) for p in self.positions.values())

    def equity(self) -> float:
        if self.account is not None:  # 统一账户：总权益 = 现金 + 现货市值 + 全部永续浮盈
            return self.account.equity()
        return self.cash + self.unrealized()

    def gross_notional(self) -> float:
        return sum(p.qty * p.last_price for p in self.positions.values())

    def _bar_closing_now(self, symbol: str, i: int) -> int | None:
        sg = self.sig[symbol]
        while sg.k < sg.close_hour.size and sg.close_hour[sg.k] < i:
            sg.k += 1
        if sg.k < sg.close_hour.size and sg.close_hour[sg.k] == i:
            return sg.k
        return None

    # ---- 成交 ----
    def _fill(
        self, order: _Rebalance, t: datetime, pos_side: int, action: str, opening: bool, qty: float, price: float, fee: float,
        weight_after: float, reason: str | None = None,
    ) -> None:
        trade_side = ("buy" if pos_side == 1 else "sell") if opening else ("sell" if pos_side == 1 else "buy")
        self.fill_rows.append((
            t, order.symbol, _side_name(pos_side), action, trade_side, qty, price, qty * price, fee, weight_after,
            order.decision_equity, order.signal_time, reason,
        ))

    def _new_position(self, order: _Rebalance, t: datetime, price: float, qty: float) -> _Position:
        side, atr = order.side, order.atr
        stop = price - self.cont.disaster_k_atr * atr if side == 1 else price + self.cont.disaster_k_atr * atr
        pos = _Position(
            symbol=order.symbol, side=side, qty=qty, vwap=price, entry_time=t, signal_time=order.signal_time,
            equity_at_entry=order.decision_equity, adv_rank=order.adv_rank, atr_signal=atr, atr_frac=atr / price,
            stop_initial=stop, stop=stop, extreme=price, last_price=price, peak_qty=qty, peak_notional=qty * price,
            peak_weight=qty * price / order.decision_equity,
        )
        self.positions[order.symbol] = pos
        self.stop_rows.append((order.symbol, _side_name(side), t, stop, price, atr))
        return pos

    def _episode_row(self, pos: _Position, t: datetime, price: float, reason: str, *, is_open: bool, price_pnl: float) -> tuple:
        return (
            pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.vwap, t, price, pos.peak_qty, pos.peak_notional,
            pos.peak_weight, pos.equity_at_entry, 1.0, pos.adv_rank, pos.atr_signal, pos.atr_frac, pos.stop_initial,
            pos.stop, pos.extreme, (t - pos.entry_time) / HOUR, reason, is_open, price_pnl, pos.fee_open, pos.fee_exit,
            pos.funding_pnl, price_pnl - pos.fee_open - pos.fee_exit + pos.funding_pnl, False,
        )

    def _close(self, pos: _Position, t: datetime, price: float, reason: str, action: str, order: _Rebalance) -> None:
        """一段持仓结束：剩余数量按 ``price`` 全部平掉（紧急平仓按 Taker 费率），落袋并记成交明细与逐笔记录。"""
        qty = pos.qty
        realized = pos.side * qty * (price - pos.vwap)
        fee = qty * price * (self.fee_taker if reason in URGENT_EXITS else self.fee)
        pos.realized += realized
        pos.fee_exit += fee
        self.flow_realized += realized
        self.flow_fees += fee
        self.flow_traded += qty * price
        self._post(realized - fee)
        del self.positions[pos.symbol]
        self._fill(order, t, pos.side, action, False, qty, price, fee, 0.0, reason)
        self.trade_rows.append(self._episode_row(pos, t, price, reason, is_open=False, price_pnl=pos.realized))

    def _adjust(self, order: _Rebalance, t: datetime, price: float) -> None:
        """按调仓指令成交：减仓 / 清仓 / 反手里平掉旧仓的部分按**实际持仓数量**成交，加仓按 ``权重 × 决策时点权益`` 的名义额成交。"""
        pos = self.positions.get(order.symbol)
        if order.kind != "increase":  # 先减：清仓与反手平掉全部实际持仓，减仓最多减到空仓
            qty = pos.qty if order.kind in ("close", "flip") else min(order.weight * order.decision_equity / price, pos.qty)
            if qty >= pos.qty:
                reason, action = (EXIT_REVERSE, "reverse") if order.kind == "flip" else (EXIT_DECAY, "close")
                self._close(pos, t, price, reason, action, order)
            else:
                realized = pos.side * qty * (price - pos.vwap)
                fee = qty * price * self.fee
                pos.qty -= qty
                pos.realized += realized
                pos.fee_exit += fee
                self.flow_realized += realized
                self.flow_fees += fee
                self.flow_traded += qty * price
                self._post(realized - fee)
                self._fill(order, t, pos.side, "reduce", False, qty, price, fee, pos.qty * price / order.decision_equity)
        if order.kind in ("increase", "flip"):  # 后加
            pos = self.positions.get(order.symbol)
            notional = order.weight * order.decision_equity
            qty, fee = notional / price, notional * self.fee
            self.flow_fees += fee
            self.flow_traded += notional
            self._post(-fee)
            action = "reverse" if order.kind == "flip" else ("increase" if pos is not None else "open")
            if pos is None:
                new = self._new_position(order, t, price, qty)
                new.fee_open += fee
                self._fill(order, t, order.side, action, True, qty, price, fee, order.weight)
            else:
                pos.vwap = (pos.qty * pos.vwap + qty * price) / (pos.qty + qty)
                pos.qty += qty
                pos.fee_open += fee
                if pos.qty > pos.peak_qty:
                    pos.peak_qty, pos.peak_notional, pos.peak_weight = pos.qty, pos.qty * price, pos.qty * price / order.decision_equity
                self._fill(order, t, pos.side, action, True, qty, price, fee, pos.qty * price / order.decision_equity)

    def _fill_orders(self, t: datetime, i: int) -> None:
        open_, valid = self.bars.open, ~np.isnan(self.bars.close)
        for symbol, order in list(self.orders.items()):
            j = self.index[symbol]
            if valid[j, i]:  # 没有有效 K 线：顺延到之后第一根有效 K 线
                del self.orders[symbol]
                self._adjust(order, t, float(open_[j, i]))

    # ---- 4H 决策点 ----
    def _targets(self, t: datetime, i: int, equity: float) -> tuple[dict[str, _Target], float]:
        """各合约的 :class:`_Target`；另返回本决策点没有新闭合柱的持仓的名义权重绝对值之和（不参与决策，但仍占杠杆）。"""
        rules, cp, sig = self.rules, self.cont, self.sig
        rank = {symbol: r for r, symbol in enumerate(self.current_pool, start=1)}
        untouched = sum(
            p.qty * p.last_price / equity for p in self.positions.values()
            if p.symbol not in sig or self._bar_closing_now(p.symbol, i) is None
        )
        if equity <= 0.0:
            return {}, untouched
        out: dict[str, _Target] = {}
        for symbol in [*self.current_pool, *(s for s in sorted(self.positions) if s not in rank)]:
            if symbol not in sig:
                continue
            b = self._bar_closing_now(symbol, i)
            if b is None:  # 没有新闭合柱（缺线被跳过）：不做决策
                continue
            pos = self.positions.get(symbol)
            sg = sig[symbol]
            if pos is not None:  # 更新入场以来的极值，灾难止损线只朝有利方向移动
                pos.extreme = max(pos.extreme, float(sg.high[b])) if pos.side == 1 else min(pos.extreme, float(sg.low[b]))
                atr_now = sg.atr[b]
                if atr_now == atr_now and atr_now > 0:
                    candidate = pos.extreme - cp.disaster_k_atr * atr_now if pos.side == 1 else pos.extreme + cp.disaster_k_atr * atr_now
                    pos.stop = max(pos.stop, candidate) if pos.side == 1 else min(pos.stop, candidate)
                self.stop_rows.append((symbol, _side_name(pos.side), t, pos.stop, pos.extreme, float(atr_now)))
            price = float(sg.close[b])
            w_cur = pos.side * pos.qty * price / equity if pos is not None else 0.0
            f = forecast(sg.score[b], sg.er_20[b], sg.funding_last[b], cp, allow_short=rules.allow_short)
            self.counts["n_decisions"] += 1
            if f != 0.0:
                self.counts["n_targets"] += 1
                if t < self.cooldown_until.get((symbol, _side_name(1 if f > 0.0 else -1)), t):  # 止损后的同向冷静期
                    self.counts["n_blocked_cooldown"] += 1
                    f = 0.0
            if f == 0.0:
                if pos is None:
                    continue
                out[symbol] = _Target(0.0, w_cur, float(sg.atr[b]))
                continue
            sigma = self.sigma.get(symbol)
            value = float(sigma[b]) if sigma is not None else float("nan")
            if not value == value or value <= 0.0:
                self.counts["n_blocked_no_sigma"] += 1
                continue
            w = target_weight(f, value, self.scale_now, cp, w_max=self.w_max)
            if pos is not None and symbol not in rank and w * pos.side > 0.0:  # 掉出币池：同向目标不高于当前绝对权重
                w = _clip(w, -abs(w_cur), abs(w_cur))
            out[symbol] = _Target(w, w_cur, float(sg.atr[b]))
        return out, untouched

    def _scale_targets(self, targets: dict[str, _Target], untouched: float) -> dict[str, float]:
        """两道杠杆上限：先按策略自己的 ``max_gross_leverage · s_vol(t)`` 把全部目标同乘缩放；统一账户下再按账户级期货保证金
        上限只缩减**加仓部分**（新开 / 加仓 / 反手后的新方向按比例缩减到额度内，减仓、清仓与平掉旧仓不受影响）。"""
        sizing = self.sizing
        total = sum(abs(target.w) for target in targets.values()) + untouched
        cap = sizing.max_gross_leverage * self.scale_now
        lam = _clip(cap / total, 0.0, 1.0) if total > cap else 1.0
        if lam < 1.0:
            self.counts["n_scaled_decisions"] += 1
        goal = {symbol: target.w * lam for symbol, target in targets.items()}
        if self.account is None:
            return goal
        base, adds = untouched, {}
        for symbol, target in targets.items():
            goal_w = goal[symbol]
            if target.w_cur != 0.0 and goal_w * target.w_cur >= 0.0 and abs(goal_w) <= abs(target.w_cur):
                base += abs(goal_w)  # 减仓 / 清仓 / 不变：不受账户上限影响
            else:
                base += abs(target.w_cur) if goal_w * target.w_cur < 0.0 else 0.0  # 反手：先平掉旧仓的那一半同样不受影响
                adds[symbol] = abs(goal_w)
        extra = sum(adds.values())
        room = self.account.cta_leverage_cap()
        if extra > 0.0 and base + extra > room:
            share = _clip((room - base) / extra, 0.0, 1.0)
            for symbol, size in adds.items():
                goal[symbol] = math.copysign(size * share, goal[symbol])
            self.counts["n_scaled_by_account"] += 1
        return goal

    def decide(self, t: datetime, i: int) -> None:
        """4H 决策：作废上一根柱未成交的指令 → 更新 s_vol → 算目标 → 两道杠杆上限 → 过缓冲带 → 生成调仓指令。"""
        expired = len(self.orders)
        self.n_expired += expired  # 上一根柱的指令到本决策点仍未成交：作废（下面按最新目标重新生成）
        self.counts["n_expired"] += expired
        self.orders.clear()
        if self.vol_on:  # 与离散引擎同口径：s_vol(t) 只看 t 之前已结束的完整日
            n_days, ann, self.scale_now = vol_scale(self.daily_returns, self.sizing)
            self.vol_rows.append((t, n_days, ann, self.scale_now))
        equity = self.equity()
        targets, untouched = self._targets(t, i, equity)
        if not targets:
            return
        goal = self._scale_targets(targets, untouched)
        rank = {symbol: r for r, symbol in enumerate(self.current_pool, start=1)}
        placed = False
        for symbol, target in targets.items():
            w, w_cur, atr = goal[symbol], target.w_cur, target.atr
            if abs(w) < self.cont.min_target_weight:  # 目标不足最小权重：清仓（已持仓）或不开（空仓）
                w = 0.0
                if w_cur == 0.0:
                    self.counts["n_below_min_weight"] += 1
            delta = rebalance_delta(w, w_cur, self.cont)
            if delta == 0.0:
                if w != w_cur:
                    self.counts["n_in_buffer"] += 1
                continue
            if w_cur == 0.0:
                kind, side = "increase", 1 if delta > 0.0 else -1
            elif w == 0.0:
                kind, side = "close", 1 if w_cur > 0.0 else -1
            elif w * w_cur < 0.0:
                kind, side = "flip", 1 if w > 0.0 else -1
            else:
                kind, side = ("increase" if abs(w) > abs(w_cur) else "reduce"), (1 if w_cur > 0.0 else -1)
            if kind != "reduce" and not (atr == atr and atr > 0.0):  # 新开 / 加仓 / 反手要靠 ATR 设灾难止损：缺值不下单
                self.counts["n_blocked_no_sigma"] += 1
                continue
            weight = abs(delta) if kind in ("increase", "reduce") else abs(w)
            self.orders[symbol] = _Rebalance(symbol, kind, side, weight, equity, atr, rank.get(symbol, 0), t)
            self.counts["n_orders"] += 1
            self.counts["n_opens" if kind == "increase" and w_cur == 0.0 else ORDER_COUNTS[kind]] += 1
            placed = True
        if placed:  # 只记确有调仓的决策点：调仓后的目标总杠杆
            self.max_alloc_gross = max(self.max_alloc_gross, sum(abs(goal[s]) for s in targets) + untouched)

    # ---- 主循环 ----
    def run(self) -> ContinuousResult:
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
            hooks = self.account  # 统一账户的钩子（None = 独立账本）
            if hooks is not None:
                hooks.on_hour_begin(t, i)
            # 0) 4H 决策点
            if t.hour % self.bar_hours == 0:
                self.decide(t, i)
            if hooks is not None:
                hooks.on_decided(t, i)
            # 1) 开盘：按币池名次成交排队的调仓指令（没有有效 K 线则顺延，到下一个决策点作废）
            if hooks is not None:
                hooks.on_open_reduce(t, i)
            self._fill_orders(t, i)
            if hooks is not None:
                hooks.on_open_increase(t, i)
            # 2) 盘中灾难止损（跳空时按更差的开盘价成交；触发后进入同向冷静期）
            for symbol in list(self.positions):
                pos = self.positions[symbol]
                j = index[symbol]
                if not valid[j, i]:
                    continue
                if pos.side == 1 and low[j, i] <= pos.stop:
                    price = min(open_[j, i], pos.stop)
                elif pos.side == -1 and high[j, i] >= pos.stop:
                    price = max(open_[j, i], pos.stop)
                else:
                    continue
                self._close(pos, t, float(price), EXIT_STOP, "stop", _book_order(symbol, t, self.equity()))
                self.counts["n_disaster_stops"] += 1
                if self.rules.cooldown_bars:
                    self.cooldown_until[(symbol, _side_name(pos.side))] = t + timedelta(hours=self.rules.cooldown_bars * self.bar_hours)
            # 3) 资金费结算（本小时结束时仍持仓的合约）
            for pos in self.positions.values():
                f = funding[index[pos.symbol], i]
                if f == f and f != 0.0:
                    pnl = -pos.side * pos.qty * close[index[pos.symbol], i] * f
                    pos.funding_pnl += pnl
                    self._post(pnl)
                    self.flow_funding += pnl
            if hooks is not None:
                hooks.on_settled(t, i)
            # 4) 盯市与缺线保护
            for symbol in list(self.positions):
                pos = self.positions[symbol]
                j = index[symbol]
                if valid[j, i]:
                    pos.last_price = float(close[j, i])
                    pos.stale_hours = 0
                else:
                    pos.stale_hours += 1
                if pos.stale_hours >= self.engine.stale_hours:
                    self._close(pos, t, pos.last_price, EXIT_STALE, "stale", _book_order(symbol, t, self.equity()))
                    self.counts["n_stale_closes"] += 1
            equity, gross = self.equity(), self.gross_notional()
            cash = self.cash if self.account is None else self.account.cash_balance()  # 统一账户：权益 / 现金两列是账户口径
            self.ledger_rows.append((
                t, equity, cash, equity - cash, gross, gross / equity if equity > 0 else float("nan"),
                sum(1 for p in self.positions.values() if p.side == 1),
                sum(1 for p in self.positions.values() if p.side == -1),
                self.flow_realized, self.flow_fees, self.flow_funding, self.flow_traded,
            ))
            # 5) 日界：把刚结束的 UTC 自然日记入日收益序列
            if self.vol_on:
                if t.hour == 0 or i == 0:
                    self.day_is_full = t.hour == 0
                if t.hour == 23 or i + 1 == bars.n_hours:
                    if self.day_is_full:
                        self.daily_returns.append(equity / self.day_close_prev - 1.0)
                    self.day_close_prev = equity
            if hooks is not None:
                hooks.on_hour_end(t, i)
        end_time = bars.end + HOUR
        for pos in self.positions.values():  # 窗口结束时仍未平仓：按最后有效 close 入表（is_open），不计平仓费
            price_pnl = pos.realized + pos.side * pos.qty * (pos.last_price - pos.vwap)
            self.trade_rows.append(self._episode_row(pos, end_time, pos.last_price, EXIT_OPEN, is_open=True, price_pnl=price_pnl))
        ledger = pl.DataFrame(self.ledger_rows, schema=LEDGER_SCHEMA, orient="row")
        leverage = ledger["gross_leverage"].to_numpy() if ledger.height else np.array([], dtype=float)
        finite = leverage[np.isfinite(leverage)]
        return ContinuousResult(
            fee=self.fee, start=bars.start, end=bars.end, initial_equity=self.engine.initial_equity,
            timestamps=ledger["timestamp"] if ledger.height else bars.timestamps,
            equity=ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, self.engine.initial_equity),
            ledger=ledger, trades=pl.DataFrame(self.trade_rows, schema=TRADE_SCHEMA, orient="row"),
            stops=pl.DataFrame(self.stop_rows, schema=STOP_SCHEMA, orient="row"),
            max_alloc_gross_leverage=self.max_alloc_gross, max_mtm_gross_leverage=float(finite.max()) if finite.size else float("nan"),
            n_expired_opens=self.n_expired,
            vol_history=pl.DataFrame(self.vol_rows, schema=VOL_HISTORY_SCHEMA, orient="row") if self.vol_on
            else pl.DataFrame(schema=VOL_HISTORY_SCHEMA),
            entry_counts={**dict.fromkeys(ENTRY_COUNT_KEYS, 0), "n_candidates": self.counts["n_targets"],
                          "n_blocked_cooldown": self.counts["n_blocked_cooldown"]},
            fills=pl.DataFrame(self.fill_rows, schema=FILL_SCHEMA, orient="row"),
            fee_taker=self.fee_taker, counts=dict(self.counts),
        )


__all__ = [
    "BARS_PER_YEAR", "COUNT_KEYS", "CROWD_LONG_THRESHOLD", "CROWD_SHORT_THRESHOLD", "ContinuousParams", "ContinuousResult",
    "ContinuousRunner", "EXIT_REVERSE", "FILL_SCHEMA", "forecast", "rebalance_delta", "target_weight",
]
