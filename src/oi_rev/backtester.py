"""【支柱 C · 引擎】OI 爆仓出清 / 拥挤反转的逐小时事件驱动回测（docs/PHASE6_TRI_PILLAR_SPEC.md 3.3 ~ 3.4）。

账本模型（现金 + 持仓浮盈的绝对金额账本，初始净值 ``E0``，与分支一同一套约定）
--------------------------------------------------------------------------------
* 开仓：``notional = w * E_dec``（``E_dec`` 是决策时点的权益，同一批开仓共用），``qty = notional / exec_price``，
  开仓费 ``notional * fee`` 立即从现金里扣；
* 平仓：``price_pnl = side * qty * (exec_price - entry_price)`` 入现金，另扣平仓费 ``qty * exec_price * rate``；
  均值回归止盈与时间止损用常规费率 ``fee``，硬止损与缺线强平用紧急费率 ``fee_taker``（缺省与常规档相同）；
* 资金费：结算小时结束时仍持仓，则 ``funding_pnl = -side * qty * close_t * funding_rate_t``
  （正费率下多头付息、空头收息）。与分支一同一口径：在 ``t`` 开盘建仓的仓位承担 ``t`` 那根 K 线上的结算，
  在 ``t`` 开盘平仓的仓位不承担；
* 权益：``E_t = cash + sum(side * qty * (last_price - entry_price))``，逐小时按 ``close`` 盯市；
  持仓合约某小时没有有效 K 线时沿用最后有效 ``close``。

每个小时 ``t``（1H 柱 ``[t, t+1h)``）内的事件顺序
------------------------------------------------
0. ``on_hour_begin``：月初刷新当月币池（掉出币池的已持仓不强平，只是当月不能再新开仓）；
1. **4H 决策点** ``on_decided``（``t`` 是 4H 边界时，只对恰在此刻闭合的 4H 柱做决策）：
   (a) 作废到期的开仓指令，更新组合波动率缩放 ``s_vol(t)``；
   (b) 持仓：均值回归止盈（多 ``close >= ema_20`` / 空 ``close <= ema_20``）或持仓满 ``max_hold_bars`` 根 4H 柱 → 排队平仓；
   (c) 空仓、在当月币池内且不在同向冷静期的合约：机制 A 做多 / 机制 B 做空 → 按 ``|dist_ema20_atr|`` 降序分配
       持仓名额与剩余杠杆，生成开仓指令；
2. ``on_open_reduce``：排队的平仓按该小时 1H ``open`` 成交（该小时没有有效 K 线时顺延到之后第一根有效 K 线）；
3. ``on_open_increase``：排队的新开仓按 1H ``open`` 成交（到下一个 4H 决策点仍未成交则作废）；随后**盘中硬止损**：
   持多 ``low <= P_stop`` 按 ``min(open, P_stop)`` 平仓，持空 ``high >= P_stop`` 按 ``max(open, P_stop)`` 平仓
   （跳空时按更差的开盘价成交）；刚在本小时开盘建仓的仓位同样适用；
4. ``on_settled``：资金费结算（本小时结束时仍持仓的合约）；
5. ``on_hour_end``：盯市；连续缺失**超过** ``stale_hours``（12）小时没有有效 K 线 → 按最后有效 ``close`` 强制平仓；
   记一行账本，并把刚结束的完整 UTC 自然日计入日收益序列。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. **硬止损距离**在开仓时锁定为信号柱的 ``atr_20``（止损线 = 成交价 ∓ ``stop_k_atr × atr_20``），持仓期间不再移动；
2. **时间止损**按持仓时长计：决策时刻距建仓时刻满 ``max_hold_bars × 4h``（72 小时）即排队平仓，不依赖该合约此刻是否
   恰有闭合的 4H 柱；同一决策点止盈与时间止损同时成立时记作止盈。尚未成交的止盈委托在下一决策点条件消失时撤销
   （与分支一的趋势衰减平仓同一约定），时间止损委托一直保留到成交；
3. **缺线强平**的阈值是“连续缺失超过 12 根”，即第 13 根连续缺线的小时收账时强平（分支一是满 24 根，判定方式相同）；
4. **定仓**：目标权重 = ``raw_w × s_vol(t)``，``raw_w = min(risk_per_trade / (stop_k_atr * atr_pct), max_single_weight)``；
   总名义杠杆上限为 ``max_gross_leverage × s_vol(t)``（与分支一同一约定）。规格书没有给最小分配权重：剩余额度为正就按
   额度截断开仓，额度用尽即跳过；
5. **组合波动率缩放**与分支一同一公式：只用决策时点之前已结束的完整 UTC 自然日的日简单收益，取最近 ``vol_lookback_days``
   个的样本标准差（ddof=1）× √365，``s_vol = clip(target_vol / sigma, vol_scale_min, vol_scale_max)``；完整日不足
   ``vol_min_days`` 或波动为 0 时取 1.0。接入统一账户时日收益按账户总权益计算（分支一在统一账户里的同一约定）。

阶段八可选规则（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.2；默认全部关闭，关闭时账本与阶段六 / 七逐字节相同）
--------------------------------------
1. **纯大盘择时** ``rules.timing_mode: btc_eth_breadth``：每个 4H 决策点先数当月币池内**满足机制 A 全部条件**的合约数
   ``flush_breadth_t``（只看信号，不论是否已持仓、是否在冷静期）；``>= timing_min_breadth``（2）时本决策点不在山寨币上开仓，
   改为向择时名单 ``timing_symbols``（BTC / ETH）发开仓指令——两个合约各用**自己这根柱**的 ATR20 定仓与硬止损、EMA20 止盈、
   72h 时间止损、同向冷静期，单币权重上限放宽到 ``timing_max_single_weight``（0.30），总名义杠杆上限不变；不足 2 个时本决策点
   不开任何仓。逐笔记录的 ``mechanism`` 记 ``"T"``；
2. **现货承接** ``rules.require_spot_absorb``：机制 A 另要求触发柱上现货 ``spot_delta_ratio > 0``（信号表表尾的可选列，
   :func:`src.oi_rev.signals.add_spot_delta`）；该柱现货缺失（NaN）一律不触发。币池不变。

阶段二十四 Track 2 可选规则（docs/PHASE24_REGISTER.md 第 3.5 节；默认关闭，关闭时账本与阶段六 ~ 二十三逐字节相同）
--------------------------------------
**外部体制叠加**：统一账户持有 ``regime_overlay``（外部因果 Regime 的逐小时乘数序列 ``m_t ∈ [0.50, 1.00]`` + 目标支柱）且
``"oi"`` 在目标里时，每个 4H 决策点把**新开仓**的目标权重乘以 ``m_t``（与 ``s_vol`` 同一乘数口径）；EMA20 均值回归止盈、
硬止损、72h 时间止损与缺线强平一律不碰。账户没有 ``regime_overlay`` 属性（独立账本）或该属性为 ``None``（关闭）时读不到
乘数，账本逐字节不变。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from .signals import SPOT_RATIO_COLUMN
from .universe import is_valid_kline

LONG, SHORT = "long", "short"
MECH_LONG, MECH_SHORT = "A", "B"  # A = 多头爆仓出清反转；B = 拥挤追多过热回调
MECH_TIMING = "T"  # 阶段八：大盘择时（同步出清达标后在择时名单上开的多单）
PER_COIN, BTC_ETH_BREADTH = "per_coin", "btc_eth_breadth"  # rules.timing_mode：逐币机制 A / B（默认）｜纯大盘择时
TIMING_MODES: tuple[str, ...] = (PER_COIN, BTC_ETH_BREADTH)
TIMING_SYMBOLS: tuple[str, ...] = ("BTC/USDT:USDT", "ETH/USDT:USDT")  # 择时名单（rules.timing_symbols 的锁定值）
TIMING_COUNT_KEYS: tuple[str, ...] = ("n_timing_triggers", "max_timing_breadth")  # 只在 btc_eth_breadth 模式下才有的计数键
EXIT_TP, EXIT_TIME, EXIT_STOP, EXIT_STALE, EXIT_OPEN = "ema20_tp", "time_stop", "hard_stop", "delisted_or_stale", "open"
EXIT_REASONS: tuple[str, ...] = (EXIT_TP, EXIT_TIME, EXIT_STOP, EXIT_STALE, EXIT_OPEN)
EXIT_COUNTS: dict[str, str] = {  # 平仓原因 → 计数键
    EXIT_TP: "n_exit_tp", EXIT_TIME: "n_exit_time", EXIT_STOP: "n_exit_stop", EXIT_STALE: "n_exit_stale",
}
URGENT_EXITS: frozenset[str] = frozenset({EXIT_STOP, EXIT_STALE})  # 按紧急（Taker）费率成交的平仓：硬止损 / 缺线强平
HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
VOL_ANNUALIZATION_DAYS = 365.0  # 日收益波动按 √365 年化（与日权益绩效口径一致）
VOL_EPS = 1e-8  # 已实现年化波动不超过它时缩放因子取 1.0

TRADE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "side": pl.String,
    "signal_time": TS,  # 产生开仓指令的 4H 柱闭合时刻
    "entry_time": TS,
    "entry_price": pl.Float64,
    "exit_time": TS,  # 未平仓时为窗口末尾
    "exit_price": pl.Float64,
    "qty": pl.Float64,  # 建仓数量
    "notional": pl.Float64,  # = weight * equity_at_entry（决策时点权益 E_dec）
    "weight": pl.Float64,
    "equity_at_entry": pl.Float64,
    "pool_rank": pl.Int64,  # 开仓决策时在当月币池里的名次（ADV 降序）；阶段八的择时开仓不在币池时记“币池人数 + 择时名单内序号”
    "mechanism": pl.String,  # A = 多头爆仓出清反转；B = 拥挤追多过热回调；T = 阶段八的大盘择时
    "atr_signal": pl.Float64,  # 信号柱的 ATR20（硬止损距离的基准）
    "atr_pct": pl.Float64,
    "dist_ema20_atr": pl.Float64,
    "oi_chg_12h": pl.Float64,
    "oi_chg_24h": pl.Float64,
    "oi_chg_12h_z": pl.Float64,
    "funding_pct_rank_180": pl.Float64,
    "funding_last": pl.Float64,
    "delta_ratio": pl.Float64,
    "stop_initial": pl.Float64,
    "holding_hours": pl.Float64,
    "n_decision_bars": pl.Int64,  # 建仓后经历过的 4H 决策点数
    "s_vol": pl.Float64,  # 开仓那批实际使用的组合波动率缩放因子
    "exit_reason": pl.String,
    "is_open": pl.Boolean,
    "price_pnl": pl.Float64,
    "fee_open": pl.Float64,
    "fee_exit": pl.Float64,  # 未平仓时不含期末平仓的费用
    "funding_pnl": pl.Float64,
    "net_pnl": pl.Float64,  # price_pnl - fee_open - fee_exit + funding_pnl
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
VOL_HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": TS,  # 4H 决策时刻 t
    "n_days": pl.Int64,  # 此时可用的完整 UTC 日数（严格早于 t 所在自然日）
    "vol_ann": pl.Float64,  # 由最近 vol_lookback_days 个日收益算出的已实现年化波动（不足 vol_min_days 时为 NaN）
    "scale": pl.Float64,  # 本批新开仓实际使用的缩放因子 s_vol(t)
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions",  # 4H 决策点数
    "n_signal_long",  # 满足机制 A 全部条件的 (合约, 决策点) 数（冷静期过滤之前）
    "n_signal_short",  # 满足机制 B 全部条件的 (合约, 决策点) 数（冷静期过滤之前）
    "n_blocked_cooldown",  # 因同向冷静期被挡
    "n_blocked_positions",  # 因同时持仓上限被挡
    "n_blocked_leverage",  # 因总名义杠杆上限 / 账户级额度用尽被挡
    "n_expired_opens",  # 到下一个决策点仍未成交而作废的开仓指令
    "n_exit_tp", "n_exit_time", "n_exit_stop", "n_exit_stale",
    "max_positions_held",  # 全程同时持仓数的最大值
    "n_blocked_zero_atr",  # ATR 为 0 / 缺失、无法定仓而被跳过的信号
)


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OiRules:
    """入场、离场与风控规则（docs/PHASE6_TRI_PILLAR_SPEC.md 3.3 ~ 3.4 的锁定常数）。"""

    allow_short: bool = True  # False = 只做机制 A（纯多头爆仓出清，O2 / T2）
    dist_long: float = -1.80
    oi_chg_long: float = -0.05
    z_long: float = -1.50
    funding_rank_long: float = 0.40
    dist_short: float = 2.00
    oi_chg_short: float = 0.08
    funding_rank_short: float = 0.85
    funding_last_short: float = 0.0001
    stop_k_atr: float = 2.5
    max_hold_bars: int = 18
    cooldown_bars: int = 6
    max_positions: int = 6
    timing_mode: str = PER_COIN  # 阶段八：per_coin = 逐币机制 A / B；btc_eth_breadth = 纯大盘择时（默认 per_coin）
    timing_symbols: tuple[str, ...] = TIMING_SYMBOLS  # 择时名单：同步出清达标时在这些合约上开多
    timing_min_breadth: int = 2  # 当月币池内满足机制 A 的合约数 >= 2 才触发
    timing_max_single_weight: float = 0.30  # 择时开仓的单币权重上限（O2 的 max_single_weight 放宽到 0.30）
    require_spot_absorb: bool = False  # 阶段八：机制 A 另要求触发柱的现货 spot_delta_ratio > 0

    def __post_init__(self) -> None:
        if self.dist_long >= 0.0 or self.dist_short <= 0.0:
            raise ValueError("dist_long 必须 < 0 且 dist_short 必须 > 0")
        if self.stop_k_atr <= 0:
            raise ValueError("stop_k_atr 必须 > 0")
        if min(self.max_hold_bars, self.cooldown_bars, self.max_positions) < 1:
            raise ValueError("max_hold_bars / cooldown_bars / max_positions 必须 >= 1")
        if self.timing_mode not in TIMING_MODES:
            raise ValueError(f"timing_mode 只能是 {TIMING_MODES} 之一，得到 {self.timing_mode!r}")
        if not self.timing_symbols or len(set(self.timing_symbols)) != len(self.timing_symbols):
            raise ValueError("timing_symbols 必须是非空的合约列表，且不能重复")
        if self.timing_min_breadth < 1:
            raise ValueError("timing_min_breadth 必须 >= 1")
        if self.timing_max_single_weight <= 0:
            raise ValueError("timing_max_single_weight 必须 > 0")
        if self.timing_mode != PER_COIN and self.require_spot_absorb:
            raise ValueError("btc_eth_breadth（M1）与 require_spot_absorb（M2）是两场独立实验，不能同时启用")


@dataclass(frozen=True)
class OiSizing:
    """定仓与杠杆约束（规格书 3.4 第 6 条）与因果组合波动率缩放。"""

    risk_per_trade: float = 0.006
    max_single_weight: float = 0.15
    vol_target_ann: float = 0.12
    vol_lookback_days: int = 20
    vol_min_days: int = 20
    vol_scale_min: float = 0.5
    vol_scale_max: float = 1.5
    max_gross_leverage: float = 0.90

    def __post_init__(self) -> None:
        if min(self.risk_per_trade, self.max_single_weight, self.max_gross_leverage, self.vol_target_ann) <= 0:
            raise ValueError("risk_per_trade / max_single_weight / vol_target_ann / max_gross_leverage 必须 > 0")
        if self.vol_lookback_days < 2 or self.vol_min_days < 2:
            raise ValueError("vol_lookback_days 与 vol_min_days 必须 >= 2（样本标准差至少要两个日收益）")
        if self.vol_min_days > self.vol_lookback_days:
            raise ValueError("vol_min_days 不能超过 vol_lookback_days")
        if not 0.0 < self.vol_scale_min <= self.vol_scale_max:
            raise ValueError("需要 0 < vol_scale_min <= vol_scale_max")


@dataclass(frozen=True)
class OiEngineParams:
    stale_hours: int = 12  # 连续缺失**超过**这么多根 1H K 线即按最后有效收盘价强平
    initial_equity: float = 1.0
    btc_symbol: str = "BTC/USDT:USDT"
    periods_per_year: int = 365

    def __post_init__(self) -> None:
        if self.stale_hours < 0:
            raise ValueError("stale_hours 必须 >= 0")
        if self.initial_equity <= 0:
            raise ValueError("initial_equity 必须 > 0")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year 必须 >= 1")


def vol_scale(daily_returns: np.ndarray | list[float], sizing: OiSizing) -> tuple[int, float, float]:
    """组合波动率缩放因子 ``s_vol(t)``。返回 ``(可用完整日数, 已实现年化波动, 缩放因子)``。

    ``daily_returns`` 是决策时点 ``t`` 之前全部完整 UTC 日的日简单收益（时间升序；首日的前值取初始净值），只用到最后
    ``vol_lookback_days`` 个。完整日不足 ``vol_min_days`` 或年化波动不超过 ``VOL_EPS`` 时缩放因子为 1.0（此时已实现波动
    一律记 NaN）；否则 ``clip(vol_target_ann / sigma_ann, vol_scale_min, vol_scale_max)``。
    """
    returns = np.asarray(daily_returns, dtype=float)
    n_days = int(returns.size)
    if n_days < sizing.vol_min_days:
        return n_days, float("nan"), 1.0
    ann = float(np.std(returns[-sizing.vol_lookback_days :], ddof=1)) * math.sqrt(VOL_ANNUALIZATION_DAYS)
    if ann <= VOL_EPS:
        return n_days, ann, 1.0
    return n_days, ann, float(min(max(sizing.vol_target_ann / ann, sizing.vol_scale_min), sizing.vol_scale_max))


# --------------------------------------------------------------------------------------
# 1H K 线与 4H 信号的稠密数组
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OiBars:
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
        return pl.Series("timestamp", [self.start + timedelta(hours=i) for i in range(self.n_hours)], dtype=TS)


def _whole_hour(ts: datetime, name: str) -> None:
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{name} 必须是 UTC 整点: {ts}")


def build_oi_bars(panel: pl.DataFrame, symbols: list[str] | tuple[str, ...], start: datetime, end: datetime) -> OiBars:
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
        pl.col("symbol").is_in(list(symbols)) & is_valid_kline() & (pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)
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
    return OiBars(tuple(symbols), start, arrays["open"], arrays["high"], arrays["low"], arrays["close"], arrays["funding"])


SIGNAL_VALUE_COLUMNS: tuple[str, ...] = (
    "close", "ema_20", "atr_20", "atr_pct", "dist_ema20_atr", "oi_chg_12h", "oi_chg_24h", "oi_chg_12h_z", "funding_pct_rank_180",
    "funding_last", "delta_ratio", "stabilize_long", "stabilize_short",
)


@dataclass
class _SymbolBars:
    """某合约保留下来的 4H 柱（只含在窗口起点及之后闭合的）；``k`` 指向第一根闭合时刻不早于当前决策点的柱。"""

    close_hour: np.ndarray  # 闭合时刻在 1H 网格上的下标
    values: dict[str, np.ndarray]  # 列名 → 逐柱取值（NaN = 缺失；布尔特征记 1.0 / 0.0）
    k: int = 0


def index_signals(signals: pl.DataFrame, bars: OiBars) -> dict[str, _SymbolBars]:
    """4H 信号表 → 逐合约的稠密数组（只用 ``close_time`` 不早于窗口起点的柱，按合约升序去重校验）。"""
    out: dict[str, _SymbolBars] = {}
    if signals.height == 0:
        return out
    frame = signals.filter(
        pl.col("symbol").is_in(list(bars.symbols)) & (pl.col("close_time") >= bars.start)
    ).with_columns(((pl.col("close_time") - pl.lit(bars.start)).dt.total_hours()).cast(pl.Int64).alias("_hour"))
    for (symbol,), part in frame.sort("_hour").group_by("symbol", maintain_order=True):
        if part["_hour"].n_unique() != part.height:
            raise ValueError(f"{symbol} 的 4H 信号表里存在重复的 close_time")
        values = {name: part[name].cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(float) for name in SIGNAL_VALUE_COLUMNS}
        if SPOT_RATIO_COLUMN in part.columns:  # 阶段八：给了现货面板的实验才有这一列（NaN = 该柱现货缺失）
            values[SPOT_RATIO_COLUMN] = part[SPOT_RATIO_COLUMN].cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(float)
        out[symbol] = _SymbolBars(part["_hour"].to_numpy(), values)
    return out


def _side_name(side: int) -> str:
    return LONG if side == 1 else SHORT


# --------------------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Features:
    """开仓指令对应的 4H 柱上的特征（逐笔记录用；``atr`` 是硬止损距离的基准）。"""

    atr: float
    atr_pct: float
    dist: float
    oi_chg_12h: float
    oi_chg_24h: float
    oi_chg_12h_z: float
    funding_rank: float
    funding_last: float
    delta_ratio: float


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
    pool_rank: int
    mechanism: str
    features: _Features
    stop: float
    s_vol: float
    last_price: float
    fee_open: float
    funding_pnl: float = 0.0
    stale_hours: int = 0
    n_decision_bars: int = 0


@dataclass(frozen=True)
class _Order:
    symbol: str
    side: int
    notional: float
    weight: float
    decision_equity: float  # 定仓用的决策时点权益 E_dec（notional = weight * decision_equity）
    signal_time: datetime
    expire_time: datetime
    pool_rank: int
    mechanism: str
    features: _Features


@dataclass(frozen=True)
class OiResult:
    """一次支柱 C 回放的结果。接入统一账户时 ``ledger`` 的权益 / 现金两列是账户口径，其余各列只含本腿。"""

    start: datetime
    end: datetime
    initial_equity: float
    fee: float
    fee_taker: float
    timestamps: pl.Series
    equity: np.ndarray
    ledger: pl.DataFrame
    trades: pl.DataFrame
    vol_history: pl.DataFrame
    counts: dict[str, int]
    max_alloc_gross_leverage: float  # 有新开仓的决策时点“已有持仓 + 本批新开仓”的名义杠杆最大值（无开仓时为 0）
    max_mtm_gross_leverage: float  # 逐小时盯市名义杠杆的最大值（不随行情再平衡，会漂移）
    n_expired_opens: int
    regime_scaled_entries: int | None = None  # 阶段二十四 Track 2：被外部体制乘数缩放过的新开仓指令数（叠加对本腿关闭时为 None）
    regime_blocked_entries: int | None = None  # 阶段二十九 Track 3：被门控类乘数（= 0）拦下的新开仓候选数（叠加对本腿关闭时为 None）

    @property
    def dates(self) -> pl.Series:
        return self.timestamps.dt.date()


class StandaloneAccount:
    """独立账本（``O1 / O2``）：现金 + 本引擎的持仓浮盈。"""

    def __init__(self, initial_equity: float) -> None:
        self.cash = initial_equity

    def post(self, amount: float) -> None:
        self.cash += amount


def _is_standalone(account: Any) -> bool:
    return isinstance(account, StandaloneAccount)


class OiEngine:
    """支柱 C 引擎：只持有仓位并通过 ``account`` 记账。独立运行与挂载到统一账户共用同一套钩子。

    账户协议（统一账户 ``src/portfolio/tri_pillar.py`` 实现同名方法后即可挂载同一个引擎）：``post``（现金收支）、
    ``equity``（定仓用的总权益）、``cash_balance``、``oi_leverage_cap(engine)``（账户级额度折算成的权重上限）。
    ``account=None`` 时用独立账本。阶段七：账户若另提供 ``pillar_returns(pillar)``，``s_vol(t)`` 改用账户给出的本支柱归因日收益
    （公式不变；见 :meth:`_vol_returns`）。
    """

    def __init__(
        self, bars: OiBars, signals: pl.DataFrame, pools: dict[datetime, list[str]], rules: OiRules, sizing: OiSizing,
        engine: OiEngineParams, fee: float, *, bar_hours: int = 4, fee_taker: float | None = None, account: Any = None,
    ) -> None:
        if fee < 0 or (fee_taker is not None and fee_taker < 0):
            raise ValueError("fee 必须 >= 0")
        if bar_hours < 1 or 24 % bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时")
        self.bars, self.rules, self.sizing, self.engine = bars, rules, sizing, engine
        self.fee = fee
        self.fee_taker = fee if fee_taker is None else fee_taker
        self.bar_hours = bar_hours
        self.account = account if account is not None else StandaloneAccount(engine.initial_equity)
        self._own = _is_standalone(self.account)
        self.index = bars.symbol_index
        self.sig = index_signals(signals, bars)
        self.month_stamps = sorted(pools)
        self.pools = pools
        self.pool_ptr = 0
        self.current_pool: list[str] = []
        self.positions: dict[str, _Position] = {}
        self.pending_exits: dict[str, str] = {}  # symbol -> 离场原因（常规平仓委托）
        self.pending_opens: list[_Order] = []
        self.ledger_rows: list[tuple] = []
        self.trade_rows: list[tuple] = []
        self.vol_rows: list[tuple] = []
        self.counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
        self.max_alloc_gross = 0.0
        self.n_expired = 0
        self.cooldown_until: dict[tuple[str, str], datetime] = {}  # (symbol, side) -> 该方向最早可再开仓的时刻
        self.daily_returns: list[float] = []  # 已结束的完整 UTC 日的日简单收益（时间升序）
        self.day_close_prev = engine.initial_equity  # 上一日收盘权益（首日的前值取初始净值）
        self.day_is_full = False  # 当前自然日是否从 00:00 起完整落在窗口里
        self.scale_now = 1.0  # 当前 4H 决策点的 s_vol(t)
        # 本小时的资金流（逐小时账本用）
        self.flow_realized = 0.0
        self.flow_fees = 0.0
        self.flow_funding = 0.0
        self.flow_traded = 0.0
        # 阶段二十四 Track 2 的外部体制叠加（默认关闭：账户没有 regime_overlay 属性 / 属性为 None / 本腿不在目标里时全程不被
        # 读取，账本与阶段六 ~ 二十三逐字节相同；账户可经 bind_account 晚于构造挂载，所以两处都探针一次）
        self.regime_entries = 0  # 被体制乘数缩放过的新开仓指令数（只读计数）
        overlay = getattr(account, "regime_overlay", None) if account is not None else None
        self.regime_overlay_on = overlay is not None and "oi" in overlay.targets
        if self.regime_overlay_on:  # 阶段二十九 Track 3：门控类乘数为 0 而被拦下的新开仓候选数（叠加对本腿关闭时不出现这个键）
            self.counts["n_blocked_regime_zero"] = 0
        # 阶段八的两个开关（默认关闭：下面这些状态全程不被读写，账本与阶段六 / 七逐字节相同）
        self.spot_on = rules.require_spot_absorb
        if self.spot_on:
            if SPOT_RATIO_COLUMN not in signals.columns:
                raise ValueError(f"rules.require_spot_absorb 需要信号表带 {SPOT_RATIO_COLUMN} 列（请配置 data.spot_panel_dir）")
            self.counts["n_blocked_spot_absorb"] = 0
            self.counts["n_blocked_spot_missing"] = 0  # 其中该柱现货缺失（无匹配对或 4H 内有效小时不足）而被拦下的
        if rules.timing_mode != PER_COIN:
            self.counts.update(dict.fromkeys(TIMING_COUNT_KEYS, 0))

    # ---- 持仓的市值与名义 ----
    def unrealized(self) -> float:
        return sum(p.side * p.qty * (p.last_price - p.entry_price) for p in self.positions.values())

    def gross_notional(self) -> float:
        return sum(abs(p.qty) * p.last_price for p in self.positions.values())

    def pending_gross(self) -> float:
        """排队未成交的开仓指令的名义额合计（决策时点已分配、尚未成交的额度）。"""
        return sum(order.notional for order in self.pending_opens)

    def n_long(self) -> int:
        return sum(1 for p in self.positions.values() if p.side == 1)

    def n_short(self) -> int:
        return sum(1 for p in self.positions.values() if p.side == -1)

    def _post(self, amount: float) -> None:
        self.account.post(amount)

    def bind_account(self, account: Any) -> None:
        """挂载统一账户：独立账本与统一账户的权益 / 现金读法不同，两者一起换。"""
        self.account = account
        self._own = _is_standalone(account)
        overlay = getattr(account, "regime_overlay", None)  # 阶段二十四 Track 2：晚挂的账户也要重新探针一次
        self.regime_overlay_on = overlay is not None and "oi" in overlay.targets

    def equity(self) -> float:
        """定仓用的总权益：独立账本是自身权益；接入统一账户时是账户总权益（现金 + 现货市值 + 全部永续浮盈）。"""
        return self.account.cash + self.unrealized() if self._own else self.account.equity()

    def cash_balance(self) -> float:
        return self.account.cash if self._own else self.account.cash_balance()

    def _vol_returns(self) -> list[float]:
        """``s_vol(t)`` 用的日收益序列：独立账本与 ``"account"`` 模式用自身账本的日收益（统一账户即账户总权益）；
        独立波动率模式（阶段七，统一账户提供 ``pillar_returns``）用账户给出的本支柱归因日收益，公式不变。"""
        if hasattr(self.account, "pillar_returns"):
            return self.account.pillar_returns("oi") or self.daily_returns
        return self.daily_returns

    def _leverage_cap(self) -> float:
        """本腿总名义 / 总权益 的上限：``max_gross_leverage × s_vol``；接入统一账户时再受账户级期货保证金额度约束。"""
        cap = self.sizing.max_gross_leverage * self.scale_now
        return cap if self._own else min(cap, self.account.oi_leverage_cap(self))

    def _regime_factor(self, i: int) -> float | None:
        """阶段二十四 Track 2：统一账户的外部体制叠加对本腿新开仓的乘数 ``m_t``（关闭 / 本腿不是目标 → ``None`` = 原路径）。

        每个决策点探针一次（账户可能经 :meth:`bind_account` 晚于构造挂载）；乘数序列与回放小时轴同一原点，``i`` 即决策点的小时下标。"""
        overlay = getattr(self.account, "regime_overlay", None)
        if overlay is None or "oi" not in overlay.targets:
            return None
        return overlay.multiplier_for("oi", i)  # 阶段二十九 Track 3 起可能逐支柱合成（阶段二十四的叠加仍是 scale.multipliers）

    # ---- 成交 ----
    # ---- 阶段二十四 Track 3：成交探针（只有挂了要看成交的账户——联合层的跨支柱轧差 / 触价撮合模型——时才被调用；否则零改动）----
    def _watching(self) -> bool:
        return self.account is not None and getattr(self.account, "watch_fills", False)

    def _fill_terms(self, symbol: str, side: int, t: datetime, price: float, rate: float) -> tuple[float, float, bool]:
        return self.account.fill_terms("oi", symbol, side, t, price, rate, self.fee_taker)

    def _note_fill(
        self, symbol: str, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float, ideal_notional: float
    ) -> None:
        if self._watching():  # 没挂账户 / 账户不看成交（统一账户、三支柱账户）：不报
            self.account.note_fill("oi", symbol, side, qty, price, rate, at_open, open_price, ideal_notional, self.fee)

    def open_position(self, order: _Order, t: datetime, price: float) -> None:
        open_price, rate, at_open = price, self.fee, True
        if self._watching():  # 阶段二十四 Track 3 (C)：maker 档的触价撮合模型（回退时按 close 成交，数量按成交价重算）
            price, rate, at_open = self._fill_terms(order.symbol, order.side, t, price, rate)
        fee = order.notional * rate
        stop = price - self.rules.stop_k_atr * order.features.atr if order.side == 1 else price + self.rules.stop_k_atr * order.features.atr
        self._post(-fee)
        self.flow_fees += fee
        self.flow_traded += order.notional
        qty = order.notional / price
        self.positions[order.symbol] = _Position(
            symbol=order.symbol, side=order.side, qty=qty, entry_price=price, entry_time=t,
            signal_time=order.signal_time, notional=order.notional, weight=order.weight, equity_at_entry=order.decision_equity,
            pool_rank=order.pool_rank, mechanism=order.mechanism, features=order.features, stop=stop, s_vol=self.scale_now,
            last_price=price, fee_open=fee,
        )
        self._note_fill(order.symbol, order.side, qty, price, rate, at_open, open_price, abs(order.notional))  # 阶段二十四 Track 3：开仓成交报给账户（按名义下单）

    def close_position(self, pos: _Position, t: datetime, price: float, reason: str) -> None:
        urgent = reason in URGENT_EXITS
        rate = self.fee_taker if urgent else self.fee  # 硬止损 / 缺线强平按紧急费率（缺省与常规档相同）
        open_price, at_open = price, True
        if not urgent and pos.qty != 0.0 and self._watching():  # 阶段二十四 Track 3 (C)：常规平仓的触价撮合（紧急平仓价格与费率不变）
            price, rate, at_open = self._fill_terms(pos.symbol, -pos.side, t, price, rate)
        realized = pos.side * pos.qty * (price - pos.entry_price)
        fee_now = pos.qty * price * rate
        self._post(realized - fee_now)
        self.flow_realized += realized
        self.flow_fees += fee_now
        self.flow_traded += pos.qty * price
        if not urgent and pos.qty != 0.0:  # 阶段二十四 Track 3：常规平仓成交报给账户（轧差配对 / 触价模型计数）
            self._note_fill(pos.symbol, -pos.side, pos.qty, price, rate, at_open, open_price, abs(pos.qty) * open_price)
        del self.positions[pos.symbol]
        self.pending_exits.pop(pos.symbol, None)
        if reason == EXIT_STOP and self.rules.cooldown_bars:
            self.cooldown_until[(pos.symbol, _side_name(pos.side))] = t + timedelta(hours=self.rules.cooldown_bars * self.bar_hours)
        self.trade_rows.append(self._trade_row(pos, t, price, reason, False, realized, fee_now))
        self.counts[EXIT_COUNTS[reason]] += 1

    def _trade_row(
        self, pos: _Position, t: datetime, price: float, reason: str, is_open: bool, price_pnl: float, fee_exit: float
    ) -> tuple:
        f = pos.features
        return (
            pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.entry_price, t, price, pos.notional / pos.entry_price,
            pos.notional, pos.weight, pos.equity_at_entry, pos.pool_rank, pos.mechanism, f.atr, f.atr_pct, f.dist, f.oi_chg_12h,
            f.oi_chg_24h, f.oi_chg_12h_z, f.funding_rank, f.funding_last, f.delta_ratio, pos.stop, (t - pos.entry_time) / HOUR,
            pos.n_decision_bars, pos.s_vol, reason, is_open, price_pnl, pos.fee_open, fee_exit, pos.funding_pnl,
            price_pnl - pos.fee_open - fee_exit + pos.funding_pnl,
        )

    # ---- 钩子 0：小时开始 ----
    def on_hour_begin(self, t: datetime, i: int) -> None:
        """月初刷新当月币池（只保留行情数组里有的合约），并清空本小时的资金流。"""
        while self.pool_ptr < len(self.month_stamps) and self.month_stamps[self.pool_ptr] <= t:
            self.current_pool = [s for s in self.pools[self.month_stamps[self.pool_ptr]] if s in self.index]
            self.pool_ptr += 1
        self.flow_realized = self.flow_fees = self.flow_funding = self.flow_traded = 0.0

    # ---- 钩子 1：4H 决策 ----
    def _bar_closing_now(self, symbol: str, i: int) -> int | None:
        """合约恰在时刻 ``i`` 闭合的 4H 柱的下标；没有则返回 None（推进该合约的柱指针）。"""
        sg = self.sig[symbol]
        while sg.k < sg.close_hour.size and sg.close_hour[sg.k] < i:
            sg.k += 1
        if sg.k < sg.close_hour.size and sg.close_hour[sg.k] == i:
            return sg.k
        return None

    def _long_signal(self, values: dict[str, np.ndarray], b: int) -> bool:
        """机制 A：超跌偏离 + 杠杆强制出清 + 多头拥挤已释放 + 企稳确认（任一项缺值即不成立）。

        阶段八的 ``require_spot_absorb`` 不在这里：它是信号之后的一道过滤（:meth:`_size_entries`），机制 A 的计数口径不变。
        """
        rules = self.rules
        return (
            values["dist_ema20_atr"][b] <= rules.dist_long
            and values["oi_chg_12h"][b] <= rules.oi_chg_long
            and values["oi_chg_12h_z"][b] <= rules.z_long
            and values["funding_pct_rank_180"][b] <= rules.funding_rank_long
            and values["stabilize_long"][b] == 1.0
        )

    def _short_signal(self, values: dict[str, np.ndarray], b: int) -> bool:
        """机制 B：超买急拉 + 杠杆拥挤激增 + 极端正费率拥挤 + 动能衰竭确认（任一项缺值即不成立）。"""
        rules = self.rules
        return (
            values["dist_ema20_atr"][b] >= rules.dist_short
            and values["oi_chg_24h"][b] >= rules.oi_chg_short
            and values["funding_pct_rank_180"][b] >= rules.funding_rank_short
            and values["funding_last"][b] > rules.funding_last_short
            and values["stabilize_short"][b] == 1.0
            and values["delta_ratio"][b] < 0.0
        )

    def _manage_positions(self, t: datetime, i: int) -> None:
        """(b) 持仓：均值回归止盈或持仓满时限 → 排队平仓。"""
        for symbol in list(self.positions):
            pos = self.positions[symbol]
            if symbol in self.sig:
                b = self._bar_closing_now(symbol, i)
                if b is not None:  # 缺线被跳过的柱不触发止盈判定，只推进柱指针
                    values = self.sig[symbol].values
                    pos.n_decision_bars += 1
                    close, ema = values["close"][b], values["ema_20"][b]
                    current = self.pending_exits.get(symbol)
                    if pos.side * (close - ema) >= 0.0:
                        if current != EXIT_TIME:
                            self.pending_exits[symbol] = EXIT_TP
                    elif current == EXIT_TP:
                        del self.pending_exits[symbol]  # 止盈条件消失：撤销尚未成交的止盈委托
            if symbol not in self.pending_exits and (t - pos.entry_time) >= self.rules.max_hold_bars * self.bar_hours * HOUR:
                self.pending_exits[symbol] = EXIT_TIME

    def _timing_candidates(self, t: datetime, i: int) -> list[tuple[float, int, str, int, dict[str, np.ndarray], int]]:
        """阶段八 ``btc_eth_breadth``（``rules.timing_mode``）：本决策点的择时候选开仓（见模块文档）。

        ``flush_breadth`` = 当月币池内恰在此刻闭合的 4H 柱满足机制 A 全部条件的合约数（只看信号，不论是否已持仓、是否在冷静期）；
        不足 ``timing_min_breadth`` 时返回空（本决策点不开任何仓）。达标时择时名单里空仓的合约各生成一个候选，排序名次：在当月币池
        里的取币池名次，不在的记“币池人数 + 名单内序号”。
        """
        rules, counts = self.rules, self.counts
        breadth = 0
        for symbol in self.current_pool:
            if symbol not in self.sig:
                continue
            b = self._bar_closing_now(symbol, i)
            if b is not None and self._long_signal(self.sig[symbol].values, b):
                breadth += 1
        counts["max_timing_breadth"] = max(counts["max_timing_breadth"], breadth)
        if breadth < rules.timing_min_breadth:
            return []
        counts["n_timing_triggers"] += 1
        rank_of = {symbol: rank for rank, symbol in enumerate(self.current_pool, start=1)}
        out: list[tuple[float, int, str, int, dict[str, np.ndarray], int]] = []
        for order, symbol in enumerate(rules.timing_symbols, start=1):
            if symbol in self.positions or symbol not in self.sig:
                continue
            b = self._bar_closing_now(symbol, i)
            if b is None:
                continue
            counts["n_signal_long"] += 1
            if rules.cooldown_bars and t < self.cooldown_until.get((symbol, LONG), t):
                counts["n_blocked_cooldown"] += 1
                continue
            values = self.sig[symbol].values
            out.append((values["dist_ema20_atr"][b], rank_of.get(symbol, len(self.current_pool) + order), symbol, 1, values, b))
        return out

    def _size_entries(self, t: datetime, i: int) -> None:
        """(c) 当月币池内、空仓的合约上的入场信号：先过同向冷静期，再按 ``|dist_ema20_atr|`` 降序分配名额与杠杆。

        阶段八 ``rules.timing_mode: btc_eth_breadth`` 时候选改由 :meth:`_timing_candidates` 给出（单币上限换成择时上限），其余相同。
        阶段二十四 Track 2：叠加命中时新开仓目标权重再乘以外部体制乘数 ``m_t``（只动新开仓）。
        """
        rules, sizing, counts = self.rules, self.sizing, self.counts
        equity = self.equity()
        if not self.current_pool or equity <= 0:
            return
        regime_m = self._regime_factor(i)
        candidates: list[tuple[float, int, str, int, dict[str, np.ndarray], int]] = []
        cap_single, mechanism = sizing.max_single_weight, MECH_LONG
        if rules.timing_mode == BTC_ETH_BREADTH:  # 阶段八：纯大盘择时（默认 per_coin 不走这一支）
            candidates, cap_single, mechanism = self._timing_candidates(t, i), rules.timing_max_single_weight, MECH_TIMING
        else:
            for rank, symbol in enumerate(self.current_pool, start=1):
                if symbol in self.positions or symbol not in self.sig:
                    continue
                b = self._bar_closing_now(symbol, i)
                if b is None:
                    continue
                values = self.sig[symbol].values
                if self._long_signal(values, b):
                    side, mechanism, key = 1, MECH_LONG, "n_signal_long"
                elif rules.allow_short and self._short_signal(values, b):
                    side, mechanism, key = -1, MECH_SHORT, "n_signal_short"
                else:
                    continue
                counts[key] += 1
                if self.spot_on and side == 1 and not values[SPOT_RATIO_COLUMN][b] > 0.0:
                    counts["n_blocked_spot_absorb"] += 1  # 阶段八：机制 A 的现货承接过滤（该柱现货缺失同样不放行）
                    ratio = values[SPOT_RATIO_COLUMN][b]
                    counts["n_blocked_spot_missing"] += int(ratio != ratio)
                    continue
                if rules.cooldown_bars and t < self.cooldown_until.get((symbol, _side_name(side)), t):
                    counts["n_blocked_cooldown"] += 1
                    continue
                candidates.append((values["dist_ema20_atr"][b], rank, symbol, side, values, b))
        if not candidates:
            return
        candidates.sort(key=lambda item: (-abs(item[0]), item[1]))  # |dist| 降序；并列按币池名次（ADV 降序）
        cap, gross = self._leverage_cap(), self.gross_notional() / equity
        room_positions = rules.max_positions - len(self.positions)
        allocated = 0.0
        for dist, rank, symbol, side, values, b in candidates:
            if room_positions <= 0:
                counts["n_blocked_positions"] += 1
                continue
            atr, atr_pct = values["atr_20"][b], values["atr_pct"][b]
            if not atr_pct > 0.0:  # ATR 为 0 / 缺失时无法按止损距离定仓
                counts["n_blocked_zero_atr"] += 1
                continue
            target = min(sizing.risk_per_trade / (rules.stop_k_atr * atr_pct), cap_single) * self.scale_now
            if regime_m is not None:  # 阶段二十四 Track 2：新开仓目标权重 × 外部体制乘数（只动新开仓，不碰止盈 / 止损 / 时间止损）
                if not regime_m > 0.0:  # 阶段二十九 Track 3：门控类乘数为 0 → 这个候选不新开仓
                    counts["n_blocked_regime_zero"] = counts.get("n_blocked_regime_zero", 0) + 1
                    continue
                target *= regime_m
                self.regime_entries += 1
            avail = cap - gross - allocated
            if avail <= 0.0:
                counts["n_blocked_leverage"] += 1
                continue
            weight = min(target, avail)
            allocated += weight
            room_positions -= 1
            self.pending_opens.append(
                _Order(
                    symbol=symbol, side=side, notional=weight * equity, weight=weight, decision_equity=equity, signal_time=t,
                    expire_time=t + timedelta(hours=self.bar_hours), pool_rank=rank, mechanism=mechanism,
                    features=_Features(
                        atr=atr, atr_pct=atr_pct, dist=dist, oi_chg_12h=values["oi_chg_12h"][b], oi_chg_24h=values["oi_chg_24h"][b],
                        oi_chg_12h_z=values["oi_chg_12h_z"][b], funding_rank=values["funding_pct_rank_180"][b],
                        funding_last=values["funding_last"][b], delta_ratio=values["delta_ratio"][b],
                    ),
                )
            )
        if allocated > 0.0:  # 只记确有新开仓的决策点：已有持仓 + 本批新开仓的名义杠杆，受杠杆上限约束
            self.max_alloc_gross = max(self.max_alloc_gross, gross + allocated)

    def on_decided(self, t: datetime, i: int) -> None:
        """4H 决策点：作废到期的开仓指令 → 更新 ``s_vol(t)`` → 持仓离场判定 → 新开仓分配（只排队，不动现金）。"""
        if t.hour % self.bar_hours:
            return
        self.counts["n_decisions"] += 1
        kept = [order for order in self.pending_opens if order.expire_time > t]
        self.n_expired += len(self.pending_opens) - len(kept)
        self.pending_opens = kept
        n_days, ann, self.scale_now = vol_scale(self._vol_returns(), self.sizing)  # 只看 t 之前已结束的完整日
        self.vol_rows.append((t, n_days, ann, self.scale_now))
        self._manage_positions(t, i)
        self._size_entries(t, i)

    # ---- 钩子 2 / 3：开盘成交（先减后加）----
    def _has_bar(self, j: int, i: int) -> bool:
        return not np.isnan(self.bars.close[j, i])

    def on_open_reduce(self, t: datetime, i: int) -> None:
        """排队的平仓按 1H ``open`` 成交；该小时没有有效 K 线的委托顺延到之后第一根有效 K 线。"""
        for symbol in list(self.pending_exits):
            j = self.index[symbol]
            if self._has_bar(j, i):
                self.close_position(self.positions[symbol], t, float(self.bars.open[j, i]), self.pending_exits.pop(symbol))

    def on_open_increase(self, t: datetime, i: int) -> None:
        """排队的新开仓按 1H ``open`` 成交，随后做本小时的盘中硬止损（先于资金费结算）。"""
        for order in list(self.pending_opens):
            j = self.index[order.symbol]
            if self._has_bar(j, i):
                self.open_position(order, t, float(self.bars.open[j, i]))
                self.pending_opens.remove(order)
        self._intraday_stop(t, i)

    def _intraday_stop(self, t: datetime, i: int) -> None:
        """盘中硬止损：按 1H low / high 逐小时检查，跳空时按更差的开盘价成交；刚在本小时开盘建仓的仓位同样适用。"""
        for symbol in list(self.positions):
            pos = self.positions[symbol]
            j = self.index[symbol]
            if not self._has_bar(j, i):
                continue
            if pos.side == 1 and self.bars.low[j, i] <= pos.stop:
                self.close_position(pos, t, min(float(self.bars.open[j, i]), pos.stop), EXIT_STOP)
            elif pos.side == -1 and self.bars.high[j, i] >= pos.stop:
                self.close_position(pos, t, max(float(self.bars.open[j, i]), pos.stop), EXIT_STOP)

    # ---- 钩子 4：资金费结算 ----
    def on_settled(self, t: datetime, i: int) -> None:
        for pos in self.positions.values():
            j = self.index[pos.symbol]
            rate = self.bars.funding[j, i]
            if rate == rate and rate != 0.0:
                pnl = -pos.side * pos.qty * self.bars.close[j, i] * rate
                pos.funding_pnl += pnl
                self._post(pnl)
                self.flow_funding += pnl

    # ---- 钩子 5：盯市、缺线保护与账本 ----
    def on_hour_end(self, t: datetime, i: int) -> None:
        for symbol in list(self.positions):
            pos = self.positions[symbol]
            j = self.index[symbol]
            price = self.bars.close[j, i]
            if not np.isnan(price):
                pos.last_price = float(price)
                pos.stale_hours = 0
            else:
                pos.stale_hours += 1
            if pos.stale_hours > self.engine.stale_hours:
                self.close_position(pos, t, pos.last_price, EXIT_STALE)
        self.counts["max_positions_held"] = max(self.counts["max_positions_held"], len(self.positions))  # 每小时收盘后的实际持仓数
        equity, gross, cash = self.equity(), self.gross_notional(), self.cash_balance()
        self.ledger_rows.append((
            t, equity, cash, equity - cash, gross, gross / equity if equity > 0 else float("nan"),
            self.n_long(), self.n_short(), self.flow_realized, self.flow_fees, self.flow_funding, self.flow_traded,
        ))
        # 日界：把刚结束的 UTC 自然日记入日收益序列（窗口内不从 00:00 起的头一天、以及没走到 23:00 的末天不算完整日）
        if t.hour == 0 or i == 0:
            self.day_is_full = t.hour == 0
        if t.hour == 23 or i + 1 == self.bars.n_hours:
            if self.day_is_full:
                self.daily_returns.append(equity / self.day_close_prev - 1.0)
            self.day_close_prev = equity

    def finish(self, end_time: datetime) -> None:
        """窗口结束时仍未平仓的仓位按最后有效 close 入表（``is_open``），不计平仓费。"""
        for pos in self.positions.values():
            pnl = pos.side * pos.qty * (pos.last_price - pos.entry_price)
            self.trade_rows.append(self._trade_row(pos, end_time, pos.last_price, EXIT_OPEN, True, pnl, 0.0))

    def result(self) -> OiResult:
        """把引擎状态整理成 :class:`OiResult`（须在 :meth:`finish` 之后调用）。"""
        ledger = pl.DataFrame(self.ledger_rows, schema=LEDGER_SCHEMA, orient="row")
        leverage = ledger["gross_leverage"].to_numpy() if ledger.height else np.array([], dtype=float)
        finite = leverage[np.isfinite(leverage)]
        return OiResult(
            start=self.bars.start, end=self.bars.end, initial_equity=self.engine.initial_equity, fee=self.fee,
            fee_taker=self.fee_taker, timestamps=ledger["timestamp"] if ledger.height else self.bars.timestamps,
            equity=ledger["equity"].to_numpy() if ledger.height else np.full(self.bars.n_hours, self.engine.initial_equity),
            ledger=ledger, trades=pl.DataFrame(self.trade_rows, schema=TRADE_SCHEMA, orient="row"),
            vol_history=pl.DataFrame(self.vol_rows, schema=VOL_HISTORY_SCHEMA, orient="row"), counts=dict(self.counts),
            max_alloc_gross_leverage=self.max_alloc_gross, max_mtm_gross_leverage=float(finite.max()) if finite.size else float("nan"),
            n_expired_opens=self.n_expired, regime_scaled_entries=self.regime_entries if self.regime_overlay_on else None,
            regime_blocked_entries=self.counts.get("n_blocked_regime_zero", 0) if self.regime_overlay_on else None,
        )


def run_oi_backtest(
    bars: OiBars, signals: pl.DataFrame, pools: dict[datetime, list[str]], rules: OiRules, sizing: OiSizing, engine: OiEngineParams,
    fee: float, *, bar_hours: int = 4, fee_taker: float | None = None,
) -> OiResult:
    """单支柱回放（``O1 / O2``）：在 ``[bars.start, bars.end]`` 的 1H 整点网格上逐小时推进（事件顺序见模块文档）。

    Args:
        bars: 样本外窗口内各合约的有效 1H K 线（:func:`build_oi_bars`），须覆盖币池成员。
        signals: 4H 信号表（:func:`src.oi_rev.signals.compute_signals`），只用 ``close_time`` 不早于窗口起点的柱。
        pools: ``month_start -> 当月币池成员``（按 ADV 降序；:func:`src.oi_rev.universe.pool_members`）。
        fee: 常规调仓的单边综合摩擦（手续费 + 滑点）。
        bar_hours: 信号柱长度（决策点间隔）。
        fee_taker: 硬止损 / 缺线强平这类紧急平仓的费率；``None`` = 与 ``fee`` 相同。
    """
    runner = OiEngine(bars, signals, pools, rules, sizing, engine, fee, bar_hours=bar_hours, fee_taker=fee_taker)
    for i in range(bars.n_hours):
        t = bars.start + i * HOUR
        runner.on_hour_begin(t, i)
        runner.on_decided(t, i)
        runner.on_open_reduce(t, i)
        runner.on_open_increase(t, i)
        runner.on_settled(t, i)
        runner.on_hour_end(t, i)
    runner.finish(bars.end + HOUR)
    return runner.result()


__all__ = [
    "BTC_ETH_BREADTH", "COUNT_KEYS", "EXIT_COUNTS", "EXIT_OPEN", "EXIT_REASONS", "EXIT_STALE", "EXIT_STOP", "EXIT_TIME", "EXIT_TP", "HOUR",
    "LEDGER_SCHEMA", "LONG", "MECH_LONG", "MECH_SHORT", "MECH_TIMING", "PER_COIN", "SHORT", "SIGNAL_VALUE_COLUMNS", "TIMING_COUNT_KEYS",
    "TIMING_MODES", "TIMING_SYMBOLS", "TS", "TRADE_SCHEMA", "URGENT_EXITS", "VOL_HISTORY_SCHEMA", "OiBars", "OiEngine", "OiEngineParams",
    "OiResult", "OiRules", "OiSizing", "StandaloneAccount", "build_oi_bars", "index_signals", "run_oi_backtest", "vol_scale",
]
