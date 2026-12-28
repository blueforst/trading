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

Stage 2 可选规则（docs/PHASE4_STAGE2_SPEC.md 第 1–2 节；默认全部关闭，关闭时账本与 Stage 1 逐字节相同）
----------------------------------------------------------------------------------------------------
* **组合目标波动率缩放**：每个 4H 决策点 ``t`` 只用**严格早于 ``t`` 所在 UTC 自然日**的完整日收盘权益（每日 23:00 的权益），
  取最近 ``vol_lookback_days`` 个日简单收益的样本标准差（ddof=1）× √365 得到已实现年化波动，缩放因子
  ``s_vol(t) = clip(vol_target_ann / sigma_ann, vol_scale_min, vol_scale_max)``；完整日不足 ``vol_min_days`` 或波动为 0 时取 1.0。
  本批新开仓的目标权重乘以 ``s_vol(t)``，有效总杠杆上限同时缩放为 ``max_gross_leverage * s_vol(t)``；已有持仓不再平衡。
* **止损后冷静期** ``cooldown_bars``：某合约某方向以止损离场后，``cooldown_bars * bar_hours`` 小时内该合约不能在同一方向重新开仓。
* **入场过滤**：``require_delta_confirm``（主动买卖失衡须与方向同号）、``min_er_20``（效率比下限）、``max_extension_atr``
  （顺方向的价格乖离上限）；``crowd_multiplier = 0`` 时命中拥挤阈值直接跳过。过滤项缺值（NaN）一律不开仓。
* **分批止盈 + 推保本** ``partial_tp_r`` / ``partial_tp_frac`` / ``move_stop_to_be``：盘中先判止损（保守优先），未触发止损且
  尚未分批止盈时，持多 ``high >= P_tp``（持空 ``low <= P_tp``）按限价 ``P_tp`` 平掉一部分，剩余仓位的止损线单调收紧到保本位。
* **外部入场权重乘数** ``entry_multipliers``：``(symbol, signal_time, side) -> meta_mult ∈ [0, 1]``。提供时每个候选开仓指令都
  要查表：目标权重再乘以 ``meta_mult``；未查到或 ``meta_mult <= 0`` 则跳过。引擎不关心乘数的来源（分支二经数据文件接入）。

阶段七可选规则（docs/PHASE7_RISK_PARITY_SPEC.md 2.1 / 2.3；默认全部关闭，关闭时账本与阶段四 / 五 / 六逐字节相同）
----------------------------------------------------------------------------------------------------
* **大盘体制门控做空** ``short_btc_regime_gate``：开启后只在**刚闭合**的 4H 柱上 ``BTC_close < EMA(BTC_close)`` 时才允许新开空单
  （慢速 EMA 见 :func:`src.cta.signals.btc_regime`，``short_btc_ema_bars`` 根 4H 柱）；BTC 当根缺失或慢速均线还在预热期（NaN）时
  不允许新开空单。已持有的空单不因 BTC 重新站上均线而强平，多单逻辑完全不变。只在离散模式下可用。
* **独立波动率定仓**：统一账户若提供 ``pillar_returns(pillar)``（阶段七 ``s_vol_source = "pillar"``），``s_vol(t)`` 改用账户给出的
  本支柱归因日收益，公式不变；独立账本与 ``"account"`` 模式仍用自身账本（统一账户即账户总权益）的日收益。

阶段八可选规则（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1；默认关闭，关闭时账本与阶段四 ~ 七逐字节相同）
----------------------------------------------------------------------------------------------------
* **现货主动订单流确认** ``require_spot_delta_confirm``：信号表表尾带可选列 ``spot_delta_ratio``（:func:`src.cta.signals.add_spot_delta`，
  刚闭合 4H 柱上的现货 ``(2 · 主动买入成交额 − 成交额) / 成交额``）时，做多另要求它 ``> 0``、做空另要求它 ``< 0``；该柱现货缺失（null）
  一律不放行。只在离散模式下可用；开关关闭时引擎不读这一列。

阶段二十四 Track 2 可选规则（docs/PHASE24_REGISTER.md 第 3.5 节；默认关闭，关闭时账本与阶段四 ~ 二十三逐字节相同）
----------------------------------------------------------------------------------------------------
* **外部体制叠加**：统一账户持有 ``regime_overlay``（外部因果 Regime 的逐小时乘数序列 ``m_t ∈ [0.50, 1.00]`` + 目标支柱）时，
  CTA 腿在每个 4H 决策点把**本批新开仓**的目标权重乘以 ``m_t``——与 ``entry_multipliers`` / ``s_vol`` 同一乘数口径（``target *= m_t``）；
  已有持仓的吊灯止损、保本、分批止盈、趋势衰减退出与缺线强平一律不碰。账户没有 ``regime_overlay`` 属性（独立账本与阶段五 ~ 二十三
  的统一账户）或该属性为 ``None``（关闭）时读不到乘数，账本逐字节不变。连续模式（``mode = "continuous"``）不实现，叠加命中即报错。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .signals import SPOT_RATIO_COLUMN, btc_regime, is_valid_bar

if TYPE_CHECKING:  # 仅用于类型标注；运行时惰性导入，避免循环导入
    from .continuous import ContinuousParams

LONG, SHORT = "long", "short"
MODES: tuple[str, ...] = ("discrete", "continuous")  # 规则模式（阶段五新增；默认 discrete，行为与 Stage 1 / Stage 2 逐字节相同）
EXIT_STOP, EXIT_DECAY, EXIT_STALE, EXIT_OPEN = "stop", "trend_decay", "delisted_or_stale", "open"
EXIT_REASONS: tuple[str, ...] = (EXIT_STOP, EXIT_DECAY, EXIT_STALE, EXIT_OPEN)
URGENT_EXITS: frozenset[str] = frozenset({EXIT_STOP, EXIT_STALE})  # 按 Taker 费率成交的紧急平仓（止损 / 缺线强平）
HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
VOL_ANNUALIZATION_DAYS = 365.0  # 组合目标波动率：日收益波动按 √365 年化（与日权益绩效口径一致）
VOL_EPS = 1e-8  # 已实现年化波动不超过它时缩放因子取 1.0
MULTIPLIER_KEYS: tuple[str, ...] = ("symbol", "signal_time", "side")

TRADE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "side": pl.String,
    "signal_time": TS,  # 产生开仓指令的 4H 柱闭合时刻
    "entry_time": TS,
    "entry_price": pl.Float64,
    "exit_time": TS,  # 未平仓时为窗口末尾
    "exit_price": pl.Float64,  # 最后一次平仓的成交价（分批止盈的仓位记剩余仓位离场的那一次）
    "qty": pl.Float64,  # 建仓数量（分批止盈的仓位仍记原单数量）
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
    "price_pnl": pl.Float64,  # 分批止盈时为各次平仓的价格损益之和
    "fee_open": pl.Float64,
    "fee_exit": pl.Float64,  # 分批止盈时为各次平仓费之和
    "funding_pnl": pl.Float64,
    "net_pnl": pl.Float64,
    "partial_tp_hit": pl.Boolean,  # Stage 2：这笔持仓是否触发过分批止盈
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
VOL_HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": TS,  # 4H 决策时刻 t
    "n_days": pl.Int64,  # 此时可用的完整 UTC 日数（严格早于 t 所在自然日）
    "vol_ann": pl.Float64,  # 由最近 vol_lookback_days 个日收益算出的已实现年化波动（不足 vol_min_days 时为 NaN）
    "scale": pl.Float64,  # 本批新开仓实际使用的缩放因子 s_vol(t)
}
ENTRY_COUNT_KEYS: tuple[str, ...] = (
    "n_candidates",  # 满足突破 + 动量同向的候选开仓数（进入过滤之前）
    "n_blocked_cooldown",
    "n_blocked_delta",
    "n_blocked_er",
    "n_blocked_extension",
    "n_blocked_crowd_zero",
    "n_blocked_no_multiplier",  # 乘数表里查不到
    "n_blocked_zero_multiplier",  # 查到的 meta_mult <= 0
)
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
    """交易规则（docs/PHASE4_CTA_SPEC.md 2.3；Stage 2 的可选项见 docs/PHASE4_STAGE2_SPEC.md 2.2，默认全部关闭）。

    ``mode``（阶段五，docs/PHASE5_DUAL_PILLAR_SPEC.md 2.2）：``"discrete"`` = 离散突破 CTA（默认，本类的全部行为）；
    ``"continuous"`` = 连续预测 + 惰性缓冲带 CTA（:mod:`src.cta.continuous`，常数见 :class:`ContinuousParams`，
    不使用本类里的 ``k_atr`` / 资金费率防拥挤 / 三道入场过滤 / 分批止盈）。
    """

    allow_short: bool = True
    k_atr: float = 3.0
    funding_crowd_guard: bool = False
    crowd_long_threshold: float = 0.0005
    crowd_short_threshold: float = -0.0003
    crowd_multiplier: float = 0.5
    cooldown_bars: int = 0  # 止损后同方向冷静期（根 4H 柱）；0 = 关闭
    require_delta_confirm: bool = False  # 入场方向须与主动买卖失衡 delta_ratio 同号
    min_er_20: float | None = None  # 开仓要求的考夫曼效率比下限；None = 关闭
    max_extension_atr: float | None = None  # 顺方向价格乖离（EMA20-ATR 距离）的上限；None = 关闭
    partial_tp_r: float | None = None  # 分批止盈触发距离（初始风险单位 R 的倍数）；None = 关闭
    partial_tp_frac: float = 0.5  # 分批止盈平掉的仓位比例
    move_stop_to_be: bool = True  # 分批止盈后把剩余仓位的止损线推到保本位
    mode: str = "discrete"
    short_btc_regime_gate: bool = False  # 阶段七：BTC 收在慢速 EMA 之下才允许新开空单（默认关闭）
    short_btc_ema_bars: int = 120  # 慢速 EMA 的 4H 柱数（120 根 = 20 天）
    require_spot_delta_confirm: bool = False  # 阶段八：入场上另要求信号柱的现货主动买卖失衡与方向同号（默认关闭）

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode 只能是 {MODES} 之一，得到 {self.mode!r}")
        if self.short_btc_ema_bars < 2:
            raise ValueError("short_btc_ema_bars 必须 >= 2")
        if self.short_btc_regime_gate and self.mode != "discrete":
            raise ValueError("short_btc_regime_gate 只在离散模式（mode = discrete）下实现")
        if self.require_spot_delta_confirm and self.mode != "discrete":
            raise ValueError("require_spot_delta_confirm 只在离散模式（mode = discrete）下实现")
        if self.k_atr <= 0:
            raise ValueError("k_atr 必须 > 0")
        if self.crowd_long_threshold <= 0 or self.crowd_short_threshold >= 0:
            raise ValueError("crowd_long_threshold 必须 > 0，crowd_short_threshold 必须 < 0")
        if not 0.0 <= self.crowd_multiplier <= 1.0:
            raise ValueError("crowd_multiplier 必须在 [0, 1] 内")
        if self.cooldown_bars < 0:
            raise ValueError("cooldown_bars 必须 >= 0")
        if self.min_er_20 is not None and not 0.0 <= self.min_er_20 <= 1.0:
            raise ValueError("min_er_20 必须在 [0, 1] 内（效率比的取值范围）")
        if self.max_extension_atr is not None and self.max_extension_atr <= 0:
            raise ValueError("max_extension_atr 必须 > 0")
        if self.partial_tp_r is not None and self.partial_tp_r <= 0:
            raise ValueError("partial_tp_r 必须 > 0")
        if not 0.0 < self.partial_tp_frac < 1.0:
            raise ValueError("partial_tp_frac 必须在 (0, 1) 内")


@dataclass(frozen=True)
class SizingParams:
    """ATR 等风险定仓与杠杆约束（docs/PHASE4_CTA_SPEC.md 3.1）与因果组合目标波动率缩放（Stage 2，默认关闭）。"""

    risk_per_trade: float = 0.008
    max_coin_weight: float = 0.25
    max_gross_leverage: float = 1.5
    min_alloc_weight: float = 0.05
    vol_target_ann: float | None = None  # 年化目标波动；None = 关闭（行为与 Stage 1 逐字节相同）
    vol_lookback_days: int = 30  # 回看的完整 UTC 日数
    vol_min_days: int = 20  # 完整日不足这个数时缩放因子取 1.0
    vol_scale_min: float = 0.25
    vol_scale_max: float = 1.0

    def __post_init__(self) -> None:
        if self.risk_per_trade <= 0 or self.max_coin_weight <= 0:
            raise ValueError("risk_per_trade 与 max_coin_weight 必须 > 0")
        if self.max_gross_leverage <= 0 or not 0 < self.min_alloc_weight <= self.max_gross_leverage:
            raise ValueError("需要 max_gross_leverage > 0 且 0 < min_alloc_weight <= max_gross_leverage")
        if self.vol_target_ann is not None:
            if self.vol_target_ann <= 0:
                raise ValueError("vol_target_ann 必须 > 0")
            if self.vol_lookback_days < 2 or self.vol_min_days < 2:
                raise ValueError("vol_lookback_days 与 vol_min_days 必须 >= 2（样本标准差至少要两个日收益）")
            if self.vol_min_days > self.vol_lookback_days:
                raise ValueError("vol_min_days 不能超过 vol_lookback_days")
            if not 0.0 < self.vol_scale_min <= self.vol_scale_max:
                raise ValueError("需要 0 < vol_scale_min <= vol_scale_max")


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


def vol_scale(daily_returns: np.ndarray | list[float], sizing: SizingParams) -> tuple[int, float, float]:
    """组合目标波动率缩放因子 ``s_vol(t)``（docs/PHASE4_STAGE2_SPEC.md 第 1 节）。返回 ``(可用完整日数, 已实现年化波动, 缩放因子)``。

    ``daily_returns`` 是决策时点 ``t`` 之前全部完整 UTC 日的日简单收益（时间升序；首日的前值取初始权益），只用得到最后
    ``vol_lookback_days`` 个。缩放未开启、完整日不足 ``vol_min_days`` 或年化波动不超过 ``VOL_EPS`` 时缩放因子为 1.0
    （此时已实现波动一律记 NaN）；否则 ``clip(vol_target_ann / sigma_ann, vol_scale_min, vol_scale_max)``。
    """
    returns = np.asarray(daily_returns, dtype=float)
    n_days = int(returns.size)
    if sizing.vol_target_ann is None or n_days < sizing.vol_min_days:
        return n_days, float("nan"), 1.0
    ann = float(np.std(returns[-sizing.vol_lookback_days :], ddof=1)) * math.sqrt(VOL_ANNUALIZATION_DAYS)
    if ann <= VOL_EPS:
        return n_days, ann, 1.0
    return n_days, ann, float(min(max(sizing.vol_target_ann / ann, sizing.vol_scale_min), sizing.vol_scale_max))


def _epoch_ms(ts: datetime) -> int:
    """时刻 → UTC 纪元毫秒（整数，无浮点误差）；乘数表的 (symbol, signal_time, side) 键用它比较。"""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return (ts - EPOCH) // timedelta(milliseconds=1)


def entry_multiplier_map(frame: pl.DataFrame) -> dict[tuple[str, int, str], float]:
    """外部入场权重乘数表 ``(symbol, signal_time, side, meta_mult)`` → 查表字典 ``(symbol, 纪元毫秒, side) -> meta_mult``。

    键不能重复；``meta_mult`` 必须是 ``[0, 1]`` 内的有限数；``side`` 只能是 ``long`` / ``short``。
    """
    missing = [name for name in (*MULTIPLIER_KEYS, "meta_mult") if name not in frame.columns]
    if missing:
        raise ValueError(f"入场权重乘数表缺少列: {missing}（需要 symbol / signal_time / side / meta_mult）")
    if frame.select(pl.struct(*MULTIPLIER_KEYS).n_unique()).item() != frame.height:
        raise ValueError("入场权重乘数表存在重复的 (symbol, signal_time, side)")
    bad = frame.filter(
        pl.col("meta_mult").is_null() | ~pl.col("meta_mult").is_finite() | (pl.col("meta_mult") < 0.0) | (pl.col("meta_mult") > 1.0)
    )
    if bad.height:
        raise ValueError(f"meta_mult 必须在 [0, 1] 内，有 {bad.height} 行不合规")
    if frame.filter(~pl.col("side").is_in([LONG, SHORT])).height:
        raise ValueError("side 只能是 long 或 short")
    return {
        (symbol, _epoch_ms(ts), side): float(mult)
        for symbol, ts, side, mult in frame.select(*MULTIPLIER_KEYS, "meta_mult").iter_rows()
    }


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
    tp_price: float = float("nan")  # 分批止盈触发价（未开启时为 NaN，永不触发）
    partial_tp_done: bool = False
    partial_pnl: float = 0.0  # 分批止盈已落袋的价格损益
    partial_fee: float = 0.0  # 分批止盈已付的平仓费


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
    delta_ratio: np.ndarray
    er_20: np.ndarray
    dist_ema20_atr: np.ndarray
    spot_delta_ratio: np.ndarray | None = None  # 阶段八：信号柱上的现货主动买卖失衡（信号表带这一列时才有；NaN = 该柱现货缺失）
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
    vol_history: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=VOL_HISTORY_SCHEMA))  # 每个 4H 决策点的 s_vol(t)（未开启波动率目标时为空表）
    entry_counts: dict[str, int] | None = None  # 候选开仓数与各道过滤拦截的数量（ENTRY_COUNT_KEYS）
    fills: pl.DataFrame | None = None  # 连续模式（阶段五）的逐笔成交明细；离散模式为 None
    short_gate: dict[str, Any] | None = None  # 阶段七大盘门控的决策点计数（``short_btc_regime_gate`` 开启时才有，否则为 None）
    regime_scaled_entries: int | None = None  # 阶段二十四 Track 2：被外部体制乘数缩放过的新开仓指令数（叠加对本腿关闭时为 None）
    regime_blocked_entries: int | None = None  # 阶段二十九 Track 3：被门控类乘数（= 0）拦下的新开仓候选数（叠加对本腿关闭时为 None）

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
    stage2 = ("delta_ratio", "er_20", "dist_ema20_atr")  # 旧信号表没有这些列时按缺失（NaN）处理
    for (symbol,), part in frame.sort("_hour").group_by("symbol", maintain_order=True):
        columns = [part[name].fill_null(float("nan")).to_numpy().astype(float) for name in names]
        columns += [
            (part[name] if name in part.columns else pl.Series(name, [None] * part.height, dtype=pl.Float64))
            .fill_null(float("nan")).to_numpy().astype(float)
            for name in stage2
        ]
        extra = {"spot_delta_ratio": part[SPOT_RATIO_COLUMN].fill_null(float("nan")).to_numpy().astype(float)} if SPOT_RATIO_COLUMN in part.columns else {}
        out[symbol] = _SymbolSignals(part["_hour"].to_numpy(), *columns, **extra)
    return out


def _side_name(side: int) -> str:
    return LONG if side == 1 else SHORT


def _btc_gate_index(signals: pl.DataFrame, btc_symbol: str, ema_bars: int, start: datetime) -> dict[int, tuple[float, float]]:
    """大盘门控的查表：``{4H 柱闭合时刻相对窗口起点的小时数 -> (BTC 收盘, 慢速 EMA)}``，只保留窗口内及之后闭合的柱。

    均线还在预热期（不足 ``ema_bars`` 根，EMA 为空）的柱记成 NaN：决策点上按“缺失”处理，不放行新空单。
    """
    regime = btc_regime(signals, btc_symbol, ema_bars)
    if regime.height == 0:
        return {}
    hours = ((regime["close_time"] - start).dt.total_hours()).cast(pl.Int64).to_numpy()
    nan = float("nan")
    closes = regime["btc_close"].fill_null(nan).to_numpy()
    emas = regime["btc_ema_slow"].fill_null(nan).to_numpy()
    return {int(h): (float(c), float(e)) for h, c, e in zip(hours, closes, emas, strict=True) if h >= 0}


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
        entry_multipliers: dict[tuple[str, int, str], float] | None = None,
        account: Any = None,
        fee_taker: float | None = None,
    ) -> None:
        if fee < 0 or (fee_taker is not None and fee_taker < 0):
            raise ValueError("fee 必须 >= 0")
        if bar_hours < 1 or 24 % bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时")
        self.bars, self.rules, self.sizing, self.engine, self.fee = bars, rules, sizing, engine, fee
        # 阶段五新增（默认 None / None：独立账本、全程同一个费率，账本与 Stage 1 / Stage 2 逐字节相同）：
        # account = 统一账户（共享 USDT 现金与权益，见 src/portfolio/dual_pillar.py）；fee_taker = 紧急平仓（止损 / 缺线强平）的 Taker 费率
        self.account = account
        if account is not None and hasattr(account, "bind_runner"):  # 统一账户要读取本腿的实时持仓与逐小时流量
            account.bind_runner(self)
        self.fee_taker = fee if fee_taker is None else fee_taker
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
        # Stage 2 状态（默认关闭时这些量全程不被使用，账本与 Stage 1 逐字节相同）
        self.entry_mult = entry_multipliers
        self.cooldown_until: dict[tuple[str, str], datetime] = {}  # (symbol, side) -> 该方向最早可再开仓的时刻
        self.vol_on = sizing.vol_target_ann is not None
        self.daily_returns: list[float] = []  # 已结束的完整 UTC 日的日简单收益（时间升序）
        self.day_close_prev = engine.initial_equity  # 上一日收盘权益（首日的前值取初始权益）
        self.day_is_full = False  # 当前自然日是否从 00:00 起完整落在窗口里
        self.scale_now = 1.0  # 当前 4H 决策点的 s_vol(t)
        self.vol_rows: list[tuple] = []
        self.counts: dict[str, int] = dict.fromkeys(ENTRY_COUNT_KEYS, 0)
        # 阶段七的大盘门控（默认关闭：这三项状态全程不被读取，账本与阶段四 ~ 六逐字节相同）
        self.btc_gate: dict[int, tuple[float, float]] | None = None  # {4H 柱闭合时刻的小时下标 -> (BTC 收盘, 慢速 EMA)}
        self.gate: dict[str, int] = {"n_decisions": 0, "n_below": 0, "n_above": 0, "n_missing": 0}
        if rules.short_btc_regime_gate:
            self.btc_gate = _btc_gate_index(signals, engine.btc_symbol, rules.short_btc_ema_bars, bars.start)
            self.counts["n_blocked_btc_regime"] = 0
        # 阶段八的现货主动订单流确认（默认关闭：这两项状态全程不被读取，账本与阶段四 ~ 七逐字节相同）
        if rules.require_spot_delta_confirm and SPOT_RATIO_COLUMN not in signals.columns:
            raise ValueError(f"rules.require_spot_delta_confirm 需要信号表带 {SPOT_RATIO_COLUMN} 列（请配置 data.spot_panel_dir）")
        self.spot_on = rules.require_spot_delta_confirm
        if self.spot_on:
            self.counts["n_blocked_spot"] = 0
        # 阶段二十四 Track 2 的外部体制叠加（默认关闭：账户没有 regime_overlay 属性 / 属性为 None / 本腿不在目标里时全程不被读取，
        # 账本与阶段四 ~ 二十三逐字节相同）
        self.regime_entries = 0  # 被体制乘数缩放过的新开仓指令数（只读计数）
        overlay = getattr(account, "regime_overlay", None) if account is not None else None
        self.regime_on = overlay is not None and "cta" in overlay.targets
        if self.regime_on:  # 阶段二十九 Track 3：门控类乘数为 0 而被拦下的新开仓候选数（叠加对本腿关闭时不出现这个键）
            self.counts["n_blocked_regime_zero"] = 0

    # ---- 现金、权益与名义 ----
    def _post(self, amount: float) -> None:
        """现金收支入账：独立账本直接加减自身现金；接入统一账户时记入共享的 USDT 现金池。"""
        if self.account is None:
            self.cash += amount
        else:
            self.account.post(amount)

    def unrealized(self) -> float:
        return sum(p.side * p.qty * (p.last_price - p.entry_price) for p in self.positions.values())

    def equity(self) -> float:
        if self.account is not None:  # 统一账户：总权益 = 现金 + 现货市值 + 全部永续浮盈
            return self.account.equity()
        return self.cash + self.unrealized()

    def gross_notional(self) -> float:
        return sum(abs(p.qty) * p.last_price for p in self.positions.values())

    # ---- 成交 ----
    # ---- 阶段二十四 Track 3：成交探针（只有挂了要看成交的账户——联合层的跨支柱轧差 / 触价撮合模型——时才被调用；否则零改动）----
    def _watching(self) -> bool:
        return self.account is not None and getattr(self.account, "watch_fills", False)

    def _fill_terms(self, symbol: str, side: int, t: datetime, price: float, rate: float) -> tuple[float, float, bool]:
        return self.account.fill_terms("cta", symbol, side, t, price, rate, self.fee_taker)

    def _note_fill(
        self, symbol: str, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float, ideal_notional: float
    ) -> None:
        if self._watching():  # 没挂账户 / 账户不看成交（统一账户、三支柱账户）：不报
            self.account.note_fill(
                "cta", symbol, side, qty, price, rate, at_open, open_price, ideal_notional, self.fee
            )

    def open_position(self, order: _Order, t: datetime, price: float) -> None:
        open_price, rate, at_open = price, self.fee, True
        if self._watching():  # 阶段二十四 Track 3 (C)：maker 档的触价撮合模型（回退时按 close 成交，数量按成交价重算）
            price, rate, at_open = self._fill_terms(order.symbol, order.side, t, price, rate)
        fee = order.notional * rate
        stop = price - self.rules.k_atr * order.atr if order.side == 1 else price + self.rules.k_atr * order.atr
        tp = float("nan")
        if self.rules.partial_tp_r is not None:  # 初始风险单位 R = |P_entry − P_stop,init|
            risk = abs(price - stop)
            tp = price + self.rules.partial_tp_r * risk if order.side == 1 else price - self.rules.partial_tp_r * risk
        self._post(-fee)
        self.flow_fees += fee
        self.flow_traded += order.notional
        qty = order.notional / price
        self.positions[order.symbol] = _Position(
            symbol=order.symbol, side=order.side, qty=qty, entry_price=price, entry_time=t,
            signal_time=order.signal_time, notional=order.notional, weight=order.weight,
            equity_at_entry=order.decision_equity,
            crowd_mult=order.crowd_mult, adv_rank=order.adv_rank, atr_signal=order.atr, atr_frac=order.atr_frac,
            stop_initial=stop, stop=stop, extreme=price, last_price=price, fee_open=fee, tp_price=tp,
        )
        self._note_fill(order.symbol, order.side, qty, price, rate, at_open, open_price, abs(order.notional))  # 阶段二十四 Track 3：开仓成交报给账户（按名义下单）
        self.stop_rows.append((order.symbol, _side_name(order.side), t, stop, price, order.atr))

    def take_partial(self, pos: _Position, t: datetime) -> None:
        """分批止盈：按保守限价 ``P_tp`` 平掉 ``partial_tp_frac`` 的仓位（平仓费从现金里扣），剩余仓位继续持有。"""
        qty = pos.qty * self.rules.partial_tp_frac
        pnl = pos.side * qty * (pos.tp_price - pos.entry_price)
        fee = qty * pos.tp_price * self.fee
        self._post(pnl - fee)
        self.flow_realized += pnl
        self.flow_fees += fee
        self.flow_traded += qty * pos.tp_price
        pos.qty -= qty
        pos.partial_pnl += pnl
        pos.partial_fee += fee
        pos.partial_tp_done = True  # 同一笔持仓最多触发一次
        if self.rules.move_stop_to_be:  # 剩余仓位的止损线单调收紧到至少保本位
            pos.stop = max(pos.stop, pos.entry_price) if pos.side == 1 else min(pos.stop, pos.entry_price)
        self.stop_rows.append((pos.symbol, _side_name(pos.side), t, pos.stop, pos.extreme, float("nan")))

    def close_position(self, pos: _Position, t: datetime, price: float, reason: str) -> None:
        # 剩余仓位这一次平仓的损益与费用入现金和逐小时流量；分批止盈已落袋的部分（pos.partial_*）当时就入过账，
        # 这里只在逐笔记录里合并（price_pnl / fee_exit 记整笔的合计），绝不能再加一次
        urgent = reason in URGENT_EXITS
        rate = self.fee_taker if urgent else self.fee  # 止损 / 缺线强平按 Taker（默认与常规档相同）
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
        self.pending_exits = [symbol for symbol in self.pending_exits if symbol != pos.symbol]
        if reason == EXIT_STOP and self.rules.cooldown_bars:
            self.cooldown_until[(pos.symbol, _side_name(pos.side))] = t + timedelta(hours=self.rules.cooldown_bars * self.bar_hours)
        self.trade_rows.append((
            pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.entry_price, t, price,
            pos.notional / pos.entry_price,  # 原单数量（分批止盈后 pos.qty 只剩剩余仓位）
            pos.notional, pos.weight, pos.equity_at_entry, pos.crowd_mult, pos.adv_rank, pos.atr_signal, pos.atr_frac,
            pos.stop_initial, pos.stop, pos.extreme, (t - pos.entry_time) / HOUR, reason, False,
            pos.partial_pnl + realized, pos.fee_open, pos.partial_fee + fee_now, pos.funding_pnl,
            pos.partial_pnl + realized - pos.fee_open - (pos.partial_fee + fee_now) + pos.funding_pnl, pos.partial_tp_done,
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

    def _regime_factor(self, i: int) -> float | None:
        """阶段二十四 Track 2：统一账户的外部体制叠加对本腿新开仓的乘数 ``m_t``（关闭 / 本腿不是目标 → ``None`` = 原路径）。

        每个决策点探针一次（账户可能晚于引擎构造才挂叠加）；乘数序列与回放小时轴同一原点，``i`` 即决策点的小时下标。"""
        overlay = getattr(self.account, "regime_overlay", None) if self.account is not None else None
        if overlay is None or "cta" not in overlay.targets:
            return None
        return overlay.multiplier_for("cta", i)  # 阶段二十九 Track 3 起可能逐支柱合成（阶段二十四的叠加仍是 scale.multipliers）

    def _size_entries(self, t: datetime, i: int) -> None:
        """(b) 空仓且在当月币池内的合约：新闭合柱上的开仓信号，按 ADV 降序分配剩余杠杆。

        Stage 2：候选先过冷静期与微观结构 / 体制过滤，再查外部入场权重乘数；目标权重与有效杠杆上限都乘以 ``s_vol(t)``。
        阶段二十四 Track 2：叠加命中时目标权重再乘以外部体制乘数 ``m_t``（只动本批新开仓）。
        """
        rules, sizing = self.rules, self.sizing
        equity = self.equity()
        if not self.current_pool or equity <= 0:
            return
        scale, counts = self.scale_now, self.counts
        regime_m = self._regime_factor(i)
        cap = sizing.max_gross_leverage * scale
        if self.account is not None:  # 统一账户：再受账户级期货保证金上限约束（已折算成相对总权益的权重）
            cap = min(cap, self.account.cta_leverage_cap())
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
            counts["n_candidates"] += 1
            # ---- 阶段七大盘门控（默认关闭）：BTC 没收在慢速 EMA 之下、当根缺失或均线仍在预热期时，不新开空单 ----
            if side == -1 and self.btc_gate is not None and self._btc_regime(i) != "below":
                counts["n_blocked_btc_regime"] += 1
                continue
            # ---- Stage 2 过滤（默认全关；缺值一律不开仓）----
            if rules.cooldown_bars and t < self.cooldown_until.get((symbol, _side_name(side)), t):
                counts["n_blocked_cooldown"] += 1
                continue
            if rules.require_delta_confirm:
                delta = sg.delta_ratio[b]
                if not delta == delta or side * delta <= 0.0:
                    counts["n_blocked_delta"] += 1
                    continue
            if self.spot_on:  # 阶段八：现货主动买卖失衡须与方向同号（该柱现货缺失时不放行）
                ratio = sg.spot_delta_ratio[b]
                if not side * ratio > 0.0:
                    counts["n_blocked_spot"] += 1
                    continue
            if rules.min_er_20 is not None:
                er = sg.er_20[b]
                if not er == er or er < rules.min_er_20:
                    counts["n_blocked_er"] += 1
                    continue
            if rules.max_extension_atr is not None:
                dist = sg.dist_ema20_atr[b]
                if not dist == dist or side * dist > rules.max_extension_atr:
                    counts["n_blocked_extension"] += 1
                    continue
            if crowd <= 0.0:  # crowd_multiplier = 0：命中拥挤阈值直接跳过
                counts["n_blocked_crowd_zero"] += 1
                continue
            mult = 1.0
            if self.entry_mult is not None:
                mult = self.entry_mult.get((symbol, _epoch_ms(t), _side_name(side)))
                if mult is None:
                    counts["n_blocked_no_multiplier"] += 1
                    continue
                if not mult > 0.0:
                    counts["n_blocked_zero_multiplier"] += 1
                    continue
            atr_frac = atr / close
            target = min(sizing.risk_per_trade / (rules.k_atr * atr_frac) * crowd, sizing.max_coin_weight)
            if self.entry_mult is not None:
                target *= mult
            target *= scale
            if regime_m is not None:  # 阶段二十四 Track 2：新开仓目标权重 × 外部体制乘数（只动新开仓，不碰已有持仓）
                if not regime_m > 0.0:  # 阶段二十九 Track 3：门控类乘数为 0 → 这一批不新开仓（与阶段七的零乘数同一处理）
                    counts["n_blocked_regime_zero"] = counts.get("n_blocked_regime_zero", 0) + 1
                    continue
                target *= regime_m
                self.regime_entries += 1
            avail = cap - gross - allocated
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

    def _btc_regime(self, i: int) -> str:
        """时刻 ``i`` 刚闭合的 BTC 4H 柱的体制：``"below"``（收盘低于慢速 EMA，允许新开空单）/ ``"above"`` / ``"missing"``。"""
        assert self.btc_gate is not None
        regime = self.btc_gate.get(i)
        if regime is None or not regime[1] == regime[1]:
            return "missing"
        return "below" if regime[0] < regime[1] else "above"

    def _vol_returns(self) -> list[float]:
        """``s_vol(t)`` 用的日收益序列：独立账本与 ``"account"`` 模式用自身账本的日收益；独立波动率模式（阶段七）用统一账户给出的本支柱归因日收益。"""
        if self.account is not None and hasattr(self.account, "pillar_returns"):
            return self.account.pillar_returns("cta") or self.daily_returns
        return self.daily_returns

    def decide(self, t: datetime, i: int) -> None:
        kept = [order for order in self.pending_opens if order.expire_time > t]
        self.n_expired += len(self.pending_opens) - len(kept)
        self.pending_opens = kept
        if self.vol_on:  # s_vol(t) 只看 t 之前已结束的完整日（日收益序列在每个 23:00 小时收账后才追加）
            n_days, ann, self.scale_now = vol_scale(self._vol_returns(), self.sizing)
            self.vol_rows.append((t, n_days, ann, self.scale_now))
        if self.btc_gate is not None:  # 每个 4H 决策点的 BTC 体制（诊断计数）
            self.gate["n_decisions"] += 1
            state = self._btc_regime(i)
            self.gate["n_below" if state == "below" else "n_missing" if state == "missing" else "n_above"] += 1
        self._manage_positions(t, i)
        self._size_entries(t, i)

    # ---- 主循环 ----
    def run(self) -> EngineResult:
        bars, index = self.bars, self.index
        open_, high, low, close, funding = bars.open, bars.high, bars.low, bars.close, bars.funding
        valid = ~np.isnan(close)
        partial_tp = self.rules.partial_tp_r is not None
        pool_ptr = 0
        for i in range(bars.n_hours):
            t = bars.start + timedelta(hours=i)
            self.flow_realized = self.flow_fees = self.flow_funding = self.flow_traded = 0.0
            while pool_ptr < len(self.month_stamps) and self.month_stamps[pool_ptr] <= t:
                self.current_pool = self.pools[self.month_stamps[pool_ptr]]
                pool_ptr += 1
            hooks = self.account  # 统一账户的钩子（None = 独立账本：一个都不调用，账本与 Stage 1 / Stage 2 逐字节相同）
            if hooks is not None:
                hooks.on_hour_begin(t, i)
            # 0) 4H 决策点
            if t.hour % self.bar_hours == 0:
                self.decide(t, i)
            if hooks is not None:
                hooks.on_decided(t, i)
            # 1) 开盘事件：先主动平仓，再新开仓
            for symbol in list(self.pending_exits):
                j = index[symbol]
                if valid[j, i]:
                    self.close_position(self.positions[symbol], t, open_[j, i], EXIT_DECAY)
            if hooks is not None:
                hooks.on_open_reduce(t, i)
            for order in list(self.pending_opens):
                j = index[order.symbol]
                if valid[j, i]:
                    self.open_position(order, t, open_[j, i])
                    self.pending_opens.remove(order)
            if hooks is not None:
                hooks.on_open_increase(t, i)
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
            # 2b) 盘中分批止盈：先判过了止损（保守优先），未触发止损且尚未分批止盈的仓位再判止盈
            if partial_tp:
                for symbol in list(self.positions):
                    pos = self.positions[symbol]
                    if pos.partial_tp_done:
                        continue
                    j = index[symbol]
                    if not valid[j, i]:
                        continue
                    if pos.side == 1 and high[j, i] >= pos.tp_price:
                        self.take_partial(pos, t)
                    elif pos.side == -1 and low[j, i] <= pos.tp_price:
                        self.take_partial(pos, t)
            # 3) 资金费结算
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
                    pos.last_price = close[j, i]
                    pos.stale_hours = 0
                else:
                    pos.stale_hours += 1
                if pos.stale_hours >= self.engine.stale_hours:
                    self.close_position(pos, t, pos.last_price, EXIT_STALE)
            equity, gross = self.equity(), self.gross_notional()
            cash = self.cash if self.account is None else self.account.cash_balance()  # 统一账户：权益 / 现金两列是账户口径
            self.ledger_rows.append((
                t, equity, cash, equity - cash, gross, gross / equity if equity > 0 else float("nan"),
                sum(1 for p in self.positions.values() if p.side == 1),
                sum(1 for p in self.positions.values() if p.side == -1),
                self.flow_realized, self.flow_fees, self.flow_funding, self.flow_traded,
            ))
            # 5) 日界：把刚结束的 UTC 自然日记入日收益序列（窗口内不从 00:00 起的头一天、以及没走到 23:00 的末天不算完整日）
            if self.vol_on:
                if t.hour == 0 or i == 0:
                    self.day_is_full = t.hour == 0
                if t.hour == 23 or i + 1 == bars.n_hours:
                    if self.day_is_full:
                        self.daily_returns.append(equity / self.day_close_prev - 1.0)
                    self.day_close_prev = equity
            if hooks is not None:
                hooks.on_hour_end(t, i)
        # 窗口结束时仍未平仓：按最后有效 close 入表（is_open），剩余仓位不计平仓费；分批止盈已落袋的部分照常合并
        end_time = bars.end + HOUR
        for pos in self.positions.values():
            price_pnl = pos.partial_pnl + pos.side * pos.qty * (pos.last_price - pos.entry_price)
            self.trade_rows.append((
                pos.symbol, _side_name(pos.side), pos.signal_time, pos.entry_time, pos.entry_price, end_time, pos.last_price,
                pos.notional / pos.entry_price, pos.notional, pos.weight, pos.equity_at_entry, pos.crowd_mult, pos.adv_rank,
                pos.atr_signal, pos.atr_frac, pos.stop_initial, pos.stop, pos.extreme, (end_time - pos.entry_time) / HOUR, EXIT_OPEN, True,
                price_pnl, pos.fee_open, pos.partial_fee, pos.funding_pnl, price_pnl - pos.fee_open - pos.partial_fee + pos.funding_pnl,
                pos.partial_tp_done,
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
            vol_history=pl.DataFrame(self.vol_rows, schema=VOL_HISTORY_SCHEMA, orient="row") if self.vol_on
            else pl.DataFrame(schema=VOL_HISTORY_SCHEMA),
            entry_counts=dict(self.counts),
            short_gate={"ema_bars": self.rules.short_btc_ema_bars, **self.gate, "n_blocked": self.counts["n_blocked_btc_regime"]}
            if self.btc_gate is not None else None,
            regime_scaled_entries=self.regime_entries if self.regime_on else None,
            regime_blocked_entries=self.counts.get("n_blocked_regime_zero", 0) if self.regime_on else None,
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
    entry_multipliers: dict[tuple[str, int, str], float] | None = None,
    account: Any = None,
    fee_taker: float | None = None,
    continuous: ContinuousParams | None = None,
) -> EngineResult:
    """在 1H 整点网格上逐小时推进的 CTA 回测（事件顺序见模块文档）。

    ``rules.mode`` 决定用哪套规则：``"discrete"``（默认）是本模块的离散突破 CTA；``"continuous"`` 是
    :mod:`src.cta.continuous` 的连续预测 + 惰性缓冲带 CTA（常数取 ``continuous``，缺省为 :class:`ContinuousParams` 的默认值）。

    Args:
        bars: 样本外窗口内各合约的有效 1H K 线（:func:`build_hourly_bars`），须覆盖币池成员与参照合约。
        signals: 4H 信号表（:func:`src.cta.signals.compute_signals`），只用 ``close_time`` 不早于窗口起点的柱。
        pools: ``month_start -> 当月币池成员``（按 ADV 降序；:func:`src.cta.universe.pool_members`）。
        rules / sizing / engine: 交易规则、仓位定额与引擎参数。
        fee: 单边综合摩擦（手续费 + 滑点）。
        bar_hours: 信号柱长度（决策点间隔）。
        entry_score / exit_score: 开仓动量阈值与趋势衰减平仓阈值（与信号表同一套参数）。
        entry_multipliers: 外部入场权重乘数（:func:`entry_multiplier_map`）；``None`` = 不启用。
        account: 统一账户（阶段五；``src/portfolio/dual_pillar.py``）。``None`` = 独立账本。接入后现金收支记入共享现金池、
            定仓用账户总权益，并在每个小时的固定位置调用账户钩子；此时 ``ledger`` 的权益 / 现金两列是账户口径，
            持仓与流量各列只含本 CTA 腿。账户持有 ``regime_overlay``（阶段二十四 Track 2 的外部体制叠加）时本腿的
            新开仓目标权重按其逐小时乘数缩放（只支持离散模式；关闭 / 属性缺失时零改动）。
        fee_taker: 止损 / 缺线强平这类紧急平仓的费率（阶段五的小资金 Maker 档）；``None`` = 与 ``fee`` 相同。
        continuous: 连续模式的常数（仅 ``rules.mode == "continuous"`` 时使用）。
    """
    if rules.mode == "continuous":
        from .continuous import ContinuousParams, ContinuousRunner  # 惰性导入：continuous 依赖本模块的类型，避免循环导入

        overlay = getattr(account, "regime_overlay", None) if account is not None else None
        if overlay is not None and "cta" in overlay.targets:  # 阶段二十四 Track 2 只在离散模式下实现
            raise ValueError("外部体制叠加（阶段二十四 Track 2）只在离散 CTA 模式（mode = discrete）下实现")
        return ContinuousRunner(
            bars, signals, pools, rules, sizing, engine, fee, continuous or ContinuousParams(), bar_hours,
            account=account, fee_taker=fee_taker,
        ).run()
    return _Runner(
        bars, signals, pools, rules, sizing, engine, fee, bar_hours, entry_score, exit_score, entry_multipliers,
        account=account, fee_taker=fee_taker,
    ).run()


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
