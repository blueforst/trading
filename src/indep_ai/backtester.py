"""【独立 AI 线 · 交易映射与账本】成本感知滞后死区 4H 交易映射 + 逐小时净仓位与资金费账本
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 4 节）。

全部 6 组模型共用同一套交易映射、仓位上限与执行成本，门槛是基于基准单边成本 0.08% 锁死的物理阈值，不随模型调整。

成本感知滞后死区状态机（每个 4H 决策点、每个有有效预测的币池合约）
------------------------------------------------------------------
记当前决策权重状态为 ``w_cur``（空仓 0 / 持多 > 0 / 持空 < 0），基础权重
``w_base = min(0.15, (0.15 / sqrt(365)) / (sigma_day × sqrt(6)))``，其中 ``sigma_day = clip(过去 72h 有效 1H 对数收益标准差 ×
sqrt(24), 0.01, 0.30)``：

* **空仓**：``y_hat > +0.0020`` 开多 ``+w_base``；``y_hat < -0.0020`` 开空 ``-w_base``；否则保持空仓；
* **持多**：``y_hat < -0.0020`` 反手做空；``y_hat < +0.0004`` 平仓；否则维持多头——仅当 ``|w_base - w_cur| > 0.03`` 时调到
  ``w_base``，否则不发指令、仓位原样不动；
* **持空**：对称（``y_hat > +0.0020`` 反手做多；``y_hat > -0.0004`` 平仓；否则 ``|w_base - |w_cur|| > 0.03`` 才调仓）；
* **退池**：持仓合约在当月刷新后不在币池内 → 目标权重 0（下一根有效 1H 开盘平仓）；
* **账户总杠杆上限**：``Σ |w_target| > 1.00`` 时全部目标等比缩放（包括这次本该「维持」的持仓）。

账本模型（逐小时事件驱动；初始权益 ``E0 = 1.0``，单位即初始净值）
-----------------------------------------------------------------
* **净仓位**：每币只记一个净持仓数量 ``qty`` 与平均成本；目标名义 = 目标权重 × 决策时点权益 ``E_dec``，
  **订单名义 = 目标名义 − 当前按撮合价计的持仓名义**，成交后 ``qty = 目标名义 / 撮合价``（全平的目标名义为 0，
  数量精确归零，不留浮点残渣）；
* **撮合价**：``t`` 时刻生成的指令在该小时 1H ``open`` 成交并计单边费用；该合约缺线则顺延到之后第一根有效 1H ``open``
  （到那时仍按原决策的目标名义成交）；同一合约的新指令取代旧指令；
* **资金费**：结算小时结束时仍持仓，则 ``funding_pnl = -qty × close_t × funding_rate_t``（正费率下多头付息、空头收息；
  在结算小时开盘才建仓的仓位承担这一笔，开盘平仓的不承担）；结算小时的 K 线无效时没有结算；
* **缺线保护**：连续 ``stale_hours``（24）小时没有有效 K 线 → 持仓按最后有效 ``close`` 强平并计 **Taker** 费用，
  该合约未成交的指令作废；强平记录留在真实账本里；
* **权益**：``E_t = cash + Σ qty × (last_price - avg_cost)``，逐小时按 ``close`` 盯市，缺线小时沿用最后有效 ``close``；
  恒等式 ``E_end - E0 = Σ价格损益 + Σ资金费 - Σ费用 + 期末浮动盈亏``；
* 窗口结束时仍未平仓的仓位按最后有效 ``close`` 挂在账上，不计期末平仓费。

每个小时 ``t``（1H 柱 ``[t, t+1h)``）内的事件顺序
------------------------------------------------
0. 月初刷新当月币池；1. 4H 决策点（状态机 + 杠杆上限 → 排队指令）；2. 开盘成交；3. 资金费结算；
4. 盯市与缺线保护；5. 记一行账本。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 没有有效预测的 ``(合约, 决策点)``（输入窗口不合格）不发出任何指令，仓位顺延到下一个有效决策点，缺线由小时级保护兜底；
2. 「维持」= 不发指令：仓位不随行情或权益变化再平衡，下一次调仓只发生在开 / 反手 / 平仓或 ``w_base`` 越出防抖死区时；
3. 杠杆上限约束的是**决策时点的目标权重之和**；持仓不调仓时，盯市名义杠杆会随行情漂移（另报 ``max_mtm_leverage``）；
4. 6 相位日频敏感性重放只把决策点限制在每天固定的一个 UTC 小时，其余规则、预测与成本完全不变。

阶段十 Round 1.5 交易映射修复（docs/PHASE10_AI_R15_SPEC.md 1.2 ~ 1.5；4 个开关默认关闭）
--------------------------------------------------------------------------------------
开关全关时本模块与阶段九逐字节一致（:attr:`TradingRules.phase10` 为 False，走上面的原代码路径）。任一开关开启后，每个决策点
的目标权重按固定顺序经 :func:`map_targets` 流水线得到（全纯函数，零参数搜索）：

1. **状态机输出初始目标权重**：``signal_mode: cs_demean`` 先在同一决策时点的币池内对有效预测去均值（成员 ``|V_t| < 2`` 时
   当期不进入状态机、持仓顺延）；``weight_state_mode: mtm`` 让状态机读入各持仓的真实盯市权重 ``qty × last_price / E_dec``
   （``target`` 读上一次决策留下的目标权重）；
2. **净敞口硬约束** ``net_exposure_cap``：净多（净空）超过上限时只把多头（空头）目标等比乘到恰好达标，另一侧不动、不翻转符号；
3. **组合级因果波动率缩放** ``portfolio_vol_target_ann``：只用截至 ``t`` 已闭合的最近 ``portfolio_vol_lookback_days`` 个自然日
   （UTC 23:00 日权益）的组合自身日收益，``s_vol = clip(target / (std × sqrt(365)), scale_min, scale_max)``，全部目标权重乘以
   ``s_vol``（不足 ``min_days`` 天或波动近零时 ``s_vol = 1``）；
4. **总名义杠杆硬上限**：``Σ |w| > max_gross_leverage`` 时等比缩到上限。

映射开启后目标权重是**被执行**的：状态机给出开 / 反手 / 平 / 调仓的合约与退池合约照常发指令；其余已有持仓（维持，或本期没有
有效预测）的最终目标权重与当前权重（``mtm``：盯市权重；``target``：状态机目标权重）之差超过 ``rebalance_deadband`` 时发
``resize``。``decision_hours: 24`` 时主回测每天只在 00:00 UTC 决策一次（6 相位敏感性仍按每天固定的一个 UTC 小时决策）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .universe import DensePanel

OPEN, REVERSE, EXIT, EXIT_POOL, RESIZE, HOLD, STAY = "open", "reverse", "exit", "exit_pool", "resize", "hold", "stay"
KEPT = "kept"  # 阶段十：本期没有有效预测、也没有退池的已有持仓（权重照账面值进入缩放流水线）
RAW, CS_DEMEAN = "raw", "cs_demean"  # trading.signal_mode
TARGET, MTM = "target", "mtm"  # trading.weight_state_mode
SIGNAL_MODES: tuple[str, ...] = (RAW, CS_DEMEAN)
WEIGHT_STATE_MODES: tuple[str, ...] = (TARGET, MTM)
ACTIONS: tuple[str, ...] = (OPEN, REVERSE, EXIT, EXIT_POOL, RESIZE)  # 状态机 / 退池给出、必然发指令的动作
PHASE10_TRADING_KEYS: tuple[str, ...] = (  # 阶段十新增的 trading 键（默认值 = 阶段九原行为）
    "signal_mode", "weight_state_mode", "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days",
    "portfolio_vol_min_days", "portfolio_vol_scale_min", "portfolio_vol_scale_max",
)
VOL_FLOOR = 1e-8  # 年化已实现波动率不超过它时视为零
PHASE_HOURS: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
MAKER = "maker"


@dataclass(frozen=True)
class TradingRules:
    entry_thresh: float = 0.0020
    exit_thresh: float = 0.0004
    rebalance_deadband: float = 0.03
    target_vol_ann: float = 0.15
    n_eff: float = 6.0
    max_single_weight: float = 0.15
    max_gross_leverage: float = 1.0
    sigma_min: float = 0.01
    sigma_max: float = 0.30
    stale_hours: int = 24
    initial_equity: float = 1.0
    periods_per_year: int = 365
    decision_hours: int = 4
    # ---- 阶段十 Round 1.5 交易映射修复（默认关闭 = 阶段九原行为，docs/PHASE10_AI_R15_SPEC.md 1.2 ~ 1.5）----
    signal_mode: str = RAW
    weight_state_mode: str = TARGET
    net_exposure_cap: float | None = None
    portfolio_vol_target_ann: float | None = None
    portfolio_vol_lookback_days: int = 20
    portfolio_vol_min_days: int = 15
    portfolio_vol_scale_min: float = 0.25
    portfolio_vol_scale_max: float = 1.00

    def __post_init__(self) -> None:
        if min(self.entry_thresh, self.exit_thresh, self.rebalance_deadband, self.target_vol_ann, self.n_eff) <= 0:
            raise ValueError("门槛、目标波动与 N_eff 必须 > 0")
        if not 0.0 < self.exit_thresh <= self.entry_thresh:
            raise ValueError("需要 0 < exit_thresh <= entry_thresh")
        if not 0.0 < self.sigma_min < self.sigma_max:
            raise ValueError("需要 0 < sigma_min < sigma_max")
        if self.max_single_weight <= 0 or self.max_gross_leverage <= 0 or self.initial_equity <= 0:
            raise ValueError("权重上限、杠杆上限与初始权益必须 > 0")
        if self.stale_hours < 1 or self.decision_hours < 1 or 24 % self.decision_hours:
            raise ValueError("stale_hours 必须 >= 1，decision_hours 必须能整除 24 小时")
        if self.signal_mode not in SIGNAL_MODES:
            raise ValueError(f"signal_mode 只能是 {SIGNAL_MODES} 之一，得到 {self.signal_mode!r}")
        if self.weight_state_mode not in WEIGHT_STATE_MODES:
            raise ValueError(f"weight_state_mode 只能是 {WEIGHT_STATE_MODES} 之一，得到 {self.weight_state_mode!r}")
        if self.net_exposure_cap is not None and not 0.0 < self.net_exposure_cap <= self.max_gross_leverage:
            raise ValueError("net_exposure_cap 必须落在 (0, max_gross_leverage] 内或为 null")
        if self.portfolio_vol_target_ann is not None and self.portfolio_vol_target_ann <= 0:
            raise ValueError("portfolio_vol_target_ann 必须 > 0 或为 null")
        if self.portfolio_vol_lookback_days < 1 or not 1 <= self.portfolio_vol_min_days <= self.portfolio_vol_lookback_days:
            raise ValueError("需要 portfolio_vol_lookback_days >= 1 且 1 <= portfolio_vol_min_days <= portfolio_vol_lookback_days")
        if not 0.0 < self.portfolio_vol_scale_min <= self.portfolio_vol_scale_max:
            raise ValueError("需要 0 < portfolio_vol_scale_min <= portfolio_vol_scale_max")

    @property
    def phase10(self) -> bool:
        """任一阶段十映射开关开启（预测去均值 / 盯市权重状态 / 净敞口上限 / 组合波动缩放）；全关时走阶段九的原代码路径。"""
        return (
            self.signal_mode != RAW or self.weight_state_mode != TARGET or self.net_exposure_cap is not None
            or self.portfolio_vol_target_ann is not None
        )


@dataclass(frozen=True)
class CostSpec:
    fee_one_way: float
    taker_one_way: float
    tag: str = ""


def cost_levels(fee_one_way: float, stress_levels: tuple[float, ...], maker_fee: float, maker_taker: float) -> dict[str, CostSpec]:
    """四档永续单边（含基准）+ 小资金 Maker 专项档，键是 ``f"{cost:.4%}"``（Maker 档为 ``maker``）。"""
    levels = {f"{cost:.4%}": CostSpec(cost, cost) for cost in sorted({*stress_levels, fee_one_way})}
    levels[MAKER] = CostSpec(maker_fee, maker_taker, MAKER)
    return levels


# --------------------------------------------------------------------------------------
# 交易映射（纯函数）
# --------------------------------------------------------------------------------------
def base_weight(sigma_day: np.ndarray | float, rules: TradingRules) -> np.ndarray:
    """单币波动率定仓的基础目标绝对权重 ``min(0.15, (target_vol / sqrt(365)) / (sigma_day × sqrt(N_eff)))``。"""
    sigma = np.clip(np.asarray(sigma_day, dtype=np.float64), rules.sigma_min, rules.sigma_max)
    with np.errstate(invalid="ignore"):
        return np.minimum(rules.max_single_weight, rules.target_vol_ann / math.sqrt(365.0) / (sigma * math.sqrt(rules.n_eff)))


def decide_target(w_cur: float, y_hat: float, w_base: float, rules: TradingRules) -> tuple[float, str]:
    """成本死区状态转移：返回 ``(目标权重, 动作)``；动作为 ``hold`` / ``stay`` 时不发指令。"""
    if w_cur == 0.0:
        if y_hat > rules.entry_thresh:
            return w_base, OPEN
        if y_hat < -rules.entry_thresh:
            return -w_base, OPEN
        return 0.0, STAY
    if w_cur > 0.0:
        if y_hat < -rules.entry_thresh:
            return -w_base, REVERSE
        if y_hat < rules.exit_thresh:
            return 0.0, EXIT
        if abs(w_base - w_cur) > rules.rebalance_deadband:
            return w_base, RESIZE
        return w_cur, HOLD
    if y_hat > rules.entry_thresh:
        return w_base, REVERSE
    if y_hat > -rules.exit_thresh:
        return 0.0, EXIT
    if abs(w_base - abs(w_cur)) > rules.rebalance_deadband:
        return -w_base, RESIZE
    return w_cur, HOLD


def leverage_scale(weights: dict[int, float], cap: float) -> float:
    """把 ``Σ |w|`` 等比缩放至上限 ``cap`` 所需的系数（不超过上限时为 1）。"""
    gross = math.fsum(abs(w) for w in weights.values())
    return min(1.0, cap / gross) if gross > 0.0 else 1.0


# --------------------------------------------------------------------------------------
# 阶段十交易映射流水线（纯函数；规格书 1.2、1.4、1.5）
# --------------------------------------------------------------------------------------
def gross_and_net(weights: Mapping[int, float]) -> tuple[float, float]:
    """``(Σ|w|, L − S)``：总名义杠杆与净敞口（多头之和 − 空头之和，与 :func:`cap_net_exposure` 的校验同一算式）。"""
    longs = [w for w in weights.values() if w > 0.0]
    shorts = [-w for w in weights.values() if w < 0.0]
    return math.fsum(abs(w) for w in weights.values()), math.fsum(longs) - math.fsum(shorts)


def demean_scores(scores: Mapping[int, float]) -> dict[int, float] | None:
    """``signal_mode: cs_demean``：同一决策时点内对全部有效预测去均值 ``y - fsum(y over V_t) / |V_t|``。

    成员不足 2 个时返回 None（当期不进入状态机、持仓顺延）。
    """
    if len(scores) < 2:
        return None
    mean = math.fsum(scores.values()) / len(scores)
    return {j: value - mean for j, value in scores.items()}


def cap_net_exposure(weights: Mapping[int, float], cap: float | None) -> dict[int, float]:
    """净敞口硬约束（规格书 1.5 第 2 步）：净敞口的绝对值超过 ``cap`` 时，只把超出的那一侧（多头或空头）等比乘到恰好达标，
    另一侧一个比特都不动，不翻转任何符号；``cap`` 为 None 或未超标时原样返回。"""
    out = dict(weights)
    if cap is None:
        return out
    longs = [j for j, w in out.items() if w > 0.0]
    shorts = [j for j, w in out.items() if w < 0.0]
    long_sum, short_sum = math.fsum(out[j] for j in longs), math.fsum(-out[j] for j in shorts)
    net = long_sum - short_sum
    if abs(net) <= cap:
        return out
    side, heavy = (longs, long_sum) if net > 0.0 else (shorts, short_sum)
    light = short_sum if net > 0.0 else long_sum
    factor = (light + cap) / heavy  # 恒 < 1：重侧缩放后 净敞口 = ±cap
    for j in side:
        out[j] *= factor
    # 浮点尾差：等比缩放后 |L − S| 可能比上限高出 1 ~ 2 个 ulp，把重侧绝对值最大的权重逐 ulp 下调，直到严格不超
    for _ in range(64):
        long_sum, short_sum = math.fsum(out[j] for j in longs), math.fsum(-out[j] for j in shorts)
        if abs(long_sum - short_sum) <= cap:
            break
        largest = max(side, key=lambda j: (abs(out[j]), -j))
        out[largest] = math.nextafter(out[largest], 0.0)
    return out


def fit_gross(weights: Mapping[int, float], cap: float) -> dict[int, float]:
    """总名义杠杆硬上限（规格书 1.5 第 4 步）：``Σ |w| > cap`` 时全部目标等比缩放，并把浮点尾差逐 ulp 修到严格 ``Σ |w| <= cap``。"""
    out = dict(weights)
    gross = gross_and_net(out)[0]
    if gross <= cap or gross <= 0.0:
        return out
    out = {j: w * (cap / gross) for j, w in out.items()}
    for _ in range(64):
        if gross_and_net(out)[0] <= cap:
            break
        largest = max(out, key=lambda j: (abs(out[j]), -j))
        out[largest] = math.nextafter(out[largest], 0.0)
    return out


def vol_scale(day_equity: Sequence[float], rules: TradingRules) -> tuple[float, int, float | None]:
    """组合级因果波动率缩放系数（规格书 1.5 第 3 步）。返回 ``(s_vol, 参与计算的日收益个数, 年化已实现波动率或 None)``。

    ``day_equity`` 是截至上一根已闭合 K 线、各 UTC 自然日 23:00 的权益（升序）；首日收益的前值取初始权益。
    只取最近 ``portfolio_vol_lookback_days`` 个日收益：不足 ``portfolio_vol_min_days`` 天或年化波动不超过 ``VOL_FLOOR`` 时
    ``s_vol = 1``；权益序列出现非正或非有限值时波动率没有定义，取最保守的 ``scale_min``。
    """
    target = rules.portfolio_vol_target_ann
    if target is None:
        return 1.0, 0, None
    points = np.asarray([rules.initial_equity, *day_equity][-(rules.portfolio_vol_lookback_days + 1):], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):  # 权益为 0 或非有限值时留给下面的检查按最保守取值
        returns = points[1:] / points[:-1] - 1.0
    n_days = int(returns.size)
    if n_days < rules.portfolio_vol_min_days:
        return 1.0, n_days, None
    if not np.all(np.isfinite(points)) or np.any(points <= 0.0):
        return float(rules.portfolio_vol_scale_min), n_days, None
    sigma = float(returns.std(ddof=1)) * math.sqrt(float(rules.periods_per_year))
    if sigma <= VOL_FLOOR:
        return 1.0, n_days, sigma
    return float(np.clip(target / sigma, rules.portfolio_vol_scale_min, rules.portfolio_vol_scale_max)), n_days, sigma


def map_targets(
    initial: Mapping[int, float], *, rules: TradingRules, day_equity: Sequence[float]
) -> tuple[dict[int, float], dict[str, Any]]:
    """阶段十目标权重流水线（规格书 1.5 第 2 ~ 4 步，固定顺序）：净敞口硬约束 → 组合波动缩放 → 总名义杠杆上限。

    ``initial`` 是状态机（经 ``signal_mode`` 与 ``weight_state_mode``）和退池给出的初始目标权重；返回最终目标权重与一行诊断。
    """
    weights = dict(initial)
    info: dict[str, Any] = dict(zip(("gross_before", "net_before"), gross_and_net(weights), strict=True))
    weights = cap_net_exposure(weights, rules.net_exposure_cap)
    scale, n_days, sigma = vol_scale(day_equity, rules)
    weights = {j: w * scale for j, w in weights.items()}
    weights = fit_gross(weights, rules.max_gross_leverage)
    info.update(s_vol=scale, vol_days=n_days, sigma=sigma)
    info.update(zip(("gross_after", "net_after"), gross_and_net(weights), strict=True))
    return weights, info


@dataclass(frozen=True)
class Predictions:
    """一份样本外预测表：``(hour_idx, symbol_idx) -> (y_hat, sigma_day)``。"""

    hour_idx: np.ndarray
    symbol_idx: np.ndarray
    y_hat: np.ndarray
    sigma_day: np.ndarray

    def lookup(self) -> dict[tuple[int, int], tuple[float, float]]:
        finite = np.isfinite(self.y_hat) & np.isfinite(self.sigma_day)
        return {
            (int(h), int(j)): (float(p), float(s))
            for h, j, p, s, ok in zip(self.hour_idx, self.symbol_idx, self.y_hat, self.sigma_day, finite, strict=True)
            if ok
        }

# --------------------------------------------------------------------------------------
# 逐小时净仓位账本
# --------------------------------------------------------------------------------------
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "equity": pl.Float64,  # 该小时收盘后的权益（初始净值单位）
    "cash": pl.Float64,  # E0 + 已实现价格损益 + 资金费收支 − 费用
    "unrealized": pl.Float64,  # 持仓浮动盈亏（按最后有效 close）
    "gross_notional": pl.Float64,  # Σ |qty| × 最后有效 close
    "n_long": pl.UInt32,
    "n_short": pl.UInt32,
    # 以下四列是该小时内的流量（不是累计值）
    "price_pnl": pl.Float64,  # 成交了结的已实现价格损益
    "funding_pnl": pl.Float64,  # 资金费收支（+ 为收入）
    "fees": pl.Float64,  # 成交费用
    "traded": pl.Float64,  # 成交的订单名义（单边）
}
FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "kind": pl.String,  # 决策动作 open / reverse / exit / exit_pool / resize，或 stale_close（缺线强平）
    "price": pl.Float64,
    "qty_delta": pl.Float64,  # 成交数量（带符号；永续合约的张数）
    "notional": pl.Float64,  # 订单名义 = 数量变动 × 撮合价（即 目标名义 − 成交前按撮合价计的持仓名义）
    "fee_rate": pl.Float64,
    "fee": pl.Float64,
    "weight": pl.Float64,  # 该指令的目标权重（缺线强平为 0）
    "priced_by": pl.String,  # open / last_close
}
SYMBOL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64,
    "unrealized_end": pl.Float64, "net_pnl": pl.Float64,
}
TRACE_SCHEMA: dict[str, pl.DataType] = {  # 阶段十映射开启时每个决策点一行（BacktestResult.trace）
    "hour_idx": pl.Int64,
    "s_vol": pl.Float64,  # 组合波动缩放系数（不足天数或未开启时为 1）
    "vol_days": pl.Int32,  # 参与计算 s_vol 的已闭合日收益个数
    "sigma": pl.Float64,  # 年化已实现波动率（未计算时为 null）
    "gross_before": pl.Float64,  # 流水线之前的 Σ|初始目标权重|
    "gross_after": pl.Float64,  # 流水线之后的 Σ|最终目标权重|（即决策时点的目标杠杆）
    "net_before": pl.Float64,  # 流水线之前的净敞口 Σw
    "net_after": pl.Float64,  # 流水线之后的净敞口 Σw
    "n_orders": pl.UInt32,  # 本决策点发出的指令数
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_deferred", "n_stale_closes", "n_exit_pool", "n_open_end",
)


@dataclass
class _Pos:
    """一个合约的净持仓（数量带符号：多头为正）与逐币种损益归因。"""

    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0  # 连续缺线小时数
    w_cur: float = 0.0  # 上一次决策留下的目标权重（状态机口径）
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0


@dataclass(frozen=True)
class _Order:
    target_notional: float  # 目标权重 × 决策时点权益
    decision_time: datetime
    weight: float
    kind: str


@dataclass(frozen=True)
class BacktestResult:
    start: datetime
    end: datetime
    cost: CostSpec
    rules: TradingRules
    ledger: pl.DataFrame
    fills: pl.DataFrame
    symbols: pl.DataFrame
    equity: np.ndarray
    timestamps: pl.Series
    counts: dict[str, int]
    pnl: dict[str, float]  # sum_price_pnl / sum_funding / sum_fees / unrealized_end / net
    identity_error: float
    max_target_leverage: float  # 决策时点 Σ|w_target| 的最大值
    max_mtm_leverage: float  # 盯市 Σ|qty × close| / 权益 的最大值
    trace: pl.DataFrame | None = None  # 阶段十映射开启时每个决策点一行（TRACE_SCHEMA），否则 None


def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到成交后的目标数量 ``target``（= 目标名义 / 成交价）：更新数量与平均成本，
    返回这笔成交了结的已实现价格损益。数量直接赋成 ``target`` 而不是累加增量：全平的目标名义为 0，数量精确归零，
    不会留下浮点残渣把已平仓的合约继续记成持仓。"""
    old, new = pos.qty, target
    realized = 0.0
    if old == 0.0 or old * new > 0.0 and abs(new) >= abs(old):  # 建仓或加仓：平均成本按数量加权，不了结任何仓位
        pos.avg_cost = price if old == 0.0 else (pos.avg_cost * old + price * (new - old)) / new
    elif old * new > 0.0:  # 减仓：只了结减掉的那一部分
        realized = (price - pos.avg_cost) * (old - new)
    else:  # 平仓或反手：旧仓位全部了结，反手的剩余部分以成交价重新建仓
        realized = (price - pos.avg_cost) * old
        pos.avg_cost = price
    pos.qty = new
    if pos.qty == 0.0:
        pos.avg_cost = 0.0
    return realized


def _unrealized(positions: dict[int, _Pos]) -> float:
    return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in positions.values() if pos.qty != 0.0)


def _book_weights(
    positions: dict[int, _Pos], pending: dict[int, _Order], equity_dec: float, rules: TradingRules
) -> tuple[dict[int, float], dict[int, float]]:
    """``(账面当前权重, 送入状态机的 w_cur)``。

    ``target``：两者都是上一次决策留下的目标权重 ``w_cur``（阶段九口径）；``mtm``：状态机读真实盯市权重
    ``qty × last_price / E_dec``，指令尚未成交（数量为 0）的合约状态机读到 0，但账面按指令的目标权重计入敞口。
    """
    mtm = rules.weight_state_mode == MTM
    book: dict[int, float] = {}
    state: dict[int, float] = {}
    for j, pos in positions.items():
        if mtm:
            held = pos.qty != 0.0 and equity_dec > 0.0
            weight = pos.qty * pos.last_price / equity_dec if held else 0.0
        else:
            held = pos.w_cur != 0.0
            weight = pos.w_cur
        if held:
            book[j] = weight
        if weight != 0.0:
            state[j] = weight
    if mtm:
        for j, order in pending.items():
            if positions[j].qty == 0.0 and order.weight != 0.0:
                book.setdefault(j, order.weight)
    return book, state


def _decision_scores(lookup: dict, current: Sequence[int], i: int, rules: TradingRules) -> dict[int, tuple[float, float]] | None:
    """进入状态机的 ``(去均值) 预测, sigma_day)``；``cs_demean`` 下有效预测不足 2 个时返回 None（当期不进入状态机）。"""
    valid = {j: lookup[(i, j)] for j in current if (i, j) in lookup}
    if rules.signal_mode == RAW:
        return valid
    demeaned = demean_scores({j: hit[0] for j, hit in valid.items()})
    return None if demeaned is None else {j: (demeaned[j], hit[1]) for j, hit in valid.items()}


def _phase10_decision(
    positions: dict[int, _Pos], pending: dict[int, _Order], current: Sequence[int], lookup: dict, i: int, now: datetime,
    equity_dec: float, rules: TradingRules, day_equity: list[float], exits: dict[int, tuple[float, str]], counts: dict[str, int],
) -> tuple[float, tuple]:
    """阶段十映射下一个决策点的全部动作：算出最终目标权重并按「动作必发指令、其余持仓越出防抖死区才调仓」发指令。

    ``exits`` 是退池合约的 ``(0, exit_pool)`` 目标。返回 ``(决策时点 Σ|w_target|, 一行诊断)``。
    """
    book, state = _book_weights(positions, pending, equity_dec, rules)
    scores = _decision_scores(lookup, current, i, rules)
    initial: dict[int, float] = dict.fromkeys(exits, 0.0)
    kinds: dict[int, str] = {j: kind for j, (_, kind) in exits.items()}
    if equity_dec > 0.0 and scores is not None:
        for j in current:
            hit = scores.get(j)
            if hit is not None:
                weight, kind = decide_target(state.get(j, 0.0), hit[0], float(base_weight(hit[1], rules)), rules)
                initial[j], kinds[j] = weight, kind
    for j, weight in book.items():  # 本期没有有效预测也没有退池的持仓：权重照账面值进入流水线
        if j not in initial:
            initial[j], kinds[j] = weight, KEPT
    final, info = map_targets(initial, rules=rules, day_equity=day_equity)
    n_orders = 0
    for j in sorted(final):
        weight, kind = final[j], kinds[j]
        pos = positions.setdefault(j, _Pos())
        pos.w_cur = weight
        if kind == STAY and j in pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
            pending.pop(j, None)
        resize = kind in (HOLD, KEPT) and j in book and abs(weight - book[j]) > rules.rebalance_deadband
        if kind not in (HOLD, STAY, KEPT) or resize:
            label = RESIZE if resize and kind != RESIZE else kind
            prior = pending.get(j)
            repeated = prior is not None and prior.kind == label and label == EXIT_POOL
            pending[j] = _Order(weight * equity_dec, now, weight, label)  # 同一合约的新指令取代旧指令
            if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                n_orders += 1
                if label == EXIT_POOL:
                    counts["n_exit_pool"] += 1
    return info["gross_after"], (
        i, info["s_vol"], info["vol_days"], info["sigma"], info["gross_before"], info["gross_after"], info["net_before"],
        info["net_after"], n_orders,
    )


def run_backtest(
    dense: DensePanel, pools: dict[datetime, list[str]], preds: Predictions, rules: TradingRules, cost: CostSpec, *,
    start: datetime, end: datetime, phase_hours: tuple[int, ...] | None = None,
) -> BacktestResult:
    """在 ``[start, end]`` 的 1H 整点网格上逐小时回放（事件顺序见模块文档）。

    Args:
        pools: ``month_start -> 当月币池成员``（:func:`src.indep_ai.universe.monthly_pools`）。
        preds: 样本外预测（只有带有限预测值的 ``(决策时点, 合约)`` 才会进入状态机）。
        phase_hours: 给出时只在每天这些 UTC 小时做决策（6 相位日频敏感性重放）；缺省在每个 ``decision_hours`` 决策点决策
            （``decision_hours = 24`` 时主回测每天只在 00:00 UTC 决策一次）。
    """
    lookup = preds.lookup()
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    phases = None if phase_hours is None else frozenset(phase_hours)
    positions: dict[int, _Pos] = {}
    pending: dict[int, _Order] = {}
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []  # 阶段十映射开启时每个决策点一行
    counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
    cash = rules.initial_equity
    current: list[int] = []
    current_set: set[int] = set()
    pointer = 0
    max_target = max_mtm = 0.0
    day_equity: list[float] = []  # 各 UTC 自然日 23:00 的权益（升序）：组合级波动缩放只读其中已闭合的日子

    def book(pos: _Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        """以 ``price`` 把合约 ``j`` 的净持仓调到 ``target_qty``；成交名义 = 数量变动 × ``price``（计费口径）。"""
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = _apply_fill(pos, price, target_qty)
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        flows[0] += pnl - fee  # 现金收支
        flows[1] += pnl  # 本小时已实现价格损益
        flows[2] += fee  # 本小时费用
        flows[3] += abs(notional)  # 本小时成交名义
        fill_rows.append((now, dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))

    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        while pointer < len(stamps) and stamps[pointer] <= now:  # 0) 月初刷新当月币池
            current = [index_of[s] for s in pools[stamps[pointer]] if s in index_of]
            current_set = set(current)
            pointer += 1
        flows = [0.0, 0.0, 0.0, 0.0]  # [现金收支, 价格损益, 费用, 成交名义]
        funding_flow = 0.0
        # 1) 决策点：缺省每个 decision_hours 小时一次；decision_hours = 24 时每天只在 00:00 UTC 一次（相位重放按固定小时）
        if ((now.hour in phases if phases is not None else now.hour == 0) if rules.decision_hours == 24
                else i % rules.decision_hours == 0 and (phases is None or now.hour in phases)):
            targets: dict[int, tuple[float, str]] = {}
            for j, pos in positions.items():  # 退池：持仓合约不在当月币池 → 目标 0
                if j not in current_set and (pos.qty != 0.0 or j in pending):
                    targets[j] = (0.0, EXIT_POOL)
            equity_dec = cash + _unrealized(positions)
            if rules.phase10:  # 阶段十交易映射：净敞口上限 → 组合波动缩放 → 总杠杆上限，目标权重被执行
                gross, row = _phase10_decision(
                    positions, pending, current, lookup, i, now, equity_dec, rules, day_equity, targets, counts
                )
                max_target = max(max_target, gross)
                counts["n_decisions"] += 1
                counts["n_orders"] += row[-1]
                trace_rows.append(row)
            else:  # 阶段九原映射（开关全关，逐字节不变）
                if equity_dec > 0.0:
                    for j in current:  # 币池内有有效预测的合约才进入状态机
                        hit = lookup.get((i, j))
                        if hit is not None:
                            targets[j] = decide_target(positions[j].w_cur if j in positions else 0.0, hit[0], float(base_weight(hit[1], rules)), rules)
                weights = {j: pos.w_cur for j, pos in positions.items() if pos.w_cur != 0.0 and j not in targets}
                weights.update({j: w for j, (w, _) in targets.items()})
                scale = leverage_scale(weights, rules.max_gross_leverage)
                if scale < 1.0:  # 触及账户杠杆上限：这次本该「维持」的持仓也要调到缩放后的目标
                    targets.update({j: (w * scale, RESIZE) for j, w in weights.items() if j not in targets})
                max_target = max(max_target, math.fsum(abs(w) for w in weights.values()) * scale)
                counts["n_decisions"] += 1
                for j in sorted(targets):
                    weight, kind = targets[j]
                    weight *= scale
                    pos = positions.setdefault(j, _Pos())
                    pos.w_cur = weight
                    if kind not in (HOLD, STAY):  # 维持 / 保持空仓不发指令，仓位原样不动
                        prior = pending.get(j)
                        repeated = prior is not None and prior.kind == kind and kind == EXIT_POOL
                        pending[j] = _Order(weight * equity_dec, now, weight, kind)  # 同一合约的新指令取代旧指令
                        if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                            counts["n_orders"] += 1
                            if kind == EXIT_POOL:
                                counts["n_exit_pool"] += 1
        # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open
        for j in sorted(pending):
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            price = float(dense.open[j, i])
            target_qty = order.target_notional / price  # 全平的目标名义为 0 → 目标数量精确为 0
            notional = (target_qty - positions[j].qty) * price
            if abs(notional) > 1e-12:  # 目标与现状无差的指令不产生成交
                book(positions[j], j, order.kind, price, target_qty, cost.fee_one_way, "open", order.weight, flows)
                counts["n_fills"] += 1
        # 3) 资金费结算：结算小时结束时仍持仓的合约（结算小时 K 线无效则没有结算）
        for j, pos in positions.items():
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
        # 4) 盯市与缺线保护
        for j, pos in list(positions.items()):
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= rules.stale_hours and (pos.qty != 0.0 or j in pending):
                if pos.qty != 0.0:  # 按最后有效 close 强平并计 Taker 费用，留在真实账本里
                    book(pos, j, "stale_close", pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows)
                    counts["n_stale_closes"] += 1
                pending.pop(j, None)  # 缺线超过 stale_hours 的未成交指令作废
                pos.w_cur = 0.0
        # 5) 记一行账本
        cash += flows[0]
        unrealized = _unrealized(positions)
        equity = cash + unrealized
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
        rows.append(
            (now, equity, cash, unrealized, gross, sum(1 for p in positions.values() if p.qty > 0.0), sum(1 for p in positions.values() if p.qty < 0.0),
             flows[1], funding_flow, flows[2], flows[3])
        )
        if now.hour == 23:
            day_equity.append(equity)  # 该自然日 23:00 的权益已闭合，之后的决策点才可以用它
    ledger = pl.DataFrame(rows, schema=LEDGER_SCHEMA, orient="row")
    equity = ledger["equity"].to_numpy()
    symbol_rows = [
        (
            dense.symbols[j], pos.realized, pos.funding, pos.fees,
            pos.qty * (pos.last_price - pos.avg_cost) if pos.qty != 0.0 else 0.0,
        )
        for j, pos in sorted(positions.items())
        if pos.qty != 0.0 or pos.realized or pos.funding or pos.fees  # 有过成交、资金费或期末仍持仓的合约
    ]
    symbols = pl.DataFrame(
        [(symbol, a, b, c, d, a + b - c + d) for symbol, a, b, c, d in symbol_rows], schema=SYMBOL_SCHEMA, orient="row"
    )
    pnl = {
        "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
        "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": _unrealized(positions),
    }
    pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
    counts["n_open_end"] = sum(1 for pos in positions.values() if pos.qty != 0.0)
    return BacktestResult(
        start=start, end=end, cost=cost, rules=rules, ledger=ledger, fills=pl.DataFrame(fill_rows, schema=FILL_SCHEMA, orient="row"),
        symbols=symbols, equity=equity, timestamps=ledger["timestamp"], counts=dict(counts), pnl=pnl,
        identity_error=abs(float(equity[-1]) - rules.initial_equity - pnl["net"]), max_target_leverage=max_target,
        max_mtm_leverage=max_mtm,
        trace=pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, orient="row") if rules.phase10 else None,
    )

# --------------------------------------------------------------------------------------
# 绩效、分年度、集中度与冲击日诊断
# --------------------------------------------------------------------------------------
PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate",
    "worst_month", "worst_quarter", "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
)
_NO_BTC: dict[str, Any] = {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}


def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[list[date], np.ndarray]:
    """日权益：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return [], values
    days = timestamps.dt.date().to_list()
    is_last = np.append(np.array(days[:-1], dtype=object) != np.array(days[1:], dtype=object), True)
    return [day for day, last in zip(days, is_last, strict=True) if last], values[is_last]


def daily_returns(daily: np.ndarray, *, initial_equity: float) -> np.ndarray:
    """日简单收益 ``r_d = E_d / E_{d-1} - 1``（首日的前值取初始权益）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.concatenate(([initial_equity], values[:-1])) - 1.0 if values.size else values


def sharpe_of(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    """净夏普（日线 365 天年化，锁定裁判层 :func:`src.judge.metrics.performance_metrics`）。"""
    return float(mt.performance_metrics(np.asarray(returns, dtype=float), periods_per_year)["sharpe"])


def btc_daily_returns(dense: DensePanel, symbol: str, start: datetime, end: datetime) -> dict[date, float]:
    """参照合约的日收益：每个 UTC 自然日最后一根有效 1H K 线的 ``close`` 对前一日；首日的前值取 ``start`` 前一天的日收盘。"""
    j = dense.index_of(symbol)
    valid_close = np.where(dense.valid[j], dense.close[j], np.nan)
    first = dense.hour_index(start) - 24
    closes: dict[int, float] = {}
    for day in range((dense.hour_index(end) - first) // 24 + 1):
        window = valid_close[first + 24 * day : first + 24 * (day + 1)]
        finite = window[np.isfinite(window)]
        if finite.size:
            closes[day] = float(finite[-1])
    origin = (start - timedelta(days=1)).date()
    return {
        (origin + timedelta(days=day)): closes[day] / closes[day - 1] - 1.0
        for day in sorted(closes) if day >= 1 and (origin + timedelta(days=day)) >= start.date()
    }


def _btc_exposure(returns: np.ndarray, btc: np.ndarray) -> dict[str, Any]:
    x, y = np.asarray(btc, dtype=float), np.asarray(returns, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2:
        return {**_NO_BTC, "n_btc_days": int(x.size)}
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return {
        "realized_btc_beta": sxy / sxx if sxx > 0 else None,
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None,
        "n_btc_days": int(x.size),
    }


def performance(
    dates: list[date], daily: np.ndarray, *, hourly_equity: np.ndarray, btc_ret: dict[date, float], initial_equity: float,
    periods_per_year: int,
) -> dict[str, Any]:
    """日权益序列上的绩效指标（年化 / 夏普 / 回撤走锁定裁判层；小时级最大回撤另按逐小时权益、含初始权益点）。"""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(PERFORMANCE_KEYS)
    returns = daily_returns(values, initial_equity=initial_equity)
    base = mt.performance_metrics(returns, periods_per_year)
    frame = pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date), "ret": returns}).with_columns(
        pl.col("date").dt.year().alias("y"), pl.col("date").dt.month().alias("m"), pl.col("date").dt.quarter().alias("q")
    )
    compound = (pl.col("ret") + 1.0).product() - 1.0
    worst_month = frame.group_by("y", "m").agg(compound.alias("value"))["value"].min()
    worst_quarter = frame.group_by("y", "q").agg(compound.alias("value"))["value"].min()
    exposure = _btc_exposure(returns, np.array([btc_ret.get(day, np.nan) for day in dates], dtype=float))
    return {
        "n_days": int(values.size), "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([initial_equity], np.asarray(hourly_equity, dtype=float)))),
        "worst_month": float(worst_month), "worst_quarter": float(worst_quarter), **exposure,
    }


def _period_label(first: date, last: date) -> str:
    """区间标签：完整自然年 → ``2024``；否则 ``2023-12``、``2026-01~11``。"""
    if first == date(first.year, 1, 1) and last == date(first.year, 12, 31):
        return str(first.year)
    head, tail = f"{first.year}-{first.month:02d}", f"{last.month:02d}"
    return head if first.month == last.month else f"{head}~{tail}"


def yearly_multiples(dates: list[date], daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    if not dates:
        return []
    rows: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for year in sorted({day.year for day in dates}):
        picked = [k for k, day in enumerate(dates) if day.year == year]
        end_equity = float(daily[picked[-1]])
        rows.append(
            {"year": year, "period": _period_label(dates[picked[0]], dates[picked[-1]]), "n_days": len(picked),
             "nav": end_equity / start_equity, "start_date": dates[picked[0]].isoformat(), "end_date": dates[picked[-1]].isoformat()}
        )
        start_equity = end_equity
    return rows


def concentration(symbols: pl.DataFrame) -> dict[str, Any]:
    """逐币种净损益的集中度：Top-1 / Top-3 贡献币种占全部净损益与占盈利币种净损益合计的比例（分母不为正时记 None）。"""
    if symbols.height == 0:
        return {"n_symbols": 0, "sum_net_pnl": 0.0, "top1": None, "top3": None}
    ranked = symbols.sort(["net_pnl", "symbol"], descending=[True, False])
    total, positive = float(ranked["net_pnl"].sum()), float(ranked.filter(pl.col("net_pnl") > 0)["net_pnl"].sum())

    def block(rows: pl.DataFrame) -> dict[str, Any]:
        amount = float(rows["net_pnl"].sum())
        return {
            "symbols": rows["symbol"].to_list(), "net_pnl": amount,
            "share_of_net": amount / total if total > 0 else None, "share_of_positive": amount / positive if positive > 0 else None,
        }

    return {
        "n_symbols": int(ranked.height), "sum_net_pnl": total, "top1": block(ranked.head(1)), "top3": block(ranked.head(3)),
        "top_symbols": ranked.head(5).to_dicts(),
    }


def shock_days(
    dates: list[date], returns: np.ndarray, *, top_quantile: float = 0.05, leave: int = 2
) -> dict[str, Any]:
    """24H 冲击日聚类：剔除最赚钱的 ``leave`` 个冲击后的剩余净夏普。

    * **冲击日** = 日净收益落在全样本最高的 ``top_quantile``（缺省 5%）之内的日子（含边界）；
    * **冲击** = 冲击日里按 24H 相邻（自然日连续）聚成的一簇，按簇内复利收益从高到低排序；
    * 剔除前 ``leave`` 个冲击的全部日子，在剩余日子的日收益上重算净夏普（365 天年化）；
    * 另给一个不依赖分位阈值的朴素口径 ``leave_best_days_sharpe``：直接剔除单日收益最高的 ``leave`` 天。
    """
    values = np.asarray(returns, dtype=float)
    if values.size == 0:
        return {"threshold_return": None, "n_shocks": 0, "shocks": [], "leave_sharpe": None, "leave_n_days": 0,
                "leave_best_days_sharpe": None, "best_days": []}
    threshold = float(np.quantile(values, 1.0 - top_quantile))
    clusters: list[list[int]] = []
    for k in np.flatnonzero(values >= threshold):  # 下标升序：与前一个冲击日相邻（相差不超过 24h）就归入同一簇
        if clusters and (dates[int(k)] - dates[clusters[-1][-1]]).days <= 1:
            clusters[-1].append(int(k))
        else:
            clusters.append([int(k)])

    def gain(cluster: list[int]) -> float:
        return float(np.prod(1.0 + values[cluster]) - 1.0)

    ranked = sorted(clusters, key=lambda cluster: -gain(cluster))
    removed = {k for cluster in ranked[:leave] for k in cluster}
    best = [int(k) for k in np.argsort(-values, kind="stable")[:leave]]

    def left(excluded: set[int]) -> float | None:
        kept = [k for k in range(values.size) if k not in excluded]
        return sharpe_of(values[kept]) if kept else None

    return {
        "threshold_return": threshold, "n_shocks": len(ranked),
        "shocks": [
            {"start": dates[c[0]].isoformat(), "end": dates[c[-1]].isoformat(), "n_days": len(c), "return": gain(c)}
            for c in ranked[:5]
        ],
        "leave_sharpe": left(removed), "leave_n_days": values.size - len(removed),
        "leave_best_days_sharpe": left(set(best)),
        "best_days": [{"date": dates[k].isoformat(), "return": float(values[k])} for k in sorted(best)],
    }


# --------------------------------------------------------------------------------------
# 一次重放的完整评价
# --------------------------------------------------------------------------------------
def evaluate(
    result: BacktestResult, *, btc_ret: dict[date, float], shock_top_quantile: float = 0.05, with_series: bool = False
) -> dict[str, Any]:
    """一条账本的绩效、分年度净值倍数、换手、损益拆解、集中度与冲击日诊断。``with_series`` 时另带日收益序列。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    periods_per_year = result.rules.periods_per_year
    returns = daily_returns(daily, initial_equity=result.rules.initial_equity)
    traded, n_days = math.fsum(result.ledger["traded"]), len(dates)
    out: dict[str, Any] = {
        "metrics": performance(
            dates, daily, hourly_equity=result.equity, btc_ret=btc_ret, initial_equity=result.rules.initial_equity,
            periods_per_year=periods_per_year,
        ),
        "pnl": dict(result.pnl),
        "yearly": yearly_multiples(dates, daily, initial_equity=result.rules.initial_equity),
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": traded / (n_days / 30.4375) if n_days else None,
            "daily_one_way_turnover": traded / n_days if n_days else None,
        },
        "concentration": concentration(result.symbols),
        "shock": shock_days(dates, returns, top_quantile=shock_top_quantile),
        "counts": dict(result.counts), "identity_error": result.identity_error,
        "max_target_leverage": result.max_target_leverage, "max_mtm_leverage": result.max_mtm_leverage,
        "sum_price_pnl": result.pnl["sum_price_pnl"], "sum_funding": result.pnl["sum_funding"], "sum_fees": result.pnl["sum_fees"],
    }
    if result.trace is not None:  # 阶段十映射：组合波动缩放的分布与约束后的净敞口
        scaled = result.trace["s_vol"].to_numpy()
        out["vol_scale"] = {
            "n_decisions": int(result.trace.height), "n_scaled": int((scaled < 1.0).sum()), "min": float(scaled.min()),
            "median": float(np.median(scaled)), "mean": float(scaled.mean()),
        }
        if result.rules.net_exposure_cap is not None:
            out["max_net_exposure"] = float(np.abs(result.trace["net_after"].to_numpy()).max(initial=0.0))
    if with_series:
        out["daily_dates"] = [day.isoformat() for day in dates]
        out["daily_returns"] = returns.tolist()
    return out


def replay(
    dense: DensePanel, pools: dict[datetime, list[str]], preds: Predictions, rules: TradingRules, levels: dict[str, CostSpec], *,
    base_tag: str, start: datetime, end: datetime, btc_ret: dict[date, float], phases: tuple[int, ...] = PHASE_HOURS,
    shock_top_quantile: float = 0.05,
) -> dict[str, Any]:
    """5 档成本各做一次完整独立重放，另在基准档上做 ``phases`` 个相位的日频敏感性重放（预测不变，只限制决策时点）。

    日收益序列缺省只随基准档落盘；阶段十映射开启后每档都带（组合波动缩放让各档账本各有自己的路径，对比报告要在基准档与
    压力档上分别做区块重采样）。
    """
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    for tag, cost in levels.items():
        result = run_backtest(dense, pools, preds, rules, cost, start=start, end=end)
        out["levels"][tag] = evaluate(
            result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=tag == base_tag or rules.phase10
        )
        if tag == base_tag:
            out["ledger"] = result.ledger
            out["fills"] = result.fills
    base = levels[base_tag]
    for hour in phases:
        result = run_backtest(dense, pools, preds, rules, base, start=start, end=end, phase_hours=(hour,))
        out["phases"][str(hour)] = evaluate(result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile)
    return out


__all__ = [
    "ACTIONS", "COUNT_KEYS", "CS_DEMEAN", "CostSpec", "EXIT", "EXIT_POOL", "FILL_SCHEMA", "HOLD", "KEPT", "LEDGER_SCHEMA", "MAKER",
    "MTM", "OPEN", "PERFORMANCE_KEYS", "PHASE10_TRADING_KEYS", "PHASE_HOURS", "RAW", "Predictions", "REVERSE", "RESIZE", "STAY",
    "SYMBOL_SCHEMA", "SIGNAL_MODES", "TARGET", "TRACE_SCHEMA", "VOL_FLOOR", "TradingRules", "WEIGHT_STATE_MODES", "BacktestResult",
    "base_weight", "btc_daily_returns", "cap_net_exposure", "concentration", "cost_levels", "daily_equity", "daily_returns",
    "decide_target", "demean_scores", "evaluate", "fit_gross", "gross_and_net", "leverage_scale", "map_targets", "performance",
    "replay", "run_backtest", "sharpe_of", "shock_days", "vol_scale", "yearly_multiples",
]
