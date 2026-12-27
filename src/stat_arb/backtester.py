"""【统计套利 · 交易映射与账本】均值回归滞后状态机 + 账户级约束流水线 + 逐小时净仓位与资金费账本
（docs/PHASE26_TASK_SPEC.md 第 3.3 节、登记口径 K26-10 / K26-11）。

账本模型、事件顺序、撮合与资金费规则与既有纯规则子包的账本同一口径（分支隔离不允许导入，这里独立实现）：

* **状态机**（每个决策点、每个有信号 ``z`` 的币池合约；``w_cur`` 是持仓的真实盯市权重）：``z`` 是偏离度（高 = 高估）。
  空仓 ``z <= −1.50`` 开多、``z >= +1.50`` 开空；多仓 ``z >= +1.50`` 反手做空、``z >= −0.50`` 平仓；空仓 ``z <= −1.50`` 反手做多、
  ``z <= +0.50`` 平仓；维持的仓位仅当 ``|w_base − w_cur| > 0.03``（防抖死区）时调仓；没有信号的持仓顺延；退池合约目标权重 0；
* **资金费过滤**：新开（含反手的新腿）时，决策时点之前 24h 的有效资金费率之和的逆向负担 >= ``8 bps`` → 开仓取消、反手降级为只平旧仓；
* **最大持有**：自发出开仓指令的决策时点起满 168 小时后的第一个决策时点按常规指令平仓（``exit_time``）；
* **定仓** ``w_base = min(0.15, (0.15 / sqrt(365)) / (sigma_day × sqrt(6)))``，``sigma_day = clip(72h 已实现日波动, 0.01, 0.30)``；
* **账户级流水线**（固定顺序）：净敞口硬上限 ``|Σ 多 − Σ 空| <= 0.10``（只等比缩重侧）→ 组合级因果波动率缩放 × 外部 Regime 乘数
  （只用截至 ``t`` 已闭合的最近 20 个自然日 23:00 权益，至少 15 天，``s_vol = clip(0.15 / σ̂, 0.25, 1.00)``；乘数缺省 1.0）→ 总名义杠杆上限 ``1.00``；
* **逐小时事件驱动账本**（初始权益 1.0）：``t`` 时刻的指令在该小时 1H ``open`` 成交并计单边费用，缺线顺延到之后第一根有效 ``open``；
  结算小时结束时仍持仓则 ``funding_pnl = −qty × close_t × funding_rate_t``；连续 24 小时缺线按最后有效 ``close`` 强平并计 **Taker** 费用；
  逐小时按 ``close`` 盯市，恒等式 ``E_end − E0 = Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动``；
* **Maker 档（1H 触价回退）**：买（数量增加）在该小时 ``low < open`` 严格成立时按 ``open`` 以 Maker 费成交，卖在 ``high > open`` 严格成立时同理；
  否则按该小时 ``close`` 以 Taker 费成交；缺线强平一律 Taker。四档 Taker 档不受影响；
* **每个小时 ``t`` 的事件顺序**：0. 月初刷新当月币池；1. 决策点；2. 开盘成交；3. 资金费结算；4. 盯市与缺线保护；5. 记一行账本。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .signals import SignalTable, is_decision, sensitivity_phases
from .universe import DensePanel

OPEN, REVERSE, EXIT, EXIT_POOL, EXIT_TIME, RESIZE, HOLD, STAY, KEPT = (
    "open", "reverse", "exit", "exit_pool", "exit_time", "resize", "hold", "stay", "kept",
)
MAKER = "maker"
FUNDING_FILTER_HOURS = 24
EPOCH = date(1970, 1, 1)
VOL_FLOOR = 1e-8
DECISION_HOURS: tuple[int, ...] = (24, 8)


@dataclass(frozen=True)
class TradingRules:
    """状态机、定仓与账户级约束的事前锁定常数（全部来自配置）。"""

    entry_z: float = 1.50
    exit_z: float = 0.50
    max_hold_hours: int = 168
    funding_filter_24h_cap: float = 0.0008
    rebalance_deadband: float = 0.03
    target_vol_ann: float = 0.15
    n_eff: float = 6.0
    max_single_weight: float = 0.15
    max_gross_leverage: float = 1.00
    net_exposure_cap: float = 0.10
    sigma_min: float = 0.01
    sigma_max: float = 0.30
    stale_hours: int = 24
    initial_equity: float = 1.0
    periods_per_year: int = 365
    decision_hours: int = 24
    portfolio_vol_target_ann: float = 0.15
    portfolio_vol_lookback_days: int = 20
    portfolio_vol_min_days: int = 15
    portfolio_vol_scale_min: float = 0.25
    portfolio_vol_scale_max: float = 1.00

    def __post_init__(self) -> None:
        if min(self.exit_z, self.rebalance_deadband, self.target_vol_ann, self.n_eff) <= 0:
            raise ValueError("平仓门槛、防抖死区、目标波动与 N_eff 必须 > 0")
        if not 0.0 < self.exit_z <= self.entry_z:
            raise ValueError("需要 0 < exit_z <= entry_z")
        if self.max_hold_hours < 1 or self.funding_filter_24h_cap < 0:
            raise ValueError("max_hold_hours 必须 >= 1，资金费过滤上限必须 >= 0（0 = 关闭）")
        if not 0.0 < self.sigma_min < self.sigma_max:
            raise ValueError("需要 0 < sigma_min < sigma_max")
        if min(self.max_single_weight, self.max_gross_leverage, self.net_exposure_cap, self.initial_equity) <= 0:
            raise ValueError("单币上限、杠杆上限、净敞口上限与初始权益必须 > 0")
        if self.net_exposure_cap > self.max_gross_leverage:
            raise ValueError("net_exposure_cap 不能大于 max_gross_leverage")
        if self.stale_hours < 1 or self.decision_hours not in DECISION_HOURS:
            raise ValueError(f"stale_hours 必须 >= 1，decision_hours 只能是 {DECISION_HOURS} 之一")
        if self.portfolio_vol_target_ann <= 0 or self.portfolio_vol_lookback_days < 1 or not 1 <= self.portfolio_vol_min_days <= self.portfolio_vol_lookback_days:
            raise ValueError("组合波动缩放：目标必须 > 0，回看天数 >= 1 且 1 <= 最少天数 <= 回看天数")
        if not 0.0 < self.portfolio_vol_scale_min <= self.portfolio_vol_scale_max:
            raise ValueError("需要 0 < portfolio_vol_scale_min <= portfolio_vol_scale_max")

    @property
    def phases(self) -> tuple[int, ...]:
        """相位敏感性要报的全部相位（只描述）。"""
        return sensitivity_phases(self.decision_hours)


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


# --------------------------------------------------------------------------------------
# 交易映射（纯函数）
# --------------------------------------------------------------------------------------
def base_weight(sigma_day: np.ndarray | float, rules: TradingRules) -> np.ndarray:
    """单币波动率定仓的基础目标绝对权重 ``min(max_single_weight, (target_vol / sqrt(365)) / (sigma_day × sqrt(N_eff)))``。"""
    sigma = np.clip(np.asarray(sigma_day, dtype=np.float64), rules.sigma_min, rules.sigma_max)
    with np.errstate(invalid="ignore"):
        return np.minimum(rules.max_single_weight, rules.target_vol_ann / math.sqrt(365.0) / (sigma * math.sqrt(rules.n_eff)))


def funding_blocked(funding_sum: float, side: int, cap: float) -> bool:
    """资金费过滤：``funding_sum`` 是决策时点之前 24h 的有效资金费率之和；``side = +1`` 新开多看 ``funding_sum``、``−1`` 新开空看 ``−funding_sum``。"""
    return cap > 0.0 and side * float(funding_sum) >= cap


def new_entry_blocked(w_cur: float, score: float, funding_sum: float, rules: TradingRules) -> bool:
    """这个决策点上本来会建立的新腿（空仓开仓，或持仓与信号同向时的反手新腿）是否被资金费过滤拦下。"""
    if abs(score) < rules.entry_z:
        return False
    side = 1 if score < 0.0 else -1  # 低估（z 为负）开多，高估开空
    if w_cur != 0.0 and (w_cur > 0.0) != (score > 0.0):
        return False  # 信号只是让持仓回到中性区之外的同向一侧：没有新腿
    return funding_blocked(funding_sum, side, rules.funding_filter_24h_cap)


def decide_target(w_cur: float, score: float, w_base: float, rules: TradingRules, *, funding_sum: float = 0.0) -> tuple[float, str]:
    """均值回归滞后状态转移：返回 ``(目标权重, 动作)``；动作为 ``hold`` / ``stay`` 时不发指令。

    ``funding_sum`` 是资金费过滤的输入（新开的那一侧逆向负担 >= 上限）：开仓取消，反手降级为只平旧仓。
    """
    cap = rules.funding_filter_24h_cap
    if w_cur == 0.0:
        if score <= -rules.entry_z:
            return (0.0, STAY) if funding_blocked(funding_sum, 1, cap) else (w_base, OPEN)
        if score >= rules.entry_z:
            return (0.0, STAY) if funding_blocked(funding_sum, -1, cap) else (-w_base, OPEN)
        return 0.0, STAY
    if w_cur > 0.0:
        if score >= rules.entry_z:
            return (0.0, EXIT) if funding_blocked(funding_sum, -1, cap) else (-w_base, REVERSE)
        if score >= -rules.exit_z:
            return 0.0, EXIT
        if abs(w_base - w_cur) > rules.rebalance_deadband:
            return w_base, RESIZE
        return w_cur, HOLD
    if score <= -rules.entry_z:
        return (0.0, EXIT) if funding_blocked(funding_sum, 1, cap) else (w_base, REVERSE)
    if score <= rules.exit_z:
        return 0.0, EXIT
    if abs(w_base - abs(w_cur)) > rules.rebalance_deadband:
        return -w_base, RESIZE
    return w_cur, HOLD


def gross_and_net(weights: Mapping[int, float]) -> tuple[float, float]:
    """``(Σ|w|, L − S)``：总名义杠杆与净敞口。"""
    longs = [w for w in weights.values() if w > 0.0]
    shorts = [-w for w in weights.values() if w < 0.0]
    return math.fsum(abs(w) for w in weights.values()), math.fsum(longs) - math.fsum(shorts)


def cap_net_exposure(weights: Mapping[int, float], cap: float) -> dict[int, float]:
    """净敞口硬约束：净敞口的绝对值超过 ``cap`` 时只把超出的那一侧等比乘到恰好达标，另一侧一个比特都不动；浮点尾差逐 ulp 修到严格不超。"""
    out = dict(weights)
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
    for _ in range(64):
        long_sum, short_sum = math.fsum(out[j] for j in longs), math.fsum(-out[j] for j in shorts)
        if abs(long_sum - short_sum) <= cap:
            break
        largest = max(side, key=lambda j: (abs(out[j]), -j))
        out[largest] = math.nextafter(out[largest], 0.0)
    return out


def fit_gross(weights: Mapping[int, float], cap: float) -> dict[int, float]:
    """总名义杠杆硬上限：``Σ |w| > cap`` 时全部目标等比缩放，并把浮点尾差逐 ulp 修到严格 ``Σ |w| <= cap``。"""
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
    """组合级因果波动率缩放系数。返回 ``(s_vol, 参与计算的日收益个数, 年化已实现波动率或 None)``。

    ``day_equity`` 是截至上一根已闭合 K 线、各 UTC 自然日 23:00 的权益（升序）；首日收益的前值取初始权益。只取最近
    ``portfolio_vol_lookback_days`` 个日收益：不足 ``portfolio_vol_min_days`` 天或年化波动不超过 :data:`VOL_FLOOR` 时 ``s_vol = 1``；
    权益序列出现非正或非有限值时波动率没有定义，取最保守的 ``scale_min``。
    """
    target = rules.portfolio_vol_target_ann
    points = np.asarray([rules.initial_equity, *day_equity][-(rules.portfolio_vol_lookback_days + 1) :], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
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
    initial: Mapping[int, float], *, rules: TradingRules, day_equity: Sequence[float], multiplier: float = 1.0,
) -> tuple[dict[int, float], dict[str, Any]]:
    """账户级流水线（固定顺序）：净敞口硬约束 → 组合波动缩放 × 外部 Regime 乘数（同一步）→ 总名义杠杆上限；返回最终目标权重与一行诊断。"""
    weights = dict(initial)
    info: dict[str, Any] = dict(zip(("gross_before", "net_before"), gross_and_net(weights), strict=True))
    weights = cap_net_exposure(weights, rules.net_exposure_cap)
    scale, n_days, sigma = vol_scale(day_equity, rules)
    factor = scale * float(multiplier)
    weights = {j: w * factor for j, w in weights.items()}
    weights = fit_gross(weights, rules.max_gross_leverage)
    info.update(s_vol=scale, regime=float(multiplier), vol_days=n_days, sigma=sigma)
    info.update(zip(("gross_after", "net_after"), gross_and_net(weights), strict=True))
    return weights, info


# --------------------------------------------------------------------------------------
# 逐小时净仓位账本
# --------------------------------------------------------------------------------------
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "equity": pl.Float64,  # 该小时收盘后的权益（初始净值单位）
    "cash": pl.Float64,  # E0 + 已实现价格损益 + 资金费收支 − 费用
    "unrealized": pl.Float64,  # 持仓浮动盈亏（按最后有效 close）
    "gross_notional": pl.Float64,  # Σ |qty| × 最后有效 close
    "net_notional": pl.Float64,  # Σ 带符号 qty × 最后有效 close
    "n_long": pl.UInt32,
    "n_short": pl.UInt32,
    # 以下是该小时内的流量（不是累计值）
    "price_pnl": pl.Float64,  # 成交了结的已实现价格损益
    "funding_pnl": pl.Float64,  # 资金费收支（+ 为收入）
    "fees": pl.Float64,  # 成交费用
    "traded": pl.Float64,  # 成交的订单名义（单边）
}
FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": pl.Datetime("ms", "UTC"), "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64,
    "notional": pl.Float64, "fee_rate": pl.Float64, "fee": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
}
SYMBOL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "unrealized_end": pl.Float64, "net_pnl": pl.Float64,
}
TRACE_SCHEMA: dict[str, pl.DataType] = {  # 每个决策点一行
    "hour_idx": pl.Int64, "s_vol": pl.Float64, "regime": pl.Float64, "vol_days": pl.Int32, "sigma": pl.Float64, "gross_before": pl.Float64,
    "gross_after": pl.Float64, "net_before": pl.Float64, "net_after": pl.Float64, "n_orders": pl.UInt32, "n_scores": pl.UInt32, "n_active": pl.UInt32,
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_deferred", "n_stale_closes", "n_exit_pool", "n_exit_time", "n_open_end", "n_skipped", "n_funding_blocked", "n_maker_fills",
)


@dataclass
class _Pos:
    """一个合约的净持仓（数量带符号：多头为正）与逐币种损益归因；``entry_hour`` 是发出建仓 / 反手指令的决策小时下标。"""

    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0  # 连续缺线小时数
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0
    entry_hour: int = -1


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
    phase: int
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
    max_net_exposure: float  # 流水线之后决策时点净敞口绝对值的最大值
    max_mtm_net_exposure: float  # 盯市净敞口绝对值 / 权益 的最大值
    trace: pl.DataFrame

def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到成交后的目标数量 ``target``（= 目标名义 / 开盘价）：更新数量与平均成本，返回这笔成交了结的已实现价格损益。"""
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


def _book_weights(positions: dict[int, _Pos], pending: dict[int, _Order], equity_dec: float) -> tuple[dict[int, float], dict[int, float]]:
    """``(账面当前权重, 送入状态机的 w_cur)``：状态机读真实盯市权重 ``qty × last_price / E_dec``；指令尚未成交的合约状态机读到 0，
    但账面按指令的目标权重计入敞口。"""
    book: dict[int, float] = {}
    state: dict[int, float] = {}
    for j, pos in positions.items():
        held = pos.qty != 0.0 and equity_dec > 0.0
        weight = pos.qty * pos.last_price / equity_dec if held else 0.0
        if held:
            book[j] = weight
        if weight != 0.0:
            state[j] = weight
    for j, order in pending.items():
        if positions[j].qty == 0.0 and order.weight != 0.0:
            book.setdefault(j, order.weight)
    return book, state


def funding_sum(dense: DensePanel, j: int, i: int) -> float:
    """决策小时 ``i`` 之前 ``FUNDING_FILTER_HOURS`` 小时（``[i − 24, i − 1]``）的有效资金费率之和。"""
    lo = i - FUNDING_FILTER_HOURS
    return float(dense.cum_funding[j, i - 1] - (dense.cum_funding[j, lo - 1] if lo - 1 >= 0 else 0.0))


def run_backtest(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: TradingRules, cost: CostSpec, *,
    start: datetime, end: datetime, phase: int | None = None, regime: np.ndarray | None = None,
) -> BacktestResult:
    """在 ``[start, end]`` 的 1H 整点网格上逐小时回放（事件顺序见模块文档）。

    Args:
        pools: ``month_start -> 当月币池成员``（:func:`src.stat_arb.universe.monthly_pools`）。
        table: 信号表；只有得分与已实现波动都有限的 ``(决策时点, 合约)`` 才会进入状态机。
        phase: 相位敏感性重放用的相位（决策小时的平移）；缺省 0。
        regime: 可选的外部 Regime 乘数序列（与面板小时轴对齐，``nan`` 记 1.0），与组合波动缩放同一步乘在全部目标权重上。
    """
    if regime is not None and np.asarray(regime).shape != (dense.n_hours,):
        raise ValueError("regime 乘数序列必须与面板小时轴等长")
    lookup = {
        (int(h), int(j)): (float(s), float(v))
        for h, j, s, v in zip(table.hour_idx, table.symbol_idx, table.score, table.sigma_day, strict=True)
        if np.isfinite(s) and np.isfinite(v)
    }
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    positions: dict[int, _Pos] = {}
    pending: dict[int, _Order] = {}
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []
    counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
    cash = rules.initial_equity
    current: list[int] = []
    current_set: set[int] = set()
    pointer = 0
    max_target = max_mtm = max_net = max_mtm_net = 0.0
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
        counts["n_maker_fills"] += int(priced_by == "open" and cost.tag == MAKER and rate == cost.fee_one_way)

    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        while pointer < len(stamps) and stamps[pointer] <= now:  # 0) 月初刷新当月币池
            current = [index_of[s] for s in pools[stamps[pointer]] if s in index_of]
            current_set = set(current)
            pointer += 1
        flows = [0.0, 0.0, 0.0, 0.0]  # [现金收支, 价格损益, 费用, 成交名义]
        funding_flow = 0.0
        if is_decision(now, rules.decision_hours, 0 if phase is None else int(phase)):  # 1) 决策点：状态机 → 账户级流水线 → 发指令
            targets: dict[int, tuple[float, str]] = {}
            for j, pos in positions.items():  # 退池 / 超时：目标 0
                if (pos.qty != 0.0 or j in pending) and j not in current_set:
                    targets[j] = (0.0, EXIT_POOL)
                elif pos.entry_hour >= 0 and i - pos.entry_hour >= rules.max_hold_hours and (pos.qty != 0.0 or j in pending):
                    targets.setdefault(j, (0.0, EXIT_TIME))
            equity_dec = cash + _unrealized(positions)
            book_weights, state = _book_weights(positions, pending, equity_dec)
            initial: dict[int, float] = dict.fromkeys(targets, 0.0)
            kinds: dict[int, str] = {j: kind for j, (_, kind) in targets.items()}
            n_scores = 0
            if equity_dec > 0.0:
                for j in current:  # 币池内有有效信号的合约才进入状态机
                    hit = lookup.get((i, j))
                    if hit is not None:
                        funding = funding_sum(dense, j, i)
                        initial[j], kinds[j] = decide_target(state.get(j, 0.0), hit[0], float(base_weight(hit[1], rules)), rules, funding_sum=funding)
                        counts["n_funding_blocked"] += int(new_entry_blocked(state.get(j, 0.0), hit[0], funding, rules))
                        n_scores += 1
            for j, weight in book_weights.items():  # 本期没有有效信号也没有退池 / 超时的持仓：权重照账面值进入流水线
                if j not in initial:
                    initial[j], kinds[j] = weight, KEPT
            multiplier = 1.0 if regime is None else float(regime[i])
            if not np.isfinite(multiplier):
                multiplier = 1.0
            final, info = map_targets(initial, rules=rules, day_equity=day_equity, multiplier=multiplier)
            n_orders = 0
            for j in sorted(final):
                weight, kind = final[j], kinds[j]
                positions.setdefault(j, _Pos())
                resize = kind in (HOLD, KEPT) and j in book_weights and abs(weight - book_weights[j]) > rules.rebalance_deadband
                if kind == STAY and j in pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
                    pending.pop(j, None)
                if kind not in (HOLD, STAY, KEPT) or resize:
                    label = RESIZE if resize and kind != RESIZE else kind
                    prior = pending.get(j)
                    repeated = prior is not None and prior.kind == label and label == EXIT_POOL
                    pending[j] = _Order(weight * equity_dec, now, weight, label)  # 同一合约的新指令取代旧指令
                    if kind in (OPEN, REVERSE):  # 建仓 / 反手：记发出指令的决策小时（最大持有的起点）
                        positions[j].entry_hour = i
                    if not repeated:  # 缺线期间每个决策点重申的同一道退池 / 超时指令只算一次
                        n_orders += 1
                        counts["n_exit_pool"] += int(label == EXIT_POOL)
                        counts["n_exit_time"] += int(label == EXIT_TIME)
            max_target = max(max_target, info["gross_after"])
            max_net = max(max_net, abs(info["net_after"]))
            counts["n_decisions"] += 1
            counts["n_orders"] += n_orders
            counts["n_skipped"] += int(n_scores == 0)
            trace_rows.append(
                (i, info["s_vol"], info["regime"], info["vol_days"], info["sigma"], info["gross_before"], info["gross_after"], info["net_before"], info["net_after"], n_orders, n_scores, len(current))
            )
        for j in sorted(pending):  # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open；Maker 档按 1H 触价回退
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            price = float(dense.open[j, i])
            target_qty = order.target_notional / price  # 全平的目标名义为 0 → 目标数量精确为 0
            if abs((target_qty - positions[j].qty) * price) > 1e-12:  # 目标与现状无差的指令不产生成交
                rate, fill_price, priced_by = cost.fee_one_way, price, "open"
                if cost.tag == MAKER:
                    touched = float(dense.low[j, i]) < price if target_qty > positions[j].qty else float(dense.high[j, i]) > price
                    if not touched:
                        rate, fill_price, priced_by = cost.taker_one_way, float(dense.close[j, i]), "close"
                book(positions[j], j, order.kind, fill_price, target_qty, rate, priced_by, order.weight, flows)
                counts["n_fills"] += 1
        for j, pos in positions.items():  # 3) 资金费结算：结算小时结束时仍持仓的合约（结算小时 K 线无效则没有结算）
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
        for j, pos in list(positions.items()):  # 4) 盯市与缺线保护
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
        cash += flows[0]  # 5) 记一行账本
        unrealized = _unrealized(positions)
        equity = cash + unrealized
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        net = math.fsum(pos.qty * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
            max_mtm_net = max(max_mtm_net, abs(net) / equity)
        rows.append(
            (now, equity, cash, unrealized, gross, net, sum(1 for p in positions.values() if p.qty > 0.0), sum(1 for p in positions.values() if p.qty < 0.0),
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
        start=start, end=end, cost=cost, rules=rules, phase=0 if phase is None else int(phase), ledger=ledger,
        fills=pl.DataFrame(fill_rows, schema=FILL_SCHEMA, orient="row"), symbols=symbols, equity=equity, timestamps=ledger["timestamp"],
        counts=dict(counts), pnl=pnl, identity_error=abs(float(equity[-1]) - rules.initial_equity - pnl["net"]), max_target_leverage=max_target,
        max_mtm_leverage=max_mtm, max_net_exposure=max_net, max_mtm_net_exposure=max_mtm_net,
        trace=pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, orient="row"),
    )


# --------------------------------------------------------------------------------------
# 绩效、分年度、集中度与分段
# --------------------------------------------------------------------------------------
PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate", "worst_month", "worst_quarter",
)


def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[list[date], np.ndarray]:
    """日权益：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return [], values
    days = timestamps.dt.date().to_list()
    is_last = np.append(np.array(days[:-1], dtype=object) != np.array(days[1:], dtype=object), True)
    return [day for day, last in zip(days, is_last, strict=True) if last], values[is_last]


def daily_returns(daily: np.ndarray, *, initial_equity: float) -> np.ndarray:
    """日简单收益 ``r_d = E_d / E_{d-1} − 1``（首日的前值取 ``initial_equity``）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.concatenate(([initial_equity], values[:-1])) - 1.0 if values.size else values


def sharpe_of(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    """净夏普（日线 365 天年化，锁定裁判层 :func:`src.judge.metrics.performance_metrics`）。"""
    return float(mt.performance_metrics(np.asarray(returns, dtype=float), periods_per_year)["sharpe"])


def performance(dates: list[date], daily: np.ndarray, *, hourly_equity: np.ndarray, initial_equity: float, periods_per_year: int) -> dict[str, Any]:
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
    return {
        "n_days": int(values.size), "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([initial_equity], np.asarray(hourly_equity, dtype=float)))),
        "worst_month": float(frame.group_by("y", "m").agg(compound.alias("value"))["value"].min()),
        "worst_quarter": float(frame.group_by("y", "q").agg(compound.alias("value"))["value"].min()),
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
    nav = np.concatenate(([base], daily[picked]))
    return {
        "start": start.isoformat(), "end": end.isoformat(), "n_days": len(picked), "initial_equity": base, "total_return": float(daily[picked[-1]] / base - 1.0),
        **{key: metrics[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "calmar", "win_rate")},
        "max_drawdown": mt.max_drawdown(nav),
    }


def _period_label(first: date, last: date) -> str:
    """区间标签：完整自然年 → ``2024``；否则 ``2023-12``、``2026-01~05``。"""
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


# --------------------------------------------------------------------------------------
# 一次重放的完整评价
# --------------------------------------------------------------------------------------
def evaluate(
    result: BacktestResult, *, segments: Sequence[tuple[str, date, date]] = (), shock_top_quantile: float = 0.05,
) -> dict[str, Any]:
    """一条账本的绩效、登记的分段指标、分年度净值倍数、换手、损益拆解、集中度、冲击日与日收益序列。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    initial = result.rules.initial_equity
    returns = daily_returns(daily, initial_equity=initial)
    traded, n_days = math.fsum(result.ledger["traded"]), len(dates)
    scaled = result.trace["s_vol"].to_numpy()
    values = np.asarray(returns, dtype=float)
    threshold = float(np.quantile(values, 1.0 - shock_top_quantile)) if values.size else None
    out: dict[str, Any] = {
        "metrics": performance(dates, daily, hourly_equity=result.equity, initial_equity=initial, periods_per_year=result.rules.periods_per_year),
        "segments": {name: segment(dates, daily, start, end, initial_equity=initial) for name, start, end in segments},
        "pnl": dict(result.pnl),
        "yearly": yearly_multiples(dates, daily, initial_equity=initial),
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": traded / (n_days / 30.4375) if n_days else None,
            "annual_one_way_turnover": 12.0 * traded / (n_days / 30.4375) if n_days else None,
            "daily_one_way_turnover": traded / n_days if n_days else None,
        },
        "concentration": concentration(result.symbols),
        "shock": {"threshold_return": threshold, "n_shocks": int((values >= threshold).sum()) if threshold is not None else 0, "top_days": sorted(values.tolist(), reverse=True)[:5]},
        "counts": dict(result.counts), "identity_error": result.identity_error,
        "max_target_leverage": result.max_target_leverage, "max_mtm_leverage": result.max_mtm_leverage, "max_net_exposure": result.max_net_exposure,
        "max_mtm_net_exposure": result.max_mtm_net_exposure,
        "sum_price_pnl": result.pnl["sum_price_pnl"], "sum_funding": result.pnl["sum_funding"], "sum_fees": result.pnl["sum_fees"],
        "vol_scale": {
            "n_decisions": int(result.trace.height), "n_scaled": int((scaled < 1.0).sum()), "min": float(scaled.min()) if scaled.size else None,
            "median": float(np.median(scaled)) if scaled.size else None, "mean": float(scaled.mean()) if scaled.size else None,
        },
        "daily_dates": [day.isoformat() for day in dates], "daily_returns": returns.tolist(),
    }
    return out


def replay(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: TradingRules, levels: dict[str, CostSpec], *,
    base_tag: str, start: datetime, end: datetime, regime: np.ndarray | None = None, segments: Sequence[tuple[str, date, date]] = (),
) -> dict[str, Any]:
    """5 档成本各做一次完整独立重放，另在基准档上做全部相位的敏感性重放（信号不变，只平移决策时点）。"""
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    for tag, cost in levels.items():
        result = run_backtest(dense, pools, table, rules, cost, start=start, end=end, regime=regime)
        out["levels"][tag] = evaluate(result, segments=segments)
        if tag == base_tag:
            out["ledger"], out["fills"], out["trace"] = result.ledger, result.fills, result.trace
    base = levels[base_tag]
    for phase in rules.phases:
        result = run_backtest(dense, pools, table, rules, base, start=start, end=end, phase=phase, regime=regime)
        out["phases"][str(phase)] = evaluate(result, segments=segments)
    return out


__all__ = [
    "COUNT_KEYS", "DECISION_HOURS", "FILL_SCHEMA", "FUNDING_FILTER_HOURS", "LEDGER_SCHEMA", "MAKER", "OPEN", "PERFORMANCE_KEYS", "REVERSE", "STAY",
    "SYMBOL_SCHEMA", "TRACE_SCHEMA", "BacktestResult", "CostSpec", "TradingRules", "base_weight", "cap_net_exposure", "concentration", "cost_levels",
    "daily_equity", "daily_returns", "decide_target", "evaluate", "fit_gross", "funding_blocked", "funding_sum", "gross_and_net", "is_decision", "map_targets",
    "new_entry_blocked", "replay", "run_backtest", "segment", "sharpe_of", "vol_scale", "yearly_multiples",
]
