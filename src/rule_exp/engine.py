"""【RULE_EXP · 交易映射与账本】两族策略共用一套逐小时净仓位与资金费账本（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md 第 1 节）。

账本模型、事件顺序、撮合与资金费规则与全仓库同一口径（分支隔离不允许导入其他分支，这里独立实现）：

* **逐小时事件驱动账本**（初始权益 1.0）：``t`` 时刻的指令在该小时 1H ``open`` 成交并计单边费用，缺线顺延到之后第一根有效
  ``open``；结算小时结束时仍持仓则 ``funding_pnl = −qty × close_t × funding_rate_t``；连续 ``stale_hours`` 小时缺线按最后有效
  ``close`` 强平并计 **Taker** 费用；逐小时按 ``close`` 盯市，恒等式 ``E_end − E0 = Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动``；
* **每个小时 ``t`` 的事件顺序**：0. 月初刷新当月币池；1. 决策点（状态机 / 止损管理与加仓 / 新开仓 → 发指令）；2. 开盘成交；
  3. 止损触发（SQUEEZE：用本小时 high / low 触碰检查，成交在 ``min / max(open, stop)``，计 Taker 费）；4. 资金费结算；
  5. 盯市与缺线保护；6. 记一行账本。

两族交易映射
------------
* **目标状态机族**（SMART_LS / RESID_MOM，每日 UTC 00 决策）：每个得分有效的币池合约走滞后死区状态机，逆波动定仓
  ``w_base = min(max_single, (target_vol / sqrt(365)) / (sigma_day × sqrt(N_eff)))``；账户级流水线（固定顺序）净敞口硬上限
  ``|Σ 多 − Σ 空| <= net_cap``（只等比缩重侧）→ 总名义杠杆上限 ``gross_cap``。维持的仓位仅当 ``|w_base − w_cur| > deadband``
  时调仓；没有有效得分的持仓顺延；退池合约目标权重 0；
* **ATR 止损突破族**（SQUEEZE，每 4H 决策）：触发时按「单笔初始止损风险 = 权益 × risk_per_trade、初始止损 ``stop_atr × ATR_20``」
  定底仓 ``w = min(max_single, risk_per_trade / (stop_atr × ATR_20 / close))``，成交后止损 = 成交价 ∓ ``stop_atr × N``（``N`` 是入场
  时的 ``ATR_20``，固定单位）；之后每个决策时点用已闭合柱的最高价 / 最低价 − ``trail_atr × 当前 ATR_20`` 做只朝有利方向移动的
  移动止损。滚仓变体在浮盈（4H 收盘对成交价，以 ``N`` 计）达到 ``add_steps`` 的各级时，**先**把止损上移（保本 / 锁定
  ``lock_atr × N`` 利润）**再**加仓 ``add_steps`` 的比例 × 底仓；单币总上限 ``max_single``、总杠杆上限只等比压缩当次新开与加仓。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .signals import BAR_HOURS, HOURS_PER_DAY, RESID_MOM, SMART_LS, SQUEEZE, SignalTable
from .world import DensePanel

OPEN, ADD, REVERSE, EXIT, EXIT_POOL, RESIZE, HOLD, STAY, KEPT, STOP, STALE = (
    "open", "add", "reverse", "exit", "exit_pool", "resize", "hold", "stay", "kept", "stop", "stale_close",
)
MAKER = "maker"
FILL_KINDS: tuple[str, ...] = (OPEN, ADD, REVERSE, EXIT, EXIT_POOL, RESIZE, STOP, STALE)
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_entries", "n_adds", "n_stop_exits", "n_deferred", "n_stale_closes", "n_exit_pool", "n_skipped",
)
VOL_FLOOR = 1e-8


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TargetRules:
    """目标状态机族（SMART_LS / RESID_MOM）的事前锁定常数。"""

    entry_z: float = 1.5
    exit_z: float = 0.5
    target_vol_ann: float = 0.15
    n_eff: float = 6.0
    sigma_min: float = 0.01
    sigma_max: float = 0.30
    max_single_weight: float = 0.15
    net_exposure_cap: float = 0.20
    max_gross_leverage: float = 1.00
    rebalance_deadband: float = 0.03

    def __post_init__(self) -> None:
        if min(self.entry_z, self.exit_z, self.rebalance_deadband, self.target_vol_ann, self.n_eff) <= 0:
            raise ValueError("门槛、防抖死区、目标波动与 N_eff 必须 > 0")
        if not 0.0 < self.exit_z <= self.entry_z:
            raise ValueError("需要 0 < exit_z <= entry_z")
        if not 0.0 < self.sigma_min < self.sigma_max:
            raise ValueError("需要 0 < sigma_min < sigma_max")
        if min(self.max_single_weight, self.max_gross_leverage, self.net_exposure_cap) <= 0:
            raise ValueError("单币上限、杠杆上限与净敞口上限必须 > 0")
        if self.net_exposure_cap > self.max_gross_leverage:
            raise ValueError("net_exposure_cap 不能大于 max_gross_leverage")


@dataclass(frozen=True)
class SqueezeRules:
    """ATR 止损突破族的事前锁定常数；``pyramiding`` 为假时 ``add_steps`` / ``lock_atr`` 不参与。"""

    risk_per_trade: float = 0.01
    stop_atr: float = 2.0
    trail_atr: float = 2.5
    max_single_weight: float = 0.20
    max_gross_leverage: float = 1.50
    pyramiding: bool = False
    add_steps: tuple[tuple[float, float], ...] = ((2.0, 0.5), (4.0, 0.25))  # (浮盈门槛 × N, 加仓比例 × 底仓)
    lock_atr: float = 1.5

    def __post_init__(self) -> None:
        if min(self.risk_per_trade, self.stop_atr, self.trail_atr, self.max_single_weight, self.max_gross_leverage) <= 0:
            raise ValueError("单笔风险、ATR 倍数、单币上限与杠杆上限必须 > 0")
        if not self.add_steps or any(level <= 0 or fraction <= 0 for level, fraction in self.add_steps):
            raise ValueError("add_steps 必须是非空的 (浮盈门槛, 加仓比例) 列表且都 > 0")
        if [level for level, _ in self.add_steps] != sorted(level for level, _ in self.add_steps) or len({l for l, _ in self.add_steps}) != len(self.add_steps):
            raise ValueError("add_steps 的浮盈门槛必须严格递增")
        if self.lock_atr <= 0 or self.lock_atr >= self.add_steps[-1][0]:
            raise ValueError("需要 0 < lock_atr < 最后一级浮盈门槛")


@dataclass(frozen=True)
class LedgerRules:
    stale_hours: int = 24
    initial_equity: float = 1.0
    periods_per_year: int = 365

    def __post_init__(self) -> None:
        if self.stale_hours < 1 or self.initial_equity <= 0 or self.periods_per_year < 1:
            raise ValueError("stale_hours 必须 >= 1，initial_equity 与 periods_per_year 必须 > 0")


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
# 目标状态机族的交易映射（纯函数）
# --------------------------------------------------------------------------------------
def base_weight(sigma_day: np.ndarray | float, rules: TargetRules) -> np.ndarray | float:
    """单币波动率定仓的基础目标绝对权重 ``min(max_single, (target_vol / sqrt(365)) / (sigma_day × sqrt(N_eff)))``。"""
    sigma = np.clip(np.asarray(sigma_day, dtype=np.float64), rules.sigma_min, rules.sigma_max)
    with np.errstate(invalid="ignore"):
        return np.minimum(rules.max_single_weight, rules.target_vol_ann / math.sqrt(365.0) / (sigma * math.sqrt(rules.n_eff)))


def decide_target(
    w_cur: float, score: float, w_base: float, gate: bool, q_hi: float, q_lo: float, kind: str, rules: TargetRules,
) -> tuple[float, str]:
    """滞后死区状态转移：返回 ``(目标权重, 动作)``；动作为 ``hold`` / ``stay`` 时不发指令。

    * SMART_LS：``|div_z| >= entry_z`` 顺大户开仓（须 ``gate``：``oi_chg_24h > 0``，反手时闸门不过就只平旧仓），``|div_z| <= exit_z`` 平仓；
    * RESID_MOM：得分 ``>= q_hi`` 做多、``<= q_lo`` 做空（截面去均值后 0 即中位数），持仓方向与得分符号相反即过中位数平仓。
    """
    if kind == SMART_LS:
        if w_cur == 0.0:
            return (math.copysign(w_base, score), OPEN) if abs(score) >= rules.entry_z and gate else (0.0, STAY)
        if w_cur > 0.0:
            if score <= -rules.entry_z:
                return (-w_base, REVERSE) if gate else (0.0, EXIT)
            if abs(score) <= rules.exit_z:
                return 0.0, EXIT
        else:
            if score >= rules.entry_z:
                return (w_base, REVERSE) if gate else (0.0, EXIT)
            if abs(score) <= rules.exit_z:
                return 0.0, EXIT
    elif kind == RESID_MOM:
        if w_cur == 0.0:
            if score >= q_hi:
                return w_base, OPEN
            if score <= q_lo:
                return -w_base, OPEN
            return 0.0, STAY
        if w_cur > 0.0:
            if score <= q_lo:
                return -w_base, REVERSE
            if score < 0.0:
                return 0.0, EXIT
        else:
            if score >= q_hi:
                return w_base, REVERSE
            if score > 0.0:
                return 0.0, EXIT
    else:
        raise ValueError(f"目标状态机只配 SMART_LS / RESID_MOM，得到 {kind!r}")
    same = w_base if w_cur > 0.0 else -w_base
    return (same, RESIZE) if abs(w_base - abs(w_cur)) > rules.rebalance_deadband else (w_cur, HOLD)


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


def map_targets(initial: Mapping[int, float], rules: TargetRules) -> tuple[dict[int, float], dict[str, Any]]:
    """账户级流水线（固定顺序）：净敞口硬约束 → 总名义杠杆上限；返回最终目标权重与一行诊断。"""
    weights = dict(initial)
    info: dict[str, Any] = dict(zip(("gross_before", "net_before"), gross_and_net(weights), strict=True))
    weights = fit_gross(cap_net_exposure(weights, rules.net_exposure_cap), rules.max_gross_leverage)
    info.update(zip(("gross_after", "net_after"), gross_and_net(weights), strict=True))
    return weights, info


# --------------------------------------------------------------------------------------
# 逐小时账本的共用记账
# --------------------------------------------------------------------------------------
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "cash": pl.Float64, "unrealized": pl.Float64, "gross_notional": pl.Float64,
    "n_long": pl.UInt32, "n_short": pl.UInt32,
    "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "traded": pl.Float64,  # 该小时内的流量（不是累计值）
}
FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": pl.Datetime("ms", "UTC"), "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64,
    "notional": pl.Float64, "fee_rate": pl.Float64, "fee": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
}
EPISODE_SCHEMA: dict[str, pl.DataType] = {  # 一个持仓段 = 从空仓到下一次空仓（含期间的加仓与调仓）
    "symbol": pl.String, "side": pl.Int8, "open_time": pl.Datetime("ms", "UTC"), "exit_time": pl.Datetime("ms", "UTC"), "exit_kind": pl.String,
    "notional": pl.Float64, "price_pnl": pl.Float64, "funding": pl.Float64, "fees": pl.Float64, "net_pnl": pl.Float64, "n_fills": pl.UInt32,
    "n_adds": pl.UInt32, "hours": pl.Float64,
}
SYMBOL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64, "unrealized_end": pl.Float64, "net_pnl": pl.Float64,
}
TRACE_SCHEMA: dict[str, pl.DataType] = {  # 每个决策点一行
    "hour_idx": pl.Int64, "gross_before": pl.Float64, "net_before": pl.Float64, "gross_after": pl.Float64, "net_after": pl.Float64,
    "n_orders": pl.UInt32, "n_scores": pl.UInt32,
}


@dataclass
class _Pos:
    """一个合约的净持仓（数量带符号：多头为正）、逐币种损益归因与当前持仓段的统计。"""

    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0
    side: int = 0  # 当前持仓段的方向（+1 多 / −1 空 / 0 空仓）
    opened: datetime | None = None
    ep_notional: float = 0.0  # 段内建仓与加仓成交的名义合计
    ep_realized: float = 0.0
    ep_funding: float = 0.0
    ep_fees: float = 0.0
    ep_fills: int = 0
    adds_filled: int = 0
    # SQUEEZE 专用
    entry_price: float = float("nan")  # 底仓成交价
    unit: float = float("nan")  # 入场时的 ATR_20：浮盈门槛与锁定利润的固定单位 N
    base_qty: float = 0.0
    stop: float = float("nan")
    extreme: float = float("nan")  # 入场以来已闭合 4H 柱的最高价（多）/ 最低价（空）
    lock_level: int = 0  # 已触发的保本 / 锁利级别


@dataclass(frozen=True)
class _Order:
    notional: float  # 带符号名义：``delta`` 为假时成交后的目标数量 = notional / price；为真时数量变动 = notional / price；退池为 0
    decision_time: datetime
    kind: str
    weight: float  # |notional| / 决策时点权益（只作记录）
    delta: bool = False


@dataclass(frozen=True)
class BacktestResult:
    start: datetime
    end: datetime
    cost: CostSpec
    initial_equity: float
    ledger: pl.DataFrame
    fills: pl.DataFrame
    episodes: pl.DataFrame
    symbols: pl.DataFrame
    equity: np.ndarray
    timestamps: pl.Series
    counts: dict[str, int]
    pnl: dict[str, float]  # sum_price_pnl / sum_funding / sum_fees / unrealized_end / net
    identity_error: float
    max_mtm_leverage: float  # 盯市 Σ|qty × close| / 权益 的最大值
    traded_scaled: float  # 按成交前权益折算的单边成交名义合计
    trace: pl.DataFrame


def _sign(x: float) -> int:
    return 1 if x > 0.0 else (-1 if x < 0.0 else 0)


def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到成交后的目标数量 ``target``（= 目标名义 / 成交价）：更新数量与平均成本，返回这笔成交了结的已实现价格损益。
    数量直接赋成 ``target``：全平的目标名义为 0，数量精确归零，不留浮点残渣。"""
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


class _Ledger:
    """两个引擎共用的持仓字典、现金、成交 / 持仓段 / 逐币种记账。"""

    def __init__(self, dense: DensePanel, rules: LedgerRules, cost: CostSpec) -> None:
        self.dense, self.rules, self.cost = dense, rules, cost
        self.positions: dict[int, _Pos] = {}
        self.cash = rules.initial_equity
        self.counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
        self.by_symbol: dict[int, list[float]] = {}  # 合约 -> [价格损益, 资金费, 费用]
        self.fill_rows: list[tuple] = []
        self.episode_rows: list[tuple] = []
        self.traded_scaled = 0.0
        self.flows = [0.0, 0.0, 0.0]  # 本小时的流量：[已实现价格损益, 费用, 成交名义]
        self.funding_flow = 0.0

    def new_hour(self) -> None:
        self.flows, self.funding_flow = [0.0, 0.0, 0.0], 0.0

    def unrealized(self) -> float:
        return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in self.positions.values() if pos.qty != 0.0)

    def _close_episode(self, j: int, pos: _Pos, now: datetime, kind: str) -> None:
        net = pos.ep_realized + pos.ep_funding - pos.ep_fees
        hours = (now - pos.opened).total_seconds() / 3600.0 if pos.opened is not None else 0.0
        self.episode_rows.append(
            (self.dense.symbols[j], pos.side, pos.opened, now, kind, pos.ep_notional, pos.ep_realized, pos.ep_funding, pos.ep_fees, net,
             pos.ep_fills, pos.adds_filled, hours)
        )

    def _reset_episode(self, pos: _Pos) -> None:
        pos.side, pos.opened, pos.ep_notional, pos.ep_realized, pos.ep_funding, pos.ep_fees, pos.ep_fills, pos.adds_filled = 0, None, 0.0, 0.0, 0.0, 0.0, 0, 0
        pos.entry_price = pos.unit = pos.stop = pos.extreme = float("nan")
        pos.base_qty, pos.lock_level = 0.0, 0

    def book(self, now: datetime, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float) -> bool:
        """以 ``price`` 把合约 ``j`` 的净持仓调到 ``target_qty``；成交名义 = 数量变动 × ``price``（计费口径）。目标与现状无差时不产生成交。"""
        pos = self.positions.setdefault(j, _Pos())
        old_qty, qty_delta = pos.qty, target_qty - pos.qty
        notional = qty_delta * price
        if abs(notional) <= 1e-12:
            return False
        if pos.last_price != pos.last_price:
            pos.last_price = price  # 新建的持仓在盯市之前先按成交价计值
        equity_before = self.cash + self.unrealized()
        pnl, fee = _apply_fill(pos, price, target_qty), abs(notional) * rate
        old_side, new_side = _sign(old_qty), _sign(target_qty)
        flipped = old_side != 0 and new_side != 0 and old_side != new_side
        if old_side != 0:  # 旧持仓段先记这笔成交里属于它的部分（反手时费用按两腿名义比例拆分）
            pos.ep_fees += fee * abs(old_qty) / (abs(old_qty) + abs(target_qty)) if flipped else fee
            pos.ep_fills, pos.ep_realized = pos.ep_fills + 1, pos.ep_realized + pnl
            if not flipped and abs(target_qty) > abs(old_qty):
                pos.ep_notional += abs(qty_delta) * price
            if new_side == 0 or flipped:
                self._close_episode(j, pos, now, kind)
                self._reset_episode(pos)
        if new_side != 0 and (old_side == 0 or flipped):
            pos.side, pos.opened, pos.ep_notional = new_side, now, abs(target_qty) * price
            pos.ep_fees = fee * abs(target_qty) / (abs(old_qty) + abs(target_qty)) if flipped else fee
            pos.ep_fills, self.counts["n_entries"] = 1, self.counts["n_entries"] + 1
        elif kind == ADD:
            pos.adds_filled, self.counts["n_adds"] = pos.adds_filled + 1, self.counts["n_adds"] + 1
        totals = self.by_symbol.setdefault(j, [0.0, 0.0, 0.0])
        totals[0] += pnl
        totals[2] += fee
        self.cash += pnl - fee  # 现金收支：已实现价格损益 − 费用
        self.flows[0] += pnl
        self.flows[1] += fee
        self.flows[2] += abs(notional)
        self.traded_scaled += abs(notional) / equity_before if equity_before > 0.0 else 0.0
        self.fill_rows.append((now, self.dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))
        self.counts["n_fills"] += 1
        return True

    def settle_funding(self, i: int) -> None:
        """资金费结算：结算小时结束时仍持仓的合约（结算小时 K 线无效则没有结算）。"""
        for j, pos in self.positions.items():
            rate = self.dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(self.dense.close[j, i]) * float(rate)
                pos.ep_funding += pnl
                self.by_symbol.setdefault(j, [0.0, 0.0, 0.0])[1] += pnl
                self.cash += pnl
                self.funding_flow += pnl

    def mark(self, i: int, now: datetime, pending: dict[int, _Order]) -> None:
        """盯市与缺线保护：连续缺线 ``stale_hours`` 按最后有效 close 强平（Taker 费）并作废未成交指令；空仓且无指令的合约移出持仓字典。"""
        for j, pos in list(self.positions.items()):
            if pos.qty == 0.0 and j not in pending:
                del self.positions[j]
                continue
            if self.dense.valid[j, i]:
                pos.last_price, pos.stale = float(self.dense.close[j, i]), 0
            else:
                pos.stale += 1
            if pos.stale >= self.rules.stale_hours and (pos.qty != 0.0 or j in pending):
                if pos.qty != 0.0:
                    self.book(now, j, STALE, pos.last_price, 0.0, self.cost.taker_one_way, "last_close", 0.0)
                    self.counts["n_stale_closes"] += 1
                pending.pop(j, None)
                self.positions.pop(j, None)

    def row(self, now: datetime) -> tuple:
        unrealized = self.unrealized()
        held = [pos for pos in self.positions.values() if pos.qty != 0.0]
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in held)
        return (
            now, self.cash + unrealized, self.cash, unrealized, gross, sum(1 for pos in held if pos.qty > 0.0),
            sum(1 for pos in held if pos.qty < 0.0), self.flows[0], self.funding_flow, self.flows[1], self.flows[2],
        )

    def finish(
        self, start: datetime, end: datetime, rows: list[tuple], trace_rows: list[tuple], max_mtm: float,
    ) -> BacktestResult:
        """收尾：期末仍持仓的持仓段按 ``open_end`` 记入（价格损益 = 期末浮动），核对账本恒等式。"""
        for j, pos in sorted(self.positions.items()):
            if pos.qty != 0.0:
                pos.ep_realized += pos.qty * (pos.last_price - pos.avg_cost)
                self._close_episode(j, pos, end, "open_end")
        ledger = pl.DataFrame(rows, schema=LEDGER_SCHEMA, orient="row")
        equity = ledger["equity"].to_numpy()
        pnl = {
            "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
            "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": self.unrealized(),
        }
        pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
        self.counts["n_open_end"] = sum(1 for pos in self.positions.values() if pos.qty != 0.0)
        symbol_rows = []
        for j, (realized, funding, fees) in sorted(self.by_symbol.items()):
            pos = self.positions.get(j)
            floating = pos.qty * (pos.last_price - pos.avg_cost) if pos is not None and pos.qty != 0.0 else 0.0
            symbol_rows.append((self.dense.symbols[j], realized, funding, fees, floating, realized + funding - fees + floating))
        return BacktestResult(
            start=start, end=end, cost=self.cost, initial_equity=self.rules.initial_equity, ledger=ledger, fills=pl.DataFrame(
                self.fill_rows, schema=FILL_SCHEMA, orient="row"
            ),
            episodes=pl.DataFrame(self.episode_rows, schema=EPISODE_SCHEMA, orient="row"),
            symbols=pl.DataFrame(symbol_rows, schema=SYMBOL_SCHEMA, orient="row"), equity=equity, timestamps=ledger["timestamp"],
            counts=dict(self.counts), pnl=pnl, identity_error=abs(float(equity[-1]) - self.rules.initial_equity - pnl["net"]),
            max_mtm_leverage=max_mtm, traded_scaled=self.traded_scaled, trace=pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, orient="row"),
        )


# --------------------------------------------------------------------------------------
# 引擎一：目标状态机族（SMART_LS / RESID_MOM，每日 UTC 00 决策）
# --------------------------------------------------------------------------------------
def _lookup(table: SignalTable) -> dict[tuple[int, int], int]:
    return {(int(h), int(j)): r for r, (h, j) in enumerate(zip(table.hour_idx, table.symbol_idx, strict=True))}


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


def _refresh(
    dense: DensePanel, pools: dict[datetime, list[str]], stamps: list[datetime], index_of: dict[str, int], now: datetime,
    current: list[int], pointer: int,
) -> tuple[list[int], set[int], int]:
    """月初刷新当月币池：返回 ``(当月成员下标, 成员集合, 新的指针)``；不到月初时沿用上一个月的成员。"""
    while pointer < len(stamps) and stamps[pointer] <= now:
        current = [index_of[s] for s in pools[stamps[pointer]] if s in index_of]
        pointer += 1
    return current, set(current), pointer


def run_target(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: TargetRules, cost: CostSpec, ledger: LedgerRules, *,
    start: datetime, end: datetime,
) -> BacktestResult:
    """目标状态机族的逐小时回放（事件顺序见模块文档）。只有得分与已实现波动都有限的 ``(决策时点, 合约)`` 才会进入状态机。"""
    if table.kind not in (SMART_LS, RESID_MOM):
        raise ValueError(f"run_target 只配 SMART_LS / RESID_MOM 的信号表，得到 {table.kind!r}")
    lookup, index_of = _lookup(table), {symbol: j for j, symbol in enumerate(dense.symbols)}
    w_all = np.atleast_1d(base_weight(table.sigma_day, rules)).astype(np.float64)
    score, q_hi, q_lo, gate = table.score, table.q_hi, table.q_lo, table.gate
    stamps = sorted(pools)
    book = _Ledger(dense, ledger, cost)
    positions, pending, counts = book.positions, {}, book.counts
    rows: list[tuple] = []
    trace_rows: list[tuple] = []
    current, current_set, pointer, max_mtm = [], set(), 0, 0.0
    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        current, current_set, pointer = _refresh(dense, pools, stamps, index_of, now, current, pointer)
        book.new_hour()
        if (dense.start.hour + i) % HOURS_PER_DAY == 0:  # 1) 决策点：状态机 → 账户级流水线 → 发指令
            targets: dict[int, str] = {}
            for j, pos in positions.items():  # 退池：持仓合约不在当月币池 → 目标 0
                if (pos.qty != 0.0 or j in pending) and j not in current_set:
                    targets[j] = EXIT_POOL
            equity_dec = book.cash + book.unrealized()
            book_w, state = _book_weights(positions, pending, equity_dec)
            initial: dict[int, float] = dict.fromkeys(targets, 0.0)
            n_scores = 0
            if equity_dec > 0.0:
                for j in current:  # 币池内有有效得分的合约才进入状态机
                    r = lookup.get((i, j))
                    if r is not None and score[r] == score[r] and table.sigma_day[r] == table.sigma_day[r]:
                        initial[j], targets[j] = decide_target(
                            state.get(j, 0.0), float(score[r]), float(w_all[r]), bool(gate[r]), float(q_hi[r]), float(q_lo[r]), table.kind, rules,
                        )
                        n_scores += 1
            for j, weight in book_w.items():  # 本期没有有效得分也没有退池的持仓：权重照账面值进入流水线
                if j not in initial:
                    initial[j], targets[j] = weight, KEPT
            final, info = map_targets(initial, rules)
            n_orders = 0
            for j in sorted(final):
                weight, action = final[j], targets[j]
                positions.setdefault(j, _Pos())
                resize = action in (HOLD, KEPT) and j in book_w and abs(weight - book_w[j]) > rules.rebalance_deadband
                if action == STAY and j in pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
                    pending.pop(j, None)
                if action not in (HOLD, STAY, KEPT) or resize:
                    label = RESIZE if resize and action != RESIZE else action
                    pending[j] = _Order(weight * equity_dec, now, label, weight)  # 同一合约的新指令取代旧指令
                    n_orders += 1
                    if label == EXIT_POOL:
                        counts["n_exit_pool"] += 1
            counts["n_decisions"] += 1
            counts["n_orders"] += n_orders
            counts["n_skipped"] += int(n_scores == 0)
            trace_rows.append((i, info["gross_before"], info["net_before"], info["gross_after"], info["net_after"], n_orders, n_scores))
        for j in sorted(pending):  # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            price = float(dense.open[j, i])
            book.book(now, j, order.kind, price, order.notional / price, cost.fee_one_way, "open", order.weight)
        book.settle_funding(i)  # 4) 资金费结算
        book.mark(i, now, pending)  # 5) 盯市与缺线保护
        row = book.row(now)  # 6) 记一行账本
        rows.append(row)
        if row[1] > 0.0:
            max_mtm = max(max_mtm, row[4] / row[1])
    return book.finish(start, end, rows, trace_rows, max_mtm)


# --------------------------------------------------------------------------------------
# 引擎二：ATR 止损突破族（SQUEEZE，每 4H 决策；可另加保本倒金字塔滚仓）
# --------------------------------------------------------------------------------------
def run_squeeze(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: SqueezeRules, cost: CostSpec, ledger: LedgerRules, *,
    start: datetime, end: datetime,
) -> BacktestResult:
    """ATR 止损突破族的逐小时回放（事件顺序见模块文档）。

    每个决策时点（一根 4H 柱刚闭合）依次：作废上一时点留下的未成交指令 → 退池平仓指令 → 已持仓的移动止损 / 保本锁利 / 加仓 →
    触发的新开仓 → 总杠杆上限只等比压缩当次新开与加仓。止损在每小时用该小时 high / low 触碰检查，整笔持仓一次离场。
    """
    if table.kind != SQUEEZE:
        raise ValueError(f"run_squeeze 只配 SQUEEZE 的信号表，得到 {table.kind!r}")
    lookup = _lookup(table)
    local = {int(j): int(m) for j, m in zip(table.symbol_idx, table.member_idx, strict=True)}
    grid = table.grid
    high, low, close4, atr, held = (grid[name] for name in ("high", "low", "close", "atr", "valid"))
    breakout, compressed, gate = table.breakout, table.compressed, table.gate
    bar_valid, atr_row, ref_close = table.bar_valid, table.atr, table.ref_close
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    book = _Ledger(dense, ledger, cost)
    positions, pending, counts = book.positions, {}, book.counts
    units: dict[int, float] = {}  # 尚未成交的开仓指令的入场 ATR（成交后成为持仓段的固定单位 N）
    rows: list[tuple] = []
    trace_rows: list[tuple] = []
    current, current_set, pointer, max_mtm = [], set(), 0, 0.0
    steps = rules.add_steps
    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        current, current_set, pointer = _refresh(dense, pools, stamps, index_of, now, current, pointer)
        book.new_hour()
        if i >= BAR_HOURS and (dense.start.hour + i) % BAR_HOURS == 0:  # 1) 决策点
            bar = i // BAR_HOURS - 1
            pending.clear()  # 上一个决策时点留下的未成交指令作废（按当前数据重新判断）
            counts["n_decisions"] += 1
            equity_dec = book.cash + book.unrealized()
            gross_now, wanted, n_scores = 0.0, [], 0
            for j, pos in positions.items():
                if pos.qty == 0.0:
                    continue
                if j not in current_set:  # 退池：持仓合约不在当月币池 → 平仓
                    pending[j] = _Order(0.0, now, EXIT_POOL, 0.0)
                    counts["n_exit_pool"] += 1
                    continue
                gross_now += abs(pos.qty) * pos.last_price
                m, side = local[j], pos.side
                if not held[m, bar]:
                    continue
                pos.extreme = max(pos.extreme, float(high[m, bar])) if side > 0 else min(pos.extreme, float(low[m, bar]))
                atr_now = atr[m, bar]
                if atr_now == atr_now:  # 移动止损：极值 − trail_atr × 当前 ATR_20，只朝有利方向移动
                    trail = pos.extreme - side * rules.trail_atr * float(atr_now)
                    pos.stop = max(pos.stop, trail) if side > 0 else min(pos.stop, trail)
                price = close4[m, bar]
                if rules.pyramiding and price == price:
                    gain = side * (float(price) - pos.entry_price) / pos.unit  # 浮盈（4H 收盘对成交价，以入场 ATR 计）
                    step = None
                    if pos.lock_level == 0 and gain >= steps[0][0]:
                        pos.lock_level, step = 1, steps[0]
                        locked = pos.entry_price  # ① 先把止损上移至开仓成本价（保本）
                    elif pos.lock_level == 1 and len(steps) > 1 and gain >= steps[1][0]:
                        pos.lock_level, step = 2, steps[1]
                        locked = pos.entry_price + side * rules.lock_atr * pos.unit  # ② 先锁定 lock_atr × N 的利润
                    else:
                        locked = None
                    if locked is not None:
                        pos.stop = max(pos.stop, locked) if side > 0 else min(pos.stop, locked)
                    if step is not None:  # 再加仓 step 比例 × 底仓，受单币总上限约束
                        room = max(0.0, rules.max_single_weight * equity_dec - abs(pos.qty) * pos.last_price)
                        qty = min(step[1] * pos.base_qty, room / pos.last_price)
                        if qty * pos.last_price > 1e-12:
                            wanted.append((j, side, qty * pos.last_price, ADD))
            for j in current:  # 新开仓：低波压缩 + 唐奇安突破 + OI 主动建仓
                pos = positions.get(j)
                if pos is not None and (pos.qty != 0.0 or j in pending):
                    continue
                r = lookup.get((i, j))
                if r is None or not bar_valid[r]:
                    continue
                n_scores += 1
                if not (compressed[r] and breakout[r] != 0 and gate[r] and atr_row[r] > 0.0 and ref_close[r] > 0.0):
                    continue
                side, unit = int(breakout[r]), float(atr_row[r])
                weight = min(rules.max_single_weight, rules.risk_per_trade / (rules.stop_atr * unit / float(ref_close[r])))
                units[j] = unit
                wanted.append((j, side, weight * equity_dec, OPEN))
            total = math.fsum(item[2] for item in wanted)
            scale = min(1.0, max(0.0, rules.max_gross_leverage * equity_dec - gross_now) / total) if total > 0.0 else 0.0
            for j, side, notional, action in wanted:  # 总杠杆上限：只等比压缩当次新开与加仓
                notional *= scale
                if notional > 1e-12:
                    pending[j] = _Order(side * notional, now, action, notional / equity_dec if equity_dec > 0.0 else 0.0, delta=True)
                    counts["n_orders"] += 1
            net_now = math.fsum(pos.qty * pos.last_price for pos in positions.values() if pos.qty != 0.0 and pos.side > 0) - math.fsum(
                pos.qty * pos.last_price for pos in positions.values() if pos.qty != 0.0 and pos.side < 0
            )
            trace_rows.append((i, gross_now, net_now, gross_now + total * scale, net_now, sum(1 for _ in wanted), n_scores))
        for j in sorted(pending):  # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open（到下一个决策时点仍缺线则作废）
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            price = float(dense.open[j, i])
            pos = positions.setdefault(j, _Pos())
            target_qty = pos.qty + order.notional / price if order.delta else order.notional / price
            if book.book(now, j, order.kind, price, target_qty, cost.fee_one_way, "open", order.weight) and order.kind == OPEN:
                pos.entry_price, pos.base_qty, pos.unit = price, abs(pos.qty), units.pop(j, float("nan"))
                pos.stop, pos.extreme, pos.lock_level = price - pos.side * rules.stop_atr * pos.unit, price, 0
        for j, pos in sorted(positions.items()):  # 3) 止损触发：本小时 low / high 触碰即成交，跳空穿越按开盘价（Taker 费）
            if pos.qty == 0.0 or not dense.valid[j, i] or pos.stop != pos.stop:
                continue
            opening, touched = float(dense.open[j, i]), None
            if pos.side > 0 and dense.low[j, i] <= pos.stop:
                touched = min(opening, pos.stop)
            elif pos.side < 0 and dense.high[j, i] >= pos.stop:
                touched = max(opening, pos.stop)
            if touched is not None and book.book(now, j, STOP, touched, 0.0, cost.taker_one_way, "stop", 0.0):
                counts["n_stop_exits"] += 1
                pending.pop(j, None)
        book.settle_funding(i)  # 4) 资金费结算
        book.mark(i, now, pending)  # 5) 盯市与缺线保护
        row = book.row(now)  # 6) 记一行账本
        rows.append(row)
        if row[1] > 0.0:
            max_mtm = max(max_mtm, row[4] / row[1])
    return book.finish(start, end, rows, trace_rows, max_mtm)


# --------------------------------------------------------------------------------------
# 绩效、持仓段统计与一次重放的完整评价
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
    """日简单收益 ``r_d = E_d / E_{d-1} − 1``（首日的前值取初始权益）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.concatenate(([initial_equity], values[:-1])) - 1.0 if values.size else values


def sharpe_of(returns: np.ndarray) -> float:
    """净夏普（日线 365 天年化，锁定裁判层 :func:`src.judge.metrics.performance_metrics`）。"""
    return float(mt.performance_metrics(np.asarray(returns, dtype=float), 365.0)["sharpe"])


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
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None, "n_btc_days": int(x.size),
    }


def performance(
    dates: list[date], daily: np.ndarray, *, hourly_equity: np.ndarray, btc_ret: dict[date, float], initial_equity: float,
) -> dict[str, Any]:
    """日权益序列上的绩效指标（年化 / 夏普 / 回撤走锁定裁判层；小时级最大回撤另按逐小时权益、含初始权益点）。"""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(PERFORMANCE_KEYS)
    returns = daily_returns(values, initial_equity=initial_equity)
    base = mt.performance_metrics(returns, 365.0)
    month: dict[tuple[int, int], float] = {}  # 自然月内的复利净值：按日期顺序逐日累乘（不依赖分组聚合的线程调度）
    quarter: dict[tuple[int, int], float] = {}
    for day, value in zip(dates, returns.tolist(), strict=True):
        month[(day.year, day.month)] = month.get((day.year, day.month), 1.0) * (1.0 + value)
        quarter[(day.year, (day.month - 1) // 3 + 1)] = quarter.get((day.year, (day.month - 1) // 3 + 1), 1.0) * (1.0 + value)
    exposure = _btc_exposure(returns, np.array([btc_ret.get(day, np.nan) for day in dates], dtype=float))
    return {
        "n_days": int(values.size), "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([initial_equity], np.asarray(hourly_equity, dtype=float)))),
        "worst_month": float(min(month.values()) - 1.0), "worst_quarter": float(min(quarter.values()) - 1.0), **exposure,
    }


def yearly_multiples(dates: list[date], daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    out: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for year in sorted({day.year for day in dates}):
        picked = [k for k, day in enumerate(dates) if day.year == year]
        end_equity = float(daily[picked[-1]])
        first, last = dates[picked[0]], dates[picked[-1]]
        period = str(year) if (first == date(first.year, 1, 1) and last == date(first.year, 12, 31)) else (
            f"{first.year}-{first.month:02d}" if first.month == last.month else f"{first.year}-{first.month:02d}~{last.month:02d}"
        )
        out.append({"year": year, "period": period, "n_days": len(picked), "nav": end_equity / start_equity,
                    "start_date": first.isoformat(), "end_date": last.isoformat()})
        start_equity = end_equity
    return out


def activity(result: BacktestResult, *, n_days: int) -> dict[str, Any]:
    """防空仓清单与成交结构：持仓小时占比、平均总敞口、最长连续空仓、开仓笔数、每 1× 成交净收益、胜率与盈亏比、按腿的费用。"""
    ledger, counts = result.ledger, result.counts
    gross, equity = ledger["gross_notional"].to_numpy(), ledger["equity"].to_numpy()
    flat = gross <= 0.0
    longest = int(max((len(list(group)) for held, group in itertools.groupby(flat) if held), default=0))
    episodes = result.episodes.filter(pl.col("exit_kind") != "open_end") if result.episodes.height else result.episodes
    closed = episodes["net_pnl"].to_numpy() if episodes.height else np.array([])
    wins, losses = closed[closed > 0.0], closed[closed < 0.0]
    traded = math.fsum(ledger["traded"])
    seen: dict[str, dict[str, Any]] = {}  # 按腿累计：逐笔按时间顺序累加、fsum 求和（不依赖分组聚合的输出顺序）
    if result.fills.height:
        for kind, notional, fee in zip(result.fills["kind"].to_list(), result.fills["notional"].to_list(), result.fills["fee"].to_list(), strict=True):
            block = seen.setdefault(kind, {"n": 0, "notional": [], "fees": []})
            block["n"] += 1
            block["notional"].append(abs(float(notional)))
            block["fees"].append(float(fee))
    by_kind = {
        kind: {"n": seen[kind]["n"], "notional": math.fsum(seen[kind]["notional"]), "fees": math.fsum(seen[kind]["fees"])} for kind in FILL_KINDS if kind in seen
    }
    first = result.fills.filter(pl.col("kind").is_in([OPEN, REVERSE]))["time"].min() if result.fills.height else None
    return {
        "n_hours": int(gross.size), "hours_with_position": int((~flat).sum()),
        "share_hours_with_position": float((~flat).mean()) if gross.size else None,
        "mean_gross_exposure": float(np.mean(gross[~flat] / equity[~flat])) if (~flat).any() else None,
        "median_gross_exposure": float(np.median(gross[~flat] / equity[~flat])) if (~flat).any() else None,
        "longest_flat_streak_hours": longest, "longest_flat_streak_days": longest / float(HOURS_PER_DAY),
        "first_entry": first.isoformat() if first is not None else None,
        "n_entries": int(counts["n_entries"]), "n_episodes_closed": int(closed.size), "n_episodes_open_end": int(counts["n_open_end"]),
        "net_per_traded_multiple": result.pnl["net"] / traded if traded > 0.0 else None,
        "win_rate": float((closed > 0.0).mean()) if closed.size else None,
        "payoff_ratio": float(wins.mean() / -losses.mean()) if wins.size and losses.size and losses.mean() < 0.0 else None,
        "avg_win": float(wins.mean()) if wins.size else None, "avg_loss": float(losses.mean()) if losses.size else None,
        "mean_episode_hours": float(episodes["hours"].mean()) if episodes.height else None,
        "n_adds": int(counts["n_adds"]), "n_stop_exits": int(counts["n_stop_exits"]),
        "max_mtm_leverage": float(result.max_mtm_leverage), "fills_by_kind": by_kind,
    }


def evaluate(result: BacktestResult, *, btc_ret: dict[date, float]) -> dict[str, Any]:
    """一条账本的绩效、分年度净值倍数、两种口径的换手、损益拆解、持仓段统计与日收益序列。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    initial, n_days = result.initial_equity, len(dates)
    returns = daily_returns(daily, initial_equity=initial)
    traded = math.fsum(result.ledger["traded"])
    years = n_days / 30.4375 / 12.0
    return {
        "metrics": performance(dates, daily, hourly_equity=result.equity, btc_ret=btc_ret, initial_equity=initial),
        "pnl": dict(result.pnl),
        "yearly": yearly_multiples(dates, daily, initial_equity=initial),
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": traded / (n_days / 30.4375) if n_days else None,
            "annual_one_way_turnover": 12.0 * traded / (n_days / 30.4375) if n_days else None,
            "equity_scaled_one_way_multiple": result.traded_scaled,
            "annual_one_way_turnover_equity_scaled": result.traded_scaled / years if n_days else None,
        },
        "activity": activity(result, n_days=n_days),
        "counts": dict(result.counts), "identity_error": result.identity_error,
        "max_target_leverage": float(max((row[3] for row in result.trace.iter_rows()), default=0.0)),
        "max_mtm_leverage": result.max_mtm_leverage,
        "daily_dates": [day.isoformat() for day in dates], "daily_returns": returns.tolist(),
    }


def run_backtest(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: TargetRules | SqueezeRules, cost: CostSpec,
    ledger_rules: LedgerRules, *, start: datetime, end: datetime,
) -> BacktestResult:
    """按规则对象的类型分派到对应的引擎（目标状态机族 / ATR 止损突破族）。"""
    if isinstance(rules, TargetRules):
        return run_target(dense, pools, table, rules, cost, ledger_rules, start=start, end=end)
    if isinstance(rules, SqueezeRules):
        return run_squeeze(dense, pools, table, rules, cost, ledger_rules, start=start, end=end)
    raise TypeError(f"rules 只能是 TargetRules 或 SqueezeRules，得到 {type(rules).__name__}")


def replay(
    dense: DensePanel, pools: dict[datetime, list[str]], table: SignalTable, rules: TargetRules | SqueezeRules, ledger_rules: LedgerRules,
    levels: dict[str, CostSpec], *, base_tag: str, start: datetime, end: datetime, btc_ret: dict[date, float],
) -> dict[str, Any]:
    """5 档成本各做一次完整独立重放（信号不变，账本各自从初始权益出发）；基准档的完整结果对象另存 ``result``。"""
    out: dict[str, Any] = {"levels": {}}
    for tag, cost in levels.items():
        result = run_backtest(dense, pools, table, rules, cost, ledger_rules, start=start, end=end)
        out["levels"][tag] = evaluate(result, btc_ret=btc_ret)
        if tag == base_tag:
            out["result"] = result
    return out


__all__ = [
    "ADD", "COUNT_KEYS", "CostSpec", "EPISODE_SCHEMA", "EXIT", "EXIT_POOL", "FILL_KINDS", "FILL_SCHEMA", "HOLD", "KEPT", "LEDGER_SCHEMA", "MAKER",
    "OPEN", "PERFORMANCE_KEYS", "REVERSE", "RESIZE", "STALE", "STAY", "STOP", "SYMBOL_SCHEMA", "SqueezeRules", "BacktestResult", "LedgerRules",
    "TargetRules", "TRACE_SCHEMA", "activity", "base_weight", "btc_daily_returns", "cap_net_exposure", "cost_levels", "daily_equity",
    "daily_returns", "decide_target", "evaluate", "fit_gross", "gross_and_net", "map_targets", "performance", "replay", "run_backtest",
    "run_squeeze", "run_target", "sharpe_of", "yearly_multiples",
]
