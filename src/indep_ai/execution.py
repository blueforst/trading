"""【独立 AI 线 · 阶段二十二 P0-B】千 U 账户的离散数量成交引擎（docs/PHASE22_REGISTER.md 第 3 节；默认关闭）。

正式账本一直是连续数量：指令 = 目标权重 × 决策权益，开盘按 ``目标名义 ÷ 开盘价`` 一步到位。真实合约上这笔订单要过交易所过滤器，千 U 账户
上一笔目标差额可能只有几 U。本模块只在 ``trading.min_notional`` / ``trading.qty_step`` / ``trading.margin_rate`` 任一给出时接管回测器的
「开盘成交」这一步（:meth:`DiscreteExecution.fill_hour`），其余（决策、资金费、盯市、缺线强平）逐位不变：

1. **拆腿**：用实际持仓算净订单差额 ``d = 目标数量 − 当前数量``——空仓或与持仓同向加大是**新增风险**；与持仓反向且 ``|d| < |持仓|`` 是
   **只减仓**；反向且 ``|d| ≥ |持仓|`` 是**反手**，拆成「平旧」（只减仓）与「开新」（新增风险），先减风险再开新仓；
2. **步长**（``qty_step``）：新增风险部分向零取整（不为凑最小额放大订单），只减仓部分离零取整但不超过持仓（只会多减不会少减）；
3. **最小名义**（``min_notional``）：名义校验价 = 撮合小时之前最后一根有效 K 线的收盘价（决策时点已知）；新增风险部分低于门槛即
   拒单；只减仓部分在 ``reduce_exempt`` 下不受约束，``min_notional_strict`` 时同样受约束（残仓持续盯市）；
4. **保证金**（``margin_rate``）：可用 = 权益 ÷ ``margin_rate`` − 现有总名义，超出的新增风险拒单；
5. **成交之后复核**：以成交后实际持仓在开盘价、同一决策权益上重算净敞口与总名义；超限时对本小时新增风险的成交做必要减仓
   （``risk_reduce``，原因 ``post_fill``），减不动（缺线冻结、残仓低于门槛）时阻止新增风险并记录原因，禁止静默清零。

全部是人为压力假设（最小开仓名义 5 U / 10 U、全市场统一），不是真实成交验收：数量步长 / 最小数量 / 最大数量 / 价格步长 / 保证金档位
本阶段都没有历史参数。逐笔事件与计数随回测结果的 ``execution`` 块返回；被拒的新增风险指令作废（下一决策点重新判断），缺线的指令
照旧顺延。没有任何约束时每一笔指令恰好入账一次、与连续数量账本逐字节相同（反手仍记一笔 ``reverse``）。本模块只有纯函数与一个小
状态类，不导入回测器（回测器在成交这一步调用它）。

阶段二十二 P0-C 的 **B 路径（六时点组合账户）** 也住在本模块（:func:`run_budget`，``trading.phase_budget`` 打开时由回测器分发过来；
默认关闭）：一个账户、六个等权风险预算的子策略各在自己的 UTC 相位决策，限仓与订单复核在合并的有效账本上做，同一合约上各子策略的
指令先在内部净额再成交，成交数量回分给各子策略。它只在函数内惰性导入回测器（回测器模块级导入了本模块），只依赖
:mod:`src.indep_ai.order_review` 的纯函数。
"""
from __future__ import annotations

import math
import sys
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from . import order_review as orv

EXIT, OPEN, RESIZE, RISK_REDUCE = "exit", "open", "resize", "risk_reduce"  # 成交动作（与回测器同名常量一致；本模块不导入回测器）
EXIT_POOL, EXIT_FLIP = "exit_pool", "exit_flip"  # exit_flip：反手的新腿下不了单、只成交平旧部分（与阶段十六不反手对照同一标签）
EXIT_KINDS = (EXIT, EXIT_FLIP, EXIT_POOL)  # 平仓类指令：目标名义为 0
STALE_CLOSE_LABEL = "stale_close"  # 缺线强平（与回测器的 STALE_CLOSE 同名常量一致）
REVERSE_LABEL = "reverse"  # 反手（与回测器的 REVERSE 同名常量一致）
LEG_NEW, LEG_REDUCE, LEG_ACCOUNT = "new", "reduce", "account"  # 新增风险 / 只减仓 / 成交之后复核的账户级事件
ACTION_REJECTED, ACTION_ROUNDED, ACTION_PARTIAL, ACTION_POST_FILL, ACTION_BLOCKED, ACTION_STUCK = (
    "rejected", "rounded", "partial", "post_fill_reduce", "post_fill_blocked", "post_fill_stuck",
)
REASON_MIN_NOTIONAL, REASON_MIN_NOTIONAL_REDUCE, REASON_MARGIN, REASON_QTY_STEP, REASON_POST_FILL, REASON_PARTIAL = (
    "min_notional", "min_notional_reduce", "margin", "qty_step", "post_fill", "partial",
)
EXECUTION_EVENT_SCHEMA: dict[str, pl.DataType] = {
    "hour_idx": pl.Int64,  # 撮合小时下标
    "timestamp": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,  # 账户级事件没有合约时为空串
    "order_kind": pl.String,  # 指令自己的动作 open / reverse / exit / exit_pool / resize / risk_reduce …
    "leg": pl.String,  # new（新增风险）/ reduce（只减仓）/ account（成交之后复核的账户级事件）
    "action": pl.String,  # rejected / rounded / partial / post_fill_reduce / post_fill_blocked / post_fill_stuck
    "reason": pl.String,  # min_notional / min_notional_reduce / margin / qty_step / post_fill / partial
    "req_qty": pl.Float64,  # 请求的数量变动（带符号；这一腿）；账户级的减不动事件 = 仍超出的敞口（权重）
    "fill_qty": pl.Float64,  # 实际成交的数量变动（带符号；被拒为 0；减仓事件为减掉的数量）
    "price": pl.Float64,  # 撮合价（开盘价）
    "validation_price": pl.Float64,  # 名义校验价（撮合小时之前最后一根有效 K 线的收盘价）
    "req_notional": pl.Float64,  # 请求名义 = |req_qty| × 撮合价
    "fill_notional": pl.Float64,  # 成交名义 = |fill_qty| × 撮合价
    "drift_differs": pl.Boolean,  # 按开盘价校验时最小名义的结论是否不同（跨线漂移）
}
EXECUTION_COUNT_KEYS: tuple[str, ...] = (
    "n_exec_orders", "n_exec_legs", "n_rejected_min_notional", "n_rejected_min_notional_reduce", "n_rejected_margin", "n_rounded_to_zero",
    "n_partial", "n_post_fill_reduce", "n_post_fill_blocked", "n_post_fill_stuck", "n_post_fill_infeasible", "n_drift_differs",
    "rejected_notional", "rounded_notional_lost", "post_fill_cut_notional",
    # 阶段二十二-FIX P1-1：全账户事后敞口观测（每个撮合小时结算之后；只记账）
    "n_exposure_watch", "n_exposure_watch_net", "n_exposure_watch_gross", "longest_exposure_watch_hours", "exposure_watch_max_excess",
)
EXECUTION_WATCH_SCHEMA: dict[str, pl.DataType] = {  # 事后敞口观测的逐小时明细（只在超限的小时有行）
    "i": pl.Int64, "timestamp": pl.Datetime("ms", "UTC"), "net": pl.Float64, "gross": pl.Float64,  # 实际净 / 总敞口（同一决策权益，权重）
    "net_cap": pl.Float64, "gross_cap": pl.Float64, "over_net": pl.Boolean, "over_gross": pl.Boolean,
    "excess_net": pl.Float64, "excess_gross": pl.Float64,  # 越限幅度（账户计价单位；不超限的那一项为 0）
    "hours": pl.Int64,  # 连续超限的第几个小时（回到限内即重新计数）
    "reduce_rejected": pl.Int64, "frozen": pl.Int64, "opened": pl.Int64, "reasons": pl.String,
}
NOTIONAL_EPS = 1e-12  # 目标与现状无差的指令不产生成交（与连续路径同一阈值）
STEP_EPS = 1e-9  # 步长取整的浮点保护：恰好落在步长整数倍上的数量不被舍掉一步
CLOSE_SNAP_REL = 64 * sys.float_info.epsilon  # 只减仓腿的全平封顶：取整结果与持仓只差这个相对量级的浮点噪声时直接取持仓量（阶段二十二-FIX 返工 09）


def watch_frame(watch: list[dict[str, Any]]) -> pl.DataFrame:
    """:attr:`DiscreteExecution.watch` 的逐小时观测行 → 明细表：原因列表并成一个以分号分隔的字符串（另存 CSV 时一行一格）。"""
    return pl.DataFrame([{**row, "reasons": ";".join(row["reasons"])} for row in watch], schema=EXECUTION_WATCH_SCHEMA, orient="row")


@dataclass(frozen=True)
class ExecRules:
    """离散成交的参数（全部来自 ``TradingRules``；``partial`` 只给单测：新增风险部分只成交这个比例，余量撤销、不追单）。

    阶段三十三 Track 1B（口径 K33-3）：``symbol_filters`` 给出时按合约查逐币 ``(min_notional, qty_step)``（映射里的值只需有
    ``min_notional`` / ``qty_step`` 两个属性，联合层交换过滤器模块的 ``SymbolFilter`` 即满足；本模块不导入交换层）；映射里
    没有的合约取 ``filter_default``（再没有就退回全局 ``min_notional`` / ``qty_step``）。默认 ``None`` 时与阶段二十二逐字节相同。"""

    min_notional: float
    qty_step: float | None
    margin_rate: float | None
    reduce_exempt: bool
    min_notional_strict: bool
    net_cap: float | None
    gross_cap: float
    partial: float = 1.0
    tol: float = 1e-12
    symbol_filters: Mapping[str, Any] | None = None
    filter_default: tuple[float, float | None] | None = None

    def __post_init__(self) -> None:
        if self.min_notional < 0.0 or not 0.0 < self.partial <= 1.0:
            raise ValueError("min_notional 必须 >= 0，partial 必须落在 (0, 1]")
        if self.qty_step is not None and not (self.qty_step > 0.0 and math.isfinite(self.qty_step)):
            raise ValueError("qty_step 必须 > 0 且有限，或为 None")
        if self.margin_rate is not None and self.margin_rate <= 0.0:
            raise ValueError("margin_rate 必须 > 0 或为 None")
        if self.min_notional_strict and self.min_notional <= 0.0:
            raise ValueError("min_notional_strict 只在 min_notional > 0 时有意义")
        if self.filter_default is not None:
            if self.filter_default[0] < 0.0 or (self.filter_default[1] is not None and not (self.filter_default[1] > 0.0 and math.isfinite(self.filter_default[1]))):
                raise ValueError("filter_default 必须是 (min_notional >= 0, qty_step > 0 或 None)")


def split_order(current: float, target: float) -> tuple[float, float]:
    """把净订单差额拆成 ``(只减仓数量, 新增风险数量)``（都带符号；两者至少有一个为 0）。"""
    delta = target - current
    if current == 0.0 or delta * current > 0.0:
        return 0.0, delta
    if abs(delta) < abs(current):
        return delta, 0.0
    return -current, delta + current


def round_step(quantity: float, step: float | None, *, toward_zero: bool) -> float:
    """按步长取整：``toward_zero`` 为真向零取整（新增风险，不为凑最小额放大订单），否则离零取整（只减仓）；``step`` 为 None 原样返回。"""
    if step is None or quantity == 0.0:
        return quantity
    steps = abs(quantity) / step
    picked = math.floor(steps + STEP_EPS) if toward_zero else math.ceil(steps - STEP_EPS)
    return math.copysign(picked * step, quantity)


def notional_of(quantity: float, price: float) -> float:
    return abs(quantity) * price


def _priced_by(leg: Mapping[str, Any]) -> str:
    """一笔离散成交的计价口径标签：按 ``terms_of`` 的撮合结果——触价 Maker 成交记 ``open``，回退到收盘价记 ``close``（返工单 R4-2：
    之前四处入账硬编码 ``open``，成交明细里的 ``priced_by`` 与实际成交价对不上；只改标签，不改任何数量或金额）。"""
    return "open" if leg.get("at_open", True) else "close"


def _sign(value: float) -> int:
    value = float(value)  # numpy 标量：布尔相减在 numpy 2.x 下会报错，先转 Python float
    return (value > 0.0) - (value < 0.0)


class DiscreteExecution:
    """一次回放里的离散成交状态：逐腿裁决、事件表与计数。回测器每个撮合小时调用一次 :meth:`fill_hour`。"""

    def __init__(self, rules: ExecRules) -> None:
        self.rules = rules
        self.counts: dict[str, float] = dict.fromkeys(EXECUTION_COUNT_KEYS, 0.0)
        self.events: list[tuple] = []
        self.by_symbol: dict[str, dict[str, Any]] = {}
        self.watch: list[dict[str, Any]] = []  # 阶段二十二-FIX P1-1：结算之后仍超限的那些小时的观测行（全部成交与拒单之后）
        self._over_hours = 0  # 连续超限的小时数
        self.coverage = {"hours_total": 0, "hours_observed": 0, "hours_skipped": 0}  # 阶段二十二-FIX 返工 08：观测覆盖（窗口内的小时数 / 量过的 / 因权益不为正没量的）
        self._hour = {"reduce_rejected": 0, "frozen": 0, "infeasible": 0}  # 本小时的上下文：被拒的只减仓腿 / 缺线顺延的指令 / 复核压不回去
        self.notes: list[tuple[float, str | None]] = []  # 与成交明细逐行对齐：(请求的数量变动, 执行标记)；回测器直接入账的成交记 (NaN, None)

    def _filter(self, symbol: str) -> tuple[float, float | None]:
        """这个合约在这一档上的 ``(min_notional, qty_step)``：逐币映射命中取它，否则取档的默认值，再否则取全局参数。"""
        table = self.rules.symbol_filters
        if table is not None:
            hit = table.get(symbol)
            if hit is not None:
                step = getattr(hit, "qty_step", None)
                return float(hit.min_notional), None if step is None else float(step)
            if self.rules.filter_default is not None:
                return float(self.rules.filter_default[0]), self.rules.filter_default[1]
        return float(self.rules.min_notional), self.rules.qty_step

    def _sym(self, symbol: str) -> dict[str, Any]:
        if symbol not in self.by_symbol:
            self.by_symbol[symbol] = {
                "n_orders": 0, "n_filled": 0, "n_rejected_min_notional": 0, "n_rejected_min_notional_reduce": 0,
                "rejected_notional": 0.0, "rounded_notional_lost": 0.0, "step_dev_notional": [], "residual_hours": 0,
            }
        return self.by_symbol[symbol]

    def symbol_stats(self) -> dict[str, dict[str, Any]]:
        """逐合约的离散过滤统计：拒单笔数 / 被拒名义 / 步长量化偏差（名义绝对值，USDT）的中位 / P95 / 最大 / 残仓小时。"""
        import numpy as np

        out: dict[str, dict[str, Any]] = {}
        for symbol, item in sorted(self.by_symbol.items()):
            dev = np.asarray(item["step_dev_notional"], dtype=np.float64) if item["step_dev_notional"] else np.array([], dtype=np.float64)
            out[symbol] = {
                "n_orders": int(item["n_orders"]), "n_filled": int(item["n_filled"]),
                "n_rejected_min_notional": int(item["n_rejected_min_notional"]),
                "n_rejected_min_notional_reduce": int(item["n_rejected_min_notional_reduce"]),
                "rejected_notional": float(item["rejected_notional"]), "rounded_notional_lost": float(item["rounded_notional_lost"]),
                "n_step_rounded": int(dev.size),
                "step_dev_median": float(np.median(dev)) if dev.size else None,
                "step_dev_p95": float(np.percentile(dev, 95)) if dev.size else None,
                "step_dev_max": float(dev.max()) if dev.size else None,
                "residual_hours": int(item["residual_hours"]),
            }
        return out

    def over(self, net: float, gross: float) -> bool:
        return (self.rules.net_cap is not None and abs(net) > self.rules.net_cap + self.rules.tol) or gross > self.rules.gross_cap + self.rules.tol

    def exposure(self, positions: Mapping[int, Any], equity: float, price_of: Callable[[int], float]) -> tuple[float, float]:
        """实际持仓在 ``price_of`` 价格、``equity`` 权益上的净敞口与总名义（权重）。"""
        notionals = [positions[j].qty * price_of(j) for j in sorted(positions) if positions[j].qty != 0.0]
        return math.fsum(notionals) / equity, math.fsum(abs(value) for value in notionals) / equity

    def _event(
        self, i: int, now: Any, leg: Mapping[str, Any] | None, part: str, action: str, reason: str, req_qty: float, fill_qty: float, *, drift: bool = False,
    ) -> None:
        price = 0.0 if leg is None else leg["price"]
        self.events.append((
            i, now, "" if leg is None else leg["symbol"], "" if leg is None else leg["order"].kind, part, action, reason,
            req_qty, fill_qty, price, float("nan") if leg is None else leg["validation"],
            abs(req_qty) * price, abs(fill_qty) * price, drift,
        ))

    def _reject(self, i: int, now: Any, leg: Mapping[str, Any], part: str, reason: str, qty: float, *, drift: bool = False) -> None:
        self._event(i, now, leg, part, ACTION_REJECTED, reason, qty, 0.0, drift=drift)
        self.counts[f"n_rejected_{reason}"] += 1
        if reason == REASON_MIN_NOTIONAL_REDUCE:
            self._hour["reduce_rejected"] += 1
        self.counts["rejected_notional"] += notional_of(qty, leg["price"])
        if reason in (REASON_MIN_NOTIONAL, REASON_MIN_NOTIONAL_REDUCE):
            sym = self._sym(leg["symbol"])
            key = "n_rejected_min_notional" if reason == REASON_MIN_NOTIONAL else "n_rejected_min_notional_reduce"
            sym[key] += 1
            sym["rejected_notional"] += notional_of(qty, leg["price"])

    def fill_hour(
        self, i: int, now: Any, orders: Sequence[tuple[int, Any]], positions: Mapping[int, Any], equity_dec: float, fee_rate: float, *,
        symbol_of: Callable[[int], str], open_of: Callable[[int], float], mark_of: Callable[[int], float], validation_price: Callable[[int], float],
        book: Callable[..., None], flows: list[float], frozen: int = 0,
        terms_of: Callable[[int, int], tuple[float, float, bool]] | None = None,
    ) -> int:
        """这一小时可成交的指令（``orders`` = ``[(合约, _Order)]``，缺线的已剔除；同一合约只保留最后一版指令，与回测器的挂单字典同一
        语义）：先只减仓、再新增风险，最后成交之后复核。成交经 ``book(pos, 合约, 动作, 价格, 成交后数量, 费率, 计价口径, 权重, flows)``
        回调入账；``mark_of`` 给出持仓在开盘价 / 缺线时最后有效价上的标记价。返回这一小时入账的成交笔数。"""
        rules = self.rules
        self._hour = {"reduce_rejected": 0, "frozen": int(frozen), "infeasible": 0}  # frozen = 这一小时因缺线顺延的指令腿数
        before = self.exposure(positions, equity_dec, mark_of) if equity_dec > 0.0 else None
        reduce_legs, new_legs = [], []
        for j, order in sorted({j: order for j, order in orders}.items()):
            price, current = open_of(j), positions[j].qty
            target = order.target_notional / price  # 连续数量下的目标持仓（触价回退会按成交价重算）
            if abs((target - current) * price) <= NOTIONAL_EPS:  # 目标与现状无差的指令不产生成交（与连续路径同一阈值）
                continue
            rate_leg, at_open_leg = fee_rate, True
            if terms_of is not None:  # 阶段三十三 Track 1B：逐腿的触价撮合（Maker 回退按 close 价、Taker 费率；目标数量按成交价重算）
                side_est = 1 if target > current else -1
                price, rate_leg, at_open_leg = terms_of(j, side_est)
                target = order.target_notional / price
                if abs((target - current) * price) <= NOTIONAL_EPS:
                    continue
            reduce_qty, new_qty = split_order(current, target)
            self.counts["n_exec_orders"] += 1
            symbol = symbol_of(j)
            min_notional_sym, step_sym = self._filter(symbol)
            sym = self._sym(symbol)
            sym["n_orders"] += 1
            leg = dict(
                j=j, order=order, symbol=symbol, price=price, current=current, target=target, validation=validation_price(j),
                min_notional=min_notional_sym, qty_step=step_sym, rate=rate_leg, at_open=at_open_leg,
            )
            if reduce_qty != 0.0:  # 只减仓：离零取整但不超过持仓（残仓保持对齐、只会多减不会少减）；反手的平旧部分随开新一起处理
                rounded, held = abs(round_step(reduce_qty, step_sym, toward_zero=False)), abs(current)
                close = min(rounded, held)
                if step_sym is not None and abs(rounded - held) <= CLOSE_SNAP_REL * held:
                    # 有步长时全平的封顶要封得干净：步长整数倍 × 步长的浮点误差可能让取整结果比持仓小几个 ulp（留下 1e-15 的残仓，被当成仍持仓）。
                    # 没有步长（只按最小名义过滤的受限格）时取整就是原数量，这里一个字节都不动——已落盘的受限格逐位不变
                    close = held
                leg["close_qty"] = math.copysign(close, reduce_qty)
                leg["close_req"] = reduce_qty
                if step_sym is not None:
                    sym["step_dev_notional"].append(abs(reduce_qty - leg["close_qty"]) * price)
            if new_qty != 0.0:  # 新增风险：向零取整（反手的开新部分同样），单测里可以只成交一部分
                rounded = round_step(new_qty, step_sym, toward_zero=True)
                if rules.partial < 1.0:
                    rounded = round_step(rounded * rules.partial, step_sym, toward_zero=True)
                leg["qty"], leg["req"] = rounded, new_qty
                if step_sym is not None:
                    sym["step_dev_notional"].append(abs(new_qty - rounded) * price)
            (new_legs if "qty" in leg else reduce_legs).append(leg)
        self.counts["n_exec_legs"] += len(reduce_legs) + len(new_legs)
        fills = 0
        for leg in reduce_legs:
            fills += self._fill_reduce(i, now, leg, positions, book, leg.get("rate", fee_rate), flows)
        opened = []
        for leg in new_legs:  # 新增风险逐腿裁决：步长 / 最小名义 / 保证金，再看只减仓之后账户是否已经超限
            j = leg["j"]
            if "close_qty" in leg and rules.min_notional_strict and notional_of(leg["close_qty"], leg["validation"]) < float(leg.get("min_notional", rules.min_notional)):
                self._reject(i, now, leg, LEG_REDUCE, REASON_MIN_NOTIONAL_REDUCE, leg["close_qty"])  # 不豁免时反手的平旧部分下不了单：整张反手作废（门槛取该合约的逐币值，返工单 R4-1）
                continue
            admitted = self._admit_new(i, now, leg, positions, equity_dec)
            if admitted and self._worsens(leg, positions, equity_dec, mark_of):  # 账户已超限而这一腿会加重超限：阻止这一小时的新增风险并记录原因
                self._event(i, now, leg, LEG_NEW, ACTION_BLOCKED, REASON_POST_FILL, leg["qty"], 0.0)
                self.counts["n_post_fill_blocked"] += 1
                self.counts["rejected_notional"] += notional_of(leg["qty"], leg["price"])
                admitted = False
            if not admitted and "close_qty" in leg:  # 反手的新腿下不了单：平旧部分照常成交（先减风险）
                fills += self._close_only(i, now, leg, positions, book, leg.get("rate", fee_rate), flows)
                continue
            if admitted:
                fills += self._fill_new(i, now, leg, positions, book, leg.get("rate", fee_rate), flows)
                opened.append(leg)
        fills += self._review_after_fills(i, now, opened, positions, equity_dec, mark_of, book, fee_rate, flows)
        self._observe_exposure(i, now, positions, equity_dec, mark_of, len(opened), before_over=before is not None and self.over(*before), symbol_of=symbol_of)
        return fills

    def observe_hour(
        self, i: int, now: Any, positions: Mapping[int, Any], equity: float, mark_of: Callable[[int], float], *, opened: int, deferred: int,
        before: tuple[float, float] | None,
    ) -> None:
        """连续数量路径上的同一时点观测（阶段二十二-FIX 返工 08）：本小时全部成交之后、资金费结算与盯市之前，权益分母与离散路径的
        成交之后复核相同；连续路径没有被拒的只减仓、也没有压不回去的复核，原因只有旧仓超限 / 缺线顺延 / 没有新开成交。"""
        self._hour = {"reduce_rejected": 0, "frozen": int(deferred), "infeasible": 0}
        self._observe_exposure(i, now, positions, equity, mark_of, opened, before_over=before is not None and self.over(*before))

    def _observe_exposure(
        self, i: int, now: Any, positions: Mapping[int, Any], equity: float, mark_of: Callable[[int], float], opened: int, *, before_over: bool,
        symbol_of: Callable[[int], str] | None = None,
    ) -> None:
        """阶段二十二-FIX P1-1：全部成交与拒单结算之后的**全账户**事后敞口观测（只记账，不改任何成交、不补成交）。

        成交之后复核（:meth:`_review_after_fills`）只看这一小时新开的成交：没有新开成交时它直接返回，于是「只减仓的单被拒、
        旧仓本来就在限外、缺线冻结」这些情形下敞口实实在在超了限，``n_post_fill_infeasible`` 却还是 0。这里每一小时独立地量一次
        实际净敞口与总敞口，超限时记一行：越限幅度、连续第几个小时、以及本小时能解释它的原因。回到限内即重新计数。"""
        rules = self.rules
        self.coverage["hours_total"] += 1
        if equity <= 0.0:
            self.coverage["hours_skipped"] += 1
            return
        self.coverage["hours_observed"] += 1
        if symbol_of is not None and rules.symbol_filters is not None:  # 阶段三十三 Track 1B：残仓小时（期末仍持仓且名义低于该币 minNotional 的小时数）
            for j, pos in positions.items():
                if pos.qty != 0.0 and abs(pos.qty) * abs(mark_of(j)) < self._filter(symbol_of(j))[0]:
                    self._sym(symbol_of(j))["residual_hours"] += 1
        net, gross = self.exposure(positions, equity, mark_of)
        over_net = rules.net_cap is not None and abs(net) > rules.net_cap + rules.tol
        over_gross = gross > rules.gross_cap + rules.tol
        if not (over_net or over_gross):
            self._over_hours = 0
            return
        self._over_hours += 1
        reasons = []
        if before_over:
            reasons.append("old_position_over")  # 结算之前账户就已经超限（旧仓超限，不是这一小时的成交造成的）
        if self._hour["reduce_rejected"]:
            reasons.append("reduce_rejected")  # 本小时有只减仓的一腿被拒（不豁免的严格最小名义）
        if self._hour["frozen"]:
            reasons.append("frozen_missing_line")  # 本小时有指令因缺线顺延，仓位冻结
        if self._hour["infeasible"]:
            reasons.append("cut_infeasible")  # 新开成交之后等比减仓也压不回去
        if opened == 0:
            reasons.append("no_new_fill")  # 本小时没有任何新开成交
        if not reasons:
            reasons.append("new_fill_over")  # 结算之前没超、也没有被拒 / 冻结 / 压不回去的指令：是本小时的新开成交把敞口推过了限（连续数量路径没有成交之后复核）
        excess_net = (abs(net) - float(rules.net_cap)) * equity if over_net else 0.0
        excess_gross = (gross - rules.gross_cap) * equity if over_gross else 0.0
        self.watch.append({
            "i": i, "timestamp": now, "net": net, "gross": gross, "net_cap": rules.net_cap, "gross_cap": rules.gross_cap,
            "over_net": over_net, "over_gross": over_gross, "excess_net": excess_net, "excess_gross": excess_gross, "hours": self._over_hours,
            "reduce_rejected": self._hour["reduce_rejected"], "frozen": self._hour["frozen"], "opened": opened, "reasons": reasons,
        })
        self.counts["n_exposure_watch"] += 1
        self.counts["n_exposure_watch_net"] += int(over_net)
        self.counts["n_exposure_watch_gross"] += int(over_gross)
        self.counts["longest_exposure_watch_hours"] = max(self.counts["longest_exposure_watch_hours"], self._over_hours)
        self.counts["exposure_watch_max_excess"] = max(self.counts["exposure_watch_max_excess"], excess_net, excess_gross)

    def _worsens(self, leg: Mapping[str, Any], positions: Mapping[int, Any], equity: float, mark_of: Callable[[int], float]) -> bool:
        """账户在只减仓之后已经超限时，这一腿新增风险是否会加重超出的那一项（净敞口同向，或总名义超限）。"""
        net, gross = self.exposure(positions, equity, mark_of)
        if not self.over(net, gross):
            return False
        rules = self.rules
        if gross > rules.gross_cap + rules.tol:
            return True
        return rules.net_cap is not None and _sign(leg["qty"]) == _sign(net)

    def _admit_new(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], equity_dec: float) -> bool:
        """新增风险的一腿能不能下单：步长舍到 0、最小名义、保证金三道裁决（只记事件，不入账）。"""
        rules = self.rules
        if leg["qty"] == 0.0:
            self._event(i, now, leg, LEG_NEW, ACTION_ROUNDED, REASON_QTY_STEP, leg["req"], 0.0)
            self.counts["n_rounded_to_zero"] += 1
            self.counts["rounded_notional_lost"] += notional_of(leg["req"], leg["price"])
            self._sym(leg["symbol"])["rounded_notional_lost"] += notional_of(leg["req"], leg["price"])
            return False
        self.counts["rounded_notional_lost"] += notional_of(leg["req"] - leg["qty"], leg["price"])
        self._sym(leg["symbol"])["rounded_notional_lost"] += notional_of(leg["req"] - leg["qty"], leg["price"])
        cap_notional = float(leg.get("min_notional", rules.min_notional))
        request = notional_of(leg["qty"], leg["validation"])
        drift = (request < cap_notional) != (notional_of(leg["qty"], leg["price"]) < cap_notional)
        self.counts["n_drift_differs"] += int(drift)
        if request < cap_notional:
            self._reject(i, now, leg, LEG_NEW, REASON_MIN_NOTIONAL, leg["qty"], drift=drift)
            return False
        if rules.margin_rate is not None:
            used = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
            # 阶段二十二-FIX P1-2：反手的平旧腿走到这里已经确定能成交（不豁免的严格门槛在之前裁决，被拒的整张作废、根本到不了这里；
            # 新腿之后无论成交 / 被阻断，平旧部分都会入账），它占用的额度先释放出来再审查新腿。平旧腿被拒不释放任何额度。
            used -= notional_of(leg.get("close_qty", 0.0), positions[leg["j"]].last_price)
            if notional_of(leg["qty"], leg["price"]) > equity_dec / rules.margin_rate - used + rules.tol:
                self._reject(i, now, leg, LEG_NEW, REASON_MARGIN, leg["qty"])
                return False
        if rules.partial < 1.0 and leg["qty"] != leg["req"]:  # 只成交一部分：余量撤销、不追单（只做单测）
            self._event(i, now, leg, LEG_NEW, ACTION_PARTIAL, REASON_PARTIAL, leg["req"], leg["qty"])
            self.counts["n_partial"] += 1
        return True

    def _fill_reduce(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float]) -> int:
        """只减仓的一腿：``reduce_exempt`` 下不受最小名义约束；``min_notional_strict`` 时低于门槛即被拒，残仓留在账上继续盯市。"""
        rules, j = self.rules, leg["j"]
        if rules.min_notional_strict and notional_of(leg["close_qty"], leg["validation"]) < float(leg.get("min_notional", rules.min_notional)):
            self._reject(i, now, leg, LEG_REDUCE, REASON_MIN_NOTIONAL_REDUCE, leg["close_qty"])
            return 0
        after = positions[j].qty + leg["close_qty"]
        book(positions[j], j, leg["order"].kind, leg["price"], leg["target"] if leg["close_qty"] == leg["close_req"] else after, fee_rate, _priced_by(leg), leg["order"].weight, flows)
        self.notes.append((leg["close_req"], None))
        self._sym(leg["symbol"])["n_filled"] += 1
        return 1

    def _close_only(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float]) -> int:
        """反手的新腿下不了单：只成交平旧部分（只减仓，``reduce_exempt`` 下不受最小名义约束；不豁免时整张反手已在之前作废）。"""
        j = leg["j"]
        book(positions[j], j, EXIT_FLIP, leg["price"], 0.0, fee_rate, _priced_by(leg), leg["order"].weight, flows)
        self.notes.append((leg["close_req"], None))
        self._sym(leg["symbol"])["n_filled"] += 1
        return 1

    def _fill_new(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float]) -> int:
        """新增风险的一腿入账：反手（平旧 + 开新都成立）仍记一笔 ``reverse``，目标与连续数量账本相同。"""
        j, current = leg["j"], positions[leg["j"]].qty
        after = leg["target"] if leg["qty"] == leg["req"] else current + leg["qty"] + leg.get("close_qty", 0.0)
        book(positions[j], j, leg["order"].kind, leg["price"], after, fee_rate, _priced_by(leg), leg["order"].weight, flows)
        self.notes.append((leg["req"] + leg.get("close_req", 0.0), None))
        self._sym(leg["symbol"])["n_filled"] += 1
        return 1

    def _review_after_fills(
        self, i: int, now: Any, opened: Sequence[dict[str, Any]], positions: Mapping[int, Any], equity_dec: float, mark_of: Callable[[int], float],
        book: Callable[..., None], fee_rate: float, flows: list[float],
    ) -> int:
        """成交之后复核：实际持仓（开盘价 / 缺线时最后有效价、同一决策权益）超限时，先从与净敞口同向的新增成交上等比减，再对全部
        新增成交等比减（``risk_reduce``，原因 ``post_fill``）；减不动（残仓低于门槛且不豁免）如实记录，禁止静默清零。"""
        rules, fills = self.rules, 0
        if not opened:
            return 0
        left = {id(leg): leg["qty"] for leg in opened}  # 每一腿还能减掉的数量（带符号）
        stuck: set[int] = set()  # 这一小时已经记过「下不了单」的腿：不重复记录
        for _ in range(2):  # 净敞口、总名义各减一轮；等比减之后另一项仍可能超限，所以再来一遍
            net, _ = self.exposure(positions, equity_dec, mark_of)
            if rules.net_cap is not None and abs(net) > rules.net_cap + rules.tol:
                fills += self._cut(
                    i, now, opened, left, (abs(net) - rules.net_cap) * equity_dec, lambda leg, net=net: _sign(left[id(leg)]) == _sign(net), positions, book,
                    fee_rate, flows, stuck,
                )
            _, gross = self.exposure(positions, equity_dec, mark_of)
            if gross > rules.gross_cap + rules.tol:
                fills += self._cut(
                    i, now, opened, left, (gross - rules.gross_cap) * equity_dec, lambda leg: left[id(leg)] != 0.0, positions, book, fee_rate, flows, stuck
                )
        net, gross = self.exposure(positions, equity_dec, mark_of)
        if self.over(net, gross):  # 这一个小时的新增风险全部减完也压不回去（缺线冻结的旧仓位等）：如实记录仍超出的敞口，不静默清零
            excess = (abs(net) - rules.net_cap) if rules.net_cap is not None and abs(net) > rules.net_cap + rules.tol else 0.0
            self._event(i, now, None, LEG_ACCOUNT, ACTION_STUCK, REASON_POST_FILL, max(excess, gross - rules.gross_cap), 0.0)
            self.counts["n_post_fill_infeasible"] += 1
            self._hour["infeasible"] += 1
        return fills

    def _cut(
        self, i: int, now: Any, opened: Sequence[dict[str, Any]], left: dict[int, float], need: float, picks: Callable[[dict[str, Any]], bool],
        positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float], stuck: set[int],
    ) -> int:
        """对这一小时新增风险的成交按剩余幅度等比减掉 ``need`` 的名义：减仓数量离零取整到步长、不超过剩余数量；不豁免时按校验价算得出
        单的最小一笔（``min_notional``）才下得了单，下不了单的份额转给其他下得了单的腿（同一腿只记一次）。"""
        rules, fills = self.rules, 0
        chosen = [leg for leg in opened if picks(leg)]
        executable = chosen
        for _ in range(2):
            total = math.fsum(notional_of(left[id(leg)], leg["price"]) for leg in executable)
            if total <= 0.0 or need <= 0.0:
                return fills
            below, cut_notional = [], 0.0  # 不豁免时这一点减仓下不了单的腿；这一轮实际减掉的名义
            for leg in executable:  # 份额按这一轮开始时的需求等比分配（同轮各腿用同一个 need）
                share = need * notional_of(left[id(leg)], leg["price"]) / total
                cut = min(abs(round_step(math.copysign(share / leg["price"], left[id(leg)]), leg.get("qty_step", rules.qty_step), toward_zero=False)), abs(left[id(leg)]))
                if cut <= 0.0:
                    continue
                if rules.min_notional_strict and notional_of(cut, leg["validation"]) < float(leg.get("min_notional", rules.min_notional)):
                    below.append(leg)
                    continue
                cut_qty = math.copysign(cut, -left[id(leg)])
                j = leg["j"]
                book(positions[j], j, RISK_REDUCE, leg["price"], positions[j].qty + cut_qty, leg.get("rate", fee_rate), _priced_by(leg), 0.0, flows)
                self.notes.append((cut_qty, "post_fill"))
                left[id(leg)] += cut_qty
                cut_notional += notional_of(cut_qty, leg["price"])
                self._event(i, now, leg, LEG_ACCOUNT, ACTION_POST_FILL, REASON_POST_FILL, cut_qty, cut_qty)
                self.counts["n_post_fill_reduce"] += 1
                self.counts["post_fill_cut_notional"] += notional_of(cut_qty, leg["price"])
                fills += 1
            need -= cut_notional
            if not below:  # 每一腿的份额都下得了单：这一轮等比减完成
                return fills
            for leg in below:  # 这一点的减仓下不了单：残仓留在账上继续盯市，如实记录
                if id(leg) not in stuck:
                    stuck.add(id(leg))
                    self._event(i, now, leg, LEG_ACCOUNT, ACTION_STUCK, REASON_MIN_NOTIONAL_REDUCE, left[id(leg)], 0.0)
                    self.counts["n_post_fill_stuck"] += 1
            executable = [leg for leg in executable if leg not in below]  # 下不了单的份额转给其余下得了单的腿再来一轮
        return fills
# --------------------------------------------------------------------------------------
# 阶段二十二 P0-C · B：六时点组合账户引擎（docs/PHASE22_REGISTER.md 第 4.1 节；默认关闭）
# --------------------------------------------------------------------------------------
# 一个账户、n 个子策略（登记：六个相位各一个、等权风险预算）。每个决策时点只有相位对得上的那一个子策略读预测、走状态机、处理
# 自己的退池；其余子策略的保留仓位与顺延指令原样保留。账户级的限仓与（保守）订单复核都在「到期子策略的目标 + 其余子策略的保留仓位」
# 这份合并的有效账本上做，复核结论只改写到期子策略自己的指令；必要减仓（risk_reduce）是账户级指令，作用于该合约合并后的持仓。
# 同一撮合小时、同一合约上各子策略的指令先在内部净额，净额非零才有外部成交、只对净额计一次手续费；相反订单完全抵消时没有外部成交。
#
# 子账户视图：到期子策略的状态机读自己子持仓相对「决策权益 ÷ n」的盯市权重——把它的数量乘 n、权益取账户权益，权重不变。所以视图里的
# 数量都是「账户数量 × n」、权重都是子账户单位；其余子策略的保留仓位按同一决策权益折算成子账户单位的权重 ``others`` 并进合并的有效
# 账本，账户级的净敞口上限 / 总名义上限在视图里乘 n（单币上限 15% 仍按各自预算定仓，即账户的 15% ÷ n）。
#
# 回分：各子策略的指令本来把合约持仓带到各自的 ``intended``；账户实际只成交到 ``executed`` 时，差额先从新增风险的部分按幅度等比扣
# （只减仓部分按比例全额成交），新增风险扣光了还不够再按比例扣减仓部分（:func:`allocate_sub_positions`）；账户级减仓按子持仓数量等比
# 回分。每个小时断言「各子策略数量之和 = 真实持仓」（容差 1e-12 × 累计成交尺度），资金费按子持仓等比分摊，恒等式在账户层面成立。
# 只给一个相位（n = 1）时每一步都与 A 的单相位回放相同：账本、成交、计数与复核汇总逐字节相同。
BUDGET_COUNT_KEYS: tuple[str, ...] = (
    "n_budget_decisions", "n_budget_orders", "n_budget_fills", "n_budget_netted_fills", "n_budget_internal_offset", "n_budget_account_reduces",
    "n_budget_max_identity_error",
)
BUDGET_IDENTITY_REL_TOL = 1e-12  # 「各子策略数量之和 = 真实持仓」的相对容差（尺度 = 该合约累计成交数量）
BUDGET_SHARE_TOL = 1e-9  # 回分比例的浮点保护：恰好落在 [0, 1] 边界上的比例不被判成越界
ALLOCATION_TAIL = 1e-9  # 子仓合计与账户实仓的差额不超过 max(1, |实仓|) × 这个数时只是连续数量的浮点尾数，不收口
BUDGET_ROUNDING_NOISE = 1e-12  # 离散数量路径上分摊算术本身的浮点尾数上限（相对 max(1, |实仓|)）：不超过它的收口不记作取整差额


class _Sub:
    """一个子策略的账：自己在每个合约上的持仓（数量、平均成本、逐币种损益归因；数量是账户数量单位）、上一次决策留下的目标权重
    （相对自己那份预算）与未成交指令（实际名义 = 账户数量单位 × 价格）。"""

    __slots__ = ("pos", "w_cur", "pending")

    def __init__(self) -> None:
        self.pos: dict[int, Any] = {}
        self.w_cur: dict[int, float] = {}
        self.pending: dict[int, Any] = {}


def split_sub_change(current: float, target: float) -> tuple[float, float]:
    """一个子策略的指令差额拆成 ``(只减仓数量, 新增风险数量)``（都带符号；反手 = 全平 + 全开）。"""
    if current != 0.0 and target * current < 0.0:
        return -current, target
    reducing = target - current
    return (reducing, 0.0) if abs(target) <= abs(current) else (0.0, reducing)


def allocate_sub_positions(
    before: Sequence[float], intended: Sequence[float], executed: float, *, step: float | None = None, ledger: Mapping[str, Any] | None = None,
) -> list[float]:
    """把实际成交后的账户持仓 ``executed`` 回分给各子策略：各子策略的指令本来把持仓带到 ``intended``。合并后的目标恰好就是账户实际
    成交到的持仓时各子策略各得其目标（相反订单在内部抵消时两个子持仓互相转移、账户净持仓不变）；账户只成交到 ``executed`` 时差额
    先从新增风险的部分按幅度等比扣（只减仓部分按比例全额成交），新增风险扣光了还不够（不豁免模式下减仓也被拒）再按比例扣减仓部分。

    ``step``（阶段二十二-FIX 返工 09）：离散数量路径上执行器``qty_step`` 的取整差额是**真实的数量**（新增风险向零取整少成交最多一步、
    只减仓离零取整多成交最多一步），不是比例越界、也不是浮点尾数——两个分支的比例容差都按步长放宽（减仓只差一步取整就视为全额成交，
    账户层面的净额订单可能被当作新增风险向零取整），分摊之后由 :func:`_close_allocation` 把剩余差额确定性地归到一个子仓，各子仓之和
    回到账户实仓。连续数量路径（``step`` 为 None）保持原来的轨迹：容差与尾差规则逐位不变。
    ``ledger`` 给出时记下真实取整差额的收口次数与最大差额（只作登记；分摊算术的浮点尾数不记）。"""
    if math.fsum(intended) == executed:  # 精确相等才算「各得其目标」：没有成交的指令不能让子持仓凭空变动
        return list(intended)
    reducing = [split_sub_change(old, new)[0] for old, new in zip(before, intended, strict=True)]
    opening = [split_sub_change(old, new)[1] for old, new in zip(before, intended, strict=True)]
    total_reduce, total_open = math.fsum(reducing), math.fsum(opening)
    moves = [new - old for old, new in zip(before, intended, strict=True)]
    if total_open != 0.0:
        share = (executed - math.fsum(before) - total_reduce) / total_open
        tolerance = BUDGET_SHARE_TOL if step is None else max(BUDGET_SHARE_TOL, 2.0 * float(step) / abs(total_open))
        if -tolerance <= share <= 1.0 + tolerance:
            share = min(max(share, 0.0), 1.0)
            return _close_allocation([old + cut + share * add for old, cut, add in zip(before, reducing, opening, strict=True)], executed, step=step, moves=moves, ledger=ledger)
    if total_reduce != 0.0:  # 新增风险全部没成交、减仓也只成交了一部分
        share = (executed - math.fsum(before)) / total_reduce
        if step is not None and abs(share - 1.0) <= max(BUDGET_SHARE_TOL, 2.0 * float(step) / abs(total_reduce)):
            share = 1.0  # 离散数量：减仓只差执行器的一步取整（账户层面的净额订单可能被当作新增风险向零取整）——视为全额成交、差额交给收口，平掉的子仓里不留灰尘
        else:
            share = min(max(share, 0.0), 1.0)
        return _close_allocation([old + share * cut for old, cut in zip(before, reducing, strict=True)], executed, step=step, moves=moves, ledger=ledger)
    if step is not None:  # 离散数量：增减两部分的合计都是 0 而账户实仓却变了——只剩执行器的取整差额，按各子仓的目标各得其位再收口
        return _close_allocation(list(intended), executed, step=step, moves=moves, ledger=ledger)
    return list(before)


def _close_allocation(
    after: list[float], executed: float, *, step: float | None = None, moves: Sequence[float] | None = None, ledger: Mapping[str, Any] | None = None,
) -> list[float]:
    """把分摊结果收口到账户实仓——各子仓之和**严格等于** ``executed``。

    连续数量（``step`` 为 None；阶段二十二-FIX P1-2）：只减仓离零取整多减了数量时，多减的部分按各子仓剩余数量等比例缩放分摊
    （不翻转任何子仓的符号），浮点尾差落在最大的那个子仓上。子仓合计与账户实仓只差浮点尾数（回分比例带来的尾差）时原样返回、不动分摊：
    2026-12-23 实测一笔 B 路径的回放里 71,944 次分摊的差额最大只有 2.8e-14，若按「严格相等」逐次缩放，第 16 位有效数字的扰动会
    经子仓的当前仓位传进之后的指令数量（首个分歧是一笔 ``exit`` 的末位），整条成交路径随之改变。

    离散数量（返工 09，``step`` 给出）：子仓合计与账户实仓的差额就是执行器的取整差额（≤ 1 个步长的真实数量），**必须**收口——差额整个
    归到「结算之后仍有持仓、这一笔动得最多」的那个子仓（并列取数量最大的，再并列取下标最小的；刚平掉的子仓保持恰好平掉），其余子仓
    一个数都不动；再落不下的浮点尾差也归它。"""
    left = math.fsum(after)
    difference = executed - left
    holder: int | None = None
    if step is None:
        if abs(difference) <= ALLOCATION_TAIL * max(1.0, abs(executed)):
            return after
        if left != 0.0 and executed * left >= 0.0:
            after = [value * (executed / left) for value in after]
    elif difference != 0.0:
        weights = [0.0] * len(after) if moves is None else [abs(value) for value in moves]
        # 落点：结算之后仍有持仓的子仓优先（刚平掉的子仓保持恰好平掉，不留下灰尘），其中这一笔动得最多的，并列取数量最大的、下标最小的
        holder = max(range(len(after)), key=lambda k: (after[k] != 0.0, weights[k], abs(after[k]), -k))
        after = list(after)
        after[holder] += difference
        if ledger is not None and abs(difference) > BUDGET_ROUNDING_NOISE * max(1.0, abs(executed)):  # 只有真实的取整差额才算一次收口，浮点尾差不记
            ledger["n_budget_rounding_closes"] = ledger.get("n_budget_rounding_closes", 0) + 1
            ledger["budget_rounding_remainder_max"] = max(ledger.get("budget_rounding_remainder_max", 0.0), abs(difference))
    residual = executed - math.fsum(after)
    if residual != 0.0 and any(value != 0.0 for value in after):
        biggest = holder if holder is not None and after[holder] != 0.0 else max(range(len(after)), key=lambda k: abs(after[k]))
        after[biggest] += residual
        if math.fsum(after) != executed:
            after[biggest] += executed - math.fsum(after)
    return after


def _net_fill_kind(orders: Sequence[Any], account_reduce: bool, current: float, target: float) -> str:
    """净额成交的动作，按合并持仓的变化定（平仓类动作只记在账户净持仓真的归零的成交上：一个子策略退池而别的子策略仍持有，
    净持仓没有归零，记成同向减仓 ``resize``）：净持仓归零时退池优先，其次账户级的必要减仓；其余为空仓开仓 / 反手 / 平仓 / 同向调仓。"""
    if target == 0.0 and any(order.kind == EXIT_POOL for order in orders):
        return EXIT_POOL
    if account_reduce and (target != 0.0 or current == 0.0 or target * current > 0.0):
        return RISK_REDUCE
    if current == 0.0:
        return OPEN
    if target * current < 0.0:
        return REVERSE_LABEL
    return EXIT if target == 0.0 else RESIZE


def _protected(kind: str, target: float, held: float) -> float:
    """到期子策略的一道指令成交后它自己一定保留的子持仓权重（受保护，复核只压新增）：同向减仓 / 维持是指令目标本身，同向加仓是旧仓位；
    平仓 / 退池 / 反手 / 空仓开仓为 0（旧仓位全部退出，或本来就没有）。``held`` 是它在这个合约上的盯市权重（子账户单位）。"""
    if kind in EXIT_KINDS or kind in (REVERSE_LABEL, OPEN) or held == 0.0 or target * held < 0.0:
        return 0.0
    return target if abs(target) <= abs(held) else held


def _split_factor(effective: float, base: float, target: float) -> float:
    """复核之后同一合约上新增腿的留存比例 ``(有效权重 − 基线) / (目标 − 基线)``，夹在 [0, 1]；目标就是基线（没有新增）时为 1。"""
    if target == base:
        return 1.0
    return min(max((effective - base) / (target - base), 0.0), 1.0)


def _budget_decision(
    bt: Any, own: dict[int, Any], own_pending: dict[int, Any], positions: dict[int, Any], others: Mapping[int, float], others_qty: Mapping[int, float],
    others_pending: Mapping[int, list[tuple[int, Any]]], n: int, current: Sequence[int], lookup: Mapping, i: int, now: Any, equity_dec: float, rules: Any,
    rules_view: Any, day_equity: list[float], exits: dict[int, tuple[float, str]], counts: dict[str, int], dense: Any, filter_rows: list[tuple],
    filter_fallback: list[int], exposure: Any, review_scenarios: dict[str, Any] | None, account_orders: dict[int, Any], budget: dict[str, Any], k: int,
    subs: Sequence[_Sub], regime: float | None = None,
) -> tuple[float, tuple]:
    """到期子策略 k 的一个决策点（``backtester._phase10_decision`` 的子账户版）：状态机读 k 自己的持仓与指令（视图里数量 × n），自己的目标
    走与 A 同一次 :func:`backtester.map_targets`（净敞口上限 → 波动缩放 → 总名义上限，都按它自己那份预算；阶段三十二 Track 1A 的 ``regime``
    给出时另乘该小时的 Regime 系数，与 A 同一步），再把「自己的指令 + 其余子策略的保留仓位与未成交建腿」的合并账本交给订单复核（上限在视图里乘 n，
    只压各道指令超出受保护基线的新增，必要减仓记成账户级指令 ``account_orders``）。``others`` / ``others_qty`` 是其余子策略在合约上的账面权重
    （子账户单位）与数量（账户单位），``others_pending`` 是其余子策略在空仓合约上未成交的建腿 ``{合约: [(子策略, 指令), …]}``。复核结论按同一比例
    拆回各道子指令。只给一个相位时（``others`` 为空、n = 1）每一步都与 A 相同。返回合并账本在账户单位下的 ``Σ|目标|`` 与一行诊断（诊断里的
    总名义 / 净敞口同样是账户单位）。阶段三十二 Track 1A：``rules.resize_fraction`` 给出时同向调仓（``resize``）的目标经与 A 同一个纯函数
    ``bt._adjust_order_weight`` 只执行差额的这一比例（``close`` / ``flip`` 保持 1.0；docs/PHASE32_REGISTER.md 口径 K32-2）。"""
    book, state = bt._book_weights(own, own_pending, equity_dec, rules)
    scores = bt._decision_scores(lookup, current, i, rules)
    initial: dict[int, float] = dict.fromkeys(exits, 0.0)
    kinds: dict[int, str] = {j: kind for j, (_, kind) in exits.items()}
    if equity_dec > 0.0 and scores is not None:
        for j in current:
            hit = scores.get(j)
            if hit is not None:
                base = float(bt.base_weight(hit[1], rules))
                weight, kind = bt.decide_target(state.get(j, 0.0), hit[0], base, rules)
                initial[j], kinds[j] = weight, kind
        cap = rules.funding_filter_24h_cap
        if cap is not None:  # 阶段十一的资金费过滤：事件名义按这一份预算的实际名义记
            candidates = [j for j, kind in kinds.items() if kind in (bt.OPEN, bt.REVERSE)]
            burdens = {j: bt.funding_burden(dense, j, i, 1.0 if initial[j] > 0.0 else -1.0) for j in candidates}
            changed = bt.funding_filter_decisions(initial, kinds, burdens, cap)
            for j in candidates:
                burden, n_missing = burdens[j]
                if j in changed:
                    filter_rows.append(
                        (i, dense.symbols[j], bt.BLOCK_OPEN if kinds[j] == bt.OPEN else bt.DEGRADE_REVERSE, 1 if initial[j] > 0.0 else -1.0,
                         abs(initial[j]), abs(initial[j]) * equity_dec / n, burden)
                    )
                    initial[j], kinds[j] = 0.0, changed[j]
                elif n_missing:  # 回看窗口里有缺失的结算费率：沿用原决策不拦截，只计数
                    filter_fallback[0] += 1
                    filter_fallback[1] += int(burden >= cap)
        blocked, late, fallback, would = bt.pending_entry_blocks(own, own_pending, kinds, i, dense, cap)
        filter_rows.extend(late)
        filter_fallback[0] += fallback
        filter_fallback[1] += would
        for j, kind in blocked.items():  # 顺延至今仍未成交的建腿指令：撤销（stay）或降级为只平旧仓（exit）
            initial[j], kinds[j] = 0.0, kind
    for j, weight in book.items():  # 本期没有有效预测也没有退池的持仓：权重照账面值进入流水线
        if j not in initial:
            initial[j], kinds[j] = weight, bt.KEPT
    own_final, info = bt.map_targets(initial, rules=rules, day_equity=day_equity, stages=None, regime=regime)  # 阶段三十二 Track 1A：regime=None 时是原分支
    adds = {j: math.fsum(order.weight for _, order in entries) for j, entries in others_pending.items()}  # 其余子策略未成交建腿的目标权重之和

    def merged(weight: float, j: int) -> float:  # 合并账本上的目标 = 自己这道指令 + 其余子策略的保留仓位与未成交建腿；没有其余时就是它自己（与 A 相同）
        extra = others.get(j, 0.0) + adds.get(j, 0.0)
        return weight + extra if extra else weight

    def ledger_of(targets: Mapping[int, float]) -> dict[int, float]:  # 自己的目标 + 其余子策略的保留仓位与建腿，合成合并账本（子账户单位）
        return {j: adds[j] for j in adds} | {j: weight + adds.get(j, 0.0) for j, weight in others.items()} | {j: merged(weight, j) for j, weight in targets.items()}

    def held_own(j: int) -> float:  # 到期子策略在这个合约上的盯市权重（子账户单位）
        return own[j].qty * positions[j].last_price / equity_dec if j in own and own[j].qty != 0.0 and equity_dec > 0.0 else 0.0

    orders: dict[int, tuple[str, float]] = {}  # 这次要发的指令（合并权重）
    carry: dict[int, tuple[str, float]] = {}  # 仍然有效的顺延旧单（合并权重）
    own_order: dict[int, float] = {}  # 合约 → 到期子策略自己这道指令（新发或顺延）的目标权重
    keeps: dict[int, float] = {}  # 合约 → 这道指令成交后自己一定保留的权重
    bases: dict[int, float] = {}  # 合约 → 受保护基线（自己保留的仓位 + 其余子策略的保留仓位）：复核只压超出基线的新增
    for j in sorted(own_final):  # 发单规则的推演（与 _decision_plan 同一套判断；死区在 k 自己的账面上）
        weight, kind = own_final[j], kinds[j]
        resize = kind in (bt.HOLD, bt.KEPT) and j in book and abs(weight - book[j]) > rules.rebalance_deadband
        suppressed = rules.deadband_post_scale and kind == bt.RESIZE and j in book and abs(weight - book[j]) <= rules.rebalance_deadband
        issued = None
        if kind not in (bt.HOLD, bt.STAY, bt.KEPT) or resize:
            if not suppressed:
                issued = bt.RESIZE if resize and kind != bt.RESIZE else kind
            elif j in own_pending and own_pending[j].kind == bt.RESIZE:
                continue  # 顺延未成交的旧调仓指令一并撤销
        stale = own_pending.get(j)
        if issued is not None:
            target, order_kind = weight, issued
            if order_kind == bt.RESIZE and rules.resize_fraction is not None:  # 阶段三十二 Track 1A：与 A 的 _decision_plan 同一个纯函数（口径 K32-2；resize_fraction 关闭时不存在）
                target = bt._adjust_order_weight(rules, bt.RESIZE, target, book.get(j, 0.0))
        elif stale is not None and kind != bt.STAY:
            target, order_kind = stale.target_notional * n / equity_dec, stale.kind
        else:
            continue
        own_order[j], keeps[j] = target, _protected(order_kind, target, held_own(j))
        bases[j] = keeps[j] + others.get(j, 0.0)
        (orders if issued is not None else carry)[j] = (order_kind, merged(target, j))
    for j, entries in others_pending.items():  # 其余子策略的未成交建腿：到期子策略在这个合约上没有指令时，单独作为顺延旧单进合并账本
        if j not in orders and j not in carry:
            carry[j] = (entries[0][1].kind, merged(adds[j], j))
            bases[j] = others.get(j, 0.0)
    retained = {  # 合并账本上全部有关合约的真实保留权重（子账户单位）：到期子策略自己的数量 × n + 其余子策略的数量；空仓为 0
        j: (
            ((own[j].qty if j in own else 0.0) + n * others_qty.get(j, 0.0)) * (positions[j].last_price if j in positions else 0.0) / equity_dec
            if (j in own and own[j].qty != 0.0 or others_qty.get(j, 0.0) != 0.0) and equity_dec > 0.0 else 0.0
        )
        for j in sorted(set(own_final) | set(others) | set(others_pending))
    }
    frozen = set() if rules.order_review_conservative else {j for j in set(own_final) | set(carry) if not dense.valid[j, i]}
    reviewed: dict[int, Any] | None = None
    review: dict[str, Any] | None = None
    if rules.order_risk_review:  # 阶段十八 P0：对合并账本的最后一版订单做复核（净敞口 / 总名义上限在视图里乘 n；基线只在多个相位时给出）
        reviewed, review = orv.review_orders(
            orders, retained=retained, pending=carry, frozen=frozen, net_cap=rules_view.net_exposure_cap, gross_cap=rules_view.max_gross_leverage,
            exit_kinds=EXIT_KINDS, exit_label=EXIT, conservative=rules.order_review_conservative, bases=bases if n > 1 else None,
        )
        for key in bt.REVIEW_COUNT_KEYS:
            counts[key] = counts.get(key, 0) + int(review[key])
        if rules.order_review_conservative and review_scenarios is not None:  # 阶段十九 P0：保守四场景只读登记
            for name, stats in orv.review_orders_scenarios(
                reviewed, retained, net_cap=rules_view.net_exposure_cap, gross_cap=rules_view.max_gross_leverage, pending=set(carry)
            ).items():
                part = review_scenarios.setdefault(name, {"n_decisions": 0, "n_breach": 0, "max_net_over": 0.0, "max_gross_over": 0.0})
                part["n_decisions"] += 1
                part["n_breach"] += int(stats["n_breach"])
                part["max_net_over"] = max(part["max_net_over"], float(stats["net_over"]))
                part["max_gross_over"] = max(part["max_gross_over"], float(stats["gross_over"]))
    forced_before: dict[int, float] = review["forced"]["before"] if review is not None and "forced" in review else {}  # 必要减仓之前的有效权重

    def rewrite_pending(j: int, lam: float) -> None:  # 其余子策略在这个合约上未成交的建腿按同一比例改写（压到 0 即撤销）
        for m, order in others_pending[j]:
            weight = lam * order.weight
            if weight == 0.0:
                subs[m].pending.pop(j, None)
            else:
                subs[m].pending[j] = bt._Order(weight * equity_dec / n, now, weight, order.kind)

    def account_reduce(j: int, item: Any) -> None:  # 必要减仓是账户级指令（作用于该合约合并后的持仓）；只给一个相位时它就是这一份指令自己（与 A 相同）
        account_orders[j] = bt._Order(item.weight * equity_dec / n, now, item.weight / n, RISK_REDUCE)

    n_orders = n_account = 0
    for j in sorted(own_final):
        weight, kind = own_final[j], kinds[j]
        pos = own.get(j)
        if pos is None:  # 这一刻才进入目标的合约：子账户与账户级各建一份空持仓（与 A 的 positions.setdefault 同一语义）
            pos = own[j] = bt._Pos()
            positions.setdefault(j, bt._Pos())
        prev_target = pos.w_cur
        pos.w_cur = weight
        if kind == bt.STAY and j in own_pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
            own_pending.pop(j, None)
        resize = kind in (bt.HOLD, bt.KEPT) and j in book and abs(weight - book[j]) > rules.rebalance_deadband
        suppress = rules.deadband_post_scale and kind == bt.RESIZE and j in book and abs(weight - book[j]) <= rules.rebalance_deadband
        label = None
        if suppress:
            stale = own_pending.get(j)
            if stale is not None and stale.kind == bt.RESIZE:  # 顺延未成交的旧调仓指令一并撤销：这一刻的结论是不需要调仓
                own_pending.pop(j, None)
            if rules.weight_state_mode == bt.TARGET:  # 没有发出指令，账面目标权重保持上一次决策留下的取值
                pos.w_cur = prev_target
            counts["n_suppressed_resize"] = counts.get("n_suppressed_resize", 0) + 1
        elif kind not in (bt.HOLD, bt.STAY, bt.KEPT) or resize:
            label = bt.RESIZE if resize and kind != bt.RESIZE else kind
            if label == bt.RESIZE and rules.resize_fraction is not None:  # 阶段三十二 Track 1A：部分调仓（与 A 的正式发单同一个纯函数；口径 K32-2）
                weight = bt._adjust_order_weight(rules, bt.RESIZE, weight, book.get(j, 0.0))
                pos.w_cur = weight
        issued_label = label
        carried = False
        if reviewed is not None:
            item = reviewed[j]
            if item.cancel:
                own_pending.pop(j, None)
            carried = item.carried and j in own_pending
            if carried:
                label = own_pending[j].kind
            elif n == 1:  # 只有一个相位：合并账本就是自己的账本，改写规则与 A 逐步相同
                if item.label != label or (item.label is not None and item.weight != weight):
                    label, weight = item.label, item.weight
                    pos.w_cur = item.effective
            elif j in own_order:  # 多个相位：把合并账本上的结论拆回自己这道指令（其余子策略的仓位与建腿留在合并目标里）
                forced = item.label == RISK_REDUCE and j in forced_before
                effective = forced_before[j] if forced else item.effective
                if j in others_pending:  # 同一合约上还有其余子策略未成交的建腿：按各自新增幅度等比回分
                    lam = _split_factor(effective, bases[j], merged(own_order[j], j))
                    weight = keeps[j] + lam * (own_order[j] - keeps[j])
                    rewrite_pending(j, lam)
                else:
                    weight = effective - others.get(j, 0.0)
                label = issued_label if forced else item.label
                pos.w_cur = weight
                if weight == 0.0 and keeps[j] == 0.0 and held_own(j) == 0.0:  # 新增被压到 0（或无仓可平）：不发自己的指令
                    label = None
                    own_pending.pop(j, None)
                if forced:  # 自己的指令按压缩之后的目标成交，账户级必要减仓再把合并持仓减到复核后的目标（按子持仓等比回分）
                    account_reduce(j, item)
                    n_account += 1
        if label is not None and not carried:
            prior = own_pending.get(j)
            repeated = prior is not None and prior.kind == label and label == bt.EXIT_POOL
            own_pending[j] = bt._Order(weight * equity_dec / n, now, weight, label)  # 同一合约的新指令取代旧指令
            if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                n_orders += 1
                if label == bt.EXIT_POOL:
                    counts["n_exit_pool"] += 1
    if reviewed is not None and n > 1:  # 到期子策略没有指令的合约：其余子策略的保留仓位与顺延建腿也在合并账本里，复核对它们的改写同样生效
        for j in sorted(reviewed):
            if j in own_order:
                continue
            item = reviewed[j]
            forced = item.label == RISK_REDUCE and j in forced_before
            if j in others_pending:  # 其余子策略的未成交建腿：按留存比例改写
                if not item.carried:
                    rewrite_pending(j, _split_factor(forced_before[j] if forced else item.effective, bases[j], carry[j][1]))
                if forced:
                    account_reduce(j, item)
                    n_account += 1
            elif item.label == RISK_REDUCE:
                account_reduce(j, item)
                n_account += 1
    merged_final = ledger_of(own_final)
    gross_after, net_after = bt.gross_and_net(merged_final)
    gross_before, net_before = bt.gross_and_net(ledger_of(initial))
    if exposure is not None:  # 阶段十八 P0：只读的敞口追踪（合并账本上；成交后与小时末两项由逐小时回放补齐）
        pre = orv.effective_before_review(orders, carry, retained, frozen, EXIT_KINDS)
        eff = {j: reviewed[j].effective for j in reviewed} if reviewed is not None else pre
        frozen_w = {j: eff[j] for j in frozen}
        exposure.decisions.append({
            "hour_idx": i, "equity_dec": equity_dec, "signal": True, "n_orders": n_orders,
            "target_net": net_after, "target_gross": gross_after,
            "pre_net": math.fsum(pre.values()), "pre_gross": math.fsum(abs(value) for value in pre.values()),
            "eff_net": math.fsum(eff.values()), "eff_gross": math.fsum(abs(value) for value in eff.values()),
            "frozen_net": math.fsum(frozen_w.values()), "frozen_gross": math.fsum(abs(value) for value in frozen_w.values()),
            "n_frozen": len(frozen_w), "n_compressed": int(review["n_review_compressed"]) if review else 0,
            "n_cut": int(review["n_review_cut"]) if review else 0, "n_forced": int(review["n_review_forced"]) if review else 0,
            "infeasible": bool(review and review["infeasible"]),
        })
        for j in sorted(merged_final):
            order, item = orders.get(j), reviewed.get(j) if reviewed is not None else None
            if item is not None:
                final_label, order_w, note = item.label, (item.weight if item.label is not None else None), item.note
            else:
                final_label, order_w, note = (
                    order[0] if order else carry[j][0] if j in carry else None,
                    order[1] if order else carry[j][1] if j in carry else None, None,
                )
            exposure.contracts.append((
                i, dense.symbols[j], bool(dense.valid[j, i]) if rules.order_review_conservative else j not in frozen,
                retained.get(j, 0.0), carry[j][1] if j in carry else None,
                order[0] if order else carry[j][0] if j in carry else None, pre.get(j, 0.0), merged_final[j], final_label, order_w, eff.get(j, 0.0), note,
            ))
    budget["n_budget_decisions"][k] += 1
    budget["n_budget_orders"][k] += n_orders + n_account
    return gross_after / n, (
        i, info["s_vol"], info["vol_days"], info["sigma"], gross_before / n, gross_after / n, net_before / n, net_after / n, n_orders + n_account,
    )

def run_budget(
    dense: Any, pools: dict, preds: Any, rules: Any, cost: Any, *, phases: Sequence[int], start: Any, end: Any,
    init_state: Any = None, return_state: bool = False, decision_trace: list | None = None, exposure_trace: Any = None,
    reward_probe: list | None = None, reward_reject: Any = None, decision_hook: Any = None, flat_windows: Sequence = (),
    regime_scale: Any = None,
) -> Any:
    """B 路径的逐小时回放（``trading.phase_budget`` 打开时由 :func:`src.indep_ai.backtester.run_backtest` 分发到这里；``phases`` 是各子策略的
    UTC 决策小时，等权风险预算）。

    事件顺序与 A 相同：月初刷新币池 → 到期子策略决策（状态机读自己的子持仓，限仓与复核在合并的有效账本上）→ 开盘成交（同一合约上各
    子策略的指令先在内部净额，净额非零才有外部成交；离散数量下净额订单过交易所过滤器，成交数量回分给各子策略）→ 资金费结算（按子持仓
    等比分摊）→ 盯市与缺线强平（一个合约上的全部子持仓一起强平，外部成交只记净额）→ 记一行账本并断言数量守恒。只给一个相位时与 A 的
    单相位重放逐字节相同。不支持分块续跑、决策追踪与阶段十六 ~ 二十二 P0-A 的只读探针（给出即报错）。
    阶段三十二 Track 1A（docs/PHASE32_REGISTER.md 口径 K32-2）：``regime_scale``（因果 Regime 缩放序列）给出时每个到期子策略的决策把自己那个
    小时的系数交给 :func:`backtester.map_targets`（与 A 同一步；模式 / 滞后 / 小时轴的一致性由分发方 :func:`backtester.run_backtest` 校验）；
    ``None`` 时逐位不变。"""
    from . import backtester as bt

    unsupported = [
        name for name, given in (
            ("init_state（分块续跑）", init_state is not None), ("return_state", bool(return_state)), ("decision_trace（决策追踪）", decision_trace is not None),
            ("exposure_trace（外部敞口追踪）", exposure_trace is not None), ("reward_probe（奖励探针）", reward_probe is not None),
            ("reward_reject（奖励拒单）", reward_reject is not None), ("decision_hook（决策钩子）", decision_hook is not None),
            ("flat_windows（强制空仓窗口）", bool(flat_windows)),
        ) if given
    ]
    if unsupported:
        raise ValueError(f"phase_budget（六时点组合账户）不支持：{'、'.join(unsupported)}")
    n = len(phases)
    phase_index = {int(hour): k for k, hour in enumerate(phases)}
    lookup = preds.lookup()
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    exposure = bt.ExposureTrace() if rules.order_risk_review else None
    positions: dict[int, Any] = {}
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []  # 每个决策点一行
    filter_rows: list[tuple] = []  # 资金费过滤开启时每一条被拦截的开仓 / 反手一行
    filter_fallback = [0, 0]  # [回看窗口有缺失、沿用原决策的次数, 其中按已有费率本会被拦截的次数]
    counts: dict[str, int] = dict.fromkeys(bt.COUNT_KEYS, 0)
    scenario_stats: dict[str, Any] | None = {} if rules.order_review_conservative else None  # 阶段十九 P0：四个保守场景的只读统计
    discrete = None if not rules.phase22 else DiscreteExecution(ExecRules(  # 离散数量成交（开关关闭时不存在）
        rules.min_notional, rules.qty_step, rules.margin_rate, not rules.min_notional_strict, rules.min_notional_strict, rules.net_exposure_cap,
        rules.max_gross_leverage,
    ))
    watch = discrete if discrete is not None else (  # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测（与 A 同一时点、同一决策权益）
        DiscreteExecution(ExecRules(0.0, None, None, True, False, rules.net_exposure_cap, rules.max_gross_leverage)) if rules.execution_watch else None
    )
    last_equity = rules.initial_equity  # 上一小时末的权益（顺延指令在非决策小时成交时复核用）
    start_index = dense.hour_index(start)
    traded_scale: dict[int, float] = {}  # 逐合约累计成交数量（数量守恒断言的容差尺度）

    def validation_close(j: int, i: int) -> float:  # 撮合小时之前最后一根有效 K 线的收盘价（决策时点已知；窗口内没有就退回开盘价）
        k = i - 1
        while k >= start_index and not dense.valid[j, k]:
            k -= 1
        return float(dense.close[j, k]) if k >= start_index else float(dense.open[j, i])

    if rules.deadband_post_scale:
        counts["n_suppressed_resize"] = 0
    cash = rules.initial_equity
    current: list[int] = []
    current_set: set[int] = set()
    pointer = 0
    max_target = max_mtm = 0.0
    day_equity: list[float] = []  # 合并账户各 UTC 自然日 23:00 的权益（升序）：组合级波动缩放只读其中已闭合的日子
    # 子账户视图里的账户级上限：净敞口上限 / 总名义上限乘 n（None 保持 None）；其余规则原样
    rules_view = dataclasses.replace(
        rules, net_exposure_cap=None if rules.net_exposure_cap is None else rules.net_exposure_cap * n, max_gross_leverage=rules.max_gross_leverage * n
    )
    subs = [_Sub() for _ in range(n)]
    account_orders: dict[int, Any] = {}  # 账户级必要减仓：目标名义是合并持仓的（账户数量单位）
    budget: dict[str, Any] = {
        "phases": [int(hour) for hour in phases], "budget_share": 1.0 / n, "view_multiplier": n, "n_budget_decisions": [0] * n,
        "n_budget_orders": [0] * n, "n_budget_fills": [0] * n, "n_budget_netted_fills": 0, "n_budget_internal_offset": 0,
        "internal_offset_notional": 0.0, "n_budget_account_reduces": 0, "account_reduce_notional": 0.0, "n_budget_max_identity_error": 0.0,
        "max_sub_symbol_weight": 0.0,  # 各子策略单币权重（子账户单位）的最大值：每个子策略的目标都过自己的单币上限，只作登记（价格漂移会略超）
    }
    netted: set[int] = set()  # 这一撮合小时里多张指令内部净额的合约（成交记净额笔数）
    account_candidates: set[int] = set()  # 这一撮合小时里带着账户级必要减仓的合约（成交记账户级减仓笔数）

    def book(pos: Any, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        """以 ``price`` 把合约 ``j`` 的净持仓调到 ``target_qty``；成交名义 = 数量变动 × ``price``（计费口径）。"""
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = bt._apply_fill(pos, price, target_qty)
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        flows[0] += pnl - fee  # 现金收支
        flows[1] += pnl  # 本小时已实现价格损益
        flows[2] += fee  # 本小时费用
        flows[3] += abs(notional)  # 本小时成交名义
        fill_rows.append((now, dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))
        traded_scale[j] = traded_scale.get(j, 0.0) + abs(qty_delta)
        if j in netted:
            budget["n_budget_netted_fills"] += 1
        if j in account_candidates and kind == RISK_REDUCE:
            budget["n_budget_account_reduces"] += 1
            budget["account_reduce_notional"] += abs(notional)

    def held(j: int) -> list[float]:
        return [sub.pos[j].qty if j in sub.pos else 0.0 for sub in subs]

    def attribute(j: int, before: Sequence[float], intended: Sequence[float], executed: float, price: float, rate: float) -> None:
        """成交之后把账户持仓回分给各子策略，并逐子策略记归因（只作登记，不进账本）：已实现价格损益按各自的平均成本、外部成交的手续费
        按子持仓变动的幅度等比分摊（相反订单在内部抵消的部分没有外部成交费）。"""
        after = allocate_sub_positions(
            before, intended, executed, step=rules.qty_step if discrete is not None else None,  # 返工 09：离散数量的取整差额是真实的数量
            ledger=budget if discrete is not None and rules.qty_step is not None else None,
        )
        fee = abs(executed - math.fsum(before)) * price * rate
        total = math.fsum(abs(new - old) for old, new in zip(before, after, strict=True))
        for m, (old, new) in enumerate(zip(before, after, strict=True)):
            if new != old:
                part = subs[m].pos.setdefault(j, bt._Pos())
                part.realized += bt._apply_fill(part, price, new)
                part.fees += fee * abs(new - old) / total
                budget["n_budget_fills"][m] += 1

    def check_identity(i: int, symbols: Sequence[int]) -> None:
        """断言「各子策略数量之和 = 真实持仓」（容差 1e-12 × 该合约累计成交数量），并记最大误差。"""
        for j in symbols:
            error = abs(math.fsum(held(j)) - positions[j].qty)
            budget["n_budget_max_identity_error"] = max(budget["n_budget_max_identity_error"], error)
            if error > BUDGET_IDENTITY_REL_TOL * max(1.0, traded_scale.get(j, 0.0)):
                raise AssertionError(
                    f"phase_budget：小时 {i} 的 {dense.symbols[j]} 上各子策略数量之和与真实持仓相差 {error:.3e}"
                    f"（子策略数量 {[sub.pos[j].qty if j in sub.pos else 0.0 for sub in subs]}，真实持仓 {positions[j].qty}）"
                )

    for i in range(dense.hour_index(start), dense.hour_index(end) + 1):
        now = dense.time_of(i)
        while pointer < len(stamps) and stamps[pointer] <= now:  # 0) 月初刷新当月币池
            current = [index_of[s] for s in pools[stamps[pointer]] if s in index_of]
            current_set = set(current)
            pointer += 1
        flows = [0.0, 0.0, 0.0, 0.0]  # [现金收支, 价格损益, 费用, 成交名义]
        funding_flow = 0.0
        filled_before = len(fill_rows)
        decided = None
        # 1) 决策点：相位对得上的那一个子策略读预测、走状态机、处理自己的退池（decision_hours = 24 时每天只在自己的相位决策一次）
        if ((now.hour in phase_index) if rules.decision_hours == 24 else i % rules.decision_hours == 0 and now.hour in phase_index):
            k = phase_index[now.hour]
            sub = subs[k]
            exits = {j: (0.0, EXIT_POOL) for j in sub.pos if (sub.pos[j].qty != 0.0 or j in sub.pending) and j not in current_set}
            equity_dec = cash + bt._unrealized(positions)
            decided = len(exposure.decisions) if exposure is not None else None
            own: dict[int, Any] = {}
            for j in set(sub.pos) | set(sub.pending):  # 子账户视图：自己的数量 × n、账户权益 → 权重 = 相对自己那份预算的盯市权重
                account = positions[j]
                own[j] = bt._Pos(sub.pos[j].qty * n if j in sub.pos else 0.0, account.avg_cost, account.last_price, account.stale, sub.w_cur.get(j, 0.0))
            others: dict[int, float] = {}
            others_qty: dict[int, float] = {}
            others_pending: dict[int, list[tuple[int, Any]]] = {}
            for m, other in enumerate(subs):
                if m == k:
                    continue
                for j, part in other.pos.items():  # 其余子策略的保留仓位：同一决策权益下的子账户单位权重（未成交的同向调仓指令不另计）
                    if part.qty != 0.0 and equity_dec > 0.0 and positions[j].last_price == positions[j].last_price:
                        others[j] = others.get(j, 0.0) + n * part.qty * positions[j].last_price / equity_dec
                        others_qty[j] = others_qty.get(j, 0.0) + part.qty
                for j, order in other.pending.items():  # 空仓合约上未成交的建腿指令：按目标权重计入有效账本（与 _book_weights 同一口径）
                    if (other.pos[j].qty if j in other.pos else 0.0) == 0.0 and order.weight != 0.0:
                        others_pending.setdefault(j, []).append((m, order))
            if equity_dec > 0.0:
                for party in subs:  # 各子策略单币权重（子账户单位）的最大值（只作登记）
                    for j, part in party.pos.items():
                        if part.qty != 0.0:
                            budget["max_sub_symbol_weight"] = max(budget["max_sub_symbol_weight"], n * abs(part.qty) * positions[j].last_price / equity_dec)
            gross, row = _budget_decision(
                bt, own, sub.pending, positions, others, others_qty, others_pending, n, current, lookup, i, now, equity_dec, rules, rules_view,
                day_equity, exits, counts, dense, filter_rows, filter_fallback, exposure, scenario_stats, account_orders, budget, k, subs,
                regime=None if regime_scale is None else float(regime_scale.multipliers[i]),  # 阶段三十二 Track 1A：该小时的 Regime 系数（与 A 同一步）
            )
            for j, view in own.items():
                sub.w_cur[j] = view.w_cur
            max_target = max(max_target, gross)
            counts["n_decisions"] += 1
            counts["n_orders"] += row[-1]
            trace_rows.append(row)
        # 2) 开盘成交：同一合约上各子策略（与账户级必要减仓）的指令先在内部净额，净额非零才有外部成交、只对净额计一次手续费；缺线的合约顺延
        netted, account_candidates = set(), set()
        touched = sorted({j for sub in subs for j in sub.pending} | set(account_orders))
        ready: list[tuple[int, Any]] = []
        allocations: list[tuple[int, list[float], list[float]]] = []  # 离散路径：成交之后回分用 (合约, 成交前子持仓, 各子策略的目标)
        frozen_here = 0  # 这一小时因缺线顺延的指令腿数（交给离散成交引擎做事后敞口观测的原因登记）
        opened_here = 0  # 阶段二十二-FIX 返工 08：这一小时带新增风险的成交笔数（连续数量路径上的观测用）
        equity_now = equity_dec if decided is not None else last_equity  # 与 A 同一决策权益（顺延指令在非决策小时成交时取上一小时末的权益）
        mark = lambda j, hour=i: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price  # noqa: E731
        before_exposure = watch.exposure(positions, equity_now, mark) if watch is not None and equity_now > 0.0 else None  # 不叫 before：下面逐合约的子持仓用了这个名字
        for j in touched:
            if not dense.valid[j, i]:
                counts["n_deferred"] += sum(1 for sub in subs if j in sub.pending) + int(j in account_orders)
                frozen_here += sum(1 for sub in subs if j in sub.pending) + int(j in account_orders)
                continue
            price = float(dense.open[j, i])
            sources = [(m, subs[m].pending.pop(j)) for m in range(n) if j in subs[m].pending]
            account = account_orders.pop(j, None)
            if account is not None:
                sources.append((-1, account))
                account_candidates.add(j)
            pos = positions[j]
            before = held(j)
            intended = list(before)
            for m, order in sources:
                if m >= 0:
                    intended[m] = order.target_notional / price  # 连续数量下这一份指令把子持仓带到的目标
            merged = math.fsum(intended)  # 各子策略的指令合并后账户应当到达的持仓
            account_reduce = account is not None and abs(account.target_notional / price) < abs(merged)
            if account_reduce:  # 账户级必要减仓比各子策略的指令减得更多：合并持仓只减到复核后的目标，按子持仓数量等比回分（含到期子策略自己剩下的仓位）
                target = account.target_notional / price
                intended = [quantity * (target / merged if target * merged >= 0.0 else 0.0) for quantity in intended]  # 合并净持仓不为 0（|目标| < |合并|）
                merged = target if target * merged >= 0.0 else 0.0
            # 只有一张指令、别的子策略在这个合约上没有仓位（或只给一个相位）：这张指令自己就是账户的成交——与 A 的单相位重放逐字节相同
            single = len(sources) == 1 and (
                (sources[0][0] >= 0 and not any(quantity != 0.0 for m, quantity in enumerate(before) if m != sources[0][0])) or n == 1
            )
            if single:
                kind, weight = sources[0][1].kind, sources[0][1].weight
                if sources[0][0] < 0:
                    intended = [merged]
            else:
                kind = _net_fill_kind([order for _, order in sources], account_reduce, pos.qty, merged)
                weight = merged * price / (equity_dec if decided is not None else last_equity)
            if len(sources) > 1:
                netted.add(j)
                requested = math.fsum(abs(new - old) for old, new in zip(before, intended, strict=True)) * price
                offset = requested - abs(merged - pos.qty) * price  # 各子策略指令的绝对差额之和 − 账户净差额 = 内部抵消的名义
                if not account_reduce and offset > NOTIONAL_EPS:
                    budget["n_budget_internal_offset"] += 1
                    budget["internal_offset_notional"] += offset
            if discrete is None:  # 连续数量账本：开盘按「目标名义 ÷ 开盘价」一步到位
                if abs((merged - pos.qty) * price) > 1e-12:  # 目标与现状无差的指令不产生成交
                    if watch is not None and split_order(pos.qty, merged)[1] != 0.0:
                        opened_here += 1  # 这一笔带新增风险（与 A 的 opened 同一口径）
                    book(pos, j, kind, price, merged, cost.fee_one_way, "open", weight, flows)
                    counts["n_fills"] += 1
                attribute(j, before, intended, pos.qty, price, cost.fee_one_way)
            else:  # 离散数量成交：净额订单过交易所过滤器；顺延指令在非决策小时成交时，复核用的权益取上一小时末的权益
                ready.append((j, sources[0][1] if single else bt._Order(merged * price, now, weight, kind)))
                allocations.append((j, before, intended))
        if discrete is not None:
            filled = len(fill_rows)
            hour = i
            discrete.fill_hour(  # 与 A 同一次调用：先只减仓、再新增风险，最后对这一小时全部新增成交做成交之后复核
                hour, now, ready, positions, equity_dec if decided is not None else last_equity, cost.fee_one_way,
                symbol_of=lambda j: dense.symbols[j], open_of=lambda j, hour=hour: float(dense.open[j, hour]),
                mark_of=lambda j, hour=hour: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price,
                validation_price=lambda j, hour=hour: validation_close(j, hour), book=book, flows=flows, frozen=frozen_here,
            )
            counts["n_fills"] += len(fill_rows) - filled
            for j, before, intended in allocations:
                attribute(j, before, intended, positions[j].qty, float(dense.open[j, i]), cost.fee_one_way)
        if watch is not None and discrete is None:  # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测（与离散路径 fill_hour 末尾同一时点）
            watch.observe_hour(i, now, positions, equity_now, mark, opened=opened_here, deferred=frozen_here, before=before_exposure)
        if exposure is not None and decided is not None:  # 真实成交后组合——同一小时开盘成交之后，按开盘价（缺线的沿用最后有效价）、同一决策权益
            opened = {
                j: (float(dense.open[j, i]) if dense.valid[j, i] else pos.last_price)
                for j, pos in positions.items() if pos.qty != 0.0
            }
            post_equity = cash + flows[0] + math.fsum(pos.qty * (opened[j] - pos.avg_cost) for j, pos in positions.items() if pos.qty != 0.0)
            post = {j: n * positions[j].qty * price / post_equity for j, price in opened.items()} if post_equity > 0.0 else {}
            exposure.decisions[decided].update(
                post_net=math.fsum(post.values()), post_gross=math.fsum(abs(value) for value in post.values()), post_equity=post_equity,
                n_filled=len(fill_rows) - filled_before,
            )
        check_identity(i, touched)
        # 3) 资金费结算：结算小时结束时仍持仓的合约（结算小时 K 线无效则没有结算）；按子持仓等比分摊只作归因
        for j, pos in positions.items():
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
                for sub in subs:
                    if j in sub.pos and sub.pos[j].qty != 0.0:
                        sub.pos[j].funding += -sub.pos[j].qty * float(dense.close[j, i]) * float(rate)
        # 4) 盯市与缺线保护：一个合约连续缺线超过 stale_hours 时，全部子策略在它上面的持仓一起强平
        for j, pos in list(positions.items()):
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= rules.stale_hours and (pos.qty != 0.0 or any(j in sub.pending for sub in subs) or j in account_orders):
                if pos.qty != 0.0:  # 按最后有效 close 强平并计 Taker 费用，留在真实账本里
                    before = held(j)
                    book(pos, j, STALE_CLOSE_LABEL, pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows)
                    if discrete is not None:  # 缺线强平不经过离散引擎，成交标记记 (NaN, None) 与成交明细逐行对齐
                        discrete.notes.append((math.nan, None))
                    counts["n_stale_closes"] += 1
                    attribute(j, before, [0.0] * n, 0.0, pos.last_price, cost.taker_one_way)
                for sub in subs:  # 缺线超过 stale_hours 的未成交指令作废
                    sub.pending.pop(j, None)
                    sub.w_cur[j] = 0.0
                account_orders.pop(j, None)
                pos.w_cur = 0.0
        # 5) 记一行账本
        cash += flows[0]
        unrealized = bt._unrealized(positions)
        equity = cash + unrealized
        last_equity = equity
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
        rows.append(
            (now, equity, cash, unrealized, gross, sum(1 for p in positions.values() if p.qty > 0.0), sum(1 for p in positions.values() if p.qty < 0.0),
             flows[1], funding_flow, flows[2], flows[3])
        )
        if now.hour == 23:
            day_equity.append(equity)  # 该自然日 23:00 的权益已闭合，之后的决策点才可以用它
    ledger = pl.DataFrame(rows, schema=bt.LEDGER_SCHEMA, orient="row")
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
        [(symbol, a, b, c, d, a + b - c + d) for symbol, a, b, c, d in symbol_rows], schema=bt.SYMBOL_SCHEMA, orient="row"
    )
    pnl = {
        "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
        "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": bt._unrealized(positions),
    }
    pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
    counts["n_open_end"] = sum(1 for pos in positions.values() if pos.qty != 0.0)
    funding_filter = None  # 阶段十一资金费过滤：开关关闭时没有这个键，逐笔事件与计数只在这里开启时才产生
    if rules.funding_filter_24h_cap is not None:
        events = pl.DataFrame(filter_rows, schema=bt.FILTER_SCHEMA, orient="row")
        funding_filter = {
            "cap": rules.funding_filter_24h_cap, "window_hours": bt.FUNDING_FILTER_HOURS, "events": events,
            "counts": {
                "n_blocked_open": int((events["action"] == bt.BLOCK_OPEN).sum()) if events.height else 0,
                "n_degraded_reverse": int((events["action"] == bt.DEGRADE_REVERSE).sum()) if events.height else 0,
                "n_missing_fallback": filter_fallback[0], "n_missing_would_block": filter_fallback[1],
                "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
            },
        }
    review = None
    if rules.order_risk_review and exposure is not None:  # 阶段十八 P0：订单复核的账本级汇总（敞口记录在子账户视图里，按乘 n 的上限判定）
        cap, limit, tol = rules.net_exposure_cap, rules.max_gross_leverage, bt.REVIEW_TOL
        view_cap, view_limit = rules_view.net_exposure_cap, rules_view.max_gross_leverage

        def over(net: float, gross: float) -> bool:
            return (view_cap is not None and abs(net) > view_cap + tol) or gross > view_limit + tol

        reduced = [row for row in fill_rows if row[2] == RISK_REDUCE]
        review = {
            "rule": bt.ORDER_REVIEW_CONSERVATIVE_RULE if rules.order_review_conservative else bt.ORDER_REVIEW_RULE,
            "net_cap": cap, "gross_cap": limit, "tol": tol, "n_decisions": len(exposure.decisions),
            "n_pre_breach": sum(1 for row in exposure.decisions if over(row["pre_net"], row["pre_gross"])),
            "n_eff_breach": sum(1 for row in exposure.decisions if over(row["eff_net"], row["eff_gross"])),
            "n_infeasible": int(counts.get("n_review_frozen", 0)),
            "max_pre_net": max((abs(row["pre_net"]) for row in exposure.decisions), default=0.0),
            "max_pre_gross": max((row["pre_gross"] for row in exposure.decisions), default=0.0),
            "max_eff_net": max((abs(row["eff_net"]) for row in exposure.decisions), default=0.0),
            "max_eff_gross": max((row["eff_gross"] for row in exposure.decisions), default=0.0),
            **{key: int(counts.get(key, 0)) for key in ("n_review_compressed", "n_review_cut", "n_review_forced", "n_risk_reduce")},
            "risk_reduce_fills": len(reduced), "risk_reduce_notional": math.fsum(abs(row[5]) for row in reduced),
            "risk_reduce_fees": math.fsum(row[7] for row in reduced),
            **({"conservative": True, "scenarios": orv.scenario_audit(
                exposure.frames()["contracts"].to_dicts(), net_cap=view_cap, gross_cap=view_limit, tol=tol)}
               if rules.order_review_conservative and exposure.decisions else {}),
        }
    fills = pl.DataFrame(fill_rows, schema=bt.FILL_SCHEMA, orient="row")
    if discrete is not None:  # 逐笔成交另带请求数量与执行标记（开关关闭时成交明细的列逐字节不变）
        if len(discrete.notes) != fills.height:
            raise AssertionError("离散成交引擎的执行标记与成交明细没有逐行对齐")
        fills = fills.with_columns(
            pl.Series("req_qty", [note[0] for note in discrete.notes], dtype=pl.Float64),
            pl.Series("exec_note", [note[1] for note in discrete.notes], dtype=pl.String),
        )
    execution = None if discrete is None else {  # 开关关闭时没有这个键
        "min_notional": rules.min_notional, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate,
        "reduce_exempt": rules.reduce_exempt, "min_notional_strict": rules.min_notional_strict,
        "events": pl.DataFrame(discrete.events, schema=EXECUTION_EVENT_SCHEMA, orient="row"), "counts": {key: float(value) for key, value in discrete.counts.items()},
        "watch": watch_frame(discrete.watch),  # 阶段二十二-FIX P1-1：结算之后仍超限的小时
    }
    budget["sub_pnl"] = [
        {
            "phase": int(phases[k]), "price_pnl": math.fsum(part.realized for part in sub.pos.values()), "funding": math.fsum(part.funding for part in sub.pos.values()),
            "fees": math.fsum(part.fees for part in sub.pos.values()),
            "open_end": sum(1 for part in sub.pos.values() if part.qty != 0.0),
        }
        for k, sub in enumerate(subs)
    ]
    return bt.BacktestResult(
        start=start, end=end, cost=cost, rules=rules, ledger=ledger, fills=fills,
        symbols=symbols, equity=equity, timestamps=ledger["timestamp"], counts=dict(counts), pnl=pnl,
        identity_error=abs(float(equity[-1]) - rules.initial_equity - pnl["net"]), max_target_leverage=max_target,
        max_mtm_leverage=max_mtm,
        trace=pl.DataFrame(trace_rows, schema=bt.TRACE_SCHEMA, orient="row"),
        funding_filter=funding_filter, exposure=exposure, review=review, execution=execution, budget=budget,
        watch_rows=None if watch is None or discrete is not None else list(watch.watch),  # 阶段二十二-FIX 返工 08（开关关闭时两项都是 None）
        watch_coverage=None if watch is None or not rules.execution_watch else dict(watch.coverage),
    )
