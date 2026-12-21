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
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

EXIT, OPEN, RESIZE, RISK_REDUCE = "exit", "open", "resize", "risk_reduce"  # 成交动作（与回测器同名常量一致；本模块不导入回测器）
EXIT_POOL, EXIT_FLIP = "exit_pool", "exit_flip"  # exit_flip：反手的新腿下不了单、只成交平旧部分（与阶段十六不反手对照同一标签）
EXIT_KINDS = (EXIT, EXIT_FLIP, EXIT_POOL)  # 平仓类指令：目标名义为 0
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
)
NOTIONAL_EPS = 1e-12  # 目标与现状无差的指令不产生成交（与连续路径同一阈值）
STEP_EPS = 1e-9  # 步长取整的浮点保护：恰好落在步长整数倍上的数量不被舍掉一步


@dataclass(frozen=True)
class ExecRules:
    """离散成交的参数（全部来自 ``TradingRules``；``partial`` 只给单测：新增风险部分只成交这个比例，余量撤销、不追单）。"""

    min_notional: float
    qty_step: float | None
    margin_rate: float | None
    reduce_exempt: bool
    min_notional_strict: bool
    net_cap: float | None
    gross_cap: float
    partial: float = 1.0
    tol: float = 1e-12

    def __post_init__(self) -> None:
        if self.min_notional < 0.0 or not 0.0 < self.partial <= 1.0:
            raise ValueError("min_notional 必须 >= 0，partial 必须落在 (0, 1]")
        if self.qty_step is not None and not (self.qty_step > 0.0 and math.isfinite(self.qty_step)):
            raise ValueError("qty_step 必须 > 0 且有限，或为 None")
        if self.margin_rate is not None and self.margin_rate <= 0.0:
            raise ValueError("margin_rate 必须 > 0 或为 None")
        if self.min_notional_strict and self.min_notional <= 0.0:
            raise ValueError("min_notional_strict 只在 min_notional > 0 时有意义")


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


def _sign(value: float) -> int:
    return (value > 0.0) - (value < 0.0)


class DiscreteExecution:
    """一次回放里的离散成交状态：逐腿裁决、事件表与计数。回测器每个撮合小时调用一次 :meth:`fill_hour`。"""

    def __init__(self, rules: ExecRules) -> None:
        self.rules = rules
        self.counts: dict[str, float] = dict.fromkeys(EXECUTION_COUNT_KEYS, 0.0)
        self.events: list[tuple] = []
        self.notes: list[tuple[float, str | None]] = []  # 与成交明细逐行对齐：(请求的数量变动, 执行标记)；回测器直接入账的成交记 (NaN, None)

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
        self.counts["rejected_notional"] += notional_of(qty, leg["price"])

    def fill_hour(
        self, i: int, now: Any, orders: Sequence[tuple[int, Any]], positions: Mapping[int, Any], equity_dec: float, fee_rate: float, *,
        symbol_of: Callable[[int], str], open_of: Callable[[int], float], mark_of: Callable[[int], float], validation_price: Callable[[int], float],
        book: Callable[..., None], flows: list[float],
    ) -> int:
        """这一小时可成交的指令（``orders`` = ``[(合约, _Order)]``，缺线的已剔除；同一合约只保留最后一版指令，与回测器的挂单字典同一
        语义）：先只减仓、再新增风险，最后成交之后复核。成交经 ``book(pos, 合约, 动作, 价格, 成交后数量, 费率, 计价口径, 权重, flows)``
        回调入账；``mark_of`` 给出持仓在开盘价 / 缺线时最后有效价上的标记价。返回这一小时入账的成交笔数。"""
        rules = self.rules
        reduce_legs, new_legs = [], []
        for j, order in sorted({j: order for j, order in orders}.items()):
            price, current = open_of(j), positions[j].qty
            target = order.target_notional / price  # 连续数量下的目标持仓
            if abs((target - current) * price) <= NOTIONAL_EPS:  # 目标与现状无差的指令不产生成交（与连续路径同一阈值）
                continue
            reduce_qty, new_qty = split_order(current, target)
            self.counts["n_exec_orders"] += 1
            leg = dict(j=j, order=order, symbol=symbol_of(j), price=price, current=current, target=target, validation=validation_price(j))
            if reduce_qty != 0.0:  # 只减仓：离零取整但不超过持仓（残仓保持对齐、只会多减不会少减）；反手的平旧部分随开新一起处理
                leg["close_qty"] = math.copysign(min(abs(round_step(reduce_qty, rules.qty_step, toward_zero=False)), abs(current)), reduce_qty)
                leg["close_req"] = reduce_qty
            if new_qty != 0.0:  # 新增风险：向零取整（反手的开新部分同样），单测里可以只成交一部分
                rounded = round_step(new_qty, rules.qty_step, toward_zero=True)
                if rules.partial < 1.0:
                    rounded = round_step(rounded * rules.partial, rules.qty_step, toward_zero=True)
                leg["qty"], leg["req"] = rounded, new_qty
            (new_legs if "qty" in leg else reduce_legs).append(leg)
        self.counts["n_exec_legs"] += len(reduce_legs) + len(new_legs)
        fills = 0
        for leg in reduce_legs:
            fills += self._fill_reduce(i, now, leg, positions, book, fee_rate, flows)
        opened = []
        for leg in new_legs:  # 新增风险逐腿裁决：步长 / 最小名义 / 保证金，再看只减仓之后账户是否已经超限
            j = leg["j"]
            if "close_qty" in leg and rules.min_notional_strict and notional_of(leg["close_qty"], leg["validation"]) < rules.min_notional:
                self._reject(i, now, leg, LEG_REDUCE, REASON_MIN_NOTIONAL_REDUCE, leg["close_qty"])  # 不豁免时反手的平旧部分下不了单：整张反手作废
                continue
            admitted = self._admit_new(i, now, leg, positions, equity_dec)
            if admitted and self._worsens(leg, positions, equity_dec, mark_of):  # 账户已超限而这一腿会加重超限：阻止这一小时的新增风险并记录原因
                self._event(i, now, leg, LEG_NEW, ACTION_BLOCKED, REASON_POST_FILL, leg["qty"], 0.0)
                self.counts["n_post_fill_blocked"] += 1
                self.counts["rejected_notional"] += notional_of(leg["qty"], leg["price"])
                admitted = False
            if not admitted and "close_qty" in leg:  # 反手的新腿下不了单：平旧部分照常成交（先减风险）
                fills += self._close_only(i, now, leg, positions, book, fee_rate, flows)
                continue
            if admitted:
                fills += self._fill_new(i, now, leg, positions, book, fee_rate, flows)
                opened.append(leg)
        return fills + self._review_after_fills(i, now, opened, positions, equity_dec, mark_of, book, fee_rate, flows)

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
            return False
        self.counts["rounded_notional_lost"] += notional_of(leg["req"] - leg["qty"], leg["price"])
        request = notional_of(leg["qty"], leg["validation"])
        drift = (request < rules.min_notional) != (notional_of(leg["qty"], leg["price"]) < rules.min_notional)
        self.counts["n_drift_differs"] += int(drift)
        if request < rules.min_notional:
            self._reject(i, now, leg, LEG_NEW, REASON_MIN_NOTIONAL, leg["qty"], drift=drift)
            return False
        if rules.margin_rate is not None:
            used = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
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
        if rules.min_notional_strict and notional_of(leg["close_qty"], leg["validation"]) < rules.min_notional:
            self._reject(i, now, leg, LEG_REDUCE, REASON_MIN_NOTIONAL_REDUCE, leg["close_qty"])
            return 0
        after = positions[j].qty + leg["close_qty"]
        book(positions[j], j, leg["order"].kind, leg["price"], leg["target"] if leg["close_qty"] == leg["close_req"] else after, fee_rate, "open", leg["order"].weight, flows)
        self.notes.append((leg["close_req"], None))
        return 1

    def _close_only(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float]) -> int:
        """反手的新腿下不了单：只成交平旧部分（只减仓，``reduce_exempt`` 下不受最小名义约束；不豁免时整张反手已在之前作废）。"""
        j = leg["j"]
        book(positions[j], j, EXIT_FLIP, leg["price"], 0.0, fee_rate, "open", leg["order"].weight, flows)
        self.notes.append((leg["close_req"], None))
        return 1

    def _fill_new(self, i: int, now: Any, leg: dict[str, Any], positions: Mapping[int, Any], book: Callable[..., None], fee_rate: float, flows: list[float]) -> int:
        """新增风险的一腿入账：反手（平旧 + 开新都成立）仍记一笔 ``reverse``，目标与连续数量账本相同。"""
        j, current = leg["j"], positions[leg["j"]].qty
        after = leg["target"] if leg["qty"] == leg["req"] else current + leg["qty"] + leg.get("close_qty", 0.0)
        book(positions[j], j, leg["order"].kind, leg["price"], after, fee_rate, "open", leg["order"].weight, flows)
        self.notes.append((leg["req"] + leg.get("close_req", 0.0), None))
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
                cut = min(abs(round_step(math.copysign(share / leg["price"], left[id(leg)]), rules.qty_step, toward_zero=False)), abs(left[id(leg)]))
                if cut <= 0.0:
                    continue
                if rules.min_notional_strict and notional_of(cut, leg["validation"]) < rules.min_notional:
                    below.append(leg)
                    continue
                cut_qty = math.copysign(cut, -left[id(leg)])
                j = leg["j"]
                book(positions[j], j, RISK_REDUCE, leg["price"], positions[j].qty + cut_qty, fee_rate, "open", 0.0, flows)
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
