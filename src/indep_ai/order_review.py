"""【独立 AI 线 · 阶段十八 P0】订单复核（``trading.order_risk_review``，默认关闭；docs/PHASE18_REGISTER.md 第 2 节）。

问题
----
:func:`src.indep_ai.backtester._phase10_decision` 先缩放组合目标，再逐币决定是否发单；汇总里的 ``max_net_exposure`` 读的是缩放后的
**目标**净敞口。一个减仓动作落在 3 个百分点的防抖死区内被取消（旧死区：状态机 ``hold``；阶段十七缩放后死区：``resize`` 被抑制），
持仓原样保留，同一决策点的新开仓却按原目标成交——「真实保留仓位 + 有效订单」这个组合可以突破净敞口上限 / 总名义上限
（合成反例见仓库根目录的 ``phase17_exposure_repro.py``）。

规则（任务书事前登记，零参数）
------------------------------
决策时点、决策权益为分母、决策价（保留仓位按最后有效收盘价，订单按目标名义）上，对**最后一版有效订单**做一次复核：

1. **受保护的动作一律保留**：退池、信号平仓 / 降级平仓 / 不反手平仓（有效权重 0）与同向减仓；
2. **新增风险** = 空仓开仓、反手的新腿、同向加仓的增量（本次新发的指令与顺延未成交的旧单都算）。超限时先等比压缩**会加重违规的新增**，
   可以压到 0：净敞口超限只压重侧那一半，反手的新腿压到 0 即降级为只平旧仓；总名义超限压全部新增。不靠扩大反向一侧的新增去
   抵消违规（反向一侧的新增原样保留、照常计入净额与总名义）；
3. 压完仍超限：允许必要的风险减仓**穿过死区**——只动这一小时可以成交（价格可用）的仓位，按权重等比减到恰好达标，成交动作记
   ``risk_reduce``，手续费单独标记；
4. **冻结仓位**（当前缺线、这一小时成交不了）不动：它挂着的指令照旧排队（受保护），但这一小时成交不了，所以复核按「现在的保留仓位」
   与「指令成交后」两者里更重的那个计入敞口——平仓 / 减仓单按保留仓位计，同向加仓与反手的新腿按目标计。只靠可成交的仓位减不到上限
   以内即无解：不再新增任何会加重违规的风险、也不做部分减仓，记下原因；恢复可交易后的下一个决策点复核会再次看到超限并优先处置。

价格可用、原仓合规且存在可行解时，复核之后的有效订单组合满足 ``|净敞口| <= net_exposure_cap``、``总名义 <= max_gross_leverage``
（容差 :data:`REVIEW_TOL`）；成交之后的价格跳动、费用分母变化、延迟成交与缺线不回填到事前决策。本模块只有纯函数，不读面板、不读时钟，
由 :func:`src.indep_ai.backtester._phase10_decision` 在开关打开时调用；开关关闭时调用方根本不经过这里。
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

REVIEW_TOL = 1e-12  # 有效订单组合的数值容差（任务书放行条件）
DUST = 1e-15  # 被减到这个幅度以下的仓位记成精确的 0（名义不到 1e-12 的指令不会成交，留着残渣只会让真实仓位与复核结论不一致）
RISK_REDUCE = "risk_reduce"  # 穿过死区的必要风险减仓（成交明细的 kind；手续费单独标记）
COMPRESSED, CUT, FORCED, FROZEN = "compressed", "cut", "forced_reduce", "frozen"  # 复核标记
ORDER_REVIEW_RULE = (
    "账户级约束之后对最后一版有效订单做一次复核（决策价、决策权益）：平仓 / 退池 / 同向减仓一律保留；超限时先等比压缩会加重违规的新增"
    "（开仓、反手的新腿、同向加仓的增量，含顺延未成交的旧单；净敞口只压重侧，反手可降级为只平旧仓），仍不够才让可成交的仓位穿过死区做必要减仓"
    "（risk_reduce，费用单独标记）；缺线的冻结仓位不动，无解时只禁止加重风险并记录原因"
)
REVIEW_COUNT_KEYS: tuple[str, ...] = (
    "n_review_compressed", "n_review_cut", "n_review_forced", "n_review_frozen", "n_risk_reduce",
)


@dataclass(frozen=True)
class ReviewItem:
    """一个合约复核后的结论：最终指令（``label`` 为 None = 不发新指令）及其目标权重、它在有效订单组合里的权重、复核标记；
    ``carried`` 表示有效订单是不必改写的顺延旧单（调用方原样留着），``cancel`` 表示要撤销它。"""

    label: str | None
    weight: float
    effective: float
    note: str | None = None
    carried: bool = False
    cancel: bool = False


def exposure_of(weights: Mapping[int, float]) -> tuple[float, float]:
    """``(总名义, 净敞口)``。"""
    return math.fsum(abs(value) for value in weights.values()), math.fsum(weights.values())


def effective_before_review(
    plan: Mapping[int, tuple[str, float]], carry: Mapping[int, tuple[str, float]], retained: Mapping[int, float], frozen: Collection[int],
    exit_kinds: tuple[str, ...],
) -> dict[int, float]:
    """复核之前的有效订单组合（旧路径这一小时的真实组合，决策价上）：没有指令的合约按真实保留权重，有指令的按指令的目标；
    缺线的冻结合约这一小时成交不了——平仓 / 减仓单按保留仓位计，同向加仓与反手的新腿按目标计（两者里更重的那个）。
    ``retained`` 至少覆盖 ``plan`` 与 ``carry`` 的键。"""
    out: dict[int, float] = {}
    for j, held in retained.items():
        order = plan.get(j) or carry.get(j)
        if order is None:
            out[j] = held
        elif j not in frozen:
            out[j] = order[1]
        elif order[0] in exit_kinds or (held * order[1] >= 0.0 and abs(order[1]) <= abs(held)):
            out[j] = held
        else:
            out[j] = order[1]
    return out


def review_orders(
    plan: Mapping[int, tuple[str, float]], *, retained: Mapping[int, float], pending: Mapping[int, tuple[str, float]],
    frozen: Collection[int], net_cap: float | None, gross_cap: float, exit_kinds: tuple[str, ...], exit_label: str,
    risk_reduce: str = RISK_REDUCE, tol: float = REVIEW_TOL, conservative: bool = False, bases: Mapping[int, float] | None = None,
) -> tuple[dict[int, ReviewItem], dict[str, Any]]:
    """对一个决策点的最后一版订单做复核，返回 ``({合约: 复核结论}, 诊断)``。

    Args:
        plan: 状态机与账户级约束之后**这次要发**的指令 ``{合约: (动作, 目标权重)}``（还没有写进挂单表）。
        retained: 全部有关合约的真实保留权重 ``qty × 最后有效价 / 决策权益``（空仓为 0；至少覆盖 ``plan`` 与 ``pending`` 的键）。
        pending: 这次没有新指令、仍然有效的顺延旧单 ``{合约: (动作, 此刻的有效权重 = 目标名义 / 决策权益)}``。
        frozen: 这一小时成交不了的合约（当前缺线）：指令照旧排队；敞口取「现在的保留仓位」与「指令成交后」里更重的那个
            （平仓 / 减仓单按保留仓位计，同向加仓与反手的新腿按目标计）。
        net_cap / gross_cap: 净敞口上限（None = 没有这道约束）与总名义上限。
        exit_kinds: 有效权重为 0 的平仓类动作（受保护）。``exit_label``: 反手的新腿被压到 0 时的动作（只平旧仓）。
        bases: 阶段二十二 B 路径（六时点组合账户）给出的逐合约**受保护基线**——这道指令成交后合约上一定还保留的合并权重
            （其余子策略的保留仓位 + 自己不退出的旧仓位）。给出时平仓 / 同向减仓成交后的有效权重是基线而不是 0，其余指令只压
            「目标 − 基线」这一段新增（反手的新腿压到 0 即降级为只平旧仓、落在基线上）；缺省 None = 按动作自行推断（A 的口径，逐位不变）。
            诊断里另带 ``forced``：必要减仓的统一缩放系数与各可减仓合约缩放之前的有效权重。

    诊断里有复核前后的 ``(总名义, 净敞口)``、冻结仓位自己的合计、各类计数与无解原因；没有冻结仓位却仍超限说明算法有错，直接报错。
    """
    if conservative:  # 阶段十九 P0：保守订单复核（不读当小时有效性；最坏上 / 下侧与总名义最坏情形）
        return _review_orders_conservative(
            plan, retained=retained, pending=pending, net_cap=net_cap, gross_cap=gross_cap, exit_kinds=exit_kinds,
            exit_label=exit_label, risk_reduce=risk_reduce, tol=tol, bases=bases,
        )
    every = sorted(set(retained) | set(plan) | set(pending))
    frozen = set(frozen)
    kind_of: dict[int, str] = {}
    target: dict[int, float] = {}
    effect: dict[int, float] = {}
    kept: dict[int, float] = {}  # 新增类指令里受保护部分的幅度（空仓开仓 / 反手的新腿为 0，同向加仓为保留仓位的幅度）
    sign: dict[int, float] = {}
    factor: dict[int, float] = {}  # 新增部分的压缩系数（1 = 未压缩）；只有带新增风险的指令在这里
    whole: set[int] = set()  # 反手的新腿：压到 0 时降级为只平旧仓
    base_of: dict[int, float] = {}  # bases 给出时逐合约带符号的受保护基线；新增 = 目标 − 基线（带符号）
    add_of: dict[int, float] = {}
    for j in every:
        held = retained.get(j, 0.0)
        if j in plan:
            kind, weight = plan[j]
        elif j in pending:
            kind, weight = pending[j]
        else:
            effect[j] = held
            continue
        kind_of[j], target[j] = kind, weight
        if bases is not None and j in bases:  # 调用方给定受保护基线：平仓 / 同向减仓之后合约上剩下基线，其余只压「目标 − 基线」这一段
            base = float(bases[j])
            if kind in exit_kinds or weight - base == 0.0:
                effect[j] = held if j in frozen else base  # 冻结：平仓单排队，仓位这一小时还在
                continue
            base_of[j], add_of[j] = base, weight - base
            sign[j] = 1.0 if add_of[j] > 0.0 else -1.0  # 新增加重哪一侧由新增自己的方向定
            factor[j] = 1.0
            if kind == "reverse":
                whole.add(j)
            # 冻结合约这一小时成交不了：指令成交后合并仓位更重就按目标计，否则按保留仓位计
            effect[j] = weight if j not in frozen or abs(weight) >= abs(held) else held
            continue
        if kind in exit_kinds:
            effect[j] = held if j in frozen else 0.0  # 冻结：平仓单排队，仓位这一小时还在
            continue
        sign[j] = 1.0 if weight > 0.0 else -1.0
        if held == 0.0 or held * weight < 0.0:  # 空仓开仓 / 反手的新腿：全部名义都是新增风险
            kept[j], factor[j], effect[j] = 0.0, 1.0, weight
            if held != 0.0:
                whole.add(j)
        else:  # 同向调仓：只有超出保留仓位的部分是新增风险，减仓与保留部分受保护
            kept[j] = abs(held)
            if abs(weight) > abs(held):
                factor[j] = 1.0
            # 冻结合约这一小时成交不了：加仓单按目标计（成交后只会更重），减仓单按保留仓位计
            effect[j] = weight if abs(weight) > abs(held) or j not in frozen else held
    before_gross, before_net = exposure_of(effect)  # 复核前 = 旧路径这一小时的真实组合

    def breach() -> tuple[float, float]:
        """残余超限 ``(净敞口, 总名义)``（不超限记 0）。"""
        gross, net = exposure_of(effect)
        return (max(0.0, abs(net) - net_cap) if net_cap is not None else 0.0), max(0.0, gross - gross_cap)

    def heavy_side() -> float:
        return 1.0 if math.fsum(effect.values()) > 0.0 else -1.0

    def squeeze(candidates: list[int], over: float) -> None:
        """把 ``candidates`` 的新增部分等比压掉 ``over``（压到 0 为止）。"""
        room = math.fsum(
            factor[j] * abs(add_of[j]) if j in base_of else factor[j] * (abs(target[j]) - kept[j]) for j in candidates
        )
        if room > 0.0:
            share = max(0.0, 1.0 - over / room)
            for j in candidates:
                factor[j] *= share
                effect[j] = (
                    base_of[j] + factor[j] * add_of[j] if j in base_of
                    else sign[j] * (kept[j] + factor[j] * (abs(target[j]) - kept[j]))
                )

    net_over, gross_over = breach()
    if net_over > tol:
        squeeze([j for j in factor if sign[j] == heavy_side()], net_over)
    net_over, gross_over = breach()
    if gross_over > tol:
        squeeze(list(factor), gross_over)

    forced: dict[int, float] = {}

    def force(candidates: list[int], over: float) -> bool:
        """让可成交的仓位按权重等比减掉 ``over``（穿过死区的必要减仓）；可减的仓位不够即无解，返回 False 且一笔都不减。"""
        room = math.fsum(abs(effect[j]) for j in candidates)
        if room < over - tol:
            return False
        share = min(1.0, over / room)
        for j in candidates:
            cut = abs(effect[j]) * share
            rest = abs(effect[j]) - cut
            forced[j] = forced.get(j, 0.0) + cut
            effect[j] = 0.0 if rest < DUST else math.copysign(rest, effect[j])
        return True

    reasons: list[str] = []
    before_force = dict(effect) if bases is not None else None  # bases 给出时：必要减仓之前各合约的有效权重（调用方拆回各子指令用）
    for _ in range(2):  # 先净敞口、后总名义；减仓同时改变两者，所以过两遍
        net_over, _ = breach()
        if net_over > tol and "net" not in reasons:
            side = heavy_side()
            if not force([j for j in every if j not in frozen and effect[j] * side > 0.0], net_over):
                reasons.append("net")
        if breach()[1] > tol and "gross" not in reasons:
            if not force([j for j in every if j not in frozen and effect[j] != 0.0], breach()[1]):
                reasons.append("gross")
    net_over, gross_over = breach()
    if (net_over > tol or gross_over > tol) and not reasons:  # 没有冻结仓位却仍超限：算法错误，不能静默放行
        raise RuntimeError(f"订单复核之后仍超限（净 {net_over:.3e}、总 {gross_over:.3e}）且没有冻结仓位：{effect}")
    frozen_gross, frozen_net = exposure_of({j: effect[j] for j in frozen if j in effect})

    items: dict[int, ReviewItem] = {}
    counts = dict.fromkeys(REVIEW_COUNT_KEYS, 0)
    for j in every:
        label: str | None = kind_of.get(j)
        # 冻结合约挂着的指令仍是原目标（仓位这一小时没变）；其余指令的目标就是它在有效订单组合里的权重
        weight, note = (target[j] if j in frozen and j not in factor and j in target else effect[j]), None
        if j in factor and factor[j] < 1.0:
            if factor[j] <= 0.0:
                counts["n_review_cut"] += 1
                note = CUT
                if j in whole:
                    label, weight = exit_label, base_of.get(j, 0.0)
                else:
                    label = None
            else:
                counts["n_review_compressed"] += 1
                note = COMPRESSED
        if forced.get(j, 0.0) > 0.0 and (label is None or j not in factor or abs(effect[j]) < (abs(base_of[j]) if j in base_of else kept[j])):
            label, note = risk_reduce, FORCED  # 减到了保留仓位本身：穿过死区的必要减仓
            counts["n_review_forced"] += 1
            counts["n_risk_reduce"] += 1
        unchanged = j in pending and j not in forced and (j not in factor or factor[j] == 1.0)
        items[j] = ReviewItem(label, weight, effect[j], note, carried=unchanged, cancel=label is None and j in pending and not unchanged)
    counts["n_review_frozen"] = int(bool(reasons))
    after_gross, after_net = exposure_of(effect)
    split = {} if before_force is None or not forced else {"forced": {"before": {j: before_force[j] for j in sorted(forced)}}}
    return items, {
        "net_cap": net_cap, "gross_cap": gross_cap, "tol": tol,
        "before": {"net": before_net, "gross": before_gross}, "after": {"net": after_net, "gross": after_gross},
        "frozen": {"net": frozen_net, "gross": frozen_gross, "n": len(frozen)},
        "infeasible": bool(reasons), "reasons": reasons, "note": FROZEN if reasons else None, **counts, **split,
    }


# ======================================================================================
# 阶段十九 P0：保守订单复核（trading.order_review_conservative，默认关闭）
# ======================================================================================
ORDER_REVIEW_CONSERVATIVE_RULE = (
    "保守订单复核（trading.order_review_conservative）：冻结判定不读当小时 dense.valid，委托只由决策时点已知状态与盘前信息生成；"
    "未确认订单不释放额度——净敞口最坏上侧 N⁺ = Σr + Σ_{d>0} d、最坏下侧 N⁻ = Σr + Σ_{d<0} d（d = t − r），总名义最坏 "
    "G = Σ|r| + Σ max(0, |t| − |r|) 按新增腿 m（反手拆成旧仓退出 p + 新方向建仓 m）计；超限时只压缩会加重违规的新增腿："
    "净敞口只压重侧、总名义按全部新增腿等比压（同向加仓只压增量、反手拆成旧仓退出 + 新方向建仓），退池 / 平仓 / 同向减仓 / 反手旧仓退出受保护；"
    "压缩新增到 0 仍超限时对可减仓合约（非受保护平仓、非反手）按权重等比做必要减仓（risk_reduce，费用单独标记），"
    "仍无可行解记 infeasible 并禁止加重违规的新增"
)
SCENARIO_KEYS: tuple[str, ...] = ("long_only", "short_only", "all_filled", "pending_restore")


@dataclass
class _ConservativeOrder:
    """保守复核里一个合约的订单：``retained`` 保留权重 r、``target`` 原目标 t、``kind`` 指令动作（无指令为 None）、
    ``base`` / ``add`` 是压缩参数化 ``t(λ) = base + λ·add``（受保护动作 add = 0）、``lam`` 压缩系数。"""

    retained: float
    kind: str | None
    target: float
    base: float
    add: float
    lam: float = 1.0
    exit_order: bool = False
    reverse_order: bool = False
    add_order: bool = False
    carry: bool = False

    @property
    def is_add(self) -> bool:
        return self.add_order

    @property
    def is_reverse(self) -> bool:
        return self.reverse_order

    def weight(self) -> float:
        value = self.base + self.lam * self.add
        return 0.0 if abs(value) < DUST else value

    def addition(self) -> float:
        """新增腿幅度 m（未压缩时）：同向加仓为 |t| − |r|，空仓开仓与反手新腿为 |t|，受保护动作为 0。"""
        return self.lam * abs(self.add) if self.add_order else 0.0


def _worst_case(states: Mapping[int, _ConservativeOrder], *, shifts: Mapping[int, tuple[float, float]] | None = None) -> tuple[float, float, float]:
    """保守最坏情形 ``(N⁺, N⁻, G)``（docs/PHASE19_REGISTER.md 2.2）。

    ``shifts``（必要减仓求根用）给出若干合约的 ``(r, t)`` 替换（保留权重与有效目标同时缩放）；其余合约取 ``item.retained`` 与
    ``item.weight()``。N⁺ / N⁻ 是任意订单子集独立成交的最坏净额，G 是「新增腿全成交、减仓腿都不成交」的总名义最坏。
    """
    r_sum = up = down = 0.0
    baseline = additions = 0.0
    for j, item in states.items():
        if shifts is not None and j in shifts:
            retained, target = shifts[j]
        else:
            retained = item.retained
            value = item.base + item.lam * item.add  # 阶段三十一-B：item.weight() 内联（同一算式，省掉每次 worst() 里的方法调用）
            target = 0.0 if -DUST < value < DUST else value
        r_sum += retained
        baseline += abs(retained)
        delta = target - retained
        if delta > 0.0:
            up += delta
        elif delta < 0.0:
            down += delta
        additions += max(0.0, abs(target) - abs(retained))
    return r_sum + up, r_sum + down, baseline + additions


def _over(net_plus: float, net_minus: float, gross: float, net_cap: float | None, gross_cap: float, tol: float = REVIEW_TOL) -> tuple[float, float, float]:
    """``(净敞口超限幅度, 总名义超限幅度, 两者较大)``（不超限记 0）。"""
    if net_cap is None:
        net_over = 0.0
    else:
        net_over = max(abs(net_plus), abs(net_minus)) - net_cap
        if net_over <= tol:
            net_over = 0.0
    gross_over = gross - gross_cap
    if gross_over <= tol:
        gross_over = 0.0
    return net_over, gross_over, max(net_over, gross_over)


def _review_orders_conservative(
    plan: Mapping[int, tuple[str, float]], *, retained: Mapping[int, float], pending: Mapping[int, tuple[str, float]],
    net_cap: float | None, gross_cap: float, exit_kinds: tuple[str, ...], exit_label: str,
    risk_reduce: str = RISK_REDUCE, tol: float = REVIEW_TOL, bases: Mapping[int, float] | None = None,
) -> tuple[dict[int, ReviewItem], dict[str, Any]]:
    every = sorted(set(retained) | set(plan) | set(pending))
    states: dict[int, _ConservativeOrder] = {}
    for j in every:
        held = float(retained.get(j, 0.0))
        if j in plan:
            kind, target = plan[j]
            carry = False
        elif j in pending:
            kind, target = pending[j]
            carry = True
        else:
            states[j] = _ConservativeOrder(retained=held, kind=None, target=held, base=held, add=0.0)
            continue
        target = float(target)
        state = _ConservativeOrder(retained=held, kind=kind, target=target, base=target, add=0.0, carry=carry)
        if bases is not None and j in bases:  # 阶段二十二 B：调用方给定受保护基线——只压「目标 − 基线」这一段新增，基线本身不动
            state.base = float(bases[j])
            state.add = target - state.base
            if kind in exit_kinds:
                state.exit_order = True  # 平仓之后合约上剩下的就是基线（其余子策略的仓位）
            elif kind == "reverse":
                state.reverse_order = True  # 旧仓退出受保护，新腿从基线起算、可压
                state.add_order = abs(state.add) > DUST
            elif abs(state.add) > DUST:
                state.add_order = True
            else:
                state.exit_order = True  # 同向减仓 / 维持：受保护
        elif kind in exit_kinds:  # 受保护平仓 / 退池 / 不反手平仓：目标 0，不压缩
            state.exit_order, state.base = True, 0.0
        elif kind == "reverse" or (held != 0.0 and held * target < 0.0):  # 反手：旧仓退出 + 新方向建仓（新腿可压）
            state.reverse_order, state.base, state.add = True, 0.0, target
            state.add_order = abs(target) > DUST
        elif abs(held) == 0.0:  # 空仓开仓：全部是新增腿
            state.base, state.add = 0.0, target
            state.add_order = abs(target) > DUST
        elif abs(target) > abs(held):  # 同向加仓：保留部分受保护，只压增量
            state.base, state.add = held, target - held
            state.add_order = True
        else:  # 同向减仓 / 维持：受保护
            state.base = target
        states[j] = state

    def worst(shifts: Mapping[int, tuple[float, float]] | None = None) -> tuple[float, float, float]:
        return _worst_case(states, shifts=shifts)

    def over(n_plus: float, n_minus: float, gross: float) -> tuple[float, float, float]:
        if net_cap is None:
            net_over = 0.0
        else:
            net_over = max(abs(n_plus), abs(n_minus)) - net_cap
        return net_over, max(0.0, gross - gross_cap), max(0.0, net_over)

    def compress_side(sign: float, excess: float) -> None:
        """压该侧的新增腿（``add·sign > 0``）：按总新增幅度等比缩，令最坏净额减少 ``excess``（压到 0 为止）。"""
        pool = [leg for leg in states.values() if leg.add_order and leg.add * sign > 0.0 and leg.lam > 0.0]
        room = math.fsum(abs(leg.add) * leg.lam for leg in pool)
        if room <= 0.0 or excess <= 0.0:
            return
        factor = max(0.0, 1.0 - excess / room)
        for leg in pool:
            leg.lam *= factor
        # 浮点边界：严格压到上限以内（不留 cap + tol 的余量，场景复核读取的是严格上限）
        for _ in range(20):
            p_, m_, g_ = worst()
            value = p_ if sign > 0.0 else m_
            cap = net_cap
            over_ = abs(value) - cap if cap is not None else 0.0
            if over_ <= 0.0:
                break
            left = math.fsum(abs(leg.add) * leg.lam for leg in pool)
            if left <= 0.0:
                break
            scale = max(0.0, 1.0 - over_ / left)
            for leg in pool:
                leg.lam *= scale

    def compress_gross() -> None:
        """把全部新增腿按同一系数压到 ``G ≤ gross_cap``（G 随系数单调不增，二分）；全压到 0 仍超限则置 0。"""
        if gross_cap is None:
            return
        low, high = 0.0, 1.0
        current = {j: leg.lam for j, leg in states.items() if leg.add_order}
        if not current:
            return

        def set_scale(scale: float) -> None:
            for j, leg in states.items():
                if j in current:
                    leg.lam = current[j] * scale

        set_scale(0.0)
        if worst()[2] > gross_cap:
            return  # 全部新增压到 0 仍超限：保持压到 0
        set_scale(1.0)
        if worst()[2] <= gross_cap:
            return
        for _ in range(200):
            mid = (low + high) / 2.0
            if mid == low or mid == high:  # 阶段三十一-B：区间端点已相邻、中点不再移动，之后的迭代不再改变 low（逐位等价的提前退出）
                break
            set_scale(mid)
            if worst()[2] <= gross_cap:
                low = mid
            else:
                high = mid
        set_scale(low)
        # 浮点尾差：若仍微幅超过，往下压到严格不超
        for _ in range(10):
            if worst()[2] <= gross_cap:
                break
            low = max(0.0, low - 1e-15)
            set_scale(low)

    # 1) 净敞口：反复只压当前更重（绝对值更大且超限）一侧的新增腿；2) 总名义：等比压全部新增腿
    for _ in range(4):
        n_plus, n_minus, gross = worst()
        net_over, _, _ = over(n_plus, n_minus, gross)
        if net_over <= tol:
            break
        if abs(n_plus) >= abs(n_minus):
            compress_side(+1.0, abs(n_plus) - net_cap if net_cap is not None else 0.0)
        else:
            compress_side(-1.0, abs(n_minus) - net_cap if net_cap is not None else 0.0)
    n_plus, n_minus, gross = worst()
    if gross > gross_cap + tol:
        compress_gross()
    # 压缩总名义之后净敞口可能又回到超限：再压一次更重侧的新增（压到 0 为止）
    for _ in range(4):
        n_plus, n_minus, gross = worst()
        net_over, _, _ = over(n_plus, n_minus, gross)
        if net_over <= tol:
            break
        if abs(n_plus) >= abs(n_minus):
            compress_side(+1.0, abs(n_plus) - net_cap if net_cap is not None else 0.0)
        else:
            compress_side(-1.0, abs(n_minus) - net_cap if net_cap is not None else 0.0)

    # 3) 压缩加重违规的新增到 0 仍超限 → 对可减仓合约（有保留仓位、非受保护平仓、非反手）按权重等比必要减仓
    n_plus, n_minus, gross = worst()
    net_over, gross_over, max_over = over(n_plus, n_minus, gross)
    forced_scale: float | None = None
    infeasible = False
    if max_over > tol:
        # 禁止加重违规的新增：最大侧超限则该侧新增清零；总名义超限则全部新增清零
        if net_over > tol:
            if abs(n_plus) >= abs(n_minus):
                for leg in states.values():
                    if leg.add_order and leg.add > 0.0:
                        leg.lam = 0.0
            else:
                for leg in states.values():
                    if leg.add_order and leg.add < 0.0:
                        leg.lam = 0.0
        if gross > gross_cap + tol:
            for leg in states.values():
                if leg.add_order:
                    leg.lam = 0.0
        n_plus, n_minus, gross = worst()
        net_over, gross_over, max_over = over(n_plus, n_minus, gross)
        if max_over > tol:
            # 可减仓合约：有保留仓位且不是受保护平仓 / 反手；bases 给出时受保护平仓之后合约上剩下的基线（其余子策略的仓位）同样可减——
            # 它是账户级的必要减仓。A 的平仓基线为 0，不进候选，逐位不变
            candidates = [
                j for j, leg in states.items()
                if (abs(leg.retained) > DUST and not leg.exit_order and not leg.reverse_order) or (leg.exit_order and abs(leg.base) > DUST)
            ]

            def scaled(s: float) -> dict[int, tuple[float, float]]:
                return {
                    j: (s * states[j].base, s * states[j].base) if states[j].exit_order else (s * states[j].retained, s * states[j].weight())
                    for j in candidates
                }

            def feasible(s: float) -> bool:
                p_, m_, g_ = worst(scaled(s))
                net_ok = net_cap is None or max(abs(p_), abs(m_)) <= net_cap
                return net_ok and g_ <= gross_cap

            # 可减仓合约按同一系数 s ∈ [0, 1] 等比缩：N⁺(s)、N⁻(s)、G(s) 都是 s 的仿射函数（受保护平仓 / 反手旧仓退出不缩），
            # 所以可行域是若干线性不等式交出的闭区间；取区间内最大的 s（减得最少），不是从 0 往上找（s=0 是「可减仓全减光」，
            # 此时保留下来的只有受保护动作，可能反过来让另一侧超限——可行解在区间内部）。
            p0, m0, g0 = worst(scaled(0.0))
            p1, m1, g1 = worst(scaled(1.0))
            low, high, ok = 0.0, 1.0, True

            def add_upper(a: float, b: float, bound: float) -> None:
                nonlocal low, high, ok
                c = bound - b  # a·s + b ≤ bound
                if abs(a) <= 1e-15:
                    if c < -tol:
                        ok = False
                    return
                if a > 0.0:
                    high = min(high, c / a)
                else:
                    low = max(low, c / a)

            constraints: list[tuple[float, float, float]] = [(g1 - g0, g0, gross_cap)]
            if net_cap is not None:
                constraints += [
                    (p1 - p0, p0, net_cap), (-(p1 - p0), -p0, net_cap),
                    (m1 - m0, m0, net_cap), (-(m1 - m0), -m0, net_cap),
                ]
            for a, b, bound in constraints:
                add_upper(a, b, bound)
            # 区间端点求解析解时也用严格上限；浮点尾差交给下面的可行点回退
            low, high = max(low, 0.0), min(high, 1.0)
            if candidates and ok and low <= high + tol:
                chosen = high
                if not feasible(chosen):  # 浮点尾差：在可行区间内往下微调
                    lo_f, hi_f = low, high
                    chosen = low if feasible(low) else None
                    if chosen is None:
                        for _ in range(200):
                            mid = (lo_f + hi_f) / 2.0
                            if mid == lo_f or mid == hi_f:  # 阶段三十一-B：中点不再移动，之后的迭代不再改变 chosen（逐位等价的提前退出）
                                break
                            if feasible(mid):
                                chosen, lo_f = mid, mid
                            else:
                                hi_f = mid
                    else:
                        lo_f = low
                        for _ in range(200):
                            mid = (lo_f + hi_f) / 2.0
                            if mid == lo_f or mid == hi_f:  # 阶段三十一-B：中点不再移动，之后的迭代不再改变 chosen（逐位等价的提前退出）
                                break
                            if feasible(mid):
                                chosen, lo_f = mid, mid
                            else:
                                hi_f = mid
                if chosen is not None and chosen < 1.0 - tol:
                    forced_scale = max(0.0, chosen)
                elif chosen is None:
                    infeasible = True
            else:
                infeasible = True

    # 4) 逐合约结论
    shifts: dict[int, tuple[float, float]] | None = None
    if forced_scale is not None and forced_scale < 1.0:
        shifts = {}
    forced_info: dict[str, Any] | None = None
    if bases is not None and shifts is not None:  # 调用方拆回各子指令用：统一缩放系数与缩放之前各可减仓合约的有效权重
        forced_info = {"scale": forced_scale, "before": {j: states[j].weight() for j in candidates}}
    items: dict[int, ReviewItem] = {}
    counts = dict.fromkeys(REVIEW_COUNT_KEYS, 0)
    for j in every:
        leg = states[j]
        effective = leg.weight()
        if shifts is not None and (
            (abs(leg.retained) > DUST and not leg.exit_order and not leg.reverse_order) or (leg.exit_order and abs(leg.base) > DUST)
        ):
            floor = leg.base if leg.exit_order else effective  # 受保护平仓之后合约上剩下的是基线（其余子策略的仓位），账户级减仓只动它
            shifts[j] = (forced_scale * floor, forced_scale * floor) if leg.exit_order else (forced_scale * leg.retained, forced_scale * effective)
            reduced_target = forced_scale * floor
            if abs(reduced_target - floor) > tol:
                counts["n_review_forced"] += 1
                counts["n_risk_reduce"] += 1
                items[j] = ReviewItem(risk_reduce, reduced_target, reduced_target, FORCED, carried=False, cancel=False)
                continue
        if leg.kind is None:
            items[j] = ReviewItem(None, effective, effective, None)
            continue
        if leg.exit_order or not leg.is_add:
            items[j] = ReviewItem(leg.kind, effective, effective, None, carried=leg.carry)
            continue
        changed = abs(effective - leg.target) > tol
        if leg.is_reverse:
            if abs(effective - leg.base) <= DUST:  # 新腿压到 0：降级为只平旧仓，合约落在基线上（A 的基线为 0）
                counts["n_review_cut"] += 1
                items[j] = ReviewItem(exit_label, leg.base, leg.base, CUT, carried=False, cancel=leg.carry)
            else:
                if changed:
                    counts["n_review_compressed"] += 1
                items[j] = ReviewItem(leg.kind, effective, effective, COMPRESSED if changed else None, carried=leg.carry and not changed)
            continue
        # 同向加仓 / 空仓开仓：压到基线（= 保留仓位；空仓时 0）即 cut / 撤销
        if abs(effective - leg.base) <= DUST:
            counts["n_review_cut"] += 1
            if abs(leg.base) <= DUST:
                items[j] = ReviewItem(None, 0.0, 0.0, CUT, carried=False, cancel=leg.carry)
            else:
                items[j] = ReviewItem(leg.kind, effective, effective, CUT, carried=False, cancel=False)
        elif changed:
            counts["n_review_compressed"] += 1
            items[j] = ReviewItem(leg.kind, effective, effective, COMPRESSED, carried=False)
        else:
            items[j] = ReviewItem(leg.kind, effective, effective, None, carried=leg.carry)

    pre = effective_before_review(plan, pending, retained, (), exit_kinds)
    before_gross, before_net = exposure_of(pre)
    after_weights = {j: items[j].effective for j in every}
    after_gross, after_net = exposure_of(after_weights)
    final_plus, final_minus, final_gross = worst(shifts)
    final_net_over, final_gross_over, final_max = over(final_plus, final_minus, final_gross)
    reasons: list[str] = []
    if final_max > tol:
        if final_net_over > tol:
            reasons.append("net")
        if final_gross_over > tol:
            reasons.append("gross")
        if not reasons:
            reasons.append("net")
    if infeasible and not reasons:
        reasons.append("net")
    counts["n_review_frozen"] = int(bool(reasons))
    return items, {
        "net_cap": net_cap, "gross_cap": gross_cap, "tol": tol, "conservative": True,
        "before": {"net": before_net, "gross": before_gross}, "after": {"net": after_net, "gross": after_gross},
        "worst": {"net_plus": final_plus, "net_minus": final_minus, "gross": final_gross},
        "frozen": {"net": 0.0, "gross": 0.0, "n": 0},
        "infeasible": bool(reasons), "reasons": reasons, "note": FROZEN if reasons else None, **counts,
        **({"forced": forced_info} if forced_info is not None else {}),
    }


def review_orders_scenarios(
    items: Mapping[int, ReviewItem], retained: Mapping[int, float], *, net_cap: float | None, gross_cap: float,
    tol: float = REVIEW_TOL, pending: Collection[int] = (),
) -> dict[str, dict[str, float | int]]:
    """四个保守核算场景（docs/PHASE19_REGISTER.md 2.2）：用逐合约的复核结论 ``items`` 与保留权重 ``retained`` 重建各场景的有效权重，
    返回 ``{场景: {n_breach, net, gross, net_over, gross_over}}``。

    * ``long_only``：只有做多腿（有效目标权重 > 0）的订单确认成交，其余（空腿 / 平仓）未成交按保留仓位计；
    * ``short_only``：只有做空腿（有效目标权重 < 0）的订单确认成交，其余未成交按保留仓位计；
    * ``all_filled``：全部有效指令成交；
    * ``pending_restore``：顺延未成交的旧单（``pending``）在恢复交易后按目标成交，其余新指令未成交按保留仓位计。
    """
    pending_set = set(pending)
    every = sorted(set(retained) | set(items))
    targets = {j: (items[j].effective if j in items else retained.get(j, 0.0)) for j in every}

    def metrics(weights: Mapping[int, float]) -> dict[str, float | int]:
        gross, net = exposure_of(weights)
        net_over = max(0.0, abs(net) - net_cap) if net_cap is not None else 0.0
        gross_over = max(0.0, gross - gross_cap)
        return {"n_breach": int(net_over > tol or gross_over > tol), "net": net, "gross": gross, "net_over": net_over, "gross_over": gross_over}

    long_only = {j: (targets[j] if j in items and targets[j] > 0.0 else retained.get(j, 0.0)) for j in every}
    short_only = {j: (targets[j] if j in items and targets[j] < 0.0 else retained.get(j, 0.0)) for j in every}
    all_filled = dict(targets)
    pending_restore = {j: (targets[j] if j in pending_set else retained.get(j, 0.0)) for j in every}
    return {
        "long_only": metrics(long_only), "short_only": metrics(short_only),
        "all_filled": metrics(all_filled), "pending_restore": metrics(pending_restore),
    }


def scenario_audit(
    contracts: Collection[Mapping[str, Any]], *, net_cap: float | None, gross_cap: float, tol: float = REVIEW_TOL,
) -> dict[str, dict[str, float | int]]:
    """按 ``exposure.contracts`` 的逐合约明细重算四个保守场景（docs/PHASE19_REGISTER.md 2.2）：每个决策小时重建有效权重，返回
    ``{场景: {n_decisions, n_breach, max_net_over, max_gross_over, max_abs_net, max_gross}}``。

    明细至少要有 ``hour_idx, retained_w, pending_w, order_w, eff_w``。场景与 :func:`review_orders_scenarios` 同一口径：
    ``long_only`` 只把有效目标 > 0 的腿按 eff；``short_only`` 只把有效目标 < 0 的腿按 eff；``all_filled`` 全部按 eff；
    ``pending_restore`` 只把顺延旧单（``pending_w is not None`` 且 ``order_w is not None``）按 order_w，其余按 retained。
    """
    hours: dict[Any, list[Mapping[str, Any]]] = {}
    for row in contracts:
        hours.setdefault(row["hour_idx"], []).append(row)
    out: dict[str, dict[str, float | int]] = {
        name: {"n_decisions": len(hours), "n_breach": 0, "max_net_over": 0.0, "max_gross_over": 0.0, "max_abs_net": 0.0, "max_gross": 0.0}
        for name in SCENARIO_KEYS
    }
    for rows in hours.values():
        for name in SCENARIO_KEYS:
            weights: list[float] = []
            for row in rows:
                retained = float(row["retained_w"])
                eff = float(row["eff_w"])
                has_order = row.get("order_w") is not None
                if name == "long_only":
                    value = eff if has_order and eff > 0.0 else retained
                elif name == "short_only":
                    value = eff if has_order and eff < 0.0 else retained
                elif name == "all_filled":
                    value = eff
                else:
                    value = float(row["order_w"]) if row.get("pending_w") is not None and has_order else retained
                weights.append(value)
            net = math.fsum(weights)
            gross = math.fsum(abs(value) for value in weights)
            net_over = max(0.0, abs(net) - net_cap) if net_cap is not None else 0.0
            gross_over = max(0.0, gross - gross_cap)
            part = out[name]
            part["n_breach"] = int(part["n_breach"]) + int(net_over > tol or gross_over > tol)
            part["max_net_over"] = max(float(part["max_net_over"]), net_over)
            part["max_gross_over"] = max(float(part["max_gross_over"]), gross_over)
            part["max_abs_net"] = max(float(part["max_abs_net"]), abs(net))
            part["max_gross"] = max(float(part["max_gross"]), gross)
    return out


__all__ = [
    "COMPRESSED", "CUT", "FORCED", "FROZEN", "ORDER_REVIEW_CONSERVATIVE_RULE", "ORDER_REVIEW_RULE", "REVIEW_COUNT_KEYS", "REVIEW_TOL",
    "RISK_REDUCE", "SCENARIO_KEYS", "DUST", "ReviewItem", "effective_before_review", "exposure_of", "review_orders",
    "review_orders_scenarios", "scenario_audit",
]
