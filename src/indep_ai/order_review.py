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
    risk_reduce: str = RISK_REDUCE, tol: float = REVIEW_TOL,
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

    诊断里有复核前后的 ``(总名义, 净敞口)``、冻结仓位自己的合计、各类计数与无解原因；没有冻结仓位却仍超限说明算法有错，直接报错。
    """
    every = sorted(set(retained) | set(plan) | set(pending))
    frozen = set(frozen)
    kind_of: dict[int, str] = {}
    target: dict[int, float] = {}
    effect: dict[int, float] = {}
    kept: dict[int, float] = {}  # 新增类指令里受保护部分的幅度（空仓开仓 / 反手的新腿为 0，同向加仓为保留仓位的幅度）
    sign: dict[int, float] = {}
    factor: dict[int, float] = {}  # 新增部分的压缩系数（1 = 未压缩）；只有带新增风险的指令在这里
    whole: set[int] = set()  # 反手的新腿：压到 0 时降级为只平旧仓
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
        room = math.fsum(factor[j] * (abs(target[j]) - kept[j]) for j in candidates)
        if room > 0.0:
            share = max(0.0, 1.0 - over / room)
            for j in candidates:
                factor[j] *= share
                effect[j] = sign[j] * (kept[j] + factor[j] * (abs(target[j]) - kept[j]))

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
                    label, weight = exit_label, 0.0
                else:
                    label = None
            else:
                counts["n_review_compressed"] += 1
                note = COMPRESSED
        if forced.get(j, 0.0) > 0.0 and (label is None or j not in factor or abs(effect[j]) < kept[j]):
            label, note = risk_reduce, FORCED  # 减到了保留仓位本身：穿过死区的必要减仓
            counts["n_review_forced"] += 1
            counts["n_risk_reduce"] += 1
        unchanged = j in pending and j not in forced and (j not in factor or factor[j] == 1.0)
        items[j] = ReviewItem(label, weight, effect[j], note, carried=unchanged, cancel=label is None and j in pending and not unchanged)
    counts["n_review_frozen"] = int(bool(reasons))
    after_gross, after_net = exposure_of(effect)
    return items, {
        "net_cap": net_cap, "gross_cap": gross_cap, "tol": tol,
        "before": {"net": before_net, "gross": before_gross}, "after": {"net": after_net, "gross": after_gross},
        "frozen": {"net": frozen_net, "gross": frozen_gross, "n": len(frozen)},
        "infeasible": bool(reasons), "reasons": reasons, "note": FROZEN if reasons else None, **counts,
    }


__all__ = [
    "COMPRESSED", "CUT", "FORCED", "FROZEN", "ORDER_REVIEW_RULE", "REVIEW_COUNT_KEYS", "REVIEW_TOL", "RISK_REDUCE", "DUST", "ReviewItem",
    "effective_before_review", "exposure_of", "review_orders",
]
