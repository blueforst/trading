"""【独立 AI 线 · 阶段二十四 Track 1A】资金级 50 / 50 内部轧差融合（docs/PHASE24_REGISTER.md 第 3.3 节）。

两条独立子腿 A / B 各持 50% 等权风险预算、各自读一份冻结的组级预测、各自独立走完整的阶段十 ~ 二十三决策流水线（状态机、资金费过滤、
``map_targets``（含可选的 Regime 系数）、缩放后死区、D 路径部分调仓），在同一个 UTC 决策时点**同时**决策；订单复核只在两腿合成的
**合并有效账本**上做一次（账户级上限按腿数放大判定 = 真实账户上限；受保护基线 = 两腿各自一定保留的仓位之和），复核结论按同一比例
拆回各腿的指令。

* **子账户视图**（与阶段二十二 B 路径同一口径）：每条腿的状态机、定仓与 ``map_targets`` 作用在「自己的数量 × n」的视图上、规则不缩放，
  视图里的 1.00× 就是真实的 1/n；两腿合计的理论上限 = 总杠杆 1.00×、净敞口 ±20%、单币 ±15%，与单腿 100% 预算的硬风控上限完全一致。
* **同小时开盘内部轧差**：每个撮合小时，两腿对同一合约的指令先在内部净额，只有净变动 ``|Δq_net| × P_open`` 产生外部成交与手续费；
  离散 1,000 U 模式下离散执行器直接作用在合并后的净单上，成交数量按阶段二十二-FIX 返工 09 的分摊规则回写到两腿子仓。
* **每腿自己的波动缩放**：组合波动缩放读该腿自身归因的日权益（规格书第 2.1 节），不是合并账户的权益。

逐小时账本、成交明细、资金费与缺线强平的事件顺序与 A / B 两条路径相同；每一小时断言「两腿子仓之和 = 账户实仓」，窗口末断言账务恒等式
（误差 ≤ :data:`BLEND_IDENTITY_TOL`）。本模块不修改既有单腿回测路径；入口 :func:`run_blend`（一条账本）与 :func:`replay_blend`
（成本档 + 单相位，与 ``backtester.replay`` 同一口径）。只给一条腿时与 A 路径的单相位重放逐字节相同（退化等价由测试锁定）。
本地明细的落盘由 ``cells`` 模块负责，本模块不写任何文件。
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from . import backtester as bt
from . import execution as ex
from . import order_review as orv

BLEND_IDENTITY_TOL = 1e-12  # 账务恒等式 |期末权益 − 初始权益 − 净损益| 的上限（初始净值单位；按初始权益归一）
BLEND_RULE = (
    "两腿在同一决策时点同时、独立决策（各自的状态机、资金费过滤、map_targets、缩放后死区、D 路径）；订单复核在合并的有效账本上做一次"
    "（账户级上限按腿数放大判定，受保护基线 = 两腿各自一定保留的仓位之和），结论按同一比例拆回各腿的指令；同一合约上两腿的指令在开盘时"
    "先内部净额，只对净变动成交与计费"
)


@dataclass
class _Leg:
    """一条腿的账：自己在每个合约上的子仓（账户数量单位）、上一次决策留下的目标权重（相对自己那份预算）与未成交指令。"""

    pos: dict[int, bt._Pos] = field(default_factory=dict)
    w_cur: dict[int, float] = field(default_factory=dict)
    pending: dict[int, bt._Order] = field(default_factory=dict)


@dataclass(frozen=True)
class _Intent:
    """一条腿在一个合约上这一刻的指令意图：动作、目标权重（子账户单位）、成交后自己一定保留的权重、是否这次新发（否则是顺延旧单）。"""

    kind: str
    target: float
    keeps: float
    issued: bool


def _held_own(own: Mapping[int, bt._Pos], j: int, equity_dec: float) -> float:
    """一条腿在合约 ``j`` 上的盯市权重（子账户单位；空仓或权益不为正时为 0）。"""
    return own[j].qty * own[j].last_price / equity_dec if j in own and own[j].qty != 0.0 and equity_dec > 0.0 else 0.0


def _leg_targets(
    own: Mapping[int, bt._Pos], own_pending: Mapping[int, bt._Order], lookup: Mapping, current: Sequence[int], i: int, equity_dec: float,
    rules: bt.TradingRules, day_equity: Sequence[float], exits: Mapping[int, tuple[float, str]], dense: Any, filter_rows: list[tuple],
    filter_fallback: list[int], n: int, regime: float | None,
) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, str], dict[str, Any]]:
    """一条腿自己的初始目标 → 账户级约束之后的目标（``backtester._phase10_decision`` 的前半段；``lookup`` / ``day_equity`` / ``regime`` 都是
    这一条腿自己的）。返回 ``(账面权重, 初始目标, 最终目标, 动作, 流水线诊断)``。"""
    if rules.pred_ema_halflife_days is not None:  # 阶段二十七 Track 1：资金级融合引擎不配因果预测平滑（口径 K27-2：配了直接报错，不静默跳过）
        raise ValueError("pred_ema_halflife_days（阶段二十七 Track 1 因果预测平滑）不与 capital_blend（阶段二十四的资金级融合引擎）同时使用")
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
    final, info = bt.map_targets(initial, rules=rules, day_equity=day_equity, stages=None, regime=regime)
    return book, initial, final, kinds, info


def _leg_intents(
    rules: bt.TradingRules, own: Mapping[int, bt._Pos], own_pending: Mapping[int, bt._Order], book: Mapping[int, float], final: Mapping[int, float],
    kinds: Mapping[int, str], n: int, equity_dec: float,
) -> dict[int, _Intent]:
    """一条腿这一刻在每个合约上的指令意图（发单规则的推演，与 ``_decision_plan`` 同一套判断；死区在这条腿自己的账面上）：
    动作必发；``hold`` / ``kept`` 只在出了防抖死区时发 ``resize``；缩放后死区抑制的 ``resize`` 不发、顺延的旧调仓指令一并撤销；
    D 路径的 ``resize`` 目标只走 ``resize_fraction`` 那一步；其余合约上仍然有效的顺延旧单原样留着。"""
    intents: dict[int, _Intent] = {}
    for j in sorted(final):
        weight, kind = final[j], kinds[j]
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
            if rules.resize_fraction is not None and order_kind == bt.RESIZE:
                target = bt._partial_resize(rules, weight, book.get(j, 0.0))
        elif stale is not None and kind != bt.STAY:
            target, order_kind = stale.target_notional * n / equity_dec, stale.kind
        else:
            continue
        intents[j] = _Intent(order_kind, target, ex._protected(order_kind, target, _held_own(own, j, equity_dec)), issued is not None)
    return intents
def blend_decision(
    legs: Sequence[_Leg], positions: dict[int, bt._Pos], lookups: Sequence[Mapping], n: int, current: Sequence[int], i: int, now: Any,
    equity_dec: float, rules: bt.TradingRules, rules_view: bt.TradingRules, day_equities: Sequence[Sequence[float]],
    exits: Sequence[Mapping[int, tuple[float, str]]], counts: dict[str, int], dense: Any, filter_rows: list[tuple], filter_fallback: list[int],
    exposure: Any, review_scenarios: dict[str, Any] | None, account_orders: dict[int, bt._Order], budget: dict[str, Any], regime: float | None,
) -> tuple[float, list[tuple]]:
    """两条腿在同一决策时点的同时决策（``backtester._phase10_decision`` 的资金级融合版）。

    每一条腿读自己的预测与自己的子持仓（视图里数量 × n），自己的目标走与 A 同一次 :func:`backtester.map_targets`（净敞口上限 → 波动缩放
    （读该腿自身归因的日权益）→ 可选的 Regime 系数 → 总名义上限，都按它自己那份预算），再按与 A 同一套发单规则给出这一刻的指令意图；
    两腿的意图合成**一份**合并账本（同一个合约上两腿的目标权重相加；受保护基线 = 两腿各自一定保留的仓位之和 + 没有指令的腿的保留仓位），
    交给一次订单复核（上限在视图里乘 n），复核结论按同一比例 ``λ = (有效权重 − 基线) / (目标 − 基线)`` 拆回各腿的指令。只给一条腿时
    （``n = 1``）合并账本就是它自己的账本，改写规则与 A 逐步相同。返回 ``(合并后目标杠杆的账户单位读数, 每条腿一行诊断)``。"""
    owns: list[dict[int, bt._Pos]] = []
    books: list[dict[int, float]] = []
    finals: list[dict[int, float]] = []
    kinds_all: list[dict[int, str]] = []
    intents_all: list[dict[int, _Intent]] = []
    infos: list[dict[str, Any]] = []
    for k, leg in enumerate(legs):
        own: dict[int, bt._Pos] = {}
        for j in set(leg.pos) | set(leg.pending):  # 子账户视图：自己的数量 × n、账户权益 → 权重 = 相对自己那份预算的盯市权重
            account = positions[j]
            own[j] = bt._Pos(leg.pos[j].qty * n if j in leg.pos else 0.0, account.avg_cost, account.last_price, account.stale, leg.w_cur.get(j, 0.0))
        book, _, final, kinds, info = _leg_targets(
            own, leg.pending, lookups[k], current, i, equity_dec, rules, day_equities[k], exits[k], dense, filter_rows, filter_fallback, n, regime
        )
        owns.append(own)
        books.append(book)
        finals.append(final)
        kinds_all.append(kinds)
        intents_all.append(_leg_intents(rules, own, leg.pending, book, final, kinds, n, equity_dec))
        infos.append(info)
        if equity_dec > 0.0:  # 各腿单币权重（子账户单位）的最大值（只作登记）
            for j, part in leg.pos.items():
                if part.qty != 0.0:
                    budget["max_sub_symbol_weight"] = max(budget["max_sub_symbol_weight"], n * abs(part.qty) * positions[j].last_price / equity_dec)
    retained_of: list[dict[int, float]] = [  # 每条腿在合约上的真实保留权重（子账户单位）：数量 × n × 最后有效价 / 决策权益
        {j: n * part.qty * positions[j].last_price / equity_dec for j, part in leg.pos.items() if part.qty != 0.0} if equity_dec > 0.0 else {}
        for leg in legs
    ]
    every = sorted(
        {j for k in range(n) for j in finals[k]} | {j for k in range(n) for j in retained_of[k]} | {j for intents in intents_all for j in intents}
    )
    retained = {j: math.fsum(retained_of[k].get(j, 0.0) for k in range(n)) for j in every}  # 全部有关合约的合并保留权重（空仓为 0）
    plan: dict[int, tuple[str, float]] = {}
    pending: dict[int, tuple[str, float]] = {}
    bases: dict[int, float] = {}
    parts_of: dict[int, list[tuple[int, _Intent]]] = {}
    for j in every:
        parts = [(k, intents_all[k][j]) for k in range(n) if j in intents_all[k]]
        if not parts:
            continue
        parts_of[j] = parts
        with_intent = {k for k, _ in parts}
        bases[j] = math.fsum(
            [intent.keeps for _, intent in parts] + [retained_of[k].get(j, 0.0) for k in range(n) if k not in with_intent]
        )
        target = math.fsum(
            [intent.target for _, intent in parts] + [retained_of[k].get(j, 0.0) for k in range(n) if k not in with_intent]
        )  # 合并账本上的目标 = 各腿的指令 + 没有指令的腿的保留仓位（没有其余时就是指令自己，与 A 相同）
        held = retained.get(j, 0.0)
        if target == bases[j]:
            kind = next((intent.kind for _, intent in parts if intent.kind in ex.EXIT_KINDS), bt.RESIZE)  # 没有新增：受保护（平仓类优先）
        elif held != 0.0 and target * held < 0.0:
            kind = bt.REVERSE
        elif held == 0.0:
            kind = bt.OPEN
        else:
            kind = bt.RESIZE
        (plan if n > 1 or all(intent.issued for _, intent in parts) else pending)[j] = (kind, target)
    frozen = set() if rules.order_review_conservative else {j for j in every if not dense.valid[j, i]}
    reviewed: dict[int, Any] | None = None
    review: dict[str, Any] | None = None
    if rules.order_risk_review:  # 阶段十八 P0：对合并账本的最后一版订单做一次复核（净敞口 / 总名义上限在视图里乘 n；多条腿时给出受保护基线）
        reviewed, review = orv.review_orders(
            plan, retained=retained, pending=pending, frozen=frozen, net_cap=rules_view.net_exposure_cap, gross_cap=rules_view.max_gross_leverage,
            exit_kinds=ex.EXIT_KINDS, exit_label=bt.EXIT, conservative=rules.order_review_conservative, bases=bases if n > 1 else None,
        )
        for key in bt.REVIEW_COUNT_KEYS:
            counts[key] = counts.get(key, 0) + int(review[key])
        if rules.order_review_conservative and review_scenarios is not None:  # 阶段十九 P0：保守四场景只读登记
            for name, stats in orv.review_orders_scenarios(
                reviewed, retained, net_cap=rules_view.net_exposure_cap, gross_cap=rules_view.max_gross_leverage, pending=set(pending)
            ).items():
                part = review_scenarios.setdefault(name, {"n_decisions": 0, "n_breach": 0, "max_net_over": 0.0, "max_gross_over": 0.0})
                part["n_decisions"] += 1
                part["n_breach"] += int(stats["n_breach"])
                part["max_net_over"] = max(part["max_net_over"], float(stats["net_over"]))
                part["max_gross_over"] = max(part["max_gross_over"], float(stats["gross_over"]))
    # 复核结论拆回各腿：outcomes[(腿, 合约)] = (动作或 None, 指令权重或 None（None = 顺延旧单原样留着）, 写回账面的目标权重)
    outcomes: dict[tuple[int, int], tuple[str | None, float | None, float]] = {}
    n_account = 0
    forced_before = review["forced"]["before"] if review is not None and "forced" in review else {}
    for j in sorted(reviewed) if reviewed is not None else []:
        item = reviewed[j]
        if j not in parts_of:  # 没有任何一条腿有指令的合约：复核只会给出账户级的必要减仓
            if item.label == ex.RISK_REDUCE:
                if n == 1:  # 只有一条腿：必要减仓就是它自己的指令（与 A 相同）
                    outcomes[(0, j)] = (item.label, item.weight, item.effective)
                else:
                    account_orders[j] = bt._Order(item.weight * equity_dec / n, now, item.weight / n, ex.RISK_REDUCE)
                    n_account += 1
            continue
        if n == 1:  # 只有一条腿：合并账本就是自己的账本，改写规则与 A 逐步相同
            intent = parts_of[j][0][1]
            if item.cancel and not intent.issued:
                outcomes[(0, j)] = (None, 0.0, intent.target)
            elif item.carried and not intent.issued:
                outcomes[(0, j)] = (intent.kind, None, intent.target)  # 没被改写的顺延旧单原样留着（不重新排队）
            else:
                label, weight = intent.kind, intent.target
                if item.label != label or (item.label is not None and item.weight != weight):
                    label, weight = item.label, item.weight
                outcomes[(0, j)] = (label, weight, item.effective)
            continue
        forced = item.label == ex.RISK_REDUCE and j in forced_before
        effective = forced_before[j] if forced else item.effective  # 必要减仓是账户级指令：各腿的指令先按必要减仓之前的有效权重落位
        lam = ex._split_factor(effective, bases[j], plan[j][1])
        for k, intent in parts_of[j]:
            weight = intent.keeps + lam * (intent.target - intent.keeps)
            label: str | None = intent.kind
            if label == bt.REVERSE and weight == 0.0:
                label = bt.EXIT  # 新腿压到 0：降级为只平旧仓
            if weight == 0.0 and intent.keeps == 0.0 and _held_own(owns[k], j, equity_dec) == 0.0:
                label = None  # 新增被压到 0（或无仓可平）：不发这条腿的指令
            if not intent.issued and lam == 1.0 and not forced:
                outcomes[(k, j)] = (intent.kind, None, finals[k][j])  # 没被改写的顺延旧单原样留着（不重新排队）
            else:
                outcomes[(k, j)] = (label, weight, weight)
        if forced:
            account_orders[j] = bt._Order(item.weight * equity_dec / n, now, item.weight / n, ex.RISK_REDUCE)
            n_account += 1
    orders_per_leg = [0] * n
    for k, leg in enumerate(legs):
        own, final, kinds, book = owns[k], finals[k], kinds_all[k], books[k]
        for j in sorted(final):
            weight, kind = final[j], kinds[j]
            if j not in own:  # 这一刻才进入目标的合约：子账户与账户级各建一份空持仓（与 A 的 positions.setdefault 同一语义）
                own[j] = bt._Pos()
                positions.setdefault(j, bt._Pos())
            view = own[j]
            prev_target = view.w_cur
            view.w_cur = weight
            if kind == bt.STAY and j in leg.pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
                leg.pending.pop(j, None)
            if rules.deadband_post_scale and kind == bt.RESIZE and j in book and abs(weight - book[j]) <= rules.rebalance_deadband:
                stale = leg.pending.get(j)
                if stale is not None and stale.kind == bt.RESIZE:  # 顺延未成交的旧调仓指令一并撤销：这一刻的结论是不需要调仓
                    leg.pending.pop(j, None)
                if rules.weight_state_mode == bt.TARGET:  # 没有发出指令，账面目标权重保持上一次决策留下的取值
                    view.w_cur = prev_target
                counts["n_suppressed_resize"] = counts.get("n_suppressed_resize", 0) + 1
            if (k, j) in outcomes:
                label, order_weight, book_weight = outcomes[(k, j)]
                view.w_cur = book_weight
                if order_weight is None:
                    continue  # 顺延旧单原样留着
                if label is None:
                    leg.pending.pop(j, None)
                    continue
                prior = leg.pending.get(j)
                repeated = prior is not None and prior.kind == label and label == bt.EXIT_POOL
                leg.pending[j] = bt._Order(order_weight * equity_dec / n, now, order_weight, label)  # 同一合约的新指令取代旧指令
                if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                    orders_per_leg[k] += 1
                    if label == bt.EXIT_POOL:
                        counts["n_exit_pool"] += 1
    merged_final = {j: math.fsum(finals[k].get(j, 0.0) for k in range(n)) for j in every}  # 复核之前的合并目标（各腿账户级约束之后的目标之和）
    gross_after, net_after = bt.gross_and_net(merged_final)
    if exposure is not None:  # 阶段十八 P0：只读的敞口追踪（合并账本上；成交后与小时末两项由逐小时回放补齐）
        pre = orv.effective_before_review(plan, pending, retained, frozen, ex.EXIT_KINDS)
        eff = {j: reviewed[j].effective for j in reviewed} if reviewed is not None else pre
        frozen_w = {j: eff[j] for j in frozen}
        exposure.decisions.append({
            "hour_idx": i, "equity_dec": equity_dec, "signal": True, "n_orders": sum(orders_per_leg) + n_account,
            "target_net": net_after, "target_gross": gross_after,
            "pre_net": math.fsum(pre.values()), "pre_gross": math.fsum(abs(value) for value in pre.values()),
            "eff_net": math.fsum(eff.values()), "eff_gross": math.fsum(abs(value) for value in eff.values()),
            "frozen_net": math.fsum(frozen_w.values()), "frozen_gross": math.fsum(abs(value) for value in frozen_w.values()),
            "n_frozen": len(frozen_w), "n_compressed": int(review["n_review_compressed"]) if review else 0,
            "n_cut": int(review["n_review_cut"]) if review else 0, "n_forced": int(review["n_review_forced"]) if review else 0,
            "infeasible": bool(review and review["infeasible"]),
        })
        for j in every:
            order = plan.get(j) or (pending.get(j) if j in pending else None)
            item = reviewed.get(j) if reviewed is not None else None
            if item is not None:
                final_label, order_w, note = item.label, (item.weight if item.label is not None else None), item.note
            else:
                final_label, order_w, note = (order[0] if order else None, order[1] if order else None, None)
            exposure.contracts.append((
                i, dense.symbols[j], bool(dense.valid[j, i]) if rules.order_review_conservative else j not in frozen,
                retained[j], pending[j][1] if j in pending else None, order[0] if order else None, pre[j], merged_final[j], final_label, order_w,
                eff.get(j, 0.0), note,
            ))
    for k in range(n):
        budget["n_budget_decisions"][k] += 1
        budget["n_budget_orders"][k] += orders_per_leg[k]
    if n_account:
        budget["n_budget_account_reduces"] += n_account
    rows = [
        (
            i, infos[k]["s_vol"], infos[k]["vol_days"], infos[k]["sigma"], infos[k]["gross_before"] / n, infos[k]["gross_after"] / n,
            infos[k]["net_before"] / n, infos[k]["net_after"] / n, orders_per_leg[k],
        )
        for k in range(n)
    ]
    return gross_after / n, rows
def _check_rules(rules: bt.TradingRules, n: int, regime_scale: Any, dense: Any) -> None:
    """资金级融合只在登记过的规则上有定义：阶段十交易映射 + 每日 UTC 00 决策（单相位重放另给 ``phase_hours``）、不开 D1 校准 / 崩盘防线 /
    不反手 / 主动调仓日历 / 弱信号滤网 / 六时点组合账户；Regime 序列与开关同开同关、与稠密面板同一个小时轴。"""
    if n < 1:
        raise ValueError("资金级融合至少要一条腿的预测")
    if not rules.phase10:
        raise ValueError("资金级融合只在阶段十交易映射下定义")
    unsupported = [
        name for name, given in (
            ("phase_budget（六时点组合账户）", rules.phase_budget is not None), ("D1 校准", rules.calibration is not None),
            ("崩盘防线", rules.crash_guard is not None), ("不反手", rules.no_reversal), ("主动调仓日历", rules.decision_stride_days > 1),
            ("弱信号滤网", rules.phase20), ("decision_hours != 24", rules.decision_hours != 24),
            ("ADV 参与度硬帽", rules.max_adv_participation is not None),
            ("慢入快出（阶段三十 Track 1）", rules.phase30),
        ) if given
    ]
    if unsupported:
        raise ValueError(f"资金级融合不支持：{'、'.join(unsupported)}")
    if regime_scale is None:
        if rules.phase23:
            raise ValueError("trading.regime_scale_mode 打开时必须给出 Regime 缩放序列 regime_scale")
    elif not rules.phase23:
        raise ValueError("regime_scale 只在 trading.regime_scale_mode 打开时传入（关闭 = 不传）")
    elif (
        regime_scale.mode != rules.regime_scale_mode or regime_scale.defillama_lag != rules.regime_defillama_lag
        or regime_scale.start != dense.start or regime_scale.n_hours != dense.n_hours
    ):
        raise ValueError("regime_scale 与规则 / 稠密面板不一致：模式、DefiLlama 滞后、小时轴起点与长度都要相同")


def run_blend(
    dense: Any, pools: dict, preds: Sequence[bt.Predictions], rules: bt.TradingRules, cost: Any, *, start: Any, end: Any,
    phase_hours: tuple[int, ...] | None = None, regime_scale: Any = None,
) -> bt.BacktestResult:
    """资金级等权融合的逐小时回放（``preds`` 每条腿一份样本外预测，等权风险预算、同一决策时点同时决策）。

    事件顺序与 A / B 相同：月初刷新币池 → 两条腿同时决策（:func:`blend_decision`；状态机读自己的子持仓，限仓各按自己那份预算、
    复核在合并的有效账本上做一次）→ 开盘成交（同一合约上两腿的指令先在内部净额，净额非零才有外部成交；离散数量下净额订单过交易所
    过滤器，成交数量回分给两腿）→ 资金费结算（按子持仓等比分摊只作归因）→ 盯市与缺线强平（一个合约上的全部子持仓一起强平，外部
    成交只记净额）→ 记一行账本并断言数量守恒。只给一条腿时与 A 的单相位重放逐字节相同。"""
    n = len(preds)
    _check_rules(rules, n, regime_scale, dense)
    lookups = [pred.lookup() for pred in preds]
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    exposure = bt.ExposureTrace() if rules.order_risk_review else None
    positions: dict[int, bt._Pos] = {}
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []  # 每个决策点每条腿一行
    filter_rows: list[tuple] = []  # 资金费过滤开启时每一条被拦截的开仓 / 反手一行
    filter_fallback = [0, 0]  # [回看窗口有缺失、沿用原决策的次数, 其中按已有费率本会被拦截的次数]
    counts: dict[str, int] = dict.fromkeys(bt.COUNT_KEYS, 0)
    scenario_stats: dict[str, Any] | None = {} if rules.order_review_conservative else None  # 阶段十九 P0：四个保守场景的只读统计
    discrete = None if not rules.discrete else ex.DiscreteExecution(ex.ExecRules(  # 离散数量成交（开关关闭时不存在）
        rules.min_notional, rules.qty_step, rules.margin_rate, not rules.min_notional_strict, rules.min_notional_strict, rules.net_exposure_cap,
        rules.max_gross_leverage, symbol_filters=bt.exchange_filters(rules.exchange_filter_profile),
        filter_default=bt.exchange_filter_default(rules.exchange_filter_profile),
    ))
    watch = discrete if discrete is not None else (  # 连续数量路径上的事后敞口观测（与 A / B 同一时点、同一决策权益）
        ex.DiscreteExecution(ex.ExecRules(0.0, None, None, True, False, rules.net_exposure_cap, rules.max_gross_leverage)) if rules.execution_watch else None
    )
    last_equity = rules.initial_equity  # 上一小时末的权益（顺延指令在非决策小时成交时复核用）
    start_index = dense.hour_index(start)
    traded_scale: dict[int, float] = {}  # 逐合约累计成交数量（数量守恒断言的容差尺度）
    phases = None if phase_hours is None else frozenset(int(hour) for hour in phase_hours)

    def validation_close(j: int, i: int) -> float:  # 撮合小时之前最后一根有效 K 线的收盘价（决策时点已知；窗口内没有就退回开盘价）
        k = i - 1
        while k >= start_index and not dense.valid[j, k]:
            k -= 1
        return float(dense.close[j, k]) if k >= start_index else float(dense.open[j, i])

    if rules.deadband_post_scale:
        counts["n_suppressed_resize"] = 0
    cash = rules.initial_equity
    day_sums: list[float] = []  # 多条腿时已闭合各 UTC 自然日现金收支的精确和（math.fsum）；现金 = 初始权益 + Σ 已闭合日 + Σ 当日，账务恒等式不受逐小时累加的舍入侵蚀
    cash_flows: list[float] = []  # 当日各小时的现金收支
    current: list[int] = []
    current_set: set[int] = set()
    pointer = 0
    max_target = max_mtm = 0.0
    day_equities: list[list[float]] = [[] for _ in range(n)]  # 每条腿自身归因的各 UTC 自然日 23:00 权益（升序）：该腿的组合波动缩放只读其中已闭合的日子
    # 子账户视图里的账户级上限：净敞口上限 / 总名义上限乘 n（None 保持 None）；其余规则原样
    rules_view = dataclasses.replace(
        rules, net_exposure_cap=None if rules.net_exposure_cap is None else rules.net_exposure_cap * n, max_gross_leverage=rules.max_gross_leverage * n
    )
    legs = [_Leg() for _ in range(n)]
    account_orders: dict[int, bt._Order] = {}  # 账户级必要减仓：目标名义是合并持仓的（账户数量单位）
    budget: dict[str, Any] = {
        "n_legs": n, "budget_share": 1.0 / n, "view_multiplier": n, "n_budget_decisions": [0] * n,
        "n_budget_orders": [0] * n, "n_budget_fills": [0] * n, "n_budget_netted_fills": 0, "n_budget_internal_offset": 0,
        "internal_offset_notional": 0.0, "n_budget_account_reduces": 0, "account_reduce_notional": 0.0, "n_budget_max_identity_error": 0.0,
        "max_sub_symbol_weight": 0.0,  # 各腿单币权重（子账户单位）的最大值：每条腿的目标都过自己的单币上限，只作登记（价格漂移会略超）
    }
    netted: set[int] = set()  # 这一撮合小时里多张指令内部净额的合约（成交记净额笔数）
    account_candidates: set[int] = set()  # 这一撮合小时里带着账户级必要减仓的合约（成交记账户级减仓笔数）

    def book(pos: bt._Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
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
        if j in account_candidates and kind == ex.RISK_REDUCE:
            budget["n_budget_account_reduces"] += 1
            budget["account_reduce_notional"] += abs(notional)

    def held(j: int) -> list[float]:
        return [leg.pos[j].qty if j in leg.pos else 0.0 for leg in legs]

    def attribute(j: int, before: list[float], intended: list[float], executed: float, price: float, rate: float) -> None:
        """成交之后把账户持仓回分给两条腿，并逐腿记归因（只作登记，不进账本）：已实现价格损益按各自的平均成本、外部成交的手续费按
        子持仓变动的幅度等比分摊（相反订单在内部抵消的部分没有外部成交费）。"""
        after = ex.allocate_sub_positions(
            before, intended, executed, step=rules.qty_step if discrete is not None else None,  # 返工 09：离散数量的取整差额是真实的数量
            ledger=budget if discrete is not None and rules.qty_step is not None else None,
        )
        fee = abs(executed - math.fsum(before)) * price * rate
        total = math.fsum(abs(new - old) for old, new in zip(before, after, strict=True))
        for m, (old, new) in enumerate(zip(before, after, strict=True)):
            if new != old:
                part = legs[m].pos.setdefault(j, bt._Pos())
                if part.last_price != part.last_price:  # 新建的子仓还没有盯市价：先记成交价（该腿自身归因的权益要读它）
                    part.last_price = positions[j].last_price if positions[j].last_price == positions[j].last_price else price
                part.realized += bt._apply_fill(part, price, new)
                part.fees += fee * abs(new - old) / total
                budget["n_budget_fills"][m] += 1

    def check_identity(i: int, symbols: Sequence[int]) -> None:
        """断言「各腿数量之和 = 真实持仓」（容差 1e-12 × 该合约累计成交数量），并记最大误差。"""
        for j in symbols:
            error = abs(math.fsum(held(j)) - positions[j].qty)
            budget["n_budget_max_identity_error"] = max(budget["n_budget_max_identity_error"], error)
            if error > ex.BUDGET_IDENTITY_REL_TOL * max(1.0, traded_scale.get(j, 0.0)):
                raise AssertionError(
                    f"capital_blend：小时 {i} 的 {dense.symbols[j]} 上各腿数量之和与真实持仓相差 {error:.3e}"
                    f"（各腿数量 {[leg.pos[j].qty if j in leg.pos else 0.0 for leg in legs]}，真实持仓 {positions[j].qty}）"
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
        # 1) 决策点：两条腿同时决策（decision_hours = 24 时每天只在 UTC 00 一次；单相位重放按固定小时）
        if ((now.hour in phases if phases is not None else now.hour == 0) if rules.decision_hours == 24
                else i % rules.decision_hours == 0 and (phases is None or now.hour in phases)):
            exits = [
                {j: (0.0, ex.EXIT_POOL) for j in leg.pos if (leg.pos[j].qty != 0.0 or j in leg.pending) and j not in current_set} for leg in legs
            ]
            equity_dec = cash + bt._unrealized(positions)
            decided = len(exposure.decisions) if exposure is not None else None
            gross, decision_rows = blend_decision(
                legs, positions, lookups, n, current, i, now, equity_dec, rules, rules_view, day_equities, exits, counts, dense, filter_rows,
                filter_fallback, exposure, scenario_stats, account_orders, budget,
                None if regime_scale is None else float(regime_scale.multipliers[i]),
            )
            max_target = max(max_target, gross)
            counts["n_decisions"] += 1
            counts["n_orders"] += sum(row[-1] for row in decision_rows)
            trace_rows.extend(decision_rows)
        # 2) 开盘成交：同一合约上两条腿（与账户级必要减仓）的指令先在内部净额，净额非零才有外部成交、只对净额计一次手续费；缺线的合约顺延
        netted, account_candidates = set(), set()
        touched = sorted({j for leg in legs for j in leg.pending} | set(account_orders))
        ready: list[tuple[int, Any]] = []
        allocations: list[tuple[int, list[float], list[float]]] = []  # 离散路径：成交之后回分用 (合约, 成交前各腿持仓, 各腿的目标)
        frozen_here = 0  # 这一小时因缺线顺延的指令腿数（交给离散成交引擎做事后敞口观测的原因登记）
        opened_here = 0  # 这一小时带新增风险的成交笔数（连续数量路径上的观测用）
        equity_now = equity_dec if decided is not None else last_equity  # 与 A 同一决策权益（顺延指令在非决策小时成交时取上一小时末的权益）
        mark = lambda j, hour=i: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price  # noqa: E731
        before_exposure = watch.exposure(positions, equity_now, mark) if watch is not None and equity_now > 0.0 else None
        for j in touched:
            if not dense.valid[j, i]:
                counts["n_deferred"] += sum(1 for leg in legs if j in leg.pending) + int(j in account_orders)
                frozen_here += sum(1 for leg in legs if j in leg.pending) + int(j in account_orders)
                continue
            price = float(dense.open[j, i])
            sources = [(m, legs[m].pending.pop(j)) for m in range(n) if j in legs[m].pending]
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
            merged = math.fsum(intended)  # 各腿的指令合并后账户应当到达的持仓
            account_reduce = account is not None and abs(account.target_notional / price) < abs(merged)
            if account_reduce:  # 账户级必要减仓比各腿的指令减得更多：合并持仓只减到复核后的目标，按子持仓数量等比回分
                target = account.target_notional / price
                intended = [quantity * (target / merged if target * merged >= 0.0 else 0.0) for quantity in intended]  # 合并净持仓不为 0（|目标| < |合并|）
                merged = target if target * merged >= 0.0 else 0.0
            # 只有一张指令、别的腿在这个合约上没有仓位（或只给一条腿）：这张指令自己就是账户的成交——与 A 的单相位重放逐字节相同
            single = len(sources) == 1 and (
                (sources[0][0] >= 0 and not any(quantity != 0.0 for m, quantity in enumerate(before) if m != sources[0][0])) or n == 1
            )
            if single:
                kind, weight = sources[0][1].kind, sources[0][1].weight
                if sources[0][0] < 0:
                    intended = [merged]
            else:
                kind = ex._net_fill_kind([order for _, order in sources], account_reduce, pos.qty, merged)
                weight = merged * price / (equity_dec if decided is not None else last_equity)
            if len(sources) > 1:
                netted.add(j)
                requested = math.fsum(abs(new - old) for old, new in zip(before, intended, strict=True)) * price
                offset = requested - abs(merged - pos.qty) * price  # 各腿指令的绝对差额之和 − 账户净差额 = 内部抵消的名义
                if not account_reduce and offset > ex.NOTIONAL_EPS:
                    budget["n_budget_internal_offset"] += 1
                    budget["internal_offset_notional"] += offset
            if discrete is None:  # 连续数量账本：开盘按「目标名义 ÷ 开盘价」一步到位
                if abs((merged - pos.qty) * price) > 1e-12:  # 目标与现状无差的指令不产生成交
                    if watch is not None and ex.split_order(pos.qty, merged)[1] != 0.0:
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
        if watch is not None and discrete is None:  # 连续数量路径上的事后敞口观测（与离散路径 fill_hour 末尾同一时点）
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
                for leg in legs:
                    if j in leg.pos and leg.pos[j].qty != 0.0:
                        leg.pos[j].funding += -leg.pos[j].qty * float(dense.close[j, i]) * float(rate)
        # 4) 盯市与缺线保护：一个合约连续缺线超过 stale_hours 时，全部子持仓一起强平
        for j, pos in list(positions.items()):
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                for leg in legs:  # 子仓与账户持仓同一个盯市价（逐腿归因的权益读它）
                    if j in leg.pos:
                        leg.pos[j].last_price = pos.last_price
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= rules.stale_hours and (pos.qty != 0.0 or any(j in leg.pending for leg in legs) or j in account_orders):
                if pos.qty != 0.0:  # 按最后有效 close 强平并计 Taker 费用，留在真实账本里
                    before = held(j)
                    book(pos, j, ex.STALE_CLOSE_LABEL, pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows)
                    if discrete is not None:  # 缺线强平不经过离散引擎，成交标记记 (NaN, None) 与成交明细逐行对齐
                        discrete.notes.append((math.nan, None))
                    counts["n_stale_closes"] += 1
                    attribute(j, before, [0.0] * n, 0.0, pos.last_price, cost.taker_one_way)
                for leg in legs:  # 缺线超过 stale_hours 的未成交指令作废
                    leg.pending.pop(j, None)
                    leg.w_cur[j] = 0.0
                account_orders.pop(j, None)
                pos.w_cur = 0.0
        # 5) 记一行账本
        if n == 1:
            cash += flows[0]  # 只有一条腿：与 A 同一个逐小时累加（账本逐字节相同）
        else:
            cash_flows.append(flows[0])
            cash = rules.initial_equity + (math.fsum(day_sums) if day_sums else 0.0) + math.fsum(cash_flows)
            if now.hour == 23:
                day_sums.append(math.fsum(cash_flows))
                cash_flows = []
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
            if n == 1:
                day_equities[0].append(equity)  # 只有一条腿：它自己的权益就是账户权益（与 A 同一个数、同一个浮点取值）
            else:
                for k, leg in enumerate(legs):  # 该腿自身归因的权益（初始权益 + 已实现 + 资金费 − 费用 + 浮动）：该自然日 23:00 已闭合，之后的决策点才可以用它
                    day_equities[k].append(
                        rules.initial_equity + math.fsum(
                            part.realized + part.funding - part.fees + (part.qty * (part.last_price - part.avg_cost) if part.qty != 0.0 else 0.0)
                            for part in leg.pos.values()
                        )
                    )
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
    identity_error = abs(float(equity[-1]) - rules.initial_equity - pnl["net"])
    if n > 1 and identity_error > BLEND_IDENTITY_TOL * rules.initial_equity:  # 误差按初始权益归一（1,000 U 的格是 1e-9 个绝对单位）
        raise AssertionError(
            f"capital_blend：账务恒等式误差 {identity_error:.3e}（初始权益 {rules.initial_equity:g}）超过 {BLEND_IDENTITY_TOL:g} 个初始净值单位"
        )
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

        def over(net: float, gross_value: float) -> bool:
            return (view_cap is not None and abs(net) > view_cap + tol) or gross_value > view_limit + tol

        reduced = [row for row in fill_rows if row[2] == ex.RISK_REDUCE]
        review = {
            "rule": bt.ORDER_REVIEW_CONSERVATIVE_RULE if rules.order_review_conservative else bt.ORDER_REVIEW_RULE,
            **({"blend_rule": BLEND_RULE} if n > 1 else {}),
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
        "events": pl.DataFrame(discrete.events, schema=ex.EXECUTION_EVENT_SCHEMA, orient="row"), "counts": {key: float(value) for key, value in discrete.counts.items()},
        "watch": ex.watch_frame(discrete.watch),
    }
    budget["leg_pnl"] = [
        {
            "leg": k, "price_pnl": math.fsum(part.realized for part in leg.pos.values()), "funding": math.fsum(part.funding for part in leg.pos.values()),
            "fees": math.fsum(part.fees for part in leg.pos.values()),
            "unrealized_end": math.fsum(part.qty * (part.last_price - part.avg_cost) for part in leg.pos.values() if part.qty != 0.0),
            "open_end": sum(1 for part in leg.pos.values() if part.qty != 0.0),
        }
        for k, leg in enumerate(legs)
    ]
    return bt.BacktestResult(
        start=start, end=end, cost=cost, rules=rules, ledger=ledger, fills=fills,
        symbols=symbols, equity=equity, timestamps=ledger["timestamp"], counts=dict(counts), pnl=pnl,
        identity_error=identity_error, max_target_leverage=max_target,
        max_mtm_leverage=max_mtm,
        trace=pl.DataFrame(trace_rows, schema=bt.TRACE_SCHEMA, orient="row"),
        funding_filter=funding_filter, exposure=exposure, review=review, execution=execution, budget=budget,
        watch_rows=None if watch is None or discrete is not None else list(watch.watch),
        watch_coverage=None if watch is None or not rules.execution_watch else dict(watch.coverage),
    )


def replay_blend(
    dense: Any, pools: dict, preds: Sequence[bt.Predictions], rules: bt.TradingRules, levels: dict[str, Any], *, base_tag: str, start: Any, end: Any,
    btc_ret: dict, phases: tuple[int, ...] = bt.PHASE_HOURS, shock_top_quantile: float = 0.05, regime_scale: Any = None,
) -> dict[str, Any]:
    """各成本档各做一次完整独立重放，另在基准档上做 ``phases`` 个相位的日频敏感性重放（两条腿一起挪到该相位决策；预测不变）——与
    ``backtester.replay`` 同一口径；每档另带 ``capital_blend``（逐腿损益归因、内部净额与数量守恒的统计）。"""
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    if regime_scale is not None:  # 序列在回放窗口上的只读描述（开关关闭时没有这个键）
        first = max(0, dense.hour_index(start)) if start >= dense.start else 0
        last = min(dense.n_hours, dense.hour_index(end) + 1) if end <= dense.end else dense.n_hours
        out["regime"] = {
            "mode": regime_scale.mode, "code": bt.REGIME_CODE[regime_scale.mode], "defillama_lag": regime_scale.defillama_lag, "rule": bt.REGIME_RULE,
            **regime_scale.window(first, max(first, last)),
        }
    for tag, cost in levels.items():
        result = run_blend(dense, pools, preds, rules, cost, start=start, end=end, regime_scale=regime_scale)
        out["levels"][tag] = bt.evaluate(
            result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=tag == base_tag or rules.phase10
        )
        out["levels"][tag]["capital_blend"] = blend_stats(result)
        if tag == base_tag:
            out["ledger"], out["fills"] = result.ledger, result.fills
            if result.funding_filter is not None:
                out["funding_filter_events"] = result.funding_filter["events"]
            if result.execution is not None:
                out["execution_events"] = result.execution["events"]
                out["execution_watch"] = result.execution["watch"]
            elif result.watch_rows is not None:
                out["execution_watch"] = ex.watch_frame(result.watch_rows)
            if result.watch_coverage is not None:
                out["execution_watch_coverage"] = dict(result.watch_coverage)
    base = levels[base_tag]
    for hour in phases:
        result = run_blend(dense, pools, preds, rules, base, start=start, end=end, phase_hours=(hour,), regime_scale=regime_scale)
        out["phases"][str(hour)] = bt.evaluate(result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile)
    return out


def blend_stats(result: bt.BacktestResult) -> dict[str, Any]:
    """一条资金级融合账本的只读统计（进汇总）：逐腿损益归因、内部净额省下的成交与名义、账户级必要减仓、数量守恒误差、账务恒等式误差。"""
    budget = dict(result.budget or {})
    pnl = dict(result.pnl)
    return {
        "rule": BLEND_RULE, "n_legs": budget.get("n_legs"), "budget_share": budget.get("budget_share"), "view_multiplier": budget.get("view_multiplier"),
        "leg_pnl": budget.get("leg_pnl"), "n_budget_decisions": budget.get("n_budget_decisions"), "n_budget_orders": budget.get("n_budget_orders"),
        "n_budget_fills": budget.get("n_budget_fills"), "n_budget_netted_fills": budget.get("n_budget_netted_fills"),
        "n_budget_internal_offset": budget.get("n_budget_internal_offset"), "internal_offset_notional": budget.get("internal_offset_notional"),
        "n_budget_account_reduces": budget.get("n_budget_account_reduces"), "account_reduce_notional": budget.get("account_reduce_notional"),
        "max_sub_symbol_weight": budget.get("max_sub_symbol_weight"), "n_budget_max_identity_error": budget.get("n_budget_max_identity_error"),
        "identity_error": result.identity_error, "identity_tol": BLEND_IDENTITY_TOL,
        "leg_net_sum": math.fsum(leg["price_pnl"] + leg["funding"] - leg["fees"] + leg["unrealized_end"] for leg in budget.get("leg_pnl") or []),
        "account_net": pnl["net"],
    }


__all__ = ["BLEND_IDENTITY_TOL", "BLEND_RULE", "blend_decision", "blend_stats", "replay_blend", "run_blend"]
