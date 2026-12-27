"""【独立 AI 线 · 阶段二十二 P0-A】预测分歧怎样变成收益分歧（只读诊断；docs/PHASE22_REGISTER.md 第 2 节）。

零重训。对四条对象（``G3F3`` / ``G3F3-db06`` / ``T2-db06`` / ``G2-0-new``）各自的三个集成组分别对齐预测、指令与逐小时账本，
回答「同样的 28 维特征、同样的规则，三个种子组为什么走出不同的持仓」：

1. **复算**：基准档重放（带只读决策追踪）对已入库的逐小时账本与汇总——净夏普容差 1e-9，六时点用同一份预测重放六个单相位；
2. **首次分叉**：每对组逐决策点比较状态机原始动作、过滤、账户级缩放、死区、订单复核、指令、成交与小时末持仓方向，把「持仓方向
   向量不同」的连续决策点切成**分叉段**，给每段记首次不同的环节、持续时长、涉及币种、权益变化差与手续费差；
3. **同一时点 2 × 2 只读诊断**：:func:`counterfactual_hook` 挂在回测器的只读钩子上，每个决策点在决策之前复制账户状态、分别送入
   本组与另一组的分数各算一次当次订单，副本随即丢弃；有效组合向量 ``O(状态, 分数)`` 的差分解为分数效应与状态效应；
4. **逐折剔除敏感性**：依次剔除一个测试折，重算三组净夏普极差。

全部只读：不改任何交易、不重跑训练、不调参。单步差额只描述，**禁止加总为组合收益**。
"""
from __future__ import annotations

import bisect
import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from . import backtester as bt
from . import pipeline as ai
from . import turnover as tv

DETAILS = "outputs"  # 本地明细根目录（不入库）
AI_DIR = "reports/indep_ai"
DETAIL_DIR = "p22_divergence"  # 逐段 / 逐决策点明细：<DETAILS>/<DETAIL_DIR>/（不入库）
REPORT_DIR = "reports/indep_ai/phase22_execution_stability"
REPORT_NAME = "p0a_divergence"
STAGE = "阶段二十二 P0-A 预测分歧怎样变成收益分歧（零重训、只读）"
UNLOCATED_VERDICT = "尚无法定位"
BASE_TAG = "0.0800%"
P0_BASE_CONFIG = "configs/indep_ai/p18_or_c0_seq.yaml"  # G2-0-new 的回测规则：C0-seq 的 D0 规则（Phase 19 的 p0_rules() 再打开保守订单复核）
P0_REPLAY = "phase19_reward/p0_replay.json"  # G2-0-new 没有落盘的逐小时账本：对 Phase 19 的 P0 重放日收益复算
# 对象 → 组级预测目录 / 自己的配置（对齐核对与规则来源）；G2-0-new 的预测是 p13a_base 的，规则另取 P0 回测器
OBJECTS: dict[str, dict[str, str]] = {
    "G3F3": {"predictions": "p21_g03_f03", "config": "configs/indep_ai/p21_g03_f03.yaml"},
    "G3F3-db06": {"predictions": "p21_g03_f03_db06", "config": "configs/indep_ai/p21_g03_f03_db06.yaml"},
    "T2-db06": {"predictions": "p20_t2_db06", "config": "configs/indep_ai/p20_t2_db06.yaml"},
    "G2-0-new": {"predictions": "p13a_base", "config": "configs/indep_ai/p18_or_g2_0.yaml"},
}
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
PAIRS: tuple[tuple[str, str], ...] = (("g1", "g2"), ("g1", "g3"), ("g2", "g3"))
RECENT_START = "2023-12-01"
# 首次不同的环节（固定顺序：取第一个不同的）；「延续」= 折初即不同的段
STAGES: tuple[str, ...] = (
    "分数过开仓门槛", "分数过平仓门槛", "分数触发调仓", "资金费过滤", "账户级缩放", "死区抑制", "订单复核", "成交",
)
CARRIED = "延续"
UNLOCATED = "未定位"  # 持仓方向变了但逐环节都对不上任何一个登记环节（只描述；出现即说明分类有缺口）
WEIGHT_TOL = 1e-12  # 两条指令的目标权重之差不超过它视为相同
TOP_INSTANCES = 3  # 列出的分叉实例个数（|权益变化差| 最大的几段）
INSTANCE_DAYS = 6  # 每个实例逐决策点对照表覆盖的天数


def object_params(root: Path, code: str) -> ai.AiParams:
    """一条对象自己的配置参数（对齐核对用它的六段配置，回测规则另见 :func:`object_rules`）。"""
    return ai.load_params(yaml.safe_load((root / OBJECTS[code]["config"]).read_text(encoding="utf-8")))


def object_rules(root: Path, code: str) -> bt.TradingRules:
    """一条对象的回测规则：三个现役对象取自己的配置；``G2-0-new`` 取 Phase 19 的 P0 回测器规则（同口径新基线）。"""
    return p0_rules(root) if code == "G2-0-new" else object_params(root, code).rules


def p0_rules(root: Path) -> bt.TradingRules:
    """Phase 19 的统一 P0 执行规则：``p18_or_c0_seq`` 的 D0 交易映射 + 三个 P0 开关全开（与 ``replay_phase19_p0.p0_rules`` 同一定义）。"""
    rules = ai.load_params(yaml.safe_load((root / P0_BASE_CONFIG).read_text(encoding="utf-8"))).rules
    if not (rules.deadband_post_scale and rules.order_risk_review):
        raise ValueError("p18_or_c0_seq 的配置没有打开缩放后死区与订单复核")
    return dataclasses.replace(rules, order_review_conservative=True)


def load_groups(world: ai.World, params: ai.AiParams, source: Path, *, alt: bool = False) -> dict[str, dict[str, Any]]:
    """一条对象的三个集成组预测，按仓库主键严格对齐到当前样本表（六段配置逐键核对 + 完整性校验，任何一项不符即报错）。

    ``alt`` 为真（阶段二十二 P1 的 R2）读并行选轮检查点的 ``predictions_alt_<组>.parquet``，其余校验相同。"""
    seeds = ai.check_reuse_config(params, source)
    if list(seeds) != list(params.seeds):
        raise ValueError(f"{source.as_posix()} 的种子与当前配置不一致")
    members, _ = ai.load_reused_groups(world, params, source, smoke=False, alt=alt)
    return members


def predictions_of(world: ai.World, member: Mapping[str, Any]) -> bt.Predictions:
    table = world.table
    rows = np.asarray(member["rows"])
    return bt.Predictions(table.hour_idx[rows], table.symbol_idx[rows], np.asarray(member["pred"], dtype=np.float64), table.sigma_day[rows])


def traced_replay(
    dense: bt.DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    start: datetime, end: datetime, aux: Any = None, hook: Callable[..., None] | None = None,
) -> bt.BacktestResult:
    """基准档上的一次完整重放：带只读决策追踪；``hook`` 给出时另挂只读钩子（两者都不改任何交易）。"""
    trace: list[tuple] = []
    return bt.run_backtest(
        dense, dict(pools), preds, rules, cost, start=start, end=end, aux=aux, decision_trace=trace, decision_hook=hook
    )


# --------------------------------------------------------------------------------------
# 持仓时间线、指令与首次不同的环节
# --------------------------------------------------------------------------------------
def position_timeline(dense: bt.DensePanel, fills: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """逐合约的持仓时间线 ``(成交小时下标数组, 成交后数量数组)``（与回测器的数量口径一致：全平精确归零）。"""
    if not fills.height:
        return {}
    _, after = bt.fill_quantities(fills)
    hours = np.asarray([dense.hour_index(t) for t in fills["time"]], dtype=np.int64)
    names = fills["symbol"].to_list()
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in sorted(set(names)):
        pick = np.asarray([k for k, item in enumerate(names) if item == name], dtype=np.int64)
        out[name] = (hours[pick], after[pick])
    return out


def quantity_at(timeline: Mapping[str, tuple[np.ndarray, np.ndarray]], name: str, hour: int) -> float:
    """合约 ``name`` 在 ``hour`` 小时结束后的持仓数量（该小时开盘的成交已计入）。"""
    item = timeline.get(name)
    if item is None:
        return 0.0
    at = bisect.bisect_right(item[0], hour) - 1
    return 0.0 if at < 0 else float(item[1][at])


def _kind_stage(x: Mapping[str, Any], y: Mapping[str, Any]) -> str | None:
    """状态机的原始目标不同时属于哪道门槛：开仓 / 反手对别的动作 = 开仓门槛；同样是开仓 / 反手但方向相反 = 分数的方向（也是开仓门槛）；
    平仓对维持 = 平仓门槛；调仓对维持 = 调仓触发；其余记成交。"""
    left, right = x["raw_kind"], y["raw_kind"]
    if left == right:
        if left in (bt.OPEN, bt.REVERSE) and (float(x["raw_weight"]) > 0.0) != (float(y["raw_weight"]) > 0.0):
            return STAGES[0]
        return None
    pair = (left, right)
    if bt.OPEN in pair or bt.REVERSE in pair:
        return STAGES[0]
    if bt.EXIT in pair or bt.EXIT_FLIP in pair:
        return STAGES[1]
    if bt.RESIZE in pair:
        return STAGES[2]
    return STAGES[7]


def _close(first: Any, second: Any) -> bool:
    """两个可空的权重是否相同（都是 None，或绝对差不超过 :data:`WEIGHT_TOL`）。"""
    return (first is None and second is None) or (
        first is not None and second is not None and abs(float(first) - float(second)) <= WEIGHT_TOL
    )


def _same_order(x: Mapping[str, Any] | None, y: Mapping[str, Any] | None) -> bool:
    """两条账本对一个合约的最终指令是否相同（动作、目标权重、复核标记）；没有这一行的一侧指令视为空。"""
    first = None if x is None or x["order"] is None else (x["order"], x["order_w"], x["note"] or None)
    second = None if y is None or y["order"] is None else (y["order"], y["order_w"], y["note"] or None)
    if first is None or second is None:
        return first is None and second is None
    return first[0] == second[0] and first[2] == second[2] and _close(first[1], second[1])


def first_stage(x: Mapping[str, Any] | None, y: Mapping[str, Any] | None, *, held_x: float, held_y: float) -> str | None:
    """一个合约在两条账本里的结果（小时末持仓方向、最终指令）不同时，按固定顺序返回第一个不同的环节；结果相同返回 None。
    ``x`` / ``y`` 是两条账本在这一刻的追踪行（没有这一行为 None）：``raw_kind`` 是状态机的原始动作，``filter_action`` 是资金费过滤的裁决，
    ``target_w`` / ``pre_label`` 是账户级约束之后、复核之前的目标权重与指令，``order`` / ``order_w`` / ``note`` 是复核之后的最终指令。"""
    same_held = (held_x > 0.0) - (held_x < 0.0) == (held_y > 0.0) - (held_y < 0.0)
    if same_held and _same_order(x, y):
        return None
    if x is None or y is None:  # 一侧没有这个合约的目标（没有预测也没持仓）：另一侧开了新腿才算门槛差异，其余记成交
        return STAGES[0] if ((x or y)["order"] if (x or y) else None) in (bt.OPEN, bt.REVERSE) else STAGES[7]
    stage = _kind_stage(x, y)
    if stage is not None:
        return stage
    if (x["filter_action"] or None) != (y["filter_action"] or None):
        return STAGES[3]
    if not _close(x["target_w"], y["target_w"]):
        return STAGES[4]
    if (x["pre_label"] or None) != (y["pre_label"] or None):
        if bt.RESIZE in (x["pre_label"], y["pre_label"]) and x["final_kind"] == y["final_kind"]:
            return STAGES[5]
        return STAGES[7]
    if not _same_order(x, y) or not _close(x["eff_w"], y["eff_w"]):
        return STAGES[6]
    return STAGES[7]


def decision_stage(
    rows_x: Mapping[str, Mapping[str, Any]], rows_y: Mapping[str, Mapping[str, Any]], timeline_x: Mapping[str, Any], timeline_y: Mapping[str, Any],
    hour: int, symbols: Sequence[str] | None = None,
) -> str | None:
    """一个决策点上两条账本的结果不同时，``symbols`` 里持仓方向不同的合约第一个不同的环节（按 :data:`STAGES` 的顺序）；``symbols`` 缺省时
    看全部涉及的合约；结果完全相同返回 None。"""
    names = sorted(set(rows_x) | set(rows_y)) if symbols is None else sorted(symbols)
    found: set[str] = set()
    for name in names:
        stage = first_stage(
            rows_x.get(name), rows_y.get(name), held_x=quantity_at(timeline_x, name, hour), held_y=quantity_at(timeline_y, name, hour)
        )
        if stage is not None:
            found.add(stage)
    return min(found, key=STAGES.index) if found else None


def state_differs(
    timeline_x: Mapping[str, Any], timeline_y: Mapping[str, Any], symbols: Sequence[str], hour: int
) -> bool:
    """``hour`` 小时结束后两条账本的持仓方向向量是否不同（只看任一侧曾经持有过的合约）。"""
    for name in symbols:
        left, right = quantity_at(timeline_x, name, hour), quantity_at(timeline_y, name, hour)
        if (left > 0.0) - (left < 0.0) != (right > 0.0) - (right < 0.0):
            return True
    return False


def divergent_symbols(
    timeline_x: Mapping[str, Any], timeline_y: Mapping[str, Any], symbols: Sequence[str], hour: int
) -> list[str]:
    """``hour`` 小时结束后两条账本持仓方向不同的合约（按 ``symbols`` 的顺序）。"""
    return [
        name for name in symbols
        if (lambda a, b: (a > 0.0) - (a < 0.0) != (b > 0.0) - (b < 0.0))(quantity_at(timeline_x, name, hour), quantity_at(timeline_y, name, hour))
    ]

# --------------------------------------------------------------------------------------
# 账本视图、分叉段、同一时点 2 × 2 只读诊断
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class Ledger:
    """一条账本在诊断里的视图：回测结果、持仓时间线、决策时点与追踪索引、逐小时权益与费用。"""

    group: str
    result: bt.BacktestResult
    timeline: dict[str, tuple[np.ndarray, np.ndarray]]
    hours: np.ndarray  # 决策时点的小时下标（升序）
    index: dict[int, dict[str, dict[str, Any]]]
    fills: dict[tuple[int, str], tuple[str, float]]  # (小时下标, 合约) → (成交动作, 数量变动)
    h0: int
    equity: np.ndarray
    fees: np.ndarray

    def orders(self, hour: int) -> dict[str, tuple[str, float]]:
        """一个决策点最终发出的指令 ``{合约: (动作, 目标权重)}``（复核之后；顺延的旧单也在内）。"""
        return {name: (str(row["order"]), float(row["order_w"])) for name, row in self.index.get(hour, {}).items() if row["order"] is not None}

    def ranks(self, hour: int) -> dict[str, int]:
        """一个决策点上本组有有效预测的合约按分数从大到小的名次（1 = 最大）。"""
        scored = sorted(((float(row["score"]), name) for name, row in self.index.get(hour, {}).items() if row["has_score"]), reverse=True)
        return {name: k + 1 for k, (_, name) in enumerate(scored)}


def fill_index(dense: bt.DensePanel, fills: pl.DataFrame) -> dict[tuple[int, str], tuple[str, float]]:
    """成交明细索引 ``(小时下标, 合约) → (动作, 数量变动)``。"""
    if not fills.height:
        return {}
    hours = [dense.hour_index(t) for t in fills["time"]]
    return {(hour, name): (kind, float(delta)) for hour, name, kind, delta in zip(hours, fills["symbol"].to_list(), fills["kind"].to_list(), fills["qty_delta"].to_list(), strict=True)}


def decision_hours(dense: bt.DensePanel, result: bt.BacktestResult) -> np.ndarray:
    """一条账本窗口内的决策时点（小时下标）：只对 ``decision_hours = 24`` 且没有主动调仓日历的规则有定义（每天 UTC 00:00 一次）。"""
    if result.rules.decision_hours != 24 or result.rules.decision_stride_days != 1:
        raise ValueError("分叉诊断只在 decision_hours = 24、decision_stride_days = 1 的规则上有定义")
    h0, h1 = dense.hour_index(result.start), dense.hour_index(result.end)
    return np.asarray([h for h in range(h0, h1 + 1) if dense.time_of(h).hour == 0], dtype=np.int64)


CONTRACT_FIELDS = ("target_w", "pre_label", "pre_w", "order", "order_w", "eff_w", "note")  # 敞口追踪里逐合约的复核前目标 / 复核前指令 / 最终指令


def make_ledger(group: str, result: bt.BacktestResult, dense: bt.DensePanel, h0: int, contracts: pl.DataFrame) -> Ledger:
    """一条账本的诊断视图：决策追踪的每个合约一行，另并入敞口追踪里同一合约的复核前目标权重、复核前指令与最终指令
    （``EXPOSURE_CONTRACT_SCHEMA``，只在订单复核打开的回放里有）。"""
    if result.decision_trace is None or not result.rules.order_risk_review:
        raise ValueError("分叉诊断需要带只读决策追踪、且打开订单复核（带敞口追踪）的回放")
    index: dict[int, dict[str, dict[str, Any]]] = {}
    for row in result.decision_trace.iter_rows(named=True):
        index.setdefault(int(row["hour_idx"]), {})[str(row["symbol"])] = row
    for row in contracts.iter_rows(named=True):
        hit = index[int(row["hour_idx"])].get(str(row["symbol"]))
        if hit is not None:
            hit.update({key: row[key] for key in CONTRACT_FIELDS})
    return Ledger(
        group, result, position_timeline(dense, result.fills), decision_hours(dense, result), index, fill_index(dense, result.fills), h0,
        result.equity.astype(np.float64), result.ledger["fees"].to_numpy().astype(np.float64),
    )


def _same_orders(a: Mapping[str, tuple[str, float]], b: Mapping[str, tuple[str, float]]) -> bool:
    return set(a) == set(b) and all(a[k][0] == b[k][0] and abs(a[k][1] - b[k][1]) <= WEIGHT_TOL for k in a)


def held_symbols(ledgers: Mapping[str, Ledger]) -> list[str]:
    """任一条账本曾经持有过的合约（并集，字典序）。"""
    return sorted({name for ledger in ledgers.values() for name, (hours, _) in ledger.timeline.items() if hours.size})


def find_episodes(lx: Ledger, ly: Ledger, symbols: Sequence[str]) -> dict[str, Any]:
    """每对组的分叉段：连续若干决策点上两条账本的持仓方向向量都不同的极大区间，每段记首次不同的环节、持续时长、涉及币种与
    段内权益变化差 / 手续费差（初始净值单位；只描述）。另计「持仓方向相同但指令不同」的决策点与持仓方向不同的决策点清单。"""
    if not np.array_equal(lx.hours, ly.hours):
        raise ValueError("两条账本的决策时点不一致")
    episodes: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    order_only = 0
    divergent: list[int] = []
    for hour in lx.hours.tolist():
        orders_x, orders_y = lx.orders(hour), ly.orders(hour)
        after = state_differs(lx.timeline, ly.timeline, symbols, hour)
        if after:
            divergent.append(hour)
            before = state_differs(lx.timeline, ly.timeline, symbols, hour - 1)
            if current is None:
                names = divergent_symbols(lx.timeline, ly.timeline, symbols, hour)
                stage = (
                    CARRIED if before else
                    decision_stage(lx.index.get(hour, {}), ly.index.get(hour, {}), lx.timeline, ly.timeline, hour, names) or UNLOCATED
                )
                current = {"start_hour": hour, "start": dense_time(lx, hour), "fresh": not before, "stage": stage, "symbols": set(), "hours": 0}
            current["hours"] += 1
            current["symbols"].update(divergent_symbols(lx.timeline, ly.timeline, symbols, hour))
        else:
            if current is not None:
                episodes.append(close_episode(current, lx, ly, end_hour=hour))
                current = None
            order_only += int(not _same_orders(orders_x, orders_y))
    if current is not None:
        episodes.append(close_episode(current, lx, ly))
    return {
        "episodes": episodes, "order_only_decisions": order_only, "n_decisions": int(lx.hours.size), "divergent_hours": divergent,
        "n_divergent_decisions": len(divergent), "n_differing_decisions": len(divergent) + order_only,
    }


def dense_time(ledger: Ledger, hour: int) -> str:
    return ledger.result.ledger["timestamp"][int(hour - ledger.h0)].isoformat()


def close_episode(current: dict[str, Any], lx: Ledger, ly: Ledger, *, end_hour: int | None = None) -> dict[str, Any]:
    """给一段补上终点（持仓方向重新相同的第一个决策点；到期末都没有重新相同记 None）与段内各决策日的权益变化、手续费。"""
    start = int(current["start_hour"])
    days = list(range(start, start + 24 * int(current["hours"]), 24))
    ex, fx = span_change(lx, days)
    ey, fy = span_change(ly, days)
    out = dict(current)
    out.update(
        last_hour=days[-1], end_hour=end_hour, end=None if end_hour is None else dense_time(lx, end_hour), days=int(current["hours"]),
        symbols=sorted(current["symbols"]), n_symbols=len(current["symbols"]), equity_x=ex, equity_y=ey, fees_x=fx, fees_y=fy,
    )
    out["equity_diff"] = ex - ey
    out["fees_diff"] = fx - fy
    return out


def effective_weights(state: bt.BacktestState, equity_dec: float, symbols: Sequence[str]) -> dict[str, float]:
    """一次决策之后「指令全部成交」的有效组合（决策权益单位）：有指令的合约取指令的目标权重，其余持仓取盯市权重。"""
    out: dict[str, float] = {}
    for j, pos in state.positions.items():
        if pos.qty != 0.0:
            out[symbols[j]] = pos.qty * pos.last_price / equity_dec
    for j, order in state.pending.items():
        out[symbols[j]] = order.target_notional / equity_dec
    return out


def counterfactual_hook(
    rules: bt.TradingRules, dense: bt.DensePanel, aux: Any, lookups: Mapping[str, Mapping[tuple[int, int], tuple[float, float]]], sink: list,
) -> Callable[..., None]:
    """回测器只读钩子（``run_backtest(..., decision_hook=...)``）：每个决策点在决策之前把账户状态复制一份，对 ``lookups`` 里的每一份
    分数表（本组 + 其他组）各算一次当次订单，只留下有效组合向量，副本随即丢弃——不改这条回放的任何状态。"""
    if (
        rules.crash_guard is not None or rules.phase20 or rules.calibration is not None or rules.decision_stride_days != 1 or not rules.phase10
        or rules.pred_ema_halflife_days is not None  # 阶段二十七 Track 1：只读钩子不配因果预测平滑（配了直接报错，不静默跳过）
    ):
        raise ValueError("只读钩子只在阶段十映射、且弱信号滤网 / 崩盘防线 / D1 校准 / 主动调仓日历都关闭的规则上有定义")

    def hook(i: int, now: datetime, state: bt.BacktestState, current: Sequence[int], targets: Mapping[int, tuple[float, str]], equity_dec: float) -> None:
        row: dict[str, Any] = {"hour_idx": i}
        for name, lookup in lookups.items():
            copy = state.copy()
            bt._phase10_decision(
                copy.positions, copy.pending, list(current), lookup, i, now, equity_dec, rules, list(copy.day_equity), dict(targets), dict.fromkeys(bt.COUNT_KEYS, 0),
                dense, [], [0, 0], aux=aux,
            )
            row[name] = effective_weights(copy, equity_dec, dense.symbols)
        sink.append(row)

    return hook


def l1(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """两个有效组合向量之差的 L1 范数（键取并集）。"""
    return math.fsum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def decompose(sink_x: Sequence[Mapping[str, Any]], sink_y: Sequence[Mapping[str, Any]], x: str, y: str, *, tol: float = 1e-12) -> list[dict[str, Any]]:
    """同一时点 2 × 2：``O(状态, 分数)`` 的差 ``T = O(X,X) − O(Y,Y)`` 分解为分数效应 ``A = O(X,X) − O(X,Y)`` 与状态效应
    ``B = O(X,Y) − O(Y,Y)``（另一路径 ``T = C + D``：``C = O(X,X) − O(Y,X)``、``D = O(Y,X) − O(Y,Y)``），交互 = 向量
    ``A − D`` 的 L1 范数。
    每个决策点返回各向量的 L1 范数与「纯分数 / 纯状态 / 都有」的分类；单步差额只描述，不加总。"""
    by_y = {int(row["hour_idx"]): row for row in sink_y}
    out: list[dict[str, Any]] = []
    for row in sink_x:
        hour = int(row["hour_idx"])
        other = by_y.get(hour)
        if other is None:
            continue
        o_xx, o_xy, o_yy, o_yx = row[x], row[y], other[y], other[x]
        keys = set(o_xx) | set(o_xy) | set(o_yy) | set(o_yx)
        total = {k: o_xx.get(k, 0.0) - o_yy.get(k, 0.0) for k in keys}
        score_a = {k: o_xx.get(k, 0.0) - o_xy.get(k, 0.0) for k in keys}
        state_b = {k: o_xy.get(k, 0.0) - o_yy.get(k, 0.0) for k in keys}
        residual = max((abs(total[k] - score_a[k] - state_b[k]) for k in keys), default=0.0)
        if residual > 1e-9:
            raise RuntimeError(f"2 × 2 分解不闭合（小时 {hour}：残差 {residual:.3e}）")
        norm_t, norm_a, norm_b = l1(o_xx, o_yy), l1(o_xx, o_xy), l1(o_xy, o_yy)
        interaction = math.fsum(abs(score_a[k] - (o_yx.get(k, 0.0) - o_yy.get(k, 0.0))) for k in keys)
        out.append({
            "hour_idx": hour, "total": norm_t, "score_at_x": norm_a, "state_at_y": norm_b, "state_at_x": l1(o_xx, o_yx), "score_at_y": l1(o_yx, o_yy),
            "interaction": interaction,
            "kind": "none" if norm_t <= tol else "pure_score" if norm_b <= tol else "pure_state" if norm_a <= tol else "both",
            "residual": residual,
        })
    return out


def summarize_decomposition(rows: Sequence[Mapping[str, Any]], *, tol: float = 1e-12) -> dict[str, Any]:
    """分解结果的汇总：有差异的决策点份额、各范数的均值 / 中位数、三类份额与交互不为零的份额。"""
    if not rows:
        return {"n_decisions": 0}
    picked = [row for row in rows if row["total"] > tol]

    def stats(key: str) -> dict[str, float | None]:
        values = np.asarray([row[key] for row in picked], dtype=np.float64)
        return {"mean": float(values.mean()) if values.size else None, "median": float(np.median(values)) if values.size else None}

    kinds = {kind: sum(1 for row in picked if row["kind"] == kind) for kind in ("pure_score", "pure_state", "both")}
    return {
        "n_decisions": len(rows), "n_differ": len(picked), "differ_share": len(picked) / len(rows),
        **{key: stats(key) for key in ("total", "score_at_x", "state_at_y", "state_at_x", "score_at_y", "interaction")},
        "kinds": kinds, "kind_shares": {kind: (count / len(picked) if picked else None) for kind, count in kinds.items()},
        "interaction_share": (sum(1 for row in picked if row["interaction"] > tol) / len(picked)) if picked else None,
    }


def leave_one_fold_out(dates: Sequence[str], returns: Mapping[str, np.ndarray], folds: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """逐折剔除敏感性：依次剔除一个测试折的日历日，用其余日收益重算各集成组的净夏普与极差（只描述，不是独立性证明）。"""
    rows: list[dict[str, Any]] = []
    for start, end in folds:
        keep = np.asarray([not (start <= day <= end) for day in dates], dtype=bool)
        sharpes = {group: bt.sharpe_of(np.asarray(values)[keep]) for group, values in returns.items()}
        finite = [v for v in sharpes.values() if v is not None and math.isfinite(v)]
        rows.append({"start": start, "end": end, "n_days": int(keep.sum()), "sharpes": sharpes, "range": max(finite) - min(finite) if finite else None})
    ranges = [row["range"] for row in rows if row["range"] is not None]
    low, high = int(np.argmin(ranges)), int(np.argmax(ranges))
    return {
        "folds": rows, "n_folds": len(rows), "min": ranges[low], "max": ranges[high], "argmin": rows[low]["start"][:7], "argmax": rows[high]["start"][:7],
        "median": float(np.median(ranges)),
    }

# --------------------------------------------------------------------------------------
# 复算：带只读钩子的重放对已入库的汇总与本地明细
# --------------------------------------------------------------------------------------
def fold_bounds(world: ai.World) -> list[tuple[str, str, str, str]]:
    """各测试折的 ``(起日, 止日, 起时刻, 止时刻)``。"""
    return [(fold.test_start.date().isoformat(), fold.test_end.date().isoformat(), fold.test_start.isoformat(), fold.test_end.isoformat()) for fold in world.folds]


def landed_summary(root: Path, run_id: str) -> dict[str, Any]:
    """一场已入库运行的汇总（独立 AI 线的入库目录）。"""
    return json.loads((root / AI_DIR / run_id / "summary.json").read_text(encoding="utf-8"))


def landed_view(root: Path, code: str, group: str) -> dict[str, Any]:
    """一条对象一个集成组的已入库口径：基准档净夏普 / 收益 / 损益三项 / 年化单边换手、逐日收益与六个单相位的净夏普。三个现役对象取
    各自运行目录的 ``summary.json``；``G2-0-new`` 没有落盘的逐小时账本，取 Phase 19 P0 重放的 ``p0_replay.json``。"""
    run_id = OBJECTS[code]["predictions"]
    if code != "G2-0-new":
        run = landed_summary(root, run_id)["runs"][group]
        level = run["levels"][BASE_TAG]
        return {
            "run_id": run_id, "source": "summary.json", "sharpe": float(level["metrics"]["sharpe"]), "total_return": float(level["metrics"]["total_return"]),
            "net": float(level["pnl"]["net"]), "fees": float(level["pnl"]["sum_fees"]), "funding": float(level["pnl"]["sum_funding"]),
            "turnover_annual": 12.0 * float(level["turnover"]["monthly_one_way_turnover"]),
            "daily_dates": [str(day) for day in level["daily_dates"]], "daily_returns": [float(v) for v in level["daily_returns"]],
            "max_drawdown": float(level["metrics"]["max_drawdown"]), "max_drawdown_hourly": float(level["metrics"]["max_drawdown_hourly"]),
            "phases": {hour: float(block["metrics"]["sharpe"]) for hour, block in run["phases"].items()},
        }
    data = json.loads((root / AI_DIR / P0_REPLAY).read_text(encoding="utf-8"))
    per = data["runs"]["p18_or_g2_0"]["aggregate"]["per_group"][group]
    level = per["levels"][BASE_TAG]
    return {
        "run_id": "p18_or_g2_0", "source": P0_REPLAY, "sharpe": float(level["sharpe"]), "total_return": float(level["total_return"]),
        "net": float(level["net"]), "fees": float(level["fees"]), "funding": float(level["funding"]), "turnover_annual": float(level["turnover_annual"]),
        "daily_dates": [str(day) for day in per["daily_dates"]], "daily_returns": [float(v) for v in per["daily_returns"]],
        "max_drawdown": float(level["max_drawdown"]), "max_drawdown_hourly": None,
        "phases": {hour: float(value) for hour, value in per["phases"].items()}, "rules": data["rules"],
    }


def rules_match(rules: bt.TradingRules, landed: Mapping[str, Any]) -> list[str]:
    """回测规则与 Phase 19 P0 重放登记的规则字典逐键比较（只比较登记了的键），返回取值不同的键。"""
    return sorted(key for key, value in landed.items() if getattr(rules, key, object()) != value)


def recent_sharpe(dates: Sequence[str], returns: Sequence[float], *, start: str = RECENT_START) -> float | None:
    """近期（``start`` 起的日历日）净夏普。"""
    picked = np.asarray([value for day, value in zip(dates, returns, strict=True) if day >= start], dtype=np.float64)
    return bt.sharpe_of(picked) if picked.size > 1 else None


def fold_returns(dates: Sequence[str], returns: Sequence[float], folds: Sequence[tuple[str, str, str, str]]) -> list[dict[str, Any]]:
    """逐折复利收益（按测试折的日历日切日收益）。"""
    out = []
    for index, (start, end, _, _) in enumerate(folds):
        picked = np.asarray([value for day, value in zip(dates, returns, strict=True) if start <= day <= end], dtype=np.float64)
        out.append({"fold": index, "start": start, "end": end, "n_days": int(picked.size), "compound": float(np.prod(1.0 + picked) - 1.0) if picked.size else None})
    return out


def view_metrics(evaluated: Mapping[str, Any], result: bt.BacktestResult, phases: Mapping[str, float], folds: Sequence[tuple[str, str, str, str]]) -> dict[str, Any]:
    """一条账本的复算口径：全期与近期净夏普、年化单边换手、日线与小时线最大回撤、损益三项、逐日收益、六个单相位与逐折复利收益。"""
    dates, returns, metrics = evaluated["daily_dates"], evaluated["daily_returns"], evaluated["metrics"]
    return {
        "sharpe": float(metrics["sharpe"]), "recent_sharpe": recent_sharpe(dates, returns), "total_return": float(metrics["total_return"]),
        "turnover_annual": 12.0 * float(evaluated["turnover"]["monthly_one_way_turnover"]),
        "max_drawdown": float(metrics["max_drawdown"]), "max_drawdown_hourly": float(metrics["max_drawdown_hourly"]),
        "net": float(result.pnl["net"]), "fees": float(result.pnl["sum_fees"]), "funding": float(result.pnl["sum_funding"]),
        "daily_dates": [str(day) for day in dates], "daily_returns": [float(v) for v in returns], "phases": {hour: float(v) for hour, v in phases.items()},
        "fold_returns": fold_returns(dates, returns, folds),
    }


def compare_with_landed(mine: Mapping[str, Any], landed: Mapping[str, Any], *, tol: float = 1e-9) -> dict[str, Any]:
    """重放口径对已入库口径：净夏普、收益、损益三项、年化单边换手、逐日收益的最大绝对差与六个单相位的净夏普；任何一项超出容差即报错。"""
    checks: dict[str, Any] = {}
    for key in ("sharpe", "total_return", "net", "fees", "funding", "turnover_annual"):
        diff = abs(float(mine[key]) - float(landed[key]))
        checks[key] = {"replay": float(mine[key]), "landed": float(landed[key]), "abs_diff": diff, "ok": diff <= tol}
    mine_days, landed_days = list(mine["daily_dates"]), list(landed["daily_dates"])
    first, second = np.asarray(mine["daily_returns"], dtype=np.float64), np.asarray(landed["daily_returns"], dtype=np.float64)
    if first.shape != second.shape or mine_days != landed_days:
        raise RuntimeError(f"重放的逐日收益与已入库的日历不一致（{first.size} 对 {second.size}）")
    daily = float(np.max(np.abs(first - second))) if first.size else 0.0
    checks["daily_returns.max_abs_diff"] = {"replay": daily, "landed": 0.0, "abs_diff": daily, "ok": daily <= tol}
    if set(mine["phases"]) != set(landed["phases"]):
        raise RuntimeError(f"单相位的集合不一致（{sorted(mine['phases'])} 对 {sorted(landed['phases'])}）")
    for hour in sorted(mine["phases"], key=int):
        diff = abs(float(mine["phases"][hour]) - float(landed["phases"][hour]))
        checks[f"phase_{hour}.sharpe"] = {"replay": float(mine["phases"][hour]), "landed": float(landed["phases"][hour]), "abs_diff": diff, "ok": diff <= tol}
    if not all(item["ok"] for item in checks.values()):
        raise RuntimeError(f"重放与已入库口径对不上（容差 {tol}）：{[name for name, item in checks.items() if not item['ok']]}")
    return {"passed": True, "n_checks": len(checks), "tol": tol, "max_abs_diff": max(item["abs_diff"] for item in checks.values()), "checks": checks}


def six_phase(
    dense: bt.DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    start: datetime, end: datetime, btc_ret: Mapping[date, float],
) -> dict[str, float]:
    """基准档上六个单相位的日频重放（与正式重放同一口径：``phase_hours`` 各一个完整回放，只取净夏普）。"""
    out: dict[str, float] = {}
    for hour in bt.PHASE_HOURS:
        result = bt.run_backtest(dense, dict(pools), preds, rules, cost, start=start, end=end, phase_hours=(hour,))
        out[str(hour)] = float(bt.evaluate(result, btc_ret=btc_ret)["metrics"]["sharpe"])
    return out


def local_ledger_view(
    root: Path, code: str, group: str, folds: Sequence[tuple[str, str, str, str]], *, initial_equity: float
) -> dict[str, Any] | None:
    """直接从本地逐小时账本（``ledger_base_<组>.csv``，UTC 23:00 的日权益）复算的净夏普、近期净夏普与逐折复利收益；
    ``G2-0-new`` 在统一 P0 回测器下没有落盘的逐小时账本（``p13a_base`` 目录里的账本是旧规则的），返回 None。"""
    if code == "G2-0-new":
        return None
    path = root / DETAILS / OBJECTS[code]["predictions"] / f"ledger_base_{group}.csv"
    if not path.exists():
        return None
    ledger = pl.read_csv(path, try_parse_dates=True).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    dates, daily = bt.daily_equity(ledger["timestamp"], ledger["equity"].to_numpy().astype(np.float64))
    returns = bt.daily_returns(daily, initial_equity=initial_equity).tolist()
    days = [day.isoformat() for day in dates]
    return {"path": path.relative_to(root).as_posix(), "n_hours": int(ledger.height), "sharpe": bt.sharpe_of(np.asarray(returns)), "recent_sharpe": recent_sharpe(days, returns),
            "fold_returns": fold_returns(days, returns, folds)}


def span_change(ledger: Ledger, hours: Sequence[int]) -> tuple[float, float]:
    """若干个决策日（各从 ``hour`` 的小时初到 ``hour + 23`` 的小时末）上的权益变化之和与手续费之和（初始净值单位）；窗口第一个决策点
    的前值取初始权益。"""
    last = ledger.h0 + ledger.equity.size - 1
    initial = float(ledger.result.rules.initial_equity)
    change = math.fsum(
        float(ledger.equity[min(h + 23, last) - ledger.h0]) - (initial if h <= ledger.h0 else float(ledger.equity[h - 1 - ledger.h0])) for h in hours
    )
    fees = math.fsum(math.fsum(ledger.fees[h - ledger.h0: min(h + 24, last + 1) - ledger.h0]) for h in hours)
    return change, fees


# --------------------------------------------------------------------------------------
# 份额、逐折首次分叉、钩子自检
# --------------------------------------------------------------------------------------
def stage_table(episodes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """分叉段按首次不同的环节汇总：新起段的段数份额、天数份额、权益变化差合计、|权益变化差| 合计与份额、手续费差合计（只描述）。"""
    fresh = [item for item in episodes if item["stage"] not in (CARRIED, UNLOCATED)]
    total_n, total_days = len(fresh), sum(int(item["days"]) for item in fresh)
    total_abs = math.fsum(abs(float(item["equity_diff"])) for item in fresh)
    rows = []
    for stage in (*STAGES, CARRIED, UNLOCATED):
        part = [item for item in episodes if item["stage"] == stage]
        if not part:
            continue
        abs_sum = math.fsum(abs(float(item["equity_diff"])) for item in part)
        days = sum(int(item["days"]) for item in part)
        counted = stage not in (CARRIED, UNLOCATED)
        rows.append({
            "stage": stage, "n_episodes": len(part), "episode_share": len(part) / total_n if counted and total_n else None, "days": days,
            "days_share": days / total_days if counted and total_days else None, "median_days": float(np.median([int(item["days"]) for item in part])),
            "max_days": max(int(item["days"]) for item in part), "equity_diff_sum": math.fsum(float(item["equity_diff"]) for item in part),
            "abs_equity_diff_sum": abs_sum, "abs_equity_diff_share": abs_sum / total_abs if counted and total_abs > 0.0 else None,
            "fees_diff_sum": math.fsum(float(item["fees_diff"]) for item in part),
        })
    return rows


def fold_first_divergence(
    found: Mapping[str, Any], lx: Ledger, dense: bt.DensePanel, folds: Sequence[tuple[str, str, str, str]]
) -> list[dict[str, Any]]:
    """每个测试折里两条账本第一次「持仓方向不同」的决策点：是不是从前一段延续下来的（折初即不同）、当次首次不同的环节，以及这一折里
    持仓方向不同的决策点数。"""
    started = {int(item["start_hour"]): item for item in found["episodes"]}
    rows = []
    for index, (start, end, first, last) in enumerate(folds):
        low, high = dense.hour_index(datetime.fromisoformat(first)), dense.hour_index(datetime.fromisoformat(last))
        hours = [hour for hour in found["divergent_hours"] if low <= hour <= high]
        row: dict[str, Any] = {"fold": index, "start": start, "end": end, "first_divergent": None, "carried": None, "stage": None, "n_divergent_decisions": len(hours)}
        if hours:
            episode = started.get(hours[0])
            row.update(first_divergent=dense_time(lx, hours[0]), carried=episode is None, stage=CARRIED if episode is None else episode["stage"])
        rows.append(row)
    return rows


def hook_self_check(sink: Sequence[Mapping[str, Any]], contracts: pl.DataFrame, group: str) -> dict[str, Any]:
    """钩子的自检：本组自己的分数在副本上算出的当次有效组合，与真实决策的有效订单组合（敞口追踪逐合约的 ``eff_w``，只看这个小时能
    成交的合约）逐合约一致（容差 1e-12）——对不上说明副本上的决策与真实决策不是同一套算法。"""
    truth: dict[int, dict[str, float]] = {}
    if contracts.height:
        for row in contracts.filter(pl.col("tradable")).iter_rows(named=True):
            truth.setdefault(int(row["hour_idx"]), {})[str(row["symbol"])] = float(row["eff_w"])
    worst, compared = 0.0, 0
    for item in sink:
        mine = item[group]
        for name, value in truth.get(int(item["hour_idx"]), {}).items():
            worst = max(worst, abs(mine.get(name, 0.0) - value))
            compared += 1
    if worst > 1e-12:
        raise RuntimeError(f"钩子里本组分数的当次订单与真实决策对不上（集成组 {group}，最大绝对差 {worst:.3e}）")
    return {"n_compared": compared, "max_abs_diff": worst, "ok": True}


# --------------------------------------------------------------------------------------
# 分数的分歧：早停轮、逐折预测幅度、集成组之间的预测差异
# --------------------------------------------------------------------------------------
def training_facts(members: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """各集成组逐折三个种子的早停轮（入库汇总里的集成员折训练诊断）：每折的轮数与极差、三个种子同一轮早停的折数。"""
    out: dict[str, Any] = {}
    for group, member in members.items():
        per_seed = member["member_folds"]
        folds = []
        for k in range(len(next(iter(per_seed.values())))):
            epochs = {seed: int(block[k]["best_epoch"]) for seed, block in per_seed.items()}
            folds.append({"fold": k, "best_epochs": epochs, "range": max(epochs.values()) - min(epochs.values()), "all_equal": len(set(epochs.values())) == 1})
        ranges = [item["range"] for item in folds]
        out[group] = {
            "seeds": sorted(per_seed), "folds": folds, "n_folds_equal": sum(item["all_equal"] for item in folds), "range_median": float(np.median(ranges)),
            "range_max": max(ranges),
        }
    return out


def _finite_stat(values: np.ndarray, fn: Callable[[np.ndarray], Any]) -> float | None:
    """只用有限值的统计量；一个有限值都没有返回 None。"""
    picked = values[np.isfinite(values)]
    return float(fn(picked)) if picked.size else None


def fold_magnitudes(world: ai.World, member: Mapping[str, Any], n_folds: int) -> list[dict[str, Any]]:
    """一个集成组逐折的预测幅度：该折测试行上原始预测与去均值分数的标准差（去均值按决策时点的横截面，与回测器 ``cs_demean`` 同一口径）。"""
    rows = np.asarray(member["rows"])
    raw = np.asarray(member["pred"], dtype=np.float64)
    demeaned = ai._demean_by_hour(world.table.hour_idx[rows], raw)
    out = []
    for k in range(n_folds):
        pick = np.asarray(member["fold_ids"]) == k
        out.append({
            "fold": k, "n_rows": int(pick.sum()), "raw_std": _finite_stat(raw[pick], np.std), "raw_abs_median": _finite_stat(np.abs(raw[pick]), np.median),
            "demeaned_std": _finite_stat(demeaned[pick], np.std), "demeaned_abs_median": _finite_stat(np.abs(demeaned[pick]), np.median),
            "demeaned_missing": int(np.isnan(demeaned[pick]).sum()),
        })
    return out


def score_dispersion(
    world: ai.World, members: Mapping[str, Mapping[str, Any]], *, entry: float, pairs: Sequence[tuple[str, str]] = PAIRS,
) -> dict[str, Any]:
    """集成组之间的预测分歧（同一批行上两两比较）：原始预测的相关系数与差的标准差、去均值分数方向相反的行占比、去均值分数对开仓
    门槛的跨越不同的行占比（一组过了门槛、另一组没过）。这是账本分叉的起点，只描述。"""
    out: dict[str, Any] = {}
    rows = np.asarray(next(iter(members.values()))["rows"])
    if not all(np.array_equal(rows, np.asarray(member["rows"])) for member in members.values()):
        raise ValueError("各集成组的行下标不一致，无法逐行比较预测")
    hours = world.table.hour_idx[rows]
    demeaned = {group: ai._demean_by_hour(hours, np.asarray(member["pred"], dtype=np.float64)) for group, member in members.items()}
    raw = {group: np.asarray(member["pred"], dtype=np.float64) for group, member in members.items()}
    for x, y in pairs:
        both = np.isfinite(demeaned[x]) & np.isfinite(demeaned[y])
        crossed = (np.abs(demeaned[x]) >= entry) != (np.abs(demeaned[y]) >= entry)
        out[f"{x}-{y}"] = {
            "n_rows": int(rows.size), "raw_corr": float(np.corrcoef(raw[x], raw[y])[0, 1]), "raw_diff_std": float(np.std(raw[x] - raw[y])),
            "demeaned_pairs": int(both.sum()), "opposite_sign_share": float(np.mean(demeaned[x][both] * demeaned[y][both] < 0.0)),
            "entry_cross_differs_share": float(np.mean(crossed[both])),
        }
    return out


# --------------------------------------------------------------------------------------
# 分叉实例的逐决策点对照表、四条对象的对齐核对
# --------------------------------------------------------------------------------------
def direction(quantity: float) -> str:
    return "多" if quantity > 0.0 else "空" if quantity < 0.0 else "空仓"


def instance_rows(lx: Ledger, ly: Ledger, episode: Mapping[str, Any], *, days: int) -> list[dict[str, Any]]:
    """一段分叉的前 ``days`` 个决策点逐合约对照：两条账本各自的分数、截面名次、状态机原始动作、资金费裁决、约束后目标权重、最终指令、
    成交数量变动与决策前后的持仓方向（只列这几天里持仓方向不同或指令不同的合约）。"""
    start = int(episode["start_hour"])
    rows: list[dict[str, Any]] = []
    for hour in range(start, start + 24 * min(days, int(episode["hours"])), 24):
        orders_x, orders_y = lx.orders(hour), ly.orders(hour)
        names = sorted(
            set(divergent_symbols(lx.timeline, ly.timeline, episode["symbols"], hour))
            | {name for name in set(orders_x) | set(orders_y) if orders_x.get(name) != orders_y.get(name)}
        )
        ranks_x, ranks_y = lx.ranks(hour), ly.ranks(hour)
        for name in names:
            row: dict[str, Any] = {"hour_idx": hour, "time": dense_time(lx, hour), "symbol": name}
            for side, ledger, orders, ranks in (("x", lx, orders_x, ranks_x), ("y", ly, orders_y, ranks_y)):
                trace = ledger.index.get(hour, {}).get(name)
                row[f"{side}_score"] = None if trace is None or not trace["has_score"] else float(trace["score"])
                row[f"{side}_rank"] = ranks.get(name)
                row[f"{side}_raw_kind"] = None if trace is None else trace["raw_kind"]
                row[f"{side}_filter"] = None if trace is None else trace["filter_action"]
                row[f"{side}_target"] = None if trace is None else float(trace["target_w"])
                order = orders.get(name)
                row[f"{side}_order"] = None if order is None else f"{order[0]} {order[1]:+.4f}"
                fill = ledger.fills.get((hour, name))
                row[f"{side}_fill"] = None if fill is None else f"{fill[0]} {fill[1]:+.6g}"
                row[f"{side}_held"] = f"{direction(quantity_at(ledger.timeline, name, hour - 1))}→{direction(quantity_at(ledger.timeline, name, hour))}"
            rows.append(row)
    return rows


def parquet_sigma(world: ai.World, path: Path, member: Mapping[str, Any]) -> np.ndarray:
    """组级预测文件里的 ``sigma_day`` 按主键对齐回样本表行序（与 :func:`src.indep_ai.pipeline.load_reused_groups` 同一种对齐）。"""
    table, rows = world.table, np.asarray(member["rows"])
    frame = pl.read_parquet(path, columns=list(ai.PREDICTION_COLUMNS))
    keys = pl.DataFrame({
        "timestamp": pl.Series([table.start + int(hour) * ai.HOUR for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
        "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": np.asarray(member["fold_ids"]), "_order": np.arange(rows.size, dtype=np.int64),
    })
    aligned = keys.join(frame, on=["timestamp", "symbol", "fold"], how="left").sort("_order")
    if aligned.height != rows.size or aligned["sigma_day"].null_count() or aligned["y_hat"].null_count():
        raise ValueError(f"{path.as_posix()} 的主键与当前样本表对不齐")
    return aligned["sigma_day"].to_numpy().astype(np.float64)


def check_alignment(
    world: ai.World, params: Mapping[str, ai.AiParams], members: Mapping[str, Mapping[str, Mapping[str, Any]]], sources: Mapping[str, Path],
) -> dict[str, Any]:
    """四条对象的对齐核对（登记 2.1；任何一项不符即报错）：``data / universe / folds / window`` 四段逐键一致、面板右端早于封存起点且时区为 UTC、
    预测里的合约落在当月币池内、四条对象的行下标与折号逐位相同、``sigma_day`` 与样本表逐位相同、``G3F3`` 与 ``G3F3-db06`` 的预测逐位相同。"""
    codes = list(params)
    reference = codes[0]
    sections = ("data", "universe", "folds", "window")
    signatures = {code: ai._flatten({key: value for key, value in ai._reuse_signature(item).items() if key in sections}) for code, item in params.items()}
    for code in codes:
        differing = sorted(key for key in signatures[reference].keys() | signatures[code].keys() if signatures[reference].get(key) != signatures[code].get(key))
        if differing:
            raise ValueError(f"{reference} 与 {code} 的配置在 data / universe / folds / window 里有 {len(differing)} 个键不一致：{differing}")
    for code, item in params.items():
        if item.sealed_from is None or item.data_end >= item.sealed_from:
            raise ValueError(f"{code} 的面板右端 {item.data_end} 不早于封存起点 {item.sealed_from}")
        if item.data_end.tzinfo is None or item.data_end.utcoffset() != timedelta(0):
            raise ValueError(f"{code} 的面板右端不是 UTC 时刻")
    table, pools = world.table, world.universe.pools
    stamps, index_of = sorted(pools), {symbol: j for j, symbol in enumerate(table.symbols)}
    rows = np.asarray(members[reference][GROUPS[0]]["rows"])
    fold_ids = np.asarray(members[reference][GROUPS[0]]["fold_ids"])
    hour_pool = {
        int(hour): np.asarray([index_of[s] for s in pools[stamps[bisect.bisect_right(stamps, table.start + int(hour) * ai.HOUR) - 1]] if s in index_of], dtype=np.int64)
        for hour in np.unique(table.hour_idx[rows])
    }
    out: dict[str, Any] = {"config_sections": list(sections), "n_rows": int(rows.size), "n_folds": int(fold_ids.max()) + 1, "y_true_missing": int(np.isnan(table.y[rows]).sum()),
                           "panel_end": params[reference].data_end.isoformat(), "sealed_from": params[reference].sealed_from.isoformat(), "objects": {}}
    for code in codes:
        entry: dict[str, Any] = {"predictions": OBJECTS[code]["predictions"], "sha256": {}, "groups": {}}
        for group, member in members[code].items():
            if not np.array_equal(rows, np.asarray(member["rows"])) or not np.array_equal(fold_ids, np.asarray(member["fold_ids"])):
                raise ValueError(f"{code} 的集成组 {group} 的行下标或折号与 {reference} 不一致")
            hours, symbols = table.hour_idx[rows], table.symbol_idx[rows]
            for hour, pool in hour_pool.items():
                picked = symbols[hours == hour]
                if picked.size and not bool(np.isin(picked, pool).all()):
                    raise ValueError(f"{code} 的集成组 {group} 在小时 {hour} 里有合约不在当月币池内")
            sigma = parquet_sigma(world, sources[code] / f"predictions_{group}.parquet", member)
            if not np.array_equal(sigma, table.sigma_day[rows], equal_nan=True):
                raise ValueError(f"{code} 的集成组 {group} 的 sigma_day 与样本表不逐位相同")
            if not np.isfinite(np.asarray(member["pred"], dtype=np.float64)).all():
                raise ValueError(f"{code} 的集成组 {group} 的 y_hat 有非有限值")
            entry["groups"][group] = {"n_rows": int(rows.size), "y_hat_finite": True, "sigma_identical": True, "in_pool": True}
        for group in GROUPS:
            path = sources[code] / f"predictions_{group}.parquet"
            entry["sha256"][path.name] = ai.sha256_file(path)
        out["objects"][code] = entry
    for group in GROUPS:
        if not np.array_equal(np.asarray(members["G3F3"][group]["pred"]), np.asarray(members["G3F3-db06"][group]["pred"])):
            raise ValueError(f"G3F3 与 G3F3-db06 的集成组 {group} 预测不逐位相同")
    out["g3f3_identical"] = True
    return out


# --------------------------------------------------------------------------------------
# 一条对象的诊断（登记 2.2 的四步）；任何对账不过即报错
# --------------------------------------------------------------------------------------
def same_result(first: bt.BacktestResult, second: bt.BacktestResult) -> bool:
    """两次重放的逐小时账本、成交明细与计数是否逐位相同（带钩子的重放对不带钩子的重放）。"""
    return bool(np.array_equal(first.equity, second.equity) and first.ledger.equals(second.ledger) and first.fills.equals(second.fills) and first.counts == second.counts)


def annotate_episodes(
    episodes: list[dict[str, Any]], x: str, y: str, folds: Sequence[tuple[str, str, str, str]], training: Mapping[str, Any], magnitudes: Mapping[str, Any],
) -> None:
    """给每段补上所在折、该折两个集成组三个种子的早停轮与两组该折的预测幅度。"""
    starts = [item[0] for item in folds]
    for episode in episodes:
        k = max(index for index, start in enumerate(starts) if start <= episode["start"][:10])
        episode["fold"] = k
        for side, group in (("x", x), ("y", y)):
            episode[f"{side}_group"] = group
            episode[f"{side}_best_epochs"] = [training[group]["folds"][k]["best_epochs"][seed] for seed in training[group]["seeds"]]
            episode[f"{side}_raw_std"], episode[f"{side}_demeaned_std"] = magnitudes[group][k]["raw_std"], magnitudes[group][k]["demeaned_std"]


def day_diff_rows(found: Mapping[str, Any], lx: Ledger, ly: Ledger) -> list[dict[str, Any]]:
    """每个持仓方向不同的决策点一行：所在分叉段、首次不同的环节、涉及币种与这一天的权益变化差 / 手续费差（只描述）。"""
    owners = {hour: episode for episode in found["episodes"] for hour in range(int(episode["start_hour"]), int(episode["last_hour"]) + 24, 24)}
    rows = []
    for hour in found["divergent_hours"]:
        episode = owners[hour]
        ex, fx = span_change(lx, [hour])
        ey, fy = span_change(ly, [hour])
        rows.append({
            "hour_idx": hour, "time": dense_time(lx, hour), "episode_start": episode["start"], "stage": episode["stage"], "fold": episode.get("fold"),
            "symbols": " ".join(divergent_symbols(lx.timeline, ly.timeline, episode["symbols"], hour)),
            "equity_x": ex, "equity_y": ey, "equity_diff": ex - ey, "fees_x": fx, "fees_y": fy, "fees_diff": fx - fy,
        })
    return rows


def _first_difference(mine: Sequence[float], landed: Sequence[float], dates: Sequence[str]) -> str:
    """两列逐日收益第一个不同的日历日与两边的取值（对账不过时定位第一个不同点）。"""
    for day, a, b in zip(dates, mine, landed, strict=False):
        if a != b:
            return f"{day}（重放 {a!r} 对入库 {b!r}）"
    return "无"


def diagnose_object(
    root: Path, world: ai.World, code: str, params: ai.AiParams, rules: bt.TradingRules, members: Mapping[str, Mapping[str, Any]], *,
    detail_dir: Path | None = None, instances: bool = False, log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """一条对象的全部诊断：三个集成组各自复算（官方重放对入库汇总与本地明细、带钩子的重放对官方重放逐位相同、六个单相位），再三对组的
    分叉段、逐折首次分叉、同一时点 2 × 2、逐折剔除；``instances`` 为真时另出 |权益变化差| 最大的三段的逐决策点对照表。"""
    source = root / DETAILS / OBJECTS[code]["predictions"]
    pools, dense, start, end = world.universe.pools, world.dense, world.oos_start, world.oos_end
    cost, folds = params.cost.levels[BASE_TAG], fold_bounds(world)
    preds = {group: predictions_of(world, member) for group, member in members.items()}
    lookups = {group: preds[group].lookup() for group in GROUPS}
    out: dict[str, Any] = {
        "code": code, "run_id": OBJECTS[code]["predictions"], "groups": {}, "pairs": {},
        "rules": {key: getattr(rules, key) for key in ("entry_thresh", "exit_thresh", "rebalance_deadband", "deadband_post_scale", "order_risk_review",
                                                       "order_review_conservative", "funding_filter_24h_cap", "weight_state_mode", "net_exposure_cap",
                                                       "portfolio_vol_target_ann", "max_gross_leverage", "max_single_weight", "signal_mode")},
    }
    ledgers, evaluated, sinks = {}, {}, {}
    for group in GROUPS:
        landed = landed_view(root, code, group)
        if "rules" in landed and rules_match(rules, landed["rules"]):
            raise RuntimeError(f"{code} 的回测规则与 {P0_REPLAY} 登记的规则不一致：{rules_match(rules, landed['rules'])}")
        plain = traced_replay(dense, pools, preds[group], rules, cost, start=start, end=end, aux=world.aux)  # 官方重放：带只读决策追踪，不带钩子
        reconciliation = None
        if code != "G2-0-new":  # 有落盘的逐小时账本：另与入库汇总及本地成交 / 账本明细逐项对账（阶段十六的 24 项口径）
            fills, ledger = tv.read_local_details(source, group)
            reconciliation = tv.reconcile(plain, landed_summary(root, out["run_id"])["runs"][group]["levels"][BASE_TAG], fills=fills, ledger=ledger)
            if not reconciliation["passed"]:
                failed = [name for name, item in reconciliation["checks"].items() if not item["ok"]]
                raise RuntimeError(f"{code} 的集成组 {group} 重放与入库汇总 / 本地明细对不上：{failed}")
        sink, exposure = [], bt.ExposureTrace()
        hooked = bt.run_backtest(  # 带钩子与敞口追踪的重放：必须与官方重放逐位相同
            dense, dict(pools), preds[group], rules, cost, start=start, end=end, aux=world.aux, exposure_trace=exposure, decision_trace=[],
            decision_hook=counterfactual_hook(rules, dense, world.aux, lookups, sink),
        )
        if not same_result(plain, hooked):
            raise RuntimeError(f"{code} 的集成组 {group}：带钩子的重放与不带钩子的重放不逐位相同")
        self_check = hook_self_check(sink, exposure.frames()["contracts"], group)
        phases = six_phase(dense, pools, preds[group], rules, cost, start=start, end=end, btc_ret=world.btc_ret)
        evaluated[group] = bt.evaluate(plain, btc_ret=world.btc_ret, with_series=True)
        mine = view_metrics(evaluated[group], plain, phases, folds)
        comparison = compare_with_landed(mine, landed)
        if code == "G2-0-new" and comparison["checks"]["daily_returns.max_abs_diff"]["abs_diff"] != 0.0:
            day = _first_difference(mine["daily_returns"], landed["daily_returns"], mine["daily_dates"])
            raise RuntimeError(f"{code} 的集成组 {group}：重放的日收益与 {P0_REPLAY} 不逐位相同，第一个不同点 {day}")
        ledgers[group] = make_ledger(group, hooked, dense, dense.hour_index(start), exposure.frames()["contracts"])
        sinks[group] = sink
        if log is not None:
            log(f"{code} {group}: 对标 {comparison['n_checks']} 项通过（最大绝对差 {comparison['max_abs_diff']:.1e}），带钩子重放逐位相同")
        out["groups"][group] = {
            "landed": landed, "mine": mine, "comparison": {
                "passed": comparison["passed"], "n_checks": comparison["n_checks"], "tol": comparison["tol"], "max_abs_diff": comparison["max_abs_diff"],
                "phase_max_abs_diff": max(abs(check["abs_diff"]) for name, check in comparison["checks"].items() if name.startswith("phase_")),
            },
            "local_ledger": local_ledger_view(root, code, group, folds, initial_equity=rules.initial_equity),
            "reconciliation": None if reconciliation is None else {"passed": reconciliation["passed"], "n_checks": reconciliation["n_checks"]},
            "hooked_identical": True, "hook_self_check": self_check,
            "counts": dict(plain.counts), "n_hook_decisions": len(sink),
        }
    symbols = held_symbols(ledgers)
    training = {group: training_facts({group: members[group]})[group] for group in GROUPS}
    magnitudes = {group: fold_magnitudes(world, members[group], len(folds)) for group in GROUPS}
    out["training"] = training
    out["magnitudes"] = magnitudes
    out["score_dispersion"] = score_dispersion(world, members, entry=rules.entry_thresh)
    out["leave_one_fold_out"] = leave_one_fold_out(
        evaluated[GROUPS[0]]["daily_dates"], {group: np.asarray(evaluated[group]["daily_returns"], dtype=np.float64) for group in GROUPS}, [(f[0], f[1]) for f in folds]
    )
    pool_pairs = []
    for x, y in PAIRS:
        found = find_episodes(ledgers[x], ledgers[y], symbols)
        annotate_episodes(found["episodes"], x, y, folds, training, magnitudes)
        decomposition = decompose(sinks[x], sinks[y], x, y)
        before_differs = {hour + 24 for hour in found["divergent_hours"]}  # 决策之前持仓方向已经不同的决策点
        inside = [row for row in decomposition if row["hour_idx"] in before_differs]
        outside = [row for row in decomposition if row["hour_idx"] not in before_differs]
        days = day_diff_rows(found, ledgers[x], ledgers[y])
        pair: dict[str, Any] = {
            "x": x, "y": y, "n_decisions": found["n_decisions"], "n_differing_decisions": found["n_differing_decisions"],
            "n_divergent_decisions": found["n_divergent_decisions"], "order_only_decisions": found["order_only_decisions"],
            "n_episodes": len(found["episodes"]), "n_fresh": sum(item["fresh"] for item in found["episodes"]),
            "days_divergent": sum(item["days"] for item in found["episodes"]), "median_days": float(np.median([item["days"] for item in found["episodes"]])) if found["episodes"] else None,
            "max_days": max((item["days"] for item in found["episodes"]), default=0),
            "episode_days": [int(item["days"]) for item in found["episodes"]],  # 全部段的段长（天）：首页三对合在一起取中位
            "stages": stage_table(found["episodes"]),
            "fold_first": fold_first_divergence(found, ledgers[x], dense, folds),
            "decomposition": {"state_divergent": summarize_decomposition(inside), "state_equal": summarize_decomposition(outside), "all": summarize_decomposition(decomposition)},
            "top_episodes": sorted(found["episodes"], key=lambda item: -abs(item["equity_diff"]))[:TOP_INSTANCES * 4],
        }
        pool_pairs.extend((f"{x}-{y}", item) for item in sorted(found["episodes"], key=lambda item: -abs(item["equity_diff"]))[:TOP_INSTANCES])
        if detail_dir is not None:
            write_details(detail_dir, code, x, y, found, days, decomposition)
        out["pairs"][f"{x}-{y}"] = pair
    if instances:
        out["instances"] = [
            {**{key: item[key] for key in ("start", "end", "fresh", "stage", "days", "symbols", "equity_diff", "fees_diff", "fold")}, "pair": name,
             "x_best_epochs": item["x_best_epochs"], "y_best_epochs": item["y_best_epochs"], "x_raw_std": item["x_raw_std"], "y_raw_std": item["y_raw_std"],
             "x_demeaned_std": item["x_demeaned_std"], "y_demeaned_std": item["y_demeaned_std"]}
            for name, item in sorted(pool_pairs, key=lambda pair: -abs(pair[1]["equity_diff"]))[:TOP_INSTANCES]
        ]
        for rank, (name, item) in enumerate(sorted(pool_pairs, key=lambda pair: -abs(pair[1]["equity_diff"]))[:TOP_INSTANCES], start=1):
            x, y = name.split("-")
            out["instances"][rank - 1]["rows"] = instance_rows(ledgers[x], ledgers[y], item, days=INSTANCE_DAYS)
    return out


def write_details(
    detail_dir: Path, code: str, x: str, y: str, found: Mapping[str, Any], days: Sequence[Mapping[str, Any]], decomposition: Sequence[Mapping[str, Any]],
) -> None:
    """一对组的逐段 / 逐决策点 / 2 × 2 明细写 CSV（本地 ``outputs/``，不入库）。"""
    detail_dir.mkdir(parents=True, exist_ok=True)
    episodes = [
        {
            **{key: value for key, value in item.items() if key not in ("symbols", "x_best_epochs", "y_best_epochs")}, "symbols": " ".join(item["symbols"]),
            "x_best_epochs": "/".join(str(v) for v in item["x_best_epochs"]), "y_best_epochs": "/".join(str(v) for v in item["y_best_epochs"]),
        }
        for item in found["episodes"]
    ]
    if episodes:
        pl.DataFrame(episodes, orient="row").write_csv(detail_dir / f"episodes_{code}_{x}_{y}.csv")
    if days:
        pl.DataFrame(list(days), orient="row").write_csv(detail_dir / f"days_{code}_{x}_{y}.csv")
    if decomposition:
        pl.DataFrame(list(decomposition), orient="row").write_csv(detail_dir / f"decomposition_{code}_{x}_{y}.csv")


def load_object_inputs(root: Path, codes: Sequence[str], world: ai.World) -> tuple[dict[str, ai.AiParams], dict[str, Path], dict[str, dict[str, Any]]]:
    """正式路径的输入：各对象的配置参数、回测规则、组级预测目录与已按主键对齐到当前样本表的三个集成组预测（六段配置逐键核对 + 完整性
    校验）。"""
    params = {code: object_params(root, code) for code in codes}
    rules = {code: object_rules(root, code) for code in codes}
    sources = {code: root / DETAILS / OBJECTS[code]["predictions"] for code in codes}
    members = {code: load_groups(world, params[code], sources[code]) for code in codes}
    return params, rules, sources, members


def locate(stages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """按份额给出最有证据的原因：只有一个环节同时占新起段数与 |权益变化差| 的半数以上才记「定位到它」，否则如实记「尚无法定位」；
    另报两项各自的榜首环节。"""
    counted = [row for row in stages if row["episode_share"] is not None]
    if not counted:
        return {"verdict": "无分叉段", "top_by_episodes": None, "top_by_abs_equity_diff": None}
    by_n = max(counted, key=lambda row: row["n_episodes"])
    by_abs = max(counted, key=lambda row: row["abs_equity_diff_sum"])
    located = by_n["stage"] == by_abs["stage"] and by_n["episode_share"] > 0.5 and by_n["abs_equity_diff_share"] is not None and by_n["abs_equity_diff_share"] > 0.5
    return {
        "verdict": by_n["stage"] if located else UNLOCATED_VERDICT,
        "top_by_episodes": {"stage": by_n["stage"], "episode_share": by_n["episode_share"], "abs_equity_diff_share": by_n["abs_equity_diff_share"]},
        "top_by_abs_equity_diff": {"stage": by_abs["stage"], "episode_share": by_abs["episode_share"], "abs_equity_diff_share": by_abs["abs_equity_diff_share"]},
    }


def build_divergence_report(
    root: Path, world: ai.World, codes: Sequence[str], params: Mapping[str, ai.AiParams], rules: Mapping[str, bt.TradingRules],
    sources: Mapping[str, Path], members: Mapping[str, Mapping[str, Any]], *, detail_dir: Path | None = None, instances_for: str = "G3F3-db06",
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """P0-A 的全部诊断：四条对象先做对齐核对，再逐条诊断（登记 2.2 的四步）；``detail_dir`` 给出时逐段 / 逐决策点明细写到那里（本地
    ``outputs/``，不入库）。汇总里的每个数字都来自这里的重放，对账不过即报错、不出报告。"""
    alignment = check_alignment(world, params, members, sources)
    objects = {
        code: _compact(
            diagnose_object(root, world, code, params[code], rules[code], members[code], detail_dir=detail_dir, instances=code == instances_for, log=log)
        )
        for code in codes
    }
    return {
        "stage": STAGE, "window": {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_folds": len(world.folds),
                                   "n_days": objects[codes[0]]["groups"][GROUPS[0]]["landed"]["n_days"]},
        "alignment": alignment, "objects": objects, "instances_for": instances_for, "instances": objects[instances_for].get("instances", []) if instances_for in objects else [],
        "verdicts": {code: {pair: locate(item["stages"]) for pair, item in objects[code]["pairs"].items()} for code in codes},
    }


def _compact(item: dict[str, Any]) -> dict[str, Any]:
    """入库汇总不带逐日收益序列（逐日收益只在复算时比较过，留在本地账本与入库汇总里），只留天数。"""
    out = dict(item)
    out["groups"] = {
        group: {
            **entry,
            "landed": {key: value for key, value in entry["landed"].items() if key not in ("daily_dates", "daily_returns")} | {"n_days": len(entry["landed"]["daily_returns"])},
            "mine": {key: value for key, value in entry["mine"].items() if key not in ("daily_dates", "daily_returns")},
        }
        for group, entry in item["groups"].items()
    }
    return out


# --------------------------------------------------------------------------------------
# 报告（Markdown；全部数字由汇总字典插值）
# --------------------------------------------------------------------------------------
DASH = "—"


def _num(value: Any, digits: int = 4) -> str:
    """定宽小数；None / 非有限记「—」。"""
    return DASH if value is None or not math.isfinite(float(value)) else f"{float(value):.{digits}f}"


def _signed(value: Any, digits: int = 4) -> str:
    """带正号的差值文本。"""
    return DASH if value is None or not math.isfinite(float(value)) else ("+" if float(value) > 0 else "") + f"{float(value):.{digits}f}"


def _share(value: Any, digits: int = 1) -> str:
    """份额文本；None 记「—」。"""
    return DASH if value is None or not math.isfinite(float(value)) else f"{100.0 * float(value):.{digits}f}%"


def _table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Markdown 表（单元格里的竖线与换行替换掉）。"""
    clean = lambda cell: DASH if cell is None else str(cell).replace("|", "/").replace("\n", " ")  # noqa: E731
    return [
        "| " + " | ".join(clean(cell) for cell in header) + " |", "| " + " | ".join(":---" for _ in header) + " |",
        *("| " + " | ".join(clean(cell) for cell in row) + " |" for row in rows),
    ]


def _pair_label(pair: str) -> str:
    return pair.replace("-", "–")


def _ratio_of_sums(parts: Sequence[Mapping[str, Any]], kinds: Sequence[str]) -> float | None:
    """若干分解汇总里某些类别的决策点数之和占有差异决策点数之和的份额。"""
    total = sum(part.get("n_differ", 0) for part in parts)
    return math.fsum(part.get("kinds", {}).get(kind, 0) for part in parts for kind in kinds) / total if total else None


def _md_overview(data: Mapping[str, Any]) -> list[str]:
    """首页：直答「种子差异主要在哪一步被放大」。"""
    rows = []
    for code, item in data["objects"].items():
        landed = [item["groups"][group]["landed"]["sharpe"] for group in GROUPS]
        pairs = item["pairs"]
        share = sum(pair["n_differing_decisions"] for pair in pairs.values()) / max(1, sum(pair["n_decisions"] for pair in pairs.values()))
        days = sum(pair["days_divergent"] for pair in pairs.values()) / max(1, sum(pair["n_decisions"] for pair in pairs.values()))
        stages: dict[str, int] = {}
        for pair in pairs.values():
            for stage in pair["stages"]:
                if stage["episode_share"] is not None:
                    stages[stage["stage"]] = stages.get(stage["stage"], 0) + stage["n_episodes"]
        total_episodes = sum(stages.values())
        top = max(stages, key=stages.get) if stages else DASH
        divergent = [pair["decomposition"]["state_divergent"] for pair in pairs.values()]
        equal = [pair["decomposition"]["state_equal"] for pair in pairs.values()]
        rows.append({
            "code": code, "sharpes": landed, "range": max(landed) - min(landed), "differing": share, "days": days,
            "episodes": sum(pair["n_episodes"] for pair in pairs.values()),
            "top_stage": top, "top_stage_share": stages[top] / total_episodes if total_episodes else None,
            "median_days": float(np.median([days for pair in pairs.values() for days in pair["episode_days"]])) if any(pair["episode_days"] for pair in pairs.values()) else 0.0,
            "max_days": max(pair["max_days"] for pair in pairs.values()),
            "state_share": _ratio_of_sums(divergent, ("pure_state", "both")),
            "norm_ratio": float(np.mean([part["state_at_y"]["mean"] / part["score_at_x"]["mean"] for part in divergent if part.get("score_at_x", {}).get("mean")])),
            "equal_pure_state": _ratio_of_sums(equal, ("pure_state",)),
            "entry_cross": min(block["entry_cross_differs_share"] for block in item["score_dispersion"].values()),
            "same_epoch": min(item["training"][group]["n_folds_equal"] for group in GROUPS),
        })
    lines = [
        "## 1. 首页直答：种子差异主要在哪一步被放大",
        "",
        "四条对象各自的三个集成组（每组 3 个种子、原始预测等权平均）在同一份预测规则下的账本被逐决策点对齐。下表先给出每条对象的盘子：",
        "",
    ]
    lines += _table(
        ["对象", "三组净夏普（入库，基准档）", "极差", "分歧决策点份额¹", "持仓方向不同的天数份额", "分叉段²"],
        [[row["code"], " / ".join(_num(v) for v in row["sharpes"]), _num(row["range"]), _share(row["differing"]), _share(row["days"]), row["episodes"]] for row in rows],
    )
    lines += ["", "¹ 两条账本这一刻的指令不同、或这一小时结束后持仓方向向量不同的决策点，三对组合计。", "² 连续若干决策点上持仓方向向量都不同的极大区间，三对组合计。", ""]
    for row in rows:
        verdicts = data["verdicts"][row["code"]]
        text = "、".join(f"{_pair_label(pair)}「{verdicts[pair]['verdict']}」" for pair in data["objects"][row["code"]]["pairs"])
        lines.append(f"- **{row['code']}**：三对组的定位结论是 {text}。")
    lines += ["", "证据链（三对组合计；全部只描述）：", ""]
    lines += _table(
        ["对象", "新起段数最多的环节（段数份额）", "段长中位 / 最长（天，三对的段合在一起）", "持仓方向已不同时：状态效应的决策点份额³", "‖B‖ 均值 ÷ ‖A‖ 均值⁴",
         "持仓方向相同但权重不同：纯状态的决策点份额⁵", "对开仓门槛的跨越不同的行（组间，三对里最小）", "三个种子同一轮早停的折数（三组里最少）"],
        [[row["code"], f"{row['top_stage']}（{_share(row['top_stage_share'])}）", f"{_num(row['median_days'], 1)} / {row['max_days']}", _share(row["state_share"]),
          _num(row["norm_ratio"], 2), _share(row["equal_pure_state"]), _share(row["entry_cross"]), f"{row['same_epoch']} / {data['window']['n_folds']}"] for row in rows],
    )
    lines += [
        "", "³ 决策之前两条账本的持仓方向已经不同的决策点里，换成本组的分数、状态不变时当次订单仍然不同的（纯状态 + 都有）。"
        "⁴ 这些决策点上状态效应向量与分数效应向量的 L1 范数均值之比（三对组的均值）。"
        "⁵ 决策之前持仓方向相同、但当次订单不同的决策点里，两组分数互换后订单不变、只是持仓数量 / 权益路径不同的（纯状态）。", "",
    ]
    return lines


def _md_recompute(data: Mapping[str, Any]) -> list[str]:
    """第 2 步之前的第 1 步：复算——重放对入库汇总、本地明细、带钩子的重放与六个单相位。"""
    rows = []
    for code, item in data["objects"].items():
        for group in GROUPS:
            entry = item["groups"][group]
            rows.append([
                code, group, _num(entry["landed"]["sharpe"]), _num(entry["mine"]["sharpe"]), _num(entry["comparison"]["max_abs_diff"], 12), entry["comparison"]["n_checks"],
                DASH if entry["local_ledger"] is None else _num(entry["local_ledger"]["sharpe"]),
                DASH if entry["reconciliation"] is None else f"{entry['reconciliation']['n_checks']} 项通过",
                "逐位相同" if entry["hooked_identical"] else "不同", f"{entry['hook_self_check']['n_compared']} 个合约权重，最大差 {entry['hook_self_check']['max_abs_diff']:.1e}",
                _num(entry["comparison"]["phase_max_abs_diff"], 12),
            ])
    lines = [
        "## 2. 复算：带只读钩子的重放对已入库口径", "",
        "每个集成组各做三次基准档（8 bp）重放：**官方重放**（带只读决策追踪，不带钩子）对入库汇总与本地逐小时账本 / 成交明细逐项对账；"
        "**带钩子的重放**（同一时点 2 × 2 用的钩子 + 敞口追踪）对官方重放逐位比较；**六个单相位**用同一份预测各重放一次。净夏普容差 1e-9，"
        "任何一项不过即报错、不出报告。",
        "",
    ]
    lines += _table(
        ["对象", "组", "入库净夏普", "重放净夏普", "最大绝对差", "对标项数", "本地账本复算净夏普", "本地明细对账", "带钩子重放", "钩子自检", "六相位净夏普最大差"],
        rows,
    )
    lines += [
        "",
        "本地账本复算 = 直接从 `ledger_base_<组>.csv` 的 UTC 23:00 日权益经锁定裁判层重算；"
        "`G2-0-new` 没有落盘的逐小时账本（Phase 19 的 P0 重放只留了日收益），它的对标是重放的日收益对 `p0_replay.json` 的日收益逐位比较、"
        "六个单相位的净夏普与登记的规则字典逐键比较。",
        "",
    ]
    return lines


def _md_alignment(data: Mapping[str, Any]) -> list[str]:
    """对齐核对。"""
    item = data["alignment"]
    lines = [
        "## 3. 对齐核对", "",
        f"- 四条对象的 `data / universe / folds / window` 四段逐键一致（{'、'.join(item['config_sections'])}）；面板右端 {item['panel_end']} 早于封存起点 "
        f"{item['sealed_from']}，时区为 UTC；",
        f"- 样本外币池窗口 {item['n_rows']:,} 行、{item['n_folds']} 折；四条对象十二条账本的行下标与折号逐位相同；预测里的合约全部落在当月币池内；"
        f"`sigma_day` 与样本表逐位相同；`y_hat` 全部有限；`y_true` 缺失 {item['y_true_missing']:,} 行；",
        f"- `G3F3` 与 `G3F3-db06` 的三个集成组预测逐位相同：{'是' if item.get('g3f3_identical') else '否'}。",
        "",
        "组级预测文件的 SHA-256：", "",
    ]
    lines += _table(["对象", "预测目录"] + [f"集成组 {group}" for group in GROUPS],
                    [[code, entry["predictions"], *(entry["sha256"][f"predictions_{group}.parquet"][:16] for group in GROUPS)] for code, entry in item["objects"].items()])
    return lines + [""]


def _md_episodes(data: Mapping[str, Any]) -> list[str]:
    """第 2 步：分叉段与首次不同的环节（份额）。"""
    lines = [
        "## 4. 分叉段与首次不同的环节", "",
        "**分歧决策点** = 两条账本这一刻的指令不同、或这一小时结束后持仓方向向量不同；**分叉段** = 连续若干决策点上持仓方向向量都不同的极大区间；"
        "新起段按固定顺序取第一个不同的环节（分数过开仓门槛 / 分数过平仓门槛 / 分数触发调仓 / 资金费过滤 / 账户级缩放 / 死区抑制 / 订单复核 / 成交）。"
        "段内权益变化差与手续费差是初始净值单位，只描述，不跨段相加成因果。",
        "",
    ]
    for code, item in data["objects"].items():
        lines += [f"### {code}", ""]
        rows = []
        for pair, block in item["pairs"].items():
            rows.append([
                _pair_label(pair), block["n_decisions"], f"{block['n_differing_decisions']}（{_share(block['n_differing_decisions'] / block['n_decisions'])}）",
                block["n_divergent_decisions"], block["order_only_decisions"],
                f"{block['n_episodes']}（新起 {block['n_fresh']}）",
                f"{block['days_divergent']}（{_share(block['days_divergent'] / block['n_decisions'])}）",
                f"{_num(block['median_days'], 1)} / {block['max_days']}",
            ])
        lines += _table(["组对", "决策点", "分歧决策点（份额）", "其中持仓方向不同", "只指令不同", "分叉段", "持仓方向不同的天数（份额）", "段长中位 / 最大（天）"], rows)
        lines += ["", "新起段按首次不同的环节：", ""]
        header = ["环节"]
        for pair in item["pairs"]:
            header += [f"{_pair_label(pair)} 段数（份额）", f"{_pair_label(pair)} 权益变化差绝对值（份额）"]
        stages = sorted({row["stage"] for block in item["pairs"].values() for row in block["stages"]}, key=lambda s: (*STAGES, CARRIED, UNLOCATED).index(s))
        rows = []
        for stage in stages:
            row = [stage]
            for block in item["pairs"].values():
                hit = next((item_ for item_ in block["stages"] if item_["stage"] == stage), None)
                row += [
                    "—" if hit is None else f"{hit['n_episodes']}（{_share(hit['episode_share'])}）",
                    "—" if hit is None or hit["abs_equity_diff_share"] is None else f"{_num(hit['abs_equity_diff_sum'])}（{_share(hit['abs_equity_diff_share'])}）",
                ]
            rows.append(row)
        lines += _table(header, rows)
        lines += ["", "按份额的定位（只有一个环节同时占新起段数与 |权益变化差| 的半数以上才记定位）：", ""]
        for pair, verdict in data["verdicts"][code].items():
            top_n, top_abs = verdict["top_by_episodes"], verdict["top_by_abs_equity_diff"]
            lines.append(
                f"- {_pair_label(pair)}：**{verdict['verdict']}**；段数最多的是 {top_n['stage']}（{_share(top_n['episode_share'])} 段数、"
                f"{_share(top_n['abs_equity_diff_share'])} |权益变化差|），|权益变化差| 最大的是 {top_abs['stage']}（{_share(top_abs['episode_share'])} 段数、"
                f"{_share(top_abs['abs_equity_diff_share'])} |权益变化差|）。"
            )
        lines += [""]
    return lines


def _md_folds(data: Mapping[str, Any]) -> list[str]:
    """第 2 步的逐折追踪：每折第一次持仓方向不同的决策点。"""
    lines = ["### 逐折追踪首次分叉", "", "每折里两条账本第一次持仓方向不同的决策点：新起（当次首次不同的环节）或延续（折初即不同），括号内是该折持仓方向不同的决策点数。", ""]
    for code, item in data["objects"].items():
        pairs = item["pairs"]
        rows = []
        for k in range(data["window"]["n_folds"]):
            first = next(iter(pairs.values()))["fold_first"][k]
            row = [k, first["start"], first["end"]]
            for block in pairs.values():
                cell = block["fold_first"][k]
                text = DASH if cell["first_divergent"] is None else f"{cell['first_divergent'][:10]} "
                if cell["first_divergent"] is not None:
                    text += CARRIED if cell["carried"] else f"新起·{cell['stage']}"
                    text += f"（{cell['n_divergent_decisions']}）"
                row.append(text)
            rows.append(row)
        lines += [f"**{code}**", ""] + _table(["折", "起", "止", *(_pair_label(pair) for pair in pairs)], rows) + [""]
    return lines


def _md_decomposition(data: Mapping[str, Any]) -> list[str]:
    """第 3 步：同一时点 2 × 2 只读诊断。"""
    lines = [
        "## 5. 同一时点 2 × 2 只读诊断", "",
        "每个决策点在决策之前把账户状态复制一份，分别送入本组与另一组的分数各算一次当次订单：`O(状态, 分数)` 是这次指令成交后的有效组合向量。"
        "差 `T = O(X,X) − O(Y,Y)` 分解为分数效应 `A = O(X,X) − O(X,Y)` 与状态效应 `B = O(X,Y) − O(Y,Y)`，交互是向量 `A − D` 的 L1 范数"
        "（`D = O(Y,X) − O(Y,Y)`）。纯分数 = `‖B‖ ≤ 1e-12`，纯状态 = `‖A‖ ≤ 1e-12`。**单步差额只描述，禁止加总为组合收益。**",
        "",
    ]
    for code, item in data["objects"].items():
        rows = []
        for pair, block in item["pairs"].items():
            for label, key in (("决策之前持仓方向相同", "state_equal"), ("决策之前持仓方向已不同", "state_divergent")):
                part = block["decomposition"][key]
                kinds = part.get("kind_shares") or {}
                rows.append([
                    _pair_label(pair), label, part["n_decisions"], f"{part.get('n_differ', 0)}（{_share(part.get('differ_share'))}）",
                    f"{_num((part.get('total') or {}).get('mean'))} / {_num((part.get('total') or {}).get('median'))}",
                    f"{_num((part.get('score_at_x') or {}).get('mean'))} / {_num((part.get('score_at_x') or {}).get('median'))}",
                    f"{_num((part.get('state_at_y') or {}).get('mean'))} / {_num((part.get('state_at_y') or {}).get('median'))}",
                    " / ".join(_share(kinds.get(kind)) for kind in ("pure_score", "pure_state", "both")), _share(part.get("interaction_share")),
                ])
        lines += [f"**{code}**", ""] + _table(
            ["组对", "决策之前的持仓方向", "决策点", "有差异（份额）", "‖T‖ 均值 / 中位", "‖A‖ 均值 / 中位", "‖B‖ 均值 / 中位", "纯分数 / 纯状态 / 都有", "交互非零份额"], rows,
        ) + [""]
    return lines


def _md_scores(data: Mapping[str, Any]) -> list[str]:
    """分数层：早停轮、集成组之间的预测分歧、逐折预测幅度。"""
    lines = [
        "## 6. 分数层：早停轮与集成组之间的预测分歧", "",
        "分叉的起点是分数。入库汇总只留了集成组平均后的预测（没有逐种子文件），所以这里的分歧是**集成组之间**的：两两在同一批行上比较。",
        "",
    ]
    for code, item in data["objects"].items():
        n_folds = data["window"]["n_folds"]
        lines += [
            f"**{code}**", "",
            "早停轮（每折三个种子的最佳轮）：" + "；".join(
                f"{group} 三个种子同一轮早停 {item['training'][group]['n_folds_equal']} / {n_folds} 折，逐折极差的中位 {_num(item['training'][group]['range_median'], 1)}、最大 {item['training'][group]['range_max']}"
                for group in GROUPS
            ) + "。", "",
        ]
        rows = []
        for pair, block in item["score_dispersion"].items():
            rows.append([_pair_label(pair), _num(block["raw_corr"]), _num(block["raw_diff_std"], 5), _share(block["opposite_sign_share"]), _share(block["entry_cross_differs_share"])])
        lines += _table(["组对", "原始预测相关系数", "预测差的标准差", "去均值分数方向相反的行", "对开仓门槛的跨越不同的行"], rows)
        rows = []
        for group in GROUPS:
            block = item["magnitudes"][group]
            rows.append([
                group, _num(_median_of([fold["raw_std"] for fold in block]), 5), _num(_median_of([fold["raw_abs_median"] for fold in block]), 5),
                _num(_median_of([fold["demeaned_std"] for fold in block]), 5), _num(_median_of([fold["demeaned_abs_median"] for fold in block]), 5),
            ])
        lines += ["", "逐折预测幅度在折上的中位数：", ""] + _table(["组", "原始预测标准差", "原始预测绝对值中位", "去均值分数标准差", "去均值分数绝对值中位"], rows) + [""]
    return lines


def _median_of(values: Sequence[Any]) -> float | None:
    picked = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.median(picked)) if picked else None


def _md_loo(data: Mapping[str, Any]) -> list[str]:
    """第 4 步：逐折剔除敏感性。"""
    lines = [
        "## 7. 逐折剔除敏感性", "",
        "依次剔除一个测试折的日历日，用其余日收益重算三个集成组的净夏普极差（只描述，不是独立性证明）。",
        "",
    ]
    rows = []
    for code, item in data["objects"].items():
        block = item["leave_one_fold_out"]
        rows.append([code, _num(block["min"]), block["argmin"], _num(block["max"]), block["argmax"], _num(block["median"]), block["n_folds"]])
    return lines + _table(["对象", "最小极差", "剔除的折", "最大极差", "剔除的折", "中位", "折数"], rows) + [""]


def _md_instances(data: Mapping[str, Any]) -> list[str]:
    """至少三条可复现的分叉实例（|权益变化差| 最大的三段，逐决策点对照表）。"""
    lines = [
        f"## 8. 分叉实例（{data['instances_for']} 里 |权益变化差| 最大的 {TOP_INSTANCES} 段）", "",
        f"每段列出前 {INSTANCE_DAYS} 个决策点上持仓方向不同或指令不同的合约；X / Y 是两条账本（组对里靠前 / 靠后的集成组），持仓是决策前→决策后。",
        "",
    ]
    for rank, item in enumerate(data["instances"], start=1):
        lines += [
            f"### 实例 {rank}：{item['pair']}，{item['start'][:16]} ~ {DASH if item['end'] is None else item['end'][:16]}，{item['days']} 天", "",
            f"- {'新起' if item['fresh'] else '延续'}段，首次不同的环节：**{item['stage']}**；所在折 {item['fold']}；涉及币种：{' '.join(item['symbols'])}",
            f"- 两组该折三个种子的早停轮：X {'/'.join(str(v) for v in item['x_best_epochs'])}，Y {'/'.join(str(v) for v in item['y_best_epochs'])}；"
            f"两组该折的预测幅度（标准差，原始 / 去均值）：X {_num(item['x_raw_std'], 5)} / {_num(item['x_demeaned_std'], 5)}，Y {_num(item['y_raw_std'], 5)} / {_num(item['y_demeaned_std'], 5)}",
            f"- 段内权益变化差 {_signed(item['equity_diff'], 5)}、手续费差 {_signed(item['fees_diff'], 5)}（初始净值单位；只描述）", "",
        ]
        x, y = item["pair"].split("-")
        lines += _table(
            ["时刻", "合约", f"{x} 分数（名次）", f"{x} 原始动作", f"{x} 裁决", f"{x} 目标", f"{x} 指令", f"{x} 成交", f"{x} 持仓",
             f"{y} 分数（名次）", f"{y} 原始动作", f"{y} 裁决", f"{y} 目标", f"{y} 指令", f"{y} 成交", f"{y} 持仓"],
            [[
                row["time"][:16], row["symbol"],
                DASH if row["x_score"] is None else f"{row['x_score']:+.4f}（{DASH if row['x_rank'] is None else row['x_rank']}）",
                row["x_raw_kind"], row["x_filter"], _signed(row["x_target"]), row["x_order"], row["x_fill"], row["x_held"],
                DASH if row["y_score"] is None else f"{row['y_score']:+.4f}（{DASH if row['y_rank'] is None else row['y_rank']}）",
                row["y_raw_kind"], row["y_filter"], _signed(row["y_target"]), row["y_order"], row["y_fill"], row["y_held"],
            ] for row in item["rows"]],
        ) + [""]
    return lines


def render_markdown(data: Mapping[str, Any]) -> str:
    """P0-A 报告（Markdown）：首页直答「种子差异主要在哪一步被放大」，其后依次是复算、对齐核对、分叉段与环节份额、逐折首次分叉、同一时点
    2 × 2、分数层、逐折剔除、分叉实例与口径说明；全部数字由 ``data`` 插值。"""
    window = data["window"]
    lines: list[str] = [
        f"# {STAGE}", "",
        f"> 窗口性质：历史研究对照窗——{window['n_folds']} 折开发验证窗 {window['oos_start'][:10]} ~ {window['oos_end'][:10]}（{window['n_days']:,} 天），"
        "按 AGENTS.md 第 6 节属于开发与内部验证池。",
        "> 只读诊断：零重训、零调参、不改任何交易；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。", "",
        *_md_overview(data), *_md_recompute(data), *_md_alignment(data), *_md_episodes(data), *_md_folds(data), *_md_decomposition(data),
        *_md_scores(data), *_md_loo(data),
    ]
    if data.get("instances"):
        lines += _md_instances(data)
    lines += [
        "## 9. 口径与限制", "",
        "- 分叉段、环节份额、段内差额与 2 × 2 的范数都是**只描述**的量：单步差额不相加、不外推为组合收益，也不构成任何提名或晋级判定。",
        "- 「首次不同的环节」按固定顺序取第一个不同的量：状态机原始动作不同归到开仓 / 平仓门槛或调仓触发，其后依次是资金费过滤、账户级缩放、"
        "缩放后死区、订单复核；逐环节都对不上的段记「未定位」。",
        "- 集成组之间的预测分歧只用入库的组级预测计算；逐种子的预测分歧没有落盘文件，不在本报告里。",
        "- 明细：逐段 / 逐决策点 / 2 × 2 的 CSV 在本地 `" + DETAILS + "/" + DETAIL_DIR + "/`（不入库）；汇总 JSON 随本报告入库。", "",
    ]
    return "\n".join(lines)
