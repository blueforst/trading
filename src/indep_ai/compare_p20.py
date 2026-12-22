"""【独立 AI 线 · 阶段二十】横向对比与实验报告（只读；docs/PHASE20_REGISTER.md 第 3 ~ 5 节）。

只读已落盘的产物：11 场入库汇总与配置快照（``reports/indep_ai/p20_*/``）、Phase 19 的 P0 回放汇总
（``reports/indep_ai/phase19_reward/p0_replay.json``：``C2-fix`` / ``C0-seq`` / 新基线 G2-0 三条冻结预测在 P0 回测器上的重放）、
已登记的正式参照 G2-0（``reports/indep_ai/p13a_base/summary.json``）、``C2-fix`` 自己的入库汇总（训练诊断参照）、各场基准档的
本地账本 / 成交明细（防空仓清单，读前与入库汇总交叉核对）与 ``T3_ASVOL`` 的本地逐日净值（相关性，读前交叉核对，
经 ``compare_p9.load_rule_run``）。不重跑训练、不调参、不改任何阈值。

首页四问（任务书）：① 零训练节流把 ``C2-fix`` 压到 ≤ 90× 时还剩多少夏普 / 极差；② 放大 ``lambda_fee`` 能否把费用梯度拉到
预测梯度的量级并降低换手与极差；③ 有没有候选通过 G2 六项核心门槛（两套参照分别报通过项数）；④ 工程复核与下一轮建议。
配对统计沿用登记第 4 节：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（:func:`src.indep_ai.eval_common._paired_boot`
同口径：共享区块、先各组重算指标再取跨组中位数之差）。G2 六项核心门槛两套参照并列（已登记的正式参照 G2-0 = ``p13a_base``
入库汇总；新执行规则 G2-0 = ``p18_or_g2_0`` 在 P0 回测器上的重放）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM
from . import compare_p9 as c9
from . import compare_p19 as c19
from . import eval_common as ec

STAGE = "阶段二十 C2-fix 降换手与压极差专项攻关 · 横向对比"
OUT_DIR = "reports/indep_ai/phase20_c2_turnover"
REPORT = "comparison"
P0_DIR = "reports/indep_ai/phase19_reward"
P0_REPORT = "p0_replay"
BASE_TAG = ec.BASE_TAG
BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}
RECENT = c9.P14_RECENT  # 近期子时代的切分名（与阶段十四 ~ 十九同口径：2023-12 ~ 2026-05）
RECENT_START, RECENT_END = c9.P13_ERAS[2][1], c9.P13_ERAS[2][2]
LEVEL_TAGS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
LEVEL_LABELS: dict[str, str] = dict(ec.LEVEL_LABELS)
TURNOVER_CAP = float(ec.G2_PROMOTION["turnover_max"])

SOURCE = "p19_a3_c2_fix"  # 11 份配置的共同骨架（登记第 3 节）；也是 Stage 1 五场的预测来源
P0_SWITCHES: tuple[str, ...] = ("deadband_post_scale", "order_risk_review", "order_review_conservative")
EXECUTION: dict[str, bool] = {key: True for key in P0_SWITCHES}

# 代码 → run_id（Stage 1 零训练回放 E0 ~ E4、Stage 2 三场训练 T1 ~ T3 与三场 db06 交叉重放）
RUNS: dict[str, str] = {
    "E0": "p20_e0_base", "E1": "p20_e1_db06", "E2": "p20_e2_db08", "E3": "p20_e3_db10", "E4": "p20_e4_weak10",
    "T1": "p20_t1_c2_f03", "T2": "p20_t2_c2_f06", "T3": "p20_t3_c2_f10",
    "T1-db06": "p20_t1_db06", "T2-db06": "p20_t2_db06", "T3-db06": "p20_t3_db06",
}
ANCHOR = "E0"
STAGE1: tuple[str, ...] = ("E1", "E2", "E3", "E4")
LAMBDA_FEE: dict[str, float] = {"T1": 0.3, "T2": 0.6, "T3": 1.0}
CROSS: dict[str, str] = {"T1-db06": "T1", "T2-db06": "T2", "T3-db06": "T3"}
CANDIDATES: tuple[str, ...] = (*STAGE1, *LAMBDA_FEE, *CROSS)
BASES: tuple[str, ...] = ("C0-seq", "C2-fix")  # 每个候选同时对照的两条基线（Phase 19 P0 重放）
# 登记矩阵：代码 → (entry_thresh, exit_thresh, rebalance_deadband, 弱信号分位, 回看日, lambda_fee, 预测来源 run_id)
MATRIX: dict[str, tuple[float, float, float, float, int | None, float | None, str | None]] = {
    "E0": (0.0020, 0.0004, 0.03, 0.0, None, None, SOURCE), "E1": (0.0030, 0.0004, 0.06, 0.0, None, None, SOURCE),
    "E2": (0.0040, 0.0004, 0.08, 0.0, None, None, SOURCE), "E3": (0.0050, 0.0005, 0.10, 0.0, None, None, SOURCE),
    "E4": (0.0030, 0.0004, 0.06, 0.10, 60, None, SOURCE),
    "T1": (0.0020, 0.0004, 0.03, 0.0, None, 0.3, None), "T2": (0.0020, 0.0004, 0.03, 0.0, None, 0.6, None),
    "T3": (0.0020, 0.0004, 0.03, 0.0, None, 1.0, None),
    "T1-db06": (0.0030, 0.0004, 0.06, 0.0, None, 0.3, "p20_t1_c2_f03"),
    "T2-db06": (0.0030, 0.0004, 0.06, 0.0, None, 0.6, "p20_t2_c2_f06"),
    "T3-db06": (0.0030, 0.0004, 0.06, 0.0, None, 1.0, "p20_t3_c2_f10"),
}
# Phase 19 P0 重放里的三条冻结预测参照（``p0_replay.json`` → ``runs``）
REF_RUNS: dict[str, str] = {"C2-fix": "p19_a3_c2_fix", "C0-seq": "p16_c0_seq", "G2-0-new": "p18_or_g2_0"}
REGISTERED = "G2-0-registered"
REGISTERED_RUN = "p13a_base"
# 骨架 p19_a3_c2_fix 的登记常数（配置差异核对用）
SKELETON = {"entry_thresh": 0.0020, "exit_thresh": 0.0004, "rebalance_deadband": 0.03, "lambda_fee": 0.1, "lambda_gross": 0.1}

# 登记对照（名称 → {代码: 系数}）：10 个候选各对两条基线（全期与近 10 折分列）+ Stage 1 逐档增量 + 交叉重放增量
CONTRASTS: dict[str, dict[str, float]] = {
    **{f"{cand}−{base}": {cand: 1.0, base: -1.0} for base in BASES for cand in CANDIDATES},
    "E1−E0": {"E1": 1.0, "E0": -1.0}, "E2−E0": {"E2": 1.0, "E0": -1.0}, "E3−E0": {"E3": 1.0, "E0": -1.0},
    "E4−E1": {"E4": 1.0, "E1": -1.0},
    **{f"{cross}−{own}": {cross: 1.0, own: -1.0} for cross, own in CROSS.items()},
}
STAGE1_STEPS = ("E1−E0", "E2−E0", "E3−E0", "E4−E1")
CROSS_STEPS: tuple[str, ...] = tuple(f"{cross}−{own}" for cross, own in CROSS.items())

P20_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    ("① 统一 P0 执行基线：本阶段 11 份配置都显式打开 `model.params.short_slope_fixed`、`trading.deadband_post_scale`、`trading.order_risk_review` 与"
     " `trading.order_review_conservative`；代码默认值全部仍是关闭。Stage 2 三场训练的训练内回放与评估走同一套规则——阶段十八登记里"
     "「订单复核 + 成本感知交易项不可组合」的限制只对订单复核解除，可导账本的定义见登记第 2.2 节（被复核压缩的新腿锚定在最终指令权重上、"
     "斜率乘「最终指令权重 / 原始目标权重」；撤销 / 压到 0 / 必要减仓 / 退池 / 缺线强平只记账不回传）。"),
    ("② 两条对照基线（① `C0-seq` 现役路线、② `C2-fix`）都取 Phase 19 的 P0 重放（`p0_replay.json`，同一回测器、同一规则）；"
     "`p20_e0_base` 是锚点：它与该重放的 `p19_a3_c2_fix` 逐组逐档逐位相同才出报告。G2 六项的两套参照：`vs_registered` = 已登记的正式参照 G2-0"
     "（`p13a_base` 入库汇总，旧死区旧规则），`vs_new_baseline` = 同回测器上的新基线 G2-0（`p18_or_g2_0` 的 P0 重放）；两套判定分歧时逐项列出，不切换参照。"),
    ("③ 配对 Bootstrap：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；各场各集成组基准档日收益对齐同一日历，同一次抽样所有场次与集成组共享日期，"
     "先各组重算指标再取跨组中位数之差。「稳定改善 / 稳定退步 / 证据不足」沿用阶段十八 / 十九的登记口径，只描述、不进任何判定。"),
    ("④ 年化单边换手有两个口径：G2 第 4 项用的是原初始净值口径（成交名义之和 ÷ 初始净值 ÷ 年数 = 12 × 月度单边换手）；"
     "按成交前权益折算的换手（权益增长后名义随之放大，数值更低）另在防空仓清单里报告，只描述。"),
    ("⑤ 弱信号滤网（`E4`）：与 Phase 19 P2 纯规则对照 ② 逐条同一口径——有可选新腿候选的决策日取 |score| 最小的候选，不高于过去 60 个已完成决策日里"
     "同 kind 候选 |score| 的 10% 分位即拒绝（开仓 → 保持空仓、反手 → 只平旧仓）；历史只在本条回放内积累，五档成本与六个相位各自从空历史起算。"),
    ("⑥ 与 `T3_ASVOL` 的日收益相关性只在重叠窗（2023-12 ~ 2026-05）上计算：读它的本地逐日净值（`compare_p9.load_rule_run`，读前与入库汇总交叉核对）。"
     "开发验证窗按 AGENTS.md 第 6 节属于开发与内部验证池，本报告所有结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）"
     "与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"),
    ("⑦ 防空仓清单（平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的换手）读各场基准档的本地账本 / 成交明细（不入库），读前与入库汇总核对"
     "（成交名义之和 = 入库换手倍数、期末权益 − 1 = 入库净损益）；本机没有这些明细时整段记缺失，不猜数。"),
    ("⑧ 梯度诊断（`grad_terms`）是 189 次拟合的逐折中位数再取中位数；`‖∇fee‖ / ‖∇pred‖` 是两个中位数之比，不是逐折比值的平均。"
     "稳健性复核（五档成本 + Maker、6 相位、三段时代、三大崩盘切片）只描述，不进任何判定。"),
    ("⑨ 可导账本的手工账对账（`backtester.fill_quantities`）在 Stage 2 首次启动时于种子 42、折 8 误报：保守复核把一笔反手的新腿压到接近 0 之后，"
     "按增量累加的 1e-15 量级浮点误差相对剩下的小仓位超过了 1e-12。本阶段把这一处一致性检查的误差尺度改为该合约累计成交数量之和"
     "（容差常数 1e-12 不变，返回的数量与任何数值不变；单测覆盖），修复后以原命令重新启动——首次启动没有写汇总、没有读取任何绩效数字，"
     "不算重跑。"),
)



# --------------------------------------------------------------------------------------
# 读取：11 场入库汇总与快照、Phase 19 的 P0 重放、统一视图
# --------------------------------------------------------------------------------------
def _flat(document: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _snapshot_flat(root: Path, run_id: str) -> dict[str, Any]:
    path = root / ec.AI_DIR / run_id / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"缺少配置快照：{path}")
    snap = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _flat(snap.get("config", snap))


def _summary(root: Path, run_id: str) -> dict[str, Any]:
    return ec._read_summary(root / ec.AI_DIR / run_id / "summary.json")


def load_p0_replay(root: Path) -> dict[str, Any]:
    """只读 Phase 19 的 ``p0_replay.json``（C2-fix / C0-seq / 新基线 G2-0 的冻结预测在 P0 回测器上的 5 档 + 6 相位重放）。"""
    path = root / P0_DIR / f"{P0_REPORT}.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少 Phase 19 的 P0 重放汇总：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [code for code, run_id in REF_RUNS.items() if run_id not in data.get("runs", {})]
    if missing:
        raise FileNotFoundError(f"p0_replay.json 缺少登记的参照：{missing}")
    rules = data.get("rules", {})
    if not all(rules.get(key) for key in P0_SWITCHES):
        raise ValueError("Phase 19 P0 重放的规则没有同时打开缩放后死区、订单复核与保守订单复核")
    if str(data.get("base_tag")) != BASE_TAG:
        raise ValueError(f"p0_replay.json 的基准档是 {data.get('base_tag')!r}，不是 {BASE_TAG!r}")
    return data


def _view(
    run_id: str, window: Mapping[str, Any], groups: Sequence[str], tags: Sequence[str], base_tag: str, level: Callable[[str, str], Mapping[str, Any]],
    phases: Callable[[str], Mapping[str, Any]], daily: Callable[[str], tuple[Sequence[str], Sequence[float]]],
) -> dict[str, Any]:
    """一场运行的统一视图（跨组汇总 + 逐组基准档日收益）。``level(g, tag)`` 是该组该档的 ``{metrics, pnl, turnover, identity_error}``
    （逐组标量），``phases(g)`` 是该组各相位的净夏普，``daily(g)`` 是该组基准档的 (日期, 日收益)。"""
    groups, tags = [str(g) for g in groups], [str(t) for t in tags]
    if not groups or base_tag not in tags:
        raise ValueError(f"{run_id} 的集成组或成本档不完整")
    sharpes = [level(g, base_tag)["metrics"].get("sharpe") for g in groups]
    series = {g: ([str(d) for d in daily(g)[0]], [float(v) for v in daily(g)[1]]) for g in groups}

    def med(getter: Callable[[str, str], Any], tag: str = base_tag) -> float | None:
        return ec._median_of([getter(g, tag) for g in groups])

    return {
        "run_id": run_id, "window": dict(window), "groups": groups, "tags": tags, "base_tag": base_tag,
        "sharpe": med(lambda g, t: level(g, t)["metrics"].get("sharpe")),
        "spread": (max(sharpes) - min(sharpes)) if not any(ec._blank(v) for v in sharpes) else None,
        "recent_sharpe": ec._median_of([ec._slice_stats(*series[g], RECENT_START, RECENT_END)["sharpe"] for g in groups]),
        "turnover": med(lambda g, t: 12.0 * float(level(g, t)["turnover"]["monthly_one_way_turnover"])),
        "net": med(lambda g, t: level(g, t)["pnl"].get("net")), "fees": med(lambda g, t: level(g, t)["pnl"].get("sum_fees")),
        "funding": med(lambda g, t: level(g, t)["pnl"].get("sum_funding")),
        "total_return": med(lambda g, t: level(g, t)["metrics"].get("total_return")),
        "ann_return": med(lambda g, t: level(g, t)["metrics"].get("ann_return")),
        "ann_vol": med(lambda g, t: level(g, t)["metrics"].get("ann_vol")),
        "max_drawdown": med(lambda g, t: level(g, t)["metrics"].get("max_drawdown")),
        "worst_month": med(lambda g, t: level(g, t)["metrics"].get("worst_month")),
        "fee_share_of_pre_fee": ec._median_of([
            (float(level(g, base_tag)["pnl"]["sum_fees"]) / float(level(g, base_tag)["pnl"]["net"] + level(g, base_tag)["pnl"]["sum_fees"]))
            if float(level(g, base_tag)["pnl"]["net"] + level(g, base_tag)["pnl"]["sum_fees"]) > 0.0 else None for g in groups
        ]),
        "identity_max": max(float(level(g, t).get("identity_error") or 0.0) for g in groups for t in tags),
        "group_sharpes": {g: level(g, base_tag)["metrics"].get("sharpe") for g in groups},
        "group_turnover": {g: 12.0 * float(level(g, base_tag)["turnover"]["monthly_one_way_turnover"]) for g in groups},
        "daily": series,
        "cost": {t: {"sharpe": med(lambda g, u: level(g, u)["metrics"].get("sharpe"), t),
                     "turnover": med(lambda g, u: 12.0 * float(level(g, u)["turnover"]["monthly_one_way_turnover"]), t),
                     "net": med(lambda g, u: level(g, u)["pnl"].get("net"), t)} for t in tags},
        "phases": {str(hour): ec._median_of([phases(g).get(str(hour)) for g in groups]) for hour in phases(groups[0])},
        "slices": slice_tables(groups, series, (*c9.P13_ERAS, *c9.P13_CRASHES)),
    }


def slice_tables(groups: Sequence[str], series: Mapping[str, tuple[list[str], list[float]]], windows: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """基准档日收益在若干日期窗口上的逐组统计与跨组中位数 [min, max]。"""
    out: dict[str, Any] = {}
    for name, start, end in windows:
        per_group = {group: ec._slice_stats(*series[group], start, end) for group in groups}
        out[name] = {key: ec._across_groups(per_group, key) for key in ("n_days", "total_return", "sharpe", "max_drawdown")}
    return out


def summary_view(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场入库汇总（``summary.json``）的视图。"""
    groups = [str(g) for g in summary["seeds"]]
    order = [str(tag) for tag in summary["cost"]["order"]]
    base_tag = str(summary["cost"]["base_tag"])

    def phases(group: str) -> Mapping[str, Any]:
        return {str(hour): block["metrics"].get("sharpe") for hour, block in summary["runs"][group]["phases"].items()}

    return _view(
        str(summary["run_id"]), summary["window"], groups, order, base_tag,
        lambda g, t: summary["runs"][g]["levels"][t], phases,
        lambda g: (summary["runs"][g]["levels"][base_tag]["daily_dates"], summary["runs"][g]["levels"][base_tag]["daily_returns"]),
    )


def replay_view(run: Mapping[str, Any]) -> dict[str, Any]:
    """Phase 19 P0 重放里一场（``p0_replay.json`` → ``runs[run_id]``）的视图。"""
    agg = run["aggregate"]
    groups, tags, base_tag = [str(g) for g in agg["groups"]], [str(t) for t in agg["levels"]], BASE_TAG

    def level(group: str, tag: str) -> Mapping[str, Any]:
        block = agg["per_group"][group]["levels"][tag]
        return {
            "metrics": {key: block.get(key) for key in ("sharpe", "total_return", "ann_return", "ann_vol", "max_drawdown", "worst_month")},
            "pnl": {"net": block.get("net"), "sum_fees": block.get("fees"), "sum_funding": block.get("funding")},
            "turnover": {"monthly_one_way_turnover": None if block.get("turnover_annual") is None else block["turnover_annual"] / 12.0},
            "identity_error": block.get("identity_error"),
        }

    return _view(
        str(run["run_id"]), run["window"], groups, tags, base_tag, level,
        lambda g: {str(hour): value for hour, value in agg["per_group"][g]["phases"].items()},
        lambda g: (agg["per_group"][g]["daily_dates"], agg["per_group"][g]["daily_returns"]),
    )



# --------------------------------------------------------------------------------------
# 核对：场次齐全、窗口 / 封存、配置差异、开关、复用来源、训练登记、恒等式、锚点（登记第 4 节的停止条件）
# --------------------------------------------------------------------------------------
def expected_diff(code: str) -> set[str]:
    """一份 ``p20_*`` 配置相对骨架 ``p19_a3_c2_fix`` 允许出现的差异键（登记第 3 节的矩阵）。"""
    entry, exit_, deadband, quantile, lookback, fee, _ = MATRIX[code]
    keys = {"run.name", *(f"trading.{key}" for key in P0_SWITCHES), "trading.weak_entry_filter_quantile"}
    keys.update(f"trading.{name}" for name, value in (("entry_thresh", entry), ("exit_thresh", exit_), ("rebalance_deadband", deadband)) if value != SKELETON[name])
    if quantile > 0.0:
        keys.add("trading.weak_entry_filter_lookback_days")
    if fee is not None and fee != SKELETON["lambda_fee"]:
        keys.add("model.params.cost_aware.lambda_fee")
    return keys


def _fold_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [fold for group in (str(g) for g in summary["seeds"]) for folds in summary["runs"][group]["training"].get("members", {}).values() for fold in folds]


def load_summaries(root: Path) -> dict[str, dict[str, Any]]:
    """11 场入库汇总（代码 → ``summary.json``）；缺任何一场即报错。"""
    summaries: dict[str, dict[str, Any]] = {}
    for code, run_id in RUNS.items():
        summary = _summary(root, run_id)
        if str(summary.get("run_id")) != run_id:
            raise ValueError(f"{run_id} 的汇总 run_id 是 {summary.get('run_id')!r}")
        summaries[code] = summary
    return summaries


def check_runs(root: Path, replay: Mapping[str, Any], summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """受控实验自洽核对：窗口 / 折数 / 封存、恒等式、弱信号滤网登记、配置与登记矩阵逐键相符、P0 开关全开、复用来源、训练登记，
    以及锚点 ``p20_e0_base`` 与 Phase 19 P0 重放的 ``p19_a3_c2_fix`` 逐组逐档逐位相同。任何一项不符直接报错。"""
    from .pipeline import STAGE_P20

    if set(summaries) != set(RUNS):
        raise FileNotFoundError(f"阶段二十的场次不是登记的 {list(RUNS)}：{sorted(summaries)}")
    for code, summary in summaries.items():
        window = summary["window"]
        if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
            raise ValueError(f"{RUNS[code]} 的窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
        if datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{RUNS[code]} 的面板右端 {window['panel_end']} 越过了封存起点")
        if summary.get("stage") != STAGE_P20:
            raise ValueError(f"{RUNS[code]} 没有登记为阶段二十的运行（stage = {summary.get('stage')!r}）")
        groups, order = [str(g) for g in summary["seeds"]], [str(tag) for tag in summary["cost"]["order"]]
        if tuple(order) != LEVEL_TAGS or str(summary["cost"]["base_tag"]) != BASE_TAG:
            raise ValueError(f"{RUNS[code]} 的成本档不是登记的五档（基准 {BASE_TAG}）：{order}")
        identity = max(float(summary["runs"][g]["levels"][t].get("identity_error") or 0.0) for g in groups for t in order)
        if identity > 1e-9:
            raise ValueError(f"{RUNS[code]} 的账务恒等式最大误差 {identity:.3e} 超过 1e-9")
        registered = (summary.get("weak_entry_filter") is not None)
        if registered != (MATRIX[code][3] > 0.0):
            raise ValueError(f"{RUNS[code]} 的弱信号滤网登记（{registered}）与登记矩阵不符")
    source = _snapshot_flat(root, SOURCE)
    for code, run_id in RUNS.items():
        snap, summary = _snapshot_flat(root, run_id), summaries[code]
        diff = {key for key in set(snap) | set(source) if snap.get(key) != source.get(key)}
        if diff != expected_diff(code):
            raise ValueError(f"{code}（{run_id}）的配置与骨架 {SOURCE} 的差异不是登记的 {sorted(expected_diff(code))}：{sorted(diff)}")
        for key in P0_SWITCHES:
            if snap.get(f"trading.{key}") is not True:
                raise ValueError(f"{run_id} 没有打开 trading.{key}")
        if snap.get("model.params.short_slope_fixed") is not True:
            raise ValueError(f"{run_id} 没有打开 model.params.short_slope_fixed")
        entry, exit_, deadband, quantile, lookback, fee, reuse = MATRIX[code]
        if (snap.get("trading.entry_thresh"), snap.get("trading.exit_thresh"), snap.get("trading.rebalance_deadband")) != (entry, exit_, deadband):
            raise ValueError(f"{run_id} 的执行档（entry / exit / deadband）不是登记的 {(entry, exit_, deadband)}")
        if float(snap.get("trading.weak_entry_filter_quantile") or 0.0) != quantile or snap.get("trading.weak_entry_filter_lookback_days") != lookback:
            raise ValueError(f"{run_id} 的弱信号滤网（分位 / 回看日）不是登记的 {(quantile, lookback)}")
        if str(snap.get("data.sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snap.get("data.end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{run_id} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        locked = summary["model"].get("cost_aware") or {}
        if locked.get("lambda_gross") != SKELETON["lambda_gross"] or locked.get("lambda_fee") != (SKELETON["lambda_fee"] if fee is None else fee):
            raise ValueError(f"{run_id} 的成本感知常数（lambda_fee / lambda_gross）与登记不符：{locked}")
        reused = summary.get("reused_predictions_from")
        if reuse is not None:  # 零训练回放：必须复用登记的冻结预测（预测来源 run_id；本场训练的 MATRIX 里是 None）
            if not isinstance(reused, Mapping) or Path(str(reused.get("dir", ""))).as_posix() != f"{c9.DETAILS_DIR}/{reuse}" or str(reused.get("run_id")) != reuse:
                raise ValueError(f"{run_id} 的预测复用来源不是登记的 {c9.DETAILS_DIR}/{reuse}：{reused}")
            continue
        if reused is not None:
            raise ValueError(f"{run_id} 应为本场训练，却登记了复用来源 {reused}")
        rows = _fold_rows(summary)
        if len(rows) != len(summary["seeds"]) * 3 * c9.P13_N_FOLDS:
            raise ValueError(f"{run_id} 的逐折训练登记只有 {len(rows)} 条，不是 3 组 × 3 种子 × {c9.P13_N_FOLDS} 折")
        if any((row.get("cost_aware") or {}).get("execution") != EXECUTION or "grad_terms" not in (row.get("cost_aware") or {}) for row in rows):
            raise ValueError(f"{run_id} 有拟合没有登记训练内回放的 P0 执行开关或梯度诊断（cost_aware.execution / grad_terms）")
    anchor = anchor_check(summaries[ANCHOR], replay["runs"][REF_RUNS["C2-fix"]])
    return {"window": dict(summaries[ANCHOR]["window"]), "sealed": True, "anchor": anchor, "diffs": {code: sorted(expected_diff(code)) for code in RUNS}}


def anchor_check(anchor: Mapping[str, Any], replay_run: Mapping[str, Any]) -> dict[str, Any]:
    """``p20_e0_base`` 与 Phase 19 P0 重放的 ``p19_a3_c2_fix`` 逐组逐档逐位相同：净夏普、累计净收益、净损益、手续费、资金费、年化单边换手、
    成交名义倍数，以及基准档的日期与日收益序列。任何一处不同直接报错。"""
    groups, order = [str(g) for g in anchor["seeds"]], [str(tag) for tag in anchor["cost"]["order"]]
    if groups != [str(g) for g in replay_run["aggregate"]["groups"]] or order != list(replay_run["aggregate"]["levels"]):
        raise ValueError("锚点的集成组或成本档与 Phase 19 P0 重放不一致")
    worst, n_values = 0.0, 0
    for group in groups:
        left_levels, right_levels = anchor["runs"][group]["levels"], replay_run["aggregate"]["per_group"][group]["levels"]
        for tag in order:
            left, right = left_levels[tag], right_levels[tag]
            pairs = (
                ("sharpe", left["metrics"]["sharpe"], right["sharpe"]),
                ("total_return", left["metrics"]["total_return"], right["total_return"]),
                ("net", left["pnl"]["net"], right["net"]), ("fees", left["pnl"]["sum_fees"], right["fees"]),
                ("funding", left["pnl"]["sum_funding"], right["funding"]),
                ("turnover_annual", 12.0 * float(left["turnover"]["monthly_one_way_turnover"]), right["turnover_annual"]),
                ("traded_multiple", left["turnover"]["one_way_traded_multiple"], right["turnover_scaled_multiple"]),
            )
            for name, a, b in pairs:
                n_values += 1
                if a is None or b is None or float(a) != float(b):
                    raise ValueError(f"锚点 p20_e0_base 与 Phase 19 P0 重放的 p19_a3_c2_fix 不一致：{group} {tag} {name} {a!r} ≠ {b!r}")
                worst = max(worst, abs(float(a) - float(b)))
        base = anchor["runs"][group]["levels"][anchor["cost"]["base_tag"]]
        right = replay_run["aggregate"]["per_group"][group]
        if [str(d) for d in base["daily_dates"]] != [str(d) for d in right["daily_dates"]] or [float(v) for v in base["daily_returns"]] != [float(v) for v in right["daily_returns"]]:
            raise ValueError(f"锚点 p20_e0_base 与 Phase 19 P0 重放的 {group} 组基准档日收益序列不相同")
        n_values += len(base["daily_returns"])
    return {"max_abs_diff": worst, "n_values": n_values}



# --------------------------------------------------------------------------------------
# 统计：配对区间（共享区块）、与 T3_ASVOL 的相关性、G2 六项（双参照）
# --------------------------------------------------------------------------------------
def paired_contrast(
    views: Mapping[str, Mapping[str, Any]], weights: Mapping[str, float], *, metric: str, start: str | None = None, boot: Mapping[str, Any] = BOOT,
    cache: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """一个登记对照的配对 Bootstrap：各场各集成组基准档日收益对齐共同日期、共享同一组循环区块重采样（统计量 = Σ 系数 × 该场跨组中位数；
    ``sharpe`` 逐样本重算净夏普、``total_return`` 取重采样路径复利净收益；与 :func:`src.indep_ai.eval_common._paired_boot` 同口径）。
    ``cache`` 给出时，同一组场次（与同一起始日）的重采样只算一次。"""
    if metric not in ("sharpe", "total_return"):
        raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    missing = [code for code in weights if code not in views]
    if missing:
        raise KeyError(f"对照里缺少场次：{missing}")
    key = (tuple(sorted(weights)), start)
    engine = None if cache is None else cache.get(key)
    if engine is None:
        from . import backtester as bt

        source: dict[str, tuple[list[str], list[float]]] = {}
        spans: dict[str, list[int]] = {}
        for code in sorted(weights):
            spans[code] = []
            for group in views[code]["groups"]:
                dates, values = views[code]["daily"][group]
                if start is not None:
                    picked = [k for k, day in enumerate(dates) if day >= start]
                    dates, values = [dates[k] for k in picked], [values[k] for k in picked]
                spans[code].append(len(source))
                source[f"{code}|{group}"] = (list(dates), list(values))
        names = list(source)
        dates, aligned = ec.align_series(source)
        n = aligned[names[0]].size
        if n < 2:
            raise ValueError("各条日收益序列长度必须相同且不少于 2")
        index = ec._block_index(n, int(boot["block_days"]), int(boot["n_boot"]), int(boot["seed"]))
        engine = {
            "names": names, "spans": spans, "n": n, "dates": dates,
            "per_sample": {"sharpe": {name: ec._block_sharpes(aligned[name], index, int(boot["n_boot"])) for name in names},
                           "total_return": {name: ec._block_totals(aligned[name], index) for name in names}},
            "point": {"sharpe": {name: float(bt.sharpe_of(aligned[name])) for name in names},
                      "total_return": {name: ec._daily_total(aligned[name]) for name in names}},
        }
        if cache is not None:
            cache[key] = engine
    stat = np.zeros(int(boot["n_boot"]))
    point, levels = 0.0, {}
    for code, coefficient in weights.items():
        rows = engine["spans"][code]
        stat = stat + coefficient * np.median(np.vstack([engine["per_sample"][metric][engine["names"][k]] for k in rows]), axis=0)
        levels[code] = float(np.median([engine["point"][metric][engine["names"][k]] for k in rows]))
        point += coefficient * levels[code]
    bounds = ec._interval(stat, (1.0 - float(boot["confidence"])) / 2.0)
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "metric": metric, "start": start, "n_days": engine["n"], "block_days": int(boot["block_days"]), "n_boot": int(boot["n_boot"]),
        "seed": int(boot["seed"]), "confidence": float(boot["confidence"]), "n_series": len(engine["names"]),
        "levels": levels, "point": point, "ci_low": low, "ci_high": high,
        "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
    }


def correlation_facts(
    views: Mapping[str, Mapping[str, Any]], t3: Mapping[str, Any] | None, codes: Sequence[str] = CANDIDATES,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """各候选与 T3_ASVOL 的日收益相关系数（只在重叠窗 2023-12 ~ 2026-05 上）：逐集成组 ρ、跨组中位数与 max abs。``evidence`` 是参照的证据状态
    （:func:`src.indep_ai.compare_p19.rule_reference`）：没有合规的开发窗 T3 产物时 ``complete`` 为 False、各项为 None，依赖它的门禁只能暂停判定。"""
    out: dict[str, Any] = {
        "complete": t3 is not None, "segment": c9.P13_RULE_SEGMENT, "by_code": {},
        "evidence": (dict(evidence) if evidence else {"status": "missing", "reason": "没有提供合规的 T3 参照", "label": c19.T3_MISSING_EVIDENCE, "source": None})
        if t3 is None else {"status": "ok", "reason": "", "label": None, "source": t3.get("source")},
    }
    for code in codes:
        view = views[code]
        rhos: dict[str, float | None] = {group: None for group in view["groups"]}
        n_days = 0
        if t3 is not None:
            for group in view["groups"]:
                rho, n, _days = ec._aligned_rho(view["daily"][group], (t3["dates"], t3["returns"]))
                rhos[group] = rho
                n_days = max(n_days, n)
        valid = [v for v in rhos.values() if v is not None]
        complete = t3 is not None and len(valid) == len(view["groups"])
        out["by_code"][code] = {
            "groups": rhos, "median": float(np.median(valid)) if complete else None,
            "max_abs": float(max(abs(v) for v in valid)) if complete else None, "n_days": n_days,
        }
    out["max_abs_median"] = {code: out["by_code"][code]["max_abs"] for code in codes}
    return out


def _core(view: Mapping[str, Any]) -> dict[str, Any]:
    return {"sharpe": view["sharpe"], "spread": view["spread"], "turnover": view["turnover"], "recent_sharpe": view["recent_sharpe"]}


DIVERGENCE_SOURCE = "两套参照的 G2-0 净夏普 / 近期净夏普 / 极差不同（已登记 p13a_base 与同回测器的新基线 p18_or_g2_0）"
# 登记第 3.2 节对 ‖∇fee‖ / ‖∇pred‖ 全轮中位的预期（C2-fix 在 λ_f = 0.1 下实测约 0.117×，按 λ_f 线性外推）；只描述，不进任何判定
EXPECTED_FEE_OVER_PRED: dict[str, float] = {"T1": 0.35, "T2": 0.65, "T3": 1.00}


def p20_promotion(
    views: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Any], correlation: Mapping[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`，未舍入数值），两套参照并列：``vs_registered`` = 已登记的
    正式参照 G2-0（``p13a_base`` 入库汇总，旧规则），``vs_new_baseline`` = 同回测器上的新基线 G2-0（``p18_or_g2_0`` 的 P0 重放）。
    ``registered`` 与 ``views`` 里的各场都是 :func:`summary_view` / :func:`replay_view` 的视图。"""
    thresholds = dict(ec.G2_PROMOTION)
    bases = {
        "vs_registered": {"run_id": REGISTERED_RUN, **_core(registered)},
        "vs_new_baseline": {"run_id": REF_RUNS["G2-0-new"], **_core(views["G2-0-new"])},
    }
    out: dict[str, Any] = {
        "recent_era": RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": thresholds, "candidates": {}, "divergence": {}, "item_divergence": {},
        "review_list": {}, **bases,
    }
    for name, base in bases.items():
        for cand in CANDIDATES:
            stats = _core(views[cand])
            gain = None if stats["sharpe"] is None or base["sharpe"] is None else stats["sharpe"] - base["sharpe"]
            rho = (correlation.get("by_code", {}).get(cand) or {}).get("max_abs")
            checks = ec.g2_core_checks(
                gain=gain, recent=stats["recent_sharpe"], spread=stats["spread"], base_spread=base["spread"], turnover=stats["turnover"],
                rho=rho, correlation_complete=bool(correlation.get("complete")), gate_1=gate_1, sealed=sealed, thresholds=thresholds,
                recent_label=c9.P15_RECENT_LABEL, overlap_label=c9.P13_RULE_SEGMENT,
            )
            passed = sum(1 for check in checks.values() if check["passed"])
            out["candidates"].setdefault(cand, {})[name] = {
                "sharpe": stats["sharpe"], "recent_sharpe": stats["recent_sharpe"], "spread": stats["spread"], "turnover": stats["turnover"],
                "gain": gain, "checks": checks, "n_core_passed": passed, "passed": passed == len(checks),
                "failed": [key for key, check in checks.items() if not check["passed"]],
            }
        out["review_list"][name] = [cand for cand in CANDIDATES if out["candidates"][cand][name]["passed"]]
    for cand in CANDIDATES:
        left, right = out["candidates"][cand]["vs_registered"], out["candidates"][cand]["vs_new_baseline"]
        if left["passed"] != right["passed"]:
            out["divergence"][cand] = {
                "vs_registered": left["failed"], "vs_new_baseline": right["failed"],
                "source": DIVERGENCE_SOURCE,
            }
        elif left["failed"] != right["failed"]:  # 整体判定相同（都是不通过）但逐项通过项不同
            out["item_divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": DIVERGENCE_SOURCE}
    return out


# --------------------------------------------------------------------------------------
# 事实：防空仓清单（本地账本）、训练诊断、弱信号滤网触发、执行计数
# --------------------------------------------------------------------------------------
LOCAL_KEYS: tuple[str, ...] = ("avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "turnover_scaled", "n_fills")


def _longest_run(mask: np.ndarray) -> int:
    if not mask.size:
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[0::2]).max()) if edges.size else 0


def local_facts(root: Path, run_id: str, summary: Mapping[str, Any]) -> dict[str, Any] | None:
    """一场运行基准档的防空仓清单（与 Phase 19 P0 重放的 ``base_facts`` 同口径）：平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的
    年化换手与成交明细行数（含缺线强平；逐集成组 + 跨组中位数）。读本地账本 / 成交明细前先与入库汇总交叉核对（成交名义之和 = 换手倍数、
    期末权益 − 1 = 净损益、明细行数 = 入库成交笔数 + 缺线强平笔数），对不上直接报错；明细不在本机时返回 None。"""
    groups = [str(g) for g in summary["seeds"]]
    folder = root / c9.DETAILS_DIR / run_id
    if not all((folder / f"{name}_{g}.csv").exists() for g in groups for name in ("ledger_base", "fills_base")):
        return None
    out: dict[str, Any] = {}
    for group in groups:
        ledger = pl.read_csv(folder / f"ledger_base_{group}.csv", try_parse_dates=True)
        fills = pl.read_csv(folder / f"fills_base_{group}.csv", try_parse_dates=True)
        level = summary["runs"][group]["levels"][BASE_TAG]
        equity = ledger["equity"].to_numpy().astype(np.float64)
        flat = ((ledger["n_long"] == 0) & (ledger["n_short"] == 0)).to_numpy()
        gross = ledger["gross_notional"].to_numpy().astype(np.float64)
        stamps = ledger["timestamp"].to_list()
        before = np.concatenate(([1.0], equity[:-1]))  # 成交前权益 = 上一小时末的权益（第一个小时是初始权益）
        hours = np.rint(np.asarray([(stamp - stamps[0]).total_seconds() / 3600.0 for stamp in fills["time"].to_list()])).astype(int) if fills.height else np.zeros(0, dtype=int)
        notional = np.abs(fills["notional"].to_numpy().astype(np.float64)) if fills.height else np.zeros(0)
        if hours.size and (hours.min() < 0 or hours.max() >= equity.size):
            raise ValueError(f"{run_id} 的 {group} 组有成交落在账本的小时轴之外")
        traded = float(level["turnover"]["one_way_traded_multiple"])
        if abs(float(notional.sum()) - traded) > 1e-9:
            raise ValueError(f"{run_id} 的 {group} 组成交名义之和 {float(notional.sum())} 与入库汇总的 {traded} 对不上")
        if abs(float(equity[-1]) - 1.0 - float(level["pnl"]["net"])) > 1e-9:
            raise ValueError(f"{run_id} 的 {group} 组账本期末权益 {float(equity[-1])} 与入库净损益 {float(level['pnl']['net'])} 对不上")
        counts = level.get("counts") or {}
        booked = int(counts.get("n_fills") or 0) + int(counts.get("n_stale_closes") or 0)  # 成交明细的每一行要么是决策成交、要么是缺线强平
        if fills.height != booked:
            raise ValueError(f"{run_id} 的 {group} 组成交明细 {fills.height} 行与入库成交笔数 {int(counts.get('n_fills') or 0)} + 缺线强平 {int(counts.get('n_stale_closes') or 0)} 对不上")
        scaled = float((notional / before[hours]).sum()) if hours.size else 0.0
        n_days = int(level["metrics"]["n_days"])
        out[group] = {
            "avg_gross_exposure": float(np.mean(np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0))),
            "holding_share": 1.0 - float(flat.mean()), "longest_flat_stretch_days": _longest_run(flat) / 24.0,
            "turnover_scaled": scaled / (n_days / 365.0) if n_days else None, "n_fills": int(fills.height),
        }
    return {"groups": out, "median": {key: ec._median_of([out[g][key] for g in groups]) for key in LOCAL_KEYS}}



GRAD_KEYS: tuple[str, ...] = ("norm_pred", "norm_fee", "norm_gross", "clip_rate", "cos_pred_fee", "cos_pred_gross", "cos_fee_gross")
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_fills", "n_exit_pool", "n_stale_closes", "n_suppressed_resize", "n_review_compressed", "n_review_cut", "n_review_frozen", "n_risk_reduce",
)
COUNT_LABELS: tuple[str, ...] = (
    "成交笔数（不含缺线强平）", "退池", "缺线强平", "被抑制的调仓", "复核压缩", "复核撤销", "复核冻结无解的决策点", "必要减仓",
)  # 执行计数表「决策点」之后各列的表头（顺序同 COUNT_KEYS[1:]；n_review_forced 与 n_risk_reduce 是同一事件，只列后者）
WEAK_KEYS: tuple[str, ...] = ("n_candidate_days", "n_history_short_days", "n_weak_stay", "n_weak_exit", "n_rejected", "affected_notional")


def _spread(values: Sequence[Any]) -> dict[str, float | None]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not nums:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(nums)), "min": float(min(nums)), "max": float(max(nums))}


def training_facts(summary: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """一场训练的逐折登记摘要（只读入库汇总）：验证损失 / 最佳轮 / 轮数的跨折中位数 [min, max]、恒等式最大误差、最佳轮 g / f、梯度诊断
    （``grad_terms`` 逐折中位数再取中位）、训练内回放登记的 P0 执行开关（旧执行规则下训练的场次为 None）与耗时。"""
    rows = _fold_rows(summary)
    if not rows:
        raise ValueError(f"{run_id} 没有逐折训练登记")
    blocks = [row["cost_aware"] for row in rows if row.get("cost_aware")]
    grad = [block["grad_terms"] for block in blocks if block.get("grad_terms")]

    def med(key: str) -> float | None:
        return ec._median_of([float(g["median"][key]) for g in grad if g.get("median", {}).get(key) is not None]) if grad else None

    out: dict[str, Any] = {
        "run_id": run_id, "n_fits": len(rows), "n_params": summary["model"].get("n_params"),
        "val_loss": _spread([row.get("val_loss") for row in rows]), "best_epoch": _spread([row.get("best_epoch") for row in rows]),
        "n_epochs": _spread([row.get("n_epochs") for row in rows]),
        "n_first_epoch_best": int(sum(1 for row in rows if row.get("best_epoch") == 1)),
        "train_seconds": float(sum(float(row.get("seconds") or 0.0) for row in rows)), "elapsed_sec": summary.get("elapsed_sec"),
        "peak_gpu_mb": max((float(row.get("peak_gpu_mb") or 0.0) for row in rows), default=0.0),
        "cost_aware_locked": summary["model"].get("cost_aware") or None,
        "execution": EXECUTION if blocks and all(block.get("execution") == EXECUTION for block in blocks) else None,
        "best_g": _spread([float(c["best"]["g"]) for c in blocks if c.get("best")]) if blocks and blocks[0].get("best") is not None else None,
        "best_f": _spread([float(c["best"]["f"]) for c in blocks if c.get("best")]) if blocks and blocks[0].get("best") is not None else None,
        "n_decision_fills": _spread([float(c["best"]["n_decision_fills"]) for c in blocks if c.get("best")]) if blocks and blocks[0].get("best") is not None else None,
        "identity_max": max((float(c.get("identity_max") or 0.0) for c in blocks), default=0.0),
        "grad": None,
    }
    if grad:
        directions = {side: {"long": 0, "short": 0, "flat": 0} for side in ("fills", "decisions")}
        for g in grad:
            for side in directions:
                for k in directions[side]:
                    directions[side][k] += int(g["directions"][side][k])
        total = sum(directions["fills"].values()) or 1
        median = {key: med(key) for key in GRAD_KEYS}
        out["grad"] = {
            "n_folds": len(grad), "median": median,
            "fee_over_pred": (median["norm_fee"] / median["norm_pred"]) if median["norm_fee"] is not None and median["norm_pred"] else None,
            "gross_over_pred": (median["norm_gross"] / median["norm_pred"]) if median["norm_gross"] is not None and median["norm_pred"] else None,
            "n_steps": int(sum(int(g["n_steps"]) for g in grad)), "n_clipped": int(sum(int(g["n_clipped"]) for g in grad)),
            "directions": directions, "fill_long_share": directions["fills"]["long"] / total, "fill_short_share": directions["fills"]["short"] / total,
        }
    return out


def count_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场运行基准档的执行计数（逐集成组 + 跨组中位数）：决策点、成交（入库 ``counts.n_fills``，不含缺线强平）、退池、缺线强平、被抑制的调仓、
    复核的压缩 / 撤销 / 冻结无解决策点与必要减仓。"""
    groups = [str(g) for g in summary["seeds"]]
    per = {group: summary["runs"][group]["levels"][BASE_TAG].get("counts") or {} for group in groups}
    return {
        "groups": {group: {key: per[group].get(key) for key in COUNT_KEYS} for group in groups},
        "median": {key: ec._median_of([per[group].get(key) for group in groups]) for key in COUNT_KEYS},
    }


def weak_filter_facts(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    """弱信号滤网在基准档的触发统计（逐集成组 + 跨组中位数）；没开滤网的场次返回 None。

    各个计数的跨组中位数各自取中位，拼在一起不满足「保持空仓 + 只平旧仓 = 合计」（每组内部严格成立），所以另给 ``pivot_group`` /
    ``pivot``：合计笔数等于跨组中位数的那一组（集成组数为奇数时一定存在）的整组数字，报告里的分解只用这一组。"""
    block = summary.get("weak_entry_filter")
    if not block:
        return None
    groups = [str(g) for g in summary["seeds"]]
    per = {group: block["base"].get(group) or {} for group in groups}
    picked = {group: {key: per[group].get(key) for key in WEAK_KEYS} for group in groups}
    median = {key: ec._median_of([per[group].get(key) for group in groups]) for key in WEAK_KEYS}
    pivot = next((group for group in groups if picked[group]["n_rejected"] is not None and picked[group]["n_rejected"] == median["n_rejected"]), None)
    return {
        "quantile": block["quantile"], "lookback_days": block["lookback_days"], "groups": picked, "median": median,
        "pivot_group": pivot, "pivot": picked[pivot] if pivot is not None else None,
    }


def anti_flat(view: Mapping[str, Any], local: Mapping[str, Any] | None) -> dict[str, Any]:
    """防空仓清单的一行（跨组中位数）：平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的换手来自本地账本（缺失记 None），
    日线最大回撤 / 最差月 / 手续费占费前损益来自入库汇总。"""
    median = (local or {}).get("median") or {}
    return {
        **{key: median.get(key) for key in LOCAL_KEYS}, "max_drawdown": view["max_drawdown"], "worst_month": view["worst_month"],
        "fee_share_of_pre_fee": view["fee_share_of_pre_fee"], "ann_vol": view["ann_vol"],
    }



# --------------------------------------------------------------------------------------
# 报告装配
# --------------------------------------------------------------------------------------
def robustness_facts(view: Mapping[str, Any]) -> dict[str, Any]:
    """一场运行的只读稳健性复核：五档成本（含 Maker）的净夏普 / 年化单边换手 / 累计净收益、6 个相位的净夏普、三段时代与三大崩盘切片的
    累计净收益 / 净夏普 / 日线最大回撤（每格是三个集成组的中位数 [min, max]）。"""
    return {
        "cost": {tag: view["cost"][tag] for tag in LEVEL_TAGS if tag in view["cost"]},
        "phases": dict(view["phases"]),
        "eras": {name: view["slices"][name] for name, _, _ in c9.P13_ERAS},
        "crashes": {name: view["slices"][name] for name, _, _ in c9.P13_CRASHES},
    }


def _kpi(view: Mapping[str, Any]) -> dict[str, Any]:
    """一场运行的对照总览数（基准档 0.08%；跨组中位）。"""
    return {
        "run_id": view["run_id"], "sharpe": view["sharpe"], "recent_sharpe": view["recent_sharpe"], "spread": view["spread"],
        "turnover": view["turnover"], "net": view["net"], "fees": view["fees"], "funding": view["funding"],
        "total_return": view["total_return"], "ann_vol": view["ann_vol"], "max_drawdown": view["max_drawdown"], "worst_month": view["worst_month"],
        "fee_share_of_pre_fee": view["fee_share_of_pre_fee"], "group_sharpes": dict(view["group_sharpes"]), "group_turnover": dict(view["group_turnover"]),
        "identity_max": view["identity_max"],
    }


def _replay_local(run: Mapping[str, Any]) -> dict[str, Any]:
    """Phase 19 P0 重放里一场的防空仓事实（``base_facts``）整理成与 :func:`local_facts` 相同的结构。"""
    facts = run["aggregate"]["per_group"]
    groups = [str(g) for g in run["aggregate"]["groups"]]
    picked = {group: {key: (facts[group].get("facts") or {}).get(key) for key in LOCAL_KEYS} for group in groups}
    return {"groups": picked, "median": {key: ec._median_of([picked[group][key] for group in groups]) for key in LOCAL_KEYS}}


def stage1_rows(views: Mapping[str, Mapping[str, Any]], promotion: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Stage 1 帕累托表的每一行（锚点 E0 与四个零训练候选）：执行档、净夏普与相对锚点的保留比例、近 10 折、极差、换手是否达标、极差是否低于两套参照。"""
    rows: list[dict[str, Any]] = []
    anchor = views[ANCHOR]["sharpe"]
    for code in (ANCHOR, *STAGE1):
        view, entry, exit_, deadband, quantile, lookback, _, _ = views[code], *MATRIX[code]
        rows.append({
            "code": code, "run_id": RUNS[code], "entry_thresh": entry, "exit_thresh": exit_, "rebalance_deadband": deadband,
            "weak_quantile": quantile, "weak_lookback_days": lookback,
            "sharpe": view["sharpe"], "recent_sharpe": view["recent_sharpe"], "spread": view["spread"], "turnover": view["turnover"],
            "net": view["net"], "fees": view["fees"],
            "sharpe_retention": (view["sharpe"] / anchor) if view["sharpe"] is not None and anchor else None,
            "turnover_under_cap": view["turnover"] is not None and view["turnover"] <= TURNOVER_CAP,
            "spread_below_registered": view["spread"] is not None and view["spread"] < promotion["vs_registered"]["spread"],
            "spread_below_new_baseline": view["spread"] is not None and view["spread"] < promotion["vs_new_baseline"]["spread"],
        })
    return rows


def build_p20_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    replay: dict[str, Any] | None = None, boot: dict[str, Any] | None = None, t3: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十横向对比报告（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。

    数据来源：11 场入库汇总与配置快照、Phase 19 的 ``p0_replay.json``（C2-fix / C0-seq / 新基线 G2-0）、``p13a_base`` 与 ``p19_a3_c2_fix`` 的入库汇总、
    各场基准档的本地账本 / 成交明细（防空仓清单）与 ``T3_ASVOL`` 本地逐日净值（相关性）。不重跑训练、不调参、不改任何阈值；
    缺任何一份、任何一项核对不符即报错。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    replay_data = load_p0_replay(root) if replay is None else replay
    settings = {key: int(value) if key != "confidence" else float(value) for key, value in (BOOT if boot is None else boot).items()}
    summaries = load_summaries(root)
    checked = check_runs(root, replay_data, summaries)
    views: dict[str, dict[str, Any]] = {code: summary_view(summary) for code, summary in summaries.items()}
    views.update({code: replay_view(replay_data["runs"][run_id]) for code, run_id in REF_RUNS.items()})
    registered = summary_view(_summary(root, REGISTERED_RUN))
    views[REGISTERED] = registered
    t3_data, t3_evidence = c19.rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    correlation = correlation_facts(views, t3_data, evidence=t3_evidence)
    promotion = p20_promotion(views, registered, correlation, gate_1=gate_1, sealed=checked["sealed"])

    engines: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] = {}
    contrasts: dict[str, Any] = {}
    for name, weights in CONTRASTS.items():
        def block(metric: str, start: str | None, _weights: Mapping[str, float] = weights) -> dict[str, Any]:
            return paired_contrast(views, _weights, metric=metric, start=start, boot=settings, cache=engines)

        entry: dict[str, Any] = {
            "weights": dict(weights),
            "full": {metric: block(metric, None) for metric in ("sharpe", "total_return")},
            "recent": {metric: block(metric, RECENT_START) for metric in ("sharpe", "total_return")},
        }
        entry["stable"] = c19.stable_gain(entry["full"], entry["recent"])
        contrasts[name] = entry

    training = {code: training_facts(summaries[code], RUNS[code]) for code in LAMBDA_FEE}
    training["C2-fix"] = training_facts(_summary(root, REF_RUNS["C2-fix"]), REF_RUNS["C2-fix"])
    local: dict[str, Any] = {code: local_facts(root, run_id, summaries[code]) for code, run_id in RUNS.items()}
    local.update({code: _replay_local(replay_data["runs"][run_id]) for code, run_id in REF_RUNS.items()})
    local[REGISTERED] = local_facts(root, REGISTERED_RUN, _summary(root, REGISTERED_RUN))
    table_codes: tuple[str, ...] = (*RUNS, *REF_RUNS, REGISTERED)
    flat = {code: anti_flat(views[code], local[code]) for code in table_codes}
    weak = {code: weak_filter_facts(summary) for code, summary in summaries.items()}
    counts = {code: count_facts(summary) for code, summary in summaries.items()}
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": checked["sealed"],
        "window": checked["window"], "recent": RECENT, "boot": settings, "turnover_cap": TURNOVER_CAP,
        "runs": dict(RUNS), "ref_runs": dict(REF_RUNS), "registered_run": {"code": REGISTERED, "run_id": REGISTERED_RUN},
        "anchor": checked["anchor"], "config_diffs": checked["diffs"], "candidates": list(CANDIDATES), "stage1_candidates": list(STAGE1),
        "matrix": {code: dict(zip(("entry_thresh", "exit_thresh", "rebalance_deadband", "weak_quantile", "weak_lookback_days", "lambda_fee", "reuse"), MATRIX[code], strict=True))
                   for code in RUNS},
        "contrasts": {name: dict(weights) for name, weights in CONTRASTS.items()}, "bootstrap": contrasts,
        "kpi": {code: _kpi(views[code]) for code in table_codes}, "registered_kpi": _kpi(registered), "table_codes": list(table_codes),
        "stage1_table": stage1_rows(views, promotion), "training": training, "counts": counts, "weak_filter": weak, "anti_flat": flat,
        "local_facts_complete": {code: local[code] is not None for code in table_codes},
        "promotion": promotion,
        "correlation": {
            "complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"],
            "rule": {k: v for k, v in (t3_data or {}).items() if k != "returns"},
        },
        "robustness": {code: robustness_facts(views[code]) for code in table_codes},
        "caveats": list(P20_CAVEATS),
    }
    data["answers"] = p20_answers(data)
    return {"markdown": render_p20_markdown(data), "data": data}



# --------------------------------------------------------------------------------------
# 首页四问（全部由 data 插值；不手打数字、不加粗）
# --------------------------------------------------------------------------------------
FAILED_LABELS: dict[str, str] = {
    "sharpe_gain": "净夏普提升", "recent_sharpe": "近期净夏普", "seed_range": "种子组极差", "turnover": "换手", "corr": "相关性", "gate_1": "Gate 1 / 封存 / 恒等式",
}


def _pct(value: Any, digits: int = 0) -> str:
    return "-" if value is None else f"{float(value):.{digits}%}"


def _failed(entry: Mapping[str, Any]) -> str:
    return "、".join(FAILED_LABELS.get(key, key) for key in entry["failed"]) or "无"


def _spec(row: Mapping[str, Any]) -> str:
    text = f"entry {row['entry_thresh']:.4f} / exit {row['exit_thresh']:.4f} / 死区 {row['rebalance_deadband']:.2f}"
    return text + (f" + 弱信号滤网 {row['weak_quantile']:.0%} / {row['weak_lookback_days']} 日" if row["weak_quantile"] > 0.0 else "")


def _have(codes: Sequence[str]) -> str:
    """「有 X、Y」或「没有」——用在「……的」之后。"""
    return "有 " + "、".join(codes) if codes else "没有"


# G2 六项里数值要高于门槛的两项；其余（种子组极差 / 换手 / 相关性）要低于门槛
_ABOVE: frozenset[str] = frozenset({"sharpe_gain", "recent_sharpe"})


def _gap(key: str, check: Mapping[str, Any]) -> str:
    """一项未过门槛还差多少（正数 = 差距；Gate 1 这类非数值项记 -）。"""
    limit, value = check.get("threshold", check.get("ceiling")), check.get("value")
    if limit is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    gap = float(value) - float(limit)
    return f"{(-gap if key in _ABOVE else gap):.3f}"


def p20_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问（纯函数；数字全部来自 ``data``）。"""
    boot, kpi, promo, training = data["bootstrap"], data["kpi"], data["promotion"], data["training"]
    plain, ci = c19._plain, c19._ci

    def diff(name: str, window: str = "full", metric: str = "sharpe", digits: int = 3) -> str:
        return ci(boot[name][window][metric], digits) if name in boot else "-"

    def kp(code: str, key: str = "sharpe", digits: int = 3) -> str:
        return plain((kpi.get(code) or {}).get(key), digits)

    def verdict(name: str) -> str:
        return (boot.get(name) or {}).get("stable", {}).get("label", "-")

    def brief(code: str, turnover_digits: int = 1) -> str:
        return f"净夏普 {kp(code)}、近 10 折 {kp(code, 'recent_sharpe')}、极差 {kp(code, 'spread')}、年化单边换手 {kp(code, 'turnover', turnover_digits)}×"

    answers: dict[str, str] = {}
    cap = float(data["turnover_cap"])
    rows = data["stage1_table"]
    anchor, candidates = rows[0], rows[1:]
    under = [row for row in candidates if row["turnover_under_cap"]]
    # ① 零训练节流把 C2-fix 压到 ≤ 90× 时还剩多少夏普 / 极差
    answers["stage1"] = (
        f"Stage 1（冻结 C2-fix 预测、只改执行档）：锚点 {anchor['code']}（{_spec(anchor)}）{brief(anchor['code'])}。"
        + "；".join(f"{row['code']}（{_spec(row)}）净夏普 {plain(row['sharpe'])}（保留锚点的 {_pct(row['sharpe_retention'])}）、近 10 折 {plain(row['recent_sharpe'])}、"
                   f"极差 {plain(row['spread'])}、年化单边换手 {plain(row['turnover'], 1)}×" for row in candidates) + "。"
        + f"换手压到 {cap:.0f}× 及以下的零训练档：" + ("、".join(row["code"] for row in under) if under else "没有") + "。"
        + "逐档增量（净夏普差 [90% 区间] / 判定）：" + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in STAGE1_STEPS) + "。"
        + "换手达标的档里，极差低于正式参照 G2-0（" + plain(data["registered_kpi"]["spread"]) + "）的" + _have([row["code"] for row in under if row["spread_below_registered"]])
        + "，低于新基线 G2-0（" + kp("G2-0-new", "spread") + "）的" + _have([row["code"] for row in under if row["spread_below_new_baseline"]]) + "。"
    )
    # ② 放大 lambda_fee 能否把费用梯度拉到预测梯度量级并降低换手与极差
    grad = {code: (training.get(code) or {}).get("grad") or {} for code in ("C2-fix", *LAMBDA_FEE)}

    def ratio(code: str) -> str:
        return plain(grad[code].get("fee_over_pred"), 3)

    def gmed(code: str, key: str) -> Any:
        return (grad[code].get("median") or {}).get(key)

    def rel(code: str, key: str, base: Any) -> str:
        value = gmed(code, key)
        return "-" if value is None or not base else f"{float(value) / float(base):.2f}"

    locked = ((training.get("C2-fix") or {}).get("cost_aware_locked") or {}).get("lambda_fee")
    lam_base = float(locked) if locked is not None else float(SKELETON["lambda_fee"])  # C2-fix 的 λ_fee（对照的起点）
    met = [code for code in LAMBDA_FEE if (grad[code].get("fee_over_pred") or 0.0) >= EXPECTED_FEE_OVER_PRED[code]]
    stage2_codes = (*LAMBDA_FEE, *CROSS)
    under2 = [code for code in stage2_codes if (kpi.get(code) or {}).get("turnover") is not None and kpi[code]["turnover"] <= cap]

    def under_text(base: str) -> str:
        return _have([code for code in under2 if kpi[code]["spread"] is not None and kpi[code]["spread"] < promo[base]["spread"]])

    def _bottleneck(code: str) -> str:  # 一个换手达标的候选对正式参照还卡在净夏普提升还是种子组极差
        checks = promo["candidates"][code]["vs_registered"]["checks"]
        parts = [f"{FAILED_LABELS[key]}{'过线' if checks[key]['passed'] else '差 ' + _gap(key, checks[key])}" for key in ("sharpe_gain", "seed_range")]
        return f"{code}（对正式参照{'、'.join(parts)}）"

    answers["stage2"] = (
        "Stage 2（λ_gross 固定 0.1、只放大 λ_fee；训练内回放与评估同一套统一 P0 执行基线）：费用梯度 / 预测梯度（‖∇fee‖ 与 ‖∇pred‖ 逐折中位数之比）"
        f"在 C2-fix（λ_f = {lam_base:g}，Phase 19 在旧执行规则下训练）是 {ratio('C2-fix')}，在本阶段三场训练里是 "
        + " → ".join(f"{code}（λ_f = {LAMBDA_FEE[code]:.1f}）{ratio(code)}" for code in LAMBDA_FEE) + "。"
        + "登记第 3.2 节的预期约 " + " / ".join(f"{EXPECTED_FEE_OVER_PRED[code]:.2f}×" for code in LAMBDA_FEE) + "，实测"
        + ("达到或超过预期的是 " + "、".join(met) if met else "没有一场达到预期") + "：相对 C2-fix，λ_f 放大到 " + " / ".join(f"{LAMBDA_FEE[code] / lam_base:.0f}" for code in LAMBDA_FEE)
        + " 倍时，‖∇fee‖ 只放大到 " + " / ".join(rel(code, "norm_fee", gmed("C2-fix", "norm_fee")) for code in LAMBDA_FEE) + " 倍，‖∇pred‖ 也变为 "
        + " / ".join(rel(code, "norm_pred", gmed("C2-fix", "norm_pred")) for code in LAMBDA_FEE) + " 倍。"
        + "各自执行档（db03）上的结果：" + "；".join(f"{code} {brief(code)}" for code in LAMBDA_FEE)
        + f"；同一执行档上的 C2-fix 预测（{ANCHOR}）{brief(ANCHOR)}。"
        + "db06 交叉重放：" + "；".join(f"{cross} {brief(cross)}" for cross in CROSS)
        + f"；同一执行档上的 C2-fix 预测（E1）{brief('E1')}。"
        + "配对（净夏普差 [90% 区间] / 判定）："
        + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in (*CROSS_STEPS, *(f"{code}−C2-fix" for code in LAMBDA_FEE))) + "。"
        + f"Stage 2 里换手压到 {cap:.0f}× 及以下的档：" + ("、".join(under2) if under2 else "没有")
        + "；其中极差低于正式参照 G2-0（" + plain(promo["vs_registered"]["spread"]) + "）的" + under_text("vs_registered")
        + "，低于新基线 G2-0（" + plain(promo["vs_new_baseline"]["spread"]) + "）的" + under_text("vs_new_baseline") + "。"
    )
    # ③ 有没有候选通过 G2 六项核心门槛
    review = promo["review_list"]
    passed_any = set(review["vs_registered"]) | set(review["vs_new_baseline"])
    nominated = [cand for cand in CANDIDATES if cand in passed_any]  # 按登记矩阵的顺序列出
    items = [
        f"{cand} 对正式参照 {entry['vs_registered']['n_core_passed']}/6（未过：{_failed(entry['vs_registered'])}）、"
        f"对新基线 {entry['vs_new_baseline']['n_core_passed']}/6（未过：{_failed(entry['vs_new_baseline'])}）"
        for cand, entry in promo["candidates"].items()
    ]
    overall = [cand for cand in CANDIDATES if cand in promo["divergence"]]
    partial = [cand for cand in CANDIDATES if cand in promo.get("item_divergence", {})]
    answers["g2"] = (
        "G2 六项核心门槛（两套参照并列，未舍入数值）：六项全过、进入复核名单的候选 " + ("、".join(nominated) if nominated else "没有")
        + f"；对正式参照 p13a_base 通过 {len(review['vs_registered'])} 个，对新基线 p18_or_g2_0 通过 {len(review['vs_new_baseline'])} 个。"
        + "逐候选的通过项数与未过项：" + "；".join(items) + "。"
        + ("两套参照下整体判定不同的候选：" + "、".join(overall) + "。" if overall else "两套参照下没有候选的整体判定不同（逐候选的通过 / 不通过结论相同）。")
        + ("逐项通过项不同的候选：" + "、".join(partial) + "（见第 5 节）。" if partial else "两套参照的逐项判定完全相同。")
    )
    # ④ 工程复核与下一轮建议
    anchor_check, weak_e4 = data["anchor"], (data.get("weak_filter") or {}).get("E4")
    trained = [training[code] for code in LAMBDA_FEE]
    identity = max((kp_value for kp_value in (entry.get("identity_max") for entry in data["kpi"].values()) if kp_value is not None), default=0.0)
    failures = {
        name: {key: sum(1 for entry in promo["candidates"].values() if key in entry[name]["failed"]) for key in FAILED_LABELS}
        for name in ("vs_registered", "vs_new_baseline")
    }
    pick = (weak_e4 or {}).get("pivot")
    weak_text = (
        f"；E4 的弱信号滤网在基准档拒绝 {pick['n_rejected']:g} 笔（{weak_e4['pivot_group']} 组，其合计笔数等于跨组中位数 "
        f"{weak_e4['median']['n_rejected']:g}；保持空仓 {pick['n_weak_stay']:g}、反手降级为只平旧仓 {pick['n_weak_exit']:g}；另有 {pick['n_history_short_days']:g} 个有候选的决策日"
        f"因历史不足 {weak_e4['lookback_days']:g} 日按登记不拒，受影响名义 {pick['affected_notional']:.4f}）"
        if pick else ""
    )
    near: list[str] = []  # 对正式参照只差一项的候选（Gate 1 这类非数值项不算）及其差距
    for cand, entry in promo["candidates"].items():
        failed = entry["vs_registered"]["failed"]
        if len(failed) == 1 and failed[0] != "gate_1":
            near.append(f"{cand}（差{FAILED_LABELS[failed[0]]} {_gap(failed[0], entry['vs_registered']['checks'][failed[0]])}）")
    tips = [
        (f"进入复核名单的候选（{'、'.join(nominated)}）只进入复核：须研发团队书面冻结架构 / 特征 / 超参数 / 交易规则之后才谈解封盲测集（本阶段一个字节都没有读）"
         if nominated else "没有候选通过 G2 六项核心门槛：不解封盲测集，现役路线与现役账户不变"),
        (f"零训练执行档里换手达标的是 {'、'.join(_bottleneck(row['code']) for row in under)}，净夏普保留锚点的 "
         + " / ".join(_pct(row["sharpe_retention"]) for row in under) if under
         else f"零训练执行档（E1 ~ E4）都没有把换手压到 {cap:.0f}× 以内：只靠提高开仓门槛与调仓死区不够"),
        ("对正式参照只差一项的候选：" + "、".join(near) + "；这些差距都在配对 Bootstrap 的抽样误差之内还是稳定差距，见第 4 节的区间"
         if near else "对正式参照没有只差一项的候选"),
        "T1 ~ T3 相对 C2-fix 同时改变了 λ_fee 与训练内执行规则（Phase 19 的 C2-fix 在旧执行规则下训练），两者的作用没有拆开；"
        "若要单独归因 λ_fee，需要另行登记一场「λ_f = 0.1 + 统一 P0 执行规则」的训练对照",
        "是否把统一 P0 执行基线（缩放后死区 + 订单复核 + 保守订单复核 + 持空符号修正）设为代码默认、是否正式登记「订单复核 + 成本感知交易项」"
        "的可导账本口径（登记第 2.2 节），留研发团队裁定",
        "弱信号滤网只在零训练回放上验证（E4），按登记不配成本感知交易项；要在训练里使用须先定义跨时间块的历史接力口径",
    ]
    answers["review"] = (
        f"工程复核：11 场各只运行一次并入库；锚点 p20_e0_base 与 Phase 19 P0 重放的 p19_a3_c2_fix 逐位相同（{anchor_check['n_values']:,} 个数值，最大绝对差 "
        f"{anchor_check['max_abs_diff']:g}）；全部场次账务恒等式最大误差 {identity:.1e}（门槛 1e-9）；三场训练各 {trained[0]['n_fits']} 次拟合的登记块都带 "
        f"cost_aware.execution（P0 三个执行开关全开），训练内回放恒等式最大误差 {max(entry['identity_max'] for entry in trained):.1e}" + weak_text + "。"
        + "10 个候选的未过项分布——对正式参照：" + "、".join(f"{FAILED_LABELS[key]} {count} 个" for key, count in failures["vs_registered"].items() if count)
        + "；对新基线：" + "、".join(f"{FAILED_LABELS[key]} {count} 个" for key, count in failures["vs_new_baseline"].items() if count) + "。"
        + "下一轮建议（都留研发团队裁定）：" + "；".join(tips) + "。"
    )
    return answers



# --------------------------------------------------------------------------------------
# Markdown 渲染（全部数字来自 data；渲染后自检表格列数）
# --------------------------------------------------------------------------------------
TABLE_CODES: tuple[str, ...] = ("C0-seq", "C2-fix", *RUNS, "G2-0-new", "G2-0-registered")
PLAIN, CI, SPAN = c19._plain, c19._ci, c19._span


def _exec(row: Mapping[str, Any]) -> str:
    return f"entry {row['entry_thresh']:.4f} / exit {row['exit_thresh']:.4f} / 死区 {row['rebalance_deadband']:.2f}"


def _weak_label(row: Mapping[str, Any]) -> str:
    return f"{row['weak_quantile']:.0%} / {row['weak_lookback_days']} 日" if row["weak_quantile"] > 0.0 else "关闭"


def _era_names() -> list[str]:
    return [name.split("（")[0] for name, _, _ in c9.P13_ERAS]


def render_p20_markdown(data: Mapping[str, Any]) -> str:
    """横向对比报告（Markdown）。全部数字来自 ``data``；渲染后自检表格列数。"""
    answers, boot, promo, kpi = data["answers"], data["bootstrap"], data["promotion"], data["kpi"]
    training, flat, weak = data["training"], data["anti_flat"], data["weak_filter"]
    anchor = data["anchor"]
    lines: list[str] = [
        f"# {data['stage']}", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 窗口：{data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}"
        f"（{data['window']['n_folds']} 折，开发验证窗）；基准档 0.08%、每日 UTC 00 主决策；集成组 g1、g2、g3",
        f"- Gate 1（pytest 全绿 + Ruff 零新增告警）：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}",
        "- 数据来源：11 场入库汇总与配置快照（`reports/indep_ai/p20_*/`）、Phase 19 的 P0 回放汇总（`reports/indep_ai/phase19_reward/p0_replay.json`："
        "`C2-fix` / `C0-seq` / 新基线 G2-0 三条冻结预测在同一回测器上的重放）、`p13a_base` 与 `p19_a3_c2_fix` 的入库汇总、各场基准档的本地账本 / 成交明细"
        "（防空仓清单，读前与入库汇总交叉核对）与 `T3_ASVOL` 本地逐日净值（相关性，读前交叉核对）。不重跑训练、不调参、不改任何阈值；"
        "封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。", "",
        "## 0. 首页直答（四问）", "",
        f"① 零训练节流把 C2-fix 压到 ≤ 90× 时还剩多少夏普 / 极差：{answers['stage1']}", "",
        f"② 放大 lambda_fee 能否把费用梯度拉到预测梯度的量级并降低换手与极差：{answers['stage2']}", "",
        f"③ 有没有候选通过 G2 六项核心门槛：{answers['g2']}", "",
        f"④ 工程复核与下一轮建议：{answers['review']}", "",
        "配对统计：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（共享区块、先各组重算指标再取跨组中位数之差）。"
        "「稳定改善」= 全期净夏普差与累计净收益差区间下界都 > 0 且近 10 折两项点估计都不退步；区间跨 0 为「证据不足」；两项全期区间上界都 < 0 为「稳定退步」。", "",
        "## 1. 登记与锚点核对", "",
        f"- 11 场齐全（锚点 1 + Stage 1 候选 4 + Stage 2 训练 3 + db06 交叉重放 3），窗口都是 {data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]} 的 21 折开发验证窗，"
        f"配置的数据右端都封在 {data['window']['oos_end'][:10]}（`sealed_from = {DEV_SEALED_FROM.date().isoformat()}`）。",
        f"- 锚点：`p20_e0_base` 与 Phase 19 P0 重放的 `p19_a3_c2_fix` 逐组逐档逐位相同（净夏普 / 累计净收益 / 净损益 / 手续费 / 资金费 / 年化单边换手 / 成交名义倍数 + 基准档日收益序列，"
        f"共 {anchor['n_values']:,} 个数值，最大绝对差 {anchor['max_abs_diff']:g}）。",
        f"- 全部场次账务恒等式最大误差 {max((entry['identity_max'] or 0.0) for entry in kpi.values()):.1e}（门槛 1e-9）；三场训练各 "
        f"{training['T1']['n_fits']} 次拟合的登记块都带 `cost_aware.execution`（P0 三个执行开关全开）与 `grad_terms`。",
        "- 各份配置相对骨架 `p19_a3_c2_fix` 的差异键与登记矩阵逐项相符：", "",
        "| 代码 | run_id | entry / exit / 死区 | 弱信号滤网 | λ_fee | 预测来源 | 相对骨架的差异键 |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for code, run_id in data["runs"].items():
        row = data["matrix"][code]
        reuse = "本场训练" if row["reuse"] is None else f"`{row['reuse']}`"
        fee = PLAIN(row["lambda_fee"], 1) if row["lambda_fee"] is not None else "—"
        weak_text = "关闭" if row["weak_quantile"] == 0.0 else f"{row['weak_quantile']:.0%} / {row['weak_lookback_days']} 日"
        lines.append(
            f"| {code} | `{run_id}` | {row['entry_thresh']:.4f} / {row['exit_thresh']:.4f} / {row['rebalance_deadband']:.2f} | {weak_text} | {fee} | {reuse} | "
            f"{len(data['config_diffs'][code])} 个 |"
        )
    lines += ["", "## 2. Stage 1 · 零训练执行层换手帕累托（冻结 C2-fix 预测；基准档 0.08%，跨组中位）", "",
              "| 代码 | entry / exit / 死区 | 弱信号滤网 | 0.08% 净夏普 | 保留锚点 | 近 10 折 | 极差 | 年化单边换手 | 换手 ≤ 90× | 累计净收益 | 手续费 |",
              "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |"]
    for row in data["stage1_table"]:
        lines.append(
            f"| {row['code']} | {_exec(row)} | {_weak_label(row)} | {PLAIN(row['sharpe'])} | {_pct(row['sharpe_retention'])} | "
            f"{PLAIN(row['recent_sharpe'])} | {PLAIN(row['spread'])} | {PLAIN(row['turnover'], 1)}× | {'是' if row['turnover_under_cap'] else '否'} | "
            f"{PLAIN(row['net'], 4)} | {PLAIN(row['fees'], 4)} |"
        )
    lines += ["", "Stage 1 逐档增量（配对 Bootstrap；E0 是锚点，只作参照）：", "",
              "| 对照 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] | 近 10 折净夏普差 | 近 10 折累计净收益差 | 判定 |",
              "| :--- | ---: | ---: | ---: | ---: | :--- |"]
    for name in STAGE1_STEPS:
        entry = boot[name]
        lines.append(f"| {name} | {CI(entry['full']['sharpe'])} | {CI(entry['full']['total_return'], 4)} | {CI(entry['recent']['sharpe'])} | "
                     f"{CI(entry['recent']['total_return'], 4)} | {entry['stable']['label']} |")
    lines += ["", "## 3. Stage 2 · λ_fee × 执行档（3 × 2；另列 λ_f = 0.1 的 Phase 19 `C2-fix` 作对照）", "",
              "每格：0.08% 净夏普（近 10 折；极差；年化单边换手）。", "",
              "| λ_fee（预测来源） | 执行档 db03：entry 0.0020 / 死区 0.03 | 执行档 db06：entry 0.0030 / 死区 0.06 |",
              "| :--- | :--- | :--- |"]

    def cell(code: str) -> str:
        return f"{code}：{PLAIN(kpi[code]['sharpe'])}（{PLAIN(kpi[code]['recent_sharpe'])}；{PLAIN(kpi[code]['spread'])}；{PLAIN(kpi[code]['turnover'], 1)}×）"

    lines.append(f"| 0.1（Phase 19 `C2-fix`，旧执行规则下训练） | {cell(ANCHOR)} | {cell('E1')} |")
    for cross, own in CROSS.items():  # CROSS：交叉重放 → 它的训练场次
        lines.append(f"| {LAMBDA_FEE[own]:.1f}（`{data['runs'][own]}`，统一 P0 执行基线下训练） | {cell(own)} | {cell(cross)} |")
    lines += ["", "Stage 2 登记对照（配对 Bootstrap）：", "",
              "| 对照 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] | 近 10 折净夏普差 | 判定 |", "| :--- | ---: | ---: | ---: | :--- |"]
    for name in (*CROSS_STEPS, *(f"{code}−C2-fix" for code in LAMBDA_FEE)):
        entry = boot[name]
        lines.append(f"| {name} | {CI(entry['full']['sharpe'])} | {CI(entry['full']['total_return'], 4)} | {CI(entry['recent']['sharpe'])} | {entry['stable']['label']} |")
    lines += ["", "### 3.1 训练诊断（189 次拟合的逐折中位数再取中位；`C2-fix` 是 Phase 19 的入库训练，只作参照）", "",
              "梯度诊断来自 `grad_terms`：三项都是对共享主干最后一层参数的梯度范数，`‖∇fee‖ / ‖∇pred‖` 是两个中位数之比；裁剪率是触发全局范数裁剪的更新步占比。"
              "最佳轮 g / f 是最佳轮那次前向里成本感知两项的精确回放取值（按日折算、再除以 return_scale，未乘 λ）：f 是手续费项，"
              "g 是成交时按上一小时收盘价到开盘价的盯市变动计的费前交易损耗项。单次拟合耗时含训练内回放。",
              "",
              "| 代码 | λ_f | 训练内回放的执行规则 | ‖∇pred‖ | ‖∇fee‖ | ‖∇gross‖ | ‖∇fee‖ / ‖∇pred‖ | ‖∇gross‖ / ‖∇pred‖ | cos(pred, fee) | cos(fee, gross) | 裁剪率 | 空头成交占比 | 验证主任务损失 | 最佳轮 | 最佳轮 g / f | 恒等式最大误差 | 单次拟合耗时 |",
              "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for code in ("C2-fix", *LAMBDA_FEE):
        tr = training[code]
        med = (tr.get("grad") or {}).get("median") or {}
        g = tr.get("grad") or {}
        regime = "统一 P0 执行基线" if tr.get("execution") == EXECUTION else "阶段十六旧执行规则"
        lines.append(
            f"| {code} | {PLAIN((tr.get('cost_aware_locked') or {}).get('lambda_fee'), 1)} | {regime} | {PLAIN(med.get('norm_pred'), 4)} | {PLAIN(med.get('norm_fee'), 4)} | "
            f"{PLAIN(med.get('norm_gross'), 4)} | {PLAIN(g.get('fee_over_pred'), 3)} | {PLAIN(g.get('gross_over_pred'), 3)} | {PLAIN(med.get('cos_pred_fee'), 3)} | "
            f"{PLAIN(med.get('cos_fee_gross'), 3)} | {_pct(med.get('clip_rate'), 1)} | {PLAIN(g.get('fill_short_share'), 3)} | "
            f"{SPAN(tr['val_loss'], lambda v: f'{v:.4f}')} | {SPAN(tr['best_epoch'], lambda v: f'{v:g}')} | "
            f"{SPAN(tr['best_g'], lambda v: f'{v:.4f}')} / {SPAN(tr['best_f'], lambda v: f'{v:.4f}')} | {tr['identity_max']:.1e} | {tr['train_seconds'] / tr['n_fits']:.1f} 秒 |"
        )

    lines += ["", "## 4. 登记对照的配对 Bootstrap（10 个候选各对两条基线；全期与近 10 折分列）", "",
              "| 候选 | 对 C0-seq 全期净夏普差 [90% 区间] | 对 C0-seq 近 10 折 | 判定 | 对 C2-fix 全期净夏普差 [90% 区间] | 对 C2-fix 近 10 折 | 判定 |",
              "| :--- | ---: | ---: | :--- | ---: | ---: | :--- |"]
    for cand in data["candidates"]:
        left, right = boot[f"{cand}−C0-seq"], boot[f"{cand}−C2-fix"]
        lines.append(
            f"| {cand} | {CI(left['full']['sharpe'])} | {CI(left['recent']['sharpe'])} | {left['stable']['label']} | "
            f"{CI(right['full']['sharpe'])} | {CI(right['recent']['sharpe'])} | {right['stable']['label']} |"
        )
    lines += ["", "同一组对照的累计净收益差（全期 [90% 区间] / 近 10 折 [90% 区间]）：", "",
              "| 候选 | 对 C0-seq | 对 C2-fix |", "| :--- | ---: | ---: |"]
    for cand in data["candidates"]:
        left, right = boot[f"{cand}−C0-seq"], boot[f"{cand}−C2-fix"]
        lines.append(f"| {cand} | {CI(left['full']['total_return'], 4)} / {CI(left['recent']['total_return'], 4)} | {CI(right['full']['total_return'], 4)} / {CI(right['recent']['total_return'], 4)} |")
    lines += ["", "## 5. G2 六项核心门槛（两套参照并列；未舍入数值）", "",
              "| 候选 | 0.08% 净夏普 | 近 10 折 | 极差 | 年化单边换手 | 正式参照通过 | 新基线通过 | 未过项（正式参照 / 新基线） |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for cand in data["candidates"]:
        entry = promo["candidates"][cand]
        a, b = entry["vs_registered"], entry["vs_new_baseline"]
        lines.append(
            f"| {cand} | {PLAIN(a['sharpe'])} | {PLAIN(a['recent_sharpe'])} | {PLAIN(a['spread'])} | {PLAIN(a['turnover'], 1)}× | "
            f"{a['n_core_passed']}/6 | {b['n_core_passed']}/6 | {_failed(a)} / {_failed(b)} |"
        )
    reg, new = promo["vs_registered"], promo["vs_new_baseline"]
    lines += [
        "", f"正式参照 G2-0（`{REGISTERED_RUN}` 入库汇总，旧死区旧规则）：净夏普 {PLAIN(reg['sharpe'])}、近 10 折 {PLAIN(reg['recent_sharpe'])}、极差 {PLAIN(reg['spread'])}、"
        f"年化单边换手 {PLAIN(data['registered_kpi']['turnover'], 1)}×。新基线 G2-0（`{REF_RUNS['G2-0-new']}` 的 P0 重放）：净夏普 {PLAIN(new['sharpe'])}、"
        f"近 10 折 {PLAIN(new['recent_sharpe'])}、极差 {PLAIN(new['spread'])}、年化单边换手 {PLAIN(new['turnover'], 1)}×。",
        f"两条对照基线（Phase 19 P0 重放）：`C0-seq` 净夏普 {PLAIN(kpi['C0-seq']['sharpe'])}、近 10 折 {PLAIN(kpi['C0-seq']['recent_sharpe'])}、极差 {PLAIN(kpi['C0-seq']['spread'])}、"
        f"换手 {PLAIN(kpi['C0-seq']['turnover'], 1)}×；`C2-fix` 净夏普 {PLAIN(kpi['C2-fix']['sharpe'])}、近 10 折 {PLAIN(kpi['C2-fix']['recent_sharpe'])}、"
        f"极差 {PLAIN(kpi['C2-fix']['spread'])}、换手 {PLAIN(kpi['C2-fix']['turnover'], 1)}×。",
        "第 5 项（与 `T3_ASVOL` 日收益相关性 abs(ρ) ≤ 0.20，重叠窗 2023-12 ~ 2026-05）："
        + "、".join(f"{cand} {PLAIN(data['correlation']['by_code'][cand]['max_abs'])}" for cand in data["candidates"])
        + f"（相关性完备 = {data['correlation']['complete']}）。",
    ]
    lines += ["", "## 6. 防空仓清单与执行计数（基准档；跨组中位）", "",
              "成交明细行数来自本地成交明细（入库成交笔数 + 缺线强平笔数，读前逐组核对）；执行计数表里的成交笔数是入库汇总的 `counts.n_fills`"
              "（决策成交，不含缺线强平）。", "",
              "| 代码 | 平均总敞口 | 持仓小时占比 | 最长空仓（日） | 年化单边换手（初始净值口径） | 按成交前权益折算的换手 | 成交明细行数 | 手续费占费前损益 | 日线最大回撤 | 最差月 |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for code in TABLE_CODES:
        row, ok = flat[code], data["local_facts_complete"][code]
        lines.append(
            f"| {code} | {PLAIN(row['avg_gross_exposure'], 3) if ok else '—'} | {_pct(row['holding_share'], 2) if ok else '—'} | "
            f"{PLAIN(row['longest_flat_stretch_days'], 1) if ok else '—'} | {PLAIN(kpi[code]['turnover'], 1)}× | {PLAIN(row['turnover_scaled'], 1) if ok else '—'}× | "
            f"{PLAIN(row['n_fills'], 0) if ok else '—'} | {_pct(row['fee_share_of_pre_fee'], 1)} | {PLAIN(row['max_drawdown'], 4)} | {PLAIN(row['worst_month'], 4)} |"
        )
    missing = [code for code in TABLE_CODES if not data["local_facts_complete"][code]]
    if missing:
        lines += ["", f"本机没有这些场次的本地账本 / 成交明细，防空仓各项记 —：{'、'.join(missing)}。"]
    if weak.get("E4") and weak["E4"].get("pivot"):
        pick = weak["E4"]["pivot"]
        lines += [
            "", f"`E4` 的弱信号滤网触发统计（基准档；下列分解取 `{weak['E4']['pivot_group']}` 组的整组数字——它的合计笔数 {PLAIN(pick['n_rejected'], 0)} 就是三个集成组合计笔数的跨组中位数，"
            "分解项只在同一组内可加）：有可选新腿候选的决策日 "
            f"{PLAIN(pick['n_candidate_days'], 0)}、其中历史不足 {weak['E4']['lookback_days']:g} 日按登记不拒 {PLAIN(pick['n_history_short_days'], 0)}、"
            f"空仓新开被拒（保持空仓）{PLAIN(pick['n_weak_stay'], 0)}、反手降级为只平旧仓 {PLAIN(pick['n_weak_exit'], 0)}、合计 {PLAIN(pick['n_rejected'], 0)} 笔，"
            f"受影响名义 {PLAIN(pick['affected_notional'], 4)}（初始净值单位）。三个集成组各自的合计笔数："
            + " / ".join(f"{group} {PLAIN(weak['E4']['groups'][group]['n_rejected'], 0)}" for group in weak["E4"]["groups"]) + "。",
        ]
    lines += ["", "执行计数（基准档；跨组中位）：", "",
              "| 代码 | 决策点 | " + " | ".join(COUNT_LABELS) + " |",
              "| :--- | " + " | ".join("---:" for _ in COUNT_KEYS) + " |"]
    for code in RUNS:
        picked = data["counts"][code]["median"]
        lines.append(f"| {code} | " + " | ".join(PLAIN(picked[key], 0) for key in COUNT_KEYS) + " |")
    lines += ["", "## 7. 稳健性复核（只描述：五档成本 + Maker、6 相位、三段时代、三大崩盘切片）", "",
              "基准档 0.08% 外四档的净夏普与 6 相位的净夏普范围（跨组中位）：", "",
              "| 代码 | 0.05% | 0.08% | 0.10% | 0.15% | Maker | 相位净夏普范围 |", "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for code in TABLE_CODES:
        cost = data["robustness"][code]["cost"]
        phases = [value for value in data["robustness"][code]["phases"].values() if value is not None]
        window = "-" if not phases else f"{PLAIN(min(phases))} ~ {PLAIN(max(phases))}"
        lines.append(
            f"| {code} | {PLAIN(cost['0.0500%']['sharpe'])} | {PLAIN(cost['0.0800%']['sharpe'])} | {PLAIN(cost['0.1000%']['sharpe'])} | "
            f"{PLAIN(cost['0.1500%']['sharpe'])} | {PLAIN(cost['maker']['sharpe'])} | {window} |"
        )
    names = [name for name, _, _ in (*c9.P13_ERAS, *c9.P13_CRASHES)]
    lines += ["", "三段时代与三大崩盘切片（0.08% 档净夏普；跨组中位）：", "",
              "| 代码 | " + " | ".join(_era_names() + [name for name, _, _ in c9.P13_CRASHES]) + " |",
              "| :--- | " + " | ".join("---:" for _ in names) + " |"]
    for code in TABLE_CODES:
        rob = data["robustness"][code]
        cells = [PLAIN(block["sharpe"]["median"]) for block in rob["eras"].values()] + [PLAIN(block["sharpe"]["median"]) for block in rob["crashes"].values()]
        lines.append(f"| {code} | " + " | ".join(cells) + " |")
    lines += ["", "## 8. 口径说明", "", *(f"- {item}" for item in data["caveats"]), ""]
    return c19._check_tables("\n".join(lines))


__all__ = [
    "ANCHOR", "BASE_TAG", "BASES", "BOOT", "CANDIDATES", "CONTRASTS", "COUNT_KEYS", "COUNT_LABELS", "CROSS", "CROSS_STEPS", "DIVERGENCE_SOURCE", "EXECUTION",
    "EXPECTED_FEE_OVER_PRED", "LAMBDA_FEE",
    "LEVEL_LABELS", "LEVEL_TAGS", "LOCAL_KEYS", "MATRIX", "OUT_DIR", "P0_DIR", "P0_REPORT", "P0_SWITCHES", "P20_CAVEATS", "REF_RUNS", "REGISTERED",
    "REGISTERED_RUN", "REPORT", "RECENT", "RECENT_END", "RECENT_START", "RUNS", "SOURCE", "STAGE", "STAGE1", "STAGE1_STEPS", "TABLE_CODES",
    "TURNOVER_CAP", "anchor_check", "anti_flat", "build_p20_report", "check_runs", "correlation_facts", "count_facts", "expected_diff", "load_p0_replay",
    "load_summaries", "local_facts", "p20_answers", "p20_promotion", "paired_contrast", "replay_view", "render_p20_markdown", "robustness_facts",
    "slice_tables", "stage1_rows", "summary_view", "training_facts", "weak_filter_facts",
]
