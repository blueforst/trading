"""【独立 AI 线 · 阶段二十一】横向对比与实验报告（只读；docs/PHASE21_REGISTER.md 第 5 ~ 7 节）。

只读已落盘的产物：8 场入库汇总与配置快照（Stage 1 四场训练 ``G5F3`` / ``G5F5`` / ``G3F2`` / ``G3F3`` 与四场零训练 ``db06``
交叉重放）、Phase 20 三个锚点的入库汇总（``T2`` / ``T2-db06`` / ``T3``）、Phase 19 的 P0 回放汇总（``reports/indep_ai/phase19_reward/
p0_replay.json``：新基线 G2-0 的冻结预测在 P0 回测器上的重放）、已登记的正式参照 G2-0（``reports/indep_ai/p13a_base/summary.json``）、
骨架 ``p20_t2_c2_f06`` 与 ``T1`` / ``C2-fix`` 的入库汇总（梯度诊断的对照）、各场基准档的本地账本 / 成交明细（防空仓清单，读前与入库
汇总交叉核对）、``T3_ASVOL`` 的本地逐日净值（相关性，读前交叉核对）与 21 折开发池的全部入库汇总（DSR 试验池，经 ``dsr`` 模块的
快照认定规则）。不重跑训练、不调参、不改任何阈值。

首页四问（登记第 6.6 节）：① 降 ``lambda_gross`` 有没有把 ``‖∇gross‖ / ‖∇pred‖`` 压回登记的平衡区，种子组极差各是多少；② 四场训练与
四场 ``db06`` 交叉重放对 Phase 20 锚点与新基线的 16 组配对增量；③ 有没有候选通过 G2 六项核心门槛（两套参照），第七项观察门槛
``DSR(N_eff) ≥ 0.95`` 与 6 相位下限的通过情况；④ 工程复核与下一轮建议。
配对统计沿用登记第 6.1 节：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（与阶段二十同一引擎）。G2 六项核心门槛两套参照并列
（正式参照 = ``p13a_base`` 入库汇总；新基线 = ``p18_or_g2_0`` 在 P0 回测器上的重放）。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import DEV_SEALED_FROM
from . import compare_p9 as c9
from . import compare_p19 as c19
from . import compare_p20 as c20
from . import dsr
from . import eval_common as ec

STAGE = "阶段二十一 梯度平衡治本（降 lambda_gross 压极差）与多进程训练提速 · 横向对比"
OUT_DIR = "reports/indep_ai/phase21_grad_balance"
REPORT = "comparison"
BASE_TAG = c20.BASE_TAG
BOOT: dict[str, Any] = dict(c20.BOOT)
RECENT = c20.RECENT
RECENT_START, RECENT_END = c20.RECENT_START, c20.RECENT_END
LEVEL_TAGS: tuple[str, ...] = c20.LEVEL_TAGS
TURNOVER_CAP = float(ec.G2_PROMOTION["turnover_max"])

TEMPLATE = "p20_t2_c2_f06"  # 8 份配置的共同骨架（登记第 5 节）
P0_SWITCHES: tuple[str, ...] = c20.P0_SWITCHES
EXECUTION: dict[str, bool] = dict(c20.EXECUTION)
# 骨架 p20_t2_c2_f06 的登记常数（配置差异核对用）
SKELETON: dict[str, float] = {"entry_thresh": 0.0020, "exit_thresh": 0.0004, "rebalance_deadband": 0.03, "lambda_fee": 0.6, "lambda_gross": 0.1}

# 代码 → run_id（Stage 1 四场训练、Stage 2 四场 db06 交叉重放）
RUNS: dict[str, str] = {
    "G5F3": "p21_g05_f03", "G5F5": "p21_g05_f05", "G3F2": "p21_g03_f02", "G3F3": "p21_g03_f03",
    "G5F3-db06": "p21_g05_f03_db06", "G5F5-db06": "p21_g05_f05_db06", "G3F2-db06": "p21_g03_f02_db06", "G3F3-db06": "p21_g03_f03_db06",
}
STAGE1: tuple[str, ...] = ("G5F3", "G5F5", "G3F2", "G3F3")
CROSS: dict[str, str] = {"G5F3-db06": "G5F3", "G5F5-db06": "G5F5", "G3F2-db06": "G3F2", "G3F3-db06": "G3F3"}
STAGE2: tuple[str, ...] = tuple(CROSS)
CANDIDATES: tuple[str, ...] = (*STAGE1, *STAGE2)
# Phase 20 锚点（只作对照，不判定）与梯度诊断的对照训练
ANCHORS: dict[str, str] = {"T2": "p20_t2_c2_f06", "T2-db06": "p20_t2_db06", "T3": "p20_t3_c2_f10"}
# Phase 20 三个锚点入库快照里的执行档 (entry, exit, 死区)：T2-db06 的 exit 是 0.0004，与本阶段 Stage 2 的 0.0006 不同（登记第 5 节）
ANCHOR_TIERS: dict[str, tuple[float, float, float]] = {"T2": (0.0020, 0.0004, 0.03), "T2-db06": (0.0030, 0.0004, 0.06), "T3": (0.0020, 0.0004, 0.03)}
TRAINING_RUNS: dict[str, str] = {"C2-fix": "p19_a3_c2_fix", "T1": "p20_t1_c2_f03", "T2": "p20_t2_c2_f06", "T3": "p20_t3_c2_f10"}  # 梯度诊断的对照训练（都有逐折登记）
GRADIENT_CODES: tuple[str, ...] = ("C2-fix", "T1", "T2", "T3", *STAGE1)
# 登记矩阵：代码 → (lambda_gross, lambda_fee, entry, exit, 死区, 预测来源 run_id)
MATRIX: dict[str, tuple[float, float, float, float, float, str | None]] = {
    "G5F3": (0.05, 0.30, 0.0020, 0.0004, 0.03, None), "G5F5": (0.05, 0.50, 0.0020, 0.0004, 0.03, None),
    "G3F2": (0.03, 0.20, 0.0020, 0.0004, 0.03, None), "G3F3": (0.03, 0.30, 0.0020, 0.0004, 0.03, None),
    "G5F3-db06": (0.05, 0.30, 0.0030, 0.0006, 0.06, "p21_g05_f03"), "G5F5-db06": (0.05, 0.50, 0.0030, 0.0006, 0.06, "p21_g05_f05"),
    "G3F2-db06": (0.03, 0.20, 0.0030, 0.0006, 0.06, "p21_g03_f02"), "G3F3-db06": (0.03, 0.30, 0.0030, 0.0006, 0.06, "p21_g03_f03"),
}
MATRIX_KEYS: tuple[str, ...] = ("lambda_gross", "lambda_fee", "entry_thresh", "exit_thresh", "rebalance_deadband", "reuse")
# Phase 19 P0 重放里的新基线参照
REF_RUNS: dict[str, str] = {"G2-0-new": "p18_or_g2_0"}
REGISTERED = "G2-0-registered"
REGISTERED_RUN = "p13a_base"
# 登记对照（名称 → (前者, 后者)）：16 组，顺序同 docs/phase21_matrix.yaml
CONTRAST_PAIRS: dict[str, tuple[str, str]] = {
    "G5F3−T2": ("G5F3", "T2"), "G5F5−T3": ("G5F5", "T3"), "G3F2−T2": ("G3F2", "T2"), "G3F3−T3": ("G3F3", "T3"),
    "G5F3-db06−T2-db06": ("G5F3-db06", "T2-db06"), "G5F5-db06−T2-db06": ("G5F5-db06", "T2-db06"),
    "G3F2-db06−T2-db06": ("G3F2-db06", "T2-db06"), "G3F3-db06−T2-db06": ("G3F3-db06", "T2-db06"),
    "G5F3-db06−G5F3": ("G5F3-db06", "G5F3"), "G5F5-db06−G5F5": ("G5F5-db06", "G5F5"), "G3F2-db06−G3F2": ("G3F2-db06", "G3F2"),
    "G3F3-db06−G3F3": ("G3F3-db06", "G3F3"),
    "G5F3-db06−G2-0-new": ("G5F3-db06", "G2-0-new"), "G5F5-db06−G2-0-new": ("G5F5-db06", "G2-0-new"),
    "G3F2-db06−G2-0-new": ("G3F2-db06", "G2-0-new"), "G3F3-db06−G2-0-new": ("G3F3-db06", "G2-0-new"),
}
CONTRASTS: dict[str, dict[str, float]] = {name: {left: 1.0, right: -1.0} for name, (left, right) in CONTRAST_PAIRS.items()}
CONTRAST_GROUPS: dict[str, tuple[str, ...]] = {
    "stage1": ("G5F3−T2", "G5F5−T3", "G3F2−T2", "G3F3−T3"),
    "stage2": ("G5F3-db06−T2-db06", "G5F5-db06−T2-db06", "G3F2-db06−T2-db06", "G3F3-db06−T2-db06"),
    "cross": ("G5F3-db06−G5F3", "G5F5-db06−G5F5", "G3F2-db06−G3F2", "G3F3-db06−G3F3"),
    "baseline": ("G5F3-db06−G2-0-new", "G5F5-db06−G2-0-new", "G3F2-db06−G2-0-new", "G3F3-db06−G2-0-new"),
}
# 只描述的目标诊断（登记第 1 节与第 6.5 节；都不进判定）
GRAD_BAND: tuple[float, float] = (1.3, 2.2)  # ‖∇gross‖ / ‖∇pred‖ 的平衡区
SEED_RANGE_IDEAL = 0.18  # 种子组极差的理想线（门槛本身是正式参照的极差）
PHASE_FLOOR_TARGET = 0.90  # 6 相位下限的目标
DSR_PASS = float(dsr.DSR_PASS)

P21_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    ("① 统一 P0 执行基线：本阶段 8 份配置都显式打开 `model.params.short_slope_fixed`、`trading.deadband_post_scale`、`trading.order_risk_review` 与"
     " `trading.order_review_conservative`（弱信号滤网显式写 0.0）；代码默认值全部仍是关闭。训练内回放与评估走同一套规则（Phase 20 登记第 2.2 节，"
     "研发团队本轮已正式确认）。"),
    ("② 两套参照：`vs_registered` = 已登记的正式参照 G2-0（`p13a_base` 入库汇总，旧死区旧规则），`vs_new_baseline` = 同回测器上的新基线 G2-0"
     "（Phase 19 `p0_replay.json` 里 `p18_or_g2_0` 的 P0 重放）；两套判定分歧时逐项列出，不切换参照。Phase 20 三个锚点（`T2` / `T2-db06` / `T3`）"
     "取入库汇总，与 Phase 21 的场次是同一套执行规则（统一 P0），只作对照、不判定；但执行档不全是同一档：锚点 `T2-db06` 是 entry 0.0030 / exit 0.0004 /"
     " 死区 0.06，本阶段 Stage 2 是 entry 0.0030 / exit 0.0006 / 死区 0.06（exit 不同，登记第 5 节），所以「Stage 2 对 T2-db06」的四组对照同时含"
     " exit 门槛的差异，读数时不能当成只换了 λ。"),
    ("③ 配对 Bootstrap：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；各场各集成组基准档日收益对齐同一日历，同一次抽样所有场次与集成组共享日期，"
     "先各组重算指标再取跨组中位数之差。「稳定改善 / 稳定退步 / 证据不足」沿用阶段十八 ~ 二十的登记口径，只描述、不进任何判定。"),
    ("④ 年化单边换手有两个口径：G2 第 4 项用的是原初始净值口径（成交名义之和 ÷ 初始净值 ÷ 年数 = 12 × 月度单边换手）；"
     "按成交前权益折算的换手另在防空仓清单里报告，只描述。"),
    ("⑤ 第七项观察门槛（Diagnostic Gate 7）只观察、不作一票否决：试验池 = `dsr.summarize_dev_trial_pool` 的 21 折开发池全部入库运行 × 集成组"
     "（含本阶段的 8 场，所以 `n_raw` / `n_eff` / `sr_var_daily` 随入库树变化）；逐集成组在基准档日收益上算 PSR / DSR(N_eff) / DSR(N_raw)，"
     "取中位集成组（与 G2 六项同一取组口径）对 0.95 判定，另报过线的集成组数；`DSR(N_raw)` 只作极端保守压力参考。DSR 历史体检名单里的 `G2-0-new`"
     " 是 `p18_or_g2_0` 的 Phase 18 入库汇总，与本报告新基线参照所用的 P0 重放不是同一条序列。"),
    ("⑥ 梯度诊断（`grad_terms`）是 189 次拟合的逐折中位数再取中位数；比值是两个中位数之比。平衡区 1.3× ~ 2.2×、种子组极差理想线 0.18 与"
     " 6 相位下限 ≥ 0.90 都是任务书的目标诊断，只作标注，不进任何判定。"),
    ("⑦ 与 `T3_ASVOL` 的日收益相关性只在重叠窗（2023-12 ~ 2026-05）上计算：读它的本地逐日净值（`compare_p9.load_rule_run`，读前与入库汇总交叉核对）。"
     "开发验证窗按 AGENTS.md 第 6 节属于开发与内部验证池，本报告所有结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）"
     "与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"),
    ("⑧ 防空仓清单（平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的换手）读各场基准档的本地账本 / 成交明细（不入库），读前与入库汇总核对"
     "（成交名义之和 = 入库换手倍数、期末权益 − 1 = 入库净损益）；本机没有这些明细时整段记缺失，不猜数。"),
    ("⑨ Stage 1 四场训练登记的启动方式是 `--workers 3`（按种子切给 3 个子进程并行；实际使用的子进程数登记在各场汇总的 `workers` 键里，见第 1 节"
     "与首页 ④）：子进程调用与单进程循环同一个逐种子函数，逐位一致由登记第 4 节的单测与真实面板静默干跑核对；多进程只是执行方式，汇总里除耗时、"
     "内存峰值与登记子进程数的 `workers` 键外没有任何键不同。"),
)

# --------------------------------------------------------------------------------------
# 读取：8 场入库汇总、配置差异核对（登记第 5 节与第 6.7 节的停止条件）
# --------------------------------------------------------------------------------------
_summary, _snapshot_flat, _fold_rows = c20._summary, c20._snapshot_flat, c20._fold_rows


def expected_diff(code: str) -> set[str]:
    """一份 ``p21_*`` 配置相对骨架 ``p20_t2_c2_f06`` 允许出现的差异键（登记第 5 节的矩阵：运行名、两个 λ；交叉重放另加执行档三项）。"""
    gross, fee, entry, exit_, deadband, _ = MATRIX[code]
    keys = {"run.name"}
    if gross != SKELETON["lambda_gross"]:
        keys.add("model.params.cost_aware.lambda_gross")
    if fee != SKELETON["lambda_fee"]:
        keys.add("model.params.cost_aware.lambda_fee")
    keys.update(f"trading.{name}" for name, value in (("entry_thresh", entry), ("exit_thresh", exit_), ("rebalance_deadband", deadband)) if value != SKELETON[name])
    return keys


def load_summaries(root: Path) -> dict[str, dict[str, Any]]:
    """8 场入库汇总（代码 → ``summary.json``）；缺任何一场即报错。"""
    summaries: dict[str, dict[str, Any]] = {}
    for code, run_id in RUNS.items():
        summary = _summary(root, run_id)
        if str(summary.get("run_id")) != run_id:
            raise ValueError(f"{run_id} 的汇总 run_id 是 {summary.get('run_id')!r}")
        summaries[code] = summary
    return summaries


def check_runs(root: Path, summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """受控实验自洽核对：场次齐全、窗口 / 折数 / 封存、阶段标注、五档成本、恒等式、弱信号滤网未开、配置与登记矩阵逐键相符、P0 开关全开、
    成本感知常数、复用来源、训练登记。任何一项不符直接报错。"""
    from .pipeline import STAGE_P21

    if set(summaries) != set(RUNS):
        raise FileNotFoundError(f"阶段二十一的场次不是登记的 {list(RUNS)}：{sorted(summaries)}")
    for code, summary in summaries.items():
        window = summary["window"]
        if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
            raise ValueError(f"{RUNS[code]} 的窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
        if datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{RUNS[code]} 的面板右端 {window['panel_end']} 越过了封存起点")
        if summary.get("stage") != STAGE_P21:
            raise ValueError(f"{RUNS[code]} 没有登记为阶段二十一的运行（stage = {summary.get('stage')!r}）")
        groups, order = [str(g) for g in summary["seeds"]], [str(tag) for tag in summary["cost"]["order"]]
        if tuple(order) != LEVEL_TAGS or str(summary["cost"]["base_tag"]) != BASE_TAG:
            raise ValueError(f"{RUNS[code]} 的成本档不是登记的五档（基准 {BASE_TAG}）：{order}")
        identity = max(float(summary["runs"][g]["levels"][t].get("identity_error") or 0.0) for g in groups for t in order)
        if identity > 1e-9:
            raise ValueError(f"{RUNS[code]} 的账务恒等式最大误差 {identity:.3e} 超过 1e-9")
        if summary.get("weak_entry_filter") is not None:
            raise ValueError(f"{RUNS[code]} 登记了弱信号滤网的触发统计，但登记矩阵里滤网是关闭的")
    source = _snapshot_flat(root, TEMPLATE)
    rows_seen: dict[str, int] = {}
    workers: dict[str, int] = {}
    for code, run_id in RUNS.items():
        snap, summary = _snapshot_flat(root, run_id), summaries[code]
        diff = {key for key in set(snap) | set(source) if snap.get(key) != source.get(key)}
        if diff != expected_diff(code):
            raise ValueError(f"{code}（{run_id}）的配置与骨架 {TEMPLATE} 的差异不是登记的 {sorted(expected_diff(code))}：{sorted(diff)}")
        for key in P0_SWITCHES:
            if snap.get(f"trading.{key}") is not True:
                raise ValueError(f"{run_id} 没有打开 trading.{key}")
        if snap.get("model.params.short_slope_fixed") is not True:
            raise ValueError(f"{run_id} 没有打开 model.params.short_slope_fixed")
        gross, fee, entry, exit_, deadband, reuse = MATRIX[code]
        if (snap.get("trading.entry_thresh"), snap.get("trading.exit_thresh"), snap.get("trading.rebalance_deadband")) != (entry, exit_, deadband):
            raise ValueError(f"{run_id} 的执行档（entry / exit / deadband）不是登记的 {(entry, exit_, deadband)}")
        if float(snap.get("trading.weak_entry_filter_quantile") or 0.0) != 0.0 or snap.get("trading.weak_entry_filter_lookback_days") is not None:
            raise ValueError(f"{run_id} 的弱信号滤网没有关闭（登记：分位显式写 0.0、不写回看日）")
        if snap.get("run.fold_cache") is not True:
            raise ValueError(f"{run_id} 没有打开 run.fold_cache")
        if str(snap.get("data.sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snap.get("data.end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{run_id} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        locked = summary["model"].get("cost_aware") or {}
        if locked.get("lambda_gross") != gross or locked.get("lambda_fee") != fee:
            raise ValueError(f"{run_id} 的成本感知常数（lambda_gross / lambda_fee）与登记不符：{locked}")
        reused = summary.get("reused_predictions_from")
        if reuse is not None:  # 零训练回放：必须复用登记的 Stage 1 冻结预测（预测来源 run_id；本场训练的 MATRIX 里是 None）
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
        rows_seen[code], workers[code] = len(rows), int(summary.get("workers") or 1)
    anchor_tiers: dict[str, tuple[float, float, float]] = {}
    for code, run_id in ANCHORS.items():  # 锚点的执行档取入库快照：Stage 2 对 T2-db06 的四组对照同时含 exit 门槛的差异，报告里必须如实写出
        snap = _snapshot_flat(root, run_id)
        tier_ = (float(snap.get("trading.entry_thresh")), float(snap.get("trading.exit_thresh")), float(snap.get("trading.rebalance_deadband")))
        if tier_ != ANCHOR_TIERS[code]:
            raise ValueError(f"Phase 20 锚点 {code}（{run_id}）的执行档 {tier_} 不是登记的 {ANCHOR_TIERS[code]}")
        anchor_tiers[code] = tier_
    return {
        "window": dict(summaries[STAGE1[0]]["window"]), "sealed": True, "diffs": {code: sorted(expected_diff(code)) for code in RUNS},
        "n_training_rows": rows_seen, "workers": workers, "anchor_tiers": anchor_tiers,
    }


# --------------------------------------------------------------------------------------
# 统计：G2 六项（双参照）、第七项观察门槛、6 相位下限、梯度诊断对比表
# --------------------------------------------------------------------------------------
def _core(view: Mapping[str, Any]) -> dict[str, Any]:
    return c20._core(view)


DIVERGENCE_SOURCE = c20.DIVERGENCE_SOURCE


def p21_promotion(
    views: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Any], correlation: Mapping[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`，未舍入数值），两套参照并列：``vs_registered`` = 已登记的
    正式参照 G2-0（``p13a_base`` 入库汇总，旧规则），``vs_new_baseline`` = 同回测器上的新基线 G2-0（``p18_or_g2_0`` 的 P0 重放）。
    ``registered`` 与 ``views`` 里的各场都是 :func:`src.indep_ai.compare_p20.summary_view` / ``replay_view`` 的视图。"""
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
            out["divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": DIVERGENCE_SOURCE}
        elif left["failed"] != right["failed"]:
            out["item_divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": DIVERGENCE_SOURCE}
    return out


def gate7_facts(scan: Mapping[str, Any], pool: Mapping[str, Any], run_ids: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """第七项观察门槛（Diagnostic Gate 7，登记第 6.4 节）：各场逐集成组在基准档日收益上的 PSR / DSR(N_eff) / DSR(N_raw) / 偏度 / Pearson 峰度
    （:func:`src.indep_ai.dsr._evaluate`，与 DSR 历史体检同一算式），取中位集成组对 ``DSR_PASS`` 判定，另报过线的集成组数。``scan`` 与 ``pool``
    是 :func:`src.indep_ai.dsr.scan_dev_runs` / ``trial_pool_summary` 的产物（快照先认定 21 折开发窗）。"""
    by_run = {run["run_id"]: run for run in scan["included"]}
    missing = [run_id for run_id in run_ids.values() if run_id not in by_run]
    if missing:
        raise FileNotFoundError(f"DSR 试验池里没有登记的运行：{missing}")
    out: dict[str, dict[str, Any]] = {}
    for code, run_id in run_ids.items():
        run = by_run[run_id]
        groups = {unit: dsr._evaluate(run["series"][unit], pool) for unit in run["units"]}
        passed = [unit for unit in run["units"] if groups[unit]["passed"]]
        middle = groups[run["median_unit"]]
        out[code] = {
            "run_id": run_id, "unit": run["median_unit"], "n_obs": middle["n_obs"], "sr_annual": middle["sr_annual"],
            "skew": middle["skew"], "kurt": middle["kurt"], "psr": middle["psr"], "dsr_neff": middle["dsr_neff"], "dsr_nraw": middle["dsr_nraw"],
            "passed": middle["dsr_neff"] >= DSR_PASS, "passed_nraw": middle["dsr_nraw"] >= DSR_PASS,
            "n_units": len(groups), "n_passed": len(passed), "units_passed": passed, "all_groups_passed": len(passed) == len(groups),
            "dsr_neff_min": min(group["dsr_neff"] for group in groups.values()), "dsr_neff_max": max(group["dsr_neff"] for group in groups.values()),
            "groups": groups,
        }
    return out


def phase_floor(view: Mapping[str, Any]) -> float | None:
    """6 相位下限：6 个相位各自跨组中位净夏普的最小值（登记第 6.5 节；缺相位记 None）。"""
    values = [value for value in view["phases"].values() if ec._blank(value) is False]
    return float(min(values)) if len(values) == len(view["phases"]) and values else None


def gradient_rows(views: Mapping[str, Mapping[str, Any]], training: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """梯度诊断对比表（登记第 6.5 节）：每行一场训练——λ、三项梯度与余弦、裁剪率、空头成交占比，并列该场在各自执行档上的种子组极差与净夏普。"""
    rows: list[dict[str, Any]] = []
    for code in GRADIENT_CODES:
        facts, view = training[code], views[code]
        grad, med = facts.get("grad") or {}, (facts.get("grad") or {}).get("median") or {}
        locked, gross_over = facts.get("cost_aware_locked") or {}, (facts.get("grad") or {}).get("gross_over_pred")
        rows.append({
            "code": code, "run_id": TRAINING_RUNS.get(code) or RUNS[code], "lambda_gross": locked.get("lambda_gross"), "lambda_fee": locked.get("lambda_fee"),
            "norm_pred": med.get("norm_pred"), "norm_fee": med.get("norm_fee"), "norm_gross": med.get("norm_gross"),
            "gross_over_pred": gross_over, "fee_over_pred": grad.get("fee_over_pred"),
            "in_band": None if gross_over is None else bool(GRAD_BAND[0] <= gross_over <= GRAD_BAND[1]),
            "cos_pred_gross": med.get("cos_pred_gross"), "cos_pred_fee": med.get("cos_pred_fee"), "clip_rate": med.get("clip_rate"),
            "fill_short_share": grad.get("fill_short_share"), "execution": facts.get("execution"),
            "sharpe": view["sharpe"], "recent_sharpe": view["recent_sharpe"], "spread": view["spread"], "turnover": view["turnover"],
            "val_loss": facts["val_loss"],
        })
    return rows

# --------------------------------------------------------------------------------------
# 报告装配
# --------------------------------------------------------------------------------------
TABLE_CODES: tuple[str, ...] = (*CANDIDATES, *ANCHORS, "G2-0-new", REGISTERED)
POOL_KEYS: tuple[str, ...] = ("n_runs", "n_raw", "n_eff", "sr_var_daily", "expected_max_sr")
POOL_UNTIL = "阶段二十一"  # 第七项的试验池只计本阶段及更早入库的运行：之后入库的运行不改变已入库报告的逐字节复现


def build_p21_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    replay: dict[str, Any] | None = None, boot: dict[str, Any] | None = None, t3: dict[str, Any] | None = None,
    scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十一横向对比报告（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。

    数据来源：8 场入库汇总与配置快照、Phase 20 三个锚点与 ``T1`` / ``C2-fix`` 的入库汇总（或 P0 重放）、Phase 19 的 ``p0_replay.json``、
    ``p13a_base`` 的入库汇总、各场基准档的本地账本 / 成交明细（防空仓清单）、``T3_ASVOL`` 本地逐日净值（相关性）与 21 折开发池的入库汇总
    （DSR 试验池）。不重跑训练、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    replay_data = c20.load_p0_replay(root) if replay is None else replay
    settings = {key: int(value) if key != "confidence" else float(value) for key, value in (BOOT if boot is None else boot).items()}
    summaries = load_summaries(root)
    checked = check_runs(root, summaries)
    views: dict[str, dict[str, Any]] = {code: c20.summary_view(summary) for code, summary in summaries.items()}
    views.update({code: c20.summary_view(_summary(root, run_id)) for code, run_id in (*ANCHORS.items(), ("T1", TRAINING_RUNS["T1"]))})
    views["C2-fix"] = c20.replay_view(replay_data["runs"][TRAINING_RUNS["C2-fix"]])
    views["G2-0-new"] = c20.replay_view(replay_data["runs"][REF_RUNS["G2-0-new"]])
    registered = c20.summary_view(_summary(root, REGISTERED_RUN))
    views[REGISTERED] = registered
    t3_data, t3_evidence = c19.rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    correlation = c20.correlation_facts(views, t3_data, CANDIDATES, evidence=t3_evidence)
    promotion = p21_promotion(views, registered, correlation, gate_1=gate_1, sealed=checked["sealed"])

    engines: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] = {}
    contrasts: dict[str, Any] = {}
    for name, weights in CONTRASTS.items():
        def block(metric: str, start: str | None, _weights: Mapping[str, float] = weights) -> dict[str, Any]:
            return c20.paired_contrast(views, _weights, metric=metric, start=start, boot=settings, cache=engines)

        entry: dict[str, Any] = {
            "weights": dict(weights),
            "full": {metric: block(metric, None) for metric in ("sharpe", "total_return")},
            "recent": {metric: block(metric, RECENT_START) for metric in ("sharpe", "total_return")},
        }
        entry["stable"] = c19.stable_gain(entry["full"], entry["recent"])
        contrasts[name] = entry

    training = {code: c20.training_facts(summaries[code], RUNS[code]) for code in STAGE1}
    training.update({code: c20.training_facts(_summary(root, run_id), run_id) for code, run_id in TRAINING_RUNS.items()})
    local: dict[str, Any] = {code: c20.local_facts(root, run_id, summaries[code]) for code, run_id in RUNS.items()}
    local.update({code: c20.local_facts(root, run_id, _summary(root, run_id)) for code, run_id in (*ANCHORS.items(), (REGISTERED, REGISTERED_RUN))})
    local.update({code: c20._replay_local(replay_data["runs"][run_id]) for code, run_id in (("C2-fix", TRAINING_RUNS["C2-fix"]), *REF_RUNS.items())})
    flat = {code: c20.anti_flat(views[code], local[code]) for code in (*TABLE_CODES, "C2-fix")}
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    gate7 = gate7_facts(scan_data, pool, {**RUNS, **ANCHORS})
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": checked["sealed"],
        "window": checked["window"], "recent": RECENT, "boot": settings, "turnover_cap": TURNOVER_CAP,
        "runs": dict(RUNS), "anchors": dict(ANCHORS), "ref_runs": dict(REF_RUNS), "registered_run": {"code": REGISTERED, "run_id": REGISTERED_RUN},
        "candidates": list(CANDIDATES), "stage1_candidates": list(STAGE1), "stage2_candidates": list(STAGE2),
        "matrix": {code: dict(zip(MATRIX_KEYS, MATRIX[code], strict=True)) for code in RUNS}, "config_diffs": checked["diffs"],
        "execution_tiers": {"db03": MATRIX[STAGE1[0]][2:5], "db06": MATRIX[STAGE2[0]][2:5]}, "anchor_tiers": {code: list(tier_) for code, tier_ in checked["anchor_tiers"].items()},
        "training_rows": checked["n_training_rows"],
        "workers": checked["workers"], "grad_band": list(GRAD_BAND), "seed_range_ideal": SEED_RANGE_IDEAL, "phase_floor_target": PHASE_FLOOR_TARGET,
        "contrasts": {name: dict(weights) for name, weights in CONTRASTS.items()}, "contrast_groups": {name: list(group) for name, group in CONTRAST_GROUPS.items()},
        "bootstrap": contrasts,
        "kpi": {code: c20._kpi(views[code]) for code in (*TABLE_CODES, "C2-fix")}, "registered_kpi": c20._kpi(registered), "table_codes": list(TABLE_CODES),
        "phase_floor": {code: phase_floor(views[code]) for code in TABLE_CODES},
        "training": training, "gradient_table": gradient_rows(views, training),
        "counts": {code: c20.count_facts(summaries[code]) for code in RUNS},
        "anti_flat": flat, "local_facts_complete": {code: local[code] is not None for code in flat},
        "promotion": promotion,
        "correlation": {
            "complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"],
            "rule": {k: v for k, v in (t3_data or {}).items() if k != "returns"},
        },
        "gate7": {
            "threshold": DSR_PASS, "pool": {key: pool[key] for key in POOL_KEYS} | {"n_days": pool["window"]["n_days"]},
            "n_passed": sum(gate7[code]["passed"] for code in CANDIDATES),
            "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in CANDIDATES),
            "n_passed_nraw": sum(gate7[code]["passed_nraw"] for code in CANDIDATES), "by_code": gate7,
        },
        "robustness": {code: c20.robustness_facts(views[code]) for code in TABLE_CODES},
        "caveats": list(P21_CAVEATS),
    }
    data["answers"] = p21_answers(data)
    return {"markdown": render_p21_markdown(data), "data": data}


# --------------------------------------------------------------------------------------
# 首页四问（全部由 data 插值；不手打数字、不加粗）
# --------------------------------------------------------------------------------------
FAILED_LABELS, _pct, _failed, _gap, _have = c20.FAILED_LABELS, c20._pct, c20._failed, c20._gap, c20._have


def _gap_text(key: str, check: Mapping[str, Any]) -> str:
    """一项未过门槛还差多少：换手是倍数（1 位小数带 ×），其余沿用阶段二十的 3 位小数；非数值项记 -。"""
    text = _gap(key, check)
    return f"{float(text):.1f}×" if key == "turnover" and text != "-" else text


def p21_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问（纯函数；数字全部来自 ``data``）。"""
    boot, kpi, promo, table, gate7 = data["bootstrap"], data["kpi"], data["promotion"], data["gradient_table"], data["gate7"]
    training = data["training"]
    plain, ci = c19._plain, c19._ci
    by_code = {row["code"]: row for row in table}
    cap, reg_spread = float(data["turnover_cap"]), promo["vs_registered"]["spread"]
    band_lo, band_hi = data["grad_band"]
    ideal = float(data["seed_range_ideal"])
    floor_target = float(data["phase_floor_target"])
    db03, db06 = data["execution_tiers"]["db03"], data["execution_tiers"]["db06"]

    def diff(name: str, window: str = "full", metric: str = "sharpe", digits: int = 3) -> str:
        return ci(boot[name][window][metric], digits) if name in boot else "-"

    def kp(code: str, key: str = "sharpe", digits: int = 3) -> str:
        return plain((kpi.get(code) or {}).get(key), digits)

    def verdict(name: str) -> str:
        return (boot.get(name) or {}).get("stable", {}).get("label", "-")

    def brief(code: str) -> str:
        return f"净夏普 {kp(code)}、近 10 折 {kp(code, 'recent_sharpe')}、极差 {kp(code, 'spread')}、年化单边换手 {kp(code, 'turnover', 1)}×"

    def g(code: str, key: str) -> Any:
        return by_code.get(code, {}).get(key)

    def tier(values: Sequence[float]) -> str:
        return f"entry {values[0]:.4f} / exit {values[1]:.4f} / 死区 {values[2]:.2f}"

    def spread_hit(code: str, limit: Any) -> bool:
        return kpi[code]["spread"] is not None and limit is not None and kpi[code]["spread"] < limit

    answers: dict[str, str] = {}
    # ① 降 lambda_gross 有没有把 ‖∇gross‖ / ‖∇pred‖ 压回平衡区，种子组极差各是多少
    stage1_spread = [kp(code, "spread") for code in STAGE1]
    answers["gradient"] = (
        "Stage 1（降 lambda_gross、lambda_fee 按相近比例；训练内回放与评估同一套统一 P0 执行基线）：‖∇gross‖ / ‖∇pred‖（逐折中位数之比）"
        f"在 Phase 20 的 T1 / T2 / T3（λ_g = {g('T2', 'lambda_gross'):g}）是 {plain(g('T1', 'gross_over_pred'))} / {plain(g('T2', 'gross_over_pred'))} / "
        f"{plain(g('T3', 'gross_over_pred'))}，在本阶段四场里是 "
        + " → ".join(f"{code}（λ_g {g(code, 'lambda_gross'):g}、λ_f {g(code, 'lambda_fee'):g}）{plain(g(code, 'gross_over_pred'))}" for code in STAGE1)
        + f"；登记的平衡区 {band_lo:g}× ~ {band_hi:g}× 内的：" + _have([code for code in STAGE1 if g(code, "in_band")])
        + "。‖∇fee‖ / ‖∇pred‖ 依次 " + " / ".join(plain(g(code, "fee_over_pred")) for code in STAGE1)
        + "；cos(pred, gross) 依次 " + " / ".join(plain(g(code, "cos_pred_gross")) for code in STAGE1) + "。"
        + f"各自执行档 db03（{tier(db03)}）上的种子组极差依次 " + " / ".join(stage1_spread)
        + f"（Phase 20 的 T2 {kp('T2', 'spread')}、T3 {kp('T3', 'spread')}；目标 < 正式参照 G2-0 的 {plain(reg_spread)}，理想 < {ideal:g}）："
        + "达到目标的：" + _have([code for code in STAGE1 if spread_hit(code, reg_spread)])
        + "，达到理想的：" + _have([code for code in STAGE1 if spread_hit(code, ideal)]) + "。"
        + "同一执行档上的净夏普 / 近 10 折 / 年化单边换手："
        + "；".join(f"{code} {kp(code)} / {kp(code, 'recent_sharpe')} / {kp(code, 'turnover', 1)}×" for code in STAGE1)
        + f"；Phase 20 的 T2 {kp('T2')} / {kp('T2', 'recent_sharpe')} / {kp('T2', 'turnover', 1)}×、T3 {kp('T3')} / {kp('T3', 'recent_sharpe')} / "
        f"{kp('T3', 'turnover', 1)}×。"
    )
    # ② 四场 db06 交叉重放的结果与 16 组配对增量
    under = [code for code in CANDIDATES if kpi[code]["turnover"] is not None and kpi[code]["turnover"] <= cap]
    excluded = [name for name in CONTRAST_GROUPS["stage2"] if boot[name]["full"]["sharpe"]["excludes_zero"]]
    anchor_db06 = data["anchor_tiers"]["T2-db06"]
    differing = [f"{name} {a:g} 对 {b:g}" for name, a, b in zip(("entry", "exit", "死区"), anchor_db06, db06, strict=True) if a != b]
    tier_note = (
        "" if not differing else f"（锚点 T2-db06 的执行档是 {tier(anchor_db06)}，与本阶段 Stage 2 的 {tier(db06)} 不同——{'、'.join(differing)}，登记第 5 节；"
        "这四组对照同时含执行档的差异）"
    )
    answers["results"] = (
        f"Stage 2（四场训练的冻结预测各换到 db06 执行档（{tier(db06)}），零重训）："
        + "；".join(f"{code} {brief(code)}" for code in STAGE2)
        + f"；Phase 20 锚点 T2 {brief('T2')}；T2-db06 {brief('T2-db06')}；T3 {brief('T3')}。"
        + "16 组登记对照（净夏普差 [90% 区间] / 判定）——Stage 1 对 Phase 20："
        + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in CONTRAST_GROUPS["stage1"])
        + f"；Stage 2 对 T2-db06{tier_note}：" + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in CONTRAST_GROUPS["stage2"])
        + "；db06 交叉重放增量：" + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in CONTRAST_GROUPS["cross"])
        + "；对新基线 G2-0（P0 重放）：" + "；".join(f"{name} {diff(name)}（{verdict(name)}）" for name in CONTRAST_GROUPS["baseline"])
        + f"。8 个候选里换手 ≤ {cap:.0f}× 的：" + _have(under)
        + "；其中种子组极差低于正式参照 G2-0 的：" + _have([code for code in under if spread_hit(code, reg_spread)])
        + "；对 T2-db06 全期净夏普差区间不含 0 的：" + _have(excluded) + "。"
    )
    # ③ G2 六项 + 第七项观察门槛 + 6 相位下限
    review = promo["review_list"]
    nominated = [cand for cand in CANDIDATES if cand in set(review["vs_registered"]) | set(review["vs_new_baseline"])]
    items = [
        f"{cand} 对正式参照 {entry['vs_registered']['n_core_passed']}/6（未过：{_failed(entry['vs_registered'])}）、"
        f"对新基线 {entry['vs_new_baseline']['n_core_passed']}/6（未过：{_failed(entry['vs_new_baseline'])}）"
        for cand, entry in promo["candidates"].items()
    ]
    overall = [cand for cand in CANDIDATES if cand in promo["divergence"]]
    partial = [cand for cand in CANDIDATES if cand in promo.get("item_divergence", {})]
    by_code7, pool = gate7["by_code"], gate7["pool"]
    threshold = float(gate7["threshold"])
    floors = data["phase_floor"]
    floor_hit = [code for code in CANDIDATES if floors[code] is not None and floors[code] >= floor_target]

    def dsr_text(code: str) -> str:
        return f"{plain(by_code7[code]['dsr_neff'], 4)}（{by_code7[code]['n_passed']} / {by_code7[code]['n_units']} 组）"

    answers["gates"] = (
        "G2 六项核心门槛（两套参照并列，未舍入数值）：六项全过、进入复核名单的候选 " + ("、".join(nominated) if nominated else "没有")
        + f"；对正式参照 p13a_base 通过 {len(review['vs_registered'])} 个，对新基线 p18_or_g2_0 通过 {len(review['vs_new_baseline'])} 个。"
        + "逐候选的通过项数与未过项：" + "；".join(items) + "。"
        + ("两套参照下整体判定不同的候选：" + "、".join(overall) + "。" if overall else f"两套参照下 {len(CANDIDATES)} 个候选的整体判定全部相同。")
        + ("逐项通过项不同的候选：" + "、".join(partial) + "（见第 5 节）。" if partial else "两套参照的逐项判定完全相同。")
        + f"第七项观察门槛 DSR(N_eff) ≥ {threshold:.2f}（只观察、不作一票否决；试验池 {pool['n_runs']} 场、n_raw {pool['n_raw']}、n_eff {pool['n_eff']:.4f}；"
        f"取中位集成组）：8 个候选里通过 {gate7['n_passed']} 个，三个集成组全过的：" + _have([c for c in CANDIDATES if by_code7[c]["all_groups_passed"]])
        + "；逐候选 " + "；".join(f"{code} {dsr_text(code)}" for code in CANDIDATES)
        + "；Phase 20 锚点 " + "；".join(f"{code} {dsr_text(code)}" for code in ANCHORS)
        + f"；DSR(N_raw) ≥ {threshold:.2f} 的候选 {gate7['n_passed_nraw']} / {len(CANDIDATES)}。"
        + f"6 相位下限 ≥ {floor_target:.2f} 的候选：" + _have(floor_hit) + "；逐候选 " + "；".join(f"{code} {plain(floors[code])}" for code in CANDIDATES)
        + "；锚点 " + "；".join(f"{code} {plain(floors[code])}" for code in ANCHORS) + "。"
    )
    # ④ 工程复核与下一轮建议
    identity = max((value for value in (entry.get("identity_max") for entry in data["kpi"].values()) if value is not None), default=0.0)
    trained = [training[code] for code in STAGE1]
    failures = {
        name: {key: sum(1 for entry in promo["candidates"].values() if key in entry[name]["failed"]) for key in FAILED_LABELS}
        for name in ("vs_registered", "vs_new_baseline")
    }

    def near(base: str) -> list[str]:  # 对一套参照只差一项的候选（Gate 1 这类非数值项不算）及其差距
        out = []
        for cand, entry in promo["candidates"].items():
            failed = entry[base]["failed"]
            if len(failed) == 1 and failed[0] != "gate_1":
                out.append(f"{cand}（差{FAILED_LABELS[failed[0]]} {_gap_text(failed[0], entry[base]['checks'][failed[0]])}）")
        return out

    near_registered, near_new = near("vs_registered"), near("vs_new_baseline")
    fits = [int(training[code]["n_fits"]) for code in STAGE1]  # 逐场读各自的拟合次数，不拿第一场代表其余三场
    fits_text = f"四场训练各 {fits[0]} 次拟合" if len(set(fits)) == 1 else "四场训练（拟合次数 " + "、".join(f"{code} {n}" for code, n in zip(STAGE1, fits, strict=True)) + "）"
    spread_registered = [code for code in CANDIDATES if spread_hit(code, reg_spread)]
    spread_ideal = [code for code in CANDIDATES if spread_hit(code, ideal)]
    workers = sorted(set(int(value) for value in data["workers"].values()))
    tips = [
        (f"进入复核名单的候选（{'、'.join(nominated)}）只进入复核：须研发团队书面冻结架构 / 特征 / 超参数 / 交易规则之后才谈解封盲测集（本阶段一个字节都没有读）"
         if nominated else "没有候选通过 G2 六项核心门槛：不解封盲测集，现役路线与现役账户不变"),
        ("梯度平衡假说的两项目标诊断：比值落在平衡区的训练：" + _have([code for code in STAGE1 if g(code, "in_band")])
         + "；8 个候选里种子组极差低于正式参照 G2-0 的：" + _have(spread_registered) + "、低于理想线 " + f"{ideal:g} 的：" + _have(spread_ideal)
         + "；换手 ≤ " + f"{cap:.0f}× 的：" + _have(under)),
        ("对正式参照只差一项的候选：" + "、".join(near_registered) + "；对新基线只差一项的候选：" + ("、".join(near_new) if near_new else "没有")
         + "；这些差距在配对 Bootstrap 的抽样误差之内还是稳定差距，见第 4 节的区间" if near_registered or near_new
         else "对两套参照都没有只差一项的候选"),
        "是否把统一 P0 执行基线（缩放后死区 + 订单复核 + 保守订单复核 + 持空符号修正）设为代码默认、是否把 `--workers` 的多进程并行用于以后的正式训练"
        "（默认仍是 1；逐位一致由登记第 4 节核对），留研发团队裁定",
    ]
    answers["review"] = (
        f"工程复核：8 场各只运行一次并入库（Stage 1 四场训练用 {' / '.join(f'--workers {n}' for n in workers)}，Stage 2 四场零训练）；登记核对全部通过"
        "（配置相对骨架 p20_t2_c2_f06 的差异键与登记第 5 节逐项相符，Stage 2 的复用来源是登记的 Stage 1 目录）；"
        f"全部场次账务恒等式最大误差 {identity:.1e}（门槛 1e-9）；{fits_text}的登记块都带 cost_aware.execution（P0 三个执行开关全开）"
        f"与 grad_terms，训练内回放恒等式最大误差 {max(entry['identity_max'] for entry in trained):.1e}。"
        + "8 个候选的未过项分布——对正式参照：" + "、".join(f"{FAILED_LABELS[key]} {count} 个" for key, count in failures["vs_registered"].items() if count)
        + "；对新基线：" + "、".join(f"{FAILED_LABELS[key]} {count} 个" for key, count in failures["vs_new_baseline"].items() if count) + "。"
        + "下一轮建议（都留研发团队裁定）：" + "；".join(tips) + "。"
    )
    return answers

# --------------------------------------------------------------------------------------
# Markdown 渲染（全部数字来自 data；渲染后自检表格列数）
# --------------------------------------------------------------------------------------
PLAIN, CI, SPAN = c19._plain, c19._ci, c19._span
COUNT_KEYS, COUNT_LABELS = c20.COUNT_KEYS, c20.COUNT_LABELS


def _tier(values: Sequence[float]) -> str:
    return f"entry {values[0]:.4f} / exit {values[1]:.4f} / 死区 {values[2]:.2f}"


def _groups(code: str, kpi: Mapping[str, Mapping[str, Any]]) -> str:
    return " / ".join(PLAIN(value) for value in kpi[code]["group_sharpes"].values())


def _yes(value: Any) -> str:
    return "是" if value else "否"


def render_p21_markdown(data: Mapping[str, Any]) -> str:
    """横向对比报告（Markdown）。全部数字来自 ``data``；渲染后自检表格列数。"""
    answers, boot, promo, kpi, gate7 = data["answers"], data["bootstrap"], data["promotion"], data["kpi"], data["gate7"]
    training, flat, table = data["training"], data["anti_flat"], data["gradient_table"]
    floors, by_code7, pool = data["phase_floor"], gate7["by_code"], gate7["pool"]
    band_lo, band_hi, threshold = data["grad_band"][0], data["grad_band"][1], float(gate7["threshold"])
    db03, db06 = data["execution_tiers"]["db03"], data["execution_tiers"]["db06"]
    rows = [int(data["training_rows"][code]) for code in data["stage1_candidates"]]  # 逐场读各自的登记条数，不拿第一场代表其余三场
    rows_text = f"四场训练各 {rows[0]} 条" if len(set(rows)) == 1 else "四场训练（" + "、".join(f"{code} {n} 条" for code, n in zip(data["stage1_candidates"], rows, strict=True)) + "）的"
    anchor_db06 = data["anchor_tiers"]["T2-db06"]
    anchor_diff_text = "、".join(f"{name} {a:g} 对 {b:g}" for name, a, b in zip(("entry", "exit", "死区"), anchor_db06, db06, strict=True) if a != b)
    lines: list[str] = [
        f"# {data['stage']}", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 窗口：{data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}"
        f"（{data['window']['n_folds']} 折，开发验证窗）；基准档 0.08%、每日 UTC 00 主决策；集成组 g1、g2、g3",
        f"- Gate 1（pytest 全绿 + Ruff 零新增告警）：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}",
        "- 数据来源：8 场入库汇总与配置快照（`reports/indep_ai/p21_*/`）、Phase 20 三个锚点与 `T1` / `C2-fix` 的入库汇总、Phase 19 的 P0 重放汇总"
        "（`reports/indep_ai/phase19_reward/p0_replay.json`：新基线 G2-0）、`p13a_base` 的入库汇总、各场基准档的本地账本 / 成交明细（防空仓清单，"
        "读前与入库汇总交叉核对）、`T3_ASVOL` 本地逐日净值（相关性，读前交叉核对）与 21 折开发池的入库汇总（DSR 试验池，先读配置快照认定窗口）。"
        "不重跑训练、不调参、不改任何阈值；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。", "",
        "## 0. 首页直答（四问）", "",
        f"① 降 lambda_gross 有没有把 ‖∇gross‖ / ‖∇pred‖ 压回登记的平衡区、种子组极差各是多少：{answers['gradient']}", "",
        f"② 四场训练与四场 db06 交叉重放对 Phase 20 锚点与新基线的 16 组配对增量：{answers['results']}", "",
        f"③ 有没有候选通过 G2 六项核心门槛（两套参照），第七项观察门槛与 6 相位下限的通过情况：{answers['gates']}", "",
        f"④ 工程复核与下一轮建议：{answers['review']}", "",
        "配对统计：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（共享区块、先各组重算指标再取跨组中位数之差）。"
        "「稳定改善」= 全期净夏普差与累计净收益差区间下界都 > 0 且近 10 折两项点估计都不退步；区间跨 0 为「证据不足」；两项全期区间上界都 < 0 为「稳定退步」。", "",
        "## 1. 登记核对", "",
        f"- 8 场齐全（Stage 1 训练 4 + Stage 2 零训练交叉重放 4），窗口都是 {data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]} 的 21 折开发验证窗，"
        f"配置的数据右端都封在 {data['window']['oos_end'][:10]}（`sealed_from = {DEV_SEALED_FROM.date().isoformat()}`），阶段标注都是阶段二十一。",
        f"- 各份配置相对骨架 `{TEMPLATE}` 的差异键与登记第 5 节逐项相符；统一 P0 执行基线四开关全开、弱信号滤网关闭（分位显式写 0.0）、`run.fold_cache` 打开；"
        f"Stage 2 四场的复用来源是登记的 Stage 1 目录；{rows_text}逐折登记都带 `cost_aware.execution`"
        "（P0 三个执行开关全开）与 `grad_terms`。",
        f"- Phase 20 三个锚点的执行档取入库快照：{'；'.join(f'{code} {_tier(tier_)}' for code, tier_ in data['anchor_tiers'].items())}；"
        + (f"本阶段 Stage 2 的执行档是 {_tier(db06)}，与 `T2-db06` 不是同一档（{anchor_diff_text}），「Stage 2 对 T2-db06」的四组对照同时含执行档的差异。"
           if anchor_diff_text else "与本阶段 Stage 2 的执行档相同。"),
        f"- 全部场次账务恒等式最大误差 {max((entry['identity_max'] or 0.0) for entry in kpi.values()):.1e}（门槛 1e-9）；训练内回放恒等式最大误差 "
        f"{max(training[code]['identity_max'] for code in data['stage1_candidates']):.1e}。", "",
        "| 代码 | run_id | λ_gross | λ_fee | 执行档 | 预测来源 | 相对骨架的差异键 | 训练进程数 |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: |",
    ]
    for code, run_id in data["runs"].items():
        row = data["matrix"][code]
        reuse = "本场训练" if row["reuse"] is None else f"`{row['reuse']}`"
        workers = data["workers"].get(code)
        lines.append(
            f"| {code} | `{run_id}` | {row['lambda_gross']:g} | {row['lambda_fee']:.2f} | {_tier((row['entry_thresh'], row['exit_thresh'], row['rebalance_deadband']))} | "
            f"{reuse} | {len(data['config_diffs'][code])} 个 | {'-' if workers is None else workers} |"
        )
    lines += ["", "## 2. 对照总览（基准档 0.08%；跨组中位）", "",
              "| 代码 | 净夏普 | 近 10 折 | 种子组极差 | g1 / g2 / g3 | 年化单边换手 | 6 相位下限 | 累计净收益 | 手续费 | 日线最大回撤 | 最差月 |",
              "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for code in data["table_codes"]:
        row = kpi[code]
        lines.append(
            f"| {code} | {PLAIN(row['sharpe'])} | {PLAIN(row['recent_sharpe'])} | {PLAIN(row['spread'])} | {_groups(code, kpi)} | {PLAIN(row['turnover'], 1)}× | "
            f"{PLAIN(floors[code])} | {PLAIN(row['net'], 4)} | {PLAIN(row['fees'], 4)} | {PLAIN(row['max_drawdown'], 4)} | {PLAIN(row['worst_month'], 4)} |"
        )
    lines += ["", f"参照：正式参照 G2-0（`{REGISTERED_RUN}` 入库汇总，旧死区旧规则）净夏普 {PLAIN(promo['vs_registered']['sharpe'])}、近 10 折 "
              f"{PLAIN(promo['vs_registered']['recent_sharpe'])}、极差 {PLAIN(promo['vs_registered']['spread'])}；新基线 G2-0（`{REF_RUNS['G2-0-new']}` 的 P0 重放）"
              f"净夏普 {PLAIN(promo['vs_new_baseline']['sharpe'])}、近 10 折 {PLAIN(promo['vs_new_baseline']['recent_sharpe'])}、极差 "
              f"{PLAIN(promo['vs_new_baseline']['spread'])}。种子组极差 = 三个集成组基准档净夏普的最大值 − 最小值；6 相位下限 = 6 个相位各自跨组中位净夏普的最小值。", "",
              "## 3. 训练侧梯度平衡（Stage 1）与 db06 交叉重放（Stage 2）", "",
              "### 3.1 梯度诊断对比表（189 次拟合的逐折中位数再取中位；比值是两个中位数之比）", "",
              "`grad_terms` 的三项都是对共享主干最后一层参数的梯度范数；裁剪率是触发全局范数裁剪的更新步占比；空头成交占比是训练内回放里持空分支的成交占比。"
              f"平衡区 {band_lo:g}× ~ {band_hi:g}× 只是登记的目标诊断。`C2-fix` 是 Phase 19 在阶段十六旧执行规则下训练的起点，`T1` ~ `T3` 是 Phase 20 的三场训练。",
              "",
              "| 代码 | λ_g | λ_f | 训练内回放的执行规则 | ‖∇pred‖ | ‖∇fee‖ | ‖∇gross‖ | ‖∇gross‖ / ‖∇pred‖ | 平衡区内 | ‖∇fee‖ / ‖∇pred‖ | cos(pred, gross) | cos(pred, fee) | 裁剪率 | 空头成交占比 | 验证主任务损失 | 净夏普 | 种子组极差 | 年化单边换手 |",
              "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in table:
        lines.append(
            f"| {row['code']} | {row['lambda_gross']:g} | {row['lambda_fee']:g} | {'统一 P0 执行基线' if row['execution'] == EXECUTION else '阶段十六旧执行规则'} | "
            f"{PLAIN(row['norm_pred'], 4)} | {PLAIN(row['norm_fee'], 4)} | {PLAIN(row['norm_gross'], 4)} | {PLAIN(row['gross_over_pred'], 3)} | "
            f"{'-' if row['in_band'] is None else _yes(row['in_band'])} | {PLAIN(row['fee_over_pred'], 3)} | {PLAIN(row['cos_pred_gross'], 3)} | "
            f"{PLAIN(row['cos_pred_fee'], 3)} | {_pct(row['clip_rate'], 1)} | {PLAIN(row['fill_short_share'], 3)} | {SPAN(row['val_loss'], lambda v: f'{v:.4f}')} | "
            f"{PLAIN(row['sharpe'])} | {PLAIN(row['spread'])} | {PLAIN(row['turnover'], 1)}× |"
        )
    lines += ["", "### 3.2 λ 组合 × 执行档（4 × 2；每格：净夏普（近 10 折；种子组极差；年化单边换手））", "",
              f"| λ_g / λ_f（训练场次） | 执行档 db03：{_tier(db03)} | 执行档 db06：{_tier(db06)} |",
              "| :--- | :--- | :--- |"]

    def cell(code: str) -> str:
        return f"{code}：{PLAIN(kpi[code]['sharpe'])}（{PLAIN(kpi[code]['recent_sharpe'])}；{PLAIN(kpi[code]['spread'])}；{PLAIN(kpi[code]['turnover'], 1)}×）"

    locked = {code: training[code]["cost_aware_locked"] or {} for code in data["stage1_candidates"]}
    for cross, own in CROSS.items():
        lines.append(f"| {locked[own]['lambda_gross']:g} / {locked[own]['lambda_fee']:g}（`{data['runs'][own]}`） | {cell(own)} | {cell(cross)} |")
    anchor_locked = {code: training[code]["cost_aware_locked"] or {} for code in ("T2", "T3")}
    anchor_note = "".join(f"〔Phase 20：{name} {a:g}〕" for name, a, b in zip(("entry", "exit", "死区"), anchor_db06, db06, strict=True) if a != b)
    lines.append(
        f"| {anchor_locked['T2']['lambda_gross']:g} / {anchor_locked['T2']['lambda_fee']:g}（Phase 20 `T2`，锚点） | {cell('T2')} | {cell('T2-db06')}{anchor_note} |"
    )
    lines.append(f"| {anchor_locked['T3']['lambda_gross']:g} / {anchor_locked['T3']['lambda_fee']:g}（Phase 20 `T3`，锚点） | {cell('T3')} | —（未登记） |")
    lines += ["", "## 4. 登记对照的配对 Bootstrap（16 组；全期与近 10 折分列）", "",
              "| 组 | 对照 | 全期净夏普差 [90% 区间] | 近 10 折净夏普差 [90% 区间] | 累计净收益差 全期 | 累计净收益差 近 10 折 | 判定 |",
              "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |"]
    labels = {"stage1": "Stage 1 对 Phase 20", "stage2": "Stage 2 对 T2-db06", "cross": "db06 交叉重放增量", "baseline": "对新基线 G2-0"}
    for group, names in data["contrast_groups"].items():
        for name in names:
            entry = boot[name]
            lines.append(
                f"| {labels[group]} | {name} | {CI(entry['full']['sharpe'])} | {CI(entry['recent']['sharpe'])} | {CI(entry['full']['total_return'], 4)} | "
                f"{CI(entry['recent']['total_return'], 4)} | {entry['stable']['label']} |"
            )
    lines += ["", "## 5. G2 六项核心门槛 + 第七项观察门槛（两套参照并列；未舍入数值）", "",
              "| 候选 | 净夏普 | 近 10 折 | 种子组极差 | 年化单边换手 | 正式参照 | 新基线 | 未过项（正式参照 / 新基线） | DSR(N_eff) | DSR 过线组数 | DSR(N_raw) | 偏度 γ3 | 峰度 γ4 | 6 相位下限 |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cand in data["candidates"]:
        entry, fact = promo["candidates"][cand], by_code7[cand]
        a, b = entry["vs_registered"], entry["vs_new_baseline"]
        lines.append(
            f"| {cand} | {PLAIN(a['sharpe'])} | {PLAIN(a['recent_sharpe'])} | {PLAIN(a['spread'])} | {PLAIN(a['turnover'], 1)}× | {a['n_core_passed']}/6 | "
            f"{b['n_core_passed']}/6 | {_failed(a)} / {_failed(b)} | {PLAIN(fact['dsr_neff'], 4)}{'（过）' if fact['passed'] else '（未过）'} | "
            f"{fact['n_passed']} / {fact['n_units']} | {PLAIN(fact['dsr_nraw'], 4)} | {fact['skew']:+.3f} | {fact['kurt']:.2f} | {PLAIN(floors[cand])} |"
        )
    lines += [
        "", f"G2 六项：全期净夏普 ≥ 参照 + {promo['thresholds']['sharpe_gain']:.2f}；近 10 折 ≥ {promo['thresholds']['recent_sharpe']:.2f}；种子组极差严格小于参照；"
        f"年化单边换手（原初始净值口径）≤ {data['turnover_cap']:.0f}×；与 `T3_ASVOL` 重叠窗（2023-12 ~ 2026-05）日收益 max abs(ρ) ≤ "
        f"{promo['thresholds']['abs_corr']:.2f}；Gate 1 + 封存 + 账务恒等式 100% 通过。第 5 项逐候选："
        + "、".join(f"{cand} {PLAIN(data['correlation']['by_code'][cand]['max_abs'])}" for cand in data["candidates"])
        + f"（相关性完备 = {data['correlation']['complete']}）。",
        "", f"第七项观察门槛（Diagnostic Gate 7，只观察）：试验池 {pool['n_runs']} 场 × 集成组，`n_raw` {pool['n_raw']}、`n_eff` {pool['n_eff']:.4f}、"
        f"`sr_var_daily` {pool['sr_var_daily']:.4e}（{pool['n_days']} 天）；期望最大夏普（年化）按 `n_raw` {pool['expected_max_sr']['n_raw']['annual']:.4f}、"
        f"按 `n_eff` {pool['expected_max_sr']['n_eff']['annual']:.4f}；中位集成组 `DSR(N_eff) ≥ {threshold:.2f}` 的候选 {gate7['n_passed']} / "
        f"{len(data['candidates'])}，三个集成组全过的 {gate7['n_all_groups_passed']} / {len(data['candidates'])}，`DSR(N_raw) ≥ {threshold:.2f}` 的 "
        f"{gate7['n_passed_nraw']} / {len(data['candidates'])}。Phase 20 锚点（中位集成组 DSR(N_eff)，过线组数）："
        + "；".join(f"{code} {PLAIN(by_code7[code]['dsr_neff'], 4)}（{by_code7[code]['n_passed']} / {by_code7[code]['n_units']}）" for code in data["anchors"])
        + "。锚点与参照的 6 相位下限："
        + "；".join(f"{code} {PLAIN(floors[code])}" for code in (*data["anchors"], "G2-0-new", REGISTERED)) + "。",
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
    lines += ["", "执行计数（基准档；跨组中位）：", "",
              "| 代码 | 决策点 | " + " | ".join(COUNT_LABELS) + " |",
              "| :--- | " + " | ".join("---:" for _ in COUNT_KEYS) + " |"]
    for code in data["runs"]:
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
              "| 代码 | " + " | ".join([name.split("（")[0] for name, _, _ in c9.P13_ERAS] + [name for name, _, _ in c9.P13_CRASHES]) + " |",
              "| :--- | " + " | ".join("---:" for _ in names) + " |"]
    for code in TABLE_CODES:
        rob = data["robustness"][code]
        cells = [PLAIN(block["sharpe"]["median"]) for block in rob["eras"].values()] + [PLAIN(block["sharpe"]["median"]) for block in rob["crashes"].values()]
        lines.append(f"| {code} | " + " | ".join(cells) + " |")
    lines += ["", "## 8. 口径说明", "", *(f"- {item}" for item in data["caveats"]), ""]
    return c19._check_tables("\n".join(lines))


__all__ = [
    "ANCHORS", "BASE_TAG", "BOOT", "CANDIDATES", "CONTRASTS", "CONTRAST_GROUPS", "CONTRAST_PAIRS", "CROSS", "DSR_PASS", "DIVERGENCE_SOURCE", "EXECUTION",
    "GRAD_BAND", "GRADIENT_CODES", "LEVEL_TAGS", "MATRIX", "MATRIX_KEYS", "OUT_DIR", "P0_SWITCHES", "P21_CAVEATS", "PHASE_FLOOR_TARGET", "REF_RUNS",
    "REGISTERED", "REGISTERED_RUN", "REPORT", "RECENT", "RECENT_END", "RECENT_START", "RUNS", "SEED_RANGE_IDEAL", "SKELETON", "STAGE", "STAGE1", "STAGE2",
    "TABLE_CODES", "TEMPLATE", "TRAINING_RUNS", "TURNOVER_CAP",
    "build_p21_report", "check_runs", "expected_diff", "gate7_facts", "gradient_rows", "load_summaries", "p21_answers", "p21_promotion", "phase_floor",
    "render_p21_markdown",
]
