"""【独立 AI 线 · 阶段十九】横向对比与实验报告（只读；docs/PHASE19_REGISTER.md 第 3 ~ 6 节）。

只读已落盘的产物：P1-A / P1-B 冻结预测在 P0 验收后同一回测器上的重放汇总（``p0_replay.json``，含五档成本、六相位、
逐集成组基准档日收益与防空仓事实）、十场入库汇总与配置快照（核对登记差异与训练诊断）、P0 的三份记录
（``repro_fixed.json`` / ``review_audit.json`` / ``reward_acceptance.json``）、P2 报告（``p2_reject_model.json``）与
``T3_ASVOL`` 的本地逐日净值（读前交叉核对，经 ``compare_p9.load_rule_run``）。不重跑训练、不调参、不改任何阈值。

首页四问（登记第 6 节）：① 梯度修复改变了多少 ② 截面损失能否改善扣费后表现 ③ 拒单的盈利是否超过错失的机会 ④ 下一轮保留哪条路线。
配对统计沿用登记第 5 节：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（:func:`src.indep_ai.eval_common._paired_boot`
与 :func:`src.indep_ai.compare_p18.contrast_boot`，同一次抽样内交互对照共享区块）。G2 六项核心门槛两套参照并列
（已登记的正式参照 G2-0 = ``p13a_base`` 入库汇总；新执行规则 G2-0 = ``p18_or_g2_0`` 在 P0 回测器上的重放）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import DEV_SEALED_FROM
from . import compare_p9 as c9
from . import eval_common as ec

STAGE = "阶段十九 交易奖励函数与持仓决策（24H 双路径增量价值）· 横向对比"
OUT_DIR = "reports/indep_ai/phase19_reward"
REPORT = "comparison"
P2_DIR = "reports/indep_ai/p19_p2"
P2_REPORT = "p2_reject_model"
BASE_TAG = ec.BASE_TAG
BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}
RECENT = c9.P14_RECENT  # 近期子时代的切分名（与阶段十四 / 十五 / 十六同口径：2023-12 ~ 2026-05）
RECENT_START, RECENT_END = c9.P13_ERAS[2][1], c9.P13_ERAS[2][2]  # 2023-12-01 / 2026-05-31（近 10 折的日期闭区间）
LEVEL_TAGS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
LEVEL_LABELS: dict[str, str] = dict(ec.LEVEL_LABELS)

# 代码 → run_id（P1-A 修正版 / 旧版、纯监督参照 C0-seq、P1-B 三格、新执行规则 G2-0）
RUNS: dict[str, str] = {
    "C1-fix": "p19_a1_c1_fix", "C2g-fix": "p19_a2_c2_gross_fix", "C2-fix": "p19_a3_c2_fix",
    "C1-old": "p16_c1_fee", "C2g-old": "p16_c2_gross", "C2-old": "p16_c2_net",
    "C0-seq": "p16_c0_seq",
    "B1": "p19_b1_vol", "B2": "p19_b2_ic", "B3": "p19_b3_both",
    "G2-0-new": "p18_or_g2_0",
}
REGISTERED = "G2-0-registered"
REGISTERED_RUN = "p13a_base"
P1A_CANDIDATES: tuple[str, ...] = ("C1-fix", "C2g-fix", "C2-fix")
P1B_CANDIDATES: tuple[str, ...] = ("B1", "B2", "B3")
CANDIDATES: tuple[str, ...] = (*P1A_CANDIDATES, *P1B_CANDIDATES)
ALT_RUNS: dict[str, str] = {"B1-alt": "p19_b1_vol", "B2-alt": "p19_b2_ic", "B3-alt": "p19_b3_both"}  # 并行选轮对照（只描述）

# 各配置相对底稿只允许出现的差异键（与 compare_p16 / compare_p18 的 diff 登记同口径）
SOURCE_OF: dict[str, str] = {
    "C1-fix": "C1-old", "C2g-fix": "C2g-old", "C2-fix": "C2-old",
    "B1": "G2-0-base", "B2": "G2-0-base", "B3": "G2-0-base",
}
SOURCE_RUNS: dict[str, str] = {"C1-old": "p16_c1_fee", "C2g-old": "p16_c2_gross", "C2-old": "p16_c2_net", "G2-0-base": "p18_or_c0_seq"}
ALLOWED_DIFF: dict[str, set[str]] = {
    "C1-fix": {"run.name", "model.params.short_slope_fixed"},
    "C2g-fix": {"run.name", "model.params.short_slope_fixed"},
    "C2-fix": {"run.name", "model.params.short_slope_fixed"},
    "B1": {"run.name", "model.params.cs_loss.vol_weight_mode", "model.params.cs_loss.lambda_ic", "trading.order_review_conservative"},
    "B2": {"run.name", "model.params.cs_loss.vol_weight_mode", "model.params.cs_loss.lambda_ic", "trading.order_review_conservative"},
    "B3": {"run.name", "model.params.cs_loss.vol_weight_mode", "model.params.cs_loss.lambda_ic", "trading.order_review_conservative"},
    "C0-seq": {"run.name", "trading.deadband_post_scale", "trading.order_risk_review"},  # p16_c0_seq vs p18_or_c0_seq
}
P1A_DIFF_CHECK = {"C1-fix": "C1-old", "C2g-fix": "C2g-old", "C2-fix": "C2-old"}
P1B_DIFF_CHECK = {"B1": "G2-0-base", "B2": "G2-0-base", "B3": "G2-0-base"}

# 登记对照（名称 → (性质, {代码: 系数})）
CONTRASTS: dict[str, tuple[str, dict[str, float]]] = {
    "C2-fix−C2g-fix": ("主比较（P1-A）", {"C2-fix": 1.0, "C2g-fix": -1.0}),
    "C2-old−C2g-old": ("旧版对照", {"C2-old": 1.0, "C2g-old": -1.0}),
    "C2-fix−C0-seq": ("对照（对纯监督）", {"C2-fix": 1.0, "C0-seq": -1.0}),
    "C1-fix−C0-seq": ("对照（对纯监督）", {"C1-fix": 1.0, "C0-seq": -1.0}),
    "C2g-fix−C0-seq": ("对照（对纯监督）", {"C2g-fix": 1.0, "C0-seq": -1.0}),
    "C2-fix−C2-old": ("修正效果（修正 − 旧版）", {"C2-fix": 1.0, "C2-old": -1.0}),
    "C2g-fix−C2g-old": ("修正效果（修正 − 旧版）", {"C2g-fix": 1.0, "C2g-old": -1.0}),
    "C1-fix−C1-old": ("修正效果（修正 − 旧版）", {"C1-fix": 1.0, "C1-old": -1.0}),
    "B3−B0": ("主比较（P1-B）", {"B3": 1.0, "C0-seq": -1.0}),
    "B1−B0": ("P1-B 单项", {"B1": 1.0, "C0-seq": -1.0}),
    "B2−B0": ("P1-B 单项", {"B2": 1.0, "C0-seq": -1.0}),
    "B3−B1": ("P1-B 对照", {"B3": 1.0, "B1": -1.0}),
    "B3−B2": ("P1-B 对照", {"B3": 1.0, "B2": -1.0}),
    "interaction": ("P1-B 交互 (B3−B2)−(B1−B0)", {"B3": 1.0, "B2": -1.0, "B1": -1.0, "C0-seq": 1.0}),
    "B1-alt−B0": ("并行选轮对照（只描述）", {"B1-alt": 1.0, "C0-seq": -1.0}),
    "B2-alt−B0": ("并行选轮对照（只描述）", {"B2-alt": 1.0, "C0-seq": -1.0}),
    "B3-alt−B0": ("并行选轮对照（只描述）", {"B3-alt": 1.0, "C0-seq": -1.0}),
    "B3-alt−B3": ("并行选轮对照（只描述，alt − 主选轮）", {"B3-alt": 1.0, "B3": -1.0}),
}
MAIN_A, MAIN_B = "C2-fix−C2g-fix", "B3−B0"

P19_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    ("① P0 两个新开关（`model.params.short_slope_fixed`、`trading.order_review_conservative`）与阶段十七 / 十八的两个执行开关"
     "默认都保持关闭；本阶段全部新配置按登记 0.4 的约定显式开启需要的开关。P1-A 三份修正版配置照登记 4.1 逐键复制 `p16_*` 只加"
     " `short_slope_fixed: true`（与 `p16_*` 一样没有订单复核开关，训练用的仍是旧执行规则）；其冻结预测与旧版一起送入 P0 验收后的同一"
     "回测器（`trading.deadband_post_scale` + `trading.order_risk_review` + `trading.order_review_conservative`，D0 规则、五档成本）重放后再比较。"
     "P1-B 三份配置在 `p18_or_c0_seq` 上只加 `model.params.cs_loss` 与 `trading.order_review_conservative: true`，训练与回放同一套 P0 规则。"),
    ("② 重放口径（`scripts/replay_phase19_p0.py` → `p0_replay.json`）：固定预测、不重训，逐集成组做 5 档成本 + 6 相位完整重放；"
     "每场的基准档日收益、损益、换手、防空仓事实与账务恒等式误差全部来自该重放（`p18_or_g2_0` 的重放即「新执行规则 G2-0」）。"
     "`p13a_base` 只从入库汇总读出（旧规则，正式参照）。P1-B 的并行选轮预测（`predictions_alt_<组>.parquet`）以同一回测器重放（`alt_runs`），只描述。"),
    ("③ 配对 Bootstrap：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；各场各集成组对齐同一日历，同一次抽样所有场次与集成组共享日期，"
     "先各组重算指标再取跨组中位数之差（与 `eval_common._paired_boot` 同口径；交互对照用 `compare_p18.contrast_boot` 的共享抽样）。"
     "「稳定改善」= 全期净夏普差与累计净收益差的 90% 区间下界都 > 0 且近 10 折两项点估计都不退步；两项全期区间上界都 < 0 为「稳定退步」；"
     "其余为「证据不足」。点估计 = 两场重放汇总跨组中位数之差（与区间点估计同口径）。"),
    ("④ G2 六项核心门槛（`eval_common.g2_core_checks`，未舍入数值）两套参照并列：`vs_registered` = 已登记的正式参照 G2-0（`p13a_base` 入库汇总，旧死区旧规则），"
     "`vs_new_baseline` = 同回测器上的新基线 G2-0（`p18_or_g2_0` 的 P0 重放）。两套判定有分歧时列出，不选择性切换参照；全部通过只进入复核，继续封存盲测集。"),
    ("⑤ 与 `T3_ASVOL` 的日收益相关性只在重叠窗（2023-12 ~ 2026-05）上计算：读它的本地逐日净值（`compare_p9.load_rule_run`，读前与入库汇总交叉核对）。"
     "开发验证窗按 AGENTS.md 第 6 节属于开发与内部验证池，本报告所有结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）"
     "与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"),
    ("⑥ P1-B 的并行选轮（alt 预测）只凭验证段选轮（验证主头损失 + 0.10 × 验证 IC，与主选轮的验证主头 Huber 并列），每折固定后生成测试成绩，"
     "两种方式不按测试结果拼接；alt 对照只描述，不进 G2 六项核对。"),
    ("⑦ P2 的 24H 双路径奖励 `Y` 是同一账户快照下接受 / 拒绝一笔可选新腿的两条路径权益基点差（第 3 节引擎），逐笔奖励有交互作用，不能相加"
     "充当策略总收益；P2 报告的判定文字与数字照录其入库汇总（`reports/indep_ai/p19_p2/p2_reject_model.json`）。"),
    ("⑧ 稳健性复核（五档成本 + Maker、6 相位、三段时代、三大崩盘切片）只描述，不进任何判定。"),
    ("⑨ P2 的方括号：账户绩效与被拒候选分解项都是跨 3 个集成组的中位数 [min, max]，不是 Bootstrap 区间（配对 Bootstrap 表的方括号才是 90% 区间）；"
     "分解项（真实增量合计、费前损益差 + 资金费差、手续费差）逐组满足「真实增量 = 费前损益差 + 资金费差 − 手续费差」，但各自的中位数不可逐项相加。"),
)


def _flat(document: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _config_flat(root: Path, run_id: str) -> dict[str, Any]:
    path = root / ec.AI_DIR / run_id / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"缺少配置快照：{path}")
    snap = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = snap.get("config", snap)
    return _flat(config)


def _summary(root: Path, run_id: str) -> dict[str, Any]:
    return ec._read_summary(root / ec.AI_DIR / run_id / "summary.json")


def _read_json(path: Path, what: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少{what}：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_p0_records(root: Path) -> dict[str, Any]:
    """阶段十九 P0 的三份入库记录（repro_fixed / review_audit / reward_acceptance）与基线复现记录。"""
    folder = root / OUT_DIR
    repro_fixed = _read_json(folder / "repro_fixed.json", "P0 修正后复现记录")
    review = _read_json(folder / "review_audit.json", "P0 保守订单复核历史审计")
    acceptance = _read_json(folder / "reward_acceptance.json", "第 3 节奖励引擎验收")
    repro_baseline = _read_json(folder / "repro_baseline.json", "P0 基线复现记录")
    if not repro_fixed.get("verdict", {}).get("both_passed"):
        raise ValueError("P0 修正后的两份复现检查未全部通过（repro_fixed.verdict.both_passed 为假），按登记停止后续对比")
    if not review.get("aggregate", {}).get("checks_all_passed"):
        raise ValueError("P0 保守订单复核历史审计的账务恒等式 / 对账没有全部通过")
    hand = acceptance.get("hand_checks", {})
    if not (hand.get("passed") and acceptance.get("real", {}).get("passed")):
        raise ValueError("第 3 节奖励引擎的合成验收例或真实数据只读核对未通过")
    return {"repro_fixed": repro_fixed, "repro_baseline": repro_baseline, "review_audit": review, "reward_acceptance": acceptance}


# --------------------------------------------------------------------------------------
# 读取：P0 重放汇总、训练诊断、T3_ASVOL 相关性
# --------------------------------------------------------------------------------------
def load_p0_replay(root: Path) -> dict[str, Any]:
    """只读 ``p0_replay.json``（P1-A / P1-B 冻结预测在 P0 回测器上的 5 档 + 6 相位重放汇总）。"""
    data = _read_json(root / OUT_DIR / "p0_replay.json", "P0 重放汇总")
    if not data.get("runs"):
        raise ValueError("p0_replay.json 里没有任何场次")
    return data


def check_runs(root: Path, replay: Mapping[str, Any]) -> dict[str, Any]:
    """受控实验自洽核对：场次齐全；窗口 / 折数一致；每份新配置与底稿只差登记的键；开关逐项对得上；恒等式通过。"""
    need = ("C1-fix", "C2g-fix", "C2-fix", "C1-old", "C2g-old", "C2-old", "C0-seq", "B1", "B2", "B3", "G2-0-new")
    missing = [code for code in need if RUNS[code] not in replay["runs"]]
    if missing:
        raise FileNotFoundError(f"p0_replay.json 缺少登记的场次：{missing}")
    window = replay["runs"][RUNS["C0-seq"]]["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"重放窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    rules = replay.get("rules", {})
    if not (rules.get("deadband_post_scale") and rules.get("order_risk_review") and rules.get("order_review_conservative")):
        raise ValueError("P0 重放的规则没有同时打开缩放后死区、订单复核与保守订单复核")
    windows = {json.dumps({k: replay["runs"][RUNS[code]]["window"][k] for k in ("oos_start", "oos_end", "n_folds")}, sort_keys=True) for code in need}
    if len(windows) != 1:
        raise ValueError("各场重放的窗口 / 折数不一致，不能同台对比")
    for code in need:
        run = replay["runs"][RUNS[code]]
        if float(run["max_identity_error"]) > 1e-9:
            raise ValueError(f"{RUNS[code]} 的重放账务恒等式最大误差 {run['max_identity_error']:.3e} 超过 1e-9")
    snapshots = {code: _config_flat(root, RUNS[code]) for code in (*P1A_CANDIDATES, *P1B_CANDIDATES, "C0-seq")}
    base_snap = _config_flat(root, SOURCE_RUNS["G2-0-base"])
    for code, source in {**P1A_DIFF_CHECK, **P1B_DIFF_CHECK}.items():
        right = base_snap if source == "G2-0-base" else _config_flat(root, SOURCE_RUNS[source])
        diff = {key for key in set(snapshots[code]) | set(right) if snapshots[code].get(key) != right.get(key)}
        if diff != ALLOWED_DIFF[code]:
            raise ValueError(f"{code}（{RUNS[code]}）的配置与底稿 {source} 的差异不是登记的 {sorted(ALLOWED_DIFF[code])}：{sorted(diff)}")
    diff_c0 = {key for key in set(snapshots["C0-seq"]) | set(base_snap) if snapshots["C0-seq"].get(key) != base_snap.get(key)}
    if diff_c0 != ALLOWED_DIFF["C0-seq"]:
        raise ValueError(f"C0-seq（p16_c0_seq）与 p18_or_c0_seq 的差异不是登记的 {sorted(ALLOWED_DIFF['C0-seq'])}：{sorted(diff_c0)}")
    for code in P1A_CANDIDATES:
        if snapshots[code].get("model.params.short_slope_fixed") is not True:
            raise ValueError(f"{code} 没有打开 model.params.short_slope_fixed")
        if "trading.order_review_conservative" in snapshots[code]:
            raise ValueError(f"{code} 照登记 4.1 只复制 p16_* 加 short_slope_fixed，不应带 order_review_conservative")
    expected_cs = {
        "B1": ("inv_sigma", 0.0), "B2": ("none", 0.10), "B3": ("inv_sigma", 0.10),
    }
    for code, want in expected_cs.items():
        got = (snapshots[code].get("model.params.cs_loss.vol_weight_mode"), snapshots[code].get("model.params.cs_loss.lambda_ic"))
        if got != want:
            raise ValueError(f"{code} 的 model.params.cs_loss 为 {got}，不是登记的 {want}")
        if snapshots[code].get("trading.order_review_conservative") is not True:
            raise ValueError(f"{code} 没有打开 trading.order_review_conservative")
        if snapshots[code].get("model.params.short_slope_fixed") not in (None, False):
            raise ValueError(f"{code} 不应打开 short_slope_fixed（P1-B 只配纯监督路径）")
    for code in need:
        summary = _summary(root, RUNS[code])
        panel_end = summary["window"].get("panel_end")
        if panel_end is not None and datetime.fromisoformat(str(panel_end)) >= DEV_SEALED_FROM:
            raise ValueError(f"{RUNS[code]} 的窗口右端 {panel_end} 越过了封存起点")
    for code in P1B_CANDIDATES:
        snap = snapshots[code]
        if snap.get("data.sealed_from", "")[:10] != DEV_SEALED_FROM.date().isoformat() or str(snap.get("data.end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{RUNS[code]} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
    return {"window": dict(window), "sealed": True, "snapshots": {code: snapshots[code] for code in P1B_CANDIDATES}}


def _spread(values: Sequence[float]) -> dict[str, float | None]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not nums:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(nums)), "min": float(min(nums)), "max": float(max(nums))}


def training_facts(root: Path, code: str, run_id: str) -> dict[str, Any]:
    """一场运行的训练诊断摘要（只读入库汇总）：逐成员逐折验证损失 / 最佳轮 / 轮数；成本感知训练的最佳轮 g / f 与 grad_terms
    （仅修正版有）；P1-B 的 cs_loss 登记（截面数 / 有效 / 退化 / 加权验证损失 / 验证 IC / 并行选轮最佳轮）。"""
    summary = _summary(root, run_id)
    groups = [str(g) for g in summary["seeds"]]
    rows: list[dict[str, Any]] = []
    for group in groups:
        training = summary["runs"][group]["training"]
        members = training.get("members") or {"": training["folds"]}
        for folds in members.values():
            rows.extend(folds)
    if not rows:
        raise ValueError(f"{run_id} 没有逐折训练登记")
    val_loss = [float(r["val_loss"]) for r in rows if r.get("val_loss") is not None]
    best_epoch = [float(r["best_epoch"]) for r in rows if r.get("best_epoch") is not None]
    n_epochs = [float(r["n_epochs"]) for r in rows if r.get("n_epochs") is not None]
    ca = [r.get("cost_aware") for r in rows if r.get("cost_aware")]
    grad = [r["cost_aware"]["grad_terms"] for r in rows if r.get("cost_aware") and r["cost_aware"].get("grad_terms")]
    cs_pairs = [(r.get("best_epoch"), r["cs_loss"]) for r in rows if r.get("cs_loss")]
    cs = [block for _, block in cs_pairs]
    ca_block = summary["model"].get("cost_aware") or {}
    out: dict[str, Any] = {
        "run_id": run_id, "code": code, "n_fits": len(rows), "groups": len(groups), "n_params": summary["model"].get("n_params"),
        "n_features": summary["model"].get("n_features"), "val_loss": _spread(val_loss), "best_epoch": _spread(best_epoch),
        "n_epochs": _spread(n_epochs), "n_first_epoch_best": int(sum(1 for v in best_epoch if v == 1.0)),
        "cost_aware_locked": ca_block or None,
        "best_g": _spread([float(c["best"]["g"]) for c in ca if c.get("best")]) if ca and ca[0].get("best") is not None else None,
        "best_f": _spread([float(c["best"]["f"]) for c in ca if c.get("best")]) if ca and ca[0].get("best") is not None else None,
        "identity_max": max((float(c.get("identity_max") or 0.0) for c in ca), default=0.0),
        "grad": None, "cs_loss": None,
    }
    if grad:
        def med(key: str) -> float | None:
            vals = [float(g["median"][key]) for g in grad if g.get("median", {}).get(key) is not None]
            return float(np.median(vals)) if vals else None

        dirs = {side: {"long": 0, "short": 0, "flat": 0} for side in ("fills", "decisions")}
        for g in grad:
            for side in dirs:
                for k in dirs[side]:
                    dirs[side][k] += int(g["directions"][side][k])
        total = sum(dirs["fills"].values()) or 1
        out["grad"] = {
            "n_folds": len(grad), "median": {key: med(key) for key in ("norm_pred", "norm_fee", "norm_gross", "clip_rate", "cos_pred_fee", "cos_pred_gross", "cos_fee_gross")},
            "n_steps": int(sum(int(g["n_steps"]) for g in grad)), "n_clipped": int(sum(int(g["n_clipped"]) for g in grad)),
            "directions": dirs, "fill_long_share": dirs["fills"]["long"] / total, "fill_short_share": dirs["fills"]["short"] / total,
        }
    if cs:
        def cs_med(key: str) -> float | None:
            vals = [float(c[key]) for c in cs if c.get(key) is not None]
            return float(np.median(vals)) if vals else None

        out["cs_loss"] = {
            "n_folds": len(cs), "n_fit_sections": int(sum(int(c["n_fit_sections"]) for c in cs)),
            "n_fit_valid_sections": int(sum(int(c["n_fit_valid_sections"]) for c in cs)),
            "n_fit_degenerate_sections": int(sum(int(c["n_fit_degenerate_sections"]) for c in cs)),
            "n_val_sections": int(sum(int(c["n_val_sections"]) for c in cs)),
            "n_val_valid_sections": int(sum(int(c["n_val_valid_sections"]) for c in cs)),
            "n_val_degenerate_sections": int(sum(int(c["n_val_degenerate_sections"]) for c in cs)),
            "val_loss_weighted": cs_med("val_loss_weighted"), "val_ic_loss": cs_med("val_ic_loss"),
            "alt_best_epoch": cs_med("alt_best_epoch"),
            "alt_epoch_differs": int(sum(1 for main_epoch, c in cs_pairs if c.get("alt_best_epoch") is not None and main_epoch is not None
                                            and float(c["alt_best_epoch"]) != float(main_epoch))),
        }
    return out


# --------------------------------------------------------------------------------------
# 统计：跨组中位数、配对区间、稳定改善
# --------------------------------------------------------------------------------------
def _median_stats(values: Sequence[Any]) -> dict[str, Any]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not nums:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(nums)), "min": min(nums), "max": max(nums), "n": len(nums)}


def sharpe_median(run: Mapping[str, Any], tag: str = BASE_TAG) -> float | None:
    stats = run["aggregate"]["levels"][tag]["metrics"].get("sharpe")
    return None if stats is None else stats.get("median")


def sharpe_spread(run: Mapping[str, Any], tag: str = BASE_TAG) -> float | None:
    stats = run["aggregate"]["levels"][tag]["metrics"].get("sharpe") or {}
    if stats.get("min") is None or stats.get("max") is None:
        return None
    return float(stats["max"]) - float(stats["min"])


def turnover_annual(run: Mapping[str, Any], tag: str = BASE_TAG) -> float | None:
    stats = run["aggregate"]["levels"][tag].get("turnover", {}).get("monthly_one_way_turnover")
    if not stats or stats.get("median") is None:
        return None
    return 12.0 * float(stats["median"])


def recent_sharpe(run: Mapping[str, Any], start: str = RECENT_START, end: str = RECENT_END) -> float | None:
    """近 10 折（2023-12 ~ 2026-05）的跨组中位净夏普（基准档日收益切片）。"""
    per_group = run["aggregate"]["per_group"]
    values = []
    for group in run["aggregate"]["groups"]:
        stats = ec._slice_stats([str(d) for d in per_group[group]["daily_dates"]], per_group[group]["daily_returns"], start, end)
        values.append(stats["sharpe"])
    if any(v is None for v in values) or not values:
        return None
    return float(np.median(values))


def paired_contrast(
    replay: Mapping[str, Any], weights: Mapping[str, float], *, metric: str, start: str | None = None, boot: Mapping[str, Any] = BOOT,
    alt: bool = False, cache: dict[tuple[tuple[str, ...], str | None, bool], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """一个登记对照的配对 Bootstrap：各场各组基准档日收益对齐共同日期、共享同一组循环区块重采样（统计量 = Σ 系数 × 该场跨组中位数；
    ``sharpe`` 逐样本重算净夏普、``total_return`` 取重采样路径复利净收益；与 :func:`src.indep_ai.eval_common._paired_boot` 同口径）。
    ``alt=True`` 时从 ``alt_runs`` 读并行选轮对照的序列。"""
    if metric not in ("sharpe", "total_return"):
        raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    key = (tuple(sorted(weights)), start, alt)
    engine = None if cache is None else cache.get(key)
    if engine is None:
        from . import backtester as bt

        source: dict[str, tuple[list[str], list[float]]] = {}
        spans: dict[str, list[int]] = {}
        for code in sorted(weights):
            if alt and code in ALT_RUNS:  # alt 对照只看 ALT_RUNS 里的三格；同对照里的参照（C0-seq）仍取主选轮重放
                alt_runs = replay.get("alt_runs", {})
                run = alt_runs.get(ALT_RUNS[code]) or alt_runs.get(f"{ALT_RUNS[code]}_alt")
                if run is None:
                    raise FileNotFoundError(f"缺少 {ALT_RUNS[code]} 的并行选轮对照重放（alt_runs）")
            else:
                run = replay["runs"][RUNS[code]]
            per_group = run["aggregate"]["per_group"]
            spans[code] = []
            for group in run["aggregate"]["groups"]:
                dates = [str(d) for d in per_group[group]["daily_dates"]]
                values = [float(v) for v in per_group[group]["daily_returns"]]
                if start is not None:
                    picked = [k for k, day in enumerate(dates) if day >= start]
                    dates, values = [dates[k] for k in picked], [values[k] for k in picked]
                spans[code].append(len(source))
                source[f"{code}|{group}"] = (dates, values)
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


def stable_gain(full: Mapping[str, Any], recent: Mapping[str, Any]) -> dict[str, Any]:
    """登记第 5 节口径：全期净夏普差与累计净收益差的 90% 区间下界都 > 0 且近 10 折两项点估计都不退步 → 稳定改善；
    两项全期区间上界都 < 0 → 稳定退步；其余 → 证据不足。"""
    def low(block: Mapping[str, Any], key: str) -> bool:
        return block[key]["ci_low"] is not None and block[key]["ci_low"] > 0.0

    def high_below(block: Mapping[str, Any], key: str) -> bool:
        return block[key]["ci_high"] is not None and block[key]["ci_high"] < 0.0

    both_low = all(low(full, key) for key in ("sharpe", "total_return"))
    both_down = all(high_below(full, key) for key in ("sharpe", "total_return"))
    recent_ok = recent["sharpe"]["point"] >= 0.0 and recent["total_return"]["point"] >= 0.0
    if both_low and recent_ok:
        label, code = "稳定改善", "stable"
    elif both_low:
        label, code = "全期区间下界都高于 0，但近 10 折点估计退步——不叫稳定改善", "recent_worse"
    elif both_down:
        label, code = "稳定退步", "regression"
    else:
        label, code = "证据不足（区间跨 0）", "insufficient"
    return {"label": label, "code": code, "stable": code == "stable", "regression": code == "regression"}


# --------------------------------------------------------------------------------------
# 绩效事实与稳健性（来自 P0 重放）
# --------------------------------------------------------------------------------------
def performance_facts(run: Mapping[str, Any], *, recent_start: str = RECENT_START) -> dict[str, Any]:
    """一场重放的绩效总览（基准档 0.08%；跨集成组中位数 [min, max]）：净夏普、近 10 折净夏普、累计净收益、费前损益、
    手续费、资金费、年化单边换手、日线最大回撤、最差月与防空仓清单。"""
    agg = run["aggregate"]
    base = agg["levels"][BASE_TAG]
    turn = base["turnover"].get("monthly_one_way_turnover") or {}
    af = agg.get("anti_flat_median") or {}
    recent = recent_sharpe(run, start=recent_start)
    return {
        "run_id": run["run_id"], "sharpe": base["metrics"].get("sharpe"), "recent_sharpe": None if recent is None else {"median": recent},
        "total_return": base["metrics"].get("total_return"), "ann_return": base["metrics"].get("ann_return"),
        "ann_vol": base["metrics"].get("ann_vol"), "net": base["pnl"].get("net"), "fees": base["pnl"].get("sum_fees"),
        "funding": base["pnl"].get("sum_funding"),
        "turnover": None if turn.get("median") is None else {"median": 12.0 * float(turn["median"])},
        "max_drawdown": base["metrics"].get("max_drawdown"), "worst_month": base["metrics"].get("worst_month"),
        "anti_flat": {key: af.get(key) for key in ("avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "turnover_scaled", "sharpe", "turnover")},
    }


def cost_table(run: Mapping[str, Any]) -> dict[str, Any]:
    agg = run["aggregate"]
    out: dict[str, Any] = {}
    for tag in LEVEL_TAGS:
        if tag not in agg["levels"]:
            continue
        block = agg["levels"][tag]
        turn = (block.get("turnover") or {}).get("monthly_one_way_turnover") or {}
        out[tag] = {
            "sharpe": (block.get("metrics") or {}).get("sharpe", {}).get("median"),
            "turnover": None if turn.get("median") is None else 12.0 * float(turn["median"]),
            "net": (block.get("pnl") or {}).get("net", {}).get("median"),
        }
    return out


def phase_table(run: Mapping[str, Any]) -> dict[str, Any]:
    phases = run["aggregate"]["phases"]
    return {str(hour): ((phases[hour].get("metrics") or {}).get("sharpe") or {}).get("median") for hour in phases}


def slice_tables(run: Mapping[str, Any], windows: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """基准档日收益在三段时代 / 三大崩盘切片上的 累计净收益 / 净夏普 / 日线最大回撤（跨组中位数 [min, max]）。"""
    per_group = run["aggregate"]["per_group"]
    groups = run["aggregate"]["groups"]
    out: dict[str, Any] = {}
    for name, start, end in windows:
        per = {}
        for group in groups:
            dates = [str(d) for d in per_group[group]["daily_dates"]]
            values = per_group[group]["daily_returns"]
            per[group] = ec._slice_stats(dates, values, start, end)
        out[name] = {key: _median_stats([per[g].get(key) for g in groups]) for key in ("n_days", "total_return", "sharpe", "max_drawdown")}
        out[name]["groups"] = per
    return out


def robustness_facts(run: Mapping[str, Any]) -> dict[str, Any]:
    """只读稳健性复核：五档成本 + Maker、6 相位、三段时代、三大崩盘切片。"""
    return {
        "cost": cost_table(run), "phases": phase_table(run),
        "eras": {name: {k: v for k, v in block.items() if k != "groups"} for name, block in slice_tables(run, c9.P13_ERAS).items()},
        "crashes": {name: {k: v for k, v in block.items() if k != "groups"} for name, block in slice_tables(run, c9.P13_CRASHES).items()},
    }


# --------------------------------------------------------------------------------------
# 与 T3_ASVOL 的相关性（重叠窗 2023-12 ~ 2026-05）
# --------------------------------------------------------------------------------------
def rule_daily_series(root: Path) -> dict[str, Any] | None:
    """T3_ASVOL 的本地逐日净值（读前经 ``compare_p9.load_rule_run`` 做来源核验并与入库汇总交叉核对；文件不在时返回 None；来源越过封存起点
    即抛 :class:`SealedSourceError`，一个字节都不读）。"""
    rule_runs = {run.code: run for run in c9.RULE_RUNS}
    if rule_runs[c9.P13_RULE_ANCHOR].run_id != c9.P13_RULE_RUN:
        raise ValueError("T3_ASVOL 的 run_id 登记不符")
    t3 = c9.load_rule_run(rule_runs[c9.P13_RULE_ANCHOR], root)
    if t3["daily"] is None:
        return None
    nav = t3["daily"]["nav"]
    dates = list(t3["daily"]["dates"])
    return {"dates": dates[1:], "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": t3["daily_source"]}


T3_MISSING_EVIDENCE = c9.T3_MISSING_EVIDENCE  # 常量与判据都定义在 compare_p9（阶段十三 ~ 十八的横向对比走同一个读取口）
T3_UNAVAILABLE_LABELS: dict[str, str] = c9.T3_UNAVAILABLE_LABELS


def rule_reference(root: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """T3_ASVOL 作为相关性参照的 (逐日序列, 证据状态)，判据与 :func:`src.indep_ai.compare_p9.rule_reference` 是同一个。任何读取之前先核验来源
    数据窗口）：登记右端越过 ``2026-05-31``、无法核验、入库汇总 / 本地文件的物理边界越过封存起点或本地文件不在，都返回 ``(None, 证据)``，
    证据的 ``label`` 是「T3 相关性缺证（无合规开发窗产物）」——严禁从跨窗文件现切一段充当合规输入。只有 ``status == "ok"`` 才有序列。"""
    t3, evidence = c9.rule_reference(root)
    if t3 is None or t3["daily"] is None:
        return None, evidence
    nav, dates = t3["daily"]["nav"], list(t3["daily"]["dates"])
    return {"dates": dates[1:], "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": t3["daily_source"]}, evidence


def correlation_facts(
    replay: Mapping[str, Any], t3: Mapping[str, Any] | None, codes: Sequence[str] = CANDIDATES, evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """各候选与 T3_ASVOL 的日收益相关系数（只在重叠窗 2023-12 ~ 2026-05 上）：逐集成组 ρ、跨组中位数与 max abs。``evidence`` 是参照的证据状态
    （:func:`rule_reference`）；没有合规参照时 ``complete`` 为 False、各项为 None，依赖它的门禁只能暂停判定。"""
    out: dict[str, Any] = {
        "complete": t3 is not None, "segment": c9.P13_RULE_SEGMENT, "by_code": {},
        "evidence": (dict(evidence) if evidence else {"status": "missing", "reason": "没有提供合规的 T3 参照", "label": T3_MISSING_EVIDENCE, "source": None})
        if t3 is None else {"status": "ok", "reason": "", "label": None, "source": t3.get("source")},
    }
    if t3 is None:
        for code in codes:
            out["by_code"][code] = {"median": None, "max_abs": None, "n_days": 0}
        return out
    for code in codes:
        run = replay["runs"][RUNS[code]]
        per_group = run["aggregate"]["per_group"]
        groups = run["aggregate"]["groups"]
        rhos: dict[str, float | None] = {}
        n_days = 0
        for group in groups:
            dates = [str(d) for d in per_group[group]["daily_dates"]]
            values = [float(v) for v in per_group[group]["daily_returns"]]
            rho, n, _days = ec._aligned_rho((dates, values), (t3["dates"], t3["returns"]))
            rhos[group] = rho
            n_days = max(n_days, n)
        valid = [v for v in rhos.values() if v is not None]
        out["by_code"][code] = {
            "groups": rhos, "median": float(np.median(valid)) if len(valid) == len(groups) else None,
            "max_abs": float(max(abs(v) for v in valid)) if len(valid) == len(groups) else None, "n_days": n_days,
        }
    out["max_abs_median"] = {code: out["by_code"][code]["max_abs"] for code in codes}
    return out


# --------------------------------------------------------------------------------------
# G2 六项核心门槛（两套参照并列）
# --------------------------------------------------------------------------------------
def _core_stats(run: Mapping[str, Any]) -> dict[str, Any]:
    return {"sharpe": sharpe_median(run), "spread": sharpe_spread(run), "turnover": turnover_annual(run), "recent_sharpe": recent_sharpe(run)}


def p19_promotion(
    replay: Mapping[str, Any], registered: Mapping[str, Any], correlation: Mapping[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`，未舍入数值），两套参照并列：
    ``vs_registered`` = 已登记的正式参照 G2-0（``p13a_base`` 入库汇总，旧规则），``vs_new_baseline`` = 同回测器上的新基线 G2-0
    （``p18_or_g2_0`` 的 P0 重放）。``registered`` 是 :func:`src.indep_ai.compare_p9.load_p15_run` 的 ``p13a_base`` 结构。"""
    thresholds = dict(ec.G2_PROMOTION)
    reg_levels = c9.p15_levels(registered)
    reg_recent = c9.p13_slices(registered, (c9.P13_ERAS[2],))[RECENT]["sharpe"]["median"]
    new_base = _core_stats(replay["runs"][RUNS["G2-0-new"]])
    bases = {
        "vs_registered": {"run_id": REGISTERED_RUN, "sharpe": reg_levels["sharpe"], "spread": reg_levels["spread"],
                          "turnover": reg_levels["turnover"], "recent_sharpe": reg_recent},
        "vs_new_baseline": {"run_id": RUNS["G2-0-new"], **new_base},
    }
    out: dict[str, Any] = {
        "recent_era": RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": thresholds, "candidates": {}, "divergence": {},
        "review_list": {}, **bases,
    }
    for name, base in bases.items():
        for cand in CANDIDATES:
            stats = _core_stats(replay["runs"][RUNS[cand]])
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
                "source": "两套参照的 G2-0 净夏普 / 近期净夏普 / 极差不同（已登记 p13a_base 与同回测器的新基线 p18_or_g2_0）",
            }
    return out


# --------------------------------------------------------------------------------------
# 报告装配
# --------------------------------------------------------------------------------------
KPI_CODES: tuple[str, ...] = (*P1A_CANDIDATES, "C1-old", "C2g-old", "C2-old", "C0-seq", *P1B_CANDIDATES, "G2-0-new")
TRAIN_CODES: tuple[str, ...] = (*P1A_CANDIDATES, "C1-old", "C2g-old", "C2-old", "C0-seq", *P1B_CANDIDATES)


def _kpi(run: Mapping[str, Any]) -> dict[str, Any]:
    """一场重放的对照总览数（基准档 0.08%；跨组中位）。"""
    return {
        "sharpe": sharpe_median(run), "recent_sharpe": recent_sharpe(run), "spread": sharpe_spread(run), "turnover": turnover_annual(run),
        "net": run["aggregate"]["levels"][BASE_TAG]["pnl"].get("net", {}).get("median"),
        "fees": run["aggregate"]["levels"][BASE_TAG]["pnl"].get("sum_fees", {}).get("median"),
    }


def _registration_block(root: Path, code: str) -> dict[str, Any]:
    """一场运行入库汇总里的模型 / 训练登记摘要（只读）。"""
    summary = _summary(root, RUNS[code])
    params = summary["model"].get("params") or {}
    return {
        "run_id": RUNS[code], "stage": summary.get("stage"), "kind": summary["model"].get("kind"),
        "short_slope_fixed": bool(params.get("short_slope_fixed", False)), "cs_loss": summary["model"].get("cs_loss"),
        "cost_aware": summary["model"].get("cost_aware"), "n_params": summary["model"].get("n_params"),
        "elapsed_sec": summary.get("elapsed_sec"), "reused": summary.get("reused_predictions_from") is not None,
    }


def build_p19_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    replay: dict[str, Any] | None = None, p2: dict[str, Any] | None = None, records: dict[str, Any] | None = None,
    boot: dict[str, Any] | None = None, t3: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段十九横向对比报告（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。

    数据来源：``p0_replay.json``（P1-A / P1-B 的 P0 回测器重放）、P0 三份记录、``p2_reject_model.json``、各场入库汇总与配置快照
    （登记核对、训练诊断）、``T3_ASVOL`` 本地逐日净值（相关性）。不重跑训练、不调参、不改任何阈值；缺任何一份即报错。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    replay_data = load_p0_replay(root) if replay is None else replay
    records = load_p0_records(root) if records is None else records
    p2_data = _read_json(root / P2_DIR / f"{P2_REPORT}.json", "P2 报告") if p2 is None else p2
    settings = {key: int(value) if key != "confidence" else float(value) for key, value in (BOOT if boot is None else boot).items()}
    checked = check_runs(root, replay_data)
    t3_data, t3_evidence = rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    correlation = correlation_facts(replay_data, t3_data, evidence=t3_evidence)
    registered = c9.load_p15_run(REGISTERED, REGISTERED_RUN, root)
    promotion = p19_promotion(replay_data, registered, correlation, gate_1=gate_1, sealed=checked["sealed"])

    engines: dict[tuple[tuple[str, ...], str | None, bool], dict[str, Any]] = {}
    contrasts: dict[str, Any] = {}
    for name, (kind, weights) in CONTRASTS.items():
        use_alt = any(code in ALT_RUNS for code in weights)
        if use_alt:  # 并行选轮对照只在三份 alt 重放都落盘后才进表
            available = all(
                (ALT_RUNS[code] in replay_data.get("alt_runs", {}) or f"{ALT_RUNS[code]}_alt" in replay_data.get("alt_runs", {}))
                for code in weights if code in ALT_RUNS
            )
            if not available:
                continue

        def block(metric: str, start: str | None, _weights: Mapping[str, float] = weights, _alt: bool = use_alt) -> dict[str, Any]:
            return paired_contrast(replay_data, _weights, metric=metric, start=start, boot=settings, alt=_alt, cache=engines)

        entry: dict[str, Any] = {
            "kind": kind, "weights": dict(weights),
            "full": {metric: block(metric, None) for metric in ("sharpe", "total_return")},
            "recent": {metric: block(metric, RECENT_START) for metric in ("sharpe", "total_return")},
        }
        if use_alt:
            entry["note"] = "并行选轮对照（非主选轮，只描述）"
        else:
            entry["stable"] = stable_gain(entry["full"], entry["recent"])
        contrasts[name] = entry

    p1a_legacy: dict[str, Any] = {}
    for code in (*P1A_CANDIDATES, "C1-old", "C2g-old", "C2-old", "C0-seq"):
        summary = _summary(root, RUNS[code])
        agg = summary["aggregate"]["levels"][BASE_TAG]
        turn = agg["turnover"]["monthly_one_way_turnover"].get("median")
        p1a_legacy[code] = {
            "run_id": RUNS[code], "sharpe": agg["metrics"]["sharpe"].get("median"), "net": agg["pnl"].get("net", {}).get("median"),
            "turnover": None if turn is None else 12.0 * float(turn), "stage": summary.get("stage"),
            "regime": "入库当时的执行规则（p16_* 无订单复核；p19_a* 与 p16_* 同规则、无订单复核）",
        }
    replay_kpi = {code: _kpi(replay_data["runs"][RUNS[code]]) for code in KPI_CODES if RUNS[code] in replay_data["runs"]}
    training = {code: training_facts(root, code, RUNS[code]) for code in TRAIN_CODES}
    registration = {code: _registration_block(root, code) for code in TRAIN_CODES}
    robustness = {code: robustness_facts(replay_data["runs"][RUNS[code]]) for code in KPI_CODES if RUNS[code] in replay_data["runs"]}
    alt_kpi: dict[str, Any] = {}
    for alt_code, run_id in ALT_RUNS.items():
        alt_run = replay_data.get("alt_runs", {}).get(run_id) or replay_data.get("alt_runs", {}).get(f"{run_id}_alt")
        if alt_run is not None:
            alt_kpi[alt_code] = _kpi(alt_run)

    # 保守订单复核对两条参照账户的逐组影响（审计 JSON 的逐场逐组账本汇总 + 阶段十八新基线的入库汇总；只读）
    audit_accounts: dict[str, Any] = {}
    for code, run_id in (("C0-seq", "p18_or_c0_seq"), ("G2-0-new", "p18_or_g2_0")):
        entry = (records["review_audit"].get("runs") or {}).get(run_id) or {}
        deltas: dict[str, Any] = {}
        for group, sides in (entry.get("groups") or {}).items():
            try:
                deltas[str(group)] = float(sides["new"]["pnl"]["net"]) - float(sides["old"]["pnl"]["net"])
            except (KeyError, TypeError, ValueError):
                deltas[str(group)] = None
        if deltas and all(value is not None for value in deltas.values()):
            audit_accounts[code] = {
                "run_id": run_id, "delta_net_by_group": deltas,
                **{key: (entry.get("rollup") or {}).get(key) for key in ("old_net_median", "new_net_median", "delta_net_median", "delta_fees_median")},
                "old_sharpe": None,
            }
            if (root / ec.AI_DIR / run_id / "summary.json").exists():  # 阶段十八新基线（保守复核关闭）的入库跨组中位净夏普
                audit_accounts[code]["old_sharpe"] = _summary(root, run_id)["aggregate"]["levels"][BASE_TAG]["metrics"]["sharpe"].get("median")

    acceptance = records["reward_acceptance"]
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": checked["sealed"],
        "window": checked["window"], "recent": RECENT, "boot": settings,
        "runs": RUNS, "registered_run": {"code": REGISTERED, "run_id": REGISTERED_RUN},
        "p1a_candidates": list(P1A_CANDIDATES), "p1b_candidates": list(P1B_CANDIDATES), "candidates": list(CANDIDATES),
        "contrasts": {name: {"kind": item["kind"], "weights": item["weights"]} for name, item in contrasts.items()},
        "bootstrap": contrasts, "p1a_legacy": p1a_legacy, "replay_kpi": replay_kpi, "alt_kpi": alt_kpi,
        "training": training, "registration": registration, "promotion": promotion,
        "correlation": {
            "complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"],
            "max_abs_median": correlation.get("max_abs_median", {}),
            "rule": {k: v for k, v in (t3_data or {}).items() if k != "returns"},
        },
        "robustness": robustness,
        "p0": {
            "repro_baseline_verdict": records["repro_baseline"].get("verdict"),
            "repro_fixed_verdict": records["repro_fixed"].get("verdict"),
            "repro_fixed_checks": {
                key: {k: v for k, v in records["repro_fixed"]["checks"][key].items() if k not in ("raw_output", "old_raw_output", "new_switch_raw_output")}
                for key in ("gradient", "order_review")
            },
            "repro_baseline_checks": {
                "gradient": {k: records["repro_baseline"]["checks"]["gradient"].get(k) for k in ("n_mismatch", "n_cases", "mirror_mismatch")},
                "order_review": {k: records["repro_baseline"]["checks"]["order_review"].get(k) for k in ("filled_over_limit", "validity_changes_orders")},
            },
            "review_audit": {key: records["review_audit"]["aggregate"].get(key) for key in (
                "n_runs", "affected_orders_total", "affected_notional_total", "review_actions_total", "runs_net_improved", "runs_net_worsened",
                "min_delta_net_median", "max_delta_net_median", "min_delta_fees_median", "max_delta_fees_median",
                "max_old_pre_net_over_pp", "max_old_pre_gross_over_pp", "max_new_eff_net_over_pp", "max_new_eff_gross_over_pp",
                "max_new_post_net_over_pp", "max_new_post_gross_over_pp", "checks_all_passed", "missing_local_details",
            )},
            "review_audit_accounts": audit_accounts,
            "reward_acceptance": {
                "passed": acceptance["hand_checks"].get("passed"), "real_passed": acceptance["real"].get("passed"),
                "n_rows": acceptance["real"].get("n_rows"), "tolerance_bp": acceptance.get("tolerance_bp"),
                "hand_checks": {
                    k: {kk: v.get(kk) for kk in ("a_bp", "b_bp", "passed")}
                    for k, v in acceptance["hand_checks"].items() if isinstance(v, dict) and "passed" in v
                },
            },
        },
        "p2": {
            "source": p2_data.get("source"), "window": p2_data.get("window"), "verdict": p2_data.get("verdict"),
            "bootstrap_settings": p2_data.get("bootstrap_settings"),
            "accounts": {code: {"label": acc["label"], "median": acc["median"], "active": acc["active"]["median"], "recent": acc["recent"]["median"]}
                         for code, acc in p2_data.get("accounts", {}).items()},
            "bootstrap": p2_data.get("bootstrap"), "buckets": {label: b.get("median") for label, b in p2_data.get("buckets", {}).items()},
            "rejections": p2_data.get("rejections"), "forced_changes": p2_data.get("forced_changes", {}).get("median"),
            "training": {"n_fits": p2_data.get("training", {}).get("n_fits")},
            "warmup_equal": p2_data.get("warmup_equal"), "max_identity_error": p2_data.get("max_identity_error"),
            "rules": p2_data.get("rules"), "features": p2_data.get("features"), "warmup_folds": p2_data.get("warmup_folds"),
        },
        "caveats": list(P19_CAVEATS), "snapshots": checked["snapshots"],
    }
    data["answers"] = p19_answers(data)
    return {"markdown": render_p19_markdown(data), "data": data}


# --------------------------------------------------------------------------------------
# 首页四问（全部由 data 插值）
# --------------------------------------------------------------------------------------
def _finite(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, Mapping)):
        return value
    return value if math.isfinite(float(value)) else None


def _signed(value: Any, digits: int = 3) -> str:
    value = _finite(value)
    return "-" if value is None else f"{float(value):+.{digits}f}"


def _plain(value: Any, digits: int = 3) -> str:
    value = _finite(value)
    return "-" if value is None else f"{float(value):.{digits}f}"


def _ci(block: Mapping[str, Any] | None, digits: int = 3) -> str:
    if block is None:
        return "-"
    point, low, high = _finite(block.get("point")), _finite(block.get("ci_low")), _finite(block.get("ci_high"))
    if point is None:
        return "-"
    text = f"{point:+.{digits}f}"
    if low is not None and high is not None:
        text += f" [{low:+.{digits}f}, {high:+.{digits}f}]"
    return text


def _span(stats: Mapping[str, Any] | None, render: Callable[[Any], str]) -> str:
    if not stats or stats.get("median") is None:
        return "-"
    return render(stats["median"]) + ("" if stats.get("min") is None or stats.get("max") is None else f" [{render(stats['min'])}, {render(stats['max'])}]")


REVIEW_ACTION_LABELS: tuple[tuple[str, str], ...] = (
    ("compressed", "压缩"), ("cut", "撤销"), ("risk_reduce", "必要减仓"), ("infeasible", "无解"), ("eff_breach", "有效组合仍超限"),
)


def _review_actions_text(actions: Any) -> str:
    """审计的复核动作计数（三组合计）渲染成一行；不是字典或一个已知键都没有时返回 ``-``。"""
    if not isinstance(actions, Mapping):
        return "-"
    parts = [f"{label} {int(actions[key]):,}" for key, label in REVIEW_ACTION_LABELS if isinstance(actions.get(key), (int, float))]
    return " / ".join(parts) or "-"


def _flag(value: Any) -> str:
    return "通过" if value else "未通过"


def p19_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问与下一步裁决（纯函数；数字全部来自 ``data``，不手打、不加粗）。"""
    boot, kpi, promo = data["bootstrap"], data["replay_kpi"], data["promotion"]

    def diff(name: str, window: str, metric: str, digits: int = 3) -> str:
        if name not in boot:
            return "-"
        return _ci(boot[name][window][metric], digits)

    alt_kpi = data.get("alt_kpi") or {}

    def kp(code: str, key: str = "sharpe", digits: int = 3) -> str:
        return _plain((kpi if code in kpi else alt_kpi).get(code, {}).get(key), digits)

    def verdict(name: str) -> str:
        return boot.get(name, {}).get("stable", {}).get("label", "-")

    answers: dict[str, str] = {}
    # ① 梯度修复改变了多少（P1-A）
    answers["p1a"] = (
        f"P1-A（只修持空代理梯度符号，冻结预测在 P0 回测器上重放；基准 0.08% 档跨组中位净夏普）："
        f"C2-fix {kp('C2-fix')} 对 C2-old {kp('C2-old')}，修正效果 {diff('C2-fix−C2-old', 'full', 'sharpe')}，判定「{verdict('C2-fix−C2-old')}」；"
        f"C2g-fix {kp('C2g-fix')} 对 C2g-old {kp('C2g-old')}，修正效果 {diff('C2g-fix−C2g-old', 'full', 'sharpe')}，判定「{verdict('C2g-fix−C2g-old')}」；"
        f"C1-fix {kp('C1-fix')} 对 C1-old {kp('C1-old')}，修正效果 {diff('C1-fix−C1-old', 'full', 'sharpe')}，判定「{verdict('C1-fix−C1-old')}」。"
        f"主比较 C2-fix − C2g-fix（隔离费用项）：全期净夏普差 {diff('C2-fix−C2g-fix', 'full', 'sharpe')}，累计净收益差 {diff('C2-fix−C2g-fix', 'full', 'total_return', 4)}，"
        f"近 10 折净夏普差 {diff('C2-fix−C2g-fix', 'recent', 'sharpe')}，判定「{verdict('C2-fix−C2g-fix')}」。"
        f"对纯监督 C0-seq（{kp('C0-seq', 'sharpe')}）：C2-fix − C0-seq 全期净夏普差 {diff('C2-fix−C0-seq', 'full', 'sharpe')}；C1-fix − C0-seq {diff('C1-fix−C0-seq', 'full', 'sharpe')}；"
        f"C2g-fix − C0-seq {diff('C2g-fix−C0-seq', 'full', 'sharpe')}。"
        f"对照旧版（各自入库当时规则、无订单复核）：C2-old {_plain(data['p1a_legacy'].get('C2-old', {}).get('sharpe'))}、C2g-old "
        f"{_plain(data['p1a_legacy'].get('C2g-old', {}).get('sharpe'))}、C1-old {_plain(data['p1a_legacy'].get('C1-old', {}).get('sharpe'))}、"
        f"C0-seq {_plain(data['p1a_legacy'].get('C0-seq', {}).get('sharpe'))}；修正版与旧版都在同一 P0 回测器上对齐比较（旧版换规则后：C2-old "
        f"{kp('C2-old')}、C2g-old {kp('C2g-old')}、C1-old {kp('C1-old')}、C0-seq {kp('C0-seq', 'sharpe')}）。"
    )
    # ② 截面损失能否改善扣费后表现（P1-B）
    answers["p1b"] = (
        f"P1-B（C0-seq 纯监督骨架，同一 P0 规则）：主比较 B3 − B0（B0 = C0-seq {kp('C0-seq', 'sharpe')}）：B3 {kp('B3')}，全期净夏普差 "
        f"{diff('B3−B0', 'full', 'sharpe')}，累计净收益差 {diff('B3−B0', 'full', 'total_return', 4)}，近 10 折净夏普差 {diff('B3−B0', 'recent', 'sharpe')}"
        f"，判定「{verdict('B3−B0')}」。单项：B1（波动率倒数加权）{kp('B1')}，B1 − B0 {diff('B1−B0', 'full', 'sharpe')}；"
        f"B2（截面 IC 损失）{kp('B2')}，B2 − B0 {diff('B2−B0', 'full', 'sharpe')}；B3 − B1 {diff('B3−B1', 'full', 'sharpe')}；B3 − B2 {diff('B3−B2', 'full', 'sharpe')}；"
        f"交互 (B3 − B2) − (B1 − B0) {diff('interaction', 'full', 'sharpe')}。"
        + (
            "并行选轮对照（alt 预测，只描述）：" + "；".join(
                f"{alt} {kp(alt)}（{alt} − B0 {diff(f'{alt}−B0', 'full', 'sharpe')}）"
                for alt in ("B1-alt", "B2-alt", "B3-alt") if alt in alt_kpi
            ) + f"；B3-alt − B3 {diff('B3-alt−B3', 'full', 'sharpe')}。"
            if alt_kpi else "并行选轮对照（alt 预测）未落盘或未重放，这一问不引用它。"
        )
    )
    # ③ 拒单的盈利是否超过错失的机会（P2）
    p2 = data["p2"]
    answers["p2"] = f"P2（冻结 C0-seq 组级预测，只学拒单；主比较 ③ 对 ① 配对 Bootstrap 见第 4 节）：{p2['verdict']['text']}"
    # ④ 下一轮保留哪条路线
    main_a = boot.get(MAIN_A, {}).get("stable", {})
    main_b = boot.get(MAIN_B, {}).get("stable", {})
    review = promo.get("review_list", {})
    nominated = sorted(set(review.get("vs_registered", [])) | set(review.get("vs_new_baseline", [])))
    if nominated:
        keep = [f"{code}（G2 六项核心门槛通过，进入复核名单，仍不解封盲测集）" for code in nominated]
    else:
        keep = [f"C0-seq（阶段十六纯监督现役路线：P1-A 的三个成本感知修正版与 P1-B 的三格均未通过 G2 六项核心门槛，"
                f"P2 拒单模型按判定「{'保留更简单方案' if p2['verdict'].get('keep_simple') else '值得复核'}」）"]
    n_reg, n_new = len(review.get("vs_registered", [])), len(review.get("vs_new_baseline", []))
    review_text = "候选复核名单（G2 六项）：" + ("、".join(nominated) if nominated else "没有候选通过")
    failed_items = [
        f"{cand} {entry['n_core_passed']}/6（{'、'.join(entry['failed'])}）"
        for cand in data["candidates"] for entry in (promo["candidates"][cand]["vs_registered"],) if not entry["passed"]
    ]
    failed_text = ("未提名候选对正式参照的通过项数与未过项：" + "；".join(failed_items) + "。") if failed_items else ""
    answers["route"] = (
        review_text + f"——对正式参照 p13a_base 通过 {n_reg} 个、对新基线 p18_or_g2_0 通过 {n_new} 个。"
        + f"P1-A 主比较 {main_a.get('label', '-')}、P1-B 主比较 {main_b.get('label', '-')}；"
        + "下一轮保留：" + "；".join(keep) + "。" + failed_text
        + "继续封存盲测集（2026-06-01 起）；是否启用 P0 新开关（short_slope_fixed / order_review_conservative）留研发团队裁定。"
    )
    return answers


def render_p19_markdown(data: Mapping[str, Any]) -> str:
    """横向对比报告（Markdown）。全部数字来自 ``data``；渲染后自检表格列数。"""
    answers, boot, promo = data["answers"], data["bootstrap"], data["promotion"]
    kpi, legacy = data["replay_kpi"], data["p1a_legacy"]
    p0 = data["p0"]
    account_lines: list[str] = []
    accounts = p0.get("review_audit_accounts") or {}
    if accounts:
        account_lines.append(
            "- 保守订单复核对两条参照账户的影响（同一份冻结预测；旧路径 = 缩放后死区 + 订单复核，保守路径只多打开 `trading.order_review_conservative`；"
            "逐组括号内为累计净收益变化 = 保守路径 − 旧路径）：" + "；".join(
                f"{code}（`{item['run_id']}`）跨组中位净夏普 {_plain(item.get('old_sharpe'))} → {_plain(kpi[code].get('sharpe'))}、"
                f"累计净收益 {_plain(item.get('old_net_median'), 4)} → {_plain(kpi[code].get('net'), 4)}"
                f"（{' / '.join(f'{group} {value:+.4f}' for group, value in item['delta_net_by_group'].items())}）"
                for code, item in accounts.items()
            ) + "。"
        )
    lines = [
        f"# {data['stage']}", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 窗口：{data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}"
        f"（{data['window']['n_folds']} 折，开发验证窗）；基准档 0.08%、每日 UTC 00 主决策；集成组 g1、g2、g3",
        f"- Gate 1（pytest 全绿 + Ruff 零新增告警）：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}",
        "- 数据来源：P0 回测器上的冻结预测重放（`p0_replay.json`：五档成本 + 六相位，逐集成组基准档日收益）、各场入库汇总与配置快照、"
        "P0 三份记录（repro_fixed / review_audit / reward_acceptance）、P2 报告与 T3_ASVOL 本地逐日净值（相关性，读前交叉核对）。"
        "不重跑训练、不调参、不改任何阈值；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。", "",
        "## 0. 首页直答（四问）", "",
        f"① 梯度修复改变了多少：{answers['p1a']}", "",
        f"② 截面损失能否改善扣费后表现：{answers['p1b']}", "",
        f"③ 拒单的盈利是否超过错失的机会：{answers['p2']}", "",
        f"④ 下一轮保留哪条路线：{answers['route']}", "",
        "配对统计：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（共享区块、先各组重算指标再取跨组中位数之差）。"
        "「稳定改善」= 全期净夏普差与累计净收益差区间下界都 > 0 且近 10 折两项点估计都不退步；区间跨 0 为「证据不足」；两项全期区间上界都 < 0 为「稳定退步」。", "",
        "## 1. P0 放行核对（零训练）", "",
        f"- 两份基线反例已复现并修正：梯度导数不符 {p0['repro_baseline_checks']['gradient']['n_mismatch']}/{p0['repro_baseline_checks']['gradient']['n_cases']}"
        f" → {p0['repro_fixed_checks']['gradient'].get('n_mismatch')}/{p0['repro_fixed_checks']['gradient'].get('n_cases')}"
        f"（多空镜像不符 {p0['repro_baseline_checks']['gradient']['mirror_mismatch']} → {p0['repro_fixed_checks']['gradient'].get('mirror_mismatch')}）；"
        f"保守订单复核新旧开关场景全部通过（`repro_fixed.verdict.both_passed = {p0['repro_fixed_verdict'].get('both_passed')}`）。",
        f"- 保守订单复核历史审计（15 场 Phase 18 路径）：受影响成交 {p0['review_audit']['affected_orders_total']:,} 笔，名义 "
        f"{p0['review_audit']['affected_notional_total']:,.2f}；复核动作（三组合计）{_review_actions_text(p0['review_audit']['review_actions_total'])}；"
        f"各场中位净值变化 改善 {p0['review_audit']['runs_net_improved']} / 恶化 {p0['review_audit']['runs_net_worsened']}（范围 "
        f"[{p0['review_audit']['min_delta_net_median']:+.4f}, {p0['review_audit']['max_delta_net_median']:+.4f}]）；对账全部通过 "
        f"`{p0['review_audit']['checks_all_passed']}`。决策时最大超出（百分点）：旧路径复核前 净 {p0['review_audit']['max_old_pre_net_over_pp']:.2f} / 总名义 "
        f"{p0['review_audit']['max_old_pre_gross_over_pp']:.2f}；保守路径有效组合 净 {p0['review_audit']['max_new_eff_net_over_pp']:.2f} / 总名义 "
        f"{p0['review_audit']['max_new_eff_gross_over_pp']:.2f}——有效组合仍超限只出现在无解的决策点（受保护平仓 / 退池 / 同向减仓把另一侧推过上限，"
        f"或原仓本身已超限；按登记只禁止加重违规的新增并记录原因）。", *account_lines,
        f"- P0 放行条件（登记第 2 节，全满足才进入第 3 节与 P1 / P2）：两项合成检查 {_flag(p0['repro_fixed_verdict'].get('both_passed'))}；"
        f"新旧 surrogate_slope 对照、chunk_cost 梯度检验、保守复核四场景 / 反手拆分 / 时点不变（`tests/test_phase19_p0.py`）与默认关闭回归"
        f"（阶段九 ~ 十八已入库结果逐字节复现）随全量 pytest 一并核对，Gate 1 = {data['gate_1']}；"
        f"历史审计账务恒等式全过、旧路径与入库汇总逐项对账 {_flag(p0['review_audit']['checks_all_passed'])}。",
        f"- 第 3 节奖励引擎验收：三条手算验收例与分解校验全部通过（`passed = {p0['reward_acceptance']['passed']}`；真实数据只读核对 "
        f"{p0['reward_acceptance']['n_rows']} 行候选，`real_passed = {p0['reward_acceptance']['real_passed']}`；容差 {p0['reward_acceptance']['tolerance_bp']:.1e} bp）。", "",
        "## 2. P1-A 历史复验（只修持空代理梯度符号；冻结预测在 P0 回测器上的同一重放）", "",
        "| 代码 | run_id | 0.08% 净夏普 | 近 10 折 | 净收益 | 费前损益（中位） | 手续费 | 年化单边换手 | 入库当时规则净夏普 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in ("C1-old", "C1-fix", "C2g-old", "C2g-fix", "C2-old", "C2-fix", "C0-seq"):
        k = kpi.get(code, {})
        gross = None if k.get("net") is None or k.get("fees") is None else k["net"] + k["fees"]
        lines.append(
            f"| {code} | {data['runs'][code]} | {_plain(k.get('sharpe'))} | {_plain(k.get('recent_sharpe'))} | {_plain(k.get('net'), 4)} | "
            f"{_plain(gross, 4)} | {_plain(k.get('fees'), 4)} | {_plain(k.get('turnover'), 1)}× | {_plain(legacy.get(code, {}).get('sharpe'))} |"
        )
    lines += ["", "登记对照（全期点估计与 90% 区间；近 10 折点估计与是否稳定改善）：", "",
              "| 对照 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] | 近 10 折净夏普差 | 近 10 折累计净收益差 | 判定 |",
              "| :--- | ---: | ---: | ---: | ---: | :--- |"]
    for name in ("C2-fix−C2g-fix", "C2-old−C2g-old", "C2-fix−C0-seq", "C1-fix−C0-seq", "C2g-fix−C0-seq", "C2-fix−C2-old", "C2g-fix−C2g-old", "C1-fix−C1-old"):
        if name not in boot:
            continue
        entry = boot[name]
        lines.append(
            f"| {name} | {_ci(entry['full']['sharpe'])} | {_ci(entry['full']['total_return'], 4)} | {_ci(entry['recent']['sharpe'])} | "
            f"{_ci(entry['recent']['total_return'], 4)} | {entry['stable']['label']} |"
        )
    lines += ["", "训练诊断（逐成员逐折；最佳轮 g / f 只在成本感知训练有交易项时存在）：", "",
              "| 代码 | 拟合数 | 验证主任务损失（最佳轮） | 最佳轮 | 最佳轮 g | 最佳轮 f | 恒等式最大误差 | 梯度范数中位（pred / fee） | cos(pred, fee) 中位 | 空头成交占比 |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |"]
    for code in ("C1-old", "C1-fix", "C2g-old", "C2g-fix", "C2-old", "C2-fix", "C0-seq"):
        tr = data["training"][code]
        med = (tr.get("grad") or {}).get("median") or {}
        lines.append(
            f"| {code} | {tr['n_fits']} | {_span(tr['val_loss'], lambda v: f'{v:.4f}')} | {_span(tr['best_epoch'], lambda v: f'{v:g}')} | "
            f"{_span(tr['best_g'], lambda v: f'{v:.4f}')} | {_span(tr['best_f'], lambda v: f'{v:.4f}')} | {tr['identity_max']:.2e} | "
            f"{_plain(med.get('norm_pred'), 4)} / {_plain(med.get('norm_fee'), 4)} | {_plain(med.get('cos_pred_fee'), 3)} | "
            f"{_plain((tr.get('grad') or {}).get('fill_short_share'), 3)} |"
        )
    lines += ["", "## 3. P1-B 截面损失（波动率倒数加权 V × 截面 Pearson IC 损失 I，2×2）", "",
              "| 代码 | cs_loss（vol_weight_mode / lambda_ic） | 0.08% 净夏普 | 近 10 折 | 净收益 | 年化换手 | 验证主任务损失 | 加权验证损失 | 验证 IC 损失 | 并行选轮最佳轮（alt） |",
              "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    cs_spec = {"C0-seq": "关闭（P 基线）", "B1": "inv_sigma / 0.0（V）", "B2": "none / 0.10（I）", "B3": "inv_sigma / 0.10（V + I）"}
    for code in ("C0-seq", "B1", "B2", "B3"):
        k, tr = kpi.get(code, {}), data["training"][code]
        cs = tr.get("cs_loss") or {}
        lines.append(
            f"| {code} | {cs_spec[code]} | {_plain(k.get('sharpe'))} | {_plain(k.get('recent_sharpe'))} | {_plain(k.get('net'), 4)} | {_plain(k.get('turnover'), 1)}× | "
            f"{_span(tr['val_loss'], lambda v: f'{v:.4f}')} | {_plain(cs.get('val_loss_weighted'), 4)} | {_plain(cs.get('val_ic_loss'), 4)} | {_plain(cs.get('alt_best_epoch'), 1)} |"
        )
    lines += ["", "P1-B 登记对照：", "", "| 对照 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] | 近 10 折净夏普差 | 判定 |",
              "| :--- | ---: | ---: | ---: | :--- |"]
    for name in ("B3−B0", "B1−B0", "B2−B0", "B3−B1", "B3−B2", "interaction"):
        if name not in boot:
            continue
        entry = boot[name]
        lines.append(f"| {name} | {_ci(entry['full']['sharpe'])} | {_ci(entry['full']['total_return'], 4)} | {_ci(entry['recent']['sharpe'])} | {entry['stable']['label']} |")
    if data.get("alt_kpi"):
        lines += ["", "并行选轮对照（alt 预测，只描述）：", "", "| 代码 | 0.08% 净夏普 | 近 10 折 | 年化换手 | 对照 | 净夏普差 [90% 区间] |",
                  "| :--- | ---: | ---: | ---: | :--- | ---: |"]
        for alt in ("B1-alt", "B2-alt", "B3-alt"):
            if alt not in data["alt_kpi"]:
                continue
            k = data["alt_kpi"][alt]
            name = f"{alt}−B0"
            lines.append(f"| {alt} | {_plain(k.get('sharpe'))} | {_plain(k.get('recent_sharpe'))} | {_plain(k.get('turnover'), 1)}× | {name} | {_ci(boot[name]['full']['sharpe']) if name in boot else '-'} |")
    lines += ["", "## 4. P2 增量拒单（冻结 C0-seq 组级预测，只学拒单）", "",
              f"- 来源：{data['p2']['source']}（3 个集成组独立账户，前 {data['p2'].get('warmup_folds')} 折只积累样本；岭回归 λ = 1、60 日历史 / 10% 分位纯规则对照）。",
              "- 判定：" + data["p2"]["verdict"]["text"], "",
              "四个账户的绩效（基准 0.08% 档；中位数 [min, max] 跨 3 个集成组——本表与上方判定文字里的方括号是跨组范围，"
              "不是 Bootstrap 区间；下方配对 Bootstrap 表的方括号才是 90% 区间）：",
              "",
              "| 账户 | 全期净夏普 | 全期累计净收益 | 生效期净夏普 | 近 10 折净夏普 | 年化换手 | 拒单笔数 |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for code in ("base", "rule", "model", "paired"):
        acc = data["p2"]["accounts"].get(code)
        if not acc:
            continue
        m, a, r = acc["median"], acc["active"], acc["recent"]
        lines.append(
            f"| {acc['label']} | {_span(m.get('sharpe'), lambda v: f'{v:.3f}')} | {_span(m.get('total_return'), lambda v: f'{v:.4f}')} | "
            f"{_span(a.get('sharpe'), lambda v: f'{v:.3f}')} | {_span(r.get('sharpe'), lambda v: f'{v:.3f}')} | {_span(m.get('turnover_annual'), lambda v: f'{v:.1f}×')} | "
            f"{_span(m.get('n_rejects'), lambda v: f'{v:.0f}')} |"
        )
    lines += ["", "P2 配对 Bootstrap（全期 / 生效期 / 近 10 折；见 `p19_p2/p2_reject_model.json`）：", "",
              "| 对照 | 区间 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] |", "| :--- | :--- | ---: | ---: |"]
    for name, label in (("model_vs_base", "③ 模型 − ① 原策略"), ("model_vs_rule", "③ 模型 − ② 纯规则"), ("paired_vs_model", "④ 配对 − ③ 模型"),
                        ("rule_vs_base", "② 纯规则 − ① 原策略")):
        for span_name, span_label in (("full", "全 21 折"), ("active", "生效期（后 17 折）"), ("recent", "近 10 折")):
            block = data["p2"]["bootstrap"].get(f"{name}_{span_name}")
            if block is None:
                continue
            lines.append(f"| {label} | {span_label} | {_ci(block.get('sharpe'))} | {_ci(block.get('total_return'), 4)} |")
    lines += ["", "## 5. G2 六项核心门槛（两套参照并列；未舍入数值）", "",
              "| 候选 | 0.08% 净夏普 | 近 10 折 | 极差 | 年化换手 | 正式参照通过 | 新基线通过 | 未过项（正式参照 / 新基线） |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for cand in data["candidates"]:
        c = promo["candidates"][cand]
        a, b = c["vs_registered"], c["vs_new_baseline"]
        lines.append(
            f"| {cand} | {_plain(a['sharpe'])} | {_plain(a['recent_sharpe'])} | {_plain(a['spread'])} | {_plain(a['turnover'], 1)}× | "
            f"{a['n_core_passed']}/6 | {b['n_core_passed']}/6 | {'、'.join(a['failed']) or '无'} / {'、'.join(b['failed']) or '无'} |"
        )
    lines += [
        "", f"正式参照 G2-0（`{REGISTERED_RUN}` 入库汇总）：净夏普 {_plain(promo['vs_registered']['sharpe'])}、近 10 折 {_plain(promo['vs_registered']['recent_sharpe'])}、"
        f"极差 {_plain(promo['vs_registered']['spread'])}。新基线 G2-0（`{RUNS['G2-0-new']}` P0 重放）：净夏普 {_plain(promo['vs_new_baseline']['sharpe'])}、"
        f"近 10 折 {_plain(promo['vs_new_baseline']['recent_sharpe'])}、极差 {_plain(promo['vs_new_baseline']['spread'])}。"
        f"正确性第 5 项（与 T3_ASVOL 的 abs(ρ) ≤ 0.20，重叠窗 2023-12 ~ 2026-05）："
        + "、".join(f"{cand} {_plain((data['correlation']['by_code'].get(cand) or {}).get('max_abs'))}" for cand in data["candidates"])
        + f"（相关性完备 = {data['correlation']['complete']}）。", "",
        "## 6. 稳健性复核（只描述：五档成本 + Maker、6 相位、三段时代、三大崩盘切片）", "",
        "基准档 0.08% 外四档的净夏普（跨组中位）：", "",
        "| 代码 | 0.05% | 0.08% | 0.10% | 0.15% | Maker | 相位中位范围 |", "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for code in ("C0-seq", "C1-fix", "C2g-fix", "C2-fix", "B1", "B2", "B3", "G2-0-new"):
        rob = data["robustness"].get(code)
        if not rob:
            continue
        c = rob["cost"]
        phases = [v for v in rob["phases"].values() if v is not None]
        rng = "-" if not phases else f"{_plain(min(phases))} ~ {_plain(max(phases))}"
        lines.append(f"| {code} | {_plain(c.get('0.0500%', {}).get('sharpe'))} | {_plain(c.get('0.0800%', {}).get('sharpe'))} | "
                     f"{_plain(c.get('0.1000%', {}).get('sharpe'))} | {_plain(c.get('0.1500%', {}).get('sharpe'))} | {_plain(c.get('maker', {}).get('sharpe'))} | {rng} |")
    lines += ["", "三段时代与三大崩盘切片（0.08% 档净夏普；跨组中位）：", "",
              "| 代码 | " + " | ".join(name.split("（")[0] for name, _, _ in c9.P13_ERAS) + " | " + " | ".join(name for name, _, _ in c9.P13_CRASHES) + " |",
              "| :--- | " + " | ".join("---:" for _ in (*c9.P13_ERAS, *c9.P13_CRASHES)) + " |"]
    for code in ("C0-seq", "C1-fix", "C2g-fix", "C2-fix", "B1", "B2", "B3", "G2-0-new"):
        rob = data["robustness"].get(code)
        if not rob:
            continue
        cells = [_plain(block["sharpe"]["median"]) for block in rob["eras"].values()] + [_plain(block["sharpe"]["median"]) for block in rob["crashes"].values()]
        lines.append(f"| {code} | " + " | ".join(cells) + " |")
    lines += ["", "## 7. 口径说明", "", *(f"- {item}" for item in data["caveats"]), ""]
    return _check_tables("\n".join(lines))


def _check_tables(text: str) -> str:
    """渲染后的自检：每张 Markdown 表格每一行的竖线数都与表头相同。"""
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("| ") and k + 1 < len(lines) and lines[k + 1].startswith("| ---"):
            width, row = line.count("|"), k
            while row < len(lines) and lines[row].startswith("|"):
                if lines[row].count("|") != width:
                    raise ValueError(f"第 {row + 1} 行的列数与表头不一致：{lines[row][:80]}")
                row += 1
    return text


__all__ = [
    "ALT_RUNS", "ALLOWED_DIFF", "BASE_TAG", "BOOT", "CANDIDATES", "CONTRASTS", "KPI_CODES", "LEVEL_LABELS", "LEVEL_TAGS", "MAIN_A", "MAIN_B",
    "OUT_DIR", "P19_CAVEATS", "P1A_CANDIDATES", "P1B_CANDIDATES", "P2_DIR", "P2_REPORT", "RECENT", "RECENT_END", "RECENT_START", "REGISTERED", "REGISTERED_RUN", "REPORT",
    "REVIEW_ACTION_LABELS", "RUNS", "STAGE", "TRAIN_CODES", "build_p19_report", "check_runs", "correlation_facts", "cost_table", "load_p0_records",
    "load_p0_replay", "p19_answers", "p19_promotion", "paired_contrast", "performance_facts", "phase_table", "recent_sharpe", "render_p19_markdown",
    "robustness_facts", "rule_daily_series", "rule_reference", "T3_MISSING_EVIDENCE", "sharpe_median", "sharpe_spread", "slice_tables", "stable_gain", "training_facts", "turnover_annual",
]
