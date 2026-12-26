"""【联合层 · 阶段二十四】横向对比（docs/PHASE24_REGISTER.md 第 5 节第 4 条、规格书第 6 节与登记文末追加记录）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* Track 0：训练内回放剥离 ``execution_watch`` 的真实数据耗时审计（``reports/indep_ai/phase24_research/track0_watch_timing.json``）；
* Track 1A：六个资金级融合格（``reports/indep_ai/phase24_research/runs/``）与触发判定 ``track1a_trigger.json``；参照取阶段二十三的入库汇总
  （``BL_28_R1`` / ``BL_B2_R1`` / ``REGIME_A`` / ``REGIME_D`` / ``L_PM`` / ``M0_v2`` / ``L0_v2``）；
* Track 1B：``p24_mlp_cs_attn``、``p24_blend_lgbm_csattn`` 两场入库汇总与叠加格 ``p24_blend_csattn_reg_d``，对照 ``M0_v2`` / ``G3F3``；
* Track 2：分支柱因果三分位审计与触发判定（``reports/portfolio/phase24_t3_regime/``）、两场叠加运行与参照 ``p23_ref_t3_dev`` 的入库汇总；
* Track 3：六场必跑联合运行的入库汇总（``reports/joint/p24_q_*/``）。

读任何汇总之前先核登记（配置快照的键、规则、预测文件的 SHA-256、轧差与撮合模型的披露）；带日收益序列的档逐档由日收益重算指标、
账务恒等式误差上限 1e-9、轧差恒等式上限 1e-13、每条序列的日历与末日不晚于 2026-05-31（``sealed`` 只由这些实际核验记录产出）。
判决全部是纯函数：两个条件触发（K8 / K16）的复核、联合账户 ``Q_v2`` 的晋级门槛（登记第 5 节第 3 条）、独立 AI 线候选的 G2 六项
（两套参照并列，复用阶段二十三的判定）与第七项观察门槛。条件触发的联合运行未触发却落了盘即拒绝。

入口 ``scripts/compare_phase24.py``；产出 ``reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}``。
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import DEV_SEALED_FROM, REPO_ROOT
from ..indep_ai import backtester as bt
from ..indep_ai import batch2_features as b2f
from ..indep_ai import cells as ce
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p22 as c22
from ..indep_ai import compare_p23 as c23
from ..indep_ai import compare_p9 as c9
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..indep_ai import pipeline as ai
from ..indep_ai.report import jsonable
from ..judge import metrics as mt
from . import quad_p24 as q24
from . import quad_pillar as qp
from . import quad_pipeline as qd
from . import report as qr

__all__ = [
    "OUT_DIR", "STAGE", "build_p24_report", "joint_promotion", "k16_thresholds", "k16_verdict", "load_matrix", "p24_answers", "p24_decisions",
    "track1a_contrasts", "track1b_contrasts", "track3_contrasts",
]

STAGE = "阶段二十四 联合统一账户 Q_v2、跨支柱内部轧差、规则体制体检与横截面注意力探索 · 横向对比"
OUT_DIR = "reports/joint/phase24_joint_v2_and_cs_attn"
JOINT_DIR = "reports/joint"
PORTFOLIO_DIR = "reports/portfolio"
MATRIX_PATH = ce.P24_MATRIX_PATH
MATRIX23_PATH = "docs/phase23_matrix.yaml"
RESEARCH_DIR = ce.P24_OUT_DIR
TIMING_JSON = "track0_watch_timing.json"
TRIGGER1A_JSON = ce.P24_TRIGGER_FILE
RULE_AUDIT_DIR = "reports/portfolio/phase24_t3_regime"
PILLAR_AUDIT_JSON, RULE_TRIGGER_JSON = "pillar_regime_audit.json", "trigger.json"
REPORT = "comparison"
BASE_TAG: str = c20.BASE_TAG
STRESS_TAG = c23.STRESS_TAG
STRESS_LEVEL = 0.0015
MAKER_TAG = str(bt.MAKER)
TAKER_TAGS: tuple[str, ...] = tuple(tag for tag in c20.LEVEL_TAGS if tag != MAKER_TAG)
JOINT_TAGS: tuple[str, ...] = (BASE_TAG, STRESS_TAG, MAKER_TAG)
LEVEL_TAGS: tuple[str, ...] = c20.LEVEL_TAGS
BOOT: dict[str, Any] = dict(c20.BOOT)
GROUPS: tuple[str, ...] = c23.GROUPS
ENSEMBLE = c23.ENSEMBLE
TIER_DB03 = c23.TIER_DB03
RECENT: str = c20.RECENT
DSR_PASS = float(dsr.DSR_PASS)
PHASE_FLOOR_TARGET = c23.PHASE_FLOOR_TARGET
IDENTITY_TOL = 1e-9  # 账务恒等式误差的上限（登记第 5 节第 5 条：≥ 1e-9 即中止）
NETTING_TOL = float(qp.NETTING_TOL)
METRIC_TOL = 1e-9  # 由日收益重算的指标与入库汇总的上限
POOL_KEYS: tuple[str, ...] = c21.POOL_KEYS
POOL_UNTIL = "阶段二十四"  # 第七项的试验池只计本阶段及更早入库的运行
NEFF_BASELINE = 2.78  # 任务书第 0 节与规格书第 3.2 节引用的「2.78」
DEV_END_TEXT, SEAL_TEXT = "2026-05-31 23:00:00", "2026-06-01 00:00:00"
DEV_END_ISO = "2026-05-31T23:00:00+00:00"
AI_WINDOW = {"start": c9.P13_DEV_START, "end": c9.P13_DEV_END, "n_folds": c9.P13_N_FOLDS}
JOINT_OOS: tuple[str, str] = ("2023-12-01T00:00:00+00:00", DEV_END_ISO)
JOINT_DAYS = 913
JOINT_CALENDAR: tuple[str, ...] = tuple(c22.DEV_CALENDAR[-JOINT_DAYS:])  # 纯开发窗 = 21 折开发验证窗的尾部 913 天
MARGIN_GUARD = {"mode": "all_perp_deleverage", "trigger_leverage": 2.5, "target_leverage": 2.0}
AI_RULE_PRESETS: dict[str, dict[str, Any]] = {  # K19：联合 AI 段的三套规则（P0 开关 / Regime / D 路径）
    "a3_legacy": {"switches": False, "regime": "off", "resize": None},
    "p23_db03_a": {"switches": True, "regime": "off", "resize": None},
    "p23_db03_d_r0def": {"switches": True, "regime": "defensive", "resize": 0.5},
}
AI_BUDGET_KEYS: tuple[str, ...] = ("target_vol_ann", "max_single_weight", "max_gross_leverage", "net_exposure_cap", "portfolio_vol_target_ann")
PROMOTION: dict[str, float] = {  # 登记第 5 节第 3 条：联合账户 Q_v2 候选晋级研发主力原型的门槛（纯开发窗评估）
    "delta_sharpe_008_min": 0.15, "abs_sharpe_008_min": 1.60, "max_drawdown_cap": 0.15, "mdd_worsening_cap": 0.015,
    "sharpe_015_min": 1.40, "min_margin_ratio_floor": 0.35,
}
PROMOTION_ITEMS: tuple[tuple[str, str], ...] = (
    ("a", "(a) 0.08% 档跨组中位净夏普对基线的提升 ≥ +0.15 且绝对值 ≥ 1.60"),
    ("b", "(b) 日线最大回撤 ≤ 15% 且相对基线的恶化 ≤ 1.5 个百分点"),
    ("c", "(c) 0.15% 压力档净夏普 ≥ 1.40"),
    ("d", "(d) 降杠杆触发次数不高于基线，或各集成组最低保证金率 ≥ 35%"),
    ("e", "(e) Gate 1 v4 干净检出 0 fail / 0 error / 0 skip 且封存零越界"),
)

# Track 1B：代号 → 运行名 / 格
CS_CODE, BLEND_CODE, OVERLAY_CODE = "CS_ATTN", "BL_L_CS", "CS_REG_D"
CS_RUN, BLEND_RUN = "p24_mlp_cs_attn", "p24_blend_lgbm_csattn"
OVERLAY_CELL = ce.P24_BLEND_CELL
CS_PARAMS = 31_781
P24_RUNS: dict[str, str] = {CS_CODE: CS_RUN, BLEND_CODE: BLEND_RUN}
BLEND_SIDES: tuple[str, str] = ("p23_lgbm_base_v2", CS_RUN)
AI_CANDIDATES: tuple[str, ...] = (CS_CODE, BLEND_CODE, OVERLAY_CODE)
CODE_LABELS: dict[str, str] = {
    CS_CODE: f"{CS_RUN}（31,781 参数的横截面注意力多任务网络，单时点成本感知）",
    BLEND_CODE: f"{BLEND_RUN}（L0_v2 + CS_ATTN 的截面 Z-score 50 / 50 融合）",
    OVERLAY_CODE: f"{OVERLAY_CELL}（BL_L_CS + R0_DEF + D 路径）",
}
CORR_CODES: tuple[str, ...] = ("L0_v2", "M0_v2", CS_CODE)

# 阶段二十三的入库参照（本报告只读它们的汇总，核对走阶段二十三的同一道闸）
REF_RUNS: dict[str, str] = {
    "L0_v2": "p23_lgbm_base_v2", "M0_v2": "p23_mlp_base_v2", "L_PM": "p23_lgbm_pm", "BL_28_R1": "p23_blend_base_v2_r1", "BL_B2_R1": "p23_blend_b2_r1",
}
P23_BLENDS: tuple[str, ...] = ("p23_blend_base_v2_r1", "p23_blend_base_v2_r2", "p23_blend_b2_r1", "p23_blend_b2_r2")
G3F3_CODE, G3F3_RUN = "G3F3", "p21_g03_f03"
REGISTERED, REGISTERED_RUN = c23.REGISTERED, c23.REGISTERED_RUN
NEW_BASELINE, NEW_BASELINE_RUN = "G2-0-new", "p18_or_g2_0"

# Track 1A：四个连续数量格与两个 1,000 U 受限格
T1A_CONTINUOUS: tuple[str, ...] = ("p24_cap_28_a", "p24_cap_b2_a", "p24_cap_b2_d", "p24_cap_b2_reg_d")
T1A_LABELS: dict[str, str] = {
    "p24_cap_28_a": "L0_v2 + M0_v2（A）", "p24_cap_b2_a": "L_PM + M0_v2（A）", "p24_cap_b2_d": "L_PM + M0_v2（D，0.5）",
    "p24_cap_b2_reg_d": "L_PM + M0_v2（D，0.5）+ R0_DEF", "p24_cap_b2_d_k1000_u5": "L_PM + M0_v2（D，0.5），1,000 U / 5 U",
    "p24_cap_b2_d_k1000_u10": "L_PM + M0_v2（D，0.5），1,000 U / 10 U",
}
REF_LABELS: dict[str, str] = {
    "BL_28_R1": "L0_v2 + M0_v2 的分数级 Z-score 融合（A）", "BL_B2_R1": "L_PM + M0_v2 的分数级 Z-score 融合（A）",
    "REGIME_A": "胜出融合 + R0_DEF（A）", "REGIME_D": "胜出融合 + R0_DEF（D，0.5）", "L_PM": "LightGBM + Pack P / M（单腿）", "M0_v2": "多任务 MLP 28 维（单腿）",
}

# Track 2
RULE_REF = c9.P23_RULE_RUN
RULE_RUNS: dict[str, str] = {"REG_CTA": "p24_t3_reg_cta", "REG_DIR": "p24_t3_reg_dir"}
RULE_LABELS: dict[str, str] = {"p24_t3_reg_cta": "defensive × [cta]", "p24_t3_reg_dir": "defensive × [cta, oi_rev]"}
RULE_TARGETS: dict[str, list[str]] = {"p24_t3_reg_cta": ["cta"], "p24_t3_reg_dir": ["cta", "oi_rev"]}
RULE_TRIGGER_RUN = "p24_q_t3reg_regd_10_net"
K16_PATTERN = r"delta_sharpe_008 > ([0-9.]+) and mdd_worsening <= ([0-9.]+) and delta_sharpe_015 > ([0-9.]+)"
PILLARS: tuple[tuple[str, str], ...] = (("total", "总账户"), ("cta", "CTA"), ("carry", "Carry"), ("oi", "OI_Rev"))
BUCKETS: tuple[str, ...] = ("low", "mid", "high", "na")
BUCKET_LABELS: dict[str, str] = {"low": "低", "mid": "中", "high": "高", "na": "无因果分位"}

# Track 3：六场必跑联合运行
CODE_OF_JOINT: dict[str, str] = {
    "p24_q_base_a3": "BASE_A3", "p24_q_bl28_06": "BL28_06", "p24_q_regd_06": "REGD_06",
    "p24_q_regd_10": "REGD_10", "p24_q_regd_10_net": "REGD_10_NET", "p24_q_regd_10_net_mk": "REGD_10_NET_MK",
}
BASE_JOINT = "p24_q_base_a3"
NETTING_RUN, BAR_TOUCH_RUN = "p24_q_regd_10_net", "p24_q_regd_10_net_mk"
CONDITIONAL_JOINT: tuple[str, ...] = ("p24_q_capb2_10_net", RULE_TRIGGER_RUN)
PILLAR_KEYS: tuple[str, ...] = ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl", "fees_total", "funding_net_total")
NETTING_KEYS: tuple[str, ...] = (
    "netting_fee_rebate", "netting_notional_saved", "netting_share_of_fees", "netting_n_hours_with_netting", "netting_n_symbol_hours", "netting_identity_error",
)
MAKER_LEGS: tuple[tuple[str, str], ...] = (*qr.PILLAR_NAMES, ("total", "四腿合计"))

P24_CAVEATS: tuple[str, ...] = (
    "Track 1A 的预算缩放、同小时决策与波动缩放口径（登记 K3 ~ K5）是工程侧为落地而取的，尚待研发团队确认；两条腿在同一决策时点同时、独立决策。",
    "K18 的两处登记勘误见登记文末追加记录：第一道闸允许不同的第四个键是 folds.fit_start（与 data.start 同步后移），第二道闸在预测源自己的数据世界上核对。",
    "联合 AI 段没有连续数量路径的事后敞口观测，不写 execution_watch（登记 K19）；阶段二十三的格是 true。",
    "联合账户的夏普、回撤与配对区间都在纯开发窗 2023-12 ~ 2026-05（913 天）的账户日收益上计算，与独立 AI 线 21 折窗的数字不可直接比较；"
    "配对区间没有「近 10 折」子段（整个纯开发窗就是近期段）。",
    "Track 2 的三分位表是纯只读诊断，不用于改写规则符号或调参；两场叠加运行只有汇总指标，没有入库的日收益序列，不做配对 Bootstrap。",
    "全部判决只描述；联合账户的晋级门槛只在纯开发窗上评估，本阶段绝不解封 2026-06-01 起的封存盲测集与实盘前瞻封存区。",
)


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX_PATH).read_text(encoding="utf-8"))


def load_matrix23(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX23_PATH).read_text(encoding="utf-8"))


def boot_settings(boot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    source = BOOT if boot is None else boot
    return {key: float(value) if key == "confidence" else int(value) for key, value in source.items()}


def _median(values: Sequence[Any]) -> float | None:
    clean = [float(value) for value in values if value is not None and not (isinstance(value, float) and np.isnan(value))]
    return float(np.median(clean)) if clean else None


def _close(left: Any, right: Any, tol: float = METRIC_TOL) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tol


def _num(value: Any, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return format(float(value), f"+.{digits}%") if signed else format(float(value), f".{digits}%")


def _int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def _spread(block: Mapping[str, Any] | None, digits: int = 3) -> str:
    """跨集成组的 ``{median, min, max}``：中位数 [最小, 最大]。"""
    if not block or block.get("median") is None:
        return "—"
    return f"{_num(block['median'], digits)} [{_num(block['min'], digits)}, {_num(block['max'], digits)}]"


def _ci(block: Mapping[str, Any], digits: int = 3) -> str:
    low, high = block.get("ci_low"), block.get("ci_high")
    return "—" if low is None or high is None else f"[{float(low):+.{digits}f}, {float(high):+.{digits}f}]"


def _verdict(block: Mapping[str, Any]) -> str:
    """配对区间的读法：不含 0 记「区间不含 0」，跨 0 记「证据不足（区间跨 0）」。"""
    return "区间不含 0" if block.get("excludes_zero") else "证据不足（区间跨 0）"


def _yes(flag: bool | None) -> str:
    return "—" if flag is None else ("通过" if flag else "未过")


def _label(code: str) -> str:
    """对象代号带说明：先取本轮入库运行的说明，再取参照的说明；两边都没有登记说明时只写代号（不留空括号）。"""
    text = CODE_LABELS.get(code) or REF_LABELS.get(code)
    return f"{code}（{text}）" if text else code


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], *, left: int = 1) -> list[str]:
    """Markdown 表：前 ``left`` 列左对齐，其余右对齐。"""
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


# --------------------------------------------------------------------------------------
# 读入与核对：先核登记，再读字节
# --------------------------------------------------------------------------------------
def joint_expectations(matrix: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """矩阵 ``track3_joint_q_v2`` 的六场必跑 + 两场条件运行 → 每场登记的 AI 源、AI 规则、预算档、轧差与 Maker 模型。"""
    block = matrix["track3_joint_q_v2"]
    presets = {str(key): {name: float(value) for name, value in item.items()} for key, item in block["budget_presets"].items()}
    out: dict[str, dict[str, Any]] = {}
    for item in (*block["mandatory_runs"], *block["conditional_runs"]):
        source = item["ai_source"]
        out[str(item["id"])] = {
            "ai_sources": [str(name) for name in (source if isinstance(source, list) else [source])],
            "ai_rules": None if item.get("ai_rules") is None else str(item["ai_rules"]), "budget": presets[str(item["ai_budget"])], "budget_name": str(item["ai_budget"]),
            "netting": bool(item["internal_netting"]), "maker": str(item["maker_fill_model"]),
            "conditional": item in block["conditional_runs"], "rule": str(item["rule"]),
        }
    if set(out) != {*CODE_OF_JOINT, *CONDITIONAL_JOINT}:
        raise ValueError(f"矩阵登记的联合运行 {sorted(out)} 与本模块登记的不同")
    return out


def _joint_seal_record(label: str, right_edge: Any, series: Sequence[tuple[str, Sequence[Any], Sequence[Any], Any]]) -> dict[str, Any]:
    """联合层一份输入的封存核验记录（与阶段二十二 ``compare_p22._seal_record`` 同构，日历换成纯开发窗的 913 天）。"""
    if right_edge is None or datetime.fromisoformat(str(right_edge)) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的右端 {right_edge} 越过了封存起点，或没有登记可核验的右端")
    if not series:
        raise ValueError(f"{label} 没有任何逐组逐档的日收益序列，封存核验漏检")
    ends: list[str] = []
    for name, dates, returns, total in series:
        days = [str(day)[:10] for day in dates]
        if len(returns) != len(days):
            raise ValueError(f"trailing_zero：{name} 的日收益 {len(returns)} 个与日期 {len(days)} 个不是一对一")
        if days != list(JOINT_CALENDAR):
            raise ValueError(f"{name} 的日收益日历不是纯开发窗的 {JOINT_DAYS} 天（{days[:1]} ~ {days[-1:]}，{len(days)} 天）")
        values = np.asarray(returns, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} 的日收益含 NaN / Inf")
        compounded = float(np.prod(1.0 + values)) - 1.0
        if ec._blank(total) or abs(compounded - float(total)) > c22.COMPOUND_TOL:
            raise ValueError(f"{name} 的日收益复利总收益 {compounded!r} 与入库的 {total!r} 对不上")
        ends.append(days[-1])
    return {"label": label, "right_edge": str(right_edge)[:10], "n_series": len(series), "max_end": max(ends)}


def monthly_turnover(leg: Any) -> float | None:
    """AI 腿的年化单边换手 = 12 × 月均单边换手（与独立 AI 线的「年化单边换手」同一口径）。"""
    monthly = leg("turnover", "monthly_one_way_turnover")
    return None if monthly is None else 12.0 * float(monthly)


def joint_view(summary: Mapping[str, Any], tag: str = BASE_TAG) -> dict[str, Any]:
    """一场联合运行在某一档的视图（跨集成组中位数 + 逐组日收益），供配对 Bootstrap 与主表使用。"""
    units = [str(unit) for unit in summary["units"]]
    blocks = {unit: summary["groups"][unit]["levels"][tag] for unit in units}

    def med(key: str, section: str = "metrics") -> float | None:
        return _median([blocks[unit][section].get(key) for unit in units])

    def leg(key: str, inner: str, default: Any = None) -> float | None:
        return _median([((blocks[unit].get("ai_leg") or {}).get(key) or {}).get(inner, default) for unit in units])

    sharpes = [blocks[unit]["metrics"].get("sharpe") for unit in units]
    return {
        "run_id": str(summary["run_id"]), "tag": tag, "groups": units,
        "daily": {unit: ([str(day) for day in blocks[unit]["daily"]["dates"]], [float(value) for value in blocks[unit]["daily"]["returns"]]) for unit in units},
        "sharpe": med("sharpe"), "spread": None if any(value is None for value in sharpes) else max(sharpes) - min(sharpes),
        "group_sharpes": dict(zip(units, sharpes, strict=True)),
        "ann_return": med("ann_return"), "ann_vol": med("ann_vol"), "total_return": med("total_return"), "max_drawdown": med("max_drawdown"),
        "sortino": med("sortino"), "calmar": med("calmar"), "win_rate": med("win_rate"),
        "min_margin_ratio": med("min_margin_ratio", "account"), "group_min_margin_ratio": {unit: blocks[unit]["account"].get("min_margin_ratio") for unit in units},
        "n_triggers": med("deleverage_n_triggers", "account"), "group_triggers": {unit: blocks[unit]["account"].get("deleverage_n_triggers") for unit in units},
        "max_perp_gross_leverage": med("max_perp_gross_leverage", "account"), "hours_above_cap": med("hours_perp_gross_above_cap", "account"),
        "pillars": {key: med(key, "pillars") for key in PILLAR_KEYS},
        "n_trades": {name: _median([blocks[unit]["n_trades"].get(name) for unit in units]) for name in ("cta", "carry", "oi", "ai")},
        "ai_leg": {"net": leg("pnl", "net"), "turnover": monthly_turnover(leg), "attributed_sharpe": leg("attributed", "sharpe"),
                   "max_mtm_leverage": _median([(blocks[unit].get("ai_leg") or {}).get("max_mtm_leverage") for unit in units])},
    }


def check_joint_run(root: Path, run_id: str, expected: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口、AI 源与规则、预算档、轧差与 Maker 模型的披露、配置快照里的两个新键与
    保证金警戒、逐组逐档的日历 / 指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P24 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十四联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    if [str(unit) for unit in summary["units"]] != list(GROUPS):
        raise ValueError(f"{label} 的重复单元 {summary['units']!r} 不是 {list(GROUPS)}")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != JOINT_OOS or int(window["n_days"]) != JOINT_DAYS:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的纯开发窗")
    if str(window["panel_end"]) > DEV_END_ISO or str(data["end"]) > DEV_END_ISO:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    ai_block = summary["ai"]
    provenance = ai_block["reused_predictions_from"]
    if not ai_block.get("enabled") or ai_block.get("group_preds_mode") != q24.GROUP_MODE:
        raise ValueError(f"{label} 的 AI 腿没有按组级预测尾部子窗闸读取（group_preds_mode = {ai_block.get('group_preds_mode')!r}）")
    if (str(provenance.get("run_id")) not in expected["ai_sources"] or provenance.get("mode") != q24.GROUP_MODE or provenance.get("sha256_pinned") is not True
            or int(provenance.get("n_folds") or 0) != 10 or int(provenance.get("fold_offset") or 0) != 11):
        raise ValueError(f"{label} 的 AI 预测源 / 子窗闸登记与矩阵不符：{provenance.get('run_id')!r} / {provenance.get('mode')!r}")
    budget = expected["budget"]
    if any(not _close(ai_block["budget"].get(key), value, 1e-12) for key, value in budget.items()):
        raise ValueError(f"{label} 的 AI 风险预算 {ai_block['budget']} 不是登记的 {expected['budget_name']} 档 {budget}")
    trading = ai_block["trading"]
    preset = AI_RULE_PRESETS.get(expected["ai_rules"])
    if preset is None:
        raise ValueError(f"{label} 的 AI 规则 {expected['ai_rules']!r} 不在登记的三套规则里")
    switches = {key: trading.get(key) for key in c22.P0_SWITCHES}
    if any(bool(value) is not preset["switches"] for value in switches.values()):
        raise ValueError(f"{label} 的统一 P0 执行开关 {switches} 与规则 {expected['ai_rules']} 不符")
    if trading.get("regime_scale_mode") != preset["regime"] or trading.get("resize_fraction") != preset["resize"] or trading.get("execution_watch") is not False:
        raise ValueError(f"{label} 的 Regime / D 路径 / execution_watch 与规则 {expected['ai_rules']} 不符（K19：联合 AI 段不写 execution_watch）")
    if (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])) != TIER_DB03:
        raise ValueError(f"{label} 的 AI 执行档 {(trading['entry_thresh'], trading['exit_thresh'], trading['rebalance_deadband'])} 不是 db03")
    if trading.get("signal_mode") != "cs_demean" or trading.get("weight_state_mode") != "mtm" or int(trading.get("decision_hours") or 0) != 24:
        raise ValueError(f"{label} 的 AI 交易映射不是阶段十的（cs_demean / mtm / 24H 决策）")
    if any(not _close(trading.get(key), value, 1e-12) for key, value in budget.items()):
        raise ValueError(f"{label} 汇总里登记的 AI 规则预算键与 {expected['budget_name']} 档不符")
    cost = summary["cost"]
    if not _close(cost["fee_perp_one_way"], 0.0008, 1e-12) or [float(value) for value in cost["stress_levels"]] != [0.0005, 0.0008, 0.001, 0.0015]:
        raise ValueError(f"{label} 的成本档不是登记的四档 Taker（基准 0.08%）")
    netting, maker = summary.get("netting"), summary.get("maker_fill_model")
    if (netting is not None) is not expected["netting"]:
        raise ValueError(f"{label} 的轧差披露{'有' if netting is not None else '没有'}，矩阵登记的是 internal_netting = {expected['netting']}")
    if (maker is not None) is not (expected["maker"] != qp.MAKER_IDEAL) or (maker is not None and maker.get("model") != expected["maker"]):
        raise ValueError(f"{label} 的 Maker 撮合模型披露与矩阵登记的 {expected['maker']!r} 不符")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    if bool(snapshot.get("internal_netting", False)) is not expected["netting"] or snapshot.get("maker_fill_model", qp.MAKER_IDEAL) != expected["maker"]:
        raise ValueError(f"{label} 的配置快照里轧差 / Maker 撮合模型的登记与矩阵不符")
    guard = snapshot.get("margin_guard") or {}
    if guard.get("mode") != MARGIN_GUARD["mode"] or any(not _close(guard.get(key), value, 1e-12) for key, value in MARGIN_GUARD.items() if key != "mode"):
        raise ValueError(f"{label} 的保证金警戒 {guard!r} 不是登记的 all_perp_deleverage（2.5× 触发、减到 2.0×）")
    identity = netting_error = 0.0
    verified = 0
    for unit in GROUPS:
        for tag in LEVEL_TAGS:
            block = summary["groups"][unit]["levels"][tag]
            name = f"{label} 的 {unit} 组 {tag} 档"
            values = np.asarray(block["daily"]["returns"], dtype=float)
            base = mt.performance_metrics(values, 365)
            recomputed = {key: float(base[key]) for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")}
            recomputed["total_return"] = float(np.cumprod(1.0 + values)[-1] - 1.0)
            gaps = {key: abs(value - float(block["metrics"][key])) for key, value in recomputed.items()
                    if np.isfinite(value) and np.isfinite(float(block["metrics"][key]))}
            if not gaps or not max(gaps.values()) <= METRIC_TOL:
                raise ValueError(f"{name} 的登记指标与由日收益重算的相差 {max(gaps.values()):.3e}（上限 {METRIC_TOL:.0e}）")
            verified += 1
            account = block["account"]
            identity = max(identity, float(account.get("max_attribution_error") or 0.0))
            if netting is not None:
                netting_error = max(netting_error, float(account.get("netting_identity_error") or 0.0))
            if maker is not None and tag == MAKER_TAG and set(block.get("maker_fill_model") or {}) != {leg for leg, _ in MAKER_LEGS}:
                raise ValueError(f"{name} 没有逐腿的触价撮合披露")
    if identity > IDENTITY_TOL:
        raise ValueError(f"{label} 的四支柱账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    if netting is not None and netting_error > NETTING_TOL:
        raise ValueError(f"{label} 的轧差恒等式最大误差 {netting_error:.3e} 超过 {NETTING_TOL:.0e}")
    if max(float((summary["groups"][unit]["levels"][BASE_TAG].get("ai_leg") or {}).get("identity_error") or 0.0) for unit in GROUPS) > IDENTITY_TOL:
        raise ValueError(f"{label} 的 AI 腿账务恒等式误差超过 {IDENTITY_TOL:.0e}")
    seals.append(_joint_seal_record(label, window["oos_end"], [
        (f"{label} 的 {unit} 组 {tag} 档", summary["groups"][unit]["levels"][tag]["daily"]["dates"], summary["groups"][unit]["levels"][tag]["daily"]["returns"],
         summary["groups"][unit]["levels"][tag]["metrics"]["total_return"])
        for unit in GROUPS for tag in LEVEL_TAGS
    ]))
    for tag in LEVEL_TAGS:  # 跨组汇总 = 逐组的中位数
        for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown"):
            if not _close(summary["aggregate"]["levels"][tag][key]["median"], _median([summary["groups"][unit]["levels"][tag]["metrics"][key] for unit in GROUPS]), 1e-12):
                raise ValueError(f"{label} 的 {tag} 档 {key} 跨组中位数与逐组不符")
    return {
        "identity": identity, "netting_identity": None if netting is None else netting_error, "n_verified": verified,
        "ai_source": expected["ai_sources"][0], "ai_rules": expected["ai_rules"], "budget": expected["budget_name"], "netting": expected["netting"],
        "maker": expected["maker"], "n_days": int(window["n_days"]),
    }


def joint_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场联合运行主表之外的事实：各成本档的轧差返还 / 节省名义 / 占比（跨组中位数 [最小, 最大]）与 Maker 档逐腿的触价撮合披露。"""
    netting, maker = summary.get("netting"), summary.get("maker_fill_model")
    symbol_hours = None if netting is None else {
        tag: _median([summary["groups"][unit]["levels"][tag]["account"].get("netting_n_symbol_hours") for unit in summary["units"]]) for tag in LEVEL_TAGS
    }
    return {
        "netting": None if netting is None else {tag: {**{key: netting[tag].get(key) for key in NETTING_KEYS}, "netting_n_symbol_hours": symbol_hours[tag]} for tag in LEVEL_TAGS},
        "maker": None if maker is None else {"model": maker["model"], "units": {unit: maker["units"][unit] for unit in summary["units"]}},
    }


def taker_tiers_identical(modelled: Mapping[str, Any], ideal: Mapping[str, Any]) -> dict[str, Any]:
    """K21：触价撮合模型只在 Maker 档生效——带模型的那一场的四个 Taker 档必须与同配置、ideal 模型的那一场逐位相同（日收益、指标与轧差披露）。"""
    equal: dict[str, bool] = {}
    for tag in TAKER_TAGS:
        same = all(
            modelled["groups"][unit]["levels"][tag]["daily"] == ideal["groups"][unit]["levels"][tag]["daily"]
            and modelled["groups"][unit]["levels"][tag]["metrics"] == ideal["groups"][unit]["levels"][tag]["metrics"]
            for unit in GROUPS
        )
        equal[tag] = bool(same and modelled["netting"][tag] == ideal["netting"][tag])
    return {"equal": all(equal.values()), "by_tier": equal}


def p24_cells(matrix: Mapping[str, Any]) -> list[Any]:
    """本报告要读的七个格：Track 1A 的六个资金级融合格 + Track 1B 的一个叠加格。"""
    return [*ce.p24_all_cells(matrix), ce.p24_blend_cell(matrix)[0]]


def load_cells24(root: Path, cells: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Phase 24 零重训格的入库汇总（格 → ``summary.json``）：任何一格不是 completed 即拒绝；格目录里出现登记之外的格也拒绝。"""
    runs = root / ce.P24_RUNS_DIR
    for cell in cells:
        state = ce.cell_state(runs / cell.id)
        if state["state"] != ce.STATE_COMPLETED:
            raise FileNotFoundError(f"格 {cell.id} 的落盘状态是 {state['state']}（{state.get('marker')}），不是 {ce.STATE_COMPLETED}：不读取它的汇总")
    summaries: dict[str, dict[str, Any]] = {}
    for cell in cells:
        summary = ec._read_summary(runs / cell.id / "summary.json")
        if str(summary.get("cell")) != cell.id:
            raise ValueError(f"格 {cell.id} 的汇总 cell 是 {summary.get('cell')!r}")
        summaries[cell.id] = summary
    extra = sorted({path.name for path in runs.iterdir() if path.is_dir()} - set(summaries))
    if extra:
        raise FileNotFoundError(f"格目录里多出登记之外的格：{extra}")
    return summaries


def check_cell24(
    root: Path, matrix: Mapping[str, Any], matrix23: Mapping[str, Any], cell: Any, summary: Mapping[str, Any], seals: list[dict[str, Any]],
) -> dict[str, Any]:
    """一个 Phase 24 格的登记核对（任何一项不符即报错）：窗口 / 阶段 / 路径 / 模式、规则与登记格定义逐键相同、集成组与成本档、恒等式、
    逐档指标重算、封存核验记录、全账户事后敞口观测齐全、两条腿（或叠加的预测源）的预测文件 SHA-256 与格汇总登记的相同。"""
    label = f"格 {cell.id}"
    blend_kind = getattr(cell, "leg_a", None) is not None
    window = summary["window"]
    if (c22._day(window["start"]), c22._day(window["end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"{label} 的窗口 {window['start']} ~ {window['end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if summary.get("stage") != ce.P24_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P24_STAGE!r}")
    wanted = {"track": "1a" if blend_kind else "1b", "kind": "capital_blend" if blend_kind else "blend_overlay", "path": cell.path, "mode": cell.mode,
              "defillama_lag": int(cell.defillama_lag), "constrained": cell.constrained}
    for key, value in wanted.items():
        if summary.get(key) != value:
            raise ValueError(f"{label} 汇总的 {key} 是 {summary.get(key)!r}，登记格是 {value!r}")
    switches = summary["switches"]
    if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != "cs_demean" or switches.get("weight_state_mode") != "mtm":
        raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是阶段十的）：{switches}")
    rules = ce.p24_rules(root, matrix, cell) if blend_kind else ce.p23_rules(root, matrix23, cell)
    expected = jsonable(ce._rules_dict(rules))
    landed = summary["rules"]
    unknown = sorted(set(landed) - set(expected))
    differ = [key for key, value in landed.items() if key in expected and value != expected[key]]
    if unknown or differ:
        raise ValueError(f"{label} 登记的规则与登记格定义算出的不同（多出 {unknown}，不同 {differ}）")
    single = cell.constrained
    tags = [BASE_TAG] if single else list(LEVEL_TAGS)
    groups = list(summary["groups"])
    c22.check_groups(label, groups, GROUPS)
    c22.check_cost_tiers(label, summary["cost"], tags)
    for group in groups:
        c22.require_series(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags)
    if blend_kind:
        block = summary["identity"]
        if block.get("passed") is not True or float(block.get("max_error", 1.0)) > IDENTITY_TOL or float(block.get("max_sub_identity_error", 1.0)) > IDENTITY_TOL:
            raise ValueError(f"{label} 的资金级融合账务恒等式没有通过：{block}")
        identity = max(float(block["max_error"]), float(block["max_sub_identity_error"]))
    else:
        identity = max(c22._identity_error(summary["groups"][g]["levels"][t], f"{label} 的 {g} / {t} 档", float(summary["capital"])) for g in groups for t in tags)
        if identity > IDENTITY_TOL:
            raise ValueError(f"{label} 的账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    seals.append(c22._seal_record(
        label, window["end"],
        [(f"{label} 的 {group} 组 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return"))
         for group in groups for tag in tags for block in (summary["groups"][group]["levels"][tag],)],
    ))
    verified = sum(c22.verify_tier_metrics(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags) for group in groups)
    watch = {group: block.get("exposure_watch") for group, block in summary["execution"].items()} if single else summary.get("execution_watch") or {}
    if set(watch) != set(GROUPS) or not all((watch[group] or {}).get("observed") for group in groups):
        raise ValueError(f"{label} 没有逐组的全账户事后敞口观测（execution_watch）")
    if blend_kind:
        if summary.get("legs") != {"a": cell.leg_a, "b": cell.leg_b}:
            raise ValueError(f"{label} 的两条腿 {summary.get('legs')} 与登记格不同")
        for leg in summary["legs"]:
            for group, digest in ((summary.get("prediction_sha256") or {}).get(leg) or {}).items():
                path = root / summary["predictions"][leg] / f"predictions_{group}.parquet"
                if not path.exists() or ai.sha256_file(path) != digest:
                    raise ValueError(f"{label} 的 {leg} 腿 {summary['legs'][leg]} 的 {group} 组预测文件与汇总登记的 SHA-256 对不上：{path.as_posix()}")
    else:
        source, alt = ce.p23_prediction_source(root, matrix23, cell)
        prefix = "predictions_alt_" if alt else "predictions_"
        for group in groups:
            path = source / f"{prefix}{group}.parquet"
            if not path.exists() or ai.sha256_file(path) != (summary.get("prediction_sha256") or {}).get(group):
                raise ValueError(f"{label} 的 {group} 组预测文件与汇总登记的 SHA-256 对不上：{path.as_posix()}")
    if cell.mode != b2f.REGIME_OFF:
        block = summary.get("regime") or {}
        if block.get("code") != bt.REGIME_CODE[cell.mode] or int(block.get("defillama_lag") or 0) != int(cell.defillama_lag):
            raise ValueError(f"{label} 的 Regime 登记与格定义不同：{block.get('code')} / T−{block.get('defillama_lag')}")
    return {"identity": identity, "n_verified": verified, "path": cell.path, "mode": cell.mode}


def check_run24(root: Path, run_id: str, summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场 Phase 24 入库运行的登记核对：集成组 / 成本档 / 逐档指标重算 / 恒等式 / 封存（:func:`compare_p22.check_run_series`）之上，再核配置快照的
    登记键（strict_v2、统一 P0 基线、execution_watch、db03 执行档、模型类别与常数、融合场的两个源）。"""
    label = f"运行 {run_id}"
    blend = run_id == BLEND_RUN
    identity, seal, verified = c22.check_run_series(run_id, summary, GROUPS, label)
    seals.append(seal)
    flat = c20._snapshot_flat(root, run_id)
    want: dict[str, Any] = {
        "run.name": run_id, "model.params.boundary_version": "strict_v2", "run.fold_cache": True, "trading.execution_watch": True,
        "trading.weak_entry_filter_quantile": 0.0, "data.end": DEV_END_TEXT, "data.sealed_from": SEAL_TEXT, "run.ensemble_groups": ENSEMBLE,
        "trading.entry_thresh": TIER_DB03[0], "trading.exit_thresh": TIER_DB03[1], "trading.rebalance_deadband": TIER_DB03[2],
        "window.batch2_feature_groups": None, "trading.resize_fraction": None,
        "model.params.trade_phases": None, "model.params.select_by_trade": None,
        **{f"trading.{key}": True for key in c22.P0_SWITCHES},
    }
    if flat.get("trading.regime_scale_mode", b2f.REGIME_OFF) != b2f.REGIME_OFF:  # 没写就是 off；写了别的即不符
        raise ValueError(f"{label} 的配置快照打开了 Regime 缩放（{flat.get('trading.regime_scale_mode')!r}）")
    if blend:
        want["model.kind"] = "lgbm"
    else:
        want.update({
            "model.kind": "mlp_cs_attn", "model.params.short_slope_fixed": True, "model.params.cost_aware.lambda_fee": 0.30, "model.params.cost_aware.lambda_gross": 0.03,
            "model.params.cost_aware.chunk_days": 20, "model.params.max_epochs": 30, "model.params.patience": 6, "model.params.grad_clip": 1.0,
            "model.params.aux_weight": 0.25, "model.params.smooth_l1_beta": 1.0,
        })
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    model = summary["model"]
    if int(model["n_features"]) != 28 or str(model.get("kind")) != want["model.kind"]:
        raise ValueError(f"{label} 的输入宽度 / 模型类别 {model.get('n_features')} / {model.get('kind')} 不是 28 / {want['model.kind']}")
    if not blend and (int(model.get("n_params") or 0) != CS_PARAMS or int(summary.get("workers") or 1) != 3):
        raise ValueError(f"{label} 的参数量 {model.get('n_params')} 不是 {CS_PARAMS:,}，或没有用 --workers 3 跑（workers = {summary.get('workers')!r}）")
    sources = (summary.get("blend") or {}).get("sources") or []
    if [str(source.get("run_id")) for source in sources] != (list(BLEND_SIDES) if blend else []):
        raise ValueError(f"{label} 的融合来源 {[str(source.get('run_id')) for source in sources]} 与登记不符")
    for source in sources:
        folder = root / c9.DETAILS_DIR / str(source["run_id"])
        for group, digest in (source.get("prediction_sha256") or {}).items():
            path = folder / f"predictions_{group}.parquet"
            if not path.exists() or ai.sha256_file(path) != digest:
                raise ValueError(f"{label} 的源 {source['run_id']} 的 {group} 组预测文件与融合时读的不是同一份：{path.as_posix()}")
    return {
        "identity": identity, "n_verified": verified, "n_features": int(model["n_features"]), "workers": int(summary.get("workers") or 1),
        "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"), "model": model.get("label"),
        "sides": [str(source.get("run_id")) for source in sources] or None,
        "skipped_timestamps": {group: int(block.get("n_skipped_few_members", 0)) + int(block.get("n_skipped_flat", 0))
                               for group, block in ((summary.get("blend") or {}).get("groups") or {}).items()} or None,
    }


def check_reference_run(root: Path, code: str, run_id: str, summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """阶段二十一的参照（``G3F3`` = ``p21_g03_f03``）：与阶段二十三的参照同一道序列核对，另核配置快照的登记键（六时点成本感知、db03、统一 P0 基线）。"""
    label = f"参照 {code}"
    identity, seal, verified = c22.check_run_series(run_id, summary, GROUPS, label)
    seals.append(seal)
    flat = c20._snapshot_flat(root, run_id)
    want: dict[str, Any] = {
        "run.name": run_id, "model.kind": "mlp_multitask", "model.params.short_slope_fixed": True, "model.params.cost_aware.lambda_fee": 0.30,
        "model.params.cost_aware.lambda_gross": 0.03, "run.fold_cache": True, "data.end": DEV_END_TEXT, "data.sealed_from": SEAL_TEXT,
        "trading.entry_thresh": TIER_DB03[0], "trading.exit_thresh": TIER_DB03[1], "trading.rebalance_deadband": TIER_DB03[2],
        **{f"trading.{key}": True for key in c22.P0_SWITCHES},
    }
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    if int(summary["model"]["n_features"]) != 28:
        raise ValueError(f"{label} 的输入宽度 {summary['model']['n_features']} 不是 28")
    return {"identity": identity, "n_verified": verified}


def regime_cells(root: Path, matrix23: Mapping[str, Any]) -> list[Any]:
    """阶段二十三的两格 Regime 叠加（``REGIME_A`` / ``REGIME_D``）的登记格定义：叠加在哪一场融合上，以落盘的格汇总登记的预测源为准（先核落盘状态）。"""
    folder = root / c23.RUNS_DIR / c23.REGIME_CELLS[0]
    state = ce.cell_state(folder)
    if state["state"] != ce.STATE_COMPLETED:
        raise FileNotFoundError(f"格 {c23.REGIME_CELLS[0]} 的落盘状态是 {state['state']}（{state.get('marker')}）：不读取它的汇总")
    blend = str(ec._read_summary(folder / "summary.json").get("prediction_run") or "")
    if blend not in P23_BLENDS:
        raise ValueError(f"Regime 叠加格登记的预测源 {blend!r} 不在阶段二十三登记的融合场里")
    cells = {cell.id: cell for cell in ce.p23_all_cells(matrix23, blend_runs=P23_BLENDS, regime_blend=blend, regime_mode=b2f.REGIME_DEFENSIVE)}
    return [cells[cell_id] for cell_id in c23.REGIME_CELLS]


def rule_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场纯规则运行的对照读数：基准档 / 0.15% 压力档的净夏普与回撤、年化与全期收益、四支柱损益（基准档）。"""
    stress = {round(float(item["cost_one_way"]), 6): item for item in summary["stress"]}
    if STRESS_LEVEL not in stress:
        raise ValueError("0.15% 压力档缺失")
    metrics, pillars = summary["metrics"], summary["pillars"]
    return {
        "sharpe_008": float(metrics["sharpe"]), "sharpe_015": float(stress[STRESS_LEVEL]["sharpe"]),
        "ann_return": float(metrics["ann_return"]), "total_return": float(metrics["total_return"]),
        "max_drawdown": float(metrics["max_drawdown"]), "max_drawdown_015": float(stress[STRESS_LEVEL]["max_drawdown"]),
        "total_pnl": float(pillars["total_pnl"]), "cta_pnl": float(pillars["cta_pnl"]), "carry_pnl": float(pillars["carry_pnl"]), "oi_pnl": float(pillars["oi_pnl"]),
    }


def check_rule_summary(run_id: str, summary: Mapping[str, Any]) -> None:
    """一场纯规则汇总的登记核对：纯开发窗、面板与数据右端不越过 2026-05-31；两场叠加运行的 Regime 模式与作用目标与登记相同，参照不带叠加。"""
    label = f"纯规则运行 {run_id}"
    if summary.get("run_id") != run_id or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的正式运行")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != JOINT_OOS or int(window["n_days"]) != JOINT_DAYS:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的纯开发窗")
    if str(window["panel_end"]) > DEV_END_ISO or str(data["end"]) > DEV_END_ISO:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    overlay = summary.get("regime_overlay")
    if run_id in RULE_TARGETS:
        if not overlay or overlay.get("mode") != b2f.REGIME_DEFENSIVE or overlay.get("code") != bt.REGIME_CODE[b2f.REGIME_DEFENSIVE]:
            raise ValueError(f"{label} 没有登记 defensive 模式的外部体制叠加")
        if [str(target) for target in overlay.get("targets") or []] != RULE_TARGETS[run_id]:
            raise ValueError(f"{label} 的 regime_targets {overlay.get('targets')!r} 与登记的 {RULE_TARGETS[run_id]} 不同")
    elif overlay is not None:
        raise ValueError(f"{label} 是参照，不该带外部体制叠加")


def k16_thresholds(matrix: Mapping[str, Any]) -> dict[str, float]:
    """K16 的三个阈值逐字取自矩阵 ``track2_rule_regime.trigger_for_track3.condition``。"""
    condition = str(matrix["track2_rule_regime"]["trigger_for_track3"]["condition"])
    hit = re.fullmatch(K16_PATTERN, condition)
    if hit is None:
        raise ValueError(f"track2_rule_regime.trigger_for_track3.condition 的登记变了：{condition!r}")
    return {"delta_sharpe_008_min": float(hit.group(1)), "mdd_worsening_cap": float(hit.group(2)), "delta_sharpe_015_min": float(hit.group(3))}


def k16_verdict(reference: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]], thresholds: Mapping[str, float]) -> dict[str, Any]:
    """K16 的触发判定（纯函数）：对参照的 0.08% 档净夏普增量 > 阈值、日线最大回撤恶化不超过阈值、0.15% 档净夏普增量 > 阈值，三式同时成立才过线；
    两场都过线时 ``track2_best`` 取 0.08% 档增量较大的一场。"""
    out: dict[str, Any] = {"thresholds": dict(thresholds), "runs": {}, "track2_best": None, "triggered": False, "trigger_run": RULE_TRIGGER_RUN}
    for run_id, metrics in runs.items():
        delta_008 = float(metrics["sharpe_008"]) - float(reference["sharpe_008"])
        delta_015 = float(metrics["sharpe_015"]) - float(reference["sharpe_015"])
        worsening = max(0.0, abs(float(metrics["max_drawdown"])) - abs(float(reference["max_drawdown"])))
        conditions = {
            "delta_sharpe_008": delta_008 > float(thresholds["delta_sharpe_008_min"]), "mdd_worsening": worsening <= float(thresholds["mdd_worsening_cap"]),
            "delta_sharpe_015": delta_015 > float(thresholds["delta_sharpe_015_min"]),
        }
        out["runs"][run_id] = {
            "sharpe_008": float(metrics["sharpe_008"]), "delta_sharpe_008": delta_008, "sharpe_015": float(metrics["sharpe_015"]), "delta_sharpe_015": delta_015,
            "max_drawdown": float(metrics["max_drawdown"]), "mdd_worsening": worsening, "total_return": float(metrics["total_return"]),
            "conditions": conditions, "passed": all(conditions.values()),
        }
    passed = [run_id for run_id, block in out["runs"].items() if block["passed"]]
    out["track2_best"] = max(passed, key=lambda run_id: out["runs"][run_id]["delta_sharpe_008"]) if passed else None
    out["triggered"] = bool(passed)
    return out


def track2_inputs(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Track 2 的全部输入：分支柱因果三分位审计、参照与两场叠加运行的入库汇总、按汇总重算的 K16 判定，并与落盘的 ``trigger.json`` 逐项核对。"""
    audit = json.loads((root / RULE_AUDIT_DIR / PILLAR_AUDIT_JSON).read_text(encoding="utf-8"))
    trigger = json.loads((root / RULE_AUDIT_DIR / RULE_TRIGGER_JSON).read_text(encoding="utf-8"))
    if audit.get("window") != {"start": JOINT_CALENDAR[0], "end": JOINT_CALENDAR[-1], "n_days": JOINT_DAYS} or int(audit.get("n_decision_days") or 0) != JOINT_DAYS:
        raise ValueError(f"分支柱三分位审计的窗口 {audit.get('window')} / 决策日 {audit.get('n_decision_days')} 不是纯开发窗的 {JOINT_DAYS} 天")
    if (audit.get("meta") or {}).get("reference") != RULE_REF:
        raise ValueError(f"分支柱三分位审计的参照 {(audit.get('meta') or {}).get('reference')!r} 不是 {RULE_REF!r}")
    factors = audit.get("factors") or []
    if [str(factor.get("kind")) for factor in factors] != ["indicator"] * 4 + ["composite"]:
        raise ValueError("分支柱三分位审计的因子不是 4 个 A 类因果滚动分位指标 + 1 个 R0_DEF 合成得分")
    for factor in factors:
        buckets = factor.get("buckets") or {}
        if set(buckets) != {key for key, _ in PILLARS} or any(not {"low", "mid", "high"} <= set(buckets[pillar]) for pillar in buckets):
            raise ValueError(f"分支柱三分位审计里 {factor.get('name')!r} 的分桶不完整")
    reference_summary = ec._read_summary(root / PORTFOLIO_DIR / RULE_REF / "summary.json")
    check_rule_summary(RULE_REF, reference_summary)
    reference = rule_metrics(reference_summary)
    summaries = {run_id: ec._read_summary(root / PORTFOLIO_DIR / run_id / "summary.json") for run_id in RULE_RUNS.values()}
    for run_id, summary in summaries.items():
        check_rule_summary(run_id, summary)
    verdict = k16_verdict(reference, {run_id: rule_metrics(summary) for run_id, summary in summaries.items()}, k16_thresholds(matrix))
    if trigger.get("reference") != RULE_REF or set(trigger.get("runs") or {}) != set(RULE_RUNS.values()):
        raise ValueError(f"落盘的 Track 2 触发判定 {trigger.get('reference')!r} / {sorted(trigger.get('runs') or {})} 与登记的参照 / 两场运行不符")
    for run_id, mine in verdict["runs"].items():
        theirs = trigger["runs"][run_id]
        wrong = [key for key in ("sharpe_008", "delta_sharpe_008", "sharpe_015", "delta_sharpe_015", "max_drawdown", "mdd_worsening", "total_return")
                 if not _close(theirs.get(key), mine[key], 1e-12)]
        if wrong or bool(theirs.get("passed")) is not mine["passed"]:
            raise ValueError(f"落盘的 Track 2 触发判定里 {run_id} 的读数与按汇总重算的不同：{wrong} / passed {theirs.get('passed')} 对 {mine['passed']}")
    wrong = [key for key, value in reference.items() if key in (trigger.get("reference_metrics") or {}) and not _close(trigger["reference_metrics"][key], value, 1e-12)]
    if wrong or trigger.get("track2_best") != verdict["track2_best"]:
        raise ValueError(f"落盘的 Track 2 触发判定的参照读数 / 胜出场与重算的不同：{wrong} / {trigger.get('track2_best')!r}")
    return {
        "audit": {
            "formula_version": audit.get("formula_version"), "bucket_rule": audit.get("bucket_rule"), "n_decision_days": int(audit["n_decision_days"]),
            "n_neutral_days": int(audit.get("n_neutral_days") or 0),
            "meta": {key: (audit.get("meta") or {}).get(key) for key in ("ledger_rows", "initial_equity", "market_rows", "market_sha256", "reference")},
            "factors": [
                {"kind": str(factor["kind"]), "name": str(factor["name"]), "sign": float(factor["sign"]), "label": str(factor["label"]),
                 "buckets": {pillar: {bucket: dict(block) for bucket, block in factor["buckets"][pillar].items()} for pillar, _ in PILLARS}}
                for factor in factors
            ],
        },
        "reference": {"run_id": RULE_REF, **reference},
        "runs": {run_id: {"targets": RULE_TARGETS[run_id], "window": dict(summaries[run_id]["regime_overlay"]["window"]),
                          "n_scaled_entries": dict(summaries[run_id]["regime_overlay"]["n_scaled_entries"]), **rule_metrics(summary)}
                 for run_id, summary in summaries.items()},
        "verdict": verdict,
    }


def track1a_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K8 的触发判定：按六格汇总重算（:func:`cells.p24_track1a_trigger`），并与落盘的 ``track1a_trigger.json`` 逐项核对。"""
    verdict = ce.p24_track1a_trigger(root, matrix)
    landed = json.loads((root / RESEARCH_DIR / TRIGGER1A_JSON).read_text(encoding="utf-8"))
    for key in ("stage", "track", "condition", "thresholds", "base_tag", "track1a_best", "best_among", "k1000_reference", "checks", "passed", "trigger_run"):
        if landed.get(key) != verdict.get(key):
            raise ValueError(f"落盘的 Track 1A 触发判定与按六格汇总重算的不同（{key}：{landed.get(key)!r} 对 {verdict.get(key)!r}）")
    wrong = [name for name, value in verdict["median_sharpe_008"].items() if not _close((landed.get("median_sharpe_008") or {}).get(name), value, 1e-12)]
    wrong += [name for name, value in verdict["k1000_drop"].items() if not _close((landed.get("k1000_drop") or {}).get(name), value, 1e-12)]
    wrong += [key for key in ("seed_range", "max_k1000_drop") if not _close(landed.get(key), verdict[key], 1e-12)]
    if wrong or verdict["passed"] is not all(verdict["checks"].values()):
        raise ValueError(f"落盘的 Track 1A 触发判定的读数与重算的不同：{wrong}")
    return verdict


def timing_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    """Track 0 耗时审计的要点（只读入库 JSON）：必须是 ``p24_mlp_cs_attn`` 的审计，四遍回放逐位相同、观测只随开关出现，否则报错。"""
    if (data.get("config") != f"configs/indep_ai/{CS_RUN}.yaml" or data.get("fills_bit_identical") is not True or data.get("watch_as_switched") is not True
            or data.get("fills_counts_equal") is not True):
        raise ValueError("Track 0 的耗时审计没有通过逐位一致核验（或不是 p24_mlp_cs_attn 的审计），不能引用")
    on, off = data["watch_on"], data["watch_off"]

    def side(block: Mapping[str, Any]) -> dict[str, Any]:
        return {"median": block["median_seconds_per_chunk"], "mean": block["mean_seconds_per_chunk"], "max": block["max_seconds_per_chunk"],
                "totals": [float(value) for value in block["total_seconds"]], "n_fills": [int(value) for value in block["n_fills"]]}

    return {
        "config": data["config"], "fold": int(data["fold"]) + 1, "n_folds": int(data["n_folds"]), "n_fit_rows": int(data["n_fit_rows"]),
        "n_chunks": int(data["n_chunks"]), "chunk_days": int(data["chunk_days"]), "window": [str(value)[:10] for value in data["window"]],
        "n_decision_samples": int(data["n_decision_samples"]), "order": [str(value) for value in data["order"]], "seed": int(data["seed"]),
        "score_sigma": float(data["score_sigma"]), "n_fills": int(sum(on["n_fills"])), "watch_on": side(on), "watch_off": side(off),
        "overhead_ratio": float(data["overhead_ratio"]), "overhead_share": float(data["overhead_share"]),
        "fills_bit_identical": True, "watch_as_switched": True, "world_build_sec": float(data["world_build_sec"]), "elapsed_sec": float(data["elapsed_sec"]),
    }


def capital_blend_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一个资金级融合格的引擎事实（基准档，跨组中位数）：内部净额成交笔数、两腿指令相互抵消的笔数与名义、账户级必要减仓、单币权重上限与两腿各自的净损益。"""
    groups, netting = list(summary["groups"]), summary["netting"]

    def med(key: str) -> float | None:
        return _median([netting[group].get(key) for group in groups])

    legs = sorted({int(item["leg"]) for group in groups for item in netting[group]["leg_pnl"]})

    def leg_net(item: Mapping[str, Any]) -> float:  # 一条腿的净损益 = 价格损益 + 资金费 − 费用 + 期末浮动
        return float(item["price_pnl"]) + float(item["funding"]) - float(item["fees"]) + float(item["unrealized_end"])

    return {
        "n_netted_fills": med("n_budget_netted_fills"), "n_internal_offset": med("n_budget_internal_offset"), "internal_offset_notional": med("internal_offset_notional"),
        "n_account_reduces": med("n_budget_account_reduces"), "account_reduce_notional": med("account_reduce_notional"),
        "n_fills": _median([sum(int(value) for value in netting[group]["n_budget_fills"]) for group in groups]),
        "max_sub_symbol_weight": med("max_sub_symbol_weight"),
        "leg_net": {str(leg): _median([leg_net(item) for group in groups for item in netting[group]["leg_pnl"] if int(item["leg"]) == leg]) for leg in legs},
    }


def constrained_facts(summary: Mapping[str, Any], view: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """一个 1,000 U 受限格的事实（基准档）：相对同路径连续数量格的净夏普回撤、拒单名义占比（跨组中位）、残仓小时与全账户事后敞口观测（没量过不填零）。"""
    stats = summary["execution"]
    watch = {group: stats[group].get("exposure_watch") or {} for group in stats}
    measured = [group for group in watch if watch[group].get("observed")]
    reject = _median([stats[group]["rejected"]["share_of_requested"] for group in stats])
    drawdown = None if view["sharpe"] is None or reference["sharpe"] is None else reference["sharpe"] - view["sharpe"]
    return {
        "sharpe": view["sharpe"], "spread": view["spread"], "recent_sharpe": view["recent_sharpe"], "drawdown": drawdown, "reject_share": reject,
        "reject_count": sum(int(stats[group]["rejected"]["count"]) for group in stats),
        "orders": sum(int(stats[group]["n_orders_requested"]) for group in stats), "fills": sum(int(stats[group]["fills"]["count"]) for group in stats),
        "watch_complete": all(bool(watch[group].get("observed")) and bool(watch[group].get("complete")) for group in watch),
        "watch_hours": sum(int(watch[group]["hours"]) for group in measured) if measured else None,
        "watch_longest": max((int(watch[group]["longest_hours"]) for group in measured), default=None),
        "watch_max_excess": max((float(watch[group]["max_excess"]) for group in measured), default=None),
        "residual_hours": _median([stats[group]["residual"]["hours"] for group in stats]),
    }


def correlation_matrix(views: Mapping[str, Mapping[str, Any]], codes: Sequence[str]) -> dict[str, dict[str, Any]]:
    """若干场基准档日收益的两两皮尔逊相关系数：逐集成组（对齐共同日期）与跨组中位数。"""
    out: dict[str, dict[str, Any]] = {}
    for index, left in enumerate(codes):
        for right in codes[index + 1:]:
            groups: dict[str, float | None] = {}
            n_days = 0
            for group in GROUPS:
                rho, n, _ = ec._aligned_rho(views[left]["daily"][group], views[right]["daily"][group])
                groups[group] = rho
                n_days = max(n_days, n)
            valid = [value for value in groups.values() if value is not None]
            out[f"{left} × {right}"] = {"left": left, "right": right, "groups": groups, "median": float(np.median(valid)) if len(valid) == len(GROUPS) else None, "n_days": n_days}
    return out


# --------------------------------------------------------------------------------------
# 登记对照（权重一律按视图的键：格名或代号）与配对 Bootstrap
# --------------------------------------------------------------------------------------
def track1a_contrasts() -> dict[str, dict[str, float]]:
    """Track 1A 的 11 个对照：两条同源对照（资金级对分数级）、资金级 B2 对资金级 28d、D 路径、R0_DEF，以及三个触发候选各对 REGIME_A / REGIME_D。"""
    cap28, cap_b2, cap_b2_d, cap_b2_reg = T1A_CONTINUOUS
    out: dict[str, dict[str, float]] = {
        "资金级 28d − 分数级 BL_28_R1": {cap28: 1.0, "BL_28_R1": -1.0},
        "资金级 B2 − Z-score BL_B2_R1": {cap_b2: 1.0, "BL_B2_R1": -1.0},
        "资金级 B2 − 资金级 28d": {cap_b2: 1.0, cap28: -1.0},
        "D 路径 − A 路径（资金级 B2）": {cap_b2_d: 1.0, cap_b2: -1.0},
        "R0_DEF − off（资金级 B2，D 路径）": {cap_b2_reg: 1.0, cap_b2_d: -1.0},
    }
    for cell in ce.P24_BEST_AMONG:
        for reference in ("REGIME_A", "REGIME_D"):
            out[f"{cell} − {reference}"] = {cell: 1.0, reference: -1.0}
    return out


def track1b_contrasts() -> dict[str, dict[str, float]]:
    """Track 1B 的 8 个对照：CS_ATTN 对 M0_v2 / G3F3 / L0_v2，融合对 BL_28_R1 / CS_ATTN / L0_v2，叠加对 REGIME_D / 融合。"""
    return {
        "CS_ATTN − M0_v2": {CS_CODE: 1.0, "M0_v2": -1.0},
        "CS_ATTN − G3F3": {CS_CODE: 1.0, G3F3_CODE: -1.0},
        "CS_ATTN − L0_v2": {CS_CODE: 1.0, "L0_v2": -1.0},
        "BL_L_CS − BL_28_R1": {BLEND_CODE: 1.0, "BL_28_R1": -1.0},
        "BL_L_CS − CS_ATTN": {BLEND_CODE: 1.0, CS_CODE: -1.0},
        "BL_L_CS − L0_v2": {BLEND_CODE: 1.0, "L0_v2": -1.0},
        "CS_REG_D − REGIME_D": {OVERLAY_CODE: 1.0, "REGIME_D": -1.0},
        "CS_REG_D − BL_L_CS": {OVERLAY_CODE: 1.0, BLEND_CODE: -1.0},
    }


def track3_contrasts() -> dict[str, dict[str, float]]:
    """Track 3 的 9 个对照：五个候选各对基线、Regime_D 对 BL_28_R1（同为 0.60×）、1.00× 对 0.60×、轧差开对关、触价 Maker 对理想 Maker（只有 Maker 档）。"""
    base, bl28, regd06, regd10, net, mk = BASE_JOINT, "p24_q_bl28_06", "p24_q_regd_06", "p24_q_regd_10", NETTING_RUN, BAR_TOUCH_RUN
    return {
        f"{bl28} − {base}": {bl28: 1.0, base: -1.0}, f"{regd06} − {base}": {regd06: 1.0, base: -1.0}, f"{regd10} − {base}": {regd10: 1.0, base: -1.0},
        f"{net} − {base}": {net: 1.0, base: -1.0}, f"{mk} − {base}": {mk: 1.0, base: -1.0},
        f"{regd06} − {bl28}": {regd06: 1.0, bl28: -1.0}, f"{regd10} − {regd06}": {regd10: 1.0, regd06: -1.0}, f"{net} − {regd10}": {net: 1.0, regd10: -1.0},
        f"{mk} − {net}（仅 Maker 档）": {mk: 1.0, net: -1.0},
    }


MAKER_ONLY: str = f"{BAR_TOUCH_RUN} − {NETTING_RUN}（仅 Maker 档）"


def joint_contrast_set(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], contrasts: Mapping[str, Mapping[str, float]], settings: Mapping[str, Any],
) -> dict[str, Any]:
    """Track 3 登记对照的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间），0.08% / 0.15% / Maker 三档各做一遍
    （仅 Maker 档的对照只在 Maker 档做）；每档一套独立缓存（同一组权重在不同档上不是同一组序列）。"""
    out: dict[str, Any] = {}
    for name, weights in contrasts.items():
        entry: dict[str, Any] = {"weights": dict(weights)}
        for tag in JOINT_TAGS:
            if name == MAKER_ONLY and tag != MAKER_TAG:
                continue
            entry[tag] = {metric: c20.paired_contrast(by_tag[tag], weights, metric=metric, start=None, boot=settings, cache={}) for metric in ("sharpe", "total_return")}
        out[name] = entry
    return out


def joint_promotion(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], *, base: str = BASE_JOINT, thresholds: Mapping[str, float] | None = None,
    gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """联合账户 ``Q_v2`` 的晋级门槛（登记第 5 节第 3 条，纯函数）：(a) 0.08% 档跨组中位净夏普对基线的提升与绝对值；(b) 日线最大回撤的上限与相对
    基线的恶化；(c) 0.15% 档净夏普；(d) 各集成组的降杠杆触发次数都不高于基线的同一集成组，或各集成组的最低保证金率都 ≥ 35%；(e) Gate 1 与封存。
    五项都过才算 ``passed``；只描述，不触发盲测解封。"""
    limits = dict(PROMOTION if thresholds is None else thresholds)
    baseline = by_tag[BASE_TAG][base]
    out: dict[str, Any] = {"baseline": base, "thresholds": limits, "gate_1": gate_1, "sealed": sealed, "candidates": {}, "passed": []}
    out["baseline_facts"] = {key: baseline[key] for key in ("sharpe", "max_drawdown", "group_triggers", "group_min_margin_ratio")}
    out["baseline_facts"]["sharpe_015"] = by_tag[STRESS_TAG][base]["sharpe"]
    for run_id in by_tag[BASE_TAG]:
        if run_id == base:
            continue
        view, stress = by_tag[BASE_TAG][run_id], by_tag[STRESS_TAG][run_id]
        gain = None if view["sharpe"] is None or baseline["sharpe"] is None else view["sharpe"] - baseline["sharpe"]
        drawdown, base_drawdown = abs(float(view["max_drawdown"])), abs(float(baseline["max_drawdown"]))
        worsening = drawdown - base_drawdown
        not_above = all(float(view["group_triggers"][g]) <= float(baseline["group_triggers"][g]) for g in view["groups"])
        margin_ok = all(value is not None and float(value) >= limits["min_margin_ratio_floor"] for value in view["group_min_margin_ratio"].values())
        checks = {
            "a": {"passed": gain is not None and gain >= limits["delta_sharpe_008_min"] and view["sharpe"] >= limits["abs_sharpe_008_min"],
                  "gain": gain, "abs": view["sharpe"]},
            "b": {"passed": drawdown <= limits["max_drawdown_cap"] and worsening <= limits["mdd_worsening_cap"], "max_drawdown": view["max_drawdown"],
                  "worsening": worsening, "baseline_max_drawdown": baseline["max_drawdown"]},
            "c": {"passed": stress["sharpe"] is not None and stress["sharpe"] >= limits["sharpe_015_min"], "sharpe_015": stress["sharpe"]},
            "d": {"passed": not_above or margin_ok, "triggers_not_above": not_above, "group_triggers": view["group_triggers"], "baseline_group_triggers": baseline["group_triggers"],
                  "group_min_margin_ratio": view["group_min_margin_ratio"], "margin_ok": margin_ok},
            "e": {"passed": gate_1 == "passed" and sealed, "gate_1": gate_1, "sealed": sealed},
        }
        failed = [key for key in checks if not checks[key]["passed"]]
        out["candidates"][run_id] = {"checks": checks, "n_passed": len(checks) - len(failed), "passed": not failed, "failed": failed}
        if not failed:
            out["passed"].append(run_id)
    return out


def build_p24_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, t3: dict[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
    panel: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十四横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错。
    ``t3`` / ``scan`` / ``panel``（相关性参照的逐日序列、DSR 的试验池扫描、Batch 2 面板的身份）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = boot_settings(boot)
    matrix, matrix23 = load_matrix(root), load_matrix23(root)
    seals: list[dict[str, Any]] = []
    cache: dict[Any, Any] = {}
    panel = c23.current_panel(root) if panel is None else panel

    # Track 0：训练内回放剥离 execution_watch 的耗时审计
    timing = timing_summary(json.loads((root / RESEARCH_DIR / TIMING_JSON).read_text(encoding="utf-8")))

    # Track 3：六场必跑联合运行（条件触发的两场未触发却落了盘即拒绝）
    expected = joint_expectations(matrix)
    landed_joint = sorted(path.name for path in (root / JOINT_DIR).glob("p24_q_*") if path.is_dir())
    mandatory = sorted(run_id for run_id, item in expected.items() if not item["conditional"])
    if landed_joint != mandatory:
        raise FileNotFoundError(f"联合运行的落盘与登记不符：已落盘 {landed_joint}，必跑 {mandatory}（条件场未触发严禁补跑）")
    joint_summaries = {run_id: ec._read_summary(root / JOINT_DIR / run_id / "summary.json") for run_id in mandatory}
    joint_checks = {run_id: check_joint_run(root, run_id, expected[run_id], summary, seals) for run_id, summary in joint_summaries.items()}
    by_tag = {tag: {run_id: joint_view(summary, tag) for run_id, summary in joint_summaries.items()} for tag in JOINT_TAGS}
    facts = {run_id: joint_facts(summary) for run_id, summary in joint_summaries.items()}
    if facts[BAR_TOUCH_RUN]["maker"] is None or facts[NETTING_RUN]["maker"] is not None:
        raise ValueError(f"{BAR_TOUCH_RUN} 应当带触价撮合披露、{NETTING_RUN} 不应当带")
    taker_identical = taker_tiers_identical(joint_summaries[BAR_TOUCH_RUN], joint_summaries[NETTING_RUN])
    if not taker_identical["equal"]:
        raise ValueError(f"{BAR_TOUCH_RUN} 的四个 Taker 档与 {NETTING_RUN} 不逐位相同（K21：触价模型只在 Maker 档生效）")

    # Track 1A + Track 1B 叠加格：七个格
    cells = p24_cells(matrix)
    cell_summaries = load_cells24(root, cells)
    cell_checks = {cell.id: check_cell24(root, matrix, matrix23, cell, cell_summaries[cell.id], seals) for cell in cells}
    views: dict[str, dict[str, Any]] = {cell_id: c22.cell_view(summary) for cell_id, summary in cell_summaries.items()}
    views[OVERLAY_CODE] = views.pop(OVERLAY_CELL)
    trigger_1a = track1a_trigger(root, matrix)
    if trigger_1a["passed"] and "p24_q_capb2_10_net" not in landed_joint:
        raise FileNotFoundError("Track 1A 触发成立，条件运行 p24_q_capb2_10_net 却没有落盘（达触发必须跑齐）")

    # Track 1B：两场入库运行
    run_summaries = {code: ec._read_summary(root / ec.AI_DIR / run_id / "summary.json") for code, run_id in P24_RUNS.items()}
    run_checks = {code: check_run24(root, run_id, run_summaries[code], seals) for code, run_id in P24_RUNS.items()}
    views.update({code: c20.summary_view(summary) for code, summary in run_summaries.items()})

    # 阶段二十三的入库参照（同一道闸）与两套 G2 参照
    ref_summaries, ref_checks = c23.load_runs(root, REF_RUNS, seals, panel=panel)
    views.update({code: c20.summary_view(summary) for code, summary in ref_summaries.items()})
    overlays = regime_cells(root, matrix23)
    overlay_summaries = c23.load_cells(root, overlays, exact=False)
    overlay_checks = {cell.id: c23.check_cell(root, matrix23, cell, overlay_summaries[cell.id], seals) for cell in overlays}
    for code, cell in zip(("REGIME_A", "REGIME_D"), overlays, strict=True):
        views[code] = c22.cell_view(overlay_summaries[cell.id])
    g3f3 = ec._read_summary(root / ec.AI_DIR / G3F3_RUN / "summary.json")
    g3f3_check = check_reference_run(root, G3F3_CODE, G3F3_RUN, g3f3, seals)
    views[G3F3_CODE] = c20.summary_view(g3f3)
    registered_summary, registered_check = c23.check_reference(root, REGISTERED, REGISTERED_RUN, seals)
    views[REGISTERED] = registered = c20.summary_view(registered_summary)
    replay = c20.load_p0_replay(root)
    views[NEW_BASELINE] = c20.replay_view(replay["runs"][NEW_BASELINE_RUN])
    replay_check = c23.check_replay_run(replay, NEW_BASELINE_RUN, seals)

    # 纯开发窗的 T3 参照（相关性第五项）与封存核验；sealed 只由封存核验记录产出
    t3_data, t3_evidence = c23.rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    n_inputs = len(joint_summaries) + len(cells) + len(P24_RUNS) + len(REF_RUNS) + len(overlays) + 3
    seal = c22.seal_verdict(seals, n_inputs)
    seal["rule_reference"] = {key: t3_evidence[key] for key in ("status", "reason", "label")}
    corr_codes = (*T1A_CONTINUOUS, *AI_CANDIDATES, *REF_RUNS, G3F3_CODE)
    correlation = c20.correlation_facts(views, t3_data, corr_codes, evidence=t3_evidence)
    promotion_ai = c23.p23_promotion(views, registered, correlation, AI_CANDIDATES, gate_1=gate_1, sealed=seal["sealed"])
    promotion_1a = c23.p23_promotion(views, registered, correlation, T1A_CONTINUOUS, gate_1=gate_1, sealed=seal["sealed"])

    # Track 2
    track2 = track2_inputs(root, matrix)
    if track2["verdict"]["triggered"] and RULE_TRIGGER_RUN not in landed_joint:
        raise FileNotFoundError(f"Track 2 触发成立，条件运行 {RULE_TRIGGER_RUN} 却没有落盘（达触发必须跑齐）")

    # 登记对照的配对 Bootstrap
    contrasts_1a, contrasts_1b, contrasts_3 = track1a_contrasts(), track1b_contrasts(), track3_contrasts()
    bootstrap_1a = c23.contrast_set(views, contrasts_1a, settings, cache)
    bootstrap_1b = c23.contrast_set(views, contrasts_1b, settings, cache)
    bootstrap_3 = joint_contrast_set(by_tag, contrasts_3, settings)
    promotion_3 = joint_promotion(by_tag, gate_1=gate_1, sealed=seal["sealed"])

    # 训练诊断、防空仓清单、稳健性切片、6 相位下限
    training = {code: c20.training_facts(run_summaries[code], run_id) for code, run_id in P24_RUNS.items()}
    training["M0_v2"] = c20.training_facts(ref_summaries["M0_v2"], REF_RUNS["M0_v2"])
    training[G3F3_CODE] = c20.training_facts(g3f3, G3F3_RUN)
    local: dict[str, Any] = {code: c20.local_facts(root, run_id, run_summaries[code]) for code, run_id in P24_RUNS.items()}
    local.update({cell.id: c22.cell_local_facts(root, cell_summaries[cell.id], ce.P24_DETAIL_DIR) for cell in cells})
    local[OVERLAY_CODE] = local.pop(OVERLAY_CELL)
    local["M0_v2"] = c20.local_facts(root, REF_RUNS["M0_v2"], ref_summaries["M0_v2"])
    ai_codes = (*AI_CANDIDATES, *REF_RUNS, G3F3_CODE)
    table_1a = (*T1A_CONTINUOUS, "BL_28_R1", "BL_B2_R1", "REGIME_A", "REGIME_D", "L_PM", "M0_v2")
    anti_flat = {code: c20.anti_flat(views[code], local.get(code)) for code in ai_codes}
    anti_flat.update({cell_id: c20.anti_flat(views[cell_id], local.get(cell_id)) for cell_id in T1A_CONTINUOUS})

    # 第七项观察门槛：DSR 试验池
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    gate7_codes = {**P24_RUNS, **REF_RUNS}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes)

    checks = {
        "joint": joint_checks, "cells": cell_checks, "runs": run_checks, "references": ref_checks, "overlays": overlay_checks, "g3f3": g3f3_check,
        "registered": registered_check, "replay": replay_check, "taker_tiers_identical": taker_identical,
        "identity_max": max(block["identity"] for block in (*joint_checks.values(), *cell_checks.values(), *run_checks.values(), *ref_checks.values(),
                                                              *overlay_checks.values(), g3f3_check, registered_check)),
        "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
        "n_verified_series": sum(block["n_verified"] for block in (*joint_checks.values(), *cell_checks.values(), *run_checks.values(), *ref_checks.values(),
                                                                    *overlay_checks.values(), g3f3_check, registered_check)) + replay_check["n_series"],
    }
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": AI_WINDOW, "joint": {"start": JOINT_CALENDAR[0], "end": JOINT_CALENDAR[-1], "n_days": JOINT_DAYS}}, "recent": RECENT, "boot": settings,
        "identity_tol": IDENTITY_TOL, "netting_tol": NETTING_TOL, "phase_floor_target": PHASE_FLOOR_TARGET, "neff_baseline": NEFF_BASELINE,
        "track0": timing,
        "track1a": {
            "cells": [cell.id for cell in cells if getattr(cell, "leg_a", None) is not None], "continuous": list(T1A_CONTINUOUS), "k1000": list(ce.P24_K1000_CELLS),
            "labels": {cell_id: T1A_LABELS[cell_id] for cell_id in T1A_LABELS}, "trigger": trigger_1a,
            "contrasts": contrasts_1a, "bootstrap": bootstrap_1a, "promotion": promotion_1a,
            "engine": {cell_id: capital_blend_facts(cell_summaries[cell_id]) for cell_id in T1A_CONTINUOUS},
            "constrained": {cell_id: constrained_facts(cell_summaries[cell_id], views[cell_id], views[ce.P24_K1000_REFERENCE]) for cell_id in ce.P24_K1000_CELLS},
        },
        "track1b": {
            "runs": dict(P24_RUNS), "overlay_cell": OVERLAY_CELL, "labels": dict(CODE_LABELS), "blend_sides": list(BLEND_SIDES),
            "blend_skipped_timestamps": run_checks[BLEND_CODE]["skipped_timestamps"], "contrasts": contrasts_1b, "bootstrap": bootstrap_1b,
            "promotion": promotion_ai, "candidates": list(AI_CANDIDATES), "correlation": correlation_matrix(views, CORR_CODES), "training": training,
        },
        "track2": track2,
        "track3": {
            "runs": {run_id: joint_checks[run_id] | {"code": CODE_OF_JOINT[run_id]} for run_id in mandatory}, "base": BASE_JOINT,
            "conditional": list(CONDITIONAL_JOINT), "contrasts": contrasts_3, "bootstrap": bootstrap_3, "promotion": promotion_3,
            "views": {tag: {run_id: view for run_id, view in by_tag[tag].items()} for tag in JOINT_TAGS}, "facts": facts,
            "taker_tiers_identical": taker_identical,
        },
        "kpi": {code: c20._kpi(views[code]) for code in (*table_1a, *ai_codes)},
        "stress_sharpe": {code: views[code]["cost"][STRESS_TAG]["sharpe"] for code in (*table_1a, *ai_codes)},
        "table_codes_1a": list(table_1a), "table_codes_1b": list(ai_codes),
        "phase_floor": {code: c22.phase_floor(views[code]) for code in (*table_1a, *ai_codes)},
        "robustness": {code: c20.robustness_facts(views[code]) for code in ai_codes},
        "anti_flat": anti_flat,
        "correlation": {
            "complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"], "evidence": correlation["evidence"],
            "rule": {"run_id": RULE_REF, "source": (t3_data or {}).get("source"), "n_days": len((t3_data or {}).get("returns") or [])},
        },
        "checks": checks,
        "gate7": {"threshold": DSR_PASS, "pool": {key: pool[key] for key in POOL_KEYS} | {"n_days": pool["window"]["n_days"]},
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7),
                  "n_passed_nraw": sum(gate7[code]["passed_nraw"] for code in gate7), "by_code": gate7},
        "seal_check": seal,
        "caveats": list(P24_CAVEATS),
    }
    data["decisions"] = p24_decisions(data)
    data["answers"] = p24_answers(data)
    return {"markdown": render_p24_markdown(data), "data": jsonable(data)}


# --------------------------------------------------------------------------------------
# 判决与首页四问（全部由 data 插值；不手打数字、不加粗结论）
# --------------------------------------------------------------------------------------
def _review(promotion: Mapping[str, Any]) -> dict[str, Any]:
    lists = promotion["review_list"]
    return {
        "vs_registered": list(lists["vs_registered"]), "vs_new_baseline": list(lists["vs_new_baseline"]),
        "dual_reference": [code for code in lists["vs_registered"] if code in lists["vs_new_baseline"]],
        "pending_review": {name: list(promotion["pending_review"][name]) for name in ("vs_registered", "vs_new_baseline")},
    }


def p24_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """只描述的判决汇总：两个条件触发、条件联合运行的应有 / 已落盘、联合账户晋级门槛、独立 AI 线两条线对两套参照的复核名单与第七项观察门槛。"""
    trigger_1a, verdict_2, promotion_3 = data["track1a"]["trigger"], data["track2"]["verdict"], data["track3"]["promotion"]
    expected = sorted({*([trigger_1a["trigger_run"]] if trigger_1a["passed"] else []), *([RULE_TRIGGER_RUN] if verdict_2["triggered"] else [])})
    pool = data["gate7"]["pool"]
    return {
        "track1a_trigger": {"passed": trigger_1a["passed"], "best": trigger_1a["track1a_best"], "checks": dict(trigger_1a["checks"]),
                            "thresholds": dict(trigger_1a["thresholds"]), "trigger_run": trigger_1a["trigger_run"]},
        "track2_trigger": {"passed": verdict_2["triggered"], "best": verdict_2["track2_best"], "thresholds": dict(verdict_2["thresholds"]),
                           "runs": {run_id: block["passed"] for run_id, block in verdict_2["runs"].items()}, "trigger_run": RULE_TRIGGER_RUN},
        "conditional_joint_runs": {"expected": expected, "landed": sorted(set(data["track3"]["runs"]) & set(CONDITIONAL_JOINT))},
        "joint_promotion": {"baseline": promotion_3["baseline"], "passed": list(promotion_3["passed"]),
                            "by_run": {run_id: {"passed": block["passed"], "n_passed": block["n_passed"], "failed": list(block["failed"])}
                                       for run_id, block in promotion_3["candidates"].items()}},
        "ai_review_list": {"track1a": _review(data["track1a"]["promotion"]), "track1b": _review(data["track1b"]["promotion"])},
        "gate7": {code: {"passed": block["passed"], "all_groups_passed": block["all_groups_passed"], "passed_nraw": block["passed_nraw"]}
                  for code, block in data["gate7"]["by_code"].items()},
        "neff": {"n_eff": pool["n_eff"], "n_raw": pool["n_raw"], "baseline": data["neff_baseline"], "broken": float(pool["n_eff"]) > float(data["neff_baseline"])},
        "scope": "单场汇总与单格汇总只描述；判决只在本横向对比里给出——是否把联合账户候选立为研发主力原型、是否进入盲测解封评审由研发团队书面决定，"
                 "本阶段绝不解封 2026-06-01 起的封存盲测集与实盘前瞻封存区。",
    }


def _names(codes: Sequence[str]) -> str:
    return "、".join(codes) or "无"


def _trigger_text(trigger: Mapping[str, Any]) -> str:
    """K8 的三式读数与结论（全部由触发判定的产物插值）。"""
    checks, thresholds = trigger["checks"], trigger["thresholds"]
    best = trigger["track1a_best"]
    parts = [
        f"0.08% 档净夏普 {trigger['median_sharpe_008'][best]:.4f} {'>' if checks['median_sharpe_008'] else '≤'} {thresholds['median_sharpe_008']:.4f}",
        f"种子组极差 {trigger['seed_range']:.4f} {'≤' if checks['seed_range'] else '>'} {thresholds['seed_range']:.2f}",
        f"1,000 U 相对连续数量的最大净夏普回撤 {trigger['max_k1000_drop']:.4f} {'≤' if checks['max_k1000_drop'] else '>'} {thresholds['max_k1000_drop']:.2f}",
    ]
    outcome = f"触发 {trigger['trigger_run']}" if trigger["passed"] else f"不触发 {trigger['trigger_run']}（严禁补跑）"
    return "；".join(parts) + f" → {outcome}"


def _q1(data: Mapping[str, Any]) -> str:
    track, kpi = data["track1a"], data["kpi"]
    trigger, boot = track["trigger"], track["bootstrap"]
    best = trigger["track1a_best"]
    parts = [f"Track1A_best = {best}（{track['labels'][best]}）：0.08% 档跨组中位净夏普 {_num(kpi[best]['sharpe'])}、种子组极差 {_num(kpi[best]['spread'])}"]
    for reference in ("REGIME_D", "REGIME_A"):
        block = boot[f"{best} − {reference}"]["full"]["sharpe"]
        parts.append(f"对 {reference}（{_num(kpi[reference]['sharpe'])}，极差 {_num(kpi[reference]['spread'])}）的配对差 {float(block['point']):+.3f} {_ci(block)}（{_verdict(block)}）")
    for name in ("资金级 28d − 分数级 BL_28_R1", "资金级 B2 − Z-score BL_B2_R1"):
        block = boot[name]["full"]["sharpe"]
        parts.append(f"{name} {float(block['point']):+.3f} {_ci(block)}")
    parts.append("触发判定（K8）：" + _trigger_text(trigger))
    review = data["decisions"]["ai_review_list"]["track1a"]
    parts.append(f"G2 六项对正式参照过 {_names(review['vs_registered'])}、对新基线过 {_names(review['vs_new_baseline'])}")
    return "；".join(parts) + "。"


def _q2(data: Mapping[str, Any]) -> str:
    track, kpi = data["track1b"], data["kpi"]
    boot, corr = track["bootstrap"], track["correlation"]
    parts = [
        f"CS_ATTN（{CS_RUN}）0.08% 档跨组中位净夏普 {_num(kpi[CS_CODE]['sharpe'])}（极差 {_num(kpi[CS_CODE]['spread'])}，年化单边换手 {_num(kpi[CS_CODE]['turnover'], 1)}×）",
    ]
    for name, code in (("CS_ATTN − M0_v2", "M0_v2"), ("CS_ATTN − G3F3", G3F3_CODE)):
        block = boot[name]["full"]["sharpe"]
        parts.append(f"对 {code}（{_num(kpi[code]['sharpe'])}）的配对差 {float(block['point']):+.3f} {_ci(block)}（{_verdict(block)}）")
    cs_l0, m0_l0, cs_m0 = (corr[name]["median"] for name in (f"L0_v2 × {CS_CODE}", "L0_v2 × M0_v2", f"M0_v2 × {CS_CODE}"))
    parts.append(f"与 L0_v2 的日收益相关性：CS_ATTN {_num(cs_l0)} 对 M0_v2 {_num(m0_l0)}（CS_ATTN × M0_v2 {_num(cs_m0)}）")
    for name, code, reference in (("BL_L_CS − BL_28_R1", BLEND_CODE, "BL_28_R1"), ("CS_REG_D − REGIME_D", OVERLAY_CODE, "REGIME_D")):
        block = boot[name]["full"]["sharpe"]
        parts.append(f"{code}（{_num(kpi[code]['sharpe'])}）对 {reference}（{_num(kpi[reference]['sharpe'])}）的配对差 {float(block['point']):+.3f} {_ci(block)}（{_verdict(block)}）")
    neff, decision = data["decisions"]["neff"], data["decisions"]
    parts.append(f"DSR 试验池 N_eff = {float(neff['n_eff']):.4f}（n_raw {int(neff['n_raw'])}；任务书引用的基线 {neff['baseline']:.2f}）→ {'推破' if neff['broken'] else '没有推破'}")
    dsr_text = "、".join(f"{code} {data['gate7']['by_code'][code]['dsr_neff']:.4f}" for code in P24_RUNS) or "无"
    n_dsr = sum(1 for code in P24_RUNS if decision["gate7"][code]["passed"])
    parts.append(f"中位集成组 DSR(N_eff) ≥ {DSR_PASS:.2f}：{dsr_text}（过线 {n_dsr} / {len(P24_RUNS)}）")
    review = decision["ai_review_list"]["track1b"]
    parts.append(f"G2 六项对正式参照过 {_names(review['vs_registered'])}、对新基线过 {_names(review['vs_new_baseline'])}、双参照都过 {_names(review['dual_reference'])}（只进复核提名名单）")
    return "；".join(parts) + "。"


def _q3(data: Mapping[str, Any]) -> str:
    track = data["track2"]
    reference, verdict = track["reference"], track["verdict"]
    parts = [
        f"参照 {RULE_REF}：0.08% 档净夏普 {_num(reference['sharpe_008'])}、0.15% 档 {_num(reference['sharpe_015'])}、日线最大回撤 {_pct(reference['max_drawdown'])}"
        f"（CTA / Carry / OI_Rev 损益 {_pct(reference['cta_pnl'])} / {_pct(reference['carry_pnl'])} / {_pct(reference['oi_pnl'])}）",
    ]
    for run_id, block in verdict["runs"].items():
        parts.append(
            f"{run_id}（{RULE_LABELS[run_id]}）：0.08% 档 {block['sharpe_008']:.3f}（{_num(block['delta_sharpe_008'], signed=True)}）、0.15% 档 {block['sharpe_015']:.3f}"
            f"（{_num(block['delta_sharpe_015'], signed=True)}）、日线最大回撤 {_pct(block['max_drawdown'])}（恶化 {block['mdd_worsening']:.2%}）"
        )
    score = track["audit"]["factors"][-1]["buckets"]["total"]
    parts.append("R0_DEF 合成得分三分位的总账户年化夏普（低 / 中 / 高）："
                 + " / ".join(f"{score[bucket]['sharpe']:.2f}" for bucket in ("low", "mid", "high")) + "（各支柱的三分位见第 5 节，纯只读诊断）")
    parts.append("触发判定（K16）：" + ("触发 " + RULE_TRIGGER_RUN if verdict["triggered"] else "两场都不过线 → 不触发 " + RULE_TRIGGER_RUN + "（严禁补跑）"))
    return "；".join(parts) + "。"


def _q4(data: Mapping[str, Any]) -> str:
    track = data["track3"]
    views, boot, promotion = track["views"][BASE_TAG], track["bootstrap"], track["promotion"]
    base = views[BASE_JOINT]
    parts = [
        f"基线 {BASE_JOINT}（现役 Q1_GUARD 的纯开发窗同构原型）：0.08% 档跨组中位净夏普 {_num(base['sharpe'])}、0.15% 档 {_num(track['views'][STRESS_TAG][BASE_JOINT]['sharpe'])}、"
        f"日线最大回撤 {_pct(base['max_drawdown'])}、年化收益 {_pct(base['ann_return'])}、最低保证金率 {_pct(base['min_margin_ratio'])}、降杠杆触发 {_int(base['n_triggers'])} 次",
    ]
    for run_id in ("p24_q_bl28_06", "p24_q_regd_06", "p24_q_regd_10", NETTING_RUN):
        block, view = boot[f"{run_id} − {BASE_JOINT}"][BASE_TAG]["sharpe"], views[run_id]
        parts.append(f"{run_id} {_num(view['sharpe'])}（{float(block['point']):+.3f} {_ci(block)}，{_verdict(block)}；回撤 {_pct(view['max_drawdown'])}）")
    netting, block = track["facts"][NETTING_RUN]["netting"][BASE_TAG], boot[f"{NETTING_RUN} − p24_q_regd_10"][BASE_TAG]["sharpe"]
    parts.append(
        f"内部轧差：对同配置不轧差 {float(block['point']):+.4f} {_ci(block, 4)}（{_verdict(block)}）；省费占四腿手续费 {_pct(netting['netting_share_of_fees']['median'])}"
        f"（返还 {_pct(netting['netting_fee_rebate']['median'], 3)}，有配对的小时数 {_int(netting['netting_n_hours_with_netting']['median'])}）"
    )
    maker = track["facts"][BAR_TOUCH_RUN]["maker"]["units"]
    totals = [maker[unit]["total"] for unit in maker]
    block = boot[MAKER_ONLY][MAKER_TAG]["sharpe"]
    parts.append(
        f"触价 Maker：Maker 成交率按笔数 {_pct(_median([item['maker_fill_rate_by_count'] for item in totals]), 1)} / 按名义 "
        f"{_pct(_median([item['maker_fill_rate_by_notional'] for item in totals]), 1)}，回退 Taker 的逆向滑点 {_num(_median([item['adverse_slippage_bps'] for item in totals]), 2)} bps，"
        f"Maker 档净夏普相对理想 Maker {float(block['point']):+.4f} {_ci(block, 4)}（{_verdict(block)}）"
    )
    parts.append("晋级门槛（登记第 5 节第 3 条，五项）：" + "；".join(
        f"{run_id} {block['n_passed']} / 5（未过 {_names(block['failed']) or '无'}）" for run_id, block in promotion["candidates"].items()
    ) + f" → {('五项全过：' + '、'.join(promotion['passed'])) if promotion['passed'] else '没有候选五项全过'}")
    return "；".join(parts) + "。"


def p24_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问（规格书第 0 节 Q1 ~ Q4）的直答，全部由 ``data`` 插值。"""
    return {"track1a": _q1(data), "track1b": _q2(data), "track2": _q3(data), "track3": _q4(data)}


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("track1a", "Q1（Track 1A · 资金级融合 vs 外部体制）", "不经 Z-score 抹平、改用 50 / 50 资金级内部轧差融合保留 L_PM 的跨时点幅度之后，能否击败 REGIME_A / REGIME_D 并压平极差？"),
    ("track1b", "Q2（Track 1B · 架构跨代探索）", "在 20 币决策截面上引入轻量横截面自注意力网络，单时点轻量成本感知训练下能否跑赢同骨架普通 MLP、降低跨家族相关性并把全池 N_eff 推破 2.78？"),
    ("track2", "Q3（Track 2 · 纯规则三支柱外部体制体检）", "把已验证的 Batch 2 外部市场状态用到纯规则 T3_ASVOL 上，各支柱的因果三分位特征如何？零搜参叠加 R0_DEF 能否提升规则底座？"),
    ("track3", "Q4（Track 3 · 四支柱联合统一账户 Q_v2）", "把新冠军 AI 腿接入联合统一账户、叠加跨支柱内部轧差与真实 1H 触价回退 Maker 撮合模型，相对现役模拟盘原型 Q1_GUARD 带来多少真实净夏普、回撤与成本增益？"),
)
KPI_HEADER: tuple[str, ...] = ("对象", "0.08% 净夏普", "极差", "近 10 折净夏普", "年化单边换手", "净损益", "手续费", "日线最大回撤", "0.15% 档净夏普", "6 相位下限")


def _spread_pct(block: Mapping[str, Any] | None, digits: int = 2) -> str:
    """跨集成组的 ``{median, min, max}``，按百分比呈现。"""
    if not block or block.get("median") is None:
        return "—"
    return f"{_pct(block['median'], digits)} [{_pct(block['min'], digits)}, {_pct(block['max'], digits)}]"


def _ci_pct(block: Mapping[str, Any], digits: int = 2) -> str:
    low, high = block.get("ci_low"), block.get("ci_high")
    return "—" if low is None or high is None else f"[{float(low):+.{digits}%}, {float(high):+.{digits}%}]"


def _kpi_row(label: str, code: str, data: Mapping[str, Any]) -> list[str]:
    kpi = data["kpi"][code]
    return [
        label, _num(kpi["sharpe"]), _num(kpi["spread"]), _num(kpi["recent_sharpe"]), f"{_num(kpi['turnover'], 1)}×", _pct(kpi["net"]), _pct(kpi["fees"]),
        _pct(kpi["max_drawdown"]), _num(data["stress_sharpe"].get(code)), _num(data["phase_floor"].get(code)),
    ]


def _contrast_rows(bootstrap: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for name, entry in bootstrap.items():
        full, recent = entry["full"], entry["recent"]
        rows.append([
            name, f"{float(full['sharpe']['point']):+.3f} {_ci(full['sharpe'])}", _verdict(full["sharpe"]),
            f"{float(full['total_return']['point']):+.2%} {_ci_pct(full['total_return'])}", f"{float(recent['sharpe']['point']):+.3f} {_ci(recent['sharpe'])}",
            entry["stable"]["label"],
        ])
    return rows


CONTRAST_HEADER: tuple[str, ...] = ("对照（配对差）", "全期 ΔSharpe [90%]", "读法", "全期 Δ累计净收益 [90%]", "近 10 折 ΔSharpe [90%]", "登记口径的稳定性")


def _g2_rows(promotion: Mapping[str, Any], codes: Sequence[str], labels: Mapping[str, str]) -> list[list[str]]:
    rows = []
    for code in codes:
        block = promotion["candidates"][code]
        rows.append([
            labels.get(code, code),
            *[f"{block[name]['n_core_passed']} / 6（未过 {_names(block[name]['failed']) or '无'}{'' if not block[name]['pending'] else '；暂停判定 ' + _names(block[name]['pending'])}）"
              for name in ("vs_registered", "vs_new_baseline")],
        ])
    return rows


def _g2_note(promotion: Mapping[str, Any]) -> str:
    lists = promotion["review_list"]
    dual = [code for code in lists["vs_registered"] if code in lists["vs_new_baseline"]]
    suspended = promotion["suspension"]
    text = (f"复核提名名单：对正式参照 {_names(lists['vs_registered'])}；对新基线 {_names(lists['vs_new_baseline'])}；双参照都过 {_names(dual)}"
            f"（只写入复核名单，不构成提名或晋级判定）。")
    if suspended["active"]:
        text += f"第五项相关性暂停判定（{suspended['label']}）：不计通过。"
    return text


def render_p24_markdown(data: Mapping[str, Any]) -> str:
    decisions, answers, seal, checks = data["decisions"], data["answers"], data["seal_check"], data["checks"]
    joint = data["window"]["joint"]
    lines: list[str] = [
        f"# {STAGE}", "",
        f"> 生成时间 {data['created_at']} ｜ Gate 1：{ec.GATE_1_LABELS[data['gate_1']]}——{data['gate_1_note'] or '未给出依据'} ｜ 封存核验："
        f"{'通过' if data['sealed'] else '**未通过**'}（{seal['checked_inputs']} / {seal['expected_inputs']} 份输入、{seal['n_series']:,} 条逐组逐档日收益序列，最晚末日 {seal['max_end']}）",
        "",
        f"> 独立 AI 线各轨在 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（{data['window']['ai']['n_folds']} 折）；联合账户与规则腿在纯开发窗 "
        f"{joint['start']} ~ {joint['end']}（{joint['n_days']} 天）。全部数字来自已入库汇总，不重跑、不调参。",
        "", "## 0. 首页四问", "",
    ]
    for key, label, question in QUESTIONS:
        lines.append(f"- **{label}**")
        lines.append(f"  - 问：{question}")
        lines.append(f"  - 答：{answers[key]}")
    lines += ["", "## 1. 输入与核对", ""]
    state = data["correlation"]["evidence"].get("status") or "missing"
    rows = [
        ["Track 3 联合运行（reports/joint/p24_q_*）", str(len(data["track3"]["runs"])), "运行名 / 阶段 / 纯开发窗、AI 源与规则、预算档、轧差与撮合披露、配置快照两个新键与保证金警戒、逐组逐档指标重算、四支柱恒等式 ≤ 1e-9、轧差恒等式 ≤ 1e-13", "通过"],
        ["Track 1A 六格 + Track 1B 叠加格（reports/indep_ai/phase24_research/runs/）", str(len(data["track1a"]["cells"]) + 1), "落盘状态 completed、窗口 / 路径 / 模式、规则逐键、集成组与成本档、恒等式、逐档指标重算、事后敞口观测、预测文件 SHA-256", "通过"],
        ["Track 1B 两场入库运行（reports/indep_ai/p24_*）", str(len(data["track1b"]["runs"])), "集成组 / 成本档 / 逐档指标重算 / 恒等式 / 封存、配置快照登记键、参数量 31,781、--workers 3、融合的两个源", "通过"],
        ["阶段二十三的入库参照（BL_28_R1 / BL_B2_R1 / L_PM / M0_v2 / L0_v2、REGIME_A / REGIME_D）", "7", "阶段二十三同一道闸（配置快照键、Batch 2 面板身份、预测文件 SHA-256、逐档指标重算）", "通过"],
        ["G3F3（p21_g03_f03）、正式参照 p13a_base、新基线 p18_or_g2_0", "3", "集成组 / 成本档 / 逐档指标重算 / 恒等式 / 封存；G3F3 另核配置快照登记键", "通过"],
        ["Track 2（分支柱三分位审计、trigger.json、参照与两场叠加运行的汇总）", "3 份汇总 + 2 份 JSON", "纯开发窗、Regime 模式与作用目标、K16 按汇总重算并与落盘的触发判定逐项核对", "通过"],
        ["Track 0 耗时审计（track0_watch_timing.json）", "1", "四遍回放逐位相同、观测只随开关出现", "通过"],
        ["纯开发窗 T3 参照（相关性第五项）", "1", f"来源核验状态 {state}" + ("" if state == "ok" else f"：{data['correlation']['evidence'].get('label')}"), "通过" if state == "ok" else "缺证"],
    ]
    lines += _table(("输入", "份数", "核对内容", "结果"), rows, left=3)
    lines += [
        "",
        f"- 由日收益重算过指标的序列共 {checks['n_verified_series']:,} 条；账务恒等式最大误差 {checks['identity_max']:.3e}（上限 {IDENTITY_TOL:.0e}）；"
        f"轧差恒等式最大误差 {checks['netting_identity_max']:.3e}（上限 {NETTING_TOL:.0e}）。",
        f"- {BAR_TOUCH_RUN} 的四个 Taker 档与 {NETTING_RUN} 逐位相同（K21：触价撮合模型只在 Maker 档生效）："
        + ("是" if checks["taker_tiers_identical"]["equal"] else "**否**") + "。",
        f"- 条件联合运行：Track 1A {'触发' if decisions['track1a_trigger']['passed'] else '不触发'}、Track 2 {'触发' if decisions['track2_trigger']['passed'] else '不触发'} → "
        f"应有 {decisions['conditional_joint_runs']['expected'] or '无'}，已落盘 {decisions['conditional_joint_runs']['landed'] or '无'}。",
        f"- DSR 试验池（只计 {POOL_UNTIL} 及更早入库的运行）：{data['gate7']['pool']['n_runs']} 场、n_raw {data['gate7']['pool']['n_raw']}、"
        f"N_eff {data['gate7']['pool']['n_eff']:.4f}（任务书引用的基线 {data['neff_baseline']:.2f}）。",
        "",
    ]

    # Track 0
    timing = data["track0"]
    on, off = timing["watch_on"], timing["watch_off"]
    lines += [
        "## 2. Track 0 · 训练内回放剥离 execution_watch", "",
        f"- `{timing['config']}` 第 {timing['fold']} / {timing['n_folds']} 折的拟合段（{timing['n_fit_rows']:,} 行）取最后 {timing['n_chunks']} 个时间块（每块 {timing['chunk_days']} 天，"
        f"{timing['window'][0]} ~ {timing['window'][1]}，{timing['n_decision_samples']:,} 个 UTC 00 主决策样本）；同一份伪预测（种子 {timing['seed']}）按 "
        f"{' → '.join(timing['order'])} 回放四遍，状态逐块接力。",
        "",
    ]
    lines += _table(
        ("训练内回放的规则", "每块秒数：中位 / 均值 / 最大", "两遍合计秒数", "成交笔数", "逐块事后敞口观测"),
        [
            ["`execution_watch: true`（阶段二十三的做法）", f"{on['median']:.4f} / {on['mean']:.4f} / {on['max']:.4f}", " / ".join(f"{value:.2f}" for value in on["totals"]),
             f"{timing['n_fills']:,}", "有"],
            ["`execution_watch: false`（Track 0）", f"{off['median']:.4f} / {off['mean']:.4f} / {off['max']:.4f}", " / ".join(f"{value:.2f}" for value in off["totals"]),
             f"{timing['n_fills']:,}", "无"],
        ],
    )
    lines += [
        "",
        f"观测让训练内的逐块回放慢 {timing['overhead_share']:+.1%}（开 / 关 = {timing['overhead_ratio']:.3f}×）；四遍回放的逐笔成交与逐小时账本全部逐位相同，观测只在开的两遍出现。"
        "这里量的是回放本身（不含模型前向与 ``chunk_cost``）；逐位等价由 ``tests/test_phase24_speedup.py`` 在合成面板上锁住，完整的样本外评估照常带观测。"
        f"耗时只在同一台机器、同一时段内可比（本次世界构建 {timing['world_build_sec']:.1f} 秒）。", "",
    ]

    # Track 1A
    track = data["track1a"]
    lines += ["## 3. Track 1A · 资金级 50 / 50 内部轧差融合（21 折开发窗，db03 + 统一 P0 基线）", "", "### 3.1 总览（基准档 0.08%，跨集成组中位数）", ""]
    rows = [_kpi_row(f"{cell_id}：{track['labels'][cell_id]}", cell_id, data) for cell_id in T1A_CONTINUOUS]
    rows += [_kpi_row(f"参照 {code}：{REF_LABELS[code]}", code, data) for code in ("BL_28_R1", "BL_B2_R1", "REGIME_A", "REGIME_D", "L_PM", "M0_v2")]
    lines += _table(KPI_HEADER, rows)
    lines += ["", "### 3.2 资金级融合引擎的事实（基准档）", ""]
    rows = []
    for cell_id in T1A_CONTINUOUS:
        engine = track["engine"][cell_id]
        rows.append([
            cell_id, _int(engine["n_fills"]), _int(engine["n_netted_fills"]), _int(engine["n_internal_offset"]), f"{_num(engine['internal_offset_notional'], 1)}×",
            _int(engine["n_account_reduces"]), f"{_num(engine['account_reduce_notional'], 1)}×", _num(engine["max_sub_symbol_weight"], 4),
            " / ".join(_pct(engine["leg_net"][leg]) for leg in sorted(engine["leg_net"])),
        ])
    lines += _table(("格", "两腿成交笔数", "开盘内部净额成交笔数", "两腿指令相互抵消笔数", "抵消的名义（初始净值倍数）", "账户级必要减仓笔数", "必要减仓名义（初始净值倍数）", "单币权重上限", "各腿净损益"), rows)
    lines += ["", "### 3.3 登记对照的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）", ""]
    lines += _table(CONTRAST_HEADER, _contrast_rows(track["bootstrap"]))
    lines += ["", "### 3.4 1,000 U 受限格（基准档；连续数量参照 = p24_cap_b2_d）", ""]
    rows = []
    for cell_id in track["k1000"]:
        block = track["constrained"][cell_id]
        watch = "—" if block["watch_hours"] is None else f"{_int(block['watch_hours'])} / {_int(block['watch_longest'])} / {_num(block['watch_max_excess'], 1)} U（{'完整' if block['watch_complete'] else '不完整'}）"
        rows.append([
            f"{cell_id}：{track['labels'][cell_id]}", _num(block["sharpe"]), _num(block["spread"]), _num(block["drawdown"], signed=True), _pct(block["reject_share"]),
            _int(block["reject_count"]), _int(block["orders"]), watch, _int(block["residual_hours"]),
        ])
    lines += _table(("格", "净夏普", "极差", "相对连续数量的回撤", "拒单名义占比", "拒单笔数", "请求订单笔数", "事后敞口观测（小时 / 最长 / 最大越限 U）", "残仓小时"), rows, left=1)
    trigger = track["trigger"]
    lines += [
        "", "### 3.5 触发判定（K8）", "",
        "- " + _trigger_text(trigger) + "。",
        f"- 对照的 REGIME_D 读数 {trigger['reference_regime_d']:.4f}（取自 p23_blend_best_regime_d 的入库汇总）；1,000 U 回撤 = 同路径连续数量格与受限格的净夏普之差"
        f"（{', '.join(f'{name} {_num(value, signed=True)}' for name, value in trigger['k1000_drop'].items())}）。",
        "", "### 3.6 G2 六项核心门槛（两套参照并列；只描述）", "",
    ]
    lines += _table(("候选", "对正式参照（p13a_base）", "对新基线（p18_or_g2_0）"), _g2_rows(track["promotion"], T1A_CONTINUOUS, track["labels"]), left=3)
    lines += ["", _g2_note(track["promotion"]), ""]

    # Track 1B
    track = data["track1b"]
    lines += ["## 4. Track 1B · 横截面注意力多任务网络 mlp_cs_attn（21 折开发窗，strict_v2，28 维，单时点成本感知）", "", "### 4.1 单腿与融合、叠加的总览（基准档 0.08%）", ""]
    rows = [_kpi_row(f"{code}：{track['labels'][code]}", code, data) for code in AI_CANDIDATES]
    rows += [_kpi_row(f"参照 {code}：{label}", code, data) for code, label in (
        ("M0_v2", "多任务 MLP 28 维（六时点成本感知）"), (G3F3_CODE, "Phase 21 的 G3F3（六时点成本感知）"), ("L0_v2", "LightGBM 28 维"), ("BL_28_R1", REF_LABELS["BL_28_R1"]),
        ("REGIME_D", REF_LABELS["REGIME_D"]),
    )]
    lines += _table(KPI_HEADER, rows)
    lines += ["", "### 4.2 登记对照的配对 Bootstrap", ""]
    lines += _table(CONTRAST_HEADER, _contrast_rows(track["bootstrap"]))
    lines += ["", "### 4.3 基准档日收益的相关系数（逐集成组与跨组中位数）", ""]
    lines += _table(("配对", *GROUPS, "跨组中位"), [[name, *(_num(block["groups"][group]) for group in GROUPS), _num(block["median"])] for name, block in track["correlation"].items()])
    lines += ["", "### 4.4 G2 六项核心门槛（两套参照并列；只描述）", ""]
    lines += _table(("候选", "对正式参照（p13a_base）", "对新基线（p18_or_g2_0）"), _g2_rows(track["promotion"], AI_CANDIDATES, CODE_LABELS), left=3)
    lines += ["", _g2_note(track["promotion"]), ""]
    gate7 = data["gate7"]
    lines += ["### 4.5 第七项观察门槛：DSR（只观察、不作一票否决）", "",
              f"试验池 {gate7['pool']['n_runs']} 场、n_raw {gate7['pool']['n_raw']}、N_eff {gate7['pool']['n_eff']:.4f}、sr_var_daily {gate7['pool']['sr_var_daily']:.4e}、"
              f"期望最大夏普 {float(gate7['pool']['expected_max_sr']['n_eff']['annual']):.4f}（按 N_eff）/ {float(gate7['pool']['expected_max_sr']['n_raw']['annual']):.4f}（按 n_raw）；"
              f"中位集成组 DSR(N_eff) ≥ {DSR_PASS:.2f} 记通过。", ""]
    rows = []
    for code, block in gate7["by_code"].items():
        rows.append([_label(code), block["unit"], _num(block["sr_annual"]), _num(block["skew"], 2), _num(block["kurt"], 2),
                     _num(block["psr"], 4), _num(block["dsr_neff"], 4), _num(block["dsr_nraw"], 4), f"{block['n_passed']} / {block['n_units']}"])
    lines += _table(("对象", "中位集成组", "年化夏普", "偏度", "Pearson 峰度", "PSR", "DSR(N_eff)", "DSR(N_raw)", "过 DSR(N_eff) 的集成组"), rows, left=2)
    lines += ["", "### 4.6 训练诊断（逐折登记的跨折中位数 [最小, 最大]）", ""]
    rows = []
    for code in (CS_CODE, "M0_v2", G3F3_CODE):
        block = track["training"][code]
        rows.append([_label(code), _int(block["n_params"]), _spread(block["val_loss"], 4), _spread(block["best_epoch"], 0),
                     _spread(block["n_epochs"], 0), str(block["n_first_epoch_best"]), f"{block['train_seconds']:,.0f}", f"{block['peak_gpu_mb']:.0f}"])
    lines += _table(("对象", "参数量", "验证损失", "最佳轮", "轮数", "最佳轮 = 1 的折数", "训练合计秒", "显存峰值 MB"), rows, left=1)
    lines += ["", "### 4.7 稳健性复核：五档成本与三段时代（基准口径见 4.1；每格是跨集成组中位数）", ""]
    rows = []
    for code in (CS_CODE, BLEND_CODE, OVERLAY_CODE, "M0_v2"):
        robust = data["robustness"][code]
        rows.append([code, *(_num(robust["cost"][tag]["sharpe"]) for tag in LEVEL_TAGS),
                     *(_pct(robust["eras"][name]["total_return"]["median"]) for name, _, _ in c9.P13_ERAS)])
    lines += _table(("对象", "0.05%", "0.08%", "0.10%", "0.15%", "Maker", *[name.split("（")[0] for name, _, _ in c9.P13_ERAS]), rows)
    lines += ["", "### 4.8 防空仓清单（跨集成组中位数；本地逐单明细缺失的项记 —）", ""]
    rows = []
    for code in (CS_CODE, BLEND_CODE, OVERLAY_CODE, "M0_v2"):
        block = data["anti_flat"][code]
        rows.append([code, _pct(block["avg_gross_exposure"]), _pct(block["holding_share"]),
                     _num(block["longest_flat_stretch_days"], 0), f"{_num(block['turnover_scaled'], 1)}×", _int(block["n_fills"]), _pct(block["max_drawdown"]), _pct(block["worst_month"])])
    lines += _table(("对象", "平均总敞口", "持仓小时占比", "最长空仓（天）", "按成交前权益折算的换手", "成交笔数", "日线最大回撤", "最差月"), rows)
    lines += [""]

    # Track 2
    track = data["track2"]
    lines += ["## 5. Track 2 · 纯规则三支柱 T3_ASVOL 的外部因果体制体检（纯开发窗）", "", "### 5.1 分支柱因果三分位（年化夏普 / 日均 bps / 天数；只读诊断）", ""]
    rows = []
    for factor in track["audit"]["factors"]:
        for pillar, label in PILLARS:
            buckets = factor["buckets"][pillar]
            cells = [f"{buckets[bucket]['sharpe']:.2f} / {buckets[bucket]['mean_bps']:.2f} / {buckets[bucket]['n_days']}" if buckets.get(bucket) and buckets[bucket].get("n_days") else "—" for bucket in BUCKETS]
            gap = "—" if not buckets["low"].get("n_days") or not buckets["high"].get("n_days") else f"{buckets['high']['sharpe'] - buckets['low']['sharpe']:+.2f}"
            rows.append([factor["label"] if pillar == "total" else "", label, *cells, gap])
    lines += _table(("因子", "支柱", "低", "中", "高", "无因果分位", "高 − 低（夏普）"), rows)
    lines += ["", f"口径：{track['audit']['bucket_rule']}；{track['audit']['formula_version']}。", "", "### 5.2 两场零搜参叠加对照", ""]
    reference, verdict = track["reference"], track["verdict"]
    rows = [[f"{RULE_REF}（参照，不重跑）", "off", _num(reference["sharpe_008"]), "—", _num(reference["sharpe_015"]), "—", _pct(reference["ann_return"]), _pct(reference["total_return"]),
             _pct(reference["max_drawdown"]), "—", " / ".join(_pct(reference[key]) for key in ("cta_pnl", "carry_pnl", "oi_pnl"))]]
    for run_id, block in track["runs"].items():
        mine = verdict["runs"][run_id]
        rows.append([f"{run_id}：{RULE_LABELS[run_id]}", "defensive", _num(block["sharpe_008"]), _num(mine["delta_sharpe_008"], signed=True), _num(block["sharpe_015"]),
                     _num(mine["delta_sharpe_015"], signed=True), _pct(block["ann_return"]), _pct(block["total_return"]), _pct(block["max_drawdown"]),
                     f"{mine['mdd_worsening']:.2%}", " / ".join(_pct(block[key]) for key in ("cta_pnl", "carry_pnl", "oi_pnl"))])
    lines += _table(("运行", "regime_scale_mode", "0.08% 净夏普", "Δ", "0.15% 净夏普", "Δ", "年化收益", "全期收益", "日线最大回撤", "回撤恶化", "CTA / Carry / OI_Rev 损益"), rows)
    lines += ["", "### 5.3 触发判定（K16）", ""]
    thresholds = verdict["thresholds"]
    for run_id, block in verdict["runs"].items():
        lines.append(
            f"- {run_id}：0.08% 档增量 {block['delta_sharpe_008']:+.4f} {'>' if block['conditions']['delta_sharpe_008'] else '≤'} {thresholds['delta_sharpe_008_min']:.2f}；"
            f"回撤恶化 {block['mdd_worsening']:.2%} {'≤' if block['conditions']['mdd_worsening'] else '>'} {thresholds['mdd_worsening_cap']:.1%}；"
            f"0.15% 档增量 {block['delta_sharpe_015']:+.4f} {'>' if block['conditions']['delta_sharpe_015'] else '≤'} {thresholds['delta_sharpe_015_min']:.2f} → {'过线' if block['passed'] else '不过线'}。"
        )
    lines += [f"- 胜出场 Track2_best = {verdict['track2_best'] or '无'} → " + (f"触发 {RULE_TRIGGER_RUN}" if verdict["triggered"] else f"不触发 {RULE_TRIGGER_RUN}（严禁补跑）") + "。", ""]

    # Track 3
    track = data["track3"]
    views, facts = track["views"], track["facts"]
    lines += ["## 6. Track 3 · 四支柱联合统一账户 Q_v2（纯开发窗，全部带 all_perp_deleverage）", "", "### 6.1 主战绩表（跨集成组中位数 [最小, 最大]）", ""]
    rows = []
    for run_id, block in track["runs"].items():
        base, stress, maker = views[BASE_TAG][run_id], views[STRESS_TAG][run_id], views[MAKER_TAG][run_id]
        ideal = views[MAKER_TAG][NETTING_RUN]["sharpe"] if run_id == BAR_TOUCH_RUN else maker["sharpe"]
        touch = maker["sharpe"] if run_id == BAR_TOUCH_RUN else None
        label = f"{run_id}（AI：{block['ai_source']} / {block['ai_rules']} / {block['budget']}；轧差 {'开' if block['netting'] else '关'}；Maker {block['maker']}）"
        rows.append([
            label, f"{_num(base['sharpe'])} {_range_row(base)}", f"{_num(stress['sharpe'])} {_range_row(stress)}", _num(ideal), _num(touch),
            _pct(base["ann_return"]), _pct(base["max_drawdown"]), _pct(base["min_margin_ratio"]), f"{_int(base['n_triggers'])}（{_range_row(base, 'n_triggers')}）",
        ])
    lines += _table(
        ("运行", "0.08% 净夏普 [最小, 最大]", "0.15% 净夏普 [最小, 最大]", "理想 Maker 净夏普", "触价 Maker 净夏普", "年化收益", "日线最大回撤", "最低保证金率", "降杠杆触发次数 [最小, 最大]"),
        rows, left=1,
    )
    lines += [
        "",
        f"「理想 Maker」= 同一配置在 ideal 撮合模型下的 Maker 档（{BAR_TOUCH_RUN} 的这一格取 {NETTING_RUN} 的读数）；「触价 Maker」只有 {BAR_TOUCH_RUN} 有。"
        "基线 p24_q_base_a3 是现役 Q1_GUARD 的纯开发窗同构原型。", "",
        "### 6.2 账户、保证金与 AI 腿（基准档）", "",
    ]
    rows = []
    for run_id in track["runs"]:
        base = views[BASE_TAG][run_id]
        rows.append([
            run_id, _pct(base["ann_vol"]), _num(base["sortino"]), _num(base["calmar"]), _pct(base["win_rate"], 1), _pct(base["min_margin_ratio"]),
            " / ".join(_int(base["group_triggers"][group]) for group in GROUPS), _num(base["max_perp_gross_leverage"]), _int(base["hours_above_cap"]),
            _pct(base["ai_leg"]["net"]), f"{_num(base['ai_leg']['turnover'], 1)}×", _num(base["ai_leg"]["attributed_sharpe"]), _num(base["ai_leg"]["max_mtm_leverage"], 3),
        ])
    lines += _table(("运行", "年化波动", "索提诺", "卡玛", "日胜率", "最低保证金率", f"降杠杆触发（{' / '.join(GROUPS)}）", "永续名义杠杆最高", "超限小时", "AI 腿净损益", "AI 腿年化单边换手", "AI 腿归因夏普", "AI 腿盯市杠杆最高"), rows)
    lines += ["", "### 6.3 四支柱收益归因（0.08% 档，初始净值单位）", ""]
    rows = []
    for run_id in track["runs"]:
        pillars = views[BASE_TAG][run_id]["pillars"]
        rebate = facts[run_id]["netting"]
        rows.append([
            run_id, _pct(pillars["total_pnl"]), _pct(pillars["cta_pnl"]), _pct(pillars["carry_pnl"]), _pct(pillars["oi_pnl"]), _pct(pillars["ai_pnl"]),
            _pct(pillars["funding_net_total"]), _pct(pillars["fees_total"]), "—" if rebate is None else _pct(rebate[BASE_TAG]["netting_fee_rebate"]["median"], 3),
            _int(sum(views[BASE_TAG][run_id]["n_trades"].values())),
        ])
    lines += _table(("运行", "合计", "CTA", "Carry", "OI_Rev", "AI", "资金费净额", "四腿手续费", "轧差返还", "成交笔数（CTA / Carry / OI / AI 合计）"), rows)
    lines += ["", "### 6.4 跨支柱内部轧差（carry.account.internal_netting）", ""]
    rows = []
    for run_id in (NETTING_RUN, BAR_TOUCH_RUN):
        for tag in LEVEL_TAGS:
            block = facts[run_id]["netting"][tag]
            rows.append([run_id, tag, _spread_pct(block["netting_fee_rebate"], 3), _spread_pct(block["netting_notional_saved"], 1), _spread_pct(block["netting_share_of_fees"], 2),
                         _spread(block["netting_n_hours_with_netting"], 0), _int(block["netting_n_symbol_hours"]), f"{block['netting_identity_error']['max']:.1e}"])
    lines += _table(("运行", "成本档", "返还手续费（占初始净值）", "节省名义（占初始净值）", "占四腿手续费", "有配对的小时数", "配对的合约小时数", "全期恒等式误差（最大）"), rows, left=2)
    lines += [
        "",
        "只统计同一撮合小时、同一合约上两条永续腿方向相反的 1H open 常规单；止损 / 缺线强平 / 盘后降杠杆与 Carry 现货腿不进配对池。"
        "返还直接计入 USDT_Cash，各腿的持仓与自己的费用科目不动。", "",
        f"### 6.5 触价回退 Maker 撮合（{BAR_TOUCH_RUN}；只影响 Maker 专项档）", "",
        f"规则：买入 low < open、卖出 high > open 严格击穿才按 1H open + Maker 费率成交，否则按该小时 close + Taker 费率回退。四个 Taker 档与 {NETTING_RUN} 逐位相同："
        + ("是" if track["taker_tiers_identical"]["equal"] else "**否**") + "。", "",
    ]
    rows = []
    for unit in GROUPS:
        for leg, label in MAKER_LEGS:
            block = facts[BAR_TOUCH_RUN]["maker"]["units"][unit][leg]
            rows.append([
                unit, label, _int(block["n_regular"]), _pct(block["maker_fill_rate_by_count"], 2), _pct(block["maker_fill_rate_by_notional"], 2), _int(block["n_taker_fallback"]),
                _num(block["adverse_slippage_bps"], 2), _pct(block["adverse_slippage_notional"], 3), _pct(block["extra_fee_vs_ideal"], 3),
            ])
    lines += _table(("集成组", "腿", "常规单笔数", "Maker 成交率（按笔）", "Maker 成交率（按名义）", "回退 Taker 笔数", "逆向滑点（bps）", "逆向滑点（净值）", "相对理想 Maker 多付的手续费"), rows)
    lines += [
        "",
        "读法：逆向滑点 = 回退成交价（该小时 close）与 1H open 之差按不利方向记号（正 = 不利，负 = 回退价好于开盘价），只观测、已含在成交价里不另扣；"
        "「相对理想 Maker 多付的手续费」= 实际的 Maker + 回退 Taker 手续费 − 同一批单若全部按开盘价以 Maker 成交的手续费。", "",
    ]
    lines += ["### 6.6 相对基线与相邻路径的配对 Bootstrap（三档各做一遍；仅 Maker 档的对照只在 Maker 档）", ""]
    rows = []
    for name, entry in track["bootstrap"].items():
        cells = [name]
        for tag in JOINT_TAGS:
            block = entry.get(tag)
            cells.append("—" if block is None else f"{float(block['sharpe']['point']):+.4f} {_ci(block['sharpe'], 4)}")
        cells.append("—" if BASE_TAG not in entry else f"{float(entry[BASE_TAG]['total_return']['point']):+.2%} {_ci_pct(entry[BASE_TAG]['total_return'])}")
        cells.append("—" if STRESS_TAG not in entry else f"{float(entry[STRESS_TAG]['total_return']['point']):+.2%} {_ci_pct(entry[STRESS_TAG]['total_return'])}")
        rows.append(cells)
    lines += _table(("对照", "0.08% ΔSharpe [90%]", "0.15% ΔSharpe [90%]", "Maker ΔSharpe [90%]", "0.08% Δ累计净收益 [90%]", "0.15% Δ累计净收益 [90%]"), rows)
    lines += ["", "### 6.7 晋级门槛（登记第 5 节第 3 条；基线 p24_q_base_a3，五项都过才算）", ""]
    promotion = track["promotion"]
    rows = []
    for run_id, block in promotion["candidates"].items():
        checks_ = block["checks"]
        rows.append([
            run_id,
            f"{_yes(checks_['a']['passed'])}（{_num(checks_['a']['gain'], signed=True)}，绝对值 {_num(checks_['a']['abs'])}）",
            f"{_yes(checks_['b']['passed'])}（{_pct(checks_['b']['max_drawdown'])}，相对基线 {_num(checks_['b']['worsening'] * 100, 2, signed=True)} 个百分点）",
            f"{_yes(checks_['c']['passed'])}（{_num(checks_['c']['sharpe_015'])}）",
            f"{_yes(checks_['d']['passed'])}（触发次数不高于基线的同一集成组：{'是' if checks_['d']['triggers_not_above'] else '否'}；"
            f"各集成组最低保证金率 " + " / ".join(_pct(checks_['d']['group_min_margin_ratio'][group]) for group in GROUPS)
            + f"（{'都 ≥ ' + format(float(promotion['thresholds']['min_margin_ratio_floor']), '.0%') + '，放行' if checks_['d']['margin_ok'] else '没有全部过线'}））",
            f"{_yes(checks_['e']['passed'])}（Gate 1 {checks_['e']['gate_1']}；封存核验{'通过' if checks_['e']['sealed'] else '未通过'}）", f"{block['n_passed']} / 5",
        ])
    lines += _table(("候选", *(text for _, text in PROMOTION_ITEMS), "通过项"), rows, left=6)
    base_facts = promotion["baseline_facts"]
    lines += [
        "",
        f"基线读数：0.08% 档净夏普 {_num(base_facts['sharpe'])}、0.15% 档 {_num(base_facts['sharpe_015'])}、日线最大回撤 {_pct(base_facts['max_drawdown'])}、"
        f"降杠杆触发（{' / '.join(GROUPS)}）{' / '.join(_int(base_facts['group_triggers'][group]) for group in GROUPS)}。",
        f"结论：{('五项全过的候选：' + '、'.join(promotion['passed'])) if promotion['passed'] else '没有候选五项全过'}；只描述，不触发盲测解封。", "",
    ]

    lines += ["## 7. 口径说明与注意事项", ""]
    lines += [f"- {note}" for note in data["caveats"]]
    lines += [f"- {decisions['scope']}", ""]
    return "\n".join(lines)


def _range_row(view: Mapping[str, Any], key: str = "sharpe") -> str:
    values = [view["group_sharpes"][group] for group in GROUPS] if key == "sharpe" else [view["group_triggers"][group] for group in GROUPS]
    clean = [float(value) for value in values if value is not None]
    if len(clean) != len(GROUPS):
        return "—"
    return f"[{_int(min(clean))}, {_int(max(clean))}]" if key != "sharpe" else f"[{_num(min(clean))}, {_num(max(clean))}]"
