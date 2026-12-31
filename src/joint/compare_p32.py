"""阶段三十二横向对比与一页决策摘要（docs/PHASE32_REGISTER.md 第 1 ~ 3 节、规格书第 6 节；口径 K32-8 / K32-11 / K32-12）。

只读已落盘的产物：Track 1A 的四个多批格与 12 个小资金离散格、Track 1B 的四个暴跌防线格及其逐单明细、Track 2 的 ``p32_mlp_asym_ls`` 与六个派生格
（+ 六个 ``_r2`` 对照）、Track 3 的 ``p32_tcn_ca`` 与三个融合格（+ 条件格）、条件触发的 ``Q_v4`` 联合运行、阶段二十三 / 二十八的入库参照与 21 折
开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、不改任何阈值，写 ``reports/joint/phase32_arch_breakthrough/comparison.md`` 与 ``.json``。

四个门禁（``K_TRANCHE32`` / ``K_SELLOFF32`` / ``K_ASYM32`` / ``K_BLEND3_32``）与 ``Q_v4`` 五道联合门槛都按落盘汇总重算；条件触发的联合运行未触发却
落了盘、达触发却没有跑齐，都拒绝生成报告。全部只读审计函数在 :mod:`src.indep_ai.cells` 的阶段三十二节。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import REPO_ROOT
from ..indep_ai import backtester as bt
from ..indep_ai import blend as bld
from ..indep_ai import cells as ce
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p23 as c23
from . import compare_p24 as c24
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..indep_ai import pipeline as ai

STAGE = "阶段三十二 纯架构突破旗舰轮：多批分时与暴跌防线、多空解耦与挤空风控、原始序列 TCN 第三家族 · 横向对比"
OUT_DIR = "reports/joint/phase32_arch_breakthrough"
MATRIX_PATH = ce.P32_MATRIX_PATH
BASE_TAG: str = c24.BASE_TAG
STRESS_TAG = "0.1500%"
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
HOURS: tuple[int, ...] = bt.PHASE_HOURS
POOL_UNTIL = "阶段三十二"
BOOT: dict[str, Any] = dict(c20.BOOT)

# 对象登记：对照（阶段二十三 / 二十八入库）+ 本阶段训练场 + 零重训格。``kind`` = cell（reports/<folder>/<id>/summary.json）或 run（reports/indep_ai/<id>/）
OBJECTS: dict[str, dict[str, str]] = {
    "REGIME_D": {"kind": "cell", "folder": ce.P23_RUNS_DIR, "id": "p23_blend_best_regime_d", "fills": "outputs/p23_cells/p23_blend_best_regime_d", "prefix": "fills_"},
    "BL_28_R1": {"kind": "run", "folder": "reports/indep_ai", "id": "p23_blend_base_v2_r1", "fills": "outputs/p23_blend_base_v2_r1", "prefix": "fills_base_"},
    "MH_7030": {"kind": "cell", "folder": "reports/indep_ai/phase28_mh/runs", "id": "p28_mh_24_168_7030", "fills": "outputs/p28_mh_cells/p28_mh_24_168_7030", "prefix": "fills_"},
    "LGBM": {"kind": "run", "folder": "reports/indep_ai", "id": "p23_lgbm_base_v2", "fills": "outputs/p23_lgbm_base_v2", "prefix": "fills_base_"},
    "MLP": {"kind": "run", "folder": "reports/indep_ai", "id": "p23_mlp_base_v2", "fills": "outputs/p23_mlp_base_v2", "prefix": "fills_base_"},
    "ASYM": {"kind": "run", "folder": "reports/indep_ai", "id": ce.P32_ASYM_RUN, "fills": "outputs/" + ce.P32_ASYM_RUN, "prefix": "fills_base_"},
    "TCN": {"kind": "run", "folder": "reports/indep_ai", "id": ce.P32_TCN_RUN, "fills": "outputs/" + ce.P32_TCN_RUN, "prefix": "fills_base_"},
}
for _cell_id, _track in (
    ("p32_tranche1_check", "1a"), ("p32_tranche3_raw", "1a"), ("p32_tranche3_regd", "1a"), ("p32_tranche6_regd", "1a"),
    ("p32_selloff_open50_raw", "1b"), ("p32_selloff_open50_regd", "1b"), ("p32_selloff_open00_regd", "1b"), ("p32_selloff_open50_mh", "1b"),
    ("p32_mlp_asym_dir", "2"), ("p32_mlp_asym_sqgate", "2"), ("p32_mlp_asym_unif_short", "2"),
    ("p32_blend_asym_dir_regd", "2"), ("p32_blend_asym_sqgate_regd", "2"), ("p32_blend_asym_unif_regd", "2"),
    ("p32_blend_lgbm_tcn_regd", "3"), ("p32_blend3_eq_raw", "3"), ("p32_blend3_eq_regd", "3"), ("p32_blend3_asym_regd", "3"),
    *((f"{base}_k{capital}_u{int(mn)}", "1a") for base in ("p32_tranche3_regd", "p32_tranche6_regd") for capital in (1000, 2000, 3000) for mn in (5.0, 10.0)),
):
    OBJECTS[_cell_id] = {"kind": "cell", "folder": ce.P32_TRACK_DIRS[_track] + "/runs", "id": _cell_id, "fills": f"outputs/{ce.P32_TRACK_DETAILS[_track]}/{_cell_id}", "prefix": "fills_"}
LABELS: dict[str, str] = {
    "REGIME_D": "REGIME_D（BL_28_R1 + R0_DEF + D 0.50，现役 AI 腿）", "BL_28_R1": "BL_28_R1（LGBM × MLP 等权融合）", "MH_7030": "MH_7030（24H × 168H 70 / 30）",
    "LGBM": "28 维 LightGBM", "MLP": "28 维多任务 MLP（M0 骨架）", "ASYM": "mlp_asym_ls（多空解耦 + 挤空头，原始 y_dir）", "TCN": "tcn_ca（滚动 4H 因果序列 TCN，Branch B）",
    "p32_tranche1_check": "退化核对（多批 [0] + R0_DEF + D）", "p32_tranche3_raw": "3 批无 Regime / D（对照）", "p32_tranche3_regd": "3 批 + R0_DEF + D 0.50（主候选）",
    "p32_tranche6_regd": "6 批 + R0_DEF + D 0.50（主候选）", "p32_selloff_open50_raw": "BL_28_R1 + 暴跌防线 0.50", "p32_selloff_open50_regd": "REGIME_D + 暴跌防线 0.50（主候选）",
    "p32_selloff_open00_regd": "REGIME_D + 暴跌防线 0.00（主候选）", "p32_selloff_open50_mh": "MH_7030 + 暴跌防线 0.50",
    "p32_mlp_asym_dir": "M1/M2 单腿（dir）", "p32_mlp_asym_sqgate": "M3 单腿（sqgate）", "p32_mlp_asym_unif_short": "CTRL 单腿（unif_short）",
    "p32_blend_asym_dir_regd": "50% LGBM + 50% dir + R0_DEF + D", "p32_blend_asym_sqgate_regd": "50% LGBM + 50% M3 + R0_DEF + D", "p32_blend_asym_unif_regd": "50% LGBM + 50% CTRL + R0_DEF + D",
    "p32_blend_lgbm_tcn_regd": "50% LGBM + 50% TCN + R0_DEF + D", "p32_blend3_eq_raw": "1/3 LGBM + 1/3 MLP + 1/3 TCN", "p32_blend3_eq_regd": "三家族等权 + R0_DEF + D（主候选）",
    "p32_blend3_asym_regd": "1/3 LGBM + 1/3 asym_best + 1/3 TCN + R0_DEF + D（条件格）",
}
TRANCHE_GATE_CELLS: tuple[str, ...] = ("p32_tranche3_regd", "p32_tranche6_regd")
SELLOFF_GATE_CELLS: tuple[str, ...] = ("p32_selloff_open50_regd", "p32_selloff_open00_regd")
SELLOFF_REFERENCE: dict[str, str] = {"p32_selloff_open50_raw": "BL_28_R1", "p32_selloff_open50_regd": "REGIME_D", "p32_selloff_open00_regd": "REGIME_D", "p32_selloff_open50_mh": "MH_7030"}
ASYM_STANDALONE: dict[str, str] = {"p32_mlp_asym_dir": "dir", "p32_mlp_asym_sqgate": "sqgate", "p32_mlp_asym_unif_short": "unif_short"}
ASYM_ELIGIBLE: tuple[str, ...] = ("dir", "sqgate")  # K_ASYM32 的合法候选：CTRL（unif_short）只是等空头预算对照，不进 Q_v4 资格
ASYM_BLEND: dict[str, str] = {"dir": "p32_blend_asym_dir_regd", "sqgate": "p32_blend_asym_sqgate_regd", "unif_short": "p32_blend_asym_unif_regd"}
BLEND3_CELLS: tuple[str, ...] = ("p32_blend3_eq_regd", "p32_blend3_asym_regd")
R2_CELLS: tuple[str, ...] = tuple(f"{name}_r2" for name in (*ASYM_STANDALONE, *ASYM_BLEND.values()))
SMALL_CELLS: tuple[str, ...] = tuple(f"{base}_k{capital}_u{int(mn)}" for base in TRANCHE_GATE_CELLS for capital in (1000, 2000, 3000) for mn in (5.0, 10.0))
CONDITIONAL_CELLS: tuple[str, ...] = ("p32_blend3_asym_regd", *R2_CELLS)  # 条件格（K_ASYM32 standalone 过线才跑的融合格、--r2 另跑的并行检查点对照）：不在必跑清单里
# 二次返工 V2-P1-3：strict 模式的完整必跑清单——对照与训练场（ASYM / TCN 在内）+ 全部必跑派生格；逐位对账记录 FAST_FIT 另由 fast_fit_problems 核验
MANDATORY_P32: tuple[str, ...] = (
    "REGIME_D", "BL_28_R1", "MH_7030", "LGBM", "MLP", "ASYM", "TCN", "p32_tranche1_check", *TRANCHE_GATE_CELLS, "p32_tranche3_raw", *SELLOFF_GATE_CELLS,
    "p32_selloff_open50_raw", "p32_selloff_open50_mh", *SMALL_CELLS, *ASYM_STANDALONE, *ASYM_BLEND.values(), "p32_blend_lgbm_tcn_regd", "p32_blend3_eq_raw", "p32_blend3_eq_regd",
)
FAST_FIT_REQUIRED_VERDICT = "ALL IDENTICAL"
YEARS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
BIG_UP_DAY = ce.P32_BIG_UP_DAY


# --------------------------------------------------------------------------------------
# 读入与读数
# --------------------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def object_path(root: Path, code: str) -> Path:
    obj = OBJECTS[code]
    return root / obj["folder"] / obj["id"] / "summary.json"


def landed(root: Path, code: str) -> bool:
    return object_path(root, code).is_file()


def fills_path(root: Path, code: str, group: str) -> Path:
    obj = OBJECTS[code]
    return root / obj["fills"] / f"{obj['prefix']}{group}.csv"


def load_summaries(root: Path, codes: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """读入已落盘的对象汇总（缺的跳过，调用方按需报错）。"""
    out: dict[str, dict[str, Any]] = {}
    for code in (codes or OBJECTS):
        path = object_path(root, code)
        if path.is_file():
            out[code] = _load_json(path)
    return out


def facts_of(summary: Mapping[str, Any], windows: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """一个候选在门禁与体检表里用到的全部读数（复用阶段三十的口径 K30-1 / K30-2）。多批格（B 路径）没有六单时点重放：有 ``phases_a_equivalent``
    （A 等价规则）就用它，否则六时点各项记 ``None``；受限格没有 0.15% 档。"""
    try:
        return ce.p30_candidate_facts(summary, windows, BASE_TAG)
    except KeyError:
        pass
    units = ce._p25_units(summary)
    per_group = units[next(iter(units))]
    phase_units = {g: {str(h): blk for h, blk in units[g]["phases"].items()} for g in units} if per_group.get("phases") else (
        {g: {h: {"metrics": blk["metrics"]} for h, blk in units[g]["phases_a_equivalent"].items()} for g in units} if per_group.get("phases_a_equivalent") else None
    )
    base = {
        "utc00_08": ce.p25_median_sharpe(summary, BASE_TAG), "utc00_15": None, "mdd": ce.p25_median_mdd(summary, BASE_TAG), "ann_turnover": ce.p25_turnover(summary, BASE_TAG),
        "seed_range": ce.p25_seed_range(summary, BASE_TAG), "reversal": ce.p30_reversal(summary, windows, BASE_TAG), "m123": ce.p30_m123(summary, BASE_TAG),
    }
    try:
        base["utc00_15"] = ce.p25_median_sharpe(summary, STRESS_TAG)
    except KeyError:
        pass
    base["reversal_sum"] = base["reversal"]["sum"]["median"]
    if phase_units is None:
        base.update({"six_phase_median": None, "six_phase_min": None, "six_phase_per_phase": {str(h): None for h in HOURS}})
    else:
        medians = [float(np.median([float(phase_units[g][str(h)]["metrics"]["sharpe"]) for g in phase_units])) for h in HOURS]
        base.update({"six_phase_median": float(np.median(medians)), "six_phase_min": float(min(medians)), "six_phase_per_phase": {str(h): m for h, m in zip(HOURS, medians, strict=True)}})
    return base


def daily_of(summary: Mapping[str, Any], tag: str = BASE_TAG) -> dict[str, tuple[list[str], np.ndarray]]:
    return ce.p25_daily(summary, tag)


def fills_of(root: Path, code: str, groups: Sequence[str] = GROUPS) -> dict[str, Any]:
    return {group: ce.p32_read_detail(fills_path(root, code, group)) for group in groups if fills_path(root, code, group).is_file()}


def ledger_of(root: Path, code: str, groups: Sequence[str] = GROUPS) -> dict[str, Any]:
    obj = OBJECTS[code]
    out = {}
    for group in groups:
        path = root / obj["fills"] / f"{obj['prefix'].replace('fills', 'ledger')}{group}.csv"
        if path.is_file():
            out[group] = ce.p32_read_detail(path)
    return out


def yearly_loyo(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]]) -> dict[str, Any]:
    """逐年（2021 ~ 2026，2021 只有 3 ~ 12 月、2026 只有 1 ~ 5 月）与留一年法（LOYO：去掉某一年后的全窗）净夏普，三组均值日收益上算，另给逐组中位。"""
    dates = None
    series = {}
    for group, (days, returns) in daily.items():
        if dates is None:
            dates = [str(day)[:10] for day in days]
        elif [str(day)[:10] for day in days] != dates:
            raise ValueError("各集成组的日收益日期向量不一致")
        series[group] = np.asarray(returns, dtype=np.float64)
    mean = np.mean(np.vstack(list(series.values())), axis=0)
    years = np.asarray([int(day[:4]) for day in dates])
    out: dict[str, Any] = {"years": {}, "loyo": {}}
    for year in YEARS:
        mask = years == year
        out["years"][str(year)] = {
            "mean_sharpe": float(bt.sharpe_of(mean[mask])) if mask.sum() > 2 else None, "n_days": int(mask.sum()),
            "group_median_sharpe": float(np.median([bt.sharpe_of(v[mask]) for v in series.values()])) if mask.sum() > 2 else None,
        }
    for year in YEARS:
        mask = years != year
        out["loyo"][str(year)] = {
            "mean_sharpe": float(bt.sharpe_of(mean[mask])), "group_median_sharpe": float(np.median([bt.sharpe_of(v[mask]) for v in series.values()])),
        }
    out["loyo_min"] = min(item["mean_sharpe"] for item in out["loyo"].values())
    return out


def diff_yearly(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "years": {year: left["years"][year]["mean_sharpe"] - right["years"][year]["mean_sharpe"] for year in map(str, YEARS) if left["years"][year]["mean_sharpe"] is not None and right["years"][year]["mean_sharpe"] is not None},
        "loyo": {year: left["loyo"][year]["mean_sharpe"] - right["loyo"][year]["mean_sharpe"] for year in map(str, YEARS)},
    }


# --------------------------------------------------------------------------------------
# 四个门禁（纯函数；输入只有已落盘汇总与只读审计的结果）
# --------------------------------------------------------------------------------------
def _check(name: str, ok: bool | None, value: Any, threshold: Any) -> dict[str, Any]:
    return {"name": name, "ok": ok, "value": value, "threshold": threshold}


def gate_tranche32(facts: Mapping[str, Mapping[str, Any]], adv: Mapping[str, Mapping[str, Any]], small: Mapping[str, Mapping[str, Any]], reference: str = "REGIME_D") -> dict[str, Any]:
    """``K_TRANCHE32``：候选共享账户 0.08% ≥ 1.50（且 0.15% ≥ 1.30、MDD ≥ −0.130、三组极差 ≤ 0.12），且同合约同小时净额 P95 参与率相对 REGIME_D 下降 ≥ 40%，
    且 3,000 U / 10 U 下被拒名义占比 < 10%。``adv[code][group]`` 是 :func:`ce.p32_adv_participation` 的结果；``small[cell][group]["rejected"]`` 是受限格的拒单统计。"""
    ref_p95 = float(np.median([adv[reference][g]["p95"] for g in GROUPS if adv.get(reference, {}).get(g) and adv[reference][g]["p95"] is not None]))
    out: dict[str, Any] = {"reference": reference, "reference_p95": ref_p95, "candidates": {}}
    for code in TRANCHE_GATE_CELLS:
        item = facts.get(code)
        if item is None:
            out["candidates"][code] = {"landed": False}
            continue
        p95 = float(np.median([adv[code][g]["p95"] for g in GROUPS if adv.get(code, {}).get(g) and adv[code][g]["p95"] is not None]))
        rejected = small.get(f"{code}_k3000_u10", {}).get("g2", {}).get("rejected", {})
        share = rejected.get("share_of_requested")
        checks = [
            _check("sharpe_08_ge_1_50", item["utc00_08"] >= 1.50, item["utc00_08"], 1.50),
            _check("sharpe_15_ge_1_30", item["utc00_15"] >= 1.30, item["utc00_15"], 1.30),
            _check("mdd_ge_-0_130", item["mdd"] >= -0.130, item["mdd"], -0.130),
            _check("seed_range_le_0_12", item["seed_range"] <= 0.12, item["seed_range"], 0.12),
            _check("p95_participation_drop_ge_40pct", (1.0 - p95 / ref_p95) >= 0.40 if ref_p95 > 0 else None, 1.0 - p95 / ref_p95 if ref_p95 > 0 else None, 0.40),
            _check("rejected_notional_share_lt_10pct", share < 0.10 if share is not None else None, share, 0.10),
        ]
        out["candidates"][code] = {"landed": True, "p95": p95, "checks": checks, "passed": all(c["ok"] for c in checks), "n_passed": sum(1 for c in checks if c["ok"])}
    out["n_passed"] = sum(1 for item in out["candidates"].values() if item.get("passed"))
    out["passed"] = out["n_passed"] > 0
    out["Tranche_best"] = next((code for code in TRANCHE_GATE_CELLS if out["candidates"][code].get("passed")), None)
    return out


def gate_selloff32(facts: Mapping[str, Mapping[str, Any]], bills: Mapping[str, Mapping[str, Any]], big_up: Mapping[str, Mapping[str, Any]], trigger_day_delta: Mapping[str, Mapping[str, Any]],
                   reference: str = "REGIME_D") -> dict[str, Any]:
    """``K_SELLOFF32``（候选对 REGIME_D）：六单时点中位 > 1.206、UTC 00 0.08% ≥ 1.6238、0.15% ≥ 1.4418；MDD 改善或五大反转窗之和改善 ≥ +0.02；
    365 触发日累计收益改善（账本 − 参照 > 0，三组中位）；BTC > +2.5% 大涨日累计净利损失 ≤ 5%。"""
    ref = facts[reference]
    out: dict[str, Any] = {"reference": reference, "candidates": {}}
    for code in SELLOFF_GATE_CELLS:
        item = facts.get(code)
        if item is None:
            out["candidates"][code] = {"landed": False}
            continue
        mdd_better = item["mdd"] >= ref["mdd"]
        reversal_gain = item["reversal_sum"] - ref["reversal_sum"]
        delta = float(np.median([trigger_day_delta[code][g] for g in GROUPS])) if code in trigger_day_delta else None
        loss = big_up.get(code, {}).get("median_loss_share")
        checks = [
            _check("six_phase_median_gt_1_206", item["six_phase_median"] > 1.206, item["six_phase_median"], 1.206),
            _check("utc00_08_ge_1_6238", item["utc00_08"] >= 1.6238, item["utc00_08"], 1.6238),
            _check("utc00_15_ge_1_4418", item["utc00_15"] >= 1.4418, item["utc00_15"], 1.4418),
            _check("risk_mdd_or_reversal", mdd_better or reversal_gain >= 0.02, {"mdd_better": mdd_better, "reversal_gain": reversal_gain}, "MDD 改善 或 五窗之和 ≥ +0.02"),
            _check("trigger_days_net_improve", delta > 0 if delta is not None else None, delta, "> 0"),
            _check("big_up_day_loss_le_5pct", loss <= 0.05 if loss is not None else None, loss, 0.05),
        ]
        out["candidates"][code] = {"landed": True, "checks": checks, "passed": all(c["ok"] for c in checks), "n_passed": sum(1 for c in checks if c["ok"]),
                                   "trigger_day_delta_bp": None if delta is None else delta * 1e4, "big_up": big_up.get(code)}
    out["n_passed"] = sum(1 for item in out["candidates"].values() if item.get("passed"))
    out["passed"] = out["n_passed"] > 0
    out["Selloff_best"] = next((code for code in SELLOFF_GATE_CELLS if out["candidates"][code].get("passed")), None)
    return out


def gate_asym32(facts: Mapping[str, Mapping[str, Any]], auroc: float | None, worst_short: Mapping[str, Mapping[str, Any]], corr_t3: Mapping[str, float | None],
                reference_blend: str = "REGIME_D", mlp: str = "MLP") -> dict[str, Any]:
    """``K_ASYM32``：单腿（dir 或 sqgate）六单时点中位 > 1.190（MLP）或 UTC 00 0.08% > 1.2441，三组极差 ≤ 0.25；选 sqgate 还必须 head_squeeze OOS AUROC > 0.55
    且在 0.08% 净夏普或最差 1% 空头段平均损失上严格优于 CTRL。对应融合：UTC 00 ≥ 1.6738、六单时点中位 ≥ 1.206、最差时点 ≥ 0.959、0.15% ≥ 1.4618、|ρ| T3 ≤ 0.25。
    """
    ctrl = facts.get("p32_mlp_asym_unif_short")
    out: dict[str, Any] = {"reference_blend": reference_blend, "auroc": auroc, "standalone": {}, "blend": {}, "note": ""}
    standalone_pass: list[str] = []
    for code, mode in ASYM_STANDALONE.items():
        item = facts.get(code)
        if item is None:
            out["standalone"][code] = {"landed": False}
            continue
        checks = [
            _check("six_phase_median_gt_1_190_or_utc00_gt_1_2441", item["six_phase_median"] > 1.190 or item["utc00_08"] > 1.2441, {"six": item["six_phase_median"], "utc00": item["utc00_08"]}, {"six": 1.190, "utc00": 1.2441}),
            _check("seed_range_le_0_25", item["seed_range"] <= 0.25, item["seed_range"], 0.25),
        ]
        if mode == "sqgate":
            loss_gate, loss_ctrl = worst_short.get(code, {}).get("mean_loss"), worst_short.get("p32_mlp_asym_unif_short", {}).get("mean_loss")
            checks += [
                _check("auroc_gt_0_55", auroc > 0.55 if auroc is not None else None, auroc, 0.55),
                _check("beats_ctrl_on_utc00_or_worst_short", (item["utc00_08"] > ctrl["utc00_08"]) or (loss_gate is not None and loss_ctrl is not None and loss_gate > loss_ctrl) if ctrl else None,
                       {"utc00": item["utc00_08"], "worst_short": loss_gate}, {"utc00": ctrl["utc00_08"] if ctrl else None, "worst_short": worst_short.get("p32_mlp_asym_unif_short", {}).get("mean_loss")}),
            ]
        passed = all(c["ok"] for c in checks)
        eligible = mode in ASYM_ELIGIBLE  # CTRL 只是等空头预算对照，不是候选
        if passed and eligible:
            standalone_pass.append(mode)
        out["standalone"][code] = {"landed": True, "mode": mode, "eligible": eligible, "checks": checks, "passed": passed, "n_passed": sum(1 for c in checks if c["ok"])}
    blend_passed: list[str] = []
    for mode, code in ASYM_BLEND.items():
        single = next(c for c, m in ASYM_STANDALONE.items() if m == mode)  # 融合格对应的单腿（渲染「不判」的原因时要写出它的名字）
        if mode not in ASYM_ELIGIBLE:
            out["blend"][code] = {"landed": facts.get(code) is not None, "skipped": True, "control": True, "mode": mode, "standalone": single}
            continue
        if mode not in standalone_pass:
            out["blend"][code] = {"landed": facts.get(code) is not None, "skipped": True, "mode": mode, "standalone": single}
            continue
        item = facts.get(code)
        if item is None:
            out["blend"][code] = {"landed": False}
            continue
        corr = corr_t3.get(code)
        checks = [
            _check("utc00_08_ge_1_6738", item["utc00_08"] >= 1.6738, item["utc00_08"], 1.6738),
            _check("six_phase_median_ge_1_206", item["six_phase_median"] >= 1.206, item["six_phase_median"], 1.206),
            _check("six_phase_min_ge_0_959", item["six_phase_min"] >= 0.959, item["six_phase_min"], 0.959),
            _check("utc00_15_ge_1_4618", item["utc00_15"] >= 1.4618, item["utc00_15"], 1.4618),
            _check("abs_corr_t3_le_0_25", abs(corr) <= 0.25 if corr is not None else None, corr, 0.25),
        ]
        passed = all(c["ok"] for c in checks)
        if passed:
            blend_passed.append(mode)
        out["blend"][code] = {"landed": True, "mode": mode, "checks": checks, "passed": passed, "n_passed": sum(1 for c in checks if c["ok"])}
    out["standalone_passed"] = standalone_pass
    out["blend_passed"] = blend_passed
    out["passed"] = bool(standalone_pass and blend_passed)
    out["Asym_best"] = next((m for m in ("sqgate", "dir") if m in blend_passed), None)
    if "sqgate" in standalone_pass and "sqgate" not in blend_passed and "dir" in blend_passed:
        out["note"] = "sqgate 单腿过线但融合不过；dir 融合过线 → Asym_best = dir"
    sq_checks = {c["name"]: c["ok"] for c in (out["standalone"].get("p32_mlp_asym_sqgate") or {}).get("checks") or []}
    if sq_checks and all(ok for name, ok in sq_checks.items() if name != "beats_ctrl_on_utc00_or_worst_short") and not sq_checks.get("beats_ctrl_on_utc00_or_worst_short", True):
        out["note"] = "sqgate 的 AUROC / 极差 / 净夏普过线，但没有严格优于 CTRL（等空头预算统一减空）：风险头在交易层面没有独立于「少做空」的价值，不把改善归功于挤空头"
    return out


def gate_blend3_32(facts: Mapping[str, Mapping[str, Any]], single_corr: Mapping[str, Any], partial: Mapping[str, Any], corr_t3: Mapping[str, float | None]) -> dict[str, Any]:
    """``K_BLEND3_32``：tcn 单腿 UTC 00 ≥ 0.90、六单时点中位 ≥ 0.85、与 MLP 的 18 格预测相关中位 |ρ| < 0.78、控制 LGBM + MLP 后全窗 18 格偏秩相关中位 > 0（≥ 12/18 为正）；
    三家族融合：UTC 00 ≥ 1.6738、六单时点中位 ≥ 1.226、最差时点 ≥ 0.989、0.15% ≥ 1.4618、|ρ| T3 ≤ 0.25。"""
    out: dict[str, Any] = {"single": {}, "blend": {}}
    item = facts.get("TCN")
    if item is None:
        out["single"] = {"landed": False}
    else:
        med_abs = single_corr.get("median_abs_vs_mlp")
        partial_med = partial.get("full", {}).get("median") if partial.get("full") else None
        n_pos = partial.get("full", {}).get("n_positive") if partial.get("full") else None
        checks = [
            _check("utc00_08_ge_0_90", item["utc00_08"] >= 0.90, item["utc00_08"], 0.90),
            _check("six_phase_median_ge_0_85", item["six_phase_median"] >= 0.85, item["six_phase_median"], 0.85),
            _check("median_abs_pred_corr_vs_mlp_lt_0_78", med_abs < 0.78 if med_abs is not None else None, med_abs, 0.78),
            _check("partial_rank_corr_median_gt_0_and_12_of_18", (partial_med > 0 and n_pos >= 12) if partial_med is not None else None, {"median": partial_med, "n_positive": n_pos}, {"median": "> 0", "n_positive": ">= 12 / 18"}),
        ]
        out["single"] = {"landed": True, "checks": checks, "passed": all(c["ok"] for c in checks), "n_passed": sum(1 for c in checks if c["ok"])}
    for code in BLEND3_CELLS:
        blend = facts.get(code)
        if blend is None:
            out["blend"][code] = {"landed": False}
            continue
        corr = corr_t3.get(code)
        checks = [
            _check("utc00_08_ge_1_6738", blend["utc00_08"] >= 1.6738, blend["utc00_08"], 1.6738),
            _check("six_phase_median_ge_1_226", blend["six_phase_median"] >= 1.226, blend["six_phase_median"], 1.226),
            _check("six_phase_min_ge_0_989", blend["six_phase_min"] >= 0.989, blend["six_phase_min"], 0.989),
            _check("utc00_15_ge_1_4618", blend["utc00_15"] >= 1.4618, blend["utc00_15"], 1.4618),
            _check("abs_corr_t3_le_0_25", abs(corr) <= 0.25 if corr is not None else None, corr, 0.25),
        ]
        out["blend"][code] = {"landed": True, "checks": checks, "passed": all(c["ok"] for c in checks if c["ok"] is not None) and not any(c["ok"] is None for c in checks), "n_passed": sum(1 for c in checks if c["ok"])}
    out["single_passed"] = bool(out["single"].get("passed"))
    out["blend_passed"] = [code for code in BLEND3_CELLS if out["blend"][code].get("passed")]
    out["passed"] = out["single_passed"] and bool(out["blend_passed"])
    out["Blend3_best"] = next((code for code in BLEND3_CELLS if code in out["blend_passed"]), None)
    return out


def q_v4_plan(tranche: Mapping[str, Any], selloff: Mapping[str, Any], asym: Mapping[str, Any], blend3: Mapping[str, Any]) -> dict[str, Any]:
    """Track 4 的机械触发（口径 K32-8）：至少一轨过线才跑 ``Q_v4``；最多 2 组，按过线轨的登记顺序（SELLOFF → ASYM → BLEND3）取单体最优的 AI 腿配置。"""
    legs: list[tuple[str, str]] = []
    if selloff.get("passed"):
        legs.append(("selloff", str(selloff["Selloff_best"])))
    if asym.get("passed"):
        legs.append(("asym", str(asym["Asym_best"])))
    if blend3.get("passed"):
        legs.append(("blend3", str(blend3["Blend3_best"])))
    picked = legs[:2]
    return {"triggered": bool(legs), "n_tracks_passed": len(legs), "picked": picked, "legs": legs, "tranche_passed": bool(tranche.get("passed"))}


def _fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "✓" if value else "✗"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):+.{digits}f}" if signed else f"{float(value):.{digits}f}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], *, align: str | None = None) -> list[str]:
    header = [str(item).replace("|", "\\|") for item in header]
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(align or ([":---"] + ["---:"] * (len(header) - 1))) + " |", *(
        "| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |" for row in rows
    )]


def _pct(value: Any, digits: int = 1, signed: bool = True) -> str:
    return "—" if value is None else (f"{float(value) * 100:+.{digits}f}%" if signed else f"{float(value) * 100:.{digits}f}%")


def _checks_rows(checks: Sequence[Mapping[str, Any]]) -> str:
    return "、".join(f"{c['name']} {'✓' if c['ok'] else ('缺证' if c['ok'] is None else '✗')}" for c in checks)


# --------------------------------------------------------------------------------------
# Track 2 / Track 3 的专项审计（只读）
# --------------------------------------------------------------------------------------
def _legs_net(dense: bt.DensePanel, fills: Any) -> list[dict[str, Any]]:
    """一份成交明细的全部持仓段（完整段净贡献、方向、入场日）。"""
    cache: dict[int, np.ndarray] = {}
    out = []
    for leg in ce.p32_leg_table(dense, fills):
        end = dense.n_hours if leg["exit_hour"] is None else leg["exit_hour"]
        pnl = ce.p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], leg["entry_hour"], end, cache)
        out.append({"symbol": leg["symbol"], "j": leg["j"], "direction": leg["direction"], "entry_hour": leg["entry_hour"], "entry_date": dense.time_of(leg["entry_hour"]).date().isoformat(),
                    "entry_week": dense.time_of(leg["entry_hour"]).isocalendar()[:2], "net_pnl": pnl["net_pnl"], "notional": pnl["notional"]})
    return out


def _adv_tiers(dense: bt.DensePanel, pools: Mapping[Any, Sequence[str]], symbol: str, hour: int, window_bars: int = bt.ADV_PARTICIPATION_WINDOW_BARS) -> int | None:
    """合约在 ``hour`` 所在月的因果 30 天 ADV 在当月币池里的名次层（1 ~ 5 → 1，6 ~ 12 → 2，13 ~ 20 → 3；排不进前三层或没有 ADV → None）。"""
    when = dense.time_of(hour)
    month = when.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    start = dense.hour_index(month)
    members = [s for s in pools.get(month, ()) if s in dense.symbols]
    adv = {}
    for name in members:
        j = dense.index_of(name)
        lo = max(0, start - window_bars)
        if start - lo != window_bars:
            return None
        adv[name] = float(np.nansum(dense.quote_volume[j, lo:start]))
    order = sorted(adv, key=lambda s: -adv[s])
    rank = order.index(symbol) + 1
    return 1 if rank <= 5 else 2 if rank <= 12 else 3 if rank <= 20 else None


def adv_tier_split(dense: bt.DensePanel, pools: Mapping[Any, Sequence[str]], legs: Sequence[Mapping[str, Any]], initial_equity: float) -> dict[str, Any]:
    """空头持仓段按月初 30d ADV 名次三层（1–5 / 6–12 / 13–20）拆列的净贡献（初始净值 bp）与段数。"""
    out: dict[str, Any] = {"tier_1_5": {"short_net_bp": 0.0, "long_net_bp": 0.0, "n_short": 0}, "tier_6_12": {"short_net_bp": 0.0, "long_net_bp": 0.0, "n_short": 0}, "tier_13_20": {"short_net_bp": 0.0, "long_net_bp": 0.0, "n_short": 0}, "unranked": {"short_net_bp": 0.0, "long_net_bp": 0.0, "n_short": 0}}
    scale = 1e4 / float(initial_equity)
    for leg in legs:
        tier = _adv_tiers(dense, pools, leg["symbol"], leg["entry_hour"])
        key = {1: "tier_1_5", 2: "tier_6_12", 3: "tier_13_20"}.get(tier, "unranked")
        if leg["direction"] < 0:
            out[key]["short_net_bp"] += leg["net_pnl"] * scale
            out[key]["n_short"] += 1
        else:
            out[key]["long_net_bp"] += leg["net_pnl"] * scale
    return out


def worst_short_legs(legs: Sequence[Mapping[str, Any]], initial_equity: float, *, quantile: float = 0.01) -> dict[str, Any]:
    """空头持仓段按完整段净贡献排序的最差 1%：平均损失（初始净值 bp）、笔数、币种数、独立事件数（按入场日历周聚类）。"""
    shorts = sorted((leg for leg in legs if leg["direction"] < 0), key=lambda leg: leg["net_pnl"])
    if not shorts:
        return {"n_short": 0, "mean_loss": None, "n_legs": 0, "n_symbols": 0, "n_events": 0, "short_net_bp": 0.0}
    k = max(1, int(math.ceil(quantile * len(shorts))))
    worst = shorts[:k]
    scale = 1e4 / float(initial_equity)
    return {
        "n_short": len(shorts), "n_legs": len(worst), "mean_loss": float(np.mean([leg["net_pnl"] for leg in worst])) * scale, "sum_loss": float(np.sum([leg["net_pnl"] for leg in worst])) * scale,
        "n_symbols": len({leg["symbol"] for leg in worst}), "n_events": len({tuple(leg["entry_week"]) for leg in worst}), "short_net_bp": float(np.sum([leg["net_pnl"] for leg in shorts])) * scale,
        "median_loss": float(np.median([leg["net_pnl"] for leg in worst])) * scale,
    }


def squeeze_diagnostics(world: Any, run: str, root: Path, *, alt: bool = False, members: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """挤空头的样本外诊断（修订 01 修复 1）：标签按 K32-5 用训练侧未截尾的 ``table.y_residual`` 现算
    （``e_sq = (y_residual > 0.08) | (mup_24h > 0.12)``，两者都有限的样本）。按唯一主键 ``(fold, timestamp, symbol)`` 对齐
    ``squeeze_probs_<group>.parquet`` 与开发样本表成员行（``members`` 缺省从 ``P32Worlds`` 取），逐折断言有效数与正例数与
    ``reports/indep_ai/<run>/summary.json`` 的逐折 OOS 记录严格一致（三组合计 229,433 样本 / 14,662 正例），另报实际空头候选
    （``pred < 0``）子集上的诊断。"""
    from ..indep_ai import models_asym_ls as als

    dense = world.dense
    table = world.table
    worlds = ce.P32Worlds(root)
    if members is None:
        members = worlds.members_for(run, alt=alt, world=world)
    summary = _load_json(root / "reports" / "indep_ai" / run / "summary.json")
    residual = getattr(table, "y_residual", None)
    if residual is None:
        raise ValueError(f"{run}：样本表没有 y_residual（挤空分类诊断必须读训练侧未截尾残差标签）")
    residual = np.asarray(residual, dtype=np.float64)
    out: dict[str, Any] = {"groups": {}, "totals": {"n": 0, "n_pos": 0}, "unit": "table.y_residual"}
    for group in ("g1", "g2", "g3"):
        frame_path = root / ce.LOCAL_ROOT / run / f"squeeze_probs{'_alt' if alt else ''}_{group}.parquet"
        pred_path = root / ce.LOCAL_ROOT / run / f"{'predictions_alt_' if alt else 'predictions_'}{group}.parquet"
        if not frame_path.is_file() or not pred_path.is_file():
            continue
        probs = pl.read_parquet(frame_path, columns=["timestamp", "symbol", "fold", "p_sq"])
        member = members[group]
        rows = np.asarray(member["rows"], dtype=np.int64)
        stamps = table.hour_idx[rows]
        syms = table.symbol_idx[rows]
        keys_m = list(zip(member["fold_ids"].tolist(), stamps.tolist(), syms.tolist(), strict=True))
        keys_p = [
            (int(f), dense.hour_index(t), dense.index_of(s))
            for t, s, f in zip(probs["timestamp"].to_list(), probs["symbol"].to_list(), probs["fold"].to_list(), strict=True)
        ]
        if len(keys_p) != len(set(keys_p)) or len(set(keys_m)) != len(keys_m):
            raise ValueError(f"{run} 组 {group} 的挤空概率或成员行存在重复主键")
        lookup = dict(zip(keys_p, probs["p_sq"].to_numpy().astype(np.float64), strict=True))
        missing = [k for k in keys_m if k not in lookup]
        if missing:
            raise ValueError(f"{run} 组 {group}：成员行有 {len(missing)} 个主键在挤空概率文件里找不到（示例 {missing[0]}）")
        p = np.asarray([lookup[k] for k in keys_m], dtype=np.float64)
        y_res = residual[rows]
        mup = als.forward_mup_24h(dense, syms, stamps)
        labels = als.squeeze_labels(y_res, mup)
        y_hat = np.asarray(member["pred"], dtype=np.float64)
        fold_oos = summary["runs"][group]["training"]["members"]
        seeds = sorted(fold_oos, key=int)
        for k in sorted(set(member["fold_ids"].tolist())):
            mask = member["fold_ids"] == k
            n_valid = int(np.isfinite(labels[mask]).sum())
            n_pos = int(np.nansum(labels[mask] == 1.0))
            ref_n = next(fold_oos[sd][k]["asym_ls"]["oos"]["n_valid"] for sd in seeds)
            ref_pos = next(fold_oos[sd][k]["asym_ls"]["oos"]["n_pos"] for sd in seeds)
            if (n_valid, n_pos) != (int(ref_n), int(ref_pos)):
                raise ValueError(f"{run} 组 {group} 折 {k}：重算挤空标签 {(n_valid, n_pos)} 与训练汇总 OOS 记录 {(ref_n, ref_pos)} 不一致")
        valid = np.isfinite(labels) & np.isfinite(p)
        y, q = labels[valid], p[valid]
        valid_neg = valid & (y_hat < 0.0)
        if y.size == 0 or len(np.unique(y)) < 2:
            continue
        rate = float(y.mean())
        top = q >= np.quantile(q, 0.90)
        bins = np.minimum((q * 10).astype(int), 9)
        calibration = [{"bin": int(b), "mean_p": float(q[bins == b].mean()), "hit_rate": float(y[bins == b].mean()), "n": int((bins == b).sum())} for b in range(10) if (bins == b).any()]
        item: dict[str, Any] = {
            "auroc": float(als.auroc(q, y)), "brier": float(als.brier(q, y)), "n": int(y.size), "n_pos": int(y.sum()), "base_rate": rate,
            "top10_hit_rate": float(y[top].mean()) if top.any() else None, "top10_lift": (float(y[top].mean()) / rate) if top.any() and rate > 0 else None, "calibration": calibration,
            "short_candidate": None,
        }
        yc, qc = labels[valid_neg], p[valid_neg]
        if yc.size and len(np.unique(yc)) == 2:
            topc = qc >= np.quantile(qc, 0.90)
            item["short_candidate"] = {
                "auroc": float(als.auroc(qc, yc)), "brier": float(als.brier(qc, yc)), "n": int(yc.size), "n_pos": int(yc.sum()), "base_rate": float(yc.mean()),
                "top10_hit_rate": float(yc[topc].mean()) if topc.any() else None,
                "top10_lift": (float(yc[topc].mean()) / float(yc.mean())) if topc.any() and yc.mean() > 0 else None,
            }
        out["groups"][group] = item  # 三组各为同一批 OOS 行（229,433 / 14,662）；totals 取单组口径（不重复累加）
    first_group = next(iter(out["groups"].values()), None)
    if first_group is not None:
        out["totals"] = {"n": int(first_group["n"]), "n_pos": int(first_group["n_pos"]), "per_group_same_rows": True}
    aurocs = [item["auroc"] for item in out["groups"].values()]
    out["median_auroc"] = float(np.median(aurocs)) if aurocs else None
    out["median_brier"] = float(np.median([item["brier"] for item in out["groups"].values()])) if out["groups"] else None
    out["median_top10_lift"] = float(np.median([item["top10_lift"] for item in out["groups"].values() if item["top10_lift"] is not None])) if out["groups"] else None
    out["median_short_auroc"] = float(np.median([item["short_candidate"]["auroc"] for item in out["groups"].values() if item["short_candidate"] and item["short_candidate"]["auroc"] is not None])) if out["groups"] else None
    return out


PREDICTION_KEYS: tuple[str, ...] = ("timestamp", "symbol", "fold")
N_CELLS_18 = len(GROUPS) * len(HOURS)


def _keyed_predictions(path: Path, run: str, group: str, *, with_label: bool = False) -> tuple[list[tuple[Any, ...]], np.ndarray, np.ndarray | None]:
    """读一份组级预测：主键 ``(折号, 决策时点, 合约)`` 唯一、预测全部有限；返回 ``(主键列表, y_hat, y_true 或 None)``。
    缺列、重键、非有限预测一律抛 :class:`ValueError`（修订 01 Part B P1-2）。"""
    if not path.is_file():
        raise FileNotFoundError(f"{run} 组 {group} 的组级预测不在：{path.as_posix()}")
    frame = pl.read_parquet(path, columns=[*PREDICTION_KEYS, "y_hat", *(("y_true",) if with_label else ())])
    keys = list(zip(frame["fold"].cast(pl.Int64).to_list(), frame["timestamp"].to_list(), frame["symbol"].to_list(), strict=True))
    if len(set(keys)) != len(keys):
        raise ValueError(f"{run} 组 {group} 的预测主键 (折号, 时点, 合约) 有重复（{len(keys):,} 行里只有 {len(set(keys)):,} 个不同的键）")
    y_hat = np.asarray(frame["y_hat"].to_numpy(), dtype=np.float64)
    if not bool(np.isfinite(y_hat).all()):
        raise ValueError(f"{run} 组 {group} 的预测里有 {int((~np.isfinite(y_hat)).sum())} 个非有限值，拒绝参与相关 / 偏秩相关")
    y_true = None if not with_label else np.asarray(frame["y_true"].to_numpy(), dtype=np.float64)
    return keys, y_hat, y_true


def _aligned_order(probe: Sequence[tuple[Any, ...]], other: Sequence[tuple[Any, ...]], run: str, group: str) -> list[int]:
    """把 ``other`` 的行按主键对齐到 ``probe`` 的行序（返回 ``other`` 的行下标）；任一侧缺键 / 多键即抛错，不做任何插补或丢弃。
    二次返工 V2-P1-2：先断言两侧主键**集合对称相等**（行数相同且 ``set(probe) == set(other)``）——旧写法只会在探针键找不到时报错，
    右侧独有的键被静默丢掉。"""
    lookup = {key: i for i, key in enumerate(other)}
    if len(lookup) != len(other):
        raise ValueError(f"{run} 组 {group} 的预测主键有重复，拒绝参与相关 / 偏秩相关")
    missing, extra = set(probe) - set(lookup), set(lookup) - set(probe)
    if len(probe) != len(other) or missing or extra:
        raise ValueError(f"{run} 组 {group} 的预测主键与探针不对称（行数 {len(probe):,} 对 {len(other):,}；缺 {len(missing):,} 条、多 {len(extra):,} 条），拒绝参与相关 / 偏秩相关")
    return [lookup[key] for key in probe]


def _require_18(cells: Mapping[str, Any], what: str) -> None:
    if len(cells) != N_CELLS_18:
        raise ValueError(f"{what} 只凑齐 {len(cells)} / {N_CELLS_18} 格（3 组 × 6 时点），缺证拒绝出判决")


def prediction_corr_18(root: Path, runs: Mapping[str, str]) -> dict[str, Any]:
    """四单腿在 3 组 × 6 时点（18 格）上的两两预测 Spearman：每个格内把该时点的全部行放在一起算秩相关。各份预测严格按
    ``(组, 折, 时点, 合约)`` 唯一主键对齐（拒绝缺键 / 重键 / 非有限值），行序无关；恰齐 18 格才出判决，否则抛错。
    返回 ``{"pairs": {("A","B"): {"cells": {...}, "median": x, "median_abs": y}}, "order": [...]}``。"""
    frames: dict[tuple[str, str], tuple[list[tuple[Any, ...]], np.ndarray]] = {}
    for code, run in runs.items():
        for group in GROUPS:
            keys, values, _ = _keyed_predictions(root / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet", run, group)
            frames[(code, group)] = (keys, values)
    order = list(runs)
    pairs: dict[str, Any] = {}
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            cells: dict[str, float] = {}
            for group in GROUPS:
                keys_a, xa = frames[(order[a], group)]
                keys_b, xb_raw = frames[(order[b], group)]
                xb = xb_raw[_aligned_order(keys_a, keys_b, runs[order[b]], group)]
                hours = np.asarray([int(key[1].hour) for key in keys_a], dtype=np.int64)
                for hour in HOURS:
                    mask = hours == hour
                    if mask.sum() < 3:
                        continue
                    x, y = xa[mask], xb[mask]
                    if np.std(x) == 0 or np.std(y) == 0:
                        continue
                    cells[f"{group}@{hour:02d}"] = float(np.corrcoef(_avg_ranks(x), _avg_ranks(y))[0, 1])  # 二次返工 V2-P1-2：并列平均秩（_rank 给并列值按位置分秩，随输入行序波动）
            _require_18(cells, f"{order[a]} 与 {order[b]} 的预测相关")
            values = list(cells.values())
            pairs[f"{order[a]}|{order[b]}"] = {"a": order[a], "b": order[b], "cells": cells, "median": float(np.median(values)),
                                               "median_abs": float(np.median(np.abs(values))), "n_cells": len(values)}
    return {"order": order, "pairs": pairs}


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


# 偏秩相关是阶段三十一-A Track 3 的口径（并列平均秩 → 对常数项与各控制变量的秩做最小二乘残差 → Pearson；时点块内成员数 ≥ 8）。
# 阶段三十一-A 的归因线与五个策略分支、联合层双向隔离（源码互不提及、互不导入），所以这里按同一公式就地实现，
# tests/test_phase32_arch.py 逐位核对两份实现相同。
# （tests/test_phase32_arch.py 逐位核对两份实现相同）。
PARTIAL_MIN_MEMBERS = 8


def _avg_ranks(values: np.ndarray) -> np.ndarray:
    """并列平均秩。"""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_values = values[order]
    k = 0
    while k < n:
        m = k
        while m + 1 < n and sorted_values[m + 1] == sorted_values[k]:
            m += 1
        ranks[order[k : m + 1]] = 0.5 * (k + m) + 1.0
        k = m + 1
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return float("nan")
    return float((a * b).sum() / denominator)


def _partial_rank_corr(probe: np.ndarray, label: np.ndarray, controls: Sequence[np.ndarray]) -> tuple[float, float]:
    """一个决策时点的 ``(偏秩相关, 原始 RankIC)``：秩之后对常数项与各控制变量的秩做最小二乘残差，再取 Pearson。"""
    rx, ry = _avg_ranks(probe), _avg_ranks(label)
    raw = _pearson(rx, ry)
    design = np.column_stack([np.ones(rx.size), *(_avg_ranks(np.asarray(control, dtype=np.float64)) for control in controls)])
    beta_x, *_ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, *_ = np.linalg.lstsq(design, ry, rcond=None)
    return _pearson(rx - design @ beta_x, ry - design @ beta_y), raw


def _day_blocks(days: Sequence[str]) -> list[tuple[int, int, str]]:
    """按 ``days``（行同序的 ISO 日期串）切出连续时点块 ``[(起, 止, 日期)]``。"""
    blocks: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(days) + 1):
        if i == len(days) or days[i] != days[start]:
            blocks.append((start, i, days[start]))
            start = i
    return blocks


def partial_rank_18(root: Path, probe_run: str, control_runs: Sequence[str], *, early_end: str = "2023-11-30") -> dict[str, Any]:
    """``probe_run`` 对未来 24H 残差收益、控制 ``control_runs`` 预测之后的偏秩相关（阶段三十一-A Track 3 同式），3 组 × 6 时点 = 18 格，
    每格 = 逐时点偏秩相关的均值；分早期 / 近期 / 全窗报 18 格中位数与正格数。各份预测严格按 ``(组, 折, 时点, 合约)`` 唯一主键对齐
    （拒绝缺键 / 重键 / 非有限预测，行序无关）；恰齐 18 格才出判决，否则抛错。"""
    cells: dict[str, dict[str, Any]] = {}
    for group in GROUPS:
        keys, xp, label = _keyed_predictions(root / ce.LOCAL_ROOT / probe_run / f"predictions_{group}.parquet", probe_run, group, with_label=True)
        order = sorted(range(len(keys)), key=keys.__getitem__)  # 按主键 (折, 时点, 合约) 排好探针的行序：下面的时点块按连续相同的「日期 + 小时」切，与文件行序无关
        keys, xp, label = [keys[i] for i in order], xp[order], label[order]
        controls = []
        for run in control_runs:
            other_keys, values, _ = _keyed_predictions(root / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet", run, group)
            controls.append(values[_aligned_order(keys, other_keys, run, group)])
        stamps = [key[1] for key in keys]
        # 时点块按「日期 + 小时」切（每个决策时点一块；31A 的 scan_cells 同样按逐时点块算），早期 / 近期再按块的日期分
        days = [s.strftime("%Y-%m-%d %H") for s in stamps]
        for hour in HOURS:
            full, early, recent = [], [], []
            for a, b, _ in _day_blocks(list(days)):
                if int(stamps[a].strftime("%H")) != hour:
                    continue
                day = stamps[a].strftime("%Y-%m-%d")
                keep = np.isfinite(xp[a:b]) & np.isfinite(label[a:b]) & np.all([np.isfinite(x[a:b]) for x in controls], axis=0)
                n = int(keep.sum())
                if n < PARTIAL_MIN_MEMBERS:
                    continue
                value, raw = _partial_rank_corr(xp[a:b][keep], label[a:b][keep], tuple(x[a:b][keep] for x in controls))
                if not np.isfinite(value):
                    continue
                full.append(value)
                (early if day <= early_end else recent).append(value)
            if full:
                cells[f"{group}@{hour:02d}"] = {"full": float(np.mean(full)), "early": float(np.mean(early)) if early else None, "recent": float(np.mean(recent)) if recent else None, "n_timestamps": len(full)}
    _require_18(cells, f"{probe_run} 的 18 格偏秩相关")
    return {"cells": cells, **{name: _cell_summary(cells, name) for name in ("full", "early", "recent")}, "probe": probe_run, "controls": list(control_runs)}


def _cell_summary(cells: Mapping[str, Mapping[str, Any]], key: str) -> dict[str, Any]:
    values = [cell[key] for cell in cells.values() if cell[key] is not None]
    return {"median": float(np.median(values)) if values else None, "n_cells": len(values), "n_positive": sum(1 for v in values if v > 0)}


def worst_day_overlap(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], others: Mapping[str, Mapping[str, tuple[Sequence[str], Sequence[float]]]], *, quantile: float = 0.10) -> dict[str, Any]:
    """同亏日重叠：对象三组日收益中位序列最差 10% 的交易日，与其它对象各自最差 10% 日的重叠比例（|A ∩ B| / |A|，对称地也给 |A ∩ B| / |B|）。"""
    days, returns = next(iter(daily.values()))
    days = [str(d)[:10] for d in days]
    mean = np.mean(np.vstack([np.asarray(r) for _, r in daily.values()]), axis=0)
    k = max(1, int(math.ceil(quantile * mean.size)))
    worst = {days[i] for i in np.argsort(mean, kind="mergesort")[:k]}
    out: dict[str, Any] = {"n_worst_days": k, "worst_mean_return": float(np.mean(mean[np.argsort(mean, kind="mergesort")[:k]])), "others": {}}
    for code, series in others.items():
        d2, _ = next(iter(series.values()))
        d2 = [str(d)[:10] for d in d2]
        m2 = np.mean(np.vstack([np.asarray(r) for _, r in series.values()]), axis=0)
        k2 = max(1, int(math.ceil(quantile * m2.size)))
        w2 = {d2[i] for i in np.argsort(m2, kind="mergesort")[:k2]}
        both = len(worst & w2)
        out["others"][code] = {"overlap_of_probe": both / len(worst), "overlap_of_other": both / len(w2), "n_both": both}
    return out


def feature_spearman(world: Any, members: Mapping[str, Mapping[str, Any]], features: Sequence[str]) -> dict[str, Any]:
    """一个训练场的组级预测与 28 维表格特征各自的截面 Spearman（逐时点算、跨时点平均、跨组中位）：看新家族的预测还被哪些旧特征（如 vol_168h）牵着走。"""
    table = world.table
    out: dict[str, Any] = {"features": list(features), "groups": {}}
    for group, member in members.items():
        rows = np.asarray(member["rows"])
        pred, tab = np.asarray(member["pred"], dtype=np.float64), np.asarray(table.tab[rows], dtype=np.float64)
        acc, cnt = np.zeros(tab.shape[1]), 0
        for a, b in bld._blocks(table.hour_idx[rows]):
            if b - a < 4:
                continue
            pr = _rank(pred[a:b])
            for f in range(tab.shape[1]):
                ok = np.isfinite(tab[a:b, f])
                if ok.sum() >= 4 and np.std(tab[a:b, f][ok]) > 0:
                    acc[f] += np.corrcoef(pr[ok], _rank(tab[a:b, f][ok]))[0, 1]
            cnt += 1
        out["groups"][group] = {"mean_spearman": (acc / max(cnt, 1)).tolist(), "n_blocks": cnt}
    if out["groups"]:
        med = np.median(np.vstack([g["mean_spearman"] for g in out["groups"].values()]), axis=0)
        out["median"] = med.tolist()
        out["top_abs"] = [{"feature": features[i], "spearman": float(med[i])} for i in np.argsort(-np.abs(med))[:5]]
    return out


# --------------------------------------------------------------------------------------
# 报告：读入、门禁、审计与渲染
# --------------------------------------------------------------------------------------
FAST_FIT_RECORD = f"{OUT_DIR}/fast_fit_parity.json"  # 逐位对账与计时门的记录（scripts/run_phase32_fast_fit_record.py 从 bench 汇总生成）
DEV_END = "2026-05-31"
# 登记的开发日历（修订 01 Part B P1-2：完整日历核验）——名字 → (首日, 末日, 天数)。日收益序列必须与其中一份**逐日**相同
DEV_WINDOWS: dict[str, tuple[str, str, int]] = {
    "full": ("2021-03-01", "2026-05-31", 1918),  # 独立 AI 线 21 折开发验证窗
    "recent": ("2023-12-01", "2026-05-31", 913),  # 联合层的近期窗
}
_CALENDARS: dict[str, list[str]] = {}


def expected_calendar(window: str) -> list[str]:
    """登记日历 ``window`` 的全部日期（ISO，升序、逐日连续）。"""
    if window not in _CALENDARS:
        first, last, n_days = DEV_WINDOWS[window]
        start, stop = date.fromisoformat(first), date.fromisoformat(last)
        days = [(start + timedelta(days=k)).isoformat() for k in range((stop - start).days + 1)]
        if len(days) != n_days:
            raise AssertionError(f"登记日历 {window} 的天数 {len(days)} ≠ {n_days}")
        _CALENDARS[window] = days
    return _CALENDARS[window]


def window_of(summary: Mapping[str, Any]) -> str | None:
    """一个汇总的评估窗对应哪份登记日历（格汇总记 ``start`` / ``end``，训练场汇总记 ``oos_start`` / ``oos_end``）；不是登记窗 → ``None``。"""
    window = summary.get("window") or {}
    start = str(window.get("start") or window.get("oos_start") or "")[:10]
    end = str(window.get("end") or window.get("oos_end") or "")[:10]
    return next((name for name, (first, last, _) in DEV_WINDOWS.items() if (start, end) == (first, last)), None)


def calendar_problems(dates: Sequence[Any], window: str, label: str) -> list[str]:
    """一份日收益日期向量的完整日历核验（任意位置越界都算，不只看末日）：非空、严格递增无重复、任意位置 ≤ ``DEV_END``、与登记日历
    ``window`` 逐日相同（缺日 / 多日 / 截断都报）。返回问题描述（空列表 = 通过）。"""
    days = [str(day)[:10] for day in dates]
    if not days:
        return [f"{label} 日收益日历为空"]
    problems: list[str] = []
    if days != sorted(days) or len(set(days)) != len(days):
        problems.append(f"{label} 日收益日历无序或重复")
    if any(day > DEV_END for day in days):
        problems.append(f"{label} 日收益日历任意位置越界（≥ {SEAL_FROM}）")
    expected = expected_calendar(window)
    if days != expected:
        missing, extra = sorted(set(expected) - set(days)), sorted(set(days) - set(expected))
        problems.append(f"{label} 日收益日历与登记日历 {window} 不符（{len(days)} 天对 {len(expected)} 天；缺 {len(missing)} 天、多 {len(extra)} 天；首 {days[0]}、末 {days[-1]}）")
    return problems


SEAL_FROM = "2026-06-01"


def _seal_check(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """封存核验（修订 01 Part B P1-2 升级为完整日历核验）：每个已读入汇总的评估窗必须是登记的开发窗之一、面板右边界与评估窗右边界
    ≤ 2026-05-31，且**每一组、每一档**的日收益日期向量都与该窗的登记日历逐日相同（拒绝空序列、缺日、截断、重复、乱序，以及把
    ``2026-06-01`` 藏在序列首部 / 中间的越界——不再只看末日）。"""
    problems: list[str] = []
    right: dict[str, str] = {}
    for code, summary in summaries.items():
        window = summary.get("window") or {}
        end = str(window.get("end") or window.get("oos_end") or "")[:10]  # 格汇总记 end，训练场汇总记 oos_end / panel_end
        right[code] = end
        panel_end = str(window.get("panel_end") or "")[:10]
        if panel_end and panel_end > DEV_END:
            problems.append(f"{code} 面板右边界 {panel_end} > {DEV_END}")
        if end and end > DEV_END:
            problems.append(f"{code} 评估窗右边界 {end} > {DEV_END}")
        name = window_of(summary)
        if name is None:
            problems.append(f"{code} 评估窗 {window.get('start') or window.get('oos_start')} ~ {end} 不是登记的开发窗 {sorted(DEV_WINDOWS)}")
            continue
        for group, block in ce._p25_units(summary).items():
            for tag, level in block["levels"].items():
                problems.extend(calendar_problems(level.get("daily_dates") or [], name, f"{code} 组 {group} 档 {tag}"))
    return {"sealed": not problems, "problems": problems, "right_boundaries": right}


DETAIL_VERIFIED, DETAIL_LEGACY, DETAIL_UNCHECKED = "verified", "manifest_missing", "unchecked"


def landed_cell_trust(root: Path, folder: str, cell_id: str, *, details: bool = True) -> dict[str, Any]:
    """核验一个格并返回它的可信状态（二次返工 V2-P1-1：区分「带明细哈希并通过校验」与「历史格标记不含 ``details``」）。

    * ``artifacts``：完成标记在、状态机 ``completed``、三件套（``summary.json`` / ``summary.md`` / ``config_snapshot.yaml``）逐件 SHA-256 与大小相同；
      任一缺失 / 损坏 / 未完成即抛 :class:`ValueError`，拒绝读取。
    * ``details``：``"verified"`` = 标记里有明细清单且明细目录与清单**严格一致**（文件集合、SHA-256、大小）；``"manifest_missing"`` = 历史格的标记
      不含明细清单（三件套通过，明细**没有**核验）；``"unchecked"`` = 调用方没有要求核验明细。依赖明细的诊断必须如实转述这一状态。
    * ``detail_manifest_backfill``：清单是事后补记时的补记说明（:func:`src.indep_ai.cells.register_detail_manifest`）。"""
    cell_dir = root / folder / cell_id
    state = ce.cell_state(cell_dir)
    if state["state"] != ce.STATE_COMPLETED:
        raise ValueError(f"格 {cell_id} 的落盘状态是 {state['state']}（{state.get('marker')}），拒绝读取")
    marker_path = cell_dir / ce.COMPLETE_MARK
    if not marker_path.is_file():
        raise ValueError(f"格 {cell_id} 没有完成标记 {ce.COMPLETE_MARK}（缺证），拒绝读取")
    marker = _load_json(marker_path)
    recorded = marker.get("artifacts")
    if not isinstance(recorded, dict) or set(recorded) != set(ce.CELL_ARTIFACTS):
        raise ValueError(f"格 {cell_id} 的完成标记产物清单不完整，拒绝读取")
    for name, item in recorded.items():
        path = cell_dir / name
        if not path.is_file():
            raise ValueError(f"格 {cell_id} 缺产物 {name}（完成标记登记过），拒绝读取")
        if _sha256(path) != item.get("sha256") or path.stat().st_size != item.get("size"):
            raise ValueError(f"格 {cell_id} 的 {name} 与完成标记的 SHA-256 / 大小不符（落盘后被改过），拒绝读取")
    manifest = marker.get("details")
    status = DETAIL_UNCHECKED
    if details:
        if isinstance(manifest, dict) and manifest and marker.get("detail_dir"):
            problems = ce.detail_manifest_problems(root / str(marker["detail_dir"]), manifest)
            if problems:
                raise ValueError(f"格 {cell_id} 的明细与完成标记登记的清单不符，拒绝读取：" + "；".join(problems[:6]))
            status = DETAIL_VERIFIED
        else:
            status = DETAIL_LEGACY
    backfill = marker.get("detail_manifest_backfill")
    return {"cell_dir": cell_dir, "artifacts": "verified", "details": status, "n_details": len(manifest) if isinstance(manifest, dict) else 0,
            "detail_manifest_backfill": backfill if isinstance(backfill, dict) else None, "marker": state.get("marker"), "sealed_at": marker.get("sealed_at")}


def verify_landed_cell(root: Path, folder: str, cell_id: str, *, details: bool = True, require_details: bool | None = None) -> Path:
    """修订 01 Part B P0-2 fail-closed：消费一个格之前核验它的完成标记——目录在、状态机 ``completed``、``_complete.json`` 在且登记的
    三件套逐件 SHA-256 与大小相同；标记里另登记了逐单明细哈希的，明细文件同样逐件核对（:func:`landed_cell_trust`）。任一缺失 / 损坏 /
    未完成即抛 :class:`ValueError`，拒绝读取。

    ``require_details=True``（二次返工 V2-P1-1）：明细清单必须在并核验通过——历史格标记不含 ``details`` 同样拒绝；缺省 ``None`` 只核验登记过的。"""
    trust = landed_cell_trust(root, folder, cell_id, details=details)
    if details and require_details is True and trust["details"] != DETAIL_VERIFIED:
        raise ValueError(f"格 {cell_id} 的完成标记不含明细清单（历史格，明细状态 {trust['details']}）：这里要求明细哈希核验通过，拒绝读取")
    return trust["cell_dir"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


TRANCHE1_CHECK_PATH = "reports/indep_ai/phase32_tranche/tranche1_check.json"  # 退化核对记录（scripts/run_phase32_cells.py 落盘；消费端按输入 SHA-256 复核）
TRANCHE1_CELL = "p32_tranche1_check"


def tranche1_paths(root: Path) -> dict[str, Path]:
    """退化核对消费的全部输入文件（仓库相对路径 → 路径）：核对格与 REGIME_D 的 ``summary.json`` + 三组 ``fills`` / ``ledger``。二次返工 V2-P0-2：
    核对记录必须绑定这些文件的 SHA-256，任何一份在记录落盘之后被改过都要被拦下。"""
    mine_runs = root / ce.P32_TRACK_DIRS["1a"] / "runs" / TRANCHE1_CELL
    mine_detail = root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / TRANCHE1_CELL
    obj = OBJECTS["REGIME_D"]
    ref_runs, ref_detail = root / obj["folder"] / obj["id"], root / obj["fills"]
    paths = {(mine_runs / "summary.json").relative_to(root).as_posix(): mine_runs / "summary.json",
             (ref_runs / "summary.json").relative_to(root).as_posix(): ref_runs / "summary.json"}
    for group in GROUPS:
        for stem in ("fills", "ledger"):
            paths[(mine_detail / f"{stem}_{group}.csv").relative_to(root).as_posix()] = mine_detail / f"{stem}_{group}.csv"
            paths[(ref_detail / f"{stem}_{group}.csv").relative_to(root).as_posix()] = ref_detail / f"{stem}_{group}.csv"
    return paths


def tranche1_inputs(root: Path) -> dict[str, str]:
    """退化核对的全部输入文件当前的 SHA-256（任一文件不在即缺证，抛 :class:`ValueError`）。"""
    paths = tranche1_paths(root)
    missing = sorted(key for key, path in paths.items() if not path.is_file())
    if missing:
        raise ValueError(f"退化核对的输入不在（缺证）：{missing}")
    return {key: _sha256(path) for key, path in paths.items()}


def _tranche1_diff(a: Any, b: Any, path: str, out: list[str]) -> None:
    """已入库 REGIME_D 汇总里有、且两份都有的键逐项比较（数值键按位相同）；B 路径多出的键（``phase22c``）单独列出。"""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            if key not in b:
                out.append(f"{path}.{key}: 缺")
            else:
                _tranche1_diff(a[key], b[key], f"{path}.{key}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: 长度 {len(a)} ≠ {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                _tranche1_diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            out.append(f"{path}: {a!r} ≠ {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} ≠ {b!r}")


def _table_identical(reference: Any, mine: Any) -> tuple[bool, list[str], list[str]]:
    """两张明细表逐位相同：行数相同、**基线的全部列都在候选里**（缺任一列直接判不同——旧写法只比列名交集，删掉候选的 ``price`` 列仍判相同）、
    基线各列的值逐位相同。返回 (是否相同, 候选缺的列, 候选多出的列)。"""
    missing = sorted(set(reference.columns) - set(mine.columns))
    extra = sorted(set(mine.columns) - set(reference.columns))
    if missing:
        return False, missing, extra
    common = list(reference.columns)
    return bool(mine.height == reference.height and reference.select(common).equals(mine.select(common))), missing, extra


def check_tranche1(root: Path, *, log: Any = print) -> dict[str, Any]:
    """Track 1A 的精确退化核对：``p32_tranche1_check``（多批 ``[0]`` + ``phase_budget_allow_regime_resize`` + R0_DEF + D 0.50）必须与已入库的
    ``REGIME_D``（A 路径 + 同一 Regime 与 D）逐位相同——5 档成本的全部汇总键（已入库汇总里有的）、基准档的逐单成交与账本。

    二次返工 V2-P0-2：明细表核验**完整列集合**（基线全部列都在候选里，缺列即 ``DIFFERENT``），记录里另登记双方 ``summary.json`` 与三组
    ``fills`` / ``ledger`` 的 SHA-256（``inputs``）——重试 / 点名单格 / 正式报告入口按它复核当前磁盘上的文件。"""
    obj = OBJECTS["REGIME_D"]
    mine_runs = root / ce.P32_TRACK_DIRS["1a"] / "runs" / TRANCHE1_CELL
    mine_dir = root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / TRANCHE1_CELL
    ref_runs, ref_dir = root / obj["folder"] / obj["id"], root / obj["fills"]
    paths = tranche1_paths(root)
    inputs = {key: _sha256(path) for key, path in paths.items()}  # 先按当前磁盘上的字节取摘要；文件缺失在此抛 FileNotFoundError
    mine, ref = _load_json(mine_runs / "summary.json"), _load_json(ref_runs / "summary.json")
    report: dict[str, Any] = {"cell": TRANCHE1_CELL, "reference": f"{obj['folder']}/{obj['id']}/summary.json", "tolerance": "bit-identical", "groups": {}, "identical": True, "inputs": inputs}
    for group, block in mine["groups"].items():
        entry: dict[str, Any] = {"n_differences": 0, "differences": [], "extra_keys": {}}
        for tag, level in ref["groups"][group]["levels"].items():
            diffs: list[str] = []
            _tranche1_diff(level, block["levels"][tag], f"levels[{tag}]", diffs)
            entry["n_differences"] += len(diffs)
            entry["differences"].extend(diffs[:50])
            entry["extra_keys"][tag] = sorted(set(block["levels"][tag]) - set(level))
        mine_fills, ref_fills = pl.read_csv(mine_dir / f"fills_{group}.csv"), pl.read_csv(ref_dir / f"fills_{group}.csv")
        same_fills, fills_missing, fills_extra = _table_identical(ref_fills, mine_fills)
        mine_ledger, ref_ledger = pl.read_csv(mine_dir / f"ledger_{group}.csv"), pl.read_csv(ref_dir / f"ledger_{group}.csv")
        same_ledger, ledger_missing, ledger_extra = _table_identical(ref_ledger, mine_ledger)
        entry.update({
            "n_fills": int(ref_fills.height), "n_fills_mine": int(mine_fills.height), "fills_identical": bool(same_fills),
            "fills_missing_columns": fills_missing, "fills_extra_columns": fills_extra, "n_ledger": int(ref_ledger.height),
            "ledger_identical": bool(same_ledger), "ledger_missing_columns": ledger_missing, "ledger_extra_columns": ledger_extra,
        })
        entry["identical"] = entry["n_differences"] == 0 and same_fills and same_ledger
        entry["max_abs_diff_daily_returns_08"] = float(
            np.max(np.abs(np.asarray(block["levels"]["0.0800%"]["daily_returns"]) - np.asarray(ref["groups"][group]["levels"]["0.0800%"]["daily_returns"])))
        )
        report["groups"][group] = entry
        report["identical"] &= bool(entry["identical"])
        log(f"  {group}: 汇总差异 {entry['n_differences']} 项，成交 {entry['n_fills']} / {entry['n_fills_mine']} 笔 {'逐位相同' if same_fills else '不同'}，账本 {'逐位相同' if same_ledger else '不同'}")
    report["verdict"] = "IDENTICAL" if report["identical"] else "DIFFERENT"
    return report


def tranche1_record_problems(root: Path, record: Any) -> list[str]:
    """已落盘的退化核对记录是否仍然可信（二次返工 V2-P0-2）：结构（``verdict`` / ``identical`` / 组集合恰为 g1 / g2 / g3）+ 它绑定的每一个输入文件
    当前的 SHA-256 与记录严格一致。旧记录没有 ``inputs`` 时就地重做一次核对（不落盘）：仍为 IDENTICAL 才算可信。返回问题清单，空 = 可信。"""
    if not isinstance(record, dict):
        return ["退化核对记录不是一个 JSON 对象"]
    problems: list[str] = []
    if record.get("verdict") != "IDENTICAL" or not record.get("identical") or sorted(record.get("groups") or {}) != ["g1", "g2", "g3"]:
        problems.append(f"退化核对记录不是 IDENTICAL（verdict={record.get('verdict')!r}，组 {sorted(record.get('groups') or {})}）")
    try:
        current = tranche1_inputs(root)
    except ValueError as error:
        return [*problems, str(error)]
    bound = record.get("inputs")
    if isinstance(bound, dict) and bound:
        changed = sorted(key for key in set(bound) | set(current) if bound.get(key) != current.get(key))
        if changed:
            problems.append(f"退化核对记录绑定的是另一份输入（SHA-256 不符：{changed[:6]}{'…' if len(changed) > 6 else ''}）——基线或核对格在记录落盘后被改过")
    else:
        live = check_tranche1(root, log=lambda _line: None)
        if live["verdict"] != "IDENTICAL":
            problems.append("退化核对记录没有绑定输入摘要，且就地重做的核对不是 IDENTICAL")
    return problems


def check_tranche1_record(root: Path, path: str = TRANCHE1_CHECK_PATH) -> dict[str, Any]:
    """修订 01 Part B P0-2 → 二次返工 V2-P0-2：Track 1A 的退化核对记录必须在、结构合格，且**当前磁盘上**双方 ``summary.json`` 与全部
    ``fills`` / ``ledger`` 的 SHA-256 与记录严格一致（旧记录没有摘要时就地重做核对），否则抛 :class:`ValueError`（前置核对非 IDENTICAL
    不得出正式判定）。返回核验通过的记录。"""
    record_path = root / path
    if not record_path.is_file():
        raise ValueError(f"退化核对记录 {path} 不在（缺证），拒绝生成报告")
    record = _load_json(record_path)
    problems = tranche1_record_problems(root, record)
    if problems:
        raise ValueError(f"退化核对记录 {path} 不再可信：{'；'.join(problems)}，拒绝生成报告")
    if not (isinstance(record.get("inputs"), dict) and record["inputs"]):
        record = {**check_tranche1(root, log=lambda _line: None), "legacy_record_recomputed": True}
    return record


def fast_fit_problems(record: Any) -> list[str]:
    """逐位对账记录（``fast_fit_parity.json``）是否有效（二次返工 V2-P1-3）：三对对账都是 ``ALL IDENTICAL`` 且 pkl 字节比较真做了、两侧耗时都是
    有限正数、计时门种子齐全且字段齐全；返回问题清单（空 = 有效）。"""
    if not isinstance(record, Mapping) or not record:
        return ["记录为空或不成器"]
    problems: list[str] = []
    parity = record.get("parity") or []
    if len(parity) != 3:
        problems.append(f"对账条目 {len(parity)} 条 ≠ 3")
    for item in parity:
        if item.get("verdict") != FAST_FIT_REQUIRED_VERDICT or item.get("pkl_compared") is not True:
            problems.append(f"{item.get('model')}（{item.get('path')}）: verdict={item.get('verdict')!r}，pkl_compared={item.get('pkl_compared')!r}")
        for key in ("mode_b_seconds", "mode_c_seconds"):
            value = item.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                problems.append(f"{item.get('model')}: {key}={value!r} 不是有限正数")
    timing = record.get("timing_gate") or {}
    if timing.get("t_proj_6ph_hours") is None or not timing.get("branch") or timing.get("seeds_complete") is not True:
        problems.append("计时门字段缺失或种子 / 折不全")
    return problems


def _p32_world(root: Path) -> Any:
    config = yaml.safe_load((root / ce.P32_RULES_CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params({**config, "run": {**config["run"], "name": "p32_compare"}}, run_id="p32_compare")
    return params, ai.build_world(params, smoke=False)


def _trigger_day_delta(daily_cell: Mapping[str, tuple[Sequence[str], Sequence[float]]], daily_ref: Mapping[str, tuple[Sequence[str], Sequence[float]]], days: Mapping[str, Any]) -> dict[str, float]:
    """触发日上的账本 − 参照差，逐组，**日收益率直接相加（不带日初净值权重）**：单位是日收益之和（bp = ×1e4），不是初始净值贡献。
    报告里与「乘日初净值的初始净值贡献」分列，绝不混称（修订 01 修复 5）。"""
    flags = np.zeros(len(days["dates"]), dtype=bool)
    for i, on in enumerate(days["trigger"]):
        flags[i] = bool(on)
    out = {}
    for group, (dates, returns) in daily_cell.items():
        ref = daily_ref[group]
        if [str(d)[:10] for d in ref[0]] != [str(d)[:10] for d in dates]:
            raise ValueError(f"{group} 的日收益日期向量与参照不一致")
        out[group] = float(np.sum(np.asarray(returns)[flags] - np.asarray(ref[1])[flags]))
    return out


def build_p32_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None, world: Any = None, fast_fit: Mapping[str, Any] | None = None,
    q_v4: Mapping[str, Any] | None = None, strict: bool = True,
) -> dict[str, Any]:
    """只读生成阶段三十二横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。
    ``world``（样本世界）、``scan``（DSR 试验池扫描）、``fast_fit``（逐位对账记录）与 ``q_v4``（Track 4 的核对结果）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix = ce.p32_load_matrix(root)
    matrix_boot = matrix["physical_diagnostics"]["bootstrap"]
    if boot is None and ((int(matrix_boot["block_days"]), int(matrix_boot["n_resamples"]), int(matrix_boot["seed"])) != (settings["block_days"], settings["n_boot"], settings["seed"])
                         or abs(float(matrix_boot["ci_level"]) - settings["confidence"]) > 1e-12):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")
    windows = {str(key): [str(v) for v in pair] for key, pair in matrix["physical_diagnostics"]["reversal_windows"].items()}
    mandatory = [*MANDATORY_P32]  # 二次返工 V2-P1-3：ASYM / TCN 与全部必跑派生格都在必跑清单里，strict 模式缺任一即抛错
    missing = [code for code in mandatory if not landed(root, code)]
    if missing and strict:
        raise FileNotFoundError(f"阶段三十二的必跑产物还没落盘：{missing}")
    if fast_fit is not None:
        ff = dict(fast_fit)
    else:
        ff = _load_json(root / FAST_FIT_RECORD) if (root / FAST_FIT_RECORD).is_file() else {}
    if strict:  # 二次返工 V2-P1-3：逐位对账记录不在 / 无效即抛错（注入的同样核验），不静默回退成空字典
        problems = fast_fit_problems(ff)
        if problems:
            raise ValueError(f"逐位对账记录 {FAST_FIT_RECORD} 不在或无效（strict 模式不回退成空字典）：" + "；".join(problems[:6]))
    if strict:  # 修订 01 Part B P0-2 fail-closed：前置核对必须 IDENTICAL，消费的每一个格都要过完成标记 + SHA-256 校验
        check_tranche1_record(root)
        for code, obj in OBJECTS.items():
            if obj["kind"] == "cell" and landed(root, code):
                verify_landed_cell(root, obj["folder"], obj["id"])
    optional = [code for code in OBJECTS if code not in mandatory]
    summaries = load_summaries(root)
    facts = {code: facts_of(summary, windows) for code, summary in summaries.items()}
    seal = _seal_check(summaries)
    if not seal["sealed"]:
        raise ValueError(f"封存核验失败：{seal['problems'][:5]}")
    t3, t3_evidence = c23.rule_reference(root)
    t3_daily = None if t3 is None else (t3["dates"], t3["returns"])
    corr_t3 = {code: ce.p28_abs_corr_vs_t3(summary, BASE_TAG, t3_daily)[0] for code, summary in summaries.items()}
    corr_regime = {code: None if code == "REGIME_D" else ce.p25_abs_corr_vs_regime_d(root, summary, BASE_TAG) for code, summary in summaries.items()}
    daily = {code: daily_of(summary) for code, summary in summaries.items()}
    if world is None:
        world = _p32_world(root)
    params, world = world
    dense, pools, btc = world.dense, world.universe.pools, params.btc_symbol
    start_hour, end_hour = dense.hour_index(world.oos_start), dense.hour_index(world.oos_end)
    equity = float(summaries["REGIME_D"]["capital"])
    # ---- Track 1A ----
    tranche_fills = {code: fills_of(root, code) for code in ("REGIME_D", "p32_tranche3_raw", *TRANCHE_GATE_CELLS)}
    adv = {code: {group: ce.p32_adv_participation(dense, fills) for group, fills in parts.items()} for code, parts in tranche_fills.items()}
    correlation = {code: ce.p32_phase_correlation(summaries[code]) for code in TRANCHE_GATE_CELLS if "phases_a_equivalent" in summaries[code]}
    overlap = {}
    for code in correlation:
        for group in GROUPS:
            overlap.setdefault(code, {})[group] = ce.p32_holding_overlap(dense, {hour: ce.p32_read_detail(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / code / f"a_equiv_fills_{hour}_{group}.csv") for hour in HOURS}, start_hour, end_hour)
    c0_ew = {code: ce.p32_c0_vs_ew6(summaries[code], correlation[code], summaries[code]["cost"]["fee_one_way"]) for code in correlation}
    small = {}
    for code in SMALL_CELLS:
        if code in summaries:
            small[code] = {group: (summaries[code].get("execution") or {}).get(group, {}) for group in summaries[code]["groups"]}  # 离散执行器的拒单 / 残仓 / 有效敞口统计在汇总顶层 execution[组]
            small[code]["_facts"] = {group: summaries[code]["groups"][group]["levels"][BASE_TAG]["metrics"] for group in summaries[code]["groups"]}
    tranche = gate_tranche32(facts, adv, small)
    # ---- Track 1B ----
    selloff_returns = bt.causal_btc_168h_returns(dense, btc)
    days = ce.p32_trigger_days(dense, pools, selloff_returns, start_hour, end_hour, btc)
    bucket = ce.p32_bucket_audit(dense, days, fills_of(root, "REGIME_D"), equity)
    selloff: dict[str, Any] = {"days": {k: v for k, v in days.items() if k not in ("hours",)}, "bucket_audit": bucket, "cells": {}}
    for code, ref in SELLOFF_REFERENCE.items():
        if code not in summaries:
            continue
        events = {group: ce.p32_read_detail(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1b"] / code / f"selloff_events_{group}.csv") for group in GROUPS}
        bill = ce.p32_selloff_bill(dense, days, events, fills_of(root, code), fills_of(root, ref), ledger_of(root, code), ledger_of(root, ref), equity)
        big_up = ce.p32_big_up_check(days, daily[code], daily[ref])
        delta = _trigger_day_delta(daily[code], daily[ref], days)
        boot_pairs = ec.paired_block_bootstrap({g: (list(daily[code][g][0]), daily[code][g][1].tolist()) for g in GROUPS}, {g: (list(daily[ref][g][0]), daily[ref][g][1].tolist()) for g in GROUPS},
                                                block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])
        selloff["cells"][code] = {"reference": ref, "bill": bill, "big_up": big_up, "trigger_day_delta": delta, "bootstrap": boot_pairs,
                                  "counts": {group: summaries[code]["selloff"][group]["counts"] for group in GROUPS}}
    selloff_gate = gate_selloff32(facts, {code: item["bill"] for code, item in selloff["cells"].items()}, {code: item["big_up"] for code, item in selloff["cells"].items()},
                                  {code: item["trigger_day_delta"] for code, item in selloff["cells"].items()})
    # ---- Track 2 ----
    asym: dict[str, Any] = {"landed": "ASYM" in summaries, "cells": {}, "squeeze": None, "worst_short": {}, "adv_tiers": {}}
    mlp_legs = [leg for part in fills_of(root, "MLP").values() for leg in _legs_net(dense, part)]
    asym["worst_short"]["MLP"] = worst_short_legs(mlp_legs, equity)
    asym["adv_tiers"]["MLP"] = adv_tier_split(dense, pools, mlp_legs, equity)
    if asym["landed"]:
        asym["squeeze"] = squeeze_diagnostics(world, ce.P32_ASYM_RUN, root)
        legs = {code: {group: _legs_net(dense, fills) for group, fills in fills_of(root, code).items()} for code in ASYM_STANDALONE}
        for code, parts in legs.items():
            pooled = [leg for part in parts.values() for leg in part]
            asym["worst_short"][code] = worst_short_legs(pooled, equity)
            asym["adv_tiers"][code] = adv_tier_split(dense, pools, pooled, equity)
        asym["bootstrap"] = {code: ec.paired_block_bootstrap({g: (list(daily[code][g][0]), daily[code][g][1].tolist()) for g in GROUPS}, {g: (list(daily[ref][g][0]), daily[ref][g][1].tolist()) for g in GROUPS},
                                                            block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])
                             for code, ref in {**{c: "MLP" for c in ASYM_STANDALONE}, **{c: "REGIME_D" for c in ASYM_BLEND.values()}}.items() if code in daily}
        for code in R2_CELLS:
            if code in summaries:
                asym["cells"][code] = {"facts": facts[code]}
        asym["gate"] = gate_asym32(facts, asym["squeeze"]["median_auroc"], asym["worst_short"], corr_t3)
    # ---- Track 3 ----
    tcn: dict[str, Any] = {"landed": "TCN" in summaries, "corr18": None, "partial": None, "overlap": None, "feature_spearman": None, "gate": None}
    if tcn["landed"]:
        tcn["corr18"] = prediction_corr_18(root, {"LGBM": "p23_lgbm_base_v2", "MLP": "p23_mlp_base_v2", "ASYM": ce.P32_ASYM_RUN, "TCN": ce.P32_TCN_RUN})
        tcn["partial"] = partial_rank_18(root, ce.P32_TCN_RUN, ("p23_lgbm_base_v2", "p23_mlp_base_v2"))
        tcn["overlap"] = worst_day_overlap(daily["TCN"], {"MLP": daily["MLP"], "LGBM": daily["LGBM"]})
        tcn_members = {group: {"rows": np.asarray(members["rows"]), "pred": np.asarray(members["pred"])} for group, members in ce.P32Worlds(root).members_for(ce.P32_TCN_RUN, alt=False, world=world).items()}
        from ..indep_ai import dataset as ds

        tcn["feature_spearman"] = feature_spearman(world, tcn_members, ds.TABLE_FEATURES)
        tcn["bootstrap"] = {code: ec.paired_block_bootstrap({g: (list(daily[code][g][0]), daily[code][g][1].tolist()) for g in GROUPS}, {g: (list(daily[ref][g][0]), daily[ref][g][1].tolist()) for g in GROUPS},
                                                           block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])
                            for code, ref in {"TCN": "MLP", "p32_blend_lgbm_tcn_regd": "REGIME_D", "p32_blend3_eq_raw": "BL_28_R1", "p32_blend3_eq_regd": "REGIME_D", "p32_blend3_asym_regd": "REGIME_D"}.items() if code in daily}
        tcn["gate"] = gate_blend3_32(facts, {"median_abs_vs_mlp": (tcn["corr18"]["pairs"].get("MLP|TCN") or tcn["corr18"]["pairs"].get("TCN|MLP") or {}).get("median_abs")}, tcn["partial"], corr_t3)
        tcn["adv_tiers"] = adv_tier_split(dense, pools, [leg for part in fills_of(root, "TCN").values() for leg in _legs_net(dense, part)], equity)
    # ---- 逐年 / LOYO 与四张体检表 ----
    yl = {code: yearly_loyo(daily[code]) for code in ("REGIME_D", "BL_28_R1", "MH_7030", "MLP", "LGBM", *TRANCHE_GATE_CELLS, *SELLOFF_GATE_CELLS, *optional) if code in daily}
    yl_diff = {code: {ref: diff_yearly(yl[code], yl[ref]) for ref in ("REGIME_D", "MLP") if ref in yl and code != ref} for code in yl}
    # ---- Track 4 ----
    plan = q_v4_plan(tranche, selloff_gate, asym.get("gate") or {}, tcn.get("gate") or {})
    track4 = {"plan": plan, "promotion": None, "runs": {}, "verdict": "Q_v3 卫冕" if not plan["triggered"] else None}
    if q_v4 is not None:
        track4.update(q_v4)
    # ---- 第七项观察（DSR）----
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    scanned = {run["run_id"] for run in scan_data["included"]}
    gate7_codes = {name: name for name in ("p23_lgbm_base_v2", "p23_mlp_base_v2", ce.P32_ASYM_RUN, ce.P32_TCN_RUN) if name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"], "seal_right_boundaries": seal["right_boundaries"],
        "window": {"ai": c24.AI_WINDOW, "dev_end": DEV_END}, "boot": settings, "reversal_windows": windows,
        "objects": {code: {"kind": OBJECTS[code]["kind"], "label": LABELS.get(code, code), "facts": facts.get(code), "corr_t3": corr_t3.get(code), "corr_regime_d": corr_regime.get(code)} for code in summaries},
        "tranche": {"gate": tranche, "adv": adv, "correlation": correlation, "overlap": overlap, "c0_vs_ew": c0_ew, "small": {code: {g: v for g, v in parts.items() if g != "_facts"} for code, parts in small.items()},
                    "small_facts": {code: parts["_facts"] for code, parts in small.items()}},
        "selloff": selloff | {"gate": selloff_gate},
        "asym": asym, "tcn": tcn, "yearly": yl, "yearly_diff": yl_diff, "track4": track4, "fast_fit": ff,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "by_code": gate7, "not_in_scan": [n for n in ("p23_lgbm_base_v2", "p23_mlp_base_v2", ce.P32_ASYM_RUN, ce.P32_TCN_RUN) if n not in scanned]},
        "t3_reference": t3_evidence, "root": str(root), "dry_run": {k: v for k, v in (("missing_mandatory", missing),) if v},
    }
    return {"markdown": render_p32(data), "data": data}


# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------------------
def _n(value: Any, fmt: str = ".3f") -> str:
    """None-safe 数字格式（缺证记 —）。"""
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else format(float(value), fmt)


def _gate_rows(gate: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for code, item in gate.get("candidates", {}).items():
        if not item.get("landed"):
            rows.append([LABELS.get(code, code), "未落盘", "—", "—"])
            continue
        rows.append([LABELS.get(code, code), f"{item['n_passed']} / {len(item['checks'])}", _checks_rows(item["checks"]), "**过线**" if item["passed"] else "不过线"])
    return rows


def _answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页四问 × 四轨 + Track 4：每轨一行结论、一行证据、一行建议（机械文案；区间跨零如实标「方向尚不确定」）。"""
    objects, tranche, selloff, asym, tcn = data["objects"], data["tranche"]["gate"], data["selloff"]["gate"], data["asym"], data["tcn"]
    out: list[dict[str, str]] = []

    def ci(block: Mapping[str, Any]) -> str:
        if not block:
            return "—"
        tag = "方向尚不确定（区间跨零）" if not block["excludes_zero"] else ("稳定改善" if block["point"] > 0 else "稳定退步")
        return f"{block['point']:+.3f} [{block['ci_low']:+.3f}, {block['ci_high']:+.3f}]（{tag}）"

    # Track 1A
    rows = []
    for code in TRANCHE_GATE_CELLS:
        f = objects[code]["facts"]
        p95 = tranche["candidates"][code].get("p95")
        rows.append(f"`{code}` {f['utc00_08']:.4f} / 0.15% {f['utc00_15']:.4f} / MDD {f['mdd']:.2%} / P95 参与率 {('—' if p95 is None else f'{p95:.2e}')}（REGIME_D {tranche['reference_p95']:.2e}）")
    corr6 = data["tranche"]["correlation"].get("p32_tranche6_regd", {}).get("median", {})
    out.append({"track": "Track 1A · 多批分时 × REGIME_D", "q1": f"物理变化：多批账户把决策摊到多个 UTC 时点并保留 Regime 与部分调仓（退化核对 `p32_tranche1_check` 与 REGIME_D 逐位相同）；对照 `p32_tranche3_raw` 排除「关掉 Regime / D 凑基线」。EW6 理论合成 {corr6.get('ew6_sharpe', float('nan')):.3f} 对共享 6 批账户 {objects['p32_tranche6_regd']['facts']['utc00_08']:.3f}，6×6 平均相关 {corr6.get('mean_offdiag_pearson', float('nan')):.3f}。",
                "q2": "；".join(rows), "q3": f"K_TRANCHE32 {'过线' if tranche['passed'] else '不过线'}（{tranche['n_passed']} / 2）；小资金 1k / 2k / 3k U 离散格见 Track 1A 表。",
                "q4": "**保留为默认关闭的研究开关**（K_TRANCHE32 过线才建议移植 quad_pillar；本轮不动多子账）" if not tranche["passed"] else "**进入联合验证**（建议移植 quad_pillar 多子账）"})
    # Track 1B
    rows = []
    for code in SELLOFF_GATE_CELLS:
        item = selloff["candidates"][code]
        cell = data["selloff"]["cells"].get(code, {})
        trig_bp = item.get("trigger_day_delta_bp")
        rows.append(f"`{code}` {objects[code]['facts']['utc00_08']:.4f} / 六时点中位 {objects[code]['facts']['six_phase_median']:.3f} / 最差 {objects[code]['facts']['six_phase_min']:.3f} / MDD {objects[code]['facts']['mdd']:.2%}；配对净夏普差 {ci(cell.get('bootstrap', {}))}；触发日累计差 {('—' if trig_bp is None else format(trig_bp, '+.1f') + ' bp')}；大涨日损失占比 {_pct((item.get('big_up') or {}).get('median_loss_share'))}")
    bucket = data["selloff"]["bucket_audit"]["groups"]
    med = lambda b, key: float(np.median([bucket[g]["v"][b][key] for g in bucket]))  # noqa: E731
    out.append({"track": "Track 1B · 因果暴跌防线", "q1": f"只读拆向（REGIME_D，{data['selloff']['days']['n_trigger']} 个触发日 = {data['selloff']['days']['n_v']} V 日 + {data['selloff']['days']['n_non_v']} 非 V 日；三组中位，bp）：V 日新开空当日 {med('OPEN_SHORT', 'same_net_pnl'):+.0f}、新开多 {med('OPEN_LONG', 'same_net_pnl'):+.0f}、存量 {med('CARRIED', 'same_net_pnl'):+.0f}；非 V 日新开空 {float(np.median([bucket[g]['non_v']['OPEN_SHORT']['same_net_pnl'] for g in bucket])):+.0f}、新开多 {float(np.median([bucket[g]['non_v']['OPEN_LONG']['same_net_pnl'] for g in bucket])):+.0f} → V 日失血{'单侧（追空）主导' if med('OPEN_SHORT', 'same_net_pnl') < 0 < med('OPEN_LONG', 'same_net_pnl') else '不是单侧'}。",
                "q2": "；".join(rows), "q3": f"K_SELLOFF32 {'过线' if selloff['passed'] else '不过线'}（{selloff['n_passed']} / 2）；365 触发日（153 V 日 + 212 非 V 触发日）账单（避开的亏损 / 放弃的盈利 / 补仓代价）见 Track 1B 表。",
                "q4": "**保留为默认关闭的研究开关**（纯因果控速只在触发日生效；K_SELLOFF32 不过线则不进 Q_v4）" if not selloff["passed"] else "**进入联合验证**（触发 Q_v4）"})
    # Track 2
    if asym.get("landed"):
        g = asym["gate"]
        sq = asym["squeeze"]
        rows = []
        for code in ASYM_STANDALONE:
            f = objects[code]["facts"] if code in objects else None
            if f:
                rows.append(f"`{code}` {f['utc00_08']:.4f} / 六时点中位 {f['six_phase_median']:.3f} / 极差 {f['seed_range']:.3f} / 最差 1% 空头段 {asym['worst_short'][code]['mean_loss']:+.0f} bp（{asym['worst_short'][code]['n_legs']} 段 / {asym['worst_short'][code]['n_events']} 个独立事件）")
        for code in ASYM_BLEND.values():
            if code in objects:
                f = objects[code]["facts"]
                rows.append(f"`{code}` {f['utc00_08']:.4f} / 六时点中位 {f['six_phase_median']:.3f} / 最差 {f['six_phase_min']:.3f} / 0.15% {f['utc00_15']:.4f}；配对净夏普差 {ci(asym['bootstrap'].get(code, {}))}")
        ws_gate, ws_ctrl = (asym["worst_short"].get("p32_mlp_asym_sqgate") or {}), (asym["worst_short"].get("p32_mlp_asym_unif_short") or {})
        ctrl_f = objects.get("p32_mlp_asym_unif_short", {}).get("facts") or {}
        verdict = ("风险头无独立价值（sqgate 只追平 CTRL）" if "只追平" in g.get("note", "") else "sqgate 相对 CTRL 有独立增量" if "sqgate" in g.get("standalone_passed", []) else "sqgate 单腿未过线")
        out.append({"track": "Track 2 · 多空解耦 + 挤空头 mlp_asym_ls", "q1": f"挤空头样本外 AUROC（三组中位）{_fmt(sq['median_auroc'])}、Brier {_fmt(sq['median_brier'])}、Top-10% Lift {_fmt(sq['median_top10_lift'], 3)}；M3（门控）对 CTRL（等空头预算统一减空）隔离「风险头是否只是少做空」：最差 1% 空头段 sqgate {_fmt(ws_gate.get('mean_loss'), 0, True)} bp 对 CTRL {_fmt(ws_ctrl.get('mean_loss'), 0, True)} bp、UTC 00 {objects['p32_mlp_asym_sqgate']['facts']['utc00_08']:.4f} 对 {_fmt(ctrl_f.get('utc00_08'), 4)} → {verdict}。",
                    "q2": "；".join(rows), "q3": f"K_ASYM32 {'过线' if g['passed'] else '不过线'}：单腿 {g.get('standalone_passed') or '无'}、融合 {g.get('blend_passed') or '无'}。",
                    "q4": "**进入联合验证**（触发 Q_v4）" if g["passed"] else "**停止**（M1/M2 / M3 / CTRL 都不过 K_ASYM32；现役 AI 腿不变）"})
    else:
        out.append({"track": "Track 2 · 多空解耦 + 挤空头 mlp_asym_ls", "q1": "训练尚未落盘。", "q2": "—", "q3": "—", "q4": "—"})
    # Track 3
    if tcn.get("landed"):
        g = tcn["gate"]
        f = objects["TCN"]["facts"]
        pair = (tcn["corr18"]["pairs"].get("MLP|TCN") or {})
        partial = tcn["partial"]["full"]
        rows = [f"`p32_tcn_ca` {f['utc00_08']:.4f} / 六时点中位 {f['six_phase_median']:.3f} / 最差 {f['six_phase_min']:.3f}；与 MLP 18 格预测相关中位 |ρ| {_fmt(pair.get('median_abs'), 3)}；控制 LGBM + MLP 后 18 格偏秩相关中位 {_fmt(partial['median'], 4, True)}（正格 {partial['n_positive']} / {partial['n_cells']}）"]
        for code in ("p32_blend_lgbm_tcn_regd", *BLEND3_CELLS):
            if code in objects:
                b = objects[code]["facts"]
                rows.append(f"`{code}` {b['utc00_08']:.4f} / 六时点中位 {b['six_phase_median']:.3f} / 最差 {b['six_phase_min']:.3f} / 0.15% {b['utc00_15']:.4f}；配对净夏普差 {ci(tcn['bootstrap'].get(code, {}))}")
        top_abs = tcn["feature_spearman"].get("top_abs", [])[:3]
        top_feats = "、".join(f"{t['feature']} {t['spearman']:+.3f}" for t in top_abs) or "—"
        out.append({"track": "Track 3 · 滚动 4H 因果序列 TCN 与三家族融合", "q1": f"计时门 T_proj_6ph = {_fmt(data['fast_fit'].get('timing_gate', {}).get('t_proj_6ph_hours'), 1)}h → Branch B（`trade_phases: [0]`）；同亏日重叠（对 MLP）{_pct((tcn['overlap']['others'].get('MLP') or {}).get('overlap_of_probe'))}；预测最像的旧特征：{top_feats}。",
                    "q2": "；".join(rows), "q3": f"K_BLEND3_32 {'过线' if g['passed'] else '不过线'}：单腿 {'✓' if g['single_passed'] else '✗'}、融合 {g['blend_passed'] or '无'}。",
                    "q4": "**进入联合验证**（触发 Q_v4）" if g["passed"] else "**保留为默认关闭的研究开关**（第三家族存在但不构成提名；Branch B 结论不外推到六相位训练项）"})
    else:
        out.append({"track": "Track 3 · 滚动 4H 因果序列 TCN 与三家族融合", "q1": "训练尚未落盘。", "q2": "—", "q3": "—", "q4": "—"})
    plan = data["track4"]["plan"]
    out.append({"track": "Track 4 · Q_v4", "q1": f"过线轨：{plan['legs'] or '无'}", "q2": data["track4"].get("verdict") or ("候选 " + "、".join(f"{k}:{v}" for k, v in plan["picked"])),
                "q3": json.dumps(data["track4"].get("promotion"), ensure_ascii=False) if data["track4"].get("promotion") else "—", "q4": data["track4"].get("verdict") or "待跑"})
    return out


_RUN_SUMMARIES: dict[str, dict[str, Any]] = {}


def root_of(data: Mapping[str, Any]) -> Path:
    return Path(data["root"])


def render_p32(data: Mapping[str, Any]) -> str:
    _RUN_SUMMARIES.clear()
    for code, obj in OBJECTS.items():
        if obj["kind"] == "run" and (root_of(data) / obj["folder"] / obj["id"] / "summary.json").is_file():
            _RUN_SUMMARIES[code] = _load_json(root_of(data) / obj["folder"] / obj["id"] / "summary.json")
    lines = ["# " + STAGE, "", f"- 生成时间 {data['created_at']}；Gate 1 = **{data['gate_1']}**{'（' + data['gate_1_note'] + '）' if data['gate_1_note'] else ''}；封存核验：{'通过' if data['sealed'] else '失败'}（全部汇总右边界 ≤ 2026-05-31）。",
             f"- 评估窗：独立 AI 线 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（{data['window']['ai']['n_folds']} 折）；配对 Bootstrap = {data['boot']['block_days']} 日循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × {data['boot']['confidence']:.0%}。",
             "", "## 一页决策摘要（四轨四问）", ""]
    lines += _table(("轨", "① 物理变化与排除替代解释的对照", "② 是否依赖年份 / 时点 / 流动性层 / 敞口", "③ 对现役基线的配对区间与最差代价", "④ 建议"), [(a["track"], a["q1"], a["q2"], a["q3"], a["q4"]) for a in _answers(data)], align=[":---", ":---", ":---", ":---", ":---"])
    lines += ["", "### 全轨门控总表", ""]
    rows = [("K_TRANCHE32（对 REGIME_D）", f"{data['tranche']['gate']['n_passed']} / 2", "过线" if data['tranche']['gate']['passed'] else "不过线"), ("K_SELLOFF32（对 REGIME_D）", f"{data['selloff']['gate']['n_passed']} / 2", "过线" if data['selloff']['gate']['passed'] else "不过线")]
    if data["asym"].get("gate"):
        g = data["asym"]["gate"]
        n_single = sum(1 for item in g["standalone"].values() if item.get("eligible"))
        n_blend = sum(1 for item in g["blend"].values() if not item.get("control"))
        rows.append(("K_ASYM32", f"单腿 {len(g['standalone_passed'])} / {n_single}、融合 {len(g['blend_passed'])} / {n_blend}（另 1 个 CTRL 对照，不判）", "过线" if g["passed"] else "不过线"))
    if data["tcn"].get("gate"):
        g = data["tcn"]["gate"]
        rows.append(("K_BLEND3_32", f"单腿 {'✓' if g['single_passed'] else '✗'}、融合 {len(g['blend_passed'])} / 2", "过线" if g["passed"] else "不过线"))
    rows.append(("Q_v4 五道联合门槛", "—" if not data["track4"]["plan"]["triggered"] else "见 Track 4", data["track4"].get("verdict") or "待跑"))
    lines += [*_table(("门禁", "通过项", "判定"), rows, align=[":---", ":---", ":---"]), ""]
    lines += ["### 门禁逐项", ""]
    for title, gate in (("K_TRANCHE32", data["tranche"]["gate"]), ("K_SELLOFF32", data["selloff"]["gate"])):
        lines += [f"**{title}**", "", *_table(("候选", "通过项", "逐项", "判定"), _gate_rows(gate), align=[":---", ":---", ":---", ":---"]), ""]
    if data["asym"].get("gate"):
        g = data["asym"]["gate"]

        def _asym_blend_row(code: str, item: dict[str, Any]) -> tuple[str, str, str, str]:
            if item.get("skipped"):
                why = "单腿 `" + str(item.get("standalone")) + "` 未过线，不判" + ("（CTRL 融合对照）" if item.get("control") else "")
                return LABELS[code], "—", why, "—"
            return LABELS[code], f"{item['n_passed']} / {len(item['checks'])}", _checks_rows(item["checks"]), "**过线**" if item["passed"] else "不过线"

        lines += ["**K_ASYM32**", "", *_table(("候选", "通过项", "逐项", "判定"), [([*[LABELS[c] for c in ASYM_STANDALONE if ASYM_STANDALONE[c] == item.get("mode")]][0] if item.get("mode") else c, f"{item['n_passed']} / {len(item['checks'])}", _checks_rows(item["checks"]), "**过线**" if item["passed"] else "不过线") for c, item in g["standalone"].items() if item.get("landed")]
                                         + [_asym_blend_row(c, item) for c, item in g["blend"].items() if item.get("landed")], align=[":---", ":---", ":---", ":---"]), ""]
    if data["tcn"].get("gate"):
        g = data["tcn"]["gate"]
        lines += ["**K_BLEND3_32**", "", *_table(("候选", "通过项", "逐项", "判定"), [("p32_tcn_ca 单腿", f"{g['single']['n_passed']} / 4", _checks_rows(g["single"]["checks"]), "**过线**" if g["single_passed"] else "不过线")]
                                         + [(LABELS[c], f"{item['n_passed']} / 5", _checks_rows(item["checks"]), "**过线**" if item["passed"] else "不过线") for c, item in g["blend"].items() if item.get("landed")], align=[":---", ":---", ":---", ":---"]), ""]
    lines += _section_yearly(data)
    lines += _section_physical(data)
    lines += _section_tranche(data)
    lines += _section_selloff(data)
    if data["asym"].get("landed"):
        lines += _section_asym(data)
    if data["tcn"].get("landed"):
        lines += _section_tcn(data)
    lines += _section_fast_fit(data)
    lines += _section_track4(data)
    lines += ["## 第七项观察 · DSR（只观察）", "", f"- 试验池（只计 {data['gate7']['pool_until']} 及更早入库的运行）：{_fmt(data['gate7']['pool'].get('n_runs'), 0)} 场、`n_raw` {_fmt(data['gate7']['pool'].get('n_raw'), 0)}、`N_eff` {_fmt(data['gate7']['pool'].get('n_eff'))}；中位集成组 DSR(N_eff) ≥ {data['gate7']['threshold']} 的候选 {data['gate7']['n_passed']} / {len(data['gate7']['by_code'])}。", ""]
    lines += ["## 封存与零回归核验", "", f"- 全部读入汇总的评估窗右边界与日收益末日 ≤ 2026-05-31：{'通过' if data['sealed'] else '失败'}；没有读取 `2026-06-01+` 盲测集与 `2026-12-01+` 前瞻封存区。", ""]
    return "\n".join(lines) + "\n"


def _section_yearly(data: Mapping[str, Any]) -> list[str]:
    codes = [c for c in ("REGIME_D", "BL_28_R1", "MH_7030", "MLP", "LGBM", "ASYM", "TCN", *TRANCHE_GATE_CELLS, *SELLOFF_GATE_CELLS, *ASYM_STANDALONE, *ASYM_BLEND.values(), "p32_blend_lgbm_tcn_regd", *BLEND3_CELLS) if c in data["yearly"]]
    lines = ["## 逐年与留一年法（LOYO）净夏普（三组均值日收益；2021 只有 3 ~ 12 月、2026 只有 1 ~ 5 月）", ""]
    rows = [(LABELS.get(c, c), *[_n(data['yearly'][c]['years'][str(y)]['mean_sharpe'], ".3f") if data['yearly'][c]['years'][str(y)]['mean_sharpe'] is not None else "—" for y in YEARS], _n(data['yearly'][c]['loyo_min'], '.3f')) for c in codes]
    lines += [*_table(("对象", *[str(y) for y in YEARS], "LOYO 最差"), rows), "", "夏普差（对 REGIME_D；融合格与训练场）/ 对 MLP（单腿派生格）：", ""]
    rows = []
    for c in codes:
        ref = "MLP" if c in ASYM_STANDALONE or c == "TCN" else "REGIME_D"
        if ref not in data["yearly_diff"].get(c, {}):
            continue
        d = data["yearly_diff"][c][ref]
        rows.append((LABELS.get(c, c), ref, *[_n(d["years"][str(y)], "+.3f") if str(y) in d["years"] else "—" for y in YEARS], *[_n(d["loyo"][str(y)], "+.3f") for y in YEARS]))
    lines += [*_table(("对象", "参照", *[f"Δ{y}" for y in YEARS], *[f"LOYO−{y}" for y in YEARS]), rows), ""]
    return lines


def _section_physical(data: Mapping[str, Any]) -> list[str]:
    codes = [c for c in ("MLP", "LGBM", "BL_28_R1", "REGIME_D", "MH_7030", "ASYM", "TCN", *TRANCHE_GATE_CELLS, *SELLOFF_GATE_CELLS, *ASYM_STANDALONE, *ASYM_BLEND.values(), "p32_blend_lgbm_tcn_regd", *BLEND3_CELLS) if c in data["objects"]]
    lines = ["## 纲领 v3.0 四大物理行为表（独立 AI 线，0.08% 基准档）", "", "### 1. 全 6 UTC 决策时点稳健性（六时点中位 = 六个相位各自跨组中位的中位；RankIC 读训练场汇总）", ""]
    rows = []
    for c in codes:
        f = data["objects"][c]["facts"]
        per = f["six_phase_per_phase"]
        rank_ic = _rank_ic_of(c)
        rows.append((LABELS.get(c, c), *[_n(per[str(h)], ".3f") for h in HOURS], _n(f['six_phase_median'], ".4f"), _n(f['six_phase_min'], ".4f"), _n(f['utc00_15'], ".4f"), rank_ic, f"{f['mdd']:.2%}", f"{f['ann_turnover']:.1f}×", _n(f['seed_range'], ".3f"),
                     "—" if data["objects"][c]["corr_t3"] is None else _n(data['objects'][c]['corr_t3'], ".3f")))
    lines += [*_table(("对象", *[f"{h:02d}:00" for h in HOURS], "六时点中位", "最差时点", "UTC 00 0.15%", "RankIC（3 组中位）", "MDD", "年化换手", "种子组极差", "|ρ| T3"), rows), ""]
    lines += ["### 2. 季度内老化斜率（三组均值日收益在自然月桶上的年化夏普；M1 ∈ {3, 6, 9, 12}、M2 ∈ {4, 7, 10, 1}、M3 ∈ {5, 8, 11, 2}）", ""]
    anchor = data["objects"]["REGIME_D"]["facts"]["m123"]
    rows = [(LABELS.get(c, c), _n(data['objects'][c]['facts']['m123']['M1'], ".3f"), _n(data['objects'][c]['facts']['m123']['M2'], ".3f"), _n(data['objects'][c]['facts']['m123']['M3'], ".3f"), _n(data['objects'][c]['facts']['m123']['gap'], ".3f"),
             _n(None if (data['objects'][c]['facts']['m123']['M3'] is None or anchor['M3'] is None) else data['objects'][c]['facts']['m123']['M3'] - anchor['M3'], '+.3f')) for c in codes]
    lines += [*_table(("对象", "M1", "M2", "M3", "M1 − M3 落差", "M3 相对 REGIME_D"), rows), "", "### 3. 五大历史反转拐点窗口（两端含；基准档日收益复合 − 1，跨组中位）", ""]
    labels = list(data["reversal_windows"])
    rows = [(LABELS.get(c, c), *[_pct(data['objects'][c]['facts']['reversal']['windows'][label]['median'], 2) for label in labels], _pct(data['objects'][c]['facts']['reversal_sum'], 2)) for c in codes]
    lines += [*_table(("对象", *labels, "五窗之和"), rows), ""]
    lines += ["### 4. 31A 多空 / 分层归因（空头与多头持仓段按月初 30d ADV 名次三层的净贡献，三组合计，初始净值 bp）+ 31B 拆向拆腿（REGIME_D，见 Track 1B 表）", ""]
    rows = []
    for c in ("MLP", "ASYM", "TCN", *ASYM_STANDALONE):
        block = (data["asym"].get("adv_tiers") or {}).get(c) or (data["tcn"].get("adv_tiers") if c == "TCN" else None)
        if not block:
            continue
        rows.append((LABELS.get(c, c), *[f"{block[t]['short_net_bp']:+.0f} / {block[t]['long_net_bp']:+.0f}（{block[t]['n_short']}）" for t in ("tier_1_5", "tier_6_12", "tier_13_20")]))
    lines += [*_table(("对象", "ADV 1–5（空 / 多 / 空头段数）", "ADV 6–12", "ADV 13–20"), rows), ""]
    return lines


def _rank_ic_of(code: str) -> str:
    summary = _RUN_SUMMARIES.get(code)
    if summary is None:
        return "—"
    value = ((summary.get("aggregate") or {}).get("diagnostics", {}) or {}).get("mean_rank_ic", {}).get("median")
    return "—" if value is None else f"{float(value):.4f}"


def _section_tranche(data: Mapping[str, Any]) -> list[str]:
    t = data["tranche"]
    lines = ["## Track 1A · 多批分时（6×6 相位相关 / EW6 对 C0_6 / 大小资金）", ""]
    for code, corr in t["correlation"].items():
        med = corr["median"]
        lines += [f"### `{code}` 的 A 等价六单时点（去掉多批、保留 Regime 与 D；每个时点一本账、各 1/6 资金）", "",
                  f"- 平均两两日收益 Pearson {med['mean_offdiag_pearson']:.3f} / Spearman {med['mean_offdiag_spearman']:.3f}；EW6 净夏普 {med['ew6_sharpe']:.4f}（年化 {med['ew6_ann']:.2%}、MDD {med['ew6_mdd']:.2%}、换手 {med['ew6_turnover_annual']:.1f}×）；共享账户 C0 净夏普 {data['objects'][code]['facts']['utc00_08']:.4f}（MDD {data['objects'][code]['facts']['mdd']:.2%}、换手 {data['objects'][code]['facts']['ann_turnover']:.1f}×）；平均持仓重叠率 {_n(_mean_overlap(t['overlap'][code]), '.3f')}。", ""]
        g = next(iter(corr["groups"].values()))
        budget = med["ew_budget_phases"]
        single = next(iter(corr["groups"].values()))["single_sharpe"]
        lines += [f"- 只在本格多批时点 {budget} 上等权合成的 EW{len(budget)}：净夏普 {_n(med['ew_budget_sharpe'], '.4f')}（年化 {_pct(med['ew_budget_ann'])}、MDD {_pct(med['ew_budget_mdd'])}）；六单时点各自净夏普（g1）" + "、".join(f"{h:02d} {_n(single[str(h)], '.3f')}" for h in HOURS) + "。", "",
                  *_table(("相位", *[f"{h:02d}:00" for h in HOURS]), [(f"{HOURS[a]:02d}:00", *[_n(g["pearson"][a][b], ".3f") for b in range(6)]) for a in range(6)]), "",
                  f"差额拆解（跨组中位；只描述）：共享账户对 EW6 的净损益差 {_fmt(_median_group(t['c0_vs_ew'][code], 'net_diff'), 0, signed=True)} bp；手续费 {_fmt(_median_group(t['c0_vs_ew'][code], 'fees_bp_c0'), 0)} 对 {_fmt(_median_group(t['c0_vs_ew'][code], 'fees_bp_ew6'), 0)} bp；内部轧差节省手续费 {_fmt(_median_group(t['c0_vs_ew'][code], 'internal_offset.fee_saved_bp'), 0)} bp；账户级必要减仓 {_fmt(_median_group(t['c0_vs_ew'][code], 'account_reduces'), 0)} 笔；缺线强平 {_fmt(_median_group(t['c0_vs_ew'][code], 'n_stale_closes'), 0)} 笔。", ""]
    lines += ["### 大资金冲击（同合约同小时净成交名义 / 因果 30d ADV；跨组中位）与内部轧差", ""]
    rows = []
    for code in ("REGIME_D", "p32_tranche3_raw", *TRANCHE_GATE_CELLS):
        parts = t["adv"][code]
        rows.append((LABELS.get(code, code), *[_fmt(_median_adv(parts, k), 6) for k in ("median", "p95", "p99", "max")], _fmt(_median_adv(parts, "missing_adv"), 0), _fmt(_median_adv(parts, "n_netted"), 0)))
    lines += [*_table(("对象", "中位", "P95", "P99", "最大", "缺 ADV 的 (合约, 小时)", "净额合并的拆行数"), rows), "",
              f"- 参与率 = 同合约同小时净成交名义（按参考资金 {ce.P32_ADV_CAPITAL_USD:,.0f} U 换算）/ 该合约因果 30 天日均成交额；门槛只看相对 REGIME_D 的 P95 降幅。", "", "### 小资金离散过滤器敏感性（中位集成组 g2；1,000 / 2,000 / 3,000 U × 最小名义 5 / 10 U）", ""]
    rows = []
    for code in SMALL_CELLS:
        if code not in t["small_facts"]:
            continue
        ex = t["small"].get(code, {}).get("g2", {})
        f = t["small_facts"][code]["g2"]
        rej = ex.get("rejected", {})
        rows.append((code, _n(f['sharpe'], ".4f"), f"{f['max_drawdown']:.2%}", _fmt(rej.get("count"), 0), _pct(rej.get("share_of_requested"), 2), _fmt((ex.get("residual") or {}).get("hours"), 0), _pct((ex.get("effective") or {}).get("gross_mean"), 1, False)))
    lines += [*_table(("格", "净夏普 0.08%", "MDD", "拒单笔数", "被拒名义占比", "残仓小时", "有效总敞口均值"), rows), ""]
    return lines


def _mean_overlap(parts: Mapping[str, Mapping[str, Any]]) -> float | None:
    values = [item["mean_overlap"] for item in parts.values() if item.get("mean_overlap") is not None]
    return float(np.mean(values)) if values else None


def _median_group(block: Mapping[str, Mapping[str, Any]], dotted: str) -> float | None:
    def dig(item: Any, keys: list[str]) -> Any:
        for key in keys:
            item = item.get(key) if isinstance(item, Mapping) else None
        return item

    values = [dig(item, dotted.split(".")) for item in block["groups"].values()]
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def _median_adv(parts: Mapping[str, Mapping[str, Any]], key: str) -> float | None:
    values = [item[key] for item in parts.values() if item.get(key) is not None]
    return float(np.median(values)) if values else None


def _section_selloff(data: Mapping[str, Any]) -> list[str]:
    s = data["selloff"]
    lines = ["## Track 1B · 因果暴跌防线", "", f"### Step 1B-0 · 只读拆向诊断（REGIME_D；{s['days']['n_trigger']} 个触发日 = {s['days']['n_v']} V 日 + {s['days']['n_non_v']} 非 V 续跌日；三组中位，初始净值 bp）", ""]
    bucket = s["bucket_audit"]["groups"]
    rows = []
    for split, title in (("all", "全部触发日"), ("v", "V 日"), ("non_v", "非 V 续跌日")):
        for b in ce.P32_BUCKETS:
            rows.append((title, b, _fmt(float(np.median([bucket[g][split][b]["n_legs"] for g in bucket])), 0), *[f"{float(np.median([bucket[g][split][b][f'{w}_net_pnl'] for g in bucket])):+.0f}" for w in ("same", "next", "full")],
                         f"{float(np.median([bucket[g][split][b]['same_price_pnl'] for g in bucket])):+.0f}", f"{float(np.median([bucket[g][split][b]['same_funding_pnl'] for g in bucket])):+.0f}", f"{float(np.median([bucket[g][split][b]['same_fees'] for g in bucket])):+.0f}"))
    lines += [*_table(("分组", "桶", "段数", "当日 24H", "次 24H", "完整持仓段", "当日价格损益", "当日资金费", "当日手续费"), rows), "", s["bucket_audit"]["note"], "",
              f"- 与 31B 的 365 / 153 / 212 对账（2021-03-01 / 03-02 两天来源说明）：本表按回测器的决策日向量（{s['days']['n_days']} 天，评估窗首日 2021-03-01 的 168h 收益用到了 2021-02 的面板历史）数出 {s['days']['n_trigger']} / {s['days']['n_v']} / {s['days']['n_non_v']}；V 日集合与 31B 落盘的 152 天逐日比对见 JSON。", "",
              "### 365 触发日（153 V 日 + 212 非 V 触发日）命中 / 误触账单（事件 = 被拦截 / 乘比例的空仓新开；参照账本同一持仓段按被压缩比例折算；三组中位，bp）与全窗配对", ""]
    rows = []
    for code, item in s["cells"].items():
        groups = item["bill"]["groups"]
        med = lambda split, key, _groups=groups: float(np.median([_groups[g][split][key] for g in _groups]))  # noqa: E731
        b = item["bootstrap"]
        c = item["counts"]
        rows.append((LABELS.get(code, code), LABELS.get(item["reference"], item["reference"]), _fmt(med("all", "n_events"), 0), f"{med('all', 'avoided_loss'):+.0f} / {med('all', 'forgone_profit'):+.0f} / {med('all', 'reentry_pnl'):+.0f}",
                     f"{med('all', 'delta_same'):+.0f} / {med('all', 'delta_next'):+.0f} / {med('all', 'delta_full'):+.0f}", f"{med('v', 'delta_full'):+.0f} / {med('non_v', 'delta_full'):+.0f}",
                     _pct(float(np.median([groups[g]["exposure"]["relative_change"] for g in groups])), 1), f"{b['point']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]", "跨零" if not b["excludes_zero"] else ("改善" if b["point"] > 0 else "退步"),
                     f"{int(np.median([c[g]['n_selloff_open_blocked'] for g in c]))} / {int(np.median([c[g]['n_selloff_open_scaled'] for g in c]))}"))
    lines += [*_table(("格", "参照", "事件数", "避开亏损 / 放弃盈利 / 补仓代价", "被压缩部分的损益 当日 / 次 24H / 完整", "V 日 / 非 V 日 完整", "触发日总敞口变化", "全窗配对净夏普差 [90% CI]", "判定", "拦截 / 受控新开（跨组中位）"), rows), "",
              "- 事件数 = 触发日里被暴跌防线触碰的空仓新开候选（逐组求和后取跨组中位）；账本的 `n_selloff_open_scaled` 统计全部受控新开（含被拦截的），`n_selloff_open_blocked` 是其中被全部拦截的。",
              "大涨日（BTC 当日 > +2.5%）零干预核对：" + "；".join(f"`{code}` {_fmt(item['big_up']['n_days'], 0)} 天、损失占比 {_pct(item['big_up']['median_loss_share'])}" for code, item in s["cells"].items()) + "。", ""]
    return lines


def _section_asym(data: Mapping[str, Any]) -> list[str]:
    a = data["asym"]
    lines = ["## Track 2 · 多空解耦 + 挤空头（四格消融与专项审计）", "", "### M0 / M1-M2 / M3 / CTRL 四格（0.08% 基准档；对照 MLP 与 REGIME_D）", ""]
    rows = []
    for c in ("MLP", *ASYM_STANDALONE, "REGIME_D", *ASYM_BLEND.values()):
        if c not in data["objects"]:
            continue
        f = data["objects"][c]["facts"]
        ws = a["worst_short"].get(c, {})
        rows.append((LABELS.get(c, c), _n(f['utc00_08'], ".4f"), _n(f['utc00_15'], ".4f"), f"{f['six_phase_median']:.3f} / {f['six_phase_min']:.3f}", _n(f['seed_range'], ".3f"), f"{f['mdd']:.2%}", f"{f['ann_turnover']:.1f}×",
                     "—" if not ws else f"{ws['mean_loss']:+.0f}（{ws['n_legs']} / {ws['n_symbols']} / {ws['n_events']}）",
                     _fmt(a["bootstrap"].get(c, {}).get("point"), 3, True) + ("" if c not in a["bootstrap"] else f" [{a['bootstrap'][c]['ci_low']:+.3f}, {a['bootstrap'][c]['ci_high']:+.3f}]")))
    lines += [*_table(("对象", "UTC 00 0.08%", "0.15%", "六时点中位 / 最差", "极差", "MDD", "换手", "最差 1% 空头段 bp（段 / 币 / 事件）", "配对净夏普差 [90% CI]"), rows), ""]
    if a.get("cells"):
        rows = [(c, _n(v['facts']['utc00_08'], ".4f"), f"{v['facts']['six_phase_median']:.3f} / {v['facts']['six_phase_min']:.3f}") for c, v in a["cells"].items()]
        lines += ["R2（并行检查点）附表：" + "；".join(f"`{c}` {r[1]} / {r[2]}" for c, *r in [(c, *r) for c, r in rows]) + "。", ""]
    sq = a["squeeze"]
    lines += ["### 挤空头样本外诊断（标签按 K32-5 现算；逐组与跨组中位）", "", *_table(("组", "AUROC", "Brier", "样本 / 正例", "基准命中率", "Top-10% 命中率", "Top-10% Lift"),
              [(g, _fmt(v["auroc"]), _fmt(v["brier"], 5), f"{v['n']:,} / {v['n_pos']:,}", _pct(v["base_rate"], 2, False), _pct(v["top10_hit_rate"], 2, False), _fmt(v["top10_lift"], 3)) for g, v in sq["groups"].items()]
              + [("中位", _fmt(sq["median_auroc"]), _fmt(sq["median_brier"], 5), "—", "—", "—", _fmt(sq["median_top10_lift"], 3))]), "",
              "按预测概率等宽分桶的校准（每 0.10 一桶；跨组中位）：", "", *_table(("概率桶", "平均预测概率", "命中率", "样本数"), [(f"{b['bin'] / 10:.1f} ~ {(b['bin'] + 1) / 10:.1f}", _pct(b["mean_p"], 2, False), _pct(b["hit_rate"], 2, False), _fmt(b["n"], 0)) for b in _median_calibration(sq)]), ""]
    return lines


def _median_calibration(sq: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups = list(sq["groups"].values())
    if not groups:
        return []
    out = []
    for b in range(10):
        rows = [next((x for x in g["calibration"] if x["bin"] == b), None) for g in groups]
        rows = [r for r in rows if r]
        if rows:
            out.append({"bin": b, "mean_p": float(np.median([r["mean_p"] for r in rows])), "hit_rate": float(np.median([r["hit_rate"] for r in rows])), "n": int(np.median([r["n"] for r in rows]))})
    return out


def _section_tcn(data: Mapping[str, Any]) -> list[str]:
    t = data["tcn"]
    lines = ["## Track 3 · 第三家族 TCN 与三家族融合", "", "### 四单腿 18 格（3 组 × 6 时点）两两预测 Spearman（格内秩相关的中位 / |中位|）", ""]
    corr = t["corr18"]
    rows = [(f"{p['a']} × {p['b']}", _fmt(p["median"], 3, True), _fmt(p["median_abs"], 3), _fmt(p["n_cells"], 0)) for p in corr["pairs"].values()]
    lines += [*_table(("配对", "中位 ρ", "中位 |ρ|", "格数"), rows), "", f"- K_BLEND3_32 用的 TCN × MLP：中位 |ρ| {_fmt((corr['pairs'].get('MLP|TCN') or {}).get('median_abs'), 3)}（门槛 < 0.78）。", "",
              "### 控制 LGBM + MLP 预测后的 18 格偏秩相关（对未来 24H 残差收益；每格 = 逐时点偏秩相关的均值）", ""]
    part = t["partial"]
    rows = [(f"{g}@{h:02d}", _fmt(part["cells"][k]["full"], 4, True), _fmt(part["cells"][k]["early"], 4, True), _fmt(part["cells"][k]["recent"], 4, True), _fmt(part["cells"][k]["n_timestamps"], 0))
            for k in sorted(part["cells"]) for g, h in [(k.split("@")[0], int(k.split("@")[1]))]]
    lines += [*_table(("格", "全窗", "早期（≤ 2023-11-30）", "近期", "时点数"), rows), "",
              f"- 18 格中位：全窗 {_fmt(part['full']['median'], 4, True)}（正格 {part['full']['n_positive']} / {part['full']['n_cells']}）、早期 {_fmt(part['early']['median'], 4, True)}（{part['early']['n_positive']} / {part['early']['n_cells']}）、近期 {_fmt(part['recent']['median'], 4, True)}（{part['recent']['n_positive']} / {part['recent']['n_cells']}）。", "",
              "### 同亏日重叠（三组日收益中位序列各自最差 10% 交易日）与预测最像的旧特征", "",
              f"- TCN 最差 {t['overlap']['n_worst_days']} 天（均值 {_pct(t['overlap']['worst_mean_return'], 2)}）：" + "；".join(f"与 {c} 重叠 {_pct(v['overlap_of_probe'], 1, False)}（对方口径 {_pct(v['overlap_of_other'], 1, False)}）" for c, v in t["overlap"]["others"].items()) + "。",
              "- TCN 预测与 28 维表格特征的截面 Spearman（跨组中位，|ρ| 前五）：" + "、".join(f"{x['feature']} {x['spearman']:+.3f}" for x in t["feature_spearman"].get("top_abs", [])) + "（31A 的 ΔR² 多因子归因未在本轮重算，只给单特征相关）。", "",
              "### 融合格（0.08% 基准档）", ""]
    rows = []
    for c in ("TCN", "REGIME_D", "BL_28_R1", "p32_blend_lgbm_tcn_regd", "p32_blend3_eq_raw", *BLEND3_CELLS):
        if c not in data["objects"]:
            continue
        f = data["objects"][c]["facts"]
        b = t["bootstrap"].get(c)
        rows.append((LABELS.get(c, c), _n(f['utc00_08'], ".4f"), _n(f['utc00_15'], ".4f"), f"{f['six_phase_median']:.3f} / {f['six_phase_min']:.3f}", f"{f['mdd']:.2%}", f"{f['ann_turnover']:.1f}×", _n(f['seed_range'], ".3f"),
                     "—" if b is None else f"{b['point']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]{'（跨零）' if not b['excludes_zero'] else ''}", "—" if data["objects"][c]["corr_t3"] is None else _n(data['objects'][c]['corr_t3'], ".3f")))
    lines += [*_table(("对象", "UTC 00 0.08%", "0.15%", "六时点中位 / 最差", "MDD", "换手", "极差", "配对净夏普差 [90% CI]", "|ρ| T3"), rows), ""]
    return lines


def _section_fast_fit(data: Mapping[str, Any]) -> list[str]:
    ff = data.get("fast_fit") or {}
    lines = ["## TRADING_FAST_FIT=1 运行时、计时门推算与 0 vs 1 逐位指纹", ""]
    rows = [(p.get("model"), p.get("path") or "—", _n(p.get("mode_b_seconds"), ".1f"), _n(p.get("mode_c_seconds"), ".1f"), p.get("verdict", "—"), _fmt(p.get("fold"), 0), _fmt(p.get("epochs"), 0), "已做" if p.get("pkl_compared") else "未做（带 tag 的重跑前只按汇总指纹判定）") for p in ff.get("parity", [])]
    lines += [*_table(("模型", "路径", "FAST_FIT=0 秒", "FAST_FIT=1 秒", "指纹", "折", "轮", "权重 / 挤空概率的字节比较"), rows), ""]
    tg = ff.get("timing_gate", {})
    if tg:
        fs = tg.get("fold_seconds") or {}
        lines += [f"- 计时门（{tg.get('config')}）：折 0 / 10 / 20 每 2 轮 {_fmt(fs.get('0'), 1)} / {_fmt(fs.get('10'), 1)} / {_fmt(fs.get('20'), 1)} 秒 → T_proj_6ph = {_fmt(tg.get('t_proj_6ph_hours'), 2)}h（上限 {tg.get('branch_a_max_hours')}h）→ {tg.get('branch')}；{tg.get('gpu_note')}。", ""]
    rt = ff.get("formal", {})
    if rt:
        def _hours(seconds: Any) -> str:
            return "—" if seconds is None else f"{seconds / 3600:.2f}h"
        lines += ["- 正式训练耗时（汇总里的 `elapsed`）：" + "；".join(f"`{k}` {_hours(v.get('elapsed_sec'))}（`--workers {v.get('workers')}`，训练项相位 {v.get('trade_phases')}）" for k, v in rt.items()) + "。", ""]
    return lines


def _section_track4(data: Mapping[str, Any]) -> list[str]:
    t = data["track4"]
    lines = ["## Track 4 · 条件 Q_v4", "", f"- 触发：{t['plan']['legs'] or '没有一轨过线 → 跳过 Q_v4'}；候选：{t['plan']['picked'] or '无'}；判定：**{t.get('verdict') or '待跑'}**。", ""]
    if t.get("promotion"):
        lines += [json.dumps(t["promotion"], ensure_ascii=False, indent=1), ""]
    return lines


__all__ = ["OBJECTS", "LABELS", "OUT_DIR", "STAGE", "TRANCHE_GATE_CELLS", "SELLOFF_GATE_CELLS", "ASYM_STANDALONE", "ASYM_BLEND", "ASYM_ELIGIBLE", "BLEND3_CELLS", "SMALL_CELLS", "R2_CELLS",
           "build_p32_report", "daily_of", "diff_yearly", "facts_of", "fills_of", "fills_path", "gate_asym32", "gate_blend3_32", "gate_selloff32", "gate_tranche32", "landed", "ledger_of",
           "load_summaries", "object_path", "q_v4_plan", "render_p32", "yearly_loyo"]
