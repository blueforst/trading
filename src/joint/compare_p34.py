"""【联合统一账户层 · 阶段三十四】横向对比与一页决策摘要（docs/PHASE34_REGISTER.md；docs/phase34_matrix.yaml）。

本模块先落 **Track 1**（千 U 执行破壁）的全部读入 / 核验 / 门禁；Track 2（第二代正交 AI）与 Track 3（离线模拟盘 v2）的读入与门禁在同一模块内按
阶段追加，正式报告由 :func:`build_p34_report` 一次生成。

* **Track 1A**：五个零重训格（:func:`src.indep_ai.cells.p34_cells` 的 ``exec`` 格）先过 :func:`compare_p32.verify_landed_cell`（完成标记 + 三件套 +
  明细 SHA-256，``require_details=True``），读入后按登记方案核验（:func:`registry_problems`：缺任一资金档 / 档案 / 费率档 / 组 / 时点即 ``ValueError``）；
  ``K_SC_EXEC34`` AI 五项逐项 PASS / FAIL（:func:`gate_exec_ai`）；主 / 次模式机械选定（:func:`primary_mode`）；基准格受限档与阶段三十三
  ``p33_ai_base_sc`` 逐位核对（:func:`base_identity_vs_phase33`）。
* **Track 1B**：八场纯永续联合矩阵 ``exec_matrix.json`` 的完整核验（:func:`exec_matrix_problems`：恰八场、日历、累计保守修正恒等式、守卫统计块与模式
  一致）与 ``K_SC_EXEC34`` 联合四项（:func:`gate_exec_joint`，对阶段三十三 ``filter_matrix.json`` 的 ``Q_v3_perp``）。
"""
from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import blend as bld
from src.indep_ai import cells as ce
from src.indep_ai import compare_p21 as c21
from src.indep_ai import compare_p23 as c23
from src.indep_ai import dataset as ds
from src.indep_ai import dsr
from src.indep_ai import eval_common as ec
from src.indep_ai import pipeline as ai
from src.joint import compare_p32 as cp32
from src.joint import compare_p33 as cp33

STAGE = "阶段三十四 15 小时旗舰实盘与架构双轨轮 · 千 U 执行破壁 × 第二代正交 AI × 离线模拟盘 v2 · 横向对比与一页决策摘要"
OUT_DIR = "reports/joint/phase34_smallcap_orth_paperv2"
MATRIX_YAML = "docs/phase34_matrix.yaml"
EXEC_MATRIX_PATH = f"{OUT_DIR}/exec_matrix.json"
FAST_FIT_PARITY_PATH = f"{OUT_DIR}/fast_fit_parity_p34.json"  # K34-5 的前置门禁记录（scripts/run_phase34_fast_fit_record.py）
P33_MATRIX_PATH = cp33.MATRIX_PATH
DEV_END = "2026-05-31"
GROUPS: tuple[str, ...] = cp33.GROUPS
HOURS: tuple[str, ...] = cp33.HOURS
WINDOWS: tuple[str, ...] = cp33.WINDOWS
WINDOW_OF: dict[str, str] = dict(cp33.WINDOW_OF)
AFFORD_SKIP, AFFORD_REALLOC = bt.AFFORD_SKIP, bt.AFFORD_REALLOC
MODE_SHORT = {AFFORD_SKIP: "skip", AFFORD_REALLOC: "realloc"}
EXEC_DIR, ORTH_DIR = ce.P34_EXEC_DIR, ce.P34_ORTH_DIR
EXEC_BASE = "p34_exec_base"
EXEC_MODES: dict[str, str] = {"p34_exec_skip_u": AFFORD_SKIP, "p34_exec_realloc_u": AFFORD_REALLOC}  # 主 / 次模式只在这两格里选
TIERS: tuple[str, ...] = ce.P34_TIERS  # ("0.0800%", "maker_002")
PROFILE, PROFILE_U10 = ce.P34_PROFILE, ce.P34_PROFILE_U10
P33_BASE = "p33_ai_base_sc"
JOINT_TIERS: tuple[tuple[str, str], ...] = cp33.TIERS  # 联合矩阵三档：0.08% Taker / 0.03% Maker / 0.02% VIP0 Maker
BOOT = dict(cp32.BOOT)


def load_matrix(root: Path) -> dict[str, Any]:
    """事前锁定的参数矩阵（docs/phase34_matrix.yaml）。"""
    return yaml.safe_load((root / MATRIX_YAML).read_text(encoding="utf-8"))


def run_id_of(window: str, capital: int, profile: str, mode: str) -> str:
    return f"t34_{window}_perp_k{capital}_{profile}_{MODE_SHORT[mode]}"


# --------------------------------------------------------------------------------------
# 读入与核验（fail-closed）
# --------------------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _median(values) -> float | None:
    return cp33._median(values)


def _finite(value: Any, what: str) -> float:
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{what} 的读数缺失或不是有限数（{value!r}），拒绝读数")
    return float(value)


def registry_requirements(cell_id: str) -> dict[str, Any]:
    """登记方案（:func:`src.indep_ai.cells.p34_find_cell`）：这一格**必须**落盘的 (资金档, 档案) 键、费率档、集成组与决策时点；守卫模式同样登记在案。"""
    cell = ce.p34_find_cell(cell_id)
    return {
        "cell_id": cell_id, "constrained": tuple(ce.Cell34.key(capital, profile) for capital, profile in cell.constrained),
        "capitals": {ce.Cell34.key(capital, profile): (capital, profile) for capital, profile in cell.constrained},
        "tiers": tuple(TIERS), "groups": GROUPS, "hours": HOURS if cell.phases else (), "affordability_mode": cell.affordability_mode,
    }


def registry_problems(cell_id: str, summary: Mapping[str, Any]) -> list[str]:
    """一格汇总相对登记方案的缺证清单：缺任一登记资金档 / 档案 / 费率档 / 集成组 / 时点 / 守卫统计，或多出未登记的资金档，都是问题。
    调用方拿到非空清单必须抛 :class:`ValueError`——严禁跳过缺失项继续算（阶段三十三二次返工 V2-P0-4 的教训）。"""
    need = registry_requirements(cell_id)
    problems: list[str] = []
    if str(summary.get("cell") or "") != cell_id:
        problems.append(f"{cell_id} 汇总的 cell 字段是 {summary.get('cell')!r}")
    if str(summary.get("stage") or "") != ce.P34_STAGE:
        problems.append(f"{cell_id} 汇总的 stage 字段是 {summary.get('stage')!r}")
    groups = summary.get("groups") or {}
    if not isinstance(groups, Mapping) or set(groups) != set(need["groups"]):
        problems.append(f"{cell_id} 的集成组 {sorted(groups) if isinstance(groups, Mapping) else type(groups).__name__} ≠ 登记 {sorted(need['groups'])}")
    for group in need["groups"]:
        block = groups.get(group) if isinstance(groups, Mapping) else None
        levels = (block or {}).get("levels") if isinstance(block, Mapping) else None
        absent = [tier for tier in need["tiers"] if not isinstance(levels, Mapping) or tier not in levels]
        if absent:
            problems.append(f"{cell_id} 组 {group} 缺登记费率档 {absent}")
        for tier in need["tiers"]:
            level = (levels or {}).get(tier) if isinstance(levels, Mapping) else None
            if isinstance(level, Mapping) and ((level.get("metrics") or {}).get("sharpe") is None or not cp33._daily_returns(level)):
                problems.append(f"{cell_id} 组 {group} 档 {tier} 缺夏普或日收益序列")
        if need["hours"]:
            phases = (block or {}).get("phases") if isinstance(block, Mapping) else None
            absent_hours = [hour for hour in need["hours"] if not isinstance(phases, Mapping) or not isinstance(phases.get(hour), Mapping)
                            or not isinstance((phases[hour] or {}).get("metrics"), Mapping) or (phases[hour]["metrics"] or {}).get("sharpe") is None]
            if absent_hours:
                problems.append(f"{cell_id} 组 {group} 缺登记决策时点 {absent_hours}（或该时点没有夏普）")
    caps = summary.get("constrained")
    caps = caps if isinstance(caps, Mapping) else {}
    missing_caps = [key for key in need["constrained"] if key not in caps]
    if missing_caps:
        problems.append(f"{cell_id} 缺登记资金档 {missing_caps}（登记方案 {list(need['constrained'])}）")
    extra_caps = sorted(set(caps) - set(need["constrained"]))
    if extra_caps:
        problems.append(f"{cell_id} 多出未登记的资金档 {extra_caps}")
    for key in need["constrained"]:
        part = caps.get(key) if isinstance(caps, Mapping) else None
        part_groups = (part or {}).get("groups") if isinstance(part, Mapping) else None
        if isinstance(part, Mapping) and part.get("affordability_mode") != need["affordability_mode"]:
            problems.append(f"{cell_id} 资金档 {key} 的守卫模式 {part.get('affordability_mode')!r} ≠ 登记 {need['affordability_mode']!r}")
        for group in need["groups"]:
            block = part_groups.get(group) if isinstance(part_groups, Mapping) else None
            levels = (block or {}).get("levels") if isinstance(block, Mapping) else None
            absent = [tier for tier in need["tiers"] if not isinstance(levels, Mapping) or tier not in levels]
            if absent:
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 缺登记费率档 {absent}")
            if not isinstance(block, Mapping) or not isinstance(block.get("execution"), Mapping):
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 缺离散执行的拒单统计（execution）")
            if not isinstance(block, Mapping) or not isinstance(block.get("residual_hours"), Mapping) or any(tier not in block["residual_hours"] for tier in need["tiers"]):
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 缺逐币残仓小时（residual_hours）")
            guard = (block or {}).get("affordability_guard") if isinstance(block, Mapping) else None
            if need["affordability_mode"] is None:
                if not isinstance(guard, Mapping) or any(guard.get(tier) is not None for tier in need["tiers"]):
                    problems.append(f"{cell_id} 资金档 {key} 组 {group} 守卫关闭却带了守卫统计块")
            elif not isinstance(guard, Mapping) or any(not isinstance(guard.get(tier), Mapping) or not isinstance(guard[tier].get("counts"), Mapping)
                                                       or guard[tier].get("mode") != need["affordability_mode"] for tier in need["tiers"]):
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 缺守卫统计块（affordability_guard）或模式与登记不符")
    return problems


def load_exec_cells(root: Path) -> dict[str, dict[str, Any]]:
    """读 Track 1A 五格：每一格先过 :func:`compare_p32.verify_landed_cell`（``require_details=True``），否则拒绝读取；读入后按登记方案核验。"""
    out: dict[str, dict[str, Any]] = {}
    for cell in ce.p34_cells():
        if cell.track != "exec":
            continue
        folder = cp32.verify_landed_cell(root, EXEC_DIR, cell.id, require_details=True)
        summary = _load_json(folder / "summary.json")
        problems = registry_problems(cell.id, summary)
        if problems:
            raise ValueError(f"{cell.id} 相对登记方案缺证，拒绝读取：" + "；".join(problems[:6]))
        for group in GROUPS:
            for tier in TIERS:
                dates = cp33._daily_dates(summary["groups"][group]["levels"][tier])
                problems = cp32.calendar_problems(dates, "full", f"{cell.id} 组 {group} 档 {tier}")
                if problems:
                    raise ValueError(f"{cell.id} 组 {group} 档 {tier} 日历核验失败：" + "；".join(problems[:3]))
        out[cell.id] = summary
    return out


# --------------------------------------------------------------------------------------
# Track 1A：读数、五项门禁、主 / 次模式
# --------------------------------------------------------------------------------------
def _med_cap(summary: Mapping[str, Any], key: str, tier: str, metric: str = "sharpe") -> float:
    """一个 (资金档, 档案) 三组读数的中位；任一组缺这一档 / 这一指标直接抛 :class:`ValueError`。"""
    values = []
    for g in GROUPS:
        value = (((summary["constrained"][key]["groups"].get(g) or {}).get("levels", {}).get(tier, {}) or {}).get("metrics", {}) or {}).get(metric)
        values.append(_finite(value, f"资金档 {key} 组 {g} 档 {tier} 的 {metric}"))
    return float(np.median(values))


def _rejected_share(summary: Mapping[str, Any], key: str, tier: str) -> float:
    values = []
    for g in GROUPS:
        value = ((summary["constrained"][key]["groups"].get(g) or {}).get("execution") or {}).get(tier, {})
        value = (value.get("rejected") or {}).get("share_of_requested") if isinstance(value, Mapping) else None
        values.append(_finite(value, f"资金档 {key} 组 {g} 档 {tier} 的被拒名义占比"))
    return float(np.median(values))


def _residual_hours(summary: Mapping[str, Any], key: str, tier: str) -> float:
    """逐币残仓小时之和（``by_symbol[*].residual_hours``）的三组中位。"""
    values = []
    for g in GROUPS:
        part = summary["constrained"][key]["groups"][g]
        value = (part.get("residual_hours") or {}).get(tier)
        if value is None:
            by_symbol = part["levels"][tier].get("by_symbol") or {}
            value = sum(int(item["residual_hours"]) for item in by_symbol.values())
        values.append(_finite(value, f"资金档 {key} 组 {g} 档 {tier} 的残仓小时"))
    return float(np.median(values))


def _btc_skips(summary: Mapping[str, Any], key: str, tier: str) -> float | None:
    """守卫在 BTC 上跳过 / 降级的笔数（三组中位）；守卫关闭或没有这一档时 ``None``。"""
    values = []
    for g in GROUPS:
        guard = ((summary["constrained"][key]["groups"].get(g) or {}).get("affordability_guard") or {}).get(tier)
        if not isinstance(guard, Mapping):
            return None
        part = (guard.get("by_symbol") or {}).get("BTC") or {}
        values.append(float(part.get("afford_stay", 0) + part.get("afford_exit", 0) + part.get("afford_stay_late", 0) + part.get("afford_exit_late", 0)))
    return float(np.median(values))


def _phases(summary: Mapping[str, Any]) -> dict[str, Any]:
    by_hour = {h: _median([_finite(summary["groups"][g]["phases"][h]["metrics"].get("sharpe"), f"组 {g} 时点 {h} 的夏普") for g in GROUPS]) for h in HOURS}
    hourly = [v for v in by_hour.values() if v is not None]
    return {"by_hour": by_hour, "median": _median(hourly), "min": min(hourly) if hourly else None}


def _daily_of_cap(summary: Mapping[str, Any], key: str, tier: str) -> dict[str, tuple[list[str], list[float]]]:
    return {g: (cp33._daily_dates(summary["constrained"][key]["groups"][g]["levels"][tier]), cp33._daily_returns(summary["constrained"][key]["groups"][g]["levels"][tier])) for g in GROUPS}


def exec_facts(summary: Mapping[str, Any], cell_id: str) -> dict[str, Any]:
    """一个执行格的全部判定读数（登记方案驱动；缺任何一项即抛）。"""
    problems = registry_problems(cell_id, summary)
    if problems:
        raise ValueError(f"{cell_id} 相对登记方案缺证，拒绝读数：" + "；".join(problems[:6]))
    need = registry_requirements(cell_id)
    out: dict[str, Any] = {"cell": cell_id, "affordability_mode": need["affordability_mode"], "constrained": {}}
    for key in need["constrained"]:
        block = {"sharpe": {tier: _med_cap(summary, key, tier) for tier in TIERS}, "mdd": {tier: _med_cap(summary, key, tier, "max_drawdown") for tier in TIERS},
                 "rejected_share": {tier: _rejected_share(summary, key, tier) for tier in TIERS}, "residual_hours": {tier: _residual_hours(summary, key, tier) for tier in TIERS},
                 "btc_skips": {tier: _btc_skips(summary, key, tier) for tier in TIERS}}
        guard = ((summary["constrained"][key]["groups"].get("g2") or {}).get("affordability_guard") or {}).get(TIERS[0])
        block["guard_counts_median"] = None if not isinstance(guard, Mapping) else {
            name: _median([summary["constrained"][key]["groups"][g]["affordability_guard"][TIERS[0]]["counts"].get(name, 0) for g in GROUPS])
            for name in bt.AFFORD_COUNT_KEYS
        }
        out["constrained"][key] = block
    out["sharpe_continuous"] = _median([_finite(summary["groups"][g]["levels"][TIERS[0]]["metrics"]["sharpe"], f"组 {g} 连续夏普") for g in GROUPS])
    out["six_phase"] = _phases(summary)
    out["turnover_annual_continuous"] = _median([_finite(summary["groups"][g]["levels"][TIERS[0]].get("turnover_annual"), f"组 {g} 连续换手") for g in GROUPS])
    return out


def _loyo(cand: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    return cp33.loyo_after_drop_best(cand, base)


def gate_exec_ai(candidate: Mapping[str, Any], base: Mapping[str, Any], *, cell_id: str, root: Path = REPO_ROOT) -> dict[str, Any]:
    """``K_SC_EXEC34`` 的 AI 独立格五项（docs/PHASE34_REGISTER.md 0.5；阈值取矩阵 ``gates.K_SC_EXEC34_AI``）：候选 vs ``p34_exec_base``，全部 5 项全过才算过线。
    候选与基准先各过登记核验，缺任一项直接抛 :class:`ValueError``；``$10k`` 恢复档只对登记了它的格判定（没登记的如实记 ``not_registered``、不记通过）。"""
    thresholds = load_matrix(root or REPO_ROOT)["track1_smallcap_exec"]["gates"]["K_SC_EXEC34_AI"]
    for what, summary, cid in (("候选", candidate, cell_id), ("基准", base, EXEC_BASE)):
        problems = registry_problems(cid, summary)
        if problems:
            raise ValueError(f"{what} {cid} 相对登记方案缺证，拒绝判定：" + "；".join(problems[:6]))
    k1, k2, k10 = ce.Cell34.key(1000, PROFILE), ce.Cell34.key(2000, PROFILE), ce.Cell34.key(10000, PROFILE)
    t08, mk = TIERS
    facts_c, facts_b = exec_facts(candidate, cell_id), exec_facts(base, EXEC_BASE)
    # ① $1k binance_usdm 0.08% 被拒名义占比 < 2.0% 且较基准下降 ≥ 75%
    rej_c, rej_b = facts_c["constrained"][k1]["rejected_share"][t08], facts_b["constrained"][k1]["rejected_share"][t08]
    drop = 1.0 - rej_c / rej_b if rej_b > 0.0 else (1.0 if rej_c == 0.0 else 0.0)
    c1 = {"name": f"$1k {PROFILE} 0.08% AI 腿被拒名义占比 < {thresholds['max_rejected_share_1k']:.1%} 且较基准下降 ≥ {thresholds['min_rejected_drop_ratio']:.0%}",
          "ok": rej_c < thresholds["max_rejected_share_1k"] and drop >= thresholds["min_rejected_drop_ratio"] - 1e-12,
          "value": rej_c, "reference": rej_b, "drop_ratio": drop, "threshold": thresholds["max_rejected_share_1k"], "drop_threshold": thresholds["min_rejected_drop_ratio"]}
    # ② $1k binance_usdm 0.08% 残仓小时较基准下降 ≥ 70%
    res_c, res_b = facts_c["constrained"][k1]["residual_hours"][t08], facts_b["constrained"][k1]["residual_hours"][t08]
    drop = 1.0 - res_c / res_b if res_b > 0.0 else (1.0 if res_c == 0.0 else 0.0)
    c2 = {"name": f"$1k {PROFILE} 0.08% 残仓小时较基准下降 ≥ {thresholds['min_residual_hours_drop_ratio']:.0%}",
          "ok": drop >= thresholds["min_residual_hours_drop_ratio"] - 1e-12, "value": res_c, "reference": res_b, "drop_ratio": drop, "drop_threshold": thresholds["min_residual_hours_drop_ratio"]}
    # ③ $1k / $2k × 0.08% / 0.02% Maker 四档中位净夏普均 ≥ base − 0.03，且 $1k 0.08% ≥ base
    tiers_ok = {f"{key.split('_')[0]} {tier}": {"cand": facts_c["constrained"][key]["sharpe"][tier], "base": facts_b["constrained"][key]["sharpe"][tier]}
                for key in (k1, k2) for tier in TIERS}
    all_within = all(part["cand"] >= part["base"] - thresholds["max_sharpe_loss_any_tier"] - 1e-12 for part in tiers_ok.values())
    d1 = facts_c["constrained"][k1]["sharpe"][t08] - facts_b["constrained"][k1]["sharpe"][t08]
    c3 = {"name": f"$1k / $2k × 0.08% / 0.02% Maker 四档中位净夏普均 ≥ base − {thresholds['max_sharpe_loss_any_tier']:.2f}，且 $1k 0.08% ≥ base",
          "ok": all_within and d1 >= thresholds["min_delta_sharpe_1k_08"] - 1e-12, "tiers": tiers_ok, "delta_1k_08": d1,
          "threshold": {"max_loss": thresholds["max_sharpe_loss_any_tier"], "min_delta_1k_08": thresholds["min_delta_sharpe_1k_08"]}}
    # ④ 连续 6 时点中位 ≥ 1.176、最差 ≥ 0.959（且 $10k 档 BTC 自动恢复成交：跳过笔数 = 0 或较 $1k 下降 ≥ 95%）
    six = facts_c["six_phase"]
    six_ok = six["median"] is not None and six["min"] is not None and six["median"] >= thresholds["six_phase_median_min"] and six["min"] >= thresholds["six_phase_worst_min"]
    btc_1k = facts_c["constrained"][k1]["btc_skips"][t08]
    if k10 in facts_c["constrained"]:
        btc_10k = facts_c["constrained"][k10]["btc_skips"][t08]
        btc_drop = 1.0 - btc_10k / btc_1k if (btc_1k or 0.0) > 0.0 else 1.0
        btc_ok = btc_10k == 0.0 or btc_drop >= thresholds["min_btc_recovery_10k_drop_ratio"] - 1e-12
        recovery = {"status": "registered", "btc_skips_1k": btc_1k, "btc_skips_10k": btc_10k, "drop_ratio": btc_drop, "ok": btc_ok}
    else:
        recovery = {"status": "not_registered", "btc_skips_1k": btc_1k, "btc_skips_10k": None, "drop_ratio": None, "ok": False}
    c4 = {"name": f"连续 6 时点中位 ≥ {thresholds['six_phase_median_min']}、最差 ≥ {thresholds['six_phase_worst_min']}（且 $10k 档 BTC 自动恢复成交：跳过笔数 = 0 或较 $1k 下降 ≥ {thresholds['min_btc_recovery_10k_drop_ratio']:.0%}）",
          "ok": bool(six_ok and recovery["ok"]), "six_phase": six, "btc_recovery": recovery,
          "threshold": {"median": thresholds["six_phase_median_min"], "worst": thresholds["six_phase_worst_min"], "btc_drop": thresholds["min_btc_recovery_10k_drop_ratio"]}}
    # ⑤ 剔除 Δ_year 最大单年后 $2k LOYO ΔSharpe ≥ −0.02 且 $1k LOYO ΔSharpe ≥ 0.0
    loyo_2k = _loyo(_daily_of_cap(candidate, k2, t08), _daily_of_cap(base, k2, t08))
    loyo_1k = _loyo(_daily_of_cap(candidate, k1, t08), _daily_of_cap(base, k1, t08))
    c5 = {"name": f"剔除 Δ_year 最大单年后 $2k LOYO ΔSharpe ≥ {thresholds['loyo_delta_2k_min']} 且 $1k LOYO ΔSharpe ≥ {thresholds['loyo_delta_1k_min']:.1f}",
          "ok": loyo_2k["loyo_delta"] >= thresholds["loyo_delta_2k_min"] - 1e-12 and loyo_1k["loyo_delta"] >= thresholds["loyo_delta_1k_min"] - 1e-12,
          "cap_2000": {"dropped_year": loyo_2k["dropped_year"], "loyo_delta": loyo_2k["loyo_delta"], "max_delta_year": loyo_2k["max_delta_year"]},
          "cap_1000": {"dropped_year": loyo_1k["dropped_year"], "loyo_delta": loyo_1k["loyo_delta"], "max_delta_year": loyo_1k["max_delta_year"]},
          "threshold": {"cap_2000": thresholds["loyo_delta_2k_min"], "cap_1000": thresholds["loyo_delta_1k_min"]}}
    checks = [c1, c2, c3, c4, c5]
    if len(checks) != 5:
        raise AssertionError(f"{cell_id} 的检查项 {len(checks)} ≠ 登记的 5")
    return {"cell": cell_id, "mode": facts_c["affordability_mode"], "checks": checks, "n_checks": 5, "expected_checks": 5,
            "n_passed": sum(bool(c["ok"]) for c in checks), "passed": all(bool(c["ok"]) for c in checks),
            "facts": {"candidate": facts_c, "base": facts_b}}


def primary_mode(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Track 1B 的主 / 次模式机械选定（矩阵 ``joint_matrix`` 注释）：两候选（``skip_unaffordable`` / ``skip_and_reallocate``）中恰一个过 ``K_SC_EXEC34`` AI 五项者为主模式；
    都过或都不过时取 ``$1k binance_usdm 0.08%`` 跨集成组中位净夏普高者；另一模式为次模式。五格未落盘（或核验失败）即抛错，拒绝选定。"""
    cells = load_exec_cells(root)
    base = cells[EXEC_BASE]
    gates = {cell_id: gate_exec_ai(cells[cell_id], base, cell_id=cell_id, root=root) for cell_id in EXEC_MODES}
    passed = [cell_id for cell_id, gate in gates.items() if gate["passed"]]
    if len(passed) == 1:
        primary = passed[0]
        rule = "恰一个候选过 K_SC_EXEC34 AI 五项"
    else:
        k1 = ce.Cell34.key(1000, PROFILE)
        sharpes = {cell_id: _med_cap(cells[cell_id], k1, TIERS[0]) for cell_id in EXEC_MODES}
        primary = max(sorted(sharpes), key=lambda cid: (sharpes[cid], -sorted(EXEC_MODES).index(cid)))
        rule = "两候选都过或都不过：取 $1k binance_usdm 0.08% 跨集成组中位净夏普高者（平手取 skip_unaffordable）"
    secondary = next(cell_id for cell_id in EXEC_MODES if cell_id != primary)
    return {"primary_mode": EXEC_MODES[primary], "secondary_mode": EXEC_MODES[secondary], "primary_cell": primary, "secondary_cell": secondary, "rule": rule,
            "n_passed": len(passed), "passed_cells": passed, "gates": {cell_id: {"passed": gate["passed"], "n_passed": gate["n_passed"]} for cell_id, gate in gates.items()}}


def base_identity_vs_phase33(root: Path = REPO_ROOT, cells: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """``p34_exec_base`` 受限档与阶段三十三 ``p33_ai_base_sc`` 逐位核对（K34-2 登记解释 2.3）：``$1k / $2k / $3k binance_usdm`` × 两档费率 × 三组
    的 ``metrics`` / ``pnl`` / ``turnover`` / 日收益序列与 ``execution`` 统计逐位相同；任何一处不同即抛 :class:`ValueError``。"""
    cells = load_exec_cells(root) if cells is None else cells
    mine = cells[EXEC_BASE]
    folder = cp32.verify_landed_cell(root, ce.P33_T2A_DIR, P33_BASE, require_details=True)
    theirs = _load_json(folder / "summary.json")
    compared, max_abs = 0, 0.0

    def walk(a: Any, b: Any, path: str) -> None:
        nonlocal compared, max_abs
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in a:
                if key not in b:
                    raise ValueError(f"{EXEC_BASE} 多出键 {path}.{key}")
                walk(a[key], b[key], f"{path}.{key}")
            extra = set(b) - set(a)
            if extra - {"by_symbol", "affordability_guard", "residual_hours"} and not path.endswith("levels"):
                raise ValueError(f"{P33_BASE} 多出键 {path}.{sorted(extra)}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                raise ValueError(f"{path} 长度 {len(a)} ≠ {len(b)}")
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            compared += 1
            if a != b:
                max_abs = max(max_abs, abs(float(a) - float(b)))
                raise ValueError(f"{path} 不同：{a!r} 对 {b!r}")
        elif a != b:
            raise ValueError(f"{path} 不同：{a!r} 对 {b!r}")

    for capital in (1000, 2000, 3000):
        mine_block, theirs_block = mine["constrained"][ce.Cell34.key(capital, PROFILE)]["groups"], theirs["constrained"][str(capital)]["groups"]
        for group in GROUPS:
            for tier in TIERS:  # 阶段三十三基准格另带 0.15% Taker 与 0.03% Maker 两档；这里只核对本阶段登记的两档（K34-2 登记解释 2.3）
                a, b = mine_block[group]["levels"][tier], theirs_block[group]["levels"][tier]
                walk({k: v for k, v in a.items() if k != "by_symbol"}, {k: v for k, v in b.items() if k != "by_symbol"}, f"{capital}.{group}.levels.{tier}")
            walk({tier: mine_block[group]["execution"][tier] for tier in TIERS}, {tier: theirs_block[group]["execution"][tier] for tier in TIERS}, f"{capital}.{group}.execution")
    return {"compared_values": compared, "max_abs_diff": max_abs, "capitals": [1000, 2000, 3000], "tiers": list(TIERS), "identical": True}


# --------------------------------------------------------------------------------------
# Track 1B：八场联合矩阵的核验与四项门禁
# --------------------------------------------------------------------------------------
def expected_runs(root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """登记的八场：主模式 × primary_grid（6）+ 次模式 × secondary_grid（2）。"""
    picked = primary_mode(root)
    grid = load_matrix(root)["track1_smallcap_exec"]["joint_matrix"]
    out = []
    for mode, key, role in ((picked["primary_mode"], "primary_grid", "primary"), (picked["secondary_mode"], "secondary_grid", "secondary")):
        for item in grid[key]:
            out.append({"id": run_id_of(item["window"], int(item["capital"]), item["profile"], mode), "window": item["window"], "capital": int(item["capital"]),
                        "profile": item["profile"], "mode": mode, "role": role})
    return out


def exec_matrix_problems(matrix: Mapping[str, Any], root: Path = REPO_ROOT) -> list[str]:
    """八场矩阵的完整核验：场次集合与登记逐项相同（含 ``mode`` / ``role`` / ``capital`` / ``profile`` / ``window``）、``right_boundary ≤ DEV_END``、
    每场每档日收益与登记日历逐日相同、纯永续 ``carry_pnl == 0``、累计保守修正恒等式 ``≤ 1e-9``、守卫统计块的模式与场次一致、矩阵头部的主 / 次模式
    与机械选定一致。返回问题描述（空 = 通过）。"""
    expected = {item["id"]: item for item in expected_runs(root)}
    runs = matrix.get("runs") or {}
    problems: list[str] = []
    if set(runs) != set(expected):
        problems.append(f"exec_matrix.json 的场次集合不符（{len(runs)} 场；缺 {sorted(set(expected) - set(runs))}、多 {sorted(set(runs) - set(expected))}）")
    picked = primary_mode(root)
    if matrix.get("primary_mode") != picked["primary_mode"] or matrix.get("secondary_mode") != picked["secondary_mode"]:
        problems.append(f"矩阵头部 primary_mode / secondary_mode = {matrix.get('primary_mode')!r} / {matrix.get('secondary_mode')!r}，与机械选定 {picked['primary_mode']!r} / {picked['secondary_mode']!r} 不同")
    for rid in sorted(set(runs) & set(expected)):
        rec, want = runs[rid], expected[rid]
        for key in ("window", "capital", "profile", "mode", "role"):
            if rec.get(key) != want[key]:
                problems.append(f"{rid} 的 {key}={rec.get(key)!r}，与登记 {want[key]!r} 不同（记录被互换或改写）")
        if str(rec.get("id")) != rid or str(rec.get("strategy")) != "perp" or rec.get("carry_enabled") is not False:
            problems.append(f"{rid} 的 id / strategy / carry_enabled 字段不符（纯永续必须 strategy=perp、carry_enabled=false）")
        if str(rec.get("right_boundary", "")) > DEV_END:
            problems.append(f"{rid} 的 right_boundary={rec.get('right_boundary')} > {DEV_END}")
        try:
            for group in GROUPS:
                for tier, _ in JOINT_TIERS:
                    block = cp33._tier_block(rec, tier, group)
                    dates, returns = cp33._daily_dates(block), cp33._daily_returns(block)
                    problems.extend(cp32.calendar_problems(dates, WINDOW_OF[want["window"]], f"{rid} 组 {group} 档 {tier}"))
                    if len(returns) != len(dates) or not all(math.isfinite(v) for v in returns):
                        problems.append(f"{rid} 组 {group} 档 {tier} 的日收益与日期长度不符或含非有限值")
                    if float(cp33._metric(block, "carry_pnl") or 0.0) != 0.0:
                        problems.append(f"{rid} 组 {group} 档 {tier} 的 carry_pnl 不为 0（纯永续档）")
                    audit = block.get("filter_audit")
                    corrected = (audit or {}).get("conservative_equity") if isinstance(audit, Mapping) else None
                    if not isinstance(corrected, Mapping) or corrected.get("identity_error") is None or float(corrected["identity_error"]) > 1e-9 \
                            or abs(float(corrected.get("removed_cumulative_end")) - float(corrected.get("removed_net_pnl"))) > 1e-9:
                        problems.append(f"{rid} 组 {group} 档 {tier} 的累计保守修正缺失或恒等式误差 > 1e-9")
                    guard = (block.get("ai_execution") or {}).get("affordability_guard")
                    if not isinstance(guard, Mapping) or guard.get("mode") != want["mode"] or not isinstance(guard.get("counts"), Mapping):
                        problems.append(f"{rid} 组 {group} 档 {tier} 缺守卫统计块或模式与场次不符（期望 {want['mode']}）")
        except (KeyError, TypeError) as exc:
            problems.append(f"{rid} 缺键 {exc}")
    return problems


def load_exec_matrix(root: Path = REPO_ROOT) -> dict[str, Any]:
    path = root / EXEC_MATRIX_PATH
    if not path.is_file():
        raise ValueError(f"exec_matrix.json 不在：{path.as_posix()}")
    matrix = _load_json(path)
    problems = exec_matrix_problems(matrix, root)
    if problems:
        raise ValueError("exec_matrix.json 核验失败：" + "；".join(problems[:8]))
    return matrix


def _ai_residual_hours(rec: Mapping[str, Any], tier: str) -> float | None:
    """AI 腿逐币残仓小时之和（``filter_audit.ai.total.residual_hours``）的三组中位——与阶段三十三对比报告同一读法。"""
    return cp33._median([(((cp33._tier_block(rec, tier, g).get("filter_audit") or {}).get("ai") or {}).get("total") or {}).get("residual_hours") for g in GROUPS])


def gate_exec_joint(matrix: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """``K_SC_EXEC34`` 的联合四项（阈值取矩阵 ``gates.K_SC_EXEC34_JOINT``）：主模式 ``Q_v3_perp`` + 执行守卫 对 阶段三十三 ``Q_v3_perp``
    （``filter_matrix.json`` 的 ``t1b_<窗>_perp_k<资金>_<档案>``）。读数一律跨集成组中位；缺任一项直接抛 :class:`ValueError``。"""
    thresholds = load_matrix(root)["track1_smallcap_exec"]["gates"]["K_SC_EXEC34_JOINT"]
    p33 = _load_json(root / P33_MATRIX_PATH)
    problems = cp33._matrix_problems(p33)
    if problems:
        raise ValueError("阶段三十三 filter_matrix.json 核验失败：" + "；".join(problems[:6]))
    runs = matrix["runs"]

    def mine(window: str, capital: int, profile: str = PROFILE) -> Mapping[str, Any] | None:
        rid = run_id_of(window, capital, profile, str(matrix["primary_mode"]))
        return runs.get(rid)

    def theirs(window: str, capital: int, profile: str = PROFILE) -> Mapping[str, Any]:
        return p33["runs"][cp33.run_id_of(window, "perp", capital, profile)]

    def med(rec: Mapping[str, Any], tier: str, key: str) -> float:
        return float(np.median([_finite(cp33._metric(cp33._tier_block(rec, tier, g), key), f"组 {g} 档 {tier} 的 {key}") for g in GROUPS]))

    checks: list[dict[str, Any]] = []
    # ① 近期与 5Y $1k binance_usdm 0.08% AI 腿被拒名义占比均 < 3.0%
    items = {}
    for window in WINDOWS:
        rec = mine(window, 1000)
        if rec is None:
            raise ValueError(f"矩阵缺 {window} $1k {PROFILE} 主模式场次")
        items[window] = {"rejected_share": cp33._ai_rejected_share(rec, "0.0800%"), "reference": cp33._ai_rejected_share(theirs(window, 1000), "0.0800%")}
    checks.append({"name": f"近期与 5Y $1k {PROFILE} 0.08% AI 腿被拒名义占比均 < {thresholds['max_rejected_share_1k']:.1%}",
                   "ok": all(part["rejected_share"] is not None and part["rejected_share"] < thresholds["max_rejected_share_1k"] for part in items.values()),
                   "items": items, "threshold": thresholds["max_rejected_share_1k"]})
    # ② 近期与 5Y $1k binance_usdm 0.08% AI 残仓小时较阶段三十三 Q_v3_perp 均下降 ≥ 70%
    items = {}
    for window in WINDOWS:
        res, ref = _ai_residual_hours(mine(window, 1000), "0.0800%"), _ai_residual_hours(theirs(window, 1000), "0.0800%")
        drop = None if res is None or not ref else 1.0 - res / ref
        items[window] = {"residual_hours": res, "reference": ref, "drop_ratio": drop}
    checks.append({"name": f"近期与 5Y $1k {PROFILE} 0.08% AI 残仓小时较 Phase 33 Q_v3_perp 均下降 ≥ {thresholds['min_residual_hours_drop_ratio']:.0%}",
                   "ok": all(part["drop_ratio"] is not None and part["drop_ratio"] >= thresholds["min_residual_hours_drop_ratio"] - 1e-12 for part in items.values()),
                   "items": items, "drop_threshold": thresholds["min_residual_hours_drop_ratio"]})
    # ③ 双窗 $1k / $2k × 0.08% / 0.02% VIP0 净夏普均 ≥ Q_v3_perp − 0.02
    items = {}
    for window in WINDOWS:
        for capital in (1000, 2000):
            rec = mine(window, capital)
            if rec is None:
                raise ValueError(f"矩阵缺 {window} ${capital}k {PROFILE} 主模式场次")
            for tier, _ in (("0.0800%", "0.08% Taker"), ("vip0", "0.02% VIP0 Maker")):
                a, b = med(rec, tier, "sharpe"), med(theirs(window, capital), tier, "sharpe")
                items[f"{window} {capital} {tier}"] = {"cand": a, "reference": b, "delta": a - b}
    checks.append({"name": f"双窗 $1k / $2k × 0.08% / 0.02% VIP0 净夏普均 ≥ Q_v3_perp − {thresholds['max_sharpe_loss_vs_p33_perp']:.2f}",
                   "ok": all(part["delta"] >= -thresholds["max_sharpe_loss_vs_p33_perp"] - 1e-12 for part in items.values()), "items": items,
                   "threshold": thresholds["max_sharpe_loss_vs_p33_perp"]})
    # ④ 保证金率 ≥ 40%、降杠杆 ≤ 3、MDD（近期 ≥ −0.125、5Y ≥ −0.135）全部保持过线；累计修正 conservative_equity 恒等式误差 ≤ 1e-9
    items = {}
    for window in WINDOWS:
        for capital in (1000, 2000):
            rec = mine(window, capital)
            for tier, _ in JOINT_TIERS:
                floor = thresholds["mdd_recent_min"] if window == "recent" else thresholds["mdd_5y_min"]
                margin = cp33._median([cp33._metric(cp33._tier_block(rec, tier, g), "min_margin_ratio") for g in GROUPS])
                deleverage = cp33._median([cp33._deleverage(cp33._tier_block(rec, tier, g)) for g in GROUPS])
                mdd = med(rec, tier, "max_drawdown")
                identity = max(float(cp33._metric(cp33._tier_block(rec, tier, g), "filter_audit").get("conservative_equity", {}).get("identity_error", 1.0)) for g in GROUPS)
                items[f"{window} {capital} {tier}"] = {"min_margin_ratio": margin, "deleverage": deleverage, "mdd": mdd, "mdd_floor": floor, "identity_error": identity,
                                                        "ok": margin is not None and margin >= thresholds["min_margin_ratio"] and deleverage is not None and deleverage <= thresholds["deleverage_max"]
                                                        and mdd >= floor and identity <= thresholds["conservative_identity_tol"]}
    checks.append({"name": "保证金率 ≥ 40%、降杠杆 ≤ 3、MDD（近期 ≥ −0.125、5Y ≥ −0.135）全部保持过线，累计修正 conservative_equity 恒等式误差 ≤ 1e-9",
                   "ok": all(part["ok"] for part in items.values()), "items": items, "threshold": {k: thresholds[k] for k in ("min_margin_ratio", "deleverage_max", "mdd_recent_min", "mdd_5y_min", "conservative_identity_tol")}})
    if len(checks) != 4:
        raise AssertionError(f"联合检查项 {len(checks)} ≠ 登记的 4")
    return {"checks": checks, "n_checks": 4, "expected_checks": 4, "n_passed": sum(bool(c["ok"]) for c in checks), "passed": all(bool(c["ok"]) for c in checks),
            "primary_mode": matrix["primary_mode"], "secondary_mode": matrix["secondary_mode"]}


# --------------------------------------------------------------------------------------
# Track 2：五场训练、四个融合格、物理体检与三门门槛（口径 K34-3 ~ K34-5 / K34-8；登记解释 5.1 ~ 5.3 / 8.1）
# --------------------------------------------------------------------------------------
TRAINING_RUNS: tuple[str, ...] = ("p34_lgbm_36d_res", "p34_lgbm_28d_vorth", "p34_lgbm_36d_vorth", "p34_mlp_36d_res", "p34_mlp_36d_vorth")
BASE_LGBM, BASE_MLP, BASE_BLEND = "p23_lgbm_base_v2", "p23_mlp_base_v2", "p23_blend_base_v2_r1"
# 融合格除了五场训练场，还可以把阶段二十三已入库的融合格 BL_28_R1（p23_blend_base_v2_r1，矩阵 derived_blend_cells 的 0.70 一侧）当预测来源：
# 它不是训练场（不进 TRAINING_RUNS、不做训练登记核验），只登记它落盘的组级预测 SHA-256，供 orth_cell_problems 对账
BLEND_SOURCES: tuple[str, ...] = (BASE_BLEND,)
PREDICTION_SOURCES: tuple[str, ...] = (*TRAINING_RUNS, *BLEND_SOURCES)
REGIME_D_ID, REGIME_A_ID = "p23_blend_best_regime_d", "p23_blend_best_regime_a"
REGIME_D_FOLDER = ce.P23_RUNS_DIR
REGIME_D = "REGIME_D"  # 对象代号：预测来源 = BL_28_R1（p23_blend_base_v2_r1），规则 = R0_DEF + D 0.50
LGBM_CODE, MLP_CODE = "LGBM", "MLP"  # 对象代号：基线训练场 p23_lgbm_base_v2 / p23_mlp_base_v2（偏秩相关的两个控制变量）
BASE_TAG, STRESS_TAG, MAKER_TAG = "0.0800%", "0.1500%", "maker_002"
ORTH_CONT_TIERS: tuple[str, ...] = ce.P34_ORTH_CONT_TIERS
RUN_TIERS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
INT_HOURS: tuple[int, ...] = bt.PHASE_HOURS
VOL_IDX = ds.TABLE_FEATURES.index("vol_168h")
POOL_UNTIL = "阶段三十四"
DSR_N_EFF_MARK = 3.11  # 登记解释 5.2：试验池 N_eff 是否突破 3.11（只描述）
EARLY_END = "2023-11-30"
FAST_FIT_REQUIRED_VERDICT = "ALL IDENTICAL"
T2C_MATRIX_PATH = f"{OUT_DIR}/track2c_matrix.json"
T2C_RUN_PREFIX = "t34c_"
P34_BASE_COMMIT = "ff2ddf2"  # 分支起点（Phase 33 合入 main 的合并提交）：src/paper/ 相对它 0 字节变动
PAPER_GATE_CONFIGS: tuple[str, ...] = ("q_v3_perp_k1000", "q_v3_k2000")  # Track 3 两份离线模板（入口脚本现场核验 K_PAPER_V2_34 时消费）
BRANCH_TEXT = {"A": "分支 A（36d 直接升级线）", "B_standalone": "分支 B 机制体检（波动率正交腿）", "B_overlay": "分支 B 叠加准入（70 / 30）", "diagnostic": "只读诊断（不判定）"}


def track2_spec(root: Path) -> dict[str, Any]:
    return load_matrix(root)["track2_orth_arch"]


def training_specs(root: Path) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in track2_spec(root)["training_runs"]["runs"]}


def training_run_problems(root: Path, run_id: str) -> list[str]:
    """一场训练相对矩阵登记的缺证清单：汇总与配置快照在；运行名 / 阶段 / 标签 / 模型族 / 输入宽度 / 参数量 / 21 折 / 开发窗右端逐项相同；
    三组 × 五档 + 六时点齐全且每档日收益与开发日历逐日相同；快照里的开关 / 标签 / 种子 / 集成组与登记相同；三份组级预测在。"""
    spec, training = training_specs(root), track2_spec(root)["training_runs"]
    if run_id not in spec:
        return [f"{run_id} 不在矩阵登记的训练场里"]
    want = spec[run_id]
    folder = root / "reports" / "indep_ai" / run_id
    path, snap_path = folder / "summary.json", folder / "config_snapshot.yaml"
    if not path.is_file():
        return [f"{run_id} 的 summary.json 不在"]
    problems: list[str] = [] if snap_path.is_file() else [f"{run_id} 的 config_snapshot.yaml 不在"]
    summary = _load_json(path)
    model = summary.get("model") or {}
    if summary.get("run_id") != run_id:
        problems.append(f"{run_id} 汇总 run_id={summary.get('run_id')!r}")
    if summary.get("stage") != ce.P34_STAGE:
        problems.append(f"{run_id} 汇总 stage={summary.get('stage')!r} ≠ {ce.P34_STAGE!r}")
    if summary.get("label_mode") != want["label_mode"]:
        problems.append(f"{run_id} 汇总 label_mode={summary.get('label_mode')!r} ≠ 登记 {want['label_mode']!r}")
    if model.get("kind") != want["kind"] or model.get("n_features") != int(want["expected_in_features"]):
        problems.append(f"{run_id} 的模型 {model.get('kind')!r} / 输入宽度 {model.get('n_features')!r} ≠ 登记 {want['kind']} / {want['expected_in_features']}")
    if want.get("expected_params") is not None and model.get("n_params") != int(want["expected_params"]):
        problems.append(f"{run_id} 的参数量 {model.get('n_params')!r} ≠ 登记 {want['expected_params']}")
    window = summary.get("window") or {}
    if str(window.get("oos_start", ""))[:10] != "2021-03-01" or str(window.get("oos_end", ""))[:10] != DEV_END:
        problems.append(f"{run_id} 的验证窗 {window.get('oos_start')} ~ {window.get('oos_end')} 不是 2021-03-01 ~ {DEV_END}")
    if str(window.get("panel_end", DEV_END))[:10] > DEV_END:
        problems.append(f"{run_id} 的面板右端 {window.get('panel_end')} 越出开发窗")
    if int(window.get("n_folds") or 0) != 21 or len(summary.get("folds") or []) != 21:
        problems.append(f"{run_id} 的折数 {window.get('n_folds')} / {len(summary.get('folds') or [])} ≠ 21")
    runs = summary.get("runs") or {}
    if set(runs) != set(GROUPS):
        problems.append(f"{run_id} 的集成组 {sorted(runs)} ≠ {sorted(GROUPS)}")
    for group in sorted(set(runs) & set(GROUPS)):
        levels = runs[group].get("levels") or {}
        absent = [tier for tier in RUN_TIERS if tier not in levels]
        if absent:
            problems.append(f"{run_id} 组 {group} 缺费率档 {absent}")
        if set(runs[group].get("phases") or {}) != set(HOURS):
            problems.append(f"{run_id} 组 {group} 的六时点不齐")
        for tier in RUN_TIERS:
            if tier in levels:
                problems.extend(cp32.calendar_problems(cp33._daily_dates(levels[tier]), "full", f"{run_id} 组 {group} 档 {tier}"))
    for group in GROUPS:
        if not (root / ce.LOCAL_ROOT / run_id / f"predictions_{group}.parquet").is_file():
            problems.append(f"{run_id} 组 {group} 的组级预测 predictions_{group}.parquet 不在")
    if snap_path.is_file():
        resolved = (yaml.safe_load(snap_path.read_text(encoding="utf-8")) or {}).get("resolved") or {}
        window_cfg, data_cfg, model_cfg, run_cfg = (resolved.get(key) or {} for key in ("window", "data", "model", "run"))
        if bool(window_cfg.get("xsec_struct_features", False)) is not bool(want["xsec_struct_features"]):
            problems.append(f"{run_id} 快照 window.xsec_struct_features={window_cfg.get('xsec_struct_features')!r} ≠ 登记 {want['xsec_struct_features']!r}")
        if window_cfg.get("label_mode") != want["label_mode"]:
            problems.append(f"{run_id} 快照 window.label_mode={window_cfg.get('label_mode')!r} ≠ 登记 {want['label_mode']!r}")
        if model_cfg.get("kind") != want["kind"]:
            problems.append(f"{run_id} 快照 model.kind={model_cfg.get('kind')!r} ≠ 登记 {want['kind']!r}")
        if (want.get("aux_panel_dir") or None) != (data_cfg.get("aux_panel_dir") or None):
            problems.append(f"{run_id} 快照 data.aux_panel_dir={data_cfg.get('aux_panel_dir')!r} ≠ 登记 {want.get('aux_panel_dir')!r}")
        if str(data_cfg.get("end", ""))[:10] > DEV_END:
            problems.append(f"{run_id} 快照 data.end={data_cfg.get('end')!r} 越出开发窗")
        if [int(seed) for seed in run_cfg.get("seeds") or []] != [int(seed) for seed in training["seeds"]]:
            problems.append(f"{run_id} 快照的种子 {run_cfg.get('seeds')} ≠ 登记 {training['seeds']}")
        if [[int(seed) for seed in group] for group in run_cfg.get("ensemble_groups") or []] != [[int(seed) for seed in group] for group in training["ensemble_groups"]]:
            problems.append(f"{run_id} 快照的集成组 {run_cfg.get('ensemble_groups')} ≠ 登记 {training['ensemble_groups']}")
    return problems


def load_training_runs(root: Path) -> dict[str, dict[str, Any]]:
    """五场训练的汇总 + 组级预测与配置快照的 SHA-256（任何一场相对登记缺证即拒绝读取全部）；另登记 :data:`BLEND_SOURCES` 的组级预测 SHA-256
    （只有预测哈希，没有 ``summary`` ——它们是已入库的融合格，不是训练场）。"""
    out: dict[str, dict[str, Any]] = {}
    for run_id in TRAINING_RUNS:
        problems = training_run_problems(root, run_id)
        if problems:
            raise ValueError(f"{run_id} 相对矩阵登记缺证，拒绝读取：" + "；".join(problems[:6]))
        folder = root / "reports" / "indep_ai" / run_id
        out[run_id] = {"summary": _load_json(folder / "summary.json"), "config_sha256": cp33._sha256(folder / "config_snapshot.yaml"),
                       "predictions_sha256": {group: cp33._sha256(root / ce.LOCAL_ROOT / run_id / f"predictions_{group}.parquet") for group in GROUPS}}
    for run_id in BLEND_SOURCES:
        out[run_id] = {"predictions_sha256": {group: cp33._sha256(root / ce.LOCAL_ROOT / run_id / f"predictions_{group}.parquet") for group in GROUPS}}
    return out


def orth_cell_problems(cell_id: str, summary: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]] | None = None) -> list[str]:
    """一个融合格相对登记方案的缺证清单：格名 / 阶段 / 融合来源与权重 / 判定分支逐项相同；规则 = REGIME_D（defensive + D 0.50 + 统一 P0 基线）、守卫关闭；
    连续费率档（两档 + 0.15% 压力档）× 三组 + 六时点 + 融合统计齐全，受限资金档（$1k / $2k binance_usdm × 两档）× 三组齐全且守卫块为空；
    登记的融合来源预测 SHA-256 与训练场落盘文件相同（给了 ``runs`` 时）。"""
    cell = ce.p34_find_cell(cell_id)
    problems: list[str] = []
    if cell.track != "orth":
        return [f"{cell_id} 不是 Track 2 的融合格"]
    if summary.get("cell") != cell_id or summary.get("stage") != ce.P34_STAGE or summary.get("track") != "orth":
        problems.append(f"{cell_id} 汇总的 cell / stage / track 字段不符（{summary.get('cell')!r} / {summary.get('stage')!r} / {summary.get('track')!r}）")
    sources = [{"run": run, "weight": float(weight)} for run, weight in cell.sources]
    if [{"run": str(item.get("run")), "weight": float(item.get("weight"))} for item in summary.get("sources") or []] != sources:
        problems.append(f"{cell_id} 的融合来源 {summary.get('sources')} ≠ 登记 {sources}")
    if summary.get("gate_branch") != cell.gate_branch:
        problems.append(f"{cell_id} 的判定分支 {summary.get('gate_branch')!r} ≠ 登记 {cell.gate_branch!r}")
    cost, rules, path = summary.get("cost") or {}, summary.get("rules") or {}, summary.get("path_switch") or {}
    if list(cost.get("levels") or []) != list(ORTH_CONT_TIERS) or list(cost.get("constrained_levels") or []) != list(TIERS):
        problems.append(f"{cell_id} 的费率档 {cost.get('levels')} / 受限费率档 {cost.get('constrained_levels')} ≠ 登记 {list(ORTH_CONT_TIERS)} / {list(TIERS)}")
    if rules.get("regime_scale_mode") != "defensive" or not math.isclose(float(rules.get("resize_fraction") or 0.0), 0.5, abs_tol=1e-12) \
            or not all(rules.get(key) is True for key in ("deadband_post_scale", "order_risk_review", "order_review_conservative")):
        problems.append(f"{cell_id} 的规则不是 REGIME_D（defensive + D 0.50 + 统一 P0 基线）")
    if path.get("affordability_mode") is not None or int(path.get("exclude_top_adv_k") or 0) != 0 or path.get("open_fraction") is not None:
        problems.append(f"{cell_id} 的路径开关带了未登记的守卫 / 剔除 / 慢入快出（{path}）")
    window = summary.get("window") or {}
    if str(window.get("start", ""))[:10] != "2021-03-01" or str(window.get("end", ""))[:10] != DEV_END or int(window.get("n_days") or 0) != 1918 or int(window.get("n_folds") or 0) != 21:
        problems.append(f"{cell_id} 的窗口 {window.get('start')} ~ {window.get('end')} / {window.get('n_days')} 天 / {window.get('n_folds')} 折不是开发验证窗")
    groups = summary.get("groups") or {}
    if set(groups) != set(GROUPS):
        problems.append(f"{cell_id} 的集成组 {sorted(groups)} ≠ {sorted(GROUPS)}")
    for group in sorted(set(groups) & set(GROUPS)):
        block = groups[group]
        levels = block.get("levels") or {}
        absent = [tier for tier in ORTH_CONT_TIERS if tier not in levels]
        if absent:
            problems.append(f"{cell_id} 组 {group} 缺连续费率档 {absent}")
        for tier in ORTH_CONT_TIERS:
            level = levels.get(tier) or {}
            if (level.get("metrics") or {}).get("sharpe") is None or level.get("turnover_annual") is None:
                problems.append(f"{cell_id} 组 {group} 档 {tier} 缺夏普或年化换手")
            if tier in (BASE_TAG, STRESS_TAG) and not cp33._daily_returns(level):
                problems.append(f"{cell_id} 组 {group} 档 {tier} 缺日收益序列")
        phases = block.get("phases") or {}
        if set(phases) != set(HOURS) or any((phases[h].get("metrics") or {}).get("sharpe") is None for h in HOURS):
            problems.append(f"{cell_id} 组 {group} 的六时点不齐或缺夏普")
        if not isinstance(block.get("blend"), Mapping) or block.get("rank_ic") is None:
            problems.append(f"{cell_id} 组 {group} 缺融合统计或 RankIC")
    caps = summary.get("constrained") or {}
    want_caps = {ce.Cell34.key(capital, profile) for capital, profile in cell.constrained}
    if set(caps) != want_caps:
        problems.append(f"{cell_id} 的受限资金档 {sorted(caps)} ≠ 登记 {sorted(want_caps)}")
    for key in sorted(set(caps) & want_caps):
        part = caps[key]
        if part.get("affordability_mode") is not None:
            problems.append(f"{cell_id} 资金档 {key} 的守卫 {part.get('affordability_mode')!r} 不是登记的关闭")
        for group in GROUPS:
            gb = (part.get("groups") or {}).get(group) or {}
            levels = gb.get("levels") or {}
            absent = [tier for tier in TIERS if tier not in levels or (levels[tier].get("metrics") or {}).get("sharpe") is None]
            if absent or set(gb.get("execution") or {}) != set(TIERS) or set(gb.get("residual_hours") or {}) != set(TIERS):
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 的受限档 / 离散统计 / 残仓小时不齐（缺 {absent}）")
            guard = gb.get("affordability_guard") or {}
            if set(guard) != set(TIERS) or any(guard.get(tier) is not None for tier in TIERS):
                problems.append(f"{cell_id} 资金档 {key} 组 {group} 守卫关闭却带了守卫统计块（或块不齐）")
    if runs is not None:
        # sources_sha256 的键是预测来源目录的绝对 POSIX 路径（P32Worlds.source_sha；并行检查点带 ^alt 后缀）：按目录名 = 运行名对上
        recorded = {str(key)[:-4] if str(key).endswith("^alt") else str(key).rsplit("/", 1)[-1]: value for key, value in (summary.get("sources_sha256") or {}).items() if isinstance(value, Mapping)}
        for run, _ in cell.sources:
            for group in GROUPS:
                if (recorded.get(run) or {}).get(group) != runs[run]["predictions_sha256"][group]:
                    problems.append(f"{cell_id} 登记的来源 {run} 组 {group} 预测 SHA-256 与训练场落盘文件不同")
    return problems


def load_orth_cells(root: Path, runs: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """四个融合格：每一格先过 :func:`compare_p32.verify_landed_cell`（``require_details=True``），读入后按登记方案核验（含来源预测哈希）与开发日历。"""
    runs = load_training_runs(root) if runs is None else runs
    out: dict[str, dict[str, Any]] = {}
    for cell in ce.p34_cells():
        if cell.track != "orth":
            continue
        folder = cp32.verify_landed_cell(root, ORTH_DIR, cell.id, require_details=True)
        summary = _load_json(folder / "summary.json")
        problems = orth_cell_problems(cell.id, summary, runs)
        for group in GROUPS:
            for tier in (BASE_TAG, STRESS_TAG):
                problems += cp32.calendar_problems(cp33._daily_dates(summary["groups"][group]["levels"][tier]), "full", f"{cell.id} 组 {group} 档 {tier}") \
                    if tier in (summary["groups"].get(group) or {}).get("levels", {}) else [f"{cell.id} 组 {group} 档 {tier} 缺日收益"]
            for capital, profile in cell.constrained:
                key = ce.Cell34.key(capital, profile)  # 受限资金档在汇总里的键是 "<资金>_<档案名>"（与 orth_cell_problems 同一口径）
                level = ((summary.get("constrained", {}).get(key) or {}).get("groups", {}).get(group) or {}).get("levels", {}).get(BASE_TAG)
                problems += cp32.calendar_problems(cp33._daily_dates(level), "full", f"{cell.id} 资金档 {key} 组 {group} 档 {BASE_TAG}") if level else [f"{cell.id} 资金档 {key} 组 {group} 缺基准档"]
        if problems:
            raise ValueError(f"{cell.id} 相对登记方案缺证，拒绝读取：" + "；".join(problems[:6]))
        out[cell.id] = summary
    return out


def load_reference(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """REGIME_D（分支 A / B 的参照）与 REGIME_A（只读并列）：先过完成标记 + 三件套（+ 明细清单若有）核验，再核验开发日历。"""
    out = []
    for cell_id in (REGIME_D_ID, REGIME_A_ID):
        summary = _load_json(cp32.verify_landed_cell(root, REGIME_D_FOLDER, cell_id) / "summary.json")
        problems: list[str] = []
        for group in GROUPS:
            for tier in (BASE_TAG, STRESS_TAG):
                problems += cp32.calendar_problems(cp33._daily_dates(summary["groups"][group]["levels"][tier]), "full", f"{cell_id} 组 {group} 档 {tier}")
        if problems or summary.get("cell") != cell_id:
            raise ValueError(f"{cell_id} 核验失败：" + "；".join(problems[:4]))
        out.append(summary)
    return out[0], out[1], {"regime_d_details": cp32.landed_cell_trust(root, REGIME_D_FOLDER, REGIME_D_ID)["details"], "regime_a_details": cp32.landed_cell_trust(root, REGIME_D_FOLDER, REGIME_A_ID)["details"]}


_REVERSAL_WINDOWS: dict[str, dict[str, list[str]]] = {}


def _reversal_windows(root: Path) -> dict[str, list[str]]:
    """阶段三十二矩阵登记的五大反转窗口（``compare_p32.facts_of`` 的同一份输入；每个仓库根只读一次）。"""
    key = root.resolve().as_posix()
    if key not in _REVERSAL_WINDOWS:
        matrix = yaml.safe_load((root / ce.P32_MATRIX_PATH).read_text(encoding="utf-8"))
        _REVERSAL_WINDOWS[key] = {str(name): [str(v) for v in pair] for name, pair in matrix["physical_diagnostics"]["reversal_windows"].items()}
    return _REVERSAL_WINDOWS[key]


def _facts(summary: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """一个对象在门禁与体检表里的读数（与阶段三十二 / 三十三同一读法：UTC 00 基准档与 0.15% 压力档的三组中位、MDD、换手、极差、六时点中位 / 最差、
    老化三桶与五大反转窗口）；六大读数缺失即抛，不跳过。"""
    facts = cp32.facts_of(summary, _reversal_windows(root))
    for key in ("utc00_08", "mdd", "ann_turnover", "seed_range", "six_phase_median", "six_phase_min"):
        facts[key] = _finite(facts[key], f"{summary.get('cell') or summary.get('run_id')} 的 {key}")
    return facts


def _daily(summary: Mapping[str, Any], tag: str = BASE_TAG) -> dict[str, tuple[list[str], list[float]]]:
    """各集成组某档的 ``(日期, 日收益)``：训练场（``runs``）与零重训格（``groups``）两种汇总形态都认（``cells.p25_daily``），日期统一成 ISO 字符串。"""
    return {group: ([str(day)[:10] for day in dates], [float(value) for value in returns]) for group, (dates, returns) in ce.p25_daily(summary, tag).items()}


def daily_abs_corr(left: Mapping[str, Any], right: Mapping[str, Any], tag: str = BASE_TAG) -> dict[str, Any]:
    """与 REGIME_D 的日收益 Pearson 相关：同代号集成组配对、全窗逐日对齐，跨组中位的绝对值（与 ``cells.p25_abs_corr_vs_regime_d`` 同一定义）；另给三组均值序列上的相关。"""
    a, b = _daily(left, tag), _daily(right, tag)
    cp33._same_calendar(a, b, "日收益相关")
    values = [abs(float(np.corrcoef(np.asarray(a[g][1]), np.asarray(b[g][1]))[0, 1])) for g in GROUPS]
    mean_a, mean_b = (np.mean(np.vstack([np.asarray(x[g][1]) for g in GROUPS]), axis=0) for x in (a, b))
    return {"median_abs_by_group": float(np.median(values)), "by_group": dict(zip(GROUPS, values, strict=True)), "mean_series": float(np.corrcoef(mean_a, mean_b)[0, 1])}


def worst_days_improvement(cand: Mapping[str, Any], ref: Mapping[str, Any], *, quantile: float = 0.10) -> dict[str, Any]:
    """参照（REGIME_D）三组均值日收益最惨 ``quantile``（10% → 192 天）的那些交易日上，候选与参照各自的累计净收益（三组均值日收益复合）与改善额。"""
    a, b = _daily(cand), _daily(ref)
    cp33._same_calendar(a, b, "最惨日")
    days = [str(day)[:10] for day in a[GROUPS[0]][0]]
    cand_mean, ref_mean = (np.mean(np.vstack([np.asarray(x[g][1]) for g in GROUPS]), axis=0) for x in (a, b))
    k = max(1, int(math.ceil(quantile * ref_mean.size)))
    order = np.argsort(ref_mean, kind="mergesort")[:k]
    cum = lambda series: float(np.prod(1.0 + series[order]) - 1.0)  # noqa: E731
    ref_cum, cand_cum = cum(ref_mean), cum(cand_mean)
    worst_days = sorted(days[i] for i in order)
    return {"quantile": quantile, "n_days": int(k), "n_window_days": int(ref_mean.size), "first_day": worst_days[0], "last_day": worst_days[-1],
            "reference_cum_return": ref_cum, "candidate_cum_return": cand_cum, "improvement": cand_cum - ref_cum,
            "reference_mean_daily": float(ref_mean[order].mean()), "candidate_mean_daily": float(cand_mean[order].mean()),
            "definition": "参照三组均值日收益最差的 ceil(10% × 1918) = 192 天；累计净收益 = 这些天上三组均值日收益复合 − 1；改善 = 候选 − 参照"}


def _t3_corr(summary: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None) -> tuple[float | None, dict[str, int]]:
    return ce.p28_abs_corr_vs_t3(summary, BASE_TAG, t3_daily)


def _check(name: str, ok: Any, value: Any, threshold: Any = None, **extra: Any) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "value": value, "threshold": threshold, **extra}


def _finish_gate(gate: dict[str, Any], expected: int, label: str) -> dict[str, Any]:
    if len(gate["checks"]) != expected:
        raise AssertionError(f"{label} 的检查项 {len(gate['checks'])} ≠ 登记的 {expected}")
    gate.update(n_checks=expected, expected_checks=expected, n_passed=sum(bool(c["ok"]) for c in gate["checks"]), passed=all(bool(c["ok"]) for c in gate["checks"]))
    return gate


def gate_orth_branch_a(candidate: Mapping[str, Any], reference: Mapping[str, Any], *, t3_daily: tuple[list[str], list[float]] | None, root: Path = REPO_ROOT) -> dict[str, Any]:
    """``K_ORTH34_BRANCH_A``（``p34_blend_36d_res_regd`` 对 ``REGIME_D``，6 项全过；阈值取矩阵 ``gates.K_ORTH34_BRANCH_A``）。"""
    t = track2_spec(root)["gates"]["K_ORTH34_BRANCH_A"]
    fc, fr = _facts(candidate), _facts(reference)
    if fc.get("utc00_15") is None or fr.get("utc00_15") is None:
        raise ValueError("分支 A ③ 需要 0.15% 压力档：候选或参照缺这一档，拒绝判定")
    direct = fc["utc00_08"] >= t["utc00_08_direct_min"]
    alt = fc["six_phase_median"] >= t["six_phase_median_alt_min"] and fc["utc00_08"] >= t["utc00_08_alt_min"]
    c1 = _check(f"UTC 00 0.08% ≥ {t['utc00_08_direct_min']}（+0.03）或（6 时点中位 ≥ {t['six_phase_median_alt_min']} 且 UTC 00 ≥ {t['utc00_08_alt_min']}）", direct or alt,
                {"utc00_08": fc["utc00_08"], "six_phase_median": fc["six_phase_median"], "reference_utc00_08": fr["utc00_08"], "reference_six_phase_median": fr["six_phase_median"], "direct": direct, "alt": alt},
                {k: t[k] for k in ("utc00_08_direct_min", "six_phase_median_alt_min", "utc00_08_alt_min")})
    c2 = _check(f"6 时点最差 ≥ {t['six_phase_worst_min']}", fc["six_phase_min"] >= t["six_phase_worst_min"],
                {"six_phase_min": fc["six_phase_min"], "six_phase_median": fc["six_phase_median"], "per_phase": fc["six_phase_per_phase"], "reference_min": fr["six_phase_min"]}, t["six_phase_worst_min"])
    c3 = _check(f"0.15% 压力档 ≥ {t['utc00_15_min']}", fc["utc00_15"] >= t["utc00_15_min"], {"utc00_15": fc["utc00_15"], "reference_utc00_15": fr["utc00_15"]}, t["utc00_15_min"])
    c4 = _check(f"日线 MDD ≥ {t['mdd_min']}、三组极差 ≤ {t['seed_range_max']}、年化换手 ≤ {t['ann_turnover_max']}×",
                fc["mdd"] >= t["mdd_min"] and fc["seed_range"] <= t["seed_range_max"] and fc["ann_turnover"] <= t["ann_turnover_max"],
                {k: fc[k] for k in ("mdd", "seed_range", "ann_turnover")} | {"reference": {k: fr[k] for k in ("mdd", "seed_range", "ann_turnover")}}, {k: t[k] for k in ("mdd_min", "seed_range_max", "ann_turnover_max")})
    lo = cp33.loyo_after_drop_best(_daily(candidate), _daily(reference))
    c5 = _check(f"剔除 Δ_year 最大单年后 LOYO ΔSharpe ≥ {t['loyo_delta_min']}", lo["loyo_delta"] >= t["loyo_delta_min"] - 1e-12,
                {"loyo_delta": lo["loyo_delta"], "dropped_year": lo["dropped_year"], "max_delta_year": lo["max_delta_year"], "delta_year": lo["delta_year"]}, t["loyo_delta_min"])
    corr, overlap = _t3_corr(candidate, t3_daily)
    c6 = _check(f"与 T3_ASVOL 日收益 |ρ| ≤ {t['abs_corr_t3_max']}", corr is not None and corr <= t["abs_corr_t3_max"], {"abs_corr": corr, "overlap_days": overlap}, t["abs_corr_t3_max"])
    gate = {"candidate": candidate["cell"], "reference": REGIME_D_ID, "branch": "A", "label": BRANCH_TEXT["A"], "checks": [c1, c2, c3, c4, c5, c6], "loyo": lo,
            "facts": {"candidate": fc, "reference": fr}}
    return _finish_gate(gate, 6, "K_ORTH34_BRANCH_A")


def gate_orth_b_standalone(candidate: Mapping[str, Any], reference: Mapping[str, Any], *, diagnostics: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """``K_ORTH34_BRANCH_B_STANDALONE``（``p34_blend_36d_vorth_regd`` 机制体检，4 项；物理读数来自 :func:`orth_diagnostics`）。"""
    t = track2_spec(root)["gates"]["K_ORTH34_BRANCH_B_STANDALONE"]
    cid = candidate["cell"]
    vc_c, vc_r = diagnostics["vol_corr"][cid], diagnostics["vol_corr"][REGIME_D]
    drop = vc_r["median_abs_rho"] - vc_c["median_abs_rho"]
    c1 = _check(f"预测与 vol_168h 截面绝对相关中位较 REGIME_D 下降 ≥ {t['min_vol168_abs_corr_drop']}", drop >= t["min_vol168_abs_corr_drop"] - 1e-12,
                {"candidate": vc_c, "reference": vc_r, "drop": drop}, t["min_vol168_abs_corr_drop"])
    dc, pc = diagnostics["daily_corr_vs_regime_d"][cid], diagnostics["pairwise"][f"{REGIME_D}|{cid}"]
    c2 = _check(f"与 REGIME_D 日收益相关 |ρ| ≤ {t['max_abs_daily_corr_vs_regd']}（或 18 格预测相关中位 |ρ| ≤ {t['max_abs_pred_corr18_vs_regd']}）",
                dc["median_abs_by_group"] <= t["max_abs_daily_corr_vs_regd"] or pc["median_abs"] <= t["max_abs_pred_corr18_vs_regd"],
                {"daily_abs_corr": dc, "pred_corr18": {"median": pc["median"], "median_abs": pc["median_abs"], "cells": pc["cells"]}},
                {k: t[k] for k in ("max_abs_daily_corr_vs_regd", "max_abs_pred_corr18_vs_regd")})
    pr = diagnostics["partial_rank"][cid]
    c3 = _check(f"控制 LGBM + MLP 后 18 格偏秩相关中位 > {t['partial_rank_corr_median_gt']} 且正格 ≥ {t['partial_rank_corr_pos_cells_min']} / 18",
                pr["full"]["median"] is not None and pr["full"]["median"] > t["partial_rank_corr_median_gt"] and pr["full"]["n_positive"] >= t["partial_rank_corr_pos_cells_min"],
                {"full": pr["full"], "early": pr["early"], "recent": pr["recent"], "cells": pr["cells"]}, {k: t[k] for k in ("partial_rank_corr_median_gt", "partial_rank_corr_pos_cells_min")})
    fc = _facts(candidate)
    c4 = _check(f"单腿 0.08% 净夏普 ≥ {t['utc00_08_min']} 且 6 时点中位 ≥ {t['six_phase_median_min']}", fc["utc00_08"] >= t["utc00_08_min"] and fc["six_phase_median"] >= t["six_phase_median_min"],
                {"utc00_08": fc["utc00_08"], "six_phase_median": fc["six_phase_median"], "six_phase_min": fc["six_phase_min"], "mdd": fc["mdd"], "ann_turnover": fc["ann_turnover"]},
                {k: t[k] for k in ("utc00_08_min", "six_phase_median_min")})
    gate = {"candidate": cid, "reference": REGIME_D_ID, "branch": "B_standalone", "label": BRANCH_TEXT["B_standalone"], "checks": [c1, c2, c3, c4], "facts": {"candidate": fc}}
    return _finish_gate(gate, 4, "K_ORTH34_BRANCH_B_STANDALONE")


def gate_orth_b_overlay(candidate: Mapping[str, Any], reference: Mapping[str, Any], *, t3_daily: tuple[list[str], list[float]] | None, root: Path = REPO_ROOT) -> dict[str, Any]:
    """``K_ORTH34_BRANCH_B_OVERLAY``（``p34_blend_regd_vorth_7030`` 对 ``REGIME_D`` 叠加准入，5 项）。"""
    t = track2_spec(root)["gates"]["K_ORTH34_BRANCH_B_OVERLAY"]
    fc, fr = _facts(candidate), _facts(reference)
    c1 = _check(f"6 时点中位 > {t['six_phase_median_gt']} 且最差 ≥ {t['six_phase_worst_min']}", fc["six_phase_median"] > t["six_phase_median_gt"] and fc["six_phase_min"] >= t["six_phase_worst_min"],
                {"six_phase_median": fc["six_phase_median"], "six_phase_min": fc["six_phase_min"], "per_phase": fc["six_phase_per_phase"], "reference_median": fr["six_phase_median"]}, {k: t[k] for k in ("six_phase_median_gt", "six_phase_worst_min")})
    mdd_improve = fc["mdd"] - fr["mdd"]
    main = fc["utc00_08"] >= t["utc00_08_min"]
    alt = mdd_improve >= t["mdd_alt_improvement_min"] and fc["utc00_08"] >= t["utc00_08_alt_min"]
    c2 = _check(f"UTC 00 0.08% ≥ {t['utc00_08_min']}（或 MDD 改善 ≥ {t['mdd_alt_improvement_min']} 且夏普 ≥ {t['utc00_08_alt_min']}）", main or alt,
                {"utc00_08": fc["utc00_08"], "reference_utc00_08": fr["utc00_08"], "mdd": fc["mdd"], "reference_mdd": fr["mdd"], "mdd_improvement": mdd_improve, "main": main, "alt": alt},
                {k: t[k] for k in ("utc00_08_min", "mdd_alt_improvement_min", "utc00_08_alt_min")})
    wd = worst_days_improvement(candidate, reference)
    c3 = _check(f"REGIME_D 最惨 10% 错单日（{wd['n_days']} 天）累计净收益改善 > {t['worst_10pct_days_net_improve_gt']}", wd["improvement"] > t["worst_10pct_days_net_improve_gt"], wd, t["worst_10pct_days_net_improve_gt"])
    lo = cp33.loyo_after_drop_best(_daily(candidate), _daily(reference))
    c4 = _check(f"剔除 Δ_year 最大单年后 LOYO ΔSharpe ≥ {t['loyo_delta_min']}", lo["loyo_delta"] >= t["loyo_delta_min"] - 1e-12,
                {"loyo_delta": lo["loyo_delta"], "dropped_year": lo["dropped_year"], "max_delta_year": lo["max_delta_year"], "delta_year": lo["delta_year"]}, t["loyo_delta_min"])
    corr, overlap = _t3_corr(candidate, t3_daily)
    c5 = _check(f"与 T3_ASVOL 日收益 |ρ| ≤ {t['abs_corr_t3_max']}", corr is not None and corr <= t["abs_corr_t3_max"], {"abs_corr": corr, "overlap_days": overlap}, t["abs_corr_t3_max"])
    gate = {"candidate": candidate["cell"], "reference": REGIME_D_ID, "branch": "B_overlay", "label": BRANCH_TEXT["B_overlay"], "checks": [c1, c2, c3, c4, c5], "loyo": lo, "worst_days": wd,
            "facts": {"candidate": fc, "reference": fr}}
    return _finish_gate(gate, 5, "K_ORTH34_BRANCH_B_OVERLAY")


# ---- 物理体检：预测层面的读数（全部对齐到同一份样本表的行；先物理、后绩效） ----
def _compare_world(root: Path, worlds: ce.P32Worlds) -> Any:
    config = yaml.safe_load((root / ce.P32_RULES_CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params({**config, "run": {**config["run"], "name": "p34_compare"}}, run_id="p34_compare")
    return worlds.world(params)


def orth_predictions(root: Path, cells: Mapping[str, Mapping[str, Any]], *, world: Any, worlds: ce.P32Worlds) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """全部对象（REGIME_D 的预测来源 BL_28_R1、LGBM / MLP 基线、五场训练、四个融合格）× 三个集成组的最终预测，另带标签 ``y_res``、``vol_168h`` 与决策小时。
    训练场经 ``P32Worlds.members_for``、融合格经 ``cells.p34_members``（与格落盘时同一函数），全部对齐到同一份样本表的行；任一对象缺行 / 多行 / 含非有限预测即抛。"""
    table = world.table
    objects: dict[str, str] = {REGIME_D: BASE_BLEND, "LGBM": BASE_LGBM, "MLP": BASE_MLP, **{run: run for run in TRAINING_RUNS}, **{cell_id: cell_id for cell_id in cells}}
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for code, source in objects.items():
        out[code] = {}
        for group in GROUPS:
            if source in cells:
                member, _ = ce.p34_members(root, ce.p34_find_cell(source), worlds, world, group=group)
            else:
                member = worlds.members_for(source, alt=False, world=world)[group]
            rows = np.asarray(member["rows"])
            pred = np.asarray(member["pred"], dtype=np.float64)
            if pred.size != rows.size or not np.isfinite(pred).all():
                raise ValueError(f"{code} 组 {group} 的预测与样本行数不符或含非有限值，拒绝参与体检")
            out[code][group] = {"rows": rows, "hour": np.asarray(table.hour_idx[rows], dtype=np.int64), "pred": pred, "label": np.asarray(table.y_residual[rows], dtype=np.float64),
                                "vol": np.asarray(table.tab[rows, VOL_IDX], dtype=np.float64)}
    for group in GROUPS:
        rows = out[REGIME_D][group]["rows"]
        for code in objects:
            if not np.array_equal(out[code][group]["rows"], rows):
                raise ValueError(f"{code} 组 {group} 的样本行与 {REGIME_D} 不逐行相同（融合丢了时点或来源行集不同），拒绝参与 18 格相关 / 偏秩相关")
    return out


def _day_strings(table: Any, hour: np.ndarray) -> np.ndarray:
    """每个样本行决策时点的 ISO 日期（只对去重后的小时算一次）。"""
    uniq, inverse = np.unique(hour, return_inverse=True)
    days = np.asarray([(table.start + int(h) * dt.timedelta(hours=1)).strftime("%Y-%m-%d") for h in uniq])
    return days[inverse]


def vol_correlation(preds: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]]) -> dict[str, dict[str, Any]]:
    """预测与 ``vol_168h`` 的截面 Spearman：逐决策时点（≥ 8 个有效成员）算，每组取时点中位 / 绝对值中位 / 均值，再跨组取中位。"""
    out: dict[str, dict[str, Any]] = {}
    for code, groups in preds.items():
        per_group: dict[str, Any] = {}
        for group, part in groups.items():
            rhos = []
            for a, b in bld._blocks(part["hour"]):
                ok = np.isfinite(part["pred"][a:b]) & np.isfinite(part["vol"][a:b])
                if int(ok.sum()) < cp32.PARTIAL_MIN_MEMBERS:
                    continue
                x, v = part["pred"][a:b][ok], part["vol"][a:b][ok]
                if float(x.std()) == 0.0 or float(v.std()) == 0.0:  # 常数截面：秩相关无定义（argsort 秩会把并列值按位置分秩，算出来的是噪声）
                    continue
                rho = cp33._spearman(x, v)
                if math.isfinite(rho):
                    rhos.append(rho)
            if not rhos:
                raise ValueError(f"{code} 组 {group} 没有一个时点能算预测与 vol_168h 的截面相关")
            arr = np.asarray(rhos, dtype=np.float64)
            per_group[group] = {"median_rho": float(np.median(arr)), "median_abs_rho": float(np.median(np.abs(arr))), "mean_rho": float(arr.mean()), "n_timestamps": int(arr.size)}
        out[code] = {**{f"{name}": float(np.median([per_group[g][name] for g in GROUPS])) for name in ("median_rho", "median_abs_rho", "mean_rho")},
                     "abs_of_median_signed": float(np.median([abs(per_group[g]["median_rho"]) for g in GROUPS])), "by_group": per_group}
    return out


def pairwise_corr_18(preds: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], order: Sequence[str]) -> dict[str, Any]:
    """全部对象两两在 3 组 × 6 时点（18 格）上的预测 Spearman（每个格内把该时点的全部行放在一起算并列平均秩相关；与 ``compare_p32.prediction_corr_18`` 同式，
    行集已在 :func:`orth_predictions` 里逐行核对）。恰齐 18 格才出读数。"""
    ranks: dict[tuple[str, str, int], np.ndarray | None] = {}
    for code in order:
        for group in GROUPS:
            hour_of_day = preds[code][group]["hour"] % 24
            for h in INT_HOURS:
                values = preds[code][group]["pred"][hour_of_day == h]
                ranks[(code, group, h)] = cp32._avg_ranks(values) if values.size >= 3 and float(values.std()) > 0.0 else None
    pairs: dict[str, Any] = {}
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            cells: dict[str, float] = {}
            for group in GROUPS:
                for h in INT_HOURS:
                    ra, rb = ranks[(a, group, h)], ranks[(b, group, h)]
                    if ra is None or rb is None:
                        continue
                    cells[f"{group}@{h:02d}"] = float(np.corrcoef(ra, rb)[0, 1])
            cp32._require_18(cells, f"{a} 与 {b} 的预测相关")
            values = list(cells.values())
            pairs[f"{a}|{b}"] = {"a": a, "b": b, "cells": cells, "median": float(np.median(values)), "median_abs": float(np.median(np.abs(values)))}
    return {"order": list(order), "pairs": pairs}


def partial_rank_18(preds: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], probe: str, controls: Sequence[str], *, world: Any, early_end: str = EARLY_END) -> dict[str, Any]:
    """``probe`` 对未来 24H 残差收益 ``y_res``、控制 ``controls`` 预测之后的偏秩相关（阶段三十一-A Track 3 / ``compare_p32.partial_rank_18`` 同式：
    逐决策时点（≥ 8 个有效成员）并列平均秩 → 对常数项与各控制变量的秩做最小二乘残差 → Pearson），3 组 × 6 时点 = 18 格，每格 = 逐时点偏秩相关的均值；
    早期（≤ ``early_end``）/ 近期 / 全窗另报 18 格中位与正格数。恰齐 18 格才出读数。"""
    acc: dict[str, dict[str, list[float]]] = {}
    for group in GROUPS:
        part = preds[probe][group]
        ctrl = [preds[c][group]["pred"] for c in controls]
        label, hour = part["label"], part["hour"]
        days = _day_strings(world.table, hour)
        for a, b in bld._blocks(hour):
            keep = np.isfinite(part["pred"][a:b]) & np.isfinite(label[a:b]) & np.all([np.isfinite(x[a:b]) for x in ctrl], axis=0)
            if int(keep.sum()) < cp32.PARTIAL_MIN_MEMBERS:
                continue
            value, raw = cp32._partial_rank_corr(part["pred"][a:b][keep], label[a:b][keep], tuple(x[a:b][keep] for x in ctrl))
            if not math.isfinite(value):
                continue
            cell = acc.setdefault(f"{group}@{int(hour[a]) % 24:02d}", {"full": [], "early": [], "recent": [], "raw": []})
            cell["full"].append(value)
            cell["raw"].append(raw)
            (cell["early"] if days[a] <= early_end else cell["recent"]).append(value)
    cells = {key: {"full": float(np.mean(item["full"])), "early": float(np.mean(item["early"])) if item["early"] else None, "recent": float(np.mean(item["recent"])) if item["recent"] else None,
                   "raw_rank_ic": float(np.mean(item["raw"])), "n_timestamps": len(item["full"])} for key, item in acc.items()}
    cp32._require_18(cells, f"{probe} 的 18 格偏秩相关")
    return {"cells": cells, **{name: cp32._cell_summary(cells, name) for name in ("full", "early", "recent")}, "probe": probe, "controls": list(controls),
            "definition": "每格 = 该组该时点全部决策时点的偏秩相关均值；控制 = p23_lgbm_base_v2 与 p23_mlp_base_v2 的组级预测；标签 = 24H 截面残差收益 y_res"}


def fast_fit_problems(record: Any, root: Path = REPO_ROOT) -> list[str]:
    """前置门禁记录 ``fast_fit_parity_p34.json`` 是否有效：折 / 种子 / 轮数与矩阵登记相同，登记的两对各在、开关 / 标签与登记相同、裁决都是 ``ALL IDENTICAL`` 且
    真做了 pkl 字节比较（``pkl_compared``、0 处不同）、汇总哈希字段相同、两侧耗时都是有限正数、配置 SHA-256 与当前配置文件相同。"""
    spec = track2_spec(root)["fast_fit_parity_gate"]
    if not isinstance(record, Mapping) or not record:
        return ["fast_fit_parity_p34.json 不在或不成器（GPU 正式训练前必须先过 TRADING_FAST_FIT 逐位对账）"]
    problems: list[str] = []
    for key in ("fold", "seed", "epochs"):
        if int(record.get(key, -1)) != int(spec[key]):
            problems.append(f"记录的 {key}={record.get(key)!r} ≠ 登记 {spec[key]}")
    pairs = {str(item.get("name")): item for item in record.get("pairs") or [] if isinstance(item, Mapping)}
    for want in spec["pairs"]:
        rec = pairs.get(want["name"])
        if rec is None:
            problems.append(f"缺 {want['name']} 的对账")
            continue
        if rec.get("verdict") != spec["required_verdict"] or rec.get("pkl_compared") is not True or int(rec.get("pkl_n_differences") or 0) != 0 or rec.get("summary_hash_identical") is not True:
            problems.append(f"{want['name']} 的裁决 {rec.get('verdict')!r} / pkl 比较 {rec.get('pkl_compared')} / 不同 {rec.get('pkl_n_differences')} / 汇总哈希相同 {rec.get('summary_hash_identical')}")
        if bool(rec.get("xsec_struct_features")) is not bool(want["xsec_struct_features"]) or rec.get("label_mode") != want["label_mode"]:
            problems.append(f"{want['name']} 的开关 / 标签与登记不同")
        if int(rec.get("fold", -1)) != int(spec["fold"]) or int(rec.get("seed", -1)) != int(spec["seed"]) or int(rec.get("epochs", -1)) != int(spec["epochs"]):
            problems.append(f"{want['name']} 的折 / 种子 / 轮数与登记不同")
        for side in ("b", "c"):
            seconds = rec.get(f"mode_{side}_seconds")
            if not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or float(seconds) <= 0.0:
                problems.append(f"{want['name']} 的 mode_{side}_seconds={seconds!r} 不是有限正数")
        config = root / "configs" / "indep_ai" / f"{rec.get('config')}.yaml"
        if not config.is_file() or cp33._sha256(config) != rec.get("config_sha256"):
            problems.append(f"{want['name']} 对账用的配置 {config.as_posix()} 不在或 SHA-256 与记录不同")
    if record.get("verdict") != spec["required_verdict"]:
        problems.append(f"记录总裁决 {record.get('verdict')!r} ≠ {spec['required_verdict']!r}")
    return problems


def dsr_pool(root: Path, scan: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """DSR 试验池（只计本阶段及更早入库的运行）：``n_raw`` / ``N_eff`` 与登记的 3.11 对照（只描述）。"""
    scan = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan)
    return {"pool_until": POOL_UNTIL, **{key: pool[key] for key in c21.POOL_KEYS}, "n_days": pool["window"]["n_days"], "by_phase": pool.get("by_phase"),
            "n_eff_mark": DSR_N_EFF_MARK, "n_eff_above_mark": float(pool["n_eff"]) > DSR_N_EFF_MARK,
            "p34_runs_in_scan": sorted(run["run_id"] for run in scan["included"] if str(run["run_id"]).startswith("p34_"))}


def orth_diagnostics(root: Path, cells: Mapping[str, Mapping[str, Any]], *, world: Any = None, worlds: ce.P32Worlds | None = None, scan: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Track 2 的全部只读物理体检（登记解释 5.2）：预测与 ``vol_168h`` 的截面相关、全对象 18 格两两预测相关、控制 LGBM + MLP 的 18 格偏秩相关（早期 / 近期 / 全窗）、
    与 REGIME_D 的日收益相关、DSR 试验池。要建样本世界（真实面板约 1 分钟）；合成树 / 干跑可关。"""
    worlds = ce.P32Worlds(root) if worlds is None else worlds
    world = _compare_world(root, worlds) if world is None else world
    preds = orth_predictions(root, cells, world=world, worlds=worlds)
    order = [REGIME_D, "LGBM", "MLP", *TRAINING_RUNS, *cells]
    regd_summary = _load_json(root / REGIME_D_FOLDER / REGIME_D_ID / "summary.json")
    pairwise = pairwise_corr_18(preds, order)
    return {
        "vol_corr": vol_correlation(preds), "pairwise": pairwise["pairs"], "pairwise_order": pairwise["order"],
        "partial_rank": {code: partial_rank_18(preds, code, (LGBM_CODE, MLP_CODE), world=world) for code in (REGIME_D, *TRAINING_RUNS, *cells)},
        "daily_corr_vs_regime_d": {code: daily_abs_corr(cells[code], regd_summary) for code in cells},
        "dsr": dsr_pool(root, scan), "n_rows": {group: int(preds[REGIME_D][group]["rows"].size) for group in GROUPS},
    }


# --------------------------------------------------------------------------------------
# 条件触发 Track 2C（branch_A_passed or branch_B_passed）
# --------------------------------------------------------------------------------------
def track2c(root: Path, gates: Mapping[str, Any], joint: Mapping[str, Any], *, exec_cells: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Track 2C 的机械判定：分支 A 或分支 B（机制体检 4 项**与**叠加准入 5 项）过线才触发；触发后取过线最优方案（两条都过取连续 0.08% 三组中位净夏普高者，
    平手取分支 A）叠加 Track 1 过线的 ``affordability_mode``（未过线则 ``None``）在 ``Q_v3_perp`` 上跑登记的 4 场复核。未触发却有任何 ``t34c_`` 落盘、
    触发了却没有 ``track2c_matrix.json``，都拒绝生成报告。"""
    spec = track2_spec(root)["conditional_track2c_joint"]
    passed = {"A": bool(gates["A"]["passed"]), "B": bool(gates["B_standalone"]["passed"] and gates["B_overlay"]["passed"])}
    triggered = passed["A"] or passed["B"]
    afford = joint["primary_mode"] if joint["passed"] else None
    grid = [{"id": f"{T2C_RUN_PREFIX}{item['window']}_perp_k{int(item['capital'])}_{item['profile']}", "window": item["window"], "capital": int(item["capital"]), "profile": item["profile"]} for item in spec["grid"]]
    stray = sorted(path.name for path in (root / "reports" / "joint").glob(f"{T2C_RUN_PREFIX}*")) + ([T2C_MATRIX_PATH] if (root / T2C_MATRIX_PATH).is_file() else [])
    if not triggered:
        if stray:
            raise ValueError(f"Track 2C 未触发却有落盘（{stray}）：拒绝生成报告")
        return {"triggered": False, "trigger_rule": spec["trigger"], "branches_passed": passed, "affordability_mode": afford, "candidate": None, "grid": grid, "runs": {}, "matrix": None, "verdict": "未触发（零运行）"}
    if not stray or T2C_MATRIX_PATH not in stray:
        raise ValueError(f"Track 2C 已触发（{passed}）却没有 {T2C_MATRIX_PATH}：拒绝生成报告")
    matrix = _load_json(root / T2C_MATRIX_PATH)
    candidates = {"A": "p34_blend_36d_res_regd", "B": "p34_blend_regd_vorth_7030"}
    if passed["A"] and passed["B"]:
        cells = load_orth_cells(root)
        sharpes = {branch: ce.p25_median_sharpe(cells[cid], BASE_TAG) for branch, cid in candidates.items()}
        best = max(sorted(sharpes), key=lambda branch: (sharpes[branch], branch != "A"))
    else:
        best = "A" if passed["A"] else "B"
    problems = _joint_matrix_problems(matrix, grid, afford)
    if problems:
        raise ValueError("track2c_matrix.json 核验失败：" + "；".join(problems[:8]))
    runs = {rid: _joint_run_facts(rec) for rid, rec in matrix["runs"].items()}
    return {"triggered": True, "trigger_rule": spec["trigger"], "branches_passed": passed, "affordability_mode": afford, "candidate": candidates[best], "branch": best, "grid": grid, "runs": runs, "matrix": matrix, "verdict": "已触发并落盘 4 场复核"}


def _joint_matrix_problems(matrix: Mapping[str, Any], grid: Sequence[Mapping[str, Any]], mode: str | None) -> list[str]:
    """Track 2C 矩阵的完整核验：场次集合与登记网格相同、纯永续 ``carry_pnl == 0``、每档日收益与登记日历逐日相同、累计保守修正恒等式 ``≤ 1e-9``、
    守卫块模式与触发时的 Track 1 结论一致（``None`` = 守卫关闭，不带守卫统计）。"""
    problems: list[str] = []
    runs = matrix.get("runs") or {}
    expected = {item["id"]: item for item in grid}
    if set(runs) != set(expected):
        problems.append(f"track2c_matrix.json 的场次集合不符（缺 {sorted(set(expected) - set(runs))}、多 {sorted(set(runs) - set(expected))}）")
    for rid in sorted(set(runs) & set(expected)):
        rec, want = runs[rid], expected[rid]
        if rec.get("id") != rid or rec.get("window") != want["window"] or int(rec.get("capital") or 0) != want["capital"] or rec.get("profile") != want["profile"] \
                or str(rec.get("strategy")) != "perp" or rec.get("carry_enabled") is not False or rec.get("mode") != mode or str(rec.get("right_boundary", "")) > DEV_END:
            problems.append(f"{rid} 的登记字段与网格不符（window / capital / profile / strategy / carry_enabled / mode / right_boundary）")
        try:
            for group in GROUPS:
                for tier, _ in JOINT_TIERS:
                    block = cp33._tier_block(rec, tier, group)
                    problems += cp32.calendar_problems(cp33._daily_dates(block), WINDOW_OF[want["window"]], f"{rid} 组 {group} 档 {tier}")
                    if float(cp33._metric(block, "carry_pnl") or 0.0) != 0.0:
                        problems.append(f"{rid} 组 {group} 档 {tier} 的 carry_pnl 不为 0（纯永续档）")
                    corrected = ((block.get("filter_audit") or {}).get("conservative_equity") or {}) if isinstance(block.get("filter_audit"), Mapping) else {}
                    if corrected.get("identity_error") is None or float(corrected["identity_error"]) > 1e-9:
                        problems.append(f"{rid} 组 {group} 档 {tier} 的累计保守修正缺失或恒等式误差 > 1e-9")
                guard = (cp33._tier_block(rec, JOINT_TIERS[0][0], group).get("ai_execution") or {}).get("affordability_guard")
                if mode is None:
                    if isinstance(guard, Mapping) and guard.get("mode") is not None:
                        problems.append(f"{rid} 组 {group} 守卫应关闭却带了守卫统计块")
                elif not isinstance(guard, Mapping) or guard.get("mode") != mode:
                    problems.append(f"{rid} 组 {group} 缺守卫统计块或模式 ≠ {mode}")
        except (KeyError, TypeError) as exc:
            problems.append(f"{rid} 缺键 {exc}")
    return problems


def _joint_run_facts(rec: Mapping[str, Any]) -> dict[str, Any]:
    """一场联合运行的读数（跨集成组中位）：三档净夏普 / MDD / 年化、AI 腿被拒名义占比与残仓小时、最低保证金率、降杠杆次数、累计保守修正恒等式误差。"""
    out: dict[str, Any] = {"window": rec.get("window"), "capital": rec.get("capital"), "profile": rec.get("profile"), "mode": rec.get("mode"), "right_boundary": rec.get("right_boundary"), "tiers": {}}
    for tier, _ in JOINT_TIERS:
        blocks = {g: cp33._tier_block(rec, tier, g) for g in GROUPS}
        out["tiers"][tier] = {
            "sharpe": float(np.median([_finite(cp33._metric(block, "sharpe"), f"组 {g} 档 {tier} 的 sharpe") for g, block in blocks.items()])),
            "mdd": float(np.median([_finite(cp33._metric(block, "max_drawdown"), f"组 {g} 档 {tier} 的 max_drawdown") for g, block in blocks.items()])),
            "ann_return": cp33._median([cp33._metric(block, "ann_return") for block in blocks.values()]),
            "min_margin_ratio": cp33._median([cp33._metric(block, "min_margin_ratio") for block in blocks.values()]),
            "deleverage": cp33._median([cp33._deleverage(block) for block in blocks.values()]),
            "ai_rejected_share": cp33._ai_rejected_share(rec, tier), "ai_residual_hours": _ai_residual_hours(rec, tier),
            "identity_error": max(float(((block.get("filter_audit") or {}).get("conservative_equity") or {}).get("identity_error", 1.0)) for block in blocks.values()),
        }
    return out




# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _bootstrap(left: Mapping[str, Any], right: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return ec.paired_block_bootstrap(left, right, block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])


def build_p34_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "", boot: Mapping[str, Any] | None = None,
    strict: bool = True, extra_diagnostics: bool = True, world: Any = None, worlds: ce.P32Worlds | None = None, scan: Mapping[str, Any] | None = None,
    paper_gate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读全部已落盘产物，重算四个门禁（``K_SC_EXEC34`` AI 五项 / 联合四项、``K_ORTH34`` 三张、``K_PAPER_V2_34`` 五项）与 Track 2C 触发判定，
    生成 ``comparison.md`` / ``comparison.json``。任何一项输入缺失、核验失败、日历越界都抛 :class:`ValueError`，不跳过缺证继续算。
    ``extra_diagnostics`` 关掉时跳过要建样本世界的物理体检（分支 B 机制体检 ②③ 无法判定，``strict`` 下拒绝生成）。``paper_gate`` 是入口脚本现场算出的
    ``K_PAPER_V2_34`` 结果（入口 ``scripts/compare_phase34.py`` 的现场核验函数；联合层按 AST 隔离锁不导入模拟盘 v2 包），``strict`` 下必须给。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    if strict and paper_gate is None:
        raise ValueError("strict 模式必须做 K_PAPER_V2_34 的现场核验（由入口 scripts/compare_phase34.py 传入）")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c23.boot_settings(boot)
    inputs: dict[str, str] = {}

    def remember(path: Path) -> Path:
        inputs[path.relative_to(root).as_posix()] = cp33._sha256(path)
        return path

    remember(root / MATRIX_YAML)
    # ---- Track 1A ----
    exec_cells = load_exec_cells(root)
    for cell_id in exec_cells:
        remember(root / EXEC_DIR / cell_id / "summary.json")
    base_identity = base_identity_vs_phase33(root, exec_cells)
    primary = primary_mode(root)
    base = exec_cells[EXEC_BASE]
    gates_ai = {cell_id: gate_exec_ai(exec_cells[cell_id], base, cell_id=cell_id, root=root) for cell_id in EXEC_MODES}
    exec_facts_ = {cell_id: exec_facts(exec_cells[cell_id], cell_id) for cell_id in exec_cells}
    k1 = ce.Cell34.key(1000, PROFILE)
    boot_out: dict[str, Any] = {}
    for cell_id in EXEC_MODES:  # 连续数量路径上守卫恒关闭（没有逐币过滤器就无从判定最小可执行名义），与基准逐位相同——不列为对照
        boot_out[f"{cell_id} - {EXEC_BASE}（$1k 0.08%）"] = _bootstrap(_daily_of_cap(exec_cells[cell_id], k1, TIERS[0]), _daily_of_cap(base, k1, TIERS[0]), settings)
    boot_out[f"{primary['primary_cell']} - {primary['secondary_cell']}（$1k 0.08%）"] = _bootstrap(
        _daily_of_cap(exec_cells[primary["primary_cell"]], k1, TIERS[0]), _daily_of_cap(exec_cells[primary["secondary_cell"]], k1, TIERS[0]), settings)
    # ---- Track 1B ----
    exec_matrix = load_exec_matrix(root)
    remember(root / EXEC_MATRIX_PATH)
    remember(root / P33_MATRIX_PATH)
    joint_gate = gate_exec_joint(exec_matrix, root)
    joint_runs = {rid: _joint_run_facts(rec) for rid, rec in exec_matrix["runs"].items()}
    p33 = _load_json(root / P33_MATRIX_PATH)
    joint_refs = {}
    for item in expected_runs(root):
        rec = p33["runs"].get(cp33.run_id_of(item["window"], "perp", int(item["capital"]), item["profile"]))
        if rec is not None:
            joint_refs[cp33.run_id_of(item["window"], "perp", int(item["capital"]), item["profile"])] = _joint_run_facts(rec)
    # ---- Track 2 ----
    ff = _load_json(remember(root / FAST_FIT_PARITY_PATH))
    ff_problems = fast_fit_problems(ff, root)
    if strict and ff_problems:
        raise ValueError("TRADING_FAST_FIT 逐位对账记录无效（GPU 正式训练的前置门禁）：" + "；".join(ff_problems[:5]))
    runs = load_training_runs(root)
    for run_id in TRAINING_RUNS:
        remember(root / "reports" / "indep_ai" / run_id / "summary.json")
        remember(root / "reports" / "indep_ai" / run_id / "config_snapshot.yaml")
    # 预测文件（五场训练场 + BL_28_R1 的 predictions_g*.parquet）不进输入清单：它们的 SHA-256 已登记在 training_runs[...].predictions_sha256
    # 与各融合格的 sources_sha256 里并逐项对账，清单只列汇总 / 快照 / 登记
    cells = load_orth_cells(root, runs)
    for cell_id in cells:
        remember(root / ORTH_DIR / cell_id / "summary.json")
    regd, rega, ref_trust = load_reference(root)
    remember(root / REGIME_D_FOLDER / REGIME_D_ID / "summary.json")
    remember(root / REGIME_D_FOLDER / REGIME_A_ID / "summary.json")
    t3, t3_evidence = c23.rule_reference(root)
    t3_daily = None if t3 is None else (t3["dates"], t3["returns"])
    if not extra_diagnostics and strict:
        raise ValueError("strict 模式必须做 Track 2 的物理体检（分支 B 机制体检 ②③ 要读预测层面的相关 / 偏秩相关）")
    gates_orth: dict[str, Any] = {"A": gate_orth_branch_a(cells["p34_blend_36d_res_regd"], regd, t3_daily=t3_daily, root=root)}
    diag = orth_diagnostics(root, cells, world=world, worlds=worlds, scan=scan) if extra_diagnostics else None
    gates_orth["B_standalone"] = gate_orth_b_standalone(cells["p34_blend_36d_vorth_regd"], regd, diagnostics=diag, root=root)
    gates_orth["B_overlay"] = gate_orth_b_overlay(cells["p34_blend_regd_vorth_7030"], regd, t3_daily=t3_daily, root=root)
    objects: dict[str, Mapping[str, Any]] = {REGIME_D: regd, "REGIME_A": rega}
    for run_id in (BASE_LGBM, BASE_MLP):
        remember(root / "reports" / "indep_ai" / run_id / "summary.json")
        objects["LGBM" if run_id == BASE_LGBM else "MLP"] = _load_json(root / "reports" / "indep_ai" / run_id / "summary.json")
    objects.update({run_id: runs[run_id]["summary"] for run_id in TRAINING_RUNS})
    objects.update(cells)
    facts = {code: _facts(summary) for code, summary in objects.items()}
    corr_t3 = {code: _t3_corr(summary, t3_daily) for code, summary in objects.items()}
    daily = {code: _daily(summary) for code, summary in objects.items()}
    yearly = {code: cp32.yearly_loyo(series) for code, series in daily.items()}
    loyo = {code: cp33.loyo_after_drop_best(daily[code], daily[REGIME_D]) for code in (*TRAINING_RUNS, *cells)}
    for cell_id in cells:
        boot_out[f"{cell_id} - {REGIME_D}（连续 0.08%）"] = _bootstrap(daily[cell_id], daily[REGIME_D], settings)
    for run_id in TRAINING_RUNS:
        boot_out[f"{run_id} - {'MLP' if run_id.startswith('p34_mlp') else 'LGBM'}（连续 0.08%）"] = _bootstrap(daily[run_id], daily["MLP" if run_id.startswith("p34_mlp") else "LGBM"], settings)
    blend_caps = {cell_id: {key: {tier: {"sharpe": _med_cap(cells[cell_id], key, tier), "mdd": _med_cap(cells[cell_id], key, tier, "max_drawdown"),
                                              "rejected_share": _rejected_share(cells[cell_id], key, tier), "residual_hours": _residual_hours(cells[cell_id], key, tier)} for tier in TIERS}
                            for key in sorted(cells[cell_id]["constrained"])} for cell_id in cells}
    worst_days = {code: worst_days_improvement(objects[code], regd) for code in (*TRAINING_RUNS, *cells, "REGIME_A")}
    # ---- Track 2C ----
    t2c = track2c(root, gates_orth, {"primary_mode": primary["primary_mode"], "passed": joint_gate["passed"]})
    # ---- Track 3（K_PAPER_V2_34 由入口脚本现场核验后传入；这里只登记两份模板配置的 SHA-256） ----
    for name in PAPER_GATE_CONFIGS:
        remember(root / "configs" / "paper_v2" / f"{name}.yaml")
    # ---- 封存：全部读数都来自开发窗（日历已在读入处逐档核验；这里汇总各处登记的右端） ----
    right_boundaries = {
        "ai_cells": max(str(exec_cells[c]["window"]["end"])[:10] for c in exec_cells), "orth_cells": max(str(cells[c]["window"]["end"])[:10] for c in cells),
        "training_runs": max(str(runs[r]["summary"]["window"]["oos_end"])[:10] for r in TRAINING_RUNS), "exec_matrix": max(str(rec.get("right_boundary", ""))[:10] for rec in exec_matrix["runs"].values()),
        "REGIME_D": str(regd["window"]["end"])[:10], "t3_reference": None if t3 is None else str(t3["dates"][-1])[:10],
    }
    sealed = all(value is None or value <= DEV_END for value in right_boundaries.values())
    if strict and not sealed:
        raise ValueError(f"封存核验失败：{right_boundaries}")
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": sealed, "seal_right_boundaries": right_boundaries, "dev_end": DEV_END,
        "boot": settings, "inputs": inputs, "root": str(root),
        "t1a": {"cells": {cell_id: exec_facts_[cell_id] for cell_id in exec_cells}, "gates": gates_ai, "primary": primary, "base_identity": base_identity,
                "labels": {cell_id: ce.p34_find_cell(cell_id).label for cell_id in exec_cells}},
        "t1b": {"matrix": {key: value for key, value in exec_matrix.items() if key != "runs"}, "runs": joint_runs, "phase33_runs": joint_refs, "gate": joint_gate, "n_runs": len(exec_matrix["runs"])},  # 矩阵逐档日收益不进报告 JSON（在 exec_matrix.json 里）
        "t2": {"fast_fit": {"record": ff, "problems": ff_problems},
               "training_runs": {run_id: {"facts": facts[run_id], "config_sha256": runs[run_id]["config_sha256"], "predictions_sha256": runs[run_id]["predictions_sha256"],
                                          "label_mode": runs[run_id]["summary"]["label_mode"], "model": runs[run_id]["summary"]["model"]} for run_id in TRAINING_RUNS},
               "cells": {cell_id: {"facts": facts[cell_id], "branch": ce.p34_find_cell(cell_id).gate_branch, "label": ce.p34_find_cell(cell_id).label, "sources": cells[cell_id]["sources"],
                                   "rank_ic": _median([cells[cell_id]["groups"][g]["rank_ic"] for g in GROUPS]), "constrained": blend_caps[cell_id], "corr_t3": corr_t3[cell_id][0],
                                   "corr_regime_d": None if diag is None else diag["daily_corr_vs_regime_d"][cell_id]["median_abs_by_group"]} for cell_id in cells},
               "reference": {REGIME_D: {"facts": facts[REGIME_D], "corr_t3": corr_t3[REGIME_D][0], "details_trust": ref_trust["regime_d_details"]},
                             "REGIME_A": {"facts": facts["REGIME_A"], "corr_t3": corr_t3["REGIME_A"][0]}, "LGBM": {"facts": facts["LGBM"], "corr_t3": corr_t3["LGBM"][0]},
                             "MLP": {"facts": facts["MLP"], "corr_t3": corr_t3["MLP"][0]}},
               "gates": gates_orth, "diagnostics": diag, "yearly": yearly, "loyo": loyo, "worst_days": worst_days, "bootstrap": boot_out,
               "corr_t3": {code: value[0] for code, value in corr_t3.items()}, "t3_reference": t3_evidence, "n_rows": None if diag is None else diag["n_rows"]},
        "t2c": t2c, "t3": paper_gate,
    }
    data["answers"] = _answers(data)
    data = ec.jsonable(data)
    return {"markdown": render_p34(data), "data": data}


# ---- 渲染 ----
def _f(value: Any, fmt: str = ".4f") -> str:
    return "—" if value is None else format(float(value), fmt)


def _signed(value: Any, fmt: str = "+.4f") -> str:
    return "—" if value is None else format(float(value), fmt)


def _pct(value: Any, digits: int = 2, sign: bool = False) -> str:
    return "—" if value is None else f"{float(value):{'+' if sign else ''}.{digits}%}"


def _fmt_scalar(item: Any) -> str:
    if isinstance(item, bool):
        return "是" if item else "否"
    if item is None:
        return "—"
    if isinstance(item, float):
        return f"{item:.4f}" if abs(item) < 1000.0 else f"{item:.3g}"
    return str(item)


def _readout(value: Any, depth: int = 0, limit: int = 240) -> str:
    """检查项读数的表格文本：映射按 ``键=值`` 平铺（最多两层），更深的明细（逐格 / 逐时点 / 逐年 / 明细清单）不进表格，都在 ``comparison.json`` 里。"""
    if isinstance(value, Mapping):
        parts = []
        for key, item in value.items():
            if isinstance(item, Mapping) and item and depth < 2:
                parts.append(f"{key}(" + _readout(item, depth + 1, limit=120) + ")")
            elif isinstance(item, (Mapping, list, tuple)):
                continue
            else:
                parts.append(f"{key}={_fmt_scalar(item)}")
        text = "; ".join(parts)
    elif isinstance(value, (list, tuple)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = _fmt_scalar(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _gate_rows(gate: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for check in gate["checks"]:
        extra = {key: item for key, item in check.items() if key not in ("name", "ok", "value", "threshold")}
        if "value" in check:
            parts = [_readout(check["value"])]
            parts += [f"{key}={_fmt_scalar(item)}" for key, item in extra.items() if key != "reference" and not isinstance(item, (Mapping, list, tuple))]
            parts += [f"{key}({_readout(item, limit=120)})" for key, item in extra.items() if isinstance(item, Mapping)]
            if check.get("threshold") is not None:
                parts.append(f"门槛 {_readout(check['threshold'], limit=120)}")
            text = "；".join(part for part in parts if part)
        else:
            text = _readout(extra)
        rows.append([check["name"], "PASS" if check["ok"] else "FAIL", text if len(text) <= 420 else text[:419] + "…"])
    return rows


def _gate_line(name: str, gate: Mapping[str, Any] | None) -> str:
    if gate is None:
        return f"{name}：—"
    if gate.get("unavailable"):
        return f"{name}：不可判定（{gate.get('reason')}）"
    return f"{name}：{gate['n_passed']} / {gate['n_checks']}（{'过线' if gate['passed'] else '不过线'}）"


def _answers(data: Mapping[str, Any]) -> list[str]:
    t1a, t1b, t2, t2c, t3 = data["t1a"], data["t1b"], data["t2"], data["t2c"], data["t3"]
    ga, gj = t1a["gates"], t1b["gate"]
    cells = t1a["cells"]
    base = cells[EXEC_BASE]
    k1 = ce.Cell34.key(1000, PROFILE)
    skip, realloc = cells["p34_exec_skip_u"], cells["p34_exec_realloc_u"]
    j1 = next((c for c in gj["checks"] if c["name"].startswith("近期与 5Y $1k binance_usdm 0.08% AI 腿被拒")), None)
    j2 = next((c for c in gj["checks"] if "残仓小时较" in c["name"]), None)
    # 返工 P1-1：过线文案按两个候选各自的 passed 动态渲染（两都过 / 仅其一过 / 都不过线），不写死
    passed_skip, passed_realloc = bool(ga["p34_exec_skip_u"]["passed"]), bool(ga["p34_exec_realloc_u"]["passed"])
    if passed_skip and passed_realloc:
        verdict = "两模式都过线"
    elif passed_skip:
        verdict = "仅 ``skip_unaffordable`` 过线"
    elif passed_realloc:
        verdict = "仅 ``skip_and_reallocate`` 过线"
    else:
        verdict = "都不过线"
    q1 = (
        f"Q1（千 U 执行破壁）：AI 独立格 ``K_SC_EXEC34`` 五项——``skip_unaffordable`` {ga['p34_exec_skip_u']['n_passed']} / 5、``skip_and_reallocate`` {ga['p34_exec_realloc_u']['n_passed']} / 5（{verdict}）；"
        f"联合 ``Q_v3_perp`` 四项 {gj['n_passed']} / 4（{'过线' if gj['passed'] else '不过线'}）。$1k binance_usdm 0.08% AI 腿被拒名义占比：基准 {_pct(base['constrained'][k1]['rejected_share']['0.0800%'])} → "
        f"skip {_pct(skip['constrained'][k1]['rejected_share']['0.0800%'])} / realloc {_pct(realloc['constrained'][k1]['rejected_share']['0.0800%'])}（门槛 < 2.0% 且降 ≥ 75%，实际降 "
        f"{_pct(ga['p34_exec_skip_u']['checks'][0]['drop_ratio'], 1)} / {_pct(ga['p34_exec_realloc_u']['checks'][0]['drop_ratio'], 1)}）；残仓小时 {base['constrained'][k1]['residual_hours']['0.0800%']:.0f} → "
        f"{skip['constrained'][k1]['residual_hours']['0.0800%']:.0f} / {realloc['constrained'][k1]['residual_hours']['0.0800%']:.0f}（门槛降 ≥ 70%，实际 {_pct(ga['p34_exec_skip_u']['checks'][1]['drop_ratio'], 1)} / "
        f"{_pct(ga['p34_exec_realloc_u']['checks'][1]['drop_ratio'], 1)}）；六时点最差 {skip['six_phase']['min']:.4f} / {realloc['six_phase']['min']:.4f} 对门槛 {ga['p34_exec_skip_u']['checks'][3]['threshold']['worst']}。"
        + (f" 联合矩阵主模式（{t1b['matrix']['primary_mode']}）近期 $1k 被拒 {_pct(j1['items']['recent']['rejected_share'])}、5Y {_pct(j1['items']['5y']['rejected_share'])}（门槛 < 3.0%）；"
           f"残仓小时近期 {j2['items']['recent']['residual_hours']:.0f} / {_pct(j2['items']['recent']['drop_ratio'], 1)}、5Y {j2['items']['5y']['residual_hours']:.0f} / {_pct(j2['items']['5y']['drop_ratio'], 1)}。" if j1 and j2 and j1["items"]["recent"]["rejected_share"] is not None and j2["items"]["recent"]["residual_hours"] is not None else "")
        + f" 机械选定主模式 = ``{t1a['primary']['primary_mode']}``（{t1a['primary']['rule']}）。"
    )
    tr = t2["training_runs"]
    g = t2["gates"]
    diag = t2["diagnostics"]

    def run_line(run_id: str, ref: str) -> str:
        f, r = tr[run_id]["facts"], t2["reference"][ref]["facts"]
        lo = t2["loyo"][run_id]
        # 返工 P1-1：体检尾部单独拼——三元运算符的优先级低于隐式字符串拼接，原先 diagnostics 为 None 时整条 run_line 被清成空串
        tail = (
            f"、|ρ(pred, vol_168h)| {_f(diag['vol_corr'][run_id]['median_abs_rho'], '.3f')}、偏秩相关中位 {_f(diag['partial_rank'][run_id]['full']['median'], '.4f')}"
            f"（正格 {diag['partial_rank'][run_id]['full']['n_positive']} / 18）"
            if diag else "、|ρ(pred, vol_168h)| —、偏秩相关中位 —"
        )
        return (
            f"``{run_id}``（{tr[run_id]['label_mode']}，{tr[run_id]['model']['n_features']} 维）0.08% 净夏普 {_f(f['utc00_08'])} 对 {ref} {_f(r['utc00_08'])}（{_signed(f['utc00_08'] - r['utc00_08'])}）、"
            f"六时点中位 {_f(f['six_phase_median'])} / 最差 {_f(f['six_phase_min'])} 对 {_f(r['six_phase_median'])} / {_f(r['six_phase_min'])}、LOYO ΔSharpe（剔 {lo['dropped_year']}）{_signed(lo['loyo_delta'])}{tail}"
        )

    q2 = (
        f"Q2（Phase 31A Top-8 内生结构增益）：36d 对 28 维基线的净增量——{run_line('p34_lgbm_36d_res', 'LGBM')}；{run_line('p34_mlp_36d_res', 'MLP')}。"
        f"融合格 ``p34_blend_36d_res_regd`` 对 ``REGIME_D``：0.08% {_f(t2['cells']['p34_blend_36d_res_regd']['facts']['utc00_08'])} 对 {_f(t2['reference'][REGIME_D]['facts']['utc00_08'])}"
        f"（配对 {_signed(t2['bootstrap']['p34_blend_36d_res_regd - REGIME_D（连续 0.08%）']['point'])} [{_signed(t2['bootstrap']['p34_blend_36d_res_regd - REGIME_D（连续 0.08%）']['ci_low'])}, "
        f"{_signed(t2['bootstrap']['p34_blend_36d_res_regd - REGIME_D（连续 0.08%）']['ci_high'])}]{'，不含 0' if t2['bootstrap']['p34_blend_36d_res_regd - REGIME_D（连续 0.08%）']['excludes_zero'] else '，含 0'}）、"
        f"六时点中位 {_f(t2['cells']['p34_blend_36d_res_regd']['facts']['six_phase_median'])} / 最差 {_f(t2['cells']['p34_blend_36d_res_regd']['facts']['six_phase_min'])}、LOYO ΔSharpe {_signed(g['A']['loyo']['loyo_delta'])}（剔 {g['A']['loyo']['dropped_year']}）；"
        f"分支 A 六项 {g['A']['n_passed']} / 6（{'过线' if g['A']['passed'] else '不过线'}）。"
    )
    if diag:
        vc = diag["vol_corr"]
        pr = diag["partial_rank"]
        q3 = (
            f"Q3（``cs_vol_orth`` 打破 ``-vol_168h`` 坍缩）：|ρ(pred, vol_168h)| 截面中位——REGIME_D {vc[REGIME_D]['median_abs_rho']:.3f}、LGBM {vc['LGBM']['median_abs_rho']:.3f}、MLP {vc['MLP']['median_abs_rho']:.3f} → "
            f"``p34_lgbm_28d_vorth`` {vc['p34_lgbm_28d_vorth']['median_abs_rho']:.3f}、``p34_lgbm_36d_vorth`` {vc['p34_lgbm_36d_vorth']['median_abs_rho']:.3f}、``p34_mlp_36d_vorth`` {vc['p34_mlp_36d_vorth']['median_abs_rho']:.3f}、"
            f"融合格 ``p34_blend_36d_vorth_regd`` {vc['p34_blend_36d_vorth_regd']['median_abs_rho']:.3f}（下降 {vc[REGIME_D]['median_abs_rho'] - vc['p34_blend_36d_vorth_regd']['median_abs_rho']:.3f}，门槛 ≥ 0.30）；"
            f"控制 LGBM + MLP 后的 18 格偏秩相关中位 / 正格：``p34_blend_36d_vorth_regd`` {_f(pr['p34_blend_36d_vorth_regd']['full']['median'], '.4f')} / {pr['p34_blend_36d_vorth_regd']['full']['n_positive']}"
            f"（早期 {_f(pr['p34_blend_36d_vorth_regd']['early']['median'], '.4f')}、近期 {_f(pr['p34_blend_36d_vorth_regd']['recent']['median'], '.4f')}）；"
            f"与 REGIME_D 的日收益 |ρ| {_f(t2['cells']['p34_blend_36d_vorth_regd']['corr_regime_d'], '.3f')}、18 格预测相关中位 |ρ| {_f(diag['pairwise'][f'{REGIME_D}|p34_blend_36d_vorth_regd']['median_abs'], '.3f')}；"
            f"REGIME_D 最惨 10% 日（{t2['worst_days']['p34_blend_36d_vorth_regd']['n_days']} 天）累计净收益：参照 {_pct(t2['worst_days']['p34_blend_36d_vorth_regd']['reference_cum_return'])}、"
            f"vorth 融合 {_pct(t2['worst_days']['p34_blend_36d_vorth_regd']['candidate_cum_return'])}、70 / 30 叠加 {_pct(t2['worst_days']['p34_blend_regd_vorth_7030']['candidate_cum_return'])}"
            f"（改善 {_signed(t2['worst_days']['p34_blend_regd_vorth_7030']['improvement'], '+.4f')}）；2023 年夏普：REGIME_D {_f(t2['yearly'][REGIME_D]['years']['2023']['mean_sharpe'])}、"
            f"vorth 融合 {_f(t2['yearly']['p34_blend_36d_vorth_regd']['years']['2023']['mean_sharpe'])}、70 / 30 叠加 {_f(t2['yearly']['p34_blend_regd_vorth_7030']['years']['2023']['mean_sharpe'])}。"
            f"分支 B 机制体检 {g['B_standalone']['n_passed']} / 4、叠加准入 {g['B_overlay']['n_passed']} / 5 → 分支 B {'过线' if t2c['branches_passed']['B'] else '不过线'}。"
        )
    else:
        q3 = "Q3（cs_vol_orth 打破 -vol_168h 坍缩）：本轮没有做物理体检（extra_diagnostics=False），不可判定。"
    p = t3
    if p is None:
        q4 = "Q4（千 U 实盘就绪度与下一步）：本轮没有做 K_PAPER_V2_34 的现场核验。"
    else:
        q4 = (
            f"Q4（千 U 实盘就绪度与下一步）：离线模拟盘 v2 隔离包 ``K_PAPER_V2_34`` 五项 {p['n_passed']} / 5 → {'过线' if p['passed'] else '不过线'}；恒等式最大误差 {p['identity_worst']:.2e}（≤ 1e-10）。"
            f"Track 2C：{t2c['verdict']}（分支 A {'过线' if t2c['branches_passed']['A'] else '不过线'}、分支 B {'过线' if t2c['branches_passed']['B'] else '不过线'}；触发条件 `{t2c['trigger_rule']}`）。"
            # 返工 P1-1：现役 AI 路线文案按 t2c["triggered"] 渲染——触发即进入 Track 2C 的条件复核，不写死「不变」
            f"现役 ``Q_v3`` {'保持卫冕' if not t2c['triggered'] else '进入条件复核（见 Track 2C 节）'}；现役 AI 路线 ``C0-seq`` / ``REGIME_D`` {'不变' if not t2c['triggered'] else '进入 Track 2C 条件复核'}。"
        )
    return [q1, q2, q3, q4]


def render_p34(data: Mapping[str, Any]) -> str:
    t1a, t1b, t2, t2c, t3 = data["t1a"], data["t1b"], data["t2"], data["t2c"], data["t3"]
    diag = t2["diagnostics"]
    k1 = ce.Cell34.key(1000, PROFILE)
    lines = [
        f"# {STAGE}", "",
        f"- 生成时间 {data['created_at']}；Gate 1：**{ec.GATE_1_LABELS[data['gate_1']]}**{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}；封存核验：{'零越界（开发窗右端 ' + data['dev_end'] + '）' if data['sealed'] else '未通过'}；"
        f"配对 Bootstrap：{data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × {data['boot']['confidence']:.0%} 区间。",
        "- 只读已落盘产物重算，不重跑训练、不调参、不改任何阈值；每个格先过完成标记 + 三件套 + 明细 SHA-256 核验，读入后按登记方案（`docs/phase34_matrix.yaml`）核对。", "",
        "## 0. 一页决策摘要（四问直答）", "",
    ]
    lines += [f"{i + 1}. {text}" for i, text in enumerate(data["answers"])]
    verdicts = [
        ["`K_SC_EXEC34` AI 独立格（`skip_unaffordable`）", f"{t1a['gates']['p34_exec_skip_u']['n_passed']} / 5", "过线" if t1a['gates']['p34_exec_skip_u']['passed'] else "不过线"],
        ["`K_SC_EXEC34` AI 独立格（`skip_and_reallocate`）", f"{t1a['gates']['p34_exec_realloc_u']['n_passed']} / 5", "过线" if t1a['gates']['p34_exec_realloc_u']['passed'] else "不过线"],
        ["`K_SC_EXEC34` 联合 `Q_v3_perp` 四项", f"{t1b['gate']['n_passed']} / 4", "过线" if t1b['gate']['passed'] else "不过线"],
        ["`K_ORTH34_BRANCH_A`（36d 直接升级线）", f"{t2['gates']['A']['n_passed']} / 6", "过线" if t2['gates']['A']['passed'] else "不过线"],
        ["`K_ORTH34_BRANCH_B_STANDALONE`（机制体检）", f"{t2['gates']['B_standalone']['n_passed']} / 4", "过线" if t2['gates']['B_standalone']['passed'] else "不过线"],
        ["`K_ORTH34_BRANCH_B_OVERLAY`（叠加准入）", f"{t2['gates']['B_overlay']['n_passed']} / 5", "过线" if t2['gates']['B_overlay']['passed'] else "不过线"],
        ["`K_PAPER_V2_34`（离线模拟盘 v2 五项）", "—" if t3 is None or t3.get("unavailable") else f"{t3['n_passed']} / 5", "不可判定" if t3 is None or t3.get("unavailable") else ("过线" if t3['passed'] else "不过线")],
        ["Track 2C 条件联合复核", "—", t2c["verdict"]],
    ]
    lines += ["", "### 门禁总表", "", *cp33._table(("门禁", "通过项", "结论"), verdicts), ""]
    # ---- 1. 输入与核验 ----
    lines += ["## 1. 输入、封存与核验", "",
              f"- 消费的全部输入文件（{len(data['inputs'])} 份，SHA-256 取前 12 位）：", ""]
    lines += cp33._table(("文件", "SHA-256"), [[f"`{path}`", digest[:12]] for path, digest in sorted(data["inputs"].items())])
    bi = t1a["base_identity"]
    ff = t2["fast_fit"]
    pairs_text = ", ".join(f"{pair['name']} = {pair['verdict']}（pkl 比较 {pair['pkl_compared']}、{pair['pkl_n_differences']} 处不同；B / C 耗时 {pair['mode_b_seconds']:.1f} / {pair['mode_c_seconds']:.1f} 秒）"
                          for pair in ff["record"].get("pairs", []))
    head_text, dirty = str((ff["record"].get("code") or {}).get("head", ""))[:12], bool((ff["record"].get("code") or {}).get("dirty_tracked"))
    lines += ["", f"- 基准核对：`p34_exec_base` 受限档（$1k / $2k / $3k binance_usdm × 0.08% / 0.02% VIP0）与阶段三十三 `p33_ai_base_sc` 逐位相同（{bi['compared_values']:,} 个数值，最大绝对差 {bi['max_abs_diff']}）。",
              f"- TRADING_FAST_FIT 逐位对账（GPU 训练前置门禁）：总裁决 `{ff['record'].get('verdict')}`，两对 {pairs_text}；记录生成于提交 `{head_text}`（{'工作树有未提交改动' if dirty else '干净检出'}）；复核问题 {ff['problems'] or '无'}。",
              f"- 封存：各处登记的右端 {json.dumps(data['seal_right_boundaries'], ensure_ascii=False)}（≤ {data['dev_end']}）；T3 相关性参照：{json.dumps(t2['t3_reference'], ensure_ascii=False)[:300] if t2['t3_reference'] else '—'}。",
              f"- `REGIME_D` 参照明细核验状态：{t2['reference'][REGIME_D]['details_trust']}。", ""]
    # ---- 2. Track 1A ----
    lines += ["## 2. Track 1A · 千 U 执行五格（因果可执行预算守卫；预测 = BL_28_R1，规则 = R0_DEF + D 0.50）", "", "### 2.1 五格读数（跨集成组中位）", ""]
    rows = []
    for cell_id, f in t1a["cells"].items():
        c1, c2 = f["constrained"].get(ce.Cell34.key(1000, PROFILE), {}), f["constrained"].get(ce.Cell34.key(2000, PROFILE), {})
        c10 = f["constrained"].get(ce.Cell34.key(10000, PROFILE))
        rows.append([
            f"`{cell_id}`", f["affordability_mode"] or "（关闭）", _f(f["sharpe_continuous"]), _f(c1.get("sharpe", {}).get("0.0800%")), _f(c1.get("sharpe", {}).get("maker_002")),
            _f(c2.get("sharpe", {}).get("0.0800%")), _pct(c1.get("rejected_share", {}).get("0.0800%")), f"{c1.get('residual_hours', {}).get('0.0800%', float('nan')):.0f}",
            _f(f["six_phase"]["median"]), _f(f["six_phase"]["min"]), "—" if c10 is None else f"{c10['btc_skips']['0.0800%']:.0f} / {_f(c10['sharpe']['0.0800%'])}", f"{f['turnover_annual_continuous']:.1f}×",
        ])
    lines += cp33._table(("格", "守卫", "连续 0.08%", "$1k 0.08%", "$1k VIP0", "$2k 0.08%", "$1k 被拒占比", "$1k 残仓小时", "六时点中位", "最差", "$10k BTC 跳过 / 夏普", "年化换手"), rows)
    lines += ["", "### 2.2 `K_SC_EXEC34` AI 五项（候选对 `p34_exec_base`）", ""]
    for cell_id in EXEC_MODES:
        gate = t1a["gates"][cell_id]
        lines += [f"**{cell_id}**（`{gate['mode']}`）：{gate['n_passed']} / 5 → {'过线' if gate['passed'] else '不过线'}", "", *cp33._table(("检查项", "结论", "读数"), _gate_rows(gate)), ""]
    lines += [f"- 主 / 次模式机械选定：主 = `{t1a['primary']['primary_mode']}`（{t1a['primary']['primary_cell']}），次 = `{t1a['primary']['secondary_mode']}`；规则：{t1a['primary']['rule']}。", ""]
    lines += ["### 2.3 配对 Bootstrap（净夏普差 [90% 区间]）", ""]
    rows = [[name, cp33._ci(block)] for name, block in t2["bootstrap"].items() if name.split(" - ")[0] in EXEC_MODES]
    lines += cp33._table(("对照", "ΔSharpe"), rows) + [""]
    # ---- 3. Track 1B ----
    lines += ["## 3. Track 1B · 八场纯永续联合矩阵（`Q_v3_perp` + 执行守卫；3 组 × 0.08% Taker / 0.03% Maker / 0.02% VIP0 Maker）", ""]
    rows = []
    for rid, run in t1b["runs"].items():
        t08, mk, vip = run["tiers"]["0.0800%"], run["tiers"]["maker"], run["tiers"]["vip0"]
        ref = t1b["phase33_runs"].get(cp33.run_id_of(run["window"], "perp", int(run["capital"]), run["profile"]))
        ref08 = ref["tiers"]["0.0800%"] if ref else {}
        rows.append([f"`{rid}`", run["mode"], _f(t08["sharpe"]), _f(mk["sharpe"]), _f(vip["sharpe"]), _pct(t08["mdd"]), _pct(t08["ai_rejected_share"]),
                     f"{t08['ai_residual_hours']:.0f}" if t08["ai_residual_hours"] is not None else "—", _pct(t08["min_margin_ratio"]), f"{t08['deleverage']:.0f}" if t08["deleverage"] is not None else "—",
                     "—" if not ref08 else f"{_pct(ref08['ai_rejected_share'])} / {ref08['ai_residual_hours']:.0f} / {_f(ref08['sharpe'])}", f"{t08['identity_error']:.1e}"])
    lines += cp33._table(("场次", "模式", "0.08%", "0.03% Maker", "0.02% VIP0", "MDD", "AI 被拒占比", "AI 残仓小时", "最低保证金率", "降杠杆", "Phase 33 同格：被拒 / 残仓 / 夏普", "恒等式误差"), rows)
    lines += ["", f"### 3.1 `K_SC_EXEC34` 联合四项：{t1b['gate']['n_passed']} / 4 → {'过线' if t1b['gate']['passed'] else '不过线'}", "", *cp33._table(("检查项", "结论", "读数"), _gate_rows(t1b["gate"])), ""]
    # ---- 4. Track 2 ----
    lines += ["## 4. Track 2 · 第二代正交 AI（8 维内生结构特征 × `cs_vol_orth` 标签）", ""]
    lines += ["### 4.1 五场训练（21 折 × 9 种子；0.08% 基准档 / 0.15% 压力档 / 六时点 / 极差 / 换手）", ""]
    rows = []
    for code in ("LGBM", "MLP", *TRAINING_RUNS):
        f = t2["training_runs"][code]["facts"] if code in TRAINING_RUNS else t2["reference"][code]["facts"]
        pr = diag["partial_rank"].get(code) if diag else None  # LGBM / MLP 自己就是控制变量：偏秩相关无定义，不报
        rows.append([f"`{code}`", (t2["training_runs"][code]["label_mode"] + f" / {t2['training_runs'][code]['model']['n_features']} 维") if code in TRAINING_RUNS else "基线 28 维", _f(f["utc00_08"]), _f(f["utc00_15"]),
                     _f(f["six_phase_median"]), _f(f["six_phase_min"]), _pct(f["mdd"]), _f(f["seed_range"]), f"{f['ann_turnover']:.1f}×", _f(t2["corr_t3"][code], ".3f"),
                     _f(diag["vol_corr"][code]["median_abs_rho"], ".3f") if diag else "—", _f(pr["full"]["median"], ".4f") if pr else "—（控制变量）",
                     f"{pr['full']['n_positive']} / 18" if pr else "—"])
    lines += cp33._table(("对象", "标签 / 宽度", "0.08%", "0.15%", "六时点中位", "最差", "MDD", "极差", "换手", "|ρ| vs T3", "|ρ(pred, vol)|", "偏秩相关中位", "偏秩正格"), rows)
    lines += ["", "### 4.2 四个零重训融合格（规则 = REGIME_D；连续 0.08% / 0.15% / 0.02% VIP0 + $1k / $2k binance_usdm）", ""]
    rows = []
    for code in (REGIME_D_ID, *t2["cells"]):
        if code == REGIME_D_ID:
            f = t2["reference"][REGIME_D]["facts"]
            rows.append([f"`{code}`（参照）", "—", _f(f["utc00_08"]), _f(f["utc00_15"]), _f(f["six_phase_median"]), _f(f["six_phase_min"]), _pct(f["mdd"]), f"{f['ann_turnover']:.1f}×", _f(t2["corr_t3"][REGIME_D], ".3f"), "—", "—", "—", "—"])
            continue
        c = t2["cells"][code]
        f, caps = c["facts"], c["constrained"]
        k1v, k2v = caps.get(k1, {}), caps.get(ce.Cell34.key(2000, PROFILE), {})
        rows.append([f"`{code}`", c["branch"], _f(f["utc00_08"]), _f(f["utc00_15"]), _f(f["six_phase_median"]), _f(f["six_phase_min"]), _pct(f["mdd"]), f"{f['ann_turnover']:.1f}×", _f(c["corr_t3"], ".3f"),
                     _f(c["corr_regime_d"], ".3f"), _f(k1v.get("0.0800%", {}).get("sharpe")), _f(k2v.get("0.0800%", {}).get("sharpe")), _pct(k1v.get("0.0800%", {}).get("rejected_share"))])
    lines += cp33._table(("格", "判定分支", "连续 0.08%", "0.15%", "六时点中位", "最差", "MDD", "换手", "|ρ| vs T3", "|ρ| vs REGIME_D", "$1k 0.08%", "$2k 0.08%", "$1k 被拒占比"), rows)
    if diag:
        lines += ["", "### 4.3 物理体检 ①：预测与 `vol_168h` 的截面 Spearman（逐时点算 → 每组中位 → 跨组中位）", ""]
        rows = [[f"`{code}`", _f(vc["median_rho"], ".3f"), _f(vc["median_abs_rho"], ".3f"), _f(vc["mean_rho"], ".3f"), _f(vc["abs_of_median_signed"], ".3f"), str(sum(item["n_timestamps"] for item in vc["by_group"].values()) // 3)]
                for code, vc in diag["vol_corr"].items()]
        lines += cp33._table(("对象", "ρ 中位（带号）", "|ρ| 中位", "ρ 均值", "|组中位| 的跨组中位", "每组时点数"), rows)
        lines += ["", "### 4.4 物理体检 ②：全对象 18 格（3 组 × 6 时点）两两预测相关的中位（上三角；对角为 1）", ""]
        order = diag["pairwise_order"]
        short = {code: code.replace("p34_", "").replace("p23_", "") for code in order}
        rows = []
        for a in order:
            row = [f"`{short[a]}`"]
            for b in order:
                if a == b:
                    row.append("1")
                elif f"{a}|{b}" in diag["pairwise"]:
                    row.append(_f(diag["pairwise"][f"{a}|{b}"]["median"], ".2f"))
                else:
                    row.append(_f(diag["pairwise"][f"{b}|{a}"]["median"], ".2f"))
            rows.append(row)
        lines += cp33._table(("对象", *[short[b] for b in order]), rows)
        lines += ["", "### 4.5 物理体检 ③：控制 `p23_lgbm_base_v2 + p23_mlp_base_v2` 后对 `y_res` 的 18 格偏秩相关（每格 = 逐时点均值；另报 18 格中位与正格数）", ""]
        rows = [[f"`{code}`", _f(pr["full"]["median"], ".4f"), f"{pr['full']['n_positive']} / 18", _f(pr["early"]["median"], ".4f"), f"{pr['early']['n_positive']}", _f(pr["recent"]["median"], ".4f"), f"{pr['recent']['n_positive']}",
                 _f(np.mean([cell["raw_rank_ic"] for cell in pr["cells"].values()]), ".4f")] for code, pr in diag["partial_rank"].items()]
        lines += cp33._table(("探针", "全窗中位", "正格", "早期中位", "正格", "近期中位", "正格", "原始 RankIC 均值"), rows)
        lines += ["", f"- 样本行（每组）：{json.dumps(t2['n_rows'])}；偏秩相关定义：{diag['partial_rank'][REGIME_D]['definition']}。", ""]
    lines += ["### 4.6 REGIME_D 最惨 10% 错单日与逐年夏普 / LOYO", ""]
    rows = [[f"`{code}`", str(wd["n_days"]), _pct(wd["reference_cum_return"]), _pct(wd["candidate_cum_return"]), _signed(wd["improvement"], "+.4f"), _f(t2["yearly"][code]["years"]["2023"]["mean_sharpe"]),
             _signed(t2["loyo"][code]["loyo_delta"]) if code in t2["loyo"] else "—", str(t2["loyo"][code]["dropped_year"]) if code in t2["loyo"] else "—"]
            for code, wd in t2["worst_days"].items()]
    lines += cp33._table(("对象", "天数", "参照累计", "候选累计", "改善", "2023 夏普", "LOYO ΔSharpe（剔最大年）", "剔除年"), rows)
    rows = []
    for code in (REGIME_D, "LGBM", "MLP", *TRAINING_RUNS, *t2["cells"]):
        yl = t2["yearly"][code]
        rows.append([f"`{code}`", *[_f(yl["years"][str(year)]["mean_sharpe"]) for year in cp32.YEARS], _f(min(item["mean_sharpe"] for item in yl["loyo"].values()))])
    lines += ["", "逐年净夏普（三组均值日收益；2021 为 3 ~ 12 月、2026 为 1 ~ 5 月）：", ""] + cp33._table(("对象", *[str(year) for year in cp32.YEARS], "LOYO 最差"), rows)
    lines += ["", "### 4.7 三张门槛逐项", ""]
    for key, name in (("A", "`K_ORTH34_BRANCH_A`（`p34_blend_36d_res_regd` 对 REGIME_D）"), ("B_standalone", "`K_ORTH34_BRANCH_B_STANDALONE`（`p34_blend_36d_vorth_regd` 机制体检）"), ("B_overlay", "`K_ORTH34_BRANCH_B_OVERLAY`（`p34_blend_regd_vorth_7030` 对 REGIME_D）")):
        gate = t2["gates"][key]
        lines += [f"**{name}**：{gate['n_passed']} / {gate['n_checks']} → {'过线' if gate['passed'] else '不过线'}", "", *cp33._table(("检查项", "结论", "读数"), _gate_rows(gate)), ""]
    lines += ["### 4.8 配对 Bootstrap（净夏普差 [90% 区间]；「跨零」= 区间含 0）", ""]
    rows = [[name, cp33._ci(block)] for name, block in t2["bootstrap"].items() if name.split(" - ")[0] not in EXEC_MODES]
    lines += cp33._table(("对照", "ΔSharpe"), rows)
    if diag:
        pool = diag["dsr"]
        lines += ["", "### 4.9 DSR 试验池更新（只计本阶段及更早入库的运行）", "",
                  f"- 纳入 {pool['n_runs']} 场、`n_raw` {pool['n_raw']}、`N_eff` {pool['n_eff']:.4f}（登记对照 {pool['n_eff_mark']}：{'突破' if pool['n_eff_above_mark'] else '没有突破'}）、`sr_var_daily` {pool['sr_var_daily']:.3e}、"
                  f"期望最大夏普（年化）按 `n_raw` {pool['expected_max_sr']['n_raw']['annual']:.4f} / 按 `N_eff` {pool['expected_max_sr']['n_eff']['annual']:.4f}；"
                  f"本阶段入库训练场 {pool['p34_runs_in_scan']}；逐阶段 {json.dumps([(block['phase'], block['n_runs'], block['n_trials']) for block in pool['by_phase']], ensure_ascii=False)}。"]
    # ---- 5. Track 2C ----
    grid_text = [f"{item['window']} ${item['capital']} {item['profile']}" for item in t2c["grid"]]
    lines += ["", "## 5. 条件触发 Track 2C", "", f"- 触发条件 `{t2c['trigger_rule']}`：分支 A {'过线' if t2c['branches_passed']['A'] else '不过线'}、分支 B {'过线' if t2c['branches_passed']['B'] else '不过线'} → **{t2c['verdict']}**；"
              f"叠加 Track 1 的 `affordability_mode` = `{t2c['affordability_mode']}`（Track 1 {'过线取主模式' if t2c['affordability_mode'] else '未过线，守卫关闭'}）；登记网格 {grid_text}。"]
    if t2c["triggered"]:
        rows = [[f"`{rid}`", run["window"], f"${int(run['capital']):,}", run["mode"] or "（关闭）", _f(run["tiers"]["0.0800%"]["sharpe"]), _f(run["tiers"]["vip0"]["sharpe"]), _pct(run["tiers"]["0.0800%"]["mdd"]),
                 _pct(run["tiers"]["0.0800%"]["ai_rejected_share"]), f"{run['tiers']['0.0800%']['ai_residual_hours']:.0f}"] for rid, run in t2c["runs"].items()]
        lines += ["", *cp33._table(("场次", "窗", "资金", "守卫", "0.08%", "0.02% VIP0", "MDD", "AI 被拒占比", "AI 残仓小时"), rows)]
    lines += [""]
    # ---- 6. Track 3 ----
    lines += ["## 6. Track 3 · 离线模拟盘 v2（`K_PAPER_V2_34` 五项现场核验）", ""]
    if t3 is None:
        lines += ["- 本轮没有做现场核验。", ""]
    elif t3.get("unavailable"):
        lines += [f"- 不可判定：{t3['reason']}", ""]
    else:
        lines += [f"**结论：{t3['n_passed']} / 5 → {'过线' if t3['passed'] else '不过线'}**（冒烟工作区 `{t3['smoke_root']}`，不入库）", "", *cp33._table(("检查项", "结论", "读数"), _gate_rows(t3)), ""]
        rows = []
        for name, item in t3["smokes"].items():
            rows.append([f"`{name}`", " + ".join(item["legs_enabled"]), f"${item['capital']:,.0f}", str(item["n_hours"]), f"{item['identity_max_abs_error']:.2e}", "是" if item["replay_booked"]["idempotent"] else "否",
                         " / ".join("拒" if item["tamper"][key] else "未拒" for key in ("chain_1_byte_refused", "replay_refused", "frozen_member_1_byte_refused", "changed_config_refused")),
                         _f(item["maker_fill_rate_b"], ".3f"), f"`{item['last_hash'][:16]}…`", item["train_max_ts"][0][:10] + f" < {item['sealed_from'][:10]}"])
        lines += cp33._table(("模板", "腿", "资金", "回放小时", "恒等式最大误差", "--replay-booked 幂等", "篡改拦截：账本 1 字节 / 重放 / 冻结成员 1 字节 / 改配置", "B 账 Maker 成交率", "链尾哈希", "训练窗右端 < 封存起点"), rows)
        lines += ["", f"- 哈希链记录数 = 回放小时数（各 {next(iter(t3['smokes'].values()))['n_hours']}）；守卫模式 `skip_and_reallocate`（两份模板）与逐币离散档 `binance_usdm` 经 `exchange_filters` 裁决；A 账 = 0.08% Taker 逐币离散、B 账 = 0.02% VIP0 触价回退 Maker 逐币离散。", ""]
    lines += ["## 7. 结论", ""]
    passed_any = t2c["branches_passed"]["A"] or t2c["branches_passed"]["B"] or t1b["gate"]["passed"] or any(gate["passed"] for gate in t1a["gates"].values())         or (t3 is not None and not t3.get("unavailable") and bool(t3["passed"]))
    lines += [
        f"- 千 U 执行：`K_SC_EXEC34` AI 独立格 {'过线' if any(g['passed'] for g in t1a['gates'].values()) else '不过线'}、联合四项 {'过线' if t1b['gate']['passed'] else '不过线'}；主模式 `{t1a['primary']['primary_mode']}` 只是机械选定的较好者，"
        f"{'可以' if t1b['gate']['passed'] else '不足以'}作为 `Q_v3_perp` 千 U 执行的新默认（是否设为默认留研发团队裁定）。",
        f"- 第二代正交 AI：分支 A {t2['gates']['A']['n_passed']} / 6、分支 B 机制体检 {t2['gates']['B_standalone']['n_passed']} / 4 + 叠加准入 {t2['gates']['B_overlay']['n_passed']} / 5；{'有分支过线，Track 2C 已复核' if t2c['triggered'] else '没有分支过线，Track 2C 未触发（零运行）'}；现役路线 `C0-seq` / `REGIME_D` 保留。",
        f"- 离线模拟盘 v2：{_gate_line('K_PAPER_V2_34', t3)}；只做离线合成行情验证，不构成任何实盘前瞻证据。",
        "- 全部新开关默认仍关闭（`trading.affordability_mode` / `window.xsec_struct_features` / `window.label_mode: cs_vol_orth`），关闭时阶段九 ~ 三十三已入库结果逐字节复现；本报告只描述、不提名；封存盲测集与实盘前瞻封存区零读取。",
    ]
    if not passed_any:
        lines.append("- 本轮没有任何门禁过线：不建议把任何候选设为新默认；千 U 执行的残仓小时距 70% 门槛的缺口与 36d / vorth 的读数都列在上文，供研发团队裁定下一步。")
    return "\n".join(lines) + "\n"


__all__ = [
    "STAGE", "OUT_DIR", "MATRIX_YAML", "EXEC_MATRIX_PATH", "FAST_FIT_PARITY_PATH", "T2C_MATRIX_PATH", "load_matrix", "run_id_of", "registry_requirements", "registry_problems", "load_exec_cells",
    "exec_facts", "gate_exec_ai", "primary_mode", "base_identity_vs_phase33", "expected_runs", "exec_matrix_problems", "load_exec_matrix", "gate_exec_joint", "training_run_problems",
    "load_training_runs", "orth_cell_problems", "load_orth_cells", "load_reference", "daily_abs_corr", "worst_days_improvement", "gate_orth_branch_a", "gate_orth_b_standalone",
    "gate_orth_b_overlay", "orth_predictions", "vol_correlation", "pairwise_corr_18", "partial_rank_18", "fast_fit_problems", "dsr_pool", "orth_diagnostics",
    "track2c", "build_p34_report", "render_p34",
]
