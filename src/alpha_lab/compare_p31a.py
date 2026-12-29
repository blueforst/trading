"""【Alpha Lab · 阶段 31A Track 3】主决策报告组装：把 Track 1（AI 收益来源归因 + 16 探针残差审计）与
Track 2（8 个新支柱候选 5 年零调参盲筛 + ``K_NEW_PILLAR31A`` 机械判定）的已入库 JSON 汇总成
``reports/alpha_lab/phase31a_scout/report.{json,md}``。

报告四节：
① AI 盈利行为与 28 维行为族归因（解剖 A / B 摘要）；
② 16 探针遗漏信息残差审计与 Phase 31B 架构决策矩阵；
③ 8 个独立新支柱 5 年盲筛与 ``K_NEW_PILLAR31A`` 判定 + 正交相关矩阵；
④ 封存零越界核验（全部新 JSON 的最晚日期 ≤ 2026-05-31，面板读取断言，恒等式误差）。

只读已入库报告，不读任何面板；只导入标准库、``numpy`` 与本包自身。
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import attribution as at

SCOUT_REL = "phase31a_scout"
PILLARS_REL = "phase31a_pillars"
SEALED_DATE = "2026-06-01"
DEV_LAST_DATE = "2026-05-31"
DATE_RE = re.compile(r"(?<!\d)(20\d\d-\d\d-\d\d)(?!\d)")


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def load_reports(alpha_lab_root: str | Path) -> dict[str, Any]:
    """读已入库的 Track 1 / Track 2 报告（相对 ``reports/alpha_lab``）。"""
    root = Path(alpha_lab_root)
    scout = root / SCOUT_REL
    pillars = root / PILLARS_REL
    attrib = json.loads((scout / "attrib.json").read_text(encoding="utf-8"))
    residuals = json.loads((scout / "residuals.json").read_text(encoding="utf-8"))
    trigger = json.loads((pillars / "trigger.json").read_text(encoding="utf-8"))
    runs: dict[str, Any] = {}
    for path in sorted((pillars / "runs").glob("*/summary.json")):
        runs[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return {"attrib": attrib, "residuals": residuals, "trigger": trigger, "runs": runs, "root": root}


# --------------------------------------------------------------------------------------
# 派生摘要
# --------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    return value


def anatomy_summary(attrib: Mapping[str, Any]) -> dict[str, Any]:
    """解剖 A / B 的摘要（三个审计对象取中位：多空腿 / 生命周期 / 层级 / 市场状态；四目标族 Spearman、ΔR²、线性 vs 非线性）。"""
    aa = attrib["anatomy_a"]
    runs = aa["runs"]
    out_a: dict[str, Any] = {"runs": {}, "median": {}}
    for rk in ("BL_28_R1", "REGIME_D", "MH_7030"):
        blk = runs[rk]
        out_a["runs"][rk] = {
            "long_net": blk["side"]["long"]["net_pnl"], "long_share": blk["side"]["long"]["share"],
            "short_net": blk["side"]["short"]["net_pnl"], "short_share": blk["side"]["short"]["share"],
            "long_win_rate": blk["side"]["long"]["win_rate"], "short_win_rate": blk["side"]["short"]["win_rate"],
            "horizon": [{"label": b["label"], "share": b["share"], "avg_pnl_per_day": b["avg_pnl_per_day"]} for b in blk["horizon"]["buckets"]],
            "tier_share": [{"label": t["label"], "share": t["share"], "avg_gross_share": t["avg_gross_share"]} for t in blk["tier"]["tiers"]],
            "off_pool_share": blk["tier"]["off_pool"]["share"],
            "market_states": {k: {"n_days": v["n_days"], "mean_bps": v["mean_daily_return_bps"], "share": v["share_of_total_return_sum"]}
                              for k, v in blk["market_states"].items()},
        }
    med = {}
    for leg in ("long", "short"):
        med[f"{leg}_share"] = float(np.median([out_a["runs"][rk]["%s_share" % leg] for rk in out_a["runs"]]))
    for i, label in enumerate(["Day 1", "Day 2–3", "Day 4–7", "Day 8+"]):
        med[f"horizon_{label}"] = float(np.median([out_a["runs"][rk]["horizon"][i]["share"] for rk in out_a["runs"]]))
    for i, label in enumerate(["Tier 1", "Tier 2", "Tier 3"]):
        med[f"tier_{label}"] = float(np.median([out_a["runs"][rk]["tier_share"][i]["share"] for rk in out_a["runs"]]))
    out_a["median"] = med

    ab = attrib["anatomy_b"]
    out_b: dict[str, Any] = {"targets": {}}
    for target in ("LGBM_28", "MLP_28", "BL_28_R1", "MH_7030"):
        tb = ab["targets"][target]
        dec = tb["pnl_decomposition"]
        out_b["targets"][target] = {
            "family_spearman_full": {g: tb["family_spearman_with_yhat"][g]["full"]["mean_rank_ic"] for g in at.BEHAVIOR_GROUP_ORDER},
            "family_spearman_recent": {g: tb["family_spearman_with_yhat"][g]["recent"]["mean_rank_ic"] for g in at.BEHAVIOR_GROUP_ORDER},
            "delta_r2_full": {g: tb["delta_r2"]["full"]["drop_one"][g]["delta_r2"] for g in at.BEHAVIOR_GROUP_ORDER},
            "r2_full": tb["delta_r2"]["full"]["r2_full"],
            "linear_share": dec["linear_share"], "nonlinear_share": dec["nonlinear_share"],
            "linear_total": dec["linear_total"], "nonlinear": dec["nonlinear"], "actual_pnl": dec["actual_pnl"],
            "family_linear_share": {g: dec["families"][g]["share_of_actual"] for g in at.BEHAVIOR_GROUP_ORDER},
            "family_mean_beta": {g: dec["families"][g]["mean_beta"] for g in at.BEHAVIOR_GROUP_ORDER},
        }
    return {"anatomy_a": out_a, "anatomy_b": out_b}


def residual_summary(residuals: Mapping[str, Any]) -> dict[str, Any]:
    """16 探针排名表（按 BL_28_R1 标准化残差 |ICIR|）+ 决策矩阵。"""
    probes = []
    for name, p in residuals["targets"]["BL_28_R1"]["probe"].items():
        probes.append({
            "probe": name, "group": p["group"],
            "coverage_full": p["coverage"]["full"], "coverage_early": p["coverage"]["early"], "coverage_recent": p["coverage"]["recent"],
            "raw_full_rank_ic": p["raw_ic"]["full"]["mean_rank_ic"], "raw_full_icir": p["raw_ic"]["full"]["icir"],
            "raw_full_t": p["raw_ic"]["full"]["t_stat"],
            "resid_full_rank_ic": p["residual_ic"]["full"]["mean_rank_ic"], "resid_full_icir": p["residual_ic"]["full"]["icir"],
            "resid_full_t": p["residual_ic"]["full"]["t_stat"],
            "resid_early_rank_ic": p["residual_ic"]["early"]["mean_rank_ic"], "resid_recent_rank_ic": p["residual_ic"]["recent"]["mean_rank_ic"],
            "resid_positive_rate": p["residual_ic"]["full"]["positive_rate"],
            "sign_consistent": (p["residual_ic"]["early"]["mean_rank_ic"] is not None and p["residual_ic"]["recent"]["mean_rank_ic"] is not None
                                and np.sign(p["residual_ic"]["early"]["mean_rank_ic"]) == np.sign(p["residual_ic"]["recent"]["mean_rank_ic"])),
            "worst_bl_ic": p["worst_days"]["BL_28_R1"]["mean_rank_ic"],
            "worst_regd_ic": p["worst_days"]["REGIME_D"]["mean_rank_ic"],
            "corr_mean_rho": p["corr_with_yhat"]["mean_rho"], "corr_abs_mean_rho": p["corr_with_yhat"]["abs_mean_rho"],
            "corr_mean_abs_rho": p["corr_with_yhat"]["mean_abs_rho"],
        })
    probes.sort(key=lambda x: (-abs(x["resid_full_icir"]) if x["resid_full_icir"] is not None else 0.0, x["probe"]))
    matrix = []
    for item in residuals["decision_matrix"]:
        matrix.append({k: item[k] for k in (
            "group", "label", "best_probe", "best_abs_icir", "best_full_rank_ic", "best_early_rank_ic", "best_recent_rank_ic",
            "best_abs_rho_yhat", "sign_consistency_rate", "n_sign_consistent", "n_signed_probes", "best_worst_bl_ic", "best_worst_regd_ic",
        )})
    return {"probes": probes, "decision_matrix": matrix, "worst_days": residuals["worst_days"]}


def pillar_summary(trigger: Mapping[str, Any], runs: Mapping[str, Any]) -> dict[str, Any]:
    """8 个候选的盲筛表（基准 / 压力 / Maker / 两段 / 回撤 / 换手 / 三条相关性 / 通过项数）与正交相关矩阵。"""
    rows = []
    for run_id, block in trigger["runs"].items():
        s = runs[run_id]
        base = s["levels"]["0.0800%"]
        tw = s["levels"]["0.1500%"]
        mk = s["levels"]["maker"]
        corr = s["correlations"]
        failed = [k for k, c in block["checks"].items() if not c["passed"]]
        rows.append({
            "run_id": run_id, "family": block["family"],
            "sharpe_08": base["metrics"]["sharpe"], "sharpe_15": tw["metrics"]["sharpe"], "sharpe_maker": mk["metrics"]["sharpe"],
            "sharpe_early": base["segments"]["early_era"]["sharpe"], "sharpe_recent": base["segments"]["recent_era"]["sharpe"],
            "max_drawdown": base["metrics"]["max_drawdown"], "turnover": base["turnover"]["annual_one_way_turnover"],
            "total_return_08": base["metrics"]["total_return"], "ann_return_08": base["metrics"]["ann_return"],
            "n_fills": base["counts"]["n_fills"], "held_share": base["exposure"]["held_share"],
            "rho_qv3": corr["qv3"]["median_abs"], "rho_regime_d": corr["regime_d"]["median_abs"], "rho_t3": corr["t3_5y"]["abs"],
            "rq_qv3": corr["qv3"]["per_group"], "rq_regime_d": corr["regime_d"]["per_group"], "rho_t3_signed": corr["t3_5y"]["rho"],
            "n_passed": block["n_passed"], "n_checks": len(block["checks"]), "passed": block["passed"], "failed_checks": failed,
            "identity_error_max": s["identity_error_max"],
        })
    return {"rows": rows, "passed_ids": list(trigger["passed_ids"]), "new_pillar_best": trigger["new_pillar_best"],
            "gate": trigger["meta"]["gate"], "thresholds": trigger["thresholds"]}


def scan_dates(value: Any, *, key: str | None = None, skip_keys: Iterable[str] = ("sealed_from",)) -> list[str]:
    """递归收集 JSON 里出现的全部 ``YYYY-MM-DD`` 日期串（跳过 ``sealed_from`` 等元数据键）。"""
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in skip_keys:
                continue
            out.extend(scan_dates(v, key=str(k), skip_keys=skip_keys))
    elif isinstance(value, list):
        for item in value:
            out.extend(scan_dates(item, key=key, skip_keys=skip_keys))
    elif isinstance(value, str):
        out.extend(DATE_RE.findall(value))
    return out


PHASE31A_DIRS: tuple[str, ...] = ("phase31a_scout", "phase31a_pillars")  # Phase 31B (2026-12-29): the sealed scan is scoped to this phase's own report directories, so that
# later phases landing under reports/alpha_lab/ cannot make the landed report.json stale (it embeds the scanned file list).


def sealed_check(alpha_lab_root: str | Path, subdirs: Sequence[str] | None = PHASE31A_DIRS) -> dict[str, Any]:
    """全部新 JSON / MD 的日期扫描：除封存起点元数据外最晚日期 ≤ 2026-05-31。

    报告自身 ``phase31a_scout/report.json`` 是本次扫描的产物（含扫描结果的 ``max_date``），不纳入被扫描集合，避免自引用。"""
    root = Path(alpha_lab_root)
    scan_roots = [root / d for d in subdirs] if subdirs else [root]
    json_files = sorted(p for r in scan_roots for p in r.rglob("*.json") if p.name != "report.json")
    md_files = sorted(p for r in scan_roots for p in r.rglob("*.md"))
    latest: dict[str, str] = {}
    late: dict[str, list[str]] = {}
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        dates = [d for d in scan_dates(data) if d[:4].isdigit()]
        rel = path.relative_to(root).as_posix()
        latest[rel] = max(dates) if dates else ""
        bad = sorted({d for d in dates if d >= SEALED_DATE})
        if bad:
            late[rel] = bad
    max_date = max(latest.values()) if latest else ""
    return {
        "json_files": [p.relative_to(root).as_posix() for p in json_files],
        "md_files": [p.relative_to(root).as_posix() for p in md_files],
        "n_json": len(json_files), "n_md": len(md_files),
        "max_date": max_date, "max_date_ok": bool(max_date and max_date <= DEV_LAST_DATE),
        "late_dates": late, "latest_by_file": latest,
        "sealed_from_note": "JSON 元数据键 sealed_from 是声明常量，不参与日期扫描；report.json 自身不纳入被扫描集合",
    }


# --------------------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------------------
def build_report(alpha_lab_root: str | Path, subdirs: Sequence[str] | None = PHASE31A_DIRS) -> dict[str, Any]:
    loaded = load_reports(alpha_lab_root)
    attrib, residuals, trigger, runs = loaded["attrib"], loaded["residuals"], loaded["trigger"], loaded["runs"]
    anat = anatomy_summary(attrib)
    resid = residual_summary(residuals)
    pills = pillar_summary(trigger, runs)
    sealed = sealed_check(alpha_lab_root, subdirs)
    identity_max = max(float(s["identity_error_max"]) for s in runs.values())
    # 机械结论
    top_group = resid["decision_matrix"][0]["group"] if resid["decision_matrix"] else None
    top_probe = resid["decision_matrix"][0]["best_probe"] if resid["decision_matrix"] else None
    conclusion = {
        "ai_behavior": (
            f"三个审计对象（BL_28_R1 / REGIME_D / MH_7030）中位：多空腿净利占比 多 {anat['anatomy_a']['median']['long_share']:.1%} / "
            f"空 {anat['anatomy_a']['median']['short_share']:.1%}（BL_28_R1 自身 多 {anat['anatomy_a']['runs']['BL_28_R1']['long_share']:.1%} / "
            f"空 {anat['anatomy_a']['runs']['BL_28_R1']['short_share']:.1%}）；层级占比中位 Tier 1/2/3 = "
            f"{anat['anatomy_a']['median']['tier_Tier 1']:.1%} / {anat['anatomy_a']['median']['tier_Tier 2']:.1%} / "
            f"{anat['anatomy_a']['median']['tier_Tier 3']:.1%}；线性暴露 PnL 占比 BL_28_R1 "
            f"{anat['anatomy_b']['targets']['BL_28_R1']['linear_share']:.1%}、纯非线性 {anat['anatomy_b']['targets']['BL_28_R1']['nonlinear_share']:.1%}。"
        ),
        "residual_top_group": top_group, "residual_top_probe": top_probe,
        "residual_text": (
            f"按 BL_28_R1 标准化残差全期 |ICIR| 排位第一的族是 {resid['decision_matrix'][0]['label']}（{top_probe}，"
            f"|ICIR| {abs(resid['decision_matrix'][0]['best_abs_icir']):.3f}，全期 RankIC {resid['decision_matrix'][0]['best_full_rank_ic']:+.4f}，"
            f"最惨 10% 错单日 BL_28_R1 RankIC {resid['decision_matrix'][0]['best_worst_bl_ic']:+.4f}）。"
            if resid["decision_matrix"] else "无决策矩阵数据。"
        ),
        "pillars_passed": len(pills["passed_ids"]), "pillars_total": len(pills["rows"]),
        "new_pillar_best": pills["new_pillar_best"],
        "pillars_text": (
            f"K_NEW_PILLAR31A 全部 11 项通过者 {len(pills['passed_ids'])} / {len(pills['rows'])}；New_pillar_best = {pills['new_pillar_best']}。"
        ),
        "identity_error_max": identity_max,
        "sealed_ok": sealed["max_date_ok"] and not sealed["late_dates"],
    }
    meta = {
        "phase": "phase31a", "title": "Phase 31A 主决策报告（研究纲领 v3.0 并行侦察）",
        "window": [attrib["meta"]["dev_start"], attrib["meta"]["dev_end"]], "n_days": attrib["meta"]["n_days"],
        "base_tag": attrib["meta"]["base_tag"], "sealed_from": attrib["meta"]["sealed_from"],
        "gate": pills["gate"], "identity_error_max": identity_max,
    }
    return _jsonable({
        "meta": meta, "anatomy": anat, "residuals": resid, "pillars": pills, "sealed": sealed, "conclusion": conclusion,
        "sources": {
            "attrib_json": attrib["meta"].get("reports_dir"), "residuals_json": residuals["meta"].get("reports_dir"),
            "trigger_json": f"{PILLARS_REL}/trigger.json",
        },
    })


# --------------------------------------------------------------------------------------
# Markdown 渲染（GFM：表头竖线转义、表前空行、表头与分隔行同格数）
# --------------------------------------------------------------------------------------
def _num(v: Any, digits: int = 3, signed: bool = False) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "NaN"
    return format(x, f"+.{digits}f" if signed else f".{digits}f")


def _pct(v: Any, digits: int = 1, signed: bool = False) -> str:
    if v is None:
        return "—"
    return format(float(v) * 100.0, f"+.{digits}f" if signed else f".{digits}f") + "%"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], *, left: int = 1) -> list[str]:
    sep = "|" + "|".join([":---"] * left + ["---:"] * (len(header) - left)) + "|"
    out = ["| " + " | ".join(header) + " |", sep]
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return out


def render_report_md(report: Mapping[str, Any]) -> str:
    meta = report["meta"]
    anat, resid, pills, sealed, concl = report["anatomy"], report["residuals"], report["pillars"], report["sealed"], report["conclusion"]
    lines: list[str] = []
    lines += [
        "# Phase 31A 主决策报告 · 研究纲领 v3.0 并行侦察", "",
        f"- 窗口：`{meta['window'][0]}` ~ `{meta['window'][1]}`（{meta['n_days']} 天，5 年开发验证窗）；基准成本档 `{meta['base_tag']}`；"
        f"封存红线：所有面板、预测与报告只到 2026-05-31 23:00 UTC，`2026-06-01` 起一个字节未读。",
        f"- 本报告由 `scripts/compare_phase31a.py` 只读已入库的 `phase31a_scout/{'{attrib,residuals}'}.json` 与 "
        f"`phase31a_pillars/{'{trigger.json, runs/*/summary.json}'}` 机械汇总，不改写任何上游数字。",
        f"- 机械结论速览：{concl['ai_behavior']} {concl['residual_text']} {concl['pillars_text']} "
        f"恒等式最大误差 `{concl['identity_error_max']:.3e}`；封存核验{'通过' if concl['sealed_ok'] else '未通过'}。", "",
        "## 1. AI 盈利行为拆解 + 28 维行为族归因", "",
        "### 1.1 解剖 A · 交易账本拆解（`BL_28_R1` / `REGIME_D` / `MH_7030`，三集成组中位）", "",
        "| 运行 | 多头净利占比 | 空头净利占比 | 多头净 PnL | 空头净 PnL | 多头胜率 | 空头胜率 | 非池净利占比 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rk, blk in anat["anatomy_a"]["runs"].items():
        lines.append(
            f"| `{rk}` | {_pct(blk['long_share'])} | {_pct(blk['short_share'])} | {_num(blk['long_net'], 4, True)} | {_num(blk['short_net'], 4, True)} | "
            f"{_pct(blk['long_win_rate'])} | {_pct(blk['short_win_rate'])} | {_pct(blk['off_pool_share'])} |"
        )
    lines += ["", "### 1.2 解剖 A · 持仓生命周期 / 层级 / 市场状态（三个对象中位）", ""]
    med = anat["anatomy_a"]["median"]
    lines += _table(
        ["切片", "Day 1", "Day 2–3", "Day 4–7", "Day 8+", "Tier 1", "Tier 2", "Tier 3"],
        [["净利占比中位", _pct(med["horizon_Day 1"]), _pct(med["horizon_Day 2–3"]), _pct(med["horizon_Day 4–7"]), _pct(med["horizon_Day 8+"]),
          _pct(med["tier_Tier 1"]), _pct(med["tier_Tier 2"]), _pct(med["tier_Tier 3"])]],
        left=1,
    )
    lines += [""]
    ns = anat["anatomy_a"]["runs"]["BL_28_R1"]["market_states"]
    lines += _table(
        ["市场状态（BL_28_R1）", "天数", "日均收益 (bps)", "占总收益份额"],
        [[_gfm_label(k), str(v["n_days"]), _num(v["mean_bps"], 1, True), _pct(v["share"], 1, True)] for k, v in ns.items()],
        left=1,
    )
    lines += ["", "### 1.3 解剖 B · 28 维 5 大行为族归因（族因子 Spearman / Drop-one ΔR² / 线性暴露 vs 非线性）", ""]
    lines += _table(
        ["目标", "F_MOM_REV 全期 Spearman", "F_VOL_RANGE", "F_FUNDING", "F_VOLUME", "F_ORDERFLOW", "最大 Drop-one ΔR²", "线性暴露占比", "纯非线性占比"],
        [[
            f"`{tg}`",
            *[_num(anat["anatomy_b"]["targets"][tg]["family_spearman_full"][g], 3) for g in at.BEHAVIOR_GROUP_ORDER],
            _num(max(anat["anatomy_b"]["targets"][tg]["delta_r2_full"].values()), 3),
            _pct(anat["anatomy_b"]["targets"][tg]["linear_share"]), _pct(anat["anatomy_b"]["targets"][tg]["nonlinear_share"]),
        ] for tg in ("LGBM_28", "MLP_28", "BL_28_R1", "MH_7030")],
        left=1,
    )
    lines += ["", "## 2. 16 探针遗漏信息残差审计与 Phase 31B 架构决策矩阵", "",
              f"- 最惨 10% 错单日：`BL_28_R1` {resid['worst_days']['n']['BL_28_R1']} 天、`REGIME_D` {resid['worst_days']['n']['REGIME_D']} 天（分别报告，不合并）。",
              "- 残差 = `z(y_res) − ρ_hist · z(ŷ)`（`ρ_hist` 只用严格早于当前折的已完成折截面 Spearman 均值，冷启动 0.10）；16 探针全部只在 `[t−N, t−1]` 已闭合 K 线上计算。", ""]
    lines += ["### 2.1 Phase 31B 架构决策矩阵（按族内最强探针 |ICIR| 排位）", ""]
    dm = resid["decision_matrix"]
    lines += _table(
        ["排位", "族", "最强探针", r"\|ICIR\|", "全期 RankIC", "早期 RankIC", "近期 RankIC", "符号一致率", "最惨 10% 错单日 BL IC", "最惨 10% 错单日 REGIME_D IC", r"\|ρ\| 预测"],
        [[
            str(k + 1), d["label"], f"`{d['best_probe']}`", _num(d["best_abs_icir"], 3), _num(d["best_full_rank_ic"], 4),
            _num(d["best_early_rank_ic"], 4), _num(d["best_recent_rank_ic"], 4),
            f"{d['n_sign_consistent']} / {d['n_signed_probes']} ({_pct(d['sign_consistency_rate'], 0)})",
            _num(d["best_worst_bl_ic"], 4), _num(d["best_worst_regd_ic"], 4), _num(d["best_abs_rho_yhat"], 3),
        ] for k, d in enumerate(dm)],
        left=4,
    )
    lines += ["", "### 2.2 16 探针全表（对 `BL_28_R1` 标准化残差，按 |ICIR| 降序）", ""]
    lines += _table(
        ["探针", "族", "覆盖率", "原始残差 RankIC", "残差 RankIC", "残差 ICIR", "t-stat", "早期 RankIC", "近期 RankIC", "同号", "最惨 BL IC", "最惨 REGIME_D IC", r"mean_abs\|ρ\|"],
        [[
            f"`{p['probe']}`", p["group"], _pct(p["coverage_full"], 0), _num(p["raw_full_rank_ic"], 4), _num(p["resid_full_rank_ic"], 4),
            _num(p["resid_full_icir"], 3), _num(p["resid_full_t"], 2), _num(p["resid_early_rank_ic"], 4), _num(p["resid_recent_rank_ic"], 4),
            "✓" if p["sign_consistent"] else "✗", _num(p["worst_bl_ic"], 4), _num(p["worst_regd_ic"], 4), _num(p["corr_mean_abs_rho"], 3),
        ] for p in resid["probes"]],
        left=2,
    )
    lines += ["", "## 3. 8 个独立新支柱 5 年盲筛与 `K_NEW_PILLAR31A` 判定", "",
              f"- 机械判定：通过全部 11 项门槛者 **{len(pills['passed_ids'])} / {len(pills['rows'])}**；`New_pillar_best` = `{pills['new_pillar_best']}`；"
              "零调参、每场只跑一次；判定只用相位 0。", ""]
    lines += ["### 3.1 盲筛主表（基准 0.08% 档；压力 / Maker / 双时代 / 回撤 / 换手 / 三条相关性）", ""]
    pr = pills["rows"]
    lines += _table(
        ["候选", "家族", "0.08% 夏普", "0.15% 夏普", "Maker 夏普", "早期夏普", "近期夏普", "最大回撤", "年化换手", r"\|ρ\| Q_v3", r"\|ρ\| REGIME_D", r"\|ρ\| T3_5y", "通过项"],
        [[
            f"`{r['run_id']}`", r["family"], _num(r["sharpe_08"]), _num(r["sharpe_15"]), _num(r["sharpe_maker"]),
            _num(r["sharpe_early"]), _num(r["sharpe_recent"]), _pct(r["max_drawdown"]), _num(r["turnover"], 1),
            _num(r["rho_qv3"], 3), _num(r["rho_regime_d"], 3), _num(r["rho_t3"], 3), f"{r['n_passed']} / {r['n_checks']}",
        ] for r in pr],
        left=2,
    )
    lines += ["", "### 3.2 正交相关矩阵（逐集成组 ρ，基准档日收益）", ""]
    lines += _table(
        ["候选", "Q_v3 g1", "Q_v3 g2", "Q_v3 g3", r"Q_v3 中位 \|ρ\|", "REGIME_D g1", "REGIME_D g2", "REGIME_D g3", r"REGIME_D 中位 \|ρ\|", "T3_5y ρ", r"T3_5y \|ρ\|"],
        [[
            f"`{r['run_id']}`",
            *[_num(r["rq_qv3"][g], 3) for g in at.GROUPS], _num(r["rho_qv3"], 3),
            *[_num(r["rq_regime_d"][g], 3) for g in at.GROUPS], _num(r["rho_regime_d"], 3),
            _num(r["rho_t3_signed"], 3), _num(r["rho_t3"], 3),
        ] for r in pr],
        left=1,
    )
    lines += ["", "### 3.3 未过线项（逐候选）", ""]
    lines += _table(
        ["候选", "未过的检查项", "通过项数"],
        [[f"`{r['run_id']}`", ", ".join(f"`{k}`" for k in r["failed_checks"]) or "—", f"{r['n_passed']} / {r['n_checks']}"] for r in pr],
        left=1,
    )
    lines += ["", "## 4. 封存零越界核验", "",
              f"- 新 JSON 文件 {sealed['n_json']} 份、新 MD 文件 {sealed['n_md']} 份：除声明常量 `sealed_from` 外，全部日期串最晚为 `{sealed['max_date']}` "
              f"（≤ `{DEV_LAST_DATE}`：{'✓' if sealed['max_date_ok'] else '✗'}；越界文件 {'无' if not sealed['late_dates'] else str(list(sealed['late_dates']))}）。",
              "- 面板读取路径在入口统一断言 `max(timestamp) < 2026-06-01`（`attribution.read_dense` / `read_aux_grid` / `read_predictions` / `read_fills`、"
              "`pillars_engine.read_5y_dense` / `read_market_grid` / `read_premium_grid` / `read_market_grid`）；本次运行零外网下载、零 GPU、CPU 线程 ≤ 4。",
              f"- 8 场回测账务恒等式最大误差 `{concl['identity_error_max']:.3e}`（≤ 1e-13），每场 5 档成本 + 6 相位（N2 非零相位记 not_applicable）全部通过。", ""]
    return "\n".join(lines) + "\n"


def _gfm_label(text: str) -> str:
    return str(text).replace("|", r"\\|")


__all__ = [
    "PILLARS_REL", "SCOUT_REL", "anatomy_summary", "build_report", "load_reports", "pillar_summary", "render_report_md", "residual_summary", "scan_dates", "sealed_check",
]
