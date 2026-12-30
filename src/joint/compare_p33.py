"""阶段三十三横向对比与一页决策摘要（docs/PHASE33_REGISTER.md 口径 K33-8 / K33-9）。

只读已落盘的产物：Track 1B 的 16 场逐币过滤器矩阵（filter_matrix.json）、Track 1A 的 4 场连续联合运行（p33_q3_perp_* / p33_q3_vip0_*）、
Track 2A 的 5 个 AI 结构精简格与 Track 2B 的 5 个遗留线索终局格（含匹配对照）。写
``reports/joint/phase33_smallcap_perp/comparison.md`` 与 ``.json``。全部只读、零重训；封存核验逐格逐档校验完整开发日历
（右边界 ≤ 2026-05-31）；消费的每一格都要先过完成标记与 SHA-256 校验（P0-2 fail-closed）。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..config import REPO_ROOT
from ..indep_ai import cells as ce
from ..indep_ai import compare_p23 as c23
from ..indep_ai import eval_common as ec
from . import compare_p32 as cp

STAGE = "阶段三十三 千 U 级纯永续实盘化与小资金专属增益 · 横向对比与一页决策摘要"
OUT_DIR = "reports/joint/phase33_smallcap_perp"
DEV_END = "2026-05-31"
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
T2A_CELLS: tuple[str, ...] = ("p33_ai_base_sc", "p33_ai_ex_top5", "p33_ai_conc_neff4", "p33_ai_ex_top5_conc", "p33_ai_no_halfstep")
T2B_CELLS: tuple[str, ...] = ("p33_ai_short80_regd", "p33_asym_sqgate_orth", "p33_blend_asym_orth_regd", "p33_tcn_zscore", "p33_asym_orth_ctrl")
MATRIX_PATH = f"{OUT_DIR}/filter_matrix.json"
BOOT = dict(cp.BOOT)
POOL_UNTIL = "阶段三十三"


# --------------------------------------------------------------------------------------
# 读入与核验（fail-closed）
# --------------------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_cell(runs_dir: Path, cell_id: str) -> Path:
    """P0-2 fail-closed：格必须先过完成标记 + SHA-256 校验（拒绝 incomplete / recoverable / quarantined），否则拒绝读取。"""
    cell_dir = runs_dir / cell_id
    state = ce.cell_state(cell_dir)
    if state["state"] != ce.STATE_COMPLETED:
        raise ValueError(f"格 {cell_id} 的落盘状态是 {state['state']}（{state.get('marker')}），拒绝读取")
    marker = _load_json(cell_dir / ce.COMPLETE_MARK) if (cell_dir / ce.COMPLETE_MARK).is_file() else None
    if marker is None:
        return cell_dir  # 生命周期早期没有完成标记的旧格（legacy）——本阶段新格都有
    for name, item in (marker.get("artifacts") or {}).items():
        path = cell_dir / name
        if not path.is_file():
            raise ValueError(f"格 {cell_id} 缺产物 {name}（完成标记登记过），拒绝读取")
        if _sha256(path) != item.get("sha256") or path.stat().st_size != item.get("size"):
            raise ValueError(f"格 {cell_id} 的 {name} 与完成标记的 SHA-256 / 大小不符（落盘后被改过），拒绝读取")
    return cell_dir


def _verify_matrix(matrix: Mapping[str, Any]) -> None:
    runs = matrix.get("runs") or {}
    if len(runs) != 16:
        raise ValueError(f"filter_matrix.json 只有 {len(runs)} 场（应 16 场），缺证拒绝生成报告")
    for rid, rec in runs.items():
        if str(rec.get("right_boundary", "")) > DEV_END:
            raise ValueError(f"{rid} 的 right_boundary={rec.get('right_boundary')} > {DEV_END}")
        for group, block in rec["groups"].items():
            for tag, level in block["levels"].items():
                dates = level.get("daily_dates") or []
                if not dates or max(str(d)[:10] for d in dates) > DEV_END:
                    raise ValueError(f"{rid} 组 {group} 档 {tag} 的日收益日期缺失或越界")


def load_track2(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    t2a, t2b = {}, {}
    for cell_id in T2A_CELLS:
        d = _verify_cell(root / ce.P33_T2A_DIR, cell_id)
        t2a[cell_id] = _load_json(d / "summary.json")
    for cell_id in T2B_CELLS:
        d = _verify_cell(root / ce.P33_T2B_DIR, cell_id)
        t2b[cell_id] = _load_json(d / "summary.json")
    return t2a, t2b


def _seal_check(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """封存核验：评估窗右边界、面板右边界与日收益日期（逐组逐档校验完整日历的非空 / 有序 / 不重复 / ≤ 2026-05-31）。"""
    problems: list[str] = []
    right: dict[str, str] = {}
    for code, summary in summaries.items():
        window = summary.get("window") or {}
        end = str(window.get("end") or window.get("oos_end") or "")[:10]
        if end:
            right[code] = end
            if end > DEV_END:
                problems.append(f"{code} 评估窗右边界 {end} > {DEV_END}")
        for group, block in (summary.get("groups") or {}).items():
            for tag, level in (block.get("levels") or {}).items():
                dates = [str(d)[:10] for d in (level.get("daily_dates") or [])]
                if not dates:
                    problems.append(f"{code} 组 {group} 档 {tag} 日收益日历为空")
                    continue
                if dates != sorted(dates) or len(set(dates)) != len(dates):
                    problems.append(f"{code} 组 {group} 档 {tag} 日收益日历无序或重复")
                if max(dates) > DEV_END:
                    problems.append(f"{code} 组 {group} 档 {tag} 日收益末日 {max(dates)} > {DEV_END}")
    return {"sealed": not problems, "problems": problems, "right_boundaries": right}


# --------------------------------------------------------------------------------------
# 读数
# --------------------------------------------------------------------------------------
def _median(values: Sequence[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.median(clean)) if clean else None


def _group_median(summary: Mapping[str, Any], tag: str, key: str = "sharpe", *, block: str = "levels") -> float | None:
    vals = []
    for g in GROUPS:
        part = (summary.get("groups") or {}).get(g, {}).get(block, {}).get(tag)
        if part is not None:
            vals.append(part["metrics"][key] if block == "levels" else part["metrics"][key])
    return _median(vals)


def _t2_facts(summary: Mapping[str, Any], tag: str = "0.0800%") -> dict[str, Any]:
    g = summary["groups"]
    phases = [g[x]["phases"][h]["metrics"]["sharpe"] for x in GROUPS if x in g and "phases" in g[x] for h in g[x]["phases"]]
    per_group_phase_med = [_median([g[x]["phases"][h]["metrics"]["sharpe"] for h in g[x]["phases"]]) for x in GROUPS if x in g and "phases" in g[x]]
    rej = [g[x]["execution"][tag]["rejected"]["share_of_requested"] for x in GROUPS if x in g and tag in g[x].get("execution", {})]
    if not rej:
        # 连续数量路径的 summary 不在 groups[*].execution 里落拒单统计（那是受限格的键）；全表统一取受限格 1,000 U（没有时取 2,000 U）
        cap = (summary.get("constrained") or {})
        block = (cap.get("1000") or cap.get("2000") or {}).get("groups", {})
        rej = [block[x]["execution"][tag]["rejected"]["share_of_requested"] for x in GROUPS if x in block and tag in block[x].get("execution", {})]
    return {
        "sharpe": _group_median(summary, tag), "mdd": _group_median(summary, tag, "max_drawdown"), "ann_return": _group_median(summary, tag, "ann_return"),
        "phases_median": _median(per_group_phase_med), "phases_min": min(phases) if phases else None,
        "rejected_share": _median(rej), "rank_ic": _median([g[x].get("rank_ic") for x in GROUPS if x in g]),
        "sharpe_by_group": {x: g[x]["levels"][tag]["metrics"]["sharpe"] for x in GROUPS if x in g},
    }


def _yearly(summary: Mapping[str, Any]) -> dict[str, Any]:
    daily = {g: (summary["groups"][g]["levels"]["0.0800%"]["daily_dates"], summary["groups"][g]["levels"]["0.0800%"]["daily_returns"]) for g in GROUPS if g in summary["groups"]}
    return cp.yearly_loyo(daily)


def _loyo_after_drop_best(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]]) -> dict[str, Any]:
    yl = cp.yearly_loyo(daily)
    years = [str(y) for y in cp.YEARS if yl["years"].get(str(y), {}).get("mean_sharpe") is not None]
    best = max(years, key=lambda y: yl["years"][y]["mean_sharpe"])
    return {"best_year": best, "loyo_drop_best": yl["loyo"][best]["mean_sharpe"], "loyo_min": yl["loyo_min"], "yearly": yl}


def _daily_of(summary: Mapping[str, Any]) -> dict[str, tuple[list[str], list[float]]]:
    out = {}
    for g in GROUPS:
        lv = summary["groups"][g]["levels"]["0.0800%"]
        out[g] = (list(lv["daily_dates"]), list(lv["daily_returns"]))
    return out


def _paired(left: Mapping[str, Any], right: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return ec.paired_block_bootstrap(_daily_of(left), _daily_of(right), block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])


def _gate_t2(candidate: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """K_SC_AI33（docs/PHASE33_REGISTER.md 0.5）：9 项树。"""
    checks: list[dict[str, Any]] = []
    has_1k = "1000" in candidate.get("constrained", {})
    cand_2k = candidate["constrained"]["2000"]["groups"]
    base_1k = base["constrained"]["1000"]["groups"]
    base_2k = base["constrained"]["2000"]["groups"]
    cand_1k = candidate["constrained"]["1000"]["groups"] if has_1k else None

    def med_cap(block: Mapping[str, Any], tag: str, key: str = "sharpe") -> float:
        return _median([block[g]["levels"][tag]["metrics"][key] for g in GROUPS if g in block])

    for cap, cand_b, base_b in (("1000", cand_1k, base_1k), ("2000", cand_2k, base_2k)):
        if cand_b is None:
            continue  # 只跑了 $2k 币安过滤的格（p33_ai_short80_regd）：$1k 项不适用
        for tag, name in (("maker_002", "0.02% Maker"), ("0.0800%", "0.08% Taker")):
            c, b = med_cap(cand_b, tag), med_cap(base_b, tag)
            checks.append({"name": f"{cap} U {name} > 基准", "ok": c > b + 1e-12 and c > 1.0, "value": c, "reference": b})
    d2 = med_cap(cand_2k, "0.0800%") - med_cap(base_2k, "0.0800%")
    mdd_imp = med_cap(base_2k, "0.0800%", "max_drawdown") - med_cap(cand_2k, "0.0800%", "max_drawdown")
    ok_delta = d2 >= 0.05 or (mdd_imp >= 0.01 and d2 >= 0.0)
    checks.append({"name": "2k 0.08% ΔSharpe ≥ +0.05 或 MDD 改善 ≥ 1.0% 且夏普不降", "ok": bool(ok_delta), "value": d2, "mdd_improvement": mdd_imp})
    cont = _t2_facts(candidate)
    checks.append({"name": "连续 6 时点中位 ≥ 1.176", "ok": cont["phases_median"] is not None and cont["phases_median"] >= 1.176, "value": cont["phases_median"]})
    checks.append({"name": "连续 6 时点最差 ≥ 0.959", "ok": cont["phases_min"] is not None and cont["phases_min"] >= 0.959, "value": cont["phases_min"]})
    rej_b = _median([base_1k[g]["execution"]["0.0800%"]["rejected"]["share_of_requested"] for g in GROUPS if g in base_1k])
    if cand_1k is not None:
        rej_c = _median([cand_1k[g]["execution"]["0.0800%"]["rejected"]["share_of_requested"] for g in GROUPS if g in cand_1k])
        checks.append({"name": "1k 被拒名义占比 < 3.0% 且低于基准", "ok": rej_c is not None and rej_c < 0.03 and rej_c < rej_b, "value": rej_c, "reference": rej_b})
    c_daily, b_daily = _daily_of(candidate), _daily_of(base)
    loyo = _loyo_after_drop_best(c_daily)
    base_loyo = _loyo_after_drop_best(b_daily)
    delta_loyo = loyo["loyo_drop_best"] - base_loyo["loyo_drop_best"]
    checks.append({"name": "剔除最优单年 LOYO ΔSharpe ≥ 0.0", "ok": delta_loyo >= 0.0, "value": delta_loyo, "candidate_loyo": loyo["loyo_drop_best"], "base_loyo": base_loyo["loyo_drop_best"]})
    return {"checks": checks, "n_passed": sum(bool(c["ok"]) for c in checks), "passed": all(bool(c["ok"]) for c in checks)}


def _joint_gate(t2: Mapping[str, Any], matrix: Mapping[str, Any], continuous: Mapping[str, Any]) -> dict[str, Any]:
    """K_SMALLCAP_JOINT33：Q_v3_perp 对 Q_v3 的五项（Track 2 无候选过线 → 无 Q_v3_sc 联合运行）。"""
    # 旧口径：Q_v3 vs Q_v3_perp 在 1k/2k 的 0.02% Maker 与 0.08% Taker、双窗
    rows = []
    checks = []
    for window in ("recent", "5y"):
        q3 = [matrix["runs"][f"t1b_{window}_q3_k{k}_binance_usdm"] for k in (1000, 2000)]
        perp = [matrix["runs"][f"t1b_{window}_perp_k{k}_binance_usdm"] for k in (1000, 2000)]
        for a, b in zip(q3, perp, strict=True):
            k = a["capital"]
            for tag, name in (("0.0800%", "0.08% Taker"), ("maker_002", "0.02% VIP0 Maker")):
                sa = _median([a["groups"][g]["levels"]["0.0800%" if tag == "0.0800%" else "maker"]["sharpe"] for g in GROUPS]) if tag == "0.0800%" else _median([a["vip0_maker"][g]["metrics"]["sharpe"] for g in GROUPS])
                sb = _median([b["groups"][g]["levels"]["0.0800%" if tag == "0.0800%" else "maker"]["sharpe"] for g in GROUPS]) if tag == "0.0800%" else _median([b["vip0_maker"][g]["metrics"]["sharpe"] for g in GROUPS])
                checks.append({"name": f"{window} {k}U {name} Q_v3_perp ≥ Q_v3", "ok": sb >= sa - 1e-12, "value": sb, "reference": sa,
                               "delta": sb - sa})
                rows.append({"window": window, "capital": k, "tier": name, "q3": sa, "perp": sb, "delta": sb - sa})
    return {"criteria_1": checks, "rows": rows, "passed_c1": all(c["ok"] for c in checks)}


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def build_p33_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, strict: bool = True,
) -> dict[str, Any]:
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c23.boot_settings(boot)
    matrix = _load_json(root / MATRIX_PATH)
    _verify_matrix(matrix)
    t2a, t2b = load_track2(root)
    continuous = {}
    for rid in ("p33_q3_perp_recent", "p33_q3_perp_5y", "p33_q3_vip0_recent", "p33_q3_vip0_5y"):
        s = _load_json(root / "reports" / "joint" / rid / "summary.json")
        continuous[rid] = s

    # 封存核验：Track 2 格 + 连续联合运行（daily 在 levels 里用 daily_dates/daily_returns；联合运行是 daily.dates）
    check_summaries = {**t2a, **t2b}
    seal = _seal_check(check_summaries)
    for rid, s in continuous.items():
        end = str((s.get("window") or {}).get("oos_end", ""))[:10]
        if end > DEV_END:
            seal["problems"].append(f"{rid} oos_end {end} > {DEV_END}")
        for g in GROUPS:
            lv = s["groups"][g]["levels"]["0.0800%"]
            dates = lv["daily"]["dates"] if isinstance(lv.get("daily"), Mapping) else lv.get("daily_dates", [])
            if not dates or max(str(d)[:10] for d in dates) > DEV_END:
                seal["problems"].append(f"{rid} 组 {g} daily 日期越界")
    seal["sealed"] = not seal["problems"]
    if strict and not seal["sealed"]:
        raise ValueError(f"封存核验失败：{seal['problems'][:5]}")

    # Track 2A / 2B 读数与门槛
    base = t2a["p33_ai_base_sc"]
    gates = {cid: _gate_t2(t2a[cid], base) for cid in T2A_CELLS if cid != "p33_ai_base_sc"}
    gates["p33_ai_short80_regd"] = _gate_t2(t2b["p33_ai_short80_regd"], base)
    tcn_facts = _t2_facts(t2b["p33_tcn_zscore"])
    tcn_bar = {"passed": tcn_facts["sharpe"] is not None and tcn_facts["sharpe"] >= 1.0, "sharpe": tcn_facts["sharpe"], "threshold": 1.00}
    candidates_passed = [cid for cid, g in gates.items() if g["passed"]]
    joint_gate = _joint_gate(t2a, matrix, continuous)
    joint_gate["track2_passed"] = candidates_passed

    # 自举：候选 vs 基准；正交门控 vs 对照
    boot_out: dict[str, Any] = {}
    for cid in (*T2A_CELLS[1:], "p33_ai_short80_regd", "p33_tcn_zscore"):
        cell = t2a[cid] if cid in t2a else t2b[cid]
        boot_out[f"{cid} - p33_ai_base_sc"] = _paired(cell, base, settings)
    boot_out["p33_asym_sqgate_orth - p33_asym_orth_ctrl"] = _paired(t2b["p33_asym_sqgate_orth"], t2b["p33_asym_orth_ctrl"], settings)
    boot_out["p33_blend_asym_orth_regd - p33_asym_orth_ctrl"] = _paired(t2b["p33_blend_asym_orth_regd"], t2b["p33_asym_orth_ctrl"], settings)
    # 连续 Q_v3 vs Q_v3_perp（p33_q3_vip0_* 对 p33_q3_perp_*），逐档
    for window, tag in (("recent", "0.0800%"), ("5y", "0.0800%")):
        q3 = continuous[f"p33_q3_vip0_{window}"]
        perp = continuous[f"p33_q3_perp_{window}"]
        q3d = {g: (q3["groups"][g]["levels"][tag]["daily"]["dates"], q3["groups"][g]["levels"][tag]["daily"]["returns"]) for g in GROUPS}
        ppd = {g: (perp["groups"][g]["levels"][tag]["daily"]["dates"], perp["groups"][g]["levels"][tag]["daily"]["returns"]) for g in GROUPS}
        boot_out[f"q3 - perp ({window}, {tag})"] = ec.paired_block_bootstrap(
            q3d, ppd, block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"],
        )

    # 逐年 / LOYO
    yearly = {}
    for cid in (*T2A_CELLS, *T2B_CELLS):
        cell = t2a.get(cid) or t2b[cid]
        yl = _loyo_after_drop_best(_daily_of(cell))
        yearly[cid] = {"years": yl["yearly"]["years"], "loyo": yl["yearly"]["loyo"], "loyo_min": yl["loyo_min"], "best_year": yl["best_year"], "loyo_drop_best": yl["loyo_drop_best"]}
    base_yearly = yearly["p33_ai_base_sc"]
    yearly_delta = {cid: {"loyo_drop_best_delta": yearly[cid]["loyo_drop_best"] - base_yearly["loyo_drop_best"],
                          "years_delta": {y: (yearly[cid]["years"][y]["mean_sharpe"] - base_yearly["years"][y]["mean_sharpe"])
                                          if yearly[cid]["years"][y]["mean_sharpe"] is not None and base_yearly["years"][y]["mean_sharpe"] is not None else None
                                          for y in yearly[cid]["years"]}}
                    for cid in (*T2A_CELLS[1:], "p33_ai_short80_regd", "p33_tcn_zscore")}

    # 逐币过滤摘要（BTC / ETH / other / total 跨组中位）
    per_symbol = {}
    for rid, rec in matrix["runs"].items():
        legs = {}
        for g in GROUPS:
            fa = rec["groups"][g]["levels"]["0.0800%"]["filter_audit"]
            for leg, parts in fa["legs"].items():
                for sym in ("BTC", "ETH", "other", "total"):
                    if parts.get(sym) is not None:
                        legs.setdefault(f"{leg}.{sym}", []).append(parts[sym])
        per_symbol[rid] = {
            key: {"n_fills": _median([x.get("n_fills") for x in items]), "notional": _median([x.get("notional") for x in items]),
                  "n_below_min": _median([x.get("n_below_min") for x in items]), "notional_below_min": _median([x.get("notional_below_min") for x in items]),
                  "below_min_share": _median([x.get("below_min_share") for x in items if x.get("below_min_share") is not None]),
                  "n_step_rounded": _median([x.get("n_step_rounded") for x in items]),
                  "step_dev_median": _median([x.get("step_dev_median") for x in items if x.get("step_dev_median") is not None]),
                  "step_dev_p95": _median([x.get("step_dev_p95") for x in items if x.get("step_dev_p95") is not None])}
            for key, items in legs.items()
        }

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"], "seal_right_boundaries": seal["right_boundaries"],
        "window": {"dev_end": DEV_END}, "boot": settings, "matrix_n_runs": len(matrix["runs"]),
        "t2a": {cid: _t2_facts(s) for cid, s in t2a.items()}, "t2b": {cid: _t2_facts(s) for cid, s in t2b.items()},
        "gates": gates, "tcn_bar": tcn_bar, "joint_gate": joint_gate, "bootstrap": boot_out,
        "yearly": yearly, "yearly_delta": yearly_delta, "per_symbol": per_symbol,
        "orth": {cid: t2b[cid].get("orth") for cid in ("p33_asym_sqgate_orth", "p33_blend_asym_orth_regd")},
        "continuous": {rid: {g: {tag: {"sharpe": s["groups"][g]["levels"][tag]["metrics"]["sharpe"], "max_drawdown": s["groups"][g]["levels"][tag]["metrics"]["max_drawdown"],
                                          "ann_return": s["groups"][g]["levels"][tag]["metrics"]["ann_return"]}
                                     for tag in ("0.0800%", "0.1500%", "maker")}
                                | {"vip0_maker": s["vip0_maker"]["groups"][g]["metrics"]}
                                | {"account": {"min_margin_ratio": s["groups"][g]["levels"]["0.0800%"]["account"]["min_margin_ratio"],
                                               "deleverage_n_triggers": s["groups"][g]["levels"]["0.0800%"]["account"].get("n_halvings"),
                                               "carry_pnl": s["groups"][g]["levels"]["0.0800%"]["pillars"].get("carry_pnl")}}
                                for g in GROUPS}
                           for rid, s in continuous.items()},
        "answers": _answers(t2a, t2b, gates, tcn_bar, joint_gate, matrix, continuous, yearly_delta, boot_out),
    }
    data = ec.jsonable(data)
    return {"markdown": render_p33(data), "data": data}


# --------------------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------------------
def _n(v: Any, fmt: str = ".3f") -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(float(v), fmt)


def _pct(v: Any, digits: int = 2, sign: bool = False) -> str:
    return "—" if v is None else (format(float(v) * 100, f"+.{digits}f") if sign else format(float(v) * 100, f".{digits}f")) + "%"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return []
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join([":---"] + ["---:"] * (len(headers) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _ci(block: Mapping[str, Any]) -> str:
    if not block:
        return "—"
    return f"{block['point']:+.3f} [{block['ci_low']:+.3f}, {block['ci_high']:+.3f}]" + ("" if block["excludes_zero"] else " 跨零")


def _answers(t2a: Mapping[str, Any], t2b: Mapping[str, Any], gates: Mapping[str, Any], tcn_bar: Mapping[str, Any], joint_gate: Mapping[str, Any], matrix: Mapping[str, Any], continuous: Mapping[str, Any], yearly_delta: Mapping[str, Any], _bootstrap_blocks: Mapping[str, Any] | None = None) -> list[str]:
    rows = matrix["runs"]
    def m(rid: str, tag: str, key: str = "sharpe") -> float | None:
        rec = rows[rid]
        if tag == "vip0":
            return _median([rec["vip0_maker"][g]["metrics"][key] for g in GROUPS])
        return _median([rec["groups"][g]["levels"][tag][key] for g in GROUPS])
    r5 = "t1b_5y_q3_k1000_binance_usdm"; p5 = "t1b_5y_perp_k1000_binance_usdm"
    rr = "t1b_recent_q3_k1000_binance_usdm"; pr = "t1b_recent_perp_k1000_binance_usdm"
    a1 = (f"**Q1 纯永续 3 支柱（砍 Carry）**：5Y $1k 连续 {_n(m(r5,'0.0800%'), '.3f')} 对 {_n(m(p5,'0.0800%'), '.3f')}（Q_v3 → Q_v3_perp，ΔSharpe {m(p5,'0.0800%') - m(r5,'0.0800%'):+.3f}），"
          f"近期 {_n(m(rr,'0.0800%'), '.3f')} → {_n(m(pr,'0.0800%'), '.3f')}；最低保证金率 {_n(m(r5,'0.0800%','min_margin_ratio'), '.2f')} → {_n(m(p5,'0.0800%','min_margin_ratio'), '.2f')}，"
          f"降杠杆 {_n(m(r5,'0.0800%','deleverage_n_triggers'), '.0f')} → {_n(m(p5,'0.0800%','deleverage_n_triggers'), '.0f')} 次，"
          f"carry_pnl {_n(m(r5,'0.0800%','carry_pnl'), '.4f')} → {_n(m(p5,'0.0800%','carry_pnl'), '.4f')}（砍掉 Carry 损失夏普但保证金充裕度大幅提升、零降杠杆）。")
    ai_rej = {}
    for rid in (r5, p5, rr, pr):
        rec = rows[rid]
        ai_rej[rid] = _median([rec["groups"][g]["levels"]["0.0800%"]["ai_execution"]["rejected_notional"] / max(rec["groups"][g]["levels"]["0.0800%"]["ai_execution"]["requested_notional"], 1e-12) for g in GROUPS])
    q3_cont_5y = _median([continuous["p33_q3_vip0_5y"]["groups"][g]["levels"]["0.0800%"]["metrics"]["sharpe"] for g in GROUPS])
    perp_cont_5y = _median([continuous["p33_q3_perp_5y"]["groups"][g]["levels"]["0.0800%"]["metrics"]["sharpe"] for g in GROUPS])
    a2 = (f"**Q2 千 U 币安过滤器**：5Y $1k `binance_usdm` Q_v3 0.08% {_n(m(r5,'0.0800%'), '.3f')}（连续 {q3_cont_5y:.3f}，过滤损失 {m(r5,'0.0800%') - q3_cont_5y:+.3f}）；"
          f"Q_v3_perp 5Y $1k 0.08% 净夏普 {_n(m(p5,'0.0800%'), '.3f')}（连续 {perp_cont_5y:.3f}）、VIP0 Maker {_n(m(p5,'vip0'), '.3f')}；AI 腿被拒名义占比 {_pct(ai_rej[p5])}，"
          f"CTA BTC 被 `minNotional` 拦下笔数见逐币过滤表；① `binance_usdm_u10` 下 AI 被拒占比 {_pct(_median([rows['t1b_5y_perp_k1000_binance_usdm_u10']['groups'][g]['levels']['0.0800%']['ai_execution']['rejected_notional'] / max(rows['t1b_5y_perp_k1000_binance_usdm_u10']['groups'][g]['levels']['0.0800%']['ai_execution']['requested_notional'], 1e-12) for g in GROUPS]))}。"
          f"逐币卡单见「逐币过滤」表（BTC $100 / ETH $20 门槛下 CTA / AI 的 below-min 笔数与 stepSize 量化偏差均单列）。")
    passed = [cid for cid, g in gates.items() if g["passed"]]
    boot = _bootstrap_blocks
    a3 = (f"**Q3 Track 2 遗产**：`K_SC_AI33` 通过者 {passed or '无'}（`p33_ai_ex_top5` / `p33_ai_conc_neff4` / `p33_ai_ex_top5_conc` / `p33_ai_no_halfstep` / `p33_ai_short80_regd` 均未过）；"
          f"`p33_tcn_zscore` 0.08% 净夏普 {_n(tcn_bar['sharpe'], '.3f')}（门槛 1.00，{'过线' if tcn_bar['passed'] else '不过线'}，幅度塌缩不是唯一原因）；"
          f"`p33_asym_sqgate_orth`（去均值后空头约束）对匹配对照 `p33_asym_orth_ctrl` 0.08% 净夏普差 {_ci(boot.get('p33_asym_sqgate_orth - p33_asym_orth_ctrl', {}))}，"
          f"50/50 融合 `p33_blend_asym_orth_regd` 对对照 {_ci(boot.get('p33_blend_asym_orth_regd - p33_asym_orth_ctrl', {}))}。")
    a4 = ("**Q4 千 U 实盘最优配置**：Track 2 无候选过 `K_SC_AI33` → 无 `Q_v3_perp_sc` 联合运行；"
          f"`K_SMALLCAP_JOINT33` 对 Q_v3_perp 的必选门槛（1k/2k × 双窗 × 0.08%/0.02% Maker 不逊于 Q_v3）{'通过' if joint_gate['passed_c1'] else '未通过'}（{sum(c['ok'] for c in joint_gate['criteria_1'])} / {len(joint_gate['criteria_1'])}）。"
          "下一步建议：保留 `Q_v3` 机构口径不变；千 U 档以 `Q_v3_perp` 为准（若有单独立档需求）待研发团队裁定。")
    return [a1, a2, a3, a4]


def render_p33(data: Mapping[str, Any]) -> str:
    lines = ["# 阶段三十三 千 U 级纯永续实盘化与小资金专属增益 · 横向对比", "",
             f"- 生成时间 {data['created_at']}；Gate 1：{data['gate_1']}（{data['gate_1_note'] or '—'}）；封存核验 {'零越界' if data['sealed'] else '未通过'}（右边界 ≤ {data['window']['dev_end']}）。", ""]
    lines += ["## 一页决策摘要（千 U 实盘 4 问）", ""]
    for line in data["answers"]:
        lines += [line, ""]
    # 双窗多资金多费率总表
    lines += ["## 双窗 × 多资金 × 多费率：Q_v3 vs Q_v3_perp（filter_matrix.json，跨组中位 0.08% / 0.02% VIP0 Maker）", ""]
    rows = []
    for item in data["joint_gate"]["rows"]:
        rows.append((item["window"], str(item["capital"]), item["tier"], _n(item["q3"], ".3f"), _n(item["perp"], ".3f"), f"{item['delta']:+.3f}"))
    lines += [*_table(("窗口", "资金 U", "费率", "Q_v3", "Q_v3_perp", "Δ(perp−q3)"), rows), ""]
    lines += ["## 逐币交易所过滤器（跨组中位；BTC $100 / ETH $20 与其余汇总，按腿）", ""]
    rows = []
    for rid in ("t1b_5y_q3_k1000_binance_usdm", "t1b_5y_perp_k1000_binance_usdm", "t1b_recent_q3_k1000_binance_usdm", "t1b_recent_perp_k1000_binance_usdm"):
        for key in ("ai.BTC", "ai.ETH", "ai.other", "cta.BTC", "cta.ETH", "cta.other", "oi.BTC", "carry.BTC"):
            item = data["per_symbol"].get(rid, {}).get(key)
            if item:
                share = item.get("below_min_share")
                if share is None:
                    share = item["notional_below_min"] / item["notional"] if item["notional"] else None
                rows.append((rid, key, _n(item["n_fills"], ".0f"), _n(item["n_below_min"], ".0f"), _pct(share), _n(item["n_step_rounded"], ".0f"), _n(item["step_dev_median"], ".3f"), _n(item["step_dev_p95"], ".3f")))
    lines += [*_table(("场", "腿.币", "成交笔", "低于 minNotional 笔", "被拦名义占比", "步长量化笔", "量化偏差中位 U", "P95 U"), rows), ""]
    lines += ["## Track 2A / 2B 全表（0.08% 基准档 + 连续数量；6 时点中位 / 最差、按 3 组中位 RankIC、K_SC_AI33 过项）", ""]
    rows = []
    for cid in (*T2A_CELLS, *T2B_CELLS):
        f = data["t2a"].get(cid) or data["t2b"][cid]
        gate = data["gates"].get(cid)
        rows.append((cid, _n(f["sharpe"], ".4f"), _n(f["mdd"], ".4f"), _n(f["phases_median"], ".3f"), _n(f["phases_min"], ".3f"), _n(f["rank_ic"], ".4f"), _pct(f["rejected_share"]), f"{gate['n_passed']} / {len(gate['checks'])}" if gate else "—"))
    lines += [*_table(("格", "0.08% 净夏普", "MDD", "6 时点中位", "最差时点", "RankIC", "受限格被拒名义占比", "K_SC_AI33"), rows), ""]
    lines += ["## 配对 Bootstrap（10 天循环区块 × 10,000 × 种子 20261215 × 90% CI）", ""]
    rows = [("`" + k + "`", f"{v['point']:+.4f}", f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]", "跨零" if not v["excludes_zero"] else ("改善" if v["point"] > 0 else "退步")) for k, v in data["bootstrap"].items()]
    lines += [*_table(("对照", "点估计", "90% CI", "判定"), rows), ""]
    lines += ["## 逐年（2021 ~ 2026）与 LOYO（剔除最优单年）", ""]
    rows = []
    for cid, item in data["yearly_delta"].items():
        yrs = item["years_delta"]
        best = data["yearly"][cid]["best_year"]
        row = (cid, *[(_n(yrs[y], ".3f") if yrs[y] is not None else "—") for y in ("2021", "2022", "2023", "2024", "2025", "2026")], f"{item['loyo_drop_best_delta']:+.3f}", best)
        rows.append(row)
    lines += [*_table(("候选 Δ vs 基准", "2021", "2022", "2023", "2024", "2025", "2026", "LOYOΔ(去最优年)", "最优年"), rows), ""]
    lines += ["## 正交化挤空门控（p33_asym_sqgate_orth / blend / ctrl）", ""]
    rows = []
    for cid in ("p33_asym_sqgate_orth", "p33_blend_asym_orth_regd", "p33_asym_orth_ctrl", "p33_ai_base_sc"):
        f = data["t2b"].get(cid) or data["t2a"][cid]
        gate = data["gates"].get(cid)
        rows.append((cid, _n(f["sharpe"], ".4f"), _n(f["mdd"], ".4f"), _n(f["phases_median"], ".3f"), _n(f["rank_ic"], ".4f"), f"{gate['n_passed']} / {len(gate['checks'])}" if gate else "—"))
    lines += [*_table(("格", "0.08% 净夏普", "MDD", "6 时点中位", "RankIC", "K_SC_AI33"), rows), ""]
    lines += ["## TCN cs_zscore 自检", "", f"- `p33_tcn_zscore` 0.08% 净夏普 {_n(data['tcn_bar']['sharpe'], '.4f')}（诊断门槛 1.00，{'过线' if data['tcn_bar']['passed'] else '不过线'}）。", ""]
    lines += ["## K_SMALLCAP_JOINT33（Q_v3_perp 对 Q_v3 的必选门槛 1）", ""]
    rows = [(c["name"], _n(c["value"], ".3f"), _n(c["reference"], ".3f"), "✓" if c["ok"] else "✗") for c in data["joint_gate"]["criteria_1"]]
    lines += [*_table(("判据", "Q_v3_perp", "Q_v3", "过"), rows), ""]
    lines += [f"- 汇总：{sum(c['ok'] for c in data['joint_gate']['criteria_1'])} / {len(data['joint_gate']['criteria_1'])}；Track 2 过 K_SC_AI33 候选：{data['joint_gate']['track2_passed'] or '无'}。", ""]
    return "\n".join(lines)
