"""阶段 31B · 归因复核线入口：18 格（3 集成组 × 6 UTC 决策时点）偏秩相关——主审 ``xlag_corr_btc_168h`` + 三个族冠军只读附表。

纯只读 CPU；只读 ``--outputs-root`` 下的既有面板与 ``p23_blend_base_v2_r1`` 组级预测、阶段三十一-A 已入库的 ``residuals.json``
（Step 1 复现用）；产物写到 ``--reports-dir``（缺省 ``reports/alpha_lab/phase31b_attrib``）：``reproduce.{json,md}``、
``main.{json,md}``、``appendix.{json,md}``、``decision.{json,md}``。

用法：
    CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 uv run python scripts/run_phase31b_attrib.py \
        --outputs-root E:/E_workspace/trading/outputs
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.alpha_lab import attribution as at  # noqa: E402
from src.alpha_lab import partial_corr as pc  # noqa: E402
from src.alpha_lab import residuals as rs  # noqa: E402

DEFAULT_REPORTS = "reports/alpha_lab/phase31b_attrib"
PANEL_FILES = {
    "panel": "p13a_dev_panels/panel",
    "aux": "p13a_dev_panels/aux_panel",
    "market": "p23_dev_batch2_panel/market_1h.parquet",
}
TARGET_RUN = "BL_28_R1"
PROBES = (pc.MAIN_PROBE, *pc.APPENDIX_PROBES)
FAMILY = "F_VOL_RANGE"
REPRODUCE_TOL = 1e-9


def md_table(header: list[str], rows: list[list[str]], *, left: int = 1) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return lines


def num(v: Any, digits: int = 4, signed: bool = True) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return format(float(v), f"+.{digits}f" if signed else f".{digits}f")


def load_world(outputs_root: Path) -> tuple[at.DenseData, at.MonthlyPools, dict[str, np.ndarray], dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    dense_start = datetime(2020, 1, 1, tzinfo=UTC)
    dense = at.read_dense(outputs_root / PANEL_FILES["panel"], dense_start, at.DEV_END)
    pools = at.build_monthly_pools(dense, at.DEV_START, datetime(2026, 5, 31, tzinfo=UTC))
    aux = at.read_aux_grid(outputs_root / PANEL_FILES["aux"], dense)
    market_frame = pl.read_parquet(outputs_root / PANEL_FILES["market"])
    at.assert_dev_sealed(market_frame, "market_1h")
    hours_m = market_frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64).alias("h")).to_series().to_numpy()
    dvol = np.full(dense.n_hours, np.nan)
    vals = market_frame["btc_dvol_chg_24h"].to_numpy().astype(np.float64)
    keep = (hours_m >= 0) & (hours_m < dense.n_hours)
    dvol[hours_m[keep].astype(int)] = vals[keep]
    return dense, pools, aux, {"btc_dvol_chg_24h": dvol}, time.perf_counter() - t0


def cell_inputs(outputs_root: Path, dense: at.DenseData, pools: at.MonthlyPools, aux: dict, market: dict, group: str, phase: int) -> dict[str, Any]:
    """一个格的全部行：探针（16 个全算，与 31-A 同函数）、族因子、ADV 排名、BTC 标记、天数块。"""
    frame = at.read_predictions(outputs_root, TARGET_RUN, group, hour=phase)
    stamps = frame["timestamp"].to_list()
    days = [t.date().isoformat() for t in stamps]
    hour_idx = np.array([dense.hour_index(t) for t in stamps], dtype=np.int64)
    sym_idx = np.array([dense.index_of(s) for s in frame["symbol"].to_list()], dtype=np.int64)
    probes = rs.build_probes(dense, aux, sym_idx, hour_idx, market)
    tab, _ = at.table_features(dense, sym_idx, hour_idx)
    blocks = pc.day_blocks(days)
    family = at.family_factors(tab, [(a, b) for a, b, _ in blocks])[FAMILY]
    adv = np.full(frame.height, np.nan)
    for a, b, _ in blocks:
        ranks = pools.ranks.get(at.month_floor(stamps[a]), {})
        for k in range(a, b):
            r = ranks.get(frame["symbol"][k])
            if r is not None:
                adv[k] = float(r)
    exclude = np.array([s == rs.BTC_SYMBOL for s in frame["symbol"].to_list()], dtype=bool)
    labels = frame["y_true"].to_numpy().astype(np.float64)
    predictions = frame["y_hat"].to_numpy().astype(np.float64)
    folds = frame["fold"].to_numpy().astype(np.int64)
    return {
        "frame": frame, "stamps": stamps, "days": days, "hour_idx": hour_idx, "sym_idx": sym_idx, "probes": probes, "blocks": blocks,
        "family": family, "adv": adv, "exclude": exclude, "labels": labels, "predictions": predictions, "folds": folds,
    }


def step1_reproduce(outputs_root: Path, reports_dir: Path, dense: at.DenseData, pools: at.MonthlyPools, aux: dict, market: dict) -> dict[str, Any]:
    """复现 31-A ``BL_28_R1`` g1 × UTC 00:00 的原表（原始残差 RankIC 与标准化残差 RankIC 的全期 / 早期 / 近期均值、天数）。"""
    ref_path = _ROOT / "reports" / "alpha_lab" / "phase31a_scout" / "residuals.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cells = cell_inputs(outputs_root, dense, pools, aux, market, "g1", 0)
    blocks = [(a, b) for a, b, _ in cells["blocks"]]
    block_days = [d for _, _, d in cells["blocks"]]  # rs.ic_summary 要的是逐日序列对应的日期串（cells["days"] 是逐行的）
    e_z, y_res, _ = rs.standardized_residuals(cells["labels"], cells["predictions"], cells["folds"], blocks)
    rows: dict[str, Any] = {}
    worst = 0.0
    for name in PROBES:
        probe = cells["probes"][name]
        raw = rs.ic_summary(rs.cs_spearman_daily(probe, y_res, blocks), block_days)
        res = rs.ic_summary(rs.cs_spearman_daily(probe, e_z, blocks), block_days)
        landed = ref["targets"][TARGET_RUN]["probe"][name]
        landed_map = {"raw_rank_ic": landed["raw_ic"], "residual_rank_ic": landed["residual_ic"]}  # 31-A 落盘的键名
        entry: dict[str, Any] = {"raw_rank_ic": raw, "residual_rank_ic": res, "landed": landed_map, "max_abs_diff": 0.0}
        for key, mine in (("raw_rank_ic", raw), ("residual_rank_ic", res)):
            for period in pc.PERIODS:
                for stat in ("mean_rank_ic", "icir", "t_stat"):
                    a, b = mine[period][stat], landed_map[key][period][stat]
                    if a is None or b is None:
                        diff = 0.0 if a == b else float("inf")
                    else:
                        diff = abs(float(a) - float(b))
                    entry["max_abs_diff"] = max(entry["max_abs_diff"], diff)
                if mine[period]["n_days"] != landed_map[key][period]["n_days"]:
                    entry["max_abs_diff"] = float("inf")
        worst = max(worst, entry["max_abs_diff"])
        rows[name] = entry
    out = {"reference": str(ref_path.relative_to(_ROOT)).replace("\\", "/"), "group": "g1", "phase": 0, "n_rows": int(cells["frame"].height),
           "n_days": len(blocks), "tolerance": REPRODUCE_TOL, "max_abs_diff": worst, "reproduced": worst <= REPRODUCE_TOL, "probes": rows}
    at.write_json(reports_dir / "reproduce.json", at.jsonable(out))
    (reports_dir / "reproduce.md").write_text(render_reproduce(out), encoding="utf-8", newline="\n")
    return out


def step2_cells(outputs_root: Path, reports_dir: Path, dense: at.DenseData, pools: at.MonthlyPools, aux: dict, market: dict) -> dict[str, Any]:
    """18 格偏秩相关（主审 + 只读附表）与主判定。"""
    scans: dict[str, dict[str, Any]] = {name: {} for name in PROBES}
    n_rows: dict[str, int] = {}
    for group in pc.GROUPS:
        for phase in pc.PHASES:
            cells = cell_inputs(outputs_root, dense, pools, aux, market, group, phase)
            n_rows[f"{group}_{phase}"] = int(cells["frame"].height)
            result = pc.scan_cells(
                {name: cells["probes"][name] for name in PROBES}, cells["labels"], cells["predictions"], cells["family"], cells["adv"], cells["exclude"], cells["days"],
            )
            for name in PROBES:
                scans[name][f"{group}_{phase}"] = result[name]
    summaries: dict[str, list[dict[str, Any]]] = {}
    for name in PROBES:
        rows: list[dict[str, Any]] = []
        for group in pc.GROUPS:
            for phase in pc.PHASES:
                rows.append(pc.cell_summary_row(group, phase, pc.summarize(scans[name][f"{group}_{phase}"])))
        summaries[name] = rows
    gate = pc.main_gate(summaries[pc.MAIN_PROBE])
    per_time = {
        name: {key: {"days": scan["days"], "partial": scan["partial"], "raw": scan["raw"], "n_members": scan["n_members"], "n_excluded_btc": scan["n_excluded_btc"]} for key, scan in cells_.items()}
        for name, cells_ in scans.items()
    }
    meta = {
        "target_run": TARGET_RUN, "pred_dir": at.RUN_SPECS[TARGET_RUN]["pred_dir"], "groups": list(pc.GROUPS), "phases": list(pc.PHASES),
        "n_cells": len(pc.GROUPS) * len(pc.PHASES), "min_members": pc.MIN_MEMBERS, "early_end": pc.EARLY_END,
        "controls": ["intercept", "rank(prediction)", f"rank({FAMILY} family factor)", "rank(month-start ADV rank)"], "exclude": [rs.BTC_SYMBOL],
        "label": "y_true (24H funding-inclusive return; ranks equal those of the cross-sectionally demeaned residual)",
        "n_rows_per_cell": n_rows, "dev_start": at.DEV_START.isoformat(), "dev_end": at.DEV_END.isoformat(), "sealed_from": "2026-06-01T00:00:00+00:00",
    }
    at.write_json(reports_dir / "main.json", at.jsonable({"meta": meta, "probe": pc.MAIN_PROBE, "cells": summaries[pc.MAIN_PROBE], "per_time": per_time[pc.MAIN_PROBE], "gate": gate}))
    at.write_json(reports_dir / "appendix.json", at.jsonable({"meta": meta, "probes": list(pc.APPENDIX_PROBES), "cells": {name: summaries[name] for name in pc.APPENDIX_PROBES}, "per_time": {name: per_time[name] for name in pc.APPENDIX_PROBES}}))
    decision = {
        "main_probe": pc.MAIN_PROBE, "gate": gate,
        "rule": "预先固定正方向；早、近期 18 格偏秩相关中位数均为正，且近期至少 2 个种子组各有 ≥ 4 个时点为正 → 列入 Phase 32 单变量架构对照候选",
        "appendix_probes": list(pc.APPENDIX_PROBES), "appendix_participates_in_decision": False,
    }
    at.write_json(reports_dir / "decision.json", at.jsonable(decision))
    (reports_dir / "main.md").write_text(render_main(meta, summaries[pc.MAIN_PROBE], gate), encoding="utf-8", newline="\n")
    (reports_dir / "appendix.md").write_text(render_appendix(summaries), encoding="utf-8", newline="\n")
    (reports_dir / "decision.md").write_text(render_decision(decision), encoding="utf-8", newline="\n")
    return decision


def render_reproduce(out: dict[str, Any]) -> str:
    """Step 1 reproduction table, rendered from the reproduce.json content (the landed .md must rebuild byte for byte)."""
    rows = out["probes"]
    worst = out["max_abs_diff"]
    lines = [f"# Phase 31B · Step 1 复现：31-A `{TARGET_RUN}` g1 × UTC 00:00 原表", "",
             f"- 只读 `{out['reference']}`；本脚本用同一组函数（`read_predictions` / `build_probes` / `standardized_residuals` / `cs_spearman_daily` / `ic_summary`）重算，逐项比对全期 / 早期 / 近期的均值 RankIC、ICIR、t-stat 与天数。",
             f"- 行数 {out['n_rows']:,}、时点 {out['n_days']:,}；四个探针全部统计量的最大绝对差 `{worst:.3e}`（容差 {REPRODUCE_TOL:g}）→ **{'复现成立' if out['reproduced'] else '复现失败'}**。", "",
             "| 探针 | 原始残差 RankIC 全期（本 / 31-A） | 早期 | 近期 | 标准化残差 RankIC 全期 | 早期 | 近期 | 最大绝对差 |", "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in PROBES:
        e = rows[name]
        m, l = e["raw_rank_ic"], e["landed"]["raw_rank_ic"]
        r, lr = e["residual_rank_ic"], e["landed"]["residual_rank_ic"]
        lines.append(f"| `{name}` | {m['full']['mean_rank_ic']:.6f} / {l['full']['mean_rank_ic']:.6f} | {m['early']['mean_rank_ic']:.6f} / {l['early']['mean_rank_ic']:.6f} | {m['recent']['mean_rank_ic']:.6f} / {l['recent']['mean_rank_ic']:.6f} | {r['full']['mean_rank_ic']:.6f} / {lr['full']['mean_rank_ic']:.6f} | {r['early']['mean_rank_ic']:.6f} / {lr['early']['mean_rank_ic']:.6f} | {r['recent']['mean_rank_ic']:.6f} / {lr['recent']['mean_rank_ic']:.6f} | {e['max_abs_diff']:.2e} |")
    return "\n".join(lines) + "\n"
def _by_phase(rows: list[dict[str, Any]], group: str, phase: int) -> dict[str, Any]:
    return next(r for r in rows if r["group"] == group and int(r["phase"]) == phase)


def render_main(meta: dict[str, Any], rows: list[dict[str, Any]], gate: dict[str, Any]) -> str:
    L = [
        f"# Phase 31B · Step 2 主审表：`{pc.MAIN_PROBE}` 18 格偏秩相关（3 集成组 × 6 UTC 决策时点）", "",
        f"- 对象 `{TARGET_RUN}`（`{meta['pred_dir']}`）组级预测；格 = 集成组 × 决策时点，只用该 UTC 小时的预测行；标签 = 24H 含资金费收益（`y_true`）；剔除 BTC 自身；每个时点的有效币种 ≥ {pc.MIN_MEMBERS} 个。",
        f"- 控制：截距 + 秩(现有预测) + 秩(`{FAMILY}` 族因子) + 秩(月初 ADV 排名)，全部在剔除 BTC 后的时点截面内取秩；偏秩相关 = 两组秩残差的 Pearson 相关。原始 RankIC（无控制）并列展示、只作对照。",
        f"- 早期 {at.DEV_START.date()} ~ {pc.EARLY_END}、近期 2023-12-01 ~ {at.DEV_END.date()}；窗口最晚 {at.DEV_END.isoformat()}，封存零读取。", "",
        "## 1. 18 格主表", "",
        "| 集成组 | UTC | 全期偏相关 | 早期偏相关 | 近期偏相关 | 全期原始 RankIC | 早期原始 | 近期原始 | 有效时点 全 / 早 / 近 | 覆盖率 全 / 早 / 近 | 近期偏相关 > 0 占比 | 平均有效币种 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        L.append("| {} | {:02d} | {} | {} | {} | {} | {} | {} | {} / {} / {} | {} / {} / {} | {} | {} |".format(
            r["group"], int(r["phase"]), num(r["full_mean_partial"]), num(r["early_mean_partial"]), num(r["recent_mean_partial"]),
            num(r["full_mean_raw_rank_ic"]), num(r["early_mean_raw_rank_ic"]), num(r["recent_mean_raw_rank_ic"]),
            r["full_n_valid_partial"], r["early_n_valid_partial"], r["recent_n_valid_partial"],
            num(r["full_coverage"], 3, False), num(r["early_coverage"], 3, False), num(r["recent_coverage"], 3, False),
            num(r["recent_positive_rate"], 3, False), num(r["full_mean_members"], 1, False),
        ))
    L += ["", "## 2. 18 格汇总", "", "| 段 | 18 格中位数 | 最好格 | 最差格 | 正格数 | 原始 RankIC 18 格中位数 |", "|:---|---:|---:|---:|---:|---:|"]
    for period in pc.PERIODS:
        vals = [(r[f"{period}_mean_partial"], f"{r['group']} {int(r['phase']):02d}") for r in rows if r.get(f"{period}_mean_partial") is not None]
        if not vals:
            L.append(f"| {period} | — | — | — | — | — |")
            continue
        best, worst = max(vals), min(vals)
        L.append(f"| {period} | {num(pc.median_over_cells(rows, period))} | {best[1]} {num(best[0])} | {worst[1]} {num(worst[0])} | {sum(1 for v, _ in vals if v > 0)} / {len(vals)} | {num(pc.median_over_cells(rows, period, 'mean_raw_rank_ic'))} |")
    L += ["", "## 3. 逐集成组 × 时点（近期偏相关）", "", "| 集成组 | " + " | ".join(f"{p:02d}" for p in pc.PHASES) + " | 近期正时点数 |", "|:---|" + "---:|" * len(pc.PHASES) + "---:|"]
    for g in pc.GROUPS:
        info = gate["per_group_recent"][g]
        L.append(f"| {g} | " + " | ".join(num(_by_phase(rows, g, p)["recent_mean_partial"]) for p in pc.PHASES) + f" | {info['n_positive']} / {info['n_phases']} |")
    checks = gate["checks"]
    L += [
        "", "## 4. 主判定", "",
        "- 规则：预先固定正方向；早、近期 18 格偏相关中位数均为正，且近期至少 2 个种子组各有 ≥ 4 个时点为正，才列入 Phase 32 单变量架构对照候选。",
        f"- 早期 18 格中位数 {num(gate['early_median'])}（> 0：{'是' if checks['early_median_positive'] else '否'}）；近期 18 格中位数 {num(gate['recent_median'])}（> 0：{'是' if checks['recent_median_positive'] else '否'}）；"
        f"近期各有 ≥ 4 个正时点的种子组 {gate['n_groups_with_four_positive_phases']} 个（≥ 2：{'是' if checks['recent_min_two_groups_with_four_positive_phases'] else '否'}）。",
        f"- **判定：{'列入 Phase 32 单变量架构对照候选' if gate['passed'] else '不列入 Phase 32 单变量架构对照候选'}**（只对 `{pc.MAIN_PROBE}`；附表不参与）。",
    ]
    return "\n".join(L) + "\n"


def render_appendix(summaries: dict[str, list[dict[str, Any]]]) -> str:
    L = [
        "# Phase 31B · 只读附表：31-A 另三个族冠军的 18 格偏秩相关（修订 3）", "",
        "- **只读、不参与本轮主判定**；与主审同一趟循环、同一函数、同一口径（剔除 BTC；控制截距 + 秩(预测) + 秩(F_VOL_RANGE 族因子) + 秩(月初 ADV 排名)）。仅作 Phase 32 只读情报，不据此写任何 Phase 32 建议。",
        f"- 早期 {at.DEV_START.date()} ~ {pc.EARLY_END}、近期 2023-12-01 ~ {at.DEV_END.date()}；窗口最晚 {at.DEV_END.isoformat()}，封存零读取。", "",
    ]
    for name in pc.APPENDIX_PROBES:
        rows = summaries[name]
        L += [f"## `{name}`", "", "| 集成组 | UTC | 全期偏相关 | 早期偏相关 | 近期偏相关 | 全期原始 RankIC | 早期原始 | 近期原始 | 有效时点 全 / 早 / 近 |", "|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            L.append("| {} | {:02d} | {} | {} | {} | {} | {} | {} | {} / {} / {} |".format(
                r["group"], int(r["phase"]), num(r["full_mean_partial"]), num(r["early_mean_partial"]), num(r["recent_mean_partial"]),
                num(r["full_mean_raw_rank_ic"]), num(r["early_mean_raw_rank_ic"]), num(r["recent_mean_raw_rank_ic"]),
                r["full_n_valid_partial"], r["early_n_valid_partial"], r["recent_n_valid_partial"],
            ))
        L += ["", "| 段 | 18 格中位数 | 正格数 | 原始 RankIC 18 格中位数 |", "|:---|---:|---:|---:|"]
        for period in pc.PERIODS:
            vals = [r[f"{period}_mean_partial"] for r in rows if r.get(f"{period}_mean_partial") is not None]
            L.append(f"| {period} | {num(pc.median_over_cells(rows, period))} | {sum(1 for v in vals if v > 0)} / {len(vals)} | {num(pc.median_over_cells(rows, period, 'mean_raw_rank_ic'))} |")
        L.append("")
    return "\n".join(L) + "\n"


def render_decision(decision: dict[str, Any]) -> str:
    g = decision["gate"]
    return "\n".join([
        "# Phase 31B · 归因复核线主判定", "",
        f"- 唯一主审对象：`{decision['main_probe']}`（方向预先固定为正）。", f"- 规则：{decision['rule']}。",
        f"- 早期 18 格中位数 {num(g['early_median'])}；近期 18 格中位数 {num(g['recent_median'])}；全期 {num(g['full_median'])}。",
        "- 近期各有 ≥ 4 个正时点的种子组：" + f"{g['n_groups_with_four_positive_phases']} 个（" + "；".join(f"{k} {v['n_positive']} / {v['n_phases']}" for k, v in g["per_group_recent"].items()) + "）。",
        f"- 三项检查：{g['checks']}。",
        f"- **判定：{'列入 Phase 32 单变量架构对照候选' if g['passed'] else '不列入 Phase 32 单变量架构对照候选'}**。",
        f"- 只读附表 `{', '.join(decision['appendix_probes'])}` 不参与判定（`appendix_participates_in_decision = {decision['appendix_participates_in_decision']}`）。",
    ]) + "\n"



def _leg_split_by_day(recon: at.ReconResult, fills, h0: int) -> dict[str, tuple[float, float, float, float]]:
    """按「当日 00:00 UTC 决策前的持仓符号」把每个交易日的逐合约净盈亏（已实现 + 浮动 + 资金费 − 费用，31A ``reconstruct`` 的逐小时增量）
    拆成 (多腿, 空腿, 决策前空仓的合约, 当日合计)；返回 ``{日期: (...)}``。合计与 ``hourly_equity`` 的日差逐日断言一致。"""
    m_of = {s: m for m, s in enumerate(recon.symbols)}
    t = recon.hourly_equity.size
    delta = np.zeros((t + 1, len(recon.symbols)))
    hours = fills["hour_idx"].to_numpy().astype(np.int64)
    cols = np.array([m_of[s] for s in fills["symbol"].to_list()], dtype=np.int64)
    np.add.at(delta, (hours - h0 + 1, cols), fills["qty_delta"].to_numpy().astype(np.float64))
    qty_end = delta.cumsum(axis=0)  # qty_end[k] = 第 (h0 + k − 1) 小时结束后的数量；qty_end[0] = 起点状态（全 0）
    out: dict[str, tuple[float, float, float, float]] = {}
    for d, day in enumerate(recon.daily_dates):
        k = int(recon.daily_hour_indices[d]) - h0
        pnl = recon.hourly_pnl_symbols[k : k + 24].sum(axis=0)
        sign = np.sign(qty_end[k])
        total = float(pnl.sum())
        equity_delta = float(recon.hourly_equity[k + 23] - (recon.hourly_equity[k - 1] if k > 0 else 1.0))
        assert abs(total - equity_delta) <= 1e-9, (day, total, equity_delta)
        out[day] = (float(pnl[sign > 0].sum()), float(pnl[sign < 0].sum()), float(pnl[sign == 0].sum()), total)
    return out


def step3_worst_days(outputs_root: Path, reports_dir: Path, dense: at.DenseData, pools: at.MonthlyPools, main_json: dict[str, Any]) -> dict[str, Any]:
    """排除误读（K31B-14）：31A 最差 10% 交易日上的探针读数、V 型反转日按决策前持仓符号拆腿、Phase 30 五大反转窗只读对照。"""
    worst = rs._worst_days(outputs_root, TARGET_RUN)  # 31A 同一函数：三组 0.08% 档账本日收益中位数最差 10%（192 天）
    worst_set = set(worst)
    states = at.market_states(dense, pools, at.DEV_START, at.DEV_END)  # K31A-4：状态与 V 型反转日（事后标签）
    v_days = sorted(d for d, s in states.items() if s["v_reversal"])
    landed = json.loads((_ROOT / "reports" / "joint" / "phase30_arch_v3_adaptation_exec" / "comparison.json").read_text(encoding="utf-8"))
    windows, landed_rev = landed["reversal_windows"], landed["ai"]["facts"][at.RUN_SPECS[TARGET_RUN]["run_id"]]["reversal"]  # 入库键是运行名
    appendix = json.loads((reports_dir / "appendix.json").read_text(encoding="utf-8"))["per_time"]

    def in_window(day: str) -> str | None:
        return next((name for name, (a, b) in windows.items() if a <= day <= b), None)

    # 1) 最差日与其余日：逐日偏秩相关 / 原始 RankIC（主探针 + 附表，18 格）
    day_rows: dict[str, Any] = {}
    for name in PROBES:
        cells_out: dict[str, Any] = {}
        for key, series in (main_json["per_time"] if name == pc.MAIN_PROBE else appendix[name]).items():
            days = np.asarray(series["days"])
            part = np.asarray(series["partial"], dtype=np.float64)
            raw = np.asarray(series["raw"], dtype=np.float64)
            w = np.isin(days, list(worst_set))
            v = np.isin(days, v_days)

            def stats(mask: np.ndarray, part: np.ndarray = part, raw: np.ndarray = raw) -> dict[str, Any]:
                p, r = part[mask & np.isfinite(part)], raw[mask & np.isfinite(raw)]
                return {"n_days": int(mask.sum()), "n_valid": int(p.size), "mean_partial": float(p.mean()) if p.size else None,
                        "median_partial": float(np.median(p)) if p.size else None, "positive_rate": float((p > 0).mean()) if p.size else None,
                        "mean_raw": float(r.mean()) if r.size else None}

            cells_out[key] = {"worst": stats(w), "other": stats(~w), "v_reversal": stats(v)}
        day_rows[name] = cells_out
    summary: dict[str, Any] = {}
    for name in PROBES:
        for bucket in ("worst", "other", "v_reversal"):
            vals = [c[bucket]["mean_partial"] for c in day_rows[name].values() if c[bucket]["mean_partial"] is not None]
            summary.setdefault(name, {})[bucket] = {"cells": len(vals), "median_of_cell_means": float(np.median(vals)) if vals else None,
                                                     "positive_cells": sum(1 for x in vals if x > 0.0)}
    # 最差日的市场状态分布与 BTC 日收益
    state_counts: dict[str, int] = {}
    btc_rets: list[float] = []
    for day in worst:
        s = states.get(day)
        if s is None:
            continue
        state_counts[s["state"]] = state_counts.get(s["state"], 0) + 1
        btc_rets.append(s["btc_ret"])
    state_counts["v_reversal"] = sum(1 for day in worst if states.get(day, {}).get("v_reversal"))
    worst_by_window = {name: sum(1 for day in worst if in_window(day) == name) for name in windows}

    # 2) V 型反转日拆腿（三组各自 + 中位）
    h0 = dense.hour_index(at.DEV_START)
    legs: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    for g in pc.GROUPS:
        fills = at.read_fills(outputs_root, TARGET_RUN, g, at.DEV_START, at.DEV_END)
        recon = at.reconstruct(dense, fills, TARGET_RUN, g, at.DEV_START, at.DEV_END, pools, tier_attribution=False)
        legs[g] = _leg_split_by_day(recon, fills, h0)
    v_rows: list[dict[str, Any]] = []
    for day in v_days:
        row: dict[str, Any] = {"date": day, **{k: states[day][k] for k in ("btc_ret", "breadth", "prev7_btc_ret")}, "window": in_window(day)}
        for g in pc.GROUPS:
            row[g] = dict(zip(("long", "short", "flat_before", "total"), legs[g].get(day, (0.0, 0.0, 0.0, 0.0)), strict=True))
        for k in ("long", "short", "flat_before", "total"):
            row[f"{k}_median"] = float(np.median([row[g][k] for g in pc.GROUPS]))
        v_rows.append(row)
    v_totals = {
        "n_days": len(v_rows),
        "median_group": {k: float(np.sum([r[f"{k}_median"] for r in v_rows])) for k in ("long", "short", "flat_before", "total")},
        "per_group": {g: {k: float(np.sum([r[g][k] for r in v_rows])) for k in ("long", "short", "flat_before", "total")} for g in pc.GROUPS},
        "n_long_lose": sum(1 for r in v_rows if r["long_median"] < 0.0), "n_short_lose": sum(1 for r in v_rows if r["short_median"] < 0.0),
        "in_windows": sum(1 for r in v_rows if r["window"]),
    }
    # 3) Phase 30 五大反转窗（只读引用入库数字；窗内 V 日 / 最差日计数；探针窗内 / 窗外读数）
    win_rows: list[dict[str, Any]] = []
    series00 = main_json["per_time"]["g1_0"]
    days00 = np.asarray(series00["days"])
    part00 = np.asarray(series00["partial"], dtype=np.float64)
    for name, (a, b) in windows.items():
        inside = (days00 >= a) & (days00 <= b)
        p_in = part00[inside & np.isfinite(part00)]
        win_rows.append({
            "name": name, "start": a, "end": b, "landed_cumulative": landed_rev["windows"][name],
            "n_v_days": sum(1 for d in v_days if a <= d <= b), "n_worst_days": worst_by_window[name],
            "main_probe_g1_00_mean_partial_inside": float(p_in.mean()) if p_in.size else None, "n_days_inside": int(p_in.size),
        })
    out = {
        "worst_days": {"n": len(worst), "dates": worst, "rule": "31A residuals._worst_days：BL_28_R1 三组 0.08% 档账本日收益中位数最差 10%（192 天）",
                       "market_state_counts": state_counts, "btc_ret_mean": float(np.mean(btc_rets)) if btc_rets else None, "by_window": worst_by_window},
        "probe_on_worst_days": {"cells": day_rows, "summary": summary},
        "v_reversal_days": {"rule": "K31A-4：前 7 日 BTC 累计 < −5% 且当日 Top-20 上涨占比 ≥ 75%", "days": v_rows, **v_totals},
        "phase30_reversal_windows": {"source": "reports/joint/phase30_arch_v3_adaptation_exec/comparison.json（只读引用，不重算）", "windows": win_rows,
                                     "landed_reversal_sum": landed_rev["sum"]},  # {"median": …, "groups": {g1, g2, g3}}
        "disclaimer": "最差日与 V 型反转日 / 五大反转窗都是事后标签，只用于排除误读，绝不进入任何交易信号。",
    }
    at.write_json(reports_dir / "worst_days.json", at.jsonable(out))
    (reports_dir / "worst_days.md").write_text(render_worst_days(out), encoding="utf-8", newline="\n")
    return out


def render_worst_days(out: dict[str, Any]) -> str:
    w, v, p = out["worst_days"], out["v_reversal_days"], out["phase30_reversal_windows"]
    L = [
        "# Phase 31B · Step 3 排除误读：最差 10% 交易日、V 型反转日拆腿与 Phase 30 五大反转窗", "",
        "- **" + out["disclaimer"] + "**", "",
        f"## 1. 31A 最差 10% 交易日（{w['n']} 天，{w['rule']}）", "",
        "- 市场状态分布：" + "；".join(f"{k} {n}" for k, n in sorted(w['market_state_counts'].items(), key=lambda kv: -kv[1])) + f"；最差日 BTC 日收益均值 {num(w['btc_ret_mean'], 4)}。",
        "- 落在 Phase 30 五大反转窗内的最差日：" + "；".join(f"{k} {n}" for k, n in w['by_window'].items()) + "。", "",
        "### 探针逐日读数：最差日 vs 其余日 vs V 型反转日（18 格各自均值的中位数，括号内为均值为正的格数）", "",
        "| 探针 | 最差日 偏相关 | 其余日 偏相关 | V 日 偏相关 | 最差日 原始 RankIC | 其余日 原始 | V 日 原始 |", "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in PROBES:
        cells = out["probe_on_worst_days"]["cells"][name]
        med = lambda bucket, key, cells=cells: float(np.median([c[bucket][key] for c in cells.values() if c[bucket][key] is not None]))  # noqa: E731
        pos = lambda bucket, cells=cells: sum(1 for c in cells.values() if c[bucket]["mean_partial"] is not None and c[bucket]["mean_partial"] > 0.0)  # noqa: E731
        tag = "**（主审）**" if name == pc.MAIN_PROBE else ""
        L.append(f"| `{name}`{tag} | {num(med('worst', 'mean_partial'))}（{pos('worst')} / 18） | {num(med('other', 'mean_partial'))}（{pos('other')} / 18） | "
                 f"{num(med('v_reversal', 'mean_partial'))}（{pos('v_reversal')} / 18） | {num(med('worst', 'mean_raw'))} | {num(med('other', 'mean_raw'))} | {num(med('v_reversal', 'mean_raw'))} |")
    g1 = out["probe_on_worst_days"]["cells"][pc.MAIN_PROBE]["g1_0"]
    L += [
        "",
        f"- 主审探针 `g1 × UTC 00`：最差 {g1['worst']['n_days']} 天里有效 {g1['worst']['n_valid']} 天，偏相关均值 {num(g1['worst']['mean_partial'])}、中位数 {num(g1['worst']['median_partial'])}、正占比 {num(g1['worst']['positive_rate'], 3, False)}；"
        f"其余天均值 {num(g1['other']['mean_partial'])}（正占比 {num(g1['other']['positive_rate'], 3, False)}）。",
        "", f"## 2. V 型反转日（{v['n_days']} 天；{v['rule']}）按决策前持仓符号拆腿", "",
        "- 单位 bps（初始净值）；每日各腿 = 该腿合约当日已实现 + 浮动 + 资金费 − 费用之和（31A `reconstruct` 逐小时增量，与日权益差逐日断言一致）；腿按当日 00:00 UTC 决策之前的持仓符号划分（决策前空仓的合约 = 当日新开），每格给 g1 / g2 / g3 三个数。",
        "", "| 日期 | BTC 日收益 | 广度 | 前 7 日 BTC | 所在反转窗 | 多腿 g1 / g2 / g3 | 空腿 g1 / g2 / g3 | 决策前空仓 g1 / g2 / g3 | 当日合计 g1 / g2 / g3 |", "|:---|---:|---:|---:|:---|---:|---:|---:|---:|",
    ]
    trip = lambda r, k: " / ".join(num(r[g][k] * 1e4, 1) for g in pc.GROUPS)  # noqa: E731
    for r in v["days"]:
        L.append(f"| {r['date']} | {num(r['btc_ret'], 4)} | {num(r['breadth'], 2, False)} | {num(r['prev7_btc_ret'], 3)} | {r['window'] or '—'} | {trip(r, 'long')} | {trip(r, 'short')} | {trip(r, 'flat_before')} | {trip(r, 'total')} |")
    L += [
        "", "- 全部 V 日合计（bps，逐组）：" + "；".join(f"{g} 多腿 {num(v['per_group'][g]['long'] * 1e4, 1)} / 空腿 {num(v['per_group'][g]['short'] * 1e4, 1)} / 决策前空仓 {num(v['per_group'][g]['flat_before'] * 1e4, 1)} / 当日合计 {num(v['per_group'][g]['total'] * 1e4, 1)}" for g in pc.GROUPS) + "。",
        f"- 多腿为负的 V 日 {v['n_long_lose']} 天、空腿为负的 V 日 {v['n_short_lose']} 天（按三组中位）；落在五大反转窗内的 V 日 {v['in_windows']} 天。",
        "", "## 3. Phase 30 五大反转事件窗（只读引用入库数字，不重算）", "",
        f"- 来源：`{p['source']}`；`BL_28_R1` 的累计净收益按 Phase 30 K30-2 口径（基准档日收益在窗内复合），直接引用。",
        "", "| 窗口 | 起 | 止 | BL_28_R1 累计（中位） | g1 | g2 | g3 | 窗内 V 日 | 窗内最差日 | 主探针 g1 × 00 窗内偏相关均值 | 窗内天数 |", "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p["windows"]:
        c = r["landed_cumulative"]
        L.append(f"| {r['name']} | {r['start']} | {r['end']} | {num(c['median'], 4)} | {num(c['groups']['g1'], 4)} | {num(c['groups']['g2'], 4)} | {num(c['groups']['g3'], 4)} | {r['n_v_days']} | {r['n_worst_days']} | {num(r['main_probe_g1_00_mean_partial_inside'])} | {r['n_days_inside']} |")
    s_ = p["landed_reversal_sum"]
    L += ["", f"- 五窗合计引用值（入库 `reversal.sum`）：中位 {num(s_['median'])}；" + " / ".join(f"{g} {num(s_['groups'][g])}" for g in pc.GROUPS) + "。", ""]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", default=str(_ROOT / "outputs"), help="既有本地输出根目录（只读：面板与 p23_blend_base_v2_r1 组级预测）")
    parser.add_argument("--reports-dir", default=str(_ROOT / DEFAULT_REPORTS), help="报告目录（缺省 reports/alpha_lab/phase31b_attrib）")
    args = parser.parse_args(argv)
    outputs_root, reports_dir = Path(args.outputs_root), Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dense, pools, aux, market, seconds = load_world(outputs_root)
    print(f"[p31b] dense {dense.n_symbols} symbols x {dense.n_hours} hours, pools {len(pools.pools)} months ({seconds:.1f}s)", flush=True)
    repro = step1_reproduce(outputs_root, reports_dir, dense, pools, aux, market)
    print(f"[p31b] Step 1 reproduce: max_abs_diff={repro['max_abs_diff']:.3e} reproduced={repro['reproduced']} ({time.perf_counter() - t0:.1f}s)", flush=True)
    decision = step2_cells(outputs_root, reports_dir, dense, pools, aux, market)
    g = decision["gate"]
    print(f"[p31b] Step 2 done ({time.perf_counter() - t0:.1f}s): early_median={g['early_median']} recent_median={g['recent_median']} passed={g['passed']}", flush=True)
    step3 = step3_worst_days(outputs_root, reports_dir, dense, pools, json.loads((reports_dir / "main.json").read_text(encoding="utf-8")))
    v = step3["v_reversal_days"]
    print(f"[p31b] Step 3 done ({time.perf_counter() - t0:.1f}s): worst_days={step3['worst_days']['n']} v_days={v['n_days']} "
          f"legs_bps(median group) long={v['median_group']['long'] * 1e4:.1f} short={v['median_group']['short'] * 1e4:.1f} total={v['median_group']['total'] * 1e4:.1f}", flush=True)
    return 0 if repro["reproduced"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
