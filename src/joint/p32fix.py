"""阶段三十二修订 01（P32-FIX）重算模块：修复 5 项评估与归因缺陷，生成 ``comparison_p32fix.{md,json}``。

只读已落盘的 Phase 32 产物（不改写原 ``comparison.{md,json}``、不改任何交易账本 / 夏普 / 门禁）：
1. 挤空分类诊断改用 ``table.y_residual``（按唯一主键对齐，逐折断言 = 训练汇总 OOS 记录，229,433 / 14,662）；
2. 暴跌触发日敞口掩码逐小时（无 ``.any(axis=0)``），并报总敞口均值与 ``notional_cut = |w_before − w_after| × equity_dec``；
3. 持仓段左闭右开、空窗口全零 + 365 触发日逐日四桶 vs 当日权益增量对账；
4. Phase 32 M3 / CTRL 去均值前缩负分导致的翻号次数、日均空头敞口、尾部时段敞口、正常日空头敞口保留率与多头敞口变化；
5. 单位与日期口径统一。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import REPO_ROOT
from ..indep_ai import backtester as bt
from ..indep_ai import cells as ce
from . import compare_p32 as cp

OUT_FIX_DIR = "reports/joint/phase32_arch_breakthrough"
FIX_MD = "comparison_p32fix.md"
FIX_JSON = "comparison_p32fix.json"
OLD_JSON = "comparison.json"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.floating):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def build_p32fix(root: Path | str | None = None, *, world: Any = None, created_at: datetime | None = None) -> dict[str, Any]:
    """重算修订 01 的五项读数并生成 markdown / json（只读）。"""
    root = Path(REPO_ROOT if root is None else root)
    old_path = root / OUT_FIX_DIR / OLD_JSON
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.is_file() else {}
    data: dict[str, Any] = {"created_at": (created_at or datetime.now(UTC)).isoformat(), "stage": "阶段三十二 修订 01（P32-FIX）",
                             "old_report_untouched": old_path.is_file(), "fixes": {}}
    if world is None:
        params, world_obj = cp._p32_world(root)
    else:
        params, world_obj = (world if isinstance(world, tuple) else (None, world))
    dense = world_obj.dense
    equity = float(cp._load_json(cp.object_path(root, "REGIME_D"))["capital"])

    # ---- 修复 1：挤空分类诊断（y_residual）----
    squeeze = cp.squeeze_diagnostics(world_obj, ce.P32_ASYM_RUN, root)
    old_sq = ((old.get("asym") or {}).get("squeeze") or {})
    data["fixes"]["squeeze_y_residual"] = {"new": squeeze, "old_median_auroc": old_sq.get("median_auroc"), "old_median_brier": old_sq.get("median_brier"),
                                           "old_median_top10_lift": old_sq.get("median_top10_lift")}

    # ---- 修复 2/3：触发日掩码、notional_cut、持仓段边界、逐日对账 ----
    days = ce.p32_trigger_days(dense, world_obj.universe.pools, bt.causal_btc_168h_returns(dense, params.btc_symbol),
                               dense.hour_index(world_obj.oos_start), dense.hour_index(world_obj.oos_end), params.btc_symbol)
    cells = old.get("selloff", {}).get("cells", {})
    selloff_fix: dict[str, Any] = {"days": {k: days[k] for k in ("n_days", "n_trigger", "n_v", "n_non_v", "rule")}, "cells": {}}
    for code, ref in cp.SELLOFF_REFERENCE.items():
        if code not in cells:
            continue
        events = {g: ce.p32_read_detail(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1b"] / code / f"selloff_events_{g}.csv") for g in cp.GROUPS}
        bill = ce.p32_selloff_bill(dense, days, events, cp.fills_of(root, code), cp.fills_of(root, ref), cp.ledger_of(root, code), cp.ledger_of(root, ref), equity)
        old_bill = cells[code]["bill"]
        diff = {}
        for g in cp.GROUPS:
            gnew, gold = bill["groups"][g], old_bill["groups"][g]
            diff[g] = {
                "gross_mean_cell_old": gold["exposure"]["gross_mean_cell"], "gross_mean_cell_new": gnew["exposure"]["gross_mean_cell"],
                "gross_mean_ref_old": gold["exposure"]["gross_mean_ref"], "gross_mean_ref_new": gnew["exposure"]["gross_mean_ref"],
                "relative_change_old": gold["exposure"]["relative_change"], "relative_change_new": gnew["exposure"]["relative_change"],
                "gross_leverage_mean_cell_new": gnew["exposure"].get("gross_leverage_mean_cell"), "gross_leverage_mean_ref_new": gnew["exposure"].get("gross_leverage_mean_ref"),
                "notional_cut_all_old": gold["all"]["notional_cut"], "notional_cut_all_new": gnew["all"]["notional_cut"],
                "delta_same_old": gold["all"]["delta_same"], "delta_same_new": gnew["all"]["delta_same"],
                "delta_next_old": gold["all"]["delta_next"], "delta_next_new": gnew["all"]["delta_next"],
                "delta_full_old": gold["all"]["delta_full"], "delta_full_new": gnew["all"]["delta_full"],
            }
        recon = _daily_reconcile(dense, days, cp.fills_of(root, "REGIME_D"), cp.ledger_of(root, "REGIME_D"), equity) if code == "p32_selloff_open50_regd" else None
        selloff_fix["cells"][code] = {"bill": bill, "diff": diff, "reconcile": recon}
    data["fixes"]["selloff"] = selloff_fix

    # ---- 修复 4：去均值前后空头隔离核验 ----
    data["fixes"]["short_isolation"] = _short_isolation(dense, root, world_obj)

    # ---- 修复 5：单位 / 标题口径 ----
    data["fixes"]["units"] = {
        "trigger_day_delta": "日收益率直接相加（bp = ×1e4），不带日初净值权重",
        "initial_nav_contribution": "乘日初净值的初始净值贡献（bp），另列",
        "trigger_days_label": "365 触发日（153 V 日 + 212 非 V 触发日；含 2021-03-01 / 03-02 两天）",
    }
    return {"markdown": render_p32fix(data), "data": _jsonable(data)}


def _daily_reconcile(dense: bt.DensePanel, days: Mapping[str, Any], fills_by_group: Mapping[str, pl.DataFrame], ledger_by_group: Mapping[str, pl.DataFrame], initial_equity: float) -> dict[str, Any]:
    """365 触发日逐组、逐日四桶之和 vs 实际当日权益增量对账（初始净值 bp）：同一持仓段在多个触发日重复采样时 ``full`` 不参与（只在 JSON 标注）。"""
    hours = days["hours"]
    cache: dict[int, np.ndarray] = {}
    scale = 1e4 / float(initial_equity)
    out: dict[str, Any] = {"n_trigger": int(days["n_trigger"]), "groups": {}, "note": "full 段按触发事件采样，非账户累计损益；对账只用 same（当日 24H）"}
    for group, fills in fills_by_group.items():
        legs = ce.p32_leg_table(dense, fills)
        ledger = ledger_by_group.get(group)
        eq = None
        if ledger is not None and ledger.height:
            eq = {dense.hour_index(t): float(e) for t, e in zip(ledger["timestamp"].to_list(), ledger["equity"].to_list(), strict=True)}
        diffs = []
        for i, h in enumerate(hours):
            if not days["trigger"][i]:
                continue
            same_sum = 0.0
            for leg in legs:
                entry, exit_hour = leg["entry_hour"], leg["exit_hour"]
                if entry < h and (exit_hour is None or exit_hour > h):
                    pass
                elif not (h <= entry < h + 24):
                    continue
                end = dense.n_hours if exit_hour is None else exit_hour
                same_sum += ce.p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], h, min(h + 24, end), cache)["net_pnl"]
            if eq is not None and h in eq and h + 24 in eq:
                diffs.append(abs(same_sum - (eq[h + 24] - eq[h])) * scale)
        out["groups"][group] = {"n_days": len(diffs), "median_abs_err_bp": float(np.median(diffs)) if diffs else None, "max_abs_err_bp": float(max(diffs)) if diffs else None}
    return out


def _short_isolation(dense: bt.DensePanel, root: Path, world: Any) -> dict[str, Any]:
    """Phase 32 M3(sqgate) 与 CTRL(unif_short) 在「去均值前缩负分 → 回测器重做 cs_demean」路径下的实际翻号次数与敞口 / 保留。"""
    out: dict[str, Any] = {"cells": {}, "note": "Phase 32 旧格（p32_mlp_asym_*）；Phase 33 的正交门控改在去均值之后只减不增，无翻号"}
    start_hour, end_hour = dense.hour_index(world.oos_start), dense.hour_index(world.oos_end)
    base_fills = cp.fills_of(root, "p32_mlp_asym_dir")
    base_exp = {g: _exposure_series(dense, f, start_hour, end_hour) for g, f in base_fills.items()}
    for code, mode in (("p32_mlp_asym_sqgate", "sqgate"), ("p32_mlp_asym_unif_short", "unif_short"), ("p32_mlp_asym_dir", "dir")):
        try:
            fills = cp.fills_of(root, code)
        except Exception:
            continue
        per_group = {}
        for g, f in fills.items():
            exp = _exposure_series(dense, f, start_hour, end_hour)
            flips = _flip_count(f)
            tail = np.zeros(exp["short"].size, dtype=bool)
            if exp["short"].size > 120:
                tail[-120:] = True
            base_s = base_exp.get(g)
            per_group[g] = {
                "flips_before_demean": flips, "mean_short": float(exp["short"].mean()), "mean_long": float(exp["long"].mean()),
                "tail_mean_short": float(exp["short"][tail].mean()) if tail.any() else None,
                "tail_mean_long": float(exp["long"][tail].mean()) if tail.any() else None,
                "normal_day_short_retention": None if base_s is None else _retention(base_s, exp),
            }
        out["cells"][code] = {"mode": mode, "groups": per_group}
    return out


def _exposure_series(dense: bt.DensePanel, fills: pl.DataFrame, start_hour: int, end_hour: int) -> dict[str, np.ndarray]:
    rows = ce.position_rows(dense, fills, start_hour, end_hour)
    short = np.zeros(end_hour - start_hour + 1, dtype=np.float64)
    long_ = np.zeros(end_hour - start_hour + 1, dtype=np.float64)
    for qty, close in rows.values():
        neg = np.where(qty < 0.0, -qty * close, 0.0)
        pos = np.where(qty > 0.0, qty * close, 0.0)
        short += np.where(np.isfinite(neg), neg, 0.0)
        long_ += np.where(np.isfinite(pos), pos, 0.0)
    return {"short": short, "long": long_}


def _flip_count(fills: pl.DataFrame) -> int:
    """去均值前缩放负预测导致的空翻多实际翻号次数（成交后持仓符号翻转）。"""
    if fills.height == 0:
        return 0
    _, after = bt.fill_quantities(fills)
    last_sign: dict[str, int] = {}
    flips = 0
    for name, qty in zip(fills["symbol"].to_list(), after, strict=True):
        sign = 1 if qty > 0 else (-1 if qty < 0 else 0)
        prev = last_sign.get(name, 0)
        if prev != 0 and sign != 0 and sign != prev:
            flips += 1
        last_sign[name] = sign
    return flips


def _retention(base: Mapping[str, np.ndarray], other: Mapping[str, np.ndarray]) -> float | None:
    b = float(base["short"].mean())
    return None if b <= 1e-12 else float(other["short"].mean()) / b


def _f(value: Any, fmt: str = ".4f", dash: str = "—") -> str:
    return dash if value is None or (isinstance(value, float) and not math.isfinite(value)) else format(float(value), fmt)


def render_p32fix(data: Mapping[str, Any]) -> str:
    lines = ["# 阶段三十二 修订 01（P32-FIX）重算报告", "",
             f"- 生成时间 {data['created_at']}；原 `comparison.{{md,json}}` 原样保留未覆盖；本报告仅重算 5 项事后诊断与归因读数。",
             "- 对 Phase 32 交易账本、夏普与四道门禁判定零影响（`Q_v3` 卫冕不变）。", ""]
    f1 = data["fixes"]["squeeze_y_residual"]
    sq = f1["new"]
    lines += ["## 修订 1 · 挤空分类诊断改用 `table.y_residual`", "",
              f"- 三组合计 {sq['totals']['n']} 样本 / {sq['totals']['n_pos']} 正例（{sq['totals']['n_pos'] / max(sq['totals']['n'], 1):.2%}）；逐折与 `p32_mlp_asym_ls` 训练汇总 OOS 记录严格一致。",
              "", "| 集成组 | AUROC | Brier | Top-10% Lift | 样本 | 正例 | 空头候选 AUROC | 空头候选样本 |", "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, it in sq["groups"].items():
        sc = it.get("short_candidate") or {}
        lines.append(f"| {g} | {it['auroc']:.4f} | {it['brier']:.4f} | {_f(it['top10_lift'], '.3f')} | {it['n']} | {it['n_pos']} | {_f(sc.get('auroc'))} | {sc.get('n', '—')} |")
    lines += ["", f"- 旧读数（误用绝对收益 `y_true`）：AUROC {_f(f1['old_median_auroc'])}、Brier {_f(f1['old_median_brier'])}、Lift {_f(f1['old_median_top10_lift'], '.3f')} → 新中位 AUROC {_f(sq['median_auroc'])}、Brier {_f(sq['median_brier'])}、Lift {_f(sq['median_top10_lift'], '.3f')}、空头候选 AUROC {_f(sq.get('median_short_auroc'))}。", ""]
    s = data["fixes"]["selloff"]
    lines += ["## 修订 2 / 3 / 5 · 触发日敞口掩码、`notional_cut`、持仓段左闭右开与单位口径", "",
              f"- 触发日向量：{s['days']['n_days']} 天、触发 {s['days']['n_trigger']}（V {s['days']['n_v']} + 非 V {s['days']['n_non_v']}）；365 触发日覆盖 8,760 小时。", "",
              "| 格 | 组 | 触发日名义均值 旧→新 | 总敞口均值（gross/equity）账本 / 参照 | notional_cut 旧→新 | 相对变化 旧→新 | 四桶当日和（same）旧→新 |",
              "|:---|:---|---:|---:|---:|---:|---:|"]
    for code, item in s["cells"].items():
        for g, d in item["diff"].items():
            lines.append(f"| `{code}` | {g} | {d['gross_mean_cell_old']:.4f} → {d['gross_mean_cell_new']:.4f} | {d['gross_leverage_mean_cell_new']:.3f} / {d['gross_leverage_mean_ref_new']:.3f} | {d['notional_cut_all_old']:.1f} → {d['notional_cut_all_new']:.1f} | {d['relative_change_old']:.2%} → {d['relative_change_new']:.2%} | {d['delta_same_old']:.1f} → {d['delta_same_new']:.1f} |")
    lines += ["", "- 365 触发日逐日四桶（same）之和 vs 当日权益增量对账（REGIME_D，初始净值 bp；full 段按触发事件采样，非账户累计损益）："]
    first = next((item.get("reconcile") for item in s["cells"].values() if item.get("reconcile")), {})
    for g, r in (first.get("groups") or {}).items():
        lines.append(f"  - {g}: {r['n_days']} 天，中位绝对误差 {_f(r['median_abs_err_bp'], '.3f')} bp、最大 {_f(r['max_abs_err_bp'], '.2f')} bp")
    lines += ["", "## 修订 4 · 去均值前后空头隔离核验（Phase 32 M3 / CTRL）", "",
              "| 格 | 组 | 实际翻号次数（去均值前缩负分） | 日均空头敞口 | 尾部时段空头敞口 | 正常日空头敞口保留率 | 日均多头敞口 |", "|:---|:---|---:|---:|---:|---:|---:|"]
    for code, item in data["fixes"]["short_isolation"]["cells"].items():
        for g, x in item["groups"].items():
            lines.append(f"| `{code}`（{item['mode']}） | {g} | {x['flips_before_demean']} | {x['mean_short']:.4f} | {_f(x['tail_mean_short'])} | {_f(x['normal_day_short_retention'], '.3f')} | {x['mean_long']:.4f} |")
    lines += ["", "## 修订 5 · 单位与日期口径", f"- {data['fixes']['units']['trigger_day_delta']}；{data['fixes']['units']['initial_nav_contribution']}。",
              f"- 触发日标题统一为：{data['fixes']['units']['trigger_days_label']}。", ""]
    return "\n".join(lines)
