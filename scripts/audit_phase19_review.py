#!/usr/bin/env python
"""阶段十九 P0 · 保守订单复核的历史审计（docs/PHASE19_REGISTER.md 第 2.2 节）。

固定旧预测、零重训：先对 C0-seq（``p18_or_c0_seq``）与 G2-0（``p18_or_g2_0``），再对 15 场 Phase 18 路径
（``p18_or_{g2_0,m0,m2,c0_seq}``、``p18_fr_c0_seq_{2d,2d_ph1,3d,3d_ph1,3d_ph2}``、``p18_{m2_seq,t256,bshuffle,h24,h48,h72}``）逐组做两条路径的重放：

* 旧路径：与入库汇总一致的阶段十八执行规则（``deadband_post_scale: true`` + ``order_risk_review: true``，保守复核关闭）；
* 保守路径：同一份预测与同一套规则，只把 ``order_review_conservative`` 打开。

每条重放先核账务恒等式（≤ 1e-9）；旧路径必须与入库汇总、本地成交 / 账本明细逐项对账通过（24 项），对不上直接报错、
不补算、不猜。统计口径：受影响订单与名义（旧 / 新成交按 (时刻, 合约) 对齐后新增 / 撤销 / 改写的笔数与名义）、手续费变化、
净值变化及其价格 / 资金费 / 浮动损益分解、复核动作计数、最坏场景与执行后敞口的超限笔数 / 最大超出幅度（百分点）。

写 ``reports/indep_ai/phase19_reward/review_audit.{md,json}``（随代码入库）；不重跑训练、不调参、不改任何阈值。

用法：
    uv run python scripts/audit_phase19_review.py
    uv run python scripts/audit_phase19_review.py --smoke-test    # 合成世界走完整条链路，只写 outputs/_p19_smoke/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_SEALED_FROM, REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import turnover as tv  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

STAGE = "阶段十九 P0 · 保守订单复核历史审计（固定旧预测、零重训）"
OUT_DIR = "reports/indep_ai/phase19_reward"
REPORT_NAME = "review_audit"
SMOKE_DIR = "outputs/_p19_smoke"
DETAIL_DIR = "outputs/phase19_review_audit"
PRIMARY = ("p18_or_c0_seq", "p18_or_g2_0")  # 先 C0-seq（新基线），再 G2-0
ALL_RUNS: tuple[str, ...] = (
    "p18_or_c0_seq", "p18_or_g2_0", "p18_or_m0", "p18_or_m2",
    "p18_fr_c0_seq_2d", "p18_fr_c0_seq_2d_ph1", "p18_fr_c0_seq_3d", "p18_fr_c0_seq_3d_ph1", "p18_fr_c0_seq_3d_ph2",
    "p18_m2_seq", "p18_t256", "p18_bshuffle", "p18_h24", "p18_h48", "p18_h72",
)
TOL = 1e-9  # 账务恒等式与分解残差的容差（docs/PHASE19_REGISTER.md 2.2）
WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，窗口后段同时是历史研究对照窗；"
    "上面任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"
)
SCOPE_NOTE = (
    "固定旧预测（各场入库运行已落盘的组级预测）在两条执行规则上重放：旧路径（保守复核关闭，与入库汇总逐项对账）与"
    "保守路径（只打开 trading.order_review_conservative）。历史审计不做重训、不调参、不改变任何既有阈值。"
)


def _over(net: float, gross: float, cap: float | None, limit: float) -> tuple[float, float]:
    """``(净敞口超出幅度, 总名义超出幅度)``（未超限记 0，单位权重）。"""
    net_over = max(0.0, abs(net) - cap) if cap is not None else 0.0
    gross_over = max(0.0, gross - limit)
    return net_over, gross_over


def _decision_stats(result: bt.BacktestResult) -> dict[str, Any]:
    """逐决策四项组合（pre / eff / post）与逐小时盯市的超限笔数与最大超出幅度（百分点）。"""
    assert result.exposure is not None, "需要带敞口追踪的重放"
    cap, limit = result.rules.net_exposure_cap, result.rules.max_gross_leverage
    rows = result.exposure.decisions
    out: dict[str, Any] = {"n_decisions": len(rows)}
    for name in ("pre", "eff", "post"):
        n_breach = 0
        max_net = max_gross = 0.0
        max_abs_net = max_g = 0.0
        for row in rows:
            net, gross = float(row[f"{name}_net"]), float(row[f"{name}_gross"])
            no, go = _over(net, gross, cap, limit)
            n_breach += int(no > 1e-12 or go > 1e-12)
            max_net, max_gross = max(max_net, no), max(max_gross, go)
            max_abs_net, max_g = max(max_abs_net, abs(net)), max(max_g, gross)
        out[name] = {
            "n_breach": n_breach, "max_net_over_pp": 100.0 * max_net, "max_gross_over_pp": 100.0 * max_gross,
            "max_abs_net": max_abs_net, "max_gross": max_g,
        }
    hours = result.exposure.frames()["hours"]
    nets, grosses = hours["mtm_net"].to_numpy(), hours["mtm_gross"].to_numpy()
    n_hour = 0
    max_net = max_gross = 0.0
    for net, gross in zip(nets, grosses, strict=True):
        no, go = _over(float(net), float(gross), cap, limit)
        n_hour += int(no > 1e-12 or go > 1e-12)
        max_net, max_gross = max(max_net, no), max(max_gross, go)
    out["mtm_hours"] = {
        "n_hours": int(hours.height), "n_breach": n_hour,
        "max_net_over_pp": 100.0 * max_net, "max_gross_over_pp": 100.0 * max_gross,
    }
    return out


def _review_stats(result: bt.BacktestResult) -> dict[str, Any]:
    """账本级复核汇总（复核前后的超限、无解、各类复核动作与必要减仓的费用 / 名义）。"""
    if result.review is None:
        return {}
    keys = (
        "n_decisions", "n_pre_breach", "n_eff_breach", "n_infeasible", "max_pre_net", "max_pre_gross", "max_eff_net", "max_eff_gross",
        "n_review_compressed", "n_review_cut", "n_review_forced", "n_risk_reduce", "risk_reduce_fills",
        "risk_reduce_notional", "risk_reduce_fees", "conservative",
    )
    out = {key: result.review[key] for key in keys if key in result.review}
    if "scenarios" in result.review:
        out["scenarios"] = result.review["scenarios"]
    return out


def _fills_diff(old: pl.DataFrame, new: pl.DataFrame) -> dict[str, Any]:
    """按 (时刻, 合约) 对齐两条路径的成交明细：新增 / 撤销 / 改写的成交笔数与名义。"""
    old_map: dict[tuple[int, str], dict[str, Any]] = {}
    for row in old.select(["time", "symbol", "kind", "qty_delta", "notional", "fee"]).to_dicts():
        old_map[(int(row["time"].timestamp()), row["symbol"])] = row
    new_map: dict[tuple[int, str], dict[str, Any]] = {}
    for row in new.select(["time", "symbol", "kind", "qty_delta", "notional", "fee"]).to_dicts():
        new_map[(int(row["time"].timestamp()), row["symbol"])] = row
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: list[tuple[int, str]] = []
    for key in sorted(set(old_map) & set(new_map)):
        a, b = old_map[key], new_map[key]
        if (a["kind"] != b["kind"] or abs(float(a["qty_delta"]) - float(b["qty_delta"])) > 1e-12
                or abs(float(a["notional"]) - float(b["notional"])) > 1e-12):
            changed.append(key)
    affected = sorted(set(added) | set(removed) | set(changed))
    notional = 0.0
    for key in affected:
        row = new_map.get(key) or old_map[key]
        notional += abs(float(row["notional"]))
    return {
        "fills_old": int(old.height), "fills_new": int(new.height),
        "n_added": len(added), "n_removed": len(removed), "n_changed": len(changed),
        "n_affected": len(affected), "affected_notional": notional,
        "affected_fee_old": math.fsum(abs(float(old_map[k]["fee"])) for k in affected if k in old_map),
        "affected_fee_new": math.fsum(abs(float(new_map[k]["fee"])) for k in affected if k in new_map),
    }


def audit_one(
    dense: Any, pools: Any, preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *, start: Any, end: Any,
    landed_level: dict[str, Any] | None = None, fills: pl.DataFrame | None = None, ledger: pl.DataFrame | None = None,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """一个集成组的一对重放（旧路径 + 保守路径），先对账再统计。返回两组统计与差异。"""
    old = bt.run_backtest(dense, dict(pools), preds, rules, cost, start=start, end=end)
    if old.review is None or "conservative" in old.review:
        raise ValueError("旧路径必须是阶段十八订单复核（保守开关关闭）")
    if old.identity_error > TOL:
        raise ValueError(f"旧路径账务恒等式误差 {old.identity_error:.3e} > {TOL}")
    reconciliation: dict[str, Any] = {}
    if landed_level is not None:
        rec = tv.reconcile(old, landed_level, fills=fills, ledger=ledger, window=window)
        if not rec["passed"]:
            failed = [name for name, item in rec["checks"].items() if not item["ok"]]
            raise ValueError(f"旧路径重放与入库汇总对不上（{failed}），停止审计")
        reconciliation = {
            "passed": True, "n_checks": int(rec["n_checks"]), "missing": rec["missing"],
            "max_daily_returns_abs_diff": float(rec["checks"]["daily_returns.max_abs_diff"]["abs_diff"]),
            "max_fills_abs_diff": float(rec["checks"]["fills.max_abs_numeric_diff"]["abs_diff"]) if "fills.max_abs_numeric_diff" in rec["checks"] else None,
            "max_ledger_equity_abs_diff": float(rec["checks"]["ledger.equity.max_abs_diff"]["abs_diff"]) if "ledger.equity.max_abs_diff" in rec["checks"] else None,
        }
    new_rules = dataclasses.replace(rules, order_review_conservative=True)
    new = bt.run_backtest(dense, dict(pools), preds, new_rules, cost, start=start, end=end)
    if new.identity_error > TOL:
        raise ValueError(f"保守路径账务恒等式误差 {new.identity_error:.3e} > {TOL}")
    if new.review is None or not new.review.get("conservative"):
        raise ValueError("保守路径没有登记 conservative 复核汇总")
    decomposition = {
        "delta_net": new.pnl["net"] - old.pnl["net"],
        "delta_price": new.pnl["sum_price_pnl"] - old.pnl["sum_price_pnl"],
        "delta_funding": new.pnl["sum_funding"] - old.pnl["sum_funding"],
        "delta_fees": new.pnl["sum_fees"] - old.pnl["sum_fees"],
        "delta_unrealized": new.pnl["unrealized_end"] - old.pnl["unrealized_end"],
    }
    decomposition["residual"] = decomposition["delta_net"] - (
        decomposition["delta_price"] + decomposition["delta_funding"] - decomposition["delta_fees"] + decomposition["delta_unrealized"]
    )
    if abs(decomposition["residual"]) > TOL:
        raise ValueError(f"净值变化分解残差 {decomposition['residual']:.3e} > {TOL}")
    return {
        "old": {
            "pnl": {key: float(value) for key, value in old.pnl.items()}, "identity_error": float(old.identity_error),
            "exposure": _decision_stats(old), "review": _review_stats(old),
            "max_mtm_leverage": float(old.max_mtm_leverage),
        },
        "new": {
            "pnl": {key: float(value) for key, value in new.pnl.items()}, "identity_error": float(new.identity_error),
            "exposure": _decision_stats(new), "review": _review_stats(new),
            "max_mtm_leverage": float(new.max_mtm_leverage),
        },
        "difference": {
            "delta_net": decomposition["delta_net"], "delta_fees": decomposition["delta_fees"],
            "decomposition": decomposition, **_fills_diff(old.fills, new.fills),
        },
        "reconciliation": reconciliation,
    }


def _load_run(root: Path, run_id: str, dense: Any, pools: Any, folds: list[Any]) -> dict[str, Any]:
    summary_path = root / "reports" / "indep_ai" / run_id / "summary.json"
    snapshot_path = root / "reports" / "indep_ai" / run_id / "config_snapshot.yaml"
    if not summary_path.exists() or not snapshot_path.exists():
        raise FileNotFoundError(f"缺少已入库汇总或配置快照：{run_id}（{summary_path}）")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))["config"]
    params = ai.load_params(snapshot)
    if not (params.rules.deadband_post_scale and params.rules.order_risk_review) or params.rules.order_review_conservative:
        raise ValueError(f"{run_id} 的新基线配置必须同时打开缩放后死区与旧订单复核、关闭保守复核")
    base = params.cost.base_tag
    start, end = folds[0].test_start, folds[-1].test_end
    if str(summary["window"]["oos_start"])[:16] != start.isoformat()[:16] or str(summary["window"]["oos_end"])[:16] != end.isoformat()[:16]:
        raise ValueError(f"{run_id} 的样本外窗口与 21 折开发验证窗不一致：{summary['window']}")
    run_dir = Path(params.output_dir) / run_id
    groups: dict[str, Any] = {}
    for rep in params.repetitions:
        if rep not in summary["runs"]:
            raise ValueError(f"{run_id} 的入库汇总缺少集成组 {rep}")
        pred_path = run_dir / f"predictions_{rep}.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(f"缺少本地样本外预测：{pred_path}")
        preds = tv.load_group_predictions(pred_path, dense)
        fills, ledger = tv.read_local_details(run_dir, rep)
        groups[rep] = audit_one(
            dense, pools, preds, params.rules, params.cost.levels[base], start=start, end=end,
            landed_level=summary["runs"][rep]["levels"][base], fills=fills, ledger=ledger, window=summary["window"],
        )
    return {
        "run_id": run_id, "model_kind": params.model_kind,
        "decision_stride_days": params.rules.decision_stride_days, "decision_day_phase": params.rules.decision_day_phase,
        "deadband_post_scale": params.rules.deadband_post_scale, "order_risk_review": params.rules.order_risk_review,
        "base_tag": base, "groups": groups,
    }


def _run_rollup(entry: dict[str, Any]) -> dict[str, Any]:
    """一场运行跨三个集成组的中位数 / 合计（报告表格用；分组成绩另在 JSON 的 groups 里保留）。"""
    groups = list(entry["groups"].values())

    def median(values: list[float]) -> float:
        ordered = sorted(values)
        n = len(ordered)
        return ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])

    def total(key: str) -> float:
        return math.fsum(g["difference"][key] for g in groups)

    def review_sum(key: str) -> int:
        return sum(int(g["new"]["review"].get(key, 0)) for g in groups)

    old_pre = [g["old"]["exposure"]["pre"]["max_net_over_pp"] for g in groups]
    old_pre_g = [g["old"]["exposure"]["pre"]["max_gross_over_pp"] for g in groups]
    old_post = [g["old"]["exposure"]["post"]["max_net_over_pp"] for g in groups]
    old_post_g = [g["old"]["exposure"]["post"]["max_gross_over_pp"] for g in groups]
    new_eff = [g["new"]["exposure"]["eff"]["max_net_over_pp"] for g in groups]
    new_eff_g = [g["new"]["exposure"]["eff"]["max_gross_over_pp"] for g in groups]
    new_post = [g["new"]["exposure"]["post"]["max_net_over_pp"] for g in groups]
    new_post_g = [g["new"]["exposure"]["post"]["max_gross_over_pp"] for g in groups]
    scen = {}
    for key in ("long_only", "short_only", "all_filled", "pending_restore"):
        items = [g["new"]["review"]["scenarios"][key] for g in groups]
        scen[key] = {
            "n_breach_total": sum(int(it["n_breach"]) for it in items),
            "max_net_over_pp": 100.0 * max(float(it["max_net_over"]) for it in items),
            "max_gross_over_pp": 100.0 * max(float(it["max_gross_over"]) for it in items),
        }
    return {
        "old_net_median": median([g["old"]["pnl"]["net"] for g in groups]),
        "new_net_median": median([g["new"]["pnl"]["net"] for g in groups]),
        "delta_net_median": median([g["difference"]["delta_net"] for g in groups]),
        "delta_fees_median": median([g["difference"]["delta_fees"] for g in groups]),
        "affected_orders_total": sum(int(g["difference"]["n_affected"]) for g in groups),
        "affected_notional_total": total("affected_notional"),
        "affected_fee_old_total": total("affected_fee_old"),
        "affected_fee_new_total": total("affected_fee_new"),
        "review_actions": {
            "compressed": review_sum("n_review_compressed"), "cut": review_sum("n_review_cut"),
            "forced": review_sum("n_review_forced"), "risk_reduce": review_sum("n_risk_reduce"),
            "infeasible": review_sum("n_infeasible"), "eff_breach": review_sum("n_eff_breach"),
            "pre_breach": review_sum("n_pre_breach"),
        },
        "max_excess_pp": {
            "old_pre_net": max(old_pre), "old_pre_gross": max(old_pre_g),
            "old_post_net": max(old_post), "old_post_gross": max(old_post_g),
            "new_eff_net": max(new_eff), "new_eff_gross": max(new_eff_g),
            "new_post_net": max(new_post), "new_post_gross": max(new_post_g),
            "scenarios": scen,
        },
        "n_checks": sorted({int(g["reconciliation"]["n_checks"]) for g in groups}),
        "max_identity_error": max(max(g["old"]["identity_error"], g["new"]["identity_error"]) for g in groups),
    }


def run_all(root: Path) -> dict[str, Any]:
    """装载全部 15 场入库运行（面板只装一次），逐场逐组做旧 / 保守两条路径的重放与对账。"""
    missing = [run_id for run_id in ALL_RUNS if not (root / "reports" / "indep_ai" / run_id / "summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"缺少已入库汇总：{', '.join(missing)}（十五场运行必须齐全，不补算、不猜）")
    first_snapshot = yaml.safe_load((root / "reports" / "indep_ai" / ALL_RUNS[0] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    first = ai.load_params(first_snapshot)
    build_first = ai.build_folds(first.folds)
    folds = build_first
    dense = tv.load_dense(first.panel_dir, first.data_start, first.data_end, sealed_from=DEV_SEALED_FROM)
    pools = un.monthly_pools(dense, first.folds.fit_start, first.folds.oos_end, first.universe).pools
    for run_id in ALL_RUNS[1:]:
        snapshot = yaml.safe_load((root / "reports" / "indep_ai" / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        other = ai.load_params(snapshot)
        same_folds = (first.folds.oos_start, first.folds.oos_end, first.folds.test_months, first.folds.n_folds) == (
            other.folds.oos_start, other.folds.oos_end, other.folds.test_months, other.folds.n_folds
        )  # purge_hours 只在训练段隔离（H48 / H72 为 76h），测试窗逐折相同
        if not same_folds or (other.panel_dir, other.data_start, other.data_end, other.universe, other.cost, other.repetitions) != (
            first.panel_dir, first.data_start, first.data_end, first.universe, first.cost, first.repetitions
        ):
            raise ValueError(f"{run_id} 的面板 / 切分测试窗 / 币池规则 / 成本档 / 集成组与 {ALL_RUNS[0]} 不一致，不能同台对照")
    runs: dict[str, Any] = {}
    for run_id in ALL_RUNS:
        started = time.perf_counter()
        entry = _load_run(root, run_id, dense, pools, folds)
        entry["rollup"] = _run_rollup(entry)
        entry["seconds"] = time.perf_counter() - started
        runs[run_id] = entry
    return {
        "created_at": None,  # 由 build_report 填
        "stage": STAGE,
        "window": {"oos_start": folds[0].test_start.isoformat(), "oos_end": folds[-1].test_end.isoformat(), "n_folds": len(folds)},
        "primary": list(PRIMARY), "runs": runs,
        "window_note": WINDOW_NOTE, "scope_note": SCOPE_NOTE, "smoke": False,
    }


def _aggregate(runs: dict[str, Any]) -> dict[str, Any]:
    """十五场汇总：受影响订单、复核动作、净值 / 手续费变化分布与超限幅度。"""
    rollups = {run_id: entry["rollup"] for run_id, entry in runs.items()}
    deltas = [rollups[run_id]["delta_net_median"] for run_id in ALL_RUNS]
    fees = [rollups[run_id]["delta_fees_median"] for run_id in ALL_RUNS]
    return {
        "n_runs": len(runs),
        "affected_orders_total": sum(int(r["affected_orders_total"]) for r in rollups.values()),
        "affected_notional_total": math.fsum(float(r["affected_notional_total"]) for r in rollups.values()),
        "review_actions_total": {
            key: sum(int(r["review_actions"][key]) for r in rollups.values())
            for key in ("compressed", "cut", "forced", "risk_reduce", "infeasible", "eff_breach", "pre_breach")
        },
        "runs_net_improved": sum(1 for value in deltas if value > 0.0),
        "runs_net_worsened": sum(1 for value in deltas if value < 0.0),
        "min_delta_net_median": min(deltas), "max_delta_net_median": max(deltas),
        "min_delta_fees_median": min(fees), "max_delta_fees_median": max(fees),
        "max_old_pre_net_over_pp": max(r["max_excess_pp"]["old_pre_net"] for r in rollups.values()),
        "max_old_pre_gross_over_pp": max(r["max_excess_pp"]["old_pre_gross"] for r in rollups.values()),
        "max_new_eff_net_over_pp": max(r["max_excess_pp"]["new_eff_net"] for r in rollups.values()),
        "max_new_eff_gross_over_pp": max(r["max_excess_pp"]["new_eff_gross"] for r in rollups.values()),
        "max_new_post_net_over_pp": max(r["max_excess_pp"]["new_post_net"] for r in rollups.values()),
        "max_new_post_gross_over_pp": max(r["max_excess_pp"]["new_post_gross"] for r in rollups.values()),
        "checks_all_passed": all(g["reconciliation"].get("passed", False) for e in runs.values() for g in e["groups"].values()),
        "missing_local_details": sorted({
            item for e in runs.values() for g in e["groups"].values() for item in g["reconciliation"].get("missing", [])
        }),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):,.{digits}f}"


def render_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# 阶段十九 P0 · 保守订单复核历史审计",
        "",
        f"- 生成时间：{data['created_at']}",
        f"- 阶段：{data['stage']}",
        f"- 数据：固定旧预测（15 场 Phase 18 入库运行的组级样本外预测，3 个集成组），基准单边成本 0.08%，同窗 {data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}（{data['window']['n_folds']} 折）。",
        f"- 口径：{data['scope_note']}",
        f"- 窗口性质：{data['window_note']}",
        "- 对账：旧路径（保守开关关闭）逐场逐组与入库汇总 / 本地成交与账本明细对账 24 项全部通过；两条路径账务恒等式误差 ≤ 1e-9；净值变化按价格 / 资金费 / 手续费 / 浮动损益分解的残差 ≤ 1e-9。",
        "",
    ]
    agg = data["aggregate"]
    lines += [
        "## 一、十五场汇总",
        "",
        f"- 受影响成交（新增 / 撤销 / 改写，按 (时刻, 合约) 对齐）：**{agg['affected_orders_total']:,}** 笔，名义合计 **{agg['affected_notional_total']:,.4f}**（初始净值单位）。",
        f"- 复核动作（三组合计）：压缩 {agg['review_actions_total']['compressed']:,} 笔、撤销 {agg['review_actions_total']['cut']:,} 笔、"
        f"必要减仓 {agg['review_actions_total']['risk_reduce']:,} 笔（其中穿过死区的强制减仓 {agg['review_actions_total']['forced']:,} 笔）、"
        f"无解 {agg['review_actions_total']['infeasible']:,} 次、有效组合仍超限 {agg['review_actions_total']['eff_breach']:,} 次。",
        f"- 各组中位净值变化：改善 {agg['runs_net_improved']} / 15 场、恶化 {agg['runs_net_worsened']} / 15 场；"
        f"范围为 [{agg['min_delta_net_median']:+.4f}, {agg['max_delta_net_median']:+.4f}]；各组中位手续费变化范围 [{agg['min_delta_fees_median']:+.4f}, {agg['max_delta_fees_median']:+.4f}]。",
        f"- 决策时最大超出（百分点）：旧路径复核前 净 {agg['max_old_pre_net_over_pp']:.2f} / 总名义 {agg['max_old_pre_gross_over_pp']:.2f}；"
        f"保守路径有效组合 净 {agg['max_new_eff_net_over_pp']:.2f} / 总名义 {agg['max_new_eff_gross_over_pp']:.2f}；"
        f"保守路径成交后 净 {agg['max_new_post_net_over_pp']:.2f} / 总名义 {agg['max_new_post_gross_over_pp']:.2f}。",
        f"- 对账：全部通过 = `{agg['checks_all_passed']}`；缺失本地明细：{agg['missing_local_details'] or '无'}。",
        "",
    ]
    # 先 C0-seq、G2-0，再其余
    order = list(PRIMARY) + [run_id for run_id in ALL_RUNS if run_id not in PRIMARY]
    lines += [
        "## 二、先 C0-seq 与 G2-0（逐组）",
        "",
        "| 运行 | 组 | 旧净值 | 保守净值 | Δ净值 | Δ手续费 | 受影响成交 | 受影响名义 | 保守压缩 / 撤销 / 必要减仓 | 无解 | 有效组合超限 | 旧复核前最大超出(净/总) | 保守有效最大超出(净/总) | 成交后最大超出(净/总) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | :--- |",
    ]
    for run_id in PRIMARY:
        entry = data["runs"][run_id]
        for rep, g in entry["groups"].items():
            lines.append(_group_row(run_id, rep, g))
    lines += [
        "",
        "## 三、十五场 Phase 18 路径（逐组）",
        "",
        "| 运行 | 组 | 旧净值 | 保守净值 | Δ净值 | Δ手续费 | 受影响成交 | 受影响名义 | 保守压缩 / 撤销 / 必要减仓 | 无解 | 有效组合超限 | 旧复核前最大超出(净/总) | 保守有效最大超出(净/总) | 成交后最大超出(净/总) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | :--- |",
    ]
    for run_id in order:
        entry = data["runs"][run_id]
        for rep, g in entry["groups"].items():
            lines.append(_group_row(run_id, rep, g))
    lines += [
        "",
        "## 四、逐场中位数（跨三个集成组）",
        "",
        "| 运行 | 主动调仓日历 | 旧净值中位 | 保守净值中位 | Δ净值中位 | Δ手续费中位 | 受影响成交合计 | 受影响名义合计 | 无解合计 | 最大超出(旧复核前 净/总) | 最大超出(保守有效 净/总) | 最大超出(保守成交后 净/总) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for run_id in order:
        entry = data["runs"][run_id]
        r = entry["rollup"]
        me = r["max_excess_pp"]
        cal = "每日" if entry["decision_stride_days"] == 1 else f"{entry['decision_stride_days']} 日 · 阶段 {entry['decision_day_phase']}"
        lines.append(
            f"| {run_id} | {cal} | {r['old_net_median']:.4f} | {r['new_net_median']:.4f} | {r['delta_net_median']:+.4f} | {r['delta_fees_median']:+.4f} | "
            f"{r['affected_orders_total']:,} | {r['affected_notional_total']:.4f} | {r['review_actions']['infeasible']:,} | "
            f"{me['old_pre_net']:.2f}/{me['old_pre_gross']:.2f} | {me['new_eff_net']:.2f}/{me['new_eff_gross']:.2f} | {me['new_post_net']:.2f}/{me['new_post_gross']:.2f} |"
        )
    lines += [
        "",
        "## 五、保守路径四场景（跨三组合计，最坏上 / 下侧与总名义）",
        "",
        "| 场景 | 超限决策点数（合计） | 最大净额超出(百分点) | 最大总名义超出(百分点) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key in ("long_only", "short_only", "all_filled", "pending_restore"):
        items = [data["runs"][run_id]["rollup"]["max_excess_pp"]["scenarios"][key] for run_id in ALL_RUNS]
        lines.append(
            f"| {key} | {sum(int(it['n_breach_total']) for it in items):,} | {max(float(it['max_net_over_pp']) for it in items):.2f} | "
            f"{max(float(it['max_gross_over_pp']) for it in items):.2f} |"
        )
    infeasible_runs = [run_id for run_id in ALL_RUNS if data["runs"][run_id]["rollup"]["review_actions"]["infeasible"] > 0]
    lines += [
        "",
        "## 六、口径说明",
        "",
        "1. 旧路径的「复核前组合」（`pre`）是阶段十八路径这一小时的真实组合；它的最大超出即修复前历史审计报告里量到的执行敞口。",
        "2. 保守路径的「有效组合」（`eff`）是复核之后实际要发的订单组合；`n_eff_breach` 只在无解（`infeasible`）时允许出现："
        "受保护平仓 / 退池 / 同向减仓把另一侧推过上限、或原仓本身超限，而可减仓合约全部减到 0 仍不可行，按登记只禁止加重违规的新增并记录原因。"
        + (f"本次出现无解的运行：{', '.join(infeasible_runs)}。" if infeasible_runs else "本次没有无解。"),
        "3. 四场景按登记第 2.2 节重算：`long_only` / `short_only` 只确认对应方向的腿、其余按保留仓位；`all_filled` 全部成交；`pending_restore` 只把顺延旧单按目标成交。"
        "它们用于诊断「未确认订单不释放额度」的最坏情形，不是正式账本；正式账本的 `eff` 是复核后的有效订单组合。",
        "4. 「受影响成交」按 (时刻, 合约) 对齐新旧两路径的成交明细：新增 / 撤销 / 改写的成交合一计数；名义取该笔在对应路径的绝对名义。"
        "复核动作计数来自 `result.review`（逐决策点数之和，三组合计）。",
        "5. 本审计只报告差异，不判定哪条路径更优；是否把保守复核设为新默认由研发团队裁定。",
        "",
    ]
    return "\n".join(lines)


def _group_row(run_id: str, rep: str, g: dict[str, Any]) -> str:
    d = g["difference"]
    n, o = g["new"], g["old"]
    rv = n["review"]
    me_o, me_n = o["exposure"], n["exposure"]
    return (
        f"| {run_id} | {rep} | {o['pnl']['net']:.4f} | {n['pnl']['net']:.4f} | {d['delta_net']:+.4f} | {d['delta_fees']:+.4f} | "
        f"{d['n_affected']:,} | {d['affected_notional']:.4f} | "
        f"{rv.get('n_review_compressed', 0)} / {rv.get('n_review_cut', 0)} / {rv.get('n_risk_reduce', 0)} | {rv.get('n_infeasible', 0)} | {rv.get('n_eff_breach', 0)} | "
        f"{me_o['pre']['max_net_over_pp']:.2f}/{me_o['pre']['max_gross_over_pp']:.2f} | "
        f"{me_n['eff']['max_net_over_pp']:.2f}/{me_n['eff']['max_gross_over_pp']:.2f} | "
        f"{me_n['post']['max_net_over_pp']:.2f}/{me_n['post']['max_gross_over_pp']:.2f} |"
    )


def build_report(root: Path | None = None, *, bundle: dict[str, Any] | None = None, created_at: str | None = None) -> tuple[str, dict[str, Any]]:
    from datetime import datetime, timezone

    data = dict(bundle) if bundle is not None else run_all(root or REPO_ROOT)
    data["created_at"] = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    if "aggregate" not in data:
        data["aggregate"] = _aggregate(data["runs"])
    markdown = render_markdown(data)
    return markdown, data


def smoke_bundle() -> dict[str, Any]:
    """合成世界上的完整条链路：阶段十六冒烟面板 + 合成样本外预测；两个假运行 × 两个集成组；对账用自身旧重放结果（必然自洽）。"""
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    folds = ai.build_folds(params.folds)
    runs: dict[str, Any] = {}
    groups = list(params.repetitions)[:2]
    for run_id, seed_base in (("smoke_a", 31), ("smoke_b", 131)):
        rep_groups: dict[str, Any] = {}
        for k, rep in enumerate(groups):
            preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=seed_base + 7 * k)
            old = bt.run_backtest(dense, pools, preds, params.rules, params.cost.levels[params.cost.base_tag], start=world.oos_start, end=world.oos_end)
            landed = bt.evaluate(old, btc_ret=world.btc_ret, with_series=True)
            rep_groups[rep] = audit_one(
                dense, pools, preds, params.rules, params.cost.levels[params.cost.base_tag], start=world.oos_start, end=world.oos_end,
                landed_level=landed, fills=None, ledger=None, window={"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat()},
            )
        runs[run_id] = {
            "run_id": run_id, "model_kind": params.model_kind, "decision_stride_days": 1, "decision_day_phase": 0,
            "deadband_post_scale": True, "order_risk_review": True, "base_tag": params.cost.base_tag, "groups": rep_groups,
        }
    # 为了让 render 的 ALL_RUNS 循环不出 KeyError，合成世界把同一份结构复制到全部 run_id 名下
    full_runs: dict[str, Any] = {}
    for run_id in ALL_RUNS:
        source = runs["smoke_a"] if run_id in PRIMARY else runs["smoke_b"]
        entry = {**source, "run_id": run_id, "rollup": _run_rollup(source)}
        full_runs[run_id] = entry
    return {
        "stage": STAGE, "smoke": True, "primary": list(PRIMARY), "runs": full_runs,
        "window": {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_folds": len(folds)},
        "window_note": WINDOW_NOTE, "scope_note": SCOPE_NOTE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十九 P0 保守订单复核历史审计（只读）")
    parser.add_argument("--smoke-test", action="store_true", help="合成世界走完整条链路，只写 outputs/_p19_smoke/，不写 reports/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if args.smoke_test:
        markdown, data = build_report(bundle=smoke_bundle())
        folder = Path(args.root) / SMOKE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / REPORT_NAME
    else:
        markdown, data = build_report(Path(args.root))
        folder = Path(args.root) / OUT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / REPORT_NAME
    stem.with_suffix(".json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8", newline="\n")
    print(stem.with_suffix(".md"))
    agg = data["aggregate"]
    print(f"runs={agg['n_runs']} affected={agg['affected_orders_total']} delta_net_range=[{agg['min_delta_net_median']:+.4f}, {agg['max_delta_net_median']:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
