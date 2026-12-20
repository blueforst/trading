#!/usr/bin/env python
"""阶段十九 P1-A / P1-B · 冻结预测在 P0 验收后同一回测器上的完整重放（docs/PHASE19_REGISTER.md 第 4.1 / 4.2 节）。

把各场已落盘的组级样本外预测（``outputs/<run_id>/predictions_<组>.parquet``，P1-B 的并行选轮对照另读 ``predictions_alt_<组>.parquet``）
全部送入同一套 P0 回测器规则（D0 状态机 + ``trading.deadband_post_scale`` + ``trading.order_risk_review`` + ``trading.order_review_conservative``），
做 5 档成本 + 6 相位的完整独立重放（不重训、不调参、不改任何阈值），逐组明细落盘到 ``outputs/phase19_p0_replay/``，紧凑汇总写入
``reports/indep_ai/phase19_reward/p0_replay.json``。

用法：
    uv run python scripts/replay_phase19_p0.py                     # 默认重放全部登记的 P1-A / P1-B 运行（已落盘预测）
    uv run python scripts/replay_phase19_p0.py --runs p16_c1_fee p19_a1_c1_fix
    uv run python scripts/replay_phase19_p0.py --alt --runs p19_b1_vol p19_b2_ic p19_b3_both
    uv run python scripts/replay_phase19_p0.py --smoke-test        # 合成世界 2 组 × 短窗口，只写 outputs/_p19_smoke/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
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

OUT_DIR = "reports/indep_ai/phase19_reward"
REPORT_NAME = "p0_replay"
DETAIL_DIR = "outputs/phase19_p0_replay"
SMOKE_DIR = "outputs/_p19_smoke/p0_replay"
P1A_RUNS: tuple[str, ...] = ("p19_a1_c1_fix", "p19_a2_c2_gross_fix", "p19_a3_c2_fix")  # 修正版三场
P1A_OLD: tuple[str, ...] = ("p16_c1_fee", "p16_c2_gross", "p16_c2_net")  # 同名旧版三场（无符号修正）
P1A_BASE = "p16_c0_seq"  # C0-seq 纯监督参照（同时是 P1-B 的 B0 = P）
P1B_RUNS: tuple[str, ...] = ("p19_b1_vol", "p19_b2_ic", "p19_b3_both")  # P1-B 三份新训练
P1B_BASE = "p16_c0_seq"
G2_REFERENCE = "p18_or_g2_0"  # G2-0 参照（= p13a_base 的冻结预测）；正式参照 p13a_base 与它同一份预测
P0_BASE_CONFIG = "configs/indep_ai/p18_or_c0_seq.yaml"  # D0 规则 + 缩放后死区 + 订单复核（再打开保守订单复核）
BASE_TAG = "0.0800%"
METRIC_KEYS = ("n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate",
               "worst_month", "worst_quarter")


def p0_rules(root: Path | None = None) -> bt.TradingRules:
    """P0 验收后的统一执行规则：p18_or_c0_seq 的 D0 交易映射 + 三个开关全开（含 order_review_conservative）。"""
    cfg = yaml.safe_load((REPO_ROOT / P0_BASE_CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    rules = params.rules
    if not (rules.deadband_post_scale and rules.order_risk_review):
        raise ValueError("p18_or_c0_seq 的配置没有打开缩放后死区与订单复核")
    return dataclasses.replace(rules, order_review_conservative=True)


def _panel_inputs(root: Path, run_id: str) -> dict[str, Any]:
    snap = yaml.safe_load((root / "reports" / "indep_ai" / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    params = ai.load_params(snap)
    return {"panel_dir": params.panel_dir, "data_start": params.data_start, "data_end": params.data_end, "folds": params.folds,
            "universe": params.universe, "cost": params.cost, "btc_symbol": params.btc_symbol, "repetitions": params.repetitions}


def _longest_run(mask: Any) -> int:
    if not mask.size:
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[0::2]).max()) if edges.size else 0


def _base_facts(ledger: Any, fills: Any, base: dict[str, Any]) -> dict[str, Any]:
    """基准档的防空仓清单（只读，与 compare_p16.useless_facts 同口径）：按成交前权益折算的换手、平均总敞口、持仓小时占比、
    最长空仓、最大回撤、最差月、净损益与成交笔数。"""
    equity = ledger["equity"].to_numpy().astype(np.float64)
    flat = ((ledger["n_long"] == 0) & (ledger["n_short"] == 0)).to_numpy()
    gross = ledger["gross_notional"].to_numpy().astype(np.float64)
    avg_gross = float(np.mean(np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0)))
    scaled = 0.0
    if fills.height:
        stamps_ms = ledger["timestamp"].dt.epoch("ms").to_numpy()
        fill_ms = fills["time"].dt.epoch("ms").to_numpy()
        order = np.searchsorted(stamps_ms, fill_ms)
        before = np.where(order <= 0, 1.0, equity[np.maximum(order - 1, 0)])
        notional = np.abs(fills["notional"].to_numpy().astype(np.float64))
        ok = before > 0.0
        scaled = float(np.sum(notional[ok] / before[ok]))
    n_days = int(base["metrics"]["n_days"])
    pnl = base["pnl"]
    net, fees = float(pnl["net"]), float(pnl["sum_fees"])
    pre_fee = net + fees
    turnover = 12.0 * float(base["turnover"]["monthly_one_way_turnover"])
    traded = float(base["turnover"]["one_way_traded_multiple"])
    return {
        "pre_fee_pnl": pre_fee, "fees": fees, "funding": float(pnl["sum_funding"]), "net": net,
        "price_pnl": float(pnl["sum_price_pnl"]) + float(pnl["unrealized_end"]),
        "fee_share_of_pre_fee": fees / pre_fee if pre_fee > 0.0 else None,
        "max_drawdown": float(base["metrics"]["max_drawdown"]), "worst_month": float(base["metrics"]["worst_month"]),
        "sharpe": float(base["metrics"]["sharpe"]), "turnover": turnover,
        "avg_gross_exposure": avg_gross, "flat_hours": int(flat.sum()), "flat_days": float(flat.sum()) / 24.0,
        "flat_share": float(flat.mean()) if flat.size else None, "holding_share": 1.0 - float(flat.mean()) if flat.size else None,
        "longest_flat_stretch_days": _longest_run(flat) / 24.0, "one_way_traded_multiple": traded,
        "net_per_traded": net / traded if traded else None, "turnover_per_exposure": turnover / avg_gross if avg_gross > 0.0 else None,
        "turnover_scaled": scaled / (n_days / 365.0) if n_days else None, "n_fills": int(fills.height), "n_hours": int(ledger.height),
    }


def replay_one(dense: Any, pools: Any, inputs: dict[str, Any], rules: bt.TradingRules, pred_path: Path, btc_ret: Any, folds: list[Any]) -> dict[str, Any]:
    """一组冻结预测在 P0 规则下的 5 档成本 + 6 相位完整重放，另记基准档的防空仓清单（只读）。"""
    preds = tv.load_group_predictions(pred_path, dense)
    replayed = bt.replay(
        dense, dict(pools), preds, rules, inputs["cost"].levels, base_tag=inputs["cost"].base_tag,
        start=folds[0].test_start, end=folds[-1].test_end, btc_ret=btc_ret, phases=bt.PHASE_HOURS, shock_top_quantile=0.05,
    )
    levels = replayed["levels"]
    base = levels[inputs["cost"].base_tag]
    facts = _base_facts(replayed["ledger"], replayed["fills"], base)
    return {
        "levels": levels, "phases": replayed["phases"], "base_facts": facts,
        "daily_dates": base.get("daily_dates"), "daily_returns": base.get("daily_returns"),
        "identity_error": max(float(level.get("identity_error") or 0.0) for level in levels.values()),
    }


def _stats(values: list[Any]) -> dict[str, Any]:
    nums = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not nums:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(nums)), "min": min(nums), "max": max(nums)}


def aggregate_groups(runs: dict[str, Any]) -> dict[str, Any]:
    """跨集成组的汇总（与流水线 ``aggregate`` 同一口径：逐指标取中位数 [min, max]）。"""
    groups = list(runs)
    first = runs[groups[0]]
    levels: dict[str, Any] = {}
    for tag in first["levels"]:
        levels[tag] = {
            "metrics": {key: _stats([runs[g]["levels"][tag]["metrics"].get(key) for g in groups]) for key in METRIC_KEYS},
            "pnl": {key: _stats([runs[g]["levels"][tag]["pnl"].get(key) for g in groups])
                    for key in ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")},
            "turnover": {key: _stats([runs[g]["levels"][tag]["turnover"].get(key) for g in groups])
                         for key in ("monthly_one_way_turnover", "daily_one_way_turnover", "one_way_traded_multiple")},
            "max_identity_error": max(float(runs[g]["levels"][tag].get("identity_error") or 0.0) for g in groups),
        }
    phase_stats = {
        hour: {"metrics": {key: _stats([runs[g]["phases"][hour]["metrics"].get(key) for g in groups]) for key in METRIC_KEYS}}
        for hour in first["phases"]
    }
    return {"levels": levels, "phases": phase_stats}


def compact(run_id: str, full: dict[str, Any]) -> dict[str, Any]:
    """入库汇总（不带逐日收益序列）：跨组中位数、逐组基准档指标 / 换手 / 损益与全部成本档的净夏普 / 净收益。"""
    runs = full["runs"]
    groups = list(runs)
    agg = aggregate_groups(runs)
    agg["groups"] = groups
    agg["per_group"] = {
        g: {
            "levels": {
                tag: {
                    "sharpe": block["metrics"].get("sharpe"), "total_return": block["metrics"].get("total_return"),
                    "max_drawdown": block["metrics"].get("max_drawdown"), "ann_return": block["metrics"].get("ann_return"),
                    "ann_vol": block["metrics"].get("ann_vol"), "worst_month": block["metrics"].get("worst_month"),
                    "net": block["pnl"].get("net"), "fees": block["pnl"].get("sum_fees"), "funding": block["pnl"].get("sum_funding"),
                    "turnover_annual": 12.0 * float(block["turnover"].get("monthly_one_way_turnover") or 0.0),
                    "turnover_scaled_multiple": block["turnover"].get("one_way_traded_multiple"),
                    "identity_error": block.get("identity_error"),
                }
                for tag, block in runs[g]["levels"].items()
            },
            "phases": {hour: block["metrics"].get("sharpe") for hour, block in runs[g]["phases"].items()},
            "facts": runs[g].get("base_facts"),
            "daily_dates": runs[g].get("daily_dates"), "daily_returns": runs[g].get("daily_returns"),
        }
        for g in groups
    }
    facts = [runs[g].get("base_facts") for g in groups if runs[g].get("base_facts")]
    agg["anti_flat_median"] = (
        {
            key: float(np.median([float(item[key]) for item in facts if item.get(key) is not None]))
            for key in ("avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "max_drawdown", "worst_month",
                        "turnover_scaled", "fees", "sharpe", "turnover")
        }
        if len(facts) == len(groups) else None
    )
    return {"run_id": run_id, "window": full["window"], "aggregate": agg,
            "max_identity_error": max(float(runs[g].get("identity_error") or 0.0) for g in groups)}


def replay_run(root: Path, run_id: str, *, rules: bt.TradingRules, shared: dict[str, Any], alt: bool = False) -> dict[str, Any]:
    """一场运行的集成组在 P0 规则下重放。``shared`` 缓存稠密面板 / 币池 / 日期（全部场次同面板）。"""
    inputs = _panel_inputs(root, run_id)
    if "dense" not in shared:
        shared["dense"] = tv.load_dense(inputs["panel_dir"], inputs["data_start"], inputs["data_end"], sealed_from=DEV_SEALED_FROM)
        shared["folds"] = ai.build_folds(inputs["folds"])
        shared["pools"] = un.monthly_pools(shared["dense"], inputs["folds"].fit_start, inputs["folds"].oos_end, inputs["universe"]).pools
        shared["btc_ret"] = bt.btc_daily_returns(
            shared["dense"], inputs["btc_symbol"], shared["folds"][0].test_start, shared["folds"][-1].test_end,
        )
    dense, pools, folds, btc_ret = shared["dense"], shared["pools"], shared["folds"], shared["btc_ret"]
    runs: dict[str, Any] = {}
    prefix = "predictions_alt_" if alt else "predictions_"
    for rep in inputs["repetitions"]:
        pred_path = root / "outputs" / run_id / f"{prefix}{rep}.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(f"缺少 {run_id} 的 {rep} 组冻结预测：{pred_path}")
        runs[rep] = replay_one(dense, pools, inputs, rules, pred_path, btc_ret, folds)
    window = {"oos_start": folds[0].test_start.isoformat(), "oos_end": folds[-1].test_end.isoformat(), "n_folds": len(folds)}
    return {"run_id": run_id + ("_alt" if alt else ""), "groups": list(runs), "window": window, "runs": runs}


def smoke(root: Path) -> dict[str, Any]:
    """合成世界：短日历 2 折、2 组、合成预测，验证整条重放链路（只写 outputs/_p19_smoke/p0_replay/）。"""
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((REPO_ROOT / P0_BASE_CONFIG).read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    folds = world.folds
    rules = p0_rules(root)
    btc_ret = bt.btc_daily_returns(dense, params.btc_symbol, folds[0].test_start, folds[-1].test_end)
    runs_out: dict[str, Any] = {}
    for name, seed in (("smoke_a", 31), ("smoke_b", 131)):
        preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=seed)
        replayed = bt.replay(
            dense, dict(pools), preds, rules, params.cost.levels, base_tag=params.cost.base_tag, start=world.oos_start,
            end=world.oos_end, btc_ret=btc_ret, phases=bt.PHASE_HOURS, shock_top_quantile=0.05,
        )
        base = replayed["levels"][params.cost.base_tag]
        runs_out[name] = {"levels": replayed["levels"], "phases": replayed["phases"], "daily_dates": base.get("daily_dates"),
                          "daily_returns": base.get("daily_returns"), "base_facts": _base_facts(replayed["ledger"], replayed["fills"], base),
                          "identity_error": max(float(v.get("identity_error") or 0.0) for v in replayed["levels"].values())}
    window = {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_folds": len(folds)}
    full = {"run_id": "smoke", "groups": list(runs_out), "window": window, "runs": runs_out}
    return compact("smoke", full)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十九 P1-A / P1-B 冻结预测的 P0 回测器换规则重放")
    parser.add_argument("--runs", nargs="*", default=None, help="要重放的 run_id（缺省为已落盘预测的全部 P1-A / P1-B 运行）")
    parser.add_argument("--alt", action="store_true", help="同时重放 P1-B 的 predictions_alt_<组>.parquet（并行选轮对照）")
    parser.add_argument("--smoke-test", action="store_true", help="合成世界短窗口 2 组，只写 outputs/_p19_smoke/p0_replay/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    started = time.perf_counter()
    if args.smoke_test:
        data = smoke(root)
        folder = root / SMOKE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{REPORT_NAME}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(folder / f"{REPORT_NAME}.json")
        return 0
    rules = p0_rules(root)
    registered = (*P1A_OLD, *P1A_RUNS, P1A_BASE, *P1B_RUNS, G2_REFERENCE)
    runs = list(args.runs) if args.runs else [rid for rid in registered if (root / "outputs" / rid / "predictions_g1.parquet").exists()]
    shared: dict[str, Any] = {}
    detail = root / DETAIL_DIR
    detail.mkdir(parents=True, exist_ok=True)
    folder = root / OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / f"{REPORT_NAME}.json"
    summary: dict[str, Any] = {"created_at": None, "runs": {}, "alt_runs": {}, "rules": dataclasses.asdict(rules), "base_tag": BASE_TAG}
    if args.runs and report_path.exists():  # 只重放子集时并入已有汇总（保留其余场次）
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        summary["runs"].update(previous.get("runs") or {})
        summary["alt_runs"].update(previous.get("alt_runs") or {})
    for run_id in runs:
        t0 = time.perf_counter()
        full = replay_run(root, run_id, rules=rules, shared=shared)
        (detail / f"{run_id}.json").write_text(json.dumps(jsonable(full), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        summary["runs"][run_id] = compact(run_id, full)
        print(f"{run_id}: {time.perf_counter() - t0:.1f}s")
    if args.alt:
        for run_id in runs:
            if not (root / "outputs" / run_id / "predictions_alt_g1.parquet").exists():
                continue
            t0 = time.perf_counter()
            full = replay_run(root, run_id, rules=rules, shared=shared, alt=True)
            (detail / f"{run_id}_alt.json").write_text(json.dumps(jsonable(full), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            summary["alt_runs"][run_id] = compact(run_id + "_alt", full)
            print(f"{run_id} (alt): {time.perf_counter() - t0:.1f}s")
    summary["created_at"] = datetime.now(tz=UTC).isoformat(timespec="seconds")
    summary["elapsed_sec"] = time.perf_counter() - started
    report_path.write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(folder / f"{REPORT_NAME}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
