#!/usr/bin/env python
"""阶段十六 Step 1 换手归因的只读诊断（docs/PHASE16_COST_AWARE_SPEC.md 第 2 节；任务书 Step 1）。

两个子命令，各写一份汇总到 ``reports/indep_ai/phase16_cost_aware/``（随代码入库；逐腿明细只写 ``outputs/p16_turnover/<run_id>/``）：

1. ``sources``：对四条源账本（G2-0 / M0 / M2 / A1 的已入库运行）各做一次换手归因——读本地组级样本外预测，基准成本档上带只读决策追踪
   重放，**先对账**（入库汇总 + 本地成交 / 账本明细，任何一项对不上即报错、不做归因），再拆腿、挂决策、按动作与触发原因汇总
   → ``turnover_detail.json``；
2. ``controls``：四场不反手对照（``p16_nr_*``，已入库）与各自源账本逐集成组重放、对账，做逐段配对统计 → ``turnover_control.json``。

全程只读：不重训、不调参、不改任何交易。``--smoke-test`` 用合成面板走完整条链路（伪造一套已入库的源运行与对照运行），只写
``outputs/_p16_smoke/``，不写 ``reports/``。横向对比报告由 ``scripts/compare_phase16.py`` 只读这两份汇总生成。

用法：
    uv run python scripts/diagnose_phase16_turnover.py sources
    uv run python scripts/diagnose_phase16_turnover.py controls
    uv run python scripts/diagnose_phase16_turnover.py --smoke-test
    uv run python scripts/diagnose_phase16_turnover.py sources --root <仓库根目录>   # 测试时指向临时目录
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_SEALED_FROM, REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import compare_p16 as cp  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import turnover as tv  # noqa: E402
from src.indep_ai.universe import monthly_pools  # noqa: E402

SMOKE_DIR = "outputs/_p16_smoke"
GROUPS = ("g1", "g2", "g3")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"写入 {path.as_posix()}")


def _load(root: Path, run_id: str) -> tuple[ai.AiParams, dict[str, Any]]:
    """一场已入库运行的配置快照与汇总（独立 AI 线的入库目录）。"""
    folder = Path(root) / tv.AI_REPORTS / run_id
    cfg = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    return ai.load_params(cfg), json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def _replay(dense: bt.DensePanel, pools: dict, params: ai.AiParams, run_id: str, rep: str, summary: dict[str, Any], folds: list) -> tuple[bt.BacktestResult, dict]:
    """一个集成组：本地预测 → 带追踪重放 → 与入库汇总及本地明细对账（不过即报错）。"""
    base = params.cost.base_tag
    preds = tv.load_group_predictions(Path(params.output_dir) / run_id / f"predictions_{rep}.parquet", dense)
    result = tv.traced_replay(dense, pools, preds, params.rules, params.cost.levels[base], start=folds[0].test_start, end=folds[-1].test_end)
    fills_csv, ledger_csv = tv.read_local_details(Path(params.output_dir) / run_id, rep)
    reconciliation = tv.reconcile(result, summary["runs"][rep]["levels"][base], fills=fills_csv, ledger=ledger_csv, window=summary.get("window"))
    if not reconciliation["passed"]:
        failed = [name for name, item in reconciliation["checks"].items() if not item["ok"]]
        raise ValueError(f"{run_id} 的集成组 {rep} 重放与入库汇总对不上（{failed}），不做归因")
    return result, reconciliation


def _pieces(params: ai.AiParams, dense: bt.DensePanel) -> tuple[dict, list]:
    return monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools, ai.build_folds(params.folds)


def sources(root: Path, dense: bt.DensePanel | None = None, runs: tuple[dict[str, str], ...] = cp.TURNOVER_RUNS) -> dict[str, Any]:
    """四条源账本的换手归因 + position_episodes 的精确性核对（只描述）。"""
    out: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": cp.STAGE, "data": None, "window": None, "runs": {}, "position_episodes_check": {},
    }
    for run in runs:
        params, summary = _load(root, run["run_id"])
        if dense is None:
            dense = tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM)
        out["data"] = {"panel": str(params.panel_dir), "panel_start": params.data_start.isoformat(), "panel_end": params.data_end.isoformat(), "sealed_from": params.sealed_from.isoformat()}
        out["window"] = summary["window"]
        report, results = tv.attribute_run(root, run["run_id"], dense=dense, out_dir=Path(params.output_dir) / "p16_turnover" / run["run_id"])
        out["runs"][run["run_id"]] = report
        for rep, result in results.items():
            legacy = bt.position_episodes(dense, result.fills)
            exact = tv.holding_episodes(dense, result.fills)
            out["position_episodes_check"].setdefault(run["run_id"], {})[rep] = {
                "position_episodes_n": int(legacy.height), "opens_plus_reverses": int(result.fills["kind"].is_in([bt.OPEN, bt.REVERSE]).sum()),
                "position_episodes_open_end": int(legacy["exit_time"].is_null().sum()), "ledger_open_end": int(result.counts["n_open_end"]),
                "holding_episodes_n": int(exact.height), "holding_episodes_open_end": int(exact["exit_time"].is_null().sum()),
                "holding_episodes_net_sum": float(exact["net_pnl"].sum()), "ledger_net": float(result.pnl["net"]),
            }
        print(f"{run['code']} {run['run_id']}: 对账 {[report['groups'][rep]['reconciliation']['passed'] for rep in GROUPS]}，成交 {[report['groups'][rep]['n_fills'] for rep in GROUPS]}")
    _write_json(Path(root) / tv.OUT_DIR / tv.DETAIL_NAME, out)
    return out


def controls(root: Path, dense: bt.DensePanel | None = None, runs: tuple[dict[str, str], ...] = cp.TURNOVER_RUNS) -> dict[str, Any]:
    """四场不反手对照与各自源账本的逐段配对统计。对照配置只允许与源配置差 run.name / reuse_manifest 与 trading.no_reversal。"""
    out: dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": cp.STAGE, "window": None, "runs": {}}
    for run in runs:
        params, summary = _load(root, run["run_id"])
        ctrl, ctrl_summary = _load(root, run["control"])
        if dense is None:
            dense = tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM)
        if not ctrl.rules.no_reversal or params.rules.no_reversal:
            raise ValueError(f"{run['control']} 应当开启 trading.no_reversal、{run['run_id']} 应当关闭")
        pools, folds = _pieces(params, dense)
        out["window"] = summary["window"]
        out["runs"][run["run_id"]] = {"control_run_id": run["control"], "no_reversal_rule": ctrl.rules and bt.NO_REVERSAL_RULE, "groups": {}}
        for rep in GROUPS:
            original, rec_orig = _replay(dense, pools, params, run["run_id"], rep, summary, folds)
            control, rec_ctrl = _replay(dense, pools, ctrl, run["control"], rep, ctrl_summary, folds)
            pair = tv.compare_control(dense, original, control)
            pair["control_reconciliation"] = {"passed": rec_ctrl["passed"], "n_checks": rec_ctrl["n_checks"]}
            pair["n_exit_flip"] = ctrl_summary["runs"][rep]["levels"][ctrl.cost.base_tag].get("no_reversal", {}).get("n_exit_flip")
            out["runs"][run["run_id"]]["groups"][rep] = pair
            print(f"{run['code']} {rep}: 对账 {rec_orig['passed']}/{rec_ctrl['passed']}，反手新腿 {pair['n_reversal_legs']}，24h 内重开 {pair['n_reopened_within']}，避亏 {pair['avoided']:+.4f}，少赚 {pair['missed']:+.4f}")
    _write_json(Path(root) / tv.OUT_DIR / tv.CONTROL_NAME, out)
    return out


SMOKE_SOURCE, SMOKE_CONTROL = "p16_smoke_src", "p16_smoke_nr"
SMOKE_RUNS: tuple[dict[str, str], ...] = (
    {"code": "SMOKE", "run_id": SMOKE_SOURCE, "control": SMOKE_CONTROL, "model": "合成面板冒烟"},
)


def _synthetic_predictions(dense: bt.DensePanel, pools: dict, start: datetime, end: datetime, seed: int) -> bt.Predictions:
    """合成样本外预测：每个 UTC 00 决策时点、当月币池里前一根 K 线有效的合约各有一个人造分数（确定性的正弦 + 种子噪声）。"""
    rng = np.random.default_rng(seed)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    hours, symbols, scores, sigmas = [], [], [], []
    for hour in range(dense.hour_index(start), dense.hour_index(end) + 1, 24):
        stamps = [stamp for stamp in pools if stamp <= dense.time_of(hour)]
        for name in pools[max(stamps)] if stamps else ():
            j = index_of.get(name)
            if j is None or hour < 1 or not dense.valid[j, hour - 1]:
                continue
            hours.append(hour)
            symbols.append(j)
            scores.append(0.0035 * np.sin(hour / 37.0 + j) + 0.0012 * rng.standard_normal())
            sigmas.append(0.04)
    return bt.Predictions(np.asarray(hours, dtype=np.int64), np.asarray(symbols, dtype=np.int64), np.asarray(scores), np.asarray(sigmas))


def smoke(root: Path) -> None:
    """合成面板 + 伪造一套「已入库」的源运行与不反手对照运行，走完 sources / controls 两步；只写 ``outputs/_p16_smoke/``。"""
    import copy
    import shutil

    cfg = yaml.safe_load((root / "configs" / "indep_ai" / "p16_nr_m0.yaml").read_text(encoding="utf-8"))
    smoke_calendar = ai.smoke_params(ai.load_params(cfg))  # 合成面板的短日历（2 折 × 1 个月）：写回配置，伪造树的配置快照才是自洽的
    cfg["data"]["start"], cfg["data"]["end"] = smoke_calendar.data_start, smoke_calendar.data_end
    cfg["folds"] = {
        "fit_start": smoke_calendar.folds.fit_start, "oos_start": smoke_calendar.folds.oos_start, "oos_end": smoke_calendar.folds.oos_end,
        "test_months": smoke_calendar.folds.test_months, "n_folds": smoke_calendar.folds.n_folds, "val_days": smoke_calendar.folds.val_days,
        "purge_hours": smoke_calendar.folds.purge_hours,
    }
    params = ai.load_params(cfg)
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    start, end = world.oos_start, world.oos_end
    fake = root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    outputs, reports = fake / "outputs", fake / tv.AI_REPORTS
    for name, no_reversal in ((SMOKE_SOURCE, False), (SMOKE_CONTROL, True)):
        run_cfg = copy.deepcopy(cfg)
        run_cfg["run"] = {key: value for key, value in cfg["run"].items() if key != "reuse_manifest"}
        run_cfg["run"].update(name=name, output_dir=str(outputs), reports_dir=str(reports))
        if no_reversal:
            run_cfg["trading"]["no_reversal"] = True
        else:
            run_cfg["trading"].pop("no_reversal", None)
        run_params = ai.load_params(run_cfg)
        assert run_params.rules.no_reversal == no_reversal
        (reports / name).mkdir(parents=True)
        (reports / name / "config_snapshot.yaml").write_text(ai.snapshot(run_cfg, run_params), encoding="utf-8", newline="\n")
        summary: dict[str, Any] = {"model": {"kind": "smoke"}, "window": ai.window_info(run_params, world), "runs": {}}
        for rep, seed in zip(GROUPS, (7, 8, 9), strict=True):
            preds = _synthetic_predictions(dense, pools, start, end, seed)
            frame = pl.DataFrame({
                "timestamp": [dense.time_of(hour) for hour in preds.hour_idx], "symbol": [dense.symbols[j] for j in preds.symbol_idx],
                "fold": np.zeros(len(preds.hour_idx), dtype=np.int32), "y_true": np.zeros(len(preds.hour_idx)), "y_hat": preds.y_hat, "sigma_day": preds.sigma_day,
            })
            (outputs / name).mkdir(parents=True, exist_ok=True)
            frame.write_parquet(outputs / name / f"predictions_{rep}.parquet")
            levels, base_result = {}, None
            for tag, cost in run_params.cost.levels.items():
                result = bt.run_backtest(dense, pools, preds, run_params.rules, cost, start=start, end=end)
                levels[tag] = bt.evaluate(result, btc_ret={}, with_series=True)
                if tag == run_params.cost.base_tag:
                    base_result = result
            assert base_result is not None
            base_result.ledger.write_csv(outputs / name / f"ledger_base_{rep}.csv")
            base_result.fills.write_csv(outputs / name / f"fills_base_{rep}.csv")
            summary["runs"][rep] = {"levels": levels}
        _write_json(reports / name / "summary.json", summary)
    sources(fake, dense, SMOKE_RUNS)
    controls(fake, dense, SMOKE_RUNS)
    print(f"冒烟完成：伪造树在 {fake.as_posix()}（不入库）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十六 Step 1 换手归因的只读诊断")
    parser.add_argument("command", nargs="?", choices=("sources", "controls"), help="sources：四条源账本的归因；controls：不反手对照的配对统计")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板走完整条链路，只写 outputs/_p16_smoke/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    root = Path(args.root)
    clock = time.perf_counter()
    if args.smoke_test:
        smoke(root)
    elif args.command is None:
        parser.error("给出 sources / controls 之一，或 --smoke-test")
    else:
        {"sources": sources, "controls": controls}[args.command](root)
    print(f"用时 {time.perf_counter() - clock:.1f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
