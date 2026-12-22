#!/usr/bin/env python
"""阶段二十二 P0-A 的只读诊断入口（docs/PHASE22_REGISTER.md 第 2 节）：预测分歧怎样变成收益分歧。

四条对象（``G3F3`` / ``G3F3-db06`` / ``T2-db06`` / ``G2-0-new``）各自的三个集成组分别对齐预测、指令与逐小时账本：
1. 复算——带只读决策追踪的重放对入库汇总与本地明细，净夏普容差 1e-9；带钩子的重放对官方重放逐位相同；六个单相位重放；
2. 分叉段——每对组连续若干决策点上持仓方向向量都不同的极大区间，首次不同的环节与份额；
3. 同一时点 2 × 2——回测器的只读钩子在决策之前复制账户状态，分别送入本组与另一组的分数；
4. 逐折剔除敏感性；另出 |权益变化差| 最大的三段分叉实例的逐决策点对照表。

全程只读：不重训、不调参、不改任何交易、不读 2026-06-01 起的任何数据。汇总写
``reports/indep_ai/phase22_execution_stability/p0a_divergence.{md,json}``（随代码入库），逐段 / 逐决策点明细写 ``outputs/p22_divergence/``（不入库）。
``--smoke-test`` 用合成面板 + 伪造的四条对象「已入库」运行走完整条链路，只写 ``outputs/_p22_smoke/``，不写 ``reports/``。

用法：
    uv run python scripts/diagnose_phase22_divergence.py
    uv run python scripts/diagnose_phase22_divergence.py --smoke-test
    uv run python scripts/diagnose_phase22_divergence.py --no-detail      # 不写 outputs/p22_divergence/
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import divergence as dg  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

SMOKE_DIR = "outputs/_p22_smoke"
SMOKE_SEEDS: dict[str, tuple[int, int, int]] = {"G3F3": (1, 2, 3), "G3F3-db06": (1, 2, 3), "T2-db06": (11, 12, 13), "G2-0-new": (21, 22, 23)}
# Phase 19 P0 重放登记的规则键（scripts/replay_phase19_p0.py 落盘的子集；伪造树照抄）
REPLAY_RULE_KEYS = (
    "entry_thresh", "exit_thresh", "rebalance_deadband", "target_vol_ann", "n_eff", "max_single_weight", "max_gross_leverage", "sigma_min", "sigma_max", "stale_hours",
    "initial_equity", "periods_per_year", "decision_hours", "order_review_conservative", "order_risk_review", "decision_stride_days", "decision_day_phase",
    "deadband_post_scale", "no_reversal", "calibration", "crash_guard", "funding_filter_24h_cap", "signal_mode", "weight_state_mode", "net_exposure_cap",
    "portfolio_vol_target_ann", "portfolio_vol_lookback_days", "portfolio_vol_min_days", "portfolio_vol_scale_min", "portfolio_vol_scale_max",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"写入 {path.as_posix()}")


def _write_report(root: Path, data: dict[str, Any]) -> None:
    """汇总的 Markdown 与 JSON（入库位置由 ``root`` 决定：正式 = 仓库根目录，冒烟 = 伪造树）。"""
    folder = root / dg.REPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{dg.REPORT_NAME}.md").write_text(dg.render_markdown(data), encoding="utf-8", newline="\n")
    (folder / f"{dg.REPORT_NAME}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"写入 {(folder / dg.REPORT_NAME).as_posix()}.{{md,json}}")


def run(root: Path, *, detail: bool = True) -> dict[str, Any]:
    """正式路径：读开发面板 → 四条对象的对齐核对 → 逐条诊断（约 5 ~ 10 分钟，只用 CPU）。"""
    codes = tuple(dg.OBJECTS)
    params = {code: dg.object_params(root, code) for code in codes}
    world = ai.build_world(params[codes[0]], smoke=False)
    _, rules, sources, members = dg.load_object_inputs(root, codes, world)
    detail_dir = (root / dg.DETAILS / dg.DETAIL_DIR) if detail else None
    data = dg.build_divergence_report(root, world, codes, params, rules, sources, members, detail_dir=detail_dir, log=print)
    _write_report(root, data)
    return data


def _fabricate(
    fake: Path, world: ai.World, code: str, rules: bt.TradingRules, cost: bt.CostSpec, seeds: tuple[int, int, int],
) -> dict[str, dict[str, Any]]:
    """伪造一条对象的「已入库」运行：三个集成组各一份合成预测（``seeds`` 决定噪声），按正式口径回放后落盘汇总、逐小时账本、成交明细与
    预测文件；返回与 :func:`src.indep_ai.pipeline.load_reused_groups` 同构的三个集成组预测。"""
    table, pools = world.table, world.universe.pools
    tests = [ai.split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    hours = table.hour_idx[rows]
    out: dict[str, dict[str, Any]] = {}
    run_id = dg.OBJECTS[code]["predictions"]
    outputs, reports = fake / dg.DETAILS / run_id, fake / dg.AI_DIR / run_id
    outputs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"run_id": run_id, "runs": {}}
    replay: dict[str, Any] = {"rules": {key: getattr(rules, key) for key in REPLAY_RULE_KEYS}, "runs": {}}
    for index, (group, seed) in enumerate(zip(dg.GROUPS, seeds, strict=True)):
        rng = np.random.default_rng(1000 * (1 + seed) + index)
        pred = 0.0035 * np.sin(hours / 37.0 + table.symbol_idx[rows]) + 0.0025 * rng.standard_normal(rows.size)
        pl.DataFrame({
            "timestamp": pl.Series([table.start + int(hour) * ai.HOUR for hour in hours], dtype=pl.Datetime("ms", "UTC")),
            "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": fold_ids, "y_true": table.y[rows], "y_hat": pred, "sigma_day": table.sigma_day[rows],
        }).write_parquet(outputs / f"predictions_{group}.parquet")
        preds = bt.Predictions(hours, table.symbol_idx[rows], pred, table.sigma_day[rows])
        replayed = bt.replay(
            world.dense, pools, preds, rules, {dg.BASE_TAG: cost}, base_tag=dg.BASE_TAG, start=world.oos_start, end=world.oos_end, btc_ret=world.btc_ret, phases=bt.PHASE_HOURS
        )
        replayed["ledger"].write_csv(outputs / f"ledger_base_{group}.csv")
        replayed["fills"].write_csv(outputs / f"fills_base_{group}.csv")
        summary["runs"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if code == "G2-0-new":  # 没有 summaries 里的逐小时账本：照 Phase 19 P0 重放的结构落盘日收益与六个单相位
            level = replayed["levels"][dg.BASE_TAG]
            replay["runs"].setdefault("p18_or_g2_0", {"aggregate": {"per_group": {}}})["aggregate"]["per_group"][group] = {
                "levels": {dg.BASE_TAG: {
                    "sharpe": level["metrics"]["sharpe"], "total_return": level["metrics"]["total_return"], "max_drawdown": level["metrics"]["max_drawdown"],
                    "net": level["pnl"]["net"], "fees": level["pnl"]["sum_fees"], "funding": level["pnl"]["sum_funding"],
                    "turnover_annual": 12.0 * level["turnover"]["monthly_one_way_turnover"],
                }},
                "phases": {hour: block["metrics"]["sharpe"] for hour, block in replayed["phases"].items()},
                "daily_dates": level["daily_dates"], "daily_returns": level["daily_returns"],
            }
        out[group] = {
            "rows": rows, "pred": pred, "fold_ids": fold_ids,
            "member_folds": {str(s): [{"best_epoch": 1 + (k + s) % 4, "n_epochs": 6} for k in range(len(world.folds))] for s in range(3)},
        }
    if code == "G2-0-new":
        _write_json(fake / dg.AI_DIR / dg.P0_REPLAY, replay)
    else:
        _write_json(reports / "summary.json", summary)
    return out


def smoke(root: Path, out_root: Path | None = None) -> dict[str, Any]:
    """合成面板 + 伪造四条对象的「已入库」运行，走完整条链路；只写 ``outputs/_p22_smoke/``（或调用方给的 ``out_root``，测试并行时各用各的临时目录）。"""
    codes = tuple(dg.OBJECTS)
    params = {code: ai.smoke_params(dg.object_params(root, code)) for code in codes}
    world = ai.build_world(params[codes[0]], smoke=True)
    fake = out_root if out_root is not None else root / SMOKE_DIR
    if fake.exists():
        shutil.rmtree(fake)
    members, sources, rules = {}, {}, {}
    for code in codes:
        rules[code] = dg.object_rules(root, code)
        members[code] = _fabricate(fake, world, code, rules[code], params[code].cost.levels[dg.BASE_TAG], SMOKE_SEEDS[code])
        sources[code] = fake / dg.DETAILS / dg.OBJECTS[code]["predictions"]
    data = dg.build_divergence_report(
        fake, world, codes, params, rules, sources, members, detail_dir=fake / dg.DETAILS / dg.DETAIL_DIR, log=print
    )
    _write_report(fake, data)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二 P0-A 预测分歧怎样变成收益分歧（只读诊断）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板走完整条链路，只写 outputs/_p22_smoke/")
    parser.add_argument("--no-detail", action="store_true", help="不写 outputs/p22_divergence/ 的逐段 / 逐决策点明细")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录")
    args = parser.parse_args(argv)
    clock = time.perf_counter()
    data = smoke(Path(args.root)) if args.smoke_test else run(Path(args.root), detail=not args.no_detail)
    for code, item in data["objects"].items():
        sharpes = " / ".join(f"{item['groups'][group]['landed']['sharpe']:.4f}" for group in dg.GROUPS)
        pairs = "；".join(f"{pair} 分叉 {block['n_episodes']} 段（{data['verdicts'][code][pair]['verdict']}）" for pair, block in item["pairs"].items())
        print(f"{code}: 三组净夏普 {sharpes}；{pairs}")
    print(f"用时 {time.perf_counter() - clock:.1f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
