#!/usr/bin/env python
"""【独立 AI 线 · 阶段三十三 Track 2】千 U AI 腿零重训格入口（Track 2A 结构精简 + Track 2B 遗留线索终局裁定；
docs/PHASE33_REGISTER.md 口径 K33-4 ~ K33-7；docs/phase33_matrix.yaml）。

用法::

    uv run python scripts/run_phase33_cells.py --list
    uv run python scripts/run_phase33_cells.py --track 2a                 # 五格连续 + 三档千 U 币安过滤（四档费率）
    uv run python scripts/run_phase33_cells.py --track 2b                 # short80 / 正交化挤空门控（+ 匹配对照）/ tcn cs_zscore
    uv run python scripts/run_phase33_cells.py --cells p33_tcn_zscore
    uv run python scripts/run_phase33_cells.py --workers 3 --cells p33_ai_base_sc,p33_ai_ex_top5,p33_ai_conc_neff4

每格落盘 ``<track 目录>/runs/<格>/{summary.json,summary.md,config_snapshot.yaml}`` 与完成标记；逐单明细留 ``outputs/p33_*_cells/<格>/``
（不入库）。已落盘的格拒绝覆写。全部新开关默认关闭；不读封存盲测集、实盘前瞻封存区与任何 ``outputs/paper_*`` 账本，不训练、不调参。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402

P33_GRID = "binance_usdm"
CTRL_CELL = "p33_asym_orth_ctrl"
CTRL_TARGET = "p33_asym_sqgate_orth"


def landed(root: Path, cell: ce.Cell33) -> str:
    return ce.cell_state(root / cell.directory / cell.id)["state"]


def select(args: argparse.Namespace) -> list[ce.Cell33]:
    every = ce.p33_cells()
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in every}]
        if unknown:
            raise SystemExit(f"不在阶段三十三登记的格清单里：{unknown}")
        return [cell for cell in every if cell.id in wanted]
    if not args.track:
        raise SystemExit("要么用 --cells 指定格，要么用 --track 指定 2a / 2b")
    return [cell for cell in every if cell.track == args.track]


def _ctrl_targets(summary: dict[str, Any]) -> dict[str, float]:
    """被对照格（p33_asym_sqgate_orth）逐组的实际日均空头敞口（名义 ÷ 权益）。"""
    out: dict[str, float] = {}
    for group, block in summary["groups"].items():
        value = (block.get("exposure") or {}).get("mean_short")
        if value is None or not np.isfinite(float(value)):
            raise RuntimeError(f"{CTRL_TARGET} 组 {group} 的汇总没有日均空头敞口")
        out[group] = float(value)
    return out


def _ctrl_scale_for_group(worlds: ce.P32Worlds, cell: ce.Cell33, world: Any, group: str, target: float, member: dict[str, Any]) -> float:
    """空头敞口匹配对照的逐组统一 ``short_weight_scale``：对 c ∈ [0.05, 1.0] 做 6 轮二分，使对照账本的实际日均空头敞口最接近 target。"""
    import dataclasses

    from src.indep_ai import backtester as bt
    from src.indep_ai import divergence as dg

    base_rules = ce.p33_rules(worlds.root, cell)
    base_tag = ce.P33_PRIMARY
    cost = ce.p33_levels((base_tag,))[base_tag]
    start_hour = world.dense.hour_index(world.oos_start)
    end_hour = world.dense.hour_index(world.oos_end)
    preds = dg.predictions_of(world, member)

    def exposure_at(scale: float) -> float:
        rules = dataclasses.replace(base_rules, short_weight_scale=float(scale))
        res = bt.run_backtest(world.dense, world.universe.pools, preds, rules, cost, start=world.oos_start, end=world.oos_end, aux=world.aux, folds=world.folds)
        return ce.p33_short_exposure(world.dense, res.fills, res.ledger, start_hour, end_hour)["mean_short"]

    hi = exposure_at(1.0)
    if hi <= target + 1e-6:
        return 1.0
    lo_c, hi_c = 0.05, 1.0
    best_c, best_err = 1.0, abs(hi - target)
    for _ in range(6):
        mid = 0.5 * (lo_c + hi_c)
        mid_exposure = exposure_at(mid)
        err = abs(mid_exposure - target)
        if err < best_err:
            best_c, best_err = mid, err
        if mid_exposure > target:
            hi_c = mid
        else:
            lo_c = mid
    return float(round(best_c, 4))


def _run_one(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    from src.indep_ai import pipeline as ai

    root = Path(spec["root"])
    cell = ce.p33_find_cell(spec["cell"])
    log_lines: list[str] = []
    worlds = ce.P32Worlds(root)
    scales: dict[str, float] | None = None
    if cell.control_of is not None:
        target_cell = ce.p33_find_cell(cell.control_of)
        target_summary = json.loads((root / target_cell.directory / target_cell.id / "summary.json").read_text(encoding="utf-8"))
        targets = _ctrl_targets(target_summary)
        cfg = yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8"))
        world = worlds.world(ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id))
        scales = {}
        for group in ce.P33_GROUPS:
            member, _, _ = ce.p33_members(root, cell, worlds, world, group=group)
            scales[group] = _ctrl_scale_for_group(worlds, cell, world, group, targets[group], member)
    started = time.perf_counter()
    summary, details = ce.p33_run_cell(root, cell, worlds, log=log_lines.append, control_scales=scales)
    path = ce.p33_write_cell(worlds.out_root, summary, details, ce.p33_cell_snapshot(root, summary))
    return cell.id, {"path": str(path), "elapsed_sec": time.perf_counter() - started, "log": log_lines}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="列出全部格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--track", default="", help="2a / 2b")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数（1 = 顺序）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.root
    cells = ce.p33_cells()
    if args.list:
        for cell in cells:
            print(f"{cell.track:>2}  {cell.id:<28} {landed(root, cell)}")
        return 0
    picked = select(args)
    pending = [cell for cell in picked if landed(root, cell) == ce.STATE_MISSING]
    blocked = [cell for cell in picked if landed(root, cell) not in (ce.STATE_MISSING, ce.STATE_COMPLETED)]
    if blocked:
        raise SystemExit(f"以下格已存在但未通过完成核验（拒绝覆写，交研发团队裁定）：{[(c.id, landed(root, c)) for c in blocked]}")
    print(f"阶段三十三零重训格：{len(picked)} 个登记，{len(pending)} 个待跑", flush=True)
    if not pending:
        return 0
    # P0-2 fail-closed：匹配对照格必须先有已完成的正交门控格（缺证即拒绝）
    for cell in pending:
        if cell.control_of is not None and landed(root, ce.p33_find_cell(cell.control_of)) != ce.STATE_COMPLETED:
            raise SystemExit(f"{cell.id} 依赖 {cell.control_of}，但后者尚未完成（fail-closed 拒绝运行）")
    if len(pending) == 1 or args.workers <= 1:
        for cell in pending:
            name, info = _run_one({"cell": cell.id, "root": str(root)})
            print(f"[{name}] 完成：{info['elapsed_sec']:.1f}s → {info['path']}", flush=True)
        return 0
    specs = [{"cell": cell.id, "root": str(root)} for cell in pending]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(specs))) as pool:
        for name, info in pool.map(_run_one, specs):
            print(f"[{name}] 完成：{info['elapsed_sec']:.1f}s → {info['path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
