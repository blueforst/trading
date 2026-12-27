"""【阶段二十八 Track 1】零重训信号层大小周期结合格入口（docs/PHASE28_REGISTER.md 第 3.2 节、口径 K28-2 ~ K28-4）。

用法::

    uv run python scripts/run_phase28_mh_blend.py --list                  # 登记的 6 个格与落盘状态
    uv run python scripts/run_phase28_mh_blend.py                         # 按登记顺序跑全部未落盘的格
    uv run python scripts/run_phase28_mh_blend.py --cells p28_mh_24_168_eq  # 指定的格（逗号分隔）

每格落盘 ``reports/indep_ai/phase28_mh/runs/<格>/`` 的汇总、快照与完成标记，逐单明细留 ``outputs/p28_mh_cells/<格>/``（不入库）；
``weighted`` 格另把合成的组级预测落盘 ``outputs/<格 ID>/``（``predictions_g*.parquet`` + 来源 / 权重 / SHA-256 登记），已落盘的格拒绝覆写。
只读三个已入库预测源的 ``predictions_g*.parquet`` 与开发面板 / Batch 2 开发面板（读入硬断言封存），不训练、不调参、绝不回写源预测文件。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402


def _quiet(line: str) -> None:
    return None


def show(root: Path, matrix: dict[str, Any]) -> None:
    cells = ce.p28_mh_cells(matrix)
    for cell in cells:
        state = ce.cell_state(ce.p28_mh_summary_path(root, cell).parent)
        label = "已落盘" if state["state"] == ce.STATE_COMPLETED else state["state"] + (f"（{state['marker']}）" if state["marker"] else "")
        blend = " + ".join(f"{weight:g}×{name}" for name, weight in cell.weights) + ("" if cell.gate_source is None else f" 门控 {cell.gate_source}")
        print(f"{cell.id:26s} {cell.mode:11s} {blend:34s} {cell.signal_mode:10s} {cell.entry_thresh:g} / {cell.exit_thresh:g}  落盘预测 {'是' if cell.save_group_preds else '否'}  {label}")
    done = sum(ce.cell_state(ce.p28_mh_summary_path(root, cell).parent)["state"] == ce.STATE_COMPLETED for cell in cells)
    print(f"Phase 28 Track 1 零重训多周期结合格共 {len(cells)} 个，已完成 {done} 个")
    for name, source in matrix[ce.P28_MH_SECTION]["sources"].items():
        path = root / ce.LOCAL_ROOT / source
        print(f"  源 {name:5s} {source:32s} {'就绪' if (path / 'summary.json').exists() else '未入库'}")


def land(root: Path, matrix: dict[str, Any], cell: ce.Cell28, worlds: ce.P28Worlds, log) -> str:
    """跑一个未落盘的格；返回 ``ran`` / ``done`` / 跳过原因。"""
    runs = ce.p28_mh_summary_path(root, cell).parent
    state = ce.cell_state(runs)
    if state["state"] == ce.STATE_COMPLETED:
        return "done"
    if any((runs / name).exists() for name in ("summary.json", ce.COMPLETE_MARK, ce.SOURCE_MARK)):
        return f"skip:{state['state']}（{state.get('marker')}）——不覆盖，须研发团队确认后先移走旧结果"
    for name in cell.sources:
        source = ce.p28_mh_source_dir(root, matrix, name)
        if not (source / "summary.json").exists():
            return f"skip:预测源 {name} 尚未入库（{source.as_posix()}）"
    ce.p28_mh_land_cell(root, matrix, cell, worlds, log=log)
    return "ran"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十八 Track 1：零重训信号层大小周期结合格（6 格）")
    parser.add_argument("--list", action="store_true", help="只列出格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID（缺省 = 按登记顺序跑全部未落盘的格）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录")
    parser.add_argument("--verbose", action="store_true", help="逐组打印进度")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    matrix = ce.p28_mh_load_matrix(root)
    if args.list:
        show(root, matrix)
        return 0
    cells = [ce.p28_mh_find_cell(matrix, item.strip()) for item in args.cells.split(",") if item.strip()] if args.cells else ce.p28_mh_cells(matrix)
    worlds, log = ce.P28Worlds(root), (lambda line: print(line, flush=True)) if args.verbose else _quiet
    started, ran = time.perf_counter(), []
    for cell in cells:
        outcome = land(root, matrix, cell, worlds, log)
        print(f"[{cell.id}] {outcome}", flush=True)
        if outcome == "ran":
            ran.append(cell.id)
    print(f"跑 {len(ran)} 格（{', '.join(ran) or '无'}），用时 {time.perf_counter() - started:.0f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
