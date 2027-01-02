#!/usr/bin/env python
"""【独立 AI 线 · 阶段三十四】零重训格入口（Track 1A 千 U 执行五格 + Track 2 四个融合格；docs/PHASE34_REGISTER.md 口径 K34-2 / K34-5；
docs/phase34_matrix.yaml）。

用法::

    uv run python scripts/run_phase34_cells.py --list
    uv run python scripts/run_phase34_cells.py --track exec                # Track 1A 五格（连续 + 6 时点 + 登记资金档 / 档案）
    uv run python scripts/run_phase34_cells.py --track orth                # Track 2 四个融合格（需五场训练已入库组级预测）
    uv run python scripts/run_phase34_cells.py --cells p34_exec_base,p34_exec_skip_u
    uv run python scripts/run_phase34_cells.py --workers 3 --track exec

每格落盘 ``<track 目录>/runs/<格>/{summary.json,summary.md,config_snapshot.yaml,_source.json,_complete.json}``（经 ``write_cell_atomic``：写格锁 +
临时目录 + 原子切换 + 明细 SHA-256 进完成标记），逐单明细与守卫逐笔事件留 ``outputs/p34_*_cells/<格>/``（不入库）。已落盘的格拒绝覆写。
全部新开关默认关闭；不读封存盲测集、实盘前瞻封存区与任何 ``outputs/paper_*`` 账本，不训练、不调参。
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402


def landed(root: Path, cell: ce.Cell34) -> str:
    return ce.cell_state(root / cell.directory / cell.id)["state"]


def select(args: argparse.Namespace, every: list[ce.Cell34]) -> list[ce.Cell34]:
    if args.cells:
        wanted = [name.strip() for name in args.cells.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in {cell.id for cell in every}]
        if unknown:
            raise SystemExit(f"不在阶段三十四登记的格清单里：{unknown}")
        return [cell for cell in every if cell.id in wanted]
    if not args.track:
        raise SystemExit("要么用 --cells 指定格，要么用 --track 指定 exec / orth")
    return [cell for cell in every if cell.track == args.track]


def _run_one(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    root = Path(spec["root"])
    cell = ce.p34_find_cell(spec["cell"])
    worlds = ce.P32Worlds(root)
    log_lines: list[str] = []
    started = time.perf_counter()
    summary, details = ce.p34_run_cell(root, cell, worlds, log=log_lines.append)
    path = ce.p34_write_cell(worlds.out_root, summary, details, ce.p34_cell_snapshot(root, summary))
    return cell.id, {"path": str(path), "elapsed_sec": time.perf_counter() - started, "log": log_lines}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="列出全部格与落盘状态")
    parser.add_argument("--cells", default="", help="逗号分隔的格 ID")
    parser.add_argument("--track", default="", help="exec / orth")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数（1 = 顺序）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.root
    cells = ce.p34_cells()
    if args.list:
        for cell in cells:
            print(f"{cell.track:<5} {cell.id:<30} {landed(root, cell)}")
        return 0
    picked = select(args, cells)
    pending = [cell for cell in picked if landed(root, cell) == ce.STATE_MISSING]
    blocked = [cell for cell in picked if landed(root, cell) not in (ce.STATE_MISSING, ce.STATE_COMPLETED)]
    if blocked:
        raise SystemExit(f"以下格已存在但未通过完成核验（拒绝覆写，交研发团队裁定）：{[(c.id, landed(root, c)) for c in blocked]}")
    # fail-closed：orth 融合格的全部来源必须已入库（五场训练的组级预测），缺一即拒绝运行
    for cell in pending:
        if cell.track == "orth":
            missing = [run for run, _ in cell.sources if not (root / ce.LOCAL_ROOT / run / "summary.json").is_file()]
            if missing:
                raise SystemExit(f"{cell.id} 的融合来源尚未入库（fail-closed 拒绝运行）：{missing}")
    print(f"阶段三十四零重训格：{len(picked)} 个登记，{len(pending)} 个待跑", flush=True)
    if not pending:
        return 0
    if len(pending) == 1 or args.workers <= 1:
        for cell in pending:
            name, info = _run_one({"cell": cell.id, "root": str(root)})
            print(f"[{name}] 完成：{info['elapsed_sec']:.1f}s → {info['path']}", flush=True)
            for line in info["log"]:
                print(f"    {line}", flush=True)
        return 0
    specs = [{"cell": cell.id, "root": str(root)} for cell in pending]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(specs))) as pool:
        for name, info in pool.map(_run_one, specs):
            print(f"[{name}] 完成：{info['elapsed_sec']:.1f}s → {info['path']}", flush=True)
            for line in info["log"]:
                print(f"    {line}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
