#!/usr/bin/env python
"""【阶段三十三 · 二次返工 V2-P1-1】给 Track 2 十个历史格的完成标记补记明细清单（``details`` / ``detail_dir``）。

十个格在原子落盘器出现之前入库，``_complete.json`` 只有三件套的摘要、没有明细清单，消费端对明细无从核验。本脚本先把每一格的明细与
**完成标记锁定的 ``summary.json``** 交叉核验（逐组 ledger 各列之和 / fills 手续费之和 / traded_multiple 与基准档登记一致，
:func:`src.joint.compare_p33.detail_summary_problems`），十格全部通过才把清单写进 ``_source.json`` 与 ``_complete.json``
（:func:`src.indep_ai.cells.register_detail_manifest`）；任一格不通过 → 一个字节不写、退出 1。入库的 summary / 报告 / 快照一个字节不碰。

用法：
    uv run python scripts/backfill_phase33_detail_manifests.py --dry-run    # 只做核验、打印，不写
    uv run python scripts/backfill_phase33_detail_manifests.py              # 核验通过后补记
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import compare_p32 as cp  # noqa: E402
from src.joint import compare_p33 as cp33  # noqa: E402

NOTE = "二次返工 V2-P1-1：历史格（原子落盘器之前入库）的明细清单补记；补记前逐格与封存汇总交叉核验通过"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="只核验、不写任何标记")
    parser.add_argument("--note", default=NOTE, help="写进标记的补记说明")
    args = parser.parse_args(argv)
    cells = cp33.TRACK2_DETAIL_CELLS
    if args.dry_run:
        problems: list[str] = []
        for cell_id, folder, detail_dir in cells:
            trust = cp.landed_cell_trust(args.root, folder, cell_id)
            found = ["（已有清单，核验通过）"] if trust["details"] == cp.DETAIL_VERIFIED else cp33.detail_summary_problems(
                cell_id, json.loads((trust["cell_dir"] / "summary.json").read_text(encoding="utf-8")), args.root / detail_dir / cell_id)
            print(f"  {cell_id}: 三件套 {'通过' if trust['artifacts'] == 'verified' else trust['artifacts']}；明细 {trust['details']}；交叉核验 {'通过' if found == ['（已有清单，核验通过）'] or not found else '不通过'}")
            problems += [f"{cell_id}: {problem}" for problem in found if problem != "（已有清单，核验通过）"]
        if problems:
            print("FAIL-CLOSED: " + "; ".join(problems[:8]))
            return 1
        print("交叉核验全部通过（--dry-run：没有写入任何标记）")
        return 0
    try:
        out = cp33.backfill_detail_manifests(args.root, cells, note=args.note)
    except ValueError as error:
        print(f"FAIL-CLOSED: {error}")
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"补记 {len(out['registered'])} 个格；已有清单跳过 {len(out['skipped_already_registered'])} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
