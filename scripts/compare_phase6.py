#!/usr/bin/env python
"""阶段六七场实验的横向对比（docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节）。

只读取已落盘的 `reports/<branch>/<run_id>/summary.json`（C1 / Y1 / P1 / O1 / O2 / T1 / T2 + BTC 买入持有），生成同台对比报告
`reports/portfolio/phase6_tri_pillar/comparison.md` / `comparison.json`。不重跑任何实验、不重算回测、不提供调参入口。
`reports/health/metrics_health/metrics_health.json` 存在时，报告开头附一份 metrics 面板体检摘要。

用法：
    uv run python scripts/compare_phase6.py
    # 如实告知 Gate 1（防泄露与账务单元测试）的结果
    uv run python scripts/compare_phase6.py --gate-1 passed --gate-1-note "uv run pytest -q：全绿"

退出码：报告写完即为 0（Gate 3 是否达标见报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.portfolio import compare_p6  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段六三支柱横向对比：C1 / Y1 / P1 / O1 / O2 / T1 / T2 + BTC 买入持有（只读已落盘的汇总）"
    )
    parser.add_argument("--out-dir", default=compare_p6.OUT_DIR, help="对比报告的输出目录")
    parser.add_argument(
        "--gate-1", choices=compare_p6.GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的状态，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 状态的备注（如 pytest 的通过数）")
    args = parser.parse_args(argv)

    report = compare_p6.build_comparison(REPO_ROOT, gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    path = compare_p6.write_report(report, out_dir)
    print(f"对比报告已写入 {path}（随代码入库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
