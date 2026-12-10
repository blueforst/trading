#!/usr/bin/env python
"""阶段一 v2 受控消融实验的横向对比报告：基线对照 + Exp A~E（docs/PHASE1_V2_SPEC.md 第 3 节）。

读取 `reports/<run_id>/summary.json`（另从同目录的 `config_snapshot.yaml` 取关键参数），生成
`reports/phase1_v2_ablation/comparison.md` 与 `comparison.json`。本脚本只汇总已落盘的运行结果，
不重跑实验、不重算回测、不提供任何调参入口。

用法：
    uv run python scripts/compare_runs.py --gate1 passed --gate1-note "uv run pytest -q → 232 passed"

Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，运行汇总里没有记录，所以需要把 pytest 的结果如实告知；
不告知时报告里显示“未判定”。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.compare import GATE_1_STATUSES, build_report, write_report  # noqa: E402


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段一 v2 受控消融实验的横向对比报告（基线对照 + Exp A~E）")
    parser.add_argument("--reports-dir", default="reports", help="各实验运行汇总所在的目录（默认 reports）")
    parser.add_argument(
        "--outputs-dir", default="outputs",
        help="各实验不入库明细所在的目录；基线汇总里没有的净 RankIC / 压力测试表从这里补算（默认 outputs）",
    )
    parser.add_argument("--no-outputs", action="store_true", help="不读取本地明细；汇总里没有的指标显示为 -")
    parser.add_argument("--out-dir", default="reports/phase1_v2_ablation", help="对比报告的输出目录")
    parser.add_argument(
        "--gate1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的 pytest 结果；汇总文件里没有，需如实告知",
    )
    parser.add_argument("--gate1-note", default="", help="Gate 1 的说明，例如 `uv run pytest -q → 232 passed`")
    args = parser.parse_args(argv)

    report = build_report(
        _resolve(args.reports_dir),
        None if args.no_outputs else _resolve(args.outputs_dir),
        gate_1=args.gate1,
        gate_1_note=args.gate1_note,
    )
    out_dir = write_report(report, _resolve(args.out_dir))
    print(f"横向对比报告已写入 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
