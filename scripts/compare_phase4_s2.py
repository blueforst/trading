#!/usr/bin/env python
"""阶段四 Stage 2 双分支横向对比与擂台裁决（docs/PHASE4_STAGE2_SPEC.md 第 4 节）。

读取已落盘的汇总——分支一 `reports/cta/<run_id>/summary.json`（P4-Run3、R1、R2、R3）与分支二
`reports/meta_ai/<run_id>/summary.json` + `ai_diagnostics.json`（A1、A2，经 `--entry-multipliers` 回放的统一账本）——
生成 `comparison.md` 与 `comparison.json`（默认写入 `reports/cta/phase4_stage2_dual_branch/`）。
本脚本只汇总已落盘的运行结果：不重跑实验、不重算回测、不提供任何调参入口，也不导入 `src.meta_ai`。

用法：
    uv run python scripts/compare_phase4_s2.py --gate1 passed --gate1-note "uv run pytest -q → 全部通过"

Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，运行汇总里没有记录，所以需要把 pytest 的结果如实告知；
不告知时报告里显示 unknown。实验汇总或分支二诊断缺失时直接报错（先按任务书第 3 节跑完六场实验）。

退出码：报告写完为 0。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cta.compare import GATE_1_STATUSES  # noqa: E402
from src.cta.compare_s2 import AI_REPORTS_DIR, CTA_REPORTS_DIR, OUT_DIR, build_s2_comparison, write_s2_report  # noqa: E402


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段四 Stage 2 双分支横向对比（纯规则 CTA v2：P4-Run3 / R1 / R2 / R3；AI Meta-Labeling：A1 / A2；BTC 买入持有）"
    )
    parser.add_argument("--reports-dir", default=CTA_REPORTS_DIR, help=f"分支一（含 Stage 1 基线）运行汇总所在的目录（默认 {CTA_REPORTS_DIR}）")
    parser.add_argument("--ai-reports-dir", default=AI_REPORTS_DIR, help=f"分支二运行汇总与诊断所在的目录（默认 {AI_REPORTS_DIR}）")
    parser.add_argument("--out-dir", default=None, help=f"对比报告的输出目录（默认 {OUT_DIR}）")
    parser.add_argument(
        "--gate1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的 pytest 结果；汇总文件里没有，需如实告知",
    )
    parser.add_argument("--gate1-note", default="", help="Gate 1 的说明，例如 `uv run pytest -q → 全部通过`")
    args = parser.parse_args(argv)

    report = build_s2_comparison(_resolve(args.reports_dir), _resolve(args.ai_reports_dir), gate_1=args.gate1, gate_1_note=args.gate1_note)
    path = write_s2_report(report, _resolve(args.out_dir) if args.out_dir else _resolve(OUT_DIR))
    print(f"双分支横向对比报告已写入 {path}")
    print(f"裁决：{report['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
