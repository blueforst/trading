#!/usr/bin/env python
"""阶段四 CTA 纯规则基线的横向对比报告（docs/PHASE4_CTA_SPEC.md 第 4 节）。

读取 `reports/cta/<run_id>/summary.json`，生成 `comparison.md` 与 `comparison.json`（默认写入
`reports/cta/phase4_cta_baseline/`）。本脚本只汇总已落盘的运行结果，不重跑实验、不重算回测、不提供任何调参入口。

用法：
    uv run python scripts/compare_cta.py --gate1 passed --gate1-note "uv run pytest -q → 全部通过"
    uv run python scripts/compare_cta.py --no-exp-e --gate1 unknown      # 不带路线 A 的历史对照 Exp E

Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，运行汇总里没有记录，所以需要把 pytest 的结果如实告知；
不告知时报告里显示 unknown。历史参照 Exp E（路线 A 阶段一最优）只从归档快照
`archive/route_a_xs/reports/phase3_v2_ablation/comparison.json` 照录当时入库的数字：快照不存在（或加了 `--no-exp-e`）
时自动跳过 Exp E，并在报告抬头如实注明，三场 CTA 与 BTC 买入持有照常对比。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cta.compare import (  # noqa: E402
    EXP_E_SNAPSHOT,
    GATE_1_STATUSES,
    OUT_DIR,
    REPORTS_DIR,
    build_cta_comparison,
    write_report,
)


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段四 CTA 纯规则基线的横向对比（P4-Run1 / Run2 / Run3 + BTC 买入持有 + Exp E）")
    parser.add_argument("--reports-dir", default=REPORTS_DIR, help=f"三场 CTA 运行汇总所在的目录（默认 {REPORTS_DIR}）")
    parser.add_argument("--out-dir", default=None, help=f"对比报告的输出目录（默认 {OUT_DIR}）")
    parser.add_argument(
        "--exp-e-snapshot", default=EXP_E_SNAPSHOT,
        help="路线 A 最优 Exp E 的归档快照（阶段三 v2 对比矩阵的 comparison.json）；文件不存在时自动跳过 Exp E",
    )
    parser.add_argument("--no-exp-e", action="store_true", help="不带路线 A 的历史对照 Exp E，只对比三场 CTA 与 BTC 买入持有")
    parser.add_argument(
        "--gate1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的 pytest 结果；汇总文件里没有，需如实告知",
    )
    parser.add_argument("--gate1-note", default="", help="Gate 1 的说明，例如 `uv run pytest -q → 全部通过`")
    args = parser.parse_args(argv)

    report = build_cta_comparison(
        _resolve(args.reports_dir),
        exp_e_snapshot=None if args.no_exp_e else _resolve(args.exp_e_snapshot),
        gate_1=args.gate1,
        gate_1_note=args.gate1_note,
    )
    out_dir = _resolve(args.out_dir) if args.out_dir else _resolve(OUT_DIR)
    path = write_report(report, out_dir)
    print(f"横向对比报告已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
