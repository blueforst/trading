#!/usr/bin/env python
"""阶段四 CTA 纯规则基线的横向对比报告（docs/PHASE4_CTA_SPEC.md 第 4 节）。

读取 `reports/<run_id>/summary.json`，生成 `comparison.md` 与 `comparison.json`。本脚本只汇总已落盘的运行结果，
不重跑实验、不重算回测、不提供任何调参入口。

用法：
    uv run python scripts/compare_cta.py --gate1 passed --gate1-note "uv run pytest -q → 545 passed"
    uv run python scripts/compare_cta.py --no-outputs --gate1 unknown      # 不读本地明细（Exp E 的 realized BTC beta 等显示 -）

Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，运行汇总里没有记录，所以需要把 pytest 的结果如实告知；
不告知时报告里显示 unknown。`--no-outputs` 时不读取本地明细与面板：Exp E 汇总里没有的 realized BTC beta
与 BTC 日收益相关系数显示 `-`（正常情况下从本地 `outputs/` 的逐期账本补算并标 †）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cta.compare import GATE_1_STATUSES, OUT_DIR, build_cta_comparison, write_report  # noqa: E402


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段四 CTA 纯规则基线的横向对比（P4-Run1 / Run2 / Run3 + BTC 买入持有 + Exp E）")
    parser.add_argument("--reports-dir", default="reports", help="各实验运行汇总所在的目录（默认 reports）")
    parser.add_argument(
        "--outputs-dir", default="outputs",
        help="各实验不入库明细所在的目录：Exp E 的 realized BTC beta 不在其汇总里，从这里的逐期账本补算（默认 outputs）",
    )
    parser.add_argument("--panel-dir", default="data/panel", help="本地面板目录：补算 Exp E 的 realized BTC beta 时读取 BTC 开盘价用")
    parser.add_argument("--no-outputs", action="store_true", help="不读取本地明细与面板；Exp E 汇总里没有的指标显示 -")
    parser.add_argument("--out-dir", default=None, help=f"对比报告的输出目录（默认 {OUT_DIR}）")
    parser.add_argument(
        "--gate1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（防泄露与账务单元测试全绿）的 pytest 结果；汇总文件里没有，需如实告知",
    )
    parser.add_argument("--gate1-note", default="", help="Gate 1 的说明，例如 `uv run pytest -q → 487 passed`")
    args = parser.parse_args(argv)

    outputs_dir = None if args.no_outputs else _resolve(args.outputs_dir)
    panel_dir = None if args.no_outputs else _resolve(args.panel_dir)
    report = build_cta_comparison(
        _resolve(args.reports_dir), outputs_dir=outputs_dir, panel_dir=panel_dir, gate_1=args.gate1, gate_1_note=args.gate1_note
    )
    out_dir = _resolve(args.out_dir) if args.out_dir else _resolve(OUT_DIR)
    path = write_report(report, out_dir)
    print(f"横向对比报告已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
