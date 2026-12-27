#!/usr/bin/env python
"""统计套利（阶段二十六 Track 3）回测入口（docs/PHASE26_TASK_SPEC.md 第 3 节、docs/PHASE26_REGISTER.md 第 6 节）。

只读本地面板（``outputs/p13a_dev_panels/panel``，物理止于 2026-05-31 23:00 UTC），跑一场 5 年回测：月度成熟 Top-20 币池 → 决策时点信号 →
5 档成本 + 相位敏感性重放；汇总写 ``reports/stat_arb/<run_id>/``（随代码入库），明细写 ``outputs/<run_id>/``（不入库）。
正式实验只跑一次：uv run python scripts/run_phase26_statarb.py --config configs/stat_arb/<run>.yaml --run-id <run>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console  # noqa: E402

from src.config import load_config  # noqa: E402
from src.stat_arb.pipeline import run_stat_arb  # noqa: E402


def make_console() -> Console:
    return Console(soft_wrap=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十六 Track 3：无监督 PCA / OU 统计套利（纯规则、零搜参）")
    parser.add_argument("--config", default="configs/stat_arb/p26_statarb_pca3_24h.yaml", help="实验配置文件（configs/stat_arb/*.yaml）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为配置里的 run.name")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--quiet", action="store_true", help="静默干跑：不打印汇总表（真实数据上的全路径演练，不看绩效数字）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    run_stat_arb(
        load_config(args.config), smoke=args.smoke_test, save=not args.no_save, run_id=args.run_id, console=make_console(), write_report=not args.no_reports,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
