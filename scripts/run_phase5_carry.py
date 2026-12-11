#!/usr/bin/env python
"""一键运行阶段五支柱 B：Delta 中性期现资金费率套利单支柱回测（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 3 节）。

永续 / 现货面板 → 每月初严格因果刷新的 Top 15 成熟配对套利池 → 逐小时 Delta 中性套利账本（现货多头 + 1× 永续空头，
严格 1:1 底层币数对冲，四条腿全部如实扣费，真实资金费率入账）→ 四档成本压力测试 + 小资金 Maker 专项档 → 报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：逐小时账本、日净值（各成本档 + Maker 档）、逐配对记录、逐腿成交明细、月度套利池截面；
* `reports/carry/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/carry/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase5_carry.py --config configs/carry/p5_carry_y1_baseline.yaml --run-id p5_carry_y1_baseline   # Y1
    uv run python scripts/run_phase5_carry.py --smoke-test   # 合成行情冒烟（不读取本地面板）

退出码：流程跑完即为 0（验收门槛是否达标见终端汇总与 summary.json，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.pipeline import run_phase5_carry  # noqa: E402
from src.carry.report import make_console  # noqa: E402
from src.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段五支柱 B：Delta 中性期现资金费率套利（月度 Top 15 套利池 + 逐小时账本 + 四档成本 + Maker 专项档）"
    )
    parser.add_argument("--config", default="configs/carry/p5_carry_y1_baseline.yaml", help="支柱配置文件（configs/carry/*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    args = parser.parse_args(argv)

    run_phase5_carry(
        load_config(args.config),
        smoke=args.smoke_test,
        save=not args.no_save,
        run_id=args.run_id,
        console=make_console(),
        write_report=not args.no_reports,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
