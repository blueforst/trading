#!/usr/bin/env python
"""一键运行阶段五统一账户双支柱组合回测（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 4 节）。

永续 / 现货面板 → 两条腿各自的月度币池与信号 → 同一现金与保证金池里逐小时联合回放（CTA 多空腿 + Carry 现货多头 /
1× 永续空头腿；账户级 2.2× 永续名义上限、保证金率 < 30% 自动把 Carry 配对减半；两条腿各自全额扣费）
→ 四档成本压力测试 + 小资金 Maker 专项档 → 两支柱收益归因、日收益相关性与 Gate 3 判定 → 报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：账户逐小时账本、日净值（各成本档 + Maker 档）、两条腿各自的逐笔记录与成交明细、币池截面；
* `reports/portfolio/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/portfolio/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase5_portfolio.py --config configs/portfolio/p5_port_p1_carry_c1.yaml --run-id p5_port_p1_carry_c1   # P1
    uv run python scripts/run_phase5_portfolio.py --config configs/portfolio/p5_port_p2_carry_c2.yaml --run-id p5_port_p2_carry_c2   # P2
    uv run python scripts/run_phase5_portfolio.py --smoke-test   # 合成行情冒烟（不读取本地面板）

退出码：流程跑完即为 0（验收门槛是否达标见终端汇总与 summary.json，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.carry.report import make_console  # noqa: E402
from src.portfolio.pipeline import run_phase5_portfolio  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段五统一账户双支柱组合（CTA 腿 + Delta 中性期现套利腿，同一现金与保证金池，四档成本 + Maker 专项档）"
    )
    parser.add_argument("--config", default="configs/portfolio/p5_port_p1_carry_c1.yaml", help="组合配置文件（configs/portfolio/*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    args = parser.parse_args(argv)

    run_phase5_portfolio(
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
