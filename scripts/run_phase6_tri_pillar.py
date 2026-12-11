#!/usr/bin/env python
"""一键运行阶段六统一账户三支柱组合：同一现金与保证金池里联合回放「期现套利 Carry + 离散成熟 CTA + OI 爆仓出清 / 拥挤反转」
（docs/PHASE6_TRI_PILLAR_SPEC.md 第 4 节）。

三条腿共用一张资产负债表（Total_Equity = USDT 现金 + 现货市值 + 全部永续浮盈），逐小时按固定顺序推进：先减后加、
各自结算真实资金费率、盘后盯市与保证金警戒。账户全部永续名义在决策时点不超过 2.2 × Futures_Equity（只缩减 / 跳过新增加仓，
绝不强平 Carry）；保证金率低于 30% 时下一小时开盘只把 Carry 配对减半；三条腿各自全额计费，不做撮合省费。
四档成本压力测试 + 小资金 Maker 专项档 → 三支柱归因（恒等式误差 < 1e-12）、3×3 日收益相关系数矩阵、分年度贡献与报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：账户逐小时账本、日净值（各成本档 + Maker 档）、三条腿的逐笔记录与成交明细、币池截面；
* `reports/portfolio/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/portfolio/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p6_port_t1_tri_pillar_o1.yaml --run-id p6_port_t1_tri_pillar_o1
    uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p6_port_t2_tri_pillar_o2.yaml --run-id p6_port_t2_tri_pillar_o2
    uv run python scripts/run_phase6_tri_pillar.py --smoke-test   # 合成行情冒烟（不读取本地面板，只写 outputs/）

退出码：流程跑完即为 0（验收门槛是否达标见终端汇总与 summary.json，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import load_config  # noqa: E402
from src.portfolio.tri_pipeline import run_phase6_tri_pillar  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段六统一账户三支柱：Carry + 离散成熟 CTA + OI 爆仓出清 / 拥挤反转（逐小时联合回放 + 四档成本 + Maker 专项档）"
    )
    parser.add_argument(
        "--config", default="configs/portfolio/p6_port_t1_tri_pillar_o1.yaml", help="三支柱配置文件（configs/portfolio/p6_*.yaml）"
    )
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    args = parser.parse_args(argv)

    run_phase6_tri_pillar(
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
