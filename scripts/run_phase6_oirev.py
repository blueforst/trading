#!/usr/bin/env python
"""一键运行阶段六支柱 C：OI 爆仓出清 / 拥挤反转单支柱回测（docs/PHASE6_TRI_PILLAR_SPEC.md 第 3 节）。

永续 1H 面板 + Binance Vision metrics 1H 面板 → 每月初严格因果刷新的 Top 20 成熟币币池 → 4H 因果特征（EMA20 乖离、
币本位 OI 变化率、资金费率分位、企稳形态）→ 逐小时事件驱动账本（回归 EMA20 止盈 / 72h 时间止损 / 2.5×ATR 硬止损 /
冷静期 / 缺线强平，真实资金费率入账）→ 四档成本压力测试 + 小资金 Maker 专项档 → 多空分腿诊断与报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：逐小时账本、日净值（各成本档 + Maker 档）、逐笔交易、波动率缩放历史、月度币池截面、
  币池成员的 4H 信号表；
* `reports/oi_rev/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/oi_rev/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p6_oirev_o1_baseline.yaml --run-id p6_oirev_o1_baseline   # O1
    uv run python scripts/run_phase6_oirev.py --config configs/oi_rev/p6_oirev_o2_long_only.yaml --run-id p6_oirev_o2_long_only  # O2
    uv run python scripts/run_phase6_oirev.py --smoke-test   # 合成行情冒烟（不读取本地面板，只写 outputs/）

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
from src.oi_rev.pipeline import run_phase6_oirev  # noqa: E402
from src.oi_rev.report import make_console  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段六支柱 C：OI 爆仓出清 / 拥挤反转（月度 Top 20 币池 + 4H 信号 + 逐小时账本 + 四档成本 + Maker 专项档）"
    )
    parser.add_argument("--config", default="configs/oi_rev/p6_oirev_o1_baseline.yaml", help="支柱配置文件（configs/oi_rev/*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    args = parser.parse_args(argv)

    run_phase6_oirev(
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
