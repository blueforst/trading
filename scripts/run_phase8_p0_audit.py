#!/usr/bin/env python
"""阶段八 P0 深度法务体检一键运行（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 第 1 节 P0-01 ~ P0-04，另带实验 #08 的事件诊断）。

* P0-01：C1 / O2 / T3 基准成本档在结算小时内的开仓、平仓、硬止损样本，顺序 A（现引擎）与顺序 B（保守结算边界）的资金费
  差额、净收益差与 ΔSharpe（在原账本上逐笔重算后叠加，不改引擎、不重新定仓）；另列引擎没有入账的结算（持仓跨过 K 线
  无效的结算小时）作为附带发现；
* P0-02：O2 与 T3 · OI_Rev 腿的已平仓交易按「相邻入场 ≤ 24 小时」聚成独立事件，列出 Top-10，并逐次屏蔽 Top-1 / 2 / 3 事件
  完整重跑（O2 单支柱、T3 统一账户），按预登记判据（剔除 Top-2 后 O2 净夏普 < 0.25 或 T3 < 0.85）给出结论；
* P0-03：P1 / P1_09 / T2 / T2_PSVOL / T3 的归因桥接（读五份入库汇总）；
* P0-04：P1 / T2 / T3 / T4 / T5 的小时级最大回撤、峰谷与恢复时间、最差小时与滚动 24 小时、谷底保证金率与支柱亏损贡献。

产物分两处：
* `outputs/phase8_p0_audit/`（不入库）：逐笔的资金费双顺序明细、未入账结算的逐笔明细（有才生成）、各次重放的逐笔记录；
* `reports/portfolio/phase8_p0_audit/`（随代码入库）：`p0_audit.md` / `p0_audit.json`。

正式模式需要先跑完 C1 / O2 / P1 / T2 / T3 / T4 / T5 与两场纯对照（P1_09、T2_PSVOL），以及 M1 / M2（M1 / M2 的汇总还没有时
照样重放，报告里注明未与入库汇总核对）。进程内重跑的基准档与入库汇总不一致时直接报错，不输出体检结论。

用法：
    uv run python scripts/run_phase8_p0_audit.py
    uv run python scripts/run_phase8_p0_audit.py --smoke-test   # 合成行情冒烟（不读本地面板，只写 outputs/）

退出码：流程跑完即为 0（预登记判据是否触发见报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.portfolio.audit_p0 import AUDIT_FOLDER, run_p0_audit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段八 P0 深度体检：资金费结算顺序、事件聚类与逐次剔除、纯对照桥接、小时级回撤拆解")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--out-dir", default=f"reports/portfolio/{AUDIT_FOLDER}", help="体检汇总的入库目录")
    args = parser.parse_args(argv)

    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    run_p0_audit(REPO_ROOT, smoke=args.smoke_test, reports_dir=out_dir, console=make_console(), write_report=not args.no_reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
