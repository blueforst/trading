#!/usr/bin/env python
"""阶段十一任务一：纯规则线 T3_ASVOL 的 P0 深度审计（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 第 1 节；任务书 docs/TASK_BRIEF_PHASE11.md）。

* 1.1 基准复现核对：按锁定配置从初始现金重跑 T3_ASVOL（p9_ctrl_t3_acct_svol）的 5 档成本（永续单边 0.05% / 0.08% / 0.10% / 0.15%
  + 小资金 Maker 专项档），与已入库汇总逐项比较，并核对规格书的「应约」值（0.08% 日线回撤约 -13.26%、小时回撤约 -14.66%、
  0.15% 档净夏普约 1.10）。出现偏差只标记受影响的比较项，不阻塞其余子任务；
* 1.2 OI_Rev 市场冲击事件集中度：已平仓交易按「相邻入场 ≤ 24 小时」归成事件，锁定前 1 / 2 / 3 大事件，屏蔽其新开仓后从初始现金
  完整重跑统一账户，输出两张表——表 A（T3_ASVOL 自身事件窗口）与表 B（共用阶段八已公布的 T3 事件窗口，与 T3 的 1.03 / 0.94
  同窗并列）；每次重放后断言被屏蔽时段内零开仓、逐小时账务恒等式成立；
* 1.3 另外两条腿的利润来源：CTA 前 5 笔 / 前 5 大币种净利占比；Carry 按开仓月份归因，并列对比 2025 全年与 2026-01 ~ 2026-11。

产物分两处：
* `outputs/phase11_t3_asvol_audit/`（不入库）：5 档成本的逐小时账本、基准档与每次屏蔽重放的三条腿逐笔记录与账本、归因明细；
* `reports/portfolio/phase11_t3_asvol_audit/`（随代码入库）：`t3_asvol_audit.md` / `t3_asvol_audit.json`。

本脚本是只读审计：不改任何引擎、不调参、不新增下载；研究警戒参考 0.85 是从阶段八对 T3 的预登记门槛**借用**到 T3_ASVOL 上的
参考线，不是预登记判据，跌破与否都不构成组合层 Gate 3 的验收结论。

用法：
    uv run python scripts/run_phase11_rule_audit.py
    uv run python scripts/run_phase11_rule_audit.py --smoke-test   # 合成行情冒烟（不读本地面板，只写 outputs/）

退出码：流程跑完即为 0（审计结论见报告，不与程序错误混淆）。正式模式需要已有 T3_ASVOL 的入库汇总、阶段八的
`reports/portfolio/phase8_p0_audit/p0_audit.json`；被屏蔽时段内仍有开仓或账务恒等式不成立时直接报错。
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
from src.portfolio.audit_p11 import AUDIT_FOLDER, run_p11_audit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十一任务一：T3_ASVOL 的 P0 深度审计（基准复现、OI 事件屏蔽重放、CTA / Carry 归因）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("--out-dir", default=f"reports/portfolio/{AUDIT_FOLDER}", help="审计汇总的入库目录")
    parser.add_argument("--outputs-dir", default=None, help="明细输出目录（缺省 outputs/<run_id>；冒烟是 outputs/<run_id>_smoke）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    reports_dir = (Path(args.root) / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    outputs_dir = None if args.outputs_dir is None else ((Path(args.root) / args.outputs_dir) if not Path(args.outputs_dir).is_absolute() else Path(args.outputs_dir))
    audit = run_p11_audit(
        Path(args.root), smoke=args.smoke_test, output_dir=outputs_dir, reports_dir=reports_dir, console=make_console(),
        write_report=not args.no_reports,
    )
    baseline, research = audit["baseline"], audit["research_reference"]
    print(
        f"基准复现：{'一致' if not baseline['affected'] else '存在偏差（' + '、'.join(baseline['affected']) + '）'}；"
        f"自身窗口剔除前 2 / 3 大事件后净夏普 {research['own_leave_top2_sharpe']:.2f} / "
        f"{next(row for row in audit['replays']['own'] if row['k'] == 3)['metrics']['sharpe']:.2f}，"
        f"共用 T3 窗口 {research['shared_leave_top2_sharpe']:.2f} / "
        f"{next(row for row in audit['replays']['shared_t3'] if row['k'] == 3)['metrics']['sharpe']:.2f}"
        f"（原账本 {audit['replays']['own'][0]['metrics']['sharpe']:.2f}；研究警戒参考 {research['floor']:g} 为借用口径）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
