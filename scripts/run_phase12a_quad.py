#!/usr/bin/env python
"""一键运行阶段十二-A 统一账户四支柱联合回放：把现役最优纯规则 T3_ASVOL（CTA + Carry + OI_Rev）与独立 AI 线的 A3 放进同一份
现金与保证金池逐小时联合回放（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1 节；任务书 docs/TASK_BRIEF_PHASE12A.md）。

四条腿共用一张资产负债表（Total_Equity = USDT 现金 + 现货市值 + 全部永续腿的浮盈）。每个小时按固定顺序推进：
CTA（4H）→ Carry（8H）→ OI_Rev（4H）→ AI（每天 00:00 UTC），先减后加、各自全额计费并结算真实资金费率（保守独立计费，
不做撮合省费）。账户全部永续名义在决策时点不超过 2.2 × Futures_Equity：超限时只等比缩减 AI 腿当次的新开 / 加仓，
平仓、减仓与缺线强平永不受限，绝不强平 Carry。保证金率低于 30% 时下一小时开盘只把 Carry 配对减半。
5 档成本（0.05% / 0.08% / 0.10% / 0.15% + Maker）× 3 个预测集成组 → 四腿归因（恒等式误差 < 1e-12）、最低保证金率、
最高名义杠杆、触限次数与 Gate 3 判定。

* Q0（`ai.enabled: false`，不挂 AI 腿）：逐小时逐位复现 T3_ASVOL 的零回归自检，对不上直接报错；
* Q1 / Q2（挂 AI 腿，复用 A3 的本地样本外预测，零重训）：另做只读的双冲击压力重放（AI 腿强制空仓窗口 + T3_ASVOL 自身
  前 2 大 OI 事件的屏蔽）。**AI 强制空仓窗口只能由本脚本的诊断命令行 `--ai-flat-window` 传入**，配置里没有对应的键，
  也不进入任何正式计分。

产物分两处：
* `outputs/<run_id>/`（不入库）：账户逐小时账本、各档日净值、各腿的逐笔记录与成交明细、AI 成交明细、币池截面、压力重放账本；
* `reports/joint/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/joint/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q0_rule_only.yaml --run-id p12a_quad_q0_rule_only
    uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q1_ai06.yaml --run-id p12a_quad_q1_ai06 \\
        --ai-flat-window 2026-08-19/2026-08-22
    uv run python scripts/run_phase12a_quad.py --config configs/joint/p12a_quad_q2_ai10.yaml --run-id p12a_quad_q2_ai10 \\
        --ai-flat-window 2026-08-19/2026-08-22
    uv run python scripts/run_phase12a_quad.py --smoke-test   # 合成行情冒烟（不读取本地面板、不训练正式模型，只写 outputs/）

阶段十二-B（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 第 2 节）的旧窗实验走同一个入口，开关全部在配置里，本脚本只多两个范围开关：
    uv run python scripts/run_phase12a_quad.py --config configs/joint/p12b_quad_q1_vfix.yaml --run-id p12b_quad_q1_vfix --no-stress
    uv run python scripts/run_phase12a_quad.py --config configs/joint/p12b_quad_q1_lag1h.yaml --run-id p12b_quad_q1_lag1h --no-stress --base-only

* `--no-stress`：不做双冲击压力重放（OI 事件窗口只属于历史研究对照窗的阶段十一审计汇总；阶段十二-B 的实验块都不做）；
* `--base-only`：只跑 0.08% 基准成本档（延迟成交对照是只读诊断，规格书 2.3 只要求基准档）。

正式实验每场只跑一次：看到对照窗结果之后不得调参、改阈值、换种子或追加实验。
退出码：流程跑完即为 0（Gate 3 是否达标见终端汇总与 summary.json，不与程序错误混淆）。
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
from src.indep_ai.pipeline import parse_flat_windows  # noqa: E402
from src.joint.quad_pipeline import EARLY_BLIND_WINDOW_KIND, run_phase12a_quad  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段十二-A 统一账户四支柱：T3_ASVOL（CTA + Carry + OI_Rev）+ 独立 AI 线 A3（逐小时联合回放 + 5 档成本 + Gate 3）"
    )
    parser.add_argument("--config", required=True, help="联合配置文件（configs/joint/p12a_quad_*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为配置里的 run.name")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-stress", action="store_true", help="不做双冲击压力重放（阶段十二-B 的实验块）")
    parser.add_argument("--base-only", action="store_true", help="只跑 0.08%% 基准成本档（阶段十二-B 的延迟成交对照，只读诊断）")
    parser.add_argument(
        "--no-zero-check", action="store_true",
        help="不挂 AI 腿时不做 Q0 零回归自检（样本外窗口不是 T3_ASVOL 那一窗的纯规则对照，如阶段十四的 T3_GUARD）",
    )
    parser.add_argument(
        "--window-kind", choices=("default", "early-blind"), default="default",
        help="报告抬头的窗口性质：default = 按阶段号 / 历史研究对照窗自动标注；early-blind = 早期历史盲测窗（阶段十二-B 主计分窗）的说明",
    )
    parser.add_argument(
        "--ai-flat-window", default=None, metavar="起日/止日[,起日/止日...]",
        help="只读压力重放：窗口内（含止日全天）AI 腿强制空仓后完整重放统一账户；只能在这里给出，不写进任何配置，不进入正式计分",
    )
    args = parser.parse_args(argv)
    run_phase12a_quad(
        load_config(args.config),
        smoke=args.smoke_test,
        save=not args.no_save,
        run_id=args.run_id,
        console=make_console(),
        write_report=not args.no_reports,
        ai_flat_windows=parse_flat_windows(args.ai_flat_window) if args.ai_flat_window else (),
        stress=not args.no_stress,
        only_base=args.base_only,
        zero_check=not args.no_zero_check,
        window_kind=(
            EARLY_BLIND_WINDOW_KIND if args.window_kind == "early-blind" or Path(args.config).stem == "p14_t3_guard_blind_early" else None
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
