#!/usr/bin/env python
"""一键运行阶段四 CTA 纯规则基线（docs/PHASE4_CTA_SPEC.md）：

面板 → 月度动态 Top 10 币池 → 严格因果的 4H 趋势信号（ATR / TSMOM / Donchian）→ 逐小时事件驱动账本
（吊灯移动止损、跳空止损保守成交、8H 资金费结算）→ 四档成本压力测试 + BTC 买入持有参照 → 报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：全部明细——逐小时账本、日净值（四档成本 + BTC 买入持有）、逐笔交易、止损线历史、
  月度币池、币池成员的 4H 信号表（启用波动率目标缩放时另有 `vol_scale_history.csv`）；
* `reports/cta/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/cta/`、`configs/meta_ai/`），本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_short.yaml --run-id p4_cta_long_short   # P4-Run1
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_only.yaml --run-id p4_cta_long_only     # P4-Run2
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard.yaml --run-id p4_cta_ls_fguard     # P4-Run3
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4s2_cta_r1_slow.yaml --run-id p4s2_cta_r1_slow     # Stage 2 R1；R2 / R3 同理
    uv run python scripts/run_phase4_cta.py --smoke-test                                                              # 合成面板冒烟（不读取本地面板）

Stage 2（docs/PHASE4_STAGE2_SPEC.md）：
    # 导出 AI 训练候选池（样本外起点提前到 2023-01-01；只写 outputs/，不写 reports/）
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard_fulltrain.yaml --no-reports --run-id p4_cta_ls_fguard_fulltrain
    # 用分支二输出的乘数表回放统一账本（汇总写入配置里的 run.reports_dir，即 reports/meta_ai/<run_id>/）
    uv run python scripts/run_phase4_cta.py --config configs/meta_ai/p4s2_ai_a1_filter.yaml --entry-multipliers outputs/p4s2_ai_a1_filter/meta_multipliers.parquet --run-id p4s2_ai_a1_filter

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
from src.cta.pipeline import make_console, run_phase4_cta  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段四 Top 10 主流币多周期趋势跟随 CTA（纯规则：月度币池 + 4H 信号 + 逐小时账本 + 四档成本）"
    )
    parser.add_argument("--config", default="configs/cta/p4_cta_long_short.yaml", help="分支配置文件（configs/cta/*.yaml、configs/meta_ai/*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument(
        "--entry-multipliers", default=None,
        help="外部入场权重乘数表 Parquet（symbol, signal_time, side, meta_mult∈[0,1]）；提供后候选开仓查表，未查到或乘数≤0 的跳过",
    )
    parser.add_argument(
        "--no-reports", action="store_true",
        help="只写 outputs/，不写 reports/（仅用于导出 AI 训练候选池 p4_cta_ls_fguard_fulltrain，不污染 reports/cta/）",
    )
    args = parser.parse_args(argv)

    run_phase4_cta(
        load_config(args.config),
        run_id=args.run_id,
        smoke=args.smoke_test,
        save=not args.no_save,
        console=make_console(),
        entry_multipliers=args.entry_multipliers,
        write_report=not args.no_reports,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
