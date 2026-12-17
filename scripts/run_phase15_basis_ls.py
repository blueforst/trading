#!/usr/bin/env python
"""运行阶段十五-A 纯规则新支柱 CS_BASIS 的一场受控实验（docs/PHASE15A_CS_BASIS_SPEC.md；任务书 docs/TASK_BRIEF_PHASE15.md Step 1）。

只读本地开发验证面板 `outputs/p13a_dev_panels/{panel,aux_panel}`（零新下载；入口断言 max(timestamp) < 2026-06-01）。
一份配置 = 一条纯规则截面策略：月度成熟 Top-20 永续池 → 资金费 / 期现基差截面 Z-score 得分 → 滞后死区状态机 +
账户级约束的逐小时净仓位账本，5 档成本各做一次完整独立重放，另在基准档上做全部相位的敏感性重放。
全部常数只来自配置文件（规格书锁定的值），本脚本不提供任何调参入口；每组正式实验只跑一次。

产物分两处：
* `outputs/<run_id>/`（不入库）：信号表、基准档账本与成交明细、汇总副本；
* `reports/basis_ls/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

用法：
    uv run python scripts/run_phase15_basis_ls.py --config configs/basis_ls/r15_b1_funding_cs.yaml
    uv run python scripts/run_phase15_basis_ls.py --config configs/basis_ls/r15_b3_composite_72h.yaml --smoke-test
    # 真实数据上的静默干跑：走完全部代码路径，不落盘、不看绩效数字
    uv run python scripts/run_phase15_basis_ls.py --config configs/basis_ls/r15_b2_basis_cs.yaml --no-save --no-reports --quiet

退出码：流程跑完即为 0（研究结论见终端汇总、summary.json 与 scripts/compare_phase15_basis_ls.py，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.basis_ls.pipeline import load_params, run_basis_ls  # noqa: E402
from src.basis_ls.report import make_console  # noqa: E402
from src.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯规则新支柱 CS_BASIS：截面资金费 / 期现基差相对价值 + 逐小时净仓位回放")
    parser.add_argument("--config", default="configs/basis_ls/r15_b1_funding_cs.yaml", help="实验配置文件（configs/basis_ls/*.yaml）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为配置里的 run.name")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--quiet", action="store_true", help="静默干跑：不打印汇总表（真实数据上的全路径演练，不看绩效数字）")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    params = load_params(cfg, run_id=args.run_id)
    print(f"实验：{params.run_name}；因子 {list(params.signals.factors)}；调仓周期 {params.rules.rebalance_hours}H")
    run_basis_ls(
        cfg, smoke=args.smoke_test, save=not args.no_save, run_id=args.run_id, console=make_console(), write_report=not args.no_reports,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
