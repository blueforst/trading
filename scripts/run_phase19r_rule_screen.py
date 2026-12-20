#!/usr/bin/env python
"""运行阶段十九-R 纯规则新支柱快筛 RULE_EXP 的受控实验与横向对比（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md）。

只读本地开发验证面板 `outputs/p13a_dev_panels/{panel,aux_panel}`（零新下载；入口断言 max(timestamp) < 2026-06-01）。一份配置 =
一条纯规则候选机制：月度成熟币池 → 严格因果信号表 → 逐小时净仓位账本，5 档成本各做一次完整独立重放。全部常数只来自配置
文件（任务书锁定的值），本脚本不提供任何调参入口；每场正式实验只跑一次（入库目录里已有汇总即拒绝覆盖）。

产物分两处：
* `outputs/<run_id>/`（不入库）：信号表、基准档账本 / 成交 / 持仓段、汇总副本；
* `reports/rule_exp/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`；
* `reports/rule_exp/phase19r/comparison.{md,json}`（随代码入库）：四场的横向对比、六项准入门槛与配对 Bootstrap（只读入库汇总）。

用法：
    uv run python scripts/run_phase19r_rule_screen.py run --config configs/rule_exp/r19_smart_ls.yaml
    uv run python scripts/run_phase19r_rule_screen.py run --all                 # 四场登记配置依次各跑一次
    uv run python scripts/run_phase19r_rule_screen.py run --all --smoke-test    # 合成面板走通全流程，只写 outputs/
    # 真实数据上的静默干跑：走完全部代码路径，不落盘、不看绩效数字
    uv run python scripts/run_phase19r_rule_screen.py run --all --no-save --no-reports --quiet
    # 横向对比（Gate 1 的结论由调用方如实告知）
    uv run python scripts/run_phase19r_rule_screen.py compare --gate-1 passed --gate-1-note "uv run pytest -m 'not slow' -q → 1150 passed"
    uv run python scripts/run_phase19r_rule_screen.py all --gate-1 passed --gate-1-note "..."   # run --all 再 compare
    # 在 git worktree 里运行：已落盘的面板与本地明细只读自主检出目录，产物仍写在本仓库根目录下
    uv run python scripts/run_phase19r_rule_screen.py all --data-root E:/E_workspace/trading --gate-1 passed

退出码：流程跑完即为 0（研究结论见终端汇总、summary.json 与横向对比报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from src.rule_exp import compare as cp  # noqa: E402
from src.rule_exp import pipeline as pipe  # noqa: E402
from src.rule_exp import report as rp  # noqa: E402


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", default=None, help="已落盘面板（与 T3_ASVOL 本地逐日净值）所在的仓库根目录；缺省为本仓库根目录")


def _run_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument("--quiet", action="store_true", help="静默干跑：不打印汇总表（真实数据上的全路径演练，不看绩效数字）")
    parser.add_argument("--overwrite", action="store_true", help="入库目录里已有该场汇总时仍然覆盖（正式实验只应跑一次，缺省拒绝）")


def _compare_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gate-1", choices=cp.GATE_1_STATUSES, default="unknown",
        help="Gate 1（新增单测、账本恒等式、AST 隔离、封存断言与 Ruff）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="读四场入库汇总并写横向对比的仓库根目录（测试时指向临时目录）")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="阶段十九-R 纯规则新支柱快筛 RULE_EXP：四场受控实验 + 六项准入门槛的横向对比")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="跑一场（--config）或全部登记配置（--all）")
    run.add_argument("--config", default=None, help="实验配置文件（configs/rule_exp/*.yaml）")
    run.add_argument("--all", action="store_true", help=f"依次跑全部登记配置：{' / '.join(cp.CONFIGS.values())}")
    _common(run)
    _run_flags(run)
    compare = commands.add_parser("compare", help="只读入库汇总，生成横向对比")
    _common(compare)
    _compare_flags(compare)
    both = commands.add_parser("all", help="run --all 之后立即 compare（--smoke-test 时只跑合成冒烟）")
    _common(both)
    _run_flags(both)
    _compare_flags(both)
    return parser


def _configs(args: argparse.Namespace) -> list[Path]:
    if args.command == "all" or getattr(args, "all", False):  # `all` 子命令本身就是「全部登记配置」
        return [REPO_ROOT / cp.CONFIG_DIR / name for name in cp.CONFIGS.values()]
    if not getattr(args, "config", None):  # `all` 子命令没有 --config
        raise SystemExit("run 需要 --config <yaml> 或 --all")
    return [Path(args.config)]


def _run(args: argparse.Namespace) -> None:
    formal = not args.smoke_test and not args.no_reports and not args.no_save
    for path in _configs(args):
        cfg = load_config(path)
        report_dir = resolve_path(cfg["run"]["reports_dir"]) / str(cfg["run"]["name"])
        if formal and (report_dir / "summary.json").exists() and not args.overwrite:
            raise SystemExit(f"{report_dir / 'summary.json'} 已存在：正式实验只跑一次，不覆盖（确需重跑请研发团队确认后加 --overwrite）")
        pipe.run_rule_exp(
            cfg, smoke=args.smoke_test, save=not args.no_save, write_report=not args.no_reports, quiet=args.quiet, data_root=args.data_root,
        )


def _compare(args: argparse.Namespace) -> None:
    report = cp.build_comparison(Path(args.root), details_root=args.data_root or args.root, gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.OUT_DIR))
    promotion = report["data"]["promotion"]
    for code, item in promotion["candidates"].items():
        print(f"  {code}：" + "；".join(
            f"第 {number} 项 {'✓' if check['passed'] else '✗'} {check['label']}" for number, (key, check) in enumerate(item["checks"].items(), start=1)
        ) + f" → {item['n_passed']} / 6，{'准入' if item['admitted'] else '不准入'}")
    print("准入判定：" + ("、".join(promotion["admitted"]) if promotion["admitted"] else "没有任何一场满足全部六项准入门槛，不准入"))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    rp.make_console()
    if args.command in ("run", "all"):
        _run(args)
    if args.command in ("compare", "all") and not (args.command == "all" and args.smoke_test):
        _compare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
