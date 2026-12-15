#!/usr/bin/env python
"""阶段十三-B：Q1_GUARD 只读前瞻模拟盘的运行入口（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 4 节）。

100% 只读、零私钥、零下单接口：只访问 Binance 公共行情接口，四条腿在 2026-12-01 起的前向数据上各记一条 Taker 基准虚拟账本与一条
分批被动 Maker 模拟账本。策略与风控常数全部来自 configs/joint/p12b_quad_q1_guard.yaml，本脚本不提供任何调参入口。

步骤：
    --freeze-models               只做一次：用 <= 2026-11-30 23:00 UTC 的数据训练并冻结 A3 的 9 个 LightGBM 种子（已冻结即拒绝覆盖）
    --catchup-from 2026-12-01     首次：从前瞻起点把整个窗口补齐到最新「数据到齐」的闭合小时（之后每次运行都从零重算整条账本，
                                  与哈希链日志逐条比对后只追加新小时，所以它与 --once 是同一条流程）
    --once                        之后：跑一次（定时任务每小时调用一次；--live-bookticker 另给持仓池 + 候选池采一次盘口）
    --replay-booked               只读重放：不同步、零外网请求，用本地已入账的行情缓存把账本重放到日志里最后一个已入账小时并重新
                                  生成汇总与看板（哈希链日志逐条比对、不追加任何小时；只用于看板显示口径的修正）
    --smoke-test                  离线冒烟：合成行情走同一条流程，写 outputs/_smoke_paper/<时间戳>/，零外网请求、不写 reports/

用法：
    uv run python scripts/run_paper_q1_guard.py --freeze-models
    uv run python scripts/run_paper_q1_guard.py --catchup-from 2026-12-01 --proxy http://127.0.0.1:7897
    uv run python scripts/run_paper_q1_guard.py --once --live-bookticker --proxy http://127.0.0.1:7897
    uv run python scripts/run_paper_q1_guard.py --replay-booked
    uv run python scripts/run_paper_q1_guard.py --smoke-test

退出码：流程跑完即为 0；冻结模型校验不过、行情缓存或配置变了导致历史账本无法复现、账务恒等式不成立等一律非零退出。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.paper import runner  # noqa: E402

FORMAL_STEPS = ("freeze_models", "catchup_from", "once", "replay_booked")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十三-B：Q1_GUARD 只读前瞻模拟盘（100% 只读、零私钥、零下单）")
    parser.add_argument("--freeze-models", action="store_true", help="只做一次：冻结 A3 的 9 个种子（训练数据右端 2026-11-30 23:00 UTC）")
    parser.add_argument("--catchup-from", metavar="YYYY-MM-DD", help="从这天 00:00 UTC 起补齐整个前瞻窗口；只接受配置锁定的前瞻起点")
    parser.add_argument("--once", action="store_true", help="跑一次前瞻回放（定时任务每次调用一次）")
    parser.add_argument("--live-bookticker", action="store_true", help="本次运行给持仓池 + 候选池采一次 bookTicker（需外网）")
    parser.add_argument(
        "--replay-booked", action="store_true",
        help="只读重放已入账的小时：不同步、零外网请求，回放到哈希链日志里最后一个已入账小时并重新生成汇总与看板（不追加任何小时）",
    )
    parser.add_argument("--proxy", default=None, help="Binance 公共 REST 走的本机代理，如 http://127.0.0.1:7897（只经命令行传入）")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟：合成行情走同一条流程，写 outputs/_smoke_paper/<时间戳>/")
    parser.add_argument("--config", default=runner.CONFIG, help="运行器配置（默认 configs/paper/paper_q1_guard.yaml）")
    args = parser.parse_args(argv)
    if args.smoke_test and any(getattr(args, step) or args.live_bookticker for step in FORMAL_STEPS):
        parser.error("--smoke-test 不能与 --freeze-models / --catchup-from / --once / --replay-booked / --live-bookticker 同用")
    if not args.smoke_test and not any(getattr(args, step) for step in FORMAL_STEPS):
        parser.error("需要 --freeze-models、--catchup-from、--once 或 --replay-booked 之一")
    if args.live_bookticker and not (args.once or args.catchup_from):
        parser.error("--live-bookticker 只与 --once 或 --catchup-from 同用")
    if args.replay_booked and (args.freeze_models or args.catchup_from or args.once):
        parser.error("--replay-booked 是独立的只读重放：不能与 --freeze-models / --catchup-from / --once 同用")
    console = make_console()
    params = runner.load_paper_params(args.config)
    if args.smoke_test:
        base = REPO_ROOT / "outputs" / "_smoke_paper"
        base.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix=f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_", dir=base))
        summary = runner.run_smoke(params, workspace, log=console.print)
        console.print(f"冒烟工作区：{workspace}")
    else:
        catchup = datetime.strptime(args.catchup_from, "%Y-%m-%d") if args.catchup_from else None
        summary = runner.run_paper(
            params, catchup_from=catchup, freeze_models=args.freeze_models, live=args.live_bookticker, replay_booked=args.replay_booked,
            proxy=args.proxy, log=console.print,
        )
    for unit, account in summary["accounts"].items():
        console.print(
            f"{unit}：Taker 基准期末权益 {account['taker']['equity_end']:,.2f} USDT（累计 {account['taker']['total_return']:+.2%}），"
            f"Maker 模拟 {account['maker']['equity_end']:,.2f} USDT（净效应 {account['net_effect_usdt']:+,.2f} USDT）"
        )
    console.print(f"回放窗口 {summary['window']['forward_start']} ~ {summary['window']['last_closed']}，{summary['window']['n_hours']:,} 个闭合小时")
    console.print(f"日志 {summary['strategy']['ledger']}：{summary['ledger_log']['n_records']:,} 条（本次新增 {summary['ledger_log']['n_appended']:,} 条）")
    console.print(f"告警 {len(summary['alerts'])} 条" + ("" if summary["smoke"] else f"；汇总已写入 {params.reports_dir.as_posix()}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
