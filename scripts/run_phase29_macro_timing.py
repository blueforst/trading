#!/usr/bin/env python
"""宏观 / 衍生品择时支柱 D（阶段二十九 Track 2）回测入口（docs/PHASE29_TASK_SPEC.md 第 2 节、docs/PHASE29_REGISTER.md 第 3.3 节与口径 K29-9 ~ K29-13）。

只读本地面板（BTC / ETH 的 1H K 线与资金费 ``outputs/p13a_dev_panels/panel``、Batch 3 宏面板 ``outputs/p29_dev_batch3_panel/macro_1h.parquet``，
两者都硬断言 ``max(timestamp) < 2026-06-01``），对参数矩阵登记的四场各做一次 5 年回测（``2021-03-01 ~ 2026-05-31``）：365 日因果分位合成得分 →
状态机 → 480h 波动率倒数定仓 → 5 档成本 + 6 个 UTC 相位 + FRED ``T−2 / T−3`` 敏感性重放；汇总写 ``reports/macro_timing/phase29_macro/runs/<运行>/``
（随代码入库），明细写 ``outputs/<运行>/``（不入库）；最后按 ``K_MACRO29`` 机械判定写 ``trigger.json`` / ``trigger.md``。

正式实验只跑一次：uv run python scripts/run_phase29_macro_timing.py [--runs p29_macro_liq_ls,...]
冒烟（合成行情，只写 outputs/_p29_macro_smoke/）：uv run python scripts/run_phase29_macro_timing.py --smoke-test
只重算触发判定（不重跑回测，读已入库的汇总）：uv run python scripts/run_phase29_macro_timing.py --trigger-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_SEALED_FROM  # noqa: E402
from src.macro_timing import (  # noqa: E402
    BASE_TAG, GATE, RUN_IDS, STRATEGIES, SYMBOLS, WINDOW_END, WINDOW_START, CostParams, TradingRules, build_trigger, load_market_frame,
    load_market_panel, load_references, run_one, synthetic_world, write_run, write_trigger,
)

REPORTS_DIR = "reports/macro_timing/phase29_macro"
OUTPUT_DIR = "outputs"
PANEL_DIR = "outputs/p13a_dev_panels/panel"
MARKET_PATH = "outputs/p29_dev_batch3_panel/macro_1h.parquet"
REGIME_D_SUMMARY = "reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json"
T3_NAV = "outputs/p26_t3_5y/daily_nav.csv"
T3_SUMMARY = "reports/portfolio/p26_t3_5y/summary.json"
SMOKE_DIR = "outputs/_p29_macro_smoke"
HOUR = timedelta(hours=1)
SMOKE_WINDOW: tuple[str, str, str] = ("2024-01-01", "2024-03-01", "2024-12-31 23:00:00")  # 合成行情：60 天预热 + 10 个月样本外


def log(message: str) -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十九 Track 2：纯规则宏观 / 衍生品择时支柱 D（BTC / ETH 永续，零搜参）")
    parser.add_argument("--runs", default=",".join(RUN_IDS), help=f"逗号分隔的运行清单（缺省全部：{','.join(RUN_IDS)}）")
    parser.add_argument("--smoke-test", action="store_true", help="用合成行情跑通全流程（不读本地面板，只写 outputs/_p29_macro_smoke/）")
    parser.add_argument("--trigger-only", action="store_true", help="不重跑回测，只读已入库的汇总重算 K_MACRO29 触发判定")
    parser.add_argument("--quiet", action="store_true", help="静默干跑：只打印用时与恒等式误差，不打印绩效数字（真实数据上的全路径演练）")
    parser.add_argument("--panel-dir", default=PANEL_DIR, help="BTC / ETH 1H K 线与资金费面板目录（只读）")
    parser.add_argument("--market", default=MARKET_PATH, help="Batch 3 宏面板 parquet（只读）")
    parser.add_argument("--data-start", default="2020-01-01", help="面板读取起点（只用于 480h 波动 / 365 日分位 / 90 日趋势的预热，不计入绩效）")
    parser.add_argument("--start", default=WINDOW_START.strftime("%Y-%m-%d"), help="样本外起点（登记锁定 2021-03-01）")
    parser.add_argument("--end", default="2026-05-31 23:00:00", help="样本外终点（登记锁定 2026-05-31 23:00 UTC）")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="明细输出根目录（不入库）")
    parser.add_argument("--reports-dir", default=REPORTS_DIR, help="入库汇总目录")
    parser.add_argument("--regime-d-summary", default=REGIME_D_SUMMARY, help="REGIME_D 零重训格的入库汇总（相关性与读入闸门）")
    parser.add_argument("--t3-nav", default=T3_NAV, help="p26_t3_5y 的日净值 CSV（基准档列；不在则 T3 相关性记缺证）")
    parser.add_argument("--t3-summary", default=T3_SUMMARY, help="p26_t3_5y 的入库汇总（夏普恒等核对）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    run_ids = tuple(item.strip() for item in args.runs.split(",") if item.strip())
    unknown = sorted(set(run_ids) - set(RUN_IDS))
    if unknown:
        log(f"[macro] 未登记的运行：{unknown}（只能是 {RUN_IDS}）")
        return 2
    references = load_references(regime_d_summary=_ROOT / args.regime_d_summary, t3_nav=_ROOT / args.t3_nav, t3_summary=_ROOT / args.t3_summary)
    log(f"[macro] 参照：REGIME_D {sorted(references['regime_d']['units'])}；p26_t3_5y {'日净值 ' + references['t3_5y']['path'] if references['t3_5y'] else '缺证'}")

    if not args.trigger_only:
        rules = TradingRules()
        cost = CostParams()
        config = {"run": {"ids": list(run_ids)}, "data": {"panel_dir": args.panel_dir, "market": args.market, "data_start": args.data_start, "start": args.start, "end": args.end},
                  "sealed_from": DEV_SEALED_FROM.isoformat()}
        if args.smoke_test:
            start_panel, start_oos, end = (datetime.fromisoformat(item).replace(tzinfo=UTC) for item in SMOKE_WINDOW)
            market, dense = synthetic_world(start=start_panel, end=end)
            reports_dir, output_dir = _ROOT / SMOKE_DIR / "reports", _ROOT / SMOKE_DIR / "details"
            log(f"[macro] 冒烟：合成行情 {start_panel:%Y-%m-%d} ~ {end:%Y-%m-%d}，样本外 {start_oos:%Y-%m-%d} 起 → {SMOKE_DIR}")
        else:
            data_start = datetime.fromisoformat(args.data_start).replace(tzinfo=UTC)
            start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
            end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
            if (start, end) != (WINDOW_START, WINDOW_END):
                log(f"[macro] 样本外窗口必须是登记锁定的 {WINDOW_START:%Y-%m-%d} ~ {WINDOW_END:%Y-%m-%d %H:%M}，得到 {start} ~ {end}")
                return 2
            market = load_market_frame(_ROOT / args.market, sealed_from=DEV_SEALED_FROM)
            dense = load_market_panel(_ROOT / args.panel_dir, SYMBOLS, start=data_start, end=end, sealed_from=DEV_SEALED_FROM)
            log(f"[macro] 宏面板 {market.height:,} 行 × {market.width} 列；BTC / ETH 行情 {dense.n_hours:,} 小时（{dense.start:%Y-%m-%d %H:%M} ~ {dense.end - HOUR:%Y-%m-%d %H:%M} UTC）")
            reports_dir, output_dir = _ROOT / args.reports_dir, _ROOT / args.output_dir
        for run_id in run_ids:
            began = time.perf_counter()
            run = run_one(market, dense, STRATEGIES[run_id], rules, cost, start=start_oos if args.smoke_test else start, end=end)
            landed, details = write_run(run, output_dir=output_dir, reports_dir=reports_dir, dense=dense, extra_config=config)
            base = run["summary"]["levels"][BASE_TAG]
            shown = "静默（不打印绩效）" if args.quiet else (
                f"{BASE_TAG} 净夏普 {base['metrics']['sharpe']:.3f}、近期 {base['segments']['recent_era']['sharpe']:.3f}、换手 {base['turnover']['annual_one_way_turnover']:.1f}×、"
                f"成交 {base['turnover']['n_fills']} 笔"
            )
            log(f"[macro] {run_id}：{shown}；恒等式误差 {run['summary']['identity_error_max']:.1e}；{time.perf_counter() - began:.1f}s → {landed.as_posix()}")
        if args.smoke_test:
            log(f"[macro] 冒烟完成：{SMOKE_DIR}（合成行情，指标没有实际意义，不写触发判定）")
            return 0

    reports_dir = _ROOT / args.reports_dir
    summaries = {}
    for run_id in RUN_IDS:
        path = reports_dir / "runs" / run_id / "summary.json"
        if not path.exists():
            log(f"[macro] 缺少已入库的汇总：{path.as_posix()}")
            return 2
        summaries[run_id] = json.loads(path.read_text(encoding="utf-8"))
    trigger = build_trigger(summaries, references, gate=GATE, log=(lambda _: None) if args.quiet else log)
    path = write_trigger(trigger, reports_dir)
    log(f"[macro] K_MACRO29：{'静默' if args.quiet else ('过线' if trigger['passed_any'] else '不过线') + '；Macro_best = ' + (trigger['macro_best'] or '无')} → {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
