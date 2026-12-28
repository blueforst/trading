#!/usr/bin/env python
"""跨体制组合层杠铃 + TradFi 压力防御（阶段二十九 Track 3）入口（docs/PHASE29_TASK_SPEC.md 第 3 节、docs/PHASE29_REGISTER.md 第 3.4 节与口径 K29-14 / K29-15）。

对参数矩阵登记的四场各做一次 5 年回测（``configs/portfolio/<运行>.yaml`` = ``p26_t3_5y.yaml`` 只改运行名、入库目录与本场的开关；面板
``outputs/p25_dev_carry_5y_panels``、样本外 ``2021-03-01 ~ 2026-05-31``）：统一账户逐小时联合回放 × 4 档成本 + Maker 专项档，汇总写
``reports/portfolio/phase29_barbell/runs/<运行>/``（随代码入库），明细写 ``outputs/<运行>/``（不入库）；之后按 ``K_BARBELL29`` 从各场与基线
``p26_t3_5y`` 的逐日净值机械判定，写 ``reports/portfolio/phase29_barbell/trigger.{json,md}``。

正式实验只跑一次：uv run python scripts/run_phase29_barbell.py [--runs p29_t3_barbell_cta,...]
只重算触发判定（不重跑回测）：uv run python scripts/run_phase29_barbell.py --trigger-only
冒烟（合成行情，只写 outputs/_p29_barbell_smoke/，不判定）：uv run python scripts/run_phase29_barbell.py --smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import load_config  # noqa: E402
from src.portfolio import barbell as bb  # noqa: E402
from src.portfolio.tri_pipeline import run_phase6_tri_pillar  # noqa: E402

REPORTS_DIR = "reports/portfolio/phase29_barbell"
BASELINE_DIR = "reports/portfolio/p26_t3_5y"
OUTPUT_DIR = "outputs"
RUNS_SUBDIR = "runs"  # 各场汇总落在 <reports-dir>/runs/<运行>/（与 configs/portfolio/p29_t3_*.yaml 的 run.reports_dir 同一写法）
SMOKE_DIR = "outputs/_p29_barbell_smoke"


def log(message: str) -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十九 Track 3：跨体制组合层杠铃 + TradFi 压力防御（纯规则、零搜参、5 年双时代）")
    parser.add_argument("--runs", default=",".join(bb.RUN_IDS), help=f"逗号分隔的运行清单（缺省全部：{','.join(bb.RUN_IDS)}）")
    parser.add_argument("--trigger-only", action="store_true", help="不重跑回测，只读各场与基线的逐日净值重算 K_BARBELL29")
    parser.add_argument("--smoke", action="store_true", help="用合成行情把四场的开关都跑通（只写 outputs/_p29_barbell_smoke/，不判定）")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="各场明细与逐日净值的根目录（不入库）")
    parser.add_argument("--reports-dir", default=REPORTS_DIR, help="四场的入库汇总目录（各场写 <reports-dir>/<运行>/）")
    parser.add_argument("--baseline-dir", default=BASELINE_DIR, help="基线 p26_t3_5y 的入库汇总目录（读配置快照里的初始权益）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    run_ids = tuple(item.strip() for item in args.runs.split(",") if item.strip())
    if unknown := sorted(set(run_ids) - set(bb.RUN_IDS)):
        log(f"[barbell] 未登记的运行：{unknown}（只能是 {bb.RUN_IDS}）")
        return 2

    if args.smoke:
        for run_id in bb.RUN_IDS:
            cfg = load_config(_ROOT / "configs" / "portfolio" / f"{run_id}.yaml")
            cfg["run"]["output_dir"] = str(_ROOT / SMOKE_DIR)  # 合成行情的明细只进冒烟目录
            cfg["run"]["reports_dir"] = str(_ROOT / SMOKE_DIR / "reports")
            summary = run_phase6_tri_pillar(cfg, smoke=True, run_id=run_id, console=make_console(), write_report=False)
            block = summary["regime_overlay"]
            switches = sorted(key for key in block["barbell"] if key != "n_blocked_zero")
            log(f"[barbell] 冒烟 {run_id}：开关 {switches}；被拦下的新开仓候选 {block['barbell']['n_blocked_zero']}；被缩放的新开仓 {block['n_scaled_entries']}")
        log(f"[barbell] 冒烟完成：{SMOKE_DIR}（合成行情，指标没有实际意义，不做触发判定）")
        return 0

    output_dir, reports_dir = _ROOT / args.output_dir, _ROOT / args.reports_dir
    if not args.trigger_only:
        for run_id in run_ids:
            cfg = load_config(_ROOT / "configs" / "portfolio" / f"{run_id}.yaml")
            log(f"[barbell] {run_id}：{json.dumps(bb.RUNS[run_id], ensure_ascii=False)} → {cfg['run']['reports_dir']}/{run_id}")
            if Path(cfg["run"]["reports_dir"]).resolve() != (reports_dir / RUNS_SUBDIR).resolve():
                raise ValueError(f"{run_id} 的 run.reports_dir（{cfg['run']['reports_dir']}）不是 <reports-dir>/runs（{reports_dir.as_posix()}/{RUNS_SUBDIR}）：触发判定读不到它")
            run_phase6_tri_pillar(cfg, run_id=run_id, console=make_console())

    run_views: dict[str, dict[str, dict[str, dict]]] = {}
    for run_id in bb.RUN_IDS:
        snapshot = reports_dir / RUNS_SUBDIR / run_id / "config_snapshot.yaml"
        if not snapshot.exists():
            log(f"[barbell] 缺少已入库的配置快照：{snapshot.as_posix()}")
            return 2
        daily = bb.load_nav(output_dir / run_id / "daily_nav.csv", initial_equity=bb.initial_equity_of(snapshot))
        run_views[run_id] = bb.views_by_segment(daily)
    baseline_snapshot = _ROOT / args.baseline_dir / "config_snapshot.yaml"
    baseline = bb.views_by_segment(bb.load_nav(output_dir / bb.BASELINE / "daily_nav.csv", initial_equity=bb.initial_equity_of(baseline_snapshot)))
    trigger = bb.build_trigger(run_views, baseline, gate=bb.GATE, log=log)
    path = reports_dir / bb.TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trigger, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    (reports_dir / "trigger.md").write_text(bb.trigger_markdown(trigger), encoding="utf-8", newline="\n")
    log(f"[barbell] K_BARBELL29：{'过线' if trigger['passed_any'] else '不过线'}；Barbell_best = {trigger['barbell_best'] or '无'} → {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
