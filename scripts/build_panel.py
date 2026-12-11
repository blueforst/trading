#!/usr/bin/env python
"""一键构建全市场面板（共享数据底座，两个策略分支共用同一份面板）：
可选先拉取 / 增量更新数据（--ingest），再把单币 Parquet 拼成按月分区面板并输出体检报告。

用法：
    uv run --extra ingest python scripts/build_panel.py --ingest            # 下载（断点续传）并构建面板
    uv run python scripts/build_panel.py                                   # 只用本地已有数据重建面板
    uv run --extra ingest python scripts/build_panel.py --ingest --force   # 忽略断点状态全量重拉

数据配方（下载起始日、合约类型、落盘路径）来自共享配置 configs/base.yaml，不含任何策略参数。

产物：面板写入 data/panel（不入库）；体检报告（含按合约、按月明细）写入 outputs/panel_health（不入库），
其中的体检汇总（panel_health.json / panel_health.md）另存一份到 reports/health/panel_health，随代码入库。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from src.config import get_section, load_config, parse_utc, resolve_path  # noqa: E402
from src.data.panel_builder import (  # noqa: E402
    build_panel,
    health_summary_dict,
    health_to_markdown,
    panel_health,
    render_health_tables,
)
from src.data.ingest import run_ingest  # noqa: E402  (惰性导入 kline_data，仅在真正下载时触发)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建全市场 1H 面板（Parquet，按月分区）")
    parser.add_argument("--config", default="configs/base.yaml", help="共享数据底座配置文件（默认 configs/base.yaml）")
    parser.add_argument("--ingest", action="store_true", help="先调用 kline_data 拉取 / 增量更新数据")
    parser.add_argument("--force", action="store_true", help="忽略断点状态全量重拉（仅 --ingest 时生效）")
    parser.add_argument("--workers", type=int, default=None, help="下载并发数（覆盖配置）")
    parser.add_argument("--report-dir", default=None, help="体检报告输出目录（默认 <output_dir>/panel_health）")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data = get_section(cfg, "data", default={}) or {}
    raw_root = resolve_path(data.get("raw_root", "data/kline"))
    panel_dir = resolve_path(data.get("panel_dir", "data/panel"))
    exchange = str(data.get("exchange", "binance"))
    interval = str(data.get("interval", "1h"))

    if args.ingest:
        summary = run_ingest(cfg, force=args.force, max_workers=args.workers)
        if not summary.ok:
            print(f"[warn] 有 {len(summary.failures)} 个合约下载失败，面板将基于已成功的数据构建", file=sys.stderr)

    report, frame = build_panel(
        raw_root,
        panel_dir,
        exchange=exchange,
        interval=interval,
        start=parse_utc(data.get("start")),
        return_frame=True,
    )
    table = Table(title="Panel build", box=None)
    table.add_column("item")
    table.add_column("value", justify="right")
    for key, value in vars(report).items():
        table.add_row(key, str(value))
    console = Console()
    console.print(table)

    health = panel_health(frame)
    report_dir = resolve_path(args.report_dir) if args.report_dir else resolve_path(
        get_section(cfg, "run", "output_dir", default="outputs")
    ) / "panel_health"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "panel_health.json").write_text(
        json.dumps(health_summary_dict(health), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / "panel_health.md").write_text(health_to_markdown(health), encoding="utf-8")
    health.monthly.write_csv(report_dir / "panel_health_monthly.csv")
    health.per_symbol.write_csv(report_dir / "panel_health_by_symbol.csv")
    for item in render_health_tables(health):
        console.print(item)
    console.print(f"体检报告已写入 {report_dir}")
    if args.report_dir is None:  # 默认位置时，体检汇总另存到入库目录（AGENTS.md 第 4、5 节）；自定义位置时不越界写文件
        tracked = resolve_path(get_section(cfg, "run", "reports_dir", default="reports")) / "health" / "panel_health"
        tracked.mkdir(parents=True, exist_ok=True)
        for name in ("panel_health.json", "panel_health.md"):
            shutil.copyfile(report_dir / name, tracked / name)
        console.print(f"体检汇总已另存到 {tracked}（随代码入库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
