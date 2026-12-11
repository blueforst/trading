#!/usr/bin/env python
"""拉取跨市场宏观日线（QQQ / DX-Y.NYB / ^VIX），计算宏观状态并做体检（共享数据底座，两个策略分支共用）。

用法：
    uv run --extra macro python scripts/build_macro.py                         # 直连（沿用 yfinance / 环境的代理设置）
    uv run --extra macro python scripts/build_macro.py --proxy http://127.0.0.1:7897   # 经本机代理拉取（Yahoo 直连不通时）
    uv run --extra macro python scripts/build_macro.py --rebuild-only          # 不联网：只用已落盘的日线重算状态与体检

参数来自共享配置 configs/base.yaml 的 `macro` 段：2022-08-01 起到面板终点（`data.end: null` = 上一个完整自然月），
预留 60 个交易日预热。对齐铁律：交易日 D 的日线打上 `available_ts = D 22:00:00 UTC`，只在 D 22:00 UTC 及之后的
1H K 线上可见（口径最早定于 archive/route_a_xs/docs/PHASE3_STF_SPEC.md 第 1 节）。

产物：
* `data/macro/macro_daily.parquet`（不入库）：原始日线 + 清洗后的 4 维宏观状态；
* `outputs/macro_health/`（不入库）：体检汇总；
* `reports/health/macro_health/`（随代码入库）：体检汇总 `macro_health.json` / `macro_health.md`（AGENTS.md 第 4、5 节）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import polars as pl  # noqa: E402
from rich.console import Console  # noqa: E402

from src.config import UTC, get_section, load_config, parse_utc, resolve_path  # noqa: E402
from src.data.ingest import previous_month_end  # noqa: E402
from src.data.macro import (  # noqa: E402
    RAW_DAILY_SCHEMA,
    add_macro_states,
    clean_macro_daily,
    fetch_macro_daily,
    health_summary_dict,
    health_to_markdown,
    load_macro_params,
    macro_health,
)

REPORT_FILES = ("macro_health.json", "macro_health.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="拉取 QQQ / DXY / VIX 日线并计算严格防前视对齐的宏观状态")
    parser.add_argument("--config", default="configs/base.yaml", help="共享数据底座配置文件（读其 macro / data / run 段）")
    parser.add_argument("--proxy", default=None, help="yfinance 使用的代理，覆盖配置；如 http://127.0.0.1:7897")
    parser.add_argument(
        "--rebuild-only", action="store_true", help="不联网：只用已落盘的 macro_daily.parquet 重算状态与体检"
    )
    parser.add_argument("--report-dir", default=None, help="体检报告输出目录（默认 <output_dir>/macro_health）")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data_end = parse_utc(get_section(cfg, "data", "end", default=None)) or previous_month_end(datetime.now(UTC))
    params = load_macro_params(cfg, data_end=data_end, proxy=args.proxy)
    console = Console()
    if args.rebuild_only:
        raw = clean_macro_daily(pl.read_parquet(params.file, columns=list(RAW_DAILY_SCHEMA)))
        console.print(f"[rebuild-only] 读取已落盘的日线 {params.file}（{raw.height:,} 行），不联网")
    else:
        console.print(f"拉取宏观日线：{params.start} ~ {params.end}，标的 {dict(params.tickers)}，代理 {params.proxy or '（不设置）'}")
        raw = fetch_macro_daily(params)
    daily = add_macro_states(raw, params)
    params.file.parent.mkdir(parents=True, exist_ok=True)
    tmp = params.file.with_suffix(".parquet.tmp")
    daily.write_parquet(tmp)
    tmp.replace(params.file)
    console.print(f"宏观日线已写入 {params.file}（{daily.height:,} 行，{daily.width} 列；不入库）")

    health = macro_health(daily, params)
    report_dir = resolve_path(args.report_dir) if args.report_dir else resolve_path(
        get_section(cfg, "run", "output_dir", default="outputs")
    ) / "macro_health"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "macro_health.json").write_text(
        json.dumps(health_summary_dict(health), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / "macro_health.md").write_text(health_to_markdown(health), encoding="utf-8")
    console.print(f"体检汇总已写入 {report_dir}")
    if args.report_dir is None:  # 默认位置时，体检汇总另存到入库目录；自定义位置时不越界写文件
        tracked = resolve_path(get_section(cfg, "run", "reports_dir", default="reports")) / "health" / "macro_health"
        tracked.mkdir(parents=True, exist_ok=True)
        for name in REPORT_FILES:
            shutil.copyfile(report_dir / name, tracked / name)
        console.print(f"体检汇总已另存到 {tracked}（随代码入库）")
    console.print(health_to_markdown(health))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
