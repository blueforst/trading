#!/usr/bin/env python
"""构建 Binance 现货 1H 面板（阶段五支柱 B 的现货数据底座，docs/PHASE5_DUAL_PILLAR_SPEC.md 1.1）：
按需发现候选现货 → 可选拉取 / 增量下载归档 → 把单币 Parquet 拼成按月分区的现货面板并输出体检报告。

用法：
    uv run --extra ingest python scripts/build_spot.py --ingest                          # 发现候选现货，下载（断点续传）并构建面板
    uv run --extra ingest python scripts/build_spot.py --ingest --proxy http://127.0.0.1:7897   # 归档桶列举直连不通时走本机代理
    uv run python scripts/build_spot.py                                                   # 只用本地已有数据重建面板
    uv run --extra ingest python scripts/build_spot.py --ingest --force                   # 忽略断点状态全量重拉
    uv run python scripts/build_spot.py --smoke-test                                      # 离线合成现货面板冒烟（不联网，秒级）

数据配方（候选门槛、下载起止、落盘路径）来自 configs/spot.yaml，不含任何策略参数。候选永续 = 现有永续面板里历史上任意时刻
30 天日均成交额 >= 2000 万 USDT 的合约；候选现货 = 同名 BASE/USDT，1000* / 1000000* 永续再去前缀；与归档桶现货目录取交集。

产物：现货面板写入 data/spot_panel（不入库）；体检报告（含逐现货对、按月明细）写入 outputs/spot_health（不入库），
其中的体检汇总（spot_health.json / spot_health.md）另存一份到 reports/health/spot_health，随代码入库。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console  # noqa: E402

from src.carry.spot_data import load_spot_config, run_build_spot, save_spot_health, smoke_spot  # noqa: E402
from src.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 Binance 现货 1H 面板（按需发现候选现货并下载归档）")
    parser.add_argument("--config", default="configs/spot.yaml", help="现货数据底座配置文件（默认 configs/spot.yaml）")
    parser.add_argument("--ingest", action="store_true", help="先调用 kline_data 拉取 / 增量更新候选现货的归档")
    parser.add_argument("--force", action="store_true", help="忽略断点状态全量重拉（仅 --ingest 时生效）")
    parser.add_argument("--workers", type=int, default=None, help="下载并发数（覆盖配置）")
    parser.add_argument("--proxy", default=None, help="归档桶列举与下载用的代理，如 http://127.0.0.1:7897（覆盖配置）")
    parser.add_argument("--report-dir", default=None, help="体检报告输出目录（默认 <output_dir>/spot_health）")
    parser.add_argument("--smoke-test", action="store_true", help="离线合成现货面板冒烟：不联网，只写 outputs/spot_smoke/")
    args = parser.parse_args(argv)

    console = Console()
    config = load_spot_config(load_config(args.config), proxy=args.proxy, force=args.force, max_workers=args.workers)
    if args.smoke_test:
        run = smoke_spot(config, console=console)
        return 0 if run.report.n_rows > 0 else 1
    run = run_build_spot(config, ingest=args.ingest, console=console)
    report_dir = save_spot_health(config, run.health, report_dir=Path(args.report_dir) if args.report_dir else None)
    console.print(f"体检报告已写入 {report_dir}")
    if args.report_dir is None:
        console.print(f"体检汇总已另存到 {config.reports_dir / 'health' / 'spot_health'}（随代码入库）")
    failures = list(getattr(run.ingest, "failures", ()) or ()) if run.ingest is not None else []
    if failures:
        print(f"[warn] 有 {len(failures)} 个现货下载失败，面板基于已成功的数据构建", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
