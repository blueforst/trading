#!/usr/bin/env python
"""构建 Binance Vision 永续 metrics 1H 面板（阶段六支柱 C 的数据底座，docs/PHASE6_TRI_PILLAR_SPEC.md 第 2 节）：
发现候选成熟币 → 可选拉取 / 断点续传日度 5 分钟 metrics 归档 → 严格因果的 1H 聚合（去重 + [H:00, H:55] 截断）→ 体检。

用法：
    uv run python scripts/build_metrics.py --ingest                                   # 发现候选成熟币，下载（断点续传）并构建面板
    uv run python scripts/build_metrics.py --ingest --proxy http://127.0.0.1:7897      # 归档直连不通时走本机代理
    uv run python scripts/build_metrics.py                                             # 只用本地已有归档重建面板与体检汇总
    uv run python scripts/build_metrics.py --ingest --force                            # 忽略断点状态与已下载文件全量重拉
    uv run python scripts/build_metrics.py --smoke-test                                # 离线合成归档冒烟（不联网，秒级）

数据配方（候选门槛、下载起止、落盘路径）来自 configs/metrics.yaml，不含任何策略参数。候选成熟币 = 永续面板里每个月初
30 日 ADV 前 30 且上市满 180 天的合约 ∪ 全期 ADV 前 60；各合约的下载日期按它在永续面板里的首末有效 K 线裁剪。

产物：metrics 面板写入 data/metrics_panel（不入库）；体检报告（含逐合约、按月明细）写入 outputs/metrics_health（不入库），
其中的体检汇总（metrics_health.json / metrics_health.md）另存一份到 reports/health/metrics_health，随代码入库。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console  # noqa: E402

from src.config import load_config  # noqa: E402
from src.oi_rev.metrics_data import (  # noqa: E402
    load_metrics_config, run_build_metrics, save_metrics_health, smoke_metrics,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 Binance Vision 永续 metrics 1H 面板（候选成熟币的日度 5 分钟归档）")
    parser.add_argument("--config", default="configs/metrics.yaml", help="metrics 数据底座配置文件（默认 configs/metrics.yaml）")
    parser.add_argument("--ingest", action="store_true", help="先下载 / 断点续传候选成熟币的日度 metrics 归档")
    parser.add_argument("--force", action="store_true", help="忽略断点状态与已下载文件全量重拉（仅 --ingest 时生效）")
    parser.add_argument("--workers", type=int, default=None, help="下载并发数（覆盖配置）")
    parser.add_argument("--proxy", default=None, help="归档下载用的代理，如 http://127.0.0.1:7897（覆盖配置）")
    parser.add_argument("--report-dir", default=None, help="体检报告输出目录（默认 <output_dir>/metrics_health）")
    parser.add_argument("--smoke-test", action="store_true", help="离线合成归档冒烟：不联网，只写 outputs/metrics_smoke/")
    args = parser.parse_args(argv)

    console = Console()
    config = load_metrics_config(load_config(args.config), proxy=args.proxy, force=args.force, max_workers=args.workers)
    if args.smoke_test:
        run = smoke_metrics(config, console=console)
        return 0 if run.report.n_rows > 0 else 1
    run = run_build_metrics(config, ingest=args.ingest, console=console)
    report_dir = save_metrics_health(config, run.health, report_dir=Path(args.report_dir) if args.report_dir else None)
    console.print(f"体检报告已写入 {report_dir}")
    if args.report_dir is None:
        console.print(f"体检汇总已另存到 {config.reports_dir / 'health' / 'metrics_health'}（随代码入库）")
    if run.ingest is not None and not run.ingest.ok:
        print(f"[warn] 有 {run.ingest.n_failed} 个日度归档下载 / 解析失败（{run.ingest.status_path}），面板基于已成功的归档构建；"
              "重跑同一条命令即可断点续传补齐", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
