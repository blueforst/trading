#!/usr/bin/env python
"""把已落盘的原始归档构建成按「月 / 标的」分区的压缩 Parquet（幂等、可增量；只读原始归档，不联网）。

用法：
    uv run python scripts/data_ext/build.py                                   # 全部数据集（只构建有新下载的分区）
    uv run python scripts/data_ext/build.py --datasets um_klines_1h metrics_5m
    uv run python scripts/data_ext/build.py --force                            # 全部重建（解析逻辑变更后使用）
    uv run python scripts/data_ext/build.py --datasets um_klines_1h --symbols BTCUSDT ETHUSDT

产物：``data_ext/binance/<dataset>/year=YYYY/month=MM/<SYMBOL>.parquet``；资金费率是单文件 ``um_funding_rate/funding_rate.parquet``
外加周期段 / 周期变化 / 逐条异常三张派生表。构建统计写在 ``data_ext/binance/_manifest/<dataset>_build_stats.parquet``。
K 线类数据集另把最新 REST 快照里的当前月尾部构建成分区（该月月度归档已就绪的标的不重复构建）。
退出码：全部成功 0；有分区构建失败 1。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线：解压与 Parquet 转换 ≤ 4 线程（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.build import build_kline_dataset, build_metrics_dataset  # noqa: E402
from src.data_ext.cli import Log, base_parser, describe, make_config  # noqa: E402
from src.data_ext.funding import build_funding  # noqa: E402
from src.data_ext.rest import build_tail_partitions  # noqa: E402
from src.data_ext.util import write_json_atomic  # noqa: E402

BUILD_ORDER: tuple[str, ...] = (
    "um_klines_1h", "um_funding_rate", "um_premium_index_1h", "um_index_price_1h", "um_mark_price_1h", "spot_klines_1h", "metrics_5m",
)


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("把原始归档构建成分区 Parquet（不联网）", datasets=True)
    parser.set_defaults(datasets=list(BUILD_ORDER))
    parser.add_argument("--force", action="store_true", help="全部重建（默认只构建有新下载的分区）")
    parser.add_argument("--symbols", nargs="+", default=None, help="只构建这些归档目录名（K 线类与 metrics）")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.root / "binance" / "_logs" / "build.log")
    describe(cfg, log)
    failed = False
    for dataset in args.datasets:
        if dataset == "metrics_5m":
            summary = build_metrics_dataset(cfg, log=log, force=args.force, symbols=args.symbols)
        elif dataset == "um_funding_rate":
            summary = build_funding(cfg, log=log)
        else:
            summary = build_kline_dataset(cfg, dataset, log=log, force=args.force, symbols=args.symbols)
            if args.symbols is None:
                build_tail_partitions(cfg, dataset, log=log)
        write_json_atomic(summary.as_dict(), cfg.manifest_dir / f"{dataset}_build_summary.json")
        for name, error in summary.failures[:10]:
            log(f"[build]   FAILED {name}: {error}")
        failed = failed or not summary.ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
