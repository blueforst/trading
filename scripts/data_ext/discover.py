#!/usr/bin/env python
"""列举 Binance Vision 归档桶，建立全市场标的注册表（含已下架 / 更名后留档的合约）与各数据集的归档清单。

用法：
    uv run python scripts/data_ext/discover.py                                        # 全部数据集（直连）
    uv run python scripts/data_ext/discover.py --root data_ext --proxy http://127.0.0.1:7897
    uv run python scripts/data_ext/discover.py --datasets metrics_5m                  # 只刷新某个数据集的清单

产物（不入库）：data_ext/binance/_manifest/ 下的 symbols.parquet（注册表）、<dataset>.parquet（归档清单）、
discovery_summary.json（发现计数）。只发列举与元数据请求，不下载归档。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线：解压与 Parquet 转换 ≤ 4 线程（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.cli import Log, base_parser, describe, make_client, make_config  # noqa: E402
from src.data_ext.discover import discover, save_universe  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = base_parser("列举 Binance Vision 归档桶，建立标的注册表与归档清单", datasets=True).parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.manifest_dir / "discover.log")
    describe(cfg, log)
    client = make_client(cfg)
    universe = discover(cfg, client, log=log, datasets=tuple(args.datasets))
    out = save_universe(cfg, universe)
    reg = universe.registry
    log(f"[discover] 永续 {reg.filter(reg['market'] == 'um').height} 个（在架 {int(reg.filter(reg['market'] == 'um')['is_trading'].sum())} 个），"
        f"现货 {reg.filter(reg['market'] == 'spot').height} 个；清单写入 {out}")
    for dataset in universe.manifests:
        info = universe.notes["datasets"][dataset]
        log(f"[discover]   {dataset}: 归档 {info['n_archives']:,} 个 / 标的 {info['n_symbols_with_archives']}，"
            f"周期 {info['first_period']} ~ {info['last_period']}，共 {info['total_bytes'] / 1024**2:,.1f} MiB，"
            f"无 CHECKSUM {info['n_without_checksum']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
