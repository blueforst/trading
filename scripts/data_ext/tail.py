#!/usr/bin/env python
"""用 Binance REST 公开接口补「月度归档还没发布的当前月」尾部，并拉取资金费率的 REST 历史与当前规则快照。

用法：
    uv run python scripts/data_ext/tail.py --proxy http://127.0.0.1:7897            # K 线类尾部 + 资金费率历史 + fundingInfo
    uv run python scripts/data_ext/tail.py --skip-funding                            # 只补 K 线类尾部
    uv run python scripts/data_ext/tail.py --datasets um_premium_index_1h um_index_price_1h

REST 只认当前有效的 symbol：注册表里的每个标的都会尝试，已下架的会被 REST 拒绝并如实计数（它们要等月度归档发布）。
随后运行 scripts/data_ext/build.py 把快照构建成当前月分区。REST 与归档源各用独立的并发闸门，可与归档下载同时进行。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import polars as pl  # noqa: E402

from src.data_ext.cli import Log, base_parser, describe, make_client, make_config  # noqa: E402
from src.data_ext.discover import load_registry  # noqa: E402
from src.data_ext.rest import TAIL_ENDPOINTS, fetch_funding_history, fetch_funding_info, fetch_tails  # noqa: E402
from src.data_ext.util import write_json_atomic  # noqa: E402
from src.data_ext.vision import DATASETS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("REST 补当前月尾部 + 资金费率历史与规则快照", datasets=True)
    parser.set_defaults(datasets=list(DATASETS))
    parser.add_argument("--skip-funding", action="store_true", help="不拉资金费率 REST 历史与 fundingInfo")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.root / "binance" / "_logs" / "tail.log")
    describe(cfg, log)
    client, registry, failed = make_client(cfg), load_registry(cfg), False
    for dataset in [name for name in TAIL_ENDPOINTS if name in args.datasets]:
        market = DATASETS[dataset].market
        symbols = registry.filter(pl.col("market") == market)["vision_symbol"].to_list()
        result = fetch_tails(cfg, client, dataset, symbols, log=log)
        write_json_atomic(result.as_dict(), cfg.manifest_dir / f"{dataset}_tail_summary.json")
        failed = failed or not result.ok
    if not args.skip_funding and "um_funding_rate" in args.datasets:
        rules = fetch_funding_info(cfg, client)
        log(f"[rest] fundingInfo：{len(rules)} 个合约的当前结算规则已存快照")
        symbols = registry.filter(pl.col("market") == "um")["vision_symbol"].to_list()
        result = fetch_funding_history(cfg, client, symbols, log=log)
        write_json_atomic(result.as_dict(), cfg.manifest_dir / "um_funding_rate_tail_summary.json")
        failed = failed or not result.ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
