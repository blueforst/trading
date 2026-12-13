#!/usr/bin/env python
"""按归档清单断点续传地下载 Binance Vision 归档（原始 zip 落盘到 ``data_ext/binance/<dataset>/raw/<SYMBOL>/``）。

用法：
    uv run python scripts/data_ext/ingest.py --root data_ext                                    # 全部数据集，按下面的优先级顺序
    uv run python scripts/data_ext/ingest.py --proxy http://127.0.0.1:7897                       # 直连不通时走代理
    uv run python scripts/data_ext/ingest.py --datasets um_funding_rate um_premium_index_1h      # 只下某几个（按给定顺序）
    uv run python scripts/data_ext/ingest.py --datasets metrics_5m --symbols BTCUSDT ETHUSDT     # 限定标的
    uv run python scripts/data_ext/ingest.py --force                                             # 忽略断点状态全部重下
中断后重跑同一条命令即可续传；同一数据源同时只允许一个采集进程（第二个会被拒绝启动）。
默认顺序：永续 K 线 → 资金费率 → 溢价指数 → 指数价格 → 标记价格 → 现货 K 线 → metrics 5 分钟（日度归档，量最大放最后）。
退出码：全部成功 0；有失败 / 被中断 / 磁盘不足 1。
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
from src.data_ext.discover import ordered_refs  # noqa: E402
from src.data_ext.ingest import ArchiveIngestor, SourceLock  # noqa: E402
from src.data_ext.state import StateStore  # noqa: E402
from src.data_ext.util import write_json_atomic  # noqa: E402
from src.data_ext.vision import SOURCE  # noqa: E402

INGEST_ORDER: tuple[str, ...] = (
    "um_klines_1h", "um_funding_rate", "um_premium_index_1h", "um_index_price_1h", "um_mark_price_1h", "spot_klines_1h", "metrics_5m",
)


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("按归档清单断点续传地下载 Binance Vision 归档", datasets=True)
    parser.set_defaults(datasets=list(INGEST_ORDER))
    parser.add_argument("--symbols", nargs="+", default=None, help="只下载这些归档目录名（如 BTCUSDT ETHUSDT）")
    parser.add_argument("--force", action="store_true", help="忽略断点状态与已落盘文件，全部重新下载")
    parser.add_argument("--limit", type=int, default=None, help="每个数据集最多处理的归档数（冒烟 / 抽样用）")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.root / "binance" / "_logs" / "ingest.log")
    describe(cfg, log)
    client = make_client(cfg)
    state = StateStore(cfg.state_path)
    ingestor = ArchiveIngestor(cfg, client, state, force=args.force, log=log)
    failed = False
    with SourceLock(cfg.lock_dir, SOURCE):
        for dataset in args.datasets:
            refs = ordered_refs(cfg, dataset, symbols=args.symbols)
            if args.limit is not None:
                refs = refs[: args.limit]
            summary = ingestor.ingest(dataset, refs)
            write_json_atomic(summary.as_dict(), cfg.manifest_dir / f"{dataset}_ingest_summary.json")
            failed = failed or not summary.ok
            if summary.interrupted:
                break
    state.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
