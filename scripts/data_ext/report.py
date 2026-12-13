#!/usr/bin/env python
"""质检 → 归档空洞的 REST 回补 → 重写三份入库报告（``reports/data_ext/``）。

用法：
    uv run python scripts/data_ext/report.py --proxy http://127.0.0.1:7897   # 质检 + 回补 + 报告
    uv run python scripts/data_ext/report.py --no-backfill                  # 只质检与报告（不联网）
    uv run python scripts/data_ext/report.py --no-metrics                   # 跳过较慢的 metrics 1H 聚合质检

质检只读 ``data_ext/`` 下已构建的分区与主仓库现有 ``data/panel``（只读参照），不改写任何数据；逐标的质检表写到
``data_ext/binance/_manifest/quality/``。报告里的数字全部由落盘的清单 / 状态库 / 汇总插值，数据集状态只用六种口径之一。
退出码：归档空洞回补有失败项时 1。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.cli import Log, base_parser, describe, make_client, make_config  # noqa: E402
from src.data_ext.report import build_reports  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("质检 + 归档空洞的 REST 回补 + 三份入库报告")
    parser.add_argument("--no-backfill", action="store_true", help="不向 REST 回补归档空洞（完全不联网）")
    parser.add_argument("--no-metrics", action="store_true", help="跳过 metrics 的 1H 聚合质检（较慢）")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.root / "binance" / "_logs" / "report.log")
    describe(cfg, log)
    result = build_reports(cfg, client=None if args.no_backfill else make_client(cfg), log=log, with_metrics=not args.no_metrics)
    log(f"[report] 数据集状态：{result['statuses']}")
    failed = [name for name, item in result.get("backfill", {}).items() if not item.get("ok", True)]
    if failed:
        log(f"[report] 归档空洞回补有失败项：{failed}（重跑同一命令即可续传）")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
