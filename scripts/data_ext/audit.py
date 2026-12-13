#!/usr/bin/env python
"""任务 1 审计：现有 ``data/metrics_panel``（1H 聚合面板）对 ``data/metrics_raw`` 里的 Binance Vision 5 分钟原始归档的完整性质检。

用法（只读主仓库现有数据，不联网）：
    uv run python scripts/data_ext/audit.py --main-repo-root E:/E_workspace/trading --root data_ext
    uv run python scripts/data_ext/audit.py --symbols BTCUSDT ETHUSDT          # 只审计部分合约（快速核对）

输出：``data_ext/binance/_manifest/metrics_panel_audit.json``（可复现性逐键逐列比对、信息损失、标签语义按月统计、
空值率、滞后对齐核对），数字由 scripts/data_ext/report.py 写进 reports/data_ext/DATA_QUALITY_REPORT.md。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.audit import run_panel_audit  # noqa: E402
from src.data_ext.cli import Log, base_parser, describe, make_config  # noqa: E402
from src.data_ext.util import write_json_atomic  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("审计现有 metrics 1H 面板对 5 分钟原始归档的完整性（只读）")
    parser.add_argument("--symbols", nargs="+", default=None, help="只审计这些归档目录名")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    log = Log(cfg.manifest_dir / "audit.log")
    describe(cfg, log)
    main_root = cfg.main_repo_root
    raw, panel, klines = main_root / "data" / "metrics_raw" / "raw", main_root / "data" / "metrics_panel", main_root / "data" / "panel"
    for path in (raw, panel, klines):
        if not path.exists():
            print(f"主仓库里找不到 {path}（请用 --main-repo-root 指向主仓库根目录）", file=sys.stderr)
            return 2
    report = run_panel_audit(raw, panel, log=log, kline_panel_dir=klines, symbols=args.symbols)
    write_json_atomic(report.as_dict(), cfg.manifest_dir / "metrics_panel_audit.json")
    log(f"[audit] 现有面板 {report.n_panel_rows:,} 行 / 重算 {report.n_rebuilt_rows:,} 行；共同键 {report.n_common:,}，"
        f"仅现有面板 {report.n_only_panel:,}，仅重算 {report.n_only_rebuilt:,}，逐列不一致 {report.mismatches}；"
        f"逐键逐列完全一致 = {report.exact_match}")
    log(f"[audit] 标签语义：含次日 00:00 的文件 {report.files_next_day_label:,} / {report.n_files:,}，缺当日 00:00 的文件 "
        f"{report.files_without_own_midnight:,}；不在 5 分钟整点的行 {report.rows_off_grid:,}")
    log(f"[audit] 小时聚合的信息损失：持仓量小时内相对变化 均值 {report.oi_move_mean:.4%} / P95 {report.oi_move_p95:.4%}，"
        f"超过 1% 的小时占 {report.oi_move_gt1pct_share:.4%}；主动买卖比的小时内方差占比 {report.taker_within_variance_share:.4f}")
    log(f"[audit] 滞后对齐（lag → 相关系数）：{ {name: dict(items) for name, items in report.lag_correlations.items()} }")
    return 0 if report.exact_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
