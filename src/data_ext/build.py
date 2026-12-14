"""原始归档 → 按「月 / 标的」分区的压缩 Parquet（幂等、可增量）：``<dataset>/year=YYYY/month=MM/<VISION_SYMBOL>.parquet``。

* K 线类（永续 / 现货成交价、标记价格、溢价指数、指数价格）：一个月度归档 = 一个分区文件；
* metrics 5 分钟：按标签 ``create_time`` 所在月分区——本月全部日度归档里标签落在本月的行，加上上月最后一个日度归档末尾的那几行（清单里列出的日度归档都已处理完才构建）；
* 分区文件比原始归档新且构建统计里有记录则跳过；``force=True`` 全部重建。缺线不补行，排序去重后如实落盘。

时间语义（全部 UTC）：``open_time`` 是 K 线开盘时间，``close_time`` 是归档里发布的收盘时间（逐值从毫秒 / 微秒归一到毫秒，
原样保留，不「修正」），``available_time = open_time + 周期`` 是这根已收盘 K 线的数据真正可用的时刻——收盘价要等到
``available_time`` 才已知，任何在 ``open_time`` 时刻的决策都只能用到 ``available_time <= open_time`` 的行。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from ..data.ingest import from_vision_symbol
from .config import DataExtConfig
from .discover import load_manifest, period_date
from .parsers import KlineStats, csv_member, parse_kline_csv, parse_metrics_csv
from .state import StateStore
from .util import write_parquet_atomic
from .vision import DATASETS, file_stem

UTC = timezone.utc
HOUR_MS = 3_600_000
PRICE_ONLY: frozenset[str] = frozenset({"um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h"})
KLINE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "open_time": pl.Datetime("ms", "UTC"), "close_time": pl.Datetime("ms", "UTC"),
    "available_time": pl.Datetime("ms", "UTC"), "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
    "volume": pl.Float64, "quote_volume": pl.Float64, "count": pl.Int64, "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64, "source": pl.String,
}
PRICE_SCHEMA: dict[str, pl.DataType] = {
    name: dtype for name, dtype in KLINE_SCHEMA.items()
    if name in ("symbol", "open_time", "close_time", "available_time", "open", "high", "low", "close", "source")
}
METRICS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "create_time": pl.Datetime("ms", "UTC"), "ts_5m": pl.Datetime("ms", "UTC"), "file_day": pl.Date,
    "row_in_file": pl.Int32, "sum_open_interest": pl.Float64, "sum_open_interest_value": pl.Float64,
    "count_toptrader_long_short_ratio": pl.Float64, "sum_toptrader_long_short_ratio": pl.Float64,
    "count_long_short_ratio": pl.Float64, "sum_taker_long_short_vol_ratio": pl.Float64,
}
STATS_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.String, "symbol": pl.String, "period": pl.String, "source": pl.String, "n_rows": pl.Int64, "n_raw_rows": pl.Int64,
    "n_header_files": pl.Int64, "n_open_time_us": pl.Int64, "n_close_time_us": pl.Int64, "n_close_time_off_hour": pl.Int64,
    "n_unsorted": pl.Int64, "n_dup_open_time": pl.Int64, "n_bad_time": pl.Int64, "n_files": pl.Int64, "incomplete": pl.Boolean,
    "built_at": pl.String,
}


def schema_of(dataset: str) -> dict[str, pl.DataType]:
    if dataset == "metrics_5m":
        return METRICS_SCHEMA
    return PRICE_SCHEMA if dataset in PRICE_ONLY else KLINE_SCHEMA


def unified_symbol(dataset: str, vision_symbol: str) -> str:
    """统一符号：永续 ``BTC/USDT:USDT``（与现有面板一致）、现货 ``BTC/USDT``。"""
    if DATASETS[dataset].market == "spot":
        return f"{vision_symbol[:-4]}/USDT"
    return from_vision_symbol(vision_symbol, "USDT") or vision_symbol


def partition_path(cfg: DataExtConfig, dataset: str, period: str, vision_symbol: str) -> Path:
    return cfg.dataset_dir(dataset) / f"year={period[:4]}" / f"month={period[5:7]}" / f"{vision_symbol}.parquet"


def _epoch(col: str) -> pl.Expr:
    return pl.from_epoch(pl.col(col), time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC"))


def kline_frame(frame: pl.DataFrame, symbol: str, *, price_only: bool, source: str = "monthly") -> pl.DataFrame:
    """解析后的 K 线行 → 分区 Schema；同一 ``open_time`` 重复时保留最后一条，按 ``open_time`` 升序。"""
    keep = ["symbol", "open_time", "close_time", "available_time", "open", "high", "low", "close"]
    keep += ["source"] if price_only else ["volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "source"]
    available = pl.from_epoch(pl.col("open_time_ms") + HOUR_MS, time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC"))
    return frame.select(
        pl.lit(symbol, dtype=pl.String).alias("symbol"), _epoch("open_time_ms").alias("open_time"), _epoch("close_time_ms").alias("close_time"),
        available.alias("available_time"),
        *[pl.col(name) for name in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume")],
        pl.col("count"), pl.lit(source, dtype=pl.String).alias("source"),
    ).select(keep).unique(subset=["open_time"], keep="last", maintain_order=True).sort("open_time")


def metrics_frame(frame: pl.DataFrame, symbol: str, file_day: str) -> pl.DataFrame:
    """解析后的 5 分钟 metrics 行 → 分区 Schema；``ts_5m`` 是 ``create_time`` 向下取整到 5 分钟的网格槽位。"""
    return frame.select(
        pl.lit(symbol, dtype=pl.String).alias("symbol"), _epoch("create_time_ms").alias("create_time"),
        _epoch("create_time_ms").dt.truncate("5m").alias("ts_5m"), pl.lit(date.fromisoformat(file_day), dtype=pl.Date).alias("file_day"),
        pl.col("row_in_file"), *[pl.col(name) for name in METRICS_SCHEMA if name.startswith(("sum_", "count_"))],
    ).sort(["create_time", "file_day", "row_in_file"])


def _kline_stats_row(dataset: str, symbol: str, period: str, stats: KlineStats, n_out: int, source: str, incomplete: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(STATS_SCHEMA)
    row.update(
        dataset=dataset, symbol=symbol, period=period, source=source, n_rows=n_out, n_raw_rows=stats.n_rows,
        n_header_files=int(stats.header), n_open_time_us=stats.n_open_time_us, n_close_time_us=stats.n_close_time_us,
        n_close_time_off_hour=stats.n_close_time_off_hour, n_unsorted=stats.n_unsorted, n_dup_open_time=stats.n_dup_open_time,
        n_bad_time=stats.n_bad_time, n_files=1, incomplete=incomplete, built_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return row


@dataclass
class BuildSummary:
    dataset: str
    n_built: int = 0
    n_skipped: int = 0
    n_failed: int = 0
    n_pending: int = 0  # 清单里有、但尚未下载完成（或所在分区还不可构建）的归档 / 分区数
    n_outside_window: int = 0  # 清单里有、但落在下载窗口 ``[start, end]`` 之外的归档（如现货 2020 年以前的月份）：不属于待办
    n_rows: int = 0
    elapsed_sec: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_failed == 0

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ok"] = self.ok
        out["failures"] = out["failures"][:50]
        return out


def stats_path(cfg: DataExtConfig, dataset: str) -> Path:
    return cfg.manifest_dir / f"{dataset}_build_stats.parquet"


def load_stats(cfg: DataExtConfig, dataset: str) -> pl.DataFrame:
    path = stats_path(cfg, dataset)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=STATS_SCHEMA)


def _merge_stats(stats: pl.DataFrame, rows: list[dict[str, Any]]) -> pl.DataFrame:
    """按 (symbol, period) 用新构建的统计覆盖旧记录。"""
    fresh = pl.DataFrame(rows, schema=STATS_SCHEMA, orient="row")
    keys = fresh.select("symbol", "period").unique()
    kept = stats.join(keys, on=["symbol", "period"], how="anti")
    return pl.concat([kept, fresh], how="vertical").sort(["symbol", "period"])


def _up_to_date(target: Path, raw: Path, key: tuple[str, str], done: set[tuple[str, str]], force: bool) -> bool:
    if force or key not in done or not target.exists():
        return False
    return target.stat().st_mtime >= raw.stat().st_mtime


def build_kline_dataset(
    cfg: DataExtConfig, dataset: str, *, log: Any = print, force: bool = False, symbols: list[str] | None = None,
    threads: int | None = None,
) -> BuildSummary:
    """K 线类数据集：清单里已下载成功的每个月度归档 → 一个分区文件。``n_pending`` 是清单里还没下载成功的归档数。"""
    t0, summary = time.perf_counter(), BuildSummary(dataset)
    price_only = dataset in PRICE_ONLY
    known = StateStore(cfg.state_path).ok_keys(dataset)
    stats = load_stats(cfg, dataset)
    done = set(zip(stats["symbol"].to_list(), stats["period"].to_list(), strict=True)) if stats.height else set()
    tasks: list[tuple[str, str, Path, Path]] = []
    for row in load_manifest(cfg, dataset).iter_rows(named=True):
        if symbols is not None and row["symbol"] not in symbols:
            continue
        record = known.get(row["key"])
        raw = cfg.raw_dir(dataset) / row["symbol"] / (file_stem(dataset, row["symbol"], row["period"]) + ".zip")
        if not cfg.start <= period_date(row["period"]) <= cfg.end:
            summary.n_outside_window += 1
            continue
        if not record or record["status"] != "ok" or not raw.exists():
            summary.n_pending += 1
            continue
        target = partition_path(cfg, dataset, row["period"], row["symbol"])
        if _up_to_date(target, raw, (row["symbol"], row["period"]), done, force):
            summary.n_skipped += 1
        else:
            tasks.append((row["symbol"], row["period"], raw, target))

    def build_one(task: tuple[str, str, Path, Path]) -> dict[str, Any]:
        symbol, period, raw, target = task
        frame, parsed = parse_kline_csv(csv_member(raw.read_bytes()))
        out = kline_frame(frame, unified_symbol(dataset, symbol), price_only=price_only)
        write_parquet_atomic(out, target)
        return _kline_stats_row(dataset, symbol, period, parsed, out.height, "monthly")

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=threads or cfg.cpu_threads) as pool:
        for task, future in zip(tasks, [pool.submit(build_one, task) for task in tasks], strict=True):
            try:
                rows.append(future.result())
            except Exception as e:  # 单个归档解析 / 写盘失败不中断整体
                summary.n_failed += 1
                summary.failures.append((f"{task[0]} {task[1]}", f"{type(e).__name__}: {e}"[:200]))
    summary.n_built, summary.n_rows = len(rows), sum(int(row["n_rows"]) for row in rows)
    if rows:
        write_parquet_atomic(_merge_stats(stats, rows), stats_path(cfg, dataset))
    summary.elapsed_sec = time.perf_counter() - t0
    log(f"[build] {dataset}：新建分区 {summary.n_built:,}、已是最新 {summary.n_skipped:,}、待下载 {summary.n_pending:,}、"
        f"窗口外 {summary.n_outside_window:,}、失败 {summary.n_failed}、写入 {summary.n_rows:,} 行，用时 {summary.elapsed_sec:.0f}s")
    return summary


def _previous_month(month: str) -> str:
    year, number = int(month[:4]), int(month[5:7])
    return f"{year - 1}-12" if number == 1 else f"{year}-{number - 1:02d}"


def _month_bounds(month: str) -> tuple[datetime, datetime]:
    year, number = int(month[:4]), int(month[5:7])
    return datetime(year, number, 1, tzinfo=UTC), datetime(year + number // 12, number % 12 + 1, 1, tzinfo=UTC)


def build_metrics_dataset(
    cfg: DataExtConfig, *, log: Any = print, force: bool = False, symbols: list[str] | None = None, threads: int | None = None,
) -> BuildSummary:
    """metrics 5 分钟：``create_time`` 落在同一个月的行 → 一个分区文件（按标签所在月分区，不按归档文件所在月）。

    少数合约的日度归档从 ``00:05`` 记到次日 ``00:00``（标签记的是区间结束），月末那一天的最后一行标签是下月 1 日 00:00。读取入口
    按标签的年月挑分区，这一行如果留在上个月分区的文件里就会被漏掉——每月 1 日 00:00 那一个小时少一个样本，和按同一规则从全部原始
    归档算出来的现有面板对不上。所以本月分区 = 本月全部日度归档里标签落在本月的行 + 上月最后一个日度归档里标签落在本月的行；
    标签落在更后面的月、而那个月还没有已处理归档的行（窗口末端）先不写，那个月的归档处理后会带上。

    清单里列出的日度归档全部「已处理」后才构建：下载失败（可重试）的分区等着，不带着缺口落盘；只有确定缺失（桶里列得出、取不到）
    的分区照样构建，但在统计里标 ``incomplete``。``n_pending`` 是因此还不能构建的 (标的, 月) 分区数。不去重、不聚合：同一
    ``create_time`` 的重复行带着各自的 ``file_day`` / ``row_in_file`` 原样保留，去重规则放在读取层。
    """
    t0, summary, dataset = time.perf_counter(), BuildSummary("metrics_5m"), "metrics_5m"
    manifest = load_manifest(cfg, dataset).with_columns(month=pl.col("period").str.slice(0, 7))
    if symbols is not None:
        manifest = manifest.filter(pl.col("symbol").is_in(symbols))
    known, raw_root = StateStore(cfg.state_path).ok_keys(dataset), cfg.raw_dir(dataset)
    stats = load_stats(cfg, dataset)
    done = set(zip(stats["symbol"].to_list(), stats["period"].to_list(), strict=True)) if stats.height else set()
    # 每个 (标的, 月) 在清单里的最后一个日度归档：它的末尾可能带着下月 1 日 00:00 的行，是下一个月分区的另一路输入
    last_of_month = {(symbol, month): max(part["key"].to_list()) for (symbol, month), part in manifest.group_by(["symbol", "month"], maintain_order=True)}
    tasks: list[tuple[str, str, list[Path], Path | None, Path, bool]] = []
    for (symbol, month), part in manifest.group_by(["symbol", "month"], maintain_order=True):
        keys = part["key"].to_list()
        records = [known.get(key) for key in keys]
        statuses = [record["status"] if record else None for record in records]
        paths = [raw_root / symbol / key.rsplit("/", 1)[-1] for key, status in zip(keys, statuses, strict=True) if status == "ok"]
        if None in statuses or "failed" in statuses or not paths or any(not path.exists() for path in paths):
            summary.n_pending += 1  # 还没处理到 / 下载失败（等重试）/ 状态是 ok 但原始文件已不在磁盘上：都不构建
            continue
        tail = last_of_month.get((symbol, _previous_month(month)))
        tail_status = (known.get(tail) or {}).get("status") if tail else None
        tail_path = raw_root / symbol / tail.rsplit("/", 1)[-1] if tail_status == "ok" else None
        if tail and (tail_status not in ("ok", "missing") or (tail_path and not tail_path.exists())):
            summary.n_pending += 1  # 上月最后一个归档还没处理到：本月 1 日 00:00 的行会缺，同样等重试
            continue
        target = partition_path(cfg, dataset, f"{month}-01", symbol)
        newest = max(path.stat().st_mtime for path in [*paths, *([tail_path] if tail_path else [])])
        if (symbol, month) in done and not force and target.exists() and target.stat().st_mtime >= newest:
            summary.n_skipped += 1
            continue
        tasks.append((symbol, month, paths, tail_path, target, any(record["status"] != "ok" for record in records) or tail_status == "missing"))

    def build_one(task: tuple[str, str, list[Path], Path | None, Path, bool]) -> dict[str, Any]:
        symbol, month, paths, tail_path, target, incomplete = task
        lo, hi = _month_bounds(month)
        in_month = pl.col("create_time").is_between(lo, hi, closed="left")
        frames, n_raw, n_bad, n_files = [], 0, 0, 0
        if tail_path is not None:  # 上月最后一个归档只留标签落在本月的行；其余行属于上月的分区，那里已经算过
            tail_frame, _ = parse_metrics_csv(csv_member(tail_path.read_bytes()))
            tail_frame = metrics_frame(tail_frame, unified_symbol(dataset, symbol), tail_path.name[-14:-4]).filter(in_month)
            if tail_frame.height:
                frames.append(tail_frame)
                n_raw, n_files = tail_frame.height, 1
        for path in sorted(paths):
            frame, parsed = parse_metrics_csv(csv_member(path.read_bytes()))
            frame = metrics_frame(frame, unified_symbol(dataset, symbol), path.name[-14:-4]).filter(in_month)
            frames.append(frame)
            n_raw, n_bad, n_files = n_raw + frame.height, n_bad + parsed.n_bad_time, n_files + 1
        row: dict[str, Any] = dict.fromkeys(STATS_SCHEMA)
        row.update(dataset=dataset, symbol=symbol, period=month, source="daily", built_at=datetime.now(UTC).isoformat(timespec="seconds"))
        if not frames:  # 这个月列出的归档里没有一行落在这个月（空文件）：不写分区，过时的旧文件一并清掉
            target.unlink(missing_ok=True)
            return row
        out = pl.concat(frames, how="vertical").sort(["create_time", "file_day", "row_in_file"])
        write_parquet_atomic(out, target)
        row.update(
            n_rows=out.height, n_raw_rows=n_raw, n_dup_open_time=out.height - out["create_time"].n_unique(), n_bad_time=n_bad,
            n_files=n_files, incomplete=incomplete,
        )
        return row

    rows: list[dict[str, Any]] = []
    # 一个分区要逐个解析约 30 个日度 zip（外加上月最后一个）：解压（zlib）与 CSV 解析（Rust）都不持有 GIL，按 ``cpu_threads`` 并发构建
    with ThreadPoolExecutor(max_workers=threads or cfg.cpu_threads) as pool:
        for task, future in zip(tasks, [pool.submit(build_one, task) for task in tasks], strict=True):
            try:
                rows.append(future.result())
            except Exception as e:  # 单个分区的解析 / 写盘失败不中断整体
                summary.n_failed += 1
                summary.failures.append((f"{task[0]} {task[1]}", f"{type(e).__name__}: {e}"[:200]))
    summary.n_built, summary.n_rows = len(rows), sum(int(row["n_rows"]) for row in rows)
    if rows:
        write_parquet_atomic(_merge_stats(stats, rows), stats_path(cfg, dataset))
    summary.elapsed_sec = time.perf_counter() - t0
    log(f"[build] {dataset}：新建分区 {summary.n_built:,}、已是最新 {summary.n_skipped:,}、待下载分区 {summary.n_pending:,}、"
        f"失败 {summary.n_failed}、写入 {summary.n_rows:,} 行，用时 {summary.elapsed_sec:.0f}s")
    return summary
