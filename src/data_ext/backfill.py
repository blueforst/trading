"""归档空洞的 REST 定点回补。

Binance 的静态归档并不完整（例如溢价指数 2026-06-29 整天没有任何标的的行、2021-07 有两段全市场空洞），而 REST 公开接口在同一时段
有数据。这里按质检得到的逐标的缺口表，逐段向 REST 取回缺失的小时，**单独落盘并标注来源** ``rest_backfill``：

* 缺口 = 某标的首末 K 线之间缺 ≥ 1 小时的每一段（``_manifest/quality/<dataset>_gaps.parquet``）；
* 每段一次请求（超过单页上限就向前翻页），请求范围两端各多带一根归档里已有的相邻 K 线，用来核对 REST 与归档在同一根上是否一致；
* 只收下严格落在缺口之内 ``(gap_after, resume_time)`` 的行；缺口之外的一律丢弃，**绝不覆盖归档**；
* 回补行写成 ``<dataset>/rest_backfill.parquet``；读取入口默认把它们并进来，不想要可以关掉（``include_backfill=False``）。
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from .build import PRICE_ONLY, HOUR_MS, KLINE_SCHEMA, kline_frame, partition_path, schema_of, unified_symbol
from .config import DataExtConfig
from .discover import load_registry
from .http import HttpError, HttpClient
from .parsers import CLOSE_TIME_OFF_HOUR
from .quality import QC_DIR
from .rest import REST_SOURCE, TAIL_ENDPOINTS, epoch_ms, rest_rows_to_frame, unavailable_code
from .util import write_json_atomic, write_parquet_atomic
from .vision import DATASETS

UTC = timezone.utc
BACKFILL_SOURCE = "rest_backfill"
BACKFILL_FILE = "rest_backfill.parquet"


def ms(name: str) -> pl.Expr:
    """带时区的毫秒时间戳列 → 毫秒纪元（整数）。"""
    return pl.col(name).dt.replace_time_zone(None).cast(pl.Int64)

PLAN_SCHEMA: dict[str, pl.DataType] = {
    "vision_symbol": pl.String, "gap_after": pl.Datetime("ms", "UTC"), "resume_time": pl.Datetime("ms", "UTC"), "missing_hours": pl.Int64,
}
EDGE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume")


@dataclass
class BackfillSummary:
    dataset: str
    plan_fingerprint: str = ""
    n_gaps: int = 0  # 缺口段数
    n_missing_hours: int = 0  # 归档里缺的小时数
    n_rows_backfilled: int = 0  # REST 取回并落盘的小时数
    n_gaps_filled: int = 0  # 被完全补齐的缺口段
    n_gaps_partial: int = 0  # 只补到一部分的缺口段
    n_gaps_empty: int = 0  # REST 在这段里也没有数据的缺口段（停牌、交易所故障等）
    n_unavailable: int = 0  # REST 已不认这个标的（已下架）的缺口段
    n_failures: int = 0
    n_discarded_outside: int = 0  # REST 在缺口之外多返回的行（一律丢弃）
    n_discarded_in_archive: int = 0  # 回补行里与归档分区同一 ``(标的, open_time)`` 已有行的（缺口表过期才会出现；丢弃后读取时才没有重复行）
    boundary: dict[str, int] = field(default_factory=dict)  # 缺口两端相邻 K 线上 REST 与归档的一致性核对
    rows: dict[str, int] = field(default_factory=dict)  # 落盘的回补行的行级核对（见 ``backfill_rows_quality``）
    snapshot_dir: str | None = None
    elapsed_sec: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_failures == 0

    @property
    def remaining_hours(self) -> int:
        return self.n_missing_hours - self.n_rows_backfilled

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(ok=self.ok, remaining_hours=self.remaining_hours, failures=out["failures"][:50])
        return out


def backfill_path(root: Path, dataset: str) -> Path:
    """回补行文件：``<root>/binance/<dataset>/rest_backfill.parquet``（``root`` 是 ``data_ext/``）。"""
    return root / "binance" / dataset / BACKFILL_FILE


def plan_backfill(cfg: DataExtConfig, dataset: str) -> pl.DataFrame:
    """质检缺口表 → 回补计划 ``(归档目录名, gap_after, resume_time, missing_hours)``；没有缺口表时是空表。"""
    path = cfg.manifest_dir / QC_DIR / f"{dataset}_gaps.parquet"
    if not path.exists():
        return pl.DataFrame(schema=PLAN_SCHEMA)
    registry = load_registry(cfg).filter(pl.col("market") == DATASETS[dataset].market)
    plan = pl.read_parquet(path).join(
        registry.select(pl.col("symbol").alias("_unified"), pl.col("vision_symbol")), left_on="symbol", right_on="_unified", how="left",
    )
    if plan["vision_symbol"].null_count():
        raise RuntimeError(f"{dataset}：缺口表里有注册表之外的标的 {plan.filter(pl.col('vision_symbol').is_null())['symbol'].unique().to_list()[:5]}")
    return plan.select("vision_symbol", "gap_after", "resume_time", "missing_hours").sort(["vision_symbol", "gap_after"])


def fingerprint(plan: pl.DataFrame) -> str:
    digest = hashlib.sha256()
    for symbol, gap_after, resume, _ in plan.iter_rows():
        digest.update(f"{symbol}|{epoch_ms(gap_after)}|{epoch_ms(resume)}\n".encode())
    return digest.hexdigest()[:16]


def _fetch_gap(client: HttpClient, dataset: str, row: tuple[Any, ...]) -> tuple[str, int, list[list[Any]] | None, str | None]:
    base, path, limit, param = TAIL_ENDPOINTS[dataset]
    symbol = str(row[0])
    start_ms, end_ms, cursor, rows = epoch_ms(row[1]), epoch_ms(row[2]), epoch_ms(row[1]), []
    try:
        for _ in range(64):  # 64 页 × 单页上限远大于任何一段缺口，只用来防御接口不推进时死循环
            page = client.get_json(
                f"{base}{path}?{param}={symbol}&interval=1h&startTime={cursor}&endTime={end_ms}&limit={limit}", source=REST_SOURCE
            )
            if not isinstance(page, list) or not page:
                break
            rows.extend(page)
            last = int(page[-1][0])
            if len(page) < limit or last >= end_ms or last + 1 <= cursor:
                break
            cursor = last + 1
    except HttpError as e:
        return symbol, start_ms, None, f"HTTP {e.status} code={e.error_code}"
    return symbol, start_ms, rows, None


def boundary_check(cfg: DataExtConfig, dataset: str, edges: pl.DataFrame) -> dict[str, int]:
    """缺口两端相邻的 K 线：归档与 REST 是否逐列一致（只读归档分区；只比该数据集与两边都有的列）。"""
    compared = equal = 0
    names = [name for name in EDGE_COLUMNS if name in schema_of(dataset)]
    if edges.height:
        by_month = edges.with_columns(pl.from_epoch(pl.col("open_time_ms"), time_unit="ms").dt.strftime("%Y-%m").alias("month"))
        for (symbol, month), part in by_month.group_by(["vision_symbol", "month"], maintain_order=True):
            path = partition_path(cfg, dataset, str(month), str(symbol))
            if not path.exists():
                continue  # 边界那根在 REST 尾部分区里（两边本来就是同一个来源）
            archive = pl.read_parquet(path).select(
                pl.col("open_time").dt.replace_time_zone(None).cast(pl.Int64).alias("open_time_ms"), *names
            )
            both = part.select("open_time_ms", *names).join(archive, on="open_time_ms", how="inner", suffix="_archive")
            if both.height == 0:
                continue
            same = pl.all_horizontal(
                [(pl.col(name) == pl.col(f"{name}_archive")) | (pl.col(name).is_null() & pl.col(f"{name}_archive").is_null()) for name in names]
            )
            compared += both.height
            equal += int(both.select(same.sum()).item())
    return {"n_boundary_rows": edges.height, "n_compared": compared, "n_equal": equal, "n_unequal": compared - equal}


def backfill_rows_quality(frame: pl.DataFrame, dataset: str) -> dict[str, int]:
    """落盘的回补行的行级核对（与归档分区的质检同一套口径）：整点网格、``close_time`` 边界、OHLC 合法性（空价格也算不合法）、重复键。"""
    zero = {"n_rows": 0, "n_off_hour": 0, "n_close_time_off_hour": 0, "n_ohlc_invalid": 0, "n_dup_keys": 0}
    if frame.height == 0:
        return zero
    positive = dataset != "um_premium_index_1h"  # 溢价指数可正可负，不要求价格为正
    bad_ohlc = (pl.col("high") < pl.max_horizontal("open", "close")) | (pl.col("low") > pl.min_horizontal("open", "close"))
    bad_ohlc = bad_ohlc | (pl.col("low") <= 0) if positive else bad_ohlc
    bad_ohlc = bad_ohlc | pl.any_horizontal(pl.col(name).is_null() for name in ("open", "high", "low", "close"))
    off_hour, close_off, ohlc = frame.select(
        ms("open_time").alias("open_time_ms"), ms("close_time").alias("close_time_ms"), bad_ohlc.fill_null(True).alias("ohlc"),
    ).select(((pl.col("open_time_ms") % HOUR_MS) != 0).sum(), CLOSE_TIME_OFF_HOUR.sum(), pl.col("ohlc").sum()).row(0)
    return {
        "n_rows": frame.height, "n_off_hour": int(off_hour), "n_close_time_off_hour": int(close_off), "n_ohlc_invalid": int(ohlc),
        "n_dup_keys": frame.filter(pl.struct(["symbol", "open_time"]).is_duplicated()).height,
    }


def fetch_backfill(
    cfg: DataExtConfig, client: HttpClient, dataset: str, plan: pl.DataFrame, *, log: Any = print, as_of: datetime | None = None,
) -> tuple[BackfillSummary, pl.DataFrame]:
    """按计划向 REST 逐段取回缺口里的 K 线，原始响应落盘为 ``raw/rest_backfill/<UTC 时间戳>/<SYMBOL>.json``，回补行写成单独的 Parquet。"""
    t0 = time.perf_counter()
    summary = BackfillSummary(dataset, plan_fingerprint=fingerprint(plan), n_gaps=plan.height, n_missing_hours=int(plan["missing_hours"].sum()))
    stamp = (as_of or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    out_dir = cfg.raw_dir(dataset) / "rest_backfill" / stamp
    client.gate(REST_SOURCE, rate_per_sec=cfg.rest_rate_per_sec)
    price_only = dataset in PRICE_ONLY
    raw_by_symbol: dict[str, dict[str, list[list[Any]]]] = defaultdict(dict)
    inside_parts, edge_parts = [], []
    archive_opens: dict[tuple[str, str], pl.Series | None] = {}  # (归档目录名, 月份) → 该分区已有的 open_time（毫秒）

    def in_archive(vision_symbol: str, month: str) -> pl.Series | None:
        if (vision_symbol, month) not in archive_opens:
            path = partition_path(cfg, dataset, month, vision_symbol)
            archive_opens[(vision_symbol, month)] = (
                pl.read_parquet(path, columns=["open_time"])["open_time"].dt.replace_time_zone(None).cast(pl.Int64) if path.exists() else None
            )
        return archive_opens[(vision_symbol, month)]

    def absorb(vision_symbol: str, gap_after_ms: int, resume_ms: int, missing: int, rows: list[list[Any]]) -> None:
        if not rows:  # REST 在这一段里什么都没有（停牌、故障、合约尚未上线）
            summary.n_gaps_empty += 1
            return
        frame = rest_rows_to_frame(rows)
        start, end = pl.col("open_time_ms") > gap_after_ms, pl.col("open_time_ms") < resume_ms
        summary.n_discarded_outside += int(frame.select((~(start | end) & ~pl.col("open_time_ms").is_in([gap_after_ms, resume_ms])).sum()).item())
        inside = frame.filter(start & end)
        edges = frame.filter(pl.col("open_time_ms").is_in([gap_after_ms, resume_ms]))
        # 「绝不覆盖归档」由这里兜底：缺口表相对分区已经过期时，同一 (标的, open_time) 可能两边都有——以归档为准，回补行丢弃
        parts = []
        for (month,), part in inside.group_by(pl.from_epoch(pl.col("open_time_ms"), time_unit="ms").dt.strftime("%Y-%m"), maintain_order=True):
            opens = in_archive(vision_symbol, month)
            parts.append(part.filter(~pl.col("open_time_ms").is_in(opens.implode())) if opens is not None else part)
        kept = pl.concat(parts, how="vertical") if parts else inside
        summary.n_discarded_in_archive += inside.height - kept.height
        inside = kept
        if inside.height:
            inside_parts.append(kline_frame(inside, unified_symbol(dataset, vision_symbol), price_only=price_only, source=BACKFILL_SOURCE))
        if edges.height:
            edge_parts.append(edges.with_columns(pl.lit(vision_symbol, dtype=pl.String).alias("vision_symbol")))
        if inside.height >= missing:
            summary.n_gaps_filled += 1
        elif inside.height:
            summary.n_gaps_partial += 1
        else:
            summary.n_gaps_empty += 1
        summary.n_rows_backfilled += inside.height

    rows = list(plan.iter_rows())
    with ThreadPoolExecutor(max_workers=client.gate(REST_SOURCE).workers) as pool:
        for row, (symbol, gap_after_ms, page, error) in zip(rows, pool.map(lambda task: _fetch_gap(client, dataset, task), rows), strict=True):
            missing, resume_ms = int(row[3]), epoch_ms(row[2])
            if page is None:
                if unavailable_code(error):
                    summary.n_unavailable += 1
                else:
                    summary.n_failures += 1
                    summary.failures.append((f"{symbol} {row[1]:%Y-%m-%d %H:%M}", error or ""))
                continue
            raw_by_symbol[symbol][str(gap_after_ms)] = page
            absorb(symbol, gap_after_ms, resume_ms, missing, page)
    for symbol, gaps in raw_by_symbol.items():
        write_json_atomic(gaps, out_dir / f"{symbol}.json")
    frame = pl.concat(inside_parts, how="vertical").sort(["symbol", "open_time"]) if inside_parts else pl.DataFrame(schema=KLINE_SCHEMA)
    summary.rows = backfill_rows_quality(frame, dataset)
    if summary.rows["n_dup_keys"]:  # 回补文件与归档分区是读取时直接并起来的：重复键会让读取结果出重复行
        raise RuntimeError(f"{dataset}：回补行里有 {summary.rows['n_dup_keys']} 个重复的 (标的, open_time)")
    if inside_parts:
        write_parquet_atomic(frame, backfill_path(cfg.root, dataset))
    summary.boundary = boundary_check(cfg, dataset, pl.concat(edge_parts, how="vertical") if edge_parts else pl.DataFrame())
    summary.snapshot_dir = str(out_dir) if raw_by_symbol else None
    summary.elapsed_sec = time.perf_counter() - t0
    log(f"[backfill] {dataset}：{summary.n_gaps:,} 段缺口共 {summary.n_missing_hours:,} 小时，REST 取回 {summary.n_rows_backfilled:,} 小时"
        f"（补齐 {summary.n_gaps_filled:,} 段、部分补到 {summary.n_gaps_partial:,} 段、REST 也无数据 {summary.n_gaps_empty:,} 段、已下架取不到 "
        f"{summary.n_unavailable:,} 段、失败 {summary.n_failures}），仍缺 {summary.remaining_hours:,} 小时；缺口两端一致性 "
        f"{summary.boundary.get('n_equal', 0):,} / {summary.boundary.get('n_compared', 0):,}；回补行核对 {summary.rows.get('n_rows', 0):,} 行里"
        f"非整点 {summary.rows.get('n_off_hour', 0)}、close_time 不在整点边界 {summary.rows.get('n_close_time_off_hour', 0)}、"
        f"OHLC 不合法 {summary.rows.get('n_ohlc_invalid', 0)}，与归档重叠而丢弃 {summary.n_discarded_in_archive}，用时 {summary.elapsed_sec:.0f}s")
    return summary, frame


def backfill_dataset(cfg: DataExtConfig, client: HttpClient, dataset: str, *, log: Any = print, force: bool = False) -> BackfillSummary:
    """一个数据集的回补（幂等：缺口计划的指纹没变且回补文件已在时直接返回上次的结果）。"""
    plan = plan_backfill(cfg, dataset)
    path = cfg.manifest_dir / f"{dataset}_backfill_summary.json"
    mark = fingerprint(plan)
    if not force and plan.height == 0:
        return BackfillSummary(dataset, plan_fingerprint=mark)
    if not force and backfill_path(cfg.root, dataset).exists() and path.exists():
        import json

        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("plan_fingerprint") == mark:
            summary = BackfillSummary(**{key: value for key, value in previous.items() if key not in ("ok", "remaining_hours")})
            summary.rows = backfill_rows_quality(pl.read_parquet(backfill_path(cfg.root, dataset)), dataset)  # 核对的是磁盘上这份回补行
            log(f"[backfill] {dataset}：缺口计划未变，沿用已落盘的回补（{summary.n_rows_backfilled:,} 小时）")
            return summary
    summary, _ = fetch_backfill(cfg, client, dataset, plan, log=log)
    write_json_atomic(summary.as_dict(), cfg.manifest_dir / f"{dataset}_backfill_summary.json")
    return summary
