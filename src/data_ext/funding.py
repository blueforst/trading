"""原始资金费率结算表：月度归档 → 单文件 Parquet，并用相邻 ``calc_time`` 差值反推各合约的历史实际结算周期。

数据来源与列
------------
* 归档 ``fundingRate``：``calc_time``（毫秒级实际结算时间，抖动原样保留）、``last_funding_rate``（实际结算费率）、
  ``funding_interval_hours``（归档公布的结算周期）。
* REST ``/fapi/v1/fundingRate``：同一批结算记录另带 ``markPrice``（结算时的标记价格，早期记录为空）与 ``rateType``；与归档按
  ``(symbol, calc_time)`` 对齐后用于 (a) 交叉核对费率、(b) 补 ``mark_price_rest``、(c) 补归档还没发布的当月尾部。
  两边对不上的地方如实记成 ``rest_match``，不做取舍。
* ``/fapi/v1/fundingInfo`` 只是**当前**规则快照；历史上的费率上下限变更在免费渠道不可获得。

结算周期反推（不假设 8 小时）
------------------------------
对每个合约按 ``calc_time`` 排序，相邻差值四舍五入到整小时（容差 5 分钟）：落在 {1, 2, 4, 8} 之外的记异常。连续 ≥ 3 个相同的
差值才算一段「确认周期」——单个孤立的差值（例如 4 小时合约漏掉一次结算出现的 8 小时缺口）只记 ``transient``，不算周期变化。
确认周期相邻两段不同即一次周期变化，落 ``funding_intervals.parquet``；逐条异常落 ``funding_anomalies.parquet``。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import timezone
from pathlib import Path
from typing import Any

import polars as pl

from .config import DataExtConfig
from .discover import load_manifest
from .parsers import csv_member, parse_funding_csv
from .state import StateStore
from .util import write_parquet_atomic

UTC = timezone.utc
KNOWN_INTERVALS_H: tuple[int, ...] = (1, 2, 4, 8)
TOLERANCE_MS = 5 * 60_000  # 相邻差值离整小时超过 5 分钟就不算规则结算
OFF_GRID_MS = 2_000  # calc_time 离整点超过 2 秒记 off_grid
MIN_RUN = 3  # 连续多少个相同差值才确认一段周期
HOUR_MS = 3_600_000
DATASET = "um_funding_rate"
EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "calc_time": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64,
    "funding_interval_hours_published": pl.Float64, "source": pl.String, "mark_price_rest": pl.Float64,
    "rest_rate": pl.Float64, "rest_match": pl.Boolean, "rate_type": pl.String, "prev_gap_ms": pl.Int64,
    "interval_inferred_h": pl.Int64, "interval_segment_h": pl.Int64, "anomalies": pl.String,
}
ANOMALIES_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "calc_time": pl.Datetime("ms", "UTC"), "type": pl.String, "detail": pl.String,
}
INTERVALS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "interval_h": pl.Int64, "first_calc_time": pl.Datetime("ms", "UTC"),
    "last_calc_time": pl.Datetime("ms", "UTC"), "n_gaps": pl.Int64,
}


@dataclass
class FundingBuildSummary:
    n_events: int = 0
    n_symbols: int = 0
    n_from_archive: int = 0
    n_rest_only: int = 0
    n_rest_compared: int = 0
    n_rest_matched: int = 0
    n_mark_price_rest: int = 0
    n_intervals: int = 0
    n_interval_changes: int = 0
    anomalies: dict[str, int] = field(default_factory=dict)
    first_mark_price: str | None = None
    last_mark_price: str | None = None
    elapsed_sec: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)  # 单个归档 / 快照读取失败，不中断整体

    @property
    def ok(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ok"] = self.ok
        out["failures"] = out["failures"][:50]
        return out


def output_path(cfg: DataExtConfig, name: str = "funding_rate") -> Path:
    return cfg.dataset_dir(DATASET) / f"{name}.parquet"


def _unified(symbol: str) -> str:
    from ..data.ingest import from_vision_symbol

    return from_vision_symbol(symbol, "USDT") or symbol


def load_archive_events(cfg: DataExtConfig, manifest: pl.DataFrame | None = None) -> pl.DataFrame:
    """清单里已下载成功的月度归档 → ``(symbol, calc_time_ms, funding_rate, funding_interval_hours)``（按键去重、升序）。"""
    manifest = manifest if manifest is not None else load_manifest(cfg, DATASET)
    known, raw_root = StateStore(cfg.state_path).ok_keys(DATASET), cfg.raw_dir(DATASET)
    jobs = [
        (row["symbol"], raw_root / row["symbol"] / row["key"].rsplit("/", 1)[-1]) for row in manifest.iter_rows(named=True)
        if (known.get(row["key"]) or {}).get("status") == "ok"
    ]

    def read(job: tuple[str, Path]) -> pl.DataFrame:
        frame, _ = parse_funding_csv(csv_member(job[1].read_bytes()))
        return frame.with_columns(pl.lit(_unified(job[0]), dtype=pl.String).alias("symbol"))

    with ThreadPoolExecutor(max_workers=cfg.cpu_threads) as pool:
        parts = list(pool.map(read, jobs))
    frame = pl.concat(parts, how="vertical")
    return frame.unique(subset=["symbol", "calc_time_ms"], keep="last", maintain_order=True).sort(["symbol", "calc_time_ms"])
def _number(value: Any) -> float | None:
    try:
        return None if value in ("", None) else float(value)  # type: ignore[comparison-overlap]
    except (TypeError, ValueError):
        return None


def rest_events_to_frame(rows: list[dict[str, Any]], vision_symbol: str) -> pl.DataFrame:
    """REST ``fundingRate`` 条目 → ``(symbol, calc_time_ms, rest_rate, mark_price_rest, rate_type)``；空字符串记 ``null``。"""
    schema = {"symbol": pl.String, "calc_time_ms": pl.Int64, "rest_rate": pl.Float64, "mark_price_rest": pl.Float64, "rate_type": pl.String}
    return pl.DataFrame({
        "symbol": [_unified(vision_symbol)] * len(rows), "calc_time_ms": [int(row["fundingTime"]) for row in rows],
        "rest_rate": [_number(row.get("fundingRate")) for row in rows],
        "mark_price_rest": [_number(row.get("markPrice")) for row in rows],
        "rate_type": [row.get("rateType") for row in rows],
    }, schema=schema)


def load_rest_events(cfg: DataExtConfig) -> pl.DataFrame | None:
    """最新 REST 资金费率快照 → 与归档同键的事件表（没有快照时为 ``None``）。"""
    from .rest import SNAPSHOT_META, latest_snapshot

    snapshot = latest_snapshot(cfg, DATASET)
    if snapshot is None:
        return None
    parts = []
    for path in sorted(snapshot[0].glob("*.json")):
        if path.name == SNAPSHOT_META:
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if rows:
            parts.append(rest_events_to_frame(rows, path.stem))
    return pl.concat(parts, how="vertical") if parts else None


def combine_events(archive: pl.DataFrame, rest: pl.DataFrame | None) -> pl.DataFrame:
    """归档与 REST 按 ``(symbol, calc_time)`` 全外连接：费率取归档（REST 独有的当月尾部取 REST），两边都有时记核对结果。"""
    base = archive.select("symbol", "calc_time_ms", "funding_rate", pl.col("funding_interval_hours").alias("funding_interval_hours_published"))
    if rest is None:
        return base.with_columns(
            pl.lit("monthly", dtype=pl.String).alias("source"), pl.lit(None, dtype=pl.Float64).alias("mark_price_rest"),
            pl.lit(None, dtype=pl.Float64).alias("rest_rate"), pl.lit(None, dtype=pl.Boolean).alias("rest_match"),
            pl.lit(None, dtype=pl.String).alias("rate_type"),
        )
    joined = base.join(rest, on=["symbol", "calc_time_ms"], how="full", coalesce=True)
    both = pl.col("rest_rate").is_not_null() & pl.col("source").is_in(["monthly", "monthly+rest"])
    return (
        joined.select(
            "symbol", "calc_time_ms", pl.coalesce("funding_rate", "rest_rate").alias("funding_rate"),
            "funding_interval_hours_published",
            pl.when(pl.col("funding_rate").is_not_null() & pl.col("rest_rate").is_not_null()).then(pl.lit("monthly+rest"))
            .when(pl.col("funding_rate").is_not_null()).then(pl.lit("monthly")).otherwise(pl.lit("rest")).alias("source"),
            "mark_price_rest", "rest_rate", "rate_type",
        )
        .with_columns(pl.when(both).then((pl.col("rest_rate") - pl.col("funding_rate")).abs() <= 1e-12).alias("rest_match"))
        .sort(["symbol", "calc_time_ms"])
    )


def analyze_intervals(
    events: pl.DataFrame, *, min_run: int = MIN_RUN,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """按合约反推结算周期。返回 ``(带间隔与异常标注的事件表, 确认周期段, 周期变化, 逐条异常)``。

    * ``interval_inferred_h``：这一条与上一条的差值四舍五入到整小时（容差内且属于 {1, 2, 4, 8}），否则 ``null``；
    * ``interval_segment_h``：所在「确认段」的周期（连续 ≥ ``min_run`` 个相同差值），孤立差值与开头的不足段为 ``null``；
    * 异常类型：``off_grid``（结算时间离整点 > 2 秒）、``irregular_gap``（差值离整小时 > 5 分钟）、``missed_settlements``
      （孤立的差值是此前确认周期的整数倍 ≥ 2：中间漏了结算）、``unknown_interval``（孤立的整小时差值但不在 {1, 2, 4, 8}）、
      ``transient``（孤立的有效差值，且不是此前周期的整数倍）、``published_mismatch``（归档公布的周期与差值对不上）。
    """
    ts, sym = pl.col("calc_time_ms"), pl.col("symbol")
    gap = ts.diff().over(sym)  # 与上一条结算的差值（毫秒）
    # 全程整数运算：浮点除法会得到 7.999999999999999 这种值，精确比较（例如「是此前周期的 2 倍」）会悄悄失效
    rounded = ((gap + HOUR_MS // 2) // HOUR_MS).cast(pl.Int64)  # 四舍五入到整小时
    in_tolerance = ((gap - rounded * HOUR_MS).abs() <= TOLERANCE_MS).fill_null(False)
    known = rounded.is_in(list(KNOWN_INTERVALS_H)).fill_null(False)
    regime_prev = pl.col("_regime").shift(1).over(sym)
    df = (
        events.sort(["symbol", "calc_time_ms"])
        .with_columns(gap.alias("prev_gap_ms"), rounded.alias("_rounded_h"), (gap / HOUR_MS).alias("_hours"), _prev_ts=ts.shift(1).over(sym))
        .with_columns(pl.when(in_tolerance & known).then(rounded).alias("interval_inferred_h"))
        .with_columns(_key=pl.col("interval_inferred_h").fill_null(-1))
        .with_columns(_run=(pl.col("_key") != pl.col("_key").shift(1)).fill_null(True).cum_sum().over(sym))
        .with_columns(_run_len=pl.len().over([sym, "_run"]))
        .with_columns(_confirmed=pl.col("interval_inferred_h").is_not_null() & (pl.col("_run_len") >= min_run))
        .with_columns(_regime=pl.when(pl.col("_confirmed")).then(pl.col("interval_inferred_h")).forward_fill().over(sym))
        .with_columns(_regime_ms=regime_prev * HOUR_MS, _multiple=(gap / (regime_prev * HOUR_MS)).round(0))
    )
    df = df.with_columns(
        interval_segment_h=pl.when(pl.col("_confirmed")).then(pl.col("interval_inferred_h")),
        _off_grid=(ts % HOUR_MS > OFF_GRID_MS).fill_null(False) & (ts % HOUR_MS < HOUR_MS - OFF_GRID_MS).fill_null(False),
        _irregular=gap.is_not_null() & ~in_tolerance,
        _isolated=gap.is_not_null() & in_tolerance & ~pl.col("_confirmed"),  # 没有被确认为一段的规则差值（孤立的）
        _published_mismatch=pl.col("funding_interval_hours_published").is_not_null() & in_tolerance & known
        & (pl.col("funding_interval_hours_published").round(0) != pl.col("_rounded_h")),
    )
    df = df.with_columns(
        # 孤立差值是此前确认周期的整数倍（≥ 2）→ 中间漏了结算；持续下去的才会被确认为新周期，不会误判成周期变化
        _missed=(pl.col("_isolated") & (pl.col("_regime_ms") > 0)
                 & ((gap - pl.col("_multiple") * pl.col("_regime_ms")).abs() <= TOLERANCE_MS) & (pl.col("_multiple") >= 2)).fill_null(False),
    ).with_columns(
        _unknown=pl.col("_isolated") & ~pl.col("_missed") & ~known,
        _transient=pl.col("_isolated") & ~pl.col("_missed") & known,
    )
    # 明细文字要在完整的事件表上算（里面有「此前周期」这类依赖上一行的量），然后再按异常类型筛
    flagged = df.with_columns(
        [pl.from_epoch(ts, time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")).alias("calc_time")]
        + [_detail(code).alias(f"_detail_{name}") for name, code in _FLAGS]
    ).with_columns(
        # concat_str 在全空时会得到空字符串而不是 null：先判断有没有任何异常，没有就记 null
        anomalies=pl.when(pl.any_horizontal([pl.col(name) for name, _ in _FLAGS])).then(
            pl.concat_str([pl.when(pl.col(name)).then(pl.lit(code)) for name, code in _FLAGS], separator="|", ignore_nulls=True)
        ),
    )
    parts = [
        flagged.filter(pl.col(name)).select(
            "symbol", "calc_time", pl.lit(code, dtype=pl.String).alias("type"), pl.col(f"_detail_{name}").alias("detail")
        )
        for name, code in _FLAGS if flagged.filter(pl.col(name)).height
    ]
    anomalies = pl.concat(parts, how="vertical").sort(["symbol", "calc_time"]) if parts else pl.DataFrame(schema=ANOMALIES_SCHEMA)
    segments = (
        flagged.filter("_confirmed").group_by("symbol", "_run", maintain_order=True).agg(
            pl.col("interval_inferred_h").first().alias("interval_h"),
            pl.coalesce(pl.col("_prev_ts").first(), ts.first()).alias("first_ms"), ts.last().alias("last_ms"),
            pl.len().cast(pl.Int64).alias("n_gaps"),
        ).drop("_run").sort(["symbol", "first_ms"])
    )
    segments = _to_times(segments)
    changes = segments.with_columns(
        prev_interval_h=pl.col("interval_h").shift(1).over("symbol"), prev_last_calc_time=pl.col("last_calc_time").shift(1).over("symbol"),
    ).filter(pl.col("interval_h") != pl.col("prev_interval_h")).select(
        "symbol", "prev_interval_h", "interval_h", pl.col("prev_last_calc_time"), pl.col("first_calc_time").alias("effective_from"),
    )
    events_out = flagged.select([pl.col(name).cast(dtype) for name, dtype in EVENTS_SCHEMA.items()])
    return events_out, segments, changes, anomalies
_FLAGS: tuple[tuple[str, str], ...] = (
    ("_off_grid", "off_grid"), ("_irregular", "irregular_gap"), ("_missed", "missed_settlements"),
    ("_unknown", "unknown_interval"), ("_transient", "transient"), ("_published_mismatch", "published_mismatch"),
)
CHANGES_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "prev_interval_h": pl.Int64, "interval_h": pl.Int64,
    "prev_last_calc_time": pl.Datetime("ms", "UTC"), "effective_from": pl.Datetime("ms", "UTC"),
}


def _text(value: Any) -> pl.Expr:
    return pl.lit(str(value), dtype=pl.String) if not isinstance(value, pl.Expr) else value.cast(pl.String)


def _cat(*parts: Any) -> pl.Expr:
    return pl.concat_str([_text(part) for part in parts], separator="", ignore_nulls=True)


def _detail(code: str) -> pl.Expr:
    """异常明细的文字说明（小时数保留两位小数）。"""
    hours, prev_regime = pl.col("_hours").round(2), pl.col("_regime_ms") // HOUR_MS
    details: dict[str, pl.Expr] = {
        "off_grid": _cat("结算时间离整点 ", ((pl.col("calc_time_ms") % HOUR_MS) / 1000).round(3), " 秒"),
        "irregular_gap": _cat("与上一条相差 ", hours, " 小时（离整小时超过 5 分钟）"),
        "missed_settlements": _cat("与上一条相差 ", hours, " 小时 ≈ ", pl.col("_multiple").round(2), " × 此前周期 ", prev_regime, " 小时"),
        "unknown_interval": _cat("与上一条相差 ", hours, " 小时，不属于 {1, 2, 4, 8}"),
        "transient": _cat("孤立的 ", pl.col("interval_inferred_h"), " 小时差值（连续不足 ", MIN_RUN, " 个）"),
        "published_mismatch": _cat("公布周期 ", pl.col("funding_interval_hours_published"), " 小时，实际差值 ", hours, " 小时"),
    }
    return details[code].alias("detail")


def _to_times(frame: pl.DataFrame) -> pl.DataFrame:
    epoch = pl.from_epoch(pl.col("first_ms"), time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC"))
    return frame.select(
        "symbol", "interval_h", epoch.alias("first_calc_time"),
        pl.from_epoch(pl.col("last_ms"), time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")).alias("last_calc_time"),
        "n_gaps",
    )


def build_funding(cfg: DataExtConfig, *, log: Any = print) -> FundingBuildSummary:
    """归档 + REST → ``funding_rate.parquet`` 与三张派生表（周期段 / 周期变化 / 逐条异常）。"""
    t0 = time.perf_counter()
    events = combine_events(load_archive_events(cfg), load_rest_events(cfg))
    flagged, segments, changes, anomalies = analyze_intervals(events)
    write_parquet_atomic(flagged, output_path(cfg))
    write_parquet_atomic(segments, output_path(cfg, "funding_intervals"))
    write_parquet_atomic(changes.select(list(CHANGES_SCHEMA)), output_path(cfg, "funding_changes"))
    write_parquet_atomic(anomalies, output_path(cfg, "funding_anomalies"))
    with_mark = flagged.filter(pl.col("mark_price_rest").is_not_null())
    source, match = flagged["source"], flagged["rest_match"]
    summary = FundingBuildSummary(
        n_events=flagged.height, n_symbols=flagged["symbol"].n_unique(), n_from_archive=int((source != "rest").sum()),
        n_rest_only=int((source == "rest").sum()), n_rest_compared=int(match.is_not_null().sum()),
        n_rest_matched=int(match.fill_null(False).sum()), n_mark_price_rest=with_mark.height,
        n_intervals=segments.height, n_interval_changes=changes.height,
        anomalies={str(code): int(n) for code, n in sorted(anomalies.group_by("type").len().iter_rows())} if anomalies.height else {},
        first_mark_price=with_mark["calc_time"].min().isoformat() if with_mark.height else None,
        last_mark_price=with_mark["calc_time"].max().isoformat() if with_mark.height else None,
        elapsed_sec=time.perf_counter() - t0,
    )
    log(f"[build] {DATASET}：{summary.n_events:,} 条结算 / {summary.n_symbols} 个合约（归档 {summary.n_from_archive:,}、REST 独有 "
        f"{summary.n_rest_only:,}）；与 REST 对得上的 {summary.n_rest_matched:,} / {summary.n_rest_compared:,}；带结算标记价 "
        f"{summary.n_mark_price_rest:,}（{summary.first_mark_price} ~ {summary.last_mark_price}）；确认周期段 {summary.n_intervals:,}、"
        f"周期变化 {summary.n_interval_changes:,}；异常 {summary.anomalies}；用时 {summary.elapsed_sec:.0f}s")
    return summary
