"""质检（只读已构建的分区，不改任何数据），结果落成 tidy 表（``_manifest/quality/*.parquet``）与一份汇总 JSON。

* K 线类：逐标的行数 / 首末 K 线 / 末次成交 / 缺口 / 冻结值 / 极端收益 / OHLC 合法性 / 零成交 / ``close_time`` 边界；逐小时全市场覆盖；
  永续成交价、标记价、溢价指数、指数价格四个序列按 ``(symbol, open_time)`` 的对齐情况。
* metrics 5 分钟：逐标的行数 / 去重后时点数 / 缺口 / 非整点行；逐列缺失与非正值；1H 聚合后的冻结值与异常跳变。
* 资金费率：结算周期分布与变化、异常类型计数、与 REST 的核对结果、结算标记价覆盖。
* 与主仓库现有 ``data/panel`` 的交叉核对（只读）：同一 ``(symbol, open_time)`` 上 OHLCV / 标记收盘价 / 资金费率是否一致。

口径
----
* 「缺口」= 首末 K 线之间应当有、实际没有的小时（24×7 连续交易的市场里每小时应有一行）。只统计，不补行。≥ 7 天的缺口单列为
  「停牌 / 中断」，其余是「短缺口」。
* 「冻结」= 与上一行完全相同（K 线比 OHLC，带成交量的另加成交量；metrics 比持仓量）的连续段长度。**已下架合约的归档在下架后
  仍按小时发布冻结的占位行（价格不变、成交量为 0），可以持续数年**——所以「最后一行」不是「最后有效时间」：带成交量的序列用
  ``last_traded_open_time``（最后一根有成交的 K 线），其余用 ``last_open_time`` 减去尾部冻结 ``tail_frozen_hours``。只统计，不剔除。
* 「极端收益 / 异常跳变」= 相邻两行的变化幅度超过阈值。只统计，不剔除：下架砸盘、面值单位变更、同名符号被新资产复用
  （如 LUNA）都可能触发，是否可用要由研究方逐个核对。
* 「``close_time`` 不在整点边界」= ``close_time`` 不等于 ``open_time + 1h − 1 毫秒``（或 ``open_time + 1h``）。UM 的四个序列恒为前者；
  现货在停牌 / 故障前后的最后一根 K 线会提前收盘（``close_time`` 是最后一笔成交的时刻），逐行统计并按小时列出，只标注不修改。
"""
from __future__ import annotations

import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from .build import PRICE_ONLY, load_stats
from .config import DataExtConfig
from .discover import load_manifest, load_registry
from .funding import DATASET as FUNDING_DATASET, output_path
from .parsers import ArchiveError, ON_HOUR_CLOSE_OFFSETS
from .util import connect, write_json_atomic, write_parquet_atomic
from .vision import DATASETS

UTC = timezone.utc
HOUR_MS, FIVE_MIN_MS = 3_600_000, 300_000
LONG_GAP_MS = 7 * 24 * HOUR_MS  # 缺口达到 7 天单列为「停牌 / 中断」
EXTREME_RETURN = 0.5  # 相邻两根 1H 收盘价变动超过 ±50%
SYMBOL_REUSE = 10.0  # 相邻两根收盘价变动超过 10 倍：疑似面值单位变更或同名符号被复用
FROZEN_MIN_HOURS = 24  # 连续 24 小时及以上完全相同才记为一段「长冻结」
OI_JUMP = 0.5  # 1H 持仓量环比变化超过 ±50%
PERP_SERIES: tuple[str, ...] = ("um_klines_1h", "um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h")
KLINE_DATASETS: tuple[str, ...] = (*PERP_SERIES, "spot_klines_1h")
QC_DIR = "quality"


def _sql_path(dataset_dir: Path, with_backfill: bool = False) -> str:
    """分区的 DuckDB 读取表达式。``with_backfill=True`` 时并入归档空洞的 REST 回补行（``rest_backfill.parquet``，读取入口默认看到的数据）；
    缺口统计必须用 ``False``：缺口表是回补的计划，混入回补行会让计划每跑一次就变一次。"""
    paths = [f"{dataset_dir.resolve().as_posix()}/year=*/month=*/*.parquet"]
    extra = dataset_dir / "rest_backfill.parquet"
    if with_backfill and extra.exists():
        paths.append(extra.resolve().as_posix())
    quoted = ", ".join(f"'{path}'" for path in paths)
    return f"read_parquet([{quoted}], hive_partitioning = false)"


def _ts(value: datetime | date) -> str:
    """SQL 时间戳字面量（会话时区固定为 UTC）。"""
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return value.isoformat()


def _qc_connect(root: Path, threads: int, memory_limit: str = "8GB") -> Any:
    """质检用的 DuckDB 连接：≤ 4 线程、内存上限 8GB（低于 16GB 红线），需要落临时文件时写到 ``data_ext`` 自己的目录里。"""
    con = connect(threads)
    con.execute(f"set memory_limit = '{memory_limit}'")
    con.execute("set enable_progress_bar = false")
    tmp = root / "binance" / "_tmp_duckdb"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"set temp_directory = '{tmp.resolve().as_posix()}'")
    return con


def _int(frame: pl.DataFrame) -> pl.DataFrame:
    """DuckDB 聚合出来的计数列统一成 Int64，时间列统一成毫秒精度 UTC。"""
    casts = {}
    for name, dtype in frame.schema.items():
        if dtype.is_integer() or isinstance(dtype, pl.Decimal):
            casts[name] = pl.col(name).cast(pl.Int64)
        elif isinstance(dtype, pl.Datetime):
            casts[name] = pl.col(name).cast(pl.Datetime("ms", "UTC"))
    return frame.with_columns(list(casts.values())) if casts else frame


TIMES: tuple[str, ...] = ("first_open_time", "last_open_time", "last_traded_open_time", "first_create_time", "last_create_time")


def kline_quality(
    con: Any, dataset: str, dataset_dir: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """一个 K 线类数据集 → ``(逐标的质检表, 逐小时覆盖表, 缺口明细, 长冻结明细, close_time 不在整点边界的小时)``。"""
    positive, has_volume = dataset != "um_premium_index_1h", dataset not in PRICE_ONLY
    volume = ", volume" if has_volume else ""
    price_ok = "high >= greatest(open, close) and low <= least(open, close)" + (" and low > 0" if positive else "")
    epoch = "epoch_ms(cast({} as timestamp))"
    con.execute(f"create or replace temp table bars as select symbol, open_time, close_time, open, high, low, close{volume} from {_sql_path(dataset_dir)}")
    close_off = f"{epoch.format('close_time')} - {epoch.format('open_time')} not in {ON_HOUR_CLOSE_OFFSETS} or close_time is null"
    # 「冻结」只看时间上也相邻的两行：隔着缺口的相同数值不算
    same = " and ".join(f"{col} = lag({col}) over w" for col in ("open", "high", "low", "close") + (("volume",) if has_volume else ()))
    same += f" and date_diff('millisecond', lag(open_time) over w, open_time) = {HOUR_MS}"
    con.execute(f"""
        create or replace temp table runs as
        select symbol, open_time, close, prev_open, prev_close, same_as_prev,
            sum(case when same_as_prev then 0 else 1 end) over (partition by symbol order by open_time rows between unbounded preceding and current row) as grp
        from (
            select symbol, open_time, close, lag(open_time) over w as prev_open, lag(close) over w as prev_close, ({same}) as same_as_prev
            from bars window w as (partition by symbol order by open_time)
        )
    """)
    return_sql = (
        f"count(*) filter (where prev_close > 0 and abs(close / prev_close - 1) > {EXTREME_RETURN}) as n_extreme_return, "
        f"max(case when prev_close > 0 then abs(close / prev_close - 1) end) as max_abs_return"
        if positive else "0 as n_extreme_return, null::double as max_abs_return"
    )
    table = con.sql(f"""
        select b.*, g.n_gaps, g.n_gaps_long, g.longest_gap_ms, g.n_missing, g.n_missing_long, g.n_extreme_return, g.max_abs_return,
            f.longest_frozen_hours, f.n_frozen_runs, f.n_frozen_hours, t.tail_frozen_hours
        from (
            select symbol, count(*) as n_rows, min(open_time) as first_open_time, max(open_time) as last_open_time,
                count(*) filter (where epoch_ms(cast(open_time as timestamp)) % {HOUR_MS} <> 0) as n_off_hour,
                count(*) filter (where {close_off}) as n_close_time_off_hour,
                count(*) filter (where open is null or high is null or low is null or close is null) as n_price_null,
                count(*) filter (where not ({price_ok})) as n_ohlc_invalid
                {", count(*) filter (where volume = 0) as n_zero_volume" if has_volume else ""}
                {", max(open_time) filter (where volume > 0) as last_traded_open_time" if has_volume else ""}
            from bars group by symbol
        ) b
        left join (
            select symbol, count(*) filter (where gap_ms > {HOUR_MS}) as n_gaps,
                count(*) filter (where gap_ms >= {LONG_GAP_MS}) as n_gaps_long, max(gap_ms) as longest_gap_ms,
                cast(sum(gap_ms // {HOUR_MS} - 1) as bigint) as n_missing,
                cast(sum(gap_ms // {HOUR_MS} - 1) filter (where gap_ms >= {LONG_GAP_MS}) as bigint) as n_missing_long,
                {return_sql}
            from (select symbol, close, prev_close, date_diff('millisecond', prev_open, open_time) as gap_ms from runs where prev_open is not null)
            group by symbol
        ) g on b.symbol = g.symbol
        left join (
            select symbol, max(run_len) as longest_frozen_hours,
                count(*) filter (where run_len >= {FROZEN_MIN_HOURS}) as n_frozen_runs,
                coalesce(sum(run_len) filter (where run_len >= {FROZEN_MIN_HOURS}), 0) as n_frozen_hours
            from (select symbol, grp, count(*) as run_len from runs group by symbol, grp) group by symbol
        ) f on b.symbol = f.symbol
        left join (
            select r.symbol, count(*) as tail_frozen_hours from runs r
            join (select symbol, grp from runs qualify row_number() over (partition by symbol order by open_time desc) = 1) last
              on r.symbol = last.symbol and r.grp = last.grp
            group by r.symbol
        ) t on b.symbol = t.symbol
    """).pl()
    hourly = con.sql("select open_time, count(*) as n_present from bars group by open_time order by open_time").pl()
    gaps = con.sql(f"""
        select symbol, prev_open as gap_after, open_time as resume_time,
            cast(date_diff('millisecond', prev_open, open_time) // {HOUR_MS} - 1 as bigint) as missing_hours,
            date_diff('millisecond', prev_open, open_time) >= {LONG_GAP_MS} as is_suspension
        from runs where date_diff('millisecond', prev_open, open_time) > {HOUR_MS} order by symbol, gap_after
    """).pl()
    frozen = con.sql(f"""
        select symbol, min(open_time) as frozen_from, max(open_time) as frozen_to, cast(count(*) as bigint) as hours,
            max(open_time) = max(max(open_time)) over (partition by symbol) as reaches_end
        from runs group by symbol, grp having count(*) >= {FROZEN_MIN_HOURS} order by symbol, frozen_from
    """).pl()
    close_time = con.sql(f"""
        select open_time, cast(count(*) as bigint) as n_rows, cast(count(distinct symbol) as bigint) as n_symbols,
            min({epoch.format('close_time')} - {epoch.format('open_time')}) as min_offset_ms,
            max({epoch.format('close_time')} - {epoch.format('open_time')}) as max_offset_ms
        from bars where {close_off} group by open_time order by open_time
    """).pl()
    con.execute("drop table if exists runs")
    con.execute("drop table if exists bars")
    table = _int(table).with_columns(
        [pl.col(name).fill_null(0) for name in ("n_gaps", "n_gaps_long", "n_missing", "n_missing_long", "n_extreme_return", "n_frozen_runs", "n_frozen_hours")]
        + [pl.col("longest_gap_ms").fill_null(0), pl.col("longest_frozen_hours").fill_null(1), pl.col("tail_frozen_hours").fill_null(1)]
    ).with_columns((pl.col("n_missing") - pl.col("n_missing_long")).alias("n_missing_short"))  # 分两步：同一层里读不到刚填空的列
    last_valid = (
        pl.col("last_traded_open_time") if has_volume
        else pl.col("last_open_time") - pl.duration(hours=pl.col("tail_frozen_hours") - 1)
    )
    table = table.with_columns(_span_hours=(pl.col("last_open_time") - pl.col("first_open_time")).dt.total_milliseconds() // HOUR_MS).with_columns(
        (pl.col("_span_hours") + 1).cast(pl.Int64).alias("n_expected"),
        (pl.col("n_missing") / (pl.col("_span_hours") + 1)).alias("missing_ratio"),
        last_valid.alias("last_valid_open_time"),
        (pl.col("n_missing_short") / (pl.col("_span_hours") + 1 - pl.col("n_missing_long"))).alias("short_gap_ratio"),
        (pl.col("max_abs_return") >= SYMBOL_REUSE).fill_null(False).alias("suspect_unit_change_or_symbol_reuse"),
    ).drop("_span_hours")
    return table, _int(hourly), _int(gaps), _int(frozen), _int(close_time)


def market_coverage(table: pl.DataFrame, hourly: pl.DataFrame) -> pl.DataFrame:
    """逐小时：当时「在市」（首末 K 线之间）的标的数、实际有行的标的数、覆盖比例。冻结的占位行也算「有行」。"""
    if hourly.height == 0:
        return pl.DataFrame(schema={"open_time": pl.Datetime("ms", "UTC"), "n_active": pl.Int64, "n_present": pl.Int64, "coverage": pl.Float64})
    grid = pl.DataFrame({
        "open_time": pl.datetime_range(hourly["open_time"].min(), hourly["open_time"].max(), interval="1h", time_zone="UTC", eager=True)
        .cast(pl.Datetime("ms", "UTC"))
    })
    events = pl.concat([
        table.select(pl.col("first_open_time").alias("open_time"), pl.lit(1, dtype=pl.Int64).alias("delta")),
        table.select((pl.col("last_open_time") + pl.duration(hours=1)).alias("open_time"), pl.lit(-1, dtype=pl.Int64).alias("delta")),
    ]).group_by("open_time").agg(pl.col("delta").sum())
    return (
        grid.join(events, on="open_time", how="left").with_columns(pl.col("delta").fill_null(0).cum_sum().cast(pl.Int64).alias("n_active"))
        .join(hourly, on="open_time", how="left").with_columns(pl.col("n_present").fill_null(0).cast(pl.Int64))
        .select("open_time", "n_active", "n_present", (pl.col("n_present") / pl.col("n_active")).alias("coverage"))
    )


def coverage_episodes(coverage: pl.DataFrame, threshold: float = 0.98) -> pl.DataFrame:
    """全市场同步缺口：覆盖比例低于阈值的连续小时 → ``(start, end, hours, min_coverage, min_present)``。"""
    if coverage.height == 0:
        return pl.DataFrame(schema={"start": pl.Datetime("ms", "UTC"), "end": pl.Datetime("ms", "UTC"), "hours": pl.Int64, "min_coverage": pl.Float64, "min_present": pl.Int64})
    flagged = coverage.with_columns((pl.col("coverage") < threshold).fill_null(False).alias("low")).with_columns(
        (pl.col("low") != pl.col("low").shift(1)).fill_null(True).cum_sum().alias("_run")
    ).filter("low")
    return flagged.group_by("_run", maintain_order=True).agg(
        pl.col("open_time").min().alias("start"), pl.col("open_time").max().alias("end"), pl.len().cast(pl.Int64).alias("hours"),
        pl.col("coverage").min().alias("min_coverage"), pl.col("n_present").min().cast(pl.Int64).alias("min_present"),
    ).drop("_run").sort("start")
def series_alignment(con: Any, dirs: dict[str, Path], start: datetime, end: datetime) -> pl.DataFrame:
    """永续成交价与其余三个价格序列按 ``(symbol, open_time)`` 对齐：逐标的统计同时在 / 只有一方有行的小时数（含冻结占位行与 REST 回补行）。"""
    base = dirs["um_klines_1h"]
    parts = []
    for series, folder in dirs.items():
        if series == "um_klines_1h":
            continue
        parts.append(con.sql(f"""
            select coalesce(a.symbol, b.symbol) as symbol, '{series}' as series,
                count(*) filter (where a.open_time is not null and b.open_time is not null) as n_both,
                count(*) filter (where a.open_time is not null and b.open_time is null) as n_only_klines,
                count(*) filter (where a.open_time is null and b.open_time is not null) as n_only_series
            from (select distinct symbol, open_time from {_sql_path(base, with_backfill=True)} where open_time >= TIMESTAMP '{_ts(start)}' and open_time < TIMESTAMP '{_ts(end)}') a
            full outer join (
                select distinct symbol, open_time from {_sql_path(folder, with_backfill=True)} where open_time >= TIMESTAMP '{_ts(start)}' and open_time < TIMESTAMP '{_ts(end)}'
            ) b on a.symbol = b.symbol and a.open_time = b.open_time
            group by 1
        """).pl())
    return _int(pl.concat(parts, how="vertical").sort(["symbol", "series"])) if parts else pl.DataFrame()


METRIC_SQL: tuple[tuple[str, str], ...] = (
    ("sum_open_interest", "oi"), ("sum_open_interest_value", "oi_value"), ("count_toptrader_long_short_ratio", "top_acc"),
    ("sum_toptrader_long_short_ratio", "top_pos"), ("count_long_short_ratio", "all_acc"), ("sum_taker_long_short_vol_ratio", "taker"),
)


def metrics_quality(con: Any, dataset_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """metrics 5 分钟分区 → ``(逐标的质检表, 逐列质检表, 总行数)``。缺口按去重后的 ``create_time`` 时点数算（5 分钟一个槽位）。"""
    src = _sql_path(dataset_dir)
    valid = {alias: f"({col} is not null and isfinite({col}) and {col} > 0)" for col, alias in METRIC_SQL}
    symbols = con.sql(f"""
        select symbol, count(*) as n_rows, count(distinct create_time) as n_unique_ts,
            min(create_time) as first_create_time, max(create_time) as last_create_time,
            count(*) filter (where create_time <> ts_5m) as n_off_grid,
            count(*) filter (where file_day <> cast(create_time as date)) as n_label_other_day,
            count(*) filter (where {valid['oi']}) as n_oi_valid,
            min(case when {valid['oi']} then sum_open_interest end) as oi_min,
            max(case when {valid['oi']} then sum_open_interest end) as oi_max
        from {src} group by symbol
    """).pl()
    columns = pl.concat([
        con.sql(f"""
            select '{col}' as metric, count(*) filter (where {col} is null) as n_null,
                count(*) filter (where {col} is not null and not isfinite({col})) as n_nonfinite,
                count(*) filter (where {col} <= 0) as n_nonpositive,
                min({col}) as value_min, median({col}) as value_median, max({col}) as value_max
            from {src}
        """).pl()
        for col, _ in METRIC_SQL
    ], how="vertical")
    total = int(con.sql(f"select count(*) as n from {src}").pl()["n"][0])
    symbols = _int(symbols).with_columns(
        ((pl.col("last_create_time") - pl.col("first_create_time")).dt.total_milliseconds() // FIVE_MIN_MS + 1).cast(pl.Int64).alias("n_expected"),
        (pl.col("n_rows") - pl.col("n_unique_ts")).alias("n_duplicate_rows"),
    ).with_columns(
        (pl.col("n_expected") - pl.col("n_unique_ts")).alias("n_missing"),
        (pl.col("n_oi_valid") / pl.col("n_rows")).alias("oi_valid_ratio"),
    ).with_columns((pl.col("n_missing") / pl.col("n_expected")).alias("missing_ratio"))
    return symbols, _int(columns).with_columns(pl.lit(total, dtype=pl.Int64).alias("n_rows")), total


def hourly_oi_quality(hourly: pl.DataFrame) -> pl.DataFrame:
    """严格因果的 1H metrics 面板 → 逐标的：持仓量最长冻结（连续相同）与异常跳变（环比超过 ``OI_JUMP``）计数。"""
    schema = {"symbol": pl.String, "n_hours": pl.Int64, "n_oi_null": pl.Int64, "longest_oi_frozen_hours": pl.Int64, "n_oi_frozen_runs": pl.Int64,
              "n_oi_frozen_hours": pl.Int64, "n_oi_jumps": pl.Int64}
    if hourly.height == 0:
        return pl.DataFrame(schema=schema)
    same_symbol = pl.col("symbol") == pl.col("symbol").shift(1)
    ordered = hourly.sort(["symbol", "timestamp"]).with_columns(
        _same=((pl.col("oi_contracts") == pl.col("oi_contracts").shift(1)) & same_symbol).fill_null(False),
        _step=(((pl.col("oi_contracts") / pl.col("oi_contracts").shift(1) - 1).abs() >= OI_JUMP) & same_symbol).fill_null(False),
    ).with_columns(_run=(~pl.col("_same")).cum_sum().cast(pl.Int64)).with_columns(_run_len=pl.len().over("_run").cast(pl.Int64))
    jumps = ordered.filter("_step").group_by("symbol").agg(pl.len().cast(pl.Int64).alias("n_oi_jumps"))
    frozen = ordered.filter("_same").group_by("symbol").agg(
        pl.col("_run_len").max().alias("longest_oi_frozen_hours"),
        pl.col("_run_len").filter(pl.col("_run_len") >= FROZEN_MIN_HOURS).n_unique().cast(pl.Int64).alias("n_oi_frozen_runs"),
        pl.col("_run_len").filter(pl.col("_run_len") >= FROZEN_MIN_HOURS).sum().cast(pl.Int64).alias("n_oi_frozen_hours"),
    )
    return (
        ordered.group_by("symbol").agg(pl.len().cast(pl.Int64).alias("n_hours"), pl.col("oi_contracts").is_null().sum().cast(pl.Int64).alias("n_oi_null"))
        .join(frozen, on="symbol", how="left").join(jumps, on="symbol", how="left")
        .with_columns(
            pl.col("longest_oi_frozen_hours").fill_null(1), pl.col("n_oi_frozen_runs").fill_null(0), pl.col("n_oi_frozen_hours").fill_null(0),
            pl.col("n_oi_jumps").fill_null(0),
        )
        .sort("symbol")
    )


def funding_quality(
    events: pl.DataFrame, intervals: pl.DataFrame, changes: pl.DataFrame, anomalies: pl.DataFrame, caps: dict[str, float],
) -> dict[str, Any]:
    """资金费率结算表与三张派生表 → 汇总数字（报告只引用这里的结果，不另行计算）。

    ``caps`` 是 ``fundingInfo`` 里各合约**当前**的费率上限（键是归档目录名）。历史上的上限变更没有免费来源，所以
    ``n_above_current_cap`` 只是「按当前上限衡量会超限的历史结算」条数，用来提醒历史口径不同，不代表这些结算有错。
    """
    if events.height == 0:
        return {}
    rate, source, match = events["funding_rate"], events["source"], events["rest_match"]
    with_mark = events.filter(pl.col("mark_price_rest").is_not_null())
    since = events.filter(pl.col("calc_time") >= with_mark["calc_time"].min()) if with_mark.height else events
    latest = events.group_by("symbol").agg(pl.col("interval_segment_h").drop_nulls().last().alias("latest_interval_h"))
    latest_counts = latest["latest_interval_h"].fill_null(-1).value_counts().sort("latest_interval_h")
    n_changes = Counter(changes["symbol"].to_list())
    n_symbols = events["symbol"].n_unique()
    cap_of = {f"{name[:-4]}/USDT:USDT": float(cap) for name, cap in caps.items()}
    above_cap = (
        events.with_columns(pl.col("symbol").replace_strict(cap_of, default=None, return_dtype=pl.Float64).alias("_cap"))
        .filter(pl.col("_cap").is_not_null() & (pl.col("funding_rate").abs() > pl.col("_cap")))
        if cap_of else events.head(0)
    )
    by_year = events.group_by(pl.col("calc_time").dt.year().alias("year")).agg(pl.len().alias("n"), pl.col("funding_rate").mean().alias("mean"))
    by_year = by_year.sort("year")
    rest_only = events.filter(pl.col("source") == "rest").group_by(pl.col("calc_time").dt.strftime("%Y-%m").alias("month")).len().sort("month")
    transitions = (
        changes.group_by("prev_interval_h", "interval_h").len().sort("len", descending=True).iter_rows()
        if changes.height else []
    )
    return {
        "n_events": events.height, "n_symbols": events["symbol"].n_unique(),
        "first_calc_time": _jsonable(events["calc_time"].min()), "last_calc_time": _jsonable(events["calc_time"].max()),
        "n_from_archive": int((source != "rest").sum()), "n_rest_only": int((source == "rest").sum()),
        "n_rest_compared": int(match.is_not_null().sum()), "n_rest_matched": int(match.fill_null(False).sum()),
        "n_rest_mismatched": int((~match.fill_null(True)).sum()),
        "n_mark_price": with_mark.height,
        "mark_price_first": with_mark["calc_time"].min() if with_mark.height else None,
        "mark_price_last": with_mark["calc_time"].max() if with_mark.height else None,
        "mark_price_coverage_since_first": with_mark.height / since.height if since.height else None,
        "n_interval_segments": intervals.height,
        "segment_count_by_interval_h": {str(k): int(v) for k, v in intervals.group_by("interval_h").len().iter_rows()},
        "symbols_by_latest_interval_h": {str(k): int(v) for k, v in latest_counts.iter_rows()},
        "n_interval_changes": changes.height,
        # 「0 次」= 有结算记录但一次周期变化都没有的合约
        "symbols_by_n_changes": dict(sorted({**{"0": n_symbols - len(n_changes), "1": 0, "2": 0, "3+": 0},
                                             **Counter("3+" if n >= 3 else str(n) for n in n_changes.values())}.items())),
        "change_transitions": {f"{int(a)}h>{int(b)}h": int(n) for a, b, n in transitions},
        "anomalies_by_type": {str(kind): int(n) for kind, n in anomalies.group_by("type").len().sort("type").iter_rows()} if anomalies.height else {},
        "n_symbols_with_anomalies": anomalies["symbol"].n_unique() if anomalies.height else 0,
        "rate_min": rate.min(), "rate_max": rate.max(), "rate_mean": rate.mean(),
        "rate_share_zero": float((rate == 0).mean()), "rate_share_negative": float((rate < 0).mean()),
        "rate_by_year": {str(year): {"n": int(n), "mean": mean} for year, n, mean in by_year.iter_rows()},
        "n_above_current_cap": above_cap.height, "n_symbols_with_cap_info": len(cap_of),
        "rest_only_by_month": {month: int(n) for month, n in rest_only.iter_rows()},
    }


PANEL_KLINE_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume",
)


def panel_crosscheck(con: Any, panel_dir: Path, cfg: DataExtConfig, start: datetime, end: datetime) -> dict[str, Any]:
    """与主仓库现有 ``data/panel`` 的只读交叉核对：同一 ``(symbol, timestamp)`` 上 OHLCV / 标记收盘价 / 资金费率是否一致。

    现有面板的 ``funding_rate`` 列挂在哪一根 K 线上没有文档：这里同时按「结算时刻落在该小时 [T, T+1h)」与「落在上一小时
    [T-1h, T)」两种挂法各数一遍，哪种对得上就如实报告哪种。
    """
    panel_dir = panel_dir.resolve()
    window = f"timestamp >= TIMESTAMP '{_ts(start)}' and timestamp < TIMESTAMP '{_ts(end)}'"
    cols = ", ".join(PANEL_KLINE_COLUMNS)
    con.execute(f"""
        create or replace temp table main_panel as
        select symbol, timestamp, {cols}, mark_close, funding_rate
        from read_parquet('{panel_dir.as_posix()}/year=*/month=*/*.parquet', hive_partitioning = false) where {window}
    """)
    # data_ext 一侧并入 REST 回补行：这是读取入口默认看到的数据；回补出来的小时在现有面板里没有，单列成 n_only_ext_backfill
    con.execute(f"""
        create or replace temp table ext_k as
        select symbol, open_time as timestamp, {cols}, source from {_sql_path(cfg.dataset_dir("um_klines_1h"), with_backfill=True)} where {window}
    """)
    equal_cols = ", ".join(f"(m.{c} is not distinct from k.{c}) as eq_{c}" for c in PANEL_KLINE_COLUMNS)
    con.execute(f"""
        create or replace temp table kj as
        select m.symbol as ms, k.symbol as ks, m.timestamp is not null as in_main, k.timestamp is not null as in_ext, k.source, {equal_cols}
        from main_panel m full outer join ext_k k on m.symbol = k.symbol and m.timestamp = k.timestamp
    """)
    mismatch_cols = ", ".join(f"count(*) filter (where in_main and in_ext and not eq_{c}) as mm_{c}" for c in PANEL_KLINE_COLUMNS)
    names = ["n_both", "n_only_main", "n_only_ext", "n_only_ext_backfill", *[f"mm_{c}" for c in PANEL_KLINE_COLUMNS]]
    counts = dict(zip(names, con.sql(
        f"select count(*) filter (where in_main and in_ext) as n_both, count(*) filter (where in_main and not in_ext) as n_only_main, "
        f"count(*) filter (where in_ext and not in_main) as n_only_ext, "
        f"count(*) filter (where in_ext and not in_main and source = 'rest_backfill') as n_only_ext_backfill, {mismatch_cols} from kj"
    ).pl().row(0), strict=True))

    n_symbols = (
        int(con.sql("select count(distinct ms) as n from kj where in_main").pl()["n"][0]),
        int(con.sql("select count(distinct ks) as n from kj where in_ext").pl()["n"][0]),
    )
    only_main = [(str(symbol), int(n)) for symbol, n in con.sql(
        "select ms as symbol, count(*) as n from kj where in_main and not in_ext group by 1 order by n desc"
    ).fetchall()]
    only_ext = [(str(symbol), int(n)) for symbol, n in con.sql(
        "select ks as symbol, count(*) as n from kj where in_ext and not in_main group by 1 order by n desc"
    ).fetchall()]
    mark = con.sql(f"""
        select count(*) as n_main_with_mark, count(e.timestamp) as n_key_in_ext,
            count(*) filter (where e.timestamp is not null and m.mark_close is not distinct from e.mark_close) as n_equal
        from (select symbol, timestamp, mark_close from main_panel where mark_close is not null) m
        left join (
            select symbol, open_time as timestamp, close as mark_close from {_sql_path(cfg.dataset_dir("um_mark_price_1h"), with_backfill=True)} where {window}
        ) e on m.symbol = e.symbol and m.timestamp = e.timestamp
    """).pl().row(0)
    # 现有面板的 funding_rate 在没有结算的小时是 0（不是空）：只拿非零的行去核对，另把「面板记 0 而 data_ext 有结算」单列出来
    # （其中再分出费率本身非零的：那才是现有面板漏记的结算；费率为 0 的结算两边一致）
    funding_names = ("n_main_nonzero", "n_main_missing_in_ext", "n_main_rate_differs", "n_ext_extra", "n_ext_extra_rest_only", "n_ext_extra_nonzero_rate")
    funding_sql = f"""
        select count(*) filter (where m.funding_rate is not null and m.funding_rate <> 0) as n_main_nonzero,
            count(*) filter (where m.funding_rate is not null and m.funding_rate <> 0 and f.timestamp is null) as n_main_missing_in_ext,
            count(*) filter (where m.funding_rate is not null and m.funding_rate <> 0 and f.funding_rate is not null and m.funding_rate <> f.funding_rate) as n_main_rate_differs,
            count(*) filter (where coalesce(m.funding_rate, 0) = 0 and f.timestamp is not null) as n_ext_extra,
            count(*) filter (where coalesce(m.funding_rate, 0) = 0 and f.source = 'rest') as n_ext_extra_rest_only,
            count(*) filter (where coalesce(m.funding_rate, 0) = 0 and f.funding_rate <> 0) as n_ext_extra_nonzero_rate
        from main_panel m left join (
            select symbol, date_trunc('hour', calc_time) {{shift}} as timestamp, funding_rate, source
            from read_parquet('{output_path(cfg).resolve().as_posix()}')
        ) f on m.symbol = f.symbol and m.timestamp = f.timestamp
    """
    funding = {
        label: dict(zip(funding_names, con.sql(funding_sql.replace("{shift}", shift)).pl().row(0), strict=True))
        for label, shift in (("settled_in_same_hour", ""), ("settled_in_previous_hour", "- interval 1 hour"))
    }
    for table in ("main_panel", "ext_k", "kj"):
        con.execute(f"drop table if exists {table}")
    return {
        **counts, "window": [_jsonable(start), _jsonable(end)], "n_main_symbols": n_symbols[0], "n_ext_symbols": n_symbols[1],
        "n_main_rows": counts["n_both"] + counts["n_only_main"], "n_ext_rows": counts["n_both"] + counts["n_only_ext"],
        "n_mismatch_rows": sum(counts[f"mm_{c}"] for c in PANEL_KLINE_COLUMNS),
        "only_main_symbols": only_main[:30], "n_only_main_symbols": len(only_main),
        "only_ext_symbols": only_ext[:30], "n_only_ext_symbols": len(only_ext),
        "mark": {"n_main_with_mark": int(mark[0]), "n_key_in_ext": int(mark[1]), "n_equal": int(mark[2]), "n_mismatch": int(mark[1]) - int(mark[2]),
                 "n_only_main": int(mark[0]) - int(mark[1])},
        "funding": funding,
    }


def coverage_after_backfill(coverage: pl.DataFrame, dataset_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """并入 REST 回补行之后的逐小时覆盖与全市场同步缺口（读取入口默认看到的数据）。

    ``coverage`` 是只按归档分区算出的逐小时表（``<dataset>_hourly_coverage.parquet``）：在市标的数不变，有行标的数加上该小时
    回补进来的行。没有回补文件时原样返回。
    """
    extra = dataset_dir / "rest_backfill.parquet"
    if not extra.exists():
        return coverage, coverage_episodes(coverage)
    added = pl.read_parquet(extra, columns=["open_time"]).group_by("open_time").len()
    merged = (
        coverage.join(added, on="open_time", how="left")
        .with_columns((pl.col("n_present") + pl.col("len").fill_null(0).cast(pl.Int64)).alias("n_present"))
        .drop("len")
        .with_columns((pl.col("n_present") / pl.col("n_active")).alias("coverage"))
    )
    return merged, coverage_episodes(merged)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool) or value is None:
        return value
    if hasattr(value, "item") and not isinstance(value, (int, float, str)):
        return value.item()
    return value


def _top(table: pl.DataFrame, by: str, n: int, *cols: str) -> list[dict[str, Any]]:
    """按某列降序取前 n 行 → JSON 友好的字典列表（时间转 ISO 字符串）。"""
    return [
        {name: _jsonable(value) for name, value in row.items() if value is not None}
        for row in table.sort(by, descending=True).head(n).select("symbol", by, *cols).iter_rows(named=True)
    ]


def summarize_klines(
    table: pl.DataFrame, coverage: pl.DataFrame, episodes: pl.DataFrame, stats: pl.DataFrame, close_time: pl.DataFrame,
    *, returns_checked: bool = True,
) -> dict[str, Any]:
    """一个 K 线类数据集的质检汇总（全部数字来自逐标的质检表、逐小时覆盖表、close_time 边界表与构建统计）。

    ``returns_checked=False`` 用于溢价指数：它可正可负、围绕 0 波动，相邻两根的「收益率」没有意义，相关计数一律为 0 / 空。
    """
    total = int(table["n_rows"].sum())
    zero = int(table["n_zero_volume"].sum()) if "n_zero_volume" in table.columns else None
    placeholder = table.filter(pl.col("tail_frozen_hours") >= FROZEN_MIN_HOURS)
    monthly, rest = stats.filter(pl.col("source") == "monthly"), stats.filter(pl.col("source") == "rest")
    by_status = table.group_by("exchange_status").agg(
        pl.len().cast(pl.Int64).alias("n_symbols"),
        (pl.col("tail_frozen_hours") >= FROZEN_MIN_HOURS).sum().cast(pl.Int64).alias("n_placeholder_tail"),
        pl.col("n_missing").sum().cast(pl.Int64).alias("n_missing"),
        pl.col("last_valid_open_time").max().alias("latest_last_valid"),
    ).sort("exchange_status") if "exchange_status" in table.columns else pl.DataFrame()
    return {
        "n_symbols": table.height, "n_rows": total,
        "first_open_time": _jsonable(table["first_open_time"].min()), "last_open_time": _jsonable(table["last_open_time"].max()),
        "n_missing": int(table["n_missing"].sum()), "n_missing_long": int(table["n_missing_long"].sum()),
        "n_missing_short": int(table["n_missing_short"].sum()), "n_gaps": int(table["n_gaps"].sum()), "n_gaps_long": int(table["n_gaps_long"].sum()),
        "n_symbols_with_missing": int((table["n_missing"] > 0).sum()),
        "missing_ratio": float(table["n_missing"].sum() / table["n_expected"].sum()),
        "n_active_without_row": int((coverage["n_active"] - coverage["n_present"]).sum()),
        "n_hours_without_any_row": int((coverage["n_present"] == 0).sum()),
        "n_hours_coverage_below_98pct": int(episodes["hours"].sum()) if episodes.height else 0,
        "coverage_episodes": [
            {"start": _jsonable(a), "end": _jsonable(b), "hours": int(c), "min_coverage": float(d), "min_present": int(e)}
            for a, b, c, d, e in episodes.sort("hours", descending=True).head(20).iter_rows()
        ] if episodes.height else [],
        "n_off_hour": int(table["n_off_hour"].sum()), "n_ohlc_invalid": int(table["n_ohlc_invalid"].sum()),
        "n_price_null": int(table["n_price_null"].sum()),
        "n_close_time_off_hour": int(table["n_close_time_off_hour"].sum()),
        "n_symbols_close_time_off_hour": int((table["n_close_time_off_hour"] > 0).sum()),
        "n_close_time_unusual_hours": close_time.height,
        "close_time_unusual_top": [
            {"open_time": _jsonable(a), "n_rows": int(b), "n_symbols": int(c), "min_offset_ms": None if d is None else int(d),
             "max_offset_ms": None if e is None else int(e)}
            for a, b, c, d, e in close_time.sort(["n_rows", "open_time"], descending=[True, False]).head(30).iter_rows()
        ],
        "n_zero_volume": zero, "zero_volume_ratio": (zero / total) if zero is not None else None,
        "returns_checked": returns_checked,
        "n_extreme_return": int(table["n_extreme_return"].sum()),
        "n_symbols_extreme_return": int((table["n_extreme_return"] > 0).sum()),
        "extreme_return_threshold": EXTREME_RETURN,
        "extreme_top": _top(table, "n_extreme_return", 10, "max_abs_return"),
        "suspect_unit_change_or_symbol_reuse": _top(table.filter("suspect_unit_change_or_symbol_reuse"), "max_abs_return", 50, "n_extreme_return"),
        "n_symbols_frozen_24h": int((table["longest_frozen_hours"] >= FROZEN_MIN_HOURS).sum()),
        "n_frozen_hours": int(table["n_frozen_hours"].sum()),
        "n_symbols_placeholder_tail": placeholder.height,
        # 「占位行」只指序列尾部那段冻结行（已下架后仍在发布的行），不是这些标的的全部历史
        "n_placeholder_tail_rows": int(placeholder["tail_frozen_hours"].sum()),
        "n_rows_of_placeholder_symbols": int(placeholder["n_rows"].sum()),
        "frozen_top": _top(table, "longest_frozen_hours", 12, "first_open_time", "last_valid_open_time", "tail_frozen_hours", "n_frozen_hours"),
        "missing_top": _top(table, "n_missing", 12, "n_gaps_long", "n_missing_long", "n_missing_short"),
        "by_exchange_status": [
            {"exchange_status": str(status), "n_symbols": int(n), "n_placeholder_tail": int(tail), "n_missing": int(missing), "latest_last_valid": _jsonable(last)}
            for status, n, tail, missing, last in by_status.iter_rows()
        ] if by_status.height else [],
        "format": {
            "n_partitions_monthly": monthly.height, "n_partitions_rest": rest.height, "n_rows_built": int(stats["n_rows"].sum()),
            "n_header_files": int(monthly["n_header_files"].sum()), "n_open_time_us": int(monthly["n_open_time_us"].sum()),
            "n_close_time_us": int(monthly["n_close_time_us"].sum()), "n_close_time_off_hour": int(monthly["n_close_time_off_hour"].sum()),
            "n_unsorted": int(monthly["n_unsorted"].sum()), "n_dup_open_time": int(monthly["n_dup_open_time"].sum()),
            "n_bad_time": int(monthly["n_bad_time"].sum()), "n_incomplete": int(monthly["incomplete"].sum()),
        },
    }


def symbol_lifecycle(tables: dict[str, pl.DataFrame], registry: pl.DataFrame) -> pl.DataFrame:
    """永续标的生命周期：交易所状态、上线日期，以及四个价格序列各自的首行 / 末行 / 最后有效时间。"""
    life = registry.filter(pl.col("market") == "um").select(
        "vision_symbol", "symbol", "exchange_status", "onboard_date", "contract_type", "spot_symbol", "spot_multiplier",
    )
    for series, table in tables.items():
        short = series.removeprefix("um_").removesuffix("_1h")
        life = life.join(
            table.select(
                "symbol", pl.col("first_open_time").alias(f"{short}_first"), pl.col("last_open_time").alias(f"{short}_last_row"),
                pl.col("last_valid_open_time").alias(f"{short}_last_valid"), pl.col("tail_frozen_hours").alias(f"{short}_tail_frozen_hours"),
            ),
            on="symbol", how="left",
        )
    return life.sort("vision_symbol")


def run_quality(
    cfg: DataExtConfig, *, log: Any = print, with_panel: bool = True, with_metrics: bool = True, funding_caps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """对磁盘上已有的分区做一遍完整质检，逐标的 tidy 表写到 ``_manifest/quality/``，返回汇总字典。只读分区，不联网。"""
    t0 = time.perf_counter()
    out = cfg.manifest_dir / QC_DIR
    registry = load_registry(cfg)
    con = _qc_connect(cfg.root, cfg.cpu_threads)
    core_end = datetime.combine(cfg.end, datetime.min.time(), tzinfo=UTC) + timedelta(days=1)
    periods = load_manifest(cfg, "um_klines_1h")["period"]
    if periods.len():  # 交叉核对与序列对齐只看到月度归档已覆盖的最后一个月为止：--through-yesterday 延长出来的当月尾部不参与
        year, month = int(str(periods.max())[:4]), int(str(periods.max())[5:7])
        core_end = min(core_end, datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC))
    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "window": {"start": cfg.start.isoformat(), "end": cfg.end.isoformat(), "core_start": cfg.core_start.isoformat()},
        "klines": {}, "alignment": None, "symbol_lifecycle": None, "metrics": None, "funding": None, "panel_crosscheck": None,
    }
    dirs: dict[str, Path] = {}
    perp_tables: dict[str, pl.DataFrame] = {}
    for dataset in KLINE_DATASETS:
        folder = cfg.dataset_dir(dataset)
        if not any(folder.glob("year=*/month=*/*.parquet")):
            log(f"[quality] {dataset}：磁盘上没有分区，跳过")
            continue
        started = time.perf_counter()
        table, hourly, gaps, frozen, close_time = kline_quality(con, dataset, folder)
        coverage = market_coverage(table, hourly)
        episodes = coverage_episodes(coverage)
        status = registry.filter(pl.col("market") == DATASETS[dataset].market).select("symbol", "exchange_status", "onboard_date")
        table = table.join(status, on="symbol", how="left")
        for name, frame in (("symbols", table), ("hourly_coverage", coverage), ("gaps", gaps), ("frozen_runs", frozen), ("close_time", close_time)):
            write_parquet_atomic(frame, out / f"{dataset}_{name}.parquet")
        summary["klines"][dataset] = summarize_klines(
            table, coverage, episodes, load_stats(cfg, dataset), close_time, returns_checked=dataset != "um_premium_index_1h",
        )
        missing, active_gap = summary["klines"][dataset]["n_missing"], summary["klines"][dataset]["n_active_without_row"]
        if missing != active_gap:  # 逐标的缺口合计必须等于逐小时「在市但无行」合计：两套口径互为校验
            raise RuntimeError(f"{dataset}：逐标的缺口合计 {missing} != 逐小时在市但无行 {active_gap}")
        dirs[dataset] = folder
        if dataset in PERP_SERIES:
            perp_tables[dataset] = table
        log(f"[quality] {dataset}：{table.height} 个标的、{summary['klines'][dataset]['n_rows']:,} 行，缺口 {missing:,} 小时，"
            f"长冻结 {summary['klines'][dataset]['n_symbols_frozen_24h']} 个标的，用时 {time.perf_counter() - started:.0f}s")
    if perp_tables:
        write_parquet_atomic(symbol_lifecycle(perp_tables, registry), out / "symbol_lifecycle.parquet")
    perps = {name: folder for name, folder in dirs.items() if name in PERP_SERIES}  # 现货的符号是 BTC/USDT，不与永续按符号对齐
    if "um_klines_1h" in perps and len(perps) > 1:
        align = series_alignment(con, perps, datetime.combine(cfg.core_start, datetime.min.time(), tzinfo=UTC), core_end)
        write_parquet_atomic(align, out / "series_alignment.parquet")
        totals = align.group_by("series").agg(
            pl.col("n_both").sum().cast(pl.Int64), pl.col("n_only_klines").sum().cast(pl.Int64), pl.col("n_only_series").sum().cast(pl.Int64)
        )
        summary["alignment"] = {"window": [cfg.core_start.isoformat(), cfg.end.isoformat()], "by_series": totals.to_dicts()}
    if with_metrics and any(cfg.dataset_dir("metrics_5m").glob("year=*/month=*/*.parquet")):
        summary["metrics"] = metrics_summary(cfg, con, out, log, with_panel=with_panel)
    if output_path(cfg).exists():
        summary["funding"] = funding_summary(cfg, out, funding_caps or load_funding_caps(cfg))
    if with_panel and cfg.reference_data("panel").is_dir():
        started = time.perf_counter()
        core_start = datetime.combine(cfg.core_start, datetime.min.time(), tzinfo=UTC)
        summary["panel_crosscheck"] = panel_crosscheck(con, cfg.reference_data("panel"), cfg, core_start, core_end)
        log(f"[quality] 与主仓库 data/panel 交叉核对完成，用时 {time.perf_counter() - started:.0f}s")
    con.close()
    summary["elapsed_sec"] = time.perf_counter() - t0
    write_json_atomic(summary, out / "quality_summary.json")
    return summary


def load_funding_caps(cfg: DataExtConfig) -> dict[str, float]:
    """最新一份 ``fundingInfo`` 规则快照里的当前费率上限：``{归档目录名: cap}``。"""
    import json

    files = sorted((cfg.raw_dir(FUNDING_DATASET) / "rules").glob("fundingInfo_*.json"))
    if not files:
        return {}
    rules = json.loads(files[-1].read_text(encoding="utf-8")).get("rules", [])
    caps: dict[str, float] = {}
    for rule in rules:
        try:
            caps[str(rule.get("symbol"))] = float(rule.get("adjustedFundingRateCap", rule.get("capFundingRate")))
        except (TypeError, ValueError):
            continue
    return caps


def funding_summary(cfg: DataExtConfig, out: Path, caps: dict[str, float]) -> dict[str, Any]:
    events = pl.read_parquet(output_path(cfg))
    intervals, changes = pl.read_parquet(output_path(cfg, "funding_intervals")), pl.read_parquet(output_path(cfg, "funding_changes"))
    anomalies = pl.read_parquet(output_path(cfg, "funding_anomalies"))
    per_symbol = (
        intervals.group_by("symbol").agg(pl.len().cast(pl.Int64).alias("n_segments"), pl.col("interval_h").drop_nulls().last().alias("latest_interval_h"))
        .join(anomalies.group_by("symbol").agg(pl.col("type").value_counts().alias("anomalies")), on="symbol", how="left")
        .join(changes.group_by("symbol").agg(pl.col("interval_h").alias("interval_history")), on="symbol", how="left")
        .sort("symbol")
    )
    write_parquet_atomic(per_symbol, out / "funding_symbols.parquet")
    summary = funding_quality(events, intervals, changes, anomalies, caps)
    summary["n_changes_by_symbol_top"] = _top(changes.group_by("symbol").agg(pl.len().cast(pl.Int64).alias("n_changes")), "n_changes", 12)
    return summary


FileKey = tuple[str, str]  # (归档目录名, 数据日)
REWRITE_CLASSIFY_LIMIT = 2000  # 被重写的文件逐个打开两边 zip 比对的上限（多了只看前面这么多）
PLACEHOLDER_MAX_ROWS = 3  # 合约下架之后归档仍在发布：一天只有 1 ~ 3 行、持仓量为 0 的占位快照
MISSING_CLASSIFY_LIMIT = 20000  # 主仓库缺的文件逐个打开 data_ext 那份数行数的上限


def _is_zero(text: str) -> bool:
    """归档里的数字是原样字符串（持仓量为 0 时写作 ``0E-16``）：是不是 0。"""
    try:
        return float(text) == 0.0
    except ValueError:
        return False


def metrics_raw_provenance(cfg: DataExtConfig, main: pl.DataFrame) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """主仓库现有 ``data/metrics_raw`` 对归档桶清单的来源对照（只读）——说明 metrics 交叉核对里的差异从哪来。

    对现有面板涉及的每个 (合约, 日)：主仓库那份文件在不在；两边都有时，归档桶里这个对象的最后修改时间是否晚于主仓库那份的
    下载时间（本地修改时间）——晚于就是「主仓库下载之后被 Binance 重写」。重写过的文件逐个打开两边的 zip 比对标签与取值，
    分出「只是行序不同」与「取值整体错后一格」。只陈述事实，不判断哪一版正确。返回 ``(可入库的汇总, 内部用的集合)``；
    主仓库没有这个目录时返回 ``None``。
    """
    raw_dir = cfg.reference_data("metrics_raw", "raw")
    if not raw_dir.is_dir():
        return None
    from .parsers import csv_member  # noqa: PLC0415 - 与其他函数一样在使用处导入，避免循环导入

    registry = load_registry(cfg).filter(pl.col("market") == "um")
    vision_of = dict(zip(registry["symbol"].to_list(), registry["vision_symbol"].to_list(), strict=True))
    first_day, last_day = main["timestamp"].min().date().isoformat(), main["timestamp"].max().date().isoformat()
    listed = load_manifest(cfg, "metrics_5m").filter(pl.col("symbol").is_in(list(vision_of.values())))
    listed = listed.filter((pl.col("period") >= first_day) & (pl.col("period") <= last_day))
    stamps = {(symbol, period): stamp for symbol, period, stamp in listed.select("symbol", "period", "last_modified").iter_rows()}
    mtimes: list[datetime] = []
    present: set[FileKey] = set()
    for name in sorted(vision_of.values()):
        folder = raw_dir / name
        if folder.is_dir():
            for path in folder.glob(f"{name}-metrics-????-??-??.zip"):
                if first_day <= path.stem[-10:] <= last_day:
                    present.add((name, path.stem[-10:]))
                    mtimes.append(datetime.fromtimestamp(path.stat().st_mtime, tz=UTC))
    # 只比主仓库下载过归档的合约：其余合约在同一时间范围里的归档主仓库从没下载过、也不在现有面板的范围内，不算「缺」
    main_symbols = {name for name, _day in present}
    n_listed_outside_scope = sum(1 for name, _day in stamps if name not in main_symbols)
    stamps = {key: value for key, value in stamps.items() if key[0] in main_symbols}
    missing = set(stamps) - present  # 归档桶里有、主仓库没有
    rewritten: list[tuple[str, str, str]] = []
    for key in sorted(set(stamps) & present):  # 桶里的最后修改时间晚于主仓库那份的下载时间：主仓库下载之后被重写
        if not stamps[key]:
            continue  # 清单里没有修改时间：判断不了
        modified = datetime.fromisoformat(stamps[key].replace("Z", "+00:00"))
        if modified - datetime.fromtimestamp((raw_dir / key[0] / f"{key[0]}-metrics-{key[1]}.zip").stat().st_mtime, tz=UTC) > timedelta(seconds=60):
            rewritten.append((*key, stamps[key]))

    def pairs(blob: bytes) -> dict[str, tuple[str, ...]]:  # create_time → 数值列（原样字符串）
        return {parts[0]: tuple(parts[2:]) for line in csv_member(blob).decode("utf-8").splitlines()[1:] if len(parts := line.split(",")) >= 3}

    kind = Counter()
    ext_raw = cfg.raw_dir("metrics_5m")

    def previous(t: str) -> str:  # 前一个 5 分钟标签
        return (datetime.fromisoformat(t) - timedelta(minutes=5)).isoformat(sep=" ")

    for name, day, _stamp in rewritten[:REWRITE_CLASSIFY_LIMIT]:
        try:
            old = pairs((raw_dir / name / f"{name}-metrics-{day}.zip").read_bytes())
            new = pairs((ext_raw / name / f"{name}-metrics-{day}.zip").read_bytes())
        except (OSError, ArchiveError):
            kind["unreadable"] += 1
            continue
        if set(old) != set(new):
            kind["label set differs"] += 1
        elif all(old[t] == new[t] for t in old):
            kind["row order only"] += 1
        else:
            same_rows = [new[t] == old[previous(t)] for t in new if previous(t) in old]
            kind["values shifted one step later" if same_rows and all(same_rows) else "other"] += 1
    # 主仓库缺的文件是什么：打开 data_ext 那份数行数——下架之后的占位快照（一天只有几行、持仓量为 0），还是真有数据的日度归档
    placeholder, with_data, zero_oi = pl.DataFrame(schema={"symbol": pl.String, "day": pl.String}), [], 0
    for name, day in sorted(missing)[:MISSING_CLASSIFY_LIMIT]:
        try:
            rows_ = [line.split(",") for line in csv_member((ext_raw / name / f"{name}-metrics-{day}.zip").read_bytes()).decode("utf-8").splitlines()[1:]
                     if line.strip()]
        except (OSError, ArchiveError):
            continue
        if len(rows_) <= PLACEHOLDER_MAX_ROWS:
            placeholder = placeholder.vstack(pl.DataFrame({"symbol": [name], "day": [day]}))
            zero_oi += all(_is_zero(row[2]) for row in rows_ if len(row) > 2)
        else:
            with_data.append((name, day))
    after_last_bar = None
    life_path = cfg.manifest_dir / QC_DIR / "symbol_lifecycle.parquet"  # K 线质检先于 metrics 质检跑，这张表已经在了
    if placeholder.height and life_path.exists():
        life = pl.read_parquet(life_path, columns=["vision_symbol", "klines_last_valid"]).with_columns(pl.col("klines_last_valid").dt.date())
        placed = placeholder.join(life, left_on="symbol", right_on="vision_symbol", how="left").with_columns(pl.col("day").str.to_date())
        after_last_bar = placed.filter(pl.col("day") > pl.col("klines_last_valid")).height

    def by_month(keys) -> dict[str, int]:
        return dict(sorted(Counter(day[:7] for _symbol, day in keys).items()))


    summary = {
        "main_raw_dir": str(raw_dir),
        "main_downloaded": [_jsonable(min(mtimes)), _jsonable(max(mtimes))] if mtimes else None,  # 主仓库那份的本地下载时间范围
        "n_main_files": len(present), "n_listed": len(stamps), "n_both": len(set(stamps) & present),
        "n_main_missing": len(missing), "n_ext_missing": len(present - set(stamps)),
        "n_symbols_main": len(main_symbols), "n_listed_outside_scope": n_listed_outside_scope,
        "n_rewritten_after_main": len(rewritten),
        "rewritten_days": [rewritten[0][1], rewritten[-1][1]] if rewritten else None,
        "rewritten_last_modified": [min(r[2] for r in rewritten), max(r[2] for r in rewritten)] if rewritten else None,
        "rewritten_by_month": by_month([(s, d) for s, d, _ in rewritten]), "rewrite_kind": dict(sorted(kind.items())),
        "n_classified": sum(kind.values()),
        "main_missing_by_month": by_month(missing),
        "main_missing_top": _top(pl.DataFrame({"symbol": [s for s, _ in missing]}, schema={"symbol": pl.String}).group_by("symbol").len(), "len", 8),
        "n_main_missing_classified": placeholder.height + len(with_data),
        "n_main_missing_placeholder": placeholder.height, "n_main_missing_with_data": len(with_data),
        "n_placeholder_oi_zero": zero_oi, "n_placeholder_after_last_bar": after_last_bar,
        "main_missing_with_data_top": _top(pl.DataFrame({"symbol": [s for s, _ in with_data], "day": [d for _, d in with_data]}, schema={"symbol": pl.String, "day": pl.String})
                                          .group_by("symbol").agg(pl.len().alias("len"), pl.col("day").min().alias("first"), pl.col("day").max().alias("last")), "len", 5, "first", "last"),
    }
    return summary, {"rewritten": {(s, d) for s, d, _ in rewritten}, "missing": missing, "vision_of": vision_of}


def _attribute(keys: pl.DataFrame, source: dict[str, Any]) -> dict[str, int]:
    """把不一致 / 仅一方有的 (合约, 小时) 归因到原始文件：当天（0 点另看前一天）的日度归档是否属于「被重写」或「主仓库缺」。"""
    counts = Counter()
    for symbol, stamp in keys.select("symbol", "timestamp").iter_rows():
        name, day = source["vision_of"].get(symbol), stamp.date().isoformat()
        files = [(name, day)] + ([(name, (stamp - timedelta(days=1)).date().isoformat())] if stamp.hour == 0 else [])
        hit = "+".join(name for name, keys in (("rewritten", source["rewritten"]), ("missing", source["missing"])) if any(f in keys for f in files))
        counts[hit or "unattributed"] += 1
    return dict(counts)


def metrics_panel_crosscheck(hourly: pl.DataFrame, main: pl.DataFrame, source: dict[str, Any] | None = None) -> dict[str, Any]:
    """现有 ``data/metrics_panel`` 对 data_ext 自有分区的交叉核对（只读）。

    ``hourly`` 是读取入口按锁定规则从 data_ext 自己下载的 5 分钟分区聚合出的 1H 面板，与现有面板按 ``(symbol, timestamp)`` 逐列比对
    （现有面板自己的审计见 ``scripts/data_ext/audit.py``：那份用的是主仓库 ``data/metrics_raw`` 里的原始归档，检验的是加工规则；
    这里检验的是 data_ext 的下载、解析与读取入口能否直接替代现有面板）。只在现有面板的时间范围（首行 ~ 末行）与标的范围内比：
    范围之外 data_ext 多出的行（更早的年份、其余合约）不算差异，只报行数。两张表的列都取自 :data:`HOURLY_SCHEMA`。
    ``source`` 是 :func:`metrics_raw_provenance` 的内部集合：给了就把不一致的键归因到原始文件。
    """
    columns = [name for name in main.columns if name not in ("symbol", "timestamp")]
    assert main.select("symbol", "timestamp").n_unique() == main.height, "现有 metrics 面板里有重复的 (symbol, timestamp)"
    lo, hi = main["timestamp"].min(), main["timestamp"].max()
    symbols = main["symbol"].unique().to_list()
    in_time = (pl.col("timestamp") >= lo) & (pl.col("timestamp") <= hi)
    same_scope = hourly.filter(in_time & pl.col("symbol").is_in(symbols)).select("symbol", "timestamp", *columns)
    assert same_scope.select("symbol", "timestamp").n_unique() == same_scope.height, "data_ext 的 1H 聚合结果里有重复的 (symbol, timestamp)"
    joined = main.select("symbol", "timestamp", *columns).with_row_index("_main").join(
        same_scope.with_row_index("_ext"), on=["symbol", "timestamp"], how="full", suffix="_ext", coalesce=True,
    )
    only_main, only_ext = joined.filter(pl.col("_ext").is_null()), joined.filter(pl.col("_main").is_null())
    both = joined.filter(pl.col("_main").is_not_null() & pl.col("_ext").is_not_null())
    # 一侧为空时 ``a == b`` 是空值（三值逻辑），必须落成「不一致」：只有两边都是空值才算一致
    same = {
        name: ((both[name] == both[f"{name}_ext"]) | (both[name].is_null() & both[f"{name}_ext"].is_null())).fill_null(False) for name in columns
    }
    mismatches = {name: int((~flag).sum()) for name, flag in same.items()}
    one_null = {name: int((both[name].is_null() != both[f"{name}_ext"].is_null()).sum()) for name in columns}
    max_abs_diff: dict[str, float] = {}
    rel_diff_median: dict[str, float] = {}  # 不一致的行里相对差的中位数（按现有面板的取值）
    for name, n in mismatches.items():  # 差异幅度只在两边都有值的行上算；一侧为空的行单独计数
        valued = both.filter(both[name].is_not_null() & both[f"{name}_ext"].is_not_null() & ~same[name])  # 只在不一致且两边都有值的行上算
        if n and valued.height:
            diff = (valued[name].cast(pl.Float64) - valued[f"{name}_ext"].cast(pl.Float64)).abs()
            max_abs_diff[name] = float(diff.max())
            rel_diff_median[name] = float((diff / valued[name].abs().clip(lower_bound=1e-300)).quantile(0.5))
    if both.height:  # 任一列不一致的键
        flags = pl.DataFrame({f"c{i}": ~flag for i, flag in enumerate(same.values())})
        bad = flags.select(pl.any_horizontal(pl.all()).alias("bad")).to_series()
        n_mismatch_rows = int(bad.sum())
        bad_keys = both.filter(bad).select("symbol", "timestamp")
    else:
        n_mismatch_rows, bad_keys = 0, pl.DataFrame(schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC")})
    by_month = dict(sorted(Counter(bad_keys["timestamp"].dt.strftime("%Y-%m").to_list()).items()))
    return {
        "window": [lo.isoformat(), hi.isoformat()],
        "n_main_rows": main.height, "n_main_symbols": len(symbols),
        "n_ext_rows_same_scope": same_scope.height, "n_ext_rows_outside_scope": hourly.height - same_scope.height,
        "n_both": both.height, "n_only_main": only_main.height, "n_only_ext": only_ext.height,
        "mismatches": mismatches, "null_vs_value": one_null, "max_abs_diff": max_abs_diff, "rel_diff_median": rel_diff_median,
        "n_mismatch_rows": n_mismatch_rows, "mismatch_by_month": by_month,
        "only_ext_ranges": [
            {name: _jsonable(value) for name, value in row.items()}
            for row in only_ext.group_by("symbol").agg(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"), pl.len().alias("len"))
            .sort("len", descending=True).head(5).iter_rows(named=True)
        ],
        "mismatch_source": _attribute(bad_keys, source) if source else None,
        "only_ext_source": _attribute(only_ext.select("symbol", "timestamp"), source) if source else None,
        "only_main_top": _top(only_main.group_by("symbol").len(), "len", 10),
        "only_ext_top": _top(only_ext.group_by("symbol").len(), "len", 10),
        "exact_match": only_main.height == only_ext.height == 0 and not any(mismatches.values()),
    }


def metrics_summary(
    cfg: DataExtConfig, con: Any, out: Path, log: Any, *, with_panel: bool = True,
) -> dict[str, Any]:
    """metrics 5 分钟：分区逐标的 / 逐列质检 + 用读取入口的同一套聚合得到 1H 面板后的持仓量冻结与跳变。"""
    from .reader import DataExtReader

    started = time.perf_counter()
    folder = cfg.dataset_dir("metrics_5m")
    symbols, columns, total = metrics_quality(con, folder)
    write_parquet_atomic(symbols, out / "metrics_5m_symbols.parquet")
    write_parquet_atomic(columns, out / "metrics_5m_columns.parquet")
    log(f"[quality] metrics_5m：{symbols.height} 个标的、{total:,} 行，用时 {time.perf_counter() - started:.0f}s；开始按月走读取入口聚合成 1H ……")
    reader, parts = DataExtReader(cfg.root, threads=cfg.cpu_threads), []
    months = sorted({(int(path.parent.parent.name[5:]), int(path.parent.name[6:])) for path in folder.glob("year=*/month=*/*.parquet")})
    for year, month in months:  # 逐月走读取入口（与研究方用的是同一段代码）
        first = date(year, month, 1)
        last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
        parts.append(reader.metrics_hourly(start=first, end=last))
    hourly = pl.concat(parts, how="vertical")
    cross, provenance = None, None
    panel_dir = cfg.reference_data("metrics_panel")
    if with_panel and any(panel_dir.glob("year=*/month=*/*.parquet")):
        from .audit import read_existing_panel  # audit → reader → backfill → quality：只能在使用处导入，避免循环导入

        started = time.perf_counter()
        main = read_existing_panel(panel_dir)
        found = metrics_raw_provenance(cfg, main)  # 现有面板的输入（主仓库的原始归档）相对归档桶是否还是最新
        provenance, source = (found[0], found[1]) if found else (None, None)
        cross = metrics_panel_crosscheck(hourly, main, source)
        log(f"[quality] data_ext 的 5 分钟分区经读取入口聚合后对主仓库 data/metrics_panel：共同 {cross['n_both']:,} 行、不一致 {cross['n_mismatch_rows']:,} 行，"
            f"仅现有面板 {cross['n_only_main']:,} 行、仅 data_ext {cross['n_only_ext']:,} 行，逐键逐列完全一致 = {cross['exact_match']}，"
            f"用时 {time.perf_counter() - started:.0f}s")
        if provenance:
            cross["provenance"] = provenance
            log(f"[quality] 来源对照：主仓库的原始归档 {provenance['n_main_files']:,} 个（{provenance['n_symbols_main']:,} 个合约），"
                f"归档桶里同一范围给这些合约列出 {provenance['n_listed']:,} 个（其余合约另有 {provenance['n_listed_outside_scope']:,} 个，不计）；"
                f"主仓库下载之后被 Binance 重写 {provenance['n_rewritten_after_main']:,} 个、主仓库缺 {provenance['n_main_missing']:,} 个；"
                f"不一致的归因 {cross['mismatch_source']}，仅 data_ext 有的归因 {cross['only_ext_source']}，用时 {time.perf_counter() - started:.0f}s")
    oi = hourly_oi_quality(hourly)
    write_parquet_atomic(oi, out / "metrics_hourly_oi.parquet")
    stats = load_stats(cfg, "metrics_5m")
    return {
        "n_symbols": symbols.height, "n_rows": total, "n_rows_built": int(stats["n_rows"].sum()), "n_partitions": stats.height,
        "n_incomplete_partitions": int(stats["incomplete"].sum()),
        "panel_crosscheck": cross,
        "first_create_time": _jsonable(symbols["first_create_time"].min()), "last_create_time": _jsonable(symbols["last_create_time"].max()),
        "n_duplicate_rows": int(symbols["n_duplicate_rows"].sum()), "n_missing": int(symbols["n_missing"].sum()),
        "missing_ratio": float(symbols["n_missing"].sum() / symbols["n_expected"].sum()),
        "n_symbols_with_missing": int((symbols["n_missing"] > 0).sum()), "n_off_grid": int(symbols["n_off_grid"].sum()),
        "n_label_other_day": int(symbols["n_label_other_day"].sum()),
        "missing_top": _top(symbols, "n_missing", 12, "n_duplicate_rows", "missing_ratio"),
        "columns": columns.to_dicts(),
        "hourly": {
            "n_rows": hourly.height, "n_symbols": hourly["symbol"].n_unique(),
            "n_oi_null": int(oi["n_oi_null"].sum()), "n_symbols_oi_frozen_24h": int((oi["longest_oi_frozen_hours"] >= FROZEN_MIN_HOURS).sum()),
            "n_oi_frozen_hours": int(oi["n_oi_frozen_hours"].sum()),
            "frozen_top": _top(oi, "longest_oi_frozen_hours", 12, "n_hours", "n_oi_frozen_runs"),
            "n_oi_jumps": int(oi["n_oi_jumps"].sum()), "n_symbols_oi_jumps": int((oi["n_oi_jumps"] > 0).sum()), "oi_jump_threshold": OI_JUMP,
            "jumps_top": _top(oi, "n_oi_jumps", 12, "n_hours"),
        },
        "elapsed_sec": time.perf_counter() - started,
    }
