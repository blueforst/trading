"""只读读取入口：把 ``data_ext/`` 下各数据集的分区读成统一长表（Polars）。只读，不改写、不删除任何文件。

时间语义（全部 UTC）
--------------------
* K 线类：``open_time`` 是开盘时间、``available_time`` 是这根已收盘 K 线真正可用的时刻（= ``open_time`` + 1 小时）。
  ``klines()`` 默认按 ``open_time`` 取窗；要做「截至某一时刻只知道什么」，用 ``as_of=``：只返回 ``available_time <= as_of`` 的行，
  天然不会用到未来的 K 线。
* metrics 5 分钟：``create_time`` 是归档标签（多数文件 ``00:00 ~ 23:55`` 记区间开始，少数合约 ``00:05 ~ 次日 00:00`` 记区间结束；Binance 在 2026-06-25 前后还整体改过一次），
  原样返回；:meth:`DataExtReader.metrics_hourly` 用锁定的严格因果规则聚合成 1 小时，决策时刻 ``H+1:00`` 之前零泄露。
* 资金费率：``calc_time`` 是毫秒级实际结算时间，结算费率在 ``calc_time`` 这一刻才确定。
缺线不补行：返回的只有交易所实际发布的记录，调用方需要显式处理缺口。
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import polars as pl

from .backfill import backfill_path
from .build import schema_of
from .funding import DATASET as FUNDING_DATASET, EVENTS_SCHEMA
from .parsers import METRIC_COLUMNS
from .util import connect
from .vision import DATASETS

UTC = timezone.utc
HOUR_MS = 3_600_000
WINDOW_LAST_MINUTE = 55  # 防泄露窗口 [H:00, H:55] 的最后一分钟（含）
PARTITIONED: tuple[str, ...] = (
    "um_klines_1h", "spot_klines_1h", "um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h", "metrics_5m",
)
METRICS_SCHEMA = schema_of("metrics_5m")
HOURLY_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "oi_contracts": pl.Float64, "oi_value_usd": pl.Float64,
    "top_ls_acc_ratio": pl.Float64, "top_ls_pos_ratio": pl.Float64, "all_ls_acc_ratio": pl.Float64, "taker_ls_vol_ratio": pl.Float64,
    "n_samples_5m": pl.UInt16,
}
# metrics 原始列 → 面板列（与现有 data/metrics_panel 的命名一致）
METRIC_ALIASES: dict[str, str] = {
    "sum_open_interest": "oi_contracts", "sum_open_interest_value": "oi_value_usd",
    "count_toptrader_long_short_ratio": "top_ls_acc_ratio", "sum_toptrader_long_short_ratio": "top_ls_pos_ratio",
    "count_long_short_ratio": "all_ls_acc_ratio", "sum_taker_long_short_vol_ratio": "taker_ls_vol_ratio",
}
LAST_VALUE_COLUMNS: tuple[str, ...] = tuple(name for name in METRIC_ALIASES.values() if name != "taker_ls_vol_ratio")
MEAN_VALUE_COLUMNS: tuple[str, ...] = ("taker_ls_vol_ratio",)


def _to_utc(value: Any, *, end: bool = False) -> datetime | None:
    """``date`` / ``datetime`` / ISO 字符串 → aware UTC；``end=True`` 且给的是日期时取当天最后一毫秒（含）。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        out = value
    elif isinstance(value, date):
        out = datetime(value.year, value.month, value.day, 23, 59, 59, 999000) if end else datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        return _to_utc(datetime.fromisoformat(value) if "T" in value or " " in value else date.fromisoformat(value), end=end)
    else:
        raise TypeError(f"无法解析时间: {value!r}")
    return (out.replace(tzinfo=UTC) if out.tzinfo is None else out.astimezone(UTC))


def _month_range(start: datetime, end: datetime) -> list[tuple[int, int]]:
    out, (year, month) = [], (start.year, start.month)
    while (year, month) <= (end.year, end.month):
        out.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def _valid(name: str) -> pl.Expr:
    """有效值：有限且 > 0（空字符串 / 缺失 / 非有限 / 非正数一律无效）。"""
    return (pl.col(name).is_not_null() & pl.col(name).is_finite() & (pl.col(name) > 0)).fill_null(False)
def aggregate_metrics_hourly(five: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """5 分钟 metrics 行 → 1H 面板行，严格照搬规格书 2.2 的锁定规则（与现有 ``data/metrics_panel`` 同口径）。

    1. 只保留 ``create_time`` 落在所属小时 ``[H:00, H:55]`` 的样本—— ``(H+1):00:00`` 的样本归入下一小时，所以无论
       ``create_time`` 记的是区间开始还是结束，小时 ``H`` 的全部指标都在 ``H+1:00`` 之前已发生；
    2. 按 ``(symbol, create_time)`` 去重：保留有效列更多、且靠后（先文件日期、后文件内行号）的那一行；
    3. 每列取窗口内最后一个有效值（``taker_ls_vol_ratio`` 取有效值的算术均值），``n_samples_5m`` 是 ``sum_open_interest``
       有效的样本条数；一条有效样本都没有的小时不出行。
    输入列：``symbol`` / ``create_time`` / ``file_day`` / ``row_in_file`` / :data:`METRIC_COLUMNS`（即 ``metrics_5m`` 分区的列）。
    """
    zero = {"n_raw_rows": five.height, "n_outside_window": 0, "n_duplicates_removed": 0}
    if five.height == 0:
        return pl.DataFrame(schema=HOURLY_SCHEMA), zero
    ts_ms = pl.col("create_time").dt.replace_time_zone(None).cast(pl.Int64)  # 带时区的时间戳先去时区再取毫秒纪元
    masked = [pl.when(_valid(name)).then(pl.col(name)).alias(name) for name in METRIC_COLUMNS]
    marked = five.select("symbol", "file_day", "row_in_file", ts_ms.alias("_ms"), *masked).with_columns(
        pl.sum_horizontal([_valid(name).cast(pl.Int32) for name in METRIC_COLUMNS]).alias("_n_valid"),
        (pl.col("_ms") - (pl.col("_ms") % HOUR_MS)).alias("_hour"),
    )
    in_window = marked.filter((pl.col("_ms") - pl.col("_hour")) <= WINDOW_LAST_MINUTE * 60_000)
    ordered = in_window.sort(["symbol", "_ms", "_n_valid", "file_day", "row_in_file"])
    deduped = ordered.unique(subset=["symbol", "_ms"], keep="last", maintain_order=True)
    hourly = (
        deduped.group_by("symbol", "_hour", maintain_order=True).agg(
            *[pl.col(name).drop_nulls().last().alias(alias) for name, alias in METRIC_ALIASES.items() if alias in LAST_VALUE_COLUMNS],
            *[pl.col(name).drop_nulls().mean().alias(alias) for name, alias in METRIC_ALIASES.items() if alias in MEAN_VALUE_COLUMNS],
            _valid("sum_open_interest").sum().cast(pl.UInt16).alias("n_samples_5m"),
        )
        .filter(pl.col("n_samples_5m") > 0)
        .select(
            # 显式锁定毫秒：与现有面板（毫秒精度）按 timestamp 连接才不会错位
            pl.from_epoch(pl.col("_hour"), time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")).alias("timestamp"),
            *[pl.col(name).cast(dtype) for name, dtype in HOURLY_SCHEMA.items() if name != "timestamp"],
        )
        .sort(["symbol", "timestamp"])
    )
    return hourly, {**zero, "n_outside_window": marked.height - in_window.height, "n_duplicates_removed": ordered.height - deduped.height}


class DataExtReader:
    """``data_ext/`` 的只读入口。``root`` 是落盘根目录（默认 ``data_ext``，相对仓库根）。"""

    def __init__(self, root: str | Path = "data_ext", *, threads: int = 4, memory_limit: str = "8GB") -> None:
        self.root = Path(root)
        self.threads = max(1, min(4, int(threads)))  # 读取不超过 4 线程，避免与同机训练 / 回测争抢
        self.memory_limit = memory_limit

    # -- 基础 ---------------------------------------------------------------------------
    @property
    def available(self) -> list[str]:
        """磁盘上有分区的数据集。"""
        return [name for name in PARTITIONED if any((self.root / "binance" / name).glob("year=*/month=*/*.parquet"))]

    def registry(self) -> pl.DataFrame:
        """标的注册表（永续 + 现货：合约类型、交易所状态、上线日期、归档首末月、对应的现货与面值乘数、下载优先级）。"""
        path = self.root / "binance" / "_manifest" / "symbols.parquet"
        if not path.exists():
            raise FileNotFoundError(f"未找到标的注册表 {path}（请先运行 scripts/data_ext/discover.py）")
        return pl.read_parquet(path)

    def _vision_symbols(self, dataset: str, symbols: Iterable[str] | None) -> list[str] | None:
        if symbols is None:
            return None
        registry = self.registry().filter(pl.col("market") == DATASETS[dataset].market)
        by_unified = dict(zip(registry["symbol"].to_list(), registry["vision_symbol"].to_list(), strict=True))
        by_vision = set(registry["vision_symbol"].to_list())
        out: list[str] = []
        for name in symbols:
            if name in by_vision:
                out.append(name)
            elif name in by_unified:
                out.append(by_unified[name])
            else:
                raise KeyError(f"{dataset} 的注册表里没有标的 {name!r}")
        return sorted(set(out))

    def _files(self, dataset: str, start: datetime, end: datetime, symbols: list[str] | None) -> list[Path]:
        base, files = self.root / "binance" / dataset, []
        for year, month in _month_range(start, end):
            folder = base / f"year={year}" / f"month={month:02d}"
            if not folder.is_dir():
                continue
            if symbols is None:
                files.extend(sorted(folder.glob("*.parquet")))
            else:
                files.extend(path for path in (folder / f"{name}.parquet" for name in symbols) if path.exists())
        return files
    def _query(
        self, files: list[Path], schema: dict[str, pl.DataType], where: list[str], columns: Sequence[str] | None, order_by: str,
    ) -> pl.DataFrame:
        """DuckDB 读分区（只开涉及的文件，不用 hive 分区列），结果按数据集 Schema 统一类型（时间戳毫秒、UTC）。"""
        if not files:
            return pl.DataFrame(schema=schema)
        assert schema, "查询必须带着数据集 Schema：空结果也要返回正确类型的空表"
        paths = ", ".join("'" + path.resolve().as_posix().replace("'", "''") + "'" for path in files)
        sql = f"select {', '.join(columns or schema)} from read_parquet([{paths}], hive_partitioning = false, union_by_name = true)"
        if where:
            sql += " where " + " and ".join(where)
        con = connect(self.threads)
        try:
            con.execute(f"set memory_limit = '{self.memory_limit}'")
            frame: pl.DataFrame = con.sql(sql + f" order by {order_by}").pl()  # 经 Arrow：结果为空时也带着 Schema
        finally:
            con.close()
        return frame.select([pl.col(name).cast(schema[name], strict=False) for name in frame.columns])

    # -- K 线类 -------------------------------------------------------------------------
    def klines(
        self, dataset: str, *, start: Any = None, end: Any = None, symbols: Iterable[str] | None = None,
        columns: Sequence[str] | None = None, as_of: Any = None, include_backfill: bool = True,
    ) -> pl.DataFrame:
        """1H K 线长表（``open_time`` / ``close_time`` / ``available_time`` + OHLCV 等列，按 ``(open_time, symbol)`` 升序）。

        ``dataset`` ∈ ``um_klines_1h`` / ``spot_klines_1h`` / ``um_mark_price_1h`` / ``um_premium_index_1h`` / ``um_index_price_1h``。
        ``start`` / ``end`` 按 ``open_time`` 取窗（含两端；给日期时 ``end`` 取当天最后一根）；``as_of`` 只返回在该时刻已经收盘的行
        （``available_time <= as_of``），用于严格的「当时只知道什么」。``symbols`` 可给统一符号或归档目录名。

        ``source`` 列标明每一行的来源：``monthly``（月度归档）/ ``rest``（当月尾部的 REST 快照）/ ``rest_backfill``（归档空洞的 REST
        定点回补，见 :mod:`src.data_ext.backfill`）。``include_backfill=False`` 时只读归档与当月尾部，不含回补行。
        """
        if dataset not in PARTITIONED or dataset == "metrics_5m":
            raise ValueError(f"不是 K 线类数据集: {dataset!r}（可选 {[name for name in PARTITIONED if name != 'metrics_5m']}）")
        lo, hi = _to_utc(start) or datetime(2000, 1, 1, tzinfo=UTC), _to_utc(end, end=True) or datetime.now(UTC)
        vision = self._vision_symbols(dataset, symbols)
        files = self._files(dataset, lo, hi, vision)
        where = []
        if vision is not None:  # 回补文件是整份数据集共用的：按标的取数时必须在 SQL 里再筛一遍
            names = self.registry().filter(pl.col("vision_symbol").is_in(vision))["symbol"].unique().to_list()
            where.append("symbol IN (" + ", ".join("'" + name.replace("'", "''") + "'" for name in sorted(names)) + ")")
        extra = backfill_path(self.root, dataset)
        if include_backfill and extra.exists():
            files.append(extra)
        if start is not None:
            where.append(f"open_time >= TIMESTAMP '{_ts_literal(lo)}'")
        if end is not None:
            where.append(f"open_time <= TIMESTAMP '{_ts_literal(hi)}'")
        if as_of is not None:
            where.append(f"available_time <= TIMESTAMP '{_ts_literal(_to_utc(as_of, end=True))}'")
        return self._query(files, schema_of(dataset), where, columns, "open_time, symbol")

    # -- metrics -------------------------------------------------------------------------
    def metrics_5m(self, *, start: Any = None, end: Any = None, symbols: Iterable[str] | None = None) -> pl.DataFrame:
        """原始 5 分钟 metrics（列名与官方归档一致，带 ``file_day`` / ``row_in_file`` 溯源），按 ``(create_time, symbol)`` 升序。

        不去重：同一个日度文件里同一 ``(symbol, create_time)`` 可能出现两次（2020 ~ 2021 年的文件里常见，极少数跨两个文件），用
        ``aggregate_metrics_hourly`` 聚合时会按锁定规则去重；直接用 5 分钟行时请自行先去重。
        """
        lo, hi = _to_utc(start) or datetime(2000, 1, 1, tzinfo=UTC), _to_utc(end, end=True) or datetime.now(UTC)
        files = self._files("metrics_5m", lo, hi, self._vision_symbols("metrics_5m", symbols))
        where = []
        if start is not None:
            where.append(f"create_time >= TIMESTAMP '{_ts_literal(lo)}'")
        if end is not None:
            where.append(f"create_time <= TIMESTAMP '{_ts_literal(hi)}'")
        return self._query(files, METRICS_SCHEMA, where, None, "create_time, symbol")

    def metrics_hourly(self, *, start: Any = None, end: Any = None, symbols: Iterable[str] | None = None) -> pl.DataFrame:
        """严格因果的 1H metrics 面板（列名与现有 ``data/metrics_panel`` 相同）：小时 ``H`` 只用 ``[H:00, H:55]`` 的样本。

        只返回窗口完整的小时：``[H:00, H:55]`` 必须整个落在 ``[start, end]`` 里，取窗的两端不会出现只攒了一部分样本的行
        （``end`` 给日期时取到当天最后一根，所以整天都是完整的）。
        """
        lo, hi = _to_utc(start) or datetime(2000, 1, 1, tzinfo=UTC), _to_utc(end, end=True) or datetime.now(UTC)
        hourly, _ = aggregate_metrics_hourly(self.metrics_5m(start=start, end=end, symbols=symbols))
        hour_ms = pl.col("timestamp").dt.replace_time_zone(None).cast(pl.Int64)
        return hourly.filter(
            (hour_ms >= _epoch_ms(lo)) & (hour_ms + WINDOW_LAST_MINUTE * 60_000 <= _epoch_ms(hi))
        )

    # -- 资金费率 -------------------------------------------------------------------------
    def funding(
        self, *, start: Any = None, end: Any = None, symbols: Iterable[str] | None = None, columns: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """原始资金费率结算表（``calc_time`` 毫秒级结算时间、``funding_rate`` 实际结算费率、反推的结算周期与异常标注）。"""
        path = self.root / "binance" / FUNDING_DATASET / "funding_rate.parquet"
        if not path.exists():
            raise FileNotFoundError(f"未找到资金费率表 {path}（请先运行 scripts/data_ext/build.py --datasets um_funding_rate）")
        frame = pl.read_parquet(path)
        if symbols is not None:
            registry = self.registry().filter(pl.col("market") == "um")
            unified = {name: sym for name, sym in zip(registry["vision_symbol"], registry["symbol"], strict=True)}
            wanted = {unified.get(name, name) for name in symbols}
            frame = frame.filter(pl.col("symbol").is_in(sorted(wanted)))
        if start is not None:
            frame = frame.filter(pl.col("calc_time") >= _to_utc(start))
        if end is not None:
            frame = frame.filter(pl.col("calc_time") <= _to_utc(end, end=True))
        return frame.select(list(columns) if columns else list(EVENTS_SCHEMA)).sort(["symbol", "calc_time"])

    def funding_table(self, name: str) -> pl.DataFrame:
        """资金费率派生表：``funding_intervals``（确认周期段）/ ``funding_changes``（周期变化）/ ``funding_anomalies``（逐条异常）。"""
        if name not in ("funding_intervals", "funding_changes", "funding_anomalies"):
            raise ValueError(f"未知的资金费率派生表: {name!r}")
        path = self.root / "binance" / FUNDING_DATASET / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"未找到 {path}")
        return pl.read_parquet(path)


def _epoch_ms(value: datetime) -> int:
    """aware datetime → 毫秒纪元（整数运算，不经浮点）。"""
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def _ts_literal(ts: datetime) -> str:
    """DuckDB 的 UTC ``TIMESTAMP`` 字面量（毫秒精度；会话时区已固定为 UTC）。"""
    return ts.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
