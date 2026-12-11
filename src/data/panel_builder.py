"""全市场面板构建：把 kline_data 落盘的单币按月 Parquet 拼成统一宽表，并做基础数据体检。

面板 Schema（口径最早见 archive/route_a_xs/docs/PHASE1_SPEC.md 2.2）
----------------------------------------------------------------------
===========================  ======================  ============================================
列名                         类型                     说明
===========================  ======================  ============================================
``timestamp``                ``Datetime(ms, UTC)``    1H K 线开盘时间（UTC 整点）
``symbol``                   ``Utf8``                 统一合约符号（如 ``BTC/USDT:USDT``）
``open/high/low/close``      ``Float64``              1H 合约 OHLC
``volume``                   ``Float64``              基础资产成交量
``quote_volume``             ``Float64``              USDT 成交额
``count``                    ``Int64``                 成交笔数
``taker_buy_volume``         ``Float64``              主动买入成交量
``taker_buy_quote_volume``   ``Float64``              主动买入成交额
``mark_close``               ``Float64``              标记价格收盘价
``funding_rate``             ``Float64``              当期结算资金费率（非结算小时为 0.0）
===========================  ======================  ============================================

落盘布局：``<panel_dir>/year=YYYY/month=M/data.parquet``（Hive 风格按月分区，文件内不含 year/month 列），
每个分区内按 ``(timestamp, symbol)`` 升序。缺线不补行：面板只包含交易所实际返回的 K 线，
缺线统计（体检报告）与时间精确对齐（裁判层）都在读取后显式处理。
"""
from __future__ import annotations

import re
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import polars as pl
from rich.table import Table

from ..config import UTC
from .ingest import symbol_id_to_symbol

PANEL_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "quote_volume": pl.Float64,
    "count": pl.Int64,
    "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64,
    "mark_close": pl.Float64,
    "funding_rate": pl.Float64,
}
PANEL_COLUMNS: list[str] = list(PANEL_SCHEMA)
PARTITION_FILE = "data.parquet"


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def raw_partition_glob(raw_root: str | Path, exchange: str = "binance", interval: str = "1h") -> str:
    """kline_data 的单币按月分区路径：``<root>/raw/<exchange>/<symbol_id>/<interval>/<year>/<MM>/data.parquet``。"""
    return f"{Path(raw_root).resolve().as_posix()}/raw/{exchange}/*/{interval}/*/*/{PARTITION_FILE}"


def panel_partition_glob(panel_dir: str | Path) -> str:
    return f"{Path(panel_dir).resolve().as_posix()}/*/*/{PARTITION_FILE}"


def cast_to_schema(df: pl.DataFrame, *, add_missing: bool = True) -> pl.DataFrame:
    """把宽表各列统一成面板 Schema（``add_missing`` 时缺列补 null；naive 时间按 UTC 处理）。不做去重与排序。"""
    if "timestamp" not in df.columns:
        raise ValueError("面板缺少 timestamp 列")
    exprs: list[pl.Expr] = []
    for col, dtype in PANEL_SCHEMA.items():
        if col == "timestamp":
            ts = pl.col("timestamp")
            if df.schema["timestamp"].time_zone is None:  # kline_data / DuckDB 读出的是 naive UTC
                ts = ts.dt.replace_time_zone("UTC")
            exprs.append(ts.cast(dtype))
        elif col in df.columns:
            exprs.append(pl.col(col).cast(dtype, strict=False))
        elif add_missing:
            exprs.append(pl.lit(None, dtype=dtype).alias(col))
    return df.select(exprs)


def finalize_panel(
    df: pl.DataFrame,
    start: datetime | None = None,
    end: datetime | None = None,
    *,
    add_missing: bool = True,
) -> pl.DataFrame:
    """裁剪区间，按 (symbol, timestamp) 去重（保留最后一条），并按 (timestamp, symbol) 排序。"""
    out = cast_to_schema(df, add_missing=add_missing)
    if start is not None:
        out = out.filter(pl.col("timestamp") >= start)
    if end is not None:
        out = out.filter(pl.col("timestamp") <= end)
    return (
        out.filter(pl.col("symbol").is_not_null())
        .unique(subset=["symbol", "timestamp"], keep="last", maintain_order=True)
        .sort(["timestamp", "symbol"])
    )


def _ts_literal(ts: datetime) -> str:
    return ts.astimezone(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def _connect() -> Any:
    """DuckDB 连接：会话时区固定为 UTC。

    面板里的 TIMESTAMP 带 UTC 标记，DuckDB 读成 TIMESTAMPTZ；若沿用本机时区（如 Asia/Shanghai），
    naive 的 TIMESTAMP 字面量会按本地时区解释，造成 8 小时偏移。
    """
    import duckdb

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def load_raw_table(raw_root: str | Path, exchange: str = "binance", interval: str = "1h") -> pl.DataFrame:
    """用 DuckDB 读取全部单币按月 Parquet，从文件路径推导统一合约符号，返回按面板 Schema 规范化的宽表。"""
    root = Path(raw_root).resolve()
    if not any(root.glob(f"raw/{exchange}/*/{interval}/*/*/{PARTITION_FILE}")):
        raise FileNotFoundError(
            f"未找到单币 Parquet：{raw_partition_glob(root, exchange, interval)}"
            "（请先执行 scripts/build_panel.py --ingest 下载数据）"
        )
    symbol_pattern = r"[/\\]([^/\\]+)[/\\]" + re.escape(interval) + r"[/\\][0-9]{4}[/\\][0-9]{2}[/\\]data\.parquet$"
    sql = (
        "select * exclude (filename), "
        f"regexp_extract(filename, '{symbol_pattern}', 1) as symbol_id "
        f"from read_parquet('{raw_partition_glob(root, exchange, interval)}', filename = true, union_by_name = true)"
    )
    con = _connect()
    try:
        df = pl.from_arrow(con.sql(sql).arrow())  # type: ignore[assignment]
    finally:
        con.close()
    mapping = {sid: symbol_id_to_symbol(sid) for sid in df.get_column("symbol_id").unique().to_list()}
    df = df.with_columns(pl.col("symbol_id").replace_strict(mapping, default=None, return_dtype=pl.String).alias("symbol"))
    return cast_to_schema(df.drop("symbol_id")).filter(pl.col("symbol").is_not_null())  # 剔除现货等非合约目录


def read_panel(
    panel_dir: str | Path,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """读取按月分区面板（DuckDB，按 timestamp 行组统计裁剪），返回按 (timestamp, symbol) 排序的宽表。"""
    panel_dir = Path(panel_dir).resolve()
    if not any(panel_dir.glob(f"*/*/{PARTITION_FILE}")):
        raise FileNotFoundError(f"未找到面板分区：{panel_partition_glob(panel_dir)}（请先执行 scripts/build_panel.py）")
    cols = list(columns) if columns else PANEL_COLUMNS
    # TIMESTAMP 字面量按 UTC 解释（会话时区已固定为 UTC）
    where = []
    if start is not None:
        where.append(f"timestamp >= TIMESTAMP '{_ts_literal(start)}'")
    if end is not None:
        where.append(f"timestamp <= TIMESTAMP '{_ts_literal(end)}'")
    sql = f"select {', '.join(cols)} from read_parquet('{panel_partition_glob(panel_dir)}', union_by_name = true)"
    if where:
        sql += " where " + " and ".join(where)
    con = _connect()
    try:
        df = pl.from_arrow(con.sql(sql).arrow())  # type: ignore[assignment]
    finally:
        con.close()
    # 只投影请求的列（不补齐 Schema 其余列）
    return finalize_panel(df, add_missing=False)


# --------------------------------------------------------------------------------------
# 构建
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PanelBuildReport:
    panel_dir: Path
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_partitions: int
    duplicates_removed: int
    elapsed_sec: float


def _partition_path(panel_dir: Path, year: int, month: int) -> Path:
    return panel_dir / f"year={year}" / f"month={month}" / PARTITION_FILE


def _write_atomic(df: pl.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression=compression, statistics=True)
    tmp.replace(path)


def build_panel(
    raw_root: str | Path,
    panel_dir: str | Path,
    *,
    exchange: str = "binance",
    interval: str = "1h",
    start: datetime | None = None,
    end: datetime | None = None,
    compression: str = "zstd",
    prune: bool = True,
    return_frame: bool = False,
) -> PanelBuildReport | tuple[PanelBuildReport, pl.DataFrame]:
    """把单币按月 Parquet 拼成按 (year, month) 分区的全市场面板。

    * 去重：同一 (symbol, timestamp) 保留最后一条；
    * ``prune=True`` 时删除本次构建未覆盖的旧分区，保证面板与本次构建一致。
    """
    t0 = time.perf_counter()
    panel_dir = Path(panel_dir).resolve()
    raw = load_raw_table(raw_root, exchange=exchange, interval=interval)
    df = finalize_panel(raw, start=start, end=end)
    # 区间内被去重掉的行数（区间裁剪掉的不算重复）
    in_range = cast_to_schema(raw)
    if start is not None:
        in_range = in_range.filter(pl.col("timestamp") >= start)
    if end is not None:
        in_range = in_range.filter(pl.col("timestamp") <= end)
    duplicates = in_range.height - in_range.select(pl.struct("symbol", "timestamp").n_unique()).item()
    df = df.with_columns(year=pl.col("timestamp").dt.year(), month=pl.col("timestamp").dt.month())
    written: set[Path] = set()
    for key, part in df.partition_by(["year", "month"], as_dict=True).items():  # type: ignore[assignment]
        year, month = int(key[0]), int(key[1])  # type: ignore[index]
        out = _partition_path(panel_dir, year, month)
        _write_atomic(part.drop("year", "month"), out, compression)
        written.add(out.parent)
    if prune:
        for stale in panel_dir.glob("year=*"):
            for month_dir in stale.glob("month=*"):
                if month_dir not in written:
                    shutil.rmtree(month_dir, ignore_errors=True)
            if not any(stale.iterdir()):
                stale.rmdir()
    first_ts, last_ts = (df["timestamp"].min(), df["timestamp"].max()) if df.height else (None, None)
    report = PanelBuildReport(
        panel_dir=panel_dir,
        n_rows=df.height,
        n_symbols=df["symbol"].n_unique(),
        first_ts=first_ts,
        last_ts=last_ts,
        n_partitions=len(written),
        duplicates_removed=duplicates,
        elapsed_sec=time.perf_counter() - t0,
    )
    if return_frame:
        return report, df.drop("year", "month")
    return report


# --------------------------------------------------------------------------------------
# 体检
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PanelHealth:
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_duplicate_keys: int
    n_invalid_price_rows: int  # close 缺失或 <= 0 的行
    n_zero_volume_rows: int  # 价格有效但成交额为 0 / 缺失的行（停摆小时、下架后的僵尸 K 线）
    n_dead_rows: int  # 最后一根有成交的 K 线之后的行（已下架合约的僵尸 K 线）
    n_dead_symbols: int  # 最后一根有成交的 K 线早于面板终点 7 天以上的合约数
    grid_hours: int  # Σ 各合约首末 K 线之间的小时格数
    missing_rate: float  # 1 - 行数 / 小时格数
    n_symbols_missing_gt_5pct: int
    funding_nonzero_rows: int  # 非零资金费率条数
    per_symbol: pl.DataFrame
    monthly: pl.DataFrame


def panel_health(df: pl.DataFrame, *, missing_warn: float = 0.05) -> PanelHealth:
    """基础数据体检：币种数、时间跨度、缺线率、非零资金费率条数，以及按合约 / 按月的明细。"""
    ts = pl.col("timestamp")
    price_ok = (pl.col("close") > 0).fill_null(False)
    active = price_ok & (pl.col("quote_volume") > 0).fill_null(False)
    has_funding = (pl.col("funding_rate").abs() > 0).fill_null(False)
    last_ts_overall = df.select(ts.max()).item() if df.height else None
    last_active = (
        df.filter(active).group_by("symbol").agg(ts.max().alias("last_active_ts"))
        if df.height
        else pl.DataFrame(schema={"symbol": pl.String, "last_active_ts": df.schema["timestamp"]})
    )
    with_active = df.join(last_active, on="symbol", how="left") if df.height else df
    dead = (
        with_active.filter(ts > pl.col("last_active_ts"))
        .group_by("symbol")
        .agg(pl.len().alias("dead_rows"))
    )
    per_symbol = (
        df.group_by("symbol")
        .agg(
            pl.len().alias("rows"),
            ts.min().alias("first_ts"),
            ts.max().alias("last_ts"),
            ((ts.max() - ts.min()).dt.total_hours() + 1).alias("span_hours"),
            (~price_ok).sum().alias("invalid_price_rows"),
            (price_ok & ~active).sum().alias("zero_volume_rows"),
            has_funding.sum().alias("funding_nonzero_rows"),
        )
        .join(last_active, on="symbol", how="left")
        .join(dead, on="symbol", how="left")
        .with_columns(pl.col("dead_rows").fill_null(0))
        .with_columns(missing_rate=1.0 - pl.col("rows") / pl.col("span_hours"))
        .sort("symbol")
    )
    monthly = (
        df.group_by(ts.dt.year().alias("year"), ts.dt.month().alias("month"))
        .agg(
            pl.len().alias("rows"),
            pl.col("symbol").n_unique().alias("symbols"),
            active.sum().alias("active_rows"),
            has_funding.sum().alias("funding_nonzero_rows"),
        )
        .sort("year", "month")
    )
    # 资金费率覆盖：某月 K 线接近完整（>= 600 根）且有成交的合约里，没有任何非零结算的合约数
    # （月度资金费率归档缺失 / 尚未发布的信号；资金费率只有月度归档，当月数据恒为 0）
    symbol_month = df.filter(active).group_by(
        "symbol", ts.dt.year().alias("year"), ts.dt.month().alias("month")
    ).agg(pl.len().alias("active_rows"), has_funding.any().alias("has_funding"))
    without_funding = (
        symbol_month.filter((pl.col("active_rows") >= 600) & ~pl.col("has_funding"))
        .group_by("year", "month")
        .agg(pl.len().alias("symbols_without_funding"))
    )
    monthly = monthly.join(without_funding, on=["year", "month"], how="left").with_columns(
        pl.col("symbols_without_funding").fill_null(0)
    )
    n_dup = df.height - df.select(pl.struct("symbol", "timestamp").n_unique()).item()
    first_ts = df.select(ts.min()).item() if df.height else None
    last_ts = last_ts_overall
    n_dead_symbols = 0
    if df.height and last_ts is not None:
        stale_before = last_ts - timedelta(days=7)
        n_dead_symbols = int((per_symbol["last_active_ts"] < stale_before).fill_null(False).sum())
    grid_hours = int(per_symbol["span_hours"].sum())
    return PanelHealth(
        n_rows=df.height,
        n_symbols=per_symbol.height,
        first_ts=first_ts,
        last_ts=last_ts,
        n_duplicate_keys=n_dup,
        n_invalid_price_rows=int(df.select((~price_ok).sum()).item()),
        n_zero_volume_rows=int(df.select((price_ok & ~active).sum()).item()),
        n_dead_rows=int(per_symbol["dead_rows"].sum()),
        n_dead_symbols=n_dead_symbols,
        grid_hours=grid_hours,
        missing_rate=1.0 - df.height / float(grid_hours) if df.height else 0.0,
        n_symbols_missing_gt_5pct=int((per_symbol["missing_rate"] > missing_warn).sum()),
        funding_nonzero_rows=int(df.select(has_funding.sum()).item()),
        per_symbol=per_symbol,
        monthly=monthly,
    )


def health_summary_dict(health: PanelHealth) -> dict:
    """体检结论（不含明细表），可直接 JSON 序列化。"""
    out = asdict(health)
    out.pop("per_symbol")
    out.pop("monthly")
    for key in ("first_ts", "last_ts"):
        if out[key] is not None:
            out[key] = out[key].isoformat()
    return out


def _fmt_cell(value: object) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _frame_table(frame: pl.DataFrame, title: str) -> Table:
    table = Table(title=title, box=None)
    for col in frame.columns:
        table.add_column(col, justify="right")
    for row in frame.iter_rows():
        table.add_row(*[_fmt_cell(v) for v in row])
    return table


def render_health_tables(health: PanelHealth, *, top: int = 15) -> list[Table]:
    summary = Table(title="Panel health", box=None)
    summary.add_column("metric")
    summary.add_column("value", justify="right")
    for key, value in health_summary_dict(health).items():
        summary.add_row(key, f"{value:.6f}" if isinstance(value, float) else str(value))
    worst = health.per_symbol.sort("missing_rate", descending=True).select(
        "symbol", "rows", "first_ts", "last_active_ts", "span_hours", "missing_rate", "dead_rows", "zero_volume_rows"
    ).head(top)
    return [summary, _frame_table(worst, f"Symbols with highest missing-bar rate (top {top})"), _frame_table(health.monthly, "Monthly coverage")]


def health_to_markdown(health: PanelHealth, *, top: int = 15) -> str:
    lines = ["# 面板数据体检报告", "", "| metric | value |", "| :--- | ---: |"]
    for key, value in health_summary_dict(health).items():
        lines.append(f"| {key} | {value:.6f} |" if isinstance(value, float) else f"| {key} | {value} |")
    worst = health.per_symbol.sort("missing_rate", descending=True).select(
        "symbol", "rows", "first_ts", "last_active_ts", "span_hours", "missing_rate", "dead_rows", "zero_volume_rows"
    ).head(top)
    for title, frame in ((f"缺线率最高的 {top} 个合约", worst), ("按月覆盖", health.monthly)):
        lines += ["", f"## {title}", "", "| " + " | ".join(frame.columns) + " |", "|" + " ---: |" * frame.width]
        for row in frame.iter_rows():
            lines.append("| " + " | ".join(_fmt_cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"
