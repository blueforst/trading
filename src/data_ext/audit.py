"""任务 1 审计：主仓库现有 ``data/metrics_panel``（1H 聚合面板）对 Binance Vision 5 分钟原始归档的完整性质检。

只读 ``data/metrics_raw/raw/<SYMBOL>/*.zip`` 与 ``data/metrics_panel/``，逐个合约做五件事：

1. **可复现性**：用 :func:`src.data_ext.reader.aggregate_metrics_hourly`（锁定规则的独立重实现）从原始归档重算 1H 面板，
   与现有面板逐键逐列比对——完全一致才说明面板没有算错，同时证明读取层的聚合规则与现有面板同口径；
2. **信息损失**：小时聚合丢掉了多少——持仓量的小时内变化幅度、主动买卖比的小时内方差占比、每小时样本数分布；
3. **时间错位**：``create_time`` 标签的语义（区间开始还是结束）按月统计跨日标签的出现比例，定位 Binance 静默改语义的日期；
   并用主动买卖比与 K 线主动买占比的滞后相关（-2 ~ +2 小时）核对小时对齐；
4. **字段缺失**：6 个指标列在 5 分钟原始行上的空值率按年统计（早期文件大户多空比是空字符串）；
5. **覆盖缺口**：只有多少合约、从哪天开始；与全市场（归档清单）和更早年份的差距在报告层对照。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from ..data.ingest import from_vision_symbol
from .build import metrics_frame
from .parsers import METRIC_COLUMNS, csv_member, parse_metrics_csv
from .reader import HOURLY_SCHEMA, aggregate_metrics_hourly
from .util import connect

UTC = timezone.utc
PANEL_COLUMNS: tuple[str, ...] = tuple(name for name in HOURLY_SCHEMA if name not in ("timestamp", "symbol"))
DAY_MS = 86_400_000


@dataclass
class SymbolAudit:
    symbol: str
    n_files: int = 0
    n_raw_rows: int = 0
    n_outside_window: int = 0  # (H+1):00:00 样本：不计入小时 H（归入下一小时）
    n_duplicates_removed: int = 0
    n_panel_rows: int = 0
    n_rebuilt_rows: int = 0
    n_only_panel: int = 0
    n_only_rebuilt: int = 0
    n_common: int = 0
    mismatches: dict[str, int] = field(default_factory=dict)  # 列 → 取值不一致的键数
    # 标签语义（按文件）
    n_files_next_day_label: int = 0  # 含「次日 00:00:00」标签的文件 → create_time 记的是区间结束
    n_files_without_own_midnight: int = 0  # 缺「当日 00:00:00」标签的文件 → create_time 记的是区间开始
    n_off_grid: int = 0  # create_time 不落在 5 分钟整点上的行数
    first_ts: str | None = None
    last_ts: str | None = None
    # 空值与小时聚合的信息损失（在 5 分钟行上统计）
    null_rows: dict[str, int] = field(default_factory=dict)
    rows_by_year: dict[int, int] = field(default_factory=dict)
    oi_rel_move_sum: float = 0.0  # Σ |末值 − 首值| / 末值（小时内持仓量相对变化）
    oi_rel_move_n: int = 0
    oi_rel_move_gt1pct: int = 0
    taker_within_ss: float = 0.0  # Σ 小时内方差 × (n − 1)
    taker_between_ss: float = 0.0  # Σ 小时均值绕全天均值的平方偏差 × n
    taker_n: int = 0


def read_existing_panel(panel_dir: str | Path) -> pl.DataFrame:
    """现有 1H metrics 面板（``year=*/month=*/part.parquet``），统一成 Schema 类型、按 ``(symbol, timestamp)`` 升序。"""
    files = sorted(Path(panel_dir).glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到现有 metrics 面板：{panel_dir}")
    frame = pl.concat([pl.read_parquet(path) for path in files], how="vertical")
    return frame.select([pl.col(name).cast(dtype) for name, dtype in HOURLY_SCHEMA.items()]).sort(["symbol", "timestamp"])


def _file_facts(frame: pl.DataFrame, day: str) -> dict[str, Any]:
    """一个日度归档的标签事实：是否含次日 00:00、是否缺当日 00:00、有多少行不在 5 分钟整点上。"""
    ms = frame["create_time_ms"]
    own_midnight = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    return {
        "day": day, "n_rows": frame.height,
        "next_day_label": int((ms == own_midnight + DAY_MS).any()),
        "own_midnight": int((ms == own_midnight).any()),
        "off_grid": int((ms % 300_000 != 0).sum()),
    }


def audit_symbol(
    raw_dir: Path, vision_symbol: str, panel: pl.DataFrame,
) -> tuple[SymbolAudit, list[dict[str, Any]], pl.Series, pl.DataFrame]:
    """一个合约：重算 1H 面板并与现有面板比对，同时累计信息损失 / 标签语义 / 空值统计。

    返回 ``(审计结果, 逐文件标签事实, 逐小时的持仓量相对变化, 重算的 1H 面板)``。
    """
    symbol = from_vision_symbol(vision_symbol, "USDT") or vision_symbol
    audit = SymbolAudit(symbol=symbol)
    paths = sorted(raw_dir.glob("*.zip"))
    existing = panel.filter(pl.col("symbol") == symbol) if panel.height else panel

    def read(path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
        frame, _ = parse_metrics_csv(csv_member(path.read_bytes()))
        facts = _file_facts(frame, path.name[-14:-4])
        return metrics_frame(frame, symbol, path.name[-14:-4]), facts  # 转成与 metrics_5m 分区相同的 Schema 再聚合

    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(read, paths))
    five = pl.concat([frame for frame, _ in parts], how="vertical")
    facts = [item for _, item in parts]
    audit.n_files, audit.n_raw_rows = len(parts), five.height
    rebuilt, agg = aggregate_metrics_hourly(five)
    audit.n_outside_window, audit.n_duplicates_removed = agg["n_outside_window"], agg["n_duplicates_removed"]
    audit.n_rebuilt_rows = rebuilt.height
    audit.first_ts = five["create_time"].min().isoformat() if five.height else None
    audit.last_ts = five["create_time"].max().isoformat() if five.height else None
    _compare(audit, existing, rebuilt)
    _label_semantics(audit, facts)
    moves = _nulls_and_loss(audit, five)
    return audit, facts, moves, rebuilt


def _compare(audit: SymbolAudit, existing: pl.DataFrame, rebuilt: pl.DataFrame) -> None:
    """现有面板与重算面板逐键比对；两边都有的键再逐列比对（``null`` 对 ``null`` 算一致）。"""
    audit.n_panel_rows = existing.height
    joined = existing.with_columns(pl.lit(True).alias("_in_panel")).join(
        rebuilt.with_columns(pl.lit(True).alias("_in_rebuilt")), on=["symbol", "timestamp"], how="full", coalesce=True, suffix="_rebuilt"
    )
    audit.n_only_panel = joined.filter(pl.col("_in_rebuilt").is_null()).height
    audit.n_only_rebuilt = joined.filter(pl.col("_in_panel").is_null()).height
    both = joined.filter(pl.col("_in_panel").is_not_null() & pl.col("_in_rebuilt").is_not_null())
    audit.n_common = both.height
    for name in PANEL_COLUMNS:
        left, right = pl.col(name), pl.col(name + "_rebuilt")
        same = ((left == right) | (left.is_null() & right.is_null())).fill_null(False)
        audit.mismatches[name] = int(both.select((~same).sum()).item())


def _label_semantics(audit: SymbolAudit, facts: list[dict[str, Any]]) -> None:
    """按文件累计标签事实：含「次日 00:00:00」= 区间结束语义；缺「当日 00:00:00」= 区间开始语义。"""
    audit.n_files_next_day_label += sum(item["next_day_label"] for item in facts)
    audit.n_files_without_own_midnight += sum(1 - item["own_midnight"] for item in facts)
    audit.n_off_grid += sum(item["off_grid"] for item in facts)


def _nulls_and_loss(audit: SymbolAudit, five: pl.DataFrame) -> pl.Series:
    """空值率、按年行数，以及小时聚合丢掉的信息（持仓量小时内变化、主动买卖比小时内方差）；返回逐小时的持仓量相对变化。"""
    audit.null_rows = {name: int(five[name].is_null().sum()) for name in METRIC_COLUMNS}
    audit.rows_by_year = {int(year): int(n) for year, n in five.group_by(pl.col("create_time").dt.year().alias("_year")).len().sort("_year").iter_rows()}
    hour = pl.col("create_time").dt.truncate("1h")
    in_window = five.filter((pl.col("create_time") - hour) <= timedelta(minutes=55))  # 与 1H 面板相同的 [H:00, H:55] 窗口
    oi, taker = pl.col("sum_open_interest"), pl.col("sum_taker_long_short_vol_ratio")
    per_hour = in_window.select(
        hour.alias("_hour"),
        pl.when(oi > 0).then(oi).alias("_oi"),
        pl.when(taker.is_not_null() & taker.is_finite() & (taker > 0)).then(taker).alias("_taker"),
    ).group_by("_hour").agg(
        pl.col("_oi").drop_nulls().first().alias("first"), pl.col("_oi").drop_nulls().last().alias("last"), pl.col("_oi").is_not_null().sum().alias("n"),
        pl.col("_taker").mean().alias("tk_mean"), pl.col("_taker").std().alias("tk_std"), pl.col("_taker").is_not_null().sum().alias("tk_n"),
    )
    with_move = per_hour.filter(pl.col("n") >= 2)
    moves = ((with_move["last"] - with_move["first"]).abs() / with_move["last"]).filter(with_move["last"] > 0)
    audit.oi_rel_move_sum, audit.oi_rel_move_n = float(moves.sum()) if moves.len() else 0.0, moves.len()
    audit.oi_rel_move_gt1pct = int((moves > 0.01).sum())
    hours = per_hour.filter(pl.col("tk_n") >= 2)
    if hours.height:
        weights = hours["tk_n"].cast(pl.Float64)
        overall = float((hours["tk_mean"] * weights).sum() / weights.sum())
        audit.taker_within_ss = float(((hours["tk_std"] ** 2) * (hours["tk_n"] - 1)).sum())
        audit.taker_between_ss = float((weights * (hours["tk_mean"] - overall) ** 2).sum())
        audit.taker_n = int(hours["tk_n"].sum())
    return moves


@dataclass
class PanelAuditReport:
    generated_at: str
    panel_dir: str
    raw_dir: str
    n_symbols_panel: int
    n_symbols_audited: int
    n_panel_rows: int
    n_rebuilt_rows: int
    n_common: int
    n_only_panel: int
    n_only_rebuilt: int
    mismatches: dict[str, int]
    n_files: int
    n_raw_rows: int
    n_outside_window: int
    n_duplicates_removed: int
    files_next_day_label: int
    files_without_own_midnight: int
    rows_off_grid: int
    null_rows: dict[str, int]
    rows_by_year: dict[str, int]
    first_ts: str | None
    last_ts: str | None
    oi_move_mean: float | None
    oi_move_p50: float | None
    oi_move_p95: float | None
    oi_move_gt1pct_share: float | None
    taker_within_variance_share: float | None
    monthly_labels: list[dict[str, Any]]
    lag_correlations: dict[str, dict[str, float]]
    elapsed_sec: float

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["exact_match"] = self.exact_match
        return out

    @property
    def exact_match(self) -> bool:
        """重算面板与现有面板逐键逐列完全一致。"""
        return self.n_only_panel == 0 and self.n_only_rebuilt == 0 and not any(self.mismatches.values())
LAG_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT", "1000PEPEUSDT")
LAGS: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)


def alignment_lag_check(
    kline_panel_dir: str | Path, hourly_by_symbol: dict[str, pl.DataFrame], *, threads: int = 4,
) -> dict[str, dict[str, float | None]]:
    """时间对齐核对：metrics 的小时主动买卖比对 K 线主动买占比（主动买额 / 主动卖额）在 -3 ~ +3 小时滞后下的相关系数。

    两边都是小时粒度，相关系数在 lag 0 最大才说明 ``create_time`` 的小时与 K 线 ``open_time`` 对齐。
    """
    files = sorted(Path(kline_panel_dir).glob("year=*/month=*/*.parquet"))
    if not files or not hourly_by_symbol:
        return {}
    names = [from_vision_symbol(name, "USDT") or name for name in hourly_by_symbol]
    paths = ", ".join("'" + path.resolve().as_posix() + "'" for path in files)
    con = connect(threads)
    try:
        klines: pl.DataFrame = pl.from_arrow(con.sql(  # type: ignore[assignment]
            f"select symbol, timestamp, taker_buy_quote_volume, quote_volume from read_parquet([{paths}]) "
            f"where symbol in ({', '.join(repr(name) for name in names)}) and quote_volume > 0 "
            "and taker_buy_quote_volume > 0 and taker_buy_quote_volume < quote_volume"
        ).arrow())
    finally:
        con.close()
    klines = klines.select(
        "symbol", pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        (pl.col("taker_buy_quote_volume") / (pl.col("quote_volume") - pl.col("taker_buy_quote_volume"))).alias("buy_ratio"),
    )
    out: dict[str, dict[str, float | None]] = {}
    for vision, hourly in hourly_by_symbol.items():
        symbol = from_vision_symbol(vision, "USDT") or vision
        bars, metrics = klines.filter(pl.col("symbol") == symbol), hourly.filter(pl.col("symbol") == symbol)
        correlations: dict[str, float | None] = {}
        for lag in LAGS:
            joined = metrics.select("timestamp", pl.col("taker_ls_vol_ratio")).join(
                bars.select((pl.col("timestamp") + pl.duration(hours=lag)).alias("timestamp"), "buy_ratio"), on="timestamp", how="inner"
            ).drop_nulls()
            correlations[str(lag)] = (
                float(joined.select(pl.corr("taker_ls_vol_ratio", "buy_ratio")).item()) if joined.height > 100 else None
            )
        out[vision] = correlations
    return out


def run_panel_audit(
    raw_root: str | Path, panel_dir: str | Path, *, log: Any = print, kline_panel_dir: str | Path | None = None,
    symbols: list[str] | None = None,
) -> PanelAuditReport:
    """审计现有 1H metrics 面板：逐合约重算比对 + 信息损失 + 标签语义 + 空值；``kline_panel_dir`` 给出时另做滞后对齐核对。"""
    t0 = time.perf_counter()
    raw_root, panel_dir = Path(raw_root), Path(panel_dir)
    panel = read_existing_panel(panel_dir)
    dirs = sorted(path for path in raw_root.iterdir() if path.is_dir() and path.name.endswith("USDT"))
    if symbols is not None:
        dirs = [path for path in dirs if path.name in symbols]
    totals = SymbolAudit(symbol="TOTAL")
    facts_all: list[dict[str, Any]] = []
    moves_all: list[pl.Series] = []
    nulls: dict[str, int] = defaultdict(int)
    rows_by_year: dict[int, int] = defaultdict(int)
    hourly_for_lag: dict[str, pl.DataFrame] = {}
    first = last = None
    oi_gt, within, between = 0, 0.0, 0.0
    for done, folder in enumerate(dirs, 1):
        audit, facts, moves, rebuilt = audit_symbol(folder, folder.name, panel)
        for name in ("n_files", "n_raw_rows", "n_outside_window", "n_duplicates_removed", "n_panel_rows", "n_rebuilt_rows", "n_common",
                     "n_only_panel", "n_only_rebuilt", "n_files_next_day_label", "n_files_without_own_midnight", "n_off_grid", "oi_rel_move_n"):
            setattr(totals, name, getattr(totals, name) + getattr(audit, name))
        for name, count in audit.mismatches.items():
            totals.mismatches[name] = totals.mismatches.get(name, 0) + count
        for name, count in audit.null_rows.items():
            nulls[name] += count
        for year, count in audit.rows_by_year.items():
            rows_by_year[year] += count
        facts_all.extend(facts)
        if moves.len():
            moves_all.append(moves)
        totals.oi_rel_move_sum += audit.oi_rel_move_sum
        oi_gt += audit.oi_rel_move_gt1pct
        within, between = within + audit.taker_within_ss, between + audit.taker_between_ss
        if folder.name in LAG_SYMBOLS:
            hourly_for_lag[folder.name] = rebuilt
        first = min(first, audit.first_ts) if first and audit.first_ts else (first or audit.first_ts)
        last = max(last, audit.last_ts) if last and audit.last_ts else (last or audit.last_ts)
        if done % 25 == 0 or done == len(dirs):
            log(f"[audit] {done}/{len(dirs)} 个合约：原始 {totals.n_raw_rows:,} 行，重算 {totals.n_rebuilt_rows:,} 行，"
                f"仅现有面板 {totals.n_only_panel:,}、仅重算 {totals.n_only_rebuilt:,}")
    moves = pl.concat(moves_all) if moves_all else pl.Series(dtype=pl.Float64)
    month = pl.col("day").str.slice(0, 7)
    labels = (
        pl.DataFrame(facts_all, schema={"day": pl.String, "n_rows": pl.Int64, "next_day_label": pl.Int32, "own_midnight": pl.Int32,
                                        "off_grid": pl.Int64}, orient="row")
        .group_by(month.alias("month")).agg(
            pl.len().alias("n_files"), pl.col("next_day_label").sum().alias("n_next_day_label"),
            (1 - pl.col("own_midnight")).sum().alias("n_without_own_midnight"), pl.col("n_rows").mean().alias("mean_rows"),
            pl.col("off_grid").sum().alias("rows_off_grid"),
        ).sort("month").to_dicts() if facts_all else []
    )
    lag = alignment_lag_check(kline_panel_dir, hourly_for_lag) if kline_panel_dir else {}
    variance = within + between
    return PanelAuditReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"), panel_dir=str(panel_dir), raw_dir=str(raw_root),
        n_symbols_panel=panel["symbol"].n_unique(), n_symbols_audited=len(dirs), n_panel_rows=totals.n_panel_rows,
        n_rebuilt_rows=totals.n_rebuilt_rows, n_common=totals.n_common, n_only_panel=totals.n_only_panel,
        n_only_rebuilt=totals.n_only_rebuilt, mismatches=dict(totals.mismatches), n_files=totals.n_files, n_raw_rows=totals.n_raw_rows,
        n_outside_window=totals.n_outside_window, n_duplicates_removed=totals.n_duplicates_removed,
        files_next_day_label=totals.n_files_next_day_label, files_without_own_midnight=totals.n_files_without_own_midnight,
        rows_off_grid=totals.n_off_grid, null_rows=dict(nulls),
        rows_by_year={str(year): count for year, count in sorted(rows_by_year.items())}, first_ts=first, last_ts=last,
        oi_move_mean=float(moves.mean()) if moves.len() else None,
        oi_move_p50=float(moves.quantile(0.5)) if moves.len() else None,
        oi_move_p95=float(moves.quantile(0.95)) if moves.len() else None,
        oi_move_gt1pct_share=oi_gt / totals.oi_rel_move_n if totals.oi_rel_move_n else None,
        taker_within_variance_share=within / variance if variance > 0 else None,
        monthly_labels=labels, lag_correlations=lag, elapsed_sec=time.perf_counter() - t0,
    )
