"""【支柱 C · 数据层】Binance Vision 永续 5 分钟 ``metrics``：候选发现、下载、去重、严格因果的 1H 聚合、按月分区面板与体检
（docs/PHASE6_TRI_PILLAR_SPEC.md 2.1 ~ 2.3）。

本模块只做数据接入与落盘，不含任何策略参数；支柱 C 的币池与信号（:mod:`src.oi_rev.universe` / :mod:`src.oi_rev.signals`）
只读这里构建好的面板。``metrics`` 在 Binance Vision **只有日度归档**（没有月度归档），``kline_data`` 不提供这一类数据，
所以这里用标准库 ``urllib`` 直接取
``https://data.binance.vision/data/futures/um/daily/metrics/{RAW}/{RAW}-metrics-YYYY-MM-DD.zip``
（重试与代理沿用共享底座 :mod:`src.data.ingest` 的 ``http_get`` / ``build_opener``）。

因果候选币池裁剪（控制下载规模）
--------------------------------
全市场 671 个合约 × 1,491 天约 100 万次请求，既不必要也容易触发限流。:func:`candidate_symbols` 扫描现有永续面板
``data/panel``，取“每个月初 30 日 ADV 排名前 30 且上市满 180 天”的合约并上“全期累计 ADV 前 60”的合约作为下载清单；
前者与 :mod:`src.oi_rev.universe` 的月度币池共用同一个 :class:`src.oi_rev.universe.SymbolHistory`，所以是每一期 Top 20 币池的
严格超集。各合约的下载日期再按它在永续面板里的首末有效 K 线裁剪（自动跳过上线前 / 下架后没有归档的日期）。

``create_time`` 的已知陷阱与锁定的防泄露聚合规则
------------------------------------------------
UM 永续 ``metrics`` CSV 的列：``create_time, symbol, sum_open_interest, sum_open_interest_value,
count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio``。
Binance 在 **2026-06-25** 前后静默更改过 ``create_time`` 的语义（区间结束时间 ↔ 区间开始时间，binance-public-data#491）。
规格书 2.2 为此锁定以下规则，把 5 分钟样本聚合成 1H 面板（``timestamp = H:00:00 UTC`` 表示 ``[H:00, H+1:00)``）：

1. **去重**：按 ``(symbol, create_time)`` 去重——同一标签跨日重复出现时，保留**有效列更多**且**靠后**的那一行
   （先按文件日期、再按文件内行号；日度文件里的行序并不稳定，不能依赖文件顺序）；
2. **严格剔除整点上界**：小时 ``H`` 只允许使用 ``create_time`` 落在 ``[H:00:00, H:55:00]``（``minute <= 55`` 且属于该小时）的样本，
   **绝不使用 ``(H+1):00:00`` 的样本**。这样一来，无论 ``create_time`` 记的是区间开始还是区间结束，小时 ``H`` 聚合出的全部指标
   都在 ``H+1:00:00`` 决策时刻之前 100% 已发生，零未来信息泄露；
3. **聚合**：``oi_contracts`` / ``oi_value_usd`` / ``top_ls_acc_ratio`` / ``top_ls_pos_ratio`` / ``all_ls_acc_ratio`` 取窗口内
   **最后一个非空有效值**（OI 两列 ``> 0``，比值列有限且 ``> 0``；空字符串 ``""`` 记缺失），``taker_ls_vol_ratio`` 取有效值的
   **算术均值**，``n_samples_5m`` 是窗口内有效 5 分钟样本条数（正常为 11 或 12）。

实现前用真实归档核对过的事实（2026-12-12 抽样 BTC / ETH / SOL / DOGE / 1000PEPE / BNB / XRP，覆盖 2022-11 ~ 2026-12）：
每个日度文件 1 行表头 + 288 行，标签 ``00:00:00 ~ 23:55:00`` 全部带当日日期，``create_time`` 是 **UTC** 且与 K 线面板的
小时对齐（主动买卖量比与 1H K 线 taker 比的相关系数 0.77 ~ 0.81，平移 ±8 小时后≈0）；文件内行序时乱时顺，
``00:00:00`` 那一行常排在最后一行；早期文件里大户多空比两列是空字符串 ``""``。体检报告如实记录全程与边界前后的这些统计。

面板 Schema（列名与类型）
------------------------
=========================  ======================  ============================================
列名                       类型                     说明
=========================  ======================  ============================================
``timestamp``              ``Datetime(ms, UTC)``    1H 小时开盘时间（UTC 整点）
``symbol``                 ``Utf8``                 统一合约符号（如 ``BTC/USDT:USDT``）
``oi_contracts``           ``Float64``              币本位持仓量（``sum_open_interest``，剔除币价涨跌干扰）
``oi_value_usd``           ``Float64``              U 本位持仓名义价值（``sum_open_interest_value``）
``top_ls_acc_ratio``       ``Float64``              大户账户数多空比（``count_toptrader_long_short_ratio``）
``top_ls_pos_ratio``       ``Float64``              大户持仓位多空比（``sum_toptrader_long_short_ratio``）
``all_ls_acc_ratio``       ``Float64``              全账户多空比（``count_long_short_ratio``）
``taker_ls_vol_ratio``     ``Float64``              主动买 / 卖量比（``sum_taker_long_short_vol_ratio``），小时均值
``n_samples_5m``           ``UInt16``               该小时有效 5 分钟样本条数
=========================  ======================  ============================================

落盘布局：``<metrics_panel_dir>/year=YYYY/month=MM/part.parquet``，每个分区内按 ``(timestamp, symbol)`` 升序。
只有至少一条有效样本的小时才有行（行存在即 ``oi_contracts > 0``）；缺线不补行。

合成数据 :func:`synthetic_archives` / :func:`make_synthetic_metrics`
-------------------------------------------------------------------
离线生成与真实面板结构一致的数据，供 ``--smoke-test`` 与单元测试秒级运行：前者直接写出日度 zip（行序打乱，并埋入
跨日重复的 ``00:00:00`` 标签与 ``(H+1):00:00`` 的极端值），后者由合成永续面板派生 1H metrics（币本位持仓量跟随“杠杆流”，
价格急跌时出清、急涨时拥挤）。
"""
from __future__ import annotations

import io
import json
import operator
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from functools import reduce
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from ..config import UTC, get_section, parse_utc, resolve_path
from ..data.ingest import build_opener, from_vision_symbol, http_get, to_vision_symbol
from .universe import SymbolHistory, is_valid_kline, month_floor, month_starts

METRICS_URL = "https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{day}.zip"
METRIC_COLUMNS: tuple[str, ...] = (
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
)
# CSV 列 → 面板列
COLUMN_MAP: dict[str, str] = {
    "sum_open_interest": "oi_contracts",
    "sum_open_interest_value": "oi_value_usd",
    "count_toptrader_long_short_ratio": "top_ls_acc_ratio",
    "sum_toptrader_long_short_ratio": "top_ls_pos_ratio",
    "count_long_short_ratio": "all_ls_acc_ratio",
    "sum_taker_long_short_vol_ratio": "taker_ls_vol_ratio",
}
VALUE_COLUMNS: tuple[str, ...] = tuple(COLUMN_MAP.values())
LAST_VALUE_COLUMNS: tuple[str, ...] = tuple(name for name in VALUE_COLUMNS if name != "taker_ls_vol_ratio")
MEAN_VALUE_COLUMNS: tuple[str, ...] = ("taker_ls_vol_ratio",)
METRICS_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    **{name: pl.Float64 for name in VALUE_COLUMNS},
    "n_samples_5m": pl.UInt16,
}
METRICS_COLUMNS: list[str] = list(METRICS_SCHEMA)
PARTITION_FILE = "part.parquet"
STATUS_FILENAME = "metrics_status.json"
RAW_SUBDIR = "raw"
FILE_STATS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "day": pl.Int32, "n_rows": pl.Int64, "n_rows_other_date": pl.Int64, "time_sorted": pl.Boolean,
}
MINUTE_MS = 60_000
HOUR_MS = 3_600_000
WINDOW_LAST_MINUTE = 55  # 防泄露窗口 [H:00, H:55] 的最后一分钟（含）
BOUNDARY_DATE = "2026-06-25"  # Binance 静默更改 create_time 语义的日期
BOUNDARY_WEEK = timedelta(days=7)
DAY_RE = re.compile(r"-(\d{4})-(\d{2})-(\d{2})\.zip$")
Fetch = Callable[[str, int], bytes | None]  # 取一个日度归档；404（归档不存在）返回 None
RawReader = Callable[[Path], tuple[pl.DataFrame, dict[str, Any]]]


# --------------------------------------------------------------------------------------
# 符号与日期
# --------------------------------------------------------------------------------------
def vision_symbol(symbol: str) -> str:
    """统一合约符号 ``BTC/USDT:USDT`` → 归档目录名 ``BTCUSDT``。"""
    return to_vision_symbol(symbol)


def zip_name(raw_symbol: str, day: date) -> str:
    return f"{raw_symbol}-metrics-{day.isoformat()}.zip"


def zip_day(path: Path) -> date | None:
    """日度归档文件名里的日期（``BTCUSDT-metrics-2025-01-15.zip`` → ``2025-01-15``）；对不上返回 None。"""
    match = DAY_RE.search(path.name)
    return date(int(match.group(1)), int(match.group(2)), int(match.group(3))) if match else None


def zip_path(raw_root: str | Path, raw_symbol: str, day: date) -> Path:
    return Path(raw_root) / RAW_SUBDIR / raw_symbol / zip_name(raw_symbol, day)


def day_range(start: date, end: date) -> list[date]:
    """``[start, end]``（含两端）的全部自然日。"""
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)] if end >= start else []


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricsConfig:
    output_dir: Path  # 体检明细，不入库
    reports_dir: Path  # 体检汇总，随代码入库
    perp_panel_dir: Path
    metrics_panel_dir: Path
    raw_root: Path  # 日度 zip 归档（raw/<SYMBOL>/）与断点状态 metrics_status.json
    start: date  # 下载起点（自然日，含）
    end: date  # 下载终点（自然日，含）
    min_list_bars: int
    adv_window_bars: int
    monthly_top_n: int
    full_top_n: int
    boundary_date: date
    proxy: str | None
    timeout_sec: int
    max_workers: int
    force: bool
    max_attempts: int


METRICS_RUN_KEYS = frozenset({"output_dir", "reports_dir"})
METRICS_DATA_KEYS = frozenset({
    "perp_panel_dir", "metrics_panel_dir", "raw_root", "start", "end", "min_list_bars", "adv_window_bars", "monthly_top_n",
    "full_top_n", "boundary_date", "ingest",
})
METRICS_INGEST_KEYS = frozenset({"proxy", "timeout_sec", "max_workers", "force", "max_attempts"})
METRICS_CONFIG_KEYS = (
    ("配置顶层", None, frozenset({"run", "data"})), ("run", None, METRICS_RUN_KEYS), ("data", None, METRICS_DATA_KEYS),
)


def _reject_unknown(section: dict[str, Any], name: str, allowed: frozenset[str]) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"{name} 含不认识的键: {unknown}（只允许 {sorted(allowed)}；数据底座配置不得出现 macro 段或改写口径的键）")


def load_metrics_config(
    cfg: dict[str, Any], *, proxy: str | None = None, force: bool | None = None, max_workers: int | None = None
) -> MetricsConfig:
    """把 ``configs/metrics.yaml`` 解析成参数对象；``proxy`` / ``force`` / ``max_workers`` 是命令行覆盖值。

    只接受数据接入与落盘路径这两类键：出现 ``macro`` 段或任何其他不认识的键一律报错，防止有人借数据底座配置改写口径。"""
    _reject_unknown(cfg, "配置顶层", frozenset({"run", "data"}))
    run = get_section(cfg, "run", default={}) or {}
    data = get_section(cfg, "data", default={}) or {}
    _reject_unknown(run, "run", METRICS_RUN_KEYS)
    _reject_unknown(data, "data", METRICS_DATA_KEYS)
    ingest = get_section(data, "ingest", default={}) or {}
    _reject_unknown(ingest, "data.ingest", METRICS_INGEST_KEYS)

    def to_date(value: Any, name: str) -> date:
        ts = parse_utc(value)
        if ts is None:
            raise ValueError(f"配置缺少 data.{name}")
        return ts.date()

    start, end = to_date(data.get("start"), "start"), to_date(data.get("end"), "end")
    if end < start:
        raise ValueError("data.end 不能早于 data.start")
    for key in ("min_list_bars", "adv_window_bars", "monthly_top_n", "full_top_n"):
        if int(data.get(key, 1)) < 1:
            raise ValueError(f"data.{key} 必须 >= 1")
    resolved_proxy = proxy if proxy is not None else ingest.get("proxy")
    return MetricsConfig(
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports")),
        perp_panel_dir=resolve_path(data.get("perp_panel_dir", "data/panel")),
        metrics_panel_dir=resolve_path(data.get("metrics_panel_dir", "data/metrics_panel")),
        raw_root=resolve_path(data.get("raw_root", "data/metrics_raw")),
        start=start,
        end=end,
        min_list_bars=int(data.get("min_list_bars", 4320)),
        adv_window_bars=int(data.get("adv_window_bars", 720)),
        monthly_top_n=int(data.get("monthly_top_n", 30)),
        full_top_n=int(data.get("full_top_n", 60)),
        boundary_date=to_date(data.get("boundary_date", BOUNDARY_DATE), "boundary_date"),
        proxy=resolved_proxy or None,
        timeout_sec=int(ingest.get("timeout_sec", 60)),
        max_workers=int(max_workers or ingest.get("max_workers", 8)),
        force=bool(ingest.get("force", False) if force is None else force),
        max_attempts=max(1, int(ingest.get("max_attempts", 3))),
    )


# --------------------------------------------------------------------------------------
# 候选发现
# --------------------------------------------------------------------------------------
def candidate_symbols(
    panel: pl.DataFrame, *, start: datetime, end: datetime, min_list_bars: int = 4320, adv_window_bars: int = 720,
    monthly_top_n: int = 30, full_top_n: int = 60,
) -> pl.DataFrame:
    """因果候选成熟币清单：``(symbol, raw_symbol, first_ts, last_ts, n_months_top, full_adv_usd, via_monthly, via_full)``。

    * ``via_monthly``：在窗口 ``[start, end]`` 内任一个月初，按 30 日 ADV 排名前 ``monthly_top_n`` 且上市满 ``min_list_bars``
      根有效 K 线（口径与支柱 C 的月度币池完全相同，所以这是每一期 Top 20 币池的严格超集）；
    * ``via_full``：全期累计 ADV（全部 1H 行成交额之和 / 行数 × 24）前 ``full_top_n``。
    ``first_ts`` / ``last_ts`` 是各合约首末有效 K 线的时刻，用来裁剪下载日期。
    """
    history = SymbolHistory(panel, adv_window_bars=adv_window_bars)
    hits: dict[str, int] = {}
    for stamp in month_starts(start, end):
        snapshot = (
            history.at(stamp - timedelta(hours=1)).filter(pl.col("n_valid_bars_cum") >= min_list_bars)
            .sort(["adv_usd", "symbol"], descending=[True, False]).head(monthly_top_n)
        )
        for symbol in snapshot["symbol"].to_list():
            hits[symbol] = hits.get(symbol, 0) + 1
    span = history.valid.group_by("symbol").agg(
        pl.col("timestamp").min().alias("first_ts"), pl.col("timestamp").max().alias("last_ts")
    )
    full = panel.group_by("symbol").agg(
        (pl.col("quote_volume").fill_null(0.0).sum() / pl.len() * 24.0).alias("full_adv_usd")
    ).sort(["full_adv_usd", "symbol"], descending=[True, False]).with_columns(via_full=pl.int_range(pl.len()) < full_top_n)
    months_top = (
        pl.col("symbol").replace_strict(hits, default=None, return_dtype=pl.Int64).fill_null(0) if hits else pl.lit(0, dtype=pl.Int64)
    )
    return (
        span.join(full, on="symbol", how="left")
        .with_columns(months_top.alias("n_months_top"), pl.col("via_full").fill_null(False))
        .with_columns((pl.col("n_months_top") > 0).alias("via_monthly"))
        .filter(pl.col("via_monthly") | pl.col("via_full"))
        .with_columns(pl.col("symbol").map_elements(vision_symbol, return_dtype=pl.String).alias("raw_symbol"))
        .sort("symbol")
        .select("symbol", "raw_symbol", "first_ts", "last_ts", "n_months_top", "full_adv_usd", "via_monthly", "via_full")
    )


# --------------------------------------------------------------------------------------
# 解析：日度归档 → 5 分钟行
# --------------------------------------------------------------------------------------
def _read_raw_csv(raw: bytes | str) -> pl.DataFrame:
    """全部列按字符串读入（空字符串记缺失；允许残缺行），并记下文件内行号 ``_row``。"""
    frame = pl.read_csv(
        raw, has_header=False, infer_schema=False, truncate_ragged_lines=True, missing_columns="insert", quote_char='"',
        raise_if_empty=False,
    )
    if frame.height == 0:
        raise ValueError("metrics 归档是空文件")
    return frame.with_columns(_row=pl.int_range(pl.len(), dtype=pl.Int64))


def _rows_with_file_order(frame: pl.DataFrame, symbol: str) -> pl.DataFrame:
    """字符串表 → 5 分钟行 ``(symbol, create_time, *VALUE_COLUMNS, _row)``，保持文件内行序；``create_time`` 解析不了的行丢弃。

    列按表头名映射；没有表头时按官方列顺序（:data:`METRIC_COLUMNS`）。``create_time`` 先按日期时间字符串解析（自行推断格式，
    按 UTC 解释），解析不了的行再按数字纪元（13 位毫秒 / 10 位秒）处理。
    """
    if str(frame[0, 0]).lstrip("\ufeff").strip().lower() == METRIC_COLUMNS[0]:
        names = [str(value).lstrip("\ufeff").strip() for value in frame.row(0)]
        frame = frame.slice(1)
    else:
        names = list(METRIC_COLUMNS)
    index = {name: position for position, name in enumerate(names)}
    if METRIC_COLUMNS[0] not in index or index[METRIC_COLUMNS[0]] >= frame.width:
        raise ValueError(f"metrics 归档缺少 {METRIC_COLUMNS[0]} 列")

    def column(name: str) -> pl.Expr:
        if name in index and index[name] < frame.width:
            return pl.col(frame.columns[index[name]]).cast(pl.String)
        return pl.lit(None, dtype=pl.String)

    text = column(METRIC_COLUMNS[0]).str.strip_chars()
    try:  # 首个非空值不是日期时间（如纯数字纪元）时格式推断失败，整列退化为数字分支
        stamps = text.str.to_datetime(time_zone="UTC", strict=False).cast(pl.Datetime("ms", "UTC")).dt.epoch("ms")
    except Exception:
        stamps = pl.lit(None, dtype=pl.Int64)
    number = text.cast(pl.Float64, strict=False)
    epoch = pl.when(number > 1e11).then(number).otherwise(number * 1000.0).cast(pl.Int64, strict=False)
    return (
        frame.select(
            pl.lit(symbol, dtype=pl.String).alias("symbol"),
            pl.coalesce(stamps, epoch).alias("create_time"),
            *[column(csv_name).cast(pl.Float64, strict=False).alias(name) for csv_name, name in COLUMN_MAP.items()],
            "_row",
        )
        .filter(pl.col("create_time").is_not_null())
    )


def parse_metrics_csv(raw: bytes | str, *, symbol: str) -> pl.DataFrame:
    """一个日度归档里的 CSV → 5 分钟行 ``(symbol, create_time, *VALUE_COLUMNS)``（按 ``create_time`` 升序）。

    ``create_time`` 是 UTC 纪元毫秒；全部列先按字符串读入再转浮点；不做去重与聚合。下载后先用它解析校验，坏文件不落盘。
    """
    return _rows_with_file_order(_read_raw_csv(raw), symbol).drop("_row").sort("create_time")


def csv_from_zip(blob: bytes) -> bytes:
    """日度归档（zip 字节）里唯一的 CSV 成员的原始字节；不是 zip 或没有成员时抛 ``zipfile.BadZipFile``。"""
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")] or archive.namelist()
        if not members:
            raise zipfile.BadZipFile("归档里没有文件")
        return archive.read(members[0])


def read_metrics_zip(path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """读取一个日度归档：返回 5 分钟行（按 ``create_time`` 升序，带文件日期 ``_day`` 与文件内行号 ``_row``）与该文件的一行体检统计。

    统一符号取自归档目录名（``BTCUSDT`` → ``BTC/USDT:USDT``），不依赖 CSV 里的 ``symbol`` 列。
    """
    symbol = from_vision_symbol(path.parent.name)
    if symbol is None:
        raise ValueError(f"归档目录名不是 <BASE><QUOTE> 永续符号: {path.parent.name}")
    day = zip_day(path)
    if day is None:
        raise ValueError(f"归档文件名里没有日期: {path.name}")
    rows = _rows_with_file_order(_read_raw_csv(csv_from_zip(path.read_bytes())), symbol)
    stamps = rows["create_time"]
    stats = {
        "symbol": symbol, "day": int(day.strftime("%Y%m%d")), "n_rows": rows.height,
        "n_rows_other_date": int((pl.from_epoch(stamps, time_unit="ms").dt.date() != day).sum()),
        "time_sorted": bool(stamps.is_sorted()),
    }
    return (
        rows.sort("create_time").with_columns(pl.lit(int(day.strftime("%Y%m%d")), dtype=pl.Int32).alias("_day")),
        stats,
    )


def write_metrics_zip(path: Path, frame: pl.DataFrame) -> None:
    """把 5 分钟行（``create_time`` 为纪元毫秒，列见 :data:`VALUE_COLUMNS`）写成一个与官方结构一致的日度归档（离线冒烟与单元测试用）。

    ``symbol`` 列是归档目录名（如 ``BTCUSDT``）。行的书写顺序保持输入的行序。
    """
    csv = (
        frame.select(
            pl.from_epoch(pl.col("create_time"), time_unit="ms").dt.to_string("%Y-%m-%d %H:%M:%S").alias("create_time"),
            "symbol",
            *[pl.col(name).cast(pl.String) for name in VALUE_COLUMNS],
        )
        .rename({name: csv_name for csv_name, name in COLUMN_MAP.items()})
        .select(list(METRIC_COLUMNS))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(path.name[:-4] + ".csv", csv.write_csv().encode("utf-8"))
    tmp.replace(path)


# --------------------------------------------------------------------------------------
# 严格因果的 1H 聚合
# --------------------------------------------------------------------------------------
def _valid(name: str) -> pl.Expr:
    """有效值：有限且 > 0（OI 两列按规格书要求 > 0；比值列物理上恒正，空字符串 / 缺失 / 非有限一律无效）。"""
    return (pl.col(name).is_not_null() & pl.col(name).is_finite() & (pl.col(name) > 0)).fill_null(False)


def aggregate_hourly(five: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """5 分钟行 → 1H 面板行（规格书 2.2 的锁定规则），返回 ``(小时行, 统计)``。

    输入列：``symbol`` / ``create_time``（UTC 纪元毫秒）/ :data:`VALUE_COLUMNS` / ``_day``（文件日期）/ ``_row``（文件内行号）。

    1. 只保留 ``create_time`` 落在所属小时 ``[H:00, H:55]`` 的样本——``(H+1):00:00`` 的样本归入下一小时，
       小时 ``H`` 的全部指标因此在 ``H+1:00`` 之前已发生；
    2. 按 ``(symbol, create_time)`` 去重：保留有效列更多、且靠后（先文件日期、后文件内行号）的那一行；
    3. 每列各自取窗口内最后一个有效值（``taker_ls_vol_ratio`` 取有效值的算术均值），``n_samples_5m`` 是 ``oi_contracts``
       有效的样本条数；一条有效样本都没有的小时不出行。

    统计：``n_raw_rows``（输入行数）、``n_outside_window``（被第 1 步剔除的行）、``n_duplicates_removed``（被第 2 步去掉的行，
    其中 ``n_cross_day_duplicates`` 是与保留行来自不同日度文件的重复）。
    """
    empty = pl.DataFrame(schema=METRICS_SCHEMA)
    zero = {"n_raw_rows": 0, "n_outside_window": 0, "n_duplicates_removed": 0, "n_cross_day_duplicates": 0}
    if five.height == 0:
        return empty, zero
    hour = pl.col("create_time") - (pl.col("create_time") % HOUR_MS)
    masked = [pl.when(_valid(name)).then(pl.col(name)).otherwise(None).alias(name) for name in VALUE_COLUMNS]
    marked = five.with_columns(
        *masked, reduce(operator.add, (_valid(name).cast(pl.Int32) for name in VALUE_COLUMNS)).alias("_n_valid"), hour.alias("_hour")
    )
    in_window = marked.filter((pl.col("create_time") - pl.col("_hour")) <= WINDOW_LAST_MINUTE * MINUTE_MS)
    ordered = in_window.sort(["symbol", "create_time", "_n_valid", "_day", "_row"]).with_columns(_seq=pl.int_range(pl.len(), dtype=pl.Int64))
    deduped = ordered.unique(subset=["symbol", "create_time"], keep="last", maintain_order=True)
    keys = ["symbol", "create_time"]
    cross_day = 0
    if deduped.height < ordered.height:
        dropped = ordered.join(deduped.select("_seq"), on="_seq", how="anti").join(  # 被去掉的行，对上同一键最终保留的那一行
            deduped.select(*keys, pl.col("_day").alias("_kept_day")), on=keys, how="left"
        )
        cross_day = int((dropped["_day"] != dropped["_kept_day"]).sum())
    hourly = (
        deduped.group_by("symbol", "_hour", maintain_order=True)
        .agg(
            *[pl.col(name).drop_nulls().last() for name in LAST_VALUE_COLUMNS],
            *[pl.col(name).drop_nulls().mean() for name in MEAN_VALUE_COLUMNS],
            _valid("oi_contracts").sum().cast(pl.UInt16).alias("n_samples_5m"),
        )
        .filter(pl.col("n_samples_5m") > 0)
        .select(
            # 显式锁定毫秒：from_epoch + replace_time_zone 会得到微秒精度，与永续面板（毫秒）按 timestamp 连接会错位 / 报类型不一致
            pl.from_epoch(pl.col("_hour"), time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")).alias("timestamp"),
            *[pl.col(name).cast(dtype) for name, dtype in METRICS_SCHEMA.items() if name != "timestamp"],
        )
        .sort(["symbol", "timestamp"])
    )
    return hourly, {
        "n_raw_rows": int(five.height), "n_outside_window": int(five.height - in_window.height),
        "n_duplicates_removed": int(ordered.height - deduped.height), "n_cross_day_duplicates": cross_day,
    }


# --------------------------------------------------------------------------------------
# 面板：构建与读取
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricsBuildReport:
    panel_dir: Path
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_partitions: int
    n_raw_rows: int
    n_duplicates_removed: int
    n_cross_day_duplicates: int
    n_outside_window: int
    elapsed_sec: float
    file_stats: pl.DataFrame  # 每个日度归档一行：行数、日期与文件名不符的行数、文件内是否按时间升序


def metrics_partition_path(panel_dir: str | Path, year: int, month: int) -> Path:
    return Path(panel_dir) / f"year={year:04d}" / f"month={month:02d}" / PARTITION_FILE


def metrics_partition_glob(panel_dir: str | Path) -> str:
    return f"{Path(panel_dir).resolve().as_posix()}/*/*/{PARTITION_FILE}"


def _write_atomic(df: pl.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression=compression, statistics=True)
    tmp.replace(path)


def _aggregate_symbol(raw_dir: Path, reader: RawReader) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """一个合约的全部日度归档 → ``(小时行, 逐文件统计, 聚合统计)``。"""
    parts = [reader(path) for path in sorted(raw_dir.glob("*.zip"))]
    if not parts:
        return pl.DataFrame(schema=METRICS_SCHEMA), pl.DataFrame(schema=FILE_STATS_SCHEMA), {}
    hourly, stats = aggregate_hourly(pl.concat([rows for rows, _ in parts], how="vertical"))
    return hourly, pl.DataFrame([item for _, item in parts], schema=FILE_STATS_SCHEMA, orient="row"), stats


def build_metrics_panel(
    raw_root: str | Path,
    panel_dir: str | Path,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    compression: str = "zstd",
    prune: bool = True,
    return_frame: bool = False,
    workers: int = 1,
    reader: RawReader | None = None,
) -> MetricsBuildReport | tuple[MetricsBuildReport, pl.DataFrame]:
    """把 ``raw_root/raw/<SYMBOL>/`` 下的日度归档解析、去重并聚合成按 ``(year, month)`` 分区的 metrics 1H 面板。

    每个合约先各自做 :func:`aggregate_hourly`（去重只在同一合约的相同 ``create_time`` 之间进行），再合并写盘；
    ``prune=True`` 时删除本次构建未覆盖的旧分区；``reader`` 供测试注入（缺省 :func:`read_metrics_zip`）。
    """
    t0 = time.perf_counter()
    panel_dir, raw_root = Path(panel_dir).resolve(), Path(raw_root).resolve()
    read = reader or read_metrics_zip
    raw_root_dir = raw_root / RAW_SUBDIR
    raw_dirs = sorted(path for path in raw_root_dir.glob("*") if path.is_dir()) if raw_root_dir.exists() else []
    stats = dict.fromkeys(("n_raw_rows", "n_outside_window", "n_duplicates_removed", "n_cross_day_duplicates"), 0)
    hourly_parts: list[pl.DataFrame] = []
    file_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for hourly, file_stats, item in pool.map(lambda raw_dir: _aggregate_symbol(raw_dir, read), raw_dirs):
            hourly_parts.append(hourly)
            file_rows += file_stats.to_dicts()
            for key in stats:
                stats[key] += int(item.get(key, 0))
    df = pl.concat(hourly_parts, how="vertical") if hourly_parts else pl.DataFrame(schema=METRICS_SCHEMA)
    if start is not None:
        df = df.filter(pl.col("timestamp") >= start)
    if end is not None:
        df = df.filter(pl.col("timestamp") <= end)
    df = df.sort(["timestamp", "symbol"])
    written: set[Path] = set()
    for key, part in df.with_columns(_year=pl.col("timestamp").dt.year(), _month=pl.col("timestamp").dt.month()).partition_by(
        ["_year", "_month"], as_dict=True
    ).items():  # type: ignore[union-attr]
        out = metrics_partition_path(panel_dir, int(key[0]), int(key[1]))  # type: ignore[index]
        _write_atomic(part.drop("_year", "_month"), out, compression)
        written.add(out.parent)
    if prune and panel_dir.exists():
        for year_dir in sorted(panel_dir.iterdir()):
            if not (year_dir.is_dir() and year_dir.name.startswith("year=")):
                continue
            for month_dir in sorted(year_dir.iterdir()):
                if month_dir.is_dir() and month_dir not in written:
                    shutil.rmtree(month_dir, ignore_errors=True)
            if not any(year_dir.iterdir()):
                year_dir.rmdir()
    first_ts, last_ts = (df["timestamp"].min(), df["timestamp"].max()) if df.height else (None, None)
    report = MetricsBuildReport(
        panel_dir=panel_dir, n_rows=df.height, n_symbols=int(df["symbol"].n_unique()), first_ts=first_ts, last_ts=last_ts,
        n_partitions=len(written), **stats, elapsed_sec=time.perf_counter() - t0,
        file_stats=pl.DataFrame(file_rows, schema=FILE_STATS_SCHEMA, orient="row"),
    )
    return (report, df) if return_frame else report


def _ts_literal(ts: datetime) -> str:
    return ts.astimezone(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def _connect() -> Any:
    """DuckDB 连接：会话时区固定为 UTC（带 UTC 标记的 TIMESTAMP 在本机时区下会偏移）。"""
    import duckdb

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def read_metrics_panel(
    panel_dir: str | Path, *, start: datetime | None = None, end: datetime | None = None, columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """读取按月分区 metrics 面板（DuckDB，按 timestamp 裁剪），返回按 ``(timestamp, symbol)`` 排序的宽表。

    DuckDB 读出的 TIMESTAMP 是微秒，这里统一成 Schema 的毫秒（与永续面板逐位对齐，按 ``(timestamp, symbol)`` 连接才不会错位）。
    """
    panel_dir = Path(panel_dir).resolve()
    if not any(panel_dir.glob(f"*/*/{PARTITION_FILE}")):
        raise FileNotFoundError(f"未找到 metrics 面板分区：{metrics_partition_glob(panel_dir)}（请先执行 scripts/build_metrics.py）")
    cols = list(columns) if columns else METRICS_COLUMNS
    where = []
    if start is not None:
        where.append(f"timestamp >= TIMESTAMP '{_ts_literal(start)}'")
    if end is not None:
        where.append(f"timestamp <= TIMESTAMP '{_ts_literal(end)}'")
    sql = f"select {', '.join(cols)} from read_parquet('{metrics_partition_glob(panel_dir)}', union_by_name = true)"
    if where:
        sql += " where " + " and ".join(where)
    con = _connect()
    try:
        df: pl.DataFrame = pl.from_arrow(con.sql(sql).arrow())  # type: ignore[assignment]
    finally:
        con.close()
    return df.select([pl.col(name).cast(METRICS_SCHEMA[name]) for name in df.columns]).sort(["timestamp", "symbol"])


# --------------------------------------------------------------------------------------
# 下载：并发、重试、断点续传
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricsIngestSummary:
    n_symbols: int
    n_days: int
    n_downloaded: int
    n_existing: int
    n_missing: int  # 归档不存在（HTTP 404）
    n_failed: int
    n_rows: int
    failures: list[tuple[str, str, str]]  # (合约, 日期, 错误)
    elapsed_sec: float
    status_path: Path

    @property
    def ok(self) -> bool:
        return self.n_failed == 0

    def __str__(self) -> str:
        return (
            f"MetricsIngestSummary(symbols={self.n_symbols}, days={self.n_days}, downloaded={self.n_downloaded}, "
            f"existing={self.n_existing}, missing={self.n_missing}, failed={self.n_failed}, rows={self.n_rows:,}, "
            f"elapsed={self.elapsed_sec:.0f}s)"
        )


KINDS: tuple[str, ...] = ("downloaded", "exists", "missing", "failed")
PROGRESS_EVERY = 5_000  # 输出被重定向（没有进度条）时，每处理这么多文件打印一行进度


class MetricsIngestor:
    """按合约并发下载日度 metrics 归档，并用 ``metrics_status.json`` 断点续传。

    * 已落盘的归档直接跳过；上次记为 404 的日期也不再请求（``force=True`` 时两者都重拉）；
    * 每个文件最多尝试 ``max_attempts`` 次（网络抖动、SSL 失败与解析失败都算），仍失败则记入状态并在汇总里列出，
      不中断其余文件；下载后先解析校验再原子落盘，中断不会留下半个 zip；
    * ``fetcher`` 供测试注入（返回归档字节，404 返回 ``None``）。
    """

    def __init__(self, config: MetricsConfig, *, fetcher: Fetch | None = None, show_progress: bool | None = None) -> None:
        self.config = config
        self.status_path = config.raw_root / STATUS_FILENAME
        self._fetcher = fetcher
        self._lock = threading.Lock()
        self._local = threading.local()
        self._progress: Any = None
        self._task: Any = None
        self._show = show_progress

    # ---- 网络 ----
    def _fetch(self, url: str) -> bytes | None:
        if self._fetcher is not None:
            return self._fetcher(url, self.config.timeout_sec)
        opener = getattr(self._local, "opener", None)
        if opener is None:  # 每个线程自己的 opener（代理设置相同，不共享连接状态）
            opener = self._local.opener = build_opener(self.config.proxy)
        try:
            return http_get(url, opener, self.config.timeout_sec, attempts=1)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    # ---- 状态清单 ----
    def _load_status(self) -> dict[str, Any]:
        if self.status_path.exists():
            try:
                data = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("symbols"), dict):
                    return data
            except (OSError, ValueError):
                pass
        return {"version": 1, "symbols": {}}

    def _save_status(self, status: dict[str, Any]) -> None:
        status["interval"], status["updated_at"] = "5m", datetime.now(UTC).isoformat()
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.status_path)

    # ---- 单个文件 / 单个合约 ----
    def _process_day(self, raw_symbol: str, day: date, missing: set[str], failed: set[str]) -> tuple[str, int, str]:
        """返回 ``(kind, 行数, 错误)``，kind ∈ downloaded / exists / missing / failed。"""
        cfg = self.config
        path, label = zip_path(cfg.raw_root, raw_symbol, day), day.isoformat()
        if not cfg.force and (path.exists() or label in missing):
            return ("exists" if path.exists() else "missing"), 0, ""
        url = METRICS_URL.format(symbol=raw_symbol, day=label)
        error = ""
        for attempt in range(cfg.max_attempts):
            try:
                blob = self._fetch(url)
                if blob is None:
                    missing.add(label)
                    return "missing", 0, ""
                frame = parse_metrics_csv(csv_from_zip(blob), symbol=raw_symbol)  # 先解析校验：坏文件不落盘
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".zip.tmp")
                tmp.write_bytes(blob)
                tmp.replace(path)
                failed.discard(label)
                return "downloaded", frame.height, ""
            except Exception as e:  # 网络抖动 / SSL 失败 / 解析失败：退避后重试
                error = f"{type(e).__name__}: {e}"[:300]
            if attempt < cfg.max_attempts - 1:
                time.sleep(min(30.0, 5.0 * (attempt + 1)))  # 限流 / 抖动时的退避：5s、10s…
        failed.add(label)
        return "failed", 0, error

    def _process_symbol(self, raw_symbol: str, days: list[date], known_missing: Sequence[str]) -> dict[str, Any]:
        counts = dict.fromkeys(KINDS, 0)
        missing: set[str] = set() if self.config.force else set(known_missing)
        failed: set[str] = set()
        errors: list[tuple[str, str]] = []
        rows = 0
        for day in days:
            kind, n, error = self._process_day(raw_symbol, day, missing, failed)
            counts[kind] += 1
            rows += n
            if error:
                errors.append((day.isoformat(), error))
            self._tick()
        return {"raw_symbol": raw_symbol, **counts, "rows": rows, "missing_days": sorted(missing), "failed_days": sorted(failed), "errors": errors}

    def _tick(self) -> None:
        if self._progress is not None:
            self._progress.advance(self._task)

    # ---- 主流程 ----
    def run(self, candidates: pl.DataFrame) -> MetricsIngestSummary:
        """下载 ``candidates``（:func:`candidate_symbols` 的输出）里各合约在裁剪后的日期范围内的全部归档。"""
        from rich.console import Console

        cfg = self.config
        t0 = time.perf_counter()
        cfg.raw_root.mkdir(parents=True, exist_ok=True)
        status = self._load_status()
        records: dict[str, Any] = status["symbols"]
        plan: dict[str, tuple[str, list[date]]] = {}
        for row in candidates.sort("raw_symbol").iter_rows(named=True):
            days = day_range(max(cfg.start, row["first_ts"].date()), min(cfg.end, row["last_ts"].date()))
            if days:
                plan[row["raw_symbol"]] = (row["symbol"], days)
        n_days = sum(len(days) for _, days in plan.values())
        totals = dict.fromkeys(KINDS, 0)
        rows_total, failures = 0, []
        stderr = Console(stderr=True)
        show = stderr.is_terminal if self._show is None else self._show
        if show:
            from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

            self._progress = Progress(
                TextColumn("[progress.description]{task.description}"), BarColumn(), TaskProgressColumn(), TimeElapsedColumn(),
                console=stderr,
            )
            self._progress.start()
            self._task = self._progress.add_task("metrics ingest", total=max(n_days, 1))
        print(f"[metrics] 下载计划：{len(plan)} 个合约、{n_days:,} 个日度归档（并发 {cfg.max_workers}）", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
                futures = {
                    pool.submit(self._process_symbol, raw, days, records.get(raw, {}).get("missing_days", ())): raw
                    for raw, (_, days) in plan.items()
                }
                for future in as_completed(futures):
                    raw = futures[future]
                    symbol, days = plan[raw]
                    result = future.result()
                    with self._lock:  # 每完成一个合约就把状态原子落盘一次，中断后重跑只补剩下的
                        records[raw] = {
                            "symbol": symbol, "ok": not result["failed_days"], "status": "ok" if not result["failed_days"] else "failed",
                            "n_files": result["exists"] + result["downloaded"], "n_missing": result["missing"],
                            "n_failed": result["failed"], "missing_days": result["missing_days"], "failed_days": result["failed_days"],
                            "first_day": days[0].isoformat(), "last_day": days[-1].isoformat(), "rows": result["rows"],
                            "updated_at": datetime.now(UTC).isoformat(),
                        }
                        for key in totals:
                            totals[key] += result[key]
                        rows_total += result["rows"]
                        failures.extend((symbol, day, error) for day, error in result["errors"])
                        self._save_status(status)
                        done = sum(totals.values())
                        if not show and done // PROGRESS_EVERY != (done - len(days)) // PROGRESS_EVERY:  # 每满 5,000 个文件报一次进度
                            print(f"[metrics] 进度 {done:,} / {n_days:,}：{totals}，用时 {time.perf_counter() - t0:.0f}s", flush=True)
        finally:
            if self._progress is not None:
                self._progress.stop()
        summary = MetricsIngestSummary(
            n_symbols=len(plan), n_days=n_days, n_downloaded=totals["downloaded"], n_existing=totals["exists"],
            n_missing=totals["missing"], n_failed=totals["failed"], n_rows=rows_total, failures=failures,
            elapsed_sec=time.perf_counter() - t0, status_path=self.status_path,
        )
        print(f"[metrics] {summary}", flush=True)
        return summary


# --------------------------------------------------------------------------------------
# 体检
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricsHealth:
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_duplicate_keys: int  # 面板内重复的 (symbol, timestamp) 键（必须为 0）
    n_invalid_oi_rows: int  # oi_contracts 缺失或 <= 0 的行（必须为 0）
    grid_hours: int  # Σ 各合约首末行之间的小时格数
    missing_rate: float  # 1 - 行数 / 小时格数
    n_symbols_missing_gt_5pct: int
    n_symbols_missing_gt_10pct: int
    kline_hours: int | None  # metrics 合约在永续面板里的有效 1H K 线数（没有给永续面板时为 None）
    kline_missing_rate: float | None  # 有有效 K 线却没有 metrics 的小时占比（策略真正关心的缺线率）
    n_raw_rows: int  # 原始 5 分钟行数
    n_duplicates_removed: int  # 去重去掉的行（跨日重复的 00:00:00 标签等）
    n_cross_day_duplicates: int
    n_outside_window: int  # 被 [H:00, H:55] 截断剔除的行
    samples_per_hour: dict[str, int]  # n_samples_5m 的分布（键为条数的字符串）
    boundary: dict[str, Any]  # create_time 语义变更日前后的跨日衔接检查
    per_symbol: pl.DataFrame
    monthly: pl.DataFrame


def _boundary_block(
    df: pl.DataFrame, klines: pl.DataFrame | None, low: datetime, span: timedelta, symbols: Sequence[str]
) -> dict[str, Any]:
    """``[low, low + span)`` 这一段的逐小时覆盖：metrics 行数、每小时样本数分布，以及相对永续面板有效 K 线的缺线率。"""
    ts = pl.col("timestamp")
    part = df.filter((ts >= low) & (ts < low + span))
    counts = part.group_by("n_samples_5m").len() if part.height else pl.DataFrame(schema={"n_samples_5m": pl.UInt16, "len": pl.UInt32})
    dist = {str(int(k)): int(v) for k, v in zip(counts["n_samples_5m"], counts["len"], strict=True)}
    n = int(part.height)
    hours = missing = None
    if klines is not None:  # 这一段里的有效 K 线小时，以及其中没有 metrics 行的小时（metrics 行可以出现在 K 线无效的小时上，所以要逐键比对）
        block = klines.filter((ts >= low) & (ts < low + span) & pl.col("symbol").is_in(list(symbols)))
        hours = int(block.height)
        if hours:
            missing = int(block.join(part.select("symbol", "timestamp").unique(), on=["symbol", "timestamp"], how="anti").height)
    return {
        "from": low.isoformat(), "to": (low + span - timedelta(hours=1)).isoformat(), "n_hours": n,
        "n_symbols": int(part["symbol"].n_unique()) if n else 0,
        "share_12_samples": dist.get("12", 0) / n if n else None,
        "share_11_samples": dist.get("11", 0) / n if n else None,
        "share_lt_11_samples": sum(v for k, v in dist.items() if int(k) < 11) / n if n else None,
        "kline_hours": hours,
        "kline_missing_rate": missing / hours if hours else None,
    }


def _file_block(files: pl.DataFrame) -> dict[str, Any]:
    return {
        "n_files": int(files.height), "mean_rows": float(files["n_rows"].mean()), "share_288_rows": float((files["n_rows"] == 288).mean()),
        "share_time_sorted": float(files["time_sorted"].mean()), "n_rows_other_date": int(files["n_rows_other_date"].sum()),
    }


def metrics_health(
    df: pl.DataFrame, *, perp: pl.DataFrame | None = None, report: MetricsBuildReport | None = None,
    boundary_date: date = date(2026, 6, 25), missing_warn: float = 0.10,
) -> MetricsHealth:
    """基础数据体检：行数、合约数、时间跨度、缺线率、样本数分布与 ``boundary_date`` 前后的跨日衔接检查。

    ``perp`` 给出时另报“有有效 K 线却没有 metrics 的小时占比”（策略关心的缺线率）；``report`` 给出时另报原始 5 分钟行的
    去重与截断统计，以及边界前后日度归档的文件级统计（行数、行序、日期是否与文件名一致）。
    """
    ts = pl.col("timestamp")
    per_symbol = (
        df.group_by("symbol").agg(
            pl.len().alias("rows"), ts.min().alias("first_ts"), ts.max().alias("last_ts"),
            ((ts.max() - ts.min()).dt.total_hours() + 1).alias("span_hours"),
            (~(pl.col("oi_contracts") > 0).fill_null(False)).sum().cast(pl.Int64).alias("invalid_oi_rows"),
            (pl.col("n_samples_5m") < 12).sum().cast(pl.Int64).alias("hours_lt_12_samples"),
        )
        .with_columns(missing_rate=1.0 - pl.col("rows") / pl.col("span_hours"))
        .sort("symbol")
    )
    monthly = (
        df.group_by(ts.dt.year().alias("year"), ts.dt.month().alias("month"))
        .agg(pl.len().cast(pl.Int64).alias("rows"), pl.col("symbol").n_unique().cast(pl.Int64).alias("symbols"),
             (pl.col("n_samples_5m") == 12).sum().cast(pl.Int64).alias("rows_12_samples"))
        .sort(["year", "month"])
    )
    symbols = df["symbol"].unique().sort().to_list()
    klines = (  # 先按有效性过滤再只留键两列：有效 1H K 线（价格四项与成交额为正），时间戳与 metrics 面板同为毫秒精度
        perp.filter(is_valid_kline()).select("symbol", pl.col("timestamp").cast(pl.Datetime("ms", "UTC")).alias("timestamp"))
        if perp is not None else None
    )
    if klines is not None and symbols:
        klines = klines.filter(pl.col("symbol").is_in(symbols)).sort(["symbol", "timestamp"])
        covered = (  # 每个有效 K 线小时是否有 metrics 行：右表只留键并打上标记，左连接后数非空的标记
            klines.join(
                df.select("symbol", "timestamp").unique().with_columns(pl.lit(True).alias("_metrics")), on=["symbol", "timestamp"], how="left"
            )
            .group_by("symbol").agg(pl.len().cast(pl.Int64).alias("kline_hours"), pl.col("_metrics").count().cast(pl.Int64).alias("kline_hours_covered"))
        )
        per_symbol = per_symbol.join(covered, on="symbol", how="left").with_columns(
            (1.0 - pl.col("kline_hours_covered").fill_null(0) / pl.col("kline_hours")).alias("kline_missing_rate")
        )
    grid_hours = int(per_symbol["span_hours"].sum()) if per_symbol.height else 0
    kline_hours = int(per_symbol["kline_hours"].sum()) if "kline_hours" in per_symbol.columns and per_symbol.height else None
    covered_hours = int(per_symbol["kline_hours_covered"].sum()) if kline_hours else 0
    dist = df.group_by("n_samples_5m").len().sort("n_samples_5m") if df.height else pl.DataFrame(schema={"n_samples_5m": pl.UInt16, "len": pl.UInt32})
    samples = {str(int(k)): int(v) for k, v in zip(dist["n_samples_5m"], dist["len"], strict=True)}
    boundary = datetime(boundary_date.year, boundary_date.month, boundary_date.day, tzinfo=UTC)
    file_stats = report.file_stats if report is not None and report.file_stats.height else pl.DataFrame()
    files: dict[str, Any] = {}
    if file_stats.height:
        key = int(boundary_date.strftime("%Y%m%d"))
        for label, part in (("before", file_stats.filter(pl.col("day") < key)), ("after", file_stats.filter(pl.col("day") >= key))):
            if part.height:
                files[label] = _file_block(part)
    with_klines = klines if klines is not None and symbols else None
    seam = _boundary_block(df, with_klines, boundary - timedelta(hours=2), timedelta(hours=4), symbols)
    return MetricsHealth(
        n_rows=df.height,
        n_symbols=len(symbols),
        first_ts=df.select(ts.min()).item() if df.height else None,
        last_ts=df.select(ts.max()).item() if df.height else None,
        n_duplicate_keys=df.height - df.select(pl.struct("symbol", "timestamp").n_unique()).item() if df.height else 0,
        n_invalid_oi_rows=int(per_symbol["invalid_oi_rows"].sum()) if per_symbol.height else 0,
        grid_hours=grid_hours,
        missing_rate=1.0 - df.height / float(grid_hours) if df.height else 0.0,
        n_symbols_missing_gt_5pct=int((per_symbol["missing_rate"] > 0.05).sum()) if per_symbol.height else 0,
        n_symbols_missing_gt_10pct=int((per_symbol["missing_rate"] > missing_warn).sum()) if per_symbol.height else 0,
        kline_hours=kline_hours,
        kline_missing_rate=1.0 - covered_hours / kline_hours if kline_hours else None,
        n_raw_rows=report.n_raw_rows if report is not None else 0,
        n_duplicates_removed=report.n_duplicates_removed if report is not None else 0,
        n_cross_day_duplicates=report.n_cross_day_duplicates if report is not None else 0,
        n_outside_window=report.n_outside_window if report is not None else 0,
        samples_per_hour=samples,
        boundary={
            "date": boundary_date.isoformat(),
            "week_before": _boundary_block(df, with_klines, boundary - BOUNDARY_WEEK, BOUNDARY_WEEK, symbols),
            "week_after": _boundary_block(df, with_klines, boundary, BOUNDARY_WEEK, symbols),
            "seam_pm2h": seam,
            "raw_files": files,
        },
        per_symbol=per_symbol,
        monthly=monthly,
    )


def metrics_health_summary(health: MetricsHealth) -> dict[str, Any]:
    """体检结论（不含逐合约明细），可直接 JSON 序列化。"""
    out = asdict(health)
    out.pop("per_symbol")
    out["monthly"] = out.pop("monthly").to_dicts()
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


def _rate(value: Any) -> str:
    return "-" if value is None else f"{value:.4%}"


def _block_cells(block: dict[str, Any]) -> str:
    kline_hours = "-" if block["kline_hours"] is None else f"{block['kline_hours']:,}"
    return (
        f"| {block['from'][:16].replace('T', ' ')} | {block['to'][:16].replace('T', ' ')} | {block['n_hours']:,} | {block['n_symbols']} | "
        f"{_rate(block['share_12_samples'])} | {_rate(block['share_11_samples'])} | {_rate(block['share_lt_11_samples'])} | "
        f"{kline_hours} | {_rate(block['kline_missing_rate'])} |"
    )


def metrics_health_markdown(health: MetricsHealth, *, top: int = 15) -> str:
    lines = ["# Binance Vision 永续 metrics 1H 面板数据体检报告", "", "| metric | value |", "| :--- | ---: |"]
    for key, value in metrics_health_summary(health).items():
        if key in ("monthly", "samples_per_hour", "boundary"):
            continue
        lines.append(f"| {key} | {value:.6f} |" if isinstance(value, float) else f"| {key} | {value} |")
    total = max(health.n_rows, 1)
    lines += ["", "## 每小时 5 分钟有效样本条数分布", "", "| n_samples_5m | 小时数 | 占比 |", "| ---: | ---: | ---: |"]
    lines += [f"| {count} | {n:,} | {n / total:.4%} |" for count, n in sorted(health.samples_per_hour.items(), key=lambda kv: int(kv[0]))]
    boundary = health.boundary
    lines += [
        "", f"## {boundary['date']} 前后跨日衔接检查（边界前后各 7 天）", "",
        "| 区间 | 起始 | 截止 | metrics 小时数 | 合约数 | 12 个样本占比 | 11 个样本占比 | 不足 11 个占比 | 有效 K 线小时数 | K 线有而 metrics 缺的占比 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| 边界前 7 天 {_block_cells(boundary['week_before'])}",
        f"| 边界起 7 天 {_block_cells(boundary['week_after'])}",
        f"| 边界时刻前后各 2 小时 {_block_cells(boundary['seam_pm2h'])}",
    ]
    files = boundary["raw_files"]
    for label, name in (("before", "边界之前"), ("after", "边界起")):
        if files.get(label):
            block = files[label]
            lines.append(
                f"- {name}的日度归档 {block['n_files']:,} 个：平均 {block['mean_rows']:.1f} 行，288 行的占 {_rate(block['share_288_rows'])}，"
                f"文件内按时间升序的占 {_rate(block['share_time_sorted'])}，日期与文件名不符的行 {block['n_rows_other_date']:,} 行。"
            )
    lines += [
        "",
        f"- 去重共去掉 {health.n_duplicates_removed:,} 行（其中跨日文件重复 {health.n_cross_day_duplicates:,} 行），"
        f"被 [H:00, H:55] 截断剔除 {health.n_outside_window:,} 行；面板内重复键 {health.n_duplicate_keys}、"
        f"无效持仓量行 {health.n_invalid_oi_rows}（这两项必须为 0）。",
    ]
    columns = ["symbol", "rows", "first_ts", "last_ts", "span_hours", "missing_rate"] + (
        ["kline_missing_rate"] if "kline_missing_rate" in health.per_symbol.columns else []
    ) + ["hours_lt_12_samples"]
    worst = health.per_symbol.sort("missing_rate", descending=True).select(columns).head(top)
    for title, frame in ((f"缺线率最高的 {top} 个合约", worst), ("按月覆盖", health.monthly)):
        lines += ["", f"## {title}", "", "| " + " | ".join(frame.columns) + " |", "|" + " ---: |" * frame.width]
        lines += ["| " + " | ".join(_fmt_cell(v) for v in row) + " |" for row in frame.iter_rows()]
    return "\n".join(lines) + "\n"


def health_tables(health: MetricsHealth, *, top: int = 15) -> list[Any]:
    """终端用的 rich 表格：体检结论、边界前后衔接、缺线率最高的合约、按月覆盖。"""
    from rich.table import Table

    summary = Table(title="Metrics panel health", box=None)
    summary.add_column("metric")
    summary.add_column("value", justify="right")
    for key, value in metrics_health_summary(health).items():
        if key in ("monthly", "boundary"):
            continue
        summary.add_row(key, json.dumps(value) if isinstance(value, (dict, list)) else str(value))
    out = [summary]
    boundary = health.boundary
    seam = Table(title=f"Seam check around {boundary['date']}", box=None)
    for name in ("区间", "metrics 小时数", "12 个样本", "11 个样本", "不足 11 个", "K 线有而 metrics 缺"):
        seam.add_column(name, justify="right")
    for label, block in (("边界前 7 天", boundary["week_before"]), ("边界起 7 天", boundary["week_after"]), ("边界 ±2 小时", boundary["seam_pm2h"])):
        seam.add_row(label, f"{block['n_hours']:,}", _rate(block["share_12_samples"]), _rate(block["share_11_samples"]),
                     _rate(block["share_lt_11_samples"]), _rate(block["kline_missing_rate"]))
    out.append(seam)
    worst = health.per_symbol.sort("missing_rate", descending=True).select(
        "symbol", "rows", "first_ts", "last_ts", "span_hours", "missing_rate", "hours_lt_12_samples"
    ).head(top)
    for title, frame in ((f"Symbols with highest missing-hour rate (top {top})", worst), ("Monthly coverage", health.monthly)):
        table = Table(title=title, box=None)
        for col in frame.columns:
            table.add_column(col, justify="right")
        for row in frame.iter_rows():
            table.add_row(*[_fmt_cell(v) for v in row])
        out.append(table)
    return out


# --------------------------------------------------------------------------------------
# 端到端：候选发现 → 下载 → 构建 → 体检
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricsRun:
    report: MetricsBuildReport
    health: MetricsHealth
    candidates: pl.DataFrame  # 因果候选清单
    ingest: MetricsIngestSummary | None  # 下载汇总；没有下载时为 None


def month_last_day(first: datetime) -> date:
    """``first`` 所在自然月的最后一天。"""
    nxt = first.replace(year=first.year + 1, month=1) if first.month == 12 else first.replace(month=first.month + 1)
    return (nxt.replace(day=1, hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)).date()


def run_build_metrics(
    config: MetricsConfig, *, ingest: bool = False, perp_panel: pl.DataFrame | None = None,
    ingester: MetricsIngestor | None = None, console: Any = None,
) -> MetricsRun:
    """发现候选成熟币 → （可选）下载日度归档 → 构建 metrics 面板 → 体检。

    下载范围自动裁剪到永续面板的首末月；面板的终点不超过永续面板的最后一根 K 线，保证两份面板同窗。
    ``perp_panel`` / ``ingester`` 供测试注入（缺省读永续面板、调用 :class:`MetricsIngestor` 联网下载）。
    """
    from rich.console import Console

    from ..data.panel_builder import read_panel

    con = console or Console()
    if perp_panel is None:
        con.print("[1/4] 读取永续面板（只用来发现候选成熟币与裁剪日期）...")
        perp_panel = read_panel(config.perp_panel_dir, columns=["symbol", "timestamp", "open", "high", "low", "close", "quote_volume"])
    panel_first, panel_last = perp_panel["timestamp"].min(), perp_panel["timestamp"].max()
    config = replace(config, start=max(config.start, month_floor(panel_first).date()), end=min(config.end, month_last_day(panel_last)))  # 按面板首末月裁剪
    window_first = max(panel_first, datetime.combine(config.start, datetime.min.time(), tzinfo=UTC))
    window_last = min(panel_last, datetime.combine(config.end, datetime.min.time(), tzinfo=UTC) + timedelta(hours=23))
    candidates = candidate_symbols(  # 只在下载范围内的月初做候选发现（永续面板可能比下载终点更新）
        perp_panel, start=window_first, end=window_last, min_list_bars=config.min_list_bars, adv_window_bars=config.adv_window_bars,
        monthly_top_n=config.monthly_top_n, full_top_n=config.full_top_n,
    )
    con.print(
        f"[1/4] 候选发现：永续面板 {perp_panel['symbol'].n_unique()} 个合约，每个月初 30 日 ADV 前 {config.monthly_top_n} 且上市满 "
        f"{config.min_list_bars // 24} 天的 {int(candidates['via_monthly'].sum())} 个，全期 ADV 前 {config.full_top_n} 的并集共 "
        f"{candidates.height} 个；下载范围 {config.start} ~ {config.end}（按面板首末月裁剪）"
    )
    download = None
    if ingest:
        con.print(f"[2/4] 下载 {candidates.height} 个合约的日度 metrics 归档到 {config.raw_root} ...")
        download = (ingester or MetricsIngestor(config)).run(candidates)
        for symbol, day, error in download.failures[:10]:
            con.print(f"      [red]FAILED {symbol} {day}: {error}[/red]")
    else:
        con.print("[2/4] 跳过下载（只用本地已有归档；加 --ingest 先拉取 / 断点续传）")
    start = datetime.combine(config.start, datetime.min.time(), tzinfo=UTC)
    end = min(datetime.combine(config.end, datetime.min.time(), tzinfo=UTC) + timedelta(hours=23), panel_last)
    con.print(f"[3/4] 构建 metrics 面板 {config.metrics_panel_dir}（{start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC）...")
    report, frame = build_metrics_panel(config.raw_root, config.metrics_panel_dir, start=start, end=end, return_frame=True,
                                        workers=max(1, config.max_workers))
    con.print(
        f"      {report.n_rows:,} 行，{report.n_symbols} 个合约，{report.n_partitions} 个月分区；"
        f"原始 5 分钟 {report.n_raw_rows:,} 行，去重 {report.n_duplicates_removed:,} 行（跨日 {report.n_cross_day_duplicates:,}），"
        f"截断剔除 {report.n_outside_window:,} 行"
    )
    without = sorted(set(candidates["symbol"].to_list()) - set(frame["symbol"].unique().to_list()))
    if without:
        con.print(f"      [yellow]候选清单里有 {len(without)} 个合约在下载范围内没有任何可用归档：{without[:12]}[/yellow]")
    health = metrics_health(frame, perp=perp_panel, report=report, boundary_date=config.boundary_date)
    con.print("[4/4] 体检完成")
    for item in health_tables(health):
        con.print(item)
    return MetricsRun(report=report, health=health, candidates=candidates, ingest=download)


def save_metrics_health(config: MetricsConfig, health: MetricsHealth, *, report_dir: Path | None = None, tracked: bool = True) -> Path:
    """体检明细（含逐合约 / 按月 CSV）写入 ``outputs/metrics_health/``；汇总 ``metrics_health.json`` / ``.md`` 另存到
    ``reports/health/metrics_health/``（随代码入库）。返回明细目录。"""
    out_dir = report_dir or (config.output_dir / "metrics_health")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics_health.json").write_text(json.dumps(metrics_health_summary(health), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics_health.md").write_text(metrics_health_markdown(health), encoding="utf-8")
    health.per_symbol.write_csv(out_dir / "metrics_health_by_symbol.csv")
    health.monthly.write_csv(out_dir / "metrics_health_monthly.csv")
    if tracked:  # 默认位置时，体检汇总另存到入库目录（AGENTS.md 第 4、5 节）；自定义位置时不越界写文件
        tracked_dir = config.reports_dir / "health" / "metrics_health"
        tracked_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_dir / "metrics_health.json", tracked_dir / "metrics_health.json")
        shutil.copyfile(out_dir / "metrics_health.md", tracked_dir / "metrics_health.md")
    return out_dir


def smoke_metrics(config: MetricsConfig, *, console: Any = None, run_id: str = "metrics_smoke") -> MetricsRun:
    """``--smoke-test``：离线合成日度归档走一遍「构建 → 体检」，只写 ``outputs/metrics_smoke/``，不联网、不写 ``reports/``。"""
    from rich.console import Console

    con = console or Console()
    base = config.output_dir / run_id
    archives = synthetic_archives()
    for (raw_symbol, day), frame in archives.items():
        write_metrics_zip(zip_path(base / "metrics_raw", raw_symbol, day), frame)
    report, frame = build_metrics_panel(base / "metrics_raw", base / "metrics_panel", start=SMOKE_START, end=SMOKE_END, return_frame=True)
    health = metrics_health(frame, perp=smoke_perp_panel(), report=report, boundary_date=SMOKE_BOUNDARY)
    con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下体检数字没有实际意义。[/yellow]")
    con.print(f"合成归档 {len(archives)} 个日度文件，面板 {report.n_rows:,} 行 / {report.n_symbols} 个合约，写入 {report.panel_dir}")
    for item in health_tables(health):
        con.print(item)
    save_metrics_health(config, health, report_dir=base, tracked=False)
    con.print(f"体检报告已写入 {base}（不入库）")
    return MetricsRun(report=report, health=health, candidates=pl.DataFrame(), ingest=None)


# --------------------------------------------------------------------------------------
# 合成数据（冒烟与单元测试）
# --------------------------------------------------------------------------------------
SMOKE_START = datetime(2024, 1, 1, tzinfo=UTC)
SMOKE_END = datetime(2024, 1, 3, 23, tzinfo=UTC)
SMOKE_DAYS = day_range(SMOKE_START.date(), SMOKE_END.date())
SMOKE_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
SMOKE_BOUNDARY = date(2024, 1, 2)  # 合成数据里的“语义变更日”：前一天的文件末尾带次日 00:00:00 的行
SMOKE_HOUR = 10  # 在边界日注入 (H+1):00:00 极端值的小时 H


def _day_start_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def _five_minute_day(raw_symbol: str, day: date, rng: np.random.Generator, *, oi: float) -> pl.DataFrame:
    """一个日度文件的 288 行 5 分钟数据（标签 ``00:00:00 ~ 23:55:00``），行序打乱。"""
    path = oi * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=288)))
    share = np.clip(rng.normal(0.5, 0.08, size=288), 0.05, 0.95)
    frame = pl.DataFrame({
        "symbol": pl.Series([raw_symbol] * 288, dtype=pl.String),
        "create_time": pl.Series(_day_start_ms(day) + np.arange(288, dtype=np.int64) * 5 * MINUTE_MS, dtype=pl.Int64),
        "oi_contracts": path,
        "oi_value_usd": 100.0 * path,
        "top_ls_acc_ratio": rng.normal(1.6, 0.1, size=288),
        "top_ls_pos_ratio": rng.normal(1.2, 0.05, size=288),
        "all_ls_acc_ratio": rng.normal(2.2, 0.1, size=288),
        "taker_ls_vol_ratio": share / (1.0 - share),
    })
    return frame[rng.permutation(288)]


def synthetic_archives(*, seed: int = 5) -> dict[tuple[str, date], pl.DataFrame]:
    """合成的日度 metrics 归档（键是 ``(归档目录名, 日期)``），埋入了真实数据里的陷阱：

    * **跨日重复的 ``00:00:00``**：第 1 天的文件末尾多一行次日 ``00:00:00`` 的标签（数值有效，但持仓量是次日文件里的 7 倍）；
      第 2 天的文件里同一标签又多一行**无效**的重复行（``oi_contracts = -1``），并且该小时只保留 ``00:00`` 这一个样本。
      去重必须留下第 2 天文件里的那一行有效值；
    * **整点上界**：第 2 天 ``SMOKE_HOUR + 1`` 点整（``(H+1):00:00``）那一行的持仓量换成极端值 ``1e15``——它归入小时 ``H + 1``，
      小时 ``H`` 的聚合结果必须逐位不变。
    """
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, date], pl.DataFrame] = {}
    first, second = SMOKE_DAYS[0], SMOKE_DAYS[1]
    for index, raw_symbol in enumerate(SMOKE_SYMBOLS):
        level = 1000.0 * (index + 1)
        day_first = _five_minute_day(raw_symbol, first, rng, oi=level)
        day_second = _five_minute_day(raw_symbol, second, rng, oi=level)
        midnight = _day_start_ms(second)
        at_midnight = pl.col("create_time") == midnight
        in_first_hour = (pl.col("create_time") > midnight) & (pl.col("create_time") < midnight + HOUR_MS)
        extreme = midnight + (SMOKE_HOUR + 1) * HOUR_MS
        out[(raw_symbol, first)] = pl.concat([day_first, day_second.filter(at_midnight).with_columns(pl.col("oi_contracts") * 7.0)], how="vertical")
        out[(raw_symbol, second)] = (
            pl.concat(
                [day_second.filter(~in_first_hour), day_second.filter(at_midnight).with_columns(pl.lit(-1.0).alias("oi_contracts"))],
                how="vertical",
            )
            .with_columns(pl.when(pl.col("create_time") == extreme).then(1e15).otherwise(pl.col("oi_contracts")).alias("oi_contracts"))
        )
        out[(raw_symbol, SMOKE_DAYS[2])] = _five_minute_day(raw_symbol, SMOKE_DAYS[2], rng, oi=level)
    return out


def smoke_perp_panel() -> pl.DataFrame:
    """冒烟用的合成永续 1H 面板：与 :func:`synthetic_archives` 的三个合约同窗，每小时一根有效 K 线；另加一根成交额为 0 的无效 K 线
    和一个没有任何 metrics 的合约（两者都不应计入“有有效 K 线却没有 metrics”的分母）。"""
    hours = int((SMOKE_END - SMOKE_START).total_seconds() // 3600) + 1
    symbols = [from_vision_symbol(raw) for raw in SMOKE_SYMBOLS]
    rows = [
        {
            "symbol": symbol, "timestamp": SMOKE_START + timedelta(hours=h), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
            "quote_volume": 0.0 if (symbol == symbols[0] and h == hours - 1) else 1e6,
        }
        for symbol in (*symbols, "ZZZ/USDT:USDT") for h in range(hours)
    ]
    return pl.DataFrame(
        rows,
        schema={"symbol": pl.String, "timestamp": pl.Datetime("us", "UTC"), **dict.fromkeys(("open", "high", "low", "close", "quote_volume"), pl.Float64)},
    )


def make_synthetic_metrics(
    perp: pl.DataFrame, *, seed: int = 23, coupling: float = 0.05, convex: float = 0.8, decay: float = 0.97, noise: float = 0.004,
    missing_frac: float = 0.02, symbols: Sequence[str] | None = None,
) -> pl.DataFrame:
    """由合成永续面板派生 1H metrics 面板（列与类型与真实面板一致），供 ``--smoke-test`` 与单元测试秒级运行。

    币本位持仓量跟随“杠杆流”：``flow_t = decay × flow_{t-1} + coupling × (r_t + convex × r_t × |r_t| / sigma)``，
    即价格下跌时持仓量下降、越急的下跌出清越多（爆仓出清），上涨时持仓量上升（追多拥挤）；``sigma`` 是该合约的小时收益标准差。
    ``missing_frac`` 的小时随机缺线（整小时没有 metrics），其余小时 ``n_samples_5m = 12``。
    """
    rng = np.random.default_rng(seed)
    parts: list[pl.DataFrame] = []
    wanted = sorted(set(symbols) if symbols is not None else set(perp["symbol"].unique().to_list()))
    for symbol in wanted:
        part = perp.filter(pl.col("symbol") == symbol).sort("timestamp")
        if part.height < 8:
            continue
        close = part["close"].to_numpy().astype(float)
        ret = np.zeros(part.height)
        ret[1:] = np.log(close[1:] / close[:-1])
        sigma = float(ret.std()) or 1e-4
        flow, level = np.zeros(part.height), np.zeros(part.height)
        shocks = rng.normal(0.0, noise, size=part.height)
        for t in range(1, part.height):  # 逐小时递推（合成数据只有几千根 K 线）
            flow[t] = decay * flow[t - 1] + coupling * (ret[t] + convex * ret[t] * abs(ret[t]) / sigma)
            level[t] = 0.9 * level[t - 1] + shocks[t]
        oi = float(rng.uniform(5e5, 5e6)) * np.exp(flow + level)
        share = (part["taker_buy_quote_volume"] / part["quote_volume"]).to_numpy().astype(float)
        frame = pl.DataFrame({
            "timestamp": part["timestamp"], "symbol": pl.Series([symbol] * part.height, dtype=pl.String),
            "oi_contracts": oi, "oi_value_usd": oi * close,
            "top_ls_acc_ratio": rng.normal(1.6, 0.05, size=part.height), "top_ls_pos_ratio": rng.normal(1.2, 0.03, size=part.height),
            "all_ls_acc_ratio": rng.normal(2.2, 0.05, size=part.height),
            "taker_ls_vol_ratio": share / np.clip(1.0 - share, 0.02, None),
            "n_samples_5m": pl.Series([12] * part.height, dtype=pl.UInt16),
        })
        parts.append(frame.filter(rng.random(part.height) >= missing_frac))
    return pl.concat(parts).select([pl.col(name).cast(dtype) for name, dtype in METRICS_SCHEMA.items()]).sort(["timestamp", "symbol"])


__all__ = [
    "BOUNDARY_DATE", "BOUNDARY_WEEK", "COLUMN_MAP", "FILE_STATS_SCHEMA", "KINDS", "LAST_VALUE_COLUMNS", "MEAN_VALUE_COLUMNS",
    "METRIC_COLUMNS", "METRICS_COLUMNS", "METRICS_SCHEMA", "METRICS_URL", "MINUTE_MS", "PARTITION_FILE", "RAW_SUBDIR", "SMOKE_BOUNDARY",
    "SMOKE_DAYS", "SMOKE_END", "SMOKE_HOUR", "SMOKE_START", "SMOKE_SYMBOLS", "STATUS_FILENAME", "VALUE_COLUMNS", "WINDOW_LAST_MINUTE",
    "Fetch", "MetricsBuildReport", "MetricsConfig", "MetricsHealth", "MetricsIngestor", "MetricsIngestSummary", "MetricsRun", "RawReader",
    "aggregate_hourly", "build_metrics_panel", "candidate_symbols", "day_range", "health_tables", "load_metrics_config",
    "make_synthetic_metrics", "metrics_health", "metrics_health_markdown", "metrics_health_summary", "metrics_partition_glob",
    "metrics_partition_path", "parse_metrics_csv", "read_metrics_panel", "read_metrics_zip", "run_build_metrics", "save_metrics_health",
    "smoke_metrics", "synthetic_archives", "vision_symbol", "write_metrics_zip", "zip_day", "zip_name", "zip_path",
]
