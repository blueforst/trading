"""【数据扩展底座 · Batch 2】Phase 22-A 四类免费正交数据源的采集、封存截断与落盘（docs/PHASE22A_REGISTER.md 第 3 节）。

四类源全部零 API Key，时间一律 UTC，只落 ``2020-01-01 00:00 ~ 2026-05-31 23:00 UTC``（``2026-06-01`` 起是封存盲测集）：

* ``premium``：Binance UM ``premiumIndexKlines`` 1H 月度归档（开发面板出现过的全部合约），每个归档都与桶里的 ``.CHECKSUM`` 核对 sha256；
* ``coinbase``：Coinbase Exchange 1H K 线（``BTC-USD`` / ``ETH-USD``），每页 300 根、请求区间两端都含；
* ``defillama``：DefiLlama 全市场稳定币日度流通量，单次请求；响应里封存线之后的行在内存里按日期丢弃后才落盘；
* ``deribit``：Deribit 1H DVOL（``BTC`` / ``ETH``），每页 720 小时、两端都含，小于单页上限 1,000 条。

落盘根 ``data_ext/batch2/``：原始快照在 ``raw/``，规范化长表在各源目录，逐单元的状态在 ``_state.sqlite``
（断点续传只补状态不是 ``ok`` / ``missing`` 的单元）。采集分两步：先下载（可续传，只写状态与原始快照），
再从原始快照**整体重建**长表（每次从零重建、逐文件原子写，结果与下载顺序无关）。每一处落盘与读回都先过
:func:`assert_before_seal`；出现封存线之后的记录直接抛 :class:`SealBreach`，不落盘。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs, urlencode

import polars as pl

from ..config import DEV_SEALED_FROM, UTC
from .build import kline_frame
from .config import DataExtConfig
from .http import HttpClient, HttpError, Response
from .ingest import DiskLow, check_disk, sha256_hex
from .parsers import ArchiveError, csv_member, parse_kline_csv
from .state import StateBusy, StateMissing, StateSnapshot, StateStore, read_snapshot
from .util import count_files, dir_size_bytes, write_bytes_atomic, write_json_atomic, write_parquet_atomic
from .vision import CDN_ORIGIN

HOUR = timedelta(hours=1)
HOUR_MS = 3_600_000
BATCH2_DIR = "batch2"
DEV_START = datetime(2020, 1, 1, tzinfo=UTC)
DEV_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
SEALED_FIRST_DATE = DEV_SEALED_FROM.date()  # 封存线的第一天
DEV_LAST_DATE = SEALED_FIRST_DATE - timedelta(days=1)  # 开发窗的最后一个自然日（2026-05-31）

SOURCES: tuple[str, ...] = ("premium", "coinbase", "defillama", "deribit")
DATASET_OF: dict[str, str] = {
    "premium": "binance_um_premium_1h", "coinbase": "coinbase_spot_1h",
    "defillama": "defillama_stablecoins_1d", "deribit": "deribit_dvol_1h",
}
SOURCE_OF: dict[str, str] = {dataset: source for source, dataset in DATASET_OF.items()}
STATUS_OK, STATUS_MISSING, STATUS_FAILED = "ok", "missing", "failed"
SETTLED = (STATUS_OK, STATUS_MISSING)  # 已了结的单元：续跑时不再请求
# 采集状态（六选一，沿用数据扩展底座报告的既定词汇）
COMPLETE, PARTIAL, RUNNING, VERIFIED_ONLY, UNAVAILABLE, DEFERRED = (
    "已完整下载并验证", "已部分下载", "正在下载", "仅完成接口验证", "免费渠道不可获得", "按计划暂缓",
)

PREMIUM_PREFIX = "data/futures/um/monthly/premiumIndexKlines"
COINBASE_ENDPOINT = "https://api.exchange.coinbase.com/products/{product}/candles"
DEFILLAMA_ENDPOINT = "https://stablecoins.llama.fi/stablecoincharts/all"
DERIBIT_ENDPOINT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
COINBASE_PRODUCTS: tuple[str, ...] = ("BTC-USD", "ETH-USD")
DERIBIT_CURRENCIES: tuple[str, ...] = ("BTC", "ETH")
COINBASE_PAGE_HOURS = 300  # 闭区间 [a, a + 299h]：恰 300 根，不超过 Coinbase 单次上限
DERIBIT_PAGE_HOURS = 721  # 闭区间 [a, a + 720h]：721 条，小于 Deribit 单页上限
DERIBIT_PAGE_CAP = 1000
REST_RATE_PER_SEC = 4.0  # 三个 REST 源每个请求间隔 0.25 秒（任务书建议 0.2 ~ 0.3 秒防 429）
OLD_SUFFIX = "_OLD"  # 数据适配器给「同名复用断层之前的旧行」改名的后缀（LUNA_OLD/USDT:USDT）


@dataclass(frozen=True)
class SourceSpec:
    """一个源的登记常数：预期窗口（两端都含）、粒度与候选特征名（与 docs/phase22a_batch2_sources.yaml 逐项一致，测试锁定）。"""

    dataset: str
    start: datetime
    end: datetime
    granularity: str  # "1h" | "1d"
    candidates: tuple[str, ...]


SPECS: dict[str, SourceSpec] = {
    "premium": SourceSpec(
        DATASET_OF["premium"], DEV_START, DEV_END, "1h",
        ("prem_close_1h", "prem_mean_24h", "prem_z_168h", "prem_chg_24h", "prem_range_24h"),
    ),
    "coinbase": SourceSpec(
        DATASET_OF["coinbase"], datetime(2020, 7, 1, tzinfo=UTC), DEV_END, "1h",
        ("cb_btc_prem_1h", "cb_btc_prem_z_168h", "cb_eth_prem_z_168h", "cb_btc_vol_share_24h"),
    ),
    "defillama": SourceSpec(
        DATASET_OF["defillama"], DEV_START, datetime(2026, 5, 31, 23, tzinfo=UTC), "1d",
        ("stable_mcap_chg_7d", "stable_mcap_chg_30d", "stable_mcap_accel"),
    ),
    "deribit": SourceSpec(
        DATASET_OF["deribit"], datetime(2021, 3, 24, tzinfo=UTC), DEV_END, "1h",
        ("btc_dvol_level", "btc_dvol_chg_24h", "btc_iv_rv_spread", "eth_btc_dvol_spread"),
    ),
}

TS = pl.Datetime("ms", "UTC")
PRICE_SCHEMA: dict[str, pl.DataType] = {
    "open_time": TS, "close_time": TS, "available_time": TS, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
}
PREMIUM_SCHEMA: dict[str, pl.DataType] = {"symbol": pl.String, **PRICE_SCHEMA}
COINBASE_SCHEMA: dict[str, pl.DataType] = {"product": pl.String, **PRICE_SCHEMA, "volume": pl.Float64}
DERIBIT_SCHEMA: dict[str, pl.DataType] = {"currency": pl.String, **PRICE_SCHEMA}
DEFILLAMA_SCHEMA: dict[str, pl.DataType] = {
    "snap_date": pl.Date, "available_time": TS,
    "total_circulating_usd_pegged_usd": pl.Float64, "total_circulating_pegged_usd": pl.Float64,
}
LANDING_SCHEMA: dict[str, dict[str, pl.DataType]] = {  # 按数据集名索引（与 :data:`DATASET_OF` 的值对应）
    DATASET_OF["premium"]: PREMIUM_SCHEMA, DATASET_OF["coinbase"]: COINBASE_SCHEMA,
    DATASET_OF["deribit"]: DERIBIT_SCHEMA, DATASET_OF["defillama"]: DEFILLAMA_SCHEMA,
}
# 每个源的实际唯一键（返工复验 B）：发布前逐文件核对「上一版有的键新版本都还在」——行数不减挡不住「补回另一页、旧页消失」。
# 溢价按标的与分区内时间戳，分页源按标的 / 币种与时间戳，独立快照按日期。
KEY_COLUMNS: dict[str, tuple[str, ...]] = {
    DATASET_OF["premium"]: ("symbol", "open_time"), DATASET_OF["coinbase"]: ("product", "open_time"),
    DATASET_OF["deribit"]: ("currency", "open_time"), DATASET_OF["defillama"]: ("snap_date",),
}
MANIFEST_FIELDS = ("status", "size", "sha256")  # 逐单元清单里要与状态库逐键相同的字段
PREMIUM_KEY = re.compile(r"/([A-Z0-9_]+)/1h/\1-1h-(\d{4}-\d{2})\.zip$")  # 溢价归档的对象键 → (归档目录名, YYYY-MM)


# --------------------------------------------------------------------------------------
# 封存断言
# --------------------------------------------------------------------------------------
class SealBreach(RuntimeError):
    """数据里出现封存线（``2026-06-01 00:00 UTC``）或之后的记录：不得落盘、不得进入任何统计。"""


def epoch_ms(value: datetime) -> int:
    """aware datetime → 毫秒纪元（整数运算，不经浮点）。"""
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def max_epoch_ms(stamps: pl.Series) -> int | None:
    """一列时间戳（UTC 带时区的任意精度 / 不带时区 / ``Date``）的最大值 → 毫秒纪元；空列或全空返回 ``None``。
    不带时区的值按 UTC 解释，``Date`` 取当日 00:00 UTC。"""
    series = stamps.drop_nulls()
    if series.len() == 0:
        return None
    if series.dtype == pl.Date:
        series = series.cast(pl.Datetime("ms"))
    series = series.dt.replace_time_zone("UTC") if series.dtype.time_zone is None else series.dt.convert_time_zone("UTC")
    return int(series.dt.epoch("ms").max())


def assert_before_seal(stamps: pl.Series, *, what: str, sealed_from: datetime = DEV_SEALED_FROM) -> None:
    """``stamps`` 的最大值必须早于 ``sealed_from``（空列通过），否则抛 :class:`SealBreach`。"""
    latest = max_epoch_ms(stamps)
    if latest is None:
        return
    if latest >= epoch_ms(sealed_from):
        at = datetime.fromtimestamp(latest // 1000, tz=UTC).isoformat()
        raise SealBreach(f"{what}：出现封存线 {sealed_from.isoformat()} 及之后的记录（最晚 {at}），不得落盘或进入统计")


# --------------------------------------------------------------------------------------
# 解析器（原始响应 → 规范化长表）
# --------------------------------------------------------------------------------------
def premium_key(symbol: str, period: str) -> str:
    """月度溢价指数归档的对象键（``period`` 是 ``YYYY-MM``）。"""
    return f"{PREMIUM_PREFIX}/{symbol}/1h/{symbol}-1h-{period}.zip"


def parse_premium_zip(blob: bytes, symbol: str, period: str) -> pl.DataFrame:
    """月度溢价指数归档 → 长表（``symbol`` 是归档目录名）。zip 自带的 CRC32 在读取成员时校验；整份归档的 K 线都必须属于该月。"""
    frame, _ = parse_kline_csv(csv_member(blob))
    out = kline_frame(frame, symbol, price_only=True).drop("source")
    year, month = int(period[:4]), int(period[5:7])
    if not bool(((out["open_time"].dt.year() * 12 + out["open_time"].dt.month() - 1) == year * 12 + month - 1).all()):
        raise ArchiveError(f"归档 {symbol}-1h-{period} 里有不属于该月的 K 线（防错档）")
    assert_before_seal(out["open_time"], what=f"溢价指数归档 {symbol}-1h-{period}")
    return out.select([pl.col(name).cast(dtype) for name, dtype in PREMIUM_SCHEMA.items()])


def _hourly_frame(rows: list[tuple[Any, ...]], label: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """``(标签, 纪元毫秒, open, high, low, close[, volume])`` → 带 ``close_time`` / ``available_time`` 的小时 K 线长表（按 ``open_time`` 去重升序）。"""
    if not rows:
        return pl.DataFrame(schema=schema)
    width = len(rows[0])
    names = ("label", "ms", "open", "high", "low", "close", "volume")[:width]
    dtypes: tuple[pl.DataType, ...] = (pl.String, pl.Int64, pl.Float64, pl.Float64, pl.Float64, pl.Float64, pl.Float64)[:width]
    frame = pl.DataFrame(rows, schema=dict(zip(names, dtypes, strict=True)), orient="row")
    label = next(name for name in schema if name not in PRICE_SCHEMA)  # product / currency

    def stamp(column: str) -> pl.Expr:
        return pl.from_epoch(pl.col(column), time_unit="ms").dt.replace_time_zone("UTC").cast(TS)

    out = frame.with_columns((pl.col("ms") + HOUR_MS - 1).alias("_close"), (pl.col("ms") + HOUR_MS).alias("_avail")).select(
        pl.col("label").alias(label), stamp("ms").alias("open_time"), stamp("_close").alias("close_time"), stamp("_avail").alias("available_time"),
        *[pl.col(name) for name in ("open", "high", "low", "close", "volume") if name in frame.columns],
    )
    return out.select([pl.col(name).cast(dtype) for name, dtype in schema.items()]).unique(subset=["open_time"], keep="last", maintain_order=True).sort("open_time")


def parse_coinbase_candles(blob: bytes, product: str) -> pl.DataFrame:
    """Coinbase K 线响应 ``[[time, low, high, open, close, volume], ...]``（最新在前）→ 长表。``time`` 必须落在整点边界上。"""
    payload = json.loads(blob)
    if not isinstance(payload, list):
        raise ValueError(f"Coinbase {product} 的响应不是 K 线列表：{str(payload)[:160]}")
    rows: list[tuple[Any, ...]] = []
    for item in payload:
        if not isinstance(item, list) or len(item) != 6:
            raise ValueError(f"Coinbase {product} 的 K 线行不是 6 列：{str(item)[:160]}")
        seconds = int(item[0])
        if seconds % 3600:
            raise ValueError(f"Coinbase {product} 的 K 线时间戳 {seconds} 不在整点边界上")
        rows.append((product, seconds * 1000, float(item[3]), float(item[2]), float(item[1]), float(item[4]), float(item[5])))
    out = _hourly_frame(rows, product, COINBASE_SCHEMA)
    assert_before_seal(out["open_time"], what=f"Coinbase {product} K 线")
    return out


def parse_deribit_page(blob: bytes, currency: str) -> pl.DataFrame:
    """Deribit ``get_volatility_index_data`` 的一页 ``{"result": {"data": [[ts_ms, open, high, low, close], ...]}}`` → 长表。

    响应带 ``continuation`` 表示这一页被单页上限截断：直接报错，不静默接受（登记的页宽 720 小时 < 上限，正常不会出现）。"""
    payload = json.loads(blob)
    if not isinstance(payload, dict) or payload.get("error") or not isinstance(payload.get("result"), dict):
        raise ValueError(f"Deribit {currency} 的响应不是成功结果：{str(payload)[:160]}")
    result = payload["result"]
    if result.get("continuation"):
        raise ValueError(f"Deribit {currency} 的响应带 continuation（页被截断，超过了单页上限 {DERIBIT_PAGE_CAP} 条）")
    rows: list[tuple[Any, ...]] = []
    for item in result.get("data") or []:
        if not isinstance(item, list) or len(item) != 5:
            raise ValueError(f"Deribit {currency} 的 DVOL 行不是 5 列：{str(item)[:160]}")
        stamp = int(item[0])
        if stamp % HOUR_MS:
            raise ValueError(f"Deribit {currency} 的 DVOL 时间戳 {stamp} 不在整点边界上")
        rows.append((currency, stamp, float(item[1]), float(item[2]), float(item[3]), float(item[4])))
    out = _hourly_frame(rows, currency, DERIBIT_SCHEMA)
    assert_before_seal(out["open_time"], what=f"Deribit {currency} DVOL")
    return out


def truncate_defillama(blob: bytes) -> tuple[bytes, int]:
    """DefiLlama 整表响应 → ``(截断后的列表 JSON, 被丢弃的封存行数)``。

    只保留 ``date`` 早于封存线的行：比较的只有 ``date`` 字段（UTC 00:00 的纪元秒），封存线之后的行不取任何数值；
    落盘的原始快照就是截断后的列表。"""
    payload = json.loads(blob)
    if not isinstance(payload, list):
        raise ValueError(f"DefiLlama 的响应不是列表：{str(payload)[:160]}")
    seal = epoch_ms(DEV_SEALED_FROM) // 1000
    kept = [item for item in payload if int(str(item["date"])) < seal]
    return json.dumps(kept).encode("utf-8"), len(payload) - len(kept)


def parse_defillama(blob: bytes) -> pl.DataFrame:
    """（已截断的）DefiLlama 日度列表 → 长表，按 ``snap_date`` 去重升序，并再次断言不越封存线。

    ``available_time = snap_date + 1 个自然日``：当日快照到次日 00:00 UTC 才可用（任务书：强制滞后 1 个完整自然日）。"""
    payload = json.loads(blob)
    if not isinstance(payload, list):
        raise ValueError(f"DefiLlama 的快照不是列表：{str(payload)[:160]}")
    rows: list[tuple[date, float | None, float | None]] = []
    for item in payload:
        stamp = int(str(item["date"]))
        if stamp % 86_400:
            raise ValueError(f"DefiLlama 的快照时间戳 {stamp} 不在 UTC 00:00 边界上")
        usd, units = item.get("totalCirculatingUSD") or {}, item.get("totalCirculating") or {}
        rows.append((datetime.fromtimestamp(stamp, tz=UTC).date(), usd.get("peggedUSD"), units.get("peggedUSD")))
    frame = pl.DataFrame(
        {"snap_date": [row[0] for row in rows], "total_circulating_usd_pegged_usd": [row[1] for row in rows],
         "total_circulating_pegged_usd": [row[2] for row in rows]},
        schema={"snap_date": pl.Date, "total_circulating_usd_pegged_usd": pl.Float64, "total_circulating_pegged_usd": pl.Float64},
    )
    # Date 的物理表示是自纪元的天数：先放宽到 Int64 再乘 86,400,000 毫秒（Int32 会溢出），+ 1 个自然日 = 次日 00:00 UTC
    next_midnight = pl.from_epoch(pl.col("snap_date").cast(pl.Int64) * 86_400_000 + 86_400_000, time_unit="ms").dt.replace_time_zone("UTC").cast(TS)
    out = frame.with_columns(next_midnight.alias("available_time")).unique(subset=["snap_date"], keep="last", maintain_order=True).sort("snap_date")
    assert_before_seal(out["snap_date"], what="DefiLlama 稳定币快照")
    return out.select(list(DEFILLAMA_SCHEMA))

# --------------------------------------------------------------------------------------
# 采集单元与计划
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """一个可续传的采集单元：一个归档 / 一页请求 / 一次整表请求。``raw_rel`` 是原始快照相对 Batch 2 根目录的路径。"""

    dataset: str
    key: str  # 状态表主键：归档对象键 / "<product|currency>/<起点戳>_<终点戳>" / "all"
    url: str
    raw_rel: str
    symbol: str = ""  # premium：归档目录名；coinbase：product；deribit：currency
    period: str = ""  # premium：YYYY-MM
    start: datetime | None = None  # 分页请求的窗口起点（含）
    end: datetime | None = None  # 分页请求的窗口终点（含）


def batch2_root(data_ext_root: str | Path) -> Path:
    return Path(data_ext_root) / BATCH2_DIR


def dataset_dir(root: Path, dataset: str) -> Path:
    return root / dataset


def raw_dir(root: Path, dataset: str) -> Path:
    return root / "raw" / dataset


def state_path(root: Path) -> Path:
    return root / "_state.sqlite"


def manifest_dir(root: Path) -> Path:
    return root / "_manifest"


def summary_path(root: Path) -> Path:
    return manifest_dir(root) / "batch2_ingest_summary.json"


def dev_panel_pairs(panel_dir: str | Path, *, sealed_from: datetime = DEV_SEALED_FROM) -> list[tuple[str, str]]:
    """开发面板里出现过的 ``(统一符号, 自然月)``（升序去重）。逐月度分区只读 ``symbol`` 与 ``timestamp``：
    断言面板不越封存线，且分区里的时间戳确实落在目录名标的那个月。"""
    folder = Path(panel_dir)
    files = sorted(folder.glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"开发面板 {folder.as_posix()} 下没有 year=*/month=*/*.parquet")
    pairs: set[tuple[str, str]] = set()
    for path in files:
        period = f"{path.parent.parent.name[5:]}-{path.parent.name[6:]}"
        frame = pl.read_parquet(path, columns=["symbol", "timestamp"])
        assert_before_seal(frame["timestamp"], what=f"开发面板 {path.as_posix()}", sealed_from=sealed_from)
        if frame["timestamp"].dt.strftime("%Y-%m").unique().to_list() != [period]:
            raise ValueError(f"开发面板分区 {path.as_posix()} 里有不在 {period} 的时间戳")
        pairs.update((symbol, period) for symbol in frame["symbol"].unique().to_list())
    return sorted(pairs)


def strip_old_suffix(unified: str) -> str | None:
    """``LUNA_OLD/USDT:USDT`` → ``LUNA/USDT:USDT``：数据适配器把同名复用断层之前的旧行改名 ``<BASE>_OLD``（阶段十二-B），
    这些行对应的归档目录就是同名合约（新旧两段靠月份区分）；不是 ``_OLD`` 改名的符号返回 ``None``。"""
    base, slash, quote = unified.partition("/")
    return f"{base[:-len(OLD_SUFFIX)]}{slash}{quote}" if base.endswith(OLD_SUFFIX) else None


def load_symbol_map(registry_path: str | Path, symbols: Iterable[str]) -> dict[str, str]:
    """统一符号（``BTC/USDT:USDT``）→ 归档目录名（``BTCUSDT``）：取 Batch 1 注册表 ``symbols.parquet`` 的永续行。

    ``_OLD`` 改名的标的按 :func:`strip_old_suffix` 回到同名合约；除此之外缺任何一个直接报错。"""
    registry = pl.read_parquet(registry_path).filter(pl.col("market") == "um")
    table = dict(zip(registry["symbol"].to_list(), registry["vision_symbol"].to_list(), strict=True))
    out: dict[str, str] = {}
    missing: list[str] = []
    for symbol in sorted(set(symbols)):
        original = symbol if symbol in table else strip_old_suffix(symbol)
        if original is not None and original in table:
            out[symbol] = table[original]
        else:
            missing.append(symbol)
    if missing:
        raise KeyError(f"注册表 {registry_path} 里没有 {len(missing)} 个开发面板标的的永续归档目录名，如 {missing[:6]}")
    return out


def premium_units(pairs: Iterable[tuple[str, str]], symbol_map: dict[str, str]) -> list[Unit]:
    """每个 (统一符号, 自然月) 一个归档单元；``symbol_map`` 里没有的符号直接报错（不悄悄跳过）。"""
    units: list[Unit] = []
    for unified, period in sorted(set(pairs)):
        symbol = symbol_map[unified]
        key = premium_key(symbol, period)
        name = f"{symbol}-1h-{period}.zip"
        units.append(Unit(DATASET_OF["premium"], key, f"{CDN_ORIGIN}/{key}", f"raw/{DATASET_OF['premium']}/{symbol}/{name}", symbol, period))
    return units


def hourly_pages(start: datetime, end: datetime, width_hours: int) -> list[tuple[datetime, datetime]]:
    """把 ``[start, end]``（闭区间、整点）切成宽 ``width_hours`` 小时的闭区间页：每页 ``[a, a + width − 1h]``，下一页从 ``a + width`` 开始。"""
    for moment in (start, end):
        if moment.tzinfo is None or moment.minute or moment.second or moment.microsecond:
            raise ValueError(f"分页窗口的两端必须是带时区的整点：{start!r} ~ {end!r}")
    if start > end:
        raise ValueError(f"分页窗口终点 {end!r} 早于起点 {start!r}")
    pages: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor <= end:
        pages.append((cursor, min(cursor + timedelta(hours=width_hours - 1), end)))
        cursor = cursor + timedelta(hours=width_hours)
    return pages


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S")


def coinbase_units(*, products: tuple[str, ...] = COINBASE_PRODUCTS, start: datetime | None = None, end: datetime | None = None) -> list[Unit]:
    """Coinbase 的分页单元：每个标的按 ``hourly_pages(SPECS['coinbase'].start, …, 300)`` 切页，查询串 ``granularity=3600&start&end``（两端都含）。"""
    spec, units = SPECS["coinbase"], []
    for product in products:
        for low, high in hourly_pages(start or spec.start, end or spec.end, COINBASE_PAGE_HOURS):
            name = f"{_stamp(low)}_{_stamp(high)}"
            query = urlencode({"granularity": 3600, "start": _iso(low), "end": _iso(high)})
            units.append(Unit(spec.dataset, f"{product}/{name}", f"{COINBASE_ENDPOINT.format(product=product)}?{query}", f"raw/{spec.dataset}/{product}/{name}.json", product, start=low, end=high))
    return units


def deribit_units(*, currencies: tuple[str, ...] = DERIBIT_CURRENCIES, start: datetime | None = None, end: datetime | None = None) -> list[Unit]:
    """Deribit 的分页单元：每个币种按 ``hourly_pages(SPECS['deribit'].start, …, 721)`` 切页（721 条 < 单页上限 1,000）。"""
    spec, units = SPECS["deribit"], []
    for currency in currencies:
        for low, high in hourly_pages(start or spec.start, end or spec.end, DERIBIT_PAGE_HOURS):
            name = f"{_stamp(low)}_{_stamp(high)}"
            query = urlencode({"currency": currency, "resolution": 3600, "start_timestamp": epoch_ms(low), "end_timestamp": epoch_ms(high)})
            units.append(Unit(spec.dataset, f"{currency}/{name}", f"{DERIBIT_ENDPOINT}?{query}", f"raw/{spec.dataset}/{currency}/{name}.json", currency, start=low, end=high))
    return units


def defillama_unit(*, now: datetime | None = None) -> Unit:
    """DefiLlama 的单次请求；原始快照目录带下载时刻的 UTC 戳（状态已 ``ok`` 时续跑不再请求）。"""
    stamp = _stamp((now or datetime.now(UTC)).replace(minute=0, second=0, microsecond=0))
    return Unit(DATASET_OF["defillama"], "all", DEFILLAMA_ENDPOINT, f"raw/{DATASET_OF['defillama']}/{stamp}/stablecoincharts_all.json")

# --------------------------------------------------------------------------------------
# 下载（可续传）→ 重建
# --------------------------------------------------------------------------------------
Handler = Callable[[Unit], tuple[bytes | None, int] | tuple[bytes | None, int, bool]]  # (原始快照；None = 桶里没有这个归档), 行数[, 已与桶里的 .CHECKSUM 核对]
DISK_PAUSE_SEC = 60.0


@dataclass(frozen=True)
class UnitResult:
    dataset: str
    key: str
    status: str  # ok | missing | failed
    size: int
    n_rows: int
    sha256: str | None
    error: str | None
    checksum_verified: bool = False

    def record(self) -> dict[str, Any]:
        return {
            "key": self.key, "status": self.status, "size": self.size, "n_rows": self.n_rows, "sha256": self.sha256, "error": self.error,
            "checksum_verified": self.checksum_verified, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def premium_handler(client: HttpClient) -> Handler:
    """月度归档：GET zip（404 → ``missing``）→ GET 同名 ``.CHECKSUM`` 核对 sha256 → 解析校验。没有 ``.CHECKSUM`` 或核对不上都不是 ``ok``。"""

    def handle(unit: Unit) -> tuple[bytes | None, int]:
        blob = client.get(unit.url, source="vision")
        if blob is None:
            return None, 0
        text = client.get(unit.url + ".CHECKSUM", source="vision")
        parts = text.decode("ascii", "replace").split() if text else []
        if not parts:
            raise ArchiveError(f"桶里没有 {unit.key}.CHECKSUM，无法核对")
        digest = sha256_hex(blob)
        if parts[0].lower() != digest:
            raise ArchiveError(f"sha256 与 .CHECKSUM 不符：收到 {digest[:12]}…，官方 {parts[0][:12]}…（{unit.key}）")
        return blob, parse_premium_zip(blob, unit.symbol, unit.period).height, True

    return handle


def verify_premium_checksums(
    client: HttpClient, state: StateStore, units: list[Unit], *, workers: int = 4, log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """``--verify-checksums``（只核对、不改任何落盘数据）：对状态 ``ok`` 但尚未记 ``checksum_verified`` 的源 1 归档，逐个重新取桶里的
    ``.CHECKSUM`` 与状态表里的 sha256 比对，一致的补记 ``checksum_verified = 1``（每 2,000 个写一次，中断后原命令重跑即续跑）。
    不一致或取不到 ``.CHECKSUM`` 的只报告、不改记、不重下（Binance 会事后重写归档，换版本须研发团队确认）。"""
    dataset = DATASET_OF["premium"]
    known = state.ok_keys(dataset)
    todo = [(unit, known[unit.key].get("sha256")) for unit in units
            if known.get(unit.key, {}).get("status") == STATUS_OK and not known[unit.key].get("checksum_verified")]
    out: dict[str, Any] = {"n_checked": 0, "n_matched": 0, "n_mismatched": 0, "n_unavailable": 0, "mismatches": []}
    log(f"[{dataset}] .CHECKSUM 复核：待核对 {len(todo)} 个已 ok 且未记核对结果的归档")
    if not todo:
        return out

    def one(item: tuple[Unit, str | None]) -> tuple[str, bool | None]:
        unit, digest = item
        try:
            text = client.get(unit.url + ".CHECKSUM", source="vision")
        except HttpError:
            return unit.key, None
        parts = (text or b"").decode("ascii", "replace").split()
        return unit.key, bool(parts) and parts[0].lower() == digest

    matched, flushed, started = [], 0, time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(todo)))) as pool:
        for key, verdict in pool.map(one, todo):
            out["n_checked"] += 1
            if verdict is None:
                out["n_unavailable"] += 1
            elif verdict:
                out["n_matched"] += 1
                matched.append(key)
            else:
                out["n_mismatched"] += 1
                if len(out["mismatches"]) < 20:
                    out["mismatches"].append(key)
            if out["n_checked"] % 2000 == 0:
                flushed += state.set_checksum_verified(dataset, matched[flushed:])
                log(f"[{dataset}] 已复核 {out['n_checked']} / {len(todo)}（{time.perf_counter() - started:.0f} 秒）")
    state.set_checksum_verified(dataset, matched[flushed:])
    log(f"[{dataset}] .CHECKSUM 复核完成：核对 {out['n_checked']}，一致 {out['n_matched']}，不一致 {out['n_mismatched']}，取不到 {out['n_unavailable']}")
    return out


def page_handler(client: HttpClient, gate: str, parse: Callable[[Unit, bytes], pl.DataFrame]) -> Handler:
    """REST 分页：GET → 解析（解析器自带封存断言）→ 原样落盘响应。404 在这里不是确定结果，按失败处理。"""

    def handle(unit: Unit) -> tuple[bytes | None, int]:
        blob = client.get(unit.url, source=gate)
        if blob is None:
            raise ValueError(f"{unit.key}：HTTP 404（这一页本应存在）")
        return blob, parse(unit, blob).height

    return handle


def defillama_handler(client: HttpClient) -> Handler:
    """整表请求：先按日期截断，再解析；落盘的原始快照是截断后的列表（封存线之后的行不进磁盘）。"""

    def handle(unit: Unit) -> tuple[bytes | None, int]:
        truncated, _dropped = truncate_defillama(client.get(unit.url, source="defillama"))
        return truncated, parse_defillama(truncated).height

    return handle


def _wait_for_disk(
    root: Path, *, min_free_gb: float, min_free_frac: float, sleeper: Callable[[float], None], log: Callable[[str], None],
) -> None:
    warned = False
    while True:
        try:
            check_disk(root, min_free_gb=min_free_gb, min_free_frac=min_free_frac)
            return
        except DiskLow as e:
            if not warned:
                log(f"[disk] {e}；每 {DISK_PAUSE_SEC:.0f} 秒复查一次，恢复后继续")
                warned = True
            sleeper(DISK_PAUSE_SEC)


def download_units(
    state: StateStore, root: Path, units: list[Unit], handler: Handler, *, workers: int, min_free_gb: float = 100.0,
    min_free_frac: float = 0.20, log: Callable[[str], None] = print, sleeper: Callable[[float], None] = time.sleep, commit_every: int = 200,
    report: dict[str, Any] | None = None,
) -> tuple[list[UnitResult], int]:
    """下载一组单元里状态还不是 ``ok`` / ``missing`` 的那些：原始快照原子落盘，结果每 ``commit_every`` 个写一次状态表。

    单元失败（重试耗尽、内容不合规、缺 ``.CHECKSUM``）记 ``failed`` 并继续其余单元；:class:`SealBreach` 在整组结束时抛出
    （登记的停止条件；触发的那一个单元不落盘）。数据盘剩余低于暂停线时每 60 秒复查一次。返回 ``(本轮结果, 续跑跳过的个数)``；
    给了 ``report`` 时另记 ``raw_refetch``（状态为 ok 但原始文件丢失 / 损坏而重取的单元键，阶段二十二-FIX 返工 02）。"""
    if not units:
        return [], 0
    dataset = units[0].dataset
    known = state.ok_keys(dataset)
    todo: list[Unit] = []
    broken: list[str] = []
    for unit in units:
        record = known.get(unit.key, {})
        if record.get("status") == STATUS_OK and (problem := _raw_intact(root, record, unit)) is not None:
            broken.append(f"{unit.key}（{problem}）")  # 阶段二十二-FIX P1-3：状态为 ok 但原始文件被移走 / 损坏，只重取这一个单元
            todo.append(unit)
        elif record.get("status") not in SETTLED:  # failed / 未下载的照常处理；真实无归档（missing）如实保留、不再请求
            todo.append(unit)
    if report is not None:
        report["raw_refetch"] = [line.split("（", 1)[0] for line in broken]
    skipped = len(units) - len(todo)
    log(f"[{dataset}] 单元 {len(units)} 个：已了结 {skipped}，待处理 {len(todo)}")
    if broken:
        log(f"[{dataset}] {len(broken)} 个状态为 ok 的单元原始文件丢失 / 损坏，重新获取：" + "、".join(broken[:5]) + ("…" if len(broken) > 5 else ""))
    if not todo:
        return [], skipped
    results: list[UnitResult] = []
    breach: list[SealBreach] = []
    started = time.perf_counter()

    def flush() -> None:
        if results:
            state.upsert(dataset, [result.record() for result in results])

    def one(unit: Unit) -> UnitResult:
        _wait_for_disk(root, min_free_gb=min_free_gb, min_free_frac=min_free_frac, sleeper=sleeper, log=log)
        try:
            outcome = handler(unit)
            blob, n_rows, verified = outcome[0], outcome[1], len(outcome) > 2 and bool(outcome[2])
        except SealBreach:
            raise
        except Exception as e:  # 重试耗尽（HttpError）/ 内容不合规（ArchiveError、ValueError）/ 落盘失败：记 failed，不中断其余单元
            return UnitResult(dataset, unit.key, STATUS_FAILED, 0, 0, None, f"{type(e).__name__}: {e}"[:500])
        if blob is None:
            return UnitResult(dataset, unit.key, STATUS_MISSING, 0, 0, None, None)
        write_bytes_atomic(blob, root / unit.raw_rel)
        return UnitResult(dataset, unit.key, STATUS_OK, len(blob), n_rows, sha256_hex(blob), None, verified)

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), len(todo)))) as pool:
        futures = [pool.submit(one, unit) for unit in todo]
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except SealBreach as e:
                breach.append(e)
                continue
            if len(results) % commit_every == 0:
                flush()
                log(f"[{dataset}] 已处理 {skipped + len(results)} / {len(units)}（{time.perf_counter() - started:.0f} 秒）")
    flush()
    if breach:
        raise breach[0]
    return results, skipped


def unit_counts(units: list[Unit], known: dict[str, dict[str, Any]]) -> dict[str, int]:
    statuses = [known.get(unit.key, {}).get("status") for unit in units]
    return {
        "n_units": len(units), "n_ok": statuses.count(STATUS_OK), "n_missing": statuses.count(STATUS_MISSING),
        "n_failed": statuses.count(STATUS_FAILED), "n_pending": sum(status is None for status in statuses),
    }


def source_status(counts: dict[str, int]) -> str:
    """六选一的采集状态：全部单元了结（``ok`` 的都已核对通过）才是「已完整下载并验证」；一个都没成功且有过失败是「免费渠道不可获得」。"""
    if counts["n_units"] and counts["n_ok"] + counts["n_missing"] == counts["n_units"]:
        return COMPLETE
    if counts["n_ok"] == 0 and counts["n_failed"]:
        return UNAVAILABLE
    if counts["n_ok"] + counts["n_missing"]:
        return PARTIAL
    return RUNNING


def landing_summary(target: Path, *, n_rows: int, first: Any = None, last: Any = None) -> dict[str, Any]:
    return {
        "n_rows": n_rows, "first": None if first is None else str(first), "last": None if last is None else str(last),
        "parquet_bytes": dir_size_bytes(target), "parquet_files": count_files(target, ".parquet"),
    }

def _extend(current: datetime | None, value: datetime | None, pick: Callable[[Any, Any], Any]) -> datetime | None:
    return current if value is None else (value if current is None else pick(current, value))


def _ok_units(state: StateStore, units: list[Unit]) -> list[Unit]:
    """状态为 ``ok`` 的单元（每轮下载结束后调用）：``missing`` / ``failed`` / 未下载的单元如实缺席，由采集状态（已部分下载）如实反映。"""
    known = state.ok_keys(units[0].dataset)
    return [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK]


def _raw_path(root: Path, unit: Unit) -> Path:
    """单元原始文件的位置。DefiLlama 的快照目录带下载时刻的 UTC 戳（每次规划单元都会生成一个新的戳），续跑时单元自己的 ``raw_rel``
    指向一个并不存在的新目录——按 :func:`build_defillama` 同一规则取已落盘的最新一份；其余数据集的路径是确定的。"""
    if unit.dataset == DATASET_OF["defillama"]:
        files = sorted(raw_dir(root, unit.dataset).glob("*/stablecoincharts_all.json"))
        return files[-1] if files else root / unit.raw_rel
    return root / unit.raw_rel


def _raw_intact(root: Path, record: Mapping[str, Any], unit: Unit) -> str | None:
    """阶段二十二-FIX P1-3：状态为 ``ok`` 的单元，原始文件必须还在、大小与 SHA-256 都与状态表登记的一致。返回不符的原因（None = 完好）。"""
    path = _raw_path(root, unit)
    if not path.exists():
        return "原始文件不在"
    size = record.get("size")
    if size is None or path.stat().st_size != int(size):
        return f"大小 {path.stat().st_size} 与登记的 {size} 不符"
    digest = record.get("sha256")
    if not digest:
        return "状态表没有登记 SHA-256"
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return None if hasher.hexdigest() == digest else "SHA-256 与登记的不同"


@dataclass(frozen=True)
class RawCheck:
    """一个源的只读核对结果（全部只描述，阶段二十二-FIX 返工 01）。

    ``problems`` 是逐个核验出来的不符（原始文件丢失 / 大小或 SHA-256 与登记的不同）；``evidence`` 是缺证——状态库不在、预期非空却核对
    0 项、计划与状态库 / 清单 / 汇总对不上、清单的键集合或逐键字段与状态库不同、计划里还有失败未解的单元（``failed``；真实无归档
    ``missing`` 是确定结果，不算）、上一次发布没有完成。``healthy`` 只在确有单元被逐个核验、且两类都为空时成立；
    退出码：0 健康、1 核验出不符、3 缺证。"""

    source: str
    dataset: str
    n_planned: int
    n_checked: int
    problems: tuple[tuple[str, str], ...]
    evidence: tuple[str, ...]
    counts: dict[str, int]
    state_identity: dict[str, dict[str, int | str]]

    @property
    def healthy(self) -> bool:
        return self.n_checked > 0 and not self.problems and not self.evidence

    @property
    def exit_code(self) -> int:
        return 1 if self.problems else (3 if self.evidence else 0)


def _missing_check(source: str, n_planned: int, reason: str, identity: Mapping[str, Any] | None = None) -> RawCheck:
    return RawCheck(source, DATASET_OF[source], n_planned, 0, (), (reason,), {}, dict(identity or {}))


def check_raw(
    root: Path, units: list[Unit], snapshot: StateSnapshot, *, source: str = "", summary: Mapping[str, Any] | None = None,
) -> RawCheck:
    """只读核对一个源（阶段二十二-FIX P1-3 → 返工 01；``scripts/data_ext/ingest_batch2.py --check-raw``）。

    全程只读：状态取自 :func:`src.data_ext.state.read_snapshot` 的快照（不在原库上打开任何连接），不联网、不下载、不写日志、不导清单。
    逐个核验状态为 ``ok`` 的单元原始文件（:func:`_raw_intact`），并把计划、状态库、逐单元清单、汇总与正式目录交叉核对；
    任何一处对不上都是缺证，不能报健康。``summary`` 传 ``None`` 表示汇总读不出 / 不在；``source`` 只在 ``units`` 为空时用来标注。"""
    if not units:
        return _missing_check(source or "premium", 0, "计划为空：没有任何单元可核对", snapshot.identity)
    dataset = units[0].dataset
    source = SOURCE_OF[dataset]
    known = snapshot.records.get(dataset, {})
    planned, recorded = {unit.key for unit in units}, set(known)
    counts = unit_counts(units, known)
    evidence: list[str] = []
    if len(planned) != len(units):  # 返工复验 B：计划的键必须唯一，否则状态库与清单的逐键核对没有意义
        evidence.append(f"计划里有重复键：{len(units) - len(planned)} 个")
    unrecorded = sorted(planned - recorded)
    if unrecorded:
        evidence.append(f"计划与记录不符：{len(unrecorded)} 个计划单元未下载（状态库里没有记录，如 {unrecorded[0]}）")
    if stale := sorted(recorded - planned):
        evidence.append(f"计划与记录不符：状态库里有 {len(stale)} 个记录不在计划内（如 {stale[0]}）")
    if odd := sorted(key for key, record in known.items() if record.get("status") not in (STATUS_OK, STATUS_MISSING, STATUS_FAILED)):
        evidence.append(f"状态库里有 {len(odd)} 条状态不是 ok / missing / failed 的记录（如 {odd[0]}：{known[odd[0]].get('status')!r}）")
    failed_units = [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_FAILED]
    if failed_units:  # 真实无归档（missing）是确定结果；失败（failed）是未解的——有它就不能判定全量健康
        evidence.append(f"计划未完成：{len(failed_units)} 个单元失败未解（如 {failed_units[0].key}）——存在未解失败，不能判定全量健康")
    ok_units = [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK]
    if not ok_units:
        evidence.append(
            f"预期非空却核对 0 项：{len(units)} 个计划单元里状态为 ok 的是 0 个"
            f"（missing {counts['n_missing']} / failed {counts['n_failed']} / 未登记 {len(unrecorded)}）"
        )
    problems = tuple((unit.key, problem) for unit in ok_units if (problem := _raw_intact(root, known[unit.key], unit)) is not None)
    manifest = manifest_dir(root) / f"{source}.parquet"
    if not manifest.exists():
        evidence.append(f"缺证：逐单元清单 _manifest/{source}.parquet 不在")
    else:
        try:
            listed = pl.read_parquet(manifest)
        except Exception:  # noqa: BLE001 - polars 对坏文件抛哪一种异常由它决定，这里只关心「读不出来」
            listed = None
        if listed is None:
            evidence.append(f"缺证：逐单元清单 _manifest/{source}.parquet 读不出")
        else:
            evidence.extend(_manifest_problems(listed, known))
    entry = ((summary or {}).get("sources") or {}).get(source)
    if summary is None:
        evidence.append(f"缺证：汇总 {summary_path(root).as_posix()} 读不出或不在")
    elif entry is None:
        evidence.append(f"汇总与状态库不符：汇总里没有 {source} 的登记")
    else:
        if entry.get("n_ok") != counts["n_ok"] or entry.get("n_units") != len(units):
            evidence.append(
                f"汇总与状态库不符：汇总登记 {entry.get('n_units')} 个单元 / ok {entry.get('n_ok')}，计划 {len(units)} 个 / 状态库 ok {counts['n_ok']}"
            )
        landed = count_files(dataset_dir(root, dataset), ".parquet")
        if entry.get("parquet_files") is not None and int(entry["parquet_files"]) != landed:
            evidence.append(f"汇总与状态库不符：汇总登记 {entry['parquet_files']} 个 Parquet，正式目录里有 {landed} 个")
    publication = publication_state(root, dataset, snapshot=snapshot)
    if publication["status"] not in SETTLED_STATUSES or not publication["readable"]:
        evidence.append(
            f"上一次发布没有完成，或正式目录不是一份完整的版本（{publication['status']}）：{publication['detail']}"
            "（只读核对不修复；下一次采集该源之前、或 --recover-publication 按发布日志恢复，读回不修复）"
        )
    return RawCheck(source, dataset, len(units), len(ok_units), problems, tuple(evidence), counts, snapshot.identity)


def _same(left: Any, right: Any) -> bool:
    """清单的一个字段与状态库的同一字段是否相同（空值只与空值相同；整数列与 Python 整数按数值比）。"""
    if left is None or right is None:
        return left is None and right is None
    return str(left) == str(right) if isinstance(left, str) or isinstance(right, str) else float(left) == float(right)


def _manifest_problems(listed: pl.DataFrame, records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """逐单元清单对状态库的逐项核对（返工复验 B）：列要齐全、键要唯一、键集合要与状态库相同、逐键的状态 / 大小 / SHA-256 要相同。
    只比条数不够——行数不变、键全错的清单照样过得了条数核对。返回全部不符。"""
    missing = [name for name in ("key", *MANIFEST_FIELDS) if name not in listed.columns]
    if missing:
        return [f"清单与状态库不符：清单缺列 {missing}"]
    keys = [str(key) for key in listed["key"].to_list()]
    out: list[str] = []
    if duplicates := sorted(key for key, times in Counter(keys).items() if times > 1):
        out.append(f"清单键重复：{len(duplicates)} 个键在清单里出现多次（如 {duplicates[0]}）")
    listed_keys = set(keys)
    if extra := sorted(listed_keys - set(records)):
        out.append(f"清单与状态库不符：清单里有 {len(extra)} 个键不在状态库里（如 {extra[0]}）")
    if absent := sorted(set(records) - listed_keys):
        out.append(f"清单与状态库不符：状态库里有 {len(absent)} 个键不在清单里（如 {absent[0]}）")
    rows = {str(row["key"]): row for row in listed.to_dicts()}
    differing = [key for key in sorted(listed_keys & set(records)) if any(not _same(rows[key][name], records[key].get(name)) for name in MANIFEST_FIELDS)]
    if differing:
        head = differing[0]
        fields = "、".join(f"{name} 清单 {rows[head][name]!r} / 状态库 {records[head].get(name)!r}" for name in MANIFEST_FIELDS if not _same(rows[head][name], records[head].get(name)))
        out.append(f"清单与状态库不符：{len(differing)} 个键的逐键字段不同（如 {head}：{fields}）")
    if len(keys) != len(records):
        out.append(f"计划与记录不符：逐单元清单 {len(keys)} 条，状态库 {len(records)} 条")
    return out


def plan_units(source: str, *, panel_dir: Path, registry: Path) -> list[Unit]:
    """一个源的采集计划（采集与只读核对共用同一份： premium 读开发面板与标的注册表，coinbase / deribit 按登记窗口分页，defillama 一个单元）。"""
    if source == "premium":
        pairs = dev_panel_pairs(panel_dir)
        return premium_units(pairs, load_symbol_map(registry, {symbol for symbol, _ in pairs}))
    if source == "coinbase":
        return coinbase_units()
    if source == "deribit":
        return deribit_units()
    return [defillama_unit()]  # 单次请求、零分页：恰好一个采集单元


def check_raw_cli(cfg: DataExtConfig, sources: Iterable[str], *, panel_dir: Path, registry: Path, out: Callable[[str], None] = print) -> tuple[list[RawCheck], int]:
    """``--check-raw`` 的全部流程（阶段二十二-FIX 返工 01）：在建日志目录、建状态库、迁移表结构**之前**就分流的只读路径。

    原盘上不新建、不改写任何文件：状态库经 :func:`src.data_ext.state.read_snapshot` 复制到临时副本后读取（``-wal`` 里掉盘后留下的记录同样读得到），
    汇总与清单只读。库不在、库是空的、预期非空却核对 0 项、计划与状态库 / 清单 / 汇总对不上、清单的键集合或逐键字段与状态库不同、
    计划里还有失败未解的单元、上次发布没完成，一律记缺证并给非零退出码（0 = 全部健康，1 = 核验出不符，3 = 缺证），绝不输出健康。
    返回 ``(逐源结果, 退出码)``。"""
    root = batch2_root(cfg.root)
    out(f"[check-raw] root={root.as_posix()} sources={list(sources)}（只读：不联网、不下载、不写日志、不建库、不导清单、不改任何落盘文件）")
    out("[check-raw] 这条命令只核对原始文件与登记是否一致，不证明正式目录是一份完整的版本：下游要用正式版本，须另行强制调用 --check-publication")
    out(f"[check-raw] panel_dir={panel_dir.as_posix()} registry={registry.as_posix()}")
    path = summary_path(root)
    summary: dict[str, Any] | None = None
    if path.exists():
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            out(f"[check-raw] 汇总读不出（{error}）：按缺证处理")
            summary = None
    snapshot, missing = None, ""
    try:
        snapshot = read_snapshot(state_path(root))
        identity = ", ".join(f"{name} {part['size']} 字节 sha256 {str(part['sha256'])[:12]}" for name, part in snapshot.identity.items())
        out(f"[check-raw] 状态库快照（临时副本）：{identity}；登记 {sum(len(part) for part in snapshot.records.values())} 条")
    except (StateMissing, StateBusy) as error:
        missing = f"缺证：{error}"
    except sqlite3.DatabaseError as error:
        missing = f"缺证：状态库打不开（{type(error).__name__}: {error}）"
    if missing:
        out(f"[check-raw] {missing}")
    checks: list[RawCheck] = []
    for source in sources:
        try:
            units = plan_units(source, panel_dir=panel_dir, registry=registry)
        except (OSError, KeyError, ValueError) as error:  # 开发面板 / 注册表不在：计划建不出来，同样是缺证
            checks.append(_missing_check(source, 0, f"缺证：{source} 的计划建不出来（{type(error).__name__}: {str(error)[:120]}）", snapshot.identity if snapshot else None))
            continue
        if snapshot is None:
            checks.append(_missing_check(source, len(units), missing))
            continue
        checks.append(check_raw(root, units, snapshot, summary=summary))
    for check in checks:
        out(
            f"[{check.source}] 计划 {check.n_planned} 个单元：完整 {check.n_checked - len(check.problems)} / 真实无归档 {check.counts.get('n_missing', 0)} / "
            f"失败 {check.counts.get('n_failed', 0)} / 未下载 {check.counts.get('n_pending', check.n_planned)}；状态为 ok 且逐个核验 {check.n_checked} 个，"
            f"原始文件丢失 / 大小或 SHA-256 与状态表不符 {len(check.problems)} 个，缺证 {len(check.evidence)} 条"
        )
        for key, problem in check.problems[:10]:
            out(f"[{check.source}] {key}：{problem}")
        for line in check.evidence[:10]:
            out(f"[{check.source}] {line}")
    code = max((check.exit_code for check in checks), default=3)
    verdict = {0: "通过", 1: "未通过（核验出不符）", 3: "缺证（不能判定健康）"}[code]
    out(f"[check-raw] 结论：{verdict}；原盘上没有新建或改写任何文件（退出码 {code}）")
    return checks, code


def check_publication_cli(cfg: DataExtConfig, sources: Iterable[str], *, out: Callable[[str], None] = print) -> tuple[list[PublicationCheck], int]:
    """``--check-publication`` 的全部流程（第三轮独立验收）：只读核验每个源的正式目录是不是一份验证过的完整版本（:func:`check_publication`），
    供下游在 ``--check-raw`` 之外强制调用。不联网、不下载、不取发布锁（只探）、不新建、不改写任何文件。
    返回 ``(逐源结果, 退出码)``：0 = 指定的源都是验证过的完整版本；3 = 不是 / 缺证 / 发布停在半途 / 另一个进程正在发布。"""
    root = batch2_root(cfg.root)
    out(f"[check-publication] root={root.as_posix()} sources={list(sources)}（只读：内容级核验正式目录，不新建、不改写任何文件）")
    checks = [check_publication(root, DATASET_OF[source]) for source in sources]
    for check in checks:
        basis = {"journal": "与发布日志登记的当前版本逐文件内容相同", "raw": "没有带证据的发布日志可循，与可信原始页应当落成的内容逐分区相同"}.get(check.basis, "")
        verdict = "正式目录是一份验证过的完整版本" if check.exit_code == 0 else "正式目录不是一份验证过的完整版本"
        out(f"[{check.source}] {verdict}" + (f"（{basis}）" if basis else "") + (f"：{check.detail}" if check.detail else "")
            + f"；发布状态 {check.state['status']}（退出码 {check.exit_code}）")
    code = max((check.exit_code for check in checks), default=3)
    out(f"[check-publication] 结论：{'通过' if code == 0 else '未通过（不能当作一份完整的版本使用）'}；原盘上没有新建或改写任何文件（退出码 {code}）")
    return checks, code


# --------------------------------------------------------------------------------------
# 重建 → 发布（阶段二十二-FIX 返工 02：独立暂存、覆盖不缩减、带日志的两次改名与启动恢复；
# 返工复验 A / B：读回不修复、按唯一键核对历史覆盖、恢复先验证唯一完整副本、清理是独立步骤；
# 第三轮独立验收：发布日志带逐文件内容证据，恢复 / 清理 / 自动删除只认证据，每源一把发布锁，读回闸门区分「一份完整的版本」与「目录恰好在位」）
# --------------------------------------------------------------------------------------
PUBLISH_DIR, STAGING_DIR = "_publish", "_staging"
PUBLISH_FORMAT = 2  # 第 2 版日志带逐文件内容证据（old_evidence / new_evidence）；只有大小的更早版本按「证据不全」处理，不据以恢复或删除
JOURNAL_STATES = ("prepared", "switching", "committed")
SETTLED_STATUSES = ("clean", "unregistered")  # 没有停在半途的发布，也没有被外部改动过的正式目录


class PublishRefused(RuntimeError):
    """重建结果不发布：它覆盖的范围比上一版小（``coverage_shrink``，逐文件行数缩减），或者丢了上一版已有的键（``history_lost``，行数
    不减也挡不住）。上一版原样保留，重建结果移进 ``_staging/<dataset>/refused-*`` 留查；``info`` 记原因、新旧逐文件行数、丢失的键与暂存位置。"""

    def __init__(self, message: str, info: dict[str, Any]) -> None:
        super().__init__(message)
        self.info = info


class PublicationBusy(RuntimeError):
    """另一个进程正持有这个源的发布锁（在重建 / 切换 / 恢复 / 清理）：本进程不动任何目录、不删任何东西。"""


_HELD: dict[tuple[str, str], int] = {}  # 本进程已经持有的发布锁：重建套着发布、发布套着恢复时同一进程里不再重复上锁


def _lock_path(root: Path, dataset: str) -> Path:
    return root / PUBLISH_DIR / f"{dataset}.lock"


def _lock_byte(handle: int) -> None:
    """在句柄当前位置上非阻塞地锁 1 个字节；锁被别人持有时抛 :class:`OSError`。"""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_byte(handle: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(handle, 0, os.SEEK_SET)  # Windows 的字节锁从文件指针位置起算，上锁之后指针已经后移
            msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def publication_lock(root: Path, dataset: str) -> Iterator[None]:
    """一个源的发布锁（``_publish/<dataset>.lock`` 上的排他、非阻塞字节锁）：重建 + 发布、恢复、显式清理全程持有。拿不到即
    :class:`PublicationBusy`——那说明另一个进程正在重建或切换，暂存区里任何一个 ``build-*`` 都可能还在写，本进程一个目录都不动。
    锁文件第一次写操作时建好、之后留在盘上（空文件，内容不变）；锁随持有它的进程结束自动释放，掉电 / 被杀不会留下死锁。
    只读路径（读回、两个只读核对）不取锁。"""
    key = (root.resolve().as_posix() if root.exists() else root.as_posix(), dataset)
    if _HELD.get(key):
        _HELD[key] += 1
        try:
            yield
        finally:
            _HELD[key] -= 1
        return
    path = _lock_path(root, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(str(path), os.O_RDWR | os.O_CREAT)
    try:
        _lock_byte(handle)
    except OSError as error:
        os.close(handle)
        raise PublicationBusy(f"{dataset} 的发布锁正被另一个进程持有（{path.as_posix()}）：不重建、不恢复、不清理，一个目录都不动") from error
    _HELD[key] = 1
    try:
        yield
    finally:
        del _HELD[key]
        try:
            _unlock_byte(handle)
        finally:
            os.close(handle)


def lock_busy(root: Path, dataset: str) -> bool:
    """只读探一下发布锁（``--check-publication`` 用）：锁文件不在 = 从来没有写操作持有过它；在就试着上一把又马上放开，上不到说明另一个
    进程正在重建 / 切换 / 恢复 / 清理。不新建、不改写任何文件；探不了（文件打不开）一律当有人在用。"""
    path = _lock_path(root, dataset)
    if not path.exists():
        return False
    try:
        handle = os.open(str(path), os.O_RDWR)
    except OSError:
        return True
    try:
        _lock_byte(handle)
    except OSError:
        return True
    _unlock_byte(handle)
    os.close(handle)
    return False


def publish_journal(root: Path, dataset: str) -> Path:
    """发布日志 ``_publish/<dataset>.json``：发布期间记每一步（``prepared`` → ``switching`` → ``committed``），完成后留作当前版本的登记。"""
    return root / PUBLISH_DIR / f"{dataset}.json"


def staging_area(root: Path, dataset: str) -> Path:
    """暂存区 ``_staging/<dataset>/``：重建在这里写（``build-*``），被拒绝的重建留在这里（``refused-*``），切换期间旧版暂放在这里（``retired-*``）。"""
    return root / STAGING_DIR / dataset


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


RENAME_ATTEMPTS, RENAME_PAUSE_SEC = 5, 0.2


def _rename_dir(source: Path, target: Path) -> None:
    """目录改名（同一卷内原子）。Windows 上刚写完的目录可能被杀毒 / 索引器短暂占用（``WinError 5``），稍等重试几次；目标已存在时不覆盖、直接报错。"""
    if target.exists():
        raise FileExistsError(f"{target.as_posix()} 已经存在：目录切换不覆盖已有目录")
    for attempt in range(RENAME_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS - 1:
                raise
            time.sleep(RENAME_PAUSE_SEC * (attempt + 1))


def _build_stamp() -> str:
    """暂存目录名的时间戳：进程号 + 微秒，同一秒内的多次重建也不重名。"""
    return f"{os.getpid()}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}"


def _sizes(folder: Path) -> dict[str, int]:
    """目录下全部 Parquet 的 相对路径 → 文件大小（判「哪一版还完整在位」用）。"""
    return {path.relative_to(folder).as_posix(): path.stat().st_size for path in sorted(folder.rglob("*.parquet"))}


def _rows(folder: Path) -> dict[str, int]:
    """目录下全部 Parquet 的 相对路径 → 行数（只读元数据；覆盖范围的度量）。"""
    return {path.relative_to(folder).as_posix(): int(pl.scan_parquet(path).select(pl.len()).collect().item()) for path in sorted(folder.rglob("*.parquet"))}


def _readable_rows(folder: Path) -> tuple[dict[str, int], list[str]]:
    """正式目录的逐文件行数，读不出来的文件（坏文件 / 不是 Parquet 的杂物）跳过并列出：它们不是「上一版好数据」，不受覆盖不缩减的保护。"""
    rows: dict[str, int] = {}
    unreadable: list[str] = []
    for path in sorted(folder.rglob("*.parquet")):
        try:
            rows[path.relative_to(folder).as_posix()] = int(pl.scan_parquet(path).select(pl.len()).collect().item())
        except Exception:  # noqa: BLE001 - polars 对坏文件抛哪一种异常由它决定，这里只关心「读不出来」
            unreadable.append(path.relative_to(folder).as_posix())
    return rows, unreadable


def _intact(folder: Path, sizes: Any) -> bool:
    return isinstance(sizes, dict) and folder.exists() and _sizes(folder) == sizes


def _current_rows(root: Path, dataset: str) -> dict[str, int]:
    """上一版成功覆盖的范围：正式目录当前在位的逐文件行数（没有目录 = 空范围）。有发布日志且正式目录与日志的登记逐文件一致时直接取日志；
    返工之前落的盘没有日志，就读目录本身。"""
    target = dataset_dir(root, dataset)
    if not target.exists():
        return {}
    sizes = _sizes(target)
    journal = publish_journal(root, dataset)
    if journal.exists():
        try:
            record = json.loads(journal.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        if record.get("state") == "committed" and record.get("new") == sizes:
            return dict(record.get("new_rows") or {})
    return _readable_rows(target)[0]


def _write_journal(path: Path, record: Mapping[str, Any]) -> None:
    """发布日志原子写并落盘（先写临时文件、fsync、再改名）：改名之前日志必须已经在盘上。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write((json.dumps(record, ensure_ascii=False, indent=1, default=str) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


LEFTOVER_PREFIXES: tuple[str, ...] = ("retired-", "build-", "refused-", "damaged-")  # 暂存区里可以被显式清掉的条目
LEFTOVER_ROLES: tuple[tuple[str, str], ...] = (
    ("retired-", "旧版目录"), ("build-", "新版本暂存"), ("refused-", "被拒绝的重建"), ("damaged-", "挪开的正式目录"),
)
EVIDENCE_FIELDS = ("size", "sha256", "n_rows", "n_keys", "keys_sha256")  # 一个 Parquet 的内容证据：字节身份 + 业务覆盖


class PublicationInterrupted(RuntimeError):
    """读回前的只读闸门（:func:`assert_readable`）拒绝放行：正式目录现在不是一份完整的版本——上一次发布中断、正式目录在发布之后被外部增删
    或改写、或没有日志可循时它与状态库登记的成功范围对不上。读取不修复、不删除任何目录；恢复是独立步骤（采集该源之前自动做，或
    ``ingest_batch2.py --recover-publication``）。"""


def _load_journal(journal: Path) -> tuple[dict[str, Any] | None, str]:
    """发布日志 → ``(记录, 读不出的原因)``：日志不在是 ``(None, "")``；读不出、不是 JSON、状态不是三种之一、``new`` 段不成形都算读不出。"""
    if not journal.exists():
        return None, ""
    try:
        loaded = json.loads(journal.read_text(encoding="utf-8"))
        state, new = loaded["state"], loaded.get("new")
        if state not in JOURNAL_STATES or not isinstance(new, dict) or not isinstance(loaded, dict):
            raise ValueError(f"状态 {state!r} 或 new 段不成形")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, f"发布日志读不出（{type(error).__name__}: {error}）"
    return loaded, ""


def _evidenced(record: Mapping[str, Any] | None) -> bool:
    """日志带逐文件内容证据（第 :data:`PUBLISH_FORMAT` 版）：只有这种日志能据以恢复、删除与核验正式目录；只有大小的更早版本不算。"""
    return bool(record) and record.get("format") == PUBLISH_FORMAT and isinstance(record.get("new_evidence"), dict)


# ---- 内容证据（第三轮独立验收：发布在写入时登记，恢复与删除之前比对）-------------------------------------
def _canonical_keys(frame: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """键列的规范形式：时间 → 纪元毫秒、日期 → 纪元天数的十进制整数字符串，其余列按字符串原样；去重升序。只依赖键的取值。"""
    parts = []
    for name in names:
        column, dtype = pl.col(name), frame.schema[name]
        if dtype == pl.Date:
            parts.append(column.cast(pl.Int64).cast(pl.String))
        elif isinstance(dtype, pl.Datetime):
            parts.append(column.dt.epoch("ms").cast(pl.String))
        else:
            parts.append(column.cast(pl.String))
    return frame.select(parts).unique().sort(names)


def _keys_digest(frame: pl.DataFrame) -> str:
    """规范形式的键逐行以 ``|`` 连接后的 SHA-256：与 Parquet 的编码、行序、文件大小都无关。"""
    lines = frame.select(pl.concat_str([pl.col(name) for name in frame.columns], separator="|").alias("line"))["line"].str.join("\n").item()
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _frame_facts(frame: pl.DataFrame, dataset: str) -> dict[str, Any]:
    """一帧的业务覆盖：行数、唯一键数、键摘要（键列见 :data:`KEY_COLUMNS`）。"""
    keys = _canonical_keys(frame, list(KEY_COLUMNS[dataset]))
    return {"n_rows": frame.height, "n_keys": keys.height, "keys_sha256": _keys_digest(keys)}


def folder_evidence(folder: Path, dataset: str) -> dict[str, dict[str, Any]]:
    """一个目录的内容证据：每个 Parquet 的相对路径 → :data:`EVIDENCE_FIELDS`。文件字节读出来算 SHA-256；读不出 / 缺键列的文件后三项记
    ``None``（它不是一份可用的数据，身份照样登记）。目录不在返回 ``{}``。"""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.rglob("*.parquet")):
        blob = path.read_bytes()
        fact: dict[str, Any] = {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "n_rows": None, "n_keys": None, "keys_sha256": None}
        try:
            fact.update(_frame_facts(pl.read_parquet(io.BytesIO(blob)), dataset))
        except Exception:  # noqa: BLE001 - polars 对坏文件抛哪一种异常由它决定，这里只关心「读不出」
            pass
        out[path.relative_to(folder).as_posix()] = fact
    return out


def _same_content(evidence: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Mapping[str, Any]] | None) -> bool:
    """两个目录逐文件内容相同：文件集合相同，每个文件的五项证据都相同。没有登记（``None``）、或两边都没有文件，都不算相同。"""
    if not registered or set(evidence) != set(registered):
        return False
    return all(all(evidence[rel][field] == registered[rel][field] for field in EVIDENCE_FIELDS) for rel in evidence)


def _same_coverage(evidence: Mapping[str, Mapping[str, Any]], expected: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """逐文件比业务覆盖（文件集合、行数、唯一键数、键摘要），返回不符清单（空 = 相同）：「目录里的版本」对「可信原始页应当落成的内容」。"""
    problems = [f"文件集合不同：{rel} 只在{'目录' if rel in evidence else '原始页应当落成的内容'}里" for rel in sorted(set(evidence) ^ set(expected))]
    for rel in sorted(set(evidence) & set(expected)):
        mine, want = evidence[rel], expected[rel]
        if mine["n_rows"] is None:
            problems.append(f"{rel} 读不出")
        elif differing := [label for field, label in (("n_rows", "行数"), ("n_keys", "唯一键数"), ("keys_sha256", "键的取值")) if mine[field] != want[field]]:
            problems.append(
                f"{rel}：{'、'.join(differing)}不同（目录里 {mine['n_rows']} 行 / {mine['n_keys']} 个键，原始页应当是 {want['n_rows']} 行 / {want['n_keys']} 个键）"
            )
    return problems


def _unit_of_key(dataset: str, key: str) -> Unit | None:
    """状态库里的一个键 → 它的采集单元（与 :func:`premium_units` / :func:`coinbase_units` / :func:`deribit_units` 的键规则互逆）。"""
    if dataset == DATASET_OF["premium"]:
        match = PREMIUM_KEY.search(key)
        if not match:
            return None
        symbol, period = match.group(1), match.group(2)
        return Unit(dataset, key, f"{CDN_ORIGIN}/{key}", f"raw/{dataset}/{symbol}/{symbol}-1h-{period}.zip", symbol, period)
    if dataset == DATASET_OF["defillama"]:
        return defillama_unit()
    label, _, name = key.partition("/")
    return Unit(dataset, key, "", f"raw/{dataset}/{label}/{name}.json", label)


def _parse_raw(unit: Unit, blob: bytes) -> pl.DataFrame:
    if unit.dataset == DATASET_OF["premium"]:
        return parse_premium_zip(blob, unit.symbol, unit.period)
    if unit.dataset == DATASET_OF["coinbase"]:
        return parse_coinbase_candles(blob, unit.symbol)
    if unit.dataset == DATASET_OF["deribit"]:
        return parse_deribit_page(blob, unit.symbol)
    return parse_defillama(blob)


def raw_evidence(root: Path, dataset: str, snapshot: StateSnapshot | None = None) -> tuple[dict[str, dict[str, Any]] | None, str]:
    """从可信原始页推出「这个源现在应当落成的内容」：状态库里每个 ``ok`` 单元的原始文件都在、大小与 SHA-256 与登记一致才算可信；逐单元解析、
    按分区归并成落盘时的样子（溢价按月份分区、分页源每个标的 / 币种一个文件并按时间去重升序、独立快照一个文件），给出每个分区的
    行数 / 唯一键数 / 键摘要。任何一个 ``ok`` 单元的原始页不可信或解析不了都推不出完整证据：返回 ``(None, 原因)``。"""
    ok = {key: record for key, record in (snapshot or read_snapshot(state_path(root))).records.get(dataset, {}).items() if record.get("status") == STATUS_OK}
    if not ok:
        return None, "状态库里没有 ok 的单元"
    groups: dict[str, list[pl.DataFrame]] = {}
    for key, record in sorted(ok.items()):
        unit = _unit_of_key(dataset, key)
        if unit is None:
            return None, f"状态库里的键 {key} 不是这个源的采集单元"
        if problem := _raw_intact(root, record, unit):
            return None, f"原始页不可信：{key}（{problem}）"
        try:
            frame = _parse_raw(unit, _raw_path(root, unit).read_bytes())
        except Exception as error:  # noqa: BLE001 - 解析器抛哪一种异常由它决定，这里只关心「推不出」
            return None, f"原始页解析不了：{key}（{type(error).__name__}: {str(error)[:80]}）"
        groups.setdefault(next(iter(_partitions(dataset, [key]))), []).append(frame)
    expected: dict[str, dict[str, Any]] = {}
    for rel, frames in groups.items():
        if dataset == DATASET_OF["defillama"]:
            landed = frames[0]
        else:
            landed = pl.concat(frames, how="vertical").sort(["open_time", "symbol"] if dataset == DATASET_OF["premium"] else ["open_time"])
        if dataset not in (DATASET_OF["premium"], DATASET_OF["defillama"]):
            landed = landed.unique(subset=["open_time"], keep="last", maintain_order=True).sort("open_time")
        expected[rel] = _frame_facts(landed.select(list(LANDING_SCHEMA[dataset])), dataset)
    return expected, ""


def _folder_facts(root: Path, folder: Path, role: str, record: Mapping[str, Any] | None) -> dict[str, Any]:
    """一个候选目录的只读描述：角色、相对路径、Parquet 文件数、字节数、读得出的行数合计、读不出的文件，以及它与发布日志登记的哪一版逐文件相同。"""
    rows, unreadable = _readable_rows(folder)
    sizes = _sizes(folder)
    matches = [name for name in ("old", "new") if record is not None and isinstance(record.get(name), dict) and record[name] == sizes]
    return {
        "role": role, "path": folder.relative_to(root).as_posix(), "parquet_files": len(sizes), "bytes": sum(sizes.values()),
        "n_rows": sum(rows.values()), "unreadable": unreadable[:5], "matches": matches,
    }


def _candidates(root: Path, dataset: str, record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """正式目录与暂存区里每一个可能是完整版本的目录（:func:`_folder_facts`），恢复诊断用。"""
    target, area = dataset_dir(root, dataset), staging_area(root, dataset)
    named = {str(record[key]): role for key, role in (("retired", "旧版目录"), ("staging", "新版本暂存")) if record is not None and record.get(key)}
    out = [_folder_facts(root, target, "正式目录", record)] if target.exists() else []
    for path in sorted(area.iterdir()) if area.exists() else []:
        if path.is_dir():
            role = named.get(path.relative_to(root).as_posix()) or next((label for prefix, label in LEFTOVER_ROLES if path.name.startswith(prefix)), "暂存")
            out.append(_folder_facts(root, path, role, record))
    return out


def _registered_scope(dataset: str, records: Mapping[str, Mapping[str, Any]]) -> dict[str, int] | None:
    """状态库里 ``ok`` 单元应当落成的分区 → 登记的行数合计（逐分区相加）；没有 ``ok`` 单元返回 ``None``。"""
    ok = {key: record for key, record in records.items() if record.get("status") == STATUS_OK}
    if not ok:
        return None
    rows: dict[str, int] = {}
    for key, record in ok.items():
        rel = next(iter(_partitions(dataset, [key])))
        rows[rel] = rows.get(rel, 0) + int(record.get("n_rows") or 0)
    return rows


def _legacy_problem(root: Path, dataset: str, snapshot: StateSnapshot | None) -> str:
    """没有可循的发布日志时，正式目录与「另有一份持久登记」（状态库里 ``ok`` 单元的成功范围）对不上的原因（空串 = 一致）：文件集合要恰好是
    这些单元应当落成的分区，逐分区行数要与登记的行数合计相同。只读 Parquet 元数据、不解码数据——这是读回闸门的便宜核对，不是内容证明
    （内容证明见 :func:`verify_formal`）。状态库读不出、没有 ``ok`` 单元同样算对不上。"""
    target = dataset_dir(root, dataset)
    if not target.exists():
        return "正式目录不在"
    if snapshot is None:
        try:
            snapshot = read_snapshot(state_path(root))
        except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
            return f"状态库读不出（{type(error).__name__}: {error}），无从核对正式目录"
    scope = _registered_scope(dataset, snapshot.records.get(dataset, {}))
    if scope is None:
        return "状态库里没有 ok 的单元，无从核对正式目录"
    rows, unreadable = _readable_rows(target)
    if unreadable:
        return f"{len(unreadable)} 个 Parquet 读不出（如 {unreadable[0]}）"
    if set(rows) != set(scope):
        return f"文件集合与状态库里 ok 单元应当落成的分区对不上（如 {sorted(set(rows) ^ set(scope))[:3]}）"
    if odd := sorted(rel for rel in rows if rows[rel] != scope[rel]):
        return f"{len(odd)} 个分区的行数与状态库登记的不同（如 {odd[0]}：目录里 {rows[odd[0]]} 行，登记 {scope[odd[0]]} 行）"
    return ""


def publication_state(root: Path, dataset: str, *, snapshot: StateSnapshot | None = None) -> dict[str, Any]:
    """只读判断一个源的发布状态（不修复、不删除、不取锁、不解码 Parquet 数据）。

    ``readable`` = 正式目录现在是一份完整的版本、读回可以放行（:func:`assert_readable` 只看它）：有发布日志时看它是不是日志登记的某一版
    （逐文件大小，``modified`` 不算），没有可循的日志时看它与状态库登记的成功范围是否一致（:func:`_legacy_problem`）——只是「目录在位」不算。
    ``settled`` = 没有停在半途的发布、暂存区没有旧版目录、且 ``readable``。``status`` 五选一：``clean``（已提交、正式目录与日志登记的当前版本
    一致、暂存区没有旧版目录）/ ``unregistered``（没有发布日志）/ ``modified``（已提交，但正式目录与日志登记的当前版本不一致：发布之后被外部
    增删或改写）/ ``interrupted`` / ``unreadable``（日志读不出）。``evidenced`` = 日志带逐文件内容证据；``candidates`` 逐个列出候选目录；
    ``leftovers`` 是暂存区里还没清掉的旧版目录；``empty`` = 这个源还什么都没有（没有发布日志、没有正式目录、暂存区没有旧版目录）——那不是
    「中断」，读回照常放行、只是没有文件。显式清理不以这里的便宜判断为准，另做 :func:`verify_formal` 的内容核验。"""
    journal, target, area = publish_journal(root, dataset), dataset_dir(root, dataset), staging_area(root, dataset)
    leftovers = sorted(path.name for path in area.glob("retired-*")) if area.exists() else []
    record, unreadable = _load_journal(journal)
    if journal.exists() and record is None:  # 日志读不出：读回按「没有可循的日志」那一套判；恢复与清理一律拒绝
        problem = _legacy_problem(root, dataset, snapshot)
        return {
            "status": "unreadable", "detail": unreadable, "leftovers": leftovers, "readable": not problem and not leftovers,
            "settled": False, "evidenced": False, "problem": problem, "empty": False, "has_previous": False, "candidates": _candidates(root, dataset, None),
        }
    if record is None:
        problem = "" if not target.exists() and not leftovers else _legacy_problem(root, dataset, snapshot)  # 什么都没有不是「对不上」
        empty = not target.exists() and not leftovers
        where = "正式目录不在：还没有落盘" if empty else "正式目录不在" if not target.exists() else "正式目录与状态库登记的成功范围一致" if not problem else problem
        return {
            "status": "interrupted" if leftovers else "unregistered", "detail": f"没有发布日志，{where}" + (f"，暂存区留着旧版目录 {leftovers[:3]}" if leftovers else ""),
            "leftovers": leftovers, "readable": not problem and not empty, "settled": not leftovers and not problem and not empty, "evidenced": False,
            "problem": problem, "empty": empty, "has_previous": False, "candidates": _candidates(root, dataset, None),
        }
    state, old, new = record["state"], record.get("old"), record["new"]
    evidenced = _evidenced(record)
    out: dict[str, Any] = {
        "leftovers": leftovers, "evidenced": evidenced, "problem": "", "empty": False,
        "has_previous": evidenced and isinstance(record.get("old_evidence"), dict),  # 日志登记过上一版：可能有一份验证过的旧副本可读
        "candidates": _candidates(root, dataset, record),
    }
    if state == "committed" and _intact(target, new):
        if not leftovers:
            return {**out, "status": "clean", "detail": "", "readable": True, "settled": True}
        return {**out, "status": "interrupted", "detail": f"已提交，但旧版目录 {leftovers[:3]} 还没清掉", "readable": True, "settled": True}
    if state == "committed":  # 已提交却没有一次改名能再发生：正式目录与登记不一致只能是发布之后被外部增删或改写（与暂存区有没有旧版目录无关）
        return {
            **out, "status": "modified", "readable": False, "settled": False,
            "detail": "正式目录与发布日志登记的当前版本不一致（发布之后被外部增删或改写）" + (f"；暂存区留着旧版目录 {leftovers[:3]}" if leftovers else ""),
        }
    return {
        **out, "status": "interrupted", "readable": target.exists() and (_intact(target, old) or _intact(target, new)), "settled": False,
        "detail": f"发布停在 {state}：正式目录{'在位' if target.exists() else '不在'}，暂存 {record.get('staging')}，旧版 {record.get('retired')}",
    }


def _candidates_text(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "没有找到任何候选副本"
    parts = []
    for item in candidates:
        text = f"{item['role']} {item['path']}（{item['parquet_files']} 个 Parquet、{item['n_rows']} 行"
        text += f"、{len(item['unreadable'])} 个读不出" if item["unreadable"] else ""
        text += f"、与发布日志登记的 {' / '.join(item['matches'])} 逐文件相同" if item["matches"] else ""
        parts.append(text + "）")
    return "候选副本：" + "；".join(parts)


def assert_readable(root: Path, dataset: str) -> dict[str, Any]:
    """读回之前的只读闸门：正式目录必须是一份完整的版本才放行；否则抛 :class:`PublicationInterrupted`，不动任何目录。这个源还什么都没有
    （``empty``）时放行——读回得到的是「没有文件」，不是一份残缺的版本。"""
    state = publication_state(root, dataset)
    if not state["readable"] and not state["empty"]:
        hint = "要读上一版须显式要求（load_batch2(root, dataset, previous=True)），且只读经过验证的副本；" if state["has_previous"] else ""
        raise PublicationInterrupted(
            f"{dataset} 的正式目录现在不是一份完整的版本（{state['status']}：{state['detail']}），读取之前先恢复。"
            f"读取与只读核对都不修复、不删除任何目录；{_candidates_text(state['candidates'])}。{hint}"
            "恢复是独立步骤：下一次采集该源之前自动做，或显式运行 scripts/data_ext/ingest_batch2.py --recover-publication"
        )
    return state


def verify_formal(root: Path, dataset: str, *, snapshot: StateSnapshot | None = None) -> dict[str, Any]:
    """深核验：正式目录是不是一份**验证过的完整版本**。只在发布 / 恢复 / 清理与 ``--check-publication`` 里做（要读全部 Parquet 的字节），
    高频的读回闸门不做（:func:`assert_readable` 只看 :func:`publication_state`）。只读，不改任何文件。两种依据：

    * ``journal``：发布日志带证据，正式目录逐文件的大小与 SHA-256 与日志登记的当前版本相同（大小相同而内容不同的改写同样认得出）；
    * ``raw``：没有带证据的日志可循（返工之前落的盘、日志丢失 / 读不出 / 只有大小）时，逐文件的业务覆盖——文件集合、行数、唯一键数、
      键摘要——与可信原始页应当落成的内容相同（:func:`raw_evidence`）。

    返回 ``{"verified", "basis", "detail", "evidence", "version", "in_flight"}``：``version`` 是日志登记的发布时刻；``in_flight`` 表示发布日志
    停在半途（这时哪怕内容对得上也不据以清理）。"""
    journal, target = publish_journal(root, dataset), dataset_dir(root, dataset)
    record, unreadable = _load_journal(journal)
    state = publication_state(root, dataset, snapshot=snapshot)
    out: dict[str, Any] = {
        "verified": False, "basis": "", "detail": "", "evidence": None, "version": None, "in_flight": bool(record) and record["state"] != "committed",
    }
    if not target.exists():
        return {**out, "detail": "正式目录不在"}
    evidence = folder_evidence(target, dataset)
    out["evidence"] = evidence
    if _evidenced(record):
        out["version"] = record.get("published_at")
        if _same_content(evidence, record["new_evidence"]):
            return {**out, "verified": True, "basis": "journal"}
        return {**out, "detail": f"正式目录与发布日志登记的当前版本内容不同（{state['status']}：{state['detail']}）"}
    expected, problem = raw_evidence(root, dataset, snapshot)
    if expected is None:
        return {**out, "detail": f"没有带证据的发布日志可循（{unreadable or '日志不在，或只有大小没有内容证据'}），可信原始页又推不出证据：{problem}"}
    problems = _same_coverage(evidence, expected)
    if problems:
        return {**out, "detail": f"没有带证据的发布日志可循，正式目录与可信原始页应当落成的内容对不上（{len(problems)} 处，如 {problems[0]}）"}
    return {**out, "verified": True, "basis": "raw"}


def _partitions(dataset: str, keys: Iterable[str]) -> set[str]:
    """一批采集单元应当落成的 Parquet 相对路径：溢价按 (归档目录名, YYYY-MM) 归到月度分区，分页源每个标的 / 币种一个文件，独立快照一个文件。"""
    if dataset == DATASET_OF["premium"]:
        return {_premium_part(match.group(2)) for match in map(PREMIUM_KEY.search, keys) if match}
    if dataset == DATASET_OF["defillama"]:
        return {"data.parquet"}
    return {key.split("/", 1)[0] + ".parquet" for key in keys}


@dataclass(frozen=True)
class PublicationCheck:
    """一个源的只读发布检查（``scripts/data_ext/ingest_batch2.py --check-publication``）：``exit_code`` 0 = 正式目录是一份验证过的完整版本；
    3 = 不是、或缺证 / 发布停在半途 / 另一个进程正在发布。``basis`` 是核验依据（``journal`` / ``raw`` / 空）。"""

    source: str
    dataset: str
    exit_code: int
    basis: str
    detail: str
    state: dict[str, Any]


def check_publication(root: Path, dataset: str) -> PublicationCheck:
    """只读核验正式目录（内容级），供下游在 ``--check-raw`` 之外强制调用：原始文件完好、下载计划完成、这一批已发布、当前可研究是四个不同判断，
    ``--check-raw`` 只管第一个。不新建、不改写任何文件（发布锁只探不取）。"""
    source = SOURCE_OF[dataset]
    state = {key: value for key, value in publication_state(root, dataset).items() if key != "candidates"}
    if lock_busy(root, dataset):
        return PublicationCheck(source, dataset, 3, "", "另一个进程正在重建 / 切换 / 恢复 / 清理这个源：现在不能判定正式版本", state)
    proof = verify_formal(root, dataset)
    if not proof["verified"]:
        return PublicationCheck(source, dataset, 3, proof["basis"], proof["detail"], state)
    if proof["in_flight"]:
        return PublicationCheck(source, dataset, 3, proof["basis"], f"发布停在半途（{state['status']}：{state['detail']}）：先 --recover-publication", state)
    return PublicationCheck(source, dataset, 0, proof["basis"], "", state)


def _orphan_problem(root: Path, dataset: str, folder: Path, snapshot: StateSnapshot | None = None) -> str | None:
    """没有发布日志可循的旧版目录能不能认作「完整的上一版」，返回不符的原因（``None`` = 认得）。两道：

    1. 与状态库里 ``ok`` 单元登记的成功范围比（状态库是另有一份持久记录，不随发布日志一起丢）：文件集合与逐分区行数合计都要相同；
    2. 与可信原始页应当落成的内容比业务覆盖（:func:`raw_evidence`：文件集合、行数、唯一键数、键摘要）——行数相同而时间键被平移过的副本在
       这一道被认出来；原始页推不出证据同样算认不出，不自动选定。"""
    rows, unreadable = _readable_rows(folder)
    if unreadable:
        return f"{len(unreadable)} 个 Parquet 读不出（如 {unreadable[0]}）"
    if not rows:
        return "没有 Parquet"
    try:
        snapshot = snapshot or read_snapshot(state_path(root))
    except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
        return f"状态库读不出（{type(error).__name__}: {error}）"
    scope = _registered_scope(dataset, snapshot.records.get(dataset, {}))
    if scope is None:
        return "状态库里没有 ok 的单元"
    if set(rows) != set(scope):
        return f"文件集合与状态库里 ok 的单元对不上（如 {sorted(set(rows) ^ set(scope))[:3]}）"
    registered = sum(scope.values())
    if sum(rows.values()) != registered:
        return f"行数合计 {sum(rows.values())} 与状态库里 ok 单元登记的 {registered} 不同"
    expected, problem = raw_evidence(root, dataset, snapshot)
    if expected is None:
        return f"可信原始页推不出应当落成的内容（{problem}），确认不了这份副本"
    if odd := _same_coverage(folder_evidence(folder, dataset), expected):
        return f"与可信原始页应当落成的内容对不上：{odd[0]}"
    return None


def _content_digest(folder: Path) -> str:
    """目录内容的摘要（全部 Parquet 的相对路径与 SHA-256）：判两个候选是不是同一份内容。"""
    hasher = hashlib.sha256()
    for path in sorted(folder.rglob("*.parquet")):
        hasher.update(path.relative_to(folder).as_posix().encode("utf-8"))
        hasher.update(hashlib.sha256(path.read_bytes()).digest())
    return hasher.hexdigest()


def _remove(path: Path) -> None:
    """删掉一个暂存条目（目录连根、文件单个）；失败原样抛 :class:`OSError`——调用方据此把它记成「留下了」，不记「已移除」。"""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _move_aside(folder: Path, area: Path, prefix: str) -> Path:
    """把一个损坏 / 来源不明的目录原子地挪进暂存区（``<prefix>-<stamp>``），不删除。"""
    area.mkdir(parents=True, exist_ok=True)
    aside = area / f"{prefix}-{_build_stamp()}"
    _rename_dir(folder, aside)
    return aside


def recover_publication(root: Path, dataset: str, *, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """把一次中断的发布收尾——只在采集该源之前（:func:`_rebuild`）或显式的恢复步骤（``ingest_batch2.py --recover-publication``）里调用；
    读回（:func:`landing_files`）与只读核对（:func:`check_raw`）从不调用它。全程持有发布锁。

    每一步都先验证「唯一完整的副本」再原子改名；**不删除任何目录**——旧版目录 ``retired-*``、中断 / 被拒绝的暂存 ``build-*`` / ``refused-*``、
    挪开的损坏正式目录 ``damaged-*`` 都留着，由 :func:`cleanup_publication` 显式清理。验证只认证据：带证据的发布日志登记的逐文件内容，
    或者（没有日志可循时）可信原始页应当落成的内容——文件名、文件集合、行数、文件大小都足以被同尺寸的改动骗过，不单独作数。判不出、
    证据不全、或完整的副本不止一份 / 一份都没有时不动任何目录、抛错（交人工检查）。返回 ``{"action": …}``：

    * ``none``：没有中断的发布；``orphans_kept``：正式目录在位，暂存区的旧版目录没有日志可循、不删；
    * ``restored_orphan`` / ``restored_previous``：把验证过的上一版换回正式目录（前者没有日志：先与状态库登记的成功范围比，再与可信原始页
      应当落成的内容逐分区比）；
    * ``abandoned_build``：切换还没开始，上一版（或「还没有版本」）原样在位——上一版重新登记为当前版本，或（本来就没有版本）丢弃发布登记；
      ``kept_new``：第二次改名其实已经完成，按已提交收尾；
    * ``already_published``：已提交且正式目录完整；``modified_outside_publish``：正式目录是发布之后被外部改动的，不是中断。"""
    journal, area = publish_journal(root, dataset), staging_area(root, dataset)
    target = dataset_dir(root, dataset)
    tell = log or (lambda message: None)
    with publication_lock(root, dataset):
        record, unreadable = _load_journal(journal)
        if journal.exists() and record is None:
            raise RuntimeError(f"{dataset} 的发布日志读不出或不完整（{unreadable}）：不动任何目录，请人工检查 {journal.as_posix()}")
        if record is None:
            orphans = sorted(area.glob("retired-*")) if area.exists() else []
            if not orphans:
                return {"action": "none"}
            names = [path.name for path in orphans]
            if target.exists():
                tell(f"[publish] {dataset}：正式目录在位，暂存区留着 {len(orphans)} 个没有发布日志的旧版目录 {names[:3]}：不删除（显式清理：--cleanup-publication）")
                return {"action": "orphans_kept", "kept": names}
            try:
                snapshot = read_snapshot(state_path(root))
            except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
                raise RuntimeError(
                    f"{dataset} 的正式目录不在，状态库又读不出（{type(error).__name__}: {error}），确认不了暂存区里 {len(orphans)} 个旧版目录哪一份完整："
                    f"不动任何目录，请人工检查 {area.as_posix()}"
                ) from error
            problems = {path.name: problem for path in orphans if (problem := _orphan_problem(root, dataset, path, snapshot))}
            if problems or len({_content_digest(path) for path in orphans}) != 1:
                why = "；".join(f"{name}：{problem}" for name, problem in problems.items()) or "各份内容不同"
                raise RuntimeError(
                    f"{dataset} 的正式目录不在，暂存区有 {len(orphans)} 个没有发布日志的旧版目录，确认不了唯一完整的副本（{why}）："
                    f"不动任何目录，请人工检查 {area.as_posix()}"
                )
            evidence = folder_evidence(orphans[0], dataset)
            _rename_dir(orphans[0], target)
            # 换回去的这一版从此有登记：发布日志记下它的逐文件内容证据（依据可信原始页），之后的读回与清理不必再从头推
            _write_journal(journal, {
                "format": PUBLISH_FORMAT, "dataset": dataset, "state": "committed", "target": target.relative_to(root).as_posix(),
                "staging": "", "retired": "", "old": None, "new": {rel: fact["size"] for rel, fact in evidence.items()}, "old_rows": {}, "new_rows": _rows(target),
                "old_evidence": None, "new_evidence": evidence, "n_rows": sum(fact["n_rows"] or 0 for fact in evidence.values()),
                "first": None, "last": None, "built_at": None, "published_at": None, "recovered_at": _now(), "recovery": "restored_orphan（依据可信原始页）",
            })
            tell(f"[publish] {dataset}：没有发布日志、正式目录不在——{orphans[0].name} 与可信原始页应当落成的内容逐分区相同，原子地换回正式目录并登记（其余 {len(orphans) - 1} 份内容相同，留着）")
            return {"action": "restored_orphan", "kept": names[1:], "basis": "raw"}
        if not _evidenced(record):  # 只有大小、没有内容证据的更早日志：哪一版都验证不了
            raise RuntimeError(f"{dataset} 的发布中断在哪一步判不出（发布日志没有逐文件内容证据，是第 {record.get('format')} 版）：不动任何目录，请人工检查 {journal.as_posix()}")
        state = record["state"]
        staging, retired = (root / record[key] if record.get(key) else None for key in ("staging", "retired"))

        def matches(folder: Path | None, registered: Any) -> bool:
            return folder is not None and folder.exists() and _same_content(folder_evidence(folder, dataset), registered)

        def reseated(note: str, action: str) -> dict[str, Any]:
            """在位的上一版重新登记为当前版本（证据沿用切换之前登记的上一版证据）：发布日志不丢——丢了它，这一版就得按「没有日志可循」
            与状态库当前的成功范围比，新下载的单元会让它白白被判成对不上。"""
            record.update(
                state="committed", new=record["old"], new_evidence=record["old_evidence"], new_rows=dict(record.get("old_rows") or {}),
                old=None, old_evidence=None, old_rows={}, n_rows=sum((record.get("old_rows") or {}).values()), first=None, last=None,
                published_at=None, recovered_at=_now(), recovery=action, cleanup={"removed": [], "kept": [], "error": ""},
            )
            _write_journal(journal, record)
            tell(f"[publish] {dataset}：{note}")
            return {"action": action}

        if state == "committed" and matches(target, record["new_evidence"]):
            tell(f"[publish] {dataset}：发布已提交，新版完整在位（旧版目录与暂存不删，显式清理：--cleanup-publication）")
            return {"action": "already_published"}
        if matches(target, record["new_evidence"]):  # 第二次改名其实已经完成，日志还停在 switching
            record.update(state="committed", recovered_at=_now())
            _write_journal(journal, record)
            tell(f"[publish] {dataset}：第二次改名其实已经完成：按已提交收尾，新版在位（旧版目录不删，显式清理：--cleanup-publication）")
            return {"action": "kept_new"}
        if matches(target, record["old_evidence"]):  # 上一版原样在位：一次改名都没发生
            return reseated("切换还没开始：上一版原样在位，发布登记改为重新登记上一版（还没发布的暂存不删，显式清理：--cleanup-publication）", "abandoned_build")
        if record["old"] is None and not target.exists():  #「还没有版本」原样在位：一次改名都没发生，没有可登记的版本
            journal.unlink(missing_ok=True)
            tell(f"[publish] {dataset}：切换还没开始：丢弃发布登记，上一版（「还没有版本」）原样在位（还没发布的暂存不删，显式清理：--cleanup-publication）")
            return {"action": "abandoned_build"}
        if matches(retired, record["old_evidence"]) and not target.exists():  # 切换中断在两次改名之间：旧版目录与日志登记的上一版逐文件内容相同
            _rename_dir(retired, target)
            return reseated("切换中断在两次改名之间：旧版目录与发布日志登记的上一版逐文件内容相同，原子地换回正式目录并重新登记（新版暂存不删）", "restored_previous")
        if matches(retired, record["old_evidence"]) and target.exists():  # 正式目录与两版的登记都对不上（损坏 / 来源不明），旧版目录完整：挪开正式目录、换回上一版
            aside = _move_aside(target, area, "damaged")
            _rename_dir(retired, target)
            return reseated(f"正式目录与发布日志登记的两版都对不上：挪到 {aside.name} 留查，把验证过的上一版换回正式目录并重新登记", "restored_previous")
        if state == "committed" and target.exists() and (retired is None or not retired.exists()):  # 发布早已完成，正式目录是之后被外部改动的：不是中断，留给下一次重建按「上一版」处理
            tell(f"[publish] {dataset}：正式目录与发布日志登记的当前版本不一致（发布之后被外部改动）")
            return {"action": "modified_outside_publish"}
        raise RuntimeError(f"{dataset} 的发布中断在哪一步判不出（日志状态 {state}）：不动任何目录，请人工检查 {journal.as_posix()}")


def cleanup_publication(root: Path, dataset: str, *, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """显式清理暂存区（``ingest_batch2.py --cleanup-publication``；读回与只读核对从不调用）。先过三道，过不了就一个都不删：

    1. 发布锁拿得到——另一个进程正在重建 / 切换 / 恢复时不清理（暂存区里可能还有正在写的 ``build-*``）；
    2. 没有停在半途、或读不出的发布日志（停在半途先 ``--recover-publication``）；
    3. 正式目录是一份**验证过的完整版本**（:func:`verify_formal`：与发布日志登记的当前版本逐文件内容相同，或与可信原始页应当落成的内容逐分区
       相同）——缺日志、目录是空壳、文件读不出、同大小损坏、候选冲突时都在这一道被挡住，原样保留现场。

    三道都过了，暂存区里的旧版 ``retired-*``、中断的 ``build-*``、被拒绝的重建 ``refused-*``（连同说明 ``.json``）、挪开的 ``damaged-*`` 才是用不到的：
    逐个删除并核对确实不在了；删不掉的留在 ``kept`` 里带原因，不记进 ``removed``。其余名字的条目不认，一律留着。
    返回 ``{"removed": [目录名], "kept": [留下的], "refused": [没删的原因], "basis": 核验依据}``。"""
    area, tell = staging_area(root, dataset), log or (lambda message: None)
    entries = sorted(area.iterdir()) if area.exists() else []
    names = [path.name for path in entries]
    try:
        with publication_lock(root, dataset):
            journal = publish_journal(root, dataset)
            record, unreadable = _load_journal(journal)
            if journal.exists() and record is None:
                reason = f"发布日志读不出（{unreadable}）：分不清有没有停在半途的发布"
            elif record is not None and record["state"] != "committed":
                reason = f"上一次发布停在 {record['state']}、还没收尾：先 --recover-publication"
            else:
                reason = ""
            if reason:
                tell(f"[publish] {dataset}：{reason}；暂存区不清理" + (f"，{len(names)} 个条目原样保留" if names else ""))
                return {"removed": [], "kept": names, "refused": [reason], "basis": ""}
            proof = verify_formal(root, dataset)
            if not proof["verified"]:
                reason = f"正式目录不是一份验证过的完整版本（{proof['detail']}）"
                tell(f"[publish] {dataset}：{reason}；暂存区不清理" + (f"，{len(names)} 个条目原样保留" if names else ""))
                return {"removed": [], "kept": names, "refused": [reason], "basis": proof["basis"]}
            removed, kept = [], []
            for path in entries:
                if not path.name.startswith(LEFTOVER_PREFIXES):
                    kept.append(path.name)
                    continue
                try:
                    _remove(path)
                except OSError as error:
                    tell(f"[publish] {dataset}：{path.name} 删不掉（{type(error).__name__}: {str(error)[:120]}），留着")
                    kept.append(path.name)
                    continue
                if path.exists():
                    tell(f"[publish] {dataset}：{path.name} 删除之后目录还在，留着（不记「已移除」）")
                    kept.append(path.name)
                    continue
                removed.append(path.name)
    except PublicationBusy as error:
        tell(f"[publish] {dataset}：{error}")
        return {"removed": [], "kept": names, "refused": [str(error)], "basis": ""}
    if removed:
        tell(f"[publish] {dataset}：正式目录是一份验证过的完整版本（依据 {proof['basis']}），清掉暂存区里用不到的 {removed}")
    return {"removed": removed, "kept": kept, "refused": [], "basis": proof["basis"]}


def _rebuild(
    root: Path, dataset: str, expected: set[str], write: Callable[[Path], tuple[int, Any, Any]],
) -> dict[str, Any]:
    """在独立暂存目录里整体重建一个源（``write(staging)`` 返回 ``(行数, 最早, 最晚)``），写完核对文件集合，再经 :func:`_publish` 切换到正式目录。
    重建、发布全程持有发布锁。写的过程中抛错（分页解析失败、掉盘 …）或文件集合与预期不符时删掉暂存、原样抛出——上一版始终完整在位。

    开头先把上一次中断的发布收尾（:func:`recover_publication`：只在这里与显式恢复里做，读回从不做），再清掉上次崩溃留下的 ``build-*``
    （两处自动删除之一）：发布锁在本进程手里，不可能还有进程在写它；收尾之后没有日志再把它登记为待切换的版本；它从没发布过、也没有登记过
    内容证据，重建一遍就有。删不掉也不碍事（新的暂存目录另起名字）。"""
    with publication_lock(root, dataset):
        recover_publication(root, dataset)
        area, stamp = staging_area(root, dataset), _build_stamp()
        for stale in sorted(area.glob("build-*")) if area.exists() else []:
            try:
                _remove(stale)
            except OSError:
                pass
        staging = area / f"build-{stamp}"
        staging.mkdir(parents=True)
        try:
            n_rows, first, last = write(staging)
            written = set(_sizes(staging))
            if written != expected:
                raise RuntimeError(
                    f"重建 {dataset} 写出 {len(written)} 个 Parquet、预期 {len(expected)} 个"
                    f"（缺 {sorted(expected - written)[:3]}、多 {sorted(written - expected)[:3]}）：放弃发布，上一版原样保留"
                )
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return _publish(root, dataset, staging, expected, n_rows=n_rows, first=first, last=last, stamp=stamp)


def _discard_retired(root: Path, dataset: str, target: Path, retired: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """提交之后自动删除上一版（两处自动删除之二，也是唯一的常规自动删除）——只认发布日志登记的证据：正式目录逐文件内容与登记的当前版本相同、
    ``retired-*`` 与登记的上一版相同（上一版本来就不在时 ``retired`` 不该存在），两样都成立才删；删完核对确实不在了。任何一样不成立、或删除
    失败：原样留着，如实记进 ``kept`` / ``error``，不记 ``removed``，留给显式清理。"""
    out: dict[str, Any] = {"removed": [], "kept": [], "error": ""}
    if not retired.exists():
        return out | {"note": "没有旧版目录可删"}
    out["kept"] = [retired.name]
    if record.get("old") is None:
        return out | {"error": "日志登记没有上一版，却多出一个旧版目录"}
    problems = [
        f"{name}和发布日志登记的内容证据对不上" for name, folder, registered in (("正式目录", target, record["new_evidence"]), ("旧版目录", retired, record["old_evidence"]))
        if not _same_content(folder_evidence(folder, dataset), registered)
    ]
    if problems:
        return out | {"error": "；".join(problems) + "：不能确认换上去的是登记过的那一版"}
    try:
        _remove(retired)
    except OSError as error:
        return out | {"error": f"{type(error).__name__}: {str(error)[:200]}"}
    if retired.exists():
        return out | {"error": "删除之后目录还在"}
    return {"removed": [retired.name], "kept": [], "error": ""}


def _keys(folder: Path, dataset: str) -> dict[str, pl.DataFrame]:
    """目录下全部 Parquet 的 相对路径 → 唯一键（升序；键列见 :data:`KEY_COLUMNS`）。读不出来的文件跳过：它们不是「上一版好数据」。"""
    names = list(KEY_COLUMNS[dataset])
    out: dict[str, pl.DataFrame] = {}
    for path in sorted(folder.rglob("*.parquet")):
        try:
            out[path.relative_to(folder).as_posix()] = pl.read_parquet(path, columns=names).unique().sort(names)
        except Exception:  # noqa: BLE001 - polars 对坏文件抛哪一种异常由它决定，这里只关心「读不出来」
            pass
    return out


def _lost_keys(dataset: str, old: dict[str, pl.DataFrame], new: dict[str, pl.DataFrame]) -> dict[str, dict[str, Any]]:
    """上一版有、新版本没有的键，逐文件（anti-join）：``{文件: {"n_lost", "n_old", "n_new", "first_keys"}}``。"""
    names = list(KEY_COLUMNS[dataset])
    out: dict[str, dict[str, Any]] = {}
    for rel, frame in old.items():
        missing = frame.join(new[rel], on=names, how="anti") if rel in new else frame
        if missing.height:
            out[rel] = {
                "n_lost": int(missing.height), "n_old": int(frame.height), "n_new": int(new[rel].height) if rel in new else 0,
                "first_keys": [str(value) for value in missing.row(0)],
            }
    return out


def _refusal_text(dataset: str, shrunk: dict[str, Any], lost: dict[str, Any], staged: str) -> str:
    if shrunk:
        head = next(iter(shrunk))
        text = f"重建 {dataset} 的覆盖比上一版小（{len(shrunk)} 个文件，如 {head}：{shrunk[head][0]} → {shrunk[head][1]} 行）"
        text += f"；另丢 {sum(item['n_lost'] for item in lost.values())} 个上一版已有的键（history_lost）" if lost else ""
        return text + f"：不发布，上一版原样保留，重建结果留在 {staged}"
    head = next(iter(lost))
    return (
        f"重建 {dataset} 行数不减、却丢了上一版已有的 {sum(item['n_lost'] for item in lost.values())} 个键（history_lost；{len(lost)} 个文件，"
        f"如 {head}：{lost[head]['first_keys']}）：不发布，上一版原样保留，重建结果留在 {staged}"
    )


def _publish(
    root: Path, dataset: str, staging: Path, expected: set[str], *, n_rows: int, first: Any, last: Any, stamp: str,
) -> dict[str, Any]:
    """把暂存里的新版本切换到正式目录（调用方 :func:`_rebuild` 持有发布锁）。先核对待发布数据（返工复验 B）：逐文件行数必须盖住上一版的成功
    范围（只增不减），且上一版已有的唯一键（:data:`KEY_COLUMNS`）一个都不能少——行数不减挡不住「补回另一页、旧页消失」；任何一项不过即
    :class:`PublishRefused`、上一版原样保留、新版本移进暂存区留查。

    通过后**先登记发布证据再改名**（第三轮独立验收）：两版每个 Parquet 的大小 / SHA-256 / 行数 / 唯一键摘要写进发布日志，之后恢复、清理与
    提交后的自动删除（:func:`_discard_retired`）都只认这份证据。两次改名（正式 → ``retired-*``、暂存 → 正式）任何时刻中断都能由
    :func:`recover_publication`（采集该源之前、或显式恢复）回到完整的一版；读回自己不修复，正式目录不完整时直接拒绝（:func:`assert_readable`）。"""
    target, journal = dataset_dir(root, dataset), publish_journal(root, dataset)
    new_rows, old_rows = _rows(staging), _current_rows(root, dataset)
    lost = _lost_keys(dataset, _keys(target, dataset) if target.exists() else {}, _keys(staging, dataset))
    publication: dict[str, Any] = {
        "published": True, "kept_previous": False, "reason": "", "staged": None, "rows": new_rows, "previous_rows": old_rows,
        "n_rows": int(n_rows), "first": None if first is None else str(first), "last": None if last is None else str(last), "shrunk": {}, "lost_keys": lost,
    }
    shrunk = {rel: [old, new_rows.get(rel)] for rel, old in old_rows.items() if new_rows.get(rel) is None or new_rows[rel] < old}
    if shrunk or lost:
        refused = staging.with_name(f"refused-{stamp}")
        _rename_dir(staging, refused)
        publication.update(
            published=False, kept_previous=True, reason="coverage_shrink" if shrunk else "history_lost",
            staged=refused.relative_to(root).as_posix(), shrunk=shrunk, lost_keys=lost,
        )
        write_json_atomic(publication, refused.with_suffix(".json"))
        raise PublishRefused(_refusal_text(dataset, shrunk, lost, publication["staged"]), publication)
    if not expected and not target.exists():
        shutil.rmtree(staging, ignore_errors=True)
        publication.update(published=False, reason="nothing_to_publish")
    else:
        retired = staging_area(root, dataset) / f"retired-{stamp}"
        record: dict[str, Any] = {
            "format": PUBLISH_FORMAT, "dataset": dataset, "state": "prepared",
            "target": target.relative_to(root).as_posix(), "staging": staging.relative_to(root).as_posix(), "retired": retired.relative_to(root).as_posix(),
            "old": _sizes(target) if target.exists() else None, "new": _sizes(staging), "old_rows": old_rows, "new_rows": new_rows,
            "old_evidence": folder_evidence(target, dataset) if target.exists() else None, "new_evidence": folder_evidence(staging, dataset),
            "n_rows": publication["n_rows"], "first": publication["first"], "last": publication["last"], "built_at": _now(),
        }
        _write_journal(journal, record)
        record["state"] = "switching"
        _write_journal(journal, record)
        try:
            if target.exists():
                _rename_dir(target, retired)
            _rename_dir(staging, target)
        except BaseException:
            if not target.exists() and retired.exists():
                _rename_dir(retired, target)  # 新版本没能就位：把上一版换回去
            shutil.rmtree(staging, ignore_errors=True)
            journal.unlink(missing_ok=True)
            raise
        record.update(state="committed", published_at=_now())
        _write_journal(journal, record)
        record["cleanup"] = _discard_retired(root, dataset, target, retired, record)
        _write_journal(journal, record)  # 自动删除的结果（删掉了什么 / 为什么留着）也是发布登记的一部分
        publication["published_at"] = record["published_at"]
        publication["cleanup"] = record["cleanup"]
    return {
        "n_rows": publication["n_rows"], "first": publication["first"], "last": publication["last"],
        "parquet_files": len(new_rows) if publication["published"] else count_files(target, ".parquet"),
        "parquet_bytes": dir_size_bytes(target), "publication": publication,
    }


def _premium_part(period: str) -> str:
    return f"year={period[:4]}/month={period[5:]}/data.parquet"


def build_premium(root: Path, state: StateStore, units: list[Unit]) -> dict[str, Any]:
    """从原始归档重建 ``binance_um_premium_1h/year=YYYY/month=MM/data.parquet``（每次从零重建）：只收 ``ok`` 的归档，``missing`` 的如实缺席。"""
    by_period: dict[str, list[Unit]] = {}
    for unit in _ok_units(state, units):
        by_period.setdefault(unit.period, []).append(unit)

    def write(staging: Path) -> tuple[int, Any, Any]:
        rows, first, last = 0, None, None
        for period, members in sorted(by_period.items()):
            frame = pl.concat([parse_premium_zip((root / unit.raw_rel).read_bytes(), unit.symbol, period) for unit in members], how="vertical")
            frame = frame.sort(["open_time", "symbol"])
            assert_before_seal(frame["open_time"], what=f"溢价指数 {period} 分区")
            write_parquet_atomic(frame, staging / _premium_part(period))
            rows += frame.height
            first, last = _extend(first, frame["open_time"].min(), min), _extend(last, frame["open_time"].max(), max)
        return rows, first, last

    return _rebuild(root, DATASET_OF["premium"], {_premium_part(period) for period in by_period}, write)


def build_pages(root: Path, state: StateStore, units: list[Unit], parse: Callable[[Unit], pl.DataFrame]) -> dict[str, Any]:
    """从原始分页重建每个标的 / 币种一个 Parquet（``<label>.parquet``）：按 ``open_time`` 去重保留最后一条、升序。"""
    dataset = units[0].dataset
    groups: dict[str, list[Unit]] = {}
    for unit in _ok_units(state, units):
        groups.setdefault(unit.symbol, []).append(unit)

    def write(staging: Path) -> tuple[int, Any, Any]:
        rows, first, last = 0, None, None
        for label, members in sorted(groups.items()):
            frame = pl.concat([parse(unit) for unit in members], how="vertical")
            frame = frame.unique(subset=["open_time"], keep="last", maintain_order=True).sort("open_time")
            assert_before_seal(frame["open_time"], what=f"{dataset} {label}")
            write_parquet_atomic(frame, staging / f"{label}.parquet")
            rows += frame.height
            first, last = _extend(first, frame["open_time"].min(), min), _extend(last, frame["open_time"].max(), max)
        return rows, first, last

    return _rebuild(root, dataset, {f"{label}.parquet" for label in groups}, write)


def build_defillama(root: Path, state: StateStore) -> dict[str, Any]:
    """从最新一份截断快照重建 ``defillama_stablecoins_1d/data.parquet``。"""
    if state.ok_keys(DATASET_OF["defillama"]).get("all", {}).get("status") != STATUS_OK:
        raise RuntimeError("DefiLlama 还没有成功的快照，先下载再重建")
    files = sorted(raw_dir(root, DATASET_OF["defillama"]).glob("*/stablecoincharts_all.json"))
    if not files:
        raise FileNotFoundError(f"状态为 ok 的 DefiLlama 快照不在 {raw_dir(root, DATASET_OF['defillama']).as_posix()}")
    frame = parse_defillama(files[-1].read_bytes())
    return _rebuild(
        root, DATASET_OF["defillama"], {"data.parquet"},
        lambda staging: (write_parquet_atomic(frame, staging / "data.parquet"), frame.height, frame["snap_date"].min(), frame["snap_date"].max())[1:],
    )


def source_summary(
    source: str, units: list[Unit], state: StateStore, root: Path, landing: Mapping[str, Any], *, download: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """一个源的采集摘要。阶段二十二-FIX 返工 02 另记 ``partial_download``（状态不是「已完整下载并验证」）、``download_retry_failed``
    （状态为 ok 的单元原始文件受损后重取仍失败的个数与键）与 ``publication``（这一版是否发布、是否因覆盖缩减而保留了上一版）。

    第三轮独立验收：四个判断分开记，不给自动化留「下载成功 = 新版本可用」的误会——``raw_valid``（状态为 ok 的单元原始文件本轮都核验过完好：
    下载那一步逐个查过、坏了的重取，重取仍失败的已不是 ok）/ ``plan_complete``（``status`` 是「已完整下载并验证」）/ ``published``（这一轮的重建
    已经切换成正式目录）/ ``researchable``（正式目录现在是一份完整的版本，:func:`publication_state` 的 ``readable``）。发布被拒时 ``published``
    为 False、``version`` 是 ``previous``（在位的是上一版）、``researchable`` 照实记上一版可不可读。"""
    known = state.ok_keys(DATASET_OF[source])
    errors = [{"key": unit.key, "error": known[unit.key].get("error")} for unit in units if known.get(unit.key, {}).get("status") == STATUS_FAILED]
    status = source_status(unit_counts(units, known))
    failed = sorted((download or {}).get("download_retry_failed", []))
    published = bool((landing.get("publication") or {}).get("published"))
    readable = bool(publication_state(root, DATASET_OF[source])["readable"])
    return {
        "dataset": DATASET_OF[source], "status": status, **unit_counts(units, known),
        "n_checksum_verified": sum(1 for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK and known[unit.key].get("checksum_verified")),
        **landing,
        "partial_download": status != COMPLETE,
        "plan_complete": status == COMPLETE, "raw_valid": not failed, "published": published, "researchable": readable,
        "version": "current" if published else "previous" if readable else None,
        "download_retry_failed": len(failed), "download_retry_failed_keys": failed[:20], "raw_refetch": int((download or {}).get("n_raw_refetch", 0)),
        "raw_bytes": dir_size_bytes(raw_dir(root, DATASET_OF[source])), "n_errors": len(errors), "errors": errors[:20],
        "built_at": _now(),
    }


@dataclass(frozen=True)
class IngestSettings:
    workers: int
    min_free_gb: float = 100.0
    min_free_frac: float = 0.20
    log: Callable[[str], None] = print
    sleeper: Callable[[float], None] = time.sleep


def _set_gates(client: HttpClient, cfg: DataExtConfig) -> HttpClient:
    """归档源用配置的并发与限速；三个 REST 源各自单路、每 0.25 秒一个请求（任一数据源的并发都不超过 ``cfg.workers``）。"""
    client.gate("vision", workers=cfg.workers, rate_per_sec=cfg.rate_per_sec)
    for source in ("coinbase", "defillama", "deribit"):
        client.gate(source, workers=1, rate_per_sec=REST_RATE_PER_SEC)
    return client


def make_batch2_client(cfg: DataExtConfig) -> HttpClient:
    """沿用数据扩展底座的 HTTP 客户端：退避、重试、熔断与 ``configs/data_ext.yaml`` 的网络设置完全一致。"""
    client = HttpClient(
        proxy=cfg.proxy, timeout_sec=cfg.timeout_sec, workers=cfg.workers, rate_per_sec=cfg.rate_per_sec,
        max_attempts=cfg.max_attempts, backoff_base=cfg.backoff_base_sec, backoff_cap=cfg.backoff_cap_sec,
    )
    return _set_gates(client, cfg)


def _download(state: StateStore, root: Path, units: list[Unit], handler: Handler, workers: int, settings: IngestSettings) -> dict[str, Any]:
    """下载并返回续跑信息（阶段二十二-FIX 返工 02）：状态为 ok 但原始文件受损而重取的单元（``raw_refetch``）里，这一轮仍然失败的那些
    （``download_retry_failed``）——它们的行只存在于上一版里，重建时不得把上一版换掉。"""
    report: dict[str, Any] = {}
    results, skipped = download_units(
        state, root, units, handler, workers=workers, min_free_gb=settings.min_free_gb, min_free_frac=settings.min_free_frac,
        log=settings.log, sleeper=settings.sleeper, report=report,
    )
    refetch = set(report.get("raw_refetch", []))
    failed = sorted(refetch & {result.key for result in results if result.status == STATUS_FAILED})
    return {"n_raw_refetch": len(refetch), "download_retry_failed": failed, "skipped": skipped}


def _finish(
    source: str, units: list[Unit], state: StateStore, root: Path, build: Callable[[], dict[str, Any]], download: Mapping[str, Any],
) -> dict[str, Any]:
    """重建并发布；覆盖比上一版小（:class:`PublishRefused`）时不发布，摘要如实登记「已部分下载 / 保留了上一版」。"""
    dataset = DATASET_OF[source]
    try:
        landing = build()
    except PublishRefused as refused:
        landing = {
            **landing_summary(dataset_dir(root, dataset), n_rows=sum(refused.info["previous_rows"].values())),
            "publication": dict(refused.info),
        }
    return source_summary(source, units, state, root, landing, download=download)


def ingest_premium(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    download = _download(state, root, units, premium_handler(client), settings.workers, settings)
    return _finish("premium", units, state, root, lambda: build_premium(root, state, units), download)


def _ingest_pages(
    source: str, client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings, parse: Callable[[Unit, bytes], pl.DataFrame],
) -> dict[str, Any]:
    download = _download(state, root, units, page_handler(client, source, parse), 1, settings)
    return _finish(
        source, units, state, root, lambda: build_pages(root, state, units, lambda unit: parse(unit, (root / unit.raw_rel).read_bytes())), download
    )


def ingest_coinbase(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    return _ingest_pages("coinbase", client, state, root, units, settings, lambda unit, blob: parse_coinbase_candles(blob, unit.symbol))


def ingest_deribit(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    return _ingest_pages("deribit", client, state, root, units, settings, lambda unit, blob: parse_deribit_page(blob, unit.symbol))


def ingest_defillama(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    units = units or [defillama_unit()]
    download = _download(state, root, units, defillama_handler(client), 1, settings)
    if state.ok_keys(DATASET_OF["defillama"]).get("all", {}).get("status") != STATUS_OK:  # 重取失败：上一版原样保留，如实登记
        target = dataset_dir(root, DATASET_OF["defillama"])
        rows = _current_rows(root, DATASET_OF["defillama"])
        landing = {
            **landing_summary(target, n_rows=sum(rows.values())),
            "publication": {"published": False, "kept_previous": True, "reason": "no_ok_snapshot", "staged": None, "rows": {}, "previous_rows": rows, "shrunk": {}, "lost_keys": {}},
        }
        return source_summary("defillama", units, state, root, landing, download=download)
    return _finish("defillama", units, state, root, lambda: build_defillama(root, state), download)


INGESTORS: dict[str, Callable[[HttpClient, StateStore, Path, list[Unit], IngestSettings], dict[str, Any]]] = {
    "premium": ingest_premium, "coinbase": ingest_coinbase, "defillama": ingest_defillama, "deribit": ingest_deribit,
}


def write_ingest_summary(root: Path, summaries: dict[str, dict[str, Any]], *, proxy_used: bool, smoke: bool = False) -> dict[str, Any]:
    """把各源摘要并入 ``_manifest/batch2_ingest_summary.json``（分次 ``--sources`` 调用累积，只认四类源）。

    ``complete`` 只说下载（四类源的状态都是「已完整下载并验证」）；``usable``（第三轮独立验收）才是「新版本可用」：四类源都在、每一源
    这一轮的重建都已发布（``published``）且正式目录现在可研究（``researchable``）。发布被拒、或某源还没有带这两个判断的摘要时 ``usable``
    是 False——汇总不得宣告新版本可用。"""
    path = summary_path(root)
    merged: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sources = {**(merged.get("sources") or {}), **summaries}
    out: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "smoke": smoke,
        "proxy_used": bool(proxy_used) or bool(merged.get("proxy_used")),  # 分次调用累积：任何一次用过代理就记 True
        "window": {"start": DEV_START.isoformat(), "end": DEV_END.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "complete": all(sources.get(source, {}).get("status") == COMPLETE for source in SOURCES),
        "usable": all(bool(sources[source].get("published")) and bool(sources[source].get("researchable")) for source in SOURCES if source in sources)
        and all(source in sources for source in SOURCES),
        "sources": {source: sources[source] for source in SOURCES if source in sources},
    }
    write_json_atomic(out, path)
    return out


def export_manifests(root: Path, state: StateStore) -> dict[str, int]:
    """把状态表里 Batch 2 四个数据集的逐采集单元记录导出成 ``_manifest/<source>.parquet``（登记第 3.4 节的逐归档 / 逐页清单；
    只读状态表、不改它）。返回每个源的记录数。"""
    counts: dict[str, int] = {}
    for source, dataset in DATASET_OF.items():
        records = state.ok_keys(dataset)
        frame = pl.DataFrame({
            "key": list(records), **{name: [record.get(name) for record in records.values()] for name in ("status", "size", "n_rows", "sha256", "checksum_verified", "error")},
        })
        write_parquet_atomic(frame, manifest_dir(root) / f"{source}.parquet")
        counts[source] = frame.height
    return counts


# --------------------------------------------------------------------------------------
# 只读读回
# --------------------------------------------------------------------------------------
def _landed_files(dataset: str, folder: Path) -> list[Path]:
    pattern = "year=*/month=*/*.parquet" if dataset == DATASET_OF["premium"] else "*.parquet"
    return sorted(folder.glob(pattern))


def landing_files(root: Path, dataset: str) -> list[Path]:
    """正式目录下的全部 Parquet。读之前只过一道只读闸门（:func:`assert_readable`）：上一次发布中断、发布之后被外部增删或改写、或没有日志可循
    而与状态库登记的成功范围对不上时直接拒绝、不修复也不删除——恢复是独立步骤（采集该源之前自动做，或 ``--recover-publication``）；
    放行时读到的只能是完整的一版（这个源还什么都没有时是空列表）。"""
    state = assert_readable(root, dataset)
    return [] if state["empty"] else _landed_files(dataset, dataset_dir(root, dataset))


def _load_landed(dataset: str, files: list[Path], where: str) -> pl.DataFrame:
    if not files:
        raise FileNotFoundError(f"{dataset} 还没有落盘（{where}）")
    frame = pl.concat([pl.read_parquet(path) for path in files], how="vertical")
    frame = frame.select([pl.col(name).cast(dtype) for name, dtype in LANDING_SCHEMA[dataset].items()])
    stamp = "snap_date" if dataset == DATASET_OF["defillama"] else "open_time"
    assert_before_seal(frame[stamp], what=f"Batch 2 {dataset}")
    return frame.sort(stamp)


def load_batch2(root: Path, dataset: str, *, previous: bool = False) -> pl.DataFrame:
    """只读读回一个源的长表（来源说明见 :func:`read_batch2`）：统一成登记的 Schema、按时间列升序，并断言不越封存线。"""
    return read_batch2(root, dataset, previous=previous)[0]


def read_batch2(root: Path, dataset: str, *, previous: bool = False) -> tuple[pl.DataFrame, dict[str, Any]]:
    """只读读回一个源的长表及其来源说明 ``(长表, 来源)``。

    正式目录现在不是一份完整的版本时默认拒绝（:class:`PublicationInterrupted`）。``previous=True`` 是调用方的显式要求：允许改读**验证过的
    上一版**——暂存区里的 ``retired-*`` 逐文件内容与发布日志登记的上一版证据相同（:func:`_same_content`）；没有带证据的日志、或没有这样的
    副本，照样拒绝。来源说明记 ``source``（``formal`` / ``previous``）、``version``（发布时刻，或上一版的目录名与它被替换的时刻）、
    ``fallback_reason``（为什么没有读正式目录）与当时的发布状态。"""
    state = publication_state(root, dataset)
    record, _ = _load_journal(publish_journal(root, dataset))
    brief = {key: state[key] for key in ("status", "detail", "readable", "settled", "leftovers")}
    if state["readable"] or state["empty"]:
        folder = dataset_dir(root, dataset)
        provenance: dict[str, Any] = {"source": "formal", "version": record.get("published_at") if _evidenced(record) else None, "fallback_reason": None, "publication": brief}
        return _load_landed(dataset, _landed_files(dataset, folder), folder.as_posix()), provenance
    if not previous:
        assert_readable(root, dataset)
    record = record if _evidenced(record) and isinstance(record.get("old_evidence"), dict) else None
    area = staging_area(root, dataset)
    copies = sorted(area.glob("retired-*")) if record is not None and area.exists() else []
    for path in copies:
        if _same_content(folder_evidence(path, dataset), record["old_evidence"]):
            provenance = {
                "source": "previous", "version": {"retired": path.name, "replaced_at": record.get("built_at")},
                "fallback_reason": f"{state['status']}：{state['detail']}", "publication": brief,
            }
            return _load_landed(dataset, _landed_files(dataset, path), path.as_posix()), provenance
    left = sorted(path.name for path in area.glob("retired-*")) if area.exists() else []
    why = "没有带证据的发布日志可循" if record is None else f"暂存区里的旧版目录 {left} 与日志登记的上一版内容对不上"
    raise PublicationInterrupted(
        f"{dataset} 的正式目录现在不是一份完整的版本（{state['status']}：{state['detail']}），也没有一份与发布日志登记的上一版内容相同的副本可读（{why}）；"
        f"{_candidates_text(state['candidates'])}。恢复是独立步骤：下一次采集该源之前自动做，或显式运行 scripts/data_ext/ingest_batch2.py --recover-publication"
    )

# --------------------------------------------------------------------------------------
# 离线冒烟（``--smoke-test``）：合成世界 + 注入的 ``fetch``，零外网请求
# --------------------------------------------------------------------------------------
SMOKE_DIR = "outputs/_p22a_smoke"
SMOKE_FROM = datetime(2023, 6, 1, tzinfo=UTC)  # 合成 DefiLlama 列表的起点（终点越过封存线，用来验证截断）


@dataclass
class SmokeWorld:
    """合成世界：一个小开发面板（``AAA`` / ``BBB`` / ``CCC`` × 2024-05 ~ 2024-06）、对应的注册表，以及两类故意不合规的归档。"""

    panel_dir: Path
    registry_path: Path
    missing: set[tuple[str, str]]  # 桶里没有的 (归档目录名, YYYY-MM)：GET 404 → 状态 missing
    bad_checksum: set[tuple[str, str]]  # .CHECKSUM 与内容不符的归档：状态 failed
    calls: list[str] = field(default_factory=list)  # mock 被调用的 URL（验证续跑不再请求已了结的单元）


def _deterministic_zip(name: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:  # 固定时间戳：同一份内容每次打出来的字节相同
        archive.writestr(zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0)), payload)
    return buffer.getvalue()


def _premium_csv(period: str, base: float) -> bytes:
    """一个月的溢价指数 K 线 CSV（逐小时、带表头、官方 12 列布局）；价格由 ``base`` 与小时序号确定性生成。"""
    year, month = int(period[:4]), int(period[5:7])
    first = datetime(year, month, 1, tzinfo=UTC)
    next_month = datetime(year + 1, 1, 1, tzinfo=UTC) if month == 12 else datetime(year, month + 1, 1, tzinfo=UTC)
    n_hours = int((next_month - first).total_seconds() // 3600)
    lines = ["open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"]
    for hour in range(int(n_hours)):
        stamp = epoch_ms(first) + hour * HOUR_MS
        close = base + 1e-5 * ((hour * 37) % 11)
        lines.append(f"{stamp},{close - 1e-6:.8f},{close + 2e-6:.8f},{close - 3e-6:.8f},{close:.8f},0,{stamp + HOUR_MS - 1},0,0,0,0,0")
    return ("\n".join(lines) + "\n").encode()


def smoke_world(folder: Path) -> SmokeWorld:
    """在 ``folder`` 下写出合成开发面板与注册表：``AAA`` / ``BBB`` 在 2024-05 与 2024-06 都有行，``CCC`` 只在 2024-06 有行。"""
    panel = folder / "panel"
    for year, month, symbols in ((2024, 5, ("AAA", "BBB")), (2024, 6, ("AAA", "BBB", "CCC"))):
        stamps = pl.datetime_range(datetime(year, month, 1, tzinfo=UTC), datetime(year, month, 28, 23, tzinfo=UTC), "1h", time_zone="UTC", eager=True)
        stamps = stamps.cast(pl.Datetime("ms", "UTC"))
        frame = stamps.to_frame("timestamp").join(pl.DataFrame({"symbol": [f"{name}/USDT:USDT" for name in symbols]}), how="cross").with_columns(
            pl.lit(100.0).alias("open"), pl.lit(101.0).alias("high"), pl.lit(99.0).alias("low"), pl.lit(100.5).alias("close"), pl.lit(1.0).alias("volume"),
            pl.lit(100.0).alias("quote_volume"), pl.lit(1).alias("count"), pl.lit(0.5).alias("taker_buy_volume"), pl.lit(50.0).alias("taker_buy_quote_volume"),
            pl.lit(100.5).alias("mark_close"), pl.lit(0.0).alias("funding_rate"),
        )
        write_parquet_atomic(frame, panel / f"year={year}" / f"month={month:02d}" / "data.parquet")
    registry = folder / "symbols.parquet"
    write_parquet_atomic(
        pl.DataFrame({
            "symbol": ["AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "BTC/USDT", "ETH/USDT"],
            "vision_symbol": ["AAAUSDT", "BBBUSDT", "CCCUSDT", "BTCUSDT", "ETHUSDT"], "market": ["um", "um", "um", "spot", "spot"],
        }), registry,
    )
    return SmokeWorld(panel, registry, missing={("BBBUSDT", "2024-06")}, bad_checksum={("CCCUSDT", "2024-06")})


def _hourly_series(low: datetime, high: datetime, step_ms: int) -> list[int]:
    first, last = epoch_ms(low) // step_ms * step_ms, epoch_ms(high) // step_ms * step_ms
    return list(range(first, last + 1, step_ms))


def _smoke_price(stamp_ms: int) -> float:
    return 50.0 + 1e-4 * ((stamp_ms // HOUR_MS * 7919) % 5000)


def _smoke_defillama() -> bytes:
    days = (SEALED_FIRST_DATE + timedelta(days=10) - SMOKE_FROM.date()).days + 1  # 终点越过封存线 10 天：这些行必须被丢弃
    rows = [
        {"date": str(int((SMOKE_FROM + timedelta(days=day)).timestamp())), "totalCirculatingUSD": {"peggedUSD": 1e11 * (1.0 + 1e-4 * day)},
         "totalCirculating": {"peggedUSD": 1e11 * (1.0 + 1e-4 * day)}, "totalUnreleased": {"peggedUSD": 0.0}, "totalMintedUSD": {"peggedUSD": 0.0},
         "totalBridgedToUSD": {"peggedUSD": 0.0}}
        for day in range(days)
    ]
    return json.dumps(rows).encode()


def smoke_fetch(world: SmokeWorld) -> Callable[[Any], Response]:
    """注入 ``HttpClient(fetch=…)`` 的离线路由：按路径把请求分给四类源的 mock，其余一律 404。"""

    def premium(parsed: Any) -> Response:
        parts = parsed.path.strip("/").split("/")
        symbol, name = parts[5], parts[-1]
        checksum = name.endswith(".CHECKSUM")
        period = name[len(f"{symbol}-1h-"):-len(".zip.CHECKSUM" if checksum else ".zip")]
        if (symbol, period) in world.missing:
            return Response(404, b"", {})
        payload = _deterministic_zip(f"{symbol}-1h-{period}.csv", _premium_csv(period, 1e-4 if symbol == "AAAUSDT" else 2e-4))
        if not checksum:
            return Response(200, payload, {})
        digest = "0" * 64 if (symbol, period) in world.bad_checksum else sha256_hex(payload)
        return Response(200, f"{digest}  {symbol}-1h-{period}.zip\n".encode(), {})

    def candles(parsed: Any, query: dict[str, list[str]]) -> Response:
        product = parsed.path.split("/")[3]
        low = datetime.fromisoformat(query["start"][0].replace("Z", "+00:00"))
        high = datetime.fromisoformat(query["end"][0].replace("Z", "+00:00"))
        rows = []
        for stamp in reversed(_hourly_series(low, high, HOUR_MS)):
            price = _smoke_price(stamp) * (2.0 if product == "ETH-USD" else 1.0)
            rows.append([stamp // 1000, price - 1.0, price + 1.0, price - 0.5, price + 0.25, 12.5])
        return Response(200, json.dumps(rows).encode(), {})

    def dvol(query: dict[str, list[str]]) -> Response:
        currency = query["currency"][0]
        low = datetime.fromtimestamp(int(query["start_timestamp"][0]) / 1000, tz=UTC)
        high = datetime.fromtimestamp(int(query["end_timestamp"][0]) / 1000, tz=UTC)
        data = []
        for stamp in _hourly_series(low, high, HOUR_MS):
            level = 55.0 + (1.0 if currency == "ETH" else 0.0) + 1e-3 * ((stamp // HOUR_MS) % 300)
            data.append([stamp, level, level + 0.5, level - 0.5, level + 0.1])
        return Response(200, json.dumps({"jsonrpc": "2.0", "result": {"data": data, "continuation": None}, "usIn": 0, "usOut": 0, "usDiff": 0, "testnet": False}).encode(), {})

    def fetch(parsed: Any) -> Response:
        world.calls.append(parsed.path)
        query = parse_qs(parsed.query)
        if parsed.path.startswith(f"/{PREMIUM_PREFIX}/"):
            return premium(parsed)
        if parsed.path.startswith("/products/") and parsed.path.endswith("/candles"):
            return candles(parsed, query)
        if parsed.path == "/api/v2/public/get_volatility_index_data":
            return dvol(query)
        if parsed.path == "/stablecoincharts/all":
            return Response(200, _smoke_defillama(), {})
        return Response(404, b"", {})

    return fetch


def smoke_client(world: SmokeWorld, cfg: DataExtConfig) -> HttpClient:
    """冒烟客户端：闸门与限速和正式采集相同，请求全部走 :func:`smoke_fetch`（``HttpClient`` 的注入点），不睡眠、不重试。"""
    client = HttpClient(workers=cfg.workers, rate_per_sec=cfg.rate_per_sec, max_attempts=1, fetch=smoke_fetch(world), sleeper=lambda seconds: None)
    return _set_gates(client, cfg)


def run_smoke(cfg: DataExtConfig, out_dir: str | Path = SMOKE_DIR) -> dict[str, Any]:
    """离线冒烟：合成面板 + 注入 ``fetch``，走完「计划 → 下载 → 封存断言 → 落盘 → 读回 → 续跑」全链路，只写 ``out_dir``。

    mock 里故意夹带：桶里没有的归档（→ ``missing``）、``.CHECKSUM`` 不符的归档（→ ``failed``）、越过封存线的 DefiLlama 行（→ 被丢弃）。
    任何一条预期不成立直接抛错。返回各源摘要。"""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    world = smoke_world(out_dir / "world")
    root = out_dir / BATCH2_DIR
    client, state = smoke_client(world, cfg), StateStore(state_path(root))
    settings = IngestSettings(workers=cfg.workers, min_free_gb=0.0, min_free_frac=0.0, log=lambda message: None, sleeper=lambda seconds: None)
    pairs = dev_panel_pairs(world.panel_dir)
    assert pairs == [("AAA/USDT:USDT", "2024-05"), ("AAA/USDT:USDT", "2024-06"), ("BBB/USDT:USDT", "2024-05"), ("BBB/USDT:USDT", "2024-06"),
                     ("CCC/USDT:USDT", "2024-06")], pairs
    units = premium_units(pairs, load_symbol_map(world.registry_path, {symbol for symbol, _ in pairs}))
    assert [unit.symbol for unit in units] == ["AAAUSDT", "AAAUSDT", "BBBUSDT", "BBBUSDT", "CCCUSDT"], units
    summaries = {
        "premium": ingest_premium(client, state, root, units, settings),
        "coinbase": ingest_coinbase(client, state, root, coinbase_units(start=datetime(2024, 5, 1, tzinfo=UTC), end=datetime(2024, 5, 14, 23, tzinfo=UTC)), settings),
        "defillama": ingest_defillama(client, state, root, [], settings),
        "deribit": ingest_deribit(client, state, root, deribit_units(start=datetime(2024, 5, 1, tzinfo=UTC), end=datetime(2024, 6, 10, 23, tzinfo=UTC)), settings),
    }
    write_ingest_summary(root, summaries, proxy_used=False, smoke=True)
    assert export_manifests(root, state) == {"premium": 5, "coinbase": 4, "defillama": 1, "deribit": 4}, "逐单元清单的行数应等于各源的采集单元数"
    assert pl.read_parquet(manifest_dir(root) / "premium.parquet").filter(pl.col("status") == STATUS_OK)["checksum_verified"].all(), "ok 的归档都应记下 .CHECKSUM 核对结果"
    premium, coinbase, defillama, deribit = (summaries[name] for name in SOURCES)
    assert (premium["status"], premium["n_ok"], premium["n_missing"], premium["n_failed"]) == (PARTIAL, 3, 1, 1), premium
    assert (coinbase["status"], coinbase["n_rows"], coinbase["last"]) == (COMPLETE, 2 * 336, "2024-05-14 23:00:00+00:00"), coinbase
    assert (deribit["status"], deribit["n_rows"], deribit["first"], deribit["last"]) == (COMPLETE, 2 * 984, "2024-05-01 00:00:00+00:00", "2024-06-10 23:00:00+00:00"), deribit
    assert (defillama["status"], defillama["n_rows"], defillama["last"]) == (COMPLETE, (DEV_LAST_DATE - SMOKE_FROM.date()).days + 1, str(DEV_LAST_DATE)), defillama
    landed = {name: load_batch2(root, DATASET_OF[name]) for name in SOURCES}
    assert landed["premium"].height == 744 + 744 + 720 and landed["premium"]["symbol"].to_list().count("CCCUSDT") == 0, landed["premium"].shape
    assert landed["defillama"]["snap_date"].max() == DEV_LAST_DATE, landed["defillama"]["snap_date"].max()
    snapshots = list(raw_dir(root, DATASET_OF["defillama"]).glob("*/stablecoincharts_all.json"))
    assert len(snapshots) == 1 and max(int(item["date"]) for item in json.loads(snapshots[0].read_bytes())) < epoch_ms(DEV_SEALED_FROM) // 1000
    # 续跑：已了结的 4 个归档不再请求，只有 failed 的那一个重试（zip + .CHECKSUM 共 2 次），重建结果不变
    before, calls = landed["premium"].height, len(world.calls)
    again = ingest_premium(client, state, root, units, settings)
    assert len(world.calls) - calls == 2 and again["n_rows"] == before and load_batch2(root, DATASET_OF["premium"]).height == before, (len(world.calls) - calls, again)
    return summaries
