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

import contextlib
import hashlib
import io
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping
from urllib.parse import parse_qs, urlencode

import polars as pl

from ..config import DEV_SEALED_FROM, UTC
from .build import kline_frame
from .config import DataExtConfig
from .http import HttpClient, HttpError, Response
from .ingest import DiskLow, check_disk, sha256_hex
from .parsers import ArchiveError, csv_member, parse_kline_csv
from .state import StateStore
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
) -> tuple[list[UnitResult], int]:
    """下载一组单元里状态还不是 ``ok`` / ``missing`` 的那些：原始快照原子落盘，结果每 ``commit_every`` 个写一次状态表。

    单元失败（重试耗尽、内容不合规、缺 ``.CHECKSUM``）记 ``failed`` 并继续其余单元；:class:`SealBreach` 在整组结束时抛出
    （登记的停止条件；触发的那一个单元不落盘）。数据盘剩余低于暂停线时每 60 秒复查一次。返回 ``(本轮结果, 续跑跳过的个数)``。"""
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


def check_raw(root: Path, units: list[Unit]) -> list[tuple[str, str]]:
    """只读核对（阶段二十二-FIX P1-3；``scripts/data_ext/ingest_batch2.py --check-raw``）：状态为 ``ok`` 的单元逐个核验原始文件
    （:func:`_raw_intact`），返回 ``(单元键, 不符原因)``。不联网、不下载、不改任何落盘数据。"""
    if not units:
        return []
    known = StateStore(state_path(root)).ok_keys(units[0].dataset)
    return [
        (unit.key, problem) for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK
        and (problem := _raw_intact(root, known[unit.key], unit)) is not None
    ]


@contextlib.contextmanager
def _rebuild_into(target: Path, expected_files: int) -> Iterator[Path]:
    """阶段二十二-FIX P1-3：重建写到同级的临时目录，全部写完、文件数与预期一致之后再原子切换到正式目录。

    写的过程中抛错（分页解析失败、掉盘 …）或文件数不对时删掉临时目录、原样抛出，上一版数据始终完整可读；切换的瞬间上一版先改名
    挪开、新版本改名就位，再把旧版删掉（新版本就位失败就把旧版换回去）。"""
    building = target.with_name(f"{target.name}.building-{os.getpid()}")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)
    try:
        yield building
        written = sum(1 for _ in building.rglob("*.parquet"))
        if written != expected_files:
            raise RuntimeError(f"重建 {target.name} 写出 {written} 个 Parquet，预期 {expected_files} 个：放弃切换，保留上一版")
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    retired = target.with_name(f"{target.name}.retired-{os.getpid()}")
    shutil.rmtree(retired, ignore_errors=True)
    if target.exists():
        os.replace(target, retired)
    try:
        os.replace(building, target)
    except BaseException:
        if retired.exists():
            os.replace(retired, target)  # 新版本没能就位：把上一版换回去
        raise
    shutil.rmtree(retired, ignore_errors=True)


def build_premium(root: Path, state: StateStore, units: list[Unit]) -> dict[str, Any]:
    """从原始归档重建 ``binance_um_premium_1h/year=YYYY/month=MM/data.parquet``（每次从零重建）：只收 ``ok`` 的归档，``missing`` 的如实缺席。"""
    by_period: dict[str, list[Unit]] = {}
    for unit in _ok_units(state, units):
        by_period.setdefault(unit.period, []).append(unit)
    target = dataset_dir(root, DATASET_OF["premium"])
    if not by_period:
        shutil.rmtree(target, ignore_errors=True)
        return landing_summary(target, n_rows=0)
    rows, first, last = 0, None, None
    with _rebuild_into(target, len(by_period)) as staging:
        for period, members in sorted(by_period.items()):
            frame = pl.concat([parse_premium_zip((root / unit.raw_rel).read_bytes(), unit.symbol, period) for unit in members], how="vertical")
            frame = frame.sort(["open_time", "symbol"])
            assert_before_seal(frame["open_time"], what=f"溢价指数 {period} 分区")
            write_parquet_atomic(frame, staging / f"year={period[:4]}" / f"month={period[5:]}" / "data.parquet")
            rows += frame.height
            first, last = _extend(first, frame["open_time"].min(), min), _extend(last, frame["open_time"].max(), max)
    return landing_summary(target, n_rows=rows, first=first, last=last)


def build_pages(root: Path, state: StateStore, units: list[Unit], parse: Callable[[Unit], pl.DataFrame]) -> dict[str, Any]:
    """从原始分页重建每个标的 / 币种一个 Parquet（``<label>.parquet``）：按 ``open_time`` 去重保留最后一条、升序。"""
    dataset = units[0].dataset
    groups: dict[str, list[Unit]] = {}
    for unit in _ok_units(state, units):
        groups.setdefault(unit.symbol, []).append(unit)
    target = dataset_dir(root, dataset)
    if not groups:
        shutil.rmtree(target, ignore_errors=True)
        return landing_summary(target, n_rows=0)
    rows, first, last = 0, None, None
    with _rebuild_into(target, len(groups)) as staging:
        for label, members in sorted(groups.items()):
            frame = pl.concat([parse(unit) for unit in members], how="vertical")
            frame = frame.unique(subset=["open_time"], keep="last", maintain_order=True).sort("open_time")
            assert_before_seal(frame["open_time"], what=f"{dataset} {label}")
            write_parquet_atomic(frame, staging / f"{label}.parquet")
            rows += frame.height
            first, last = _extend(first, frame["open_time"].min(), min), _extend(last, frame["open_time"].max(), max)
    return landing_summary(target, n_rows=rows, first=first, last=last)


def build_defillama(root: Path, state: StateStore) -> dict[str, Any]:
    """从最新一份截断快照重建 ``defillama_stablecoins_1d/data.parquet``。"""
    if state.ok_keys(DATASET_OF["defillama"]).get("all", {}).get("status") != STATUS_OK:
        raise RuntimeError("DefiLlama 还没有成功的快照，先下载再重建")
    files = sorted(raw_dir(root, DATASET_OF["defillama"]).glob("*/stablecoincharts_all.json"))
    if not files:
        raise FileNotFoundError(f"状态为 ok 的 DefiLlama 快照不在 {raw_dir(root, DATASET_OF['defillama']).as_posix()}")
    frame = parse_defillama(files[-1].read_bytes())
    target = dataset_dir(root, DATASET_OF["defillama"])
    with _rebuild_into(target, 1) as staging:
        write_parquet_atomic(frame, staging / "data.parquet")
    return landing_summary(target, n_rows=frame.height, first=frame["snap_date"].min(), last=frame["snap_date"].max())


def source_summary(source: str, units: list[Unit], state: StateStore, root: Path, landing: dict[str, Any]) -> dict[str, Any]:
    known = state.ok_keys(DATASET_OF[source])
    errors = [{"key": unit.key, "error": known[unit.key].get("error")} for unit in units if known.get(unit.key, {}).get("status") == STATUS_FAILED]
    return {
        "dataset": DATASET_OF[source], "status": source_status(unit_counts(units, known)), **unit_counts(units, known),
        "n_checksum_verified": sum(1 for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK and known[unit.key].get("checksum_verified")),
        **landing,
        "raw_bytes": dir_size_bytes(raw_dir(root, DATASET_OF[source])), "n_errors": len(errors), "errors": errors[:20],
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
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


def _download(state: StateStore, root: Path, units: list[Unit], handler: Handler, workers: int, settings: IngestSettings) -> None:
    download_units(
        state, root, units, handler, workers=workers, min_free_gb=settings.min_free_gb, min_free_frac=settings.min_free_frac,
        log=settings.log, sleeper=settings.sleeper,
    )


def ingest_premium(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    _download(state, root, units, premium_handler(client), settings.workers, settings)
    return source_summary("premium", units, state, root, build_premium(root, state, units))


def _ingest_pages(
    source: str, client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings, parse: Callable[[Unit, bytes], pl.DataFrame],
) -> dict[str, Any]:
    _download(state, root, units, page_handler(client, source, parse), 1, settings)
    return source_summary(source, units, state, root, build_pages(root, state, units, lambda unit: parse(unit, (root / unit.raw_rel).read_bytes())))


def ingest_coinbase(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    return _ingest_pages("coinbase", client, state, root, units, settings, lambda unit, blob: parse_coinbase_candles(blob, unit.symbol))


def ingest_deribit(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    return _ingest_pages("deribit", client, state, root, units, settings, lambda unit, blob: parse_deribit_page(blob, unit.symbol))


def ingest_defillama(client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    units = units or [defillama_unit()]
    _download(state, root, units, defillama_handler(client), 1, settings)
    return source_summary("defillama", units, state, root, build_defillama(root, state))


INGESTORS: dict[str, Callable[[HttpClient, StateStore, Path, list[Unit], IngestSettings], dict[str, Any]]] = {
    "premium": ingest_premium, "coinbase": ingest_coinbase, "defillama": ingest_defillama, "deribit": ingest_deribit,
}


def write_ingest_summary(root: Path, summaries: dict[str, dict[str, Any]], *, proxy_used: bool, smoke: bool = False) -> dict[str, Any]:
    """把各源摘要并入 ``_manifest/batch2_ingest_summary.json``（分次 ``--sources`` 调用累积，只认四类源）。"""
    path = summary_path(root)
    merged: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sources = {**(merged.get("sources") or {}), **summaries}
    out: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "smoke": smoke,
        "proxy_used": bool(proxy_used) or bool(merged.get("proxy_used")),  # 分次调用累积：任何一次用过代理就记 True
        "window": {"start": DEV_START.isoformat(), "end": DEV_END.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "complete": all(sources.get(source, {}).get("status") == COMPLETE for source in SOURCES),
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
def landing_files(root: Path, dataset: str) -> list[Path]:
    pattern = "year=*/month=*/*.parquet" if dataset == DATASET_OF["premium"] else "*.parquet"
    return sorted(dataset_dir(root, dataset).glob(pattern))


def load_batch2(root: Path, dataset: str) -> pl.DataFrame:
    """只读读回一个源的长表：统一成登记的 Schema、按时间列升序，并断言不越封存线。"""
    files = landing_files(root, dataset)
    if not files:
        raise FileNotFoundError(f"{dataset} 还没有落盘（{dataset_dir(root, dataset).as_posix()}）")
    frame = pl.concat([pl.read_parquet(path) for path in files], how="vertical")
    frame = frame.select([pl.col(name).cast(dtype) for name, dtype in LANDING_SCHEMA[dataset].items()])
    stamp = "snap_date" if dataset == DATASET_OF["defillama"] else "open_time"
    assert_before_seal(frame[stamp], what=f"Batch 2 {dataset}")
    return frame.sort(stamp)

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
