"""【Q1_GUARD 只读前瞻模拟盘 · 行情】预热对接 + Binance 公开只读 REST 的前瞻增量同步 + 实时 ``bookTicker`` 采样
（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 3 节第 1 条）。

安全边界（``tests/test_phase13b_paper_runner.py`` 的 AST / 正则扫描强制锁定）
------------------------------------------------------------------------------
本模块只访问 Binance **公开、免鉴权**的行情接口，白名单见 :data:`ALLOWED_PATHS`；不带任何签名或鉴权头，也没有任何下单路径。
前瞻行情只走 REST，不读本地 ``data_ext/`` 里 ``2026-12`` 及之后的分区。

数据口径
--------
* **预热**（``2026-01-01 ~ 2026-11-30 23:00 UTC``）：经联合层的只读适配器 :func:`src.joint.data_ext_adapter.build_panels`
  从 ``data_ext/`` 导出三套面板（因果 ``volume > 0`` 过滤、资金费按 ``calc_time`` 挂小时、严格因果的 1H metrics 聚合），
  写到 ``<home>/market_cache/warmup/``，只导出一次；
* **前瞻增量**（``2026-12-01 00:00 UTC`` ~ 最新已闭合 UTC 整点）：永续 / 标记 / 现货 1H K 线、资金费率结算与 5 分钟 metrics 的
  原始记录逐标的落盘到 ``<home>/market_cache/forward/``，按每个数据集自己的最大时间戳续传（幂等重跑只补缺口）。K 线只收已闭合的
  ``open_time <= 最新闭合小时``，成交量为 0 的占位行与预热面板同一口径剔除；资金费按 ``calc_time`` 向下取整挂小时；
  metrics 按 ``[H:00, H:55]`` 的样本聚合成 1H，规则与阶段六 / ``data_ext`` 的锁定聚合相同（窗口完整才出行）；
* **候选标的**：每个月初在合并后的永续面板上按放宽的上市门槛（``4320 − 1440`` 根，即 60 天内将达到 180 天）与 30 天 ADV
  取前 N 个合约，现货标的取它们在预热现货面板里的配对；候选集随月份推进刷新。
"""
from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ..carry.spot_data import (
    SPOT_COLUMNS,
    SPOT_SCHEMA,
    pair_candidates,
    read_spot_panel,
    vision_to_spot,
)
from ..config import FORWARD_SEALED_FROM, UTC
from ..data.ingest import from_vision_symbol
from ..data.panel_builder import PANEL_SCHEMA, read_panel
from ..indep_ai import universe as un
from ..joint import data_ext_adapter as adapter
from ..joint import quad_pipeline as qd
from ..oi_rev.metrics_data import METRICS_COLUMNS, METRICS_SCHEMA, read_metrics_panel

HOUR = timedelta(hours=1)
HOUR_MS, MIN_MS = 3_600_000, 60_000
FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
PERP_KLINES = "/fapi/v1/klines"
MARK_KLINES = "/fapi/v1/markPriceKlines"
SPOT_KLINES = "/api/v3/klines"
FUNDING = "/fapi/v1/fundingRate"
BOOK_TICKER = "/ticker/bookTicker"
DATA_ROOT = "/futures/data/"
ALLOWED_PATHS: tuple[str, ...] = (  # 只存 URL 的 path 部分（与 get_json 里 urlparse 的结果直接比对）；主机另见 ALLOWED_HOSTS
    PERP_KLINES, MARK_KLINES, SPOT_KLINES, FUNDING, BOOK_TICKER,
    *(DATA_ROOT + name for name in ("openInterestHist", "takerlongshortRatio", "topLongShortAccountRatio", "topLongShortPositionRatio",
                                   "globalLongShortAccountRatio")),
)
ALLOWED_HOSTS: tuple[str, ...] = ("fapi.binance.com", "api.binance.com")
TAKER = "sum_taker_long_short_vol_ratio"
METRIC_SOURCES: dict[str, tuple[str, str]] = {  # metrics 归档列 → (接口路径, 字段)
    "sum_open_interest": (DATA_ROOT + "openInterestHist", "sumOpenInterest"),
    "sum_open_interest_value": (DATA_ROOT + "openInterestHist", "sumOpenInterestValue"),
    "count_toptrader_long_short_ratio": (DATA_ROOT + "topLongShortAccountRatio", "longShortRatio"),
    "sum_toptrader_long_short_ratio": (DATA_ROOT + "topLongShortPositionRatio", "longShortRatio"),
    "count_long_short_ratio": (DATA_ROOT + "globalLongShortAccountRatio", "longShortRatio"),
    TAKER: (DATA_ROOT + "takerlongshortRatio", "buySellRatio"),
}
KLINE_LIMIT, SPOT_LIMIT, FUNDING_LIMIT, DATA_LIMIT = 1500, 1000, 1000, 480  # 单页上限（/futures/data/* 的硬上限是 500，留出余量）
STEP_5M_MS = 5 * MIN_MS
TAKER_LAG_MS = STEP_5M_MS  # 实测（2026-12-14，BTCUSDT / SOLUSDT）：taker 比率的 REST 时间戳比归档 create_time 早 5 分钟
RETRY_STATUS = frozenset({403, 408, 429, 500, 502, 503, 504})  # 403 是边缘 WAF 的瞬时拦截（2026-12-15 实测 bookTicker 连续 403、几分钟后自愈）
RAW_SCHEMA: dict[str, pl.DataType] = {
    "open_time": pl.Datetime("ms", "UTC"), "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64,
    "close_time": pl.Datetime("ms", "UTC"), "quote_volume": pl.Float64, "count": pl.Int64, "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64,
}
MARK_SCHEMA: dict[str, pl.DataType] = {"open_time": pl.Datetime("ms", "UTC"), "mark_close": pl.Float64}
FUNDING_SCHEMA: dict[str, pl.DataType] = {"calc_time": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64}
SERIES_SCHEMA: dict[str, pl.DataType] = {"create_time": pl.Datetime("ms", "UTC"), "value": pl.Float64}
FIVE_SCHEMA: dict[str, pl.DataType] = {"symbol": pl.String, "create_time": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in METRIC_SOURCES}}
METRIC_VALUE_COLUMNS: tuple[str, ...] = tuple(METRIC_SOURCES)
METRIC_ALIASES: dict[str, str] = {  # 5 分钟原始列 → 1H 面板列（与 data/metrics_panel 同名）
    "sum_open_interest": "oi_contracts", "sum_open_interest_value": "oi_value_usd",
    "count_toptrader_long_short_ratio": "top_ls_acc_ratio", "sum_toptrader_long_short_ratio": "top_ls_pos_ratio",
    "count_long_short_ratio": "all_ls_acc_ratio", TAKER: "taker_ls_vol_ratio",
}
WINDOW_LAST_MINUTE = 55  # 防泄露窗口 [H:00, H:55] 的最后一分钟（含）
SAMPLES_PER_HOUR = 12  # 一个完整小时的 5 分钟样本数
METRICS_REFETCH_CAP_HOURS = 72  # 5 分钟 metrics 续传最多回看的小时数（样本长期不齐的标的不至于每次重取整段前瞻）
STALE_HOURS = 2.0  # 就绪判定：一条序列落后最新闭合小时超过这么多小时即视为停更，登记告警而不再拖住回放窗口
CACHE_SETS: tuple[str, ...] = ("klines_perp", "klines_mark", "klines_spot", "funding", "metrics_5m")
KLINE_VALUE_NAMES: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume",
)


def to_ms(value: datetime) -> int:
    """带时区的时刻 → 距纪元的毫秒数。不带时区的 ``datetime`` 一律拒绝：它会被按本机时区解释。"""
    if value.tzinfo is None:
        raise ValueError(f"时刻必须带时区（一律 UTC），收到 {value!r}")
    return int(value.replace(microsecond=0).timestamp()) * 1000 + value.microsecond // 1000


def from_ms(value: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=int(value))


def vision_of(symbol: str) -> str:
    """统一符号 ``BTC/USDT:USDT`` / ``BTC/USDT`` → REST 的 ``BTCUSDT``。"""
    return symbol.split(":")[0].replace("/", "").upper()


def unified_perp(vision: str) -> str:
    out = from_vision_symbol(vision, "USDT")
    if out is None:  # 交割 / 币本位等非 USDT 永续目录名：不在候选里，也不该出现在缓存里
        raise ValueError(f"无法识别的永续标的 {vision!r}")
    return out


def closed_hour_end(now: datetime) -> datetime:
    """最新已闭合 1H K 线的开盘时刻：``now`` 向下取整到整点再退一小时（``now`` 必须带时区）。"""
    if now.tzinfo is None:
        raise ValueError(f"now 必须带时区（一律 UTC），收到 {now!r}")
    return now.astimezone(UTC).replace(minute=0, second=0, microsecond=0) - HOUR


class RestClient:
    """只读 GET + JSON（``urllib``，可经本机代理）：429 / 5xx / 超时 / 响应体不是 JSON 按 ``Retry-After`` 与指数退避重试；按接口分组限速。"""

    def __init__(
        self, *, proxy: str | None = None, timeout: float = 20.0, retries: int = 5, workers: int = 4, data_rate: float = 2.5,
        default_rate: float = 8.0, sleep: Any = time.sleep, fetch: Any = None,
    ) -> None:
        if workers < 1 or retries < 0 or min(timeout, data_rate, default_rate) <= 0:
            raise ValueError("workers / timeout / 限速必须为正，retries 必须 >= 0")
        self.proxy, self.timeout, self.retries, self.workers = proxy, float(timeout), int(retries), int(workers)
        self.n_requests = 0
        self._interval = {"data": 1.0 / data_rate, "default": 1.0 / default_rate}
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()
        self._sleep, self._fetch = sleep, fetch or self._get
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {}))

    def _get(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "crypto-xs-quant-paper/0.1", "Accept": "application/json"})
        with self._opener.open(request, timeout=self.timeout) as response:
            return response.read()

    def _gate(self, group: str) -> None:
        with self._lock:  # 同一分组内两次请求至少隔一个间隔（多线程共用一条队列）
            now = time.monotonic()
            due = max(now, self._next.get(group, now))
            self._next[group] = due + self._interval[group]
            self.n_requests += 1
        self._sleep(due - now)

    def get_json(self, url: str, *, group: str = "default") -> Any:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS or parsed.path not in ALLOWED_PATHS:
            raise ValueError(f"拒绝访问白名单之外的地址 {url}：本运行器只读 Binance 公开行情接口")
        for attempt in range(self.retries + 1):
            self._gate(group)
            try:
                body = self._fetch(url)
            except urllib.error.HTTPError as error:
                retry_after = error.headers.get("Retry-After") if error.headers is not None else None
                if error.code not in RETRY_STATUS or attempt == self.retries:
                    raise RuntimeError(f"GET {parsed.path} 失败：HTTP {error.code} {error.read()[:160]!r}") from error
                self._sleep(float(retry_after) if retry_after else min(60.0, 2.0 ** attempt))
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt == self.retries:
                    raise RuntimeError(f"GET {parsed.path} 失败：{error}") from error
                self._sleep(min(60.0, 2.0 ** attempt))
                continue
            try:
                return json.loads(body)
            except ValueError as error:  # HTTP 200 但响应体不是 JSON（网关 / 代理的错误页、被截断的响应）：同样按临时故障退避重试
                if attempt == self.retries:
                    raise RuntimeError(f"GET {parsed.path} 失败：响应不是合法 JSON（{error}；响应前 160 字节 {body[:160]!r}）") from error
                self._sleep(min(60.0, 2.0 ** attempt))
        raise AssertionError("unreachable")


def paged(
    client: RestClient, base: str, path: str, params: dict[str, Any], *, step_ms: int, limit: int, start_ms: int, end_ms: int,
    group: str = "default",
) -> list[Any]:
    """按时间窗向后翻页，返回原始记录列表；每页的 ``[startTime, endTime]`` 不超过 ``limit`` 条记录。

    ``/futures/data/*`` 在窗口内记录多于 ``limit`` 时返回的是**截止 endTime 的最后 ``limit`` 条**（2026-12-14 实测），只给 ``startTime``
    时返回最新数据；所以每页右端取 ``min(起点 + limit × step − 1 毫秒, end_ms)``，逐页推进到 ``end_ms``。
    """
    rows: list[Any] = []
    cursor = int(start_ms)
    while cursor <= end_ms:
        page_end = min(cursor + limit * step_ms - 1, end_ms)
        query = urllib.parse.urlencode({**params, "startTime": cursor, "endTime": page_end, "limit": limit})
        page = client.get_json(f"{base}{path}?{query}", group=group)
        if isinstance(page, list):
            rows.extend(page)
        cursor = page_end + 1
    return rows


# --------------------------------------------------------------------------------------
# 纯函数：REST 原始记录 → 缓存表 / 面板行（输入输出都是现成的数据，单测直接喂合成数据）
# --------------------------------------------------------------------------------------
def kline_rows(rows: Sequence[Sequence[Any]]) -> pl.DataFrame:
    """官方 12 列 K 线（字段都是字符串）→ :data:`RAW_SCHEMA` 的缓存表。"""
    if not rows:
        return pl.DataFrame(schema=RAW_SCHEMA)
    return pl.DataFrame(
        [[from_ms(int(row[0])), *(float(row[k]) for k in (1, 2, 3, 4, 5)), from_ms(int(row[6])), float(row[7]), int(row[8]),
          float(row[9]), float(row[10])] for row in rows],
        schema=RAW_SCHEMA, orient="row",
    )


def mark_rows(rows: Sequence[Sequence[Any]]) -> pl.DataFrame:
    """标记价格 K 线只留 ``open_time`` 与收盘价。"""
    if not rows:
        return pl.DataFrame(schema=MARK_SCHEMA)
    return pl.DataFrame([[from_ms(int(row[0])), float(row[4])] for row in rows], schema=MARK_SCHEMA, orient="row")


def funding_rows(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """资金费结算表：``calc_time`` 是毫秒级的实际结算时间 ``fundingTime``。"""
    if not rows:
        return pl.DataFrame(schema=FUNDING_SCHEMA)
    return pl.DataFrame(
        [[from_ms(int(row["fundingTime"])), float(row["fundingRate"])] for row in rows], schema=FUNDING_SCHEMA, orient="row"
    )


def series_rows(rows: Sequence[dict[str, Any]], field: str, *, lag_ms: int = 0) -> pl.DataFrame:
    """``/futures/data/*`` 的一个字段 → ``(create_time, value)`` 两列表；``create_time`` = REST 的毫秒 ``timestamp`` 加上对齐用的 ``lag_ms``（毫秒）。"""
    if not rows:
        return pl.DataFrame(schema=SERIES_SCHEMA)
    return pl.DataFrame(
        [[from_ms(int(row["timestamp"]) + lag_ms), float(row[field])] for row in rows], schema=SERIES_SCHEMA, orient="row"
    )


def merge_raw(cached: pl.DataFrame | None, fresh: pl.DataFrame, key: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """把新取回的原始记录并进缓存表：同一 ``key`` 只留最后一条（后取回的覆盖），按 ``key`` 升序。"""
    parts = [part for part in (cached, fresh) if part is not None and part.height > 0]
    if not parts:
        return pl.DataFrame(schema=schema)
    out = pl.concat(parts, how="vertical") if len(parts) > 1 else parts[0]
    return out.unique(subset=[key], keep="last", maintain_order=True).sort(key)


def read_cache(path: Path, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame(schema=schema)
    return pl.read_parquet(path).select([pl.col(name).cast(dtype, strict=False) for name, dtype in schema.items()])


def write_cache(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(path)


def _panel_columns(names: Sequence[str], source: pl.DataFrame) -> dict[str, pl.Expr]:
    missing = [name for name in names if name not in source.columns]
    if missing:
        raise ValueError(f"面板需要的列 {missing} 不在输入表里")
    return {name: pl.col(name) for name in names}


def perp_panel_rows(
    symbol: str, klines: pl.DataFrame, marks: pl.DataFrame, funding: pl.DataFrame, *, start: datetime, end: datetime
) -> pl.DataFrame:
    """一个永续标的的前瞻缓存 → ``data/panel`` 同构的行（统一符号），只取 ``[start, end]`` 内的 K 线。

    与阶段十二-B 适配器同一口径：成交量为 0 或缺失的占位行剔除（只看该行自己的成交量）；标记价格收盘价左连接到同一 ``open_time``；
    每条结算按 ``calc_time`` 向下取整挂小时（非结算小时 0.0），同一小时多条结算直接拒绝。
    """
    kept = klines.filter((pl.col("open_time") >= start) & (pl.col("open_time") <= end) & (pl.col("volume") > 0).fill_null(False))
    if not kept.height:
        return pl.DataFrame(schema=PANEL_SCHEMA)
    hour_ms = pl.col("calc_time").dt.replace_time_zone(None).cast(pl.Int64) // HOUR_MS * HOUR_MS
    events = funding.select(
        pl.from_epoch(hour_ms, time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")).alias("timestamp"),
        pl.col("funding_rate").alias("_rate"),
    )
    if events.height and events["timestamp"].n_unique() != events.height:
        raise ValueError(f"{symbol}：同一小时出现多条资金费结算，无法一对一挂接")
    joined = (
        kept.drop("close_time").rename({"open_time": "timestamp"})
        .join(marks.rename({"open_time": "timestamp", "mark_close": "_mark"}), on="timestamp", how="left")
        .join(events, on="timestamp", how="left")
    )
    columns = _panel_columns(("timestamp", *KLINE_VALUE_NAMES), joined)
    columns.update(symbol=pl.lit(symbol, dtype=pl.String), mark_close=pl.col("_mark"), funding_rate=pl.col("_rate").fill_null(0.0))
    return joined.select([columns[name].cast(PANEL_SCHEMA[name], strict=False).alias(name) for name in PANEL_SCHEMA]).sort("timestamp")


def spot_panel_rows(symbol: str, klines: pl.DataFrame, *, start: datetime, end: datetime) -> pl.DataFrame:
    """一个现货标的的前瞻缓存 → ``data/spot_panel`` 同构的行。"""
    kept = klines.filter((pl.col("open_time") >= start) & (pl.col("open_time") <= end)).drop("close_time").rename({"open_time": "timestamp"})
    if not kept.height:
        return pl.DataFrame(schema=SPOT_SCHEMA)
    columns = _panel_columns(KLINE_VALUE_NAMES, kept)
    columns.update(timestamp=pl.col("timestamp"), spot_symbol=pl.lit(symbol, dtype=pl.String))
    return kept.select([columns[name].cast(SPOT_SCHEMA[name], strict=False).alias(name) for name in SPOT_SCHEMA]).sort("timestamp")


def five_frame(symbol: str, series: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """一个标的各接口的 5 分钟序列合成一张宽表（:data:`FIVE_SCHEMA`，每个时刻一行）。taker 比率的时间戳在 :func:`series_rows`
    里已经后移了 5 分钟，与归档 ``create_time`` 同一时标。"""
    parts = [frame.with_columns(pl.col("value").alias(name)).drop("value") for name, frame in series.items() if frame.height > 0]
    if not parts:
        return pl.DataFrame(schema=FIVE_SCHEMA)
    out = parts[0]
    for part in parts[1:]:
        out = out.join(part, on="create_time", how="full", coalesce=True)
    return out.with_columns(pl.lit(symbol, dtype=pl.String).alias("symbol")).select(
        [pl.col(name).cast(FIVE_SCHEMA[name], strict=False) for name in FIVE_SCHEMA]
    ).sort("create_time")


def aggregate_metrics_hourly(five: pl.DataFrame, *, data_end: datetime) -> pl.DataFrame:
    """5 分钟 metrics → 1H 面板行，规则与阶段六 / ``data_ext`` 锁定的严格因果聚合同一条。

    只收 ``create_time`` 落在所属小时 ``[H:00, H:55]`` 的样本（``(H+1):00`` 的样本归下一小时）；每列取最后一个有效值（有限且 > 0），
    ``taker_ls_vol_ratio`` 取有效值的算术均值，``n_samples_5m`` 是 ``sum_open_interest`` 有效的样本数；没有有效样本的小时不出行。
    只输出窗口完整的小时：``H:55`` 不晚于 ``data_end``。
    """
    if five.height == 0:
        return pl.DataFrame(schema=METRICS_SCHEMA)
    valid = {name: (pl.col(name).is_finite() & (pl.col(name) > 0)).fill_null(False) for name in METRIC_VALUE_COLUMNS}
    marked = five.select(
        "symbol", "create_time", *[pl.when(valid[name]).then(pl.col(name)).alias(name) for name in METRIC_VALUE_COLUMNS],
        pl.col("create_time").dt.truncate("1h").alias("hour"),
    ).filter(pl.col("create_time") - pl.col("hour") <= timedelta(minutes=WINDOW_LAST_MINUTE))
    deduped = marked.sort(["symbol", "create_time"]).unique(subset=["symbol", "create_time"], keep="last", maintain_order=True)
    return (
        deduped.group_by("symbol", "hour", maintain_order=True).agg(
            *[pl.col(name).drop_nulls().last().alias(alias) for name, alias in METRIC_ALIASES.items() if alias != "taker_ls_vol_ratio"],
            pl.col(TAKER).drop_nulls().mean().alias("taker_ls_vol_ratio"),
            valid["sum_open_interest"].sum().cast(pl.UInt16).alias("n_samples_5m"),
        )
        .filter((pl.col("n_samples_5m") > 0) & (pl.col("hour") + timedelta(minutes=WINDOW_LAST_MINUTE) <= data_end))
        .rename({"hour": "timestamp"})
        .select([pl.col(name).cast(METRICS_SCHEMA[name], strict=False) for name in METRICS_SCHEMA])
        .sort(["symbol", "timestamp"])
    )


@dataclass(frozen=True)
class Candidates:
    """前瞻同步的标的集合：永续（按 ADV 名次）与它们的现货配对。"""

    perp: tuple[str, ...]
    spot: tuple[str, ...]
    month_start: datetime


def forward_candidates(
    perp: pl.DataFrame, spot_symbols: Sequence[str], *, month_start: datetime, min_adv_usd: float, top_n: int, listing_slack_bars: int = 1440
) -> Candidates:
    """``month_start`` 这个月初的候选标的：只用月初之前的历史，按放宽的上市门槛（``4320 − listing_slack_bars`` 根有效 K 线）、
    7 天缺线率 ``<= 5%`` 与 30 天 ADV ``>= min_adv_usd`` 取前 ``top_n``（与各腿币池同一套月度截面函数）。"""
    history = perp.filter(pl.col("timestamp") < month_start)
    if not history.height:
        raise ValueError(f"合并面板里没有 {month_start} 之前的永续 K 线，无法确定候选标的")
    dense = un.build_dense(history, history["timestamp"].min(), month_start - HOUR)
    params = un.UniverseParams(min_list_bars=4320 - listing_slack_bars, min_adv_usd=min_adv_usd, top_n=top_n)
    section = un.monthly_cross_section(dense, month_start, params)
    members = section.filter(pl.col("pool_rank").is_not_null()).sort("pool_rank")["symbol"].to_list()
    pairs = pair_candidates(members, list(spot_symbols))
    return Candidates(perp=tuple(members), spot=tuple(sorted(set(pairs["spot_symbol"].to_list()))), month_start=month_start)


# --------------------------------------------------------------------------------------
# 前瞻增量同步（幂等：每个数据集按自己的最大时间戳续传，只补缺口）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Window:
    """一次同步的时间窗：``forward_start`` 到最新已闭合小时 ``last_closed``（都含），``now`` 是本地 UTC 时钟。

    ``sealed_from`` 是实盘前瞻封存起点：``forward_start`` 不得早于它。正式运行它恒为 :data:`FORWARD_SEALED_FROM`（冒烟测试用合成日历，
    可以给出自己的封存起点）。``frozen_until`` 是哈希链日志里已入账的最后一个小时：它及之前的原始缓存不再改写（续传起点不早于它的下一小时），
    重算出的历史账本因此逐位可复现。
    """

    forward_start: datetime
    last_closed: datetime
    now: datetime
    sealed_from: datetime = FORWARD_SEALED_FROM
    frozen_until: datetime | None = None

    def __post_init__(self) -> None:
        if any(stamp.tzinfo is None for stamp in (self.forward_start, self.last_closed, self.now, self.sealed_from, self.frozen_until) if stamp is not None):
            raise ValueError("前瞻窗口的时间必须带时区（一律 UTC）：不带时区的 datetime 会被按本机时区解释")
        if self.forward_start < self.sealed_from:
            raise ValueError(f"前瞻窗口起点 {self.forward_start.isoformat()} 早于实盘前瞻封存起点 {self.sealed_from.isoformat()}")
        if self.last_closed < self.forward_start:
            raise ValueError(f"前瞻窗口里还没有任何已闭合的小时（起点 {self.forward_start.isoformat()}，最新闭合 {self.last_closed.isoformat()}）")
        if self.now < self.last_closed + HOUR:
            raise ValueError("now 不能早于最新闭合小时的右端")
        if self.frozen_until is not None and not self.forward_start <= self.frozen_until <= self.last_closed:
            raise ValueError(f"已入账的最后一个小时 {self.frozen_until.isoformat()} 不在前瞻窗口里")


def cursor_after(cached: pl.DataFrame, column: str, step_ms: int, start: datetime) -> datetime:
    """缓存表里 ``column`` 的最大值加一步；缓存为空时取 ``start``。"""
    return from_ms(to_ms(cached[column].max()) + step_ms) if cached.height else start


def _unavailable(error: RuntimeError) -> bool:
    """REST 明确表示这个标的现在取不到（已下架或尚未交易：HTTP 400 / 404）。不算同步失败，如实登记。"""
    return "HTTP 400" in str(error) or "HTTP 404" in str(error)


def sync_perp(client: RestClient, cache: Path, vision: str, window: Window) -> dict[str, Any]:
    """一个永续标的：成交 K 线、标记价格 K 线、资金费结算与 5 分钟 metrics 续传。返回各数据集的新增行数与最新时刻。"""
    symbol = unified_perp(vision)
    out: dict[str, Any] = {"vision": vision, "symbol": symbol, "market": "perp", "unavailable": False}
    path = cache / "klines_perp" / f"{vision}.parquet"
    klines = read_cache(path, RAW_SCHEMA)
    start = sync_cursor(klines, "open_time", HOUR_MS, window)
    fresh = kline_rows(paged(
        client, FAPI, PERP_KLINES, {"symbol": vision, "interval": "1h"}, step_ms=HOUR_MS, limit=KLINE_LIMIT,
        start_ms=to_ms(start), end_ms=to_ms(window.last_closed),
    )).filter(pl.col("open_time") <= window.last_closed)
    klines = merge_raw(klines, fresh, "open_time", RAW_SCHEMA)
    write_cache(path, klines)
    out.update(n_klines=fresh.height, last_kline=klines["open_time"].max() if klines.height else None)
    path = cache / "klines_mark" / f"{vision}.parquet"
    marks = read_cache(path, MARK_SCHEMA)
    start = sync_cursor(marks, "open_time", HOUR_MS, window)
    fresh = mark_rows(paged(
        client, FAPI, MARK_KLINES, {"symbol": vision, "interval": "1h"}, step_ms=HOUR_MS, limit=KLINE_LIMIT,
        start_ms=to_ms(start), end_ms=to_ms(window.last_closed),
    ))
    marks = merge_raw(marks, fresh, "open_time", MARK_SCHEMA)
    write_cache(path, marks)
    out.update(n_marks=fresh.height, n_marks_missing=int(klines.join(marks, on="open_time", how="anti").height))
    path = cache / "funding" / f"{vision}.parquet"
    funding = read_cache(path, FUNDING_SCHEMA)
    start = sync_cursor(funding, "calc_time", 1, window)
    fresh = funding_rows(paged(
        client, FAPI, FUNDING, {"symbol": vision}, step_ms=HOUR_MS, limit=FUNDING_LIMIT, start_ms=to_ms(start), end_ms=to_ms(window.now)
    ))
    funding = merge_raw(funding, fresh, "calc_time", FUNDING_SCHEMA)
    write_cache(path, funding)
    out.update(n_funding=fresh.height, n_funding_settlements=funding.height)
    path = cache / "metrics_5m" / f"{vision}.parquet"
    five = read_cache(path, FIVE_SCHEMA)
    start = sync_cursor(five, "create_time", STEP_5M_MS, window)  # 样本齐全的最晚一小时之后起重取（补上到货晚的尾巴）
    end = from_ms(to_ms(window.last_closed) + WINDOW_LAST_MINUTE * MIN_MS)
    series: dict[str, pl.DataFrame] = {}
    for column, (route, field) in METRIC_SOURCES.items():
        rows = paged(
            client, FAPI, route, {"symbol": vision, "period": "5m"}, step_ms=STEP_5M_MS, limit=DATA_LIMIT,
            start_ms=to_ms(start), end_ms=to_ms(end), group="data",
        )
        series[column] = series_rows(
            [row for row in rows if to_ms(start) <= int(row["timestamp"]) <= to_ms(end)], field,
            lag_ms=TAKER_LAG_MS if column == TAKER else 0,
        )
    fresh = five_frame(symbol, series)
    merged = merge_five(five, fresh)
    write_cache(path, merged)
    out.update(n_metrics=fresh.height, n_metrics_5m=merged.height)
    return out


def merge_five(cached: pl.DataFrame, fresh: pl.DataFrame) -> pl.DataFrame:
    """5 分钟 metrics 宽表的续传合并：同一时刻新值优先、新值为空时保留旧值（各接口到货时间不一）；``symbol`` 列原样保留。"""
    if not cached.height:
        return fresh
    if not fresh.height:
        return cached
    joined = cached.drop("symbol").join(fresh.drop("symbol"), on="create_time", how="full", coalesce=True)
    columns = [pl.coalesce([pl.col(f"{name}_right"), pl.col(name)]).alias(name) for name in METRIC_VALUE_COLUMNS]
    return joined.select(pl.lit(cached["symbol"][0], dtype=pl.String).alias("symbol"), "create_time", *columns).sort("create_time")


def complete_metrics_hour(five: pl.DataFrame) -> datetime | None:
    """缓存里样本齐全的最晚一个小时：该小时 ``[H:00, H:55]`` 内持仓量（``sum_open_interest``）有 :data:`SAMPLES_PER_HOUR` 个有效样本
    （有限且 > 0）。只看持仓量：``Q1_GUARD`` 的 OI 反转信号只用它，比率列只进币池的缺线过滤，晚到的样本不再等。没有齐全的小时返回 ``None``。"""
    if not five.height:
        return None
    valid = (pl.col("sum_open_interest").is_finite() & (pl.col("sum_open_interest") > 0)).fill_null(False)
    counts = five.select(pl.col("create_time").dt.truncate("1h").alias("hour"), valid.alias("n")).group_by("hour").agg(pl.col("n").sum())
    full = counts.filter(pl.col("n") == SAMPLES_PER_HOUR)
    return full["hour"].max() if full.height else None


def sync_cursor(cached: pl.DataFrame, column: str, step_ms: int, window: Window) -> datetime:
    """一个数据集这次续传的起点：缓存里最大时间戳加一步（5 分钟 metrics 是样本齐全的最晚一小时加一小时，且最多回看
    :data:`METRICS_REFETCH_CAP_HOURS`），再压到已入账的最后一个小时之后——已入账小时的原始缓存从此不再改写。

    缓存为空的标的（新进入候选池）例外：从 ``forward_start`` 起整段补齐——它此前不在任何币池里、没有持仓，补回的早期 K 线不改变已入账的
    账本，而下一个月初的币池截面需要它完整的历史（上市天数、30 天成交额与缺线率）。
    """
    start = window.forward_start
    if cached.height:
        if column == "create_time":
            complete = complete_metrics_hour(cached)
            start = max(start, window.last_closed - timedelta(hours=METRICS_REFETCH_CAP_HOURS))
            if complete is not None:
                start = max(start, complete + HOUR)
        else:
            start = from_ms(to_ms(cached[column].max()) + step_ms)
    if window.frozen_until is not None and cached.height:
        start = max(start, window.frozen_until + HOUR)
    return start


def sync_spot(client: RestClient, cache: Path, vision: str, window: Window) -> dict[str, Any]:
    """一个现货标的：1H 成交 K 线续传（Carry 腿的现货多头腿）。"""
    symbol = vision_to_spot(vision)
    if symbol is None:
        raise ValueError(f"无法识别的现货标的 {vision!r}")
    path = cache / "klines_spot" / f"{vision}.parquet"
    klines = read_cache(path, RAW_SCHEMA)
    start = sync_cursor(klines, "open_time", HOUR_MS, window)
    fresh = kline_rows(paged(
        client, SPOT_API, SPOT_KLINES, {"symbol": vision, "interval": "1h"}, step_ms=HOUR_MS, limit=SPOT_LIMIT,
        start_ms=to_ms(start), end_ms=to_ms(window.last_closed),
    )).filter(pl.col("open_time") <= window.last_closed)
    klines = merge_raw(klines, fresh, "open_time", RAW_SCHEMA)
    write_cache(path, klines)
    return {"vision": vision, "symbol": symbol, "market": "spot", "unavailable": False, "n_klines": fresh.height,
            "last_kline": klines["open_time"].max() if klines.height else None}


def sync_forward(client: RestClient, cache: Path, candidates: Candidates, window: Window, *, log: Any = print) -> dict[str, Any]:
    """候选标的全部续传一遍（线程数不超过 ``client.workers``），返回同步摘要并写 ``forward/sync_state.json``。

    单个标的 REST 已不认（已下架）时登记为 ``unavailable`` 并保留缓存；其它任何失败直接抛出（不带着缺口往下走）。
    """
    started, cache = time.perf_counter(), cache / "forward"
    jobs = [(sync_perp, vision_of(symbol), symbol) for symbol in sorted(candidates.perp, key=vision_of)]  # (任务, 归档名, 统一符号)
    jobs += [(sync_spot, vision_of(symbol), symbol) for symbol in sorted(candidates.spot, key=vision_of)]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        futures = [pool.submit(job, client, cache, vision, window) for job, vision, _ in jobs]
        for (_, vision, symbol), future in zip(jobs, futures, strict=True):
            try:
                rows.append(future.result())
            except Exception as error:
                if isinstance(error, RuntimeError) and _unavailable(error):
                    rows.append({"vision": "unknown", "unavailable": True, "error": str(error)[:200]})
                    continue
                log(f"[feed] {symbol}（{vision}）同步失败（{type(error).__name__}），本次运行终止、没有追加任何小时：{error}")  # 定时任务的中断原因要留下标的与接口
                raise
    summary = {
        "forward_start": window.forward_start.isoformat(), "last_closed": window.last_closed.isoformat(), "synced_at": window.now.isoformat(),
        "month_start": candidates.month_start.isoformat(), "n_perp": len(candidates.perp), "n_spot": len(candidates.spot),
        "n_requests": client.n_requests, "elapsed_sec": time.perf_counter() - started,
        "n_rows": {key: int(sum(int(row.get(key) or 0) for row in rows)) for key in ("n_klines", "n_marks", "n_funding", "n_metrics")},
        "unavailable": [row for row in rows if row.get("unavailable")],
        "n_marks_missing": int(sum(int(row.get("n_marks_missing") or 0) for row in rows)),
        "symbols": rows,
    }
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "sync_state.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    log(
        f"[feed] 前瞻同步 {window.forward_start:%m-%d %H:%M} ~ {window.last_closed:%m-%d %H:%M} UTC：{len(candidates.perp)} 个永续 + "
        f"{len(candidates.spot)} 个现货，新增 {summary['n_rows']}，REST 不认 {len(summary['unavailable'])} 个，{client.n_requests} 次请求，"
        f"{summary['elapsed_sec']:.0f} 秒"
    )
    return summary


def month_starts(first: datetime, last: datetime) -> list[datetime]:
    """``[first, last]`` 覆盖的各个月月初（UTC）。"""
    out: list[datetime] = []
    cursor = first.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while cursor <= last:
        out.append(cursor)
        cursor = (cursor + timedelta(days=32)).replace(day=1)
    return out


def monthly_candidates(
    home: Path, *, warmup_start: datetime, window: Window, min_adv_usd: float, top_n: int, listing_slack_bars: int = 1440
) -> list[Candidates]:
    """窗口里每个月初的候选标的（按月份先后）：第一个月只用预热面板定；之后每个月在「预热 + 已同步的前几个月」的合并面板上定
    （与各腿的月度币池一样，只用月初之前的历史）。"""
    warm = home / "market_cache" / "warmup"
    perp = read_panel(warm / "panel", start=warmup_start, end=window.forward_start - HOUR)
    spot = read_spot_panel(warm / "spot_panel", start=warmup_start, end=window.forward_start - HOUR, columns=SPOT_COLUMNS)
    out: list[Candidates] = []
    for month_start in month_starts(window.forward_start, window.last_closed):
        if month_start > window.forward_start:
            part = load_forward(home / "market_cache", replace(window, last_closed=month_start - HOUR))
            perp = pl.concat([perp, part.perp], how="vertical")
            spot = pl.concat([spot, part.spot], how="vertical")
        out.append(
            forward_candidates(
                perp, spot["spot_symbol"].unique().to_list(), month_start=month_start, min_adv_usd=min_adv_usd, top_n=top_n,
                listing_slack_bars=listing_slack_bars,
            )
        )
    return out


@dataclass(frozen=True)
class Readiness:
    """同步之后的就绪判定：本次可以回放到的小时，以及落后太多、不再拖住窗口的序列。"""

    last_closed: datetime
    clock_end: datetime
    stalled: tuple[dict[str, Any], ...]

    @property
    def lag_hours(self) -> float:
        """回放右端相对时钟上最新闭合小时落后的小时数。"""
        return (self.clock_end - self.last_closed) / HOUR


def sync_readiness(cache: Path, candidates: Candidates, window: Window, *, stale_hours: float = STALE_HOURS) -> Readiness:
    """定出本次可以回放到的小时：只回放「已经到齐」的小时，到货晚的小时留给下一次运行（已入账的小时之后原始缓存冻结，
    带着缺口入账就再也补不上）。

    每条序列算一个就绪小时：永续 = min(最新 K 线, 样本齐全的最晚 metrics 小时)，现货 = 最新 K 线；缓存里没有任何齐全 metrics 小时的永续
    不参与（它的比率 / 持仓量接口还没出数，缺线由币池的缺线过滤处理）。落后不超过 ``stale_hours`` 的序列里，落后小时数的中位数定一道闸
    （接口整体到货晚时窗口整体等），其中最落后的一条再把右端拉回到自己的就绪小时；落后更多的序列视为停更（下架 / 停牌 / 该标的的
    metrics 接口不再更新），登记后不再拖住窗口。若所有序列都落后超过 ``stale_hours``，一个也不视为停更，窗口整体等。
    """
    items: list[tuple[str, str, datetime]] = []
    forward = cache / "forward"
    for vision in sorted(map(vision_of, candidates.perp)):
        klines = read_cache(forward / "klines_perp" / f"{vision}.parquet", RAW_SCHEMA)
        complete = complete_metrics_hour(read_cache(forward / "metrics_5m" / f"{vision}.parquet", FIVE_SCHEMA))
        if not klines.height or complete is None:
            continue
        items.append(("perp", unified_perp(vision), min(klines["open_time"].max(), complete)))
    for vision in sorted(map(vision_of, candidates.spot)):
        klines = read_cache(forward / "klines_spot" / f"{vision}.parquet", RAW_SCHEMA)
        if klines.height:
            items.append(("spot", vision_to_spot(vision) or vision, klines["open_time"].max()))
    if not items:
        raise RuntimeError("前瞻缓存里没有任何候选标的的 K 线与齐全的 metrics，无法回放")
    clock = window.last_closed
    lags = [(clock - ready) / HOUR for _, _, ready in items]
    fresh = [(item, lag) for item, lag in zip(items, lags, strict=True) if lag <= stale_hours]
    judged = fresh or list(zip(items, lags, strict=True))
    end = min(from_ms(to_ms(clock) - statistics.median(lag for _, lag in judged) * HOUR_MS), *(ready for (_, _, ready), _ in judged))
    return Readiness(
        last_closed=end, clock_end=clock,
        stalled=tuple(
            {"market": market, "symbol": symbol, "ready": ready.isoformat(), "lag_hours": round(lag, 2)}
            for (market, symbol, ready), lag in zip(items, lags, strict=True) if fresh and lag > stale_hours
        ),
    )


# --------------------------------------------------------------------------------------
# 读回：前瞻缓存 → 面板；与预热面板拼接（零数据污染：预热不越过封存起点，前瞻不早于前瞻起点）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ForwardData:
    """前瞻窗口内的三套面板（``forward_start ~ last_closed``）与逐标的的缺口检查。"""

    perp: pl.DataFrame
    spot: pl.DataFrame
    metrics: pl.DataFrame
    gaps: pl.DataFrame


GAP_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "n_hours_expected": pl.Int64, "n_hours_have": pl.Int64, "n_hours_missing": pl.Int64, "max_gap_hours": pl.Float64,
}


def forward_gaps(perp: pl.DataFrame, window: Window) -> pl.DataFrame:
    """逐永续标的的缺口检查：``[forward_start, last_closed]`` 应有 ``n_hours_expected`` 根闭合 K 线，缺了多少、最长连续缺口几小时。"""
    expected = int((window.last_closed - window.forward_start) / HOUR) + 1
    rows = []
    for (symbol,), part in perp.group_by("symbol", maintain_order=True):
        hours = [to_ms(stamp) // HOUR_MS for stamp in part["timestamp"].sort()]  # 距纪元的整小时数
        steps = [hours[0] - to_ms(window.forward_start) // HOUR_MS]  # 首根之前的空档 + 相邻间隔（窗口里只有一根时不比较相邻间隔）
        steps += [hours[k + 1] - hours[k] for k in range(len(hours) - 1)]
        rows.append((symbol, expected, part.height, expected - part.height, float(max(steps) - 1 if steps else 0)))
    return pl.DataFrame(rows, schema=GAP_SCHEMA, orient="row").sort(["max_gap_hours", "symbol"], descending=[True, False])


def _stack(parts: list[pl.DataFrame], schema: dict[str, pl.DataType], keys: list[str]) -> pl.DataFrame:
    parts = [part for part in parts if part.height]
    if not parts:
        return pl.DataFrame(schema=schema)
    out = pl.concat(parts, how="vertical").sort(keys)
    if out.select(keys).n_unique() != out.height:
        raise RuntimeError(f"面板里有重复的 {' × '.join(keys)}：前瞻缓存与另一来源的行重叠了")
    return out


def load_forward(cache: Path, window: Window) -> ForwardData:
    """把 ``<cache>/forward/`` 下的原始缓存组装成三套面板（组装是缓存内容的纯函数，重跑逐位相同）。"""
    cache = cache / "forward"
    perps, spots, metrics = [], [], []
    data_end = window.last_closed + timedelta(minutes=WINDOW_LAST_MINUTE)
    for path in sorted((cache / "klines_perp").glob("*.parquet")):
        symbol = unified_perp(path.stem)
        perps.append(perp_panel_rows(
            symbol, read_cache(path, RAW_SCHEMA), read_cache(cache / "klines_mark" / path.name, MARK_SCHEMA),
            read_cache(cache / "funding" / path.name, FUNDING_SCHEMA), start=window.forward_start, end=window.last_closed,
        ))
        five = read_cache(cache / "metrics_5m" / path.name, FIVE_SCHEMA)
        # 多读窗口起点之前一小时的样本只为聚合出起点那一小时；聚合结果里早于窗口起点的小时丢掉
        metrics.append(
            aggregate_metrics_hourly(five.filter(pl.col("create_time") >= window.forward_start - HOUR), data_end=data_end)
            .filter(pl.col("timestamp") >= window.forward_start)
        )
    for path in sorted((cache / "klines_spot").glob("*.parquet")):
        symbol = vision_to_spot(path.stem)
        if symbol is not None:
            spots.append(spot_panel_rows(symbol, read_cache(path, RAW_SCHEMA), start=window.forward_start, end=window.last_closed))
    perp = _stack(perps, PANEL_SCHEMA, ["timestamp", "symbol"])
    spot = _stack(spots, SPOT_SCHEMA, ["timestamp", "spot_symbol"])
    metric = _stack(metrics, METRICS_SCHEMA, ["timestamp", "symbol"])
    for name, frame in (("永续", perp), ("现货", spot), ("metrics", metric)):
        if frame.height and not (window.forward_start <= frame["timestamp"].min() and frame["timestamp"].max() <= window.last_closed):
            raise RuntimeError(f"前瞻{name}面板的时间范围越出 [{window.forward_start}, {window.last_closed}]")
    return ForwardData(perp=perp, spot=spot, metrics=metric, gaps=forward_gaps(perp, window))


def load_markets(home: Path, *, warmup_start: datetime, window: Window) -> tuple[qd.Markets, ForwardData]:
    """预热面板（经适配器导出的 ``data_ext/`` 三套面板，右端是前瞻起点前一小时）+ 前瞻面板 → 四条腿共用的三份行情。"""
    warm = home / "market_cache" / "warmup"
    warmup_end = window.forward_start - HOUR
    parts = (
        read_panel(warm / "panel", start=warmup_start, end=warmup_end),
        read_spot_panel(warm / "spot_panel", start=warmup_start, end=warmup_end, columns=SPOT_COLUMNS),
        read_metrics_panel(warm / "metrics_panel", start=warmup_start, end=warmup_end, columns=METRICS_COLUMNS),
    )
    for frame in parts:
        if not frame.height or frame["timestamp"].max() >= FORWARD_SEALED_FROM:
            raise RuntimeError(f"预热面板为空或读到了 {FORWARD_SEALED_FROM.isoformat()} 起的数据（最大时间戳 {frame['timestamp'].max()}），拒绝启动")
    forward = load_forward(home / "market_cache", window)
    return (
        qd.Markets(
            perp=pl.concat([parts[0], forward.perp], how="vertical").sort(["timestamp", "symbol"]),
            spot=pl.concat([parts[1], forward.spot], how="vertical").sort(["timestamp", "spot_symbol"]),
            metrics=pl.concat([parts[2], forward.metrics], how="vertical").sort(["timestamp", "symbol"]),
        ),
        forward,
    )


def ensure_warmup(home: Path, data_ext_root: Path | str, *, start: datetime, end: datetime, log: Any = print) -> dict[str, Any]:
    """预热行情只导出一次：``<home>/market_cache/warmup/`` 下已有 ``adapter_audit.json`` 就直接读回，否则经联合层的只读适配器导出。"""
    warm = home / "market_cache" / "warmup"
    audit_path = warm / "adapter_audit.json"
    if audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))
    if end >= FORWARD_SEALED_FROM:
        raise ValueError(f"预热窗口右端 {end.isoformat()} 越过实盘前瞻封存起点 {FORWARD_SEALED_FROM.isoformat()}")
    started = time.perf_counter()
    audit = adapter.build_panels(data_ext_root, warm, start=start, end=end)
    adapter.save_audit(audit, audit_path)
    log(f"[feed] 预热面板已从 data_ext 导出到 {warm}（{time.perf_counter() - started:.0f} 秒）")
    return json.loads(audit_path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# 实时盘口：bookTicker 采样（只读；同一执行小时里已有的快照不重复写）
# --------------------------------------------------------------------------------------
SNAPSHOT_NAMES: tuple[str, ...] = ("ts_utc", "market", "symbol", "bidPrice", "bidQty", "askPrice", "askQty", "exchange_ts_utc")


def book_ticker(client: RestClient) -> dict[str, dict[str, dict[str, Any]]]:
    """全市场一档盘口（永续 + 现货各一次请求）→ ``{perp / spot: {统一符号: {bidPrice, bidQty, askPrice, askQty, exchange_ts_utc}}}``。"""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for market, base in (("perp", FAPI), ("spot", SPOT_API)):
        table: dict[str, dict[str, Any]] = {}
        for row in client.get_json(f"{base}{BOOK_TICKER}"):
            try:
                symbol = unified_perp(str(row["symbol"])) if market == "perp" else vision_to_spot(str(row["symbol"]))
            except ValueError:
                continue
            if symbol is None:
                continue
            table[symbol] = {
                "bidPrice": float(row["bidPrice"]), "bidQty": float(row["bidQty"]), "askPrice": float(row["askPrice"]),
                "askQty": float(row["askQty"]), "exchange_ts_utc": from_ms(int(row["time"])).isoformat() if row.get("time") is not None else None,
            }
        out[market] = table
    return out


def load_snapshots(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_snapshots(path: Path, now: datetime, books: dict[str, dict[str, dict[str, Any]]], wanted: dict[str, Sequence[str]]) -> int:
    """把持仓池 + 候选池的盘口追加到 ``bookticker_snapshots.jsonl``；``now`` 所在的执行小时里已有快照的标的不重复写。返回写入行数。"""
    hour = now.replace(minute=0, second=0, microsecond=0)
    seen = {(row["market"], row["symbol"]) for row in load_snapshots(path) if hour <= datetime.fromisoformat(row["ts_utc"]) < hour + HOUR}
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for market in ("perp", "spot"):
            for symbol in wanted.get(market, ()):
                if (market, symbol) in seen or symbol not in books.get(market, {}):
                    continue
                row = {"ts_utc": now.isoformat(timespec="milliseconds"), "market": market, "symbol": symbol, **books[market][symbol]}
                handle.write(json.dumps({name: row[name] for name in SNAPSHOT_NAMES}, ensure_ascii=False) + "\n")
                written += 1
    return written


def limit_lookup(snapshots: Sequence[dict[str, Any]], market: str, symbol: str, hour: datetime) -> dict[str, Any] | None:
    """执行小时 ``[hour, hour + 1h)`` 内最早的一条盘口快照；没有则返回 ``None``（挂单价回落到该小时开盘价）。"""
    hits = [
        row for row in snapshots if row["market"] == market and row["symbol"] == symbol
        and hour <= datetime.fromisoformat(row["ts_utc"]) < hour + HOUR
    ]
    return min(hits, key=lambda row: row["ts_utc"]) if hits else None


# --------------------------------------------------------------------------------------
# 合成行情 → 前瞻原始缓存（冒烟测试与单测用）
# --------------------------------------------------------------------------------------
def cache_from_frames(cache: Path, perp: pl.DataFrame, spot: pl.DataFrame, metrics: pl.DataFrame, window: Window) -> dict[str, int]:
    """把现成的面板行按标的拆回 ``<cache>/forward/`` 下的前瞻原始缓存，让正式的读回 / 组装路径在合成行情上原样走一遍。

    每个小时的 5 分钟 metrics 由该小时的 1H 值原样复制 :data:`SAMPLES_PER_HOUR` 份（只求组装路径一致，不代表真实的 5 分钟形态）；
    永续的 ``close_time`` 取该小时的最后一毫秒。返回各数据集的行数。
    """
    forward, counts = cache / "forward", dict.fromkeys(CACHE_SETS, 0)
    in_window = (pl.col("timestamp") >= window.forward_start) & (pl.col("timestamp") <= window.last_closed)

    def klines(part: pl.DataFrame) -> pl.DataFrame:
        return part.select(
            pl.col("timestamp").alias("open_time"), *[pl.col(name) for name in KLINE_VALUE_NAMES],
            (pl.col("timestamp") + HOUR - timedelta(milliseconds=1)).alias("close_time"),
        ).select([pl.col(name).cast(RAW_SCHEMA[name], strict=False) for name in RAW_SCHEMA])

    def typed(frame: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
        return frame.select([pl.col(name).cast(schema[name], strict=False) for name in schema])

    for (symbol,), part in perp.filter(in_window).group_by("symbol", maintain_order=True):
        vision, part = vision_of(symbol), part.sort("timestamp")
        bars = klines(part)
        funding = part.filter(pl.col("funding_rate") != 0.0).select(pl.col("timestamp").alias("calc_time"), "funding_rate")
        write_cache(forward / "klines_perp" / f"{vision}.parquet", bars)
        write_cache(forward / "klines_mark" / f"{vision}.parquet", typed(part.select(pl.col("timestamp").alias("open_time"), "mark_close"), MARK_SCHEMA))
        write_cache(forward / "funding" / f"{vision}.parquet", typed(funding, FUNDING_SCHEMA))
        counts["klines_perp"] += bars.height
        counts["klines_mark"] += part.height
        counts["funding"] += funding.height
    for (symbol,), part in spot.filter(in_window).group_by("spot_symbol", maintain_order=True):
        bars = klines(part.sort("timestamp"))
        write_cache(forward / "klines_spot" / f"{vision_of(symbol)}.parquet", bars)
        counts["klines_spot"] += bars.height
    for (symbol,), part in metrics.filter(in_window).group_by("symbol", maintain_order=True):
        hours = part.select(pl.col("timestamp").alias("hour"), *[pl.col(alias).alias(name) for name, alias in METRIC_ALIASES.items()])
        five = hours.join(pl.DataFrame({"k": range(SAMPLES_PER_HOUR)}), how="cross").select(
            pl.lit(symbol, dtype=pl.String).alias("symbol"), (pl.col("hour") + pl.duration(minutes=pl.col("k") * 5)).alias("create_time"),
            *[pl.col(name) for name in METRIC_VALUE_COLUMNS],
        )
        write_cache(forward / "metrics_5m" / f"{vision_of(symbol)}.parquet", five)
        counts["metrics_5m"] += five.height
    return counts


__all__ = [
    "ALLOWED_HOSTS", "ALLOWED_PATHS", "CACHE_SETS", "Candidates", "ForwardData", "Readiness", "RestClient", "Window", "aggregate_metrics_hourly",
    "append_snapshots", "book_ticker", "cache_from_frames", "closed_hour_end", "complete_metrics_hour", "cursor_after", "ensure_warmup",
    "five_frame", "forward_candidates", "forward_gaps", "from_ms", "funding_rows", "kline_rows", "limit_lookup", "load_forward", "load_markets",
    "load_snapshots", "mark_rows", "merge_five", "merge_raw", "month_starts", "monthly_candidates", "paged", "perp_panel_rows", "read_cache",
    "series_rows", "spot_panel_rows", "sync_cursor", "sync_forward", "sync_perp", "sync_readiness", "sync_spot", "to_ms", "unified_perp",
    "vision_of", "write_cache",
]
