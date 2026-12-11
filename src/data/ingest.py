"""数据接入：调用已打补丁的 ``kline_data.BinanceVisionDownloader`` 批量拉取 Binance U 本位永续合约 K 线。

职责边界
--------
* 下载 / 解析 / 落盘（按月分区 Parquet + 元数据）全部委托给 ``kline_data``，本模块不重复造下载轮子。
  ``kline_data`` 只在真正下载时惰性导入，裁判层与两个策略分支都不依赖它。
* 合约发现（消除幸存者偏差），三种来源：
  - ``exchange``：Binance 合约 REST ``fapi/v1/exchangeInfo``（在架合约，含 ``onboardDate`` / ``baseAsset``）；
  - ``vision``：``data.binance.vision`` 归档桶目录列举（凡历史上留有月度归档的合约，含已下架）；
  - ``union``：两者并集（默认）。
* 下载区间裁剪：``kline_data`` 对每个月先取月度归档、404 时逐日回退；若对上线前 / 下架后的月份也逐日
  回退会产生大量无效请求。这里先用归档桶列举拿到每个合约实际存在月度归档的月份，只对有数据的区间下载。
* 并发与断点续传：按合约多线程下载；``ingest_status.json`` 记录每个合约已覆盖的区间，重跑时只补拉
  上次结束所在月份的月初之后的增量（月度归档可能晚发布，且资金费率只有月度归档）。
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote as url_quote
from urllib.parse import urlencode

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from ..config import UTC, get_section, parse_utc, resolve_path

console = Console()
_progress_console = Console(stderr=True)

EXCHANGE_INFO_URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"
VISION_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
USER_AGENT = "crypto_xs_quant/0.1 (phase1-ingest)"
STATUS_FILENAME = "ingest_status.json"
UNIVERSE_FILENAME = "universe.csv"
ARCHIVE_MONTH_RE = re.compile(r"-(\d{4})-(\d{2})\.zip$")

MonthLister = Callable[[str], "list[tuple[int, int]] | None"]
DownloaderFactory = Callable[[], Any]


# --------------------------------------------------------------------------------------
# 时间 / 符号小工具
# --------------------------------------------------------------------------------------
def month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=UTC)


def next_month_start(year: int, month: int) -> datetime:
    return datetime(year + 1, 1, 1, tzinfo=UTC) if month == 12 else datetime(year, month + 1, 1, tzinfo=UTC)


def month_end_hour(year: int, month: int) -> datetime:
    """某月最后一根 1H K 线的开盘时间（23:00）。"""
    return next_month_start(year, month) - timedelta(hours=1)


def month_of(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


def previous_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def previous_month_end(now: datetime) -> datetime:
    """上一个完整自然月的最后一小时（资金费率只有月度归档，当月数据不完整）。"""
    return month_end_hour(*previous_month(now.year, now.month))


def market_prefix(market: str) -> str:
    """归档路径里的市场前缀（与 kline_data.BinanceVisionDownloader._market_prefix 保持一致）。"""
    market = market.lower()
    if market in ("um", "future", "futures", "swap"):
        return "futures/um"
    if market == "cm":
        return "futures/cm"
    if market == "spot":
        return "spot"
    raise ValueError(f"Unsupported Binance Vision market: {market}")


def to_vision_symbol(symbol: str) -> str:
    """统一合约符号 ``BTC/USDT:USDT`` → 归档文件名符号 ``BTCUSDT``。"""
    return symbol.split(":")[0].replace("/", "").upper()


def from_vision_symbol(vision_symbol: str, quote_asset: str = "USDT") -> str | None:
    """归档文件名符号 ``BTCUSDT`` → 统一合约符号 ``BTC/USDT:USDT``。

    不符合 ``<BASE><QUOTE>`` 命名的归档目录（交割合约 ``BTCUSDT_230929``、币本位 ``BTCUSD_PERP``、
    ``*SETTLED`` 等）返回 None。
    """
    if not vision_symbol.endswith(quote_asset) or len(vision_symbol) <= len(quote_asset):
        return None
    base = vision_symbol[: -len(quote_asset)]
    if "_" in base:
        return None
    return f"{base}/{quote_asset}:{quote_asset}"


def symbol_id_to_symbol(symbol_id: str) -> str | None:
    """kline_data 存储目录名 → 统一合约符号。

    kline_data 的 ``sanitize_symbol_id`` 把 ``BTC/USDT:USDT`` 存为 ``BTCUSDT_USDT``；
    现货目录（无下划线，如 ``BTCUSDT``）不属于本项目的合约面板，返回 None。
    """
    if "_" not in symbol_id:
        return None
    base_quote, settle = symbol_id.split("_", 1)
    if not settle or not base_quote.endswith(settle) or len(base_quote) <= len(settle):
        return None
    return f"{base_quote[: -len(settle)]}/{settle}:{settle}"


# --------------------------------------------------------------------------------------
# HTTP / 归档桶列举
# --------------------------------------------------------------------------------------
def build_opener(proxy: str | None = None) -> urllib.request.OpenerDirector:
    """显式代理时使用 ProxyHandler；否则沿用系统 / 环境代理设置。"""
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener()


def http_get(url: str, opener: urllib.request.OpenerDirector, timeout: int, attempts: int = 3) -> bytes:
    """带简单重试的 GET；404 直接抛出（调用方据此判断归档不存在）。"""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last_exc = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:  # 网络抖动 / 超时
            last_exc = e
        if attempt < attempts - 1:
            time.sleep(2.0 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _list_vision_page(
    prefix: str,
    opener: urllib.request.OpenerDirector,
    timeout: int,
    *,
    delimiter: str | None,
    token: str | None = None,
) -> tuple[list[str], str | None]:
    """归档桶 ListObjectsV2 的一页，返回 ``(条目列表, 下一页 token)``。

    ``delimiter='/'`` 时条目为子目录名（合约符号）；``delimiter=None`` 时条目为完整对象键。
    """
    params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if delimiter:
        params["delimiter"] = delimiter
    if token:
        params["continuation-token"] = token
    root = ET.fromstring(http_get(f"{VISION_LIST_URL}?{urlencode(params)}", opener, timeout))
    items: list[str] = []
    next_token: str | None = None
    truncated = False
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag == "CommonPrefixes":
            for child in elem:
                if _local_tag(child.tag) == "Prefix" and child.text:
                    items.append(child.text.rstrip("/").rsplit("/", 1)[-1])
        elif tag == "Key" and not delimiter and elem.text:
            items.append(elem.text)
        elif tag == "NextContinuationToken" and elem.text:
            next_token = elem.text
        elif tag == "IsTruncated":
            truncated = (elem.text or "").strip() == "true"
    return items, (next_token if truncated else None)


def list_vision_symbols(
    *,
    market: str = "um",
    quote_asset: str = "USDT",
    proxy: str | None = None,
    timeout: int = 60,
) -> list[str]:
    """列举归档桶里历史上留有月度 K 线归档的全部合约目录名（含已下架），只保留 ``<BASE><QUOTE>`` 命名者。"""
    opener = build_opener(proxy)
    prefix = f"data/{market_prefix(market)}/monthly/klines/"
    names: set[str] = set()
    token: str | None = None
    while True:
        page, token = _list_vision_page(prefix, opener, timeout, delimiter="/", token=token)
        names.update(page)
        if token is None:
            break
    return sorted(n for n in names if from_vision_symbol(n, quote_asset) is not None)


def list_archive_months(
    vision_symbol: str,
    *,
    interval: str = "1h",
    market: str = "um",
    proxy: str | None = None,
    timeout: int = 60,
) -> list[tuple[int, int]]:
    """列举某合约在归档桶里实际存在的月度 K 线归档月份（升序）。"""
    opener = build_opener(proxy)
    prefix = f"data/{market_prefix(market)}/monthly/klines/{url_quote(vision_symbol, safe='')}/{interval}/"
    months: set[tuple[int, int]] = set()
    token: str | None = None
    while True:
        keys, token = _list_vision_page(prefix, opener, timeout, delimiter=None, token=token)
        for key in keys:
            m = ARCHIVE_MONTH_RE.search(key)
            if m:
                months.add((int(m.group(1)), int(m.group(2))))
        if token is None:
            break
    return sorted(months)


# --------------------------------------------------------------------------------------
# 合约发现
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SymbolMeta:
    symbol: str  # 统一合约符号，如 BTC/USDT:USDT
    vision_symbol: str  # 归档文件名符号，如 BTCUSDT
    base: str | None  # 基础资产
    status: str | None  # 交易所状态（TRADING / SETTLING / ...）；None 表示仅见于归档（已下架）
    onboard_date: datetime | None  # 上线时间
    source: str  # exchange | vision | both | config


def fetch_exchange_symbols(
    *,
    contract_types: Iterable[str] = ("PERPETUAL",),
    quote_asset: str = "USDT",
    proxy: str | None = None,
    timeout: int = 60,
) -> tuple[list[SymbolMeta], set[str]]:
    """从 Binance 合约 REST 的 exchangeInfo 读取 USDT 永续合约（含结算中的已下架合约）。

    返回 ``(目标合约, 同计价资产但属于其他合约类型的归档符号)``；后者用于把归档桶里
    仅凭名字无法辨认类型的合约（如 ``TRADIFI_PERPETUAL``）从历史合约集合中剔除。
    """
    data = json.loads(http_get(EXCHANGE_INFO_URL, build_opener(proxy), timeout))
    out: list[SymbolMeta] = []
    other_types: set[str] = set()
    wanted = set(contract_types)
    for item in data.get("symbols", []):
        if item.get("contractType") not in wanted:
            if item.get("quoteAsset") == quote_asset:
                other_types.add(str(item.get("symbol", "")))
            continue
        if item.get("quoteAsset") != quote_asset:
            continue
        vision_symbol = str(item.get("symbol", ""))
        symbol = from_vision_symbol(vision_symbol, quote_asset)
        if symbol is None:
            continue
        onboard_ms = item.get("onboardDate")
        onboard = (
            datetime.fromtimestamp(onboard_ms / 1000, tz=UTC)
            if isinstance(onboard_ms, (int, float)) and onboard_ms > 0
            else None
        )
        out.append(
            SymbolMeta(
                symbol=symbol,
                vision_symbol=vision_symbol,
                base=item.get("baseAsset"),
                status=item.get("status"),
                onboard_date=onboard,
                source="exchange",
            )
        )
    return sorted(out, key=lambda m: m.vision_symbol), other_types


def discover_symbols(
    *,
    source: str = "union",
    market: str = "um",
    quote_asset: str = "USDT",
    contract_types: Iterable[str] = ("PERPETUAL",),
    proxy: str | None = None,
    timeout: int = 60,
    exclude_symbols: Iterable[str] = (),
) -> list[SymbolMeta]:
    """发现合约列表。``union`` 模式下任一来源失败只告警并使用另一来源；全部失败才抛错。

    非 ASCII 命名的合约跳过（kline_data 直接把符号拼进 URL，无法处理）。
    """
    if source not in ("exchange", "vision", "union"):
        raise ValueError(f"discover_source 必须是 exchange / vision / union，得到 {source!r}")
    metas: dict[str, SymbolMeta] = {}
    other_contract_types: set[str] = set()
    errors: list[str] = []
    if source in ("exchange", "union"):
        try:
            included, other_contract_types = fetch_exchange_symbols(
                contract_types=contract_types, quote_asset=quote_asset, proxy=proxy, timeout=timeout
            )
            for meta in included:
                metas[meta.symbol] = meta
        except Exception as e:  # 网络 / 解析失败
            errors.append(f"exchange: {type(e).__name__}: {e}")
    if source in ("vision", "union"):
        try:
            for name in list_vision_symbols(market=market, quote_asset=quote_asset, proxy=proxy, timeout=timeout):
                symbol = from_vision_symbol(name, quote_asset)
                if symbol is None or not symbol.isascii() or name in other_contract_types:
                    continue
                if symbol in metas:
                    metas[symbol] = replace(metas[symbol], source="both")
                else:
                    metas[symbol] = SymbolMeta(
                        symbol=symbol,
                        vision_symbol=name,
                        base=name[: -len(quote_asset)],
                        status=None,
                        onboard_date=None,
                        source="vision",
                    )
        except Exception as e:  # 网络 / 解析失败
            errors.append(f"vision: {type(e).__name__}: {e}")
    if not metas:
        raise RuntimeError("合约发现失败：" + ("；".join(errors) or "未发现任何合约"))
    for message in errors:
        console.print(f"[yellow]合约发现部分失败（已用可用来源继续）：{message}[/yellow]")
    excluded = set(exclude_symbols)
    return sorted((m for m in metas.values() if m.symbol not in excluded), key=lambda m: m.vision_symbol)


def write_universe_csv(path: Path, metas: Iterable[SymbolMeta]) -> None:
    """把发现的合约清单落盘（data/ 下，不入库），供面板体检与人工核对。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'{m.symbol},{m.vision_symbol},{m.base or ""},{m.status or "ARCHIVED"},'
        f'{m.onboard_date.strftime("%Y-%m-%d") if m.onboard_date else ""},{m.source}'
        for m in metas
    ]
    header = "symbol,vision_symbol,base,status,onboard_date,source"
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# 批量下载
# --------------------------------------------------------------------------------------
@dataclass
class IngestConfig:
    raw_root: Path  # kline_data 的 storage.root_path
    start: datetime
    end: datetime
    interval: str = "1h"
    market: str = "um"
    exchange: str = "binance"
    quote_asset: str = "USDT"
    contract_types: tuple[str, ...] = ("PERPETUAL",)
    discover_source: str = "union"
    symbols: tuple[str, ...] | None = None  # None = 自动发现
    exclude_symbols: tuple[str, ...] = ()
    include_mark_price: bool = True
    include_funding_rate: bool = True
    proxy: str | None = None
    timeout_sec: int = 60
    max_workers: int = 16
    force: bool = False
    max_attempts: int = 3
    trim_by_archive: bool = True  # 先列举归档月份，裁剪下载区间
    fresh_hours: int = 24  # 已有数据距请求结束时间不足该小时数视为已最新

    @classmethod
    def from_config(cls, cfg: dict, *, force: bool | None = None, max_workers: int | None = None) -> "IngestConfig":
        data = get_section(cfg, "data", default={}) or {}
        ingest = get_section(data, "ingest", default={}) or {}
        start = parse_utc(data.get("start"))
        if start is None:
            raise ValueError("配置缺少 data.start")
        end = parse_utc(ingest.get("end")) or datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        if end <= start:
            raise ValueError("data.ingest.end 必须晚于 data.start")
        raw_symbols = data.get("symbols", "discover")
        if isinstance(raw_symbols, (list, tuple)):
            symbols: tuple[str, ...] | None = tuple(str(s) for s in raw_symbols)
            if not symbols:
                raise ValueError("data.symbols 为列表时不能为空")
        elif str(raw_symbols) == "discover":
            symbols = None
        else:
            raise ValueError("data.symbols 必须是 discover 或合约列表")
        return cls(
            raw_root=resolve_path(data.get("raw_root", "data/kline")),
            start=start,
            end=end,
            interval=str(data.get("interval", "1h")),
            market=str(ingest.get("market", "um")),
            exchange=str(data.get("exchange", "binance")),
            quote_asset=str(ingest.get("quote_asset", "USDT")),
            contract_types=tuple(ingest.get("contract_types") or ["PERPETUAL"]),
            discover_source=str(ingest.get("discover_source", "union")),
            symbols=symbols,
            exclude_symbols=tuple(ingest.get("exclude_symbols") or ()),
            include_mark_price=bool(ingest.get("include_mark_price", True)),
            include_funding_rate=bool(ingest.get("include_funding_rate", True)),
            proxy=ingest.get("proxy"),
            timeout_sec=int(ingest.get("timeout_sec", 60)),
            max_workers=int(max_workers or ingest.get("max_workers", 16)),
            force=bool(ingest.get("force", False) if force is None else force),
            max_attempts=int(ingest.get("max_attempts", 3)),
            trim_by_archive=bool(ingest.get("trim_by_archive", True)),
            fresh_hours=int(ingest.get("fresh_hours", 24)),
        )


@dataclass(frozen=True)
class IngestJob:
    symbol: str
    start: datetime
    end: datetime


@dataclass
class IngestSummary:
    n_discovered: int
    n_downloaded: int
    rows_downloaded: int
    skipped: dict[str, int]  # 跳过原因 → 数量
    failures: list[tuple[str, str]]  # (合约, 错误)
    elapsed_sec: float
    raw_root: Path
    status_path: Path

    @property
    def ok(self) -> bool:
        return not self.failures

    def print_report(self) -> None:
        table = Table(title="Ingest summary", box=None)
        table.add_column("item")
        table.add_column("value", justify="right")
        table.add_row("discovered symbols", str(self.n_discovered))
        table.add_row("downloaded (this run)", str(self.n_downloaded))
        table.add_row("rows downloaded (this run)", str(self.rows_downloaded))
        for reason, count in sorted(self.skipped.items()):
            table.add_row(f"skipped: {reason}", str(count))
        table.add_row("failed", str(len(self.failures)))
        table.add_row("elapsed", f"{self.elapsed_sec:.0f}s")
        console.print(table)
        for symbol, message in self.failures[:20]:
            console.print(f"[red]  FAILED {symbol}: {message}[/red]")
        if len(self.failures) > 20:
            console.print(f"[red]  ... 共 {len(self.failures)} 个失败，详见 {self.status_path}[/red]")

    def __str__(self) -> str:
        return (
            f"IngestSummary(discovered={self.n_discovered}, downloaded={self.n_downloaded}, "
            f"rows={self.rows_downloaded}, skipped={self.skipped}, failed={len(self.failures)}, "
            f"elapsed={self.elapsed_sec:.0f}s)"
        )


def plan_jobs(
    cfg: IngestConfig,
    symbol: str,
    months: list[tuple[int, int]] | None,
    prev: dict[str, Any] | None,
) -> tuple[list[IngestJob], str]:
    """规划单个合约的下载任务，返回 ``(任务列表, 跳过原因)``。

    * ``months`` 为归档桶里实际存在的月度归档（None 表示列举失败或关闭裁剪，退化为不裁剪）；
    * 起点裁剪到第一个有归档的月份；
    * 若最后一个归档早于上个月，视为已下架，截止到最后一个归档月份的末尾；
    * 断点续传（上次已覆盖 ``[prev.start, prev.end]``）：
      - 配置起点更早时补拉更早的历史段（回补历史）；
      - 上次终点距下载终点超过 ``fresh_hours`` 时，从上次终点所在月份的月初起补拉增量；
      - 两者都不需要则跳过（``up_to_date``）。
    """
    start, end = cfg.start, cfg.end
    if months is not None:
        in_range = [m for m in months if month_of(start) <= m <= month_of(end)]
        if not in_range:
            return [], "no_archive_in_range"
        start = max(start, month_start(*in_range[0]))
        if in_range[-1] < previous_month(*month_of(end)):
            end = min(end, month_end_hour(*in_range[-1]))
    if start > end:
        return [], "empty_window"
    prev_start = prev_end = None
    if prev and prev.get("ok") and not cfg.force:
        prev_start, prev_end = parse_utc(prev.get("start")), parse_utc(prev.get("end"))
    if prev_start is None or prev_end is None:
        return [IngestJob(symbol=symbol, start=start, end=end)], ""
    jobs: list[IngestJob] = []
    if start < prev_start:  # 回补历史：配置起点早于已覆盖起点
        jobs.append(IngestJob(symbol=symbol, start=start, end=min(end, prev_start - timedelta(hours=1))))
    if prev_end < end - timedelta(hours=cfg.fresh_hours):  # 补增量：月度归档可能晚发布，从上次终点所在月份月初重拉
        tail_start = max(start, month_start(prev_end.year, prev_end.month))
        if tail_start <= end:
            jobs.append(IngestJob(symbol=symbol, start=tail_start, end=end))
    if not jobs:
        return [], "up_to_date"
    return jobs, ""


class Ingestor:
    """按合约并发调用 kline_data 下载，并维护断点状态清单。"""

    def __init__(
        self,
        cfg: IngestConfig,
        *,
        downloader_factory: DownloaderFactory | None = None,
        month_lister: MonthLister | None = None,
        symbol_discoverer: Callable[[], list[SymbolMeta]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.status_path = cfg.raw_root / STATUS_FILENAME
        self._lock = threading.Lock()
        self._local = threading.local()
        self._kline_config: Any = None
        self._month_lister = month_lister or self._default_list_months
        self._discover = symbol_discoverer or self._default_discover
        self._downloader_factory = downloader_factory or self._default_downloader

    # -- 默认依赖（可在测试中注入替换） -------------------------------------------------
    def _default_discover(self) -> list[SymbolMeta]:
        cfg = self.cfg
        if cfg.symbols is not None:
            return [
                SymbolMeta(
                    symbol=s,
                    vision_symbol=to_vision_symbol(s),
                    base=s.split("/", 1)[0],
                    status="TRADING",
                    onboard_date=None,
                    source="config",
                )
                for s in cfg.symbols
            ]
        return discover_symbols(
            source=cfg.discover_source,
            market=cfg.market,
            quote_asset=cfg.quote_asset,
            contract_types=cfg.contract_types,
            proxy=cfg.proxy,
            timeout=cfg.timeout_sec,
            exclude_symbols=cfg.exclude_symbols,
        )

    def _default_list_months(self, vision_symbol: str) -> list[tuple[int, int]] | None:
        if not self.cfg.trim_by_archive:
            return None
        try:
            return list_archive_months(
                vision_symbol,
                interval=self.cfg.interval,
                market=self.cfg.market,
                proxy=self.cfg.proxy,
                timeout=self.cfg.timeout_sec,
            )
        except Exception as e:  # 列举失败不阻塞下载，退化为不裁剪区间
            console.print(f"[yellow]归档月份列举失败 {vision_symbol}（退化为不裁剪区间）: {e}[/yellow]")
            return None

    def _default_downloader(self) -> Any:
        dl = getattr(self._local, "downloader", None)
        if dl is None:
            from kline_data.storage.binance_vision import BinanceVisionDownloader

            dl = BinanceVisionDownloader(self._kline_config, timeout=self.cfg.timeout_sec)
            self._local.downloader = dl
        return dl

    # -- 单合约处理 ---------------------------------------------------------------------
    def _process_symbol(self, meta: SymbolMeta, prev: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
        """返回 ``(kind, 状态记录)``，kind ∈ ok / skipped / failed。"""
        now = datetime.now(UTC).isoformat()
        months = self._month_lister(meta.vision_symbol)
        jobs, reason = plan_jobs(self.cfg, meta.symbol, months, prev)
        if not jobs:
            return "skipped", {**(prev or {}), "ok": True, "status": reason, "updated_at": now}
        rows = 0
        resume = bool(prev and prev.get("ok") and not self.cfg.force)
        covered: list[datetime] = []
        job_ends: list[datetime] = []
        try:
            for job in jobs:
                job_rows, job_end = self._download(job)
                rows += job_rows
                covered.append(job.start)
                if job_end is not None:
                    job_ends.append(job_end)
        except Exception as e:
            return "failed", {
                **(prev or {}),
                "ok": False,
                "status": "failed",
                "detail": f"{type(e).__name__}: {e}"[:500],
                "updated_at": now,
            }
        if resume:  # 续传：已覆盖区间 = 原有区间 ∪ 本次下载区间
            covered += [ts for ts in (parse_utc(prev.get("start")), parse_utc(prev.get("end"))) if ts is not None]
            job_ends += [ts for ts in (parse_utc(prev.get("end")),) if ts is not None]
        record = {
            **(prev or {}),
            "ok": True,
            "status": "ok" if rows > 0 else "empty",
            "rows": rows,
            "start": min(covered).isoformat(),
            "end": max(job_ends).isoformat() if job_ends else None,
            "updated_at": now,
        }
        return ("ok" if rows > 0 else "skipped"), record

    def _download(self, job: IngestJob) -> tuple[int, datetime | None]:
        cfg = self.cfg
        last_exc: Exception | None = None
        for attempt in range(cfg.max_attempts):
            try:
                df = self._downloader_factory().download_klines(
                    symbol=job.symbol,
                    start_time=job.start,
                    end_time=job.end,
                    interval=cfg.interval,
                    market=cfg.market,
                    exchange=cfg.exchange,
                    include_mark_price=cfg.include_mark_price,
                    include_funding_rate=cfg.include_funding_rate,
                    save=True,
                )
                n = int(len(df))
                end_ts: datetime | None = None
                if n:
                    ts = df["timestamp"].max()
                    end_ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else datetime.fromisoformat(str(ts))
                    end_ts = end_ts.replace(tzinfo=UTC) if end_ts.tzinfo is None else end_ts.astimezone(UTC)
                return n, end_ts
            except Exception as e:  # kline_data 内部异常 / 网络异常
                last_exc = e
                if attempt < cfg.max_attempts - 1:
                    time.sleep(min(60.0, 5.0 * (attempt + 1)))
        raise RuntimeError(f"{type(last_exc).__name__}: {last_exc}") from last_exc

    # -- 状态清单 -----------------------------------------------------------------------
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
        status["interval"] = self.cfg.interval
        status["market"] = self.cfg.market
        status["updated_at"] = datetime.now(UTC).isoformat()
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.status_path)

    # -- 主流程 -------------------------------------------------------------------------
    def run(self) -> IngestSummary:
        cfg = self.cfg
        t0 = time.perf_counter()
        cfg.raw_root.mkdir(parents=True, exist_ok=True)
        if self._downloader_factory == self._default_downloader:
            self._kline_config = build_kline_config(cfg)  # 提前导入 kline_data，避免线程内竞争导入
        status = self._load_status()
        records = status["symbols"]
        metas = self._discover()
        write_universe_csv(cfg.raw_root / UNIVERSE_FILENAME, metas)

        n_downloaded = 0
        rows_total = 0
        skipped: dict[str, int] = {}
        failures: list[tuple[str, str]] = []
        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=_progress_console,
        )
        with progress, ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
            task = progress.add_task("ingest", total=len(metas))
            futures = {pool.submit(self._process_symbol, m, records.get(m.symbol)): m for m in metas}
            for done, fut in enumerate(as_completed(futures), 1):
                meta = futures[fut]
                try:
                    kind, record = fut.result()
                except Exception as e:  # _process_symbol 不应抛错；兜底以免中断整体
                    kind, record = "failed", {"ok": False, "status": "failed", "detail": str(e)[:500]}
                with self._lock:
                    records[meta.symbol] = {"symbol": meta.symbol, **record}
                    if kind == "ok":
                        n_downloaded += 1
                        rows_total += int(record.get("rows") or 0)
                    elif kind == "skipped":
                        key = str(record.get("status"))
                        skipped[key] = skipped.get(key, 0) + 1
                    else:
                        failures.append((meta.symbol, str(record.get("detail"))))
                    if done % 100 == 0:
                        self._save_status(status)
                progress.advance(task)
        self._save_status(status)
        summary = IngestSummary(
            n_discovered=len(metas),
            n_downloaded=n_downloaded,
            rows_downloaded=rows_total,
            skipped=skipped,
            failures=failures,
            elapsed_sec=time.perf_counter() - t0,
            raw_root=cfg.raw_root,
            status_path=self.status_path,
        )
        summary.print_report()
        return summary


def build_kline_config(cfg: IngestConfig) -> Any:
    """构造 kline_data 的 ``Config``（此处才惰性导入 kline_data）。"""
    try:
        from kline_data.config import Config
    except ImportError as e:  # pragma: no cover - 取决于安装环境
        raise ImportError("下载数据需要可选依赖 kline_data：请执行 `uv sync --extra ingest`") from e
    ccxt: dict[str, Any] = {"retry": {"timeout": cfg.timeout_sec}}
    if cfg.proxy:
        ccxt["proxy"] = {"http": cfg.proxy, "https": cfg.proxy}
    return Config(
        storage={"root_path": str(cfg.raw_root), "compression": "snappy"},
        ccxt=ccxt,
        system={"log_path": str(cfg.raw_root / "logs")},
    )


def run_ingest(cfg: dict, *, force: bool | None = None, max_workers: int | None = None) -> IngestSummary:
    """脚本入口：从项目配置构造 ``Ingestor`` 并执行。"""
    ingest_cfg = IngestConfig.from_config(cfg, force=force, max_workers=max_workers)
    return Ingestor(ingest_cfg).run()
