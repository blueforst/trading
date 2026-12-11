"""【支柱 B · 数据层】Binance 现货 1H 面板：候选现货发现、下载、按月分区面板与体检（docs/PHASE5_DUAL_PILLAR_SPEC.md 1.1）。

本模块只做数据接入与落盘，不含任何策略参数；期现套利引擎（:mod:`src.carry.backtester`）只读这里构建好的面板。

候选现货发现（快速且无幸存者偏差）
----------------------------------
1. 扫描永续面板 ``data/panel``，找出历史上**任意时刻** 30 天滚动日均成交额 ``adv_usd >= min_adv_usd``（2000 万 USDT）的全部永续
   合约。``adv_usd`` 直接复用裁判层 :func:`src.judge.universe.add_symbol_history` 的定义（最近 720 根 K 线成交额之和 / 30），
   所以候选集是之后 ``$50M`` / ``$100M`` 因果币池门槛的严格超集；
2. 每个永续 ``BASE/USDT:USDT`` 的候选现货：先同名 ``BASE/USDT``；``BASE`` 以 ``1000000`` / ``1000`` 开头时再追加去前缀的
   ``RAW_BASE/USDT``（如 ``1000PEPE/USDT:USDT`` → ``PEPE/USDT``）；
3. 与归档桶 ``data/spot/monthly/klines/`` 的现货目录取交集；没有现货的永续（只上了合约的币）自然落选。

永续—现货乘数 :func:`pair_multiplier`
-------------------------------------
``M`` = 一张永续合约对应的现货计价币数：同名配对 ``M = 1``；``1000X`` 永续对 ``X`` 现货 ``M = 1000``；``1000000X`` 对 ``M = 10^6``。
注意币安现货自己也有以 ``1000`` 命名的交易对（如 ``1000SATSUSDT``、``1000CATUSDT``），它们与同名永续是同一计价单位，按同名优先
取 ``M = 1``。名称只决定候选，是否真是同一标的由每月初的价格比校验（:mod:`src.carry.universe`）把关。

面板 Schema（列名与类型）
------------------------
===========================  ======================  ============================================
列名                         类型                     说明
===========================  ======================  ============================================
``timestamp``                ``Datetime(ms, UTC)``    1H K 线开盘时间（UTC 整点）
``spot_symbol``              ``Utf8``                 现货统一符号（如 ``BTC/USDT``）
``open/high/low/close``      ``Float64``              现货 1H OHLC
``volume``                   ``Float64``              基础资产成交量
``quote_volume``             ``Float64``              USDT 成交额
``count``                    ``Int64``                 成交笔数
``taker_buy_volume``         ``Float64``              主动买入成交量
``taker_buy_quote_volume``   ``Float64``              主动买入成交额
===========================  ======================  ============================================

落盘布局：``<spot_panel_dir>/YYYY/MM/data.parquet``（按月分区，文件内不含年月列），每个分区内按 ``(timestamp, spot_symbol)`` 升序。
缺线不补行；没有标记价格与资金费率列（现货没有这两项）。

合成市场 :func:`make_synthetic_markets`
---------------------------------------
离线生成「永续 + 现货」两份面板（列与真实面板一致），供 ``--smoke-test`` 与单元测试秒级运行：永续面板取
:func:`src.data.synthetic.make_synthetic_panel`，再 (1) 把其中一个合约改名为 ``1000`` 前缀合约（价格 ×1000、成交量 ÷1000，
成交额不变），用来覆盖乘数 ``M = 1000`` 的配对；(2) 给可配对合约的资金费率换成持续数日到两周的三状态体制（正 / 零 / 负），
让套利信号真的会开仓与平仓；(3) 现货价格 = 永续价格 / (1 + 基差)，基差是标准差约 0.1% 的 AR(1)。
"""
from __future__ import annotations

import math
import re
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from ..config import UTC, get_section, parse_utc, resolve_path
from ..data.panel_builder import PANEL_SCHEMA
from ..data.synthetic import BTC_SYMBOL, STABLE_SYMBOL, make_synthetic_panel

SPOT_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "spot_symbol": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "quote_volume": pl.Float64,
    "count": pl.Int64,
    "taker_buy_volume": pl.Float64,
    "taker_buy_quote_volume": pl.Float64,
}
SPOT_COLUMNS: list[str] = list(SPOT_SCHEMA)
PARTITION_FILE = "data.parquet"
SPOT_QUOTE = "USDT"
# 永续基础资产前缀 → 乘数（长的在前：1000000 先于 1000 匹配）
PREFIX_MULTIPLIERS: tuple[tuple[str, int], ...] = (("1000000", 1_000_000), ("1000", 1_000))
PAIR_SCHEMA: dict[str, pl.DataType] = {"perp_symbol": pl.String, "spot_symbol": pl.String, "multiplier": pl.Int64}
CandidateLister = Callable[[], list[str]]  # 列举归档桶里的全部现货目录名（如 BTCUSDT）
SymbolIngestor = Callable[[Sequence[str]], Any]  # 下载一组现货（统一符号 BASE/USDT），返回带 failures 属性的汇总


# --------------------------------------------------------------------------------------
# 符号与乘数
# --------------------------------------------------------------------------------------
def perp_base(perp_symbol: str) -> str:
    """永续 ``BTC/USDT:USDT`` → 基础资产 ``BTC``。"""
    return perp_symbol.split("/")[0]


def spot_base(spot_symbol: str) -> str:
    """现货 ``BTC/USDT`` → 基础资产 ``BTC``。"""
    return spot_symbol.split("/")[0]


def spot_to_vision(spot_symbol: str) -> str:
    """现货统一符号 ``BTC/USDT`` → 归档文件名符号 ``BTCUSDT``（与 kline_data 的 to_vision_symbol 一致）。"""
    return spot_symbol.split(":")[0].replace("/", "").upper()


def vision_to_spot(vision_symbol: str, quote_asset: str = SPOT_QUOTE) -> str | None:
    """归档文件名符号 ``BTCUSDT`` → 现货统一符号 ``BTC/USDT``；不是 ``<BASE><QUOTE>`` 命名的目录返回 None。"""
    base = vision_symbol[: -len(quote_asset)]
    if not vision_symbol.endswith(quote_asset) or not base or "_" in base:
        return None
    return f"{base}/{quote_asset}"


def candidate_spot_symbols(perp_symbol: str) -> list[str]:
    """某个永续的候选现货（统一符号，同名优先）：``BASE/USDT``，必要时追加去前缀的 ``RAW_BASE/USDT``。"""
    base = perp_base(perp_symbol)
    out = [f"{base}/{SPOT_QUOTE}"]
    for prefix, _ in PREFIX_MULTIPLIERS:
        if base.startswith(prefix) and len(base) > len(prefix):
            out.append(f"{base[len(prefix):]}/{SPOT_QUOTE}")
    return out


def pair_multiplier(perp_symbol: str, spot_symbol: str) -> int | None:
    """永续对现货的乘数 ``M``（1 张永续 = ``M`` 个现货计价币）：同名 1、``1000*`` 1000、``1000000*`` 10^6；对不上返回 None。"""
    base, raw = perp_base(perp_symbol), spot_base(spot_symbol)
    if raw == base:
        return 1
    for prefix, multiplier in PREFIX_MULTIPLIERS:
        if base == prefix + raw:
            return multiplier
    return None


def pair_candidates(perp_symbols: Sequence[str], spot_symbols: Sequence[str]) -> pl.DataFrame:
    """静态候选配对 ``(perp_symbol, spot_symbol, multiplier)``：两边都存在才保留，同名优先于去前缀。"""
    available = set(spot_symbols)
    rows = []
    for perp in sorted(set(perp_symbols)):
        spot = next((name for name in candidate_spot_symbols(perp) if name in available), None)
        if spot is not None:
            rows.append((perp, spot, pair_multiplier(perp, spot)))
    return pl.DataFrame(rows, schema=PAIR_SCHEMA, orient="row").sort("perp_symbol")


# --------------------------------------------------------------------------------------
# 候选发现
# --------------------------------------------------------------------------------------
def candidate_perps(panel: pl.DataFrame, *, min_adv_usd: float, adv_window_bars: int = 720) -> pl.DataFrame:
    """历史上任意时刻 30 天滚动日均成交额 ``>= min_adv_usd`` 的永续合约（口径复用裁判层 ``add_symbol_history``）。

    返回 ``(symbol, max_adv_usd, n_bars, first_ts, last_ts)``，按最大 ADV 降序。逐行量都是后视的，所以整段历史上算一次即可。
    """
    from ..judge.universe import UniverseParams, add_symbol_history  # 共享底座：裁判层的 adv_usd 定义

    history = panel.select("symbol", "timestamp", "close", "quote_volume").sort(["symbol", "timestamp"])
    marked = add_symbol_history(history, UniverseParams(adv_window_bars=adv_window_bars))
    return (
        marked.group_by("symbol", maintain_order=True)
        .agg(
            pl.col("adv_usd").max().alias("max_adv_usd"),
            pl.len().cast(pl.Int64).alias("n_bars"),
            pl.col("timestamp").min().alias("first_ts"),
            pl.col("timestamp").max().alias("last_ts"),
        )
        .filter(pl.col("max_adv_usd") >= min_adv_usd)
        .sort(["max_adv_usd", "symbol"], descending=[True, False])
    )


@dataclass(frozen=True)
class SpotCandidates:
    perps: pl.DataFrame  # 候选永续（candidate_perps 的输出）
    pairs: pl.DataFrame  # 候选配对（perp_symbol / spot_symbol / multiplier），只含归档里确有现货目录的
    n_perps_scanned: int  # 永续面板里的全部合约数
    n_archive_symbols: int  # 归档桶里的 USDT 现货目录数
    listing_ok: bool  # 归档目录列举是否成功（失败时 pairs 为空，调用方据此时决定是否继续）

    @property
    def spot_symbols(self) -> list[str]:
        return self.pairs["spot_symbol"].unique().sort().to_list()


def discover_candidates(
    panel: pl.DataFrame,
    *,
    min_adv_usd: float,
    adv_window_bars: int = 720,
    lister: CandidateLister | None = None,
    proxy: str | None = None,
    timeout: int = 60,
) -> SpotCandidates:
    """候选永续 → 候选现货符号，并与归档桶的现货目录取交集。

    ``lister`` 缺省列举 ``data.binance.vision`` 的现货月度 K 线目录（需要网络）；列举失败不抛错，返回 ``listing_ok=False``
    与空的 ``pairs``，调用方据此决定是否继续（不带 ``--ingest`` 时可以只用本地已下载的数据重建面板）。
    """
    perps = candidate_perps(panel, min_adv_usd=min_adv_usd, adv_window_bars=adv_window_bars)
    if lister is None:
        from ..data.ingest import list_vision_symbols  # 惰性：只有真正联网列举时才用到

        def lister() -> list[str]:
            return list_vision_symbols(market="spot", quote_asset=SPOT_QUOTE, proxy=proxy, timeout=timeout)

    archive: list[str] = []
    ok, error = True, ""
    try:
        archive = lister()
    except Exception as e:  # 网络失败：退化为只用本地数据
        ok, error = False, f"{type(e).__name__}: {e}"
    spots = [spot for spot in (vision_to_spot(name) for name in archive) if spot is not None]
    pairs = pair_candidates(perps["symbol"].to_list(), spots)
    if not ok:
        print(f"[warn] 归档目录列举失败（{error}），将只用本地已下载的现货数据", flush=True)
    return SpotCandidates(
        perps=perps, pairs=pairs, n_perps_scanned=int(panel["symbol"].n_unique()), n_archive_symbols=len(archive), listing_ok=ok
    )


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpotConfig:
    output_dir: Path  # 体检明细，不入库
    reports_dir: Path  # 体检汇总，随代码入库
    perp_panel_dir: Path
    spot_panel_dir: Path
    raw_root: Path  # kline_data 的 storage.root_path
    interval: str
    exchange: str
    start: datetime
    end: datetime  # 下载 / 构建终点（含）
    min_adv_usd: float
    adv_window_bars: int
    proxy: str | None
    timeout_sec: int
    max_workers: int
    force: bool
    fresh_hours: int


def load_spot_config(
    cfg: dict[str, Any], *, proxy: str | None = None, force: bool | None = None, max_workers: int | None = None
) -> SpotConfig:
    """把 ``configs/spot.yaml`` 解析成参数对象；``proxy`` / ``force`` / ``max_workers`` 是命令行覆盖值。"""
    from ..data.ingest import previous_month_end  # “上一个完整自然月的最后一小时”与永续面板同一约定

    run = get_section(cfg, "run", default={}) or {}
    data = get_section(cfg, "data", default={}) or {}
    ingest = get_section(data, "ingest", default={}) or {}
    start = parse_utc(data.get("start"))
    if start is None:
        raise ValueError("配置缺少 data.start")
    end = parse_utc(data.get("end"), default=previous_month_end(datetime.now(UTC)))
    if end <= start:
        raise ValueError("data.end 必须晚于 data.start")
    if int(data.get("adv_window_bars", 720)) < 1:
        raise ValueError("data.adv_window_bars 必须 >= 1")
    if float(data.get("min_adv_usd", 20_000_000)) <= 0:
        raise ValueError("data.min_adv_usd 必须 > 0")
    resolved_proxy = proxy if proxy is not None else ingest.get("proxy")
    return SpotConfig(
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports")),
        perp_panel_dir=resolve_path(data.get("perp_panel_dir", "data/panel")),
        spot_panel_dir=resolve_path(data.get("spot_panel_dir", "data/spot_panel")),
        raw_root=resolve_path(data.get("raw_root", "data/kline_spot")),
        interval=str(data.get("interval", "1h")),
        exchange=str(data.get("exchange", "binance")),
        start=start,
        end=end,
        min_adv_usd=float(data.get("min_adv_usd", 20_000_000)),
        adv_window_bars=int(data.get("adv_window_bars", 720)),
        proxy=resolved_proxy or None,
        timeout_sec=int(ingest.get("timeout_sec", 60)),
        max_workers=int(max_workers or ingest.get("max_workers", 8)),  # 缺省 8 并发：16 并发在本机实测会出现 SSL 失败
        force=bool(ingest.get("force", False) if force is None else force),
        fresh_hours=int(ingest.get("fresh_hours", 24)),
    )


def ingest_candidates(config: SpotConfig, spot_symbols: Sequence[str]) -> Any:
    """下载一组候选现货到 ``raw_root``（并发、断点续传、按归档月份裁剪区间，全部复用 :mod:`src.data.ingest` 的 ``Ingestor``）。

    这里只把 ``market`` 换成 ``spot``、关掉标记价格与资金费率；下载 / 解析 / 落盘仍由 ``kline_data`` 的 ``BinanceVisionDownloader`` 完成。
    """
    from ..data.ingest import IngestConfig, Ingestor

    ingest_cfg = IngestConfig(
        raw_root=config.raw_root, start=config.start, end=config.end, interval=config.interval, market="spot",
        exchange=config.exchange, quote_asset=SPOT_QUOTE, symbols=tuple(spot_symbols), include_mark_price=False,
        include_funding_rate=False, proxy=config.proxy, timeout_sec=config.timeout_sec, max_workers=config.max_workers,
        force=config.force, trim_by_archive=True, fresh_hours=config.fresh_hours,
    )
    return Ingestor(ingest_cfg).run()


# --------------------------------------------------------------------------------------
# 读取与构建
# --------------------------------------------------------------------------------------
def raw_spot_glob(raw_root: str | Path, exchange: str = "binance", interval: str = "1h") -> str:
    """kline_data 的现货单币按月分区路径：``<root>/raw/<exchange>/<SPOT>/<interval>/<YYYY>/<MM>/data.parquet``。"""
    return f"{Path(raw_root).resolve().as_posix()}/raw/{exchange}/*/{interval}/*/*/{PARTITION_FILE}"


def spot_partition_glob(panel_dir: str | Path) -> str:
    return f"{Path(panel_dir).resolve().as_posix()}/*/*/{PARTITION_FILE}"


def cast_to_spot_schema(df: pl.DataFrame) -> pl.DataFrame:
    """统一成现货面板 Schema：缺列补 null，不带时区的时间按 UTC 处理。不做去重与排序。"""
    if "timestamp" not in df.columns:
        raise ValueError("现货表缺少 timestamp 列")
    if "spot_symbol" not in df.columns:
        raise ValueError("现货表缺少 spot_symbol 列")
    exprs: list[pl.Expr] = []
    for col, dtype in SPOT_SCHEMA.items():
        if col == "timestamp":
            ts = pl.col("timestamp")
            if df.schema["timestamp"].time_zone is None:  # kline_data / DuckDB 读出的是不带时区的 UTC
                ts = ts.dt.replace_time_zone("UTC")
            exprs.append(ts.cast(dtype))
        elif col in df.columns:
            exprs.append(pl.col(col).cast(dtype, strict=False))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(col))
    return df.select(exprs)


def finalize_spot(df: pl.DataFrame, start: datetime | None = None, end: datetime | None = None) -> pl.DataFrame:
    """裁剪区间，按 (spot_symbol, timestamp) 去重（保留最后一条），按 (timestamp, spot_symbol) 排序。"""
    out = cast_to_spot_schema(df)
    if start is not None:
        out = out.filter(pl.col("timestamp") >= start)
    if end is not None:
        out = out.filter(pl.col("timestamp") <= end)
    return (
        out.filter(pl.col("spot_symbol").is_not_null())
        .unique(subset=["spot_symbol", "timestamp"], keep="last", maintain_order=True)
        .sort(["timestamp", "spot_symbol"])
    )


def _ts_literal(ts: datetime) -> str:
    return ts.astimezone(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def _connect() -> Any:
    """DuckDB 连接：会话时区固定为 UTC（带 UTC 标记的 TIMESTAMP 在本机时区下会偏移）。"""
    import duckdb

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def load_raw_spot(raw_root: str | Path, exchange: str = "binance", interval: str = "1h") -> pl.DataFrame:
    """用 DuckDB 读取全部现货单币按月 Parquet，从目录名推导现货统一符号；永续目录（带下划线，如 ``BTCUSDT_USDT``）会被忽略。"""
    root = Path(raw_root).resolve()
    if not any(root.glob(f"raw/{exchange}/*/{interval}/*/*/{PARTITION_FILE}")):
        raise FileNotFoundError(
            f"未找到现货单币 Parquet：{raw_spot_glob(root, exchange, interval)}（请先执行 scripts/build_spot.py --ingest 下载数据）"
        )
    symbol_pattern = r"[/\\]([^/\\]+)[/\\]" + re.escape(interval) + r"[/\\][0-9]{4}[/\\][0-9]{2}[/\\]data\.parquet$"
    sql = (
        "select * exclude (filename), "
        f"regexp_extract(filename, '{symbol_pattern}', 1) as symbol_id "
        f"from read_parquet('{raw_spot_glob(root, exchange, interval)}', filename = true, union_by_name = true)"
    )
    con = _connect()
    try:
        df: pl.DataFrame = pl.from_arrow(con.sql(sql).arrow())  # type: ignore[assignment]
    finally:
        con.close()
    names = [str(sid) for sid in df.get_column("symbol_id").unique().to_list()]
    mapping = {sid: vision_to_spot(sid) for sid in names}
    df = df.with_columns(pl.col("symbol_id").replace_strict(mapping, default=None, return_dtype=pl.String).alias("spot_symbol"))
    return cast_to_spot_schema(df.drop("symbol_id")).filter(pl.col("spot_symbol").is_not_null())


def read_spot_panel(
    panel_dir: str | Path, *, start: datetime | None = None, end: datetime | None = None, columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """读取按月分区现货面板（DuckDB，按 timestamp 裁剪），返回按 (timestamp, spot_symbol) 排序的宽表。"""
    panel_dir = Path(panel_dir).resolve()
    if not any(panel_dir.glob(f"*/*/{PARTITION_FILE}")):
        raise FileNotFoundError(f"未找到现货面板分区：{spot_partition_glob(panel_dir)}（请先执行 scripts/build_spot.py）")
    cols = list(columns) if columns else SPOT_COLUMNS
    where = []
    if start is not None:
        where.append(f"timestamp >= TIMESTAMP '{_ts_literal(start)}'")
    if end is not None:
        where.append(f"timestamp <= TIMESTAMP '{_ts_literal(end)}'")
    sql = f"select {', '.join(cols)} from read_parquet('{spot_partition_glob(panel_dir)}', union_by_name = true)"
    if where:
        sql += " where " + " and ".join(where)
    con = _connect()
    try:
        df: pl.DataFrame = pl.from_arrow(con.sql(sql).arrow())  # type: ignore[assignment]
    finally:
        con.close()
    # 只投影请求的列（不补齐 Schema 其余列），但统一成 Schema 的类型：DuckDB 读出的 TIMESTAMP 是微秒，面板 Schema 是毫秒，
    # 与永续面板（src/data/panel_builder.py）保持同一精度，两个面板才能按 timestamp 对齐
    return df.select([pl.col(name).cast(SPOT_SCHEMA[name]) for name in df.columns]).sort(["timestamp", "spot_symbol"])


@dataclass(frozen=True)
class SpotBuildReport:
    panel_dir: Path
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_partitions: int
    duplicates_removed: int
    elapsed_sec: float


def spot_partition_path(panel_dir: Path, year: int, month: int) -> Path:
    return panel_dir / f"{year:04d}" / f"{month:02d}" / PARTITION_FILE


def _write_atomic(df: pl.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression=compression, statistics=True)
    tmp.replace(path)


def build_spot_panel(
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
    raw: pl.DataFrame | None = None,
) -> SpotBuildReport | tuple[SpotBuildReport, pl.DataFrame]:
    """把现货单币按月 Parquet 拼成按 (year, month) 分区的现货面板。

    * 去重：同一 (spot_symbol, timestamp) 保留最后一条；
    * ``prune=True`` 时删除本次构建未覆盖的旧分区，保证面板与本次构建一致；
    * ``raw`` 给出时不再读盘（测试 / 冒烟用），直接由这份单币宽表构建。
    """
    t0 = time.perf_counter()
    panel_dir = Path(panel_dir).resolve()
    raw_frame = raw if raw is not None else load_raw_spot(raw_root, exchange=exchange, interval=interval)
    df = finalize_spot(raw_frame, start=start, end=end)
    duplicates = raw_frame.height - raw_frame.select(pl.struct("spot_symbol", "timestamp").n_unique()).item()
    df = df.with_columns(_year=pl.col("timestamp").dt.year(), _month=pl.col("timestamp").dt.month())
    written: set[Path] = set()
    for key, part in df.partition_by(["_year", "_month"], as_dict=True).items():  # type: ignore[union-attr]
        out = spot_partition_path(panel_dir, int(key[0]), int(key[1]))  # type: ignore[index]
        _write_atomic(part.drop("_year", "_month"), out, compression)
        written.add(out.parent)
    if prune and panel_dir.exists():
        for year_dir in sorted(panel_dir.iterdir()):
            if not (year_dir.is_dir() and year_dir.name.isdigit()):
                continue
            for month_dir in sorted(year_dir.iterdir()):
                if month_dir.is_dir() and month_dir not in written:
                    shutil.rmtree(month_dir, ignore_errors=True)
            if not any(year_dir.iterdir()):
                year_dir.rmdir()
    first_ts, last_ts = (df["timestamp"].min(), df["timestamp"].max()) if df.height else (None, None)
    report = SpotBuildReport(
        panel_dir=panel_dir, n_rows=df.height, n_symbols=df["spot_symbol"].n_unique(), first_ts=first_ts, last_ts=last_ts,
        n_partitions=len(written), duplicates_removed=int(duplicates), elapsed_sec=time.perf_counter() - t0,
    )
    if return_frame:
        return report, df.drop("_year", "_month")
    return report


# --------------------------------------------------------------------------------------
# 体检
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpotHealth:
    n_rows: int
    n_symbols: int
    first_ts: datetime | None
    last_ts: datetime | None
    n_duplicate_keys: int
    n_invalid_price_rows: int  # open / high / low / close 缺失或 <= 0 的行
    n_zero_volume_rows: int  # 价格有效但成交额为 0 / 缺失的行（停摆小时、下架后的僵尸 K 线）
    grid_hours: int  # Σ 各现货对首末 K 线之间的小时格数
    missing_rate: float  # 1 - 行数 / 小时格数
    n_symbols_missing_gt_5pct: int
    n_candidate_perps: int  # 满足 ADV 门槛的候选永续数
    n_perps_with_spot: int  # 其中有现货可配对的
    multiplier_pairs: list[dict[str, Any]]  # M != 1 的配对（1000* / 1000000* 永续 → 去前缀现货）
    per_symbol: pl.DataFrame
    monthly: pl.DataFrame


def spot_health(
    df: pl.DataFrame, *, missing_warn: float = 0.05, candidates: SpotCandidates | None = None
) -> SpotHealth:
    """基础数据体检：现货对数、时间跨度、缺线率与按现货对 / 按月的明细，外加候选发现与乘数配对的概况。"""
    ts = pl.col("timestamp")
    price_ok = ((pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0)).fill_null(False)
    active = price_ok & (pl.col("quote_volume") > 0).fill_null(False)
    per_symbol = (
        df.group_by("spot_symbol")
        .agg(
            pl.len().alias("rows"),
            ts.min().alias("first_ts"),
            ts.max().alias("last_ts"),
            ((ts.max() - ts.min()).dt.total_hours() + 1).alias("span_hours"),
            (~price_ok).sum().cast(pl.Int64).alias("invalid_price_rows"),
            (price_ok & ~active).sum().cast(pl.Int64).alias("zero_volume_rows"),
        )
        .with_columns(missing_rate=1.0 - pl.col("rows") / pl.col("span_hours"))
        .sort("spot_symbol")
    )
    monthly = (
        df.group_by(ts.dt.year().alias("year"), ts.dt.month().alias("month"))
        .agg(pl.len().cast(pl.Int64).alias("rows"), pl.col("spot_symbol").n_unique().cast(pl.Int64).alias("symbols"),
             active.sum().cast(pl.Int64).alias("active_rows"))
        .sort(["year", "month"])
    )
    grid_hours = int(per_symbol["span_hours"].sum()) if per_symbol.height else 0
    pairs = candidates.pairs if candidates is not None else pl.DataFrame(schema=PAIR_SCHEMA)
    return SpotHealth(
        n_rows=df.height,
        n_symbols=per_symbol.height,
        first_ts=df.select(ts.min()).item() if df.height else None,
        last_ts=df.select(ts.max()).item() if df.height else None,
        n_duplicate_keys=df.height - df.select(pl.struct("spot_symbol", "timestamp").n_unique()).item(),
        n_invalid_price_rows=int(df.select((~price_ok).sum()).item()),
        n_zero_volume_rows=int(df.select((price_ok & ~active).sum()).item()),
        grid_hours=grid_hours,
        missing_rate=1.0 - df.height / float(grid_hours) if df.height else 0.0,
        n_symbols_missing_gt_5pct=int((per_symbol["missing_rate"] > missing_warn).sum()),
        n_candidate_perps=candidates.perps.height if candidates is not None else 0,
        n_perps_with_spot=int(pairs.height),
        multiplier_pairs=[
            {"perp_symbol": row["perp_symbol"], "spot_symbol": row["spot_symbol"], "multiplier": int(row["multiplier"])}
            for row in pairs.filter(pl.col("multiplier") != 1).sort("perp_symbol").iter_rows(named=True)
        ],
        per_symbol=per_symbol,
        monthly=monthly,
    )


def spot_health_summary(health: SpotHealth) -> dict[str, Any]:
    """体检结论（不含逐现货对明细），可直接 JSON 序列化。"""
    out = asdict(health)
    out.pop("per_symbol")
    monthly = out.pop("monthly")
    for key in ("first_ts", "last_ts"):
        if out[key] is not None:
            out[key] = out[key].isoformat()
    out["monthly"] = monthly.to_dicts()
    return out


def _fmt_cell(value: object) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def multiplier_frame(health: SpotHealth) -> pl.DataFrame:
    """乘数不为 1 的配对表（1000* / 1000000* 永续 → 去前缀现货）。"""
    rows = [(row["perp_symbol"], row["spot_symbol"], row["multiplier"]) for row in health.multiplier_pairs]
    return pl.DataFrame(rows, schema=PAIR_SCHEMA, orient="row")


def spot_health_markdown(health: SpotHealth, *, top: int = 15) -> str:
    lines = ["# 现货 1H 面板数据体检报告", "", "| metric | value |", "| :--- | ---: |"]
    for key, value in spot_health_summary(health).items():
        if key == "monthly":
            continue
        if isinstance(value, list):
            lines.append(f"| {key} | {len(value)} 项，见下表 |")
        else:
            lines.append(f"| {key} | {value:.6f} |" if isinstance(value, float) else f"| {key} | {value} |")
    multipliers = multiplier_frame(health)
    worst = health.per_symbol.sort("missing_rate", descending=True).select(
        "spot_symbol", "rows", "first_ts", "last_ts", "span_hours", "missing_rate", "zero_volume_rows"
    ).head(top)
    for title, frame in (("乘数配对（1000* / 1000000* 永续 → 去前缀现货）", multipliers), (f"缺线率最高的 {top} 个现货对", worst),
                         ("按月覆盖", health.monthly)):
        lines += ["", f"## {title}", "", "| " + " | ".join(frame.columns) + " |", "|" + " ---: |" * frame.width]
        for row in frame.iter_rows():
            lines.append("| " + " | ".join(_fmt_cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def health_tables(health: SpotHealth, *, top: int = 15) -> list[Any]:
    """终端用的 rich 表格：体检结论、缺线率最高的现货对、按月覆盖。"""
    from rich.table import Table

    summary = Table(title="Spot panel health", box=None)
    summary.add_column("metric")
    summary.add_column("value", justify="right")
    for key, value in spot_health_summary(health).items():
        if key == "monthly":
            continue
        summary.add_row(key, f"{len(value)} 项" if isinstance(value, list) else f"{value:.6f}" if isinstance(value, float) else str(value))
    out = [summary]
    for title, frame in (
        (f"Spot symbols with highest missing-bar rate (top {top})",
         health.per_symbol.sort("missing_rate", descending=True).select(
             "spot_symbol", "rows", "first_ts", "last_ts", "span_hours", "missing_rate", "zero_volume_rows"
         ).head(top)),
        ("Monthly coverage", health.monthly),
    ):
        table = Table(title=title, box=None)
        for col in frame.columns:
            table.add_column(col, justify="right")
        for row in frame.iter_rows():
            table.add_row(*[_fmt_cell(v) for v in row])
        out.append(table)
    return out


# --------------------------------------------------------------------------------------
# 端到端：发现 → 下载 → 构建 → 体检
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SpotRun:
    report: SpotBuildReport
    health: SpotHealth
    candidates: SpotCandidates
    ingest: Any  # 下载汇总（IngestSummary）；没有下载时为 None


def run_build_spot(
    config: SpotConfig,
    *,
    ingest: bool = False,
    perp_panel: pl.DataFrame | None = None,
    lister: CandidateLister | None = None,
    ingester: SymbolIngestor | None = None,
    console: Any = None,
) -> SpotRun:
    """发现候选现货 → （可选）下载 → 构建现货面板 → 体检。

    ``perp_panel`` / ``lister`` / ``ingester`` 供测试注入（缺省读永续面板、联网列举归档目录、调用 ``kline_data`` 下载）。
    现货面板的终点不超过永续面板的最后一根 K 线，保证两份面板同窗。
    """
    from rich.console import Console

    from ..data.panel_builder import read_panel

    con = console or Console()
    if perp_panel is None:
        con.print("[1/4] 读取永续面板（只用来发现候选现货）...")
        perp_panel = read_panel(config.perp_panel_dir, start=config.start, end=config.end,
                                columns=["symbol", "timestamp", "close", "quote_volume"])
    perp_last = perp_panel["timestamp"].max()
    candidates = discover_candidates(
        perp_panel, min_adv_usd=config.min_adv_usd, adv_window_bars=config.adv_window_bars, lister=lister,
        proxy=config.proxy, timeout=config.timeout_sec,
    )
    con.print(
        f"[1/4] 候选发现：永续面板 {candidates.n_perps_scanned} 个合约，历史上任意时刻 30 天日均成交额 ≥ "
        f"{config.min_adv_usd / 1e6:.0f}M 的 {candidates.perps.height} 个；归档桶 USDT 现货目录 {candidates.n_archive_symbols} 个，"
        f"其中 {candidates.pairs.height} 个永续有现货可配对（{candidates.perps.height - candidates.pairs.height} 个只有合约、没有现货），"
        f"去重后待下载现货 {len(candidates.spot_symbols)} 个"
    )
    download = None
    if ingest:
        if not candidates.listing_ok:
            raise RuntimeError("归档目录列举失败，无法确定要下载的现货清单（检查网络 / --proxy 后重试）")
        if not candidates.pairs.height:
            raise RuntimeError("没有任何候选永续能配到现货，无可下载")
        con.print(f"[2/4] 下载 {len(candidates.spot_symbols)} 个现货的 {config.interval} 归档到 {config.raw_root} ...")
        download = (ingester or (lambda symbols: ingest_candidates(config, symbols)))(candidates.spot_symbols)
        con.print(f"      下载完成：{getattr(download, 'n_downloaded', '-')} 个有数据，{len(getattr(download, 'failures', ()) or ())} 个失败")
    else:
        con.print("[2/4] 跳过下载（只用本地已有数据；加 --ingest 先拉取 / 增量更新）")
    end = min(config.end, perp_last) if perp_last is not None else config.end
    con.print(f"[3/4] 构建现货面板 {config.spot_panel_dir}（{config.start:%Y-%m-%d} ~ {end:%Y-%m-%d %H:%M} UTC）...")
    report, frame = build_spot_panel(
        config.raw_root, config.spot_panel_dir, exchange=config.exchange, interval=config.interval, start=config.start, end=end,
        return_frame=True,
    )
    con.print(f"      {report.n_rows:,} 行，{report.n_symbols} 个现货对，{report.n_partitions} 个月分区，去重 {report.duplicates_removed} 行")
    health = spot_health(frame, candidates=candidates)
    con.print("[4/4] 体检完成")
    for item in health_tables(health):
        con.print(item)
    return SpotRun(report=report, health=health, candidates=candidates, ingest=download)


def save_spot_health(config: SpotConfig, health: SpotHealth, *, report_dir: Path | None = None, tracked: bool = True) -> Path:
    """体检明细（含逐现货对 / 按月 CSV）写入 ``outputs/spot_health/``；汇总 ``spot_health.json`` / ``.md`` 另存到
    ``reports/health/spot_health/``（随代码入库）。返回明细目录。"""
    import json

    out_dir = report_dir or (config.output_dir / "spot_health")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(spot_health_summary(health), ensure_ascii=False, indent=2)
    markdown = spot_health_markdown(health)
    (out_dir / "spot_health.json").write_text(summary, encoding="utf-8")
    (out_dir / "spot_health.md").write_text(markdown, encoding="utf-8")
    health.per_symbol.write_csv(out_dir / "spot_health_by_symbol.csv")
    health.monthly.write_csv(out_dir / "spot_health_monthly.csv")
    if tracked:  # 默认位置时，体检汇总另存到入库目录（AGENTS.md 第 4、5 节）；自定义位置时不越界写文件
        tracked_dir = config.reports_dir / "health" / "spot_health"
        tracked_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_dir / "spot_health.json", tracked_dir / "spot_health.json")
        shutil.copyfile(out_dir / "spot_health.md", tracked_dir / "spot_health.md")
    return out_dir


def smoke_spot(config: SpotConfig, *, console: Any = None, run_id: str = "spot_smoke") -> SpotRun:
    """``--smoke-test``：离线合成现货面板走一遍「构建 → 体检」，只写 ``outputs/spot_smoke/``，不联网、不写 ``reports/``。"""
    from rich.console import Console

    con = console or Console()
    perp, spot = make_synthetic_markets()
    base = config.output_dir / run_id
    report, frame = build_spot_panel(config.raw_root, base / "spot_panel", raw=spot, return_frame=True)
    candidates = discover_candidates(
        perp, min_adv_usd=20_000_000, adv_window_bars=720,
        lister=lambda: [spot_to_vision(name) for name in spot["spot_symbol"].unique().to_list()],
    )
    health = spot_health(frame, candidates=candidates)
    con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下体检数字没有实际意义。[/yellow]")
    con.print(f"合成永续 {perp['symbol'].n_unique()} 个合约、现货 {frame['spot_symbol'].n_unique()} 个，面板写入 {report.panel_dir}")
    for item in health_tables(health):
        con.print(item)
    save_spot_health(config, health, report_dir=base, tracked=False)
    con.print(f"体检报告已写入 {base}（不入库）")
    return SpotRun(report=report, health=health, candidates=candidates, ingest=None)


# --------------------------------------------------------------------------------------
# 合成市场（冒烟与单元测试）
# --------------------------------------------------------------------------------------
SMOKE_HOURS = 24 * 338  # 200 天预热（覆盖 180 天上市门槛）+ 138 天样本外，与阶段四冒烟的样本外长度相同
SMOKE_WARMUP_DAYS = 200


def _regime_path(rng: np.random.Generator, n_steps: int, p_stay: float) -> np.ndarray:
    """三状态（-1 / 0 / +1）马尔可夫体制：每步以 ``p_stay`` 保持原状态，否则等概率切到另外两个之一。"""
    states = np.empty(n_steps, dtype=float)
    current = float(rng.choice([-1.0, 0.0, 1.0]))
    for i in range(n_steps):
        if rng.random() >= p_stay:
            current = float(rng.choice([s for s in (-1.0, 0.0, 1.0) if s != current]))
        states[i] = current
    return states


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """平稳 AR(1) 路径 ``b_h = phi * b_{h-1} + eps``（``eps ~ N(0, sigma)``），初值取平稳分布。"""
    shock = rng.normal(0.0, sigma, size=n)
    out = np.empty(n)
    out[0] = shock[0] / math.sqrt(1.0 - phi * phi)
    for h in range(1, n):
        out[h] = phi * out[h - 1] + shock[h]
    return out


def make_synthetic_markets(
    *,
    n_symbols: int = 40,
    n_hours: int = SMOKE_HOURS,
    seed: int = 7,
    n_pairs: int = 24,
    with_multiplier: bool = True,
    funding_scale: float = 0.0003,
    basis_sigma: float = 0.0005,
    regime_stay: float = 0.97,
    start: datetime = datetime(2024, 1, 1, tzinfo=UTC),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """合成「永续 + 现货」双市场，返回 ``(永续面板, 现货面板)``（列与类型与真实面板一致；见模块文档）。

    ``funding_scale`` 是正体制下每 8 小时的资金费率（0.0003 → 年化约 33%，远高于 15% 的开仓线），负体制取 ``-2/3`` 倍；
    ``regime_stay`` 是体制的每步保持概率（0.97 → 平均持续约 11 天）。现货与永续逐根 K 线一一对应（含缺线），所以
    ``pair_candidates`` 能把每个可配对合约配上，改名的那个合约走 ``M = 1000``。
    """
    perp = make_synthetic_panel(n_symbols=n_symbols, n_hours=n_hours, seed=seed, start=start)
    rng = np.random.default_rng(seed + 1)
    symbols = perp["symbol"].unique().sort().to_list()
    pair_perps = [s for s in symbols if s not in (BTC_SYMBOL, STABLE_SYMBOL)][:n_pairs]
    scaled = pair_perps[1] if (with_multiplier and len(pair_perps) > 1) else None  # 改名为 1000 前缀合约的那一个
    basis = _ar1(rng, n_hours, 0.9, basis_sigma)
    perp_parts: list[pl.DataFrame] = []
    spot_parts: list[pl.DataFrame] = []
    untouched = perp.filter(~pl.col("symbol").is_in(pair_perps))
    for symbol in pair_perps:
        part = perp.filter(pl.col("symbol") == symbol).sort("timestamp")
        hour = (
            part.select((pl.col("timestamp") - pl.lit(start)).dt.total_hours().cast(pl.Int64))["timestamp"].to_numpy().astype(np.int64)
        )  # 各行相对面板起点的小时序号
        # (1) 资金费率换成三状态体制：只在 8H 结算小时改写，其余小时（含原面板 4H 结算合约的错位结算）保持不变
        regime = _regime_path(rng, n_hours // 8 + 2, regime_stay)[hour // 8]
        settle = ((start.hour + hour) % 8 == 0) & (regime != 0.0)
        funding = part["funding_rate"].to_numpy().copy()
        funding[settle] = (
            np.where(regime[settle] > 0, funding_scale, -2.0 * funding_scale / 3.0)
            + rng.normal(0.0, funding_scale / 6.0, size=int(settle.sum()))
        )
        part = part.with_columns(pl.Series("funding_rate", funding, dtype=pl.Float64))
        # (2) 现货 = 永续 / (1 + 基差)；成交额独立扰动，主动买入占比随机
        prices = part.select("open", "high", "low", "close").to_numpy() / (1.0 + basis[hour])[:, None]
        quote = part["quote_volume"].to_numpy() * np.exp(rng.normal(0.0, 0.5, size=part.height))
        taker_share = np.clip(rng.normal(0.5, 0.1, size=part.height), 0.05, 0.95)
        base = perp_base(symbol)
        if symbol == scaled:  # 永续改名为 1000BASE：价格 ×1000、成交量 ÷1000（成交额不变）；现货仍是 BASE/USDT → M = 1000
            part = part.with_columns(
                pl.lit(f"1000{base}/USDT:USDT").alias("symbol"),
                *[(pl.col(name) * 1000.0).alias(name) for name in ("open", "high", "low", "close", "mark_close")],
                (pl.col("volume") / 1000.0).alias("volume"),
                (pl.col("taker_buy_volume") / 1000.0).alias("taker_buy_volume"),
            )
        volume = quote / prices[:, 3]
        spot_parts.append(
            pl.DataFrame(
                {
                    "timestamp": part["timestamp"],
                    "spot_symbol": pl.Series([f"{base}/USDT"] * part.height, dtype=pl.String),
                    **{name: pl.Series(prices[:, j], dtype=pl.Float64) for j, name in enumerate(("open", "high", "low", "close"))},
                    "volume": pl.Series(volume, dtype=pl.Float64),
                    "quote_volume": pl.Series(quote, dtype=pl.Float64),
                    "count": part["count"].cast(pl.Int64),
                    "taker_buy_volume": pl.Series(volume * taker_share, dtype=pl.Float64),
                    "taker_buy_quote_volume": pl.Series(quote * taker_share, dtype=pl.Float64),
                }
            )
        )
        perp_parts.append(part)
    perp_out = pl.concat([untouched, *perp_parts]).select([pl.col(name).cast(dtype) for name, dtype in PANEL_SCHEMA.items()])
    spot_out = pl.concat(spot_parts).select([pl.col(name).cast(dtype) for name, dtype in SPOT_SCHEMA.items()])
    return perp_out.sort(["timestamp", "symbol"]), spot_out.sort(["timestamp", "spot_symbol"])


__all__ = [
    "PAIR_SCHEMA", "PREFIX_MULTIPLIERS", "SPOT_COLUMNS", "SPOT_SCHEMA", "SMOKE_HOURS", "SMOKE_WARMUP_DAYS", "CandidateLister",
    "SpotBuildReport", "SpotCandidates", "SpotConfig", "SpotHealth", "SpotRun", "SymbolIngestor", "build_spot_panel", "candidate_perps",
    "candidate_spot_symbols", "cast_to_spot_schema", "discover_candidates", "finalize_spot", "health_tables", "ingest_candidates",
    "load_raw_spot", "load_spot_config", "make_synthetic_markets", "multiplier_frame", "pair_candidates", "pair_multiplier", "perp_base",
    "read_spot_panel", "run_build_spot", "save_spot_health", "smoke_spot", "spot_base", "spot_health", "spot_health_markdown",
    "spot_health_summary", "spot_partition_glob", "spot_partition_path", "spot_to_vision", "vision_to_spot",
]
