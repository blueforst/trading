"""标的注册表与归档清单：先列举归档桶，确定每个数据集「实际存在哪些归档」，再按清单下载。

* 全市场 USDT 永续（含已下架）：归档桶 ``futures/um/monthly/klines/`` 下凡留有月度 K 线、命名是 ``<BASE>USDT`` 的目录
  ∪ ``fapi/v1/exchangeInfo`` 里的在架合约；按 exchangeInfo 剔除 ``TRADIFI_PERPETUAL``（股票 / 黄金代币化永续）与交割合约。
  已彻底下架、exchangeInfo 里已查不到的合约标 ``ARCHIVED``——它们只有归档桶才记得，这正是防幸存者偏差的关键。
* 对应现货：现货 ``<BASE>USDT`` 里 BASE 与某个永续基础资产相同的交易对（永续的 ``1000`` / ``1000000`` 前缀是面值乘数：
  ``1000PEPE`` 永续对应 ``PEPEUSDT`` 现货，1 个永续基础单位 = 1000 个现货单位）。
* ``rank`` 是下载优先级：BTC / ETH 最先，其余按留有月度 K 线的月数降序（活得久的先下），同月数按名称；现货紧随其永续。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Callable

import polars as pl

from ..data.ingest import from_vision_symbol
from .config import DataExtConfig
from .http import HttpClient
from .util import write_json_atomic, write_parquet_atomic
from .vision import DATASETS, SOURCE, ArchiveRef, list_archives, list_symbol_dirs

UTC = timezone.utc
EXCHANGE_INFO_URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"
SPOT_EXCHANGE_INFO_URL = "https://api.binance.com/api/v3/exchangeInfo?permissions=SPOT"
REST_SOURCE = "fapi"
MANIFEST_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.String, "symbol": pl.String, "period": pl.String, "key": pl.String, "size": pl.Int64,
    "last_modified": pl.String, "has_checksum": pl.Boolean, "etag_md5": pl.String,
}
REGISTRY_SCHEMA: dict[str, pl.DataType] = {
    "vision_symbol": pl.String, "symbol": pl.String, "market": pl.String, "base_asset": pl.String, "quote_asset": pl.String,
    "contract_type": pl.String, "exchange_status": pl.String, "is_trading": pl.Boolean, "onboard_date": pl.Date,
    "underlying_type": pl.String, "n_kline_months": pl.Int64, "first_kline_period": pl.String, "last_kline_period": pl.String,
    "rank": pl.Float64, "spot_symbol": pl.String, "spot_multiplier": pl.Int64, "perp_symbols": pl.List(pl.String),
}
TOP_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")


@dataclass(frozen=True)
class Universe:
    registry: pl.DataFrame  # 永续 + 现货注册表（:data:`REGISTRY_SCHEMA`）
    manifests: dict[str, pl.DataFrame]  # dataset → 归档清单（:data:`MANIFEST_SCHEMA`，按 symbol, period 升序）
    notes: dict[str, Any]  # 发现过程的计数（各数据集跳过了多少非目标标的等）


def strip_multiplier(base: str) -> tuple[str, int]:
    """永续基础资产去掉 ``1000`` / ``1000000`` 面值前缀：``1000PEPE`` → ``("PEPE", 1000)``；没有前缀返回原名与 1。"""
    for prefix in ("1000000", "1000"):
        if base.startswith(prefix) and len(base) > len(prefix):
            return base[len(prefix):], int(prefix)
    return base, 1


def _ms_to_date(value: Any) -> date | None:
    """毫秒纪元 → UTC 日期；缺失或非正数时为 ``None``（已下架且 exchangeInfo 里查不到的合约没有上线日期）。"""
    return datetime.fromtimestamp(int(value) / 1000, tz=UTC).date() if isinstance(value, (int, float)) and value > 0 else None


def fetch_exchange_info(client: HttpClient) -> dict[str, dict[str, Any]]:
    """合约 REST ``exchangeInfo``：symbol → 条目（含 ``contractType`` / ``status`` / ``onboardDate``）。"""
    return {item["symbol"]: item for item in client.get_json(EXCHANGE_INFO_URL, source=REST_SOURCE).get("symbols", [])}


def fetch_spot_exchange_info(client: HttpClient) -> dict[str, dict[str, Any]]:
    """现货 REST ``exchangeInfo``（``status`` 为 BREAK / HALT 等或整对消失 = 已下架或停牌）。"""
    return {item["symbol"]: item for item in client.get_json(SPOT_EXCHANGE_INFO_URL, source=REST_SOURCE).get("symbols", [])}


def match_spot(base: str, spot_names: set[str], quote: str = "USDT") -> tuple[str | None, int]:
    """永续基础资产对应的现货交易对与面值乘数（先按原名，再按去前缀的名字；都没有返回 ``(None, 0)``）。"""
    for candidate, multiplier in ((base, 1), strip_multiplier(base)):
        if f"{candidate}{quote}" in spot_names:
            return f"{candidate}{quote}", multiplier
    return None, 0


def _perp_rows(
    um_dirs: list[str], spot_names: set[str], exchange_info: dict[str, dict[str, Any]], quote: str, skipped: dict[str, Any],
) -> list[dict[str, Any]]:
    """永续注册行；同时累计被跳过的目录数（非 ``<BASE>USDT`` 命名、非 ASCII、非标准永续类型）。"""
    rows: list[dict[str, Any]] = []
    for name in sorted(um_dirs):
        symbol = from_vision_symbol(name, quote)
        if symbol is None:
            skipped["um_non_perp_name"] += 1
            continue
        if not name.isascii():  # 非 ASCII 合约名无法安全拼进 URL（与共享底座 ingest 的处理一致）
            skipped["um_non_ascii"] += 1
            continue
        info = exchange_info.get(name)
        contract_type = (info or {}).get("contractType")
        if info is not None and contract_type != "PERPETUAL":
            other = skipped["um_other_contract_type"]
            other[contract_type] = other.get(contract_type, 0) + 1
            continue
        base, status = name[: -len(quote)], (info or {}).get("status") or "ARCHIVED"
        spot, multiplier = match_spot(base, spot_names, quote)
        rows.append({
            "vision_symbol": name, "symbol": symbol, "market": "um", "base_asset": (info or {}).get("baseAsset") or base,
            "quote_asset": quote, "contract_type": contract_type or "UNKNOWN_ARCHIVED", "exchange_status": status,
            "is_trading": status == "TRADING", "onboard_date": _ms_to_date((info or {}).get("onboardDate")),
            "underlying_type": (info or {}).get("underlyingType") or "", "spot_symbol": spot, "spot_multiplier": multiplier,
            "perp_symbols": None,
        })
    return rows
def build_registry(
    um_dirs: list[str], spot_dirs: list[str], exchange_info: dict[str, dict[str, Any]], spot_exchange_info: dict[str, dict[str, Any]],
    kline_months: dict[str, tuple[int, str, str]] | None = None, *, quote: str = "USDT",
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """注册表：一行一个永续或现货标的。``kline_months`` 是 ``目录名 → (月度 K 线归档数, 首个周期, 末个周期)``。"""
    skipped: dict[str, Any] = {"um_non_perp_name": 0, "um_non_ascii": 0, "um_other_contract_type": {}}
    perps = _perp_rows(um_dirs, set(spot_dirs), exchange_info, quote, skipped)
    perps_of_spot: dict[str, list[str]] = {}
    for row in perps:
        if row["spot_symbol"]:
            perps_of_spot.setdefault(row["spot_symbol"], []).append(row["vision_symbol"])
    spots: list[dict[str, Any]] = []
    for spot in sorted(perps_of_spot):
        info = spot_exchange_info.get(spot) or {}
        status = info.get("status") or "ARCHIVED"
        spots.append({
            "vision_symbol": spot, "symbol": f"{spot[: -len(quote)]}/{quote}", "market": "spot", "base_asset": info.get("baseAsset") or spot[: -len(quote)],
            "quote_asset": quote, "contract_type": "SPOT", "exchange_status": status, "is_trading": status == "TRADING", "onboard_date": None,
            "underlying_type": "COIN", "spot_symbol": None, "spot_multiplier": 0, "perp_symbols": sorted(perps_of_spot[spot]),
        })
    for row in perps:
        n, first, last = (kline_months or {}).get(row["vision_symbol"], (0, "", ""))
        row.update(n_kline_months=n or None, first_kline_period=first or None, last_kline_period=last or None, rank=None)
    for row in spots:
        row.update(n_kline_months=None, first_kline_period=None, last_kline_period=None, rank=None)
    top = {name: i for i, name in enumerate(TOP_SYMBOLS)}
    perps.sort(key=lambda r: (top.get(r["vision_symbol"], len(top)), -(r["n_kline_months"] or 0), r["vision_symbol"]))
    rank_of = {row["vision_symbol"]: float(i) for i, row in enumerate(perps)}
    for row in perps:
        row["rank"] = rank_of[row["vision_symbol"]]
    for row in spots:  # 现货紧随其永续之后
        ranks = [rank_of[name] for name in row["perp_symbols"] if name in rank_of]
        row["rank"] = min(ranks) + 0.5 if ranks else None
    return pl.DataFrame([*perps, *spots], schema=REGISTRY_SCHEMA, orient="row"), skipped


def period_date(period: str) -> date:
    """``YYYY-MM`` → 当月 1 日；``YYYY-MM-DD`` → 当天。"""
    parts = [int(part) for part in period.split("-")]
    return date(parts[0], parts[1], parts[2] if len(parts) > 2 else 1)


def discover(
    cfg: DataExtConfig, client: HttpClient, *, log: Callable[[str], None] = print, datasets: tuple[str, ...] = tuple(DATASETS),
) -> Universe:
    """列举归档桶，建立注册表与各数据集的归档清单（清单是「实际存在什么」的 ground truth，不受下载窗口裁剪）。"""
    exchange_info, spot_exchange_info, quote = fetch_exchange_info(client), fetch_spot_exchange_info(client), "USDT"
    live = {name for name, item in exchange_info.items() if item.get("contractType") == "PERPETUAL" and item.get("quoteAsset") == quote}
    um_dirs = sorted(set(list_symbol_dirs(client, "um_klines_1h")) | live)  # 并上在架但还没有月度归档的新合约
    spot_dirs = list_symbol_dirs(client, "spot_klines_1h")
    skipped: dict[str, Any] = {"um_non_perp_name": 0, "um_non_ascii": 0, "um_other_contract_type": {}}
    perp_rows = _perp_rows(um_dirs, set(spot_dirs), exchange_info, quote, skipped)
    perps = [row["vision_symbol"] for row in perp_rows]
    spots = sorted({row["spot_symbol"] for row in perp_rows if row["spot_symbol"]})
    targets = {"spot_klines_1h": set(spots)}
    notes: dict[str, Any] = {
        "discovered_at": datetime.now(UTC).isoformat(timespec="seconds"), "n_um_dirs": len(um_dirs), "n_spot_dirs": len(spot_dirs),
        "n_perps": len(perps), "n_spots": len(spots), "skipped": skipped, "exchange_info_server_time": None, "datasets": {},
    }
    manifests: dict[str, pl.DataFrame] = {}
    for dataset in datasets:
        all_dirs = list_symbol_dirs(client, dataset)
        wanted = sorted(set(all_dirs) & targets.get(dataset, set(perps)))
        log(f"[discover] {dataset}：目录 {len(all_dirs)} 个，其中目标标的 {len(wanted)} 个，逐个列举归档……")
        with ThreadPoolExecutor(max_workers=client.gate(SOURCE).workers) as pool:
            listed = list(pool.map(partial(list_archives, client, dataset), wanted))
        rows = [asdict(ref) for ref in chain.from_iterable(listed)]
        frame = pl.DataFrame(rows, schema=MANIFEST_SCHEMA, orient="row") if rows else pl.DataFrame(schema=MANIFEST_SCHEMA)
        manifests[dataset] = frame.sort(["symbol", "period"])
        notes["datasets"][dataset] = {
            "n_dirs": len(all_dirs), "n_target_symbols": len(wanted), "n_archives": frame.height,
            "n_symbols_with_archives": frame["symbol"].n_unique(), "first_period": frame["period"].min() if frame.height else None,
            "last_period": frame["period"].max() if frame.height else None, "total_bytes": int(frame["size"].sum()) if frame.height else 0,
            "n_without_checksum": int((~frame["has_checksum"]).sum()) if frame.height else 0,
            "n_without_etag_md5": int(frame["etag_md5"].is_null().sum()) if frame.height else 0,
        }
    klines = manifests.get("um_klines_1h")
    kline_months: dict[str, tuple[int, str, str]] = (
        {symbol: (len(part), part["period"].min(), part["period"].max()) for symbol, part in klines.group_by("symbol")}
        if klines is not None and klines.height else {}
    )
    registry, registry_skipped = build_registry(um_dirs, spot_dirs, exchange_info, spot_exchange_info, kline_months, quote=quote)
    notes["skipped"] = registry_skipped
    return Universe(registry, manifests, notes)


REGISTRY_FILE = "symbols.parquet"
DISCOVERY_FILE = "discovery_summary.json"


def manifest_file(dataset: str) -> str:
    return f"{dataset}.parquet"


def save_universe(cfg: DataExtConfig, universe: Universe) -> Path:
    """注册表、各数据集清单与发现计数落盘（原子写），返回清单目录 ``data_ext/binance/_manifest/``。"""
    out = cfg.manifest_dir
    out.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(universe.registry, out / REGISTRY_FILE)
    for dataset, frame in universe.manifests.items():
        write_parquet_atomic(frame, out / manifest_file(dataset))
    write_json_atomic(universe.notes, out / DISCOVERY_FILE)
    return out


def load_registry(cfg: DataExtConfig) -> pl.DataFrame:
    path = cfg.manifest_dir / REGISTRY_FILE
    if not path.exists():
        raise FileNotFoundError(f"未找到标的注册表 {path}（请先运行 scripts/data_ext/discover.py）")
    return pl.read_parquet(path)


def load_manifest(cfg: DataExtConfig, dataset: str) -> pl.DataFrame:
    path = cfg.manifest_dir / manifest_file(dataset)
    if not path.exists():
        raise FileNotFoundError(f"未找到 {dataset} 的归档清单 {path}（请先运行 scripts/data_ext/discover.py）")
    return pl.read_parquet(path)


def ordered_refs(
    cfg: DataExtConfig, dataset: str, *, registry: pl.DataFrame | None = None, manifest: pl.DataFrame | None = None,
    symbols: list[str] | None = None,
) -> list[ArchiveRef]:
    """下载优先级序列：只含下载窗口 ``[start, end]`` 内的归档。

    月度数据集按 ``(标的优先级, 周期升序)``；metrics 日度归档按 ``(标的优先级, 核心窗优先, 日期降序)``——
    最有价值的核心完整窗（越新越先）先落盘，之后才回补更早的扩展窗。
    """
    registry = registry if registry is not None else load_registry(cfg)
    manifest = manifest if manifest is not None else load_manifest(cfg, dataset)
    rank = dict(zip(registry["vision_symbol"].to_list(), registry["rank"].fill_null(1e9).to_list(), strict=True))
    core = cfg.core_start.isoformat()
    refs = [
        ArchiveRef(**row) for row in manifest.iter_rows(named=True)
        if cfg.start <= period_date(row["period"]) <= cfg.end and (symbols is None or row["symbol"] in symbols)
    ]
    if dataset == "metrics_5m":  # 核心窗优先、窗内越新越先（日期是定宽字符串，逐段取负即降序）
        return sorted(refs, key=lambda r: (rank.get(r.symbol, 1e9), r.period < core, tuple(-part for part in _period_key(r.period))))
    return sorted(refs, key=lambda r: (rank.get(r.symbol, 1e9), _period_key(r.period)))


def _period_key(period: str) -> tuple[int, ...]:
    return tuple(int(part) for part in period.split("-"))
