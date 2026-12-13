"""data_ext 发现：面值乘数与现货匹配、标的注册表（排序 / 已下架状态 / 跳过计数）、清单落盘与下载优先级序列。"""
from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.data_ext.discover import (
    MANIFEST_SCHEMA, REGISTRY_SCHEMA, Universe, build_registry, load_manifest, load_registry, match_spot, ordered_refs, period_date,
    save_universe, strip_multiplier,
)
from src.data_ext.vision import DATASETS, ArchiveRef, archive_key
from test_data_ext_ingest import make_cfg

DAY = 86_400_000
EXCHANGE_INFO = {
    "BTCUSDT": {"contractType": "PERPETUAL", "status": "TRADING", "onboardDate": 1569398400000, "underlyingType": "COIN", "baseAsset": "BTC"},
    "ETHUSDT": {"contractType": "PERPETUAL", "status": "TRADING", "onboardDate": 1569398400000, "underlyingType": "COIN", "baseAsset": "ETH"},
    "1000PEPEUSDT": {"contractType": "PERPETUAL", "status": "TRADING", "onboardDate": 1684000000000, "underlyingType": "COIN", "baseAsset": "1000PEPE"},
    "NEWUSDT": {"contractType": "PERPETUAL", "status": "PENDING_TRADING", "onboardDate": 1795000000000, "underlyingType": "COIN", "baseAsset": "NEW"},
    "STOCKXUSDT": {"contractType": "TRADIFI_PERPETUAL", "status": "TRADING", "underlyingType": "EQUITY", "baseAsset": "STOCKX"},
}
SPOT_INFO = {
    "BTCUSDT": {"status": "TRADING", "baseAsset": "BTC"}, "ETHUSDT": {"status": "TRADING", "baseAsset": "ETH"},
    "PEPEUSDT": {"status": "BREAK", "baseAsset": "PEPE"}, "ORPHANUSDT": {"status": "TRADING", "baseAsset": "ORPHAN"},
}
KLINE_MONTHS = {
    "BTCUSDT": (83, "2020-01", "2026-11"), "ETHUSDT": (83, "2020-01", "2026-11"),
    "1000PEPEUSDT": (36, "2023-05", "2026-05"), "GONEUSDT": (20, "2021-01", "2022-08"),
}
UM_DIRS = ["BTCUSDT", "ETHUSDT", "1000PEPEUSDT", "GONEUSDT", "NEWUSDT", "STOCKXUSDT", "BTCUSDT_250627", "BTCUSDT_240927", "1000ÇELESTIAUSDT"]
SPOT_DIRS = ["BTCUSDT", "ETHUSDT", "PEPEUSDT", "ORPHANUSDT"]


def test_multiplier_and_spot_matching():
    assert strip_multiplier("1000PEPE") == ("PEPE", 1000) and strip_multiplier("1000000MOG") == ("MOG", 1000000)
    assert strip_multiplier("PEPE") == ("PEPE", 1) and strip_multiplier("1000") == ("1000", 1)
    assert match_spot("1000PEPE", {"PEPEUSDT"}) == ("PEPEUSDT", 1000)  # 1000PEPE 永续对应 PEPEUSDT 现货：1 个永续基础单位 = 1000 个现货单位
    assert match_spot("BTC", {"BTCUSDT"}) == ("BTCUSDT", 1)
    assert match_spot("1000PEPE", {"1000PEPEUSDT", "PEPEUSDT"}) == ("1000PEPEUSDT", 1)  # 先按原名
    assert match_spot("FOO", {"BARUSDT"}) == (None, 0)


def test_registry_keeps_delisted_contracts_and_ranks_them():
    registry, skipped = build_registry(UM_DIRS, SPOT_DIRS, EXCHANGE_INFO, SPOT_INFO, KLINE_MONTHS)
    assert registry.schema == REGISTRY_SCHEMA and registry.height == 8  # 5 个永续（含已下架的 GONEUSDT、尚未上线的 NEWUSDT）+ 3 个现货
    perps, spots = registry.filter(pl.col("market") == "um"), registry.filter(pl.col("market") == "spot")
    assert perps["vision_symbol"].to_list() == ["BTCUSDT", "ETHUSDT", "1000PEPEUSDT", "GONEUSDT", "NEWUSDT"]  # BTC / ETH 最先，其余活得久的在前
    assert perps["rank"].to_list() == [0.0, 1.0, 2.0, 3.0, 4.0] and spots["rank"].to_list() == [0.5, 1.5, 2.5]  # 现货紧随其永续
    gone = perps.filter(pl.col("vision_symbol") == "GONEUSDT").row(0, named=True)
    assert (gone["symbol"], gone["exchange_status"], gone["contract_type"], gone["is_trading"], gone["onboard_date"]) == (
        "GONE/USDT:USDT", "ARCHIVED", "UNKNOWN_ARCHIVED", False, None,
    )
    assert (gone["n_kline_months"], gone["first_kline_period"], gone["last_kline_period"]) == (20, "2021-01", "2022-08")
    pepe = perps.filter(pl.col("vision_symbol") == "1000PEPEUSDT").row(0, named=True)
    assert (pepe["symbol"], pepe["spot_symbol"], pepe["spot_multiplier"], pepe["base_asset"]) == ("1000PEPE/USDT:USDT", "PEPEUSDT", 1000, "1000PEPE")
    assert perps.filter(pl.col("vision_symbol") == "NEWUSDT")["exchange_status"].to_list() == ["PENDING_TRADING"]
    spot = spots.filter(pl.col("vision_symbol") == "PEPEUSDT").row(0, named=True)
    assert (spot["symbol"], spot["market"], spot["exchange_status"], spot["perp_symbols"], spot["spot_multiplier"]) == ("PEPE/USDT", "spot", "BREAK", ["1000PEPEUSDT"], 0)
    assert spots["vision_symbol"].to_list() == ["BTCUSDT", "ETHUSDT", "PEPEUSDT"]  # 没有对应永续的现货不进注册表
    assert skipped == {"um_non_perp_name": 2, "um_non_ascii": 1, "um_other_contract_type": {"TRADIFI_PERPETUAL": 1}}
    assert period_date("2020-01") == date(2020, 1, 1) and period_date("2020-01-15") == date(2020, 1, 15)


def manifest_rows(dataset: str, rows: list[tuple[str, str, int | None]]) -> pl.DataFrame:
    return pl.DataFrame([
        {"dataset": dataset, "symbol": symbol, "period": period, "key": archive_key(dataset, symbol, period), "size": size,
         "last_modified": "2026-12-01T00:00:00.000Z", "has_checksum": True, "etag_md5": None}
        for symbol, period, size in rows
    ], schema=MANIFEST_SCHEMA, orient="row")


def universe(cfg) -> Universe:
    registry, _ = build_registry(UM_DIRS[:3], SPOT_DIRS, EXCHANGE_INFO, SPOT_INFO, KLINE_MONTHS)
    manifests = {
        "um_funding_rate": manifest_rows("um_funding_rate", [("ETHUSDT", "2020-01", 1), ("BTCUSDT", "2019-12", 1), ("BTCUSDT", "2020-02", 1), ("BTCUSDT", "2020-01", 1)]),
        "metrics_5m": manifest_rows("metrics_5m", [
            ("BTCUSDT", "2022-10-31", 1), ("BTCUSDT", "2022-11-01", 1), ("BTCUSDT", "2026-11-30", 1), ("BTCUSDT", "2026-12-01", 1), ("ETHUSDT", "2026-11-30", 1),
        ]),
    }
    return Universe(registry, manifests, {"n_um_dirs": 3})


def test_download_order_is_rank_then_period_with_the_core_window_first(tmp_path):
    cfg = make_cfg(tmp_path)
    save_universe(cfg, universe(cfg))
    assert load_registry(cfg).schema == REGISTRY_SCHEMA and load_manifest(cfg, "um_funding_rate").height == 4
    assert load_manifest(cfg, "um_funding_rate").schema == MANIFEST_SCHEMA
    with pytest.raises(FileNotFoundError, match="um_klines_1h"):
        load_manifest(cfg, "um_klines_1h")
    refs = ordered_refs(cfg, "um_funding_rate")
    assert [(ref.symbol, ref.period) for ref in refs] == [("BTCUSDT", "2020-01"), ("BTCUSDT", "2020-02"), ("ETHUSDT", "2020-01")]  # 2019-12 在窗口外
    assert all(isinstance(ref, ArchiveRef) and ref.dataset == "um_funding_rate" and ref.url.startswith("https://data.binance.vision/data/") for ref in refs)
    assert [(ref.symbol, ref.period) for ref in ordered_refs(cfg, "metrics_5m")] == [
        ("BTCUSDT", "2026-11-30"), ("BTCUSDT", "2022-11-01"), ("BTCUSDT", "2022-10-31"), ("ETHUSDT", "2026-11-30"),
    ]  # 核心完整窗（越新越先）→ 更早的扩展窗；窗口外的 2026-12-01 不下载
    assert [ref.period for ref in ordered_refs(cfg, "metrics_5m", symbols=["ETHUSDT"])] == ["2026-11-30"]
    extra = pl.concat([load_manifest(cfg, "metrics_5m"), manifest_rows("metrics_5m", [("ETHUSDT", "2026-12-05", 1)])])
    assert [ref.period for ref in ordered_refs(cfg, "metrics_5m", manifest=extra) if ref.symbol == "ETHUSDT"] == ["2026-11-30"]  # 窗口外的不下载
    assert DATASETS["metrics_5m"].freq == "daily" and DATASETS["um_funding_rate"].interval is None
