"""资金费率结算表：归档与 REST 合并、结算周期反推与异常标注（不假设 8 小时）、端到端构建。"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from src.data_ext.config import DataExtConfig
from src.data_ext.discover import MANIFEST_SCHEMA, REGISTRY_SCHEMA, Universe, save_universe
from src.data_ext.funding import (
    EVENTS_SCHEMA, analyze_intervals, build_funding, combine_events, load_archive_events, output_path, rest_events_to_frame,
)
from src.data_ext.state import StateStore
from src.data_ext.vision import DATASETS, archive_key, file_stem
from test_data_ext_ingest import make_cfg
from test_data_ext_parsers import zipped

T0 = 1_577_836_800_000  # 2020-01-01 00:00:00 UTC
H = 3_600_000
BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"


def hours(*values: float) -> list[int]:
    return [T0 + int(value * H) for value in values]


def archive(symbol: str, times: list[int], published: list[float] | float = 8.0, rate: float = 0.0001) -> pl.DataFrame:
    """归档事件表；``published`` 是每条结算时归档公布的结算周期（小时）。"""
    n = len(times)
    return pl.DataFrame({
        "symbol": [symbol] * n, "calc_time_ms": times, "funding_rate": [rate] * n,
        "funding_interval_hours": [published] * n if isinstance(published, (int, float)) else list(published),
    })


def anomalies_by_hour(types: pl.DataFrame, symbol: str) -> dict[int, list[str]]:
    """某个合约：``结算时刻（相对 T0 的小时数，向下取整）→ [异常类型]``。"""
    out: dict[int, list[str]] = {}
    for _symbol, calc_time, kind, _detail in types.filter(pl.col("symbol") == symbol).iter_rows():
        out.setdefault(int((calc_time.timestamp() * 1000 - T0) // H), []).append(kind)
    return out


def test_interval_changes_are_inferred_and_a_missed_settlement_is_not_mistaken_for_a_change():
    times = hours(*range(0, 89, 8), 92, 96, 100, 108, 112, 116, 120)  # 8 小时 × 12 次 → 4 小时；104 处漏了一次结算
    published = [8.0] * 12 + [4.0] * 7
    events, segments, changes, types = analyze_intervals(combine_events(archive(BTC, times, published), None))
    assert events.columns == list(EVENTS_SCHEMA) and events["calc_time"].is_sorted()
    assert events["interval_segment_h"].to_list() == [None] + [8] * 11 + [4] * 3 + [None] + [4] * 3
    assert [(row[1], row[4]) for row in segments.iter_rows()] == [(8, 11), (4, 3), (4, 3)]  # (周期, 差值个数)
    assert changes.height == 1 and changes.row(0)[:3] == (BTC, 8, 4) and changes["effective_from"][0] == events["calc_time"][11]
    assert anomalies_by_hour(types, BTC) == {108: ["missed_settlements", "published_mismatch"]}  # 8 = 2 × 此前的 4 小时周期
    assert types.filter(pl.col("type") == "missed_settlements")["detail"][0] == "与上一条相差 8.0 小时 ≈ 2.0 × 此前周期 4 小时"


def test_a_sustained_multiple_of_the_previous_interval_is_a_real_regime_change():
    times = hours(*range(0, 29, 4), 36, 44, 52, 60, 68, 76)  # 4 小时 × 8 次 → 8 小时 × 6 次（持续下去）
    events, segments, changes, types = analyze_intervals(combine_events(archive(BTC, times, [4.0] * 8 + [8.0] * 6), None))
    assert changes.height == 1 and changes.row(0)[:3] == (BTC, 4, 8) and changes["effective_from"][0] == events["calc_time"][7]
    assert types.height == 0 and segments["n_gaps"].to_list() == [7, 6]  # 持续的 8 小时差值被确认为新周期，不记异常
    assert changes["prev_last_calc_time"][0] == events["calc_time"][7]


def test_off_grid_irregular_and_unknown_gaps_are_flagged():
    drift = 90_000  # 结算时间偏离整点 90 秒
    times = [T0] + [T0 + step * H + drift for step in (8, 16, 24, 32)] + [T0 + 38 * H + drift, T0 + 46 * H + drift + 20 * 60_000]
    events, _, _, types = analyze_intervals(combine_events(archive(BTC, times), None))
    assert types.filter(pl.col("type") == "off_grid").height == 6
    unknown = types.filter(pl.col("type") == "unknown_interval")
    assert unknown.height == 1 and unknown["detail"][0] == "与上一条相差 6.0 小时，不属于 {1, 2, 4, 8}"  # 6 小时：不是 8 的整数倍，也不在 {1, 2, 4, 8}
    irregular = types.filter(pl.col("type") == "irregular_gap")
    assert irregular.height == 1 and irregular["detail"][0] == "与上一条相差 8.33 小时（离整小时超过 5 分钟）"  # 差值离整小时 20 分钟
    assert set(anomalies_by_hour(types, BTC)) == {8, 16, 24, 32, 38, 46}
    assert events.filter(pl.col("anomalies").is_not_null()).height == 6


def test_archive_and_rest_events_are_merged_honestly():
    t1, t2, t3 = hours(0, 8, 16)
    left = pl.concat([archive(BTC, [t1, t2], rate=0.0001), archive(ETH, [t1], published=4.0, rate=0.0003)])
    left = left.with_columns(pl.when(pl.col("calc_time_ms") == t2).then(0.0002).otherwise(pl.col("funding_rate")).alias("funding_rate"))
    rest = rest_events_to_frame([
        {"fundingTime": t1, "fundingRate": "0.00010000", "markPrice": "", "rateType": "Regular"},
        {"fundingTime": t2, "fundingRate": "0.00025000", "markPrice": "50000.50000000", "rateType": "Regular"},
        {"fundingTime": t3, "fundingRate": "0.00040000", "markPrice": "51000.00000000", "rateType": "Regular"},
    ], "BTCUSDT")
    assert rest["mark_price_rest"].to_list() == [None, 50000.5, 51000.0]  # 空字符串是「没有」，不是 0
    merged = combine_events(left, rest)
    btc = merged.filter(pl.col("symbol") == BTC)
    assert btc["funding_rate"].to_list() == [0.0001, 0.0002, 0.0004]  # 两边都有的以归档为准，REST 独有的当月尾部取 REST
    assert btc["source"].to_list() == ["monthly+rest", "monthly+rest", "rest"]
    assert btc["rest_match"].to_list() == [True, False, None]  # 对不上就如实记 False，不做取舍
    assert btc["mark_price_rest"].to_list() == [None, 50000.5, 51000.0] and btc["rest_rate"].to_list() == [0.0001, 0.00025, 0.0004]
    eth = merged.filter(pl.col("symbol") == ETH)
    assert eth["source"].to_list() == ["monthly"] and eth["rest_match"].to_list() == [None] and eth["funding_interval_hours_published"].to_list() == [4.0]


def test_without_rest_everything_is_marked_as_archive_only():
    merged = combine_events(archive(BTC, hours(0, 8)), None)
    assert merged["source"].to_list() == ["monthly", "monthly"] and merged["rest_match"].to_list() == [None, None]
    assert merged["mark_price_rest"].to_list() == [None, None]


def funding_zip(symbol: str, period: str, start_ms: int, n: int) -> bytes:
    body = "calc_time,funding_interval_hours,last_funding_rate\n" + "".join(f"{start_ms + i * 28_800_000},8,0.0001\n" for i in range(n))
    return zipped(body.encode(), f"{symbol}-fundingRate-{period}.csv")


def test_build_funding_end_to_end(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    step = 28_800_000
    blobs = {archive_key("um_funding_rate", "BTCUSDT", "2020-01"): funding_zip("BTCUSDT", "2020-01", T0, 93),
             archive_key("um_funding_rate", "BTCUSDT", "2020-02"): funding_zip("BTCUSDT", "2020-02", T0 + 93 * step, 90)}
    state, rows = StateStore(cfg.state_path), []
    for key, blob in blobs.items():
        period = key[-11:-4]
        path = cfg.raw_dir("um_funding_rate") / "BTCUSDT" / (file_stem("um_funding_rate", "BTCUSDT", period) + ".zip")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        state.upsert("um_funding_rate", [{"key": key, "status": "ok", "size": len(blob)}])
        rows.append({"dataset": "um_funding_rate", "symbol": "BTCUSDT", "period": period, "key": key, "size": len(blob),
                     "last_modified": None, "has_checksum": True, "etag_md5": None})
    row = {name: None for name in REGISTRY_SCHEMA}
    row.update(vision_symbol="BTCUSDT", symbol=BTC, market="um")
    registry = pl.DataFrame([row], schema=REGISTRY_SCHEMA)
    save_universe(cfg, Universe(registry, {"um_funding_rate": pl.DataFrame(rows, schema=MANIFEST_SCHEMA)}, {}))
    assert load_archive_events(cfg).height == 183  # 93 + 90 条
    summary = build_funding(cfg, log=lambda message: None)
    assert (summary.n_events, summary.n_symbols, summary.n_from_archive, summary.n_rest_only) == (183, 1, 183, 0)
    assert summary.anomalies == {} and summary.n_interval_changes == 0 and summary.n_intervals == 1  # 全程 8 小时
    table = pl.read_parquet(output_path(cfg))
    assert table.schema == EVENTS_SCHEMA and table["calc_time"].is_sorted()
    assert table["interval_segment_h"].to_list() == [None] + [8] * 182 and table["anomalies"].to_list() == [None] * 183
    assert pl.read_parquet(output_path(cfg, "funding_intervals")).row(0) == (BTC, 8, table["calc_time"][0], table["calc_time"][-1], 182)
    assert pl.read_parquet(output_path(cfg, "funding_changes")).height == 0 and pl.read_parquet(output_path(cfg, "funding_anomalies")).height == 0
    assert DATASETS["um_funding_rate"].freq == "monthly" and cfg.start == date(2020, 1, 1) and isinstance(cfg, DataExtConfig)
