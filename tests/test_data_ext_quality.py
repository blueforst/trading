"""data_ext 质检与归档空洞回补：逐标的缺口 / 冻结 / 停牌、逐小时覆盖、与现有面板的交叉核对、REST 回补与读取入口并入回补行。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import polars as pl
import pytest

from src.data_ext.backfill import backfill_dataset, backfill_rows_quality, boundary_check, fetch_backfill, plan_backfill
from src.data_ext.build import build_kline_dataset, build_metrics_dataset, load_stats
from src.data_ext.config import DataExtConfig
from src.data_ext.discover import MANIFEST_SCHEMA, Universe, load_manifest, load_registry, save_universe
from src.data_ext.vision import archive_key
from src.data_ext.funding import build_funding
from src.data_ext.http import Response
from src.data_ext.quality import (
    _qc_connect, coverage_episodes, funding_quality, hourly_oi_quality, kline_quality, market_coverage, metrics_panel_crosscheck, metrics_raw_provenance,
    panel_crosscheck, run_quality,
)
from src.data_ext.reader import HOURLY_SCHEMA, DataExtReader
from src.data_ext.report import (
    STATUSES, STATUS_DOWNLOADING, STATUS_PARTIAL, _render_metrics_cross_details, _render_metrics_provenance, _render_metrics_verdict, _table, build_reports, check_markdown,
    collect_coverage, render_coverage,
)
from src.data_ext.state import StateStore
from src.data_ext.util import write_json_atomic, write_parquet_atomic
from test_data_ext_build import HOUR, T0, lay_out
from test_data_ext_funding import BTC, anomalies_by_hour, archive, hours
from test_data_ext_funding import combine_events as combine
from test_data_ext_funding import funding_zip
from test_data_ext_ingest import make_cfg, metrics_zip
from test_data_ext_parsers import KLINE_HEADER, METRICS_HEADER, zipped
from test_data_ext_rest import client_for, rejected

UTC = timezone.utc
quiet = lambda message: None  # noqa: E731


def bar(hour: int, close: float | None = None, volume: float = 1.0) -> str:
    t = T0 + hour * HOUR
    close = 100.0 + 0.01 * hour if close is None else close  # 默认每根价格都不同（不是冻结行）
    return f"{t},{close},{close + 1},{close - 1},{close},{volume},{t + HOUR - 1},{volume * close},10,{volume / 2},{volume * close / 2},0"


def at(hour: float) -> datetime:
    """相对 T0 的第 ``hour`` 小时（UTC）。"""
    return datetime.fromtimestamp((T0 + hour * HOUR) / 1000, tz=UTC)


def klines_zip(symbol: str, hours: list[int], **kwargs) -> bytes:
    return klines_zip_rows(symbol, [bar(hour, **kwargs) for hour in hours])


def klines_zip_rows(symbol: str, rows: list[str]) -> bytes:
    return zipped(KLINE_HEADER + b"\n" + "".join(row + "\n" for row in rows).encode(), f"{symbol}-1h-2020-01.csv")


def by_symbol(table: pl.DataFrame, symbol: str) -> dict:
    return table.filter(pl.col("symbol") == symbol).row(0, named=True)


def world(cfg: DataExtConfig, extra: dict | None = None) -> None:
    """三个永续：AAA 有一段 2 小时短缺口，BBB 尾部是 38 小时冻结占位行，CCC 中间停牌 8 天；``extra`` 可以再加永续。"""
    lay_out(cfg, "um_klines_1h", {
        ("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", [*range(6), *range(8, 12)]),
        ("BBBUSDT", "2020-01"): klines_zip_rows("BBBUSDT", [bar(h) for h in range(3)] + [bar(h, 60.0, 0.0) for h in range(3, 41)]),
        ("CCCUSDT", "2020-01"): klines_zip("CCCUSDT", [*range(48), *range(240, 243)]),
        **(extra or {}),
    })
    build_kline_dataset(cfg, "um_klines_1h", log=quiet)
    lay_out(cfg, "um_mark_price_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", range(12), close=100.5)})
    build_kline_dataset(cfg, "um_mark_price_1h", log=quiet)


def test_kline_quality_counts_gaps_frozen_placeholders_and_suspensions(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    world(cfg)
    con = _qc_connect(cfg.root, 2)
    table, hourly, gaps, frozen, close_time = kline_quality(con, "um_klines_1h", cfg.dataset_dir("um_klines_1h"))
    coverage = market_coverage(table, hourly)
    episodes = coverage_episodes(coverage)
    con.close()
    aaa, bbb, ccc = by_symbol(table, "AAA/USDT:USDT"), by_symbol(table, "BBB/USDT:USDT"), by_symbol(table, "CCC/USDT:USDT")
    assert (aaa["n_rows"], aaa["n_missing"], aaa["n_missing_short"], aaa["n_missing_long"], aaa["n_gaps"], aaa["longest_gap_ms"]) == (10, 2, 2, 0, 1, 3 * HOUR)
    assert aaa["n_expected"] == 12 and aaa["missing_ratio"] == 2 / 12 and aaa["longest_frozen_hours"] == 1 and aaa["tail_frozen_hours"] == 1
    assert (bbb["n_zero_volume"], bbb["longest_frozen_hours"], bbb["tail_frozen_hours"], bbb["n_frozen_runs"], bbb["n_frozen_hours"]) == (38, 38, 38, 1, 38)
    assert bbb["last_traded_open_time"] == at(2)  # 最后一根有成交的 K 线才是「最后有效」
    assert bbb["last_valid_open_time"] == bbb["last_traded_open_time"] and bbb["n_missing"] == 0  # 占位行算有行，不是缺口
    assert (ccc["n_missing"], ccc["n_missing_long"], ccc["n_missing_short"], ccc["n_gaps_long"], ccc["n_gaps"]) == (192, 192, 0, 1, 1)
    assert table["n_off_hour"].sum() == 0 and table["n_ohlc_invalid"].sum() == 0 and table["n_extreme_return"].sum() == 0
    assert table["n_close_time_off_hour"].sum() == table["n_price_null"].sum() == 0 and close_time.height == 0  # UM：close_time 恒为 open_time + 1h − 1 毫秒
    assert gaps.height == 2 and gaps.sort("symbol")["is_suspension"].to_list() == [False, True]
    assert frozen.height == 1 and frozen["reaches_end"].to_list() == [True]
    assert table["n_missing"].sum() == (coverage["n_active"] - coverage["n_present"]).sum() == 194  # 两套口径互为校验
    at_six = coverage.filter(pl.col("open_time") == at(6)).row(0, named=True)
    assert (at_six["n_active"], at_six["n_present"]) == (3, 2)
    assert episodes.height == 2 and episodes.row(0)[:3] == (at(6), at(7), 2)  # AAA 的短缺口
    assert episodes.row(1)[:4] == (at(48), at(239), 192, 0.0) and episodes["min_present"][1] == 0  # CCC 停牌期间只有它在市：覆盖率 0
    assert episodes["min_coverage"][0] == 2 / 3 and episodes["min_present"][0] == 2


def test_price_only_series_use_last_row_minus_frozen_tail_as_last_valid(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_premium_index_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", [0, 1, 2, 3], close=-0.0001)})  # 溢价指数可为负
    build_kline_dataset(cfg, "um_premium_index_1h", log=quiet)
    con = _qc_connect(cfg.root, 2)
    table, *_ = kline_quality(con, "um_premium_index_1h", cfg.dataset_dir("um_premium_index_1h"))
    con.close()
    row = by_symbol(table, "AAA/USDT:USDT")
    assert row["n_ohlc_invalid"] == 0 and "n_zero_volume" not in table.columns and row["n_extreme_return"] == 0
    assert row["last_valid_open_time"] == at(0) and row["tail_frozen_hours"] == 4  # 末行减去尾部冻结


def spot_bar(hour: int, close_offset_ms: int | None) -> str:
    """现货 K 线行；``close_offset_ms=None`` 把 close_time 留空（缺失）。"""
    t = T0 + hour * HOUR
    close_time = "" if close_offset_ms is None else str(t + close_offset_ms)
    return f"{t},{100 + hour}.5,{110 + hour},{90 + hour},{105 + hour},{10 + hour}.25,{close_time},1e6,50,4,4e5,0"


def test_close_time_off_the_hour_boundary_is_counted_row_by_row(tmp_path: Path):
    """现货停牌 / 故障前的最后一根会提前收盘：逐行精确计数并按小时列出，文件级众数（两种偏移各占一半）不能掩盖它。"""
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "spot_klines_1h", {
        ("BTCUSDT", "2020-01"): klines_zip_rows("BTCUSDT", [
            spot_bar(0, HOUR - 1), spot_bar(1, 62_972), spot_bar(2, HOUR - 1), spot_bar(3, HOUR),  # open_time + 1h 也是合法取值
            spot_bar(4, None), spot_bar(5, HOUR - 1),
        ]),
        ("ETHUSDT", "2020-01"): klines_zip_rows("ETHUSDT", [spot_bar(0, HOUR - 1), spot_bar(1, 3_600_000 - 1_000), spot_bar(2, HOUR - 1)]),
    })
    build_kline_dataset(cfg, "spot_klines_1h", log=quiet)
    con = _qc_connect(cfg.root, 2)
    table, _, _, _, close_time = kline_quality(con, "spot_klines_1h", cfg.dataset_dir("spot_klines_1h"))
    con.close()
    assert by_symbol(table, "BTC/USDT")["n_close_time_off_hour"] == 2 and by_symbol(table, "ETH/USDT")["n_close_time_off_hour"] == 1
    assert table["n_price_null"].sum() == table["n_ohlc_invalid"].sum() == table["n_off_hour"].sum() == 0
    assert close_time.sort("open_time").rows(named=True) == [
        {"open_time": at(1), "n_rows": 2, "n_symbols": 2, "min_offset_ms": 62_972, "max_offset_ms": 3_599_000},
        {"open_time": at(4), "n_rows": 1, "n_symbols": 1, "min_offset_ms": None, "max_offset_ms": None},  # close_time 缺失
    ]
    assert load_stats(cfg, "spot_klines_1h").sort("symbol")["n_close_time_off_hour"].to_list() == [2, 1]  # 构建统计同样是逐行精确计数


def test_hourly_oi_quality_frozen_runs_and_jumps():
    schema = {"timestamp": HOURLY_SCHEMA["timestamp"], "symbol": pl.String, "oi_contracts": pl.Float64}
    hourly = pl.DataFrame({
        "timestamp": [at(i) for i in range(9)], "symbol": ["X/USDT:USDT"] * 9,
        "oi_contracts": [10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 80.0, 80.0],
    }, schema=schema)
    row = hourly_oi_quality(hourly).row(0, named=True)
    assert (row["n_hours"], row["longest_oi_frozen_hours"], row["n_oi_frozen_runs"], row["n_oi_jumps"], row["n_oi_null"]) == (9, 4, 0, 2, 0)
    assert hourly_oi_quality(pl.DataFrame(schema=schema)).height == 0


def test_funding_quality_summarises_intervals_changes_and_anomalies():
    from src.data_ext.funding import analyze_intervals

    times = hours(*range(0, 89, 8), 92, 96, 100, 108, 112, 116, 120)
    events, segments, changes, anomalies = analyze_intervals(combine(archive(BTC, times, [8.0] * 12 + [4.0] * 7), None))
    summary = funding_quality(events, segments, changes, anomalies, {"BTCUSDT": 0.00005})
    assert (summary["n_events"], summary["n_symbols"], summary["n_rest_compared"], summary["n_interval_segments"]) == (19, 1, 0, 3)
    assert summary["anomalies_by_type"] == {"missed_settlements": 1, "published_mismatch": 1} and summary["n_interval_changes"] == 1
    assert summary["symbols_by_n_changes"] == {"0": 0, "1": 1, "2": 0, "3+": 0} and summary["change_transitions"] == {"8h>4h": 1}
    twin = pl.concat([events, events.with_columns(pl.lit("ETH/USDT:USDT").alias("symbol"))], how="vertical")  # 再加一个从未变过周期的合约
    assert funding_quality(twin, segments, changes, anomalies, {})["symbols_by_n_changes"] == {"0": 1, "1": 1, "2": 0, "3+": 0}
    assert summary["symbols_by_latest_interval_h"] == {"4": 1} and summary["n_above_current_cap"] == 19 and summary["n_symbols_with_cap_info"] == 1
    assert summary["rate_min"] == summary["rate_max"] == 0.0001 and summary["rate_share_negative"] == 0.0 and summary["rate_by_year"] == {"2020": {"n": 19, "mean": 0.0001}}
    assert anomalies_by_hour(anomalies, BTC) == {108: ["missed_settlements", "published_mismatch"]}
    assert funding_quality(events, segments, changes, anomalies, {})["n_above_current_cap"] == 0


def rest_row(hour: int) -> list[str]:
    return bar(hour).split(",")  # 与归档 K 线逐字段相同：缺口两端的边界核对必须一致


def fake_rest(history: dict[str, list[int]], errors: dict[str, int] | None = None):
    """假的 REST K 线接口：``history`` 是每个归档目录名在 REST 上有数据的小时；记下请求次数。"""
    state = SimpleNamespace(calls=0)

    def fetch(parsed) -> Response:
        query = parse_qs(parsed.query)
        symbol, start, end = query["symbol"][0], int(query["startTime"][0]), int(query["endTime"][0])
        state.calls += 1
        if symbol in (errors or {}):
            return rejected(errors[symbol])
        rows = [rest_row(hour) for hour in history.get(symbol, []) if start <= T0 + hour * HOUR <= end]
        return Response(200, json.dumps(rows).encode(), {})

    return fetch, state


@pytest.mark.slow
def test_backfill_fills_archive_holes_and_the_reader_can_include_them(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    world(cfg, {("DDDUSDT", "2020-01"): klines_zip("DDDUSDT", [0, 1, 2, 6, 7, 8])})  # DDD 缺 3 ~ 5 小时，但 REST 已不认它
    run_quality(cfg, log=quiet, with_panel=False, with_metrics=False)
    plan = plan_backfill(cfg, "um_klines_1h")
    assert plan["vision_symbol"].to_list() == ["AAAUSDT", "CCCUSDT", "DDDUSDT"] and plan["missing_hours"].to_list() == [2, 192, 3]
    fetch, state = fake_rest({"AAAUSDT": list(range(12)), "CCCUSDT": [*range(48), *range(240, 243)]}, {"DDDUSDT": -1121})
    summary, frame = fetch_backfill(cfg, client_for(fetch), "um_klines_1h", plan, log=quiet)
    assert (summary.n_gaps, summary.n_missing_hours, summary.n_rows_backfilled, summary.remaining_hours) == (3, 197, 2, 195)
    assert (summary.n_gaps_filled, summary.n_gaps_empty, summary.n_unavailable, summary.n_failures) == (1, 1, 1, 0) and summary.ok
    assert summary.boundary == {"n_boundary_rows": 4, "n_compared": 4, "n_equal": 4, "n_unequal": 0}  # AAA 的 5 / 8 点、CCC 的 47 / 240 点
    assert frame.height == 2 and frame["source"].to_list() == ["rest_backfill"] * 2 and frame["symbol"].to_list() == ["AAA/USDT:USDT"] * 2
    assert [stamp.hour for stamp in frame["open_time"]] == [6, 7]  # 只收严格落在缺口里的行
    assert summary.rows == {"n_rows": 2, "n_off_hour": 0, "n_close_time_off_hour": 0, "n_ohlc_invalid": 0, "n_dup_keys": 0}
    assert summary.n_discarded_in_archive == 0 and summary.n_discarded_outside == 0
    saved = json.loads((Path(summary.snapshot_dir) / "AAAUSDT.json").read_text(encoding="utf-8"))
    assert list(saved) == [str(T0 + 5 * HOUR)] and len(saved[str(T0 + 5 * HOUR)]) == 4  # 原始响应原样落盘（含两端各一根）
    reader = DataExtReader(cfg.root, threads=2)
    assert reader.klines("um_klines_1h", symbols=["AAA/USDT:USDT"]).height == 12
    assert reader.klines("um_klines_1h", symbols=["AAA/USDT:USDT"], include_backfill=False).height == 10
    assert reader.klines("um_klines_1h", symbols=["CCC/USDT:USDT"]).height == 51  # 停牌期间 REST 也没有数据：仍缺 192 小时
    first = backfill_dataset(cfg, client_for(fetch), "um_klines_1h", log=quiet)
    assert first.n_rows_backfilled == 2 and state.calls == 6  # 第一次：三段缺口各一次请求
    again = backfill_dataset(cfg, client_for(fetch), "um_klines_1h", log=quiet)
    assert again.n_rows_backfilled == 2 and state.calls == 6  # 缺口计划的指纹没变：不再发请求
    assert backfill_dataset(cfg, client_for(fetch), "um_klines_1h", log=quiet, force=True).n_rows_backfilled == 2 and state.calls == 9


@pytest.mark.slow
def test_backfill_never_duplicates_a_bar_the_archive_now_holds(tmp_path: Path):
    """缺口表相对分区已经过期（归档里后来补上了 6 点）时：与归档同一根的回补行以归档为准丢弃，读取入口不出重复行。"""
    cfg = make_cfg(tmp_path)
    world(cfg)
    run_quality(cfg, log=quiet, with_panel=False, with_metrics=False)  # 此时 AAA 缺 6 ~ 7 点
    lay_out(cfg, "um_klines_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", [*range(7), *range(8, 12)])})
    build_kline_dataset(cfg, "um_klines_1h", log=quiet, force=True)
    plan = plan_backfill(cfg, "um_klines_1h").filter(pl.col("vision_symbol") == "AAAUSDT")  # 过期的缺口表：仍说 6 ~ 7 点缺
    fetch, _ = fake_rest({"AAAUSDT": list(range(12))})
    summary, frame = fetch_backfill(cfg, client_for(fetch), "um_klines_1h", plan, log=quiet)
    assert (summary.n_rows_backfilled, summary.n_discarded_in_archive, summary.n_gaps_partial, summary.n_gaps_filled) == (1, 1, 1, 0)
    assert summary.rows["n_rows"] == 1 and [stamp.hour for stamp in frame["open_time"]] == [7]
    rows = DataExtReader(cfg.root, threads=2).klines("um_klines_1h", symbols=["AAA/USDT:USDT"])
    assert rows.height == 12 == rows["open_time"].n_unique() and rows.filter(pl.col("source") == "rest_backfill").height == 1


def test_backfill_rows_quality_counts_early_close_times_null_prices_and_duplicate_keys(tmp_path: Path):
    from src.data_ext.build import KLINE_SCHEMA, kline_frame

    def row(hour: int, close_ms: int, open: str = "100", high: str = "110", low: str = "90"):
        return [str(T0 + hour * HOUR), open, high, low, open, "1", str(close_ms), "100", "1", "0.5", "50", "0"]

    frame = kline_frame(
        rest_frame([row(0, T0 + HOUR - 1), row(1, T0 + HOUR + 62_972), row(3, T0 + 4 * HOUR - 1), row(4, T0 + 5 * HOUR - 1, low="")]),
        "BTC/USDT", price_only=False, source="rest_backfill",
    )
    assert backfill_rows_quality(frame, "spot_klines_1h") == {
        "n_rows": 4, "n_off_hour": 0, "n_close_time_off_hour": 1, "n_ohlc_invalid": 1, "n_dup_keys": 0,
    }
    doubled = pl.concat([frame, frame.head(1)], how="vertical")
    assert backfill_rows_quality(doubled, "spot_klines_1h")["n_dup_keys"] == 2
    assert backfill_rows_quality(pl.DataFrame(schema=KLINE_SCHEMA), "um_klines_1h") == {
        "n_rows": 0, "n_off_hour": 0, "n_close_time_off_hour": 0, "n_ohlc_invalid": 0, "n_dup_keys": 0,
    }


def rest_frame(rows: list[list[str]]):
    from src.data_ext.rest import rest_rows_to_frame

    return rest_rows_to_frame(rows)


def test_boundary_check_compares_archive_and_rest_on_the_same_bar(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_klines_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", [0, 1, 3])})
    build_kline_dataset(cfg, "um_klines_1h", log=quiet)
    edges = pl.DataFrame({"vision_symbol": ["AAAUSDT"] * 3, "open_time_ms": [T0, T0 + HOUR, T0 + 3 * HOUR],
                          "open": [100.0, 100.01, 100.03], "high": [101.0, 101.01, 101.03], "low": [99.0, 99.01, 99.03], "close": [100.0, 100.01, 100.03],
                          "volume": [1.0, 1.0, 1.0], "quote_volume": [100.0, 100.01, 100.03], "count": [10, 10, 10],
                          "taker_buy_volume": [0.5, 0.5, 0.5], "taker_buy_quote_volume": [50.0, 50.005, 50.015]})
    assert boundary_check(cfg, "um_klines_1h", edges) == {"n_boundary_rows": 3, "n_compared": 3, "n_equal": 3, "n_unequal": 0}
    edges = edges.with_columns(pl.when(pl.col("open_time_ms") == T0).then(pl.lit(101.0)).otherwise(pl.col("close")).alias("close"))
    assert boundary_check(cfg, "um_klines_1h", edges)["n_unequal"] == 1
    missing = edges.filter(pl.col("open_time_ms") == T0 + 2 * HOUR)  # 归档里没有这一根：不参与比对
    assert boundary_check(cfg, "um_klines_1h", missing) == {"n_boundary_rows": 0, "n_compared": 0, "n_equal": 0, "n_unequal": 0}
    assert boundary_check(cfg, "um_klines_1h", pl.DataFrame())["n_compared"] == 0


MAIN_HOURS = [1, 2, 3, 4, 5, 8, 12]
MAIN_FUNDING = {1: 0.0001, 8: 0.0001, 12: 0.0002}  # 现有面板：1 点 data_ext 没有结算；8 点一致；12 点数值不同；其余小时记空


def funding_zip_hours(symbol: str, hours: list[int], rate: float = 0.0001) -> bytes:
    body = "calc_time,funding_interval_hours,last_funding_rate\n" + "".join(f"{T0 + hour * HOUR},4,{rate}\n" for hour in hours)
    return zipped(body.encode(), f"{symbol}-fundingRate-2020-01.csv")


def main_panel_rows(cfg: DataExtConfig) -> None:
    """在「主仓库」里摆一个现有面板：AAA 的 1 ~ 5 点与 8 点（与 data_ext 相同的值）外加 12 点一根（只有现有面板有）。"""
    rows = []
    for hour in MAIN_HOURS:
        close = 100.0 + 0.01 * hour
        rows.append({"symbol": "AAA/USDT:USDT", "timestamp": at(hour), "open": close, "high": close + 1, "low": close - 1, "close": close,
                     "volume": 1.0, "quote_volume": close, "count": 10, "taker_buy_volume": 0.5, "taker_buy_quote_volume": close / 2,
                     "mark_close": 100.5, "funding_rate": MAIN_FUNDING.get(hour)})
    frame = pl.DataFrame(rows).with_columns(pl.col("count").cast(pl.Int64), pl.col("funding_rate").cast(pl.Float64))
    path = cfg.reference_data("panel", "year=2020", "month=01", "data.parquet")
    path.parent.mkdir(parents=True)
    frame.write_parquet(path)


def hourly_rows(symbol: str, hours: list[int], **overrides) -> pl.DataFrame:
    """读取入口口径的 1H metrics 行（每列取值各不相同，便于逐列比对）；``overrides`` 形如 ``oi_value_usd={10: 7.0}``。"""
    frame = pl.DataFrame({
        "timestamp": [at(hour) for hour in hours], "symbol": symbol,
        **{name: [1.0 * (hour + offset) for hour in hours] for offset, name in enumerate(("oi_contracts", "oi_value_usd", "top_ls_acc_ratio", "top_ls_pos_ratio", "all_ls_acc_ratio", "taker_ls_vol_ratio"), start=1)},
        "n_samples_5m": [12] * len(hours),
    })
    for name, changes in overrides.items():
        frame = frame.with_columns([pl.when(pl.col("timestamp") == at(hour)).then(pl.lit(value)).otherwise(pl.col(name)).alias(name) for hour, value in changes.items()])
    return frame.select([pl.col(name).cast(dtype) for name, dtype in HOURLY_SCHEMA.items()])


def test_metrics_panel_crosscheck_compares_in_the_scope_of_the_existing_panel():
    values = [name for name in HOURLY_SCHEMA if name not in ("timestamp", "symbol")]
    ext = pl.concat([hourly_rows("AAA/USDT:USDT", list(range(5))), hourly_rows("ZZZ/USDT:USDT", [0, 1])])  # ZZZ：现有面板里没有的合约
    assert metrics_panel_crosscheck(ext, hourly_rows("AAA/USDT:USDT", list(range(5)))) == {
        "window": [at(0).isoformat(), at(4).isoformat()], "n_main_rows": 5, "n_main_symbols": 1, "n_ext_rows_same_scope": 5, "n_ext_rows_outside_scope": 2,
        "n_both": 5, "n_only_main": 0, "n_only_ext": 0, "mismatches": dict.fromkeys(values, 0), "null_vs_value": dict.fromkeys(values, 0),
        "max_abs_diff": {}, "rel_diff_median": {}, "n_mismatch_rows": 0, "mismatch_by_month": {}, "only_ext_ranges": [],
        "mismatch_source": None, "only_ext_source": None, "only_main_top": [], "only_ext_top": [], "exact_match": True,
    }
    # 现有面板：缺 2 点与 4 点、多一个 data_ext 没有的 6 点、1 点的持仓量不同、3 点的大户多空比是空值；末行是 6 点，所以比较范围到 6 点为止
    main = pl.concat([hourly_rows("AAA/USDT:USDT", [0, 1, 3], oi_contracts={1: 999.0}, top_ls_pos_ratio={3: None}), hourly_rows("AAA/USDT:USDT", [6])])
    cross = metrics_panel_crosscheck(ext, main)
    assert (cross["window"], cross["n_ext_rows_same_scope"], cross["n_ext_rows_outside_scope"]) == ([at(0).isoformat(), at(6).isoformat()], 5, 2)
    assert (cross["n_both"], cross["n_only_main"], cross["n_only_ext"], cross["n_mismatch_rows"], cross["exact_match"]) == (3, 1, 2, 2, False)
    assert {name: n for name, n in cross["mismatches"].items() if n} == {"oi_contracts": 1, "top_ls_pos_ratio": 1}
    assert cross["null_vs_value"] == {**dict.fromkeys(values, 0), "top_ls_pos_ratio": 1} and cross["max_abs_diff"] == {"oi_contracts": 997.0}
    assert cross["mismatch_by_month"] == {"2020-01": 2} and cross["rel_diff_median"] == {"oi_contracts": 997 / 999}  # 相对差按现有面板的取值
    assert cross["only_ext_ranges"] == [{"symbol": "AAA/USDT:USDT", "first": at(2).isoformat(), "last": at(4).isoformat(), "len": 2}]
    assert cross["only_main_top"] == [{"symbol": "AAA/USDT:USDT", "len": 1}] and cross["only_ext_top"] == [{"symbol": "AAA/USDT:USDT", "len": 2}]
    both_null = hourly_rows("AAA/USDT:USDT", [0, 1], top_ls_pos_ratio={1: None})
    assert metrics_panel_crosscheck(both_null, both_null)["exact_match"]  # 空值对空值算一致
    assert metrics_panel_crosscheck(both_null, hourly_rows("AAA/USDT:USDT", [0, 1]))["mismatches"]["top_ls_pos_ratio"] == 1
    duplicated = pl.concat([hourly_rows("AAA/USDT:USDT", [0]), hourly_rows("AAA/USDT:USDT", [0])])
    for left, right in ((duplicated, hourly_rows("AAA/USDT:USDT", [0])), (hourly_rows("AAA/USDT:USDT", [0]), duplicated)):
        with pytest.raises(AssertionError):  # 重复的键会让全连接的计数失真：直接报错
            metrics_panel_crosscheck(left, right)


def test_panel_crosscheck_compares_every_column_and_never_writes(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    world(cfg)
    main_panel_rows(cfg)
    lay_out(cfg, "um_funding_rate", {("AAAUSDT", "2020-01"): funding_zip_hours("AAAUSDT", [0, 4, 8, 12, 16])})  # 结算落在 0 / 4 / 8 / 12 / 16 点
    build_funding(cfg, log=quiet)
    before = {path: path.stat().st_mtime_ns for path in cfg.reference_data("panel").rglob("*.parquet")}
    con = _qc_connect(cfg.root, 2)
    cross = panel_crosscheck(con, cfg.reference_data("panel"), cfg, at(0), at(0) + timedelta(days=31))
    con.close()
    assert (cross["n_both"], cross["n_only_main"], cross["n_only_ext"]) == (6, 1, 96)  # 共同：1 ~ 5 与 8 点；仅现有面板：12 点；仅 data_ext：其余 96 行
    assert cross["n_mismatch_rows"] == 0 and cross["mm_close"] == 0 and cross["mm_taker_buy_quote_volume"] == 0
    assert cross["only_main_symbols"] == [("AAA/USDT:USDT", 1)]
    assert cross["only_ext_symbols"] == [("CCC/USDT:USDT", 51), ("BBB/USDT:USDT", 41), ("AAA/USDT:USDT", 4)]
    assert (cross["n_main_symbols"], cross["n_ext_symbols"]) == (1, 3) and cross["window"] == [at(0).isoformat(), (at(0) + timedelta(days=31)).isoformat()]
    assert cross["mark"] == {"n_main_with_mark": 7, "n_key_in_ext": 6, "n_equal": 6, "n_mismatch": 0, "n_only_main": 1}
    funding = cross["funding"]
    # 现有面板非零的 3 行：1 点 data_ext 没有结算、12 点数值不同；4 点 data_ext 有结算而现有面板记空
    assert funding["settled_in_same_hour"] == {
        "n_main_nonzero": 3, "n_main_missing_in_ext": 1, "n_main_rate_differs": 1, "n_ext_extra": 1, "n_ext_extra_rest_only": 0, "n_ext_extra_nonzero_rate": 1,
    }
    assert funding["settled_in_previous_hour"] == {
        "n_main_nonzero": 3, "n_main_missing_in_ext": 3, "n_main_rate_differs": 0, "n_ext_extra": 1, "n_ext_extra_rest_only": 0, "n_ext_extra_nonzero_rate": 1,
    }
    assert cross["n_only_ext_backfill"] == 0  # 这个世界里还没有 REST 回补行
    assert before == {path: path.stat().st_mtime_ns for path in cfg.reference_data("panel").rglob("*.parquet")}  # 只读：现有面板一个字节都没动


def full_world(cfg: DataExtConfig) -> None:
    world(cfg)
    lay_out(cfg, "um_premium_index_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", range(10), close=0.0001)})
    lay_out(cfg, "um_index_price_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", range(10), close=100.5),
                                        ("BTCUSDT", "2020-01"): klines_zip("BTCUSDT", range(10), close=100.5),
                                        ("ETHUSDT", "2020-01"): klines_zip("ETHUSDT", range(10), close=100.5)})
    lay_out(cfg, "spot_klines_1h", {("AAAUSDT", "2020-01"): klines_zip("AAAUSDT", range(10))})
    for dataset in ("um_premium_index_1h", "um_index_price_1h", "spot_klines_1h"):
        build_kline_dataset(cfg, dataset, log=quiet)
    lay_out(cfg, "um_funding_rate", {("AAAUSDT", "2020-01"): funding_zip("AAAUSDT", "2020-01", T0, 93)})
    rest_dir = cfg.raw_dir("um_funding_rate") / "rest" / "20200131T000000Z"  # REST 全历史快照：与归档同键，另带结算标记价（最早两次为空）
    write_json_atomic(
        [{"symbol": "AAAUSDT", "fundingTime": T0 + i * 28_800_000, "fundingRate": "0.00010000", "markPrice": "" if i < 2 else "100.50000000",
          "rateType": "Regular"} for i in range(93)],
        rest_dir / "AAAUSDT.json",
    )
    write_json_atomic(
        {"dataset": "um_funding_rate", "as_of": "2020-01-31T00:00:00+00:00", "start_ms": T0, "end_ms": T0 + 93 * 28_800_000, "symbols": ["AAAUSDT"]},
        rest_dir / "snapshot.json",
    )
    build_funding(cfg, log=quiet)
    lay_out(cfg, "metrics_5m", {("AAAUSDT", day): metrics_zip("AAAUSDT", day) for day in ("2020-01-01", "2020-01-02")})
    build_metrics_dataset(cfg, log=quiet)


AUDIT = {
    "n_symbols_audited": 1, "n_panel_rows": 48, "n_rebuilt_rows": 48, "n_raw_rows": 576, "n_files": 2, "exact_match": True,
    "n_only_panel": 0, "n_only_rebuilt": 0, "mismatches": {"oi_contracts": 0}, "oi_move_mean": 0.048, "oi_move_p50": 0.003, "oi_move_p95": 0.02,
    "oi_move_gt1pct_share": 0.15, "taker_within_variance_share": 0.9, "null_rows": {"sum_open_interest": 0},
    "files_next_day_label": 1, "files_without_own_midnight": 1, "rows_off_grid": 0, "n_outside_window": 0, "n_duplicates_removed": 0,
    "lag_correlations": {"AAAUSDT": {"-1": 0.1, "0": 0.6, "1": 0.1}},
}


@pytest.mark.slow
def test_run_quality_and_build_reports_end_to_end(tmp_path: Path, monkeypatch, capsys):
    # 落盘根目录就叫 data_ext/：用法文档里的 DataExtReader("data_ext") 要能在 tmp_path 下原样执行
    cfg = make_cfg(tmp_path / "data_ext", core_start=date(2020, 1, 1))  # 对齐与交叉核对的窗口从核心窗起点算：测试数据在 2020 年
    full_world(cfg)
    main_panel_rows(cfg)
    write_json_atomic(AUDIT, cfg.manifest_dir / "metrics_panel_audit.json")
    # 主仓库现有的 1H metrics 面板：相对读取入口的聚合结果，缺 5 点那一行、10 点的持仓量价值不同、另多一行 data_ext 没有的第三天 0 点
    existing = DataExtReader(cfg.root).metrics_hourly()
    assert existing.height == 48
    panel_path = cfg.reference_data("metrics_panel") / "year=2020" / "month=01" / "part.parquet"
    write_parquet_atomic(pl.concat([
        existing.with_row_index("i").filter(pl.col("i") != 5).drop("i").with_columns(
            pl.when(pl.col("timestamp") == at(10)).then(pl.col("oi_value_usd") + 1.0).otherwise(pl.col("oi_value_usd")).alias("oi_value_usd")),
        existing.filter(pl.col("timestamp") == at(0)).with_columns(pl.col("timestamp") + timedelta(days=2)),
    ]), panel_path)
    digest = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    quality = run_quality(cfg, log=quiet, with_panel=True, with_metrics=True)
    assert set(quality["klines"]) == {"um_klines_1h", "um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h", "spot_klines_1h"}
    assert quality["metrics"]["n_rows"] == 96 and quality["metrics"]["hourly"]["n_rows"] == 48 and quality["funding"]["n_events"] == 93
    mx = quality["metrics"]["panel_crosscheck"]
    assert (mx["n_main_rows"], mx["n_ext_rows_same_scope"], mx["n_ext_rows_outside_scope"], mx["n_both"], mx["n_only_main"], mx["n_only_ext"]) == (48, 48, 0, 47, 1, 1)
    assert (mx["n_mismatch_rows"], mx["exact_match"], mx["window"]) == (1, False, [at(0).isoformat(), at(48).isoformat()])
    assert {name: n for name, n in mx["mismatches"].items() if n} == {"oi_value_usd": 1} and mx["max_abs_diff"] == {"oi_value_usd": 1.0}
    assert mx["only_main_top"] == [{"symbol": "AAA/USDT:USDT", "len": 1}] and mx["only_ext_top"] == [{"symbol": "AAA/USDT:USDT", "len": 1}]
    assert hashlib.sha256(panel_path.read_bytes()).hexdigest() == digest  # 只读：现有 metrics 面板一个字节都没动
    assert run_quality(cfg, log=quiet, with_panel=False, with_metrics=True)["metrics"]["panel_crosscheck"] is None
    assert quality["funding"]["mark_price_first"] == at(16) and quality["funding"]["n_rest_matched"] == 93  # 最早两次结算 REST 没有标记价
    assert {row["series"] for row in quality["alignment"]["by_series"]} == {"um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h"}
    assert quality["panel_crosscheck"]["n_both"] == 6
    folder = cfg.manifest_dir / "quality"
    assert (folder / "symbol_lifecycle.parquet").exists() and (folder / "series_alignment.parquet").exists() and (folder / "metrics_5m_columns.parquet").exists()
    lifecycle = pl.read_parquet(folder / "symbol_lifecycle.parquet").filter(pl.col("vision_symbol") == "BBBUSDT").row(0, named=True)
    assert lifecycle["klines_last_valid"] == at(2) and lifecycle["klines_last_row"] == at(40) and lifecycle["exchange_status"] is None
    fetch, _ = fake_rest({"AAAUSDT": list(range(12))})
    result = build_reports(cfg, client=client_for(fetch), log=quiet, with_metrics=True)
    assert set(result["statuses"].values()) == {"已完整下载并验证"} and result["backfill"]["um_klines_1h"]["n_rows_backfilled"] == 2
    # 回补前后的全市场同步缺口：AAA 的 2 小时被 REST 补上，CCC 停牌的 192 小时 REST 也没有
    k = result["klines"]["um_klines_1h"]
    assert (k["n_hours_coverage_below_98pct"], k["n_hours_coverage_below_98pct_after_backfill"]) == (194, 192)
    assert [row["hours"] for row in k["coverage_episodes_after_backfill"]] == [192]
    assert result["panel_crosscheck"]["n_only_ext_backfill"] == 0  # 交叉核对先于回补运行：此刻还没有回补行
    reports = cfg.reports_dir
    for name in ("DATA_COVERAGE_REPORT.md", "DATA_QUALITY_REPORT.md", "USAGE_FOR_RESEARCH_AGENT.md", "data_coverage.json", "data_quality.json"):
        assert (reports / name).exists() and (reports / name).stat().st_size < 2_000_000, name  # reports/ 下只有汇总
    coverage = (reports / "DATA_COVERAGE_REPORT.md").read_text(encoding="utf-8")
    quality_text = (reports / "DATA_QUALITY_REPORT.md").read_text(encoding="utf-8")
    usage = (reports / "USAGE_FOR_RESEARCH_AGENT.md").read_text(encoding="utf-8")
    assert coverage.count("当前状态：已完整下载并验证") == 7  # 七个数据集各一次
    for status in STATUSES:
        assert f"| {status} |" in coverage  # 六种口径在口径表里都列出来
    assert "rest_backfill" in quality_text and "逐键逐列完全一致" in quality_text and "中位数 0.30%" in quality_text
    # data_ext 自己的 5 分钟归档经读取入口聚合后与现有 metrics 面板的交叉核对：摘要一句、第 7 节的展开表、第 8 节的结论、用法文档里的一句
    assert "data_ext 自己下载的 5 分钟归档经读取入口聚合成 1H 后" in quality_text and "仅一方有的键（按合约）" in quality_text
    assert "AAA/USDT:USDT | 1 | 1" in quality_text and "弄清楚下面的原因之前，不要整段拿它替代现有面板" in quality_text
    assert "差异不能由「归档被重写」或「主仓库缺文件」解释" in quality_text  # 这个世界里主仓库没有 data/metrics_raw
    assert "即现有面板的输入" in quality_text and "真实数据核对：data_ext 自己下载的归档经它聚合后" in usage
    assert "换用 data_ext **独立下载、独立解析**" in quality_text
    # 覆盖报告的归档更新检测：这个世界的状态库没记内容身份（--verify 才补）
    assert ("归档更新检测：已下载的 2 个归档里 0 个按内容记了身份（与桶里 ETag 的 MD5 一致），其余 2 个还没记（运行 ``ingest.py --verify`` 补上）；"
            "**其中 0 个在下载之后又被 Binance 重写**，本地就是桶里的当前版本。") in coverage
    assert re.search(r"清洗后分区：[\d,]+ 个（按标签所在月 / 标的）；构建失败 [\da-z/,]+、待下载 [\da-z/,]+。", coverage), [line for line in coverage.splitlines() if "清洗后分区：" in line]
    assert "清洗后分区：月度归档 n/a" not in coverage  # metrics 不写「月度归档 n/a 个」
    assert "归档的修改时间：0 个" in coverage and "历史归档不是发布后就不变的" in coverage
    assert "最后有效 K 线" in quality_text and "BBB/USDT:USDT" in quality_text and "已下架取不到" in quality_text
    assert "2026-12 之后的前向数据" in usage and "只能依赖共享底座" in usage
    # 结算标记价的起点在质检汇总里是 datetime：覆盖报告的不可得清单与用法说明都要能把它格式化成日期（真实数据上崩过）
    assert "在 2020-01-01 之前为空" in coverage and "2020-01-01 起才有，更早为空" in usage
    # 用法文档里的每一段代码按顺序在同一个命名空间里执行（这里的数据在 2020 年，示例取的是 2024 年：结果为空，但每一步都能跑）
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for block in re.findall(r"```python\n(.*?)```", usage, flags=re.S):
        exec(block, namespace)  # noqa: S102
    assert not capsys.readouterr().err and namespace["bars"].height == 0 and namespace["known"].height == 0
    assert namespace["changes"].height == 0 and namespace["with_backfill"].height == 0 and namespace["lifecycle"].height == 5


@pytest.mark.slow
def test_coverage_marks_unfinished_downloads_honestly(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    full_world(cfg)
    registry = pl.read_parquet(cfg.manifest_dir / "symbols.parquet")
    rows = [{"dataset": "metrics_5m", "symbol": "ZZZUSDT", "period": "2020-01-03", "key": "data/futures/um/daily/metrics/ZZZUSDT/ZZZUSDT-metrics-2020-01-03.zip",
             "size": 10, "last_modified": None, "has_checksum": True, "etag_md5": None},
            {"dataset": "metrics_5m", "symbol": "ZZZUSDT", "period": "2020-01-04", "key": "data/futures/um/daily/metrics/ZZZUSDT/ZZZUSDT-metrics-2020-01-04.zip",
             "size": 10, "last_modified": None, "has_checksum": True, "etag_md5": None}]
    manifest = pl.concat([load_manifest(cfg, "metrics_5m"), pl.DataFrame(rows, schema=MANIFEST_SCHEMA)], how="vertical")
    save_universe(cfg, Universe(registry, {"metrics_5m": manifest}, {}))
    StateStore(cfg.state_path).upsert("metrics_5m", [{"key": rows[1]["key"], "status": "failed"}])
    run_quality(cfg, log=quiet, with_panel=False, with_metrics=True)
    coverage = collect_coverage(cfg, {"klines": {}, "metrics": None, "funding": None}, {})
    metrics = coverage["datasets"]["metrics_5m"]
    assert (metrics["window"]["n_unprocessed"], metrics["window"]["n_failed"]) == (1, 1) and metrics["status"] == STATUS_PARTIAL
    assert coverage["datasets"]["um_klines_1h"]["status"] == STATUS_PARTIAL  # 归档都在、但没传质检结果：不能写成「已验证」
    StateStore(cfg.state_path).upsert("metrics_5m", [{"key": rows[1]["key"], "status": "ok"}])
    assert collect_coverage(cfg, {"klines": {}, "metrics": None, "funding": None}, {})["datasets"]["metrics_5m"]["status"] == STATUS_DOWNLOADING
    StateStore(cfg.state_path).upsert("metrics_5m", [{"key": rows[0]["key"], "status": "missing"}])
    metrics = collect_coverage(cfg, {"klines": {}, "metrics": None, "funding": None}, {})["datasets"]["metrics_5m"]
    assert (metrics["window"]["n_ok"], metrics["window"]["n_missing"]) == (3, 1) and metrics["status"] == STATUS_PARTIAL  # 列得出但取不到 ≠ 已完整下载
    text = "\n".join(render_coverage(coverage))
    check_markdown(text)
    assert "| **metrics_5m** |" in text and "| 正在下载 |" in text and "| 已部分下载 |" in text


def test_check_markdown_rejects_broken_tables_and_unknown_statuses():
    check_markdown("| a | b |\n| --- | --- |\n| 1 | 2 |\n\n正文\n\n```python\nx = 1\n```\n")
    with pytest.raises(AssertionError, match="围栏"):
        check_markdown("```python\nx = 1\n")
    with pytest.raises(AssertionError, match="列数"):
        check_markdown("| a | b |\n| --- | --- |\n| 1 |\n")
    with pytest.raises(AssertionError, match="状态口径"):
        check_markdown("**当前状态：接口能通**")
    assert _table(["a", "b"], [["x|y", 1]]) == ["| a | b |", "| --- | --- |", "| x/y | 1 |"]  # 单元格里的竖线会拆表
    with pytest.raises(ValueError, match="列数"):
        _table(["a", "b"], [[1, 2, 3]])


def five_minute_zip(symbol: str, day: str, shift: int) -> bytes:
    """一个日度 metrics 归档：5 分钟整点的 288 个样本，第 i 个样本的持仓量 = 100 + i；``shift`` = 1 时取值整体错后一格（标签 i 配样本 i−1）。"""
    start = T0 + (date.fromisoformat(day) - date(2020, 1, 1)).days * 86_400_000
    lines = []
    for i in range(288):
        clock = datetime.fromtimestamp((start + i * 300_000) / 1000, tz=UTC).strftime("%H:%M:%S")
        value = 100 + i - shift
        lines.append(f"{day} {clock},{symbol},{value},{value * 50},1.2,1.3,1.4,0.5\n")
    return zipped(METRICS_HEADER + ("\n" + "".join(lines)).encode(), f"{symbol}-metrics-{day}.csv")


def relist(cfg: DataExtConfig, dataset: str, stamps: dict[tuple[str, str], str | None], etags: dict[str, str] | None = None) -> None:
    """给合成清单补上归档桶里的最后修改时间与 ETag（``lay_out`` 写的都是空）。"""
    manifest = load_manifest(cfg, dataset).drop("last_modified")
    extra = pl.DataFrame({"symbol": [s for s, _ in stamps], "period": [p for _, p in stamps], "last_modified": [v for v in stamps.values()]})
    manifest = manifest.join(extra, on=["symbol", "period"], how="left")
    if etags:
        manifest = manifest.with_columns(pl.col("key").replace_strict(etags, default=None).alias("etag_md5"))
    save_universe(cfg, Universe(load_registry(cfg), {dataset: manifest}, {}))


def test_metrics_crosscheck_attributes_differences_to_rewritten_and_missing_raw_archives(tmp_path: Path):
    cfg = make_cfg(tmp_path / "data_ext", core_start=date(2020, 1, 1))
    # data_ext（= 归档桶当前版本）：三天；01-02 是「取值错后一格」的重写版
    lay_out(cfg, "metrics_5m", {("AAAUSDT", day): five_minute_zip("AAAUSDT", day, 1 if day == "2020-01-02" else 0)
                                for day in ("2020-01-01", "2020-01-02", "2020-01-03")})
    relist(cfg, "metrics_5m", {("AAAUSDT", "2020-01-01"): "2020-01-02T06:00:00.000Z", ("AAAUSDT", "2020-01-02"): "2020-01-03T06:00:00.000Z",
                               ("AAAUSDT", "2020-01-03"): "2020-01-04T06:00:00.000Z"})
    build_metrics_dataset(cfg, log=quiet)
    # 主仓库 2020-01-03 00:00 下载的原始归档：01-01 相同、01-02 是重写之前的版本、01-03 没下载到
    main_raw = cfg.reference_data("metrics_raw", "raw") / "AAAUSDT"
    main_raw.mkdir(parents=True)
    for day in ("2020-01-01", "2020-01-02"):
        (main_raw / f"AAAUSDT-metrics-{day}.zip").write_bytes(five_minute_zip("AAAUSDT", day, 0))
    fetched = datetime(2020, 1, 3, tzinfo=UTC).timestamp()
    for path in main_raw.glob("*.zip"):
        os.utime(path, (fetched, fetched))
    # 现有面板 = 旧版本按锁定规则聚合的结果（每小时的最后一个样本：持仓量 100 + 12h + 11）；主仓库缺 01-03，所以没有那一天；末行在 01-04
    stamps = [at(h) for h in range(48)] + [at(72)]
    last = [100 + 12 * (h % 24) + 11 for h in range(48)] + [111]
    main = pl.DataFrame({
        "timestamp": stamps, "symbol": "AAA/USDT:USDT", "oi_contracts": last, "oi_value_usd": [value * 50 for value in last],
        "top_ls_acc_ratio": [1.2] * 49, "top_ls_pos_ratio": [1.3] * 49, "all_ls_acc_ratio": [1.4] * 49, "taker_ls_vol_ratio": [0.5] * 49,
        "n_samples_5m": [12] * 49,
    }).select([pl.col(name).cast(dtype) for name, dtype in HOURLY_SCHEMA.items()])
    found = metrics_raw_provenance(cfg, main)
    assert found is not None
    provenance, source = found
    assert (provenance["n_main_files"], provenance["n_listed"], provenance["n_both"], provenance["n_main_missing"], provenance["n_ext_missing"]) == (2, 3, 2, 1, 0)
    assert (provenance["n_rewritten_after_main"], provenance["rewritten_days"], provenance["rewritten_by_month"]) == (1, ["2020-01-02", "2020-01-02"], {"2020-01": 1})
    assert provenance["rewritten_last_modified"] == ["2020-01-03T06:00:00.000Z"] * 2
    assert provenance["rewrite_kind"] == {"values shifted one step later": 1} and provenance["n_classified"] == 1
    assert provenance["main_downloaded"] == ["2020-01-03T00:00:00+00:00"] * 2 and provenance["main_missing_by_month"] == {"2020-01": 1}
    assert provenance["main_missing_top"] == [{"symbol": "AAAUSDT", "len": 1}]
    # 主仓库缺的 01-03 是一整天的数据（288 行）：不是占位快照
    assert (provenance["n_main_missing_classified"], provenance["n_main_missing_placeholder"], provenance["n_main_missing_with_data"]) == (1, 0, 1)
    assert provenance["main_missing_with_data_top"] == [{"symbol": "AAAUSDT", "len": 1, "first": "2020-01-03", "last": "2020-01-03"}]
    cross = metrics_panel_crosscheck(DataExtReader(cfg.root).metrics_hourly(), main, source)
    # 01-02 的 24 个小时：重写后「小时内最后一个样本」换成了前一个快照；01-03 的 24 个小时只有 data_ext 有（主仓库缺文件）
    assert (cross["n_both"], cross["n_mismatch_rows"], cross["n_only_main"], cross["n_only_ext"], cross["exact_match"]) == (48, 24, 1, 24, False)
    assert cross["mismatch_by_month"] == {"2020-01": 24} and {k: v for k, v in cross["mismatches"].items() if v} == {"oi_contracts": 24, "oi_value_usd": 24}
    median = pl.Series([1 / (111 + 12 * h) for h in range(24)]).quantile(0.5)  # 24 个相对差 1 / (111 + 12h) 的中位数
    assert cross["rel_diff_median"]["oi_contracts"] == pytest.approx(median) and cross["max_abs_diff"] == {"oi_contracts": 1.0, "oi_value_usd": 50.0}
    assert cross["mismatch_source"] == {"rewritten": 24} and cross["only_ext_source"] == {"rewritten+missing": 1, "missing": 23}
    assert cross["only_ext_ranges"] == [{"symbol": "AAA/USDT:USDT", "first": at(48).isoformat(), "last": at(71).isoformat(), "len": 24}]
    mx = {**cross, "provenance": provenance}
    details = "\n".join(_render_metrics_cross_details(mx))
    assert "取值整体错后一格" in details and "Binance 在主仓库下载之后重写了这些历史归档" in details and "主仓库缺 1 个" in details
    assert "真有数据的是 1 个（AAAUSDT 1 个（2020-01-03 ~ 2020-01-03））" in details
    assert "| 2020-01 | 24 |" in details and "不一致的 24 行里 24 行、仅 data_ext 有的 24 行里 24 行" in details
    verdict = " ".join(_render_metrics_verdict(mx))
    assert "另有 1 个日度归档主仓库当初没有下载到（其中真有数据的是 1 个）" in verdict  # 这场测试里没有占位快照
    assert "差异的来源在**数据源**" in verdict and "重写前后哪一版为准没有免费渠道可以判定" in verdict and "没有对不上的行" in verdict
    assert "2020-01-02 ~ 2020-01-02 这一段有一部分小时的 1H 取值与现有面板不同" in verdict and f"持仓量相对差中位数 {100 * median:.3f}%" in verdict
    assert "现有面板缺的 24 个小时（AAA/USDT:USDT 2020-01-03 ~ 2020-01-03）可以直接从读取入口取" in verdict
    # 清单里没有修改时间（判断不了是否被重写）→ 不算重写；01-02 的差异归不了因
    relist(cfg, "metrics_5m", {("AAAUSDT", "2020-01-02"): None})
    provenance2, source2 = metrics_raw_provenance(cfg, main)
    assert provenance2["n_rewritten_after_main"] == 0 and provenance2["rewrite_kind"] == {}
    cross2 = metrics_panel_crosscheck(DataExtReader(cfg.root).metrics_hourly(), main, source2)
    assert cross2["mismatch_source"] == {"unattributed": 24} and cross2["only_ext_source"] == {"missing": 24}
    verdict2 = " ".join(_render_metrics_verdict({**cross2, "provenance": provenance2}))
    assert "按原始文件归因后仍有 24 行对不上，需要另行核查" in verdict2 and "(2)" not in verdict2 and not verdict2.endswith("。。")


def test_metrics_raw_provenance_only_counts_the_contracts_the_main_repo_downloaded(tmp_path: Path):
    cfg = make_cfg(tmp_path / "data_ext", core_start=date(2020, 1, 1))
    placeholder = zipped(METRICS_HEADER + b"\n2020-01-03 02:00:00,AAAUSDT,0E-16,0E-16,0.31,,,\n", "AAAUSDT-metrics-2020-01-03.csv")
    days = {("AAAUSDT", "2020-01-01"): five_minute_zip("AAAUSDT", "2020-01-01", 0), ("AAAUSDT", "2020-01-02"): five_minute_zip("AAAUSDT", "2020-01-02", 0),
            ("AAAUSDT", "2020-01-03"): placeholder, ("BBBUSDT", "2020-01-01"): five_minute_zip("BBBUSDT", "2020-01-01", 0)}
    lay_out(cfg, "metrics_5m", days)
    main_raw = cfg.reference_data("metrics_raw", "raw") / "AAAUSDT"
    main_raw.mkdir(parents=True)
    (main_raw / "AAAUSDT-metrics-2020-01-01.zip").write_bytes(days[("AAAUSDT", "2020-01-01")])
    found = metrics_raw_provenance(cfg, pl.DataFrame({"timestamp": [at(0), at(2 * 1440 + 5)], "symbol": ["AAA/USDT:USDT"] * 2}))
    assert found is not None
    provenance, source = found
    assert (provenance["n_main_files"], provenance["n_symbols_main"], provenance["n_listed"], provenance["n_main_missing"], provenance["n_ext_missing"]) == (1, 1, 3, 2, 0)
    assert provenance["n_listed_outside_scope"] == 1 and source["missing"] == {("AAAUSDT", "2020-01-02"), ("AAAUSDT", "2020-01-03")}  # BBB 那一天不算主仓库缺
    # 缺的两个：01-02 是一整天的数据，01-03 是只有 1 行、持仓量为 0 的占位快照
    assert (provenance["n_main_missing_classified"], provenance["n_main_missing_placeholder"], provenance["n_main_missing_with_data"]) == (2, 1, 1)
    assert (provenance["n_placeholder_oi_zero"], provenance["n_placeholder_after_last_bar"]) == (1, None)  # 这场测试里没有 K 线生命周期表
    details = "\n".join(_render_metrics_provenance(provenance, {"n_mismatch_rows": 0, "n_only_ext": 0}))
    assert "日度归档（1 个合约）" in details and "其余合约在同一时间范围里还有 1 个归档" in details
    assert "**1 个是下架之后的占位快照**（每天只有 1 ~ 3 行、持仓量为 0 的日度文件）；一天里不止 3 行、真有数据的是 1 个" in details


@pytest.mark.slow
def test_coverage_reports_rewritten_archives_and_late_modifications(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    full_world(cfg)  # collect_coverage 会读全部数据集的清单
    stamps = {("AAAUSDT", "2020-01"): "2020-02-02T00:00:00.000Z",  # 次日就定稿
              ("BBBUSDT", "2020-01"): "2026-12-01T00:00:00.000Z",  # 到 2026-12 还被重写过
              ("CCCUSDT", "2020-01"): None}
    etags = {path.parent.name: (hashlib.md5(path.read_bytes()).hexdigest(), path.stat().st_size)  # noqa: S324 - 与清单里的 ETag 比对
             for path in cfg.raw_dir("um_klines_1h").glob("*/*-1h-2020-01.zip")}
    assert len(etags) == 3
    relist(cfg, "um_klines_1h", stamps, etags={archive_key("um_klines_1h", symbol, "2020-01"): etags[symbol][0] for symbol in etags})
    state = StateStore(cfg.state_path)
    state.upsert("um_klines_1h", [{"key": archive_key("um_klines_1h", symbol, "2020-01"), "status": "ok", "size": etags[symbol][1], "etag": etags[symbol][0]}
                                  for symbol in etags])
    quality = {"klines": {}, "funding": None}
    dataset = collect_coverage(cfg, quality, {})["datasets"]["um_klines_1h"]
    assert (dataset["window"]["n_identity_known"], dataset["window"]["n_bucket_updated"]) == (3, 0)  # 本地内容身份与清单里的 ETag 一致
    assert (dataset["rewrites"]["n_listed"], dataset["rewrites"]["n_late_modified"], dataset["rewrites"]["late_by_period"]) == (3, 1, {"2020-01": 1})
    assert (dataset["rewrites"]["late_modified_min"], dataset["rewrites"]["late_modified_max"]) == ("2026-12-01", "2026-12-01")
    text = "\n".join(render_coverage(collect_coverage(cfg, quality, {})))
    assert ("归档更新检测：已下载的 3 个归档里 3 个按内容记了身份（与桶里 ETag 的 MD5 一致）；**其中 0 个在下载之后又被 Binance 重写**，"
            "本地就是桶里的当前版本。") in text
    assert ("归档的修改时间：1 个（33.3%）归档在所属周期结束 2 天之后还被修改过（修改日期 2026-12-01 ~ 2026-12-01；"
            "最多的几个周期：2020-01 1）。交易所会批量重写历史数据。") in text
    # Binance 重写了 AAA 那份：清单里的 ETag 变了，状态库里还是下载当时的内容身份 → 认得出
    state.set_etag("um_klines_1h", [(archive_key("um_klines_1h", "AAAUSDT", "2020-01"), "0" * 32)])
    dataset = collect_coverage(cfg, quality, {})["datasets"]["um_klines_1h"]
    assert (dataset["window"]["n_identity_known"], dataset["window"]["n_bucket_updated"]) == (3, 1)
    text = "\n".join(render_coverage(collect_coverage(cfg, quality, {})))
    assert ("**其中 1 个在下载之后又被 Binance 重写**，本地不是桶里的最新版本（运行 ``ingest.py --refresh-updated`` 才会更新，"
            "更新会改变历史取值）。") in text
    state.close()
