"""data_ext 质检与归档空洞回补：逐标的缺口 / 冻结 / 停牌、逐小时覆盖、与现有面板的交叉核对、REST 回补与读取入口并入回补行。"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import polars as pl
import pytest

from src.data_ext.backfill import backfill_dataset, boundary_check, fetch_backfill, plan_backfill
from src.data_ext.build import build_kline_dataset, build_metrics_dataset
from src.data_ext.config import DataExtConfig
from src.data_ext.discover import MANIFEST_SCHEMA, Universe, load_manifest, save_universe
from src.data_ext.funding import build_funding
from src.data_ext.http import Response
from src.data_ext.quality import (
    _qc_connect, coverage_episodes, funding_quality, hourly_oi_quality, kline_quality, market_coverage, panel_crosscheck,
    run_quality,
)
from src.data_ext.reader import HOURLY_SCHEMA, DataExtReader
from src.data_ext.report import STATUSES, STATUS_DOWNLOADING, STATUS_PARTIAL, _table, build_reports, check_markdown, collect_coverage, render_coverage
from src.data_ext.state import StateStore
from src.data_ext.util import write_json_atomic
from test_data_ext_build import HOUR, T0, lay_out
from test_data_ext_funding import BTC, anomalies_by_hour, archive, hours
from test_data_ext_funding import combine_events as combine
from test_data_ext_funding import funding_zip
from test_data_ext_ingest import make_cfg, metrics_zip
from test_data_ext_parsers import KLINE_HEADER, zipped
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
    table, hourly, gaps, frozen = kline_quality(con, "um_klines_1h", cfg.dataset_dir("um_klines_1h"))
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
    assert funding["settled_in_same_hour"] == {"n_main_nonzero": 3, "n_main_missing_in_ext": 1, "n_main_rate_differs": 1, "n_ext_extra": 1, "n_ext_extra_rest_only": 0}
    assert funding["settled_in_previous_hour"] == {"n_main_nonzero": 3, "n_main_missing_in_ext": 3, "n_main_rate_differs": 0, "n_ext_extra": 1, "n_ext_extra_rest_only": 0}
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


def test_run_quality_and_build_reports_end_to_end(tmp_path: Path, monkeypatch, capsys):
    # 落盘根目录就叫 data_ext/：用法文档里的 DataExtReader("data_ext") 要能在 tmp_path 下原样执行
    cfg = make_cfg(tmp_path / "data_ext", core_start=date(2020, 1, 1))  # 对齐与交叉核对的窗口从核心窗起点算：测试数据在 2020 年
    full_world(cfg)
    main_panel_rows(cfg)
    write_json_atomic(AUDIT, cfg.manifest_dir / "metrics_panel_audit.json")
    quality = run_quality(cfg, log=quiet, with_panel=True, with_metrics=True)
    assert set(quality["klines"]) == {"um_klines_1h", "um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h", "spot_klines_1h"}
    assert quality["metrics"]["n_rows"] == 96 and quality["metrics"]["hourly"]["n_rows"] == 48 and quality["funding"]["n_events"] == 93
    assert {row["series"] for row in quality["alignment"]["by_series"]} == {"um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h"}
    assert quality["panel_crosscheck"]["n_both"] == 6
    folder = cfg.manifest_dir / "quality"
    assert (folder / "symbol_lifecycle.parquet").exists() and (folder / "series_alignment.parquet").exists() and (folder / "metrics_5m_columns.parquet").exists()
    lifecycle = pl.read_parquet(folder / "symbol_lifecycle.parquet").filter(pl.col("vision_symbol") == "BBBUSDT").row(0, named=True)
    assert lifecycle["klines_last_valid"] == at(2) and lifecycle["klines_last_row"] == at(40) and lifecycle["exchange_status"] is None
    fetch, _ = fake_rest({"AAAUSDT": list(range(12))})
    result = build_reports(cfg, client=client_for(fetch), log=quiet, with_metrics=True)
    assert set(result["statuses"].values()) == {"已完整下载并验证"} and result["backfill"]["um_klines_1h"]["n_rows_backfilled"] == 2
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
    assert "最后有效 K 线" in quality_text and "BBB/USDT:USDT" in quality_text and "已下架取不到" in quality_text
    assert "2026-12 之后的前向数据" in usage and "只能依赖共享底座" in usage
    # 用法文档里的每一段代码按顺序在同一个命名空间里执行（这里的数据在 2020 年，示例取的是 2024 年：结果为空，但每一步都能跑）
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for block in re.findall(r"```python\n(.*?)```", usage, flags=re.S):
        exec(block, namespace)  # noqa: S102
    assert not capsys.readouterr().err and namespace["bars"].height == 0 and namespace["known"].height == 0
    assert namespace["changes"].height == 0 and namespace["with_backfill"].height == 0 and namespace["lifecycle"].height == 5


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
