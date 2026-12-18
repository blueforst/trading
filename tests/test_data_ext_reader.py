"""data_ext 只读读取入口：取窗 / as_of / 标的解析、严格因果的 1H metrics 聚合（手算样例 + 零泄露扰动）、资金费率表。"""
from __future__ import annotations

from datetime import date, timedelta, datetime, timezone

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.data_ext.funding import build_funding, output_path
from src.data_ext.parsers import METRIC_COLUMNS
from src.data_ext.reader import HOURLY_SCHEMA, DataExtReader, aggregate_metrics_hourly
from src.data_ext.build import KLINE_SCHEMA, build_kline_dataset, build_metrics_dataset
from test_data_ext_build import BTC, ETH, HOUR, T0, kline_zip, lay_out, ms
from test_data_ext_funding import funding_zip
from test_data_ext_ingest import make_cfg, metrics_zip

UTC = timezone.utc
START = datetime(2020, 1, 1, tzinfo=UTC)


def at(minutes: int) -> datetime:
    return START + timedelta(minutes=minutes)


def five(symbol: str, minute: int, day: int, row: int, oi, value, top_acc, top_pos, all_acc, taker) -> dict:
    record = dict.fromkeys(METRIC_COLUMNS)
    record.update(zip(METRIC_COLUMNS, (oi, value, top_acc, top_pos, all_acc, taker), strict=True))
    return {"symbol": symbol, "create_time": at(minute), "file_day": date(2020, 1, day), "row_in_file": row, **record}


SAMPLES = [
    five(BTC, 0, 1, 0, 100, 5000, 1.1, 1.2, 1.3, 0.9),
    five(BTC, 5, 1, 1, 0, None, None, None, None, 1.0),  # 持仓量为 0 = 无效（不是 0）
    five(BTC, 10, 1, 2, 102, 5100, 1.15, None, 1.35, 1.1),
    five(BTC, 55, 1, 11, 0, None, None, None, None, 0.7),  # 同一 create_time 出现在两个日度文件里：有效列更多的那行胜出
    five(BTC, 55, 2, 0, 104, 5300, 1.2, 1.4, 1.25, 0.7),
    five(BTC, 58, 2, 11, 999, 9999, 9, 9, 9, 9),  # [H:00, H:55] 之外：不属于任何小时
    five(BTC, 60, 2, 12, 200, 8000, 2.0, 2.0, 2.0, 1.5),  # (H+1):00 整的样本归下一小时
    five(ETH, 55, 1, 11, 104, 5300, 1.2, 1.4, 1.25, 0.7),  # 有效列一样多：靠后的文件 / 行号胜出
    five(ETH, 55, 2, 0, 105, 5300, 1.2, 1.4, 1.25, 0.7),
]


def test_hourly_metrics_match_a_hand_computed_example():
    hourly, stats = aggregate_metrics_hourly(pl.DataFrame(SAMPLES, schema=schema_of_metrics()))
    assert hourly.schema == HOURLY_SCHEMA and stats == {"n_raw_rows": 9, "n_outside_window": 1, "n_duplicates_removed": 2}
    assert hourly["timestamp"].to_list() == [at(0), at(60), at(0)] and hourly["symbol"].to_list() == [BTC, BTC, ETH]
    btc, btc_next, eth = hourly.row(0), hourly.row(1), hourly.row(2)
    # 每列取窗口内最后一个有效值（00:55 那行），主动买卖比取有效值的均值 (0.9 + 1.0 + 1.1 + 0.7) / 4；
    # n 是持仓量有效的样本数：00:00、00:10、00:55 三条（00:05 那条的 0 不算）
    assert btc[2:8] == pytest.approx((104, 5300, 1.2, 1.4, 1.25, 0.925)) and btc[8] == 3
    assert btc_next[2:8] == pytest.approx((200, 8000, 2.0, 2.0, 2.0, 1.5)) and btc_next[8] == 1
    assert eth[2] == 105 and eth[8] == 1
    empty, zero = aggregate_metrics_hourly(pl.DataFrame(SAMPLES[:1], schema=schema_of_metrics()).filter(pl.lit(False)))
    assert empty.height == 0 and empty.schema == HOURLY_SCHEMA and zero == {"n_raw_rows": 0, "n_outside_window": 0, "n_duplicates_removed": 0}


def schema_of_metrics():
    from src.data_ext.reader import METRICS_SCHEMA

    return METRICS_SCHEMA


def test_hourly_metrics_never_use_samples_at_or_after_the_decision_time():
    """决策时刻 ``H+1:00``：把这一刻及之后的样本全部篡改（含把缺失改成有值）并追加新行，之前的小时必须逐元素不变。"""
    decision = at(120)
    base = pl.DataFrame(SAMPLES[:7], schema=schema_of_metrics()).sort("create_time")
    poisoned = base.with_columns(
        [pl.when(pl.col("create_time") >= decision).then(pl.col(name).fill_null(5.0) * 10 + 7).otherwise(pl.col(name)).alias(name)
         for name in METRIC_COLUMNS]
    )
    extra = [five(BTC, 120 + 5 * i, 2, 20 + i, 7, 7, 7, 7, 7, 7) for i in range(12)]
    poisoned = pl.concat([poisoned, pl.DataFrame(extra, schema=schema_of_metrics())], how="vertical")
    before = aggregate_metrics_hourly(base)[0].filter(pl.col("timestamp") < decision)
    after = aggregate_metrics_hourly(poisoned)[0].filter(pl.col("timestamp") < decision)
    assert before.height == 2 and after.height == 2
    assert_frame_equal(before, after)  # 误差为 0


@pytest.mark.slow
def test_reader_klines_window_as_of_and_symbol_lookup(tmp_path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_klines_1h", {("BTCUSDT", "2020-01"): kline_zip("BTCUSDT", "2020-01", [T0 + i * HOUR for i in range(48)]),
                                  ("ETHUSDT", "2020-01"): kline_zip("ETHUSDT", "2020-01", [T0 + i * HOUR for i in range(24)])})
    build_kline_dataset(cfg, "um_klines_1h", log=lambda message: None)
    reader = DataExtReader(cfg.root, threads=2)
    assert reader.available == ["um_klines_1h"] and reader.registry().height == 2
    everything = reader.klines("um_klines_1h")
    assert everything.schema == KLINE_SCHEMA and everything.height == 72 and everything["open_time"].is_sorted()
    window = reader.klines("um_klines_1h", start="2020-01-01T06:00:00+00:00", end=date(2020, 1, 1), symbols=["ETH/USDT:USDT"],
                           columns=["symbol", "open_time", "close"])
    assert window.columns == ["symbol", "open_time", "close"] and window.height == 18
    assert ms(window["open_time"]) == [T0 + i * HOUR for i in range(6, 24)]
    as_of = reader.klines("um_klines_1h", symbols=["BTCUSDT"], as_of="2020-01-01T05:00:00+00:00")  # 归档目录名也可以
    assert ms(as_of["open_time"]) == [T0 + i * HOUR for i in range(5)]  # 05:00 开盘的那根要到 06:00 才收盘
    empty = reader.klines("um_klines_1h", start="2030-01-01", end="2030-01-02")
    assert empty.height == 0 and empty.schema == KLINE_SCHEMA
    # 文件在、但筛选后一行都不剩：仍要返回带 Schema 的空表，而不是报错
    nothing = reader.klines("um_klines_1h", start="2020-01-02", end="2020-01-02", symbols=["ETH/USDT:USDT"])  # ETH 只到 1 月 1 日
    assert nothing.height == 0 and nothing.schema == KLINE_SCHEMA
    assert reader.klines("um_klines_1h", as_of="2019-01-01T00:00:00+00:00").height == 0
    early = reader.metrics_hourly(start="2020-01-03", end="2020-01-04")
    assert early.height == 0 and early.schema == HOURLY_SCHEMA
    with pytest.raises(ValueError, match="不是 K 线类数据集"):
        reader.klines("metrics_5m")
    with pytest.raises(KeyError, match="没有标的"):
        reader.klines("um_klines_1h", symbols=["DOGE/USDT:USDT"])


def test_reader_metrics_5m_and_hourly_on_disk(tmp_path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "metrics_5m", {("BTCUSDT", day): metrics_zip("BTCUSDT", day) for day in ("2020-01-01", "2020-01-02")})
    build_metrics_dataset(cfg, log=lambda message: None)
    reader = DataExtReader(cfg.root, threads=2)
    assert reader.available == ["metrics_5m"]
    raw = reader.metrics_5m(symbols=["BTC/USDT:USDT"])
    assert raw.height == 96 and raw["sum_open_interest"].to_list()[:1] == [100.5] and raw["row_in_file"].to_list()[:3] == [0, 1, 2]
    whole_days = reader.metrics_hourly(end="2020-01-01")
    assert whole_days.height == 24 and ms(whole_days["timestamp"]) == [T0 + i * HOUR for i in range(24)]
    assert whole_days["n_samples_5m"].to_list() == [2] * 24  # 每小时 :00 与 :30 两条；主动买卖比是两条的均值 (0.5 + 0.8) / 2
    assert whole_days["taker_ls_vol_ratio"].to_list() == pytest.approx([0.65] * 24) and whole_days["oi_contracts"].to_list() == [100.5] * 24
    cut = reader.metrics_hourly(start="2020-01-01T00:30:00+00:00", end="2020-01-01T05:00:00+00:00")
    assert ms(cut["timestamp"]) == [T0 + i * HOUR for i in range(1, 5)]  # 00:00 与 05:00 两个小时的窗口都不完整：不出行


def test_reader_funding_table_and_derived_tables(tmp_path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_funding_rate", {("BTCUSDT", "2020-01"): funding_zip("BTCUSDT", "2020-01", T0, 93),
                                     ("ETHUSDT", "2020-01"): funding_zip("ETHUSDT", "2020-01", T0, 93)})
    build_funding(cfg, log=lambda message: None)
    reader = DataExtReader(cfg.root, threads=2)
    table = reader.funding(symbols=["BTC/USDT:USDT"], columns=["symbol", "calc_time", "funding_rate"])
    assert table.height == 93 and table.columns == ["symbol", "calc_time", "funding_rate"] and table["funding_rate"].unique().to_list() == [0.0001]
    assert reader.funding(start="2020-01-02", end="2020-01-03").height == 12  # 两个合约 × 每天 3 次结算
    assert reader.funding_table("funding_intervals").height == 2 and reader.funding_table("funding_changes").height == 0
    with pytest.raises(ValueError, match="未知的资金费率派生表"):
        reader.funding_table("nope")
    assert output_path(cfg).exists()
