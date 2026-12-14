"""data_ext 归档解析：K 线 / metrics / 资金费率 CSV 的各种年代格式（有无表头、毫秒与微秒混杂、两列资金费率）与损坏归档。"""
from __future__ import annotations

import io
import zipfile

import polars as pl
import pytest

from src.data_ext.parsers import (
    KLINE_COLUMNS, ArchiveError, csv_member, kline_from_strings, parse_funding_csv, parse_kline_csv, parse_metrics_csv,
)

T0 = 1577836800000  # 2020-01-01 00:00:00 UTC
HOUR = 3_600_000
KLINE_HEADER = b"open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"


def zipped(csv: bytes, name: str = "BTCUSDT-1h-2020-01.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, csv)
    return buffer.getvalue()


def parse_kline_zip(blob: bytes, **kwargs):
    """与采集 / 构建相同的两步：先完整读出 zip 里的 CSV 成员（校验 CRC32），再解析。"""
    return parse_kline_csv(csv_member(blob), **kwargs)


def parse_metrics_zip(blob: bytes):
    return parse_metrics_csv(csv_member(blob))


def parse_funding_zip(blob: bytes):
    return parse_funding_csv(csv_member(blob))


def kline_rows(times, unit_ms: int = 1, close_offset: int = HOUR - 1) -> bytes:
    lines = [
        f"{t * unit_ms},{100 + i}.5,{110 + i},{90 + i},{105 + i},{10 + i}.25,{(t + close_offset) * unit_ms},{1e6 + i},{50 + i},{4 + i},{4e5 + i},0"
        for i, t in enumerate(times)
    ]
    return ("\n".join(lines) + "\n").encode()


def test_kline_without_header_in_milliseconds():
    frame, stats = parse_kline_zip(zipped(kline_rows([T0, T0 + HOUR, T0 + 2 * HOUR])))
    assert frame.columns == ["open_time_ms", "close_time_ms", "open", "high", "low", "close", "volume", "quote_volume",
                             "taker_buy_volume", "taker_buy_quote_volume", "count"]
    assert frame["open_time_ms"].to_list() == [T0, T0 + HOUR, T0 + 2 * HOUR]
    assert frame["close_time_ms"].to_list() == [T0 + HOUR - 1, T0 + 2 * HOUR - 1, T0 + 3 * HOUR - 1]
    assert frame["close"].to_list() == [105.0, 106.0, 107.0] and frame["count"].to_list() == [50, 51, 52]
    assert frame["quote_volume"].to_list() == [1e6, 1e6 + 1, 1e6 + 2] and frame["volume"].to_list() == [10.25, 11.25, 12.25]
    assert (stats.header, stats.n_rows, stats.n_open_time_us, stats.n_close_time_us) == (False, 3, 0, 0)
    assert (stats.n_unsorted, stats.n_dup_open_time, stats.n_bad_time, stats.close_offset_ms) == (0, 0, 0, HOUR - 1)


def test_kline_header_with_official_alias_names():
    header = b"open_time,open,high,low,close,volume,close_time,quote_asset_volume,number_of_trades,taker_buy_base_volume,taker_buy_quote_asset_volume,ignore"
    frame, stats = parse_kline_zip(zipped(header + b"\n" + kline_rows([T0, T0 + HOUR])))
    assert stats.header and frame.height == 2
    assert frame["quote_volume"].to_list() == [1e6, 1e6 + 1] and frame["taker_buy_volume"].to_list() == [4.0, 5.0]
    assert frame["count"].to_list() == [50, 51] and frame["taker_buy_quote_volume"].to_list() == [4e5, 4e5 + 1]


def test_spot_files_in_microseconds_land_on_the_same_milliseconds():
    times = [T0, T0 + HOUR, T0 + 5 * HOUR]
    milli, _ = parse_kline_zip(zipped(kline_rows(times), "BTCUSDT-1h-2020-01.csv"))
    micro, stats = parse_kline_zip(zipped(kline_rows(times, unit_ms=1000), "BTCUSDT-1h-2026-11.csv"))
    assert milli.equals(micro)  # 逐值按量级归一：微秒文件与毫秒文件落到同一张表
    assert (stats.n_open_time_us, stats.n_close_time_us) == (3, 3)


def test_units_can_be_mixed_inside_one_file_and_duplicates_are_counted():
    csv = kline_rows([T0, T0 + HOUR]) + kline_rows([T0 + 2 * HOUR, T0 + HOUR], unit_ms=1000)
    frame, stats = parse_kline_zip(zipped(csv))
    assert stats.n_open_time_us == 2 and stats.n_dup_open_time == 1 and stats.n_unsorted == 1
    assert sorted(frame["open_time_ms"].to_list()) == [T0, T0 + HOUR, T0 + HOUR, T0 + 2 * HOUR]


def test_tied_close_offsets_are_not_arbitrarily_picked_and_off_hour_rows_are_counted():
    """现货在停牌 / 故障前后的最后一根 K 线会提前收盘（2021-02-11 全市场故障等）：偏移众数打平时不能崩、也不能替读者挑一个，逐行计数要精确。"""
    lines = [
        f"{T0},100,110,90,100,10,{T0 + HOUR - 1},1e6,50,4,4e5,0",
        f"{T0 + HOUR},100,110,90,100,0,{T0 + HOUR + 62_972},0,0,0,0,0",  # 提前收盘：最后一笔成交在 01:01:02
        f"{T0 + 2 * HOUR},100,110,90,100,10,,1e6,50,4,4e5,0",  # close_time 缺失
        f"{T0 + 3 * HOUR},100,110,90,100,10,{T0 + 4 * HOUR},1e6,50,4,4e5,0",  # 另一种合法取值：open_time + 1h
    ]

    def parse(rows: list[str]):
        frame = pl.DataFrame([[str(value) for value in row.split(",")] for row in rows], schema=dict.fromkeys(KLINE_COLUMNS, pl.String), orient="row")
        return kline_from_strings(frame)

    frame, stats = parse(lines)
    assert stats.close_offset_ms is None and stats.n_close_time_off_hour == 2
    assert frame["close_time_ms"].to_list() == [T0 + HOUR - 1, T0 + HOUR + 62_972, None, T0 + 4 * HOUR]
    tie = parse(lines[:2])[1]
    assert (tie.close_offset_ms, tie.n_close_time_off_hour) == (None, 1)  # 两种偏移 1 : 1 打平


def test_unknown_header_layout_and_empty_files_are_rejected():
    with pytest.raises(ArchiveError, match="表头"):
        parse_kline_zip(zipped(b"open_time,close,volume\n1,2,3\n"))
    with pytest.raises(ArchiveError, match="空文件"):
        parse_kline_zip(zipped(b""))
    with pytest.raises(ArchiveError, match="空文件"):
        parse_kline_zip(zipped(KLINE_HEADER + b"\n"))


def test_damaged_archives_never_parse_silently():
    good = zipped(KLINE_HEADER + b"\n" + kline_rows([T0, T0 + HOUR]))
    with pytest.raises(ArchiveError):
        csv_member(b"not a zip at all")
    with pytest.raises(ArchiveError, match="CSV 成员"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("a.csv", "1"), archive.writestr("b.csv", "2")
        csv_member(buffer.getvalue())
    corrupted = bytearray(good)
    position = len(corrupted) // 2
    corrupted[position] ^= 0xFF  # 翻转压缩数据里的一个比特：zip 自带的 CRC32 必须报错
    with pytest.raises(ArchiveError, match="CRC"):
        csv_member(bytes(corrupted))


METRICS_HEADER = (
    b"create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
    b"sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"
)


def test_metrics_keeps_nulls_for_empty_cells_and_the_file_row_order():
    csv = METRICS_HEADER + (
        b"\n2020-09-01 00:05:00,BTCUSDT,39080.231,456144339.23,,1.23012681,1.35731217,0.78373373"
        b"\n2020-09-01 00:00:00,BTCUSDT,39100.5,,,,,"
        b"\nnot a time,BTCUSDT,1,2,3,4,5,6"
    )
    frame, stats = parse_metrics_zip(zipped(csv, "BTCUSDT-metrics-2020-09-01.csv"))
    assert frame.height == 2 and stats == (stats.__class__(n_rows=3, n_bad_time=1, symbols=("BTCUSDT",)))
    M9 = 1_598_918_400_000  # 2020-09-01 00:00:00 UTC
    assert frame["create_time_ms"].to_list() == [M9 + 5 * 60_000, M9]  # 文件内行序原样保留，不排序
    assert frame["row_in_file"].to_list() == [0, 1]
    assert frame["count_toptrader_long_short_ratio"].to_list() == [None, None]  # 空字符串是缺失，不是 0
    assert frame["sum_open_interest"].to_list() == [39080.231, 39100.5] and frame["sum_taker_long_short_vol_ratio"].to_list()[0] == 0.78373373
    assert frame["sum_taker_long_short_vol_ratio"].to_list()[1] is None


def test_metrics_rejects_a_foreign_header():
    with pytest.raises(ArchiveError, match="表头"):
        parse_metrics_zip(zipped(b"create_time,symbol,sum_open_interest\n2020-01-01 00:00:00,BTCUSDT,1\n"))


def test_rest_kline_rows_go_through_the_same_normalization():
    rows = [[str(T0 * 1000), "1", "2", "0.5", "1.5", "10", str((T0 + HOUR - 1) * 1000), "15", "7", "4", "6", "0"]]
    frame, _ = kline_from_strings(pl.DataFrame(rows, schema=dict.fromkeys(KLINE_COLUMNS, pl.String), orient="row"))
    assert frame["open_time_ms"].to_list() == [T0] and frame["close_time_ms"].to_list() == [T0 + HOUR - 1]
    assert frame["low"].to_list() == [0.5] and frame["count"].to_list() == [7]


def test_funding_official_three_columns_keep_millisecond_jitter():
    csv = b"calc_time,funding_interval_hours,last_funding_rate\n1577836800000,8,-0.00012359\n1577865600015,8,0.0001\n"
    frame, stats = parse_funding_zip(zipped(csv, "BTCUSDT-fundingRate-2020-01.csv"))
    assert frame["calc_time_ms"].to_list() == [1577836800000, 1577865600015]  # 毫秒抖动原样保留
    assert frame["funding_rate"].to_list() == [-0.00012359, 0.0001] and frame["funding_interval_hours"].to_list() == [8.0, 8.0]
    assert (stats.n_rows, stats.n_bad_time, stats.legacy_two_column) == (2, 0, False)


def test_funding_legacy_two_column_files_treat_the_second_column_as_the_rate():
    frame, stats = parse_funding_zip(zipped(b"calc_time,funding_interval_hours\n1577836800000,0.00010000\n1577865600000,-0.0002\n"))
    assert frame["funding_rate"].to_list() == [0.0001, -0.0002] and frame["funding_interval_hours"].to_list() == [None, None]
    assert stats.legacy_two_column
    with pytest.raises(ArchiveError, match="不能当作资金费率"):
        parse_funding_zip(zipped(b"calc_time,funding_interval_hours\n1577836800000,8\n"))


def test_funding_unknown_header_is_rejected():
    with pytest.raises(ArchiveError, match="表头"):
        parse_funding_zip(zipped(b"timestamp,rate\n1,0.1\n"))
