"""归档 CSV → 规范化长表（Polars）。全部列先按字符串读入再转换：时间戳逐值按量级归一到毫秒（≥ 1e14 的是微秒——
现货 2025 年起的文件用微秒、UM 文件用毫秒，且同一数据集不同年代有无表头不一致，不能按文件一刀切）。

数值列空字符串记 ``null``（不是 0）；解析不了的行不悄悄丢弃，而是计入返回的统计，由构建与质检环节如实上报。
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, replace

import polars as pl

US_THRESHOLD = 10**14  # 毫秒纪元现在约 1.7e12、微秒约 1.7e15；毫秒纪元要到公元 5138 年才碰到这条线
HOUR_MS = 3_600_000
ON_HOUR_CLOSE_OFFSETS: tuple[int, ...] = (HOUR_MS - 1, HOUR_MS)  # close_time 的两种合法取值：open_time + 1h − 1 毫秒，或 open_time + 1h
KLINE_COLUMNS: tuple[str, ...] = (
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume",
    "taker_buy_quote_volume", "ignore",
)
KLINE_ALIASES: dict[str, str] = {
    "quote_asset_volume": "quote_volume", "number_of_trades": "count", "taker_buy_base_asset_volume": "taker_buy_volume",
    "taker_buy_base_volume": "taker_buy_volume", "taker_buy_quote_asset_volume": "taker_buy_quote_volume",
}
KLINE_VALUE_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume",
)
METRIC_COLUMNS: tuple[str, ...] = (
    "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
)


class ArchiveError(ValueError):
    """归档内容不合规：不是 zip、没有唯一的 CSV 成员、列布局与官方格式不符、空文件或关键列缺失。"""


def csv_member(blob: bytes) -> bytes:
    """zip 归档里唯一 CSV 成员的字节；完整读出，zip 自带的 CRC32 在这一步校验，传输损坏会在这里抛错。"""
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ArchiveError(f"归档里的 CSV 成员数不是 1：{archive.namelist()}")
            return archive.read(members[0])
    except zipfile.BadZipFile as e:
        raise ArchiveError(f"不是合法的 zip（或 CRC 校验失败）：{e}") from e


def _first_line(raw: bytes) -> bytes:
    return raw.split(b"\n", 1)[0].lstrip(b"\xef\xbb\xbf").strip().lower()


def _read_strings(raw: bytes, has_header: bool, names: tuple[str, ...], aliases: dict[str, str]) -> pl.DataFrame:
    """全部列按字符串读入；有表头时把表头（经别名归一）与官方列名逐位核对，对不上就报错而不是硬套位置。"""
    frame = pl.read_csv(
        raw, has_header=has_header, infer_schema_length=0, truncate_ragged_lines=True, missing_columns="insert",
        quote_char='"', raise_if_empty=False, new_columns=None if has_header else list(names),
    )
    if frame.width == 0:
        raise ArchiveError("空文件")
    if has_header:
        header = [aliases.get(name.strip().lower(), name.strip().lower()) for name in frame.columns]
        if header != list(names):
            raise ArchiveError(f"表头与官方列不符：{header}")
        frame.columns = list(names)
    if frame.width != len(names):
        raise ArchiveError(f"列数 {frame.width} != {len(names)}")
    return frame


def _epoch_ms(text: pl.Expr) -> pl.Expr:
    """时间戳列（毫秒 / 微秒混杂的数值）→ 毫秒纪元；非数值记 ``null``。"""
    number = text.cast(pl.Float64, strict=False)
    return pl.when(number >= US_THRESHOLD).then(number / 1000.0).otherwise(number).cast(pl.Int64, strict=False)


def _numbers(frame: pl.DataFrame, columns: tuple[str, ...]) -> list[pl.Expr]:
    return [pl.col(name).cast(pl.Float64, strict=False).alias(name) for name in columns]


@dataclass(frozen=True)
class KlineStats:
    """一个 K 线类归档的格式统计（构建时逐文件累加，写进质量报告）。"""

    header: bool
    n_rows: int
    n_open_time_us: int  # open_time 是微秒的行数
    n_close_time_us: int
    n_unsorted: int  # open_time 比上一行更早的行数
    n_dup_open_time: int
    n_bad_time: int  # open_time 解析不了的行数
    close_offset_ms: int | None  # close_time - open_time 的唯一众数；并列或没有有效值时为 None（不替读者挑一个）
    n_close_time_off_hour: int  # close_time 不等于 open_time + 1h − 1 毫秒（或 open_time + 1h）的行数，含 close_time 缺失的行


def _empty_kline() -> pl.DataFrame:
    return pl.DataFrame(schema={"open_time_ms": pl.Int64, "close_time_ms": pl.Int64, "count": pl.Int64,
                                **{name: pl.Float64 for name in KLINE_VALUE_COLUMNS}})


def kline_from_strings(frame: pl.DataFrame) -> tuple[pl.DataFrame, KlineStats]:
    """官方 12 列布局的字符串表（``open_time … ignore``）→ ``(open_time_ms, close_time_ms, *数值列, count)`` 与格式统计。

    归档 CSV 与 REST K 线行共用这一步，两条来源因此落到同一套时间戳归一与数值转换上。
    """
    out = frame.select(
        _epoch_ms(pl.col("open_time")).alias("open_time_ms"), _epoch_ms(pl.col("close_time")).alias("close_time_ms"),
        *_numbers(frame, KLINE_VALUE_COLUMNS), pl.col("count").cast(pl.Int64, strict=False).alias("count"),
    )
    n_rows = out.height
    if n_rows == 0:
        raise ArchiveError("空文件")
    n_bad = int(out["open_time_ms"].null_count())
    if n_bad:
        out = out.filter(pl.col("open_time_ms").is_not_null())
    open_ms, close_ms = out["open_time_ms"], out["close_time_ms"]
    # 现货在停牌 / 故障前后的最后一根 K 线会提前收盘（close_time 是最后一笔成交的时刻，2021-02-11 全市场故障等），
    # 所以偏移的众数可能并列、逐行必须精确计数；UM 的四个序列恒为 open_time + 1h − 1 毫秒。
    offset = close_ms - open_ms
    raw_open, raw_close = frame["open_time"].cast(pl.Float64, strict=False), frame["close_time"].cast(pl.Float64, strict=False)
    mode = offset.drop_nulls().mode()
    off_hour = int((~offset.is_in(list(ON_HOUR_CLOSE_OFFSETS))).fill_null(True).sum())
    stats = KlineStats(
        header=False, n_rows=n_rows, n_bad_time=n_bad,
        n_open_time_us=int((raw_open >= US_THRESHOLD).sum()),
        n_close_time_us=int((raw_close >= US_THRESHOLD).sum()),
        n_unsorted=int((open_ms.diff() < 0).fill_null(False).sum()),
        n_dup_open_time=int(n_rows - n_bad - open_ms.n_unique()),
        close_offset_ms=int(mode[0]) if mode.len() == 1 else None,
        n_close_time_off_hour=off_hour,
    )
    return out, stats


CLOSE_TIME_OFF_HOUR: pl.Expr = (
    (~(pl.col("close_time_ms") - pl.col("open_time_ms")).is_in(list(ON_HOUR_CLOSE_OFFSETS))).fill_null(True)
)  # 逐行判定：close_time 不在 open_time + 1h 的整点边界上（或缺失）


def parse_kline_csv(raw: bytes, *, interval_ms: int = HOUR_MS) -> tuple[pl.DataFrame, KlineStats]:
    """K 线类 CSV（成交价 / 标记价格 / 溢价指数 / 指数价格共用这一布局）→ ``(open_time_ms, close_time_ms, *数值列, count)``。"""
    has_header = _first_line(raw).startswith(b"open_time")
    out, stats = kline_from_strings(_read_strings(raw, has_header, KLINE_COLUMNS, KLINE_ALIASES))
    return out, replace(stats, header=has_header)


@dataclass(frozen=True)
class MetricsStats:
    n_rows: int
    n_bad_time: int  # create_time 解析不了的行数（这些行不入表）
    symbols: tuple[str, ...]  # CSV 里 symbol 列出现过的取值（应与归档目录名一致）


def _empty_metrics() -> pl.DataFrame:
    return pl.DataFrame(
        schema={"create_time_ms": pl.Int64, "row_in_file": pl.Int32, **{name: pl.Float64 for name in METRIC_COLUMNS}}
    )


def _label_ms(frame: pl.DataFrame, column: str) -> pl.Series:
    """``YYYY-MM-DD HH:MM:SS`` 标签 → 毫秒纪元（UTC）；整列不是日期时间（如纯数字纪元）时退化为按数值解析。"""
    text = frame[column].str.strip_chars()
    try:
        parsed = text.str.to_datetime(time_zone="UTC", strict=False).cast(pl.Datetime("ms", "UTC"))
        return frame.select(parsed.dt.replace_time_zone(None).cast(pl.Int64)).to_series()
    except Exception:  # Polars 推断格式失败（ComputeError 等）：按数值纪元处理
        return frame.select(_epoch_ms(text)).to_series()


def parse_metrics_csv(raw: bytes) -> tuple[pl.DataFrame, MetricsStats]:
    """5 分钟 metrics CSV → ``(create_time_ms, row_in_file, *6 个指标列)``；保留文件内行序，不做去重与聚合。

    ``create_time`` 是归档里的标签（UTC，``YYYY-MM-DD HH:MM:SS``），原样换成毫秒纪元——Binance 在 2026-06-25 前后
    改过它的语义（区间结束 ↔ 区间开始，binance-public-data#491），所以这里不做任何对齐，语义判断留给读取层。
    """
    frame = _read_strings(raw, True, ("create_time", "symbol", *METRIC_COLUMNS), {})
    out = frame.select(_label_ms(frame, "create_time").alias("create_time_ms"), *_numbers(frame, METRIC_COLUMNS)).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int32).alias("row_in_file")
    )
    if out.height == 0:
        raise ArchiveError("空文件")
    return out.filter(pl.col("create_time_ms").is_not_null()), MetricsStats(
        n_rows=out.height, n_bad_time=int(out["create_time_ms"].null_count()),
        symbols=tuple(sorted(set(frame["symbol"].str.strip_chars().drop_nulls().to_list()))),
    )


@dataclass(frozen=True)
class FundingStats:
    n_rows: int
    n_bad_time: int
    legacy_two_column: bool  # 只有 (calc_time, rate) 两列的早期格式：第二列就是费率


FUNDING_NAMES = ("calc_time", "funding_interval_hours", "last_funding_rate")
FUNDING_LEGACY_NAMES = ("calc_time", "funding_interval_hours")


def parse_funding_csv(raw: bytes) -> tuple[pl.DataFrame, FundingStats]:
    """月度资金费率 CSV → ``(calc_time_ms, funding_rate, funding_interval_hours)``；``calc_time`` 的毫秒抖动原样保留。

    官方格式是三列 ``calc_time, funding_interval_hours, last_funding_rate``；只有两列的早期文件里第二列就是费率
    （数值都在 ±1 以内，而结算周期是 1 / 4 / 8 这类整数），此时 ``funding_interval_hours`` 记 ``null`` 并在统计里标出。
    """
    header = [name.strip() for name in _first_line(raw).decode("utf-8", "replace").split(",")]
    if header == list(FUNDING_LEGACY_NAMES):
        legacy, names = True, FUNDING_LEGACY_NAMES
    elif header == list(FUNDING_NAMES):
        legacy, names = False, FUNDING_NAMES
    else:
        raise ArchiveError(f"资金费率归档的表头无法识别：{header}")
    frame = _read_strings(raw, True, names, {})
    stamps = _epoch_ms(pl.col("calc_time"))
    out = (
        frame.select(stamps.alias("calc_time_ms"), pl.lit(None, dtype=pl.Float64).alias("funding_interval_hours"),
                     pl.col("funding_interval_hours").cast(pl.Float64, strict=False).alias("funding_rate"))
        if legacy else frame.select(
            stamps.alias("calc_time_ms"), pl.col("funding_interval_hours").cast(pl.Float64, strict=False).alias("funding_interval_hours"),
            pl.col("last_funding_rate").cast(pl.Float64, strict=False).alias("funding_rate"),
        )
    )
    if out.height == 0:
        raise ArchiveError("空文件")
    bad = int(out["calc_time_ms"].is_null().sum())
    out = out.filter(pl.col("calc_time_ms").is_not_null())
    if legacy and out.height and float(out["funding_rate"].abs().max()) > 1.0:
        raise ArchiveError("两列格式的第二列数值超出 ±1，不能当作资金费率")
    return out, FundingStats(n_rows=out.height, n_bad_time=bad, legacy_two_column=legacy)
