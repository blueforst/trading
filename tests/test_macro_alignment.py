"""宏观日线的防前视对齐与状态计算（共享数据底座的强制单测；口径最早定于
archive/route_a_xs/docs/PHASE3_STF_SPEC.md 第 1.2、1.3 节，配置在 configs/base.yaml 的 macro 段）。

铁律：交易日 D 的宏观日线只在 **D 22:00:00 UTC 及之后**的 1H K 线上可见——D 21:00 UTC 绝对不可见，严禁对齐到 D 00:00 UTC。
美股收盘在夏令时是 20:00 UTC、冬令时是 21:00 UTC，22:00 的规定对两者都留了余量，所以全年没有夏令时漏洞。

覆盖：
1. 全年逐小时对照“按 D 22:00 UTC 向后 asof”的独立参照（含夏令时切换周、周末、休市日、各标的各自对齐）；
2. 规格书指定的扰动测试：篡改 ``>= cutoff`` 的宏观日线，``< cutoff`` 的对齐特征逐元素误差为 0；
3. 4 维状态与手工公式一致（按交易日序号滚动、未复权收盘价、裁剪 ±5、标准差为 0 记 null），以及拉取与落盘脚本。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections.abc import Iterable
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from scripts.build_macro import main as build_macro
from src.config import REPO_ROOT, load_config
from src.data import macro as mc
from src.data.macro import (
    MACRO_FEATURES,
    MACRO_NAMES,
    RAW_DAILY_SCHEMA,
    RAW_STATES,
    MacroParams,
    add_macro_states,
    align_macro_hourly,
    available_ts_expr,
    clean_macro_daily,
    fetch_macro_daily,
    health_summary_dict,
    health_to_markdown,
    load_macro_daily,
    load_macro_params,
    macro_health,
    macro_matrix,
    make_synthetic_macro,
)

UTC = dt.timezone.utc
DAY = timedelta(days=1)
REAL_FILE = REPO_ROOT / "data" / "macro" / "macro_daily.parquet"
# 2024 年纽交所 / 纳斯达克的整日休市日
NYSE_2024 = [
    date(2024, 1, 1), date(2024, 1, 15), date(2024, 2, 19), date(2024, 3, 29), date(2024, 5, 27),
    date(2024, 6, 19), date(2024, 7, 4), date(2024, 9, 2), date(2024, 11, 28), date(2024, 12, 25),
]
# 冬令时 / 夏令时、夏令时开始（2024-03-10）与结束（2024-11-03）前后的交易日
SPOT_DAYS = ["2024-01-05", "2024-03-08", "2024-03-11", "2024-07-01", "2024-11-01", "2024-11-04"]


# --------------------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------------------
def at(day: date, hour: int, *, minute: int = 0, second: int = 0, microsecond: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, microsecond, tzinfo=UTC)


def weekdays(start: date, end: date, skip: Iterable[date] = ()) -> list[date]:
    """闭区间内的周一到周五（不含 ``skip``），按日期升序。"""
    days = np.arange(np.datetime64(start.isoformat()), np.datetime64(end.isoformat()) + np.timedelta64(1, "D"))
    closed = set(skip)
    return [d for d in days[np.is_busday(days)].astype(object) if d not in closed]


def hourly(start: datetime, end: datetime) -> list[datetime]:
    return pl.datetime_range(start, end, interval="1h", closed="both", time_unit="us", eager=True).to_list()


def previous_session(day: date, closed: Iterable[date]) -> date:
    closed = set(closed)
    day -= DAY
    while day in closed or day.weekday() >= 5:
        day -= DAY
    return day


def board(days: dict[str, list[date]], *, visible_hour: int = 22, blanks: dict[str, set[date]] | None = None) -> pl.DataFrame:
    """每个交易日一行、特征值 = 该交易日序号（ordinal）的可识别日线表：直接喂给对齐函数，不经过 Z-Score。

    ``blanks`` 给出的 (标的, 日期) 上状态为 null（模拟窗口不满或标准差为 0 的日子）。
    """
    blanks = blanks or {}
    parts = []
    for name in MACRO_NAMES:
        part = pl.DataFrame(
            {
                "name": pl.Series([name] * len(days[name]), dtype=pl.String),
                "date": pl.Series(days[name], dtype=pl.Date),
                "available_ts": pl.Series([at(d, visible_hour) for d in days[name]], dtype=pl.Datetime("us", "UTC")),
                "value": pl.Series([None if d in blanks.get(name, ()) else float(d.toordinal()) for d in days[name]]),
            }
        )
        parts.append(
            part.with_columns(
                pl.col("value").alias(col) if col in mc.FEATURE_GROUPS[name] else pl.lit(None, dtype=pl.Float64).alias(col)
                for col in MACRO_FEATURES
            ).drop("value")
        )
    return pl.concat(parts, how="vertical")


def reference(
    days: dict[str, list[date]], stamps: list[datetime], *, visible_hour: int = 22, blanks: dict[str, set[date]] | None = None
) -> dict[str, list[float | None]]:
    """独立参照：每个时点取“可见时刻不晚于该时点”的最近一条**有效**日线（纯 Python，不用 asof）。"""
    blanks = blanks or {}
    out = {}
    for name in MACRO_NAMES:
        visible = [(at(d, visible_hour), None if d in blanks.get(name, ()) else float(d.toordinal())) for d in days[name]]
        column = []
        for stamp in stamps:
            usable = [value for available, value in visible if available <= stamp and value is not None]
            column.append(usable[-1] if usable else None)
        out[name] = column
    return out


def assert_aligned(frame: pl.DataFrame, expected: dict[str, list[float | None]]) -> None:
    assert frame.columns == ["timestamp", *MACRO_FEATURES]
    for name in MACRO_NAMES:
        for col in mc.FEATURE_GROUPS[name]:
            assert frame[col].to_list() == expected[name], f"{col} 与 D 22:00 UTC 向后 asof 的参照不一致"


def assert_identical(base: pl.DataFrame, other: pl.DataFrame, keep: np.ndarray) -> None:
    """``keep`` 为 True 的行上，4 个宏观状态逐元素完全一致：null 位置相同，其余数值误差为 0。"""
    assert base["timestamp"].to_list() == other["timestamp"].to_list()
    assert int(keep.sum()) > 0
    for col in MACRO_FEATURES:
        left, right = base[col].to_numpy()[keep], other[col].to_numpy()[keep]
        assert np.array_equal(np.isnan(left), np.isnan(right)), f"{col}: 缺失位置不一致"
        np.testing.assert_array_equal(left[~np.isnan(left)], right[~np.isnan(left)], err_msg=f"{col} 的误差必须为 0")


def tamper_future_macro(daily: pl.DataFrame, cutoff: datetime, rng: np.random.Generator, *, visible_hour: int = 22) -> pl.DataFrame:
    """篡改可见时刻 ``available_ts >= cutoff`` 的全部日线（价格、成交额各自乘以随机因子；不动更早的行）。"""
    future = (daily.select(available_ts_expr(visible_hour).alias("_a"))["_a"] >= cutoff).to_numpy()
    n_future = int(future.sum())

    def shock(sigma: float) -> np.ndarray:
        factor = np.ones(daily.height)
        factor[future] = np.exp(rng.normal(0.0, sigma, n_future))
        return factor

    return daily.with_columns(
        [pl.col(col) * shock(0.05) for col in ("open", "high", "low", "close", "adj_close")]
        + [(pl.col("volume") * shock(0.5)).alias("volume")]
    )


def custom_daily(seed: int) -> pl.DataFrame:
    """带真实日历结构的合成日线：整日休市日三个标的都没有行，DXY 另有 3 天单独休市。"""
    days = weekdays(date(2023, 1, 2), date(2024, 12, 31), NYSE_2024[:8] + [date(2023, 7, 4), date(2023, 11, 23), date(2023, 12, 25)])
    dxy_closed = {date(2023, 5, 29), date(2024, 1, 15), date(2024, 4, 1)}
    rng = np.random.default_rng(seed)
    rows = []
    for name, level, vol in (("QQQ", 5.7, 0.012), ("DXY", 4.65, 0.004), ("VIX", 2.9, 0.08)):
        own = [d for d in days if not (name == "DXY" and d in dxy_closed)]
        log_close = level + np.cumsum(rng.normal(0.0, vol, len(own)))
        close = np.exp(log_close)
        rows += [
            {
                "name": name,
                "ticker": mc.MACRO_TICKERS[name],
                "date": d,
                "open": c * 0.999,
                "high": c * 1.004,
                "low": c * 0.996,
                "close": c,
                "adj_close": c * 0.7,  # 刻意让复权价与未复权价差很多
                "volume": 1.0e6,
            }
            for d, c in zip(own, close, strict=True)
        ]
    return pl.DataFrame(rows, schema=RAW_DAILY_SCHEMA, orient="row")


def manual_states(close: np.ndarray, *, window: int = 60, clip: float = 5.0) -> dict[str, np.ndarray]:
    """4 个原始分量及其滚动 Z-Score 的手工实现（numpy，窗口含当日、样本标准差 ddof=1）。"""
    n = close.size
    log_close = np.log(close)
    ret_5d = np.full(n, np.nan)
    ret_5d[5:] = log_close[5:] - log_close[:-5]
    ma20 = np.full(n, np.nan)
    for i in range(19, n):
        ma20[i] = close[i - 19 : i + 1].mean()
    raw = {
        "qqq_ret_5d": ret_5d,
        "qqq_ma20_dist": log_close - np.log(ma20),
        "dxy_ret_5d": ret_5d,
        "vix_log": log_close,
    }

    def zscore(values: np.ndarray) -> np.ndarray:
        z = np.full(n, np.nan)
        for i in range(window - 1, n):
            sample = values[i - window + 1 : i + 1]
            std = sample.std(ddof=1)
            if not np.isnan(sample).any() and std > 0:
                z[i] = np.clip((values[i] - sample.mean()) / std, -clip, clip)
        return z

    return {**raw, **{f"{col}_z": zscore(values) for col, values in raw.items()}}


def unused_path(name: str = "macro_daily.parquet") -> Path:
    return Path(name)


# --------------------------------------------------------------------------------------
# 1. 可见时刻：D 22:00:00 UTC
# --------------------------------------------------------------------------------------
def test_available_ts_is_22_utc_on_every_calendar_day():
    days = [date(2024, 1, 5), date(2024, 3, 8), date(2024, 3, 10), date(2024, 3, 11), date(2024, 7, 1), date(2024, 11, 1), date(2024, 11, 3), date(2024, 11, 4)]
    frame = pl.DataFrame({"date": pl.Series(days, dtype=pl.Date)})
    stamped = frame.select(available_ts_expr(22).alias("available_ts"))
    assert stamped.schema["available_ts"] == pl.Datetime("us", "UTC")  # 不带本地时区、不经过夏令时
    assert stamped["available_ts"].to_list() == [at(d, 22) for d in days]
    for hour in (0, 13, 21, 23):  # 表达式本身只是“在 UTC 上叠加小时数”
        assert frame.select(available_ts_expr(hour).alias("a"))["a"].to_list() == [at(d, hour) for d in days]


@pytest.mark.slow
def test_trading_day_bar_is_invisible_before_22_utc_and_visible_from_22_utc():
    """2024 年逐小时对照独立参照，并逐日照查冬令时 / 夏令时与夏令时切换周：D 日 0:00 ~ 21:59:59.999999 都是前一交易日的值。"""
    days = {name: weekdays(date(2024, 1, 1), date(2024, 11, 29), NYSE_2024) for name in MACRO_NAMES}
    table = board(days)
    stamps = hourly(at(date(2024, 1, 2), 0), at(date(2024, 11, 29), 23))
    aligned = align_macro_hourly(table, stamps)
    assert_aligned(aligned, reference(days, stamps))

    for text in SPOT_DAYS:
        day = date.fromisoformat(text)
        previous = previous_session(day, NYSE_2024)
        column = (
            aligned.filter((pl.col("timestamp") >= at(day, 0)) & (pl.col("timestamp") <= at(day, 23)))["qqq_ret_5d_z"].to_list()
        )
        assert len(column) == 24
        assert column[:22] == [float(previous.toordinal())] * 22, f"{day} 22:00 之前不得看到当日数据"
        assert column[22:] == [float(day.toordinal())] * 2, f"{day} 22:00 起必须看到当日数据"
        edge = align_macro_hourly(table, [at(day, 21, minute=59, second=59, microsecond=999999), at(day, 22)])
        assert edge["vix_log_z"].to_list() == [float(previous.toordinal()), float(day.toordinal())]


@pytest.mark.slow
def test_weekend_and_holiday_carry_the_last_closed_session():
    days = {name: weekdays(date(2024, 1, 1), date(2024, 11, 29), NYSE_2024) for name in MACRO_NAMES}
    table = board(days)

    def value(stamp: datetime) -> float:
        return align_macro_hourly(table, [stamp])["dxy_ret_5d_z"][0]

    friday, monday = date(2024, 3, 8), date(2024, 3, 11)  # 中间的周六是夏令时开始
    for weekend in (date(2024, 3, 9), date(2024, 3, 10)):
        assert [value(at(weekend, hour)) for hour in range(24)] == [float(friday.toordinal())] * 24
    assert [value(at(monday, hour)) for hour in range(22)] == [float(friday.toordinal())] * 22
    assert value(at(monday, 22)) == float(monday.toordinal())
    july_3, july_4, july_5 = date(2024, 7, 3), date(2024, 7, 4), date(2024, 7, 5)
    assert [value(at(july_4, hour)) for hour in range(24)] == [float(july_3.toordinal())] * 24  # 独立日休市
    assert [value(at(july_5, hour)) for hour in range(22)] == [float(july_3.toordinal())] * 22


def test_each_ticker_aligns_on_its_own_calendar():
    """某标的休市而另一标的开市时，各自沿用各自的最近一条日线，互不影响。"""
    week = weekdays(date(2024, 4, 1), date(2024, 4, 10))
    days = {
        "QQQ": [d for d in week if d != date(2024, 4, 8)],
        "DXY": [d for d in week if d != date(2024, 4, 2)],
        "VIX": list(week),
    }
    table = board(days)
    stamps = hourly(at(date(2024, 4, 1), 0), at(date(2024, 4, 10), 23))
    assert_aligned(align_macro_hourly(table, stamps), reference(days, stamps))
    second = align_macro_hourly(table, [at(date(2024, 4, 2), 22)])  # DXY 休市
    assert second["qqq_ret_5d_z"][0] == float(date(2024, 4, 2).toordinal())
    assert second["vix_log_z"][0] == float(date(2024, 4, 2).toordinal())
    assert second["dxy_ret_5d_z"][0] == float(date(2024, 4, 1).toordinal())
    eighth = align_macro_hourly(table, [at(date(2024, 4, 8), 22)])  # QQQ 休市
    assert eighth["qqq_ma20_dist_z"][0] == float(date(2024, 4, 5).toordinal())
    assert eighth["dxy_ret_5d_z"][0] == float(date(2024, 4, 8).toordinal())


def test_null_state_days_carry_the_last_valid_value():
    week = weekdays(date(2024, 4, 1), date(2024, 4, 5))
    days = {name: list(week) for name in MACRO_NAMES}
    table = board(days, blanks={"QQQ": {date(2024, 4, 3)}})
    stamps = hourly(at(date(2024, 4, 1), 0), at(date(2024, 4, 5), 23))
    assert_aligned(align_macro_hourly(table, stamps), reference(days, stamps, blanks={"QQQ": {date(2024, 4, 3)}}))
    third = align_macro_hourly(table, [at(date(2024, 4, 3), 22)])
    assert third["qqq_ret_5d_z"][0] == float(date(2024, 4, 2).toordinal())
    assert third["dxy_ret_5d_z"][0] == float(date(2024, 4, 3).toordinal())


@pytest.mark.parametrize("hour", [0, 14, 20, 21, 22, 23])
def test_alignment_becomes_visible_exactly_at_the_stamped_hour(hour: int):
    """对齐函数严格按 ``available_ts`` 生效（精确到那一小时）；22 这个小时数由配置与 add_macro_states 决定。"""
    days = {name: weekdays(date(2024, 5, 6), date(2024, 5, 10)) for name in MACRO_NAMES}
    table = board(days, visible_hour=hour)
    wednesday = date(2024, 5, 8)
    before = align_macro_hourly(table, [at(wednesday, hour) - dt.timedelta(microseconds=1)])
    after = align_macro_hourly(table, [at(wednesday, hour)])
    assert before["qqq_ret_5d_z"][0] == float(date(2024, 5, 7).toordinal())
    assert after["qqq_ret_5d_z"][0] == float(wednesday.toordinal())
    assert after["vix_log_z"][0] == float(wednesday.toordinal())


def test_alignment_rejects_a_missing_ticker():
    days = {name: weekdays(date(2024, 5, 6), date(2024, 5, 8)) for name in MACRO_NAMES}
    table = board(days)
    with pytest.raises(ValueError, match="缺少标的.*VIX"):
        align_macro_hourly(table.filter(pl.col("name") != "VIX"), hourly(at(date(2024, 5, 6), 0), at(date(2024, 5, 8), 23)))


def test_macro_matrix_keeps_input_order_and_is_nan_before_the_first_bar():
    days = {name: weekdays(date(2024, 5, 6), date(2024, 5, 8)) for name in MACRO_NAMES}
    table = board(days)
    stamps = [at(date(2024, 5, 7), 21), at(date(2024, 5, 6), 21), at(date(2024, 5, 7), 22), at(date(2024, 5, 7), 21)]
    matrix = macro_matrix(table, pl.Series(stamps))
    assert matrix.shape == (4, len(MACRO_FEATURES)) and matrix.dtype == np.float64
    assert np.isnan(matrix[1]).all()  # 第一条日线（5-06 22:00）可见之前
    assert matrix[0].tolist() == matrix[3].tolist() == [float(date(2024, 5, 6).toordinal())] * 4
    assert matrix[2].tolist() == [float(date(2024, 5, 7).toordinal())] * 4


# --------------------------------------------------------------------------------------
# 2. 规格书指定的扰动测试
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world() -> tuple[MacroParams, pl.DataFrame, pl.DataFrame]:
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2024, 12, 31))
    raw = make_synthetic_macro(params, seed=5)
    return params, raw, add_macro_states(raw, params)


@pytest.mark.slow
def test_tampering_bars_from_cutoff_leaves_earlier_features_identical(world):
    """篡改 ``available_ts >= cutoff`` 的全部宏观日线：``< cutoff`` 的对齐特征逐元素误差为 0。"""
    params, raw, base = world
    stamps = hourly(at(date(2023, 6, 1), 0), at(date(2024, 12, 31), 23))
    base_aligned = align_macro_hourly(base, stamps)
    trading = raw.filter(pl.col("name") == "QQQ").sort("date")["date"].to_list()
    low, high = trading.index(date(2024, 2, 1)), trading.index(date(2024, 11, 29))
    checked = 0
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        for _ in range(3):
            day = trading[int(rng.integers(low, high))]
            cutoff = at(day, int(rng.integers(0, 24)), minute=int(rng.integers(0, 60)))
            tampered_raw = tamper_future_macro(raw, cutoff, rng)
            tampered = add_macro_states(tampered_raw, params)
            hit = tampered.filter(pl.col("name") == "QQQ").filter(available_ts_expr(22) >= cutoff)["available_ts"].min()
            got = align_macro_hourly(tampered, stamps)
            assert_identical(base_aligned, got, np.array([stamp < cutoff for stamp in stamps]))  # 规格书的断言
            # 更强：被篡改的第一条日线要到它自己的 22:00 才可见，所以那之前仍然一致
            assert_identical(base_aligned, got, np.array([stamp < hit for stamp in stamps]))
            # 正向对照：第一条被篡改的日线可见之后，4 个状态都变了（测试不是空转）
            window = np.array([hit <= stamp <= hit + 3 * DAY for stamp in stamps])
            assert window.sum() >= 24
            for col in MACRO_FEATURES:
                left, right = base_aligned[col].to_numpy(), got[col].to_numpy()
                assert int(((left != right) | (np.isnan(left) != np.isnan(right)))[window].sum()) >= 24, col
            # 篡改只动了可见时刻 >= cutoff 的行
            untouched = available_ts_expr(22) < cutoff
            assert_frame_equal(tampered_raw.filter(untouched), raw.filter(untouched), check_exact=True)
            checked += 1
    assert checked == 9


def test_prefix_invariance_of_states(world):
    """只给某个交易日及之前的日线，算出的状态必须与用全量数据算出的完全相同（没有全历史统计量）。"""
    params, raw, base = world
    for last in (date(2023, 7, 7), date(2024, 2, 29), date(2024, 9, 3)):
        prefix = add_macro_states(raw.filter(pl.col("date") <= last), params)
        assert_frame_equal(prefix, base.filter(pl.col("date") <= last), check_exact=True)


# --------------------------------------------------------------------------------------
# 3. 状态计算
# --------------------------------------------------------------------------------------
def test_states_match_manual_formulas_on_the_trading_day_index():
    """按各标的自己的交易日序号滚动（跳过周末与休市日），窗口含当日；手工实现用 numpy 逐日重算。"""
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2024, 12, 31))
    daily = custom_daily(7)
    states = add_macro_states(daily, params)
    groups = {
        "QQQ": ("qqq_ret_5d_z", "qqq_ma20_dist_z"),
        "DXY": ("dxy_ret_5d_z",),
        "VIX": ("vix_log_z",),
    }
    raw_of = {"qqq_ret_5d_z": "qqq_ret_5d", "qqq_ma20_dist_z": "qqq_ma20_dist", "dxy_ret_5d_z": "dxy_ret_5d", "vix_log_z": "vix_log"}
    for name, cols in groups.items():
        part = states.filter(pl.col("name") == name).sort("date")
        expected = manual_states(part["close"].to_numpy(), window=params.z_window_days, clip=params.z_clip)
        for col in cols:
            np.testing.assert_allclose(part[col].to_numpy(), expected[col], rtol=1e-8, atol=1e-8, err_msg=f"{name}.{col}")
            np.testing.assert_allclose(part[raw_of[col]].to_numpy(), expected[raw_of[col]], rtol=1e-9, atol=1e-12, err_msg=col)
        # 只有本标的的状态列有值
        others = [c for c in MACRO_FEATURES if c not in cols]
        assert part.select(others).null_count().row(0, named=True) == dict.fromkeys(others, part.height)
        assert part["available_ts"].to_list() == [at(d, 22) for d in part["date"].to_list()]
    # 节后第一天的 5 日收益确实跨过了长周末：与“5 个自然日前”不同
    qqq = states.filter(pl.col("name") == "QQQ").sort("date")
    dates, closes = qqq["date"].to_list(), qqq["close"].to_numpy()
    i = dates.index(date(2024, 7, 5))  # 独立日休市后的第一个交易日
    assert qqq["qqq_ret_5d"][i] == pytest.approx(np.log(closes[i] / closes[i - 5]))
    assert qqq["qqq_ret_5d"][i] != pytest.approx(np.log(closes[i] / closes[dates.index(date(2024, 6, 28))]))


def test_states_use_the_unadjusted_close():
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2024, 12, 31))
    daily = custom_daily(3)
    base = add_macro_states(daily, params)
    states = [*RAW_STATES, *MACRO_FEATURES, "available_ts"]
    bumped = add_macro_states(daily.with_columns(pl.col("adj_close") * 1.37), params)
    assert_frame_equal(bumped.select(states), base.select(states), check_exact=True)  # 复权价只另存备查
    moved = add_macro_states(daily.with_columns(pl.col("close") * 1.01), params)
    assert not moved["qqq_ma20_dist_z"].equals(base["qqq_ma20_dist_z"])
    assert not moved["vix_log_z"].equals(base["vix_log_z"])


def test_zscore_clips_at_five_and_is_null_when_std_is_zero():
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2024, 12, 31))
    flat_then_jump = np.r_[np.full(100, 100.0), np.full(40, 150.0)]
    days = weekdays(params.start, params.end)[: flat_then_jump.size]
    rows = []
    for name in MACRO_NAMES:
        closes = flat_then_jump if name == "QQQ" else 100.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0, 0.01, len(days))))
        rows += [
            {"name": name, "ticker": mc.MACRO_TICKERS[name], "date": d, "open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": 1.0}
            for d, c in zip(days, closes, strict=True)
        ]
    states = add_macro_states(pl.DataFrame(rows, schema=RAW_DAILY_SCHEMA, orient="row"), params)
    qqq = states.filter(pl.col("name") == "QQQ").sort("date")
    for col in ("qqq_ret_5d_z", "qqq_ma20_dist_z"):
        values = qqq[col]
        assert values[:100].is_null().all()  # 价格不动 → 标准差为 0 → null
        assert values[100] == 5.0  # 突变当日的 Z-Score 远超 5，被裁剪到边界
    assert all(qqq[col].abs().max() <= 5.0 for col in ("qqq_ret_5d_z", "qqq_ma20_dist_z"))
    per_ticker = macro_health(states, params).per_ticker
    assert per_ticker.filter(pl.col("name") == "QQQ")["n_clipped"][0] >= 2


def test_clean_macro_daily_drops_bad_rows_and_keeps_the_last_duplicate():
    qqq = {"name": "QQQ", "ticker": "QQQ"}
    rows = [
        {**qqq, "date": date(2024, 1, 1), "open": 1.0, "high": 1.0, "low": 1.0, "close": 100.5, "adj_close": None, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 3), "open": 1.0, "high": 1.0, "low": 1.0, "close": float("nan"), "adj_close": 1.0, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 4), "open": 1.0, "high": 1.0, "low": 1.0, "close": 0.0, "adj_close": 1.0, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 5), "open": 1.0, "high": 1.0, "low": 1.0, "close": -3.0, "adj_close": 1.0, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 6), "open": 1.0, "high": 1.0, "low": 1.0, "close": float("inf"), "adj_close": 1.0, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 2), "open": 1.0, "high": 1.0, "low": 1.0, "close": 101.0, "adj_close": 101.0, "volume": 1.0},
        {**qqq, "date": date(2024, 1, 1), "open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0, "adj_close": 100.0, "volume": 1.0},
        {"name": "DXY", "ticker": "DX-Y.NYB", "date": date(2024, 1, 2), "open": 1.0, "high": 1.0, "low": 1.0, "close": 104.0, "adj_close": 104.0, "volume": 1.0},
        {"name": "VIX", "ticker": "^VIX", "date": date(2024, 1, 2), "open": 1.0, "high": 1.0, "low": 1.0, "close": 18.0, "adj_close": 18.0, "volume": 1.0},
    ]
    cleaned = clean_macro_daily(pl.DataFrame(rows, schema=RAW_DAILY_SCHEMA, orient="row"))
    assert cleaned.select("name", "date").rows() == [
        ("DXY", date(2024, 1, 2)), ("QQQ", date(2024, 1, 1)), ("QQQ", date(2024, 1, 2)), ("VIX", date(2024, 1, 2)),
    ]
    assert cleaned.filter(pl.col("name") == "QQQ").sort("date")["close"].to_list() == [100.0, 101.0]  # 重复日保留最后一条
    assert cleaned["adj_close"].null_count() == 0
    with pytest.raises(ValueError, match="缺少列"):
        clean_macro_daily(cleaned.drop("adj_close"))


def test_macro_health_counts_days_gaps_and_first_valid_state():
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2024, 12, 31))
    daily = add_macro_states(make_synthetic_macro(params, seed=9), params)
    health = macro_health(daily, params)
    days = weekdays(params.start, params.end)
    needs = {"QQQ": mc.MA_DAYS - 1, "DXY": mc.RET_DAYS, "VIX": 0}  # 分量首次有值需要的历史长度
    for row in health.per_ticker.to_dicts():
        name = row["name"]
        part = daily.filter(pl.col("name") == name).sort("date")
        assert row["ticker"] == mc.MACRO_TICKERS[name]
        assert row["n_days"] == len(days) == part.height
        assert row["first_date"] == days[0] and row["last_date"] == days[-1]
        assert row["days_behind_end"] == (params.end - days[-1]).days
        assert row["max_gap_days"] == max((b - a).days for a, b in zip(days[:-1], days[1:], strict=True))  # 周五 → 周一 = 3 天
        assert row["first_state_date"] == days[needs[name] + params.z_window_days - 1]
        assert row["n_clipped"] == int(sum((part[c].abs() >= params.z_clip).sum() for c in mc.FEATURE_GROUPS[name]))
    assert sorted(health.state_stats["feature"].to_list()) == sorted(MACRO_FEATURES)
    for row in health.state_stats.to_dicts():
        column = daily[row["feature"]]
        assert row["n_valid"] == column.len() - column.null_count()
        assert -params.z_clip <= row["min"] <= row["max"] <= params.z_clip
    report = health_summary_dict(health)
    assert set(report) == {"available_hour_utc", "z_window_days", "z_clip", "panel_end", "tickers", "per_ticker", "state_stats"}
    assert report["available_hour_utc"] == 22 and report["panel_end"] == "2024-12-31"
    json.dumps(report)  # 可直接落盘
    markdown = health_to_markdown(health)
    assert "D 22:00:00 UTC" in markdown and "## 各标的覆盖" in markdown and "first_state_date" in markdown
    with pytest.raises(ValueError, match="缺少标的"):
        macro_health(daily.filter(pl.col("name") != "VIX"), params)


def test_macro_params_are_validated():
    with pytest.raises(ValueError, match="不能早于"):
        MacroParams(file=unused_path(), start=date(2024, 1, 2), end=date(2024, 1, 1))
    with pytest.raises(ValueError, match="available_hour_utc"):
        MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 1, 2), available_hour_utc=24)
    with pytest.raises(ValueError, match="tickers"):
        MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 1, 2), tickers={"QQQ": "QQQ", "DXY": "DX-Y.NYB"})
    with pytest.raises(ValueError, match="z_window_days"):
        MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 1, 2), z_window_days=1)


# --------------------------------------------------------------------------------------
# 4. 配置、拉取与落盘脚本
# --------------------------------------------------------------------------------------
def test_load_macro_params_reads_the_config_section(tmp_path):
    cfg = {
        "macro": {
            "file": str(tmp_path / "m.parquet"), "start": "2023-01-02", "z_window_days": 40, "z_clip": 4,
            "tickers": {"QQQ": "QQQ", "DXY": "DX-Y.NYB", "VIX": "^VIX"}, "proxy": "http://config:1",
        }
    }
    tickers = {"QQQ": "QQQ", "DXY": "DX-Y.NYB", "VIX": "^VIX"}
    params = load_macro_params(cfg, data_end=datetime(2024, 6, 30, 23, tzinfo=UTC))
    assert params == MacroParams(
        file=tmp_path / "m.parquet", start=date(2023, 1, 2), end=date(2024, 6, 30),
        z_window_days=40, z_clip=4.0, tickers=tickers, proxy="http://config:1",
    )
    assert load_macro_params(cfg, data_end=datetime(2024, 6, 30, tzinfo=UTC), proxy="http://cli:2").proxy == "http://cli:2"
    assert load_macro_params({**cfg, "macro": {**cfg["macro"], "end": "2024-03-31"}}, data_end=datetime(2024, 6, 30, tzinfo=UTC)).end == date(2024, 3, 31)
    defaults = load_macro_params({}, data_end=datetime(2024, 6, 30, tzinfo=UTC))
    assert (defaults.start, defaults.end, defaults.available_hour_utc, defaults.z_window_days, defaults.z_clip) == (
        date(2022, 8, 1), date(2024, 6, 30), 22, 60, 5.0
    )
    assert defaults.file == REPO_ROOT / "data" / "macro" / "macro_daily.parquet" and defaults.tickers == mc.MACRO_TICKERS
    with pytest.raises(ValueError, match="无法确定 macro.end"):
        load_macro_params({}, data_end=None)
    with pytest.raises(ValueError, match="不认识的参数"):
        load_macro_params({"macro": {"end": "2024-01-01", "lookahead": True}}, data_end=None)


@pytest.mark.parametrize("name", ["p4_cta_long_short", "p4_cta_long_only", "p4_cta_ls_fguard"])
def test_cta_configs_cannot_override_the_macro_alignment(name):
    """分支配置里没有 macro 段：宏观对齐口径只在共享配置 configs/base.yaml 里声明，分支无法各自改写。"""
    cfg = load_config(REPO_ROOT / "configs" / "cta" / f"{name}.yaml")
    assert "macro" not in cfg


def test_base_config_pins_the_22_utc_alignment():
    """共享数据底座配置（两个分支共用）锁定了宏观对齐口径：交易日 D 的日线从 D 22:00 UTC 起才可见。"""
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    assert cfg["macro"]["available_hour_utc"] == 22 and cfg["macro"]["start"] == "2022-08-01"
    params = load_macro_params(cfg, data_end=datetime(2026, 11, 30, 23, tzinfo=UTC))
    assert (params.available_hour_utc, params.z_window_days, params.z_clip) == (22, 60, 5.0)
    assert params.tickers == {"QQQ": "QQQ", "DXY": "DX-Y.NYB", "VIX": "^VIX"} and params.proxy is None
    assert params.start == date(2022, 8, 1) and params.end == date(2026, 11, 30)  # macro.end: null = 面板终点
    assert params.file == REAL_FILE


def test_make_synthetic_macro_is_business_days_only():
    params = MacroParams(file=unused_path(), start=date(2023, 1, 2), end=date(2023, 4, 28))
    raw = make_synthetic_macro(params, seed=2)
    assert dict(raw.schema) == RAW_DAILY_SCHEMA and sorted(raw["name"].unique().to_list()) == sorted(MACRO_NAMES)
    dates = raw.filter(pl.col("name") == "DXY")["date"].to_list()
    assert dates == weekdays(params.start, params.end)
    assert (raw.select(pl.col(c).gt(0.0).all() for c in mc.PRICE_COLS).row(0) == (True,) * len(mc.PRICE_COLS))


def test_load_macro_daily_recomputes_states_from_the_raw_columns(tmp_path):
    """不信任落盘的状态列：读回时一律由原始收盘价按当前配置重算。"""
    params = MacroParams(file=tmp_path / "macro_daily.parquet", start=date(2023, 1, 2), end=date(2024, 12, 31))
    raw = custom_daily(11)
    stale = add_macro_states(raw, params).with_columns(pl.lit(999.0).alias(col) for col in (*RAW_STATES, *MACRO_FEATURES))
    stale.write_parquet(params.file)
    expected = add_macro_states(raw, params)
    assert_frame_equal(load_macro_daily(params), expected, check_exact=True)
    assert_frame_equal(
        load_macro_daily(replace(params, z_clip=2.0, available_hour_utc=20)), add_macro_states(raw, replace(params, z_clip=2.0, available_hour_utc=20)), check_exact=True
    )
    with pytest.raises(FileNotFoundError, match="build_macro"):
        load_macro_daily(replace(params, file=tmp_path / "missing.parquet"))


class FakeYFinance:
    """替身 yfinance：记录 download 的调用参数，返回预设的日线，不联网。"""

    def __init__(self) -> None:
        self.frames: dict[str, pd.DataFrame] = {}
        self.calls: list[dict] = []
        self.config = SimpleNamespace(network=SimpleNamespace(proxy=None))

    def download(self, ticker: str, start: str, end: str, **kwargs) -> pd.DataFrame:
        self.calls.append({"ticker": ticker, "start": start, "end": end, **kwargs})
        return self.frames[ticker]


@pytest.fixture
def fake_yfinance(monkeypatch) -> FakeYFinance:
    fake = FakeYFinance()
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    return fake


def yahoo_frame(stamps: list[str], *, tz: str | None = None) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(stamps), tz=tz, name="Date")
    n = len(stamps)
    return pd.DataFrame(
        {
            "Open": 100.0 + np.arange(n),
            "High": 112.0 + np.arange(n),
            "Low": 99.0 + np.arange(n),
            "Close": 110.0 + np.arange(n),
            "Adj Close": 90.0 + np.arange(n),  # 与 Close 明显不同，用来确认取的是未复权价
            "Volume": 1.0e6 * (1 + np.arange(n)),
        },
        index=index,
    )


def test_fetch_downloads_unadjusted_daily_bars(fake_yfinance):
    fake_yfinance.frames = {ticker: yahoo_frame(["2024-01-02", "2024-01-03"]) for ticker in mc.MACRO_TICKERS.values()}
    params = MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 1, 10), proxy="http://127.0.0.1:7897")
    daily = fetch_macro_daily(params)
    assert fake_yfinance.calls == [
        {
            "ticker": ticker, "start": "2024-01-01", "end": "2024-01-11",  # yfinance 的 end 不含：多取一天
            "auto_adjust": False, "actions": False, "progress": False, "threads": False,
        }
        for ticker in mc.MACRO_TICKERS.values()
    ]
    assert fake_yfinance.config.network.proxy == "http://127.0.0.1:7897"
    assert daily.schema == RAW_DAILY_SCHEMA
    assert daily.select("name", "ticker", "date").rows() == [
        ("DXY", "DX-Y.NYB", date(2024, 1, 2)), ("DXY", "DX-Y.NYB", date(2024, 1, 3)),
        ("QQQ", "QQQ", date(2024, 1, 2)), ("QQQ", "QQQ", date(2024, 1, 3)),
        ("VIX", "^VIX", date(2024, 1, 2)), ("VIX", "^VIX", date(2024, 1, 3)),
    ]
    qqq = daily.filter(pl.col("name") == "QQQ").sort("date")
    assert qqq["close"].to_list() == [110.0, 111.0] and qqq["adj_close"].to_list() == [90.0, 91.0]
    assert qqq["open"].to_list() == [100.0, 101.0] and qqq["volume"].to_list() == [1.0e6, 2.0e6]
    fetch_macro_daily(replace(params, proxy=None))  # 不设代理时不去改 yfinance / 环境自己的设置
    assert fake_yfinance.config.network.proxy == "http://127.0.0.1:7897"


@pytest.mark.parametrize(
    ("stamps", "tz", "expected"),
    [
        (["2024-01-02", "2024-07-02"], None, [date(2024, 1, 2), date(2024, 7, 2)]),  # 不带时区的交易所当地时间
        (["2024-01-02", "2024-07-02"], "America/New_York", [date(2024, 1, 2), date(2024, 7, 2)]),
        (["2024-01-02 05:00", "2024-07-02 04:00"], "UTC", [date(2024, 1, 2), date(2024, 7, 2)]),  # UTC 5:00 / 4:00 = 纽约零点
        (["2024-01-03 03:30"], "UTC", [date(2024, 1, 2)]),  # 纽约前一天 22:30
    ],
)
def test_fetch_maps_yahoo_stamps_to_the_exchange_date(fake_yfinance, stamps, tz, expected):
    frames = {ticker: yahoo_frame(stamps, tz=tz) for ticker in mc.MACRO_TICKERS.values()}
    frames["DX-Y.NYB"].columns = pd.MultiIndex.from_product([frames["DX-Y.NYB"].columns, ["DX-Y.NYB"]])  # 多级列
    fake_yfinance.frames = frames
    params = MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 12, 31))
    daily = fetch_macro_daily(params)
    for name in MACRO_NAMES:
        assert daily.filter(pl.col("name") == name).sort("date")["date"].to_list() == expected, name


def test_fetch_fails_loudly_when_a_ticker_returns_nothing(fake_yfinance):
    fake_yfinance.frames = {ticker: yahoo_frame(["2024-01-02"]) for ticker in mc.MACRO_TICKERS.values()}
    fake_yfinance.frames["DX-Y.NYB"] = pd.DataFrame()
    params = MacroParams(file=unused_path(), start=date(2024, 1, 1), end=date(2024, 1, 10))
    with pytest.raises(RuntimeError, match="没有返回 DXY"):
        fetch_macro_daily(params)


@pytest.mark.slow
def test_fetch_is_lazy_about_yfinance():
    """yfinance 是可选依赖 dl：不执行拉取就不导入。"""
    import subprocess

    code = "import sys; import src.data.macro, src.cta.pipeline, src.meta_ai; assert 'yfinance' not in sys.modules; print('ok')"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().endswith("ok")


def build_config(tmp_path: Path) -> tuple[Path, Path]:
    """把共享配置（configs/base.yaml）的路径改到临时目录（面板终点固定，便于断言）。"""
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    macro_file = tmp_path / "macro" / "macro_daily.parquet"
    cfg["data"]["end"] = "2024-12-31"
    cfg["macro"]["file"] = str(macro_file)
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    cfg["run"]["reports_dir"] = str(tmp_path / "reports")
    (tmp_path / "macro").mkdir()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path, macro_file


def test_build_macro_script_rebuilds_states_and_writes_health(tmp_path):
    path, macro_file = build_config(tmp_path)
    params = MacroParams(file=macro_file, start=date(2023, 1, 2), end=date(2024, 12, 31))
    make_synthetic_macro(params, seed=1).write_parquet(macro_file)
    assert build_macro(["--config", str(path), "--rebuild-only"]) == 0
    written = pl.read_parquet(macro_file)
    assert written.columns == [*RAW_DAILY_SCHEMA, *RAW_STATES, *MACRO_FEATURES, "available_ts"]
    assert written["available_ts"].dt.hour().unique().to_list() == [22]
    for folder in (tmp_path / "outputs" / "macro_health", tmp_path / "reports" / "health" / "macro_health"):
        assert sorted(p.name for p in folder.iterdir()) == ["macro_health.json", "macro_health.md"]
    report = json.loads((tmp_path / "reports" / "health" / "macro_health" / "macro_health.json").read_text(encoding="utf-8"))
    assert report["available_hour_utc"] == 22 and report["panel_end"] == "2024-12-31"
    assert set(report["tickers"]) == set(MACRO_NAMES)
    assert {row["name"]: row["n_days"] for row in report["per_ticker"]} == dict.fromkeys(MACRO_NAMES, len(weekdays(params.start, params.end)))
    markdown = (tmp_path / "reports" / "health" / "macro_health" / "macro_health.md").read_text(encoding="utf-8")
    assert "D 22:00:00 UTC" in markdown and "| QQQ |" in markdown
    assert not (tmp_path / "reports" / "macro_health").exists()  # 旧的落盘位置不再写入


def test_build_macro_script_keeps_a_custom_report_dir_out_of_the_repo(tmp_path):
    path, macro_file = build_config(tmp_path)
    make_synthetic_macro(MacroParams(file=macro_file, start=date(2023, 1, 2), end=date(2024, 12, 31)), seed=1).write_parquet(macro_file)
    custom = tmp_path / "custom_health"
    assert build_macro(["--config", str(path), "--rebuild-only", "--report-dir", str(custom)]) == 0
    assert sorted(p.name for p in custom.iterdir()) == ["macro_health.json", "macro_health.md"]
    assert not (tmp_path / "reports").exists() and not (tmp_path / "outputs").exists()


def test_build_macro_script_fetches_with_the_proxy(fake_yfinance, tmp_path):
    path, macro_file = build_config(tmp_path)
    fake_yfinance.frames = {ticker: yahoo_frame(["2024-01-02", "2024-01-03"]) for ticker in mc.MACRO_TICKERS.values()}
    assert build_macro(["--config", str(path), "--proxy", "http://127.0.0.1:7897"]) == 0
    assert [call["ticker"] for call in fake_yfinance.calls] == list(mc.MACRO_TICKERS.values())
    assert all(call["start"] == "2022-08-01" and call["end"] == "2025-01-01" for call in fake_yfinance.calls)
    assert fake_yfinance.config.network.proxy == "http://127.0.0.1:7897"
    assert pl.read_parquet(macro_file, columns=["name"])["name"].value_counts().sort("name")["count"].to_list() == [2, 2, 2]


@pytest.mark.skipif(not REAL_FILE.exists(), reason="本地没有宏观日线（先执行 scripts/build_macro.py）")
@pytest.mark.slow
def test_real_macro_file_becomes_visible_at_22_utc_only():
    """真实日线（含提前收盘、临时休市等不规则日历）：整段逐小时对照“按 D 22:00 UTC 向后 asof”的参照。"""
    raw = clean_macro_daily(pl.read_parquet(REAL_FILE, columns=list(RAW_DAILY_SCHEMA)))
    params = MacroParams(file=REAL_FILE, start=raw["date"].min(), end=raw["date"].max())
    daily = add_macro_states(raw, params)
    assert daily["available_ts"].to_list() == [at(d, 22) for d in daily["date"].to_list()]
    stamps = hourly(at(params.start, 0), at(params.end, 23))
    aligned = align_macro_hourly(daily, stamps)
    events = {name: daily.filter(pl.col("name") == name).sort("date") for name in MACRO_NAMES}
    for name in MACRO_NAMES:
        part = events[name]
        for col in mc.FEATURE_GROUPS[name]:
            # 参照：可见时刻 <= t 的最近一条**非 null** 状态
            known = [(a, v) for a, v in zip(part["available_ts"], part[col], strict=True) if v is not None]
            expected = []
            for stamp in stamps:
                past = [v for a, v in known if a <= stamp]
                expected.append(past[-1] if past else None)
            assert aligned[col].to_list() == expected, f"{name}.{col}"
    # 实际数据上的照查：QQQ 的每个交易日 D，21:00 还是前一交易日的状态，22:00 起才是当日状态
    qqq = events["QQQ"].filter(pl.col("qqq_ret_5d_z").is_not_null()).sort("date")
    own = qqq["qqq_ret_5d_z"].to_numpy()
    before = np.array(align_macro_hourly(daily, [at(d, 21) for d in qqq["date"].to_list()])["qqq_ret_5d_z"].to_list(), dtype=float)
    at_close = np.array(align_macro_hourly(daily, [at(d, 22) for d in qqq["date"].to_list()])["qqq_ret_5d_z"].to_list(), dtype=float)
    assert qqq.height > 500
    assert (before != own).mean() > 0.95  # 21:00 看到的是前一交易日
    assert (at_close == own).all()  # 22:00 看到的是当日
    midnight = np.array(align_macro_hourly(daily, [at(d, 0) for d in qqq["date"].to_list()])["qqq_ret_5d_z"].to_list(), dtype=float)
    assert np.array_equal(midnight, before, equal_nan=True)  # 严禁的“对齐到 D 00:00 UTC”会给出完全不同的值
