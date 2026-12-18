"""阶段四 CTA 的防泄露与撮合账务测试（docs/PHASE4_CTA_SPEC.md 第 5 节，闸门强制）。

覆盖三层：
1. **币池**（``src/cta/universe.py``）：月初只用 ``<= month_start - 1h`` 的历史；上市时长 / 稳定币 / 缺线率 / ADV 各条件；
   在满足条件的合约里取前 N；与裁判层 ``add_universe_mask`` 口径的对照。
2. **信号**（``src/cta/signals.py``）：4H 聚合与闭合时刻、σ / TR / ATR / 多尺度 TSMOM / 不含当前柱的 Donchian / funding_last
   逐项与 numpy 手算一致，满窗才有效，缺线的柱被跳过。
3. **引擎**（``src/cta/backtester.py``）：信号与成交的时间错位、ATR 等风险定仓、跳空止损保守成交、吊灯止损单调性、
   资金费率方向与手算账务闭环（1e-10）、杠杆上限、月度币池隔离、委托顺延与作废、缺线强平、BTC 买入持有参照。

最后是零前视防泄露扰动测试（篡改 T 之后的全部行情，T 及之前的币池 / 信号 / 交易 / 止损线 / 净值逐位不变）、
账务恒等式、锁定配置与 ``--smoke-test`` 全链路。

撮合测试里的 1H K 线与 4H 信号柱都是手工构造的，不经过指标公式，便于逐笔核对。
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from scripts.run_phase4_cta import main as cta_cli
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta.signals import SignalParams, add_indicators, aggregate_bars, compute_signals, is_valid_bar, signal_columns
from src.cta.universe import (
    POOL_SCHEMA,
    SNAPSHOT_SCHEMA,
    UniverseParams,
    month_floor,
    month_starts,
    monthly_pool,
    monthly_pools,
    next_month,
    pool_members,
)
from src.data.panel_builder import PANEL_SCHEMA
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.judge import backtester as bt
from src.judge import metrics as mt
from src.judge.universe import DEFAULT_STABLECOIN_BASES, add_symbol_history, add_universe_mask

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
SYM = "AAA/USDT:USDT"
QV = 5_000_000.0  # 每小时成交额：30 天日均 = 5e6 × 24 = 1.2 亿 > 阶段四的 1 亿门槛
FEE = 0.0008
HOUR = dt.timedelta(hours=1)
POOL = UniverseParams(min_adv_usd=100_000_000, top_n=10)
IN_POOL = pl.col("pool_rank") <= POOL.top_n  # 截面里的币池成员（pool_rank 是全部合格合约内的名次）
CTA_CONFIGS = ("p4_cta_long_short", "p4_cta_long_only", "p4_cta_ls_fguard")
DETAIL_FILES = ("hourly_ledger.csv", "daily_nav.csv", "trades.csv", "stop_history.csv", "monthly_pools.csv", "signals_4h.parquet")
SIGNAL_NUMERIC = (
    "open", "high", "low", "close", "n_bars", "quote_volume", "funding_last", "log_ret", "sigma", "true_range", "atr",
    "momentum_18", "momentum_60", "momentum_180", "score", "donchian_high", "donchian_low",
)
TRADE_ENTRY_FIELDS = (
    "symbol", "side", "signal_time", "entry_time", "entry_price", "qty", "notional", "weight", "equity_at_entry", "crowd_mult",
    "adv_rank", "atr_signal", "atr_frac", "stop_initial",
)


def at(hours: int) -> dt.datetime:
    return T0 + dt.timedelta(hours=hours)


def month(year: int, month_: int) -> dt.datetime:
    return dt.datetime(year, month_, 1, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# 手工构造 1H K 线与 4H 信号柱
# --------------------------------------------------------------------------------------
def flat(n: int, price: float = 100.0) -> dict[int, tuple]:
    """``n`` 根价格恒定的 1H K 线：``小时 -> (open, high, low, close, funding_rate)``。"""
    return {h: (price, price, price, price, 0.0) for h in range(n)}


def panel_from(bars: dict[str, dict[int, tuple]], *, start: dt.datetime = T0) -> pl.DataFrame:
    """``symbol -> {小时偏移: (open, high, low, close, funding_rate[, quote_volume])}`` → 列与真实面板一致的 1H 面板。

    某个小时不在字典里就是缺线；第 6 项给出成交额（缺省 ``QV``），传 0 即停摆 / 下架后的僵尸 K 线。
    """
    columns: dict[str, list] = {name: [] for name in PANEL_SCHEMA}
    for symbol, rows in bars.items():
        for hour in sorted(rows):
            row = rows[hour]
            quote_volume = row[5] if len(row) > 5 else QV
            values = {
                "timestamp": start + dt.timedelta(hours=hour),
                "symbol": symbol,
                "open": row[0],
                "high": row[1],
                "low": row[2],
                "close": row[3],
                "volume": quote_volume / row[3],
                "quote_volume": quote_volume,
                "count": 10,
                "taker_buy_volume": quote_volume / row[3] / 2,
                "taker_buy_quote_volume": quote_volume / 2,
                "mark_close": row[3],
                "funding_rate": row[4],
            }
            for name, value in values.items():
                columns[name].append(value)
    frame = pl.DataFrame(columns)
    return frame.select([pl.col(name).cast(dtype) for name, dtype in PANEL_SCHEMA.items()]).sort(["timestamp", "symbol"])


def bar(
    close_hour: int,
    close: float,
    score: float,
    *,
    atr: float = 2.0,
    high: float | None = None,
    low: float | None = None,
    dhigh: float | None = None,
    dlow: float | None = None,
    funding_last: float | None = None,
) -> tuple:
    """一根在 ``close_hour`` 闭合的 4H 信号柱；缺省上下通道包住收盘价（多空都不触发）。"""
    return (
        close_hour,
        close if high is None else high,
        close if low is None else low,
        close,
        score,
        close + 1.0 if dhigh is None else dhigh,
        close - 1.0 if dlow is None else dlow,
        atr,
        funding_last,
    )


def breakout(close_hour: int, close: float, score: float = 0.5, **kwargs) -> tuple:
    """向上突破柱：``close > donchian_high`` 且 ``score > 0.25``（向下不突破）。"""
    return bar(close_hour, close, score, dhigh=close - 1.0, dlow=close - 1.0, **kwargs)


def breakdown(close_hour: int, close: float, score: float = -0.5, **kwargs) -> tuple:
    """向下突破柱：``close < donchian_low`` 且 ``score < -0.25``（向上不突破）。"""
    return bar(close_hour, close, score, dhigh=close + 1.0, dlow=close + 1.0, **kwargs)


def signal_frame(symbol: str, bars: list[tuple], *, start: dt.datetime = T0) -> pl.DataFrame:
    """手工给定的 4H 信号柱 → 引擎读取的信号表（未用到的列为 null）。"""
    values: list[dict] = []
    for close_hour, high, low, close, score, dhigh, dlow, atr, funding_last in bars:
        close_time = start + dt.timedelta(hours=close_hour)
        values.append(
            {
                "symbol": symbol,
                "bar_time": close_time - dt.timedelta(hours=4),
                "close_time": close_time,
                "last_bar_ts": close_time - HOUR,
                "n_bars": 4,
                "open": close,
                "high": high,
                "low": low,
                "close": close,
                "quote_volume": 4 * QV,
                "funding_last": funding_last,
                "atr": atr,
                "score": score,
                "donchian_high": dhigh,
                "donchian_low": dlow,
            }
        )
    schema = {
        name: pl.String if name == "symbol" else pl.Int64 if name == "n_bars" else pl.Datetime("ms", "UTC")
        if name in ("bar_time", "close_time", "last_bar_ts") else pl.Float64
        for name in signal_columns()
    }
    data = {name: [value[name] for value in values] for name in values[0]} if values else {}
    frame = pl.DataFrame(data, schema={name: schema[name] for name in data})
    return frame.select([pl.col(name).cast(schema[name]) if name in frame.columns else pl.lit(None, dtype=schema[name]).alias(name)
                         for name in signal_columns()])


def run(
    panel: pl.DataFrame,
    signals: pl.DataFrame,
    pools: dict[dt.datetime, list[str]],
    start: dt.datetime,
    end: dt.datetime,
    *,
    rules: cta.RuleParams | None = None,
    sizing: cta.SizingParams | None = None,
    engine: cta.EngineParams | None = None,
    fee: float = FEE,
    symbols: list[str] | None = None,
) -> cta.EngineResult:
    symbols = symbols or sorted(panel["symbol"].unique().to_list())
    bars = cta.build_hourly_bars(panel, symbols, start, end)
    return cta.run_engine(
        bars, signals, pools, rules or cta.RuleParams(), sizing or cta.SizingParams(), engine or cta.EngineParams(), fee
    )


def single(start: dt.datetime, n_hours: int, bars: dict[int, tuple], signals: list[tuple], **kwargs) -> cta.EngineResult:
    """单合约场景：窗口 ``[start, start + n_hours - 1h]``，合约一直在当月币池里。"""
    panel = panel_from({SYM: bars}, start=start)
    end = start + dt.timedelta(hours=n_hours - 1)
    return run(panel, signal_frame(SYM, signals, start=start), {month_floor(start): [SYM]}, start, end, **kwargs)


def trade(result: cta.EngineResult, index: int = 0) -> dict:
    return result.trades.row(index, named=True)


# ======================================================================================
# 一、月度币池
# ======================================================================================
def universe_panel(extra: dict[str, dict[int, tuple]] | None = None, *, months: int = 2) -> pl.DataFrame:
    """从 2023-12-01 起的规则面板：``months`` 个自然月 + 31 天，12 个合约成交额递减且都过 1 亿门槛。"""
    n_hours = 24 * 30 * months + 24 * 31
    bars: dict[str, dict[int, tuple]] = {}
    for i in range(12):  # 日均成交额 = 5e6 × 24 × 2^(1 − i/11)：S00 2.4 亿递减到 S11 1.2 亿
        hourly = QV * 2.0 ** (1 - i / 11)
        bars[f"S{i:02d}/USDT:USDT"] = {h: (100.0, 100.0, 100.0, 100.0, 0.0, hourly) for h in range(n_hours)}
    bars.update(extra or {})
    return panel_from(bars, start=dt.datetime(2023, 12, 1, tzinfo=UTC))


def test_pool_uses_only_history_before_month_start():
    panel = universe_panel()
    target = month(2024, 1)
    base = monthly_pool(panel, target, POOL)
    # 月初当根及之后的 K 线被篡改（成交额暴增、价格翻转），这个月初的币池不能变
    future = pl.col("timestamp") >= target
    tampered = panel.with_columns(
        [pl.when(future).then(1.0).otherwise(pl.col(name)).alias(name) for name in ("open", "high", "low", "close")]
        + [
            pl.when(future).then(1e12).otherwise(pl.col("quote_volume")).alias("quote_volume"),
            pl.when(future).then(0.5).otherwise(pl.col("funding_rate")).alias("funding_rate"),
        ]
    )
    assert tampered.filter(future)["quote_volume"].max() == 1e12
    assert tampered.filter(~future).equals(panel.filter(~future))
    assert monthly_pool(tampered, target, POOL).equals(base)
    # 正向对照：同样的篡改改变了下一个月（历史里含被篡改的 K 线）的币池
    assert monthly_pool(tampered, month(2024, 2), POOL)["adv_usd"].max() > 1e11
    assert monthly_pool(panel, month(2024, 2), POOL)["adv_usd"].max() < 1e9


def test_pool_is_top_n_among_eligible_contracts():
    n_hours = 24 * 30 + 24 * 31
    # ENA：成交额全市场第一，但截至 2023-12-31 23:00 只有 700 根 K 线（上市不满 30 天）
    ena = {h: (100.0, 100.0, 100.0, 100.0, 0.0, 5e9) for h in range(44, n_hours)}
    snapshot = monthly_pool(universe_panel({"ENA/USDT:USDT": ena}), month(2024, 1), POOL)
    pool = snapshot.filter(IN_POOL)
    assert pool["symbol"].to_list() == [f"S{i:02d}/USDT:USDT" for i in range(10)]
    assert pool["pool_rank"].to_list() == list(range(1, 11))
    assert pool["in_judge_mask"].to_list() == [True] * 9 + [False]
    row = snapshot.filter(pl.col("symbol") == "ENA/USDT:USDT").row(0, named=True)
    assert (row["n_bars_cum"], row["adv_rank"], row["eligible"], row["tradable"], row["pool_rank"]) == (700, 1, False, False, None)
    tenth = snapshot.filter(pl.col("symbol") == "S09/USDT:USDT").row(0, named=True)
    # 裁判层“先排名后筛选”的口径：ENA 占掉第 1 名，S09 的 adv_rank 是 11，tradable 为假，币池只有 9 个
    assert (tenth["adv_rank"], tenth["tradable"], tenth["pool_rank"]) == (11, False, 10)
    assert snapshot.filter(pl.col("tradable"))["symbol"].to_list() == [f"S{i:02d}/USDT:USDT" for i in range(9)]


def test_pool_matches_judge_mask_when_no_excluded_contract_outranks_an_eligible_one():
    panel = universe_panel()
    for target in (month(2024, 1), month(2024, 2)):
        snapshot = monthly_pool(panel, target, POOL)
        assert snapshot.columns == list(SNAPSHOT_SCHEMA)
        # 与裁判层 add_universe_mask 的 tradable 逐个一致（没有“被剔除的合约 ADV 靠前”的情况）
        history = add_symbol_history(
            panel.filter(pl.col("timestamp") <= target - HOUR)
            .select("symbol", "timestamp", "close", "quote_volume")
            .sort(["symbol", "timestamp"]),
            POOL,
        )
        grid = history.filter(pl.col("timestamp") == pl.col("timestamp").max().over("symbol")).with_columns(
            pl.lit(target, dtype=history.schema["timestamp"]).alias("timestamp")
        )
        judge = add_universe_mask(grid, history, POOL)
        assert snapshot.filter(IN_POOL)["symbol"].to_list() == judge.filter(pl.col("tradable"))["symbol"].to_list()
        assert int(snapshot.select((~IN_POOL).sum()).item()) == int((~judge["tradable"]).sum()) == 2  # 合格但排不进前 10 的 S10 / S11
        assert snapshot["tradable"].to_list() == snapshot["in_judge_mask"].to_list()


def test_pool_excludes_stablecoins_short_histories_and_stale_contracts():
    n_hours = 24 * 30 + 24 * 31  # 2023-12-01 00:00 ~ 2024-01-31 23:00；2024-01-01 的截面只用前 744 小时
    target = month(2024, 1)
    last_valid = target - dt.timedelta(hours=101)  # STALE 的末根 K 线：比月初早 101 小时
    stale_hours = range(0, int((last_valid - dt.datetime(2023, 12, 1, tzinfo=UTC)) / HOUR) + 1)
    extra = {
        "USDC/USDT:USDT": {h: (1.0, 1.0, 1.0, 1.0, 0.0, 1e9) for h in range(n_hours)},  # 稳定币：成交额再高也剔除
        "NEW/USDT:USDT": {h: (100.0, 100.0, 100.0, 100.0, 0.0, 1e9) for h in range(744 - 24 * 10, n_hours)},  # 上市 10 天
        "STALE/USDT:USDT": {h: (100.0, 100.0, 100.0, 100.0, 0.0, 1e9) for h in stale_hours},  # 100 小时前停止交易
    }
    snapshot = monthly_pool(universe_panel(extra), target, POOL)
    named = {row["symbol"]: row for row in snapshot.iter_rows(named=True)}
    assert named["USDC/USDT:USDT"]["is_stablecoin"] is True and named["USDC/USDT:USDT"]["eligible"] is False
    assert named["NEW/USDT:USDT"]["n_bars_cum"] == 24 * 10 and named["NEW/USDT:USDT"]["eligible"] is False
    stale = named["STALE/USDT:USDT"]
    # (month_start − 168h, month_start] 里的实际 K 线数：窗口从 2023-12-25 00:00 之后算起，STALE 只到第 643 小时
    window_rows = [h for h in stale_hours if h > 744 - 168]
    assert stale["last_bar_ts"] == last_valid and stale["bars_in_window"] == len(window_rows) == 67
    assert stale["missing_ratio"] == pytest.approx(1.0 - len(window_rows) / 168)
    assert stale["eligible"] is False and stale["price_valid"] is True
    # 末根 K 线无成交（停摆）同样不合格
    last = max(stale_hours)
    halted = {h: (100.0, 100.0, 100.0, 100.0, 0.0, 0.0 if h == last else 1e9) for h in stale_hours}
    panel = universe_panel({**extra, "STALE/USDT:USDT": halted})
    assert monthly_pool(panel, target, POOL).filter(pl.col("symbol") == "STALE/USDT:USDT")["price_valid"].to_list() == [False]
    assert snapshot.filter(IN_POOL)["symbol"].to_list() == [f"S{i:02d}/USDT:USDT" for i in range(10)]


def test_pool_takes_actual_count_when_fewer_than_top_n_qualify():
    panel = universe_panel()
    keep = ["S00/USDT:USDT", "S01/USDT:USDT", "S02/USDT:USDT"]
    thin = panel.filter(pl.col("symbol").is_in(keep))
    low = thin.filter(pl.col("symbol") != "S02/USDT:USDT").with_columns(
        pl.col("symbol").str.replace("S0", "L0").alias("symbol"), (pl.col("quote_volume") * 1e-3).alias("quote_volume")
    )
    pools = monthly_pools(pl.concat([thin, low], how="vertical"), month(2024, 1), dt.datetime(2024, 1, 31, 23, tzinfo=UTC), POOL)
    assert pools.columns == list(POOL_SCHEMA)
    assert pools["symbol"].to_list() == keep and pools["pool_rank"].to_list() == [1, 2, 3]
    assert pools["adv_usd"].to_list()[0] > 1e8


def test_month_starts_and_members():
    assert month_floor(dt.datetime(2024, 3, 15, 13, tzinfo=UTC)) == month(2024, 3)
    assert next_month(dt.datetime(2024, 12, 5, tzinfo=UTC)) == month(2025, 1)
    assert month_starts(month(2023, 12), dt.datetime(2024, 2, 20, 23, tzinfo=UTC)) == [month(2023, 12), month(2024, 1), month(2024, 2)]
    assert month_starts(dt.datetime(2024, 1, 15, tzinfo=UTC), dt.datetime(2024, 1, 20, tzinfo=UTC)) == [month(2024, 1)]
    assert month_starts(dt.datetime(2024, 1, 15, tzinfo=UTC), dt.datetime(2024, 1, 10, tzinfo=UTC)) == []
    pools = monthly_pools(universe_panel(months=2), dt.datetime(2024, 1, 20, tzinfo=UTC), dt.datetime(2024, 3, 10, tzinfo=UTC), POOL)
    stamps = [month(2024, 1), month(2024, 2), month(2024, 3)]
    assert pools["month_start"].unique().sort().to_list() == stamps
    members = pool_members(pools)
    assert list(members) == stamps
    assert all(group == [f"S{i:02d}/USDT:USDT" for i in range(10)] for group in members.values())
    assert monthly_pools(universe_panel(), dt.datetime(2024, 1, 15, tzinfo=UTC), dt.datetime(2024, 1, 10, tzinfo=UTC), POOL).is_empty()


# ======================================================================================
# 二、4H 聚合与信号
# ======================================================================================
BAR_FILES = ("symbol", "bar_time", "close_time", "open", "high", "low", "close", "n_bars", "quote_volume", "last_bar_ts", "funding_last", "taker_buy_quote_volume")  # 末列是 Stage 2 新增


def test_aggregate_bars_groups_by_utc_4h_and_exposes_at_close_time():
    rows = {h: (100.0 + h, 101.0 + h, 99.0 + h, 100.5 + h, 0.0, 1_000.0) for h in range(10)}
    rows[2] = (102.0, 103.0, 101.0, 102.5, 0.0, 2_000.0)
    del rows[6]  # [04,08) 只剩 3 根有效 K 线：保留
    del rows[9]  # [08,12) 只剩 2 根：整柱丢弃
    panel = panel_from({SYM: rows}, start=dt.datetime(2024, 1, 1, 1, tzinfo=UTC))  # 面板从 01:00 开始：验证按 UTC 整点截断
    bars = aggregate_bars(panel)
    assert bars.columns == list(BAR_FILES)
    first = bars.row(0, named=True)
    assert first["bar_time"] == T0 and first["close_time"] == at(4)  # [00:00, 04:00) 在 04:00 才闭合可见
    assert (first["open"], first["high"], first["low"], first["close"]) == (100.0, 103.0, 99.0, 102.5)  # first / max / min / last
    assert first["n_bars"] == 3 and first["quote_volume"] == 4_000.0
    assert first["taker_buy_quote_volume"] == 2_000.0  # Stage 2：主动买入成交额同步求和（panel_from 取成交额的一半）
    assert first["last_bar_ts"] == dt.datetime(2024, 1, 1, 3, tzinfo=UTC)
    assert bars["n_bars"].to_list() == [3, 3]
    assert bars["close_time"].to_list() == [at(4), at(8)]


def test_aggregate_bars_drop_bars_with_fewer_than_min_bars_and_treat_zombie_rows_as_invalid():
    rows = flat(8)
    rows[5] = (100.0, 100.0, 100.0, 100.0, 0.0, 0.0)  # 停摆小时：价格在、没有成交
    assert aggregate_bars(panel_from({SYM: rows}))["n_bars"].to_list() == [4, 3]
    rows[6] = (100.0, 100.0, 100.0, 100.0, 0.0, 0.0)
    assert aggregate_bars(panel_from({SYM: rows}))["n_bars"].to_list() == [4]
    broken = panel_from(
        {SYM: {0: (100.0, 100.0, 100.0, 100.0, 0.0, 0.0), 1: (0.0, 100.0, 100.0, 100.0, 0.0), 2: (100.0, 100.0, None, 100.0, 0.0)}}
    )
    assert broken.select(is_valid_bar().alias("valid"))["valid"].to_list() == [False, False, False]
    assert aggregate_bars(broken).is_empty()


def test_indicators_match_numpy_on_a_regular_series():
    rng = np.random.default_rng(0)
    n = 260
    c_open = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    c_close = c_open * np.exp(rng.normal(0.0, 0.01, size=n))
    c_high = np.maximum(c_open, c_close) * (1 + np.abs(rng.normal(0.0, 0.003, size=n)))
    c_low = np.minimum(c_open, c_close) * (1 - np.abs(rng.normal(0.0, 0.003, size=n)))
    hourly: dict[int, tuple] = {}
    for i in range(n):  # 每根 4H 柱由 4 根 1H 拼成，聚合后恰好是 (c_open, c_high, c_low, c_close)
        mids = np.linspace(c_open[i], c_close[i], 5)[1:-1]
        ticks = [c_open[i], *mids, c_close[i]]
        for k in range(4):
            hourly[4 * i + k] = (ticks[k], c_high[i], c_low[i], ticks[k + 1], 0.0001 if (4 * i + k) % 8 == 0 else 0.0)
    signals = compute_signals(panel_from({SYM: hourly}))
    assert signals.columns == signal_columns()

    def arr(name: str) -> np.ndarray:
        return signals[name].to_numpy().astype(float)

    log_ret = np.r_[np.nan, np.log(c_close[1:]) - np.log(c_close[:-1])]
    np.testing.assert_array_equal(arr("log_ret"), log_ret)
    expected_sigma, expected_atr, tr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    tr[1:] = np.maximum.reduce([c_high[1:] - c_low[1:], np.abs(c_high[1:] - c_close[:-1]), np.abs(c_low[1:] - c_close[:-1])])
    for i in range(n):
        if i >= 60:
            expected_sigma[i] = np.std(log_ret[i - 59 : i + 1], ddof=1)
        if i >= 14:
            expected_atr[i] = tr[i - 13 : i + 1].mean()
    np.testing.assert_allclose(arr("sigma"), expected_sigma, rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(arr("true_range"), tr, rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(arr("atr"), expected_atr, rtol=1e-12, atol=0, equal_nan=True)
    momenta = []
    for k in (18, 60, 180):
        expected = np.full(n, np.nan)
        for i in range(max(k, 60), n):
            expected[i] = math.tanh(math.log(c_close[i] / c_close[i - k]) / (max(expected_sigma[i], 1e-8) * math.sqrt(k)))
        # 动量在 0 附近时相对误差没有意义，给一个远小于任何阈值（0.25 / 0）的绝对容差
        np.testing.assert_allclose(arr(f"momentum_{k}"), expected, rtol=1e-12, atol=1e-12, equal_nan=True)
        momenta.append(expected)
    score = np.mean(momenta, axis=0)  # 任一缺失即为 NaN
    np.testing.assert_allclose(arr("score"), score, rtol=1e-12, atol=1e-12, equal_nan=True)
    donchian_high, donchian_low = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(20, n):
        donchian_high[i] = c_high[i - 20 : i].max()
        donchian_low[i] = c_low[i - 20 : i].min()
    np.testing.assert_allclose(arr("donchian_high"), donchian_high, rtol=1e-12, atol=0, equal_nan=True)
    np.testing.assert_allclose(arr("donchian_low"), donchian_low, rtol=1e-12, atol=0, equal_nan=True)
    # 满窗才有效：首根没有前收盘，σ / ATR / S / 通道分别在满 60 / 14 / 180 / 20 根后才有值
    assert [signals[name].is_null().sum() for name in ("log_ret", "sigma", "atr", "score", "donchian_high")] == [1, 60, 14, 180, 20]
    assert signals["funding_last"].to_list() == [0.0001] * n  # 每 8 小时结算一次，非结算小时向前填充


def test_donchian_channel_excludes_the_current_bar():
    rows = flat(84)  # 21 根 4H 柱
    for h in range(80, 84):  # 第 21 根柱创出新高、新低
        rows[h] = (100.0, 150.0, 50.0, 100.0, 0.0)
    signals = compute_signals(panel_from({SYM: rows}))
    assert signals["donchian_high"].to_list() == [None] * 20 + [100.0]
    assert signals["donchian_low"].to_list() == [None] * 20 + [100.0]


def test_signal_windows_count_retained_bars_and_funding_last_is_as_of_the_bar():
    rows = {h: (100.0 + h * 0.1, 100.5 + h * 0.1, 99.5 + h * 0.1, 100.2 + h * 0.1, 0.0001 if h % 8 == 0 else 0.0) for h in range(96)}
    for h in (20, 21, 22):  # [20,24) 的 4H 柱只剩 1 根有效 K 线：整柱丢弃
        del rows[h]
    del rows[47]  # [44,48) 保留 3 根，但最后一根缺失：柱内最后一根有效 K 线是 46 点
    panel = panel_from({SYM: rows})
    bars = aggregate_bars(panel)
    assert bars["bar_time"].to_list() == [at(4 * i) for i in range(24) if i != 5]
    assert bars["close_time"].to_list() == [at(4 * i + 4) for i in range(24) if i != 5]
    eleventh = bars.row(10, named=True)  # 保留柱按时间排第 11 的是 [44,48)
    assert eleventh["bar_time"] == at(44) and eleventh["n_bars"] == 3
    assert eleventh["last_bar_ts"] == at(46)
    assert eleventh["funding_last"] == 0.0001  # [44,48) 内没有结算，取之前最近一次：40 点的 0.0001
    assert bars.row(9, named=True)["funding_last"] == 0.0001
    signals = add_indicators(bars)
    assert signals["log_ret"].null_count() == 1  # 丢掉一柱后，柱与柱之间仍只有首根没有前收盘
    assert signals["atr"].is_null().sum() == 14  # 满窗按“保留下来的柱”数


def test_signal_params_are_validated():
    with pytest.raises(ValueError, match="bar_hours"):
        SignalParams(bar_hours=5)
    with pytest.raises(ValueError, match="min_bars_per_bar"):
        SignalParams(min_bars_per_bar=5)
    with pytest.raises(ValueError, match="tsmom_lookbacks"):
        SignalParams(tsmom_lookbacks=(18, 18))
    with pytest.raises(ValueError, match="entry_score"):
        SignalParams(entry_score=1.5)


def test_score_is_null_when_any_lookback_is_missing():
    rows = {h: (100.0 + h * 0.01, 100.1 + h * 0.01, 99.9 + h * 0.01, 100.05 + h * 0.01, 0.0) for h in range(4 * 200)}
    signals = compute_signals(panel_from({SYM: rows}), SignalParams(vol_window=20, atr_window=5, donchian_window=5))
    assert signals.height == 200
    # 第 70 根柱：18 / 60 两档动量齐全、180 档缺失 → S 为空（不能取前两档的均值）
    assert signals["momentum_18"][70] is not None and signals["momentum_60"][70] is not None
    assert signals["momentum_180"][70] is None and signals["score"][70] is None
    assert signals["score"][:180].is_null().all()
    assert signals["score"][180] == pytest.approx(
        (signals["momentum_18"][180] + signals["momentum_60"][180] + signals["momentum_180"][180]) / 3, rel=1e-15
    )


# ======================================================================================
# 三、引擎：时间错位、定仓、止损、资金费、杠杆、币池隔离、委托、缺线
# ======================================================================================
def test_entry_fills_at_the_next_1h_open_with_atr_risk_sizing():
    rows = flat(24)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0001)  # 信号柱闭合后第一根 1H K 线：开盘价不等于信号柱收盘价
    rows[8] = (105.0, 106.0, 104.0, 105.0, 0.0)
    result = single(T0, 24, rows, [breakout(4, 100.0), bar(8, 101.5, -0.1)])
    assert result.trades.height == 1
    row = trade(result)
    assert row["side"] == "long" and row["signal_time"] == at(4)
    assert row["entry_time"] == at(4) and row["entry_price"] == 101.0  # T+4h 那根 1H K 线的 open，不是信号柱收盘价 100
    weight = 0.008 / (3.0 * (2.0 / 100.0))
    assert row["atr_frac"] == pytest.approx(0.02)
    assert row["weight"] == pytest.approx(weight, rel=1e-15) and row["notional"] == pytest.approx(weight, rel=1e-15)
    assert row["qty"] == pytest.approx(weight / 101.0, rel=1e-15) and row["equity_at_entry"] == 1.0
    assert row["stop_initial"] == pytest.approx(95.0)
    assert row["stop_final"] == pytest.approx(95.5)  # 衰减柱闭合时先按该柱更新吊灯线（max(95, 101.5 − 3 × 2)），再在开盘平仓
    assert row["exit_time"] == at(8) and row["exit_price"] == 105.0  # 趋势衰减：下一根 1H open 主动平仓
    assert row["exit_reason"] == "trend_decay" and row["holding_hours"] == 4.0 and row["is_open"] is False
    qty = weight / 101.0
    assert row["price_pnl"] == pytest.approx(qty * 4.0, rel=1e-15)
    assert row["fee_open"] == pytest.approx(weight * FEE, rel=1e-15)
    assert row["fee_exit"] == pytest.approx(qty * 105.0 * FEE, rel=1e-15)
    assert row["funding_pnl"] == pytest.approx(-qty * 101.5 * 0.0001, rel=1e-15)  # 建仓那根 K 线上的结算由多头承担
    expected = qty * 4.0 - weight * FEE - qty * 105.0 * FEE - qty * 101.5 * 0.0001
    assert row["net_pnl"] == pytest.approx(expected, rel=1e-15)
    assert result.equity[-1] == pytest.approx(1.0 + expected, rel=1e-15)
    held = [row["n_long"] for row in result.ledger.iter_rows(named=True)]
    assert held[:5] == [0, 0, 0, 0, 1] and held[5:8] == [1, 1, 1] and set(held[8:]) == {0}
    assert result.stops.row(0, named=True)["stop"] == pytest.approx(95.0)


def test_short_entry_and_decay_exit_are_symmetric():
    rows = flat(24)
    rows[4] = (99.0, 99.5, 98.5, 99.0, 0.0)
    rows[8] = (95.0, 96.0, 94.0, 95.0, 0.0)
    row = trade(single(T0, 24, rows, [breakdown(4, 100.0), bar(8, 99.0, 0.1)]))
    assert row["side"] == "short" and row["entry_time"] == at(4) and row["entry_price"] == 99.0
    assert row["stop_initial"] == pytest.approx(105.0)
    assert row["exit_time"] == at(8) and row["exit_price"] == 95.0 and row["exit_reason"] == "trend_decay"
    assert row["price_pnl"] == pytest.approx(row["qty"] * 4.0, rel=1e-15)


@pytest.mark.parametrize(
    "side, stop_bar, gapped",
    [
        ("long", (93.0, 94.0, 90.0, 93.0), True),  # 跳空低开：open 93 < P_stop 95
        ("long", (100.0, 101.0, 94.0, 100.5), False),  # 盘中触及
        ("short", (108.0, 110.0, 107.0, 109.0), True),  # 跳空高开：open 108 > P_stop 105
        ("short", (104.0, 106.0, 103.0, 104.5), False),  # 盘中触及
    ],
)
def test_stop_fills_conservatively_on_gaps(side: str, stop_bar: tuple, gapped: bool):
    rows = flat(24)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0) if side == "long" else (99.0, 99.5, 98.5, 99.0, 0.0)
    rows[6] = (*stop_bar, 0.0)
    result = single(T0, 24, rows, [breakout(4, 100.0) if side == "long" else breakdown(4, 100.0)])
    assert result.trades.height == 1
    row = trade(result)
    stop = 101.0 - 3.0 * 2.0 if side == "long" else 99.0 + 3.0 * 2.0
    assert row["side"] == side and row["exit_time"] == at(6) and row["exit_reason"] == "stop"
    assert row["stop_initial"] == stop == row["stop_final"]
    if gapped:
        assert row["exit_price"] == stop_bar[0] != row["stop_final"]  # 严格等于那根 1H K 线的 open，而不是 P_stop
    else:
        assert row["exit_price"] == row["stop_final"] == (95.0 if side == "long" else 105.0)
    # 平仓当刻的权益 = 前一小时权益 + 从前收盘到成交价的损益 − 平仓费（浮动盈亏已经在前一小时的权益里）
    ledger = result.ledger
    direction = 1.0 if side == "long" else -1.0
    moved = direction * row["qty"] * (row["exit_price"] - 100.0)
    assert ledger.row(6, named=True)["equity"] == pytest.approx(ledger.row(5, named=True)["equity"] + moved - row["fee_exit"], abs=1e-15)
    assert ledger.row(6, named=True)["fees"] == pytest.approx(row["fee_exit"], abs=1e-18)


def test_stop_is_checked_inside_the_entry_bar():
    rows = flat(16)
    rows[4] = (101.0, 102.0, 94.0, 101.0, 0.0)  # 建仓当根 K 线触及初始止损 95
    row = trade(single(T0, 16, rows, [breakout(4, 100.0)]))
    assert row["exit_time"] == at(4) and row["exit_price"] == 95.0 and row["exit_reason"] == "stop"
    assert row["holding_hours"] == 0.0 and row["funding_pnl"] == 0.0


def test_missing_bar_does_not_trigger_a_stop_or_a_funding_settlement():
    rows = flat(16)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    del rows[5]  # 持仓期间缺一根 K 线：没有高低价可供判断
    rows[6] = (101.0, 102.0, 94.0, 101.0, 0.0)
    row = trade(single(T0, 16, rows, [breakout(4, 100.0)]))
    assert row["exit_time"] == at(6) and row["exit_price"] == 95.0


def _chandelier_case(side: int) -> tuple[cta.EngineResult, list[tuple]]:
    """单边持仓 10 天：价格随机游走，信号柱的极值与柱内 1H K 线一致，ATR 恒为 1，入场后不再突破也不衰减。"""
    rng = np.random.default_rng(11)
    price, rows, closes = 100.0, {}, []
    for h in range(24 * 10):
        close = price + rng.normal(0.0, 0.4) * side
        high, low = max(price, close) + abs(rng.normal(0.0, 0.2)), min(price, close) - abs(rng.normal(0.0, 0.2))
        rows[h] = (price, high, low, close, 0.0)
        closes.append((high, low, close))
        price = close
    signals: list[tuple] = []
    for b in range(0, 24 * 10, 4):
        chunk = closes[b : b + 4]
        high, low, close = max(c[0] for c in chunk), min(c[1] for c in chunk), chunk[-1][2]
        if b == 0:
            first = breakout(0, 100.0, atr=1.0, high=high, low=low) if side == 1 else breakdown(0, 100.0, atr=1.0, high=high, low=low)
            signals.append(first)
        else:  # 上下通道包住收盘价：不再开仓；分数保持同向：不触发趋势衰减
            signals.append(bar(b + 4, close, 0.5 * side, atr=1.0, high=high, low=low))
    return single(T0, 24 * 10, rows, signals), signals


@pytest.mark.parametrize("side, name", [(1, "long"), (-1, "short")])
def test_chandelier_stop_only_moves_in_the_favourable_direction(side: int, name: str):
    result, signals = _chandelier_case(side)
    assert result.trades.height == 1
    row = trade(result)
    assert row["exit_reason"] == "stop" and row["side"] == name
    exit_hour = int((row["exit_time"] - T0) / HOUR)
    stops = result.stops.sort("time")
    values = np.diff(stops["stop"].to_numpy())
    if side == 1:
        assert (values >= 0).all()  # 多单止损线非递减
    else:
        assert (values <= 0).all()  # 空单止损线非递增
    # 止损线记录：入场一次 + 入场后每根新闭合的 4H 柱一次（含被止损那个小时闭合的柱），逐柱手算极值与止损线
    updated = [0] + [signal[0] for signal in signals[1:] if signal[0] <= exit_hour]
    extreme, stop = row["entry_price"], row["entry_price"] - side * 3.0
    expected = [(0, stop, extreme)]
    for signal in signals[1:]:
        if signal[0] > exit_hour:
            break
        extreme = max(extreme, signal[1]) if side == 1 else min(extreme, signal[2])
        stop = max(stop, extreme - side * 3.0) if side == 1 else min(stop, extreme - side * 3.0)
        expected.append((signal[0], stop, extreme))
    assert stops["time"].to_list() == [at(hour) for hour, _, _ in expected] == [at(hour) for hour in updated]
    assert stops["stop"].to_list() == [item[1] for item in expected]
    assert stops["extreme"].to_list() == [item[2] for item in expected]
    assert row["stop_final"] == expected[-1][1] and row["extreme_final"] == expected[-1][2]


def test_decay_exit_is_queued_at_bar_close_and_filled_at_the_next_open():
    rows = flat(24)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    rows[8] = (105.0, 106.0, 104.0, 105.0, 0.0)
    assert trade(single(T0, 24, rows, [breakout(4, 100.0), bar(8, 101.5, -0.1)]))["exit_time"] == at(8)
    # 分数恰好等于 0 不算衰减（持多要求 S < 0）
    rows = flat(24)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    assert trade(single(T0, 24, rows, [breakout(4, 100.0), bar(8, 101.5, 0.0), bar(12, 101.5, 0.3)]))["is_open"] is True
    # 空头对称：持空要求 S > 0
    rows = flat(24)
    rows[4] = (99.0, 99.5, 98.5, 99.0, 0.0)
    assert trade(single(T0, 24, rows, [breakdown(4, 100.0), bar(8, 99.0, 0.1)]))["exit_time"] == at(8)


@pytest.mark.parametrize("side, name", [(1, "long"), (-1, "short")])
def test_funding_sign_and_accounting_close_loop(side: int, name: str):
    """手算一笔多单 / 空单（开平仓手续费 + 三次资金费结算），与引擎逐小时净值在 1e-10 内一致。"""
    closes, rates = {0: 101.0, 8: 103.0, 16: 102.0}, {0: 0.0001, 8: 0.0002, 16: -0.0001}
    rows = flat(28)
    for hour, close in closes.items():
        rows[hour] = (100.0, max(100.0, close), min(100.0, close), close, rates[hour])
    rows[20] = (104.0, 105.0, 103.0, 104.0, 0.0)
    signal = breakout(0, 100.0) if side == 1 else breakdown(0, 100.0)
    result = single(T0, 28, rows, [signal, bar(20, 102.0, -0.1 * side)])
    row = trade(result)
    assert row["side"] == name and row["entry_time"] == at(0) and row["entry_price"] == 100.0
    assert row["exit_time"] == at(20) and row["exit_price"] == 104.0 and row["exit_reason"] == "trend_decay"
    qty = 0.008 / (3.0 * (2.0 / 100.0)) / 100.0
    settled = 101.0 * 0.0001 + 103.0 * 0.0002 + 102.0 * (-0.0001)
    funding = -side * qty * settled  # 正费率下多头付息、空头收息；负费率反之
    fee_open, fee_exit = qty * 100.0 * FEE, qty * 104.0 * FEE
    price_pnl = side * qty * 4.0
    assert abs(result.equity[-1] - (1.0 - fee_open + price_pnl - fee_exit + funding)) <= 1e-10
    assert abs(row["funding_pnl"] - funding) <= 1e-15
    assert abs(row["net_pnl"] - (price_pnl - fee_open - fee_exit + funding)) <= 1e-15
    assert row["fee_open"] == pytest.approx(fee_open, rel=1e-15) and row["fee_exit"] == pytest.approx(fee_exit, rel=1e-15)
    if side == 1:
        assert row["funding_pnl"] < 0  # 净费率为正（合计 +0.0002）：多头净付息
    else:
        assert row["funding_pnl"] > 0
    # 逐小时盯市：E_t = 1 − 开仓费 + side · qty · (close_t − 100) + 截至 t 的资金费
    equity, settled_upto = 1.0 - fee_open, 0.0
    for hour in range(20):
        if hour in rates:
            settled_upto += closes[hour] * rates[hour]
        equity = 1.0 - fee_open + side * qty * (closes.get(hour, 100.0) - 100.0) - side * qty * settled_upto
        assert abs(result.equity[hour] - equity) <= 1e-12, hour
    # 被止损 / 开盘平仓的那个小时不再结算
    stopped_rows = {**rows, 20: (104.0, 105.0, 103.0, 104.0, 0.0005)}
    exited = trade(single(T0, 28, stopped_rows, [signal, bar(20, 102.0, -0.1 * side)]))
    assert exited["funding_pnl"] == pytest.approx(funding, rel=1e-15)  # 在第 20 小时开盘平仓：不承担第 20 小时的结算
    if side == 1:
        gap = {**rows, 8: (100.0, 100.0, 94.0, 96.0, 0.0002)}
        hit = trade(single(T0, 28, gap, [signal]))
        assert hit["exit_time"] == at(8) and hit["exit_reason"] == "stop"
        assert hit["funding_pnl"] == pytest.approx(-qty * 101.0 * 0.0001, rel=1e-15)  # 第 8 小时盘中止损：不承担当小时结算


def test_max_coin_weight_caps_the_target_position():
    rows = flat(12)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    for hour in range(5, 12):
        rows[hour] = (101.5, 101.5, 101.0, 101.5, 0.0)
    # atr / close = 0.2% → 风险定仓 0.008 / (3 × 0.002) = 1.33，被单币上限 25% 截断
    row = trade(single(T0, 12, rows, [breakout(4, 100.0, atr=0.2)]))
    assert row["weight"] == pytest.approx(0.25) and row["notional"] == pytest.approx(0.25)
    assert row["stop_initial"] == pytest.approx(101.0 - 3.0 * 0.2) and row["is_open"] is True


def _many_symbols(n: int, atr: float, pool_order: list[str] | None = None) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    names = [f"S{i:02d}/USDT:USDT" for i in range(n)]
    rows = flat(12)
    rows[0] = (100.0, 100.0, 99.9, 100.0, 0.0)
    panel = panel_from({name: dict(rows) for name in names})
    signals = pl.concat([signal_frame(name, [breakout(0, 100.0, atr=atr)]) for name in names])
    return panel, signals, {T0: pool_order or names}


@pytest.mark.parametrize(
    "n, atr, sizing, expected_weights",
    [
        (8, 0.2, cta.SizingParams(), [0.25] * 6),  # 8 个币同时触发：6 × 25% = 150%，后两个没有额度，跳过
        (7, 100.0 * 0.008 / (3.0 * 0.22), cta.SizingParams(), [0.22] * 6 + [0.18]),  # 第 7 个只剩 18% 额度（≥ 5%）：按 min(目标, 剩余) 成交
        (4, 100.0 * 0.008 / (3.0 * 0.49), cta.SizingParams(max_coin_weight=0.7), [0.49] * 3),  # 第 4 个只剩 3% 额度（< 5%）：跳过
    ],
)
def test_gross_leverage_cap_and_adv_priority(n: int, atr: float, sizing: cta.SizingParams, expected_weights: list[float]):
    panel, signals, pools = _many_symbols(n, atr)
    order = sorted(panel["symbol"].unique().to_list(), reverse=True)  # 币池按 ADV 降序给出的顺序与字母序相反
    pools[T0] = order
    result = run(panel, signals, pools, T0, at(11), sizing=sizing)
    opened = result.trades.sort("symbol")
    expected_symbols = order[: len(expected_weights)]
    assert opened["symbol"].to_list() == sorted(expected_symbols)
    weights = dict(zip(opened["symbol"].to_list(), opened["weight"].to_list(), strict=True))
    assert [weights[symbol] for symbol in order[: len(weights)]] == pytest.approx(expected_weights, rel=1e-12)  # 按币池顺序核对额度
    assert opened["adv_rank"].to_list() == [order.index(symbol) + 1 for symbol in opened["symbol"].to_list()]
    assert result.max_alloc_gross_leverage == pytest.approx(sum(expected_weights), rel=1e-12)
    assert result.max_alloc_gross_leverage <= 1.5 + 1e-12
    # 分配之后价格不变：逐小时盯市的名义杠杆 = 分配总额 /（权益 − 开仓费），只差费用带来的微小抬升
    assert result.max_mtm_gross_leverage == pytest.approx(sum(expected_weights) / (1.0 - sum(expected_weights) * FEE), rel=1e-12)
    assert result.max_mtm_gross_leverage < 1.5 * 1.002  # 盯市杠杆只比分配上限高出费用带来的 0.12%


def test_existing_positions_count_against_the_leverage_budget():
    panel, _, pools = _many_symbols(3, 0.2)
    # S00 在第 0 小时建仓（25%）；S01、S02 的信号晚 4 小时闭合，剩余 125%：各 25%
    signals = pl.concat(
        [
            signal_frame("S00/USDT:USDT", [breakout(0, 100.0, atr=0.2)]),
            signal_frame("S01/USDT:USDT", [breakout(4, 100.0, atr=0.2)]),
            signal_frame("S02/USDT:USDT", [breakout(4, 100.0, atr=0.2)]),
        ]
    )
    result = run(panel, signals, pools, T0, at(23))
    assert result.trades.sort("symbol")["weight"].to_list() == pytest.approx([0.25, 0.25, 0.25])
    assert result.trades.sort("symbol")["entry_time"].to_list() == [T0, at(4), at(4)]
    # 第 4 小时决策时：S00 已付开仓费，其名义 / 权益略高于 25%，加上本批 50%
    assert result.max_alloc_gross_leverage == pytest.approx(0.25 / (1.0 - 0.25 * FEE) + 0.5, rel=1e-12)
    assert result.max_alloc_gross_leverage < 1.5


def test_monthly_pool_rotation_never_forces_an_exit_but_blocks_new_entries():
    start = dt.datetime(2024, 1, 30, tzinfo=UTC)  # 跨 2 月 1 日与 3 月 1 日两次月初刷新
    n_hours, decay_hour, march_hour = 24 * 37 + 1, 24 * 16, 24 * 31  # 2 月 15 日 00:00 衰减平仓；3 月 1 日 00:00 重新入池
    rows = flat(n_hours)
    signals = (
        [breakout(0, 100.0)]
        + [bar(hour + 4, 100.0, 0.5) for hour in range(4, decay_hour - 4, 4)]
        + [bar(decay_hour, 100.0, -0.1)]
        + [breakout(hour, 100.0) for hour in range(decay_hour + 4, n_hours - 3, 4)]
    )
    pools = {month(2024, 1): [SYM], month(2024, 2): [], month(2024, 3): [SYM]}
    panel = panel_from({SYM: rows}, start=start)
    result = run(panel, signal_frame(SYM, signals, start=start), pools, start, start + dt.timedelta(hours=n_hours - 1))
    assert start + dt.timedelta(hours=decay_hour) == dt.datetime(2024, 2, 15, tzinfo=UTC)
    assert start + dt.timedelta(hours=march_hour) == month(2024, 3)
    assert result.trades["entry_time"].to_list() == [start, month(2024, 3)]
    first, second = trade(result), trade(result, 1)
    assert first["exit_time"] == dt.datetime(2024, 2, 15, tzinfo=UTC) and first["exit_reason"] == "trend_decay"
    assert first["holding_hours"] == float(decay_hour)  # 跨过 2 月 1 日没有被强平
    assert second["is_open"] is True and second["adv_rank"] == 1


def test_stale_position_is_closed_at_the_last_valid_close_with_fee():
    rows = flat(60)
    rows[0] = (100.0, 100.0, 99.9, 100.0, 0.0)
    for hour in (28, 29):  # 最后两根有效 K 线
        rows[hour] = (100.0, 100.0, 99.9, 103.0, 0.0)
    for hour in range(30, 60):  # 从第 30 小时起只有僵尸 K 线（价格不动、没有成交）
        rows[hour] = (103.0, 103.0, 103.0, 103.0, 0.001, 0.0)
    result = single(T0, 60, rows, [breakout(0, 100.0)])
    row = trade(result)
    assert row["exit_time"] == at(53) and row["exit_reason"] == "delisted_or_stale"  # 第 30..53 小时：连续 24 小时无有效 K 线
    assert row["exit_price"] == 103.0 and row["fee_exit"] == pytest.approx(row["qty"] * 103.0 * FEE)
    assert row["funding_pnl"] == 0.0  # 僵尸 K 线上的“结算”不入账
    ledger = result.ledger
    assert ledger.row(52, named=True)["equity"] == pytest.approx(ledger.row(53, named=True)["equity"] + row["fee_exit"], abs=1e-15)
    assert ledger.row(53, named=True)["n_long"] == 0 and ledger.row(52, named=True)["n_long"] == 1
    assert ledger[30:53, "gross_notional"].n_unique() == 1  # 缺线期间按最后有效 close 盯市，名义不变
    # 连续 23 小时缺线后恢复：不强平；整段缺线的 K 线（没有行）同样计入
    rows = flat(60)
    rows[0] = (100.0, 100.0, 99.9, 100.0, 0.0)
    for hour in range(30, 53):
        del rows[hour]
    assert single(T0, 60, rows, [breakout(0, 100.0)]).trades["is_open"].to_list() == [True]


def test_orders_are_deferred_to_the_next_valid_open_or_skipped():
    # 开仓：信号柱闭合那根 K 线缺失 → 顺延到之后第一根有效 K 线的 open
    rows = flat(24)
    for hour in (4, 5):
        del rows[hour]
    rows[6] = (103.0, 103.0, 102.9, 103.0, 0.0)
    row = trade(single(T0, 24, rows, [breakout(4, 100.0)]))
    assert row["entry_time"] == at(6) and row["entry_price"] == 103.0 and row["signal_time"] == at(4)
    assert row["weight"] == pytest.approx(0.008 / (3.0 * 0.02))  # 仍按信号柱上的 ATR / close 定仓
    # 开仓：到下一个 4H 决策点仍无有效 K 线 → 作废（跳过开仓）
    rows = flat(24)
    for hour in (4, 5, 6, 7):
        del rows[hour]
    result = single(T0, 24, rows, [breakout(4, 100.0), bar(8, 100.0, 0.5)])
    assert result.trades.height == 0 and result.n_expired_opens == 1
    # 平仓委托不会作废：趋势衰减后排队，直到第一根有效 K 线才成交
    rows = flat(28)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    for hour in (8, 9, 10, 11):
        del rows[hour]
    rows[12] = (106.0, 106.0, 105.9, 106.0, 0.0)
    row = trade(single(T0, 28, rows, [breakout(4, 100.0), bar(8, 101.5, -0.1)]))
    assert row["exit_time"] == at(12) and row["exit_price"] == 106.0 and row["exit_reason"] == "trend_decay"


def test_funding_crowd_guard_halves_the_target_position():
    def weight_with(rules: cta.RuleParams, funding_last: float | None, signal=breakout) -> float:
        rows = flat(8)
        rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
        return trade(single(T0, 8, rows, [signal(4, 100.0, funding_last=funding_last)], rules=rules))["weight"]

    full = 0.008 / (3.0 * 0.02)
    off, on = cta.RuleParams(), cta.RuleParams(funding_crowd_guard=True)
    assert weight_with(on, 0.0006) == pytest.approx(full / 2) and weight_with(off, 0.0006) == pytest.approx(full)
    assert weight_with(on, 0.0005) == pytest.approx(full)  # 严格大于 +0.05% 才减半
    assert weight_with(on, None) == pytest.approx(full)  # 尚无结算记录：不减半
    assert weight_with(on, -0.0003, breakdown) == pytest.approx(full)  # 严格小于 -0.03% 才减半
    assert weight_with(on, -0.00031, breakdown) == pytest.approx(full / 2)
    assert weight_with(off, -0.00031, breakdown) == pytest.approx(full)


def test_short_entries_require_allow_short():
    rows = flat(16)
    rows[4] = (99.0, 99.5, 98.5, 99.0, 0.0)
    signals = [breakdown(4, 100.0), breakdown(8, 99.0)]
    assert single(T0, 16, rows, signals, rules=cta.RuleParams(allow_short=False)).trades.height == 0
    assert trade(single(T0, 16, rows, signals))["side"] == "short"


def test_entry_requires_breakout_and_momentum_together():
    rows = flat(12)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    for signal in (
        bar(4, 100.0, 0.5, dhigh=100.0),  # close == donchian_high：不算严格突破
        bar(4, 100.0, 0.25, dhigh=99.0, dlow=99.0),  # score == 0.25：不满足严格大于
        bar(4, 100.0, float("nan"), dhigh=99.0, dlow=99.0),  # S 缺失：不产生信号
        breakout(4, 100.0, atr=float("nan")),  # ATR 缺失：无法定仓，不开仓
        bar(4, 100.0, -0.5, dhigh=99.0, dlow=99.0),  # 向上突破但动量为负：方向不一致
    ):
        assert single(T0, 12, rows, [signal]).trades.height == 0
    assert single(T0, 12, rows, [breakout(4, 100.0, score=0.2500001)]).trades.height == 1


def test_fee_only_scales_with_traded_notional():
    rows = flat(12)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    for hour in range(5, 12):
        rows[hour] = (101.5, 101.5, 101.0, 101.5, 0.0)
    cheap = single(T0, 12, rows, [breakout(4, 100.0)], fee=0.0)
    dear = single(T0, 12, rows, [breakout(4, 100.0)], fee=0.0015)
    weight = 0.008 / (3.0 * 0.02)
    assert cheap.equity[-1] == pytest.approx(1.0 + weight / 101.0 * 0.5, rel=1e-15)
    assert dear.equity[-1] == pytest.approx(1.0 + weight / 101.0 * 0.5 - weight * 0.0015, rel=1e-15)
    assert cheap.trades["fee_open"].to_list() == [0.0] and dear.ledger["fees"].sum() == pytest.approx(weight * 0.0015, rel=1e-15)


def test_engine_validates_its_inputs():
    panel = panel_from({SYM: flat(8), BTC_SYMBOL: flat(8)})
    bars = cta.build_hourly_bars(panel, [SYM], T0, at(7))
    signals = signal_frame(SYM, [breakout(0, 100.0)])
    valid = (cta.RuleParams(), cta.SizingParams(), cta.EngineParams())
    with pytest.raises(ValueError, match="fee"):
        cta.run_engine(bars, signals, {T0: [SYM]}, *valid, -0.1)
    with pytest.raises(ValueError, match="bar_hours"):
        cta.run_engine(bars, signals, {T0: [SYM]}, *valid, FEE, bar_hours=5)
    with pytest.raises(ValueError, match="整点"):
        cta.build_hourly_bars(panel, [SYM], T0.replace(minute=30), at(7))
    with pytest.raises(ValueError, match="不能早于"):
        cta.build_hourly_bars(panel, [SYM], at(7), T0)
    with pytest.raises(ValueError, match="不能重复"):
        cta.build_hourly_bars(panel, [SYM, SYM], T0, at(7))
    with pytest.raises(ValueError, match="k_atr"):
        cta.RuleParams(k_atr=0.0)
    with pytest.raises(ValueError, match="crowd_multiplier"):
        cta.RuleParams(crowd_multiplier=1.5)
    with pytest.raises(ValueError, match="min_alloc_weight"):
        cta.SizingParams(min_alloc_weight=2.0)
    with pytest.raises(ValueError, match="stale_hours"):
        cta.EngineParams(stale_hours=0)
    duplicated = panel.vstack(panel)
    with pytest.raises(ValueError, match="重复"):
        cta.build_hourly_bars(duplicated, [SYM], T0, at(7))


# ======================================================================================
# 四、指标与参照
# ======================================================================================
def test_daily_equity_samples_the_last_hour_of_each_utc_day():
    timestamps = pl.Series("timestamp", [at(i) for i in range(72)], dtype=pl.Datetime("ms", "UTC"))
    equity = 1.0 + np.arange(72) / 1000.0
    dates, daily = cta.daily_equity(timestamps, equity)
    assert dates.to_list() == [dt.date(2024, 1, 1), dt.date(2024, 1, 2), dt.date(2024, 1, 3)]
    assert daily.tolist() == [equity[23], equity[47], equity[71]]
    empty_dates, empty = cta.daily_equity(timestamps.slice(0, 0), np.array([]))
    assert empty_dates.dtype == pl.Date and empty.size == 0


def test_performance_matches_the_judge_definitions_and_exposure_matches_ols():
    rng = np.random.default_rng(3)
    daily = np.cumprod(1.0 + rng.normal(0.0005, 0.01, size=400))
    btc = rng.normal(0.0004, 0.02, size=400)
    dates = pl.Series("date", [dt.date(2023, 12, 1) + dt.timedelta(days=i) for i in range(400)], dtype=pl.Date)
    hourly = np.repeat(daily, 24)
    metrics = cta.performance(
        dates, daily, initial_equity=1.0, hourly_equity=hourly, btc_ret=pl.DataFrame({"date": dates, "btc_ret": btc})
    )
    returns = np.r_[daily[0] - 1.0, daily[1:] / daily[:-1] - 1.0]
    expected = mt.performance_metrics(returns, 365)
    for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate"):
        assert metrics[key] == pytest.approx(expected[key], rel=1e-12), key
    assert metrics["n_days"] == 400 and metrics["total_return"] == pytest.approx(daily[-1] - 1.0)
    assert metrics["max_drawdown_hourly"] == pytest.approx(mt.max_drawdown(np.r_[1.0, hourly]))
    assert metrics["realized_btc_beta"] == pytest.approx(np.polyfit(btc, returns, 1)[0], rel=1e-10)
    assert metrics["btc_daily_return_correlation"] == pytest.approx(np.corrcoef(btc, returns)[0, 1], rel=1e-10)
    assert metrics["n_btc_days"] == 400
    without_btc = cta.performance(dates, daily, initial_equity=1.0)
    assert without_btc["realized_btc_beta"] is None and without_btc["max_drawdown_hourly"] is None
    partial = cta.btc_exposure(np.array([0.1, 0.2, np.nan]), np.array([np.nan, 0.01, 0.02]))
    assert partial["n_btc_days"] == 1 and partial["realized_btc_beta"] is None
    flat_x = cta.btc_exposure(np.array([0.1, 0.2, 0.3]), np.zeros(3))
    assert flat_x["realized_btc_beta"] is None and flat_x["btc_daily_return_correlation"] is None


def test_btc_buy_and_hold_matches_a_hand_calculation():
    closes, rates = {0: 101.0, 8: 103.0, 16: 102.0, 40: 105.0}, {0: 0.0001, 8: 0.0001, 40: 0.0001}
    rows = flat(48)
    for hour, close in closes.items():
        rows[hour] = (100.0, max(102.0, close), min(99.0, close), close, rates.get(hour, 0.0))
    bars = cta.build_hourly_bars(panel_from({BTC_SYMBOL: rows}), [BTC_SYMBOL], T0, at(47))
    reference = cta.run_buy_and_hold(bars, FEE)
    qty = 1.0 / 100.0
    path = np.array([rows[h][3] for h in range(48)])
    expected = 1.0 - FEE + qty * (path - 100.0) - qty * np.cumsum([rows[h][3] * rows[h][4] for h in range(48)])
    expected[-1] -= qty * 100.0 * FEE  # 期末按最后收盘价再计一次成本
    np.testing.assert_allclose(reference["equity"], expected, rtol=0, atol=1e-15)
    assert reference["sum_funding_pnl"] == pytest.approx(-qty * (101.0 + 103.0 + 105.0) * 0.0001, rel=1e-15)
    assert reference["sum_fees"] == pytest.approx(FEE + qty * 100.0 * FEE, rel=1e-15)
    assert (reference["entry_price"], reference["exit_price"]) == (100.0, 100.0)
    free = cta.run_buy_and_hold(bars, 0.0)
    assert free["sum_fees"] == 0.0 and free["equity"][-1] == pytest.approx(expected[-1] + FEE * (1.0 + qty * 100.0), rel=1e-15)
    with pytest.raises(ValueError, match="单个合约"):
        cta.run_buy_and_hold(cta.build_hourly_bars(panel_from({SYM: flat(4), BTC_SYMBOL: flat(4)}), [SYM, BTC_SYMBOL], T0, at(3)), FEE)
    with pytest.raises(ValueError, match="fee"):
        cta.run_buy_and_hold(bars, -0.1)


def test_btc_daily_returns_use_the_last_valid_close_of_each_day():
    rows = {-1: (100.0, 100.0, 100.0, 100.0, 0.0)}  # 样本外起点前一天的日收盘
    rows.update(flat(72))
    for hour, close in {23: 101.0, 40: 105.0, 47: 104.0, 70: 109.0}.items():
        rows[hour] = (close, close, close, close, 0.0)
    del rows[71]  # 最后一天的 23:00 缺线：取当天最后一根有效 K 线（22:00）
    returns = cta.btc_daily_returns(panel_from({BTC_SYMBOL: rows}), BTC_SYMBOL, T0, at(71))
    assert returns["date"].to_list() == [dt.date(2024, 1, 1), dt.date(2024, 1, 2), dt.date(2024, 1, 3)]
    assert returns["btc_ret"].to_list() == pytest.approx([101.0 / 100.0 - 1.0, 104.0 / 101.0 - 1.0, 109.0 / 104.0 - 1.0])


# ======================================================================================
# 五、汇总口径
# ======================================================================================
def _trades_frame(rows: list[tuple]) -> pl.DataFrame:
    columns: dict[str, list] = {name: [] for name in cta.TRADE_SCHEMA}
    for symbol, side, price_pnl, fee_open, fee_exit, funding_pnl, holding, reason, is_open, weight in rows:
        exit_fee = 0.0 if is_open else fee_exit
        values = {
            "symbol": symbol, "side": side, "signal_time": T0, "entry_time": T0, "entry_price": 100.0,
            "exit_time": T0 + HOUR, "exit_price": 100.0, "qty": 0.01, "notional": 1.0, "weight": weight,
            "equity_at_entry": 1.0, "crowd_mult": 1.0, "adv_rank": 1, "atr_signal": 2.0, "atr_frac": 0.02,
            "stop_initial": 94.0, "stop_final": 94.0, "extreme_final": 100.0, "holding_hours": float(holding),
            "exit_reason": reason, "is_open": is_open, "price_pnl": price_pnl, "fee_open": fee_open, "fee_exit": exit_fee,
            "funding_pnl": funding_pnl, "net_pnl": price_pnl - fee_open - exit_fee + funding_pnl, "partial_tp_hit": False,
        }
        for name in columns:
            columns[name].append(values[name])
    return pl.DataFrame(columns, schema=cta.TRADE_SCHEMA, orient="row")


TRADES = [
    ("A", "long", 0.030, 0.001, 0.001, -0.002, 20.0, "stop", False, 0.25),
    ("A", "long", -0.010, 0.001, 0.001, 0.001, 8.0, "trend_decay", False, 0.20),
    ("B", "short", 0.020, 0.001, 0.001, 0.004, 40.0, "trend_decay", False, 0.10),
    ("B", "short", 0.050, 0.001, 0.001, 0.000, 5.0, "open", True, 0.10),  # 已平仓费 0.001 在引擎里不会对未平仓仓位收取
    ("C", "long", -0.004, 0.001, 0.001, 0.000, 4.0, "delisted_or_stale", False, 0.05),
]
LEDGER = pl.DataFrame(
    {"timestamp": [T0, T0 + HOUR], "equity": [1.0, 1.01], "n_long": [1, 0], "n_short": [0, 1], "gross_leverage": [0.25, 0.1],
     "traded_notional": [0.25, 0.55]},
    schema={"timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "n_long": pl.UInt32, "n_short": pl.UInt32,
            "gross_leverage": pl.Float64, "traded_notional": pl.Float64},
)


def test_trade_statistics_and_legs_are_computed_on_closed_trades():
    trades = _trades_frame(TRADES)
    stats = cp.trade_statistics(trades, LEDGER, n_months=4, n_days=120, initial_equity=1.0, max_alloc_gross_leverage=0.35, n_expired_opens=2)
    # 四笔已平仓交易的净损益（价格 − 开平仓费 + 资金费）：+0.026、-0.011、+0.022、-0.006
    assert set(stats) == set(cp.TRADE_KEYS)
    assert stats["n_trades"] == 4 and stats["n_open_end"] == 1 and stats["win_rate"] == pytest.approx(0.5)
    assert stats["avg_win"] == pytest.approx(0.024) and stats["avg_loss"] == pytest.approx(-0.0085)
    assert stats["profit_factor"] == pytest.approx(0.024 / 0.0085) and stats["expectancy"] == pytest.approx(0.031 / 4)
    assert stats["avg_holding_hours"] == pytest.approx(18.0) and stats["median_holding_hours"] == pytest.approx(14.0)
    assert stats["max_holding_hours"] == pytest.approx(40.0)
    assert (stats["n_exit_stop"], stats["n_exit_decay"], stats["n_exit_stale"]) == (1, 2, 1)
    assert (stats["exit_share_stop"], stats["exit_share_decay"], stats["exit_share_stale"]) == pytest.approx((0.25, 0.5, 0.25))
    assert stats["one_way_notional_multiple"] == pytest.approx((0.25 / 1.0 + 0.55 / 1.0) / 2)  # 成交名义 / 成交前一小时权益
    assert stats["monthly_one_way_turnover"] == pytest.approx(stats["one_way_notional_multiple"] / 4)
    assert stats["daily_one_way_turnover"] == pytest.approx(stats["one_way_notional_multiple"] / 120)
    assert stats["avg_weight"] == pytest.approx(0.15) and stats["n_crowd_halved"] == 0 and stats["n_expired_opens"] == 2
    assert (stats["max_alloc_gross_leverage"], stats["max_mtm_gross_leverage"], stats["avg_gross_leverage"]) == pytest.approx((0.35, 0.25, 0.175))
    assert stats["time_in_market"] == 1.0 and stats["avg_n_positions"] == 1.0
    assert stats["sum_price_pnl"] == pytest.approx(0.036) and stats["sum_fees"] == pytest.approx(0.008)
    assert stats["sum_funding_pnl"] == pytest.approx(0.003) and stats["sum_net_pnl"] == pytest.approx(0.031)
    assert stats["open_net_pnl_end"] == pytest.approx(0.049)
    legs = cp.leg_breakdown(trades)
    assert set(legs) == {"long", "short"} and set(legs["long"]) == set(cp.LEG_KEYS)
    assert legs["long"]["n_trades"] == 3 and legs["long"]["n_open_end"] == 0 and legs["long"]["win_rate"] == pytest.approx(1 / 3)
    assert legs["long"]["sum_price_pnl"] == pytest.approx(0.016) and legs["long"]["sum_funding_pnl"] == pytest.approx(-0.001)
    assert legs["long"]["sum_net_pnl"] == pytest.approx(0.009) and legs["long"]["avg_holding_hours"] == pytest.approx(32 / 3)
    assert (legs["long"]["n_exit_stop"], legs["long"]["n_exit_decay"], legs["long"]["n_exit_stale"]) == (1, 1, 1)
    assert legs["short"]["n_trades"] == 1 and legs["short"]["n_open_end"] == 1 and legs["short"]["sum_net_pnl"] == pytest.approx(0.022)
    assert legs["short"]["avg_weight"] == pytest.approx(0.10)
    symbols = cp.symbol_contributions(trades)
    assert [row["symbol"] for row in symbols] == ["A", "B", "C"]
    assert symbols[0]["n_trades"] == 2 and symbols[0]["n_long"] == 2 and symbols[0]["n_short"] == 0
    assert symbols[0]["sum_net_pnl"] == pytest.approx(0.015) and symbols[0]["n_exit_stop"] == 1
    assert symbols[1]["n_trades"] == 1 and symbols[1]["n_short"] == 1 and symbols[1]["win_rate"] == 1.0
    assert cp.symbol_contributions(trades, top=2)[0]["symbol"] == "A" and len(cp.symbol_contributions(trades, top=2)) == 2
    assert cp.symbol_contributions(trades.filter(pl.col("symbol") == "Z")) == []
    empty = cp.trade_statistics(trades.slice(0, 0), LEDGER.slice(0, 0), n_months=1, n_days=1, initial_equity=1.0, max_alloc_gross_leverage=0.0)
    assert empty["n_trades"] == 0 and empty["win_rate"] is None and empty["profit_factor"] is None
    assert empty["avg_holding_hours"] is None and empty["sum_net_pnl"] == 0.0 and empty["max_mtm_gross_leverage"] is None
    assert cp.leg_breakdown(trades.slice(0, 0))["long"]["n_trades"] == 0


def test_yearly_multiples_and_labels():
    days = [dt.date(2023, 12, 1) + dt.timedelta(days=i) for i in range(31 + 366 + 365 + 334)]
    growth = {2023: 1.1 ** (1 / 31), 2024: 0.9 ** (1 / 366), 2025: 1.2 ** (1 / 365), 2026: 1.05 ** (1 / 334)}
    equity = np.empty(len(days))
    equity[0] = growth[days[0].year]  # 首日相对初始权益的收益也落在第一个区间里
    for i in range(1, len(equity)):
        equity[i] = equity[i - 1] * growth[days[i].year]
    rows = cp.yearly_multiples(pl.Series("date", days, dtype=pl.Date), equity, initial_equity=1.0)
    assert days[-1] == dt.date(2026, 11, 30) and len(days) == 1096
    assert [row["period"] for row in rows] == ["2023-12", "2024", "2025", "2026-01~11"]
    assert [row["n_days"] for row in rows] == [31, 366, 365, 334]
    assert [row["nav"] for row in rows] == pytest.approx([1.1, 0.9, 1.2, 1.05], rel=1e-12)
    assert math.prod(row["nav"] for row in rows) == pytest.approx(equity[-1], rel=1e-12)
    assert (rows[0]["start_date"], rows[1]["start_date"], rows[-1]["end_date"]) == ("2023-12-01", "2024-01-01", "2026-11-30")
    assert rows[0]["year"] == 2023
    single_year = cp.yearly_multiples(pl.Series("date", days[31:397], dtype=pl.Date), equity[31:397], initial_equity=float(equity[30]))
    assert [row["period"] for row in single_year] == ["2024"] and single_year[0]["nav"] == pytest.approx(0.9, rel=1e-12)
    assert cp._period_label(dt.date(2024, 11, 1), dt.date(2025, 2, 1)) == "2024-11~2025-02"
    assert cp._period_label(dt.date(2024, 3, 3), dt.date(2024, 7, 18)) == "2024-03~07"
    assert cp._period_label(dt.date(2024, 1, 1), dt.date(2024, 11, 30)) == "2024-01~11"
    assert cp.yearly_multiples(pl.Series("date", [], dtype=pl.Date), np.array([]), initial_equity=1.0) == []


def test_pool_history_keeps_the_adv_order():
    pools = monthly_pools(universe_panel(), month(2024, 1), dt.datetime(2024, 1, 31, tzinfo=UTC), POOL)
    history = cp.pool_history(pools)
    assert len(history) == 1 and history[0]["month_start"] == "2024-01-01T00:00:00+00:00"
    assert history[0]["symbols"][:3] == ["S00/USDT:USDT", "S01/USDT:USDT", "S02/USDT:USDT"]
    assert history[0]["adv_usd"] == sorted(history[0]["adv_usd"], reverse=True)
    assert history[0]["in_judge_mask"] == [True] * 10
    assert cp.pool_history(pools.slice(0, 0)) == []


# ======================================================================================
# 六、零前视防泄露扰动测试
# ======================================================================================
PRICE_COLS = ["open", "high", "low", "close", "mark_close"]
VOLUME_COLS = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]


def tamper_future(panel: pl.DataFrame, cutoff: dt.datetime, seed: int) -> pl.DataFrame:
    """篡改 ``cutoff`` 及之后所有行的 OHLCV 与资金费率（不动 timestamp / symbol 与行序）。"""
    rng = np.random.default_rng(seed)
    future = (panel["timestamp"] >= cutoff).to_numpy()
    columns: list[pl.Expr | pl.Series] = []
    for name in PRICE_COLS + VOLUME_COLS:
        shock = np.ones(panel.height)
        shock[future] = np.exp(rng.normal(0.0, 0.5, size=int(future.sum())))
        columns.append((pl.col(name) * shock).alias(name))
    funding = panel["funding_rate"].to_numpy().copy()
    funding[future] = rng.uniform(-0.005, 0.005, size=int(future.sum()))
    columns.append(pl.Series("funding_rate", funding, dtype=pl.Float64))
    return panel.with_columns(columns)


def world(panel: pl.DataFrame, start: dt.datetime, end: dt.datetime, **kwargs) -> tuple[pl.DataFrame, pl.DataFrame, cta.EngineResult]:
    """合成面板上的完整链路：月度币池 → 4H 信号 → 逐小时账本。"""
    pools = monthly_pools(panel, start, end, POOL)
    members = pool_members(pools)
    signals = compute_signals(panel, SignalParams())
    symbols = sorted({symbol for group in members.values() for symbol in group} | {BTC_SYMBOL})
    return pools, signals, run(panel, signals, members, start, end, symbols=symbols, **kwargs)


def assert_identical(expected: pl.DataFrame, actual: pl.DataFrame, cols: list[str]) -> None:
    """逐元素完全一致：行数相同，null 位置相同，非 null 值误差为 0。"""
    assert expected.height == actual.height
    for name in cols:
        left, right = expected[name], actual[name]
        assert left.is_null().to_list() == right.is_null().to_list(), name
        left, right = left.drop_nulls(), right.drop_nulls()
        if left.dtype.is_numeric():
            np.testing.assert_array_equal(left.to_numpy(), right.to_numpy(), err_msg=name)  # 误差为 0
        else:
            assert left.to_list() == right.to_list(), name


@pytest.fixture(scope="module")
def cta_world() -> tuple[pl.DataFrame, dt.datetime, dt.datetime]:
    """40 个合约 × 200 天的合成面板；样本外窗口从第 62 天起（4H 指标最长窗口 180 根 ≈ 30.2 天）。"""
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 200, seed=7)
    start = panel["timestamp"].min() + dt.timedelta(days=62)
    return panel, start, panel["timestamp"].max()


@pytest.fixture(scope="module")
def base_world(cta_world) -> tuple[pl.DataFrame, pl.DataFrame, cta.EngineResult]:
    panel, start, end = cta_world
    return world(panel, start, end, rules=cta.RuleParams(funding_crowd_guard=True))


@pytest.mark.parametrize("cutoff_day, seed", [(100, 0), (140, 1), (180, 2)])
@pytest.mark.slow
def test_pools_signals_trades_stops_and_equity_are_unchanged_by_future_tampering(cta_world, base_world, cutoff_day: int, seed: int):
    panel, start, end = cta_world
    pools, signals, base = base_world
    cutoff = panel["timestamp"].min() + dt.timedelta(days=cutoff_day, hours=13)  # 不落在 4H 边界或月初上
    t_pools, t_signals, tampered = world(tamper_future(panel, cutoff, seed), start, end, rules=cta.RuleParams(funding_crowd_guard=True))

    # 1) 动态币池：cutoff 所在月及之前的月初不变
    assert t_pools.filter(pl.col("month_start") <= cutoff).equals(pools.filter(pl.col("month_start") <= cutoff))
    # 2) 4H 信号（S_t、H20、L20、ATR_14 …）：cutoff 及之前闭合的柱逐位不变
    closed = pl.col("close_time") <= cutoff
    assert_identical(signals.filter(closed), t_signals.filter(closed), [*SIGNAL_NUMERIC, "symbol", "bar_time", "close_time", "last_bar_ts"])
    # 3) 交易记录：cutoff 之前成交的开仓字段不变；cutoff 之前已平仓的整条记录不变
    #    （交易表按平仓时间入表，所以比较前按开仓 / 平仓时刻各自重排，避免 cutoff 之后才平仓的记录错位）
    entered = pl.col("entry_time") < cutoff
    assert base.trades.filter(entered).height >= 5
    assert_identical(
        base.trades.filter(entered).sort(["entry_time", "symbol"]),
        tampered.trades.filter(entered).sort(["entry_time", "symbol"]),
        list(TRADE_ENTRY_FIELDS),
    )
    exited = pl.col("exit_time") < cutoff
    assert base.trades.filter(exited).height >= 3
    assert_identical(
        base.trades.filter(exited).sort(["exit_time", "symbol"]),
        tampered.trades.filter(exited).sort(["exit_time", "symbol"]),
        list(cta.TRADE_SCHEMA),
    )
    # 4) 止损线：cutoff 之前逐位不变（含方向）
    assert base.stops.filter(pl.col("time") < cutoff).height >= 20
    assert_identical(
        base.stops.filter(pl.col("time") < cutoff).sort(["time", "symbol"]),
        tampered.stops.filter(pl.col("time") < cutoff).sort(["time", "symbol"]),
        list(cta.STOP_SCHEMA),
    )
    # 5) 逐小时净值与账本：cutoff 之前的每个小时逐位不变
    assert_identical(
        base.ledger.filter(pl.col("timestamp") < cutoff), tampered.ledger.filter(pl.col("timestamp") < cutoff),
        [name for name in cta.LEDGER_SCHEMA if name != "timestamp"],
    )
    before = int((cutoff - start) / HOUR)  # cutoff 之前的整小时数
    np.testing.assert_array_equal(base.equity[:before], tampered.equity[:before])
    # 正向对照：篡改确实改变了 cutoff 之后的世界（测试不是空转）
    future = pl.col("close_time") > cutoff
    assert signals.filter(future).height > 0
    assert not signals.filter(future)["close"].equals(t_signals.filter(future)["close"])
    assert tampered.equity[-1] != base.equity[-1] or tampered.trades.height != base.trades.height


@pytest.mark.slow
def test_prefix_invariance_of_the_whole_chain(cta_world, base_world):
    """只给 cutoff 及之前的数据，算出的币池、信号与账本必须与全量计算在 cutoff 之前完全相同。"""
    panel, start, _ = cta_world
    pools, signals, base = base_world
    cutoff = panel["timestamp"].min() + dt.timedelta(days=150, hours=7)
    truncated_end = cutoff - dt.timedelta(hours=13)
    t_pools, t_signals, truncated = world(panel.filter(pl.col("timestamp") < cutoff), start, truncated_end)
    keep = pl.col("month_start") <= truncated_end
    assert t_pools.height == pools.filter(keep).height
    assert t_pools.equals(pools.filter(keep))
    closed = pl.col("close_time") < cutoff
    assert_identical(signals.filter(closed), t_signals.filter(closed), [*SIGNAL_NUMERIC, "symbol", "bar_time", "close_time"])
    before = pl.col("timestamp") <= truncated_end
    assert truncated.ledger.height == base.ledger.filter(before).height == int((truncated_end - start) / HOUR) + 1
    assert_identical(base.ledger.filter(before), truncated.ledger, [name for name in cta.LEDGER_SCHEMA if name != "timestamp"])


@pytest.mark.slow
def test_accounting_identity_and_stop_monotonicity_on_the_synthetic_world(cta_world):
    """全期净损益 = 已平仓交易的净损益 + 期末持仓的净敞口（账务闭环）；每笔持仓的止损线只朝有利方向移动。"""
    panel, start, end = cta_world
    _, _, result = world(panel, start, end, fee=0.001)
    closed = result.trades.filter(~pl.col("is_open"))["net_pnl"].sum()
    opened = result.trades.filter(pl.col("is_open"))["net_pnl"].sum()
    assert abs(result.equity[-1] - 1.0 - (closed + opened)) <= 1e-10
    ledger = result.ledger
    assert ledger.height == int((end - start) / HOUR) + 1 == 24 * 138  # 138 个整天，逐小时一行
    assert (ledger["n_long"] + ledger["n_short"]).max() >= 1 and result.trades.height >= 20
    for row in result.trades.iter_rows(named=True):
        lines = result.stops.filter((pl.col("symbol") == row["symbol"]) & (pl.col("time") >= row["entry_time"]) & (pl.col("time") <= row["exit_time"]))
        assert lines.height >= 1 and lines.row(0, named=True)["stop"] == row["stop_initial"]
        assert lines.row(lines.height - 1, named=True)["stop"] == row["stop_final"]
        diff = np.diff(lines["stop"].to_numpy())
        assert (diff >= 0).all() if row["side"] == "long" else (diff <= 0).all()
    assert result.max_alloc_gross_leverage <= 1.5 + 1e-12
    assert ledger["gross_leverage"].max() <= 1.5 * 1.01  # 盯市杠杆只因费用与行情漂移略高于分配上限
    # 逐小时账本自洽：权益 = 现金 + 浮动盈亏
    np.testing.assert_allclose(ledger["equity"].to_numpy(), (ledger["cash"] + ledger["unrealized"]).to_numpy(), rtol=0, atol=1e-15)


@pytest.mark.slow
def test_equity_at_entry_is_the_sizing_equity_at_the_decision_point(cta_world):
    """``equity_at_entry`` 是定仓用的决策时点权益（逐笔明细列，不参与任何汇总指标）：
    ``notional == weight * equity_at_entry`` 逐笔成立，且等于决策点前一个小时收盘后的账本权益。"""
    panel, start, end = cta_world
    _, _, result = world(panel, start, end, fee=0.001)
    trades = result.trades
    assert trades.height >= 20
    np.testing.assert_allclose(
        trades["notional"].to_numpy(), (trades["weight"] * trades["equity_at_entry"]).to_numpy(), rtol=1e-15, atol=0.0
    )
    # 4H 决策在 signal_time 那个小时的开头做（该小时的开盘成交、止损、资金费都还没发生）→ 权益 = 上一小时收盘后的权益
    before = result.ledger.select(pl.col("timestamp").alias("decision_hour"), pl.col("equity").alias("expected"))
    checked = trades.with_columns((pl.col("signal_time") - HOUR).alias("decision_hour")).join(before, on="decision_hour", how="left")
    assert checked.height == trades.height
    first = pl.col("expected").is_null()  # 决策点就是窗口的第一个小时：账本还没入账，权益 = 初始权益
    assert checked.filter(first)["equity_at_entry"].to_list() == [result.initial_equity] * checked.filter(first).height
    rest = checked.filter(~first)
    assert rest.height >= 20
    np.testing.assert_array_equal(rest["equity_at_entry"].to_numpy(), rest["expected"].to_numpy())


@pytest.mark.slow
def test_higher_fee_changes_the_equity_path_not_the_signals(cta_world):
    panel, start, end = cta_world
    cheap, dear = world(panel, start, end, fee=0.0)[2], world(panel, start, end, fee=0.0015)[2]
    assert cheap.ledger.height == dear.ledger.height
    assert dear.equity[-1] < cheap.equity[-1]
    assert dear.trades["fee_open"].sum() > cheap.trades["fee_open"].sum() == 0.0


# ======================================================================================
# 七、配置加载、锁定配置与冒烟全链路
# ======================================================================================
def test_load_cta_params_resolves_sections_and_validates_the_window():
    params = cp.load_cta_params(load_config("configs/cta/p4_cta_long_short.yaml"), run_id="check")
    assert params.run_id == "check" and params.run_name == "p4_cta_long_short"
    assert params.panel_dir.name == "panel" and params.output_dir.name == "outputs" and params.reports_dir.name == "cta"
    assert params.panel_start == dt.datetime(2022, 11, 1, tzinfo=UTC) and params.oos_start == dt.datetime(2023, 12, 1, tzinfo=UTC)
    assert params.oos_end == dt.datetime(2026, 11, 30, 23, tzinfo=UTC) and params.panel_end == params.oos_end
    assert params.n_months == 36 and params.smoke_warmup_days == 62
    assert isinstance(params.universe, UniverseParams) and params.universe.stablecoin_bases == frozenset(DEFAULT_STABLECOIN_BASES)
    assert isinstance(params.signals.tsmom_lookbacks, tuple) and isinstance(params.cost.stress_levels, tuple)
    assert cp.config_line(params) == "4H · Top 10 · 多空 · 吊灯 3×ATR · 防拥挤关"
    stringly = {
        "data": {"start": "2022-11-01", "oos_start": "2023-12-01", "oos_end": "2024-01-01 07:00:00", "end": None},
        "universe": {"top_n": "10", "min_adv_usd": "100000000"},
        "signals": {"eps": "1e-8"},
        "sizing": {"risk_per_trade": "0.008", "max_gross_leverage": 1.5},
        "rules": {"allow_short": True},
    }
    parsed = cp.load_cta_params(stringly)
    assert parsed.universe.top_n == 10 and parsed.universe.min_adv_usd == 1e8 and parsed.signals.eps == 1e-8
    assert parsed.sizing.risk_per_trade == 0.008 and parsed.oos_end == dt.datetime(2024, 1, 1, 7, tzinfo=UTC)
    assert parsed.panel_end == parsed.oos_end and parsed.run_id.startswith("p4_cta_") and parsed.cost == bt.CostParams()
    with pytest.raises(ValueError, match="不能为空"):
        cp.load_cta_params({**stringly, "signals": {"eps": None}})
    with pytest.raises(ValueError, match="不认识"):
        cp.load_cta_params({**stringly, "signals": {"bar_hours": 4, "entry": 0.5}})
    with pytest.raises(ValueError, match="布尔值"):
        cp.load_cta_params({**stringly, "rules": {"allow_short": "true"}})
    with pytest.raises(ValueError, match="映射"):
        cp.load_cta_params({**stringly, "rules": "long_short"})
    with pytest.raises(ValueError, match="整点"):
        cp.load_cta_params({**stringly, "data": {**stringly["data"], "oos_end": "2024-01-01 07:30:00"}})
    with pytest.raises(ValueError, match="data.start <= data.oos_start"):
        cp.load_cta_params({**stringly, "data": {**stringly["data"], "oos_start": "2025-01-01"}})
    with pytest.raises(ValueError, match="data.oos_start"):
        cp.load_cta_params({"data": {"start": "2022-11-01", "oos_end": "2024-01-01"}})


def test_locked_configs_only_differ_in_the_two_switches():
    loaded = {name: load_config(f"configs/cta/{name}.yaml") for name in CTA_CONFIGS}

    def flatten(node: dict, prefix: str = "") -> dict:
        out: dict = {}
        for key, value in node.items():
            if isinstance(value, dict):
                out.update(flatten(value, f"{prefix}{key}."))
            else:
                out[f"{prefix}{key}"] = value
        return out

    flat = {name: flatten(cfg) for name, cfg in loaded.items()}
    base = flat["p4_cta_long_short"]
    assert sorted(k for k in base if base[k] != flat["p4_cta_long_only"][k]) == ["rules.allow_short", "run.name"]
    assert sorted(k for k in base if base[k] != flat["p4_cta_ls_fguard"][k]) == ["rules.funding_crowd_guard", "run.name"]
    assert loaded["p4_cta_long_only"]["rules"]["allow_short"] is False
    assert loaded["p4_cta_ls_fguard"]["rules"]["funding_crowd_guard"] is True
    # 规格书事前锁定的常数（docs/PHASE4_CTA_SPEC.md 1.1 / 2.2 / 2.3 / 3.1 / 3.2）
    resolved = cp.load_cta_params(loaded["p4_cta_long_short"])
    assert resolved.universe.min_list_bars == 720 and resolved.universe.adv_window_bars == 720
    assert resolved.universe.min_adv_usd == 100_000_000 and resolved.universe.top_n == 10
    assert resolved.universe.missing_window_bars == 168 and resolved.universe.max_missing_ratio == 0.05
    assert (resolved.signals.bar_hours, resolved.signals.min_bars_per_bar) == (4, 3)
    assert (resolved.signals.vol_window, resolved.signals.atr_window, resolved.signals.donchian_window) == (60, 14, 20)
    assert resolved.signals.tsmom_lookbacks == (18, 60, 180) and resolved.signals.entry_score == 0.25 and resolved.signals.exit_score == 0.0
    assert resolved.rules.k_atr == 3.0 and resolved.rules.crowd_long_threshold == 0.0005 and resolved.rules.crowd_short_threshold == -0.0003
    assert resolved.rules.crowd_multiplier == 0.5 and resolved.rules.allow_short is True and resolved.rules.funding_crowd_guard is False
    assert (resolved.sizing.risk_per_trade, resolved.sizing.max_coin_weight) == (0.008, 0.25)
    assert (resolved.sizing.max_gross_leverage, resolved.sizing.min_alloc_weight) == (1.5, 0.05)
    assert resolved.engine.stale_hours == 24 and resolved.engine.initial_equity == 1.0 and resolved.engine.periods_per_year == 365
    assert resolved.engine.btc_symbol == BTC_SYMBOL
    assert resolved.cost.fee_one_way == 0.0008 and resolved.cost.stress_levels == (0.0005, 0.0008, 0.0010, 0.0015)
    assert resolved.cost.all_levels == (0.0005, 0.0008, 0.001, 0.0015)
    for name in CTA_CONFIGS:  # 配置文件里没有绝对路径或密钥
        text = (REPO_ROOT / "configs" / "cta" / f"{name}.yaml").read_text(encoding="utf-8")
        lowered = text.lower()
        assert "e:" + chr(92) not in lowered and "/users/" not in lowered and "://" not in lowered
        assert "api_key" not in lowered and "secret" not in lowered and "token=" not in lowered


@pytest.mark.slow
def test_smoke_run_writes_outputs_but_no_report(cta_world, tmp_path: Path):
    panel, _, _ = cta_world
    cfg = load_config("configs/cta/p4_cta_ls_fguard.yaml")
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    cfg["run"]["reports_dir"] = str(tmp_path / "reports")
    summary = cp.run_phase4_cta(cfg, panel=panel, smoke=True, run_id="smoke", console=cp.make_console())
    assert summary["smoke"] is True and summary["run_id"] == "smoke" and summary["config_line"].endswith("防拥挤开（×0.5）")
    assert summary["data"]["source"] == "synthetic" and summary["window"]["n_days"] == 138 and summary["window"]["n_months"] == 5
    assert [row["cost_one_way"] for row in summary["stress"]] == [0.0005, 0.0008, 0.0010, 0.0015]
    assert summary["metrics"]["n_days"] == 138 and set(summary["metrics"]) == set(cp.PERFORMANCE_KEYS)
    assert summary["trades"]["n_trades"] > 0 and set(summary["trades"]) == set(cp.TRADE_KEYS)
    assert summary["legs"]["long"]["n_trades"] > 0 and summary["legs"]["short"]["n_trades"] > 0
    assert summary["trades"]["n_crowd_halved"] >= 0
    assert [row["period"] for row in summary["yearly"]] == ["2024-03~07"]
    assert len(summary["pools"]) == 5 and all(len(row["symbols"]) == 10 for row in summary["pools"])
    assert summary["acceptance"]["passed"] in (True, False) and summary["gates"]["gate_3"] == summary["acceptance"]["passed"]
    assert summary["acceptance"]["sharpe_ge_1.5"] == (summary["metrics"]["sharpe"] >= 1.5)
    base = [row for row in summary["stress"] if row["cost_one_way"] == 0.0008][0]
    assert base["sharpe"] == summary["metrics"]["sharpe"] and base["total_return"] == summary["metrics"]["total_return"]
    assert [row["cost_one_way"] for row in summary["btc_buy_and_hold"]["stress"]] == [0.0005, 0.0008, 0.0010, 0.0015]
    out_dir = tmp_path / "outputs" / "smoke"
    assert sorted(path.name for path in out_dir.iterdir()) == sorted([*cp.REPORT_FILES, *DETAIL_FILES])
    assert not (tmp_path / "reports").exists()
    returned = {key: value for key, value in summary.items() if key != "output_dir"}
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) == json.loads(json.dumps(cp._jsonable(returned)))
    snapshot = yaml.safe_load((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"]["rules"]["funding_crowd_guard"] is True and snapshot["config"]["run"]["name"] == "p4_cta_ls_fguard"
    assert snapshot["acceptance"] == summary["acceptance"]
    markdown = (out_dir / "summary.md").read_text(encoding="utf-8")
    for heading in ("## 样本外表现", "## 成本压力测试", "## 交易统计", "### 敞口与损益来源", "### 多空分腿", "## 分年度净值倍数",
                    "## 逐币贡献", "## 月度 Top 10 币池", "## BTC 买入持有参照", "## 阶段四验收门槛 Gate 3"):
        assert f"\n{heading}" in markdown, heading
    assert "合成面板" in markdown and "`smoke`" in markdown
    nav = pl.read_csv(out_dir / "daily_nav.csv")
    assert nav.height == 138 and nav.columns == ["date", "cta_0.0005", "btc_0.0005", "cta_0.0008", "btc_0.0008", "cta_0.0010", "btc_0.0010",
                                                 "cta_0.0015", "btc_0.0015"]
    assert pl.read_csv(out_dir / "hourly_ledger.csv").height == 24 * 138
    assert pl.read_parquet(out_dir / "signals_4h.parquet").columns == signal_columns()


@pytest.mark.slow
def test_real_run_writes_the_same_summary_into_outputs_and_reports(cta_world, tmp_path: Path):
    panel, _, _ = cta_world
    cfg = load_config("configs/cta/p4_cta_long_only.yaml")
    cfg["data"] = {"panel_dir": "data/panel", "start": "2024-01-01", "oos_start": "2024-03-03", "oos_end": "2024-07-18 23:00:00"}
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    cfg["run"]["reports_dir"] = str(tmp_path / "reports")
    summary = cp.run_phase4_cta(cfg, panel=panel, run_id="memory", console=cp.make_console())
    assert summary["smoke"] is False and summary["data"]["source"] == "调用方传入的内存面板"
    for name in cp.REPORT_FILES:
        assert (tmp_path / "outputs" / "memory" / name).read_bytes() == (tmp_path / "reports" / "memory" / name).read_bytes()
    assert summary["output_dir"].endswith("memory") and summary["report_dir"].endswith("memory")
    assert summary["config_line"] == "4H · Top 10 · 纯多头 · 吊灯 3×ATR · 防拥挤关" and summary["legs"]["short"]["n_trades"] == 0


@pytest.mark.slow
def test_smoke_cli_runs_end_to_end_without_saving(capsys):
    assert cta_cli(["--smoke-test", "--no-save", "--config", "configs/cta/p4_cta_long_only.yaml", "--run-id", "cli_smoke"]) == 0
    out = capsys.readouterr().out
    assert "冒烟模式" in out and "全部产物已写入" not in out
    with pytest.raises(FileNotFoundError):
        cta_cli(["--smoke-test", "--no-save", "--config", "configs/does_not_exist.yaml"])


def test_real_window_is_rejected_when_the_panel_is_too_short(cta_world, tmp_path: Path):
    panel, _, _ = cta_world
    cfg = load_config("configs/cta/p4_cta_long_short.yaml")
    cfg["run"]["output_dir"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="不足以覆盖样本外窗口"):
        cp.run_phase4_cta(cfg, panel=panel, run_id="x", console=cp.make_console())
