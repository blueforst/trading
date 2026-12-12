"""【支柱 C · 信号】严格因果的 4H 聚合与 OI 反转特征（docs/PHASE6_TRI_PILLAR_SPEC.md 3.2 ~ 3.3）。

时间约定
--------
* 1H 面板的 ``timestamp`` 是 K 线**开盘时间**；4H 柱 ``[T, T+4h)`` 的 ``bar_time = T``、``close_time = T + 4h``，
  在 ``close_time`` 才闭合可见。撮合引擎只在 ``close_time`` 及之后使用这些信号（分支一同约定）。
* 4H 柱对齐 ``00 / 04 / 08 / 12 / 16 / 20 UTC``：把 1H 永续 K 线与 1H metrics 按 ``(timestamp, symbol)`` 左连接后聚合；
  一根 4H 柱至少要有 ``min_bars_per_bar``（3）根有效 1H K 线才保留（有效 K 线：价格四项为正且成交额为正）。
* 所有滚动窗口都在**保留下来的 4H 柱序列**上按合约向后计算，窗口含当前柱、只向后看；不满窗或窗口内含缺失时为 null
  （与分支一的 4H 指标同一约定）。

特征（逐合约）
--------------
* ``ema_20``：4H ``close`` 的 20 周期 EMA（``ewm_mean(span=20, adjust=False, min_samples=20)``）；
* ``atr_20``：``true_range`` 的 20 周期简单均值（Wilder 的真实波幅 ``max(H-L, |H-C_prev|, |L-C_prev|)``，满窗才有效），
  ``atr_pct = atr_20 / close``，``dist_ema20_atr = (close - ema_20) / max(atr_20, eps)``；
* ``oi_chg_12h = oi_t / oi_{t-3} - 1``、``oi_chg_24h = oi_t / oi_{t-6} - 1``（3 根 / 6 根 4H 柱前的币本位持仓量）；
* ``oi_chg_12h_z``：``oi_chg_12h`` 相对过去 60 根 4H 柱（含当前柱）的滚动 Z-score，分母是样本标准差（ddof=1）加 ``z_eps``；
* ``funding_pct_rank_180``：``funding_last``（最近一次非零结算的资金费率，与分支一同口径）在过去 180 根 4H 柱内的因果百分位秩
  ——窗口 ``x_{t-179..t}`` 里严格小于当前值的个数加 0.5 倍等于当前值的个数，再除以 180（与分支二特征表里同名列的定义逐位相同）；
* ``delta_ratio = (2 × taker_buy_quote_vol - quote_vol) / max(quote_vol, eps)``（4H 主动买卖失衡）；
* ``stabilize_long = (close > open) OR ((min(open, close) - low) / max(high - low, 1e-12) >= 0.40)``；
* ``stabilize_short = (close < open) OR ((high - max(open, close)) / max(high - low, 1e-12) >= 0.40)``。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. **metrics 的 4H 取值与前向填充**：每根 4H 柱的 ``oi_contracts`` / ``oi_value_usd`` / ``top_ls_acc_ratio`` /
   ``top_ls_pos_ratio`` / ``all_ls_acc_ratio`` 取该柱窗口内**最后一根有效** 1H 值。规格书原文“若缺失则不触发信号，严禁前向填充
   超过 1 根 4H 柱”，这里按字面实现为：某根柱窗口内没有任何有效值时，允许沿用**上一根柱**的值（:attr:`OiSignalParams.oi_ffill_limit`
   = 1），连续两根及以上缺失则为 null，依赖它的特征随之缺失、不触发信号；
2. **ATR 的平滑方式**：规格书写“20 周期 Wilder/SMA ATR”，这里取**简单均值**（真实波幅的 20 周期 SMA），与分支一
   ``src/cta/signals.py`` 的 ``atr`` 同一种算法，只是窗口从 14 换成 20；
3. **Z-score 的窗口含当前柱**：这是仓库里滚动 Z-score 的统一约定（分支二的 ``cvd_div_12`` 同样含当前值），一次急跌的当前柱会
   同时抬高窗口标准差，Z 的绝对值只会更保守。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from .universe import is_valid_kline

TS = pl.Datetime("ms", "UTC")
HOUR_MS = 3_600_000
# 4H 柱上直接取自 1H metrics 的列
METRIC_BAR_COLUMNS: tuple[str, ...] = ("oi_contracts", "oi_value_usd", "top_ls_acc_ratio", "top_ls_pos_ratio", "all_ls_acc_ratio")
BAR_COLUMNS: tuple[str, ...] = (
    "symbol", "bar_time", "close_time", "open", "high", "low", "close", "n_bars", "quote_volume", "taker_buy_quote_volume", "last_bar_ts",
    "funding_last", *METRIC_BAR_COLUMNS,
)
FEATURE_COLUMNS: tuple[str, ...] = (
    "true_range", "atr_20", "atr_pct", "ema_20", "dist_ema20_atr", "oi_chg_12h", "oi_chg_24h", "oi_chg_12h_z", "funding_pct_rank_180",
    "delta_ratio", "stabilize_long", "stabilize_short",
)
SIGNAL_COLUMNS: tuple[str, ...] = (*BAR_COLUMNS, *FEATURE_COLUMNS)


@dataclass(frozen=True)
class OiSignalParams:
    bar_hours: int = 4
    min_bars_per_bar: int = 3
    ema_span: int = 20
    atr_window: int = 20
    oi_ffill_limit: int = 1  # metrics 缺失时最多沿用前一根柱的值（规格书：严禁前向填充超过 1 根 4H 柱）；0 = 不填充
    z_window: int = 60
    z_eps: float = 1e-9
    rank_window: int = 180
    wick_ratio: float = 0.40
    wick_eps: float = 1e-12
    eps: float = 1.0e-8

    def __post_init__(self) -> None:
        if self.bar_hours < 1 or 24 % self.bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时（如 1 / 2 / 4 / 6 / 12 / 24）")
        if not 1 <= self.min_bars_per_bar <= self.bar_hours:
            raise ValueError("min_bars_per_bar 必须在 [1, bar_hours] 内")
        if min(self.ema_span, self.atr_window, self.z_window, self.rank_window) < 2:
            raise ValueError("ema_span / atr_window / z_window / rank_window 必须 >= 2")
        if self.oi_ffill_limit < 0:
            raise ValueError("oi_ffill_limit 必须 >= 0")
        if self.z_eps < 0 or self.wick_eps < 0:
            raise ValueError("z_eps 与 wick_eps 必须 >= 0")
        if self.eps <= 0:
            raise ValueError("eps 必须 > 0")
        if not 0.0 < self.wick_ratio < 1.0:
            raise ValueError("wick_ratio 必须在 (0, 1) 内")


# --------------------------------------------------------------------------------------
# 1H → 4H
# --------------------------------------------------------------------------------------
def _last_valid(name: str) -> pl.Expr:
    """柱窗口内最后一个有效 1H 值（有限且 > 0）；一个都没有时为 null。"""
    return pl.col(name).filter((pl.col(name) > 0).fill_null(False)).last()


def aggregate_bars(panel: pl.DataFrame, metrics: pl.DataFrame, params: OiSignalParams = OiSignalParams()) -> pl.DataFrame:
    """1H 永续 K 线 ⟕ 1H metrics → 4H 柱，丢掉有效 1H K 线不足 ``min_bars_per_bar`` 的柱。

    价格、成交额、主动买入成交额与 ``funding_last`` 的聚合规则与分支一相同（``open = first``、``high = max``、``low = min``、
    ``close = last``、求和、``funding_last`` 取柱内最后一根有效 1H K 线上的值）；metrics 各列取柱内最后一根有效 1H 值，
    再按 ``oi_ffill_limit`` 做有限次前向填充。输出按 ``(symbol, bar_time)`` 升序。
    """
    stamp = pl.col("timestamp").cast(TS)
    panel = panel.select("symbol", stamp.alias("timestamp"), "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume",
                         "funding_rate")
    metrics = metrics.select("symbol", stamp.alias("timestamp"), *METRIC_BAR_COLUMNS)
    joined = (
        panel.sort(["symbol", "timestamp"])
        .join(metrics.sort(["symbol", "timestamp"]), on=["symbol", "timestamp"], how="left")
        .filter(is_valid_kline())
    )
    sym = pl.col("symbol")
    funding_last = (
        pl.when((pl.col("funding_rate") != 0) & pl.col("funding_rate").is_finite()).then(pl.col("funding_rate")).otherwise(None)
        .forward_fill().over(sym)
    )
    bars = (
        joined.with_columns(pl.col("timestamp").dt.truncate(f"{params.bar_hours}h").cast(TS).alias("bar_time"), funding_last.alias("funding_last"))
        .group_by("symbol", "bar_time", maintain_order=True)
        .agg(
            pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
            pl.len().cast(pl.Int64).alias("n_bars"), pl.col("quote_volume").sum(), pl.col("taker_buy_quote_volume").sum(),
            pl.col("timestamp").max().alias("last_bar_ts"), pl.col("funding_last").last(),
            *[_last_valid(name).alias(name) for name in METRIC_BAR_COLUMNS],
        )
        .sort(["symbol", "bar_time"])
        .filter(pl.col("n_bars") >= params.min_bars_per_bar)
        .with_columns((pl.col("bar_time") + pl.duration(hours=params.bar_hours)).cast(TS).alias("close_time"))
    )
    if params.oi_ffill_limit > 0:
        bars = bars.with_columns(*[pl.col(name).forward_fill(limit=params.oi_ffill_limit).over(sym) for name in METRIC_BAR_COLUMNS])
    return bars.select(list(BAR_COLUMNS))


# --------------------------------------------------------------------------------------
# 4H 柱上的特征
# --------------------------------------------------------------------------------------
def midrank_pct(values: np.ndarray, window: int) -> np.ndarray:
    """因果百分位秩：窗口 ``x_{t-window+1..t}``（含当前值）里严格小于当前值的个数加 0.5 倍等于当前值的个数，除以 ``window``。

    逐元素只看 ``values`` 里它自己及之前 ``window - 1`` 个值；缺失（NaN）/ 不满窗处为 NaN。
    """
    series = np.asarray(values, dtype=float)
    out = np.full(series.size, np.nan)
    if series.size < window:
        return out
    block = sliding_window_view(series, window)  # [n − window + 1, window]，每行一个窗口，最后一列是当前值
    current = block[:, -1:]
    less = (block < current).sum(axis=1)  # NaN 的比较结果为 False，含缺失的窗口由下一行统一置 NaN
    equal = (block == current).sum(axis=1)
    rank = (less + 0.5 * equal) / window
    rank[~np.isfinite(block).all(axis=1)] = np.nan
    out[window - 1 :] = rank
    return out


def rolling_midrank(frame: pl.DataFrame, column: str, window: int) -> pl.Series:
    """按合约计算 ``column`` 的因果百分位秩（``frame`` 须按 ``(symbol, bar_time)`` 升序，行序保持不变）。"""
    out = np.full(frame.height, np.nan)
    for (_, group) in frame.with_row_index("_row").group_by("symbol", maintain_order=True):
        rows = group["_row"].to_numpy()
        out[rows] = midrank_pct(frame[column][rows].to_numpy(), window)
    return pl.Series(f"{column}_rank_{window}", out, dtype=pl.Float64).fill_nan(None)  # 缺失窗口统一记 null


def add_features(bars: pl.DataFrame, params: OiSignalParams = OiSignalParams()) -> pl.DataFrame:
    """在 4H 柱上逐合约计算乖离、ATR、币本位 OI 变化率、滚动 Z-score、资金费率分位、主动买卖失衡与企稳形态（输入须按
    ``(symbol, bar_time)`` 升序）。输出列顺序见 :data:`SIGNAL_COLUMNS`。"""
    sym = pl.col("symbol")
    close, high, low, open_ = pl.col("close"), pl.col("high"), pl.col("low"), pl.col("open")
    ema = close.ewm_mean(span=params.ema_span, adjust=False, min_samples=params.ema_span).over(sym)
    atr = pl.col("true_range").rolling_mean(params.atr_window, min_samples=params.atr_window).over(sym)
    oi, change = pl.col("oi_contracts"), pl.col("oi_chg_12h")
    z_mean = change.rolling_mean(params.z_window, min_samples=params.z_window).over(sym)
    z_std = change.rolling_std(params.z_window, min_samples=params.z_window).over(sym)
    range_ = pl.max_horizontal(high - low, pl.lit(params.wick_eps))  # 平盘柱（high == low）的分母取 wick_eps，占比为 0
    body_low, body_high = pl.min_horizontal(open_, close), pl.max_horizontal(open_, close)
    out = (
        bars.with_columns(pl.col("close").shift(1).over(sym).alias("_prev_close"))
        .with_columns(
            pl.when(pl.col("_prev_close").is_not_null())
            .then(pl.max_horizontal(high - low, (high - pl.col("_prev_close")).abs(), (low - pl.col("_prev_close")).abs()))
            .otherwise(None)
            .alias("true_range"),
            ema.alias("ema_20"),
            (oi / oi.shift(3).over(sym) - 1.0).alias("oi_chg_12h"),  # 3 根 4H 柱 = 12 小时
            (oi / oi.shift(6).over(sym) - 1.0).alias("oi_chg_24h"),  # 6 根 4H 柱 = 24 小时
        )
        .with_columns(atr.alias("atr_20"))
        .with_columns(
            pl.when(pl.col("atr_20").is_not_null()).then(pl.col("atr_20") / close).otherwise(None).alias("atr_pct"),
            # max_horizontal 会跳过 null：ATR 缺失时必须显式置 null，否则会退化成除以 eps 的巨值
            pl.when(pl.col("atr_20").is_not_null())
            .then((close - pl.col("ema_20")) / pl.max_horizontal(pl.col("atr_20"), pl.lit(params.eps)))
            .otherwise(None)
            .alias("dist_ema20_atr"),
            ((change - z_mean) / (z_std + params.z_eps)).alias("oi_chg_12h_z"),
            ((2.0 * pl.col("taker_buy_quote_volume") - pl.col("quote_volume"))
             / pl.max_horizontal(pl.col("quote_volume"), pl.lit(params.eps))).alias("delta_ratio"),
            ((close > open_) | ((body_low - low) / range_ >= params.wick_ratio)).alias("stabilize_long"),
            ((close < open_) | ((high - body_high) / range_ >= params.wick_ratio)).alias("stabilize_short"),
        )
        .with_columns(rolling_midrank(bars, "funding_last", params.rank_window).alias("funding_pct_rank_180"))
    )
    return out.drop("_prev_close").sort(["symbol", "bar_time"]).select(list(SIGNAL_COLUMNS))


def compute_signals(panel: pl.DataFrame, metrics: pl.DataFrame, params: OiSignalParams = OiSignalParams()) -> pl.DataFrame:
    """1H 永续面板 + 1H metrics 面板 → 带特征的 4H 信号表（:func:`aggregate_bars` + :func:`add_features`，只计算有 metrics 的合约）。"""
    symbols = metrics["symbol"].unique().to_list()
    return add_features(aggregate_bars(panel.filter(pl.col("symbol").is_in(symbols)), metrics, params), params)


# --------------------------------------------------------------------------------------
# 阶段八：现货主动买卖失衡（默认不用；只有配置了现货面板的实验才会给信号表追加这一列）
# --------------------------------------------------------------------------------------
SPOT_RATIO_COLUMN = "spot_delta_ratio"  # 信号表表尾的可选列：刚闭合 4H 柱上的现货主动买卖失衡


def is_valid_spot_bar() -> pl.Expr:
    """有效 1H 现货 K 线：价格四项为正、成交额为正且主动买入成交额非空（缺失按无效处理）。"""
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0)
        & (pl.col("quote_volume") > 0) & pl.col("taker_buy_quote_volume").is_not_null()
    ).fill_null(False)


def spot_delta_bars(spot: pl.DataFrame, params: OiSignalParams = OiSignalParams()) -> pl.DataFrame:
    """1H 现货 → 严格因果 4H 柱上的现货主动买卖失衡（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1；与分支一同一定义，分支隔离各算各的）。

    有效 1H 现货 K 线按 UTC 4H 整点聚合（与永续 4H 柱同一约定：有效 K 线不足 ``min_bars_per_bar`` 的整柱丢弃），
    ``spot_delta_ratio = (2 · Σ taker_buy_quote_volume − Σ quote_volume) / max(Σ quote_volume, eps)``，取值在 [-1, +1]，
    在 ``close_time`` 才闭合可见。输出 ``(spot_symbol, close_time, spot_delta_ratio)``，按 ``(spot_symbol, close_time)`` 升序。
    聚合前先按 ``(spot_symbol, timestamp)`` 排序：浮点求和与行序有关，排序后结果不依赖输入行序（逐位可复现）。
    """
    close_time = (pl.col("timestamp").dt.truncate(f"{params.bar_hours}h") + pl.duration(hours=params.bar_hours)).cast(TS)
    return (
        spot.filter(is_valid_spot_bar())
        .select("spot_symbol", "timestamp", close_time.alias("close_time"), "quote_volume", "taker_buy_quote_volume")
        .sort(["spot_symbol", "timestamp"])
        .group_by("spot_symbol", "close_time", maintain_order=True)
        .agg(pl.len().cast(pl.Int64).alias("n_bars"), pl.col("quote_volume").sum(), pl.col("taker_buy_quote_volume").sum())
        .filter(pl.col("n_bars") >= params.min_bars_per_bar)
        .select(
            "spot_symbol", "close_time",
            (
                (2.0 * pl.col("taker_buy_quote_volume") - pl.col("quote_volume"))
                / pl.max_horizontal(pl.col("quote_volume"), pl.lit(params.eps))
            ).alias(SPOT_RATIO_COLUMN),
        )
        .sort(["spot_symbol", "close_time"])
    )


def add_spot_delta(signals: pl.DataFrame, spot_bars: pl.DataFrame, matches: pl.DataFrame) -> pl.DataFrame:
    """给 4H 信号表在**表尾**追加 :data:`SPOT_RATIO_COLUMN`（行序与其余各列不变）。

    每根信号柱按闭合时刻 ``close_time`` 所在自然月的匹配表（:func:`src.oi_rev.universe.monthly_spot_matches`，只用月初之前的
    历史，严格因果）把永续映射到现货，再按 ``(spot_symbol, close_time)`` 取现货 4H 柱的失衡值；该月没有已验证匹配、或当根
    现货 4H 柱缺失时为 null（``rules.require_spot_absorb`` 下 null 一律不放行）。
    """
    if signals.height == 0:
        return signals.with_columns(pl.lit(None, dtype=pl.Float64).alias(SPOT_RATIO_COLUMN))
    key = pl.col("close_time").cast(TS)  # 两个面板的时间戳统一成毫秒精度再对齐
    ratio = (
        signals.select("symbol", key.alias("close_time")).with_row_index("_row")
        .with_columns(pl.col("close_time").dt.truncate("1mo").alias("month_start"))
        .join(
            matches.filter(pl.col("matched")).select("month_start", "symbol", "spot_symbol"), on=["month_start", "symbol"], how="left",
        )
        .drop("month_start")
        .join(spot_bars.select(key.alias("close_time"), "spot_symbol", SPOT_RATIO_COLUMN), on=["spot_symbol", "close_time"], how="left")
        .sort("_row")[SPOT_RATIO_COLUMN]
    )
    return signals.with_columns(ratio.alias(SPOT_RATIO_COLUMN))


__all__ = [
    "BAR_COLUMNS", "FEATURE_COLUMNS", "HOUR_MS", "METRIC_BAR_COLUMNS", "SIGNAL_COLUMNS", "SPOT_RATIO_COLUMN", "TS", "OiSignalParams",
    "add_features", "add_spot_delta", "aggregate_bars", "compute_signals", "midrank_pct", "rolling_midrank", "spot_delta_bars",
]
