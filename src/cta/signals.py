"""【实验层 · 阶段四】严格因果的 4H 聚合与趋势信号（docs/PHASE4_CTA_SPEC.md 第 2.1–2.2 节）。

时间约定
--------
* 1H 面板的 ``timestamp`` 是 K 线**开盘时间**；4H 柱 ``[T, T+4h)`` 的 ``bar_time = T``、``close_time = T + 4h``，
  在 ``close_time`` 才闭合可见（即 ``timestamp = T + 4h`` 的 1H K 线开盘瞬间）。撮合引擎只在 ``close_time`` 及之后使用这些信号。
* 有效 1H K 线：``open / high / low / close`` 均为正且 ``quote_volume > 0``（缺行、停摆或已下架后的僵尸 K 线都不算）。
  一根 4H 柱至少要有 ``min_bars_per_bar``（3）根有效 1H K 线才保留；不足的整柱丢弃（“缺线严重时跳过更新”）。
* 所有滚动窗口都在**保留下来的 4H 柱序列**上按合约向后数（与一期因子相同：只向后看，窗口含当前柱）。
  因此某个窗口“满 N 根才有效”指的是最近 N 根保留柱；主流币极少丢柱，时间间隔与根数只在个别合约上有个别柱的差别。

指标（逐合约）
--------------
* ``log_ret``：4H 对数收益率 ``ln(C_t / C_{t-1})``；
* ``sigma``：``log_ret`` 的 ``vol_window``（60）根滚动样本标准差（ddof=1），满窗才有效；
* ``true_range``：``max(H-L, |H-C_prev|, |L-C_prev|)``（没有前收盘时为 null）；
* ``atr``：``true_range`` 的 ``atr_window``（14）根简单均值，满窗才有效；
* ``momentum_L``：``tanh( ln(C_t / C_{t-L}) / (max(sigma, eps) * sqrt(L)) )``，``L`` 取 ``tsmom_lookbacks``（18 / 60 / 180）；
* ``score``：各 ``momentum_L`` 的等权平均（任一缺失即为 null）；
* ``donchian_high`` / ``donchian_low``：**不含当前柱**的 ``donchian_window``（20）根最高价 / 最低价，满窗才有效；
* ``funding_last``：截至该柱最后一根有效 1H K 线、最近一次非零结算的资金费率（与一期因子同一口径：非零值向前填充）。

Stage 2 新增（docs/PHASE4_STAGE2_SPEC.md 2.1，全部严格因果；原有列的位置与数值不变，新列追加在表尾）
------------------------------------------------------------------------------------------------
* ``taker_buy_quote_volume``：柱内有效 1H K 线的主动买入成交额之和（与 ``quote_volume`` 同步聚合）；
* ``delta_ratio``：主动买卖失衡 ``(2 · taker_buy_quote_volume − quote_volume) / max(quote_volume, eps)``，取值在 [-1, +1]；
* ``er_20``：考夫曼效率比 ``|C_t − C_{t-20}| / max(Σ_{j=0}^{19} |C_{t-j} − C_{t-j-1}|, eps)``，满 21 根保留柱才有值；
* ``dist_ema20_atr``：价格乖离 ``(C_t − EMA_20(C)_t) / max(ATR_14, eps)``，``EMA_20`` 为
  ``ewm_mean(span=20, adjust=False, min_samples=20)``；ATR 或 EMA 缺失时为 null（不会退化成除以 eps 的巨值）。
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from functools import reduce

import polars as pl

BAR_COLUMNS: tuple[str, ...] = ("symbol", "bar_time", "close_time", "open", "high", "low", "close", "n_bars", "quote_volume", "last_bar_ts")
DEFAULT_LOOKBACKS: tuple[int, ...] = (18, 60, 180)
ER_WINDOW = 20  # 考夫曼效率比窗口（根 4H 柱）；规则名 ``min_er_20`` 与列名 ``er_20`` 都绑定这个常数
EMA_SPAN = 20  # 价格乖离用的 EMA 窗口（根 4H 柱）
NEW_BAR_COLUMNS: tuple[str, ...] = ("taker_buy_quote_volume",)
NEW_INDICATOR_COLUMNS: tuple[str, ...] = ("delta_ratio", "er_20", "dist_ema20_atr")


@dataclass(frozen=True)
class SignalParams:
    bar_hours: int = 4
    min_bars_per_bar: int = 3
    vol_window: int = 60
    atr_window: int = 14
    tsmom_lookbacks: tuple[int, ...] = DEFAULT_LOOKBACKS
    donchian_window: int = 20
    entry_score: float = 0.25
    exit_score: float = 0.0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.bar_hours < 1 or 24 % self.bar_hours != 0:
            raise ValueError("bar_hours 必须能整除 24 小时（如 1 / 2 / 4 / 6 / 12 / 24）")
        if self.min_bars_per_bar < 1 or self.min_bars_per_bar > self.bar_hours:
            raise ValueError("min_bars_per_bar 必须在 [1, bar_hours] 内")
        if min(self.vol_window, self.atr_window, self.donchian_window) < 2:
            raise ValueError("vol_window / atr_window / donchian_window 必须 >= 2")
        if not self.tsmom_lookbacks or any(k < 1 for k in self.tsmom_lookbacks):
            raise ValueError("tsmom_lookbacks 必须是非空的正整数序列")
        if len(set(self.tsmom_lookbacks)) != len(self.tsmom_lookbacks):
            raise ValueError("tsmom_lookbacks 不能重复")
        if self.eps <= 0:
            raise ValueError("eps 必须 > 0")
        if not 0.0 <= self.entry_score <= 1.0:
            raise ValueError("entry_score 必须在 [0, 1] 内（tanh 的取值范围）")


def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：价格四项均为正且成交额为正（缺失按无效处理）。"""
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)


def aggregate_bars(panel: pl.DataFrame, params: SignalParams = SignalParams()) -> pl.DataFrame:
    """把有效 1H K 线按 UTC 整点聚合为 4H 柱，丢掉有效 1H K 线不足 ``min_bars_per_bar`` 的柱。

    聚合规则：``open = first``、``high = max``、``low = min``、``close = last``、``quote_volume = sum``、``n_bars = count``；
    ``funding_last`` 取柱内最后一根有效 1H K 线上的值（见模块文档）；``taker_buy_quote_volume = sum``（Stage 2，追加在表尾）。
    输出按 ``(symbol, bar_time)`` 升序。
    """
    sym = pl.col("symbol")
    ts_type = panel.schema["timestamp"]
    funding_last = (
        pl.when((pl.col("funding_rate") != 0) & pl.col("funding_rate").is_finite())
        .then(pl.col("funding_rate"))
        .otherwise(None)
        .forward_fill()
        .over(sym)
    )
    valid = (
        panel.filter(is_valid_bar())
        .sort(["symbol", "timestamp"])
        .select(
            "symbol",
            pl.col("timestamp").dt.truncate(f"{params.bar_hours}h").cast(ts_type).alias("bar_time"),
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "quote_volume",
            funding_last.alias("funding_last"),
            *NEW_BAR_COLUMNS,
        )
    )
    return (
        valid.group_by("symbol", "bar_time", maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.len().cast(pl.Int64).alias("n_bars"),
            pl.col("quote_volume").sum(),
            pl.col("funding_last").last(),
            pl.col("timestamp").max().alias("last_bar_ts"),
            *[pl.col(name).sum() for name in NEW_BAR_COLUMNS],
        )
        .sort(["symbol", "bar_time"])
        .filter(pl.col("n_bars") >= params.min_bars_per_bar)
        .with_columns((pl.col("bar_time") + pl.duration(hours=params.bar_hours)).cast(ts_type).alias("close_time"))
        .select(bar_columns())
    )


def bar_columns() -> list[str]:
    """4H 聚合表的列：Stage 1 的 11 列原位不动，Stage 2 新增列追加在表尾。"""
    return [*BAR_COLUMNS, "funding_last", *NEW_BAR_COLUMNS]


def add_indicators(bars: pl.DataFrame, params: SignalParams = SignalParams()) -> pl.DataFrame:
    """在 4H 柱上逐合约计算波动率、ATR、多尺度 TSMOM 与 Donchian 通道（输入须按 ``(symbol, bar_time)`` 升序）。

    Stage 2 另算 ``delta_ratio`` / ``er_20`` / ``dist_ema20_atr``（见模块文档）。输出列顺序：Stage 1 的列在前且原位不变，
    新增列追加在表尾。
    """
    sym = pl.col("symbol")
    log_close = pl.col("close").log()
    sigma_denominator = pl.when(pl.col("sigma").is_not_null()).then(pl.max_horizontal(pl.col("sigma"), pl.lit(params.eps)))

    out = bars.with_columns(
        (log_close - log_close.shift(1).over(sym)).alias("log_ret"),
        pl.col("close").shift(1).over(sym).alias("_prev_close"),
    )
    out = out.with_columns(
        pl.col("log_ret").rolling_std(params.vol_window, min_samples=params.vol_window).over(sym).alias("sigma"),
        pl.when(pl.col("_prev_close").is_not_null())
        .then(
            pl.max_horizontal(
                pl.col("high") - pl.col("low"),
                (pl.col("high") - pl.col("_prev_close")).abs(),
                (pl.col("low") - pl.col("_prev_close")).abs(),
            )
        )
        .otherwise(None)
        .alias("true_range"),
    )
    out = out.with_columns(pl.col("true_range").rolling_mean(params.atr_window, min_samples=params.atr_window).over(sym).alias("atr"))
    momentum = [
        (
            ((log_close - log_close.shift(k).over(sym)) / (sigma_denominator * math.sqrt(k))).tanh()
        ).alias(f"momentum_{k}")
        for k in params.tsmom_lookbacks
    ]
    out = out.with_columns(momentum)
    # 任一档动量缺失时 S 为 null：用显式相加让 null 传播（mean_horizontal / sum_horizontal 默认跳过 null）
    names = [f"momentum_{k}" for k in params.tsmom_lookbacks]
    score = reduce(operator.add, (pl.col(name) for name in names)) / len(names)
    out = out.with_columns(
        score.alias("score"),
        pl.col("high").shift(1).over(sym).rolling_max(params.donchian_window, min_samples=params.donchian_window).over(sym).alias("donchian_high"),
        pl.col("low").shift(1).over(sym).rolling_min(params.donchian_window, min_samples=params.donchian_window).over(sym).alias("donchian_low"),
    )
    out = out.with_columns(stage2_indicators(params))
    return out.drop("_prev_close").sort(["symbol", "bar_time"]).select(signal_columns(params))


def stage2_indicators(params: SignalParams = SignalParams()) -> list[pl.Expr]:
    """Stage 2 的三个因果指标表达式（``delta_ratio`` / ``er_20`` / ``dist_ema20_atr``），都在保留下来的 4H 柱上按合约向后计算。"""
    sym = pl.col("symbol")
    close = pl.col("close")
    change = (close - close.shift(1).over(sym)).abs()
    ema = close.ewm_mean(span=EMA_SPAN, adjust=False, min_samples=EMA_SPAN).over(sym)
    return [
        (
            (2.0 * pl.col("taker_buy_quote_volume") - pl.col("quote_volume"))
            / pl.max_horizontal(pl.col("quote_volume"), pl.lit(params.eps))
        ).alias("delta_ratio"),
        (
            (close - close.shift(ER_WINDOW).over(sym)).abs()
            / pl.max_horizontal(change.rolling_sum(ER_WINDOW, min_samples=ER_WINDOW).over(sym), pl.lit(params.eps))
        ).alias("er_20"),
        pl.when(pl.col("atr").is_not_null())
        .then((close - ema) / pl.max_horizontal(pl.col("atr"), pl.lit(params.eps)))
        .otherwise(None)
        .alias("dist_ema20_atr"),
    ]


SHORT_GATE_COLUMNS: tuple[str, ...] = ("bar_time", "close_time", "btc_close", "btc_ema_slow")


def btc_regime(bars: pl.DataFrame, btc_symbol: str, ema_bars: int) -> pl.DataFrame:
    """参照合约 4H 收盘价的慢速 EMA 体制（阶段七 ``rules.short_btc_regime_gate``，docs/PHASE7_RISK_PARITY_SPEC.md 2.1）。

    输入是 :func:`aggregate_bars` / :func:`add_indicators` 的 4H 柱表（任一均可），输出只含 ``btc_symbol`` 的行：
    ``btc_ema_slow`` 是保留下来的 4H 柱上 ``close`` 的 ``EMA(span=ema_bars, adjust=False)``，满 ``ema_bars`` 根才有值
    （与 ``dist_ema20_atr`` 的 EMA20 同一算法，窗口含当前柱）；被整根丢弃的 4H 柱没有行。每根柱的值在 ``close_time`` 才可见。
    """
    if ema_bars < 2:
        raise ValueError("ema_bars 必须 >= 2")
    return (
        bars.filter(pl.col("symbol") == btc_symbol)
        .sort("bar_time")
        .select(
            "bar_time",
            "close_time",
            pl.col("close").alias("btc_close"),
            pl.col("close").ewm_mean(span=ema_bars, adjust=False, min_samples=ema_bars).alias("btc_ema_slow"),
        )
    )


def signal_columns(params: SignalParams = SignalParams()) -> list[str]:
    """完整信号表的列（动量列名随 ``tsmom_lookbacks`` 变化）：Stage 1 的列在前且原位不变，Stage 2 新增列追加在表尾。"""
    momentum = [f"momentum_{k}" for k in params.tsmom_lookbacks]
    return [
        *BAR_COLUMNS, "funding_last", "log_ret", "sigma", "true_range", "atr", *momentum, "score", "donchian_high", "donchian_low",
        *NEW_BAR_COLUMNS, *NEW_INDICATOR_COLUMNS,
    ]


def compute_signals(panel: pl.DataFrame, params: SignalParams = SignalParams()) -> pl.DataFrame:
    """1H 面板 → 带指标的 4H 信号表（:func:`aggregate_bars` + :func:`add_indicators`）。"""
    return add_indicators(aggregate_bars(panel, params), params)
