"""【分支二 · AI Meta-Labeling / 体制识别】候选交易的 16 个正交因果特征（docs/PHASE4_STAGE2_SPEC.md 3.2）。

输入是共享底座的 1H 面板（``data/panel``）与宏观日线（``data/macro``）；输出是每个候选开仓 ``(symbol, side, signal_time)``
在决策时点 ``t = signal_time``（产生开仓指令的 4H 柱闭合时刻）上的一行特征。``hmm_chop_prob`` 不在这里算：它依赖各折
训练窗内拟合的 HMM，由 :mod:`src.meta_ai.train` 在 Walk-Forward 里逐折补上；本模块给出其余 15 个。

口径与防泄露
------------
* **4H 柱与指标独立重算**：分支隔离铁律禁止 ``src/meta_ai`` 导入 ``src.cta``，所以聚合与指标的公式在这里独立实现一份；
  它们必须与分支一 ``src.cta.signals`` **逐位相同**（``tests/test_phase4_meta_ai.py`` 在同一面板上逐列对比）。
  参数取自配置的 ``signals`` 段，与候选池 P4-Run3 是同一套（18 / 60 / 180 TSMOM、20 根 Donchian、ATR14、σ60）。
* 所有滚动量都在**保留下来的 4H 柱序列**上按合约向后计算，窗口含当前柱、只向后看；不满窗或窗口内含缺失时为 null。
* 特征只依赖 ``signal_time`` 及之前的数据。宏观状态经共享底座 ``align_macro_hourly`` 对齐到 ``signal_time``
  （交易日 D 的日线只在 D 22:00 UTC 之后可见）。

16 个特征（``d = +1`` 多 / ``-1`` 空；下标 ``t`` 即 ``signal_time`` 所在的信号柱）
-------------------------------------------------------------------------------------
1. 趋势与结构
   * ``tsmom_score_signed`` = ``d · S_t``（18 / 60 / 180 多尺度 TSMOM 合成得分，与候选池的开仓动量同一个 ``score``）；
   * ``side_sign`` = ``d``；
   * ``breakout_atr``：多头 ``(C_t − DC_High_t) / ATR_t``，空头 ``(DC_Low_t − C_t) / ATR_t``（Donchian 通道不含当前柱）；
   * ``dist_ema20_atr_signed`` = ``d · (C_t − EMA20_t) / ATR_t``；
2. 体制 / 垃圾时间
   * ``er_20`` / ``er_60``：20 根 / 60 根 4H 柱的考夫曼效率比；
   * ``atr_pct_rank_180``：``ATR_t / C_t`` 在最近 180 根柱（含当前）内的因果百分位秩；
   * ``hmm_chop_prob``：由 :mod:`src.meta_ai.train` 逐折补上；
3. 主动订单流
   * ``delta_ratio_signed`` = ``d · (2 · taker_buy_qvol_t − qvol_t) / max(qvol_t, eps)``；
   * ``cvd_div_12`` = ``d · ( z12(delta_ratio)_t − z12(log_ret)_t )``，其中 ``z12(x)_t = (x_t − mean_12(x)_t) / std_12(x)_t``
     （样本标准差 ddof=1；标准差为 0 时为 null）。规格书原文“12 根 4H 滚动 delta_ratio 均值 Z-Score 减去 12 根收益 Z-Score”
     只给了窗口 12、没给 Z-Score 的基准窗口，这里按“12 根滚动 Z-Score（分子用滚动均值）”理解；
   * ``vol_expansion_20`` = ``qvol_t / mean_20(qvol)_t``（窗口含当前柱）；
4. 合约拥挤度
   * ``funding_signed`` = ``d · funding_last_t``；
   * ``funding_pct_rank_180`` = ``d · ( rank_180(funding_last)_t − 0.5 )``；
5. 跨市场共振
   * ``btc_trend_align`` = ``d · S_BTC,t``（BTC 在同一根闭合柱上的 TSMOM 合成得分）；
   * ``macro_qqq_z_signed`` = ``d · qqq_ret_5d_z``；``macro_vix_z`` = ``vix_log_z``（共享底座的 60 交易日滚动 Z-Score）。

**因果百分位秩** ``rank_N(x)_t``：窗口 ``x_{t−N+1..t}``（含当前值）里严格小于当前值的个数加 0.5 倍等于当前值的个数
（并列取中位秩），再除以 ``N``，取值 ``(0, 1]``；窗口不满 ``N`` 根或含缺失时为 null。
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from functools import reduce

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from ..data.macro import align_macro_hourly

LONG, SHORT = "long", "short"
BAR_COLUMNS: tuple[str, ...] = ("symbol", "bar_time", "close_time", "open", "high", "low", "close", "n_bars", "quote_volume", "last_bar_ts")
TAKER_COLUMN = "taker_buy_quote_volume"
ER_SHORT_WINDOW = 20  # 考夫曼效率比的短窗口（根 4H 柱）
ER_LONG_WINDOW = 60  # 考夫曼效率比的长窗口（根 4H 柱）
EMA_SPAN = 20  # 价格乖离用的 EMA 窗口（根 4H 柱）
RANK_WINDOW = 180  # 因果百分位秩的回看窗口（30 天）
FLOW_WINDOW = 12  # 订单流 / 收益滚动 Z-Score 的窗口（48H）
VOLUME_WINDOW = 20  # 量能扩张比的均值的窗口
TS_US = pl.Datetime("us", "UTC")

FEATURES: tuple[str, ...] = (
    "tsmom_score_signed", "side_sign", "breakout_atr", "dist_ema20_atr_signed",
    "er_20", "er_60", "atr_pct_rank_180", "hmm_chop_prob",
    "delta_ratio_signed", "cvd_div_12", "vol_expansion_20",
    "funding_signed", "funding_pct_rank_180",
    "btc_trend_align", "macro_qqq_z_signed", "macro_vix_z",
)
HMM_FEATURE = "hmm_chop_prob"
TABLE_FEATURES: tuple[str, ...] = tuple(name for name in FEATURES if name != HMM_FEATURE)  # 本模块给出的 15 个
MACRO_COLUMNS: tuple[str, ...] = ("qqq_ret_5d_z", "vix_log_z")  # 用到的两个宏观状态
PANEL_COLUMNS: tuple[str, ...] = (
    "symbol", "timestamp", "open", "high", "low", "close", "quote_volume", TAKER_COLUMN, "funding_rate",
)


@dataclass(frozen=True)
class BarParams:
    """4H 柱与趋势指标的参数（与分支一候选池的 ``signals`` 段同值；这里独立声明，避免跨分支导入）。"""

    bar_hours: int = 4
    min_bars_per_bar: int = 3
    vol_window: int = 60
    atr_window: int = 14
    tsmom_lookbacks: tuple[int, ...] = (18, 60, 180)
    donchian_window: int = 20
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


# --------------------------------------------------------------------------------------
# 4H 柱（公式与 src.cta.signals.aggregate_bars 相同，必须逐位一致）
# --------------------------------------------------------------------------------------
def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：价格四项均为正且成交额为正（缺失按无效处理）。"""
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)


def aggregate_bars(panel: pl.DataFrame, params: BarParams = BarParams()) -> pl.DataFrame:
    """把有效 1H K 线按 UTC 整点聚合为 4H 柱，丢掉有效 1H K 线不足 ``min_bars_per_bar`` 的柱。

    聚合规则：``open = first``、``high = max``、``low = min``、``close = last``、``quote_volume = sum``、``n_bars = count``；
    ``funding_last`` 取柱内最后一根有效 1H K 线上的值（最近一次非零结算的资金费率向前填充）；``taker_buy_quote_volume = sum``。
    输出按 ``(symbol, bar_time)`` 升序，``close_time = bar_time + bar_hours``。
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
            TAKER_COLUMN,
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
            pl.col(TAKER_COLUMN).sum(),
        )
        .sort(["symbol", "bar_time"])
        .filter(pl.col("n_bars") >= params.min_bars_per_bar)
        .with_columns((pl.col("bar_time") + pl.duration(hours=params.bar_hours)).cast(ts_type).alias("close_time"))
        .select([*BAR_COLUMNS, "funding_last", TAKER_COLUMN])
    )


# --------------------------------------------------------------------------------------
# 指标（与分支一共用的量必须和 src.cta.signals 逐位一致；er_60 / atr_pct / 订单流三项为本分支新增）
# --------------------------------------------------------------------------------------
def _rolling_z(value: pl.Expr, sym: pl.Expr, window: int) -> pl.Expr:
    """按合约的 ``window`` 根滚动 Z-Score（样本标准差 ddof=1，满窗才有效，标准差为 0 时为 null）。

    必须 ``over(sym)``：否则窗口会跨到按行序排在前的另一个合约的末尾几根柱上（不是未来泄露，但会串合约）。
    """
    mean = value.rolling_mean(window, min_samples=window).over(sym)
    std = value.rolling_std(window, min_samples=window).over(sym)
    return pl.when(std > 0).then((value - mean) / std).otherwise(None)


def _efficiency_ratio(close: pl.Expr, sym: pl.Expr, window: int, eps: float) -> pl.Expr:
    """考夫曼效率比 ``|C_t − C_{t−W}| / max(Σ_{j=0}^{W−1} |C_{t−j} − C_{t−j−1}|, eps)``，满 ``W + 1`` 根保留柱才有值。"""
    change = (close - close.shift(1).over(sym)).abs()
    return (close - close.shift(window).over(sym)).abs() / pl.max_horizontal(
        change.rolling_sum(window, min_samples=window).over(sym), pl.lit(eps)
    )


def add_indicators(bars: pl.DataFrame, params: BarParams = BarParams()) -> pl.DataFrame:
    """在 4H 柱上逐合约计算趋势指标（输入须按 ``(symbol, bar_time)`` 升序）。输出列顺序见返回表的列。"""
    sym = pl.col("symbol")
    close = pl.col("close")
    log_close = close.log()
    sigma_denominator = pl.when(pl.col("sigma").is_not_null()).then(pl.max_horizontal(pl.col("sigma"), pl.lit(params.eps)))

    out = bars.with_columns(
        (log_close - log_close.shift(1).over(sym)).alias("log_ret"),
        close.shift(1).over(sym).alias("_prev_close"),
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
        (((log_close - log_close.shift(k).over(sym)) / (sigma_denominator * math.sqrt(k))).tanh()).alias(f"momentum_{k}")
        for k in params.tsmom_lookbacks
    ]
    out = out.with_columns(momentum)
    names = [f"momentum_{k}" for k in params.tsmom_lookbacks]
    # 任一档动量缺失时 S 为 null：用显式相加让 null 传播（mean_horizontal / sum_horizontal 默认跳过 null）
    score = reduce(operator.add, (pl.col(name) for name in names)) / len(names)
    out = out.with_columns(
        score.alias("score"),
        pl.col("high").shift(1).over(sym).rolling_max(params.donchian_window, min_samples=params.donchian_window).over(sym).alias("donchian_high"),
        pl.col("low").shift(1).over(sym).rolling_min(params.donchian_window, min_samples=params.donchian_window).over(sym).alias("donchian_low"),
    )
    ema = close.ewm_mean(span=EMA_SPAN, adjust=False, min_samples=EMA_SPAN).over(sym)
    volume_mean = pl.col("quote_volume").rolling_mean(VOLUME_WINDOW, min_samples=VOLUME_WINDOW).over(sym)
    out = out.with_columns(
        ((2.0 * pl.col(TAKER_COLUMN) - pl.col("quote_volume")) / pl.max_horizontal(pl.col("quote_volume"), pl.lit(params.eps))).alias("delta_ratio"),
        _efficiency_ratio(close, sym, ER_SHORT_WINDOW, params.eps).alias("er_20"),
        _efficiency_ratio(close, sym, ER_LONG_WINDOW, params.eps).alias("er_60"),
        pl.when(pl.col("atr").is_not_null())
        .then((close - ema) / pl.max_horizontal(pl.col("atr"), pl.lit(params.eps)))
        .otherwise(None)
        .alias("dist_ema20_atr"),
        pl.when(pl.col("atr").is_not_null()).then(pl.col("atr") / close).otherwise(None).alias("atr_pct"),
        # max_horizontal 会跳过 null：均值不满窗时必须显式置 null，否则会退化成除以 eps 的巨值
        pl.when(volume_mean.is_not_null())
        .then(pl.col("quote_volume") / pl.max_horizontal(volume_mean, pl.lit(params.eps)))
        .otherwise(None)
        .alias("vol_expansion_20"),
    )
    out = out.with_columns(
        (_rolling_z(pl.col("delta_ratio"), sym, FLOW_WINDOW) - _rolling_z(pl.col("log_ret"), sym, FLOW_WINDOW)).alias("cvd_divergence"),
    )
    out = out.with_columns(
        _rolling_rank(out, "atr_pct", "atr_pct_rank_180", RANK_WINDOW),
        _rolling_rank(out, "funding_last", "funding_pct_rank_180", RANK_WINDOW),
    )
    return out.drop("_prev_close").sort(["symbol", "bar_time"]).select(indicator_columns(params))


def indicator_columns(params: BarParams = BarParams()) -> list[str]:
    return [
        *BAR_COLUMNS, "funding_last", TAKER_COLUMN, "log_ret", "sigma", "true_range", "atr",
        *(f"momentum_{k}" for k in params.tsmom_lookbacks), "score", "donchian_high", "donchian_low",
        "delta_ratio", "er_20", "er_60", "dist_ema20_atr", "atr_pct", "cvd_divergence", "vol_expansion_20",
        "atr_pct_rank_180", "funding_pct_rank_180",
    ]


def midrank_pct(values: np.ndarray, window: int) -> np.ndarray:
    """因果百分位秩（见模块文档），逐元素只看 ``values`` 里它自己及之前 ``window − 1`` 个值；缺失 / 不满窗处为 NaN。"""
    series = np.asarray(values, dtype=float)
    n = series.size
    out = np.full(n, np.nan)
    if n < window:
        return out
    block = sliding_window_view(series, window)  # [n − window + 1, window]，每行一个窗口，最后一列是当前值
    current = block[:, -1:]
    less = (block < current).sum(axis=1)  # NaN 的比较结果为 False，缺失窗口由下一行统一置 NaN
    equal = (block == current).sum(axis=1)
    rank = (less + 0.5 * equal) / window
    rank[~np.isfinite(block).all(axis=1)] = np.nan
    out[window - 1 :] = rank
    return out


def _rolling_rank(frame: pl.DataFrame, column: str, alias: str, window: int) -> pl.Series:
    """按合约计算 ``column`` 的因果百分位秩（``frame`` 的行序保持不变）。"""
    out = np.full(frame.height, np.nan)
    for (_, group) in frame.with_row_index("_row").group_by("symbol", maintain_order=True):
        rows = group["_row"].to_numpy()
        out[rows] = midrank_pct(frame[column][rows].to_numpy(), window)
    return pl.Series(alias, out, dtype=pl.Float64).fill_nan(None)  # 缺失窗口统一记 null


def symbol_table(panel: pl.DataFrame, symbols: list[str] | tuple[str, ...], params: BarParams = BarParams()) -> pl.DataFrame:
    """若干合约的 4H 柱 + 全部指标（:func:`aggregate_bars` + :func:`add_indicators`），按 ``(symbol, bar_time)`` 升序。"""
    return add_indicators(aggregate_bars(panel.filter(pl.col("symbol").is_in(list(symbols))), params), params)


def btc_observations(table: pl.DataFrame, btc_symbol: str) -> tuple[np.ndarray, np.ndarray]:
    """HMM 的观测序列：BTC 保留柱上的 ``[log_ret, ATR14 / C, er_20]``。返回 ``(闭合时刻的纪元微秒, 观测矩阵 [n, 3])``。"""
    part = table.filter(pl.col("symbol") == btc_symbol).sort("bar_time")
    return (
        part["close_time"].cast(TS_US).dt.epoch("us").to_numpy(),
        part.select("log_ret", "atr_pct", "er_20").to_numpy().astype(float),
    )


# --------------------------------------------------------------------------------------
# 候选单 → 特征
# --------------------------------------------------------------------------------------
_OWN_COLUMNS: tuple[str, ...] = (
    "close", "atr", "score", "donchian_high", "donchian_low", "dist_ema20_atr", "er_20", "er_60", "atr_pct_rank_180",
    "delta_ratio", "cvd_divergence", "vol_expansion_20", "funding_last", "funding_pct_rank_180",
)


def attach_features(
    candidates: pl.DataFrame, table: pl.DataFrame, macro_daily: pl.DataFrame | None, *, btc_symbol: str
) -> pl.DataFrame:
    """给候选交易表（含 ``symbol / side / signal_time``）追加除 ``hmm_chop_prob`` 外的 15 个特征，行序与行数不变。

    ``table`` 是 :func:`symbol_table` 的输出且必须包含 ``btc_symbol``；``macro_daily`` 是共享底座
    ``add_macro_states`` 之后的宏观日线（``None`` 时两个宏观特征为 null，仅测试用）。
    每笔候选单的 ``signal_time`` 必须能在它自己的合约里找到闭合柱（候选池本来就由这些柱生成），找不到直接报错。
    """
    missing = [name for name in ("symbol", "side", "signal_time") if name not in candidates.columns]
    if missing:
        raise ValueError(f"候选交易表缺少列: {missing}（需要 symbol / side / signal_time）")
    cand = candidates.select("symbol", "side", "signal_time").with_columns(
        pl.col("signal_time").cast(TS_US).dt.epoch("us").alias("_t"),
        pl.when(pl.col("side") == LONG).then(1.0).when(pl.col("side") == SHORT).then(-1.0).alias("d"),
    )
    if cand["d"].null_count():
        bad = sorted(set(cand.filter(pl.col("d").is_null())["side"].to_list()))
        raise ValueError(f"候选交易表的 side 只能是 long / short，出现: {bad}")
    own = table.with_columns(pl.col("close_time").cast(TS_US).dt.epoch("us").alias("_t"))  # 候选合约自己的柱（BTC 也可以是候选合约）
    out = cand.join(own.select("symbol", "_t", *_OWN_COLUMNS), on=["symbol", "_t"], how="left")
    lost = int(out["close"].is_null().sum())
    if lost:
        raise ValueError(
            f"有 {lost} 笔候选单在 4H 柱表里找不到闭合时刻等于 signal_time 的信号柱"
            "（候选池与面板 / signals 参数不一致，或面板读取区间没有覆盖候选单）"
        )
    btc = table.filter(pl.col("symbol") == btc_symbol).with_columns(
        pl.col("close_time").cast(TS_US).dt.epoch("us").alias("_t")
    )
    out = out.join(btc.select("_t", pl.col("score").alias("btc_score")), on="_t", how="left")
    if macro_daily is None:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(name) for name in MACRO_COLUMNS)
    else:
        aligned = align_macro_hourly(macro_daily, cand["signal_time"]).select(
            pl.col("timestamp").dt.epoch("us").alias("_t"), *MACRO_COLUMNS
        )
        out = out.join(aligned, on="_t", how="left")
    d = pl.col("d")
    features = out.select(
        (d * pl.col("score")).alias("tsmom_score_signed"),
        d.alias("side_sign"),
        pl.when(d > 0)
        .then((pl.col("close") - pl.col("donchian_high")) / pl.col("atr"))
        .otherwise((pl.col("donchian_low") - pl.col("close")) / pl.col("atr"))
        .alias("breakout_atr"),
        (d * pl.col("dist_ema20_atr")).alias("dist_ema20_atr_signed"),
        pl.col("er_20"),
        pl.col("er_60"),
        pl.col("atr_pct_rank_180"),
        (d * pl.col("delta_ratio")).alias("delta_ratio_signed"),
        (d * pl.col("cvd_divergence")).alias("cvd_div_12"),
        pl.col("vol_expansion_20"),
        (d * pl.col("funding_last")).alias("funding_signed"),
        (d * (pl.col("funding_pct_rank_180") - 0.5)).alias("funding_pct_rank_180"),
        (d * pl.col("btc_score")).alias("btc_trend_align"),
        (d * pl.col("qqq_ret_5d_z")).alias("macro_qqq_z_signed"),
        pl.col("vix_log_z").alias("macro_vix_z"),
    )
    if features.height != candidates.height:  # 左连接键唯一，只为防御
        raise RuntimeError("特征表的行数与候选交易表不一致")
    return candidates.hstack(features.select(*TABLE_FEATURES))


def feature_matrix(frame: pl.DataFrame, features: tuple[str, ...] = FEATURES) -> np.ndarray:
    """特征表 → ``[n, 16]`` 的 numpy 矩阵（null 记 NaN，LightGBM 原生处理缺失）。"""
    return frame.select(features).to_numpy().astype(float)


__all__ = [
    "BAR_COLUMNS", "FEATURES", "HMM_FEATURE", "MACRO_COLUMNS", "PANEL_COLUMNS", "TABLE_FEATURES", "BarParams", "attach_features",
    "btc_observations", "feature_matrix", "indicator_columns", "is_valid_bar", "midrank_pct", "aggregate_bars", "add_indicators",
    "symbol_table",
]
