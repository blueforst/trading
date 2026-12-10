"""一期 18 个正交种子因子（docs/PHASE1_SPEC.md 第 4 节），全部用纯 Polars 表达式按合约向后滚动计算。

约定
----
* 输入是 1H 面板（``timestamp`` 为 K 线开盘时间）。所有滚动窗口都**包含当前行**、只向后看；
  ``shift(k)`` / ``rolling(w)`` 作用在同一合约内（``over("symbol")``）。
* 面板不补缺线行，所以“过去 24h”即“该合约最近 24 根 K 线”；缺线率极低（实测 0.01%），
  两者只在个别合约上有个别小时的差别。
* 所有除法分母都加了 ``1e-8``（与规格书一致）；结果中的无穷值统一置为 null（缺失），
  截面标准化后再填 0。
* 残差动量需要 BTC 永续在同一时间戳上的收益：按 ``timestamp`` 左连接后再按 ``(symbol, timestamp)`` 排序，
  保证后续逐合约窗口计算的时间顺序。
"""
from __future__ import annotations

from typing import Sequence

import polars as pl

from .registry import FactorRegistry, FactorSpec

EPS = 1e-8
RET_HORIZONS = (4, 12, 24, 72, 168)

PHASE1_SPECS: tuple[FactorSpec, ...] = (
    # A. 量价动量与相对强弱
    FactorSpec("ret_4h", "A", "ln(C_t / C_{t-4})"),
    FactorSpec("ret_12h", "A", "ln(C_t / C_{t-12})"),
    FactorSpec("ret_24h", "A", "ln(C_t / C_{t-24})"),
    FactorSpec("ret_72h", "A", "ln(C_t / C_{t-72})"),
    FactorSpec("ret_168h", "A", "ln(C_t / C_{t-168})"),
    FactorSpec("res_mom_24h", "A", "r_24h - beta_168h * r_BTC,24h（beta 基于过去 168 根 1H 对数收益滚动估计）"),
    # B. 波动率与形态结构
    FactorSpec("vol_24h", "B", "过去 24 根 1H 对数收益率标准差"),
    FactorSpec("vol_168h", "B", "过去 168 根 1H 对数收益率标准差"),
    FactorSpec("vol_ratio_24_168", "B", "vol_24h / (vol_168h + 1e-8)"),
    FactorSpec("wick_asym_8h", "B", "过去 8 根上下影线不对称度 ((H - max(O,C)) - (min(O,C) - L)) / (H - L + 1e-8) 的均值"),
    # C. 主动买卖微观结构
    FactorSpec("taker_buy_ratio_8h", "C", "taker_buy_quote_volume / (quote_volume + 1e-8) 的 8 根均值"),
    FactorSpec("taker_buy_ratio_24h", "C", "同上，24 根均值"),
    FactorSpec("net_taker_flow_24h", "C", "sum(2 * taker_buy_quote_volume - quote_volume) / (sum(quote_volume) + 1e-8)，24 根"),
    FactorSpec("avg_trade_size_chg_24h", "C", "单笔平均成交额 quote_volume / (count + 1) 的 8 根均值相对 72 根均值的对数变化率"),
    # D. 资金费率衍生品特征
    FactorSpec("funding_last", "D", "截至 t 最近一次非零结算的资金费率（前向填充）"),
    FactorSpec("funding_sum_72h", "D", "过去 72 根累计资金费率"),
    FactorSpec("funding_sum_168h", "D", "过去 168 根累计资金费率"),
    FactorSpec("funding_zscore_30d", "D", "funding_last 相对过去 720 根滚动均值与标准差的 Z-Score"),
)
PHASE1_FACTORS: tuple[str, ...] = tuple(spec.name for spec in PHASE1_SPECS)


def register_phase1_factors(registry: FactorRegistry) -> None:
    """把一期因子登记进注册表（幂等）。"""
    for spec in PHASE1_SPECS:
        if spec.name not in registry.names():
            registry.register(spec)


def _finite(expr: pl.Expr) -> pl.Expr:
    """无穷值统一置为 null（缺失）。"""
    return pl.when(expr.is_finite()).then(expr).otherwise(None)


def add_factor_columns(
    panel: pl.DataFrame,
    names: Sequence[str],
    *,
    btc_symbol: str = "BTC/USDT:USDT",
) -> pl.DataFrame:
    """在面板上计算指定的一期因子，返回 ``(timestamp, symbol) + 因子列``。"""
    unknown = [n for n in names if n not in PHASE1_FACTORS]
    if unknown:
        raise ValueError(f"未注册的因子: {unknown}")
    if not names:
        return panel.select("timestamp", "symbol").sort(["symbol", "timestamp"])
    sym = pl.col("symbol")
    log_close = pl.when(pl.col("close") > 0).then(pl.col("close").log()).otherwise(None)

    df = panel.select(
        "timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "count",
        "taker_buy_quote_volume", "funding_rate",
    ).with_columns(
        log_close.alias("_lc"),
        log_close.diff().over(sym).alias("_lr"),  # 1H 对数收益率
    )
    btc = df.filter(sym == btc_symbol)
    if btc.height:  # BTC 的 1H / 24H 对数收益按时间戳对齐到所有合约
        df = df.join(
            btc.select(
                "timestamp",
                pl.col("_lr").alias("_btc_lr"),
                (pl.col("_lc") - pl.col("_lc").shift(24)).alias("_btc_r24"),
            ),
            on="timestamp",
            how="left",
        )
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_btc_lr"), pl.lit(None, dtype=pl.Float64).alias("_btc_r24"))
    df = df.sort(["symbol", "timestamp"])

    # ---- 第一层：收益率、波动率与各中间量（逐合约向后滚动） ----
    vol_24h = pl.col("_lr").rolling_std(24).over(sym)
    vol_168h = pl.col("_lr").rolling_std(168).over(sym)
    mean_x = pl.col("_btc_lr").rolling_mean(168).over(sym)
    mean_y = pl.col("_lr").rolling_mean(168).over(sym)
    mean_xy = (pl.col("_lr") * pl.col("_btc_lr")).rolling_mean(168).over(sym)
    mean_xx = (pl.col("_btc_lr") ** 2).rolling_mean(168).over(sym)
    var_x = mean_xx - mean_x * mean_x
    beta = pl.when(var_x > 1e-18).then((mean_xy - mean_x * mean_y) / var_x).otherwise(None)
    funding_last = (
        pl.when((pl.col("funding_rate") != 0) & pl.col("funding_rate").is_finite())
        .then(pl.col("funding_rate"))
        .otherwise(None)
        .forward_fill()
        .over(sym)
    )
    df = df.with_columns(
        [(pl.col("_lc") - pl.col("_lc").shift(h)).over(sym).alias(f"ret_{h}h") for h in RET_HORIZONS]
        + [
            beta.alias("_beta"),
            vol_24h.alias("vol_24h"),
            vol_168h.alias("vol_168h"),
            funding_last.alias("funding_last"),
            (pl.col("quote_volume") / (pl.col("count").cast(pl.Float64) + 1.0)).alias("_trade_size"),
            (pl.col("taker_buy_quote_volume") / (pl.col("quote_volume") + EPS)).alias("_taker_ratio"),
        ]
    )

    # ---- 第二层：由第一层派生的因子 ----
    wick = (
        (pl.col("high") - pl.max_horizontal("open", "close")) - (pl.min_horizontal("open", "close") - pl.col("low"))
    ) / (pl.col("high") - pl.col("low") + EPS)
    quote_volume = pl.col("quote_volume").fill_null(0.0)
    funding = pl.col("funding_rate").fill_null(0.0)
    mean_8 = pl.col("_trade_size").rolling_mean(8).over(sym)
    mean_72 = pl.col("_trade_size").rolling_mean(72).over(sym)
    zscore_std = pl.col("funding_last").rolling_std(720).over(sym)
    derived: dict[str, pl.Expr] = {
        "res_mom_24h": pl.col("ret_24h") - pl.col("_beta") * pl.col("_btc_r24"),
        "vol_ratio_24_168": pl.col("vol_24h") / (pl.col("vol_168h") + EPS),
        "wick_asym_8h": wick.rolling_mean(8).over(sym),
        "taker_buy_ratio_8h": pl.col("_taker_ratio").rolling_mean(8).over(sym),
        "taker_buy_ratio_24h": pl.col("_taker_ratio").rolling_mean(24).over(sym),
        "net_taker_flow_24h": (2.0 * pl.col("taker_buy_quote_volume").fill_null(0.0) - quote_volume).rolling_sum(24).over(sym)
        / (quote_volume.rolling_sum(24).over(sym) + EPS),
        "avg_trade_size_chg_24h": (mean_8 / mean_72).log(),
        "funding_sum_72h": funding.rolling_sum(72).over(sym),
        "funding_sum_168h": funding.rolling_sum(168).over(sym),
        "funding_zscore_30d": (pl.col("funding_last") - pl.col("funding_last").rolling_mean(720).over(sym))
        / pl.when(zscore_std > 0).then(zscore_std).otherwise(None),
    }
    df = df.with_columns([expr.alias(name) for name, expr in derived.items()])
    return df.select(
        ["timestamp", "symbol"] + [_finite(pl.col(name)).alias(name) for name in names]
    ).sort(["symbol", "timestamp"])
