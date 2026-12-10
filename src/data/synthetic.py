"""合成面板：无需外网数据，用于单元测试与端到端冒烟（列、类型与真实面板一致）。

生成的面板带有真实数据的典型结构：BTC 永续、一个稳定币合约、中途上市 / 中途下架的合约、
低流动性合约的随机缺线、00/08/16 UTC 结算的资金费率（个别合约为 4H 结算）。
价格围绕初始水平做弱均值回复，成交额设定在“日均成交额 >= 2000 万 USDT”的量级，
因此除了上市不足 30 天、已下架或缺线过多的合约外都能进入可交易币池。
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from ..config import UTC
from .panel_builder import PANEL_SCHEMA

BTC_SYMBOL = "BTC/USDT:USDT"
STABLE_SYMBOL = "USDC/USDT:USDT"


def make_synthetic_panel(
    *,
    n_symbols: int = 40,
    n_hours: int = 24 * 150,
    start: datetime = datetime(2024, 1, 1, tzinfo=UTC),
    seed: int = 0,
    missing_frac: float = 0.03,
    n_illiquid: int = 6,
    mean_reversion: float = 0.01,
    log_quote_volume: tuple[float, float] = (6.7, 9.0),
) -> pl.DataFrame:
    """生成长表面板（timestamp, symbol, OHLCV, 微观结构, mark_close, funding_rate），按 (timestamp, symbol) 排序。"""
    if n_symbols < 8:
        raise ValueError("n_symbols 至少为 8，以覆盖 BTC / 稳定币 / 中途上市与下架 / 缺线等情形")
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0, 0.008, size=n_hours)
    sigma = np.concatenate([[0.006, 1e-4], rng.uniform(0.008, 0.045, size=n_symbols - 2)])
    beta = np.concatenate([[0.0, 0.0], rng.uniform(0.6, 1.6, size=n_symbols - 2)])
    log_p0 = rng.uniform(0.0, 3.0, size=n_symbols)
    noise = rng.normal(0.0, sigma[:, None], size=(n_symbols, n_hours))
    log_quote = rng.uniform(*log_quote_volume, size=n_symbols)

    # 对数价格路径（逐小时向量化）：市场因子 + 自身噪声 + 向初始水平的均值回复
    level = np.zeros(n_symbols)  # log(p / p0)
    log_price = np.empty((n_symbols, n_hours))
    for h in range(n_hours):
        level = level + beta * market[h] + noise[:, h] - mean_reversion * level
        log_price[:, h] = log_p0 + level

    illiquid = set(rng.choice(np.arange(4, n_symbols - 4), size=min(n_illiquid, max(0, n_symbols - 8)), replace=False))
    frames: list[pl.DataFrame] = []
    for i in range(n_symbols):
        if i == 0:
            name = BTC_SYMBOL
        elif i == 1:
            name = STABLE_SYMBOL
        else:
            name = f"S{i:03d}/USDT:USDT"
        # 中途上市：倒数第 3、4 个；中途下架：倒数第 1、2 个
        if i in (n_symbols - 4, n_symbols - 3):
            first, last = int(rng.integers(n_hours // 3, n_hours // 2)), n_hours
        elif i in (n_symbols - 2, n_symbols - 1):
            first, last = 0, int(rng.integers(n_hours // 2, 3 * n_hours // 4))
        else:
            first, last = 0, n_hours
        n = last - first

        close = np.exp(log_price[i, first:last])
        open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0.0, sigma[i] / 4, size=n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, sigma[i] / 2, size=n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, sigma[i] / 2, size=n)))
        quote_volume = float(10 ** log_quote[i]) * np.exp(rng.normal(0.0, 0.6, size=n))
        vwap = np.sqrt(open_ * close)
        ratio = np.clip(rng.normal(0.5, 0.1, size=n), 0.05, 0.95)
        hours = np.arange(first, last)
        hour_of_day = (start.hour + hours) % 24
        funding = np.where(hour_of_day % 8 == 0, rng.normal(0.0001, 0.0001, size=n), 0.0)
        if i == 2:  # 4H 结算的合约
            funding = np.where(hour_of_day % 4 == 0, rng.normal(0.00005, 0.00005, size=n), 0.0)
        if i == 1:
            funding = np.where(hour_of_day % 8 == 0, rng.normal(0.0, 1e-6, size=n), 0.0)
        stamps = np.datetime64(start.replace(tzinfo=None).replace(microsecond=0), "ms") + hours.astype("timedelta64[h]")
        frame = pl.DataFrame(
            {
                "timestamp": pl.Series(stamps).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                "symbol": pl.Series([name] * n, dtype=pl.String),
                "open": pl.Series(open_, dtype=pl.Float64),
                "high": pl.Series(high, dtype=pl.Float64),
                "low": pl.Series(low, dtype=pl.Float64),
                "close": pl.Series(close, dtype=pl.Float64),
                "volume": pl.Series(quote_volume / vwap, dtype=pl.Float64),
                "quote_volume": pl.Series(quote_volume, dtype=pl.Float64),
                "count": pl.Series(rng.poisson(3000, size=n).astype(np.int64), dtype=pl.Int64),
                "taker_buy_volume": pl.Series(quote_volume * ratio / vwap, dtype=pl.Float64),
                "taker_buy_quote_volume": pl.Series(quote_volume * ratio, dtype=pl.Float64),
                "mark_close": pl.Series(close * (1 + rng.normal(0.0, 1e-4, size=n)), dtype=pl.Float64),
                "funding_rate": pl.Series(funding, dtype=pl.Float64),
            }
        )
        if i in illiquid and missing_frac > 0:  # 低流动性合约随机缺线
            frame = frame.filter(rng.random(n) >= missing_frac)
        frames.append(frame)
    panel = pl.concat(frames).sort(["timestamp", "symbol"])
    return panel.select([pl.col(c).cast(t) for c, t in PANEL_SCHEMA.items()])
