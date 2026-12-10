"""合成面板：无需外网数据，用于单元测试与端到端冒烟（列、类型与真实面板一致）。

生成的面板带有真实数据的典型结构：BTC 永续、一个稳定币合约、中途上市 / 中途下架的合约、
低流动性合约的随机缺线、00/08/16 UTC 结算的资金费率（个别合约为 4H 结算）。
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ..config import UTC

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
) -> pl.DataFrame:
    """生成长表面板（timestamp, symbol, OHLCV, 微观结构, mark_close, funding_rate）。"""
    if n_symbols < 8:
        raise ValueError("n_symbols 至少为 8，以覆盖 BTC / 稳定币 / 中途上市与下架 / 缺线等情形")
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0, 0.008, size=n_hours)
    frames: list[pl.DataFrame] = []
    illiquid = set(rng.choice(np.arange(4, n_symbols - 4), size=min(n_illiquid, max(0, n_symbols - 8)), replace=False))
    for i in range(n_symbols):
        if i == 0:
            name, sigma, beta = BTC_SYMBOL, 0.006, 0.0
        elif i == 1:
            name, sigma, beta = STABLE_SYMBOL, 1e-4, 0.0
        else:
            name, sigma, beta = f"S{i:03d}/USDT:USDT", rng.uniform(0.008, 0.045), rng.uniform(0.6, 1.6)
        # 中途上市：倒数第 3、4 个；中途下架：倒数第 1、2 个
        if i in (n_symbols - 4, n_symbols - 3):
            first, last = int(rng.integers(n_hours // 3, n_hours // 2)), n_hours
        elif i in (n_symbols - 2, n_symbols - 1):
            first, last = 0, int(rng.integers(n_hours // 2, 3 * n_hours // 4))
        else:
            first, last = 0, n_hours
        n = last - first
        lr = beta * market[first:last] + rng.normal(0.0, sigma, size=n)
        close = float(10 ** rng.uniform(0, 3)) * np.exp(np.cumsum(lr))
        open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0.0, sigma / 4, size=n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, sigma / 2, size=n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, sigma / 2, size=n)))
        base_volume = float(10 ** rng.uniform(3, 7)) * np.exp(rng.normal(0.0, 0.6, size=n))
        vwap = np.sqrt(open_ * close)
        ratio = np.clip(rng.normal(0.5, 0.1, size=n), 0.05, 0.95)
        ts = np.array(
            [(start + timedelta(hours=int(h))).replace(tzinfo=None) for h in range(first, last)],
            dtype="datetime64[ms]",
        )
        hour = (ts.astype("datetime64[h]").astype(np.int64) % 24)
        funding = np.where(hour % 8 == 0, rng.normal(0.0001, 0.0001, size=n), 0.0)
        if i == 2:  # 4H 结算的合约
            funding = np.where(hour % 4 == 0, rng.normal(0.00005, 0.00005, size=n), 0.0)
        if i == 1:
            funding = np.where(hour % 8 == 0, rng.normal(0.0, 1e-6, size=n), 0.0)
        frame = pl.DataFrame(
            {
                "timestamp": pl.Series(ts).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                "symbol": pl.Series([name] * n, dtype=pl.String),
                "open": pl.Series(open_, dtype=pl.Float64),
                "high": pl.Series(high, dtype=pl.Float64),
                "low": pl.Series(low, dtype=pl.Float64),
                "close": pl.Series(close, dtype=pl.Float64),
                "volume": pl.Series(base_volume, dtype=pl.Float64),
                "quote_volume": pl.Series(base_volume * vwap, dtype=pl.Float64),
                "count": pl.Series(rng.poisson(3000, size=n).astype(np.int64), dtype=pl.Int64),
                "taker_buy_volume": pl.Series(base_volume * ratio, dtype=pl.Float64),
                "taker_buy_quote_volume": pl.Series(base_volume * ratio * vwap, dtype=pl.Float64),
                "mark_close": pl.Series(close * (1 + rng.normal(0.0, 1e-4, size=n)), dtype=pl.Float64),
                "funding_rate": pl.Series(funding, dtype=pl.Float64),
            }
        )
        if i in illiquid and missing_frac > 0:  # 低流动性合约随机缺线
            frame = frame.filter(rng.random(n) >= missing_frac)
        frames.append(frame)
    return pl.concat(frames).sort(["timestamp", "symbol"])
