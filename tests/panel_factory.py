"""测试用的小型面板 / 预测框构造工具（列与真实面板一致，便于手工核对数值）。"""
from __future__ import annotations

import datetime as dt
from typing import Callable, Iterable

import polars as pl

from src.data.panel_builder import PANEL_SCHEMA

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
Bar = tuple[int, float, float, float]  # (小时偏移, open, close, funding_rate)


def regular_bars(
    n: int,
    *,
    open_of: Callable[[int], float] = lambda h: 100.0 + h,
    funding_every: int = 8,
    funding: float = 0.0001,
    skip: Iterable[int] = (),
    start_hour: int = 0,
) -> list[Bar]:
    """``n`` 根规则 K 线；``close`` 取下一小时的开盘价，``funding`` 只在 ``hour % funding_every == 0`` 结算。"""
    skipped = set(skip)
    return [
        (h, open_of(h), open_of(h + 1), funding if h % funding_every == 0 else 0.0)
        for h in range(start_hour, start_hour + n)
        if h not in skipped
    ]


def frame_from_bars(
    bars: dict[str, list[Bar]],
    *,
    start: dt.datetime = T0,
    quote_volume_of: Callable[[str, int], float] = lambda symbol, hour: 1_000_000.0,
    volume: float = 1.0,
) -> pl.DataFrame:
    """由 ``symbol -> [(小时偏移, open, close, funding_rate)]`` 构造面板（按 symbol, timestamp 排序）。

    ``high/low`` 取 open / close 的包络；成交额由 ``quote_volume_of(symbol, hour)`` 给出（默认恒为 100 万）。
    """
    ts, sym, op, hi, lo, cl, fd, qv = [], [], [], [], [], [], [], []
    for symbol, rows in bars.items():
        for hour, open_, close, funding in rows:
            ts.append(start + dt.timedelta(hours=hour))
            sym.append(symbol)
            op.append(open_)
            cl.append(close)
            hi.append(max(open_, close))
            lo.append(min(open_, close))
            fd.append(funding)
            qv.append(quote_volume_of(symbol, hour))
    df = pl.DataFrame(
        {
            "timestamp": ts,
            "symbol": sym,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "volume": pl.Series([volume] * len(ts), dtype=pl.Float64),
            "quote_volume": pl.Series(qv, dtype=pl.Float64),
            "count": pl.Series([10] * len(ts), dtype=pl.Int64),
            "taker_buy_volume": pl.Series([volume / 2] * len(ts), dtype=pl.Float64),
            "taker_buy_quote_volume": pl.Series([volume / 2] * len(ts), dtype=pl.Float64),
            "mark_close": pl.Series(cl, dtype=pl.Float64),
            "funding_rate": pl.Series(fd, dtype=pl.Float64),
        }
    )
    return df.select([pl.col(c).cast(t) for c, t in PANEL_SCHEMA.items()]).sort(["symbol", "timestamp"])


def outcomes_frame(rows: list[tuple[dt.datetime, str, float | None, float | None]]) -> pl.DataFrame:
    """``(timestamp, symbol, fwd_ret, funding_hold)`` → 回测账本的 outcomes 输入。"""
    return pl.DataFrame(
        rows,
        schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "fwd_ret": pl.Float64, "funding_hold": pl.Float64},
        orient="row",
    )


def scores_frame(timestamps: list[dt.datetime], scores: dict[str, list[float]]) -> pl.DataFrame:
    """每个截面每个合约一行：``score``（``None`` 表示缺失）、``tradable``、``exec_ok``、``sigma_vol``。"""
    rows = []
    for i, ts in enumerate(timestamps):
        for symbol, values in scores.items():
            rows.append((ts, symbol, values[i]))
    return pl.DataFrame(rows, schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64}, orient="row")
