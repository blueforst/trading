"""【支柱 B · 指标】日权益序列上的绩效指标，与裁判层 / 分支一同一套定义。

分支隔离（``src/carry`` 不得导入 ``src/cta``），所以这里重新实现 ``src/cta/backtester.py`` 里的
``daily_equity`` / ``performance`` / ``btc_daily_returns`` 与 ``src/cta/pipeline.py`` 里的 ``yearly_multiples``：
年化、夏普、回撤、Calmar 都调用锁定裁判层 :mod:`src.judge.metrics` 的函数，逐位一致性由
``tests/test_phase5_carry.py`` 在相同输入上对照分支一的实现来保证。

统计口径
--------
* 绩效指标在**日权益序列**（UTC 每日 23:00）上计算，每年按 365 天年化；另报逐小时权益的最大回撤 ``max_drawdown_hourly``；
* ``realized_btc_beta`` 是日收益对 BTC 日收益的 OLS 斜率，``btc_daily_return_correlation`` 是两者的相关系数。
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt

PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate",
    "max_drawdown_hourly", "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
)
_NO_EXPOSURE: dict[str, Any] = {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}


def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[pl.Series, np.ndarray]:
    """日权益序列：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return pl.Series("date", [], dtype=pl.Date), values
    days = timestamps.dt.date()
    is_last = (days != days.shift(-1)).fill_null(True)
    return days.filter(is_last), values[is_last.to_numpy()]


def daily_returns(daily: np.ndarray, *, initial_equity: float) -> np.ndarray:
    """日简单收益 ``r_d = E_d / E_{d-1} - 1``（首日的前值取初始权益）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.r_[initial_equity, values[:-1]] - 1.0 if values.size else values


def btc_exposure(portfolio_ret: np.ndarray, btc_ret: np.ndarray) -> dict[str, Any]:
    """日收益对 BTC 日收益的 OLS 回归斜率（``realized_btc_beta``）与相关系数；两者都有值的日子参与回归。"""
    x, y = np.asarray(btc_ret, dtype=float), np.asarray(portfolio_ret, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(x.size)
    if n < 2:
        return {**_NO_EXPOSURE, "n_btc_days": n}
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return {
        "realized_btc_beta": sxy / sxx if sxx > 0 else None,
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None,
        "n_btc_days": n,
    }


def performance(
    dates: pl.Series | np.ndarray,
    daily: np.ndarray,
    *,
    initial_equity: float,
    hourly_equity: np.ndarray | None = None,
    btc_ret: pl.DataFrame | None = None,
    periods_per_year: int = 365,
) -> dict[str, Any]:
    """由日权益序列计算绩效指标（定义与 :func:`src.cta.backtester.performance` 相同，年化 / 夏普 / 回撤走裁判层函数）。"""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(PERFORMANCE_KEYS)
    returns = daily_returns(values, initial_equity=initial_equity)
    base = mt.performance_metrics(returns, periods_per_year)
    hourly = mt.max_drawdown(np.r_[initial_equity, np.asarray(hourly_equity, dtype=float)]) if hourly_equity is not None else None
    if btc_ret is not None and btc_ret.height:
        aligned = pl.DataFrame({"date": dates}).join(btc_ret, on="date", how="left")["btc_ret"].to_numpy()
        exposure = btc_exposure(returns, aligned)
    else:
        exposure = dict(_NO_EXPOSURE)
    return {
        "n_days": int(values.size),
        "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": hourly,
        **exposure,
    }


def evaluate(
    timestamps: pl.Series, equity: np.ndarray, btc_ret: pl.DataFrame | None = None, *, initial_equity: float = 1.0,
    periods_per_year: int = 365,
) -> dict[str, Any]:
    """一条逐小时权益曲线的绩效指标（日权益序列 → :func:`performance`）。"""
    dates, daily = daily_equity(timestamps, equity)
    return performance(
        dates, daily, initial_equity=initial_equity, hourly_equity=equity, btc_ret=btc_ret, periods_per_year=periods_per_year
    )


def btc_daily_returns(panel: pl.DataFrame, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
    """``[start, end]`` 内参照合约的日收益 ``(date, btc_ret)``：每个 UTC 自然日最后一根有效 1H K 线的 ``close`` 对前一日。

    首日的前值取 ``start`` 前一天的日收盘，所以首日也有收益。
    """
    day = pl.col("timestamp").dt.date()
    valid = (  # 有效 1H K 线：价格四项均为正且成交额为正（与分支一同口径；缺失按无效处理）
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)
    daily_close = (
        panel.filter(
            (pl.col("symbol") == symbol) & valid
            & (pl.col("timestamp") >= start - timedelta(days=1)) & (pl.col("timestamp") <= end)
        )
        .sort("timestamp")
        .group_by(day.alias("date"))
        .agg(pl.col("close").last())
        .sort("date")
        .with_columns(btc_ret=pl.col("close") / pl.col("close").shift(1) - 1.0)
    )
    return daily_close.filter(pl.col("date") >= start.date()).select("date", "btc_ret")


def _period_label(first: date, last: date) -> str:
    """区间标签：完整自然年 → ``2024``；否则 ``2023-12``、``2026-01~11`` 或跨年 ``2024-03~2025-02``。"""
    if first == date(first.year, 1, 1) and last == date(first.year, 12, 31):
        return str(first.year)
    head, tail = f"{first.year}-{first.month:02d}", f"{last.year}-{last.month:02d}"
    if head == tail:
        return head
    return f"{head}~{last.month:02d}" if first.year == last.year else f"{head}~{tail}"


def yearly_multiples(dates: pl.Series, daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    frame = pl.DataFrame({"date": dates, "equity": np.asarray(daily, dtype=float)})
    if frame.height == 0:
        return []
    rows: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for (year,), part in frame.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        first, last = part["date"][0], part["date"][-1]
        end_equity = float(part["equity"][-1])
        rows.append(
            {
                "period": _period_label(first, last),
                "year": int(year),
                "n_days": int(part.height),
                "nav": end_equity / start_equity,
                "start_date": first.isoformat(),
                "end_date": last.isoformat(),
            }
        )
        start_equity = end_equity
    return rows


__all__ = [
    "PERFORMANCE_KEYS", "btc_daily_returns", "btc_exposure", "daily_equity", "daily_returns", "evaluate", "performance",
    "yearly_multiples",
]
