"""【锁定裁判层】指标（docs/PHASE1_SPEC.md 3.5 / 5.2）：RankIC、ICIR、分层收益、年化收益、夏普、最大回撤、换手率。

年化约定：每年 ``24 * 365 / freq_hours`` 个调仓周期（8H → 1095 期）。
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from .backtester import BacktestResult

PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_periods", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate", "avg_turnover",
)
_NAN_METRICS: dict[str, float] = {key: float("nan") for key in PERFORMANCE_KEYS}


def periods_per_year(freq_hours: int) -> float:
    if freq_hours < 1:
        raise ValueError("freq_hours 必须 >= 1")
    return 24.0 * 365.0 / freq_hours


def max_drawdown(nav: np.ndarray) -> float:
    """最大回撤（<= 0 的比例）。"""
    values = np.asarray(nav, dtype=float)
    if values.size == 0:
        return float("nan")
    peak = np.maximum.accumulate(values)
    return float(np.min(values / peak - 1.0))


def performance_metrics(
    returns: np.ndarray | pl.Series, ppy: float, *, turnover: np.ndarray | None = None
) -> dict[str, float]:
    """由逐期收益计算绩效指标（年化收益按复利、夏普 / 索提诺按 ``ppy`` 年化）。"""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return dict(_NAN_METRICS, n_periods=0)
    nav = np.cumprod(1.0 + r)
    total = float(nav[-1])
    ann_return = total ** (ppy / n) - 1.0 if total > 0 else -1.0
    mean = float(r.mean())
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    ann_vol = std * math.sqrt(ppy)
    sharpe = mean / std * math.sqrt(ppy) if std and std > 0 else float("nan")
    downside = r[r < 0]
    down_std = float(downside.std(ddof=1)) if downside.size > 1 else float("nan")
    sortino = mean / down_std * math.sqrt(ppy) if down_std and down_std > 0 else float("nan")
    mdd = max_drawdown(nav)
    return {
        "n_periods": int(n),
        "ann_return": float(ann_return),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(mdd),
        "calmar": float(ann_return / abs(mdd)) if mdd < 0 else float("nan"),
        "win_rate": float((r > 0).mean()),
        "avg_turnover": float(np.nanmean(turnover)) if turnover is not None else float("nan"),
    }


def stress_table(result: BacktestResult) -> pl.DataFrame:
    """各成本档的样本外绩效（成本只作用于换手，故可在同一账本上线性折算）。"""
    ppy = periods_per_year(result.freq_hours)
    ledger = result.ledger
    gross = ledger["gross_ret"].to_numpy()
    funding = ledger["funding_ret"].to_numpy()
    turn = ledger["turnover"].to_numpy()
    rows = []
    for cost in sorted(result.nav):
        perf = performance_metrics(gross - funding - cost * turn, ppy, turnover=turn)
        rows.append(
            {
                "cost_one_way": cost,
                **{key: perf[key] for key in PERFORMANCE_KEYS},
                "total_return": float(result.nav[cost][-1]) if result.nav[cost].size else float("nan"),
            }
        )
    return pl.DataFrame(rows, schema={
        "cost_one_way": pl.Float64,
        "n_periods": pl.Int64,
        "ann_return": pl.Float64, "ann_vol": pl.Float64, "sharpe": pl.Float64, "sortino": pl.Float64,
        "max_drawdown": pl.Float64, "calmar": pl.Float64, "win_rate": pl.Float64, "avg_turnover": pl.Float64,
        "total_return": pl.Float64,
    })


# --------------------------------------------------------------------------------------
# RankIC / ICIR
# --------------------------------------------------------------------------------------
def _valid_rows(preds: pl.DataFrame, score_col: str, target_col: str) -> pl.DataFrame:
    return preds.filter(
        pl.col(score_col).is_not_null()
        & pl.col(score_col).is_finite()
        & pl.col(target_col).is_not_null()
        & pl.col(target_col).is_finite()
    )


def rank_ic_table(preds: pl.DataFrame, *, score_col: str = "score", target_col: str = "fwd_ret") -> pl.DataFrame:
    """逐截面 Spearman 秩相关（平均秩），返回 ``(timestamp, rank_ic, n)``；截面内无差异时 rank_ic 为 null。"""
    return (
        _valid_rows(preds, score_col, target_col)
        .group_by("timestamp")
        .agg(
            pl.corr(
                pl.col(score_col).rank(method="average"), pl.col(target_col).rank(method="average"), method="pearson"
            ).alias("rank_ic"),
            pl.len().alias("n"),
        )
        .sort("timestamp")
    )


def ic_summary(rank_ic: pl.Series | np.ndarray, ppy: float) -> dict[str, float]:
    """平均 RankIC、ICIR（逐期与年化）、t 统计量与 IC 为正的比例。"""
    keys = ("n_periods", "mean_rank_ic", "std_rank_ic", "icir", "icir_annualized", "ic_t_stat", "ic_positive_rate")
    ic = np.asarray(rank_ic, dtype=float)
    ic = ic[np.isfinite(ic)]
    n = ic.size
    if n == 0:
        return {"n_periods": 0, **{key: float("nan") for key in keys if key != "n_periods"}}
    mean = float(ic.mean())
    std = float(ic.std(ddof=1)) if n > 1 else float("nan")
    icir = mean / std if std and std > 0 else float("nan")
    return {
        "n_periods": int(n),
        "mean_rank_ic": mean,
        "std_rank_ic": std,
        "icir": float(icir),
        "icir_annualized": float(icir * math.sqrt(ppy)) if np.isfinite(icir) else float("nan"),
        "ic_t_stat": float(icir * math.sqrt(n)) if np.isfinite(icir) else float("nan"),
        "ic_positive_rate": float((ic > 0).mean()),
    }


# --------------------------------------------------------------------------------------
# 分层收益
# --------------------------------------------------------------------------------------
QUANTILE_SCHEMA: dict[str, pl.DataType] = {
    "group": pl.Int32,
    "n_periods": pl.UInt32,
    "mean_ret": pl.Float64,
    "ann_ret": pl.Float64,
    "mean_excess": pl.Float64,
    "ann_excess": pl.Float64,
    "excess_t_stat": pl.Float64,
}


def quantile_returns(
    preds: pl.DataFrame, n_groups: int = 5, *, score_col: str = "score", target_col: str = "fwd_ret"
) -> pl.DataFrame:
    """逐截面按分数升序分成 ``n_groups`` 组（第 ``n_groups`` 组分数最高）。

    返回 ``(timestamp, group, ret, cs_mean)``：各组等权收益与该截面全部样本的等权收益（截面均值）。
    """
    if n_groups < 2:
        raise ValueError("n_groups 必须 >= 2")
    ranked = _valid_rows(preds, score_col, target_col).with_columns(
        _rank=pl.col(score_col).rank(method="average").over("timestamp"),
        _n=pl.col(score_col).count().over("timestamp"),
        cs_mean=pl.col(target_col).mean().over("timestamp"),
    )
    ranked = ranked.with_columns(
        group=(pl.lit(n_groups, dtype=pl.Float64) * pl.col("_rank") / pl.col("_n"))
        .ceil()
        .cast(pl.Int32)
        .clip(1, n_groups)
    )
    return (
        ranked.group_by("timestamp", "group")
        .agg(pl.col(target_col).mean().alias("ret"), pl.col("cs_mean").first().alias("cs_mean"))
        .sort(["timestamp", "group"])
    )


def quantile_summary(quantiles: pl.DataFrame, ppy: float) -> pl.DataFrame:
    """各组的逐期均值、年化收益，以及相对截面均值的超额收益与其 t 统计量。"""
    if quantiles.height == 0:
        return pl.DataFrame(schema=QUANTILE_SCHEMA)
    excess = pl.col("ret") - pl.col("cs_mean")
    return (
        quantiles.group_by("group")
        .agg(
            pl.len().alias("n_periods"),
            pl.col("ret").mean().alias("mean_ret"),
            excess.mean().alias("mean_excess"),
            excess.std(ddof=1).alias("_std"),
        )
        .with_columns(
            ann_ret=pl.col("mean_ret") * ppy,
            ann_excess=pl.col("mean_excess") * ppy,
            excess_t_stat=pl.when(pl.col("_std") > 0)
            .then(pl.col("mean_excess") / pl.col("_std") * (pl.col("n_periods") - 1).sqrt())
            .otherwise(None),
        )
        .drop("_std")
        .sort("group")
    )


def quantile_monotonic(summary: pl.DataFrame) -> bool:
    """各组相对截面均值的超额收益是否随组别严格递增（第 1 组最低 … 第 n 组最高）。"""
    excess = summary.sort("group")["mean_excess"].to_numpy()
    return bool(excess.size >= 2 and np.all(np.diff(excess) > 0))


def long_short_spread(quantiles: pl.DataFrame) -> np.ndarray:
    """最高组减最低组的逐期多空价差。"""
    if quantiles.height == 0:
        return np.array([], dtype=float)
    wide = quantiles.pivot(values="ret", index="timestamp", on="group").sort("timestamp")
    groups = [c for c in wide.columns if c != "timestamp"]
    return (wide[max(groups)] - wide[min(groups)]).to_numpy()
