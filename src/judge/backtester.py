"""【锁定裁判层】含资金费率、漂移权重与摩擦成本的精确账本（docs/PHASE1_SPEC.md 3.5）。

记调仓截面 ``t`` 的目标权重为 ``w_t``，上一期持仓在价格波动后漂移成的实际权重为::

    w_drift_{t-1} = w_{t-1} (1 + r_{t-1}) / (1 + sum_j w_{j,t-1} r_{j,t-1})

则截面 ``t`` 的单期净收益（区间 ``(t-1, t]`` 的持仓损益，减去 ``t`` 时刻调仓的摩擦成本）::

    PnL_t = sum_i w_{i,t-1} r_{i,t-1} - sum_i w_{i,t-1} F_{i,t-1} - c * sum_i |w_{i,t} - w_drift_{i,t-1}|

* ``r``：执行延迟收益率（``t+1`` 开盘建仓、``t+1+H`` 开盘平仓）；
* ``F``：持仓周期 ``(t+1, t+1+H]`` 内结算的累计资金费率——多头（``w > 0``）遇正费率付息，空头收息；
* ``c``：单边综合摩擦（手续费 + 滑点），基准 0.08%，并输出 0.05% / 0.08% / 0.10% / 0.15% 四档压力测试。

未发生调仓的截面（可交易池不足）延续漂移后的持仓，换手为 0；已持有合约本期收益缺失时按 0 计。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import polars as pl


@dataclass(frozen=True)
class CostParams:
    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)

    def __post_init__(self) -> None:
        if self.fee_one_way < 0 or any(c < 0 for c in self.stress_levels):
            raise ValueError("成本必须 >= 0")

    @property
    def all_levels(self) -> tuple[float, ...]:
        """基准成本与压力档的并集（升序）。"""
        return tuple(sorted({self.fee_one_way, *self.stress_levels}))


@dataclass(frozen=True)
class BacktestResult:
    ledger: pl.DataFrame  # 每个调仓截面一行
    nav: dict[float, np.ndarray]  # 各成本档的净值序列（与 ledger 等长）
    freq_hours: int


def drift_weights(weights: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """``w_drift = w (1 + r) / (1 + sum(w r))``。"""
    weights = np.asarray(weights, dtype=float)
    returns = np.asarray(returns, dtype=float)
    return weights * (1.0 + returns) / (1.0 + float(np.dot(weights, returns)))


def period_pnl(weights: np.ndarray, returns: np.ndarray, funding: np.ndarray) -> tuple[float, float]:
    """返回 ``(毛收益 sum(w r), 资金费率收支 sum(w F))``；净损益 = 毛收益 - 资金费率收支。"""
    weights = np.asarray(weights, dtype=float)
    return float(np.dot(weights, returns)), float(np.dot(weights, funding))


def turnover(
    prev_symbols: Iterable[str],
    prev_drift_weights: np.ndarray,
    new_symbols: Iterable[str],
    new_weights: np.ndarray,
) -> float:
    """调仓换手 ``sum_s |w_new(s) - w_drift_prev(s)|``，合约取两侧并集。"""
    old = dict(zip(prev_symbols, np.asarray(prev_drift_weights, dtype=float)))
    new = dict(zip(new_symbols, np.asarray(new_weights, dtype=float)))
    total = 0.0
    for symbol in sorted(set(old) | set(new)):  # 固定求和顺序：结果不随进程的哈希种子变化
        total += abs(new.get(symbol, 0.0) - old.get(symbol, 0.0))
    return total


def _group_weights(targets: pl.DataFrame) -> dict[datetime, tuple[np.ndarray, np.ndarray]]:
    out: dict[datetime, tuple[np.ndarray, np.ndarray]] = {}
    if targets.height == 0:
        return out
    for (ts,), part in targets.group_by("timestamp", maintain_order=True):
        out[ts] = (np.asarray(part["symbol"].to_list()), part["weight"].to_numpy().astype(float))
    return out


def _group_outcomes(outcomes: pl.DataFrame) -> dict[datetime, dict[str, tuple[float, float]]]:
    lookup: dict[datetime, dict[str, tuple[float, float]]] = {}
    for (ts,), part in outcomes.group_by("timestamp", maintain_order=True):
        returns = part["fwd_ret"].fill_null(0.0).to_numpy()
        funding = part["funding_hold"].fill_null(0.0).to_numpy()
        lookup[ts] = {s: (float(r), float(f)) for s, r, f in zip(part["symbol"].to_list(), returns, funding)}
    return lookup


def _realized(outcomes_at: dict[str, tuple[float, float]], symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """已持有合约在某期的 ``r`` 与 ``F``；缺失按 0。"""
    pairs = [outcomes_at.get(s, (0.0, 0.0)) for s in symbols]
    returns = np.array([p[0] for p in pairs], dtype=float)
    funding = np.array([p[1] for p in pairs], dtype=float)
    return returns, funding


def run_backtest(
    targets: pl.DataFrame,
    outcomes: pl.DataFrame,
    cost: CostParams,
    *,
    freq_hours: int,
    timeline: Iterable[datetime] | None = None,
) -> BacktestResult:
    """精确账本。

    Args:
        targets: 目标权重 ``(timestamp, symbol, weight)``，只含发生调仓的截面
            （:func:`src.judge.portfolio.build_target_weights` 的输出）。
        outcomes: 每个调仓截面、每个合约的 ``(timestamp, symbol, fwd_ret, funding_hold)``。
        cost: 成本参数（基准 + 压力档）。
        freq_hours: 调仓周期；上一截面与当前截面间隔不等于该周期时，视为期间已清仓。
        timeline: 调仓时间轴；缺省取 ``outcomes`` 出现的时间戳。显式给出时，时间轴上没有任何样本的时点
            （如全市场停摆导致可交易池为空）同样按“不调仓、延续持仓”处理，该期持仓损益按 0 计。
    """
    if freq_hours < 1:
        raise ValueError("freq_hours 必须 >= 1")
    target_by_ts = _group_weights(targets)
    outcome_by_ts = _group_outcomes(outcomes)
    stamps = sorted(outcome_by_ts) if timeline is None else sorted(set(timeline) | set(outcome_by_ts))
    levels = cost.all_levels
    rows: list[tuple] = []
    held_symbols = np.array([], dtype=object)
    held_weights = np.array([], dtype=float)
    pending: tuple[float, float] | None = None  # 上一期持仓已实现、待在本期入账的 (毛收益, 资金费率收支)
    prev_ts: datetime | None = None

    def book(ts: datetime, gross_ret: float, funding_ret: float, turn: float, rebalanced: bool) -> None:
        rows.append(
            (
                ts,
                gross_ret,
                funding_ret,
                turn,
                rebalanced,
                int((held_weights > 0).sum()),
                int((held_weights < 0).sum()),
                float(np.abs(held_weights).sum()),
            )
        )

    for ts in stamps:
        # 1) 上一期持仓在 (prev_ts, ts] 的损益入账
        gross_ret, funding_ret = pending if pending is not None else (0.0, 0.0)
        pending = None
        if prev_ts is not None and ts - prev_ts != timedelta(hours=freq_hours):
            held_symbols, held_weights = np.array([], dtype=object), np.array([], dtype=float)  # 时间轴断裂：视为清仓
        # 2) t 时刻调仓：目标权重 vs 漂移后的实际权重
        if ts in target_by_ts:
            new_symbols, new_weights = target_by_ts[ts]
            turn = turnover(held_symbols.tolist(), held_weights, new_symbols.tolist(), new_weights)
            held_symbols, held_weights = new_symbols, new_weights
            rebalanced = True
        else:  # 不调仓：延续漂移后的持仓
            turn, rebalanced = 0.0, False
        book(ts, gross_ret, funding_ret, turn, rebalanced)
        # 3) 本期持仓到期末的漂移权重与已实现损益
        if held_symbols.size:
            returns, funding = _realized(outcome_by_ts.get(ts, {}), held_symbols)
            pending = period_pnl(held_weights, returns, funding)
            held_weights = drift_weights(held_weights, returns)
        prev_ts = ts

    # 最后一期的持仓损益（已实现，按期末平仓价入账；不额外计清仓成本）
    if pending is not None and prev_ts is not None:
        book(prev_ts + timedelta(hours=freq_hours), pending[0], pending[1], 0.0, False)

    timestamp_type = outcomes.schema["timestamp"] if outcomes.height else pl.Datetime("ms", "UTC")
    ledger = pl.DataFrame(
        rows,
        orient="row",
        schema={
            "timestamp": timestamp_type,
            "gross_ret": pl.Float64,
            "funding_ret": pl.Float64,
            "turnover": pl.Float64,
            "rebalanced": pl.Boolean,
            "n_long": pl.UInt32,
            "n_short": pl.UInt32,
            "gross_exposure": pl.Float64,
        },
    )
    gross = ledger["gross_ret"].to_numpy()
    funding = ledger["funding_ret"].to_numpy()
    turn = ledger["turnover"].to_numpy()
    navs = {c: np.cumprod(1.0 + gross - funding - c * turn) for c in levels}
    ledger = ledger.with_columns(
        pl.Series("net_ret", gross - funding - cost.fee_one_way * turn),
        pl.Series("nav", navs[cost.fee_one_way]),
    )
    return BacktestResult(ledger=ledger, nav=navs, freq_hours=freq_hours)
