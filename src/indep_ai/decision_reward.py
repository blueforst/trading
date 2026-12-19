"""【独立 AI 线 · 阶段十九 第 3 节】24H 双路径增量价值奖励引擎（docs/PHASE19_REGISTER.md 第 3 节；设计文档《Phase 19｜交易奖励函数与持仓决策设计》第 3 节）。

给定 UTC 00 决策时点 ``t`` 的账户快照与一笔可选新腿（状态机 + 资金费过滤 + 崩盘防线之后、组合约束之前的 ``open`` / ``reverse``）：

* **路径 A（接受）**：保留原策略拟执行的新腿，经过同一套组合约束（净敞口上限 → 组合波动缩放 → 总名义上限）、订单复核、撮合、资金费、
  缺线保护；其余提议与正式回测完全一致；
* **路径 B（拒绝）**：在组合约束之前删除这一笔可选新腿（``open`` → 保持空仓并撤销同合约未成交旧开仓单；``reverse`` → 降级为只平旧仓的
  ``exit``），其余原始提议完全相同，重新计算整个组合约束与实际成交；
* 两条路径从同一份快照独立演进 24 小时（``t .. t+23``，末端以最后已闭合小时收盘盯市，不强制平仓、不计虚构期末清算费），
  ``E_A`` / ``E_B`` 为两条路径末端权益，``E₀`` 为两条路径相同的决策前权益。

首版奖励（账户权益基点，带符号；``Y > 0`` 说明事后接受更有利）::

    Y = 10,000 × (E_A − E_B) / E₀

分解校验：``E_A − E_B = 价格损益差 + 资金费净收入差 − 手续费差``（价格损益含未实现；资金费按实际持仓结算；手续费只在实际成交时
按单边名义计一次）。两条路径全部权益流完全相同时 ``Y = 0``。风险项预留 ``Yrisk = Y − λ × (D_A − D_B)``（``D`` 为 24 小时内相对
``E₀`` 的最大向下偏离，按权益基点计，最低 0；首版 ``λ = 0`` 不启用）。另报 24 小时后两条路径按相同费率清仓的敏感性。

本模块只读（不重训、不调参、不改任何阈值），只依赖共享底座与独立 AI 线内部模块；``backtester`` 的 ``reward_probe`` / ``reward_reject``
两个只读参数缺省为 None / 空，关闭时不改变任何既有路径的任何数值。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from . import backtester as bt
from .universe import DensePanel

REWARD_SCALE = 10000.0  # 权益基点换算：Y = REWARD_SCALE × (E_A − E_B) / E₀
HORIZON_HOURS = 24  # 两条路径独立演进的小时数：t .. t+23
DEFAULT_RISK_LAMBDA = 0.0  # 首版风险项 λ = 0（不启用）
REWARD_TOL = 1e-9  # 验收与分解残差容差（权益基点）
ROW_KEYS: tuple[str, ...] = (
    "hour_idx", "time", "symbol_idx", "symbol", "kind", "target_weight", "held_weight", "score", "sigma_day", "w_base",
    "score_rank", "n_scores", "equity_start", "equity_a", "equity_b", "price_diff_bp", "funding_diff_bp", "fee_diff_bp",
    "delta_bp", "reward_y_bp", "drawdown_a_bp", "drawdown_b_bp", "reward_yrisk_bp", "liq_value_a_bp", "liq_value_b_bp",
    "reward_y_liq_bp", "identity_error_bp", "decomp_residual_bp", "n_fills_a", "n_fills_b", "horizon_hours",
)


@dataclass(frozen=True)
class RewardRow:
    """一笔候选的新腿在 24H 双路径上的结果（权益基点；equity 为初始净值单位）。"""

    hour_idx: int
    time: str
    symbol_idx: int
    symbol: str
    kind: str
    target_weight: float
    held_weight: float
    score: float | None
    sigma_day: float | None
    w_base: float | None
    score_rank: int | None
    n_scores: int
    equity_start: float
    equity_a: float
    equity_b: float
    price_diff_bp: float
    funding_diff_bp: float
    fee_diff_bp: float
    delta_bp: float
    reward_y_bp: float
    drawdown_a_bp: float
    drawdown_b_bp: float
    reward_yrisk_bp: float
    liq_value_a_bp: float
    liq_value_b_bp: float
    reward_y_liq_bp: float
    identity_error_bp: float
    decomp_residual_bp: float
    n_fills_a: int
    n_fills_b: int
    horizon_hours: int

    def as_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in ROW_KEYS}


def slice_predictions(preds: bt.Predictions, first_hour: int, last_hour: int) -> bt.Predictions:
    """按小时下标闭区间 ``[first_hour, last_hour]`` 切出一份只含窗口内预测的 ``Predictions``（值不变）。"""
    hours = np.asarray(preds.hour_idx, dtype=np.int64)
    keep = (hours >= first_hour) & (hours <= last_hour)
    return bt.Predictions(
        hours[keep], np.asarray(preds.symbol_idx, dtype=np.int64)[keep],
        np.asarray(preds.y_hat, dtype=np.float64)[keep], np.asarray(preds.sigma_day, dtype=np.float64)[keep],
    )


def _start_unrealized(state: bt.BacktestState | None) -> float:
    if state is None:
        return 0.0
    return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in state.positions.values() if pos.qty != 0.0)


def state_equity(state: bt.BacktestState | None, rules: bt.TradingRules) -> float:
    """决策前权益 ``E₀ = cash + 已实现 + 浮动盈亏``（``state`` 为 None 时是初始权益）。"""
    if state is None:
        return float(rules.initial_equity)
    return float(state.cash) + _start_unrealized(state)


def _path_stats(result: bt.BacktestResult, state0: bt.BacktestState | None, equity0: float) -> dict[str, Any]:
    """一条 24H 路径的期末权益、价格 / 资金费 / 手续费、最大向下偏离与期末清仓敏感性。"""
    ledger = result.ledger
    equity_end = float(ledger["equity"][-1])
    price_pnl = math.fsum(ledger["price_pnl"]) + (float(ledger["unrealized"][-1]) - _start_unrealized(state0))
    funding = math.fsum(ledger["funding_pnl"])
    fees = math.fsum(ledger["fees"])
    identity = abs(equity_end - equity0 - (price_pnl + funding - fees))
    equity_series = ledger["equity"].to_numpy().astype(float)
    drawdown = max(0.0, equity0 - float(equity_series.min())) if equity_series.size else 0.0
    drawdown_bp = REWARD_SCALE * drawdown / equity0 if equity0 > 0.0 else 0.0
    gross_end = float(ledger["gross_notional"][-1]) if ledger.height else 0.0
    liq_value = equity_end - float(result.cost.fee_one_way) * gross_end  # 按相同单边费率清仓的敏感性（不进入正式奖励）
    return {
        "equity": equity_end, "price_pnl": price_pnl, "funding": funding, "fees": fees, "identity": identity,
        "drawdown_bp": drawdown_bp, "liq_value": liq_value, "n_fills": int(result.fills.height),
    }


def _window_hours(hour: int, n_hours: int, horizon: int) -> tuple[int, int]:
    if horizon < 1:
        raise ValueError("horizon_hours 必须 >= 1")
    return hour, min(hour + horizon - 1, n_hours - 1)


def _run_window(
    dense: DensePanel, pools: Mapping[datetime, Sequence[str]], window_preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    hour: int, last: int, state0: bt.BacktestState | None, reward_probe: list[dict[str, Any]] | None = None,
    reject: Mapping[int, Sequence[int]] | None = None,
) -> bt.BacktestResult:
    return bt.run_backtest(
        dense, dict(pools), window_preds, rules, cost, start=dense.time_of(hour), end=dense.time_of(last),
        init_state=state0, return_state=True, reward_probe=reward_probe, reward_reject=reject,
    )


def _clean(value: float | None) -> float | None:
    return None if value is None else (float(value) if math.isfinite(float(value)) else None)


def _row(entry: Mapping[str, Any], row_a: Mapping[str, Any], row_b: Mapping[str, Any], *, equity0: float, horizon: int, risk_lambda: float) -> RewardRow:
    """把两条路径的统计拼成一条奖励行（权益基点；带符号，``Y > 0`` 说明接受更有利）。"""
    ea, eb = float(row_a["equity"]), float(row_b["equity"])
    delta = ea - eb
    price_diff = float(row_a["price_pnl"]) - float(row_b["price_pnl"])
    funding_diff = float(row_a["funding"]) - float(row_b["funding"])
    fee_diff = float(row_a["fees"]) - float(row_b["fees"])  # 手续费差（A 付的 − B 付的）；E_A − E_B 里扣费是 −fee_diff
    residual = delta - (price_diff + funding_diff - fee_diff)
    scale = REWARD_SCALE / equity0 if equity0 > 0.0 else 0.0
    y_bp = scale * delta
    draw_a, draw_b = float(row_a["drawdown_bp"]), float(row_b["drawdown_bp"])
    return RewardRow(
        hour_idx=int(entry["hour_idx"]), time=str(entry["time"]), symbol_idx=int(entry["symbol_idx"]), symbol=str(entry["symbol"]),
        kind=str(entry["kind"]), target_weight=float(entry["target_weight"]), held_weight=float(entry["held_weight"]),
        score=_clean(entry.get("score")), sigma_day=_clean(entry.get("sigma_day")), w_base=_clean(entry.get("w_base")),
        score_rank=None if entry.get("score_rank") is None else int(entry["score_rank"]), n_scores=int(entry.get("n_scores", 0)),
        equity_start=float(equity0), equity_a=ea, equity_b=eb,
        price_diff_bp=scale * price_diff, funding_diff_bp=scale * funding_diff, fee_diff_bp=scale * fee_diff,
        delta_bp=y_bp, reward_y_bp=y_bp, drawdown_a_bp=draw_a, drawdown_b_bp=draw_b,
        reward_yrisk_bp=y_bp - risk_lambda * (draw_a - draw_b),
        liq_value_a_bp=scale * float(row_a["liq_value"]), liq_value_b_bp=scale * float(row_b["liq_value"]),
        reward_y_liq_bp=scale * (float(row_a["liq_value"]) - float(row_b["liq_value"])),
        identity_error_bp=scale * max(float(row_a["identity"]), float(row_b["identity"])),
        decomp_residual_bp=scale * residual, n_fills_a=int(row_a["n_fills"]), n_fills_b=int(row_b["n_fills"]), horizon_hours=int(horizon),
    )


def evaluate_day(
    dense: DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    state0: bt.BacktestState | None, hour: int, horizon: int = HORIZON_HOURS, risk_lambda: float = DEFAULT_RISK_LAMBDA,
    probe_state: bool = True,
) -> tuple[list[RewardRow], bt.BacktestState | None]:
    """一天（24 小时）的双路径奖励：先以 ``state0`` 从 ``hour`` 走满 24 小时得到路径 A（正式策略）与下一决策前的状态，
    再用 ``reward_probe`` 探出这一天的全部可选新腿，逐笔以同一快照重放路径 B（拒绝一笔新腿）。

    返回 ``(rows, next_state)``。``rows`` 顺序与 ``hour_idx``、合约下标一致。``probe_state`` 缺省 True（正式评估时由调用方逐日接力；
    诊断单独调用时可传 False 只算当前一天、不返回下一日状态）。
    """
    window = _window_hours(hour, dense.n_hours, horizon)
    last = window[1]
    window_preds = slice_predictions(preds, *window)
    equity0 = state_equity(state0, rules)
    if equity0 <= 0.0:
        return [], None if not probe_state else _run_window(
            dense, pools, window_preds, rules, cost, hour=hour, last=last, state0=state0
        ).state
    trace: list[dict[str, Any]] = []
    result_a = _run_window(
        dense, pools, window_preds, rules, cost, hour=hour, last=last, state0=state0,
        reward_probe=trace if probe_state else None,
    )
    stats_a = _path_stats(result_a, state0, equity0)
    next_state = result_a.state if probe_state else None
    if not probe_state or not trace:
        return [], next_state
    entry0 = trace[0]
    if int(entry0["hour_idx"]) != int(hour):
        return [], next_state
    rows: list[RewardRow] = []
    for cand in entry0["candidates"]:
        j = int(cand["symbol_idx"])
        result_b = _run_window(
            dense, pools, window_preds, rules, cost, hour=hour, last=last, state0=state0, reject={hour: (j,)},
        )
        stats_b = _path_stats(result_b, state0, equity0)
        entry = {
            "hour_idx": hour, "time": dense.time_of(hour).isoformat(), "symbol_idx": j, "symbol": cand["symbol"], "kind": cand["kind"],
            "target_weight": cand["target_weight"], "held_weight": cand["held_weight"], "score": cand["score"],
            "sigma_day": cand["sigma_day"], "w_base": cand["w_base"], "score_rank": cand["score_rank"], "n_scores": cand["n_scores"],
        }
        rows.append(_row(entry, stats_a, stats_b, equity0=equity0, horizon=last - hour + 1, risk_lambda=risk_lambda))
    return rows, next_state


def reward_frame(rows: Sequence[RewardRow]) -> pl.DataFrame:
    """把奖励行转成 Polars 表（列顺序同 :data:`ROW_KEYS`）。"""
    schema = {key: (pl.Utf8 if key in ("time", "symbol", "kind") else pl.Int64 if key in (
        "hour_idx", "symbol_idx", "score_rank", "n_scores", "n_fills_a", "n_fills_b", "horizon_hours"
    ) else pl.Float64) for key in ROW_KEYS}
    return pl.DataFrame([row.as_dict() for row in rows], schema=schema, orient="row")


def simulate_day(
    dense: DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    state0: bt.BacktestState | None, hour: int, reject_symbol: int | None, horizon: int = HORIZON_HOURS,
) -> dict[str, Any]:
    """单日单笔拒绝的最小接口（P2 与验收诊断用）：``reject_symbol=None`` 走原策略；给出时在 ``hour`` 拒绝该合约的可选新腿。"""
    last = _window_hours(hour, dense.n_hours, horizon)[1]
    window_preds = slice_predictions(preds, hour, last)
    result = _run_window(
        dense, pools, window_preds, rules, cost, hour=hour, last=last, state0=state0,
        reject=None if reject_symbol is None else {hour: (int(reject_symbol),)},
    )
    equity0 = state_equity(state0, rules)
    stats = _path_stats(result, state0, equity0)
    return {**stats, "state": result.state, "fills": result.fills, "identity": stats["identity"]}


# --------------------------------------------------------------------------------------
# 全窗评估：逐日接力重放 + 每个候选的双路径奖励（只读；不重训、不调参）
# --------------------------------------------------------------------------------------
def evaluate_window(
    dense: DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    start: datetime, end: datetime, horizon: int = HORIZON_HOURS, risk_lambda: float = DEFAULT_RISK_LAMBDA,
    compact: bool = True,
) -> dict[str, Any]:
    """在 ``[start, end]`` 上逐决策日（UTC 00）接力重放：每天先走满 24 小时得到路径 A 与下一状态，再对每个候选重放拒绝路径 B。

    ``compact`` 为真时只保留逐日汇总（``days``）与奖励行帧（``rows``，人可读的 dict 列表）；为假时另保留每天的逐笔成交差异（不常用）。
    返回字段：``rows``（每候选一条 24H 奖励）、``days``（逐日：``hour_idx`` / ``equity_start`` / ``equity_end`` / 状态数）、
    ``summary``（行数、均值 / 中位 / 正负比例、分解残差与恒等式最大误差）、``last_state``。
    """
    hour = int(dense.hour_index(start))
    last_hour = int(dense.hour_index(end))
    state: bt.BacktestState | None = None
    rows: list[RewardRow] = []
    days: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    # 从窗口起点起步：先按正式路径把 [start, hour) 预热（通常 hour 就是 start 当下，没有预热）
    while hour <= last_hour:
        equity0 = state_equity(state, rules)
        day_rows, next_state = evaluate_day(
            dense, pools, preds, rules, cost, state0=state, hour=hour, horizon=horizon, risk_lambda=risk_lambda,
        )
        if next_state is None:
            # 权益非正：仍推进回测状态到窗口末
            window_preds = slice_predictions(preds, hour, min(hour + horizon - 1, dense.n_hours - 1))
            next_state = _run_window(
                dense, pools, window_preds, rules, cost, hour=hour, last=min(hour + horizon - 1, dense.n_hours - 1), state0=state,
            ).state
        equity1 = state_equity(next_state, rules) if next_state is not None else equity0
        days.append({
            "hour_idx": hour, "time": dense.time_of(hour).isoformat(), "equity_start": equity0, "equity_end": equity1,
            "n_candidates": len(day_rows),
        })
        if not compact:
            details.append({
                "hour_idx": hour, "candidates": [row.as_dict() for row in day_rows],
            })
        rows.extend(day_rows)
        state = next_state
        hour += horizon
    values = np.asarray([row.reward_y_bp for row in rows], dtype=float)
    summary = {
        "n_rows": len(rows), "n_days": len(days),
        "mean_y_bp": float(values.mean()) if values.size else None,
        "median_y_bp": float(np.median(values)) if values.size else None,
        "std_y_bp": float(values.std(ddof=1)) if values.size > 1 else None,
        "share_positive": float((values > 0.0).mean()) if values.size else None,
        "share_negative": float((values < 0.0).mean()) if values.size else None,
        "sum_y_bp": float(values.sum()) if values.size else 0.0,
        "max_abs_identity_error_bp": max((abs(row.identity_error_bp) for row in rows), default=0.0),
        "max_abs_decomp_residual_bp": max((abs(row.decomp_residual_bp) for row in rows), default=0.0),
        "horizon_hours": int(horizon),
        "risk_lambda": float(risk_lambda),
    }
    out: dict[str, Any] = {"rows": [row.as_dict() for row in rows], "days": days, "summary": summary, "last_state": state}
    if not compact:
        out["details"] = details
    return out


def check_identity(rows: Sequence[Mapping[str, Any]], tol: float = REWARD_TOL) -> dict[str, Any]:
    """核对奖励行的恒等式与分解残差（验收 / 回归用）：``reward_y_bp == delta_bp == 10,000 × (E_A − E_B) / E₀`` 且
    ``delta_bp == price_diff_bp + funding_diff_bp − fee_diff_bp``。"""
    direct = max((abs(float(row["reward_y_bp"]) - REWARD_SCALE * (float(row["equity_a"]) - float(row["equity_b"])) / float(row["equity_start"]))
                  for row in rows if float(row["equity_start"]) > 0.0), default=0.0)
    ident = max((abs(float(row["identity_error_bp"])) for row in rows), default=0.0)
    residual = max((abs(float(row["decomp_residual_bp"])) for row in rows), default=0.0)
    worst = max(direct, ident, residual)
    return {"passed": worst <= tol, "max_direct_error_bp": direct, "max_identity_error_bp": ident, "max_decomp_residual_bp": residual, "tol_bp": tol}
