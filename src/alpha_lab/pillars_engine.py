"""【Alpha Lab · 阶段 31A Track 2 · 统一回测底座】5 年开发窗逐小时账本、真实资金费、5 档成本（4 档 Taker + 1H 触价回退 Maker）、
缺线 24H 强平、账务恒等式误差 ``≤ 1e-13`` 与 6 相位敏感性。

账本口径与既有纯规则子包同一口径（分支隔离不允许导入，这里独立实现）：
* 逐小时事件顺序：1. 月初刷新币池（由策略持有）→ 2. 决策点（策略给出的目标权重）→ 3. 开盘成交（缺线顺延到之后第一根有效 1H ``open``，
  仍按原决策目标名义；Maker 档 1H 触价回退）→ 4. 资金费结算（结算小时结束时仍持仓：``funding_pnl = −qty × close_t × funding_rate_t``）→
  5. 盯市与缺线保护（连续 ``STALE_HOURS = 24`` 小时缺线按最后有效 ``close`` 强平并计 Taker 费用）→ 6. 记一行账本；
* 初始权益 1.0；目标名义 = 目标权重 × 决策时点权益；成交价 = 该小时 ``open``（Maker 档按触价回退）；成交名义 = 数量变动 × 成交价，
  计单边费用；平均成本法（同向加仓加权、减仓只了结减仓部分、反手全了结再以成交价重建）；
* 5 档成本：四档 Taker ``0.05% / 0.08% / 0.10% / 0.15%``（基准 0.08%）+ ``maker`` 档（1H 触价回退：买入 ``low < open`` 严格击穿
  按 ``open`` + 0.03% 成交，否则按该小时 ``close`` + 0.08% Taker 回退；卖出 ``high > open`` 同理；缺线强平一律 Taker）；
* 恒等式 ``E_end − E0 = Σ price_pnl + Σ funding_pnl − Σ fees + unrealized_end``，每条账本误差 ``≤ 1e-13``（超出即报错）。

只导入标准库、``numpy``、``polars`` 与本包自身；面板只读 ``--outputs-root`` 下的 5 年开发面板并断言 ``max(timestamp) < 2026-06-01``。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from . import attribution as at

HOUR = timedelta(hours=1)
MAKER = "maker"
BASE_TAG = "0.0800%"
STRESS_TAG = "0.1500%"
LEVEL_TAGS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", MAKER)
IDENTITY_TOL = 1e-13
STALE_HOURS = 24
MAKER_TOUCH_ONE_WAY = 0.0003
MAKER_FALLBACK_TAKER = 0.0008
TAKER_TIERS: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
PHASES: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
SEGMENTS: tuple[tuple[str, date, date], ...] = (
    ("early_era", date(2021, 3, 1), date(2023, 11, 30)),
    ("recent_era", date(2023, 12, 1), date(2026, 5, 31)),
)
WINDOW_START = datetime(2021, 3, 1, tzinfo=UTC)
WINDOW_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
N_DEV_DAYS = 1918
PANEL_REL = "p25_dev_carry_5y_panels/panel"
PANEL_START = datetime(2020, 7, 1, tzinfo=UTC)
PRICE_EPS = 1e-12


@dataclass(frozen=True)
class CostSpec:
    fee_one_way: float
    taker_one_way: float
    tag: str = ""


def cost_levels() -> dict[str, CostSpec]:
    """四档 Taker（含基准）+ Maker 专项档。"""
    levels = {f"{cost:.4%}": CostSpec(cost, cost) for cost in sorted(TAKER_TIERS)}
    levels[MAKER] = CostSpec(MAKER_TOUCH_ONE_WAY, MAKER_FALLBACK_TAKER, MAKER)
    return levels


def assert_dev_sealed_panel(frame: pl.DataFrame, name: str) -> None:
    at.assert_dev_sealed(frame, name)


def read_5y_dense(outputs_root: str | Path, *, name: str = PANEL_REL) -> at.DenseData:
    """读 5 年（2020-07-01 ~ 2026-05-31 23:00 UTC）永续面板 → :class:`attribution.DenseData`；断言封存边界。"""
    root = Path(outputs_root)
    folder = root / PANEL_REL if not (root / "year=2020").is_dir() else root
    if not folder.is_dir():
        raise FileNotFoundError(f"未找到 5 年面板目录：{folder.as_posix()}")
    dense = at.read_dense(folder, PANEL_START, WINDOW_END, name=name)
    if dense.end - HOUR != WINDOW_END:
        raise ValueError(f"5 年面板右端应为 {WINDOW_END.isoformat()}，得到 {(dense.end - HOUR).isoformat()}")
    return dense


def read_market_grid(outputs_root: str | Path, dense: at.DenseData, *, rel: str, column: str, name: str) -> np.ndarray:
    """读 Batch 2 / Batch 3 市场级 1H Parquet 的一列 → 与 ``dense`` 同小时轴的一维数组（缺失 NaN）；断言封存边界。"""
    path = Path(outputs_root) / rel
    frame = pl.read_parquet(path, columns=["timestamp", column])
    assert_dev_sealed_panel(frame, name)
    start_ms = int(dense.start.timestamp() * 1000)
    epoch = frame["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    offset = epoch - start_ms
    if epoch.size and bool((offset % 3_600_000 != 0).any()):
        raise ValueError(f"{name}.timestamp 必须是 1H UTC 整点")
    out = np.full(dense.n_hours, np.nan)
    order = np.argsort(epoch, kind="stable")
    epoch, values = epoch[order], frame[column].to_numpy().astype(np.float64)[order]
    offset = epoch - start_ms
    inside = (offset >= 0) & (offset < dense.n_hours * 3_600_000)
    out[offset[inside] // 3_600_000] = values[inside]
    return out


def read_premium_grid(outputs_root: str | Path, dense: at.DenseData) -> np.ndarray:
    """读 ``p13a_dev_panels/aux_panel`` 的 ``premium_close`` → 与 5 年 ``dense`` 同轴同符号序的 ``[S, T]`` 数组（窗口外为 NaN）；断言封存边界。"""
    folder = Path(outputs_root) / "p13a_dev_panels" / "aux_panel"
    files = sorted(folder.glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到扩展面板分区：{folder.as_posix()}/year=*/month=*/*.parquet")
    lf = pl.scan_parquet([f.as_posix() for f in files])
    stamps = lf.select(["timestamp"]).collect()
    assert_dev_sealed_panel(stamps, "aux_panel")
    del stamps
    frame = lf.filter((pl.col("timestamp") >= dense.start) & (pl.col("timestamp") <= dense.end - HOUR)).select(["symbol", "timestamp", "premium_close"]).collect()
    assert_dev_sealed_panel(frame, "aux_panel")
    index = {s: k for k, s in enumerate(dense.symbols)}
    frame = frame.filter(pl.col("symbol").is_in(list(dense.symbols)))
    shape = (dense.n_symbols, dense.n_hours)
    out = np.full(shape, np.nan)
    if frame.height:
        j = frame.select(pl.col("symbol").replace_strict(index, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
        h = frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
        values = frame["premium_close"].to_numpy().astype(np.float64)
        ok = (j >= 0) & (j < dense.n_symbols) & (h >= 0) & (h < dense.n_hours)
        out[j[ok], h[ok]] = np.where(np.isfinite(values[ok]), values[ok], np.nan)
    return out


@dataclass
class _Pos:
    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0
    w_target: float = 0.0
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0


@dataclass(frozen=True)
class _Order:
    target_notional: float
    weight: float
    kind: str


@dataclass
class BacktestResult:
    start: datetime
    end: datetime
    cost: CostSpec
    ledger: pl.DataFrame
    fills: pl.DataFrame
    equity: np.ndarray
    timestamps: pl.Series
    counts: dict[str, int]
    pnl: dict[str, float]
    identity_error: float
    max_target_leverage: float
    max_mtm_leverage: float
    phase: int
    n_days: int
    daily_dates: list[str]
    daily_returns: np.ndarray
    daily_equity: np.ndarray
    fill_rows: list[tuple] = field(default_factory=list)


LEDGER_COLUMNS: tuple[str, ...] = (
    "timestamp", "equity", "cash", "unrealized", "gross", "net", "n_long", "n_short", "price_pnl", "funding_pnl", "fees", "traded",
)
FILL_COLUMNS: tuple[str, ...] = ("time", "symbol", "kind", "price", "qty_delta", "notional", "fee_rate", "fee", "weight", "priced_by")
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_deferred", "n_stale_closes", "n_maker_fills", "n_taker_fallback",
)


def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到 ``target``；更新数量与平均成本，返回了结的已实现价格损益。"""
    old, new = pos.qty, target
    realized = 0.0
    if old == 0.0 or (old * new > 0.0 and abs(new) >= abs(old)):
        pos.avg_cost = price if old == 0.0 else (pos.avg_cost * old + price * (new - old)) / new
    elif old * new > 0.0:
        realized = (price - pos.avg_cost) * (old - new)
    else:
        realized = (price - pos.avg_cost) * old
        pos.avg_cost = price
    pos.qty = new
    if pos.qty == 0.0:
        pos.avg_cost = 0.0
    return realized


def _unrealized(positions: Mapping[int, _Pos]) -> float:
    return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in positions.values() if pos.qty != 0.0)


class DecisionContext:
    """决策点交给策略的只读上下文：小时下标、时刻、已闭合日权益（组合波动缩放用）与当前持仓的盯市权重。"""

    def __init__(self, hour_idx: int, now: datetime, day_equity: Sequence[float], weights: Mapping[str, float], equity: float) -> None:
        self.hour_idx = hour_idx
        self.now = now
        self.day_equity = day_equity
        self.weights = dict(weights)
        self.equity = equity


class StrategyBase:
    """策略基类：子类实现 :meth:`is_decision`（某 UTC 小时是否为决策点）与 :meth:`decide`（返回 ``{symbol: 目标权重}``）。"""

    run_id: str = ""
    family: str = ""
    phases: tuple[int, ...] = PHASES
    phase: int = 0  # 当前回放的相位（由 :func:`run_backtest` 在每个相位前设置，供信号按相位取 t−1h 值）

    def is_decision(self, now: datetime, phase: int) -> bool:  # pragma: no cover - 子类覆盖
        raise NotImplementedError

    def decide(self, ctx: DecisionContext) -> dict[str, float]:  # pragma: no cover - 子类覆盖
        raise NotImplementedError

    def reset(self) -> None:
        """每次回放（每个成本档 / 相位）前把策略内部状态清空。"""


def portfolio_vol_scale(day_equity: Sequence[float], target_vol_ann: float, *, lookback: int = 20, min_days: int = 15, lo: float = 0.25, hi: float = 1.0) -> float:
    """组合级因果波动缩放：``clip(target / (σ_port × √365), lo, hi)``；σ_port 用最近 ``lookback`` 个已闭合日收益
    （首日前值取初始权益 1.0）的样本标准差，不足 ``min_days`` 天或退化取 ``1.0``（口径 K31A-15）。"""
    points = np.asarray([1.0, *np.asarray(day_equity, dtype=np.float64)], dtype=np.float64)[-(lookback + 1):]
    if points.size < min_days + 1:
        return 1.0
    rets = points[1:] / points[:-1] - 1.0
    if rets.size < min_days or not np.all(np.isfinite(rets)):
        return 1.0
    std = float(rets.std(ddof=1))
    if not math.isfinite(std) or std <= 1e-12:
        return 1.0
    raw = target_vol_ann / (std * math.sqrt(365.0))
    return float(min(hi, max(lo, raw)))


def run_backtest(dense: at.DenseData, strategy: StrategyBase, cost: CostSpec, *, start: datetime, end: datetime, phase: int = 0) -> BacktestResult:
    """在 ``[start, end]`` 的 1H 整点网格上逐小时回放 ``strategy``。

    ``phase`` 是相位敏感性重放的相位（0 / 4 / 8 / 12 / 16 / 20）：``is_decision`` 与策略信号按 ``strategy.phase`` 取对应时点，
    并整体平移决策时点（非 ``strategy.phases`` 中的相位由 :func:`run_strategy` 记 ``None``，不调用这里）。
    """
    if start < dense.start or end > dense.end - HOUR or start >= end:
        raise ValueError("回放窗口必须落在面板内")
    h0, h1 = dense.hour_index(start), dense.hour_index(end)
    index_of = {s: j for j, s in enumerate(dense.symbols)}
    positions: dict[int, _Pos] = {}
    pending: dict[int, _Order] = {}
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
    cash = 1.0
    max_target = max_mtm = 0.0
    day_equity: list[float] = []
    strategy.reset()
    strategy.phase = int(phase)
    is_maker = cost.tag == MAKER

    def book(pos: _Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float], now: datetime) -> None:
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = _apply_fill(pos, price, target_qty)
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        flows[0] += pnl - fee
        flows[1] += pnl
        flows[2] += fee
        flows[3] += abs(notional)
        fill_rows.append((now, dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))

    for i in range(h0, h1 + 1):
        now = dense.time_of(i)
        flows = [0.0, 0.0, 0.0, 0.0]
        funding_flow = 0.0
        if strategy.is_decision(now, phase):
            equity_dec = cash + _unrealized(positions)
            weights_now = {
                dense.symbols[j]: (pos.qty * pos.last_price / equity_dec if equity_dec > 0.0 and pos.qty != 0.0 and math.isfinite(pos.last_price) else 0.0)
                for j, pos in positions.items()
            }
            ctx = DecisionContext(i, now, day_equity, weights_now, equity_dec)
            targets_any = strategy.decide(ctx) or {}
            targets: dict[int, float] = {}
            for sym, weight in targets_any.items():
                w = float(weight)
                if not math.isfinite(w):
                    raise ValueError(f"策略 {strategy.run_id} 在 {now.isoformat()} 给出非有限权重 {w}")
                if w == 0.0:
                    continue
                j = index_of.get(sym)
                if j is None:
                    raise ValueError(f"策略给出的合约 {sym} 不在稠密面板里")
                targets[j] = w
            universe = set(targets) | {j for j, p in positions.items() if p.qty != 0.0 or j in pending or p.w_target != 0.0}
            for j in sorted(universe):
                w = targets.get(j, 0.0)
                pos = positions.setdefault(j, _Pos())
                if w == 0.0:
                    if pos.w_target == 0.0 and j not in pending:
                        continue
                    if pos.qty == 0.0 and j not in pending:
                        pos.w_target = 0.0
                        continue
                elif pos.w_target == w and j not in pending:
                    continue  # 维持原目标：不发指令
                kind = "open" if pos.qty == 0.0 else ("exit" if w == 0.0 else ("reverse" if pos.w_target * w < 0.0 else "resize"))
                pending[j] = _Order(w * equity_dec, w, kind)
                pos.w_target = w
                counts["n_orders"] += 1
            max_target = max(max_target, math.fsum(abs(v) for v in targets.values()))
            counts["n_decisions"] += 1
        # 2) 开盘成交（缺线顺延；Maker 档 1H 触价回退）
        for j in sorted(pending):
            if not dense.valid[j, i]:
                counts["n_deferred"] += 1
                continue
            order = pending.pop(j)
            open_price = float(dense.open[j, i])
            target_qty = order.target_notional / open_price
            pos = positions[j]
            if abs((target_qty - pos.qty) * open_price) > PRICE_EPS:
                rate, fill_price, priced_by = cost.fee_one_way, open_price, "open"
                if is_maker:
                    low, high = float(dense.low[j, i]), float(dense.high[j, i])
                    touched = low < open_price if target_qty > pos.qty else high > open_price
                    if not touched:
                        rate, fill_price, priced_by = cost.taker_one_way, float(dense.close[j, i]), "close"
                        target_qty = order.target_notional / fill_price
                book(pos, j, order.kind, fill_price, target_qty, rate, priced_by, order.weight, flows, now)
                counts["n_fills"] += 1
                if is_maker:
                    if priced_by == "open":
                        counts["n_maker_fills"] += 1
                    else:
                        counts["n_taker_fallback"] += 1
        # 3) 资金费结算（结算小时结束时仍持仓的合约；结算小时 K 线无效则没有结算）
        for j, pos in positions.items():
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
        # 4) 盯市与缺线保护
        for j, pos in list(positions.items()):
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= STALE_HOURS and (pos.qty != 0.0 or j in pending):
                if pos.qty != 0.0:
                    book(pos, j, "stale_close", pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows, now)
                    counts["n_stale_closes"] += 1
                pending.pop(j, None)
                pos.w_target = 0.0
        cash += flows[0]
        unrealized = _unrealized(positions)
        equity = cash + unrealized
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        net = math.fsum(pos.qty * pos.last_price for pos in positions.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
        rows.append((
            now, equity, cash, unrealized, gross, net,
            sum(1 for p in positions.values() if p.qty > 0.0), sum(1 for p in positions.values() if p.qty < 0.0),
            flows[1], funding_flow, flows[2], flows[3],
        ))
        if now.hour == 23:
            day_equity.append(equity)

    ledger = pl.DataFrame(
        rows,
        schema={
            "timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "cash": pl.Float64, "unrealized": pl.Float64, "gross": pl.Float64,
            "net": pl.Float64, "n_long": pl.Int64, "n_short": pl.Int64, "price_pnl": pl.Float64, "funding_pnl": pl.Float64,
            "fees": pl.Float64, "traded": pl.Float64,
        },
        orient="row",
    )
    fills = pl.DataFrame(
        fill_rows,
        schema={
            "time": pl.Datetime("ms", "UTC"), "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64,
            "notional": pl.Float64, "fee_rate": pl.Float64, "fee": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
        },
        orient="row",
    ) if fill_rows else pl.DataFrame(
        schema={
            "time": pl.Datetime("ms", "UTC"), "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64,
            "notional": pl.Float64, "fee_rate": pl.Float64, "fee": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
        }
    )
    equity_arr = ledger["equity"].to_numpy()
    pnl = {
        "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
        "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": _unrealized(positions),
    }
    pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
    identity_error = abs((float(equity_arr[-1]) - 1.0) - pnl["net"]) if equity_arr.size else 0.0
    if identity_error > IDENTITY_TOL:
        raise AssertionError(f"策略 {strategy.run_id} 的账务恒等式误差 {identity_error:.3e} 超过 {IDENTITY_TOL:.0e}")
    last_by_day: dict[str, float] = {}
    for t, e in zip(ledger["timestamp"].to_list(), equity_arr, strict=True):
        if t.hour == 23:
            last_by_day[t.date().isoformat()] = float(e)
    daily_dates = sorted(last_by_day)
    daily_eq = np.asarray([last_by_day[d] for d in daily_dates], dtype=np.float64)
    daily_ret = daily_eq / np.concatenate(([1.0], daily_eq[:-1])) - 1.0 if daily_eq.size else daily_eq
    return BacktestResult(
        start=start, end=end, cost=cost, ledger=ledger, fills=fills, equity=equity_arr, timestamps=ledger["timestamp"],
        counts=dict(counts), pnl=pnl, identity_error=identity_error, max_target_leverage=max_target, max_mtm_leverage=max_mtm,
        phase=phase, n_days=len(daily_dates), daily_dates=daily_dates, daily_returns=daily_ret, daily_equity=daily_eq,
        fill_rows=fill_rows,
    )


# --------------------------------------------------------------------------------------
# 绩效与评估
# --------------------------------------------------------------------------------------
def segment(dates: list[str], daily: np.ndarray, start: date, end: date) -> dict[str, Any]:
    """一段 ``[start, end]`` 的指标：段内日权益按段初权益重新基化。"""
    picked = [k for k, d in enumerate(dates) if start <= date.fromisoformat(d) <= end]
    if not picked:
        return {"n_days": 0}
    first = picked[0]
    base = 1.0 if first == 0 else float(daily[first - 1])
    rets = daily[picked] / np.concatenate(([base], daily[picked][:-1])) - 1.0
    metrics = mt.performance_metrics(rets, 365.0)
    nav = np.concatenate(([base], daily[picked]))
    return {
        "start": start.isoformat(), "end": end.isoformat(), "n_days": len(picked), "total_return": float(daily[picked[-1]] / base - 1.0),
        **{k: metrics[k] for k in ("ann_return", "ann_vol", "sharpe", "sortino", "calmar", "win_rate")},
        "max_drawdown": mt.max_drawdown(nav),
    }


def evaluate(result: BacktestResult, *, segments: Sequence[tuple[str, date, date]] = SEGMENTS) -> dict[str, Any]:
    """一条账本的绩效、分段、换手、敞口、Maker 触价统计与日收益。"""
    dates, daily = result.daily_dates, result.daily_equity
    returns = result.daily_returns
    metrics = mt.performance_metrics(returns, 365.0)
    n_days = len(dates)
    years = n_days / 365.0 if n_days else float("nan")
    traded = math.fsum(result.ledger["traded"])
    held = (result.ledger["n_long"].to_numpy() + result.ledger["n_short"].to_numpy()) > 0
    counts = dict(result.counts)
    if result.cost.tag == MAKER and result.fills.height:
        fills = result.fills
        maker = fills.filter(pl.col("priced_by") == "open")
        fallback = fills.filter(pl.col("priced_by") == "close")
        total_notional = float(fills["notional"].abs().sum())
        counts["maker_fill_rate_by_count"] = float(maker.height / fills.height)
        counts["maker_fill_rate_by_notional"] = float(maker["notional"].abs().sum() / total_notional) if total_notional else None
        counts["fallback_fill_rate_by_count"] = float(fallback.height / fills.height)
    return {
        "metrics": {
            "n_days": int(n_days), "total_return": float(daily[-1] - 1.0) if n_days else None,
            **{k: metrics[k] for k in ("ann_return", "ann_vol", "sharpe", "sortino", "calmar", "win_rate")},
            "max_drawdown": metrics["max_drawdown"],
            "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([1.0], result.equity))),
        },
        "segments": {name: segment(dates, daily, s, e) for name, s, e in segments},
        "pnl": dict(result.pnl),
        "turnover": {
            "one_way_traded_multiple": traded, "annual_one_way_turnover": traded / years if n_days and years > 0 else None,
            "n_fills": int(result.counts["n_fills"]),
        },
        "exposure": {
            "n_hours": int(result.ledger.height), "hours_held": int(held.sum()), "held_share": float(held.mean()) if held.size else None,
            "mean_gross": float(result.ledger["gross"].mean()) if result.ledger.height else None,
        },
        "counts": counts, "identity_error": result.identity_error,
        "max_target_leverage": result.max_target_leverage, "max_mtm_leverage": result.max_mtm_leverage,
        "daily_dates": list(dates), "daily_returns": returns.tolist(),
    }


def run_strategy(
    dense: at.DenseData, strategy: StrategyBase, *, start: datetime = WINDOW_START, end: datetime = WINDOW_END, phases: Sequence[int] = PHASES,
) -> dict[str, Any]:
    """一场完整回放：5 档成本（相位 0）+ 基准档 6 相位敏感性（非适用相位记 ``None``）。"""
    levels = cost_levels()
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    base_result: BacktestResult | None = None
    for tag, cost in levels.items():
        result = run_backtest(dense, strategy, cost, start=start, end=end, phase=0)
        out["levels"][tag] = evaluate(result)
        if tag == BASE_TAG:
            base_result = result
            out["ledger"], out["fills"] = result.ledger, result.fills
    assert base_result is not None
    for phase in phases:
        if phase not in strategy.phases:
            out["phases"][str(phase)] = None
            continue
        result = run_backtest(dense, strategy, levels[BASE_TAG], start=start, end=end, phase=phase)
        out["phases"][str(phase)] = evaluate(result)
    errs = [float(b["identity_error"]) for b in out["levels"].values()] + [float(b["identity_error"]) for b in out["phases"].values() if b is not None]
    out["identity_error_max"] = max(errs)
    if out["identity_error_max"] > IDENTITY_TOL:
        raise AssertionError(f"账务恒等式误差 {out['identity_error_max']:.3e} 超过 {IDENTITY_TOL:.0e}")
    return out


__all__ = [
    "BASE_TAG", "BacktestResult", "CostSpec", "COUNT_KEYS", "DecisionContext", "FILL_COLUMNS", "IDENTITY_TOL", "LEDGER_COLUMNS", "LEVEL_TAGS", "MAKER",
    "N_DEV_DAYS", "PANEL_REL", "PANEL_START", "PHASES", "SEGMENTS", "STALE_HOURS", "STRESS_TAG", "StrategyBase", "WINDOW_END", "WINDOW_START",
    "assert_dev_sealed_panel", "cost_levels", "evaluate", "portfolio_vol_scale", "read_5y_dense", "read_market_grid", "read_premium_grid", "run_backtest", "run_strategy", "segment",
]
