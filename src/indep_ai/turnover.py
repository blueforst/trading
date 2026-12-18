"""【独立 AI 线 · 阶段十六 Step 1】换手归因引擎（docs/PHASE16_COST_AWARE_SPEC.md 第 2 节；只读诊断）。

回答「手续费花在哪」：把一条基准档账本的每一笔成交拆成腿（平旧腿 / 建新腿），用回测器的只读决策追踪
（:data:`src.indep_ai.backtester.DECISION_TRACE_SCHEMA`）查出每一笔的触发原因，再按动作与触发原因汇总成交名义、手续费与了结的
价格损益。全程只读：不重训、不改任何交易，重放只用来给已落盘的成交明细补上决策时点的来龙去脉。

流程（:func:`attribute_run`）：

1. 读某场运行本地已落盘的组级样本外预测（``outputs/<run_id>/predictions_g*.parquet``），在基准成本档上带决策追踪重放一遍；
2. **先对账再看归因**：重放的权益路径、逐笔成交、费用、换手与已入库汇总及本地成交 / 账本明细逐项核对
   （:func:`reconcile`），任何一项对不上就报错、不做归因；
3. 每笔成交拆腿（:func:`split_legs`）：从数量 ``q0`` 成交到 ``q1``，反手 = 平旧腿 ``|q0| × 价`` + 建新腿 ``|q1| × 价``；同向加仓只有
   建新腿、同向减仓与全平只有平旧腿；手续费按腿的名义分摊，了结的价格损益全部记在平旧腿上。各腿合计逐项等于原成交合计；
4. 触发归因（:func:`classify_legs`）：按成交动作（开仓 / 平仓 / 反手 / 同向调仓 / 退池 / 缺线强平 / 不反手对照的转平仓）与触发原因
   （主动反手、信号平仓、资金费过滤降级的反手、状态机调仓、账户级约束、强制退出；多因素共同触发的单列），把成交挂到它所在
   决策时点的追踪行上（同一合约、不晚于成交时刻的最近一条带指令的决策记录，指令标签必须与成交动作一致）。

不反手对照的配对统计（:func:`compare_control`）在同一模块里：原账本每一条「反手建新腿」对照账本在 24 小时内是否重新开仓，
逐段比较净损益，得到避亏与少赚；持仓段用 :func:`holding_episodes` 切（数量取回测器的精确口径，全平之后精确归零）。
"""
from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import assert_sealed
from ..data.panel_builder import read_panel
from ..judge import metrics as mt
from . import backtester as bt
from .pipeline import PREDICTION_COLUMNS
from .universe import DENSE_COLUMNS, DensePanel, build_dense, monthly_pools

AI_REPORTS = "reports/indep_ai"  # 独立 AI 线运行汇总的入库目录（config_snapshot.yaml / summary.json 在 <它>/<run_id>/ 下）
OUT_DIR = "reports/indep_ai/phase16_cost_aware"  # 归因汇总（随代码入库）的落点
DETAIL_NAME = "turnover_detail.json"  # 诊断脚本写、横向对比只读
CONTROL_NAME = "turnover_control.json"  # 不反手对照的配对统计（诊断脚本的 controls 子命令写）
LEG_CLOSE, LEG_OPEN = "close", "open"
# 触发原因（事前登记的标签；报告与 JSON 用同一套文字）
T_OPEN = "开仓 · 信号越过开仓门槛"
T_EXIT = "平仓 · 信号跌回持仓门槛以内"
T_EXIT_FILTER = "平仓 · 资金费过滤 / 崩盘防线把反手降级为只平旧仓"
T_EXIT_FLIP = "平仓 · 不反手对照（信号反手先平旧仓）"
T_REVERSE_CLOSE = "反手 · 平旧腿（信号翻到另一侧）"
T_REVERSE_OPEN = "反手 · 建新腿（信号翻到另一侧）"
T_EXIT_POOL = "退池平仓（强制）"
T_STALE = "缺线强平（强制）"
T_RESIZE_STATE = "同向调仓 · 状态机：定仓权重变化"
T_RESIZE_DRIFT = "同向调仓 · 状态机：盯市漂移"
T_RESIZE_BOTH = "同向调仓 · 状态机：定仓权重变化 + 盯市漂移（多因素）"
T_RESIZE_OTHER = "同向调仓 · 状态机：与缩放后的仓位比较出了死区（账户级缩放随即抵消）"
T_RESIZE_RESCALE = "同向调仓 · 状态机：与缩放后的仓位比较出了死区（两次决策之间账户级缩放变了）"
T_RESIZE_DRIFT_ONLY = "同向调仓 · 盯市漂移（状态机未要求）"
T_RESIZE_ACCOUNT = "同向调仓 · 账户级约束（{causes}）"
T_RESIZE_MULTI = "同向调仓 · 账户级约束（{causes}）+ 盯市漂移（多因素）"
T_RESIZE_UNKNOWN = "同向调仓 · 未识别"
T_UNMATCHED = "未匹配到决策记录"
T_RISK_REDUCE = "风险减仓 · 订单复核（可成交仓位穿过死区的必要减仓）"  # 阶段十八 P0：成交动作 risk_reduce，只在 order_risk_review 打开时出现
T_REVERSE_CUT = "反手 · 新腿被订单复核压到 0（只平旧腿）"  # 阶段十八 P0：状态机给反手、复核后只发 exit
G_ACTIVE, G_ACCOUNT, G_MULTI, G_FORCED, G_UNKNOWN = "主动交易（信号驱动）", "账户级约束（风控）", "多因素", "强制退出", "未匹配 / 未识别"
ACTIVE_LABELS: tuple[str, ...] = (
    T_OPEN, T_EXIT, T_REVERSE_CLOSE, T_REVERSE_OPEN, T_RESIZE_STATE, T_RESIZE_DRIFT, T_RESIZE_DRIFT_ONLY, T_RESIZE_OTHER,
)
MULTI_LABELS: tuple[str, ...] = (T_RESIZE_BOTH, T_RESIZE_MULTI)
FORCED_LABELS: tuple[str, ...] = (T_EXIT_POOL, T_STALE, T_EXIT_FILTER, T_EXIT_FLIP, T_RISK_REDUCE)
UNKNOWN_LABELS: tuple[str, ...] = (T_UNMATCHED, T_RESIZE_UNKNOWN)
REOPEN_HOURS = 24  # 不反手对照：原账本的反手新腿成交后 24 小时内，对照账本是否重新开仓
TOL = 1e-9  # 对账的绝对容差（初始净值单位）


def load_dense(panel_dir: Path | str, start: datetime, end: datetime, *, sealed_from: datetime | None = None) -> DensePanel:
    """只读开发面板铺稠密数组（与正式运行同一条读取路径；给出 ``sealed_from`` 时断言 ``max(timestamp) < sealed_from``）。"""
    panel = read_panel(panel_dir, start=start, end=end, columns=list(DENSE_COLUMNS))
    if sealed_from is not None:
        assert_sealed(panel, sealed_from, f"面板 {panel_dir}")
    return build_dense(panel, start, end)


def load_group_predictions(path: Path, dense: DensePanel) -> bt.Predictions:
    """一次运行的组级样本外预测（``predictions_g<k>.parquet``）→ 回测器的 :class:`Predictions`。时点或合约不在面板里的行不进入状态机
    （预测或波动非有限的行由 :meth:`Predictions.lookup` 剔除，与正式重放同一规则）。"""
    frame = pl.read_parquet(path, columns=list(PREDICTION_COLUMNS))
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = frame["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    hours = stamps // 3_600_000 - int(dense.start.timestamp()) // 3_600
    symbols = np.array([index_of.get(name, -1) for name in frame["symbol"].to_list()], dtype=np.int64)
    keep = (symbols >= 0) & (hours >= 0) & (hours < dense.n_hours)
    return bt.Predictions(hours[keep], symbols[keep], frame["y_hat"].to_numpy()[keep], frame["sigma_day"].to_numpy()[keep])


def traced_replay(
    dense: DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    start: datetime, end: datetime, aux: Any = None,
) -> bt.BacktestResult:
    """基准成本档上的一次完整重放，带只读决策追踪（``BacktestResult.decision_trace``）。"""
    trace: list[tuple] = []
    result = bt.run_backtest(dense, dict(pools), preds, rules, cost, start=start, end=end, aux=aux, decision_trace=trace)
    assert result.decision_trace is not None
    return result


def read_local_details(run_dir: Path, rep: str) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """一场运行本地已落盘的基准档成交 / 账本明细（CSV）；缺失时如实返回 None。"""
    fills = ledger = None
    path = run_dir / f"fills_base_{rep}.csv"
    if path.exists():
        fills = pl.read_csv(path, try_parse_dates=True).with_columns(pl.col("time").cast(pl.Datetime("ms", "UTC")))
    path = run_dir / f"ledger_base_{rep}.csv"
    if path.exists():
        ledger = pl.read_csv(path, try_parse_dates=True).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    return fills, ledger


def reconcile(
    result: bt.BacktestResult, level: Mapping[str, Any], *, fills: pl.DataFrame | None, ledger: pl.DataFrame | None,
    window: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """先对账再看归因：带追踪的重放 ↔ 已入库汇总的基准档（``level``）↔ 本地成交 / 账本明细，逐项核对。

    返回 ``{"passed", "checks": {名字: {ok, replay, landed, abs_diff}}, "missing": [缺失的本地明细]}``。对账项：损益五项、成交名义、
    逐日收益与期末权益、七个计数、窗口首末；本地明细存在时另核成交逐笔（时刻 / 合约 / 动作 / 价格 / 数量 / 名义 / 费用）与逐小时权益。
    """
    checks: dict[str, Any] = {}
    missing: list[str] = []

    def close(name: str, mine: Any, landed: Any, tol: float = TOL) -> None:
        ok = mine is not None and landed is not None and abs(float(mine) - float(landed)) <= tol
        checks[name] = {
            "ok": bool(ok), "replay": None if mine is None else float(mine), "landed": None if landed is None else float(landed),
            "abs_diff": None if mine is None or landed is None else abs(float(mine) - float(landed)),
        }

    for key in ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net"):
        close(f"pnl.{key}", result.pnl[key], level["pnl"][key])
    close("turnover.one_way_traded_multiple", math.fsum(result.ledger["traded"]), level["turnover"]["one_way_traded_multiple"])
    for key in ("n_decisions", "n_orders", "n_fills", "n_deferred", "n_stale_closes", "n_exit_pool", "n_open_end"):
        close(f"counts.{key}", result.counts[key], level["counts"][key], 0.5)
    dates, daily = bt.daily_equity(result.timestamps, result.equity)
    returns = bt.daily_returns(daily, initial_equity=result.rules.initial_equity)
    landed = np.asarray(level["daily_returns"], dtype=float)
    if landed.size == returns.size:
        checks["daily_returns.n_days"] = {"ok": True, "replay": int(returns.size), "landed": int(landed.size), "abs_diff": 0.0}
        close("daily_returns.max_abs_diff", float(np.max(np.abs(returns - landed))) if returns.size else 0.0, 0.0)
        close("final_equity", float(result.equity[-1]), float(result.rules.initial_equity * np.prod(1.0 + landed)))
    else:
        checks["daily_returns.n_days"] = {"ok": False, "replay": int(returns.size), "landed": int(landed.size), "abs_diff": None}
    if window is not None:
        checks["window.oos_start"] = {
            "ok": str(window["oos_start"])[:16] == result.start.isoformat()[:16], "replay": result.start.isoformat(), "landed": str(window["oos_start"]), "abs_diff": None,
        }
        checks["window.oos_end"] = {
            "ok": str(window["oos_end"])[:16] == result.end.isoformat()[:16], "replay": result.end.isoformat(), "landed": str(window["oos_end"]), "abs_diff": None,
        }
    mine = result.fills.sort(["time", "symbol"])
    if fills is None:
        missing.append(f"fills（{result.counts['n_fills']} 笔成交只有重放）")
    else:
        theirs = fills.select(["time", "symbol", "kind", "price", "qty_delta", "notional", "fee_rate", "fee", "weight", "priced_by"]).sort(["time", "symbol"])
        same_shape = theirs.height == mine.height and theirs.columns == mine.columns
        if not same_shape:
            checks["fills.n_rows"] = {"ok": False, "replay": mine.height, "landed": theirs.height, "abs_diff": None}
        else:
            checks["fills.n_rows"] = {"ok": True, "replay": mine.height, "landed": theirs.height, "abs_diff": 0}
            text_ok = (theirs["symbol"].to_list() == mine["symbol"].to_list() and theirs["kind"].to_list() == mine["kind"].to_list()
                       and theirs["priced_by"].to_list() == mine["priced_by"].to_list()
                       and theirs["time"].cast(pl.Int64).to_list() == mine["time"].cast(pl.Int64).to_list())
            checks["fills.time_symbol_kind"] = {"ok": bool(text_ok), "replay": None, "landed": None, "abs_diff": None}
            worst = 0.0
            for column in ("price", "qty_delta", "notional", "fee_rate", "fee", "weight"):
                a, b = mine[column].to_numpy().astype(float), theirs[column].to_numpy().astype(float)
                worst = max(worst, float(np.max(np.abs(a - b))) if a.size else 0.0)
            checks["fills.max_abs_numeric_diff"] = {"ok": worst <= TOL, "replay": None, "landed": None, "abs_diff": worst}
    if ledger is None:
        missing.append("ledger（逐小时权益只有重放）")
    else:
        theirs = ledger.sort("timestamp")
        if theirs.height != result.ledger.height:
            checks["ledger.n_rows"] = {"ok": False, "replay": result.ledger.height, "landed": theirs.height, "abs_diff": None}
        else:
            same_time = theirs["timestamp"].cast(pl.Int64).to_list() == result.ledger["timestamp"].cast(pl.Int64).to_list()
            diff = float(np.max(np.abs(theirs["equity"].to_numpy() - result.equity))) if theirs.height else 0.0
            checks["ledger.n_rows"] = {"ok": True, "replay": theirs.height, "landed": theirs.height, "abs_diff": 0}
            checks["ledger.time"] = {"ok": bool(same_time), "replay": None, "landed": None, "abs_diff": None}
            checks["ledger.equity.max_abs_diff"] = {"ok": same_time and diff <= TOL, "replay": None, "landed": None, "abs_diff": diff}
    return {"passed": all(item["ok"] for item in checks.values()), "n_checks": len(checks), "checks": checks, "missing": missing}


LEG_SCHEMA: dict[str, pl.DataType] = {  # 拆腿后的成交明细：一笔成交一行或两行（反手）
    "fill_idx": pl.Int64,  # 在原成交明细里的行号
    "time": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "kind": pl.String,  # 原成交动作 open / reverse / exit / exit_flip / exit_pool / resize / stale_close
    "price": pl.Float64,
    "fee_rate": pl.Float64,
    "weight": pl.Float64,  # 该指令的目标权重（缺线强平为 0）
    "leg": pl.String,  # close（平旧腿）/ open（建新腿）
    "leg_notional": pl.Float64,  # 这一腿的成交名义（绝对值）
    "leg_fee": pl.Float64,  # 分摊到这一腿的手续费（按名义比例）
    "leg_realized": pl.Float64,  # 这一腿了结的价格损益（全部记在平旧腿上）
    "direction": pl.Int8,  # 这一腿建出的方向（建新腿：+1 多 / −1 空；平旧腿：被平掉的那个方向）
    "qty_before": pl.Float64,  # 成交前的数量（逐合约按成交顺序累计）
    "qty_after": pl.Float64,
}


def split_legs(fills: pl.DataFrame) -> pl.DataFrame:
    """把一份成交明细拆成腿（:data:`LEG_SCHEMA`）：反手 = 平旧腿 + 建新腿；同向加仓只有建新腿、同向减仓与全平只有平旧腿。
    成交前后的数量取 :func:`src.indep_ai.backtester.fill_quantities`（与回测器同一口径，全平之后精确归零，不按增量累加留下浮点残渣）；
    手续费按腿的名义分摊，了结的价格损益（:func:`src.indep_ai.backtester.fill_realized_pnl` 的平均成本口径）全部记在平旧腿上。
    恒等式（按构造成立）：各腿名义之和 = Σ|成交名义|、各腿费用之和 = Σ费用、各腿了结损益之和 = Σ价格损益。"""
    if fills.height == 0:
        return pl.DataFrame(schema=LEG_SCHEMA)
    before, after = bt.fill_quantities(fills)
    price = fills["price"].to_numpy().astype(float)
    fee, notional = fills["fee"].to_numpy().astype(float), np.abs(fills["notional"].to_numpy().astype(float))
    realized = bt.fill_realized_pnl(fills)
    flip = before * after < 0.0
    close_n = np.minimum(np.where(flip, np.abs(before) * price, np.where(np.abs(after) < np.abs(before), notional, 0.0)), notional)
    open_n = notional - close_n  # 反手的建新腿 = 这笔成交的名义 − 平旧腿（尾差归建新腿，两腿合计逐位等于原成交）
    share = np.divide(close_n, notional, out=np.zeros_like(notional), where=notional > 0.0)
    rows: list[tuple] = []
    times, symbols, kinds, weights, rates = fills["time"].to_list(), fills["symbol"].to_list(), fills["kind"].to_list(), fills["weight"].to_list(), fills["fee_rate"].to_list()
    for k in range(fills.height):
        if close_n[k] > 0.0:
            rows.append((k, times[k], symbols[k], kinds[k], price[k], rates[k], weights[k], LEG_CLOSE, close_n[k], fee[k] * share[k], realized[k],
                         1 if before[k] > 0.0 else -1, before[k], after[k]))
        if open_n[k] > 0.0:
            rows.append((k, times[k], symbols[k], kinds[k], price[k], rates[k], weights[k], LEG_OPEN, open_n[k], fee[k] * (1.0 - share[k]), 0.0,
                         1 if after[k] > 0.0 else -1, before[k], after[k]))
    return pl.DataFrame(rows, schema=LEG_SCHEMA, orient="row")


DECISION_COLUMNS: tuple[str, ...] = (  # 挂到每一腿上的追踪字段
    "decision_hour", "order_label", "label_ok", "raw_kind", "filter_action", "state_weight", "book_weight", "prev_target", "w_base", "prev_w_base",
    "final_weight", "s_vol", "acct_net", "acct_vol", "acct_gross",
)
ACCOUNT_CAUSES: tuple[tuple[str, str], ...] = (("组合波动缩放", "acct_vol"), ("净敞口上限", "acct_net"), ("总杠杆上限", "acct_gross"))
_TRACE_FIELDS = ("raw_kind", "filter_action", "state_weight", "book_weight", "prev_target", "w_base", "final_weight", "s_vol", "acct_net", "acct_vol", "acct_gross")


def attach_decisions(legs: pl.DataFrame, trace: pl.DataFrame, dense: DensePanel) -> pl.DataFrame:
    """把每一腿挂到它所在决策时点的追踪行上：同一合约、不晚于成交时刻的最近一条**带指令**的决策记录（缺线顺延成交的指令可能来自
    更早的决策点；同一合约的新指令总是取代旧指令，所以最近的那一条就是成交的那一条），并核对指令标签与成交动作是否一致
    （``label_ok``）。另带上 ``prev_w_base``：同一合约在这次决策之前最近一次有预测的决策点的定仓权重。缺线强平没有指令，
    不挂决策记录（``decision_hour`` 为 null）；挂不上的其他腿归因时记「未匹配」。"""
    orders = trace.filter(pl.col("order").is_not_null())
    columns = {name: orders[name].to_list() for name in ("hour_idx", "order", *_TRACE_FIELDS)}
    index: dict[str, tuple[list[int], list[int]]] = {}
    for row, (symbol, hour) in enumerate(zip(orders["symbol"].to_list(), columns["hour_idx"], strict=True)):
        hours, rows = index.setdefault(symbol, ([], []))
        hours.append(int(hour))
        rows.append(row)
    sized = trace.filter(pl.col("w_base").is_not_null())
    history: dict[str, tuple[list[int], list[float]]] = {}
    for symbol, hour, base in zip(sized["symbol"].to_list(), sized["hour_idx"].to_list(), sized["w_base"].to_list(), strict=True):
        hours, bases = history.setdefault(symbol, ([], []))
        hours.append(int(hour))
        bases.append(float(base))
    symbols, kinds, times, keys = legs["symbol"].to_list(), legs["kind"].to_list(), legs["time"].to_list(), legs["fill_idx"].to_list()
    picked: dict[int, int | None] = {}
    found: list[int | None] = []
    prior_base: list[float | None] = []
    for k, key in enumerate(keys):
        if key not in picked:
            hours, rows = index.get(symbols[k], ([], []))
            at = bisect.bisect_right(hours, dense.hour_index(times[k])) - 1
            picked[key] = None if at < 0 or kinds[k] == bt.STALE_CLOSE else rows[at]
        at = picked[key]
        found.append(at)
        if at is None:
            prior_base.append(None)
            continue
        hours, bases = history.get(symbols[k], ([], []))
        spot = bisect.bisect_left(hours, int(columns["hour_idx"][at])) - 1
        prior_base.append(None if spot < 0 else bases[spot])

    def column(source: str, dtype: pl.DataType, *, label_ok: bool = False) -> pl.Series:
        values = [None if at is None else (columns["order"][at] == kinds[k] if label_ok else columns[source][at]) for k, at in enumerate(found)]
        return pl.Series(source, values, dtype=dtype)

    return legs.with_columns(
        column("hour_idx", pl.Int64).alias("decision_hour"), column("order", pl.String).alias("order_label"),
        column("label_ok", pl.Boolean, label_ok=True), pl.Series("prev_w_base", prior_base, dtype=pl.Float64),
        column("raw_kind", pl.String), column("filter_action", pl.String), column("state_weight", pl.Float64), column("book_weight", pl.Float64),
        column("prev_target", pl.Float64), column("w_base", pl.Float64), column("final_weight", pl.Float64), column("s_vol", pl.Float64),
        column("acct_net", pl.Boolean), column("acct_vol", pl.Boolean), column("acct_gross", pl.Boolean),
    )


def _cancelled_by_scaling(row: Mapping[str, Any], deadband: float) -> bool:
    """严格口径的「被账户级缩放抵消」：状态机要求调仓，但缩放后的最终目标权重与当前权重之差不超过死区（阶段十七-ENG 的开关
    ``trading.deadband_post_scale`` 抑制的正是这一类）。追踪里缺这两个字段时不算。"""
    final, book = row["final_weight"], row["book_weight"]
    return final is not None and book is not None and abs(float(final) - float(book)) <= deadband


def _resize_label(row: Mapping[str, Any], *, deadband: float, cancelled_by_scaling: bool = False) -> tuple[str, list[str], float | None, float | None, float | None]:
    """一笔同向调仓的 ``(标签, 起作用的账户级约束, 定仓权重变化, 盯市漂移, 状态机调仓差)``。

    * ``account``：追踪里逐合约的精确标记（这个合约的目标权重被净敞口上限 / 组合波动缩放 / 总杠杆上限改写）；
    * ``wbase_change``：这次决策的定仓权重 − 上一次有预测时的定仓权重（同一口径，都是流水线之前的定仓权重）；
    * ``drift``：调仓前的盯市权重 − 上一次决策留下的目标权重（含上次的账户级缩放，即持仓权重的真实漂移）；
    * ``gap``：定仓权重 − 盯市权重（状态机的调仓条件 ``|gap| > 死区``）。
    状态机要求调仓（``raw_kind == resize``）时按 ``wbase_change`` / ``drift`` 是否超过死区分成定仓权重变化 / 盯市漂移 / 两者（多因素）/
    其余（:data:`T_RESIZE_OTHER`：差距来自上一次决策的账户级缩放——状态机拿流水线之前的定仓权重去比缩放后的仓位，账户级约束随即把
    新目标缩回去，只剩一笔很小的成交）；状态机没要求（``hold`` / ``kept``）时，成交只可能来自账户级缩放或盯市漂移出死区。

    ``cancelled_by_scaling``（默认关闭，阶段十七-ENG）：``T_RESIZE_OTHER`` 只给严格口径里「缩放后的最终目标与当前权重之差 ≤ 死区」的成交；
    原启发式会并入、但缩放后确实出了死区的那一部分改记 :data:`T_RESIZE_RESCALE`（归账户级约束组）。关闭时逐标签与阶段十六已入库的
    归因报告相同。"""
    causes = [name for name, flag in ACCOUNT_CAUSES if row[flag]]
    sw, pt, wb, pwb = row["state_weight"], row["prev_target"], row["w_base"], row["prev_w_base"]
    drift = None if sw is None or pt is None else sw - pt
    change = None if wb is None or pwb is None else wb - pwb
    gap = None if wb is None or sw is None else wb - sw

    def big(value: float | None) -> bool:
        return value is not None and abs(value) > deadband

    if row["raw_kind"] == bt.RESIZE:
        if cancelled_by_scaling and _cancelled_by_scaling(row, deadband):
            label = T_RESIZE_OTHER
        elif big(change) and big(drift):
            label = T_RESIZE_BOTH
        elif big(change):
            label = T_RESIZE_STATE
        elif big(drift):
            label = T_RESIZE_DRIFT
        else:
            label = T_RESIZE_RESCALE if cancelled_by_scaling else T_RESIZE_OTHER
    elif causes and big(drift):
        label = T_RESIZE_MULTI.format(causes=" + ".join(causes))
    elif causes:
        label = T_RESIZE_ACCOUNT.format(causes=" + ".join(causes))
    elif big(drift):
        label = T_RESIZE_DRIFT_ONLY
    else:
        label = T_RESIZE_UNKNOWN
    return label, causes, change, drift, gap


def classify_legs(legs: pl.DataFrame, *, deadband: float, cancelled_by_scaling: bool = False) -> pl.DataFrame:
    """触发归因（事前登记的标签）：给每一腿一个 ``trigger``；同向调仓另给 ``account_causes``（起作用的账户级约束）、``wbase_change``、
    ``drift``、``state_gap``（见 :func:`_resize_label`）；其余动作只按成交动作与追踪字段（资金费过滤 / 崩盘防线的降级）定标签。
    ``cancelled_by_scaling`` 默认关闭（阶段十六的原口径）；打开时「被账户级缩放抵消」按严格口径判定。"""
    trigger, causes, change, drift, gap = [], [], [], [], []
    for row in legs.iter_rows(named=True):
        kind, leg = row["kind"], row["leg"]
        if kind == bt.OPEN:
            label, why, a, b, c = T_OPEN, [], None, None, None
        elif kind == bt.RISK_REDUCE:  # 阶段十八 P0：订单复核的必要减仓（强制退出组；手续费在汇总里另列）
            label, why, a, b, c = T_RISK_REDUCE, [], None, None, None
        elif kind == bt.EXIT:
            # 阶段十八 P0：状态机给的是反手、复核把新腿压到 0 之后只发 exit（没有资金费 / 崩盘防线的降级标记）
            label = (
                T_EXIT_FILTER if row["filter_action"] in (bt.DEGRADE_REVERSE, bt.PENDING_EXIT, bt.CRASH_EXIT)
                else T_REVERSE_CUT if row["raw_kind"] == bt.REVERSE else T_EXIT
            )
            why, a, b, c = [], None, None, None
        elif kind == bt.EXIT_FLIP:
            label, why, a, b, c = T_EXIT_FLIP, [], None, None, None
        elif kind == bt.REVERSE:
            label = T_REVERSE_CLOSE if leg == LEG_CLOSE else T_REVERSE_OPEN
            why = [name for name, flag in ACCOUNT_CAUSES if row[flag]]
            a, b, c = None, None, None
        elif kind == bt.EXIT_POOL:
            label, why, a, b, c = T_EXIT_POOL, [], None, None, None
        elif kind == bt.STALE_CLOSE:
            label, why, a, b, c = T_STALE, [], None, None, None
        elif kind == bt.RESIZE and row["decision_hour"] is not None:
            label, why, a, b, c = _resize_label(row, deadband=deadband, cancelled_by_scaling=cancelled_by_scaling)
        elif kind == bt.RESIZE:
            label, why, a, b, c = T_RESIZE_UNKNOWN, [], None, None, None
        else:
            label, why, a, b, c = T_UNMATCHED, [], None, None, None
        trigger.append(label)
        causes.append(" + ".join(why))
        change.append(a)
        drift.append(b)
        gap.append(c)
    return legs.with_columns(
        pl.Series("trigger", trigger, dtype=pl.String), pl.Series("group", [group_of(name) for name in trigger], dtype=pl.String),
        pl.Series("account_causes", causes, dtype=pl.String),
        pl.Series("wbase_change", change, dtype=pl.Float64), pl.Series("drift", drift, dtype=pl.Float64), pl.Series("state_gap", gap, dtype=pl.Float64),
    )


_MULTI_HEAD, _MULTI_TAIL = T_RESIZE_MULTI.split("{causes}")


def is_multi(label: str) -> bool:
    """多因素标签：状态机的「定仓权重变化 + 盯市漂移」，或填入约束名之后的「账户级约束 + 盯市漂移」。"""
    return label == T_RESIZE_BOTH or (label.startswith(_MULTI_HEAD) and label.endswith(_MULTI_TAIL))


def group_of(label: str) -> str:
    """触发原因 → 五组：主动交易（信号驱动）/ 账户级约束（风控）/ 多因素 / 强制退出 / 未匹配。"""
    if label in ACTIVE_LABELS:
        return G_ACTIVE
    if is_multi(label):
        return G_MULTI
    if label in FORCED_LABELS:
        return G_FORCED
    if label in UNKNOWN_LABELS:
        return G_UNKNOWN
    return G_ACCOUNT


def _bucket(frame: pl.DataFrame) -> dict[str, Any]:
    notional, fee, realized = (float(frame[column].sum()) for column in ("leg_notional", "leg_fee", "leg_realized"))
    per_fill = frame.group_by("fill_idx").agg(pl.col("leg_notional").sum())["leg_notional"] if frame.height else pl.Series("leg_notional", [], dtype=pl.Float64)
    return {
        "n_fills": int(frame["fill_idx"].n_unique()), "n_legs": int(frame.height), "notional": notional, "fees": fee, "realized": realized,
        "median_notional_per_fill": float(per_fill.median()) if per_fill.len() else 0.0,
    }


def aggregate(legs: pl.DataFrame, fills: pl.DataFrame, *, deadband: float) -> dict[str, Any]:
    """按成交动作、触发原因与五组汇总成交名义 / 手续费 / 了结的价格损益及其占比，并核对拆腿恒等式（各腿合计 = 原成交合计）。
    ``account_causes`` 另给同向调仓里每一种账户级约束单独起作用的笔数与费用（一笔可以同时被多种约束改写）。"""
    total = _bucket(legs)
    labels = sorted(legs["trigger"].unique().to_list())
    rank = {G_ACTIVE: 0, G_ACCOUNT: 1, G_MULTI: 2, G_FORCED: 3, G_UNKNOWN: 4}
    order = sorted(labels, key=lambda name: (rank[group_of(name)], name))  # 五组的固定顺序，组内按标签名
    by_trigger = {name: _bucket(legs.filter(pl.col("trigger") == name)) for name in order}
    kinds = [
        name for name in (bt.OPEN, bt.REVERSE, bt.RESIZE, bt.EXIT, bt.EXIT_FLIP, bt.EXIT_POOL, bt.STALE_CLOSE, bt.RISK_REDUCE)
        if name in set(legs["kind"].to_list())
    ]
    by_kind = {name: _bucket(legs.filter(pl.col("kind") == name)) for name in kinds}
    by_group = {name: _bucket(legs.filter(pl.col("group") == name)) for name in (G_ACTIVE, G_ACCOUNT, G_MULTI, G_FORCED, G_UNKNOWN) if name in set(legs["group"].to_list())}
    if abs(math.fsum(item["fees"] for item in by_trigger.values()) - total["fees"]) > 1e-12 * max(1.0, total["fees"]):
        raise RuntimeError("触发原因汇总的手续费之和与成交明细对不上：有标签没进汇总表")
    for table in (by_trigger, by_kind, by_group):
        for item in table.values():
            item["share_notional"] = item["notional"] / total["notional"] if total["notional"] else 0.0
            item["share_fees"] = item["fees"] / total["fees"] if total["fees"] else 0.0
    resizes = legs.filter(pl.col("kind") == bt.RESIZE)
    scaled = pl.col("acct_net") | pl.col("acct_vol") | pl.col("acct_gross")
    account: dict[str, Any] = {}
    for name, flag in ACCOUNT_CAUSES:
        hit = resizes.filter(pl.col(flag))
        account[name] = {"n_fills": int(hit["fill_idx"].n_unique()), "fees": float(hit["leg_fee"].sum())}
    state_scaled = resizes.filter(pl.col("raw_kind") == bt.RESIZE).filter(scaled)
    account["state_machine_with_account_scaling"] = {"n_fills": int(state_scaled["fill_idx"].n_unique()), "fees": float(state_scaled["leg_fee"].sum())}
    return {
        "n_fills": int(fills.height), "notional": float(np.abs(fills["notional"].to_numpy()).sum()), "fees": float(fills["fee"].to_numpy().sum()),
        "realized": float(bt.fill_realized_pnl(fills).sum()), "n_legs": int(legs.height), "by_kind": by_kind, "by_trigger": by_trigger, "by_group": by_group,
        "account_causes": account,
        "n_label_mismatch": int(legs.filter(pl.col("label_ok").fill_null(True).not_()).height),
        "n_unmatched": int(legs.filter(pl.col("trigger").is_in(list(UNKNOWN_LABELS)))["fill_idx"].n_unique()),
        "identity": {
            "notional": abs(total["notional"] - float(np.abs(fills["notional"].to_numpy()).sum())),
            "fees": abs(total["fees"] - float(fills["fee"].to_numpy().sum())), "realized": abs(total["realized"] - float(bt.fill_realized_pnl(fills).sum())),
        },
    }


EPISODE_SCHEMA: dict[str, pl.DataType] = {  # holding_episodes：一段持仓（从开仓或反手建新腿起，到回到空仓或再次反手止）
    "symbol": pl.String,
    "direction": pl.Int8,  # +1 多头段 / −1 空头段
    "entry_kind": pl.String,  # 建立这一段的成交动作 open / reverse
    "entry_time": pl.Datetime("ms", "UTC"),
    "exit_time": pl.Datetime("ms", "UTC"),  # 回到空仓或反手的成交时刻；期末仍持仓为 null
    "holding_hours": pl.Float64,
    "price_pnl": pl.Float64,  # 段内了结的价格损益（平均成本口径）
    "funding": pl.Float64,  # 段内结算的资金费（建仓当小时付、开盘平仓的小时不付）
    "fees": pl.Float64,  # 建新腿与段内各笔成交的手续费（反手那笔按平旧 / 建新腿的名义分摊）
    "unrealized_end": pl.Float64,  # 期末仍持仓的浮动（数量 ×（最后有效收盘价 − 平均成本）），否则 0
    "net_pnl": pl.Float64,  # price_pnl + funding − fees + unrealized_end
    "n_resizes": pl.Int64,  # 段内同向调仓的成交笔数
}


def holding_episodes(dense: DensePanel, fills: pl.DataFrame) -> pl.DataFrame:
    """把一份成交明细按合约切成持仓段（:data:`EPISODE_SCHEMA`）：数量取 :func:`src.indep_ai.backtester.fill_quantities` 的精确口径
    （全平之后精确归零——按增量累加会在反手之后再平仓时留下浮点残渣，把下一段开仓并进上一段），平均成本与资金费沿用回测器的算式
    （:func:`src.indep_ai.backtester._apply_fill` / ``_settled_funding``）。各段 ``net_pnl`` 之和 = 账本的 ``net``（价格损益 + 资金费 −
    手续费 + 期末浮动）。阶段十六的不反手对照配对用，只读。"""
    if fills.height == 0:
        return pl.DataFrame(schema=EPISODE_SCHEMA)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    before, after = bt.fill_quantities(fills)
    realized = bt.fill_realized_pnl(fills)
    rows: list[tuple] = []
    live: dict[str, dict[str, Any]] = {}  # 合约 → 未了结的一段

    def episode(name: str, direction: int, kind: str, hour: int, fee: float) -> dict[str, Any]:
        timeline: list[tuple[int, float]] = []
        return {
            "symbol": name, "direction": direction, "entry_kind": kind, "entry_hour": hour, "pos": bt._Pos(), "price_pnl": 0.0, "fees": fee,
            "n_resizes": 0, "timeline": timeline,
        }

    def settle(seg: dict[str, Any], stop: int, floating: float | None) -> None:
        """了结一段：``floating`` 为 None 表示已回到空仓，否则是期末仍持仓的浮动盈亏（可以为 0）。"""
        j, edges = index_of[seg["symbol"]], (*seg["timeline"], (stop, 0.0))
        funding = math.fsum(bt._settled_funding(dense, j, first, following, qty) for (first, qty), (following, _) in zip(edges[:-1], edges[1:], strict=True))
        unrealized = floating or 0.0
        open_end = floating is not None
        rows.append((
            seg["symbol"], seg["direction"], seg["entry_kind"], dense.time_of(seg["entry_hour"]), None if open_end else dense.time_of(stop), float(stop - seg["entry_hour"]),
            seg["price_pnl"], funding, seg["fees"], unrealized, seg["price_pnl"] + funding - seg["fees"] + unrealized, seg["n_resizes"],
        ))

    for k, row in enumerate(fills.iter_rows(named=True)):
        name, kind, price, rate = row["symbol"], row["kind"], float(row["price"]), float(row["fee_rate"])
        hour, b, a = dense.hour_index(row["time"]), before[k], after[k]
        seg = live.get(name)
        if b == 0.0 and a != 0.0:  # 空仓开仓（open；不反手对照下不会有别的动作从空仓建仓）
            if kind != bt.OPEN:
                raise ValueError(f"成交明细第 {k} 行从空仓建仓却不是 open（{kind}）")
            seg = episode(name, 1 if a > 0.0 else -1, kind, hour, abs(a) * price * rate)
        elif seg is not None and b * a < 0.0:  # 反手：这一笔了结旧段（平旧腿）、建立新段（建新腿），两条腿各付各的手续费
            closing = abs(b) * price
            seg["price_pnl"] += realized[k]
            seg["fees"] += closing * rate
            settle(seg, hour, None)
            seg = episode(name, 1 if a > 0.0 else -1, bt.REVERSE, hour, abs(a) * price * rate)
        elif seg is not None:  # 同向调仓（加仓 / 减仓）或全平
            seg["price_pnl"] += realized[k]
            seg["fees"] += float(row["fee"])
            seg["n_resizes"] += int(a != 0.0)
            if a == 0.0:
                settle(seg, hour, None)
                seg = None
        else:
            raise ValueError(f"成交明细第 {k} 行（{name} {kind}）改动了一个不存在的持仓")
        if seg is None:
            live.pop(name, None)
            continue
        bt._apply_fill(seg["pos"], price, a)
        seg["timeline"].append((hour, a))
        live[name] = seg
    for name in sorted(live):  # 期末仍持仓：按最后有效收盘价挂在账上
        seg = live[name]
        last = int(np.flatnonzero(dense.valid[index_of[name]])[-1])
        last_price = float(dense.close[index_of[name], last])
        settle(seg, dense.n_hours, seg["pos"].qty * (last_price - seg["pos"].avg_cost))
    return pl.DataFrame(rows, schema=EPISODE_SCHEMA, orient="row")


def compare_control(dense: DensePanel, original: bt.BacktestResult, control: bt.BacktestResult) -> dict[str, Any]:
    """不反手对照的配对统计（同一份预测、同一条规则，只把反手改成先平旧仓、下一次决策再判断）。

    * 两条账本各自的合计与差（对照 − 原账本）：手续费、税前盈亏（价格损益 + 资金费）、净盈亏、成交名义、成交笔数、日线最大回撤；
    * 逐段配对：原账本每一段由「反手建新腿」开始的持仓段，对照账本在成交后 :data:`REOPEN_HOURS` 小时内（含）是否在同一合约上重新
      开仓——找到就比较两段的净损益（对照 − 原账本，初始净值单位；段内价格损益 + 资金费 − 手续费 + 期末浮动），找不到按对照没有这一段计
      （差 = −原段净损益）。避亏 = Σ max(差, 0)，少赚 = Σ max(−差, 0)。
    它只衡量「反手的那条新腿 vs 延后到下一次决策再开」的差别，不是两条账本的总差异（总差异取两条账本的汇总）。"""
    orig_eps, ctrl_eps = holding_episodes(dense, original.fills), holding_episodes(dense, control.fills)
    legs_orig = orig_eps.filter(pl.col("entry_kind") == bt.REVERSE).sort("entry_time")
    reopened: dict[str, list[tuple[datetime, float]]] = {}
    for symbol, stamp, net in zip(ctrl_eps["symbol"].to_list(), ctrl_eps["entry_time"].to_list(), ctrl_eps["net_pnl"].to_list(), strict=True):
        reopened.setdefault(symbol, []).append((stamp, float(net)))
    n_reopened = n_long = 0
    avoided = missed = orig_net = ctrl_net = 0.0
    diffs: list[float] = []
    for symbol, stamp, direction, net in zip(
        legs_orig["symbol"].to_list(), legs_orig["entry_time"].to_list(), legs_orig["direction"].to_list(), legs_orig["net_pnl"].to_list(), strict=True
    ):
        match = [value for entry, value in reopened.get(symbol, []) if stamp < entry <= stamp + timedelta(hours=REOPEN_HOURS)]
        mine = float(match[0]) if match else 0.0
        diff = mine - float(net)
        diffs.append(diff)
        n_reopened += bool(match)
        n_long += int(direction > 0)
        avoided, missed, orig_net, ctrl_net = avoided + max(diff, 0.0), missed + max(-diff, 0.0), orig_net + float(net), ctrl_net + mine

    def totals(result: bt.BacktestResult) -> dict[str, Any]:
        dates, daily = bt.daily_equity(result.timestamps, result.equity)
        returns = bt.daily_returns(daily, initial_equity=result.rules.initial_equity)
        counts = result.fills["kind"].value_counts()
        hourly = np.concatenate(([result.rules.initial_equity], np.asarray(result.equity, dtype=float)))
        return {
            "n_fills": int(result.fills.height), "notional": float(np.abs(result.fills["notional"].to_numpy()).sum()),
            "fees": float(result.pnl["sum_fees"]), "pre_fee_pnl": float(result.pnl["sum_price_pnl"] + result.pnl["sum_funding"]),
            "price_pnl": float(result.pnl["sum_price_pnl"]), "funding": float(result.pnl["sum_funding"]), "net_pnl": float(result.pnl["net"]),
            "max_drawdown_daily": float(mt.performance_metrics(returns, result.rules.periods_per_year)["max_drawdown"]) if returns.size else 0.0,
            "max_drawdown_hourly": float(mt.max_drawdown(hourly)), "total_return": float(result.equity[-1] / result.rules.initial_equity - 1.0),
            "sharpe": float(mt.performance_metrics(returns, result.rules.periods_per_year)["sharpe"]) if returns.size else 0.0,
            "n_open_end": int(result.counts["n_open_end"]),
            "by_kind": dict(zip(counts["kind"].to_list(), counts["count"].to_list(), strict=True)),
        }

    before, after = totals(original), totals(control)
    keys = ("n_fills", "notional", "fees", "pre_fee_pnl", "price_pnl", "funding", "net_pnl", "max_drawdown_daily", "max_drawdown_hourly", "total_return", "sharpe")
    return {
        "original": before, "control": after,
        "delta_control_minus_original": {key: after[key] - before[key] for key in keys},
        "reopen_hours": REOPEN_HOURS, "n_reversal_legs": int(legs_orig.height), "n_reopened_within": int(n_reopened), "n_reversal_long": int(n_long),
        "orig_legs_net": orig_net, "ctrl_matched_net": ctrl_net, "avoided": avoided, "missed": missed,
    }


def replay_legs(root: Path, run_id: str, *, dense: DensePanel) -> dict[str, Any]:
    """一场运行三个集成组的带追踪重放与逐腿明细：读配置快照与入库汇总 → 组级预测带追踪重放 → 对账 → 拆腿挂决策（未分类）。
    任何一组对账不过直接报错（不看绩效、不下结论）。返回 ``{"legs": 逐组逐腿明细, "results": 逐组带追踪的重放结果, "params", "summary",
    "reconciliation": 逐组对账结果}``；:func:`attribute_run` 在其上做触发归因，阶段十七-ENG 的验证报告在同一份明细上另做精确分类
    （不重复重放）。"""
    import json

    import yaml

    from . import pipeline as ai

    folder = Path(root) / AI_REPORTS / run_id
    snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    params = ai.load_params(snapshot)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    local = Path(params.output_dir) / run_id
    folds = ai.build_folds(params.folds)
    pools = monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    base = params.cost.base_tag
    legs: dict[str, pl.DataFrame] = {}
    results: dict[str, bt.BacktestResult] = {}
    checks: dict[str, dict[str, Any]] = {}
    for rep in params.repetitions:
        preds = load_group_predictions(local / f"predictions_{rep}.parquet", dense)
        result = traced_replay(dense, pools, preds, params.rules, params.cost.levels[base], start=folds[0].test_start, end=folds[-1].test_end)
        results[rep] = result
        fills_csv, ledger_csv = read_local_details(local, rep)
        reconciliation = reconcile(result, summary["runs"][rep]["levels"][base], fills=fills_csv, ledger=ledger_csv, window=summary["window"])
        if not reconciliation["passed"]:
            failed = [name for name, item in reconciliation["checks"].items() if not item["ok"]]
            raise ValueError(f"{run_id} 的集成组 {rep} 重放与入库汇总对不上（{failed}），不做归因")
        legs[rep] = attach_decisions(split_legs(result.fills), result.decision_trace, dense)
        checks[rep] = reconciliation
    return {"legs": legs, "results": results, "params": params, "summary": summary, "reconciliation": checks}


def attribute_run(root: Path, run_id: str, *, dense: DensePanel, out_dir: Path | None = None) -> tuple[dict[str, Any], dict[str, bt.BacktestResult]]:
    """一场运行三个集成组的换手归因：:func:`replay_legs` 之后按阶段十六的原口径给每一腿定触发原因并汇总。
    ``out_dir`` 给出时把逐腿明细（含追踪字段）写成 ``legs_<组>.parquet``（本地明细，不入库）。返回 ``(归因汇总, {组: 带追踪的重放结果})``，
    重放结果留给不反手对照的配对统计。"""
    replayed = replay_legs(root, run_id, dense=dense)
    params, summary = replayed["params"], replayed["summary"]
    out: dict[str, Any] = {"run_id": run_id, "model": summary["model"]["kind"], "config_line": params.config_line(), "groups": {}}
    for rep in params.repetitions:
        legs = classify_legs(replayed["legs"][rep], deadband=params.rules.rebalance_deadband)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            legs.write_parquet(out_dir / f"legs_{rep}.parquet")
        out["groups"][rep] = {"reconciliation": replayed["reconciliation"][rep], **aggregate(legs, replayed["results"][rep].fills, deadband=params.rules.rebalance_deadband)}
    return out, replayed["results"]


__all__ = [
    "ACCOUNT_CAUSES", "ACTIVE_LABELS", "AI_REPORTS", "CONTROL_NAME", "DECISION_COLUMNS", "DETAIL_NAME", "EPISODE_SCHEMA", "FORCED_LABELS", "G_ACCOUNT", "G_ACTIVE",
    "G_FORCED", "G_MULTI", "G_UNKNOWN", "LEG_SCHEMA", "MULTI_LABELS", "OUT_DIR", "REOPEN_HOURS", "T_EXIT", "T_EXIT_FILTER", "T_EXIT_FLIP", "T_EXIT_POOL", "T_OPEN",
    "T_REVERSE_CLOSE", "T_REVERSE_CUT", "T_REVERSE_OPEN", "T_RISK_REDUCE", "T_RESIZE_ACCOUNT", "T_RESIZE_BOTH", "T_RESIZE_DRIFT", "T_RESIZE_DRIFT_ONLY", "T_RESIZE_OTHER", "T_RESIZE_RESCALE", "T_RESIZE_STATE",
    "T_RESIZE_MULTI", "T_RESIZE_UNKNOWN", "T_STALE", "T_UNMATCHED", "UNKNOWN_LABELS", "aggregate", "attach_decisions", "attribute_run", "classify_legs",
    "compare_control", "group_of", "holding_episodes", "is_multi", "load_dense", "load_group_predictions", "read_local_details", "reconcile", "replay_legs", "split_legs",
    "traced_replay",
]
