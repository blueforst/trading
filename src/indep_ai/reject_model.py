"""【独立 AI 线 · 阶段十九 P2】增量决策：冻结预测器（``p18_or_c0_seq`` 的组级折外预测），只学拒单（docs/PHASE19_REGISTER.md 第 4.3 节与第 3 节；设计文档第 5 节）。

做法（预登记、零调参、CPU）：

1. 在 P0 验收后的回测器规则（``deadband_post_scale`` + ``order_risk_review`` + ``order_review_conservative``，D0 状态机、基准 0.08% 档）上，
   逐日（UTC 00）接力重放同一份冻结的组级预测；每个集成组独立维护账户。
2. 为每个候选新腿（``open`` / ``reverse``）用 :mod:`src.indep_ai.decision_reward` 的 24H 双路径引擎生成监督标签
   ``Y = 10,000 × (E_A − E_B) / E₀``（带符号，账户权益基点），并取决策时点已知的 11 维特征
   （:data:`FEATURE_NAMES`；禁止未来成交 / 未来资金费 / 当小时最终成交量 / 事后风控结果）。
3. 前 4 折（``WARMUP_FOLDS``）照常执行原策略并积累样本（不训练）；从第 5 折起，每折开始前只用「标签终点严格早于当前测试折」的已完成样本，
   按拟合段统计量标准化后拟合一个带 L2 的线性岭回归（最小化残差平方和 + 系数平方和，截距不惩罚；``λ = 1.0``，不扫参），冻结后对该折打分。
4. 三个独立账户（每个集成组各自维护）+ 一个配对诊断账户：

   * ① ``base``：原策略全部照常执行（无拒单）；
   * ② ``rule``：纯规则对照——有候选的当天，若最弱候选（|分数| 最小）的绝对信号处于过去 60 个已完成决策日同类候选的最低 10%，拒绝该笔
     （历史不足 60 日不拒）；
   * ③ ``model``：给全部可选新腿估计 ``Ŷ``，若最低值 ``< 0`` 最多拒绝这一笔（同分按固定合约顺序），下一时刻输入取模型自身执行后的账户；
   * ④ ``paired``：在 ③ 触发的日期，用同日最弱信号候选替代 ③ 的选择做配对（区分拒单时机与选单价值）。

   ②③④ 都从第 5 折起才开始干预；前 4 折三条路径必须逐位相同（:func:`replay_group` 里断言）。

本模块只依赖共享底座与独立 AI 线内部模块，不被任何既有路径导入（「默认关闭」= 只有显式的 P2 脚本调用它，关闭时不改变任何已有数值）。
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import polars as pl

from . import backtester as bt
from . import decision_reward as dr
from . import eval_common as ec

STAGE = "阶段十九 P2 · 冻结 C0-seq 预测上的 24H 增量价值拒单模型（CPU）"
WARMUP_FOLDS = 4  # 前 4 个三个月折只积累样本、不干预；第 5 折起滚动拟合
RIDGE_LAMBDA = 1.0  # 岭回归系数平方和的权重（截距不惩罚；不扫参）
RULE_HISTORY_DAYS = 60  # 纯规则对照：回看过去 60 个已完成决策日
RULE_QUANTILE = 0.10  # 纯规则对照：同类候选绝对信号的最低 10%
MAX_REJECTS_PER_DAY = 1  # 每次给全部可选新腿估计后最多拒绝一笔
HORIZON_HOURS = dr.HORIZON_HOURS  # 24H 标签窗口
# 登记第 5 节锁定的配对重采样口径（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；与 compare_p9.P14_BOOT 相同，
# 不沿用 eval_common 的阶段九旧缺省 1000 / 42）
BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}
ACCOUNTS: tuple[str, ...] = ("base", "rule", "model", "paired")
ACCOUNT_LABELS: dict[str, str] = {
    "base": "① 原策略（无拒单）", "rule": "② 纯规则对照（同类候选绝对值最低 10%）",
    "model": "③ 模型（岭回归 Ŷ < 0 时拒一笔）", "paired": "④ 配对诊断（③ 触发日用最弱信号替代）",
}
# 预测增量 Ŷ（账户权益基点）的描述性分桶边界（只用于报告，不进入任何决策或训练）
BUCKET_EDGES: tuple[float, ...] = (-math.inf, -10.0, -5.0, 0.0, 5.0, 10.0, math.inf)
BUCKET_LABELS: tuple[str, ...] = ("< -10", "[-10, -5)", "[-5, 0)", "[0, 5)", "[5, 10)", ">= 10")
BUCKET_KEYS: tuple[str, ...] = ("n", "mean_actual_y_bp", "median_actual_y_bp", "sum_actual_y_bp", "share_negative")
FEATURE_NAMES: tuple[str, ...] = (
    "score",  # 带符号预测（cs_demean 之后的分数）
    "rank",  # 截面排名：1 − 2 (rank − 1) / (n − 1)（1 = 最高分，−1 = 最低分）
    "excess_entry",  # 超出开仓 / 反手门槛的幅度 max(0, |score| − entry_thresh)
    "score_change_1d",  # 与昨日同合约分数之差（无昨日有效分数记 0）
    "held_weight",  # 原持仓权重（盯市）
    "holding_hours",  # 原持仓持有时长（小时；空仓记 0）
    "planned_notional",  # 拟成交额 / 决策前权益 = |目标权重 − 原持仓权重|
    "known_fee",  # 已知费用 / 决策前权益 = 单边费 × 拟成交额（反手含旧腿）
    "funding_burden",  # 历史 24h 方向资金费负担（方向 × Σ funding_rate）
    "net_exposure",  # 当前净敞口（盯市权重之和）
    "gross_headroom",  # 总名义余量 = max_gross_leverage − 当前总名义
)
N_FEATURES = len(FEATURE_NAMES)
MODEL_RULE = (
    "每折开始前只用标签终点严格早于当前测试折的已完成样本，按拟合段统计量标准化后拟合岭回归（最小化残差平方和 + λ × 系数平方和，"
    f"截距不惩罚，λ = {RIDGE_LAMBDA:g}）；对当日全部可选新腿（open / reverse）估计 Ŷ，最低值 < 0 时最多拒绝这一笔（同分按固定合约顺序）"
)
RULE_RULE = (
    f"有候选的当天，取绝对信号|score|最小的候选；若过去 {RULE_HISTORY_DAYS} 个已完成决策日（须已满 {RULE_HISTORY_DAYS} 日）的同类候选（同 kind）"
    f"绝对信号合并样本的第 {RULE_QUANTILE:.0%} 分位不低于它的 |score|，拒绝这一笔"
)
PAIRED_RULE = "在 ③ 模型实际拒单的日期，用当日 ④ 自己候选里绝对信号最小的那一笔替代 ③ 的选择（其余日子照常执行）"
TOL = 1e-9  # 账务恒等式与恒等核对容差


# --------------------------------------------------------------------------------------
# 岭回归（标准化 + 截距不惩罚）与特征
# --------------------------------------------------------------------------------------
def fit_ridge(features: np.ndarray, target: np.ndarray, *, lam: float = RIDGE_LAMBDA) -> dict[str, Any]:
    """岭回归的闭式解：拟合段均值 / 标准差（总体标准差；零方差列记 1 且权重必为 0）标准化后用
    ``(ZᵀZ + λI) w = Zᵀ (y − ȳ)`` 解 ``w``，截距 ``b = ȳ``（不惩罚）。返回可序列化的模型字典。"""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] == 0:
        raise ValueError(f"fit_ridge 需要 [n, d] 与等长的 y 且 n >= 1，得到 {x.shape} 与 {y.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("fit_ridge 的输入含非有限值")
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z = (x - mu) / sd
    b = float(y.mean())
    yc = y - b
    gram = z.T @ z + lam * np.eye(x.shape[1], dtype=np.float64)
    w = np.linalg.solve(gram, z.T @ yc)
    return {"weights": w, "intercept": b, "mu": mu, "sd": sd, "n": int(y.size), "lambda": float(lam)}


def predict_ridge(model: Mapping[str, Any], features: np.ndarray) -> np.ndarray:
    """用 :func:`fit_ridge` 的模型对特征行打分（返回 ``Ŷ``，与标签同单位：账户权益基点）。"""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    z = (x - np.asarray(model["mu"], dtype=np.float64)) / np.asarray(model["sd"], dtype=np.float64)
    return z @ np.asarray(model["weights"], dtype=np.float64) + float(model["intercept"])


def account_weights(state: bt.BacktestState | None, equity: float) -> tuple[float, float]:
    """决策前账户的 ``(净敞口, 总名义)`` 盯市权重（空仓 / 无状态记 0）。"""
    if state is None or equity <= 0.0:
        return 0.0, 0.0
    weights = [pos.qty * pos.last_price / equity for pos in state.positions.values() if pos.qty != 0.0]
    return float(math.fsum(weights)), float(math.fsum(abs(w) for w in weights))


def candidate_features(
    cand: Mapping[str, Any], *, dense: Any, prev_valid_scores: Mapping[int, float], rules: bt.TradingRules, fee_one_way: float,
    holding_hours: float, net_exposure: float, gross_headroom: float, hour: int,
) -> np.ndarray:
    """一个候选新腿在决策时点已知的 :data:`FEATURE_NAMES` 特征向量（11 维；不读任何未来信息）。"""
    score = cand.get("score")
    score_val = float(score) if score is not None else float("nan")
    rank, n = cand.get("score_rank"), int(cand.get("n_scores") or 0)
    rank_feat = 0.0 if rank is None or n < 2 else 1.0 - 2.0 * (int(rank) - 1) / (n - 1)
    abs_score = abs(score_val) if math.isfinite(score_val) else 0.0
    excess = max(0.0, abs_score - rules.entry_thresh)
    prev = prev_valid_scores.get(int(cand["symbol_idx"]))
    change = 0.0 if prev is None or not math.isfinite(prev) or not math.isfinite(score_val) else score_val - float(prev)
    held = float(cand.get("held_weight") or 0.0)
    target = float(cand.get("target_weight") or 0.0)
    planned = abs(target - held)
    known_fee = fee_one_way * planned
    direction = 1.0 if target > 0.0 else (-1.0 if target < 0.0 else 0.0)
    burden = bt.funding_burden(dense, int(cand["symbol_idx"]), hour, direction)[0] if direction != 0.0 else 0.0
    return np.array(
        [score_val, rank_feat, excess, change, held, float(holding_hours), planned, known_fee, burden, float(net_exposure), float(gross_headroom)],
        dtype=np.float64,
    )


def choose_weakest(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """「最弱候选」= 绝对信号最小的候选；同分按固定合约顺序（``symbol`` 字典序，再按合约下标）。"""
    if not candidates:
        return None
    return min(candidates, key=lambda c: (abs(float(c["score"])) if c.get("score") is not None else math.inf, str(c["symbol"]), int(c["symbol_idx"])))


def choose_reject_model(candidates: Sequence[Mapping[str, Any]], estimates: Sequence[float]) -> tuple[int | None, float | None]:
    """模型拒单：在全部可选新腿的估计 ``Ŷ`` 里取最低值；仅当 ``< 0`` 时拒绝这一笔（同分按固定合约顺序）。"""
    if not candidates:
        return None, None
    pairs = [(float(est), str(c["symbol"]), int(c["symbol_idx"])) for c, est in zip(candidates, estimates, strict=True)]
    est_min, _, j = min(pairs)
    if est_min < 0.0:
        return j, est_min
    return None, est_min


def rule_should_reject(
    candidates: Sequence[Mapping[str, Any]], history: Sequence[Sequence[tuple[str, float]]], *, history_days: int = RULE_HISTORY_DAYS,
    quantile: float = RULE_QUANTILE,
) -> tuple[int | None, float | None]:
    """纯规则对照的拒单决定（纯函数）：``history`` 是过去已完成的决策日列表（旧→新，每项是该日 ``[(kind, |score|), ...]``，无候选的
    日子记空列表，长度 = 已完成的决策日数）。历史不足 ``history_days`` 日不拒；否则取同类（同 kind）候选绝对信号的合并样本、
    ``quantile`` 分位，最弱候选的 |score| 不高于它即拒绝。"""
    weakest = choose_weakest(candidates)
    if weakest is None or weakest.get("score") is None:
        return None, None
    if len(history) < history_days:
        return None, None
    kind = str(weakest["kind"])
    pooled = [abs(float(score)) for day in history for (k, score) in day if k == kind]
    if not pooled:
        return None, None
    threshold = float(np.quantile(np.asarray(pooled, dtype=np.float64), quantile))
    if abs(float(weakest["score"])) <= threshold:
        return int(weakest["symbol_idx"]), threshold
    return None, threshold


# --------------------------------------------------------------------------------------
# 单日重放（探针 + 路径 B 奖励行）
# --------------------------------------------------------------------------------------
def day_probe(
    dense: Any, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    state0: bt.BacktestState | None, hour: int, horizon: int = HORIZON_HOURS, with_rows: bool = True,
) -> dict[str, Any]:
    """一天（``hour .. hour + horizon − 1``）从 ``state0`` 出发的路径 A 重放与只读探针：返回候选新腿、决策时点全部有效分数字典
    ``valid_scores``（``{symbol_idx: (score, sigma)}``）与 ``next_state``（路径 A 的期末状态）。``with_rows`` 为真时另按与
    :func:`src.indep_ai.decision_reward.evaluate_day` 完全相同的算式为每个候选算 24H 双路径奖励行（``rows``，同候选顺序）。"""
    last = min(hour + horizon - 1, dense.n_hours - 1)
    window_preds = dr.slice_predictions(preds, hour, last)
    equity0 = dr.state_equity(state0, rules)
    trace: list[dict[str, Any]] = []
    result_a = dr._run_window(dense, dict(pools), window_preds, rules, cost, hour=hour, last=last, state0=state0, reward_probe=trace)
    entry = trace[0] if trace and int(trace[0]["hour_idx"]) == int(hour) else None
    candidates = list(entry["candidates"]) if entry is not None else []
    valid_scores = {int(j): (float(score), float(sigma)) for j, (score, sigma) in (entry.get("scores") or {}).items()} if entry else {}
    rows: list[dr.RewardRow] = []
    if with_rows and equity0 > 0.0 and candidates:
        stats_a = dr._path_stats(result_a, state0, equity0)
        for cand in candidates:
            j = int(cand["symbol_idx"])
            result_b = dr._run_window(
                dense, dict(pools), window_preds, rules, cost, hour=hour, last=last, state0=state0, reject={hour: (j,)},
            )
            stats_b = dr._path_stats(result_b, state0, equity0)
            rows.append(dr._row(
                {
                    "hour_idx": hour, "time": dense.time_of(hour).isoformat(), "symbol_idx": j, "symbol": cand["symbol"], "kind": cand["kind"],
                    "target_weight": cand["target_weight"], "held_weight": cand["held_weight"], "score": cand["score"],
                    "sigma_day": cand["sigma_day"], "w_base": cand["w_base"], "score_rank": cand["score_rank"], "n_scores": cand["n_scores"],
                },
                stats_a, stats_b, equity0=equity0, horizon=last - hour + 1, risk_lambda=dr.DEFAULT_RISK_LAMBDA,
            ))
    return {
        "result_a": result_a, "next_state": result_a.state, "candidates": candidates, "valid_scores": valid_scores, "rows": rows,
        "equity0": float(equity0), "hour": int(hour), "last": int(last), "window_preds": window_preds,
    }


def run_day(
    dense: Any, pools: Mapping[datetime, Sequence[str]], window_preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
    state0: bt.BacktestState | None, hour: int, last: int, reject: Sequence[int] = (),
) -> bt.BacktestResult:
    """按给定拒绝集合（至多一笔）重放一天，返回带期末状态的 :class:`src.indep_ai.backtester.BacktestResult`。"""
    reject_map = {int(hour): tuple(int(j) for j in reject)} if reject else None
    return dr._run_window(dense, dict(pools), window_preds, rules, cost, hour=hour, last=last, state0=state0, reject=reject_map)


# --------------------------------------------------------------------------------------
# 账户（逐日账本 / 成交拼成与连续重放同一口径的统计）
# --------------------------------------------------------------------------------------
class _Account:
    """一个路径的账户：期末状态、持仓建仓小时、逐日账本与成交分片。"""

    def __init__(self, code: str) -> None:
        self.code = code
        self.state: bt.BacktestState | None = None
        self.entry_hour: dict[int, int] = {}
        self.qty: dict[int, float] = {}
        self.ledger_parts: list[pl.DataFrame] = []
        self.fill_parts: list[pl.DataFrame] = []
        self.n_days = 0
        self.n_rejects = 0

    def _sync_tracking(self, dense: Any, fills: pl.DataFrame) -> None:
        """按当日成交更新持仓数量跟踪与建仓小时（数量口径与 :func:`src.indep_ai.backtester.fill_quantities` 一致）。"""
        if fills.height == 0:
            return
        times = fills["time"].to_list()
        symbols = fills["symbol"].to_list()
        deltas = fills["qty_delta"].to_numpy().astype(np.float64)
        index = {name: j for j, name in enumerate(dense.symbols)}
        for k in range(fills.height):
            j = index[symbols[k]]
            before = self.qty.get(j, 0.0)
            after = before + float(deltas[k])
            if abs(after) <= bt.QTY_TOLERANCE:
                after = 0.0
            if after == 0.0:
                self.qty.pop(j, None)
                self.entry_hour.pop(j, None)
            else:
                if before == 0.0 or before * after < 0.0:
                    self.entry_hour[j] = int(dense.hour_index(times[k]))
                self.qty[j] = after
        if self.state is not None:  # 与回测器状态逐项对齐（消除累加误差）
            self.qty = {j: float(pos.qty) for j, pos in self.state.positions.items() if pos.qty != 0.0}
            for j in [j for j in self.entry_hour if j not in self.qty]:
                self.entry_hour.pop(j, None)

    def absorb(self, result: bt.BacktestResult, dense: Any) -> None:
        self.ledger_parts.append(result.ledger)
        self.fill_parts.append(result.fills)
        self.state = result.state
        self.n_days += 1
        self._sync_tracking(dense, result.fills)

    def ledger(self) -> pl.DataFrame:
        return pl.concat(self.ledger_parts, how="vertical") if len(self.ledger_parts) > 1 else self.ledger_parts[0]

    def fills(self) -> pl.DataFrame:
        if not self.fill_parts:
            return pl.DataFrame(schema=bt.FILL_SCHEMA)
        return pl.concat(self.fill_parts, how="vertical") if len(self.fill_parts) > 1 else self.fill_parts[0]


def summarize_account(
    ledger: pl.DataFrame, fills: pl.DataFrame, state: bt.BacktestState | None, *, dense: Any, btc_ret: Mapping[date, float],
    counts: Mapping[str, int], review: Mapping[str, Any], n_rejects: int,
) -> dict[str, Any]:
    """把一份账户的逐小时账本与成交明细汇总为与入库汇总同口径的结果：绩效（基准档）、损益、换手、计数、订单复核、
    防空仓清单（按成交前权益折算的换手、费用、平均总敞口、持仓小时占比、最长空仓、最大回撤、最差月）与账务恒等式误差。"""
    dates, daily = bt.daily_equity(ledger["timestamp"], ledger["equity"])
    equity = ledger["equity"].to_numpy().astype(np.float64)
    returns = bt.daily_returns(daily, initial_equity=1.0)
    metrics = bt.performance(dates, daily, hourly_equity=equity, btc_ret=dict(btc_ret), initial_equity=1.0, periods_per_year=365)
    sum_price = math.fsum(ledger["price_pnl"].to_list())
    sum_funding = math.fsum(ledger["funding_pnl"].to_list())
    sum_fees = math.fsum(ledger["fees"].to_list())
    traded = math.fsum(ledger["traded"].to_list())
    unrealized = 0.0 if state is None else math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in state.positions.values() if pos.qty != 0.0)
    net = sum_price + sum_funding - sum_fees + unrealized
    identity_error = abs(float(daily[-1]) - 1.0 - net) if daily.size else 0.0
    flat = ((ledger["n_long"] == 0) & (ledger["n_short"] == 0)).to_numpy()
    run = longest = 0
    for value in flat:
        run = run + 1 if value else 0
        longest = max(longest, run)
    gross = ledger["gross_notional"].to_numpy().astype(np.float64)
    avg_gross = float(np.mean(np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0)))
    # 按成交前权益折算的换手：成交所在小时的前一小时末权益（整个账户第一个小时为初始权益 1.0）
    scaled_traded = 0.0
    if fills.height:
        stamps_ms = ledger["timestamp"].dt.epoch("ms").to_numpy()
        fill_ms = fills["time"].dt.epoch("ms").to_numpy()
        order = np.searchsorted(stamps_ms, fill_ms)
        before_equity = np.where(order <= 0, 1.0, equity[np.maximum(order - 1, 0)])
        notional = np.abs(fills["notional"].to_numpy().astype(np.float64))
        ok = before_equity > 0.0
        scaled_traded = float(math.fsum((notional[ok] / before_equity[ok]).tolist()))
    n_days = int(daily.size)
    monthly = traded / (n_days / 30.4375) if n_days else None
    return {
        "metrics": metrics, "pnl": {"sum_price_pnl": sum_price, "sum_funding": sum_funding, "sum_fees": sum_fees, "unrealized_end": unrealized, "net": net},
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": monthly,
            "daily_one_way_turnover": traded / n_days if n_days else None,
        },
        "annual_one_way_turnover": None if monthly is None else 12.0 * monthly,
        "counts": dict(counts), "review": dict(review), "n_rejects": int(n_rejects),
        "anti_flat": {
            "avg_gross_exposure": avg_gross, "flat_hours": int(flat.sum()), "holding_share": 1.0 - float(flat.mean()) if flat.size else None,
            "longest_flat_stretch_days": longest / 24.0,
            "turnover_scaled": scaled_traded / (n_days / 365.0) if n_days else None,
            "fees": sum_fees, "max_drawdown": metrics.get("max_drawdown"), "worst_month": metrics.get("worst_month"),
        },
        "identity_error": identity_error, "max_identity_error": identity_error,
        "n_fills": int(fills.height), "n_hours": int(ledger.height),
        "daily_dates": [day.isoformat() for day in dates], "daily_returns": returns.tolist(),
    }


def _add_counts(total: dict[str, int], counts: Mapping[str, Any]) -> None:
    for key, value in counts.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + int(value)


def _add_review(total: dict[str, float], review: Mapping[str, Any] | None) -> None:
    if not review:
        return
    for key in ("n_risk_reduce", "n_review_forced", "n_review_compressed", "n_review_cut", "n_infeasible", "n_eff_breach",
                "risk_reduce_fills", "risk_reduce_notional", "risk_reduce_fees"):
        if key in review and review[key] is not None:
            total[key] = total.get(key, 0.0) + float(review[key])


# --------------------------------------------------------------------------------------
# 组级逐日重放（四个账户）
# --------------------------------------------------------------------------------------
def replay_group(
    dense: Any, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec,
    folds: Sequence[Any], *, btc_ret: Mapping[date, float] | None = None, warmup_folds: int = WARMUP_FOLDS,
    ridge_lambda: float = RIDGE_LAMBDA, rule_history_days: int = RULE_HISTORY_DAYS, rule_quantile: float = RULE_QUANTILE,
    horizon: int = HORIZON_HOURS, with_paired: bool = True,
) -> dict[str, Any]:
    """一个集成组的四个账户逐日接力重放（UTC 00 决策，P0 回测器规则）。

    返回 ``{"accounts": {code: summarize_account(...)}, "rejections": [...], "bucket_rows": [...], "fits": [...],
    "warmup_equal": bool}``；``rejections`` 是模型拒单的逐笔记录（含真实标签 Y 与分解），``bucket_rows`` 是生效期全部带估计的候选
    ``(ŷ, y)``（只作报告分桶，不进入任何决策）。前 ``warmup_folds`` 折里 ①②③（及 ④）的账本必须逐位相同，否则报错。"""
    if rules.signal_mode != bt.CS_DEMEAN:
        raise ValueError("P2 的拒单模型只在 cs_demean 信号上定义")
    if not folds:
        raise ValueError("folds 不能为空")
    start_hour = int(dense.hour_index(folds[0].test_start))
    end_hour = int(dense.hour_index(folds[-1].test_end))
    fold_starts = [int(dense.hour_index(fold.test_start)) for fold in folds]
    btc = dict(btc_ret or {})

    def fold_at(hour: int) -> int:
        return bisect_right(fold_starts, hour) - 1

    # ① 原策略：整段连续重放一次（与逐日接力逐位一致，单测锁定）
    base_result = bt.run_backtest(
        dense, dict(pools), preds, rules, cost, start=dense.time_of(start_hour), end=dense.time_of(end_hour), return_state=True,
    )
    base_ledger, base_fills = base_result.ledger, base_result.fills

    accounts = {code: _Account(code) for code in ACCOUNTS}
    counts: dict[str, dict[str, int]] = {code: {} for code in ACCOUNTS}
    review: dict[str, dict[str, float]] = {code: {} for code in ACCOUNTS}
    samples: list[dict[str, Any]] = []  # ③ 账户见过的全部候选（x, y, end_hour, fold, ...）
    fits: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    bucket_rows: list[dict[str, Any]] = []
    trigger_hours: set[int] = set()
    rule_history: deque[list[tuple[str, float]]] = deque(maxlen=rule_history_days)
    prev_scores: dict[int, float] = {}  # 决策时点横截面的分数（上一决策日）
    ridge: dict[str, Any] | None = None
    current_fold: int | None = None
    warmup_end_hour = fold_starts[warmup_folds] if warmup_folds < len(fold_starts) else end_hour + 1

    hour = start_hour
    while hour <= end_hour:
        k = fold_at(hour)
        active = k >= warmup_folds
        fold_start_hour = fold_starts[k]

        # ---------------- ③ 模型账户（每日本日探针 + 奖励行） ----------------
        acc3 = accounts["model"]
        state3 = acc3.state
        equity3 = dr.state_equity(state3, rules)
        probe3 = day_probe(dense, pools, preds, rules, cost, state0=state3, hour=hour, horizon=horizon, with_rows=True)
        cands3, rows3 = probe3["candidates"], probe3["rows"]
        net3, gross3 = account_weights(state3, equity3)
        headroom3 = rules.max_gross_leverage - gross3
        x3 = [
            candidate_features(
                cand, dense=dense, prev_valid_scores=prev_scores, rules=rules, fee_one_way=cost.fee_one_way,
                holding_hours=float(hour - acc3.entry_hour.get(int(cand["symbol_idx"]), hour)),
                net_exposure=net3, gross_headroom=headroom3, hour=hour,
            )
            for cand in cands3
        ]
        if active and current_fold != k:  # 每折开始前拟合（只用标签终点严格早于当前测试折的已完成样本）
            current_fold = k
            usable = [item for item in samples if int(item["end_hour"]) < fold_start_hour]
            if usable:
                x_fit = np.vstack([item["x"] for item in usable])
                y_fit = np.asarray([item["y"] for item in usable], dtype=np.float64)
                ridge = fit_ridge(x_fit, y_fit, lam=ridge_lambda)
                fits.append({
                    "fold": int(k), "fold_start_hour": int(fold_start_hour), "n_samples": int(y_fit.size),
                    "n_prior_folds": sorted({int(item["fold"]) for item in usable}),
                    "n_train_days": len({int(item["hour_idx"]) for item in usable}),
                    "weight_norm": float(np.linalg.norm(ridge["weights"])), "intercept": float(ridge["intercept"]),
                    "weights": {name: float(value) for name, value in zip(FEATURE_NAMES, ridge["weights"], strict=True)},
                })
            else:
                ridge = None
                fits.append({"fold": int(k), "fold_start_hour": int(fold_start_hour), "n_samples": 0, "weights": None})
        reject3: int | None = None
        est3: list[float] = []
        if active and ridge is not None and cands3:
            est3 = predict_ridge(ridge, np.vstack(x3)).tolist()
            reject3, _ = choose_reject_model(cands3, est3)
            for cand, est, row in zip(cands3, est3, rows3, strict=True):
                bucket_rows.append({
                    "hour_idx": int(hour), "symbol": str(cand["symbol"]), "kind": str(cand["kind"]),
                    "estimate_y_bp": float(est), "actual_y_bp": float(row.reward_y_bp),
                })
        for cand, x_vec, row in zip(cands3, x3, rows3, strict=True):  # 训练样本：当日全部候选的 Y（③ 自己的状态）
            samples.append({
                "x": x_vec, "y": float(row.reward_y_bp), "end_hour": int(hour + horizon - 1), "hour_idx": int(hour), "fold": int(k),
                "symbol": str(cand["symbol"]), "symbol_idx": int(cand["symbol_idx"]), "kind": str(cand["kind"]),
            })
        if reject3 is not None:
            res3 = run_day(dense, pools, probe3["window_preds"], rules, cost, state0=state3, hour=hour, last=probe3["last"], reject=(reject3,))
            acc3.n_rejects += 1
            trigger_hours.add(int(hour))
            hit_index = next(i for i, cand in enumerate(cands3) if int(cand["symbol_idx"]) == reject3)
            cand_hit, row_hit = cands3[hit_index], rows3[hit_index]
            rejections.append({
                "hour_idx": int(hour), "time": dense.time_of(hour).isoformat(), "fold": int(k), "symbol": str(cand_hit["symbol"]),
                "symbol_idx": int(reject3), "kind": str(cand_hit["kind"]),
                "direction": int(1 if float(cand_hit["target_weight"]) > 0.0 else (-1 if float(cand_hit["target_weight"]) < 0.0 else 0)),
                "estimate_y_bp": float(est3[hit_index]), "actual_y_bp": float(row_hit.reward_y_bp),
                "price_diff_bp": float(row_hit.price_diff_bp), "funding_diff_bp": float(row_hit.funding_diff_bp),
                "fee_diff_bp": float(row_hit.fee_diff_bp), "target_weight": float(cand_hit["target_weight"]),
                "held_weight": float(cand_hit["held_weight"]), "identity_error_bp": float(row_hit.identity_error_bp),
                "decomp_residual_bp": float(row_hit.decomp_residual_bp),
            })
        else:
            res3 = probe3["result_a"]
        acc3.absorb(res3, dense)
        _add_counts(counts["model"], res3.counts)
        _add_review(review["model"], res3.review)

        # ---------------- ② 纯规则对照账户 ----------------
        acc2 = accounts["rule"]
        if not active:  # 预热期与 ③ / ① 逐位相同：直接用 ③ 的当日路径 A 结果（同一状态、无拒单）
            res2 = probe3["result_a"]
        else:
            probe2 = day_probe(dense, pools, preds, rules, cost, state0=acc2.state, hour=hour, horizon=horizon, with_rows=False)
            cands2 = probe2["candidates"]
            reject2, _ = rule_should_reject(cands2, list(rule_history), history_days=rule_history_days, quantile=rule_quantile)
            if reject2 is not None:
                res2 = run_day(dense, pools, probe2["window_preds"], rules, cost, state0=acc2.state, hour=hour, last=probe2["last"], reject=(reject2,))
                acc2.n_rejects += 1
            else:
                res2 = probe2["result_a"]
        if active:
            rule_history.append([(str(c["kind"]), abs(float(c["score"]))) for c in cands2 if c.get("score") is not None])
        else:  # 预热期同样积累「已完成决策日」历史（与 ③ 的候选一致）
            rule_history.append([(str(c["kind"]), abs(float(c["score"]))) for c in cands3 if c.get("score") is not None])
        acc2.absorb(res2, dense)
        _add_counts(counts["rule"], res2.counts)
        _add_review(review["rule"], res2.review)

        # ---------------- ④ 配对诊断账户 ----------------
        acc4 = accounts["paired"]
        if with_paired:
            if not active:
                res4 = probe3["result_a"]
            else:
                triggered = int(hour) in trigger_hours
                probe4 = day_probe(dense, pools, preds, rules, cost, state0=acc4.state, hour=hour, horizon=horizon, with_rows=False)
                cands4 = probe4["candidates"]
                reject4: int | None = None
                if triggered and cands4:
                    weakest = choose_weakest(cands4)
                    reject4 = int(weakest["symbol_idx"])
                if reject4 is not None:
                    res4 = run_day(dense, pools, probe4["window_preds"], rules, cost, state0=acc4.state, hour=hour, last=probe4["last"], reject=(reject4,))
                    acc4.n_rejects += 1
                else:
                    res4 = probe4["result_a"]
            acc4.absorb(res4, dense)
            _add_counts(counts["paired"], res4.counts)
            _add_review(review["paired"], res4.review)

        prev_scores = {j: score for j, (score, _sigma) in probe3["valid_scores"].items()}
        hour += 24

    # 预热期逐位相同核对：②③④ 拼成的账本与 ① 连续重放在预热时段 [start_hour, warmup_end_hour) 逐字节相同
    warmup_rows = max(0, min(warmup_end_hour, end_hour + 1) - start_hour)
    warmup_equal = True
    prefix = base_ledger.head(warmup_rows)
    for code in ("rule", "model", "paired"):
        if code not in accounts or (code == "paired" and not with_paired):
            continue
        part = accounts[code].ledger().head(warmup_rows)
        if part.height != warmup_rows or not part.equals(prefix):
            warmup_equal = False
            raise ValueError(f"P2 预热期（前 {warmup_folds} 折，{warmup_rows} 小时）账户 {code} 的逐小时账本与 ① 原策略不是逐位相同")
    if not with_paired:
        accounts.pop("paired")

    out_accounts: dict[str, Any] = {
        "base": summarize_account(
            base_ledger, base_fills, base_result.state, dense=dense, btc_ret=btc, counts=base_result.counts, review=base_result.review, n_rejects=0,
        ),
    }
    for code in ACCOUNTS:
        if code == "base":
            continue
        out_accounts[code] = summarize_account(
            accounts[code].ledger(), accounts[code].fills(), accounts[code].state, dense=dense, btc_ret=btc, counts=counts[code],
            review=review[code], n_rejects=accounts[code].n_rejects,
        )
    return {
        "accounts": out_accounts, "rejections": rejections, "bucket_rows": bucket_rows, "fits": fits, "warmup_equal": warmup_equal,
    }


# --------------------------------------------------------------------------------------
# 跨组汇总、分桶、配对 Bootstrap 与判定
# --------------------------------------------------------------------------------------
def _median_stats(values: Sequence[Any]) -> dict[str, Any]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not nums:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(nums)), "min": min(nums), "max": max(nums)}


def _account_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    """一个账户的一个组的关键绩效（基准档）。"""
    m, p, af = row["metrics"], row["pnl"], row["anti_flat"]
    return {
        "sharpe": m.get("sharpe"), "total_return": m.get("total_return"), "ann_return": m.get("ann_return"), "ann_vol": m.get("ann_vol"),
        "max_drawdown": m.get("max_drawdown"), "max_drawdown_hourly": m.get("max_drawdown_hourly"), "worst_month": m.get("worst_month"),
        "calmar": m.get("calmar"), "net": p.get("net"), "fees": p.get("sum_fees"), "funding": p.get("sum_funding"),
        "price_pnl": p.get("sum_price_pnl"), "unrealized_end": p.get("unrealized_end"),
        "turnover_annual": row.get("annual_one_way_turnover"), "turnover_scaled": af.get("turnover_scaled"),
        "avg_gross_exposure": af.get("avg_gross_exposure"), "holding_share": af.get("holding_share"), "flat_hours": af.get("flat_hours"),
        "longest_flat_stretch_days": af.get("longest_flat_stretch_days"), "n_rejects": row.get("n_rejects"),
        "counts": row.get("counts"), "review": row.get("review"), "identity_error": row.get("identity_error"),
        "n_fills": row.get("n_fills"), "n_hours": row.get("n_hours"),
    }


def _rej_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ys = np.asarray([r["actual_y_bp"] for r in rows], dtype=np.float64)
    longs = [r for r in rows if r["direction"] > 0]
    shorts = [r for r in rows if r["direction"] < 0]
    return {
        "n_rejected": int(ys.size), "n_actual_profitable": int((ys > 0.0).sum()), "n_actual_losing": int((ys < 0.0).sum()),
        "n_actual_zero": int((ys == 0.0).sum()), "sum_actual_y_bp": float(ys.sum()) if ys.size else 0.0,
        "mean_actual_y_bp": float(ys.mean()) if ys.size else None, "median_actual_y_bp": float(np.median(ys)) if ys.size else None,
        "mean_estimate_y_bp": float(np.mean([r["estimate_y_bp"] for r in rows])) if rows else None,
        "price_plus_funding_bp": float(sum(r["price_diff_bp"] + r["funding_diff_bp"] for r in rows)) if rows else 0.0,
        "fee_diff_bp": float(sum(r["fee_diff_bp"] for r in rows)) if rows else 0.0,
        "long": {"n": len(longs), "sum_actual_y_bp": float(sum(r["actual_y_bp"] for r in longs)) if longs else 0.0,
                 "n_actual_profitable": int(sum(1 for r in longs if r["actual_y_bp"] > 0.0))},
        "short": {"n": len(shorts), "sum_actual_y_bp": float(sum(r["actual_y_bp"] for r in shorts)) if shorts else 0.0,
                  "n_actual_profitable": int(sum(1 for r in shorts if r["actual_y_bp"] > 0.0))},
        "max_identity_error_bp": max((abs(r["identity_error_bp"]) for r in rows), default=0.0),
        "max_decomp_residual_bp": max((abs(r["decomp_residual_bp"]) for r in rows), default=0.0),
        "by_kind": {
            kind: {"n": int(sum(1 for r in rows if r["kind"] == kind)),
                   "sum_actual_y_bp": float(sum(r["actual_y_bp"] for r in rows if r["kind"] == kind))}
            for kind in ("open", "reverse")
        },
    }


def evaluate_p2(group_results: Mapping[str, Mapping[str, Any]], *, active_start: str, recent_start: str, end_date: str) -> dict[str, Any]:
    """把各集成组的 :func:`replay_group` 结果汇总为 P2 报告数据：四类账户的逐组 / 跨组中位数、全 21 折与生效期（后 17 折）
    的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）、预测增量分桶、被拒候选的真实增量分解与多空差异、
    强减仓计数变化、训练诊断与机械判定。"""
    groups = sorted(group_results)
    out_accounts: dict[str, Any] = {}
    for code in accounts_of(group_results):
        per_group = {g: _account_metrics(group_results[g]["accounts"][code]) for g in groups}
        keys = ("sharpe", "total_return", "ann_return", "max_drawdown", "max_drawdown_hourly", "worst_month", "calmar", "net", "fees", "funding",
                "turnover_annual", "turnover_scaled", "avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "n_rejects")
        median = {key: _median_stats([per_group[g][key] for g in groups]) for key in keys}
        active: dict[str, Any] = {}
        recent: dict[str, Any] = {}
        for g in groups:
            row = group_results[g]["accounts"][code]
            dates, returns = row["daily_dates"], np.asarray(row["daily_returns"], dtype=np.float64)
            active[g] = ec._slice_stats(dates, returns, active_start, end_date)
            recent[g] = ec._slice_stats(dates, returns, recent_start, end_date)
        active_med = {key: _median_stats([active[g][key] for g in groups]) for key in ("n_days", "total_return", "sharpe", "max_drawdown")}
        recent_med = {key: _median_stats([recent[g][key] for g in groups]) for key in ("n_days", "total_return", "sharpe", "max_drawdown")}
        out_accounts[code] = {
            "label": ACCOUNT_LABELS.get(code, code), "groups": per_group, "median": median,
            "active": {"start": active_start, "groups": active, "median": active_med},
            "recent": {"start": recent_start, "groups": recent, "median": recent_med},
        }

    def series(code: str, start: str | None) -> dict[str, tuple[list[str], list[float]]]:
        out: dict[str, tuple[list[str], list[float]]] = {}
        for g in groups:
            row = group_results[g]["accounts"][code]
            dates, values = row["daily_dates"], list(row["daily_returns"])
            if start is not None:
                picked = [i for i, day in enumerate(dates) if day >= start]
                dates, values = [dates[i] for i in picked], [values[i] for i in picked]
            out[g] = (dates, values)
        return out

    boot_settings = {key: int(value) if key != "confidence" else float(value) for key, value in BOOT.items()}
    contrasts: dict[str, Any] = {}
    pairs = (("model_vs_base", "model", "base"), ("model_vs_rule", "model", "rule"), ("paired_vs_model", "paired", "model"), ("rule_vs_base", "rule", "base"))
    for name, left, right in pairs:
        if left not in out_accounts or right not in out_accounts:
            continue
        for span, start in (("full", None), ("active", active_start), ("recent", recent_start)):
            block: dict[str, Any] = {}
            for metric in ("sharpe", "total_return"):
                block[metric] = ec._paired_boot(series(left, start), series(right, start), metric=metric, **boot_settings)
            contrasts[f"{name}_{span}"] = {"left": left, "right": right, "start": start, **block}

    buckets: dict[str, Any] = {}
    bucket_inputs = {g: group_results[g]["bucket_rows"] for g in groups}
    for k, label in enumerate(BUCKET_LABELS):
        lo, hi = BUCKET_EDGES[k], BUCKET_EDGES[k + 1]
        per_group: dict[str, Any] = {}
        for g in groups:
            picked = [row for row in bucket_inputs[g] if lo <= row["estimate_y_bp"] < hi]
            ys = np.asarray([row["actual_y_bp"] for row in picked], dtype=np.float64)
            per_group[g] = {
                "n": int(ys.size), "mean_actual_y_bp": float(ys.mean()) if ys.size else None, "median_actual_y_bp": float(np.median(ys)) if ys.size else None,
                "sum_actual_y_bp": float(ys.sum()) if ys.size else 0.0, "share_negative": float((ys < 0.0).mean()) if ys.size else None,
            }
        buckets[label] = {
            "lo": None if not math.isfinite(lo) else lo, "hi": None if not math.isfinite(hi) else hi, "groups": per_group,
            "median": {key: _median_stats([per_group[g][key] for g in groups]) for key in BUCKET_KEYS},
        }

    rej = {g: group_results[g]["rejections"] for g in groups}
    rejection_analysis: dict[str, Any] = {
        "per_group": {g: _rej_stats(rej[g]) for g in groups},
        "median": {
            key: _median_stats([_rej_stats(rej[g])[key] for g in groups])
            for key in ("n_rejected", "n_actual_profitable", "n_actual_losing", "sum_actual_y_bp", "mean_actual_y_bp", "price_plus_funding_bp", "fee_diff_bp")
        },
        "long": {"n": _median_stats([_rej_stats(rej[g])["long"]["n"] for g in groups]),
                 "sum_actual_y_bp": _median_stats([_rej_stats(rej[g])["long"]["sum_actual_y_bp"] for g in groups])},
        "short": {"n": _median_stats([_rej_stats(rej[g])["short"]["n"] for g in groups]),
                  "sum_actual_y_bp": _median_stats([_rej_stats(rej[g])["short"]["sum_actual_y_bp"] for g in groups])},
        "max_identity_error_bp": max(_rej_stats(rej[g])["max_identity_error_bp"] for g in groups),
        "max_decomp_residual_bp": max(_rej_stats(rej[g])["max_decomp_residual_bp"] for g in groups),
    }

    forced: dict[str, Any] = {}
    for g in groups:
        m3, m1 = group_results[g]["accounts"]["model"]["review"], group_results[g]["accounts"]["base"]["review"]
        c3, c1 = group_results[g]["accounts"]["model"]["counts"], group_results[g]["accounts"]["base"]["counts"]
        forced[g] = {
            "n_risk_reduce_delta": float(m3.get("n_risk_reduce", 0.0) - m1.get("n_risk_reduce", 0.0)),
            "n_review_forced_delta": float(m3.get("n_review_forced", 0.0) - m1.get("n_review_forced", 0.0)),
            "n_exit_pool_delta": int(c3.get("n_exit_pool", 0) - c1.get("n_exit_pool", 0)),
            "n_stale_closes_delta": int(c3.get("n_stale_closes", 0) - c1.get("n_stale_closes", 0)),
        }
    forced["median"] = {key: _median_stats([forced[g][key] for g in groups]) for key in forced[groups[0]]} if groups else {}

    training = {
        "groups": {
            g: [{"fold": f["fold"], "n_samples": f.get("n_samples"), "n_train_days": f.get("n_train_days"),
                 "weight_norm": f.get("weight_norm"), "intercept": f.get("intercept"), "weights": f.get("weights")} for f in group_results[g]["fits"]]
            for g in groups
        },
        "n_fits": {g: len(group_results[g]["fits"]) for g in groups},
    }
    verdict = p2_verdict(contrasts, out_accounts, rejection_analysis)
    return {
        "accounts": out_accounts, "bootstrap": contrasts, "buckets": buckets, "rejections": rejection_analysis, "forced_changes": forced,
        "training": training, "verdict": verdict, "bootstrap_settings": boot_settings,
        "warmup_equal": all(bool(group_results[g].get("warmup_equal", False)) for g in groups),
        "max_identity_error": max(float(group_results[g]["accounts"][c]["identity_error"] or 0.0) for g in groups for c in group_results[g]["accounts"]),
    }


def accounts_of(group_results: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    codes = next(iter(group_results.values()))["accounts"]
    return tuple(code for code in ACCOUNTS if code in codes) + tuple(code for code in codes if code not in ACCOUNTS)


def _stable(full: Mapping[str, Mapping[str, Any]], recent_diff: Mapping[str, float | None]) -> dict[str, Any]:
    """「稳定改善」判定（登记第 5 节）：全期净夏普差与累计净收益差的 90% 区间下界都 > 0，且近 10 折两项点估计都不退步；
    两项全期区间上界都 < 0 为「稳定退步」；否则「证据不足」。"""
    def low(metric: str) -> bool:
        block = full[metric]
        return block["ci_low"] is not None and block["ci_low"] > 0.0

    def high_below(metric: str) -> bool:
        block = full[metric]
        return block["ci_high"] is not None and block["ci_high"] < 0.0

    both_low = low("sharpe") and low("total_return")
    both_down = high_below("sharpe") and high_below("total_return")
    recent_ok = all(v is not None and v >= 0.0 for v in recent_diff.values())
    if both_low and recent_ok:
        label, code = "稳定改善", "stable"
    elif both_low:
        label, code = "全期区间下界都高于 0，但近 10 折点估计退步——不叫稳定改善", "recent_worse"
    elif both_down:
        label, code = "稳定退步", "regression"
    else:
        label, code = "证据不足（区间跨 0）", "insufficient"
    return {"label": label, "code": code, "stable": code == "stable", "regression": code == "regression"}


def _val(block: Any, key: str) -> Any:
    item = block.get(key)
    return item.get("median") if isinstance(item, Mapping) else item


def p2_verdict(contrasts: Mapping[str, Any], accounts: Mapping[str, Any], rejections: Mapping[str, Any]) -> dict[str, Any]:
    """首页问题 ③ 的机械判读：主比较 ③ 对 ① 的全期与生效期；另报 ③ 对 ② 与配对 ④。

    * 主比较（③ 对 ①，全期）按「稳定改善 / 稳定退步 / 证据不足」称呼；
    * 「模型只是降低敞口或与简单规则无区别」：③ 相对 ① 的平均总敞口或持仓小时占比下降 ≥ 5%，或 ③ 对 ② 的两项全期区间均跨 0
      且 ③ 对 ① 不是稳定改善 —— 此时写「保留更简单方案」；否则写「模型拒单值得进入复核（仍不解封盲测集）」。"""
    full = contrasts.get("model_vs_base_full")
    active = contrasts.get("model_vs_base_active")
    recent_diff: dict[str, float | None] = {}
    for metric in ("sharpe", "total_return"):
        a = _val(accounts.get("model", {}).get("recent", {}).get("median", {}), metric)
        b = _val(accounts.get("base", {}).get("recent", {}).get("median", {}), metric)
        recent_diff[metric] = None if a is None or b is None else float(a) - float(b)
    stable = _stable(full, recent_diff) if full is not None else {"label": "无法判定", "code": "unknown", "stable": False, "regression": False}
    vs_rule = contrasts.get("model_vs_rule_full")
    rule_same = bool(vs_rule is not None and all(
        vs_rule[metric]["ci_low"] is not None and vs_rule[metric]["ci_low"] <= 0.0 <= vs_rule[metric]["ci_high"] for metric in ("sharpe", "total_return")
    ))
    m_med, b_med = accounts.get("model", {}).get("median", {}), accounts.get("base", {}).get("median", {})
    exp_change = hold_change = None
    if _val(m_med, "avg_gross_exposure") and _val(b_med, "avg_gross_exposure"):
        exp_change = float(_val(m_med, "avg_gross_exposure")) / float(_val(b_med, "avg_gross_exposure")) - 1.0
    if _val(m_med, "holding_share") and _val(b_med, "holding_share"):
        hold_change = float(_val(m_med, "holding_share")) / float(_val(b_med, "holding_share")) - 1.0
    lower_exposure = (exp_change is not None and exp_change <= -0.05) or (hold_change is not None and hold_change <= -0.05)
    vs_rule_worse = bool(vs_rule is not None and all(
        vs_rule[metric]["ci_high"] is not None and vs_rule[metric]["ci_high"] < 0.0 for metric in ("sharpe", "total_return")
    ))
    primary_point = None if full is None else full["sharpe"].get("point")
    primary_not_better = primary_point is not None and primary_point <= 0.0
    keep_simple = bool((not stable["stable"]) and (rule_same or vs_rule_worse or lower_exposure or primary_not_better))
    rejected = rejections.get("median", {})
    why = "与纯规则对照无显著区别" if rule_same else ("显著劣于纯规则对照" if vs_rule_worse else ("伴随暴露下降" if lower_exposure else "主比较点估计不高于原策略"))
    verdict = (
        f"主比较 ③ 对 ①（全期）：{stable['label']}；生效期（后 17 折）净夏普差 {_fmt_ci(active, 'sharpe')}、累计净收益差 {_fmt_ci(active, 'total_return')}；"
        f"③ 对 ② 全期净夏普差 {_fmt_ci(vs_rule, 'sharpe')}、累计净收益差 {_fmt_ci(vs_rule, 'total_return')}。被拒候选共 {_fmt_med(rejected.get('n_rejected'))} 笔"
        f"（中位，跨组），其中真实盈利单 {_fmt_med(rejected.get('n_actual_profitable'))} 笔、亏损单 {_fmt_med(rejected.get('n_actual_losing'))} 笔；"
        f"真实增量合计（中位）{_fmt_med(rejected.get('sum_actual_y_bp'))} bp（正 = 拒绝的是正增量、错失机会）。"
        + (f"保留更简单方案（无拒单原策略或纯规则对照）：{why}。" if keep_simple else "模型拒单值得进入复核（封存盲测集照旧封存，不等于提名）。")
    )
    return {
        "primary_full": stable, "recent_point_diff": recent_diff, "rule_same_insufficient": rule_same, "vs_rule_worse": vs_rule_worse,
        "lower_exposure": lower_exposure, "exposure_change": exp_change, "holding_share_change": hold_change, "keep_simple": keep_simple, "text": verdict,
    }


def _fmt_ci(block: Mapping[str, Any] | None, metric: str) -> str:
    if block is None:
        return "-"
    item = block[metric]
    point, low, high = item.get("point"), item.get("ci_low"), item.get("ci_high")
    if point is None:
        return "-"
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]" if low is not None and high is not None else f"{point:+.3f}"


def _fmt_med(item: Mapping[str, Any] | None) -> str:
    if not item or item.get("median") is None:
        return "-"
    return f"{item['median']:.3g} [{item['min']:.3g}, {item['max']:.3g}]"


__all__ = [
    "ACCOUNTS", "ACCOUNT_LABELS", "BUCKET_EDGES", "BUCKET_KEYS", "BUCKET_LABELS", "FEATURE_NAMES", "HORIZON_HOURS", "MAX_REJECTS_PER_DAY",
    "MODEL_RULE", "N_FEATURES", "PAIRED_RULE", "RIDGE_LAMBDA", "RULE_HISTORY_DAYS", "RULE_QUANTILE", "RULE_RULE", "STAGE", "TOL", "WARMUP_FOLDS",
    "account_weights", "accounts_of", "candidate_features", "choose_reject_model", "choose_weakest", "day_probe", "evaluate_p2", "fit_ridge",
    "p2_verdict", "predict_ridge", "replay_group", "rule_should_reject", "run_day", "summarize_account",
]
