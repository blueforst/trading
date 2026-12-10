"""【锁定裁判层】Top-K 多空目标权重（docs/PHASE1_SPEC.md 3.5）。

在调仓截面 t、于可交易币池 ``U_t`` 中按预测分数降序排名：做多前 ``k``（默认 10）、做空后 ``k``，
Dollar-Neutral（多头合计 ``+long_gross``、空头合计 ``-short_gross``，默认 ±0.5，总名义 1.0×）。

* **换手抑制缓冲（Buffer）**：``enter_k=10, exit_k=15``——进入前 10 才开仓，跌出前 15 才平仓；空头对称。
  已持有但已不在可交易 / 可执行集合里的合约强制平仓。
* **权重模式**：``equal`` 等权；``inv_vol`` 按 ``1 / sigma_vol`` 加权并施加单币绝对权重上限 ``max_abs_weight``。
* **不调仓**：可交易且可执行的合约数不足 ``min_universe`` 时（如全市场停摆小时），该截面不调仓、
  延续持仓；权重行不输出，由回测账本按漂移权重结转。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class PortfolioParams:
    k: int = 10
    enter_k: int = 10
    exit_k: int = 15
    weighting: str = "equal"  # equal | inv_vol
    max_abs_weight: float = 0.10
    long_gross: float = 0.5
    short_gross: float = 0.5
    min_universe: int = 20  # 可交易且可执行的合约数不足时，本次不调仓

    def __post_init__(self) -> None:
        if min(self.k, self.enter_k, self.exit_k, self.min_universe) < 1:
            raise ValueError("k / enter_k / exit_k / min_universe 必须 >= 1")
        if self.weighting not in ("equal", "inv_vol"):
            raise ValueError(f"weighting 必须是 equal 或 inv_vol，得到 {self.weighting!r}")
        if not 0.0 < self.max_abs_weight <= 1.0:
            raise ValueError("max_abs_weight 必须在 (0, 1] 内")
        if self.long_gross < 0 or self.short_gross < 0:
            raise ValueError("多空总权重必须 >= 0")


@dataclass(frozen=True)
class PortfolioTargets:
    weights: pl.DataFrame  # timestamp, symbol, weight, side（只含发生调仓的截面，权重非零）
    log: pl.DataFrame  # timestamp, n_eligible, n_long, n_short, rebalanced（每个截面一行）


def cap_weights(raw: np.ndarray, gross: float, cap: float) -> np.ndarray:
    """把正数向量 ``raw`` 归一化成总和为 ``gross`` 的权重，并施加单币上限 ``cap``。

    触顶的合约取 ``cap``，剩余预算按 ``raw`` 的比例分摊给未触顶者，重复直到不再有合约超限；
    合约数 × cap 不足以达到 ``gross`` 时全部取 ``cap``。
    """
    raw = np.asarray(raw, dtype=float)
    if raw.size == 0 or not np.all(np.isfinite(raw)) or raw.sum() <= 0:
        raise ValueError("raw 必须是非空正数向量")
    w = gross * raw / raw.sum()
    for _ in range(raw.size):
        over = w > cap + 1e-15
        free = ~over
        if not over.any() or not free.any():
            break
        budget = gross - cap * over.sum()
        w = np.where(over, cap, 0.0)
        w[free] = budget * raw[free] / raw[free].sum()
    return w


def _equal_weights(n: int, gross: float) -> np.ndarray:
    return np.full(n, gross / n) if n else np.array([], dtype=float)


def select_side(rank: dict[str, int], held: set[str], k: int, enter_k: int, exit_k: int, blocked: set[str]) -> list[str]:
    """单侧（多头或空头）的 Buffer 选币，``rank`` 为该侧名次（1 = 该侧最优），返回按名次排序的合约。

    * 已持有（且仍在候选里）：名次跌出 ``exit_k`` 才平仓；
    * 未持有：名次进入前 ``enter_k`` 才可开仓，补足到 ``k`` 个；
    * ``blocked`` 为对手侧当前持有的合约（不可同一次调仓里既保留多头又开空头）。
    """
    keep = sorted((s for s in held if s in rank and rank[s] <= exit_k), key=rank.__getitem__)
    n_open = max(0, k - len(keep))
    enter = sorted(
        (s for s, r in rank.items() if s not in held and s not in blocked and r <= enter_k),
        key=rank.__getitem__,
    )
    return keep + enter[:n_open]


def build_target_weights(scores: pl.DataFrame, params: PortfolioParams) -> PortfolioTargets:
    """根据样本外预测分数逐截面生成目标权重（按时间顺序推进，Buffer 状态跨截面延续）。

    Args:
        scores: 每个调仓截面的预测结果，需含 ``timestamp``、``symbol``、``score``、``tradable``、
            ``exec_ok``（该合约本期可以建仓和平仓，即执行收益率有效）；``inv_vol`` 模式还需要 ``sigma_vol``。

    Returns:
        ``weights``：发生调仓的截面上的非零目标权重 ``(timestamp, symbol, weight, side)``；
        ``log``：每个截面的可交易合约数、多空数量与是否调仓。
    """
    required = {"timestamp", "symbol", "score", "tradable", "exec_ok"}
    if missing := required - set(scores.columns):
        raise ValueError(f"scores 缺少列: {sorted(missing)}")
    if params.weighting == "inv_vol" and "sigma_vol" not in scores.columns:
        raise ValueError("inv_vol 模式需要 sigma_vol 列")

    weight_rows: list[tuple] = []
    log_rows: list[tuple] = []
    held_long: set[str] = set()
    held_short: set[str] = set()
    for (ts,), part in scores.sort(["timestamp", "symbol"]).group_by("timestamp", maintain_order=True):
        eligible = part.filter(
            pl.col("tradable") & pl.col("exec_ok") & pl.col("score").is_not_null() & pl.col("score").is_finite()
        )
        if params.weighting == "inv_vol":
            eligible = eligible.filter((pl.col("sigma_vol") > 0) & pl.col("sigma_vol").is_finite())
        n = eligible.height
        if n < params.min_universe:
            log_rows.append((ts, n, 0, 0, False))
            continue
        # 名次：同分按合约符号排序，保证确定性
        top = eligible.sort(["score", "symbol"], descending=[True, False])
        rank_top = {s: i + 1 for i, s in enumerate(top["symbol"])}
        bottom = eligible.sort(["score", "symbol"], descending=[False, True])
        rank_bottom = {s: i + 1 for i, s in enumerate(bottom["symbol"])}
        k = min(params.k, n // 2)
        longs = select_side(rank_top, held_long, k, params.enter_k, params.exit_k, held_short)
        shorts = select_side(rank_bottom, held_short, k, params.enter_k, params.exit_k, held_long)
        if params.weighting == "inv_vol":
            inverse_vol = {s: 1.0 / float(v) for s, v in zip(eligible["symbol"], eligible["sigma_vol"])}
            w_long = cap_weights(np.array([inverse_vol[s] for s in longs]), params.long_gross, params.max_abs_weight)
            w_short = cap_weights(np.array([inverse_vol[s] for s in shorts]), params.short_gross, params.max_abs_weight)
        else:
            w_long = _equal_weights(len(longs), params.long_gross)
            w_short = _equal_weights(len(shorts), params.short_gross)
        weight_rows.extend((ts, s, float(w), 1) for s, w in zip(longs, w_long))
        weight_rows.extend((ts, s, float(-w), -1) for s, w in zip(shorts, w_short))
        log_rows.append((ts, n, len(longs), len(shorts), True))
        held_long, held_short = set(longs), set(shorts)

    schema = {"timestamp": scores.schema["timestamp"], "symbol": pl.String, "weight": pl.Float64, "side": pl.Int8}
    weights = (
        pl.DataFrame(weight_rows, schema=schema, orient="row").sort(["timestamp", "symbol"])
        if weight_rows
        else pl.DataFrame(schema=schema)
    )
    log = pl.DataFrame(
        log_rows,
        orient="row",
        schema={
            "timestamp": scores.schema["timestamp"],
            "n_eligible": pl.UInt32,
            "n_long": pl.UInt32,
            "n_short": pl.UInt32,
            "rebalanced": pl.Boolean,
        },
    )
    return PortfolioTargets(weights=weights, log=log)
