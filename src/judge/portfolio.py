"""【锁定裁判层】Top-K 多空目标权重（docs/PHASE1_SPEC.md 3.5）。

在调仓截面 t、于可交易币池 ``U_t`` 中按预测分数降序排名：做多前 ``k``（默认 10）、做空后 ``k``，
Dollar-Neutral（多头合计 ``+long_gross``、空头合计 ``-short_gross``，默认 ±0.5，总名义 1.0×）。

* **换手抑制缓冲（Buffer）**：``enter_k=10, exit_k=15``——进入前 10 才开仓，跌出前 15 才平仓；空头对称。
  已持有但已不在可交易 / 可执行集合里的合约强制平仓。
* **权重模式**：``equal`` 等权；``inv_vol`` 按 ``1 / sigma_vol`` 加权并施加单币绝对权重上限 ``max_abs_weight``。
* **不调仓**：可交易且可执行的合约数不足 ``min_universe`` 时（如全市场停摆小时），该截面不调仓、
  延续持仓；权重行不输出，由回测账本按漂移权重结转。
* **可选信号时间平滑**（``score_ema_alpha < 1``，docs/PHASE1_V2_SPEC.md 1.2）：排名用的分数换成纯后视的指数
  平滑分数 ``s_ema_t = α s_t + (1 − α) s_ema_{t−1}``（首次出现或上一期缺失时取 ``s_t``）；缺省 ``1.0`` 即不平滑。
* **可选空头极端负费率保护**（``short_min_funding``，缺省 ``None`` 即不启用）：``funding_last``（截至 t 最近一次
  非零结算的资金费率）低于门槛的合约不**新开**空仓；已持有的空头仍按 ``exit_k`` 管理。
* **可选空头高波动保护**（``short_max_vol_rank``，缺省 ``None`` 即不启用，docs/PHASE3_V2_SPEC.md 第 2 节）：可交易池内
  ``sigma_vol`` 的截面百分位秩高于该阈值的合约同样不**新开**空仓（与负费率保护取并集）；已持有的空头仍按 ``exit_k`` 管理。
* **可选空头极值跳过**（``short_rank_skip``，缺省 ``0`` 即不启用）：预测分最低的前 ``short_rank_skip`` 名不进入空头候选
  排名——既不新开空仓，原先持有的也在本次调仓平仓；其后的第 1 名成为空头第 1 顺位。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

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
    score_ema_alpha: float = 1.0  # 信号时间平滑系数 (0, 1]；1.0 = 不平滑
    short_min_funding: float | None = None  # 空头新开仓的 funding_last 下限；None = 不过滤
    short_max_vol_rank: float | None = None  # 空头新开仓的 sigma_vol 截面百分位上限 (0, 1]；None = 不过滤
    short_rank_skip: int = 0  # 做空时跳过预测分最低的前多少名（不新开空仓，已持有的平仓）

    def __post_init__(self) -> None:
        if min(self.k, self.enter_k, self.exit_k, self.min_universe) < 1:
            raise ValueError("k / enter_k / exit_k / min_universe 必须 >= 1")
        if self.weighting not in ("equal", "inv_vol"):
            raise ValueError(f"weighting 必须是 equal 或 inv_vol，得到 {self.weighting!r}")
        if not 0.0 < self.max_abs_weight <= 1.0:
            raise ValueError("max_abs_weight 必须在 (0, 1] 内")
        if self.long_gross < 0 or self.short_gross < 0:
            raise ValueError("多空总权重必须 >= 0")
        if not 0.0 < self.score_ema_alpha <= 1.0:
            raise ValueError(f"score_ema_alpha 必须在 (0, 1] 内，得到 {self.score_ema_alpha}")
        if self.short_max_vol_rank is not None and not 0.0 < self.short_max_vol_rank <= 1.0:
            raise ValueError(f"short_max_vol_rank 必须在 (0, 1] 内，得到 {self.short_max_vol_rank}")
        if self.short_rank_skip < 0:
            raise ValueError(f"short_rank_skip 必须 >= 0，得到 {self.short_rank_skip}")


@dataclass(frozen=True)
class PortfolioTargets:
    weights: pl.DataFrame  # timestamp, symbol, weight, side（只含发生调仓的截面，权重非零）
    log: pl.DataFrame  # timestamp, n_eligible, n_long, n_short, rebalanced（每个截面一行）
    # 仅在启用信号平滑或空头保护时有内容：发生调仓的截面上每个可交易合约的原始分数、
    # 实际用于排名的分数（未平滑时即原始分数）与是否被禁止新开空仓
    rank_scores: pl.DataFrame | None = None


def cap_weights(raw: np.ndarray, gross: float, cap: float) -> np.ndarray:
    """把正数向量 ``raw`` 归一化成总和为 ``gross`` 的权重，并施加单币上限 ``cap``。

    触顶的合约取 ``cap``，剩余预算按 ``raw`` 的比例分摊给尚未触顶者，重复直到不再有合约超限；
    合约数 × cap 不足以达到 ``gross`` 时全部取 ``cap``。

    已经触顶的合约记入累积掩码 ``capped``，之后的轮次里不再参与分摊（水位法）。只看本轮的 ``w > cap`` 是不够的：
    上一轮被封顶的合约此时恰好等于 ``cap``、不再算超限，会被当成未触顶者重新分摊、再次超限，循环也就不收敛。
    """
    raw = np.asarray(raw, dtype=float)
    if raw.size == 0 or not np.all(np.isfinite(raw)) or raw.sum() <= 0:
        raise ValueError("raw 必须是非空正数向量")
    w = gross * raw / raw.sum()
    capped = np.zeros(raw.size, dtype=bool)
    for _ in range(raw.size):
        newly_over = ~capped & (w > cap + 1e-15)
        if not newly_over.any():
            break
        capped |= newly_over
        free = ~capped
        if not free.any():
            return np.full(raw.size, cap, dtype=float)  # 全部触顶：合约数 × cap 不足以达到 gross，每个都取 cap
        budget = gross - cap * capped.sum()
        w = np.where(capped, cap, 0.0)
        w[free] = budget * raw[free] / raw[free].sum()
    return w


def _equal_weights(n: int, gross: float) -> np.ndarray:
    return np.full(n, gross / n) if n else np.array([], dtype=float)


def _normalized_weights(raw: list[float], gross: float, cap: float) -> np.ndarray:
    """单侧权重：把 ``raw`` 归一化到 ``gross`` 并施加单币上限 ``cap``；该侧没有任何合约时返回空数组。"""
    return cap_weights(np.array(raw, dtype=float), gross, cap) if raw else np.array([], dtype=float)


def ema_update(prev: dict[str, float], scores: dict[str, float], alpha: float) -> dict[str, float]:
    """信号时间平滑的一步递推：``s_ema_t = α s_t + (1 − α) s_ema_{t−1}``。

    ``prev`` 为上一调仓截面的平滑分数；首次出现或上一期缺失的合约直接取本期分数 ``s_t``。
    """
    return {s: v if s not in prev else alpha * v + (1.0 - alpha) * prev[s] for s, v in scores.items()}


def select_side(
    rank: dict[str, int],
    held: set[str],
    k: int,
    enter_k: int,
    exit_k: int,
    blocked: set[str],
    no_enter: Collection[str] = frozenset(),
) -> list[str]:
    """单侧（多头或空头）的 Buffer 选币，``rank`` 为该侧名次（1 = 该侧最优），返回按名次排序的合约。

    * 已持有（且仍在候选里）：名次跌出 ``exit_k`` 才平仓；
    * 未持有：名次进入前 ``enter_k`` 才可开仓，补足到 ``k`` 个；
    * ``blocked`` 为对手侧当前持有的合约（不可同一次调仓里既保留多头又开空头）；
    * ``no_enter`` 为禁止**新开仓**的合约（如极端负费率合约不开空）；已持有者不受影响，仍按 ``exit_k`` 管理。
    """
    keep = sorted((s for s in held if s in rank and rank[s] <= exit_k), key=rank.__getitem__)
    n_open = max(0, k - len(keep))
    enter = sorted(
        (
            s
            for s, r in rank.items()
            if s not in held and s not in blocked and s not in no_enter and r <= enter_k
        ),
        key=rank.__getitem__,
    )
    return keep + enter[:n_open]


def build_target_weights(scores: pl.DataFrame, params: PortfolioParams) -> PortfolioTargets:
    """根据样本外预测分数逐截面生成目标权重（按时间顺序推进，Buffer 状态跨截面延续）。

    Args:
        scores: 每个调仓截面的预测结果，需含 ``timestamp``、``symbol``、``score``、``tradable``、
            ``exec_ok``（该合约本期可以建仓和平仓，即执行收益率有效）；``inv_vol`` 模式还需要 ``sigma_vol``；
            启用 ``short_min_funding`` 时还需要 ``funding_last``（严格截至 t 的最近一次非零结算资金费率，
            绝不能是未来的 ``funding_hold``），启用 ``short_max_vol_rank`` 时需要 ``sigma_vol``。

    Returns:
        ``weights``：发生调仓的截面上的非零目标权重 ``(timestamp, symbol, weight, side)``；
        ``log``：每个截面的可交易合约数、多空数量与是否调仓；
        ``rank_scores``：仅在启用信号平滑或空头保护时有内容（否则为 ``None``）——发生调仓的截面上每个
            可交易合约的 ``(score, rank_score, no_enter_short)``。
    """
    required = {"timestamp", "symbol", "score", "tradable", "exec_ok"}
    if missing := required - set(scores.columns):
        raise ValueError(f"scores 缺少列: {sorted(missing)}")
    if params.weighting == "inv_vol" and "sigma_vol" not in scores.columns:
        raise ValueError("inv_vol 模式需要 sigma_vol 列")
    guard = params.short_min_funding is not None
    if guard and "funding_last" not in scores.columns:
        raise ValueError("short_min_funding 需要 scores 含 funding_last 列（严格截至 t 的最近一次非零结算资金费率）")
    vol_guard = params.short_max_vol_rank is not None
    if vol_guard and "sigma_vol" not in scores.columns:
        raise ValueError("short_max_vol_rank 需要 scores 含 sigma_vol 列（截至 t 的后视波动率）")
    # 空头侧的候选可能被保护规则或极值跳过削到不足 k 个：此时单币权重仍一律不超过 max_abs_weight
    short_restricted = guard or vol_guard or params.short_rank_skip > 0
    smoothing = params.score_ema_alpha < 1.0
    rank_col = "_ema" if smoothing else "score"
    # 这些情形下另外输出逐截面的排名输入，便于核对与诊断
    diagnostics = smoothing or short_restricted

    weight_rows: list[tuple] = []
    log_rows: list[tuple] = []
    rank_rows: list[tuple] = []
    held_long: set[str] = set()
    held_short: set[str] = set()
    ema: dict[str, float] = {}  # 上一个调仓截面的平滑分数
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
        if smoothing:
            # 纯后视平滑：只用本期分数与上一个调仓截面的平滑分数（未调仓的截面不更新状态）；
            # 上一个截面没有分数的合约（首次出现 / 当时不可交易）本期重新起算
            ema = ema_update(
                ema, dict(zip(eligible["symbol"], eligible["score"], strict=True)), params.score_ema_alpha
            )
            eligible = eligible.with_columns(
                pl.Series(rank_col, [ema[s] for s in eligible["symbol"]], dtype=pl.Float64)
            )
        # 名次：同分按合约符号排序，保证确定性
        top = eligible.sort([rank_col, "symbol"], descending=[True, False])
        rank_top = {s: i + 1 for i, s in enumerate(top["symbol"])}
        bottom = eligible.sort([rank_col, "symbol"], descending=[False, True])
        # 空头名次：预测分最低的前 short_rank_skip 名不进入候选（不在 rank_bottom 里 → 不新开空仓，已持有的本次平仓），
        # 其后的第 1 名成为空头第 1 顺位
        bottom_candidates = bottom["symbol"][params.short_rank_skip :]
        rank_bottom = {s: i + 1 for i, s in enumerate(bottom_candidates)}
        k = min(params.k, n // 2)
        symbols = eligible["symbol"]
        banned = [False] * n
        if guard:  # 做空负费率合约要付息：极端负费率的合约不新开空仓（funding_last 缺失时不拦）
            banned = [f is not None and f < params.short_min_funding for f in eligible["funding_last"]]
        if vol_guard:
            # 截面内波动率百分位秩（升序，平均秩；分母是可交易候选数 n）高于阈值的最高波动合约不新开空仓；
            # sigma_vol 缺失时不拦。只用 t 时刻及之前的 sigma_vol，与 inv_vol 加权用的是同一列
            too_volatile = (eligible["sigma_vol"].rank(method="average") / n > params.short_max_vol_rank).fill_null(False)
            banned = [old or new for old, new in zip(banned, too_volatile.to_list(), strict=True)]
        no_enter_short = {s for s, flag in zip(symbols, banned, strict=True) if flag}
        longs = select_side(rank_top, held_long, k, params.enter_k, params.exit_k, held_short)
        shorts = select_side(rank_bottom, held_short, k, params.enter_k, params.exit_k, held_long, no_enter_short)
        if params.weighting == "inv_vol":
            inverse_vol = {s: 1.0 / float(v) for s, v in zip(eligible["symbol"], eligible["sigma_vol"])}
            w_long = _normalized_weights([inverse_vol[s] for s in longs], params.long_gross, params.max_abs_weight)
            w_short = _normalized_weights([inverse_vol[s] for s in shorts], params.short_gross, params.max_abs_weight)
        else:
            w_long = _equal_weights(len(longs), params.long_gross)
            w_short = _equal_weights(len(shorts), params.short_gross)
        if short_restricted:
            # 空头可能不足 k 个：仍以 short_gross 为目标（等权 / inv_vol 归一化），且单币权重一律不超过上限——
            # 合约数 × max_abs_weight 不足以达到 short_gross 时每个都取上限，空头合计随之不足 short_gross。
            # （inv_vol 下 cap_weights 已施加同一上限；等权下上限只在这里施加。）
            w_short = np.minimum(w_short, params.max_abs_weight)
        if diagnostics:
            rank_rows.extend(
                (ts, s, float(raw), float(ranked), flag)
                for s, raw, ranked, flag in zip(symbols, eligible["score"], eligible[rank_col], banned, strict=True)
            )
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
    rank_scores = None
    if diagnostics:
        rank_scores = pl.DataFrame(
            rank_rows,
            orient="row",
            schema={
                "timestamp": scores.schema["timestamp"],
                "symbol": pl.String,
                "score": pl.Float64,
                "rank_score": pl.Float64,
                "no_enter_short": pl.Boolean,
            },
        )
    return PortfolioTargets(weights=weights, log=log, rank_scores=rank_scores)
