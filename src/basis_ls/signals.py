"""【CS_BASIS · 信号】永续截面资金费与期现基差两个横截面因子（docs/PHASE15A_CS_BASIS_SPEC.md 第 3 节）。

全部信号在决策时点 ``t`` **严格只用已闭合窗口 ``[t − 168h, t − 1h]``**（绝不读取 ``t`` 及之后的任何字段）：

* 资金费因子（反向：低费率得正分）``f_fund(t, i) = − Σ funding_rate[t − 72h .. t − 1h]``；求和只看有效 K 线槽位
  （缺线槽位的资金费率按 0 计，与全仓库账本的「结算小时 K 线无效则没有结算」同一规则）；
* 期现基差因子（反向：深度贴水得正分）``f_basis(t, i) = − mean(premium_close[t − 24h .. t − 1h])``；窗口内有效小时不足
  ``basis_min_valid_bars`` 时记 NaN；
* 单时间戳 ``t`` 内：对当月 Top-20 池内该因子有效的合约做截面 Winsorize（``[5%, 95%]``，线性插值分位）后计算截面 Z-score
  （样本标准差 ``ddof = 1``；成员不足 2 个或标准差不超过 ``std_floor`` 的退化截面记 NaN）；
* 等权复合 ``score = 0.5 z_fund + 0.5 z_basis``：某合约只有一个因子有效时按剩余权重归一（退化为非空项），两个都缺记 NaN；
* ``|S_t| < min_members``（有效得分合约数不足 6）的时点不进入状态机（跳过新开仓，已有持仓顺延）。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 规格书里基差因子的窗口是 24 小时，却写「有效小时 ``< 48`` 记 NaN」——24 小时的窗口最多只有 24 个有效小时，按字面该因子恒为 NaN。
   工程侧按**等比例**口径落地：``basis_min_valid_bars = 16``（24 × 2/3，与「72 小时窗口至少 48 个有效小时」同一比例）。
   该常数写在配置里（``signals.basis_min_valid_bars``），研发团队另有裁定只改配置、不动代码；
2. 「20 日已实现日波动率」= 最近 480 个小时槽位上有效 1H 对数收益的样本标准差（``ddof = 1``）× ``sqrt(24)``（与独立 AI 线
   「过去 72h 有效 1H 对数收益标准差 × sqrt(24)」同一算式，只换窗口），有效收益不足 2 个时记 NaN；截断 ``[0.01, 0.30]`` 在定仓时做；
3. 资金费窗口 ``[t − 72h, t − 1h]`` 与基差窗口 ``[t − 24h, t − 1h]`` 都落在 ``[t − 168h, t − 1h]`` 之内。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .universe import HOUR, AuxPanel, DensePanel

FUNDING, BASIS = "funding", "basis"
FACTOR_LABELS: dict[str, str] = {FUNDING: "资金费", BASIS: "期现基差"}
MAX_WINDOW_BARS = 168  # 规格书：信号只用 [t − 168h, t − 1h]
MIN_FACTOR_MEMBERS = 2  # 单时间戳 Winsorize + Z-score 至少 2 个有效成员
BASIS_MIN_VALID_BARS = 16  # 口径说明 1：24 小时窗口至少 16 个有效小时（2/3）
HOURS_PER_DAY = 24


@dataclass(frozen=True)
class SignalParams:
    """信号的事前锁定常数（规格书 3；全部来自配置，不提供任何调参入口）。"""

    factors: tuple[str, ...] = (FUNDING, BASIS)  # 参与打分的因子（先后固定：funding → basis）
    weights: tuple[float, ...] = (0.5, 0.5)  # 与 factors 一一对应的等权
    funding_window_bars: int = 72
    basis_window_bars: int = 24
    basis_min_valid_bars: int = BASIS_MIN_VALID_BARS
    winsor: tuple[float, float] = (0.05, 0.95)
    min_members: int = 6
    vol_window_bars: int = 480
    std_floor: float = 1e-8
    signal_clock_hours: int = 24  # 信号表铺在哪个决策时钟上（24H 调仓 + 6 小时相位时是 4，72H 调仓 + 3 日历相位时是 24）

    def __post_init__(self) -> None:
        order = (FUNDING, BASIS)
        if not self.factors or len(set(self.factors)) != len(self.factors) or set(self.factors) - set(order):
            raise ValueError(f"factors 必须是 {order} 的非空子集（不重复），得到 {list(self.factors)!r}")
        if len(self.weights) != len(self.factors) or min(self.weights) <= 0.0:
            raise ValueError("weights 必须与 factors 一一对应且全部 > 0")
        if not math.isclose(math.fsum(self.weights), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"weights 之和必须是 1，得到 {math.fsum(self.weights)!r}")
        windows = (self.funding_window_bars, self.basis_window_bars)
        if min(windows) < 1 or max(*windows, MAX_WINDOW_BARS) > MAX_WINDOW_BARS:
            raise ValueError(f"两个因子窗口都必须落在 [1, {MAX_WINDOW_BARS}] 内，得到 {windows}")
        if not 1 <= self.vol_window_bars <= 30 * HOURS_PER_DAY:
            raise ValueError("vol_window_bars 必须落在 [1, 720]（至多 30 天）内")
        if not 1 <= self.basis_min_valid_bars <= self.basis_window_bars:
            raise ValueError("basis_min_valid_bars 必须落在 [1, basis_window_bars] 内")
        if not 0.0 <= self.winsor[0] < self.winsor[1] <= 1.0:
            raise ValueError("winsor 必须满足 0 <= 下分位 < 上分位 <= 1")
        if self.min_members < MIN_FACTOR_MEMBERS:
            raise ValueError(f"min_members 必须 >= {MIN_FACTOR_MEMBERS}")
        if self.vol_window_bars % HOURS_PER_DAY or self.signal_clock_hours < 1 or HOURS_PER_DAY % self.signal_clock_hours:
            raise ValueError("vol_window_bars 必须是整日数的小时数，signal_clock_hours 必须能整除 24 小时")


# --------------------------------------------------------------------------------------
# 单币因子（只用 [hour − window, hour) 的槽位；前缀和保证 t 之后的任何数据都不进入）
# --------------------------------------------------------------------------------------
def _window_total(cum: np.ndarray, sym: np.ndarray, hour: np.ndarray, window: int) -> np.ndarray:
    """``cum`` 是逐合约的逐小时前缀和；返回各行 ``(sym, hour)`` 在 ``[hour − window, hour)`` 上的和（面板起点之前按 0 计）。"""
    hi = hour - 1
    lo = hour - window
    return cum[sym, hi] - np.where(lo >= 1, cum[sym, np.maximum(lo - 1, 0)], 0.0)


def funding_factor(dense: DensePanel, sym: np.ndarray, hour: np.ndarray, window: int) -> np.ndarray:
    """``f_fund = − Σ funding_rate[t − window .. t − 1h]``（资金费率在无效槽位与有效 K 线的 NaN 上都按 0 计）。"""
    return -_window_total(dense.cum_funding, sym, hour, window)


def _aux_parts(aux: AuxPanel) -> tuple[np.ndarray, np.ndarray]:
    """扩展面板溢价列的 ``(取值前缀和, 有效个数前缀和)``。"""
    finite = np.isfinite(aux.premium_close)
    return np.cumsum(np.where(finite, aux.premium_close, 0.0), axis=1), np.cumsum(finite, axis=1)


def basis_factor(aux: AuxPanel, sym: np.ndarray, hour: np.ndarray, window: int, min_valid: int) -> np.ndarray:
    """``f_basis = − mean(premium_close[t − window .. t − 1h])``；窗口内有效小时不足 ``min_valid`` 时记 NaN。"""
    cum_v, cum_n = _aux_parts(aux)
    total, count = _window_total(cum_v, sym, hour, window), _window_total(cum_n, sym, hour, window)
    with np.errstate(invalid="ignore"):
        return np.where(count >= min_valid, -total / np.maximum(count, 1.0), np.nan)


def _return_parts(dense: DensePanel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐合约 1H 对数收益 ``r_h = log(close[h] / close[h − 1])``（两根都有效才计入）的 ``(和, 平方和, 个数)`` 前缀和。

    第 ``k`` 个收益（下标 ``k``）对应 K 线 ``k + 1`` 对 ``k``，在 K 线 ``k + 1`` 闭合后才已知。
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        log_close = np.where(dense.valid, np.log(dense.close), np.nan)
        both = dense.valid[:, 1:] & dense.valid[:, :-1]
        r = np.where(both, log_close[:, 1:] - log_close[:, :-1], 0.0)
    return np.cumsum(r, axis=1), np.cumsum(r * r, axis=1), np.cumsum(both, axis=1)


def realized_vol(dense: DensePanel, sym: np.ndarray, hour: np.ndarray, window: int) -> np.ndarray:
    """最近 ``window`` 个小时 ``[hour − window, hour)`` 内已闭合 1H 收益的日波动（样本标准差 × sqrt(24)，不截断）；不足 2 个有效收益记 NaN。"""
    cum_r, cum_r2, cum_n = _return_parts(dense)
    hi = hour - 2  # 最晚可用的收益是 K 线 hour − 1 的收益（下标 hour − 2）
    lo = hour - window - 1

    def total(cum: np.ndarray) -> np.ndarray:
        return cum[sym, np.maximum(hi, 0)] - np.where(lo >= 1, cum[sym, np.maximum(lo - 1, 0)], 0.0)

    total, total_sq, count = total(cum_r), total(cum_r2), total(cum_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = np.where(count >= 2, (total_sq - total * total / np.maximum(count, 1.0)) / np.maximum(count - 1.0, 1.0), np.nan)
        return np.sqrt(np.maximum(variance, 0.0)) * math.sqrt(float(HOURS_PER_DAY))


# --------------------------------------------------------------------------------------
# 单时间戳横截面标准化与复合
# --------------------------------------------------------------------------------------
def _blocks(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    """按决策时点升序排列的样本里，每个时点的 ``[起, 止)`` 行区间。"""
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    return list(zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True))


def cs_winsor_zscore(values: np.ndarray, hour_idx: np.ndarray, winsor: tuple[float, float] = (0.05, 0.95), *, std_floor: float = 1e-8) -> np.ndarray:
    """同一决策时点内：对取值有限的成员做截面 Winsorize（线性插值分位）后计算 Z-score ``z = (x̃ − mean) / std(ddof=1)``。

    成员不足 :data:`MIN_FACTOR_MEMBERS` 个或截断后的样本标准差不超过 ``std_floor``（退化截面）时，该时点全部记 NaN。
    只用同一时刻的成员，绝不跨时间戳汇总。
    """
    values, hour_idx = np.asarray(values, dtype=np.float64), np.asarray(hour_idx)
    out = np.full(values.shape, np.nan)
    for start, stop in _blocks(hour_idx):
        picked = np.flatnonzero(np.isfinite(values[start:stop]))
        if picked.size < MIN_FACTOR_MEMBERS:
            continue
        x = values[start + picked]
        x = np.clip(x, float(np.quantile(x, winsor[0])), float(np.quantile(x, winsor[1])))
        mean = math.fsum(x.tolist()) / x.size
        std = math.sqrt(math.fsum(((x - mean) ** 2).tolist()) / (x.size - 1))
        if std > std_floor:
            out[start + picked] = (x - mean) / std
    return out


def composite_score(z_scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """按权重合成若干 Z-score：缺项时按剩余权重归一（退化为非空项）；全部缺项记 NaN。"""
    names = list(z_scores)
    available = {name: np.isfinite(np.asarray(z_scores[name], dtype=np.float64)) for name in names}
    numerator = np.zeros(len(z_scores[names[0]]))
    denominator = np.zeros_like(numerator)
    for name in names:
        z = np.where(available[name], np.asarray(z_scores[name], dtype=np.float64), 0.0)
        numerator += weights[name] * z
        denominator += weights[name] * available[name].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0.0, numerator / np.where(denominator > 0.0, denominator, 1.0), np.nan)


# --------------------------------------------------------------------------------------
# 信号表
# --------------------------------------------------------------------------------------
@dataclass
class SignalTable:
    """全部决策时点 × 当月币池成员的信号表（按时间、合约升序）。"""

    symbols: tuple[str, ...]
    start: datetime  # 稠密面板的第 0 小时
    hour_idx: np.ndarray  # [n] 决策时点在小时轴上的下标
    symbol_idx: np.ndarray  # [n] 合约在稠密面板里的下标
    score: np.ndarray  # [n] 复合得分（当期 |S_t| < min_members 时全部 NaN）
    sigma_day: np.ndarray  # [n] 20 日已实现日波动（未截断；不足 2 个有效收益为 NaN）
    z_scores: dict[str, np.ndarray]  # 各因子在单时间戳内的 Winsorize + Z-score（未参与的因子不在字典里）
    n_valid: np.ndarray  # [n] 所在决策时点上得分有效的合约数 |S_t|（门槛判定之前）
    month_idx: np.ndarray  # [n] 决策时点所在月份在 month_starts 里的下标
    month_starts: tuple[datetime, ...]

    @property
    def n(self) -> int:
        return int(self.hour_idx.size)

    def time_of(self, row: int) -> datetime:
        return self.start + int(self.hour_idx[row]) * HOUR

    def active(self, min_members: int) -> np.ndarray:
        """进入状态机的行：原始得分有限且所在时点 ``|S_t| >= min_members``。"""
        return np.isfinite(self.score)


def decision_clock(dense: DensePanel, first: datetime, last: datetime, clock_hours: int) -> np.ndarray:
    """``[first, last]`` 内落在 ``clock_hours`` 时钟上的决策时点（小时下标，升序）。"""
    clock = np.arange(dense.hour_index(first), dense.hour_index(last) + 1)
    return clock[((dense.start.hour + clock) % clock_hours) == 0]


def build_signals(
    dense: DensePanel, aux: AuxPanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, params: SignalParams,
) -> SignalTable:
    """``[first, last]`` 内每个决策时点 × 当月币池成员的因子、截面 Z-score、复合得分与已实现波动。

    行按决策时点、合约升序；每个时点的成员是**该时点所在月份**的币池（月初只用月初之前的历史因果构建）。
    ``|S_t| < params.min_members`` 的时点 ``score`` 全部记 NaN（因子 Z-score 仍保留在 ``z_scores`` 里，只作诊断）。
    """
    if aux.premium_close.shape != dense.valid.shape:
        raise ValueError("扩展面板与行情面板的合约顺序 / 小时轴不一致")
    stamps = tuple(sorted(pools))
    if not stamps:
        raise ValueError("币池为空：没有任何月初刷新时刻")
    clock = decision_clock(dense, first, last, params.signal_clock_hours)
    month_of = np.searchsorted(np.array([dense.hour_index(stamp) for stamp in stamps]), clock, side="right") - 1
    if clock.size and month_of.min() < 0:
        raise ValueError("币池没有覆盖到第一个决策时点所在的月份")
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    syms, hours, months = [], [], []
    for m, stamp in enumerate(stamps):
        rows = np.flatnonzero(month_of == m)
        members = [index_of[s] for s in pools[stamp] if s in index_of]
        if rows.size == 0 or not members:
            continue
        hours.append(np.repeat(clock[rows], len(members)))
        syms.append(np.tile(np.array(members, dtype=np.int64), rows.size))
        months.append(np.full(rows.size * len(members), m, dtype=np.int32))
    empty32, empty64 = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    if not hours:
        return SignalTable(dense.symbols, dense.start, empty64, empty32.astype(np.int32), np.array([]), np.array([]), {}, np.array([]), empty32.astype(np.int32), stamps)
    hour, sym = np.concatenate(hours), np.concatenate(syms)
    z_scores: dict[str, np.ndarray] = {}
    if FUNDING in params.factors:
        z_scores[FUNDING] = cs_winsor_zscore(funding_factor(dense, sym, hour, params.funding_window_bars), hour, params.winsor, std_floor=params.std_floor)
    if BASIS in params.factors:
        z_scores[BASIS] = cs_winsor_zscore(
            basis_factor(aux, sym, hour, params.basis_window_bars, params.basis_min_valid_bars), hour, params.winsor, std_floor=params.std_floor
        )
    weights = dict(zip(params.factors, params.weights, strict=True))
    score = composite_score(z_scores, weights)
    n_valid = np.zeros(hour.size, dtype=np.int64)
    for start, stop in _blocks(hour):
        n_valid[start:stop] = int(np.isfinite(score[start:stop]).sum())
    score = np.where(n_valid >= params.min_members, score, np.nan)
    sigma = realized_vol(dense, sym, hour, params.vol_window_bars)
    return SignalTable(
        symbols=dense.symbols, start=dense.start, hour_idx=hour, symbol_idx=sym.astype(np.int32), score=score, sigma_day=sigma,
        z_scores=z_scores, n_valid=n_valid, month_idx=np.concatenate(months), month_starts=stamps,
    )


__all__ = [
    "BASIS", "BASIS_MIN_VALID_BARS", "FACTOR_LABELS", "FUNDING", "HOURS_PER_DAY", "MAX_WINDOW_BARS", "MIN_FACTOR_MEMBERS", "SignalParams",
    "SignalTable", "basis_factor", "build_signals", "composite_score", "cs_winsor_zscore", "decision_clock", "funding_factor", "realized_vol",
]
