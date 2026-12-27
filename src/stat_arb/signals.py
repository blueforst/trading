"""【统计套利 · 信号】滚动 PCA 特征组合残差 Z-score（``pca_z``）、OU AR(1) 半衰期过滤 s-score（``pca_ou``）与
波动率调整 72H 特质反转基线（``vol_mr``）（docs/PHASE26_TASK_SPEC.md 第 3.2 节、登记口径 K26-9）。

决策时点 ``t`` 只读 ``[t − 168h, t − 1h]`` 的已闭合 K 线：

* **1H 对数收益**：相邻两根 K 线都有效才算一笔有效收益，截断到 ``±25%``；无效槽位记 NaN（列标准化的均值 / 标准差只在有效收益上估计，
  标准化之后无效槽位记 0）；窗口内有效 K 线不足 152 根的币不参与；
* **信号 A ``pca_z``**：列标准化 ``Z = (R − mean) / (std + 1e-8)``（总体标准差）→ 相关矩阵 ``Zᵀ Z / 168`` 的前 K 个特征组合
  ``F = Z V_K`` → 零截距 OLS ``β_j = (Fᵀ F)⁻¹ Fᵀ R_j``（在截断后的未标准化收益上）→ 累计特质偏离 ``X_u = Σ_{v <= u} ε_v`` →
  ``s_j = clip((X_167 − mean(X)) / (std(X, ddof=1) + 1e-8), −5, 5)``；
* **信号 B ``pca_ou``**：在 ``X`` 上拟合 ``X_u = a + b X_{u−1} + η_u``（带截距最小二乘）；仅当 ``0 < b < 1`` 且半衰期
  ``τ = −ln2 / ln b ∈ [6h, 72h]`` 时 ``s_j = clip((X_167 − a / (1 − b)) / (std(η) / sqrt(1 − b²) + 1e-8), −5, 5)``，否则 ``s_j = 0``（不开新仓）；
* **信号 C ``vol_mr``**：``r72_j`` = 最后 72h 的截断收益之和，减去在池币中位数后除以 168h 已实现波动 + ``1e-8``，再截面标准化；
* 截面去均值 ``z = s − mean(s)``（A / B 对参与币 / 过门控的币去均值）。``z`` 是偏离度：高 = 高估（做空侧）。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .universe import DensePanel, month_floor

KINDS: tuple[str, ...] = ("pca_z", "pca_ou", "vol_mr")
EPS = 1e-8
LN2 = math.log(2.0)


@dataclass(frozen=True)
class SignalParams:
    """三类信号的锁定常数（``docs/phase26_matrix.yaml`` ``track3_pca_statarb.signal_params``）。"""

    kind: str
    n_components: int | None = None
    window_hours: int = 168
    min_valid_bars: int = 152
    min_active_symbols: int = 6
    ret_clip: float = 0.25
    ou_halflife_hours: tuple[float, float] = (6.0, 72.0)
    s_clip: float = 5.0
    cs_demean: bool = True
    vol_window_hours: int = 72
    eps: float = EPS

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"信号类型只能是 {KINDS} 之一，得到 {self.kind!r}")
        if self.kind == "vol_mr":
            if self.n_components is not None:
                raise ValueError("vol_mr 不做矩阵分解，n_components 必须留空")
        elif self.n_components is None or int(self.n_components) < 1:
            raise ValueError(f"{self.kind} 需要给出 >= 1 的 n_components")
        if not 1 <= self.vol_window_hours <= self.window_hours or self.min_valid_bars < 2 or self.min_active_symbols < 2:
            raise ValueError("需要 1 <= vol_window_hours <= window_hours、min_valid_bars >= 2、min_active_symbols >= 2")
        if not 0.0 < self.ou_halflife_hours[0] <= self.ou_halflife_hours[1]:
            raise ValueError("OU 半衰期区间需要 0 < 下限 <= 上限")
        if self.ret_clip <= 0 or self.s_clip <= 0:
            raise ValueError("ret_clip 与 s_clip 必须 > 0")


@dataclass(frozen=True)
class SignalTable:
    """决策时点 × 合约的信号：``score`` 是偏离度 ``z``，``sigma_day`` 是 72h 已实现日波动（定仓用）；两者都有限的行才进状态机。"""

    hour_idx: np.ndarray
    symbol_idx: np.ndarray
    score: np.ndarray
    sigma_day: np.ndarray

    def __len__(self) -> int:
        return int(self.hour_idx.size)


def window_returns(close: np.ndarray, valid: np.ndarray, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """``close`` / ``valid`` 的形状是 ``[币, T + 1]``（小时 ``[t − T − 1, t − 1]`` 的 T + 1 根 K 线）→ ``(T × 币的截断 1H 对数收益, 未截断对数收益)``；
    相邻两根都有效才是有效收益，否则 NaN。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        both = valid[:, 1:] & valid[:, :-1]
        raw = np.where(both, np.log(close[:, 1:] / close[:, :-1]), np.nan).T
    return np.clip(raw, -abs(clip), abs(clip)), raw


def pca_residual_path(returns: np.ndarray, valid: np.ndarray, n_components: int, eps: float = EPS) -> np.ndarray:
    """零截距 OLS 的累计特质偏离路径 ``X``（``T × 币``）。``returns`` 是截断收益（无效槽位 NaN）、``valid`` 是有效位。"""
    count = valid.sum(axis=0)
    count = np.where(count > 0, count, 1)
    mean = np.where(valid, returns, 0.0).sum(axis=0) / count
    var = np.where(valid, (np.where(valid, returns, 0.0) - mean) ** 2, 0.0).sum(axis=0) / count
    std = np.sqrt(np.maximum(var, 0.0))
    z = np.where(valid, (returns - mean) / (std + eps), 0.0)
    corr = z.T @ z / z.shape[0]
    corr = (corr + corr.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    order = np.argsort(eigenvalues)[::-1][:n_components]
    factors = z @ eigenvectors[:, order]
    clipped = np.where(valid, returns, 0.0)
    beta = np.linalg.lstsq(factors, clipped, rcond=None)[0]  # (Fᵀ F)⁻¹ Fᵀ R：F 的列是正交特征组合，满秩时即正规方程的解
    return np.cumsum(clipped - factors @ beta, axis=0)


def pca_z_scores(path: np.ndarray, s_clip: float, eps: float = EPS) -> np.ndarray:
    """信号 A：末点累计特质偏离相对路径均值 / 样本标准差的 Z-score（``path`` 是 ``T × 币`` 的 ``X``）。"""
    mean = path.mean(axis=0)
    std = path.std(axis=0, ddof=1)
    return np.clip((path[-1] - mean) / (std + eps), -s_clip, s_clip)


def ou_fit(path: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐币在累计残差路径上拟合 ``X_u = a + b X_{u−1} + η_u``（带截距的最小二乘）。返回 ``(a, b, η 的样本标准差)``。"""
    x, y = path[1:], path[:-1]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    var_y = (yc * yc).sum(axis=0)
    cov = (xc * yc).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(var_y > 0.0, cov / np.where(var_y > 0.0, var_y, 1.0), np.nan)
    a = mx - b * my
    eta = x - a - b * y
    return a, b, eta.std(axis=0, ddof=1)


def ou_scores(path: np.ndarray, halflife_hours: tuple[float, float], s_clip: float, eps: float = EPS) -> tuple[np.ndarray, np.ndarray]:
    """信号 B：AR(1) 半衰期门控的平稳态 s-score。返回 ``(s, 过门控的位)``；没过门控的币 ``s = 0``。"""
    a, b, eta_std = ou_fit(path)
    with np.errstate(divide="ignore", invalid="ignore"):
        gated = (b > 0.0) & (b < 1.0)
        half_life = np.where(gated, -LN2 / np.log(np.where(gated, b, 0.5)), np.nan)
        gated &= (half_life >= halflife_hours[0]) & (half_life <= halflife_hours[1])
        mean_ou = np.where(gated, a / np.where(gated, 1.0 - b, 1.0), 0.0)
        sigma_eq = np.where(gated, eta_std / np.sqrt(np.where(gated, 1.0 - b * b, 1.0)), np.inf)
        score = np.where(gated, np.clip((path[-1] - mean_ou) / (sigma_eq + eps), -s_clip, s_clip), 0.0)
    return score, gated


def vol_mr_scores(returns: np.ndarray, valid: np.ndarray, vol_window: int, eps: float = EPS) -> np.ndarray:
    """信号 C：最后 ``vol_window`` 小时的截断收益之和减去截面中位数，除以全窗口已实现波动，再截面标准化（``returns`` 是 ``T × 币``）。"""
    tail = np.where(valid[-vol_window:], returns[-vol_window:], 0.0).sum(axis=0)
    count = valid.sum(axis=0)
    count = np.where(count > 1, count, 1)
    mean = np.where(valid, returns, 0.0).sum(axis=0) / count
    var = np.where(valid, (np.where(valid, returns, 0.0) - mean) ** 2, 0.0).sum(axis=0) / np.maximum(count - 1, 1)
    sigma = np.sqrt(np.maximum(var, 0.0))
    q = (tail - np.median(tail)) / (sigma + eps)
    return (q - q.mean()) / (q.std(ddof=1) + eps)


def demean(score: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """截面去均值：``mask`` 给出时只对参与币 / 过门控的币减去它们的均值，其余保持原值（没过门控的币保持 0，不开新仓）。"""
    out = np.array(score, dtype=np.float64, copy=True)
    picked = np.ones(score.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if picked.any():
        out[picked] = score[picked] - score[picked].mean()
    return out


def sigma_day_of(raw: np.ndarray, valid: np.ndarray, vol_window: int) -> np.ndarray:
    """定仓用的日波动：最后 ``vol_window`` 根有效 1H 对数收益的样本标准差 × sqrt(24)（不足 2 笔记 NaN）。``raw`` 是 ``币 × T`` 的未截断收益。"""
    tail = np.where(valid, raw, 0.0)[:, -vol_window:]
    count = valid[:, -vol_window:].sum(axis=1)
    count = np.where(count > 1, count, 1)
    mean = tail.sum(axis=1) / count
    var = np.where(valid[:, -vol_window:], (tail - mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(count - 1, 1)
    out = np.sqrt(np.maximum(var, 0.0)) * math.sqrt(24.0)
    return np.where(valid[:, -vol_window:].sum(axis=1) >= 2, out, np.nan)


def scores_at(close: np.ndarray, valid: np.ndarray, params: SignalParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一个决策时点、一组在池币的信号：``close`` / ``valid`` 是 ``[币, T + 1]``（小时 ``[t − T − 1, t − 1]``）。返回 ``(z, sigma_day, 参与位)``。"""
    bars = valid[:, 1:].sum(axis=1)  # 窗口 [t − T, t − 1] 内的有效 K 线数
    active = bars >= params.min_valid_bars
    z = np.zeros(close.shape[0])
    sigma = np.full(close.shape[0], np.nan)
    if active.sum() < params.min_active_symbols:
        return z, sigma, active
    clipped, raw = window_returns(close[active], valid[active], params.ret_clip)
    ok = np.isfinite(raw)
    if params.kind == "vol_mr":
        score = vol_mr_scores(clipped, ok, params.vol_window_hours, params.eps)
        picked = None
    else:
        path = pca_residual_path(clipped, ok, int(params.n_components), params.eps)
        if params.kind == "pca_z":
            score, picked = pca_z_scores(path, params.s_clip, params.eps), None
        else:
            score, picked = ou_scores(path, params.ou_halflife_hours, params.s_clip, params.eps)
    z[active] = demean(score, picked) if params.cs_demean else score
    sigma[active] = sigma_day_of(raw.T, ok.T, params.vol_window_hours)
    return z, sigma, active


def is_decision(now: datetime, decision_hours: int, phase: int = 0) -> bool:
    """``now`` 是否是决策点：``(UTC 小时 − 相位) mod decision_hours == 0``（24H 缺省每天 00 时，8H 缺省 {0, 8, 16} 时）。"""
    return (now.hour - int(phase)) % int(decision_hours) == 0


def sensitivity_phases(decision_hours: int) -> tuple[int, ...]:
    """相位敏感性要报的全部相位：24H 是 6 个 UTC 小时相位，8H 是 8 个网格平移（只描述、不挑最佳）。"""
    phases = {24: (0, 4, 8, 12, 16, 20), 8: tuple(range(8))}
    if int(decision_hours) not in phases:
        raise ValueError(f"decision_hours 只能是 {tuple(phases)} 之一，得到 {decision_hours!r}")
    return phases[int(decision_hours)]


def decision_hours_at(now: datetime, decision_hours: int, phases: Sequence[int]) -> bool:
    """``now`` 是否是 ``phases`` 里任一相位的决策点。"""
    return any(is_decision(now, decision_hours, phase) for phase in phases)


def build_signals(
    dense: DensePanel, pools: dict[datetime, list[str]], start: datetime, end: datetime, params: SignalParams, *, decision_hours: int, phases: Sequence[int] = (0,),
) -> SignalTable:
    """``[start, end]`` 的全部决策时点 × 当月币池合约的信号（每个时点只读 ``[t − 168h, t − 1h]``；在池币不足 6 个或有效柱不足的币不产生行）。

    ``phases`` 是要覆盖的决策相位（主回测的相位 0 与相位敏感性要报的全部相位）：信号依赖决策时点，平移决策时点必须另算。
    """
    window = params.window_hours
    i0, i1 = dense.hour_index(start), dense.hour_index(end)
    if i0 - window - 1 < 0:
        raise ValueError(f"决策起点 {start} 之前不足 {window + 1} 根 K 线：请把面板读取起点提前")
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    hour_idx: list[int] = []
    symbol_idx: list[int] = []
    score: list[float] = []
    sigma: list[float] = []
    for i in range(i0, i1 + 1):
        now = dense.time_of(i)
        if not decision_hours_at(now, decision_hours, phases):
            continue
        members = [index_of[symbol] for symbol in pools.get(month_floor(now), []) if symbol in index_of]
        if not members:
            continue
        z, sigma_day, active = scores_at(dense.close[members, i - window - 1 : i], dense.valid[members, i - window - 1 : i], params)
        for k in np.flatnonzero(active):
            hour_idx.append(i)
            symbol_idx.append(members[int(k)])
            score.append(float(z[k]))
            sigma.append(float(sigma_day[k]))
    return SignalTable(np.asarray(hour_idx, dtype=np.int64), np.asarray(symbol_idx, dtype=np.int64), np.asarray(score, dtype=np.float64), np.asarray(sigma, dtype=np.float64))


__all__ = [
    "EPS", "KINDS", "SignalParams", "SignalTable", "build_signals", "decision_hours_at", "demean", "is_decision", "ou_fit", "ou_scores", "pca_residual_path", "pca_z_scores",
    "scores_at", "sensitivity_phases", "sigma_day_of", "vol_mr_scores", "window_returns",
]
