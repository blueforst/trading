"""【RULE_EXP · 信号】三条候选机制的严格因果信号表（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md 第 1 节）。

决策时点 ``t``（一根 1H K 线的开盘时刻）上的信号**只用 ``t − 1h`` 及之前已闭合的数据**：4H 柱 ``b`` 由小时 ``[4b, 4b + 4)``
组成、在小时下标 ``4b + 4`` 处闭合；自然日 ``d`` 由小时 ``[24d, 24d + 24)`` 组成、在 ``24d + 24`` 处闭合。信号表只铺在
各自策略的决策时钟上，成员是该时点所在月份的币池。

* **SMART_LS**（4H 柱，每日 UTC 00 决策）：``div = ln(大户多空持仓比) − ln(全市场多空账户比)``，两个比值都取该柱最后一条有效
  小时记录；``div_z`` 是 ``div`` 在 ``[b − 179, b]`` 上的因果滚动 Z-score（样本标准差，有效柱不足 ``z_min_valid_bars`` 记 NaN）；
  ``oi_chg_24h = OI[b] / OI[b − 6] − 1 > 0`` 才允许开仓（OI 同样取柱内最后一条有效记录）；
* **RESID_MOM**（自然日，每日 UTC 00 决策）：日收益对 BTC 的 ``[d − 29, d]`` 因果滚动 OLS（带截距）β，``r_resid = r_i − β r_BTC``；
  ``mom_h = mean_h(r_resid) / std_h(r_resid)``（``h ∈ {7, 14}``，样本标准差），等权复合后在同一决策日的币池内去均值，
  另记上 / 下四分位（线性插值分位；有效成员不足 ``min_members`` 的时点全部 NaN）；
* **SQUEEZE**（4H 柱，每 4H 决策）：``ATR_20 / close`` 处于 ``[b − 179, b]`` 的最低 ``compression_quantile`` 分位（低波压缩）、
  ``close[b]`` 突破 ``[b − 20, b − 1]`` 的唐奇安通道、且 ``oi_chg_24h > 0``；另给出引擎做移动止损要用的 ``ATR_20`` 子网格。

低波压缩的判定用秩计数实现、与「线性插值 25% 分位」逐点等价：窗口内有效值 ``n`` 个、严格小于当期值的有 ``m`` 个时，
``x <= Q_q`` 当且仅当 ``m <= floor(q (n − 1))``。逆波动定仓用的 20 日已实现日波动 = 最近 480 个小时槽位上有效 1H 对数收益的
样本标准差 × ``sqrt(24)``（与 ``P13_BASE`` 同一算式，不截断）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from .world import HOUR, AuxPanel, DensePanel

SMART_LS, RESID_MOM, SQUEEZE = "smart_ls", "resid_mom", "squeeze"
KINDS: tuple[str, ...] = (SMART_LS, RESID_MOM, SQUEEZE)
KIND_LABELS: dict[str, str] = {SMART_LS: "筹码对手盘背离", RESID_MOM: "残差动量", SQUEEZE: "低波蓄势突破"}
HOURS_PER_DAY = 24
BAR_HOURS = 4


@dataclass(frozen=True)
class SignalParams:
    """三条机制的信号常数（全部来自配置；只读取与 ``kind`` 对应的那一组，不提供任何调参入口）。"""

    kind: str
    vol_window_bars: int = 480
    smart_z_window_bars: int = 180
    smart_z_min_valid_bars: int = 120
    oi_lookback_hours: int = 24
    beta_window_days: int = 30
    beta_min_obs: int = 20
    horizons_days: tuple[int, ...] = (7, 14)
    horizon_weights: tuple[float, ...] = (0.5, 0.5)
    min_members: int = 6
    entry_quantile: float = 0.25
    atr_bars: int = 20
    atr_min_valid_bars: int = 16
    compression_window_bars: int = 180
    compression_min_valid_bars: int = 120
    compression_quantile: float = 0.25
    channel_bars: int = 20
    channel_min_valid_bars: int = 16

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"strategy.kind 只能是 {KINDS} 之一，得到 {self.kind!r}")
        if self.vol_window_bars < 2:
            raise ValueError("vol_window_bars 必须 >= 2")
        for name in ("smart_z_min_valid_bars", "atr_min_valid_bars", "compression_min_valid_bars", "channel_min_valid_bars"):
            if getattr(self, name) < 2:
                raise ValueError(f"{name} 必须 >= 2")
        if not 2 <= self.smart_z_min_valid_bars <= self.smart_z_window_bars or not 2 <= self.compression_min_valid_bars <= self.compression_window_bars:
            raise ValueError("滚动 Z-score 与低波压缩窗口的有效柱下限必须落在 [2, 窗口] 内")
        if not 2 <= self.atr_min_valid_bars <= self.atr_bars or not 2 <= self.channel_min_valid_bars <= self.channel_bars:
            raise ValueError("ATR 与唐奇安通道的有效柱下限必须落在 [2, 窗口] 内")
        if self.oi_lookback_hours < BAR_HOURS or self.oi_lookback_hours % BAR_HOURS:
            raise ValueError(f"oi_lookback_hours 必须是 {BAR_HOURS} 的正整数倍")
        if self.beta_window_days < 3 or not 2 <= self.beta_min_obs <= self.beta_window_days:
            raise ValueError("beta_window_days 必须 >= 3 且 2 <= beta_min_obs <= beta_window_days")
        if len(self.horizons_days) != len(self.horizon_weights) or min(self.horizons_days) < 3:
            raise ValueError("horizons_days 与 horizon_weights 必须一一对应，且跨度 >= 3 天")
        if min(self.horizon_weights) <= 0 or not math.isclose(math.fsum(self.horizon_weights), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("horizon_weights 必须 > 0 且之和为 1")
        if self.min_members < 4 or not 0.0 < self.entry_quantile < 0.5:
            raise ValueError("min_members 必须 >= 4，entry_quantile 必须在 (0, 0.5) 内")
        if not 0.0 < self.compression_quantile < 0.5:
            raise ValueError("compression_quantile 必须在 (0, 0.5) 内")


# --------------------------------------------------------------------------------------
# 滚动统计与网格工具（全部只用当期及之前的数据）
# --------------------------------------------------------------------------------------
def _prefix(x: np.ndarray) -> np.ndarray:
    """沿时间轴的**不含自身**前缀和：``out[:, k] = Σ_{t < k} x[:, t]``（形状 ``[m, n + 1]``）。"""
    out = np.zeros((x.shape[0], x.shape[1] + 1), dtype=np.float64)
    np.cumsum(x, axis=1, out=out[:, 1:])
    return out


def rolling_stats(x: np.ndarray, window: int, min_valid: int) -> tuple[np.ndarray, np.ndarray]:
    """逐行滚动均值与样本标准差（``ddof = 1``）：窗口 ``[b − window + 1, b]``（含当期），窗口内有限值不足 ``min_valid`` 记 NaN。"""
    ok = np.isfinite(x)
    xs = np.where(ok, x, 0.0)
    lo = np.maximum(np.arange(x.shape[1]) - window + 1, 0)
    count, total, total_sq = (_prefix(a) for a in (ok.astype(np.float64), xs, xs * xs))
    count, total, total_sq = count[:, 1:] - count[:, lo], total[:, 1:] - total[:, lo], total_sq[:, 1:] - total_sq[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count >= min_valid, total / np.maximum(count, 1.0), np.nan)
        variance = np.where(count >= max(min_valid, 2), (total_sq - total * total / np.maximum(count, 1.0)) / np.maximum(count - 1.0, 1.0), np.nan)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def grid_of(arr: np.ndarray, width: int) -> np.ndarray:
    """``[m, n_hours]`` → ``[m, n_hours // width, width]``（丢掉末尾不足一根柱的小时）。"""
    n = arr.shape[1] // width
    return arr[:, : n * width].reshape(arr.shape[0], n, width)


def last_valid(block: np.ndarray) -> np.ndarray:
    """``[m, n, k]`` 沿最后一轴的最后一条有限记录 → ``[m, n]``（一条都没有记 NaN）。"""
    rev = block[:, :, ::-1]
    ok = np.isfinite(rev)
    out = np.take_along_axis(rev, ok.argmax(axis=2)[:, :, None], axis=2)[:, :, 0]
    return np.where(ok.any(axis=2), out, np.nan)


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """逐柱真实波幅 ``max(high − low, |high − prev_close|, |low − prev_close|)``；当期或前一根柱无效时记 NaN。"""
    prev = np.concatenate((np.full((high.shape[0], 1), np.nan), close[:, :-1]), axis=1)
    with np.errstate(invalid="ignore"):
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return np.where(np.isfinite(tr), tr, np.nan)


def realized_vol(close: np.ndarray, valid: np.ndarray, member: np.ndarray, hour: np.ndarray, window: int = 480) -> np.ndarray:
    """20 日已实现日波动：``close / valid`` 是成员子网格 ``[m, n_hours]``；返回各行 ``(member, hour)`` 在 ``[hour − window, hour)`` 内已闭合
    1H 对数收益的样本标准差 × ``sqrt(24)``（有效收益不足 2 个记 NaN，不截断）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        log_close = np.where(valid, np.log(close), np.nan)
        both = valid[:, 1:] & valid[:, :-1]
        r = np.where(both, log_close[:, 1:] - log_close[:, :-1], 0.0)
    cum_r, cum_r2, cum_n = _prefix(r), _prefix(r * r), _prefix(both.astype(np.float64))
    upper = np.maximum(hour - 1, 0)  # 最晚可用的收益是 K 线 hour − 1 的收益（下标 hour − 2）→ 不含自身前缀和取到 hour − 1
    lower = np.maximum(hour - window - 1, 0)

    def total(cum: np.ndarray) -> np.ndarray:
        picked = cum[:, upper] - cum[:, lower]
        return picked[member, np.arange(hour.size)]

    t, t2, n = total(cum_r), total(cum_r2), total(cum_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = np.where(n >= 2, (t2 - t * t / np.maximum(n, 1.0)) / np.maximum(n - 1.0, 1.0), np.nan)
        return np.sqrt(np.maximum(variance, 0.0)) * math.sqrt(float(HOURS_PER_DAY))


# --------------------------------------------------------------------------------------
# 三条机制的逐合约网格
# --------------------------------------------------------------------------------------
def smart_divergence(aux: AuxPanel, rows: np.ndarray, params: SignalParams) -> tuple[np.ndarray, np.ndarray]:
    """SMART_LS 的 4H 子网格：``div = ln(大户多空持仓比) − ln(全市场多空账户比)`` 与它的 ``z_window_bars`` 柱因果滚动 Z-score ``div_z``。"""
    top, acc = (last_valid(grid_of(getattr(aux, name)[rows], BAR_HOURS)) for name in ("top_pos", "all_acc"))
    with np.errstate(invalid="ignore", divide="ignore"):
        div = np.log(top) - np.log(acc)
    mean, std = rolling_stats(div, params.smart_z_window_bars, params.smart_z_min_valid_bars)
    with np.errstate(invalid="ignore", divide="ignore"):
        return div, np.where(std > 0.0, (div - mean) / np.where(std > 0.0, std, 1.0), np.nan)


def residual_momentum(close: np.ndarray, valid: np.ndarray, btc_member: int, params: SignalParams) -> dict[str, np.ndarray]:
    """RESID_MOM 的日子网格：日收益、30 日因果滚动 OLS β、残差、各跨度波动率调整残差动量与等权复合 ``score_raw``。"""
    with np.errstate(invalid="ignore"):
        daily = last_valid(grid_of(np.where(valid, close, np.nan), HOURS_PER_DAY))
    ret = np.full_like(daily, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[:, 1:] = daily[:, 1:] / daily[:, :-1] - 1.0
    x = ret[btc_member][None, :]
    pair = np.isfinite(ret) & np.isfinite(x)
    xs, ys = np.where(pair, x, 0.0), np.where(pair, ret, 0.0)
    window = params.beta_window_days
    lo = np.maximum(np.arange(ret.shape[1]) - window + 1, 0)
    n, sx, sy, sxx, sxy = (_prefix(a) for a in (pair.astype(np.float64), xs, ys, xs * xs, xs * ys))
    n, sx, sy, sxx, sxy = (a[:, 1:] - a[:, lo] for a in (n, sx, sy, sxx, sxy))
    with np.errstate(invalid="ignore", divide="ignore"):
        cov, var = sxy - sx * sy / np.maximum(n, 1.0), sxx - sx * sx / np.maximum(n, 1.0)
        beta = np.where((n >= params.beta_min_obs) & (var > 0.0), cov / np.where(var > 0.0, var, 1.0), np.nan)
        resid = np.where(pair & np.isfinite(beta), ret - beta * x, np.nan)
    out: dict[str, np.ndarray] = {"ret": ret, "beta": beta, "resid": resid}
    score = np.zeros_like(ret)
    for horizon, weight in zip(params.horizons_days, params.horizon_weights, strict=True):
        mean, std = rolling_stats(resid, horizon, math.ceil(2 * horizon / 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"mom_{horizon}"] = np.where(std > 0.0, mean / np.where(std > 0.0, std, 1.0), np.nan)
        score += weight * out[f"mom_{horizon}"]
    out["score_raw"] = score
    return out


def oi_gate(aux: AuxPanel, rows: np.ndarray, lookback_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """4H 子网格上的 ``oi_chg``（该柱最后一条有效 OI 对 ``lookback_hours`` 之前那一柱的比值 − 1）与开仓闸门 ``oi_chg > 0``。"""
    oi = last_valid(grid_of(aux.oi[rows], BAR_HOURS))
    shift = lookback_hours // BAR_HOURS
    with np.errstate(invalid="ignore", divide="ignore"):
        change = np.full_like(oi, np.nan)
        change[:, shift:] = oi[:, shift:] / oi[:, :-shift] - 1.0
    return change, np.isfinite(change) & (change > 0.0)


def squeeze_grid(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, valid: np.ndarray, params: SignalParams,
) -> dict[str, np.ndarray]:
    """SQUEEZE 的 4H 子网格（``[m, n_bars]``，``valid`` 是 4H 柱有效性）：``atr``、``atr_pct``、``compressed``（低波压缩）与 ``breakout``（+1 / −1 / 0）。"""
    atr, _ = rolling_stats(true_range(high, low, close), params.atr_bars, params.atr_min_valid_bars)
    atr = np.where(valid, atr, np.nan)  # 当期柱无效时不给 ATR（没有可用的收盘价与波幅）
    with np.errstate(invalid="ignore", divide="ignore"):
        atr_pct = np.where(close > 0.0, atr / np.where(close > 0.0, close, 1.0), np.nan)
    n_bars = atr_pct.shape[1]
    below, count = np.zeros(atr_pct.shape, dtype=np.int32), np.zeros(atr_pct.shape, dtype=np.int32)
    with np.errstate(invalid="ignore"):
        current_ok = np.isfinite(atr_pct)
        for lag in range(min(params.compression_window_bars, n_bars)):  # 窗口 [b − W + 1, b]：逐个滞后累计有效值个数与严格小于当期值的个数
            shifted = atr_pct if lag == 0 else np.concatenate((np.full((atr_pct.shape[0], lag), np.nan), atr_pct[:, :-lag]), axis=1)
            shifted_ok = np.isfinite(shifted)
            count += shifted_ok
            below += shifted_ok & current_ok & (shifted < atr_pct)
        allowed = np.floor(params.compression_quantile * (count - 1) + 1e-9)  # x <= Q_q 当且仅当 m <= floor(q (n − 1))
        compressed = valid & current_ok & (count >= params.compression_min_valid_bars) & (below <= allowed)
        upper, lower, seen = np.full_like(high, np.nan), np.full_like(high, np.nan), np.zeros(high.shape, dtype=np.int32)
        for lag in range(1, params.channel_bars + 1):  # 唐奇安通道 [b − C, b − 1]：不含当期柱
            if lag >= n_bars:
                break
            ok = np.isfinite(high[:, :-lag]) & np.isfinite(low[:, :-lag])
            upper[:, lag:] = np.fmax(upper[:, lag:], np.where(ok, high[:, :-lag], np.nan))
            lower[:, lag:] = np.fmin(lower[:, lag:], np.where(ok, low[:, :-lag], np.nan))
            seen[:, lag:] += ok
        evaluable = valid & np.isfinite(close) & (seen >= params.channel_min_valid_bars)
        breakout = np.where(evaluable & (close > upper), 1, np.where(evaluable & (close < lower), -1, 0)).astype(np.int8)
    return {"atr": atr, "atr_pct": atr_pct, "compressed": compressed, "breakout": breakout}


# --------------------------------------------------------------------------------------
# 信号表
# --------------------------------------------------------------------------------------
@dataclass
class SignalTable:
    """全部决策时点 × 当月币池成员的信号表（按时间、成员升序；一行只描述 ``(决策时点, 合约)`` 在该时点之前已闭合的数据）。"""

    kind: str
    symbols: tuple[str, ...]
    start: datetime  # 稠密面板的第 0 小时
    hour_idx: np.ndarray  # [n] 决策时点在小时轴上的下标
    symbol_idx: np.ndarray  # [n] 合约在稠密面板里的下标
    member_idx: np.ndarray  # [n] 合约在成员子网格里的下标
    score: np.ndarray  # [n] SMART_LS 的 div_z / RESID_MOM 的截面去均值复合分（不可计算的时点为 NaN）
    sigma_day: np.ndarray  # [n] 20 日已实现日波动（未截断）
    gate: np.ndarray  # [n] 开仓闸门（oi_chg_24h > 0；RESID_MOM 恒为真）
    q_hi: np.ndarray  # [n] RESID_MOM：该决策日截面上的上四分位（其余策略 NaN）
    q_lo: np.ndarray  # [n] RESID_MOM：下四分位
    breakout: np.ndarray  # [n] SQUEEZE：刚闭合柱的唐奇安突破方向 +1 / −1 / 0
    compressed: np.ndarray  # [n] SQUEEZE：刚闭合柱处于低波压缩
    atr: np.ndarray  # [n] SQUEEZE：刚闭合柱的 ATR_20（价格单位）
    ref_close: np.ndarray  # [n] SQUEEZE：刚闭合柱的收盘价
    bar_valid: np.ndarray  # [n] SQUEEZE：刚闭合柱有效
    bar_idx: np.ndarray  # [n] 4H 策略：刚闭合的 4H 柱下标；日频策略：刚闭合的自然日下标
    n_valid: np.ndarray  # [n] 所在决策时点上信号可计算的成员数
    month_idx: np.ndarray  # [n] 决策时点所在月份在 month_starts 里的下标
    month_starts: tuple[datetime, ...]
    members: tuple[str, ...]  # 成员子网格的合约顺序
    grid: dict[str, np.ndarray]  # SQUEEZE 的 4H 子网格：high / low / close / atr / valid
    raw: dict[str, np.ndarray]  # 诊断列
    coverage: dict[str, Any]

    @property
    def n(self) -> int:
        return int(self.hour_idx.size)

    def time_of(self, row: int) -> datetime:
        return self.start + int(self.hour_idx[row]) * HOUR


def decision_clock(dense: DensePanel, first: datetime, last: datetime, stride_hours: int) -> np.ndarray:
    """``[first, last]`` 内落在 ``stride_hours`` 时钟上、且至少已有一根同长度柱闭合的决策时点（小时下标，升序）。"""
    clock = np.arange(dense.hour_index(first), dense.hour_index(last) + 1)
    clock = clock[((dense.start.hour + clock) % stride_hours) == 0]
    return clock[clock >= stride_hours]


def blocks(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    """按决策时点升序排列的样本里，每个时点的 ``[起, 止)`` 行区间。"""
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    return list(zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True))


def cross_section(
    values: np.ndarray, hour_idx: np.ndarray, quantile: float, min_members: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """同一决策时点内：对有限成员去均值，并记上 / 下分位（线性插值）；成员不足 ``min_members`` 的时点全部 NaN。"""
    score, q_hi, q_lo = np.full(values.shape, np.nan), np.full(values.shape, np.nan), np.full(values.shape, np.nan)
    n_valid = np.zeros(values.shape, dtype=np.int64)
    for start, stop in blocks(hour_idx):
        ok = np.isfinite(values[start:stop])
        n_valid[start:stop] = int(ok.sum())
        if int(ok.sum()) < min_members:
            continue
        x = values[start:stop][ok]
        score[start:stop] = np.where(ok, values[start:stop] - math.fsum(x.tolist()) / x.size, np.nan)
        q_hi[start:stop], q_lo[start:stop] = float(np.quantile(x, 1.0 - quantile)), float(np.quantile(x, quantile))
    return score, q_hi, q_lo, n_valid


def _empty(dense: DensePanel, kind: str, stamps: tuple[datetime, ...]) -> SignalTable:
    f, b, i = np.array([], dtype=np.float64), np.array([], dtype=bool), np.array([], dtype=np.int64)
    return SignalTable(
        kind=kind, symbols=dense.symbols, start=dense.start, hour_idx=i, symbol_idx=i, member_idx=i, score=f, sigma_day=f, gate=b, q_hi=f,
        q_lo=f, breakout=np.array([], dtype=np.int8), compressed=b, atr=f, ref_close=f, bar_valid=b, bar_idx=i, n_valid=i, month_idx=i,
        month_starts=stamps, members=(), grid={}, raw={}, coverage={},
    )


def _coverage(table: SignalTable, params: SignalParams) -> dict[str, Any]:
    hour, n_valid = table.hour_idx, table.n_valid
    clocks = np.flatnonzero(np.r_[True, np.diff(hour) != 0]) if hour.size else np.array([], dtype=np.int64)
    per_clock = n_valid[clocks]
    usable = {"smart_ls": np.isfinite(table.score), "resid_mom": np.isfinite(table.score), "squeeze": table.bar_valid & np.isfinite(table.atr)}[params.kind]
    first = np.flatnonzero(usable)
    out: dict[str, Any] = {
        "n_rows": int(hour.size), "n_clock": int(clocks.size), "avg_valid_per_clock": float(per_clock.mean()) if clocks.size else None,
        "n_skipped_clock": int((per_clock == 0).sum()) if params.kind != RESID_MOM else int((per_clock < params.min_members).sum()),
        "frac_usable": float(usable.mean()) if hour.size else None,
        "first_signal": table.time_of(int(first[0])).isoformat() if first.size else None,
    }
    if params.kind == SMART_LS:
        out.update(frac_gate=float(table.gate[usable].mean()) if usable.any() else None,
                   n_long_signal=int((usable & (table.score > 0)).sum()), n_short_signal=int((usable & (table.score < 0)).sum()))
    if params.kind == SQUEEZE:
        trigger = usable & table.compressed & (table.breakout != 0)
        out.update(n_compressed=int((usable & table.compressed).sum()), n_breakout=int((usable & (table.breakout != 0)).sum()),
                   n_trigger=int(trigger.sum()), n_trigger_gated=int((trigger & table.gate).sum()),
                   n_trigger_long=int((trigger & (table.breakout > 0)).sum()), n_trigger_short=int((trigger & (table.breakout < 0)).sum()))
    return out


def build_table(
    dense: DensePanel, aux: AuxPanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, params: SignalParams, *,
    btc_symbol: str,
) -> SignalTable:
    """``[first, last]`` 内每个决策时点 × 当月币池成员的信号表（行按决策时点、成员升序）。

    成员子网格 = 全部月份币池成员的并集（RESID_MOM 另含 BTC，作为 OLS 的自变量）；每个时点的成员是**该时点所在月份**的币池。
    """
    if aux.oi.shape != dense.valid.shape:
        raise ValueError("扩展面板与行情面板的合约顺序 / 小时轴不一致")
    stamps = tuple(sorted(pools))
    if not stamps:
        raise ValueError("币池为空：没有任何月初刷新时刻")
    stride = BAR_HOURS if params.kind == SQUEEZE else HOURS_PER_DAY
    clock = decision_clock(dense, first, last, stride)
    month_of = np.searchsorted(np.array([dense.hour_index(stamp) for stamp in stamps]), clock, side="right") - 1
    if clock.size and month_of.min() < 0:
        raise ValueError("币池没有覆盖到第一个决策时点所在的月份")
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    wanted = {symbol for stamp in stamps for symbol in pools[stamp] if symbol in index_of}
    if params.kind == RESID_MOM:
        if btc_symbol not in index_of:
            raise ValueError(f"面板里没有 BTC 参照合约 {btc_symbol}")
        wanted.add(btc_symbol)
    members, local = tuple(sorted(wanted)), {symbol: k for k, symbol in enumerate(sorted(wanted))}
    hours, mem, months = [], [], []
    for m, stamp in enumerate(stamps):
        rows = np.flatnonzero(month_of == m)
        pool = [local[symbol] for symbol in pools[stamp] if symbol in local]
        if rows.size and pool:
            hours.append(np.repeat(clock[rows], len(pool)))
            mem.append(np.tile(np.array(pool, dtype=np.int64), rows.size))
            months.append(np.full(rows.size * len(pool), m, dtype=np.int32))
    if not hours:
        return _empty(dense, params.kind, stamps)
    hour, member, month = np.concatenate(hours), np.concatenate(mem), np.concatenate(months)
    rows = np.array([index_of[symbol] for symbol in members], dtype=np.int64)
    n = int(hour.size)
    close, valid = dense.close[rows], dense.valid[rows]
    nan, ones = np.full(n, np.nan), np.ones(n, dtype=bool)
    common = dict(symbols=dense.symbols, start=dense.start, hour_idx=hour, symbol_idx=rows[member], member_idx=member,
                  sigma_day=realized_vol(close, valid, member, hour, params.vol_window_bars), month_idx=month, month_starts=stamps, members=members)
    if params.kind == SQUEEZE:
        bar = hour // BAR_HOURS - 1
        held = grid_of(valid, BAR_HOURS).all(axis=2)

        def bars(arr: np.ndarray, pick) -> np.ndarray:
            return np.where(held, pick(grid_of(arr, BAR_HOURS)), np.nan)

        high, low, close4 = bars(dense.high[rows], lambda b: b.max(axis=2)), bars(dense.low[rows], lambda b: b.min(axis=2)), bars(
            close, lambda b: b[:, :, 3])
        grid = squeeze_grid(high, low, close4, held, params)
        change, gate = oi_gate(aux, rows, params.oi_lookback_hours)
        pick = lambda arr: arr[member, bar]  # noqa: E731
        evaluable = pick(held) & np.isfinite(pick(grid["atr_pct"]))
        n_valid = np.zeros(n, dtype=np.int64)
        for start, stop in blocks(hour):
            n_valid[start:stop] = int(evaluable[start:stop].sum())
        table = SignalTable(
            kind=SQUEEZE, score=nan, gate=pick(gate), q_hi=nan, q_lo=nan, breakout=pick(grid["breakout"]), compressed=pick(grid["compressed"]),
            atr=pick(grid["atr"]), ref_close=pick(close4), bar_valid=pick(held), bar_idx=bar, n_valid=n_valid,
            grid={"high": high, "low": low, "close": close4, "atr": grid["atr"], "valid": held},
            raw={"atr_pct": pick(grid["atr_pct"]), "oi_chg": pick(change)}, coverage={}, **common,
        )
    elif params.kind == SMART_LS:
        bar = hour // BAR_HOURS - 1
        div, div_z = smart_divergence(aux, rows, params)
        change, gate = oi_gate(aux, rows, params.oi_lookback_hours)
        score = div_z[member, bar]
        n_valid = np.zeros(n, dtype=np.int64)
        for start, stop in blocks(hour):
            n_valid[start:stop] = int(np.isfinite(score[start:stop]).sum())
        table = SignalTable(
            kind=SMART_LS, score=score, gate=gate[member, bar], q_hi=nan, q_lo=nan, breakout=np.zeros(n, dtype=np.int8),
            compressed=np.zeros(n, dtype=bool), atr=nan, ref_close=nan, bar_valid=ones, bar_idx=bar, n_valid=n_valid, grid={},
            raw={"div": div[member, bar], "oi_chg": change[member, bar]}, coverage={}, **common,
        )
    else:
        bar = hour // HOURS_PER_DAY - 1
        res = residual_momentum(close, valid, local[btc_symbol], params)
        score, q_hi, q_lo, n_valid = cross_section(res["score_raw"][member, bar], hour, params.entry_quantile, params.min_members)
        raw = {name: res[name][member, bar] for name in ("beta", "score_raw", *(f"mom_{h}" for h in params.horizons_days))}
        table = SignalTable(
            kind=RESID_MOM, score=score, gate=ones, q_hi=q_hi, q_lo=q_lo, breakout=np.zeros(n, dtype=np.int8), compressed=np.zeros(n, dtype=bool),
            atr=nan, ref_close=nan, bar_valid=ones, bar_idx=bar, n_valid=n_valid, grid={}, raw=raw, coverage={}, **common,
        )
    table.coverage = _coverage(table, params)
    return table


__all__ = [
    "BAR_HOURS", "HOURS_PER_DAY", "KINDS", "KIND_LABELS", "RESID_MOM", "SMART_LS", "SQUEEZE", "SignalParams", "SignalTable", "blocks",
    "build_table", "cross_section", "decision_clock", "grid_of", "last_valid", "oi_gate", "realized_vol", "residual_momentum",
    "rolling_stats", "smart_divergence", "squeeze_grid", "true_range",
]
