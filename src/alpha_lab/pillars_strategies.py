"""【Alpha Lab · 阶段 31A Track 2 · 八候选策略】四类全新独立盈利机制（N1 领涨-滞后扩散 / N2 8H 资金费结算微结构 /
N3 波动率压缩突破 + 隐波风险溢价 / N4 BTC vs 山寨篮子跨层级轮动）的事前锁定零调参实现。

每个候选只在决策时点读取 ``≤ t`` 已闭合的 K 线（窗口 ``[t − N, t − 1]``），输出 ``{symbol: 目标权重}`` 交给
:mod:`src.alpha_lab.pillars_engine` 的统一逐小时账本；常数来自 ``configs/alpha_lab/p31a_*.yaml``（与
``docs/phase31a_matrix.yaml`` 逐项一致，不做任何搜参）。

* **N1**（``clock_hours = 4``）：刚闭合 4H 窗口 ``|r_4h(BTC)| > 1.5 × σ_4h(BTC)`` 触发；对月度 Top-20 剔除 BTC / ETH 的
  Rank 3–20 候选池算 168H 滚动 ``β_i``（截断 ``[0.2, 2.5]``）与 ``gap_i = β_i · r_4h(BTC) − r_4h(i)``；有效币 ≥ 8 才交易，
  按 ``gap_i`` 取 Top-3 / Bottom-3，多空等权美元中性（K31A-15），固定持有 8H 到期平仓，中途再触发则刷新。
* **N2**（8H 结算小时 0 / 8 / 16）：``post_rev`` 在 ``T_settle + 1h`` 开盘读 ``T_settle`` 已公布费率（``|rate| ≥ 0.0005``，
  取极端正 / 负各 Top-3，正费率做多 / 负费率做空），固定持有 4H 至 ``T_settle + 5h`` 开盘平仓；``pre_drift`` 在
  ``T_settle − 4h`` 开盘只用 ``[T − 28h, T − 4h]`` 最近三个结算小时均值 ``f_prev``（``|f_prev| ≥ 0.0004``，与 ``t − 1h``
  溢价同号确认，K31A-16），做空极端正 / 做多极端负，持有 3H 至 ``T_settle − 1h`` 开盘平仓，**绝不读 ``≥ T_settle`` 的费率**。
* **N3**（日频，UTC 相位小时决策，主档 00:00）：``vol_squeeze_bo`` 7D RV 365D 因果滚动分位 ``≤ 0.25`` 且收盘突破 20D
  高 / 低点，``2.5 × ATR_20d`` 追踪止损或反向突破平仓；``iv_rv_prem`` 用 Batch 2 ``btc_iv_rv_spread`` 的 365D 分位
  状态机（K31A-18）满额 / 半仓 / 空仓做多 BTC + ETH 等波组合。
* **N4**（日频，UTC 相位小时决策，主档 00:00）：月度等权 ALT 篮子（当月池 ADV 排名前 11 剔除 BTC 得 10 只）；30D OLS
  ``β_t ∈ [0.5, 2.0]`` 与对冲价差定仓（K31A-19）；``btc_alt_dvol`` 用
  ``C_t = 0.5 × pct(dvol_spread) + 0.5 × pct(alt_fund_7d − btc_fund_7d)`` 状态机（K31A-20）；``btc_alt_mom`` 用
  ``S_t = Σ_{21d}(r_ALT − β_t r_BTC) / (σ_spread × √21)``（K31A-21）状态机。

日频策略在相位敏感性重放时（相位 p ∈ {4, 8, …, 20}）只把决策时点平移到当天 ``p:00``，信号仍读 ``< 当天`` 的已闭合日线
（日线由 1H 按 UTC 日聚合，当日 23:00 有效才算闭合），所以同一交易日的信号分量不变、成交价改为 ``p:00`` 开盘。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from . import attribution as at
from . import pillars_engine as pe

HOUR = timedelta(hours=1)
BTC = "BTC/USDT:USDT"
ETH = "ETH/USDT:USDT"
MIN_BETA_PAIRS = 152
VOL_DAY_HOURS = 24
VOL_LONG_HOURS = 480  # 20D
PCT_LOOKBACK_DAYS = 365
PCT_MIN_DAYS = 90
PHASES = pe.PHASES


# --------------------------------------------------------------------------------------
# 通用数学工具（严格因果）
# --------------------------------------------------------------------------------------
def rolling_percentile(y: np.ndarray, *, lookback: int = PCT_LOOKBACK_DAYS, min_days: int = PCT_MIN_DAYS) -> np.ndarray:
    """日度序列（缺失为 NaN）→ 每一天的严格因果经验百分位 ``(#小于 + 0.5×#等于) / n``，窗口严格早于当天 ``y[d − lookback : d]``，
    ``n < min_days`` 或当天值 NaN 记 NaN（与 R0_DEF 同式，本包独立实现）。"""
    values = np.asarray(y, dtype=np.float64)
    n = values.size
    out = np.full(n, np.nan)
    if n == 0:
        return out
    padded = np.concatenate((np.full(lookback, np.nan), values))[:-1]
    windows = np.lib.stride_tricks.sliding_window_view(padded, lookback)
    count = np.isfinite(windows).sum(axis=1)
    ok = (count >= min_days) & np.isfinite(values)
    if ok.any():
        rows = windows[ok]
        current = values[ok, None]
        less = (rows < current).sum(axis=1)
        equal = (rows == current).sum(axis=1)
        out[ok] = (less + 0.5 * equal) / count[ok]
    return out


def sigma_day_of(dense: at.DenseData, j: int, i: int, *, hours: int = VOL_DAY_HOURS, lo: float = 0.01, hi: float = 0.30) -> float:
    """已实现日波动：最近 ``hours`` 根已闭合 1H 对数收益（窗口 ``[i − hours, i)``）样本标准差 × √24，截断 ``[lo, hi]``。"""
    a, b = max(i - hours, 1), i
    if b - a < 2:
        return float("nan")
    close = dense.close[j, a - 1:b]
    valid = dense.valid[j, a - 1:b]
    ok = valid[1:] & valid[:-1]
    if int(ok.sum()) < 2:
        return float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.log(close[1:] / close[:-1])[ok]
    sd = float(np.std(rets, ddof=1)) * math.sqrt(24.0)
    if not math.isfinite(sd):
        return float("nan")
    return float(np.clip(sd, lo, hi))


def _log_ret_of(dense: at.DenseData, symbols: Sequence[str]) -> np.ndarray:
    """指定合约的 1H 对数收益矩阵 ``[len(symbols), T]``（相邻两根都有效才定义，其余 NaN）。"""
    idx = [dense.index_of(s) for s in symbols]
    close = dense.close[idx]
    valid = dense.valid[idx]
    out = np.full(close.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        both = valid[:, 1:] & valid[:, :-1]
        out[:, 1:] = np.where(both, np.log(close[:, 1:] / close[:, :-1]), np.nan)
    return out


def _targets_from_weights(weights: Mapping[str, float], max_gross: float) -> dict[str, float]:
    """总杠杆硬上限：``Σ|w| > max_gross`` 时全部等比缩到上限（浮点尾差逐 ulp 修到严格不超）。"""
    out = {s: float(w) for s, w in weights.items() if w != 0.0 and math.isfinite(w)}
    gross = math.fsum(abs(w) for w in out.values())
    if gross <= max_gross or gross <= 0.0:
        return out
    factor = max_gross / gross
    out = {s: w * factor for s, w in out.items()}
    for _ in range(64):
        if math.fsum(abs(w) for w in out.values()) <= max_gross:
            break
        key = max(out, key=lambda s: (abs(out[s]), s))
        out[key] = math.nextafter(out[key], 0.0)
    return out


def _side_neutral(entries: Mapping[str, float]) -> dict[str, float]:
    """多空两侧美元中性（K31A-15）：两侧都有腿时把总权重较大的一侧等比缩到较小一侧的总权重，较小一侧不动；
    只有一侧有极端合约时原样保留（单边极端事件同样建仓，否则 N2 的大部分事件会被丢掉）。"""
    longs = {s: w for s, w in entries.items() if w > 0.0}
    shorts = {s: -w for s, w in entries.items() if w < 0.0}
    if not longs or not shorts:
        return dict(entries)
    ls, ss = math.fsum(longs.values()), math.fsum(shorts.values())
    if ls <= 0.0 or ss <= 0.0:
        return {}
    common = min(ls, ss)
    out: dict[str, float] = {}
    for s, w in longs.items():
        out[s] = w * common / ls
    for s, w in shorts.items():
        out[s] = -w * common / ss
    return out


class _DailyTable:
    """指定合约的日线表：UTC 日收盘（23:00 有效 K 线）、日高 / 日低、日收益与有效日（K31A-17）。"""

    def __init__(self, dense: at.DenseData, symbols: Sequence[str]) -> None:
        self.symbols = list(symbols)
        self.index = {s: k for k, s in enumerate(self.symbols)}
        self.day0 = dense.start.replace(hour=0, minute=0, second=0, microsecond=0)
        n_days = int(math.ceil((dense.end - self.day0) / timedelta(days=1)))
        self.n_days = n_days
        self.close = np.full((len(self.symbols), n_days), np.nan)
        self.high = np.full((len(self.symbols), n_days), np.nan)
        self.low = np.full((len(self.symbols), n_days), np.nan)
        self.ret = np.full((len(self.symbols), n_days), np.nan)
        if dense.start.hour != 0 or dense.start.minute != 0:
            raise ValueError("5 年面板必须从 UTC 00:00 开始（每 24 根恰一个自然日）")
        per_day = dense.n_hours // 24
        days_ax = np.arange(per_day)
        for k, s in enumerate(self.symbols):
            j = dense.index_of(s)
            last_h = days_ax * 24 + 23
            ok_last = dense.valid[j, last_h]
            self.close[k, :per_day] = np.where(ok_last, dense.close[j, last_h], np.nan)
            for h in range(per_day * 24, dense.n_hours):  # 最后不足 24 小时的尾巴（若有）
                t = dense.time_of(h)
                if t.hour == 23 and dense.valid[j, h]:
                    self.close[k, (t - self.day0).days] = dense.close[j, h]
            ok = np.isfinite(self.close[k])
            hi = np.where(dense.valid[j], dense.high[j], np.nan)[: per_day * 24].reshape(per_day, 24)
            lo = np.where(dense.valid[j], dense.low[j], np.nan)[: per_day * 24].reshape(per_day, 24)
            any_ok = np.isfinite(hi).any(axis=1)
            with np.errstate(all="ignore"):
                dh = np.where(any_ok, np.nanmax(np.where(any_ok[:, None], hi, 0.0), axis=1), np.nan)
                dl = np.where(any_ok, np.nanmin(np.where(any_ok[:, None], lo, 0.0), axis=1), np.nan)
            good_d = ok[:per_day] & any_ok
            self.high[k, :per_day] = np.where(good_d, dh, np.nan)
            self.low[k, :per_day] = np.where(good_d, dl, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.ret[k, 1:] = np.where(ok[1:] & ok[:-1], self.close[k, 1:] / self.close[k, :-1] - 1.0, np.nan)

    def day_index(self, now: datetime) -> int:
        return int((now.replace(hour=0, minute=0, second=0, microsecond=0) - self.day0).days)


# --------------------------------------------------------------------------------------
# N1 · 跨资产领涨-滞后扩散
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class N1Config:
    run_id: str
    clock_hours: int = 4
    shock_sigma_mult: float = 1.5
    beta_lookback_hours: int = 168
    beta_clip: tuple[float, float] = (0.2, 2.5)
    top_k: int = 3
    hold_hours: int = 8
    direction: str = "catchup"
    target_vol_ann: float = 0.10
    max_gross_leverage: float = 0.80
    sigma_floor: float = 0.01
    sigma_cap: float = 0.30
    n_eff: float = 6.0


class N1Strategy(pe.StrategyBase):
    """N1 领涨-滞后扩散：刚闭合 4H 窗口 BTC 冲击超阈值 → 候选池 Top-3 / Bottom-3，固定持有 8H。"""

    family = "N1_leadlag"
    phases = PHASES

    def __init__(self, dense: at.DenseData, pools: at.MonthlyPools, cfg: N1Config) -> None:
        self.dense, self.pools, self.cfg = dense, pools, cfg
        self.run_id = cfg.run_id
        self.btc_j, self.eth_j = dense.index_of(BTC), dense.index_of(ETH)
        self._rmat = _log_ret_of(dense, dense.symbols)
        self._sym_pos = {s: k for k, s in enumerate(dense.symbols)}

    def reset(self) -> None:
        self._targets: dict[str, float] = {}
        self._expiry: int | None = None

    def is_decision(self, now: datetime, phase: int) -> bool:
        return (now.hour - phase) % self.cfg.clock_hours == 0 and now.minute == 0

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        cfg, dense, rmat = self.cfg, self.dense, self._rmat
        i = ctx.hour_idx
        now = ctx.now
        if self._expiry is not None and i >= self._expiry:
            self._targets = {}
            self._expiry = None
        if i < cfg.beta_lookback_hours + 1:
            return dict(self._targets)
        btc_k = self._sym_pos[BTC]
        if not np.isfinite(rmat[btc_k, i - 1]):
            return dict(self._targets)
        r4_btc = float(np.nansum(rmat[btc_k, i - cfg.clock_hours:i]))
        k4 = cfg.beta_lookback_hours // cfg.clock_hours
        hist4 = np.full(k4, np.nan)
        for b in range(k4):
            end = i - b * cfg.clock_hours
            start = end - cfg.clock_hours
            if start >= 0 and np.isfinite(rmat[btc_k, end - 1]):
                hist4[b] = float(np.nansum(rmat[btc_k, start:end]))
        n_hist = int(np.isfinite(hist4).sum())
        if n_hist < 2:
            return dict(self._targets)
        sigma4 = float(np.nanstd(hist4, ddof=1))
        if not math.isfinite(sigma4) or sigma4 <= 0.0 or abs(r4_btc) <= cfg.shock_sigma_mult * sigma4:
            return dict(self._targets)
        # 月度 Top-20 剔除 BTC / ETH 后的 Rank 3–20
        stamp = at.month_floor(now)
        ranks = self.pools.ranks.get(stamp, {})
        candidates = [s for s in self.pools.pools.get(stamp, []) if s not in (BTC, ETH) and 3 <= int(ranks.get(s, 0)) <= 20]
        first = i - cfg.beta_lookback_hours
        if first < 1:
            return dict(self._targets)
        btc_win = rmat[btc_k, first:i]
        if int(np.isfinite(btc_win).sum()) < MIN_BETA_PAIRS:
            return dict(self._targets)
        gaps: dict[str, float] = {}
        for s in candidates:
            k = self._sym_pos[s]
            win = rmat[k, first:i]
            both = np.isfinite(win) & np.isfinite(btc_win)
            if int(both.sum()) < MIN_BETA_PAIRS:
                continue
            x, y = win[both], btc_win[both]
            vx = float(((y - y.mean()) ** 2).sum())
            if vx <= 0.0:
                continue
            beta = float(np.clip(((x - x.mean()) * (y - y.mean())).sum() / vx, cfg.beta_clip[0], cfg.beta_clip[1]))
            if not (np.isfinite(rmat[k, i - 1]) and np.isfinite(rmat[k, i - cfg.clock_hours - 1])):
                continue
            r4_i = float(np.nansum(rmat[k, i - cfg.clock_hours:i]))
            gaps[s] = beta * r4_btc - r4_i
        if len(gaps) < 8:
            return dict(self._targets)
        ordered = sorted(gaps.items(), key=lambda kv: (kv[1], kv[0]))
        bottom = [s for s, _ in ordered[: cfg.top_k]]
        top = [s for s, _ in ordered[-cfg.top_k:]]
        if cfg.direction == "overreact":
            top, bottom = bottom, top
        inv: dict[str, float] = {}
        for s in top + bottom:
            sig = sigma_day_of(dense, dense.index_of(s), i, hours=VOL_DAY_HOURS, lo=cfg.sigma_floor, hi=cfg.sigma_cap)
            if math.isfinite(sig):
                inv[s] = cfg.target_vol_ann / math.sqrt(365.0) / (sig * math.sqrt(cfg.n_eff))
        entries = {s: inv[s] for s in top if s in inv}
        entries.update({s: -inv[s] for s in bottom if s in inv})
        if not entries:
            return dict(self._targets)
        neut = _side_neutral(entries)
        if not neut:
            return dict(self._targets)
        s_vol = pe.portfolio_vol_scale(ctx.day_equity, cfg.target_vol_ann)
        self._targets = _targets_from_weights({s: w * s_vol for s, w in neut.items()}, cfg.max_gross_leverage)
        self._expiry = i + cfg.hold_hours
        return dict(self._targets)


# --------------------------------------------------------------------------------------
# N2 · 8H 资金费结算微结构
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class N2Config:
    run_id: str
    variant: str  # "post_rev" | "pre_drift"
    settle_hours_utc: tuple[int, ...] = (0, 8, 16)
    entry_offset_hours: int = 1
    hold_hours: int = 4
    min_abs_funding_8h: float = 0.0005
    min_abs_prev_funding_8h: float = 0.0004
    top_k_per_side: int = 3
    target_vol_ann: float = 0.10
    max_gross_leverage: float = 0.80
    sigma_floor: float = 0.01
    sigma_cap: float = 0.30
    n_eff: float = 6.0


class N2Strategy(pe.StrategyBase):
    """N2 8H 资金费结算微结构（post_rev / pre_drift；严格因果铁律见模块文档）。"""

    family = "N2_funding_settlement"
    phases = (0,)  # K31A-14：8H 结算事件时钟固定，其余五个相位 not_applicable

    def __init__(self, dense: at.DenseData, pools: at.MonthlyPools, cfg: N2Config, aux_premium: np.ndarray | None = None) -> None:
        self.dense, self.pools, self.cfg = dense, pools, cfg
        self.premium = aux_premium
        self.run_id = cfg.run_id
        self._sym_pos = {s: k for k, s in enumerate(dense.symbols)}
        self._rmat = _log_ret_of(dense, dense.symbols)
        self._entry_hours = tuple((h + cfg.entry_offset_hours) % 24 for h in cfg.settle_hours_utc)
        self._exit_hours = tuple((h + cfg.hold_hours) % 24 for h in self._entry_hours)

    def reset(self) -> None:
        self._targets: dict[str, float] = {}
        self._expiry: int | None = None

    def is_decision(self, now: datetime, phase: int) -> bool:
        if phase != 0:
            return False
        return now.hour in self._entry_hours or (self._expiry is not None and now.hour in self._exit_hours)

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        cfg, dense = self.cfg, self.dense
        i, now = ctx.hour_idx, ctx.now
        if self._expiry is not None and i >= self._expiry:
            self._targets = {}
            self._expiry = None
        if now.hour not in self._entry_hours:
            return dict(self._targets)
        stamp = at.month_floor(now)
        pool = list(self.pools.pools.get(stamp, []))
        if len(pool) < 2:
            return dict(self._targets)
        rates: dict[str, float] = {}
        if cfg.variant == "post_rev":
            # 决策小时 = T_settle + 1h：只读 T_settle（i − 1）的已公布结算费率（绝不含 i 及之后）
            t_settle = i - cfg.entry_offset_hours
            if t_settle < 0:
                return dict(self._targets)
            for s in pool:
                k = self._sym_pos[s]
                if dense.valid[k, t_settle]:
                    r = float(dense.funding_rate[k, t_settle])
                    if math.isfinite(r):
                        rates[s] = r
            threshold, sign_side = cfg.min_abs_funding_8h, 1.0
        else:
            # pre_drift：决策小时 = T_settle − 4h；只用 [T−28h, T−4h] 的 T−24h / T−16h / T−8h 三个结算小时均值
            t_settle = i - cfg.entry_offset_hours  # = T
            for s in pool:
                k = self._sym_pos[s]
                vals = []
                for off in (24, 16, 8):
                    j = t_settle - off
                    if j >= 0 and dense.valid[k, j]:
                        r = float(dense.funding_rate[k, j])
                        if math.isfinite(r):
                            vals.append(r)
                if len(vals) != 3:
                    continue
                f_prev = float(np.mean(vals))
                if f_prev == 0.0:
                    continue
                prem = None
                if self.premium is not None and i - 1 >= 0:
                    pv = float(self.premium[k, i - 1])
                    if math.isfinite(pv):
                        prem = pv
                if prem is not None and prem != 0.0 and (f_prev > 0.0) != (prem > 0.0):
                    continue  # sign(f_prev) != sign(premium_close[t-1]) → 不入池（K31A-16）
                rates[s] = f_prev
            threshold, sign_side = cfg.min_abs_prev_funding_8h, -1.0
        if not rates:
            return dict(self._targets)
        pos_side = sorted(((s, r) for s, r in rates.items() if r >= threshold), key=lambda kv: (-kv[1], kv[0]))[: cfg.top_k_per_side]
        neg_side = sorted(((s, r) for s, r in rates.items() if r <= -threshold), key=lambda kv: (kv[1], kv[0]))[: cfg.top_k_per_side]
        if not pos_side and not neg_side:
            return dict(self._targets)
        entries: dict[str, float] = {}
        for group, side_sign in ((pos_side, sign_side), (neg_side, -sign_side)):
            for s, _ in group:
                sig = sigma_day_of(dense, self._sym_pos[s], i, hours=VOL_DAY_HOURS, lo=cfg.sigma_floor, hi=cfg.sigma_cap)
                if not math.isfinite(sig):
                    continue
                w = cfg.target_vol_ann / math.sqrt(365.0) / (sig * math.sqrt(cfg.n_eff))
                entries[s] = side_sign * w
        if not entries:
            return dict(self._targets)
        neut = _side_neutral(entries)
        if not neut:
            return dict(self._targets)
        s_vol = pe.portfolio_vol_scale(ctx.day_equity, cfg.target_vol_ann)
        self._targets = _targets_from_weights({s: w * s_vol for s, w in neut.items()}, cfg.max_gross_leverage)
        self._expiry = i + cfg.hold_hours
        return dict(self._targets)


# --------------------------------------------------------------------------------------
# N3 · 波动率压缩突破 / 隐波风险溢价（BTC、ETH，日频）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class N3SqueezeConfig:
    run_id: str
    symbols: tuple[str, ...] = (BTC, ETH)
    rv_window_days: int = 7
    pct_lookback_days: int = 365
    squeeze_max_pct: float = 0.25
    breakout_days: int = 20
    atr_stop_mult: float = 2.5
    target_vol_ann: float = 0.12
    max_single_weight: float = 0.50
    max_gross_leverage: float = 1.00


class N3SqueezeStrategy(pe.StrategyBase):
    """N3 极低波压缩释放突破：7D RV 的 365D 因果分位 ≤ 0.25 且收盘突破 20D 高 / 低点 → 顺势入场；2.5×ATR 追踪止损或反向突破平仓。"""

    family = "N3_vol_regime"
    phases = PHASES

    def __init__(self, dense: at.DenseData, cfg: N3SqueezeConfig) -> None:
        self.dense, self.cfg = dense, cfg
        self.run_id = cfg.run_id
        self.daily = _DailyTable(dense, cfg.symbols)
        self._cache = {s: self._precompute(s) for s in cfg.symbols}

    def _precompute(self, s: str) -> dict[str, np.ndarray]:
        cfg = self.cfg
        k = self.daily.index[s]
        close, high, low = self.daily.close[k], self.daily.high[k], self.daily.low[k]
        n = self.daily.n_days
        rv7 = np.full(n, np.nan)
        for d in range(cfg.rv_window_days, n):
            seg = close[d - cfg.rv_window_days:d + 1]  # 8 个日收盘 → 7 个日对数收益（K31A-17）
            if seg.size == cfg.rv_window_days + 1 and np.isfinite(seg).all():
                rets = np.diff(np.log(seg))
                rv7[d] = float(rets.std(ddof=1)) * math.sqrt(365.0)
        pct = rolling_percentile(rv7, lookback=cfg.pct_lookback_days, min_days=90)
        atr = np.full(n, np.nan)
        prev_close = np.full(n, np.nan)
        prev_close[1:] = close[:-1]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
        for d in range(cfg.breakout_days - 1, n):
            seg = tr[d - cfg.breakout_days + 1:d + 1]  # 过去 20 个已闭合自然日（含 d）
            if np.isfinite(seg).all():
                atr[d] = float(seg.mean())
        return {"rv7": rv7, "pct": pct, "atr": atr}

    def reset(self) -> None:
        self._state = {s: {"dir": 0, "trail": float("nan")} for s in self.cfg.symbols}
        self._key: tuple[int, ...] = ()
        self._weights: dict[str, float] = {}

    def is_decision(self, now: datetime, phase: int) -> bool:
        return now.hour == phase and now.minute == 0

    def _weights_for(self, i: int, directions: Mapping[str, int]) -> dict[str, float]:
        cfg = self.cfg
        weights: dict[str, float] = {}
        for s, d in directions.items():
            if d == 0:
                continue
            sig = sigma_day_of(self.dense, self.dense.index_of(s), i, hours=VOL_LONG_HOURS, lo=0.01, hi=0.30)
            if not math.isfinite(sig):
                continue
            w = min(cfg.max_single_weight, (cfg.target_vol_ann / math.sqrt(365.0)) / (sig * math.sqrt(2.0)))
            weights[s] = d * w
        gross = math.fsum(abs(w) for w in weights.values())
        if gross > cfg.max_gross_leverage and gross > 0.0:
            f = cfg.max_gross_leverage / gross
            weights = {s: w * f for s, w in weights.items()}
        return weights

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        cfg = self.cfg
        day = self.daily.day_index(ctx.now)
        if day < 2:
            return {}
        directions: dict[str, int] = {}
        for s in cfg.symbols:
            k = self.daily.index[s]
            c = self._cache[s]
            st = self._state[s]
            dd = day - 1  # 最近已闭合日
            close_prev = float(self.daily.close[k, dd])
            if not math.isfinite(close_prev):
                directions[s] = st["dir"]
                continue
            pct = float(c["pct"][dd])
            atr = float(c["atr"][dd])
            lo_win = dd - cfg.breakout_days
            if lo_win >= 0:
                seg = self.daily.close[k, lo_win:dd]
                hi20 = float(np.nanmax(seg)) if np.isfinite(seg).any() else float("nan")
                lo20 = float(np.nanmin(seg)) if np.isfinite(seg).any() else float("nan")
            else:
                hi20 = lo20 = float("nan")
            if st["dir"] != 0:
                stop = False
                if math.isfinite(atr):
                    if st["dir"] > 0:
                        st["trail"] = max(st["trail"], close_prev - cfg.atr_stop_mult * atr)
                    else:
                        st["trail"] = min(st["trail"], close_prev + cfg.atr_stop_mult * atr)
                if st["dir"] > 0:
                    if close_prev <= st["trail"] or (math.isfinite(lo20) and close_prev < lo20):
                        stop = True
                else:
                    if close_prev >= st["trail"] or (math.isfinite(hi20) and close_prev > hi20):
                        stop = True
                if stop:
                    st["dir"] = 0
                    st["trail"] = float("nan")
            if st["dir"] == 0 and math.isfinite(pct) and pct <= cfg.squeeze_max_pct and math.isfinite(atr) and math.isfinite(hi20) and math.isfinite(lo20):
                if close_prev > hi20:
                    st["dir"] = 1
                    st["trail"] = close_prev - cfg.atr_stop_mult * atr
                elif close_prev < lo20:
                    st["dir"] = -1
                    st["trail"] = close_prev + cfg.atr_stop_mult * atr
            directions[s] = st["dir"]
        key = tuple(directions[s] for s in cfg.symbols)
        if key != self._key:
            self._weights = self._weights_for(ctx.hour_idx, directions)
            self._key = key
        return dict(self._weights)


@dataclass(frozen=True)
class N3IvRvConfig:
    run_id: str
    symbols: tuple[str, ...] = (BTC, ETH)
    pct_lookback_days: int = 365
    full_min_pct: float = 0.60
    flat_max_pct: float = 0.30
    hysteresis_band: float = 0.05
    trend_ma_days: int = 30
    target_vol_ann: float = 0.12
    max_single_weight: float = 0.50
    max_gross_leverage: float = 1.00
    n_eff: float = 2.0


class N3IvRvStrategy(pe.StrategyBase):
    """N3 期权隐波溢价风险管理多头：Batch 2 ``btc_iv_rv_spread`` 365D 因果分位状态机（K31A-18）→ BTC / ETH 等波多头。"""

    family = "N3_vol_regime"
    phases = PHASES

    def __init__(self, dense: at.DenseData, cfg: N3IvRvConfig, market_ivrv: np.ndarray) -> None:
        self.dense, self.cfg = dense, cfg
        self.ivrv_hourly = market_ivrv
        self.run_id = cfg.run_id
        self.daily = _DailyTable(dense, cfg.symbols)
        self._daily_pct = self._pct_series()
        self._ma = self._ma_series()

    def _pct_series(self) -> np.ndarray:
        """日度序列：决策日 d 用 t−1h（前一日 23:00）的已闭合 ``btc_iv_rv_spread`` → 365D 因果百分位。"""
        dense = self.dense
        n_days = self.daily.n_days
        out = np.full(n_days, np.nan)
        for d in range(1, n_days):
            i = dense.hour_index(self.daily.day0 + timedelta(days=d))
            if 0 <= i - 1 < dense.n_hours:
                v = self.ivrv_hourly[i - 1]
                if math.isfinite(v):
                    out[d] = float(v)
        return rolling_percentile(out, lookback=self.cfg.pct_lookback_days, min_days=90)

    def _ma_series(self) -> dict[str, np.ndarray]:
        m = self.cfg.trend_ma_days
        out = {}
        for s in self.cfg.symbols:
            close = self.daily.close[self.daily.index[s]]
            n = close.size
            ma = np.full(n, np.nan)
            for d in range(m, n):
                seg = close[d - m:d]
                if np.isfinite(seg).all():
                    ma[d] = float(seg.mean())
            out[s] = ma
        return out

    def reset(self) -> None:
        self._state_level = 0
        self._level_cached = -1
        self._weights: dict[str, float] = {}

    def is_decision(self, now: datetime, phase: int) -> bool:
        return now.hour == phase and now.minute == 0

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        cfg = self.cfg
        day = self.daily.day_index(ctx.now)
        if day < 2:
            return {}
        dd = day - 1
        pct = float(self._daily_pct[dd])
        trend_ok = True
        for s in cfg.symbols:
            c = float(self.daily.close[self.daily.index[s], dd])
            ma = float(self._ma[s][dd])
            if not (math.isfinite(c) and math.isfinite(ma)) or c <= ma:
                trend_ok = False
                break
        if math.isfinite(pct):
            full_min = cfg.full_min_pct + cfg.hysteresis_band
            flat_max = cfg.flat_max_pct - cfg.hysteresis_band
            if pct <= flat_max:
                self._state_level = 0
            elif pct >= full_min:
                if trend_ok:
                    self._state_level = 2
                elif self._state_level == 2:
                    self._state_level = 1
            elif self._state_level == 2 and not trend_ok:
                self._state_level = 1
            else:
                pass  # 中间带（flat_max < pct < full_min）保持原状态
        if self._state_level != self._level_cached:
            mult = {0: 0.0, 1: 0.5, 2: 1.0}[self._state_level]
            weights: dict[str, float] = {}
            if mult > 0.0:
                for s in cfg.symbols:
                    sig = sigma_day_of(self.dense, self.dense.index_of(s), ctx.hour_idx, hours=VOL_LONG_HOURS, lo=0.01, hi=0.30)
                    if not math.isfinite(sig):
                        continue
                    w = min(cfg.max_single_weight, (cfg.target_vol_ann / math.sqrt(365.0)) / (sig * math.sqrt(cfg.n_eff)))
                    weights[s] = w * mult
                gross = math.fsum(weights.values())
                if gross > cfg.max_gross_leverage and gross > 0.0:
                    weights = {s: w * cfg.max_gross_leverage / gross for s, w in weights.items()}
            self._weights = weights
            self._level_cached = self._state_level
        return dict(self._weights)


# --------------------------------------------------------------------------------------
# N4 · BTC vs 山寨篮子跨层级轮动（日频）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class N4Config:
    run_id: str
    variant: str  # "dvol" | "mom"
    alt_basket_n: int = 10
    beta_lookback_days: int = 30
    beta_clip: tuple[float, float] = (0.50, 2.00)
    pct_lookback_days: int = 365
    high_thresh: float = 0.65
    low_thresh: float = 0.35
    exit_mid: float = 0.50
    mom_days: int = 21
    entry_z: float = 0.50
    exit_z: float = 0.00
    target_vol_ann: float = 0.12
    max_gross_leverage: float = 1.50


class N4Strategy(pe.StrategyBase):
    """N4 BTC vs 山寨篮子（Beta-Neutral）：月度等权 ALT 篮子（当月池前 11 剔 BTC 得 10 只）、30D β 与对冲价差定仓（K31A-19）。"""

    family = "N4_btc_vs_alt"
    phases = PHASES

    def __init__(self, dense: at.DenseData, pools: at.MonthlyPools, cfg: N4Config, market_spread: np.ndarray) -> None:
        self.dense, self.pools, self.cfg = dense, pools, cfg
        self.spread_hourly = market_spread
        self.run_id = cfg.run_id
        self._build_daily()
        self._basket_cache: dict[int, tuple[list[str], list[int]]] = {}
        self._dvol_cache: dict[str, np.ndarray] | None = None
        self._state_dir = 0

    def reset(self) -> None:
        self._state_dir = 0

    def is_decision(self, now: datetime, phase: int) -> bool:
        return now.hour == phase and now.minute == 0

    def _build_daily(self) -> None:
        """全部合约的 23:00 收盘 / 日收益表（向量化：每 24 根恰一个 UTC 自然日，面板起点 00:00）。"""
        dense = self.dense
        n_days = dense.n_hours // 24  # 51,864 小时 = 2,161 天（与面板末端 2026-05-31 23:00 对齐）
        n_sym = dense.n_symbols
        h = dense.n_hours
        # 每自然日最后一根（23:00）的有效收盘
        last_h = np.arange(23, n_days * 24, 24)
        close_23 = np.full((n_sym, n_days), np.nan)
        valid_last = dense.valid[:, last_h]
        close_23[:, :] = np.where(valid_last, dense.close[:, last_h], np.nan)
        rets = np.full((n_sym, n_days), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            rets[:, 1:] = np.where(np.isfinite(close_23[:, 1:]) & np.isfinite(close_23[:, :-1]), close_23[:, 1:] / close_23[:, :-1] - 1.0, np.nan)
        # 资金费 7 日（168h 有效小时之和；至少 120 个有效小时）逐日：每日 23:00 往前 168 小时
        f = np.where(dense.valid, np.nan_to_num(dense.funding_rate, nan=0.0), 0.0)
        cum = np.concatenate([np.zeros((n_sym, 1)), np.cumsum(f, axis=1)], axis=1)
        fund7 = np.full((n_sym, n_days), np.nan)
        for d in range(1, n_days):
            hi = d * 24 + 23
            lo = hi - 168 + 1
            if lo >= 0 and hi < h:
                nok = dense.valid[:, lo:hi + 1].sum(axis=1)
                s = cum[:, hi + 1] - cum[:, lo]
                fund7[:, d] = np.where(nok >= 120, s, np.nan)
        self._daily = {
            "day0": dense.start.replace(hour=0, minute=0, second=0, microsecond=0),
            "n_days": n_days,
            "close": close_23,
            "ret": rets,
            "fund7": fund7,
            "btc_j": dense.index_of(BTC),
        }

    def _basket_for(self, day: int) -> tuple[list[str], list[int]]:
        """第 ``day`` 天所在月份的等权山寨篮子：当月池 ADV 排名前 11 剔除 BTC 得 10 只（月内不变）。"""
        hit = self._basket_cache.get(day)
        if hit is not None:
            return hit
        stamp = at.month_floor(self._daily["day0"] + timedelta(days=day))
        ranks = self.pools.ranks.get(stamp, {})
        members = sorted(((int(r), s) for s, r in ranks.items() if s != BTC), key=lambda kv: (kv[0], kv[1]))
        picked = [s for _, s in members[: self.cfg.alt_basket_n]]
        idxs = [self.dense.index_of(s) for s in picked]
        self._basket_cache[day] = (picked, idxs)
        return picked, idxs

    def _dvol_series(self) -> dict[str, np.ndarray]:
        """``pct_spread = pct_365d(eth_btc_dvol_spread@t−1h 日度序列)`` 与 ``pct_fund = pct_365d(alt_fund_7d − btc_fund_7d)``。"""
        if self._dvol_cache is not None:
            return self._dvol_cache
        dense = self.dense
        day0, n_days = self._daily["day0"], self._daily["n_days"]
        spread_daily = np.full(n_days, np.nan)
        for d in range(1, n_days):
            i = dense.hour_index(day0 + timedelta(days=d))
            if 0 <= i - 1 < dense.n_hours:
                v = self.spread_hourly[i - 1]
                if math.isfinite(v):
                    spread_daily[d] = float(v)
        fund7 = self._daily["fund7"]
        btc_j = self._daily["btc_j"]
        diff_daily = np.full(n_days, np.nan)
        for d in range(1, n_days):
            _, bidx = self._basket_for(d)
            if bidx and math.isfinite(fund7[btc_j, d]) and np.isfinite(fund7[bidx, d]).any():
                diff_daily[d] = float(np.nanmean(fund7[bidx, d])) - float(fund7[btc_j, d])
        self._dvol_cache = {
            "spread_daily": spread_daily, "diff_daily": diff_daily,
            "pct_spread": rolling_percentile(spread_daily, lookback=self.cfg.pct_lookback_days, min_days=90),
            "pct_fund": rolling_percentile(diff_daily, lookback=self.cfg.pct_lookback_days, min_days=90),
        }
        return self._dvol_cache

    def _beta_sigma(self, day: int, basket_idx: list[int]) -> tuple[float, float]:
        """截至 ``day − 1`` 的 30D 日收益 OLS β（截断 [0.5, 2.0]）与 30D 对冲价差**日**收益标准差（K31A-19 / K31A-21）。

        定仓时再年化（``σ_spread × √365``）；mom 的 ``S_t`` 除以 ``σ_spread × √21`` 也是这个日标准差。"""
        cfg = self.cfg
        rets = self._daily["ret"]
        btc_j = self._daily["btc_j"]
        lo = day - cfg.beta_lookback_days
        if lo < 1:
            return float("nan"), float("nan")
        btc_r = rets[btc_j, lo:day]
        alt_r = np.nanmean(rets[basket_idx, lo:day], axis=0)
        ok = np.isfinite(btc_r) & np.isfinite(alt_r)
        if int(ok.sum()) < 15:
            return float("nan"), float("nan")
        x, y = btc_r[ok], alt_r[ok]
        vx = float(((x - x.mean()) ** 2).sum())
        if vx <= 0.0:
            return float("nan"), float("nan")
        beta = float(np.clip(((x - x.mean()) * (y - y.mean())).sum() / vx, cfg.beta_clip[0], cfg.beta_clip[1]))
        spread = alt_r - beta * btc_r
        sp_ok = np.isfinite(spread)
        if int(sp_ok.sum()) < 15:
            return beta, float("nan")
        return beta, float(spread[sp_ok].std(ddof=1))

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        cfg = self.cfg
        day = int((ctx.now.replace(hour=0, minute=0, second=0, microsecond=0) - self._daily["day0"]).days)
        if day < 2:
            return {}
        basket, basket_idx = self._basket_for(day)
        if not basket_idx:
            return {}
        beta, sigma = self._beta_sigma(day, basket_idx)
        if not (math.isfinite(beta) and math.isfinite(sigma)) or sigma <= 1e-12:
            return {}
        if cfg.variant == "dvol":
            series = self._dvol_series()
            p1 = float(series["pct_spread"][day])
            p2 = float(series["pct_fund"][day])
            score = 0.5 * p1 + 0.5 * p2 if math.isfinite(p1) and math.isfinite(p2) else float("nan")
            if math.isfinite(score):
                if self._state_dir == 0:
                    if score >= cfg.high_thresh:
                        self._state_dir = -1  # 山寨过热 → 做多 BTC / 做空 ALT
                    elif score <= cfg.low_thresh:
                        self._state_dir = 1  # 山寨极度出清 → 做多 ALT / 做空 BTC
                elif self._state_dir == -1:
                    if score < cfg.exit_mid:
                        self._state_dir = 0
                elif self._state_dir == 1:
                    if score > cfg.exit_mid:
                        self._state_dir = 0
        else:
            rets = self._daily["ret"]
            btc_j = self._daily["btc_j"]
            lo = day - cfg.mom_days
            if lo < 1:
                return {}
            alt_r = np.nanmean(rets[basket_idx, lo:day], axis=0)
            btc_r = rets[btc_j, lo:day]
            ok = np.isfinite(alt_r) & np.isfinite(btc_r)
            if int(ok.sum()) < cfg.mom_days:
                return {}
            s_t = float(np.sum(alt_r[ok] - beta * btc_r[ok]) / (sigma * math.sqrt(cfg.mom_days)))
            if self._state_dir == 0:
                if s_t >= cfg.entry_z:
                    self._state_dir = 1
                elif s_t <= -cfg.entry_z:
                    self._state_dir = -1
            elif self._state_dir == 1:
                if s_t < cfg.exit_z:
                    self._state_dir = 0
            elif self._state_dir == -1:
                if s_t > cfg.exit_z:
                    self._state_dir = 0
        if self._state_dir == 0:
            return {}
        scale = float(np.clip(cfg.target_vol_ann / (sigma * math.sqrt(365.0)), 0.25, 1.0))
        w_alt = self._state_dir * scale
        w_btc = -self._state_dir * beta * scale
        if abs(w_alt) + abs(w_btc) > cfg.max_gross_leverage:
            f = cfg.max_gross_leverage / (abs(w_alt) + abs(w_btc))
            w_alt *= f
            w_btc *= f
        weights: dict[str, float] = {BTC: w_btc}
        for s in basket:
            weights[s] = weights.get(s, 0.0) + w_alt / len(basket)
        return {s: w for s, w in weights.items() if w != 0.0}


# --------------------------------------------------------------------------------------
# 配置加载（configs/alpha_lab/p31a_*.yaml）
# --------------------------------------------------------------------------------------
def build_strategy(cfg: Mapping[str, Any], dense: at.DenseData, pools: at.MonthlyPools, *, market: Mapping[str, np.ndarray] | None = None, premium: np.ndarray | None = None) -> pe.StrategyBase:
    """按配置 ``configs/alpha_lab/p31a_*.yaml`` 的 ``strategy`` 段构建策略实例。"""
    kind = str(cfg["strategy"])
    run_id = str(cfg["run_id"])
    market = market or {}
    if kind == "N1_leadlag":
        return N1Strategy(dense, pools, N1Config(
            run_id=run_id, clock_hours=int(cfg.get("clock_hours", 4)), shock_sigma_mult=float(cfg.get("shock_sigma_mult", 1.5)),
            beta_lookback_hours=int(cfg.get("beta_lookback_hours", 168)), beta_clip=tuple(cfg.get("beta_clip", (0.2, 2.5))),
            top_k=int(cfg.get("top_k", 3)), hold_hours=int(cfg.get("hold_hours", 8)), direction=str(cfg.get("direction", "catchup")),
            target_vol_ann=float(cfg.get("target_vol_ann", 0.10)), max_gross_leverage=float(cfg.get("max_gross_leverage", 0.80)),
        ))
    if kind == "N2_funding_settlement":
        variant = str(cfg.get("variant", "post_rev"))
        if variant == "post_rev":
            return N2Strategy(dense, pools, N2Config(
                run_id=run_id, variant="post_rev", settle_hours_utc=tuple(int(h) for h in cfg.get("settle_hours_utc", (0, 8, 16))),
                entry_offset_hours=int(cfg.get("entry_offset_hours", 1)), hold_hours=int(cfg.get("hold_hours", 4)),
                min_abs_funding_8h=float(cfg.get("min_abs_funding_8h", 0.0005)), top_k_per_side=int(cfg.get("top_k_per_side", 3)),
                target_vol_ann=float(cfg.get("target_vol_ann", 0.10)), max_gross_leverage=float(cfg.get("max_gross_leverage", 0.80)),
            ), aux_premium=premium)
        return N2Strategy(dense, pools, N2Config(
            run_id=run_id, variant="pre_drift", settle_hours_utc=tuple(int(h) for h in cfg.get("settle_hours_utc", (0, 8, 16))),
            entry_offset_hours=int(cfg.get("entry_offset_hours", -4)), hold_hours=int(cfg.get("hold_hours", 3)),
            min_abs_prev_funding_8h=float(cfg.get("min_abs_prev_funding_8h", 0.0004)), top_k_per_side=int(cfg.get("top_k_per_side", 3)),
            target_vol_ann=float(cfg.get("target_vol_ann", 0.10)), max_gross_leverage=float(cfg.get("max_gross_leverage", 0.80)),
        ), aux_premium=premium)
    if kind == "N3_vol_regime_squeeze":
        return N3SqueezeStrategy(dense, N3SqueezeConfig(
            run_id=run_id, symbols=tuple(cfg.get("symbols", (BTC, ETH))), rv_window_days=int(cfg.get("rv_window_days", 7)),
            pct_lookback_days=int(cfg.get("pct_lookback_days", 365)), squeeze_max_pct=float(cfg.get("squeeze_max_pct", 0.25)),
            breakout_days=int(cfg.get("breakout_days", 20)), atr_stop_mult=float(cfg.get("atr_stop_mult", 2.5)),
            target_vol_ann=float(cfg.get("target_vol_ann", 0.12)), max_single_weight=float(cfg.get("max_single_weight", 0.50)),
        ))
    if kind == "N3_vol_regime_ivrv":
        if "btc_iv_rv_spread" not in market:
            raise ValueError("N3 iv_rv_prem 需要 market['btc_iv_rv_spread']")
        return N3IvRvStrategy(dense, N3IvRvConfig(
            run_id=run_id, symbols=tuple(cfg.get("symbols", (BTC, ETH))), pct_lookback_days=int(cfg.get("pct_lookback_days", 365)),
            full_min_pct=float(cfg.get("full_min_pct", 0.60)), flat_max_pct=float(cfg.get("flat_max_pct", 0.30)),
            hysteresis_band=float(cfg.get("hysteresis_band", 0.05)), trend_ma_days=int(cfg.get("trend_ma_days", 30)),
            target_vol_ann=float(cfg.get("target_vol_ann", 0.12)), max_single_weight=float(cfg.get("max_single_weight", 0.50)),
        ), market["btc_iv_rv_spread"])
    if kind == "N4_btc_vs_alt":
        if "eth_btc_dvol_spread" not in market:
            raise ValueError("N4 需要 market['eth_btc_dvol_spread']")
        return N4Strategy(dense, pools, N4Config(
            run_id=run_id, variant=str(cfg.get("variant", "dvol")), alt_basket_n=int(cfg.get("alt_basket_n", 10)),
            beta_lookback_days=int(cfg.get("beta_lookback_days", 30)), beta_clip=tuple(cfg.get("beta_clip", (0.5, 2.0))),
            pct_lookback_days=int(cfg.get("pct_lookback_days", 365)), high_thresh=float(cfg.get("high_thresh", 0.65)),
            low_thresh=float(cfg.get("low_thresh", 0.35)), exit_mid=float(cfg.get("exit_mid", 0.50)), mom_days=int(cfg.get("mom_days", 21)),
            entry_z=float(cfg.get("entry_z", 0.50)), exit_z=float(cfg.get("exit_z", 0.0)),
            target_vol_ann=float(cfg.get("target_vol_ann", 0.12)), max_gross_leverage=float(cfg.get("max_gross_leverage", 1.50)),
        ), market["eth_btc_dvol_spread"])
    raise ValueError(f"未登记的策略类型：{kind!r}")


__all__ = [
    "BTC", "ETH", "N1Config", "N1Strategy", "N2Config", "N2Strategy", "N3IvRvConfig", "N3IvRvStrategy", "N3SqueezeConfig", "N3SqueezeStrategy",
    "N4Config", "N4Strategy", "build_strategy", "rolling_percentile", "sigma_day_of",
]
