"""【独立 AI 线 · 阶段二十八 Track 2】14 维跨尺度长周期特征（``window.multiscale_features``，默认关闭；零改动锁定的 ``dataset.py``）。

（docs/PHASE28_TASK_SPEC.md 第 2.1 节、docs/PHASE28_REGISTER.md 第 3.3 节与口径 K28-5 / K28-7。）

只读 ``world.dense``（与 28 维同源特征同一份稠密面板），严格因果：决策时点 ``t`` 只读 ``[t − 1440h, t − 1h]`` 的已闭合 K 线与资金费率。
面板起点 ``2020-01-01`` 对拟合起点 ``2020-07-01`` 有 180 天完整预热，无需新数据。每个样本行算 14 维（列序 = :data:`FEATURES`）：

1. ``ms_ret_{14d,30d,60d}``：``[t − 336h, t − 1h]`` / ``[t − 720h, t − 1h]`` / ``[t − 1440h, t − 1h]`` 内有效 1H 截断（±25%）对数收益之和；
2. ``ms_cs_rel_{14d,30d,60d}``：上述三者分别减去**同一决策时刻当期在池有效币的中位数**；
3. ``ms_btc_rel_{14d,30d}``：``ms_ret_W − btc_ret_W``（BTC 自己的窗口收益，不论 BTC 当期是否在池）；
4. ``ms_pos_{30d,60d}``：``(close[t − 1h] − min_low_W) / (max_high_W − min_low_W + 1e-8)``；
5. ``ms_vol_ratio_{1d_7d, 7d_30d}``：``log((σ_24h + 1e-8) / (σ_168h + 1e-8))`` 与 ``log((σ_168h + 1e-8) / (σ_720h + 1e-8))``；
6. ``ms_fund_sum_{7d,30d}``：过去 168h / 720h 已闭合有效资金费率之和（截断单期 ±0.5%）。

窗口有效率（有效 K 线根数 / 窗口长度；资金费 = 结算网格 UTC 00 / 08 / 16 时上的有效 K 线数 / (窗口长度 / 8)——稠密面板的资金费率在有效 K 线上
恒有限、非结算小时记 0，所以「有限费率个数」只能在结算网格上数）低于 :data:`MIN_WINDOW_VALID_RATIO` 记 NaN。
标准化由既有表格特征的 ``TableScaler``（折内只用拟合段估计填补与标准化、截断 ±5.0）完成，这里不标准化。只有纯函数，不读写任何文件。
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import polars as pl

RET_WINDOWS: dict[str, int] = {"14d": 336, "30d": 720, "60d": 1440}  # 长周期个币趋势的三个窗口（小时）
POS_WINDOWS: dict[str, int] = {"30d": 720, "60d": 1440}  # 高低点位置的两个窗口
VOL_WINDOWS: tuple[tuple[str, int, int], ...] = (("1d_7d", 24, 168), ("7d_30d", 168, 720))  # 波动率结构比：(短, 长) 的窗口
FUNDING_WINDOWS: dict[str, int] = {"7d": 168, "30d": 720}  # 资金费拥挤度的两个窗口
FEATURES: tuple[str, ...] = (
    "ms_ret_14d", "ms_ret_30d", "ms_ret_60d", "ms_cs_rel_14d", "ms_cs_rel_30d", "ms_cs_rel_60d", "ms_btc_rel_14d", "ms_btc_rel_30d",
    "ms_pos_30d", "ms_pos_60d", "ms_vol_ratio_1d_7d", "ms_vol_ratio_7d_30d", "ms_fund_sum_7d", "ms_fund_sum_30d",
)
LOOKBACK_MAX_HOURS = 1440  # 最长回看（60 天）；配置不得改写
MIN_WINDOW_VALID_RATIO = 0.70  # 窗口有效率下限；配置不得改写
CLIP_LOG_RET = 0.25  # 1H 对数收益截断 ±25%（与 window.clip_r_1h 同值）
CLIP_FUNDING = 0.005  # 单期资金费率截断 ±0.5%
POS_EPS = 1e-8
VOL_EPS = 1e-8
FUNDING_SETTLE_HOURS = 8  # 资金费每 8 小时结算一次
FEATURE_COUNT = len(FEATURES)
WINDOW_KEY = "multiscale_features"


def _cumsum_padded(values: np.ndarray) -> np.ndarray:
    """沿小时轴的前缀和，前置一个 0：``out[:, i] = Σ_{k < i} values[:, k]``（非有限值先置 0）。"""
    filled = np.where(np.isfinite(values), values, 0.0)
    out = np.zeros((filled.shape[0], filled.shape[1] + 1), dtype=np.float64)
    np.cumsum(filled, axis=1, out=out[:, 1:])
    return out


def _window_at(cum: np.ndarray, symbol_idx: np.ndarray, hour_idx: np.ndarray, window: int) -> np.ndarray:
    """``[t − window, t − 1h]`` 上的前缀和之差，逐 ``(合约, 决策时点)`` 取值；窗口左端越过面板起点时按实际长度。"""
    return cum[symbol_idx, hour_idx] - cum[symbol_idx, np.maximum(hour_idx - window, 0)]


def log_returns(dense: Any) -> np.ndarray:
    """``[合约, 小时]`` 的 1H 对数收益 ``log(close_k / close_{k−1})``：相邻两根 K 线都有效时才算，截断 ±25%；其余 NaN。"""
    close, valid = np.asarray(dense.close, dtype=np.float64), np.asarray(dense.valid, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.log(close / np.roll(close, 1, axis=1))
    ok = valid & np.roll(valid, 1, axis=1)
    ok[:, 0] = False
    return np.where(ok & np.isfinite(raw), np.clip(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), -CLIP_LOG_RET, CLIP_LOG_RET), np.nan)


def _rolling_extreme(values: np.ndarray, window: int, *, kind: str) -> np.ndarray:
    """沿小时轴、窗口 ``[i − window + 1, i]``（含当前）的最小 / 最大值（只在有限值上取；整窗无有限值 → NaN）。"""
    series = pl.Series(np.where(np.isfinite(values), values, np.nan)).fill_nan(None)
    rolled = series.rolling_min(window_size=window, min_samples=1) if kind == "min" else series.rolling_max(window_size=window, min_samples=1)
    return rolled.to_numpy().astype(np.float64)


def pool_medians(hour_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    """同一决策时点、当期在池有效币的中位数（样本表的行就是各时点的币池成员；只看有限值；全 NaN 记 NaN），与行同序。"""
    frame = pl.DataFrame({"hour": hour_idx, "value": pl.Series(values).fill_nan(None)}).with_row_index("__order")
    medians = frame.group_by("hour").agg(pl.col("value").median().alias("median"))
    return frame.join(medians, on="hour", how="left").sort("__order")["median"].to_numpy().astype(np.float64)


def _sigma(c1: np.ndarray, c2: np.ndarray, cn: np.ndarray, symbol_idx: np.ndarray, hour_idx: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """窗口内有效 1H 截断对数收益的 ``(样本标准差 ddof = 1, 有效个数)``；不足 2 个时标准差 NaN。"""
    s1, s2, count = _window_at(c1, symbol_idx, hour_idx, window), _window_at(c2, symbol_idx, hour_idx, window), _window_at(cn, symbol_idx, hour_idx, window)
    var = (s2 - s1 * s1 / np.maximum(count, 1.0)) / np.maximum(count - 1.0, 1.0)
    return np.where(count >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan), count


def compute(dense: Any, symbol_idx: np.ndarray, hour_idx: np.ndarray, *, btc_symbol: str) -> np.ndarray:
    """样本表每一行的 14 维跨尺度长周期特征 ``[n, 14]``（列序 = :data:`FEATURES`）。只读 ``[t − 1440h, t − 1h]``。"""
    symbol_idx, hour_idx = np.asarray(symbol_idx, dtype=np.int64), np.asarray(hour_idx, dtype=np.int64)
    n = hour_idx.size
    out = np.full((n, FEATURE_COUNT), np.nan, dtype=np.float64)
    if n == 0:
        return out
    valid = np.asarray(dense.valid, dtype=bool)
    close, high, low = (np.asarray(getattr(dense, name), dtype=np.float64) for name in ("close", "high", "low"))
    funding = np.asarray(dense.funding_rate, dtype=np.float64)
    cv = _cumsum_padded(valid.astype(np.float64))
    logret = log_returns(dense)
    finite_lr = np.isfinite(logret)
    c1, c2, cn = _cumsum_padded(np.where(finite_lr, logret, 0.0)), _cumsum_padded(np.where(finite_lr, logret, 0.0) ** 2), _cumsum_padded(finite_lr.astype(np.float64))
    windows = sorted({*RET_WINDOWS.values(), *POS_WINDOWS.values(), *(w for _, short, long in VOL_WINDOWS for w in (short, long))})
    ratio_ok = {W: (_window_at(cv, symbol_idx, hour_idx, W) / W) >= MIN_WINDOW_VALID_RATIO for W in windows}

    def window_ret(rows_symbol: np.ndarray, window: int) -> np.ndarray:
        """窗口内有效 1H 截断对数收益之和；窗口有效率不足或没有任何有效收益时 NaN。"""
        ok = (_window_at(cv, rows_symbol, hour_idx, window) / window) >= MIN_WINDOW_VALID_RATIO
        ok &= _window_at(cn, rows_symbol, hour_idx, window) > 0
        return np.where(ok, _window_at(c1, rows_symbol, hour_idx, window), np.nan)

    # 1. 长周期个币趋势
    for name, window in RET_WINDOWS.items():
        ret = window_ret(symbol_idx, window)
        out[:, FEATURES.index(f"ms_ret_{name}")] = ret
        # 2. 横截面相对强弱：同一决策时点、在池有效币的中位数
        out[:, FEATURES.index(f"ms_cs_rel_{name}")] = ret - pool_medians(hour_idx, ret)
    # 3. 相对 BTC：BTC 自己的窗口收益（不论当期是否在池）
    symbols = list(dense.symbols)
    if btc_symbol in symbols:
        btc_rows = np.full(n, symbols.index(btc_symbol), dtype=np.int64)
        for name in ("14d", "30d"):
            out[:, FEATURES.index(f"ms_btc_rel_{name}")] = out[:, FEATURES.index(f"ms_ret_{name}")] - window_ret(btc_rows, RET_WINDOWS[name])
    # 4. 高低点位置：窗口 [t − W, t − 1h] 内有效 K 线的最高 / 最低价；close[t − 1h] 无效 → NaN
    prev = hour_idx - 1
    prev_ok = (prev >= 0) & valid[symbol_idx, np.maximum(prev, 0)]
    prev_close = np.where(prev_ok, close[symbol_idx, np.maximum(prev, 0)], np.nan)
    for name, window in POS_WINDOWS.items():
        mins, maxs = np.full(n, np.nan), np.full(n, np.nan)
        for j in np.unique(symbol_idx):
            rows = np.flatnonzero(symbol_idx == j)
            at = np.maximum(prev[rows], 0)
            mins[rows], maxs[rows] = _rolling_extreme(low[j], window, kind="min")[at], _rolling_extreme(high[j], window, kind="max")[at]
        out[:, FEATURES.index(f"ms_pos_{name}")] = np.where(prev_ok & ratio_ok[window], (prev_close - mins) / (maxs - mins + POS_EPS), np.nan)
    # 5. 跨尺度波动率结构比
    for name, short_w, long_w in VOL_WINDOWS:
        sigma_s, count_s = _sigma(c1, c2, cn, symbol_idx, hour_idx, short_w)
        sigma_l, count_l = _sigma(c1, c2, cn, symbol_idx, hour_idx, long_w)
        ok = ratio_ok[short_w] & ratio_ok[long_w] & np.isfinite(sigma_s) & np.isfinite(sigma_l)
        out[:, FEATURES.index(f"ms_vol_ratio_{name}")] = np.where(ok, np.log((sigma_s + VOL_EPS) / (sigma_l + VOL_EPS)), np.nan)
    # 6. 长周期资金费拥挤度：窗口内有限资金费率之和（单期截断 ±0.5%）；有效率 = 结算网格上的有效 K 线数 / (窗口 / 8)
    #    （稠密面板的资金费率在有效 K 线上恒有限——非结算小时记 0、无效槽位 NaN——「有限费率个数」只能落在每 8 小时的结算网格上数）
    if dense.start.minute != 0 or dense.start.second != 0:
        raise ValueError(f"稠密面板起点必须是整点 UTC，得到 {dense.start!r}")
    settle = ((np.arange(valid.shape[1], dtype=np.int64) + dense.start.hour) % FUNDING_SETTLE_HOURS) == 0  # UTC 00 / 08 / 16 时所在的小时
    finite_f = np.isfinite(funding)
    cf, cfn = _cumsum_padded(np.where(finite_f, np.clip(funding, -CLIP_FUNDING, CLIP_FUNDING), 0.0)), _cumsum_padded((valid & settle[None, :]).astype(np.float64))
    for name, window in FUNDING_WINDOWS.items():
        ok = (_window_at(cfn, symbol_idx, hour_idx, window) / (window / FUNDING_SETTLE_HOURS)) >= MIN_WINDOW_VALID_RATIO
        out[:, FEATURES.index(f"ms_fund_sum_{name}")] = np.where(ok, _window_at(cf, symbol_idx, hour_idx, window), np.nan)
    return out


def attach(table: Any, dense: Any, *, btc_symbol: str) -> Any:
    """把 14 维特征列追加到 ``SampleTable.tab`` 之后（原表整行为 NaN 的不合格样本，追加列同样 NaN）。返回新样本表。"""
    extra = compute(dense, table.symbol_idx, table.hour_idx, btc_symbol=btc_symbol)
    extra[np.isnan(np.asarray(table.tab)).all(axis=1)] = np.nan
    return dataclasses.replace(table, tab=np.concatenate([np.asarray(table.tab), extra], axis=1))


__all__ = [
    "CLIP_FUNDING", "CLIP_LOG_RET", "FEATURES", "FEATURE_COUNT", "FUNDING_SETTLE_HOURS", "FUNDING_WINDOWS", "LOOKBACK_MAX_HOURS", "MIN_WINDOW_VALID_RATIO",
    "POS_EPS", "POS_WINDOWS", "RET_WINDOWS", "VOL_EPS", "VOL_WINDOWS", "WINDOW_KEY", "attach", "compute", "log_returns", "pool_medians",
]
