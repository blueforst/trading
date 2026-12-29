"""【Alpha Lab · 阶段 31A Track 1 · 解剖 C】16 个严格因果「遗漏信息」探针、标准化残差与 Phase 31B 架构决策矩阵。

所有探针只用 ``≤ t`` 已闭合的 1H K 线（``t`` 是 UTC 00:00 决策时点，窗口 ``[t − N, t − 1]``；
扩展面板 / 市场级面板按 as-of 约定取 ``t − 1h`` 的已闭合槽位）。输出每个探针对原始 24H 残差收益与
``BL_28_R1`` / ``MH_7030`` 标准化残差 ``e^{(z)}`` 的 RankIC / ICIR / t-stat / 双时代符号一致性 / 最惨 10% 错单日 RankIC
与预测相关度，以及按 G1 ~ G4 四大缺口族的机械排位。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .attribution import EARLY_END, GROUPS, RUN_SPECS, DenseData, assert_dev_sealed, read_ledger_csv

# 16 探针 → 缺口族
PROBE_GROUPS: dict[str, tuple[str, ...]] = {
    "G1_path_dynamics": ("path_efficiency_24h", "path_upper_wick_24h", "path_lower_wick_24h", "path_skew_24h", "path_vol_accel_24h"),
    "G2_cross_asset_leadlag": ("xlag_btc_beta_resid_24h", "xlag_btc_lead4h_gap", "xlag_eth_lead4h_gap", "xlag_corr_btc_168h"),
    "G3_oi_and_positioning": ("oi_chg_24h", "oi_chg_168h", "oi_price_div_24h", "ls_top_pos_chg_24h"),
    "G4_basis_and_vol_interaction": ("basis_24h_mean", "basis_72h_z", "beta_x_dvol_chg_24h"),
}
PROBE_ORDER: tuple[str, ...] = tuple(p for members in PROBE_GROUPS.values() for p in members)
GROUP_LABELS = {
    "G1_path_dynamics": "G1 · K 线路径形态动力学", "G2_cross_asset_leadlag": "G2 · 跨币种领涨-滞后与动态 Beta",
    "G3_oi_and_positioning": "G3 · 合约持仓量（OI）与多空结构", "G4_basis_and_vol_interaction": "G4 · 永续基差与隐波交互",
}
BETA_WINDOW, BETA_MIN_PAIRS = 168, 152
BETA_CLIP = (0.2, 2.5)
RESIDUAL_RHO_COLD = 0.10
WORST_QUANTILE = 0.10
WORST_N = 192
IC_MIN_DAYS = 20
BTC_SYMBOL, ETH_SYMBOL = "BTC/USDT:USDT", "ETH/USDT:USDT"


# --------------------------------------------------------------------------------------
# 统计工具
# --------------------------------------------------------------------------------------
def _avg_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    sv = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sv[stop + 1] == sv[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """两个向量的 Spearman 相关（< 3 个有效对或零方差记 NaN）。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = _avg_ranks(x[ok]), _avg_ranks(y[ok])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0.0 else float("nan")


def _blocks_of(day_codes: np.ndarray) -> list[tuple[int, int]]:
    if day_codes.size == 0:
        return []
    edges = np.flatnonzero(np.diff(day_codes)) + 1
    return list(zip(np.concatenate(([0], edges)), np.concatenate((edges, [day_codes.size])), strict=True))


def cs_spearman_daily(feature: np.ndarray, target: np.ndarray, blocks: list[tuple[int, int]]) -> np.ndarray:
    """逐日截面 Spearman 序列（按 ``blocks`` 给出的行区间）。"""
    out = np.full(len(blocks), np.nan)
    for bi, (a, b) in enumerate(blocks):
        out[bi] = spearman(feature[a:b], target[a:b])
    return out


def ic_summary(values: np.ndarray, day_strings: list[str]) -> dict[str, Any]:
    """全期 / 早期 / 近期的 RankIC 均值、ICIR、t-stat（不足 :data:`IC_MIN_DAYS` 记 None）。"""
    ic = np.asarray(values, dtype=np.float64)
    days = np.asarray(day_strings)
    finite = np.isfinite(ic)

    def part(mask: np.ndarray) -> dict[str, Any]:
        vals = ic[mask & finite]
        if vals.size < 2:
            return {"n_days": int(vals.size), "mean_rank_ic": None, "icir": None, "t_stat": None, "positive_rate": None}
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1))
        icir = mean / sd if sd > 0 else float("nan")
        ok = vals.size >= IC_MIN_DAYS and np.isfinite(icir)
        return {
            "n_days": int(vals.size), "mean_rank_ic": mean, "icir": float(icir) if ok else None,
            "t_stat": float(icir * math.sqrt(vals.size)) if ok else None, "positive_rate": float((vals > 0).mean()),
        }

    return {
        "full": part(np.ones(ic.size, dtype=bool)),
        "early": part(days <= EARLY_END),
        "recent": part(days > EARLY_END),
    }


def _zscore(x: np.ndarray, blocks: list[tuple[int, int]]) -> np.ndarray:
    """逐日截面 Z-score（ddof=0）；NaN 位置保留 NaN。"""
    out = np.full(x.shape, np.nan)
    for a, b in blocks:
        xb = x[a:b]
        ok = np.isfinite(xb)
        if ok.sum() < 2:
            continue
        mu = float(xb[ok].mean())
        sd = float(xb[ok].std(ddof=0))
        out[a:b] = np.where(ok, (xb - mu) / sd if sd > 0 else 0.0, np.nan)
    return out


def _sample_skew(x: np.ndarray) -> float:
    """样本偏度（n/((n−1)(n−2)) Σ((r−r̄)/s)^3，s 为 ddof=1 标准差）；n < 3 或 s = 0 记 NaN。"""
    n = x.size
    if n < 3:
        return float("nan")
    s = x.std(ddof=1)
    if not (s > 0):
        return float("nan")
    z = (x - x.mean()) / s
    return float(n / ((n - 1) * (n - 2)) * (z ** 3).sum())


# --------------------------------------------------------------------------------------
# 16 个探针（按行：每行一个 (决策日, 合约)）
# --------------------------------------------------------------------------------------
def _win(arr: np.ndarray, sym_idx: np.ndarray, hour_idx: np.ndarray, length: int) -> np.ndarray:
    """``arr`` 的形状 ``[S, T]`` → 每行窗口 ``arr[sym, hour−length : hour]``，形状 ``[n, length]``。"""
    view = np.lib.stride_tricks.sliding_window_view(arr, length, axis=1)
    return view[sym_idx, hour_idx - length]


def _btc_win(row: np.ndarray, hour_idx: np.ndarray, length: int) -> np.ndarray:
    """单条序列 ``[T]`` → 每行窗口 ``[hour−length, hour)``，形状 ``[n, length]``。"""
    return row[hour_idx[:, None] - length + np.arange(length)[None, :]]


def _log_ret_matrix(dense: DenseData) -> np.ndarray:
    """``[S, T]``：1H 对数收益 ``log(close[k]/close[k−1])``（相邻两根都有效才定义，其余 NaN；第 0 列为 NaN）。"""
    close, valid = dense.close, dense.valid
    out = np.full(close.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        both = valid[:, 1:] & valid[:, :-1]
        out[:, 1:] = np.where(both, np.log(close[:, 1:] / close[:, :-1]), np.nan)
    return out


def _row_log_ret(row: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(row.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.where(valid[1:] & valid[:-1], np.log(row[1:] / row[:-1]), np.nan)
    return out


def _ols_beta_corr(rw: np.ndarray, bw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐行窗口 OLS 斜率（截断 [0.2, 2.5]）与相关系数：``rw`` / ``bw`` 形状 ``[n, L]``（NaN 为缺失）。"""
    ok = np.isfinite(rw) & np.isfinite(bw)
    cnt = ok.sum(axis=1)
    good = cnt >= BETA_MIN_PAIRS
    x = np.where(ok, rw, 0.0)
    y = np.where(ok, bw, 0.0)
    n = np.maximum(cnt, 1)
    mx = x.sum(axis=1) / n
    my = y.sum(axis=1) / n
    dx = np.where(ok, rw - mx[:, None], 0.0)
    dy = np.where(ok, bw - my[:, None], 0.0)
    cov = (dx * dy).sum(axis=1)
    vx = (dx * dx).sum(axis=1)
    vy = (dy * dy).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(good & (vy > 0), cov / vy, np.nan)
        corr = np.where(good & (vx > 0) & (vy > 0), cov / np.sqrt(vx * vy), np.nan)
    return np.clip(beta, *BETA_CLIP), np.clip(corr, -1.0, 1.0)


def build_probes(
    dense: DenseData, aux: dict[str, np.ndarray], sym_idx: np.ndarray, hour_idx: np.ndarray, market: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """按行计算 16 个探针（每行一个 ``(决策日, 合约)``，与预测行同序）。

    ``sym_idx`` / ``hour_idx`` 是每行在 ``dense`` 的合约 / 小时下标（``hour_idx`` 是 UTC 00:00 的决策小时）。
    ``aux`` / ``market`` 为与 ``dense`` 同小时轴的 ``[S, T]`` / ``[T]`` 数组（取 ``t − 1h`` 槽位 = 已闭合）。
    """
    sym_idx = np.asarray(sym_idx, dtype=np.int64)
    hour_idx = np.asarray(hour_idx, dtype=np.int64)
    n = sym_idx.size
    rmat = _log_ret_matrix(dense)
    # BTC / ETH 的 1H 收益与收盘
    btc_j, eth_j = dense.index_of(BTC_SYMBOL), dense.index_of(ETH_SYMBOL)
    rbtc = _row_log_ret(dense.close[btc_j], dense.valid[btc_j])
    reth = _row_log_ret(dense.close[eth_j], dense.valid[eth_j])

    # 窗口（均为已闭合 K 线：末槽 = h − 1）
    r168 = _win(rmat, sym_idx, hour_idx, BETA_WINDOW)  # [n, 168] 最近 168 根 bar 的 1H 收益
    r24 = r168[:, -24:]
    r4 = r168[:, -4:]
    b168 = _btc_win(rbtc, hour_idx, BETA_WINDOW)
    e168 = _btc_win(reth, hour_idx, BETA_WINDOW)
    b24 = b168[:, -24:]
    b4 = b168[:, -4:]
    e4 = e168[:, -4:]
    beta_btc, corr_btc = _ols_beta_corr(r168, b168)
    beta_eth, _ = _ols_beta_corr(r168, e168)

    last_valid = np.isfinite(r168[:, -1])  # 最后一根 bar（h−1）有有效收益
    # ret_24h / ret_4h（与 28 维同式：末槽有效才定义；NaN 收益按 0 计入和）
    with np.errstate(invalid="ignore"):
        ret24 = np.where(last_valid, np.nansum(np.where(np.isfinite(r24), r24, 0.0), axis=1), np.nan)
        ret4 = np.where(last_valid, np.nansum(np.where(np.isfinite(r4), r4, 0.0), axis=1), np.nan)
        rb24 = np.nansum(np.where(np.isfinite(b24), b24, 0.0), axis=1) if np.isfinite(b24[:, -1]).any() else np.full(n, np.nan)
        rb4 = np.nansum(np.where(np.isfinite(b4), b4, 0.0), axis=1)
        re4 = np.nansum(np.where(np.isfinite(e4), e4, 0.0), axis=1)
    rb24 = np.where(np.isfinite(b24[:, -1]), rb24, np.nan)
    rb4 = np.where(np.isfinite(b4[:, -1]), rb4, np.nan)
    re4 = np.where(np.isfinite(e4[:, -1]), re4, np.nan)

    abs_sum24 = np.nansum(np.abs(np.where(np.isfinite(r24), r24, 0.0)), axis=1)
    p_eff = np.where(last_valid, np.abs(ret24) / (abs_sum24 + 1e-8), np.nan)

    # 24 根 bar 的高 / 低 / 收盘（窗口 [h−24, h−1]）
    hi24 = _win(dense.high, sym_idx, hour_idx, 24)
    lo24 = _win(dense.low, sym_idx, hour_idx, 24)
    cl24 = _win(dense.close, sym_idx, hour_idx, 24)
    v24 = _win(dense.valid.astype(np.float64), sym_idx, hour_idx, 24) > 0
    hi_f = np.where(v24, hi24, -np.inf)
    lo_f = np.where(v24, lo24, np.inf)
    hh = hi_f.max(axis=1)
    ll = lo_f.min(axis=1)
    cnt24 = v24.sum(axis=1)
    c_last = np.where(v24[:, -1], cl24[:, -1], np.nan)
    rng = hh - ll + 1e-8
    p_upper = np.where((cnt24 >= 20) & np.isfinite(c_last), (hh - c_last) / rng, np.nan)
    p_lower = np.where((cnt24 >= 20) & np.isfinite(c_last), (c_last - ll) / rng, np.nan)

    # 24 根 1H 收益的样本偏度（要求 >= 23 个有效）
    p_skew = np.full(n, np.nan)
    n_ok24 = np.isfinite(r24).sum(axis=1)
    for i in np.flatnonzero(n_ok24 >= 23):
        vals = r24[i][np.isfinite(r24[i])]
        p_skew[i] = _sample_skew(vals)

    # 成交额加速：最近 6H 均值 ÷ 前 18H 均值（有效 K 线均值；截断 [0.1, 10] 后 log）
    qv = _win(dense.quote_volume, sym_idx, hour_idx, 24)
    qv_ok = np.isfinite(qv) & (qv > 0)
    q6 = np.where(qv_ok[:, -6:], qv[:, -6:], np.nan)
    q18 = np.where(qv_ok[:, :-6], qv[:, :-6], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        m6 = np.nanmean(q6, axis=1) if np.isfinite(q6).any() else np.full(n, np.nan)
        m18 = np.nanmean(q18, axis=1) if np.isfinite(q18).any() else np.full(n, np.nan)
        ratio = m6 / m18
    p_accel = np.where(np.isfinite(ratio) & (ratio > 0), np.log(np.clip(ratio, 0.1, 10.0)), np.nan)

    hlast = np.maximum(hour_idx - 1, 0)
    # G3：aux 面板（[S, T]）按 (symbol, h−1) 与 (symbol, h−25 / h−169)
    oi = aux["m5_oi_close"][sym_idx, hlast] if "m5_oi_close" in aux else np.full(n, np.nan)
    oi24 = aux["m5_oi_close"][sym_idx, np.maximum(hour_idx - 25, 0)] if "m5_oi_close" in aux else np.full(n, np.nan)
    oi168 = aux["m5_oi_close"][sym_idx, np.maximum(hour_idx - 169, 0)] if "m5_oi_close" in aux else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        oi_chg24 = np.clip(oi / oi24 - 1.0, -0.50, 0.50)
        oi_chg168 = np.clip(oi / oi168 - 1.0, -1.0, 1.0)
    oi_chg24 = np.where(np.isfinite(oi_chg24), oi_chg24, np.nan)
    oi_chg168 = np.where(np.isfinite(oi_chg168), oi_chg168, np.nan)
    p_div = np.sign(ret24) * oi_chg24
    top_pos = aux["m5_top_ls_pos_close"][sym_idx, hlast] if "m5_top_ls_pos_close" in aux else np.full(n, np.nan)
    top_pos24 = aux["m5_top_ls_pos_close"][sym_idx, np.maximum(hour_idx - 25, 0)] if "m5_top_ls_pos_close" in aux else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls_chg = np.clip(top_pos / top_pos24 - 1.0, -0.50, 0.50)
    ls_chg = np.where(np.isfinite(ls_chg), ls_chg, np.nan)

    # G4：基差与隐波交互
    prem = aux["premium_close"][sym_idx, :] if "premium_close" in aux else np.full((n, dense.n_hours), np.nan)
    prem24 = prem[np.arange(n)[:, None], hour_idx[:, None] - 24 + np.arange(24)[None, :]]
    prem72 = prem[np.arange(n)[:, None], hour_idx[:, None] - 72 + np.arange(72)[None, :]]
    prem_last = prem[np.arange(n), hlast]
    c24 = np.isfinite(prem24).sum(axis=1)
    with np.errstate(invalid="ignore"):
        mean24 = np.where(c24 >= 12, np.nanmean(np.where(np.isfinite(prem24), prem24, np.nan), axis=1), np.nan) if c24.any() else np.full(n, np.nan)
    p_basis_mean = np.where(np.isfinite(mean24), np.clip(mean24, -0.05, 0.05), np.nan)
    c72 = np.isfinite(prem72).sum(axis=1)
    mean72 = np.nanmean(prem72, axis=1) if c72.any() else np.full(n, np.nan)
    std72 = np.nanstd(prem72, axis=1, ddof=1) if c72.any() else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        z72 = (prem_last - mean72) / (std72 + 1e-8)
    p_basis_z = np.where((c72 >= 48) & np.isfinite(z72), np.clip(z72, -5.0, 5.0), np.nan)
    dvol_chg = market["btc_dvol_chg_24h"]
    dvol_val = dvol_chg[hlast] if dvol_chg.shape[0] == dense.n_hours else np.full(dense.n_hours, np.nan)
    p_beta_dvol = beta_btc * dvol_val

    return {
        "path_efficiency_24h": p_eff,
        "path_upper_wick_24h": p_upper,
        "path_lower_wick_24h": p_lower,
        "path_skew_24h": p_skew,
        "path_vol_accel_24h": p_accel,
        "xlag_btc_beta_resid_24h": ret24 - beta_btc * rb24,
        "xlag_btc_lead4h_gap": beta_btc * rb4 - ret4,
        "xlag_eth_lead4h_gap": beta_eth * re4 - ret4,
        "xlag_corr_btc_168h": corr_btc,
        "oi_chg_24h": oi_chg24,
        "oi_chg_168h": oi_chg168,
        "oi_price_div_24h": p_div,
        "ls_top_pos_chg_24h": ls_chg,
        "basis_24h_mean": p_basis_mean,
        "basis_72h_z": p_basis_z,
        "beta_x_dvol_chg_24h": p_beta_dvol,
    }


# --------------------------------------------------------------------------------------
# 标准化残差
# --------------------------------------------------------------------------------------
def _load_daily_rows(outputs_root: Path, run_key: str, group: str) -> pl.DataFrame:
    path = outputs_root / RUN_SPECS[run_key]["pred_dir"] / f"predictions_{group}.parquet"
    frame = pl.read_parquet(path)
    assert_dev_sealed(frame, path.name)
    return frame.filter(pl.col("timestamp").dt.hour() == 0).sort(["timestamp", "symbol"])


def standardized_residuals(y_true: np.ndarray, y_hat: np.ndarray, folds: np.ndarray, blocks: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐日标准化残差 ``e^(z) = z(y_res) − rho_hist_t · z(y_hat)``；返回 ``(e_z, y_res, rho_by_day)``。

    ``rho_hist_t``：仅用 ``fold < k`` 的已完成历史折（``blocks`` 的日截面 Spearman 均值）；第 0 折用 0.10。
    """
    n = y_true.size
    y_res = np.full(n, np.nan)
    for a, b in blocks:
        yb = y_true[a:b]
        ok = np.isfinite(yb)
        if ok.sum() >= 2:
            y_res[a:b] = np.where(ok, yb - float(yb[ok].mean()), np.nan)
    z_y = _zscore(y_res, blocks)
    z_s = _zscore(y_hat, blocks)
    day_ic = np.full(len(blocks), np.nan)
    for bi, (a, b) in enumerate(blocks):
        day_ic[bi] = spearman(y_hat[a:b], y_res[a:b])
    fold_of_day = np.array([int(folds[a]) for a, _ in blocks])
    rho_by_day = np.full(len(blocks), RESIDUAL_RHO_COLD)
    for k in range(int(folds.max()) + 1 if folds.size else 1):
        mask = fold_of_day == k
        if not mask.any():
            continue
        if k > 0:
            prev = np.isfinite(day_ic) & (fold_of_day < k)
            rho = float(day_ic[prev].mean()) if prev.any() else RESIDUAL_RHO_COLD
        else:
            rho = RESIDUAL_RHO_COLD
        rho_by_day[mask] = rho
    e_z = np.full(n, np.nan)
    for bi, (a, b) in enumerate(blocks):
        e_z[a:b] = z_y[a:b] - rho_by_day[bi] * z_s[a:b]
    return e_z, y_res, rho_by_day


def _worst_days(outputs_root: Path, run_key: str) -> list[str]:
    """从 0.08% 档三组账本的日收益中位数里取最差 10% 的 192 天。"""
    per_group: list[dict[str, float]] = []
    for g in GROUPS:
        ledger = read_ledger_csv(outputs_root, run_key, g)
        ts = ledger["timestamp"].str.to_datetime("%Y-%m-%dT%H:%M:%S%.3f%z", time_unit="ms")
        days = ts.dt.date().to_list()
        eq = ledger["equity"].to_numpy().astype(np.float64)
        day_eq: dict[str, float] = {}
        for d, e in zip(days, eq, strict=True):
            day_eq[d.isoformat()] = float(e)
        dates = sorted(day_eq)
        vals = np.array([day_eq[d] for d in dates])
        rets = vals / np.concatenate(([1.0], vals[:-1])) - 1.0
        per_group.append({d: float(r) for d, r in zip(dates, rets, strict=True)})
    days = sorted(per_group[0])
    median_ret = np.array([float(np.median([pg[d] for pg in per_group])) for d in days])
    order = np.argsort(median_ret, kind="stable")
    n = min(WORST_N, int(math.ceil(WORST_QUANTILE * len(days))))
    return [days[int(k)] for k in order[:n]]


def scan_residuals(
    outputs_root: str | Path, dense: DenseData, aux: dict[str, np.ndarray], market: dict[str, np.ndarray],
) -> dict[str, Any]:
    """对 ``BL_28_R1`` 与 ``MH_7030`` 的标准化残差做 16 探针扫描 + Phase 31B 架构决策矩阵。"""
    outputs_root = Path(outputs_root)
    base = _load_daily_rows(outputs_root, "BL_28_R1", "g1")
    day_col = [t.date().isoformat() for t in base["timestamp"].to_list()]
    # 连续日块（行已按 (timestamp, symbol) 排序）
    uniq_days: list[str] = []
    blocks: list[tuple[int, int]] = []
    start = 0
    for i in range(1, base.height + 1):
        if i == base.height or day_col[i] != day_col[start]:
            blocks.append((start, i))
            uniq_days.append(day_col[start])
            start = i
    block_days = uniq_days
    hour_idx = np.array([dense.hour_index(t) for t in base["timestamp"].to_list()], dtype=np.int64)
    sym_idx = np.array([dense.index_of(s) for s in base["symbol"].to_list()], dtype=np.int64)
    probes = build_probes(dense, aux, sym_idx, hour_idx, market)
    y_true = base["y_true"].to_numpy().astype(np.float64)
    results: dict[str, Any] = {}
    for target in ("BL_28_R1", "MH_7030"):
        frame = base if target == "BL_28_R1" else _load_daily_rows(outputs_root, target, "g1")
        if not (frame["timestamp"].to_list() == base["timestamp"].to_list() and frame["symbol"].to_list() == base["symbol"].to_list()):
            raise ValueError("预测行无法对齐")
        yhat = frame["y_hat"].to_numpy().astype(np.float64)
        folds = frame["fold"].to_numpy().astype(np.int64)
        e_z, y_res, _ = standardized_residuals(y_true, yhat, folds, blocks)
        day_arr = np.array(day_col)
        target_out: dict[str, Any] = {"probe": {}}
        for name in PROBE_ORDER:
            pr = probes[name]
            raw_ic = cs_spearman_daily(pr, y_res, blocks)
            res_ic = cs_spearman_daily(pr, e_z, blocks)
            sp_hat = cs_spearman_daily(pr, yhat, blocks)
            finite_sp = sp_hat[np.isfinite(sp_hat)]
            cov = np.isfinite(pr)
            target_out["probe"][name] = {
                "group": next(g for g, members in PROBE_GROUPS.items() if name in members),
                "coverage": {
                    "full": float(cov.mean()), "early": float(cov[day_arr <= EARLY_END].mean()),
                    "recent": float(cov[day_arr > EARLY_END].mean()),
                },
                "raw_ic": ic_summary(raw_ic, block_days),
                "residual_ic": ic_summary(res_ic, block_days),
                "corr_with_yhat": {
                    "mean_rho": float(finite_sp.mean()) if finite_sp.size else None,
                    "abs_mean_rho": float(abs(finite_sp.mean())) if finite_sp.size else None,
                    "mean_abs_rho": float(np.abs(finite_sp).mean()) if finite_sp.size else None,
                    "n_days": int(finite_sp.size),
                },
                "_res_ic_daily": res_ic,
            }
        results[target] = target_out

    worst = {"BL_28_R1": _worst_days(outputs_root, "BL_28_R1"), "REGIME_D": _worst_days(outputs_root, "REGIME_D")}
    worst_sets = {k: set(v) for k, v in worst.items()}
    for target in ("BL_28_R1", "MH_7030"):
        for name in PROBE_ORDER:
            per_day = results[target]["probe"][name].pop("_res_ic_daily")
            wd = {}
            for label, s in worst_sets.items():
                mask = np.array([d in s for d in block_days])
                vals = per_day[mask & np.isfinite(per_day)]
                wd[label] = {"n_days": int(vals.size), "mean_rank_ic": float(vals.mean()) if vals.size else None}
            results[target]["probe"][name]["worst_days"] = wd

    matrix: list[dict[str, Any]] = []
    for group, members in PROBE_GROUPS.items():
        rel = []
        for name in members:
            st = results["BL_28_R1"]["probe"][name]["residual_ic"]
            full, early, recent = st["full"], st["early"], st["recent"]
            icir = full["icir"]
            sign_consistent = bool(
                early["mean_rank_ic"] is not None and recent["mean_rank_ic"] is not None
                and early["mean_rank_ic"] * recent["mean_rank_ic"] > 0
            )
            rel.append({
                "probe": name, "abs_icir": abs(icir) if icir is not None else None,
                "full_rank_ic": full["mean_rank_ic"], "full_icir": icir, "early_rank_ic": early["mean_rank_ic"],
                "recent_rank_ic": recent["mean_rank_ic"], "sign_consistent": sign_consistent,
                "worst_bl_ic": results["BL_28_R1"]["probe"][name]["worst_days"]["BL_28_R1"]["mean_rank_ic"],
                "worst_regd_ic": results["BL_28_R1"]["probe"][name]["worst_days"]["REGIME_D"]["mean_rank_ic"],
                "abs_rho_yhat": results["BL_28_R1"]["probe"][name]["corr_with_yhat"]["abs_mean_rho"],
                "coverage_full": results["BL_28_R1"]["probe"][name]["coverage"]["full"],
            })
        scored = sorted(rel, key=lambda r: (-(r["abs_icir"] if r["abs_icir"] is not None else -1.0), r["probe"]))
        best = scored[0]
        n_signed = sum(1 for r in rel if r["early_rank_ic"] is not None and r["recent_rank_ic"] is not None)
        n_consistent = sum(1 for r in rel if r["sign_consistent"])
        matrix.append({
            "group": group, "label": GROUP_LABELS[group], "best_probe": best["probe"], "best_abs_icir": best["abs_icir"],
            "best_full_rank_ic": best["full_rank_ic"], "best_early_rank_ic": best["early_rank_ic"],
            "best_recent_rank_ic": best["recent_rank_ic"], "best_abs_rho_yhat": best["abs_rho_yhat"],
            "sign_consistency_rate": float(n_consistent / n_signed) if n_signed else None,
            "n_sign_consistent": n_consistent, "n_signed_probes": n_signed,
            "best_worst_bl_ic": best["worst_bl_ic"], "best_worst_regd_ic": best["worst_regd_ic"],
            "probes": scored,
        })
    matrix.sort(key=lambda r: -(r["best_abs_icir"] if r["best_abs_icir"] is not None else -1.0))
    return {
        "n_rows": int(base.height), "n_days": len(block_days),
        "targets": results,
        "worst_days": {"n": {k: len(v) for k, v in worst.items()}, "dates": worst},
        "decision_matrix": matrix,
        "note": "G1 ~ G4 族级排位按 BL_28_R1 标准化残差全期 |ICIR|（族内最强探针）排序；sign_consistency_rate 为早期与近期 RankIC 同号的探针比例",
    }
