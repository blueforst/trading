"""【独立 AI 线 · 阶段三十四 Track 2 开关 A】8 维纯内生跨币 / 路径 / 基差结构特征（docs/PHASE34_REGISTER.md 口径 K34-3；默认关闭）。

Phase 31A 的 16 探针残差扫描查明，现役 ``BL_28_R1`` / ``MH_7030`` 遗漏最大、100% 覆盖且两时代同号的纯内生信息集中在 G2（跨币种领涨-滞后与
动态 Beta）、G4（永续基差）与 G1（24H 影线动力学）。本模块把其中登记的 8 个探针按**同一公式**实现在独立 AI 线内（只依赖既有 ``DensePanel``
与扩展面板的 ``premium_close``；源码层不导入阶段三十一-A 的残差扫描包，测试层逐位核对两者同输入的 8 列误差 ``<= 1e-12``）：

1. ``xlag_corr_btc_168h``：过去 168 根 1H 对数收益与 BTC 的滚动 Pearson 相关（共同有效 bar ``>= 152`` 才定义，截断 ``[-1, 1]``）；
2. ``xlag_btc_beta_resid_24h``：``ret_24h − beta_btc_168h × ret_btc_24h``（``beta_btc`` 为 168H OLS 斜率，截断 ``[0.2, 2.5]``）；
3. ``xlag_btc_lead4h_gap``：``beta_btc_168h × ret_btc_4h − ret_4h``；
4. ``xlag_eth_lead4h_gap``：``beta_eth_168h × ret_eth_4h − ret_4h``（参照 ``ETH/USDT:USDT``）；
5. ``path_lower_wick_24h``：``(close[h−1] − min_low_24h) / (max_high_24h − min_low_24h + 1e-8)``（有效 bar ``>= 20`` 且末根有效）；
6. ``path_efficiency_24h``：``|ret_24h| / (Σ|r_1h| + 1e-8)``（末根有效）；
7. ``basis_24h_mean``：``premium_close`` 过去 24H 均值（有效 ``>= 12``，截断 ``±0.05``）；
8. ``basis_72h_z``： ``(premium_close[h−1] − mean_72h) / (std_72h_ddof1 + 1e-8)``（有效 ``>= 48``，截断 ``±5``）。

全部窗口严格为 ``[h − W, h − 1]`` 的已闭合 K 线（``h`` 是决策时点的小时下标；全 6 个 UTC 时点同一公式、0 滞后）。登记勘误 3.1：常数以
阶段三十一-A 残差扫描包 ``residuals.py::build_probes`` 的定义为准（``BETA_MIN_PAIRS = 152``、``BETA_CLIP = (0.2, 2.5)``、残差与 4H 领涨差不截断），矩阵里
``beta_min_valid 120 / beta_clip [−3, 5] / resid / lead 截断`` 四项是规格书写作勘误。只有纯函数。
"""
from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np

from .universe import DensePanel

WINDOW_KEY = "xsec_struct_features"
N_XSEC_STRUCT = 8
FEATURES: tuple[str, ...] = (
    "xlag_corr_btc_168h", "xlag_btc_beta_resid_24h", "xlag_btc_lead4h_gap", "xlag_eth_lead4h_gap",
    "path_lower_wick_24h", "path_efficiency_24h", "basis_24h_mean", "basis_72h_z",
)
BTC_SYMBOL, ETH_SYMBOL = "BTC/USDT:USDT", "ETH/USDT:USDT"
BETA_WINDOW, BETA_MIN_PAIRS = 168, 152
BETA_CLIP = (0.2, 2.5)
WICK_WINDOW, WICK_MIN_VALID = 24, 20
BASIS_24H_WINDOW, BASIS_24H_MIN_VALID, BASIS_24H_CLIP = 24, 12, (-0.05, 0.05)
BASIS_72H_WINDOW, BASIS_72H_MIN_VALID, BASIS_72H_Z_CLIP = 72, 48, (-5.0, 5.0)
EPS = 1e-8
CHUNK_ROWS = 50_000  # 逐行计算：分块只限制 [n, 168] 视图的物化内存，不改变任何一个数


def _win(arr: np.ndarray, sym_idx: np.ndarray, hour_idx: np.ndarray, length: int) -> np.ndarray:
    """``arr`` 形状 ``[S, T]`` → 每行窗口 ``arr[sym, hour − length : hour]``，形状 ``[n, length]``（与 build_probes 的 ``_win`` 同式）。"""
    view = np.lib.stride_tricks.sliding_window_view(arr, length, axis=1)
    return view[sym_idx, hour_idx - length]


def _ref_win(row: np.ndarray, hour_idx: np.ndarray, length: int) -> np.ndarray:
    """单条参照序列 ``[T]`` → 每行窗口 ``[hour − length, hour)``，形状 ``[n, length]``（与 build_probes 的 ``_btc_win`` 同式）。"""
    return row[hour_idx[:, None] - length + np.arange(length)[None, :]]


def _log_ret_matrix(dense: DensePanel) -> np.ndarray:
    """``[S, T]``：1H 对数收益 ``log(close[k] / close[k−1])``（相邻两根都有效才定义，其余 NaN；第 0 列为 NaN）。"""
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
    """逐行窗口 OLS 斜率（截断 ``BETA_CLIP``）与相关系数：``rw`` / ``bw`` 形状 ``[n, L]``（NaN 为缺失；共同有效 ``>= BETA_MIN_PAIRS`` 才定义）。"""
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


def _nansum_where(values: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nansum(np.where(np.isfinite(values), values, 0.0), axis=1)


def xsec_struct_block(
    dense: DensePanel, premium_close: np.ndarray, sym_idx: np.ndarray, hour_idx: np.ndarray, *, btc_idx: int | None, eth_idx: int | None,
) -> dict[str, np.ndarray]:
    """一块样本行（``sym_idx`` / ``hour_idx`` 是每行在 ``dense`` 的合约 / 小时下标）的 8 维特征。``premium_close`` 是与 ``dense`` 同一 ``[S, T]`` 轴的溢价收盘；
    ``btc_idx`` / ``eth_idx`` 是参照合约在 ``dense`` 里的下标（面板里没有该参照时给 ``None``，相关特征整列 NaN）。"""
    sym_idx = np.asarray(sym_idx, dtype=np.int64)
    hour_idx = np.asarray(hour_idx, dtype=np.int64)
    n = sym_idx.size
    rmat = _log_ret_matrix(dense)
    r168 = _win(rmat, sym_idx, hour_idx, BETA_WINDOW)  # [n, 168] 最近 168 根已闭合 bar 的 1H 收益
    r24, r4 = r168[:, -24:], r168[:, -4:]
    beta_btc = beta_eth = corr_btc = np.full(n, np.nan)
    rb24 = rb4 = re4 = np.full(n, np.nan)
    if btc_idx is not None:
        rbtc = _row_log_ret(dense.close[btc_idx], dense.valid[btc_idx])
        b168 = _ref_win(rbtc, hour_idx, BETA_WINDOW)
        b24, b4 = b168[:, -24:], b168[:, -4:]
        beta_btc, corr_btc = _ols_beta_corr(r168, b168)
        with np.errstate(invalid="ignore"):  # 末槽有效才定义；NaN 收益按 0 计入和（与 build_probes 同式）
            rb24 = _nansum_where(b24) if np.isfinite(b24[:, -1]).any() else np.full(n, np.nan)
            rb4 = _nansum_where(b4)
        rb24 = np.where(np.isfinite(b24[:, -1]), rb24, np.nan)
        rb4 = np.where(np.isfinite(b4[:, -1]), rb4, np.nan)
    if eth_idx is not None:
        reth = _row_log_ret(dense.close[eth_idx], dense.valid[eth_idx])
        e168 = _ref_win(reth, hour_idx, BETA_WINDOW)
        e4 = e168[:, -4:]
        beta_eth, _ = _ols_beta_corr(r168, e168)
        with np.errstate(invalid="ignore"):
            re4 = _nansum_where(e4)
        re4 = np.where(np.isfinite(e4[:, -1]), re4, np.nan)
    last_valid = np.isfinite(r168[:, -1])  # 最后一根 bar（h−1）有有效收益
    with np.errstate(invalid="ignore"):
        ret24 = np.where(last_valid, _nansum_where(r24), np.nan)
        ret4 = np.where(last_valid, _nansum_where(r4), np.nan)
    abs_sum24 = _nansum_where(np.abs(r24))
    with np.errstate(invalid="ignore"):
        p_eff = np.where(last_valid, np.abs(ret24) / (abs_sum24 + EPS), np.nan)
    hi24, lo24, cl24 = (_win(getattr(dense, name), sym_idx, hour_idx, WICK_WINDOW) for name in ("high", "low", "close"))
    v24 = _win(dense.valid.astype(np.float64), sym_idx, hour_idx, WICK_WINDOW) > 0
    hh = np.where(v24, hi24, -np.inf).max(axis=1)
    ll = np.where(v24, lo24, np.inf).min(axis=1)
    cnt24 = v24.sum(axis=1)
    c_last = np.where(v24[:, -1], cl24[:, -1], np.nan)
    with np.errstate(invalid="ignore"):
        p_lower = np.where((cnt24 >= WICK_MIN_VALID) & np.isfinite(c_last), (c_last - ll) / (hh - ll + EPS), np.nan)
    # 逐行取溢价窗口：直接按 (合约, 小时) 成对取下标，只物化 [n, 24] / [n, 72]；严禁先按 sym_idx 把整条 [S, T] 溢价矩阵逐行复制（那是 [n, T] 的大数组：
    # 真实开发面板上一块 50,000 行 × 56,232 小时 ≈ 20.9 GiB，两个训练场同时起 6 个子进程时提交内存不够，4 个子进程在建世界时就崩了）
    cols24 = hour_idx[:, None] - BASIS_24H_WINDOW + np.arange(BASIS_24H_WINDOW)[None, :]
    cols72 = hour_idx[:, None] - BASIS_72H_WINDOW + np.arange(BASIS_72H_WINDOW)[None, :]
    prem24 = premium_close[sym_idx[:, None], cols24]
    prem72 = premium_close[sym_idx[:, None], cols72]
    prem_last = premium_close[sym_idx, np.maximum(hour_idx - 1, 0)]
    c24 = np.isfinite(prem24).sum(axis=1)
    c72 = np.isfinite(prem72).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 整行缺失的 nanmean / nanstd 只给 NaN，不需要 All-NaN 告警
        with np.errstate(invalid="ignore"):
            mean24 = np.where(c24 >= BASIS_24H_MIN_VALID, np.nanmean(np.where(np.isfinite(prem24), prem24, np.nan), axis=1), np.nan) if c24.any() else np.full(n, np.nan)
            mean72 = np.nanmean(prem72, axis=1) if c72.any() else np.full(n, np.nan)
            std72 = np.nanstd(prem72, axis=1, ddof=1) if c72.any() else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        z72 = (prem_last - mean72) / (std72 + EPS)
    return {
        "xlag_corr_btc_168h": corr_btc,
        "xlag_btc_beta_resid_24h": ret24 - beta_btc * rb24,
        "xlag_btc_lead4h_gap": beta_btc * rb4 - ret4,
        "xlag_eth_lead4h_gap": beta_eth * re4 - ret4,
        "path_lower_wick_24h": p_lower,
        "path_efficiency_24h": p_eff,
        "basis_24h_mean": np.where(np.isfinite(mean24), np.clip(mean24, *BASIS_24H_CLIP), np.nan),
        "basis_72h_z": np.where((c72 >= BASIS_72H_MIN_VALID) & np.isfinite(z72), np.clip(z72, *BASIS_72H_Z_CLIP), np.nan),
    }


def xsec_struct_features(
    dense: DensePanel, premium_close: np.ndarray, sym_idx: np.ndarray, hour_idx: np.ndarray, *, btc_symbol: str = BTC_SYMBOL,
) -> np.ndarray:
    """全部样本行的 8 维特征 ``[n, 8]``（列序 = :data:`FEATURES`）；分块逐行计算，与一次算完逐位相同。"""
    premium_close = np.asarray(premium_close, dtype=np.float64)
    if premium_close.shape != dense.valid.shape:
        raise ValueError(f"premium_close 的形状 {premium_close.shape} 与稠密面板 {dense.valid.shape} 不一致")
    sym_idx = np.asarray(sym_idx, dtype=np.int64)
    hour_idx = np.asarray(hour_idx, dtype=np.int64)
    n = sym_idx.size
    out = np.full((n, N_XSEC_STRUCT), np.nan)
    btc_idx = dense.index_of(btc_symbol) if btc_symbol in dense.symbols else None
    eth_idx = dense.index_of(ETH_SYMBOL) if ETH_SYMBOL in dense.symbols else None
    if n and (hour_idx.min() < BASIS_72H_WINDOW or hour_idx.max() >= dense.n_hours):
        raise ValueError(f"决策时点的小时下标必须落在 [{BASIS_72H_WINDOW}, {dense.n_hours}) 内（最长的 72H 窗口要全部已闭合）")
    for low in range(0, n, CHUNK_ROWS):
        part = slice(low, min(low + CHUNK_ROWS, n))
        block = xsec_struct_block(dense, premium_close, sym_idx[part], hour_idx[part], btc_idx=btc_idx, eth_idx=eth_idx)
        out[part] = np.column_stack([block[name] for name in FEATURES])
    return out


def attach(table: Any, dense: DensePanel, premium_close: np.ndarray, *, btc_symbol: str = BTC_SYMBOL) -> Any:
    """把 8 维特征列追加到 ``SampleTable.tab`` 之后（总宽 = 原宽 + 8；原表整行为 NaN 的不合格样本，追加列同样 NaN）。返回新样本表，不改入参。"""
    extra = xsec_struct_features(dense, premium_close, table.symbol_idx, table.hour_idx, btc_symbol=btc_symbol)
    if extra.shape[0] != np.asarray(table.tab).shape[0]:
        raise ValueError("xsec_struct_features 的行数与样本表不一致")
    extra[np.isnan(np.asarray(table.tab)).all(axis=1)] = np.nan
    return dataclasses.replace(table, tab=np.concatenate([np.asarray(table.tab), extra], axis=1))


__all__ = [
    "BASIS_24H_CLIP", "BASIS_24H_MIN_VALID", "BASIS_24H_WINDOW", "BASIS_72H_MIN_VALID", "BASIS_72H_WINDOW", "BASIS_72H_Z_CLIP", "BETA_CLIP", "BETA_MIN_PAIRS",
    "BETA_WINDOW", "BTC_SYMBOL", "CHUNK_ROWS", "EPS", "ETH_SYMBOL", "FEATURES", "N_XSEC_STRUCT", "WICK_MIN_VALID", "WICK_WINDOW", "WINDOW_KEY", "attach",
    "xsec_struct_block", "xsec_struct_features",
]
