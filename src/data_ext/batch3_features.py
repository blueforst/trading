"""【数据扩展底座 · Batch 3 特征】四个源的长表 → 开发窗小时轴上的派生列与逐列因果证明（docs/PHASE29_REGISTER.md 口径 K29-3 ~ K29-8）。

全部计算都是纯函数：输入是 :mod:`src.data_ext.batch3` 读回的长表（各带 ``available_time``）与开发面板里 BTC / ETH 的资金费率，输出是
``timestamp`` 逐小时一行（1H UTC 整点）的列字典，外加每个派生列在该小时**用到的最晚一条记录的** ``available_time``（因果证明）。
时点 ``t`` 的值只用 ``available_time ≤ t`` 的记录：

* 日频源（FRED / DefiLlama）按可用日 as-of 取最近一条已发布的观测（周末 / 节假日只前向沿用，绝不插值）；「n 个观测前的变化」按观测序号回看；
* 季度合约期限结构取 ``[t − 1h, t)`` 已闭合 K 线的收盘，``DTE`` 用该 K 线的收盘时刻算；
* 资金费剪刀差：Deribit 的小时资金在 ``timestamp`` 已知，窗口 ``(t − 24h, t]``；Binance 的结算费率按「该小时的行在 ``t = timestamp + 1h`` 可用」
  计，窗口 ``[t − 24h, t)``——两边覆盖同一段已发生的结算。

某个源不可获得时，调用方把对应输入置 ``None``：该源的全部列记 NaN、可得标志记 ``0.0``（口径 K29-7）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from ..config import UTC
from .batch2 import HOUR_MS, assert_before_seal
from .batch3 import CM_BASIS_CLIP, CM_DTE_RANGE, CM_QUARTERLY, cm_expiry

DAY_MS = 86_400_000
PANEL_START = datetime(2020, 1, 1, tzinfo=UTC)
PANEL_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
FRED_SERIES = ("VIXCLS", "DGS10", "DGS2", "DTWEXBGS", "BAMLH0A0HYM2", "NASDAQCOM")
FUNDING_MIN_SHARE = 0.90  # 窗口内有效小时占比低于它记 NaN（24h 窗 ≥ 22 / 168h 窗 ≥ 152 个 Deribit 小时；Binance 按 8h 结算 ≥ 8 / 56 个）
LLAMA_VOL_WINDOW = 7
LLAMA_VOL_LAG = 30

FRED_COLUMNS: tuple[str, ...] = ("vix_level", "vix_chg_20d", "dxy_chg_30d", "hy_oas_level", "hy_oas_chg_30d", "us10y_chg_30d", "us_curve_10y_2y", "nasdaq_ret_30d")
CM_COLUMNS: tuple[str, ...] = ("btc_q_front_basis_ann", "btc_q_next_basis_ann", "btc_term_slope", "eth_q_front_basis_ann", "eth_btc_basis_spread")
FUNDING_COLUMNS: tuple[str, ...] = ("deribit_binance_btc_fund_spread_24h", "deribit_binance_btc_fund_spread_7d", "deribit_binance_eth_fund_spread_7d")
LLAMA_COLUMNS: tuple[str, ...] = ("defi_tvl_chg_30d", "sol_eth_tvl_ratio_chg_30d", "dex_vol_chg_30d")
DIAG_COLUMNS: tuple[str, ...] = (
    "btc_front_dte", "eth_front_dte", "btc_n_valid_contracts", "deribit_btc_interest_24h", "deribit_eth_interest_24h", "binance_btc_fund_24h",
    "defi_tvl_level", "dex_vol_level", "fred_vix_avail_ms",
)
AVAIL_FLAGS: tuple[str, ...] = ("fred_avail", "cm_avail", "funding_avail", "defillama_avail")
FRED_LAG_SUFFIX, LLAMA_LAG_SUFFIX = "_lag3", "_lag2"
FRED_SENS_COLUMNS: tuple[str, ...] = tuple(f"{name}{FRED_LAG_SUFFIX}" for name in FRED_COLUMNS)
LLAMA_SENS_COLUMNS: tuple[str, ...] = tuple(f"{name}{LLAMA_LAG_SUFFIX}" for name in LLAMA_COLUMNS)
BATCH3_COLUMNS: tuple[str, ...] = (*FRED_COLUMNS, *FRED_SENS_COLUMNS, *CM_COLUMNS, *FUNDING_COLUMNS, *LLAMA_COLUMNS, *LLAMA_SENS_COLUMNS, *DIAG_COLUMNS, *AVAIL_FLAGS)
BATCH2_MARKET_COLUMNS: tuple[str, ...] = (
    "stable_mcap_chg_30d", "btc_iv_rv_spread", "btc_dvol_chg_24h", "cb_btc_vol_share_24h", "dvol_avail", "stable_mcap_chg_30d_lag2d",
)
PERPS = ("BTC/USDT:USDT", "ETH/USDT:USDT")
PERP_OF_COIN = {"BTC": "BTC/USDT:USDT", "ETH": "ETH/USDT:USDT"}


def epoch_ms(value: datetime) -> int:
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def hour_axis(start: datetime = PANEL_START, end: datetime = PANEL_END) -> tuple[np.ndarray, int]:
    """``[start, end]``（两端都含、整点）的小时轴 → ``(t_ms, n_hours)``。"""
    for moment in (start, end):
        if moment.tzinfo is None or moment.minute or moment.second or moment.microsecond:
            raise ValueError(f"小时轴的两端必须是带时区的整点：{start!r} ~ {end!r}")
    first, last = epoch_ms(start), epoch_ms(end)
    if last < first or (last - first) % HOUR_MS:
        raise ValueError("小时轴的两端相差不是整小时")
    return first + np.arange((last - first) // HOUR_MS + 1, dtype=np.int64) * HOUR_MS, int((last - first) // HOUR_MS) + 1


@dataclass(frozen=True)
class Batch3Inputs:
    """面板导出用到的全部输入（都只含 ``2026-06-01`` 之前的数据；不可获得的源为 ``None``）。"""

    fred: pl.DataFrame | None  # batch3 的 fred_macro_1d 长表
    cm: pl.DataFrame | None  # binance_cm_quarterly_1h 长表（季度合约 + 永续）
    funding: pl.DataFrame | None  # deribit_perp_funding_1h 长表
    llama: dict[str, pl.DataFrame] | None  # defillama_onchain_1d：端点名 → 长表
    binance_funding: pl.DataFrame  # 开发面板里 BTC / ETH 的行：symbol / timestamp / funding_rate（结算费率挂在该小时的行上）


def _grid(ms: np.ndarray, values: np.ndarray, origin: int, n: int) -> np.ndarray:
    """``(纪元毫秒, 值)`` → 从 ``origin`` 起 ``n`` 个整点的小时网格（缺的槽位 NaN，重复槽位保留最后一个）。"""
    out = np.full(n, np.nan)
    if ms.size:
        index = (ms - origin) // HOUR_MS
        keep = (index >= 0) & (index < n) & ((ms - origin) % HOUR_MS == 0)
        out[index[keep]] = values[keep]
    return out


def _window_sum(grid: np.ndarray, width: int, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    """逐小时窗口 ``(t − width·1h, t]`` 内有限值之和与个数（窗口终点 = 该小时）；个数不足 ``min_count`` 记 NaN。"""
    finite = np.isfinite(grid)
    count = np.concatenate((np.zeros(1), np.cumsum(finite)))
    total = np.concatenate((np.zeros(1), np.cumsum(np.where(finite, grid, 0.0))))
    pad = np.full(width, np.nan)  # 与网格下标对齐：下标 i（≥ width）的窗口是 (i − width, i]，前面的槽位没有完整窗口
    counts = np.concatenate((np.zeros(width), count[width:] - count[:-width]))
    sums = np.concatenate((pad, total[width:] - total[:-width]))
    return np.where(counts >= min_count, sums, np.nan), counts


# --------------------------------------------------------------------------------------
# 源 1 FRED：按可用日 as-of；「n 个观测前的变化」按观测序号回看
# --------------------------------------------------------------------------------------
def _asof(avail: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """每个时点 ``t`` 最近一条 ``available_time ≤ t`` 的记录下标（没有 = −1）。``avail`` 必须升序。"""
    return np.searchsorted(avail, t_ms, side="right") - 1


def fred_features(fred: pl.DataFrame | None, t_ms: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """FRED 六条序列 → 8 个派生列 + ``T−3`` 对照列 + 因果证明（每列在该小时用到的最晚 ``available_time``）。"""
    out: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in (*FRED_COLUMNS, *FRED_SENS_COLUMNS, "fred_vix_avail_ms")}
    proof: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in out}
    if fred is None:
        return out, proof
    per: dict[str, pl.DataFrame] = {}
    for series in FRED_SERIES:
        part = fred.filter(pl.col("series") == series).sort("obs_date")
        if part.select(pl.struct("obs_date").n_unique()).item() != part.height:
            raise ValueError(f"FRED {series} 的 obs_date 有重复")
        per[series] = part

    def series_arrays(series: str, sens: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        part = per[series]
        avail = (part["available_time_sens" if sens else "available_time"].dt.epoch("ms").to_numpy()).astype(np.int64)
        return part["value"].to_numpy().astype(np.float64), avail, np.ones(part.height, dtype=bool)

    def curve_arrays(sens: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        joined = per["DGS10"].join(per["DGS2"], on="obs_date", how="inner", suffix="_dgs2")
        avail10 = joined["available_time"].dt.epoch("ms").to_numpy().astype(np.int64)
        avail2 = joined[f"available_time{'_sens' if sens else ''}_dgs2"].dt.epoch("ms").to_numpy().astype(np.int64)
        return joined["value"].to_numpy().astype(np.float64) - joined["value_dgs2"].to_numpy().astype(np.float64), np.maximum(avail10, avail2), np.ones(joined.height, dtype=bool)

    def level(series: str, name: str, sens: bool) -> None:
        values, avail, _ = series_arrays(series, sens)
        k = _asof(avail, t_ms)
        has = k >= 0
        out[name][has] = values[k[has]]
        proof[name][has] = avail[k[has]]

    def change(series: str, n_obs: int, name: str, sens: bool) -> None:
        values, avail, _ = series_arrays(series, sens)
        k = _asof(avail, t_ms)
        has = (k >= n_obs) & np.isfinite(values[np.maximum(k, 0)])
        base = values[np.maximum(k, 0) - n_obs]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(has & np.isfinite(base) & (base != 0.0), values[np.maximum(k, 0)] / base - 1.0, np.nan)
        proof[name][has] = avail[np.maximum(k, 0)[has]]

    def curve(name: str, sens: bool) -> None:
        values, avail, _ = curve_arrays(sens)
        k = _asof(avail, t_ms)
        has = k >= 0
        out[name][has] = values[k[has]]
        proof[name][has] = avail[k[has]]

    for sens, suffix in ((False, ""), (True, FRED_LAG_SUFFIX)):
        level("VIXCLS", f"vix_level{suffix}", sens)
        change("VIXCLS", 20, f"vix_chg_20d{suffix}", sens)
        change("DTWEXBGS", 30, f"dxy_chg_30d{suffix}", sens)
        level("BAMLH0A0HYM2", f"hy_oas_level{suffix}", sens)
        change("BAMLH0A0HYM2", 30, f"hy_oas_chg_30d{suffix}", sens)
        change("DGS10", 30, f"us10y_chg_30d{suffix}", sens)
        curve(f"us_curve_10y_2y{suffix}", sens)
        change("NASDAQCOM", 30, f"nasdaq_ret_30d{suffix}", sens)
    values, avail, _ = series_arrays("VIXCLS", False)
    k = _asof(avail, t_ms)
    out["fred_vix_avail_ms"] = np.where(k >= 0, avail[np.maximum(k, 0)], np.nan)
    return out, proof


# --------------------------------------------------------------------------------------
# 源 2 Binance COIN-M 季度合约：期限结构曲线
# --------------------------------------------------------------------------------------
def _contract_grid(frame: pl.DataFrame, contract: str, bar_ms: np.ndarray) -> np.ndarray:
    part = frame.filter(pl.col("contract") == contract)
    ms = part["open_time"].dt.epoch("ms").to_numpy().astype(np.int64)
    return _grid(ms, part["close"].to_numpy().astype(np.float64), int(bar_ms[0]), bar_ms.size)


def cm_features(cm: pl.DataFrame | None, t_ms: np.ndarray, expiry_of: dict[str, datetime]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """每个时点 ``t`` 用 ``[t − 1h, t)`` 已闭合 K 线：``DTE ∈ [14, 180]`` 的有效季度合约按到期日升序取 ``front`` / ``next``，
    ``basis_ann = clip((F / S − 1) × 365 / DTE, ±1.50)``（``S`` = 同路径永续 ``*_PERP`` 的收盘）；``DTE`` 用该 K 线的收盘时刻算。"""
    names = (*CM_COLUMNS, "btc_front_dte", "eth_front_dte", "btc_n_valid_contracts")
    out: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    proof: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    if cm is None:
        return out, proof
    bar_ms = t_ms - HOUR_MS  # 决策时点 t 用 [t − 1h, t) 这根已闭合 K 线
    close_ms = bar_ms + HOUR_MS  # 该 K 线的收盘时刻 = available_time
    quarterly = sorted((contract for contract in cm["contract"].unique().to_list() if contract in expiry_of), key=expiry_of.get)  # type: ignore[arg-type]
    if quarterly:
        front_of = {coin: np.full(t_ms.size, np.nan) for coin in ("BTC", "ETH")}
        for coin in ("BTC", "ETH"):
            contracts = [contract for contract in quarterly if contract.startswith(coin)]
            if not contracts:  # 这个币种没有任何季度合约：全部列保持 NaN
                continue
            spot = _contract_grid(cm, f"{coin}USD_PERP", bar_ms)
            futures = np.vstack([_contract_grid(cm, contract, bar_ms) for contract in contracts])  # [合约, 时点]
            expiry_ms = np.array([epoch_ms(expiry_of[contract]) for contract in contracts], dtype=np.int64)[:, None]
            with np.errstate(invalid="ignore"):
                dte = (expiry_ms - close_ms[None, :]) / DAY_MS
                valid = np.isfinite(futures) & np.isfinite(spot)[None, :] & (dte >= CM_DTE_RANGE[0]) & (dte <= CM_DTE_RANGE[1])
            order = np.cumsum(valid, axis=0)  # 第 1 个有效合约 = front，第 2 个 = next（合约已按到期日升序）
            rows = np.arange(t_ms.size)

            def pick(rank: int, order: np.ndarray = order, futures: np.ndarray = futures, dte: np.ndarray = dte, rows: np.ndarray = rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                hit = order == rank
                has = hit.any(axis=0)
                index = np.argmax(hit, axis=0)
                return np.where(has, futures[index, rows], np.nan), np.where(has, dte[index, rows], np.nan), has

            f_front, dte_front, has_front = pick(1)
            f_next, dte_next, has_next = pick(2)
            with np.errstate(invalid="ignore", divide="ignore"):
                basis_front = np.clip((f_front / spot - 1.0) * 365.0 / dte_front, -CM_BASIS_CLIP, CM_BASIS_CLIP)
                basis_next = np.clip((f_next / spot - 1.0) * 365.0 / dte_next, -CM_BASIS_CLIP, CM_BASIS_CLIP)
            out[f"{coin.lower()}_q_front_basis_ann"] = np.where(has_front, basis_front, np.nan)
            out[f"{coin.lower()}_q_next_basis_ann"] = np.where(has_next, basis_next, np.nan)
            out[f"{coin.lower()}_front_dte"] = np.where(has_front, dte_front, np.nan)
            front_of[coin] = np.where(has_front, basis_front, np.nan)
            if coin == "BTC":
                out["btc_n_valid_contracts"] = valid.sum(axis=0)
                both = has_front & has_next
                out["btc_term_slope"] = np.where(both, basis_next - basis_front, np.nan)
                proof["btc_term_slope"][both] = close_ms[both]
                proof["btc_q_next_basis_ann"][has_next] = close_ms[has_next]
                proof["btc_n_valid_contracts"][:] = close_ms
            for name in (f"{coin.lower()}_q_front_basis_ann", f"{coin.lower()}_front_dte"):
                proof[name][has_front] = close_ms[has_front]
        both = np.isfinite(front_of["BTC"]) & np.isfinite(front_of["ETH"])
        out["eth_btc_basis_spread"] = np.where(both, front_of["ETH"] - front_of["BTC"], np.nan)
        proof["eth_btc_basis_spread"][both] = close_ms[both]
    return out, proof


# --------------------------------------------------------------------------------------
# 源 3 Deribit 资金费：与 Binance 的跨所剪刀差
# --------------------------------------------------------------------------------------
def funding_features(
    funding: pl.DataFrame | None, binance_funding: pl.DataFrame, t_ms: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """窗口 ``(t − W, t]``：Deribit 的小时资金按 ``timestamp`` 计入；Binance 的结算费率挂在该小时的行上、在 ``timestamp + 1h`` 计入。"""
    names = (*FUNDING_COLUMNS, "deribit_btc_interest_24h", "deribit_eth_interest_24h", "binance_btc_fund_24h")
    out: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    proof: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    if funding is None:
        return out, proof
    origin, n = int(t_ms[0]) - 168 * HOUR_MS, t_ms.size + 168
    der: dict[str, np.ndarray] = {}
    for instrument in ("BTC-PERPETUAL", "ETH-PERPETUAL"):
        part = funding.filter(pl.col("instrument") == instrument)
        ms = part["stamp"].dt.epoch("ms").to_numpy().astype(np.int64)
        der[instrument] = _grid(ms, part["interest_1h"].to_numpy().astype(np.float64), origin, n)
    bnc: dict[str, np.ndarray] = {}
    for symbol in PERPS:
        part = binance_funding.filter(pl.col("symbol") == symbol)
        ms = part["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64) + HOUR_MS  # 该小时的行在 timestamp + 1h 可用
        bnc[symbol] = _grid(ms, part["funding_rate"].to_numpy().astype(np.float64), origin, n)
    tails = slice(168, n)  # 与 t_ms 对齐：网格起点比小时轴早 168 小时
    sums: dict[str, dict[int, np.ndarray]] = {}
    grids = {**{f"der:{name}": value for name, value in der.items()}, **{f"bnc:{name}": value for name, value in bnc.items()}}
    for key, grid in grids.items():
        per_day = 8 if key.startswith("bnc:") else 24  # Binance 每 8 小时结算一次，Deribit 每小时一条
        sums[key] = {width: _window_sum(grid, width, math.ceil(width / 24 * per_day * FUNDING_MIN_SHARE))[0] for width in (24, 168)}
    btc, eth = "BTC/USDT:USDT", "ETH/USDT:USDT"
    out["deribit_btc_interest_24h"] = sums["der:BTC-PERPETUAL"][24][tails]
    out["deribit_eth_interest_24h"] = sums["der:ETH-PERPETUAL"][24][tails]
    out["binance_btc_fund_24h"] = sums[f"bnc:{btc}"][24][tails]
    out["deribit_binance_btc_fund_spread_24h"] = sums["der:BTC-PERPETUAL"][24][tails] - sums[f"bnc:{btc}"][24][tails]
    out["deribit_binance_btc_fund_spread_7d"] = sums["der:BTC-PERPETUAL"][168][tails] - sums[f"bnc:{btc}"][168][tails]
    out["deribit_binance_eth_fund_spread_7d"] = sums["der:ETH-PERPETUAL"][168][tails] - sums[f"bnc:{eth}"][168][tails]
    for name in names:  # 窗口右端就是 t：该小时用到的最晚记录不晚于 t
        proof[name] = np.where(np.isfinite(out[name]), t_ms, np.nan)
    return out, proof


# --------------------------------------------------------------------------------------
# 源 4 DefiLlama：TVL 与 DEX 现货量
# --------------------------------------------------------------------------------------
def llama_features(llama: dict[str, pl.DataFrame] | None, t_ms: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """按可用日 as-of；「30 日变化」取快照日恰为 30 天前的另一条（不足记 NaN）；DEX 量的对数变化 = ``log(mean(近 7 日) / mean(30 日前的 7 日))``。"""
    names = (*LLAMA_COLUMNS, *LLAMA_SENS_COLUMNS, "defi_tvl_level", "dex_vol_level")
    out: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    proof: dict[str, np.ndarray] = {name: np.full(t_ms.size, np.nan) for name in names}
    if llama is None or not llama:
        return out, proof
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for name, frame in llama.items():
        frame = frame.sort("snap_date")
        if frame.select(pl.struct("snap_date").n_unique()).item() != frame.height:
            raise ValueError(f"DefiLlama {name} 的 snap_date 有重复")
        arrays[name] = {
            "day": frame["snap_date"].cast(pl.Int64).to_numpy().astype(np.int64), "value": frame["value"].to_numpy().astype(np.float64),
            "avail": frame["available_time"].dt.epoch("ms").to_numpy().astype(np.int64), "sens": frame["available_time_sens"].dt.epoch("ms").to_numpy().astype(np.int64),
        }

    def change_exact(series: dict[str, np.ndarray], avail_key: str, n_days: int, log: bool = False) -> tuple[np.ndarray, np.ndarray]:
        k = _asof(series[avail_key], t_ms)
        has = k >= n_days
        idx = np.maximum(k, 0)
        same_day = has & (series["day"][idx - n_days] == series["day"][idx] - n_days)
        current, base = series["value"][idx], series["value"][idx - n_days]
        ok = same_day & np.isfinite(current) & np.isfinite(base) & (base > 0.0) & (current > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = np.log(current / base) if log else current / base - 1.0
        return np.where(ok, value, np.nan), np.where(ok, series[avail_key][idx], np.nan)

    def window_mean(series: dict[str, np.ndarray], avail_key: str) -> tuple[np.ndarray, np.ndarray]:
        k = _asof(series[avail_key], t_ms)
        has = k >= LLAMA_VOL_LAG + LLAMA_VOL_WINDOW - 1
        idx = np.maximum(k, 0)
        value = np.full(t_ms.size, np.nan)
        rows = np.flatnonzero(has)
        for row in rows:
            recent = series["value"][idx[row] - LLAMA_VOL_WINDOW + 1 : idx[row] + 1]
            earlier = series["value"][idx[row] - LLAMA_VOL_LAG - LLAMA_VOL_WINDOW + 1 : idx[row] - LLAMA_VOL_LAG + 1]
            days = series["day"][idx[row] - LLAMA_VOL_WINDOW + 1 : idx[row] + 1]
            if (
                np.isfinite(recent).all() and np.isfinite(earlier).all() and recent.min() > 0.0 and earlier.min() > 0.0
                and np.array_equal(days, series["day"][idx[row]] - np.arange(LLAMA_VOL_WINDOW - 1, -1, -1))
            ):
                value[row] = math.log(recent.mean() / earlier.mean())
        return value, np.where(np.isfinite(value), series[avail_key][idx], np.nan)

    total, eth, sol, dex = arrays["total_tvl"], arrays["eth_tvl"], arrays["sol_tvl"], arrays["dex_vol"]
    if np.array_equal(sol["day"], eth["day"]):  # 两条序列的快照日逐条相同：直接相除；否则按快照日内连接
        left = pl.DataFrame({"day": sol["day"], "sol": sol["value"], "sol_avail": sol["avail"], "sol_sens": sol["sens"]})
        right = pl.DataFrame({"day": eth["day"], "eth": eth["value"], "eth_avail": eth["avail"], "eth_sens": eth["sens"]})
    else:
        left = pl.DataFrame({"day": sol["day"], "sol": sol["value"], "sol_avail": sol["avail"], "sol_sens": sol["sens"]})
        right = pl.DataFrame({"day": eth["day"], "eth": eth["value"], "eth_avail": eth["avail"], "eth_sens": eth["sens"]})
    joined = left.join(right, on="day", how="inner")
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_value = np.where(np.isfinite(joined["sol"].to_numpy()) & np.isfinite(joined["eth"].to_numpy()), joined["sol"].to_numpy() / joined["eth"].to_numpy(), np.nan)
    ratio = {
        "day": joined["day"].to_numpy().astype(np.int64), "value": ratio_value,
        "avail": np.maximum(joined["sol_avail"].to_numpy(), joined["eth_avail"].to_numpy()), "sens": np.maximum(joined["sol_sens"].to_numpy(), joined["eth_sens"].to_numpy()),
    }
    for avail_key, suffix in (("avail", ""), ("sens", LLAMA_LAG_SUFFIX)):
        out[f"defi_tvl_chg_30d{suffix}"], proof[f"defi_tvl_chg_30d{suffix}"] = change_exact(total, avail_key, 30)
        out[f"sol_eth_tvl_ratio_chg_30d{suffix}"], proof[f"sol_eth_tvl_ratio_chg_30d{suffix}"] = change_exact(ratio, avail_key, 30)
        out[f"dex_vol_chg_30d{suffix}"], proof[f"dex_vol_chg_30d{suffix}"] = window_mean(dex, avail_key)
    k = _asof(total["avail"], t_ms)
    has = k >= 0
    out["defi_tvl_level"][has] = total["value"][k[has]]
    proof["defi_tvl_level"][has] = total["avail"][k[has]]
    k = _asof(dex["avail"], t_ms)
    has = k >= 0
    out["dex_vol_level"][has] = dex["value"][k[has]]
    proof["dex_vol_level"][has] = dex["avail"][k[has]]
    return out, proof


# --------------------------------------------------------------------------------------
# 合并
# --------------------------------------------------------------------------------------
def seal_check(frame: pl.DataFrame, name: str, column: str = "timestamp") -> None:
    assert_before_seal(frame[column], what=name)


def build_columns(inputs: Batch3Inputs, start: datetime = PANEL_START, end: datetime = PANEL_END) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """四个源 → ``timestamp`` + 全部 Batch 3 列的小时面板（时间轴 ``[start, end]``）、逐列因果证明与元数据（每列首个有限值的时刻、有限值占比、各源可得标志）。"""
    t_ms, n_hours = hour_axis(start, end)
    expiry_of = _expiry_map(inputs.cm)
    parts = (fred_features(inputs.fred, t_ms), cm_features(inputs.cm, t_ms, expiry_of), funding_features(inputs.funding, inputs.binance_funding, t_ms), llama_features(inputs.llama, t_ms))
    columns: dict[str, np.ndarray] = {}
    proof: dict[str, np.ndarray] = {}
    for cols, proofs in parts:
        columns.update(cols)
        proof.update(proofs)
    columns.update({
        "fred_avail": np.full(n_hours, 0.0 if inputs.fred is None else 1.0), "cm_avail": np.full(n_hours, 0.0 if inputs.cm is None else 1.0),
        "funding_avail": np.full(n_hours, 0.0 if inputs.funding is None else 1.0), "defillama_avail": np.full(n_hours, 0.0 if inputs.llama is None else 1.0),
    })
    missing = [name for name in BATCH3_COLUMNS if name not in columns]
    if missing:
        raise RuntimeError(f"Batch 3 列没有全部生成：{missing}")
    frame = pl.DataFrame({"timestamp": pl.from_epoch(t_ms, time_unit="ms").dt.replace_time_zone("UTC").cast(pl.Datetime("ms", "UTC")), **{name: columns[name] for name in BATCH3_COLUMNS}})
    meta: dict[str, Any] = {"n_hours": n_hours, "start": start.isoformat(), "end": end.isoformat(), "sources": {}, "columns": {}}
    for source, flag, frame_in in (("fred", "fred_avail", inputs.fred), ("cm", "cm_avail", inputs.cm), ("funding", "funding_avail", inputs.funding), ("defillama", "defillama_avail", inputs.llama)):
        meta["sources"][source] = {"available": frame_in is not None, "avail_flag": flag}
    for name in BATCH3_COLUMNS:
        finite = np.isfinite(columns[name])
        first = int(t_ms[finite][0]) if finite.any() else None
        meta["columns"][name] = {
            "n_finite": int(finite.sum()), "share_finite": float(finite.mean()),
            "first_finite": None if first is None else datetime.fromtimestamp(first / 1000, tz=UTC).isoformat(),
            "last_finite": None if not finite.any() else datetime.fromtimestamp(int(t_ms[finite][-1]) / 1000, tz=UTC).isoformat(),
        }
    return frame, proof, meta


def _expiry_map(cm: pl.DataFrame | None) -> dict[str, datetime]:
    """季度合约代码 → 交割时刻（:func:`src.data_ext.batch3.cm_expiry`：交割日 08:00 UTC）；永续与其它目录不在其中。"""
    out: dict[str, datetime] = {}
    if cm is None:
        return out
    for contract in cm["contract"].unique().to_list():
        if CM_QUARTERLY.fullmatch(contract):
            out[contract] = cm_expiry(contract)
    return out


__all__ = [
    "AVAIL_FLAGS", "BATCH2_MARKET_COLUMNS", "BATCH3_COLUMNS", "Batch3Inputs", "CM_COLUMNS", "FUNDING_COLUMNS", "FRED_COLUMNS", "LLAMA_COLUMNS", "PANEL_END",
    "PANEL_START", "build_columns", "cm_features", "fred_features", "funding_features", "hour_axis", "llama_features", "seal_check",
]
