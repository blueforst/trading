"""【数据扩展底座 · Batch 2 审计 · 数据侧】只读开发窗，把四类源因果对齐到独立 AI 线的日度决策时点，算出 16 个候选特征与参照样本
（docs/PHASE22A_REGISTER.md 第 4 ~ 5 节）。

口径（全部在登记里锁定，这里只实现）：

* **决策时点**：每天 00:00 UTC（主回测的日度时钟），``2021-03-01 ~ 2026-05-31``；截面成员是当月因果 Top-20 币池里入窗资格成立的样本
  （:mod:`src.data_ext.batch2_reference` 逐位复刻独立 AI 线的 28 维特征 / 币池 / 标签）。
* **as-of 对齐**：小时频源取最后一个 ``available_time = open_time + 1h <= t`` 的槽位（:func:`last_valid_index`），滚动窗口以该槽位结尾；
  日频 DefiLlama 取最后一个 ``available_time = snap_date + 1 天 <= t`` 的快照（等价于 ``snap_date <= t.date() - 1``）。缺线取更早的最新一根，
  不插值、不回填；Deribit 的历史起点 ``2021-03-24`` 之前恒为 ``NaN``。
* **参照 Binance 现货价**：Batch 1 的 ``spot_klines_1h``（``BTCUSDT`` / ``ETHUSDT``，只读 2020-01 ~ 2026-05 的月度分区，不带回补文件）。

本模块只做「取数 + 对齐 + 描述性统计的原料」：覆盖率 / 质量、因果对齐证明、与开发面板 ``aux_panel`` 的交叉核对；统计检验与报告在
:mod:`src.data_ext.batch2_stats`。不训练、不筛选、不改任何阈值。每一处读入都断言不越封存线（``2026-06-01 00:00 UTC``）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, UTC
from .batch2 import (
    COINBASE_PRODUCTS, DATASET_OF, DERIBIT_CURRENCIES, DEV_END, DEV_LAST_DATE, DEV_START, SPECS, assert_before_seal, batch2_root, dev_panel_pairs,
    strip_old_suffix,
    load_batch2, load_symbol_map, summary_path,
)
from .batch2_reference import (
    N_FOLDS, OOS_END, OOS_START, DensePanel, ReferenceSamples, build_dense, build_reference, fold_bounds, monthly_pools,
)
from .reader import DataExtReader

PANEL_COLUMNS: tuple[str, ...] = (
    "timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate",
)
COIN_FEATURES: tuple[str, ...] = SPECS["premium"].candidates  # 逐币种（源 1）
MARKET_FEATURES: tuple[str, ...] = (
    *SPECS["coinbase"].candidates, *SPECS["defillama"].candidates, *SPECS["deribit"].candidates,
)  # 市场级（源 2 / 3 / 4），共 11 个
ALL_FEATURES: tuple[str, ...] = (*COIN_FEATURES, *MARKET_FEATURES)
ROLL_MIN_VALID = {24: 16, 168: 112, 48: 16}  # 滚动统计的有效槽位下限 ceil(2W / 3)
Z_EPS = 1e-8
PER_YEAR_HOURS = 24 * 365
BOUNDARY_TIMES: tuple[datetime, ...] = (  # 因果对齐证明的抽样时点（UTC）
    datetime(2021, 3, 1, tzinfo=UTC), datetime(2021, 3, 24, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC),
    datetime(2024, 1, 2, 7, tzinfo=UTC), datetime(2024, 1, 2, 23, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC),
)
ERAS: tuple[tuple[str, str, str], ...] = (  # 三时代（登记第 5.7 节）：恰好铺满 21 折
    ("2021-03 ~ 2022-11", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11", "2022-12-01", "2023-11-30"),
    ("2023-12 ~ 2026-05", "2023-12-01", "2026-05-31"),
)
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
BINANCE_SPOT_OF: dict[str, str] = {"BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT"}  # Coinbase 标的 → Binance 现货（溢价与成交额占比的分母）


def _epoch_ms(value: datetime) -> int:
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def _iso(ms: int | None) -> str | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------------------
# as-of 与滚动统计的小工具
# --------------------------------------------------------------------------------------
def last_valid_index(valid: np.ndarray) -> np.ndarray:
    """``out[..., h]`` = 槽位 ``<= h - 1`` 里最后一个有效槽位的下标（没有则 -1）：决策时点 ``t = start + h·1h`` 的 as-of 槽位。

    ``valid`` 是 ``[T]`` 或 ``[合约, T]`` 的布尔数组；``-1`` 行（此前没有任何有效槽位）恒为 -1。"""
    slots = np.arange(valid.shape[-1], dtype=np.int64)
    running = np.maximum.accumulate(np.where(valid, slots, -1), axis=-1)
    out = np.full_like(running, -1)
    out[..., 1:] = running[..., :-1]
    return out


def _win_mean(x: np.ndarray, on: np.ndarray, min_valid: int) -> np.ndarray:
    """窗口内有效槽位的均值（有效个数不足 ``min_valid`` 记 NaN）；``x`` / ``on`` 形状 ``[n, W]``。"""
    count = on.sum(1)
    total = np.where(on, x, 0.0).sum(1)
    return np.where(count >= min_valid, total / np.maximum(count, 1), np.nan)


def _win_std(x: np.ndarray, on: np.ndarray, min_valid: int) -> np.ndarray:
    """窗口内有效槽位的样本标准差（ddof = 1；有效个数不足 ``max(min_valid, 2)`` 记 NaN）。"""
    count = on.sum(1)
    total = np.where(on, x, 0.0).sum(1)
    total_sq = np.where(on, x * x, 0.0).sum(1)
    ok = count >= max(min_valid, 2)
    variance = (total_sq - total * total / np.maximum(count, 1)) / np.maximum(count - 1, 1)
    return np.where(ok, np.sqrt(np.maximum(variance, 0.0)), np.nan)


def _take(grid: np.ndarray, sym: np.ndarray, asof: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """``asof >= width - 1`` 的行：这些行以 as-of 槽位结尾的 ``width`` 个槽位窗口 ``[rows, window]``。"""
    rows = np.flatnonzero(asof >= width - 1)
    if rows.size == 0:
        return rows, np.zeros((0, width))
    view = np.lib.stride_tricks.sliding_window_view(grid, width, axis=1)
    return rows, view[sym[rows], asof[rows] - (width - 1)]


def _take_series(series: np.ndarray, asof: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """一维序列版 :func:`_take`。"""
    rows = np.flatnonzero(asof >= width - 1)
    if rows.size == 0:
        return rows, np.zeros((0, width))
    view = np.lib.stride_tricks.sliding_window_view(series, width)
    return rows, view[asof[rows] - (width - 1)]


def premium_features(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, sym: np.ndarray, hour: np.ndarray, asof: np.ndarray | None = None,
) -> np.ndarray:
    """逐币种 5 个候选特征 ``[n, 5]``（列序 :data:`COIN_FEATURES`）。``close / high / low`` 是 ``[合约, 小时]`` 的溢价指数网格（缺线 NaN）；
    ``asof`` 是各样本行的 as-of 槽位（缺省由 :func:`last_valid_index` 现算）。"""
    n = sym.size
    asof = last_valid_index(np.isfinite(close))[sym, hour] if asof is None else asof
    out = np.full((n, len(COIN_FEATURES)), np.nan)
    has = np.flatnonzero(asof >= 0)
    out[has, 0] = close[sym[has], asof[has]]  # prem_close_1h
    rows, window = _take(close, sym, asof, 24)
    out[rows, 1] = _win_mean(window, np.isfinite(window), ROLL_MIN_VALID[24])  # prem_mean_24h
    _, high_window = _take(high, sym, asof, 24)
    _, low_window = _take(low, sym, asof, 24)
    both = np.isfinite(high_window) & np.isfinite(low_window)
    out[rows, 4] = _win_mean(high_window - low_window, both, ROLL_MIN_VALID[24])  # prem_range_24h
    rows, window = _take(close, sym, asof, 168)
    on = np.isfinite(window)
    out[rows, 2] = (window[:, -1] - _win_mean(window, on, ROLL_MIN_VALID[168])) / (_win_std(window, on, ROLL_MIN_VALID[168]) + Z_EPS)  # prem_z_168h
    rows, window = _take(close, sym, asof, 48)
    on = np.isfinite(window)
    out[rows, 3] = _win_mean(window[:, 24:], on[:, 24:], ROLL_MIN_VALID[48]) - _win_mean(window[:, :24], on[:, :24], ROLL_MIN_VALID[48])  # prem_chg_24h
    return out


def series_level_zscore(series: np.ndarray, hour: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一维小时序列在决策时点的 ``(as-of 槽位, as-of 值, 168 槽 z-score)``；``series`` 缺线 NaN。"""
    asof = last_valid_index(np.isfinite(series))[hour]
    level = np.where(asof >= 0, series[np.maximum(asof, 0)], np.nan)
    z = np.full(hour.size, np.nan)
    rows, window = _take_series(series, asof, 168)
    on = np.isfinite(window)
    z[rows] = (window[:, -1] - _win_mean(window, on, ROLL_MIN_VALID[168])) / (_win_std(window, on, ROLL_MIN_VALID[168]) + Z_EPS)
    return asof, level, z

# --------------------------------------------------------------------------------------
# 读入与网格
# --------------------------------------------------------------------------------------
def panel_files(panel_dir: str | Path) -> list[Path]:
    files = sorted(Path(panel_dir).glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"开发面板 {Path(panel_dir).as_posix()} 下没有 year=*/month=*/*.parquet")
    return files


def load_dev_panel(panel_dir: str | Path) -> pl.DataFrame:
    """只读开发面板的 9 列（逐月度分区读取，每一份都过封存断言）。"""
    frames = []
    for path in panel_files(panel_dir):
        frame = pl.read_parquet(path, columns=list(PANEL_COLUMNS))
        assert_before_seal(frame["timestamp"], what=f"开发面板 {path.as_posix()}")
        frames.append(frame)
    return pl.concat(frames, how="vertical")


def build_world(panel: pl.DataFrame) -> tuple[DensePanel, dict[datetime, list[str]], ReferenceSamples]:
    """开发面板 → 稠密数组 → 月度成熟 Top-20 币池 → 日度决策时点的参照样本（28 维特征 / 标签 / 截面残差）。"""
    dense = build_dense(panel, DEV_START, DEV_END)
    pools = monthly_pools(dense, OOS_START, OOS_END)
    return dense, pools, build_reference(dense, pools, OOS_START, OOS_END)


def period_symbol_map(panel_dir: str | Path, data_ext_root: str | Path) -> dict[tuple[str, str], str]:
    """``(归档目录名, 自然月) → 开发面板统一符号``：开发面板出现过的每个 (标的, 自然月) 组合，经 Batch 1 注册表映射（``_OLD`` 回同名合约）。"""
    pairs = dev_panel_pairs(panel_dir)
    symbol_map = load_symbol_map(Path(data_ext_root) / "binance" / "_manifest" / "symbols.parquet", {symbol for symbol, _ in pairs})
    return {(symbol_map[symbol], period): symbol for symbol, period in pairs}


def premium_grids(premium: pl.DataFrame, dense: DensePanel, by_period: dict[tuple[str, str], str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Batch 2 溢价长表 → ``[合约, 小时]`` 网格 ``(close, high, low, 统计)``，行下标是合约在开发面板稠密数组里的下标，缺线 NaN。

    只收 ``(归档目录名, 自然月)`` 在开发面板里有行的记录（没有面板行的小时无处对齐，如实计数不进网格）。"""
    mapping = pl.DataFrame({
        "symbol": [vision for vision, _ in by_period], "period": [period for _, period in by_period], "unified": list(by_period.values()),
    })
    total = premium.height
    premium = premium.with_columns(pl.col("open_time").dt.strftime("%Y-%m").alias("period")).join(mapping, on=["symbol", "period"], how="inner")
    order = {symbol: k for k, symbol in enumerate(dense.symbols)}
    j = premium.select(pl.col("unified").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    hours = (premium["open_time"].dt.epoch("ms").to_numpy() - _epoch_ms(dense.start)) // HOUR_MS
    if hours.size and (hours.min() < 0 or hours.max() >= dense.n_hours):
        raise ValueError("溢价 K 线落在开发窗小时轴之外")
    close, high, low = (np.full((dense.n_symbols, dense.n_hours), np.nan) for _ in range(3))
    for grid, column in zip((close, high, low), ("close", "high", "low"), strict=True):
        grid[j, hours] = premium[column].to_numpy()
    return close, high, low, {"n_rows_outside_panel_pairs": total - premium.height}


@dataclass
class MarketGrids:
    """市场级源在开发窗小时轴上的序列（缺线 NaN）：``hour`` 槽位 ``h`` 对应 K 线开盘时刻 ``DEV_START + h·1h``。"""

    t_ms: np.ndarray  # [T] 每个小时槽位的开盘时刻（纪元毫秒）
    cb_close: dict[str, np.ndarray]  # Coinbase 标的 → [T]
    cb_volume: dict[str, np.ndarray]
    spot_close: dict[str, np.ndarray]  # Binance 现货（BTCUSDT / ETHUSDT）→ [T]
    spot_quote_volume: dict[str, np.ndarray]
    dvol: dict[str, np.ndarray]  # Deribit 币种 → [T]
    stable_day: np.ndarray  # DefiLlama 快照日（自纪元的天数，升序去重）
    stable_value: np.ndarray


def _hour_index(frame: pl.DataFrame, n_hours: int) -> np.ndarray:
    hours = (frame["open_time"].dt.epoch("ms").to_numpy() - _epoch_ms(DEV_START)) // HOUR_MS
    if hours.size and (hours.min() < 0 or hours.max() >= n_hours):
        raise ValueError("K 线落在开发窗小时轴之外")
    return hours


def _scatter(values: np.ndarray, hours: np.ndarray, n_hours: int) -> np.ndarray:
    series = np.full(n_hours, np.nan)
    series[hours] = values
    return series


def market_grids(root: Path, data_ext_root: str | Path, n_hours: int) -> MarketGrids:
    """四类市场级源的长表 → 开发窗小时轴上的序列（Binance 现货参照价只读 Batch 1 的 2020-01 ~ 2026-05 月度分区）。"""
    coinbase = load_batch2(root, DATASET_OF["coinbase"])
    deribit = load_batch2(root, DATASET_OF["deribit"])
    stable = load_batch2(root, DATASET_OF["defillama"])
    spot = DataExtReader(data_ext_root).klines(
        "spot_klines_1h", start=DEV_START, end=DEV_END, symbols=tuple(dict.fromkeys(BINANCE_SPOT_OF.values())),
        columns=("symbol", "open_time", "close", "quote_volume"), include_backfill=False,
    )
    assert_before_seal(spot["open_time"], what="Binance 现货参照价")
    cb_close, cb_volume, dvol, spot_close, spot_quote = ({}, {}, {}, {}, {})
    for product in COINBASE_PRODUCTS:
        part = coinbase.filter(pl.col("product") == product)
        hours = _hour_index(part, n_hours)
        cb_close[product], cb_volume[product] = _scatter(part["close"].to_numpy(), hours, n_hours), _scatter(part["volume"].to_numpy(), hours, n_hours)
    for currency in DERIBIT_CURRENCIES:
        part = deribit.filter(pl.col("currency") == currency)
        dvol[currency] = _scatter(part["close"].to_numpy(), _hour_index(part, n_hours), n_hours)
    for vision in dict.fromkeys(BINANCE_SPOT_OF.values()):
        part = spot.filter(pl.col("symbol") == f"{vision[:-4]}/USDT")
        hours = _hour_index(part, n_hours)
        spot_close[vision], spot_quote[vision] = _scatter(part["close"].to_numpy(), hours, n_hours), _scatter(part["quote_volume"].to_numpy(), hours, n_hours)
    days = stable["snap_date"].cast(pl.Int32).to_numpy().astype(np.int64)
    return MarketGrids(
        t_ms=_epoch_ms(DEV_START) + np.arange(n_hours, dtype=np.int64) * HOUR_MS,
        cb_close=cb_close, cb_volume=cb_volume, spot_close=spot_close, spot_quote_volume=spot_quote, dvol=dvol,
        stable_day=days, stable_value=stable["total_circulating_usd_pegged_usd"].to_numpy().astype(np.float64),
    )


def realized_vol_7d_ann(dense: DensePanel, symbol: str, hour: np.ndarray) -> np.ndarray:
    """``symbol`` 的 1H 对数收益在以 ``hour - 1`` 结尾的 168 个槽位上的样本标准差 × √(24 × 365)（有效收益 < 112 个记 NaN）。"""
    if symbol not in dense.symbols:
        raise RuntimeError(f"开发面板里没有 {symbol}，算不了 7 日实现波动")
    close = dense.close[dense.index_of(symbol)]
    valid = dense.valid[dense.index_of(symbol)]
    ret = np.full(close.size, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[1:] = np.where(valid[1:] & valid[:-1], np.log(close[1:] / close[:-1]), np.nan)
    rows, window = _take_series(ret, hour - 1, 168)
    out = np.full(hour.size, np.nan)
    out[rows] = _win_std(window, np.isfinite(window), ROLL_MIN_VALID[168]) * math.sqrt(PER_YEAR_HOURS)
    return out


def market_features(grids: MarketGrids, dense: DensePanel, hour: np.ndarray) -> np.ndarray:
    """11 个市场级候选特征 ``[n_days, 11]``（列序 :data:`MARKET_FEATURES`）；``hour`` 是各决策时点的小时下标。"""
    n = hour.size
    out = np.full((n, len(MARKET_FEATURES)), np.nan)
    col = {name: index for index, name in enumerate(MARKET_FEATURES)}
    # -- 源 2：Coinbase 溢价（同一 as-of 小时的 Coinbase 收盘对 Binance 现货收盘）---------------------------
    for product, level_name, z_name in (("BTC-USD", "cb_btc_prem_1h", "cb_btc_prem_z_168h"), ("ETH-USD", None, "cb_eth_prem_z_168h")):
        spot = grids.spot_close[BINANCE_SPOT_OF[product]]
        both = np.isfinite(grids.cb_close[product]) & np.isfinite(spot)
        _, level, z = series_level_zscore(np.where(both, grids.cb_close[product] / spot - 1.0, np.nan), hour)
        if level_name:
            out[:, col[level_name]] = level
        out[:, col[z_name]] = z
    both = np.isfinite(grids.cb_volume["BTC-USD"]) & np.isfinite(grids.spot_quote_volume["BTCUSDT"])
    asof = last_valid_index(both)[hour]
    rows, coin_volume = _take_series(np.where(both, grids.cb_volume["BTC-USD"], np.nan), asof, 24)
    _, binance_quote = _take_series(np.where(both, grids.spot_quote_volume["BTCUSDT"], np.nan), asof, 24)
    on = np.isfinite(coin_volume)
    coin_sum = np.where(on, coin_volume, 0.0).sum(1)
    enough = on.sum(1) >= ROLL_MIN_VALID[24]
    out[rows[enough], col["cb_btc_vol_share_24h"]] = coin_sum[enough] / (coin_sum[enough] + np.where(on, binance_quote, 0.0).sum(1)[enough])
    # -- 源 4：Deribit DVOL ---------------------------------------------------------------------------------------------
    btc, eth = grids.dvol["BTC"], grids.dvol["ETH"]
    asof = last_valid_index(np.isfinite(btc))[hour]
    has = asof >= 0
    level = np.full(n, np.nan)
    level[has] = btc[asof[has]] / 100.0
    out[has, col["btc_dvol_level"]] = level[has]
    out[has, col["btc_dvol_chg_24h"]] = level[has] - btc[asof[has] - 24] / 100.0  # 开盘时刻早 24h 的那一根缺失时为 NaN
    out[has, col["btc_iv_rv_spread"]] = level[has] - realized_vol_7d_ann(dense, "BTC/USDT:USDT", hour)[has]
    both = np.isfinite(btc) & np.isfinite(eth)
    asof = last_valid_index(both)[hour]
    has = asof >= 0
    out[has, col["eth_btc_dvol_spread"]] = (eth[asof[has]] - btc[asof[has]]) / 100.0
    # -- 源 3：最后一个 available_time = snap_date + 1 天 <= t 的快照（等价于 snap_date <= t.date() - 1 天）----------------------
    position = np.searchsorted(grids.stable_day * DAY_MS + DAY_MS, grids.t_ms[hour], side="right") - 1
    has = position >= 0
    day = grids.stable_day[np.maximum(position, 0)]
    value = np.where(has, grids.stable_value[np.maximum(position, 0)], np.nan)

    def at(offset: int) -> np.ndarray:  # 快照日往前 offset 个自然日那一行的取值（没有那一天记 NaN）
        index = np.minimum(np.searchsorted(grids.stable_day, day - offset), grids.stable_day.size - 1)
        return np.where(has & (grids.stable_day[index] == day - offset), grids.stable_value[index], np.nan)

    change_7, change_30 = value / at(7) - 1.0, value / at(30) - 1.0  # 各自的输入齐了才取值；加速度需要两段都有
    ok_7, ok_30 = has & np.isfinite(change_7), has & np.isfinite(change_30)
    out[ok_7, col["stable_mcap_chg_7d"]] = change_7[ok_7]
    out[ok_30, col["stable_mcap_chg_30d"]] = change_30[ok_30]
    both = ok_7 & ok_30
    out[both, col["stable_mcap_accel"]] = change_7[both] - change_30[both] / 4.2857
    return out


# --------------------------------------------------------------------------------------
# 秩相关的小工具（平均名次；并列取平均，NaN 不参与）
# --------------------------------------------------------------------------------------
def average_ranks(values: np.ndarray) -> np.ndarray:
    """平均名次（从 1 起；并列取平均，NaN 保持 NaN）。"""
    flat = np.asarray(values, dtype=np.float64).ravel()
    out = np.full(flat.size, np.nan)
    finite = np.flatnonzero(np.isfinite(flat))
    if finite.size == 0:
        return out.reshape(np.shape(values))
    order = np.argsort(flat[finite], kind="mergesort")
    sorted_values = flat[finite][order]
    group_id = np.cumsum(np.concatenate(([True], sorted_values[1:] != sorted_values[:-1]))) - 1
    counts = np.bincount(group_id)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    ranks = np.empty(finite.size)
    ranks[order] = (starts + (counts - 1) / 2.0 + 1.0)[group_id]
    out[finite] = ranks
    return out.reshape(np.shape(values))


def spearman(a: np.ndarray, b: np.ndarray, *, min_pairs: int = 3) -> float | None:
    """Spearman 秩相关（两边都有限的配对；配对不足 ``min_pairs`` 或任一侧名次无变异时 ``None``）。"""
    x, y = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < min_pairs:
        return None
    ra, rb = average_ranks(x[mask]), average_ranks(y[mask])
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else None


# --------------------------------------------------------------------------------------
# (a) 覆盖率与质量
# --------------------------------------------------------------------------------------
def _outlier_stats(delta: np.ndarray, *, stamps: np.ndarray | None = None, labels: tuple[str, ...] | None = None) -> dict[str, Any]:
    """稳健 z = |Δ − median| / (1.4826 × MAD + 1e-12) > 10 的个数与占比（只看有限配对），另报 z 最大的 5 个跳变（时刻、合约、z、Δ）。

    ``stamps`` 与 ``delta`` 的最后一轴对齐（取「后一根」的时刻，ISO 字串）；``labels`` 是二维 ``delta`` 的行标签（逐币种网格的合约）。"""
    finite = np.isfinite(delta)
    values = delta[finite]
    if values.size == 0:
        return {"n_delta_pairs": 0, "n_outliers": 0, "outlier_ratio": None, "top_outliers": []}
    centre = np.median(values)
    z = np.abs(values - centre) / (1.4826 * np.median(np.abs(values - centre)) + 1e-12)
    where = np.argwhere(finite)
    top = []
    for k in np.argsort(-z, kind="mergesort")[:5]:
        idx = tuple(int(v) for v in where[k])
        top.append({
            "z": float(z[k]), "delta": float(values[k]), "time": stamps[idx[-1]] if stamps is not None else None,
            "symbol": labels[idx[0]] if labels is not None and len(idx) == 2 else None,
        })
    return {"n_delta_pairs": int(values.size), "n_outliers": int((z > 10).sum()), "outlier_ratio": float((z > 10).mean()), "top_outliers": top}


def frame_quality(frame: pl.DataFrame, key: str, stamp: str, value: str, *, positive: bool = True) -> dict[str, Any]:
    """落盘长表的基础质量（按落盘顺序）：时间戳重复数、同一键内的时间乱序数、取值缺失 / 非有限（价格类再加非正）的行数。

    溢价指数可以为负或为零，``positive=False`` 时只计缺失 / 非有限。"""
    if frame.height == 0:
        return {"n_rows": 0, "n_duplicates": 0, "n_unsorted": 0, "n_bad_value": 0}
    bad = ~pl.col(value).is_finite()
    return {
        "n_rows": frame.height, "first": str(frame[stamp].min()), "last": str(frame[stamp].max()),
        "n_duplicates": frame.height - frame.unique(subset=[key, stamp]).height,
        "n_unsorted": int(frame.select((pl.col(stamp).diff().over(key) < 0).fill_null(False).sum()).item()),
        "n_bad_value": int(frame.select((bad | (pl.col(value) <= 0) if positive else bad).fill_null(True).sum()).item()),
    }


def hourly_series_quality(valid: np.ndarray, values: np.ndarray, expected_start: datetime, expected_end: datetime) -> dict[str, Any]:
    """一条小时序列在预期窗口 ``[expected_start, expected_end]``（闭区间）内的行数、覆盖率、最大连续缺口与异常值比例。

    ``valid`` / ``values`` 是整条开发窗小时轴上的序列。最大连续缺口 = 首末有效槽位之间最长的无效连续段（小时）；
    异常值 = 相邻两槽位都有效时收盘价之差的稳健 z > 10（:func:`_outlier_stats`）。"""
    origin = _epoch_ms(DEV_START)
    lo, hi = (_epoch_ms(expected_start) - origin) // HOUR_MS, (_epoch_ms(expected_end) - origin) // HOUR_MS
    window_valid, window_values = valid[lo : hi + 1], values[lo : hi + 1]
    positions = np.flatnonzero(window_valid)
    with np.errstate(invalid="ignore"):
        delta = np.where(window_valid[1:] & window_valid[:-1], window_values[1:] - window_values[:-1], np.nan)
    return {
        "expected_slots": int(window_valid.size), "n_rows": int(window_valid.sum()),
        "coverage": float(window_valid.sum()) / window_valid.size if window_valid.size else None,
        "max_gap_hours": int(np.max(np.diff(positions)) - 1) if positions.size >= 2 else 0,
        "first": _iso(origin + (lo + int(positions[0])) * HOUR_MS) if positions.size else None,
        "last": _iso(origin + (lo + int(positions[-1])) * HOUR_MS) if positions.size else None,
        "n_bad_value": int((window_values <= 0).sum()),  # 非正的收盘价（缺失的槽位本身不计）
        **_outlier_stats(delta, stamps=np.array([_iso(origin + (lo + k + 1) * HOUR_MS) for k in range(window_valid.size - 1)])),
    }


def grid_quality(close: np.ndarray, symbols: tuple[str, ...]) -> dict[str, Any]:
    """逐币种网格：最大连续缺口（各合约首末有效槽位之间最长的无效连续段的最大值，及对应合约）与跨合约汇总的异常值比例。"""
    valid = np.isfinite(close)
    max_gap, worst = 0, -1
    for j in range(close.shape[0]):
        positions = np.flatnonzero(valid[j])
        if positions.size >= 2 and int(np.max(np.diff(positions)) - 1) > max_gap:
            max_gap, worst = int(np.max(np.diff(positions)) - 1), j
    with np.errstate(invalid="ignore"):
        delta = np.where(valid[:, 1:] & valid[:, :-1], close[:, 1:] - close[:, :-1], np.nan)
    stamps = np.array([_iso(_epoch_ms(DEV_START) + (k + 1) * HOUR_MS) for k in range(close.shape[1] - 1)])
    return {"max_gap_hours": max_gap, "max_gap_symbol": symbols[worst] if worst >= 0 else None, **_outlier_stats(delta, stamps=stamps, labels=symbols)}


def daily_quality(day: np.ndarray, value: np.ndarray, expected_start: date, expected_end: date) -> dict[str, Any]:
    """日频序列在预期窗口 ``[expected_start, expected_end]``（闭区间，自然日）内的行数、覆盖率、最大连续缺口与异常值比例（日环比）。"""
    lo, hi = (expected_start - date(1970, 1, 1)).days, (expected_end - date(1970, 1, 1)).days
    inside = (day >= lo) & (day <= hi)
    days, values = day[inside], value[inside]
    expected = hi - lo + 1
    positions = np.searchsorted(days, np.arange(lo, hi + 1))
    present = (positions < days.size) & (days[np.minimum(positions, max(days.size - 1, 0))] == np.arange(lo, hi + 1)) if days.size else np.zeros(expected, bool)
    slots = np.flatnonzero(present)
    with np.errstate(invalid="ignore", divide="ignore"):
        change = np.where(np.isfinite(values[1:]) & np.isfinite(values[:-1]) & (values[:-1] > 0), values[1:] / values[:-1] - 1.0, np.nan)
    return {
        "expected_days": expected, "n_rows": int(days.size), "coverage": days.size / expected if expected else None,
        "max_gap_days": int(np.max(np.diff(slots)) - 1) if slots.size >= 2 else 0,
        "first": (date(1970, 1, 1) + timedelta(days=int(days[0]))).isoformat() if days.size else None,
        "last": (date(1970, 1, 1) + timedelta(days=int(days[-1]))).isoformat() if days.size else None,
        "n_bad_value": int((~np.isfinite(values) | (values <= 0)).sum()),
        **_outlier_stats(change, stamps=np.array([(date(1970, 1, 1) + timedelta(days=int(day))).isoformat() for day in days[1:]])),
    }


def premium_panel_crosscheck(
    panel_dir: str | Path, aux_dir: str | Path, root: Path, by_period: dict[tuple[str, str], str], data_ext_root: str | Path | None = None,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """逐月把 Batch 2 溢价 K 线对回开发面板（覆盖率）与 ``aux_panel`` 的同名列（交叉核对）。

    返回 ``(统计, (Batch 2 收盘, aux 收盘) 的全部配对)``；每一份读入的分区都过封存断言。``aux_panel`` 缺某个月时该月不计入交叉核对。
    ``aux_panel`` 有值而 Batch 2 没有的行，再对回 Batch 1 同一数据集的行来源（``monthly`` / ``rest_backfill``，只读 ``data_ext_root``）。"""
    totals = {"n_panel_rows": 0, "n_panel_rows_with_premium": 0, "n_premium_rows": 0, "n_premium_rows_without_panel": 0, "n_aux_months": 0, "n_compared": 0,
              "n_panel_rows_without_premium_but_aux": 0, "n_premium_rows_without_aux": 0}
    diffs = {name: 0.0 for name in ("close", "high", "low")}
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    unmatched: dict[tuple[str, str], int] = {}  # (统一符号, 月) → 面板里没配上溢价 K 线的行数
    present: set[tuple[str, str]] = set()  # Batch 2 落了溢价行的 (统一符号, 月)
    aux_only: list[pl.DataFrame] = []  # 面板里 Batch 2 没有溢价行、aux_panel 却有值的 (统一符号, 小时)
    for path in panel_files(panel_dir):
        period = f"{path.parent.parent.name[5:]}-{path.parent.name[6:]}"
        panel = pl.read_parquet(path, columns=["symbol", "timestamp"])
        assert_before_seal(panel["timestamp"], what=f"开发面板 {path.as_posix()}")
        mapping = pl.DataFrame({
            "symbol": [vision for vision, month in by_period if month == period],
            "panel_symbol": [unified for (_, month), unified in by_period.items() if month == period],
        })
        premium_path = root / DATASET_OF["premium"] / f"year={period[:4]}" / f"month={period[5:]}" / "data.parquet"
        premium = pl.read_parquet(premium_path) if premium_path.exists() else pl.DataFrame(schema={"symbol": pl.String, "open_time": pl.Datetime("ms", "UTC"), **{"close": pl.Float64, "high": pl.Float64, "low": pl.Float64}})
        assert_before_seal(premium["open_time"], what=f"Batch 2 溢价 {period} 分区")
        premium = premium.join(mapping, on="symbol", how="left").rename({"open_time": "timestamp"})
        totals["n_panel_rows"] += panel.height
        totals["n_premium_rows"] += premium.height
        if premium.height:
            orphan = premium.join(panel.with_columns(pl.lit(True).alias("in_panel")), left_on=["panel_symbol", "timestamp"], right_on=["symbol", "timestamp"], how="left")
            totals["n_premium_rows_without_panel"] += int(orphan["in_panel"].is_null().sum())
        matched = panel.join(premium.select("panel_symbol", "timestamp", "close", "high", "low"), left_on=["symbol", "timestamp"], right_on=["panel_symbol", "timestamp"], how="left")
        totals["n_panel_rows_with_premium"] += int(matched["close"].is_not_null().sum())
        present.update((symbol, period) for symbol in premium["panel_symbol"].unique().to_list() if symbol)
        short = matched.filter(pl.col("close").is_null()).group_by("symbol").len()
        for symbol, count in zip(short["symbol"].to_list(), short["len"].to_list(), strict=True):
            unmatched[(symbol, period)] = unmatched.get((symbol, period), 0) + int(count)
        aux_path = Path(aux_dir) / f"year={period[:4]}" / f"month={period[5:]}" / "aux.parquet"
        if not aux_path.exists():
            continue
        aux = pl.read_parquet(aux_path, columns=["symbol", "timestamp", "premium_close", "premium_high", "premium_low"])
        assert_before_seal(aux["timestamp"], what=f"开发扩展面板 {aux_path.as_posix()}")
        short = matched.filter(pl.col("close").is_null()).join(aux, on=["symbol", "timestamp"], how="inner")
        short = short.filter(pl.col("premium_close").is_not_null())
        totals["n_panel_rows_without_premium_but_aux"] += short.height
        if short.height:
            aux_only.append(short.select("symbol", "timestamp"))
        if matched["close"].is_not_null().sum() == 0:
            continue
        totals["n_aux_months"] += 1
        both = matched.filter(pl.col("close").is_not_null()).join(aux, on=["symbol", "timestamp"], how="left")
        totals["n_premium_rows_without_aux"] += int(both["premium_close"].is_null().sum())  # Batch 2 有、aux_panel 没有
        both = both.filter(pl.col("premium_close").is_not_null())
        both = both.filter(pl.col("premium_close").is_not_null())
        totals["n_compared"] += both.height
        if not both.height:
            continue
        for name, mine, theirs in (("close", "close", "premium_close"), ("high", "high", "premium_high"), ("low", "low", "premium_low")):
            left, right = both[mine].cast(pl.Float64).to_numpy(), both[theirs].cast(pl.Float64).to_numpy()
            diffs[name] = max(diffs[name], float(np.max(np.abs(left - right))))
        pairs.append((both["close"].cast(pl.Float64).to_numpy(), both["premium_close"].cast(pl.Float64).to_numpy()))
    left = np.concatenate([item[0] for item in pairs]) if pairs else np.zeros(0)
    right = np.concatenate([item[1] for item in pairs]) if pairs else np.zeros(0)
    if aux_only and data_ext_root is not None:  # aux_panel 独有的行在 Batch 1 里的来源：rest_backfill = 归档空洞的 REST 定点回补
        frame = pl.concat(aux_only).with_columns(pl.col("symbol").map_elements(lambda s: strip_old_suffix(s) or s, return_dtype=pl.String).alias("base"))  # _OLD → 同名复用断层之后的符号
        batch1 = DataExtReader(data_ext_root).klines(
            "um_premium_index_1h", start=DEV_START, end=DEV_END, symbols=tuple(frame["base"].unique().to_list()), columns=("symbol", "open_time", "source"),
        )
        assert_before_seal(batch1["open_time"], what="Batch 1 溢价指数")
        joined = frame.join(batch1.rename({"open_time": "timestamp", "symbol": "base"}), on=["base", "timestamp"], how="left")
        totals["n_aux_only_by_batch1_source"] = {name: int(count) for name, count in sorted(joined["source"].fill_null("不在 Batch 1 的开发窗里").value_counts().iter_rows())}
    missing = sorted(pair for pair in unmatched if pair[0] and pair[1] and pair not in present)
    return {
        **totals, "coverage": totals["n_panel_rows_with_premium"] / totals["n_panel_rows"] if totals["n_panel_rows"] else None,
        "max_abs_diff": diffs, "spearman_close": spearman(left, right),
        "n_panel_rows_without_premium": totals["n_panel_rows"] - totals["n_panel_rows_with_premium"],
        "n_panel_rows_in_missing_pairs": sum(unmatched[pair] for pair in missing),
        "missing_pairs": [{"symbol": pair[0], "period": pair[1], "n_rows": unmatched[pair]} for pair in missing],
        "top_unmatched_pairs": [{"symbol": pair[0], "period": pair[1], "n_rows": count} for pair, count in sorted(unmatched.items(), key=lambda kv: (-kv[1], kv[0]))[:10]],
    }, (left, right)

# --------------------------------------------------------------------------------------
# (b) 因果对齐证明
# --------------------------------------------------------------------------------------
class CausalBreach(RuntimeError):
    """某个 as-of 记录的 ``available_time`` 晚于决策时点 ``t``：用到了未来数据（登记的停止条件）。"""


def lag_stats(lead_hours: np.ndarray, what: str) -> dict[str, Any]:
    """``lead = available_time − t``（小时）在全部决策时点上的核对：最大值必须 <= 0（否则抛 :class:`CausalBreach`）；
    另报滞后量 ``−lead`` 的最小 / 中位 / 最大。"""
    if lead_hours.size == 0:
        return {"n": 0, "max_lead_hours": None, "lag_min_hours": None, "lag_median_hours": None, "lag_max_hours": None}
    worst = float(lead_hours.max())
    if worst > 0:
        raise CausalBreach(f"{what}：有记录的可用时刻晚于决策时点（最大提前 {worst:.0f} 小时）")
    lag = -lead_hours
    return {"n": int(lag.size), "max_lead_hours": worst, "lag_min_hours": float(lag.min()), "lag_median_hours": float(np.median(lag)), "lag_max_hours": float(lag.max())}


def _next_slot(valid: np.ndarray, slot: int) -> int | None:
    following = np.flatnonzero(valid[slot + 1 :])
    return slot + 1 + int(following[0]) if following.size else None


def boundary_proof(dense: DensePanel, premium_close: np.ndarray, grids: MarketGrids, times: tuple[datetime, ...] = BOUNDARY_TIMES) -> list[dict[str, Any]]:
    """抽样时点上各源被采用的原始记录（BTC 一侧）与第一根没有被采用的记录：``lag = (t − available_time) / 1h`` 必须 >= 0，
    下一根的 ``lag`` 必须 < 0（它在 t 时尚未可用）。DefiLlama 的 ``available_time = snap_date + 1 天``。"""
    origin = _epoch_ms(DEV_START)
    series = (
        ("premium", np.isfinite(premium_close[dense.index_of("BTC/USDT:USDT")])),
        ("coinbase", np.isfinite(grids.cb_close["BTC-USD"])),
        ("deribit", np.isfinite(grids.dvol["BTC"])),
    )
    tables = [(name, valid, last_valid_index(valid)) for name, valid in series]
    available = grids.stable_day * DAY_MS + DAY_MS
    rows: list[dict[str, Any]] = []
    for moment in times:
        t_ms, hour = _epoch_ms(moment), (_epoch_ms(moment) - origin) // HOUR_MS
        for name, valid, table in tables:
            slot = int(table[hour])
            if slot < 0:  # t 之前没有任何可用记录：下一根 = 第一根可用记录（开盘时刻 >= t，所以 t 时还不可用）
                following = _next_slot(valid, -1)
                rows.append({"time": _iso(t_ms), "source": name, "used_record": None, "used_available": None, "lag_hours": None,
                             "next_record": _iso(origin + following * HOUR_MS) if following is not None else None,
                             "next_available": _iso(origin + (following + 1) * HOUR_MS) if following is not None else None,
                             "next_lag_hours": hour - following - 1 if following is not None else None, "note": "该时点之前没有任何可用记录"})
                continue
            following = _next_slot(valid, slot)
            rows.append({
                "time": _iso(t_ms), "source": name, "used_record": _iso(origin + slot * HOUR_MS), "used_available": _iso(origin + (slot + 1) * HOUR_MS),
                "lag_hours": hour - slot - 1, "next_record": _iso(origin + following * HOUR_MS) if following is not None else None,
                "next_available": _iso(origin + (following + 1) * HOUR_MS) if following is not None else None,
                "next_lag_hours": hour - following - 1 if following is not None else None, "note": None,
            })
        position = int(np.searchsorted(available, t_ms, side="right") - 1)
        day = int(grids.stable_day[position]) if position >= 0 else None
        after = int(grids.stable_day[position + 1]) if position + 1 < grids.stable_day.size else None
        rows.append({
            "time": _iso(t_ms), "source": "defillama", "used_record": (date(1970, 1, 1) + timedelta(days=day)).isoformat() if day is not None else None,
            "used_available": _iso(day * DAY_MS + DAY_MS) if day is not None else None,
            "lag_hours": (t_ms - (day * DAY_MS + DAY_MS)) / HOUR_MS if day is not None else None,
            "next_record": (date(1970, 1, 1) + timedelta(days=after)).isoformat() if after is not None else None,
            "next_available": _iso(after * DAY_MS + DAY_MS) if after is not None else None,
            "next_lag_hours": (t_ms - (after * DAY_MS + DAY_MS)) / HOUR_MS if after is not None else None, "note": None,
        })
    for row in rows:
        if row["lag_hours"] is not None:
            assert row["lag_hours"] >= 0, row  # 被采用的记录在 t 时已经可用
        if row["next_lag_hours"] is not None:
            assert row["next_lag_hours"] < 0, row  # 下一根记录在 t 时还没有可用，所以没有被采用
    return rows


def global_causal_proof(
    dense: DensePanel, premium_close: np.ndarray, grids: MarketGrids, sym: np.ndarray, hour: np.ndarray, day_hour: np.ndarray,
) -> dict[str, Any]:
    """审计用到的全部决策时点上的 as-of 核对：逐币种溢价（全部样本行）、Coinbase / Deribit 的原始序列与派生序列（全部决策日）、
    DefiLlama（全部决策日）。任何一处 ``available_time > t`` 都抛 :class:`CausalBreach`。"""
    origin, t_rows = _epoch_ms(DEV_START), _epoch_ms(DEV_START) + hour.astype(np.int64) * HOUR_MS
    asof = last_valid_index(np.isfinite(premium_close))[sym, hour]
    used = asof >= 0
    out = {"premium_all_rows": lag_stats(((asof[used] + 1) * HOUR_MS + origin - t_rows[used]) / HOUR_MS, "逐币种溢价")}
    t_days = grids.t_ms[day_hour]
    spot_btc, spot_eth = grids.spot_close["BTCUSDT"], grids.spot_close["ETHUSDT"]
    derived = {
        "coinbase_btc_prem": np.isfinite(grids.cb_close["BTC-USD"]) & np.isfinite(spot_btc),
        "coinbase_eth_prem": np.isfinite(grids.cb_close["ETH-USD"]) & np.isfinite(spot_eth),
        "coinbase_btc_vol_share": np.isfinite(grids.cb_volume["BTC-USD"]) & np.isfinite(grids.spot_quote_volume["BTCUSDT"]),
        "deribit_btc": np.isfinite(grids.dvol["BTC"]),
        "deribit_eth_btc_spread": np.isfinite(grids.dvol["BTC"]) & np.isfinite(grids.dvol["ETH"]),
    }
    for name, valid in derived.items():
        slot = last_valid_index(valid)[day_hour]
        has = slot >= 0
        out[name] = lag_stats(((slot[has] + 1) * HOUR_MS + origin - t_days[has]) / HOUR_MS, name)
    position = np.searchsorted(grids.stable_day * DAY_MS + DAY_MS, t_days, side="right") - 1
    has = position >= 0
    out["defillama"] = lag_stats((grids.stable_day[position[has]] * DAY_MS + DAY_MS - t_days[has]) / HOUR_MS, "DefiLlama 稳定币")
    out["dvol_available_share_of_days"] = float((last_valid_index(np.isfinite(grids.dvol["BTC"]))[day_hour] >= 0).mean())
    return out


# --------------------------------------------------------------------------------------
# 前向结果、折与时代、总装
# --------------------------------------------------------------------------------------
def forward_outcomes(dense: DensePanel, samples: ReferenceSamples, day_hour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个决策日的两个前向结果：未来 24H 截面收益离散度（当期币池内 ``y`` 的截面标准差，ddof = 1）与
    未来 24H BTC 波动率（BTC 永续 1H 对数收益在 ``[t, t + 24h]`` 上的标准差 × √24，有效收益不足 16 个记 NaN）。"""
    y = samples.y
    low = np.searchsorted(samples.hour_idx, day_hour, side="left")
    high = np.searchsorted(samples.hour_idx, day_hour, side="right")
    dispersion = np.full(day_hour.size, np.nan)
    for k, (a, b) in enumerate(zip(low, high, strict=True)):
        block = y[a:b]
        finite = np.isfinite(block)
        if int(finite.sum()) >= 2:
            dispersion[k] = np.std(block[finite], ddof=1)
    j = dense.index_of("BTC/USDT:USDT")
    close, valid = dense.close[j], dense.valid[j]
    ret = np.full(close.size, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret[1:] = np.where(valid[1:] & valid[:-1], np.log(close[1:] / close[:-1]), np.nan)
    forward = np.full(day_hour.size, np.nan)
    inside = np.flatnonzero(day_hour + 24 < close.size)
    if inside.size:
        window = np.lib.stride_tricks.sliding_window_view(ret, 24)[day_hour[inside] + 1]  # 槽位 h+1 … h+24 的收益
        forward[inside] = _win_std(window, np.isfinite(window), ROLL_MIN_VALID[24]) * math.sqrt(24.0)
    return dispersion, forward


def fold_and_era(day_t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """各决策日所属的折下标（0 ~ 20）与时代下标（0 ~ 2）。"""
    bounds = fold_bounds()
    starts = np.array([_epoch_ms(a) for a, _ in bounds], dtype=np.int64)
    ends = np.array([_epoch_ms(b) for _, b in bounds], dtype=np.int64)
    fold = np.searchsorted(starts, day_t_ms, side="right") - 1
    if np.any(fold < 0) or np.any(day_t_ms > ends[np.maximum(fold, 0)]):
        raise ValueError("有决策日落在 21 折测试段之外")
    era_lo = np.array([_epoch_ms(datetime.fromisoformat(low).replace(tzinfo=UTC)) for _, low, _ in ERAS], dtype=np.int64)
    return fold, np.searchsorted(era_lo, day_t_ms, side="right") - 1


@dataclass
class AuditInputs:
    """Phase 22-A 审计的全部原料（统计与报告在 :mod:`src.data_ext.batch2_stats`）。"""

    window: dict[str, Any]
    samples: ReferenceSamples
    day_hour: np.ndarray  # [n_days] 决策时点的小时下标（每天 00:00 UTC）
    day_t_ms: np.ndarray  # [n_days]
    day_fold: np.ndarray  # [n_days] 折下标
    day_era: np.ndarray  # [n_days] 时代下标
    row_day: np.ndarray  # [n] 每个样本行所属的决策日
    coin: np.ndarray  # [n, 5] 逐币种候选特征
    market: np.ndarray  # [n_days, 11] 市场级候选特征
    dispersion: np.ndarray  # [n_days] 未来 24H 截面收益离散度
    btc_forward_vol: np.ndarray  # [n_days] 未来 24H BTC 波动率
    coverage: dict[str, Any] = field(default_factory=dict)
    causal: dict[str, Any] = field(default_factory=dict)
    aux_check: dict[str, Any] = field(default_factory=dict)
    ingest: dict[str, Any] = field(default_factory=dict)

    @property
    def n_days(self) -> int:
        return int(self.day_hour.size)


def build_audit_inputs(
    repo_root: str | Path, data_ext_root: str | Path | None = None, *, log: Callable[[str], None] = print,
) -> AuditInputs:
    """只读总装：开发面板 → 参照样本 → 四类源因果对齐 → 候选特征、覆盖率、因果证明与交叉核对。``data_ext_root`` 缺省是 ``<repo_root>/data_ext``。"""
    repo_root, data_ext_root = Path(repo_root), Path(data_ext_root) if data_ext_root else Path(repo_root) / "data_ext"
    panel_dir, aux_dir, root = repo_root / "outputs" / "p13a_dev_panels" / "panel", repo_root / "outputs" / "p13a_dev_panels" / "aux_panel", batch2_root(data_ext_root)
    clock = datetime.now(UTC)

    def step(message: str) -> None:
        log(f"[{(datetime.now(UTC) - clock).total_seconds():6.1f}s] {message}")

    if not summary_path(root).exists():
        raise FileNotFoundError(f"缺少 {summary_path(root).as_posix()}（请先运行 scripts/data_ext/ingest_batch2.py）")
    ingest = json.loads(summary_path(root).read_text(encoding="utf-8"))
    step("读开发面板 …")
    panel = load_dev_panel(panel_dir)
    dense, pools, samples = build_world(panel)
    del panel
    step(f"稠密面板 {dense.n_symbols} × {dense.n_hours}，币池 {len(pools)} 个月，参照样本 {samples.n} 行（合格 {int(samples.eligible.sum())}）")
    by_period = period_symbol_map(panel_dir, data_ext_root)
    premium = load_batch2(root, DATASET_OF["premium"])
    close, high, low, grid_stats = premium_grids(premium, dense, by_period)
    asof_grid = last_valid_index(np.isfinite(close))
    step(f"溢价网格：{premium.height} 行，其中 {grid_stats['n_rows_outside_panel_pairs']} 行不在开发面板的 (标的, 月) 组合里")
    sym, hour = samples.symbol_idx, samples.hour_idx
    coin = premium_features(close, high, low, sym, hour, asof_grid[sym, hour])
    day_hour = np.unique(hour)
    grids = market_grids(root, data_ext_root, dense.n_hours)
    market = market_features(grids, dense, day_hour)
    dispersion, btc_forward_vol = forward_outcomes(dense, samples, day_hour)
    day_t_ms = _epoch_ms(DEV_START) + day_hour.astype(np.int64) * HOUR_MS
    day_fold, day_era = fold_and_era(day_t_ms)
    step(f"{day_hour.size} 个决策日；候选特征就位")
    # (a) 覆盖率与质量
    coverage: dict[str, Any] = {"premium": {
        "grid": grid_quality(close, dense.symbols), "landing": {**frame_quality(premium, "symbol", "open_time", "close", positive=False), **grid_stats},
    }}
    coinbase, deribit, stable = (load_batch2(root, DATASET_OF[name]) for name in ("coinbase", "deribit", "defillama"))
    for product in COINBASE_PRODUCTS:
        part = coinbase.filter(pl.col("product") == product)
        coverage[f"coinbase_{product}"] = {
            **hourly_series_quality(np.isfinite(grids.cb_close[product]), grids.cb_close[product], SPECS["coinbase"].start, SPECS["coinbase"].end),
            "landing": frame_quality(part, "product", "open_time", "close"),
        }
    for currency in DERIBIT_CURRENCIES:
        coverage[f"deribit_{currency}"] = {
            **hourly_series_quality(np.isfinite(grids.dvol[currency]), grids.dvol[currency], SPECS["deribit"].start, SPECS["deribit"].end),
            "landing": frame_quality(deribit.filter(pl.col("currency") == currency), "currency", "open_time", "close"),
        }
    coverage["defillama"] = {**daily_quality(grids.stable_day, grids.stable_value, DEV_START.date(), DEV_LAST_DATE), "landing": frame_quality(stable, "snap_date", "available_time", "total_circulating_usd_pegged_usd")}
    coverage["ingest"] = ingest.get("sources", {})
    step("覆盖率与质量 … 交叉核对 aux_panel …")
    coverage["premium"]["panel_crosscheck"], _ = premium_panel_crosscheck(panel_dir, aux_dir, root, by_period, data_ext_root)
    # (b) 因果对齐
    causal = {"boundary": boundary_proof(dense, close, grids), "global": global_causal_proof(dense, close, grids, sym, hour, day_hour)}
    step("因果对齐证明通过")
    return AuditInputs(
        window={"panel_start": DEV_START.isoformat(), "panel_end": DEV_END.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat(),
                "oos_start": OOS_START.isoformat(), "oos_end": OOS_END.isoformat(), "n_folds": N_FOLDS, "pool_sizes": [len(members) for members in pools.values()]},
        samples=samples, day_hour=day_hour, day_t_ms=day_t_ms, day_fold=day_fold, day_era=day_era, row_day=np.searchsorted(day_hour, hour),
        coin=coin, market=market, dispersion=dispersion, btc_forward_vol=btc_forward_vol,
        coverage=coverage, causal=causal, ingest=ingest,
    )
