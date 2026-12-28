"""【宏观择时 · 信号】365 日因果滚动经验百分位 → 流动性 ``M_t`` / 衍生品 ``D_t`` 合成得分；BTC / ETH 的 30d / 90d 趋势得分、480h 已实现波动与 ``ATR_20d``
（docs/PHASE29_REGISTER.md 第 3.3 节、口径 K29-9 / K29-10 / K29-12）。

* **因果百分位**：与 ``R0_DEF`` 同一算式，在本模块独立复刻（分支隔离不允许导入）——同一 UTC 决策小时的日度序列上，第 ``d`` 天只看
  ``y[d − 365 : d]``（严格早于 ``d`` 的 365 天）里的有限观测：``p = (#小于 + 0.5 × #等于) / n``；``n < 90`` 或当天值为 NaN 记 NaN（该指标不参与）；
* **合成得分** ``∈ [0, 1]``：参与指标（先乘方向、再过可选的温和变换）的等权平均；有效指标 ``< 2`` 取中性 ``0.50``；
* **趋势得分** ``T_{t,s} = ½ tanh(r_30d / (σ_30d + 1e−8)) + ½ tanh(r_90d / (σ_90d + 1e−8))``：``r`` 是决策小时日度收盘序列（每个决策时点之前最后一根
  闭合 K 线的收盘）上的累计对数收益、``σ`` 是同一窗口内日对数收益的样本标准差；窗口里任何一根收盘缺失记 NaN（不进状态机）；
* **已实现波动** ``σ_s``：决策时点之前 480 根 1H 对数收益（``[t − 480h, t)`` 的闭合 K 线）的样本标准差 × ``√8760``；不足 480 个有效收益记 NaN；
* **``ATR_20d``**：决策时点所在自然日之前最近 20 个完整（已闭合）UTC 自然日的真实波幅 ``max(high − low, |high − 前收|, |low − 前收|)`` 的均值；
  日线由 1H K 线按日聚合（当日 23:00 那根有效才算已闭合），前收是前一个闭合日的日收盘。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, assert_sealed

HOUR = timedelta(hours=1)
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
HOURS_PER_DAY = 24
SYMBOLS: tuple[str, ...] = ("BTC/USDT:USDT", "ETH/USDT:USDT")
LOOKBACK_DAYS = 365
MIN_DAYS = 90
MIN_ACTIVE = 2
NEUTRAL = 0.5
PHASES: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
FRED_LAGS: tuple[str, ...] = ("t2", "t3")
FRED_LAG_SUFFIX: dict[str, str] = {"t2": "", "t3": "_lag3"}
FRED_COLUMNS: tuple[str, ...] = ("vix_chg_20d", "dxy_chg_30d", "nasdaq_ret_30d")
MODERATE_CONTANGO = "moderate_contango_cap90"
VOL_LOOKBACK_HOURS = 480
PERIODS_PER_YEAR_H = 8760
TREND_EPS = 1e-8
ATR_DAYS = 20
_CHUNK = 4096

LIQ_LONG_SHORT, LIQ_LONG_ONLY, DERIV_LONG_SHORT, HYBRID_MACRO_TREND = (
    "liq_long_short", "liq_long_only", "deriv_long_short", "hybrid_macro_trend",
)
MODES: tuple[str, ...] = (LIQ_LONG_SHORT, LIQ_LONG_ONLY, DERIV_LONG_SHORT, HYBRID_MACRO_TREND)
THRESHOLD_KEYS: dict[str, tuple[str, ...]] = {
    LIQ_LONG_SHORT: ("long_enter", "long_exit", "short_enter", "short_exit"),
    LIQ_LONG_ONLY: ("long_enter", "long_exit"),
    DERIV_LONG_SHORT: ("long_enter", "long_exit", "short_enter", "short_exit"),
    HYBRID_MACRO_TREND: ("entry_trend_score", "exit_trend_score", "macro_long_min", "macro_short_max"),
}
LS_THRESHOLDS: Mapping[str, float] = {"long_enter": 0.60, "long_exit": 0.45, "short_enter": 0.35, "short_exit": 0.55}


@dataclass(frozen=True)
class Indicator:
    """一个合成得分的成分：面板列、方向（``+1`` / ``−1``）与可选的百分位变换。"""

    name: str
    sign: float
    transform: str | None = None

    def __post_init__(self) -> None:
        if self.sign not in (1.0, -1.0):
            raise ValueError(f"指标 {self.name} 的方向只能是 +1 / −1，得到 {self.sign!r}")
        if self.transform not in (None, MODERATE_CONTANGO):
            raise ValueError(f"指标 {self.name} 的变换 {self.transform!r} 未登记")

    @property
    def column(self) -> str:
        return self.name


M_INDICATORS: tuple[Indicator, ...] = (
    Indicator("stable_mcap_chg_30d", 1.0), Indicator("defi_tvl_chg_30d", 1.0), Indicator("cb_btc_prem_z_168h", 1.0),
    Indicator("dxy_chg_30d", -1.0), Indicator("vix_chg_20d", -1.0), Indicator("nasdaq_ret_30d", 1.0),
)
D_INDICATORS: tuple[Indicator, ...] = (
    Indicator("btc_iv_rv_spread", 1.0), Indicator("btc_q_front_basis_ann", 1.0, MODERATE_CONTANGO), Indicator("eth_btc_dvol_spread", -1.0),
    Indicator("deribit_binance_btc_fund_spread_7d", 1.0),
)


@dataclass(frozen=True)
class Strategy:
    """一场运行的全部锁定常数（来自参数矩阵）：模式、合成得分的成分、状态机门槛、趋势与止损常数。"""

    run_id: str
    mode: str
    indicators: tuple[Indicator, ...]
    thresholds: Mapping[str, float]
    trend_lookbacks_days: tuple[int, ...] = (30, 90)
    trailing_stop_atr_mult: float = 3.0
    atr_days: int = ATR_DAYS

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"模式 {self.mode!r} 未登记")
        if not self.indicators:
            raise ValueError("合成得分至少要有一个指标")
        expected = THRESHOLD_KEYS[self.mode]
        if sorted(self.thresholds) != sorted(expected):
            raise ValueError(f"模式 {self.mode} 的门槛键必须是 {expected}，得到 {tuple(sorted(self.thresholds))}")
        if self.mode == HYBRID_MACRO_TREND and (len(self.trend_lookbacks_days) != 2 or self.atr_days < 1 or self.trailing_stop_atr_mult <= 0.0):
            raise ValueError("hybrid_macro_trend 需要两个趋势窗口、>= 1 天的 ATR 窗口与 > 0 的止损倍数")


@dataclass(frozen=True)
class MarketPanel:
    """BTC / ETH 的 ``[合约, 小时]`` 稠密数组；无效槽位为 NaN。``start`` 是第 0 小时，第 ``i`` 小时对应 K 线开盘时刻 ``start + i 小时``；
    ``funding_rate[j, i]`` 是下标 ``i`` 那一小时的结算费率（有效 K 线上缺失记 0，与全仓库账本同一规则）。"""

    symbols: tuple[str, ...]
    start: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    funding_rate: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        if self.valid.ndim != 2 or self.valid.shape[0] != len(self.symbols):
            raise ValueError("行情面板必须是 [合约, 小时] 两维且第一维与 symbols 等长")
        for name in ("open", "high", "low", "close", "funding_rate", "valid"):
            if getattr(self, name).shape != self.valid.shape:
                raise ValueError(f"{name} 的形状与 valid 不一致")

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_hours(self) -> int:
        return int(self.valid.shape[1])

    @property
    def end(self) -> datetime:
        return self.start + self.n_hours * HOUR

    def hour_index(self, ts: datetime) -> int:
        """时刻 ``ts`` 在小时轴上的下标（必须恰好落在整点网格上）。"""
        delta = ts - self.start
        i, rest = divmod(int(delta.total_seconds()), 3600)
        if rest or delta.microseconds or delta.days < 0:
            raise ValueError(f"{ts} 不在 [{self.start}, {self.end}] 的 1H 整点网格上")
        return i

    def time_of(self, i: int) -> datetime:
        return self.start + i * HOUR


PANEL_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "funding_rate")


def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：开高低收与成交额均为正，且无 NaN / Inf（缺失一律按无效处理）。"""
    price = pl.col("open", "high", "low", "close", "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


def build_market_panel(panel: pl.DataFrame, symbols: Sequence[str], *, start: datetime, end: datetime) -> MarketPanel:
    """长表面板 → 稠密数组（缺行不补，记 NaN）；面板须含 :data:`PANEL_COLUMNS` 的全部列。"""
    if panel.height == 0:
        raise ValueError("面板为空，无法铺成稠密数组")
    if end < start:
        raise ValueError("end 不能早于 start")
    names = tuple(symbols)
    n_hours = int((end - start) / HOUR) + 1
    order = {symbol: k for k, symbol in enumerate(names)}
    if set(panel["symbol"].unique().to_list()) - set(order):
        raise ValueError("面板里有不在标的清单里的合约，请先按标的裁剪")
    j = panel.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    hours = panel.select(((pl.col("timestamp") - pl.lit(start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    if hours.min() < 0 or hours.max() >= n_hours:
        raise ValueError("面板里有落在 [start, end] 之外的 K 线，请先按窗口裁剪")
    ok = panel.select(is_valid_bar()).to_series().to_numpy()
    shape = (len(names), n_hours)

    def fill(column: str) -> np.ndarray:
        values = panel[column].to_numpy().astype(np.float64)
        out = np.full(shape, np.nan)
        out[j, hours] = np.where(ok, values, np.nan)
        return out

    arrays = {name: fill(name) for name in ("open", "high", "low", "close")}
    funding = np.where(np.isnan(fill("funding_rate")), 0.0, fill("funding_rate"))
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    return MarketPanel(symbols=names, start=start, valid=valid, funding_rate=funding, **arrays)


def read_market_panel(folder: str | Path, symbols: Sequence[str], *, start: datetime, end: datetime) -> pl.DataFrame:
    """读 ``<folder>/year=*/month=*/data.parquet`` 里 ``symbols`` 的 ``[start, end]`` 行（只取 :data:`PANEL_COLUMNS`）。"""
    folder = Path(folder)
    if not any(folder.glob("year=*/month=*/data.parquet")):
        raise FileNotFoundError(f"未找到面板分区：{folder.as_posix()}/year=*/month=*/data.parquet")
    return (
        pl.scan_parquet(f"{folder.resolve().as_posix()}/year=*/month=*/data.parquet")
        .select(PANEL_COLUMNS)
        .filter(pl.col("symbol").is_in(list(symbols)) & (pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
        .collect()
        .sort(["timestamp", "symbol"])
    )


def load_market_panel(folder: str | Path, symbols: Sequence[str], *, start: datetime, end: datetime, sealed_from: datetime) -> MarketPanel:
    """只读开发验证面板的 ``[start, end]`` 行并铺成稠密数组；入口断言 ``end < sealed_from`` 且 ``max(timestamp) < sealed_from``。

    ``sealed_from`` 必须等于 :data:`src.config.DEV_SEALED_FROM`（``2026-06-01`` 起一个字节都不读）。
    """
    if sealed_from != DEV_SEALED_FROM:
        raise ValueError(f"sealed_from 必须是 {DEV_SEALED_FROM.isoformat()}（开发与内部验证池的右端之外是封存盲测集），得到 {sealed_from.isoformat()}")
    if end >= sealed_from:
        raise ValueError(f"data.end = {end.isoformat()} 越过封存起点 {sealed_from.isoformat()}：此后的数据已封存，不读取")
    panel = read_market_panel(folder, symbols, start=start, end=end)
    assert_sealed(panel, sealed_from, f"面板 {folder}")
    return build_market_panel(panel, symbols, start=start, end=end)


def load_market_frame(path: str | Path, *, sealed_from: datetime) -> pl.DataFrame:
    """只读 Batch 3 宏面板 ``macro_1h.parquet``（``timestamp`` 为 1H UTC 整点、严格递增）；入口断言 ``max(timestamp) < sealed_from``。"""
    if sealed_from != DEV_SEALED_FROM:
        raise ValueError(f"sealed_from 必须是 {DEV_SEALED_FROM.isoformat()}（开发与内部验证池的右端之外是封存盲测集），得到 {sealed_from.isoformat()}")
    frame = pl.read_parquet(path)
    if "timestamp" not in frame.columns or frame.height == 0:
        raise ValueError(f"宏面板 {Path(path).as_posix()} 为空或缺少 timestamp 列")
    stamps = frame["timestamp"]
    if stamps.dtype != pl.Datetime("ms", "UTC"):
        raise ValueError(f"宏面板的 timestamp 必须是 Datetime(ms, UTC)，得到 {stamps.dtype}")
    assert_sealed(frame, sealed_from, f"宏面板 {Path(path).as_posix()}")
    return frame.sort("timestamp")


def moderate_contango(pct: np.ndarray | float) -> np.ndarray | float:
    """温和健康变换 ``min(pct, 1.0 − 5.0 × max(0.0, pct − 0.90))``：正基差利多，极端过热（> 90% 分位）主动降分。"""
    values = np.asarray(pct, dtype=np.float64)
    return np.minimum(values, 1.0 - 5.0 * np.maximum(0.0, values - 0.90))


def rolling_percentile(y: np.ndarray) -> np.ndarray:
    """日度序列（缺失的日子为 NaN）→ 每一天的严格因果经验百分位 ``p = (#小于 + 0.5 × #等于) / n``，窗口是严格早于当天的 ``LOOKBACK_DAYS`` 天，
    ``n < MIN_DAYS`` 或当天值为 NaN 记 NaN。"""
    values = np.asarray(y, dtype=np.float64)
    n = values.size
    out = np.full(n, np.nan)
    if n == 0:
        return out
    padded = np.concatenate((np.full(LOOKBACK_DAYS, np.nan), values))[:-1]
    windows = np.lib.stride_tricks.sliding_window_view(padded, LOOKBACK_DAYS)  # 第 d 行 = y[d − 365 : d]（不含当天）
    count = np.isfinite(windows).sum(axis=1)
    ok = (count >= MIN_DAYS) & np.isfinite(values)
    if ok.any():
        rows = windows[ok]
        current = values[ok, None]
        less = (rows < current).sum(axis=1)
        equal = (rows == current).sum(axis=1)
        out[ok] = (less + 0.5 * equal) / count[ok]
    return out


def composite(percentiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``[指标, 天]`` 的（已乘方向、已过变换的）百分位 → ``(合成得分, 参与指标数)``；参与数 ``< MIN_ACTIVE`` 取中性 ``NEUTRAL``。"""
    block = np.asarray(percentiles, dtype=np.float64)
    n_active = np.isfinite(block).sum(axis=0)
    total = np.nansum(block, axis=0)
    score = np.where(n_active >= MIN_ACTIVE, total / np.maximum(n_active, 1), NEUTRAL)
    return score, n_active.astype(np.int16)


def trend_score(closes: np.ndarray, lookbacks: Sequence[int]) -> np.ndarray:
    """日度收盘序列 → 趋势得分 ``Σ_k tanh(r_k / (σ_k + ε)) / K``（``r_k`` = ``k`` 日累计对数收益、``σ_k`` = 同窗口日对数收益的样本标准差）；
    窗口不足或有缺失记 NaN。"""
    values = np.asarray(closes, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(values)
    total = np.zeros(values.size)
    ok_all = np.ones(values.size, dtype=bool)
    for window in lookbacks:
        if window < 2:
            raise ValueError("趋势窗口必须 >= 2 天")
        r = np.full(values.size, np.nan)
        sigma = np.full(values.size, np.nan)
        if values.size <= window:
            ok_all &= False
            continue
        rows = np.lib.stride_tricks.sliding_window_view(logs, window + 1)  # 第 k 行 = logs[k : k + window + 1] → 第 d = k + window 天
        good = np.isfinite(rows).all(axis=1)
        if good.any():
            picked = rows[good]
            r[window:][good] = picked[:, -1] - picked[:, 0]
            sigma[window:][good] = np.diff(picked, axis=1).std(axis=1, ddof=1)
        ok_all &= np.isfinite(r) & np.isfinite(sigma)
        with np.errstate(invalid="ignore"):
            total += np.tanh(r / (sigma + TREND_EPS))
    return np.where(ok_all, total / len(tuple(lookbacks)), np.nan)


def realized_vol(close: np.ndarray, valid: np.ndarray, lookback: int = VOL_LOOKBACK_HOURS) -> np.ndarray:
    """逐小时 ``σ``：下标 ``i`` 用 ``[i − lookback, i)`` 的 1H 对数收益（需 ``lookback`` 个有效收益，即 ``lookback + 1`` 根有效收盘）的样本标准差
    × ``√8760``；不足记 NaN。"""
    values = np.asarray(close, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)
    n = values.size
    out = np.full(n, np.nan)
    if n <= lookback:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(values)
    rets = np.full(n, np.nan)
    rets[1:] = np.where(ok[1:] & ok[:-1], logs[1:] - logs[:-1], np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(rets, lookback)[:-1]  # 第 k 行 = rets[k : k + lookback] → 下标 i = k + lookback（最后一行没有对应的小时，丢掉）
    n_windows = windows.shape[0]
    for begin in range(0, n_windows, _CHUNK):
        chunk = windows[begin : begin + _CHUNK]
        good = np.isfinite(chunk).all(axis=1)
        if good.any():
            out[lookback + begin : lookback + begin + chunk.shape[0]][good] = chunk[good].std(axis=1, ddof=1) * math.sqrt(PERIODS_PER_YEAR_H)
    return out


def daily_bars(high: np.ndarray, low: np.ndarray, close: np.ndarray, valid: np.ndarray, n_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """1H K 线按自然日聚合（小时下标 ``i`` 属于第 ``i // 24`` 天）：返回 ``(日高, 日低, 日收盘, 当日是否已闭合)``。

    已闭合 = 当日 23:00 那根 K 线有效；日高 / 日低 / 日收盘取当日全部有效 K 线（至少要有 23:00 那一根）。"""
    n = close.size
    hi = np.full(n_days, np.nan)
    lo = np.full(n_days, np.nan)
    cl = np.full(n_days, np.nan)
    closed = np.zeros(n_days, dtype=bool)
    for d in range(n_days):
        seg = slice(d * HOURS_PER_DAY, min((d + 1) * HOURS_PER_DAY, n))
        if seg.stop <= seg.start:
            break
        ok = np.asarray(valid, dtype=bool)[seg]
        if seg.stop - seg.start == HOURS_PER_DAY and ok[-1]:
            closed[d] = True
            hi[d] = np.asarray(high, dtype=np.float64)[seg][ok].max()
            lo[d] = np.asarray(low, dtype=np.float64)[seg][ok].min()
            cl[d] = np.asarray(close, dtype=np.float64)[seg][-1]
    return hi, lo, cl, closed


def atr_daily(high: np.ndarray, low: np.ndarray, close: np.ndarray, valid: np.ndarray, atr_days: int = ATR_DAYS) -> np.ndarray:
    """逐小时 ``ATR_n``：下标 ``i`` 所在自然日之前最近 ``n`` 个闭合日的真实波幅均值（任一日缺失记 NaN）。"""
    n = close.size
    n_days = (n + HOURS_PER_DAY - 1) // HOURS_PER_DAY
    hi, lo, cl, closed = daily_bars(high, low, close, valid, n_days)
    tr = np.full(n_days, np.nan)
    for d in range(1, n_days):
        if closed[d] and closed[d - 1]:
            prev = cl[d - 1]
            tr[d] = max(hi[d] - lo[d], abs(hi[d] - prev), abs(lo[d] - prev))
    by_day = np.full(n_days, np.nan)
    for d in range(atr_days, n_days):
        window = tr[d - atr_days : d]
        if np.isfinite(window).all():
            by_day[d] = window.mean()
    return by_day[np.arange(n) // HOURS_PER_DAY]


# --------------------------------------------------------------------------------------
# 信号表
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SignalTable:
    """每个决策时点（面板小时轴下标）一行：合成得分、参与指标数、逐指标百分位（已乘方向、已过变换）、逐合约趋势得分；另带与面板小时轴等长的
    逐合约 ``σ`` 与 ``ATR``（决策与每小时追踪止损共用）。"""

    hour_idx: np.ndarray
    score: np.ndarray
    n_active: np.ndarray
    detail: np.ndarray  # [决策点, 指标]
    detail_names: tuple[str, ...]
    trend: np.ndarray  # [决策点, 合约]
    sigma_hourly: np.ndarray  # [合约, 小时]
    atr_hourly: np.ndarray  # [合约, 小时]

    def __len__(self) -> int:
        return int(self.hour_idx.size)


def market_columns(market: pl.DataFrame, dense: MarketPanel, names: Sequence[str]) -> np.ndarray:
    """市场级表的若干列铺到面板小时轴 ``[列, 小时]``（没有该小时记录或面板之外的行记 NaN）；要求 ``timestamp`` 是 1H UTC 整点且严格递增。"""
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    if epoch.size and (bool((np.diff(epoch) <= 0).any())):
        raise ValueError("市场级表的 timestamp 必须严格递增")
    start_ms = int(dense.start.timestamp() * 1000)
    offset = epoch - start_ms
    if epoch.size and bool((offset % HOUR_MS != 0).any()):
        raise ValueError("市场级表的 timestamp 必须是 1H UTC 整点")
    out = np.full((len(tuple(names)), dense.n_hours), np.nan)
    for k, name in enumerate(names):
        if name not in market.columns:
            raise ValueError(f"市场级表缺少列 {name}")
        values = market[name].to_numpy().astype(np.float64)
        inside = (offset >= 0) & (offset < dense.n_hours * HOUR_MS)
        out[k, offset[inside] // HOUR_MS] = values[inside]
    return out


def build_signals(market: pl.DataFrame, dense: MarketPanel, *, strategy: Strategy, phase: int = 0, fred_lag: str = "t2") -> SignalTable:
    """市场级表（Batch 3 宏面板，含 Batch 2 市场级列）+ BTC / ETH 稠密行情 → 决策时点信号表。

    决策时点 ``t`` = 每个 UTC 自然日的 ``phase:00``（面板小时轴上下标 ``i``）；合成得分读市场级表里 ``timestamp = t`` 的那一行，按同一小时的日度序列取
    365 日因果百分位；趋势得分用 ``t − 1h`` 那根闭合 K 线的收盘序列；``σ`` 与 ``ATR`` 取下标 ``i`` 的值。
    FRED 序列的滞后由 ``fred_lag`` 选列：``t2`` 用正式列（观测滞后 ``T−2``）、``t3`` 用 ``*_lag3`` 列（``T−3`` 敏感性）。
    """
    if phase not in PHASES:
        raise ValueError(f"相位只能是 {PHASES} 之一，得到 {phase!r}")
    if fred_lag not in FRED_LAGS:
        raise ValueError(f"FRED 滞后只能是 {FRED_LAGS} 之一，得到 {fred_lag!r}")
    start_ms = int(dense.start.timestamp() * 1000)
    if start_ms % HOUR_MS:
        raise ValueError("行情面板的起点必须是 1H UTC 整点")
    axis = start_ms + np.arange(dense.n_hours, dtype=np.int64) * HOUR_MS
    day_of = axis // DAY_MS
    day_of -= day_of[0]
    n_days = int(day_of[-1]) + 1
    decision_idx = np.flatnonzero((axis % DAY_MS) // HOUR_MS == phase)
    decision_idx = decision_idx[decision_idx >= 1]  # 第一个决策时点之前要有一根闭合 K 线
    days = day_of[decision_idx]
    suffix = FRED_LAG_SUFFIX[fred_lag]
    names = tuple(indicator.name + (suffix if indicator.name in FRED_COLUMNS else "") for indicator in strategy.indicators)
    columns = market_columns(market, dense, names)
    detail = np.full((decision_idx.size, len(names)), np.nan)
    for k, indicator in enumerate(strategy.indicators):
        daily = np.full(n_days, np.nan)
        daily[days] = indicator.sign * columns[k, decision_idx]  # 方向乘在原始值上再取百分位（与 R0_DEF 同一处理：负向指标 = 1 − 原分位）
        pct = rolling_percentile(daily)[days]
        if indicator.transform == MODERATE_CONTANGO:
            pct = moderate_contango(pct)
        detail[:, k] = pct
    score, n_active = composite(detail.T)
    trend = np.full((decision_idx.size, dense.n_symbols), np.nan)
    sigma_h = np.full((dense.n_symbols, dense.n_hours), np.nan)
    atr_h = np.full((dense.n_symbols, dense.n_hours), np.nan)
    for j in range(dense.n_symbols):
        closes = np.full(n_days, np.nan)
        prior = decision_idx - 1
        good = dense.valid[j, prior]
        closes[days[good]] = dense.close[j, prior[good]]
        trend[:, j] = trend_score(closes, strategy.trend_lookbacks_days)[days]
        sigma_h[j] = realized_vol(dense.close[j], dense.valid[j])
        atr_h[j] = atr_daily(dense.high[j], dense.low[j], dense.close[j], dense.valid[j], strategy.atr_days)
    return SignalTable(
        hour_idx=decision_idx, score=score, n_active=n_active, detail=detail, detail_names=tuple(i.name for i in strategy.indicators), trend=trend,
        sigma_hourly=sigma_h, atr_hourly=atr_h,
    )


__all__ = [
    "ATR_DAYS", "D_INDICATORS", "DAY_MS", "DERIV_LONG_SHORT", "FRED_COLUMNS", "FRED_LAGS", "FRED_LAG_SUFFIX", "HOUR", "HOUR_MS", "HOURS_PER_DAY",
    "HYBRID_MACRO_TREND", "Indicator", "LIQ_LONG_ONLY", "LIQ_LONG_SHORT", "LOOKBACK_DAYS", "LS_THRESHOLDS", "M_INDICATORS", "MIN_ACTIVE", "MIN_DAYS", "MODES",
    "MODERATE_CONTANGO", "NEUTRAL", "PANEL_COLUMNS", "PERIODS_PER_YEAR_H", "PHASES", "SYMBOLS", "MarketPanel", "SignalTable", "Strategy", "THRESHOLD_KEYS", "TREND_EPS",
    "VOL_LOOKBACK_HOURS", "atr_daily", "build_market_panel", "build_signals", "composite", "daily_bars", "is_valid_bar", "load_market_frame",
    "load_market_panel", "market_columns", "moderate_contango", "read_market_panel", "realized_vol", "rolling_percentile", "trend_score",
]
