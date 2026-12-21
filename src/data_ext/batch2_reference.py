"""【数据扩展底座 · Batch 2 审计的参照复刻】独立 AI 线的稠密面板、月度成熟 Top-20 币池、28 维同源表格特征、24H 含资金费标签与截面残差
（docs/PHASE22A_REGISTER.md 第 5.1 节）。

AST 隔离不允许 ``src/data_ext/`` import ``src.indep_ai``，而 Phase 22-A 的正交性与 Rank IC 体检需要「独立 AI 线此刻真正在用的 28 维特征、
币池与标签」。这里把锁定定义**逐位复刻**——``src/indep_ai/universe.py`` 的 ``build_dense`` / ``monthly_cross_section`` 与
``src/indep_ai/dataset.py`` 的 ``candidate_pairs`` / ``window_features``（表格部分）/ ``forward_labels`` / ``residual_labels``，
常数取 ``configs/indep_ai/p13a_base.yaml``（窗口 168 根、有效 ≥ 152 根、持有 24H、Top-20 成熟币池、``cs_residual`` 去均值）。
``tests/test_data_ext_batch2.py`` 在合成面板上对照原实现要求最大绝对差为 0。本模块只读、不训练，也不参与任何交易或绩效计算。

只依赖共享底座（``src.judge`` 的 ``add_months`` 与 ``DEFAULT_STABLECOIN_BASES``）；审计用 ``pools`` 只取成员名单，不生成裁判层的币池明细表。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ..config import UTC
from ..judge.splitter import add_months
from ..judge.universe import DEFAULT_STABLECOIN_BASES

HOUR = timedelta(hours=1)
WINDOW_BARS, MIN_VALID_BARS, HOLD_HOURS = 168, 152, 24
DECISION_HOURS = 24  # 审计用主回测的日度决策时钟（每天 00:00 UTC）
MOM_EPS, POS_EPS = 1e-6, 1e-8
MIN_CS_MEMBERS = 2  # 单时间戳去均值要求的最少成员数
FEATURE_CHUNK_ROWS = 100_000  # 表格特征按行分块计算（每行只看自己的窗口）
OOS_START = datetime(2021, 3, 1, tzinfo=UTC)  # 21 折开发验证窗
OOS_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
TEST_MONTHS, N_FOLDS = 3, 21
TABLE_FEATURES: tuple[str, ...] = (
    "ret_4h", "ret_12h", "ret_24h", "ret_72h", "ret_168h",
    "vol_12h", "vol_24h", "vol_72h", "vol_168h",
    "mom_vol_24h", "mom_vol_72h", "mom_vol_168h",
    "hl_mean_12h", "hl_mean_24h", "hl_mean_168h",
    "qvol_rel_4h", "qvol_rel_24h", "qvol_rel_24h_std",
    "taker_imb_4h", "taker_imb_12h", "taker_imb_24h", "taker_imb_72h", "taker_imb_168h",
    "fund_sum_24h", "fund_sum_72h", "fund_sum_168h", "fund_last_nonzero",
    "pos_in_168h",
)
N_FEATURES = len(TABLE_FEATURES)


@dataclass(frozen=True)
class UniverseRules:
    """月度成熟 Top-N 币池的锁定常数（``p13a_base`` 的 universe 段）。"""

    min_list_bars: int = 4320
    adv_window_bars: int = 720
    min_adv_usd: float = 50_000_000.0
    top_n: int = 20
    missing_window_bars: int = 168
    max_missing_ratio: float = 0.05
    stablecoin_bases: frozenset[str] = frozenset(DEFAULT_STABLECOIN_BASES)


DEFAULT_UNIVERSE = UniverseRules()


# --------------------------------------------------------------------------------------
# 稠密面板（逐位复刻 src/indep_ai/universe.py）
# --------------------------------------------------------------------------------------
def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：价格四项与成交额均为正，且无 NaN / Inf。"""
    price = pl.col("open", "high", "low", "close", "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


@dataclass
class DensePanel:
    """``[合约, 小时]`` 稠密数组；无效槽位为 NaN。``start`` 是第 0 小时，第 ``i`` 小时对应 K 线开盘时刻 ``start + i 小时``。"""

    symbols: tuple[str, ...]
    start: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote_volume: np.ndarray
    funding_rate: np.ndarray
    valid: np.ndarray
    _cum_valid: np.ndarray | None = None
    _cum_qv: np.ndarray | None = None
    _cum_funding: np.ndarray | None = None

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_hours(self) -> int:
        return int(self.valid.shape[1])

    @property
    def end(self) -> datetime:
        return self.start + self.n_hours * HOUR

    def index_of(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def hour_index(self, ts: datetime) -> int:
        delta = ts - self.start
        i, rest = divmod(int(delta.total_seconds()), 3600)
        if rest or delta.microseconds or delta.days < 0:
            raise ValueError(f"{ts} 不在 [{self.start}, {self.end}] 的 1H 整点网格上")
        return i

    def time_of(self, i: int) -> datetime:
        return self.start + i * HOUR

    @property
    def cum_valid(self) -> np.ndarray:
        if self._cum_valid is None:
            self._cum_valid = np.cumsum(self.valid, axis=1, dtype=np.int32)
        return self._cum_valid

    @property
    def cum_qv(self) -> np.ndarray:
        if self._cum_qv is None:
            self._cum_qv = np.cumsum(np.where(self.valid, self.quote_volume, 0.0), axis=1)
        return self._cum_qv

    @property
    def cum_funding(self) -> np.ndarray:
        if self._cum_funding is None:
            self._cum_funding = np.cumsum(np.where(self.valid, np.nan_to_num(self.funding_rate), 0.0), axis=1)
        return self._cum_funding


def build_dense(panel: pl.DataFrame, start: datetime, end: datetime) -> DensePanel:
    """长表面板 → 稠密数组（缺行记 NaN）。面板须含 timestamp / symbol 与 7 个数值列。"""
    if panel.height == 0:
        raise ValueError("面板为空，无法铺成稠密数组")
    if end < start:
        raise ValueError("end 不能早于 start")
    n_hours = int((end - start) / HOUR) + 1
    symbols = tuple(sorted(panel["symbol"].unique().to_list()))
    order = {symbol: k for k, symbol in enumerate(symbols)}
    j = panel.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    hours = panel.select(((pl.col("timestamp") - pl.lit(start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    if hours.min() < 0 or hours.max() >= n_hours:
        raise ValueError("面板里有落在 [start, end] 之外的 K 线，请先按窗口裁剪")
    ok = panel.select(is_valid_bar()).to_series().to_numpy()
    shape = (len(symbols), n_hours)
    arrays = [np.full(shape, np.nan) for _ in range(7)]

    def fill(target: np.ndarray, column: str, *, zero_nan: bool) -> None:
        values = panel[column].to_numpy().astype(np.float64)
        if zero_nan:
            values = np.where(np.isnan(values), 0.0, values)
        target[j, hours] = np.where(ok, values, np.nan)

    for target, column in zip(arrays[:4], ("open", "high", "low", "close"), strict=True):
        fill(target, column, zero_nan=False)
    for target, column in zip(arrays[4:], ("quote_volume", "taker_buy_quote_volume", "funding_rate"), strict=True):
        fill(target, column, zero_nan=True)  # 主动买入成交额 / 资金费率：有效 K 线上的 NaN 记 0
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    names = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate")
    return DensePanel(symbols=symbols, start=start, valid=valid, **dict(zip(names, arrays, strict=True)))


# --------------------------------------------------------------------------------------
# 月度成熟币池（逐位复刻 monthly_cross_section 的判定与排序，只返回成员名单）
# --------------------------------------------------------------------------------------
def month_floor(ts: datetime) -> datetime:
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    return month_floor(ts).replace(year=ts.year + 1, month=1) if ts.month == 12 else month_floor(ts).replace(year=ts.year, month=ts.month + 1)


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    stamps: list[datetime] = []
    current = month_floor(start)
    while current <= end:
        stamps.append(current)
        current = next_month(current)
    return stamps


def pool_members(dense: DensePanel, month_start: datetime, rules: UniverseRules = DEFAULT_UNIVERSE) -> list[str]:
    """月初 ``month_start`` 的成熟 Top-N 币池成员（ADV 降序），只用 ``timestamp <= month_start - 1h`` 的历史：
    候选 = 截至截断时刻至少有一根有效 K 线的非稳定币；合格 = 上市满 ``min_list_bars`` 根、过去 168h 缺线率 <= 5%、
    30 天 ADV >= 5,000 万；按 ``(ADV 降序, 符号升序)`` 取前 ``top_n``。"""
    cutoff = dense.hour_index(month_start) - 1
    if cutoff < 0:
        return []
    n_bars = dense.cum_valid[:, cutoff].astype(np.int64)
    bars_window = n_bars - np.where(cutoff - rules.missing_window_bars >= 0, dense.cum_valid[:, cutoff - rules.missing_window_bars], 0)
    adv = (dense.cum_qv[:, cutoff] - (dense.cum_qv[:, cutoff - rules.adv_window_bars] if cutoff - rules.adv_window_bars >= 0 else 0.0)) / rules.adv_window_bars * 24.0
    missing_ratio = 1.0 - bars_window / rules.missing_window_bars
    bases = np.array([symbol.split("/")[0] for symbol in dense.symbols])
    candidate = (n_bars > 0) & ~np.isin(bases, sorted(rules.stablecoin_bases))
    qualified = candidate & (n_bars >= rules.min_list_bars) & ~(missing_ratio > rules.max_missing_ratio) & ~(adv < rules.min_adv_usd)
    order = sorted(np.flatnonzero(qualified), key=lambda k: (-adv[k], dense.symbols[k]))
    return [dense.symbols[k] for k in order[: rules.top_n]]


def monthly_pools(dense: DensePanel, first: datetime, last: datetime, rules: UniverseRules = DEFAULT_UNIVERSE) -> dict[datetime, list[str]]:
    """月初不晚于 ``first``、到 ``last`` 为止的每个月初币池成员。"""
    return {stamp: pool_members(dense, stamp, rules) for stamp in month_starts(first, last)}

# --------------------------------------------------------------------------------------
# 决策时点 × 币池成员的参照样本（逐位复刻 candidate_pairs / build_samples / window_features 的表格部分）
# --------------------------------------------------------------------------------------
def decision_pairs(
    dense: DensePanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, decision_hours: int = DECISION_HOURS,
) -> tuple[np.ndarray, np.ndarray, tuple[datetime, ...]]:
    """``[first, last]`` 内每个决策时点 × 当月币池成员的全部候选样本 ``(合约下标, 小时下标), 月初列表``（按时间、合约升序）。"""
    stamps = tuple(sorted(pools))
    if not stamps:
        raise ValueError("币池为空：没有任何月初刷新时刻")
    clock = np.arange(dense.hour_index(first), dense.hour_index(last) + 1)
    clock = clock[((dense.start.hour + clock) % decision_hours) == 0]
    month_of = np.searchsorted(np.array([dense.hour_index(stamp) for stamp in stamps]), clock, side="right") - 1
    if clock.size and month_of.min() < 0:
        raise ValueError("币池没有覆盖到第一个决策时点所在的月份")
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    syms, hours = [], []
    for m, stamp in enumerate(stamps):
        rows = np.flatnonzero(month_of == m)
        members = [index_of[s] for s in pools[stamp] if s in index_of]
        if rows.size == 0 or not members:
            continue
        hours.append(np.repeat(clock[rows], len(members)))
        syms.append(np.tile(np.array(members, dtype=np.int64), rows.size))
    if not hours:
        empty = np.array([], dtype=np.int64)
        return empty.astype(np.int32), empty, stamps
    return np.concatenate(syms).astype(np.int32), np.concatenate(hours), stamps


def _window(arr: np.ndarray, sym: np.ndarray, hour: np.ndarray, length: int) -> np.ndarray:
    """每个样本的输入窗口 ``[hour - length, hour)``，形状 ``[n, length]``。"""
    view = np.lib.stride_tricks.sliding_window_view(arr, length, axis=1)
    return view[sym, hour - length]


def _tail_stats(x: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """最近 ``k`` 个槽位里有效槽位上的 ``(和, 平方和, 个数)``。"""
    tail, on = x[:, -k:], mask[:, -k:]
    return (tail * on).sum(1), (tail * tail * on).sum(1), on.sum(1)


def _tail_mean(x: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    total, _, count = _tail_stats(x, mask, k)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _sample_std(total: np.ndarray, total_sq: np.ndarray, count: np.ndarray) -> np.ndarray:
    """由 ``(和, 平方和, 个数)`` 得样本标准差（ddof=1）；有效个数不足 2 时为 NaN。"""
    out = np.full(total.shape, np.nan)
    ok = count >= 2
    out[ok] = np.sqrt(np.maximum((total_sq[ok] - total[ok] ** 2 / count[ok]) / (count[ok] - 1), 0.0))
    return out


def table_features(dense: DensePanel, sym: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """28 维同源表格特征 ``[n, 28]``（列序 :data:`TABLE_FEATURES`）：全部由 ``[hour - 168, hour)`` 窗口的逐槽位数组尾部求和得到。
    调用方须先确认入窗资格；全部计算只用窗口内的槽位。"""
    length, n = WINDOW_BARS, sym.size
    m = _window(dense.valid, sym, hour, length).astype(np.float64)
    close, high, low = (_window(getattr(dense, name), sym, hour, length) for name in ("close", "high", "low"))
    qv, tb, fr = (_window(getattr(dense, name), sym, hour, length) for name in ("quote_volume", "taker_buy_quote_volume", "funding_rate"))
    on = m > 0
    r = np.zeros_like(m)
    r[:, 1:] = np.where(on[:, 1:] & on[:, :-1], np.log(close[:, 1:] / close[:, :-1]), 0.0)  # 窗口第一根：前一根在窗口外，记 0
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where(on, (high - low) / close, 0.0)
        lv = np.where(on, np.log(qv + 1.0), 0.0)
        ti = np.where(on, 2.0 * tb / qv - 1.0, 0.0)
    fd = np.where(on, fr, 0.0)
    count = m.sum(1)
    lq = np.where(on, lv - (lv.sum(1) / np.maximum(count, 1))[:, None], 0.0)  # 对数成交额相对窗口内有效均值的超额

    def tail(x: np.ndarray, k: int) -> np.ndarray:
        return x[:, length - k:].sum(1)

    feats: dict[str, np.ndarray] = {}
    vols: dict[int, np.ndarray] = {}
    for k in (4, 12, 24, 72, 168):
        feats[f"ret_{k}h"] = np.where(on[:, -1], tail(r, k), np.nan)  # 窗口末尾无有效价时为 NaN
    for k in (12, 24, 72, 168):
        vols[k] = feats[f"vol_{k}h"] = _sample_std(*_tail_stats(r, m, k))
    for k in (24, 72, 168):
        feats[f"mom_vol_{k}h"] = feats[f"ret_{k}h"] / (vols[k] * math.sqrt(k) + MOM_EPS)
    for k in (12, 24, 168):
        feats[f"hl_mean_{k}h"] = _tail_mean(hl, m, k)
    feats["qvol_rel_24h_std"] = _sample_std(*_tail_stats(lq, m, 24))
    for k in (4, 24):
        feats[f"qvol_rel_{k}h"] = _tail_mean(lq, m, k)
    qv0 = np.where(on, qv, 0.0)
    for k in (4, 12, 24, 72, 168):  # 各子窗内成交额加权的主动买卖失衡
        denom = tail(qv0, k)
        feats[f"taker_imb_{k}h"] = np.where(denom > 0, 2.0 * tail(ti * qv0, k) / denom - 1.0, np.nan)
    for k in (24, 72, 168):
        feats[f"fund_sum_{k}h"] = tail(fd, k)
    nonzero = fd != 0
    feats["fund_last_nonzero"] = np.where(
        nonzero.any(1), fd[np.arange(n), length - 1 - np.argmax(nonzero[:, ::-1], axis=1)], 0.0
    )  # 168h 内最近一次非零资金费率，无则 0.0
    low_min = np.where(on, low, np.inf).min(1)  # 窗口内有效 K 线的最高 / 最低（缺线槽位不参与：ndarray.min 会传播 NaN）
    high_max = np.where(on, high, -np.inf).max(1)
    feats["pos_in_168h"] = np.where(on[:, -1], (close[:, -1] - low_min) / (high_max - low_min + POS_EPS), np.nan)
    return np.column_stack([feats[name] for name in TABLE_FEATURES])


def forward_labels(dense: DensePanel, sym: np.ndarray, hour: np.ndarray, hold_hours: int = HOLD_HOURS) -> np.ndarray:
    """24H 含资金费持有收益 ``open[t + H] / open[t] - 1 - Σ f``；``t`` 或 ``t + H`` 的 K 线无效（或越出面板）时为 NaN。"""
    inside = hour + hold_hours < dense.n_hours
    exit_hour = np.where(inside, hour + hold_hours, 0)
    entry, exit_ = dense.open[sym, hour], dense.open[sym, exit_hour]
    cum = dense.cum_funding
    funding = cum[sym, np.maximum(exit_hour - 1, 0)] - np.where(hour >= 1, cum[sym, np.maximum(hour - 1, 0)], 0.0)
    ok = inside & (entry > 0) & (exit_ > 0)  # 无效 K 线的开盘价为 NaN，比较结果为 False
    return np.where(ok, exit_ / entry - 1.0 - funding, np.nan)


def residual_labels(hour_idx: np.ndarray, y: np.ndarray, min_members: int = MIN_CS_MEMBERS) -> np.ndarray:
    """``cs_residual`` 标签：同一决策时点内对全部有效标签去均值（行须按决策时点升序）；有效标签不足 ``min_members`` 的时点全部记 NaN。"""
    hour_idx, y = np.asarray(hour_idx), np.asarray(y, dtype=np.float64)
    if hour_idx.ndim != 1 or y.shape != hour_idx.shape:
        raise ValueError("hour_idx 必须是一维数组，且与 y 同形")
    if hour_idx.size and np.any(hour_idx[1:] < hour_idx[:-1]):
        raise ValueError("样本必须按决策时点升序排列（同一时点的合约相邻）")
    out = np.full(y.shape, np.nan)
    if not hour_idx.size:
        return out
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    for start, stop in zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True):
        block = y[start:stop]
        members = np.flatnonzero(np.isfinite(block))
        if members.size < min_members:
            continue
        mean = math.fsum(block[members]) / members.size
        out[start + members] = block[members] - mean
    return out


@dataclass
class ReferenceSamples:
    """日度决策时点 × 当月币池成员的参照样本表（按时间、合约升序）：入窗资格、28 维特征、标签与截面残差。"""

    symbols: tuple[str, ...]
    start: datetime
    symbol_idx: np.ndarray  # [n] int32：合约在稠密面板里的下标
    hour_idx: np.ndarray  # [n] int64：决策时点在稠密面板小时轴上的下标
    n_valid: np.ndarray  # [n] 输入窗口内的有效 K 线数
    eligible: np.ndarray  # [n] 入窗资格（窗口内有效 K 线 >= 152 根且 t - 1h 有效）
    y: np.ndarray  # [n] 24H 含资金费持有收益（缺失或不合格时为 NaN）
    y_residual: np.ndarray  # [n] 同一时点内去均值的残差标签
    tab: np.ndarray  # [n, 28] 同源表格特征（不合格样本全 NaN）
    pools: dict[datetime, list[str]]
    stamps: tuple[datetime, ...]

    @property
    def n(self) -> int:
        return int(self.hour_idx.size)

    def time_of(self, row: int) -> datetime:
        return self.start + int(self.hour_idx[row]) * HOUR


def build_reference(
    dense: DensePanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, decision_hours: int = DECISION_HOURS,
) -> ReferenceSamples:
    """``[first, last]`` 内全部候选样本的 28 维特征、标签、入窗资格与截面残差（表格特征按行分块计算，每行只看自己的窗口）。"""
    sym, hour, stamps = decision_pairs(dense, pools, first, last, decision_hours)
    n, length = sym.size, WINDOW_BARS
    full = hour >= length
    end = np.maximum(hour - 1, 0)
    n_valid = np.zeros(n, dtype=np.int64)
    inner = end - length >= 0
    n_valid[full] = dense.cum_valid[sym[full], end[full]] - np.where(
        inner[full], dense.cum_valid[sym[full], np.maximum(end[full] - length, 0)], 0
    )
    eligible = full & (n_valid >= MIN_VALID_BARS) & dense.valid[sym, end]
    tab = np.full((n, N_FEATURES), np.nan)
    y = np.full(n, np.nan)
    rows = np.flatnonzero(eligible)
    for low in range(0, rows.size, FEATURE_CHUNK_ROWS):
        part = rows[low: low + FEATURE_CHUNK_ROWS]
        tab[part] = table_features(dense, sym[part], hour[part])
        y[part] = forward_labels(dense, sym[part], hour[part])
    return ReferenceSamples(
        symbols=dense.symbols, start=dense.start, symbol_idx=sym, hour_idx=hour, n_valid=n_valid, eligible=eligible, y=y,
        y_residual=residual_labels(hour, y), tab=tab, pools=pools, stamps=stamps,
    )


# --------------------------------------------------------------------------------------
# 21 折测试段（与 build_folds 同一口径：每折 3 个自然月，恰好铺满样本外窗口）
# --------------------------------------------------------------------------------------
def _shift_months(ts: datetime, delta: int) -> datetime:
    year, month = add_months(ts.year, ts.month, delta)
    return ts.replace(year=year, month=month)


def fold_bounds(
    oos_start: datetime = OOS_START, oos_end: datetime = OOS_END, test_months: int = TEST_MONTHS, n_folds: int = N_FOLDS,
) -> list[tuple[datetime, datetime]]:
    """``n_folds`` 折的测试段 ``[test_start, test_end]``（两端都含）；铺不满样本外窗口时直接报错。"""
    folds: list[tuple[datetime, datetime]] = []
    for k in range(n_folds):
        test_start = _shift_months(oos_start, k * test_months)
        next_start = _shift_months(oos_start, (k + 1) * test_months)
        folds.append((test_start, min(next_start - HOUR, oos_end)))
    if folds[-1][1] != oos_end:
        raise ValueError(f"{n_folds} × {test_months} 个月铺不满样本外窗口 [{oos_start}, {oos_end}]")
    return folds
