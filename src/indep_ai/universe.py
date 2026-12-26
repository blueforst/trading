"""【独立 AI 线 · 数据底座与币池】稠密面板数组与每月初严格因果刷新的成熟 Top-20 币池
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 2.2）。

稠密面板
--------
长表面板铺成 ``[合约, 小时]`` 的二维数组，小时轴是 ``[start, end]`` 上连续的 1H 整点网格。**缺线与无效 K 线的槽位
一律记 NaN**（``valid = False``），所以任何按槽位取数的代码都拿不到无效 K 线上的价格、成交额或资金费率。
有效 1H K 线与全仓库同一口径：``open / high / low / close / quote_volume`` 均为正且无 NaN / Inf。

月度成熟币池
------------
每个自然月 1 日 00:00 UTC（``month_start``）只使用 ``timestamp <= month_start - 1h`` 的历史，在各合约里筛出满足全部
条件者，按 30 天 ADV 降序取前 ``top_n``（不足 ``top_n`` 个按实际数量取用）：

1. **上市满 180 天**：截至截断时刻的累计**有效** K 线数 ``>= min_list_bars``（4,320）；
2. **不是稳定币**（裁判层 ``DEFAULT_STABLECOIN_BASES``，与规格书的 20 个底座逐项相同）；
3. **过去 168 小时缺线率 ``<= 5%``**：按时间精确统计 ``(month_start - 168h, month_start - 1h]`` 内的有效 K 线数；
4. **30 天日均成交额 ``>= 50,000,000`` USDT**：``ADV = 截断时刻之前 720 个小时槽位的成交额之和 / 720 * 24``。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
* ADV 在**小时槽位**上求和：缺线槽位按 0 计，窗口正好是月初之前 30 天（裁判层 ``adv_usd`` 取的是「最近 720 行」，
  缺线多时窗口会跨出 30 天；成熟 Top-20 合约缺线极少，两者差异可以忽略，槽位口径更严格）；
* 「候选合约」指截至截断时刻至少有一根有效 K 线的非稳定币合约；还没上市的合约不是候选，
  上市了但有效 K 线不足 ``min_list_bars`` 的合约按 ``listed_lt_min_bars`` 剔除。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge.universe import DEFAULT_STABLECOIN_BASES

HOUR = timedelta(hours=1)
DENSE_COLUMNS: tuple[str, ...] = (
    "timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate",
)
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "base": pl.String,
    "n_bars_cum": pl.Int64,  # 截断时刻（月初前一小时）之前的累计有效 K 线数
    "adv_usd": pl.Float64,  # 30 天日均成交额（720 个小时槽位成交额之和 / 720 × 24）
    "bars_in_window": pl.Int64,  # (month_start - 168h, month_start - 1h] 内的有效 K 线数
    "missing_ratio": pl.Float64,  # 1 - bars_in_window / missing_window_bars
    "qualified": pl.Boolean,  # 满足全部资格条件（是否入池还看名次）
    "reason": pl.String,  # 不合格的原因：listed_lt_min_bars / missing / adv / rank；入池时为 null
    "adv_rank": pl.UInt32,  # 合格合约内按 ADV 降序的名次
    "pool_rank": pl.UInt32,  # 币池内名次（<= top_n 才是当月币池成员）；不在池内为 null
}
REASON_LISTING, REASON_MISSING, REASON_ADV, REASON_RANK, REASON_NONE = (
    "listed_lt_min_bars", "missing", "adv", "rank", "no_candidate",
)
POOL_REASONS: tuple[str, ...] = (REASON_LISTING, REASON_MISSING, REASON_ADV, REASON_RANK)


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TierWeights:
    """训练池分层样本加权（阶段十三-A2，docs/PHASE13A2_SPEC.md 2.2）：交易池成员的样本权重与只属于训练扩展池的样本权重。

    判定严格因果：样本 ``(t, 合约)`` 的合约在 ``t`` 所在月份的因果 Top-20 交易池里取 ``trade_pool``（锁定 1.0），只在 21–50 训练扩展池里取
    ``extra_pool``（锁定 0.3）；拟合段与早停验证段用同一套权重。
    """

    trade_pool: float
    extra_pool: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.trade_pool) and math.isfinite(self.extra_pool)) or min(self.trade_pool, self.extra_pool) <= 0.0:
            raise ValueError("train_tier_weights 的 trade_pool / extra_pool 必须是正的有限数")


@dataclass(frozen=True)
class UniverseParams:
    min_list_bars: int = 4320
    adv_window_bars: int = 720
    min_adv_usd: float = 50_000_000.0
    top_n: int = 20
    missing_window_bars: int = 168
    max_missing_ratio: float = 0.05
    stablecoin_bases: frozenset[str] = frozenset(DEFAULT_STABLECOIN_BASES)
    # ---- 阶段十三-A：训练 / 交易币池解耦（默认关闭 = 都为 None，训练池就是交易池；docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 1）----
    train_top_n: int | None = None  # 训练池的 Top-N（拟合 / 验证段的样本按它铺）
    train_min_adv_usd: float | None = None  # 训练池的 ADV 门槛（必须 <= min_adv_usd，训练池才是交易池的超集）
    # ---- 阶段十三-A2：训练池分层样本加权（默认关闭 = None 即等权；docs/PHASE13A2_SPEC.md 2.2）----
    train_tier_weights: TierWeights | None = None  # 只在训练 / 交易币池解耦且训练池严格更宽（train_top_n > top_n）时才有意义
    # ---- 阶段二十五 Track 1：名次切片（默认 1 = 原行为；docs/PHASE25_REGISTER.md 第 3.2 节）----
    rank_min: int = 1  # 币池名次下限：入池条件是 rank_min <= adv_rank <= top_n（中市值池 Rank 21–55 = 21 / 55；pool_rank 仍记真实 adv_rank）

    def __post_init__(self) -> None:
        if min(self.min_list_bars, self.adv_window_bars, self.missing_window_bars, self.top_n) < 1:
            raise ValueError("币池窗口与 top_n 必须为正整数")
        if self.min_adv_usd <= 0:
            raise ValueError("min_adv_usd 必须 > 0")
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError("max_missing_ratio 必须在 [0, 1] 内")
        if (self.train_top_n is None) != (self.train_min_adv_usd is None):
            raise ValueError("train_top_n 与 train_min_adv_usd 必须同时给出（训练 / 交易币池解耦）或同时缺省")
        if self.train_top_n is not None and (self.train_top_n < self.top_n or not 0 < self.train_min_adv_usd <= self.min_adv_usd):
            raise ValueError("训练池必须是交易池的超集：需要 train_top_n >= top_n 且 0 < train_min_adv_usd <= min_adv_usd")
        if self.train_tier_weights is not None and (self.train_top_n is None or self.train_top_n <= self.top_n):
            raise ValueError("train_tier_weights 只在训练 / 交易币池解耦且训练池严格更宽时才有意义（需要 train_top_n > top_n）")
        if isinstance(self.rank_min, bool) or not isinstance(self.rank_min, int) or not 1 <= self.rank_min <= self.top_n:
            raise ValueError("rank_min 必须是 [1, top_n] 内的整数（1 = 不切片）")
        if self.rank_min > 1 and (self.train_top_n is not None or self.train_tier_weights is not None):
            raise ValueError("rank_min > 1（名次切片）不与训练 / 交易币池解耦（train_top_n / train_min_adv_usd / train_tier_weights）同时使用")


# --------------------------------------------------------------------------------------
# 稠密面板
# --------------------------------------------------------------------------------------
def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：价格四项与成交额均为正，且无 NaN / Inf（缺失一律按无效处理）。"""
    price = pl.col("open", "high", "low", "close", "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


def valid_bars(panel: pl.DataFrame) -> np.ndarray:
    """长表面板逐行的有效 K 线掩码（:func:`is_valid_bar` 的布尔数组）。"""
    return panel.select(is_valid_bar()).to_series().to_numpy()


def month_floor(ts: datetime) -> datetime:
    """``ts`` 所在自然月的 1 日 00:00。"""
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    """``ts`` 所在自然月的下一个月 1 日 00:00。"""
    return month_floor(ts).replace(year=ts.year + 1, month=1) if ts.month == 12 else month_floor(ts).replace(month=ts.month + 1)


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    """窗口 ``[start, end]`` 用到的全部月初刷新时刻：不晚于 ``start`` 的第一个月初，到 ``end`` 为止（升序）。"""
    stamps: list[datetime] = []
    current = month_floor(start)
    while current <= end:
        stamps.append(current)
        current = next_month(current)
    return stamps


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
        """时刻 ``ts`` 在小时轴上的下标（必须恰好落在整点网格上）。"""
        delta = ts - self.start
        i, rest = divmod(int(delta.total_seconds()), 3600)
        if rest or delta.microseconds or delta.days < 0:
            raise ValueError(f"{ts} 不在 [{self.start}, {self.end}] 的 1H 整点网格上")
        return i

    def time_of(self, i: int) -> datetime:
        return self.start + i * HOUR

    @property
    def cum_valid(self) -> np.ndarray:
        """``cum_valid[j, i]`` = 合约 j 截至第 i 小时（含）的累计有效 K 线数。"""
        if self._cum_valid is None:
            self._cum_valid = np.cumsum(self.valid, axis=1, dtype=np.int32)
        return self._cum_valid

    @property
    def cum_qv(self) -> np.ndarray:
        """``cum_qv[j, i]`` = 合约 j 截至第 i 小时（含）的有效 K 线成交额之和（无效槽位记 0）。"""
        if self._cum_qv is None:
            self._cum_qv = np.cumsum(np.where(self.valid, self.quote_volume, 0.0), axis=1)
        return self._cum_qv

    @property
    def cum_funding(self) -> np.ndarray:
        """``cum_funding[j, i]`` = 合约 j 截至第 i 小时（含）的有效 K 线资金费率之和（无效槽位记 0）。"""
        if self._cum_funding is None:
            self._cum_funding = np.cumsum(np.where(self.valid, np.nan_to_num(self.funding_rate), 0.0), axis=1)
        return self._cum_funding

    def bars_before(self, j: int, i: int, window: int) -> int:
        """合约 j 在 ``(i - window, i]`` 内的有效 K 线数。"""
        return int(self.cum_valid[j, i] - (self.cum_valid[j, i - window] if i - window >= 0 else 0))


def build_dense(panel: pl.DataFrame, start: datetime, end: datetime) -> DensePanel:
    """把长表面板铺成稠密数组；面板须含 :data:`DENSE_COLUMNS` 的全部列（缺行不补，记 NaN）。"""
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
    ok = valid_bars(panel)
    shape = (len(symbols), n_hours)
    arrays = [np.full(shape, np.nan) for _ in range(7)]

    def fill(target: np.ndarray, column: str, *, zero_nan: bool) -> None:
        values = panel[column].to_numpy().astype(np.float64)
        if zero_nan:
            values = np.where(np.isnan(values), 0.0, values)
        target[j, hours] = np.where(ok, values, np.nan)

    for target, column in zip(arrays[:4], DENSE_COLUMNS[2:6], strict=True):
        fill(target, column, zero_nan=False)
    for target, column in zip(arrays[4:], DENSE_COLUMNS[6:], strict=True):  # 主动买入成交额 / 资金费率：有效 K 线上的 NaN 记 0
        fill(target, column, zero_nan=True)
    names = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate")
    return DensePanel(symbols=symbols, start=start, valid=_scatter(ok, j, hours, shape), **dict(zip(names, arrays, strict=True)))


def _scatter(ok: np.ndarray, j: np.ndarray, hours: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    return valid


# --------------------------------------------------------------------------------------
# 月度截面
# --------------------------------------------------------------------------------------
TS = pl.Datetime("ms", "UTC")


@dataclass(frozen=True)
class UniverseResult:
    pools: dict[datetime, list[str]]  # month_start -> 当月币池成员（按 ADV 降序；空池为空列表）
    frame: pl.DataFrame  # 每月每个候选合约一行，列见 POOL_SCHEMA


def monthly_cross_section(dense: DensePanel, month_start: datetime, params: UniverseParams) -> pl.DataFrame:
    """月初 ``month_start`` 的候选合约截面（只用 ``timestamp <= month_start - 1h`` 的历史），列见 :data:`POOL_SCHEMA`。

    不合格原因按「上市不足 → 缺线超标 → 成交额不足 → 名次不够」的先后顺序只记第一条。
    """
    cutoff = dense.hour_index(month_start) - 1  # 截断时刻 month_start - 1h：那一根 K 线在月初刚好闭合
    if cutoff < 0:
        return pl.DataFrame(schema=POOL_SCHEMA)
    window = params.missing_window_bars
    adv_window = params.adv_window_bars
    n_bars = dense.cum_valid[:, cutoff].astype(np.int64)
    bars_window = n_bars - np.where(cutoff - window >= 0, dense.cum_valid[:, cutoff - window], 0)
    adv = (dense.cum_qv[:, cutoff] - (dense.cum_qv[:, cutoff - adv_window] if cutoff - adv_window >= 0 else 0.0)) / adv_window * 24.0
    frame = pl.DataFrame(
        {
            "month_start": pl.Series([month_start] * dense.n_symbols, dtype=TS),
            "symbol": pl.Series(list(dense.symbols), dtype=pl.String),
            "base": pl.Series([symbol.split("/")[0] for symbol in dense.symbols], dtype=pl.String),
            "n_bars_cum": pl.Series(n_bars, dtype=pl.Int64),
            "adv_usd": pl.Series(adv, dtype=pl.Float64),
            "bars_in_window": pl.Series(bars_window, dtype=pl.Int64),
        }
    ).with_columns(missing_ratio=1.0 - pl.col("bars_in_window") / window)
    frame = frame.filter((pl.col("n_bars_cum") > 0) & ~pl.col("base").is_in(sorted(params.stablecoin_bases)))  # 候选合约
    null_rank = pl.lit(None, dtype=pl.UInt32)
    frame = frame.with_columns(
        pl.when(pl.col("n_bars_cum") < params.min_list_bars).then(pl.lit(REASON_LISTING))
        .when(pl.col("missing_ratio") > params.max_missing_ratio).then(pl.lit(REASON_MISSING))
        .when(pl.col("adv_usd") < params.min_adv_usd).then(pl.lit(REASON_ADV))
        .otherwise(None)
        .alias("reason"),
        null_rank.alias("adv_rank"),
        null_rank.alias("pool_rank"),
    ).with_columns(qualified=pl.col("reason").is_null())
    ranked = (
        frame.filter(pl.col("qualified")).sort(["adv_usd", "symbol"], descending=[True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).cast(pl.UInt32).alias("adv_rank"))
        .with_columns(
            pl.when((pl.col("adv_rank") >= params.rank_min) & (pl.col("adv_rank") <= params.top_n))  # 阶段二十五：名次切片 [rank_min, top_n]（rank_min = 1 时与原条件逐位相同）
            .then(pl.col("adv_rank")).otherwise(None).alias("pool_rank")
        )
        .with_columns(pl.when(pl.col("pool_rank").is_null()).then(pl.lit(REASON_RANK)).otherwise(None).alias("reason"))
    )
    out = pl.concat([frame.filter(~pl.col("qualified")), ranked.select(frame.columns)], how="vertical")
    return out.select([pl.col(name).cast(dtype) for name, dtype in POOL_SCHEMA.items()]).sort(
        ["adv_usd", "symbol"], descending=[True, False], nulls_last=True
    )


def monthly_pools(dense: DensePanel, first: datetime, last: datetime, params: UniverseParams) -> UniverseResult:
    """月初不晚于 ``first``、到 ``last`` 为止的每个月初截面（:func:`month_starts`）与各月币池成员。"""
    stamps = month_starts(first, last)
    frames = [monthly_cross_section(dense, stamp, params) for stamp in stamps]
    frame = pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=POOL_SCHEMA)
    pools: dict[datetime, list[str]] = {stamp: [] for stamp in stamps}
    if frame.height:
        members = frame.filter(pl.col("pool_rank").is_not_null())
        for (stamp,), part in members.group_by("month_start", maintain_order=True):
            pools[stamp] = part.sort("pool_rank")["symbol"].to_list()
    return UniverseResult(pools=pools, frame=frame.sort(["month_start", "pool_rank", "symbol"], nulls_last=True))


def pool_shortfall(month: pl.DataFrame, top_n: int, *, rank_min: int = 1) -> dict[str, int]:
    """当月币池的空位归因（各项之和 = 目标席位 − 币池成员数；目标席位 = ``top_n − rank_min + 1``，``rank_min`` 缺省 1 时就是 ``top_n``）。

    按 ADV 降序把空位依次记给**最接近入围**的未入池合约及其原因（上市不足 / 缺线超标 / 成交额不足 / 名次不够）；
    未入池的候选合约不够分时，剩下的空位记 ``no_candidate``。
    """
    missing = top_n - rank_min + 1 - int(month["pool_rank"].is_not_null().sum())  # 阶段二十五：名次切片后的目标席位
    out: dict[str, int] = dict.fromkeys((*POOL_REASONS, REASON_NONE), 0)
    if missing <= 0:
        return out
    left = month.filter(pl.col("pool_rank").is_null())
    if rank_min > 1:  # 阶段二十五：名次落在切片之下的合约（参照币池成员）是按设计不入池，不是空位的原因
        left = left.filter(pl.col("adv_rank").is_null() | (pl.col("adv_rank") > top_n))
    reasons = left.sort("adv_usd", descending=True, nulls_last=True)["reason"].to_list() if left.height else []
    for reason in (*reasons[:missing], *(REASON_NONE for _ in range(missing - min(len(reasons), missing)))):
        out[reason] += 1
    return out


COLD_START_MIN_MEMBERS = 5  # 阶段二十五 Track 1 的冷启动防线：某月切片池合格入池人数低于它时在预检里如实单列（不放宽任何门槛）


def rank_band_audit(
    dense: DensePanel, first: datetime, last: datetime, band: UniverseParams, reference: UniverseParams,
) -> dict[str, Any]:
    """阶段二十五 Track 1 的只读币池预检（docs/PHASE25_REGISTER.md 第 3.2 节）：``[first, last]`` 每个自然月里名次切片池 ``band``
    （如 Rank 21–55）与参照池 ``reference``（如 Top-20）的逐月对照，只用各月月初之前的历史选池。

    逐月给出：入池人数与目标席位（``top_n − rank_min + 1``）、空位归因、与参照池的交集成员、入池合约的 30 天 ADV 与月初因果缺线率、
    当月已实现的 1H 缺线率（入池合约在当月各小时槽位里无效 K 线的占比）。汇总给出人数的中位 / 最小 / 最大、ADV 的 P10 / P50 / P90、
    ``overlap_total``（全部月份交集成员数之和，预检强断言它为 0）与 ``cold_start_months``（入池人数低于 :data:`COLD_START_MIN_MEMBERS` 的月份）。
    """
    stamps = month_starts(first, last)
    rows: list[dict[str, Any]] = []
    adv_all: list[float] = []
    missing_all: list[float] = []
    realized_all: list[float] = []
    cold: list[str] = []
    overlap_total = 0
    seats = band.top_n - band.rank_min + 1
    for stamp in stamps:
        mid = monthly_cross_section(dense, stamp, band)
        ref = monthly_cross_section(dense, stamp, reference)
        members = mid.filter(pl.col("pool_rank").is_not_null()).sort("pool_rank")
        ref_members = ref.filter(pl.col("pool_rank").is_not_null())
        overlap = sorted(set(members["symbol"].to_list()) & set(ref_members["symbol"].to_list()))
        overlap_total += len(overlap)
        n_members = members.height
        if n_members < COLD_START_MIN_MEMBERS:
            cold.append(f"{stamp:%Y-%m}")
        first_i = dense.hour_index(stamp)
        stop = min(dense.n_hours, first_i + int((next_month(stamp) - stamp).total_seconds()) // 3600)
        realized: np.ndarray | None = None
        if n_members and stop > first_i:
            index = np.array([dense.index_of(symbol) for symbol in members["symbol"].to_list()])
            realized = ~dense.valid[np.ix_(index, np.arange(first_i, stop))]
            realized_all.extend(realized.mean(axis=1).tolist())
        adv = members["adv_usd"].to_numpy()
        missing = members["missing_ratio"].to_numpy()
        adv_all.extend(adv.tolist())
        missing_all.extend(missing.tolist())
        rows.append({
            "month": f"{stamp:%Y-%m}", "members": n_members, "seats": seats, "qualified": int(mid["qualified"].sum()),
            "reference_members": ref_members.height, "overlap": len(overlap), "overlap_symbols": overlap,
            "shortfall": pool_shortfall(mid, band.top_n, rank_min=band.rank_min),
            "adv_p50": float(np.median(adv)) if n_members else None,
            "missing_ratio_max": float(missing.max()) if n_members else None,
            "realized_missing_mean": float(realized.mean()) if realized is not None else None,
            "top5": members["symbol"].to_list()[:5],
        })

    def quantile(values: list[float], q: float) -> float | None:
        return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if values else None

    counts = [row["members"] for row in rows]
    return {
        "months": rows, "n_months": len(rows),
        "members_median": float(np.median(counts)) if counts else None, "members_min": min(counts) if counts else None,
        "members_max": max(counts) if counts else None,
        "overlap_total": overlap_total, "cold_start_months": cold, "cold_start_min_members": COLD_START_MIN_MEMBERS,
        "adv": {"p10": quantile(adv_all, 0.10), "p50": quantile(adv_all, 0.50), "p90": quantile(adv_all, 0.90)},
        "missing_ratio_at_cutoff": {
            "p50": quantile(missing_all, 0.50), "p90": quantile(missing_all, 0.90), "max": max(missing_all) if missing_all else None,
        },
        "realized_missing": {
            "mean": float(np.mean(realized_all)) if realized_all else None, "p90": quantile(realized_all, 0.90),
            "max": max(realized_all) if realized_all else None,
        },
        "band": {"rank_min": band.rank_min, "top_n": band.top_n, "min_list_bars": band.min_list_bars, "adv_window_bars": band.adv_window_bars,
                 "min_adv_usd": band.min_adv_usd, "max_missing_ratio": band.max_missing_ratio},
        "reference": {"rank_min": reference.rank_min, "top_n": reference.top_n, "min_adv_usd": reference.min_adv_usd},
        "window": {"first": first.isoformat(), "last": last.isoformat()},
    }


__all__ = [
    "DENSE_COLUMNS", "DensePanel", "HOUR", "POOL_REASONS", "POOL_SCHEMA", "REASON_ADV", "REASON_LISTING",
    "REASON_MISSING", "REASON_NONE", "REASON_RANK", "TierWeights", "UniverseParams", "UniverseResult", "build_dense", "is_valid_bar",
    "month_floor", "month_starts", "monthly_cross_section", "monthly_pools", "next_month", "pool_shortfall", "valid_bars",
    "COLD_START_MIN_MEMBERS", "rank_band_audit",
]
