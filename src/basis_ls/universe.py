"""【CS_BASIS · 数据底座与币池】稠密面板数组、扩展面板的溢价列与每月初严格因果刷新的成熟 Top-20 永续池
（docs/PHASE15A_CS_BASIS_SPEC.md 第 2 节）。

口径与独立 AI 线的 ``P13_BASE`` **逐项一致**（上市 ``>= 4,320`` 根有效 1H K 线、前 168 小时缺线率 ``<= 5%``、前 30 天日均成交额
``>= 5,000 万`` USDT、剔除稳定币，按 ADV 降序取前 ``top_n``）。分支隔离不允许本包导入 ``src.indep_ai``，所以这里独立实现一份；
``tests/test_phase15a_basis_ls.py`` 在同一份合成面板上断言两边的月度币池逐月逐成员相同。

稠密面板
--------
长表面板铺成 ``[合约, 小时]`` 的二维数组，小时轴是 ``[start, end]`` 上连续的 1H 整点网格；缺线与无效 K 线的槽位一律记 NaN
（``valid = False``）。有效 1H K 线与全仓库同一口径：``open / high / low / close / quote_volume`` 均为正且无 NaN / Inf。

封存红线（AGENTS.md 第 6 节）
----------------------------
面板与扩展面板都从 ``outputs/p13a_dev_panels/`` 只读；:func:`load_panels` 在入口断言 ``data.end < sealed_from`` 且读到的
``max(timestamp) < sealed_from``，违反时直接 ``ValueError``。``2026-06-01`` 起的任何字节都不读取。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, assert_sealed
from ..data.panel_builder import read_panel
from ..judge.universe import DEFAULT_STABLECOIN_BASES

HOUR = timedelta(hours=1)
DENSE_COLUMNS: tuple[str, ...] = (
    "timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate",
)
AUX_COLUMN = "premium_close"  # 扩展面板里唯一用到的列：永续相对指数的溢价（收盘时刻）
TS = pl.Datetime("ms", "UTC")
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": TS, "symbol": pl.String, "base": pl.String, "n_bars_cum": pl.Int64, "adv_usd": pl.Float64,
    "bars_in_window": pl.Int64, "missing_ratio": pl.Float64, "qualified": pl.Boolean, "reason": pl.String,
    "adv_rank": pl.UInt32, "pool_rank": pl.UInt32,
}
REASON_LISTING, REASON_MISSING, REASON_ADV, REASON_RANK = "listed_lt_min_bars", "missing", "adv", "rank"


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UniverseParams:
    """月度成熟 Top-20 永续池的锁定常数（规格书 2；与 ``P13_BASE`` 的 ``universe`` 段逐项相同）。"""

    min_list_bars: int = 4320
    adv_window_bars: int = 720
    min_adv_usd: float = 50_000_000.0
    top_n: int = 20
    missing_window_bars: int = 168
    max_missing_ratio: float = 0.05
    stablecoin_bases: frozenset[str] = frozenset(DEFAULT_STABLECOIN_BASES)

    def __post_init__(self) -> None:
        if min(self.min_list_bars, self.adv_window_bars, self.missing_window_bars, self.top_n) < 1:
            raise ValueError("币池窗口与 top_n 必须为正整数")
        if self.min_adv_usd <= 0:
            raise ValueError("min_adv_usd 必须 > 0")
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError("max_missing_ratio 必须在 [0, 1] 内")


# --------------------------------------------------------------------------------------
# 稠密面板
# --------------------------------------------------------------------------------------
def is_valid_bar() -> pl.Expr:
    """有效 1H K 线：价格四项与成交额均为正，且无 NaN / Inf（缺失一律按无效处理）。"""
    price = pl.col("open", "high", "low", "close", "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


def month_floor(ts: datetime) -> datetime:
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    if ts.month == 12:
        return month_floor(ts).replace(year=ts.year + 1, month=1)
    return month_floor(ts).replace(month=ts.month + 1)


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
        """``cum_funding[j, i]`` = 合约 j 截至第 i 小时（含）的有效 K 线资金费率之和（无效槽位记 0）。"""
        if self._cum_funding is None:
            self._cum_funding = np.cumsum(np.where(self.valid, np.nan_to_num(self.funding_rate), 0.0), axis=1)
        return self._cum_funding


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
    ok = panel.select(is_valid_bar()).to_series().to_numpy()
    shape = (len(symbols), n_hours)
    names = ("open", "high", "low", "close", "quote_volume", "funding_rate")
    arrays: dict[str, np.ndarray] = {}

    def fill(column: str, *, zero_nan: bool) -> np.ndarray:
        values = panel[column].to_numpy().astype(np.float64)
        if zero_nan:
            values = np.where(np.isnan(values), 0.0, values)
        out = np.full(shape, np.nan)
        out[j, hours] = np.where(ok, values, np.nan)
        return out

    for name in names[:5]:
        arrays[name] = fill(name, zero_nan=False)
    arrays["funding_rate"] = fill("funding_rate", zero_nan=True)  # 有效 K 线上的 NaN 资金费率记 0（与全仓库账本同一规则）
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    return DensePanel(symbols=symbols, start=start, valid=valid, **arrays)


# --------------------------------------------------------------------------------------
# 月度截面
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UniverseResult:
    pools: dict[datetime, list[str]]  # month_start -> 当月币池成员（按 ADV 降序；空池为空列表）
    frame: pl.DataFrame  # 每月每个候选合约一行，列见 POOL_SCHEMA


def monthly_cross_section(dense: DensePanel, month_start: datetime, params: UniverseParams) -> pl.DataFrame:
    """月初 ``month_start`` 的候选合约截面（只用 ``timestamp <= month_start - 1h`` 的历史），列见 :data:`POOL_SCHEMA`。

    不合格原因按「上市不足 → 缺线超标 → 成交额不足 → 名次不够」的先后顺序只记第一条。
    """
    cutoff = dense.hour_index(month_start) - 1  # 截断时刻 month_start − 1h：那一根 K 线在月初刚好闭合
    if cutoff < 0:
        return pl.DataFrame(schema=POOL_SCHEMA)
    window, adv_window = params.missing_window_bars, params.adv_window_bars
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
        .with_columns(pl.when(pl.col("adv_rank") <= params.top_n).then(pl.col("adv_rank")).otherwise(None).alias("pool_rank"))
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


# --------------------------------------------------------------------------------------
# 扩展面板（只用 premium_close 一列）与只读入口
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuxPanel:
    """扩展面板的稠密数组：与 :class:`DensePanel` 同一合约顺序、同一起点与小时轴；没有记录的槽位为 NaN。"""

    premium_close: np.ndarray

    @property
    def n_hours(self) -> int:
        return int(self.premium_close.shape[1])


def build_aux(dense: DensePanel, frame: pl.DataFrame) -> AuxPanel:
    """扩展面板长表（键 ``(symbol, timestamp)`` + ``premium_close``）→ :class:`AuxPanel`；非有限值一律记 NaN。"""
    frame = frame.filter(pl.col("symbol").is_in(list(dense.symbols)))
    shape = (dense.n_symbols, dense.n_hours)
    arr = np.full(shape, np.nan)
    if frame.height:
        order = {symbol: k for k, symbol in enumerate(dense.symbols)}
        j = frame.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
        hours = frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
        if hours.min() < 0 or hours.max() >= dense.n_hours:
            raise ValueError("扩展面板里有落在 [start, end] 之外的小时，请先按窗口裁剪")
        values = frame[AUX_COLUMN].to_numpy().astype(np.float64)
        arr[j, hours] = np.where(np.isfinite(values), values, np.nan)
    return AuxPanel(premium_close=arr)


def synthetic_aux(dense: DensePanel, seed: int = 11) -> AuxPanel:
    """冒烟用的扩展面板：由固定种子的合成噪声生成溢价（只在有效 K 线上有记录），只供端到端冒烟。"""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 5.0e-4, size=(dense.n_symbols, dense.n_hours))
    return AuxPanel(premium_close=np.where(dense.valid, noise, np.nan))


def read_aux_panel(folder: str | Path, *, start: datetime, end: datetime) -> pl.DataFrame:
    """读 ``aux_panel/`` 的按月分区（``<folder>/year=*/month=*/*.parquet``）的 ``symbol / timestamp / premium_close``，只取 ``[start, end]`` 内的行。"""
    folder = Path(folder)
    if not any(folder.glob("year=*/month=*/*.parquet")):
        raise FileNotFoundError(
            f"未找到扩展面板分区：{folder.as_posix()}/year=*/month=*/*.parquet（请先执行 scripts/build_p13a_dev_panels.py）"
        )
    return (
        pl.scan_parquet(f"{folder.resolve().as_posix()}/year=*/month=*/*.parquet")
        .select("symbol", "timestamp", AUX_COLUMN)
        .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).collect().sort(["timestamp", "symbol"])
    )


def load_panels(
    panel_dir: str | Path, aux_panel_dir: str | Path, *, start: datetime, end: datetime, sealed_from: datetime,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """只读开发验证面板与扩展面板的 ``[start, end]`` 行；入口断言 ``end < sealed_from`` 且两份表 ``max(timestamp) < sealed_from``。

    ``sealed_from`` 必须等于 :data:`src.config.DEV_SEALED_FROM`（AGENTS.md 第 6 节：``2026-06-01`` 起一个字节都不读）。
    """
    if sealed_from != DEV_SEALED_FROM:
        raise ValueError(f"sealed_from 必须是 {DEV_SEALED_FROM.isoformat()}（开发与内部验证池的右端之外是封存盲测集），得到 {sealed_from.isoformat()}")
    if end >= sealed_from:
        raise ValueError(f"data.end = {end.isoformat()} 越过封存起点 {sealed_from.isoformat()}：此后的数据已封存，不读取（AGENTS.md 第 6 节）")
    panel = read_panel(panel_dir, start=start, end=end, columns=list(DENSE_COLUMNS))
    assert_sealed(panel, sealed_from, f"面板 {panel_dir}")
    aux = read_aux_panel(aux_panel_dir, start=start, end=end)
    assert_sealed(aux, sealed_from, f"扩展面板 {aux_panel_dir}")
    return panel, aux


__all__ = [
    "AUX_COLUMN", "DENSE_COLUMNS", "HOUR", "POOL_SCHEMA", "AuxPanel", "DensePanel", "UniverseParams", "UniverseResult", "build_aux",
    "build_dense", "is_valid_bar", "load_panels", "month_floor", "month_starts", "monthly_cross_section", "monthly_pools", "next_month",
    "read_aux_panel", "synthetic_aux",
]
