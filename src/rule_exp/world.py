"""【RULE_EXP · 数据世界】稠密面板数组、扩展面板的小时数组与每月初严格因果刷新的成熟永续币池
（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md 第 0 ~ 1 节）。

分支隔离不允许本包导入其他分支，所以月度成熟币池（上市 ``>= 4,320`` 根有效 1H K 线、前 168 小时
缺线率 ``<= 5%``、前 30 天日均成交额 ``>= 5,000 万`` USDT、剔除稳定币，按 ADV 降序取前 ``top_n``）在这里独立实现一份，
口径与 ``P13_BASE`` **逐项一致**；``tests/test_phase19r_rule_screen.py`` 在同一份合成面板上断言两边逐月逐成员相同。

稠密面板
--------
长表面板铺成 ``[合约, 小时]`` 的二维数组，小时轴是 ``[start, end]`` 上连续的 1H 整点网格；缺线与无效 K 线的槽位一律记 NaN
（``valid = False``）。有效 1H K 线与全仓库同一口径：``open / high / low / close / quote_volume`` 均为正且无 NaN / Inf。
扩展面板只取三列小时聚合（该小时最后一条**有效** 5m 记录的取值）：``m5_oi_close``、``m5_top_ls_pos_close``、
``m5_global_ls_acc_close``；没有记录、或取值非有限 / 非正的槽位记 NaN。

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
DENSE_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "funding_rate")
AUX_COLUMNS: tuple[str, ...] = ("m5_oi_close", "m5_top_ls_pos_close", "m5_global_ls_acc_close")
TS = pl.Datetime("ms", "UTC")
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": TS, "symbol": pl.String, "n_bars_cum": pl.Int64, "adv_usd": pl.Float64, "bars_in_window": pl.Int64,
    "missing_ratio": pl.Float64, "adv_rank": pl.UInt32, "pool_rank": pl.UInt32,
}
REASON_LISTING, REASON_MISSING, REASON_ADV, REASON_RANK = "listed_lt_min_bars", "missing", "adv", "rank"


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UniverseParams:
    """月度成熟永续池的锁定常数（与 ``P13_BASE`` 的 ``universe`` 段逐项相同，只换 ``top_n``）。"""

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


@dataclass
class DensePanel:
    """``[合约, 小时]`` 稠密数组；无效槽位为 NaN。``start`` 是第 0 小时，第 ``i`` 小时对应 K 线 ``[start + i 小时, start + i + 1 小时)``。"""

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


def _scatter(panel: pl.DataFrame, column: str, shape: tuple[int, int], j: np.ndarray, hours: np.ndarray, ok: np.ndarray) -> np.ndarray:
    values = panel[column].to_numpy().astype(np.float64)
    out = np.full(shape, np.nan)
    out[j, hours] = np.where(ok, values, np.nan)
    return out


def build_dense(panel: pl.DataFrame, start: datetime, end: datetime) -> DensePanel:
    """把长表面板铺成稠密数组；面板须含 :data:`DENSE_COLUMNS` 的全部列（缺行不补，记 NaN；有效 K 线上的 NaN 资金费率记 0）。"""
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
    arrays = {name: _scatter(panel, name, shape, j, hours, ok) for name in ("open", "high", "low", "close", "quote_volume")}
    arrays["funding_rate"] = np.nan_to_num(_scatter(panel, "funding_rate", shape, j, hours, ok))  # 有效 K 线上的 NaN 资金费率记 0
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    return DensePanel(symbols=symbols, start=start, valid=valid, **arrays)


# --------------------------------------------------------------------------------------
# 月度截面
# --------------------------------------------------------------------------------------
def month_floor(ts: datetime) -> datetime:
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    return month_floor(ts).replace(year=ts.year + 1, month=1) if ts.month == 12 else month_floor(ts).replace(month=ts.month + 1)


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    """窗口 ``[start, end]`` 用到的全部月初刷新时刻：不晚于 ``start`` 的第一个月初，到 ``end`` 为止（升序）。"""
    stamps: list[datetime] = []
    current = month_floor(start)
    while current <= end:
        stamps.append(current)
        current = next_month(current)
    return stamps


@dataclass(frozen=True)
class UniverseResult:
    pools: dict[datetime, list[str]]  # month_start -> 当月币池成员（按 ADV 降序；空池为空列表）
    frame: pl.DataFrame  # 每月每个候选合约一行（列见 POOL_SCHEMA）与不合格原因
    reasons: dict[str, int]  # 全部月度截面上不合格原因的计数（只作诊断）


def _prefix_total(cum: np.ndarray, hi: np.ndarray, window: int) -> np.ndarray:
    """``cum`` 是逐合约的逐小时前缀和；返回各合约 ``k`` 在 ``[hi[k] − window + 1, hi[k]]`` 上的和（面板起点之前按 0 计）。"""
    rows, low = np.arange(cum.shape[0]), np.maximum(hi - window, 0)
    return cum[rows, hi] - np.where(hi - window >= 0, cum[rows, low], 0.0)


def monthly_cross_section(
    dense: DensePanel, month_start: datetime, params: UniverseParams,
) -> tuple[np.ndarray, list[str], pl.DataFrame]:
    """月初 ``month_start`` 的候选合约截面（只用 ``timestamp <= month_start − 1h`` 的历史）。返回 ``(入池标记, 按 ADV 降序的成员, 明细表)``。"""
    cutoff = dense.hour_index(month_start) - 1  # 截断时刻 month_start − 1h：那一根 K 线在月初刚好闭合
    if cutoff < 0:
        return np.zeros(dense.n_symbols, dtype=bool), [], pl.DataFrame(schema=POOL_SCHEMA)
    window, adv_window = params.missing_window_bars, params.adv_window_bars
    n_bars = dense.cum_valid[:, cutoff].astype(np.int64)
    bars_window = n_bars - np.where(cutoff - window >= 0, dense.cum_valid[:, np.maximum(cutoff - window, 0)], 0)
    adv = _prefix_total(dense.cum_qv, np.full(dense.n_symbols, cutoff), adv_window) / adv_window * 24.0
    bases = np.array([symbol.split("/")[0] for symbol in dense.symbols])
    candidate = (n_bars > 0) & ~np.isin(bases, sorted(params.stablecoin_bases))
    missing = 1.0 - bars_window / window
    reason = np.select(  # 不合格原因按「上市不足 → 缺线超标 → 成交额不足」的先后顺序只记第一条
        [n_bars < params.min_list_bars, missing > params.max_missing_ratio, adv < params.min_adv_usd],
        [REASON_LISTING, REASON_MISSING, REASON_ADV], default="",
    )
    qualified = candidate & (reason == "")
    adv_rank = np.zeros(dense.n_symbols, dtype=np.int64)
    ranked = np.flatnonzero(qualified)
    if ranked.size:  # ADV 降序、同额按合约名升序
        order = ranked[np.lexsort((np.array(dense.symbols)[ranked], -adv[ranked]))]
        adv_rank[order] = np.arange(1, ranked.size + 1)
        reason[order[params.top_n:]] = REASON_RANK
    pool = qualified & (adv_rank >= 1) & (adv_rank <= params.top_n)
    frame = pl.DataFrame(
        {
            "month_start": pl.Series([month_start] * dense.n_symbols, dtype=TS), "symbol": pl.Series(list(dense.symbols), dtype=pl.String),
            "n_bars_cum": pl.Series(n_bars, dtype=pl.Int64), "adv_usd": pl.Series(adv, dtype=pl.Float64),
            "bars_in_window": pl.Series(bars_window, dtype=pl.Int64),
        }
    ).with_columns(missing_ratio=1.0 - pl.col("bars_in_window") / window)
    frame = frame.filter(candidate).with_columns(
        adv_rank=pl.Series(adv_rank, dtype=pl.UInt32).filter(candidate),
        pool_rank=pl.Series(np.where(pool, adv_rank, 0), dtype=pl.UInt32).filter(candidate),
        qualified=pl.Series(pool, dtype=pl.Boolean).filter(candidate), reason=pl.Series(reason, dtype=pl.String).filter(candidate),
    )
    return pool, ([dense.symbols[k] for k in order[: params.top_n]] if ranked.size else []), frame


def monthly_pools(dense: DensePanel, first: datetime, last: datetime, params: UniverseParams) -> UniverseResult:
    """月初不晚于 ``first``、到 ``last`` 为止的每个月初截面（:func:`month_starts`）与各月币池成员。"""
    stamps = month_starts(first, last)
    pools: dict[datetime, list[str]] = {}
    frames: list[pl.DataFrame] = []
    counts: dict[str, int] = {}
    for stamp in stamps:
        _, members, frame = monthly_cross_section(dense, stamp, params)
        pools[stamp] = members
        frames.append(frame)
        for reason, n in sorted(frame.group_by("reason").len().iter_rows(), key=lambda item: str(item[0])):  # 固定键序：不随分组聚合的输出顺序变化
            counts[str(reason)] = counts.get(str(reason), 0) + int(n)
    return UniverseResult(pools=pools, frame=pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=POOL_SCHEMA), reasons=counts)


# --------------------------------------------------------------------------------------
# 扩展面板（三列小时聚合）与只读入口
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuxPanel:
    """扩展面板的稠密数组：与 :class:`DensePanel` 同一合约顺序、同一起点与小时轴；没有可用记录的槽位为 NaN。"""

    oi: np.ndarray  # m5_oi_close：该小时最后一条有效记录的持仓名义
    top_pos: np.ndarray  # m5_top_ls_pos_close：大户多空持仓比
    all_acc: np.ndarray  # m5_global_ls_acc_close：全市场多空账户比

    @property
    def n_hours(self) -> int:
        return int(self.oi.shape[1])


def build_aux(dense: DensePanel, frame: pl.DataFrame) -> AuxPanel:
    """扩展面板长表（键 ``(symbol, timestamp)`` + 三列）→ :class:`AuxPanel`；非有限或非正的取值一律记 NaN。"""
    frame = frame.filter(pl.col("symbol").is_in(list(dense.symbols)))
    shape = (dense.n_symbols, dense.n_hours)
    order = {symbol: k for k, symbol in enumerate(dense.symbols)}
    j = frame.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    hours = frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    if frame.height and (hours.min() < 0 or hours.max() >= dense.n_hours):
        raise ValueError("扩展面板里有落在 [start, end] 之外的小时，请先按窗口裁剪")
    arrays: dict[str, np.ndarray] = {}
    for name, column in zip(("oi", "top_pos", "all_acc"), AUX_COLUMNS, strict=True):
        arr = np.full(shape, np.nan)
        if frame.height:
            values = frame[column].to_numpy().astype(np.float64)
            arr[j, hours] = np.where(np.isfinite(values) & (values > 0.0), values, np.nan)
        arrays[name] = arr
    return AuxPanel(**arrays)


def synthetic_aux(dense: DensePanel, seed: int = 19) -> AuxPanel:
    """冒烟用的扩展面板：由固定种子的合成噪声生成（持仓名义做随机游走、两个多空比围绕 1 波动），只在有效 K 线上有记录。"""
    rng = np.random.default_rng(seed)
    shape = (dense.n_symbols, dense.n_hours)
    scale = np.exp(rng.normal(14.0, 2.0, size=(shape[0], 1)))
    walk = np.clip(np.cumsum(rng.normal(0.0, 0.01, size=shape), axis=1), -0.6, 0.6)
    noise = lambda sigma: np.exp(rng.normal(0.0, sigma, size=shape))  # noqa: E731
    on = dense.valid & (rng.random(shape) > 0.01)  # 1% 的有效小时缺记录，覆盖缺值路径
    return AuxPanel(
        oi=np.where(on, scale * (1.0 + walk) * noise(0.01), np.nan), top_pos=np.where(on, noise(0.25), np.nan),
        all_acc=np.where(on, noise(0.25), np.nan),
    )


def read_aux_panel(folder: str | Path, *, start: datetime, end: datetime) -> pl.DataFrame:
    """读 ``aux_panel/`` 的按月分区（``<folder>/year=*/month=*/aux.parquet``）的键与三列，只取 ``[start, end]`` 内的行。"""
    folder = Path(folder)
    if not any(folder.glob("year=*/month=*/*.parquet")):
        raise FileNotFoundError(
            f"未找到扩展面板分区：{folder.as_posix()}/year=*/month=*/*.parquet（请先执行 scripts/build_p13a_dev_panels.py）"
        )
    return (
        pl.scan_parquet(f"{folder.resolve().as_posix()}/year=*/month=*/*.parquet")
        .select("symbol", "timestamp", *AUX_COLUMNS)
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
    "AUX_COLUMNS", "DENSE_COLUMNS", "HOUR", "POOL_SCHEMA", "AuxPanel", "DensePanel", "UniverseParams", "UniverseResult", "build_aux",
    "build_dense", "is_valid_bar", "load_panels", "month_floor", "month_starts", "monthly_cross_section", "monthly_pools", "next_month",
    "read_aux_panel", "synthetic_aux",
]
