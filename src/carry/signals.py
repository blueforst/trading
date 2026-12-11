"""【支柱 B · 信号】逐小时的 7 天 / 3 天年化资金费率与期现基差（docs/PHASE5_DUAL_PILLAR_SPEC.md 3.2）。

为兼容 8H、4H 与 1H 不同结算频率的永续合约，不假设结算周期，直接对**滚动窗口内实际发生的资金费率求和**再折算年化：

* ``ann_fund_7d``：最近 168 根 K 线（按该合约自己的行数向后数，含当前行）上 ``funding_rate`` 之和 × 365 / 7；
* ``ann_fund_3d``：最近 72 根 K 线上 ``funding_rate`` 之和 × 365 / 3；
* ``basis``：``(C_perp - M * C_spot) / (M * C_spot)``，永续与现货在**同一小时**都有有效 K 线时才有值。

全部按 K 线开盘时间 ``t`` 对齐：下标 ``t`` 的信号只用 ``<= t`` 的 K 线，在 ``t + 1h``（该 K 线收盘）才可见。
决策时刻 ``T`` 读的是下标 ``T - 1h`` 的信号，成交在 ``T`` 那根 1H K 线的开盘价（信号—成交时间错位）。

有效 K 线：``open / high / low / close`` 均为正且 ``quote_volume > 0``（与分支一同口径）。无效 K 线上的“结算”不计入求和；
窗口不满时按已有行数求和（年化被低估，只会让开仓更保守）。滚动量都加了 ``.over(symbol)``，不会跨到上一个合约的末尾。

:class:`PairBars` 把每个配对的两条腿铺成 ``[配对, 小时]`` 的稠密数组（从 ``start`` 起每小时一格），缺失或无效的 K 线为 NaN。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
NAN = float("nan")
DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class SignalParams:
    long_window: int = 168  # 7 天年化费率的回看 K 线数
    short_window: int = 72  # 3 天年化费率的回看 K 线数

    def __post_init__(self) -> None:
        if self.long_window < 2 or self.short_window < 2:
            raise ValueError("long_window 与 short_window 必须 >= 2")
        if self.short_window > self.long_window:
            raise ValueError("short_window 不能超过 long_window")


@dataclass(frozen=True)
class PairBars:
    """各配对两条腿的稠密数组 ``[配对, 小时]``（从 ``start`` 起每小时一格）；``pairs`` 的行序即配对下标。"""

    pairs: pl.DataFrame  # perp_symbol / spot_symbol / multiplier
    start: datetime
    perp_open: np.ndarray
    perp_close: np.ndarray
    funding: np.ndarray  # 结算小时的实际资金费率；非结算小时为 0.0，无效 K 线为 NaN
    spot_open: np.ndarray
    spot_close: np.ndarray
    ann_fund_7d: np.ndarray
    ann_fund_3d: np.ndarray
    basis: np.ndarray

    def __post_init__(self) -> None:
        # 两条腿的有效 K 线掩码只在构造时算一次：回放里每个决策点都要反复读取，若每次访问都对整个 [配对, 小时] 数组
        # 重算一遍 isnan，整段 3 年回放会慢上千倍（行情数组构造之后不再被改写）
        object.__setattr__(self, "_perp_valid", ~np.isnan(self.perp_close))
        object.__setattr__(self, "_spot_valid", ~np.isnan(self.spot_close))

    @property
    def n_pairs(self) -> int:
        return int(self.perp_close.shape[0])

    @property
    def n_hours(self) -> int:
        return int(self.perp_close.shape[1])

    @property
    def end(self) -> datetime:
        return self.start + timedelta(hours=self.n_hours - 1)

    @property
    def pair_index(self) -> dict[str, int]:
        """永续合约 → 配对下标。"""
        return {symbol: j for j, symbol in enumerate(self.pairs["perp_symbol"].to_list())}

    @property
    def multipliers(self) -> np.ndarray:
        return self.pairs["multiplier"].to_numpy().astype(float)

    @property
    def perp_valid(self) -> np.ndarray:
        """永续腿有效 K 线（收盘价非 NaN）的掩码，构造时算好。"""
        return self._perp_valid

    @property
    def spot_valid(self) -> np.ndarray:
        """现货腿有效 K 线（收盘价非 NaN）的掩码，构造时算好。"""
        return self._spot_valid

    @property
    def timestamps(self) -> pl.Series:
        """逐小时时间戳（1H K 线开盘时间）。"""
        return pl.Series("timestamp", [self.start + timedelta(hours=i) for i in range(self.n_hours)], dtype=TS)


def _is_valid() -> pl.Expr:
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)


def _settled() -> pl.Expr:
    """参与求和的资金费率：有效 K 线上的有限值；无效 K 线上的“结算”与缺失值记 0。"""
    return pl.when(_is_valid() & pl.col("funding_rate").is_finite()).then(pl.col("funding_rate")).otherwise(0.0)


def funding_history(perp: pl.DataFrame, params: SignalParams = SignalParams()) -> pl.DataFrame:
    """永续面板 → 逐行的 ``ann_fund_7d`` / ``ann_fund_3d``（输入须按 ``(symbol, timestamp)`` 排序；保留全部历史，窗口从面板起点起算）。"""
    return perp.with_columns(_settled().alias("_settled")).with_columns(
        pl.when(_is_valid())
        .then(pl.col("_settled").rolling_sum(params.long_window, min_samples=1).over("symbol") * (DAYS_PER_YEAR / 7.0))
        .otherwise(None)
        .alias("ann_fund_7d"),
        pl.when(_is_valid())
        .then(pl.col("_settled").rolling_sum(params.short_window, min_samples=1).over("symbol") * (DAYS_PER_YEAR / 3.0))
        .otherwise(None)
        .alias("ann_fund_3d"),
    ).drop("_settled")


def build_pair_bars(
    perp: pl.DataFrame, spot: pl.DataFrame, pairs: pl.DataFrame, start: datetime, end: datetime, params: SignalParams = SignalParams()
) -> PairBars:
    """永续 / 现货面板 → ``[start, end]``（含两端，UTC 整点）内各配对两条腿的稠密数组与逐小时信号。

    年化资金费率先在整段永续历史上按合约算好（窗口从面板起点起算，样本外起点附近不会因为截断而只加了一部分），
    再裁到窗口内；基差只在两条腿同一小时都有效时有值。
    """
    for name, ts in (("start", start), ("end", end)):
        if ts.minute or ts.second or ts.microsecond:
            raise ValueError(f"{name} 必须是 UTC 整点: {ts}")
    if end < start:
        raise ValueError(f"end ({end}) 不能早于 start ({start})")
    perp_index = {symbol: j for j, symbol in enumerate(pairs["perp_symbol"].to_list())}
    spot_index = {symbol: j for j, symbol in enumerate(pairs["spot_symbol"].to_list())}
    if len(perp_index) != pairs.height:
        raise ValueError("pairs 里的 perp_symbol 不能重复")
    n_hours = int((end - start) / HOUR) + 1
    shape = (pairs.height, n_hours)
    arrays = {name: np.full(shape, NAN) for name in (
        "perp_open", "perp_close", "funding", "spot_open", "spot_close", "ann_fund_7d", "ann_fund_3d", "basis"
    )}
    if pairs.height == 0 or perp.height == 0:
        return PairBars(pairs, start, **arrays)
    ts = pl.col("timestamp")
    hour = ((ts - pl.lit(start)).dt.total_hours()).cast(pl.Int64).alias("_hour")
    in_window = (ts >= start) & (ts <= end)

    perp_rows = funding_history(
        perp.filter(pl.col("symbol").is_in(list(perp_index))).select(
            "symbol", "timestamp", "open", "high", "low", "close", "funding_rate", "quote_volume"
        ).sort(["symbol", "timestamp"]),
        params,
    ).filter(_is_valid() & in_window).select(
        "symbol", hour, "open", pl.col("close"), pl.col("funding_rate"), "ann_fund_7d", "ann_fund_3d"
    )
    spot_rows = spot.filter(pl.col("spot_symbol").is_in(list(spot_index)) & _is_valid() & in_window).select(
        "spot_symbol", hour, "open", pl.col("close")
    )
    joined = (
        perp_rows.join(
            pairs.select("perp_symbol", "spot_symbol", "multiplier"), left_on="symbol", right_on="perp_symbol"
        )
        .join(spot_rows.rename({"open": "spot_open", "close": "spot_close"}), on=["spot_symbol", "_hour"], how="left")
        .with_columns(
            basis=(pl.col("close") - pl.col("multiplier") * pl.col("spot_close")) / (pl.col("multiplier") * pl.col("spot_close"))
        )
    )
    if joined.height:
        j = joined["symbol"].replace_strict(perp_index, default=None, return_dtype=pl.Int64).to_numpy()
        h = joined["_hour"].to_numpy()
        for name, column in (
            ("perp_open", "open"), ("perp_close", "close"), ("funding", "funding_rate"), ("ann_fund_7d", "ann_fund_7d"),
            ("ann_fund_3d", "ann_fund_3d"), ("basis", "basis"),
        ):
            arrays[name][j, h] = joined[column].fill_null(NAN).to_numpy().astype(float)
    # 现货两列直接取自现货面板、与永续那一行是否有效无关：永续停牌 / 缺线的小时里现货照常成交与盯市，
    # 不能因为对不上永续的有效行就被当成缺线（那样现货腿会被错误地按最后有效收盘价撮合）
    spot_linked = spot_rows.join(pairs.select("perp_symbol", "spot_symbol"), on="spot_symbol", how="inner")
    if spot_linked.height:
        sj = spot_linked["perp_symbol"].replace_strict(perp_index, default=None, return_dtype=pl.Int64).to_numpy()
        sh = spot_linked["_hour"].to_numpy()
        for name, column in (("spot_open", "open"), ("spot_close", "close")):
            arrays[name][sj, sh] = spot_linked[column].to_numpy().astype(float)
    return PairBars(pairs, start, **arrays)


def signal_at(bars: PairBars, j: int, hour: int) -> tuple[float, float, float] | None:
    """配对 ``j`` 在第 ``hour`` 根 K 线收盘时可见的 ``(ann_fund_7d, ann_fund_3d, basis)``；任一端缺线或无基差时返回 None。"""
    if hour < 0 or not (bars.perp_valid[j, hour] and bars.spot_valid[j, hour]):
        return None
    values = (float(bars.ann_fund_7d[j, hour]), float(bars.ann_fund_3d[j, hour]), float(bars.basis[j, hour]))
    return None if any(math.isnan(v) for v in values) else values


__all__ = [
    "DAYS_PER_YEAR", "HOUR", "NAN", "PairBars", "SignalParams", "TS", "build_pair_bars", "funding_history", "signal_at",
]
