"""【支柱 B · 币池】每月初严格因果刷新的成熟配对套利池（docs/PHASE5_DUAL_PILLAR_SPEC.md 1.1 第 3 条、3.1）。

可新开仓的套利池按**自然月**刷新：每个自然月 1 日 00:00 UTC（``month_start``）只使用 ``timestamp <= month_start - 1h`` 的历史，
在各静态候选配对（:func:`src.carry.spot_data.pair_candidates`）里筛出满足全部条件者，按 ``min(ADV_perp, ADV_spot)`` 降序取 Top 15：

1. 永续上市满 180 天（截至截断时刻的累计 K 线数 ``n_bars_cum >= min_list_bars``，口径同裁判层 ``add_symbol_history``），
   且永续与现货的基础资产都不是稳定币（裁判层 ``DEFAULT_STABLECOIN_BASES``）；
2. 过去 30 天永续日均成交额 ``>= 50,000,000``、现货日均成交额 ``>= 20,000,000`` USDT（裁判层 ``adv_usd``：最近 720 行成交额之和 / 30）；
3. 过去 168 小时永续与现货的**缺线率**均 ``<= 5%``：按时间精确统计 ``(month_start - 169h, month_start - 1h]`` 内的有效 K 线数
   （价格四项为正且成交额为正），复用裁判层 :func:`src.judge.universe.bars_in_window`；
4. 同一 168 小时窗口内，逐小时价格比 ``P_perp / (M * P_spot)`` 的中位数落在 ``[0.85, 1.15]``——杜绝同名异币错配。

月初掉出套利池的已持仓配对不被强平，只是当月不能再新开仓（由回测引擎处理，见 ``src/carry/backtester.py``）。

防泄露约定
----------
* 累计 K 线数、30 天成交额这类逐行量都是后视的，在整段历史上算一次即可；每个月初的截面只取 ``<= month_start - 1h`` 的最后一行；
* 缺线统计以截断时刻 ``month_start - 1h`` 为锚（那一根 K 线在月初刚好闭合）：已经停止交易一段时间的配对，停牌之后的小时全算缺线。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from ..judge.universe import DEFAULT_STABLECOIN_BASES, UniverseParams, add_symbol_history, bars_in_window
from .spot_data import PAIR_SCHEMA, perp_base, spot_base

HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": TS,
    **PAIR_SCHEMA,
    "pool_rank": pl.UInt32,  # 合格配对内按 min(ADV_perp, ADV_spot) 降序的名次（名次 ≤ Top N 才是当月套利池成员，开仓按名次顺序分配）；不合格的配对为 null
    "pair_adv_usd": pl.Float64,  # min(ADV_perp, ADV_spot)
    "adv_perp_usd": pl.Float64,
    "adv_spot_usd": pl.Float64,
    "n_bars_cum": pl.Int64,  # 永续累计 K 线数
    "bars_in_window_perp": pl.Int64,  # 168 小时窗口内的有效 K 线数
    "bars_in_window_spot": pl.Int64,
    "missing_ratio_perp": pl.Float64,
    "missing_ratio_spot": pl.Float64,
    "ratio_median": pl.Float64,  # 168 小时价格比中位数
    "n_matched": pl.Int64,  # 参与价格比统计的匹配小时数
    "eligible": pl.Boolean,  # 满足全部条件
    "reason": pl.String,  # 不合格的原因（合格时为 null）
}


@dataclass(frozen=True)
class CarryUniverseParams:
    min_list_bars: int = 4320
    adv_window_bars: int = 720
    min_perp_adv_usd: float = 50_000_000.0
    min_spot_adv_usd: float = 20_000_000.0
    top_n: int = 15
    missing_window_bars: int = 168
    max_missing_ratio: float = 0.05
    ratio_min: float = 0.85
    ratio_max: float = 1.15
    stablecoin_bases: frozenset[str] = frozenset(DEFAULT_STABLECOIN_BASES)

    def __post_init__(self) -> None:
        if min(self.min_list_bars, self.adv_window_bars, self.missing_window_bars, self.top_n) < 1:
            raise ValueError("币池窗口与 top_n 必须为正整数")
        if self.min_perp_adv_usd <= 0 or self.min_spot_adv_usd <= 0:
            raise ValueError("ADV 门槛必须 > 0")
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError("max_missing_ratio 必须在 [0, 1] 内")
        if not 0.0 < self.ratio_min < self.ratio_max:
            raise ValueError("需要 0 < ratio_min < ratio_max")


# --------------------------------------------------------------------------------------
# 时间小工具（与分支一的月度币池同口径；分支隔离，不能从 src.cta 导入）
# --------------------------------------------------------------------------------------
def month_floor(ts: datetime) -> datetime:
    """``ts`` 所在自然月的 1 日 00:00。"""
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    """``ts`` 所在自然月的下一个月 1 日 00:00。"""
    return month_floor(ts).replace(year=ts.year + 1, month=1) if ts.month == 12 else month_floor(ts).replace(month=ts.month + 1)


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    """窗口 ``[start, end]`` 内用到的全部月初刷新时刻：不晚于 ``start`` 的第一个月初，到 ``end`` 为止（升序）。"""
    stamps: list[datetime] = []
    if end < start:
        return stamps
    current = month_floor(start)
    while current <= end:
        stamps.append(current)
        current = next_month(current)
    return stamps


# --------------------------------------------------------------------------------------
# 月度截面
# --------------------------------------------------------------------------------------
def _valid() -> pl.Expr:
    """有效 K 线：价格四项均为正且成交额为正（缺失按无效处理；与分支一的 ``is_valid_bar`` 同口径）。"""
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)


def _last_rows(frame: pl.DataFrame, symbol: str, cutoff: datetime) -> pl.DataFrame:
    """``timestamp <= cutoff`` 的各合约末行（已按 (symbol, timestamp) 排序的表）。"""
    ts = pl.col("timestamp")
    return frame.filter(ts <= cutoff).filter(ts == ts.max().over(symbol))


def _bars_in_window(valid_history: pl.DataFrame, cutoff: datetime, window: int) -> pl.DataFrame:
    """各合约在 ``(cutoff - window, cutoff]`` 内的有效 K 线数：行时间戳钉在 ``cutoff``（月初前一小时）上。

    以截断时刻为锚：窗口正好是月初之前 ``window`` 根可观测的 K 线；已经停止交易一段时间的配对，停牌到截断时刻之间的小时全算缺线。
    """
    rows = _last_rows(valid_history, "symbol", cutoff).with_columns(pl.lit(cutoff, dtype=TS).alias("timestamp"))
    count = bars_in_window(valid_history, rows, window)
    return pl.concat([rows.select("symbol"), count.to_frame("bars")], how="horizontal")


def monthly_universes(
    perp: pl.DataFrame, spot: pl.DataFrame, pairs: pl.DataFrame, start: datetime, end: datetime, params: CarryUniverseParams
) -> pl.DataFrame:
    """窗口 ``[start, end]`` 内每个月初的配对截面（长表，每月每个候选配对一行），列见 :data:`POOL_SCHEMA`。

    第一个月初不晚于 ``start``；每个月都只用自己的截断历史计算。``pool_rank`` 是当月合格配对按 ADV 降序的名次，
    名次 ≤ ``top_n`` 的才是当月套利池成员（见 :func:`pool_members`）。
    Args:
        perp: 永续面板（``symbol`` / ``timestamp`` / OHLC / ``quote_volume``）。
        spot: 现货面板（``spot_symbol`` / ``timestamp`` / OHLC / ``quote_volume``）。
        pairs: 静态候选配对（:func:`src.carry.spot_data.pair_candidates`）。
    """
    perp_syms = pairs["perp_symbol"].to_list()
    spot_syms = pairs["spot_symbol"].unique().to_list()
    ts = pl.col("timestamp")
    stamp = ts.cast(TS)  # 两个面板的时间戳统一成毫秒精度再对齐（调用方给微秒精度的表也不会在 join 时报类型不一致）
    history_perp = perp.filter(pl.col("symbol").is_in(perp_syms)).select(
        "symbol", stamp.alias("timestamp"), "open", "high", "low", "close", "quote_volume"
    ).sort(["symbol", "timestamp"])
    history_spot = spot.filter(pl.col("spot_symbol").is_in(spot_syms)).select(
        pl.col("spot_symbol").alias("symbol"), stamp.alias("timestamp"), "open", "high", "low", "close", "quote_volume"
    ).sort(["symbol", "timestamp"])
    universe = UniverseParams(adv_window_bars=params.adv_window_bars)
    marked_perp, marked_spot = add_symbol_history(history_perp, universe), add_symbol_history(history_spot, universe)
    # 有效 K 线的历史（带自己的累计数），供时间精确的缺线统计与价格比中位数使用
    valid_perp = history_perp.filter(_valid()).with_columns(pl.int_range(pl.len()).over("symbol").cast(pl.Int64).alias("n_bars_cum"))
    valid_spot = history_spot.filter(_valid()).with_columns(pl.int_range(pl.len()).over("symbol").cast(pl.Int64).alias("n_bars_cum"))
    bases = pairs.select(
        "perp_symbol", "spot_symbol", "multiplier",
        pl.col("perp_symbol").map_elements(perp_base, return_dtype=pl.String).alias("perp_base"),
        pl.col("spot_symbol").map_elements(spot_base, return_dtype=pl.String).alias("spot_base"),
    )
    window = params.missing_window_bars
    frames: list[pl.DataFrame] = []
    for stamp in month_starts(start, end):
        cutoff = stamp - HOUR
        low = stamp - timedelta(hours=window)
        perp_last = _last_rows(marked_perp, "symbol", cutoff).select(
            pl.col("symbol").alias("perp_symbol"), pl.col("n_bars_cum").cast(pl.Int64), pl.col("adv_usd").alias("adv_perp_usd")
        )
        spot_last = _last_rows(marked_spot, "symbol", cutoff).select(
            pl.col("symbol").alias("spot_symbol"), pl.col("adv_usd").alias("adv_spot_usd")
        )
        matched = (
            valid_perp.filter((ts >= low) & (ts <= cutoff)).select("symbol", "timestamp", pl.col("close").alias("perp_close"))
            .join(pairs.select("perp_symbol", "spot_symbol", "multiplier"), left_on="symbol", right_on="perp_symbol")
            .join(
                valid_spot.filter((ts >= low) & (ts <= cutoff)).select(
                    pl.col("symbol").alias("spot_symbol"), "timestamp", pl.col("close").alias("spot_close")
                ),
                on=["spot_symbol", "timestamp"],
            )
            .with_columns(ratio=pl.col("perp_close") / (pl.col("multiplier") * pl.col("spot_close")))
            .group_by("symbol")
            .agg(pl.col("ratio").median().alias("ratio_median"), pl.len().cast(pl.Int64).alias("n_matched"))
            .select(pl.col("symbol").alias("perp_symbol"), "ratio_median", "n_matched")
        )
        frame = (
            pl.DataFrame({"month_start": pl.Series([stamp], dtype=TS)})
            .join(bases, how="cross")
            .join(perp_last, on="perp_symbol", how="left")
            .join(spot_last, on="spot_symbol", how="left")
            .join(
                _bars_in_window(valid_perp, cutoff, window).rename({"symbol": "perp_symbol", "bars": "bars_in_window_perp"}),
                on="perp_symbol", how="left",
            )
            .join(
                _bars_in_window(valid_spot, cutoff, window).rename({"symbol": "spot_symbol", "bars": "bars_in_window_spot"}),
                on="spot_symbol", how="left",
            )
            .join(matched, on="perp_symbol", how="left")
            .with_columns(
                (1.0 - pl.col("bars_in_window_perp").fill_null(0) / window).alias("missing_ratio_perp"),
                (1.0 - pl.col("bars_in_window_spot").fill_null(0) / window).alias("missing_ratio_spot"),
                pl.min_horizontal("adv_perp_usd", "adv_spot_usd").alias("pair_adv_usd"),
            )
        )
        stable = pl.col("perp_base").is_in(sorted(params.stablecoin_bases)) | pl.col("spot_base").is_in(sorted(params.stablecoin_bases))
        frame = (
            frame.with_columns(
                pl.when(pl.col("n_bars_cum").fill_null(0) < params.min_list_bars).then(pl.lit("listed_lt_min_bars"))
                .when(stable).then(pl.lit("stablecoin"))
                .when((pl.col("missing_ratio_perp") > params.max_missing_ratio) | (pl.col("missing_ratio_spot") > params.max_missing_ratio))
                .then(pl.lit("missing"))
                .when(pl.col("adv_perp_usd") < params.min_perp_adv_usd).then(pl.lit("adv_perp"))
                .when(pl.col("adv_spot_usd") < params.min_spot_adv_usd).then(pl.lit("adv_spot"))
                .when(
                    pl.col("ratio_median").is_null() | (pl.col("ratio_median") < params.ratio_min)
                    | (pl.col("ratio_median") > params.ratio_max)
                )
                .then(pl.lit("price_ratio"))
                .otherwise(None)
                .alias("reason")
            )
            .with_columns(pl.col("reason").is_null().alias("eligible"))
        )
        ranked = frame.filter(pl.col("eligible")).select(
            "perp_symbol", pl.col("pair_adv_usd").rank(method="ordinal", descending=True).cast(pl.UInt32).alias("pool_rank")
        )
        frames.append(frame.join(ranked, on="perp_symbol", how="left").sort(["pool_rank", "perp_symbol"], nulls_last=True))
    out = pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=POOL_SCHEMA)
    return out.sort(["month_start", "pool_rank", "perp_symbol"], nulls_last=True)


def pool_members(universes: pl.DataFrame, top_n: int) -> dict[datetime, list[str]]:
    """``month_start -> 当月套利池的永续合约``（按 min(ADV) 降序，即开仓时的分配顺序）。"""
    out: dict[datetime, list[str]] = {}
    if universes.height == 0:
        return out
    members = universes.filter(pl.col("pool_rank") <= top_n)
    for (stamp,), part in members.group_by("month_start", maintain_order=True):
        out[stamp] = part.sort("pool_rank")["perp_symbol"].to_list()
    return dict(sorted(out.items()))
