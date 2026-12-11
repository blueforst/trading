"""【支柱 C · 币池】每月初严格因果刷新的 Top 20 成熟币池（docs/PHASE6_TRI_PILLAR_SPEC.md 3.1）。

可新开仓的币池按**自然月**刷新：每个自然月 1 日 00:00 UTC（``month_start``）只使用 ``timestamp <= month_start - 1h`` 的历史，
在永续面板里有 metrics 数据的合约里筛出满足全部条件者，按 30 日 ADV 降序取 Top 20：

1. **上市成熟度**：截至截断时刻的累计**有效** 1H K 线 ``>= 4,320`` 根（满 180 天，杜绝 ``MYX`` 类次新币）；有效 K 线 = 价格四项
   为正且成交额为正（与分支一同口径）；
2. **流动性**：30 日日均成交额 ``ADV >= 50,000,000`` USDT（裁判层 :func:`src.judge.universe.add_symbol_history` 的 ``adv_usd``：
   最近 720 行成交额之和 / 30，取截断时刻各合约的末行）；
3. **K 线质量**：30 日 1H K 线缺线率 ``<= 5%``：按时间精确统计 ``(month_start - 720h, month_start - 1h]`` 内的有效 K 线数，
   复用裁判层 :func:`src.judge.universe.bars_in_window`；
4. **Metrics 质量**：同一窗口内 1H metrics（``oi_contracts > 0``）缺线率 ``<= 10%``。

月初掉出币池的已持仓合约不被强平，只是当月不能再新开仓（由回测引擎处理，见 ``src/oi_rev/backtester.py``）。

防泄露约定
----------
* ADV 这类逐行量是后视的，在整段历史上算一次即可；每个月初的截面只取 ``<= month_start - 1h`` 的末行；
* 累计有效 K 线数与两项缺线统计都以截断时刻 ``month_start - 1h`` 为锚：已经停止交易一段时间的合约，停牌之后的小时全算缺线；
* 截面只评估永续面板里**有 metrics 数据**的合约——没有 metrics 的合约第 4 项缺线率必为 100%，本来就不可能入池。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
* 规格书 3.1 只列了上面四项条件，没有“剔除稳定币”这一条，本模块照字面实现、不另加过滤。实现前用真实面板核对过：
  样本外 36 个月初，上市满 180 天且 ADV >= 5,000 万的合约里没有任何稳定币永续排进 ADV 前 25，所以加不加这道过滤，
  每一期的 Top 20 币池完全相同（``tests/test_phase6_oi.py`` 在合成数据上锁定四项条件的因果判定）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from ..judge.universe import UniverseParams, add_symbol_history, bars_in_window

HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": TS,
    "symbol": pl.String,
    "pool_rank": pl.UInt32,  # 合格合约内按 ADV 降序的名次（名次 ≤ Top N 才是当月币池成员，开仓按名次顺序分配）；不合格的合约为 null
    "adv_usd": pl.Float64,
    "n_valid_bars_cum": pl.Int64,  # 截至截断时刻的累计有效 K 线数
    "bars_in_window_kline": pl.Int64,  # 720 小时窗口内的有效 K 线数
    "bars_in_window_metrics": pl.Int64,  # 同一窗口内 oi_contracts > 0 的 1H metrics 行数
    "missing_ratio_kline": pl.Float64,
    "missing_ratio_metrics": pl.Float64,
    "eligible": pl.Boolean,  # 满足全部四项条件
    "reason": pl.String,  # 不合格的原因（合格时为 null）
}
REASON_LISTING, REASON_KLINE, REASON_METRICS, REASON_ADV = "listed_lt_min_bars", "missing_kline", "missing_metrics", "adv"


# --------------------------------------------------------------------------------------
# 时间小工具（与另两个分支的月度币池同口径；分支隔离，不能从 src.cta / src.carry 导入）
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
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OiUniverseParams:
    min_list_bars: int = 4320
    adv_window_bars: int = 720
    min_adv_usd: float = 50_000_000.0
    top_n: int = 20
    missing_window_bars: int = 720
    max_kline_missing: float = 0.05
    max_metrics_missing: float = 0.10

    def __post_init__(self) -> None:
        if min(self.min_list_bars, self.adv_window_bars, self.missing_window_bars, self.top_n) < 1:
            raise ValueError("币池窗口与 top_n 必须为正整数")
        if self.min_adv_usd <= 0:
            raise ValueError("min_adv_usd 必须 > 0")
        if not 0.0 <= self.max_kline_missing <= 1.0 or not 0.0 <= self.max_metrics_missing <= 1.0:
            raise ValueError("缺线率上限必须在 [0, 1] 内")


# --------------------------------------------------------------------------------------
# 历史：有效行与累计数
# --------------------------------------------------------------------------------------
def is_valid_kline() -> pl.Expr:
    """有效 1H K 线：价格四项均为正且成交额为正（缺失按无效处理；与另两个分支同口径）。"""
    return (
        (pl.col("open") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0) & (pl.col("close") > 0) & (pl.col("quote_volume") > 0)
    ).fill_null(False)


def is_valid_metrics() -> pl.Expr:
    """有效 1H metrics 行：币本位持仓量为正。"""
    return (pl.col("oi_contracts") > 0).fill_null(False)


def cumulative_history(frame: pl.DataFrame, valid: pl.Expr) -> pl.DataFrame:
    """``valid`` 的行（``symbol`` / ``timestamp``，毫秒 UTC），按 ``(symbol, timestamp)`` 升序，带各自的累计行数 ``n_bars_cum``。

    列名沿用裁判层 :func:`src.judge.universe.bars_in_window` 的约定（它按 ``n_bars_cum`` 做时间精确的窗口计数）。
    """
    return (
        frame.filter(valid.fill_null(False))
        .select("symbol", pl.col("timestamp").cast(TS).alias("timestamp"))
        .sort(["symbol", "timestamp"])
        .with_columns((pl.int_range(pl.len()) + 1).over("symbol").cast(pl.Int64).alias("n_bars_cum"))
    )


def last_rows(history: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """``timestamp <= cutoff`` 的各合约末行（已按 ``(symbol, timestamp)`` 排序的表）。"""
    ts = pl.col("timestamp")
    return history.filter(ts <= cutoff).filter(ts == ts.max().over("symbol"))


def window_counts(history: pl.DataFrame, rows: pl.DataFrame, cutoff: datetime, window: int) -> pl.Series:
    """各合约在 ``(cutoff - window 小时, cutoff]`` 内的行数。``rows`` 是各合约截至 ``cutoff`` 的末行（带 ``n_bars_cum``）。"""
    return bars_in_window(history, rows.with_columns(pl.lit(cutoff, dtype=TS).alias("timestamp")), window)


class SymbolHistory:
    """永续面板的逐合约后视量（整段历史算一次，供各个月初截面反复读取）：全历史 ``adv_usd`` 与累计有效 K 线数。"""

    def __init__(self, panel: pl.DataFrame, *, adv_window_bars: int) -> None:
        stamp = pl.col("timestamp").cast(TS)
        self.marked = add_symbol_history(
            panel.select("symbol", stamp.alias("timestamp"), "close", "quote_volume").sort(["symbol", "timestamp"]),
            UniverseParams(adv_window_bars=adv_window_bars),
        )
        self.valid = cumulative_history(panel, is_valid_kline())

    def at(self, cutoff: datetime) -> pl.DataFrame:
        """截至 ``cutoff`` 各合约的 ``(symbol, adv_usd, n_valid_bars_cum)``：ADV 取全历史末行，累计有效 K 线数取有效历史末行。

        币池与 metrics 下载清单的候选发现共用这一个函数，保证“每月初 ADV 前 30 且上市满 180 天”是当月币池的严格超集。
        """
        return (
            last_rows(self.marked, cutoff).select("symbol", "adv_usd")
            .join(last_rows(self.valid, cutoff).select("symbol", pl.col("n_bars_cum").alias("n_valid_bars_cum")), on="symbol", how="left")
            .with_columns(pl.col("n_valid_bars_cum").fill_null(0).cast(pl.Int64))
        )


# --------------------------------------------------------------------------------------
# 月度截面
# --------------------------------------------------------------------------------------
def monthly_universes(
    perp: pl.DataFrame, metrics: pl.DataFrame, start: datetime, end: datetime, params: OiUniverseParams
) -> pl.DataFrame:
    """窗口 ``[start, end]`` 内每个月初的币池截面（长表，每月每个候选合约一行），列见 :data:`POOL_SCHEMA`。

    第一个月初不晚于 ``start``；每个月都只用自己的截断历史计算。``pool_rank`` 是当月合格合约按 ADV 降序的名次，
    名次 ≤ ``top_n`` 的才是当月币池成员（见 :func:`pool_members`）。
    Args:
        perp: 永续 1H 面板（``symbol`` / ``timestamp`` / OHLC / ``quote_volume``）。
        metrics: metrics 1H 面板（``symbol`` / ``timestamp`` / ``oi_contracts``），只评估其中出现过的合约。
    """
    stamps = month_starts(start, end)
    symbols = sorted(set(metrics["symbol"].to_list()) & set(perp["symbol"].to_list()))
    if not stamps or not symbols:
        return pl.DataFrame(schema=POOL_SCHEMA)
    window = params.missing_window_bars
    perp = perp.filter(pl.col("symbol").is_in(symbols))
    history = SymbolHistory(perp, adv_window_bars=params.adv_window_bars)
    kline_valid, metric_valid = history.valid, cumulative_history(metrics.filter(pl.col("symbol").is_in(symbols)), is_valid_metrics())
    frames: list[pl.DataFrame] = []
    for stamp in stamps:
        cutoff = stamp - HOUR
        listing = history.at(cutoff)
        kline_rows = last_rows(kline_valid, cutoff).select("symbol", "n_bars_cum")
        metric_rows = last_rows(metric_valid, cutoff).select("symbol", "n_bars_cum")
        frame = (
            pl.DataFrame({"month_start": pl.Series([stamp], dtype=TS)})
            .join(pl.DataFrame({"symbol": symbols}), how="cross")
            .join(listing, on="symbol", how="left")
            .join(
                pl.concat([kline_rows.select("symbol"), window_counts(kline_valid, kline_rows, cutoff, window).to_frame("bars")], how="horizontal")
                .rename({"bars": "bars_in_window_kline"}),
                on="symbol", how="left",
            )
            .join(
                pl.concat([metric_rows.select("symbol"), window_counts(metric_valid, metric_rows, cutoff, window).to_frame("bars")], how="horizontal")
                .rename({"bars": "bars_in_window_metrics"}),
                on="symbol", how="left",
            )
            .with_columns(
                pl.col("adv_usd").fill_null(0.0),
                (1.0 - pl.col("bars_in_window_kline").fill_null(0) / window).alias("missing_ratio_kline"),
                (1.0 - pl.col("bars_in_window_metrics").fill_null(0) / window).alias("missing_ratio_metrics"),
            )
        )
        frame = (
            frame.with_columns(
                pl.when(pl.col("n_valid_bars_cum") < params.min_list_bars).then(pl.lit(REASON_LISTING))
                .when(pl.col("missing_ratio_kline") > params.max_kline_missing).then(pl.lit(REASON_KLINE))
                .when(pl.col("missing_ratio_metrics") > params.max_metrics_missing).then(pl.lit(REASON_METRICS))
                .when(pl.col("adv_usd") < params.min_adv_usd).then(pl.lit(REASON_ADV))
                .otherwise(None)
                .alias("reason")
            )
            .with_columns(pl.col("reason").is_null().alias("eligible"))
        )
        ranked = frame.filter(pl.col("eligible")).sort(["adv_usd", "symbol"], descending=[True, False]).select(
            "symbol", pl.col("adv_usd").rank(method="ordinal", descending=True).cast(pl.UInt32).alias("pool_rank")
        )
        frames.append(frame.join(ranked, on="symbol", how="left").sort(["pool_rank", "symbol"], nulls_last=True))
    return pl.concat(frames, how="vertical").select(list(POOL_SCHEMA))


def pool_members(universes: pl.DataFrame, top_n: int) -> dict[datetime, list[str]]:
    """``month_start -> 当月币池成员``（按 ADV 降序，即开仓时的分配顺序）。"""
    out: dict[datetime, list[str]] = {}
    if universes.height == 0:
        return out
    members = universes.filter(pl.col("pool_rank") <= top_n).sort(["month_start", "pool_rank"])
    for (stamp,), part in members.group_by("month_start", maintain_order=True):
        out[stamp] = part["symbol"].to_list()
    return dict(sorted(out.items()))


__all__ = [
    "HOUR", "POOL_SCHEMA", "REASON_ADV", "REASON_KLINE", "REASON_LISTING", "REASON_METRICS", "TS", "OiUniverseParams", "SymbolHistory",
    "cumulative_history", "is_valid_kline", "is_valid_metrics", "last_rows", "month_floor", "month_starts", "monthly_universes",
    "next_month", "pool_members", "window_counts",
]
