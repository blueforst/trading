"""【锁定裁判层】动态可交易币池（docs/PHASE1_SPEC.md 3.2）。

在每个调仓截面 t，仅使用 ``<= t`` 的历史数据生成布尔掩码 ``tradable``：

1. **上市时长**：截至 t 累计 K 线数 ``n_bars_cum >= min_list_bars``（默认 720 = 30 天）；
2. **稳定币剔除**：基础资产属于稳定币 / 法币列表；
3. **缺线过滤**：过去 ``missing_window_bars``（168）个小时内缺失 K 线比例 ``<= max_missing_ratio``（5%），
   且 t 时刻价格与成交额有效（``close > 0`` 且 ``quote_volume > 0``）；
4. **流动性排名**：``adv = 过去 adv_window_bars（720）根 K 线成交额之和 / (adv_window_bars / 24)``，
   保留 ``adv >= min_adv_usd`` 且在该截面全部合约中按 ``adv`` 降序排名前 ``top_n`` 者。

防泄露约定
----------
* 逐合约的量（累计 K 线数、成交额、波动率）只做“向后看”的滚动计算，行 t 只依赖同一合约 ``<= t`` 的行；
* 截面排名只使用同一 ``timestamp`` 内的 ``adv``；
* 面板不补缺线行，所以“过去 168 小时的 K 线数”按时间精确计算（``(t - 168h, t]`` 内的实际行数），
  而不是“最近 168 行”。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import polars as pl

DEFAULT_STABLECOIN_BASES: tuple[str, ...] = (
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "USDT", "UST", "USTC",
    "SUSD", "GUSD", "USDD", "FRAX", "LUSD", "USDY", "EURC", "GBP", "AEUR", "USD1",
)


@dataclass(frozen=True)
class UniverseParams:
    min_list_bars: int = 720
    adv_window_bars: int = 720
    min_adv_usd: float = 20_000_000.0
    top_n: int = 60
    missing_window_bars: int = 168
    max_missing_ratio: float = 0.05
    stablecoin_bases: frozenset[str] = frozenset(DEFAULT_STABLECOIN_BASES)

    def __post_init__(self) -> None:
        if min(self.min_list_bars, self.adv_window_bars, self.missing_window_bars, self.top_n) < 1:
            raise ValueError("币池窗口与 top_n 必须为正整数")
        if not 0.0 <= self.max_missing_ratio <= 1.0:
            raise ValueError("max_missing_ratio 必须在 [0, 1] 内")


def add_symbol_history(panel: pl.DataFrame, params: UniverseParams) -> pl.DataFrame:
    """逐合约后视的币池中间量。

    要求 ``panel`` 已按 ``(symbol, timestamp)`` 排序（同一合约内按时间升序）。新增列：
    ``n_bars_cum``（截至 t 的累计 K 线数）、``adv_usd``（30 天滚动日均成交额）、``base``、
    ``is_stablecoin``、``price_valid``（t 时刻价格与成交额有效）。
    """
    sym = pl.col("symbol")
    return panel.with_columns(
        (pl.int_range(pl.len()).over(sym) + 1).alias("n_bars_cum"),
        (
            pl.col("quote_volume").fill_null(0.0).rolling_sum(params.adv_window_bars, min_samples=1).over(sym)
            / (params.adv_window_bars / 24.0)
        ).alias("adv_usd"),
        sym.str.split("/").list.first().alias("base"),
    ).with_columns(
        is_stablecoin=pl.col("base").is_in(sorted(params.stablecoin_bases)),
        price_valid=((pl.col("close") > 0) & (pl.col("quote_volume") > 0)).fill_null(False),
    )


def bars_in_window(history: pl.DataFrame, rows: pl.DataFrame, window_bars: int) -> pl.Series:
    """``rows`` 中每行所在合约在 ``(t - window_bars 小时, t]`` 内的实际 K 线数。

    等于“截至 t 的累计 K 线数”减去“截至 t - window 的累计 K 线数”（后者取最后一个 ``<= t - window`` 的行）。
    """
    right = history.select("symbol", "timestamp", pl.col("n_bars_cum").alias("cum_before"))
    left = rows.select(
        "symbol",
        (pl.col("timestamp") - pl.duration(hours=window_bars)).alias("ts_lookup"),
        pl.int_range(pl.len()).alias("_row"),
    )
    with warnings.catch_warnings():  # 两侧均已显式排序；Polars 无法校验分组内的有序性而告警
        warnings.simplefilter("ignore", UserWarning)
        looked = (
            left.sort("ts_lookup")
            .join_asof(
                right.sort("timestamp"), left_on="ts_lookup", right_on="timestamp", by="symbol", strategy="backward"
            )
            .sort("_row")
        )
    return (rows["n_bars_cum"] - looked["cum_before"].fill_null(0)).cast(pl.Int64)


def add_universe_mask(grid: pl.DataFrame, history: pl.DataFrame, params: UniverseParams) -> pl.DataFrame:
    """在调仓截面行上计算币池掩码。

    Args:
        grid: 调仓截面的行（``history`` 的子集，且带有 ``add_symbol_history`` 产出的列）。
        history: 完整的逐合约历史（带 ``n_bars_cum``），用于时间精确的缺线统计。

    Returns:
        ``grid`` 加上 ``bars_in_window``、``missing_ratio``、``adv_rank``、``tradable``。
    """
    out = pl.concat([grid, bars_in_window(history, grid, params.missing_window_bars).to_frame("bars_in_window")], how="horizontal")
    out = out.with_columns(
        missing_ratio=1.0 - pl.col("bars_in_window") / params.missing_window_bars,
        adv_rank=pl.col("adv_usd").rank(method="ordinal", descending=True).over("timestamp"),
    )
    return out.with_columns(
        tradable=(
            (pl.col("n_bars_cum") >= params.min_list_bars)
            & ~pl.col("is_stablecoin")
            & (pl.col("missing_ratio") <= params.max_missing_ratio)
            & pl.col("price_valid")
            & (pl.col("adv_usd") >= params.min_adv_usd)
            & (pl.col("adv_rank") <= params.top_n)
        )
        .fill_null(False)
        .alias("tradable")
    )
