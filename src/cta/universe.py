"""【实验层 · 阶段四】月度动态 Top 10 主流币池（docs/PHASE4_CTA_SPEC.md 第 1 节）。

可新开仓的主流币池按**自然月**刷新：每个自然月 1 日 00:00 UTC（``month_start``）只使用
``timestamp <= month_start - 1h`` 的 1H 历史面板，各条件的口径复用锁定的裁判层
:func:`src.judge.universe.add_symbol_history` 与 :func:`src.judge.universe.add_universe_mask`：

1. 累计上市 K 线数 ``n_bars_cum >= min_list_bars``（默认 720 = 30 天）；
2. 剔除稳定币（``DEFAULT_STABLECOIN_BASES``）；
3. 过去 ``missing_window_bars``（168）小时缺失率 ``<= max_missing_ratio``（5%），且末根 K 线 ``close > 0``、``quote_volume > 0``；
4. 过去 ``adv_window_bars``（720）根 1H 的滚动日均成交额 ``adv_usd >= min_adv_usd``（阶段四：1 亿 USDT）；
5. 在**满足以上条件的合约**里按 ``adv_usd`` 降序取前 ``top_n``（阶段四：10）个，不足时按实际数量取用。

第 5 步与裁判层掩码 ``tradable`` 的差别
--------------------------------------
裁判层 ``add_universe_mask`` 是“先对截面内**全部**合约按 ADV 排名，再取 ``adv_rank <= top_n``”：某个高成交额但被
前四项剔除的合约（例如上市不满 30 天的新合约）会占掉一个名次，使币池不足 ``top_n`` 个。规格书 1.1 的明文是
“若当月满足条件的合约不足 10 个，按实际数量取用”，所以本模块在满足条件的合约里排名（``pool_rank``）。
两种口径只在“被剔除的合约 ADV 排进前 top_n”时不同：快照里同时保留裁判层的 ``tradable`` 与 ``adv_rank`` 以便对照，
汇总报告另报两者不一致的月份。

防泄露约定
----------
* 每个月的币池都先按 ``timestamp <= month_start - 1h`` 截断历史，再在其上计算全部中间量；
* 截面行是“各合约在截断历史里的末根 K 线”，但 ``timestamp`` 统一钉在 ``month_start`` 上：这样裁判层的缺线统计
  ``bars_in_window`` 以 ``month_start`` 为锚（已经停止交易一段时间的合约缺失率必然超标），ADV 排名也在同一个截面内进行。

月初掉出币池的已持仓合约不被强平，只是当月不能再新开仓（由回测引擎处理，见 ``src/cta/backtester.py``）。
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from ..judge.universe import UniverseParams, add_symbol_history, add_universe_mask

HISTORY_COLUMNS: tuple[str, ...] = ("symbol", "timestamp", "close", "quote_volume")
POOL_SCHEMA: dict[str, pl.DataType] = {
    "month_start": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "adv_usd": pl.Float64,
    "pool_rank": pl.UInt32,  # 满足条件的合约内按 ADV 降序的名次（即开仓时的分配顺序）
    "adv_rank": pl.UInt32,  # 裁判层口径：截面内全部合约按 ADV 降序的名次（对照用）
    "in_judge_mask": pl.Boolean,  # 裁判层 ``tradable``（先排名后筛选）是否也把它选进前 top_n
    "n_bars_cum": pl.UInt32,
    "bars_in_window": pl.Int64,
    "missing_ratio": pl.Float64,
    "last_bar_ts": pl.Datetime("ms", "UTC"),
}
SNAPSHOT_SCHEMA: dict[str, pl.DataType] = {
    **POOL_SCHEMA,
    "is_stablecoin": pl.Boolean,
    "price_valid": pl.Boolean,
    "eligible": pl.Boolean,  # 满足第 1–4 项条件
    "tradable": pl.Boolean,  # 裁判层掩码（对照用）
}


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


def _cast(schema: dict[str, pl.DataType]) -> list[pl.Expr]:
    """按给定 Schema 选列并统一类型（裁判层各中间量的整数位宽随输入变化）。"""
    return [pl.col(name).cast(dtype) for name, dtype in schema.items()]


def _pool_at(history: pl.DataFrame, month_start: datetime, params: UniverseParams) -> pl.DataFrame:
    """在已按 ``(symbol, timestamp)`` 排序、且已截断到 ``month_start - 1h`` 的历史上计算月初截面（每个合约一行）。"""
    ts_type = history.schema["timestamp"]
    marked = add_symbol_history(history, params)
    # 各合约的末根 K 线；timestamp 钉在 month_start 上，真实末根时刻另存为 last_bar_ts
    grid = marked.filter(pl.col("timestamp") == pl.col("timestamp").max().over("symbol")).with_columns(
        pl.col("timestamp").alias("last_bar_ts"),
        pl.lit(month_start, dtype=ts_type).alias("timestamp"),
    )
    snapshot = add_universe_mask(grid, marked, params).with_columns(pl.col("timestamp").alias("month_start"))
    eligible = (
        (pl.col("n_bars_cum") >= params.min_list_bars)
        & ~pl.col("is_stablecoin")
        & (pl.col("missing_ratio") <= params.max_missing_ratio)
        & pl.col("price_valid")
        & (pl.col("adv_usd") >= params.min_adv_usd)
    ).fill_null(False)
    # 规格书 1.1 第 5 步：在满足条件的合约里按 ADV 降序取前 top_n
    ranked = (
        snapshot.filter(eligible)
        .select("symbol", pl.col("adv_usd").rank(method="ordinal", descending=True).cast(pl.UInt32).alias("pool_rank"))
    )
    return (
        snapshot.join(ranked, on="symbol", how="left")
        .with_columns(eligible.alias("eligible"))
        .with_columns(in_judge_mask=pl.col("tradable").fill_null(False))
        .sort("symbol")
    )


def monthly_pool(panel: pl.DataFrame, month_start: datetime, params: UniverseParams) -> pl.DataFrame:
    """某个月初 ``month_start`` 的币池截面（每个合约一行）：币池成员在前，按 ``pool_rank`` 升序。

    只读取 ``timestamp <= month_start - 1h`` 的行。``pool_rank`` 非空即币池成员；其余列是裁判层的中间量与对照标记，
    便于核对某个合约为什么没进池（上市不足、稳定币、缺线、成交额不够或排名靠后）。
    """
    cutoff = month_start - timedelta(hours=1)
    history = panel.select(HISTORY_COLUMNS).filter(pl.col("timestamp") <= cutoff).sort(["symbol", "timestamp"])
    snapshot = _pool_at(history, month_start, params)
    return snapshot.select(_cast(SNAPSHOT_SCHEMA)).sort("pool_rank", nulls_last=True)


def monthly_pools(panel: pl.DataFrame, start: datetime, end: datetime, params: UniverseParams) -> pl.DataFrame:
    """窗口 ``[start, end]`` 内每个月初的币池成员（长表：月初、合约、ADV、名次）。

    第一个月初不晚于 ``start``（``start`` 不是月初时取它之前最近的那个）；每个月都只用自己的截断历史计算。
    """
    history = panel.select(HISTORY_COLUMNS).sort(["symbol", "timestamp"])
    frames = [
        _pool_at(history.filter(pl.col("timestamp") <= stamp - timedelta(hours=1)), stamp, params)
        .filter(pl.col("pool_rank") <= params.top_n)
        .select(_cast(POOL_SCHEMA))
        for stamp in month_starts(start, end)
    ]
    if not frames:
        return pl.DataFrame(schema=POOL_SCHEMA)
    return pl.concat(frames, how="vertical").sort(["month_start", "pool_rank"])


def pool_members(pools: pl.DataFrame) -> dict[datetime, list[str]]:
    """``month_start -> 当月币池成员``（按 ADV 降序，即开仓时的分配顺序）。"""
    out: dict[datetime, list[str]] = {}
    if pools.height == 0:
        return out
    for (stamp,), part in pools.sort(["month_start", "pool_rank"]).group_by("month_start", maintain_order=True):
        out[stamp] = part["symbol"].to_list()
    return out
