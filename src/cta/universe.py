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

阶段八可选条件（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1；默认关闭，关闭时币池与阶段四 ~ 七逐元素相同）
--------------------------------------------------------------------------------------------
``universe.require_spot_match: true`` 时，币池多一道第 6 项条件：**当月有已验证匹配的现货**。每个永续 ``BASE/USDT:USDT`` 的候选现货是
同名 ``BASE/USDT``，没有时再去掉 ``1000`` / ``1000000`` 前缀（乘数 1000 / 10^6）；每个月初只用 ``month_start - 1h`` 之前 30 天
（720 小时）两边的有效 1H K 线，逐小时算 ``P_perp / (M × P_spot)`` 的中位数，落在 ``[spot_ratio_min, spot_ratio_max]``（0.85 ~ 1.15）
才算匹配（与支柱 B 的期现配对校验同一思路，杜绝同名异币错配；分支隔离，这里自己实现一遍）。这道条件加在排名**之前**：
Top N 是“可匹配现货的成熟合约”里按 ADV 降序的前 N 名，不足时按实际数量取用。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..judge.universe import UniverseParams, add_symbol_history, add_universe_mask
from .signals import is_valid_bar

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
# ---- 阶段八：永续—现货匹配（默认关闭；分支隔离，不能从 src.carry 导入，这里独立实现一套）----
SPOT_QUOTE = "USDT"
SPOT_PARTITION_FILE = "data.parquet"  # 现货面板按月分区：<spot_panel_dir>/YYYY/MM/data.parquet
SPOT_COLUMNS: tuple[str, ...] = (
    "spot_symbol", "timestamp", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume",
)
PREFIX_MULTIPLIERS: tuple[tuple[str, int], ...] = (("1000000", 1_000_000), ("1000", 1_000))  # 永续基础资产前缀 → 乘数（长的在前）
PAIR_SCHEMA: dict[str, pl.DataType] = {"symbol": pl.String, "spot_symbol": pl.String, "multiplier": pl.Int64}
SPOT_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "month_start": pl.Datetime("ms", "UTC"),
    **PAIR_SCHEMA,
    "ratio_median": pl.Float64,  # 当月初之前 30 天逐小时价格比 P_perp / (M × P_spot) 的中位数
    "n_matched": pl.Int64,  # 参与价格比统计的匹配小时数
    "matched": pl.Boolean,  # 价格比中位数落在 [ratio_min, ratio_max]（没有匹配小时为 false）
}


@dataclass(frozen=True)
class SpotMatchParams:
    """阶段八的永续—现货匹配口径（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1）。``require`` = 币池只收当月有已验证现货的合约。"""

    require: bool = False
    ratio_min: float = 0.85
    ratio_max: float = 1.15
    window_bars: int = 720  # 当月初之前 30 天 = 720 根 1H K 线

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio_min < self.ratio_max:
            raise ValueError("需要 0 < spot_ratio_min < spot_ratio_max")
        if self.window_bars < 1:
            raise ValueError("spot_ratio_window_bars 必须 >= 1")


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


def _pool_at(
    history: pl.DataFrame, month_start: datetime, params: UniverseParams, allowed: list[str] | None = None
) -> pl.DataFrame:
    """在已按 ``(symbol, timestamp)`` 排序、且已截断到 ``month_start - 1h`` 的历史上计算月初截面（每个合约一行）。

    ``allowed``（阶段八，默认 ``None``）给出当月有已验证现货匹配的合约；给出时它们之外的一律不合格（加在排名之前）。
    """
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
    if allowed is not None:  # 阶段八：只收当月有已验证现货匹配的合约（默认 None 时条件与阶段四 ~ 七相同）
        eligible = eligible & pl.col("symbol").is_in(allowed)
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


def monthly_pools(
    panel: pl.DataFrame, start: datetime, end: datetime, params: UniverseParams, *, allowed: dict[datetime, list[str]] | None = None
) -> pl.DataFrame:
    """窗口 ``[start, end]`` 内每个月初的币池成员（长表：月初、合约、ADV、名次）。

    第一个月初不晚于 ``start``（``start`` 不是月初时取它之前最近的那个）；每个月都只用自己的截断历史计算。
    ``allowed``（阶段八，默认 ``None``）是 :func:`allowed_by_month` 的输出：各月有已验证现货匹配的合约。
    """
    history = panel.select(HISTORY_COLUMNS).sort(["symbol", "timestamp"])
    stamps = month_starts(start, end)
    frames = [
        _pool_at(history.filter(pl.col("timestamp") <= stamp - timedelta(hours=1)), stamp, params, None if allowed is None else allowed.get(stamp, []))
        .filter(pl.col("pool_rank") <= params.top_n)
        .select(_cast(POOL_SCHEMA))
        for stamp in stamps
    ]
    if not frames:
        return pl.DataFrame(schema=POOL_SCHEMA)
    return pl.concat(frames, how="vertical").sort(["month_start", "pool_rank"])


# --------------------------------------------------------------------------------------
# 阶段八：永续—现货匹配（默认关闭）
# --------------------------------------------------------------------------------------
def perp_base(perp_symbol: str) -> str:
    """永续 ``BTC/USDT:USDT`` 的基础资产 ``BTC``。"""
    return perp_symbol.split("/")[0]


def candidate_spot_symbols(perp_symbol: str) -> list[str]:
    """某个永续的候选现货（统一符号，同名优先）：``BASE/USDT``，必要时追加去前缀的 ``RAW_BASE/USDT``。"""
    base = perp_base(perp_symbol)
    out = [f"{base}/{SPOT_QUOTE}"]
    for prefix, _ in PREFIX_MULTIPLIERS:
        if base.startswith(prefix) and len(base) > len(prefix):
            out.append(f"{base[len(prefix):]}/{SPOT_QUOTE}")
    return out


def spot_multiplier(perp_symbol: str, spot_symbol: str) -> int | None:
    """永续对现货的乘数 ``M``（1 张永续 = ``M`` 个现货计价币）：同名 1、``1000*`` 1000、``1000000*`` 10^6；对不上返回 None。"""
    base, raw = perp_base(perp_symbol), spot_symbol.split("/")[0]
    if raw == base:
        return 1
    for prefix, multiplier in PREFIX_MULTIPLIERS:
        if base == prefix + raw:
            return multiplier
    return None


def pair_candidates(perp_symbols: list[str], spot_symbols: list[str]) -> pl.DataFrame:
    """静态候选配对 ``(symbol, spot_symbol, multiplier)``：两边都存在才保留，同名优先于去前缀。"""
    available = set(spot_symbols)
    rows = []
    for perp in sorted(set(perp_symbols)):
        spot = next((name for name in candidate_spot_symbols(perp) if name in available), None)
        if spot is not None:
            rows.append((perp, spot, spot_multiplier(perp, spot)))
    return pl.DataFrame(rows, schema=PAIR_SCHEMA, orient="row").sort("symbol")


def read_spot_panel(
    spot_panel_dir: str | Path, *, start: datetime | None = None, end: datetime | None = None, symbols: list[str] | None = None
) -> pl.DataFrame:
    """读取按月分区的现货面板 ``<spot_panel_dir>/YYYY/MM/data.parquet``（轻量 Polars：惰性扫描，按时间与现货对裁剪）。

    列见 :data:`SPOT_COLUMNS`；时间戳统一成毫秒精度 UTC，``(spot_symbol, timestamp)`` 去重（保留最后一条），
    按 ``(timestamp, spot_symbol)`` 升序。分支隔离：分支一只读现货面板，不从 ``src/carry`` 导入。
    """
    root = Path(spot_panel_dir).resolve()
    files = sorted(path.as_posix() for path in root.glob(f"*/*/{SPOT_PARTITION_FILE}"))
    if not files:
        raise FileNotFoundError(f"未找到现货面板分区：{root.as_posix()}/*/*/{SPOT_PARTITION_FILE}（请先执行 scripts/build_spot.py）")
    scan = pl.scan_parquet(files, hive_partitioning=False)
    if start is not None:
        scan = scan.filter(pl.col("timestamp") >= start)
    if end is not None:
        scan = scan.filter(pl.col("timestamp") <= end)
    if symbols is not None:
        scan = scan.filter(pl.col("spot_symbol").is_in(sorted(set(symbols))))
    return (
        scan.select(
            pl.col("timestamp").cast(pl.Datetime("ms", "UTC")), pl.col("spot_symbol").cast(pl.String),
            *[pl.col(name).cast(pl.Float64) for name in SPOT_COLUMNS if name not in ("spot_symbol", "timestamp")],
        )
        .collect()
        .unique(subset=["spot_symbol", "timestamp"], keep="last", maintain_order=True)
        .sort(["timestamp", "spot_symbol"])
    )


def monthly_spot_matches(
    panel: pl.DataFrame, spot: pl.DataFrame, start: datetime, end: datetime, params: SpotMatchParams = SpotMatchParams()
) -> pl.DataFrame:
    """逐月的永续—现货匹配表（长表，每月每个静态候选配对一行），列见 :data:`SPOT_MATCH_SCHEMA`。

    每个月初 ``month_start`` 只用 ``(month_start - window_bars 小时, month_start - 1h]`` 内两边都有效的 1H K 线，逐小时算
    ``P_perp / (M × P_spot)``，取中位数；中位数落在 ``[ratio_min, ratio_max]`` 才算 ``matched``（一个匹配小时都没有的不算）。
    """
    stamps = month_starts(start, end)
    if not stamps:
        return pl.DataFrame(schema=SPOT_MATCH_SCHEMA)
    pairs = pair_candidates(panel["symbol"].unique().to_list(), spot["spot_symbol"].unique().to_list())
    if pairs.height == 0:
        return pl.DataFrame(schema=SPOT_MATCH_SCHEMA)
    perp = (
        panel.filter(is_valid_bar()).select("symbol", "timestamp", pl.col("close").alias("perp_close"))
        .unique(subset=["symbol", "timestamp"], keep="last", maintain_order=True)
        .join(pairs.select("symbol", "spot_symbol", "multiplier"), on="symbol", how="inner")
    )
    spot_close = (
        spot.filter(is_valid_bar()).select("timestamp", "spot_symbol", pl.col("close").alias("spot_close"))
        .unique(subset=["spot_symbol", "timestamp"], keep="last", maintain_order=True)
    )
    ratios = perp.join(spot_close, on=["spot_symbol", "timestamp"], how="inner").with_columns(
        (pl.col("perp_close") / (pl.col("multiplier") * pl.col("spot_close"))).alias("ratio")
    )
    frames: list[pl.DataFrame] = []
    for stamp in stamps:
        window = (pl.col("timestamp") >= stamp - timedelta(hours=params.window_bars)) & (pl.col("timestamp") <= stamp - timedelta(hours=1))
        medians = (
            ratios.filter(window).group_by("symbol")
            .agg(pl.col("ratio").median().alias("ratio_median"), pl.len().cast(pl.Int64).alias("n_matched"))
        )
        frames.append(
            pl.DataFrame({"month_start": pl.Series([stamp], dtype=pl.Datetime("ms", "UTC"))}).join(pairs, how="cross")
            .join(medians, on="symbol", how="left")
            .with_columns(
                ((pl.col("ratio_median") >= params.ratio_min) & (pl.col("ratio_median") <= params.ratio_max)).fill_null(False).alias("matched")
            )
        )
    return pl.concat(frames, how="vertical").sort(["month_start", "symbol"]).select(_cast(SPOT_MATCH_SCHEMA))


def allowed_by_month(matches: pl.DataFrame) -> dict[datetime, list[str]]:
    """匹配表 → ``month_start -> 当月有已验证现货匹配的合约``（按合约名升序）。"""
    out: dict[datetime, list[str]] = {}
    if matches.height == 0:
        return out
    for (stamp,), part in matches.filter(pl.col("matched")).sort(["month_start", "symbol"]).group_by("month_start", maintain_order=True):
        out[stamp] = part["symbol"].to_list()
    return out


# --------------------------------------------------------------------------------------
# 阶段八：合成现货面板（冒烟与单元测试；分支隔离，不能从 src.carry 导入）
# --------------------------------------------------------------------------------------
def make_synthetic_spot(perp: pl.DataFrame, *, seed: int = 7, basis_sigma: float = 0.0005) -> pl.DataFrame:
    """由合成永续面板生成一一对应的合成现货面板（列与真实现货面板一致，只含 :data:`SPOT_COLUMNS` 用到的列）。

    每个永续 ``BASE/USDT:USDT`` 对应现货 ``BASE/USDT``：价格 = 永续价格 / (1 + 基差)，基差是标准差 ``basis_sigma`` 的 AR(1)；
    现货成交额 = 永续成交额 × 对数正态扰动；现货主动买入占比与永续的占比各自独立随机（约一半的信号柱现货同向）。
    """
    rng = np.random.default_rng(seed)
    start = perp["timestamp"].min()
    n_hours = int((perp["timestamp"].max() - start) / timedelta(hours=1)) + 1
    basis = np.empty(n_hours)
    shock = rng.normal(0.0, basis_sigma, size=n_hours)
    basis[0] = shock[0] / np.sqrt(0.19)  # AR(1) 系数 0.9 的平稳分布
    for h in range(1, n_hours):
        basis[h] = 0.9 * basis[h - 1] + shock[h]
    frames: list[pl.DataFrame] = []
    for (symbol,), part in perp.sort("timestamp").group_by("symbol", maintain_order=True):
        hour = ((part["timestamp"] - start).dt.total_hours()).to_numpy().astype(np.int64)
        quote = part["quote_volume"].to_numpy() * np.exp(rng.normal(0.0, 0.5, size=part.height))
        share = np.clip(rng.normal(0.5, 0.1, size=part.height), 0.05, 0.95)
        frames.append(
            pl.DataFrame({
                "timestamp": part["timestamp"],
                "spot_symbol": pl.Series([f"{perp_base(symbol)}/{SPOT_QUOTE}"] * part.height, dtype=pl.String),
                **{name: (part[name] / (1.0 + basis[hour])).alias(name) for name in ("open", "high", "low", "close")},
                "quote_volume": pl.Series(quote, dtype=pl.Float64),
                "taker_buy_quote_volume": pl.Series(quote * share, dtype=pl.Float64),
            })
        )
    return pl.concat(frames, how="vertical").sort(["timestamp", "spot_symbol"])


def pool_members(pools: pl.DataFrame) -> dict[datetime, list[str]]:
    """``month_start -> 当月币池成员``（按 ADV 降序，即开仓时的分配顺序）。"""
    out: dict[datetime, list[str]] = {}
    if pools.height == 0:
        return out
    for (stamp,), part in pools.sort(["month_start", "pool_rank"]).group_by("month_start", maintain_order=True):
        out[stamp] = part["symbol"].to_list()
    return out
