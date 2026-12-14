"""【联合统一账户层 · 阶段十二-B】``data_ext/`` → 回测面板的只读适配器（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 第 1 节；
修订 docs/PHASE12B_AMENDMENT_01.md 第 1、2、3、5 节）。

把 ``data_ext/binance/`` 的永续成交 K 线、标记价格 K 线、现货 K 线、资金费率结算表与 5 分钟 metrics 导出成与现有
``data/panel``、``data/spot_panel``、``data/metrics_panel`` **同构**的三套按月分区面板，落到 ``outputs/``（不入库、不覆盖
``data/``），让 CTA / Carry / OI_Rev / Indep_AI / QuadAccount 零修改地跑在 2020 年起的长历史上。入口脚本
``scripts/build_p12b_ext_panels.py``；本模块是联合包里**唯一**允许导入 ``src.data_ext`` 的模块（隔离测试只对它放行）。

因果约定（修订 1、5）
--------------------
* **僵尸冻结行**：已下架合约的归档会按小时继续发布「价格不变、成交量为 0」的占位行。这里只做逐行的 ``volume > 0`` 过滤——
  只读该行自身的成交量，不引用任何全样本统计量；被剔除的行即缺线，由各引擎既有的 ``stale_hours`` 保护自然处理。
  ``symbol_lifecycle.parquet`` 只在事后质检里用来统计「被剔除的行有多少落在各合约最后有效 K 线之后」。
  过滤对引擎是中性的：被剔除的行必然同时是各引擎判为无效的 K 线（``quote_volume <= 0`` 或价格非正），出现例外直接报错。
* **资金费率**：每条结算记录只按它自己的 ``calc_time`` 向下取整到所在 UTC 小时挂到 ``funding_rate`` 列（非结算小时 0.0），
  与现有面板同一挂法；不读取任何事后反推的结算周期或异常标注。
* **封存**：所有读取都带右端 ``end``（缺省 ``2026-11-30 23:00 UTC``），落盘后断言最大时间戳不超过它；``2026-12-01`` 起的数据
  本阶段不读。
* **同名复用 / 面值变更**：现货序列跨 >= 24 小时缺口之后收盘价向上跳变超过 5 倍，判为同名复用或面值变更断层——缺口前
  的行改名为 ``<BASE>_OLD/USDT``，与之同名的永续与 metrics 在断层前的行一并改名，让 Carry 腿仍能把旧永续与旧现货配成一对；
  断层后的新资产沿用原名，所以与现有面板的重叠窗里符号完全一致。向下跳变无法与「停牌后真实跳空」区分，一律不拆，只登记。
  改名只换标识、不换任何取值：任一时刻各引擎看到的历史与改名前逐值相同。

换算方向（修订 2）
------------------
永续价与现货价原样导出、不做任何缩放。``1000PEPE`` 永续的价格是现货 ``PEPE`` 的 1000 倍（数量是 1/1000），价格比一律按
主线公式 ``perp_close / (multiplier * spot_close)``（``src/carry/universe.py``）计算；乘数匹配完全交给 ``src/carry.spot_data``。

旧窗数据修订变体（修订 3）
--------------------------
:func:`build_revision_variants` 由现有面板与这里的导出面板合成「只改输入」的变体面板（仅补 REST 独有的非零结算 / 仅换被重写与
新增的 metrics 行），全部写在 ``outputs/`` 下，现有 ``data/`` 一行不动；「原版」就是现有面板本身，「两者叠加」取两个变体目录。

阶段十三-A：开发验证面板（docs/PHASE13A_AI_UPGRADE_SPEC.md 2.2）
------------------------------------------------------------------
:func:`build_p13a_dev_panels` 用同一套因果规则只导出独立 AI 线要用的两套面板——永续 1H 面板 ``panel/`` 与扩展特征面板
``aux_panel/``（溢价指数 K 线、指数价格、5m metrics 的小时微结构聚合，:func:`aggregate_micro_hourly`）——右端硬性截在
``2026-05-31 23:00 UTC``（开发与内部验证池的边界，AGENTS.md 第 6 节），落盘前后都断言 ``max(timestamp) < DEV_SEALED_FROM``。
入口脚本 ``scripts/build_p13a_dev_panels.py``；独立 AI 线只读 ``outputs/`` 下的导出结果，自己不碰 ``data_ext``。
"""
from __future__ import annotations

import calendar
import json
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from ..carry.spot_data import SPOT_SCHEMA, pair_candidates, read_spot_panel
from ..config import DEV_SEALED_FROM, assert_sealed, parse_utc
from ..config import sealed_end as config_sealed_end  # 本模块另有阶段十二-B 的单参数 sealed_end(end)：通用版用别名，避免同名遮蔽
from ..data.panel_builder import PANEL_SCHEMA, read_panel
from ..data_ext.build import schema_of
from ..data_ext.parsers import METRIC_COLUMNS
from ..data_ext.reader import HOUR_MS, WINDOW_LAST_MINUTE, DataExtReader
from ..oi_rev.metrics_data import METRICS_COLUMNS, METRICS_SCHEMA, read_metrics_panel

UTC = timezone.utc
HOUR = timedelta(hours=1)
SEALED_FROM = datetime(2026, 12, 1, tzinfo=UTC)  # 封存起点（修订 5）：此后的数据本阶段不读
DEV_PANEL_END = DEV_SEALED_FROM - HOUR  # 阶段十三-A 开发验证池的导出右端（含）：2026-05-31 23:00 UTC；DEV_SEALED_FROM（2026-06-01）自 src.config 导入
PANEL_START = datetime(2020, 1, 1, tzinfo=UTC)  # 面板读取起点（给 180 天上市门槛、30 天 ADV 与指标预热留足空间）
PANEL_END = SEALED_FROM - HOUR  # 导出右端（含）：2026-11-30 23:00 UTC
OVERLAP_START = datetime(2022, 11, 1, tzinfo=UTC)  # 与现有 data/panel 的重叠窗起点
JUMP_UP, JUMP_DOWN = 5.0, 0.2  # 单小时（相邻两根）收盘价跳变的登记阈值：> 5 倍或 < 0.2 倍
REUSE_MIN_GAP_HOURS = 24  # 现货同名复用 / 面值变更的判定：跨不少于这么多小时的缺口之后向上跳变
OLD_SUFFIX = "_OLD"  # 断层之前的旧序列改名后缀
KNOWN_REUSE_SYMBOLS: frozenset[str] = frozenset({"LUNA/USDT", "COCOS/USDT"})  # 质量报告点名的两处现货断层
UP, DOWN = "up", "down"
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
KEY = ["symbol", "timestamp"]
PERP_COLUMNS: tuple[str, ...] = tuple(PANEL_SCHEMA)
SPOT_KEEP: tuple[str, ...] = tuple(SPOT_SCHEMA)
METRIC_VALUE_COLUMNS: tuple[str, ...] = tuple(name for name in METRICS_COLUMNS if name not in KEY)
KLINE_COLUMNS: tuple[str, ...] = ("symbol", "open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume")
PERP_SOURCE_COLUMNS: tuple[str, ...] = (*KLINE_COLUMNS, "source")  # 永续成交 K 线（source 只进审计）
SPOT_COLUMNS: tuple[str, ...] = KLINE_COLUMNS
MARK_COLUMNS: tuple[str, ...] = ("symbol", "open_time", "close")
FUNDING_COLUMNS: tuple[str, ...] = ("symbol", "calc_time", "funding_rate", "source")  # 只取这四列：不读任何事后反推的周期或异常标注
OVERLAP_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "mark_close")
OHLCV_COLUMNS: tuple[str, ...] = OVERLAP_COLUMNS[:-1]  # 逐列要求零偏差的 9 列；``mark_close`` 另按「现有面板有值的行必须复现」核验


def sealed_end(end: datetime | date | None) -> datetime:
    """读取右端：没给就用 :data:`PANEL_END`；给的是日期就取当天最后一小时（23:00）；给了也不允许越过封存起点。

    ``datetime`` 是 ``date`` 的子类，所以先判 ``datetime``：带时分的时间戳原样使用（先判 ``date`` 会把它截成当天 23:00）。
    """
    if end is None:
        value = PANEL_END
    elif isinstance(end, datetime):
        value = end.replace(tzinfo=UTC) if end.tzinfo is None else end.astimezone(UTC)
    else:
        value = datetime(end.year, end.month, end.day, 23, tzinfo=UTC)
    if value > PANEL_END:
        raise ValueError(f"读取右端 {value} 越过封存起点 {SEALED_FROM}：2026-12-01 起的数据本阶段封存，不读取")
    return value


def dev_sealed_end(end: datetime | date | str | None) -> datetime:
    """阶段十三-A 开发验证池的读取右端：必须是 :data:`DEV_PANEL_END` 或更早，越过封存起点 :data:`DEV_SEALED_FROM` 即 ``ValueError``。

    ``end`` 可以是 ``datetime`` / ``date`` / ISO 字符串（只给日期时取当天最后一小时 23:00）。它比 :func:`sealed_end`（阶段十二-B 的
    ``2026-11-30 23:00``）更严，所以阶段十二-B 的各读取函数（它们只按较宽的右端拦截）在这里仍然可用；阶段十三-A 的导出另对
    落盘前后的面板逐表断言 ``max(timestamp) < DEV_SEALED_FROM``。
    """
    if end is None:
        value = DEV_PANEL_END
    elif isinstance(end, str):
        parsed = parse_utc(end)
        if parsed is None:
            raise ValueError(f"读取右端 {end!r} 不是合法的日期或日期时间")
        value = parsed if len(end.strip()) > 10 else parsed.replace(hour=23)
    elif isinstance(end, datetime):
        value = end
    else:
        value = datetime(end.year, end.month, end.day, 23, tzinfo=UTC)
    return config_sealed_end(value, DEV_SEALED_FROM, "dev end")


def assert_dev_sealed(frame: pl.DataFrame, name: str, *, column: str = "timestamp") -> None:
    """阶段十三-A 的落盘断言：一张导出面板（或读回的面板）的 ``max(column)`` 必须严格早于 :data:`DEV_SEALED_FROM`。"""
    return assert_sealed(frame, DEV_SEALED_FROM, name, column=column)


def funding_read_end(end: datetime | None) -> datetime:
    """资金费结算表的读取右端：``end`` 所在小时的最后一毫秒（含）。

    结算时刻 ``calc_time`` 带毫秒抖动（如 ``23:00:00.001``），按整点截会漏掉最后一小时的结算；整个小时都读进来也不越过封存起点，
    因为 :func:`sealed_end` 已保证 ``end`` 不晚于封存前最后一小时。:func:`attach_funding` 再把 ``calc_time`` 向下取整挂回这一小时。
    """
    return sealed_end(end) + HOUR - timedelta(milliseconds=1)


def covered_months(start: datetime, end: datetime) -> list[tuple[int, int]]:
    """``[start, end]`` 覆盖的 ``(year, month)``，升序。"""
    out: list[tuple[int, int]] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        out.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


# --------------------------------------------------------------------------------------
# 纯函数：清洗、断层、挂接（输入输出都是现成的 DataFrame，单测直接喂合成数据）
# --------------------------------------------------------------------------------------
def engine_valid_row() -> pl.Expr:
    """各引擎共用的「有效 K 线」判据：价格四项与成交额均为正（缺失、非有限、非正数一律无效）。"""
    price = pl.col(*PRICE_COLUMNS, "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


def drop_frozen_rows(klines: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """因果过滤：只保留 ``volume > 0`` 的永续成交 K 线（成交量缺失或非正的行同样剔除）。

    返回 ``(保留的行, 统计)``。统计里 ``n_traded_among_dropped`` 是被剔除的行里按引擎判据仍然有效的行数——它必须是 0，
    否则过滤改变了引擎看到的有效行集合，直接报错。
    """
    keep = (pl.col("volume") > 0).fill_null(False)
    dropped = klines.filter(~keep)
    traded = dropped.filter(engine_valid_row()).height
    if traded:
        raise ValueError(f"因果过滤剔除了 {traded} 行按引擎判据仍有效的 K 线（成交量为 0 或缺失但价格与成交额为正），不能导出")
    by_symbol = dropped.group_by("symbol").len().sort("symbol") if dropped.height else pl.DataFrame(schema={"symbol": pl.String, "len": pl.UInt32})
    return klines.filter(keep), {
        "n_rows_in": int(klines.height), "n_dropped": int(dropped.height), "n_kept": int(klines.height - dropped.height),
        "n_dropped_zero_volume": int(dropped.filter(pl.col("volume") == 0.0).height),
        "n_dropped_missing_volume": int(dropped.filter(pl.col("volume").is_null()).height),
        "n_traded_among_dropped": int(traded), "n_symbols_with_dropped": int(by_symbol.height), "by_symbol": by_symbol,
    }


def price_jumps(frame: pl.DataFrame, *, symbol_col: str = "symbol", time_col: str = "open_time") -> pl.DataFrame:
    """相邻两根（按时间排序，中间可以有缺口）收盘价跳变 ``> JUMP_UP`` 倍或 ``< JUMP_DOWN`` 倍的全部记录。

    列：``symbol / prev_time / open_time / gap_hours / prev_close / close / ratio / direction``。
    """
    ts, sym = pl.col(time_col), pl.col(symbol_col)
    return (
        frame.select(sym, ts, "close", pl.col("close").shift(1).over(sym).alias("prev_close"), ts.shift(1).over(sym).alias("prev_time"))
        .filter(
            pl.col("prev_close").is_not_null() & (pl.col("prev_close") > 0)
            & ((pl.col("close") / pl.col("prev_close") > JUMP_UP) | (pl.col("close") / pl.col("prev_close") < JUMP_DOWN))
        )
        .with_columns(
            (ts - pl.col("prev_time")).dt.total_hours().alias("gap_hours"), (pl.col("close") / pl.col("prev_close")).alias("ratio"),
            pl.when(pl.col("close") > pl.col("prev_close")).then(pl.lit(UP)).otherwise(pl.lit(DOWN)).alias("direction"),
        )
        .rename({symbol_col: "symbol", time_col: "open_time"})
        .sort("symbol", "open_time")
    )


def reuse_breaks(jumps: pl.DataFrame) -> pl.DataFrame:
    """现货同名复用 / 面值变更断层：跨不少于 :data:`REUSE_MIN_GAP_HOURS` 小时的缺口之后收盘价**向上**跳变超过 :data:`JUMP_UP` 倍。"""
    return jumps.filter((pl.col("direction") == UP) & (pl.col("gap_hours") >= REUSE_MIN_GAP_HOURS))


def old_symbol(symbol: str) -> str:
    """``LUNA/USDT`` → ``LUNA_OLD/USDT``；``LUNA/USDT:USDT`` → ``LUNA_OLD/USDT:USDT``。"""
    base, sep, rest = symbol.partition("/")
    return f"{base}{OLD_SUFFIX}{sep}{rest}"


def split_reuse(frame: pl.DataFrame, breaks: pl.DataFrame, *, symbol_col: str, time_col: str) -> pl.DataFrame:
    """把 ``breaks`` 里每个 ``(symbol, open_time)`` 之前的行改名为旧序列标识（:func:`old_symbol`），其余行原样。没有断层时原样返回。"""
    out = frame
    for symbol, start in zip(breaks["symbol"].to_list(), breaks["open_time"].to_list(), strict=True):
        out = out.with_columns(
            pl.when((pl.col(symbol_col) == symbol) & (pl.col(time_col) < start)).then(pl.lit(old_symbol(symbol))).otherwise(pl.col(symbol_col))
            .alias(symbol_col)
        )
    return out


def attach_funding(klines: pl.DataFrame, funding: pl.DataFrame) -> pl.DataFrame:
    """每条结算记录按 ``calc_time`` 向下取整到所在 UTC 小时挂到 ``funding_rate``（没有结算的小时 0.0）。

    同一合约同一小时出现多条结算时拒绝（全库已核实为 0 条），不做任何求和或取舍。
    """
    events = funding.select("symbol", pl.col("calc_time").cast(PANEL_SCHEMA["timestamp"]).dt.truncate("1h").alias("timestamp"), "funding_rate")
    if events.select(pl.struct(KEY).n_unique()).item() != events.height:
        raise ValueError("同一合约同一小时出现多条资金费结算，无法一对一挂接")
    return (
        klines.join(events, on=KEY, how="left").with_columns(pl.col("funding_rate").fill_null(0.0).cast(pl.Float64)).sort(KEY)
    )


def attach_mark(klines: pl.DataFrame, mark: pl.DataFrame) -> pl.DataFrame:
    """标记价格收盘价 ``mark_close`` 只左连接到保留下来的永续 K 线上（同一合约、同一 ``open_time``）。"""
    marks = mark.select("symbol", pl.col("open_time").cast(PANEL_SCHEMA["timestamp"]).alias("timestamp"), pl.col("close").alias("mark_close"))
    if marks.select(pl.struct(KEY).n_unique()).item() != marks.height:
        raise ValueError("标记价格 K 线里同一合约同一小时出现多行")
    return klines.join(marks, on=KEY, how="left").sort(KEY)


def to_perp_panel(klines: pl.DataFrame) -> pl.DataFrame:
    """整理成现有 ``data/panel`` 的 Schema（调用方已把 ``open_time`` 改名为 ``timestamp``），按 ``(timestamp, symbol)`` 升序。"""
    return klines.select(
        pl.col("timestamp").cast(PANEL_SCHEMA["timestamp"]), "symbol",
        *[pl.col(name).cast(PANEL_SCHEMA[name], strict=False) for name in PERP_COLUMNS[2:]],
    ).sort(KEY)


def to_spot_panel(spot: pl.DataFrame) -> pl.DataFrame:
    """整理成现有 ``data/spot_panel`` 的 Schema（``symbol`` → ``spot_symbol``、``open_time`` → ``timestamp``）。"""
    return spot.select(
        pl.col("open_time").cast(SPOT_SCHEMA["timestamp"]).alias("timestamp"), pl.col("symbol").alias("spot_symbol"),
        *[pl.col(name).cast(SPOT_SCHEMA[name], strict=False) for name in SPOT_KEEP[2:]],
    ).sort(["timestamp", "spot_symbol"])


def assemble_kept_panel(kept: pl.DataFrame, mark: pl.DataFrame, funding: pl.DataFrame, breaks: pl.DataFrame) -> pl.DataFrame:
    """已过滤的永续成交 K 线 → 同名复用断层改名 → 挂标记价与资金费 → 面板 Schema。``breaks`` 的符号是永续符号。"""
    kept = split_reuse(kept, breaks, symbol_col="symbol", time_col="open_time").rename({"open_time": "timestamp"}).with_columns(pl.col("timestamp").cast(PANEL_SCHEMA["timestamp"]))
    mark = split_reuse(mark, breaks, symbol_col="symbol", time_col="open_time")
    funding = split_reuse(funding, breaks, symbol_col="symbol", time_col="calc_time")
    return to_perp_panel(attach_funding(attach_mark(kept, mark), funding))


def assemble_perp_panel(klines: pl.DataFrame, mark: pl.DataFrame, funding: pl.DataFrame, breaks: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """永续成交 K 线 → 因果过滤 → :func:`assemble_kept_panel`；返回 ``(面板, 过滤统计)``。"""
    kept, stats = drop_frozen_rows(klines)
    return assemble_kept_panel(kept, mark, funding, breaks), stats


# --------------------------------------------------------------------------------------
# 读取 data_ext（全部经 DataExtReader；右端一律不超过封存起点）与分区落盘
# --------------------------------------------------------------------------------------
def read_klines(reader: DataExtReader, dataset: str, *, start: datetime, end: datetime, columns: Sequence[str]) -> pl.DataFrame:
    """按年分块读取一个 K 线类数据集（含 REST 回补行），返回 ``(open_time, symbol)`` 升序、只带 ``columns`` 的长表。"""
    end = sealed_end(end)
    parts: list[pl.DataFrame] = []
    for year in range(start.year, end.year + 1):
        low, high = max(start, datetime(year, 1, 1, tzinfo=UTC)), min(end, datetime(year, 12, 31, 23, tzinfo=UTC))
        if low <= high:
            parts.append(reader.klines(dataset, start=low, end=high, columns=columns).select(columns))
    schema = schema_of(dataset)
    return pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema={name: schema[name] for name in columns})


def read_metrics(reader: DataExtReader, *, start: datetime, end: datetime) -> pl.DataFrame:
    """逐月调用 ``DataExtReader.metrics_hourly()``（锁定的严格因果 1H 聚合），返回窗口内 ``(timestamp, symbol)`` 升序的 metrics 面板。"""
    end = sealed_end(end)
    parts = [reader.metrics_hourly(start=date(year, month, 1), end=date(year, month, calendar.monthrange(year, month)[1])) for year, month in covered_months(start, end)]
    out = pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema=METRICS_SCHEMA)
    return out.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).sort(KEY)


def write_monthly(frame: pl.DataFrame, root: Path, *, file_name: str, hive: bool = True) -> dict[str, int]:
    """按 ``(year, month)`` 写分区并返回 ``{分区目录: 行数}``。

    ``hive=True``：``<root>/year=YYYY/month=M/<file_name>``（永续面板与 metrics 面板的布局）；``hive=False``：``<root>/YYYY/MM/<file_name>``
    （现货面板的布局）。分区内按 ``(timestamp, symbol)`` 升序，临时文件写完再原子替换。
    """
    symbol_col = "spot_symbol" if "spot_symbol" in frame.columns else "symbol"
    counts: dict[str, int] = {}
    stamped = frame.with_columns(_year=pl.col("timestamp").dt.year(), _month=pl.col("timestamp").dt.month())
    for key, part in stamped.partition_by(["_year", "_month"], as_dict=True).items():  # type: ignore[union-attr]
        year, month = int(key[0]), int(key[1])  # type: ignore[index]
        folder = root.joinpath(*((f"year={year}", f"month={month:02d}") if hive else (f"{year}", f"{month:02d}")))
        path = folder / file_name
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        part.drop("_year", "_month").sort(["timestamp", symbol_col]).write_parquet(tmp, compression="zstd", statistics=True)
        tmp.replace(path)
        counts[folder.relative_to(root).as_posix()] = int(part.height)
    return dict(sorted(counts.items()))


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _rows(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [{name: _iso(value) for name, value in row.items()} for row in frame.to_dicts()] if frame.height else []


def _rename_break_symbols(breaks: pl.DataFrame, suffix: str) -> pl.DataFrame:
    """把现货断层表换成「同基础资产的另一类符号」的断层表（永续 ``LUNA/USDT`` → ``LUNA/USDT:USDT``）。"""
    return breaks.with_columns((pl.col("symbol") + pl.lit(suffix)).alias("symbol"))


def multiplier_check(perp: pl.DataFrame, spot: pl.DataFrame, *, start: datetime, end: datetime) -> list[dict[str, Any]]:
    """``M > 1`` 的永续—现货配对在窗口内的价格关系：永续收盘 / 现货收盘 的中位数应约等于乘数 ``M``，主线价格比应约等于 1。"""
    window_perp = perp.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
    window_spot = spot.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
    pairs = pair_candidates(window_perp["symbol"].unique().to_list(), window_spot["spot_symbol"].unique().to_list())
    out: list[dict[str, Any]] = []
    for perp_symbol, spot_symbol, multiplier in pairs.filter(pl.col("multiplier") > 1).iter_rows():
        joined = (
            window_perp.filter(pl.col("symbol") == perp_symbol).select("timestamp", pl.col("close").alias("perp_close"))
            .join(window_spot.filter(pl.col("spot_symbol") == spot_symbol).select("timestamp", pl.col("close").alias("spot_close")), on="timestamp", how="inner")
        )
        if not joined.height:
            continue
        ratio = (joined["perp_close"] / (float(multiplier) * joined["spot_close"]))
        out.append({
            "perp_symbol": perp_symbol, "spot_symbol": spot_symbol, "multiplier": int(multiplier), "n_hours": int(joined.height),
            "median_perp_over_spot": float((joined["perp_close"] / joined["spot_close"]).median()),
            "ratio_median": float(ratio.median()), "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
        })
    return out


# --------------------------------------------------------------------------------------
# 重叠窗核验：导出面板 vs 现有 data/panel
# --------------------------------------------------------------------------------------
def overlap_audit(ext: pl.DataFrame, orig: pl.DataFrame, funding: pl.DataFrame | None = None) -> dict[str, Any]:
    """同一窗口内按 ``(symbol, timestamp)`` 全外连接逐列比对导出面板与现有面板，返回审计字典。

    * 两边都有的键：OHLCV、成交笔数、主动买卖量逐列数不一致的行（空值与数值不等也算不一致）；``mark_close`` 按 ``data_ext`` 质量报告
      同一口径核验——现有面板有值的行必须逐值复现，现有面板为空而导出面板有值的行（现有面板的下载缺口）另按天单独列出；
    * 仅现有面板有的键：按因果过滤的预期应当全部是成交量为 0 或缺失的占位行，另报其中按引擎判据仍有效的行数（必须是 0）；
    * 仅导出面板有的键：逐行列出（REST 回补行等），另报其中有效的行数；
    * 有效行层面：两边各自按引擎判据过滤后的键集合应当完全一致；
    * 资金费率：现有面板的非零值必须逐行复现；导出面板多出来的非零结算按来源（归档 / 仅 REST）分列。
    """
    left = orig.with_columns(pl.lit(True).alias("_in_orig"))
    right = ext.with_columns(pl.lit(True).alias("_in_ext"))
    joined = left.join(right, on=KEY, how="full", coalesce=True, suffix="_ext")
    in_orig, in_ext = pl.col("_in_orig").fill_null(False), pl.col("_in_ext").fill_null(False)
    both, only_orig, only_ext = joined.filter(in_orig & in_ext), joined.filter(in_orig & ~in_ext), joined.filter(~in_orig & in_ext)
    count = lambda frame, condition: int(frame.select(condition.sum()).item())  # noqa: E731 - 局部的计数小工具
    mismatches = {name: count(both, pl.col(name).ne_missing(pl.col(f"{name}_ext"))) for name in OVERLAP_COLUMNS}
    o_null, e_null = pl.col("mark_close").is_null(), pl.col("mark_close_ext").is_null()
    both_mark = both.filter(~o_null & ~e_null)
    filled = both.filter(o_null & ~e_null).with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("day"))
    by_day = filled.group_by("day").len().sort("len", descending=True) if filled.height else pl.DataFrame(schema={"day": pl.String, "len": pl.UInt32})
    ext_side = only_ext.select(*KEY, *[pl.col(f"{name}_ext").alias(name) for name in OVERLAP_COLUMNS])
    valid_orig, valid_ext = orig.filter(engine_valid_row()).select(KEY), ext.filter(engine_valid_row()).select(KEY)
    nonzero, orig_nonzero = pl.col("funding_rate") != 0.0, pl.col("funding_rate_ext") != 0.0
    extra = both.filter((pl.col("funding_rate") == 0.0) & orig_nonzero)
    sources: dict[str, int] = {}
    if funding is not None and extra.height:
        events = funding.filter(pl.col("funding_rate") != 0.0).select("symbol", pl.col("calc_time").cast(PANEL_SCHEMA["timestamp"]).dt.truncate("1h").alias("timestamp"), "source")
        counted = extra.select(KEY).join(events, on=KEY, how="left").with_columns(pl.col("source").fill_null("unmatched_in_funding_table")).group_by("source").len()
        sources = {str(row["source"]): int(row["len"]) for row in counted.sort("source").to_dicts()}
    return {
        "n_rows_orig": int(orig.height), "n_rows_ext": int(ext.height), "n_symbols_orig": int(orig["symbol"].n_unique()),
        "n_symbols_ext": int(ext["symbol"].n_unique()),
        "n_keys_both": int(both.height), "n_keys_only_orig": int(only_orig.height), "n_keys_only_ext": int(only_ext.height),
        "ohlcv_mismatch": {name: mismatches[name] for name in OHLCV_COLUMNS}, "max_ohlcv_mismatch": max(mismatches[name] for name in OHLCV_COLUMNS),
        "mark_close": {
            "n_both_present": int(both_mark.height), "n_mismatch_among_present": count(both_mark, pl.col("mark_close").ne_missing(pl.col("mark_close_ext"))),
            "n_orig_null_filled_by_ext": int(filled.height), "n_ext_null_orig_present": count(both, ~o_null & e_null), "n_both_null": count(both, o_null & e_null),
            "n_filled_symbols": int(filled["symbol"].n_unique()) if filled.height else 0,
            "filled_by_day": {str(row["day"]): int(row["len"]) for row in by_day.head(20).to_dicts()},
        },
        "symbols": {
            "only_orig": sorted(set(orig["symbol"].unique().to_list()) - set(ext["symbol"].unique().to_list())),
            "only_ext": sorted(set(ext["symbol"].unique().to_list()) - set(orig["symbol"].unique().to_list())),
        },
        "only_orig": {
            "n_zero_or_missing_volume": count(only_orig, pl.col("volume").is_null() | (pl.col("volume") <= 0)),
            "n_engine_valid": count(only_orig, engine_valid_row()),
            "n_symbols": int(only_orig["symbol"].n_unique()),
        },
        "only_ext": {
            "n_engine_valid": count(ext_side, engine_valid_row()), "n_zero_or_missing_volume": count(ext_side, pl.col("volume").is_null() | (pl.col("volume") <= 0)),
            "rows": _rows(ext_side.select("symbol", "timestamp", "volume").sort("timestamp", "symbol").head(50)),
        },
        "valid_rows": {
            "n_valid_orig": int(valid_orig.height), "n_valid_ext": int(valid_ext.height),
            "n_valid_only_orig": int(valid_orig.join(valid_ext, on=KEY, how="anti").height),
            "n_valid_only_ext": int(valid_ext.join(valid_orig, on=KEY, how="anti").height),
        },
        "funding": {
            "n_orig_nonzero": count(both, nonzero), "n_orig_nonzero_mismatch": count(both, nonzero & pl.col("funding_rate").ne_missing(pl.col("funding_rate_ext"))),
            "n_ext_nonzero_orig_zero": int(extra.height), "n_ext_nonzero_orig_zero_by_source": sources,
        },
    }


def _jsonable(value: Any) -> Any:
    """审计字典 → 可直接 ``json.dumps`` 的结构（时间转 ISO 串，numpy 标量转 Python 标量，非有限浮点转 null，DataFrame 只留行数）。"""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, pl.DataFrame):
        return {"n_rows": int(value.height)}
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_audit(audit: dict[str, Any], path: Path | str) -> Path:
    """把审计字典写成 UTF-8、LF、两空格缩进的 JSON（随代码入库的汇总文件），返回路径。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_jsonable(audit), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


PANEL_SUBDIRS: tuple[str, ...] = ("panel", "spot_panel", "metrics_panel")


def build_panels(
    data_ext: Path | str, out_dir: Path | str, *, start: datetime = PANEL_START, end: datetime | None = None, orig_data: Path | str | None = None,
) -> dict[str, Any]:
    """导出三套面板到 ``out_dir``（``panel/``、``spot_panel/``、``metrics_panel/``），返回 ``adapter_audit.json`` 的内容。

    ``orig_data`` 给出现有数据根目录（如 ``data``）时另做重叠窗核验。右端 ``end`` 不得超过封存起点；导出目录里原有的三套面板子目录
    会先清掉再写（面板只写到 ``outputs/`` 一类的不入库目录，绝不覆盖现有数据）。
    """
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = sealed_end(end)
    root, out = Path(data_ext), Path(out_dir)
    data_root = Path(orig_data).resolve() if orig_data is not None else Path("data").resolve()
    for guarded in (root.resolve(), *([data_root / name for name in ("", "panel", "spot_panel", "metrics_panel")])):
        if out.resolve() == guarded:
            raise ValueError(f"导出目录不能是数据目录 {out.as_posix()}：面板只写到一个新的输出目录，不覆盖 data/ 或 data_ext/")
    started = time.perf_counter()
    reader = DataExtReader(root)
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "data_ext": root.as_posix(), "out_dir": out.as_posix(),
        "window": {"start": start.isoformat(), "end": end.isoformat(), "sealed_from": SEALED_FROM.isoformat()},
        "conventions": {
            "zombie_rows": "永续成交 K 线逐行 volume > 0（只读该行自身）；被剔除的行即缺线，由各引擎既有的 stale_hours 保护处理",
            "funding": "每条结算按自身 calc_time 向下取整到所在 UTC 小时挂到 funding_rate，非结算小时 0.0；不读任何事后反推的周期或异常标注",
            "reuse_break": f"现货跨 >= {REUSE_MIN_GAP_HOURS} 小时缺口后收盘价向上跳变 > {JUMP_UP:g} 倍：缺口前改名为 <BASE>{OLD_SUFFIX}/USDT，同基础资产的永续与 metrics 一并改名",
            "prices": "永续价与现货价原样导出、不做缩放；价格比一律按 perp_close / (multiplier * spot_close)（src/carry/universe.py）",
        },
    }
    # ---- 现货：跳变登记 + 同名复用断层拆分 ----
    spot_raw = read_klines(reader, "spot_klines_1h", start=start, end=end, columns=SPOT_COLUMNS)
    jumps_spot = price_jumps(spot_raw)
    breaks = reuse_breaks(jumps_spot)
    detected = sorted(set(breaks["symbol"].to_list()))
    if not set(detected) <= KNOWN_REUSE_SYMBOLS:
        raise ValueError(f"检测到质量报告没有点名的现货同名复用 / 面值变更断层 {sorted(set(detected) - KNOWN_REUSE_SYMBOLS)}，请先逐个核对再决定是否拆分")
    spot_panel = to_spot_panel(split_reuse(spot_raw, breaks, symbol_col="symbol", time_col="open_time"))
    del spot_raw
    # ---- 永续：因果过滤 → 断层改名 → 挂标记价与资金费 ----
    klines = read_klines(reader, "um_klines_1h", start=start, end=end, columns=PERP_SOURCE_COLUMNS)
    kept, frozen = drop_frozen_rows(klines)
    perp_breaks = _rename_break_symbols(breaks, ":USDT")
    jumps_perp = price_jumps(kept)
    mark = read_klines(reader, "um_mark_price_1h", start=start, end=end, columns=MARK_COLUMNS)
    funding = reader.funding(start=start, end=funding_read_end(end), columns=list(FUNDING_COLUMNS))
    n_sealed = int(funding.filter(pl.col("calc_time") > funding_read_end(end)).height)
    if n_sealed:
        raise RuntimeError(f"资金费结算表读到了 {n_sealed} 条封存起点之后的结算记录，封存被破坏")
    perp_panel = assemble_kept_panel(kept, mark, funding, perp_breaks)
    # ---- metrics：严格因果的 1H 聚合 ----
    metrics = split_reuse(read_metrics(reader, start=start, end=end), perp_breaks, symbol_col="symbol", time_col="timestamp")
    # ---- 事后质检（只汇报，不参与取舍）----
    frozen.pop("by_symbol")
    frozen["n_symbols"] = int(klines["symbol"].n_unique())
    frozen["n_funding_settlements"] = int(funding.height)
    frozen["n_funding_nonzero_rows_in_panel"] = int(perp_panel.filter(pl.col("funding_rate") != 0.0).height)
    audit["frozen_rows"] = frozen
    audit["lifecycle_qc"] = _lifecycle_qc(root, klines)
    audit["metrics_qc"] = _metrics_qc(metrics, klines)
    del klines, kept, mark
    break_rows = _rows(breaks)
    split_names = sorted({old_symbol(symbol) for symbol in breaks["symbol"].to_list()})
    split_names += sorted(f"{name}:USDT" for name in (old_symbol(symbol) for symbol in breaks["symbol"].to_list()))
    audit["reuse_breaks"] = {
        "rule": audit["conventions"]["reuse_break"], "n_breaks": int(breaks.height), "breaks": break_rows,
        "renamed_before_break": split_names, "known_symbols": sorted(KNOWN_REUSE_SYMBOLS), "detected_equals_known": set(detected) == KNOWN_REUSE_SYMBOLS,
        "downward_not_split": "向下跳变无法与停牌后真实跳空区分，一律不拆；缺口 >= 24 小时的持仓由各引擎的缺线强平处理",
    }
    audit["price_jumps"] = {
        "threshold": {"up": JUMP_UP, "down": JUMP_DOWN},
        "perp": {"n": int(jumps_perp.height), "n_adjacent": int(jumps_perp.filter(pl.col("gap_hours") == 1).height), "rows": _rows(jumps_perp)},
        "spot": {"n": int(jumps_spot.height), "n_adjacent": int(jumps_spot.filter(pl.col("gap_hours") == 1).height), "n_split": int(breaks.height), "rows": _rows(jumps_spot)},
    }
    del jumps_perp, jumps_spot, breaks, perp_breaks
    # ---- 封存断言：三套面板的时间戳都必须落在 [start, end] 里 ----
    seal: dict[str, Any] = {}
    for name, frame, symbol_col in (("perp", perp_panel, "symbol"), ("spot", spot_panel, "spot_symbol"), ("metrics", metrics, "symbol")):
        first, last = frame["timestamp"].min(), frame["timestamp"].max()
        outside = int(frame.filter((pl.col("timestamp") > end) | (pl.col("timestamp") < start)).height)
        if first is None or last is None or first < start or last > end or outside:
            raise RuntimeError(f"{name} 面板的时间范围 {first} ~ {last} 越出导出窗口 [{start}, {end}]（窗口外 {outside} 行，封存被破坏）")
        seal[name] = {"n_rows": int(frame.height), "n_symbols": int(frame[symbol_col].n_unique()), "first": first, "last": last, "n_rows_outside_window": outside}
    audit["seal"] = {**_jsonable(seal), "sealed_from": SEALED_FROM.isoformat(), "sealed_rows_read": n_sealed}
    # ---- 1000 倍合约的换算方向 ----
    audit["multiplier_check"] = multiplier_check(perp_panel, spot_panel, start=max(start, OVERLAP_START), end=end)
    # ---- 重叠窗核验 ----
    audit["overlap"] = None
    if orig_data is not None and end >= OVERLAP_START:
        original = Path(orig_data)
        audit["overlap"] = overlap_audit(
            perp_panel.filter(pl.col("timestamp") >= OVERLAP_START), read_panel(original / "panel", start=OVERLAP_START, end=end), funding
        )
    del funding
    # ---- 落盘并读回核对 ----
    for name in PANEL_SUBDIRS:
        if (out / name).exists():
            shutil.rmtree(out / name)
    audit["partitions"] = {
        "panel": write_monthly(perp_panel, out / "panel", file_name="data.parquet"),
        "spot_panel": write_monthly(spot_panel, out / "spot_panel", file_name="data.parquet", hive=False),
        "metrics_panel": write_monthly(metrics, out / "metrics_panel", file_name="part.parquet"),
    }
    read_back = {
        "perp": read_panel(out / "panel", start=start, end=end).height, "spot": read_spot_panel(out / "spot_panel", start=start, end=end).height,
        "metrics": read_metrics_panel(out / "metrics_panel", start=start, end=end).height,
    }
    if read_back != {"perp": perp_panel.height, "spot": spot_panel.height, "metrics": metrics.height}:
        raise RuntimeError(f"读回的行数与写出的行数不一致：{read_back}")
    audit["read_back_rows"] = read_back
    audit["elapsed_sec"] = time.perf_counter() - started
    return _jsonable(audit)


def _lifecycle_qc(root: Path, klines: pl.DataFrame) -> dict[str, Any] | None:
    """事后质检（只汇报）：被因果过滤剔除的行里，多少落在各合约最后一根有效 K 线之后（即下架之后的冻结占位行），
    多少是存续期内的零成交小时；按交易所状态分列。``symbol_lifecycle`` 是全样本统计，导出面板的取舍不看它。"""
    path = root / "binance" / "_manifest" / "quality" / "symbol_lifecycle.parquet"
    if not path.exists():
        return None
    life = pl.read_parquet(path, columns=["symbol", "exchange_status", "klines_last_valid"])
    dropped = (
        klines.filter(~(pl.col("volume") > 0).fill_null(False)).select("symbol", "open_time")
        .join(life, on="symbol", how="left").with_columns(pl.col("exchange_status").fill_null("UNKNOWN").alias("exchange_status"))
    )
    after_last = pl.col("klines_last_valid").is_not_null() & (pl.col("open_time") > pl.col("klines_last_valid"))
    return {
        "source": path.relative_to(root).as_posix(), "n_dropped": int(dropped.height), "n_symbols_with_dropped": int(dropped["symbol"].n_unique()),
        "n_after_last_valid_kline": int(dropped.filter(after_last).height), "n_within_lifetime": int(dropped.filter(~after_last).height),
        "by_exchange_status": {
            str(status): {
                "n_dropped": int(part.height), "n_symbols": int(part["symbol"].n_unique()), "n_after_last_valid_kline": int(part.filter(after_last).height),
            }
            for (status,), part in dropped.group_by("exchange_status", maintain_order=True)
        },
        "note": "事后统计，只作质检汇报：导出面板的取舍只看每一行自己的成交量",
    }


def _metrics_qc(metrics: pl.DataFrame, klines: pl.DataFrame) -> dict[str, Any]:
    """事后质检（只汇报）：metrics 行落在「没有永续成交 K 线」或「成交量为 0」的小时上的数量，按持仓量是否为正分列。"""
    no_kline, zero, positive = pl.col("volume").is_null(), (pl.col("volume") <= 0).fill_null(False), pl.col("positive_oi").fill_null(False)
    joined = metrics.select(*KEY, (pl.col("oi_contracts") > 0).alias("positive_oi")).join(
        klines.select("symbol", pl.col("open_time").cast(PANEL_SCHEMA["timestamp"]).alias("timestamp"), "volume"), on=KEY, how="left"
    )
    return {
        "n_rows": int(metrics.height), "n_without_perp_kline": int(joined.filter(no_kline).height),
        "n_without_perp_kline_positive_oi": int(joined.filter(no_kline & positive).height),
        "n_at_zero_volume_perp_hour": int(joined.filter(zero).height), "n_at_zero_volume_perp_hour_positive_oi": int(joined.filter(zero & positive).height),
        "note": "metrics 面板原样取 DataExtReader.metrics_hourly() 的输出；没有永续成交的合约进不了任何币池（K 线缺线率超限）",
    }


def _counts(counted: pl.DataFrame) -> dict[str, int]:
    """``group_by(...).len()`` 的结果（两列：键、``len``）→ ``{键: 行数}``。"""
    return {str(row[counted.columns[0]]): int(row["len"]) for row in counted.to_dicts()}


def _by_month(frame: pl.DataFrame) -> dict[str, int]:
    if not frame.height:
        return {}
    counted = frame.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("month")).group_by("month", maintain_order=True).len().sort("month")
    return _counts(counted)


def build_revision_variants(
    orig_data: Path | str, ext_dir: Path | str, out_dir: Path | str, *, start: datetime = OVERLAP_START, end: datetime | None = None,
    data_ext: Path | str | None = None,
) -> dict[str, Any]:
    """旧窗数据修订变体（修订 3）：由现有面板、导出面板与 data_ext 的资金费结算表合成「只改输入」的两套变体面板，返回 4 个变体的面板路径与逐项计数。

    * ``fund``：现有永续面板，补入仅 data_ext 结算表记录的非零结算（现有面板记 0 的小时；与质量报告「723 个」同一口径——按结算表对账，
      落在下架后零成交占位行上的小时一并补上，并在计数里分列），其余逐值不变；
    * ``metrics``：现有 metrics 面板里与 data_ext 取值不同的行换成 data_ext 取值，另补上仅 data_ext 有的行（限现有面板出现过的合约）；
    * ``orig``：现有面板本身；``both``：两个变体叠用。现货面板 4 个变体都读现有的那一份。现有 ``data/`` 一行不动。
    """
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = sealed_end(end)
    orig_root, ext_root, out_root = Path(orig_data).resolve(), Path(ext_dir).resolve(), Path(out_dir).resolve()
    audit: dict[str, Any] = {
        "orig_data": orig_root.as_posix(), "ext_dir": ext_root.as_posix(), "out_dir": out_root.as_posix(),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "expected_from_quality_report": {"n_funding_rest_only": 723, "n_metrics_rewritten": 36_812, "n_metrics_added": 569},
    }
    # ---- fund：只补现有面板记 0、data_ext 结算表有非零结算的小时（与质量报告同一口径：按结算表对账，不看导出面板有没有这一行）----
    if data_ext is None:
        raise ValueError("合成旧窗修订变体必须给出 data_ext 根目录：fund 变体要读 data_ext 的资金费结算表")
    orig = read_panel(orig_root / "panel", start=start, end=end)
    settlements = DataExtReader(data_ext).funding(start=start, end=funding_read_end(end), columns=list(FUNDING_COLUMNS))
    events = settlements.filter(pl.col("funding_rate") != 0.0).select(
        "symbol", pl.col("calc_time").cast(PANEL_SCHEMA["timestamp"]).dt.truncate("1h").alias("timestamp"), pl.col("funding_rate").alias("_settlement"), "source"
    )
    joined = orig.join(events, on=KEY, how="left")
    patch = pl.col("_settlement").is_not_null() & (pl.col("funding_rate") == 0.0)
    conflict = joined.filter(pl.col("_settlement").is_not_null() & (pl.col("funding_rate") != 0.0) & pl.col("funding_rate").ne_missing(pl.col("_settlement")))
    if conflict.height:
        raise RuntimeError(f"现有面板的非零资金费有 {conflict.height} 行与 data_ext 结算表对不上，先查清再合成变体")
    touched = joined.filter(patch)
    patched = joined.with_columns(pl.when(patch).then(pl.col("_settlement")).otherwise(pl.col("funding_rate")).alias("funding_rate")).drop("_settlement", "source")
    if not patched.drop("funding_rate").sort(KEY).equals(orig.drop("funding_rate").sort(KEY)):
        raise RuntimeError("fund 变体除 funding_rate 外还有别的列被改动了")
    traded = (pl.col("volume") > 0).fill_null(False)
    if (out_root / "fund").exists():
        shutil.rmtree(out_root / "fund")
    audit["fund"] = {
        "n_patched_hours": int(touched.height), "n_on_traded_rows": int(touched.filter(traded).height), "n_on_zero_volume_rows": int(touched.filter(~traded).height),
        "n_patched_by_symbol": _counts(touched.group_by("symbol").len().sort("symbol")),
        "n_patched_by_source": _counts(touched.group_by("source").len().sort("source")),
        "n_patched_by_month": _by_month(touched),
        "partitions": write_monthly(patched, out_root / "fund" / "panel", file_name="data.parquet"),
    }
    del orig, settlements, events, joined, conflict, touched, patched
    # ---- metrics：换掉取值不同的行，补上仅 data_ext 有的行 ----
    met_orig = read_metrics_panel(orig_root / "metrics_panel", start=start, end=end)
    met_ext = read_metrics_panel(ext_root / "metrics_panel", start=start, end=end)
    common = met_orig.join(met_ext, on=KEY, how="inner", suffix="_ext")
    differs = common.filter(pl.any_horizontal([pl.col(name).ne_missing(pl.col(f"{name}_ext")) for name in METRIC_VALUE_COLUMNS])).select(KEY)
    added = met_ext.join(met_orig.select(KEY), on=KEY, how="anti").filter(pl.col("symbol").is_in(met_orig["symbol"].unique()))
    only_orig = met_orig.join(met_ext.select(KEY), on=KEY, how="anti")
    merged = pl.concat([met_orig.join(differs, on=KEY, how="anti"), met_ext.join(differs, on=KEY, how="inner"), added], how="vertical")
    merged = merged.select([pl.col(name).cast(METRICS_SCHEMA[name], strict=False) for name in METRICS_COLUMNS]).sort(KEY)
    if merged.height != met_orig.height + added.height:
        raise RuntimeError("metrics 变体的行数不对：只应是「现有面板行数 + 新增行数」")
    if (out_root / "metrics").exists():
        shutil.rmtree(out_root / "metrics")
    audit["metrics"] = {
        "n_replaced": int(differs.height), "n_added": int(added.height), "n_only_orig": int(only_orig.height),
        "n_replaced_by_month": _by_month(differs), "n_added_by_month": _by_month(added),
        "n_added_by_symbol": {str(row["symbol"]): int(row["len"]) for row in added.group_by("symbol").len().sort("symbol").to_dicts()},
        "partitions": write_monthly(merged, out_root / "metrics" / "metrics_panel", file_name="part.parquet"),
    }
    expected = audit["expected_from_quality_report"]
    audit["matches_quality_report"] = {
        "n_funding_rest_only": audit["fund"]["n_patched_hours"] == expected["n_funding_rest_only"],
        "n_metrics_rewritten": audit["metrics"]["n_replaced"] == expected["n_metrics_rewritten"],
        "n_metrics_added": audit["metrics"]["n_added"] == expected["n_metrics_added"],
    }
    audit["variants"] = {
        "orig": {"panel_dir": (orig_root / "panel").as_posix(), "spot_panel_dir": (orig_root / "spot_panel").as_posix(), "metrics_panel_dir": (orig_root / "metrics_panel").as_posix()},
        "fund": {"panel_dir": (out_root / "fund" / "panel").as_posix(), "spot_panel_dir": (orig_root / "spot_panel").as_posix(), "metrics_panel_dir": (orig_root / "metrics_panel").as_posix()},
        "metrics": {"panel_dir": (orig_root / "panel").as_posix(), "spot_panel_dir": (orig_root / "spot_panel").as_posix(), "metrics_panel_dir": (out_root / "metrics" / "metrics_panel").as_posix()},
        "both": {"panel_dir": (out_root / "fund" / "panel").as_posix(), "spot_panel_dir": (orig_root / "spot_panel").as_posix(), "metrics_panel_dir": (out_root / "metrics" / "metrics_panel").as_posix()},
    }
    return _jsonable(audit)


# --------------------------------------------------------------------------------------
# 阶段十三-A：开发验证面板导出（docs/PHASE13A_AI_UPGRADE_SPEC.md 2.2）
# --------------------------------------------------------------------------------------
P13_SUBDIRS: tuple[str, ...] = ("panel", "aux_panel")
AUX_FILE = "aux.parquet"
AUX_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"),
    "premium_close": pl.Float64, "premium_high": pl.Float64, "premium_low": pl.Float64, "index_close": pl.Float64,
    "m5_oi_close": pl.Float64, "m5_oi_min_step_chg": pl.Float64, "m5_taker_ratio_mean": pl.Float64,
    "m5_taker_ratio_q90_q10": pl.Float64, "m5_taker_ratio_skew_proxy": pl.Float64,
    "m5_top_ls_acc_close": pl.Float64, "m5_top_ls_pos_close": pl.Float64, "m5_global_ls_acc_close": pl.Float64,
}
AUX_VALUE_COLUMNS: tuple[str, ...] = tuple(name for name in AUX_SCHEMA if name not in KEY)
MICRO_COLUMNS: tuple[str, ...] = tuple(name for name in AUX_VALUE_COLUMNS if name.startswith("m5_"))
MICRO_SCHEMA: dict[str, pl.DataType] = {name: AUX_SCHEMA[name] for name in ("symbol", "timestamp", *MICRO_COLUMNS)}  # 微结构小时聚合的输出列
PREMIUM_COLUMNS: tuple[str, ...] = ("symbol", "open_time", "high", "low", "close")
INDEX_COLUMNS: tuple[str, ...] = ("symbol", "open_time", "close")
TAKER_RATIO = "sum_taker_long_short_vol_ratio"
M5_MIN_SAMPLES = 6  # 该小时内有效 5m 记录数不足它：整行微结构字段记 NaN（规格书 2.2）
M5_STEP_MS = 300_000  # 相邻两条 5m 记录的时间差（毫秒）；隔着缺口的两次记录不算「相邻 5m」
SKEW_EPS = 1e-8  # 偏度代理式的分母保护（规格书 2.2）
OI_VALID = "sum_open_interest"  # 「有效 5m 记录」的判据列：与锁定的 1H 聚合里 n_samples_5m 同一口径
MICRO_STATS_KEYS: tuple[str, ...] = ("n_raw_rows", "n_outside_window", "n_duplicates_removed", "n_hours", "n_hours_below_min_samples")


def _valid_value(name: str) -> pl.Expr:
    """metrics 的有效值：有限且 > 0（与 :func:`src.data_ext.reader.aggregate_metrics_hourly` 同一判据）。"""
    return (pl.col(name).is_not_null() & pl.col(name).is_finite() & (pl.col(name) > 0)).fill_null(False)


def _locked_micro_window(five: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """5m metrics 的锁定前置步骤，与 :func:`src.data_ext.reader.aggregate_metrics_hourly` 逐步相同（另加 ``oi_5m`` / ``oi_ms``
    两列：本行 OI 有效时的取值与时刻，供「相邻 5m 单步涨跌幅」使用）：

    1. 有效值掩码：无效（缺失 / 非有限 / 非正）的指标一律记 null；
    2. ``create_time`` 向下取整到所属小时，只保留落在 ``[H:00, H:55]`` 的样本；
    3. 按 ``(symbol, create_time)`` 去重：保留有效列更多、且靠后（先文件日期、后文件内行号）的那一行。

    输出按 ``(symbol, _hour, _ms)`` 升序。
    """
    ts_ms = pl.col("create_time").dt.replace_time_zone(None).cast(pl.Int64)
    masked = [pl.when(_valid_value(name)).then(pl.col(name)).alias(name) for name in METRIC_COLUMNS]
    marked = five.select("symbol", "file_day", "row_in_file", ts_ms.alias("_ms"), *masked).with_columns(
        pl.sum_horizontal([_valid_value(name).cast(pl.Int32) for name in METRIC_COLUMNS]).alias("_n_valid"),
        (pl.col("_ms") - (pl.col("_ms") % HOUR_MS)).alias("_hour"),
        pl.when(_valid_value(OI_VALID)).then(pl.col("sum_open_interest_value")).alias("oi_5m"),
        pl.when(_valid_value(OI_VALID)).then(pl.col("_ms")).alias("oi_ms"),
    )
    in_window = marked.filter((pl.col("_ms") - pl.col("_hour")) <= WINDOW_LAST_MINUTE * 60_000)
    ordered = in_window.sort(["symbol", "_ms", "_n_valid", "file_day", "row_in_file"])
    deduped = ordered.unique(subset=["symbol", "_ms"], keep="last", maintain_order=True)
    return deduped.sort(["symbol", "_hour", "_ms"]), {
        "n_outside_window": marked.height - in_window.height, "n_duplicates_removed": ordered.height - deduped.height,
    }


def _micro_step(deduped: pl.DataFrame) -> pl.DataFrame:
    """每条有效记录相对「上一条有效记录」的 OI 单步涨跌幅 ``oi_step``：只在两条记录恰好相隔 5 分钟时才有值。

    ``oi_ff`` / ``oi_ff_ms`` 是截至本行（含）最后一条有效记录的取值与时刻；本行有效、且它与上一行所知的最后一条有效记录
    恰好相隔 5 分钟时，记 ``oi_5m / 上一条有效取值 − 1``。
    """
    groups = ["symbol", "_hour"]
    on = pl.col("oi_5m").is_not_null()
    value, stamp = (pl.when(on).then(pl.col(name)).forward_fill().over(groups) for name in ("oi_5m", "oi_ms"))
    return deduped.with_columns(value.alias("oi_ff"), stamp.alias("oi_ff_ms")).with_columns(
        pl.when(on & (pl.col("oi_ff_ms") - pl.col("oi_ff_ms").shift(1).over(groups) == M5_STEP_MS))
        .then(pl.col("oi_ff") / pl.col("oi_ff").shift(1).over(groups) - 1.0)
        .alias("oi_step")
    )


def aggregate_micro_hourly(five: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """原始 5 分钟 metrics → 每小时一行的微结构聚合（规格书 2.2 的 8 个 ``m5_*`` 字段），严格不跨越小时边界。

    * 前置步骤见 :func:`_locked_micro_window`（有效值掩码、``[H:00, H:55]`` 窗口、按 ``(symbol, create_time)`` 去重）；
    * ``m5_oi_close`` / ``m5_top_ls_acc_close`` / ``m5_top_ls_pos_close`` / ``m5_global_ls_acc_close``：该小时最后一条**有效**记录的取值；
    * ``m5_oi_min_step_chg``：该小时内相邻两条（恰好相隔 5 分钟、两次都有效）``sum_open_interest_value`` 涨跌幅的最小值；
    * ``m5_taker_ratio_mean`` / ``m5_taker_ratio_q90_q10`` / ``m5_taker_ratio_skew_proxy``：该小时有效 ``sum_taker_long_short_vol_ratio``
      的均值、90 分位减 10 分位（线性插值）与 ``((max − median) − (median − min)) / (max − min + 1e-8)``；
    * 该小时有效 5m 记录数（``sum_open_interest`` 有效）不足 :data:`M5_MIN_SAMPLES` 时整行微结构字段记 NaN（这样的小时不出行，
      左连接之后同样是 null）；一条有效记录都没有的小时不出行。

    输入列：``symbol`` / ``create_time`` / ``file_day`` / ``row_in_file`` / ``metrics_5m`` 的 6 个指标列。返回 ``(小时聚合, 统计)``。
    """
    zero = dict.fromkeys(MICRO_STATS_KEYS, 0) | {"n_raw_rows": five.height}
    if five.height == 0:
        return pl.DataFrame(schema=MICRO_SCHEMA), zero
    deduped, stats = _locked_micro_window(five)
    taker = pl.col(TAKER_RATIO).drop_nulls()
    top, mid, low = taker.max(), taker.median(), taker.min()
    hourly = (
        _micro_step(deduped).group_by("symbol", "_hour", maintain_order=True)
        .agg(
            _valid_value(OI_VALID).sum().cast(pl.UInt16).alias("n_valid"),
            pl.col("sum_open_interest_value").drop_nulls().last().alias("m5_oi_close"),
            pl.col("oi_step").drop_nulls().min().alias("m5_oi_min_step_chg"),
            taker.mean().alias("m5_taker_ratio_mean"),
            (taker.quantile(0.9, interpolation="linear") - taker.quantile(0.1, interpolation="linear")).alias("m5_taker_ratio_q90_q10"),
            (((top - mid) - (mid - low)) / (top - low + SKEW_EPS)).alias("m5_taker_ratio_skew_proxy"),
            pl.col("count_toptrader_long_short_ratio").drop_nulls().last().alias("m5_top_ls_acc_close"),
            pl.col("sum_toptrader_long_short_ratio").drop_nulls().last().alias("m5_top_ls_pos_close"),
            pl.col("count_long_short_ratio").drop_nulls().last().alias("m5_global_ls_acc_close"),
        )
        .filter(pl.col("n_valid") > 0)
    )
    below = int(hourly["n_valid"].lt(M5_MIN_SAMPLES).sum())
    hourly = (
        hourly.filter(pl.col("n_valid") >= M5_MIN_SAMPLES)
        .with_columns(pl.from_epoch(pl.col("_hour"), time_unit="ms").dt.replace_time_zone("UTC").alias("timestamp"))
        .select([pl.col(name).cast(MICRO_SCHEMA[name], strict=False) for name in MICRO_SCHEMA])
        .sort(KEY)
    )
    stats.update(n_hours=int(hourly.height), n_hours_below_min_samples=below)
    return hourly, {**zero, **stats}


def read_micro_hourly(reader: DataExtReader, *, start: datetime, end: datetime) -> tuple[pl.DataFrame, dict[str, int]]:
    """逐月读取原始 5m metrics 并做微结构小时聚合（:func:`aggregate_micro_hourly`），返回 ``(timestamp, symbol)`` 升序的小时表与累计统计。

    只返回窗口完整的小时：``[H:00, H:55]`` 整个落在 ``[start, end]`` 里（与 ``DataExtReader.metrics_hourly`` 同一规则）。
    ``end`` 不得超过 :data:`DEV_PANEL_END`；每个月读完先断言 ``create_time`` 的最大值早于 :data:`DEV_SEALED_FROM`。
    """
    end = dev_sealed_end(end)
    totals: dict[str, int] = dict.fromkeys(MICRO_STATS_KEYS, 0)
    parts: list[pl.DataFrame] = []
    for year, month in covered_months(start, end):
        low = max(start, datetime(year, month, 1, tzinfo=UTC))
        high = min(end, datetime(year, month, calendar.monthrange(year, month)[1], 23, tzinfo=UTC))
        if low > high:
            continue
        raw = reader.metrics_5m(start=low, end=high + HOUR - timedelta(milliseconds=1))
        if raw.height:
            newest = raw["create_time"].max()
            if newest is None or newest >= DEV_SEALED_FROM:
                raise ValueError(f"metrics_5m 读到了 {newest} 的记录：不早于封存起点 {DEV_SEALED_FROM.isoformat()}，封存被破坏")
        hourly, stats = aggregate_micro_hourly(raw)
        parts.append(hourly)
        totals = {key: totals[key] + int(stats[key]) for key in MICRO_STATS_KEYS}
    out = pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema=MICRO_SCHEMA)
    complete = (pl.col("timestamp") >= start) & (pl.col("timestamp") + timedelta(minutes=WINDOW_LAST_MINUTE) <= end)
    return out.filter(complete).sort(KEY), totals


def attach_aux(panel: pl.DataFrame, frame: pl.DataFrame, renames: Mapping[str, str], name: str) -> pl.DataFrame:
    """把一张 ``(symbol, timestamp)``（或带 ``open_time``）长表左连接到 ``panel`` 的主键上，按 ``renames`` ``{源列: 目标列}`` 改名。

    同一合约同一小时出现多行时拒绝（不做任何求和或取舍）；没有记录的键各列为 null，交给下游按缺失处理。
    """
    if "open_time" in frame.columns:
        frame = frame.rename({"open_time": "timestamp"})
    if frame.select(pl.struct(KEY).n_unique()).item() != frame.height:
        raise ValueError(f"{name} 里同一合约同一小时出现多行，无法一对一挂接")
    part = frame.select(
        "symbol", pl.col("timestamp").cast(AUX_SCHEMA["timestamp"]),
        *[pl.col(source).cast(pl.Float64, strict=False).alias(target) for source, target in renames.items()],
    )
    return panel.join(part, on=KEY, how="left")


def aux_coverage(frame: pl.DataFrame) -> dict[str, Any]:
    """扩展面板每一列的覆盖：非空行数与第一个非空行的小时（只汇报）。"""
    present = {name: pl.col(name).is_not_null() for name in AUX_VALUE_COLUMNS}
    counts = frame.select([flag.sum().alias(name) for name, flag in present.items()]).row(0)
    firsts = frame.select([pl.col("timestamp").filter(flag).min().alias(name) for name, flag in present.items()]).row(0)
    return {
        name: {"n_non_null": int(count), "first": first}
        for name, count, first in zip(AUX_VALUE_COLUMNS, counts, firsts, strict=True)
    }


def aux_glob(folder: Path | str) -> str:
    """``aux_panel/`` 分区的 glob（``<folder>/year=*/month=*/*.parquet``）。"""
    return f"{Path(folder).resolve().as_posix()}/year=*/month=*/*.parquet"


def build_p13a_dev_panels(
    data_ext: Path | str, out_dir: Path | str, *, start: datetime = PANEL_START, end: datetime | None = None,
) -> dict[str, Any]:
    """阶段十三-A：把 ``data_ext/`` 只读导出成开发验证池的两套面板（规格书 2.2），返回审计字典。

    * ``panel/``：与阶段十二-B 同构的永续 1H 面板（同一套因果 ``volume > 0`` 过滤、``_OLD`` 断层改名、标记价与资金费挂接）；
    * ``aux_panel/``：以 ``panel/`` 的 ``(symbol, timestamp)`` 为主键的扩展特征面板——溢价指数 K 线（``high / low / close``）、指数价格
      收盘价与 5m metrics 的小时微结构聚合（:func:`aggregate_micro_hourly``），同一套断层改名；没有记录的键留 null；
    * 右端 ``end`` 缺省 :data:`DEV_PANEL_END`（2026-05-31 23:00 UTC），不得超过；两套面板落盘前后都断言
      ``max(timestamp) < DEV_SEALED_FROM``；导出目录里原有的两个子目录先清掉再写，绝不覆盖 ``data/`` 或 ``data_ext/``。
    """
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = dev_sealed_end(end)
    if end < start:
        raise ValueError("读取右端不能早于起点")
    root, out = Path(data_ext), Path(out_dir)
    for guarded in (root.resolve(), *([Path("data").resolve() / name for name in ("", "panel", "spot_panel", "metrics_panel")])):
        if out.resolve() == guarded:
            raise ValueError(f"导出目录不能是数据目录 {out.as_posix()}：面板只写到一个新的输出目录，不覆盖 data/ 或 data_ext/")
    started = time.perf_counter()
    reader = DataExtReader(root)
    spot_raw = read_klines(reader, "spot_klines_1h", start=start, end=end, columns=SPOT_COLUMNS)
    breaks = reuse_breaks(price_jumps(spot_raw))
    detected = sorted(set(breaks["symbol"].to_list()))
    if not set(detected) <= KNOWN_REUSE_SYMBOLS:
        raise ValueError(f"检测到质量报告没有点名的现货同名复用 / 面值变更断层 {sorted(set(detected) - KNOWN_REUSE_SYMBOLS)}，请先逐个核对再决定是否拆分")
    del spot_raw
    klines = read_klines(reader, "um_klines_1h", start=start, end=end, columns=PERP_SOURCE_COLUMNS)
    kept, frozen = drop_frozen_rows(klines)
    frozen.pop("by_symbol")
    perp_breaks = _rename_break_symbols(breaks, ":USDT")
    mark = read_klines(reader, "um_mark_price_1h", start=start, end=end, columns=MARK_COLUMNS)
    funding = reader.funding(start=start, end=funding_read_end(end), columns=list(FUNDING_COLUMNS))
    n_sealed = int(funding.filter(pl.col("calc_time") > funding_read_end(end)).height)
    if n_sealed:
        raise RuntimeError(f"资金费结算表读到了 {n_sealed} 条读取右端之后的结算记录，封存被破坏")
    perp_panel = assemble_kept_panel(kept, mark, funding, perp_breaks)
    frozen["n_symbols"] = int(klines["symbol"].n_unique())
    del klines, kept, mark, funding
    premium = split_reuse(read_klines(reader, "um_premium_index_1h", start=start, end=end, columns=PREMIUM_COLUMNS), perp_breaks, symbol_col="symbol", time_col="open_time")
    index = split_reuse(read_klines(reader, "um_index_price_1h", start=start, end=end, columns=INDEX_COLUMNS), perp_breaks, symbol_col="symbol", time_col="open_time")
    micro, micro_stats = read_micro_hourly(reader, start=start, end=end)
    micro = split_reuse(micro, perp_breaks, symbol_col="symbol", time_col="timestamp")
    aux_panel = attach_aux(perp_panel.select(KEY), premium, {"close": "premium_close", "high": "premium_high", "low": "premium_low"}, "溢价指数 K 线")
    aux_panel = attach_aux(aux_panel, index, {"close": "index_close"}, "指数价格 K 线")
    aux_panel = attach_aux(aux_panel, micro, {name: name for name in MICRO_COLUMNS}, "5m metrics 小时聚合")
    del premium, index, micro
    seal: dict[str, Any] = {}
    for name, frame in (("perp", perp_panel), ("aux", aux_panel)):
        assert_dev_sealed(frame, f"{name} 面板")
        first, last = frame["timestamp"].min(), frame["timestamp"].max()
        outside = int(frame.filter((pl.col("timestamp") > end) | (pl.col("timestamp") < start)).height)
        if first is None or last is None or first < start or last > end or outside:
            raise RuntimeError(f"{name} 面板的时间范围 {first} ~ {last} 越出导出窗口 [{start}, {end}]（窗口外 {outside} 行，封存被破坏）")
        seal[name] = {"n_rows": int(frame.height), "n_symbols": int(frame["symbol"].n_unique()), "first": first, "last": last, "n_rows_outside_window": outside}
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "data_ext": root.as_posix(), "out_dir": out.as_posix(),
        "window": {"start": start.isoformat(), "end": end.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "conventions": {
            "zombie_rows": "永续成交 K 线逐行 volume > 0（只读该行自身）；被剔除的行即缺线（与阶段十二-B 同一规则）",
            "funding": "每条结算按自身 calc_time 向下取整到所在 UTC 小时挂到 funding_rate，非结算小时 0.0",
            "reuse_break": f"现货跨 >= {REUSE_MIN_GAP_HOURS} 小时缺口后收盘价向上跳变 > {JUMP_UP:g} 倍：缺口前改名为 <BASE>{OLD_SUFFIX}/USDT，同基础资产的永续、溢价指数、指数价格与 metrics 一并改名",
            "aux_keys": "aux_panel 以 panel 的 (symbol, timestamp) 为主键左连接；没有记录的键留 null（premium / index / metrics 缺失即缺失，不填补）",
            "micro": (
                f"5m metrics 按锁定的 1H 规则取 [H:00, H:55] 的样本并按 (symbol, create_time) 去重；有效 5m 记录数 < {M5_MIN_SAMPLES} 的小时微结构字段为 null；"
                "m5_oi_min_step_chg 只在相邻两条有效记录恰好相隔 5 分钟时计算；分位数取线性插值"
            ),
        },
        "frozen_rows": frozen,
        "reuse_breaks": {
            "n_breaks": int(breaks.height), "breaks": _rows(breaks),
            "renamed_before_break": sorted({old_symbol(symbol) for symbol in breaks["symbol"].to_list()}),
        },
        "seal": {**_jsonable(seal), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "micro_5m": micro_stats,
    }
    for name in P13_SUBDIRS:
        if (out / name).exists():
            shutil.rmtree(out / name)
    audit["partitions"] = {
        "panel": write_monthly(perp_panel, out / "panel", file_name="data.parquet"),
        "aux_panel": write_monthly(aux_panel, out / "aux_panel", file_name=AUX_FILE),
    }
    audit["aux_coverage"] = aux_coverage(aux_panel)
    del perp_panel, aux_panel
    read_back = {
        "perp": read_panel(out / "panel", start=start, end=end).height,
        "aux": int(pl.scan_parquet(aux_glob(out / "aux_panel")).select(pl.len()).collect().item()),
    }
    if read_back["perp"] != sum(audit["partitions"]["panel"].values()) or read_back["aux"] != sum(audit["partitions"]["aux_panel"].values()):
        raise RuntimeError(f"读回的行数与写出的行数不一致：{read_back}")
    assert_dev_sealed(pl.scan_parquet(aux_glob(out / "aux_panel")).select("timestamp").collect(), "读回的 aux 面板")
    audit["read_back_rows"] = read_back
    audit["elapsed_sec"] = time.perf_counter() - started
    return _jsonable(audit)


__all__ = [
    "AUX_FILE", "AUX_SCHEMA", "AUX_VALUE_COLUMNS", "DEV_PANEL_END", "DEV_SEALED_FROM", "KNOWN_REUSE_SYMBOLS", "MICRO_COLUMNS", "M5_MIN_SAMPLES",
    "OLD_SUFFIX", "OVERLAP_START", "P13_SUBDIRS", "PANEL_END", "PANEL_START", "SEALED_FROM",
    "aggregate_micro_hourly", "assert_dev_sealed", "assemble_kept_panel",
    "assemble_perp_panel",
    "attach_aux", "attach_funding", "attach_mark", "aux_coverage", "aux_glob", "build_panels", "build_p13a_dev_panels",
    "build_revision_variants", "covered_months", "dev_sealed_end", "drop_frozen_rows",
    "engine_valid_row", "funding_read_end",
    "multiplier_check", "old_symbol", "overlap_audit", "price_jumps", "read_klines", "read_metrics", "read_micro_hourly", "reuse_breaks",
    "save_audit", "sealed_end",
    "split_reuse", "to_perp_panel", "to_spot_panel", "write_monthly",
]
