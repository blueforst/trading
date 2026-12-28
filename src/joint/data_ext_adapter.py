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

阶段二十三：纯开发窗 T3_ASVOL 参照面板 + Batch 2 开发特征面板（docs/PHASE23_REGISTER.md 第 3.5 节、口径 K10）
----------------------------------------------------------------------------------------------
:func:`build_p23_dev_t3_panels` 用 :func:`build_panels` 的同一段导出代码只导出 ``2022-11-01 ~ 2026-05-31 23:00 UTC`` 的三套面板
（给唯一一场物理止于开发窗的 ``p23_ref_t3_dev`` 用，合规恢复 G2 第 5 项的相关性判定）；:func:`build_p23_dev_batch2_panel` 在
Batch 2 发布完整性核验通过之后，把逐币种溢价衍生特征（对齐开发面板的 ``(symbol, timestamp)``）与市场级 A 类特征（小时轴）导出成
两份只读 Parquet。全部落盘前后都断言 ``max(timestamp) < DEV_SEALED_FROM``；``outputs/p13a_dev_panels/`` 只读、一个字节都不改写。
入口脚本 ``scripts/build_p23_dev_panels.py``；独立 AI 线只读导出结果，自己不碰 ``data_ext``。
"""
from __future__ import annotations

import calendar
import hashlib
import json
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..carry.spot_data import SPOT_SCHEMA, pair_candidates, read_spot_panel
from ..config import DEV_SEALED_FROM, assert_sealed, parse_utc
from ..config import sealed_end as config_sealed_end  # 本模块另有阶段十二-B 的单参数 sealed_end(end)：通用版用别名，避免同名遮蔽
from ..data.panel_builder import PANEL_SCHEMA, read_panel
from ..data_ext import batch2 as b2  # 阶段二十三：Batch 2 的发布核验、常量与已审计的特征函数（本模块仍是全仓库唯一允许导入 src.data_ext 的模块）
from ..data_ext import batch2_audit as b2a
from ..data_ext import batch2_reference as b2r
from ..data_ext import batch3 as b3  # 阶段二十九：Batch 3 的发布核验、读回与常量（本模块仍是全仓库唯一允许导入 src.data_ext 的模块）
from ..data_ext import batch3_features as b3f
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
    dev_window: bool = False,
) -> dict[str, Any]:
    """导出三套面板到 ``out_dir``（``panel/``、``spot_panel/``、``metrics_panel/``），返回 ``adapter_audit.json`` 的内容。

    ``orig_data`` 给出现有数据根目录（如 ``data``）时另做重叠窗核验。右端 ``end`` 不得超过封存起点；导出目录里原有的三套面板子目录
    会先清掉再写（面板只写到 ``outputs/`` 一类的不入库目录，绝不覆盖现有数据）。

    ``dev_window=True``（阶段二十三，默认关闭）：右端改按开发与内部验证池硬截（:func:`dev_sealed_end`，不得超过 ``2026-05-31 23:00 UTC``），
    三套面板落盘前另断言 ``max(timestamp) < DEV_SEALED_FROM``；关闭时逐行走阶段十二-B 的原路径。
    """
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = dev_sealed_end(end) if dev_window else sealed_end(end)
    root, out = Path(data_ext), Path(out_dir)
    data_root = Path(orig_data).resolve() if orig_data is not None else Path("data").resolve()
    for guarded in (root.resolve(), *([data_root / name for name in ("", "panel", "spot_panel", "metrics_panel")])):
        if out.resolve() == guarded:
            raise ValueError(f"导出目录不能是数据目录 {out.as_posix()}：面板只写到一个新的输出目录，不覆盖 data/ 或 data_ext/")
    started = time.perf_counter()
    reader = DataExtReader(root)
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "data_ext": root.as_posix(), "out_dir": out.as_posix(),
        "window": {"start": start.isoformat(), "end": end.isoformat(), "sealed_from": (DEV_SEALED_FROM if dev_window else SEALED_FROM).isoformat()},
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
        if dev_window:  # 阶段二十三：开发窗面板落盘前的逐表断言（关闭时这一行不存在）
            assert_dev_sealed(frame, f"{name} 面板")
        seal[name] = {"n_rows": int(frame.height), "n_symbols": int(frame[symbol_col].n_unique()), "first": first, "last": last, "n_rows_outside_window": outside}
    audit["seal"] = {**_jsonable(seal), "sealed_from": (DEV_SEALED_FROM if dev_window else SEALED_FROM).isoformat(), "sealed_rows_read": n_sealed}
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


# --------------------------------------------------------------------------------------
# 阶段十五-B：开发期原始 5 分钟时间网格（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 3.1）
# --------------------------------------------------------------------------------------
GRID_SUBDIR = "grid"
GRID_FILE = "grid.parquet"
GRID_SLOT_MS = 300_000  # 一个网格槽位 = 5 分钟
GRID_SLOTS_PER_HOUR = 12
GRID_MIN_VALID_OI = 6  # 某小时有效 OI 记录不足它：该小时全部 12 槽的掩码置 0
OI_CONTRACTS = "sum_open_interest"  # dlog_oi_5m 用张数 OI（与「有效记录」判据同一列）
TOPTRADER_POSITION = "sum_toptrader_long_short_ratio"
GRID_VALUE_COLUMNS: tuple[str, ...] = ("dlog_oi_5m", "log_taker_5m", "log_ls_div_5m", "dlog_top_pos_5m")
GRID_MASK_COLUMNS: tuple[str, ...] = ("mask_dlog_oi_5m", "mask_log_taker_5m", "mask_log_ls_div_5m", "mask_dlog_top_pos_5m")
GRID_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"),
    **{name: pl.Float32 for name in GRID_VALUE_COLUMNS}, **{name: pl.UInt8 for name in GRID_MASK_COLUMNS},
}
GRID_STATS_KEYS: tuple[str, ...] = (
    "n_rows_read", "n_raw_rows", "n_off_grid", "n_duplicates_removed", "n_hours_below_min_oi", "n_valid_oi_in_hours_below_min_oi",
    "n_rows_outside_kept_panel", "n_rows_all_masked", "n_rows",
)


def _epoch_ms(value: datetime) -> int:
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def grid_from_metrics(
    five: pl.DataFrame, *, first_slot: datetime | None = None, kept_hours: pl.DataFrame | None = None, breaks: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """原始 5 分钟 metrics 行 → 严格 5 分钟时间网格的长表（规格书 3.1）与统计；输入输出都是现成的 DataFrame，单测直接喂合成数据。

    1. **非整 5 分钟槽位单独计数并剔除**：只认 ``create_time`` 恰好落在 5 分钟边界上的行（``ts_5m`` 那种向下取整的吸附一律不用）；
    2. **按 ``(symbol, create_time) 去重**：保留有效列更多、且靠后（先文件日期、后文件内行号）的那一行，与锁定的 1H 聚合同一规则；
       有效值 = 有限且 > 0，无效的指标一律记 null；
    3. **四个数值通道与各自的有效掩码**（共 8 列）：

       * ``dlog_oi_5m`` / ``dlog_top_pos_5m``：只在相邻两条记录恰好相隔 5 分钟、且两次取值都有效时算 ``log(x[k] / x[k-1])``
         （任何缺口之后的第一条记录没有值，绝不跨缺口差分）；
       * ``log_taker_5m = log(sum_taker_long_short_vol_ratio)``；``log_ls_div_5m = log(count_toptrader_long_short_ratio / count_long_short_ratio)``；

    4. **小时屏蔽**：某合约某小时的有效 OI 记录（``sum_open_interest`` 有限且 > 0）不足 :data:`GRID_MIN_VALID_OI` 条时，
       该小时全部槽的四个掩码置 0、数值记 null；
    5. ``kept_hours``（``symbol`` / ``timestamp`` 小时键，永续成交 K 线逐行 ``volume > 0`` 过滤后的键）给出时只保留落在这些小时里的行
       （沿用既有合约生命周期规则），``breaks`` 给出时按 :func:`split_reuse` 把断层之前的行改名 ``<BASE>_OLD``；
    6. 四个掩码全为 0 的行不出行（读回时就是全零槽位）。

    ``first_slot`` 给出时，早于它的行只用来给第一条在窗记录提供「前一条记录」（逐月读取时衔接上一月的最后一个槽），
    不进入任何计数、也不出现在输出里。输出列见 :data:`GRID_SCHEMA`，按 ``(timestamp, symbol)`` 升序；数值 Float32、掩码 UInt8（0 / 1）。
    """
    stats: dict[str, Any] = dict.fromkeys(GRID_STATS_KEYS, 0)
    if five.height == 0:
        return pl.DataFrame(schema=GRID_SCHEMA), stats
    ms = pl.col("create_time").dt.replace_time_zone(None).cast(pl.Int64)
    on_grid = (ms % GRID_SLOT_MS == 0).fill_null(False)
    inside = pl.lit(True) if first_slot is None else (ms >= _epoch_ms(first_slot))
    stats["n_raw_rows"] = int(five.height) if first_slot is None else int(five.select(inside.sum()).item())
    stats["n_off_grid"] = int(five.select((inside & ~on_grid).sum()).item())
    masked = [pl.when(_valid_value(name)).then(pl.col(name)).alias(name) for name in METRIC_COLUMNS]
    marked = five.filter(on_grid).select("symbol", "file_day", "row_in_file", ms.alias("_ms"), inside.alias("_in"), *masked).with_columns(
        pl.sum_horizontal([_valid_value(name).cast(pl.Int32) for name in METRIC_COLUMNS]).alias("_n_valid")
    )
    ordered = marked.sort(["symbol", "_ms", "_n_valid", "file_day", "row_in_file"])
    deduped = ordered.unique(subset=["symbol", "_ms"], keep="last", maintain_order=True)
    stats["n_duplicates_removed"] = int(ordered.select(pl.col("_in").sum()).item()) - int(deduped.select(pl.col("_in").sum()).item())
    deduped = deduped.with_columns((pl.col("_ms") - pl.col("_ms") % HOUR_MS).alias("_hour"))
    per_hour = deduped.filter(pl.col("_in")).group_by("symbol", "_hour", maintain_order=True).agg(
        _valid_value(OI_CONTRACTS).sum().cast(pl.Int32).alias("n")
    )
    below = per_hour.filter(pl.col("n") < GRID_MIN_VALID_OI)
    stats["n_hours_below_min_oi"] = int(below.height)
    stats["n_valid_oi_in_hours_below_min_oi"] = int(below["n"].sum()) if below.height else 0  # 这些小时里的有效 OI 记录数（每小时 < 6 条）
    prev_ms = pl.col("_ms").shift(1).over("symbol")
    adjacent = ((pl.col("_ms") - prev_ms) == GRID_SLOT_MS).fill_null(False)

    def step(name: str) -> tuple[pl.Expr, pl.Expr]:
        valid = _valid_value(name)
        ok = adjacent & valid & valid.shift(1).over("symbol").fill_null(False)
        return pl.when(ok).then((pl.col(name) / pl.col(name).shift(1).over("symbol")).log()).otherwise(None), ok

    oi_valid = _valid_value(OI_CONTRACTS)
    taker_ok = _valid_value(TAKER_RATIO)
    accounts_ok = _valid_value("count_toptrader_long_short_ratio") & _valid_value("count_long_short_ratio")
    channels: dict[str, tuple[pl.Expr, pl.Expr]] = {
        "dlog_oi_5m": step(OI_CONTRACTS),
        "log_taker_5m": (pl.when(taker_ok).then(pl.col(TAKER_RATIO).log()).otherwise(None), taker_ok),
        "log_ls_div_5m": (
            pl.when(accounts_ok).then((pl.col("count_toptrader_long_short_ratio") / pl.col("count_long_short_ratio")).log()).otherwise(None),
            accounts_ok,
        ),
        "dlog_top_pos_5m": step(TOPTRADER_POSITION),
    }
    width = len(channels)
    hour_ok = (oi_valid.sum().over(["symbol", "_hour"]) >= GRID_MIN_VALID_OI).fill_null(False)
    grid = deduped.with_columns(
        pl.from_epoch(pl.col("_ms"), time_unit="ms").cast(GRID_SCHEMA["timestamp"]).alias("timestamp"), hour_ok.alias("_hour_ok"),
        *[value.alias(name) for name, (value, _) in channels.items()],
        *[ok.fill_null(False).alias(f"_ok_{k}") for k, (_, ok) in enumerate(channels.values())],
    ).filter(pl.col("_in"))
    grid = grid.with_columns(*[(pl.col(f"_ok_{k}") & pl.col("_hour_ok")).alias(f"_ok_{k}") for k in range(width)])
    grid = grid.with_columns(*[pl.when(pl.col(f"_ok_{k}")).then(pl.col(name)).otherwise(None).alias(name) for k, name in enumerate(channels)])
    if breaks is not None and breaks.height:  # 先改名再做生命周期过滤：保留键里的旧序列同样已改名
        grid = split_reuse(grid, breaks, symbol_col="symbol", time_col="timestamp")
    if kept_hours is not None:  # 合约生命周期：只保留永续成交 K 线逐行 volume > 0 的小时（与 panel / aux_panel 同一键）
        keys = kept_hours.select("symbol", pl.col("timestamp").cast(GRID_SCHEMA["timestamp"]).alias("_hour_ts")).unique()
        grid = grid.with_columns(pl.from_epoch(pl.col("_hour"), time_unit="ms").cast(GRID_SCHEMA["timestamp"]).alias("_hour_ts"))
        stats["n_rows_outside_kept_panel"] = int(grid.height - grid.join(keys, on=["symbol", "_hour_ts"], how="semi").height)
        grid = grid.join(keys, on=["symbol", "_hour_ts"], how="semi")
    keep = pl.any_horizontal([pl.col(f"_ok_{k}") for k in range(width)])
    stats["n_rows_all_masked"] = int(grid.select((~keep).sum()).item())
    grid = grid.filter(keep)
    out = grid.select(
        "symbol", pl.col("timestamp").cast(GRID_SCHEMA["timestamp"]),
        *[pl.col(name).cast(pl.Float32, strict=False) for name in GRID_VALUE_COLUMNS],
        *[pl.col(f"_ok_{k}").cast(pl.UInt8).alias(mask) for k, mask in enumerate(GRID_MASK_COLUMNS)],
    ).sort(["timestamp", "symbol"])
    stats["n_rows"], stats["n_symbols"] = int(out.height), int(out["symbol"].n_unique())
    stats["channels"] = {
        name: {"n_valid": int(out[mask].sum()), "first": out.select(pl.col("timestamp").filter(pl.col(mask) == 1).min()).item()}
        for name, mask in zip(GRID_VALUE_COLUMNS, GRID_MASK_COLUMNS, strict=True)
    }
    return out, stats


def _seal_grid(folder: Path, *, start: datetime, last_slot: datetime, partitions: dict[str, int], n_rows: int) -> dict[str, Any]:
    """读回已写出的网格分区：行数对得上、时间范围落在 ``[start, last_slot]`` 里、``max(timestamp) < DEV_SEALED_FROM``。"""
    frame = pl.scan_parquet(f"{folder.resolve().as_posix()}/year=*/month=*/{GRID_FILE}")
    row = frame.select(
        pl.len().alias("n_rows"), pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"),
        pl.col("symbol").n_unique().alias("n_symbols"), ((pl.col("timestamp") < start) | (pl.col("timestamp") > last_slot)).sum().alias("n_rows_outside_window"),
    ).collect()
    seal = {
        "n_rows": int(row["n_rows"].item()), "first": row["first"].item(), "last": row["last"].item(), "n_symbols": int(row["n_symbols"].item()),
        "n_rows_outside_window": int(row["n_rows_outside_window"].item()),
    }
    assert_dev_sealed(frame.select("timestamp").collect(), "读回的 5 分钟网格")
    if seal["n_rows"] != sum(partitions.values()) or seal["n_rows"] != n_rows or seal["n_rows_outside_window"] or seal["first"] < start:
        raise RuntimeError(f"读回的 5 分钟网格与写出的不一致：{seal}，分区合计 {sum(partitions.values())} 行、逐月统计 {n_rows} 行")
    return seal


def build_p15_5m_grid(
    data_ext: Path | str, out_dir: Path | str, *, start: datetime = PANEL_START, end: datetime | None = None,
) -> dict[str, Any]:
    """阶段十五-B：把 ``data_ext/`` 的原始 5 分钟 metrics 只读导出成开发期严格 5 分钟时间网格（规格书 3.1），返回审计字典。

    * 直接从 ``metrics_5m`` 构建（:func:`grid_from_metrics`），**绝不把小时表复制 12 次充数**；逐月读取、逐月落盘，每月多读上一月的
      最后一个槽只用来衔接相邻差分，不进入任何计数与输出；
    * 合约生命周期与 ``_OLD`` 断层拆分沿用阶段十二-B / 十三-A 的规则：只保留永续成交 K 线逐行 ``volume > 0`` 的小时，现货跨缺口向上
      跳变的断层之前改名 ``<BASE>_OLD``；
    * 右端 ``end`` 缺省 :data:`DEV_PANEL_END`（2026-05-31 23:00 UTC，网格的最后一个槽是它所在小时的 23:55），不得超过；每月读完先断言
      ``create_time`` 的最大值早于 :data:`DEV_SEALED_FROM`，全部月份写完、读回核验通过后才把临时目录换成正式目录；
    * 落盘 ``<out_dir>/grid/year=*/month=*/grid.parquet``（``(timestamp, symbol)`` 升序），绝不覆盖 ``data/`` 或 ``data_ext/``。
    """
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = dev_sealed_end(end)
    if end < start or end.minute or end.second or end.microsecond:
        raise ValueError(f"读取右端必须是不早于起点的整点时刻，得到 {end.isoformat()}")
    root, out = Path(data_ext), Path(out_dir)
    for guarded in (root.resolve(), *([Path("data").resolve() / name for name in ("", "panel", "spot_panel", "metrics_panel")])):
        if out.resolve() == guarded:
            raise ValueError(f"导出目录不能是数据目录 {out.as_posix()}：网格只写到一个新的输出目录，不覆盖 data/ 或 data_ext/")
    started = time.perf_counter()
    reader = DataExtReader(root)
    spot_raw = read_klines(reader, "spot_klines_1h", start=start, end=end, columns=SPOT_COLUMNS)
    breaks = reuse_breaks(price_jumps(spot_raw))
    detected = sorted(set(breaks["symbol"].to_list()))
    if not set(detected) <= KNOWN_REUSE_SYMBOLS:
        raise ValueError(f"检测到质量报告没有点名的现货同名复用 / 面值变更断层 {sorted(set(detected) - KNOWN_REUSE_SYMBOLS)}，请先逐个核对再决定是否拆分")
    del spot_raw
    perp_breaks = _rename_break_symbols(breaks, ":USDT")
    kept, frozen = drop_frozen_rows(read_klines(reader, "um_klines_1h", start=start, end=end, columns=PERP_SOURCE_COLUMNS))
    kept_hours = (
        split_reuse(kept.select("symbol", "open_time"), perp_breaks, symbol_col="symbol", time_col="open_time")
        .rename({"open_time": "timestamp"}).with_columns(pl.col("timestamp").cast(GRID_SCHEMA["timestamp"]))
    )
    frozen.pop("by_symbol")
    del kept
    last_slot = end + timedelta(minutes=5 * (GRID_SLOTS_PER_HOUR - 1))
    totals: dict[str, int] = dict.fromkeys(GRID_STATS_KEYS, 0)
    channels: dict[str, dict[str, Any]] = {}
    partitions: dict[str, int] = {}
    staging = out / f"{GRID_SUBDIR}.writing"
    if staging.exists():
        shutil.rmtree(staging)
    for year, month in covered_months(start, last_slot):
        low = max(start, datetime(year, month, 1, tzinfo=UTC))
        high = min(last_slot, datetime(year, month, calendar.monthrange(year, month)[1], 23, 55, tzinfo=UTC))
        if low > high:
            continue
        raw = reader.metrics_5m(start=low - timedelta(milliseconds=GRID_SLOT_MS), end=high)  # 多读上一月的最后一个槽：只衔接相邻差分
        if raw.height:
            newest = raw["create_time"].max()
            if newest is None or newest >= DEV_SEALED_FROM:
                raise ValueError(f"metrics_5m 读到了 {newest} 的记录：不早于封存起点 {DEV_SEALED_FROM.isoformat()}，封存被破坏")
        n_read = int(raw.height)
        in_month = kept_hours.filter((pl.col("timestamp") >= low.replace(minute=0)) & (pl.col("timestamp") <= high.replace(minute=0)))
        grid, stats = grid_from_metrics(raw, first_slot=low, kept_hours=in_month, breaks=perp_breaks)
        del raw, in_month
        assert_dev_sealed(grid, f"{year}-{month:02d} 的 5 分钟网格")
        stats["n_rows_read"] = n_read
        totals = {key: totals[key] + int(stats[key]) for key in GRID_STATS_KEYS}
        for name, item in stats.get("channels", {}).items():  # 没有任何记录的月份没有 channels
            block = channels.setdefault(name, {"n_valid": 0, "first": None})
            block["n_valid"] += int(item["n_valid"])
            if item["first"] is not None and (block["first"] is None or item["first"] < block["first"]):
                block["first"] = item["first"]
        partitions.update(write_monthly(grid, staging, file_name=GRID_FILE))
        del grid
    if not partitions:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(f"窗口 [{start.isoformat()}, {last_slot.isoformat()}] 里没有任何可导出的 5 分钟网格记录")
    seal = _seal_grid(staging, start=start, last_slot=last_slot, partitions=partitions, n_rows=totals["n_rows"])
    if (out / GRID_SUBDIR).exists():
        shutil.rmtree(out / GRID_SUBDIR)
    staging.replace(out / GRID_SUBDIR)
    kept_times = kept_hours.select(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last")).row(0)
    audit: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "data_ext": root.as_posix(), "out_dir": out.as_posix(), "smoke": False,
        "window": {"start": start.isoformat(), "end": end.isoformat(), "last_slot": last_slot.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "conventions": {
            "grid": "只认 create_time 恰好落在 5 分钟边界上的行；非整 5 分钟的槽位单独计数并剔除，绝不就近吸附（不用向下取整的 ts_5m）",
            "dedup": "按 (symbol, create_time) 去重：保留有效列更多、且靠后（先文件日期、后文件内行号）的那一行；有效值 = 有限且 > 0",
            "diff": "dlog_oi_5m / dlog_top_pos_5m 只在相邻两条记录恰好相隔 5 分钟且两次都有效时计算 log(x[k] / x[k-1])；缺口之后的第一条记录没有值",
            "hour_mask": f"某合约某小时的有效 OI 记录（sum_open_interest 有限且 > 0）不足 {GRID_MIN_VALID_OI} 条：该小时全部槽的四个掩码置 0",
            "channels": "dlog_oi_5m = log(sum_open_interest[k] / sum_open_interest[k-1])（张数 OI）；log_taker_5m = log(sum_taker_long_short_vol_ratio)；"
                        "log_ls_div_5m = log(count_toptrader_long_short_ratio / count_long_short_ratio)；dlog_top_pos_5m 同 dlog_oi_5m 的相邻规则",
            "lifecycle": "只保留永续成交 K 线逐行 volume > 0 的小时（与 panel / aux_panel 同一键）；四个掩码全为 0 的行不出行，读回时就是全零槽位",
            "reuse_break": f"现货跨 >= {REUSE_MIN_GAP_HOURS} 小时缺口后收盘价向上跳变 > {JUMP_UP:g} 倍：缺口前改名为 <BASE>{OLD_SUFFIX}/USDT",
            "storage": "按月分区 grid/year=*/month=*/grid.parquet；(timestamp, symbol) 升序；数值 Float32、掩码 UInt8（0 / 1）",
        },
        "frozen_rows": frozen,
        "reuse_breaks": {
            "n_breaks": int(breaks.height), "breaks": _rows(breaks), "renamed_before_break": sorted({old_symbol(symbol) for symbol in breaks["symbol"].to_list()}),
        },
        "kept_hours": {"n_rows": int(kept_hours.height), "n_symbols": int(kept_hours["symbol"].n_unique()), "first": kept_times[0], "last": kept_times[1]},
        "grid": {**totals, "channels": channels, "seal": {**_jsonable(seal), "sealed_from": DEV_SEALED_FROM.isoformat()}},
        "partitions": partitions,
        "elapsed_sec": time.perf_counter() - started,
    }
    return _jsonable(audit)


def smoke_p15_5m_grid(out_dir: Path | str) -> dict[str, Any]:
    """``--smoke-test``：合成 3 个合约两天的 5 分钟 metrics（含非整点槽位、重复行、缺槽与不足 6 条有效 OI 的小时）走同一套
    纯函数与落盘 / 读回断言，只写 ``outputs/``，不读 ``data_ext/``、不写 ``reports/``。"""
    start, day = datetime(2024, 3, 1, tzinfo=UTC), timedelta(milliseconds=GRID_SLOT_MS)
    symbols = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")
    rows: list[dict[str, Any]] = []
    for k in range(2 * 24 * GRID_SLOTS_PER_HOUR):
        stamp = start + k * day
        for j, symbol in enumerate(symbols):
            if symbol == symbols[1] and stamp.hour == 5 and stamp.minute // 5 < 3:  # 缺 3 个槽：缺口之后的第一条记录没有差分
                continue
            if symbol == symbols[2] and stamp.hour == 9 and stamp.minute // 5 >= 4:  # 该小时只有 4 条有效 OI：整小时屏蔽
                continue
            rows.append({
                "symbol": symbol, "create_time": stamp, "file_day": stamp.date(), "row_in_file": 2 * k,
                "sum_open_interest": 1_000.0 + 10.0 * j + k, "sum_open_interest_value": 50_000.0 + k,
                "count_toptrader_long_short_ratio": 1.5 + 0.01 * j, "sum_toptrader_long_short_ratio": 1.1 + 0.002 * (k % 50),
                "count_long_short_ratio": 0.9 + 0.01 * j, "sum_taker_long_short_vol_ratio": 1.05 + 0.01 * (k % 20),
            })
            if k == 3:  # 重复行（同一 symbol, create_time；有效列更少、靠前，应被去重掉）与一个非整 5 分钟的槽位（应被剔除）
                rows.append({**rows[-1], "sum_open_interest": None, "sum_open_interest_value": None})
                rows.append({**rows[-1], "create_time": stamp + timedelta(minutes=2, seconds=30), "sum_open_interest": 5.0, "sum_open_interest_value": 5.0})
    frame = pl.DataFrame(
        rows, schema={"symbol": pl.String, "create_time": GRID_SCHEMA["timestamp"], "file_day": pl.Date, "row_in_file": pl.Int32, **{name: pl.Float64 for name in METRIC_COLUMNS}}
    ).sort(["symbol", "create_time"])
    hours = [start + timedelta(hours=h) for h in range(48)]
    kept_hours = pl.DataFrame({
        "symbol": [symbols[0]] * 48 + [symbols[1]] * 48 + [symbols[2]] * 47, "timestamp": hours * 2 + hours[:47],  # CCC 的最后一个小时不在保留键里
    }).with_columns(pl.col("timestamp").cast(GRID_SCHEMA["timestamp"]))
    breaks = pl.DataFrame({"symbol": [symbols[0]], "open_time": [start + timedelta(hours=30)]}).with_columns(pl.col("open_time").cast(GRID_SCHEMA["timestamp"]))
    kept_hours = split_reuse(kept_hours, breaks, symbol_col="symbol", time_col="timestamp")
    out = Path(out_dir)
    staging = out / f"{GRID_SUBDIR}.writing"
    if staging.exists():
        shutil.rmtree(staging)
    grid, stats = grid_from_metrics(frame, kept_hours=kept_hours, breaks=breaks)
    partitions = write_monthly(grid, staging, file_name=GRID_FILE)
    stats["n_rows_read"] = int(frame.height)
    last_slot = start + timedelta(days=2) - timedelta(minutes=5)
    seal = _seal_grid(staging, start=start, last_slot=last_slot, partitions=partitions, n_rows=stats["n_rows"])
    if (out / GRID_SUBDIR).exists():
        shutil.rmtree(out / GRID_SUBDIR)
    staging.replace(out / GRID_SUBDIR)
    return _jsonable({
        "smoke": True, "out_dir": out.as_posix(), "window": {"start": start.isoformat(), "end": (last_slot - timedelta(minutes=55)).isoformat()},
        "grid": {**stats, "seal": seal}, "partitions": partitions,
        "n_rows_renamed_old": int(grid.filter(pl.col("symbol") == "AAA_OLD/USDT:USDT").height),
    })


# --------------------------------------------------------------------------------------
# 阶段二十三：纯开发窗 T3_ASVOL 参照的三套面板 + Batch 2 开发特征面板（docs/PHASE23_REGISTER.md 第 3.5 节与口径 K10）
# --------------------------------------------------------------------------------------
T3_DEV_START = datetime(2022, 11, 1, tzinfo=UTC)  # p23_ref_t3_dev 的面板读取起点（与 p9_ctrl_t3_acct_svol 相同：给上市门槛与 13 个月预热留足空间，不计入绩效）
P23_T3_RUN, P23_T3_CONFIG = "p23_ref_t3_dev", "configs/portfolio/p23_ref_t3_dev.yaml"
P23_T3_SKELETON = "configs/portfolio/p9_ctrl_t3_acct_svol.yaml"
P23_PER_SYMBOL_FILE, P23_MARKET_FILE = "per_symbol_1h.parquet", "market_1h.parquet"
P23_PREMIUM_FEATURES: tuple[str, ...] = b2a.COIN_FEATURES  # 阶段二十二-A 审计的五个溢价候选（列序 = batch2_audit.premium_features 的输出列序）
P23_DERIVED: tuple[str, ...] = ("prem_z_168h", "prem_chg_24h", "prem_range_rel_hl")  # 登记第 3.5 节的三个衍生列
P23_PER_SYMBOL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in (*P23_PREMIUM_FEATURES, "hl_mean_24h", "prem_range_rel_hl")},
}
P23_A_CLASS: tuple[str, ...] = ("stable_mcap_chg_30d", "btc_iv_rv_spread", "btc_dvol_chg_24h", "cb_btc_vol_share_24h")  # A 类 4 维（登记 3.5 节）
P23_DVOL_AVAIL, P23_STABLE_LAG2 = "dvol_avail", "stable_mcap_chg_30d_lag2d"
P23_MARKET_COLUMNS: tuple[str, ...] = ("timestamp", *P23_A_CLASS, P23_DVOL_AVAIL, P23_STABLE_LAG2)
P23_MARKET_SCHEMA: dict[str, pl.DataType] = {"timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in P23_MARKET_COLUMNS[1:]}}
P23_BTC = "BTC/USDT:USDT"
P23_DERIBIT_START = datetime(2021, 3, 24, tzinfo=UTC)  # Deribit DVOL 的历史起点：此前 dvol_avail = 0.0、DVOL 特征保持 NaN
P23_REL_NUM_EPS, P23_REL_DEN_EPS = 1e-6, 1e-4  # prem_range_rel_hl 分子 / 分母的平滑常数（登记公式 (A)）
P23_REL_CLIP = (-6.0, 2.0)
P23_MIN_VALID_24H = 16  # prem_range_24h 与 hl_mean_24h 各自的有效槽位下限
P23_CHUNK_ROWS = 100_000


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _guard_p23_out(out: Path, data_ext: Path, *protected: Path) -> None:
    """阶段二十三导出目录的闸门：不能是数据目录（``data_ext/``、``data/`` 及各自的三套面板子目录），也不能落在受保护的只读面板目录里面
    （开发面板 ``outputs/p13a_dev_panels`` 一个字节都不改写）。"""
    target = out.resolve()
    guarded = [data_ext.resolve(), Path("data").resolve(), *protected]
    guarded += [base / name for base in (data_ext.resolve(), Path("data").resolve()) for name in ("panel", "spot_panel", "metrics_panel")]
    for folder in guarded:
        if target == folder or folder in target.parents:
            raise ValueError(f"导出目录不能是数据目录或受保护的面板目录 {out.as_posix()}（{folder.as_posix()}）：面板只写到一个新的输出目录")


def prem_range_rel_hl(prem_range_24h: np.ndarray, hl_mean_24h: np.ndarray, n_valid_hl: np.ndarray) -> np.ndarray:
    """登记公式 (A)：``clip(ln((prem_range_24h + 1e-6) / (hl_mean_24h + 1e-4)), -6.0, 2.0)``；两侧有效槽位各需 ≥ 16，否则 NaN。

    ``prem_range_24h`` 自身的有效槽位不足 16 时它已经是 NaN（阶段二十二-A 的 ``ROLL_MIN_VALID[24]``）；``n_valid_hl`` 是
    ``[t − 24h, t)`` 内的有效永续 K 线数。两个平滑常数各自与输入同量纲（溢价指数 K 线是比率，``hl_mean_24h`` 是 ``(high − low) / close``）。
    """
    ok = np.isfinite(prem_range_24h) & np.isfinite(hl_mean_24h) & (n_valid_hl >= P23_MIN_VALID_24H)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.clip(np.log((prem_range_24h + P23_REL_NUM_EPS) / (hl_mean_24h + P23_REL_DEN_EPS)), *P23_REL_CLIP)
    return np.where(ok, value, np.nan)


def build_p23_dev_t3_panels(data_ext: Path | str, out_dir: Path | str, *, start: datetime = T3_DEV_START, end: datetime | None = None) -> dict[str, Any]:
    """阶段二十三 Step 1：导出纯开发窗 ``T3_ASVOL`` 参照（``p23_ref_t3_dev``）用的三套面板 ``{panel, spot_panel, metrics_panel}/``，返回审计字典。

    与阶段十二-B 的 :func:`build_panels` 是同一段导出代码（``dev_window=True``）：因果 ``volume > 0`` 过滤、``_OLD`` 断层改名、标记价与资金费挂接、
    严格因果的 1H metrics 聚合。右端 ``end`` 硬性不超过 ``DEV_PANEL_END``（2026-05-31 23:00 UTC；缺省就是它），三套面板落盘前后都断言
    ``max(timestamp) < DEV_SEALED_FROM``，读回的行数与落盘前一致。不做重叠窗核验（那要读 ``data/panel``，它的右端越过开发窗）。
    """
    start, end = _utc(start), dev_sealed_end(end)
    if end < start:
        raise ValueError("读取右端不能早于起点")
    out = Path(out_dir)
    _guard_p23_out(out, Path(data_ext), Path("outputs/p13a_dev_panels").resolve())
    started = time.perf_counter()
    inner = build_panels(data_ext, out, start=start, end=end, dev_window=True)
    read_back: dict[str, Any] = {}
    for name, folder, reader, label in (
        ("perp", "panel", read_panel, "永续"), ("spot", "spot_panel", read_spot_panel, "现货"), ("metrics", "metrics_panel", read_metrics_panel, "metrics"),
    ):
        frame = reader(out / folder)  # 整表读回（不带窗口过滤）：落盘之后的封存断言
        assert_dev_sealed(frame, f"读回的{label}面板 {folder}")
        first, last = frame["timestamp"].min(), frame["timestamp"].max()
        outside = int(frame.filter((pl.col("timestamp") > end) | (pl.col("timestamp") < start)).height)
        if first is None or last is None or first < start or last > end or outside or frame.height != inner["seal"][name]["n_rows"]:
            raise RuntimeError(f"读回的{label}面板与落盘前不一致或越出导出窗口 [{start}, {end}]：{frame.height} 行（落盘前 {inner['seal'][name]['n_rows']}），窗口外 {outside} 行")
        read_back[name] = {"n_rows": int(frame.height), "first": first, "last": last, "n_rows_outside_window": outside}
        del frame
    return _jsonable({
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": "阶段二十三 Step 1：纯开发窗 T3_ASVOL 参照的三套面板（研发团队裁决 0.2.1）",
        "data_ext": Path(data_ext).as_posix(), "out_dir": out.as_posix(),
        "window": {
            "start": start.isoformat(), "end": end.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat(),
            "reference_run": P23_T3_RUN, "config": P23_T3_CONFIG, "skeleton": P23_T3_SKELETON,
            "note": "p9_ctrl_t3_acct_svol 登记的数据右端是 2026-11-30，越过开发窗；这一场物理止于 2026-05-31 23:00 UTC，只供 Phase 23 的相关性判定",
        },
        "export_path": "build_panels(dev_window=True)：与阶段十二-B 同一段导出代码；不做重叠窗核验（不读 data/panel）",
        "conventions": inner["conventions"], "frozen_rows": inner["frozen_rows"], "reuse_breaks": inner["reuse_breaks"],
        "multiplier_check": inner["multiplier_check"], "partitions": inner["partitions"],
        "seal_before_write": inner["seal"], "read_back": read_back, "elapsed_sec": time.perf_counter() - started,
    })


def build_p23_dev_batch2_panel(
    data_ext: Path | str, dev_panel_dir: Path | str, out_dir: Path | str, *, start: datetime = PANEL_START, end: datetime | None = None,
) -> dict[str, Any]:
    """阶段二十三 Step 1：导出 Batch 2 开发特征面板（``per_symbol_1h.parquet`` 与 ``market_1h.parquet``），返回审计字典。

    * ``per_symbol_1h.parquet``：按 ``(symbol, timestamp)`` 与 ``<dev_panel_dir>/panel`` 逐行对齐（面板有多少行就有多少行）。溢价指数取自
      Batch 1 月度归档 + REST 回补（与 P13 开发面板导出同一段代码、同一套断层改名），与 ``aux_panel`` 的共有行断言最大绝对差 0；
      ``prem_z_168h`` / ``prem_chg_24h`` / ``prem_range_24h`` 等五个溢价候选直接调用阶段二十二-A 审计的 :func:`batch2_audit.premium_features`，
      ``hl_mean_24h`` 调用锁定 28 维定义的逐位复刻 :func:`batch2_reference.table_features`，``prem_range_rel_hl`` 见 :func:`prem_range_rel_hl`。
    * ``market_1h.parquet``：开发窗小时轴逐小时一行；A 类 4 维直接调用 :func:`batch2_audit.market_grids` / ``market_features``
      （``available_time ≤ t``）；``dvol_avail`` 取 ``btc_dvol_level`` 在 ``t`` 可得时 1.0、否则 0.0；``stable_mcap_chg_30d_lag2d``
      与主列同一公式、只把可用快照日换成 ``snap_date ≤ t.date() − 2d``。
    * 导出之前先做 Batch 2 发布完整性核验（四个源的正式目录都必须是验证过的完整版本，否则报错退出、什么都不写）；
      两份 Parquet 落盘前后都断言 ``max(timestamp) < DEV_SEALED_FROM``，读回的行数、列与落盘前一致。``<dev_panel_dir>`` 只读。
    """
    start, end = _utc(start), dev_sealed_end(end)
    if end < start:
        raise ValueError("读取右端不能早于起点")
    root, panels, out = Path(data_ext), Path(dev_panel_dir), Path(out_dir)
    _guard_p23_out(out, root, panels.resolve())
    for name in P13_SUBDIRS:
        if not (panels / name).is_dir():
            raise FileNotFoundError(f"开发面板目录 {panels.as_posix()} 下没有 {name}/（先跑 scripts/build_p13a_dev_panels.py）")
    started = time.perf_counter()
    # ---- 1. 发布完整性前置核验（研发团队裁决 0.2.4）----
    batch2 = b2.batch2_root(root)
    checks = [b2.check_publication(batch2, b2.DATASET_OF[source]) for source in b2.SOURCES]
    failed = [{"source": c.source, "exit_code": c.exit_code, "detail": c.detail} for c in checks if c.exit_code != 0]
    if failed:
        raise RuntimeError(f"Batch 2 发布核验未通过，不能导出开发特征面板（先跑 scripts/data_ext/ingest_batch2.py --check-publication）：{failed}")
    publication = [{"source": c.source, "exit_code": c.exit_code, "basis": c.basis} for c in checks]
    # ---- 2. 开发面板（只读）→ 稠密数组 ----
    panel = read_panel(panels / "panel", start=start, end=end)
    assert_dev_sealed(panel, "开发面板 panel")
    dense = b2r.build_dense(panel, start, end)
    # ---- 3. 溢价指数：Batch 1 月度归档 + REST 回补（与 P13 开发面板导出同一段代码、同一套断层改名）----
    reader = DataExtReader(root)
    spot_raw = read_klines(reader, "spot_klines_1h", start=start, end=end, columns=SPOT_COLUMNS)
    breaks = reuse_breaks(price_jumps(spot_raw))
    detected = sorted(set(breaks["symbol"].to_list()))
    if not set(detected) <= KNOWN_REUSE_SYMBOLS:
        raise ValueError(f"检测到质量报告没有点名的现货同名复用 / 面值变更断层 {sorted(set(detected) - KNOWN_REUSE_SYMBOLS)}，请先逐个核对再决定是否拆分")
    perp_breaks = _rename_break_symbols(breaks, ":USDT")
    del spot_raw, breaks
    premium = split_reuse(read_klines(reader, "um_premium_index_1h", start=start, end=end, columns=PREMIUM_COLUMNS), perp_breaks, symbol_col="symbol", time_col="open_time")
    del perp_breaks
    if premium.select(pl.struct(["symbol", "open_time"]).n_unique()).item() != premium.height:
        raise RuntimeError("溢价指数长表里同一合约同一小时出现多行，无法一对一挂接")
    # ---- 4. 与 aux_panel 共有行的交叉核对：最大绝对差必须是 0 ----
    aux = pl.scan_parquet(aux_glob(panels / "aux_panel")).select("symbol", "timestamp", "premium_close", "premium_high", "premium_low").collect()
    assert_dev_sealed(aux, "扩展面板 aux_panel")
    left = premium.rename({"open_time": "timestamp"}).select("symbol", "timestamp", "close", "high", "low")
    right = aux.rename({name: f"{name}_aux" for name in ("premium_close", "premium_high", "premium_low")})
    common = left.join(right, on=KEY, how="inner")
    cross: dict[str, Any] = {}
    for ours, theirs in (("close", "premium_close"), ("high", "premium_high"), ("low", "premium_low")):
        mismatch = int(common.filter((pl.col(ours).is_null()) != (pl.col(f"{theirs}_aux").is_null())).height)
        max_abs = common.select((pl.col(ours) - pl.col(f"{theirs}_aux")).abs().max()).item() if common.height else 0.0
        cross[theirs] = {"max_abs_diff": None if max_abs is None else float(max_abs), "n_null_mismatch": mismatch}
        if mismatch or (max_abs is not None and max_abs != 0.0):
            raise RuntimeError(f"溢价指数与 aux_panel 的共有行不一致：{theirs} 最大绝对差 {max_abs}、空值不匹配 {mismatch} 行")
    n_common = int(common.height)
    aux_keys, prem_keys = aux.select(KEY), left.select(KEY)
    n_aux_only, n_premium_only = int(aux_keys.join(prem_keys, on=KEY, how="anti").height), int(prem_keys.join(aux_keys, on=KEY, how="anti").height)
    del common, right, left, aux, aux_keys, prem_keys
    # ---- 5. 溢价 → 小时轴网格；逐行特征（分块，只用 [t − 168h, t − 1h] 的槽位）----
    order = {symbol: k for k, symbol in enumerate(dense.symbols)}
    j = premium.select(pl.col("symbol").replace_strict(order, default=-1, return_dtype=pl.Int64)).to_series().to_numpy()
    hour_p = premium.select(((pl.col("open_time") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    if hour_p.size and (hour_p.min() < 0 or hour_p.max() >= dense.n_hours):
        raise RuntimeError("溢价 K 线落在开发窗小时轴之外")
    keep = j >= 0  # 面板里没有这个合约的月份：没有行可以对齐，如实计数、不进网格
    close_g, high_g, low_g = (np.full((dense.n_symbols, dense.n_hours), np.nan) for _ in range(3))
    for grid, column in zip((close_g, high_g, low_g), ("close", "high", "low"), strict=True):
        grid[j[keep], hour_p[keep]] = premium[column].to_numpy()[keep]
    n_premium_rows_outside_panel = int((~keep).sum())
    del premium, j, hour_p, keep
    asof_grid = b2a.last_valid_index(np.isfinite(close_g))
    symbols = panel["symbol"]
    hour_rows = panel.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    del panel
    n_rows, epoch_ms = symbols.len(), round(dense.start.timestamp() * 1000)
    hl_col, range_col = b2r.TABLE_FEATURES.index("hl_mean_24h"), P23_PREMIUM_FEATURES.index("prem_range_24h")
    chunks: list[pl.DataFrame] = []
    for lo in range(0, n_rows, P23_CHUNK_ROWS):
        hi = min(lo + P23_CHUNK_ROWS, n_rows)
        hour, part = hour_rows[lo:hi], symbols[lo:hi]
        sym = part.replace_strict(order, return_dtype=pl.Int64).to_numpy()
        hl, n_valid_hl = np.full(hi - lo, np.nan), np.zeros(hi - lo, dtype=np.int64)
        ready = np.flatnonzero(hour >= b2r.WINDOW_BARS)  # 输入窗口不完整的行（面板最初的 168 小时）没有 hl_mean_24h
        with np.errstate(all="ignore"):  # 历史不足或整窗缺线的行得到 NaN（库函数内部的除零是预期行为）
            feats = b2a.premium_features(close_g, high_g, low_g, sym, hour, asof=asof_grid[sym, hour])  # 历史不足时窗口列自动 NaN
            if ready.size:
                hl[ready] = b2r.table_features(dense, sym[ready], hour[ready])[:, hl_col]
        if ready.size:
            n_valid_hl[ready] = dense.cum_valid[sym[ready], hour[ready] - 1] - dense.cum_valid[sym[ready], hour[ready] - 25]
        chunks.append(pl.DataFrame({
            "symbol": part, "timestamp": pl.from_epoch(epoch_ms + hour * 3_600_000, time_unit="ms").dt.replace_time_zone("UTC"),
            **{name: feats[:, k] for k, name in enumerate(P23_PREMIUM_FEATURES)}, "hl_mean_24h": hl,
            "prem_range_rel_hl": prem_range_rel_hl(feats[:, range_col], hl, n_valid_hl),
        }).with_columns([pl.col(name).cast(dtype) for name, dtype in P23_PER_SYMBOL_SCHEMA.items()]))
    del close_g, high_g, low_g, asof_grid, hour_rows
    per_symbol = pl.concat(chunks, how="vertical")
    del chunks
    assert_dev_sealed(per_symbol, "Batch 2 逐币种开发特征面板")
    stamped = per_symbol.with_columns(_month=pl.col("timestamp").dt.strftime("%Y-%m"))
    # 缺失的溢价用浮点 NaN 表示（不是 null）：按有限值判定，与 _coverage 同一口径
    lacks_premium = ~pl.col("prem_close_1h").is_finite()
    lacking = stamped.filter(lacks_premium)
    by_pair = stamped.group_by("symbol", "_month").agg(pl.len().alias("n_rows"), lacks_premium.sum().alias("n_lacking"))
    assert_dev_sealed(lacking, "Batch 2 逐币种开发特征面板（缺溢价行）")
    missing = {
        "n_rows_without_premium": int(lacking.height),
        "pairs_fully_missing": [
            {"symbol": symbol, "month": month, "n_rows": int(n)} for symbol, month, n, lack in by_pair.iter_rows() if lack == n
        ],
        "pairs_fully_missing_n_rows": int(sum(int(n) for _, _, n, lack in by_pair.iter_rows() if lack == n)),
        "pairs_partially_missing": int(by_pair.filter((pl.col("n_lacking") > 0) & (pl.col("n_lacking") < pl.col("n_rows"))).height),
        "n_premium_rows_outside_panel": n_premium_rows_outside_panel,
        "note": "按裁决 0.3.2 不给两个缺失的 Batch 2 归档（AIGENSYNUSDT 2026-04、JUPUSDT 2024-01）补 REST；这里按 Batch 1 月度归档 + REST 回补口径如实记下面板里没有溢价指数的 (合约, 自然月)（缺失 = prem_close_1h 非有限，含 NaN）",
    }
    per_coverage = _coverage(per_symbol, (*P23_PREMIUM_FEATURES, "hl_mean_24h", "prem_range_rel_hl"))
    per_window = _window_bounds(per_symbol, start, end, "Batch 2 逐币种开发特征面板")
    out.mkdir(parents=True, exist_ok=True)
    per_path, market_path = out / P23_PER_SYMBOL_FILE, out / P23_MARKET_FILE
    per_symbol.write_parquet(per_path, compression="zstd", statistics=True)
    del per_symbol, stamped, lacking, by_pair
    _check_written(per_path, n_rows, pl.Schema(P23_PER_SYMBOL_SCHEMA), "Batch 2 逐币种开发特征面板")
    # ---- 6. 市场级特征：恒在完整的开发窗小时轴上计算（market_grids / market_features 的约定：槽位 h = 2020-01-01 00:00 UTC + h·1h），输出时再按窗口过滤 ----
    btc = pl.scan_parquet(f"{(panels / 'panel').resolve().as_posix()}/*/*/data.parquet").filter(pl.col("symbol") == P23_BTC).select(*b2a.PANEL_COLUMNS).collect()
    market_dense = b2r.build_dense(btc, b2.DEV_START, b2.DEV_END)
    grids = b2a.market_grids(batch2, root, market_dense.n_hours)
    axis = np.arange(market_dense.n_hours, dtype=np.int64)
    with np.errstate(all="ignore"):  # 历史不足的槽位是 NaN（库函数内部的除零是预期行为）
        market = b2a.market_features(grids, market_dense, axis)
    col = {name: k for k, name in enumerate(b2a.MARKET_FEATURES)}
    day_ms = grids.stable_day * b2a.DAY_MS

    def stable_change(lag_days: int) -> np.ndarray:  # market_features 里 stable_mcap_chg_30d 的同一算式，可用快照日 = snap_date + lag_days <= t
        position = np.searchsorted(day_ms + lag_days * b2a.DAY_MS, grids.t_ms[axis], side="right") - 1
        has = position >= 0
        day = grids.stable_day[np.maximum(position, 0)]
        value = np.where(has, grids.stable_value[np.maximum(position, 0)], np.nan)
        index = np.minimum(np.searchsorted(grids.stable_day, day - 30), grids.stable_day.size - 1)
        earlier = np.where(has & (grids.stable_day[index] == day - 30), grids.stable_value[index], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            change = value / earlier - 1.0
        return np.where(has & np.isfinite(change), change, np.nan)

    lag1, lag2 = stable_change(1), stable_change(2)
    main = market[:, col["stable_mcap_chg_30d"]]
    if not (np.array_equal(np.isnan(lag1), np.isnan(main)) and np.array_equal(np.nan_to_num(lag1, nan=0.0), np.nan_to_num(main, nan=0.0))):
        raise RuntimeError("stable_mcap_chg_30d 的本地复刻与 batch2_audit.market_features 不一致：T−2 对照列不能导出")
    market_frame = pl.DataFrame({
        "timestamp": pl.from_epoch(grids.t_ms, time_unit="ms").dt.replace_time_zone("UTC"),
        **{name: market[:, col[name]] for name in P23_A_CLASS},
        P23_DVOL_AVAIL: np.where(np.isfinite(market[:, col["btc_dvol_level"]]), 1.0, 0.0), P23_STABLE_LAG2: lag2,
    }).filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).select(tuple(P23_MARKET_COLUMNS)).with_columns(
        [pl.col(name).cast(dtype) for name, dtype in P23_MARKET_SCHEMA.items()]
    )
    assert_dev_sealed(market_frame, "Batch 2 市场级开发特征面板")
    market_window = _window_bounds(market_frame, start, end, "Batch 2 市场级开发特征面板")
    market_coverage = _coverage(market_frame, (*P23_A_CLASS, P23_DVOL_AVAIL, P23_STABLE_LAG2))
    market_frame.write_parquet(market_path, compression="zstd", statistics=True)
    n_market_rows = int(market_frame.height)
    dvol_share = float(market_frame[P23_DVOL_AVAIL].mean()) if n_market_rows else None  # 落盘的那一份表上的可得占比（先算后释放）
    del market_frame
    _check_written(market_path, n_market_rows, pl.Schema(P23_MARKET_SCHEMA), "Batch 2 市场级开发特征面板")
    return _jsonable({
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": "阶段二十三 Step 1：Batch 2 开发特征面板（docs/PHASE23_REGISTER.md 口径 K10）",
        "data_ext": root.as_posix(), "dev_panel_dir": panels.as_posix(), "out_dir": out.as_posix(),
        "window": {"start": start.isoformat(), "end": end.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "publication_check": publication,
        "per_symbol": {
            "file": P23_PER_SYMBOL_FILE, "rows": n_rows, "n_symbols": len(order), "window": per_window, "columns": list(P23_PER_SYMBOL_SCHEMA),
            "definitions": {
                "premium_source": "Batch 1 月度归档 + REST 回补（与 P13 开发面板导出同一段代码、同一套 _OLD 断层改名）；as-of 槽位 = [t − 1h, t) 及更早最后一根有效的溢价 K 线",
                "premium_features": "batch2_audit.premium_features（阶段二十二-A 审计的锁定定义）",
                "hl_mean_24h": "batch2_reference.table_features 的同名列（锁定 28 维定义的逐位复刻）：[t − 24h, t) 内有效永续 K 线的 (high − low) / close 均值",
                "prem_range_rel_hl": f"clip(ln((prem_range_24h + {P23_REL_NUM_EPS:g}) / (hl_mean_24h + {P23_REL_DEN_EPS:g})), {P23_REL_CLIP[0]:g}, {P23_REL_CLIP[1]:g})；两侧有效槽位各需 >= {P23_MIN_VALID_24H}",
            },
            "aux_cross_check": {"n_common_rows": n_common, "columns": cross, "n_aux_only_rows": n_aux_only, "n_premium_only_rows": n_premium_only},
            "missing_premium": missing, "coverage": per_coverage, "identity": _file_identity(per_path),
        },
        "market": {
            "file": P23_MARKET_FILE, "rows": n_market_rows, "window": market_window, "columns": list(P23_MARKET_COLUMNS),
            "definitions": {
                "a_class": "batch2_audit.market_grids / market_features（阶段二十二-A 审计的锁定定义；available_time <= t：小时频源取 [t − 1h, t) 已闭合 K 线，DefiLlama 取 snap_date <= t.date() − 1d）",
                P23_DVOL_AVAIL: f"btc_dvol_level 在 t 可得时 1.0，否则 0.0（Deribit 自 {P23_DERIBIT_START:%Y-%m-%d} 起；此前全部 0.0，DVOL 特征保持 NaN 不回填）",
                P23_STABLE_LAG2: "与 stable_mcap_chg_30d 同一公式，可用快照日换成 snap_date <= t.date() − 2d（Track 0 的 T−2 滞后敏感性对照列）",
            },
            "dvol_first_available": _first_finite(market[:, col["btc_dvol_level"]], grids.t_ms),
            # DVOL 可得的小时占比 = 导出表 dvol_avail 列的均值（btc_dvol_level 有限）；各列的 n_null / share_finite 只说明有没有值，不是可得率
            "dvol_share_hours_available": dvol_share,
            "stable_snapshots": int(grids.stable_day.size), "coverage": market_coverage, "identity": _file_identity(market_path),
        },
        "elapsed_sec": time.perf_counter() - started,
    })


P29_PANEL_DIR = "outputs/p29_dev_batch3_panel"
P29_PANEL_FILE, P29_EXPORT_AUDIT = "macro_1h.parquet", "export_audit.json"
P29_BATCH2_MARKET = "outputs/p23_dev_batch2_panel/market_1h.parquet"
P29_EXTRA_BATCH2: tuple[str, ...] = ("cb_btc_prem_z_168h", "eth_btc_dvol_spread")  # 阶段二十三面板没有导出、规格书 M_t / D_t 需要的 Batch 2 市场级两列
P29_BATCH2_COLUMNS: tuple[str, ...] = (*P23_MARKET_COLUMNS[1:], *P29_EXTRA_BATCH2)
P29_LEVEL_COLUMNS: tuple[tuple[str, str, str], ...] = (  # (面板列, 源, 原始表的时间列)：用 polars join_asof 独立重算的 as-of 水平列
    ("vix_level", "fred", "obs_date"), ("hy_oas_level", "fred", "obs_date"), ("defi_tvl_level", "defillama", "snap_date"), ("dex_vol_level", "defillama", "snap_date"),
)
P29_SCHEMA: dict[str, pl.DataType] = {"timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in (*P29_BATCH2_COLUMNS, *b3f.BATCH3_COLUMNS)}}


class CausalBreach(RuntimeError):
    """面板里某一列在某个时点 ``t`` 用到了 ``available_time > t`` 的记录：不得落盘（登记的停止条件）。"""


def build_p29_dev_batch3_panel(
    data_ext: Path | str, out_dir: Path | str, *, dev_panel_dir: Path | str = "outputs/p13a_dev_panels", batch2_market: Path | str = P29_BATCH2_MARKET,
    start: datetime = b3f.PANEL_START, end: datetime | None = None,
) -> dict[str, Any]:
    """阶段二十九 Track 1：导出 Batch 3 开发宏面板 ``macro_1h.parquet``（合并 Batch 2 市场级列 + Batch 3 全部新列），返回审计字典（口径 K29-7 / K29-8）。

    * 时间轴 ``[start, end]``（缺省 ``2020-01-01 00:00 ~ 2026-05-31 23:00 UTC``，与 Batch 2 市场级面板同一轴），每列在时点 ``t`` 只用
      ``available_time ≤ t`` 的记录（:mod:`src.data_ext.batch3_features`）；
    * Batch 3 四个源逐个做发布完整性核验（:func:`src.data_ext.batch3.check_publication`）：正式目录是验证过的完整版本才读；采集汇总里标为
      「免费渠道不可获得」的源跳过核验、对应列记 NaN、可得标志记 ``0.0``（弹性降级）；其余情形报错退出、什么都不写；
    * Batch 2 市场级列：阶段二十三面板的 6 列原样并入（只读），另按同一套 Batch 2 函数重算 ``cb_btc_prem_z_168h``（规格书 ``M_t`` 需要），
      并把重算的 A 类 4 列与阶段二十三面板逐值核对（最大绝对差必须是 0）；
    * 因果证明：每个派生列在该小时用到的最晚 ``available_time`` 减 ``t`` 的最大值必须 ≤ 0，四个 as-of 水平列另用 ``join_asof`` 独立重算
      （最大绝对差 0）并做边界抽样（记录的 ``available_time`` 前一小时不得用到它、当小时必须用到它）；
    * 两处落盘前后都断言 ``max(timestamp) < DEV_SEALED_FROM``，读回的行数与列与落盘前一致；``dev_panel_dir`` 只读。
    """
    start, end = _utc(start), dev_sealed_end(end)
    if end < start:
        raise ValueError("读取右端不能早于起点")
    root, panels, out = Path(data_ext), Path(dev_panel_dir), Path(out_dir)
    _guard_p23_out(out, root, panels.resolve())
    started = time.perf_counter()
    batch3 = b3.batch3_root(root)
    # ---- 1. Batch 3 四源：发布完整性核验 → 读回（弹性降级）----
    summary_path = b3.summary_path(batch3)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    frames: dict[str, Any] = {}
    publication: list[dict[str, Any]] = []
    for source in b3.SOURCES:
        dataset = b3.DATASET_OF[source]
        entry = (summary.get("sources") or {}).get(source)
        check = b3.check_publication(batch3, dataset)
        if check.exit_code == 0:
            frames[source] = b3.load_batch3(batch3, dataset)
            publication.append({"source": source, "dataset": dataset, "exit_code": 0, "basis": check.basis, "ingest_status": (entry or {}).get("status"), "degraded": False})
        elif entry is not None and entry.get("unavailable"):
            frames[source] = None
            publication.append({"source": source, "dataset": dataset, "exit_code": check.exit_code, "basis": check.basis, "ingest_status": entry.get("status"), "degraded": True, "detail": check.detail})
        else:
            raise RuntimeError(
                f"Batch 3 源 {source} 的发布核验未通过（{check.detail or '不是验证过的完整版本'}；采集状态 {(entry or {}).get('status')}），不能导出开发宏面板："
                "先跑 scripts/data_ext/ingest_batch3.py --sources " + source
            )
    degraded = [item["source"] for item in publication if item["degraded"]]
    # ---- 2. 开发面板里 BTC / ETH 的行（结算费率与收盘；只读）----
    if not (panels / "panel").is_dir():
        raise FileNotFoundError(f"开发面板目录 {panels.as_posix()} 下没有 panel/（先跑 scripts/build_p13a_dev_panels.py）")
    perps = pl.scan_parquet(f"{(panels / 'panel').resolve().as_posix()}/*/*/data.parquet").filter(pl.col("symbol").is_in(list(b3f.PERPS))).select("symbol", "timestamp", "close", "funding_rate").collect()
    assert_dev_sealed(perps, "开发面板 BTC / ETH 行")
    perps = perps.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).sort(["symbol", "timestamp"])
    if perps.select(pl.struct(["symbol", "timestamp"]).n_unique()).item() != perps.height:
        raise RuntimeError("开发面板里 BTC / ETH 同一小时出现多行")
    # ---- 3. Batch 2 市场级列：阶段二十三面板原样并入 + cb_btc_prem_z_168h 重算 ----
    market_path = Path(batch2_market)
    if not market_path.is_file():
        raise FileNotFoundError(f"Batch 2 市场级面板：找不到 {market_path.as_posix()}（先跑 scripts/build_p23_dev_panels.py --target batch2）")
    latest = pl.scan_parquet(market_path).select(pl.col("timestamp").max()).collect().item()
    if latest is not None and latest.astimezone(UTC) >= DEV_SEALED_FROM:
        raise ValueError(f"Batch 2 市场级面板读到了封存起点之后的数据：max(timestamp) = {latest.isoformat()}")
    market2 = pl.read_parquet(market_path).select(*P23_MARKET_COLUMNS).sort("timestamp")
    if not np.array_equal(market2["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64), b3f.hour_axis(start, end)[0]):
        raise RuntimeError(f"Batch 2 市场级面板的时间轴与 Batch 3 面板轴 [{start}, {end}] 不一致")
    btc = pl.scan_parquet(f"{(panels / 'panel').resolve().as_posix()}/*/*/data.parquet").filter(pl.col("symbol") == P23_BTC).select(*b2a.PANEL_COLUMNS).collect()
    market_dense = b2r.build_dense(btc, b2.DEV_START, b2.DEV_END)
    grids = b2a.market_grids(b2.batch2_root(root), root, market_dense.n_hours)
    axis = np.arange(market_dense.n_hours, dtype=np.int64)
    with np.errstate(all="ignore"):
        market = b2a.market_features(grids, market_dense, axis)
    col = {name: k for k, name in enumerate(b2a.MARKET_FEATURES)}
    for name in P23_A_CLASS:  # 重算的 A 类 4 列与阶段二十三面板逐值相同（两份面板同源的证明）
        again = market[:, col[name]]
        if not (np.array_equal(np.isnan(again), market2[name].is_nan().to_numpy()) and np.array_equal(np.nan_to_num(again, nan=0.0), np.nan_to_num(market2[name].to_numpy(), nan=0.0))):
            raise RuntimeError(f"Batch 2 市场级列 {name} 的重算与阶段二十三面板不一致：不能并入 Batch 3 面板")
    # ---- 4. Batch 3 派生列 + 因果证明 ----
    inputs = b3f.Batch3Inputs(
        fred=frames["fred"], cm=frames["cm"], funding=frames["funding"],
        llama=None if frames["defillama"] is None else {name: frames["defillama"].filter(pl.col("name") == name) for name in b3.LLAMA_ENDPOINTS},
        binance_funding=perps.select("symbol", "timestamp", "funding_rate"),
    )
    frame3, proof, meta = b3f.build_columns(inputs, start, end)
    t_ms = b3f.hour_axis(start, end)[0]
    causal: dict[str, Any] = {"columns": {}, "boundary_samples": {}, "asof_recheck": {}}
    for name, used in proof.items():
        gap = used - t_ms
        gap = gap[np.isfinite(gap)]
        worst = int(gap.max()) if gap.size else None
        causal["columns"][name] = {"max_available_minus_t_ms": worst, "n_hours": int(gap.size)}
        if worst is not None and worst > 0:
            raise CausalBreach(f"面板列 {name} 在某个时点用到了 available_time 晚于 t 的记录（最晚晚 {worst} 毫秒）：不得落盘")
    sample_n = 200
    for name, source, _time_col in P29_LEVEL_COLUMNS:
        frame_in = frames[source]
        if frame_in is None:
            continue
        if source == "fred":
            series = "BAMLH0A0HYM2" if name == "hy_oas_level" else "VIXCLS"
            raw = frame_in.filter(pl.col("series") == series).select(pl.col("available_time").alias("available_time"), pl.col("value")).sort("available_time")
        else:
            series = "dex_vol" if name == "dex_vol_level" else "total_tvl"
            raw = frame_in.filter(pl.col("name") == series).select(pl.col("available_time").alias("available_time"), pl.col("value")).sort("available_time")
        avail = raw["available_time"].dt.epoch("ms").to_numpy().astype(np.int64)
        inside = avail[(avail >= t_ms[0] + 3_600_000) & (avail <= t_ms[-1])]
        picked = inside[np.linspace(0, inside.size - 1, min(sample_n, inside.size)).astype(int)] if inside.size else inside
        used = proof[name]
        hour = (picked - int(t_ms[0])) // 3_600_000
        before, at = used[hour - 1], used[hour]
        ok = bool(((before < picked) | ~np.isfinite(before)).all() and (at == picked).all())
        causal["boundary_samples"][name] = {"n_checked": int(picked.size), "passed": ok, "series": series}
        if not ok:
            raise CausalBreach(f"面板列 {name} 的边界抽样不通过：某条记录在它的 available_time 之前被用到、或当小时没有被用到")
        # 独立重算：polars join_asof（与 batch3_features 的 searchsorted 不是同一段代码）
        left = pl.DataFrame({"timestamp": frame3["timestamp"]})
        again = left.join_asof(raw.rename({"value": "again"}), left_on="timestamp", right_on="available_time", strategy="backward").sort("timestamp")["again"].to_numpy()
        mine = frame3[name].to_numpy()
        same = bool(np.array_equal(np.isnan(again), np.isnan(mine)) and np.array_equal(np.nan_to_num(again, nan=0.0), np.nan_to_num(mine, nan=0.0)))
        causal["asof_recheck"][name] = {"max_abs_diff": float(np.nanmax(np.abs(again - mine))) if np.isfinite(again - mine).any() else 0.0, "identical": same}
        if not same:
            raise CausalBreach(f"面板列 {name} 与 join_asof 独立重算不一致")
    assert_dev_sealed(frame3, "Batch 3 开发宏面板（派生列）")
    # ---- 5. 合并、落盘、读回 ----
    panel = pl.concat(  # 列序：timestamp → Batch 2 市场级列 → Batch 3 全部列（P29_SCHEMA 的键序）
        [market2.drop("timestamp"), frame3.drop("timestamp"), pl.DataFrame({name: market[:, col[name]] for name in P29_EXTRA_BATCH2})], how="horizontal",
    ).insert_column(0, frame3["timestamp"]).select(*P29_SCHEMA.keys()).with_columns([pl.col(name).cast(dtype) for name, dtype in P29_SCHEMA.items()])
    assert_dev_sealed(panel, "Batch 3 开发宏面板")
    out.mkdir(parents=True, exist_ok=True)
    path = out / P29_PANEL_FILE
    panel.write_parquet(path, compression="zstd", statistics=True)
    n_rows = panel.height
    _check_written(path, n_rows, pl.Schema(P29_SCHEMA), "Batch 3 开发宏面板")
    audit = _jsonable({
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": "阶段二十九 Track 1：Batch 3 开发宏面板（docs/PHASE29_REGISTER.md 口径 K29-7 / K29-8）",
        "data_ext": root.as_posix(), "dev_panel_dir": panels.as_posix(), "out_dir": out.as_posix(), "file": P29_PANEL_FILE,
        "window": {"start": start.isoformat(), "end": end.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "publication_check": publication, "degraded": degraded,
        "batch2_market": {"file": market_path.as_posix(), "columns": list(P29_BATCH2_COLUMNS), "a_class_recheck_identical": True, "identity": _file_identity(market_path)},
        "binance_funding_rows": perps.height,
        "columns": list(P29_SCHEMA), "coverage": _coverage(panel, tuple(P29_SCHEMA.keys())[1:]),
        "batch3_meta": meta, "causal": causal,
        "identity": _file_identity(path), "elapsed_sec": time.perf_counter() - started,
    })
    (out / P29_EXPORT_AUDIT).write_text(json.dumps(audit, ensure_ascii=False, indent=1) + chr(10), encoding="utf-8", newline="\n")
    return audit


def _coverage(frame: pl.DataFrame, columns: Sequence[str]) -> dict[str, Any]:
    """若干列的覆盖（只汇报）：有限值行数、有限值占比、空值与 NaN 行数、第一个有限值的小时。

    导出的特征用浮点 NaN 表示缺失（历史不足、数据源尚未上线），Polars 的 ``is_not_null`` 把 NaN 行也算作非空——所以这里按**有限值**统计
    （第一次落盘的审计用 ``is_not_null`` 写成了「每列 100% 非空」，那是统计口径的错误，不是数据的错误：改按有限值统计后重新导出）。"""
    out: dict[str, Any] = {}
    for name in columns:
        finite = int(frame.select(pl.col(name).is_finite().sum()).item()) if frame.height else 0
        out[name] = {
            "n_finite": finite, "share_finite": finite / frame.height if frame.height else None,
            "n_null": int(frame[name].null_count()), "n_nan": int(frame.select(pl.col(name).is_nan().sum()).item()) if frame.height else 0,
            "first_finite": frame.select(pl.col("timestamp").filter(pl.col(name).is_finite()).min()).item() if frame.height else None,
        }
    return out


def _window_bounds(frame: pl.DataFrame, start: datetime, end: datetime, name: str) -> dict[str, Any]:
    """一张导出表的窗口核对：时间戳必须全部落在 ``[start, end]`` 里（越出即 ``RuntimeError``，封存被破坏）。"""
    first, last = frame["timestamp"].min(), frame["timestamp"].max()
    outside = int(frame.filter((pl.col("timestamp") > end) | (pl.col("timestamp") < start)).height) if frame.height else 0
    if frame.height and (first is None or last is None or first < start or last > end or outside):
        raise RuntimeError(f"{name}的时间范围 {first} ~ {last} 越出导出窗口 [{start}, {end}]（窗口外 {outside} 行，封存被破坏）")
    return {"n_rows": int(frame.height), "first": first, "last": last, "n_rows_outside_window": outside}


def _check_written(path: Path, n_rows: int, schema: pl.Schema, name: str) -> None:
    """落盘之后的读回核对：整表读回，断言 ``max(timestamp) < DEV_SEALED_FROM``、行数与列都和落盘前一致。"""
    frame = pl.read_parquet(path)
    assert_dev_sealed(frame, f"读回的{name}")
    if frame.height != n_rows or frame.schema != schema:
        raise RuntimeError(f"读回的{name}与落盘前不一致：{frame.height} 行（落盘前 {n_rows} 行），读回的列 {dict(frame.schema)}，落盘前 {dict(schema)}")


def _file_identity(path: Path) -> dict[str, Any]:
    """文件的大小与 SHA-256（独立 AI 线把它并入折缓存指纹，读面板时再核对一次）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def _first_finite(values: np.ndarray, stamps_ms: np.ndarray) -> str | None:
    """一列里第一个有限值的时刻（ISO 字符串；整列都缺失时 None）。"""
    hits = np.flatnonzero(np.isfinite(values))
    return None if hits.size == 0 else datetime.fromtimestamp(stamps_ms[hits[0]] / 1000, tz=UTC).isoformat()


__all__ = [
    "AUX_FILE", "AUX_SCHEMA", "AUX_VALUE_COLUMNS", "DEV_PANEL_END", "DEV_SEALED_FROM", "GRID_FILE", "GRID_MASK_COLUMNS", "GRID_MIN_VALID_OI",
    "GRID_SCHEMA", "GRID_SLOT_MS", "GRID_SLOTS_PER_HOUR", "GRID_STATS_KEYS", "GRID_SUBDIR", "GRID_VALUE_COLUMNS", "KNOWN_REUSE_SYMBOLS",
    "MICRO_COLUMNS", "M5_MIN_SAMPLES",
    "OLD_SUFFIX", "OVERLAP_START", "P13_SUBDIRS", "PANEL_END", "PANEL_START", "SEALED_FROM",
    "P23_A_CLASS", "P23_DERIBIT_START", "P23_DERIVED", "P23_DVOL_AVAIL", "P23_MARKET_COLUMNS", "P23_MARKET_FILE", "P23_PER_SYMBOL_FILE",
    "P23_PER_SYMBOL_SCHEMA", "P23_PREMIUM_FEATURES", "P23_STABLE_LAG2", "P23_T3_CONFIG", "P23_T3_RUN", "P23_T3_SKELETON",
    "T3_DEV_START",
    "aggregate_micro_hourly", "assert_dev_sealed", "assemble_kept_panel",
    "assemble_perp_panel",
    "attach_aux", "attach_funding", "attach_mark", "aux_coverage", "aux_glob", "build_panels", "build_p13a_dev_panels",
    "build_p23_dev_batch2_panel", "build_p23_dev_t3_panels", "prem_range_rel_hl",
    "build_p15_5m_grid", "build_revision_variants", "covered_months", "dev_sealed_end", "drop_frozen_rows",
    "engine_valid_row", "funding_read_end", "grid_from_metrics",
    "multiplier_check", "old_symbol", "overlap_audit", "price_jumps", "read_klines", "read_metrics", "read_micro_hourly", "reuse_breaks",
    "save_audit", "sealed_end", "smoke_p15_5m_grid",
    "split_reuse", "to_perp_panel", "to_spot_panel", "write_monthly",
]
