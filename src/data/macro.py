"""跨市场宏观数据（口径最早定于 archive/route_a_xs/docs/PHASE3_STF_SPEC.md 第 1 节）：QQQ / DXY / VIX 日线的拉取、
严格防前视对齐与 4 维宏观状态。两个策略分支共用同一份日线与对齐口径。

绝对防泄露时间戳对齐铁律
------------------------
美股常规交易收盘为美东 16:00（夏令时 20:00 UTC / 冬令时 21:00 UTC）。为全年绝对保守、无夏令时漏洞，强制规定：
**交易日 D 的宏观日线数据，仅在 D 22:00:00 UTC 及之后的加密 1H K 线上才可见**（严禁把 D 日收盘价对齐到 D 00:00 UTC）。

实现：每条日线打上 ``available_ts = D 22:00:00 UTC``，对 1H 网格按 ``timestamp >= available_ts`` 向后
``join_asof(strategy="backward")``——开盘时间为 ``timestamp`` 的 K 线用不晚于 ``timestamp`` 的最近一条已收盘日线；
周末与美股休市日自动沿用最近已收盘值。三个标的各自对齐，所以某个标的休市而另一个开市时互不影响。

4 维宏观状态（严格按交易日向后滚动，窗口含当日、只向后看）
----------------------------------------------------------
1. ``qqq_ret_5d_z``：QQQ 5 交易日对数收益，60 交易日滚动 Z-Score，裁剪 ±5；
2. ``qqq_ma20_dist_z``：``ln(QQQ / MA20(QQQ))``，60 交易日滚动 Z-Score，裁剪 ±5；
3. ``dxy_ret_5d_z``：DXY 5 交易日对数收益，60 交易日滚动 Z-Score，裁剪 ±5；
4. ``vix_log_z``：``ln(VIX)`` 的 60 交易日滚动 Z-Score，裁剪 ±5。

“交易日”指该标的自己的日线序列（周末与休市日没有行）；Z-Score 用样本标准差（ddof=1），窗口不满 60 个交易日或
标准差为 0 时为 null。价格一律用未复权的 ``close``（``adj_close`` 另存备查）。

yfinance 是可选依赖 ``dl``，只在 :func:`fetch_macro_daily` 里惰性导入；其余函数只依赖 Polars / numpy。
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..config import UTC, get_section, parse_utc, resolve_path

MACRO_TICKERS: dict[str, str] = {"QQQ": "QQQ", "DXY": "DX-Y.NYB", "VIX": "^VIX"}  # 名称 → yfinance 代码
MACRO_NAMES: tuple[str, ...] = ("QQQ", "DXY", "VIX")
RAW_STATES: tuple[str, ...] = ("qqq_ret_5d", "qqq_ma20_dist", "dxy_ret_5d", "vix_log")
MACRO_FEATURES: tuple[str, ...] = tuple(f"{col}_z" for col in RAW_STATES)  # 模型输入的 4 维宏观状态
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {  # 每个标的提供的状态分量
    "QQQ": ("qqq_ret_5d_z", "qqq_ma20_dist_z"),
    "DXY": ("dxy_ret_5d_z",),
    "VIX": ("vix_log_z",),
}
AVAILABLE_HOUR_UTC = 22  # 交易日 D 的日线从 D 22:00:00 UTC 起可见
Z_WINDOW_DAYS = 60
Z_CLIP = 5.0
RET_DAYS = 5
MA_DAYS = 20
PRICE_COLS: tuple[str, ...] = ("open", "high", "low", "close", "adj_close", "volume")
RAW_DAILY_SCHEMA: dict[str, pl.DataType] = {
    "name": pl.String,  # QQQ | DXY | VIX
    "ticker": pl.String,  # yfinance 代码
    "date": pl.Date,  # 交易日 D（交易所当地日期）
    **{col: pl.Float64 for col in PRICE_COLS},
}
TS = pl.Datetime("us", "UTC")  # 对齐用的时间类型


@dataclass(frozen=True)
class MacroParams:
    file: Path  # 落盘的日线表（原始行情 + 清洗后的宏观状态），不入库
    start: date
    end: date
    available_hour_utc: int = AVAILABLE_HOUR_UTC
    z_window_days: int = Z_WINDOW_DAYS
    z_clip: float = Z_CLIP
    tickers: Mapping[str, str] = field(default_factory=lambda: dict(MACRO_TICKERS))  # 名称 → yfinance 代码
    proxy: str | None = None  # 拉取用的代理（如 "http://127.0.0.1:7897"）；None = 不设置

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("macro.end 不能早于 macro.start")
        if self.z_window_days < 2:
            raise ValueError("macro.z_window_days 必须 >= 2")
        if self.z_clip <= 0:
            raise ValueError("macro.z_clip 必须 > 0")
        if not 0 <= self.available_hour_utc <= 23:
            raise ValueError("macro.available_hour_utc 必须在 0..23 之间")
        if sorted(self.tickers) != sorted(MACRO_NAMES):
            raise ValueError(f"macro.tickers 必须恰好包含 {sorted(MACRO_NAMES)}")


def load_macro_params(cfg: dict, *, data_end: datetime | None, proxy: str | None = None) -> MacroParams:
    """从配置的 ``macro`` 段解析参数；``macro.end: null`` 表示与 ``data.end``（面板终点）相同。"""
    sec = get_section(cfg, "macro", default={}) or {}
    unknown = sorted(set(sec) - set(MacroParams.__dataclass_fields__))
    if unknown:
        raise ValueError(f"配置段 macro 含 MacroParams 不认识的参数: {unknown}")
    start = parse_utc(sec.get("start")) or datetime(2022, 8, 1, tzinfo=UTC)
    end = parse_utc(sec.get("end")) or data_end
    if end is None:
        raise ValueError("无法确定 macro.end：请在 macro.end 或 data.end 给出面板终点")
    return MacroParams(
        file=resolve_path(sec.get("file", "data/macro/macro_daily.parquet")),
        start=start.date(),
        end=end.date(),
        available_hour_utc=int(sec.get("available_hour_utc", AVAILABLE_HOUR_UTC)),
        z_window_days=int(sec.get("z_window_days", Z_WINDOW_DAYS)),
        z_clip=float(sec.get("z_clip", Z_CLIP)),
        tickers=dict(sec.get("tickers") or MACRO_TICKERS),
        proxy=proxy if proxy is not None else sec.get("proxy"),
    )


def available_ts_expr(hour_utc: int, *, date_col: str = "date") -> pl.Expr:
    """交易日 ``D`` 的可见时刻 ``D <hour_utc>:00:00 UTC``（直接在 UTC 上叠加小时数，不经过任何本地时区与夏令时）。"""
    return (pl.col(date_col).cast(pl.Datetime("us")) + pl.duration(hours=hour_utc)).dt.replace_time_zone("UTC")


# --------------------------------------------------------------------------------------
# 日线整理与宏观状态
# --------------------------------------------------------------------------------------
def clean_macro_daily(raw: pl.DataFrame) -> pl.DataFrame:
    """整理日线：统一类型，剔除收盘价缺失 / 非正 / 非有限的行，按 ``(name, date)`` 去重（保留最后一条）并排序。"""
    if missing := [c for c in RAW_DAILY_SCHEMA if c not in raw.columns]:
        raise ValueError(f"宏观日线缺少列: {missing}")
    out = raw.select(
        pl.col("name").cast(pl.String),
        pl.col("ticker").cast(pl.String),
        pl.col("date").cast(pl.Date),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in PRICE_COLS],
    ).filter(pl.col("close").is_not_null() & pl.col("close").is_finite() & (pl.col("close") > 0))
    return (
        out.with_columns(pl.col("adj_close").fill_null(pl.col("close")))
        .unique(subset=["name", "date"], keep="last", maintain_order=True)
        .sort(["name", "date"])
    )


def add_macro_states(daily: pl.DataFrame, params: MacroParams) -> pl.DataFrame:
    """在日线表上计算 4 维宏观状态（原始分量、Z-Score）与可见时刻 ``available_ts``。

    所有滚动量都在 ``name`` 组内按交易日向后计算：第 i 行只依赖同一标的第 i 行及之前的行。
    """
    frame = daily.sort(["name", "date"])
    name = pl.col("name")
    log_close = pl.col("close").log()
    ret_nd = log_close - log_close.shift(RET_DAYS).over(name)
    ma = pl.col("close").rolling_mean(MA_DAYS, min_samples=MA_DAYS).over(name)
    raw: dict[str, pl.Expr] = {
        "qqq_ret_5d": pl.when(name == "QQQ").then(ret_nd),
        "qqq_ma20_dist": pl.when(name == "QQQ").then(log_close - ma.log()),
        "dxy_ret_5d": pl.when(name == "DXY").then(ret_nd),
        "vix_log": pl.when(name == "VIX").then(log_close),
    }

    def zscore(value: pl.Expr) -> pl.Expr:
        std = value.rolling_std(params.z_window_days, min_samples=params.z_window_days, ddof=1).over(name)
        mean = value.rolling_mean(params.z_window_days, min_samples=params.z_window_days).over(name)
        return pl.when(std > 0).then(((value - mean) / std).clip(-params.z_clip, params.z_clip)).otherwise(None)

    out = frame.with_columns(expr.alias(col) for col, expr in raw.items())
    return out.with_columns(
        *[zscore(pl.col(col)).alias(f"{col}_z") for col in RAW_STATES],
        available_ts_expr(params.available_hour_utc).alias("available_ts"),
    )


def load_macro_daily(params: MacroParams) -> pl.DataFrame:
    """读取落盘的日线表，并按 ``params`` 重算宏观状态（状态总由原始收盘价按当前配置重算，不信任落盘的缓存列）。"""
    if not params.file.exists():
        raise FileNotFoundError(f"未找到宏观数据 {params.file}（请先执行 scripts/build_macro.py）")
    return add_macro_states(clean_macro_daily(pl.read_parquet(params.file, columns=list(RAW_DAILY_SCHEMA))), params)


# --------------------------------------------------------------------------------------
# 对齐到 1H 网格
# --------------------------------------------------------------------------------------
def align_macro_hourly(daily: pl.DataFrame, timestamps: pl.Series | Iterable) -> pl.DataFrame:
    """把宏观状态对齐到 1H 网格，返回 ``(timestamp, qqq_ret_5d_z, qqq_ma20_dist_z, dxy_ret_5d_z, vix_log_z)``。

    ``timestamps`` 是 K 线的**开盘时间**；开盘时间早于第一个可见日线的时点为 null。三个标的各自向后 asof，
    所以某标的休市的那几天沿用它自己最近一条已收盘的日线，不受其他标的是否开市影响。
    """
    missing = [n for n in MACRO_NAMES if n not in daily["name"].unique().to_list()]
    if missing:
        raise ValueError(f"宏观数据缺少标的: {missing}（需要 {list(MACRO_NAMES)}）")
    grid = (
        pl.DataFrame({"timestamp": pl.Series(timestamps).cast(TS)})
        .unique(keep="first", maintain_order=True)
        .sort("timestamp")
    )
    out = grid
    for name in MACRO_NAMES:
        cols = list(FEATURE_GROUPS[name])
        part = daily.filter(pl.col("name") == name).sort("available_ts")
        # 窗口不满 / 标准差为 0 的日子沿用该标的上一个有效值
        part = part.with_columns(pl.col(c).forward_fill() for c in cols)
        aligned = grid.join_asof(
            part.select(pl.col("available_ts").cast(TS), pl.col(cols)),
            left_on="timestamp",
            right_on="available_ts",
            strategy="backward",
        ).select("timestamp", pl.col(cols))
        out = out.join(aligned, on="timestamp", how="left")
    return out.select("timestamp", *MACRO_FEATURES)


def macro_matrix(daily: pl.DataFrame, timestamps: pl.Series | Iterable) -> np.ndarray:
    """与 ``timestamps`` 等长同序的宏观状态矩阵 ``[n, 4]``（列顺序同 :data:`MACRO_FEATURES`，缺失为 NaN）。"""
    stamps = pl.Series(timestamps)
    aligned = align_macro_hourly(daily, stamps)
    values = aligned.select(MACRO_FEATURES).to_numpy().astype(np.float64)
    lookup = dict(zip(aligned["timestamp"].to_list(), values, strict=True))
    return np.stack([lookup[ts] for ts in stamps.cast(TS).to_list()])


# --------------------------------------------------------------------------------------
# 拉取
# --------------------------------------------------------------------------------------
def fetch_macro_daily(params: MacroParams) -> pl.DataFrame:
    """用 yfinance 拉取 ``[start, end]`` 的日线，返回整理后的日线表（:func:`clean_macro_daily` 的输出）。"""
    import yfinance as yfinance  # 惰性导入：可选依赖 dl

    if params.proxy:
        yfinance.config.network.proxy = params.proxy
    frames: list[pl.DataFrame] = []
    for name, ticker in params.tickers.items():
        raw = yfinance.download(
            ticker,
            start=params.start.isoformat(),
            end=(params.end + timedelta(days=1)).isoformat(),  # yfinance 的 end 不含
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
        frames.append(_tidy_daily(raw, name, ticker))
    return clean_macro_daily(pl.concat(frames, how="vertical"))


def _tidy_daily(raw, name: str, ticker: str) -> pl.DataFrame:
    """yfinance 的日线 DataFrame（pandas，索引为交易日）→ 一行一个交易日的整洁表。"""
    import pandas as pd  # 随 yfinance 一起安装

    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise RuntimeError(f"yfinance 没有返回 {name}（{ticker}）的日线数据")
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):  # 多标的下载时列是 (字段, 代码) 两级
        frame.columns = frame.columns.get_level_values(0)
    stamps = pl.from_pandas(frame.reset_index())
    date_col = stamps.columns[0]
    col = pl.col(date_col)
    if stamps.schema[date_col].time_zone is None:  # yfinance 的日线索引是不带时区的交易所当地时间（午夜）
        col = col.dt.replace_time_zone("America/New_York")
    else:
        col = col.dt.convert_time_zone("America/New_York")
    adj = pl.col("Adj Close") if "Adj Close" in stamps.columns else pl.col("Close")
    return stamps.select(
        pl.lit(name, dtype=pl.String).alias("name"),
        pl.lit(ticker, dtype=pl.String).alias("ticker"),
        col.dt.date().alias("date"),
        pl.col("Open").alias("open"),
        pl.col("High").alias("high"),
        pl.col("Low").alias("low"),
        pl.col("Close").alias("close"),
        adj.alias("adj_close"),
        pl.col("Volume").alias("volume"),
    )


# --------------------------------------------------------------------------------------
# 体检
# --------------------------------------------------------------------------------------
TICKER_SCHEMA: dict[str, pl.DataType] = {
    "name": pl.String,
    "ticker": pl.String,
    "n_days": pl.Int64,
    "first_date": pl.Date,
    "last_date": pl.Date,
    "days_behind_end": pl.Int64,  # 面板终点 − 最后一个交易日（自然日）
    "max_gap_days": pl.Int64,  # 相邻两个交易日的最大自然日间隔
    "first_state_date": pl.Date,  # 该标的的 4 维状态分量首次全部有效的交易日
    "n_clipped": pl.Int64,  # Z-Score 触到裁剪边界的次数
}
STAT_SCHEMA: dict[str, pl.DataType] = {
    "feature": pl.String,
    "n_valid": pl.UInt32,
    "mean": pl.Float64,
    "std": pl.Float64,
    "min": pl.Float64,
    "max": pl.Float64,
}


@dataclass(frozen=True)
class MacroHealth:
    available_hour_utc: int
    z_window_days: int
    z_clip: float
    panel_end: date
    per_ticker: pl.DataFrame  # 各标的的覆盖与缺口（TICKER_SCHEMA）
    state_stats: pl.DataFrame  # 各状态分量的描述统计（裁剪后，STAT_SCHEMA）


def macro_health(daily: pl.DataFrame, params: MacroParams) -> MacroHealth:
    """宏观数据体检：各标的的交易日数、起止日期、距面板终点的滞后、最大日历缺口、首个有效状态日与裁剪次数。"""
    rows = []
    for name in MACRO_NAMES:
        part = daily.filter(pl.col("name") == name).sort("date")
        if part.height == 0:
            raise ValueError(f"宏观数据缺少标的 {name}")
        dates = part["date"]
        gaps = dates.diff().dt.total_days().drop_nulls()
        valid = part.select(pl.all_horizontal([pl.col(c).is_not_null() for c in FEATURE_GROUPS[name]]).alias("ok"))["ok"]
        first = next((i for i, flag in enumerate(valid) if flag), None)
        rows.append(
            {
                "name": name,
                "ticker": part["ticker"][0],
                "n_days": part.height,
                "first_date": dates[0],
                "last_date": dates[-1],
                "days_behind_end": (params.end - dates[-1]).days,
                "max_gap_days": int(gaps.max()) if gaps.len() else None,
                "first_state_date": None if first is None else dates[first],
                "n_clipped": int(sum((part[c].abs() >= params.z_clip).sum() for c in FEATURE_GROUPS[name])),
            }
        )
    per_ticker = pl.DataFrame(rows, schema=TICKER_SCHEMA, orient="row")
    stats = (
        daily.unpivot(on=list(MACRO_FEATURES), variable_name="feature")
        .group_by("feature")
        .agg(
            pl.col("value").is_not_null().sum().alias("n_valid"),
            pl.col("value").mean().alias("mean"),
            pl.col("value").std().alias("std"),
            pl.col("value").min().alias("min"),
            pl.col("value").max().alias("max"),
        )
        .select(pl.col(c).cast(dtype) for c, dtype in STAT_SCHEMA.items())
        .sort("feature")
    )
    return MacroHealth(
        available_hour_utc=params.available_hour_utc,
        z_window_days=params.z_window_days,
        z_clip=params.z_clip,
        panel_end=params.end,
        per_ticker=per_ticker,
        state_stats=stats,
    )


def health_summary_dict(health: MacroHealth) -> dict:
    """体检结论（可直接 JSON 序列化）。"""
    def jsonable(value):
        if isinstance(value, date | datetime):
            return value.isoformat()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    return {
        "available_hour_utc": health.available_hour_utc,
        "z_window_days": health.z_window_days,
        "z_clip": health.z_clip,
        "panel_end": health.panel_end.isoformat(),
        "tickers": {row["name"]: row["ticker"] for row in health.per_ticker.to_dicts()},
        "per_ticker": [{k: jsonable(v) for k, v in row.items()} for row in health.per_ticker.to_dicts()],
        "state_stats": [{k: jsonable(v) for k, v in row.items()} for row in health.state_stats.to_dicts()],
    }


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, date | datetime):
        return value.isoformat()
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _md_table(frame: pl.DataFrame) -> str:
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in frame.iter_rows()]
    return "\n".join(lines)


def health_to_markdown(health: MacroHealth) -> str:
    return "\n".join(
        [
            "# 宏观数据体检报告",
            "",
            f"- 标的：{', '.join(f'{n}（{t}）' for n, t in MACRO_TICKERS.items())}；价格为未复权收盘价 `close`，`adj_close` 另存备查。",
            f"- 对齐铁律：交易日 D 的日线仅在 **D {health.available_hour_utc:02d}:00:00 UTC** 及之后的 1H K 线上可见（向后 asof，周末与休市日沿用最近已收盘值）。",
            f"- 状态向量：{health.z_window_days} 交易日滚动 Z-Score（窗口含当日、ddof=1），裁剪 ±{health.z_clip:g}；窗口不满或标准差为 0 时为 null。",
            f"- 面板终点：{health.panel_end.isoformat()}（`days_behind_end` 为最后交易日到面板终点的自然日数，正常为 0 ~ 3）。",
            "",
            "## 各标的覆盖",
            "",
            _md_table(health.per_ticker),
            "",
            "## 宏观状态描述统计（裁剪后）",
            "",
            _md_table(health.state_stats),
            "",
        ]
    )


# --------------------------------------------------------------------------------------
# 合成宏观日线（单测与冒烟用，不联网）
# --------------------------------------------------------------------------------------
def make_synthetic_macro(params: MacroParams, *, seed: int = 0) -> pl.DataFrame:
    """工作日有行情的合成宏观日线：QQQ / DXY / VIX 的对数价格做带均值回复的随机游走（只用于跑通流程，指标无意义）。"""
    days = np.arange(np.datetime64(params.start.isoformat()), np.datetime64(params.end.isoformat()) + np.timedelta64(1, "D"))
    days = days[np.is_busday(days)]
    rng = np.random.default_rng(seed)
    rows: list[pl.DataFrame] = []
    for name, level, vol, reversion in (
        ("QQQ", math.log(300.0), 0.012, 0.0),
        ("DXY", math.log(105.0), 0.004, 0.02),
        ("VIX", math.log(20.0), 0.08, 0.05),
    ):
        shocks = rng.normal(0.0, vol, days.size)
        log_price = np.empty(days.size)
        x = level
        for i, shock in enumerate(shocks):
            x = level + (x - level) * (1.0 - reversion) + shock
            log_price[i] = x
        close = np.exp(log_price)
        open_ = np.exp(log_price + rng.normal(0.0, vol / 3.0, days.size))
        rows.append(
            pl.DataFrame(
                {
                    "name": pl.Series([name] * days.size, dtype=pl.String),
                    "ticker": pl.Series([params.tickers[name]] * days.size, dtype=pl.String),
                    "date": pl.Series(days).cast(pl.Date),
                    "open": open_,
                    "high": np.maximum(open_, close) * 1.002,
                    "low": np.minimum(open_, close) * 0.998,
                    "close": close,
                    "adj_close": close,
                    "volume": rng.uniform(1e6, 1e8, days.size),
                }
            )
        )
    return clean_macro_daily(pl.concat(rows, how="vertical"))
