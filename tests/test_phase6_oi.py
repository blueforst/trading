"""阶段六支柱 C（OI 爆仓出清 / 拥挤反转）的数据底座、币池、信号、引擎、编排与隔离测试（docs/PHASE6_TRI_PILLAR_SPEC.md 第 2、3 节）。

覆盖：
1. **metrics 归档解析**：``2026-06-25`` 跨日重复的 ``00:00:00`` 标签去重（保留数值有效且靠后者）与 ``[H:00, H:55]`` 严格截断
   （注入 ``(H+1):00:00`` 极端值，小时 ``H`` 的聚合结果逐位不变）；毫秒时间戳精度锁定（写盘 / DuckDB 读回都不退化成微秒）；
   下载器的断点续传、404 与失败记录；
2. **月度 Top 20 币池**：四项条件逐项生效、按 ADV 降序、只看月初截断时刻之前的历史；
3. **4H 特征**：聚合规则（最后一个有效值、至多前向填充 1 根柱）与 EMA20 / ATR20 / 币本位 OI 变化率 / 滚动 Z-score /
   资金费率分位 / 主动买卖失衡 / 企稳形态的逐柱手算校验；
4. **引擎**：两套机制的入场条件（含边界与缺值）、定仓与杠杆截断、三种离场（回归 EMA20 止盈、72h 时间止损、2.5×ATR 硬止损
   含跳空与成交当小时）、冷静期、缺线强平、资金费入账、``|dist|`` 排序与持仓上限；
5. **零前视**：篡改截断时刻之后一根 K 线起的永续 / metrics / 资金费率，币池、信号、行情、账本与已了结的记录逐元素不变；
6. 配置常数锁定、指标口径与分支一逐位一致、编排与命令行冒烟、分支隔离（AST）。
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.build_metrics import main as metrics_cli
from scripts.run_phase6_oirev import main as oirev_cli
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta  # 仅用于对照指标口径（测试可以跨分支，源码不行）
from src.cta.pipeline import concentration_audit as cta_concentration_audit
from src.data.synthetic import make_synthetic_panel
from src.oi_rev import backtester as ob
from src.oi_rev import metrics as om
from src.oi_rev import metrics_data as md
from src.oi_rev import pipeline as ov
from src.oi_rev import signals as osig
from src.oi_rev import universe as ou
from test_phase4_cta import panel_from
from test_phase5_carry import HOUR, T0, assert_identical, assert_tables_well_formed, tamper

UTC = dt.timezone.utc
TS = pl.Datetime("ms", "UTC")
SYM, OTHER = "AAA/USDT:USDT", "BBB/USDT:USDT"
FEE = 0.0008
QV = 5_000_000.0  # panel_from 缺省的每小时成交额
O1_CONFIG = "configs/oi_rev/p6_oirev_o1_baseline.yaml"
O2_CONFIG = "configs/oi_rev/p6_oirev_o2_long_only.yaml"
METRICS_CONFIG = "configs/metrics.yaml"
DETAILS = ("hourly_ledger.csv", "daily_nav.csv", "trades.csv", "vol_scale_history.csv", "monthly_pools.csv", "signals_4h.csv")
# 机制 A 做多 / 机制 B 做空的全部条件都成立的一根信号柱（价格 100、ATR 2 → ATR% 2%，单笔权重 0.6% / (2.5 × 2%) = 12%）
LONG_SIGNAL = dict(dist_ema20_atr=-2.5, oi_chg_12h=-0.10, oi_chg_12h_z=-2.0, funding_pct_rank_180=0.2, stabilize_long=True)
SHORT_SIGNAL = dict(
    dist_ema20_atr=2.5, oi_chg_24h=0.12, funding_pct_rank_180=0.9, funding_last=0.0005, delta_ratio=-0.2, stabilize_short=True
)


def at(hours: int, start: dt.datetime = T0) -> dt.datetime:
    return start + dt.timedelta(hours=hours)


# --------------------------------------------------------------------------------------
# 手工构造行情、metrics 与 4H 信号柱
# --------------------------------------------------------------------------------------
def flat(n: int, price: float = 100.0) -> dict[int, tuple]:
    """``n`` 根价格恒定的 1H K 线：``小时 -> (open, high, low, close, funding_rate)``。"""
    return {h: (price, price, price, price, 0.0) for h in range(n)}


def sig(close_hour: int, *, symbol: str = SYM, start: dt.datetime = T0, **overrides) -> dict:
    """一根在 ``close_hour`` 闭合的 4H 信号柱；缺省值（价格 100、EMA 101、ATR 2）不触发任何信号，也不触发多单止盈。"""
    atr, close = overrides.pop("atr", 2.0), overrides.pop("close", 100.0)
    row: dict = {
        "symbol": symbol, "close_time": at(close_hour, start), "close": close, "ema_20": close + 1.0, "atr_20": atr,
        "atr_pct": atr / close, "dist_ema20_atr": 0.0, "oi_chg_12h": 0.0, "oi_chg_24h": 0.0, "oi_chg_12h_z": 0.0,
        "funding_pct_rank_180": 0.5, "funding_last": 0.0, "delta_ratio": 0.0, "stabilize_long": False, "stabilize_short": False,
    }
    row.update(overrides)
    return row


def signals(rows: list[dict]) -> pl.DataFrame:
    floats = [name for name in ob.SIGNAL_VALUE_COLUMNS if name not in ("stabilize_long", "stabilize_short")]
    schema = {"symbol": pl.String, "close_time": TS, **dict.fromkeys(floats, pl.Float64), "stabilize_long": pl.Boolean, "stabilize_short": pl.Boolean}
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def run(
    n_hours: int, rows: list[dict], bars: dict[str, dict[int, tuple]] | None = None, *, rules=None, sizing=None, engine=None, pools=None,
    fee: float = FEE, fee_taker: float | None = None, start: dt.datetime = T0,
) -> ob.OiResult:
    """独立账本回放：``bars`` 缺省是 SYM 价格恒定在 100 的行情，也可以直接给 SYM 的逐小时 K 线（``{小时: K 线}``）或
    ``{symbol: {小时: K 线}}``；``pools`` 缺省只含行情里出现的合约。"""
    world = {SYM: flat(n_hours)} if bars is None else ({SYM: bars} if SYM not in bars else bars)
    panel = panel_from(world, start=start)
    symbols = sorted(world)
    end = at(n_hours - 1, start)
    return ob.run_oi_backtest(
        ob.build_oi_bars(panel, symbols, start, end), signals(rows), pools if pools is not None else {start: symbols},
        rules or ob.OiRules(), sizing or ob.OiSizing(), engine or ob.OiEngineParams(), fee, fee_taker=fee_taker,
    )


def closed(result: ob.OiResult) -> pl.DataFrame:
    return result.trades.filter(~pl.col("is_open"))


def row(result: ob.OiResult, hour: int) -> dict:
    return result.ledger.row(hour, named=True)


def metrics_frame(oi: dict[str, dict[int, float]], *, start: dt.datetime = T0) -> pl.DataFrame:
    """1H metrics 面板：``symbol -> {小时偏移: 币本位持仓量}``（其余列取正常值；持仓量 <= 0 视为无效）。"""
    rows = [
        {
            "timestamp": at(hour, start), "symbol": symbol, "oi_contracts": value, "oi_value_usd": value * 100.0,
            "top_ls_acc_ratio": 1.6, "top_ls_pos_ratio": 1.2, "all_ls_acc_ratio": 2.2, "taker_ls_vol_ratio": 1.1, "n_samples_5m": 12,
        }
        for symbol, hours in oi.items() for hour, value in sorted(hours.items())
    ]
    return pl.DataFrame(rows, schema=md.METRICS_SCHEMA)


def five_minute(rows: list[tuple], *, symbol: str = "X/USDT:USDT") -> pl.DataFrame:
    """:func:`md.aggregate_hourly` 的输入。每行 ``(纪元毫秒, oi, oi_value, top_ls_acc, top_ls_pos, all_ls_acc, taker 比, 文件日期, 行号)``。"""
    names = ["create_time", *md.VALUE_COLUMNS, "_day", "_row"]
    columns = {name: [item[index] for item in rows] for index, name in enumerate(names)}
    return (
        pl.DataFrame(columns).with_columns(pl.lit(symbol).alias("symbol"))
        .select("symbol", "create_time", *[pl.col(name).cast(pl.Float64) for name in md.VALUE_COLUMNS], pl.col("_day"), pl.col("_row"))
    )


def ms(day: str, clock: str) -> int:
    return int(dt.datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=UTC).timestamp() * 1000)


# ======================================================================================
# 一、metrics 归档：跨日重复、严格截断、毫秒精度
# ======================================================================================
def boundary_rows(*, earlier_file_valid: bool, extreme: bool) -> pl.DataFrame:
    """跨过语义变更日（2026-06-25）的一小段 5 分钟行。

    * 前一日文件（``_day = 20260624``，区间结束时间标签）的末尾多一行次日 ``00:00:00`` 的标签，持仓量 700（或 ``-1`` 无效）；
    * 次日文件（``_day = 20260625``，区间开始时间标签）的 ``00:00:00`` 有一行有效（700）与一行无效的重复（``-1``），
      另外只在 ``10:00 / 10:30 / 10:55`` 与 ``11:00:00`` 各有一行；``11:00:00`` 那一行可以带极端值。
    """
    day = "2026-06-25"
    normal = (1.0, 1.0, 1.0, 1.0)
    earlier = 700.0 if earlier_file_valid else -1.0
    rows = [
        (ms("2026-06-24", "23:55:00"), 600.0, 6.0e4, *normal, 20260624, 0),
        (ms(day, "00:00:00"), earlier, 7.0e4, *normal, 20260624, 1),  # 前一日文件里的次日 00:00
        (ms(day, "00:00:00"), 700.0, 7.0e4, *normal, 20260625, 0),  # 次日文件：同一标签的有效行
        (ms(day, "00:00:00"), -1.0, 7.0e4, *normal, 20260625, 1),  # 与它同一文件里的无效重复行
        (ms(day, "10:00:00"), 800.0, 8.0e4, 2.0, 1.5, 2.5, 1.0, 20260625, 2),
        (ms(day, "10:30:00"), 810.0, 8.1e4, 2.1, 1.6, 2.6, 3.0, 20260625, 3),
        (ms(day, "10:55:00"), 820.0, 8.2e4, 2.2, None, 2.7, 5.0, 20260625, 4),
        (ms(day, "11:00:00"), 1e15 if extreme else 900.0, 9.0e19 if extreme else 9.0e4, 9.0, 9.0, 9.0, 1e9 if extreme else 1.0, 20260625, 5),
    ]
    return five_minute(rows)


@pytest.mark.parametrize("earlier_file_valid", [True, False])
def test_cross_day_midnight_duplicate_keeps_the_valid_row(earlier_file_valid: bool):
    hourly, stats = md.aggregate_hourly(boundary_rows(earlier_file_valid=earlier_file_valid, extreme=False))
    midnight = hourly.filter(pl.col("timestamp") == dt.datetime(2026, 6, 25, tzinfo=UTC)).row(0, named=True)
    assert stats == {"n_raw_rows": 8, "n_outside_window": 0, "n_duplicates_removed": 2, "n_cross_day_duplicates": 1}
    assert midnight["oi_contracts"] == 700.0 and midnight["oi_value_usd"] == 7.0e4 and midnight["n_samples_5m"] == 1
    assert hourly.schema["timestamp"] == TS  # 留下的始终是那个有效值；来自前一日文件的重复行计入跨日重复


@pytest.mark.parametrize("earlier_file_valid", [True, False])
def test_next_hour_label_never_leaks_into_hour_h(earlier_file_valid: bool):
    clean, _ = md.aggregate_hourly(boundary_rows(earlier_file_valid=earlier_file_valid, extreme=False))
    injected, stats = md.aggregate_hourly(boundary_rows(earlier_file_valid=earlier_file_valid, extreme=True))
    hour_h = dt.datetime(2026, 6, 25, 10, tzinfo=UTC)
    mine = clean.filter(pl.col("timestamp") == hour_h).row(0, named=True)
    assert mine["oi_contracts"] == 820.0 and mine["n_samples_5m"] == 3  # 只用 10:00 / 10:30 / 10:55 三个样本，取最后一个有效值
    assert mine["top_ls_pos_ratio"] == 1.6  # 该列最后一个样本为空：取它之前最后一个有效值
    assert mine["taker_ls_vol_ratio"] == pytest.approx((1.0 + 3.0 + 5.0) / 3.0)  # 算术均值
    assert clean.filter(pl.col("timestamp") == hour_h).equals(injected.filter(pl.col("timestamp") == hour_h))  # 注入极端值后逐位不变
    # (H+1):00:00 的样本归入小时 H + 1
    assert injected.filter(pl.col("timestamp") == hour_h + HOUR).row(0, named=True)["oi_contracts"] == 1e15
    assert stats["n_outside_window"] == 0  # 次日 00:00:00 的标签落在次日 0 点的窗口里，不是被截掉的行


def test_aggregate_hourly_drops_invalid_hours_and_keeps_the_later_valid_duplicate():
    rows = five_minute([
        (ms("2026-06-24", "12:00:00"), 100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20260624, 0),
        (ms("2026-06-24", "12:30:00"), 130.0, 1.0, 1.0, None, 1.0, 1.0, 20260624, 5),
        (ms("2026-06-24", "12:30:00"), 131.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20260624, 9),  # 同一键：后一行各列都有效，留它
        (ms("2026-06-24", "12:45:00"), None, 1.0, 1.0, 1.0, 1.0, 7.0, 20260624, 10),  # 持仓量无效，但比值列有效
        (ms("2026-06-24", "13:00:00"), 999.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20260624, 11),
        (ms("2026-06-24", "14:10:00"), -5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20260624, 12),  # 这一小时唯一的样本无效：不出行
    ])
    hourly, stats = md.aggregate_hourly(rows)
    noon = hourly.filter(pl.col("timestamp") == dt.datetime(2026, 6, 24, 12, tzinfo=UTC)).row(0, named=True)
    one_pm = hourly.filter(pl.col("timestamp") == dt.datetime(2026, 6, 24, 13, tzinfo=UTC)).row(0, named=True)
    assert noon["oi_contracts"] == 131.0 and noon["n_samples_5m"] == 2
    assert noon["top_ls_pos_ratio"] == 1.0 and noon["all_ls_acc_ratio"] == 1.0  # 各列各自取最后一个有效值
    assert noon["taker_ls_vol_ratio"] == pytest.approx((1.0 + 1.0 + 7.0) / 3.0)
    assert one_pm["oi_contracts"] == 999.0 and one_pm["n_samples_5m"] == 1
    assert hourly.height == 2 and stats["n_duplicates_removed"] == 1 and stats["n_cross_day_duplicates"] == 0


def test_panel_timestamp_stays_in_milliseconds_on_disk_and_through_duckdb(tmp_path):
    raw_root, panel_dir = tmp_path / "raw", tmp_path / "panel"
    for (raw_symbol, day), frame in md.synthetic_archives().items():
        md.write_metrics_zip(md.zip_path(raw_root, raw_symbol, day), frame)
    report, frame = md.build_metrics_panel(raw_root, panel_dir, start=md.SMOKE_START, end=md.SMOKE_END, return_frame=True)
    on_disk = pl.read_parquet(md.metrics_partition_path(panel_dir, 2024, 1))
    read_back = md.read_metrics_panel(panel_dir)
    assert on_disk.schema["timestamp"] == read_back.schema["timestamp"] == frame.schema["timestamp"] == TS
    assert report.n_rows == frame.height == 24 * 3 * len(md.SMOKE_SYMBOLS) and read_back.select(frame.columns).equals(frame)
    perp_like = frame.select("symbol", "timestamp").with_columns(pl.lit(1.0).alias("close"))  # 永续面板的 timestamp 同为毫秒
    joined = perp_like.join(read_back.select("symbol", "timestamp", "oi_contracts"), on=["symbol", "timestamp"], how="left")
    assert joined["oi_contracts"].null_count() == 0  # 与毫秒面板按 (symbol, timestamp) 连接不会错位


def test_synthetic_archive_traps_are_neutralised(tmp_path):
    """合成归档里埋的两处陷阱：跨日重复的 00:00:00（前一日文件里的值是次日的 7 倍）与 (H+1):00:00 的极端值。"""
    raw_root, panel_dir = tmp_path / "raw", tmp_path / "panel"
    archives = md.synthetic_archives()
    for (raw_symbol, day), frame in archives.items():
        md.write_metrics_zip(md.zip_path(raw_root, raw_symbol, day), frame)
    report, frame = md.build_metrics_panel(raw_root, panel_dir, start=md.SMOKE_START, end=md.SMOKE_END, return_frame=True)
    assert report.n_duplicates_removed == 6 and report.n_cross_day_duplicates == 3  # 每个合约：前一日文件的 00:00 行 + 次日文件里的无效重复行
    midnight_ms = int(dt.datetime(2024, 1, 2, tzinfo=UTC).timestamp() * 1000)
    extreme_ms = midnight_ms + (md.SMOKE_HOUR + 1) * md.HOUR_MS
    hour_h = dt.datetime(2024, 1, 2, md.SMOKE_HOUR, tzinfo=UTC)
    for raw_symbol in md.SMOKE_SYMBOLS:
        symbol = md.from_vision_symbol(raw_symbol)
        second = archives[(raw_symbol, md.SMOKE_DAYS[1])]
        own = second.filter((pl.col("create_time") == midnight_ms) & (pl.col("oi_contracts") > 0.0))
        assert own.height == 1  # 次日文件自己的 00:00 行有效，另一行是 -1
        hour0 = frame.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == dt.datetime(2024, 1, 2, tzinfo=UTC)))
        assert hour0.height == 1 and hour0.row(0, named=True)["oi_contracts"] == own.row(0, named=True)["oi_contracts"]
        assert hour0.row(0, named=True)["n_samples_5m"] == 1
        with_extreme, _ = md.read_metrics_zip(md.zip_path(raw_root, raw_symbol, md.SMOKE_DAYS[1]))
        assert with_extreme.filter(pl.col("create_time") == extreme_ms)["oi_contracts"].to_list() == [1e15]
        restored = with_extreme.with_columns(
            pl.when(pl.col("create_time") == extreme_ms).then(123.0).otherwise(pl.col("oi_contracts")).alias("oi_contracts")
        )
        left, right = md.aggregate_hourly(restored)[0], md.aggregate_hourly(with_extreme)[0]
        assert left.height == right.height == 24 and left.filter(pl.col("timestamp") == hour_h).equals(right.filter(pl.col("timestamp") == hour_h))
        # (H+1):00:00 的极端值归入小时 H + 1，而那一小时取的是最后一个有效样本（H+1:55），所以小时 H + 1 也不受影响
        assert left.filter(pl.col("timestamp") == hour_h + HOUR).equals(right.filter(pl.col("timestamp") == hour_h + HOUR))
        assert left.filter(pl.col("timestamp") == hour_h + HOUR).row(0, named=True)["n_samples_5m"] == 12
    assert frame.select(pl.struct("symbol", "timestamp").n_unique()).item() == frame.height  # 面板里没有重复键


def test_ingestor_resumes_skips_404_and_records_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda seconds: None)  # 重试退避不真的等待
    day = dt.date(2025, 1, 14)
    later = day + dt.timedelta(days=1)
    blobs: dict[tuple[str, dt.date], bytes] = {}
    for date_ in (day, later):  # 只有 BTCUSDT 的两个归档存在；AAAUSDT 的两天都是 HTTP 404
        path = tmp_path / "blob" / f"BTCUSDT-{date_}.zip"
        md.write_metrics_zip(path, md._five_minute_day("BTCUSDT", date_, np.random.default_rng(1), oi=1000.0))
        blobs[("BTCUSDT", date_)] = path.read_bytes()
    broken: set[tuple[str, dt.date]] = {("BTCUSDT", later)}
    calls: list[tuple[str, dt.date]] = []

    def fetcher(url: str, timeout: int) -> bytes | None:
        match = re.fullmatch(r".*/([A-Z0-9]+)/\1-metrics-(\d{4}-\d{2}-\d{2})\.zip", url)  # .../<RAW>/<RAW>-metrics-YYYY-MM-DD.zip
        assert match is not None, url
        key = (match[1], dt.date.fromisoformat(match[2]))
        calls.append(key)
        if key in broken:
            raise OSError("SSL: UNEXPECTED_EOF_WHILE_READING")
        return blobs.get(key)  # None = HTTP 404

    candidates = pl.DataFrame({
        "symbol": ["BTC/USDT:USDT", "AAA/USDT:USDT"], "raw_symbol": ["BTCUSDT", "AAAUSDT"],
        "first_ts": [dt.datetime(2025, 1, 14, tzinfo=UTC)] * 2, "last_ts": [dt.datetime(2025, 1, 15, tzinfo=UTC)] * 2,
    })
    config = replace(
        md.load_metrics_config(load_config(METRICS_CONFIG)), raw_root=tmp_path / "raw", start=day, end=later, max_workers=2, max_attempts=2
    )
    first = md.MetricsIngestor(config, fetcher=fetcher, show_progress=False).run(candidates)
    assert (first.n_downloaded, first.n_existing, first.n_missing, first.n_failed) == (1, 0, 2, 1) and not first.ok
    assert first.n_rows == 288 and first.failures == [("BTC/USDT:USDT", "2025-01-15", "OSError: SSL: UNEXPECTED_EOF_WHILE_READING")]
    kept = tmp_path / "raw" / "raw" / "BTCUSDT" / "BTCUSDT-metrics-2025-01-14.zip"
    assert sorted(path.relative_to(tmp_path / "raw").as_posix() for path in (tmp_path / "raw").rglob("*.zip")) == [kept.relative_to(tmp_path / "raw").as_posix()]
    status = json.loads(first.status_path.read_text(encoding="utf-8"))["symbols"]
    assert status["BTCUSDT"]["failed_days"] == ["2025-01-15"] and status["BTCUSDT"]["n_failed"] == 1
    assert status["AAAUSDT"]["missing_days"] == ["2025-01-14", "2025-01-15"] and status["AAAUSDT"]["n_missing"] == 2
    assert calls.count(("BTCUSDT", later)) == config.max_attempts  # 每个文件最多尝试 max_attempts 次
    # 断点续传：已落盘的直接跳过，上次 404 的不再请求，失败的在修好之后补齐
    calls.clear()
    broken.clear()
    second = md.MetricsIngestor(config, fetcher=fetcher, show_progress=False).run(candidates)
    assert (second.n_downloaded, second.n_existing, second.n_missing, second.n_failed) == (1, 1, 2, 0) and second.ok
    assert calls == [("BTCUSDT", later)]
    # 下载后先解析校验：坏文件不落盘、记为失败，磁盘上原有的好文件原样保留
    good = blobs[("BTCUSDT", day)]
    blobs[("BTCUSDT", day)] = b"PK\x03\x04 not a real archive"
    third = md.MetricsIngestor(replace(config, force=True), fetcher=fetcher, show_progress=False).run(candidates)
    assert (third.n_downloaded, third.n_existing, third.n_missing, third.n_failed) == (1, 0, 2, 1)
    assert kept.read_bytes() == good


# ======================================================================================
# 二、月度币池
# ======================================================================================
def test_monthly_universe_applies_the_four_gates_causally():
    start = at(-48)  # 2023-12-30 00:00；第 47 小时 = 2023-12-31 23:00 = 月初截断时刻

    def bars(quote_volume: float, hours=range(48)) -> dict[int, tuple]:
        return {h: (100.0, 100.0, 100.0, 100.0, 0.0, quote_volume) for h in hours}

    history = {
        "A/USDT:USDT": bars(5e6),  # 四项全过：小时成交额 500 万 → 日化 ADV 1.2 亿（口径同裁判层：窗口均值 × 24）
        "F/USDT:USDT": bars(2e6),  # 日化 ADV 4,800 万；metrics 在窗口里缺 2/24 = 8.3% ≤ 10%：合格
        "B/USDT:USDT": bars(5e6, range(47)),  # 上市不足 48 根有效 K 线
        "C/USDT:USDT": bars(5e6),  # metrics 缺 4/24 = 16.7% > 10%
        "D/USDT:USDT": bars(5e6, [h for h in range(-10, 48) if h not in (30, 40)]),  # 窗口内 K 线缺 2/24 = 8.3% > 5%
        "E/USDT:USDT": bars(4e4),  # 日化 ADV 96 万 < 100 万
    }
    metrics = metrics_frame({
        "A/USDT:USDT": dict.fromkeys(range(48), 1000.0), "B/USDT:USDT": dict.fromkeys(range(48), 1000.0),
        "C/USDT:USDT": dict.fromkeys(range(44), 1000.0), "D/USDT:USDT": dict.fromkeys(range(48), 1000.0),
        "E/USDT:USDT": dict.fromkeys(range(48), 1000.0),
        "F/USDT:USDT": {**dict.fromkeys(range(46), 1000.0), 46: 0.0},  # 一行持仓量为 0（无效）+ 一行缺失
    }, start=start)
    params = ou.OiUniverseParams(min_list_bars=48, adv_window_bars=24, min_adv_usd=1e6, top_n=2, missing_window_bars=24)
    frame = ou.monthly_universes(panel_from(history, start=start), metrics, T0, T0, params)
    assert frame.height == 6 and frame["month_start"].unique().to_list() == [T0]
    assert dict(zip(frame["symbol"], frame["reason"], strict=True)) == {
        "A/USDT:USDT": None, "F/USDT:USDT": None, "B/USDT:USDT": ou.REASON_LISTING, "C/USDT:USDT": ou.REASON_METRICS,
        "D/USDT:USDT": ou.REASON_KLINE, "E/USDT:USDT": ou.REASON_ADV,
    }
    mine = frame.filter(pl.col("symbol") == "A/USDT:USDT").row(0, named=True)
    assert (mine["pool_rank"], mine["adv_usd"], mine["n_valid_bars_cum"]) == (1, 5e6 * 24, 48)
    assert (mine["bars_in_window_kline"], mine["bars_in_window_metrics"], mine["missing_ratio_kline"], mine["missing_ratio_metrics"]) == (24, 24, 0.0, 0.0)
    late = frame.filter(pl.col("symbol") == "D/USDT:USDT").row(0, named=True)
    assert late["n_valid_bars_cum"] == 56 and late["bars_in_window_kline"] == 22
    few = frame.filter(pl.col("symbol") == "F/USDT:USDT").row(0, named=True)
    assert few["pool_rank"] == 2 and few["bars_in_window_metrics"] == 22 and few["missing_ratio_metrics"] == pytest.approx(2 / 24)
    assert few["adv_usd"] == pytest.approx(2e6 * 24, rel=1e-12)  # ADV 与 metrics 缺失无关：窗口里全部 K 线都计入
    assert ou.pool_members(frame, 2) == {T0: ["A/USDT:USDT", "F/USDT:USDT"]}  # 按 ADV 降序
    # 因果：截断时刻之后再来 48 根价格与成交额都离谱的 K 线、以及翻倍的持仓量，这个月初的截面逐位不变
    after = {h: (1e6, 2e6, 1.0, 1.5e6, 0.01, 1e12) for h in range(48, 96)}
    extended = {symbol: {**rows, **after} for symbol, rows in history.items()}
    wild = metrics.with_columns(
        pl.when(pl.col("timestamp") >= T0).then(pl.col("oi_contracts") * 500.0).otherwise(pl.col("oi_contracts")).alias("oi_contracts")
    )
    again = ou.monthly_universes(panel_from(extended, start=start), wild, T0, at(24 * 45), params)
    assert again["month_start"].n_unique() == 2 and again.filter(pl.col("month_start") == T0).equals(frame)


def test_pool_symbol_count_is_the_union_of_monthly_members_not_every_ranked_contract():
    """有过名次 ≠ 入池：合格合约都有名次，只有名次 ≤ Top N 的才是当月成员；币池合约数只数各月成员的并集。"""
    frame = pl.DataFrame(
        {
            "month_start": pl.Series([T0, T0, T0, at(24 * 31), at(24 * 31)], dtype=ou.TS),
            "symbol": ["A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT", "A/USDT:USDT", "D/USDT:USDT"],
            "pool_rank": pl.Series([1, 2, 3, 1, 2], dtype=pl.UInt32),
        }
    )
    pools = ou.pool_members(frame, 2)
    assert pools == {T0: ["A/USDT:USDT", "B/USDT:USDT"], at(24 * 31): ["A/USDT:USDT", "D/USDT:USDT"]}
    assert frame.filter(pl.col("pool_rank").is_not_null())["symbol"].n_unique() == 4  # 有名次的合格合约
    assert ov.OiInputs(universes=frame, pools=pools, signals=None, bars=None, btc_ret=None).n_symbols == 3


# ======================================================================================
# 三、4H 聚合与特征
# =================================================================================------
def test_aggregate_bars_keeps_last_valid_metrics_and_forward_fills_at_most_one_bar():
    bars = flat(32)
    bars[6] = (100.0, 100.0, 100.0, 100.0, 0.0001)
    panel = panel_from({SYM: bars})
    oi = {h: 1000.0 + h for h in range(32)}
    oi[11] = -1.0  # 第 2 根柱最后一根 1H 的持仓量为负（无效）
    for h in range(16, 28):  # 第 4、5 根柱整根没有 metrics
        del oi[h]
    frame = osig.aggregate_bars(panel, metrics_frame({SYM: oi}), osig.OiSignalParams())
    assert frame.height == 8 and frame["n_bars"].to_list() == [4] * 8
    assert frame["bar_time"].to_list() == [at(4 * k) for k in range(8)] and frame["close_time"].to_list() == [at(4 * (k + 1)) for k in range(8)]
    assert frame["oi_contracts"].to_list() == [1003.0, 1007.0, 1010.0, 1015.0, 1015.0, None, None, 1031.0]  # 第 4 根沿用上一根，之后连续缺失不补
    assert frame["funding_last"].to_list() == [None] + [0.0001] * 7  # 最近一次非零结算的资金费率向前填充
    assert frame["quote_volume"].to_list() == [4 * QV] * 8
    assert osig.aggregate_bars(panel, metrics_frame({SYM: oi}), osig.OiSignalParams(oi_ffill_limit=0))["oi_contracts"].to_list()[4:6] == [None, None]
    sparse = panel.filter(~pl.col("timestamp").is_in([at(12), at(13), at(14)]))  # 第 3 根柱只剩 1 根有效 K 线
    dropped = osig.aggregate_bars(sparse, metrics_frame({SYM: oi}), osig.OiSignalParams())
    assert dropped.height == 7 and at(16) not in dropped["close_time"].to_list()


def test_features_match_an_independent_bar_by_bar_computation():
    """200 根 4H 柱（每根 = 四根相同的 1H K 线）：前 20 根价格 100，第 20 根跳到 110，之后余弦回落；第 100~104 根是带影线的 K 线。"""
    n = 200
    index = np.arange(n)
    close = np.where(index < 20, 100.0, np.where(index == 20, 110.0, 100.0 + 10.0 * np.cos((index - 20) / 5.0)))
    opens, high, low = close.copy(), close.copy(), close.copy()
    for k, (o, h, l, c) in {100: (100.0, 104.0, 99.0, 103.0), 101: (103.0, 103.5, 98.0, 100.0), 102: (100.0, 101.0, 96.0, 98.5),
                            103: (98.5, 106.0, 98.0, 104.4), 104: (104.0, 105.0, 103.0, 103.2)}.items():
        opens[k], high[k], low[k], close[k] = o, h, l, c
    rates = np.array([0.0001 if k <= 178 else 0.0002 for k in range(n)])
    panel = panel_from({SYM: {4 * k + j: (opens[k], high[k], low[k], close[k], rates[k]) for k in range(n) for j in range(4)}}).with_columns(
        pl.when(pl.col("timestamp") >= at(4 * 30)).then(pl.col("quote_volume") * 0.25).otherwise(pl.col("taker_buy_quote_volume"))
        .alias("taker_buy_quote_volume")
    )
    oi_of_bar = {k: 1000.0 + 10.0 * ((5 * k) % 17) for k in range(n) if k not in (70, 80, 81)}  # 70 / 80 各缺一整根，81 连续第二根
    panel_metrics = metrics_frame({SYM: {4 * k + j: value for k, value in oi_of_bar.items() for j in range(4)}})
    frame = osig.compute_signals(panel, panel_metrics, osig.OiSignalParams())
    assert frame.height == n and frame.columns == list(osig.SIGNAL_COLUMNS)
    # ---- 独立重算（只用逐柱循环）----
    filled = np.array([oi_of_bar.get(k, np.nan) for k in range(n)])
    for k in (70, 80):  # 缺一整根柱时沿用上一根柱的值；连续第二根缺失为 NaN
        filled[k] = filled[k - 1]
    ema, atr, true_range = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    level = close[0]
    for k in range(n):
        if k:
            level = level + (2.0 / 21.0) * (close[k] - level)
            true_range[k] = max(high[k] - low[k], abs(high[k] - close[k - 1]), abs(low[k] - close[k - 1]))
        if k >= 19:
            ema[k] = level
        if k >= 20:
            atr[k] = true_range[k - 19 : k + 1].mean()
    change12 = np.array([filled[k] / filled[k - 3] - 1.0 if k >= 3 else np.nan for k in range(n)])
    change24 = np.array([filled[k] / filled[k - 6] - 1.0 if k >= 6 else np.nan for k in range(n)])
    z = np.full(n, np.nan)
    for k in range(n):
        window = change12[k - 59 : k + 1] if k >= 59 else change12[:0]
        if k >= 59 and np.isfinite(window).all():
            z[k] = (change12[k] - window.mean()) / (window.std(ddof=1) + 1e-9)
    rank = np.full(n, np.nan)
    for k in range(179, n):  # 窗口含当前柱；当前值与自己并列，贡献 0.5
        rank[k] = (sum(rates[j] < rates[k] for j in range(k - 179, k + 1)) + 0.5 * sum(rates[j] == rates[k] for j in range(k - 179, k + 1))) / 180.0
    assert np.isnan(ema[:19]).all() and np.isnan(atr[:20]).all() and np.isnan(z[:62]).all() and np.isnan(rank[:179]).all()
    for name, expected in (("ema_20", ema), ("atr_20", atr), ("true_range", true_range), ("oi_chg_12h", change12), ("oi_chg_24h", change24),
                           ("oi_chg_12h_z", z), ("funding_pct_rank_180", rank)):
        np.testing.assert_allclose(frame[name].to_numpy(), expected, rtol=1e-9, atol=0, equal_nan=True, err_msg=name)
    # ---- 几个能手算的定点 ----
    assert frame["atr_20"][20] == pytest.approx(10.0 / 20.0) and frame["ema_20"][20] == pytest.approx(100.0 + 10.0 * 2.0 / 21.0)
    assert frame["dist_ema20_atr"][20] == pytest.approx((110.0 - (100.0 + 10.0 * 2.0 / 21.0)) / 0.5) and frame["atr_pct"][20] == pytest.approx(0.5 / 110.0)
    assert frame["oi_chg_12h"][30] == pytest.approx(oi_of_bar[30] / oi_of_bar[27] - 1.0) and frame["oi_chg_24h"][30] == pytest.approx(oi_of_bar[30] / oi_of_bar[24] - 1.0)
    assert frame["funding_pct_rank_180"][179] == pytest.approx(179.5 / 180.0) and frame["funding_pct_rank_180"][199] == pytest.approx(169.5 / 180.0)
    assert frame["funding_last"].to_list() == [0.0001] * 179 + [0.0002] * 21
    assert frame["delta_ratio"].to_list() == [0.0] * 30 + [-0.5] * 170  # 2 × 25% − 1
    # ---- 前向填充至多 1 根柱，以及由此产生的缺值传播 ----
    got = frame["oi_contracts"].to_numpy()
    assert np.isnan(got[81]) and np.isfinite(np.delete(got, 81)).all() and got[70] == oi_of_bar[69] and got[80] == oi_of_bar[79]
    assert {int(k) for k in np.flatnonzero(frame["oi_chg_12h"].is_null().to_numpy())} == {0, 1, 2, 81, 84}  # 81 自身缺值，以及 81 + 3
    assert {int(k) for k in np.flatnonzero(frame["oi_chg_24h"].is_null().to_numpy())} == set(range(6)) | {81, 87}  # 81 + 6
    assert {int(k) for k in np.flatnonzero(frame["oi_chg_12h_z"].is_null().to_numpy())} == set(range(62)) | set(range(81, 144))  # 窗口含 81 或 84
    # ---- 企稳形态（防接飞刀）：规格书是「阳线 或 下影线 ≥ 40%」/「阴线 或 上影线 ≥ 40%」两个各自独立的或 ----
    stab_long, stab_short = frame["stabilize_long"].to_list(), frame["stabilize_short"].to_list()
    span = np.maximum(high - low, 1e-12)
    assert stab_long == ((close > opens) | ((np.minimum(opens, close) - low) / span >= 0.40)).tolist()
    assert stab_short == ((close < opens) | ((high - np.maximum(opens, close)) / span >= 0.40)).tolist()
    assert stab_long.count(True) == stab_short.count(True) == 3 and not any(stab_long[:100]) and not any(stab_short[:100])
    assert (stab_long[100], stab_short[100]) == (True, False)  # 阳线收回；上影线 1 / 5 = 20%
    assert (stab_long[101], stab_short[101]) == (False, True)  # 阴线回落；下影线 2 / 5.5 = 36% < 40%
    assert (stab_long[102], stab_short[102]) == (True, True)  # 阴线且下影线 2.5 / 5 = 50%：两个确认同时成立，靠其余条件区分多空
    assert (stab_long[103], stab_short[103]) == (True, False)  # 阳线；上影线 1.6 / 8 = 20%
    assert (stab_long[104], stab_short[104]) == (False, True)  # 阴线；上影线 1 / 2 = 50%、下影线 10%


# ======================================================================================
# 四、引擎：入场、定仓、三种离场、冷静期、缺线强平
# ======================================================================================
@pytest.mark.parametrize("override", [
    {"dist_ema20_atr": -1.79}, {"oi_chg_12h": -0.049}, {"oi_chg_12h_z": -1.49}, {"funding_pct_rank_180": 0.41},
    {"stabilize_long": False}, {"oi_chg_12h_z": None}, {"funding_pct_rank_180": None},
])
def test_long_entry_needs_every_condition_of_mechanism_a(override: dict):
    result = run(8, [sig(4, **{**LONG_SIGNAL, **override})])
    assert result.trades.height == 0 and result.counts["n_signal_long"] == 0 and row(result, 4)["n_long"] == 0


def test_long_entry_accepts_the_exact_thresholds():
    result = run(8, [sig(4, dist_ema20_atr=-1.80, oi_chg_12h=-0.05, oi_chg_12h_z=-1.50, funding_pct_rank_180=0.40, stabilize_long=True)])
    assert result.trades.height == 1 and result.counts["n_signal_long"] == 1


@pytest.mark.parametrize("override", [
    {"dist_ema20_atr": 1.99}, {"oi_chg_24h": 0.079}, {"funding_pct_rank_180": 0.84}, {"funding_last": 0.0001},
    {"stabilize_short": False}, {"delta_ratio": 0.0}, {"oi_chg_24h": None},
])
def test_short_entry_needs_every_condition_of_mechanism_b(override: dict):
    result = run(8, [sig(4, **{**SHORT_SIGNAL, **override})])
    assert result.trades.height == 0 and result.counts["n_signal_short"] == 0


def test_short_entry_accepts_the_exact_thresholds_and_needs_allow_short():
    exact = sig(4, dist_ema20_atr=2.00, oi_chg_24h=0.08, funding_pct_rank_180=0.85, funding_last=0.00011, delta_ratio=-1e-9, stabilize_short=True)
    result = run(8, [exact])
    trade = result.trades.row(0, named=True)
    assert (trade["side"], trade["mechanism"], trade["entry_time"], trade["entry_price"]) == ("short", "B", at(4), 100.0)
    assert trade["stop_initial"] == 105.0 and result.counts["n_signal_short"] == 1
    long_only = run(8, [exact], rules=ob.OiRules(allow_short=False))
    assert long_only.trades.height == 0 and long_only.counts["n_signal_short"] == 0  # O2：机制 B 整个关闭


def test_long_trade_sizing_take_profit_and_funding():
    bars = flat(24)
    bars[4] = (100.0, 100.0, 100.0, 100.0, 0.0001)  # 建仓那一小时的结算：多头承担
    bars[8] = (101.5, 101.5, 101.5, 101.5, 0.0003)  # 开盘即平仓的那一小时：不承担
    result = run(24, [sig(4, **LONG_SIGNAL), sig(8, close=102.0, ema_20=101.0)], bars)
    trade = closed(result).row(0, named=True)
    assert (trade["side"], trade["mechanism"], trade["pool_rank"], trade["s_vol"]) == ("long", "A", 1, 1.0)
    assert trade["weight"] == pytest.approx(0.006 / (2.5 * 0.02), rel=1e-15)  # 12%：低于单笔上限 15%，杠杆上限 0.9 也够
    assert trade["equity_at_entry"] == 1.0 and trade["notional"] == trade["weight"] and trade["qty"] == trade["notional"] / 100.0
    # 信号—成交时间错位：第 4 小时的柱收盘后决策，同一小时的开盘价成交
    assert trade["signal_time"] == trade["entry_time"] == at(4) and trade["entry_price"] == 100.0
    assert row(result, 3)["n_long"] == 0 and row(result, 4)["n_long"] == 1 and trade["stop_initial"] == 95.0
    # 回归 EMA20 止盈：第 8 小时收盘 102 ≥ EMA 101 → 下一根 1H open（101.5）平仓，常规费率
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(8), 101.5, ob.EXIT_TP)
    assert trade["fee_open"] == pytest.approx(trade["notional"] * FEE, rel=1e-15)
    assert trade["fee_exit"] == pytest.approx(trade["qty"] * 101.5 * FEE, rel=1e-15)
    assert trade["price_pnl"] == pytest.approx(trade["qty"] * 1.5, rel=1e-15)
    assert trade["funding_pnl"] == pytest.approx(-trade["qty"] * 100.0 * 0.0001, rel=1e-15)  # 正费率下多头付息
    assert trade["net_pnl"] == pytest.approx(trade["price_pnl"] - trade["fee_open"] - trade["fee_exit"] + trade["funding_pnl"], rel=1e-15)
    assert row(result, 7)["n_long"] == 1 and row(result, 8)["n_long"] == 0
    assert row(result, 8)["fees"] == pytest.approx(trade["fee_exit"], rel=1e-15) and row(result, 4)["fees"] == pytest.approx(trade["fee_open"], rel=1e-15)
    assert row(result, 4)["equity"] == pytest.approx(1.0 - trade["fee_open"] + trade["funding_pnl"], rel=1e-15)
    assert row(result, 5)["funding_pnl"] == 0.0 and row(result, 8)["funding_pnl"] == 0.0
    assert result.equity[-1] == pytest.approx(1.0 + trade["net_pnl"], rel=1e-15)
    assert result.counts["n_exit_tp"] == 1 and result.counts["n_decisions"] == 6


def test_short_receives_positive_funding_and_takes_profit_when_close_falls_to_the_ema():
    bars = flat(24)
    bars[6] = (100.0, 100.0, 100.0, 100.0, 0.0002)
    bars[8] = (99.0, 99.0, 99.0, 99.0, 0.0)
    trade = closed(run(24, [sig(4, **SHORT_SIGNAL), sig(8, close=98.0, ema_20=99.5)], bars)).row(0, named=True)
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(8), 99.0, ob.EXIT_TP)
    assert trade["funding_pnl"] == pytest.approx(trade["qty"] * 100.0 * 0.0002, rel=1e-15)  # 空头收正资金费
    assert trade["price_pnl"] == pytest.approx(trade["qty"] * 1.0, rel=1e-15)  # 空头 100 开 99 平


def test_time_stop_closes_after_exactly_18_four_hour_bars():
    bars = flat(80)
    bars[76] = (99.0, 99.0, 99.0, 99.0, 0.0)
    result = run(80, [sig(4, **LONG_SIGNAL), sig(40, **LONG_SIGNAL)], bars)  # 第 40 小时已持仓：不会再开
    trade = closed(result).row(0, named=True)
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(76), 99.0, ob.EXIT_TIME)
    assert trade["holding_hours"] == 72.0 and trade["n_decision_bars"] == 1  # 只在第 40 小时遇到过一根闭合的柱
    assert row(result, 75)["n_long"] == 1 and row(result, 76)["n_long"] == 0
    assert result.counts["n_exit_time"] == 1 and result.trades.height == 1


def test_hard_stop_fills_at_the_stop_price_with_the_taker_fee_and_starts_the_cooldown():
    bars = flat(44)
    bars[10] = (100.0, 100.0, 94.0, 100.0, 0.0)  # 非决策点：盘中 low 94 ≤ 止损线 95
    result = run(44, [sig(4, **LONG_SIGNAL), sig(32, **LONG_SIGNAL), sig(36, **LONG_SIGNAL)], bars, fee_taker=0.001)
    first, second = result.trades.row(0, named=True), result.trades.row(1, named=True)
    assert first["stop_initial"] == 95.0 == 100.0 - 2.5 * 2.0  # 成交价 − 2.5 × 信号柱 ATR
    assert (first["exit_time"], first["exit_price"], first["exit_reason"]) == (at(10), 95.0, ob.EXIT_STOP)
    assert first["fee_open"] == pytest.approx(first["notional"] * FEE, rel=1e-15)  # 开仓仍是常规费率
    assert first["fee_exit"] == pytest.approx(first["qty"] * 95.0 * 0.001, rel=1e-15)  # 紧急平仓用 Taker 费率
    assert first["price_pnl"] == pytest.approx(-first["qty"] * 5.0, rel=1e-15)
    # 冷静期 24 小时：第 32 小时的同向信号被挡，第 36 小时（≥ 10 + 24）的可以再开
    assert second["entry_time"] == at(36) and second["is_open"] and second["weight"] == pytest.approx(first["weight"], rel=1e-15)
    assert result.counts["n_blocked_cooldown"] == 1 and result.counts["n_signal_long"] == 3 and result.counts["n_exit_stop"] == 1


def test_cooldown_only_blocks_the_same_direction():
    bars = flat(24)
    bars[10] = (100.0, 100.0, 94.0, 100.0, 0.0)
    result = run(24, [sig(4, **LONG_SIGNAL), sig(12, **SHORT_SIGNAL)], bars)
    assert result.trades["side"].to_list() == ["long", "short"] and result.counts["n_blocked_cooldown"] == 0


def test_hard_stop_fills_at_the_worse_open_when_price_gaps_through():
    bars = flat(24)
    bars[14] = (93.0, 94.0, 92.0, 93.5, 0.0)  # 跳空低开 93：多单按更差的开盘价成交
    trade = closed(run(24, [sig(4, **LONG_SIGNAL)], bars)).row(0, named=True)
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(14), 93.0, ob.EXIT_STOP)
    bars[14] = (107.0, 108.0, 106.0, 106.5, 0.0)  # 跳空高开 107：空单同样
    trade = closed(run(24, [sig(4, **SHORT_SIGNAL)], bars)).row(0, named=True)
    assert (trade["stop_initial"], trade["exit_price"], trade["exit_reason"]) == (105.0, 107.0, ob.EXIT_STOP)


def test_short_hard_stop_and_stop_inside_the_entry_hour():
    bars = flat(16)
    bars[10] = (100.0, 106.0, 100.0, 100.0, 0.0)  # 空单止损线 105，high 106 触及
    trade = closed(run(16, [sig(4, **SHORT_SIGNAL)], bars)).row(0, named=True)
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(10), 105.0, ob.EXIT_STOP)
    assert trade["price_pnl"] == pytest.approx(-trade["qty"] * 5.0, rel=1e-15)
    bars[4] = (100.0, 100.0, 94.0, 99.0, 0.0)  # 开盘建仓的那一根 K 线自己就插针
    trade = closed(run(16, [sig(4, **LONG_SIGNAL)], bars)).row(0, named=True)
    assert (trade["entry_time"], trade["exit_time"], trade["exit_price"]) == (at(4), at(4), 95.0)


def test_stale_close_after_more_than_twelve_missing_bars():
    bars = {h: value for h, value in flat(32).items() if not 11 <= h <= 23}  # 连续缺 13 根
    result = run(32, [sig(4, **LONG_SIGNAL), sig(24, **LONG_SIGNAL)], bars, fee_taker=0.001)
    trade = closed(result).row(0, named=True)
    assert (trade["exit_time"], trade["exit_price"], trade["exit_reason"]) == (at(23), 100.0, ob.EXIT_STALE)
    assert trade["fee_exit"] == pytest.approx(trade["qty"] * 100.0 * 0.001, rel=1e-15) and trade["price_pnl"] == 0.0
    assert row(result, 22)["n_long"] == 1 and row(result, 23)["n_long"] == 0 and result.counts["n_exit_stale"] == 1
    assert result.trades.height == 2 and result.trades.row(1, named=True)["entry_time"] == at(24)  # 缺线强平不触发冷静期
    twelve = {h: value for h, value in flat(32).items() if not 11 <= h <= 22}  # 只缺 12 根：第 23 小时 K 线恢复，不强平
    kept = run(32, [sig(4, **LONG_SIGNAL)], twelve)
    assert kept.trades["is_open"].to_list() == [True] and row(kept, 23)["n_long"] == 1


def test_ranking_position_cap_single_weight_cap_and_leverage_cut_to_fit():
    both = {SYM: flat(8), OTHER: flat(8)}
    far = dict(oi_chg_12h=-0.10, oi_chg_12h_z=-2.0, funding_pct_rank_180=0.2, stabilize_long=True)
    rows = [sig(4, symbol=SYM, dist_ema20_atr=-2.0, **far), sig(4, symbol=OTHER, dist_ema20_atr=-3.0, **far)]
    pools = {T0: [SYM, OTHER]}  # 币池名次：SYM 在前

    def weights(result: ob.OiResult) -> dict[str, float]:
        return dict(zip(result.trades["symbol"], result.trades["weight"], strict=True))

    one = run(8, rows, both, rules=ob.OiRules(max_positions=1), pools=pools)
    assert set(one.trades["symbol"].to_list()) == {OTHER} and one.counts["n_blocked_positions"] == 1  # |dist| 更大的优先
    two = run(8, rows, both, pools=pools)
    assert weights(two) == {OTHER: pytest.approx(0.12, rel=1e-15), SYM: pytest.approx(0.12, rel=1e-15)}
    assert two.max_alloc_gross_leverage == pytest.approx(0.24, rel=1e-15) and two.counts["max_positions_held"] == 2
    tie = run(8, [sig(4, symbol=SYM, dist_ema20_atr=-2.5, **far), sig(4, symbol=OTHER, dist_ema20_atr=-2.5, **far)], both,
              rules=ob.OiRules(max_positions=1), pools=pools)
    assert set(tie.trades["symbol"].to_list()) == {SYM}  # |dist| 并列：按币池名次（ADV 降序）
    cut = run(8, rows, both, sizing=ob.OiSizing(max_gross_leverage=0.15), pools=pools)
    assert weights(cut) == {OTHER: pytest.approx(0.12, rel=1e-15), SYM: pytest.approx(0.03, rel=1e-15)}  # 剩余额度截断，没有最小分配权重
    assert cut.max_alloc_gross_leverage == pytest.approx(0.15, rel=1e-15)
    assert row(cut, 4)["gross_leverage"] == pytest.approx(0.15 / (1.0 - 0.15 * FEE), rel=1e-12)  # 分配时点顶在上限，成交后只差开仓费
    full = run(8, rows, both, sizing=ob.OiSizing(max_gross_leverage=0.10), pools=pools)
    assert weights(full) == {OTHER: pytest.approx(0.10, rel=1e-15)} and full.counts["n_blocked_leverage"] == 1
    thin = run(8, [sig(4, atr=0.5, **LONG_SIGNAL)], sizing=ob.OiSizing(max_gross_leverage=5.0))
    assert weights(thin) == {SYM: 0.15}  # 0.6% / (2.5 × 0.5%) = 48% → 单笔上限 15%
    thin = run(8, [sig(4, atr=0.5, **LONG_SIGNAL)], sizing=ob.OiSizing(max_gross_leverage=0.10))
    assert weights(thin) == {SYM: pytest.approx(0.10, rel=1e-15)}  # 再被总杠杆上限截到 10%


def test_position_is_not_force_closed_when_the_symbol_leaves_the_monthly_pool():
    start = dt.datetime(2024, 1, 31, 12, tzinfo=UTC)  # 月末；次日 00:00 换月
    rows = [sig(4, start=start, **LONG_SIGNAL), sig(16, symbol=OTHER, start=start, **LONG_SIGNAL)]  # 2 月 1 日 04:00：OTHER 的信号
    result = run(80, rows, {SYM: flat(80), OTHER: flat(80)}, pools={start: [SYM, OTHER], dt.datetime(2024, 2, 1, tzinfo=UTC): []}, start=start)
    assert result.trades.height == 1 and result.counts["n_signal_long"] == 1  # 2 月币池为空：OTHER 不能新开
    assert row(result, 12)["n_long"] == 1  # 换月那一刻 SYM 仍持仓，直到 72 小时时间止损
    trade = result.trades.row(0, named=True)
    assert (trade["symbol"], trade["exit_reason"], trade["holding_hours"]) == (SYM, ob.EXIT_TIME, 72.0) and row(result, 76)["n_long"] == 0


def test_vol_scale_matches_the_cta_formula():
    sizing = ob.OiSizing()
    empty = ob.vol_scale([], sizing)
    assert empty[0] == 0 and math.isnan(empty[1]) and empty[2] == 1.0  # 不满 20 个完整日：波动率为 NaN、缩放取 1
    assert ob.vol_scale([0.01] * 19, sizing)[2] == 1.0
    assert ob.vol_scale([0.0] * 20, sizing) == (20, 0.0, 1.0)
    returns = np.random.default_rng(0).normal(0.0, 0.01, size=20)
    ann = returns.std(ddof=1) * np.sqrt(365.0)
    n_days, vol, scale = ob.vol_scale(returns, sizing)
    assert (n_days, vol, scale) == (20, ann, 0.12 / ann) and 0.5 < scale < 1.5
    calm = np.r_[np.full(24, 0.001), 0.0011]  # 几乎没有波动：放大到上限 1.5
    wild = np.tile([0.05, -0.05], 13)  # 年化约 100%：缩小到下限 0.5
    assert ob.vol_scale(calm, sizing)[2] == 1.5 and ob.vol_scale(wild, sizing)[2] == 0.5
    flat_ = ob.vol_scale(np.full(25, 0.001), sizing)
    assert (flat_[0], flat_[2]) == (25, 1.0) and flat_[1] < 1e-12 and ob.vol_scale(np.full(25, 0.05), sizing)[2] == 1.0  # 零波动：取中性 1
    for series in (calm, wild, np.full(25, 0.001)):
        assert cta.vol_scale(series, cta.SizingParams(vol_target_ann=0.12, vol_lookback_days=20, vol_scale_min=0.5, vol_scale_max=1.5)) == ob.vol_scale(series, sizing)
    mixed = np.r_[np.full(10, 0.5), returns]  # 30 个完整日：波动与缩放只看最近 20 个
    assert ob.vol_scale(mixed, sizing) == (30, vol, scale)
    theirs = cta.vol_scale(returns, cta.SizingParams(vol_target_ann=0.12, vol_lookback_days=20, vol_scale_min=0.5, vol_scale_max=1.5))
    assert theirs == (n_days, vol, scale)
    history = run(48, [sig(4, **LONG_SIGNAL)]).vol_history
    assert history.height == 12 and set(history["n_days"]) == {0, 1} and (history["scale"] == 1.0).all() and history["vol_ann"].is_nan().all()


# ======================================================================================
# 五、合成行情上的完整链路与零前视
# ======================================================================================
@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成行情上的完整链路：月度币池 → 4H 信号 → 样本外行情 → 独立账本（O1 配置）。"""
    params = ov.load_oi_params(load_config(O1_CONFIG), run_id="unit_o1")
    perp = make_synthetic_panel(n_symbols=ov.SMOKE_SYMBOLS, n_hours=24 * (params.smoke_warmup_days + ov.SMOKE_OOS_DAYS), seed=params.seed)
    perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    metrics = md.make_synthetic_metrics(perp, seed=params.seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    params = replace(params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=params.smoke_warmup_days), oos_end=last)
    inputs = ov.prepare_oi_inputs(perp, metrics, params)
    result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, params.rules, params.sizing, params.engine, FEE)
    return SimpleNamespace(perp=perp, metrics=metrics, params=params, inputs=inputs, result=result, oos_start=params.oos_start)


def tamper_metrics(frame: pl.DataFrame, cutoff: dt.datetime, seed: int) -> pl.DataFrame:
    """随机篡改 ``timestamp >= cutoff`` 的全部 metrics 取值（持仓量、持仓名义与四个比值）。"""
    rng = np.random.default_rng(seed)
    shock = np.where((frame["timestamp"] >= cutoff).to_numpy(), rng.uniform(0.1, 9.0, frame.height), 1.0)
    return frame.with_columns([(pl.col(name) * shock).alias(name) for name in md.VALUE_COLUMNS])


@pytest.mark.parametrize("cutoff_day, seed", [(40, 0), (70, 1), (100, 2)])
@pytest.mark.slow
def test_zero_lookahead_at_three_cutoffs(world, cutoff_day: int, seed: int):
    cutoff = world.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H 决策点或月初上
    perp, _ = tamper(world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    metrics = tamper_metrics(world.metrics, cutoff + HOUR, seed + 100)  # 以及 metrics
    inputs = ov.prepare_oi_inputs(perp, metrics, world.params)
    result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, world.params.rules, world.params.sizing, world.params.engine, FEE)
    first = int((cutoff + HOUR - world.oos_start) / HOUR)
    # 1) 币池：cutoff 所在月及之前的月初截面不变
    stamp = pl.col("month_start") <= cutoff
    assert inputs.universes.filter(stamp).equals(world.inputs.universes.filter(stamp))
    # 2) 信号：第一根被篡改的 K 线之前闭合的 4H 柱逐元素相同；之后的确实变了
    shut = pl.col("close_time") <= cutoff
    assert inputs.signals.filter(shut).equals(world.inputs.signals.filter(shut)) and inputs.signals.height == world.inputs.signals.height
    later = pl.col("close_time") >= cutoff + 4 * HOUR
    assert not inputs.signals.filter(later).equals(world.inputs.signals.filter(later))
    # 3) 行情：被篡改之前逐元素相同（含 NaN 的位置）
    for name in ("open", "high", "low", "close", "funding"):
        np.testing.assert_array_equal(getattr(inputs.bars, name)[:, :first], getattr(world.inputs.bars, name)[:, :first], err_msg=name)
    # 4) 账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), world.result.ledger.filter(kept))
    # 5) 逐笔记录：在第一根被篡改的 K 线之前已了结的整条记录不变
    done = pl.col("exit_time") < cutoff + HOUR
    assert world.result.trades.filter(done).height >= 3
    assert_identical(result.trades.filter(done).sort(["symbol", "entry_time"]), world.result.trades.filter(done).sort(["symbol", "entry_time"]))


@pytest.mark.slow
def test_world_books_every_trade_and_obeys_its_own_limits(world):
    result, sizing, rules = world.result, world.params.sizing, world.params.rules
    ledger, trades = result.ledger, result.trades
    closed = trades.filter(~pl.col("is_open"))
    assert closed.height > 0 and {"A", "B"} <= set(trades["mechanism"])  # 两套机制都出现过
    # 账本自洽：期末权益 = 初始净值 + 全部逐笔净损益；账本里的费用与资金费流量等于逐笔记录的合计
    assert result.equity[-1] == pytest.approx(1.0 + trades["net_pnl"].sum(), rel=1e-12)
    assert ledger["fees"].sum() == pytest.approx((trades["fee_open"] + trades["fee_exit"]).sum(), rel=1e-12)
    assert ledger["funding_pnl"].sum() == pytest.approx(trades["funding_pnl"].sum(), rel=1e-12)
    assert ledger["traded_notional"].sum() == pytest.approx(  # 全部开仓名义 + 已平仓记录的平仓名义（期末未平仓的没有平仓成交）
        trades["notional"].sum() + (closed["qty"] * closed["exit_price"]).sum(), rel=1e-12
    )
    for trade in trades.to_dicts():
        # 决策在柱收盘时刻，成交不早于决策、不晚于下一个决策点；净损益 = 价格损益 − 费用 + 资金费
        assert trade["signal_time"] <= trade["entry_time"] < trade["signal_time"] + 4 * HOUR and trade["entry_time"] <= trade["exit_time"]
        assert trade["net_pnl"] == pytest.approx(trade["price_pnl"] - trade["fee_open"] - trade["fee_exit"] + trade["funding_pnl"], rel=1e-12)
        # 止损线 = 成交价 ∓ 2.5 × 信号柱 ATR；单笔权重不超过 max_single_weight × s_vol 上限
        assert abs(trade["stop_initial"] - trade["entry_price"]) == pytest.approx(rules.stop_k_atr * trade["atr_signal"], rel=1e-12)
        assert 0.0 < trade["weight"] <= sizing.max_single_weight * sizing.vol_scale_max + 1e-15
        # 时间止损：满 18 根柱后的第一个决策点离场；其余离场都在 72 小时之内
        if trade["exit_reason"] == ob.EXIT_TIME:
            assert trade["n_decision_bars"] == 18 and trade["holding_hours"] >= 72.0
        else:
            assert trade["holding_hours"] <= 72.0 + 1e-9
    # 杠杆上限约束的是决策时点的分配；同时持仓数不超过 max_positions
    assert result.max_alloc_gross_leverage <= sizing.max_gross_leverage * sizing.vol_scale_max + 1e-12
    assert (ledger["n_long"] + ledger["n_short"] <= rules.max_positions).all() and result.counts["max_positions_held"] <= rules.max_positions


# ======================================================================================
# 六、配置、口径、编排与隔离
# ======================================================================================
def test_o2_differs_from_o1_only_in_allow_short_and_constants_are_locked():
    o1, o2 = ov.load_oi_params(load_config(O1_CONFIG), run_id="x"), ov.load_oi_params(load_config(O2_CONFIG), run_id="x")
    assert o1.rules.allow_short and not o2.rules.allow_short and replace(o2.rules, allow_short=True) == o1.rules
    for name in ("universe", "signals", "sizing", "engine", "cost", "panel_start", "panel_end", "oos_start", "oos_end",
                 "smoke_warmup_days", "btc_symbol", "periods_per_year", "audit_concentration"):
        assert getattr(o1, name) == getattr(o2, name), name
    # 各数据类的缺省值就是规格书锁定的常数
    assert o1.universe == ou.OiUniverseParams() and o1.signals == osig.OiSignalParams() and o1.rules == ob.OiRules()
    assert o1.sizing == ob.OiSizing() and o1.engine == ob.OiEngineParams() and o1.cost == replace(ov.OiCostParams(), maker=ov.MakerTier())
    assert (o1.universe.top_n, o1.universe.min_list_bars, o1.universe.min_adv_usd) == (20, 4320, 50_000_000.0)
    assert (o1.universe.missing_window_bars, o1.universe.max_kline_missing, o1.universe.max_metrics_missing) == (720, 0.05, 0.10)
    assert (o1.signals.bar_hours, o1.signals.ema_span, o1.signals.atr_window, o1.signals.z_window, o1.signals.rank_window) == (4, 20, 20, 60, 180)
    assert (o1.signals.wick_ratio, o1.signals.oi_ffill_limit) == (0.40, 1)
    assert (o1.rules.dist_long, o1.rules.oi_chg_long, o1.rules.z_long, o1.rules.funding_rank_long) == (-1.80, -0.05, -1.50, 0.40)
    assert (o1.rules.dist_short, o1.rules.oi_chg_short, o1.rules.funding_rank_short, o1.rules.funding_last_short) == (2.00, 0.08, 0.85, 0.0001)
    assert (o1.rules.stop_k_atr, o1.rules.max_hold_bars, o1.rules.cooldown_bars, o1.rules.max_positions) == (2.5, 18, 6, 6)
    assert (o1.sizing.risk_per_trade, o1.sizing.max_single_weight, o1.sizing.max_gross_leverage) == (0.006, 0.15, 0.90)
    assert (o1.sizing.vol_target_ann, o1.sizing.vol_lookback_days, o1.sizing.vol_min_days) == (0.12, 20, 20)
    assert (o1.sizing.vol_scale_min, o1.sizing.vol_scale_max, o1.engine.stale_hours, o1.engine.initial_equity) == (0.5, 1.5, 12, 1.0)
    assert o1.cost.all_levels == (0.0005, 0.0008, 0.001, 0.0015) and (o1.cost.maker.fee_one_way, o1.cost.maker.fee_taker_one_way) == (0.0003, 0.0008)
    assert o1.oos_start == dt.datetime(2023, 12, 1, tzinfo=UTC) and o1.oos_end == dt.datetime(2026, 11, 30, 23, tzinfo=UTC) and o1.n_months == 36
    assert o1.panel_start == dt.datetime(2022, 11, 1, tzinfo=UTC) and o1.audit_concentration and "只做多" in ov.config_line(o2)


def test_oi_configs_reject_unknown_sections_and_carry_no_macro_or_secrets():
    cfg = load_config(O1_CONFIG)
    assert sorted(cfg) == ["cost", "data", "engine", "rules", "run", "signals", "sizing", "universe"]
    with pytest.raises(ValueError, match="不认识"):
        ov.load_oi_params({**cfg, "macro": {"file": "x.parquet"}})
    with pytest.raises(ValueError, match="不认识"):
        ov.load_oi_params({**cfg, "rules": {**cfg["rules"], "stop_k_atr_2": 3.0}})
    with pytest.raises(ValueError, match="不认识"):
        md.load_metrics_config({"run": {}, "data": {"start": "2022-11-01", "end": "2026-11-30", "macro": {}}})
    for config in (O1_CONFIG, O2_CONFIG, METRICS_CONFIG):
        text = (REPO_ROOT / config).read_text(encoding="utf-8")
        assert "macro" not in load_config(config) and "E:\\" not in text and "C:\\" not in text
        assert "api_key" not in text.lower() and "secret" not in text.lower()
    for config in (O1_CONFIG, O2_CONFIG):  # 策略配置里不得有任何网址（数据底座配置只在注释里举例代理地址，口径同 configs/spot.yaml）
        assert "http" not in (REPO_ROOT / config).read_text(encoding="utf-8").lower()
    with pytest.raises(ValueError, match="不认识"):
        md.load_metrics_config({"run": {}, "data": {"start": "2022-11-01", "end": "2026-11-30"}, "macro": {}})  # 顶层也不行
    assert md.load_metrics_config(load_config(METRICS_CONFIG)).monthly_top_n == 30  # 正式配置原样通过


def test_metrics_match_the_cta_definitions_and_the_audit_structure_matches():
    rng = np.random.default_rng(1)
    hours = 24 * 30
    timestamps = pl.Series("timestamp", [at(h) for h in range(hours)], dtype=TS)
    equity = np.cumprod(1.0 + rng.normal(0.0, 0.001, hours))
    panel = panel_from({"BTC/USDT:USDT": {h: (100.0, 100.0, 100.0, 100.0 + h * 0.01, 0.0) for h in range(hours)}})
    end = at(hours - 1)
    assert om.btc_daily_returns(panel, "BTC/USDT:USDT", T0, end).equals(cta.btc_daily_returns(panel, "BTC/USDT:USDT", T0, end))
    for hourly in (None, equity):
        mine = om.performance(*om.daily_equity(timestamps, equity), initial_equity=1.0, hourly_equity=hourly, btc_ret=om.btc_daily_returns(panel, "BTC/USDT:USDT", T0, end))
        theirs = cta.performance(*cta.daily_equity(timestamps, equity), initial_equity=1.0, hourly_equity=hourly, btc_ret=cta.btc_daily_returns(panel, "BTC/USDT:USDT", T0, end))
        assert mine == theirs
    result = run(36, [sig(4, **LONG_SIGNAL), sig(8, close=102.0, ema_20=101.0)])
    assert om.evaluate(result.timestamps, result.equity, initial_equity=1.0)["n_days"] == 2
    assert om.yearly_multiples(*om.daily_equity(result.timestamps, result.equity), initial_equity=1.0)[0]["period"] == "2024-01"
    empty = pl.DataFrame(schema=ob.TRADE_SCHEMA)
    assert set(ov.concentration_audit(empty)) == set(cta_concentration_audit(empty))
    stats = ov.trade_statistics(empty, pl.DataFrame(schema=ob.LEDGER_SCHEMA), n_months=1, initial_equity=1.0)
    assert set(stats) == set(ov.TRADE_KEYS) and stats["n_trades"] == 0 and stats["win_rate"] is None and stats["max_positions_held"] == 0
    assert ov.pnl_breakdown(empty) == dict.fromkeys(ov.PNL_KEYS, 0.0) | {"funding_over_gross_pnl": None}
    assert ov.leg_breakdown(empty)["long"]["n_trades"] == 0 and ov.exit_breakdown(empty)[0]["share"] == 0.0
    assert ov.pool_history(pl.DataFrame(schema=ou.POOL_SCHEMA), 20) == [] and ov.universe_reasons(pl.DataFrame(schema=ou.POOL_SCHEMA)) == {}


def redirected(config: str, tmp_path) -> dict:
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    return cfg


@pytest.mark.slow
def test_oi_smoke_writes_outputs_but_never_reports(tmp_path):
    summary = ov.run_phase6_oirev(redirected(O1_CONFIG, tmp_path), smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "unit_smoke" and summary["trades"]["n_trades"] > 0
    assert summary["leverage"]["max_alloc_gross_leverage"] > 0.0 and len(summary["stress"]) == 4 and summary["maker_stress"]["tag"] == "maker"
    assert {row_["exit_reason"] for row_ in summary["exits"]} == set(ov.EXITS) and set(summary["legs"]) == {"all", "long", "short"}
    assert summary["trades"]["n_trades"] == sum(leg["n_trades"] for leg in summary["legs"].values() if leg is summary["legs"]["all"])
    out_dir = tmp_path / "outputs" / "unit_smoke"
    assert sorted(path.name for path in out_dir.iterdir()) == sorted([*ov.REPORT_FILES, *DETAILS])
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "阶段六支柱 C" in text and "Gate 3 门槛对照" in text and "冒烟测试" in text
    assert_tables_well_formed(text)
    snapshot = (out_dir / "config_snapshot.yaml").read_text(encoding="utf-8")
    assert "max_gross_leverage: 0.9" in snapshot and "allow_short: true" in snapshot
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["run_id"] == "unit_smoke"
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    long_only = ov.run_phase6_oirev(redirected(O2_CONFIG, tmp_path), smoke=True, run_id="unit_smoke_o2", console=ov.make_quiet_console())
    assert long_only["legs"]["short"]["n_trades"] == 0 and long_only["trades"]["n_trades"] == long_only["legs"]["long"]["n_trades"]


def test_formal_run_writes_the_report_and_survives_an_empty_pool(tmp_path):
    cfg = redirected(O1_CONFIG, tmp_path)
    cfg["data"] = {**cfg["data"], "start": "2024-01-01", "end": "2024-02-09 23:00:00", "oos_start": "2024-01-01", "oos_end": "2024-02-09 23:00:00"}
    hours = 24 * 40
    summary = ov.run_phase6_oirev(
        cfg, perp=panel_from({SYM: flat(hours)}), metrics=metrics_frame({SYM: dict.fromkeys(range(hours), 1e6)}), run_id="unit_formal",
        console=ov.make_quiet_console(),
    )
    assert not summary["smoke"] and summary["window"]["n_months"] == 2 and summary["trades"]["n_trades"] == 0  # 上市不满 180 天：币池为空
    assert math.isnan(summary["metrics"]["sharpe"]) and summary["metrics"]["total_return"] == 0.0 and summary["pools"] == []  # 零波动 → 夏普无定义
    report_dir = tmp_path / "reports" / "unit_formal"  # <reports_dir>/<run_id>/；正式配置的 reports_dir 是 reports/oi_rev
    assert sorted(path.name for path in report_dir.iterdir()) == sorted(ov.REPORT_FILES)
    text = (report_dir / "summary.md").read_text(encoding="utf-8")
    assert "合成行情" not in text
    assert_tables_well_formed(text)
    with pytest.raises(RuntimeError, match="不足以覆盖样本外窗口"):
        ov.run_phase6_oirev(cfg, perp=panel_from({SYM: flat(24)}), metrics=metrics_frame({SYM: dict.fromkeys(range(24), 1e6)}))


def test_metrics_health_counts_only_valid_klines_and_the_hours_without_metrics():
    def klines(symbol: str, hours, *, dead: tuple[int, ...] = ()) -> list[dict]:
        return [
            {"symbol": symbol, "timestamp": at(h), "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "quote_volume": 0.0 if h in dead else 1e6}
            for h in hours
        ]

    perp = pl.DataFrame([*klines("A/USDT:USDT", range(6)), *klines("B/USDT:USDT", range(6), dead=(5,)), *klines("C/USDT:USDT", range(6))])
    metrics = metrics_frame({
        "A/USDT:USDT": {h: 1000.0 for h in (0, 1, 2, 3, 5)},  # A 缺第 4 小时
        "B/USDT:USDT": {h: 1000.0 for h in (0, 1, 2, 4)},  # B 缺第 3 小时；第 5 小时没有有效 K 线，不计入分母
    })
    health = md.metrics_health(metrics, perp=perp)
    assert health.kline_hours == 11 and health.kline_missing_rate == pytest.approx(2 / 11)  # 有效 K 线 6 + 5 小时，其中 2 小时没有 metrics
    table = {record["symbol"]: record for record in health.per_symbol.to_dicts()}
    for symbol, hours, covered in (("A/USDT:USDT", 6, 5), ("B/USDT:USDT", 5, 4)):
        assert (table[symbol]["kline_hours"], table[symbol]["kline_hours_covered"]) == (hours, covered), symbol
        assert table[symbol]["kline_missing_rate"] == pytest.approx(1 / hours), symbol
    assert set(table) == {"A/USDT:USDT", "B/USDT:USDT"}  # 没有 metrics 的合约不在体检范围内
    without = md.metrics_health(metrics)  # 不给永续面板：K 线相关统计为空，其余不变
    assert without.kline_hours is None and without.kline_missing_rate is None and without.n_rows == health.n_rows == 9
    assert "kline_hours" not in without.per_symbol.columns and without.per_symbol["missing_rate"].to_list() == [pytest.approx(1 / 6), pytest.approx(1 / 5)]


@pytest.mark.slow
def test_metrics_build_smoke_writes_only_outputs(tmp_path):
    config_path = tmp_path / "metrics.yaml"
    config_path.write_text(json.dumps(redirected(METRICS_CONFIG, tmp_path)), encoding="utf-8")
    assert metrics_cli(["--config", str(config_path), "--smoke-test"]) == 0
    assert (tmp_path / "outputs" / "metrics_smoke" / "metrics_panel" / "year=2024" / "month=01" / "part.parquet").exists()
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    health = md.smoke_metrics(md.load_metrics_config(redirected(METRICS_CONFIG, tmp_path))).health  # 体检带着永续面板走一遍
    assert health.kline_hours == 72 * 3 - 1 and health.kline_missing_rate == 0.0  # 成交额为 0 的那根 K 线与没有 metrics 的合约都不计入
    assert {record["symbol"] for record in health.per_symbol.to_dicts()} == {"BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"}
    assert health.n_raw_rows == 2565 and health.n_duplicates_removed == 6 and health.n_cross_day_duplicates == 3  # (289 + 278 + 288) × 3 个合约
    for block in health.boundary.values():
        if isinstance(block, dict) and block.get("kline_hours"):
            assert 0.0 <= block["kline_missing_rate"] <= 1.0, block  # 逐键比对：不会因为 metrics 行落在无效 K 线的小时上而变成负数
    assert_tables_well_formed((tmp_path / "outputs" / "metrics_smoke" / "metrics_health.md").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_oi_cli_smoke_test(capsys):
    assert oirev_cli(["--smoke-test", "--no-save"]) == 0
    out = capsys.readouterr().out
    assert "冒烟模式" in out and "爆仓出清" in out
