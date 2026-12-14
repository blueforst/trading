"""data_ext 构建：月度归档 → 月 / 标的分区（幂等、待下载、强制重建）、REST 尾部分区、metrics 日度归档 → 月分区。"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import polars as pl

from src.data_ext.build import (
    KLINE_SCHEMA, METRICS_SCHEMA, PRICE_SCHEMA, STATS_SCHEMA, build_kline_dataset, build_metrics_dataset, kline_frame, load_stats,
    partition_path,
)
from src.data_ext.discover import MANIFEST_SCHEMA, REGISTRY_SCHEMA, Universe, save_universe
from src.data_ext.parsers import parse_kline_csv
from src.data_ext.rest import SNAPSHOT_META, build_tail_partitions
from src.data_ext.reader import DataExtReader
from src.data_ext.state import StateStore
from src.data_ext.vision import DATASETS, archive_key, file_stem
from test_data_ext_ingest import make_cfg, metrics_zip
from test_data_ext_parsers import KLINE_HEADER, kline_rows, zipped

T0 = 1_577_836_800_000  # 2020-01-01 00:00:00 UTC
HOUR = 3_600_000
BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"


def ms(series: pl.Series) -> list[int]:
    """带 UTC 标记的时间戳列 → 毫秒纪元（Polars 2.x：先去时区再取整）。"""
    return series.dt.replace_time_zone(None).cast(pl.Int64).to_list()


def kline_zip(symbol: str, period: str, times: list[int], *, header: bool = True, unit_ms: int = 1) -> bytes:
    body = KLINE_HEADER + b"\n" if header else b""
    return zipped(body + kline_rows(times, unit_ms=unit_ms), f"{symbol}-1h-{period}.csv")


def rest_rows(times: list[int]) -> list[list[str]]:
    return [[str(t), "100.5", "110", "90", "105.5", "10.25", str(t + HOUR - 1), "1e6", "50", "4", "4e5", "0"] for t in times]


def lay_out(
    cfg, dataset: str, blobs: dict[tuple[str, str], bytes | None], statuses: dict[tuple[str, str], str] | None = None,
) -> None:
    """摆出一个合成的数据集：``blobs`` 是 ``(标的, 周期) → zip 字节``（``None`` = 不落盘）；``statuses`` 缺省 ``ok``、``None`` = 还没处理。"""
    rows, state = [], []
    for (symbol, period), blob in blobs.items():
        key, market = archive_key(dataset, symbol, period), DATASETS[dataset].market
        rows.append({"dataset": dataset, "symbol": symbol, "period": period, "key": key, "size": None if blob is None else len(blob),
                     "last_modified": None, "has_checksum": True, "etag_md5": None})
        status = (statuses or {}).get((symbol, period), "ok")
        if status is not None:  # None = 清单里有、下载器还没处理到（状态库里没有记录）
            state.append({"key": key, "status": status, "size": None if blob is None else len(blob)})
        if blob is not None:
            path = cfg.raw_dir(dataset) / symbol / (file_stem(dataset, symbol, period) + ".zip")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        if symbol not in _registry(cfg)["vision_symbol"].to_list():
            unified = f"{symbol[:-4]}/USDT" + (":USDT" if market == "um" else "")
            _add_symbol(cfg, {"vision_symbol": symbol, "symbol": unified, "market": market, "rank": 0.0})
    if rows:
        StateStore(cfg.state_path).upsert(dataset, state)
    save_universe(cfg, Universe(_registry(cfg), {dataset: pl.DataFrame(rows, schema=MANIFEST_SCHEMA, orient="row")}, {}))


def _registry_path(cfg) -> Path:
    return cfg.manifest_dir / "symbols.parquet"


def _registry(cfg) -> pl.DataFrame:
    path = _registry_path(cfg)
    return pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=REGISTRY_SCHEMA)


def _add_symbol(cfg, fields: dict) -> None:
    row = dict.fromkeys(REGISTRY_SCHEMA)
    row.update(fields)
    save_universe(cfg, Universe(pl.concat([_registry(cfg), pl.DataFrame([row], schema=REGISTRY_SCHEMA)], how="vertical"), {}, {}))


def test_monthly_archives_become_partitions_with_availability_and_rebuild_is_a_no_op(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    times = [T0 + i * HOUR for i in range(4)]
    blobs = {
        ("BTCUSDT", "2020-01"): kline_zip("BTCUSDT", "2020-01", times),  # 新格式：带表头
        ("BTCUSDT", "2020-02"): kline_zip("BTCUSDT", "2020-02", [T0 + i * HOUR for i in range(3)], header=False, unit_ms=1000),  # 旧格式：微秒
        ("ETHUSDT", "2020-01"): kline_zip("ETHUSDT", "2020-01", [T0], header=False),
    }
    lay_out(cfg, "um_klines_1h", {**blobs, ("ETHUSDT", "2020-02"): None}, statuses={("ETHUSDT", "2020-02"): "failed"})
    summary = build_kline_dataset(cfg, "um_klines_1h", log=lambda message: None)
    assert (summary.n_built, summary.n_pending, summary.n_failed, summary.n_rows, summary.ok) == (3, 1, 0, 8, True)
    out = pl.read_parquet(partition_path(cfg, "um_klines_1h", "2020-01", "BTCUSDT"))
    assert out.schema == KLINE_SCHEMA and out["symbol"].to_list() == [BTC] * 4 and out["source"].to_list() == ["monthly"] * 4
    assert ms(out["open_time"]) == times
    assert [b - a for a, b in zip(ms(out["open_time"]), ms(out["available_time"]), strict=True)] == [HOUR] * 4  # 收盘后才可用
    assert [b - a for a, b in zip(ms(out["open_time"]), ms(out["close_time"]), strict=True)] == [HOUR - 1] * 4  # 归档发布的收盘时间原样保留
    assert out["close"].to_list() == [105.0, 106.0, 107.0, 108.0] and out["count"].to_list() == [50, 51, 52, 53]
    assert out["taker_buy_quote_volume"].to_list() == [4e5, 4e5 + 1, 4e5 + 2, 4e5 + 3]
    micro = pl.read_parquet(partition_path(cfg, "um_klines_1h", "2020-02", "BTCUSDT"))
    assert micro.height == 3 and ms(micro["open_time"])[0] == T0  # 微秒时间戳逐值归一成毫秒
    stats = load_stats(cfg, "um_klines_1h")
    assert stats.schema == STATS_SCHEMA and stats.height == 3
    by_key = {(row["symbol"], row["period"]): row for row in stats.iter_rows(named=True)}
    assert (by_key[("BTCUSDT", "2020-01")]["n_header_files"], by_key[("BTCUSDT", "2020-02")]["n_open_time_us"]) == (1, 3)
    assert by_key[("BTCUSDT", "2020-01")]["n_rows"] == 4 and ("ETHUSDT", "2020-02") not in by_key  # 没下载成功的不进统计
    stamp = partition_path(cfg, "um_klines_1h", "2020-01", "BTCUSDT").stat().st_mtime_ns
    again = build_kline_dataset(cfg, "um_klines_1h", log=lambda message: None)
    assert (again.n_built, again.n_skipped, again.n_pending) == (0, 3, 1)
    assert partition_path(cfg, "um_klines_1h", "2020-01", "BTCUSDT").stat().st_mtime_ns == stamp  # 已是最新的分区不重写
    forced = build_kline_dataset(cfg, "um_klines_1h", log=lambda message: None, force=True)
    assert (forced.n_built, forced.n_skipped) == (3, 0) and load_stats(cfg, "um_klines_1h").height == 3  # 统计按键覆盖，不累加


def test_price_only_and_spot_datasets_use_their_own_schemas_and_symbols(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_premium_index_1h", {("BTCUSDT", "2020-01"): kline_zip("BTCUSDT", "2020-01", [T0])})
    lay_out(cfg, "spot_klines_1h", {("BTCUSDT", "2020-01"): kline_zip("BTCUSDT", "2020-01", [T0], header=False)})
    assert build_kline_dataset(cfg, "um_premium_index_1h", log=lambda message: None).n_built == 1
    assert build_kline_dataset(cfg, "spot_klines_1h", log=lambda message: None).n_built == 1
    premium = pl.read_parquet(partition_path(cfg, "um_premium_index_1h", "2020-01", "BTCUSDT"))
    assert premium.schema == PRICE_SCHEMA and "volume" not in premium.columns and premium["symbol"].to_list() == [BTC]
    spot = pl.read_parquet(partition_path(cfg, "spot_klines_1h", "2020-01", "BTCUSDT"))
    assert spot.schema == KLINE_SCHEMA and spot["symbol"].to_list() == ["BTC/USDT"]


def test_a_corrupt_archive_fails_loudly_without_stopping_the_others(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_klines_1h", {("BTCUSDT", "2020-01"): kline_zip("BTCUSDT", "2020-01", [T0]), ("ETHUSDT", "2020-01"): b"not a zip"})
    summary = build_kline_dataset(cfg, "um_klines_1h", log=lambda message: None)
    assert (summary.n_built, summary.n_failed, summary.ok) == (1, 1, False)
    assert summary.failures[0][0] == "ETHUSDT 2020-01" and "ArchiveError" in summary.failures[0][1]
    assert not partition_path(cfg, "um_klines_1h", "2020-01", "ETHUSDT").exists()
    assert "ETHUSDT" not in load_stats(cfg, "um_klines_1h")["symbol"].to_list()


def test_duplicate_open_time_keeps_the_last_row():
    frame, stats = parse_kline_csv(KLINE_HEADER + b"\n" + kline_rows([T0, T0 + HOUR, T0]))
    assert stats.n_dup_open_time == 1 and stats.n_unsorted == 1
    out = kline_frame(frame, BTC, price_only=False)
    assert ms(out["open_time"]) == [T0, T0 + HOUR] and out["close"].to_list() == [107.0, 106.0]


def test_tail_partition_holds_only_closed_bars_and_the_monthly_archive_wins(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    lay_out(cfg, "um_klines_1h", {("ETHUSDT", "2026-12"): kline_zip("ETHUSDT", "2026-12", [T0])})
    snap = cfg.raw_dir("um_klines_1h") / "rest" / "20261213T160000Z"
    snap.mkdir(parents=True)
    (snap / "BTCUSDT.json").write_bytes(json.dumps(rest_rows([T0 + i * HOUR for i in range(6)])).encode())
    (snap / "ETHUSDT.json").write_bytes(json.dumps(rest_rows([T0])).encode())
    (snap / "DOGEUSDT.json").write_text("[]", encoding="utf-8")  # 本月 REST 没有返回任何 K 线的合约
    (snap / SNAPSHOT_META).write_bytes(json.dumps({
        "dataset": "um_klines_1h", "as_of": "2026-12-13T16:00:00+00:00", "start_ms": T0, "end_ms": T0 + 4 * HOUR + 1_800_000,
        "symbols": ["BTCUSDT", "ETHUSDT"], "unavailable": [],
    }).encode())
    time.sleep(0.01)
    summary = build_tail_partitions(cfg, "um_klines_1h", log=lambda message: None)
    assert (summary.n_built, summary.n_skipped, summary.n_failed) == (1, 2, 0)  # ETH 的 12 月月度归档已就绪，以它为准；DOGE 本月无数据
    out = pl.read_parquet(partition_path(cfg, "um_klines_1h", "2026-12", "BTCUSDT"))
    assert out.height == 4 and out["source"].to_list() == ["rest"] * 4  # 快照时刻 04:30：04:00 及之后的 K 线还没收盘
    assert ms(out["open_time"]) == [T0 + i * HOUR for i in range(4)] and max(ms(out["available_time"])) == T0 + 4 * HOUR
    assert load_stats(cfg, "um_klines_1h").filter(pl.col("source") == "rest")["n_rows"].to_list() == [4]
    again = build_tail_partitions(cfg, "um_klines_1h", log=lambda message: None)
    assert (again.n_built, again.n_skipped) == (0, 3)  # REST 分区已是最新、ETH 仍以月度归档为准、DOGE 本月无数据


def test_metrics_month_partition_waits_for_every_listed_day(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    days = ["2020-01-01", "2020-01-02", "2020-01-03"]
    blobs = {("BTCUSDT", day): metrics_zip("BTCUSDT", day) for day in days}
    lay_out(cfg, "metrics_5m", {("BTCUSDT", "2020-01-01"): blobs[("BTCUSDT", "2020-01-01")]})
    assert build_metrics_dataset(cfg, log=lambda message: None).n_pending == 0  # 清单里只有 1 天、已处理：这 1 天就是一个分区
    lay_out(cfg, "metrics_5m", blobs, statuses={("BTCUSDT", "2020-01-03"): None})  # 第 3 天在清单里，但下载器还没处理到
    pending = build_metrics_dataset(cfg, log=lambda message: None)
    assert (pending.n_built, pending.n_pending) == (0, 1)  # 整个月分区都要等
    assert pl.read_parquet(partition_path(cfg, "metrics_5m", "2020-01", "BTCUSDT")).height == 48  # 上一轮已落盘的分区原样留着，不重写
    lay_out(cfg, "metrics_5m", blobs, statuses={("BTCUSDT", "2020-01-03"): "failed"})
    assert build_metrics_dataset(cfg, log=lambda message: None).n_pending == 1  # 下载失败的同样等重试，不带着缺口落盘
    gone = cfg.raw_dir("metrics_5m") / "BTCUSDT" / "BTCUSDT-metrics-2020-01-02.zip"
    keep = gone.read_bytes()
    gone.unlink()
    assert build_metrics_dataset(cfg, log=lambda message: None).n_pending == 1  # 状态是 ok 但原始文件不在：计入待办，不悄悄跳过
    gone.write_bytes(keep)
    lay_out(cfg, "metrics_5m", {**blobs, ("BTCUSDT", "2020-01-04"): None}, statuses={("BTCUSDT", "2020-01-04"): "missing"})
    built = build_metrics_dataset(cfg, log=lambda message: None)
    assert (built.n_built, built.n_pending, built.n_failed) == (1, 0, 0)
    out = pl.read_parquet(partition_path(cfg, "metrics_5m", "2020-01", "BTCUSDT"))
    assert out.schema == METRICS_SCHEMA and out.height == 144  # 3 天 × 48 行：确定缺失的那天不补行
    assert out["file_day"].to_list() == sorted(out["file_day"].to_list()) and out["symbol"].unique().to_list() == [BTC]
    assert out["row_in_file"].to_list()[:4] == [0, 1, 2, 3] and sorted(out["ts_5m"].dt.minute().unique().to_list()) == [0, 30]
    stats = load_stats(cfg, "metrics_5m")
    assert stats.height == 1 and (stats["n_files"][0], stats["n_raw_rows"][0], stats["incomplete"][0], stats["source"][0]) == (3, 144, True, "daily")
    assert stats["period"][0] == "2020-01"
    fresh = build_metrics_dataset(cfg, log=lambda message: None)
    assert (fresh.n_built, fresh.n_skipped) == (0, 1)


def metrics_day_zip(symbol: str, day: str, *lines: str) -> bytes:
    """一个只含给定数据行的日度 metrics 归档。"""
    header = "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
    header += "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    return zipped((header + "".join(line + "\n" for line in lines)).encode(), f"{symbol}-metrics-{day}.csv")


def test_metrics_month_partition_takes_the_rows_by_their_label_month(tmp_path: Path):
    """标签记区间结束的合约：月末最后一天的归档末尾是下月 1 日 00:00 的那一行。它归下月的分区——按月读取时才不会丢。"""
    cfg = make_cfg(tmp_path)
    midnight = "2020-02-01 00:00:00,BTCUSDT,101,5050,1.1,1.2,1.3,0.8"
    january = {
        ("BTCUSDT", "2020-01-30"): metrics_day_zip("BTCUSDT", "2020-01-30", "2020-01-30 23:55:00,BTCUSDT,100,5000,1.1,1.2,1.3,0.9"),
        ("BTCUSDT", "2020-01-31"): metrics_day_zip("BTCUSDT", "2020-01-31", "2020-01-31 23:55:00,BTCUSDT,100.5,5025,1.1,1.2,1.3,0.9", midnight),
    }
    lay_out(cfg, "metrics_5m", january)  # 窗口末端：2 月还没有归档
    assert build_metrics_dataset(cfg, log=lambda message: None).n_built == 1
    assert pl.read_parquet(partition_path(cfg, "metrics_5m", "2020-01", "BTCUSDT")).height == 2
    assert not partition_path(cfg, "metrics_5m", "2020-02", "BTCUSDT").exists()  # 那一行先不写：等 2 月的归档处理后再带上
    world = {**january, ("BTCUSDT", "2020-02-01"): metrics_day_zip("BTCUSDT", "2020-02-01", "2020-02-01 00:05:00,BTCUSDT,102,5100,1.1,1.2,1.3,0.7")}
    lay_out(cfg, "metrics_5m", world)
    assert build_metrics_dataset(cfg, log=lambda message: None).n_pending == 0
    february = partition_path(cfg, "metrics_5m", "2020-02", "BTCUSDT")
    out = pl.read_parquet(february)
    assert out.height == 2 and out["create_time"].dt.hour().to_list() == [0, 0] and out["create_time"].dt.minute().to_list() == [0, 5]
    assert out["file_day"].to_list() == [date(2020, 1, 31), date(2020, 2, 1)] and out["row_in_file"].to_list() == [1, 0]
    stats = load_stats(cfg, "metrics_5m").sort("period")
    assert stats["period"].to_list() == ["2020-01", "2020-02"] and stats["n_rows"].to_list() == [2, 2]
    assert stats["n_files"].to_list() == [2, 2] and stats["incomplete"].to_list() == [False, False]  # 2 月：本月 1 个 + 上月最后 1 个
    reader = DataExtReader(cfg.root, threads=2)
    hour = reader.metrics_hourly(start="2020-02-01", end="2020-02-02")
    assert hour.height == 1 and hour["n_samples_5m"].to_list() == [2] and hour["oi_contracts"].to_list() == [102.0]
    assert hour["taker_ls_vol_ratio"].to_list() == [0.75]  # (0.8 + 0.7) / 2：00:00 那个样本取到了
    assert build_metrics_dataset(cfg, log=lambda message: None).n_skipped == 2  # 两个分区都已是最新
    lay_out(cfg, "metrics_5m", world, statuses={("BTCUSDT", "2020-01-31"): "failed"})  # 上月最后一个归档下载失败、等重试
    waiting = build_metrics_dataset(cfg, log=lambda message: None)
    assert (waiting.n_built, waiting.n_pending) == (0, 2) and pl.read_parquet(february).height == 2  # 1 月与 2 月都等重试，旧分区原样留着
    lay_out(cfg, "metrics_5m", {**world, ("BTCUSDT", "2020-01-31"): None}, statuses={("BTCUSDT", "2020-01-31"): "missing"})
    rebuilt = build_metrics_dataset(cfg, log=lambda message: None)
    assert (rebuilt.n_built, rebuilt.n_pending) == (2, 0)
    stats = load_stats(cfg, "metrics_5m").sort("period")
    assert stats["incomplete"].to_list() == [True, True] and stats["n_rows"].to_list() == [1, 1] and stats["n_files"].to_list() == [1, 1]


def test_metrics_keeps_the_cross_midnight_duplicates_with_their_file_of_origin(tmp_path: Path):
    """次日 00:00:00 的标签同时出现在两个日度文件里（末行 / 首行）：分区原样保留两行并带各自的 ``file_day``，去重留给读取层。"""
    cfg = make_cfg(tmp_path)

    def zipped_day(day: str, *lines: str) -> bytes:
        return metrics_day_zip("BTCUSDT", day, *lines)

    lay_out(cfg, "metrics_5m", {
        ("BTCUSDT", "2020-01-01"): zipped_day("2020-01-01", "2020-01-01 23:55:00,BTCUSDT,100,5000,1.1,1.2,1.3,0.9",
                                              "2020-01-02 00:00:00,BTCUSDT,101,5050,1.1,1.2,1.3,0.8"),
        ("BTCUSDT", "2020-01-02"): zipped_day("2020-01-02", "2020-01-02 00:00:00,BTCUSDT,101,5050,1.1,1.2,1.3,0.8",
                                              "2020-01-02 00:05:00,BTCUSDT,102,5100,1.1,1.2,1.3,0.7"),
    })
    assert build_metrics_dataset(cfg, log=lambda message: None).n_built == 1
    out = pl.read_parquet(partition_path(cfg, "metrics_5m", "2020-01", "BTCUSDT"))
    assert out.height == 4 and out["create_time"].n_unique() == 3 and load_stats(cfg, "metrics_5m")["n_dup_open_time"][0] == 1
    at_midnight = (pl.col("create_time").dt.hour().cast(pl.Int32) == 0) & (pl.col("create_time").dt.minute().cast(pl.Int32) == 0)
    midnight = out.filter(at_midnight).sort("file_day")
    assert midnight["file_day"].to_list() == [date(2020, 1, 1), date(2020, 1, 2)] and midnight["row_in_file"].to_list() == [1, 0]
