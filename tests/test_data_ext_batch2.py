"""Phase 22-A · ``data_ext`` Batch 2 的测试（docs/PHASE22A_REGISTER.md 第 6 节）。

覆盖：解析器、分页计划、因果滞后与封存截断断言、离线 ``--smoke-test``、续跑、参照复刻对 ``src.indep_ai`` 原实现逐位一致、
常数对登记 yaml 逐项一致、AST 隔离、策略汇总的读入闸门，以及端到端审计（合成世界里埋一个已知方向的信号，
核对因果对齐的方向与统计口径）。
"""
from __future__ import annotations

import io
import json
import math
import os
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM, UTC
from src.data_ext import batch2 as b2
from src.data_ext import batch2_audit as au
from src.data_ext import batch2_reference as ref
from src.data_ext import batch2_stats as st
from src.data_ext.batch2 import COMPLETE, PARTIAL, IngestSettings, SealBreach, StateStore
from src.data_ext.config import load_data_ext_config
from src.data_ext.http import Response
from src.data_ext.ingest import sha256_hex
from src.data_ext.parsers import ArchiveError
from test_data_ext_isolation import project_roots, touches_data_ext
from panel_factory import frame_from_bars, regular_bars
from test_phase5_carry import assert_tables_well_formed

ROOT = Path(__file__).resolve().parents[1]
HOUR = timedelta(hours=1)
MAY_1 = int(datetime(2024, 5, 1, tzinfo=UTC).timestamp())  # 2024-05-01 00:00 UTC 的纪元秒
REGISTERED = ROOT / "docs" / "phase22a_batch2_sources.yaml"


def _premium_csv(stamps_ms: list[int], close: list[float]) -> bytes:
    lines = ["open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"]
    for stamp, value in zip(stamps_ms, close, strict=True):
        lines.append(f"{stamp},{value!r},{value + 2e-6!r},{value - 3e-6!r},{value!r},0,{stamp + 3_600_000 - 1},0,0,0,0,0")
    return ("\n".join(lines) + "\n").encode()


def _zip(name: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0)), payload)
    return buffer.getvalue()


def _client(fetch, workers: int = 2) -> object:
    client = b2.HttpClient(workers=workers, rate_per_sec=50.0, max_attempts=1, fetch=fetch, sleeper=lambda seconds: None)
    return b2._set_gates(client, load_data_ext_config(ROOT / "configs" / "data_ext.yaml", workers=workers))


def _settings(log=None) -> IngestSettings:
    return IngestSettings(workers=2, min_free_gb=0.0, min_free_frac=0.0, log=log or (lambda message: None), sleeper=lambda seconds: None)


# --------------------------------------------------------------------------------------
# 常数对登记 yaml / 封存断言 / 分页
# --------------------------------------------------------------------------------------
def test_specs_match_the_registered_yaml():
    spec = yaml.safe_load(REGISTERED.read_text(encoding="utf-8"))
    for source in b2.SOURCES:
        entry = spec["sources"][b2.DATASET_OF[source]]
        assert [item["name"] for item in entry["candidate_features"]] == list(b2.SPECS[source].candidates), source
        assert entry["expected_start"] == b2.SPECS[source].start.date().isoformat(), source
        assert entry["granularity"] == b2.SPECS[source].granularity, source
    window = spec["dev_window"]
    stamp = "%Y-%m-%d %H:%M:%S"
    assert window["start"] == b2.DEV_START.strftime(stamp) and window["sealed_from"] == DEV_SEALED_FROM.strftime(stamp)
    assert datetime.fromisoformat(window["end"]).replace(tzinfo=UTC) == b2.DEV_END  # yaml 的时间戳不带时区，按 UTC 解释
    assert spec["sources"]["coinbase_spot_1h"]["endpoint"] == b2.COINBASE_ENDPOINT + "?granularity=3600"
    assert spec["sources"]["defillama_stablecoins_1d"]["endpoint"] == b2.DEFILLAMA_ENDPOINT
    assert spec["sources"]["deribit_dvol_1h"]["endpoint"] == b2.DERIBIT_ENDPOINT
    assert spec["sources"]["coinbase_spot_1h"]["products"] == list(b2.COINBASE_PRODUCTS)
    assert spec["sources"]["deribit_dvol_1h"]["currencies"] == list(b2.DERIBIT_CURRENCIES)
    assert spec["sources"]["binance_um_premium_1h"]["endpoint"].endswith("/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{yyyy}-{mm}.zip")
    assert b2.premium_key("BTCUSDT", "2024-05").endswith("/premiumIndexKlines/BTCUSDT/1h/BTCUSDT-1h-2024-05.zip")
    assert spec["raw_root"] == "data_ext/batch2" and spec["register_doc"] == "docs/PHASE22A_REGISTER.md"
    assert au.ALL_FEATURES == (*b2.SPECS["premium"].candidates, *b2.SPECS["coinbase"].candidates, *b2.SPECS["defillama"].candidates, *b2.SPECS["deribit"].candidates)


@pytest.mark.parametrize("dtype", ["ms_utc", "us_utc", "naive", "date"])
def test_seal_assertion_accepts_only_records_before_the_line(dtype):
    line = DEV_SEALED_FROM
    before, after = line - HOUR, line + HOUR
    cast = {"ms_utc": pl.Datetime("ms", "UTC"), "us_utc": pl.Datetime("us", "UTC"), "naive": pl.Datetime("ms"), "date": pl.Date}[dtype]
    ok = pl.Series([before]).cast(cast)
    b2.assert_before_seal(ok, what="ok")
    b2.assert_before_seal(pl.Series([], dtype=cast), what="empty")
    b2.assert_before_seal(pl.Series([None], dtype=cast), what="null")
    for bad in (pl.Series([line]).cast(cast), pl.Series([after, before]).cast(cast)):
        with pytest.raises(SealBreach):
            b2.assert_before_seal(bad, what="bad")
    expected = datetime.combine(before.date(), datetime.min.time(), tzinfo=UTC) if dtype == "date" else before
    assert b2.max_epoch_ms(pl.Series([before]).cast(cast)) == int(expected.timestamp()) * 1000


def test_hourly_pages_are_closed_contiguous_and_cover_the_window():
    start, end = b2.SPECS["coinbase"].start, b2.SPECS["coinbase"].end
    pages = b2.hourly_pages(start, end, b2.COINBASE_PAGE_HOURS)
    assert pages[0] == (start, start + timedelta(hours=299)) and pages[-1][1] == end
    assert all(b + HOUR == next_a for (_, b), (next_a, _) in zip(pages[:-1], pages[1:], strict=True))
    assert sum(int((b - a) / HOUR) + 1 for a, b in pages) == int((end - start) / HOUR) + 1
    assert len(b2.coinbase_units()) == 2 * len(pages) and all(u.start is not None and u.end is not None for u in b2.coinbase_units())
    deribit = b2.hourly_pages(b2.SPECS["deribit"].start, b2.SPECS["deribit"].end, b2.DERIBIT_PAGE_HOURS)
    assert all(int((b - a) / HOUR) + 1 <= b2.DERIBIT_PAGE_CAP for a, b in deribit) and len(b2.deribit_units()) == 2 * len(deribit)
    with pytest.raises(ValueError):
        b2.hourly_pages(start, start - timedelta(hours=1), 300)
    with pytest.raises(ValueError):
        b2.hourly_pages(start.replace(minute=30), end, 300)
    unit = b2.coinbase_units(products=("BTC-USD",), start=start, end=start + timedelta(hours=2))[0]
    assert "granularity=3600" in unit.url and "start=2020-07-01T00%3A00%3A00Z" in unit.url and unit.key == "BTC-USD/20200701T000000_20200701T020000"


# --------------------------------------------------------------------------------------
# 解析器
# --------------------------------------------------------------------------------------
def test_premium_parser_keeps_price_columns_and_checks_month_and_seal():
    stamps = [(MAY_1 + 3_600 * k) * 1000 for k in range(48)]  # 2024-05-01 00:00 UTC 起
    blob = _zip("AAAUSDT-1h-2024-05.csv", _premium_csv(stamps, [1e-4 * (1 + k / 1000) for k in range(48)]))
    frame = b2.parse_premium_zip(blob, "AAAUSDT", "2024-05")
    assert frame.columns == list(b2.PREMIUM_SCHEMA) and frame.height == 48
    assert frame["available_time"][0] == frame["open_time"][0] + HOUR and frame["close_time"][0] == frame["open_time"][0] + HOUR - timedelta(milliseconds=1)
    assert frame["close"][5] == pytest.approx(1e-4 * (1 + 5 / 1000))
    with pytest.raises(ArchiveError):
        b2.parse_premium_zip(blob, "AAAUSDT", "2024-07")  # 整份归档的 K 线都不属于该月
    with pytest.raises(ArchiveError):
        b2.parse_premium_zip(b"not a zip", "AAAUSDT", "2024-05")


def test_coinbase_and_deribit_parsers_build_hourly_bars():
    rows = [[MAY_1 + 3_600 * k, 9.0, 11.0, 10.0, 10.5, 12.5] for k in (3, 2, 1, 0)]  # 最新在前
    frame = b2.parse_coinbase_candles(json.dumps(rows).encode(), "BTC-USD")
    assert frame.columns == list(b2.COINBASE_SCHEMA) and frame.height == 4
    assert frame["open_time"].to_list() == sorted(frame["open_time"].to_list())
    assert frame["open"][0] == 10.0 and frame["high"][0] == 11.0 and frame["low"][0] == 9.0 and frame["close"][0] == 10.5 and frame["volume"][0] == 12.5
    assert frame["available_time"][0] == datetime.fromtimestamp(rows[0][0] - 3 * 3_600, tz=UTC) + HOUR
    assert b2.parse_coinbase_candles(b"[]", "BTC-USD").height == 0
    for bad in (b"{}", json.dumps([[MAY_1 + 60, 1, 2, 3, 4, 5]]).encode(), json.dumps([[1, 2, 3]]).encode()):
        with pytest.raises(ValueError):
            b2.parse_coinbase_candles(bad, "BTC-USD")
    payload = {"jsonrpc": "2.0", "result": {"data": [[(MAY_1 + 3_600 * k) * 1000, 55.0, 55.5, 54.5, 55.1] for k in range(5)], "continuation": None}}
    frame = b2.parse_deribit_page(json.dumps(payload).encode(), "BTC")
    assert frame.columns == list(b2.DERIBIT_SCHEMA) and frame.height == 5 and frame["close"][2] == 55.1
    payload["result"]["continuation"] = MAY_1 * 1000
    with pytest.raises(ValueError):
        b2.parse_deribit_page(json.dumps(payload).encode(), "BTC")  # 页被截断：不静默接受
    with pytest.raises(ValueError):
        b2.parse_deribit_page(b'{"error": {"message": "boom"}}', "BTC")


def test_defillama_is_truncated_by_date_before_it_touches_disk():
    seal = int(DEV_SEALED_FROM.timestamp())

    def row(stamp: int) -> dict:
        return {"date": str(stamp), "totalCirculatingUSD": {"peggedUSD": 1e11 + stamp}, "totalCirculating": {"peggedUSD": 9e10 + stamp}}

    payload = [row(seal + 86_400 * k) for k in range(-40, 12)]  # 最后 12 行在封存线之后
    truncated, dropped = b2.truncate_defillama(json.dumps(payload).encode())
    assert dropped == 12
    kept = json.loads(truncated)
    assert [int(item["date"]) for item in kept] == [seal + 86_400 * k for k in range(-40, 0)]
    frame = b2.parse_defillama(truncated)
    assert frame.columns == list(b2.DEFILLAMA_SCHEMA) and frame.height == 40
    assert frame["snap_date"][-1] == DEV_SEALED_FROM.date() - timedelta(days=1)
    assert frame["available_time"][-1] == DEV_SEALED_FROM  # 当日快照到次日 00:00 UTC 才可用
    assert frame["total_circulating_usd_pegged_usd"][-1] == 1e11 + seal - 86_400
    with pytest.raises(SealBreach):
        b2.parse_defillama(json.dumps(payload).encode())  # 解析器自带封存断言：没截断的整表进不来
    with pytest.raises(ValueError):
        b2.truncate_defillama(b"{}")
    with pytest.raises(ValueError):
        b2.parse_defillama(json.dumps([row(seal - 86_400 * 3 + 3600)]).encode())  # 不在 UTC 00:00 边界

# --------------------------------------------------------------------------------------
# 因果对齐：逐币种特征、DefiLlama 滞后、as-of 下标
# --------------------------------------------------------------------------------------
def test_last_valid_index_points_at_the_last_closed_slot():
    valid = np.array([[0, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=bool)
    table = au.last_valid_index(valid)
    assert table[0].tolist() == [-1, -1, 1, 1, 3, 4] and table[1].tolist() == [-1, -1, -1, -1, -1, -1]
    assert au.last_valid_index(np.array([1, 0, 1], dtype=bool)).tolist() == [-1, 0, 0]


def test_premium_features_use_only_closed_bars():
    rng = np.random.default_rng(3)
    close = 1e-4 + np.cumsum(rng.normal(0, 1e-5, size=(3, 600)), axis=1)
    high, low = close + 1e-6, close - 1e-6
    sym, hour = np.array([0, 1, 2, 0]), np.array([300, 300, 300, 301])
    feats = au.premium_features(close, high, low, sym, hour)
    for k in range(3):  # 手算：as-of 槽位 = hour − 1，各窗口都以它结尾
        s, h = sym[k], hour[k]
        assert feats[k, 0] == close[s, h - 1]  # prem_close_1h
        assert feats[k, 1] == pytest.approx(close[s, h - 24 : h].mean())  # prem_mean_24h
        assert feats[k, 4] == pytest.approx((high[s, h - 24 : h] - low[s, h - 24 : h]).mean())  # prem_range_24h
        long = close[s, h - 168 : h]
        assert feats[k, 2] == pytest.approx((close[s, h - 1] - long.mean()) / (long.std(ddof=1) + 1e-8))  # prem_z_168h
        assert feats[k, 3] == pytest.approx(close[s, h - 24 : h].mean() - close[s, h - 48 : h - 24].mean())  # prem_chg_24h
    later, later_high, later_low = close.copy(), high.copy(), low.copy()  # 改动 t 及之后的槽位：t 的特征一个比特都不变
    later[:, 300:], later_high[:, 300:], later_low[:, 300:] = 5.0, 5.0, 5.0
    changed = au.premium_features(later, later_high, later_low, sym, hour)
    assert np.array_equal(feats[:3], changed[:3]) and not np.array_equal(feats[3:], changed[3:])  # t = 301 的特征确实用到了槽位 300
    holed, holed_high, holed_low = close.copy(), high.copy(), low.copy()  # t − 1h 缺线：as-of 退到更早的最新一根，窗口以它结尾
    holed[0, 299] = holed_high[0, 299] = holed_low[0, 299] = np.nan
    holed_feats = au.premium_features(holed, holed_high, holed_low, sym[:1], hour[:1])
    assert holed_feats[0, 0] == close[0, 298] and holed_feats[0, 1] == pytest.approx(close[0, 275:299].mean())
    sparse = close.copy()  # 有效槽位不足 2/3 → NaN；只看最后一根的特征不受影响
    sparse[:, 150:290] = np.nan
    sparse_feats = au.premium_features(sparse, sparse, sparse, sym[:1], hour[:1])
    assert np.isnan(sparse_feats[0, 1]) and np.isnan(sparse_feats[0, 2]) and sparse_feats[0, 0] == close[0, 299]


def _empty_grids(n_hours: int) -> au.MarketGrids:
    empty = np.full(n_hours, np.nan)
    return au.MarketGrids(
        t_ms=b2.epoch_ms(b2.DEV_START) + np.arange(n_hours, dtype=np.int64) * au.HOUR_MS, cb_close={"BTC-USD": empty, "ETH-USD": empty},
        cb_volume={"BTC-USD": empty}, spot_close={"BTCUSDT": empty, "ETHUSDT": empty}, spot_quote_volume={"BTCUSDT": empty}, dvol={"BTC": empty, "ETH": empty},
        stable_day=np.zeros(0, dtype=np.int64), stable_value=np.zeros(0),
    )


def test_defillama_feature_lags_a_full_calendar_day():
    n_hours = int((b2.DEV_END - b2.DEV_START) / HOUR) + 1
    grids = _empty_grids(n_hours)
    epoch_day = date(1970, 1, 1)

    def day(name: str) -> int:
        return (date.fromisoformat(name) - epoch_day).days

    days = list(range(day("2023-12-01"), day("2024-01-06") + 1))
    grids.stable_day = np.array(days, dtype=np.int64)
    grids.stable_value = np.array([1e11 * (1.0 + 0.001 * (index + 1)) for index in range(len(days))])  # 每天不同：取错一天就会被发现
    stamps = [datetime(2024, 1, 2, hour, tzinfo=UTC) for hour in (0, 7, 23)] + [datetime(2024, 1, 3, tzinfo=UTC)]
    hour = np.array([int((moment - b2.DEV_START) / HOUR) for moment in stamps])
    frame = pl.DataFrame({"timestamp": [b2.DEV_START + timedelta(hours=h) for h in range(2600, 2700)], "symbol": ["BTC/USDT:USDT"] * 100})
    frame = frame.with_columns(pl.lit(100.0).alias("open"), pl.lit(101.0).alias("high"), pl.lit(99.0).alias("low"), pl.lit(100.5).alias("close"),
                               pl.lit(1.0).alias("quote_volume"), pl.lit(0.5).alias("taker_buy_quote_volume"), pl.lit(0.0).alias("funding_rate"))
    dense = ref.build_dense(frame, b2.DEV_START, b2.DEV_END)
    out = au.market_features(grids, dense, hour)
    col = {name: index for index, name in enumerate(au.MARKET_FEATURES)}
    value = {d: 1e11 * (1.0 + 0.001 * (d - days[0] + 1)) for d in days}
    for k, used, before in ((0, "2024-01-01", "2023-12-25"), (1, "2024-01-01", "2023-12-25"), (2, "2024-01-01", "2023-12-25"), (3, "2024-01-02", "2023-12-26")):
        # t 时刻只看 snap_date <= t.date() − 1 天的最新快照；7 天 / 30 天前的值按自然日精确取
        assert out[k, col["stable_mcap_chg_7d"]] == pytest.approx(value[day(used)] / value[day(before)] - 1.0)
        assert out[k, col["stable_mcap_chg_30d"]] == pytest.approx(value[day(used)] / value[day(used) - 30] - 1.0)
    assert np.isnan(out[:, col["btc_dvol_level"]]).all() and np.isnan(out[:, col["cb_btc_prem_1h"]]).all()  # 其余源为空时恒为 NaN
    first = au.market_features(grids, dense, np.array([int((datetime(2023, 12, 1, tzinfo=UTC) - b2.DEV_START) / HOUR)]))  # 当日 00:00 的快照还不能用
    assert np.isnan(first[0, col["stable_mcap_chg_7d"]])
    late = au.market_features(grids, dense, np.array([int((datetime(2023, 12, 9, tzinfo=UTC) - b2.DEV_START) / HOUR)]))  # as-of 是 12-08：7 天前有、30 天前没有
    assert np.isnan(late[0, col["stable_mcap_chg_30d"]]) and not np.isnan(late[0, col["stable_mcap_chg_7d"]])  # 30 天前还没有数据


# --------------------------------------------------------------------------------------
# 参照复刻逐位一致
# --------------------------------------------------------------------------------------
def _synthetic_panel(seed: int = 7) -> tuple[pl.DataFrame, datetime, datetime]:
    start = datetime(2023, 6, 1, tzinfo=UTC)
    rng = np.random.default_rng(seed)
    n = 24 * 300
    symbols = [f"S{index:02d}/USDT:USDT" for index in range(14)] + ["USDC/USDT:USDT", "LATE/USDT:USDT", "GAPPY/USDT:USDT"]
    bars = {}
    for k, symbol in enumerate(symbols):
        first = 24 * 250 if symbol.startswith("LATE") else 0
        count = n - first
        holes = set(rng.choice(count, size=60 if symbol.startswith("GAPPY") else 3, replace=False).tolist())
        closes = 100 + k + np.cumsum(rng.normal(0, 0.5, n + 3))
        bars[symbol] = regular_bars(count, open_of=lambda h, c=closes: float(c[h]), funding_every=8, funding=0.0001 * (1 + k), skip=holes, start_hour=first)
    quote = lambda symbol, hour: float(1e6 * (1 + symbols.index(symbol) * 3) * (1 + 0.1 * math.sin(hour / 50 + symbols.index(symbol))))  # noqa: E731
    return frame_from_bars(bars, start=start, quote_volume_of=quote), start, start + timedelta(hours=n - 1)


def test_reference_replica_is_bit_identical_to_the_indep_ai_originals():
    from src.indep_ai import dataset as dataset_module
    from src.indep_ai import universe as universe_module

    panel, start, end = _synthetic_panel()
    theirs, mine = universe_module.build_dense(panel, start, end), ref.build_dense(panel, start, end)
    for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate", "valid", "cum_valid", "cum_qv", "cum_funding"):
        assert np.array_equal(np.asarray(getattr(theirs, name)), np.asarray(getattr(mine, name)), equal_nan=True), name
    first, last = datetime(2024, 1, 1, tzinfo=UTC), end - timedelta(hours=30)
    pools = universe_module.monthly_pools(theirs, first, last, universe_module.UniverseParams()).pools
    assert ref.monthly_pools(mine, first, last) == pools and all(len(members) == 14 for members in pools.values())
    assert ref.monthly_pools(mine, first, last, ref.UniverseRules(top_n=5)) == {stamp: members[:5] for stamp, members in pools.items()}
    table = dataset_module.build_samples(theirs, pools, first, last, dataset_module.WindowParams(decision_hours=24, label_mode=dataset_module.LABEL_RESIDUAL))
    samples = ref.build_reference(mine, pools, first, last)
    assert np.array_equal(table.symbol_idx, samples.symbol_idx) and np.array_equal(table.hour_idx, samples.hour_idx)
    assert np.array_equal(table.n_valid, samples.n_valid) and np.array_equal(table.eligible, samples.eligible) and samples.eligible.sum() > 1_000
    assert np.array_equal(table.y, samples.y, equal_nan=True) and np.array_equal(table.y_residual, samples.y_residual, equal_nan=True)
    assert np.array_equal(table.tab, samples.tab, equal_nan=True) and samples.tab.shape == (samples.n, 28)  # 28 维特征逐位相同
    assert tuple(table.tab.shape) == (samples.n, len(ref.TABLE_FEATURES))
    assert ref.TABLE_FEATURES == dataset_module.TABLE_FEATURES
    bounds = ref.fold_bounds()
    assert len(bounds) == 21 and bounds[0][0] == datetime(2021, 3, 1, tzinfo=UTC) and bounds[3][1] == datetime(2022, 2, 28, 23, tzinfo=UTC)
    assert bounds[-1][1] == datetime(2026, 5, 31, 23, tzinfo=UTC) and all(a[1] + HOUR == b[0] for a, b in zip(bounds[:-1], bounds[1:], strict=True))
    with pytest.raises(ValueError):
        ref.fold_bounds(n_folds=20)


def test_new_modules_respect_the_ast_isolation():
    for path in (ROOT / "src" / "data_ext" / f"{name}.py" for name in ("batch2", "batch2_reference", "batch2_audit", "batch2_stats")):
        roots = project_roots(path)
        assert not any(root.startswith(("src.indep_ai", "src.joint", "src.portfolio", "src.cta")) for root in roots), sorted(roots)
    for path in (ROOT / "scripts" / "data_ext" / f"{name}.py" for name in ("ingest_batch2", "audit_batch2")):
        roots = project_roots(path)
        assert roots and all(root == "src" or root.startswith("src.data_ext") for root in roots), sorted(roots)
    offenders = [path.name for path in sorted((ROOT / "src" / "indep_ai").glob("*.py")) if touches_data_ext(project_roots(path))]
    assert offenders == []  # src/indep_ai/ 的任何模块都没有反向导入 data_ext

# --------------------------------------------------------------------------------------
# 离线冒烟 / 续跑 / 封存断言在采集里生效
# --------------------------------------------------------------------------------------
def test_offline_smoke_runs_the_whole_chain(tmp_path, monkeypatch):
    cfg = load_data_ext_config(ROOT / "configs" / "data_ext.yaml", root=tmp_path / "data_ext", workers=2)
    summaries = b2.run_smoke(cfg, out_dir=tmp_path / "smoke")
    assert [summaries[source]["status"] for source in b2.SOURCES] == [PARTIAL, COMPLETE, COMPLETE, COMPLETE]
    summary = json.loads(b2.summary_path(tmp_path / "smoke" / "batch2").read_text(encoding="utf-8"))
    assert summary["smoke"] is True and summary["complete"] is False
    assert summary["sources"]["premium"]["n_failed"] == 1 and "sha256 与 .CHECKSUM 不符" in summary["sources"]["premium"]["errors"][0]["error"]
    assert summary["sources"]["premium"]["n_missing"] == 1 and not (tmp_path / "data_ext").exists()
    monkeypatch.chdir(tmp_path)  # 入口的 --smoke-test 只写当前目录下的 outputs/_p22a_smoke/
    keep = os.environ.get("POLARS_MAX_THREADS")
    from scripts.data_ext import ingest_batch2

    if keep is None:
        os.environ.pop("POLARS_MAX_THREADS", None)
    else:
        os.environ["POLARS_MAX_THREADS"] = keep
    assert ingest_batch2.main(["--smoke-test", "--config", str(ROOT / "configs" / "data_ext.yaml"), "--root", str(tmp_path / "data_ext")]) == 0
    manifest = tmp_path / "outputs" / "_p22a_smoke" / "batch2" / "_manifest"
    assert (manifest / "batch2_ingest_summary.json").exists() and pl.read_parquet(manifest / "premium.parquet").height == 5  # 逐单元清单随摘要一起导出


def test_status_vocabulary_and_resume(tmp_path):
    counts = {"n_units": 3, "n_ok": 2, "n_missing": 1, "n_failed": 0, "n_pending": 0}
    assert b2.source_status(counts) == COMPLETE
    assert b2.source_status({**counts, "n_missing": 0, "n_pending": 1}) == PARTIAL
    assert b2.source_status({**counts, "n_ok": 0, "n_missing": 0, "n_failed": 3}) == b2.UNAVAILABLE
    assert b2.source_status({**counts, "n_ok": 0, "n_missing": 0, "n_failed": 0, "n_pending": 3}) == b2.RUNNING
    assert b2.source_status({**counts, "n_ok": 0, "n_missing": 3}) == COMPLETE  # 桶里没有归档也是确定结果
    world = b2.smoke_world(tmp_path / "world")
    root = tmp_path / "batch2"
    state = StateStore(b2.state_path(root))
    pairs = b2.dev_panel_pairs(world.panel_dir)
    assert pairs == [("AAA/USDT:USDT", "2024-05"), ("AAA/USDT:USDT", "2024-06"), ("BBB/USDT:USDT", "2024-05"), ("BBB/USDT:USDT", "2024-06"), ("CCC/USDT:USDT", "2024-06")]
    assert b2.load_symbol_map(world.registry_path, {symbol for symbol, _ in pairs}) == {
        "AAA/USDT:USDT": "AAAUSDT", "BBB/USDT:USDT": "BBBUSDT", "CCC/USDT:USDT": "CCCUSDT",
    }
    assert b2.strip_old_suffix("LUNA_OLD/USDT:USDT") == "LUNA/USDT:USDT" and b2.strip_old_suffix("BTC/USDT:USDT") is None
    with pytest.raises(KeyError):
        b2.load_symbol_map(world.registry_path, {"DDD/USDT:USDT"})
    client, units = _client(b2.smoke_fetch(world)), b2.premium_units(pairs, {"AAA/USDT:USDT": "AAAUSDT", "BBB/USDT:USDT": "BBBUSDT", "CCC/USDT:USDT": "CCCUSDT"})
    summary = b2.ingest_premium(client, state, root, units, _settings())
    assert (summary["status"], summary["n_ok"], summary["n_missing"], summary["n_failed"]) == (PARTIAL, 3, 1, 1) and summary["n_rows"] == 2_208
    world.calls.clear()
    again = b2.ingest_premium(client, state, root, units, _settings())  # 续跑：只有 failed 的那一个重试（zip + .CHECKSUM）
    assert len(world.calls) == 2 and again["n_rows"] == summary["n_rows"] and state.ok_keys("binance_um_premium_1h")[units[0].key]["status"] == b2.STATUS_OK
    assert units[4].key in world.calls[0] and units[4].key + ".CHECKSUM" in world.calls[1]
    # 核对结果随状态记录；--verify-checksums 只对未记核对结果的 ok 归档重新取 .CHECKSUM 比对并补记，不一致的只报告
    known = state.ok_keys("binance_um_premium_1h")
    assert summary["n_checksum_verified"] == 3 and all(known[unit.key]["checksum_verified"] for unit in units[:3])
    state.upsert("binance_um_premium_1h", [{"key": unit.key, "status": b2.STATUS_OK, "sha256": "0" * 64 if unit is units[1] else known[unit.key]["sha256"]} for unit in units[:3]])
    world.calls.clear()
    outcome = b2.verify_premium_checksums(client, state, units, workers=2, log=lambda message: None)
    assert (outcome["n_checked"], outcome["n_matched"], outcome["n_mismatched"], outcome["n_unavailable"]) == (3, 2, 1, 0), outcome
    assert outcome["mismatches"] == [units[1].key] and len(world.calls) == 3 and all(call.endswith(".CHECKSUM") for call in world.calls)
    known = state.ok_keys("binance_um_premium_1h")
    assert [known[unit.key]["checksum_verified"] for unit in units[:3]] == [True, False, True]
    assert b2.verify_premium_checksums(client, state, units, workers=2, log=lambda message: None)["n_checked"] == 1  # 续跑只复核没记上的那一个


def test_ingest_refuses_to_persist_sealed_rows(tmp_path):
    world = b2.smoke_world(tmp_path / "world")
    inner = b2.smoke_fetch(world)

    def fetch(parsed):
        response = inner(parsed)
        if "/products/BTC-USD/candles" in parsed.path and response.status == 200:  # mock 在页尾夹带封存线之后的一根 K 线
            rows = json.loads(response.body) + [[b2.epoch_ms(DEV_SEALED_FROM) // 1000, 1.0, 2.0, 1.0, 1.5, 1.0]]
            return Response(200, json.dumps(rows).encode(), {})
        return response

    root = tmp_path / "batch2"
    state = StateStore(b2.state_path(root))
    units = b2.coinbase_units(products=("BTC-USD",), start=datetime(2024, 5, 1, tzinfo=UTC), end=datetime(2024, 5, 2, 23, tzinfo=UTC))
    with pytest.raises(SealBreach):
        b2.ingest_coinbase(_client(fetch), state, root, units, _settings())
    assert not (root / units[0].raw_rel).exists() and not b2.landing_files(root, "coinbase_spot_1h")
    assert state.ok_keys("coinbase_spot_1h").get(units[0].key, {}).get("status") != b2.STATUS_OK


def test_failed_units_are_recorded_and_do_not_block_the_others(tmp_path):
    world = b2.smoke_world(tmp_path / "world")
    seen: list[str] = []

    def fetch(parsed):
        seen.append(parsed.path)
        if "/products/ETH-USD/candles" in parsed.path:
            return Response(500, b"boom", {})
        return b2.smoke_fetch(world)(parsed)

    root = tmp_path / "batch2"
    units = b2.coinbase_units(start=datetime(2024, 5, 1, tzinfo=UTC), end=datetime(2024, 5, 1, 23, tzinfo=UTC))
    summary = b2.ingest_coinbase(_client(fetch, workers=1), StateStore(b2.state_path(root)), root, units, _settings())
    assert summary["status"] == PARTIAL and summary["n_ok"] == 1 and summary["n_failed"] == 1 and "HttpError" in summary["errors"][0]["error"]
    assert b2.load_batch2(root, "coinbase_spot_1h")["product"].unique().to_list() == ["BTC-USD"]
    assert b2.source_status({"n_units": 2, "n_ok": 0, "n_missing": 0, "n_failed": 2, "n_pending": 0}) == b2.UNAVAILABLE
    assert len(seen) >= 2


# --------------------------------------------------------------------------------------
# 统计小工具与策略汇总的读入闸门
# --------------------------------------------------------------------------------------
def _write_strategy(folder: Path, *, dev: bool = True, last_day: str = "2021-03-10", base_tag: str = "0.0800%", poison: bool = False) -> None:
    folder.mkdir(parents=True)
    data = {"end": "2026-05-31 23:00:00" if dev else "2026-11-30 23:00:00", "sealed_from": "2026-06-01 00:00:00"}
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": {"data": data, "folds": {"n_folds": 21, "oos_start": "2021-03-01", "oos_end": "2026-05-31 23:00:00"}}}), encoding="utf-8")
    if poison:
        (folder / "summary.json").write_text("{not json", encoding="utf-8")  # 一旦被打开就是 JSONDecodeError
        return
    days = [(date(2021, 3, 1) + timedelta(days=k)).isoformat() for k in range((date.fromisoformat(last_day) - date(2021, 3, 1)).days + 1)]
    returns = [0.001 * ((-1) ** k) for k in range(len(days))]
    summary = {
        "smoke": False, "cost": {"base_tag": base_tag}, "seeds": ["g1", "g2"],
        "window": {"n_folds": 21, "oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00"},
        "runs": {unit: {"levels": {base_tag: {"daily_dates": days, "daily_returns": returns}}} for unit in ("g1", "g2")},
    }
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_strategy_loader_opens_the_summary_only_after_the_snapshot_proves_the_dev_window(tmp_path):
    _write_strategy(tmp_path / "p20_t2_db06")
    loaded = st.load_dev_strategy("p20_t2_db06", tmp_path)
    assert loaded["units"] == ["g1", "g2"] and loaded["dates"][0] == "2021-03-01" and loaded["series"]["g1"].size == 10
    aligned = st.strategy_daily(loaded, np.array([b2.epoch_ms(datetime(2021, 3, 2, tzinfo=UTC)), b2.epoch_ms(datetime(2021, 3, 20, tzinfo=UTC))]))
    assert aligned["g1"][0] == pytest.approx(-0.001) and np.isnan(aligned["g1"][1])  # D 日的收益与 t = D 00:00 配对；缺日记 NaN
    _write_strategy(tmp_path / "p16_c0_seq", dev=False, poison=True)
    with pytest.raises(ValueError, match="summary.json 未打开"):
        st.load_dev_strategy("p16_c0_seq", tmp_path)  # 非开发窗：汇总没有被打开（否则是 JSONDecodeError）
    _write_strategy(tmp_path / "p20_t2_c2_f06", last_day="2026-06-02")
    with pytest.raises(ValueError, match="越出 21 折开发窗"):
        st.load_dev_strategy("p20_t2_c2_f06", tmp_path)
    _write_strategy(tmp_path / "p21_g03_f03_db06", base_tag="0.0500%")
    with pytest.raises(ValueError, match="基准成本档"):
        st.load_dev_strategy("p21_g03_f03_db06", tmp_path)
    assert [run_id for _, run_id in st.STRATEGIES] == ["p21_g03_f03_db06", "p20_t2_db06", "p20_t2_c2_f06", "p16_c0_seq"]
    assert st.DEV_FACTS == {"n_folds": "21", "oos_start": "2021-03-01", "oos_end": "2026-05-31", "data_end": "2026-05-31", "sealed_from": "2026-06-01"}


def test_statistics_helpers():
    rng = np.random.default_rng(1)
    values = rng.normal(0.05, 0.2, size=400)
    assert st.newey_west_t(values) == pytest.approx(values.mean() / (values.std(ddof=1) / math.sqrt(400)), rel=0.3)
    assert st.newey_west_t(np.ones(50)) is None and st.newey_west_t(np.zeros(2)) is None
    x = np.arange(100.0)
    assert au.spearman(x, x ** 2) == pytest.approx(1.0) and au.spearman(x, -x) == pytest.approx(-1.0)
    assert au.spearman(np.array([1.0, 1.0, 1.0]), x[:3]) is None and au.spearman(np.array([np.nan, 1.0, 2.0]), x[:3]) is None
    tied = np.array([3.0, 1.0, 1.0, 2.0, np.nan])
    assert au.average_ranks(tied)[:4].tolist() == [4.0, 1.5, 1.5, 3.0] and np.isnan(au.average_ranks(tied)[4])
    feature = np.arange(300.0)
    stats = st.conditional_terciles(feature, {"g1": feature / 1e4 + rng.normal(0, 1e-3, 300), "g2": feature / 2e4 + rng.normal(0, 1e-3, 300)})
    assert stats["terciles"]["low"]["n_days"] == 100 and stats["terciles"]["high"]["mean_bps"] > stats["terciles"]["low"]["mean_bps"] > 0
    assert st.conditional_terciles(np.zeros(10), {"g1": np.ones(10)})["terciles"] == {}
    ic = np.full(40, 0.1)
    assert st.ic_summary(ic, np.arange(40) * st.N_FOLDS // 40, np.arange(40) // 14)["recent_10_fold_mean"] == pytest.approx(0.1)
    assert st.ic_summary(ic, np.arange(40) // 4, np.arange(40) // 14)["recent_10_fold_mean"] is None  # 只有前 10 折有数据时近 10 折无从谈起
    assert st.daily_rank_ic(feature, feature, np.ones(300, bool), np.arange(300) // 10, 30)[0] == pytest.approx(1.0)
    assert np.isnan(st.daily_rank_ic(feature[:4], feature[:4], np.ones(4, bool), np.zeros(4, dtype=int), 1)[0])  # 成员不足 5 个


# --------------------------------------------------------------------------------------
# 端到端：合成世界里埋两个已知方向的信号，走完「落盘 → 审计 → 报告」
# --------------------------------------------------------------------------------------
def _dvol_level(hour: int) -> float:
    """mock 的 BTC DVOL：与 :func:`src.data_ext.batch2.smoke_fetch` 的 dvol 分支同一公式。"""
    return 55.0 + 1e-3 * ((int(b2.DEV_START.timestamp()) * 1000 + hour * 3_600_000) // 3_600_000 % 300)


def _write(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _audit_world(root: Path, seed: int = 5) -> dict:
    """合成仓库：开发面板（15 个标的 × 全窗）、aux_panel、Batch 1 注册表与现货参照价、Batch 2 四类源（mock 落盘）、四条策略的入库汇总。

    埋两个已知方向的信号：标的 d 日的开盘到开盘收益 = 0.03 × (d − 1 日 23:00 溢价的截面 z) + 噪声；策略 d 日的收益 =
    0.004 × (d 日 00:00 as-of 的 BTC DVOL 的全窗 z) + 噪声。对齐的方向或天数错了，这两个信号就会消失。"""
    rng = np.random.default_rng(seed)
    n_hours = int((b2.DEV_END - b2.DEV_START) / HOUR) + 1
    n_days = n_hours // 24
    names = [f"S{index:02d}" for index in range(12)] + ["USDC", "LATE", "LUNA_OLD", "BTC", "ETH"]  # 真实开发面板里一直有 BTC / ETH 永续
    symbols = [f"{name}/USDT:USDT" for name in names]
    width = len(symbols)
    premium = 5e-5 + np.cumsum(rng.normal(0, 4e-6, size=(width, n_hours)), axis=1)  # 逐标的溢价随机游走
    last = premium[:, [24 * day - 1 for day in range(1, n_days + 1)]]  # d − 1 日 23:00 的溢价 → d 日的收益
    zscore = (last - last.mean(axis=0)) / (last.std(axis=0) + 1e-12)
    daily = 0.03 * zscore + 0.006 * rng.normal(size=zscore.shape)
    noise = rng.normal(0, 0.0015, size=(width, n_days, 24))
    hourly = daily[:, :, None] / 24 + noise - noise.mean(axis=2, keepdims=True)  # 日内路径的收益之和 = 当日的开盘到开盘收益
    level = np.concatenate([np.zeros((width, 1)), np.cumsum(hourly.reshape(width, n_hours), axis=1)], axis=1)
    base = 50.0 * (1.0 + 0.1 * np.arange(width))[:, None]
    opens, closes = base * np.exp(level[:, :-1]), base * np.exp(level[:, 1:])  # close[t] = open[t + 1]
    closes[:, -1] = opens[:, -1]
    present = np.ones((width, n_hours), dtype=bool)
    present[13, : int((datetime(2021, 6, 1, tzinfo=UTC) - b2.DEV_START) / HOUR)] = False  # LATE：2021-06-01 才上市
    present[14, rng.choice(n_hours, size=n_hours // 33, replace=False)] = False  # LUNA_OLD：约 3% 缺线
    high, low = np.maximum(opens, closes) * 1.001, np.minimum(opens, closes) * 0.999
    quote = (1e8 * (1.0 + 3.0 * np.arange(width)))[:, None] * (1.0 + 0.1 * np.sin(np.arange(n_hours) / 50.0))  # 30 天 ADV 远高于 5,000 万
    funding = np.where(np.arange(n_hours) % 8 == 0, 1e-5, 0.0)
    stamps = pl.datetime_range(b2.DEV_START, b2.DEV_END, "1h", time_zone="UTC", eager=True).cast(pl.Datetime("ms", "UTC"))
    year, month = stamps.dt.year().to_numpy(), stamps.dt.month().to_numpy()
    symbol_col = np.concatenate([np.full(int(present[k].sum()), symbols[k]) for k in range(width)])
    hour_col = np.concatenate([np.flatnonzero(present[k]) for k in range(width)])
    pick = lambda column: np.concatenate([column[k, present[k]] for k in range(width)])  # noqa: E731
    panel = pl.DataFrame({
        "timestamp": stamps[hour_col], "symbol": symbol_col, "open": pick(opens), "high": pick(high), "low": pick(low), "close": pick(closes),
        "volume": pick(quote) / pick(closes), "quote_volume": pick(quote), "count": pl.Series(np.full(hour_col.size, 100, dtype=np.int64)),
        "taker_buy_volume": pick(quote) / pick(closes) / 2, "taker_buy_quote_volume": pick(quote) / 2, "mark_close": pick(closes), "funding_rate": funding[hour_col],
    })
    with_months = panel.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("ym"))
    for part in with_months.partition_by("ym", maintain_order=True):
        ym = part["ym"][0]
        _write(part.drop("ym"), root / "outputs" / "p13a_dev_panels" / "panel" / f"year={ym[:4]}" / f"month={ym[5:]}" / "data.parquet")
    aux = panel.select("timestamp", "symbol").with_columns(
        pl.Series("premium_close", pick(premium)), pl.Series("premium_high", pick(premium + 2e-6)), pl.Series("premium_low", pick(premium - 3e-6)),  # 与 _premium_csv 同一组
        pl.Series("index_close", pick(premium)),
        *[pl.lit(None, dtype=pl.Float64).alias(name) for name in ("m5_oi_close", "m5_oi_min_step_chg", "m5_taker_ratio_mean", "m5_taker_ratio_q90_q10", "m5_taker_ratio_skew_proxy", "m5_top_ls_acc_close", "m5_top_ls_pos_close", "m5_global_ls_acc_close")],
    ).with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("ym"))
    for part in aux.partition_by("ym", maintain_order=True):
        ym = part["ym"][0]
        _write(part.drop("ym"), root / "outputs" / "p13a_dev_panels" / "aux_panel" / f"year={ym[:4]}" / f"month={ym[5:]}" / "aux.parquet")
    manifest = root / "data_ext" / "binance" / "_manifest"
    manifest.mkdir(parents=True)
    pl.DataFrame({
        "symbol": symbols + ["BTC/USDT", "ETH/USDT"],
        "vision_symbol": [f"{name}USDT" for name in names[:-1]] + ["LUNAUSDT", "BTCUSDT", "ETHUSDT"],
        "market": ["um"] * width + ["spot", "spot"],
    }).write_parquet(manifest / "symbols.parquet")
    for vision, name in (("BTCUSDT", "BTC"), ("ETHUSDT", "ETH")):  # Batch 1 的现货参照价（月度分区）
        walk = 50.0 * np.cumsum(np.exp(rng.normal(0, 0.002, size=n_hours)))
        spot = pl.DataFrame({
            "symbol": f"{name}/USDT", "open_time": stamps, "close_time": stamps + timedelta(hours=1) - timedelta(milliseconds=1),
            "available_time": stamps + timedelta(hours=1), "open": walk, "high": walk * 1.001, "low": walk * 0.999, "close": walk * 1.0005,
            "volume": pl.Series(1e6 / walk), "quote_volume": 1e6, "count": pl.Series(np.full(n_hours, 10, dtype=np.int64)),
            "taker_buy_volume": pl.Series(5e5 / walk), "taker_buy_quote_volume": 5e5, "source": "monthly",
        }).with_columns(pl.col("open_time").dt.strftime("%Y-%m").alias("ym"))
        for part in spot.partition_by("ym", maintain_order=True):
            ym = part["ym"][0]
            _write(part.drop("ym"), root / "data_ext" / "binance" / "spot_klines_1h" / f"year={ym[:4]}" / f"month={ym[5:]}" / f"{vision}.parquet")
    # Batch 2：溢价 mock 直接给出上面那条溢价序列（aux_panel 的同名列因此逐行相同），其余三个源走通用的 mock
    delegate = b2.smoke_fetch(b2.SmokeWorld(root / "unused", root / "unused.parquet", set(), set()))
    index_of = {f"{name}USDT": k for k, name in enumerate(names)}
    index_of["LUNAUSDT"] = width - 1

    def fetch(parsed):
        if not parsed.path.startswith(f"/{b2.PREMIUM_PREFIX}/"):
            return delegate(parsed)
        parts = parsed.path.strip("/").split("/")
        vision, name = parts[5], parts[-1]
        checksum = name.endswith(".CHECKSUM")
        period = name[len(f"{vision}-1h-") : -len(".zip.CHECKSUM" if checksum else ".zip")]
        k = index_of[vision]
        hours = np.flatnonzero(present[k] & (year == int(period[:4])) & (month == int(period[5:])))
        stamps_ms = [int(stamps[int(h)].timestamp()) * 1000 for h in hours]  # Polars Series 不接受 numpy.int64 下标
        payload = _zip(f"{vision}-1h-{period}.csv", _premium_csv(stamps_ms, [float(premium[k, h]) for h in hours]))
        if checksum:
            return Response(200, f"{sha256_hex(payload)}  {vision}-1h-{period}.zip\n".encode(), {})
        return Response(200, payload, {})

    batch = root / "data_ext" / "batch2"
    state, settings = StateStore(b2.state_path(batch)), _settings()
    client = _client(fetch, workers=4)
    pairs = b2.dev_panel_pairs(root / "outputs" / "p13a_dev_panels" / "panel")
    summaries = {
        "premium": b2.ingest_premium(client, state, batch, b2.premium_units(pairs, b2.load_symbol_map(manifest / "symbols.parquet", {s for s, _ in pairs})), settings),
        "coinbase": b2.ingest_coinbase(client, state, batch, b2.coinbase_units(), settings),
        "defillama": b2.ingest_defillama(client, state, batch, [], settings),
        "deribit": b2.ingest_deribit(client, state, batch, b2.deribit_units(), settings),
    }
    assert [summaries[source]["status"] for source in b2.SOURCES] == [COMPLETE] * 4, {source: summaries[source]["errors"][:1] for source in b2.SOURCES}
    assert b2.write_ingest_summary(batch, summaries, proxy_used=False, smoke=True)["complete"] is True
    # 四条策略的入库汇总：d 日的收益与 d 日 00:00 as-of 的 DVOL 挂钩
    days = [ref.OOS_START + timedelta(days=k) for k in range((ref.OOS_END.date() - ref.OOS_START.date()).days + 1)]
    hour_of_day = [int((moment - b2.DEV_START) / HOUR) for moment in days]
    asof = np.array([_dvol_level(h - 1) if moment >= datetime(2021, 3, 24, tzinfo=UTC) else np.nan for moment, h in zip(days, hour_of_day, strict=True)])
    centred = (asof - np.nanmean(asof)) / np.nanstd(asof)
    snapshot = yaml.safe_dump({"config": {"data": {"end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"}, "folds": {"n_folds": 21, "oos_start": "2021-03-01", "oos_end": "2026-05-31 23:00:00"}}})
    for _, run_id in st.STRATEGIES:
        folder = root / st.AI_DIR / run_id
        folder.mkdir(parents=True)
        (folder / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8")
        units = {}
        for k, unit in enumerate(("g1", "g2", "g3")):
            noise = np.random.default_rng(100 + k).normal(0, 0.006, size=len(days))
            units[unit] = {"levels": {st.BASE_TAG: {"daily_dates": [moment.date().isoformat() for moment in days], "daily_returns": (0.004 * np.nan_to_num(centred) + noise).tolist()}}}
        summary = {"smoke": False, "cost": {"base_tag": st.BASE_TAG}, "seeds": list(units), "window": {"n_folds": 21, "oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00"}, "runs": units}
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return {"n_hours": n_hours}

@pytest.mark.slow
def test_end_to_end_audit_recovers_the_planted_signals(tmp_path):
    _audit_world(tmp_path)
    built = st.build_audit_report(tmp_path, tmp_path / "data_ext", gate_1="passed", gate_1_note="合成世界", log=lambda message: None)
    data, markdown = built["data"], built["markdown"]
    assert_tables_well_formed(markdown)
    for heading in ("## 0. 速览", "## 1. 覆盖率与质量", "## 2. 因果对齐证明", "## 3. 正交性体检", "## 4. 21 折开发窗截面 Rank IC", "## 5. Regime 分位统计", "## 6. 口径与声明", "## 7. 停止条件核对"):
        assert heading in markdown, heading
    assert "<!--" not in markdown and len(json.dumps(data, ensure_ascii=False)) < 2_000_000
    assert data["sealed"] is True and data["gate_1"] == "passed" and data["ingest"]["complete"] is True and data["window"]["n_folds"] == 21
    # 埋下的信号 1：d − 1 日 23:00 的溢价 → d 日的截面残差收益（对齐晚一天或早一天，这个信号都会消失）
    ic = data["rank_ic"]["by_feature"]["prem_close_1h"]
    assert ic["n_days"] > 1_800 and ic["mean"] > 0.3 and ic["t_newey_west"] > 10, ic
    assert all(era["mean"] > 0.2 and era["n_days"] > 300 for era in ic["eras"]) and ic["recent_10_fold_mean"] > 0.2
    assert data["rank_ic"]["by_feature"]["prem_mean_24h"]["mean"] > 0.05
    assert [entry["fold"] for entry in ic["per_fold"]] == list(range(21))
    # 埋下的信号 2：d 日 00:00 as-of 的 DVOL → 策略 d 日的收益
    features = {row["feature"]: row for row in data["regime"]["features"]}
    for code in ("G3F3-db06", "T2-db06", "T2", "C0-seq"):
        assert features["btc_dvol_level"]["spearman"][code] > 0.4, (code, features["btc_dvol_level"]["spearman"][code])
        terciles = features["btc_dvol_level"]["terciles"][code]["terciles"]
        assert terciles["high"]["mean_bps"] > terciles["low"]["mean_bps"] and terciles["low"]["n_days"] > 600
    # 正交性 / 交叉核对 / 因果证明 / 覆盖率
    assert [row["feature"] for row in data["orthogonality"]["rows"]] == list(au.ALL_FEATURES)
    rows = {row["feature"]: row for row in data["orthogonality"]["rows"]}
    assert all(row["most_correlated"] in ref.TABLE_FEATURES for row in rows.values() if row["max_abs_rho"] is not None)
    assert all(rows[name]["max_abs_rho"] is not None for name in [*au.COIN_FEATURES, "btc_dvol_level", "stable_mcap_chg_7d"])
    # 通用 mock 里 Coinbase 成交量恒定、BTC 与 ETH 的 DVOL 是同一条序列：这两列没有可算的相关
    assert rows["cb_btc_vol_share_24h"]["max_abs_rho"] is None and rows["eth_btc_dvol_spread"]["max_abs_rho"] is None
    cross = data["coverage"]["premium"]["panel_crosscheck"]
    assert cross["max_abs_diff"] == {"close": 0.0, "high": 0.0, "low": 0.0} and cross["spearman_close"] == pytest.approx(1.0)
    assert cross["n_premium_rows"] == cross["n_panel_rows_with_premium"] and cross["n_premium_rows_without_panel"] == 0
    assert all(entry["max_lead_hours"] <= 0 for entry in data["causal"]["global"].values() if isinstance(entry, dict))
    assert len(data["causal"]["boundary"]) == 4 * len(au.BOUNDARY_TIMES)
    assert all(row["lag_hours"] is None or row["lag_hours"] >= 0 for row in data["causal"]["boundary"])
    assert data["coverage"]["coinbase_BTC-USD"]["coverage"] == pytest.approx(1.0) and data["coverage"]["deribit_ETH"]["coverage"] == pytest.approx(1.0)
    assert data["coverage"]["defillama"]["coverage"] < 0.5 and data["coverage"]["defillama"]["max_gap_days"] == 0  # 通用 mock 从 2023-06-01 起、无缺口
    assert data["coverage"]["premium"]["landing"]["n_bad_value"] == 0  # 溢价可为负：合成溢价约四成为负，只计缺失 / 非有限
    sizes = data["window"]["pool_sizes"]  # USDC 是稳定币进不了池；LATE 在 2021-12-01 入池；LUNA_OLD 的缺线率偶尔超过 5% 的窗口门槛
    assert len(sizes) == 63 and all(size in (14, 15) for size in sizes[:9]) and all(size in (15, 16) for size in sizes[9:]) and sizes[9] == 16, sizes
    assert data["members_per_day"]["max"] <= 16
    keep = os.environ.get("POLARS_MAX_THREADS")
    from scripts.data_ext import audit_batch2

    if keep is None:
        os.environ.pop("POLARS_MAX_THREADS", None)
    else:
        os.environ["POLARS_MAX_THREADS"] = keep
    argv = ["--root", str(tmp_path / "data_ext"), "--repo-root", str(tmp_path), "--gate-1", "passed", "--gate-1-note", "合成世界"]
    assert audit_batch2.main([*argv, "--reports-dir", str(tmp_path / "reports")]) == 0
    landed = json.loads((tmp_path / "reports" / "batch2_audit.json").read_text(encoding="utf-8"))
    assert landed["rank_ic"]["by_feature"]["prem_close_1h"]["mean"] == pytest.approx(ic["mean"])
    assert_tables_well_formed((tmp_path / "reports" / "batch2_audit.md").read_text(encoding="utf-8"))
    target = tmp_path / "data_ext" / "batch2" / "defillama_stablecoins_1d" / "data.parquet"  # 落盘数据里混进封存线之后的一行 → 停止条件
    poisoned = pl.concat([pl.read_parquet(target), pl.read_parquet(target).tail(1).with_columns(pl.col("snap_date") + pl.duration(days=400))])  # 2026-05-31 + 400 天
    poisoned.write_parquet(target)
    assert audit_batch2.main([*argv, "--reports-dir", str(tmp_path / "reports2")]) == 2 and not (tmp_path / "reports2").exists()

