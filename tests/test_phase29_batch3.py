"""Phase 29 Track 1 · Batch 3 跨市场数据源：矩阵锁定、封存拒收、因果滞后、季度合约期限结构验算、弹性降级、带证据的发布与 AST 隔离
（docs/PHASE29_REGISTER.md 第 3.2 节、口径 K29-2 ~ K29-8）。全部离线：合成响应经 ``HttpClient(fetch=…)`` 注入，零外网请求。"""
from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM
from src.data_ext import batch3 as b3
from src.data_ext import batch3_features as b3f
from src.data_ext.batch2 import PUBLISH_FORMAT, PublicationInterrupted, SealBreach, StateStore, IngestSettings
from src.data_ext.batch3_audit import CausalBreach, load_cell_strategy, causal_summary
from src.data_ext.config import load_data_ext_config

ROOT = Path(__file__).resolve().parents[1]
MATRIX = yaml.safe_load((ROOT / "docs/phase29_matrix.yaml").read_text(encoding="utf-8"))["track1_batch3_external_data"]
HOUR_MS, DAY_MS = 3_600_000, 86_400_000


def _quiet(workers: int = 2) -> IngestSettings:
    return IngestSettings(workers=workers, min_free_gb=0.0, min_free_frac=0.0, log=lambda message: None, sleeper=lambda seconds: None)


def _cfg():
    return load_data_ext_config(ROOT / "configs/data_ext.yaml")


# --------------------------------------------------------------------------------------
# 矩阵锁定
# --------------------------------------------------------------------------------------
def test_specs_match_the_registered_matrix() -> None:
    fred, cm, funding, llama = (MATRIX["sources"][name] for name in ("fred_macro_1d", "binance_cm_quarterly_1h", "deribit_perp_funding_1h", "defillama_onchain_1d"))
    assert tuple(fred["series"]) == b3.FRED_SERIES == b3f.FRED_SERIES
    assert b3.SPECS["fred"].lag_days == fred["causal_lag_days"] == 2 and b3.SPECS["fred"].sensitivity_lag_days == fred["sensitivity_lag_days"] == 3
    assert b3.SPECS["fred"].start.date().isoformat() == fred["start"] and b3.SPECS["fred"].rate_per_sec == fred["rate_per_sec"]
    assert b3.SPECS["cm"].start.date().isoformat() == cm["start"] and b3.SPECS["cm"].end.strftime("%Y-%m-%d %H:%M:%S") == cm["end"]
    assert b3.SPECS["funding"].start.strftime("%Y-%m-%d %H:%M:%S") == funding["start"] and b3.SPECS["funding"].end.strftime("%Y-%m-%d %H:%M:%S") == funding["end"]
    assert b3.SPECS["defillama"].start.date().isoformat() == llama["start"] and b3.SPECS["defillama"].end.date().isoformat() == llama["end"]
    assert tuple(cm["dte_range_days"]) == b3.CM_DTE_RANGE == b3f.CM_DTE_RANGE and cm["basis_ann_clip"] == b3f.CM_BASIS_CLIP == 1.50
    assert cm["prefix"] == b3.CM_PREFIX and b3.CM_QUARTERLY.pattern == cm["symbol_regex"].replace("\\\\d", "\\d").replace("\\\\.", "\\.")
    assert tuple(funding["instruments"]) == b3.FUNDING_INSTRUMENTS and funding["page_hours"] == b3.FUNDING_PAGE_HOURS and b3.SPECS["funding"].rate_per_sec == funding["rate_per_sec"]
    assert {k: v for k, v in b3.LLAMA_ENDPOINTS.items()} == llama["endpoints"] and b3.SPECS["defillama"].lag_days == llama["causal_lag_days"] == 1
    assert b3.SPECS["defillama"].sensitivity_lag_days == llama["sensitivity_lag_days"] == 2 and b3.SPECS["defillama"].rate_per_sec == llama["rate_per_sec"]
    assert b3.SPECS["funding"].start == datetime(2020, 1, 1, tzinfo=UTC) and b3.SPECS["funding"].end == datetime(2026, 5, 31, 23, tzinfo=UTC)
    assert b3.SPECS["fred"].causal_lag == "2d" and b3.SPECS["cm"].causal_lag == "1h_closed_bar" and b3.SPECS["funding"].causal_lag == "exact_timestamp"


# --------------------------------------------------------------------------------------
# 封存拒收：响应里封存线之后的记录在内存里丢弃；落盘数据越线直接抛 SealBreach
# --------------------------------------------------------------------------------------
def test_fred_rows_on_or_after_the_seal_are_dropped_before_landing() -> None:
    lines = ["observation_date,VIXCLS", "2026-05-29,15.32", "2026-05-30,16.00", "2026-05-31,16.10", "2026-06-01,99.0", "2026-06-02,99.0"]
    truncated, dropped = b3.truncate_fred("\n".join(lines).encode(), "VIXCLS")
    assert dropped == 2 and b"2026-06" not in truncated
    frame = b3.parse_fred_csv(truncated, "VIXCLS")
    assert frame["obs_date"].max() == date(2026, 5, 31) and frame.height == 3
    assert frame["available_time"].max() == datetime(2026, 6, 2, tzinfo=UTC) and frame["available_time_sens"].max() == datetime(2026, 6, 3, tzinfo=UTC)
    with pytest.raises(SealBreach):
        b3.parse_fred_csv(("observation_date,VIXCLS\n2026-06-01,99.0\n").encode(), "VIXCLS")  # 越线的「已截断」输入也过不了解析器


def test_defillama_funding_and_cm_parsers_assert_the_seal() -> None:
    seal = int(DEV_SEALED_FROM.timestamp())
    kept, dropped = b3.truncate_defillama(json.dumps({"totalDataChart": [[seal - 86_400, 1.0], [seal, 2.0], [seal + 86_400, 3.0]], "total24h": 1e10}).encode(), "dex_vol")
    assert dropped == 2 and json.loads(kept) == {"totalDataChart": [[seal - 86_400, 1.0]]}
    kept, dropped = b3.truncate_funding(json.dumps({"result": [{"timestamp": seal * 1000 - HOUR_MS, "interest_1h": 1e-5, "interest_8h": 1e-4, "index_price": 1.0},
                                                             {"timestamp": seal * 1000, "interest_1h": 1e-5, "interest_8h": 1e-4, "index_price": 1.0}]}).encode(), "BTC-PERPETUAL")
    assert dropped == 1 and json.loads(kept)[0]["timestamp"] == seal * 1000 - HOUR_MS
    with pytest.raises(ValueError, match="observation_date"):
        b3.truncate_fred(b"DATE,X\n2026-05-01,1\n", "X")
    with pytest.raises(ValueError, match="continuation|成功"):
        b3.truncate_funding(json.dumps({"error": {"message": "x"}, "result": []}).encode(), "BTC-PERPETUAL")
    frame = b3.parse_cm_zip(b3._deterministic_zip("BTCUSD_250627-1h-2026-05.csv", b3._premium_csv("2026-05", 60000.0)), "BTCUSD_250627", "2026-05")
    assert frame.height == 744 and frame["available_time"].max() == datetime(2026, 6, 1, tzinfo=UTC) and frame["open_time"].max() < DEV_SEALED_FROM
    with pytest.raises(Exception, match="不属于该月"):  # noqa: B017 - ArchiveError 是 ValueError 的子类，防错档
        b3.parse_cm_zip(b3._deterministic_zip("BTCUSD_250627-1h-2026-05.csv", b3._premium_csv("2026-05", 60000.0)), "BTCUSD_250627", "2026-04")


# --------------------------------------------------------------------------------------
# 因果滞后：逐列 max(available_time − t) ≤ 0；截断不变性（去掉 T 之后的记录，T 之前的列逐位不变）
# --------------------------------------------------------------------------------------
def _synthetic_inputs(end: datetime) -> b3f.Batch3Inputs:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    days = pl.datetime_range(start.date(), end.date(), "1d", eager=True).cast(pl.Date)
    def stamped(lag_days: int) -> pl.Expr:
        return (pl.col("obs_date").cast(pl.Int64) * DAY_MS + lag_days * DAY_MS).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")

    fred = pl.concat([
        pl.DataFrame({"obs_date": days, "value": [100.0 * (1.0 + 0.01 * k) + 0.001 * i for i, k in enumerate(range(days.len()))]}).with_columns(
            pl.lit(name).alias("series"), stamped(2).alias("available_time"), stamped(3).alias("available_time_sens"),
        ) for i, name in enumerate(b3.FRED_SERIES)
    ])
    hours = pl.datetime_range(datetime(2020, 9, 1, tzinfo=UTC), end.replace(hour=23), "1h", eager=True).cast(pl.Datetime("ms", "UTC"))
    rows = []
    for contract, level, first in (("BTCUSD_200925", 110.0, datetime(2020, 9, 1, tzinfo=UTC)), ("BTCUSD_201225", 105.0, datetime(2020, 10, 1, tzinfo=UTC)),
                                   ("ETHUSD_200925", 33.0, datetime(2020, 9, 1, tzinfo=UTC)), ("ETHUSD_201225", 31.5, datetime(2020, 10, 1, tzinfo=UTC)),
                                   ("BTCUSD_PERP", 100.0, datetime(2020, 9, 1, tzinfo=UTC)), ("ETHUSD_PERP", 30.0, datetime(2020, 9, 1, tzinfo=UTC))):
        stamps = pl.Series([moment for moment in hours if moment >= first], dtype=pl.Datetime("ms", "UTC"))
        rows.append(pl.DataFrame({"contract": contract, "open_time": stamps, "close_time": stamps + timedelta(hours=1) - timedelta(milliseconds=1),
                                  "available_time": stamps + timedelta(hours=1), "open": level, "high": level, "low": level, "close": level, "volume": 1.0}))
    cm = pl.concat(rows).sort("open_time", "contract")
    fund_hours = pl.datetime_range(datetime(2020, 1, 1, tzinfo=UTC), end.replace(hour=23), "1h", eager=True).cast(pl.Datetime("ms", "UTC"))
    funding = pl.concat([pl.DataFrame({"instrument": name, "stamp": fund_hours, "available_time": fund_hours, "interest_1h": [1e-5 * ((k % 5) - 2) for k in range(fund_hours.len())],
                                       "interest_8h": 1e-4, "index_price": 100.0}) for name in b3.FUNDING_INSTRUMENTS])
    binance = pl.DataFrame({"symbol": "BTC/USDT:USDT", "timestamp": fund_hours, "funding_rate": [1e-4 if k % 8 == 0 else 0.0 for k in range(fund_hours.len())]}).with_columns(
        pl.col("funding_rate") * 0.5).with_columns(pl.col("funding_rate").alias("funding_rate"))
    binance = pl.concat([binance, binance.with_columns(pl.lit("ETH/USDT:USDT").alias("symbol"), pl.col("funding_rate") * 2.0)])
    llama = {name: pl.DataFrame({"snap_date": days, "value": [4e10 * (1.0 + 0.002 * k) + 1e9 * i for i, k in enumerate(range(days.len()))]}).with_columns(
        pl.lit(name).alias("name"),
        (pl.col("snap_date").cast(pl.Int64) * DAY_MS + DAY_MS).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").alias("available_time"),
        (pl.col("snap_date").cast(pl.Int64) * DAY_MS + 2 * DAY_MS).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").alias("available_time_sens"),
    ) for i, name in enumerate(b3.LLAMA_ENDPOINTS)}
    return b3f.Batch3Inputs(fred=fred, cm=cm, funding=funding, llama=llama, binance_funding=binance)


def test_every_column_only_uses_records_available_at_or_before_t() -> None:
    start, end = datetime(2020, 8, 1, tzinfo=UTC), datetime(2021, 3, 31, 23, tzinfo=UTC)
    frame, proof, meta = b3f.build_columns(_synthetic_inputs(end), start, end)
    t_ms = b3f.hour_axis(start, end)[0]
    assert frame.height == t_ms.size and list(frame.columns) == ["timestamp", *b3f.BATCH3_COLUMNS]
    for name, used in proof.items():
        gap = used - t_ms
        assert not (gap[np.isfinite(gap)] > 0).any(), name  # max(available_time − t) ≤ 0
    # FRED 的 T−2：10-09（周五）的观测在 10-11 00:00 UTC 才可用——10-10 23:00 仍是 10-08 的值（周末只前向沿用），10-11 00:00 换成新值；
    # T−3 对照列要等到 10-12 00:00 才换
    def row(moment: datetime) -> int:
        return int((moment - start).total_seconds()) // 3600

    assert frame["vix_level"][row(datetime(2020, 10, 10, 23, tzinfo=UTC))] == frame["vix_level"][row(datetime(2020, 10, 10, tzinfo=UTC))]  # 10-08 的观测
    assert frame["vix_level"][row(datetime(2020, 10, 10, tzinfo=UTC))] > frame["vix_level"][row(datetime(2020, 10, 9, 23, tzinfo=UTC))]  # 10-07 → 10-08
    assert frame["vix_level"][row(datetime(2020, 10, 11, tzinfo=UTC))] > frame["vix_level"][row(datetime(2020, 10, 10, 23, tzinfo=UTC))]
    # T−3 对照列比正式列晚一整天才看到同一条观测：T−3 在 10-11 00:00 的值 = T−2 在 10-10 00:00 的值（都是 10-08 的观测）
    assert frame["vix_level_lag3"][row(datetime(2020, 10, 11, tzinfo=UTC))] == frame["vix_level"][row(datetime(2020, 10, 10, tzinfo=UTC))]
    assert frame["vix_level_lag3"][row(datetime(2020, 10, 10, 23, tzinfo=UTC))] == frame["vix_level"][row(datetime(2020, 10, 9, 23, tzinfo=UTC))]
    assert meta["sources"] == {"fred": {"available": True, "avail_flag": "fred_avail"}, "cm": {"available": True, "avail_flag": "cm_avail"},
                               "funding": {"available": True, "avail_flag": "funding_avail"}, "defillama": {"available": True, "avail_flag": "defillama_avail"}}
    assert frame["fred_avail"].unique().to_list() == [1.0] and frame["defillama_avail"].unique().to_list() == [1.0]


def test_truncating_every_input_at_T_leaves_all_columns_before_T_untouched() -> None:
    """零未来泄漏 ``0.0``：把四个源里 available_time 晚于 T 的记录全部去掉，T 及之前每个小时的全部列逐位相同。"""
    start, end, cut = datetime(2020, 8, 1, tzinfo=UTC), datetime(2021, 3, 31, 23, tzinfo=UTC), datetime(2020, 12, 15, 17, tzinfo=UTC)
    inputs = _synthetic_inputs(end)
    full, _, _ = b3f.build_columns(inputs, start, end)
    after = cut
    truncated = b3f.Batch3Inputs(
        fred=inputs.fred.filter(pl.col("available_time") <= after), cm=inputs.cm.filter(pl.col("available_time") <= after),
        funding=inputs.funding.filter(pl.col("stamp") <= after), llama={name: part.filter(pl.col("available_time") <= after) for name, part in inputs.llama.items()},
        binance_funding=inputs.binance_funding.filter(pl.col("timestamp") + timedelta(hours=1) <= after),
    )
    part, _, _ = b3f.build_columns(truncated, start, end)
    keep = full["timestamp"] <= after
    left, right = full.filter(keep).drop("timestamp"), part.filter(keep).drop("timestamp")
    for name in left.columns:
        a, b = left[name].to_numpy(), right[name].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b), equal_nan=True) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]), name
    assert full.filter(~keep).height == part.filter(~keep).height > 0


# --------------------------------------------------------------------------------------
# 季度合约期限结构：DTE 筛选与年化基差的手算验算
# --------------------------------------------------------------------------------------
def test_term_structure_follows_the_registered_dte_filter_and_annualisation() -> None:
    t = datetime(2020, 11, 15, tzinfo=UTC)  # 决策时点：用 [t − 1h, t) 这根 K 线，收盘时刻 = t
    expiry = {"BTCUSD_201225": datetime(2020, 12, 25, 8, tzinfo=UTC), "BTCUSD_210326": datetime(2021, 3, 26, 8, tzinfo=UTC)}
    bar = t - timedelta(hours=1)
    rows = [("BTCUSD_201225", 110.0), ("BTCUSD_210326", 105.0), ("BTCUSD_PERP", 100.0)]
    cm = pl.DataFrame({"contract": [r[0] for r in rows], "open_time": [bar] * 3, "close_time": [t - timedelta(milliseconds=1)] * 3, "available_time": [t] * 3,
                       "open": [r[1] for r in rows], "high": [r[1] for r in rows], "low": [r[1] for r in rows], "close": [r[1] for r in rows], "volume": [1.0] * 3})
    out, proof = b3f.cm_features(cm, np.array([int(t.timestamp()) * 1000]), expiry)
    dte_front = (expiry["BTCUSD_201225"] - t).total_seconds() / 86400  # 39.333 天
    dte_next = (expiry["BTCUSD_210326"] - t).total_seconds() / 86400  # 130.333 天
    assert abs(out["btc_front_dte"][0] - dte_front) < 1e-9 and out["btc_n_valid_contracts"][0] == 2
    assert abs(out["btc_q_front_basis_ann"][0] - 0.10 * 365 / dte_front) < 1e-12
    assert abs(out["btc_q_next_basis_ann"][0] - 0.05 * 365 / dte_next) < 1e-12
    assert abs(out["btc_term_slope"][0] - (0.05 * 365 / dte_next - 0.10 * 365 / dte_front)) < 1e-12
    assert proof["btc_q_front_basis_ann"][0] == int(t.timestamp()) * 1000 and np.isnan(out["eth_q_front_basis_ann"][0])
    late = cm.head(1).with_columns(  # 同一份列序：DTE 只剩 4.46 天，不参与
        pl.lit("BTCUSD_201225").alias("contract"), pl.lit(datetime(2020, 12, 20, tzinfo=UTC)).alias("open_time"),
        pl.lit(datetime(2020, 12, 21, tzinfo=UTC) - timedelta(milliseconds=1)).alias("close_time"), pl.lit(datetime(2020, 12, 21, tzinfo=UTC)).alias("available_time"),
        pl.lit(99.0).alias("open"), pl.lit(99.0).alias("high"), pl.lit(99.0).alias("low"), pl.lit(99.0).alias("close"),
    )
    at = np.array([int(datetime(2020, 12, 21, tzinfo=UTC).timestamp()) * 1000])
    out2, _ = b3f.cm_features(pl.concat([cm, late]), at, expiry)  # DTE 4.46 天 < 14：不参与
    assert np.isnan(out2["btc_q_front_basis_ann"][0]) and out2["btc_n_valid_contracts"][0] == 0 and np.isnan(out2["btc_term_slope"][0])
    assert b3.cm_expiry("BTCUSD_201225") == datetime(2020, 12, 25, 8, tzinfo=UTC)
    with pytest.raises(ValueError, match="不是季度"):
        b3.cm_expiry("BTCUSD_PERP")


def test_funding_spreads_use_the_same_settlement_window_on_both_venues() -> None:
    t = datetime(2020, 2, 10, tzinfo=UTC)
    t_ms = np.array([int(t.timestamp()) * 1000])
    stamps = pl.datetime_range(datetime(2020, 2, 3, tzinfo=UTC), t, "1h", eager=True).cast(pl.Datetime("ms", "UTC"))
    der = pl.DataFrame({"instrument": "BTC-PERPETUAL", "stamp": stamps, "available_time": stamps, "interest_1h": [1e-5] * stamps.len(), "interest_8h": [1e-4] * stamps.len(), "index_price": [1.0] * stamps.len()})
    der = pl.concat([der, der.with_columns(pl.lit("ETH-PERPETUAL").alias("instrument"), pl.lit(2e-5).alias("interest_1h"))])
    bnc = pl.DataFrame({"timestamp": stamps, "funding_rate": [4e-5 if k % 8 == 0 else 0.0 for k in range(stamps.len())]})
    bnc = pl.concat([bnc.with_columns(pl.lit(symbol).alias("symbol")) for symbol in b3f.PERPS])
    out, proof = b3f.funding_features(der, bnc, t_ms)
    assert abs(out["deribit_binance_btc_fund_spread_24h"][0] - (24 * 1e-5 - 3 * 4e-5)) < 1e-15  # (t − 24h, t]：24 条 Deribit、3 次 Binance 结算
    assert abs(out["deribit_binance_btc_fund_spread_7d"][0] - (168 * 1e-5 - 21 * 4e-5)) < 1e-15 and abs(out["deribit_binance_eth_fund_spread_7d"][0] - (168 * 2e-5 - 21 * 4e-5)) < 1e-15
    assert proof["deribit_binance_btc_fund_spread_24h"][0] == t_ms[0]
    holes = der.filter(~((pl.col("stamp").dt.hour() % 3 == 0) & (pl.col("instrument") == "BTC-PERPETUAL")))  # 缺 1/3 的小时 → 低于 90% 记 NaN
    out2, _ = b3f.funding_features(holes, bnc, t_ms)
    assert np.isnan(out2["deribit_binance_btc_fund_spread_24h"][0]) and np.isnan(out2["deribit_binance_btc_fund_spread_7d"][0])


# --------------------------------------------------------------------------------------
# 弹性降级与只读闸门
# --------------------------------------------------------------------------------------
def test_unavailable_sources_degrade_to_nan_columns_and_are_listed(tmp_path: Path) -> None:
    inputs = _synthetic_inputs(datetime(2020, 10, 31, 23, tzinfo=UTC))
    frame, proof, meta = b3f.build_columns(b3f.Batch3Inputs(fred=None, cm=None, funding=None, llama=None, binance_funding=inputs.binance_funding), datetime(2020, 8, 1, tzinfo=UTC), datetime(2020, 9, 30, 23, tzinfo=UTC))
    for name in b3f.BATCH3_COLUMNS:
        finite = frame[name].is_finite()
        if name in b3f.AVAIL_FLAGS:
            assert frame[name].unique().to_list() == [0.0]
        else:
            assert not finite.any(), name
    assert [item["available"] for item in meta["sources"].values()] == [False, False, False, False]
    summary = b3.write_ingest_summary(tmp_path, {"fred": {"published": True, "researchable": True, "unavailable": False, "status": "已完整下载并验证"}}, proxy_used=False)
    assert summary["usable"] is False and summary["degraded"] == []  # 只登记了一个源：不算可用
    summary = b3.write_ingest_summary(tmp_path, {"cm": {"published": False, "researchable": False, "unavailable": True, "status": "免费渠道不可获得"},
                                                 "funding": {"published": True, "researchable": True, "unavailable": False, "status": "已完整下载并验证"},
                                                 "defillama": {"published": True, "researchable": True, "unavailable": False, "status": "已完整下载并验证"}}, proxy_used=False)
    assert summary["usable"] is True and summary["degraded"] == ["cm"] and summary["complete"] is False


def test_causal_summary_refuses_to_report_when_the_export_saw_a_future_record() -> None:
    good = {"causal": {"columns": {"a": {"max_available_minus_t_ms": 0}, "b": {"max_available_minus_t_ms": -3_600_000}}, "boundary_samples": {"a": {"passed": True, "n_checked": 3}},
                           "asof_recheck": {"a": {"identical": True, "max_abs_diff": 0.0}}}}
    assert causal_summary(good)["max_available_minus_t_ms"] == 0 and causal_summary(good)["n_columns_with_proof"] == 2
    bad = json.loads(json.dumps(good)); bad["causal"]["columns"]["b"]["max_available_minus_t_ms"] = 1
    with pytest.raises(CausalBreach, match="a"):
        causal_summary(bad)
    bad = json.loads(json.dumps(good)); bad["causal"]["boundary_samples"]["a"]["passed"] = False
    with pytest.raises(CausalBreach, match="边界"):
        causal_summary(bad)
    bad = json.loads(json.dumps(good)); bad["causal"]["asof_recheck"]["a"]["identical"] = False
    with pytest.raises(CausalBreach, match="join_asof"):
        causal_summary(bad)


def test_cell_strategy_loader_gates_on_the_registered_window(tmp_path: Path) -> None:
    days = [str(date(2021, 3, 1) + timedelta(days=k)) for k in range(40)]
    block = {"levels": {"0.0800%": {"daily_dates": days, "daily_returns": [0.001] * 40}}}
    folder = tmp_path / "cell"; folder.mkdir()
    (folder / "config_snapshot.yaml").write_text("run: x\n", encoding="utf-8")
    summary = {"window": {"start": "2021-03-01", "end": "2026-05-31", "n_days": 1918, "n_folds": 21}, "cost": {"base_tag": "0.0800%"}, "groups": {"g1": block}}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    assert load_cell_strategy(folder)["units"] == ["g1"]
    summary["window"]["n_folds"] = 12; (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="21 折"):
        load_cell_strategy(folder)
    summary["window"]["n_folds"] = 21; summary["smoke"] = True; (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="smoke=True"):
        load_cell_strategy(folder)


# --------------------------------------------------------------------------------------
# 带证据的发布：冒烟世界全链路 + 读回闸门 + 覆盖缩减拒发布 + 只读核对
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_smoke_world_publishes_with_evidence_and_refuses_to_shrink(tmp_path: Path) -> None:
    cfg = _cfg()
    b3.run_smoke(cfg, tmp_path / "smoke")
    root = tmp_path / "smoke" / b3.BATCH3_DIR
    dataset = b3.DATASET_OF["cm"]
    checks = {source: b3.check_publication(root, b3.DATASET_OF[source]) for source in b3.SOURCES}
    assert {source: check.exit_code for source, check in checks.items()} == {source: 0 for source in b3.SOURCES} and checks["cm"].basis == "journal"
    journal = json.loads((root / "_publish" / f"{dataset}.json").read_text(encoding="utf-8"))
    assert journal["format"] == PUBLISH_FORMAT and journal["state"] == "committed" and set(journal["new_evidence"]) == {"BTCUSD_241227.parquet", "BTCUSD_PERP.parquet", "ETHUSD_241227.parquet"}
    assert journal["new_evidence"]["BTCUSD_PERP.parquet"]["n_keys"] == 744 and journal["new_evidence"]["BTCUSD_PERP.parquet"]["sha256"]  # 2024-06 的归档 .CHECKSUM 不符 → failed、如实缺席
    # 读回闸门：正式目录被外部改写（大小变了）→ 拒绝，且不修复、不删除
    target = root / dataset / "BTCUSD_PERP.parquet"
    original = target.read_bytes()
    target.write_bytes(original + bytes([0]))
    with pytest.raises(PublicationInterrupted, match="modified|不一致"):
        b3.load_batch3(root, dataset)
    assert b3.publication_state(root, b3.LANDING[dataset])["status"] == "modified" and target.read_bytes() == original + bytes([0])
    assert b3.check_publication(root, dataset).exit_code == 3
    # 同大小、不同内容的改写：读回闸门只看文件集合与大小（便宜闸门），内容级核验在 --check-publication 里认出来
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 0x01]))
    assert b3.publication_state(root, b3.LANDING[dataset])["readable"] and b3.check_publication(root, dataset).exit_code == 3
    assert "内容不同" in b3.check_publication(root, dataset).detail
    target.write_bytes(original)
    assert b3.check_publication(root, dataset).exit_code == 0
    # 覆盖缩减：只重建一个月的归档 → 拒发布、上一版原样保留、重建结果留在 refused-*
    state = StateStore(b3.state_path(root))
    units = [unit for unit in b3.cm_units(contracts=["BTCUSD_241227", "ETHUSD_241227"], months={"BTCUSD_241227": ["2024-05"], "ETHUSD_241227": ["2024-05"]})]
    shrunk = b3.ingest_source("cm", b3.smoke_client(b3.SmokeWorld(missing=set(), bad_checksum=set()), cfg), state, root, units, _quiet())
    assert shrunk["publication"]["kept_previous"] and shrunk["publication"]["reason"] == "coverage_shrink" and not shrunk["published"]
    assert shrunk["researchable"] and shrunk["version"] == "previous"
    refused_dir = [path for path in (root / "_staging" / dataset).glob("refused-*") if path.is_dir()]
    assert len(refused_dir) == 1 and refused_dir[0].with_suffix(".json").exists()  # 重建结果连同说明一起留在暂存区
    assert json.loads(refused_dir[0].with_suffix(".json").read_text(encoding="utf-8"))["reason"] == "coverage_shrink"
    # 只读核对原始文件：健康（状态为 ok 的单元原始文件完好；cm 的单元路径由状态库的键逆推，必须与计划一致）
    assert b3.LANDING[dataset].unit_of_key("BTCUSD_PERP/2024-05").raw_rel == b3.cm_unit("BTCUSD_PERP", "2024-05").raw_rel
    from dataclasses import replace
    checks, code = b3.check_raw_cli(replace(cfg, root=tmp_path / "smoke"), ["cm"], out=lambda line: None)
    assert code == 3 and checks[0].dataset == dataset and not checks[0].problems  # 原始文件完好，但计划里还有 failed 未解的单元（.CHECKSUM 不符）→ 缺证、不报健康
    assert any("失败未解" in line for line in checks[0].evidence)
    state.close()


@pytest.mark.slow
def test_cli_smoke_test_runs_the_whole_chain_offline(tmp_path: Path) -> None:
    import subprocess, sys
    out = tmp_path / "cli_smoke"
    assert not out.exists()  # 冒烟只写仓库的 outputs/_p29_smoke/，不写这里
    code = subprocess.run([sys.executable, str(ROOT / "scripts/data_ext/ingest_batch3.py"), "--config", str(ROOT / "configs/data_ext.yaml"), "--smoke-test"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert code.returncode == 0, code.stderr[-800:]
    assert "[smoke] 通过" in code.stdout


# --------------------------------------------------------------------------------------
# AST 隔离：data_ext 不反向依赖上层；下层模块不出现 src.joint / src.data_ext 字面量
# --------------------------------------------------------------------------------------
def test_batch3_modules_stay_inside_the_data_layer() -> None:
    for name in ("batch3.py", "batch3_features.py", "batch3_audit.py"):
        tree = ast.parse((ROOT / "src/data_ext" / name).read_text(encoding="utf-8"))
        imported = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not any(item.startswith(("src.joint", "src.indep_ai", "src.portfolio", "..joint", "..indep_ai", "..portfolio")) for item in imported), name
    adapter = (ROOT / "src/joint/data_ext_adapter.py").read_text(encoding="utf-8")
    assert "batch3_features as b3f" in adapter and "batch3 as b3" in adapter
    for folder in ("src/indep_ai", "src/portfolio", "src/carry", "src/stat_arb", "src/macro_timing"):
        for path in (ROOT / folder).glob("*.py"):
            assert "src.joint" not in path.read_text(encoding="utf-8") and "src.data_ext" not in path.read_text(encoding="utf-8"), path.as_posix()
