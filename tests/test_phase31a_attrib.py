"""阶段 31A Track 1 专项测试：16 探针篡改未来行情零变化、账本拆解加总恒等、封存断言、28 维特征与币池口径对照、报告 GFM 表。

全部合成数据测试不读真实面板；落盘报告校验读取 ``reports/alpha_lab/phase31a_scout``（已入库报告）。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.alpha_lab import attribution as at
from src.alpha_lab import residuals as rs

ROOT = Path(__file__).resolve().parents[1]
SCOUT = ROOT / "reports" / "alpha_lab" / "phase31a_scout"
UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)


def _synthetic_dense(days: int = 12, n_symbols: int = 6, seed: int = 7) -> at.DenseData:
    """合成稠密面板：``n_symbols`` 个币（含 BTC / ETH）、``days`` 天 1H 随机游走 + 资金费 + 成交额。"""
    rng = np.random.default_rng(seed)
    hours = days * 24
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", *[f"C{i}/USDT:USDT" for i in range(n_symbols - 2)]]
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_symbols, hours)), axis=1))
    open_ = close * np.exp(rng.normal(0, 0.002, (n_symbols, hours)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, (n_symbols, hours))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, (n_symbols, hours))))
    qv = np.exp(rng.normal(15, 0.5, (n_symbols, hours)))
    tb = qv * rng.uniform(0.3, 0.7, (n_symbols, hours))
    fund = np.zeros((n_symbols, hours))
    for k in range(hours):
        if (T0 + dt.timedelta(hours=k)).hour in (0, 8, 16):
            fund[:, k] = rng.normal(0, 0.0005, n_symbols)
    valid = np.ones((n_symbols, hours), dtype=bool)
    return at.DenseData(
        symbols=tuple(symbols), start=T0, open=open_, high=high, low=low, close=close, quote_volume=qv,
        taker_buy_quote_volume=tb, funding_rate=fund, valid=valid,
    )


def _synthetic_aux(dense: at.DenseData, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    S, T = dense.n_symbols, dense.n_hours
    return {
        "premium_close": rng.normal(0, 0.001, (S, T)),
        "m5_oi_close": 1e6 * np.exp(np.cumsum(rng.normal(0, 0.002, (S, T)), axis=1)),
        "m5_top_ls_pos_close": 1.5 + 0.2 * np.sin(np.arange(T) / 30.0)[None, :] + rng.normal(0, 0.01, (S, T)),
    }


# ======================================================================================
# 1. 16 探针：篡改 ≥ t 的未来行情零变化
# ======================================================================================
def test_sixteen_probes_are_unchanged_when_future_rows_are_tampered():
    dense = _synthetic_dense(days=14, n_symbols=6)
    aux = _synthetic_aux(dense)
    rng = np.random.default_rng(3)
    t_hour = 10 * 24  # 第 10 天 00:00
    hour_idx = np.array([t_hour, t_hour, t_hour, t_hour, t_hour, t_hour], dtype=np.int64)
    sym_idx = np.arange(dense.n_symbols, dtype=np.int64)
    market = {"btc_dvol_chg_24h": rng.normal(0, 0.05, dense.n_hours)}
    base = rs.build_probes(dense, aux, sym_idx, hour_idx, market)
    assert set(base) == set(rs.PROBE_ORDER) and len(base) == 16
    assert all(np.isfinite(v).any() for v in base.values())

    # 篡改 timestamp >= t（小时下标 >= t_hour）的全部行情：价格、成交额、资金费、aux 与市场级列全部随机化
    d2 = at.DenseData(
        symbols=dense.symbols, start=dense.start, open=dense.open.copy(), high=dense.high.copy(), low=dense.low.copy(),
        close=dense.close.copy(), quote_volume=dense.quote_volume.copy(), taker_buy_quote_volume=dense.taker_buy_quote_volume.copy(),
        funding_rate=dense.funding_rate.copy(), valid=dense.valid.copy(),
    )
    for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate"):
        arr = getattr(d2, name)
        arr[:, t_hour:] *= rng.uniform(0.1, 10.0, (arr.shape[0], 1))
    aux2 = {k: v.copy() for k, v in aux.items()}
    for k in aux2:
        aux2[k][:, t_hour:] = rng.normal(0, 10, aux2[k][:, t_hour:].shape)
    market2 = {"btc_dvol_chg_24h": market["btc_dvol_chg_24h"].copy()}
    market2["btc_dvol_chg_24h"][t_hour:] = rng.normal(0, 99, dense.n_hours - t_hour)
    tampered = rs.build_probes(d2, aux2, sym_idx, hour_idx, market2)
    for name in rs.PROBE_ORDER:
        assert np.array_equal(np.isnan(base[name]), np.isnan(tampered[name])), name
        assert np.array_equal(base[name][~np.isnan(base[name])], tampered[name][~np.isnan(tampered[name])]), f"{name} 被未来行情篡改改变了"


@pytest.mark.parametrize("name", ["oi_chg_24h", "oi_chg_168h", "ls_top_pos_chg_24h"])
def test_aux_probes_only_read_closed_slots(name: str):
    """aux 面板探针只读 t−1 及更早已闭合槽位：改动 t 那一行的 aux 不影响结果。"""
    dense = _synthetic_dense(days=12, n_symbols=5)
    aux = _synthetic_aux(dense)
    hour_idx = np.full(dense.n_symbols, 8 * 24, dtype=np.int64)
    sym_idx = np.arange(dense.n_symbols, dtype=np.int64)
    market = {"btc_dvol_chg_24h": np.zeros(dense.n_hours)}
    base = rs.build_probes(dense, aux, sym_idx, hour_idx, market)[name]
    aux2 = {k: v.copy() for k, v in aux.items()}
    for k in aux2:
        aux2[k][:, 8 * 24] = 12345.0  # 决策时点 t 那一行（尚未闭合）被改
    tampered = rs.build_probes(dense, aux2, sym_idx, hour_idx, market)[name]
    assert np.array_equal(np.isnan(base), np.isnan(tampered))
    assert np.array_equal(base[~np.isnan(base)], tampered[~np.isnan(tampered)])


# ======================================================================================
# 2. 账本重建与解剖 A 加总恒等
# ======================================================================================
def _toy_fills(dense: at.DenseData) -> pl.DataFrame:
    """构造少量开 / 平 / 反手成交（价格取该小时的开盘价；时间字符串格式与入库 fills CSV 相同）。"""
    def stamp(h: int) -> str:
        t = dense.start + dt.timedelta(hours=h)
        return t.strftime("%Y-%m-%dT%H:%M:%S.000+0000")

    i0, i1 = dense.index_of("C0/USDT:USDT"), dense.index_of("C1/USDT:USDT")
    p0_0, p1_0 = float(dense.open[i0, 0]), float(dense.open[i1, 0])
    p0_24, p1_30, p0_40 = float(dense.open[i0, 24]), float(dense.open[i1, 30]), float(dense.open[i0, 40])

    def notional(sym: str, price: float, w: float) -> tuple[float, float, float]:
        q = w / price
        return q, q * price, abs(q * price) * 0.0008

    rows = [
        (stamp(0), "C0/USDT:USDT", "open", p0_0, *notional("", p0_0, 0.10), 0.0008, 0.1, "open"),
        (stamp(0), "C1/USDT:USDT", "open", p1_0, *notional("", p1_0, -0.10), 0.0008, -0.1, "open"),
        (stamp(24), "C0/USDT:USDT", "exit", p0_24, *notional("", p0_24, -0.10), 0.0008, 0.0, "open"),
        (stamp(30), "C1/USDT:USDT", "reverse", p1_30, *notional("", p1_30, 0.20), 0.0008, 0.2, "open"),
        (stamp(40), "C0/USDT:USDT", "open", p0_40, *notional("", p0_40, -0.10), 0.0008, -0.1, "open"),
    ]
    frame = pl.DataFrame(rows, schema={
        "time": pl.String, "symbol": pl.String, "kind": pl.String, "price": pl.Float64, "qty_delta": pl.Float64,
        "notional": pl.Float64, "fee": pl.Float64, "fee_rate": pl.Float64, "weight": pl.Float64, "priced_by": pl.String,
    }, orient="row")
    frame = frame.with_columns((pl.col("qty_delta") * pl.col("price")).abs().alias("notional_check"))
    return frame.with_columns(pl.Series("hour_idx", [0, 0, 24, 30, 40])).drop("notional_check")


def _toy_pools(dense: at.DenseData) -> at.MonthlyPools:
    syms = list(dense.symbols)
    return at.MonthlyPools(
        pools={dt.datetime(2024, 1, 1, tzinfo=UTC): syms},
        ranks={dt.datetime(2024, 1, 1, tzinfo=UTC): {s: k + 1 for k, s in enumerate(syms)}},
        frame=pl.DataFrame(),
    )


def test_ledger_decomposition_sums_strictly_to_total_net_pnl():
    dense = _synthetic_dense(days=4, n_symbols=5)
    fills = _toy_fills(dense)
    pools = _toy_pools(dense)
    rec = at.reconstruct(dense, fills, "BL_28_R1", "g1", dense.start, dense.start + dt.timedelta(hours=dense.n_hours - 1), pools)
    net = rec.identity["net"]
    assert rec.identity["identity_error"] < 1e-13
    assert rec.identity["side_sum_error"] < 1e-12
    # 多空腿加总 = 总净损益
    side_sum = rec.side["long"]["net_pnl"] + rec.side["short"]["net_pnl"]
    assert side_sum == pytest.approx(net, abs=1e-12)
    # 生命周期四段加总 = 总净损益
    assert sum(b["pnl"] for b in rec.horizon["buckets"]) == pytest.approx(net, abs=1e-12)
    # 层级（Tier 1-3 + 非池）加总 = 总净损益
    tier_sum = sum(t["total_net"] for t in rec.tier["tiers"]) + rec.tier["off_pool"]["total_net"]
    assert tier_sum == pytest.approx(net, abs=1e-12)
    # 每层多空拆分加总 = 该层总净利
    for t in [*rec.tier["tiers"], rec.tier["off_pool"]]:
        assert t["long_net"] + t["short_net"] == pytest.approx(t["total_net"], abs=1e-12)
    # 共享利润份额：多空 share 之和 = 1
    assert rec.side["long"]["share"] + rec.side["short"]["share"] == pytest.approx(1.0, abs=1e-12)


def test_reconstruct_weights_at_utc_midnight_sum_to_mark_to_market_weights():
    dense = _synthetic_dense(days=3, n_symbols=5)
    fills = _toy_fills(dense)
    pools = _toy_pools(dense)
    rec = at.reconstruct(dense, fills, "BL_28_R1", "g1", dense.start, dense.start + dt.timedelta(hours=dense.n_hours - 1), pools)
    assert len(rec.daily_dates) == 3 and rec.daily_dates[0] == "2024-01-01"
    # 首日 00:00 的权重行：C0 多 0.10 份 × close / equity
    w0 = rec.weights_by_day()["2024-01-01"]
    assert w0.get("C0/USDT:USDT", 0.0) > 0 and w0.get("C1/USDT:USDT", 0.0) < 0


def test_state_attribution_partitions_days():
    dense = _synthetic_dense(days=30, n_symbols=5)
    pools = _toy_pools(dense)
    fills = _toy_fills(dense)
    rec = at.reconstruct(dense, fills, "BL_28_R1", "g1", dense.start, dense.start + dt.timedelta(hours=dense.n_hours - 1), pools)
    states = at.market_states(dense, pools, dense.start, dense.start + dt.timedelta(hours=dense.n_hours - 1))
    block = at.state_attribution(rec, states)
    five = ("big_up", "mild_up", "flat", "mild_down", "crash")
    assert sum(block[k]["n_days"] for k in five) == len(states)  # 五个互斥状态；V 型日重叠单列
    assert block["v_reversal"]["n_days"] <= len(states)


# ======================================================================================
# 3. 封存断言
# ======================================================================================
def test_assert_dev_sealed_rejects_rows_at_or_after_2026_06_01():
    ok = pl.DataFrame({"timestamp": [dt.datetime(2026, 5, 31, 23, tzinfo=UTC)]})
    at.assert_dev_sealed(ok, "ok")
    bad = pl.DataFrame({"timestamp": [dt.datetime(2026, 6, 1, 0, tzinfo=UTC)]})
    with pytest.raises(ValueError, match="封存"):
        at.assert_dev_sealed(bad, "bad")


def test_assert_dev_sealed_accepts_empty_frame():
    at.assert_dev_sealed(pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Datetime("ms", "UTC"))}), "empty")


def test_read_predictions_rejects_sealed_source(tmp_path: Path):
    """若预测文件读到封存起点之后的行，read_predictions 必须拒绝。"""
    path = tmp_path / "p23_blend_base_v2_r1"
    path.mkdir()
    frame = pl.DataFrame({
        "timestamp": [dt.datetime(2026, 5, 31, 0, tzinfo=UTC), dt.datetime(2026, 6, 2, 0, tzinfo=UTC)],
        "symbol": ["BTC/USDT:USDT", "BTC/USDT:USDT"], "fold": [20, 20], "y_true": [0.01, 0.02], "y_hat": [0.001, 0.002],
        "sigma_day": [0.05, 0.05],
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    frame.write_parquet(path / "predictions_g1.parquet")
    with pytest.raises(ValueError, match="封存"):
        at.read_predictions(tmp_path, "BL_28_R1", "g1")


# ======================================================================================
# 4. 28 维特征与币池口径对照（锁定实现 src.indep_ai，测试文件允许 import）
# ======================================================================================
def test_table_features_match_the_locked_window_features_exactly():
    pytest.importorskip("polars")
    from src.indep_ai import dataset as ai_ds
    from src.indep_ai import universe as ai_un

    rng = np.random.default_rng(5)
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", "AAA/USDT:USDT", "BBB/USDT:USDT"]
    hours = 240
    rows = []
    for s in symbols:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, hours)))
        for h in range(hours):
            op = close[h] * (1 + rng.normal(0, 0.001))
            hi = max(op, close[h]) * 1.002
            lo = min(op, close[h]) * 0.998
            qv = float(np.exp(rng.normal(15, 0.4)))
            tb = qv * rng.uniform(0.3, 0.7)
            fr = rng.normal(0, 0.0004) if h % 8 == 0 else 0.0
            rows.append((T0 + dt.timedelta(hours=h), s, op, hi, lo, close[h], qv, tb, fr))
    from src.indep_ai.universe import DENSE_COLUMNS
    schema = {name: (pl.Datetime("ms", "UTC") if name == "timestamp" else pl.String if name == "symbol" else pl.Float64) for name in DENSE_COLUMNS}
    frame = pl.DataFrame(rows, schema=schema, orient="row").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    dense = at.build_dense(frame, T0, T0 + dt.timedelta(hours=hours - 1))
    d2 = ai_un.build_dense(frame.select(["timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate"]), T0, T0 + dt.timedelta(hours=hours - 1))
    hour_idx = np.array([192, 192, 192, 192, 216, 216, 216, 216], dtype=np.int64)
    sym_idx = np.array([0, 1, 2, 3] * 2, dtype=np.int64)
    tab, sig = at.table_features(dense, sym_idx, hour_idx)
    seq, tab2, sig2 = ai_ds.window_features(d2, sym_idx, hour_idx, ai_ds.WindowParams())
    assert np.array_equal(np.isnan(tab), np.isnan(tab2))
    assert np.nanmax(np.abs(tab - tab2)) == 0.0
    assert np.nanmax(np.abs(sig - sig2)) == 0.0


def test_monthly_pools_match_the_locked_monthly_pools():
    from src.indep_ai import universe as ai_un

    rng = np.random.default_rng(9)
    n_symbols = 8
    symbols = [f"C{i}/USDT:USDT" for i in range(n_symbols)]
    # 窗口拉长到 200 天，让 2024-07-01 的累计 bar 超过 min_list_bars（4320）
    hours2 = 200 * 24
    close2 = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_symbols, hours2)), axis=1))
    qv2 = np.exp(rng.normal(17, 1.0, (n_symbols, hours2)))
    open2 = close2 * 1.001
    hour_grid = np.tile(np.array([T0 + dt.timedelta(hours=h) for h in range(hours2)]), n_symbols)  # 行按合约主序（与 reshape(-1) 一致）
    stamps = pl.Series(list(hour_grid)).cast(pl.Datetime("ms", "UTC"))
    frame2 = pl.DataFrame({
        "timestamp": stamps,
        "symbol": pl.Series(np.repeat(symbols, hours2)),
        "open": open2.reshape(-1), "high": np.maximum(open2, close2).reshape(-1) * 1.01, "low": np.minimum(open2, close2).reshape(-1) * 0.99,
        "close": close2.reshape(-1), "quote_volume": qv2.reshape(-1),
        "taker_buy_quote_volume": (qv2 * 0.5).reshape(-1), "funding_rate": np.zeros(n_symbols * hours2),
    })
    end = T0 + dt.timedelta(hours=hours2 - 1)
    dense = at.build_dense(frame2, T0, end)
    d2 = ai_un.build_dense(frame2, T0, end)
    first, last = dt.datetime(2024, 7, 1, tzinfo=UTC), dt.datetime(2024, 7, 1, tzinfo=UTC)
    mine = at.build_monthly_pools(dense, first, last)
    theirs = ai_un.monthly_pools(d2, first, last, ai_un.UniverseParams())
    assert mine.pools == theirs.pools and theirs.pools[first]  # 非空池才算对照有意义
    # 名次表与 frame 的 pool_rank 逐项一致
    their_ranks = {}
    for stamp, part in theirs.frame.filter(pl.col("pool_rank").is_not_null()).group_by("month_start", maintain_order=True):
        their_ranks[stamp[0]] = dict(zip(part["symbol"].to_list(), part["pool_rank"].to_list(), strict=True))
    assert {k: v for k, v in mine.ranks.items() if v} == their_ranks


# ======================================================================================
# 5. 标准化残差定义
# ======================================================================================
def test_standardized_residual_definition_and_cold_start():
    # 两个折、每折一个截面日（2 天 × 4 币）
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y_hat = np.array([0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1])
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    blocks = [(0, 4), (4, 8)]
    e_z, y_res, rho = rs.standardized_residuals(y_true, y_hat, folds, blocks)
    assert rho[0] == rs.RESIDUAL_RHO_COLD  # 第 0 折冷启动 0.10
    # 第 1 折：rho_hist = 第 0 折那一天的截面 Spearman（预测完全单调 → 1.0）
    assert rho[1] == pytest.approx(1.0)
    # e^(z) = z(y_res) − rho·z(y_hat)，两天分别逐日截面标准化
    for a, b in blocks:
        yr = y_res[a:b]
        z1 = (yr - yr.mean()) / yr.std(ddof=0)
        yh = y_hat[a:b]
        z2 = (yh - yh.mean()) / yh.std(ddof=0)
        expect = z1 - rho[a // 4] * z2
        assert np.allclose(e_z[a:b], expect, atol=1e-12)


# ======================================================================================
# 6. 落盘报告：GFM 表 + 关键字段
# ======================================================================================
@pytest.mark.parametrize("name", ["attrib.md", "residuals.md"])
def test_landed_markdown_passes_gfm_table_audit(name: str):
    from tests.test_phase5_carry import assert_gfm_tables

    path = SCOUT / name
    if not path.exists():
        pytest.skip(f"{name} 尚未落盘")
    text = path.read_text(encoding="utf-8")
    assert_gfm_tables(text)
    assert "2026-05-31" in text


def test_landed_attrib_json_has_all_four_tables_and_identity():
    path = SCOUT / "attrib.json"
    if not path.exists():
        pytest.skip("attrib.json 尚未落盘")
    data = json.loads(path.read_text(encoding="utf-8"))
    aa = data["anatomy_a"]
    assert set(aa["runs"]) == {"BL_28_R1", "REGIME_D", "MH_7030"}
    for rk in aa["runs"]:
        for g in ("g1", "g2", "g3"):
            ident = aa["identity"][rk][g]
            assert ident["equity_recon_vs_ledger_max_abs"] is not None and ident["equity_recon_vs_ledger_max_abs"] < 1e-9
            assert ident["identity_error"] < 1e-12
            assert ident["side_sum_error"] < 1e-12
        block = aa["runs"][rk]
        assert len(block["side"]) == 2 and len(block["horizon"]["buckets"]) == 4 and len(block["tier"]["tiers"]) == 3
        assert len(block["market_states"]) == 6
    ab = data["anatomy_b"]["targets"]
    assert set(ab) == {"LGBM_28", "MLP_28", "BL_28_R1", "MH_7030"}
    for t in ab:
        assert set(ab[t]["family_spearman_with_yhat"]) == set(at.BEHAVIOR_GROUP_ORDER)
        assert set(ab[t]["delta_r2"]["full"]["drop_one"]) == set(at.BEHAVIOR_GROUP_ORDER)
        dec = ab[t]["pnl_decomposition"]
        assert dec["decomp_sum"] == pytest.approx(dec["actual_pnl"], abs=1e-12)
        assert set(dec["families"]) == set(at.BEHAVIOR_GROUP_ORDER)


def test_landed_residuals_json_has_sixteen_probes_and_matrix():
    path = SCOUT / "residuals.json"
    if not path.exists():
        pytest.skip("residuals.json 尚未落盘")
    data = json.loads(path.read_text(encoding="utf-8"))
    for target in ("BL_28_R1", "MH_7030"):
        assert set(data["targets"][target]["probe"]) == set(rs.PROBE_ORDER)
        for name in rs.PROBE_ORDER:
            p = data["targets"][target]["probe"][name]
            assert {"coverage", "raw_ic", "residual_ic", "corr_with_yhat", "worst_days"} <= set(p)
            assert p["worst_days"]["BL_28_R1"]["n_days"] <= 192 and p["worst_days"]["REGIME_D"]["n_days"] <= 192
    assert [g["group"] for g in data["decision_matrix"]] and {g["group"] for g in data["decision_matrix"]} == set(rs.PROBE_GROUPS)
    assert data["worst_days"]["n"]["BL_28_R1"] == 192 and data["worst_days"]["n"]["REGIME_D"] == 192
