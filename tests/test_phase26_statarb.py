"""阶段二十六 Track 3：无监督统计套利子包 ``src/stat_arb/``（docs/PHASE26_TASK_SPEC.md 第 3 节、docs/PHASE26_REGISTER.md 口径 K26-9 ~ K26-11）。

覆盖：架构隔离（AST）、月度币池与 ``P13`` 移植逐位一致、信号零未来泄漏（恰为 0.0）、零截距特质偏离与 OU 半衰期的解析验算、
状态机与资金费过滤、净敞口上限与 Regime 乘数、合成世界上的账务恒等式（<= 1e-12）/ 触价 Maker / 最长持有、五份配置与矩阵逐键一致、冒烟落盘。
"""
from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.basis_ls import universe as bu
from src.config import load_config
from src.stat_arb import backtester as bt
from src.stat_arb import pipeline as sp
from src.stat_arb import signals as sg
from src.stat_arb import universe as su
from tests.test_phase4_meta_ai import SHARED, imported_modules, src_roots

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "src" / "stat_arb"
MODULES = {"__init__.py", "backtester.py", "pipeline.py", "report.py", "signals.py", "universe.py"}
ALLOWED = (SHARED - {"src.data"}) | {"src.stat_arb"}  # 统计套利比其余分支更严：不读 data 层（面板只用 polars 读），只有包内互相导入
BANNED = ("src.joint", "src/joint", "reports/joint", "src.data_ext", "src.indep_ai", "src/portfolio", "src.portfolio", "reports/portfolio", "outputs/")
RUNS = ("p26_statarb_pca1_24h", "p26_statarb_pca3_24h", "p26_statarb_pca3_8h", "p26_statarb_ou_pca3_24h", "p26_statarb_vol_mr_24h")
START, END = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 5, 31, 23, tzinfo=UTC)
OOS = datetime(2024, 2, 15, tzinfo=UTC)


def world(n_symbols: int = 24, seed: int = 26) -> tuple[su.DensePanel, dict[datetime, list[str]]]:
    params = su.UniverseParams(min_list_bars=720, adv_window_bars=168, min_adv_usd=1.0, top_n=10, missing_window_bars=24)
    dense = su.build_dense(su.synthetic_panel(START, END, n_symbols=n_symbols, seed=seed), START, END)
    return dense, su.monthly_pools(dense, OOS, END, params).pools


@pytest.fixture(scope="module")
def synthetic() -> tuple[su.DensePanel, dict[datetime, list[str]]]:
    return world()


# --------------------------------------------------------------------------------------
# 架构隔离与登记
# --------------------------------------------------------------------------------------
def test_package_is_isolated_and_has_the_registered_modules() -> None:
    files = sorted(PACKAGE.glob("*.py"))
    assert {path.name for path in files} == MODULES
    for path in files:
        assert src_roots(imported_modules(path)) <= ALLOWED, path
        text = path.read_text(encoding="utf-8")
        assert not any(token in text for token in BANNED), path
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / "run_phase26_statarb.py")) <= SHARED | {"src.stat_arb"}
    assert sp.IDENTITY_TOL == 1e-12 and sp.SEGMENTS == (("early_era", date(2021, 3, 1), date(2023, 11, 30)), ("recent_era", date(2023, 12, 1), date(2026, 5, 31)))


def test_registered_configs_match_the_matrix() -> None:
    matrix = yaml.safe_load((REPO_ROOT / "docs" / "phase26_matrix.yaml").read_text(encoding="utf-8"))["track3_pca_statarb"]
    assert tuple(run["id"] for run in matrix["mandatory_runs"]) == RUNS
    for run in matrix["mandatory_runs"]:
        path = REPO_ROOT / "configs" / "stat_arb" / f"{run['id']}.yaml"
        assert path.exists(), path
        params = sp.load_params(load_config(path), run_id=run["id"])
        assert params.signals.kind == run["signal"] and params.signals.n_components == run["n_components"]
        assert params.rules.decision_hours == run["decision_hours"]
        ATTRIBUTES = {"pca_window_hours": "window_hours", "min_valid_bars": "min_valid_bars", "min_active_symbols": "min_active_symbols", "cs_demean": "cs_demean"}
        for key, value in matrix["signal_params"].items():
            if key in ATTRIBUTES:
                assert getattr(params.signals, ATTRIBUTES[key]) == value, key
            elif key == "ret_clip_1h":
                assert params.signals.ret_clip == value
            elif key == "ou_halflife_hours_range":
                assert params.signals.ou_halflife_hours == tuple(value)
            elif key == "s_score_clip":
                assert params.signals.s_clip == value
            else:
                assert key == "zero_intercept_ols" and value is True, key
        rules = params.rules
        for key, value in matrix["trading_params"].items():
            assert getattr(rules, key) == value, key
        assert (params.oos_start, params.oos_end) == (datetime(2021, 3, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC))
        assert params.sealed_from == datetime(2026, 6, 1, tzinfo=UTC) and params.cost.base_tag == "0.0800%" and "maker" in params.cost.levels()


# --------------------------------------------------------------------------------------
# 币池与信号
# --------------------------------------------------------------------------------------
def test_monthly_pool_matches_the_p13_port(synthetic: tuple[su.DensePanel, dict[datetime, list[str]]]) -> None:
    dense, pools = synthetic
    panel = su.synthetic_panel(START, END, n_symbols=24, seed=26)
    other = bu.build_dense(panel.select(*bu.DENSE_COLUMNS), START, END)
    for stamp in su.month_starts(OOS, END):
        assert su.monthly_cross_section(dense, stamp, su.UniverseParams()).equals(bu.monthly_cross_section(other, stamp, bu.UniverseParams())), stamp
    assert pools and any(members for members in pools.values())  # 首月还没有合约满足上市门槛


def test_signals_never_read_beyond_t_minus_1h() -> None:
    dense, pools = world(n_symbols=18)
    cut = datetime(2024, 4, 10, tzinfo=UTC)
    params = sg.SignalParams(kind="pca_ou", n_components=3)
    full = sg.build_signals(dense, pools, OOS, END, params, decision_hours=8)
    panel = su.synthetic_panel(START, END, n_symbols=18, seed=26).filter(pl.col("timestamp") <= cut)
    short = su.build_dense(panel, START, cut)
    short_pools = su.monthly_pools(short, OOS, cut, su.UniverseParams(min_list_bars=720, adv_window_bars=168, min_adv_usd=1.0, top_n=10, missing_window_bars=24)).pools
    part = sg.build_signals(short, short_pools, OOS, cut, params, decision_hours=8)
    limit = dense.hour_index(cut)
    keep = full.hour_idx <= limit
    assert keep.sum() == part.hour_idx.size and part.hour_idx.size > 0
    assert np.array_equal(full.hour_idx[keep], part.hour_idx) and np.array_equal(full.symbol_idx[keep], part.symbol_idx)
    assert float(np.max(np.abs(full.score[keep] - part.score))) == 0.0 and float(np.max(np.abs(full.sigma_day[keep] - part.sigma_day))) == 0.0
    # 把 t 之后的所有 K 线改成极端值，t 及之前的信号一个比特都不变
    tampered = su.synthetic_panel(START, END, n_symbols=18, seed=26).with_columns(
        pl.when(pl.col("timestamp") > cut).then(pl.col("open", "high", "low", "close") * 7.0).otherwise(pl.col("open", "high", "low", "close")).name.keep()
    )
    again = sg.build_signals(su.build_dense(tampered, START, END), pools, OOS, END, params, decision_hours=8)
    same = again.hour_idx <= limit
    assert float(np.max(np.abs(again.score[same] - full.score[keep]))) == 0.0 and float(np.max(np.abs(again.sigma_day[same] - full.sigma_day[keep]))) == 0.0


# --------------------------------------------------------------------------------------
# 解析验算
# --------------------------------------------------------------------------------------
def test_zero_intercept_residual_keeps_a_constant_offset() -> None:
    rng = np.random.default_rng(7)
    periods, offset = 168, np.array([0.0010, -0.0004, 0.0])
    factor = rng.normal(0.0, 0.01, periods)
    returns = np.outer(factor, np.array([1.0, -2.0, 0.5])) + offset  # 一个共同因子 + 各币的常数漂移
    valid = np.ones(returns.shape, dtype=bool)
    constant_per_bar = offset + np.array([1.0, -2.0, 0.5]) * factor.mean()  # 零截距 OLS 只吸收去均值后的因子：列均值（常数漂移 + 载荷 × 因子均值）留在残差里
    path_hand = np.outer(np.arange(1, periods + 1), constant_per_bar)  # 累计特质偏离 X_u = u × 每根 K 线的常数残差
    np.testing.assert_allclose(sg.pca_residual_path(returns, valid, 1), path_hand, atol=1e-13)  # 标准化后三列只差符号：一个特征组合就吸收全部因子
    np.testing.assert_allclose(sg.pca_residual_path(returns, valid, 3), path_hand, atol=1e-13)  # K = 币数：残差 = 列均值
    path = sg.pca_residual_path(returns, valid, 1)
    np.testing.assert_allclose(path[-1], periods * constant_per_bar, atol=1e-13)  # 零截距：末点累计特质偏离 = 168 × 常数（带截距的 OLS 会把它归零）
    two = np.outer(factor, np.array([1.0, 1.0, 1.0])) + np.outer(rng.normal(0.0, 0.01, periods), np.array([0.0, 1.0, -1.0])) + offset
    left = sg.pca_residual_path(two, valid, 1)
    assert np.all(np.abs(left[-1]) > 0.0) and np.all(np.isfinite(left))
    holes = valid.copy()
    holes[::5, 1] = False
    with_holes = sg.window_returns(np.exp(np.cumsum(two, axis=0)).T, holes.T, 0.25)[0]  # 168 根收盘价 → 167 笔收益
    both = holes.T[:, 1:] & holes.T[:, :-1]
    assert with_holes.shape == (periods - 1, 3) and np.isnan(with_holes.T[~both]).all() and np.isnan(with_holes.T).sum() == (~both).sum()
    assert np.nanmax(np.abs(with_holes)) <= 0.25


def test_ou_scores_match_the_hand_ar1_and_the_halflife_gate() -> None:
    rng = np.random.default_rng(11)
    periods = 168
    for b, gated in ((0.9, True), (0.99, True), (0.995, False), (1.05, False), (-0.5, False), (0.8, False)):
        path = np.zeros((periods, 1))
        for u in range(1, periods):
            path[u, 0] = 0.002 + b * path[u - 1, 0] + rng.normal(0.0, 1e-4)
        a_fit, b_fit, eta_std = sg.ou_fit(path)
        slope, intercept = np.polyfit(path[:-1, 0], path[1:, 0], 1)
        np.testing.assert_allclose((a_fit[0], b_fit[0]), (intercept, slope), rtol=1e-10, atol=1e-14)
        assert (0 < b_fit[0] < 1 and 6.0 <= -math.log(2.0) / math.log(b_fit[0]) <= 72.0) == gated
        score, mask = sg.ou_scores(path, (6.0, 72.0), 5.0)
        assert mask[0] == gated
        if gated:
            eta = path[1:, 0] - intercept - slope * path[:-1, 0]
            hand = (path[-1, 0] - intercept / (1.0 - slope)) / (eta.std(ddof=1) / math.sqrt(1.0 - slope * slope) + sg.EPS)
            assert abs(score[0] - hand) <= 1e-9 * max(1.0, abs(hand)) or (abs(score[0]) == 5.0 and abs(hand) >= 5.0)
        else:
            assert score[0] == 0.0


def test_vol_mr_and_cross_sectional_demean_match_hand_formulas() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0, 0.004, (168, 4))
    valid = np.ones(returns.shape, dtype=bool)
    tail = returns[-72:].sum(axis=0)
    sigma = returns.std(axis=0, ddof=1)
    q = (tail - np.median(tail)) / (sigma + sg.EPS)
    np.testing.assert_allclose(sg.vol_mr_scores(returns, valid, 72), (q - q.mean()) / (q.std(ddof=1) + sg.EPS), rtol=1e-12, atol=1e-15)
    score = np.array([0.3, -1.2, 2.0, 0.7])
    np.testing.assert_allclose(sg.demean(score), score - score.mean(), atol=1e-15)
    picked = np.array([True, False, True, True])
    np.testing.assert_allclose(sg.demean(score, picked)[[0, 2, 3]], score[[0, 2, 3]] - score[picked].mean(), atol=1e-15)
    assert sg.demean(score, picked)[1] == -1.2
    raw = rng.normal(0.0, 0.001, (3, 168))
    on = np.ones(raw.shape, dtype=bool)
    on[1, -71:] = False  # 最后 72h 只剩 1 笔有效收益
    sigma_day = sg.sigma_day_of(raw, on, 72)
    np.testing.assert_allclose(sigma_day[[0, 2]], raw[[0, 2], -72:].std(axis=1, ddof=1) * math.sqrt(24.0), rtol=1e-12)
    assert np.isnan(sigma_day[1])
    assert sg.is_decision(datetime(2024, 3, 5, 16, tzinfo=UTC), 8, 0) and not sg.is_decision(datetime(2024, 3, 5, 4, tzinfo=UTC), 8, 0)
    assert sg.is_decision(datetime(2024, 3, 5, 4, tzinfo=UTC), 8, 4) and sg.sensitivity_phases(24) == (0, 4, 8, 12, 16, 20) and sg.sensitivity_phases(8) == tuple(range(8))


def test_state_machine_transitions_and_funding_block() -> None:
    rules = bt.TradingRules()
    decide = bt.decide_target
    assert decide(0.0, -1.6, 0.05, rules) == (0.05, bt.OPEN) and decide(0.0, 1.6, 0.05, rules) == (-0.05, bt.OPEN) and decide(0.0, -1.0, 0.05, rules) == (0.0, bt.STAY)
    assert decide(0.08, 1.6, 0.05, rules) == (-0.05, bt.REVERSE) and decide(0.08, 1.2, 0.05, rules) == (0.0, bt.EXIT)
    assert decide(0.08, -0.4, 0.05, rules) == (0.0, bt.EXIT) and decide(0.085, -0.6, 0.05, rules) == (0.05, bt.RESIZE)  # |0.05 − 0.085| 越过 0.03 死区
    assert decide(0.08, -0.6, 0.05, rules) == (0.08, bt.HOLD) and decide(0.08, -1.0, 0.05, rules) == (0.08, bt.HOLD)  # 差 0.03 不越过死区；0.5 <= |z| < 1.5 同向持有
    assert decide(0.08, 0.0, 0.05, rules) == (0.0, bt.EXIT) and decide(0.08, 0.49, 0.05, rules) == (0.0, bt.EXIT)  # |z| < 0.5：回到均值即平仓
    assert decide(0.05, -0.6, 0.05, rules) == (0.05, bt.HOLD) and decide(0.056, -0.6, 0.05, rules) == (0.056, bt.HOLD)  # 死区 3%
    assert decide(-0.08, -1.6, 0.05, rules) == (0.05, bt.REVERSE) and decide(-0.08, -1.2, 0.05, rules) == (0.0, bt.EXIT)
    assert decide(-0.08, 0.4, 0.05, rules) == (0.0, bt.EXIT) and decide(-0.085, 0.6, 0.05, rules) == (-0.05, bt.RESIZE)  # 空头侧的镜像
    assert decide(0.0, -1.6, 0.05, rules, funding_sum=0.0009) == (0.0, bt.STAY)  # 做多的逆向资金费负担 9 bps >= 8 bps：开仓取消
    assert decide(0.0, -1.6, 0.05, rules, funding_sum=0.0008) == (0.0, bt.STAY) and decide(0.0, -1.6, 0.05, rules, funding_sum=0.00079) == (0.05, bt.OPEN)
    assert decide(0.08, 1.6, 0.05, rules, funding_sum=-0.0009) == (0.0, bt.EXIT)  # 反手做空的逆向负担超限：降级为只平旧仓
    assert decide(0.08, 1.6, 0.05, rules, funding_sum=0.0009) == (-0.05, bt.REVERSE)  # 做空收资金费：不拦
    assert decide(0.08, -0.4, 0.05, rules, funding_sum=0.0009) == (0.0, bt.EXIT)  # 平仓不受资金费过滤影响
    assert bt.new_entry_blocked(0.0, -1.6, 0.0009, rules) and not bt.new_entry_blocked(0.08, 1.6, 0.0009, rules) and not bt.new_entry_blocked(0.08, -1.6, 0.0009, rules)
    assert not bt.funding_blocked(0.0009, 1, 0.0)  # 上限 0 = 关闭


def test_account_pipeline_caps_net_exposure_and_applies_the_regime_multiplier() -> None:
    rng = np.random.default_rng(3)
    rules = bt.TradingRules()
    for _ in range(200):
        weights = {j: float(w) for j, w in enumerate(rng.normal(0.0, 0.05, 12)) if abs(w) > 0.01}
        final, info = bt.map_targets(weights, rules=rules, day_equity=[])
        gross, net = bt.gross_and_net(final)
        assert abs(net) <= rules.net_exposure_cap + 1e-12 and gross <= rules.max_gross_leverage + 1e-12 and info["s_vol"] == 1.0 and info["regime"] == 1.0
    small = {0: 0.02, 1: -0.015, 2: 0.01}
    final, info = bt.map_targets(small, rules=rules, day_equity=[], multiplier=0.6)
    assert [final[0], final[1], final[2]] == pytest.approx([0.012, -0.009, 0.006], rel=1e-14, abs=1e-17)
    assert info["regime"] == 0.6 and info["net_after"] == pytest.approx(0.6 * bt.gross_and_net(small)[1], rel=1e-14, abs=1e-17)
    capped = bt.cap_net_exposure({0: 0.09, 1: 0.06, 2: -0.02}, 0.10)
    assert abs(bt.gross_and_net(capped)[1]) <= 0.10 and capped[2] == -0.02 and capped[0] < 0.09  # 只缩重侧
    assert bt.vol_scale([1.0] * 20, rules)[0] == 1.0 and bt.vol_scale([1.0] * 10, rules)[0] == 1.0  # 波动为零 / 天数不足：不缩放
    volatile = [1.0 * (1.0 + 0.01 * (-1) ** k) for k in range(1, 21)]  # 0.99 / 1.01 交替：日收益约 ±2%
    points = np.array([rules.initial_equity, *volatile])
    sigma_hand = float((points[1:] / points[:-1] - 1.0).std(ddof=1)) * math.sqrt(rules.periods_per_year)
    scale, days, sigma = bt.vol_scale(volatile, rules)
    assert days == 20 and sigma == pytest.approx(sigma_hand, rel=1e-12) and scale == pytest.approx(rules.portfolio_vol_target_ann / sigma_hand, rel=1e-12)
    crashing = [1.0 * (1.0 + 0.05 * (-1) ** k) for k in range(1, 21)]  # 年化波动约 0.96：触及缩放下限
    assert bt.vol_scale(crashing, rules)[0] == rules.portfolio_vol_scale_min
    calm = [1.0 + 0.0001 * k for k in range(1, 21)]  # 年化波动低于目标：封顶 1.0
    assert bt.vol_scale(calm, rules)[0] == rules.portfolio_vol_scale_max


# --------------------------------------------------------------------------------------
# 合成世界上的回测与冒烟
# --------------------------------------------------------------------------------------
def test_backtest_identity_maker_touch_and_max_hold(synthetic: tuple[su.DensePanel, dict[datetime, list[str]]]) -> None:
    dense, pools = synthetic
    rules = bt.TradingRules()
    table = sg.build_signals(dense, pools, OOS, END, sg.SignalParams(kind="pca_z", n_components=3, min_valid_bars=48, min_active_symbols=4), decision_hours=24)
    levels = bt.cost_levels(0.0008, (0.0005, 0.0008, 0.0010, 0.0015), 0.0003, 0.0008)
    for tag, cost in levels.items():
        result = bt.run_backtest(dense, pools, table, rules, cost, start=OOS, end=END)
        assert result.identity_error <= sp.IDENTITY_TOL and result.counts["n_fills"] > 0 and result.max_net_exposure <= rules.net_exposure_cap + 1e-12
        assert result.max_target_leverage <= rules.max_gross_leverage + 1e-12
        fees = result.fills
        np.testing.assert_allclose(fees["fee"].to_numpy(), np.abs(fees["notional"].to_numpy()) * fees["fee_rate"].to_numpy(), rtol=1e-12, atol=1e-15)
        rates = {"open": cost.fee_one_way, "close": cost.taker_one_way, "last_close": cost.taker_one_way}
        assert all(rate == rates[priced] for rate, priced in zip(fees["fee_rate"].to_list(), fees["priced_by"].to_list(), strict=True))
        if tag == bt.MAKER:
            assert set(fees["priced_by"].unique().to_list()) <= {"open", "close", "last_close"} and result.counts["n_maker_fills"] == int((fees["priced_by"] == "open").sum())
            open_price = pl.Series([float(dense.open[dense.index_of(s), dense.hour_index(t)]) for t, s in zip(fees["time"], fees["symbol"], strict=True)])
            at_open = fees["priced_by"] == "open"
            assert np.all(fees.filter(at_open)["price"].to_numpy() == open_price.filter(at_open).to_numpy())
    base = bt.run_backtest(dense, pools, table, rules, levels["0.0800%"], start=OOS, end=END)
    scaled = bt.run_backtest(dense, pools, table, rules, levels["0.0800%"], start=OOS, end=END, regime=np.full(dense.n_hours, 0.6))
    assert np.all(scaled.trace["regime"].to_numpy() == 0.6)
    first = int(np.flatnonzero(base.trace["gross_after"].to_numpy() > 0.0)[0])  # 第一个建仓决策点：乘数把目标权重乘 0.6，之后两条账本各自演化
    assert scaled.trace["gross_after"][first] == pytest.approx(0.6 * base.trace["gross_after"][first], rel=1e-12)
    assert scaled.trace["hour_idx"][first] == base.trace["hour_idx"][first] and scaled.counts["n_fills"] > 0
    last = sg.build_signals(dense, pools, OOS, END, sg.SignalParams(kind="vol_mr", n_components=None, min_valid_bars=48, min_active_symbols=4), decision_hours=24)
    assert bt.run_backtest(dense, pools, last, rules, levels["0.1500%"], start=OOS, end=END).identity_error <= sp.IDENTITY_TOL


def test_smoke_run_writes_the_registered_products(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "stat_arb" / "p26_statarb_ou_pca3_24h.yaml")
    cfg["run"]["output_dir"], cfg["run"]["reports_dir"] = str(tmp_path / "out"), str(tmp_path / "rep")
    summary = sp.run_stat_arb(cfg, smoke=True, run_id="smoke_sa", quiet=True)
    assert summary["stage"] == sp.STAGE and summary["smoke"] is True and summary["run_id"] == "smoke_sa"
    assert list(summary["levels"]) == ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"] and list(summary["phases"]) == ["0", "4", "8", "12", "16", "20"]
    assert all(block["identity_error"] <= sp.IDENTITY_TOL for block in summary["levels"].values())
    assert set(path.name for path in (tmp_path / "out" / "smoke_sa").iterdir()) == {
        "config_snapshot.yaml", "fills_base.csv", "ledger_base.csv", "monthly_pools.csv", "signals.parquet", "summary.json", "summary.md", "trace_base.csv",
    }
    assert not (tmp_path / "rep").exists()  # 冒烟不写 reports/
    assert "统计套利 · `smoke_sa`" in (tmp_path / "out" / "smoke_sa" / "summary.md").read_text(encoding="utf-8")
    text = (tmp_path / "out" / "smoke_sa" / "summary.md").read_text(encoding="utf-8")
    for block in (lines for lines in text.split("\n\n") if lines.startswith("|")):
        assert len({line.count("|") for line in block.splitlines()}) == 1
    broken = dict(cfg)
    broken["data"] = {**cfg["data"], "oos_end": "2026-06-01 00:00:00"}
    with pytest.raises(ValueError, match="越界|需要|封存"):
        sp.load_params(broken)
    with pytest.raises(ValueError, match="未约定"):
        sp.load_params({**cfg, "extra": 1})
