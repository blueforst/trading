"""阶段二十九 Track 2：纯规则宏观 / 衍生品择时支柱 D ``src/macro_timing/``（docs/PHASE29_TASK_SPEC.md 第 2 节、docs/PHASE29_REGISTER.md 第 3.3 节与口径 K29-9 ~ K29-13）。

覆盖：架构隔离（AST）与登记的模块 / 常数、365 日因果分位与 ``R0_DEF`` 同名函数逐位一致且零未来泄漏（恰为 0.0）、温和变换 / 状态机 / 定仓 / 趋势 / 波动 / ATR
的解析验算、合成世界上的账务恒等式（<= 1e-12）/ 资金费 / Maker 触价 / 追踪止损 / 缺线强平、封存拒绝、参照读入闸门与 ``K_MACRO29`` 机械判定、冒烟落盘。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM
from src.judge import metrics as mt
from src.macro_timing import backtester as bt
from src.macro_timing import pipeline as mp
from src.macro_timing import report as mr
from src.macro_timing import signals as sg
from src.portfolio import regime as pr
from test_phase5_carry import assert_gfm_tables
from tests.test_phase4_meta_ai import SHARED, imported_modules, src_roots

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "src" / "macro_timing"
MODULES = {"__init__.py", "backtester.py", "pipeline.py", "report.py", "signals.py"}
ALLOWED = (SHARED - {"src.data"}) | {"src.macro_timing"}  # 与统计套利同一条线：不读 data 层（面板只用 polars 读），只有包内互相导入
BANNED = ("src.joint", "src/joint", "reports/joint", "src.data_ext", "src.indep_ai", "src/portfolio", "src.portfolio", "reports/portfolio", "outputs/", "src.stat_arb")
START = datetime(2024, 1, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
SYMBOLS = ("BTC/USDT:USDT", "ETH/USDT:USDT")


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
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / "run_phase29_macro_timing.py")) <= SHARED | {"src.macro_timing"}
    assert sg.SYMBOLS == SYMBOLS and sg.LOOKBACK_DAYS == 365 and sg.MIN_DAYS == 90 and sg.MIN_ACTIVE == 2 and sg.NEUTRAL == 0.5
    assert sg.PHASES == (0, 4, 8, 12, 16, 20) and sg.FRED_LAGS == ("t2", "t3") and sg.FRED_LAG_SUFFIX == {"t2": "", "t3": "_lag3"}
    assert mp.SEGMENTS == (("early_era", date(2021, 3, 1), date(2023, 11, 30)), ("recent_era", date(2023, 12, 1), date(2026, 5, 31)))
    assert (mp.WINDOW_START, mp.WINDOW_END) == (datetime(2021, 3, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC))


def test_registered_runs_and_gate_match_the_matrix() -> None:
    matrix = yaml.safe_load((REPO_ROOT / "docs" / "phase29_matrix.yaml").read_text(encoding="utf-8"))["track2_macro_timing_pillar"]
    assert matrix["symbols"] == list(SYMBOLS)
    assert (matrix["percentile_lookback_days"], matrix["percentile_min_days"], matrix["percentile_min_active"]) == (sg.LOOKBACK_DAYS, sg.MIN_DAYS, sg.MIN_ACTIVE)
    rules = bt.TradingRules()
    for key, value in matrix["trading_params"].items():
        assert getattr(rules, key) == value, key
    assert tuple(run["id"] for run in matrix["mandatory_runs"]) == mp.RUN_IDS
    for run in matrix["mandatory_runs"]:
        strategy = mp.STRATEGIES[run["id"]]
        assert strategy.mode == run["mode"]
        expected = run.get("indicators") or matrix["mandatory_runs"][0]["indicators"]  # liq_lo 与 hybrid 的 M_t 与 liq_ls 同一组 6 指标
        assert [(i.name, i.sign, i.transform) for i in strategy.indicators] == [(i["col"], i.get("sign", 1.0), i.get("transform")) for i in expected]
        expected_th = run.get("thresholds") or {key: run[key] for key in ("entry_trend_score", "exit_trend_score", "macro_long_min", "macro_short_max")}
        assert dict(strategy.thresholds) == expected_th
        assert list(strategy.trend_lookbacks_days) == run.get("trend_lookbacks_days", [30, 90])
        assert strategy.trailing_stop_atr_mult == run.get("trailing_stop_atr_mult", 3.0) and strategy.atr_days == run.get("atr_days", 20)
    assert matrix["pass_gate_k_macro29"] == mp.GATE
    assert set(matrix["pass_gate_k_macro29"]) == {
        "min_sharpe_008_5y", "min_sharpe_008_recent", "max_drawdown_5y", "min_sharpe_015_5y", "max_ann_turnover", "max_abs_corr_vs_regime_d", "max_abs_corr_vs_t3_5y",
    }
    assert mp.STRATEGIES["p29_macro_liq_ls"].indicators is sg.M_INDICATORS and mp.STRATEGIES["p29_macro_deriv_curve"].indicators is sg.D_INDICATORS


# --------------------------------------------------------------------------------------
# 因果百分位、温和变换、状态机、定仓（纯函数）
# --------------------------------------------------------------------------------------
def test_rolling_percentile_matches_regime_and_has_zero_future_leak() -> None:
    rng = np.random.default_rng(29)
    y = rng.normal(size=600)
    y[rng.random(600) < 0.1] = np.nan
    mine, theirs = sg.rolling_percentile(y), pr._rolling_percentile(y)
    assert np.array_equal(np.isfinite(mine), np.isfinite(theirs))
    assert np.nanmax(np.abs(mine - theirs)) == 0.0
    assert np.isnan(mine[:90]).all() and np.isfinite(mine[90:]).any()
    cut = 400
    prefix = sg.rolling_percentile(y[:cut])
    assert np.array_equal(np.where(np.isfinite(prefix), prefix, 0.0), np.where(np.isfinite(mine[:cut]), mine[:cut], 0.0)) and np.array_equal(np.isfinite(prefix), np.isfinite(mine[:cut]))
    # 手算：第 d 天只看严格早于它的 365 天
    d = 500
    window = y[d - 365 : d][np.isfinite(y[d - 365 : d])]
    assert mine[d] == ((window < y[d]).sum() + 0.5 * (window == y[d]).sum()) / window.size
    ties = np.array([1.0] * 100 + [2.0])
    assert sg.rolling_percentile(ties)[-1] == (100 + 0.0) / 100 and sg.rolling_percentile(np.append(ties, 1.0))[-1] == (0.0 + 0.5 * 100) / 101


def test_moderate_contango_and_composite_hand_values() -> None:
    values = sg.moderate_contango(np.array([np.nan, 0.5, 0.9, 0.95, 1.0]))
    assert np.isnan(values[0]) and np.allclose(values[1:], [0.5, 0.9, 0.75, 0.5])
    score, n_active = sg.composite(np.array([[0.2, 0.4, np.nan], [0.6, np.nan, np.nan], [np.nan, np.nan, np.nan]]))
    assert np.allclose(score, [0.4, 0.5, 0.5]) and n_active.tolist() == [2, 1, 0]  # 有效指标 < 2 → 中性 0.50


@pytest.mark.parametrize(
    ("mode", "thresholds", "state", "score", "trend", "expected"),
    [
        ("liq_long_short", sg.LS_THRESHOLDS, 0, 0.60, None, 1), ("liq_long_short", sg.LS_THRESHOLDS, 0, 0.59, None, 0), ("liq_long_short", sg.LS_THRESHOLDS, 0, 0.35, None, -1),
        ("liq_long_short", sg.LS_THRESHOLDS, 0, 0.36, None, 0), ("liq_long_short", sg.LS_THRESHOLDS, 1, 0.449, None, 0), ("liq_long_short", sg.LS_THRESHOLDS, 1, 0.45, None, 1),
        ("liq_long_short", sg.LS_THRESHOLDS, -1, 0.551, None, 0), ("liq_long_short", sg.LS_THRESHOLDS, -1, 0.55, None, -1), ("liq_long_short", sg.LS_THRESHOLDS, 1, 0.20, None, 0),
        ("liq_long_only", {"long_enter": 0.55, "long_exit": 0.45}, 0, 0.55, None, 1), ("liq_long_only", {"long_enter": 0.55, "long_exit": 0.45}, 0, 0.54, None, 0),
        ("liq_long_only", {"long_enter": 0.55, "long_exit": 0.45}, 1, 0.45, None, 0), ("liq_long_only", {"long_enter": 0.55, "long_exit": 0.45}, 1, 0.46, None, 1),
        ("liq_long_only", {"long_enter": 0.55, "long_exit": 0.45}, 0, 0.10, None, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 1, 0.6, np.nan, 1),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 0, 0.50, 0.25, 1),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 0, 0.44, 0.25, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 0, 0.56, -0.25, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 0, 0.55, -0.25, -1),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 0, 0.90, 0.19, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 1, 0.6, -0.01, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 1, 0.6, 0.0, 1),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, -1, 0.6, 0.01, 0),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, -1, 0.6, 0.0, -1),
        ("hybrid_macro_trend", {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, 1, 0.2, -0.3, 0),
    ],
)
def test_next_state_hysteresis(mode: str, thresholds: dict, state: int, score: float, trend, expected: int) -> None:
    strategy = sg.Strategy("t", mode, sg.M_INDICATORS, thresholds)
    assert bt.next_state(state, score, strategy, trend=trend) == expected


def test_decide_targets_sizing_cap_deadband_and_missing_sigma() -> None:
    rules = bt.TradingRules()
    targets, kinds = bt.decide_targets({0: 1, 1: 1}, {}, {0: 0.30, 1: 0.06}, rules, symbols=SYMBOLS)
    assert np.allclose([targets[0], targets[1]], [0.2, 0.6]) and kinds == {0: bt.OPEN, 1: bt.OPEN}
    targets, kinds = bt.decide_targets({0: 1, 1: 1}, {}, {0: 0.06, 1: 0.06}, rules, symbols=SYMBOLS)  # 1.2 → 等比缩到 1.0
    assert np.allclose([targets[0], targets[1]], [0.5, 0.5]) and math.fsum(abs(v) for v in targets.values()) == pytest.approx(1.0)
    targets, kinds = bt.decide_targets({0: 1}, {0: 0.19}, {0: 0.30}, rules, symbols=SYMBOLS)  # 同向差 0.01 < 0.05 → 不调仓
    assert targets == {0: 0.19, 1: 0.0} and kinds[0] == bt.HOLD and kinds[1] == bt.HOLD
    targets, kinds = bt.decide_targets({0: 1}, {0: 0.14}, {0: 0.30}, rules, symbols=SYMBOLS)  # 差 0.06 ≥ 0.05 → 调仓
    assert targets[0] == pytest.approx(0.2) and kinds[0] == bt.RESIZE
    targets, kinds = bt.decide_targets({0: 1}, {0: 0.3}, {0: float("nan")}, rules, symbols=SYMBOLS)  # σ 缺失：持仓按原权重、不开新仓
    assert targets[0] == 0.3 and kinds[0] == bt.KEPT
    targets, kinds = bt.decide_targets({0: -1}, {0: 0.3}, {0: 0.30}, rules, symbols=SYMBOLS)
    assert targets[0] == pytest.approx(-0.2) and kinds[0] == bt.REVERSE
    targets, kinds = bt.decide_targets({0: 0}, {0: 0.3}, {0: 0.30}, rules, symbols=SYMBOLS)
    assert targets[0] == 0.0 and kinds[0] == bt.EXIT


def test_trend_vol_and_atr_hand_values() -> None:
    constant = 100.0 * np.exp(np.cumsum(np.full(120, 0.01)))  # 恒定增长：σ = 0 → tanh 发散到 ±1 → T = 1
    trend = sg.trend_score(constant, (30, 90))
    assert np.isnan(trend[:90]).all() and np.allclose(trend[90:], 1.0)
    rng = np.random.default_rng(7)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 200)))
    trend = sg.trend_score(closes, (30, 90))
    d = 150
    logs = np.log(closes)
    r30, s30 = logs[d] - logs[d - 30], np.diff(logs[d - 30 : d + 1]).std(ddof=1)
    r90, s90 = logs[d] - logs[d - 90], np.diff(logs[d - 90 : d + 1]).std(ddof=1)
    assert trend[d] == pytest.approx(0.5 * math.tanh(r30 / (s30 + 1e-8)) + 0.5 * math.tanh(r90 / (s90 + 1e-8)))
    holed = sg.trend_score(np.append(closes, np.nan), (30, 90))  # 窗口里有一根缺失 → 只有包含它的那天记 NaN
    assert np.isnan(holed[-1]) and np.isfinite(holed[90:-1]).all()
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, 1000)))
    valid = np.ones(1000, dtype=bool)
    sigma = sg.realized_vol(close, valid)
    assert np.isnan(sigma[:480]).all()
    i = 700
    assert sigma[i] == pytest.approx(np.diff(np.log(close[i - 481 : i])).std(ddof=1) * math.sqrt(8760))  # [i − 480h, i) 的 480 个收益，不含下标 i 那根
    assert np.isnan(sg.realized_vol(close, valid)[0]) and np.isfinite(sg.realized_vol(close, valid)[481])
    holed = valid.copy()
    holed[300] = False
    holed_sigma = sg.realized_vol(close, holed)  # 第 300 小时缺线 → 收益 300 / 301 缺失 → 用到它们的下标 301 ~ 781 记 NaN
    assert np.isnan(holed_sigma[:481]).all() and np.isnan(holed_sigma[481 : 300 + 482]).all() and np.isfinite(holed_sigma[300 + 482 : 783]).all()
    # ATR：每个自然日 open = 100 + d、high = open + 2、low = open − 1、close = open + 1（日内恒定）→ TR = 3、ATR = 3
    days = 25
    n = days * 24
    d_of = np.arange(n) // 24
    op = 100.0 + d_of
    atr = sg.atr_daily(op + 2.0, op - 1.0, op + 1.0, np.ones(n, dtype=bool))
    assert np.isnan(atr[: 21 * 24]).all() and np.allclose(atr[21 * 24 :], 3.0)  # 第 0 天没有前收 → 第 21 天才满 20 个有限 TR


# --------------------------------------------------------------------------------------
# 合成面板上的账务验算
# --------------------------------------------------------------------------------------
def panel_from_prices(prices: list[dict[str, np.ndarray]], *, start: datetime, funding_every: int = 8) -> sg.MarketPanel:
    """``prices[j]`` 是 open / high / low / close 四个等长数组（NaN = 缺线）；资金费每 ``funding_every`` 小时 0.0001。"""
    n = prices[0]["close"].size
    arrays = {key: np.vstack([item[key] for item in prices]) for key in ("open", "high", "low", "close")}
    valid = np.all([np.isfinite(arrays[key]) & (arrays[key] > 0) for key in arrays], axis=0)
    hours = np.arange(n)
    funding = np.where(hours % funding_every == 0, 0.0001, 0.0)
    funding = np.where(valid, np.vstack([funding] * len(prices)), 0.0)
    return sg.MarketPanel(symbols=SYMBOLS[: len(prices)], start=start, valid=valid, funding_rate=funding, **arrays)


def table(hour_idx: list[int], score: list[float], *, n_hours: int, sigma: float = 0.30, trend: float = 0.5, atr: float = float("nan"), n_symbols: int = 2) -> sg.SignalTable:
    n = len(hour_idx)
    return sg.SignalTable(
        hour_idx=np.asarray(hour_idx, dtype=int), score=np.asarray(score, dtype=float), n_active=np.full(n, 6, dtype=np.int16), detail=np.zeros((n, 1)), detail_names=("x",),
        trend=np.full((n, n_symbols), trend), sigma_hourly=np.full((n_symbols, n_hours), sigma), atr_hourly=np.full((n_symbols, n_hours), atr),
    )


def flat(level: float, n: int) -> dict[str, np.ndarray]:
    return {key: np.full(n, level) for key in ("open", "high", "low", "close")}


def end_of(dense: sg.MarketPanel) -> datetime:
    return dense.start + (dense.n_hours - 1) * HOUR


def _same(a: float, b: float) -> bool:
    """两个浮点数相等（双方都是 NaN 也算相等）。"""
    return (a != a and b != b) or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def test_ledger_funding_fees_identity_and_maker_touch() -> None:
    n = 72
    dense = panel_from_prices([flat(100.0, n), flat(200.0, n)], start=START)
    strategy = mp.STRATEGIES["p29_macro_liq_lo"]
    signals = table([0, 24, 48], [0.9, 0.9, 0.3], n_hours=n)  # 多两日，第三天平仓
    result = bt.run_backtest(dense, signals, strategy, bt.TradingRules(), bt.CostSpec(0.0008, 0.0008), start=START, end=end_of(dense))
    fills = result.fills
    assert fills["kind"].to_list() == ["open", "open", "exit", "exit"] and fills["timestamp"].to_list()[:2] == [START, START] and fills["timestamp"].to_list()[2:] == [START + 48 * HOUR] * 2
    assert np.allclose(fills["notional"].to_list()[:2], [0.2, 0.2]) and np.allclose(fills["weight"].to_list()[:2], [0.2, 0.2])
    fees = 0.2 * 0.0008 * 4
    funding = -(0.002 * 100.0 * 0.0001 + 0.001 * 200.0 * 0.0001) * 6  # 小时 0 / 8 / 16 / 24 / 32 / 40 各结算一次（48 时开盘已平仓）
    assert result.pnl["sum_fees"] == pytest.approx(fees) and result.pnl["sum_funding"] == pytest.approx(funding) and result.pnl["sum_price_pnl"] == 0.0
    assert result.equity[-1] == pytest.approx(1.0 + funding - fees) and result.identity_error <= 1e-12
    assert result.ledger["w_btc"][0] == pytest.approx(0.2 / result.equity[0]) and result.ledger["w_eth"][23] > 0.199
    assert result.counts["n_fills"] == 4 and result.counts["n_open_fills"] == 2 and result.counts["n_exit_fills"] == 2 and result.counts["n_decisions"] == 3
    maker = bt.run_backtest(dense, signals, strategy, bt.TradingRules(), bt.CostSpec(0.0003, 0.0008, bt.MAKER), start=START, end=end_of(dense))
    assert maker.counts["n_maker_fills"] == 0 and np.allclose(maker.fills["rate"].to_numpy(), 0.0008) and np.allclose(maker.fills["price"].to_numpy(), [100.0, 200.0, 100.0, 200.0])
    touched = panel_from_prices([{**flat(100.0, n), "low": np.full(n, 99.0)}, {**flat(200.0, n), "low": np.full(n, 199.0)}], start=START)
    maker = bt.run_backtest(touched, signals, strategy, bt.TradingRules(), bt.CostSpec(0.0003, 0.0008, bt.MAKER), start=START, end=end_of(touched))
    assert maker.counts["n_maker_fills"] == 2 and np.allclose(maker.fills["rate"].to_numpy()[:2], 0.0003) and np.allclose(maker.fills["rate"].to_numpy()[2:], 0.0008)  # 平仓是卖出：high == open 未触价


def test_trailing_stop_closes_at_next_open_and_resets_state() -> None:
    n = 30 * 24
    prices = flat(100.0, n)
    for key in prices:
        prices[key][24 * 25 + 5 :] = 90.0
    prices["high"][:] = 101.0
    prices["low"][:] = 99.0
    prices["high"][24 * 25 + 5 :] = 91.0
    prices["low"][24 * 25 + 5 :] = 89.0
    dense = panel_from_prices([prices, {key: value * 2.0 for key, value in prices.items()}], start=START)
    atr = sg.atr_daily(dense.high[0], dense.low[0], dense.close[0], dense.valid[0])
    assert np.allclose(atr[21 * 24 : 26 * 24], 2.0) and np.allclose(atr[26 * 24 :], 2.5)  # 第 25 天跳空：TR = |89 − 101| = 12 → 之后 ATR = (19 × 2 + 12) / 20
    signals = sg.SignalTable(
        hour_idx=np.arange(24, n, 24), score=np.full(29, 0.6), n_active=np.full(29, 6, dtype=np.int16), detail=np.zeros((29, 1)), detail_names=("x",), trend=np.full((29, 2), 0.5),
        sigma_hourly=np.full((2, n), 0.30), atr_hourly=np.vstack([atr, atr]),
    )
    strategy = mp.STRATEGIES["p29_macro_hybrid_trend"]
    result = bt.run_backtest(dense, signals, strategy, bt.TradingRules(), bt.CostSpec(0.0008, 0.0008), start=START, end=end_of(dense))
    fills = result.fills
    opens = fills.filter(pl.col("kind") == bt.OPEN)
    stops = fills.filter(pl.col("kind") == bt.STOP)
    assert opens["timestamp"].unique().to_list() == [START + 24 * HOUR, START + 26 * 24 * HOUR]  # 第 1 天开仓（开仓不需要 ATR）；止损后第 26 天按原规则再开多
    assert stops.height == 2 and stops["timestamp"].unique().to_list() == [START + (24 * 25 + 6) * HOUR] and np.allclose(stops["price"].to_numpy(), [90.0, 180.0])
    assert result.counts["n_stops"] == 2 and result.identity_error <= 1e-12
    trace = result.trace
    assert trace.filter(pl.col("timestamp") == START + 26 * 24 * HOUR)["state_btc"].to_list() == [1]
    assert result.ledger["n_long"].to_list()[24 * 25 + 6] == 0 and result.ledger["n_long"].to_list()[24 * 25 + 5] == 2


def test_stale_close_after_24_hours_at_last_close_with_taker_fee() -> None:
    n = 48
    prices = flat(100.0, n)
    for key in prices:
        prices[key][10:] = np.nan
    dense = panel_from_prices([prices, {key: value * 2.0 for key, value in prices.items()}], start=START)
    signals = table([0, 24], [0.9, 0.9], n_hours=n)
    result = bt.run_backtest(dense, signals, mp.STRATEGIES["p29_macro_liq_ls"], bt.TradingRules(), bt.CostSpec(0.0008, 0.0008), start=START, end=end_of(dense))
    stale = result.fills.filter(pl.col("kind") == bt.STALE_CLOSE)
    assert stale.height == 2 and stale["timestamp"].unique().to_list() == [START + 33 * HOUR] and stale["priced_by"].unique().to_list() == ["last_close"]  # 第 10 ~ 33 小时共 24 小时缺线
    assert result.counts["n_stale_closes"] == 2 and result.counts["n_fills"] == 2 and result.fills.height == 4  # n_fills 只数开盘成交，缺线强平另计
    assert result.pnl["sum_fees"] == pytest.approx(0.2 * 0.0008 * 4) and result.pnl["sum_funding"] == pytest.approx(-0.00004 * 2)  # 小时 0 / 8 有结算，之后缺线
    assert result.equity[-1] == pytest.approx(1.0 - 0.2 * 0.0008 * 4 - 0.00008) and result.identity_error <= 1e-12


# --------------------------------------------------------------------------------------
# 信号表：零未来泄漏、FRED 滞后选列、封存拒绝
# --------------------------------------------------------------------------------------
def test_build_signals_prefix_invariance_and_fred_lag() -> None:
    market, dense = mp.synthetic_world(start=START, end=START + (455 * 24 - 1) * HOUR)
    strategy = mp.STRATEGIES["p29_macro_liq_ls"]
    full = sg.build_signals(market, dense, strategy=strategy, phase=0)
    assert len(full) == 454 and np.isfinite(full.score[120:]).all()
    cut = 2000
    truncated = sg.MarketPanel(
        symbols=dense.symbols, start=dense.start, valid=dense.valid[:, : cut + 1], funding_rate=dense.funding_rate[:, : cut + 1], open=dense.open[:, : cut + 1],
        high=dense.high[:, : cut + 1], low=dense.low[:, : cut + 1], close=dense.close[:, : cut + 1],
    )
    part = sg.build_signals(market.filter(pl.col("timestamp") <= dense.time_of(cut)), truncated, strategy=strategy, phase=0)
    keep = full.hour_idx <= cut
    assert np.array_equal(part.hour_idx, full.hour_idx[keep])
    for mine, theirs in ((part.score, full.score[keep]), (part.trend, full.trend[keep]), (part.detail, full.detail[keep])):
        assert np.array_equal(np.where(np.isfinite(mine), mine, 0.0), np.where(np.isfinite(theirs), theirs, 0.0)) and np.array_equal(np.isfinite(mine), np.isfinite(theirs))
    assert np.array_equal(part.n_active, full.n_active[keep])
    lag3 = sg.build_signals(market, dense, strategy=strategy, phase=0, fred_lag="t3")  # 合成世界里 T−3 列与 T−2 列是独立的随机游走 → 得分不同
    assert not np.array_equal(np.nan_to_num(lag3.score[120:]), np.nan_to_num(full.score[120:]))
    with pytest.raises(ValueError, match="相位只能"):
        sg.build_signals(market, dense, strategy=strategy, phase=3)
    with pytest.raises(ValueError, match="滞后只能"):
        sg.build_signals(market, dense, strategy=strategy, fred_lag="t1")
    phase4 = sg.build_signals(market, dense, strategy=strategy, phase=4)
    assert np.all(phase4.hour_idx % 24 == 4) and not np.array_equal(np.nan_to_num(phase4.score[120:]), np.nan_to_num(full.score[120:]))


def test_negative_indicator_is_one_minus_percentile() -> None:
    n_days = 130
    hours = pl.datetime_range(START, START + (n_days * 24 - 1) * HOUR, interval="1h", time_zone="UTC", eager=True)
    rising = pl.DataFrame({"timestamp": hours, "vix_chg_20d": np.arange(hours.len(), dtype=float)})
    _, dense = mp.synthetic_world(start=START, end=START + (n_days * 24 - 1) * HOUR)
    strategy = sg.Strategy("t", sg.LIQ_LONG_SHORT, (sg.Indicator("vix_chg_20d", -1.0), sg.Indicator("vix_chg_20d", 1.0)), sg.LS_THRESHOLDS)
    table = sg.build_signals(rising, dense, strategy=strategy, phase=0)
    ok = np.isfinite(table.detail[:, 0])
    assert ok.sum() > 0 and np.allclose(table.detail[ok, 0], 1.0 - table.detail[ok, 1]) and table.detail[ok, 0].max() == pytest.approx(0.0)


def test_sealed_inputs_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "macro.parquet"
    stamps = pl.datetime_range(START, DEV_SEALED_FROM, interval="1h", time_zone="UTC", eager=True).cast(pl.Datetime("ms", "UTC"))
    pl.DataFrame({"timestamp": stamps, "x": 1.0}).write_parquet(path)
    with pytest.raises(ValueError, match=r"Datetime\(ms, UTC\)"):
        pl.DataFrame({"timestamp": stamps.cast(pl.Datetime("us", "UTC")), "x": 1.0}).write_parquet(path)
        sg.load_market_frame(path, sealed_from=DEV_SEALED_FROM)
    pl.DataFrame({"timestamp": stamps, "x": 1.0}).write_parquet(path)
    with pytest.raises(ValueError, match="封存起点之后"):
        sg.load_market_frame(path, sealed_from=DEV_SEALED_FROM)
    with pytest.raises(ValueError, match="sealed_from 必须"):
        sg.load_market_frame(path, sealed_from=DEV_SEALED_FROM + HOUR)
    with pytest.raises(ValueError, match="越过封存起点"):
        sg.load_market_panel(tmp_path, SYMBOLS, start=START, end=DEV_SEALED_FROM, sealed_from=DEV_SEALED_FROM)
    good = pl.DataFrame({"timestamp": pl.datetime_range(START, START + 47 * HOUR, interval="1h", time_zone="UTC", eager=True).cast(pl.Datetime("ms", "UTC")), "x": 1.0})
    good.write_parquet(path)
    assert sg.load_market_frame(path, sealed_from=DEV_SEALED_FROM).height == 48


# --------------------------------------------------------------------------------------
# 一场运行、参照读入与触发判定
# --------------------------------------------------------------------------------------
def test_run_one_identity_tiers_phases_and_fred_sensitivity() -> None:
    market, dense = mp.synthetic_world(start=START, end=START + 599 * HOUR)
    run = mp.run_one(market, dense, mp.STRATEGIES["p29_macro_liq_ls"], bt.TradingRules(), mp.CostParams(), start=START + 120 * HOUR, end=dense.end - HOUR, segments=())
    summary = run["summary"]
    assert list(summary["levels"]) == ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"] and sorted(summary["phases"]) == ["0", "12", "16", "20", "4", "8"]
    assert set(summary["fred_lag"]) == {"t2", "t3"} and summary["has_fred"] is True and summary["identity_error_max"] <= 1e-12
    assert summary["fred_lag"]["t2"] is summary["levels"]["0.0800%"]
    for block in (*summary["levels"].values(), *summary["phases"].values(), *summary["fred_lag"].values()):
        assert block["identity_error"] <= 1e-12 and block["metrics"]["n_days"] == 20 and _same(block["metrics"]["sharpe"], mt.performance_metrics(np.asarray(block["daily_returns"]), 365)["sharpe"])
        assert block["max_target_leverage"] <= 1.0 + 1e-12 and block["max_mtm_leverage"] <= 1.0 + 1e-12
    base = summary["levels"]["0.0800%"]
    assert base["turnover"]["annual_one_way_turnover"] == pytest.approx(base["turnover"]["one_way_traded_multiple"] / 1.0 / (20 / 365.25))
    deriv = mp.run_one(market, dense, mp.STRATEGIES["p29_macro_deriv_curve"], bt.TradingRules(), mp.CostParams(), start=START + 120 * HOUR, end=dense.end - HOUR, segments=())
    assert deriv["summary"]["has_fred"] is False and deriv["summary"]["fred_lag"]["t3"]["daily_returns"] == deriv["summary"]["fred_lag"]["t2"]["daily_returns"]
    assert mr.summary_markdown(summary).count("|") > 50


def fake_summary(sharpe: float, recent: float, stress: float, turnover: float, mdd: float, *, days: list[str], seed: int) -> dict:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.01, len(days))

    def block(value: float) -> dict:
        return {"metrics": {"sharpe": value, "max_drawdown": mdd}, "segments": {"recent_era": {"sharpe": recent}}, "turnover": {"annual_one_way_turnover": turnover}, "daily_dates": days, "daily_returns": returns.tolist()}

    return {"levels": {mp.BASE_TAG: block(sharpe), mp.STRESS_TAG: block(stress)}}


def fake_references(days: list[str]) -> dict:
    rng = np.random.default_rng(3)
    units = {unit: (days, rng.normal(0.0, 0.01, len(days))) for unit in ("g1", "g2", "g3")}
    return {"regime_d": {"path": "x/summary.json", "sha256": "0" * 64, "units": units}, "t3_5y": {"path": "x/daily_nav.csv", "sha256": "1" * 64, "column": "portfolio_0.0800", "dates": days, "returns": rng.normal(0.0, 0.01, len(days)), "sharpe_recomputed": 1.0}}


def test_k_macro29_is_mechanical_and_fails_closed() -> None:
    days = [f"2024-{1 + k // 28:02d}-{1 + k % 28:02d}" for k in range(400)]
    refs = fake_references(days)
    good = fake_summary(1.2, 0.9, 0.8, 12.0, -0.10, days=days, seed=1)
    best = fake_summary(1.4, 1.0, 1.0, 20.0, -0.12, days=days, seed=2)
    slow = fake_summary(0.5, 0.3, 0.4, 60.0, -0.25, days=days, seed=4)
    trigger = mp.build_trigger({"a": good, "b": best, "c": slow}, refs, gate=mp.GATE, log=lambda _: None)
    assert trigger["passed_any"] is True and trigger["macro_best"] == "b" and trigger["runs"]["b"]["n_passed"] == 5
    checks = trigger["runs"]["c"]["checks"]
    assert [checks[key]["passed"] for key in checks] == [False, False, False, False, False, True, True]
    assert trigger["runs"]["c"]["n_passed"] == 1 and trigger["runs"]["c"]["passed"] is False
    assert set(trigger["runs"]["a"]["correlations"]["regime_d"]["by_group"]) == {"g1", "g2", "g3"}
    without_t3 = {"regime_d": refs["regime_d"], "t3_5y": None}
    verdict = mp.evaluate_gate("a", good, mp.correlations(good["levels"][mp.BASE_TAG], without_t3))
    assert verdict["checks"]["5b_abs_corr_t3_5y"]["passed"] is False and verdict["passed"] is False and verdict["n_passed"] == 4
    missing = mp.evaluate_gate("a", {"levels": {}}, mp.correlations({}, refs))
    assert missing["passed"] is False and missing["n_passed"] == 0 and all(item["value"] is None for item in missing["checks"].values())
    markdown = mr.trigger_markdown(trigger)
    assert "`b`" in markdown and "过线" in markdown
    assert_gfm_tables(markdown)  # 表头里的 |ρ| 写成 \|ρ\|，否则 GFM 不认这张表


def test_load_references_gates_and_t3_identity(tmp_path: Path) -> None:
    days = [(date(2021, 3, 1) + timedelta(days=k)).isoformat() for k in range(400)]
    rng = np.random.default_rng(5)
    groups = {unit: {"levels": {mp.BASE_TAG: {"daily_dates": days, "daily_returns": rng.normal(0.0, 0.01, 400).tolist()}}} for unit in ("g1", "g2", "g3")}
    regime = {"window": {"n_folds": 21, "start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00"}, "cost": {"base_tag": mp.BASE_TAG}, "groups": groups, "smoke": False}
    path = tmp_path / "regime.json"
    path.write_text(json.dumps(regime), encoding="utf-8")
    nav = 1.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, 400))
    nav_path = tmp_path / "daily_nav.csv"
    nav_path.write_text("date,portfolio_0.0005,portfolio_0.0008\n" + "\n".join(f"{day},{v * 0.99:.12f},{v:.12f}" for day, v in zip(days, nav, strict=True)) + "\n", encoding="utf-8")
    summary_path = tmp_path / "t3_summary.json"
    returns = nav / np.concatenate(([1.0], nav[:-1])) - 1.0
    summary_path.write_text(json.dumps({"metrics": {"sharpe": mt.performance_metrics(returns, 365)["sharpe"]}}), encoding="utf-8")
    refs = mp.load_references(regime_d_summary=path, t3_nav=nav_path, t3_summary=summary_path)
    assert sorted(refs["regime_d"]["units"]) == ["g1", "g2", "g3"] and np.allclose(refs["t3_5y"]["returns"], returns) and refs["t3_5y"]["column"] == "portfolio_0.0008"
    assert refs["t3_5y"]["sharpe_recomputed"] == pytest.approx(mt.performance_metrics(returns, 365)["sharpe"])
    missing = mp.load_references(regime_d_summary=path, t3_nav=tmp_path / "absent.csv", t3_summary=None)
    assert missing["t3_5y"] is None
    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["window"]["n_folds"] = 12
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="不是 21 折开发窗"):
        mp.load_references(regime_d_summary=path, t3_nav=None, t3_summary=None)
    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["window"]["n_folds"] = 21
    bad["groups"]["g1"]["levels"][mp.BASE_TAG]["daily_dates"][5] = "2021-01-01"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="严格递增"):
        mp.load_references(regime_d_summary=path, t3_nav=None, t3_summary=None)
    summary_path.write_text(json.dumps({"metrics": {"sharpe": 0.5}}), encoding="utf-8")
    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["groups"]["g1"]["levels"][mp.BASE_TAG]["daily_dates"][5] = days[5]
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        mp.load_references(regime_d_summary=path, t3_nav=nav_path, t3_summary=summary_path)


# --------------------------------------------------------------------------------------
# 冒烟：入口脚本在合成行情上端到端跑通
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_smoke_cli_lands_all_runs() -> None:
    code = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase29_macro_timing.py"), "--smoke-test"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO_ROOT, check=False,
    )
    assert code.returncode == 0, code.stderr[-2000:]
    assert "冒烟完成" in code.stdout
    root = REPO_ROOT / "outputs" / "_p29_macro_smoke"
    for run_id in mp.RUN_IDS:
        for name in ("summary.json", "summary.md", "config_snapshot.yaml"):
            assert (root / "reports" / "runs" / run_id / name).exists()
        assert (root / "details" / run_id / "ledger_base.csv").exists()
    assert not (root / "reports" / "trigger.json").exists()  # 合成行情不做触发判定
