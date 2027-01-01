"""【独立 AI 线 · 阶段三十四 Track 1A】因果可执行预算守卫 ``trading.affordability_mode``（docs/PHASE34_REGISTER.md 口径 K34-1 / K34-2）。

覆盖：最小可执行名义公式与离散引擎取整裁决逐笔等价；严格因果参考价（篡改 ``open[i] / close[i]`` 0 变化）；空仓新开跳过 / 反手降级只平旧仓 /
同向碎单加仓抑制（减仓豁免）；任何平仓不拦截；``skip_and_reallocate`` 同侧等比再分配不越 ``max_single_weight``、不溢出对侧；第二遍纯抑制落地；高资金退化
（守卫开关逐字节等价）；守卫关闭零回归；联合层 ``AiLeg`` 透传；格清单与矩阵一致、基准格规则与阶段三十三 ``p33_ai_base_sc`` 逐键相同。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex
from src.indep_ai import order_review as orv
from src.indep_ai import universe as un
from src.joint import quad_pillar as qp

T0 = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
HOUR = dt.timedelta(hours=1)
COST = bt.CostSpec(0.0008, 0.0008)
BTC, ETH, AAA, BBB, CCC = "BTC/USDT:USDT", "ETH/USDT:USDT", "AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT"
PRICES = {BTC: 100_000.0, ETH: 2_000.0, AAA: 10.0, BBB: 10.0, CCC: 10.0}
MAPPED = {"signal_mode": bt.CS_DEMEAN, "weight_state_mode": bt.MTM, "decision_hours": 24}
SIGMA_WIDE = 0.30  # base_weight = 0.15 / sqrt(365) / (0.30 × sqrt(6)) ≈ 0.01069：$1k 下 BTC 10.69 U < 100 U、ETH 10.69 U < 20 U、山寨 10.69 U ≥ 5 U


def base_sigma(weight: float, rules: bt.TradingRules) -> float:
    """让 ``base_weight`` 恰好等于 ``weight`` 的日波动（``weight`` 低于单币上限时）。"""
    return (rules.target_vol_ann / math.sqrt(365.0)) / (weight * math.sqrt(rules.n_eff))


def dense_panel(n_hours: int, *, prices: dict[str, float] | None = None, missing: set[tuple[str, int]] = frozenset()) -> un.DensePanel:
    """价格恒定的 1H 稠密面板（``missing`` 里的 (合约, 小时) 缺线）。"""
    prices = PRICES if prices is None else prices
    symbols = tuple(sorted(prices))
    shape = (len(symbols), n_hours)
    close = np.tile(np.array([prices[s] for s in symbols], dtype=np.float64)[:, None], (1, n_hours))
    valid = np.ones(shape, dtype=bool)
    for symbol, hour in missing:
        valid[symbols.index(symbol), hour] = False
    fill = np.full(shape, np.nan)
    arrays = {name: np.where(valid, close, np.nan) for name in ("open", "high", "low", "close")}
    arrays["high"] = np.where(valid, close * 1.0005, np.nan)
    arrays["low"] = np.where(valid, close * 0.9995, np.nan)
    return un.DensePanel(
        symbols=symbols, start=T0, valid=valid, **arrays, quote_volume=np.where(valid, 1e6, fill), taker_buy_quote_volume=np.where(valid, 5e5, fill),
        funding_rate=np.zeros(shape),
    )


WARM = 2  # 面板起点预热 2 天：第一个决策点（第 WARM 天 00:00）之前有严格更早的有效收盘价


def preds(dense: un.DensePanel, scores: dict[int, dict[str, tuple[float, float]]]) -> bt.Predictions:
    """``scores[天数][合约] = (y_hat, sigma_day)``（UTC 00 决策；天数从回放起点算）。"""
    hours, names, values, sigmas = [], [], [], []
    for day, part in scores.items():
        for symbol, (value, sigma) in part.items():
            hours.append(24 * (day + WARM))
            names.append(dense.index_of(symbol))
            values.append(value)
            sigmas.append(sigma)
    return bt.Predictions(np.array(hours, dtype=np.int64), np.array(names, dtype=np.int64), np.array(values, dtype=np.float64), np.array(sigmas, dtype=np.float64))


def rules_for(capital: float = 1000.0, mode: str | None = None, profile: str | None = "binance_usdm", **switches) -> bt.TradingRules:
    """统一 P0 执行基线 + 阶段十映射 + 逐币档案 + 守卫模式。"""
    return bt.TradingRules(
        deadband_post_scale=True, order_risk_review=True, order_review_conservative=True, initial_equity=capital, **MAPPED,
        exchange_filter_profile=profile, affordability_mode=mode, **switches,
    )


def run(dense: un.DensePanel, predictions: bt.Predictions, rules: bt.TradingRules, *, days: int | None = None) -> bt.BacktestResult:
    symbols = list(dense.symbols)
    pools = {T0: symbols, T0 + 32 * 24 * HOUR: symbols}
    start = T0 + 24 * WARM * HOUR
    end = dense.time_of(24 * (WARM + (days or dense.n_hours // 24 - WARM)) - 1)
    return bt.run_backtest(dense, pools, predictions, rules, COST, start=start, end=end)


def decision_time(day: int) -> dt.datetime:
    return T0 + 24 * (day + WARM) * HOUR


def fills_of(result: bt.BacktestResult, symbol: str) -> pl.DataFrame:
    return result.fills.filter(pl.col("symbol") == symbol).select("time", "kind", "qty_delta", "notional")


def guard_of(result: bt.BacktestResult) -> dict:
    assert result.affordability is not None
    return {key: value for key, value in result.affordability.items() if key != "events"}


def assert_same(a: bt.BacktestResult, b: bt.BacktestResult) -> None:
    assert a.ledger.equals(b.ledger) and a.fills.equals(b.fills)
    assert a.counts == b.counts and a.pnl == b.pnl and np.array_equal(a.equity, b.equity)


# ======================================================================================
# 一、纯函数：最小可执行名义、严格因果参考价、裁决与再分配
# ======================================================================================
def test_floor_is_the_exact_treshold_of_the_discrete_engine():
    """请求名义 ≥ M 恰好可成交、< M 恰好被拒——与 DiscreteExecution 新增风险向零取整后 ``|qty| × 校验价 < min_notional 即拒单`` 逐笔等价。"""
    rng = np.random.default_rng(34)
    for min_notional, step in ((100.0, 0.001), (20.0, 0.001), (5.0, 0.1), (5.0, 1.0), (5.0, None), (10.0, 0.01)):
        for price in np.concatenate(([50_000.0, 97_000.0, 1234.5, 0.5, 1e6], rng.uniform(0.3, 200_000.0, size=12))):
            floor = bt.affordability_floor(min_notional, step, float(price))
            assert floor >= min_notional - 1e-9
            for quantity in np.concatenate(([floor / price], rng.uniform(0.0, 4.0 * floor / price, size=40))):
                rounded = ex.round_step(float(quantity), step, toward_zero=True)
                passes = ex.notional_of(rounded, price) >= min_notional
                assert passes == (ex.notional_of(quantity, price) >= floor), (min_notional, step, price, quantity)
    assert bt.affordability_floor(100.0, 0.001, 0.0) == 100.0 and bt.affordability_floor(100.0, None, 1e9) == 100.0
    assert math.isnan(bt.affordability_floor(5.0, 0.1, float("nan"))) is False and bt.affordability_floor(5.0, 0.1, float("nan")) == 5.0


def test_last_valid_close_before_is_strictly_causal():
    dense = dense_panel(72, missing={(BTC, 23), (BTC, 22)})
    j = dense.index_of(BTC)
    assert bt.last_valid_close_before(dense, j, 24) == pytest.approx(100_000.0)  # 22 / 23 缺线 → 退到 21
    dense.close[j, 21] = 99_000.0
    assert bt.last_valid_close_before(dense, j, 24) == pytest.approx(99_000.0)
    dense.close[j, 24] = 1.0  # 篡改决策时刻自己与之后的 K 线：0 变化
    dense.open[j, 24] = 7.0
    assert bt.last_valid_close_before(dense, j, 24) == pytest.approx(99_000.0)
    dense.valid[j, :24] = False  # 窗口里没有有效 K 线 → 无法判定
    dense._cum_valid = None
    assert bt.last_valid_close_before(dense, j, 24) is None and bt.last_valid_close_before(dense, j, 0) is None


def test_judgement_only_touches_open_reverse_resize():
    kinds = {0: bt.OPEN, 1: bt.REVERSE, 2: bt.RESIZE, 3: bt.EXIT, 4: bt.EXIT_POOL, 5: bt.HOLD, 6: bt.STAY, 7: bt.KEPT}
    final_1 = {0: 0.05, 1: -0.05, 2: 0.10, 3: 0.0, 4: 0.0, 5: 0.08, 6: 0.0, 7: 0.08}
    book = {2: 0.09, 5: 0.08, 7: 0.08}
    floors = {0: 100.0, 1: 100.0, 2: 20.0, 3: 5.0, 4: 5.0, 5: 5.0, 6: 5.0, 7: 5.0}
    out = bt.affordability_judgement(kinds, final_1, book, floors, 1000.0)
    assert set(out) == {0, 1, 2} and out[0] == 50.0 and out[1] == 50.0 and out[2] == pytest.approx(10.0)  # open 50 U < 100、reverse 新腿 50 U < 100、resize 差额 10 U < 20；平仓 / hold / stay / kept 不判
    assert bt.affordability_judgement(kinds, final_1, book, {0: 50.0}, 1000.0) == {}  # 50 U 恰好等于门槛：可成交，不判
    assert bt.affordability_judgement(kinds, final_1, book, {}, 1000.0) == {}  # 无法判定（没有参考价）的合约不在 floors 里：保持原流程
    assert 2 not in bt.affordability_judgement(kinds, {**final_1, 2: 0.10}, {**book, 2: 0.08}, {2: 20.0}, 1000.0)  # 差额 20 U 恰可成交


def test_reallocate_is_proportional_same_side_and_capped():
    initial = {0: 0.0, 1: 0.01069, 2: 0.01069, 3: -0.01069, 4: -0.01069}  # 0 已被跳过（多头），1 / 2 多头幸存，3 / 4 空头
    kinds = {0: bt.STAY, 1: bt.OPEN, 2: bt.OPEN, 3: bt.OPEN, 4: bt.OPEN}
    added = bt.reallocate_budget(initial, kinds, budget_long=0.02138, budget_short=0.0, max_single_weight=0.15)
    assert added == {1: pytest.approx(0.01069), 2: pytest.approx(0.01069)}  # 按比例：1 与 2 等权 → 各一半
    assert initial[3] == pytest.approx(-0.01069) and initial[4] == pytest.approx(-0.01069)  # 不溢出到对侧
    initial = {1: 0.01069, 2: 0.01069, 3: -0.01069}
    kinds = {1: bt.OPEN, 2: bt.OPEN, 3: bt.OPEN}
    added = bt.reallocate_budget(initial, kinds, budget_long=0.02138, budget_short=0.0, max_single_weight=0.015)
    assert added == {1: pytest.approx(0.00431), 2: pytest.approx(0.00431)}  # 逐币硬截顶 0.015：多出部分不再分给任何合约
    assert initial[1] == pytest.approx(0.015) and initial[2] == pytest.approx(0.015)
    assert bt.reallocate_budget({0: 0.0, 3: -0.01069}, {0: bt.STAY, 3: bt.OPEN}, 0.01069, 0.0, 0.15) == {}  # 该侧无活跃幸存币 → 不分配
    assert bt.reallocate_budget({1: 0.01069}, {1: bt.EXIT}, 0.01069, 0.0, 0.15) == {}  # exit 不在活跃集合


def test_rules_validation_and_fingerprint_key():
    assert bt.TradingRules().affordability_mode is None and not bt.TradingRules().phase34_afford
    with pytest.raises(ValueError, match="affordability_mode 只能是"):
        bt.TradingRules(**MAPPED, affordability_mode="bogus")
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(affordability_mode=bt.AFFORD_SKIP, exchange_filter_profile="binance_usdm")
    with pytest.raises(ValueError, match="空开关拒绝装载"):
        bt.TradingRules(**MAPPED, affordability_mode=bt.AFFORD_SKIP)
    with pytest.raises(ValueError, match="不与 phase_budget"):
        bt.TradingRules(**MAPPED, affordability_mode=bt.AFFORD_SKIP, exchange_filter_profile="binance_usdm", phase_budget=(0, 4, 8, 12, 16, 20))
    assert bt.TradingRules(**MAPPED, affordability_mode=bt.AFFORD_SKIP, min_notional=5.0).phase34_afford  # 全局 min_notional 也可以
    assert "affordability_mode" not in ce._rules_dict(rules_for()) and ce._rules_dict(rules_for(mode=bt.AFFORD_SKIP))["affordability_mode"] == bt.AFFORD_SKIP
    assert bt.PHASE34_TRADING_KEYS == ("affordability_mode",) and list(bt.TradingRules.__dataclass_fields__).index("affordability_mode") < list(bt.TradingRules.__dataclass_fields__).index("exchange_filter_profile")


# ======================================================================================
# 二、端到端：跳过 / 降级 / 抑制 / 不拦平仓 / 再分配 / 高资金退化 / 关闭零回归
# ======================================================================================
def test_skip_unaffordable_open_then_btc_recovers_at_high_capital():
    dense = dense_panel(24 * (WARM + 2))
    scores = {0: {BTC: (0.014, SIGMA_WIDE), ETH: (0.010, SIGMA_WIDE), AAA: (0.004, SIGMA_WIDE), BBB: (-0.012, SIGMA_WIDE), CCC: (-0.016, SIGMA_WIDE)}}
    predictions = preds(dense, scores)
    small = run(dense, predictions, rules_for(1000.0, bt.AFFORD_SKIP), days=1)
    guard = guard_of(small)
    assert guard["counts"]["n_skip_open"] == 2 and guard["by_symbol"]["BTC"]["afford_stay"] == 1 and guard["by_symbol"]["ETH"]["afford_stay"] == 1
    assert guard["by_symbol"]["other"] == {} and guard["counts"]["n_degrade_reverse"] == 0
    assert fills_of(small, BTC).is_empty() and fills_of(small, ETH).is_empty()
    assert fills_of(small, AAA).height == 1 and fills_of(small, BBB).height == 1 and fills_of(small, CCC).height == 1  # 山寨 ≥ 5 U 照常成交
    assert small.execution["counts"]["n_rejected_min_notional"] == 0 and small.execution["counts"]["rejected_notional"] == 0.0  # 守卫先于撮合：不再有被拒单
    assert all(int(item["residual_hours"]) == 0 for item in small.execution["by_symbol"].values())
    evaluated = bt.evaluate(small, btc_ret={})
    assert evaluated["affordability_guard"]["counts"]["n_skip_open"] == 2 and "affordability_events" not in evaluated
    # 同一份预测、$10k：BTC 10.69% × 10,000 = 106.9 U ≥ 100 U 自动恢复成交，守卫零跳过
    big = run(dense, predictions, rules_for(10_000.0, bt.AFFORD_SKIP), days=1)
    assert guard_of(big)["counts"] == dict.fromkeys(bt.AFFORD_COUNT_KEYS, 0) and fills_of(big, BTC).height == 1 and fills_of(big, ETH).height == 1
    assert fills_of(big, BTC)["notional"][0] == pytest.approx(100.0)  # 0.001 步长向零取整：0.001069 → 0.001


def test_reallocate_gives_skipped_budget_to_same_side_survivors_only():
    dense = dense_panel(24 * (WARM + 2))
    scores = {0: {BTC: (0.014, SIGMA_WIDE), ETH: (0.010, SIGMA_WIDE), AAA: (0.004, SIGMA_WIDE), BBB: (-0.012, SIGMA_WIDE), CCC: (-0.016, SIGMA_WIDE)}}
    predictions = preds(dense, scores)
    skip = run(dense, predictions, rules_for(1000.0, bt.AFFORD_SKIP), days=1)
    realloc = run(dense, predictions, rules_for(1000.0, bt.AFFORD_REALLOC), days=1)
    guard = guard_of(realloc)
    assert guard["counts"]["n_skip_open"] == 2 and guard["reallocated_notional"] == pytest.approx(2 * 0.01069 * 1000.0, rel=1e-3)
    assert fills_of(realloc, BTC).is_empty() and fills_of(realloc, ETH).is_empty()
    # 多头幸存币 AAA 拿到全部多头预算（≈ 21.4 U）：成交名义 ≈ 10.7 + 21.4；空头 BBB / CCC 与 skip 模式逐笔相同（不溢出到对侧）
    assert fills_of(skip, AAA)["notional"][0] == pytest.approx(10.69, abs=0.2)
    assert fills_of(realloc, AAA)["notional"][0] == pytest.approx(3 * 10.69, abs=0.3)
    assert fills_of(realloc, BBB).equals(fills_of(skip, BBB)) and fills_of(realloc, CCC).equals(fills_of(skip, CCC))
    events = realloc.affordability["events"]
    assert set(events["action"].to_list()) == {"afford_stay", "afford_reallocate"} and events.filter(pl.col("action") == "afford_reallocate")["symbol"].to_list() == [AAA]
    # 逐币硬截顶：max_single_weight = 0.015 时 AAA 只拿到 0.015 − 0.01069，多出部分不分配
    capped = run(dense, predictions, rules_for(1000.0, bt.AFFORD_REALLOC, max_single_weight=0.015), days=1)
    assert fills_of(capped, AAA)["notional"][0] == pytest.approx(15.0, abs=0.2)
    assert guard_of(capped)["reallocated_notional"] == pytest.approx(0.015 * 1000.0 - 10.69, abs=0.05)


def test_reverse_degrades_to_exit_and_never_blocks_closing():
    dense = dense_panel(24 * (WARM + 3))
    heavy = base_sigma(0.10, rules_for())
    # 第 0 天：BTC 以 0.10（100 U）开多、AAA 开空；第 1 天：BTC 反向信号但新腿只有 10.69 U < 100 U → 降级为只平旧仓；AAA 反手（10.69 U ≥ 5 U）照常
    scores = {0: {BTC: (0.02, heavy), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (-0.01, SIGMA_WIDE), AAA: (0.01, SIGMA_WIDE)}}
    off = run(dense, preds(dense, scores), rules_for(1000.0, None), days=2)
    on = run(dense, preds(dense, scores), rules_for(1000.0, bt.AFFORD_SKIP), days=2)
    assert guard_of(on)["counts"]["n_degrade_reverse"] == 1 and guard_of(on)["by_symbol"]["BTC"]["afford_exit"] == 1
    btc = fills_of(on, BTC)
    assert btc["kind"].to_list() == ["open", "exit"] and btc["qty_delta"].to_list() == [pytest.approx(0.001), pytest.approx(-0.001)]
    assert fills_of(on, BTC)["time"].to_list()[1] == decision_time(1)
    assert fills_of(on, AAA).equals(fills_of(off, AAA))  # 可成交的反手不受影响
    # 对照：守卫关闭时 BTC 的反手新腿 10.69 U 被最小名义拒掉、只成交平旧（exit_flip）——结果同样是只平旧仓，但走的是拒单而不是事前跳过
    assert fills_of(off, BTC)["kind"].to_list() == ["open", "exit_flip"] and off.execution["counts"]["n_rounded_to_zero"] == 1  # 10.69 U / 0.001 步长舍到 0
    assert on.execution["counts"]["n_rounded_to_zero"] == 0 and on.execution["counts"]["n_rejected_min_notional"] == 0
    # 任何平仓不拦截：持仓信号落到平仓区（|score| < exit_thresh）→ exit 照常成交
    flat = run(dense, preds(dense, {0: {BTC: (0.02, heavy), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (0.0, SIGMA_WIDE), AAA: (0.0, SIGMA_WIDE)}}), rules_for(1000.0, bt.AFFORD_SKIP), days=2)
    assert fills_of(flat, BTC)["kind"].to_list() == ["open", "exit"] and guard_of(flat)["counts"]["n_skip_open"] == 0


def test_resize_below_floor_is_suppressed_to_hold():
    """同向**加仓**的差额低于门槛抑制为 hold；同向**减仓**在 ``reduce_exempt`` 下豁免（返工 P0-1：守卫与交易所同一口径，不再拦减仓）。"""
    dense = dense_panel(24 * (WARM + 3))
    rules = rules_for(1000.0, bt.AFFORD_SKIP, rebalance_deadband=0.005)
    sigma_100, sigma_110, sigma_90 = base_sigma(0.10, rules), base_sigma(0.11, rules), base_sigma(0.09, rules)
    # 第 0 天 ETH 以 0.10（100 U）开多；第 1 天同向加仓到 0.11 → 差额 10 U < 20 U（> 死区 5 U）→ 抑制为 hold，不发指令
    scores = {0: {ETH: (0.02, sigma_100), AAA: (-0.02, SIGMA_WIDE)}, 1: {ETH: (0.01, sigma_110), AAA: (-0.01, SIGMA_WIDE)}}
    on = run(dense, preds(dense, scores), rules, days=2)
    assert guard_of(on)["counts"]["n_skip_resize"] == 1 and fills_of(on, ETH)["kind"].to_list() == ["open"] and on.execution["counts"]["n_rejected_min_notional"] == 0
    off = run(dense, preds(dense, scores), dataclasses.replace(rules, affordability_mode=None), days=2)
    assert fills_of(off, ETH)["kind"].to_list() == ["open"] and off.execution["by_symbol"][ETH]["n_rejected_min_notional"] == 1  # 守卫关闭：10 U 的加仓被交易所拒掉
    # 同向减仓到 0.09：差额同样低于门槛，但 reduce_exempt 下交易所不拒 → 守卫放行，与守卫关闭逐笔相同（只减仓豁免：≈ 10 U 的减仓离零取整到 0.006）
    reducing = {0: {ETH: (0.02, sigma_100), AAA: (-0.02, SIGMA_WIDE)}, 1: {ETH: (0.01, sigma_90), AAA: (-0.01, SIGMA_WIDE)}}
    kept = run(dense, preds(dense, reducing), rules, days=2)
    plain = run(dense, preds(dense, reducing), dataclasses.replace(rules, affordability_mode=None), days=2)
    assert guard_of(kept)["counts"]["n_skip_resize"] == 0 and fills_of(kept, ETH).equals(fills_of(plain, ETH)) and fills_of(kept, ETH)["notional"].to_list()[1] == pytest.approx(-12.0, abs=0.5)
    # 不豁免的严格最小名义下减仓同样会被交易所拒掉 → 守卫照判（与 DiscreteExecution 一致）
    strict = run(dense, preds(dense, reducing), dataclasses.replace(rules, min_notional=5.0, reduce_exempt=False, min_notional_strict=True), days=2)
    assert guard_of(strict)["counts"]["n_skip_resize"] == 1 and fills_of(strict, ETH)["kind"].to_list() == ["open"]


def test_second_pass_suppression_after_net_cap_compression():
    """第二遍经 net_cap 压缩后仍跌破门槛的 open / reverse / resize：一次纯抑制落地（直接驱动守卫对象，不造替身）。"""
    dense = dense_panel(24 * (WARM + 1))
    guard = bt._AffordGuard(rules_for(1000.0, bt.AFFORD_REALLOC), dense)
    j_btc, j_eth, j_aaa = (dense.index_of(s) for s in (BTC, ETH, AAA))
    initial = {j_btc: 0.01069, j_aaa: -0.01069}
    kinds = {j_btc: bt.OPEN, j_aaa: bt.OPEN}
    guard.judge(24, initial, kinds, {}, {j_btc: 0.01069, j_aaa: -0.01069}, 1000.0, {})
    assert initial == {j_btc: 0.0, j_aaa: -0.01069} and kinds[j_btc] == bt.STAY and guard.counts["n_skip_open"] == 1
    final = {j_eth: 0.015, j_aaa: -0.01069, j_btc: 0.0}  # 第二遍：ETH 被 net_cap 压到 15 U < 20 U；AAA 10.69 ≥ 5 可成交
    kinds = {j_eth: bt.OPEN, j_aaa: bt.OPEN, j_btc: bt.STAY}
    info = {"gross_after": 0.02569, "net_after": 0.00431}
    filter_action: dict = {}
    guard.settle(24, final, kinds, {}, 1000.0, info, filter_action)
    assert final[j_eth] == 0.0 and kinds[j_eth] == bt.STAY and filter_action[j_eth] == bt.AFFORD_STAY_LATE
    assert guard.counts["n_late_suppress"] == 1 and guard.counts["n_skip_open"] == 2 and final[j_aaa] == pytest.approx(-0.01069)
    assert info["gross_after"] == pytest.approx(0.01069) and info["net_after"] == pytest.approx(-0.01069)
    assert guard.summary()["counts"]["n_late_suppress"] == 1


def test_high_capital_guard_is_byte_identical_to_guard_off():
    """资金充足时守卫退化为恒等：$10k 上 skip / reallocate 两种模式都与守卫关闭逐字节相同。"""
    dense = dense_panel(24 * (WARM + 7))
    rng = np.random.default_rng(3)
    scores = {day: {s: (float(v), SIGMA_WIDE) for s, v in zip((BTC, ETH, AAA, BBB, CCC), rng.normal(0.0, 0.01, 5), strict=True)} for day in range(6)}
    predictions = preds(dense, scores)
    base = run(dense, predictions, rules_for(10_000.0, None))
    for mode in bt.AFFORDABILITY_MODES:
        other = run(dense, predictions, rules_for(10_000.0, mode))
        assert_same(base, other)
        assert other.affordability["events"].is_empty() and other.affordability["counts"] == dict.fromkeys(bt.AFFORD_COUNT_KEYS, 0)
    # 守卫关闭：结果里没有守卫登记（零回归）
    assert base.affordability is None and "affordability_guard" not in bt.evaluate(base, btc_ret={}, with_series=True)


def test_guard_is_strictly_causal_end_to_end():
    """篡改决策时刻及之后的 K 线（open[i] / close[i] 与更晚）：该决策点的守卫裁决与成交 0 变化；之后的决策点才可能变化。"""
    dense = dense_panel(24 * (WARM + 4))
    scores = {0: {BTC: (0.02, SIGMA_WIDE), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (0.01, SIGMA_WIDE), AAA: (-0.01, SIGMA_WIDE)}, 2: {BTC: (0.01, SIGMA_WIDE), AAA: (-0.01, SIGMA_WIDE)}}
    predictions = preds(dense, scores)
    base = run(dense, predictions, rules_for(1000.0, bt.AFFORD_SKIP), days=3)
    tampered = dense_panel(24 * (WARM + 4))
    j = tampered.index_of(BTC)
    first = 24 * (WARM + 1)  # 第 1 天的决策时刻：从它起 close 全部改写（它自己的 open 保持不变，这一小时的撮合数量才可比）
    tampered.close[j, first:] = 60_000.0
    tampered.open[j, first + 1:] = 60_000.0
    other = run(tampered, predictions, rules_for(1000.0, bt.AFFORD_SKIP), days=3)
    pick = lambda frame: frame.filter(pl.col("hour_idx") <= first)  # noqa: E731  # 参考价读的是 ≤ i − 1：决策时刻（含）之前的事件逐位相同
    assert pick(base.affordability["events"]).equals(pick(other.affordability["events"]))
    until = decision_time(1)
    assert fills_of(base, BTC).filter(pl.col("time") <= until).equals(fills_of(other, BTC).filter(pl.col("time") <= until))
    assert base.fills.filter(pl.col("time") <= until).equals(other.fills.filter(pl.col("time") <= until))
    # 第 2 天的决策读到被改写的 close = 60,000：BTC 的最小可执行名义从 100 U 变成 120 U——篡改确实进了之后的决策
    later = other.affordability["events"].filter(pl.col("hour_idx") == 24 * (WARM + 2))
    assert later.height == 1 and later["min_notional_eff"][0] == pytest.approx(120.0)


# ======================================================================================
# 三、联合层透传
# ======================================================================================
def test_joint_ai_leg_passes_the_guard_through_with_the_same_engine():
    dense = dense_panel(24 * (WARM + 3))
    scores = {0: {BTC: (0.014, SIGMA_WIDE), ETH: (0.010, SIGMA_WIDE), AAA: (0.004, SIGMA_WIDE), BBB: (-0.012, SIGMA_WIDE), CCC: (-0.016, SIGMA_WIDE)}}
    predictions = preds(dense, scores)
    symbols = list(dense.symbols)
    for mode, expected in ((None, None), (bt.AFFORD_SKIP, 2), (bt.AFFORD_REALLOC, 2)):
        leg = qp.AiLeg(dense, {T0: symbols}, predictions, rules_for(1000.0, mode), COST)
        assert (leg.afford is None) == (mode is None)
        for hour in range(0, 24 * (WARM + 1)):
            t = T0 + hour * HOUR
            leg.on_hour_begin(t, hour)
            leg.on_decided(t, hour)
            leg.on_open_reduce(t, hour)
            leg.on_open_increase(t, hour)
            leg.on_settled(t, hour)
            leg.on_hour_end(t, hour)
        block = leg.execution_block()
        btc_filled = any(row[1] == BTC for row in leg.fill_rows)
        if mode is None:
            assert block["affordability_guard"] is None and leg.affordability_events() == [] and not btc_filled
            assert block["counts"]["n_rejected_min_notional"] + block["counts"]["n_rounded_to_zero"] == 2  # 守卫关闭：BTC（舍到 0）/ ETH（最小名义）由离散引擎事后拒掉，不是事前跳过
        else:
            skipped = [row for row in leg.affordability_events() if row[2] != "afford_reallocate"]
            assert block["affordability_guard"]["counts"]["n_skip_open"] == expected and len(skipped) == expected
            assert len(leg.affordability_events()) == expected + (1 if mode == bt.AFFORD_REALLOC else 0)  # reallocate 模式另有一行再分配事件（AAA）
            assert block["affordability_guard"]["by_symbol"]["BTC"]["afford_stay"] == 1 and not btc_filled
    leg = qp.AiLeg(dense, {T0: symbols}, predictions, rules_for(10_000.0, bt.AFFORD_SKIP), COST)
    for hour in range(0, 24 * (WARM + 1)):
        t = T0 + hour * HOUR
        leg.on_hour_begin(t, hour)
        leg.on_decided(t, hour)
        leg.on_open_reduce(t, hour)
        leg.on_open_increase(t, hour)
        leg.on_settled(t, hour)
        leg.on_hour_end(t, hour)
    assert leg.execution_block()["affordability_guard"]["counts"]["n_skip_open"] == 0 and any(row[1] == BTC for row in leg.fill_rows)


# ======================================================================================
# 四、格清单与矩阵一致；基准格规则与阶段三十三 p33_ai_base_sc 逐键相同
# ======================================================================================
def test_cells_match_the_matrix_and_base_rules_equal_phase33():
    matrix = yaml.safe_load((REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8"))
    spec = matrix["track1_smallcap_exec"]["ai_cells"]
    cells = {cell.id: cell for cell in ce.p34_cells() if cell.track == "exec"}
    assert set(cells) == {item["id"] for item in spec} and len(spec) == 5
    for item in spec:
        cell = cells[item["id"]]
        assert cell.affordability_mode == item["affordability_mode"] and cell.exclude_top_adv_k == item["exclude_top_adv_k"]
        assert cell.regime == "defensive" and cell.resize_fraction == item["resize_fraction"]
        assert cell.capitals == tuple(item["capitals"]) and cell.u10_capitals == tuple(item["u10_capitals"])
        if item.get("asymmetric_resize"):
            assert (cell.open_fraction, cell.resize_reduce_fraction) == (item["open_fraction"], item["resize_fraction"])
        else:
            assert cell.open_fraction is None and cell.resize_reduce_fraction is None
        assert {capital for capital, profile in cell.constrained if profile == "binance_usdm"} == set(item["capitals"])
        assert {capital for capital, profile in cell.constrained if profile == "binance_usdm_u10"} == set(item["u10_capitals"])
        assert cell.tiers == tuple(matrix["track1_smallcap_exec"]["tiers"])
    blends = matrix["track2_orth_arch"]["derived_blend_cells"]
    orth = {cell.id: cell for cell in ce.p34_cells() if cell.track == "orth"}
    assert set(orth) == {item["id"] for item in blends["cells"]}
    for item in blends["cells"]:
        assert orth[item["id"]].sources == tuple((run, weight) for run, weight in item["sources"]) and orth[item["id"]].gate_branch == item["gate_branch"]
        assert orth[item["id"]].capitals == tuple(blends["capitals"]) and orth[item["id"]].affordability_mode is None
        # 登记解释 5.3：受限资金档 = 矩阵登记的两档；连续数量另带分支 A ③ 判定要读的 0.15% 压力档（阈值 1.4624 = REGIME_D 的连续 0.15% 中位）
        assert orth[item["id"]].tiers == tuple(blends["tiers"]) and ce.p34_cont_tiers(orth[item["id"]]) == ("0.0800%", "0.1500%", "maker_002")
        assert matrix["track2_orth_arch"]["gates"]["K_ORTH34_BRANCH_A"]["utc00_15_min"] == 1.4624 and set(ce.p34_cont_tiers(orth[item["id"]])) >= set(blends["tiers"])
    assert all(ce.p34_cont_tiers(cell) == cell.tiers for cell in cells.values())  # exec 格连续与受限同一套费率档（已落盘的五格汇总结构不变）
    base = ce.p34_rules(REPO_ROOT, ce.p34_find_cell("p34_exec_base"))
    assert base == ce.p33_rules(REPO_ROOT, ce.p33_find_cell("p33_ai_base_sc")) and base.affordability_mode is None
    sifo = ce.p34_rules(REPO_ROOT, ce.p34_find_cell("p34_exec_sifo_skip_u"))
    assert (sifo.open_fraction, sifo.resize_fraction, sifo.resize_reduce_fraction) == (0.5, 0.5, 0.5)
    constrained = ce.p34_constrained_rules(base, ce.p34_find_cell("p34_exec_skip_u"), 1000, "binance_usdm_u10")
    assert (constrained.initial_equity, constrained.exchange_filter_profile, constrained.affordability_mode) == (1000.0, "binance_usdm_u10", bt.AFFORD_SKIP)
    assert ce.p34_constrained_rules(base, ce.p34_find_cell("p34_exec_base"), 2000, "binance_usdm") == dataclasses.replace(
        ce.p33_rules(REPO_ROOT, ce.p33_find_cell("p33_ai_base_sc")), initial_equity=2000.0, exchange_filter_profile="binance_usdm"
    )
    with pytest.raises(KeyError):
        ce.p34_find_cell("p34_exec_nope")


def test_run_cell_refuses_inconsistent_plan_and_landed_cells(tmp_path: Path):
    """故障注入：受限档缺逐币统计时残仓小时拒绝默认填 0；已落盘的格 write_cell_atomic 拒绝覆写。"""
    with pytest.raises(ValueError, match="没有逐币统计"):
        ce.p34_residual_hours({"by_symbol": None})
    root = tmp_path
    cell = ce.p34_find_cell("p34_exec_base")
    runs, detail = root / cell.directory / cell.id, root / cell.detail_dir / cell.id
    summary = {"cell": cell.id, "track": "exec", "label": "x", "prediction_run": "p", "rules_source": "r", "primary_tag": "0.0800%", "path_switch": {}, "window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00", "n_days": 1918, "n_folds": 21}, "sources": None, "constrained_plan": [], "elapsed_sec": 1.0, "groups": {}, "constrained": {}}
    ce.write_cell_atomic(root, runs, detail, summary, {"fills_g1": pl.DataFrame({"a": [1]})}, "# x\n", "cell: {}\n")
    assert ce.cell_state(runs)["state"] == ce.STATE_COMPLETED
    with pytest.raises(FileExistsError):
        ce.write_cell_atomic(root, runs, detail, summary, {"fills_g1": pl.DataFrame({"a": [1]})}, "# x\n", "cell: {}\n")
    landed = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    assert set(landed["details"]) == {"fills_g1.csv"} and landed["detail_dir"] == cell.detail_dir + "/" + cell.id


# ======================================================================================
# 五、横向对比模块（Track 1）：联合矩阵核验的故障注入、逐位门禁记录、Gate 文本与 CLI 范围
# ======================================================================================
from src.joint import compare_p32 as cp32  # noqa: E402
from src.joint import compare_p33 as cp33  # noqa: E402
from src.joint import compare_p34 as cp34  # noqa: E402

AFFORD_REALLOC, AFFORD_SKIP = bt.AFFORD_REALLOC, bt.AFFORD_SKIP


def _joint_record(rid: str, window: str, capital: int, profile: str, mode: str | None, *, sharpe: float = 1.5, rejected: float = 0.01, residual: float = 100.0,
                  carry_pnl: float = 0.0, identity: float = 1e-12) -> dict:
    """一场联合矩阵记录的合成版（键位与 quad_pipeline 落盘的 exec_matrix.json 相同；日历取登记日历）。"""
    days = cp32.expected_calendar("recent" if window == "recent" else "full")
    audit = {"conservative_equity": {"identity_error": identity, "removed_cumulative_end": 1.0, "removed_net_pnl": 1.0}, "ai": {"total": {"residual_hours": residual}}}
    execution = {"requested_notional": 1000.0, "rejected_notional": 1000.0 * rejected, "affordability_guard": {"mode": mode, "counts": {"n_skip_open": 1}} if mode else None}
    block = {"sharpe": sharpe, "max_drawdown": -0.11, "ann_return": 0.2, "carry_pnl": carry_pnl, "min_margin_ratio": 0.5, "deleverage_n_triggers": 0, "daily_dates": list(days),
             "daily_returns": [0.001] * len(days), "filter_audit": audit, "ai_execution": execution}
    vip0 = {"metrics": {"sharpe": sharpe, "max_drawdown": -0.11}, "account": {"min_margin_ratio": 0.5, "deleverage_n_triggers": 0}, "carry_pnl": carry_pnl, "daily_dates": list(days),
            "daily_returns": [0.001] * len(days), "filter_audit": audit, "ai_execution": execution}
    return {"id": rid, "window": window, "strategy": "perp", "capital": capital, "profile": profile, "mode": mode, "role": "primary", "carry_enabled": False, "right_boundary": "2026-05-31",
            "groups": {g: {"levels": {"0.0800%": block, "maker": block}} for g in cp34.GROUPS}, "vip0_maker": {g: vip0 for g in cp34.GROUPS}}


def _t2c_grid() -> list[dict]:
    return [{"id": f"{cp34.T2C_RUN_PREFIX}{w}_perp_k{c}_binance_usdm", "window": w, "capital": c, "profile": "binance_usdm"} for w in ("recent", "5y") for c in (1000, 2000)]


def test_track2c_matrix_verification_catches_every_registered_defect():
    grid = _t2c_grid()
    good = {"runs": {item["id"]: _joint_record(item["id"], item["window"], item["capital"], item["profile"], None) for item in grid}}
    assert cp34._joint_matrix_problems(good, grid, None) == []
    assert cp34._joint_matrix_problems({"runs": {**good["runs"], "t34c_extra_perp_k1000_binance_usdm": _joint_record("x", "recent", 1000, "binance_usdm", None)}}, grid, None)
    missing = {k: v for k, v in good["runs"].items() if k != grid[3]["id"]}
    assert any("场次集合不符" in p for p in cp34._joint_matrix_problems({"runs": missing}, grid, None))
    swapped = {**good["runs"], grid[0]["id"]: {**good["runs"][grid[0]["id"]], "window": "5y"}}
    assert any("登记字段" in p for p in cp34._joint_matrix_problems({"runs": swapped}, grid, None))
    carry = {**good["runs"], grid[0]["id"]: _joint_record(grid[0]["id"], "recent", 1000, "binance_usdm", None, carry_pnl=0.5)}
    assert any("carry_pnl 不为 0" in p for p in cp34._joint_matrix_problems({"runs": carry}, grid, None))
    ident = {**good["runs"], grid[0]["id"]: _joint_record(grid[0]["id"], "recent", 1000, "binance_usdm", None, identity=1e-6)}
    assert any("恒等式误差" in p for p in cp34._joint_matrix_problems({"runs": ident}, grid, None))
    sealed = {"runs": {**good["runs"], grid[0]["id"]: _joint_record(grid[0]["id"], "recent", 1000, "binance_usdm", None)}}
    sealed["runs"][grid[0]["id"]]["vip0_maker"]["g1"]["daily_dates"][-1] = "2026-06-01"
    assert any("越界" in p for p in cp34._joint_matrix_problems(sealed, grid, None))
    guarded = {"runs": {item["id"]: _joint_record(item["id"], item["window"], item["capital"], item["profile"], "skip_and_reallocate") for item in grid}}
    assert any("缺守卫统计块" in p for p in cp34._joint_matrix_problems(good, grid, "skip_unaffordable"))  # 触发时 Track 1 过线却落了守卫关闭的场
    assert any("守卫应关闭" in p for p in cp34._joint_matrix_problems(guarded, grid, None)) and any("模式 ≠" in p for p in cp34._joint_matrix_problems(guarded, grid, "skip_unaffordable"))
    facts = cp34._joint_run_facts(good["runs"][grid[0]["id"]])
    assert facts["tiers"]["vip0"]["sharpe"] == 1.5 and facts["tiers"]["0.0800%"]["ai_rejected_share"] == pytest.approx(0.01) and facts["tiers"]["0.0800%"]["ai_residual_hours"] == 100.0


def test_track2c_trigger_is_mechanical_and_refuses_stray_or_missing_products(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cp34, "load_matrix", lambda root: yaml.safe_load((REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8")))
    (tmp_path / cp34.OUT_DIR).mkdir(parents=True)
    (tmp_path / "reports" / "joint").mkdir(parents=True, exist_ok=True)
    passed_b = {"A": {"passed": False}, "B_standalone": {"passed": True}, "B_overlay": {"passed": True}}
    none = {"A": {"passed": False}, "B_standalone": {"passed": False}, "B_overlay": {"passed": False}}
    # 触发却没有矩阵 → 拒绝
    with pytest.raises(ValueError, match="却没有"):
        cp34.track2c(tmp_path, passed_b, {"primary_mode": "skip_and_reallocate", "passed": False})
    # 未触发：零运行、如实记「未触发」；Track 1 过线时登记要叠加的守卫模式（这里只记录、不运行）
    quiet = cp34.track2c(tmp_path, none, {"primary_mode": "x", "passed": True})
    assert quiet["triggered"] is False and quiet["verdict"].startswith("未触发") and quiet["affordability_mode"] == "x" and quiet["runs"] == {}
    # 机制体检与叠加准入缺一不过线（分支 B 的定义）
    half = cp34.track2c(tmp_path, {"A": {"passed": False}, "B_standalone": {"passed": True}, "B_overlay": {"passed": False}}, {"primary_mode": "x", "passed": False})
    assert half["triggered"] is False and half["affordability_mode"] is None
    # 未触发却有 t34c_ 落盘 → 拒绝
    (tmp_path / "reports" / "joint" / "t34c_stray").mkdir()
    with pytest.raises(ValueError, match="未触发却有落盘"):
        cp34.track2c(tmp_path, none, {"primary_mode": "x", "passed": True})
    (tmp_path / "reports" / "joint" / "t34c_stray").rmdir()
    # 触发且矩阵在：四场读数齐全、候选按过线分支机械选定
    grid = _t2c_grid()
    matrix = {"runs": {item["id"]: _joint_record(item["id"], item["window"], item["capital"], item["profile"], None) for item in grid}}
    (tmp_path / cp34.T2C_MATRIX_PATH).write_text(json.dumps(matrix), encoding="utf-8")
    out = cp34.track2c(tmp_path, passed_b, {"primary_mode": "skip_and_reallocate", "passed": False})
    assert out["triggered"] is True and out["affordability_mode"] is None and out["candidate"] == "p34_blend_regd_vorth_7030" and set(out["runs"]) == {item["id"] for item in grid}
    with pytest.raises(ValueError, match="核验失败"):
        cp34.track2c(tmp_path, passed_b, {"primary_mode": "skip_and_reallocate", "passed": True})  # Track 1 过线 → 守卫必须开着的场才合规


def test_fast_fit_record_problems_is_fail_closed_on_every_registered_field():
    spec = yaml.safe_load((REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8"))["track2_orth_arch"]["fast_fit_parity_gate"]
    config_sha = {name: cp33._sha256(REPO_ROOT / "configs" / "indep_ai" / f"{name}.yaml") for name in ("p34_mlp_36d_res", "p34_mlp_36d_vorth")}
    record = {"fold": spec["fold"], "seed": spec["seed"], "epochs": spec["epochs"], "verdict": "ALL IDENTICAL", "pairs": [
        {"name": want["name"], "config": f"p34_{want['name']}", "xsec_struct_features": want["xsec_struct_features"], "label_mode": want["label_mode"], "fold": spec["fold"], "seed": spec["seed"],
         "epochs": spec["epochs"], "verdict": "ALL IDENTICAL", "pkl_compared": True, "pkl_n_differences": 0, "summary_hash_identical": True, "mode_b_seconds": 10.0, "mode_c_seconds": 5.0,
         "config_sha256": config_sha[f"p34_{want['name']}"]} for want in spec["pairs"]]}
    assert cp34.fast_fit_problems(record, REPO_ROOT) == []
    assert cp34.fast_fit_problems(None, REPO_ROOT) and cp34.fast_fit_problems({}, REPO_ROOT)
    bad = json.loads(json.dumps(record))
    bad["pairs"][0]["verdict"], bad["pairs"][0]["pkl_compared"] = "DIFFERENT", False
    bad["pairs"][1]["pkl_n_differences"], bad["pairs"][1]["mode_c_seconds"] = 3, -1.0
    bad["fold"] = 11
    problems = "；".join(cp34.fast_fit_problems(bad, REPO_ROOT))
    for text in ("fold=11", "DIFFERENT", "pkl 比较 False", "不同 3", "不是有限正数"):
        assert text in problems, text
    bad = json.loads(json.dumps(record))
    bad["pairs"][0]["config_sha256"] = "0" * 64
    bad["pairs"][1]["label_mode"] = "cs_residual" if spec["pairs"][1]["label_mode"] != "cs_residual" else "absolute"
    assert any("SHA-256" in p for p in cp34.fast_fit_problems(bad, REPO_ROOT)) and any("标签" in p for p in cp34.fast_fit_problems(bad, REPO_ROOT))
    assert any("缺 mlp_36d_vorth" in p for p in cp34.fast_fit_problems({**record, "pairs": record["pairs"][:1]}, REPO_ROOT))
    # 返工 P1-2：记录脚本的放行条件——录自脏树 / 没有登记提交状态的记录不能落盘（红队抓到上一版录自 head = 31b5341 + dirty_tracked = true）
    from scripts import run_phase34_fast_fit_record as ff_record  # noqa: E402

    full = {**record, "pairs": [{**pair, "summary_hash_differences": [], "pkl_n_differences": 0} for pair in record["pairs"]]}  # 记录脚本另要求这两个字段
    clean = {**full, "code": {"head": "0" * 40, "dirty_tracked": False}}
    assert ff_record.record_problems(clean) == []
    dirty = {**full, "code": {"head": "0" * 40, "dirty_tracked": True}}
    assert any("dirty_tracked" in p for p in ff_record.record_problems(dirty)) and ff_record.record_problems(full)  # 脏树 / 没有 code 段同样拒绝


def test_compare_cli_critical_scope_contains_the_three_registered_test_files():
    from scripts import compare_phase32 as previous  # noqa: E402
    from scripts import compare_phase34 as entry  # noqa: E402

    matrix = yaml.safe_load((REPO_ROOT / "docs/phase34_matrix.yaml").read_text(encoding="utf-8"))["track4_delivery"]
    assert set(matrix["new_test_files"]) <= set(entry.CRITICAL_GLOBS) and set(previous.CRITICAL_GLOBS) <= set(entry.CRITICAL_GLOBS)
    assert entry.RECORD_TOOL == "scripts/compare_phase34.py --record-tests" and matrix["gate1_record"].endswith("p34.json")
    assert matrix["compare_module"] == "src/joint/compare_p34.py" and matrix["compare_cli"] == "scripts/compare_phase34.py" and matrix["out_dir"] == cp34.OUT_DIR

# ======================================================================================
# 五、返工单（REWORK）P0-1：守卫必须按**真实发单权重**判定——三处顺序漏洞的失败证明
#    红队最小复现：① open_fraction 在守卫之后才乘、② HOLD / KEPT 死区触发的 resize 绕过守卫、③ 订单复核压缩发生在 settle 之后。
# ======================================================================================
P50 = {**PRICES, BTC: 50_000.0}  # 红队场景：BTC $50k，步长 0.001 = $50、最小名义 $100 → 门槛之下的单落在 [$50, $100) 才是 min_notional 拒单（$100k 下只会步长截零）


def test_rework_judgement_uses_the_emitted_weight_and_the_emitted_increment():
    """:func:`bt.affordability_judgement` 按真实发单权重判定：open 乘 open_fraction、同向加仓的**实际增量**乘 resize_fraction、
    ``hold / kept`` 越过 ``rebalance_deadband`` 触发的加仓同样进守卫；同向减仓豁免（``reduce_exempt``），没出死区的 hold 不判，平仓无条件放行。"""
    rules = rules_for(1000.0, bt.AFFORD_SKIP, open_fraction=0.5, resize_fraction=0.5, rebalance_deadband=0.01)
    kinds = {0: bt.OPEN, 1: bt.OPEN, 2: bt.RESIZE, 3: bt.HOLD, 4: bt.HOLD, 5: bt.RESIZE, 6: bt.KEPT, 7: bt.EXIT, 8: bt.RESIZE}
    final = {0: 0.15, 1: 0.08, 2: 0.12, 3: 0.125, 4: 0.102, 5: 0.06, 6: 0.125, 7: 0.0, 8: 0.20}
    book = {2: 0.05, 3: 0.10, 4: 0.10, 5: 0.10, 6: 0.10, 7: 0.10, 8: 0.10}
    floors = dict.fromkeys(kinds, 100.0)
    out = bt.affordability_judgement(kinds, final, book, floors, 1000.0, rules=rules)
    # 0：开仓 150 U 折半成 75 U < 100 → 判；1：80 U 折半成 40 U → 判；2：加仓 +70 U 折半成 +35 U → 判（记的是实际发出的增量 35 U，不是 70 U）；
    # 3 / 6：hold / kept 越过死区的加仓 +25 U 折半成 +12.5 U → 判；4：hold 加仓 +2 U 没出死区（不发指令）→ 不判；5：同向减仓 −40 U → 豁免；
    # 7：平仓无条件放行；8：加仓 +100 U 折半成 +50 U → 判
    assert set(out) == {0, 1, 2, 3, 6, 8}
    assert out[0] == pytest.approx(75.0) and out[1] == pytest.approx(40.0) and out[2] == pytest.approx(35.0)
    assert out[3] == pytest.approx(12.5) and out[6] == pytest.approx(12.5) and out[8] == pytest.approx(50.0)
    # 慢入快出全关：open / resize 用原权重判定；hold / kept 死区加仓照样进守卫；减仓豁免
    plain = rules_for(1000.0, bt.AFFORD_SKIP, rebalance_deadband=0.01)
    out = bt.affordability_judgement(kinds, final, book, floors, 1000.0, rules=plain)
    assert set(out) == {1, 2, 3, 6} and not {0, 4, 5, 7, 8} & set(out)
    assert out[1] == pytest.approx(80.0) and out[2] == pytest.approx(70.0) and out[3] == pytest.approx(25.0) and out[6] == pytest.approx(25.0)
    # 不豁免的严格最小名义（min_notional_strict）下减仓同样会被交易所拒掉 → 守卫判它；豁免时放行
    strict = dataclasses.replace(plain, min_notional=5.0, reduce_exempt=False, min_notional_strict=True)
    assert 5 in bt.affordability_judgement(kinds, final, book, floors, 1000.0, rules=strict) and 5 not in bt.affordability_judgement(kinds, final, book, floors, 1000.0, rules=plain)
    # 不给规则 = 返工前的最小调用口径：不缩放、不看 hold / kept、减仓不豁免（与返工前逐位相同：open 150 U ≥ 100 U 不判、resize 的 reduce 也判）
    assert bt.affordability_judgement(kinds, final, book, floors, 1000.0) == {1: 80.0, 2: pytest.approx(70.0), 5: pytest.approx(40.0)}


def test_rework_open_fraction_halved_open_is_judged_by_the_emitted_weight():
    """红队复现 1：``open_fraction=0.5`` + ``skip_unaffordable``（$1k、BTC $50k、M = $100、折前 $150、折后 $75）。修复前守卫拿折前 150 U 与 M 比较放行，
    发单时乘 0.5 → 75 U → 0.001 BTC = 50 U < 100 U 被 ``DiscreteExecution`` 拒掉；修复后按 ``w_emit`` 判定 → 改记 stay、零拒单。"""
    dense = dense_panel(24 * (WARM + 1), prices=P50)
    rules = rules_for(1000.0, bt.AFFORD_SKIP, open_fraction=0.5)
    scores = {0: {BTC: (0.02, base_sigma(0.15, rules)), AAA: (-0.02, SIGMA_WIDE)}}
    on = run(dense, preds(dense, scores), rules, days=1)
    guard = guard_of(on)
    assert on.execution["by_symbol"].get(BTC, {}).get("n_rejected_min_notional", 0) == 0 and on.execution["counts"]["n_rejected_min_notional"] == 0  # 修复前：BTC 被拒 1 笔
    assert fills_of(on, BTC).is_empty()
    assert guard["counts"]["n_skip_open"] == 1 and guard["by_symbol"]["BTC"]["afford_stay"] == 1
    assert on.affordability["events"]["trade_notional"].to_list() == [pytest.approx(75.0)]  # 记的是真实发单名义 75 U
    assert on.execution["counts"]["n_rejected_min_notional"] == 0 and on.execution["counts"]["rejected_notional"] == 0.0
    assert fills_of(on, AAA).height == 1


def test_rework_resize_fraction_halved_add_is_judged_by_the_emitted_increment():
    """红队复现 2：``resize_fraction=0.5`` + ``skip_unaffordable``（$2k、BTC 同向加仓 +$140 折半成 +$70 < M = $100）。"""
    dense = dense_panel(24 * (WARM + 2), prices=P50)
    rules = rules_for(2000.0, bt.AFFORD_SKIP, resize_fraction=0.5)
    held, target = 0.05, 0.12  # $100 → $240：加仓 +$140，折半后 +$70
    scores = {0: {BTC: (0.02, base_sigma(held, rules)), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (0.02, base_sigma(target, rules)), AAA: (-0.02, SIGMA_WIDE)}}
    on = run(dense, preds(dense, scores), rules, days=2)
    guard = guard_of(on)
    assert on.execution["by_symbol"].get(BTC, {}).get("n_rejected_min_notional", 0) == 0 and on.execution["counts"]["n_rejected_min_notional"] == 0  # 修复前：加仓折半成 70 U 被拒 1 笔
    assert fills_of(on, BTC)["kind"].to_list() == ["open"]  # 修复前 ["open"]
    assert guard["counts"]["n_skip_resize"] == 1 and guard["by_symbol"]["BTC"]["afford_hold"] == 1
    assert on.affordability["events"]["trade_notional"].to_list() == [pytest.approx(70.0, abs=0.1)]  # 第 1 天的决策权益已扣掉第 0 天的手续费
    assert on.execution["counts"]["n_rejected_min_notional"] == 0 and on.execution["by_symbol"][BTC]["n_rejected_min_notional"] == 0
    # 同向减仓不拦：第 1 天目标 0.01069（减仓，折半后 −$39 < M）照常发出并在 reduce_exempt 下成交
    scores = {0: {BTC: (0.02, base_sigma(held, rules)), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (0.02, SIGMA_WIDE), AAA: (-0.02, SIGMA_WIDE)}}
    other = run(dense, preds(dense, scores), rules, days=2)
    assert fills_of(other, BTC)["kind"].to_list() == ["open", "resize"] and guard_of(other)["counts"]["n_skip_resize"] == 0


def test_rework_hold_kept_deadband_resize_no_longer_bypasses_the_guard():
    """``HOLD / KEPT`` 越过 ``rebalance_deadband`` 触发的同向加仓：修复前 ``affordability_judgement`` 对 hold / kept 直接 ``continue``，随后在发单循环里
    改记 ``RESIZE``（并乘 ``resize_fraction``）直送交易所被拒；修复后进入守卫、按真实发单增量判定 → 改记 hold。"""
    from src.indep_ai import batch2_features as b2f

    dense = dense_panel(24 * (WARM + 2), prices=P50)
    rules = rules_for(1000.0, bt.AFFORD_SKIP, resize_fraction=0.5, rebalance_deadband=0.01, regime_scale_mode=b2f.REGIME_SYMMETRIC)
    boost = np.ones(dense.n_hours)
    boost[24 * WARM + 1:] = 1.25  # 第 0 天决策（第 48 小时）之后起 Regime 对称模式的上限：持仓目标放大到 1.25 倍
    scale = b2f.RegimeScale(mode=b2f.REGIME_SYMMETRIC, defillama_lag=1, start=dense.start, multipliers=boost, scores=np.full(dense.n_hours, np.nan), n_active=np.full(dense.n_hours, -1))
    # 第 0 天 BTC 以 0.10 开多；第 1 天分数落在持仓区（hold，w_base = w_cur）但 Regime 把目标放到 0.125：越过死区 0.01 → 同向加仓，折半后增量 0.0125 = $12.5 < $100
    scores = {0: {BTC: (0.02, base_sigma(0.10, rules)), AAA: (-0.02, SIGMA_WIDE)}, 1: {BTC: (0.01, base_sigma(0.10, rules)), AAA: (-0.01, SIGMA_WIDE)}}
    with_scale = bt.run_backtest(dense, {T0: list(dense.symbols)}, preds(dense, scores), rules, COST, start=T0 + 24 * WARM * HOUR, end=dense.time_of(dense.n_hours - 1), regime_scale=scale)
    guard = guard_of(with_scale)
    assert fills_of(with_scale, BTC)["kind"].to_list() == ["open"] and fills_of(with_scale, BTC)["qty_delta"].to_list() == [pytest.approx(0.002)]  # 修复前 ["open", "resize"] 且被步长截零
    assert guard["counts"]["n_skip_resize"] == 1 and guard["by_symbol"]["BTC"]["afford_hold"] == 1
    assert with_scale.affordability["events"]["state_kind"].to_list() == ["hold"]  # 进守卫时状态机动作就是 hold
    assert with_scale.execution["counts"]["n_rounded_to_zero"] == 0 and with_scale.execution["counts"]["n_rejected_min_notional"] == 0  # 修复前：n_rounded_to_zero = 1
    assert with_scale.affordability["events"]["trade_notional"].to_list() == [pytest.approx(12.5, abs=0.1)] and with_scale.review["n_review_compressed"] == 0
    assert guard["counts"]["n_late_suppress"] == 0  # 第二遍只落地、不重复计数：同一笔只记一次 and fills_of(with_scale, AAA)["kind"].to_list() == ["open"]


def test_rework_post_review_compressed_open_is_suppressed_by_settle_reviewed():
    """``order_risk_review`` 发生在 ``afford.settle`` 之后：冻结合约的旧仓被复核按最坏情形算进有效订单组合 → 新开的 ``OPEN`` 被压缩到 ``M_j(i)`` 之下，
    修复后由复核后终检 ``settle_reviewed`` 拦下（不发单、计入 ``n_post_review_suppress``），不再送交易所被拒。"""
    dense = dense_panel(24 * (WARM + 2), prices=P50, missing={(AAA, 24 * (WARM + 1))})
    rules = rules_for(1000.0, bt.AFFORD_SKIP, max_gross_leverage=0.22)
    # 第 0 天 AAA 以 0.15 开多、BBB 开空（总名义 0.1607 ≤ 0.22，复核不压缩）；第 1 天 AAA 缺线（冻结）且收到平仓信号，BTC 空仓新开 0.105（≈ $105 可成交）：
    # map_targets 只看到目标（0.1157 ≤ 0.22 不压），保守复核把冻结的 AAA 旧仓按最坏情形算进有效订单组合（0.2657）→ 等比压缩 BTC 的新开到 ≈ $59
    scores = {0: {AAA: (0.02, base_sigma(0.15, rules)), BBB: (-0.02, SIGMA_WIDE)}, 1: {AAA: (0.0, SIGMA_WIDE), BTC: (0.02, base_sigma(0.105, rules)), BBB: (-0.02, SIGMA_WIDE)}}
    on = run(dense, preds(dense, scores), rules, days=2)
    guard = guard_of(on)
    assert on.execution["counts"]["n_rejected_min_notional"] == 0 and on.execution["counts"]["n_rounded_to_zero"] == 0  # 修复前：复核把 BTC 压到 ≈ $59 → 0.001 BTC = $50 < $100 被拒 1 笔
    assert on.review["n_review_compressed"] == 1 and guard["counts"]["n_skip_open"] == 0 and guard["counts"]["n_late_suppress"] == 0  # 场景确实走到了复核压缩（map_targets 与 settle 都放行）
    assert fills_of(on, BTC).is_empty()
    assert guard["counts"]["n_post_review_suppress"] == 1 and guard["by_symbol"]["BTC"]["afford_stay_review"] == 1
    assert [50.0 < value < 100.0 for value in on.affordability["events"]["trade_notional"].to_list()] == [True]
    assert on.execution["counts"]["n_rejected_min_notional"] == 0 and on.execution["counts"]["n_rounded_to_zero"] == 0
    assert fills_of(on, AAA)["kind"].to_list() == ["open", "exit"] and fills_of(on, BBB)["kind"].to_list() == ["open"]  # 冻结的 AAA 在下一根 K 线恢复后照常平掉


def test_rework_post_review_suppress_degrades_a_compressed_reverse_to_a_pure_exit():
    """复核后终检对反手的新腿：压缩后跌破 ``M_j(i)`` → 降级为只平旧仓 ``exit``（绝不拦截平旧仓）；纯抑制、不重跑 ``review_orders``、不改复核结论本身。"""
    dense = dense_panel(24 * (WARM + 1))
    guard = bt._AffordGuard(rules_for(1000.0, bt.AFFORD_SKIP), dense)
    j_btc, j_aaa = dense.index_of(BTC), dense.index_of(AAA)
    book = {j_btc: 0.05, j_aaa: 0.0}
    # 复核结论：BTC 反手的新腿被压到 −0.065（$65 < M = $100）；AAA 的新开 −0.01069（$10.69 ≥ 5 U）可成交
    reviewed = {j_btc: orv.ReviewItem(bt.REVERSE, -0.065, -0.065, "compressed"), j_aaa: orv.ReviewItem(bt.OPEN, -0.01069, -0.01069, "compressed")}
    before = dict(reviewed)
    filter_action: dict = {}
    suppress = guard.settle_reviewed(24, reviewed, book, 1000.0, filter_action)
    assert suppress == {j_btc: (bt.EXIT, 0.0, bt.AFFORD_EXIT_REVIEW)} and filter_action == {j_btc: bt.AFFORD_EXIT_REVIEW}
    assert reviewed == before and guard.counts["n_post_review_suppress"] == 1 and guard.summary()["by_symbol"]["BTC"]["afford_exit_review"] == 1
    assert guard.events[-1][2] == bt.AFFORD_EXIT_REVIEW and guard.events[-1][7] == pytest.approx(65.0)
    # 同向加仓被压到门槛之下 → 改记 hold（账面权重）；顺延的旧单 / 被撤销 / 必要减仓 / 平旧仓一律不动
    reviewed = {j_btc: orv.ReviewItem(bt.RESIZE, 0.06, 0.06, "compressed"), j_aaa: orv.ReviewItem(bt.OPEN, -0.01069, -0.01069, "compressed", carried=True)}
    suppress = guard.settle_reviewed(25, reviewed, {j_btc: 0.05, j_aaa: -0.01069}, 1000.0, {})
    assert suppress == {j_btc: (None, 0.05, bt.AFFORD_HOLD_REVIEW)} and guard.counts["n_post_review_suppress"] == 2
    for label, weight in ((bt.EXIT, 0.0), (bt.EXIT_FLIP, 0.0), (bt.RESIZE, 0.04), (bt.RISK_REDUCE, 0.02), (None, 0.0)):
        assert guard.settle_reviewed(26, {j_btc: orv.ReviewItem(label, weight, weight)}, {j_btc: 0.05}, 1000.0, {}) == {}


def test_rework_guard_off_never_runs_any_guard_code_on_every_switch_combination(monkeypatch: pytest.MonkeyPatch):
    """``affordability_mode=None``：守卫对象不构造、裁决与复核后终检都不被调用、结果里没有任何守卫登记——慢入快出 / Regime / 订单复核 / 缩放后死区
    全开也一样（返工前后这些回放逐字节相同：它们的 SHA-256 另在登记追加 6 里由基线 worktree 对账）。"""
    from src.indep_ai import batch2_features as b2f

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("守卫关闭时不得执行任何守卫代码")

    dense = dense_panel(24 * (WARM + 6), missing={(AAA, 24 * (WARM + 3))})
    names = (BTC, ETH, AAA, BBB, CCC)
    directions = {  # 方向 mostly 不变 → 持仓走 hold / resize（加仓与减仓）；ETH 第 4 天平仓、BBB 第 3 天反手、目标权重逐日变化 → 同向调仓
        BTC: (0.02, 0.02, 0.02, 0.02, 0.02), ETH: (0.02, 0.02, 0.02, 0.02, 0.0), AAA: (-0.02, -0.02, -0.02, -0.02, -0.02),
        BBB: (-0.02, -0.02, -0.02, 0.02, 0.02), CCC: (-0.02, -0.02, -0.02, -0.02, -0.02),
    }
    path = {BTC: (0.15, 0.10, 0.15, 0.05, 0.15), ETH: (0.01069, 0.02, 0.01069, 0.03, 0.01069)}
    sigma = lambda s, day: base_sigma(path.get(s, path[ETH])[day], bt.TradingRules(**MAPPED))  # noqa: E731
    scores = {day: {s: (directions[s][day], sigma(s, day)) for s in names} for day in range(5)}
    predictions = preds(dense, scores)
    boost = np.ones(dense.n_hours)
    boost[24 * (WARM + 2):] = 1.25
    scale = b2f.RegimeScale(mode=b2f.REGIME_SYMMETRIC, defillama_lag=1, start=dense.start, multipliers=boost, scores=np.full(dense.n_hours, np.nan), n_active=np.full(dense.n_hours, -1))
    batteries = (
        rules_for(1000.0, None),
        rules_for(1000.0, None, open_fraction=0.5, resize_fraction=0.5, resize_reduce_fraction=0.5),
        rules_for(1000.0, None, resize_fraction=0.5, rebalance_deadband=0.01, regime_scale_mode=b2f.REGIME_SYMMETRIC),
        dataclasses.replace(rules_for(1000.0, None), order_risk_review=False, order_review_conservative=False, deadband_post_scale=False),
        rules_for(1000.0, None, resize_fraction=0.5, max_gross_leverage=0.3, net_exposure_cap=0.2),
    )

    def battery() -> list[bt.BacktestResult]:
        out = [run(dense, predictions, rules, days=5) for rules in batteries[:2]]
        out.append(bt.run_backtest(dense, {T0: list(dense.symbols)}, predictions, batteries[2], COST, start=T0 + 24 * WARM * HOUR, end=dense.time_of(dense.n_hours - 1), regime_scale=scale))
        return out + [run(dense, predictions, rules, days=5) for rules in batteries[3:]]

    reference = battery()
    assert all(item.affordability is None and "affordability_guard" not in bt.evaluate(item, btc_ret={}) for item in reference)
    kinds = set().union(*(set(item.fills["kind"].to_list()) for item in reference))
    assert sum(item.fills.height for item in reference) > 30 and {"open", "exit", "resize", "reverse"} <= kinds  # 电池里有真实的开 / 平 / 调仓 / 反手成交，不是空跑
    monkeypatch.setattr(bt, "_AffordGuard", forbidden)
    monkeypatch.setattr(bt, "affordability_judgement", forbidden)
    for left, right in zip(reference, battery(), strict=True):
        assert_same(left, right)


# ======================================================================================
# 六、返工单 P1-1：compare_p34._answers 的硬编码文案与运算符优先级
# ======================================================================================
def _answers_data() -> dict[str, Any]:
    """`_answers` 读到的全部字段的最小替身。"""
    k1 = ce.Cell34.key(1000, cp34.PROFILE)
    tiers = ("0.0800%", "maker_002")

    def cell(low: float) -> dict[str, Any]:
        return {"constrained": {k1: {"rejected_share": dict.fromkeys(tiers, 0.02), "residual_hours": dict.fromkeys(tiers, 100.0)}}, "six_phase": {"min": low}}

    def gate(passed: bool, n: int) -> dict[str, Any]:
        return {"n_passed": n, "passed": passed, "checks": [{"drop_ratio": 0.9}, {"drop_ratio": 0.8}, {}, {"threshold": {"worst": 0.959}}, {}]}

    def facts(value: float) -> dict[str, Any]:
        return {"utc00_08": value, "six_phase_median": value, "six_phase_min": value}

    runs = ("p34_lgbm_36d_res", "p34_mlp_36d_res")
    reg = cp34.REGIME_D
    diag = {
        "vol_corr": {key: {"median_abs_rho": 0.5} for key in (reg, "LGBM", "MLP", "p34_lgbm_28d_vorth", "p34_lgbm_36d_vorth", "p34_mlp_36d_vorth", "p34_blend_36d_vorth_regd", *runs)},
        "partial_rank": {key: {"full": {"median": 0.1, "n_positive": 10}, "early": {"median": 0.1}, "recent": {"median": 0.1}} for key in ("p34_blend_36d_vorth_regd", *runs)},
        "pairwise": {f"{reg}|p34_blend_36d_vorth_regd": {"median_abs": 0.6}},
    }
    return {
        "t1a": {"gates": {"p34_exec_skip_u": gate(False, 2), "p34_exec_realloc_u": gate(False, 2)},
                "cells": {cp34.EXEC_BASE: cell(1.0), "p34_exec_skip_u": cell(1.1), "p34_exec_realloc_u": cell(1.2)},
                "primary": {"primary_mode": bt.AFFORD_REALLOC, "rule": "两候选都过或都不过：取高者"}},
        "t1b": {"gate": {**gate(False, 1), "checks": []}, "matrix": {"primary_mode": bt.AFFORD_REALLOC}},
        "t2": {"training_runs": {rid: {"facts": facts(1.111), "label_mode": "cs_residual", "model": {"n_features": 36}} for rid in runs},
               "reference": {ref: {"facts": facts(1.0)} for ref in ("LGBM", "MLP", reg)},
               "loyo": {rid: {"dropped_year": 2023, "loyo_delta": 0.01} for rid in runs}, "diagnostics": diag,
               "cells": {"p34_blend_36d_res_regd": {"facts": facts(1.2), "corr_regime_d": 0.5}, "p34_blend_36d_vorth_regd": {"facts": facts(1.3), "corr_regime_d": 0.5}},
               "bootstrap": {"p34_blend_36d_res_regd - REGIME_D（连续 0.08%）": {"point": 0.1, "ci_low": -0.1, "ci_high": 0.3, "excludes_zero": False}},
               "gates": {"A": {"n_passed": 3, "passed": False, "loyo": {"loyo_delta": 0.1, "dropped_year": 2023}}, "B_standalone": {"n_passed": 3}, "B_overlay": {"n_passed": 4}},
               "worst_days": {"p34_blend_36d_vorth_regd": {"n_days": 10, "reference_cum_return": -0.1, "candidate_cum_return": -0.05},
                              "p34_blend_regd_vorth_7030": {"candidate_cum_return": -0.04, "improvement": 0.01}},
               "yearly": {key: {"years": {"2023": {"mean_sharpe": 1.0}}} for key in (reg, "p34_blend_36d_vorth_regd", "p34_blend_regd_vorth_7030")}},
        "t2c": {"verdict": "未触发", "triggered": False, "branches_passed": {"A": False, "B": False}, "trigger_rule": "A 与 B_standalone 同时过线"},
        "t3": {"n_passed": 5, "passed": True, "identity_worst": 1e-12},
    }


def test_rework_answers_render_the_exec_verdict_from_the_gates_not_a_hardcoded_text():
    """Q1 的过线文案按 ``skip_u`` / ``realloc_u`` 的 ``passed`` 动态渲染（两都过 / 仅其一过 / 都不过线）。"""
    text = cp34._answers(_answers_data())[0]
    assert "都不过线" in text and "都过线" not in text and "仅" not in text
    both = _answers_data()
    both["t1a"]["gates"] = {"p34_exec_skip_u": {"n_passed": 5, "passed": True, "checks": [{"drop_ratio": 1.0}, {"drop_ratio": 1.0}, {}, {"threshold": {"worst": 0.959}}, {}]},
                            "p34_exec_realloc_u": {"n_passed": 5, "passed": True, "checks": [{"drop_ratio": 1.0}, {"drop_ratio": 1.0}, {}, {"threshold": {"worst": 0.959}}, {}]}}
    text = cp34._answers(both)[0]
    assert "都过线" in text and "都不过线" not in text and "仅" not in text and "``skip_unaffordable`` 5 / 5" in text
    one = _answers_data()
    one["t1a"]["gates"]["p34_exec_skip_u"].update(n_passed=5, passed=True)
    text = cp34._answers(one)[0]
    assert "仅 ``skip_unaffordable`` 过线" in text and "都不过线" not in text and "都过线" not in text
    one = _answers_data()
    one["t1a"]["gates"]["p34_exec_realloc_u"].update(n_passed=5, passed=True)
    assert "仅 ``skip_and_reallocate`` 过线" in cp34._answers(one)[0]


def test_rework_answers_keep_the_run_lines_when_diagnostics_are_missing_and_follow_track2c():
    """``t2["diagnostics"]`` 为 ``None`` 时 Q2 的 LGBM / MLP 夏普、六时点与 LOYO 读数不得被三元运算符清空（体检字段记「—」）；
    Q4 的现役 AI 路线文案按 ``t2c["triggered"]`` 渲染。"""
    q1, q2, q3, q4 = cp34._answers(_answers_data())
    assert "``p34_lgbm_36d_res``" in q2 and "``p34_mlp_36d_res``" in q2 and "净夏普 1.1110 对 LGBM 1.0000（+0.1110）" in q2
    assert "|ρ(pred, vol_168h)| 0.500、偏秩相关中位 0.1000（正格 10 / 18）" in q2 and "Q3" in q3 and "0.500" in q3
    assert "现役 AI 路线 ``C0-seq`` / ``REGIME_D`` 不变" in q4
    data = _answers_data()
    data["t2"]["diagnostics"] = None
    q1, q2, q3, q4 = cp34._answers(data)
    assert "``p34_lgbm_36d_res``" in q2 and "``p34_mlp_36d_res``" in q2  # 修复前：整条 run_line 被清成空串
    assert "净夏普 1.1110 对 LGBM 1.0000（+0.1110）" in q2 and "六时点中位 1.1110 / 最差 1.1110 对 1.0000 / 1.0000" in q2 and "LOYO ΔSharpe（剔 2023）+0.0100" in q2
    assert "|ρ(pred, vol_168h)| —、偏秩相关中位 —" in q2 and "不可判定" in q3
    data["t2c"].update(triggered=True, verdict="触发", branches_passed={"A": True, "B": True})
    q4 = cp34._answers(data)[3]
    assert "现役 AI 路线 ``C0-seq`` / ``REGIME_D`` 不变" not in q4 and "条件复核" in q4
