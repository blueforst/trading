"""阶段十九 第 3 节 · 24H 双路径增量价值奖励引擎（``src/indep_ai/decision_reward.py``）的验收测试。

覆盖：
1. 三条手算验收例（docs/PHASE19_REGISTER.md 第 3 节：空仓开 +10% × +6bp / +30bp、持多 +10% 反手至 −10% × −12bp），
   A / B / Y 与手算值逐项一致（容差 1e-9）；``Y = 10,000 × (E_A − E_B) / E₀``；
2. 分解校验 ``E_A − E_B = 价格损益差 + 资金费净收入差 − 手续费差`` 逐笔残差 ≤ 1e-9；两条路径完全相同时 Y = 0（无候选 / 拒绝不改变任何成交）；
3. 路径 B 的语义：``open`` 拒绝 → 保持空仓并撤同合约旧开仓单；``reverse`` 拒绝 → 降级为只平旧仓（旧仓照常退出）；其余提议与约束不变；
4. 风险项与清仓敏感性：``Yrisk = Y − λ × (D_A − D_B)``（λ = 0 时等于 Y；λ > 0 时按回撤差扣减）；``reward_y_liq_bp`` 只描述；
5. 只读与默认关闭：``reward_probe`` / ``reward_reject`` 缺省不改任何账本 / 成交 / 跟踪（与不传逐位相同）；24H 切片窗口的预测
   只含窗口内（不看未来）；逐日接力重放与整段连续重放逐位一致；``evaluate_window`` 的汇总字段自洽。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import decision_reward as dr
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un

START = dt.datetime(2021, 3, 1, tzinfo=dt.timezone.utc)
HOURS = 80
SIGMA_10PCT = (0.15 / math.sqrt(365.0)) / (0.10 * math.sqrt(6.0))
SYMBOLS = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")


@pytest.fixture(scope="module")
def rules() -> bt.TradingRules:
    """阶段十八 P0 的新基线规则（p18_or_c0_seq.yaml 的执行规则；阶段十九的奖励引擎对任意规则通用）。"""
    snap = yaml.safe_load((REPO_ROOT / "reports" / "indep_ai" / "p18_or_c0_seq" / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    return ai.load_params(snap).rules


def make_dense(closes: np.ndarray) -> un.DensePanel:
    """价格路径 ``closes``（形状 [n_symbols, HOURS]）；开盘价 = 前一小时收盘（第 0 小时等于自己的收盘）。"""
    open_ = closes.copy()
    open_[:, 1:] = closes[:, :-1]
    open_[:, 0] = closes[:, 0]
    return un.DensePanel(
        symbols=tuple(SYMBOLS), start=START, open=open_, high=np.maximum(open_, closes), low=np.minimum(open_, closes), close=closes,
        quote_volume=np.zeros(closes.shape), taker_buy_quote_volume=np.zeros(closes.shape), funding_rate=np.zeros(closes.shape),
        valid=np.ones(closes.shape, dtype=bool),
    )


def pools_of() -> dict[dt.datetime, list[str]]:
    return {stamp: list(SYMBOLS) for stamp in un.month_starts(START, START + dt.timedelta(hours=HOURS))}


def preds_of(scores: dict[tuple[int, int], float], sigma: float = SIGMA_10PCT) -> bt.Predictions:
    keys = sorted(scores)
    return bt.Predictions(
        np.array([hour for hour, _ in keys], dtype=np.int64), np.array([j for _, j in keys], dtype=np.int64),
        np.array([scores[key] for key in keys], dtype=np.float64), np.array([sigma] * len(keys), dtype=np.float64),
    )


def _bp(value: float, equity0: float) -> float:
    return dr.REWARD_SCALE * value / equity0


# ======================================================================================
# 一、三条手算验收例（docs/PHASE19_REGISTER.md 第 3 节）
# ======================================================================================
def _case1(price_bp: float, rules: bt.TradingRules) -> dr.RewardRow:
    closes = np.ones((3, HOURS))
    closes[0, 23] = 1.0 + price_bp / 10000.0
    closes[:, 24:] = closes[:, 23:24]
    dense = make_dense(closes)
    rows, _ = dr.evaluate_day(dense, pools_of(), preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules, bt.CostSpec(0.0008, 0.0008),
                              state0=None, hour=0)
    row = next(r for r in rows if r.symbol == SYMBOLS[0] and r.kind == bt.OPEN)
    return row


def test_hand_check_flat_open_plus_6bp(rules):
    row = _case1(+6.0, rules)
    assert row.target_weight == pytest.approx(0.10, abs=1e-12) and row.held_weight == 0.0
    assert _bp(row.equity_a - 1.0, 1.0) == pytest.approx(-0.2, abs=1e-9)
    assert _bp(row.equity_b - 1.0, 1.0) == pytest.approx(0.0, abs=1e-9)
    assert row.reward_y_bp == pytest.approx(-0.2, abs=1e-9)
    assert row.price_diff_bp == pytest.approx(0.6, abs=1e-9) and row.fee_diff_bp == pytest.approx(0.8, abs=1e-9)
    assert row.funding_diff_bp == pytest.approx(0.0, abs=1e-9)
    assert abs(row.decomp_residual_bp) <= 1e-9 and abs(row.identity_error_bp) <= 1e-9


def test_hand_check_flat_open_plus_30bp(rules):
    row = _case1(+30.0, rules)
    assert _bp(row.equity_a - 1.0, 1.0) == pytest.approx(+2.2, abs=1e-9)
    assert _bp(row.equity_b - 1.0, 1.0) == pytest.approx(0.0, abs=1e-9)
    assert row.reward_y_bp == pytest.approx(+2.2, abs=1e-9)
    assert row.price_diff_bp == pytest.approx(3.0, abs=1e-9) and row.fee_diff_bp == pytest.approx(0.8, abs=1e-9)


def test_hand_check_held_long_reverse_minus_12bp(rules):
    """已持 +10% 拟反手至 −10%，行情 −12 bp：A −0.4、B −0.8、Y +0.4（B 仍平掉原多仓，支付 0.8 个基点）。

    决策前账户快照为合成的 E₀ = 1.0、持多 +10% 且均价 = 现价（未实现 0）、现金 1.0（不带此前开仓的费用，使权重恰为 +10%）。
    """
    closes = np.ones((3, HOURS))
    closes[0, 24:48] = 1.0 - 0.0012
    closes[0, 48:] = 1.0 - 0.0012
    dense = make_dense(closes)
    preds = preds_of({(24, 0): -0.0061, (24, 1): -0.0005, (24, 2): -0.0005})
    state1 = bt.BacktestState(
        positions={0: bt._Pos(qty=0.10, avg_cost=1.0, last_price=1.0, w_cur=0.10)}, pending={}, cash=1.0, day_equity=(),
    )
    e0 = dr.state_equity(state1, rules)
    assert e0 == pytest.approx(1.0, abs=1e-12)
    rows, _ = dr.evaluate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=state1, hour=24)
    row = next(r for r in rows if r.symbol == SYMBOLS[0] and r.kind == bt.REVERSE)
    assert row.held_weight == pytest.approx(0.10, abs=1e-12) and row.target_weight == pytest.approx(-0.10, abs=1e-12)
    assert _bp(row.equity_a - e0, e0) == pytest.approx(-0.4, abs=1e-9)
    assert _bp(row.equity_b - e0, e0) == pytest.approx(-0.8, abs=1e-9)
    assert row.reward_y_bp == pytest.approx(+0.4, abs=1e-9)
    assert row.price_diff_bp == pytest.approx(1.2, abs=1e-9) and row.fee_diff_bp == pytest.approx(0.8, abs=1e-9)
    assert abs(row.decomp_residual_bp) <= 1e-9 and abs(row.identity_error_bp) <= 1e-9


# ======================================================================================
# 二、路径 B 的语义与分解校验
# ======================================================================================
def test_rejecting_an_open_keeps_flat_and_cancels_pending_same_contract(rules):
    closes = np.ones((3, HOURS))
    with_missing = np.ones((3, HOURS), dtype=bool)
    with_missing[0, 0] = False  # 第 0 小时 A 缺线：开仓单顺延；第 24 小时（下一决策日）它仍未成交、被新信号取代
    open_ = closes.copy(); open_[:, 1:] = closes[:, :-1]; open_[:, 0] = 1.0
    dense = un.DensePanel(
        symbols=SYMBOLS, start=START, open=open_, high=np.maximum(open_, closes), low=np.minimum(open_, closes), close=closes,
        quote_volume=np.zeros(closes.shape), taker_buy_quote_volume=np.zeros(closes.shape), funding_rate=np.zeros(closes.shape), valid=with_missing,
    )
    preds = preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001, (24, 0): 0.0061, (24, 1): 0.001, (24, 2): 0.001})
    # 路径 B：在第 0 小时拒绝 A 的开仓 → 第 0 小时没有 A 的成交，也不会有顺延到第 1 小时的旧单
    res_b = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, reject_symbol=0)
    fills_b = res_b["fills"]
    assert fills_b.height == 0
    # 路径 A：第 0 小时缺线顺延，第 1 小时开仓成交
    res_a = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, reject_symbol=None)
    assert res_a["fills"].height == 1 and res_a["fills"]["symbol"][0] == SYMBOLS[0]
    # 同一时刻、只拒绝另一合约（B）的候选时，A 的成交不受影响
    res_other = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, reject_symbol=1)
    assert res_other["fills"].filter(pl.col("symbol") == SYMBOLS[0]).height == 1


def test_rejecting_a_reverse_degrades_to_exit_only(rules):
    closes = np.ones((3, HOURS))
    closes[0, 24:48] = 1.0 - 0.0012  # 第二天 −12bp
    closes[0, 48:] = 1.0 - 0.0012
    dense = make_dense(closes)
    preds = preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001, (24, 0): -0.0061, (24, 1): -0.001, (24, 2): -0.001})
    state1 = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, reject_symbol=None)["state"]
    res_b = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=state1, hour=24, reject_symbol=0)
    kinds = res_b["fills"].filter(pl.col("symbol") == SYMBOLS[0])["kind"].to_list()
    assert kinds == [bt.EXIT]  # 只平旧仓，不建新空腿
    # 平仓后 A 的持仓为 0（B 路径上不再持有 A）
    assert all(abs(pos.qty) < 1e-15 for j, pos in res_b["state"].positions.items() if j == 0)
    res_a = dr.simulate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=state1, hour=24, reject_symbol=None)
    assert res_a["fills"].filter(pl.col("symbol") == SYMBOLS[0])["kind"].to_list() == [bt.REVERSE]


def test_zero_difference_when_paths_are_identical_and_identity_holds(rules):
    """数据不变、无行情变动：空仓开多路径 A 只付手续费，Y = −0.8 bp；没有任何候选的决策日 rows 为空（Y 无定义不编造）。"""
    closes = np.ones((3, HOURS))
    dense = make_dense(closes)
    rows, _ = dr.evaluate_day(dense, pools_of(), preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules,
                              bt.CostSpec(0.0008, 0.0008), state0=None, hour=0)
    flat = next(r for r in rows if r.symbol == SYMBOLS[0])
    assert flat.reward_y_bp == pytest.approx(-0.8, abs=1e-9) and flat.price_diff_bp == pytest.approx(0.0, abs=1e-9)
    assert abs(flat.decomp_residual_bp) <= 1e-9
    # 没有候选的日子：没有行（两条路径本来就相同，不虚构 0 样本）
    none_rows, _ = dr.evaluate_day(dense, pools_of(), preds_of({(0, 0): 0.0001, (0, 1): 0.0, (0, 2): 0.0}), rules,
                                   bt.CostSpec(0.0008, 0.0008), state0=None, hour=0)
    assert none_rows == []


def test_risk_lambda_and_liquidation_sensitivity_fields(rules):
    closes = np.ones((3, HOURS))
    closes[0, 23] = 1.0006
    closes[:, 24:] = closes[:, 23:24]
    dense = make_dense(closes)
    rows0, _ = dr.evaluate_day(dense, pools_of(), preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules,
                                bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, risk_lambda=0.0)
    rows1, _ = dr.evaluate_day(dense, pools_of(), preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules,
                                bt.CostSpec(0.0008, 0.0008), state0=None, hour=0, risk_lambda=1.0)
    a0, a1 = next(r for r in rows0 if r.symbol == SYMBOLS[0]), next(r for r in rows1 if r.symbol == SYMBOLS[0])
    assert a0.reward_yrisk_bp == pytest.approx(a0.reward_y_bp, abs=1e-12)  # λ = 0：Yrisk = Y
    assert a1.reward_yrisk_bp == pytest.approx(a1.reward_y_bp - (a1.drawdown_a_bp - a1.drawdown_b_bp), abs=1e-9)
    # 期末清仓敏感性：A 路径到 24h 末仍持有 A 多仓（跳价后未再决策），liq_value 按同一单边费率扣一次期末清仓费
    gross_a = 0.10 * 1.0006  # 权重 10% 的名义按 1.0006 收盘价
    assert a0.liq_value_a_bp == pytest.approx(10000 * (a0.equity_a - 0.0008 * gross_a), abs=1e-9)
    assert a0.liq_value_b_bp == pytest.approx(10000 * a0.equity_b, abs=1e-9)  # B 空仓，无清仓费
    assert a0.reward_y_liq_bp == pytest.approx(a0.liq_value_a_bp - a0.liq_value_b_bp, abs=1e-9)


# ======================================================================================
# 三、只读与默认关闭、时间因果与逐日接力一致性
# ======================================================================================
def test_probe_and_reject_defaults_do_not_change_any_ledger(rules):
    closes = np.ones((3, HOURS))
    closes[0, 23] = 1.0006
    closes[:, 24:] = closes[:, 23:24]
    dense = make_dense(closes)
    preds = preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001})
    cost = bt.CostSpec(0.0008, 0.0008)
    base = bt.run_backtest(dense, pools_of(), preds, rules, cost, start=START, end=START + dt.timedelta(hours=23))
    same = bt.run_backtest(dense, pools_of(), preds, rules, cost, start=START, end=START + dt.timedelta(hours=23), reward_probe=None, reward_reject=None)
    assert base.fills.equals(same.fills) and np.array_equal(base.equity, same.equity)
    probed = bt.run_backtest(dense, pools_of(), preds, rules, cost, start=START, end=START + dt.timedelta(hours=23), reward_probe=[])
    assert probed.fills.equals(base.fills) and np.array_equal(probed.equity, base.equity)  # 只读探针不改任何成交


def test_sliced_window_predictions_only_reference_the_window(rules):
    preds = preds_of({(h, j): 0.001 * (h + j) for h in range(0, HOURS, 4) for j in range(3)})
    window = dr.slice_predictions(preds, 24, 47)
    assert window.hour_idx.min() == 24 and window.hour_idx.max() <= 47 and window.hour_idx.size == 6 * 3


def test_daily_chain_matches_continuous_replay(rules):
    """逐日接力重放的路径 A 与整段连续重放逐位一致（同预测、同规则、同成本）。"""
    rng = np.random.default_rng(20261219)
    closes = np.exp(np.cumsum(rng.normal(0.0, 0.004, size=(3, HOURS)), axis=1))
    dense = make_dense(closes)
    scores = {(h, j): float(rng.normal(0.0, 0.004)) for h in range(0, 60, 24) for j in range(3)}
    preds = preds_of(scores)
    cost = bt.CostSpec(0.0008, 0.0008)
    continuous = bt.run_backtest(dense, pools_of(), preds, rules, cost, start=START, end=START + dt.timedelta(hours=47))
    state = None
    for hour in (0, 24):
        preds_w = dr.slice_predictions(preds, hour, hour + 23)
        part = bt.run_backtest(dense, pools_of(), preds_w, rules, cost, start=START + dt.timedelta(hours=hour),
                               end=START + dt.timedelta(hours=hour + 23), init_state=state, return_state=True)
        state = part.state
    assert dr.state_equity(state, rules) == pytest.approx(continuous.ledger["equity"][-1], abs=1e-12)
    assert state.cash == pytest.approx(continuous.ledger["cash"][-1], abs=1e-12)


def test_evaluate_window_summary_and_identity_check(rules):
    closes = np.ones((3, HOURS))
    closes[0, 23] = 1.0006
    closes[0, 47] = 1.0006
    closes[:, 24:48] = closes[:, 23:24]
    closes[:, 48:] = closes[:, 47:48]
    dense = make_dense(closes)
    preds = preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001, (24, 0): -0.0061, (24, 1): 0.001, (24, 2): 0.001})
    out = dr.evaluate_window(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), start=START, end=START + dt.timedelta(hours=47))
    assert out["summary"]["n_days"] == 2 and out["summary"]["n_rows"] == len(out["rows"]) >= 2
    assert out["summary"]["max_abs_identity_error_bp"] <= 1e-9 and out["summary"]["max_abs_decomp_residual_bp"] <= 1e-9
    checked = dr.check_identity(out["rows"])
    assert checked["passed"] and checked["max_direct_error_bp"] <= 1e-9
    frame = dr.reward_frame([dr.RewardRow(**row) for row in out["rows"]])
    assert frame.columns == list(dr.ROW_KEYS) and frame.height == len(out["rows"])
    assert all(row["horizon_hours"] == 24 for row in out["rows"])


def test_reward_cost_and_funding_signs_use_the_same_ledger_definitions(rules):
    """带资金费的路径：资金费差按实际持仓结算（E_A − E_B 里的 +funding_diff），手续费差只在实际成交时计一次。"""
    closes = np.ones((3, HOURS))
    closes[0, 24:48] = 1.001
    closes[0, 48:] = 1.001
    dense = make_dense(closes)
    funding = np.zeros((3, HOURS))
    funding[0, 8] = 0.0001  # 持仓在第 8 小时结算一笔正费率（多头付息）
    dense = dataclasses.replace(dense, funding_rate=funding)
    preds = preds_of({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001})
    rows, _ = dr.evaluate_day(dense, pools_of(), preds, rules, bt.CostSpec(0.0008, 0.0008), state0=None, hour=0)
    row = next(r for r in rows if r.symbol == SYMBOLS[0])
    assert row.funding_diff_bp < 0.0  # A 持仓付资金费，B 空仓不付 → 差为负
    assert abs(row.decomp_residual_bp) <= 1e-9 and abs(row.identity_error_bp) <= 1e-9
    assert row.delta_bp == pytest.approx(row.price_diff_bp + row.funding_diff_bp - row.fee_diff_bp, abs=1e-9)
