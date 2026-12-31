"""阶段三十二 · 纯架构突破旗舰轮的单元测试（docs/PHASE32_REGISTER.md 第 2 节、规格书第 7 节）。

覆盖：
1. **Track 1A**：``phase_budget_allow_regime_resize`` 默认 False 时旧的报错逐字保留；True 时要求 ``phase_budget``；多批 ``[0]`` + Regime + 部分调仓与 A 路径在同一
   合成面板上逐字节一致（退化不变式）；多批 + Regime + ``resize_fraction`` 下子账数量守恒（≤ 1e-13）。
2. **Track 1B**：``causal_btc_168h_returns`` 的算式、``i < 169`` 恒 NaN 与未来 K 线扰动零泄露；暴跌防线只影响触发日的空仓新开、非触发日与平仓 / 反手 / 调仓
   逐位不变；``_decision_plan`` 与 ``_phase10_decision`` 同一口径；关闭时 ``counts`` 与账本逐位不变。
3. **Track 2**：``MlpAsymLs`` 参数量闭式恰 13,015；``forward_mup_24h`` 严格 ``[t, t+23h]``、未来扰动零变化；``sqgate`` 只削弱空头且绝不翻正；``unif_short`` 常数只用拟合段。
4. **Track 3**：``aggregate_4h_bars`` 的因果性、缺线屏蔽与 6 时点零陈旧性；``TcnCa`` 参数量闭式恰 16,365、改动未来 K 线输出零变化。
5. **compare_phase32**：四个门禁与 ``q_v4_plan`` 的真值表、逐年 / LOYO、封存核验、363 日拆向与账单的纯函数（合成成交）。
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from datetime import UTC, datetime
import yaml

import test_phase18_order_review as T18
from scripts.diagnose_phase16_turnover import _synthetic_predictions
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import batch2_features as b2f
from src.indep_ai import cells as ce
from src.indep_ai import models_asym_ls as als
from src.indep_ai import models_tcn_ca as tca
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un
from src.joint import compare_p32 as cp

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
COST = bt.CostSpec(0.0008, 0.0008)
MAPPED = {"signal_mode": bt.CS_DEMEAN, "weight_state_mode": bt.MTM, "decision_hours": 24}


def mapped(**switches: object) -> bt.TradingRules:
    """统一 P0 执行基线（缩放后死区 / 订单复核 / 保守订单复核）+ 阶段十映射 + 给定开关。"""
    return T18.rules(order_risk_review=True, order_review_conservative=True, **MAPPED, **switches)


@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    """合成面板上的世界（与阶段二十二 P0-C 的冒烟同一构造）：``midnight`` 只在 UTC 00 决策，``regime`` 是合成的 Regime 序列。"""
    params = ai.smoke_params(ai.load_params(yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    midnight = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    market = b2f.synthetic_batch2(dense)[1]
    regime = b2f.regime_scale(market, b2f.REGIME_DEFENSIVE, start=dense.start, n_hours=dense.n_hours, defillama_lag=1)
    return SimpleNamespace(params=params, world=world, dense=dense, pools=pools, midnight=midnight, regime=regime)


def run(smoke: SimpleNamespace, preds: bt.Predictions, trading: bt.TradingRules, **kwargs) -> bt.BacktestResult:
    return bt.run_backtest(smoke.dense, smoke.pools, preds, trading, COST, start=smoke.dense.time_of(0), end=smoke.dense.time_of(smoke.dense.n_hours - 1), **kwargs)


def assert_same(a: bt.BacktestResult, b: bt.BacktestResult) -> None:
    assert a.ledger.equals(b.ledger) and a.fills.equals(b.fills)
    assert a.counts == b.counts and a.pnl == b.pnl
    assert np.array_equal(a.equity, b.equity)


# ======================================================================================
# 一、Track 1A：字段位置、校验与退化不变式
# ======================================================================================
def test_p32_keys_sit_before_phase30_keys_and_default_off():
    names = list(bt.TradingRules.__dataclass_fields__)
    for key in bt.PHASE32_TRADING_KEYS:
        assert names.index(key) < names.index(bt.PHASE30_TRADING_KEYS[0])
    base = bt.TradingRules()
    assert base.phase_budget_allow_regime_resize is False and base.selloff_open_fraction is None and base.selloff_btc_7d_thresh == bt.SELLOFF_DEFAULT_THRESH
    assert not base.selloff


def test_p32_allow_flag_false_keeps_old_errors_and_true_requires_phase_budget():
    with pytest.raises(ValueError):
        mapped(phase_budget=(0, 8, 16), regime_scale_mode=b2f.REGIME_DEFENSIVE)
    with pytest.raises(ValueError):
        mapped(phase_budget=(0, 8, 16), resize_fraction=0.5)
    with pytest.raises(ValueError):  # True 时要求 phase_budget 已给出
        mapped(phase_budget_allow_regime_resize=True, regime_scale_mode=b2f.REGIME_DEFENSIVE, resize_fraction=0.5)
    rules = mapped(phase_budget=(0,), phase_budget_allow_regime_resize=True, regime_scale_mode=b2f.REGIME_DEFENSIVE, resize_fraction=0.5)
    assert rules.phase_budget == (0,) and rules.resize_fraction == 0.5


def test_p32_tranche_one_phase_with_regime_and_resize_is_bit_identical_to_a_path(smoke: SimpleNamespace) -> None:
    a = run(smoke, smoke.midnight, mapped(regime_scale_mode=b2f.REGIME_DEFENSIVE, resize_fraction=0.5), regime_scale=smoke.regime)
    b = run(smoke, smoke.midnight, mapped(phase_budget=(0,), phase_budget_allow_regime_resize=True, regime_scale_mode=b2f.REGIME_DEFENSIVE, resize_fraction=0.5), regime_scale=smoke.regime)
    assert_same(a, b)


def test_p32_selloff_rules_validation():
    with pytest.raises(ValueError):
        mapped(selloff_open_fraction=1.5)
    with pytest.raises(ValueError):
        mapped(selloff_open_fraction=0.5, selloff_btc_7d_thresh=0.0)
    with pytest.raises(ValueError):
        mapped(selloff_open_fraction=0.5, phase_budget=(0,))
    with pytest.raises(ValueError):
        mapped(selloff_btc_7d_thresh=-0.10)  # 阈值只在开关打开时允许非默认值
    rules = mapped(selloff_open_fraction=0.5, selloff_btc_7d_thresh=-0.10)
    assert rules.selloff is True and rules.selloff_open_fraction == 0.5


def test_p32_multi_tranche_conserves_sub_positions(smoke: SimpleNamespace) -> None:
    """多批 + Regime + 部分调仓：每个小时各子账之和 = 账户实仓（≤ 1e-13），账本恒等式成立。"""
    parts = [smoke.midnight, *(bt.Predictions(smoke.midnight.hour_idx + off, smoke.midnight.symbol_idx, smoke.midnight.y_hat + 0.0004 * math.sin(off), smoke.midnight.sigma_day) for off in (8, 16))]
    preds = bt.Predictions(np.concatenate([p.hour_idx for p in parts]), np.concatenate([p.symbol_idx for p in parts]), np.concatenate([p.y_hat for p in parts]), np.concatenate([p.sigma_day for p in parts]))
    rules = mapped(phase_budget=(0, 8, 16), phase_budget_allow_regime_resize=True, regime_scale_mode=b2f.REGIME_DEFENSIVE, resize_fraction=0.5)
    result = run(smoke, preds, rules, regime_scale=smoke.regime)
    budget = bt.evaluate(result, btc_ret={})["phase22c"]["phase_budget"]
    assert budget["n_budget_max_identity_error"] <= 1e-13  # 子账之和 = 账户实仓
    assert result.identity_error <= 1e-9 and result.fills.height > 0


# ======================================================================================
# 二、Track 1B：因果序列、暴跌防线语义
# ======================================================================================
def _panel(n_symbols: int = 3, n_hours: int = 400) -> un.DensePanel:
    """价格随机游走的合成稠密面板（高 / 低 / 开都围绕收盘；全部有效；资金费为零）。"""
    shape = (n_symbols, n_hours)
    rng = np.random.default_rng(11)
    close = np.cumprod(1.0 + 0.01 * rng.standard_normal(shape), axis=1)
    return un.DensePanel(
        symbols=("BTC/USDT:USDT", "A", "B")[:n_symbols], start=datetime(2021, 1, 1, tzinfo=UTC),
        open=close * (1.0 + 0.001 * rng.standard_normal(shape)), high=close * (1.0 + 0.002 * rng.random(shape)), low=close * (1.0 - 0.002 * rng.random(shape)),
        close=close, quote_volume=np.ones(shape), taker_buy_quote_volume=np.ones(shape), funding_rate=np.zeros(shape), valid=np.ones(shape, dtype=bool),
    )


def test_p32_causal_btc_168h_returns_formula_and_no_lookahead():
    dense = _panel()
    out = bt.causal_btc_168h_returns(dense, "BTC/USDT:USDT")
    assert out.shape == (dense.n_hours,) and np.all(np.isnan(out[:169])) and np.all(np.isfinite(out[169:]))
    for i in (169, 200, 399):
        assert out[i] == pytest.approx(dense.close[0, i - 1] / dense.close[0, i - 169] - 1.0, rel=0, abs=1e-15)
    cut = 300
    tampered = dataclasses.replace(dense, close=dense.close.copy())
    tampered.close[0, cut:] *= 1.5  # 篡改 cut 及之后的全部未来 K 线
    again = bt.causal_btc_168h_returns(tampered, "BTC/USDT:USDT")
    assert np.array_equal(out[:cut], again[:cut], equal_nan=True)
    invalid = dataclasses.replace(dense, valid=dense.valid.copy())
    invalid.valid[0, 250] = False
    assert np.isnan(bt.causal_btc_168h_returns(invalid, "BTC/USDT:USDT")[251])  # close[i − 1] 无效 → NaN


def test_p32_adjust_order_weight_selloff_only_scales_fresh_opens():
    rules = mapped(selloff_open_fraction=0.5)
    assert bt._adjust_order_weight(rules, bt.OPEN, 0.10, 0.0, selloff_active=True) == pytest.approx(0.05)
    assert bt._adjust_order_weight(rules, bt.OPEN, 0.10, 0.0, selloff_active=False) == 0.10
    assert bt._adjust_order_weight(rules, bt.OPEN, 0.10, 0.03, selloff_active=True) == 0.10  # 已有持仓：不是空仓新开
    for label in (bt.EXIT, bt.EXIT_FLIP, bt.REVERSE, bt.RESIZE, bt.EXIT_POOL):
        assert bt._adjust_order_weight(rules, label, 0.10, 0.03, selloff_active=True) == 0.10


def test_p32_selloff_off_is_bit_identical_and_on_only_touches_trigger_day_opens(smoke: SimpleNamespace) -> None:
    dense = smoke.dense
    base = run(smoke, smoke.midnight, mapped())
    with pytest.raises(ValueError):  # 开关关闭时给了序列 → 拒绝（关闭 = 原路径，不读）
        run(smoke, smoke.midnight, mapped(), selloff_returns=np.zeros(dense.n_hours))
    assert not any(key.startswith("n_selloff") for key in base.counts) and base.selloff is None
    # 合成面板的 168h 收益几乎不可能低于 −5%：人为造一个触发日（评估窗内第 3 个 UTC 00，之前已有成交）
    decisions = [h for h in range(dense.hour_index(smoke.world.oos_start), dense.n_hours, 24) if h >= 169]
    trigger = decisions[2]
    forced = np.full(dense.n_hours, np.nan)
    forced[trigger] = -0.10
    half = run(smoke, smoke.midnight, mapped(selloff_open_fraction=0.5), selloff_returns=forced)
    zero = run(smoke, smoke.midnight, mapped(selloff_open_fraction=0.0), selloff_returns=forced)
    assert half.selloff is not None and half.selloff["n_active_hours"] == 1
    assert half.counts[bt.SELLOFF_SCALED_COUNT] >= 0 and zero.counts[bt.SELLOFF_BLOCKED_COUNT] == zero.counts[bt.SELLOFF_SCALED_COUNT]
    # 触发日之前两者的成交与基准逐位相同；之后允许分叉
    before = lambda frame: frame.filter(frame["time"] < dense.time_of(trigger))  # noqa: E731
    assert before(half.fills).height > 0
    assert before(half.fills).equals(before(base.fills)) and before(zero.fills).equals(before(base.fills))
    assert half.counts[bt.SELLOFF_SCALED_COUNT] >= 1 and zero.counts[bt.SELLOFF_BLOCKED_COUNT] == zero.counts[bt.SELLOFF_SCALED_COUNT] >= 1


# ======================================================================================
# 三、Track 2：多空解耦网络与挤空头
# ======================================================================================
def test_p32_asym_param_count_is_exactly_13015_and_forward_shape():
    spec = als.AsymLsParams()
    assert als.param_count(28, spec) == 13015
    torch.manual_seed(0)
    model = als.build_asym_ls(spec, 28)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 13015
    out = model(torch.randn(5, 28))
    assert out.shape == (5, 6) and torch.isfinite(out).all()


def test_p32_mup_24h_window_and_no_lookahead():
    dense = _panel()
    hours = np.asarray([200, 260])
    syms = np.asarray([1, 2])
    mup = als.forward_mup_24h(dense, syms, hours)
    assert mup.shape == (2,)
    for k in range(2):
        expected = float(np.max(dense.high[syms[k], hours[k]:hours[k] + 24]) / dense.open[syms[k], hours[k]] - 1.0)
        assert mup[k] == pytest.approx(expected, rel=0, abs=1e-12)
    tampered = dataclasses.replace(dense, high=dense.high.copy(), low=dense.low.copy())
    tampered.high[1, 224:] *= 1.5  # ≥ t + 24h 的未来 K 线
    assert als.forward_mup_24h(tampered, syms[:1], hours[:1])[0] == pytest.approx(mup[0], rel=0, abs=1e-12)
    invalid = dataclasses.replace(dense, valid=dense.valid.copy())
    invalid.valid[1, 210] = False
    assert np.isnan(als.forward_mup_24h(invalid, syms[:1], hours[:1])[0])  # 窗口内有缺线 → NaN


def test_p32_sqgate_only_weakens_shorts_and_unif_short_uses_fit_constants():
    y = np.asarray([0.02, -0.01, -0.03, 0.0, 0.05])
    p = np.asarray([0.9, 0.95, 0.2, 0.5, 0.99])
    gated = als.sqgate(y, p, tau=0.5, kappa=0.75)
    assert gated[0] == y[0] and gated[3] == y[3] and gated[4] == y[4]  # 多头 / 零不动
    assert gated[1] > y[1] and gated[1] <= 0.0 and gated[2] == y[2]  # 空头被削弱、绝不翻正；p ≤ τ 不动
    consts = als.fit_constants(np.asarray([-0.02, -0.01, 0.03]), np.asarray([0.9, 0.3, 0.9]), quantile=0.8, kappa=0.75)
    assert consts["n_short_fit"] == 2 and consts["n_valid_p_sq_fit"] == 3 and 0.0 < consts["c_fit"] <= 1.0
    assert consts["tau_fit"] == pytest.approx(0.9)
    ctrl = als.unif_short(y, consts["c_fit"])
    assert ctrl[0] == y[0] and ctrl[1] < 0.0 and ctrl[1] == pytest.approx(y[1] * consts["c_fit"])


def test_p32_asym_transform_per_fold_constants(ce_cells=None):
    pred = np.asarray([0.1, -0.2, 0.3, -0.4])
    folds = np.asarray([0, 0, 1, 1])
    p_sq = np.asarray([0.9, 0.9, 0.1, 0.1])
    consts = {0: {"tau_fit": 0.5, "c_fit": 0.8}, 1: {"tau_fit": 0.5, "c_fit": 0.9}}
    out = ce.p32_asym_transform(pred, p_sq, folds, "sqgate", consts)
    assert out[0] == 0.1 and out[2] == 0.3 and out[1] > -0.2 and out[1] <= 0.0 and out[3] == -0.4
    unif = ce.p32_asym_transform(pred, p_sq, folds, "unif_short", consts)
    assert unif[1] == pytest.approx(-0.2 * 0.8) and unif[3] == pytest.approx(-0.4 * 0.9)


# ======================================================================================
# 四、Track 3：4H 聚合与 TCN
# ======================================================================================
def test_p32_aggregate_4h_bars_causality_mask_and_zero_staleness():
    rng = np.random.default_rng(3)
    seq = rng.standard_normal((7, 6, 168)).astype(np.float32)
    seq[:, 5, :] = 1.0
    bars = tca.aggregate_4h_bars(seq)
    assert bars.shape == (7, 6, 42)
    assert np.all(bars[:, 5, -1] == 1.0)  # 最后一块 = [t − 4h, t − 1h]，在全部 6 个 UTC 时点上都是 0 小时陈旧性
    # 通道 0 = 块内 1h 收益之和（截断 ±0.50）；通道 5 = 有效标志
    assert np.allclose(bars[:, 0, -1], np.clip(seq[:, 0, -4:].sum(axis=-1), -0.5, 0.5))
    holed = seq.copy()
    holed[0, 5, -2:] = 0.0  # 最后一块只有 2 个有效小时 → 仍有效（cnt ≥ 2）
    holed[1, 5, -3:] = 0.0  # 只有 1 个有效小时 → 整块屏蔽
    again = tca.aggregate_4h_bars(holed)
    assert again[0, 5, -1] == 1.0 and again[1, 5, -1] == 0.0 and np.all(again[1, :5, -1] == 0.0)
    # 因果性：改动 [t − 4h, t − 1h] 之外的槽位不影响最后一块
    changed = seq.copy()
    changed[:, :, :-4] *= 3.0
    assert np.array_equal(tca.aggregate_4h_bars(changed)[:, :, -1], bars[:, :, -1])


def test_p32_tcn_ca_param_count_exactly_16365_and_no_lookahead():
    spec = tca.TcnCaParams()
    assert tca.param_count(spec) == 16365
    torch.manual_seed(0)
    model = tca.build_tcn_ca(spec)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 16365
    x = torch.randn(4, 6, 42)
    x[:, 5, :] = 1.0
    model.eval()
    with torch.no_grad():
        base = model(x)
        assert base.shape == (4, 5) and torch.isfinite(base).all()
        moved = x.clone()  # 输入只含 [t − 168h, t − 1h]：改动最近的槽位会改变输出（网络确实在读序列）
        moved[:, 0, -1] += 1.0
        assert not torch.equal(model(moved), model(x))


# ======================================================================================
# 五、compare_phase32 的纯函数
# ======================================================================================
def _facts(utc00: float, six: float, six_min: float, s15: float, mdd: float = -0.10, rng: float = 0.05, rev: float = -0.20) -> dict:
    return {"utc00_08": utc00, "utc00_15": s15, "six_phase_median": six, "six_phase_min": six_min, "mdd": mdd, "seed_range": rng, "reversal_sum": rev,
            "six_phase_per_phase": {str(h): six for h in bt.PHASE_HOURS}, "m123": {"M1": 1.0, "M2": 1.0, "M3": 1.0, "gap": 0.0},
            "reversal": {"windows": {k: {"median": rev / 5} for k in ("a", "b", "c", "d", "e")}, "sum": {"median": rev}}, "ann_turnover": 60.0}


def test_p32_gate_tranche_truth_table():
    adv = {"REGIME_D": {g: {"p95": 1.0, "median": 0.1} for g in cp.GROUPS}, "p32_tranche3_regd": {g: {"p95": 0.5, "median": 0.1} for g in cp.GROUPS}}
    small = {"p32_tranche3_regd_k3000_u10": {"g2": {"rejected": {"share_of_requested": 0.05}}}}
    facts = {"p32_tranche3_regd": _facts(1.55, 1.3, 1.0, 1.35)}
    gate = cp.gate_tranche32(facts, adv, small)
    assert gate["candidates"]["p32_tranche3_regd"]["passed"] and gate["passed"] and gate["Tranche_best"] == "p32_tranche3_regd"
    facts["p32_tranche3_regd"] = _facts(1.55, 1.3, 1.0, 1.35, mdd=-0.14)
    assert not cp.gate_tranche32(facts, adv, small)["candidates"]["p32_tranche3_regd"]["passed"]  # MDD 过深
    adv["p32_tranche3_regd"] = {g: {"p95": 0.7, "median": 0.1} for g in cp.GROUPS}
    facts["p32_tranche3_regd"] = _facts(1.55, 1.3, 1.0, 1.35)
    assert not cp.gate_tranche32(facts, adv, small)["candidates"]["p32_tranche3_regd"]["passed"]  # P95 只降 30%


def test_p32_gate_selloff_and_asym_truth_tables():
    ref = _facts(1.6438, 1.176, 0.959, 1.4624, mdd=-0.126, rev=-0.2705)
    facts = {"REGIME_D": ref, "p32_selloff_open50_regd": _facts(1.63, 1.33, 1.05, 1.45, mdd=-0.12, rev=-0.25)}
    bills = {"p32_selloff_open50_regd": {}}
    big = {"p32_selloff_open50_regd": {"median_loss_share": 0.01}}
    delta = {"p32_selloff_open50_regd": {g: 0.001 for g in cp.GROUPS}}
    gate = cp.gate_selloff32(facts, bills, big, delta)
    assert gate["candidates"]["p32_selloff_open50_regd"]["passed"] and gate["Selloff_best"] == "p32_selloff_open50_regd"
    delta["p32_selloff_open50_regd"] = {g: -0.001 for g in cp.GROUPS}
    assert not cp.gate_selloff32(facts, bills, big, delta)["passed"]  # 触发日累计变差
    facts.update({"p32_mlp_asym_dir": _facts(1.30, 1.25, 0.9, 1.0, rng=0.2), "p32_mlp_asym_sqgate": _facts(1.30, 1.25, 0.9, 1.0, rng=0.2), "p32_mlp_asym_unif_short": _facts(1.25, 1.20, 0.9, 1.0, rng=0.2),
                  "p32_blend_asym_dir_regd": _facts(1.70, 1.30, 1.0, 1.47), "p32_blend_asym_sqgate_regd": _facts(1.70, 1.30, 1.0, 1.47)})
    worst = {"p32_mlp_asym_sqgate": {"mean_loss": -50.0}, "p32_mlp_asym_unif_short": {"mean_loss": -80.0}}
    gate = cp.gate_asym32(facts, 0.60, worst, {"p32_blend_asym_dir_regd": 0.1, "p32_blend_asym_sqgate_regd": 0.1})
    assert set(gate["standalone_passed"]) == {"dir", "sqgate"} and gate["passed"] and gate["Asym_best"] == "sqgate"
    gate = cp.gate_asym32(facts, 0.50, worst, {"p32_blend_asym_dir_regd": 0.1, "p32_blend_asym_sqgate_regd": 0.1})  # AUROC 不过 → sqgate 单腿不过
    assert gate["standalone_passed"] == ["dir"] and gate["Asym_best"] == "dir"


def test_p32_gate_blend3_and_q_v4_plan():
    facts = {"TCN": _facts(1.0, 0.9, 0.8, 0.8), "p32_blend3_eq_regd": _facts(1.70, 1.30, 1.0, 1.47)}
    single = {"median_abs_vs_mlp": 0.70}
    partial = {"full": {"median": 0.01, "n_positive": 13}}
    gate = cp.gate_blend3_32(facts, single, partial, {"p32_blend3_eq_regd": 0.1})
    assert gate["single_passed"] and gate["passed"] and gate["Blend3_best"] == "p32_blend3_eq_regd"
    gate = cp.gate_blend3_32(facts, single, {"full": {"median": 0.01, "n_positive": 11}}, {"p32_blend3_eq_regd": 0.1})
    assert not gate["single_passed"]
    plan = cp.q_v4_plan({"passed": True}, {"passed": True, "Selloff_best": "p32_selloff_open50_regd"}, {"passed": False}, {"passed": False})
    assert plan["triggered"] and plan["picked"] == [("selloff", "p32_selloff_open50_regd")] and plan["legs"] == [("selloff", "p32_selloff_open50_regd")]
    plan = cp.q_v4_plan({"passed": False}, {"passed": False}, {"passed": True, "Asym_best": "dir"}, {"passed": True, "Blend3_best": "p32_blend3_eq_regd"})
    assert plan["n_tracks_passed"] == 2 and [k for k, _ in plan["picked"]] == ["asym", "blend3"]
    assert not cp.q_v4_plan({}, {}, {}, {})["triggered"]


def test_p32_yearly_loyo_and_seal_check():
    days = [f"2021-{m:02d}-{d:02d}" for m in range(3, 13) for d in range(1, 29)] + [f"2022-{m:02d}-{d:02d}" for m in range(1, 13) for d in range(1, 29)]
    rng = np.random.default_rng(5)
    returns = rng.standard_normal(len(days)) * 0.01
    daily = {g: (days, returns + 0.0001 * k) for k, g in enumerate(cp.GROUPS)}
    out = cp.yearly_loyo(daily)
    assert set(out["years"]) == {str(y) for y in cp.YEARS} and out["years"]["2023"]["n_days"] == 0 and out["years"]["2023"]["mean_sharpe"] is None
    assert out["years"]["2021"]["n_days"] == 280 and out["loyo"]["2021"]["mean_sharpe"] != out["loyo"]["2022"]["mean_sharpe"]
    diff = cp.diff_yearly(out, out)
    assert all(abs(v) < 1e-12 for v in diff["loyo"].values())
    # 修订 01 Part B P1-2：封存核验升级为完整日历核验——正例必须恰是登记的开发日历（1,918 天），截断 / 乱序 / 首部藏 2026-06-01 一律拒绝
    full = cp.expected_calendar("full")
    summary = {"window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": full}}}}}
    assert cp._seal_check({"a": summary})["sealed"]
    bad = {"window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00"}, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": ["2026-05-31", "2026-06-01"]}}}}}
    assert not cp._seal_check({"a": bad})["sealed"]
    assert not cp._seal_check({"a": {**summary, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": full[:-2]}}}}}})["sealed"]
    assert not cp._seal_check({"a": {**summary, "groups": {"g1": {"levels": {"0.0800%": {"daily_dates": ["2026-06-01", *full[1:]]}}}}}})["sealed"]


def test_p32_leg_table_pnl_and_bucket_audit_on_synthetic_fills():
    dense = _panel(n_hours=600)
    fills = pl.DataFrame({
        "time": [dense.time_of(200), dense.time_of(260), dense.time_of(300), dense.time_of(350)], "symbol": ["A", "A", "A", "A"], "kind": ["open", "resize", "exit", "open"],
        "price": [100.0, 110.0, 120.0, 130.0], "qty_delta": [1.0, 1.0, -2.0, 1.0], "notional": [100.0, 110.0, 240.0, 130.0], "fee_rate": [0.001] * 4,
        "fee": [0.1, 0.11, 0.24, 0.13], "weight": [0.1, 0.2, 0.0, 0.1], "priced_by": ["open"] * 4,
    })
    legs = ce.p32_leg_table(dense, fills)
    assert len(legs) == 2 and legs[0]["prior"] == 0 and legs[0]["first"] == 0 and legs[0]["last"] == 1 and legs[0]["exit_hour"] == 300
    cache: dict = {}
    pnl = ce.p32_leg_pnl(dense, 1, legs[0]["legs"], 0, 1, 200, 300, cache)
    assert pnl["price_pnl"] == pytest.approx(1.0 * (110.0 - 100.0) + 2.0 * (120.0 - 110.0), rel=0, abs=1e-9)
    assert pnl["fees"] == pytest.approx(0.1 + 0.11 + 0.24)  # 建仓 + 调仓 + 纯平仓的手续费（窗口终点恰是了结小时）
    days = {"hours": [200], "dates": ["x"], "trigger": [True], "v_day": [True], "n_days": 1, "n_trigger": 1, "n_v": 1, "n_non_v": 0, "rule": {}}
    audit = ce.p32_bucket_audit(dense, days, {"g1": fills}, 1.0)
    cell = audit["groups"]["g1"]["v"]["OPEN_LONG"]
    assert cell["n_legs"] == 1 and cell["full_net_pnl"] == pytest.approx(pnl["net_pnl"] * 1e4, rel=0, abs=1e-6)


def test_p32_register_matrix_cells_match_builder(tmp_path):
    matrix = ce.p32_load_matrix(REPO_ROOT)
    ids = [cell.id for cell in ce.p32_tranche_cells(matrix)]
    assert ids == ["p32_tranche1_check", "p32_tranche3_raw", "p32_tranche3_regd", "p32_tranche6_regd"]
    assert [cell.selloff for cell in ce.p32_selloff_cells(matrix)] == [0.5, 0.5, 0.0, 0.5]
    asym = ce.p32_asym_cells(matrix)
    assert [c.asym_mode for c in asym] == ["dir", "sqgate", "unif_short", "dir", "sqgate", "unif_short"] and asym[3].sides == (("p23_lgbm_base_v2", 0.5),)
    assert [c.id for c in ce.p32_tcn_cells(matrix)] == ["p32_blend_lgbm_tcn_regd", "p32_blend3_eq_raw", "p32_blend3_eq_regd"]
    assert len(ce.p32_tcn_cells(matrix, asym_best="sqgate")) == 4


# ======================================================================================
# 十、联合层：偏秩相关的同式实现与 AI 腿的暴跌防线校验
# ======================================================================================
def test_p32_partial_rank_corr_is_the_phase31a_formula_bit_for_bit():
    """联合层与阶段三十一-A 的归因线双向隔离（源码互不提及），偏秩相关在联合层就地实现：并列平均秩 / Pearson / 偏秩相关 / 时点块四件与
    ``src/alpha_lab/partial_corr.py`` 在带并列值与非有限值的随机样本上逐位相同。"""
    from src.alpha_lab import partial_corr as reference

    rng = np.random.default_rng(32)
    for n in (8, 37, 210):
        probe = np.round(rng.standard_normal(n), 1)  # 一位小数 → 大量并列值
        label = np.round(rng.standard_normal(n), 1)
        controls = [np.round(rng.standard_normal(n), 1), rng.integers(0, 4, n).astype(np.float64)]
        assert np.array_equal(cp._avg_ranks(probe), reference.avg_ranks(probe))
        assert cp._pearson(probe, label) == reference._pearson(probe, label)
        assert cp._partial_rank_corr(probe, label, controls) == reference.partial_rank_corr(probe, label, controls)
    days = ["2024-01-01"] * 3 + ["2024-01-02"] * 5 + ["2024-01-04"]
    assert cp._day_blocks(days) == reference.day_blocks(days) and cp.PARTIAL_MIN_MEMBERS == reference.MIN_MEMBERS


def test_p32_ai_leg_selloff_sequence_is_required_only_when_the_switch_is_on(smoke: SimpleNamespace) -> None:
    """联合账户的 AI 腿与独立 AI 线同一套核对：开关关闭时给了序列 → 拒绝（关闭 = 原路径）；打开时必须给与稠密面板同一小时轴的序列。"""
    from src.joint import quad_pillar as qp

    series = bt.causal_btc_168h_returns(smoke.dense, smoke.params.btc_symbol)
    with pytest.raises(ValueError):
        qp.AiLeg(smoke.dense, smoke.pools, smoke.midnight, mapped(), COST, selloff_returns=series)
    with pytest.raises(ValueError):
        qp.AiLeg(smoke.dense, smoke.pools, smoke.midnight, mapped(selloff_open_fraction=0.5), COST)
    with pytest.raises(ValueError):
        qp.AiLeg(smoke.dense, smoke.pools, smoke.midnight, mapped(selloff_open_fraction=0.5), COST, selloff_returns=series[:-1])
    leg = qp.AiLeg(smoke.dense, smoke.pools, smoke.midnight, mapped(selloff_open_fraction=0.5), COST, selloff_returns=series)
    assert leg.selloff_rows == [] and leg.selloff_returns.shape == (smoke.dense.n_hours,)
    hour = next(h for h in range(smoke.dense.hour_index(smoke.world.oos_start), smoke.dense.n_hours, 24) if h >= 169)
    leg.selloff_returns[hour] = -0.1  # 触发小时：按面板下标查到的三件与独立 AI 线同一算式
    state = leg._selloff_at(hour)
    assert state["selloff_active"] is True and state["selloff_ret"] == -0.1 and state["selloff_rows"] is leg.selloff_rows  # 逐笔事件由 _phase10_decision 追加
    assert leg._selloff_at(hour + 1)["selloff_active"] is False and leg.selloff_rows == []


def test_p32_partial_rank_18_splits_by_decision_timestamp_not_by_day(tmp_path):
    """18 格 = 3 组 × 6 个决策时点：时点块必须按「日期 + 小时」切——按日期切块时每个块的首个时点都是 UTC 00，其余五个相位会被整块跳过（只剩 3 格）。"""
    rng = np.random.default_rng(321)
    stamps = [datetime(2024, 1, 1, h, tzinfo=UTC) + __import__("datetime").timedelta(days=d) for d in range(40) for h in (0, 4, 8, 12, 16, 20)]
    for group, run in (("g1", "probe"), ("g2", "probe"), ("g3", "probe"), ("g1", "ctrl"), ("g2", "ctrl"), ("g3", "ctrl")):
        n_members = 12
        frame = pl.DataFrame({
            "timestamp": [s for s in stamps for _ in range(n_members)], "symbol": [f"S{m}" for _ in stamps for m in range(n_members)],
            "fold": [0] * (len(stamps) * n_members), "y_true": rng.standard_normal(len(stamps) * n_members),
            "y_hat": rng.standard_normal(len(stamps) * n_members),
        })
        (tmp_path / ce.LOCAL_ROOT / run).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(tmp_path / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet")
    early = cp._day_blocks(["2024-01-01", "2024-01-01", "2024-01-02"])
    assert early == [(0, 2, "2024-01-01"), (2, 3, "2024-01-02")]
    out = cp.partial_rank_18(tmp_path, "probe", ("ctrl",))
    assert sorted(out["cells"]) == sorted(f"g{g}@{h:02d}" for g in (1, 2, 3) for h in (0, 4, 8, 12, 16, 20))
    assert all(cell["n_timestamps"] == 40 for cell in out["cells"].values()) and out["full"]["n_cells"] == 18


def test_p32_squeeze_probs_align_by_key_not_by_file_order(tmp_path):
    """组级挤空概率文件按 (折号, 时点, 合约) 升序落盘、与样本表的币池成员顺序不同：必须按键对齐回成员行序（第一版按文件顺序逐行比对，
    真实开发面板上 6 个 Track 2 格全部在第一格被拒、零格落盘）。"""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    hour_idx, symbol_idx = np.zeros(15, dtype=np.int64), np.zeros(15, dtype=np.int64)
    hour_idx[10:], symbol_idx[10:] = [0, 0, 24, 24, 24], [2, 0, 1, 2, 0]  # 样本表行 10 ~ 14 是这个组的测试行
    table = SimpleNamespace(start=start, hour_idx=hour_idx, symbol_idx=symbol_idx, symbols=["A", "B", "C"])
    members = {"g1": {"rows": np.array([10, 11, 12, 13, 14]), "fold_ids": np.array([0, 0, 1, 1, 1], dtype=np.int32)}}
    (tmp_path / ce.LOCAL_ROOT / "p32_mlp_asym_ls").mkdir(parents=True)
    stamps = [start + __import__("datetime").timedelta(hours=int(h)) for h in hour_idx[10:]]
    names = [table.symbols[j] for j in symbol_idx[10:]]
    rows = list(zip(stamps, names, members["g1"]["fold_ids"], [0.1, 0.2, 0.3, 0.4, 0.5], strict=True))
    shuffled = [rows[2], rows[0], rows[4], rows[1], rows[3]]  # 文件顺序 ≠ 成员行序
    pl.DataFrame({"timestamp": [r[0] for r in shuffled], "symbol": [r[1] for r in shuffled], "fold": [r[2] for r in shuffled], "p_sq": [r[3] for r in shuffled]},
                 schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "fold": pl.Int32, "p_sq": pl.Float64}).write_parquet(tmp_path / ce.LOCAL_ROOT / "p32_mlp_asym_ls" / "squeeze_probs_g1.parquet")
    worlds = object.__new__(ce.P32Worlds)
    worlds.root, worlds.squeeze = tmp_path, {}
    worlds.members_for = lambda run, *, alt, world: members  # type: ignore[method-assign]
    out = worlds.squeeze_probs("p32_mlp_asym_ls", alt=False, world=SimpleNamespace(table=table))
    assert np.array_equal(out["g1"]["p_sq"], np.array([0.1, 0.2, 0.3, 0.4, 0.5])) and np.array_equal(out["g1"]["fold"], members["g1"]["fold_ids"])
    # 缺一行 → 拒绝（不能悄悄用 NaN 进门控）
    bad = pl.read_parquet(tmp_path / ce.LOCAL_ROOT / "p32_mlp_asym_ls" / "squeeze_probs_g1.parquet").head(4)
    bad.write_parquet(tmp_path / ce.LOCAL_ROOT / "p32_mlp_asym_ls" / "squeeze_probs_g1.parquet")
    worlds.squeeze = {}
    with pytest.raises(ValueError):
        worlds.squeeze_probs("p32_mlp_asym_ls", alt=False, world=SimpleNamespace(table=table))
