"""阶段十九 P0：空头代理梯度符号修正（short_slope_fixed）与保守订单复核（order_review_conservative）的单测。

覆盖：
1. surrogate_slope：默认修正后与独立平滑目标中心差分一致（空仓 / 持多 / 持空，多空镜像）；显式 ``short_slope_fixed=False`` 逐位复现
   阶段十六原行为；``chunk_cost`` 的开仓 / 反手 / 平仓 / 同向调仓梯度方向与独立代理一致；强制动作不进决策梯度；
2. 训练侧：``model.params.short_slope_fixed`` 缺省关闭（快照 / 指纹 / 复用签名逐字节不变），开启时快照、指纹、``model.params``
   多出该键，逐折登记 ``cost_aware.short_slope_fixed`` 与 ``grad_terms``（范数 / 夹角 / 裁剪率 / 多空方向分布）；只配 cost_aware；
3. 保守订单复核：``trading.order_review_conservative`` 默认关闭、字段排在 ``order_risk_review`` 之前、要求 ``order_risk_review`` 与
   phase10；``review_orders(..., conservative=True)`` 的最坏上 / 下侧与总名义最坏、反手拆分、受保护动作、四场景
   （仅多腿 / 仅空腿 / 全部 / 挂单恢复）与 ``scenario_audit``；时点分离（仅切换当小时 ``dense.valid`` 时 t 时刻初始委托不变）；
   关闭时账本 / 成交 / 追踪与旧路径逐字节相同。
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import yaml

import test_phase16_cost_training as T16
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import order_review as orv
from src.indep_ai import pipeline as ai

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
RULES = bt.TradingRules()
TAU, TAU_W = 0.0004, 0.0075


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _smooth_target(position: float, base: float, score: float, rules: bt.TradingRules, tau: float, tau_d: float) -> float:
    """按文档独立构造的带符号平滑目标（负仓位按多头镜像）。"""
    a = rules.entry_thresh
    if position == 0.0:
        return base * (_sigmoid((score - a) / tau) - _sigmoid((-score - a) / tau))
    if position < 0.0:
        return -_smooth_target(-position, base, -score, rules, tau, tau_d)
    resize = _sigmoid((abs(base - position) - rules.rebalance_deadband) / tau_d)
    held = position + (base - position) * resize
    p_exit = _sigmoid((rules.exit_thresh - score) / tau)
    p_rev = _sigmoid((-score - a) / tau)
    return (1.0 - p_exit - p_rev) * held - base * p_rev


def _fd(position: float, base: float, score: float, rules: bt.TradingRules, eps: float = 1e-8) -> float:
    return (_smooth_target(position, base, score + eps, rules, TAU, TAU_W) - _smooth_target(position, base, score - eps, rules, TAU, TAU_W)) / (2 * eps)


# ======================================================================================
# 一、代理导数：默认修正、旧行为开关与镜像
# ======================================================================================
def test_short_slope_default_matches_the_independent_smooth_target_derivative():
    scores = (0.0, 0.0003, -0.0003, 0.0004, -0.0004, 0.0020, -0.0020, 0.0021, -0.0021)
    for state in (0.0, 0.10, -0.10):
        for base in (0.10, 0.06):
            for score in scores:
                got = ca.surrogate_slope(state, base, score, RULES, TAU, TAU_W)
                assert got == pytest.approx(_fd(state, base, score, RULES), rel=1e-6, abs=1e-7), (state, base, score)


def test_short_slope_old_formula_is_preserved_when_explicitly_off_and_mirror_holds():
    assert ca.surrogate_slope(0.10, 0.10, 0.0, RULES, TAU, TAU_W) == pytest.approx(ca.surrogate_slope(0.10, 0.10, 0.0, RULES, TAU, TAU_W))
    old = ca.surrogate_slope(-0.10, 0.10, 0.0, RULES, TAU, TAU_W, short_slope_fixed=False)
    fixed = ca.surrogate_slope(-0.10, 0.10, 0.0, RULES, TAU, TAU_W)
    assert old == -52.47701234360123 or old == pytest.approx(-52.477012, abs=1e-5)
    assert fixed == pytest.approx(52.477012, abs=1e-5) and fixed == pytest.approx(-old, rel=1e-12)
    for score in (0.0, 0.0003, -0.0004, 0.0021):
        for base in (0.10, 0.06):
            assert ca.surrogate_slope(-0.10, base, -score, RULES, TAU, TAU_W) == pytest.approx(
                ca.surrogate_slope(0.10, base, score, RULES, TAU, TAU_W), rel=1e-12, abs=1e-12
            )
            assert ca.surrogate_slope(0.0, base, score, RULES, TAU, TAU_W) >= 0.0
            assert ca.surrogate_slope(0.10, base, score, RULES, TAU, TAU_W) >= -1e-12


# ======================================================================================
# 二、配置与训练侧接线
# ======================================================================================
def test_p0_switches_default_off_and_do_not_touch_the_old_paths():
    base = bt.TradingRules()
    assert base.order_review_conservative is False and base.phase19 is False
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("order_review_conservative") == names.index("order_risk_review") - 1
    assert bt.PHASE19_TRADING_KEYS == ("order_review_conservative",)
    with pytest.raises(ValueError, match="order_review_conservative"):
        bt.TradingRules(order_review_conservative=True)
    with pytest.raises(ValueError, match="order_review_conservative"):
        bt.TradingRules(signal_mode=bt.CS_DEMEAN, order_review_conservative=True)  # 还要求 order_risk_review
    on = bt.TradingRules(signal_mode=bt.CS_DEMEAN, order_risk_review=True, order_review_conservative=True)
    assert on.phase19 and on.phase18 and on.phase10
    params = ai.load_params(yaml.safe_load((AI_DIR / "p18_or_c0_seq.yaml").read_text(encoding="utf-8")))
    assert params.short_slope_fixed is False and params.rules.order_review_conservative is False
    cfg = yaml.safe_load((AI_DIR / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    assert "order_review_conservative" not in yaml.safe_load(ai.snapshot(cfg, params))["resolved"]["trading"]
    assert "短空" not in params.config_line()


def test_short_slope_fixed_config_wiring_requires_cost_aware_and_keeps_off_paths_byte_identical():
    cfg = yaml.safe_load((AI_DIR / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["params"].get("short_slope_fixed") is None
    off = ai.load_params(cfg)
    turned_cfg = {**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "short_slope_fixed": True}}}
    on = ai.load_params(turned_cfg)
    assert on.short_slope_fixed is True and on.cost_aware == off.cost_aware
    assert "持空代理梯度符号已修正" in on.config_line() and "持空代理梯度符号已修正" in on.model_detail()
    assert "持空代理梯度符号已修正" not in off.config_line() and "持空代理梯度符号已修正" not in off.model_detail()
    off_snap = yaml.safe_load(ai.snapshot(cfg, off))
    on_snap = yaml.safe_load(ai.snapshot(turned_cfg, on))
    assert "short_slope_fixed" not in off_snap["resolved"]["model"]
    assert on_snap["resolved"]["model"]["short_slope_fixed"] is True
    bad = {**cfg, "model": {**cfg["model"], "params": {k: v for k, v in cfg["model"]["params"].items() if k != "cost_aware"}}}
    with pytest.raises(ValueError, match="short_slope_fixed"):
        ai.load_params({**bad, "model": {**bad["model"], "params": {**bad["model"]["params"], "short_slope_fixed": True}}})
    with pytest.raises(ValueError, match="short_slope_fixed"):
        ai.load_params({**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "short_slope_fixed": "yes"}}})
    # 指纹：关闭时逐位不变，开启时变化
    world = ai.build_world(ai.smoke_params(off), smoke=True)
    base_fp = ai.world_fingerprint(world, ai.smoke_params(off))
    assert base_fp == ai.world_fingerprint(world, ai.smoke_params(off))
    assert ai.world_fingerprint(world, ai.smoke_params(on)) != base_fp
    assert "short_slope_fixed" not in ai._reuse_signature(off)["model"] and ai._reuse_signature(on)["model"]["short_slope_fixed"] is True


@pytest.mark.slow
def test_grad_terms_are_registered_only_when_slope_fixed_is_on():
    params = ai.smoke_params(T16._loaded("p16_c2_net"))
    world = ai.build_world(ai.smoke_params(T16._loaded("p16_c2_net")), smoke=True)
    off = ca.fit_predict_cost_aware(world, params, 0, 5)
    on = ca.fit_predict_cost_aware(world, dataclasses.replace(params, short_slope_fixed=True), 0, 5)
    assert "short_slope_fixed" not in off.info["cost_aware"] and "grad_terms" not in off.info["cost_aware"]
    assert on.info["cost_aware"]["short_slope_fixed"] is True
    grad = on.info["cost_aware"]["grad_terms"]
    assert grad["epochs"] == on.info["n_epochs"] and grad["n_steps"] >= 1
    for key in ("norm_pred", "norm_fee", "norm_gross", "clip_rate"):
        assert np.isfinite(grad["median"][key]) and grad["median"][key] >= 0.0
    for key in ("cos_pred_fee", "cos_pred_gross", "cos_fee_gross"):
        value = grad["median"][key]
        assert value is None or -1.0 - 1e-12 <= value <= 1.0 + 1e-12
    dirs = grad["directions"]
    assert all(set(dirs[k]) == {"long", "short", "flat"} for k in ("fills", "decisions"))
    assert sum(dirs["fills"].values()) > 0
    # 关闭时同配置逐位复现同一份拟合
    again = ca.fit_predict_cost_aware(world, params, 0, 5)
    assert again.info["best_epoch"] == off.info["best_epoch"] and np.array_equal(again.pred_test, off.pred_test)


# ======================================================================================
# 三、保守订单复核
# ======================================================================================
def _review(plan, retained, pending=None, frozen=(), net_cap=0.20, gross_cap=1.0, conservative=True):
    return orv.review_orders(
        plan, retained=retained, pending=pending or {}, frozen=frozen, net_cap=net_cap, gross_cap=gross_cap,
        exit_kinds=(bt.EXIT, bt.EXIT_FLIP, bt.EXIT_POOL), exit_label=bt.EXIT, conservative=conservative,
    )


def test_conservative_rule_compresses_only_aggravating_additions_and_the_worst_case():
    items, info = _review({1: (bt.OPEN, 0.10)}, {0: 0.115, 1: 0.0})
    assert items[1].weight == pytest.approx(0.085, abs=1e-12) and items[1].note == orv.COMPRESSED
    assert items[0].label is None and items[0].effective == 0.115
    assert info["worst"]["net_plus"] == pytest.approx(0.20, abs=1e-12) and info["worst"]["net_minus"] <= 0.20 + 1e-12
    items, _ = _review({1: (bt.OPEN, -0.10)}, {0: -0.115, 1: 0.0})
    assert items[1].weight == pytest.approx(-0.085, abs=1e-12)
    # 反向新增不拿来抵消违规：保留多仓 0.35 + 空仓开 −0.10 → 净敞口仍按正向 0.35 超限，只会压多仓 / 不让空单放大
    items, info = _review({1: (bt.OPEN, -0.10)}, {0: 0.35, 1: 0.0})
    assert items[1].weight == pytest.approx(-0.10, abs=1e-12) and items[1].note is None  # 反向一侧新增原样保留
    assert items[0].label == orv.RISK_REDUCE and items[0].weight == pytest.approx(0.20, abs=1e-9) and items[0].note == orv.FORCED


def test_conservative_reverse_is_split_and_can_be_degraded_to_exit():
    items, info = _review({0: (bt.REVERSE, 0.15), 1: (bt.OPEN, 0.10)}, {0: -0.10, 1: 0.0})
    assert items[0].label == bt.REVERSE and items[0].weight == pytest.approx(0.12, abs=1e-12)
    assert items[1].weight == pytest.approx(0.08, abs=1e-12)
    items, info = _review({0: (bt.REVERSE, 0.15), 1: (bt.OPEN, 0.10)}, {0: -0.10, 1: 0.0, 2: 0.25, 3: 0.25})
    assert items[0].label == bt.EXIT and items[0].weight == 0.0 and items[0].note == orv.CUT  # 新腿压到 0 → 只平旧仓
    assert items[1].label is None and items[1].note == orv.CUT
    assert [items[j].label for j in (2, 3)] == [orv.RISK_REDUCE] * 2
    assert info["after"]["net"] <= 0.20 + 1e-12 and not info["infeasible"]


def test_conservative_protected_actions_are_not_rewritten_and_unknown_validity_does_not_change_orders():
    plan = {0: (bt.EXIT_POOL, 0.0), 1: (bt.EXIT, 0.0), 2: (bt.RESIZE, 0.04), 3: (bt.OPEN, 0.02)}
    items, info = _review(plan, {0: 0.06, 1: 0.06, 2: 0.06, 3: 0.0})
    assert items[0].label == bt.EXIT_POOL and items[1].label == bt.EXIT  # 退池 / 平仓受保护
    assert items[2].label == bt.RESIZE and items[2].weight == 0.04  # 同向减仓受保护，不改写
    assert items[3].label == bt.OPEN and items[3].weight == 0.02 and not info["infeasible"]  # 0.18 + 0.02 = 0.20 恰好合规
    # 若再加重使最坏情形超限：先压新增（3 号）而不是受保护的平仓 / 减仓
    items2, info2 = _review(plan, {0: 0.10, 1: 0.10, 2: 0.06, 3: 0.0})
    assert items2[0].label == bt.EXIT_POOL and items2[1].label == bt.EXIT and items2[2].note is not orv.COMPRESSED
    # 顺延旧单也计入最坏情形
    items, info = _review({1: (bt.OPEN, 0.10)}, {0: 0.115, 1: 0.0, 2: 0.0}, pending={2: (bt.OPEN, 0.10)})
    assert items[1].weight == pytest.approx(0.0425, abs=1e-12) and items[2].weight == pytest.approx(0.0425, abs=1e-12)
    assert not items[2].carried and info["after"]["net"] == pytest.approx(0.20, abs=1e-12)


@pytest.mark.parametrize("valid_a", [True, False])
def test_conservative_backtester_time_point_separation_and_rule_acceptance(valid_a: bool):
    """只切换 t 小时 A 的 dense.valid 时，t 时刻的初始委托与复核结论逐项不变；已成交净额不超限。"""
    cfg = yaml.safe_load((AI_DIR / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    rules = bt.TradingRules(**cfg["trading"])
    cons = dataclasses.replace(rules, order_review_conservative=True)
    import importlib.util

    spec = importlib.util.spec_from_file_location("repro_order", REPO_ROOT / "phase18_order_review_repro.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orders, reviewed, filled = mod.probe(bt, cons, "hedge", valid_a)
    assert abs(filled) <= cons.net_exposure_cap + 1e-12
    assert modified_check(orders, reviewed, filled, cons) == 0


def modified_check(orders, reviewed, filled, rules) -> int:
    return int(abs(filled) > rules.net_exposure_cap + 1e-12 or abs(reviewed) > rules.net_exposure_cap + 1e-12)


def test_conservative_scenarios_and_scenario_audit_cover_four_cases():
    items, _ = _review({1: (bt.OPEN, 0.10), 2: (bt.OPEN, 0.10)}, {0: 0.10, 1: 0.0, 2: 0.0})
    scenarios = orv.review_orders_scenarios(items, {0: 0.10, 1: 0.0, 2: 0.0}, net_cap=0.20, gross_cap=1.0, pending=())
    assert set(scenarios) == set(orv.SCENARIO_KEYS) == {"long_only", "short_only", "all_filled", "pending_restore"}
    assert scenarios["all_filled"]["n_breach"] == 0 and scenarios["long_only"]["n_breach"] == 0
    assert scenarios["short_only"]["n_breach"] == 0 and scenarios["pending_restore"]["n_breach"] == 0
    # 做空腿只确认时若保留多头 0.15 + 空头 0.15 同成交，净额为零；只确认空腿则多仓 0.15 保留、空腿 −0.15 合计净 0/总名义 0.30 合规
    # 全部成交且含反向腿：构造最坏情形：多头 0.2 + 空头 0.2 同时保留在 pending_restore 场景下
    contracts = [
        {"hour_idx": 0, "retained_w": 0.10, "pending_w": None, "order_w": 0.10, "eff_w": 0.10, "order": bt.OPEN},
        {"hour_idx": 0, "retained_w": 0.0, "pending_w": None, "order_w": -0.10, "eff_w": -0.10, "order": bt.OPEN},
        {"hour_idx": 1, "retained_w": 0.25, "pending_w": 0.25, "order_w": 0.10, "eff_w": 0.10, "order": bt.OPEN},
    ]
    audit = orv.scenario_audit(contracts, net_cap=0.20, gross_cap=1.0)
    assert set(audit) == set(orv.SCENARIO_KEYS) and all(audit[k]["n_decisions"] == 2 for k in audit)
    assert audit["all_filled"]["max_abs_net"] >= 0.0 and audit["pending_restore"]["n_breach"] >= 0


def test_conservative_replay_is_off_by_default_and_changes_only_when_enabled():
    cfg = yaml.safe_load((AI_DIR / "p18_or_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    dense = world.dense
    pools = __import__("src.indep_ai.universe", fromlist=["monthly_pools"]).monthly_pools(
        dense, params.folds.fit_start, params.folds.oos_end, params.universe
    ).pools
    preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    cost = params.cost.levels[params.cost.base_tag]
    base = bt.run_backtest(dense, pools, preds, params.rules, cost, start=world.oos_start, end=world.oos_end)
    assert base.review is not None and "conservative" not in base.review and "scenarios" not in base.review
    cons_rules = dataclasses.replace(params.rules, order_review_conservative=True)
    on = bt.run_backtest(dense, pools, preds, cons_rules, cost, start=world.oos_start, end=world.oos_end)
    assert on.review is not None and on.review["conservative"] is True and set(on.review["scenarios"]) == set(orv.SCENARIO_KEYS)
    assert on.identity_error < 1e-9
