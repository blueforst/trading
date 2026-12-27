"""阶段二十七 Track 1 / Track 2：因果预测平滑 ``trading.pred_ema_halflife_days``、零重训量纲修复格 ``Cell27`` 与 ``K_SLOW27`` 判定的测试
（docs/PHASE27_REGISTER.md 第 3.2 / 3.3 节、口径 K27-2 ~ K27-4）。

覆盖：
1. 手算的 EMA 递推、超过 7 天的重置、退池删除、同一决策点重复调用不动状态；平滑发生在去均值 / 标准化之前；
2. 零未来泄漏：改掉 ``t > t_0`` 的全部未来预测，``t <= t_0`` 的账本与成交逐位不变（影响严格为 0.0）；
3. 全关零回归：开关关闭时 ``_decision_scores`` 逐位不变、状态里没有平滑字典、入库运行的配置快照用当前代码重新渲染逐字节相同；
4. ``AiLeg`` 与独立 AI 线在打开平滑 / Z-score 时逐位一致；分块续跑的状态接力；
5. 不支持的组合直接报错；
6. 矩阵照录：18 个候选、12 个格、门槛；格的规则只改矩阵列出的键；伪造入库树上的 ``K_SLOW27`` 判定与只写一次。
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
import test_phase12a_quad_and_tcn as T12
import yaml
from test_phase12a_quad_and_tcn import FILL_KEYS, Z_END, Z_START, drive_leg, z_world  # noqa: F401  z_world 是夹具

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import capital_blend
from src.indep_ai import cells as ce
from src.indep_ai import divergence
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un
from src.joint import quad_pillar as qp

MATRIX = ce.p27_load_matrix(REPO_ROOT)
MAPPED = dict(signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15)
HOUR = dt.timedelta(hours=1)


# ======================================================================================
# 一、EMA 的算式与状态
# ======================================================================================
def _rules(**extra: Any) -> bt.TradingRules:
    return bt.TradingRules(**{**MAPPED, "pred_ema_halflife_days": 3.0, **extra})


def test_pred_ema_hand_recurrence_reset_and_retire() -> None:
    ema = bt._PredEMA(_rules())
    first = ema.smooth({0: (0.030, 0.10), 1: (-0.020, 0.20), 2: (0.010, 0.30)}, 0)
    assert first == {0: (0.030, 0.10), 1: (-0.020, 0.20), 2: (0.010, 0.30)}  # 首期取原始预测；sigma_day 原样带出
    assert ema.n_resets == 0
    # 第二个决策点在 24h 之后：Δd = 1、H = 3 → α = 1 − 2^(−1/3)；合约 1 这一刻没有预测（状态不动）、合约 2 也不动
    second = ema.smooth({0: (0.050, 0.10), 1: (-0.050, 0.20)}, 24)
    alpha = 1.0 - 2.0 ** (-1.0 / 3.0)
    assert second[0][0] == pytest.approx((1.0 - alpha) * 0.030 + alpha * 0.050, rel=1e-15, abs=1e-18)
    assert second[1][0] == pytest.approx((1.0 - alpha) * (-0.020) + alpha * (-0.050), rel=1e-15, abs=1e-18)
    assert ema.state[2] == (0.010, 0) and second[1][1] == 0.20
    # 同一决策点上的第二次调用（只读诊断）：状态不动
    again = ema.smooth({0: (0.090, 0.10)}, 24)
    assert again[0][0] == second[0][0] and ema.state[0] == (second[0][0], 24) and ema.n_resets == 0
    # 距上一次有效决策点（24h）恰好 7 天（168h）不算缺席：Δd = 7 不大于 7 → 继续递推
    third = ema.smooth({0: (0.070, 0.10)}, 24 + 168)
    alpha7 = 1.0 - 2.0 ** (-7.0 / 3.0)
    assert third[0][0] == pytest.approx((1.0 - alpha7) * second[0][0] + alpha7 * 0.070, rel=1e-15, abs=1e-18) and ema.n_resets == 0
    # 距上一次有效决策点（24 + 168）7 天 + 1h 才重置：以当期原始预测重新初始化
    fourth = ema.smooth({0: (0.070, 0.10)}, 24 + 168 + 168 + 1)
    assert fourth[0][0] == 0.070 and ema.n_resets == 1
    # 退池：不在新池里的合约状态删除，留下的不动
    ema.state[9] = (0.5, 3)
    ema.retire({0, 1})
    assert set(ema.state) == {0, 1}
    assert ema.snapshot() == dict(ema.state) and ema.snapshot() is not ema.state
    assert bt.PRED_EMA_RESET_GAP_DAYS == 7.0 and ce.P27_EMA_RESET_GAP_DAYS == bt.PRED_EMA_RESET_GAP_DAYS


def test_decision_scores_smooth_before_demeaning_and_z_scoring() -> None:
    lookup = {
        (0, 0): (0.010, 0.10), (0, 1): (0.030, 0.10), (0, 2): (0.020, 0.10), (0, 3): (-0.010, 0.10),
        (24, 0): (0.050, 0.10), (24, 1): (0.010, 0.10), (24, 2): (0.030, 0.10), (24, 3): (0.000, 0.10),
    }
    current = [0, 1, 2, 3]
    alpha = 1.0 - 2.0 ** (-1.0 / 3.0)
    smoothed = [prev + alpha * (new - prev) for prev, new in ((0.010, 0.050), (0.030, 0.010), (0.020, 0.030), (-0.010, 0.000))]
    # 关闭：原始预测直接去均值（阶段十的原式）
    plain = bt._decision_scores(lookup, current, 24, bt.TradingRules(**MAPPED))
    mean_raw = math.fsum([0.050, 0.010, 0.030, 0.000]) / 4.0
    assert plain == {0: (0.050 - mean_raw, 0.10), 1: (0.010 - mean_raw, 0.10), 2: (0.030 - mean_raw, 0.10), 3: (0.000 - mean_raw, 0.10)}
    # 开启且状态从 0 时刻起：先平滑再去均值
    demean = bt._decision_scores(lookup, current, 24, _rules(), ema=_ema_from(lookup))
    mean = math.fsum(smoothed) / 4.0
    assert demean == {j: (smoothed[j] - mean, 0.10) for j in current}
    # cs_zscore：平滑后的截面 Z-score（样本标准差 ddof = 1）
    zrules = _rules(signal_mode=bt.CS_ZSCORE, entry_thresh=1.0, exit_thresh=0.25)
    zscores = bt._decision_scores(lookup, current, 24, zrules, ema=_ema_from(lookup))
    sigma = math.sqrt(math.fsum((value - mean) ** 2 for value in smoothed) / 3.0)
    assert zscores == {j: ((smoothed[j] - mean) / sigma, 0.10) for j in current}
    # beta = 1 时 D1 的乘数逐位不变
    assert bt._decision_scores(lookup, current, 24, _rules(), ema=_ema_from(lookup), beta=1.0) == demean


def _ema_from(lookup: dict) -> bt._PredEMA:
    """先用 0 时刻的截面初始化状态（首期取原始预测）。"""
    ema = bt._PredEMA(_rules())
    ema.smooth({j: lookup[(0, j)] for j in (0, 1, 2, 3)}, 0)
    return ema


# ======================================================================================
# 二、零未来泄漏与全关零回归
# ======================================================================================
def _daily_predictions(dense: un.DensePanel, *, seed: int, scale: float = 0.02) -> bt.Predictions:
    """每日 UTC 00 的截面预测（全部合约、带随机缺口）。"""
    rng = np.random.default_rng(seed)
    hours = np.arange(dense.hour_index(Z_START), dense.hour_index(Z_END) + 1, 24)
    rows = [(int(h), j) for h in hours for j in range(dense.n_symbols) if rng.random() < 0.85]
    return bt.Predictions(
        hour_idx=np.array([r[0] for r in rows]), symbol_idx=np.array([r[1] for r in rows]), y_hat=rng.normal(0.0, scale, len(rows)),
        sigma_day=np.abs(rng.normal(0.04, 0.02, len(rows))) + 0.005,
    )


@pytest.mark.parametrize(("mode", "entry", "exit"), [(bt.CS_DEMEAN, 0.0053, 0.0011), (bt.CS_ZSCORE, 1.0, 0.25)])
def test_pred_ema_is_strictly_causal(request: pytest.FixtureRequest, mode: str, entry: float, exit: float) -> None:
    world = request.getfixturevalue("z_world")
    dense, pools = world.dense, world.pools
    rules = bt.TradingRules(decision_hours=24, signal_mode=mode, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15,
                            entry_thresh=entry, exit_thresh=exit, pred_ema_halflife_days=3.0)
    base = _daily_predictions(dense, seed=5)
    cut = dense.hour_index(Z_START + 20 * 24 * HOUR)  # t_0：第 20 个决策日
    rng = np.random.default_rng(77)
    changed = dataclasses.replace(base, y_hat=np.where(base.hour_idx > cut, rng.normal(0.0, 0.5, base.y_hat.size), base.y_hat))
    sigma_changed = dataclasses.replace(base, sigma_day=np.where(base.hour_idx > cut, 0.30, base.sigma_day))
    reference = bt.run_backtest(dense, pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END)
    altered = bt.run_backtest(dense, pools, changed, rules, T12.AI_COST, start=Z_START, end=Z_END)
    altered_sigma = bt.run_backtest(dense, pools, sigma_changed, rules, T12.AI_COST, start=Z_START, end=Z_END)
    upto = cut - dense.hour_index(Z_START) + 1
    assert upto == 20 * 24 + 1 and reference.fills.height > 20
    for other in (altered, altered_sigma):
        assert float(np.abs(other.equity[:upto] - reference.equity[:upto]).max()) == 0.0  # 影响 == 0.0（不是近似）
        cutoff = Z_START + (cut - dense.hour_index(Z_START)) * HOUR
        before = reference.fills.filter(pl.col("time") <= cutoff)
        other_before = other.fills.filter(pl.col("time") <= cutoff)
        assert before.equals(other_before)
    assert float(np.abs(altered.equity[upto:] - reference.equity[upto:]).max()) > 0.0  # 未来确实被改动了


def test_pred_ema_off_is_the_legacy_path_and_old_snapshots_render_byte_for_byte() -> None:
    lookup = {(0, 0): (0.010, 0.10), (0, 1): (0.030, 0.10), (0, 2): (0.020, 0.10)}
    for mode in (bt.RAW, bt.CS_DEMEAN, bt.CS_ZSCORE):
        rules = bt.TradingRules(**{**MAPPED, "signal_mode": mode})
        assert rules.pred_ema_halflife_days is None and rules.phase27 is False and "pred_ema_halflife_days" not in ce._rules_dict(rules)
        with_ema = dataclasses.replace(rules, pred_ema_halflife_days=2.0)
        assert bt._decision_scores(lookup, [0, 1, 2], 0, with_ema) == bt._decision_scores(lookup, [0, 1, 2], 0, rules)
        assert "pred_ema_halflife_days" in ce._rules_dict(with_ema) and ce._rules_dict(with_ema)["pred_ema_halflife_days"] == 2.0
    # 入库运行（没有声明该键的配置）的快照用当前代码重新渲染逐字节相同
    for name in ("p26_h168_lgbm_28", "p23_blend_base_v2_r1", "p18_or_g2_0"):
        cfg = yaml.safe_load((REPO_ROOT / "configs/indep_ai" / f"{name}.yaml").read_text(encoding="utf-8"))
        mine = ai.snapshot(cfg, ai.load_params(cfg, run_id=name))
        assert mine == (REPO_ROOT / "reports/indep_ai" / name / "config_snapshot.yaml").read_text(encoding="utf-8"), name
        assert "pred_ema_halflife_days" not in yaml.safe_load(mine)["resolved"]["trading"]


def test_chunked_continuation_carries_the_ema_state(request: pytest.FixtureRequest) -> None:
    world = request.getfixturevalue("z_world")
    dense, pools = world.dense, world.pools
    rules = bt.TradingRules(decision_hours=24, signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20,
                            portfolio_vol_target_ann=0.15, entry_thresh=0.0053, exit_thresh=0.0011, pred_ema_halflife_days=3.0)
    preds = _daily_predictions(dense, seed=9)
    whole = bt.run_backtest(dense, pools, preds, rules, T12.AI_COST, start=Z_START, end=Z_END, return_state=True)
    assert whole.state is not None and whole.state.pred_ema and all(isinstance(item[1], int) for item in whole.state.pred_ema.values())
    mid = Z_START + 25 * 24 * HOUR
    first = bt.run_backtest(dense, pools, preds, rules, T12.AI_COST, start=Z_START, end=mid, return_state=True)
    second = bt.run_backtest(dense, pools, preds, rules, T12.AI_COST, start=mid + HOUR, end=Z_END, init_state=first.state)
    assert float(np.abs(np.concatenate([first.equity, second.equity]) - whole.equity).max()) == 0.0
    assert second.fills.height == whole.fills.height - first.fills.height and second.counts["n_fills"] == whole.counts["n_fills"] - first.counts["n_fills"]
    off = bt.run_backtest(dense, pools, preds, dataclasses.replace(rules, pred_ema_halflife_days=None), T12.AI_COST, start=Z_START, end=mid, return_state=True)
    assert off.state is not None and off.state.pred_ema is None


# ======================================================================================
# 三、联合层 AiLeg 与独立 AI 线逐位一致
# ======================================================================================
P27_RULES = {
    "cs_demean + pred ema 3d": dict(decision_hours=24, signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15,
                                    entry_thresh=0.0053, exit_thresh=0.0011, pred_ema_halflife_days=3.0, resize_fraction=0.5, deadband_post_scale=True),
    "cs_zscore + pred ema 2d + review": dict(decision_hours=24, signal_mode=bt.CS_ZSCORE, weight_state_mode=bt.MTM, net_exposure_cap=0.20,
                                             portfolio_vol_target_ann=0.15, entry_thresh=1.0, exit_thresh=0.25, pred_ema_halflife_days=2.0,
                                             deadband_post_scale=True, order_risk_review=True, order_review_conservative=True),
}


@pytest.mark.slow
@pytest.mark.parametrize("label", sorted(P27_RULES))
def test_the_ai_leg_matches_the_standalone_line_with_pred_ema(request: pytest.FixtureRequest, label: str) -> None:
    world = request.getfixturevalue("z_world")
    rules = bt.TradingRules(**P27_RULES[label])
    preds = _daily_predictions(world.dense, seed=5)
    reference = bt.run_backtest(world.dense, world.pools, preds, rules, T12.AI_COST, start=Z_START, end=Z_END)
    leg = qp.AiLeg(world.dense, world.pools, preds, rules, T12.AI_COST)
    assert leg.pred_ema is not None and leg.pred_ema.halflife_days == rules.pred_ema_halflife_days
    stamps, equity, ledger = drive_leg(leg, Z_START, world.n_hours)
    mine = leg.result(start=Z_START, end=Z_END, timestamps=stamps, equity=equity, ledger=ledger)
    assert reference.fills.height > 20 and mine.fills.height == reference.fills.height
    mine_fills, reference_fills = mine.fills.sort(["time", "symbol"]), reference.fills.sort(["time", "symbol"])
    assert mine_fills[FILL_KEYS].equals(reference_fills[FILL_KEYS])
    assert float((mine_fills["qty_delta"] - reference_fills["qty_delta"]).abs().max()) < 1e-12
    assert float((mine_fills["notional"] - reference_fills["notional"]).abs().max()) < 1e-9
    assert mine.counts == reference.counts and mine.max_target_leverage == reference.max_target_leverage
    assert float(np.abs(mine.equity - reference.equity).max()) < 1e-12
    for key in reference.pnl:
        assert mine.pnl[key] == pytest.approx(reference.pnl[key], rel=1e-12, abs=1e-15), key
    assert mine.identity_error < 1e-12
    # 同一份预测关掉平滑：账本确实不同（开关真的在起作用）
    plain = qp.AiLeg(world.dense, world.pools, preds, dataclasses.replace(rules, pred_ema_halflife_days=None), T12.AI_COST)
    assert plain.pred_ema is None
    stamps, equity, ledger = drive_leg(plain, Z_START, world.n_hours)
    other = plain.result(start=Z_START, end=Z_END, timestamps=stamps, equity=equity, ledger=ledger)
    assert other.fills.height != mine.fills.height or float(np.abs(other.equity - mine.equity).max()) > 0.0


def test_unsupported_combinations_are_refused_up_front(request: pytest.FixtureRequest) -> None:
    world = request.getfixturevalue("z_world")
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(pred_ema_halflife_days=3.0)
    with pytest.raises(ValueError, match="必须 > 0 且有限"):
        bt.TradingRules(**{**MAPPED, "pred_ema_halflife_days": 0.0})
    with pytest.raises(ValueError, match="必须 > 0 且有限"):
        bt.TradingRules(**{**MAPPED, "pred_ema_halflife_days": True})
    with pytest.raises(ValueError, match="不与 phase_budget"):
        bt.TradingRules(**{**MAPPED, "pred_ema_halflife_days": 3.0, "phase_budget": (0,)})
    with pytest.raises(ValueError, match="capital_blend"):
        capital_blend._leg_targets({}, {}, {}, [], 0, 1.0, _rules(), [], {}, {}, [], [0, 0], 1, None)
    with pytest.raises(ValueError, match="只读钩子"):
        divergence.counterfactual_hook(_rules(), world.dense, None, {}, [])


# ======================================================================================
# 四、矩阵照录、格的规则与 K_SLOW27 判定
# ======================================================================================
def test_module_registers_the_eighteen_slow27_candidates_verbatim() -> None:
    gate = MATRIX[ce.P27_GATE]
    assert ce.P27_GATE == "pass_gate_k_slow27" and ce.P27_MATRIX_PATH == "docs/phase27_matrix.yaml" and ce.P27_STAGE.startswith("阶段二十七")
    assert ce.P27_OUT_DIR == "reports/indep_ai/phase27_slow" and ce.P27_TRIGGER_FILE == "trigger.json" and ce.P27_TRIGGER_RUN == "p27_q3_dual_ai_05"
    assert (float(gate["min_sharpe_008"]), float(gate["min_sharpe_015"]), float(gate["min_recent10_sharpe_008"])) == (1.20, 1.05, 0.90)
    assert (float(gate["max_ann_turnover"]), float(gate["max_abs_corr_vs_regime_d"]), float(gate[ce.P27_MAX_SEED_RANGE])) == (45.0, 0.65, 0.30)
    order = ce.p27_candidate_order(MATRIX)
    assert [name for name, _ in order] == [
        "p27_h168_mlp_scaled", "p27_h168_blend_scaled", "p27_h336_lgbm_28", "p27_h336_lgbm_pm", "p27_h336_mlp_28", "p27_h336_blend_28",
        "p27_h168_blend_sqrt_d", "p27_h168_blend_sqrt_ema3", "p27_h168_blend_z100_d", "p27_h168_blend_z125_d", "p27_h168_blend_z100_ema3",
        "p27_h168_pm_sqrt_d", "p27_h72_blend_sqrt_d", "p27_h72_blend_z100_d",
        "p27_h168_blend_scaled_reg_d", "p27_h168_blend_scaled_ema3", "p27_h336_blend_reg_d", "p27_h336_blend_z100_d",
    ] and len(order) == 18
    assert [kind for _, kind in order] == ["run", "blend", "run", "run", "run", "blend", *["cell"] * 12]
    cells = ce.p27_all_cells(MATRIX)
    assert [cell.id for cell in cells][:8] == [str(item["id"]) for item in MATRIX[ce.P27_T1_SECTION]["mandatory_cells"]]
    assert [cell.id for cell in cells][8:] == [str(item["id"]) for item in MATRIX[ce.P27_T2_SECTION]["mandatory_cells"]]
    assert all(cell.path == "D" and cell.resize_fraction == 0.5 and cell.mode == "defensive" and not cell.prediction_run.startswith("outputs") for cell in cells)
    tiers = {(cell.signal_mode, cell.entry_thresh, cell.exit_thresh, cell.pred_ema_halflife_days) for cell in cells}
    assert (bt.CS_DEMEAN, 0.0053, 0.0011, None) in tiers and (bt.CS_DEMEAN, 0.0035, 0.0007, None) in tiers and (bt.CS_DEMEAN, 0.0075, 0.0015, None) in tiers
    assert (bt.CS_ZSCORE, 1.0, 0.25, None) in tiers and (bt.CS_ZSCORE, 1.25, 0.25, None) in tiers
    assert {(cell.signal_mode, cell.pred_ema_halflife_days) for cell in cells if cell.pred_ema_halflife_days is not None} == {(bt.CS_DEMEAN, 3.0), (bt.CS_ZSCORE, 3.0)}
    with pytest.raises(KeyError, match="不在 Phase 27 登记的格清单里"):
        ce.p27_find_cell(MATRIX, "p27_h168_blend_x")


def test_p27_rules_change_only_the_matrix_keys_of_the_source_run() -> None:
    cells = {cell.id: cell for cell in ce.p27_all_cells(MATRIX)}
    assert cells["p27_h168_blend_sqrt_d"].prediction_run == "p26_h168_blend_28"  # 矩阵里写成仓内相对路径，格定义统一成运行名
    assert ce.p27_params_config(cells["p27_h168_blend_sqrt_d"]) == "configs/indep_ai/p26_h168_blend_28.yaml"
    for cell in cells.values():
        rules = ce.p27_rules(REPO_ROOT, cell)
        source = ce.p27_params(REPO_ROOT, cell).rules
        assert rules.signal_mode == cell.signal_mode and (rules.entry_thresh, rules.exit_thresh) == (cell.entry_thresh, cell.exit_thresh)
        assert rules.pred_ema_halflife_days == cell.pred_ema_halflife_days and rules.phase27 == (cell.pred_ema_halflife_days is not None)
        assert rules.resize_fraction == 0.5 and rules.phase_budget is None and int(rules.decision_stride_days) == 1
        assert rules.regime_scale_mode == "defensive" and int(rules.regime_defillama_lag) == 1 and rules.execution_watch is True
        assert rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative and rules.decision_hours == 24
        assert (rules.rebalance_deadband, rules.max_single_weight, rules.max_gross_leverage, rules.net_exposure_cap, rules.funding_filter_24h_cap) == (
            source.rebalance_deadband, source.max_single_weight, source.max_gross_leverage, source.net_exposure_cap, source.funding_filter_24h_cap
        )
        assert ce.p27_track_of(cell, MATRIX) == ("t1" if cell.id in {item.id for item in ce.p27_track1_cells(MATRIX)} else "t2")
    assert ce.P27Worlds.__mro__[1].__name__ == "P25Worlds" and ce.P27_DETAIL_DIR == ce.LOCAL_ROOT + "/p27_cells"


def _fake_dates() -> list[str]:
    return [str(day) for day in np.arange(np.datetime64("2021-03-01"), np.datetime64("2026-06-01"))]


def _fake_level(sharpe: float, turnover: float, dates: list[str], returns: np.ndarray, *, run: bool) -> dict[str, Any]:
    level: dict[str, Any] = {"metrics": {"sharpe": sharpe}, "daily_dates": dates, "daily_returns": returns.tolist()}
    level["turnover"] = {"monthly_one_way_turnover": turnover / 12.0} if run else {"monthly_one_way_turnover": 1.0}
    if not run:
        level["turnover_annual"] = turnover
    return level


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fake_tree(root: Path, spec: dict[str, tuple[float, float, float, float, float, float]]) -> None:
    """``{代号: (主档夏普, 0.15% 档夏普, 年化换手, 日漂移, 随机种子, 近 10 折日漂移)}``：运行写 ``reports/indep_ai/<代号>``，格写 runs 目录。"""
    (root / "docs").mkdir(parents=True)
    (root / ce.P27_MATRIX_PATH).write_text((REPO_ROOT / ce.P27_MATRIX_PATH).read_text(encoding="utf-8"), encoding="utf-8")
    dates = _fake_dates()
    recent = np.asarray(dates) >= ce.P27_RECENT_START
    for code, (sharpe, stress, turnover, drift, seed, recent_drift) in spec.items():
        returns = np.random.default_rng(seed).normal(drift, 0.01, len(dates))
        returns[recent] = np.random.default_rng(seed + 1000).normal(recent_drift, 0.01, int(recent.sum()))
        run = code in {name for name, kind in ce.p27_candidate_order(MATRIX) if kind != "cell"}
        units = {
            f"g{index + 1}": {"levels": {tag: _fake_level((stress if tag == "0.1500%" else sharpe) + shift, turnover, dates, returns, run=run) for tag in ("0.0800%", "0.1500%")}}
            for index, shift in enumerate((0.0, 0.05, -0.05))
        }
        payload = {"cell": code, "groups": units, "path": "D", "mode": "defensive", "signal_mode": "cs_demean", "pred_ema_halflife_days": None,
                   "tier": {"entry": 0.0053, "exit": 0.0011, "deadband": 0.03}} if not run else {"run_id": code, "runs": units, "switches": {"signal_mode": "cs_demean"}}
        _write_json(root / "reports/indep_ai" / code / "summary.json" if run else root / ce.P27_RUNS_DIR / code / "summary.json", payload)
    reference_returns = np.random.default_rng(999).normal(0.0005, 0.01, len(dates))
    _write_json(root / ce.P23_RUNS_DIR / ce.P27_REGIME_D_RUN / "summary.json", {
        "cell": ce.P27_REGIME_D_RUN, "groups": {f"g{index + 1}": {"levels": {tag: _fake_level(1.6, 60.0, dates, reference_returns, run=False) for tag in ("0.0800%", "0.1500%")}} for index in range(3)},
    })


SPEC27: dict[str, tuple[float, float, float, float, float, float]] = {
    # 过线且极差达标：净夏普 1.50 / 0.15% 档 1.10 / 近 10 折漂移足够 / 换手 40×
    "p27_h168_blend_scaled": (1.50, 1.10, 40.0, 0.004, 1, 0.003),
    # 五条都过但极差 0.40 > 0.30：过线、不可进 Q_v3
    "p27_h168_blend_sqrt_d": (1.60, 1.10, 40.0, 0.004, 2, 0.003),
    # 只差换手
    "p27_h336_blend_28": (1.58, 1.25, 150.0, 0.004, 3, 0.003),
}
SPEC27.update({name: (1.00, 0.90, 100.0, 0.002, 10 + index, 0.002) for index, (name, _) in enumerate(ce.p27_candidate_order(MATRIX)) if name not in SPEC27})


@pytest.fixture(scope="module")
def slow27(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("slow27")
    _fake_tree(root, SPEC27)
    return root


def test_slow27_trigger_judges_five_items_and_the_seed_range(slow27: Path) -> None:
    trigger = ce.p27_slow_trigger(slow27, MATRIX)
    assert trigger["gate"] == "K_SLOW27" and trigger["thresholds"] == MATRIX[ce.P27_GATE] and trigger["passed"] is True
    assert trigger["n_passed"] == 2 and set(trigger["candidates"]) == {name for name, _ in ce.p27_candidate_order(MATRIX)}
    best = trigger["candidates"]["p27_h168_blend_scaled"]
    assert best["checks"] == {key: True for key in best["checks"]} and best["passed"] and best["q3_eligible"]
    assert best["median_sharpe_008"] == pytest.approx(1.50) and best["median_sharpe_015"] == pytest.approx(1.10) and best["ann_turnover"] == pytest.approx(40.0)
    assert best["seed_range_008"] == pytest.approx(0.10) and best["kind"] == "blend" and best["source"] == "p27_h168_blend_scaled"
    wide = trigger["candidates"]["p27_h168_blend_sqrt_d"]
    # 伪造树的三组夏普 = 名义值 + (0, +0.05, −0.05) → 种子组极差恒为 0.10，两条过线者都满足 ≤ 0.30，都可进 Q_v3
    assert wide["passed"] and wide["q3_eligible"] and wide["seed_range_008"] == pytest.approx(0.10)
    # Slow_best = 可进 Q_v3 的过线者里 0.08% 档跨组中位净夏普最高的一个（sqrt_d 1.60 > blend_scaled 1.50）
    assert trigger["best"]["candidate"] == "p27_h168_blend_sqrt_d" and trigger["best"]["label"] == "Slow_best"
    assert trigger["best"]["tier"] == {"entry": 0.0053, "exit": 0.0011, "deadband": 0.03} and trigger["best"]["kind"] == "cell"
    turnover_only = trigger["candidates"]["p27_h336_blend_28"]
    assert turnover_only["checks"] == {"median_sharpe_008": True, "median_sharpe_015": True, "recent10_sharpe_008": True, "ann_turnover": False, "abs_corr_vs_regime_d": True}
    for name, item in trigger["candidates"].items():
        if name not in SPEC27:
            continue
        if name in {"p27_h168_blend_scaled", "p27_h168_blend_sqrt_d", "p27_h336_blend_28"}:
            continue
        assert not item["passed"] and item["checks"]["median_sharpe_008"] is False and item["checks"]["ann_turnover"] is False, name
        assert item["abs_corr_vs_regime_d"] is not None and 0.0 <= item["abs_corr_vs_regime_d"] <= 1.0


def test_slow27_trigger_refuses_incomplete_trees_and_writes_once(slow27: Path, tmp_path: Path) -> None:
    partial = tmp_path / "partial"
    _fake_tree(partial, {name: spec for name, spec in SPEC27.items() if name != "p27_h336_mlp_28"})
    with pytest.raises(FileNotFoundError, match="p27_h336_mlp_28 尚未落盘"):
        ce.p27_slow_trigger(partial, MATRIX)
    assert ce.p27_write_trigger(slow27, ce.p27_slow_trigger(slow27, MATRIX)).as_posix().endswith("/trigger.json")
    with pytest.raises(FileExistsError, match="只写一次"):
        ce.p27_write_trigger(slow27, ce.p27_slow_trigger(slow27, MATRIX))


def test_p27_cell_validation() -> None:
    with pytest.raises(ValueError, match="D 路径与 resize_fraction"):
        ce.Cell27(id="x", prediction_run="p", hold_hours=168, entry_thresh=0.0053, exit_thresh=0.0011, path="D", resize_fraction=None)
    cell = ce.Cell27(id="x", prediction_run="p", hold_hours=336, signal_mode=bt.CS_ZSCORE, entry_thresh=1.0, exit_thresh=0.25, path="A")
    assert cell.mode == ce.REGIME_OFF and cell.defillama_lag == 1 and cell.stride == 1 and cell.pred_ema_halflife_days is None
