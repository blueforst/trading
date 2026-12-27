"""阶段二十七横向对比的登记核对与判定分支（docs/PHASE27_REGISTER.md 第 3.4 ~ 3.5 节、口径 K27-10 ~ K27-13）。

覆盖：
1. **登记**：``compare_p27.py`` 进 ``JOINT_MODULES``、入口 ``scripts/compare_phase27.py`` 复用阶段二十二-FIX 的 Gate 记录器（只换入口名与必测范围）、
   ``P27_JOINT_CONFIGS`` 与 ``configs/joint/`` 的 p27 配置一一对应；
2. **纯函数的判定分支**：条件触发的机械清单 ``q3_plan27``、胜出候选 ``best_classic_q3_27``、登记 ``joint_specs27``（必跑三场 / 双周期 / 合体场 /
   只读参考）、五条晋级门禁 ``q_v3_promotion27``（含 ③④ 的「不可判定」与早期段下限）、``K_CARRY_IDLE`` 落盘判定的一致性核对与只写一次；
3. **渲染**：由伪造的 data 渲染整份对比（表格列数与表头一致、四问齐全）；
4. **落盘复现（只在全量档运行）**：三场联合运行的登记核对通过路径与拒绝路径、入库对比报告由入库运行逐字节复现（直接写标准装饰器
   ``@pytest.mark.historical``，申请 ``production_rule_sources`` 夹具）。
"""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import compare_phase27 as entry
from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai.report import jsonable
from src.carry import backtester as cb
from src.joint import compare_p24 as c24
from src.joint import compare_p27 as cp
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from test_phase12a_quad_and_tcn import JOINT_DIR, JOINT_MODULES, P27_JOINT_CONFIGS
from test_phase5_carry import assert_tables_well_formed
from landed_paths import needs_rule_sources

MATRIX = yaml.safe_load((REPO_ROOT / cp.q27.MATRIX_PATH).read_text(encoding="utf-8"))
MATRIX26 = yaml.safe_load((REPO_ROOT / "docs" / "phase26_matrix.yaml").read_text(encoding="utf-8"))
MATRIX24 = yaml.safe_load((REPO_ROOT / c24.MATRIX_PATH).read_text(encoding="utf-8"))
LIMITS = dict(MATRIX["promotion_gates_q_v3_dev_only"]["criteria"])
FIXED = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


# ======================================================================================
# 一、登记
# ======================================================================================
def test_compare_p27_registers_the_module_entry_and_configs():
    assert "compare_p27.py" in JOINT_MODULES and "quad_p27.py" in JOINT_MODULES
    assert (REPO_ROOT / "scripts" / "compare_phase27.py").is_file() and (REPO_ROOT / "scripts" / "run_phase27_track4.py").is_file()
    assert entry.CRITICAL_GLOBS[-1] == "tests/test_phase27_*.py" and entry.CRITICAL_GLOBS[:-1] == entry.previous.CRITICAL_GLOBS
    assert entry.RECORD_TOOL == "scripts/compare_phase27.py --record-tests"
    assert sorted(path.stem for path in JOINT_DIR.glob("p27_*.yaml")) == sorted(P27_JOINT_CONFIGS)
    assert set(cp.q27.CARRY_IDLE_RUNS) <= set(P27_JOINT_CONFIGS) and cp.CARRY_PM75 in P27_JOINT_CONFIGS
    idle = MATRIX["track3_idle_carry"]["idle_tier_params"]
    for name in cp.q27.CARRY_IDLE_RUNS:
        cfg = yaml.safe_load((JOINT_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        params = qd.load_quad_params(cfg, run_id=name)
        assert params.stage == qd.STAGE_P27 and params.tri.carry.oos_start.day == 1
        ratio = next(item for item in MATRIX["track3_idle_carry"]["mandatory_runs"] if item["id"] == name)
        assert params.spot_collateral_ratio == float(ratio["spot_collateral_ratio"])  # 只读参考之外一律 Classic
        if name == cp.CARRY_PM75:
            assert params.spot_collateral_ratio == 0.75 and not params.tri.carry.rules.idle_tier
        else:
            cp.q27.check_idle_rules(cfg["carry"]["rules"], idle)  # 主档四个键与机会型副档四个键都等于登记常数
        assert params.maker_fill_model == ratio["maker_fill_model"] or (name == cp.CARRY_IDLE_5Y and params.maker_fill_model == qp.BAR_TOUCH)
    assert qd.STAGE_P27 == ce.P27_STAGE


# ======================================================================================
# 二、纯函数的判定分支
# ======================================================================================
def test_q3_plan_lists_exactly_the_triggered_joint_runs():
    none = {"K_SLOW27": False, "K_CARRY_IDLE": False}
    assert cp.q3_plan27(none, [], None) == []  # 连必跑的机会型 Carry 场都没落盘：什么也不触发
    assert cp.q3_plan27(none, [cp.CARRY_IDLE], cp.CARRY_IDLE) == [cp.Q3_MK]  # 胜出者是机会型 Carry：5 年窗直接复用，不另跑
    assert cp.q3_plan27(none, [cp.CARRY_IDLE, cp.DUAL_05], cp.DUAL_05) == [cp.Q3_MK, cp.Q3_5Y]  # 双周期场不在清单里：build 发现它落了盘即拒绝
    slow = {"K_SLOW27": True, "K_CARRY_IDLE": False}
    assert cp.q3_plan27(slow, [cp.CARRY_IDLE], cp.CARRY_IDLE) == [cp.DUAL_05, cp.DUAL_075, cp.Q3_MK]
    both = {"K_SLOW27": True, "K_CARRY_IDLE": True}
    assert cp.q3_plan27(both, [cp.CARRY_IDLE], cp.CARRY_IDLE) == [cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL, cp.Q3_MK]
    landed = [cp.CARRY_IDLE, cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL]
    assert cp.q3_plan27(both, landed, cp.Q3_FULL) == [cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL, cp.Q3_MK, cp.Q3_5Y]


def test_best_classic_q3_picks_the_highest_median_sharpe_and_breaks_ties_by_registered_order():
    assert cp.best_classic_q3_27({}) is None
    assert cp.best_classic_q3_27({cp.CARRY_IDLE: 2.3, cp.DUAL_05: 2.4}) == cp.DUAL_05
    assert cp.best_classic_q3_27({cp.Q3_FULL: 2.4, cp.DUAL_05: 2.4}) == cp.DUAL_05  # 同分取登记顺序靠前
    assert cp.best_classic_q3_27({cp.CARRY_IDLE: 2.3, cp.CARRY_PM75: 9.9}) == cp.CARRY_IDLE  # 只读参考不在候选里


def test_joint_specs_follow_the_registered_templates():
    specs = cp.joint_specs27(MATRIX, MATRIX24, [], None, None)
    assert set(specs) == set(cp.q27.CARRY_IDLE_RUNS) and all(not item["conditional"] for item in specs.values())
    assert specs[cp.CARRY_IDLE]["window"] == "recent" and specs[cp.CARRY_IDLE]["maker"] == qp.MAKER_IDEAL and specs[cp.CARRY_IDLE]["budget"] == cp.MAIN_BUDGET
    assert specs[cp.CARRY_IDLE_5Y]["window"] == "five_year" and specs[cp.CARRY_IDLE_5Y]["maker"] == "bar_touch_fallback"
    assert specs[cp.CARRY_PM75]["spot_collateral"] == 0.75 and specs[cp.CARRY_PM75]["carry_rules"] == cp.CARRY_BEST10
    assert specs[cp.CARRY_PM75]["extra_legs"] == () and specs[cp.CARRY_PM75].get("read_only") is True
    idle = MATRIX["track3_idle_carry"]["idle_tier_params"]
    for run_id in (cp.CARRY_IDLE, cp.CARRY_IDLE_5Y):
        assert specs[run_id]["carry_rules"] == {**cp.CARRY_BASE, **{key: float(idle[key]) for key in cp.q27.IDLE_KEYS}} and specs[run_id]["spot_collateral"] == 0.0
    slow_best = {"source": "outputs/p27_h168_blend_scaled", "signal_mode": "cs_demean", "tier": {"entry": 0.0053, "exit": 0.0011}, "pred_ema_halflife_days": None}
    dual = cp.joint_specs27(MATRIX, MATRIX24, [cp.DUAL_05, cp.DUAL_075, cp.Q3_MK], cp.DUAL_05, slow_best, best_dual=None)
    assert dual[cp.DUAL_05]["budget"] == cp.MAIN_BUDGET and dual[cp.DUAL_075]["budget"] == cp.MAIN_BUDGET_075 and dual[cp.DUAL_075]["budget_name"] == "0.75x"
    assert dual[cp.DUAL_05]["extra_legs"] == (("slow_ai", "outputs/p27_h168_blend_scaled"),) and dual[cp.DUAL_05]["carry_rules"] == cp.CARRY_BASE
    assert dual[cp.Q3_MK]["maker"] == "bar_touch_fallback" and dual[cp.Q3_MK]["budget"] == cp.MAIN_BUDGET
    with pytest.raises(ValueError, match="Slow_best"):
        cp.joint_specs27(MATRIX, MATRIX24, [cp.DUAL_05], None, None)
    with pytest.raises(ValueError, match="best_dual_ai"):
        cp.joint_specs27(MATRIX, MATRIX24, [cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL, cp.Q3_MK], cp.Q3_FULL, slow_best, best_dual=None)
    full = cp.joint_specs27(MATRIX, MATRIX24, [cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL, cp.Q3_MK, cp.Q3_5Y], cp.Q3_FULL, slow_best, best_dual=cp.DUAL_075)
    assert full[cp.Q3_FULL]["budget"] == cp.MAIN_BUDGET_075 and full[cp.Q3_FULL]["carry_rules"] == {**cp.CARRY_BASE, **{key: float(idle[key]) for key in cp.q27.IDLE_KEYS}}
    assert full[cp.Q3_FULL]["extra_legs"] == (("slow_ai", "outputs/p27_h168_blend_scaled"),) and full[cp.Q3_5Y]["window"] == "five_year"
    with pytest.raises(ValueError, match="与触发清单"):
        cp.joint_specs27(MATRIX, MATRIX24, [cp.Q3_MK], None, slow_best)  # 没有胜出候选却要派生 best_mk


def _view(sharpe: float, *, ann: float, drawdown: float) -> dict[str, Any]:
    return {"sharpe": sharpe, "ann_return": ann, "max_drawdown": drawdown}


def _account(margin: float = 0.37, triggers: int = 3) -> dict[str, Any]:
    return {"min_margin_ratio": margin, "deleverage_n_triggers": triggers}


def test_q_v3_promotion_judges_five_items_with_undeterminable_maker_and_five_year():
    by_tag = {
        cp.BASE_TAG: {cp.BASELINE_RECENT: _view(2.3087, ann=0.4268, drawdown=-0.1173), "q_win": _view(2.40, ann=0.45, drawdown=-0.10), "q_low": _view(2.20, ann=0.45, drawdown=-0.10)},
        cp.STRESS_TAG: {cp.BASELINE_RECENT: _view(2.0407, ann=0.4, drawdown=-0.1), "q_win": _view(2.06, ann=0.4, drawdown=-0.1), "q_low": _view(2.06, ann=0.4, drawdown=-0.1)},
        cp.MAKER_TAG: {cp.BASELINE_RECENT: _view(2.3750, ann=0.4, drawdown=-0.1), cp.Q3_MK: _view(2.38, ann=0.4, drawdown=-0.1)},
    }
    five = {cp.BASELINE_5Y: {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 1.9959}, "early_era": {"sharpe": 1.578}}}},
            cp.Q3_5Y: {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 2.00}, "early_era": {"sharpe": 1.53}}}}}
    accounts = {cp.BASELINE_RECENT: _account(), "q_win": _account(), "q_low": _account(margin=0.30, triggers=9)}  # 中位集成组账块（summary["account"]）
    by_tag[cp.BASE_TAG]["q_win"]["min_margin_ratio"], by_tag[cp.BASE_TAG]["q_win"]["n_triggers"] = 0.10, 99  # 跨组视图里的账块读数与门禁 ⑤ 无关（口径 K27-13）
    out = cp.q_v3_promotion27(by_tag, five, ["q_win", "q_low"], best_q3="q_win", limits=LIMITS, gate_1="passed", sealed=True, maker_run={"q_win": cp.Q3_MK}, five_run={"q_win": cp.Q3_5Y}, accounts=accounts)
    assert out["thresholds"]["early_era_sharpe_floor"] == pytest.approx(1.578 - 0.05) and out["passed_all"] == [{"run_id": "q_win", "recent_sharpe_008": 2.40}]
    win = out["candidates"]["q_win"]
    assert win["passed"] and win["n_passed"] == 5 and win["checks"]["c"]["touch_maker_sharpe"] == 2.38 and win["checks"]["d"]["early_sharpe"] == 1.53
    low = out["candidates"]["q_low"]
    assert low["failed"] == ["a", "c", "d", "e"] and low["undeterminable"] == ["c", "d"] and low["checks"]["c"]["determinable"] is False
    assert cp.c26.capacity_object(out)["run_id"] == "q_win"
    failed_gate = cp.q_v3_promotion27(by_tag, five, ["q_win"], best_q3="q_win", limits=LIMITS, gate_1="failed", sealed=True, maker_run={"q_win": cp.Q3_MK}, five_run={"q_win": cp.Q3_5Y}, accounts=accounts)
    assert failed_gate["candidates"]["q_win"]["failed"] == ["e"] and failed_gate["passed_all"] == []
    five = {cp.BASELINE_5Y: {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 1.9959}, "early_era": {"sharpe": 1.578}}}}}
    five[cp.CARRY_IDLE_5Y] = {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 2.00}, "early_era": {"sharpe": 1.60}}}}
    by_tag[cp.BASE_TAG][cp.CARRY_IDLE] = _view(2.3636, ann=0.4373, drawdown=-0.118)
    by_tag[cp.STRESS_TAG][cp.CARRY_IDLE] = _view(2.0229, ann=0.4, drawdown=-0.1)
    by_tag[cp.MAKER_TAG][cp.CARRY_IDLE] = _view(2.4132, ann=0.4, drawdown=-0.1)
    accounts[cp.CARRY_IDLE] = _account(margin=0.3775, triggers=4)
    idle = cp.q_v3_promotion27(by_tag, five, [cp.CARRY_IDLE], best_q3=cp.CARRY_IDLE, limits=LIMITS, gate_1="passed", sealed=True, maker_run={}, five_run={cp.CARRY_IDLE: cp.CARRY_IDLE_5Y}, accounts=accounts)
    item = idle["candidates"][cp.CARRY_IDLE]
    assert item["failed"] == ["b", "c"] and item["undeterminable"] == ["c"] and item["checks"]["d"]["passed"] is True and item["checks"]["d"]["determinable"] is True
    assert item["checks"]["b"]["calmar_gain"] == pytest.approx(0.4373 / 0.118 - 0.4268 / 0.1173) and item["checks"]["d"]["full_5y_sharpe"] == 2.00


def test_carry_trigger_consistency_and_write_once(tmp_path: Path):
    recomputed = cp.q27.carry_idle_trigger(_fake_carry_summary("p27_q3_carry_idle"), _fake_carry_summary("p27_q3_carry_idle_5y"), MATRIX)
    assert cp.carry_trigger_consistency(recomputed, recomputed)["consistent"] is True
    tampered = json.loads(json.dumps(recomputed))
    tampered["passed"] = not tampered["passed"]
    consistency = cp.carry_trigger_consistency(tampered, recomputed)
    assert consistency["consistent"] is False and consistency["checks"]["passed"] is False
    with pytest.raises(FileNotFoundError):
        cp.carry_trigger_consistency(None, recomputed)
    written = cp.write_carry_idle_trigger(tmp_path, recomputed)
    assert json.loads(written.read_text(encoding="utf-8"))["gate"] == "pass_gate_k_carry_idle"
    with pytest.raises(FileExistsError):
        cp.write_carry_idle_trigger(tmp_path, recomputed)
    assert cp.capacity_existing(tmp_path) == [] and (tmp_path / cp.OUT_DIR).is_dir()


def _fake_carry_summary(run_id: str) -> dict[str, Any]:
    units = ("g1", "g2", "g3")

    def block(sharpe: float) -> dict[str, Any]:
        return {"metrics": {"sharpe": sharpe, "total_return": 1.50, "max_drawdown": -0.10, "ann_return": 0.40}, "ai_leg": {"cap": {"n_cap_decisions": 34}}}

    groups = {unit: {"levels": {cp.BASE_TAG: block(2.40 + 0.1 * k)}} for k, unit in enumerate(units)}
    return {
        "run_id": run_id, "units": list(units), "median_unit": "g1", "groups": groups,
        "aggregate": {"levels": {cp.BASE_TAG: {key: {"median": float(sorted([groups[u]["levels"][cp.BASE_TAG]["metrics"][key] for u in units])[1])} for key in ("sharpe", "total_return", "max_drawdown", "ann_return")}}},
    }


# ======================================================================================
# 三、渲染
# ======================================================================================
def _fake_data() -> dict[str, Any]:
    candidates = {name: {"kind": kind, "source": name, "tier": {"entry": 0.0053, "exit": 0.0011}, "pred_ema_halflife_days": None, "signal_mode": "cs_demean", "median_sharpe_008": 1.3,
                         "median_sharpe_015": 1.1, "recent10_sharpe_008": 0.9, "ann_turnover": 100.0, "abs_corr_vs_regime_d": 0.5, "seed_range_008": 0.2,
                         "checks": {"median_sharpe_008": True, "median_sharpe_015": True, "recent10_sharpe_008": True, "ann_turnover": False, "abs_corr_vs_regime_d": True},
                         "passed": False, "q3_eligible": False} for name, kind in ce.p27_candidate_order(MATRIX)}
    for name in cp.TRACK1_CELLS:
        candidates[name]["ann_turnover"] = 60.0
    answers = [{"q": "Q", "a": "A"}]
    run_ids = (cp.BASELINE_RECENT, cp.BASELINE_RECENT_MK, cp.BASELINE_5Y, cp.CARRY10_RECENT, cp.CARRY10_5Y, *cp.q27.CARRY_IDLE_RUNS)
    views = {tag: {run_id: {"sharpe": 2.3, "ann_return": 0.43, "total_return": 1.43, "max_drawdown": -0.12, "pillars": {"cta_pnl": 0.2, "carry_pnl": 0.06, "oi_pnl": 0.2, "ai_pnl": 0.97, "total_pnl": 1.43}}
                   for run_id in run_ids} for tag in cp.JOINT_TAGS}
    accounts = {run_id: {"n_cap_decisions": 10, "min_margin_ratio": 0.38, "deleverage_n_triggers": 3} for run_id in run_ids}
    accounts.update({cp.CARRY_IDLE: {"n_cap_decisions": 21, "min_margin_ratio": 0.3775, "deleverage_n_triggers": 4}, cp.BASELINE_RECENT: {"n_cap_decisions": 8}, cp.CARRY10_RECENT: {"n_cap_decisions": 34}})
    horizon = [{"hold_hours": hours, "run_id": run_id, "features": features, "rank_ic": 0.1, "icir": 1.0, "rmse_residual": 0.04, "ann_turnover": 60.0, "sharpe_008": 1.0, "sharpe_015": 0.9,
                "sharpe_maker": 1.2, "recent10_sharpe_008": 0.8, "abs_corr_vs_regime_d": 0.5, "signal_mode": "cs_demean", "entry_thresh": 0.002, "exit_thresh": 0.0004,
                "label": _label, "primary": _primary, "quoted_rank_ic": cp.HORIZON_BOOK.get(hours), "quoted_consistent": hours in cp.HORIZON_BOOK}
               for hours, run_id, features, _label, _primary in cp.HORIZON_FAMILY]
    contrast = {"left": cp.MLP_LEFT, "right": cp.MLP_RIGHT, "levels": {name: {"sharpe_008": 1.0, "sharpe_015": 0.9, "seed_range_008": 0.2, "ann_turnover": 100.0, "recent10_sharpe_008": 0.8,
                                                                                    "total_return_008": 1.5, "elapsed_sec": 600.0} for name in (cp.MLP_LEFT, cp.MLP_RIGHT)},
                "delta_sharpe_008": 0.0, "delta_sharpe_015": 0.0, "delta_seed_range_008": 0.0, "delta_ann_turnover": 0.0, "delta_recent10_sharpe_008": 0.0}
    for tag in (cp.BASE_TAG, cp.STRESS_TAG):
        contrast[tag] = {"sharpe": {"point": 0.0, "ci_low": -0.1, "ci_high": 0.1, "excludes_zero": False, "metric": "sharpe", "start": None, "n_days": 10, "block_days": 2, "n_boot": 10, "seed": 1, "confidence": 0.9, "n_series": 6, "levels": {}},
                         "total_return": {"point": 0.0, "ci_low": -0.1, "ci_high": 0.1, "excludes_zero": False, "metric": "total_return", "start": None, "n_days": 10, "block_days": 2, "n_boot": 10, "seed": 1, "confidence": 0.9, "n_series": 6, "levels": {}}}
    carry_trigger = cp.q27.carry_idle_trigger(_fake_carry_summary("p27_q3_carry_idle"), _fake_carry_summary("p27_q3_carry_idle_5y"), MATRIX)
    slow_trigger = {"passed": False, "n_passed": 0, "candidates": candidates, "best": None, "thresholds": dict(MATRIX[cp.ce.P27_GATE]), "trigger_run": "x"}
    five = {run_id: {"segments": {cp.BASE_TAG: {"early_era": {"sharpe": 1.5, "total_return": 0.5}, "recent_era": {"sharpe": 1.7, "total_return": 1.0}, "full_5y": {"sharpe": 2.0, "total_return": 4.0, "max_drawdown": -0.12}}}, "slices": {}} for run_id in (cp.BASELINE_5Y, cp.CARRY10_5Y, cp.CARRY_IDLE_5Y)}
    five[cp.CARRY_IDLE_5Y]["segments"][cp.BASE_TAG]["early_era"]["sharpe"] = 1.60
    views[cp.BASE_TAG][cp.CARRY_IDLE] = {
        "sharpe": 2.3636, "ann_return": 0.4373, "total_return": 1.478, "max_drawdown": -0.118, "min_margin_ratio": 0.3775, "n_triggers": 4,
        "pillars": {"cta_pnl": 0.2099, "carry_pnl": 0.0815, "oi_pnl": 0.2076, "ai_pnl": 0.9782, "total_pnl": 1.478},
    }
    promotion = cp.q_v3_promotion27(views, five, [cp.CARRY_IDLE], best_q3=cp.CARRY_IDLE, limits=LIMITS, gate_1="unknown", sealed=False, maker_run={}, five_run={cp.CARRY_IDLE: cp.CARRY_IDLE_5Y}, accounts=accounts)
    boot = {"sharpe": {"point": 0.05, "ci_low": -0.1, "ci_high": 0.2, "excludes_zero": False}, "total_return": {"point": 0.05, "ci_low": -0.1, "ci_high": 0.2, "excludes_zero": False}}
    return {
        "created_at": FIXED.isoformat(), "stage": cp.STAGE, "gate_1": "unknown", "gate_1_note": "n/a", "sealed": True,
        "seal_check": {"checked_inputs": 3, "expected_inputs": 3, "n_series": 90, "max_end": "2026-05-31"}, "boot": {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.9},
        "boot_registered": True, "answers": answers,
        "slow": {"trigger": slow_trigger, "landed_trigger": {"checks": {}}, "checks": {name: {"identity": 1e-14, "n_verified": 15, "carry_counts": {}} for name in candidates}, "order": [list(item) for item in ce.p27_candidate_order(MATRIX)],
                 "out_dir": ce.P27_OUT_DIR, "sources": [{"run_id": name, "signal_mode": "cs_demean", "entry_thresh": 0.002, "exit_thresh": 0.0004, "median_sharpe_008": 1.5, "median_sharpe_015": 1.2, "median_sharpe_maker": 1.8,
                                                          "recent10_sharpe_008": 1.4, "ann_turnover": 150.0, "abs_corr_vs_regime_d": 0.6, "seed_range_008": 0.3} for name in cp.SOURCE_RUNS]},
        "horizon": {"family": horizon, "labels": {}}, "mlp_contrast": contrast, "carry_idle": {"trigger": carry_trigger, "landed_trigger": {"checks": {}}},
        "track4": {"plan": [cp.Q3_MK], "best_q3": cp.CARRY_IDLE, "best_dual": None, "passed": {"K_SLOW27": False, "K_CARRY_IDLE": True}, "recent_candidates": [cp.CARRY_IDLE],
                   "recent_sharpes": {cp.CARRY_IDLE: 2.36}, "labels": cp.Q3_LABELS, "baseline": cp.BASELINE_RECENT, "baseline_mk": cp.BASELINE_RECENT_MK, "accounts": accounts,
                   "promotion": promotion, "book_check": {"recent_sharpe_008": {"quoted": 2.309, "recomputed": 2.3087, "consistent": True}}, "bootstrap": {f"{cp.CARRY_IDLE} − {cp.BASELINE_RECENT}": {cp.BASE_TAG: boot, cp.STRESS_TAG: boot}},
                   "five_year": [cp.BASELINE_5Y, cp.CARRY10_5Y, cp.CARRY_IDLE_5Y], "bootstrap_five": {f"{cp.CARRY_IDLE_5Y} − {cp.BASELINE_5Y}": {span: {cp.BASE_TAG: boot} for span in ("full_5y", "early_era", "recent_era")}},
                   "segments": five, "views": views, "taker_identical": None, "contrasts": {}, "contrasts_five": {}},
        "track4c": {"run_id": cp.BASELINE_RECENT, "capital_usd": None, "basis": "回落"},
        "gate7": {"threshold": 0.95, "pool": {"n_runs": 90, "n_raw": 270, "n_eff": 2.8, "expected_max_sr": {"n_raw": {"daily": 0.05, "annual": 1.1}, "n_eff": {"daily": 0.01, "annual": 0.27}}}, "pool_until": cp.POOL_UNTIL, "n_passed": 0, "n_all_groups_passed": 0, "by_code": {}, "not_in_scan": []},
        "checks": {"joint": {run_id: {"identity": 1e-14, "n_verified": 15, "netting_identity": 1e-14, "carry_counts": {"n_idle_entry_signals": 4331, "n_idle_blocked_leverage": 3548, "n_idle_blocked_spot": 758, "n_idle_opens": 25}} for run_id in (*cp.q27.CARRY_IDLE_RUNS, cp.BASELINE_RECENT, cp.CARRY10_RECENT)},
                   "triggers_consistent": True},
        "caveats": cp.P27_CAVEATS,
    }


def test_render_on_a_fabricated_data_is_well_formed_and_answers_four_questions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cp.c26, "render_capacity_markdown", lambda audit, title=True: ["（容量审计表由阶段二十六的同一函数渲染，另有用例）"])  # 容量审计的结构在阶段二十六测过
    data = _fake_data()
    data["answers"] = cp.p27_answers(data)
    assert len(data["answers"]) == 4 == len({item["q"] for item in data["answers"]}) and all(item["a"] for item in data["answers"])
    text = cp.render_p27_markdown(data)
    assert_tables_well_formed(text)
    assert "Q1 ·" in text and "Q4 ·" in text and "周期定律总表" in text and "只读附录" in text and cp.CARRY_PM75 in text
    assert "None" not in text and "nan" not in text  # 没有任何未格式化的空值漏进表格
    decisions = cp.p27_decisions(data)
    assert decisions["K_CARRY_IDLE"]["passed"] == data["carry_idle"]["trigger"]["passed"]
    assert decisions["q_v3"]["candidates"][cp.CARRY_IDLE]["n_passed"] == 2  # 伪造数据只过 ① 与 ④：回撤深于阈值、没有 _mk 场、Gate 1 unknown


# ======================================================================================
# 四、落盘复现（只在全量档运行）
# ======================================================================================
def _skip_unless_landed(relative: str) -> Any:
    return pytest.mark.skipif(not (REPO_ROOT / relative).exists(), reason=f"本机没有入库的 {relative}")


@pytest.mark.historical
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.CARRY_IDLE}/summary.json")
@pytest.mark.slow
def test_every_landed_phase27_joint_run_passes_the_registration_check() -> None:
    matrix, matrix26, matrix24 = cp._load_matrix(REPO_ROOT)
    specs = cp.joint_specs27(matrix, matrix24, [], None, None)
    seals: list[dict[str, Any]] = []
    for run_id in cp.q27.CARRY_IDLE_RUNS:
        summary = json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        block = cp.check_joint_run27(REPO_ROOT, run_id, specs[run_id], summary, None, seals)
        assert block["n_verified"] == 15 and block["identity"] <= c24.IDENTITY_TOL and block["window"] == specs[run_id]["window"]
    assert len(seals) == 3 and {item["n_series"] for item in seals} == {15}
    blocks = {run_id: cp.check_joint_run27(REPO_ROOT, run_id, specs[run_id], json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8")), None, []) for run_id in cp.q27.CARRY_IDLE_RUNS}
    assert set(blocks[cp.CARRY_IDLE]["carry_counts"]) >= set(cb.IDLE_COUNT_KEYS) and blocks[cp.CARRY_IDLE]["spot_collateral_ratio"] == 0.0
    assert not set(cb.IDLE_COUNT_KEYS) & set(blocks[cp.CARRY_PM75]["carry_counts"]) and blocks[cp.CARRY_PM75]["spot_collateral_ratio"] == 0.75


@pytest.mark.historical
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.CARRY_IDLE}/summary.json")
def test_landed_phase27_joint_run_check_refuses_a_tampered_run(tmp_path: Path) -> None:
    matrix, matrix26, matrix24 = cp._load_matrix(REPO_ROOT)
    spec = cp.joint_specs27(matrix, matrix24, [], None, None)[cp.CARRY_IDLE]
    folder = Path("reports/joint") / cp.CARRY_IDLE
    shutil.copytree(REPO_ROOT / folder, tmp_path / folder)
    summary_path = tmp_path / folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert cp.check_joint_run27(tmp_path, cp.CARRY_IDLE, spec, summary, None, [])["ai_source"] == spec["ai_sources"][0]
    summary["ai"]["trading"]["entry_thresh"] = 0.0053
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="不是 db03"):
        cp.check_joint_run27(tmp_path, cp.CARRY_IDLE, spec, summary, None, [])
    shutil.copy(REPO_ROOT / folder / "summary.json", summary_path)  # 还原汇总，只留配置快照的篡改
    snapshot = yaml.safe_load((tmp_path / folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    snapshot["config"]["carry"]["rules"]["idle_max_perp_leverage"] = 1.5
    (tmp_path / folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Carry 段"):
        cp.check_joint_run27(tmp_path, cp.CARRY_IDLE, spec, json.loads(summary_path.read_text(encoding="utf-8")), None, [])
    shutil.copy(REPO_ROOT / folder / "config_snapshot.yaml", tmp_path / folder / "config_snapshot.yaml")
    ro = cp.joint_specs27(matrix, matrix24, [], None, None)[cp.CARRY_PM75]
    assert cp.check_joint_run27(REPO_ROOT, cp.CARRY_PM75, ro, json.loads((REPO_ROOT / "reports/joint" / cp.CARRY_PM75 / "summary.json").read_text(encoding="utf-8")), None, [])["spot_collateral_ratio"] == 0.75


@pytest.mark.historical
@_skip_unless_landed(f"{cp.OUT_DIR}/comparison.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p27_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p27_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
