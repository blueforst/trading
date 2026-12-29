"""阶段三十 Track 4 的条件触发、条件场配置与横向对比（docs/PHASE30_REGISTER.md 第 3.7 节 / 第 5 节、规格书第 6 ~ 7 节、口径 K30-14 ~ K30-18）与联合层的阶段标签。

覆盖：
1. **登记**：``compare_p30.py`` 进 ``JOINT_MODULES``、入口 ``scripts/run_phase30_track4.py`` / ``scripts/compare_phase30.py`` 在位、六场条件运行的登记顺序 = 矩阵顺序、
   ``run_id`` 以 ``p30_`` 开头的联合运行记阶段三十、基线读数与矩阵 ``incumbent_references`` 一致；
2. **纯函数的机械判定**：``q4_plan30`` 的真值表（三个门禁各看一项；过线 ≥ 2 → 合体场；任一近期窗 ``Q_v4`` 落盘 → 触价 Maker 与 5 年窗）、
   ``best_classic_q4_30`` / ``combo_winner30`` 的同分取舍、落盘 ``trigger.json`` 对重算判定的逐项一致性、机械判词、2×2 归因系数的代数恒等式、
   五大反转窗口 / 相关 / FiLM 分化的手算例、``Q_v4`` 五条门禁的逐分支判定、容量审计对象的回落；
3. **触发清单与配置生成**（伪造树 + 仓内模板）：``plan_state30`` 的状态机（not_triggered / pending / configured / landed、半截目录记 stale）、
   ``Q_v4`` 的 AI 段按胜者格的预测源与折网格生成（21 折季度源在近期窗 10 折、63 折月度源 30 折）、Exec_best 的两个键、两个衍生场从胜出的近期窗场派生、
   拒绝覆写与未触发、生成的配置过联合层配置解析；
4. **编排冒烟**：联合层 AI 腿透传两个慢入快出键（K30-14）——关闭时汇总 / 快照逐字节不变，打开时 AI 腿规则与快照登记两个键、账本改变、恒等式仍成立；
5. **落盘复现（只在全量档运行）**：触发清单与三份 trigger.json 一致、已落盘的联合运行过登记核对、篡改即拒绝；入库对比报告由入库运行逐字节复现，
   报告与三份触发报告的每张表都过 GFM 口径的结构检查（直接写标准装饰器 ``@pytest.mark.historical``，申请 ``production_rule_sources`` 夹具）。
"""
from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from landed_paths import needs_rule_sources
from test_phase5_carry import assert_gfm_tables, assert_tables_well_formed

from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai.report import jsonable
from src.joint import compare_p24 as c24
from src.joint import compare_p30 as cp
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.oi_rev import pipeline as ov
from test_phase12a_quad_and_tcn import JOINT_MODULES, P30_JOINT_CONFIGS, redirected

JOINT_CONFIGS = REPO_ROOT / "configs" / "joint"
AI_CONFIGS = REPO_ROOT / "configs" / "indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase30_matrix.yaml").read_text(encoding="utf-8"))
EXEC_BEST = {"cell": "p30_exec_sifo_24h", "open_fraction": 0.5, "resize_reduce_fraction": 1.0}
ADAPT_BEST = {"cell": "p30_adapt_reg_d", "utc00_08": 1.70}
FILM_BEST = {"cell": "p30_blend_film_reg_d", "utc00_08": 1.65}


# ======================================================================================
# 一、登记
# ======================================================================================
def test_compare_p30_registers_the_module_entry_and_matrix_constants() -> None:
    assert "compare_p30.py" in JOINT_MODULES
    from scripts import compare_phase30 as entry

    assert (REPO_ROOT / "scripts" / "run_phase30_track4.py").is_file()
    assert entry.CRITICAL_GLOBS[-1] == "tests/test_phase30_*.py" and entry.CRITICAL_GLOBS[:-1] == entry.previous.CRITICAL_GLOBS
    assert entry.RECORD_TOOL == "scripts/compare_phase30.py --record-tests" and entry.previous.RECORD_TOOL == "scripts/compare_phase29.py --record-tests"
    assert sorted(path.stem for path in JOINT_CONFIGS.glob("p30_*.yaml")) == sorted(P30_JOINT_CONFIGS)  # configs/joint 下的 p30 配置与登记清单一一对应（条件场生成后登记）
    assert [item["id"] for item in MATRIX["track4_joint_qv4"]["conditional_runs"]] == list(cp.Q4_ALL)  # 登记顺序 = 矩阵顺序
    assert cp.CLASSIC_RECENT == (cp.Q4_EXEC, cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO) and set(cp.Q4_LABELS) == set(cp.Q4_ALL)
    assert cp.TEMPLATES == {"recent": "configs/joint/p29_q3_barbell.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"} == {
        "recent": MATRIX["track4_joint_qv4"]["base_joint_config"], "five_year": "configs/joint/p26_q_v2_5y.yaml"}
    joint = MATRIX["track4_joint_qv4"]
    assert joint["spot_collateral_ratio"] == 0.0 == cp.SPOT_COLLATERAL_CLASSIC and joint["capacity_fallback"] == cp.BASELINE_RECENT == "p29_q3_barbell"
    assert cp.BASELINE_RECENT_MK == MATRIX["incumbent_references"]["joint_recent"]["touch_maker_run_id"] and cp.BASELINE_5Y == MATRIX["incumbent_references"]["joint_5y"]["run_id"]
    recent, five = MATRIX["incumbent_references"]["joint_recent"], MATRIX["incumbent_references"]["joint_5y"]
    assert cp.BASELINE_BOOK == {"recent_sharpe_008": recent["sharpe_08"], "recent_ann_return": recent["ann_return_08"], "recent_mdd": -recent["max_drawdown_08"],
                                "recent_sharpe_015": recent["sharpe_15"], "recent_touch_maker_sharpe": recent["touch_maker_sharpe"],
                                "five_year_sharpe_008": five["sharpe_08"], "five_year_early_sharpe": five["early_sharpe_08"]}
    assert cp.POOL_UNTIL == "阶段三十" and cp.EXEC_KEYS == ("open_fraction", "resize_reduce_fraction") and cp.REGIME_D_RUN == ce.P25_REGIME_D_RUN
    assert len(cp.diag22_weights30()) == 5 and all(cp.DIAG_A in weights for weights in cp.diag22_weights30().values())  # 五个登记对照都以对角 28 × 28 为基点


def test_p30_joint_runs_are_labelled_phase30_and_other_prefixes_keep_their_labels() -> None:
    cfg = yaml.safe_load((JOINT_CONFIGS / "p29_q3_barbell.yaml").read_text(encoding="utf-8"))
    assert qd.load_quad_params(cfg, run_id="p30_q4_adapt").stage == qd.STAGE_P30
    assert qd.STAGE_P30 == ce.P30_STAGE  # 与独立 AI 线的阶段标签同一常量
    assert qd.load_quad_params(cfg, run_id="p29_q3_barbell").stage == qd.STAGE_P29 and qd.load_quad_params(cfg, run_id="p24_q_regd_10_net").stage == qd.STAGE_P24


# ======================================================================================
# 二、纯函数的机械判定
# ======================================================================================
def test_q4_plan_truth_table_follows_the_registered_section() -> None:
    def triggers(exec_on: bool, adapt: bool, film: bool) -> dict[str, Any]:
        return {"exec": exec_on, "adapt": adapt, "film": film}

    assert cp.q4_plan30(triggers(False, False, False), []) == []  # 三个门槛都不过线：什么也不触发
    assert cp.q4_plan30(triggers(True, False, False), []) == [cp.Q4_EXEC]
    assert cp.q4_plan30(triggers(False, True, False), []) == [cp.Q4_ADAPT]
    assert cp.q4_plan30(triggers(False, False, True), []) == [cp.Q4_FILM]
    assert cp.q4_plan30(triggers(True, True, False), []) == [cp.Q4_EXEC, cp.Q4_ADAPT, cp.Q4_COMBO]  # 过线 ≥ 2 → 合体场；顺序 = 登记顺序
    assert cp.q4_plan30(triggers(False, True, True), []) == [cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO]
    assert cp.q4_plan30(triggers(True, True, True), []) == [cp.Q4_EXEC, cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO]
    # 任一近期窗 Q_v4 落盘 → 胜出者的触价 Maker 与 5 年窗（衍生场只在源场落盘之后）
    assert cp.q4_plan30(triggers(False, True, False), [cp.Q4_ADAPT]) == [cp.Q4_ADAPT, cp.Q4_MK, cp.Q4_5Y]
    assert cp.q4_plan30(triggers(False, False, False), [cp.Q4_COMBO]) == [cp.Q4_MK, cp.Q4_5Y]


def test_best_classic_and_combo_winner_break_ties_by_registered_order() -> None:
    assert cp.best_classic_q4_30({}) is None and cp.best_classic_q4_30({cp.Q4_ADAPT: None}) is None
    assert cp.best_classic_q4_30({cp.Q4_ADAPT: 2.4, cp.Q4_FILM: 2.5}) == cp.Q4_FILM
    assert cp.best_classic_q4_30({cp.Q4_FILM: 2.4, cp.Q4_ADAPT: 2.4}) == cp.Q4_ADAPT  # 同分取登记顺序靠前
    assert cp.best_classic_q4_30({cp.Q4_MK: 9.9, cp.Q4_5Y: 9.9, cp.Q4_COMBO: 1.0}) == cp.Q4_COMBO  # _mk / _5y 不进候选
    assert cp.combo_winner30({"Adapt_best": ADAPT_BEST, "Film_best": FILM_BEST}) == ADAPT_BEST  # Adapt 1.70 > Film 1.65
    assert cp.combo_winner30({"Adapt_best": ADAPT_BEST, "Film_best": {**FILM_BEST, "utc00_08": 1.80}})["cell"] == "p30_blend_film_reg_d"
    assert cp.combo_winner30({"Adapt_best": ADAPT_BEST, "Film_best": {**FILM_BEST, "utc00_08": 1.70}}) == ADAPT_BEST  # 同分取登记顺序靠前的 Adapt
    assert cp.combo_winner30({"Adapt_best": None, "Film_best": FILM_BEST}) == FILM_BEST and cp.combo_winner30({"Adapt_best": None, "Film_best": None}) is None
    # 容量审计对象：近期窗 0.08% 档净夏普最高的 Q_v4（不问门禁），没有触发的运行回落 Q_v3 旗舰
    assert cp.capacity_object30({cp.Q4_ADAPT: 2.3, cp.Q4_FILM: 2.5})["run_id"] == cp.Q4_FILM
    assert cp.capacity_object30({})["run_id"] == "p29_q3_barbell" and "回落" in cp.capacity_object30({})["basis"]


def _entry(point: float, low: float, high: float) -> dict[str, Any]:
    return {cp.BASE_TAG: {"sharpe": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not (low <= 0.0 <= high)}},
            cp.MAKER_TAG: {"sharpe": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not (low <= 0.0 <= high)}}}


def test_verdict_words_follow_the_interval() -> None:
    assert (cp._verdict(_entry(0.2, 0.05, 0.4)), cp._verdict(_entry(-0.2, -0.4, -0.05)), cp._verdict(_entry(0.2, -0.05, 0.4))) == ("稳定改善", "稳定退步", "证据不足")
    assert cp._verdict({"maker": {"sharpe": {"ci_low": None}}}, cp.MAKER_TAG) == "不可判定"
    assert cp._list(["a", "b"]) == "`a`、`b`" and cp._tick(None) == "无" and cp._tick("x") == "`x`"
    assert cp._t3_status_text({"status": None, "evidence": {"status": "ok", "reason": "", "source": "outputs/x.csv"}}) == "可判定（outputs/x.csv）"
    assert cp._t3_status_text({"status": "missing", "evidence": {"status": "blocked", "reason": "越窗", "source": ""}}) == "missing（越窗）" and cp._t3_status_text(None) == "缺证"


def test_blend_time_decay_block_is_empty_or_inherited_from_the_a_side_source() -> None:
    """融合运行不训练：summary.time_decay 只能是空的，或逐位等于 A 侧源运行自己的登记汇总（pipeline 对带半衰期的 LightGBM 正文配置照常汇总复用来源的逐折登记）。"""
    inherited = {"n_runs": 189, "half_life_days": 540.0, "w_min": {"median": 0.42, "min": 0.2, "max": 0.85}}
    assert cp.blend_decay_ok30(inherited, inherited) and cp.blend_decay_ok30(dict(inherited), inherited)
    assert cp.blend_decay_ok30(None, inherited) and cp.blend_decay_ok30({}, inherited) and cp.blend_decay_ok30({"n_runs": 0}, inherited) and cp.blend_decay_ok30("x", inherited)
    assert not cp.blend_decay_ok30({**inherited, "n_runs": 188}, inherited) and not cp.blend_decay_ok30(inherited, None)  # 自己编的登记、或 A 侧没有登记 → 拒绝
    assert not cp.blend_decay_ok30(inherited, {"n_runs": 0})


def test_diag22_weights_are_the_registered_main_effects_and_interaction() -> None:
    """A = 28×28、B = 28×42、C = 42×28、D = 42×42：LGBM 侧主效应 = mean(C − A, D − B)、MLP 侧 = mean(B − A, D − C)、交互项 = D − C − B + A。"""
    weights = cp.diag22_weights30()
    rng = np.random.default_rng(0)
    series = {name: rng.normal(0.0005, 0.01, 500) for name in (cp.DIAG_A, cp.DIAG_B, cp.DIAG_C, cp.DIAG_D)}
    got = {name: sum(coef * series[key] for key, coef in w.items()) for name, w in weights.items()}
    a, b, c, d = (series[key] for key in (cp.DIAG_A, cp.DIAG_B, cp.DIAG_C, cp.DIAG_D))
    assert np.allclose(got["LGBM 侧 42 维对 28 维（主效应）"], 0.5 * (c - a) + 0.5 * (d - b)) and np.allclose(got["MLP 侧 42 维对 28 维（主效应）"], 0.5 * (b - a) + 0.5 * (d - c))
    assert np.allclose(got["交互项 (42×42 − 42×28) − (28×42 − 28×28)"], d - c - b + a)
    assert all(abs(sum(w.values())) < 1e-12 for w in weights.values())  # 每个对照的系数和为 0
    assert (cp.DIAG_A, cp.DIAG_B, cp.DIAG_C, cp.DIAG_D) == ("p28_ms_blend_28d_reg_d", "p30_diag_lgbm28_mlp42_reg_d", "p30_diag_lgbm42_mlp28_reg_d", "p28_ms_blend_gate_reg_d")


def test_reversal_windows_corr_and_film_facts_match_hand_values() -> None:
    days = [f"2024-{month:02d}-{day:02d}" for month, day in ((8, 4), (8, 5), (8, 6), (8, 7), (9, 20), (9, 21))]
    returns = np.array([0.0, 0.10, -0.05, 0.02, 0.03, 0.0])
    facts = cp.window_facts30(days, returns, {"VSQ_2408": ["2024-08-05", "2024-09-20"]})
    assert facts["VSQ_2408"]["n_days"] == 4 and abs(facts["VSQ_2408"]["total_return"] - (1.10 * 0.95 * 1.02 * 1.03 - 1.0)) < 1e-15
    assert abs(facts["VSQ_2408"]["max_drawdown"] - (1.10 * 0.95 / 1.10 - 1.0)) < 1e-15  # 窗口内净值 / 窗口内运行最高 − 1 的最小值（第二日回撤 5%）
    assert cp.window_facts30(days, returns, {"X": ["2025-01-01", "2025-01-31"]})["X"] == {"total_return": None, "max_drawdown": None, "n_days": 0}  # 账本覆盖不了的窗口：记 0 天、读数 None（不填零）
    windows = {"W": ["2024-08-05", "2024-09-20"]}
    daily = {"g1": (days, returns.tolist()), "g2": (days, (-returns).tolist()), "g3": (days, (returns * 0.5).tolist())}
    block = cp.reversal30(daily, windows)
    assert set(block["windows"]["W"]["groups"]) == {"g1", "g2", "g3"} and block["windows"]["W"]["median"] == pytest.approx(np.prod(1.0 + 0.5 * returns[1:5]) - 1.0)  # 三组 {a, −a, a/2} 的中位 = a/2 那一组
    assert block["sum"]["median"] == pytest.approx(block["windows"]["W"]["median"]) and block["windows"]["W"]["groups"]["g2"]["total_return"] < 0 < block["windows"]["W"]["groups"]["g1"]["total_return"]
    assert block["sum"]["n_complete_groups"] == 3
    partial = cp.reversal30(daily, {"W": ["2024-08-05", "2024-09-20"], "X": ["2021-11-10", "2021-12-20"]})  # 近期窗账本：第二个窗口一天都没有 → 五窗之和 None、覆盖组数 0
    assert partial["sum"] == {"median": None, "groups": {"g1": None, "g2": None, "g3": None}, "n_complete_groups": 0} and partial["windows"]["X"]["median"] is None
    assert partial["windows"]["X"]["n_days"] == {"g1": 0, "g2": 0, "g3": 0} and partial["windows"]["W"]["median"] == pytest.approx(block["windows"]["W"]["median"])
    long_days = [f"2024-{1 + index // 28:02d}-{1 + index % 28:02d}" for index in range(100)]  # 100 个共同日期（不足 60 天记 None）
    long_returns = np.sin(np.arange(100) / 3.0) * 0.01
    assert cp.daily_corr30({"daily": {"g1": (long_days, long_returns.tolist()), "g2": (long_days, long_returns.tolist())}}, {"daily": {"g1": (long_days, (-long_returns).tolist())}}) == pytest.approx(-1.0)
    assert cp.daily_corr30({"daily": {"g1": (long_days, long_returns.tolist())}}, {"daily": (long_days, long_returns.tolist())}) == pytest.approx(1.0)  # 单条序列（T3 参照）也接受
    assert cp.daily_corr30({"daily": {"g1": (days[:3], returns[:3].tolist())}}, {"daily": {"g1": (days, returns.tolist())}}) is None  # 共同日期不足 60 天
    film = cp.film_facts30({"run_id": "x", "film_ctx": {"n_runs": 189, "n_params_added": 864, "ctx_names": ["a"], "cs_alpha_abs_mean": {"median": 0.1, "min": 0.01, "max": 0.3},
                                                           "cs_alpha_abs_max": {"median": 0.5}, "test": {"n_sections": 1000, "groups": {
                                                               "vol_ratio_ge_1": {"n_sections": 400, "gamma_mean": 0.20, "gamma_time_std": 0.1, "beta_mean": -0.05, "beta_time_std": 0.2},
                                                               "vol_ratio_lt_1": {"n_sections": 600, "gamma_mean": 0.10, "gamma_time_std": 0.1, "beta_mean": 0.05, "beta_time_std": 0.2},
                                                               "breadth_gt_0_7": {"gamma_mean": 0.3, "beta_mean": 0.0}, "breadth_lt_0_3": {"gamma_mean": 0.0, "beta_mean": 0.0}, "all": {}}}, "note": "n"}})
    assert film["contrast"]["vol_high_minus_low"] == {"gamma_mean": pytest.approx(0.10), "beta_mean": pytest.approx(-0.10), "gamma_time_std": 0.0, "beta_time_std": 0.0}
    assert film["contrast"]["breadth_high_minus_low"]["gamma_mean"] == pytest.approx(0.30) and film["n_sections"] == 1000 and film["cs_alpha_abs_mean"]["max"] == 0.3
    with pytest.raises(ValueError, match="film_ctx"):
        cp.film_facts30({"run_id": "x"})


def test_trigger_consistency30_compares_every_registered_reading() -> None:
    recomputed = {"thresholds": {"a": 1.0}, "n_passed": 1, "n_candidates": 2, "K_ADAPT30_passed": True, "Adapt_best": ADAPT_BEST,
                  "candidates": {"p30_adapt_reg_d": {"utc00_08": 1.7, "abs_corr_vs_t3": 0.05, "checks": {"x": True}, "passed": True},
                                 "p30_adapt_exec_reg_d": {"utc00_08": 1.5, "abs_corr_vs_t3": None, "checks": {"x": False}, "passed": False}},
                  "t3_reference": {"run": "p23_ref_t3_dev", "status": "ok", "evidence": {"n_days": 912}}}
    landed = json.loads(json.dumps(recomputed))
    assert cp.trigger_consistency30(landed, recomputed) == {"consistent": True, "checks": {"thresholds": True, "counts": True, "K_ADAPT30_passed": True, "Adapt_best": True, "candidates": True, "t3_reference": True, "readings": True}, "diff": []}
    assert cp.trigger_consistency30(None, recomputed)["consistent"] is False
    for mutate, key in (
        (lambda item: item["thresholds"].__setitem__("a", 2.0), "thresholds"),
        (lambda item: item.__setitem__("n_passed", 0), "counts"),
        (lambda item: item.__setitem__("K_ADAPT30_passed", False), "K_ADAPT30_passed"),
        (lambda item: item.__setitem__("Adapt_best", None), "Adapt_best"),
        (lambda item: item["candidates"]["p30_adapt_reg_d"].__setitem__("utc00_08", 1.71), "readings"),
        (lambda item: item["candidates"]["p30_adapt_reg_d"]["checks"].__setitem__("x", False), "readings"),
        (lambda item: item["candidates"]["p30_adapt_reg_d"].__setitem__("abs_corr_vs_t3", None), "readings"),  # 有读数变缺证
        (lambda item: item["candidates"].pop("p30_adapt_exec_reg_d"), "candidates"),
        (lambda item: item["t3_reference"].__setitem__("status", "missing"), "t3_reference"),
    ):
        other = json.loads(json.dumps(recomputed))
        mutate(other)
        verdict = cp.trigger_consistency30(other, recomputed)
        assert verdict["consistent"] is False and verdict["checks"][key] is False, key


def _joint_views(sharpe: float, mdd: float = -0.10, ann: float = 0.45, stress: float = 2.30, maker: float | None = None) -> dict[str, Any]:
    view = {"sharpe": sharpe, "ann_return": ann, "max_drawdown": mdd}
    out = {cp.BASE_TAG: view, cp.STRESS_TAG: {"sharpe": stress}}
    if maker is not None:
        out[cp.MAKER_TAG] = {"sharpe": maker}
    return out


def test_q_v4_promotion_gates_follow_the_registered_matrix_limits() -> None:
    limits = dict(MATRIX["track4_joint_qv4"]["promotion_gates_Q_v4"])
    base_sharpe, base_mdd, base_ann = 2.4431, -0.1157, 0.4337
    five = {cp.BASELINE_5Y: {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 2.0910}, "early_era": {"sharpe": 1.5866}}}}}
    reversal = {cp.BASELINE_5Y: {"sum": {"median": -0.10}}}
    accounts = {"ok": {"min_margin_ratio": 0.40, "deleverage_n_triggers": 2}, "bad": {"min_margin_ratio": 0.30, "deleverage_n_triggers": 9}}
    by_tag = {cp.BASE_TAG: {cp.BASELINE_RECENT: {"sharpe": base_sharpe, "ann_return": base_ann, "max_drawdown": base_mdd}, "ok": {"sharpe": 2.50, "ann_return": 0.45, "max_drawdown": -0.11},
                            "bad": {"sharpe": 2.50, "ann_return": 0.45, "max_drawdown": -0.11}},
              cp.STRESS_TAG: {cp.BASELINE_RECENT: {"sharpe": 2.2354}, "ok": {"sharpe": 2.30}, "bad": {"sharpe": 2.30}},
              cp.MAKER_TAG: {cp.BASELINE_RECENT_MK: {"sharpe": 2.5170}, "ok_mk": {"sharpe": 2.60}, "bad_mk": {"sharpe": 2.60}}}
    five["ok_5y"] = {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 2.20}, "early_era": {"sharpe": 1.60}}}}
    five["bad_5y"] = {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": 2.20}, "early_era": {"sharpe": 1.60}}}}
    reversal["ok_5y"], reversal["bad_5y"] = {"sum": {"median": -0.05}}, {"sum": {"median": -0.12}}  # ok 的五窗之和优于 Q_v3（-0.10），bad 不如
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok", "bad"], best_q4="ok", limits=limits, gate_1="passed", sealed=True,
                              maker_run={"ok": "ok_mk", "bad": "bad_mk"}, five_run={"ok": "ok_5y", "bad": "bad_5y"}, accounts=accounts)
    assert out["candidates"]["ok"]["passed"] and out["candidates"]["ok"]["n_passed"] == 5 and [item["run_id"] for item in out["passed_all"]] == ["ok"]
    bad = out["candidates"]["bad"]
    assert bad["failed"] == ["d", "e"] and bad["n_passed"] == 3 and not bad["passed"]
    assert bad["checks"]["d"]["reversal_sum"] == -0.12 and bad["checks"]["d"]["baseline_reversal_sum"] == -0.10 and limits["gate4_reversal_sum_better_than_qv3"] is True
    assert bad["checks"]["e"]["n_deleverage_triggers"] == 9 and bad["checks"]["e"]["min_margin_ratio"] == 0.30
    # ① 严格大于：恰好等于 2.4431 不过；年化下限 43.37% 取等号过
    by_tag[cp.BASE_TAG]["ok"]["sharpe"] = base_sharpe
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok"], best_q4="ok", limits=limits, gate_1="passed", sealed=True, maker_run={"ok": "ok_mk"}, five_run={"ok": "ok_5y"}, accounts=accounts)
    assert out["candidates"]["ok"]["failed"] == ["a"]
    # ② 主判据：回撤浅于 -11.57%；备选：卡玛提升 ≥ +0.25 且回撤 ≤ 12.0%
    by_tag[cp.BASE_TAG]["ok"].update(sharpe=2.50, max_drawdown=-0.1180, ann_return=0.45)
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok"], best_q4="ok", limits=limits, gate_1="passed", sealed=True, maker_run={"ok": "ok_mk"}, five_run={"ok": "ok_5y"}, accounts=accounts)
    assert out["candidates"]["ok"]["failed"] == ["b"]  # 回撤 11.80% 更深，卡玛 0.45 / 0.118 = 3.81 对基线 3.75 只提升 +0.06
    by_tag[cp.BASE_TAG]["ok"].update(ann_return=0.60)  # 卡玛 5.08，提升 +1.34 ≥ 0.25 且回撤 11.80% ≤ 12.0% → 备选过
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok"], best_q4="ok", limits=limits, gate_1="passed", sealed=True, maker_run={"ok": "ok_mk"}, five_run={"ok": "ok_5y"}, accounts=accounts)
    assert out["candidates"]["ok"]["passed"]
    # ⑤ Gate 1 未过 / 封存未过 → ⑤ 不过；③ / ④ 没有派生场 → 不可判定、不记通过
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok"], best_q4="ok", limits=limits, gate_1="unknown", sealed=True, maker_run={}, five_run={}, accounts=accounts)
    assert out["candidates"]["ok"]["failed"] == ["c", "d", "e"] and out["candidates"]["ok"]["undeterminable"] == ["c", "d"]
    out = cp.q_v4_promotion30(by_tag, five, reversal, ["ok"], best_q4="ok", limits=limits, gate_1="passed", sealed=False, maker_run={"ok": "ok_mk"}, five_run={"ok": "ok_5y"}, accounts=accounts)
    assert out["candidates"]["ok"]["failed"] == ["e"] and out["candidates"]["ok"]["checks"]["e"]["sealed"] is False


# ======================================================================================
# 三、触发清单与配置生成（伪造树 + 仓内模板）
# ======================================================================================
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _trigger(track: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"stage": ce.P30_STAGE, "track": track, "thresholds": {"k": 1.0}, "candidates": {}, "n_passed": 0, "n_candidates": 0, **body}


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Any]:
    """伪造的仓库根：仓内两份联合模板（真实的）、阶段三十矩阵（真实的）与三份 trigger.json（Exec 不过线、Adapt / Film 各有一个胜者）。"""
    for name in cp.TEMPLATES.values():
        _write(tmp_path / name, (REPO_ROOT / name).read_text(encoding="utf-8"))
    _write(tmp_path / cp.MATRIX_PATH, (REPO_ROOT / cp.MATRIX_PATH).read_text(encoding="utf-8"))
    _write(tmp_path / ce.P30_OUT_DIR["exec"] / ce.P30_TRIGGER_FILE, json.dumps(_trigger("exec", {"K_EXEC30_24h_passed": False, "Exec_best": None})))
    _write(tmp_path / ce.P30_OUT_DIR["adapt"] / ce.P30_TRIGGER_FILE, json.dumps(_trigger("adapt", {"K_ADAPT30_passed": True, "Adapt_best": ADAPT_BEST})))
    _write(tmp_path / ce.P30_OUT_DIR["film"] / ce.P30_TRIGGER_FILE, json.dumps(_trigger("film", {"K_FILM30_passed": True, "Film_best": FILM_BEST})))
    return {"root": tmp_path}


def _land(root: Path, run_id: str, sharpe: float) -> None:
    _write(root / cp.JOINT_DIR / run_id / "summary.json", json.dumps({"groups": {g: {"levels": {cp.BASE_TAG: {"metrics": {"sharpe": sharpe + d}}}} for g, d in (("g1", -0.1), ("g2", 0.0), ("g3", 0.1))}}))


def _land_winner_cell(root: Path, cell_id: str, track: str, source: str, *, test_months: int, n_folds: int, regime: str = "defensive") -> None:
    """胜者格的最小落盘：格汇总（预测源 + 覆写键）、预测源的三份组级文件与配置（取仓内 ``p30_lgbm_q21_hl540.yaml`` 的正文，只改折网格与运行名）。"""
    for rep in ("g1", "g2", "g3"):
        _write(root / "outputs" / source / f"predictions_{rep}.parquet", f"fake-{rep}")
    cfg = yaml.safe_load((AI_CONFIGS / "p30_lgbm_q21_hl540.yaml").read_text(encoding="utf-8"))
    cfg["run"]["name"] = source
    cfg["folds"].update(test_months=test_months, n_folds=n_folds)
    _write(root / "configs/indep_ai" / f"{source}.yaml", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    rules = {"resize_fraction": 0.5, "resize_reduce_fraction": None, "open_fraction": None, "regime_scale_mode": regime, "regime_defillama_lag": 1}
    _write(root / ce.P30_RUNS_DIR[track] / cell_id / "summary.json", json.dumps({"cell": cell_id, "prediction_run": source, "rules": rules}))


def test_plan_state30_marks_triggered_landed_pending_and_stale(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = cp.plan_state30(root)
    assert state["trigger"] == {"exec": False, "adapt": True, "film": True, "Exec_best": None, "Adapt_best": ADAPT_BEST, "Film_best": FILM_BEST}
    assert state["plan"] == [cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO] and state["landed"] == [] and state["classic"] == [] and state["best"] is None
    assert state["status"][cp.Q4_ADAPT] == "pending" and state["status"][cp.Q4_EXEC] == "not_triggered" and state["status"][cp.Q4_MK] == "not_triggered"
    _write(root / cp.JOINT_DIR / "p30_q4_stale" / "run.log", "x")
    assert cp.plan_state30(root)["stale"] == ["p30_q4_stale"] and cp.plan_state30(root)["landed"] == []  # 半截目录不算落盘
    (root / ce.P30_OUT_DIR["film"] / ce.P30_TRIGGER_FILE).unlink()
    with pytest.raises(SystemExit, match="Track 3 的触发判定还没有落盘"):
        cp.plan_state30(root)


def test_make_config30_builds_the_ai_leg_from_the_winner_cell_with_its_own_fold_grid(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = cp.plan_state30(root)
    for name in (cp.Q4_EXEC, cp.Q4_MK, cp.Q4_5Y):  # Exec 没过线、近期窗没有落盘的 Q_v4：不实现、不生成
        with pytest.raises(SystemExit, match="没有触发|没有已落盘"):
            cp.make_config30(root, name, state)
    _land_winner_cell(root, "p30_adapt_reg_d", "adapt", "p30_blend_adapt_r1", test_months=1, n_folds=63)  # 63 折月度源：近期窗是 30 折（2023-12 ~ 2026-05）
    _land_winner_cell(root, "p30_blend_film_reg_d", "film", "p30_blend_film_raw", test_months=3, n_folds=21)
    path = cp.make_config30(root, cp.Q4_ADAPT, state)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["recent"]).read_text(encoding="utf-8"))
    assert cfg["run"]["name"] == cp.Q4_ADAPT and cfg["portfolio"] == template["portfolio"]  # Q_v3 的规则杠铃开关原样保留
    assert cfg["carry"] == {**template["carry"], "account": {**template["carry"]["account"], "spot_collateral_ratio": 0.0}}  # Classic 显式 0.0
    assert {k: v for k, v in cfg.items() if k not in ("ai", "run", "carry")} == {k: v for k, v in template.items() if k not in ("ai", "run", "carry")}
    ai = cfg["ai"]
    assert ai["enabled"] is True and ai["group_preds_mode"] is True and ai["reuse_preds"] == ["outputs/p30_blend_adapt_r1"] and ai["run"]["name"] == "p30_blend_adapt_r1"
    assert set(ai["reuse_preds_sha256"]) == {"g1", "g2", "g3"} and all(len(value) == 64 for value in ai["reuse_preds_sha256"].values())
    assert ai["folds"] == {**ai["folds"], "test_months": 1, "n_folds": 30, "fit_start": template["ai"]["folds"]["fit_start"], "oos_start": template["ai"]["folds"]["oos_start"]}
    assert ai["data"]["start"] == template["ai"]["data"]["start"] and "execution_watch" not in ai["trading"]
    assert ai["trading"]["resize_fraction"] == 0.5 and ai["trading"]["regime_scale_mode"] == "defensive" and "regime_defillama_lag" not in ai["trading"]  # 滞后 1 = 缺省，不写
    assert all(key not in ai["trading"] for key in cp.EXEC_KEYS)  # Exec 没过线：合体场 / 替换场都不带两个慢入快出键
    assert path.read_text(encoding="utf-8").startswith(f"# crypto_xs_quant — 阶段三十 Track 4 · 条件联合运行 · {cp.Q4_ADAPT}")
    assert "Adapt_best = p30_adapt_reg_d" in path.read_text(encoding="utf-8") and "Film_best = p30_blend_film_reg_d" in path.read_text(encoding="utf-8")
    assert cp.plan_state30(root)["status"][cp.Q4_ADAPT] == "configured"
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config30(root, cp.Q4_ADAPT, state)
    with pytest.raises(SystemExit, match="未登记"):
        cp.make_config30(root, "p30_q4_other", state)
    spec = cp._spec_from_config(cfg, cp.Q4_ADAPT)
    assert spec["window"] == "recent" and spec["label"] == cp.Q4_LABELS[cp.Q4_ADAPT] and spec["ai_sources"] == ["p30_blend_adapt_r1"]
    assert spec["regime"] == "defensive" and spec["resize"] == 0.5 and spec["budget_name"] == "1.00x" and spec["netting"] is True and spec["maker"] == qp.MAKER_IDEAL
    assert spec["spot_collateral"] == 0.0 and spec["tier"] == (0.002, 0.0004, 0.03) and spec["exec"] == {"open_fraction": None, "resize_reduce_fraction": None}
    assert spec["grid"] == {"test_months": 1, "n_folds": 30, "fold_offset": 33, "source_n_folds": 63}
    # 21 折季度源：近期窗 10 折、偏移 11；d_only 口径（没有 Regime）→ 规则段不写 regime_scale_mode
    _land_winner_cell(root, "p30_blend_film_reg_d", "film", "p30_blend_film_raw", test_months=3, n_folds=21, regime="off")
    film = yaml.safe_load(cp.make_config30(root, cp.Q4_FILM, cp.plan_state30(root)).read_text(encoding="utf-8"))
    assert film["ai"]["folds"]["n_folds"] == 10 and film["ai"]["folds"]["test_months"] == 3 and film["ai"]["trading"]["resize_fraction"] == 0.5
    assert "regime_scale_mode" not in film["ai"]["trading"] and cp._spec_from_config(film, cp.Q4_FILM)["grid"] == {"test_months": 3, "n_folds": 10, "fold_offset": 11, "source_n_folds": 21}
    combo = yaml.safe_load(cp.make_config30(root, cp.Q4_COMBO, cp.plan_state30(root)).read_text(encoding="utf-8"))  # Adapt 1.70 > Film 1.65 → 合体场用 Adapt 的预测
    assert combo["ai"]["reuse_preds"] == ["outputs/p30_blend_adapt_r1"] and all(key not in combo["ai"]["trading"] for key in cp.EXEC_KEYS)
    assert sorted(path.stem for path in (root / "configs/joint").glob("p30_*.yaml")) == sorted([cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO])


def test_make_config30_adds_the_exec_keys_when_exec_best_exists_and_derives_mk_and_5y(tree: dict[str, Any]) -> None:
    root = tree["root"]
    _write(root / ce.P30_OUT_DIR["exec"] / ce.P30_TRIGGER_FILE, json.dumps(_trigger("exec", {"K_EXEC30_24h_passed": True, "Exec_best": {"cell": EXEC_BEST["cell"], "family": "24h"}})))
    cell = ce.p30_find_cell(ce.p30_load_matrix(root), EXEC_BEST["cell"])
    rules = {"resize_fraction": cell.resize_fraction, "resize_reduce_fraction": cell.resize_reduce_fraction, "open_fraction": cell.open_fraction, "regime_scale_mode": cell.mode, "regime_defillama_lag": 1}
    _write(root / ce.P30_RUNS_DIR["exec"] / cell.id / "summary.json", json.dumps({"cell": cell.id, "rules": rules}))
    state = cp.plan_state30(root)
    assert state["trigger"]["exec"] is True and state["exec_best"] == {"cell": EXEC_BEST["cell"], "open_fraction": cell.open_fraction, "resize_reduce_fraction": cell.resize_reduce_fraction}
    assert state["plan"] == [cp.Q4_EXEC, cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO]  # 近期窗还没有落盘的 Q_v4：两个衍生场不触发
    exec_cfg = yaml.safe_load(cp.make_config30(root, cp.Q4_EXEC, state).read_text(encoding="utf-8"))
    template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["recent"]).read_text(encoding="utf-8"))
    assert exec_cfg["ai"] == {**template["ai"], "trading": {**template["ai"]["trading"], "open_fraction": cell.open_fraction, "resize_reduce_fraction": cell.resize_reduce_fraction}}  # Q_v3 的 AI 腿只多两个键
    assert cp._spec_from_config(exec_cfg, cp.Q4_EXEC)["exec"] == {"open_fraction": cell.open_fraction, "resize_reduce_fraction": cell.resize_reduce_fraction}
    params = qd.load_quad_params(exec_cfg, run_id=cp.Q4_EXEC)
    assert params.stage == qd.STAGE_P30 and params.ai.rules.open_fraction == cell.open_fraction and params.ai.rules.resize_reduce_fraction == cell.resize_reduce_fraction
    assert params.ai.rules.resize_fraction == 0.5 and params.tri.cta_inverse_r_scale is True and params.tri.oi_dvol_gate_min_pct == 0.33 and params.tri.tradfi_guard is False
    _land(root, cp.Q4_EXEC, 2.4)
    state = cp.plan_state30(root)
    assert state["plan"] == [cp.Q4_EXEC, cp.Q4_ADAPT, cp.Q4_FILM, cp.Q4_COMBO, cp.Q4_MK, cp.Q4_5Y] and state["landed"] == [cp.Q4_EXEC] and state["best"] == cp.Q4_EXEC
    assert state["status"][cp.Q4_ADAPT] == "pending" and state["status"][cp.Q4_MK] == "pending" and all(state["status"][name] == "not_triggered" for name in cp.Q4_ALL if name not in state["plan"])
    exec_run = yaml.safe_load((root / "configs/joint" / f"{cp.Q4_EXEC}.yaml").read_text(encoding="utf-8"))
    mk = yaml.safe_load(cp.make_config30(root, cp.Q4_MK, state).read_text(encoding="utf-8"))
    assert mk["cost"]["maker_fill_model"] == qp.BAR_TOUCH and mk["run"]["name"] == cp.Q4_MK
    assert {k: v for k, v in mk.items() if k not in ("cost", "run")} == {k: v for k, v in exec_run.items() if k not in ("cost", "run")} and "maker_fill_model" not in exec_run["cost"]
    five = yaml.safe_load(cp.make_config30(root, cp.Q4_5Y, state).read_text(encoding="utf-8"))
    five_template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["five_year"]).read_text(encoding="utf-8"))
    assert five["data"] == five_template["data"] and five["panel_variant"] == five_template["panel_variant"] and five["cost"]["maker_fill_model"] == qp.BAR_TOUCH
    assert five["ai"]["folds"] == five_template["ai"]["folds"]  # 21 折季度源：5 年窗 21 折、偏移 0（与阶段二十六的模板逐键相同）
    assert five["ai"]["data"]["start"] == five_template["ai"]["data"]["start"] and five["ai"]["reuse_preds"] == exec_run["ai"]["reuse_preds"]
    assert five["ai"]["trading"]["open_fraction"] == cell.open_fraction and five["portfolio"] == exec_run["portfolio"] and five["run"]["name"] == cp.Q4_5Y
    assert cp._spec_from_config(five, cp.Q4_5Y)["window"] == "five_year" and cp._spec_from_config(five, cp.Q4_5Y)["grid"] == {"test_months": 3, "n_folds": 21, "fold_offset": 0, "source_n_folds": 21}
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config30(root, cp.Q4_5Y, state)


def test_capacity_outputs_are_written_once(tree: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    root = tree["root"]
    monkeypatch.setattr(cp.c26, "render_capacity_markdown", lambda audit, *, title=True: [f"- 对象：`{audit['run_id']}`"])  # 渲染本身由阶段二十六的用例守
    audit = {"run_id": cp.BASELINE_RECENT, "basis": "x", "capacity_cap": {"capital_usd": 1000.0}, "coverage": {}, "tiers": [], "fills": {}}
    assert cp.capacity_existing(root) == []
    written = cp.write_capacity_outputs(root, audit)
    assert [path.name for path in written] == ["capacity_audit.md", "capacity_audit.json"] and cp.capacity_existing(root) == ["capacity_audit.json", "capacity_audit.md"]
    assert json.loads((root / cp.OUT_DIR / "capacity_audit.json").read_text(encoding="utf-8"))["run_id"] == cp.BASELINE_RECENT
    with pytest.raises(FileExistsError, match="只写一次"):
        cp.write_capacity_outputs(root, audit)


# ======================================================================================
# 四、编排冒烟：联合层 AI 腿透传两个慢入快出键（K30-14）
# ======================================================================================
@pytest.mark.slow
def test_smoke_joint_ai_leg_passes_the_two_exec_keys_through_and_is_unchanged_when_off(tmp_path: Path) -> None:
    base = redirected(JOINT_CONFIGS / "p29_q3_barbell.yaml", tmp_path)
    off = qd.run_phase12a_quad(copy.deepcopy(base), smoke=True, run_id="p30_unit_off", console=ov.make_quiet_console())
    assert off["stage"] == qd.STAGE_P30 and off["ai"]["trading"]["open_fraction"] is None and off["ai"]["trading"]["resize_reduce_fraction"] is None
    off_snapshot = yaml.safe_load((tmp_path / "outputs" / "p30_unit_off" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert not {"open_fraction", "resize_reduce_fraction"} & set(off_snapshot["config"]["ai"]["trading"]) and off_snapshot["config"]["ai"]["trading"] == base["ai"]["trading"]
    off_counts = off["groups"]["g1"]["levels"][cp.BASE_TAG]["ai_leg"]["counts"]
    assert not {"resize_add", "resize_reduce"} & set(off_counts)  # 关闭时 counts 里没有阶段三十的两个计数键
    on_cfg = {**copy.deepcopy(base), "ai": {**copy.deepcopy(base["ai"]), "trading": {**base["ai"]["trading"], **{key: EXEC_BEST[key] for key in cp.EXEC_KEYS}}}}
    on = qd.run_phase12a_quad(on_cfg, smoke=True, run_id="p30_unit_exec", console=ov.make_quiet_console())
    assert on["ai"]["trading"]["open_fraction"] == EXEC_BEST["open_fraction"] and on["ai"]["trading"]["resize_reduce_fraction"] == EXEC_BEST["resize_reduce_fraction"]
    snapshot = yaml.safe_load((tmp_path / "outputs" / "p30_unit_exec" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["config"]["ai"]["trading"]["open_fraction"] == EXEC_BEST["open_fraction"] and snapshot["config"]["ai"]["trading"]["resize_reduce_fraction"] == EXEC_BEST["resize_reduce_fraction"]
    assert snapshot["config"]["ai"]["trading"] == on_cfg["ai"]["trading"] and snapshot["config"]["portfolio"] == base["portfolio"]
    assert on["groups"]["g1"]["levels"][cp.BASE_TAG]["metrics"]["total_return"] != off["groups"]["g1"]["levels"][cp.BASE_TAG]["metrics"]["total_return"]  # 两个键真的改变了 AI 腿的成交
    for unit in on["units"]:
        for level in on["groups"][unit]["levels"].values():
            assert level["account"]["max_attribution_error"] <= c24.IDENTITY_TOL and level["account"]["netting_identity_error"] <= qp.NETTING_TOL
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/


# ======================================================================================
# 五、落盘复现（只在全量档运行）
# ======================================================================================
def _skip_unless_landed(relative: str) -> Any:
    return pytest.mark.skipif(not (REPO_ROOT / relative).exists(), reason=f"本机没有入库的 {relative}")


@pytest.mark.historical
@_skip_unless_landed(f"{cp.OUT_DIR}/comparison.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_track4_plan_matches_the_three_triggers_and_every_landed_run_passes_the_registration_check(production_rule_sources: Any) -> None:
    state = cp.plan_state30(REPO_ROOT)
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert state["plan"] == landed["track4"]["plan"] and sorted(state["plan"]) == state["landed"] and state["stale"] == []  # 触发了的必须跑齐、未触发的不补跑
    assert all(state["status"][name] == "landed" for name in state["plan"]) and all(state["status"][name] == "not_triggered" for name in cp.Q4_ALL if name not in state["plan"])
    assert sorted(path.stem for path in JOINT_CONFIGS.glob("p30_*.yaml")) == sorted(state["plan"])
    specs = cp.joint_specs30(REPO_ROOT, state)
    assert set(specs) == set(state["landed"])
    seals: list[dict[str, Any]] = []
    for run_id in state["landed"]:
        summary = json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        block = cp.check_joint_run30(REPO_ROOT, run_id, specs[run_id], summary, seals)
        assert block["n_verified"] == 15 and block["identity"] <= c24.IDENTITY_TOL and block["spot_collateral_ratio"] == 0.0 and block["netting"] and block["window"] in ("recent", "five_year")
        assert block["budget"] == "1.00x" and block["regime"] == "defensive" and block["resize"] == 0.5
        assert block["barbell"] == {"cta_inverse_r_scale": True, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False}
        assert block["maker"] == (qp.MAKER_IDEAL if run_id in state["classic"] else qp.BAR_TOUCH) and block["grid"]["n_folds"] in (10, 21, 30, 63)
    assert len(seals) == len(state["landed"]) and {item["n_series"] for item in seals} <= {15}  # 零触发（本轮的实际结果）时没有联合运行的封存记录；有则每场 15 条
    baselines = cp.baseline_specs30(REPO_ROOT)
    assert set(baselines) == {cp.BASELINE_RECENT, cp.BASELINE_RECENT_MK, cp.BASELINE_5Y}
    for run_id, spec in baselines.items():
        summary = json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        assert cp.c29.check_joint_run29(REPO_ROOT, run_id, spec, summary, [])["barbell"] == {"cta_inverse_r_scale": True, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False}


@pytest.mark.historical
@_skip_unless_landed(f"{cp.OUT_DIR}/comparison.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p30_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p30_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
    assert_gfm_tables(built["markdown"])  # 每张表在 GFM 里都渲染成表：表头没有未转义的竖线、表前有空行
    for track in cp.AI30_TRACKS:
        assert_gfm_tables((REPO_ROOT / ce.P30_OUT_DIR[track] / "trigger.md").read_text(encoding="utf-8"))
    assert_gfm_tables((REPO_ROOT / ce.P30_OUT_DIR["0b"] / "diag_check.md").read_text(encoding="utf-8"))
    from scripts import compare_phase30 as entry

    lines = entry.summary_text(built["data"])
    assert len(lines) == 4 and lines[0].startswith("Stage 2A：Adapt_mode = ") and "K_EXEC30 过线 0 / 4" in lines[0]
    assert lines[3].startswith(f"容量审计对象 `{landed['decisions']['capacity']['run_id']}`")
    capacity = json.loads((REPO_ROOT / cp.OUT_DIR / "capacity_audit.json").read_text(encoding="utf-8"))
    assert capacity["run_id"] == landed["decisions"]["capacity"]["run_id"] and capacity["basis"] == landed["decisions"]["capacity"]["basis"]
    # 全部独立 AI 线主表都带 D03 要求的四个强制列（矩阵 physical_diagnostics.mandatory_report_columns）
    for column in ("UTC 00", "六时点中位", "最差时点", "RankIC（3 集成组中位）"):
        assert column in built["markdown"]
