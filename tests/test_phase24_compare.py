"""阶段二十四：联合层横向对比模块与入口的测试（docs/PHASE24_REGISTER.md 第 5 节、口径 K8 / K16 / K19 / K21 / K23）。

覆盖：
1. 模块登记：联合层的模块集合锁（``compare_p24.py`` 进 ``JOINT_MODULES``、导入只落在允许的根）、晋级门槛 / 必跑与条件联合运行 / Track 1A 的
   六个格 / K16 的三个阈值照录矩阵、三条线登记对照的权重；
2. 纯函数：K16 三式判定与胜出场、联合账户晋级门槛 (a) ~ (e)、触价模型的 Taker 档逐位相同、Track 0 耗时审计的引用闸；
3. 伪造入库树上的整份报告（叠在阶段二十三的合成树上：六场联合运行、Track 1A 六格 + Track 1B 叠加格、两场入库运行、
   Track 2 的分支柱审计 / 触发判定 / 两场叠加运行、耗时审计）：两个触发、联合对照的配对区间、晋级门槛与纯函数重算一致、
   封存核验、七格事实；
4. 拒绝路径（条件场未触发却落盘 / 缺必跑场 / 篡改指标 / 窗口 / 配置快照 / Taker 档不同 / 格状态 / SHA-256 / 触发判定 / 耗时审计）、
   入口、Gate 记录器的复用（K23）、落盘复现。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zlib
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import test_phase12a_quad_and_tcn as T12
import test_phase20_compare as T20C
import test_phase22_compare as T22
import test_phase23_compare as T23C
import yaml
from landed_paths import needs_rule_sources
from test_phase22_fix_gate1 import VALID as GATE1_RECORD
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

import scripts.compare_phase24 as entry
from scripts import compare_phase22 as entry22
from scripts import compare_phase23 as entry23
from scripts.compare_phase24 import LABELS, QUESTIONS
from scripts.compare_phase24 import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import batch2_features as b2f
from src.indep_ai import cells as ce
from src.indep_ai import compare_p22 as c22
from src.indep_ai import eval_common as ec
from src.indep_ai.compare_p9 import AI_DIR, DETAILS_DIR
from src.indep_ai.report import jsonable
from src.judge import metrics as mt
from src.joint import compare_p24 as cp
from src.joint import quad_p24 as q24
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd

GROUPS, TAG, FACTORS = T20C.GROUPS, T20C.TAG, T20C.FACTORS
N_DAYS, DATES = T20C.N_DAYS, T20C.DATES
FIXED, SMALL_BOOT = T20C.FIXED, dict(T20C.SMALL_BOOT)
MATRIX, MATRIX23 = cp.load_matrix(REPO_ROOT), cp.load_matrix23(REPO_ROOT)
TIER_DB03 = (0.002, 0.0004, 0.03)
# 合成的运行名 → (全期净夏普, 每组递增 = 极差的一半, 年化单边换手, 近 10 折净夏普)
SPEC24: dict[str, tuple[float, float, float, float]] = {cp.CS_RUN: (1.30, 0.10, 85.0, 1.40), cp.BLEND_RUN: (1.35, 0.08, 64.0, 1.50)}
CELL24: dict[str, tuple[float, float, float, float]] = {
    "p24_cap_28_a": (1.39, 0.04, 71.0, 1.69), "p24_cap_b2_a": (1.51, 0.22, 77.0, 2.18), "p24_cap_b2_d": (1.57, 0.17, 72.0, 2.25),
    "p24_cap_b2_reg_d": (1.61, 0.16, 67.0, 2.33), "p24_cap_b2_d_k1000_u5": (1.53, 0.17, 71.0, 2.23), "p24_cap_b2_d_k1000_u10": (1.53, 0.15, 71.0, 2.24),
}
OVERLAY24 = (1.44, 0.17, 57.0, 1.85)
# 六场联合运行：运行名 → 基准档跨组中位净夏普（触价场与轧差场共用同一条日收益：四个 Taker 档逐位相同，只有 Maker 档不同）
JOINT24: dict[str, float] = {
    "p24_q_base_a3": 1.75, "p24_q_bl28_06": 1.93, "p24_q_regd_06": 1.93, "p24_q_regd_10": 2.30, "p24_q_regd_10_net": 2.31, "p24_q_regd_10_net_mk": 2.31,
}
JOINT_FACTORS = {"0.0500%": 1.06, "0.0800%": 1.0, "0.1000%": 0.95, "0.1500%": 0.85, "maker": 1.10}
JOINT_FACTORS_BAR_TOUCH = {**JOINT_FACTORS, "maker": 1.06}  # 触价模型的回退 Taker 让 Maker 档略差；四个 Taker 档的因子不变
MAKER_COUNTS = (("cta", 580), ("carry", 30), ("oi", 282), ("ai", 2200), ("total", 3092))
JOINT_METRICS = ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")
EXPECTED_JOINT = cp.joint_expectations(MATRIX)


def _deep(item: Any) -> Any:
    return json.loads(json.dumps(item))


def _range(values: list[float]) -> dict[str, float]:
    return {"median": float(np.median(values)), "min": min(values), "max": max(values)}


# ======================================================================================
# 一、模块登记与纯函数
# ======================================================================================
def test_compare_p24_is_registered_in_the_joint_layer_and_stays_inside_its_boundaries() -> None:
    module = REPO_ROOT / "src" / "joint" / "compare_p24.py"
    script = REPO_ROOT / "scripts" / "compare_phase24.py"
    assert module.exists() and script.exists()
    assert "compare_p24.py" in T12.JOINT_MODULES and "quad_p24.py" in T12.JOINT_MODULES
    assert src_roots(imported_modules(module)) <= T12.JOINT_ALLOWED
    text = module.read_text(encoding="utf-8")
    assert "meta_ai" not in text
    assert cp.OUT_DIR == "reports/joint/phase24_joint_v2_and_cs_attn" and cp.REPORT == "comparison" and cp.STAGE.startswith("阶段二十四")
    assert cp.RESEARCH_DIR == ce.P24_OUT_DIR and cp.MATRIX_PATH == ce.P24_MATRIX_PATH and cp.OVERLAY_CELL == ce.P24_BLEND_CELL
    assert cp.JOINT_DAYS == 913 and cp.JOINT_CALENDAR == tuple(c22.DEV_CALENDAR[-913:]) and cp.JOINT_CALENDAR[0] == "2023-12-01" and cp.JOINT_CALENDAR[-1] == "2026-05-31"
    assert cp.POOL_UNTIL == "阶段二十四" and cp.NEFF_BASELINE == 2.78
    assert len(QUESTIONS) == len(LABELS) == 4 and QUESTIONS == ("track1a", "track1b", "track2", "track3")
    assert tuple(cp.p24_answers.__code__.co_varnames[:1]) == ("data",) and tuple(cp.p24_decisions.__code__.co_varnames[:1]) == ("data",)


def test_module_registers_the_joint_runs_the_cells_and_the_thresholds_verbatim() -> None:
    gates = MATRIX["promotion_gates_dev_only"]
    assert cp.PROMOTION == {key: float(value) for key, value in gates["criteria"].items() if key != "gate1_v4_clean_pass"}
    assert cp.BASE_JOINT == gates["baseline"] == "p24_q_base_a3"
    track3 = MATRIX["track3_joint_q_v2"]
    assert sorted(cp.CODE_OF_JOINT) == sorted(str(item["id"]) for item in track3["mandatory_runs"]) == sorted(run_id for run_id, item in EXPECTED_JOINT.items() if not item["conditional"])
    assert set(cp.CONDITIONAL_JOINT) == {str(item["id"]) for item in track3["conditional_runs"]} == {"p24_q_capb2_10_net", "p24_q_t3reg_regd_10_net"}
    base, net, mk = EXPECTED_JOINT["p24_q_base_a3"], EXPECTED_JOINT[cp.NETTING_RUN], EXPECTED_JOINT[cp.BAR_TOUCH_RUN]
    assert base["ai_sources"] == ["p13a_base"] and base["ai_rules"] == "a3_legacy" and base["netting"] is False and base["maker"] == "ideal" and base["conditional"] is False
    assert base["budget_name"] == "0.60x" and set(base["budget"]) == set(cp.AI_BUDGET_KEYS) == set(next(iter(track3["budget_presets"].values())))
    assert net["netting"] is True and net["maker"] == "ideal" and mk["netting"] is True and mk["maker"] != qp.MAKER_IDEAL and mk["maker"] == track3["mandatory_runs"][-1]["maker_fill_model"]
    assert mk["ai_rules"] == "p23_db03_d_r0def" and EXPECTED_JOINT["p24_q_capb2_10_net"]["conditional"] is True
    assert set(cp.AI_RULE_PRESETS) == {"a3_legacy", "p23_db03_a", "p23_db03_d_r0def"}
    assert cp.T1A_CONTINUOUS == tuple(str(item["id"]) for item in MATRIX["track1a_capital_blend"]["cells"][:4])
    assert set(cp.T1A_LABELS) == {cell.id for cell in ce.p24_all_cells(MATRIX)} and cp.T1A_LABELS["p24_cap_b2_d_k1000_u10"].endswith("1,000 U / 10 U")
    assert [cell.path for cell in ce.p24_all_cells(MATRIX)] == ["A", "A", "D", "D", "D", "D"] and [cell.mode for cell in ce.p24_all_cells(MATRIX)].count("defensive") == 1
    assert cp.k16_thresholds(MATRIX) == {"delta_sharpe_008_min": 0.03, "mdd_worsening_cap": 0.005, "delta_sharpe_015_min": 0.0}
    assert cp.RULE_TARGETS == {"p24_t3_reg_cta": ["cta"], "p24_t3_reg_dir": ["cta", "oi_rev"]} and cp.RULE_TRIGGER_RUN == "p24_q_t3reg_regd_10_net"
    assert cp.P24_RUNS == {"CS_ATTN": "p24_mlp_cs_attn", "BL_L_CS": "p24_blend_lgbm_csattn"} and cp.BLEND_SIDES == ("p23_lgbm_base_v2", "p24_mlp_cs_attn") and cp.CS_PARAMS == 31_781
    with pytest.raises(ValueError, match="登记变了"):
        cp.k16_thresholds({**MATRIX, "track2_rule_regime": {"trigger_for_track3": {"condition": "delta_sharpe_008 >= 0.03"}}})


def test_contrasts_are_the_registered_pairs_with_the_registered_weights() -> None:
    one_a, one_b, three = cp.track1a_contrasts(), cp.track1b_contrasts(), cp.track3_contrasts()
    cap28, cap_b2, cap_b2_d, cap_b2_reg = cp.T1A_CONTINUOUS
    assert len(one_a) == 11 and len(one_b) == 8 and len(three) == 9 and len(set(one_a) | set(one_b) | set(three)) == 28
    assert one_a["资金级 28d − 分数级 BL_28_R1"] == {cap28: 1.0, "BL_28_R1": -1.0} and one_a["资金级 B2 − Z-score BL_B2_R1"] == {cap_b2: 1.0, "BL_B2_R1": -1.0}
    assert one_a["资金级 B2 − 资金级 28d"] == {cap_b2: 1.0, cap28: -1.0} and one_a["D 路径 − A 路径（资金级 B2）"] == {cap_b2_d: 1.0, cap_b2: -1.0}
    assert one_a["R0_DEF − off（资金级 B2，D 路径）"] == {cap_b2_reg: 1.0, cap_b2_d: -1.0}
    assert {name for name in one_a if name.endswith(("− REGIME_A", "− REGIME_D"))} == {f"{cell} − {reference}" for cell in ce.P24_BEST_AMONG for reference in ("REGIME_A", "REGIME_D")}
    assert all(one_a[f"{cell} − {reference}"] == {cell: 1.0, reference: -1.0} for cell in ce.P24_BEST_AMONG for reference in ("REGIME_A", "REGIME_D"))
    assert one_b["CS_ATTN − M0_v2"] == {cp.CS_CODE: 1.0, "M0_v2": -1.0} and one_b["CS_ATTN − G3F3"] == {cp.CS_CODE: 1.0, cp.G3F3_CODE: -1.0}
    assert one_b["BL_L_CS − BL_28_R1"] == {cp.BLEND_CODE: 1.0, "BL_28_R1": -1.0} and one_b["CS_REG_D − REGIME_D"] == {cp.OVERLAY_CODE: 1.0, "REGIME_D": -1.0}
    assert one_b["CS_REG_D − BL_L_CS"] == {cp.OVERLAY_CODE: 1.0, cp.BLEND_CODE: -1.0} and one_b["CS_ATTN − L0_v2"] == {cp.CS_CODE: 1.0, "L0_v2": -1.0}
    base, bl28, regd06, regd10, net, mk = cp.BASE_JOINT, "p24_q_bl28_06", "p24_q_regd_06", "p24_q_regd_10", cp.NETTING_RUN, cp.BAR_TOUCH_RUN
    assert three[f"{regd10} − {base}"] == {regd10: 1.0, base: -1.0} and three[f"{net} − {regd10}"] == {net: 1.0, regd10: -1.0}
    assert three[cp.MAKER_ONLY] == {mk: 1.0, net: -1.0} and three[f"{mk} − {base}"] == {mk: 1.0, base: -1.0}
    assert three[f"{regd10} − {regd06}"] == {regd10: 1.0, regd06: -1.0} and three[f"{regd06} − {bl28}"] == {regd06: 1.0, bl28: -1.0}
    assert all(sum(weights.values()) == 0.0 and len(weights) == 2 for weights in (*one_a.values(), *one_b.values(), *three.values()))


def test_k16_judges_three_formulas_together_and_picks_the_larger_gain() -> None:
    thresholds = cp.k16_thresholds(MATRIX)
    reference = {"sharpe_008": 1.20, "sharpe_015": 1.10, "max_drawdown": -0.13, "total_return": 0.40}
    runs = {
        "p24_t3_reg_cta": {"sharpe_008": 1.24, "sharpe_015": 1.11, "max_drawdown": -0.132, "total_return": 0.42},  # 三式都过
        "p24_t3_reg_dir": {"sharpe_008": 1.26, "sharpe_015": 1.09, "max_drawdown": -0.131, "total_return": 0.43},  # 0.15% 档退步 → 不过
    }
    verdict = cp.k16_verdict(reference, runs, thresholds)
    assert verdict["thresholds"] == {"delta_sharpe_008_min": 0.03, "mdd_worsening_cap": 0.005, "delta_sharpe_015_min": 0.0}
    assert verdict["runs"]["p24_t3_reg_cta"]["conditions"] == {"delta_sharpe_008": True, "mdd_worsening": True, "delta_sharpe_015": True}
    assert verdict["runs"]["p24_t3_reg_dir"]["conditions"] == {"delta_sharpe_008": True, "mdd_worsening": True, "delta_sharpe_015": False}
    assert verdict["runs"]["p24_t3_reg_cta"]["mdd_worsening"] == pytest.approx(0.002) and verdict["runs"]["p24_t3_reg_cta"]["delta_sharpe_008"] == pytest.approx(0.04)
    assert verdict["runs"]["p24_t3_reg_cta"]["passed"] is True and verdict["runs"]["p24_t3_reg_dir"]["passed"] is False
    assert verdict["track2_best"] == "p24_t3_reg_cta" and verdict["triggered"] is True and verdict["trigger_run"] == cp.RULE_TRIGGER_RUN
    both = cp.k16_verdict(reference, {**runs, "p24_t3_reg_dir": {**runs["p24_t3_reg_dir"], "sharpe_015": 1.13}}, thresholds)
    assert both["triggered"] and both["track2_best"] == "p24_t3_reg_dir" and both["runs"]["p24_t3_reg_dir"]["delta_sharpe_015"] == pytest.approx(0.03)
    worse = cp.k16_verdict(reference, {"p24_t3_reg_cta": {**runs["p24_t3_reg_cta"], "max_drawdown": -0.14}}, thresholds)
    assert worse["triggered"] is False and worse["track2_best"] is None and worse["runs"]["p24_t3_reg_cta"]["mdd_worsening"] == pytest.approx(0.01)
    boundary = cp.k16_verdict(reference, {"p24_t3_reg_cta": {**runs["p24_t3_reg_cta"], "sharpe_008": 1.229}}, thresholds)
    assert boundary["runs"]["p24_t3_reg_cta"]["conditions"]["delta_sharpe_008"] is False  # 严格大于：+0.029 不过线
    none = cp.k16_verdict(reference, {}, thresholds)
    assert none["triggered"] is False and none["track2_best"] is None and none["runs"] == {}


def test_joint_promotion_judges_five_items_against_the_registered_baseline() -> None:
    def view(
        sharpe: float, drawdown: float, *, triggers: tuple[int, int, int] = (3, 3, 3), margins: tuple[float, float, float] = (0.38, 0.38, 0.38),
    ) -> dict[str, Any]:
        return {"sharpe": sharpe, "max_drawdown": drawdown, "groups": list(GROUPS), "group_triggers": dict(zip(GROUPS, triggers, strict=True)),
                "group_min_margin_ratio": dict(zip(GROUPS, margins, strict=True))}

    base, good, weak = cp.BASE_JOINT, "p24_q_regd_10", "p24_q_regd_06"
    by_tag: dict[str, dict[str, dict[str, Any]]] = {
        cp.BASE_TAG: {base: view(1.75, -0.127), good: view(2.30, -0.117), weak: view(1.77, -0.145)},
        cp.STRESS_TAG: {base: view(1.47, -0.13), good: view(2.04, -0.12), weak: view(1.47, -0.145)},
    }
    passed = cp.joint_promotion(by_tag, gate_1="passed", sealed=True)
    assert passed["baseline"] == base and passed["passed"] == [good] and passed["thresholds"] == cp.PROMOTION and passed["gate_1"] == "passed" and passed["sealed"] is True
    assert passed["baseline_facts"] == {"sharpe": 1.75, "max_drawdown": -0.127, "group_triggers": {"g1": 3, "g2": 3, "g3": 3},
                                        "group_min_margin_ratio": {"g1": 0.38, "g2": 0.38, "g3": 0.38}, "sharpe_015": 1.47}
    good_block = passed["candidates"][good]
    assert good_block["passed"] is True and good_block["failed"] == [] and good_block["n_passed"] == 5
    checks = good_block["checks"]
    assert checks["a"] == {"passed": True, "gain": pytest.approx(0.55), "abs": 2.30} and checks["b"]["passed"] is True and checks["b"]["worsening"] == pytest.approx(-0.01)
    assert checks["c"] == {"passed": True, "sharpe_015": 2.04} and checks["d"]["passed"] is True and checks["d"]["triggers_not_above"] is True and checks["d"]["margin_ok"] is True
    assert checks["e"] == {"passed": True, "gate_1": "passed", "sealed": True}
    weak_block = passed["candidates"][weak]
    assert weak_block["passed"] is False and weak_block["failed"] == ["a", "b"] and weak_block["n_passed"] == 3
    assert weak_block["checks"]["a"]["gain"] == pytest.approx(0.02) and weak_block["checks"]["b"]["worsening"] == pytest.approx(0.018)  # 提升 +0.02 不过；回撤恶化 1.8 个百分点不过
    assert list(passed["candidates"]) == [good, weak]  # 基线自己不是候选
    # (d)：某个集成组的触发次数高于基线的同一集成组，但各集成组最低保证金率仍 ≥ 35% → 靠保证金放行；保证金不够则 (d) 不过
    by_tag[cp.BASE_TAG][good].update(group_triggers={"g1": 4, "g2": 3, "g3": 3}, group_min_margin_ratio={"g1": 0.36, "g2": 0.36, "g3": 0.36})
    margin = cp.joint_promotion(by_tag, gate_1="passed", sealed=True)["candidates"][good]["checks"]["d"]
    assert margin["triggers_not_above"] is False and margin["margin_ok"] is True and margin["passed"] is True
    by_tag[cp.BASE_TAG][good]["group_min_margin_ratio"] = {"g1": 0.34, "g2": 0.36, "g3": 0.36}
    strict = cp.joint_promotion(by_tag, gate_1="passed", sealed=True)["candidates"][good]
    assert strict["checks"]["d"]["passed"] is False and strict["failed"] == ["d"] and strict["passed"] is False
    assert cp.joint_promotion(by_tag, gate_1="passed", sealed=True)["passed"] == []
    # (e)：Gate 1 未知、或封存核验没有通过 → (e) 不过，只差 (e) 的候选不进通过名单
    by_tag[cp.BASE_TAG][good]["group_min_margin_ratio"] = {"g1": 0.36, "g2": 0.36, "g3": 0.36}
    unknown = cp.joint_promotion(by_tag, gate_1="unknown", sealed=True)["candidates"][good]
    assert unknown["failed"] == ["e"] and unknown["n_passed"] == 4
    unsealed = cp.joint_promotion(by_tag, gate_1="passed", sealed=False)["candidates"][good]
    assert unsealed["failed"] == ["e"] and unsealed["checks"]["e"] == {"passed": False, "gate_1": "passed", "sealed": False}
    assert cp.joint_promotion(by_tag, gate_1="passed", sealed=True)["passed"] == [good]
    tighter = cp.joint_promotion(by_tag, thresholds={**cp.PROMOTION, "delta_sharpe_008_min": 0.60}, gate_1="passed", sealed=True)
    assert tighter["candidates"][good]["failed"] == ["a"] and tighter["passed"] == []
    with pytest.raises(KeyError):  # 缺基线在 0.15% 档的读数 → 报错，而不是静默放行
        cp.joint_promotion({cp.BASE_TAG: {good: view(2.30, -0.117)}}, gate_1="passed", sealed=True)


def _timing_document() -> dict[str, Any]:
    def side(per_chunk: float, fills: list[int]) -> dict[str, Any]:
        return {"median_seconds_per_chunk": per_chunk, "mean_seconds_per_chunk": per_chunk * 1.01, "max_seconds_per_chunk": per_chunk * 1.2,
                "total_seconds": [per_chunk * 10.0, per_chunk * 9.0], "n_fills": fills}

    return {
        "config": f"configs/indep_ai/{cp.CS_RUN}.yaml", "fold": 17, "n_folds": 21, "n_fit_rows": 60000, "n_chunks": 36, "chunk_days": 20,
        "window": ["2024-02-27T00:00:00+00:00", "2026-01-28T23:00:00+00:00"], "n_decision_samples": 13985, "order": ["off", "on", "on", "off"], "seed": 42,
        "score_sigma": 0.02, "fills_bit_identical": True, "fills_counts_equal": True, "watch_present": {"on": True, "off": False}, "watch_as_switched": True,
        "watch_on": side(0.0528, [3100, 2960]), "watch_off": side(0.0407, [3100, 2960]), "overhead_ratio": 1.298, "overhead_share": 0.229,
        "world_build_sec": 40.0, "elapsed_sec": 30.0,
    }


def test_taker_tiers_of_the_bar_touch_run_are_checked_bit_for_bit_and_the_timing_audit_is_gated() -> None:
    def block() -> dict[str, Any]:
        return {"daily": {"dates": ["d"], "returns": [0.01]}, "metrics": {"sharpe": 1.0}}

    ideal = {
        "groups": {group: {"levels": {tag: block() for tag in cp.TAKER_TAGS}} for group in GROUPS},
        "netting": {tag: {"netting_fee_rebate": {"median": 0.0007}} for tag in cp.TAKER_TAGS},
    }
    assert cp.taker_tiers_identical(ideal, ideal) == {"equal": True, "by_tier": {tag: True for tag in cp.TAKER_TAGS}}
    changed = _deep(ideal)
    changed["netting"][cp.STRESS_TAG]["netting_fee_rebate"]["median"] = 0.0009  # 轧差披露变了 → 该档不算相同
    verdict = cp.taker_tiers_identical(changed, ideal)
    assert verdict["equal"] is False and [tag for tag, same in verdict["by_tier"].items() if not same] == [cp.STRESS_TAG]
    changed = _deep(ideal)
    changed["groups"]["g2"]["levels"][cp.TAKER_TAGS[0]]["daily"]["returns"] = [0.02]
    changed["groups"]["g3"]["levels"][cp.TAKER_TAGS[0]]["metrics"]["sharpe"] = 1.5
    assert cp.taker_tiers_identical(changed, ideal)["by_tier"] == {"0.0500%": False, "0.0800%": True, "0.1000%": True, "0.1500%": True}
    assert cp.MAKER_TAG not in cp.TAKER_TAGS and len(cp.TAKER_TAGS) == 4 and cp.JOINT_TAGS == (cp.BASE_TAG, cp.STRESS_TAG, cp.MAKER_TAG)
    timing = _timing_document()
    summary = cp.timing_summary(timing)
    assert summary["fills_bit_identical"] is True and summary["watch_as_switched"] is True and summary["config"] == f"configs/indep_ai/{cp.CS_RUN}.yaml"
    assert summary["n_fills"] == 6060 and summary["overhead_ratio"] == pytest.approx(1.298) and summary["world_build_sec"] == pytest.approx(40.0)
    assert summary["fold"] == 18 and summary["window"] == ["2024-02-27", "2026-01-28"] and summary["watch_on"]["n_fills"] == [3100, 2960]
    for key, value in (("fills_bit_identical", False), ("watch_as_switched", False), ("fills_counts_equal", False), ("config", f"configs/indep_ai/{cp.BLEND_RUN}.yaml")):
        with pytest.raises(ValueError, match="逐位一致核验"):
            cp.timing_summary({**timing, key: value})


# ======================================================================================
# 二、合成入库树：六场联合运行（叠在阶段二十三的合成树上）
# ======================================================================================
def _spread_block(value: float, spread: float = 0.03) -> dict[str, Any]:
    return {"median": value, "min": value * (1.0 - spread), "max": value * (1.0 + spread)}


def _joint_series(key: str, target: float) -> dict[str, list[float]]:
    """联合账户三个集成组的合成日收益（纯开发窗 913 天）：第 i 组 ≈ target + 0.04 × (i − 1)。"""
    out: dict[str, list[float]] = {}
    for index, group in enumerate(GROUPS):
        rng = np.random.default_rng(7700 + zlib.crc32(key.encode()) % 1000 + index)
        out[group] = T20C._tuned(rng.normal(0.0, 0.01, cp.JOINT_DAYS), target + 0.04 * (index - 1)).tolist()
    return out


def _maker_leg(n: int) -> dict[str, Any]:
    maker = int(n * 0.98)
    ideal, fallback = n * 0.05 * 0.0003, (n - maker) * 0.05 * 0.0008
    return {
        "n_regular": n, "notional_regular": n * 0.05, "n_maker": maker, "notional_maker": maker * 0.05, "n_taker_fallback": n - maker,
        "notional_taker_fallback": (n - maker) * 0.05, "maker_fee_notional": maker * 0.05 * 0.0003, "fallback_fee_notional": fallback, "ideal_fee_notional": ideal,
        "adverse_slippage_notional": 0.006, "maker_fill_rate_by_count": 0.98, "maker_fill_rate_by_notional": 0.98, "adverse_slippage_bps": 0.36,
        "fee_paid_notional": maker * 0.05 * 0.0003 + fallback, "extra_fee_vs_ideal": 0.0018,
    }


def _joint_level(values: list[float], *, netting: bool, maker_legs: dict[str, Any] | None, triggers: int, margin: float) -> dict[str, Any]:
    """联合运行一个集成组在一个成本档的块：指标由这条日收益按锁定裁判层公式算出，四支柱损益按固定比例拆分。"""
    base = mt.performance_metrics(np.asarray(values, dtype=float), 365)
    metrics = {key: float(base[key]) for key in JOINT_METRICS}
    metrics["total_return"] = float(np.cumprod(1.0 + np.asarray(values, dtype=float))[-1] - 1.0)
    metrics["max_drawdown_hourly"] = metrics["max_drawdown"] * 1.05
    total = metrics["total_return"]
    legs = {"cta": 0.13 * total, "carry": 0.06 * total, "oi": 0.16 * total, "ai": 0.68 * total}
    account = {"min_margin_ratio": margin, "max_attribution_error": 4e-15, "max_perp_gross_leverage": 1.35, "hours_perp_gross_above_cap": 300 + triggers,
               "deleverage_n_triggers": triggers}
    if netting:
        account.update(netting_identity_error=9e-15, netting_n_symbol_hours=14)
    block: dict[str, Any] = {
        "cost_perp_one_way": 0.0008, "metrics": metrics, "n_trades": {"cta": 550, "carry": 15, "oi": 160, "ai": 2200},
        "pillars": {"total_pnl": total, "cta_pnl": legs["cta"], "carry_pnl": legs["carry"], "oi_pnl": legs["oi"], "ai_pnl": legs["ai"], "fees_total": 0.17, "funding_net_total": 0.02},
        "account": account, "daily": {"dates": list(cp.JOINT_CALENDAR), "returns": list(values)},
        "ai_leg": {"pnl": {"net": legs["ai"]}, "turnover": {"monthly_one_way_turnover": 3.0}, "attributed": {"sharpe": 1.9}, "max_mtm_leverage": 0.8, "identity_error": 3e-16},
    }
    if maker_legs is not None:
        block["maker_fill_model"] = maker_legs
    return block


def _joint_summary(run_id: str, expected: Mapping[str, Any]) -> dict[str, Any]:
    """一场联合运行的入库汇总（与 quad_p24 的汇总同构）：五档成本各有自己的日收益序列与由它算出的指标，跨组汇总 = 逐组的中位数。"""
    key = cp.NETTING_RUN if run_id == cp.BAR_TOUCH_RUN else run_id
    series = _joint_series(key, JOINT24[run_id])
    netting, modelled = expected["netting"], expected["maker"] != qp.MAKER_IDEAL
    preset = cp.AI_RULE_PRESETS[expected["ai_rules"]]
    groups: dict[str, Any] = {}
    factors = JOINT_FACTORS_BAR_TOUCH if modelled else JOINT_FACTORS
    for index, group in enumerate(GROUPS):
        levels: dict[str, Any] = {}
        for tag, factor in factors.items():
            own = np.asarray(series[group])
            values = series[group] if tag == cp.BASE_TAG else T20C._tuned(own, float(bt.sharpe_of(own)) * factor).tolist()
            legs = {leg: _maker_leg(n) for leg, n in MAKER_COUNTS} if modelled and tag == cp.MAKER_TAG else None
            levels[tag] = _joint_level(values, netting=netting, maker_legs=legs, triggers=3 + (index == 2), margin=0.37 - 0.005 * index)
        groups[group] = {"levels": levels}
    summary: dict[str, Any] = {
        "run_id": run_id, "run_name": run_id, "created_at": "2026-12-26T00:00:00+00:00", "smoke": False, "stage": qd.STAGE_P24, "elapsed_sec": 1.0,
        "data": {"smoke": False, "end": cp.DEV_END_ISO},
        "window": {"panel_start": "2022-11-01T00:00:00+00:00", "panel_end": cp.DEV_END_ISO, "oos_start": cp.JOINT_OOS[0], "oos_end": cp.DEV_END_ISO, "n_days": cp.JOINT_DAYS},
        "cost": {"fee_perp_one_way": 0.0008, "fee_spot_one_way": 0.001, "stress_levels": [0.0005, 0.0008, 0.001, 0.0015]},
        "units": list(GROUPS), "median_unit": "g2",
        "ai": {
            "enabled": True, "group_preds_mode": q24.GROUP_MODE, "budget": dict(expected["budget"]),
            "trading": {"entry_thresh": TIER_DB03[0], "exit_thresh": TIER_DB03[1], "rebalance_deadband": TIER_DB03[2], "signal_mode": "cs_demean", "weight_state_mode": "mtm",
                        "decision_hours": 24, "execution_watch": False, "regime_scale_mode": preset["regime"], "resize_fraction": preset["resize"],
                        **{key: preset["switches"] for key in c22.P0_SWITCHES}, **expected["budget"]},
            "reused_predictions_from": {"mode": q24.GROUP_MODE, "run_id": expected["ai_sources"][0], "sha256_pinned": True, "n_folds": 10, "fold_offset": 11},
        },
        "groups": groups,
        "aggregate": {"levels": {tag: {key: _range([groups[g]["levels"][tag]["metrics"][key] for g in GROUPS]) for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown")}
                                 for tag in cp.LEVEL_TAGS}},
    }
    if netting:
        summary["netting"] = {
            tag: {"netting_fee_rebate": _spread_block(0.0007), "netting_notional_saved": _spread_block(0.85), "netting_share_of_fees": _spread_block(0.0038),
                  "netting_n_hours_with_netting": _spread_block(13.0), "netting_identity_error": _spread_block(1e-14, 0.0)} for tag in cp.LEVEL_TAGS
        }
    if modelled:
        summary["maker_fill_model"] = {"model": expected["maker"], "units": {group: {leg: _maker_leg(n) for leg, n in MAKER_COUNTS} for group in GROUPS}}
    return summary


def _joint_snapshot(expected: Mapping[str, Any]) -> str:
    resolved = {"margin_guard": dict(cp.MARGIN_GUARD), "internal_netting": expected["netting"], "maker_fill_model": expected["maker"]}
    return yaml.safe_dump({"note": "fixture", "config": {"run": {"name": "fixture"}}, "resolved": resolved}, sort_keys=False)


def _blend_block(index: int, capital: float) -> dict[str, Any]:
    """一组的资金级融合引擎统计（与 cells.p24_run_cell 的 netting 块同构）：下标 0 / 1 / 2 = g1 / g2 / g3。"""
    return {
        "n_legs": 2, "budget_share": 0.5, "view_multiplier": 2,
        "leg_pnl": [{"leg": leg, "price_pnl": capital * (0.86 + 0.36 * leg + 0.01 * index), "funding": capital * 0.008, "fees": capital * 0.12,
                     "unrealized_end": -capital * 0.001, "open_end": 3 + leg} for leg in (0, 1)],
        "n_budget_decisions": [N_DAYS, N_DAYS], "n_budget_orders": [6000 + 100 * index, 7000], "n_budget_fills": [6400 + 100 * index, 6800],
        "n_budget_netted_fills": 2200 + 10 * index, "n_budget_internal_offset": 270 + index, "internal_offset_notional": capital * 11.0,
        "n_budget_account_reduces": 2600 + 10 * index, "account_reduce_notional": capital * 18.0, "max_sub_symbol_weight": 0.17,
    }


def _regime_block(mode: str, lag: int) -> dict[str, Any]:
    return {"mode": mode, "code": bt.REGIME_CODE[mode], "defillama_lag": int(lag), "rule": bt.REGIME_RULE, "n_hours": 46032, "mean": 0.93, "min": 0.5, "max": 1.0,
            "p10": 0.78, "p50": 1.0, "p90": 1.0, "share_at_low": 0.0, "share_at_high": 0.5, "share_neutral": 0.001}


SWITCHES = {"signal_mode": "cs_demean", "weight_state_mode": "mtm", "deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True}


def _cell24_summary(root: Path, cell: Any) -> dict[str, Any]:
    """Track 1A 一个资金级融合格的入库汇总（与 cells.p24_run_cell 的结构相同）。"""
    rules = jsonable(ce._rules_dict(ce.p24_rules(root, MATRIX, cell)))
    capital, single = float(rules["initial_equity"]), cell.constrained
    target, step, turnover, recent = CELL24[cell.id]
    series = T22._series22(5900 + zlib.crc32(cell.id.encode()) % 100000, target, step, recent, GROUPS)
    tags = [TAG] if single else list(FACTORS)
    levels = {group: {tag: T23C._level23(series[group], FACTORS[tag], turnover, capital) for tag in tags} for group in GROUPS}
    for group in GROUPS:
        levels[group][TAG].update(daily_dates=DATES, daily_returns=series[group])
    legs = (("a", cell.leg_a), ("b", cell.leg_b))
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(series[group]))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)} for group in GROUPS}
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": ce.P24_STAGE, "track": "1a", "kind": "capital_blend", "path": cell.path, "legs": dict(legs),
        "mode": cell.mode, "defillama_lag": int(cell.defillama_lag), "constrained": single,
        "identity": {"tol": 1e-12, "max_error": 5e-16, "max_sub_identity_error": 3e-14, "complete": True, "passed": True},
        "capital": capital, "min_notional": rules["min_notional"], "min_notional_strict": rules["min_notional_strict"], "qty_step": rules["qty_step"],
        "margin_rate": rules["margin_rate"], "reduce_exempt": rules["reduce_exempt"],
        "predictions": {leg: f"{DETAILS_DIR}/{run}" for leg, run in legs}, "prediction_sha256": {leg: T23C._sha(root, run) for leg, run in legs},
        "rules_source": ce._p24_leg_config(cell.leg_a), "rules_source_b": ce._p24_leg_config(cell.leg_b), "engine_rule": "fixture",
        "tier": {"entry": rules["entry_thresh"], "exit": rules["exit_thresh"], "deadband": rules["rebalance_deadband"]},
        "switches": dict(SWITCHES), "cost": {"base_tag": TAG, "fee_one_way": 0.0008, "levels": tags}, "window": dict(T22.WINDOW), "n_rows": 689172, "rules": rules,
        "groups": {group: {"levels": levels[group], "phases": {} if single else phases[group]} for group in GROUPS},
        "execution": {group: {**T22._execution(index, capital), "exposure_watch": dict(T23C.WATCH)} for index, group in enumerate(GROUPS)} if single else {},
        "netting": {group: _blend_block(index, capital) for index, group in enumerate(GROUPS)},
        "path_switch": {"phase_budget": None, "resize_fraction": rules["resize_fraction"]}, "elapsed_sec": 1.0,
    }
    if not single:
        summary["execution_watch"] = {group: dict(T23C.WATCH) for group in GROUPS}
    if cell.mode != b2f.REGIME_OFF:
        summary["regime"] = _regime_block(cell.mode, cell.defillama_lag)
    return summary


def _overlay_summary(root: Path, cell: Any) -> dict[str, Any]:
    """Track 1B 叠加格的入库汇总（阶段二十三的叠加格结构，只换阶段 / 轨 / 类别与预测集）。"""
    rules = jsonable(ce._rules_dict(ce.p23_rules(root, MATRIX23, cell)))
    target, step, turnover, recent = OVERLAY24
    series = T22._series22(6100 + zlib.crc32(cell.id.encode()) % 100000, target, step, recent, GROUPS)
    levels = {group: {tag: T23C._level23(series[group], FACTORS[tag], turnover, 1.0) for tag in FACTORS} for group in GROUPS}
    for group in GROUPS:
        levels[group][TAG].update(daily_dates=DATES, daily_returns=series[group])
    source, _ = ce.p23_prediction_source(root, MATRIX23, cell)
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(series[group]))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)} for group in GROUPS}
    return {
        "cell": cell.id, "stage": ce.P24_STAGE, "track": "1b", "kind": "blend_overlay", "path": cell.path, "anchor": None, "mode": cell.mode,
        "defillama_lag": int(cell.defillama_lag), "prediction_run": cell.prediction_run, "constrained": False, "identity": False, "capital": 1.0,
        "min_notional": rules["min_notional"], "min_notional_strict": rules["min_notional_strict"], "qty_step": rules["qty_step"], "margin_rate": rules["margin_rate"],
        "reduce_exempt": rules["reduce_exempt"], "predictions": source.relative_to(root).as_posix(), "reused_predictions_from": source.relative_to(root).as_posix(),
        "rules_source": ce.p23_rules_config(cell),
        "tier": {"entry": rules["entry_thresh"], "exit": rules["exit_thresh"], "deadband": rules["rebalance_deadband"]},
        "switches": dict(SWITCHES), "cost": {"base_tag": TAG, "fee_one_way": 0.0008, "levels": list(FACTORS)}, "window": dict(T22.WINDOW), "n_rows": 689172,
        "prediction_sha256": T23C._sha(root, source.name), "rules": rules,
        "groups": {group: {"levels": levels[group], "phases": phases[group]} for group in GROUPS}, "execution": {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules["resize_fraction"]}, "regime": _regime_block(cell.mode, cell.defillama_lag),
        "execution_watch": {group: dict(T23C.WATCH) for group in GROUPS}, "elapsed_sec": 1.0,
    }


def _write_run24(root: Path, code: str) -> dict[str, Any]:
    run_id, blend = cp.P24_RUNS[code], code == cp.BLEND_CODE
    spec = SPEC24[run_id]
    made = T22._made22(spec, 6300 + int(spec[0] * 1000) + int(spec[1] * 10000))
    summary = T20C._summary(run_id, made, code="G3F3", trained=True, execution=True)
    summary["model"] = {"kind": "lgbm" if blend else "mlp_cs_attn", "label": "fixture", "n_params": None if blend else cp.CS_PARAMS, "n_features": 28, "params": {}}
    if not blend:
        summary["workers"] = 3
    if blend:  # 融合场的逐折登记来自两侧：LightGBM 一侧的逐折登记没有成本感知块
        for group in summary["runs"].values():
            for folds in group["training"]["members"].values():
                for fold in folds:
                    fold.pop("cost_aware", None)
        summary["blend"] = {
            "mode": "fixture", "rule": "fixture", "weight_a": 0.5, "min_members": 4, "std_floor": 1e-8,
            "sources": [{"side": side, "run_id": source, "dir": f"{DETAILS_DIR}/{source}", "prediction_sha256": T23C._sha(root, source)} for side, source in zip(("A", "B"), cp.BLEND_SIDES, strict=True)],
            "groups": {group: {"n_skipped_few_members": 0, "n_skipped_flat": index} for index, group in enumerate(GROUPS)},
        }
    folder = root / AI_DIR / run_id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(T23C._run_snapshot(run_id), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return summary


def _rule_summary(run_id: str, reference: dict[str, Any], targets: list[str]) -> dict[str, Any]:
    """Track 2 一场叠加运行的入库汇总（只有汇总指标，没有入库的日收益序列）：0.08% 档净夏普比参照低 0.03、0.15% 档低 0.05。"""
    drawdown = reference["max_drawdown"] + 0.0003
    return {
        "run_id": run_id, "run_name": run_id, "smoke": False, "data": {"smoke": False, "end": cp.DEV_END_ISO},
        "window": {"panel_start": "2022-11-01T00:00:00+00:00", "panel_end": cp.DEV_END_ISO, "oos_start": cp.JOINT_OOS[0], "oos_end": cp.DEV_END_ISO, "n_days": cp.JOINT_DAYS},
        "metrics": {"sharpe": reference["sharpe_008"] - 0.03, "ann_return": 0.18, "total_return": reference["total_return"] - 0.03, "max_drawdown": drawdown},
        "stress": [{"cost_one_way": cost, "tag": "stress", "sharpe": reference["sharpe_015"] - 0.05 if cost == cp.STRESS_LEVEL else reference["sharpe_008"] - 0.08, "max_drawdown": drawdown}
                   for cost in (0.0005, 0.0008, 0.001, cp.STRESS_LEVEL)],
        "pillars": {"total_pnl": 0.5, "cta_pnl": 0.2, "carry_pnl": 0.08, "oi_pnl": 0.22, "attribution_error": 1e-15},
        "regime_overlay": {"mode": "defensive", "code": bt.REGIME_CODE["defensive"], "targets": targets, "window": {"n_hours": 5478, "mean": 0.94, "min": 0.51, "max": 1.0},
                           "n_scaled_entries": {"cta": 575 if "cta" in targets else None, "oi_rev": 300 if "oi_rev" in targets else None}},
    }


def _pillar_audit() -> dict[str, Any]:
    def bucket(n: int, sharpe: float) -> dict[str, Any]:
        return {"n_days": n, "sharpe": sharpe, "mean_bps": sharpe * 0.5, "total_return": sharpe * 0.1}

    def pillar(low: float) -> dict[str, Any]:
        return {"low": bucket(130, low), "mid": bucket(580, 1.4), "high": bucket(203, 0.3), "na": bucket(0, 0.0)}

    factors: list[dict[str, Any]] = [
        {"kind": "indicator", "name": name, "sign": sign, "label": f"{name}（{'+' if sign > 0 else '−'}）", "buckets": {key: pillar(3.8 if sign > 0 else 0.6) for key, _ in cp.PILLARS}}
        for name, sign in (("stable_mcap_chg_30d", 1.0), ("btc_dvol_chg_24h", -1.0), ("btc_iv_rv_spread", -1.0), ("cb_btc_vol_share_24h", -1.0))
    ]
    factors.append({"kind": "composite", "name": "r0_def_score", "sign": 1.0, "label": "R0_DEF 合成得分 R_t", "buckets": {key: pillar(4.2) for key, _ in cp.PILLARS}})
    return {
        "formula_version": "fixture", "window": {"start": cp.JOINT_CALENDAR[0], "end": cp.JOINT_CALENDAR[-1], "n_days": cp.JOINT_DAYS}, "n_decision_days": cp.JOINT_DAYS,
        "n_neutral_days": 0, "bucket_rule": "fixture", "read_only_note": "fixture",
        "meta": {"ledger_rows": 21912, "initial_equity": 1.0, "market_rows": 56232, "market_sha256": "0" * 64, "reference": cp.RULE_REF}, "factors": factors,
    }


def _track2_trigger(reference: dict[str, Any], runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verdict = cp.k16_verdict(reference, runs, cp.k16_thresholds(MATRIX))
    keys = ("sharpe_008", "delta_sharpe_008", "sharpe_015", "delta_sharpe_015", "max_drawdown", "mdd_worsening", "total_return")
    names = ("delta_sharpe_008_gt_0.03", "mdd_worsening_le_0.005", "delta_sharpe_015_gt_0")
    return {
        "reference": cp.RULE_REF, "caliber": "fixture", "tiers": {"base": TAG, "stress": "0.1500%"},
        "reference_metrics": {key: reference[key] for key in ("sharpe_008", "sharpe_015", "max_drawdown", "total_return")},
        "runs": {run_id: {**{key: block[key] for key in keys}, "max_drawdown_change": block["max_drawdown"] - reference["max_drawdown"],
                          "conditions": dict(zip(names, block["conditions"].values(), strict=True)), "passed": block["passed"]} for run_id, block in verdict["runs"].items()},
        "track2_best": verdict["track2_best"],
    }


def _normalise(paths: list[Path]) -> None:
    """给本阶段新写的合成汇总补齐逐组逐档的日收益序列，各档登记指标由该档的序列重算（与 ``T22._normalise_daily`` 同构，只碰这些文件：
    阶段二十三的格已按摘要封存，整树再走一遍会改写它们的字节）。"""
    assert DATES == list(c22.DEV_CALENDAR), "合成日历必须就是登记的开发验证窗"

    def walk(node: Any) -> bool:
        touched = False
        if isinstance(node, dict):
            levels = node.get("levels")
            if isinstance(levels, dict) and isinstance(levels.get(TAG), dict) and (returns := levels[TAG].get("daily_returns") or node.get("daily_returns")) is not None:
                node["daily_dates"], node["daily_returns"] = DATES, returns
                for tag, block in levels.items():
                    own = returns if tag == TAG or "metrics" not in block else T20C._tuned(np.asarray(returns), float(block["metrics"]["sharpe"])).tolist()
                    block["daily_dates"], block["daily_returns"] = DATES, own
                    if "metrics" in block:
                        block["metrics"]["total_return"] = T22._compounded(own)
                        T22._resync(block, own)
                touched = True
            touched = any([walk(value) for value in node.values()]) or touched
        elif isinstance(node, list):
            touched = any([walk(value) for value in node])
        return touched

    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        assert walk(document), path
        path.write_text(json.dumps(document), encoding="utf-8")


def _fixture_tree24(root: Path) -> None:
    T23C._fixture_tree23(root)  # 阶段二十 ~ 二十三：参照、P0 重放、融合、Regime 叠加格、纯开发窗的 T3 参照
    shutil.copy(REPO_ROOT / cp.MATRIX_PATH, root / cp.MATRIX_PATH)
    for code in cp.P24_RUNS:
        run_id = cp.P24_RUNS[code]
        shutil.copy(REPO_ROOT / "configs/indep_ai" / f"{run_id}.yaml", root / "configs/indep_ai" / f"{run_id}.yaml")
        T23C._write_predictions(root, run_id)
        _write_run24(root, code)
    cells = cp.p24_cells(MATRIX)
    assert len(cells) == 7
    for cell in cells:
        summary = _cell24_summary(root, cell) if getattr(cell, "leg_a", None) is not None else _overlay_summary(root, cell)
        folder = root / ce.P24_RUNS_DIR / cell.id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "summary.md").write_text("# fixture\n", encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"cell": {"cell": cell.id}, "note": "fixture", "config": {"run": {"name": cell.id}}}, sort_keys=False), encoding="utf-8")
    reference = ec._read_summary(root / cp.PORTFOLIO_DIR / cp.RULE_REF / "summary.json")
    metrics = cp.rule_metrics(reference)
    runs: dict[str, dict[str, Any]] = {}
    for run_id, targets in cp.RULE_TARGETS.items():
        block = _rule_summary(run_id, metrics, targets)
        folder = root / cp.PORTFOLIO_DIR / run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(block), encoding="utf-8")
        (folder / "summary.md").write_text("# fixture\n", encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"note": "fixture", "config": {"run": {"name": run_id}}}, sort_keys=False), encoding="utf-8")
        runs[run_id] = cp.rule_metrics(block)
    audit = root / cp.RULE_AUDIT_DIR
    audit.mkdir(parents=True)
    (audit / cp.PILLAR_AUDIT_JSON).write_text(json.dumps(_pillar_audit()), encoding="utf-8")
    (audit / cp.RULE_TRIGGER_JSON).write_text(json.dumps(_track2_trigger(metrics, runs)), encoding="utf-8")
    for run_id in sorted(cp.CODE_OF_JOINT):
        folder = root / cp.JOINT_DIR / run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(_joint_summary(run_id, EXPECTED_JOINT[run_id])), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(_joint_snapshot(EXPECTED_JOINT[run_id]), encoding="utf-8")
    (root / cp.RESEARCH_DIR).mkdir(parents=True, exist_ok=True)
    (root / cp.RESEARCH_DIR / cp.TIMING_JSON).write_text(json.dumps(_timing_document()), encoding="utf-8")
    _normalise([root / AI_DIR / run_id / "summary.json" for run_id in cp.P24_RUNS.values()] + [root / ce.P24_RUNS_DIR / cell.id / "summary.json" for cell in cells])
    for cell in cells:
        ce._seal_cell(root / ce.P24_RUNS_DIR / cell.id)
    (root / cp.RESEARCH_DIR / cp.TRIGGER1A_JSON).write_text(json.dumps(ce.p24_track1a_trigger(root, MATRIX)), encoding="utf-8")


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    kwargs.setdefault("gate_1", "passed")  # 与入库报告同一档的 Gate 1 结论；要「未知 / 未通过」的用例自己显式传
    kwargs.setdefault("gate_1_note", "fixture 通过")
    return cp.build_p24_report(root, **kwargs)


def _fingerprint(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def landed_p24(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, Any]]]:
    root = tmp_path_factory.mktemp("p24_tree")
    _fixture_tree24(root)
    before = _fingerprint(root)
    yield root, _rebuild(root)
    assert _fingerprint(root) == before, "基准树被某个用例原地改写了：改写必须走 T22._replace_file（硬链接的覆盖层）"


# ======================================================================================
# 三、伪造入库树上的整份报告
# ======================================================================================
@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p24: tuple[Path, dict[str, Any]]) -> None:
    root, built = landed_p24
    data, markdown = built["data"], built["markdown"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["window"] == {"ai": cp.AI_WINDOW, "joint": {"start": "2023-12-01", "end": "2026-05-31", "n_days": 913}}
    seal = data["seal_check"]
    assert seal["checked_inputs"] == seal["expected_inputs"] == 25 == len(seal["inputs"]) and seal["max_end"] == "2026-05-31" and seal["n_series"] == 339
    assert data["checks"]["identity_max"] < 1e-9 and data["checks"]["netting_identity_max"] <= 1e-13
    assert data["checks"]["n_verified_series"] == 339  # 联合 6 × 15 + 格 4 × 15 + 2 × 3 + 15 + 运行 2 × 15 + 参照 5 × 15 + 叠加 2 × 15 + G3F3 / 正式参照 2 × 15 + P0 重放 3
    assert data["checks"]["taker_tiers_identical"] == {"equal": True, "by_tier": {tag: True for tag in cp.TAKER_TAGS}}
    assert set(data["checks"]["joint"]) == set(cp.CODE_OF_JOINT) and data["checks"]["joint"][cp.BASE_JOINT]["ai_rules"] == "a3_legacy"
    assert data["correlation"]["complete"] is T23C.NAV.exists() and data["correlation"]["rule"]["run_id"] == cp.RULE_REF
    # Track 0：耗时审计的要点
    timing = data["track0"]
    assert timing["config"] == f"configs/indep_ai/{cp.CS_RUN}.yaml" and timing["n_chunks"] == 36 and timing["n_fills"] == 6060
    assert timing["overhead_ratio"] == pytest.approx(1.298) and timing["window"] == ["2024-02-27", "2026-01-28"] and timing["fills_bit_identical"] is True
    # Track 1A：六格的总览数回到登记的合成读数；K8 不触发（净夏普与极差两式不过、1,000 U 回撤一式过）
    track, kpi = data["track1a"], data["kpi"]
    assert track["cells"] == [cell.id for cell in ce.p24_all_cells(MATRIX)] and track["continuous"] == list(cp.T1A_CONTINUOUS) and track["k1000"] == list(ce.P24_K1000_CELLS)
    assert track["labels"] == cp.T1A_LABELS
    for cell_id, (target, step, turnover, recent) in CELL24.items():
        view = kpi[cell_id] if not cell_id.endswith(("u5", "u10")) else c22.cell_view(ec._read_summary(root / ce.P24_RUNS_DIR / cell_id / "summary.json"))
        assert view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
    trigger = track["trigger"]
    hit = re.fullmatch(ce.P24_TRIGGER_PATTERN, str(MATRIX["track1a_capital_blend"]["trigger_for_track3"]["condition"]))
    assert hit is not None and trigger["condition"] == MATRIX["track1a_capital_blend"]["trigger_for_track3"]["condition"]
    assert trigger["thresholds"] == {"median_sharpe_008": float(hit.group(1)), "seed_range": float(hit.group(2)), "max_k1000_drop": float(hit.group(3))}
    assert trigger["passed"] is False and trigger["track1a_best"] == "p24_cap_b2_reg_d" and trigger["trigger_run"] == "p24_q_capb2_10_net"
    assert trigger["checks"] == {"median_sharpe_008": False, "seed_range": False, "max_k1000_drop": True}
    assert trigger["median_sharpe_008"]["p24_cap_b2_reg_d"] == pytest.approx(1.61, abs=1e-6) and trigger["seed_range"] == pytest.approx(0.32, abs=1e-6)
    assert trigger["k1000_drop"] == {name: pytest.approx(0.04, abs=1e-6) for name in ce.P24_K1000_CELLS} and trigger["max_k1000_drop"] == pytest.approx(0.04, abs=1e-6)
    engine = track["engine"]
    assert set(engine) == set(cp.T1A_CONTINUOUS) and engine["p24_cap_b2_a"] == {
        "n_netted_fills": 2210.0, "n_internal_offset": 271.0, "internal_offset_notional": pytest.approx(11.0), "n_account_reduces": 2610.0,
        "account_reduce_notional": pytest.approx(18.0), "n_fills": 13300.0, "max_sub_symbol_weight": 0.17, "leg_net": {"0": pytest.approx(0.757), "1": pytest.approx(1.117)},
    }
    scaled = cp.capital_blend_facts(ec._read_summary(root / ce.P24_RUNS_DIR / "p24_cap_b2_d_k1000_u5" / "summary.json"))  # 受限格的账本单位是资金档
    assert scaled["n_fills"] == 13300.0 and scaled["account_reduce_notional"] == pytest.approx(18000.0) and scaled["leg_net"] == {"0": pytest.approx(757.0), "1": pytest.approx(1117.0)}
    constrained = track["constrained"]["p24_cap_b2_d_k1000_u5"]
    assert constrained["sharpe"] == pytest.approx(1.53, abs=1e-6) and constrained["spread"] == pytest.approx(0.34, abs=1e-6) and constrained["drawdown"] == pytest.approx(0.04, abs=1e-6)
    assert constrained["reject_share"] == pytest.approx(0.0005) and constrained["reject_count"] == 40 + 44 + 48
    assert constrained["orders"] == sum(4000 + 100 * k for k in range(3)) and constrained["fills"] == 3960 + 4050 + 4140
    assert constrained["watch_complete"] is True and constrained["watch_hours"] == 36 and constrained["watch_longest"] == 4 and constrained["watch_max_excess"] == pytest.approx(0.0125)
    assert constrained["residual_hours"] == 799.0 and set(track["constrained"]) == set(ce.P24_K1000_CELLS)
    # Track 1B：两场入库运行与叠加格的总览数
    for code, (target, step, turnover, recent) in ((cp.CS_CODE, SPEC24[cp.CS_RUN]), (cp.BLEND_CODE, SPEC24[cp.BLEND_RUN]), (cp.OVERLAY_CODE, OVERLAY24)):
        assert kpi[code]["sharpe"] == pytest.approx(target, abs=1e-6) and kpi[code]["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert kpi[code]["turnover"] == pytest.approx(turnover, rel=1e-12) and kpi[code]["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
    one_b = data["track1b"]
    assert one_b["runs"] == cp.P24_RUNS and one_b["overlay_cell"] == cp.OVERLAY_CELL and one_b["blend_sides"] == list(cp.BLEND_SIDES) and one_b["labels"] == cp.CODE_LABELS
    assert one_b["blend_skipped_timestamps"] == {"g1": 0, "g2": 1, "g3": 2}
    assert set(one_b["training"]) == {cp.CS_CODE, cp.BLEND_CODE, "M0_v2", cp.G3F3_CODE} and one_b["training"][cp.CS_CODE]["n_fits"] == 189
    assert one_b["training"][cp.BLEND_CODE]["n_fits"] == 189 and one_b["training"][cp.BLEND_CODE]["grad"] is None and one_b["training"][cp.BLEND_CODE]["cost_aware_locked"] is None
    assert one_b["training"][cp.CS_CODE]["grad"]["n_folds"] == 189 and one_b["training"][cp.CS_CODE]["n_params"] == cp.CS_PARAMS
    assert list(one_b["correlation"]) == ["L0_v2 × M0_v2", f"L0_v2 × {cp.CS_CODE}", f"M0_v2 × {cp.CS_CODE}"]
    assert all(block["n_days"] == N_DAYS for block in one_b["correlation"].values())
    # 配对 Bootstrap：点估计 = 两场跨组中位数之差
    boot_1a, boot_1b, boot_3 = track["bootstrap"], one_b["bootstrap"], data["track3"]["bootstrap"]
    assert list(boot_1a) == list(cp.track1a_contrasts()) and list(boot_1b) == list(cp.track1b_contrasts()) and list(boot_3) == list(cp.track3_contrasts())
    best = trigger["track1a_best"]
    assert boot_1a[f"{best} − REGIME_D"]["full"]["sharpe"]["point"] == pytest.approx(kpi[best]["sharpe"] - kpi["REGIME_D"]["sharpe"], abs=1e-6)
    assert boot_1a["资金级 B2 − 资金级 28d"]["full"]["sharpe"]["point"] == pytest.approx(0.12, abs=1e-6)
    assert boot_1a["资金级 28d − 分数级 BL_28_R1"]["full"]["sharpe"]["point"] == pytest.approx(1.39 - 1.45, abs=1e-6)
    assert boot_1b["CS_ATTN − M0_v2"]["full"]["sharpe"]["point"] == pytest.approx(1.30 - 1.20, abs=1e-6) and boot_1b["BL_L_CS − BL_28_R1"]["full"]["sharpe"]["point"] == pytest.approx(1.35 - 1.45, abs=1e-6)
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS and item["recent"]["sharpe"]["n_days"] == T20C.RECENT_DAYS
               and set(item["stable"]) == {"label", "code", "stable", "regression"} for item in (*boot_1a.values(), *boot_1b.values()))
    base, regd10, net, mk = cp.BASE_JOINT, "p24_q_regd_10", cp.NETTING_RUN, cp.BAR_TOUCH_RUN
    assert all(set(item) == {"weights", cp.BASE_TAG, cp.STRESS_TAG, cp.MAKER_TAG} for name, item in boot_3.items() if name != cp.MAKER_ONLY)
    assert set(boot_3[cp.MAKER_ONLY]) == {"weights", cp.MAKER_TAG} and boot_3[cp.MAKER_ONLY]["weights"] == {mk: 1.0, net: -1.0}
    assert boot_3[f"{regd10} − {base}"][cp.BASE_TAG]["sharpe"]["point"] == pytest.approx(2.30 - 1.75, abs=1e-6)
    assert boot_3[f"{net} − {regd10}"][cp.BASE_TAG]["sharpe"]["point"] == pytest.approx(0.01, abs=1e-6)
    assert boot_3[cp.MAKER_ONLY][cp.MAKER_TAG]["sharpe"]["point"] == pytest.approx(2.31 * (1.06 - 1.10), abs=1e-6)
    assert all(item[tag]["sharpe"]["n_boot"] == 200 and item[tag]["sharpe"]["n_days"] == cp.JOINT_DAYS and item[tag]["total_return"]["n_days"] == cp.JOINT_DAYS
               for item in boot_3.values() for tag in item if tag != "weights")
    views, facts = data["track3"]["views"], data["track3"]["facts"]
    for run_id, target in JOINT24.items():
        assert views[cp.BASE_TAG][run_id]["sharpe"] == pytest.approx(target, abs=1e-6) and views[cp.BASE_TAG][run_id]["spread"] == pytest.approx(0.08, abs=1e-6)
        assert views[cp.MAKER_TAG][run_id]["sharpe"] == pytest.approx(target * (1.06 if run_id == mk else 1.10), abs=1e-6)
        assert views[cp.BASE_TAG][run_id]["group_triggers"] == {"g1": 3, "g2": 3, "g3": 4} and views[cp.BASE_TAG][run_id]["n_triggers"] == 3.0
        assert views[cp.BASE_TAG][run_id]["ai_leg"]["turnover"] == pytest.approx(36.0)  # 月均单边换手 3.0 × 12
    for tag in (cp.BASE_TAG, cp.STRESS_TAG):  # K21：触价场的 Taker 档与轧差场逐位相同（视图只有报告用到的三档；四个 Taker 档在汇总上逐组逐档比）
        assert {key: value for key, value in views[tag][mk].items() if key != "run_id"} == {key: value for key, value in views[tag][net].items() if key != "run_id"}
    netting_summary, modelled_summary = (ec._read_summary(root / cp.JOINT_DIR / run_id / "summary.json") for run_id in (net, mk))
    assert all(netting_summary["groups"][group]["levels"][tag] == modelled_summary["groups"][group]["levels"][tag] for group in GROUPS for tag in cp.TAKER_TAGS)
    assert [data["checks"]["joint"][run_id]["netting"] for run_id in (base, net, mk)] == [False, True, True]
    assert [data["checks"]["joint"][run_id]["budget"] for run_id in (base, "p24_q_regd_10")] == ["0.60x", "1.00x"]
    assert facts[base]["netting"] is None and facts[base]["maker"] is None
    assert facts[net]["netting"][cp.BASE_TAG]["netting_share_of_fees"]["median"] == pytest.approx(0.0038) and facts[net]["netting"][cp.BASE_TAG]["netting_n_symbol_hours"] == 14.0
    assert facts[mk]["maker"]["model"] == EXPECTED_JOINT[mk]["maker"] and set(facts[mk]["maker"]["units"]["g1"]) == {leg for leg, _ in cp.MAKER_LEGS}
    # 晋级门槛 = 纯函数在报告的视图上重算
    promotion = data["track3"]["promotion"]
    assert promotion == jsonable(cp.joint_promotion(views, gate_1="passed", sealed=True))
    assert promotion["thresholds"] == cp.PROMOTION and promotion["baseline"] == base and set(promotion["candidates"]) == set(cp.CODE_OF_JOINT) - {base}
    # Track 2：两场叠加运行都不过线 → K16 不触发
    two = data["track2"]
    assert two["verdict"]["triggered"] is False and two["verdict"]["track2_best"] is None and two["reference"]["run_id"] == cp.RULE_REF
    assert set(two["runs"]) == set(cp.RULE_RUNS.values()) and two["runs"]["p24_t3_reg_cta"]["targets"] == ["cta"] and two["runs"]["p24_t3_reg_dir"]["targets"] == ["cta", "oi_rev"]
    assert two["runs"]["p24_t3_reg_dir"]["n_scaled_entries"] == {"cta": 575, "oi_rev": 300} and two["runs"]["p24_t3_reg_cta"]["sharpe_008"] == pytest.approx(two["reference"]["sharpe_008"] - 0.03)
    assert two["runs"]["p24_t3_reg_dir"]["sharpe_015"] == pytest.approx(two["reference"]["sharpe_015"] - 0.05) and two["verdict"]["runs"]["p24_t3_reg_cta"]["delta_sharpe_008"] == pytest.approx(-0.03)
    assert two["audit"]["n_decision_days"] == 913 and [factor["kind"] for factor in two["audit"]["factors"]] == ["indicator"] * 4 + ["composite"]
    assert two["audit"]["factors"][-1]["buckets"]["total"]["low"]["sharpe"] == 4.2
    # 判决与第七项观察门槛
    decisions = data["decisions"]
    assert set(decisions) == {"track1a_trigger", "track2_trigger", "conditional_joint_runs", "joint_promotion", "ai_review_list", "gate7", "neff", "scope"}
    assert decisions["track1a_trigger"] == {"passed": False, "best": best, "checks": trigger["checks"], "thresholds": trigger["thresholds"], "trigger_run": "p24_q_capb2_10_net"}
    assert decisions["track2_trigger"] == {"passed": False, "best": None, "thresholds": cp.k16_thresholds(MATRIX), "runs": {run_id: False for run_id in cp.RULE_RUNS.values()}, "trigger_run": cp.RULE_TRIGGER_RUN}
    assert decisions["conditional_joint_runs"] == {"expected": [], "landed": []}
    assert decisions["joint_promotion"]["by_run"] == {run_id: {"passed": block["passed"], "n_passed": block["n_passed"], "failed": block["failed"]} for run_id, block in promotion["candidates"].items()}
    assert set(data["gate7"]["by_code"]) == {*cp.P24_RUNS, *cp.REF_RUNS} and data["gate7"]["pool"]["n_runs"] >= 13 and decisions["neff"]["baseline"] == 2.78
    assert set(decisions["ai_review_list"]) == {"track1a", "track1b"} and set(decisions["ai_review_list"]["track1a"]) == {"vs_registered", "vs_new_baseline", "dual_reference", "pending_review"}
    # 首页四问
    answers = data["answers"]
    assert set(answers) == set(QUESTIONS) and all("nan" not in text.lower() and "None" not in text for text in answers.values())
    assert answers["track1a"].startswith("Track1A_best = p24_cap_b2_reg_d（L_PM + M0_v2（D，0.5）+ R0_DEF）：0.08% 档跨组中位净夏普 1.610、种子组极差 0.320")
    assert "不触发 p24_q_capb2_10_net（严禁补跑）" in answers["track1a"]
    assert answers["track1b"].startswith("CS_ATTN（p24_mlp_cs_attn）0.08% 档跨组中位净夏普 1.300（极差 0.200，年化单边换手 85.0×）")
    assert answers["track2"].startswith(f"参照 {cp.RULE_REF}：") and "两场都不过线 → 不触发 p24_q_t3reg_regd_10_net（严禁补跑）" in answers["track2"]
    assert "4.20 / 1.40 / 0.30" in answers["track2"]
    assert answers["track3"].startswith("基线 p24_q_base_a3（现役 Q1_GUARD 的纯开发窗同构原型）：0.08% 档跨组中位净夏普 1.750")
    assert "内部轧差：对同配置不轧差 +0.0100" in answers["track3"] and "Maker 档净夏普相对理想 Maker -0.0924" in answers["track3"]
    assert_tables_well_formed(markdown)
    for text in ("## 0. 首页四问", "## 1. 输入与核对", "## 2. Track 0 · 训练内回放剥离 execution_watch",
                 "## 3. Track 1A · 资金级 50 / 50 内部轧差融合（21 折开发窗，db03 + 统一 P0 基线）",
                 "## 4. Track 1B · 横截面注意力多任务网络 mlp_cs_attn（21 折开发窗，strict_v2，28 维，单时点成本感知）",
                 "## 5. Track 2 · 纯规则三支柱 T3_ASVOL 的外部因果体制体检（纯开发窗）", "## 6. Track 3 · 四支柱联合统一账户 Q_v2（纯开发窗，全部带 all_perp_deleverage）",
                 "## 7. 口径说明与注意事项"):
        assert text in markdown, text
    assert "封存核验：通过（25 / 25 份输入、339 条逐组逐档日收益序列，最晚末日 2026-05-31）" in markdown and "nan" not in markdown.lower() and "None" not in markdown
    assert "| p24_q_regd_10（AI：p23_blend_base_v2_r1 / p23_db03_d_r0def / 1.00x；轧差 关；Maker ideal） |" in markdown


@pytest.mark.slow
def test_report_refuses_an_unknown_gate_1_and_describes_a_failed_one(landed_p24: tuple[Path, dict[str, Any]]) -> None:
    root, _ = landed_p24
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_p24_report(root, gate_1="maybe")
    unknown = _rebuild(root, gate_1="unknown", gate_1_note="fixture 未知")
    assert unknown["data"]["track3"]["promotion"]["passed"] == [] and all(block["failed"] == ["e"] or "e" in block["failed"] for block in unknown["data"]["track3"]["promotion"]["candidates"].values())
    assert unknown["data"]["track3"]["promotion"]["gate_1"] == "unknown" and unknown["data"]["sealed"] is True
    failed = _rebuild(root, gate_1="failed", gate_1_note="fixture 未通过")
    assert failed["data"]["gate_1_note"] == "fixture 未通过" and failed["data"]["track3"]["promotion"]["candidates"]["p24_q_regd_10"]["checks"]["e"] == {
        "passed": False, "gate_1": "failed", "sealed": True,
    }
    assert failed["data"]["answers"]["track3"] != landed_p24[1]["data"]["answers"]["track3"] or failed["data"]["track3"]["promotion"]["passed"] != landed_p24[1]["data"]["track3"]["promotion"]["passed"]


def _joint_edit(run_id: str, change: Any) -> Any:
    return lambda root: T22._edit(root / cp.JOINT_DIR / run_id / "summary.json", change)


REFUSALS: dict[str, tuple[Any, str]] = {
    # 联合运行：条件场未触发却落盘 / 缺必跑场 / 指标、窗口、预算、规则、跨组汇总、配置快照被改 / Taker 档不逐位相同
    "conditional_landed": (lambda root: shutil.copytree(root / cp.JOINT_DIR / cp.NETTING_RUN, root / cp.JOINT_DIR / "p24_q_capb2_10_net"), "落盘与登记不符"),
    "conditional_rule_landed": (lambda root: shutil.copytree(root / cp.JOINT_DIR / cp.NETTING_RUN, root / cp.JOINT_DIR / cp.RULE_TRIGGER_RUN), "落盘与登记不符"),
    "mandatory_missing": (lambda root: shutil.rmtree(root / cp.JOINT_DIR / "p24_q_regd_06"), "必跑"),
    "joint_metric": (_joint_edit("p24_q_regd_10", lambda d: d["groups"]["g2"]["levels"][cp.BASE_TAG]["metrics"].update(sharpe=9.0)), "重算"),
    "joint_window": (_joint_edit("p24_q_regd_10", lambda d: d["window"].update(oos_end="2026-06-30T23:00:00+00:00")), "纯开发窗"),
    "joint_budget": (_joint_edit("p24_q_regd_10", lambda d: d["ai"]["budget"].update(max_single_weight=0.10)), "风险预算"),
    "joint_rules": (_joint_edit(cp.BASE_JOINT, lambda d: d["ai"]["trading"].update(order_risk_review=True)), "统一 P0 执行开关"),
    "joint_taker_tiers": (_joint_edit(cp.BAR_TOUCH_RUN, lambda d: d["netting"]["0.1000%"]["netting_fee_rebate"].update(median=0.0009)), "Taker 档"),
    "joint_aggregate": (_joint_edit("p24_q_regd_10", lambda d: d["aggregate"]["levels"][cp.BASE_TAG]["sharpe"].update(median=9.0)), "跨组中位数"),
    "joint_snapshot": (lambda root: T22._edit_yaml(root / cp.JOINT_DIR / cp.NETTING_RUN / "config_snapshot.yaml", lambda d: d["resolved"].update(internal_netting=False)), "配置快照里轧差"),
    # 七个格：目录里多出登记之外的格 / 落盘状态不是 completed / 一条腿的预测文件被换
    "cell_extra": (lambda root: (root / ce.P24_RUNS_DIR / "p24_cap_x").mkdir(), "登记之外的格"),
    "cell_unsealed": (lambda root: (root / ce.P24_RUNS_DIR / "p24_cap_28_a" / ce.COMPLETE_MARK).unlink(), "落盘状态"),
    "cell_leg_sha": (lambda root: T23C._replace_prediction(root, "p23_mlp_base_v2", "g1"), "SHA-256"),
    "overlay_sha": (lambda root: T23C._replace_prediction(root, cp.BLEND_RUN, "g2"), "SHA-256"),
    # 两场入库运行：配置快照 / 参数量 / 融合来源
    "run_snapshot": (lambda root: T22._edit_yaml(root / AI_DIR / cp.CS_RUN / "config_snapshot.yaml", lambda d: d["config"]["model"]["params"]["cost_aware"].update(lambda_fee=0.1)), "配置快照与登记不符"),
    "run_params": (lambda root: T22._edit(root / AI_DIR / cp.CS_RUN / "summary.json", lambda d: d["model"].update(n_params=31_780)), "参数量"),
    "run_workers": (lambda root: T22._edit(root / AI_DIR / cp.CS_RUN / "summary.json", lambda d: d.update(workers=1)), "workers"),
    "run_blend_sources": (lambda root: T22._edit(root / AI_DIR / cp.BLEND_RUN / "summary.json", lambda d: d["blend"]["sources"][0].update(run_id="p23_lgbm_pm")), "融合来源"),
    # 两个触发判定与耗时审计：落盘的判定与按汇总重算的不同 / 审计窗口 / 叠加运行没登记叠加 / 耗时审计没有逐位一致
    "trigger1a_passed": (lambda root: T22._edit(root / cp.RESEARCH_DIR / cp.TRIGGER1A_JSON, lambda d: d.update(passed=True)), "Track 1A 触发判定"),
    "trigger1a_value": (lambda root: T22._edit(root / cp.RESEARCH_DIR / cp.TRIGGER1A_JSON, lambda d: d["median_sharpe_008"].update(p24_cap_b2_d=9.0)), "Track 1A 触发判定的读数"),
    "trigger2_value": (lambda root: T22._edit(root / cp.RULE_AUDIT_DIR / cp.RULE_TRIGGER_JSON, lambda d: d["runs"]["p24_t3_reg_cta"].update(delta_sharpe_008=0.0)), "Track 2 触发判定"),
    "trigger2_best": (lambda root: T22._edit(root / cp.RULE_AUDIT_DIR / cp.RULE_TRIGGER_JSON, lambda d: d.update(track2_best="p24_t3_reg_cta")), "胜出场"),
    "audit_days": (lambda root: T22._edit(root / cp.RULE_AUDIT_DIR / cp.PILLAR_AUDIT_JSON, lambda d: d.update(n_decision_days=900)), "决策日"),
    "rule_overlay": (lambda root: T22._edit(root / cp.PORTFOLIO_DIR / "p24_t3_reg_cta" / "summary.json", lambda d: d.pop("regime_overlay")), "外部体制叠加"),
    "timing_not_identical": (lambda root: T22._edit(root / cp.RESEARCH_DIR / cp.TIMING_JSON, lambda d: d.update(fills_bit_identical=False)), "逐位一致核验"),
    "timing_missing": (lambda root: (root / cp.RESEARCH_DIR / cp.TIMING_JSON).unlink(), "track0_watch_timing"),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p24: tuple[Path, dict[str, Any]], tmp_path: Path, name: str) -> None:
    root, built = landed_p24
    change, match = REFUSALS[name]
    copied = T22._copy_tree(root, tmp_path)
    change(copied)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        _rebuild(copied)
    assert built["data"]["gate_1"] == "passed"  # 被拒绝的调用不碰上一份报告


@pytest.mark.slow
@pytest.mark.parametrize("track", ("1a", "2"))
def test_report_refuses_a_fired_trigger_without_its_conditional_joint_run(
    landed_p24: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, track: str,
) -> None:
    """触发成立（判定文件与重算逐项一致）却缺条件联合运行 → 拒绝生成报告（达触发必须跑齐）。"""
    root, _ = landed_p24
    copied = T22._copy_tree(root, tmp_path)
    if track == "1a":
        fired = json.loads((copied / cp.RESEARCH_DIR / cp.TRIGGER1A_JSON).read_text(encoding="utf-8"))
        fired.update(passed=True, checks={key: True for key in fired["checks"]})
        T22._replace_file(copied / cp.RESEARCH_DIR / cp.TRIGGER1A_JSON, lambda tmp: tmp.write_text(json.dumps(fired), encoding="utf-8"))
        monkeypatch.setattr(ce, "p24_track1a_trigger", lambda *args, **kwargs: json.loads(json.dumps(fired)))
        run_id = "p24_q_capb2_10_net"
    else:
        landed = cp.track2_inputs(copied, MATRIX)
        fired = {**landed, "verdict": {**landed["verdict"], "triggered": True, "track2_best": "p24_t3_reg_cta"}}
        monkeypatch.setattr(cp, "track2_inputs", lambda *args, **kwargs: json.loads(json.dumps(fired)))
        run_id = cp.RULE_TRIGGER_RUN
    with pytest.raises(FileNotFoundError, match="达触发必须跑齐"):
        _rebuild(copied)
    assert not (copied / cp.JOINT_DIR / run_id).exists()


# ======================================================================================
# 四、入口、Gate 记录器的复用（K23）与落盘复现
# ======================================================================================
def test_the_phase24_entry_reuses_the_phase22_gate_recorder_with_its_own_tool_and_critical_scope() -> None:
    assert entry.RECORD_TOOL == "scripts/compare_phase24.py --record-tests" and entry23.RECORD_TOOL == "scripts/compare_phase23.py --record-tests"
    assert entry.CRITICAL_GLOBS == (*entry23.CRITICAL_GLOBS, "tests/test_phase24_*.py") == (*entry22.CRITICAL_GLOBS, "tests/test_phase23_*.py", "tests/test_phase24_*.py")
    critical = entry22.critical_files(entry22._ROOT, entry.CRITICAL_GLOBS)
    assert set(critical) - set(entry22.CRITICAL_FILES) == {path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "tests").glob("test_phase2[34]_*.py")}
    assert "tests/test_phase24_compare.py" in critical and "tests/test_phase15b_mlp_5m.py" not in critical
    problems = entry22.record_problems(  # 阶段二十二 / 二十三入口产出的记录不能拿来给阶段二十四声明 passed（反之亦然）
        GATE1_RECORD, baseline=frozenset(), head=GATE1_RECORD["commit"], dirty=False, tool=entry.RECORD_TOOL, critical=entry.CRITICAL_GLOBS
    )
    assert problems == [f"不是 {entry.RECORD_TOOL} 产出的第 {entry22.RECORD_VERSION} 版测试记录"]
    assert entry22.record_problems(GATE1_RECORD, baseline=entry22.RUFF_BASELINE, head=GATE1_RECORD["commit"], dirty=False) == []  # 缺省 = 阶段二十二现状
    foreign = {**GATE1_RECORD, "tool": entry.RECORD_TOOL}
    assert entry22.record_problems(foreign, baseline=entry22.RUFF_BASELINE, head=foreign["commit"], dirty=False, tool=entry.RECORD_TOOL, critical=entry.CRITICAL_GLOBS) == []
    assert entry22.record_problems(foreign, baseline=entry22.RUFF_BASELINE, head=foreign["commit"], dirty=False) == [f"不是 {entry22.RECORD_TOOL} 产出的第 {entry22.RECORD_VERSION} 版测试记录"]
    assert entry22.record_problems({**GATE1_RECORD, "tool": entry23.RECORD_TOOL}, baseline=entry22.RUFF_BASELINE, head=foreign["commit"], dirty=False, tool=entry.RECORD_TOOL,
                                   critical=entry.CRITICAL_GLOBS) == [f"不是 {entry.RECORD_TOOL} 产出的第 {entry22.RECORD_VERSION} 版测试记录"]


@pytest.mark.slow
def test_compare_phase24_cli_writes_the_report_under_the_registered_folder(
    landed_p24: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root, built = landed_p24
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    record = tmp_path / "gate1.json"
    record.write_text(json.dumps({**GATE1_RECORD, "tool": entry.RECORD_TOOL}), encoding="utf-8")
    monkeypatch.setattr(entry22, "git_head", lambda folder: GATE1_RECORD["commit"])
    monkeypatch.setattr(entry22, "git_dirty", lambda folder: False)
    monkeypatch.setattr(entry22, "gate_note", lambda item, tool=None: "fixture 通过")
    with pytest.raises(SystemExit) as stopped:
        cli(["--root", str(root), "--gate-1", "passed"])
    assert stopped.value.code == 2 and "真实测试记录" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "手写依据", "--test-record", str(record)])
    with pytest.raises(SystemExit):
        cli(["--root", str(root), "--gate-1", "failed", "--test-record", str(record)])
    copied = T22._copy_tree(root, tmp_path)
    assert cli(["--root", str(copied), "--gate-1", "passed", "--test-record", str(record)]) == 0
    out = capsys.readouterr().out
    folder = copied / cp.OUT_DIR
    assert (folder / "comparison.md").exists() and (folder / "comparison.json").exists()
    assert str(folder / "comparison.md").replace("\\", "/") in out.replace("\\", "/") and all(label in out for label in LABELS)
    assert "联合账户晋级门槛（基线 p24_q_base_a3" in out and "条件触发：Track 1A 不触发（Track1A_best = p24_cap_b2_reg_d）；Track 2 不触发（Track2_best = None）" in out
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过"
    assert landed["track3"]["bootstrap"]["p24_q_regd_10 − p24_q_base_a3"][cp.BASE_TAG]["sharpe"]["n_boot"] == 200
    assert landed["answers"] == built["data"]["answers"] and list(landed["track3"]["bootstrap"]) == list(cp.track3_contrasts())
    strip = lambda text: [line for line in text.splitlines() if not line.startswith("> 生成时间")]  # noqa: E731  只有生成时间一行不同
    assert strip((folder / "comparison.md").read_text(encoding="utf-8")) == strip(built["markdown"])


@pytest.mark.skipif(not (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists(), reason="本机没有阶段二十四的入库对比报告（依赖不入库的本地明细）")
@pytest.mark.slow
@needs_rule_sources(cp.RULE_REF)
def test_landed_p24_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    # 真实检出里的纯规则参照 p23_ref_t3_dev 只能按生产登记册核验：session 级 autouse 夹具把登记册换成了合成树那一份，
    # 不申请 production_rule_sources 的话 T3 相关性会被判 blocked_source（缺证），重建结果与入库报告不同
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p24_report(  # 带上入库报告的生成时间：Markdown 的「生成时刻」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    fresh = json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False))
    assert fresh == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8")
