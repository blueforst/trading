"""阶段二十九 Track 4 的条件触发、条件场配置与横向对比（docs/PHASE29_REGISTER.md 第 3.5 节 / 第 5 节、口径 K29-20 ~ K29-23）与联合层的阶段标签（K29-22）。

覆盖：
1. **登记**：``compare_p29.py`` 进 ``JOINT_MODULES``、``P29_JOINT_CONFIGS`` 与 ``configs/joint/`` 的 p29 配置一一对应、入口 ``scripts/run_phase29_track4.py`` /
   ``scripts/compare_phase29.py`` 在位、六场条件运行的登记顺序 = 矩阵顺序、``run_id`` 以 ``p29_`` 开头的联合运行记阶段二十九；
2. **纯函数的机械判定**：``q3_plan29`` 的真值表（三个胜出者各看一项；过线 ≥ 2 → 合体场；任一近期窗 ``Q_v3`` 落盘 → 触价 Maker 与 5 年窗）、
   ``best_classic_q3_29`` 的同分取舍、落盘 ``trigger.json`` 对重算判定的逐项一致性、机械判词、开关表的排版；Batch 3 正交性排名只覆盖候选特征列
   （重算的 Batch 2 市场级列、诊断列与可得掩码列只作参照）；GFM 口径的表结构检查（表头里未转义的竖线、紧贴列表项的表、行格数）；
3. **触发清单与配置生成**（伪造树 + 仓内模板）：``plan_state29`` 的状态机（not_triggered / pending / configured / landed、半截目录记 stale）、
   ``p29_q3_barbell`` 的逐键形状（模板 + ``Barbell_best`` 的三个开关 + Classic 显式 0.0）、两个衍生场从胜出的近期窗 Classic 场派生、拒绝覆写与未触发、
   生成的杠铃场过联合层配置解析；
4. **登记核对**（合成汇总）：``check_ai_input29`` 对登记形状的 40 维 LightGBM 训练场与 R1_B3 零重训格通过、对篡改（特征维数 / 缺账务恒等式 / 阶段 /
   D 路径 / 特征组 / Regime 代号）拒绝，``regime_d29`` 的参照核对；
5. **编排冒烟**：规则腿三个杠铃开关全开的联合冒烟把 ``regime_overlay`` 登记进汇总与快照，全关时没有这个键；
6. **落盘复现（只在全量档运行）**：触发清单与三份 trigger.json 一致、已落盘的联合运行过登记核对、篡改即拒绝；入库对比报告由入库运行逐字节复现，
   报告与三份触发报告的每张表都过 GFM 口径的结构检查（直接写标准装饰器 ``@pytest.mark.historical``，申请 ``production_rule_sources`` 夹具）。
"""
from __future__ import annotations

import copy
import json
import shutil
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
from src.indep_ai import compare_p22 as c22
from src.indep_ai.report import jsonable
from src.joint import compare_p24 as c24
from src.joint import compare_p25 as c25
from src.joint import compare_p29 as cp
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.oi_rev import pipeline as ov
from test_phase12a_quad_and_tcn import JOINT_MODULES, P29_JOINT_CONFIGS, redirected

JOINT_CONFIGS = REPO_ROOT / "configs" / "joint"
AI_CONFIGS = REPO_ROOT / "configs" / "indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase29_matrix.yaml").read_text(encoding="utf-8"))["track4_ai_and_joint_q_v3"]
CELL = "p29_ai_r1b3_24h"
SWITCHES = {"cta_inverse_r_scale": True, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False}
B3_MODE = "r1_b3_defensive"  # R1_B3：trading.regime_scale_mode 的新取值


# ======================================================================================
# 一、登记
# ======================================================================================
def test_compare_p29_registers_the_module_entry_and_configs() -> None:
    assert "compare_p29.py" in JOINT_MODULES
    from scripts import compare_phase29 as entry

    assert (REPO_ROOT / "scripts" / "run_phase29_track4.py").is_file()
    assert entry.CRITICAL_GLOBS[-1] == "tests/test_phase29_*.py" and entry.CRITICAL_GLOBS[:-1] == entry.previous.CRITICAL_GLOBS
    assert entry.RECORD_TOOL == "scripts/compare_phase29.py --record-tests" and entry.previous.RECORD_TOOL == "scripts/compare_phase28.py --record-tests"
    assert sorted(path.stem for path in JOINT_CONFIGS.glob("p29_*.yaml")) == sorted(P29_JOINT_CONFIGS)
    assert [item["id"] for item in MATRIX["track4b_joint_conditional_runs"]["runs"]] == list(cp.Q3_ALL)  # 登记顺序 = 矩阵顺序
    assert cp.CLASSIC_RECENT == (cp.Q3_MACRO, cp.Q3_BARBELL, cp.Q3_R1B3, cp.Q3_FULL) and set(cp.Q3_LABELS) == set(cp.Q3_ALL)
    assert cp.TEMPLATES == {"recent": "configs/joint/p24_q_regd_10_net.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"}
    joint = MATRIX["track4b_joint_conditional_runs"]
    assert joint["baseline_recent_reuse"] == "p24_q_regd_10_net" and joint["baseline_5y_reuse"] == "p26_q_v2_5y" and joint["classic_margin_strict"] is True
    assert joint["spot_collateral_ratio"] == 0.0 == cp.SPOT_COLLATERAL_CLASSIC
    assert cp.BASELINE_5Y == "p26_q_v2_5y" and cp.BASE_TAG == "0.0800%" and cp.MACRO_RUNS == tuple(item["id"] for item in yaml.safe_load((REPO_ROOT / "docs" / "phase29_matrix.yaml").read_text(encoding="utf-8"))["track2_macro_timing_pillar"]["mandatory_runs"])
    assert cp.POOL_UNTIL == "阶段二十九" and cp.REGIME_D_RUN == ce.P25_REGIME_D_RUN and cp.AI29_COUNTERPART == ce.P29_COUNTERPART
    gate = MATRIX["pass_gate_k_ai29"]
    assert (gate["min_sharpe_008"], gate["min_sharpe_015"], gate["min_recent10_sharpe_008"], gate["max_ann_turnover"], gate["max_seed_range"], gate["max_abs_corr_vs_t3"]) == (1.644, 1.47, 2.00, 60.0, 0.25, 0.15)
    assert gate["beat_r0_def_counterpart"] is True and cp.CHECK_NAMES["abs_corr_vs_t3"].startswith("⑥")


def test_p29_joint_runs_are_labelled_phase29_and_other_prefixes_keep_their_labels() -> None:
    cfg = yaml.safe_load((JOINT_CONFIGS / "p24_q_regd_10_net.yaml").read_text(encoding="utf-8"))
    assert qd.load_quad_params(cfg, run_id="p29_q3_barbell").stage == qd.STAGE_P29
    assert qd.STAGE_P29 == ce.P29_STAGE  # 与独立 AI 线的阶段标签同一常量（K29-22）
    assert qd.load_quad_params(cfg, run_id="p28_q3_mh_replace").stage == qd.STAGE_P28 and qd.load_quad_params(cfg, run_id="p24_q_regd_10_net").stage == qd.STAGE_P24


# ======================================================================================
# 二、纯函数的机械判定
# ======================================================================================
def test_q3_plan_truth_table_follows_the_registered_section() -> None:
    def triggers(macro: bool, barbell: bool, ai: bool) -> dict[str, Any]:
        return {"macro_best": "p29_macro_liq_ls" if macro else None, "barbell_best": "p29_t3_barbell_both" if barbell else None,
                "AI29_best": {"candidate": "p29_lgbm_b3_24h"} if ai else None}

    assert cp.q3_plan29(triggers(False, False, False), []) == []  # 三个门槛都不过线：什么也不触发
    assert cp.q3_plan29(triggers(True, False, False), []) == [cp.Q3_MACRO]
    assert cp.q3_plan29(triggers(False, True, False), []) == [cp.Q3_BARBELL]
    assert cp.q3_plan29(triggers(False, False, True), []) == [cp.Q3_R1B3]
    assert cp.q3_plan29(triggers(True, True, False), []) == [cp.Q3_MACRO, cp.Q3_BARBELL, cp.Q3_FULL]  # 过线 ≥ 2 → 合体场；顺序 = 登记顺序
    assert cp.q3_plan29(triggers(False, True, True), []) == [cp.Q3_BARBELL, cp.Q3_R1B3, cp.Q3_FULL]
    assert cp.q3_plan29(triggers(True, True, True), []) == [cp.Q3_MACRO, cp.Q3_BARBELL, cp.Q3_R1B3, cp.Q3_FULL]
    # 任一近期窗 Q_v3 落盘 → 胜出者的触价 Maker 与 5 年窗（衍生场只在源场落盘之后；本阶段的实际情形）
    assert cp.q3_plan29(triggers(False, True, False), [cp.Q3_BARBELL]) == [cp.Q3_BARBELL, cp.Q3_MK, cp.Q3_5Y]
    assert cp.q3_plan29(triggers(False, False, False), [cp.Q3_FULL]) == [cp.Q3_MK, cp.Q3_5Y]


def test_best_classic_q3_29_breaks_ties_by_registered_order_and_ignores_derivatives() -> None:
    assert cp.best_classic_q3_29({}) is None and cp.best_classic_q3_29({cp.Q3_BARBELL: None}) is None
    assert cp.best_classic_q3_29({cp.Q3_BARBELL: 2.4, cp.Q3_MACRO: 2.5}) == cp.Q3_MACRO
    assert cp.best_classic_q3_29({cp.Q3_R1B3: 2.4, cp.Q3_BARBELL: 2.4}) == cp.Q3_BARBELL  # 同分取登记顺序靠前
    assert cp.best_classic_q3_29({cp.Q3_MK: 9.9, cp.Q3_5Y: 9.9, cp.Q3_FULL: 1.0}) == cp.Q3_FULL  # _mk / _5y 不进候选


def _entry(point: float, low: float, high: float) -> dict[str, Any]:
    return {cp.BASE_TAG: {"sharpe": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not (low <= 0.0 <= high)}}, cp.MAKER_TAG: {"sharpe": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not (low <= 0.0 <= high)}}}


def test_verdict_words_and_switch_text_follow_the_interval() -> None:
    assert (cp._verdict(_entry(0.2, 0.05, 0.4)), cp._verdict(_entry(-0.2, -0.4, -0.05)), cp._verdict(_entry(0.2, -0.05, 0.4))) == ("稳定改善", "稳定退步", "证据不足")
    assert cp._verdict({"maker": {"sharpe": {"ci_low": None}}}, cp.MAKER_TAG) == "不可判定"
    assert cp._switch_text(SWITCHES) == "cta_inverse_r_scale ✓ / oi_dvol_gate_min_pct 0.33 / tradfi_guard ✗"
    assert cp._switch_text({"tradfi_guard": True}) == "cta_inverse_r_scale ✗ / oi_dvol_gate_min_pct — / tradfi_guard ✓"
    assert cp._pair({"cta": 1152, "oi": 285}) == "1,152 / 285" and cp._pair({"cta": 0}) == "0 / —"


def test_gfm_table_check_rejects_unescaped_header_pipes_and_tables_glued_to_a_list_item() -> None:
    good = "## 标题\n\n- 判定：过线\n\n| 候选 | max \\|ρ\\| vs 28 维 |\n|:---|---:|\n| a | 0.674 |\n\n| 对照 | 差 [90% 区间] |\n| :--- | ---: |\n| x − y | +0.1 [-0.2, +0.4] |\n"
    assert_gfm_tables(good)  # 转义过的竖线不算单元格边界；``| :--- |`` 与 ``|:---|`` 两种分隔行都认
    unescaped = good.replace("max \\|ρ\\| vs 28 维", "max |ρ| vs 28 维")
    with pytest.raises(AssertionError, match="表头有 4 格、分隔行有 2 格"):
        assert_gfm_tables(unescaped)
    with pytest.raises(AssertionError, match="表前没有空行"):
        assert_gfm_tables(good.replace("过线\n\n| 候选", "过线\n| 候选"))
    with pytest.raises(AssertionError, match="列数与表头不一致"):
        assert_gfm_tables(good.replace("| a | 0.674 |", "| a |"))
    assert_tables_well_formed(unescaped)  # 旧检查只认 ``| ---`` 分隔行：这张坏表它拦不住（所以阶段二十九的报告两个检查都过）


def test_orthogonality_ranking_only_covers_batch3_candidate_columns() -> None:
    from src.data_ext import batch3_features as b3f

    assert cp.B3_REFERENCE_COLUMNS == ("cb_btc_prem_z_168h", "eth_btc_dvol_spread", *b3f.DIAG_COLUMNS, *b3f.AVAIL_FLAGS)
    candidates = set(b3f.BATCH3_COLUMNS) - set(b3f.DIAG_COLUMNS) - set(b3f.AVAIL_FLAGS)
    assert not candidates & set(cp.B3_REFERENCE_COLUMNS) and len(candidates) == 30
    rows = [
        {"column": "binance_btc_fund_24h", "max_abs_rho_vs_28": 1.0, "most_correlated_28": "fund_sum_24h"},
        {"column": "fred_avail", "max_abs_rho_vs_28": 0.9}, {"column": "cb_btc_prem_z_168h", "max_abs_rho_vs_28": 0.8}, {"column": "eth_btc_dvol_spread", "max_abs_rho_vs_28": 0.95},
        {"column": "btc_q_front_basis_ann", "max_abs_rho_vs_28": -0.674}, {"column": "eth_q_front_basis_ann", "max_abs_rho_vs_28": 0.675},
        {"column": "vix_level", "max_abs_rho_vs_28": None}, {"column": "dxy_chg_30d", "max_abs_rho_vs_28": 0.216},
    ]
    assert [row["column"] for row in cp._b3_ranked(rows)] == ["eth_q_front_basis_ann", "btc_q_front_basis_ann", "dxy_chg_30d"]
    assert [row["column"] for row in cp._b3_ranked(list(reversed(rows)))] == ["eth_q_front_basis_ann", "btc_q_front_basis_ann", "dxy_chg_30d"]


def test_trigger_consistency29_compares_every_registered_reading() -> None:
    recomputed = {"thresholds": {"min_sharpe_008": 1.644}, "n_passed": 0, "n_candidates": 1, "AI29_best": None,
                  "candidates": {"x": {"checks": {"sharpe_008": False}, "passed": False, "median_sharpe_008": 1.5, "abs_corr_vs_t3": 0.1, "abs_corr_vs_regime_d": None}},
                  "t3_reference": {"status": None, "n_days": 912}}
    landed = {"thresholds": {"min_sharpe_008": 1.644}, "n_passed": 0, "n_candidates": 1, "AI29_best": None,
              "candidates": {"x": {"checks": {"sharpe_008": False}, "passed": False, "median_sharpe_008": 1.5 + 5e-13, "abs_corr_vs_t3": 0.1, "abs_corr_vs_regime_d": None}},
              "t3_reference": {"status": None, "n_days": 912}}
    assert cp.trigger_consistency29(landed, recomputed)["consistent"] is True  # 1e-12 以内的读数差算一致
    assert cp.trigger_consistency29(None, recomputed) == {"consistent": False, "checks": {"landed": False}, "diff": ["trigger.json 不存在或不是映射"]}
    for mutate, broken in (
        (lambda item: item["candidates"]["x"].__setitem__("passed", True), lambda verdict: "x 的判据" in verdict["diff"]),
        (lambda item: item["candidates"]["x"].__setitem__("median_sharpe_008", 1.6), lambda verdict: "x.median_sharpe_008" in verdict["diff"]),
        (lambda item: item["candidates"]["x"].__setitem__("abs_corr_vs_t3", None), lambda verdict: "x.abs_corr_vs_t3" in verdict["diff"]),
        (lambda item: item.__setitem__("n_passed", 1), lambda verdict: verdict["checks"]["n_passed"] is False),  # 计数落在 checks 里
    ):
        other = json.loads(json.dumps(landed))
        mutate(other)
        verdict = cp.trigger_consistency29(other, recomputed)
        assert verdict["consistent"] is False and broken(verdict), (verdict, mutate)
    other = json.loads(json.dumps(landed))
    del other["candidates"]["x"]
    assert cp.trigger_consistency29(other, recomputed)["checks"]["candidates"] is False


# ======================================================================================
# 三、触发清单与配置生成
# ======================================================================================
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Any]:
    """伪造的仓库根：仓内两份联合模板（真实的）与三份 trigger.json（宏观 / AI 都不过线、杠铃过线且胜出 ``p29_t3_barbell_both``）。"""
    for name in cp.TEMPLATES.values():
        _write(tmp_path / name, (REPO_ROOT / name).read_text(encoding="utf-8"))
    _write(tmp_path / cp.MACRO_OUT / "trigger.json", json.dumps({"macro_best": None, "runs": {}}))
    _write(tmp_path / cp.BARBELL_OUT / "trigger.json", json.dumps({"barbell_best": "p29_t3_barbell_both", "passed_any": True, "runs": {"p29_t3_barbell_both": {"switches": SWITCHES, "passed": True}}}))
    _write(tmp_path / cp.AI29_OUT / "trigger.json", json.dumps({"AI29_best": None, "n_passed": 0, "n_candidates": 3}))
    return {"root": tmp_path}


def _land(root: Path, run_id: str, sharpe: float) -> None:
    _write(root / cp.JOINT_DIR / run_id / "summary.json", json.dumps({"groups": {g: {"levels": {cp.BASE_TAG: {"metrics": {"sharpe": sharpe + d}}}} for g, d in (("g1", -0.1), ("g2", 0.0), ("g3", 0.1))}}))


def test_plan_state29_marks_triggered_landed_pending_and_stale(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = cp.plan_state29(root)
    assert state["trigger"] == {"macro_best": None, "barbell_best": "p29_t3_barbell_both", "AI29_best": None}
    assert state["plan"] == [cp.Q3_BARBELL] and state["landed"] == [] and state["classic"] == [] and state["best"] is None
    assert state["status"] == {cp.Q3_BARBELL: "pending", cp.Q3_MK: "not_triggered", cp.Q3_5Y: "not_triggered", cp.Q3_MACRO: "not_triggered", cp.Q3_R1B3: "not_triggered", cp.Q3_FULL: "not_triggered"}
    _write(root / cp.JOINT_DIR / "p29_q3_stale" / "run.log", "x")
    assert cp.plan_state29(root)["stale"] == ["p29_q3_stale"] and cp.plan_state29(root)["landed"] == []  # 半截目录不算落盘
    (root / cp.MACRO_OUT / "trigger.json").unlink()
    with pytest.raises(SystemExit, match="macro 的触发判定还没有落盘"):
        cp.plan_state29(root)


def test_make_config29_writes_the_barbell_shape_and_refuses_the_rest(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = cp.plan_state29(root)
    path = cp.make_config29(root, cp.Q3_BARBELL, state)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["recent"]).read_text(encoding="utf-8"))
    assert cfg["run"]["name"] == cp.Q3_BARBELL and "extra_ai_legs" not in cfg
    assert cfg["portfolio"] == {**template["portfolio"], **SWITCHES} and cfg["ai"] == template["ai"]  # AI 腿原样（REGIME_D），只换规则腿的三个开关
    assert cfg["carry"] == {**template["carry"], "account": {**template["carry"]["account"], "spot_collateral_ratio": 0.0}}  # Classic 显式 0.0
    assert {k: v for k, v in cfg.items() if k not in ("ai", "run", "carry", "portfolio")} == {k: v for k, v in template.items() if k not in ("ai", "run", "carry", "portfolio")}
    assert path.read_text(encoding="utf-8").startswith(f"# crypto_xs_quant — 阶段二十九 Track 4B · 条件联合运行 · {cp.Q3_BARBELL}")
    assert "Barbell_best = p29_t3_barbell_both" in path.read_text(encoding="utf-8") and "AI29_best = 无" in path.read_text(encoding="utf-8")
    assert cp.plan_state29(root)["status"][cp.Q3_BARBELL] == "configured"
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config29(root, cp.Q3_BARBELL, state)
    for name in (cp.Q3_MACRO, cp.Q3_R1B3, cp.Q3_FULL):  # 未触发：不实现、不生成
        with pytest.raises(SystemExit, match="没有触发"):
            cp.make_config29(root, name, state)
    with pytest.raises(SystemExit, match="未登记"):
        cp.make_config29(root, "p29_q3_other", state)
    spec = cp._spec_from_config(cfg, cp.Q3_BARBELL)
    assert spec["barbell"] == SWITCHES and spec["window"] == "recent" and spec["label"] == cp.Q3_LABELS[cp.Q3_BARBELL]
    assert spec["ai_sources"] == ["p23_blend_base_v2_r1"] and spec["regime"] == "defensive" and spec["resize"] == 0.5 and spec["budget_name"] == "1.00x"
    assert spec["netting"] is True and spec["maker"] == qp.MAKER_IDEAL and spec["spot_collateral"] == 0.0 and spec["tier"] == (0.002, 0.0004, 0.03)


def test_make_config29_derives_mk_and_5y_from_the_best_recent_classic(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = cp.plan_state29(root)
    with pytest.raises(SystemExit, match="没有已落盘的近期窗 Q_v3 胜出者"):
        cp.make_config29(root, cp.Q3_MK, state)
    cp.make_config29(root, cp.Q3_BARBELL, state)
    _land(root, cp.Q3_BARBELL, 2.4)
    state = cp.plan_state29(root)
    assert state["plan"] == [cp.Q3_BARBELL, cp.Q3_MK, cp.Q3_5Y] and state["landed"] == [cp.Q3_BARBELL] and state["best"] == cp.Q3_BARBELL and state["sharpes"] == {cp.Q3_BARBELL: 2.4}
    assert state["status"] == {cp.Q3_BARBELL: "landed", cp.Q3_MK: "pending", cp.Q3_5Y: "pending", cp.Q3_MACRO: "not_triggered", cp.Q3_R1B3: "not_triggered", cp.Q3_FULL: "not_triggered"}
    barbell = yaml.safe_load((root / "configs/joint" / f"{cp.Q3_BARBELL}.yaml").read_text(encoding="utf-8"))
    mk = yaml.safe_load(cp.make_config29(root, cp.Q3_MK, state).read_text(encoding="utf-8"))
    assert mk["cost"]["maker_fill_model"] == qp.BAR_TOUCH and mk["run"]["name"] == cp.Q3_MK
    assert {k: v for k, v in mk.items() if k not in ("cost", "run")} == {k: v for k, v in barbell.items() if k not in ("cost", "run")} and "maker_fill_model" not in barbell["cost"]
    five = yaml.safe_load(cp.make_config29(root, cp.Q3_5Y, state).read_text(encoding="utf-8"))
    five_template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["five_year"]).read_text(encoding="utf-8"))
    assert five["data"] == five_template["data"] and five["panel_variant"] == five_template["panel_variant"] and five["cost"]["maker_fill_model"] == qp.BAR_TOUCH
    assert five["ai"]["folds"] == five_template["ai"]["folds"] and five["ai"]["data"]["start"] == five_template["ai"]["data"]["start"] and five["ai"]["reuse_preds"] == barbell["ai"]["reuse_preds"]
    assert five["portfolio"] == barbell["portfolio"] and five["run"]["name"] == cp.Q3_5Y  # 杠铃开关随胜出候选一起进 5 年窗
    specs = cp.joint_specs29(root, cp.plan_state29(root))
    assert set(specs) == {cp.Q3_BARBELL} and specs[cp.Q3_BARBELL]["window"] == "recent"  # 只有已落盘的场进登记核对
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config29(root, cp.Q3_5Y, state)
    assert sorted(path.stem for path in (root / "configs/joint").glob("p29_*.yaml")) == sorted([cp.Q3_BARBELL, cp.Q3_MK, cp.Q3_5Y])


def test_generated_barbell_config_parses_in_the_joint_layer(tree: dict[str, Any]) -> None:
    cfg = yaml.safe_load(cp.make_config29(tree["root"], cp.Q3_BARBELL, cp.plan_state29(tree["root"])).read_text(encoding="utf-8"))
    params = qd.load_quad_params(cfg, run_id=cp.Q3_BARBELL)
    assert params.stage == qd.STAGE_P29 and params.group_preds and params.internal_netting and params.maker_fill_model == "ideal" and params.spot_collateral_ratio == 0.0
    assert params.ai.folds.n_folds == 10 and params.ai.rules.resize_fraction == 0.5 and params.ai.rules.regime_scale_mode == "defensive"
    assert params.tri.barbell_components() == ("cta_inverse_r_scale", "oi_dvol_gate_min_pct") and params.tri.cta_inverse_r_scale is True and params.tri.oi_dvol_gate_min_pct == 0.33
    assert params.tri.tradfi_guard is False


# ======================================================================================
# 四、登记核对（合成汇总）
# ======================================================================================
def _level(returns: np.ndarray) -> dict[str, Any]:
    return {"metrics": c22.recomputed_metrics([float(value) for value in returns]), "daily_dates": list(c22.DEV_CALENDAR), "daily_returns": [float(value) for value in returns],
            "identity_error": 1e-14, "turnover": {"monthly_one_way_turnover": 4.0}, "turnover_annual": 48.0}


def _levels(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {tag: _level(rng.normal(0.0005, 0.01, c22.DEV_DAYS) * (0.5 if tag == "maker" else float(tag.strip("%")) / 0.08)) for tag in c24.LEVEL_TAGS}


def _fake_run() -> dict[str, Any]:
    return {
        "run_id": "p29_lgbm_b3_24h", "stage": ce.P29_STAGE, "smoke": False, "elapsed_sec": 1.0, "model": {"kind": "lgbm", "label": "B2 LightGBM", "n_features": 40},
        "data": {"source": c25.PANEL_TEXT}, "cost": {"order": list(c24.LEVEL_TAGS), "base_tag": cp.BASE_TAG},
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "n_folds": 21, "n_days": 1918},
        "runs": {group: {"levels": _levels(3 + index)} for index, group in enumerate(("g1", "g2", "g3"))},
    }


def _fake_cell() -> dict[str, Any]:
    return {
        "cell": CELL, "stage": ce.P29_STAGE, "track": ce.P29_TRACK, "kind": "cell", "path": "D", "mode": B3_MODE, "defillama_lag": 1, "stride": 1, "signal_mode": "cs_demean",
        "hold_hours": 24, "prediction_run": "p23_blend_base_v2_r1", "rules_source": ce.P29_RULES_CONFIG, "tier": {"entry": 0.002, "exit": 0.0004, "deadband": 0.03},
        "switches": {**dict.fromkeys(c22.P0_SWITCHES, True), "signal_mode": "cs_demean", "weight_state_mode": "mtm"},
        "rules": {"resize_fraction": 0.5, "regime_scale_mode": B3_MODE, "regime_defillama_lag": 1}, "regime": {"code": "R1_B3", "defillama_lag": 1},
        "window": {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00", "n_folds": 21, "n_days": 1918},
        "cost": {"levels": list(c24.LEVEL_TAGS), "base_tag": cp.BASE_TAG}, "groups": {group: {"levels": _levels(11 + index)} for index, group in enumerate(("g1", "g2", "g3"))},
    }


def test_check_ai_input29_accepts_the_run_and_the_cell_and_refuses_tampering(tree: dict[str, Any]) -> None:
    root, matrix = tree["root"], ce.p29_load_matrix(REPO_ROOT)
    folder = root / ce.P29_TRAIN_FOLDER / "p29_lgbm_b3_24h"
    summary = _fake_run()
    _write(folder / "summary.json", json.dumps(summary))
    _write(folder / "config_snapshot.yaml", yaml.safe_dump({"config": yaml.safe_load((AI_CONFIGS / "p29_lgbm_b3_24h.yaml").read_text(encoding="utf-8")), "resolved": {}}, allow_unicode=True, sort_keys=False))
    seals: list[dict[str, Any]] = []
    block = cp.check_ai_input29(root, "p29_lgbm_b3_24h", "run", "reports/indep_ai", matrix, seals)
    assert block["n_verified"] == 15 and block["identity"] == 1e-14 and block["n_features"] == 40 and block["tier"] == {"entry": 0.002, "exit": 0.0004, "deadband": 0.03}
    assert len(seals) == 1 and seals[0]["n_series"] == 15 and seals[0]["max_end"] == "2026-05-31"
    view = cp.ai_view29(summary, cp.BASE_TAG, root, None)
    assert view["groups"] == ["g1", "g2", "g3"] and view["ann_turnover"] == 48.0 and view["abs_corr_vs_t3"] is None and view["abs_corr_vs_regime_d"] is None and 0.0 < view["seed_range"]
    tampered = json.loads(json.dumps(summary))
    tampered["model"]["n_features"] = 36
    _write(folder / "summary.json", json.dumps(tampered))
    with pytest.raises(ValueError, match="特征维数"):
        cp.check_ai_input29(root, "p29_lgbm_b3_24h", "run", "reports/indep_ai", matrix, [])
    _write(folder / "summary.json", json.dumps(summary))
    snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    snapshot["config"]["window"]["batch2_feature_groups"] = ["pack_p", "pack_m"]
    _write(folder / "config_snapshot.yaml", yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False))
    with pytest.raises(ValueError, match="配置快照与登记不符"):
        cp.check_ai_input29(root, "p29_lgbm_b3_24h", "run", "reports/indep_ai", matrix, [])
    cell_dir = root / ce.P29_RUNS_DIR / CELL
    cell = _fake_cell()
    _write(cell_dir / "summary.json", json.dumps(cell))
    _write(cell_dir / "config_snapshot.yaml", yaml.safe_dump({"config": yaml.safe_load((REPO_ROOT / ce.P29_RULES_CONFIG).read_text(encoding="utf-8")), "resolved": {}}, allow_unicode=True, sort_keys=False))
    block = cp.check_ai_input29(root, CELL, "cell", ce.P29_RUNS_DIR, matrix, [])
    assert block["mode"] == B3_MODE and block["n_verified"] == 15 and block["tier"] == {"entry": 0.002, "exit": 0.0004, "deadband": 0.03}
    for mutate, message in (
        (lambda item: item["rules"].__setitem__("resize_fraction", 1.0), "D 路径"),
        (lambda item: item["regime"].__setitem__("code", "R0_DEF"), "R1_B3"),
        (lambda item: item.__setitem__("stage", "阶段二十八"), "阶段标注"),
    ):
        other = json.loads(json.dumps(cell))
        mutate(other)
        _write(cell_dir / "summary.json", json.dumps(other))
        with pytest.raises(ValueError, match=message):
            cp.check_ai_input29(root, CELL, "cell", ce.P29_RUNS_DIR, matrix, [])
    other = json.loads(json.dumps(cell))
    del other["groups"]["g1"]["levels"]["0.1500%"]  # 汇总的成本档登记 5 档、逐组只有 4 档：读档时即报错
    _write(cell_dir / "summary.json", json.dumps(other))
    with pytest.raises(KeyError):
        cp.check_ai_input29(root, CELL, "cell", ce.P29_RUNS_DIR, matrix, [])
    _write(cell_dir / "summary.json", json.dumps(cell))
    reference = {"groups": {group: {"levels": _levels(7 + index)} for index, group in enumerate(("g1", "g2", "g3"))}, "cost": {"levels": list(c24.LEVEL_TAGS)}, "window": {"end": "2026-05-31T23:00:00+00:00"}}
    _write(root / ce.P23_RUNS_DIR / cp.REGIME_D_RUN / "summary.json", json.dumps(reference))
    seals = []
    block = cp.regime_d29(root, seals)
    assert block["run"] == cp.REGIME_D_RUN == "p23_blend_best_regime_d" and block["identity"] == 1e-14 and len(seals) == 1
    assert set(block["daily"][cp.BASE_TAG]) == {"groups", "daily"} and set(block["views"]) == set(cp.JOINT_TAGS)
    other = root.parent / "no_reference"
    shutil.copytree(root, other, dirs_exist_ok=True)
    (other / ce.P23_RUNS_DIR / cp.REGIME_D_RUN / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="缺少参照"):
        cp.regime_d29(other, [])


# ======================================================================================
# 五、编排冒烟：规则腿三个杠铃开关全开 → regime_overlay 登记进汇总与快照；全关时没有这个键
# ======================================================================================
@pytest.mark.slow
def test_smoke_runs_the_barbell_switches_end_to_end_and_registers_the_overlay(tmp_path: Path) -> None:
    base = redirected(JOINT_CONFIGS / "p24_q_regd_10_net.yaml", tmp_path)
    off = qd.run_phase12a_quad(copy.deepcopy(base), smoke=True, run_id="p29_unit_off", console=ov.make_quiet_console())
    assert "regime_overlay" not in off and off["stage"] == qd.STAGE_P29  # 全关：汇总没有这个键（运行名前缀仍标阶段二十九）
    off_snapshot = yaml.safe_load((tmp_path / "outputs" / "p29_unit_off" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert not {"cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard"} & set(off_snapshot["resolved"]["portfolio"])
    on_cfg = {**copy.deepcopy(base), "portfolio": {**base["portfolio"], **SWITCHES, "tradfi_guard": True}}
    on = qd.run_phase12a_quad(on_cfg, smoke=True, run_id="p29_unit_barbell", console=ov.make_quiet_console())
    assert on["smoke"] and on["stage"] == qd.STAGE_P29 and set(on["units"]) == {"g1", "g2", "g3"}
    block = on["regime_overlay"]
    assert block["mode"] == "off" and block["code"] is None and set(block["targets"]) == {"cta", "oi"}  # 外部体制乘数关着，只有三个杠铃开关
    assert set(block["barbell"]) == {"cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard", "n_blocked_zero"}
    assert block["barbell"]["oi_dvol_gate_min_pct"]["threshold"] == 0.33 and block["barbell"]["tradfi_guard"]["pillars"] == ["cta", "oi"]
    assert block["barbell"]["cta_inverse_r_scale"]["window"]["n_hours"] > 0 and set(block["n_scaled_entries"]) == {"cta", "oi"}
    assert block["batch3_panel"] is not None and block["batch3_panel"]["source"] == "synthetic"  # TradFi 防御读 Batch 3 宏面板（冒烟：合成）
    snapshot = yaml.safe_load((tmp_path / "outputs" / "p29_unit_barbell" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    portfolio = snapshot["resolved"]["portfolio"]
    assert portfolio["cta_inverse_r_scale"] is True and portfolio["oi_dvol_gate_min_pct"] == 0.33 and portfolio["tradfi_guard"] is True
    assert portfolio["s_vol_source"] == base["portfolio"]["s_vol_source"] and "regime_scale_mode" not in portfolio
    assert snapshot["config"]["portfolio"] == {**base["portfolio"], **SWITCHES, "tradfi_guard": True}
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    for unit in on["units"]:
        for level in on["groups"][unit]["levels"].values():
            assert level["account"]["max_attribution_error"] <= c24.IDENTITY_TOL and level["account"]["netting_identity_error"] <= qp.NETTING_TOL


# ======================================================================================
# 六、落盘复现（只在全量档运行）
# ======================================================================================
def _skip_unless_landed(relative: str) -> Any:
    return pytest.mark.skipif(not (REPO_ROOT / relative).exists(), reason=f"本机没有入库的 {relative}")


@pytest.mark.historical
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.Q3_BARBELL}/summary.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_track4_plan_matches_the_three_triggers_and_every_landed_run_passes_the_registration_check(production_rule_sources: Any) -> None:
    state = cp.plan_state29(REPO_ROOT)
    assert state["trigger"] == {"macro_best": None, "barbell_best": "p29_t3_barbell_both", "AI29_best": None}  # K_MACRO29 / K_AI29 不过线、K_BARBELL29 过线
    assert state["plan"] == [cp.Q3_BARBELL, cp.Q3_MK, cp.Q3_5Y] and sorted(state["plan"]) == state["landed"] and state["stale"] == []
    assert state["classic"] == [cp.Q3_BARBELL] and state["best"] == cp.Q3_BARBELL and state["sharpes"] == {cp.Q3_BARBELL: state["sharpes"][cp.Q3_BARBELL]}
    assert all(state["status"][name] == "landed" for name in state["plan"]) and all(state["status"][name] == "not_triggered" for name in (cp.Q3_MACRO, cp.Q3_R1B3, cp.Q3_FULL))
    specs = cp.joint_specs29(REPO_ROOT, state)
    assert set(specs) == set(state["landed"])
    seals: list[dict[str, Any]] = []
    for run_id in state["landed"]:
        summary = json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        block = cp.check_joint_run29(REPO_ROOT, run_id, specs[run_id], summary, seals)
        assert block["n_verified"] == 15 and block["identity"] <= c24.IDENTITY_TOL and block["spot_collateral_ratio"] == 0.0 and block["netting"] and block["window"] in ("recent", "five_year")
        assert block["budget"] == "1.00x" and block["regime"] == "defensive" and block["resize"] == 0.5 and block["barbell"] == SWITCHES
        assert block["maker"] == (qp.BAR_TOUCH if run_id != cp.Q3_BARBELL else qp.MAKER_IDEAL)
    assert len(seals) == len(state["landed"]) and {item["n_series"] for item in seals} == {15}


@pytest.mark.historical
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.Q3_BARBELL}/summary.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_phase29_joint_run_check_refuses_a_tampered_run(tmp_path: Path, production_rule_sources: Any) -> None:
    state = cp.plan_state29(REPO_ROOT)
    spec = cp.joint_specs29(REPO_ROOT, state)[cp.Q3_BARBELL]
    folder = Path(cp.JOINT_DIR) / cp.Q3_BARBELL
    shutil.copytree(REPO_ROOT / folder, tmp_path / folder)
    summary_path = tmp_path / folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert cp.check_joint_run29(tmp_path, cp.Q3_BARBELL, spec, summary, [])["barbell"] == SWITCHES
    snapshot_path = tmp_path / folder / "config_snapshot.yaml"
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    for mutate_summary, mutate_snapshot, message in (
        (lambda item: item["ai"]["trading"].__setitem__("entry_thresh", 0.0053), None, "AI 执行档"),
        (lambda item: item["regime_overlay"]["barbell"].pop("oi_dvol_gate_min_pct"), None, "regime_overlay.barbell 开关"),
        (lambda item: item.pop("regime_overlay"), None, "没有登记任何杠铃开关|regime_overlay 登记块"),
        (None, lambda item: item["config"]["ai"]["trading"].__setitem__("resize_fraction", 1.0), "不逐键相同"),
        (None, lambda item: item["resolved"]["portfolio"].__setitem__("cta_inverse_r_scale", False), "resolved.portfolio"),
    ):
        current = json.loads((REPO_ROOT / folder / "summary.json").read_text(encoding="utf-8"))
        if mutate_summary is not None:
            mutate_summary(current)
        summary_path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        current_snapshot = yaml.safe_load((REPO_ROOT / folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        if mutate_snapshot is not None:
            mutate_snapshot(current_snapshot)
        snapshot_path.write_text(yaml.safe_dump(current_snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            cp.check_joint_run29(tmp_path, cp.Q3_BARBELL, spec, json.loads(summary_path.read_text(encoding="utf-8")), [])
    assert snapshot["resolved"]["portfolio"]["oi_dvol_gate_min_pct"] == 0.33


@pytest.mark.historical
@_skip_unless_landed(f"{cp.OUT_DIR}/comparison.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p29_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p29_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
    assert_gfm_tables(built["markdown"])  # 每张表在 GFM 里都渲染成表：表头没有未转义的竖线、表前有空行
    for relative in (f"{cp.MACRO_OUT}/trigger.md", f"{cp.BARBELL_OUT}/trigger.md", f"{cp.AI29_OUT}/{ce.P29_TRIGGER_FILE}".removesuffix(".json") + ".md"):
        assert_gfm_tables((REPO_ROOT / relative).read_text(encoding="utf-8"))
    from scripts import compare_phase29 as entry

    lines = entry.summary_text(built["data"])
    assert len(lines) == 4 and lines[0].startswith("K_MACRO29 过线 0 / 4") and "K_BARBELL29 过线 2 / 4" in lines[0] and "K_AI29 六项全过 0 / 3" in lines[0]
    assert lines[3].startswith(f"容量审计对象 `{landed['decisions']['capacity']['run_id']}`")
    capacity = json.loads((REPO_ROOT / cp.OUT_DIR / "capacity_audit.json").read_text(encoding="utf-8"))
    assert capacity["run_id"] == landed["decisions"]["capacity"]["run_id"] and capacity["basis"] == landed["decisions"]["capacity"]["basis"]
