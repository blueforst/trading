"""阶段二十三：横向对比模块与入口的测试（docs/PHASE23_REGISTER.md 第 5 ~ 7 节、口径 K6 / K7 / K11 / K13）。

覆盖：
1. 模块登记：代号 ↔ 运行名、必跑 / 条件融合、K6 / K7 常数与观察目标照录矩阵与登记、阶段隔离（不导入其他分支、字符串常量里没有 outputs 路径）、
   模块集合锁与 ``__all__``、DSR 的阶段标签；
2. 纯函数：K6 三式判定与胜出模式、K7 触发与融合两侧的选择、应有融合场清单、Track 1 / 2 对照的权重、衰减审计摘要、规则参照的转换；
3. 伪造入库树上的整份报告（叠在阶段二十二的合成树上：Track 0 的 11 格、九场运行、四场融合、Track 1 / 2 的叠加格与 Regime 叠加格、衰减审计）：
   首页四问、K6 / K7 判定、配对区间、G2 六项两套参照、第七项观察门槛、叠加格事实、封存核验、--plan；
4. 拒绝路径（缺料 / 篡改 / 落盘与触发判定不一致 / 落盘状态不是 completed）、入口、Gate 记录器的复用（K13）、落盘复现。
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import test_phase20_compare as T20C
import test_phase21_grad_balance as T21
import test_phase22_compare as T22
import yaml
from landed_paths import needs_rule_sources
from test_phase22_fix_gate1 import VALID as GATE1_RECORD
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
import test_phase9_indep_ai as T9
import test_phase10_ai_r15 as T10
import src.indep_ai as src_indep_ai

import scripts.compare_phase23 as entry23
from scripts import compare_phase22 as entry22
from scripts.compare_phase23 import LABELS, QUESTIONS
from scripts.compare_phase23 import main as cli23
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import batch2_features as b2f
from src.indep_ai import cells as ce
from src.indep_ai import compare_p23 as cp
from src.indep_ai import dsr
from src.indep_ai import pipeline as ai
from src.indep_ai.compare_p9 import AI_DIR, DETAILS_DIR
from src.indep_ai.report import jsonable

GROUPS, TAG, FACTORS = T20C.GROUPS, T20C.TAG, T20C.FACTORS
N_DAYS, DATES = T20C.N_DAYS, T20C.DATES
FIXED, SMALL_BOOT = T20C.FIXED, dict(T20C.SMALL_BOOT)
MATRIX = cp.load_matrix(REPO_ROOT)
PANEL_DIR = Path(b2f.LOCAL_ROOT) / b2f.PANEL_SUBDIR  # 伪造树里也有自己的 Batch 2 面板目录：身份按同一套算法从两份小文件算出
PANEL_BYTES = (b"fixture: per-symbol Batch 2 panel", b"fixture: market Batch 2 panel")
PANEL = {name: {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)} for name, payload in zip((b2f.PER_SYMBOL_FILE, b2f.MARKET_FILE), PANEL_BYTES, strict=True)}
# 新合成的代码 → (全期净夏普, 每组递增 = 极差的一半, 年化单边换手, 近 10 折净夏普)
SPEC23: dict[str, tuple[float, float, float, float]] = {
    "L0_v2": (1.25, 0.10, 60.0, 1.40), "L_P": (1.28, 0.09, 58.0, 1.50), "L_PM": (1.55, 0.12, 55.0, 1.70),
    "M0_v2": (1.20, 0.20, 85.0, 1.30), "M_P": (1.30, 0.15, 84.0, 1.45), "M_PM": (1.22, 0.18, 86.0, 1.40),
    "M0_v2_R2": (1.24, 0.18, 85.0, 1.33), "M_P_R2": (1.26, 0.16, 84.0, 1.40), "M_PM_R2": (1.30, 0.14, 86.0, 1.50),
    "BL_28_R1": (1.45, 0.05, 70.0, 1.60), "BL_28_R2": (1.40, 0.10, 70.0, 1.58),
    "BL_B2_R1": (1.75, 0.10, 66.0, 1.85), "BL_B2_R2": (1.60, 0.12, 66.0, 1.80),
}
# Track 0：基准格取三个锚点在合成树里的读数；Regime 格 = 基准 + 模式增量（DEF 三锚点全正 → K6 放行；SYM 全负 → 不放行）
BASE23: dict[str, tuple[float, float, float, float]] = {"g2": T20C.SPEC["G2-0-new"], "d_g3f3": T21.SPEC21["G3F3-db06"], "r2": T22.SPEC22["R2-db03"]}
DEF_DELTA, SYM_DELTA = {"g2": 0.15, "d_g3f3": 0.18, "r2": 0.12}, {"g2": -0.05, "d_g3f3": -0.04, "r2": -0.06}
BLENDS23: dict[str, str] = {**cp.MANDATORY_BLENDS, **cp.B2_BLENDS}  # K7 触发后的四场
SIDES23: dict[str, tuple[str, str]] = {  # 代号 → (左侧 A, 右侧 B)：必跑两场照录矩阵，条件触发的两场 = 达标家族的最佳版本
    **{code: cp.BLEND_SIDE_OF[run_id] for code, run_id in cp.MANDATORY_BLENDS.items()},
    "BL_B2_R1": ("p23_lgbm_pm", "p23_mlp_p"), "BL_B2_R2": ("p23_lgbm_pm", "p23_mlp_p_r2"),
}
WINNER23 = "p23_blend_b2_r1"  # 已跑融合里主评估全期净夏普最高的一场 → Regime 叠加在它上面
# 已在阶段二十 ~ 二十二合成树里的参照：G2-0-registered 0.963 / 极差 0.274，G2-0-new 1.162 / 极差 0.124
REVIEW_REGISTERED_1 = ["L_P", "L_PM"]
REVIEW_NEW_BASELINE_1: list[str] = []
REVIEW_REGISTERED_2 = ["BL_28_R1", "BL_28_R2", "BL_B2_R1", "BL_B2_R2", "REGIME_A", "REGIME_D"]
REVIEW_NEW_BASELINE_2 = ["BL_28_R1"]  # 极差 0.10 < 0.124：双参照都过 → 只写入复核提名名单
WATCH = {"observed": True, "complete": True, "coverage": {"hours_total": 46032, "hours_observed": 46032, "hours_skipped": 0}, "hours": 12, "hours_net": 10,
         "hours_gross": 2, "longest_hours": 4, "max_excess": 0.0125, "max_abs_net": 0.21, "max_gross": 1.004, "by_reason": {"old_position_over": 10, "new_fill_over": 2}}
NAV = REPO_ROOT / DETAILS_DIR / cp.RULE_RUN / "daily_nav.csv"
needs_t3_nav = pytest.mark.skipif(not NAV.exists(), reason="本机没有 p23_ref_t3_dev 的本地逐日净值（合成树照搬登记册里的三件文件）")


# ======================================================================================
# 一、模块登记与纯函数
# ======================================================================================
def test_compare_p23_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p23.py"
    script = REPO_ROOT / "scripts" / "compare_phase23.py"
    assert module.exists() and script.exists() and "compare_p23" in src_indep_ai.__all__ and "compare_p23" in src_indep_ai.__dict__
    assert "compare_p23.py" in T9.INDEP_MODULES and "compare_p23.py" in T10.INDEP_MODULES
    assert src_roots(imported_modules(module)) <= T20C.SHARED | {"src.indep_ai"}
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in T9.string_constants(module) if token in text})
    assert not hits, f"compare_p23.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert cp.OUT_DIR == ce.P23_OUT_DIR == "reports/indep_ai/phase23_orthogonal_alpha" and cp.RUNS_DIR == ce.P23_RUNS_DIR == f"{cp.OUT_DIR}/runs"
    assert cp.REPORT == "comparison" and cp.DECAY_REPORT == "regime_decay_audit" and cp.STAGE.startswith("阶段二十三")
    assert len(QUESTIONS) == len(LABELS) == 4 and QUESTIONS == ("regime", "features", "blend", "review")
    assert tuple(cp.p23_answers.__code__.co_varnames[:1]) == ("data",) and tuple(cp.p23_decisions.__code__.co_varnames[:1]) == ("data",)
    assert dsr.phase_of("p23_lgbm_base_v2") == "阶段二十三" and ("p23_", "阶段二十三") in dsr.PHASES and dsr.PHASES[dsr.PHASES.index(("p23_", "阶段二十三")) + 1 :] == (("p24_", "阶段二十四"), ("p25_", "阶段二十五"), ("p26_", "阶段二十六"), ("p27_", "阶段二十七"), ("p28_", "阶段二十八"), ("p29_", "阶段二十九"), ("p30_", "阶段三十"), ("p32_", "阶段三十二"), ("p33_", "阶段三十三"), ("p34_", "阶段三十四")) and cp.POOL_UNTIL == "阶段二十三"  # 阶段二十九 Step 0 在尾部追加了 p29_；阶段三十 Step 0 追加 p30_；阶段三十二 Step 0 追加 p32_（阶段三十一没有前缀 p31_ 的运行目录）；阶段三十三 Step 0 追加 p33_；阶段三十四 Step 0 追加 p34_


def test_module_registers_the_runs_the_blends_and_the_gates_verbatim() -> None:
    families = MATRIX["track1_orthogonal_feature_expansion"]["families"]
    lgbm = {str(run["code"]): str(run["run_id"]) for run in families["lgbm"]["runs"]}
    mlp = {str(run["code"]): (str(run["run_id"]), str(run["alt_code"]), str(run["alt_run_id"])) for run in families["mlp_six_phase"]["runs"]}
    assert cp.LGBM_RUNS == lgbm and {code: (cp.MLP_RUNS[code], alt, cp.MLP_ALT_RUNS[alt]) for code, (_, alt, alt_run) in mlp.items()} == mlp
    assert set(cp.ALL_RUNS) == {*cp.TRAINING_RUNS, *cp.MLP_ALT_RUNS} and cp.CODE_OF_RUN[cp.LGBM_RUNS["L_PM"]] == "L_PM" and cp.R2_OF["M_P_R2"] == "M_P"
    track2 = MATRIX["track2_heterogeneous_prediction_blend"]
    mandatory = {str(cell["code"]): str(cell["run_id"]) for cell in track2["mandatory_cells"]}
    assert cp.MANDATORY_BLENDS == mandatory
    assert cp.BLEND_SIDE_OF == {str(cell["run_id"]): (str(cell["left"]), str(cell["right"])) for cell in track2["mandatory_cells"]}
    assert set(cp.B2_BLENDS.values()) == set(track2["conditional_cells"]["batch2_blend"]["runs"]) == {"p23_blend_b2_r1", "p23_blend_b2_r2"}
    assert track2["conditional_cells"]["regime_overlay"]["runs"] == [cp.REGIME_RUN] == [ce.P23_REGIME_OVERLAY_RUN]
    assert cp.REGIME_CELLS == ("p23_blend_best_regime_a", "p23_blend_best_regime_d") and cp.REGIME_CODES == {"p23_blend_best_regime_a": "REGIME_A", "p23_blend_best_regime_d": "REGIME_D"}
    assert cp.K6 == {"min_positive_anchors": 2, "stress_collapse_tol": 0.10, "mean_gain_min": 0.02, "upper_bound_min": 0.10} and cp.K7_RECENT_MIN == 0.80
    targets = MATRIX["evaluation"]["observation_targets"]
    assert cp.OBS == {"reject_notional_max": float(targets["constrained_1000u_reject_notional_max"]), "constrained_drawdown_max": 0.10, "neff_baseline": float(targets["neff_breakout_baseline"])}
    assert cp.OBS == {"reject_notional_max": 0.01, "constrained_drawdown_max": 0.10, "neff_baseline": 2.78}  # 回撤容差借用规格书对 1,000 U 稳健性的 0.10
    assert cp.PHASE_FLOOR_TARGET == float(targets["phase_floor_min"]) == 0.90 and cp.DSR_PASS == float(targets["dsr_n_eff_min"]) == 0.95
    assert cp.IDENTITY_TOL == float(MATRIX["evaluation"]["thresholds"]["identity_error_max"]) == 1e-9
    assert cp.TIER_DB03 == tuple(float(MATRIX["common_execution_baseline"]["tier_db03"][key]) for key in ("entry_thresh", "exit_thresh", "rebalance_deadband"))
    assert cp.TIER_DB03 == (0.002, 0.0004, 0.03) and cp.BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.9}
    assert cp.RULE_RUN == cp.c9.P23_RULE_RUN == "p23_ref_t3_dev" == MATRIX["evaluation"]["g2_references"]["t3_dev_reference"]
    assert cp.REF_RUNS == {"G2-0-new": "p18_or_g2_0"} and cp.REGISTERED_RUN == MATRIX["evaluation"]["g2_references"]["registered"] == "p13a_base"
    assert cp.LEGACY_RUNS == {"R1-db03": "p22_r1_six", "R2-db03": "p22_r2_six"}
    assert cp.TRACK1_CANDIDATES == ("L_P", "L_PM", "M_P", "M_PM") and cp.TRACK1_R2_VIEW == ("M_P_R2", "M_PM_R2")
    assert cp.FAMILIES == {"lgbm": {"base": "L0_v2", "candidates": ("L_P", "L_PM")}, "mlp": {"base": "M0_v2", "candidates": ("M_P", "M_PM")}}
    assert cp.FAMILIES_R2 == {"mlp": {"base": "M0_v2_R2", "candidates": ("M_P_R2", "M_PM_R2")}}
    for run_id in (*cp.ALL_RUNS.values(), *cp.MANDATORY_BLENDS.values()):  # 每一场登记的配置都在
        assert (REPO_ROOT / "configs/indep_ai" / f"{run_id}.yaml").exists(), run_id
    landed_b2 = all((REPO_ROOT / AI_DIR / run_id / "summary.json").exists() for run_id in cp.B2_BLENDS.values())  # 条件触发的融合场：触发并跑完才有配置
    configs = {path.stem for path in (REPO_ROOT / "configs/indep_ai").glob("p23_*.yaml")}
    assert configs == {*cp.ALL_RUNS.values(), *cp.MANDATORY_BLENDS.values(), *(cp.B2_BLENDS.values() if landed_b2 else ())}  # 没有登记之外的 p23 配置


def test_contrasts_are_the_registered_pairs_with_the_registered_weights() -> None:
    contrasts = cp.track1_contrasts()
    assert len(contrasts) == 13 and list(contrasts)[:3] == ["Pack P − Base_v2（LGBM）", "Pack PM − Base_v2（LGBM）", "Pack PM − Pack P（LGBM）"]
    assert contrasts["Pack P − Base_v2（LGBM）"] == {"L_P": 1.0, "L0_v2": -1.0}  # 权重按代号（视图的键），不按运行名
    assert contrasts["Pack PM − Base_v2（MLP R1）"] == {"M_PM": 1.0, "M0_v2": -1.0} and contrasts["Pack PM − Pack P（MLP R2）"] == {"M_PM_R2": 1.0, "M_P_R2": -1.0}
    assert contrasts["strict_v2 − legacy：L0_v2 − G2-0-new"] == {"L0_v2": 1.0, "G2-0-new": -1.0}
    assert contrasts["strict_v2 − legacy：M0_v2 − R1-db03"] == {"M0_v2": 1.0, "R1-db03": -1.0}
    assert contrasts["strict_v2 − legacy：M0_v2_R2 − R2-db03"] == {"M0_v2_R2": 1.0, "R2-db03": -1.0}
    assert contrasts["strict_v2 − legacy：L0_v2 − p13a_base"] == {"L0_v2": 1.0, cp.REGISTERED: -1.0}
    assert set().union(*[set(weights) for weights in contrasts.values()]) == {*cp.ALL_RUNS, "G2-0-new", *cp.LEGACY_RUNS, cp.REGISTERED}
    track0 = cp.track0_contrasts()
    assert len(track0) == 8 and track0["R0_DEF − Base（G2-0-new）"] == {"p23_r0_def_g2": 1.0, "p23_r0_base_g2": -1.0}  # 对照名用锚点代号，权重是格名
    assert track0["R0_SYM − Base（R2-db03）"] == {"p23_r0_sym_r2": 1.0, "p23_r0_base_r2": -1.0}
    assert track0["T−2 − T−1（D-G3F3，R0_SYM）"] == {"p23_r0_sym_d_g3f3_t2": 1.0, "p23_r0_sym_d_g3f3": -1.0}
    blends = {**cp.MANDATORY_BLENDS, **cp.B2_BLENDS}
    track2 = cp.track2_contrasts(blends, SIDES23, {"blend": WINNER23, "blend_code": "BL_B2_R1"})
    assert len(track2) == 16 and track2["Blend − LGBM（BL_B2_R2）"] == {"BL_B2_R2": 1.0, "L_PM": -1.0}
    assert track2["Blend − MLP（BL_B2_R2）"] == {"BL_B2_R2": 1.0, "M_P_R2": -1.0} and track2["Blend_D − Blend_A（BL_28_R1）"] == {"p23_d_blend_base_v2_r1": 1.0, "BL_28_R1": -1.0}
    assert track2["Blend_B2 − Blend_28d（R1）"] == {"BL_B2_R1": 1.0, "BL_28_R1": -1.0}
    assert track2["Regime_A − Blend_A（胜出融合）"] == {"p23_blend_best_regime_a": 1.0, "BL_B2_R1": -1.0}
    assert track2["Regime_D − Blend_D（胜出融合）"] == {"p23_blend_best_regime_d": 1.0, "p23_d_blend_b2_r1": -1.0}
    mandatory = cp.track2_contrasts(cp.MANDATORY_BLENDS, SIDES23, None)  # 没触发：只有必跑两场的 6 个对照
    assert len(mandatory) == 6 and list(mandatory)[-1] == "Blend_D − Blend_A（BL_28_R2）" and mandatory["Blend − MLP（BL_28_R2）"] == {"BL_28_R2": 1.0, "M0_v2_R2": -1.0}


def _boot(low: float, high: float, *, zero: bool = False) -> dict[str, Any]:
    point = 0.0 if zero else 0.5 * (low + high)
    return {"weights": {}, "full": {"sharpe": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not zero},
                                    "total_return": {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not zero}},
            "recent": {"sharpe": {"point": point, "ci_low": low, "ci_high": high}, "total_return": {"point": point, "ci_low": low, "ci_high": high}},
            "stable": {"label": "证据不足（区间跨 0）", "code": "insufficient", "stable": False, "regression": False}}


def test_k6_judges_each_mode_on_three_formulas_and_picks_the_larger_mean_gain() -> None:
    rows = [
        {"anchor": "g2", "delta_def": 0.10, "delta_sym": 0.30, "delta_stress_def": 0.00, "delta_stress_sym": -0.20},
        {"anchor": "d_g3f3", "delta_def": 0.20, "delta_sym": 0.10, "delta_stress_def": 0.05, "delta_stress_sym": 0.00},
        {"anchor": "r2", "delta_def": -0.05, "delta_sym": 0.20, "delta_stress_def": -0.02, "delta_stress_sym": 0.00},
    ]
    boot = {f"R0_DEF − Base（{row['anchor']}）": _boot(-0.2, 0.4) for row in rows}
    boot.update({f"R0_SYM − Base（{row['anchor']}）": _boot(-0.2, 0.4) for row in rows})
    boot.update({f"T−2 − T−1（D-G3F3，{name}）": _boot(-0.1, 0.1, zero=True) for name in ("R0_DEF", "R0_SYM")})
    verdict = cp.k6_verdict(rows, boot)
    assert verdict["modes"]["R0_DEF"]["a"] is True and verdict["modes"]["R0_DEF"]["b"] is True and verdict["modes"]["R0_DEF"]["c"] is True
    assert verdict["modes"]["R0_DEF"]["n_positive_anchors"] == 2 and verdict["modes"]["R0_DEF"]["mean_gain"] == pytest.approx(0.25 / 3)
    assert verdict["modes"]["R0_DEF"]["stress_deltas"] == [0.0, 0.05, -0.02] and verdict["modes"]["R0_DEF"]["upper_bounds"] == [0.4, 0.4, 0.4]
    assert verdict["modes"]["R0_SYM"]["a"] is True and verdict["modes"]["R0_SYM"]["b"] is False and verdict["modes"]["R0_SYM"]["passed"] is False  # (b) 坍塌
    assert verdict["passed_modes"] == ["R0_DEF"] and verdict["winner"] == "R0_DEF" and verdict["promoted"] is True
    assert verdict["stop_rule"] == {"all_cross_zero": False, "median_gain": pytest.approx(0.1), "hit": False}  # 六个点估计都是 _boot 的 0.1
    for name in ("R0_DEF", "R0_SYM"):  # (c)：区间上界门槛（没有锚点的上界 > +0.10）与均值门槛（三锚点均值 ≤ +0.02）各自单独卡住
        capped = copy.deepcopy(boot)
        for row in rows:
            capped[f"{name} − Base（{row['anchor']}）"]["full"]["sharpe"]["ci_high"] = 0.10
        assert cp.k6_verdict(rows, capped)["modes"][name]["c"] is False
        assert cp.k6_verdict([{**row, "delta_def": 0.01, "delta_sym": 0.01} for row in rows], boot)["modes"][name]["c"] is False
    collapsed = copy.deepcopy(rows)  # (a)：正的锚点不足 2 个
    collapsed[0]["delta_def"] = -0.1
    assert cp.k6_verdict(collapsed, boot)["modes"]["R0_DEF"]["a"] is False and cp.k6_verdict(collapsed, boot)["winner"] is None
    both = copy.deepcopy(rows)
    for row in both:
        row["delta_sym"], row["delta_stress_sym"] = row["delta_sym"] + 0.5, 0.2  # SYM 三锚点都转正、压力档不坍塌 → 也放行，且均值更大
    verdict = cp.k6_verdict(both, boot)
    assert verdict["passed_modes"] == ["R0_DEF", "R0_SYM"] and verdict["winner"] == "R0_SYM"
    flat = copy.deepcopy(boot)  # 停止判据：六个配对区间全部跨 0 且中位增量 ≤ 0
    for name, entry in flat.items():
        if "− Base" in name:
            entry["full"]["sharpe"].update(point=-0.01, ci_low=-0.1, ci_high=0.1, excludes_zero=False)
    negative = cp.k6_verdict([{**row, "delta_def": -0.01, "delta_sym": -0.02} for row in rows], flat)
    assert negative["stop_rule"] == {"all_cross_zero": True, "median_gain": pytest.approx(-0.01), "hit": True} and negative["promoted"] is False


def _views(**sharpes: Any) -> dict[str, dict[str, Any]]:
    """九场的最小视图（全期 / 近 10 折净夏普）；关键字参数覆盖个别场次（数 = 全期净夏普，二元组 = (全期, 近 10 折)）。"""
    out = {code: {"sharpe": SPEC23[code][0], "recent_sharpe": SPEC23[code][3]} for code in cp.ALL_RUNS}
    for code, value in sharpes.items():
        out[code] = {"sharpe": value[0], "recent_sharpe": value[1]} if isinstance(value, tuple) else {**out[code], "sharpe": value}
    return out


def test_k7_decide_selects_the_best_qualified_version_per_family_and_lists_the_expected_blends() -> None:
    promoted = {"promoted": True, "winner": "R0_DEF"}
    decision = cp.decide(promoted, _views())
    k7 = decision["k7"]
    assert k7["triggered"] is True and (k7["left"], k7["right"]) == ("L_PM", "M_P")
    assert k7["families"]["lgbm"]["best"] == "L_PM" and k7["families"]["lgbm"]["gain"] == pytest.approx(0.30) and k7["families"]["mlp"]["recent"] == pytest.approx(1.45)
    assert decision["k7_r2"]["families"]["mlp"]["best"] == "M_PM_R2" and decision["k7_r2"]["triggered"] is True  # R2 视图只披露
    assert decision["blends"] == BLENDS23 and decision["sides"] == SIDES23 and decision["regime"] == {"triggered": True, "code": "R0_DEF", "mode": "defensive"}
    # 两家族都不达标：不触发、不补跑，只剩必跑两场
    off = cp.decide({"promoted": False, "winner": None}, _views(**{"L_P": 1.20, "L_PM": 1.10, "M_P": 1.15, "M_PM": 1.05}))
    assert off["k7"]["triggered"] is False and off["k7"]["left"] == "L0_v2" and off["k7"]["right"] == "M0_v2" and off["regime"]["mode"] is None
    assert off["blends"] == cp.MANDATORY_BLENDS and off["sides"] == {code: SIDES23[code] for code in cp.MANDATORY_BLENDS} and off["regime"]["triggered"] is False
    # 只有 LGBM 家族达标：右侧退回 28 维基线（R1 用主预测、R2 用并行选轮预测）
    left_only = cp.decide(promoted, _views(**{"M_P": 1.15, "M_PM": 1.10}))
    assert left_only["k7"]["triggered"] is True and (left_only["k7"]["left"], left_only["k7"]["right"]) == ("L_PM", "M0_v2")
    assert left_only["sides"]["BL_B2_R1"] == ("p23_lgbm_pm", "p23_mlp_base_v2") and left_only["sides"]["BL_B2_R2"] == ("p23_lgbm_pm", "p23_mlp_base_v2_r2")
    # ΔSharpe > 0 但近 10 折 < 0.80：不达标（取最高的一场判断）
    weak = cp.decide(promoted, _views(**{"M_P": (1.30, 0.70), "M_PM": 1.22}))  # type: ignore[dict-item]
    assert weak["k7"]["families"]["mlp"]["qualified"] is False and weak["k7"]["right"] == "M0_v2"
    with pytest.raises(KeyError):
        cp.decide(promoted, {"L0_v2": {"sharpe": 1.0, "recent_sharpe": 1.0}})


def test_decay_summary_and_rule_reference_convert_the_landed_documents() -> None:
    audit = _decay_document()
    summary = cp.decay_summary(audit)
    assert summary["score"]["spearman"] == pytest.approx(0.74) and set(summary["multipliers"]) == {"defensive", "symmetric"}
    realized = summary["realized"]["g2"]["g1"]
    assert realized["causal"] == pytest.approx(2.4) and realized["fullsample"] == pytest.approx(3.08) and realized["gap"] == pytest.approx(0.68)
    assert realized["causal_low_high"] == [0.05, 2.45] and realized["fullsample_low_high"] == [-0.46, 2.62] and set(summary["realized"]) == {"g2", "d_g3f3", "r2"}
    assert [item["name"] for item in summary["indicators"]] == [name for name, _ in b2f.REGIME_INDICATORS]
    assert [item["name"] for item in summary["indicators"]] == [name for name, _ in b2f.REGIME_INDICATORS]


def test_rule_reference_converts_the_dev_window_source_like_phase_19(monkeypatch: pytest.MonkeyPatch) -> None:
    """与 compare_p19.rule_reference 同一个转换（逐日净值 → 逐日收益），只是显式点名纯开发窗的 p23_ref_t3_dev；来源不合规照旧返回 (None, 证据)。"""
    calls: list[str] = []

    def load(root: Path, run_id: str | None = None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        calls.append(str(run_id))
        if run_id != cp.RULE_RUN:
            return None, {"status": "sealed", "reason": "越出开发窗", "label": "T3 相关性缺证（无合规开发窗产物）", "source": None}
        return {"daily": {"dates": DATES[:4], "nav": [1.0, 1.01, 1.0098, 1.02]}, "daily_source": "fixture.csv"}, {"status": "ok", "reason": "", "label": None, "source": "x"}

    monkeypatch.setattr(cp.c9, "rule_reference", load)
    series, evidence = cp.rule_reference(REPO_ROOT)
    assert calls == [cp.RULE_RUN] and evidence["status"] == "ok"
    assert series["dates"] == DATES[1:4] and series["source"] == "fixture.csv"
    assert series["returns"] == pytest.approx([0.01, 1.0098 / 1.01 - 1.0, 1.02 / 1.0098 - 1.0])
    monkeypatch.setattr(cp.c9, "rule_reference", lambda root, run_id=None: ({"daily": None, "daily_source": None}, {"status": "missing", "reason": "本地逐日净值不在", "label": "缺", "source": None}))
    assert cp.rule_reference(REPO_ROOT) == (None, {"status": "missing", "reason": "本地逐日净值不在", "label": "缺", "source": None})


# ======================================================================================
# 二、合成入库树：Track 0 的 11 格、九场运行、四场融合、Track 1 / 2 的叠加格（叠在阶段二十二的合成树上）
# ======================================================================================
def _shift(spec: tuple[float, float, float, float], delta: float, *, turnover: float | None = None, recent: float | None = None) -> tuple[float, float, float, float]:
    return spec[0] + delta, spec[1], spec[2] if turnover is None else turnover, spec[3] + delta if recent is None else recent


def _spec23(cell: ce.Cell23) -> tuple[float, float, float, float]:
    """一个格的合成读数：Regime 格 = 同锚点基准格 + 模式增量（T−2 再减一点）；D 路径 = 主评估 − 0.05；受限格 = 同路径连续数量 − 0.05。"""
    if cell.kind == "regime":
        spec = BASE23[cell.anchor]
        if cell.mode == b2f.REGIME_OFF:
            return spec
        spec = _shift(spec, (DEF_DELTA if cell.mode == b2f.REGIME_DEFENSIVE else SYM_DELTA)[cell.anchor], turnover=spec[2] - 3.0)
        return _shift(spec, -0.03, turnover=spec[2]) if cell.defillama_lag == 2 else spec
    if cell.id in cp.REGIME_CELLS:
        spec = SPEC23["BL_B2_R1"]
    else:
        spec = SPEC23[next(code for code, run_id in {**cp.ALL_RUNS, **BLENDS23}.items() if run_id == cell.prediction_run)]
    if cell.path == "D" or cell.id == cp.REGIME_CELLS[1]:
        spec = _shift(spec, -0.05, turnover=spec[2] - 5.0, recent=spec[3] - 0.03)
    if cell.constrained:
        spec = _shift(spec, -0.05, turnover=spec[2] - 1.0, recent=spec[3] - 0.02)
    return _shift(spec, 0.05) if cell.id in cp.REGIME_CELLS else spec


def _level23(values: list[float], factor: float, turnover: float, capital: float) -> dict[str, Any]:
    block = T20C._level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0 * capital, 0.8 * capital * factor, 0.4 * capital * factor, 0.8 * factor)
    block.update(turnover_annual=turnover, traded_multiple=turnover * 5.25 * capital, max_target_leverage=0.95, max_mtm_leverage=0.99)
    return block


def _write_predictions(root: Path, run_id: str, *, alt: bool = False) -> None:
    folder = root / DETAILS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    for index, group in enumerate(GROUPS):
        pl.DataFrame({"y_hat": [0.001 * (index + 1) * (k + 1) for k in range(5)], "sigma_day": [0.02] * 5}).write_parquet(
            folder / f"{'predictions_alt_' if alt else 'predictions_'}{group}.parquet"
        )


def _sha(root: Path, run_id: str, *, alt: bool = False) -> dict[str, str]:
    return {group: ai.sha256_file(root / DETAILS_DIR / run_id / f"{'predictions_alt_' if alt else 'predictions_'}{group}.parquet") for group in GROUPS}


def _run_snapshot(run_id: str) -> dict[str, Any]:
    source = run_id if (REPO_ROOT / "configs/indep_ai" / f"{run_id}.yaml").exists() else cp.MANDATORY_BLENDS["BL_28_R1"]
    config = yaml.safe_load((REPO_ROOT / "configs/indep_ai" / f"{source}.yaml").read_text(encoding="utf-8"))
    config["run"]["name"] = run_id
    return {"note": "fixture", "config": config}


def _write_run23(root: Path, code: str) -> dict[str, Any]:
    run_id = {**cp.ALL_RUNS, **BLENDS23}[code]
    expected = cp._expected_of(run_id)
    mlp = run_id in cp.MLP_RUNS.values()
    made = T22._made22(SPEC23[code], 4400 + int(SPEC23[code][0] * 1000) + int(SPEC23[code][1] * 10000))
    summary = T20C._summary(run_id, made, code="G3F3", stage=ai.STAGE_P23, trained=run_id in cp.TRAINING_RUNS.values(), execution=True)
    summary["model"] = {"kind": "mlp_multitask" if mlp else "lgbm", "label": "fixture", "n_params": 9637 if mlp else None, "n_features": expected["width"], "params": {}}
    if mlp:
        summary["workers"] = 3
    if run_id in cp.LGBM_RUNS.values():  # LGBM 的逐折登记没有成本感知块
        for group in summary["runs"].values():
            for folds in group["training"]["members"].values():
                for fold in folds:
                    fold.pop("cost_aware", None)
    if "alt" in expected:
        summary["reused_predictions_from"] = {"dir": f"{DETAILS_DIR}/{expected['alt']}（predictions_alt_<组>.parquet，并行选轮检查点）", "run_id": expected["alt"],
                                              "granularity": "ensemble_group", "alt": True}
        summary["reused_alt"] = True
    if expected["groups"] is not None:
        summary["batch2"] = {"groups": list(expected["groups"]), "names": [f"f{k}" for k in range(expected["width"] - 28)], "n_base": 28, "panel": {"identity": PANEL}}
    if code in SIDES23:
        left, right = SIDES23[code]
        summary["blend"] = {
            "mode": "fixture", "rule": "fixture", "weight_a": 0.5, "min_members": 4, "std_floor": 1e-8,
            "sources": [{"side": side, "run_id": run, "dir": f"{DETAILS_DIR}/{run}", "prediction_sha256": _sha(root, run)} for side, run in (("A", left), ("B", right))],
            "groups": {group: {"n_skipped_few_members": 0, "n_skipped_flat": index} for index, group in enumerate(GROUPS)},
        }
    folder = root / AI_DIR / run_id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_run_snapshot(run_id), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return summary


def _cell_summary23(root: Path, cell: ce.Cell23) -> dict[str, Any]:
    rules = jsonable(ce._rules_dict(ce.p23_rules(root, MATRIX, cell)))
    capital, single = float(rules["initial_equity"]), cell.constrained
    target, step, turnover, recent = _spec23(cell)
    series = T22._series22(5500 + zlib.crc32(cell.id.encode()), target, step, recent, GROUPS)
    tags = [TAG] if single else list(FACTORS)
    levels = {group: {tag: _level23(series[group], FACTORS[tag], turnover, capital) for tag in tags} for group in GROUPS}
    for group in GROUPS:
        levels[group][TAG].update(daily_dates=DATES, daily_returns=series[group])
    source, alt = ce.p23_prediction_source(root, MATRIX, cell)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": ce.P23_STAGE, "track": cell.track, "kind": cell.kind, "path": cell.path,
        "anchor": cell.anchor or None, "mode": cell.mode, "defillama_lag": int(cell.defillama_lag), "prediction_run": cell.prediction_run or None,
        "constrained": single, "identity": False, "capital": capital, "min_notional": rules["min_notional"], "min_notional_strict": rules["min_notional_strict"],
        "qty_step": rules["qty_step"], "margin_rate": rules["margin_rate"], "reduce_exempt": rules["reduce_exempt"],
        "predictions": source.relative_to(root).as_posix(), "reused_predictions_from": source.relative_to(root).as_posix(),
        "rules_source": ce.p23_rules_config(cell),
        "tier": {"entry": rules["entry_thresh"], "exit": rules["exit_thresh"], "deadband": rules["rebalance_deadband"]},
        "switches": {"signal_mode": "cs_demean", "weight_state_mode": "mtm", "deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True},
        "cost": {"base_tag": TAG, "fee_one_way": 0.0008, "levels": tags}, "window": dict(T22.WINDOW), "n_rows": 689172,
        "prediction_sha256": _sha(root, source.name, alt=alt),
        "rules": rules,
        "groups": {group: {"levels": levels[group], "phases": {}} for group in GROUPS},
        "execution": {group: {**T22._execution(index, capital), "exposure_watch": dict(WATCH)} for index, group in enumerate(GROUPS)} if single else {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules["resize_fraction"]}, "elapsed_sec": 1.0,
    }
    if not single:
        summary["execution_watch"] = {group: dict(WATCH) for group in GROUPS}
        for k, hour in enumerate(bt.PHASE_HOURS):
            for group in GROUPS:
                summary["groups"][group]["phases"][str(hour)] = {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(series[group]))) + 0.05 * k}}
    if cell.kind == "regime":
        if cell.mode == b2f.REGIME_OFF:
            summary["base_cross_check"] = {"anchor": cell.anchor, "reference": ce.P23_BASE_REFERENCES[cell.anchor], "groups": {}, "max_abs_diff": 0.0}
        else:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, "n_hours": 46032,
                "mean": 0.93, "min": 0.5, "max": 1.0, "p10": 0.78, "p50": 1.0, "p90": 1.0, "share_at_low": 0.0, "share_at_high": 0.5, "share_neutral": 0.001,
            }
    return summary


def _decay_document() -> dict[str, Any]:
    def block(low: float, high: float) -> dict[str, Any]:
        return {"n": 1918, "thresholds": [0.43, 0.58], "buckets": {"low": {"n": 640, "mean_daily": 1e-5, "sharpe": low}, "mid": {"n": 639, "mean_daily": 2e-4, "sharpe": 0.5},
                                                                 "high": {"n": 639, "mean_daily": 8e-4, "sharpe": high}}, "high_minus_low_sharpe": high - low}

    stats = {"n": 56232, "spearman": 0.74, "mean_abs_diff": 0.09, "mean_diff": 0.02, "same_tercile": 0.74}
    eras = [{"label": "2021-03 ~ 2022-11", "n": 15360, "spearman": 0.78, "mean_abs_diff": 0.11, "mean_diff": -0.05, "same_tercile": 0.68}]
    return {
        "generated_at": "2026-12-24T12:00:00+00:00", "inputs": {"n_market_rows": 56232, "oos_start": "2021-03-01", "oos_end": "2026-05-31"},
        "indicators": [{"name": name, "all": {**stats, "spearman": 0.44, "same_tercile": 0.45}, "eras": eras} for name, _ in b2f.REGIME_INDICATORS],
        "score": {"all": stats, "eras": eras}, "multipliers": {mode: {"all": {**stats, "spearman": 0.68, "same_tercile": 0.98}, "eras": eras} for mode in ("defensive", "symmetric")},
        "realized": {short: {group: {"causal": block(0.05, 2.45), "fullsample": block(-0.46, 2.62)} for group in GROUPS} for short in ("g2", "d_g3f3", "r2")},
    }


def _fixture_tree23(root: Path) -> None:
    T22._fixture_tree(root)  # 阶段二十 ~ 二十二：参照、P0 重放、p22_r1_six / p22_r2_six、各自的合成运行
    (root / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / cp.MATRIX_PATH, root / cp.MATRIX_PATH)
    (root / PANEL_DIR).mkdir(parents=True, exist_ok=True)
    for name, payload in zip((b2f.PER_SYMBOL_FILE, b2f.MARKET_FILE), PANEL_BYTES, strict=True):
        (root / PANEL_DIR / name).write_bytes(payload)
    (root / "configs/indep_ai").mkdir(parents=True, exist_ok=True)
    for name in ("p18_or_c0_seq.yaml", "p18_or_g2_0.yaml", "p21_g03_f03_db06.yaml", "p22_r1_six.yaml", *(f"{run_id}.yaml" for run_id in (*cp.ALL_RUNS.values(), *cp.MANDATORY_BLENDS.values()))):
        shutil.copy(REPO_ROOT / "configs/indep_ai" / name, root / "configs/indep_ai" / name)
    for run_id in cp.B2_BLENDS.values():  # 条件触发的融合场：配置 = 必跑场的配置只改运行名（触发后才生成）
        text = (REPO_ROOT / "configs/indep_ai" / f"{cp.MANDATORY_BLENDS['BL_28_R1']}.yaml").read_text(encoding="utf-8")
        (root / "configs/indep_ai" / f"{run_id}.yaml").write_text(text.replace(f"name: {cp.MANDATORY_BLENDS['BL_28_R1']}", f"name: {run_id}"), encoding="utf-8")
    (root / cp.c9.RULE_DIR / cp.RULE_RUN).mkdir(parents=True, exist_ok=True)
    for name in ("config_snapshot.yaml", "summary.json", "summary.md"):  # 相关性参照：登记册里的三件文件照搬（身份核验按 SHA-256）
        shutil.copy(REPO_ROOT / cp.c9.RULE_DIR / cp.RULE_RUN / name, root / cp.c9.RULE_DIR / cp.RULE_RUN / name)
    if NAV.exists():
        (root / DETAILS_DIR / cp.RULE_RUN).mkdir(parents=True, exist_ok=True)
        shutil.copy(NAV, root / DETAILS_DIR / cp.RULE_RUN / "daily_nav.csv")
    for run_id in ("p13a_base", "p21_g03_f03_db06", *cp.ALL_RUNS.values(), *BLENDS23.values()):
        _write_predictions(root, run_id)
    _write_predictions(root, "p22_r1_six", alt=True)  # R2-db03 锚点读训练目录里的并行选轮检查点
    for code in (*cp.ALL_RUNS, *BLENDS23):
        _write_run23(root, code)
    cells = cp.registered_cells(MATRIX, blend_runs=tuple(BLENDS23.values()), regime_blend=WINNER23, regime_mode="defensive")
    assert len(cells) == 63
    for cell in cells:
        summary = _cell_summary23(root, cell)
        folder = root / cp.RUNS_DIR / cell.id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "summary.md").write_text("# fixture\n", encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"cell": {"cell": cell.id}, "note": "fixture", "config": {"run": {"name": cell.id}}}, sort_keys=False), encoding="utf-8")
        if cell.id in cp.REGIME_CELLS:  # 只有进总览表的两格 Regime 叠加需要本地明细（防空仓清单）；阶段二十三的格明细在 outputs/p23_cells/<格>/
            T22._write_cell_details(root, summary)
            (root / ce.P23_DETAIL_DIR).mkdir(parents=True, exist_ok=True)
            (root / ce.DETAIL_DIR / cell.id).rename(root / ce.P23_DETAIL_DIR / cell.id)
    (root / cp.OUT_DIR).mkdir(parents=True, exist_ok=True)
    (root / cp.OUT_DIR / f"{cp.DECAY_REPORT}.json").write_text(json.dumps(_decay_document()), encoding="utf-8")
    T22._normalise_daily(root)  # 每一档的登记指标由该档的日收益序列重算（与真实流水线同构）
    for code in (*cp.ALL_RUNS, *BLENDS23):
        run_id = {**cp.ALL_RUNS, **BLENDS23}[code]
        T20C._write_details(root, run_id, json.loads((root / AI_DIR / run_id / "summary.json").read_text(encoding="utf-8")))
    for cell in cells:
        ce._seal_cell(root / cp.RUNS_DIR / cell.id)


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    kwargs.setdefault("gate_1", "passed")  # 与入库报告同一档的 Gate 1 结论；要「未知」的用例自己显式传
    kwargs.setdefault("gate_1_note", "fixture 通过")
    return cp.build_p23_report(root, **kwargs)  # 面板身份缺省相对给定的仓库根解析（伪造树里的两份小文件）


def _fingerprint(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def landed_p23(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p23_tree")
    _fixture_tree23(root)
    before = _fingerprint(root)
    yield root, _rebuild(root)
    assert _fingerprint(root) == before, "基准树被某个用例原地改写了：改写必须走 T22._replace_file（硬链接的覆盖层）"


def _edit_cell(root: Path, cell_id: str, change: Any) -> None:
    """改一格的产物之后重写完成标记（阶段二十三自己的 runs 目录）——模拟「落盘时就是这样」的可信来源，内容核验要在这之后才轮得到。"""
    T22._edit(root / cp.RUNS_DIR / cell_id / "summary.json", change)
    ce._seal_cell(root / cp.RUNS_DIR / cell_id)


# ======================================================================================
# 三、合成入库树上的整份报告与 --plan
# ======================================================================================
@needs_t3_nav
@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p23: tuple[Path, dict[str, Any]]) -> None:
    root, built = landed_p23
    data, markdown = built["data"], built["markdown"]
    kpi, k6, decision = data["kpi"], data["track0"]["k6"], data["decision"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["window"] == {"start": "2021-03-01", "end": "2026-05-31", "n_folds": 21} and data["runs"] == cp.ALL_RUNS and data["blends"] == BLENDS23
    assert data["blend_sides"] == {code: list(side) for code, side in SIDES23.items()} and data["batch2_panel"] == PANEL
    assert data["seal_check"]["checked_inputs"] == data["seal_check"]["expected_inputs"] == 1 + 2 + 1 + 9 + 4 + 63 == len(data["seal_check"]["inputs"])
    assert data["seal_check"]["max_end"] == "2026-05-31" and data["seal_check"]["rule_reference"]["status"] == "ok" and data["checks"]["identity_max"] < 1e-9
    # 由日收益重算过指标的序列：13 场 × 15 + 3 个参照 × 15 + P0 重放 3 + 格 465
    assert data["checks"]["n_verified_series"] == 13 * 15 + 3 * 15 + 3 + (11 * 15 + 6 * 15 + 24 * 3 + 4 * 15 + 16 * 3 + 2 * 15)
    cells = cp.registered_cells(MATRIX, blend_runs=tuple(BLENDS23.values()), regime_blend=WINNER23, regime_mode="defensive")
    for cell in cells:  # 每一场 / 格的总览数都回到登记的合成读数
        target, step, turnover, recent = _spec23(cell)
        view = data["cell_kpi"][cell.id]
        assert view["run_id"] == cell.id and view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
    for code, (target, step, turnover, recent) in SPEC23.items():  # 九场运行与四场融合
        assert kpi[code]["sharpe"] == pytest.approx(target, abs=1e-6) and kpi[code]["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert kpi[code]["turnover"] == pytest.approx(turnover, rel=1e-12) and kpi[code]["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
    # K6：DEF 三锚点全正 → 放行；SYM 全负 → 不放行；胜出 DEF；停止判据不成立
    rows = {row["short"]: row for row in data["track0"]["rows"]}  # 三个锚点：G2-0-new / D-G3F3 / R2-db03
    assert [row["anchor"] for row in data["track0"]["rows"]] == ["G2-0-new", "D-G3F3", "R2-db03"]
    assert rows["g2"]["delta_def"] == pytest.approx(0.15, abs=1e-6) and rows["d_g3f3"]["delta_sym"] == pytest.approx(-0.04, abs=1e-6)
    assert rows["d_g3f3"]["t2_sharpe"] == {"def": pytest.approx(BASE23["d_g3f3"][0] + 0.18 - 0.03, abs=1e-6), "sym": pytest.approx(BASE23["d_g3f3"][0] - 0.04 - 0.03, abs=1e-6)}
    assert k6["passed_modes"] == ["R0_DEF"] and k6["winner"] == "R0_DEF" and k6["promoted"] is True and k6["stop_rule"]["hit"] is False
    assert all(row[f"{key}_k4"] == 0.0 for row in data["track0"]["rows"] for key in ("base",)) and data["track0"]["n_cells"] == 11
    # K7：两家族都达标 → 触发；融合的两侧
    assert decision["k7"]["triggered"] is True and (decision["k7"]["left"], decision["k7"]["right"]) == ("L_PM", "M_P")
    assert decision["regime"] == {"triggered": True, "code": "R0_DEF", "mode": "defensive"}
    assert data["track2"]["regime"] == {"blend": WINNER23, "blend_code": "BL_B2_R1", "mode": "defensive", "code": "R0_DEF", "sharpe": pytest.approx(1.75, abs=1e-6)}
    assert data["blend_skipped_timestamps"] == {"BL_28_R1": {"g1": 0, "g2": 1, "g3": 2}, "BL_28_R2": {"g1": 0, "g2": 1, "g3": 2}, "BL_B2_R1": {"g1": 0, "g2": 1, "g3": 2}, "BL_B2_R2": {"g1": 0, "g2": 1, "g3": 2}}
    # 配对 Bootstrap：点估计 = 两场跨组中位数之差
    boot = {**data["track0"]["bootstrap"], **data["track1"]["bootstrap"], **data["track2"]["bootstrap"]}
    assert list(data["track1"]["bootstrap"]) == list(cp.track1_contrasts()) and len(data["track2"]["bootstrap"]) == 16
    assert boot["R0_DEF − Base（G2-0-new）"]["full"]["sharpe"]["point"] == pytest.approx(0.15, abs=1e-6)
    assert boot["Pack PM − Base_v2（LGBM）"]["full"]["sharpe"]["point"] == pytest.approx(0.30, abs=1e-6)
    assert boot["Pack P − Base_v2（MLP R1）"]["full"]["sharpe"]["point"] == pytest.approx(0.10, abs=1e-6)
    assert boot["Blend − LGBM（BL_B2_R1）"]["full"]["sharpe"]["point"] == pytest.approx(0.20, abs=1e-6)
    assert boot["Blend − MLP（BL_B2_R2）"]["full"]["sharpe"]["point"] == pytest.approx(0.34, abs=1e-6)
    assert boot["Blend_B2 − Blend_28d（R1）"]["full"]["sharpe"]["point"] == pytest.approx(0.30, abs=1e-6)
    assert boot["Regime_A − Blend_A（胜出融合）"]["full"]["sharpe"]["point"] == pytest.approx(0.05, abs=1e-6)
    assert boot["Regime_D − Blend_D（胜出融合）"]["full"]["sharpe"]["point"] == pytest.approx(0.05, abs=1e-6)
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS and item["recent"]["sharpe"]["n_days"] == T20C.RECENT_DAYS for item in boot.values())
    assert all(set(item["stable"]) == {"label", "code", "stable", "regression"} for item in boot.values())
    # G2 六项：两套参照分别给出复核名单
    promo_1, promo_2 = data["track1"]["promotion"], data["track2"]["promotion"]
    assert promo_1["review_list"] == {"vs_registered": REVIEW_REGISTERED_1, "vs_new_baseline": REVIEW_NEW_BASELINE_1}
    assert promo_1["vs_registered"]["sharpe"] == pytest.approx(0.963, abs=1e-6) and promo_1["vs_new_baseline"]["spread"] == pytest.approx(0.124, abs=1e-6)
    assert promo_1["candidates"]["L_PM"]["vs_new_baseline"]["failed"] == ["seed_range"] and promo_1["candidates"]["M_P"]["vs_registered"]["failed"] == ["seed_range"]
    assert promo_1["candidates"]["L_P"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "seed_range"] and promo_1["candidates"]["L_PM"]["vs_new_baseline"]["n_core_passed"] == 5
    assert sorted(promo_1["divergence"]) == sorted(set(REVIEW_REGISTERED_1) - set(REVIEW_NEW_BASELINE_1))
    assert promo_2["review_list"] == {"vs_registered": REVIEW_REGISTERED_2, "vs_new_baseline": REVIEW_NEW_BASELINE_2}
    nav_days = pl.read_csv(NAV, columns=["date"]).height
    assert data["correlation"]["complete"] and data["correlation"]["rule"] == {"run_id": cp.RULE_RUN, "source": f"{DETAILS_DIR}/{cp.RULE_RUN}/daily_nav.csv", "n_days": nav_days - 1}
    assert all(data["correlation"]["by_code"][code]["n_days"] == nav_days - 1 for code in (*cp.TRACK1_CANDIDATES, *cp.TRACK1_R2_VIEW, *cp.REGIME_CODES.values(), *BLENDS23))
    assert data["decisions"]["review_list"]["track1"]["dual_reference"] == [] and data["decisions"]["review_list"]["track2"]["dual_reference"] == ["BL_28_R1"]
    assert data["decisions"]["review_list"]["track2"]["pending_review"] == {"vs_registered": [], "vs_new_baseline": []}
    # 6 相位下限、第七项观察门槛、叠加格
    assert data["phase_floor"]["L_PM"] == pytest.approx(SPEC23["L_PM"][0], abs=1e-6) and "p23_a_mlp_p_k1000_u5" not in data["phase_floor"]  # 受限格不进总览表
    assert cp.c22.phase_floor(cp.c22.cell_view(cp.ec._read_summary(root / cp.RUNS_DIR / "p23_a_mlp_p_k1000_u5" / "summary.json"))) is None
    assert set(data["gate7"]["by_code"]) == {*cp.ALL_RUNS, *BLENDS23} and all(fact["n_units"] == 3 for fact in data["gate7"]["by_code"].values())
    assert data["gate7"]["n_passed"] == sum(fact["passed"] for fact in data["gate7"]["by_code"].values()) and data["gate7"]["pool"]["n_runs"] >= 13
    overlays = data["track1"]["overlays"]
    assert set(overlays) == {*cp.MLP_RUNS, *cp.MLP_ALT_RUNS} and set(data["track2"]["overlays"]) == set(BLENDS23)
    one = overlays["M_P"]
    assert one["a"]["sharpe"] == pytest.approx(1.30, abs=1e-6) and one["d"]["sharpe"] == pytest.approx(1.25, abs=1e-6)
    assert one["d"]["turnover"] == pytest.approx(79.0, rel=1e-12) and set(one["constrained"]) == {"A_u5", "A_u10", "D_u5", "D_u10"}
    constrained = one["constrained"]["A_u5"]
    assert constrained["cell"] == "p23_a_mlp_p_k1000_u5" and constrained["sharpe"] == pytest.approx(1.25, abs=1e-6) and constrained["drawdown"] == pytest.approx(0.05, abs=1e-6)
    assert constrained["pass"] == {"reject": True, "drawdown": True, "watch": True} and constrained["reject_share"] == pytest.approx(0.0005)
    assert constrained["reject_count"] == 40 + 44 + 48 and constrained["orders"] == sum(4000 + 100 * k for k in range(3))
    assert constrained["watch_hours"] == 36 and constrained["watch_longest"] == 4 and constrained["watch_max_excess"] == pytest.approx(0.0125) and constrained["residual_hours"] == 799.0
    assert one["constrained"]["D_u10"]["cell"] == "p23_d_mlp_p_k1000_u10" and one["constrained"]["D_u10"]["drawdown"] == pytest.approx(0.05, abs=1e-6)
    assert data["track2"]["overlays"]["BL_28_R1"]["a"]["sharpe"] == pytest.approx(1.45, abs=1e-6) and data["kpi"]["REGIME_D"]["sharpe"] == pytest.approx(1.75, abs=1e-6)
    # 训练诊断、防空仓清单
    assert set(data["track1"]["training"]) == set(cp.TRAINING_RUNS) and data["track1"]["training"]["M_P"]["n_fits"] == 189
    assert data["track1"]["training"]["L_P"]["grad"] is None and data["track1"]["training"]["M_P"]["grad"]["n_folds"] == 189
    assert data["track1"]["training"]["L_P"]["n_first_epoch_best"] == 0 and data["track1"]["training"]["M_P"]["peak_gpu_mb"] == pytest.approx(130.0)
    assert all(data["local_facts_complete"][code] for code in (*data["table_codes_1"], *data["table_codes_2"]))
    assert data["anti_flat"]["M_P"]["holding_share"] == pytest.approx(0.8) and data["anti_flat"]["M_P"]["n_fills"] == 10
    assert data["anti_flat"]["REGIME_A"]["n_fills"] == 10 and data["local_facts_complete"]["REGIME_D"]  # Regime 叠加格的明细在阶段二十三的格明细目录
    assert data["robustness"]["M_P"]["cost"]["maker"]["sharpe"] == pytest.approx(SPEC23["M_P"][0] * 1.1, abs=1e-6)
    assert data["robustness"]["BL_B2_R1"]["eras"][cp.RECENT]["n_days"]["median"] == T20C.RECENT_DAYS
    # 首页四问与判决
    answers, decisions = data["answers"], data["decisions"]
    assert set(answers) == set(QUESTIONS) and set(decisions) == {"track0", "batch2_blend", "regime_overlay", "review_list", "nomination", "scope"}
    assert answers["regime"].startswith("放行，胜出模式 R0_DEF。") and "R0_DEF：(a) 是（3 / 3 个锚点" in answers["regime"] and "R0_SYM：(a) 否（0 / 3 个锚点" in answers["regime"]
    assert "→ 放行" in answers["regime"] and "R0_SYM：(a) 否" in answers["regime"] and "停止判据（六个配对区间全部跨 0 且中位增量 ≤ 0）不成立" in answers["regime"]
    assert "合成得分 Spearman 0.7400" in answers["regime"] and "同三分位 74.0%" in answers["regime"] and "因果 2.400 ~ 2.400" in answers["regime"]
    assert "+0.0300 [" in answers["features"] and "+0.3000 [" in answers["features"] and "K7 batch2_blend 触发（左侧 L_PM、右侧 M_P）" in answers["features"]
    assert decisions["batch2_blend"] == {"triggered": True, "left": "L_PM", "right": "M_P", "families": {
        "lgbm": {"base": "L0_v2", "best": "L_PM", "gain": pytest.approx(0.30), "recent": pytest.approx(1.70), "qualified": True},
        "mlp": {"base": "M0_v2", "best": "M_P", "gain": pytest.approx(0.10), "recent": pytest.approx(1.45), "qualified": True},
    }}
    assert "夏普（对两套参照都 ≥ +0.15）是、极差（对两套参照都更低）是、6 相位下限" in answers["blend"] and "三项同时成立 是" in answers["blend"]
    assert "BL_28_R1（p23_lgbm_base_v2 + p23_mlp_base_v2）基准档净夏普 1.450" in answers["blend"] and "Regime 叠加（R0_DEF，p23_blend_b2_r1）" in answers["blend"]
    assert "Track 1：对正式参照六项全过 2 个（L_P、L_PM），对新基线六项全过 0 个（无），双参照都过 0 个（无）→ 只写入复核提名名单；" in answers["review"]
    assert "Track 2：对正式参照六项全过 6 个（BL_28_R1、BL_28_R2、BL_B2_R1、BL_B2_R2、REGIME_A、REGIME_D），对新基线六项全过 1 个（BL_28_R1），双参照都过 1 个（BL_28_R1）→ 只写入复核提名名单" in answers["review"]
    assert all("nan" not in text.lower() and "None" not in text for text in answers.values())
    assert decisions["nomination"].startswith("只写入复核提名名单") and decisions["regime_overlay"]["winner_blend"] == WINNER23
    assert_tables_well_formed(markdown)
    for text in ("## 首页四问", "## 登记核对", "## Track 0 · 因果 Regime 风险缩放（零重训 11 格）", "## Track 1 · 精简正交扩维", "## Track 2 · 异构预测级融合（零重训）",
                 "### G2 六项核心门槛（两套参照并列）", "### 第七项观察门槛（DSR，只观察）", "### 零重训叠加：Track 1 · MLP 六套预测", "### 零重训叠加：Track 2 · 融合场",
                 "### 训练诊断", "### 防空仓清单与 6 相位下限", "## 稳健性复核", "### 三段时代", "### 三大崩盘切片", "## 口径说明", "## 复现"):
        assert text in markdown, text
    assert "| T−2 滞后敏感性格（D-G3F3，D 路径） |" in markdown and "`sealed` = 是（80 / 80 份输入" in markdown and "nan" not in markdown.lower()
    assert "| L_PM | `p23_lgbm_pm` | 1.5500 |" in markdown and "| BL_28_R1 | `p23_blend_base_v2_r1` | 1.4500 |" in markdown
    assert "`p23_a_mlp_p_k1000_u5`" in markdown and "—（没量过）" not in markdown and markdown.count("### 零重训叠加：") == 2
    assert "`regime_overlay` 是（胜出融合 `p23_blend_b2_r1`，模式 R0_DEF = `defensive`）" in markdown
    assert "- 复核名单：对正式参照 L_P、L_PM；对新基线 无；双参照都过 无（只写入复核提名名单）。" in markdown
    assert "是 / 36 / 4 / 0.0125 U" in markdown


@needs_t3_nav
@pytest.mark.slow
def test_plan_lists_the_expected_blends_cells_and_what_has_landed(landed_p23: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = landed_p23
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    plan = cp.plan(root)  # 面板身份相对仓库根解析
    assert plan["k6"]["winner"] == "R0_DEF" and plan["k7"]["triggered"] is True and plan["regime"] == {"triggered": True, "code": "R0_DEF", "mode": "defensive"}
    assert plan["blends"] == BLENDS23 and plan["sides"] == SIDES23 and plan["landed"] == {run_id: True for run_id in BLENDS23.values()}
    assert plan["landed_unexpected"] == [] and plan["cells"] == {"track0": 11, "track1": 30, "track2": 20, "regime_overlay": 2}
    assert plan["inputs"] == {"n_seals": 20, "sealed": True}  # Track 0 的 11 格 + Track 1 的九场（融合场与叠加格在 plan 里不读）
    text = entry23.plan_text(plan)
    for piece in ("Track 0 · K6：放行模式 R0_DEF；胜出模式 R0_DEF；停止判据不成立。", "Track 1 · K7 batch2_blend：触发（lgbm：最佳 L_PM",
                  "对 L0_v2 的 ΔSharpe +0.3000", "mlp：最佳 M_P", "融合的两侧：左侧 L_PM、右侧 M_P。", "Track 2 · regime_overlay：触发（胜出模式 R0_DEF",
                  "BL_B2_R1：p23_blend_b2_r1 = p23_lgbm_pm（A）+ p23_mlp_p（B）——已落盘", "应有的零重训格：Track 0 11 格、Track 1 30 格、Track 2 20 格",
                  "Regime 叠加 2 格", "输入核对：通过（20 份输入的封存核验记录）。"):
        assert piece in text, piece


@needs_t3_nav
@pytest.mark.slow
def test_plan_reports_conditional_blends_that_have_not_landed(landed_p23: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = landed_p23
    copied = T22._copy_tree(root, tmp_path)
    for run_id in cp.B2_BLENDS.values():  # 条件触发的两场还没跑：只剩目录里的配置，没有 summary.json
        (copied / AI_DIR / run_id / "summary.json").unlink()
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    plan = cp.plan(copied, panel=PANEL)
    assert plan["k7"]["triggered"] is True and plan["landed"] == {**dict.fromkeys(cp.MANDATORY_BLENDS.values(), True), **dict.fromkeys(cp.B2_BLENDS.values(), False)}
    assert "BL_B2_R2：p23_blend_b2_r2 = p23_lgbm_pm（A）+ p23_mlp_p_r2（B）——未落盘" in entry23.plan_text(plan)
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        _rebuild(copied)


# ======================================================================================
# 四、拒绝路径：读任何一格之前先核落盘状态；任何一项登记核对不符即拒绝
# ======================================================================================
def _unlink(path: Path) -> None:
    path.unlink()


def _add_dir(path: Path, name: str, *, summary: bool = False) -> None:
    """在覆盖层里新建一个登记之外的目录（可以带一份空的 ``summary.json``：对 ``landed_blends`` 来说就是「已落盘」）。"""
    (path / name).mkdir()
    if summary:
        (path / name / "summary.json").write_text("{}", encoding="utf-8")


REFUSALS: dict[str, tuple[Any, str]] = {
    "cell_window": (lambda r: _edit_cell(r, "p23_r0_def_g2", lambda s: s["window"].update(end="2026-06-30T23:00:00+00:00")), "21 折开发验证窗"),
    "cell_switch": (lambda r: _edit_cell(r, "p23_d_mlp_p", lambda s: s["switches"].update(order_review_conservative=False)), "统一 P0 执行基线"),
    "cell_rules": (lambda r: _edit_cell(r, "p23_r0_sym_r2", lambda s: s["rules"].update(entry_thresh=0.0025)), "登记的规则与登记格定义算出的不同"),
    "cell_stage": (lambda r: _edit_cell(r, "p23_r0_base_r2", lambda s: s.update(stage="阶段二十二")), "阶段标注"),
    "cell_sha": (lambda r: _replace_prediction(r, "p23_mlp_pm", "g2"), "SHA-256"),
    "cell_k4": (lambda r: _edit_cell(r, "p23_r0_base_g2", lambda s: s["base_cross_check"].update(max_abs_diff=1e-6)), "K4"),
    "cell_regime": (lambda r: _edit_cell(r, "p23_r0_def_d_g3f3", lambda s: s["regime"].update(code="R0_SYM")), "Regime 登记"),
    "cell_state": (lambda r: _unlink(r / cp.RUNS_DIR / "p23_a_mlp_base_v2_r2_k1000_u5" / "_complete.json"), "落盘状态"),
    "cell_tampered": (
        lambda r: T22._replace_file(r / cp.RUNS_DIR / "p23_a_mlp_base_v2_r2_k1000_u5" / "summary.md", lambda tmp: tmp.write_text("# changed\n", encoding="utf-8")),
        "落盘状态",
    ),
    "cell_extra": (lambda r: _add_dir(r / cp.RUNS_DIR, "p23_d_extra"), "多出登记之外的格"),
    "cell_watch": (lambda r: _edit_cell(r, "p23_a_blend_base_v2_r1_k1000_u10", lambda s: s["execution"]["g2"].pop("exposure_watch")), "事后敞口观测"),
    "cell_identity": (lambda r: _edit_cell(r, "p23_d_mlp_base_v2", lambda s: s["groups"]["g2"]["levels"][TAG].update(identity_error=1e-6)), "恒等式"),
    "cell_fake_sharpe": (lambda r: _edit_cell(r, "p23_d_mlp_base_v2", lambda s: s["groups"]["g3"]["levels"]["0.1500%"]["metrics"].update(sharpe=9.9)), "fake_sharpe.*0.1500% 档"),
    "cell_missing": (lambda r: _unlink(r / cp.RUNS_DIR / "p23_d_mlp_pm_r2" / "summary.json"), "落盘状态"),
    "run_snapshot": (
        lambda r: T22._edit_yaml(r / AI_DIR / "p23_mlp_p" / "config_snapshot.yaml", lambda d: d["config"]["trading"].update(entry_thresh=0.0025)), "配置快照与登记不符",
    ),
    "run_workers": (lambda r: T22._edit(r / AI_DIR / "p23_mlp_pm" / "summary.json", lambda d: d.update(workers=1)), "--workers 3"),
    "run_width": (lambda r: T22._edit(r / AI_DIR / "p23_lgbm_pm" / "summary.json", lambda d: d["model"].update(n_features=28)), "输入宽度"),
    "run_groups": (lambda r: T22._edit(r / AI_DIR / "p23_lgbm_p" / "summary.json", lambda d: d["batch2"].update(groups=["pack_p", "pack_m"])), "Batch 2 特征组"),
    "run_undeclared": (lambda r: T22._edit(r / AI_DIR / "p23_lgbm_base_v2" / "summary.json", lambda d: d.update(batch2={"groups": ["pack_p"]})), "没有声明 Batch 2 特征组"),
    "run_panel": (lambda r: T22._edit(r / AI_DIR / "p23_mlp_p" / "summary.json", lambda d: d["batch2"]["panel"].update(identity={})), "不是同一份"),
    "run_alt": (lambda r: T22._edit(r / AI_DIR / "p23_mlp_p_r2" / "summary.json", lambda d: d.update(reused_alt=False)), "并行选轮评估"),
    "run_seal": (
        lambda r: T22._edit(r / AI_DIR / "p23_lgbm_p" / "summary.json", lambda d: d["runs"]["g1"]["levels"][TAG].update(daily_dates=[*DATES[:-1], "2026-06-01"])), "越过封存起点",
    ),
    "panel_reexported": (  # 各场读过面板之后面板被重新导出：身份对不上，一份都不要读
        lambda r: T22._replace_file(r / PANEL_DIR / b2f.MARKET_FILE, lambda tmp: tmp.write_bytes(b"re-exported market panel")),
        "读过的 Batch 2 面板与当前面板不是同一份",
    ),
    "blend_sides": (lambda r: T22._edit(r / AI_DIR / "p23_blend_b2_r2" / "summary.json", lambda d: d["blend"]["sources"].reverse()), "两个源"),
    "blend_sha": (
        lambda r: T22._edit(r / AI_DIR / "p23_blend_base_v2_r1" / "summary.json", lambda d: d["blend"]["sources"][1].update(prediction_sha256={"g1": "0" * 64, "g2": "0" * 64, "g3": "0" * 64})),
        "不是同一份",
    ),
    "blend_extra": (lambda r: _add_dir(r / AI_DIR, "p23_blend_x", summary=True), "落盘与触发判定不一致"),
    "blend_untriggered": (lambda r: _add_dir(r / AI_DIR, "p23_blend_regime", summary=True), "落盘与触发判定不一致"),
    "blend_missing": (lambda r: _unlink(r / AI_DIR / "p23_blend_b2_r1" / "summary.json"), "缺少实验汇总"),
    "decay_missing": (lambda r: _unlink(r / cp.OUT_DIR / f"{cp.DECAY_REPORT}.json"), "衰减审计"),
    "regime_other_blend": (lambda r: _edit_cell(r, "p23_blend_best_regime_a", lambda s: s.update(prediction_run="p23_blend_base_v2_r1")), "锚点 / 预测集与登记格不同"),
}


def _replace_prediction(root: Path, run_id: str, group: str) -> None:
    path = root / DETAILS_DIR / run_id / f"predictions_{group}.parquet"
    T22._replace_file(path, lambda tmp: pl.DataFrame({"y_hat": [9.0], "sigma_day": [0.02]}).write_parquet(tmp))


@needs_t3_nav
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p23: tuple[Path, dict[str, Any]], tmp_path: Path, name: str) -> None:
    root, _ = landed_p23
    change, match = REFUSALS[name]
    copied = T22._copy_tree(root, tmp_path)
    change(copied)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        _rebuild(copied)
    assert landed_p23[1]["data"]["gate_1"] == "passed"  # 被拒绝的调用不碰上一份报告


@needs_t3_nav
@pytest.mark.slow
def test_report_refuses_an_unknown_gate_1(landed_p23: tuple[Path, dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_p23_report(landed_p23[0], gate_1="maybe", panel=PANEL)
    built = _rebuild(landed_p23[0], gate_1="unknown")  # Gate 1 未知：第 6 项不通过，其余照常
    assert built["data"]["track1"]["promotion"]["candidates"]["L_P"]["vs_registered"]["n_core_passed"] == 5


T3_TAMPERS = {  # 登记册里的三件文件：config_snapshot.yaml / summary.json / daily_nav.csv
    "sealed_window": (lambda root: T22._edit_yaml(root / cp.c9.RULE_DIR / cp.RULE_RUN / "config_snapshot.yaml", lambda d: d["config"]["data"].update(end="2026-11-30 23:00:00")), "sealed"),
    "tampered_file": (
        lambda root: T22._replace_file(root / DETAILS_DIR / cp.RULE_RUN / "daily_nav.csv", lambda tmp: tmp.write_text("date,nav\n2023-12-02,1.0\n", encoding="utf-8")),
        "blocked_source",
    ),
}


@needs_t3_nav
@pytest.mark.slow
@pytest.mark.parametrize("change, status", list(T3_TAMPERS.values()), ids=list(T3_TAMPERS))
def test_rule_reference_refuses_a_tampered_dev_window_source(
    landed_p23: tuple[Path, dict[str, Any]], tmp_path: Path, change: Any, status: str, strict_rule_sources: Any,
) -> None:
    """相关性参照的来源核验：登记右端越过开发窗（含封存期 → ``sealed``）、登记在册的三件文件里任何一件的身份与登记不符（→ ``blocked_source``）都不读
    （第 5 项暂停判定、不计通过；其余五项都过的候选记进待复核，而不是进复核名单），不现切一段充当合规输入。
    身份登记册用严格查法（pytest 缺省给合成树「首次使用时登记」，篡改过的副本会被就地登记）：先把基准树里原样的三件文件登记为可信来源。"""
    root, _ = landed_p23
    module = strict_rule_sources
    module.RULE_DEV_SOURCES[cp.RULE_RUN] = {name: module.file_identity(path) for name, path in module.rule_source_files(root, cp.RULE_RUN).items()}
    copied = T22._copy_tree(root, tmp_path)
    change(copied)
    t3, evidence = cp.rule_reference(copied)
    assert t3 is None and evidence["status"] == status and evidence["label"] == cp.c19.T3_MISSING_EVIDENCE
    built = _rebuild(copied)
    assert built["data"]["correlation"]["complete"] is False and built["data"]["seal_check"]["rule_reference"]["status"] == status
    assert built["data"]["track1"]["promotion"]["suspension"]["active"] is True
    assert built["data"]["track1"]["promotion"]["candidates"]["L_P"]["vs_registered"]["checks"]["corr"]["suspended"] is True
    assert built["data"]["track1"]["promotion"]["review_list"]["vs_registered"] == []  # 第 5 项暂停判定且不计通过 → 复核名单为空
    assert built["data"]["decisions"]["review_list"]["track1"]["pending_review"] == {"vs_registered": ["L_P", "L_PM"], "vs_new_baseline": []}


# ======================================================================================
# 五、入口、Gate 记录器的复用（K13）与落盘复现
# ======================================================================================
def test_the_phase23_entry_reuses_the_phase22_gate_recorder_with_its_own_tool_and_critical_scope() -> None:
    assert entry23.RECORD_TOOL == "scripts/compare_phase23.py --record-tests" and entry22.RECORD_TOOL == "scripts/compare_phase22.py --record-tests"
    assert entry23.CRITICAL_GLOBS == (*entry22.CRITICAL_GLOBS, "tests/test_phase23_*.py") and entry22.critical_files(entry22._ROOT) == entry22.CRITICAL_FILES
    critical = entry22.critical_files(entry22._ROOT, entry23.CRITICAL_GLOBS)
    assert set(critical) - set(entry22.CRITICAL_FILES) == {path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "tests").glob("test_phase23_*.py")}
    assert "tests/test_phase23_compare.py" in critical and "tests/test_phase15b_mlp_5m.py" not in critical
    problems = entry22.record_problems(  # 阶段二十二入口产出的记录不能拿来给阶段二十三声明 passed（反之亦然）
        GATE1_RECORD, baseline=frozenset(), head=GATE1_RECORD["commit"], dirty=False, tool=entry23.RECORD_TOOL, critical=entry23.CRITICAL_GLOBS
    )
    assert problems == [f"不是 {entry23.RECORD_TOOL} 产出的第 {entry22.RECORD_VERSION} 版测试记录"]
    assert entry22.record_problems(GATE1_RECORD, baseline=entry22.RUFF_BASELINE, head=GATE1_RECORD["commit"], dirty=False) == []  # 缺省 = 阶段二十二现状
    foreign = {**GATE1_RECORD, "tool": entry23.RECORD_TOOL}
    assert entry22.record_problems(foreign, baseline=entry22.RUFF_BASELINE, head=foreign["commit"], dirty=False, tool=entry23.RECORD_TOOL, critical=entry23.CRITICAL_GLOBS) == []
    assert entry22.record_problems(foreign, baseline=entry22.RUFF_BASELINE, head=foreign["commit"], dirty=False) == [f"不是 {entry22.RECORD_TOOL} 产出的第 {entry22.RECORD_VERSION} 版测试记录"]


@needs_t3_nav
@pytest.mark.slow
def test_compare_phase23_cli_writes_the_report_under_the_registered_folder(
    landed_p23: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root, built = landed_p23
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    record = tmp_path / "gate1.json"
    record.write_text(json.dumps({**GATE1_RECORD, "tool": entry23.RECORD_TOOL}), encoding="utf-8")
    monkeypatch.setattr(entry22, "git_head", lambda folder: GATE1_RECORD["commit"])
    monkeypatch.setattr(entry22, "git_dirty", lambda folder: False)
    monkeypatch.setattr(entry22, "gate_note", lambda item, tool=None: "fixture 通过")
    with pytest.raises(SystemExit) as stopped:
        cli23(["--root", str(root), "--gate-1", "passed"])
    assert stopped.value.code == 2 and "真实测试记录" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli23(["--root", str(root), "--plan", "--gate-1", "passed", "--test-record", str(record)])
    copied = T22._copy_tree(root, tmp_path)
    assert cli23(["--root", str(copied), "--plan"]) == 0
    plan_out = capsys.readouterr().out
    assert "BL_B2_R1：p23_blend_b2_r1 = p23_lgbm_pm（A）+ p23_mlp_p（B）——已落盘" in plan_out and "Regime 叠加 2 格" in plan_out
    assert cli23(["--root", str(copied), "--gate-1", "passed", "--test-record", str(record)]) == 0
    out = capsys.readouterr().out
    folder = copied / cp.OUT_DIR
    assert (folder / "comparison.md").exists() and (folder / "comparison.json").exists()
    assert str(folder / "comparison.md").replace("\\", "/") in out.replace("\\", "/") and all(label in out for label in LABELS)
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["track1"]["bootstrap"]["Pack P − Base_v2（LGBM）"]["full"]["sharpe"]["n_boot"] == 200
    assert landed["answers"] == built["data"]["answers"] and list(landed["track1"]["bootstrap"]) == list(cp.track1_contrasts())
    strip = lambda text: [line for line in text.splitlines() if not line.startswith("> 生成时刻")]  # noqa: E731  只有生成时刻一行不同
    assert strip((folder / "comparison.md").read_text(encoding="utf-8")) == strip(built["markdown"])


@pytest.mark.skipif(
    not (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists() or not (REPO_ROOT / cp.RUNS_DIR / cp.REGIME_CELLS[1] / "summary.json").exists(),
    reason="本机没有阶段二十三的入库汇总与对比报告（依赖不入库的本地明细）",
)
@pytest.mark.slow
@needs_rule_sources(cp.RULE_RUN)
def test_landed_p23_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    # 真实检出里的纯规则参照 p23_ref_t3_dev 只能按生产登记册核验：session 级 autouse 夹具把登记册换成了合成树那一份，
    # 不申请 production_rule_sources 的话 T3 相关性会被判 blocked_source（缺证），G2 第 5 项暂停、六项全过名单清空，重建结果与入库报告不同
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p23_report(  # 带上入库报告的生成时间：Markdown 的「生成时刻」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    fresh = json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False))
    assert fresh == landed
