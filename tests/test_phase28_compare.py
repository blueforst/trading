"""阶段二十八 Track 4 的条件触发与条件场配置（docs/PHASE28_REGISTER.md 第 3.5 节 / 第 5 节、口径 K28-14）与联合层的阶段标签（K28-16）。

覆盖：
1. **登记**：``compare_p28.py`` 进 ``JOINT_MODULES``、``P28_JOINT_CONFIGS`` 与 ``configs/joint/`` 的 p28 配置一一对应、入口 ``scripts/run_phase28_track4.py`` 在位、
   ``run_id`` 以 ``p28_`` 开头的联合运行记阶段二十八（其余前缀的标注不变）；
2. **纯函数的机械判定**：``q3_plan28`` 的真值表（三个胜出者各看一项；任一近期窗 ``Q_v3`` 落盘 → 触价 Maker 与 5 年窗）、``best_classic_q3_28`` 的同分取舍；
3. **预测源 → AI 段**（伪造树）：Track 1 ``weighted`` 格读自己落盘的组级预测与汇总登记的 ``rules``、``macro_gate`` 格按登记拒绝、Track 3 格读它的融合运行、
   训练 / 融合运行读其配置；六段取自来源配置、窗口换成模板的尾部子窗、预算键缩放并核对来源是 1.00×、三份组级文件 SHA-256 钉进配置；
4. **配置生成**（伪造树 + 仓内模板）：三个主替换 / 辅助场与两个衍生场的逐键形状、Classic 显式 0.0、拒绝覆写与未触发；用仓内真实源配置生成的
   ``p28_q3_mh_replace`` / ``p28_q3_ms_replace`` 过联合层配置解析；``p28_q3_ms_aux`` 的 ``shared_universe: true`` 在 24H 的 MS_aux 上被 K26-13 拒绝、
   168H 的 MS_aux 才能解析（登记与引擎校验的冲突，留研发团队裁定）；
5. **横向对比的纯函数**：落盘 ``trigger.json`` 对重算判定的逐项一致性、机械判词、留档的 K26-13 拒绝把 ``p28_q3_ms_aux`` 记成 refused；
6. **登记核对**（合成汇总）：``check_ai_input28`` 对登记形状的 LightGBM 训练场通过、对篡改（特征维数 / 隔离带 / 缺账务恒等式 / 阶段 / 面板来源）拒绝，
   ``regime_d28`` 的参照核对；
7. **落盘复现（只在全量档运行）**：已落盘的联合运行过登记核对、篡改即拒绝；入库对比报告由入库运行逐字节复现（直接写标准装饰器
   ``@pytest.mark.historical``，申请 ``production_rule_sources`` 夹具）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from landed_paths import needs_rule_sources
from test_phase5_carry import assert_tables_well_formed

from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai import compare_p22 as c22
from src.indep_ai.report import jsonable
from src.joint import compare_p24 as c24
from src.joint import compare_p25 as c25
from src.joint import compare_p28 as cp
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from test_phase12a_quad_and_tcn import JOINT_MODULES, P28_JOINT_CONFIGS

JOINT_CONFIGS = REPO_ROOT / "configs" / "joint"
AI_CONFIGS = REPO_ROOT / "configs" / "indep_ai"
CELL = "p28_mh_24_168_7030"
RULE_KEYS = ("resize_fraction", "regime_scale_mode", "regime_defillama_lag", "entry_thresh", "exit_thresh", "rebalance_deadband")


# ======================================================================================
# 一、登记
# ======================================================================================
def test_compare_p28_registers_the_module_entry_and_configs() -> None:
    assert "compare_p28.py" in JOINT_MODULES
    from scripts import compare_phase28 as entry

    assert (REPO_ROOT / "scripts" / "run_phase28_track4.py").is_file()
    assert entry.CRITICAL_GLOBS[-1] == "tests/test_phase28_*.py" and entry.CRITICAL_GLOBS[:-1] == entry.previous.CRITICAL_GLOBS
    assert entry.RECORD_TOOL == "scripts/compare_phase28.py --record-tests" and entry.previous.RECORD_TOOL == "scripts/compare_phase27.py --record-tests"
    assert sorted(path.stem for path in JOINT_CONFIGS.glob("p28_*.yaml")) == sorted(P28_JOINT_CONFIGS)
    assert cp.MH_REPLACE == "p28_q3_mh_replace" and cp.MS_REPLACE == "p28_q3_ms_replace" and cp.MS_AUX == "p28_q3_ms_aux"
    assert (cp.Q3_MK, cp.Q3_5Y) == ("p28_q3_best_mk", "p28_q3_best_5y") and cp.CLASSIC_RECENT == (cp.MH_REPLACE, cp.MS_REPLACE, cp.MS_AUX)
    assert set(cp.Q3_LABELS) == {cp.MH_REPLACE, cp.MS_REPLACE, cp.MS_AUX, cp.Q3_MK, cp.Q3_5Y}
    matrix = yaml.safe_load((REPO_ROOT / "docs" / "phase28_matrix.yaml").read_text(encoding="utf-8"))
    listed = [item["id"] for item in matrix["track4_joint_q_v3"]["conditional_runs"]]
    assert listed == [cp.MH_REPLACE, cp.MS_REPLACE, cp.MS_AUX, cp.Q3_MK, cp.Q3_5Y]  # 登记顺序 = 矩阵顺序
    leg = matrix["track4_joint_q_v3"]["conditional_runs"][2]["extra_ai_legs"][0]
    assert leg == {"name": "ms_aux", "source": "ms_aux", "budget": "0.50x", "shared_universe": True} and cp.AUX_NAME == leg["name"]
    assert cp.MAIN_BUDGET_075 == {"target_vol_ann": 0.1125, "max_single_weight": 0.1125, "max_gross_leverage": 0.75, "net_exposure_cap": 0.15, "portfolio_vol_target_ann": 0.1125}
    assert cp.AUX_BUDGET == {"target_vol_ann": 0.075, "max_single_weight": 0.075, "max_gross_leverage": 0.50, "net_exposure_cap": 0.10, "portfolio_vol_target_ann": 0.075}
    assert all(abs(cp.MAIN_BUDGET_075[k] - 0.75 * v) <= 1e-12 and abs(cp.AUX_BUDGET[k] - 0.5 * v) <= 1e-12 for k, v in cp.MAIN_BUDGET.items())  # 显式数值 = 倍数 × 1.00× 基准（引擎容差 1e-12）
    assert cp.TEMPLATES == {"recent": "configs/joint/p24_q_regd_10_net.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"}
    assert matrix["track4_joint_q_v3"]["baseline_recent_reuse"] == "p24_q_regd_10_net" and matrix["track4_joint_q_v3"]["baseline_5y_reuse"] == "p26_q_v2_5y"


def test_p28_joint_runs_are_labelled_phase28_and_other_prefixes_keep_their_labels() -> None:
    cfg = yaml.safe_load((JOINT_CONFIGS / "p24_q_regd_10_net.yaml").read_text(encoding="utf-8"))
    assert qd.load_quad_params(cfg, run_id="p28_q3_mh_replace").stage == qd.STAGE_P28
    assert qd.STAGE_P28 == ce.P28_MH_STAGE  # 与独立 AI 线的阶段标签同一常量（K28-16）
    assert qd.load_quad_params(cfg, run_id="p24_q_regd_10_net").stage == qd.STAGE_P24  # 其余前缀不变
    assert qd.load_quad_params(yaml.safe_load((JOINT_CONFIGS / "p27_q3_carry_idle.yaml").read_text(encoding="utf-8")), run_id="p27_q3_carry_idle").stage == qd.STAGE_P27
    assert qd.load_quad_params(cfg, run_id="p14_t3_guard_dev").stage == qd.STAGE_P24  # 不带 p28_ / p27_ / p26_ / p25_ 前缀：仍看开关标签


# ======================================================================================
# 二、纯函数的机械判定
# ======================================================================================
def _trigger(mh: bool, ms: bool, aux: bool) -> dict[str, Any]:
    best = lambda name: {"candidate": name, "kind": "run", "track": "t3"} if name else None  # noqa: E731
    return {"MH_best": best("mh" if mh else ""), "MS_best": best("ms" if ms else ""), "MS_aux": best("aux" if aux else ""), "n_passed": 0, "n_candidates": 19}


def test_q3_plan_lists_exactly_the_triggered_joint_runs() -> None:
    assert cp.q3_plan28(_trigger(False, False, False), []) == []  # 三个胜出者都没有：什么也不触发
    assert cp.q3_plan28(_trigger(True, False, False), []) == [cp.MH_REPLACE]
    assert cp.q3_plan28(_trigger(False, True, True), []) == [cp.MS_REPLACE]  # MS_best 存在时 MS_aux 不走
    assert cp.q3_plan28(_trigger(False, False, True), []) == [cp.MS_AUX]
    assert cp.q3_plan28(_trigger(True, True, True), []) == [cp.MH_REPLACE, cp.MS_REPLACE]  # 顺序 = 登记顺序
    # 任一近期窗 Q_v3 落盘 → 胜出者的触价 Maker 与 5 年窗（衍生场只在源场落盘之后）
    assert cp.q3_plan28(_trigger(True, True, True), [cp.MH_REPLACE]) == [cp.MH_REPLACE, cp.MS_REPLACE, cp.Q3_MK, cp.Q3_5Y]
    assert cp.q3_plan28(_trigger(False, False, False), [cp.MS_REPLACE]) == [cp.Q3_MK, cp.Q3_5Y]


def test_best_classic_q3_28_breaks_ties_by_registered_order_and_ignores_derivatives() -> None:
    assert cp.best_classic_q3_28({}) is None and cp.best_classic_q3_28({cp.MH_REPLACE: None}) is None
    assert cp.best_classic_q3_28({cp.MH_REPLACE: 1.2, cp.MS_REPLACE: 1.3, cp.MS_AUX: 1.25}) == cp.MS_REPLACE
    assert cp.best_classic_q3_28({cp.MS_AUX: 1.3, cp.MH_REPLACE: 1.3}) == cp.MH_REPLACE
    assert cp.best_classic_q3_28({cp.Q3_MK: 9.9, cp.MS_REPLACE: 1.0}) == cp.MS_REPLACE  # _mk / _5y 不进候选


# ======================================================================================
# 三、预测源 → AI 段
# ======================================================================================
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Any]:
    """伪造的仓库根：仓内两份联合模板与三份独立 AI 线配置（真实的），一个 Track 1 weighted 格、一个 Track 3 格、三场训练 / 融合运行，
    各带组级预测文件（内容任意字节，只用于 SHA-256）。"""
    for name in cp.TEMPLATES.values():
        _write(tmp_path / name, (REPO_ROOT / name).read_text(encoding="utf-8"))
    for run in ("p23_blend_base_v2_r1", "p28_ms_lgbm_24h", "p28_ms_lgbm_168h", "p28_ms_blend_24h"):
        text = (AI_CONFIGS / f"{run}.yaml").read_text(encoding="utf-8")
        _write(tmp_path / "configs" / "indep_ai" / f"{run}.yaml", text)
        cfg = yaml.safe_load(text)
        if run != "p23_blend_base_v2_r1":  # 这一场只借它的配置文件，outputs/ 下故意什么都不写
            _write(tmp_path / "outputs" / run / "config_snapshot.yaml", yaml.safe_dump({"config": cfg, "resolved": {}}, allow_unicode=True, sort_keys=False))
            _write(tmp_path / "outputs" / run / "summary.json", json.dumps({"run_id": run, "smoke": False}))
    # Track 1 的 weighted 格：自己的组级预测目录 + 汇总（rules = 24H 源的规则 + D 0.5× + R0_DEF）
    source = yaml.safe_load((AI_CONFIGS / "p23_blend_base_v2_r1.yaml").read_text(encoding="utf-8"))
    rules = {**source["trading"], "resize_fraction": 0.5, "regime_scale_mode": "defensive", "regime_defillama_lag": 1, "execution_watch": True}
    for run in (CELL, "p28_mh_24_gate168"):
        _write(tmp_path / "outputs" / run / "config_snapshot.yaml", yaml.safe_dump({"config": {**copy.deepcopy(source), "run": {**source["run"], "name": run}}}, allow_unicode=True, sort_keys=False))
        _write(tmp_path / "outputs" / run / "summary.json", json.dumps({"run_id": run, "smoke": False, "kind": ce.P28_MH_REGISTRY_KIND}))
        _write(tmp_path / ce.P28_MH_RUNS_DIR / run / "summary.json", json.dumps({
            "cell": run, "rules": rules, "multi_horizon": {"mode": "weighted" if run == CELL else "macro_gate"},
        }))
    # Track 3 的格：预测源是融合运行，规则 = 融合运行的规则 + 覆写键
    blend = yaml.safe_load((AI_CONFIGS / "p28_ms_blend_24h.yaml").read_text(encoding="utf-8"))
    _write(tmp_path / ce.P28_MS_RUNS_DIR / "p28_ms_blend_24h_reg_d" / "summary.json", json.dumps({
        "cell": "p28_ms_blend_24h_reg_d", "prediction_run": "p28_ms_blend_24h", "rules": {**blend["trading"], "resize_fraction": 0.5, "regime_scale_mode": "defensive"},
    }))
    for run in (CELL, "p28_mh_24_gate168", "p28_ms_lgbm_24h", "p28_ms_lgbm_168h", "p28_ms_blend_24h"):
        for rep in ("g1", "g2", "g3"):
            _write(tmp_path / "outputs" / run / f"predictions_{rep}.parquet", f"{run}/{rep}")
    return {"root": tmp_path, "rules": rules, "sha": {run: {rep: _sha(tmp_path / "outputs" / run / f"predictions_{rep}.parquet") for rep in ("g1", "g2", "g3")} for run in (CELL, "p28_ms_lgbm_24h", "p28_ms_lgbm_168h", "p28_ms_blend_24h")}}


def test_candidate28_resolves_cells_runs_and_refuses_macro_gate(tree: dict[str, Any]) -> None:
    root = tree["root"]
    weighted = cp.candidate28(root, {"candidate": CELL, "kind": "cell", "track": "t1"})
    assert (weighted["source"], weighted["dir"], weighted["config"]) == (CELL, f"outputs/{CELL}", f"outputs/{CELL}/config_snapshot.yaml")
    assert all(weighted["rules"][key] == tree["rules"][key] for key in RULE_KEYS) and weighted["rules"]["resize_fraction"] == 0.5
    cell3 = cp.candidate28(root, {"candidate": "p28_ms_blend_24h_reg_d", "kind": "cell", "track": "t3"})
    assert (cell3["source"], cell3["config"]) == ("p28_ms_blend_24h", "configs/indep_ai/p28_ms_blend_24h.yaml") and cell3["rules"]["resize_fraction"] == 0.5
    run = cp.candidate28(root, {"candidate": "p28_ms_lgbm_24h", "kind": "run", "track": "t2"})
    assert (run["source"], run["config"], run["rules"]["entry_thresh"]) == ("p28_ms_lgbm_24h", "configs/indep_ai/p28_ms_lgbm_24h.yaml", 0.002)
    with pytest.raises(SystemExit, match="macro_gate"):
        cp.candidate28(root, {"candidate": "p28_mh_24_gate168", "kind": "cell", "track": "t1"})
    with pytest.raises(FileNotFoundError, match="不完整"):
        cp.candidate28(root, {"candidate": "p23_blend_base_v2_r1", "kind": "blend", "track": "t3"})  # 配置在、outputs/ 下没有预测源
    (root / "outputs" / CELL / "predictions_g3.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="缺少 predictions_g3.parquet"):
        cp.ai_section28(root, cp.candidate28(root, {"candidate": CELL, "kind": "cell", "track": "t1"}), budget=cp.MAIN_BUDGET)
    with pytest.raises(FileNotFoundError):
        cp.candidate28(root, {"candidate": "p28_ms_mlp_24h", "kind": "run", "track": "t3"})  # 还没有配置的训练场


def test_ai_section28_takes_the_six_sections_from_the_source_and_the_tail_window_from_the_template(tree: dict[str, Any]) -> None:
    root = tree["root"]
    section = cp.ai_section28(root, cp.candidate28(root, {"candidate": CELL, "kind": "cell", "track": "t1"}), budget=cp.MAIN_BUDGET)
    source = yaml.safe_load((AI_CONFIGS / "p23_blend_base_v2_r1.yaml").read_text(encoding="utf-8"))
    template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["recent"]).read_text(encoding="utf-8"))["ai"]
    assert set(section) == {"enabled", "reuse_preds", "group_preds_mode", "reuse_preds_sha256", "trading", *cp.AI_SECTIONS, *cp.AI_OPTIONAL}
    assert section["enabled"] is True and section["group_preds_mode"] is True and section["reuse_preds"] == [f"outputs/{CELL}"]
    assert section["reuse_preds_sha256"] == tree["sha"][CELL]
    for key in ("universe", "window", "model", "cost", "diagnostics"):
        assert section[key] == source[key]  # 逐键取自来源配置
    assert section["run"] == {**source["run"], "name": CELL} and {k: v for k, v in section["data"].items() if k != "start"} == {k: v for k, v in source["data"].items() if k != "start"}
    assert section["data"]["start"] == template["data"]["start"] == "2022-11-01"
    assert {k: section["folds"][k] for k in ("fit_start", "oos_start", "n_folds")} == {"fit_start": "2022-11-01", "oos_start": "2023-12-01", "n_folds": 10}
    assert {k: v for k, v in section["folds"].items() if k not in ("fit_start", "oos_start", "n_folds")} == {k: v for k, v in source["folds"].items() if k not in ("fit_start", "oos_start", "n_folds")}
    source_trading = {k: v for k, v in source["trading"].items() if k != "execution_watch"}
    assert section["trading"] == {**source_trading, "resize_fraction": 0.5, "regime_scale_mode": "defensive"}  # 1.00×：来源配置的 trading（K19 不写 execution_watch）+ 格的两个覆写键；滞后 1 天是缺省、不另写
    assert section["trading"] == template["trading"]  # 与阶段二十四 ~ 二十七落盘的联合 AI 段逐键相同
    half = cp.ai_section28(root, cp.candidate28(root, {"candidate": CELL, "kind": "cell", "track": "t1"}), budget=cp.AUX_BUDGET)["trading"]
    assert {k: half[k] for k in cp.MAIN_BUDGET} == cp.AUX_BUDGET and half["resize_fraction"] == 0.5 and half["entry_thresh"] == tree["rules"]["entry_thresh"]
    scaled = copy.deepcopy(tree["rules"])
    scaled["max_gross_leverage"] = 0.5
    _write(root / ce.P28_MH_RUNS_DIR / CELL / "summary.json", json.dumps({"cell": CELL, "rules": scaled, "multi_horizon": {"mode": "weighted"}}))
    with pytest.raises(SystemExit, match="不是 1.00× 预算"):
        cp.ai_section28(root, cp.candidate28(root, {"candidate": CELL, "kind": "cell", "track": "t1"}), budget=cp.MAIN_BUDGET)


# ======================================================================================
# 四、配置生成
# ======================================================================================
def _state(tree: dict[str, Any], mh: str = "", ms: str = "", aux: str = "", landed: dict[str, float] | None = None) -> dict[str, Any]:
    best = lambda name, kind, track: {"candidate": name, "kind": kind, "track": track, "median_sharpe_008": 1.7, "source": name} if name else None  # noqa: E731
    root = tree["root"]
    for name, sharpe in (landed or {}).items():
        _write(root / cp.JOINT_DIR / name / "summary.json", json.dumps({"groups": {g: {"levels": {cp.BASE_TAG: {"metrics": {"sharpe": s}}} for s in (sharpe + d,) } for g, d in (("g1", -0.1), ("g2", 0.0), ("g3", 0.1))}}))
    trigger = {"MH_best": best(mh, "cell", "t1"), "MS_best": best(ms, "run", "t2") if ms else None, "MS_aux": best(aux, "run", "t2") if aux else None, "n_passed": 0, "n_candidates": 19}
    _write(cp.trigger_path28(root), json.dumps(trigger))
    return cp.plan_state28(root)


def test_make_config28_writes_the_triggered_shapes_and_refuses_the_rest(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = _state(tree, mh=CELL, aux="p28_ms_lgbm_168h")
    assert state["plan"] == [cp.MH_REPLACE, cp.MS_AUX] and state["status"] == {cp.MH_REPLACE: "pending", cp.MS_REPLACE: "not_triggered", cp.MS_AUX: "pending", cp.Q3_MK: "not_triggered", cp.Q3_5Y: "not_triggered"}
    path = cp.make_config28(root, cp.MH_REPLACE, state)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["recent"]).read_text(encoding="utf-8"))
    assert cfg["run"]["name"] == cp.MH_REPLACE and cfg["carry"]["account"]["spot_collateral_ratio"] == 0.0 and "extra_ai_legs" not in cfg
    assert cfg["ai"]["reuse_preds"] == [f"outputs/{CELL}"] and cfg["ai"]["reuse_preds_sha256"] == tree["sha"][CELL] and cfg["ai"]["run"]["name"] == CELL
    assert {k: cfg["ai"]["trading"][k] for k in cp.MAIN_BUDGET} == cp.MAIN_BUDGET and cfg["ai"]["trading"]["resize_fraction"] == 0.5
    assert {k: v for k, v in cfg.items() if k not in ("ai", "run", "carry")} == {k: v for k, v in template.items() if k not in ("ai", "run", "carry")}  # 规则三腿与成本段原样
    assert cfg["carry"] == {**template["carry"], "account": {**template["carry"]["account"], "spot_collateral_ratio": 0.0}}
    assert path.read_text(encoding="utf-8").startswith(f"# crypto_xs_quant — 阶段二十八 Track 4 · 条件联合运行 · {cp.MH_REPLACE}")
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config28(root, cp.MH_REPLACE, state)
    with pytest.raises(SystemExit, match="未登记"):
        cp.make_config28(root, "p28_q3_other", state)
    aux_path = cp.make_config28(root, cp.MS_AUX, state)
    aux_cfg = yaml.safe_load(aux_path.read_text(encoding="utf-8"))
    assert {k: aux_cfg["ai"]["trading"][k] for k in cp.MAIN_BUDGET} == cp.MAIN_BUDGET_075 and aux_cfg["ai"]["reuse_preds"] == [template["ai"]["reuse_preds"][0]]
    (leg,) = aux_cfg["extra_ai_legs"]
    assert set(leg) == {"name", "budget", "shared_universe", "reuse_preds", "group_preds_mode", "reuse_preds_sha256", *cp.AI_SECTIONS, "trading", "cost", "diagnostics"}
    assert (leg["name"], leg["budget"], leg["shared_universe"]) == ("ms_aux", "0.50x", True) and leg["reuse_preds"] == ["outputs/p28_ms_lgbm_168h"] and leg["reuse_preds_sha256"] == tree["sha"]["p28_ms_lgbm_168h"]
    assert {k: leg["trading"][k] for k in cp.MAIN_BUDGET} == cp.AUX_BUDGET and leg["run"]["name"] == "xai_ms_aux" and leg["window"]["hold_hours"] == 168
    assert leg["folds"]["oos_start"] == "2023-12-01" and leg["data"]["start"] == "2022-11-01" and leg["model"] == yaml.safe_load((AI_CONFIGS / "p28_ms_lgbm_168h.yaml").read_text(encoding="utf-8"))["model"]
    assert cp.plan_state28(root)["status"] == {cp.MH_REPLACE: "configured", cp.MS_REPLACE: "not_triggered", cp.MS_AUX: "configured", cp.Q3_MK: "not_triggered", cp.Q3_5Y: "not_triggered"}
    with pytest.raises(SystemExit, match="没有对应的胜出者"):
        cp.make_config28(root, cp.MS_REPLACE, state)


def test_make_config28_derives_mk_and_5y_from_the_best_recent_classic(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = _state(tree, mh=CELL, ms="p28_ms_lgbm_24h")
    for name in (cp.MH_REPLACE, cp.MS_REPLACE):
        cp.make_config28(root, name, state)
    _write(root / cp.JOINT_DIR / cp.MH_REPLACE / "summary.json", json.dumps({"groups": {g: {"levels": {cp.BASE_TAG: {"metrics": {"sharpe": s}}} for s in (1.9,)} for g in ("g1", "g2", "g3")}}))
    _write(root / cp.JOINT_DIR / cp.MS_REPLACE / "summary.json", json.dumps({"groups": {g: {"levels": {cp.BASE_TAG: {"metrics": {"sharpe": s}}} for s in (2.1,)} for g in ("g1", "g2", "g3")}}))
    state = cp.plan_state28(root)
    assert state["plan"] == [cp.MH_REPLACE, cp.MS_REPLACE, cp.Q3_MK, cp.Q3_5Y] and state["best"] == cp.MS_REPLACE and state["sharpes"] == {cp.MH_REPLACE: 1.9, cp.MS_REPLACE: 2.1}
    assert state["status"] == {cp.MH_REPLACE: "landed", cp.MS_REPLACE: "landed", cp.MS_AUX: "not_triggered", cp.Q3_MK: "pending", cp.Q3_5Y: "pending"}
    _write(root / cp.JOINT_DIR / "p28_q3_stale" / "run.log", "x")
    assert cp.plan_state28(root)["stale"] == ["p28_q3_stale"]  # 只有 outputs / 半截目录不算落盘
    mk = yaml.safe_load(cp.make_config28(root, cp.Q3_MK, state).read_text(encoding="utf-8"))
    ms = yaml.safe_load((root / "configs/joint" / f"{cp.MS_REPLACE}.yaml").read_text(encoding="utf-8"))
    assert mk["cost"]["maker_fill_model"] == qp.BAR_TOUCH and mk["run"]["name"] == cp.Q3_MK
    assert {k: v for k, v in mk.items() if k not in ("cost", "run")} == {k: v for k, v in ms.items() if k not in ("cost", "run")} and ms["cost"].get("maker_fill_model", qp.MAKER_IDEAL) == qp.MAKER_IDEAL  # 源场的模板没有写这个键（缺省 ideal）
    five = yaml.safe_load(cp.make_config28(root, cp.Q3_5Y, state).read_text(encoding="utf-8"))
    five_template = yaml.safe_load((REPO_ROOT / cp.TEMPLATES["five_year"]).read_text(encoding="utf-8"))
    assert five["data"] == five_template["data"] and five["panel_variant"] == five_template["panel_variant"] and five["cost"]["maker_fill_model"] == qp.BAR_TOUCH
    assert five["ai"]["folds"] == five_template["ai"]["folds"] and five["ai"]["data"]["start"] == five_template["ai"]["data"]["start"] and five["ai"]["reuse_preds"] == ["outputs/p28_ms_lgbm_24h"]
    for leg in five.get("extra_ai_legs") or []:
        assert leg["folds"] == five_template["ai"]["folds"] and leg["data"]["start"] == five_template["ai"]["data"]["start"]
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        cp.make_config28(root, cp.Q3_5Y, state)
    assert sorted(path.stem for path in (root / "configs/joint").glob("p28_*.yaml")) == sorted([cp.MH_REPLACE, cp.MS_REPLACE, cp.Q3_5Y, cp.Q3_MK])


def test_generated_replace_configs_parse_in_the_joint_layer(tree: dict[str, Any]) -> None:
    """用仓内真实源配置伪造的预测源：生成的两场主替换过联合层配置解析（窗口 / 预算 / 面板 / 集成分组 / Classic）。"""
    root = tree["root"]
    state = _state(tree, mh=CELL, ms="p28_ms_lgbm_24h")
    for name in (cp.MH_REPLACE, cp.MS_REPLACE):
        cfg = yaml.safe_load(cp.make_config28(root, name, state).read_text(encoding="utf-8"))
        params = qd.load_quad_params(cfg, run_id=name)
        assert params.stage == qd.STAGE_P28 and params.group_preds and params.internal_netting and params.maker_fill_model == "ideal" and params.spot_collateral_ratio == 0.0
        assert params.ai.folds.oos_start == params.tri.carry.oos_start and params.ai.folds.n_folds == 10
        assert params.ai.folds.purge_hours == (24 if name == cp.MH_REPLACE else 168)  # 六段里的 folds 取自来源配置（K28-6：Track 2 的隔离带 168h）
        assert params.ai.rules.resize_fraction == (0.5 if name == cp.MH_REPLACE else None) and params.reuse_preds_sha256 == tree["sha"][CELL if name == cp.MH_REPLACE else "p28_ms_lgbm_24h"]


def test_ms_aux_with_a_24h_ms_aux_is_refused_by_k26_13_and_accepted_with_a_168h_one(tree: dict[str, Any]) -> None:
    """登记与引擎校验的冲突（写于触发判定之前）：K26-13 的 ``shared_universe: true`` 要求扩展腿的 ``window.hold_hours`` 不同于主腿；主腿 REGIME_D 是 24H，
    所以 24H 的 MS_aux 在配置解析处即被拒绝（不写任何运行文件），168H 的才解析得过。"""
    root = tree["root"]
    for aux, ok in (("p28_ms_lgbm_24h", False), ("p28_ms_lgbm_168h", True)):
        for name in (cp.MS_AUX,):
            path = root / "configs/joint" / f"{name}_{aux}.yaml"
        state = _state(tree, aux=aux)
        (root / "configs/joint" / f"{cp.MS_AUX}.yaml").unlink(missing_ok=True)
        cfg = yaml.safe_load(cp.make_config28(root, cp.MS_AUX, state).read_text(encoding="utf-8"))
        assert cfg["extra_ai_legs"][0]["window"]["hold_hours"] == (168 if ok else 24) and cfg["ai"]["window"]["hold_hours"] == 24
        if ok:
            params = qd.load_quad_params(cfg, run_id=cp.MS_AUX)
            assert len(params.extra_ai) == 1 and params.extra_ai[0][0] == "ms_aux" and params.extra_budget == ("0.50x",) and params.stage == qd.STAGE_P28
        else:
            with pytest.raises(ValueError, match="shared_universe: true 要求该腿的 window.hold_hours"):
                qd.load_quad_params(cfg, run_id=cp.MS_AUX)


# ======================================================================================
# 五、横向对比的纯函数：触发判定一致性、机械判词、留档的拒绝
# ======================================================================================
def _entry(point: float, low: float, high: float) -> dict[str, Any]:
    block = {"point": point, "ci_low": low, "ci_high": high, "excludes_zero": not (low <= 0.0 <= high)}
    return {cp.BASE_TAG: {"sharpe": block, "total_return": dict(block)}, cp.MAKER_TAG: {"sharpe": dict(block)}}


def test_trigger_consistency28_compares_every_registered_reading() -> None:
    item = {"checks": {"a": True}, "passed": True, "aux_checks": None, "aux_passed": False, "median_sharpe_008": 1.5, "abs_corr_vs_t3": 0.1, "abs_corr_vs_regime_d": 0.5}
    recomputed = {"thresholds": {"x": 1.0}, "n_passed": 1, "n_candidates": 2, "MH_best": {"candidate": "a"}, "MS_best": None, "MS_aux": None,
                  "candidates": {"a": dict(item), "b": {**item, "passed": False, "checks": {"a": False}}}, "t3_reference": {"status": "ok", "n_days": 912}}
    landed = json.loads(json.dumps(recomputed))
    assert cp.trigger_consistency28(landed, recomputed) == {"consistent": True, "checks": {"thresholds": True, "n_passed": True, "MH_best": True, "MS_best": True, "MS_aux": True, "candidates": True, "t3_reference": True, "readings": True}, "diff": []}
    drifted = json.loads(json.dumps(recomputed))
    drifted["candidates"]["a"]["median_sharpe_008"] = 1.6
    drifted["candidates"]["b"]["checks"] = {"a": True}
    drifted["MH_best"]["candidate"] = "b"
    result = cp.trigger_consistency28(drifted, recomputed)
    assert not result["consistent"] and result["checks"]["MH_best"] is False and result["checks"]["readings"] is False
    assert result["diff"] == ["a.median_sharpe_008", "b 的判据"]
    assert cp.trigger_consistency28(None, recomputed)["consistent"] is False and cp.trigger_consistency28({}, recomputed)["checks"]["n_passed"] is False


def test_verdict_words_follow_the_interval() -> None:
    assert cp._verdict(_entry(0.3, 0.1, 0.5)) == "稳定改善" and cp._verdict(_entry(-0.3, -0.5, -0.1)) == "稳定退步" and cp._verdict(_entry(0.3, -0.1, 0.5)) == "证据不足"
    maker_only = {cp.MAKER_TAG: {"sharpe": {"point": -0.1, "ci_low": -0.2, "ci_high": -0.01, "excludes_zero": True}}}
    assert cp._verdict(maker_only) == "稳定退步"  # 只算过 Maker 档的对照看 Maker 档
    assert cp._verdict({cp.BASE_TAG: {"sharpe": {"point": None, "ci_low": None, "ci_high": None, "excludes_zero": False}}}) == "不可判定"


def test_plan_state_marks_a_documented_k26_13_refusal(tree: dict[str, Any]) -> None:
    root = tree["root"]
    state = _state(tree, mh=CELL, aux="p28_ms_lgbm_24h")  # 24H 的 MS_aux：辅助场触发了，但联合层 K26-13 会拒绝
    state = cp.plan_state28(root)
    assert cp.MS_AUX in state["plan"] and state["status"][cp.MS_AUX] == "pending" and state["refused"] is None
    _write(root / cp.OUT_DIR / cp.REFUSAL_FILE, json.dumps({"run": cp.MS_AUX, "error": "shared_universe: true 要求该腿的 window.hold_hours（24）不同于主 AI 腿（24）"}))
    state = cp.plan_state28(root)
    assert state["status"][cp.MS_AUX] == "refused" and state["refused"]["run"] == cp.MS_AUX and cp.refusal28(root) is not None


# ======================================================================================
# 六、登记核对（合成汇总）
# ======================================================================================
def _level(returns: np.ndarray) -> dict[str, Any]:
    return {"metrics": c22.recomputed_metrics([float(value) for value in returns]), "daily_dates": list(c22.DEV_CALENDAR), "daily_returns": [float(value) for value in returns],
            "identity_error": 1e-14, "turnover": {"monthly_one_way_turnover": 4.0}, "turnover_annual": 48.0}


def _fake_run(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "run_id": "p28_ms_lgbm_24h", "stage": ce.P28_MH_STAGE, "smoke": False, "elapsed_sec": 1.0, "model": {"kind": "lgbm", "label": "B2 LightGBM", "n_features": 42},
        "data": {"source": c25.PANEL_TEXT}, "cost": {"order": list(c24.LEVEL_TAGS), "base_tag": cp.BASE_TAG},
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "n_folds": 21, "n_days": 1918},
        "runs": {group: {"levels": {tag: _level(rng.normal(0.0005, 0.01, c22.DEV_DAYS) * (0.5 if tag == "maker" else float(tag.strip("%")) / 0.08)) for tag in c24.LEVEL_TAGS}} for group in ("g1", "g2", "g3")},
    }


def test_check_ai_input28_accepts_a_registered_shape_and_refuses_tampering(tree: dict[str, Any]) -> None:
    root, matrix = tree["root"], ce.p28_mh_load_matrix(REPO_ROOT)
    folder = root / "reports" / "indep_ai" / "p28_ms_lgbm_24h"
    summary = _fake_run(3)
    _write(folder / "summary.json", json.dumps(summary))
    _write(folder / "config_snapshot.yaml", yaml.safe_dump({"config": yaml.safe_load((AI_CONFIGS / "p28_ms_lgbm_24h.yaml").read_text(encoding="utf-8")), "resolved": {}}, allow_unicode=True, sort_keys=False))
    seals: list[dict[str, Any]] = []
    block = cp.check_ai_input28(root, "p28_ms_lgbm_24h", "run", "reports/indep_ai", matrix, seals)
    assert block["n_verified"] == 15 and block["identity"] == 1e-14 and block["n_features"] == 42 and block["tier"] == {"entry": 0.002, "exit": 0.0004, "deadband": 0.03} and block["workers"] == 1
    assert len(seals) == 1 and seals[0]["n_series"] == 15 and seals[0]["max_end"] == "2026-05-31"
    view = cp.ai_view28(summary, cp.BASE_TAG, root, None)
    assert view["groups"] == ["g1", "g2", "g3"] and view["ann_turnover"] == 48.0 and view["abs_corr_vs_t3"] is None and 0.0 < view["seed_range"]
    tampered = json.loads(json.dumps(summary))
    tampered["model"]["n_features"] = 28
    _write(folder / "summary.json", json.dumps(tampered))
    with pytest.raises(ValueError, match="特征维数"):
        cp.check_ai_input28(root, "p28_ms_lgbm_24h", "run", "reports/indep_ai", matrix, [])
    tampered = json.loads(json.dumps(summary))
    tampered["runs"]["g1"]["levels"]["0.1500%"].pop("identity_error")
    _write(folder / "summary.json", json.dumps(tampered))
    with pytest.raises(ValueError, match="没有登记账务恒等式误差"):
        cp.check_ai_input28(root, "p28_ms_lgbm_24h", "run", "reports/indep_ai", matrix, [])
    tampered = json.loads(json.dumps(summary))
    tampered["stage"] = "阶段二十七"
    _write(folder / "summary.json", json.dumps(tampered))
    with pytest.raises(ValueError, match="阶段标注"):
        cp.check_ai_input28(root, "p28_ms_lgbm_24h", "run", "reports/indep_ai", matrix, [])
    _write(folder / "summary.json", json.dumps(summary))
    snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    snapshot["config"]["folds"]["purge_hours"] = 24
    _write(folder / "config_snapshot.yaml", yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False))
    with pytest.raises(ValueError, match="配置快照与登记不符"):
        cp.check_ai_input28(root, "p28_ms_lgbm_24h", "run", "reports/indep_ai", matrix, [])
    _write(folder / "config_snapshot.yaml", yaml.safe_dump({"config": yaml.safe_load((AI_CONFIGS / "p28_ms_lgbm_24h.yaml").read_text(encoding="utf-8")), "resolved": {}}, allow_unicode=True, sort_keys=False))
    reference = {"groups": {group: {"levels": {tag: _level(np.random.default_rng(7 + index).normal(0.0005, 0.01, c22.DEV_DAYS)) for tag in c24.LEVEL_TAGS}} for index, group in enumerate(("g1", "g2", "g3"))},
                 "cost": {"levels": list(c24.LEVEL_TAGS)}, "window": {"end": "2026-05-31T23:00:00+00:00"}}
    _write(root / ce.P23_RUNS_DIR / cp.REGIME_D_RUN / "summary.json", json.dumps(reference))
    seals = []
    block = cp.regime_d28(root, seals)
    assert block["run"] == cp.REGIME_D_RUN == "p23_blend_best_regime_d" and block["identity"] == 1e-14 and len(seals) == 1
    assert set(block["daily"][cp.BASE_TAG]) == {"groups", "daily"} and set(block["views"]) == set(cp.JOINT_TAGS)
    with pytest.raises(FileNotFoundError, match="缺少参照"):
        cp.regime_d28(tmp_root_without_reference(root), [])


def tmp_root_without_reference(root: Path) -> Path:
    other = root.parent / "no_reference"
    shutil.copytree(root, other, dirs_exist_ok=True)
    (other / ce.P23_RUNS_DIR / cp.REGIME_D_RUN / "summary.json").unlink()
    return other


# ======================================================================================
# 七、落盘复现（只在全量档运行）
# ======================================================================================
def _skip_unless_landed(relative: str) -> Any:
    return pytest.mark.skipif(not (REPO_ROOT / relative).exists(), reason=f"本机没有入库的 {relative}")


@pytest.mark.historical
@_skip_unless_landed(f"outputs/{CELL}/summary.json")
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.MH_REPLACE}/summary.json")
@pytest.mark.slow
@needs_rule_sources()
def test_every_landed_phase28_joint_run_passes_the_registration_check(production_rule_sources: Any) -> None:
    state = cp.plan_state28(REPO_ROOT)
    specs = cp.joint_specs28(REPO_ROOT, state)
    assert set(specs) == set(state["landed"])
    seals: list[dict[str, Any]] = []
    for run_id in state["landed"]:
        summary = json.loads((REPO_ROOT / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))
        block = cp.check_joint_run28(REPO_ROOT, run_id, specs[run_id], summary, seals)
        assert block["n_verified"] == 15 and block["identity"] <= c24.IDENTITY_TOL and block["spot_collateral_ratio"] == 0.0 and block["netting"] and block["window"] in ("recent", "five_year")
        assert block["budget"] == "1.00x" and block["regime"] == specs[run_id]["regime"] and block["resize"] == specs[run_id]["resize"]
    assert len(seals) == len(state["landed"]) and {item["n_series"] for item in seals} == {15}


@pytest.mark.historical
@_skip_unless_landed(f"outputs/{CELL}/summary.json")
@_skip_unless_landed(f"{cp.JOINT_DIR}/{cp.MH_REPLACE}/summary.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_phase28_joint_run_check_refuses_a_tampered_run(tmp_path: Path, production_rule_sources: Any) -> None:
    state = cp.plan_state28(REPO_ROOT)
    run_id = cp.MH_REPLACE
    spec = cp.joint_specs28(REPO_ROOT, state)[run_id]
    folder = Path("reports/joint") / run_id
    shutil.copytree(REPO_ROOT / folder, tmp_path / folder)
    summary_path = tmp_path / folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert cp.check_joint_run28(tmp_path, run_id, spec, summary, [])["ai_source"] == CELL
    summary["ai"]["trading"]["entry_thresh"] = 0.0053
    summary_path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="AI 执行档"):
        cp.check_joint_run28(tmp_path, run_id, spec, summary, [])
    shutil.copy(REPO_ROOT / folder / "summary.json", summary_path)
    snapshot = yaml.safe_load((tmp_path / folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    snapshot["config"]["ai"]["trading"]["resize_fraction"] = 1.0
    (tmp_path / folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="不逐键相同"):
        cp.check_joint_run28(tmp_path, run_id, spec, json.loads(summary_path.read_text(encoding="utf-8")), [])


@pytest.mark.historical
@_skip_unless_landed(f"{cp.OUT_DIR}/comparison.json")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p28_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p28_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
