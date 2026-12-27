"""阶段二十八 Track 4 的条件触发与条件场配置（docs/PHASE28_REGISTER.md 第 3.5 节 / 第 5 节、口径 K28-14）与联合层的阶段标签（K28-16）。

覆盖：
1. **登记**：``compare_p28.py`` 进 ``JOINT_MODULES``、``P28_JOINT_CONFIGS`` 与 ``configs/joint/`` 的 p28 配置一一对应、入口 ``scripts/run_phase28_track4.py`` 在位、
   ``run_id`` 以 ``p28_`` 开头的联合运行记阶段二十八（其余前缀的标注不变）；
2. **纯函数的机械判定**：``q3_plan28`` 的真值表（三个胜出者各看一项；任一近期窗 ``Q_v3`` 落盘 → 触价 Maker 与 5 年窗）、``best_classic_q3_28`` 的同分取舍；
3. **预测源 → AI 段**（伪造树）：Track 1 ``weighted`` 格读自己落盘的组级预测与汇总登记的 ``rules``、``macro_gate`` 格按登记拒绝、Track 3 格读它的融合运行、
   训练 / 融合运行读其配置；六段取自来源配置、窗口换成模板的尾部子窗、预算键缩放并核对来源是 1.00×、三份组级文件 SHA-256 钉进配置；
4. **配置生成**（伪造树 + 仓内模板）：三个主替换 / 辅助场与两个衍生场的逐键形状、Classic 显式 0.0、拒绝覆写与未触发；用仓内真实源配置生成的
   ``p28_q3_mh_replace`` / ``p28_q3_ms_replace`` 过联合层配置解析；``p28_q3_ms_aux`` 的 ``shared_universe: true`` 在 24H 的 MS_aux 上被 K26-13 拒绝、
   168H 的 MS_aux 才能解析（登记与引擎校验的冲突，留研发团队裁定）。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import REPO_ROOT
from src.indep_ai import cells as ce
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
    assert (REPO_ROOT / "scripts" / "run_phase28_track4.py").is_file()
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
    assert section["trading"] == tree["rules"]  # 1.00×：规则 = 格汇总登记的 rules（含 D 0.5× / R0_DEF / execution_watch）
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
