"""阶段二十六：联合统一账户层的阶段标签与 ``shared_universe`` 腿键、Track 4 配置的登记核对、5 年分支柱审计入口。

覆盖：
1. 阶段标签：``p26_*`` 前缀优先于开关标签，``p24_*`` 保持阶段二十四；本阶段登记在 ``configs/joint/`` 下的配置都能解析、不带扩展腿，
   5 年窗两场与近期窗 ``p26_q3_carry`` 的窗口 / 面板 / 轧差 / Maker / Carry 段与横向对比模块的登记逐项一致；
2. ``extra_ai_legs`` 条目的 ``shared_universe`` 腿键（缺省关）：关着时币池必须与主腿不同；开着时放行同币池、只要求预测跨度不同；
   不是布尔值即拒绝；
3. 5 年纯规则参照的配置（窗口 / 面板）与分支柱审计入口（窗口常量、输出路径、拒绝覆盖、缺账本即退出）；
4. 联合层冒烟（慢）：``p26_q3_carry`` 在合成行情上端到端跑通。
"""
from __future__ import annotations

import copy
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

import scripts.audit_phase26_t3_regime_5y as audit26
from src.config import REPO_ROOT, load_config
from src.joint import compare_p24 as c24
from src.joint import compare_p26 as cp
from src.joint import quad_pipeline as qd
from src.joint import quad_pillar as qp
from test_phase12a_quad_and_tcn import P26_JOINT_CONFIGS, read
from test_phase25_joint_v3 import budget_entry, cfg_with_extras

JOINT_DIR = REPO_ROOT / "configs" / "joint"
MATRIX24 = yaml.safe_load((REPO_ROOT / c24.MATRIX_PATH).read_text(encoding="utf-8"))
FIVE_Y = ("2021-03-01T00:00:00+00:00", "2026-05-31T23:00:00+00:00")
RECENT = ("2023-12-01T00:00:00+00:00", "2026-05-31T23:00:00+00:00")


def _load(name: str) -> tuple[qd.QuadParams, dict[str, Any]]:
    cfg = read(JOINT_DIR / f"{name}.yaml")
    params = qd.load_quad_params(cfg, run_id=name)
    return params, yaml.safe_load(qd.snapshot(cfg, params))["resolved"]


def test_p26_run_ids_carry_the_phase26_label_and_every_registered_config_parses() -> None:
    assert P26_JOINT_CONFIGS and all((JOINT_DIR / f"{name}.yaml").is_file() for name in P26_JOINT_CONFIGS)
    assert sorted(path.stem for path in JOINT_DIR.glob("p26_*.yaml")) == sorted(P26_JOINT_CONFIGS)
    for name in P26_JOINT_CONFIGS:
        cfg = load_config(JOINT_DIR / f"{name}.yaml")
        params = qd.load_quad_params(cfg, run_id=name)
        assert params.stage == qd.STAGE_P26 and cfg["run"]["name"] == name, name
        assert params.extra_ai == () and params.tri.carry.cost.fee_perp_one_way == 0.0008, name
    assert qd.load_quad_params(read(JOINT_DIR / "p24_q_regd_10_net.yaml"), run_id="p24_q_regd_10_net").stage == qd.STAGE_P24
    assert qd.load_quad_params(read(JOINT_DIR / "p24_q_regd_10_net.yaml"), run_id="p26_anything").stage == qd.STAGE_P26  # 前缀优先
    assert qd.STAGE_P26.startswith("阶段二十六") and cp.STAGE.startswith("阶段二十六") and "shared_universe" in qd.XAI_SECTION_KEYS


def test_registered_joint_configs_match_the_registered_windows_rules_and_models() -> None:
    spec = cp.joint_specs26(cp.load_matrix(REPO_ROOT), MATRIX24, ["p26_q3_carry", cp.Q3_MK, cp.Q3_5Y], "p26_q3_carry", slow_source=None)
    for run_id in (cp.Q_BASE_5Y, cp.BASELINE_5Y, "p26_q3_carry"):
        params, resolved = _load(run_id)
        window = RECENT if spec[run_id]["window"] == "recent" else FIVE_Y
        carry = resolved["carry"]
        assert (carry["oos_start"], carry["oos_end"]) == window, run_id
        panel, panel_start = (("p25_dev_carry_5y_panels/panel", "2020-07-01") if window == FIVE_Y else ("p23_dev_t3_panels/panel", "2022-11-01"))
        assert str(carry["perp_panel_dir"]).replace("\\", "/").endswith(panel) and str(carry["panel_start"]).startswith(panel_start), run_id
        root = f"outputs/{panel.rsplit('/', 1)[0]}/"
        assert (str(carry["spot_panel_dir"]), str(resolved["oi_rev"]["metrics_panel_dir"])) == (f"{root}spot_panel", f"{root}metrics_panel"), run_id
        assert (resolved["oi_rev"]["perp_panel_dir"], resolved["cta"]["panel_dir"]) == (f"outputs/{panel}", f"outputs/{panel}") and resolved["oi_rev"]["panel_start"] == carry["panel_start"], run_id
        ai_block = resolved["ai"]
        assert (ai_block["folds"]["oos_start"], ai_block["folds"]["oos_end"]) == window and int(ai_block["folds"]["n_folds"]) == (21 if window == FIVE_Y else 10), run_id
        assert [path.name for path in params.reuse_preds] == spec[run_id]["ai_sources"] and ai_block["group_preds_mode"] is True, run_id
        pinned = ai_block["reuse_preds_sha256"]
        assert sorted(pinned) == ["g1", "g2", "g3"] and all(isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef") for value in pinned.values()), run_id
        assert bool(resolved.get("internal_netting", False)) is spec[run_id]["netting"] and resolved.get("maker_fill_model", "ideal") == spec[run_id]["maker"], run_id
        assert {key: carry["rules"][key] for key in spec[run_id]["carry_rules"]} == spec[run_id]["carry_rules"], run_id
        assert float(ai_block["trading"]["target_vol_ann"]) == pytest.approx(spec[run_id]["budget"]["target_vol_ann"]), run_id
        assert (ai_block["trading"].get("regime_scale_mode") == "defensive") is (spec[run_id]["ai_rules"] != "a3_legacy"), run_id


def test_shared_universe_lets_a_different_horizon_leg_share_the_pool() -> None:
    base = read(JOINT_DIR / "p12a_quad_q1_ai06.yaml")  # cfg_with_extras 缺省叠加在这份配置上：条目必须与它同窗
    assert int(base["ai"]["window"]["hold_hours"]) == 24
    same_pool = budget_entry(base, name="slow_ai", budget="0.50x")
    same_pool["universe"] = copy.deepcopy(base["ai"]["universe"])
    with pytest.raises(ValueError, match="universe 配置必须与主 AI 腿不同"):
        qd.load_quad_params(cfg_with_extras([same_pool]), run_id="p26_q3_slow")
    with pytest.raises(ValueError, match="universe 配置必须与主 AI 腿不同"):
        qd.load_quad_params(cfg_with_extras([{**same_pool, "shared_universe": False}]), run_id="p26_q3_slow")
    with pytest.raises(ValueError, match="shared_universe: true 要求该腿的 window.hold_hours"):
        qd.load_quad_params(cfg_with_extras([{**same_pool, "shared_universe": True}]), run_id="p26_q3_slow")
    with pytest.raises(ValueError, match="shared_universe 只能是 true / false"):
        qd.load_quad_params(cfg_with_extras([{**same_pool, "shared_universe": "yes", "window": {**same_pool["window"], "hold_hours": 72}}]), run_id="p26_q3_slow")
    slow = {**same_pool, "shared_universe": True, "window": {**same_pool["window"], "hold_hours": 72}}
    params = qd.load_quad_params(cfg_with_extras([slow]), run_id="p26_q3_slow")
    assert [name for name, _ in params.extra_ai] == ["slow_ai"] and params.extra_budget == ("0.50x",) and params.extra_cfg[0]["window"]["hold_hours"] == 72
    assert params.extra_ai[0][1].window.hold_hours == 72 and params.extra_ai[0][1].universe == params.ai.universe  # 同币池、不同预测跨度
    with pytest.raises(ValueError, match="shared_universe: true 要求该腿的 window.hold_hours"):
        qd.load_quad_params(cfg_with_extras([{**slow, "window": {**slow["window"], "hold_hours": "24"}}]), run_id="p26_q3_slow")
    different = budget_entry(base, name="slow_ai", budget="0.50x")  # 币池不同：腿键缺省也能解析
    assert [name for name, _ in qd.load_quad_params(cfg_with_extras([different]), run_id="p26_q3_slow").extra_ai] == ["slow_ai"]


def test_the_five_year_rule_reference_and_its_audit_entry_are_registered(tmp_path: Path) -> None:
    cfg = read(REPO_ROOT / "configs" / "portfolio" / "p26_t3_5y.yaml")
    assert cfg["run"]["name"] == "p26_t3_5y" and cfg["run"]["reports_dir"] == "reports/portfolio"
    assert (cfg["data"]["start"], cfg["data"]["oos_start"], cfg["data"]["oos_end"], cfg["data"]["end"]) == ("2020-07-01", "2021-03-01", "2026-05-31 23:00:00", "2026-05-31 23:00:00")
    assert all(value.startswith("outputs/p25_dev_carry_5y_panels/") for value in (cfg["data"]["panel_dir"], cfg["data"]["spot_panel_dir"], cfg["data"]["metrics_panel_dir"]))
    reference = read(REPO_ROOT / "configs" / "portfolio" / "p23_ref_t3_dev.yaml")
    for section in ("cta", "carry", "oi_rev", "cost", "portfolio"):  # 风险与规则逐字相同（T3_ASVOL 原锁定配置），只换面板与窗口
        assert cfg[section] == reference[section], section
    matrix = cp.load_matrix(REPO_ROOT)
    assert [str(item["id"]) for item in matrix["track4a_5y_full_stress"]["mandatory_runs"]] == [cp.T3_5Y, cp.Q_BASE_5Y, cp.BASELINE_5Y]
    assert audit26.REFERENCE == cp.T3_5Y and audit26.WINDOW == (date(2021, 3, 1), date(2026, 5, 31), 1918)
    assert audit26.AUDIT_DIR == "reports/portfolio/phase26_t3_5y" and (f"{audit26.AUDIT_DIR}/{audit26.AUDIT_JSON}") == cp.T3_5Y_AUDIT
    assert matrix["track4a_5y_full_stress"]["mandatory_runs"][0]["audit_report"] == f"{audit26.AUDIT_DIR}/{audit26.AUDIT_MD}"
    assert audit26.LEDGER_CSV == f"outputs/{cp.T3_5Y}/hourly_ledger.csv" and audit26.CONFIG_SNAPSHOT == f"{cp.T3_5Y_DIR}/config_snapshot.yaml"
    (tmp_path / audit26.AUDIT_DIR).mkdir(parents=True)
    (tmp_path / audit26.AUDIT_DIR / audit26.AUDIT_MD).write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="拒绝覆盖"):
        audit26.main(["--root", str(tmp_path)])
    (tmp_path / audit26.AUDIT_DIR / audit26.AUDIT_MD).unlink()
    with pytest.raises(SystemExit, match="找不到参照账本"):
        audit26.main(["--root", str(tmp_path)])


@pytest.mark.slow
def test_joint_smoke_run_of_the_carry_q_v3_config_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    summary = qd.run_phase12a_quad(load_config(JOINT_DIR / "p26_q3_carry.yaml"), smoke=True, save=False, stress=False, run_id="p26_smoke_unit", write_report=False)
    out = capsys.readouterr().out
    assert summary["stage"] == qd.STAGE_P26 and summary["data"]["smoke"] is True and "冒烟模式" in out and "全部产物已写入" not in out
    assert summary["ai"]["group_preds_mode"] == qd.GROUP_MODE_SMOKE and summary["units"] == ["g1", "g2", "g3"] and summary["window"]["n_units"] == 3
    assert summary["cost"]["stress_levels"] == [0.0005, 0.0008, 0.001, 0.0015]


def test_netting_identity_bound_equals_the_registered_constant_on_the_recent_window_and_scales_beyond_it() -> None:
    assert qp.netting_identity_tol(qp.NETTING_TOL_HOURS, 2.78) == qp.NETTING_TOL and qp.netting_identity_tol(120, 1.0) == qp.NETTING_TOL  # 近期窗 / 合成世界：就是注册常数
    five = qp.netting_identity_tol(46_032, 5.0)  # 5 年窗 46,032 小时、期末权益 5 倍：按两者放大
    assert five == pytest.approx(qp.NETTING_TOL * 46_032 / qp.NETTING_TOL_HOURS * 5.0 / qp.NETTING_TOL_EQUITY) and five > 1.3e-13
    assert qp.netting_identity_tol(46_032, qp.NETTING_TOL_EQUITY) == pytest.approx(qp.NETTING_TOL * 46_032 / qp.NETTING_TOL_HOURS)


@pytest.mark.slow
def test_quad_level_asserts_the_netting_identity_against_the_window_aware_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    real_check = qp.quad_account_check

    def noisy_check(ledger: Any, *, initial_equity: float) -> dict[str, float]:  # 把轧差恒等式的残差伪造成 1.3e-13（5 年窗 g2 组 0.08% 档的实测值）
        out = real_check(ledger, initial_equity=initial_equity)
        if "max_netting_identity_error" in out:
            out["max_netting_identity_error"] = out["max_attribution_error"] = 1.3e-13
        return out

    cfg = load_config(JOINT_DIR / "p26_q3_carry.yaml")
    monkeypatch.setattr(qp, "quad_account_check", noisy_check)
    with pytest.raises(RuntimeError, match="轧差恒等式上限 1.000e-13"):  # 合成世界只有几百小时：上限就是注册常数，1.3e-13 被拒绝
        qd.run_phase12a_quad(cfg, smoke=True, save=False, stress=False, run_id="p26_smoke_unit", write_report=False)
    monkeypatch.setattr(qp, "netting_identity_tol", lambda n_hours, end_equity: 3.0e-13)  # 上限放大后同一残差放行
    summary = qd.run_phase12a_quad(cfg, smoke=True, save=False, stress=False, run_id="p26_smoke_unit", write_report=False)
    assert summary["stage"] == qd.STAGE_P26 and summary["netting"] is not None
