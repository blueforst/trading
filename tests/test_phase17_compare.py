"""阶段十七-ENG：公共底座 ``eval_common``、缩放后死区验证报告 ``compare_p17`` 与入口 ``scripts/compare_phase17.py``。

伪造入库树上的手算核对与拒绝路径（报告的归因重放用注入的伪造结果；真实的带追踪重放由阶段十六的测试与落地复现用例覆盖）。
"""
from __future__ import annotations

import ast
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
from landed_paths import write_rule_source
import yaml

import src.indep_ai as src_indep_ai
import test_phase14_g2 as T14
import test_phase9_indep_ai as T9
from scripts.compare_phase17 import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p16 as c16
from src.indep_ai import compare_p17 as cp
from src.indep_ai import compare_p9 as c9
from src.indep_ai import eval_common as ec
from src.indep_ai import pipeline as ai
from src.indep_ai import report as ar
from src.indep_ai import turnover as tv
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}
GROUPS = ("g1", "g2", "g3")
TAGS = (("0.0500%", 0.9), ("0.0800%", 1.0), ("0.1000%", 1.15), ("0.1500%", 1.35), ("maker", 0.8))
MADE = {  # 每个模型的构造：修复前 / 修复后三个集成组的全窗净夏普目标、月度单边换手、与规则的 β
    "G2-0": {"before": (0.70, 0.85, 1.00), "after": (0.72, 0.86, 1.01), "turnover": 5.0, "beta": 0.05},
    "M0": {"before": (0.90, 1.00, 1.10), "after": (0.88, 0.98, 1.08), "turnover": 9.0, "beta": 0.10},
    "M2": {"before": (1.10, 1.20, 1.30), "after": (1.05, 1.15, 1.25), "turnover": 12.0, "beta": 0.12},
    "C0-seq": {"before": (1.00, 1.10, 1.20), "after": (1.02, 1.13, 1.24), "turnover": 8.0, "beta": 0.08},
}
RUN_OF = {"before": {code: before for code, before, _ in cp.P17_RUNS}, "after": {code: after for code, _, after in cp.P17_RUNS}}


# ======================================================================================
# 一、公共底座：双向 AST 隔离、不导入 compare_p9、compare_p9 全量 re-export
# ======================================================================================
def test_eval_common_is_the_isolated_common_base_and_compare_p9_re_exports_it():
    common, package = REPO_ROOT / "src" / "indep_ai" / "eval_common.py", src_indep_ai
    assert common.exists() and len(common.read_text(encoding="utf-8").splitlines()) < 900
    for name in ("eval_common.py", "compare_p17.py"):
        texts = T9.string_constants(REPO_ROOT / "src" / "indep_ai" / name)
        hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in texts if token in text})
        assert not hits, f"{name} 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"  # 读纯规则本地逐日净值的例外只留在 compare_p9
    assert src_roots(imported_modules(common)) <= SHARED | {"src.indep_ai"}
    assert src_roots(imported_modules(REPO_ROOT / "src" / "indep_ai" / "compare_p17.py")) <= SHARED | {"src.indep_ai"}
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / "compare_phase17.py")) <= SHARED | {"src.indep_ai"}
    imported = {node.module for node in ast.walk(ast.parse(common.read_text(encoding="utf-8"))) if isinstance(node, ast.ImportFrom)}
    assert not any(module and module.endswith("compare_p9") for module in imported)  # 公共底座不得反向依赖阶段专属模块
    helpers = [name for name in dir(ec) if not name.startswith("__")]
    moved = [name for name in helpers if getattr(c9, name, None) is not None]
    assert set(ec.__all__) <= set(moved) and len(ec.__all__) >= 30 and len(moved) >= 70
    for name in ("_read_summary", "load_ai_run", "block_bootstrap", "paired_block_bootstrap", "_paired_boot", "g2_core_checks", "G2_PROMOTION", "G2_CHECK_LABELS"):
        assert getattr(c9, name, None) is getattr(ec, name), name  # 既有导入路径 compare_p9.<名字> 指向同一个对象
    assert all(getattr(c9, name, None) is getattr(ec, name) for name in ec.__all__)  # 公共底座只住在 eval_common：compare_p9 逐个 re-export 同一个对象，不重新定义
    assert sorted(package.__all__) == sorted(name[:-3] for name in T9.INDEP_MODULES if name != "__init__.py")  # 模块集合锁与包的 __all__ 同步
    lines = len((REPO_ROOT / "src" / "indep_ai" / "compare_p9.py").read_text(encoding="utf-8").splitlines())
    # 维护提示（返工复验：不再当硬门槛）：这里原先锁「compare_p9.py 的行数 ≤ 抽出公共底座后的预算」，本意是守「公共底座抽出后不回涨」；可纯规则
    # 来源的可信登记与来源核验只能住在 compare_p9（全仓库唯一允许出现纯规则入库 / 本地明细路径的例外模块，挪去别的模块会撞 AST 隔离锁），
    # 每加固一次就得改一次常数。要守的东西改由上一行的对象同一性逐个核对；行数只提示。
    print(
        f"\n[维护提示] compare_p9.py 现有 {lines} 行，比阶段十七抽出公共底座时的预算 {6727 - 400} 行多 {lines - (6727 - 400)} 行"
        "（返工 05 的来源可信登记、返工复验 E 的先比大小与读写记账）。新增的阶段对比逻辑各住各的模块（compare_p17 ~ compare_p22），不往 compare_p9 里追加。"
    )


FUNCTION_LABELS = [  # p14_promotion / p15_promotion / p16_promotion 原先逐项手写的六条文案（换手一条带「21 折」前缀，与登记表 P14_CHECKS 差一个前缀）
    "21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +0.15", "2023-12 ~ 2026-05 子时代 0.08% 档中位净夏普 ≥ 0.80", "种子组净夏普极差（max − min）低于 G2-0",
    "21 折年化单边换手 ≤ 90.0×", "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）", "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过",
]


def test_g2_core_checks_is_the_shared_six_gate_function():
    defaults = ec.g2_core_checks(gain=0.2, recent=0.9, spread=0.1, base_spread=0.2, turnover=80.0, rho=0.1, correlation_complete=True, gate_1="passed", sealed=True)
    assert [check["label"] for check in defaults.values()] == FUNCTION_LABELS == [label for _, label in ec.G2_CHECK_LABELS] and all(check["passed"] for check in defaults.values())
    assert [key for key, _ in c9.P14_CHECKS] == list(defaults) and [label for key, label in c9.P14_CHECKS if key != "turnover"] == FUNCTION_LABELS[:3] + FUNCTION_LABELS[4:]
    assert defaults["turnover"]["ceiling"] == 90.0 and defaults["gate_1"]["sealed"] is True
    assert ec.G2_PROMOTION == c9.P14_PROMOTION == dict(c16.P16_PROMOTION) == {**c9.P15_PROMOTION, "luna_loss_cut": 0.4}  # 阶段十五的登记块少一条第 7 项的常数
    failed = ec.g2_core_checks(gain=None, recent=0.5, spread=0.3, base_spread=0.2, turnover=95.0, rho=0.25, correlation_complete=False, gate_1="failed", sealed=False)
    assert not any(check["passed"] for check in failed.values()) and failed["sharpe_gain"]["value"] is None  # 缺值一律不通过
    edge = ec.g2_core_checks(gain=0.15, recent=0.80, spread=0.2, base_spread=0.2, turnover=90.0, rho=0.20, correlation_complete=True, gate_1="passed", sealed=True)
    assert [key for key, check in edge.items() if check["passed"]] == ["sharpe_gain", "recent_sharpe", "turnover", "corr", "gate_1"]  # 种子极差要「低于」参照，相等不过
    custom = ec.g2_core_checks(gain=0.0, recent=0.0, spread=0.0, base_spread=1.0, turnover=0.0, rho=0.0, correlation_complete=True, gate_1="passed", sealed=True,
                               thresholds={"sharpe_gain": 0.25, "recent_sharpe": 0.5, "turnover_max": 45.0, "abs_corr": 0.1, "luna_loss_cut": 0.4}, recent_label="X", overlap_label="Y")
    assert custom["sharpe_gain"]["label"] == "21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +0.25" and custom["turnover"]["label"] == "21 折年化单边换手 ≤ 45.0×"
    assert custom["recent_sharpe"]["label"] == "X 子时代 0.08% 档中位净夏普 ≥ 0.50" and custom["corr"]["label"].endswith("（重叠窗 Y）")


# ======================================================================================
# 二、伪造入库树：八场运行 + 纯规则参照 + 注入的归因结果
# ======================================================================================
def _summary(run_id: str, series: dict[str, list[float]], turnover: float, *, deadband: dict[str, Any] | None, reused: dict[str, Any] | None, suppressed: int) -> dict[str, Any]:
    days = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]
    runs = {}
    for i, (group, values) in enumerate(series.items()):
        sharpe = float(bt.sharpe_of(np.asarray(values)))
        tags = {tag: T14._p14_level(sharpe * factor, turnover * (1.0 + 0.1 * i)) for tag, factor in TAGS}
        tags["0.0800%"].update(daily_dates=days, daily_returns=list(values), counts={"n_decisions": 5000, "n_orders": 300, "n_fills": 300, "n_suppressed_resize": (suppressed + 7 * i) if suppressed else 0})
        members = {str(seed): [{"fold": k, "best_epoch": 3, "n_epochs": 9, "val_loss": 0.30, "seconds": 1.0, "peak_gpu_mb": 69.0, "peak_rss_mb": 100.0} for k in range(21)]
                   for seed in c9.P11_LOCKED_GROUPS[i]}
        runs[group] = {"levels": tags, "phases": {}, "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05, "icir": 0.2, "n_periods": 10}}}, "training": {"folds": [], "members": members}}
    phases = {str(hour): {"metrics": {"sharpe": {"median": 1.0, "min": 0.9, "max": 1.1}}} for hour in bt.PHASE_HOURS}
    return {
        "run_id": run_id, "run_name": run_id, "smoke": False, "stage": ai.STAGE_P17 if deadband is not None else "阶段十三-A（fixture）", "seeds": list(series), "median_seed": "g2",
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "n_days": len(days), "n_folds": 21},
        "cost": {"order": [tag for tag, _ in TAGS], "base_tag": "0.0800%"}, "phase_order": [str(hour) for hour in bt.PHASE_HOURS],
        "model": {"kind": "mlp_multitask", "label": "fixture", "detail": "fixture", "n_params": 9637, "params": dict(c9.P14_MLP_PARAMS_LOCKED), "n_features": 28},
        "aggregate": {"levels": {tag: {"metrics": {"sharpe": 0.0}} for tag, _ in TAGS}, "phases": phases, "diagnostics": {}, "yearly": []}, "runs": runs,
        "mapping": {"decision_hours": 24, "signal_mode": "cs_demean", "weight_state_mode": "mtm", "net_exposure_cap": 0.2, "portfolio_vol_target_ann": 0.15},
        "label_mode": "cs_residual", "funding_filter": {"cap": 0.0008, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True},
        "ensemble": {"averaging": "raw_equal_weight", "n_groups": 3, "groups": [
            {"id": group, "seeds": list(c9.P11_LOCKED_GROUPS[i]), "members": [{"seed": s, "source": None, "n_predictions": 100, "rank_ic": 0.05} for s in c9.P11_LOCKED_GROUPS[i]]}
            for i, group in enumerate(GROUPS)]},
        "reused_predictions_from": reused, "calibration": None,
        "upgrade": {"train_pool": None, "crash_guard": None, "extended_features": None, "label_mode": "cs_residual", "blend": None},
        "deadband_post_scale": deadband,
    }


def _snapshot(run_id: str, *, switch: bool) -> dict[str, Any]:
    trading: dict[str, Any] = {"entry_thresh": 0.0020, "exit_thresh": 0.0004, "rebalance_deadband": 0.03}
    if switch:
        trading[cp.SWITCH] = True
    return {"config": {
        "run": {"name": run_id}, "data": {"panel_dir": f"{c9.DETAILS_DIR}/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
        "model": {"kind": "mlp_multitask", "params": dict(c9.P14_MLP_PARAMS_LOCKED)}, "trading": trading,
    }}


def _tree(root: Path) -> dict[str, dict[str, list[float]]]:
    rng = np.random.default_rng(17)
    near_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    near_nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, len(near_days)))
    rule_dates = [day.strftime("%Y-%m-%d") for day in near_days]
    (root / c9.DETAILS_DIR / c9.P13_RULE_RUN).mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": rule_dates, c9.NAV_COLUMN: near_nav}).write_csv(root / c9.DETAILS_DIR / c9.P13_RULE_RUN / "daily_nav.csv")
    write_rule_source(root, c9.P13_RULE_RUN)
    (root / c9.RULE_DIR / c9.P13_RULE_RUN).mkdir(parents=True, exist_ok=True)
    (root / c9.RULE_DIR / c9.P13_RULE_RUN / "summary.json").write_text(json.dumps({
        "stress": [{"cost_one_way": 0.0008, "tag": "0.0800%", **{k: 0.1 for k in c9.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{k: 0.1 for k in c9.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(near_nav)},
        "config_line": "fixture", "metrics": {**{k: 0.1 for k in c9.METRIC_KEYS}, "total_return": float(near_nav[-1] - 1.0)}, "pillars": {}, "yearly": [],
    }), encoding="utf-8")
    rule = {day: value / prev - 1.0 for day, value, prev in zip(rule_dates[1:], near_nav[1:], near_nav[:-1], strict=True)}
    series: dict[str, dict[str, list[float]]] = {"before": {}, "after": {}}
    for code, spec in MADE.items():
        for side in ("before", "after"):
            made = {group: T14._returns_with_target(rng, target, -0.05, spec["beta"], rule) for group, target in zip(GROUPS, spec[side], strict=True)}
            series[side][code] = made
            run_id = RUN_OF[side][code]
            folder = root / c9.AI_DIR / run_id
            folder.mkdir(parents=True, exist_ok=True)
            block = None if side == "before" else {"rule": bt.DEADBAND_POST_SCALE_RULE, "rebalance_deadband": 0.03, "n_suppressed_resize": {g: 100 + 7 * i for i, g in enumerate(GROUPS)}}
            reused = None if side == "before" else {"dir": f"{c9.DETAILS_DIR}/{RUN_OF['before'][code]}", "run_id": RUN_OF["before"][code], "granularity": "ensemble_group", "n_predictions_per_group": 100}
            summary = _summary(run_id, made, spec["turnover"], deadband=block, reused=reused, suppressed=0 if side == "before" else 100)
            (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot(run_id, switch=side == "after"), sort_keys=False), encoding="utf-8")
    return series
def _bucket(n_fills: int, fee: float, realized: float = 0.0) -> dict[str, Any]:
    return {"n_fills": n_fills, "n_legs": n_fills, "fees": fee, "realized": realized, "share_fees": 0.0, "median_notional_per_fill": 0.01 if n_fills else 0.0}


def _fake_replay(calls: list[str], *, after_mechanical: int = 0) -> Any:
    """注入的归因结果：修复前每组有 100 + 10 i 腿机械自磨损（原标签另有 30 + 5 i 腿缩放后确实出了死区）；修复后严格口径为 0，
    原标签的残余 40 + 5 i 腿逐腿等于精确分类的「缩放变了」。``after_mechanical`` 让修复后也带上机械自磨损（拒绝路径用）。"""

    def mode(mech_n: int, mech_fee: float, other_n: int, other_fee: float, other_label: str) -> dict[str, Any]:
        triggers: dict[str, Any] = {tv.T_OPEN: _bucket(500, 0.2), tv.T_RESIZE_STATE: _bucket(200, 0.1)}
        if mech_n:
            triggers[tv.T_RESIZE_OTHER] = _bucket(mech_n, mech_fee, -0.01)
        if other_n:
            triggers[other_label] = _bucket(other_n, other_fee)
        resize_fee = 0.1 + mech_fee + other_fee
        return {
            "n_fills": 700 + mech_n + other_n, "fees": 0.3 + mech_fee + other_fee, "notional": 40.0,
            "identity": {"notional": 0.0, "fees": 0.0, "realized": 0.0}, "n_label_mismatch": 0, "n_unmatched": 0,
            "by_group": {tv.G_ACTIVE: {"n_fills": 500, "fees": 0.2, "share_fees": 0.4}, tv.G_ACCOUNT: {"n_fills": 200 + mech_n + other_n, "fees": resize_fee, "share_fees": 0.6}},
            "by_kind": {"open": {"n_fills": 500, "fees": 0.2, "share_fees": 0.4}, bt.RESIZE: {"n_fills": 200 + mech_n + other_n, "fees": resize_fee, "share_fees": 0.6}},
            "by_trigger": triggers,
        }

    def replay(root: Path, run_id: str) -> dict[str, dict[str, Any]]:
        calls.append(run_id)
        after = run_id in RUN_OF["after"].values()
        out: dict[str, dict[str, Any]] = {}
        for i, group in enumerate(GROUPS):
            if after:
                mech_n = after_mechanical * (i + 1)
                out[group] = {"precise": mode(mech_n, 0.005 * mech_n, 40 + 5 * i, 0.02, tv.T_RESIZE_RESCALE), "phase16": mode(mech_n, 0.005 * mech_n, 40 + 5 * i, 0.02, tv.T_RESIZE_OTHER)}
            else:
                n = 100 + 10 * i
                out[group] = {"precise": mode(n, 0.01 * (i + 1), 0, 0.0, tv.T_RESIZE_RESCALE), "phase16": mode(0, 0.0, n + 30 + 5 * i, 0.01 * (i + 1) + 0.003, tv.T_RESIZE_OTHER)}
        return out

    return replay


@pytest.fixture(scope="module")
def landed_p17(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], list[str]]:
    root = tmp_path_factory.mktemp("p17_tree")
    _tree(root)
    calls: list[str] = []
    built = cp.build_deadband_report(root, gate_1="passed", gate_1_note="fixture", created_at=datetime(2026, 12, 18, tzinfo=UTC), replay=_fake_replay(calls))
    return root, built, calls


@pytest.mark.slow
def test_deadband_report_on_the_fabricated_tree(landed_p17) -> None:
    root, built, calls = landed_p17
    data = built["data"]
    assert len(calls) == 8 and sorted(calls) == sorted([*RUN_OF["before"].values(), *RUN_OF["after"].values()])  # 八场各重放一次
    assert data["gate_1"] == "passed" and data["sealed"] and data["switch"] == "deadband_post_scale" and data["rebalance_deadband"] == 0.03
    assert data["mechanical"]["n_ledgers"] == 12 and data["mechanical"]["passed"] is True  # 手算：每场 (100 + 10 i) 腿、手续费 0.01 × (1 + 2 + 3)
    assert data["mechanical"]["before"] == {"n_legs": 1320, "n_fills": 1320, "fees": pytest.approx(0.24), "realized": pytest.approx(-0.12), "median_notional_per_fill": pytest.approx(0.01)}
    assert data["mechanical"]["after"] == {"n_legs": 0, "n_fills": 0, "fees": 0.0}
    for code in cp.P17_CODES:  # 修复后：原标签的残余逐组等于精确分类的「缩放变了」，手续费相同
        after = data["attribution"]["after"][code]
        assert [after["legacy_label"][g]["n_legs"] for g in GROUPS] == [40, 45, 50] == [after["rescale"][g]["n_legs"] for g in GROUPS]
        assert all(after["legacy_label"][g]["fees"] == pytest.approx(after["rescale"][g]["fees"]) for g in GROUPS)
    assert "12 条基准档账本上，机械自磨损（严格口径）修复前合计 1,320 笔成交 / 1,320 腿" in data["answers"]["mechanical"]  # 文字里的数全部来自 data
    assert "修复后 0 笔 / 0 腿、手续费 0.0000" in data["answers"]["mechanical"] and "已实现价格损益合计 -0.1200" in data["answers"]["mechanical"]
    assert "nan" not in json.dumps(data["answers"], ensure_ascii=False) and "None" not in json.dumps(data["answers"], ensure_ascii=False)
    for side in ("before", "after"):  # 绩效总览与入库汇总逐项对得上：毛盈亏 = 净盈亏 + 手续费，年化换手 = 12 × 月换手（三组 1.0 / 1.1 / 1.2 倍的中位）
        for code in cp.P17_CODES:
            perf = data["performance"][side][code]
            assert perf["run_id"] == RUN_OF[side][code] and abs(perf["gross"]["median"] - (perf["net"]["median"] + perf["fees"]["median"])) < 1e-12
            assert len(perf["sharpe"]["values"]) == 3 and abs(perf["turnover"]["median"] - 12.0 * MADE[code]["turnover"] * 1.1) < 1e-9
    gates = data["promotion"]["candidates"]
    reference = gates["G2-0"]["vs_g2_0"]
    assert reference["checks"]["sharpe_gain"]["value"] == 0.0 and not reference["checks"]["sharpe_gain"]["passed"] and not reference["checks"]["seed_range"]["passed"]  # 参照对自己
    assert reference["checks"]["turnover"]["passed"] and reference["checks"]["gate_1"]["passed"] and reference["checks"]["corr"]["passed"]  # 12 × 5 × 1.1 = 66 ≤ 90
    assert reference["checks"]["recent_sharpe"]["value"] == data["eras"]["after"]["G2-0"]["sharpe"]["median"] and reference["checks"]["recent_sharpe"]["passed"] == (reference["checks"]["recent_sharpe"]["value"] >= 0.80)
    assert not gates["M2"]["vs_g2_0"]["checks"]["turnover"]["passed"] and gates["M2"]["vs_g2_0"]["checks"]["turnover"]["value"] == pytest.approx(12.0 * 12.0 * 1.1)
    own = gates["G2-0"]["own"]
    assert own["gain"] == pytest.approx(data["performance"]["after"]["G2-0"]["sharpe"]["median"] - data["performance"]["before"]["G2-0"]["sharpe"]["median"])
    assert not own["checks"]["sharpe_gain"]["passed"] and not gates["M0"]["own"]["checks"]["sharpe_gain"]["passed"]  # +0.01 ~ +0.02 的变化都不到 +0.15，M0 还是负的
    assert data["promotion"]["reference"]["vs_registered"]["run_id"] == RUN_OF["before"]["G2-0"] and data["promotion"]["reference"]["vs_g2_0"]["run_id"] == RUN_OF["after"]["G2-0"]
    assert set(data["bootstrap"]["M2"]) == {"sharpe", "total_return"} and data["bootstrap"]["M2"]["sharpe"]["n_boot"] == 10000 and data["bootstrap"]["M2"]["sharpe"]["seed"] == 20261215
    assert data["bootstrap"]["M2"]["sharpe"]["n_series"] == 6 and data["bootstrap"]["M2"]["sharpe"]["block_days"] == 10 and data["bootstrap"]["M2"]["sharpe"]["confidence"] == 0.90
    markdown = built["markdown"]
    assert_tables_well_formed(markdown)
    assert markdown.startswith(f"# {cp.STAGE}") and "窗口性质：" in markdown and "封存盲测集（2026-06-01 起）一个字节都没有读" in markdown
    assert "① 机械自磨损是否归零（强制验收）：**通过**" in markdown and "| **G2-0 合计** | 3 组 |" in markdown and "## 口径说明" in markdown
    assert "E:" not in markdown and str(root) not in markdown
    assert data["caveats"][0].startswith("口径说明，请研发团队确认") and data["caveats"] == list(cp.P17_CAVEATS)
    assert sorted(data["kinds"]) == sorted(f"{side}:{code}" for side in ("before", "after") for code in cp.P17_CODES) and set(data["kinds"].values()) == {"mlp_multitask"}


@pytest.mark.slow
def test_deadband_report_refuses_inconsistent_inputs(landed_p17, tmp_path: Path) -> None:
    root, _, _ = landed_p17
    with pytest.raises(ValueError, match="修复后仍有机械自磨损"):
        cp.build_deadband_report(root, gate_1="passed", replay=_fake_replay([], after_mechanical=3))
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_deadband_report(root, gate_1="maybe", replay=_fake_replay([]))
    def broken_tree() -> Path:  # 每种破坏各用一份干净的拷贝
        target = tmp_path / f"broken{len(list(tmp_path.iterdir()))}"
        return Path(shutil.copytree(root, target))

    broken = broken_tree()
    summary_path = broken / c9.AI_DIR / RUN_OF["after"]["M0"] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["deadband_post_scale"]["n_suppressed_resize"]["g1"] = 0  # 登记块里有一组没有被抑制的调仓决策
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="被抑制的调仓决策"):
        cp.build_deadband_report(broken, gate_1="passed", replay=_fake_replay([]))
    summary["deadband_post_scale"] = None
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="没有打开 deadband_post_scale"):
        cp.build_deadband_report(broken, gate_1="passed", replay=_fake_replay([]))
    broken = broken_tree()
    snapshot_path = broken / c9.AI_DIR / RUN_OF["after"]["M2"] / "config_snapshot.yaml"
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    snapshot["config"]["model"]["params"]["lr"] = 0.002  # 开关之外还动了别的键
    snapshot_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="差异不是只有"):
        cp.build_deadband_report(broken, gate_1="passed", replay=_fake_replay([]))
    broken = broken_tree()
    (broken / c9.AI_DIR / RUN_OF["before"]["C0-seq"] / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="缺少已入库汇总"):
        cp.build_deadband_report(broken, gate_1="passed", replay=_fake_replay([]))
    broken = broken_tree()
    source_path = broken / c9.AI_DIR / RUN_OF["after"]["M2"] / "summary.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source["reused_predictions_from"]["run_id"] = RUN_OF["before"]["G2-0"]  # 登记的复用来源不是自己的源运行
    source_path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="没有登记复用源运行"):
        cp.build_deadband_report(broken, gate_1="passed", replay=_fake_replay([]))


@pytest.mark.slow
def test_compare_phase17_cli_writes_the_report_under_the_registered_folder(landed_p17, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, _ = landed_p17
    monkeypatch.setattr(cp, "make_replayer", lambda _root: _fake_replay([]))  # 伪造入库树上没有真实的组级预测可重放：归因走注入的结果
    assert cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "fixture 通过"]) == 0
    landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["mechanical"]["passed"] is True
    assert (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8").startswith(f"# {cp.STAGE}")
    printed = capsys.readouterr().out
    assert "① 机械自磨损是否归零（强制验收）：**通过**" in printed and "④ 6 项 G2 门槛核对" in printed
    assert str(root / cp.OUT_DIR / f"{cp.REPORT}.md") in printed
    with pytest.raises(SystemExit):
        cli(["--gate-1", "maybe"])
    _assert_landed_p17_rebuild_matches(root, _fake_replay([]))  # 落盘复现断言先在伪造入库树上演练一遍


def _assert_landed_p17_rebuild_matches(root: Path, replay: Any = None) -> None:
    """入库复现断言（真实入库树与伪造入库树共用同一份）：重建的 JSON 除生成时间外逐键相同，Markdown 逐字节相同。
    真实入库树上带追踪重放约两分钟（``replay`` 缺省是真实重放）。"""
    landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    rebuilt = cp.build_deadband_report(
        root, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"],
        replay=None if replay is None else replay,
    )
    assert json.loads(json.dumps(ar.jsonable(rebuilt["data"]), ensure_ascii=False)) == landed
    assert (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8") == rebuilt["markdown"]
    assert_tables_well_formed(rebuilt["markdown"]) and "E:" not in rebuilt["markdown"]


@pytest.mark.skipif(
    not ((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists() and all((REPO_ROOT / c9.DETAILS_DIR / run_id / "predictions_g1.parquet").exists() for run_id in (*RUN_OF["before"].values(), *RUN_OF["after"].values()))),
    reason="阶段十七-ENG 的验证报告尚未入库，或本地没有八场运行的组级预测（带追踪重放要用的不入库明细）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_deadband_report_is_reproduced_from_the_landed_runs() -> None:
    _assert_landed_p17_rebuild_matches(REPO_ROOT)