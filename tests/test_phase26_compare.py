"""阶段二十六：横向对比模块与入口的测试（docs/PHASE26_REGISTER.md 第 6 ~ 7 节、口径 K26-14 / K26-15）。

覆盖：
1. 模块登记：条件运行的机械清单、两个窗口、Q_v3 五条门禁的引用值照录矩阵、登记（窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / Carry 段 / 扩展腿）；
2. 纯函数：三个触发判定落盘的与重算的逐项比对、Q_v3 五条门禁与「③ ④ 只对胜出候选判定」；
3. 伪造入库树上的整份报告：合成 Carry 树（阶段二十六 Track 1 的测试里那棵）+ 九场联合运行（两条近期窗基线、两场 5 年窗必跑、五场条件触发的 Q_v3）
   + 5 年纯规则参照及其分支柱审计；统计套利触发判定、Track 2 的触发判定与登记核对、容量审计与 DSR 试验池以固定值注入——触发清单与条件运行一一对应、
   胜出 Q_v3 与五条门禁、Taker 档逐位相同、封存核验、表格形状；
4. 拒绝路径（未触发却落盘 / 达触发没跑齐 / 缺必跑场 / 篡改触发判定、指标、窗口、Carry 段、扩展腿、触价 Maker、逐日净值、引用值）、入口、落盘复现。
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
import polars as pl
import pytest
import test_phase20_compare as T20C
import test_phase22_compare as T22
import test_phase24_compare as T24
import test_phase26_tracks as T26T
import yaml
from landed_paths import needs_rule_sources
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

from scripts.compare_phase26 import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import compare_p22 as c22
from src.indep_ai import eval_common as ec
from src.indep_ai.report import jsonable
from src.judge import metrics as mt
from src.joint import compare_p24 as c24
from src.joint import compare_p26 as cp
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd

MATRIX, MATRIX24 = cp.load_matrix(REPO_ROOT), yaml.safe_load((REPO_ROOT / c24.MATRIX_PATH).read_text(encoding="utf-8"))
EXPECTED24 = c24.joint_expectations(MATRIX24)
GROUPS, FIXED, SMALL_BOOT = T20C.GROUPS, T20C.FIXED, dict(T20C.SMALL_BOOT)
RECENT, FIVE = cp.WINDOWS["recent"], cp.WINDOWS["five_year"]
SD = 0.0105  # 合成日收益的日波动：净夏普 2.45 的场年化收益约 0.47，高于 ① 的 42.68%
SCAN = {"included": []}  # DSR 试验池扫描的占位（试验池汇总与第七项以固定值注入）
PASSED = {"K_CARRY26": True, "K_SLOW": True, "K_STATARB": False}
PLAN = ["p26_q3_carry", "p26_q3_slow", cp.Q3_FULL, cp.Q3_MK, cp.Q3_5Y]


# ======================================================================================
# 一、模块登记与纯函数
# ======================================================================================
def test_compare_p26_registers_the_q_v3_runs_windows_and_thresholds_verbatim() -> None:
    import test_phase12a_quad_and_tcn as T12

    assert src_roots(imported_modules(REPO_ROOT / "src" / "joint" / "compare_p26.py")) <= T12.JOINT_ALLOWED
    gates = MATRIX["promotion_gates_q_v3_dev_only"]
    assert cp.BASELINE_RECENT == gates["baseline_recent"] == "p24_q_regd_10_net" and cp.BASELINE_5Y == gates["baseline_5y"] == "p26_q_v2_5y"
    assert cp.Q_BASE_5Y == "p26_q_base_a3_5y" and cp.Q3_RECENT == tuple(str(item["id"]) for item in MATRIX["track4b_joint_q_v3"]["conditional_runs"][:3])
    assert cp.Q3_FULL == "p26_q3_full" and cp.Q3_MK == "p26_q3_best_mk" and cp.Q3_5Y == "p26_q3_best_5y" and cp.T3_5Y == "p26_t3_5y"
    assert {str(item["id"]) for item in MATRIX["track4a_5y_full_stress"]["mandatory_runs"]} == {cp.T3_5Y, cp.Q_BASE_5Y, cp.BASELINE_5Y}
    assert cp.WINDOWS["recent"]["n_days"] == 913 and len(cp.WINDOWS["recent"]["calendar"]) == 913 and cp.WINDOWS["recent"]["calendar"][0] == "2023-12-01"
    assert cp.WINDOWS["five_year"]["n_days"] == 1918 and cp.WINDOWS["five_year"]["calendar"][0] == "2021-03-01" and cp.WINDOWS["five_year"]["calendar"][-1] == "2026-05-31"
    assert (cp.WINDOWS["recent"]["n_folds"], cp.WINDOWS["recent"]["fold_offset"], cp.WINDOWS["five_year"]["n_folds"], cp.WINDOWS["five_year"]["fold_offset"]) == (10, 11, 21, 0)
    assert cp.SEGMENTS26 == (("early_era", "2021-03-01", "2023-11-30", 1005), ("recent_era", "2023-12-01", "2026-05-31", 913), ("full_5y", "2021-03-01", "2026-05-31", 1918))
    criteria = gates["criteria"]
    assert [key for key, _ in cp.PROMOTION_ITEMS] == ["a", "b", "c", "d", "e"] and len(cp.P26_CAVEATS) == 6
    assert cp.P26_CAVEATS[-1].startswith("轧差恒等式的断言上限在 5 年窗上按窗口小时数与期末权益放大（口径 K26-17")  # 追加 5 的工程口径必须进报告的口径说明
    text = " ".join(sentence for _, sentence in cp.PROMOTION_ITEMS)
    for value in (criteria["recent_sharpe_008_strictly_above"], criteria["recent_ann_return_min"] * 100, criteria["recent_mdd_better_than_or_calmar_jump"]["mdd_target"] * 100,
                  criteria["recent_mdd_better_than_or_calmar_jump"]["alt_calmar_gain_min"], criteria["recent_mdd_better_than_or_calmar_jump"]["alt_mdd_cap"] * 100,
                  criteria["recent_sharpe_015_min"], criteria["recent_touch_maker_sharpe_min"], criteria["early_era_sharpe_drop_max"], criteria["min_margin_ratio_floor"] * 100,
                  criteria["max_deleverage_triggers_recent"]):
        assert f"{value:g}" in text, value
    assert cp.CAP_TIERS == tuple(MATRIX["track4c_capacity_audit"]["capital_tiers_usd"]) and cp.SQRT_IMPACT_COEF == MATRIX["track4c_capacity_audit"]["sqrt_impact_coef"]
    assert cp.MAX_SHARPE_DECAY == MATRIX["track4c_capacity_audit"]["max_acceptable_sharpe_decay"] and cp.CAPACITY_BASELINE == cp.BASELINE_RECENT
    assert cp.CAPACITY_MD == "capacity_audit.md" and cp.OUT_DIR == "reports/joint/phase26_slow_statarb_carry"


def test_q3_plan_lists_exactly_the_triggered_joint_runs() -> None:
    none = {"K_CARRY26": False, "K_SLOW": False, "K_STATARB": False}
    assert cp.q3_plan26(none) == []
    assert cp.q3_plan26({**none, "K_CARRY26": True}) == ["p26_q3_carry", cp.Q3_MK, cp.Q3_5Y]
    assert cp.q3_plan26({**none, "K_SLOW": True}) == ["p26_q3_slow", cp.Q3_MK, cp.Q3_5Y]
    assert cp.q3_plan26({**none, "K_SLOW": True, "K_STATARB": True}) == ["p26_q3_slow", "p26_q3_statarb", cp.Q3_FULL, cp.Q3_MK, cp.Q3_5Y]
    with pytest.raises(KeyError):
        cp.q3_plan26({"K_CARRY26": True})


def test_joint_specs_follow_the_matrix_templates() -> None:
    specs = cp.joint_specs26(MATRIX, MATRIX24, PLAN, cp.Q3_FULL, slow_source="p26_h168_blend_28")
    best = {"entry_ann_fund_7d": 0.10, "entry_ann_fund_3d": 0.10, "exit_ann_fund_7d": 0.03}
    base = {"entry_ann_fund_7d": 0.15, "entry_ann_fund_3d": 0.15, "exit_ann_fund_7d": 0.05}
    assert sorted(specs) == sorted([cp.Q_BASE_5Y, cp.BASELINE_5Y, *PLAN])
    assert specs[cp.Q_BASE_5Y] | {"window": "five_year"} == {**EXPECTED24["p24_q_base_a3"], "window": "five_year", "conditional": False, "carry_rules": base, "extra_legs": ()}
    assert specs[cp.BASELINE_5Y]["maker"] == qp.BAR_TOUCH and specs[cp.BASELINE_5Y]["netting"] is True and specs[cp.BASELINE_5Y]["conditional"] is False
    assert specs["p26_q3_carry"]["carry_rules"] == best and specs["p26_q3_carry"]["extra_legs"] == () and specs["p26_q3_carry"]["maker"] == qp.MAKER_IDEAL
    assert specs["p26_q3_slow"]["carry_rules"] == base and specs["p26_q3_slow"]["extra_legs"] == (("slow_ai", "p26_h168_blend_28"),)
    assert specs[cp.Q3_FULL]["carry_rules"] == best and specs[cp.Q3_FULL]["extra_legs"] == (("slow_ai", "p26_h168_blend_28"),)
    for run_id in (cp.Q3_MK, cp.Q3_5Y):
        assert specs[run_id]["maker"] == qp.BAR_TOUCH and specs[run_id]["carry_rules"] == best and specs[run_id]["extra_legs"] == specs[cp.Q3_FULL]["extra_legs"]
    assert specs[cp.Q3_MK]["window"] == "recent" and specs[cp.Q3_5Y]["window"] == "five_year"
    carry_only = cp.joint_specs26(MATRIX, MATRIX24, ["p26_q3_carry", cp.Q3_MK, cp.Q3_5Y], "p26_q3_carry", slow_source=None)
    assert carry_only[cp.Q3_5Y]["carry_rules"] == best and carry_only[cp.Q3_5Y]["extra_legs"] == ()
    with pytest.raises(ValueError, match="不在触发的近期窗联合运行"):
        cp.joint_specs26(MATRIX, MATRIX24, ["p26_q3_carry", cp.Q3_MK, cp.Q3_5Y], "p26_q3_slow", slow_source=None)
    with pytest.raises(NotImplementedError, match="统计套利腿"):
        cp.joint_specs26(MATRIX, MATRIX24, ["p26_q3_statarb", cp.Q3_MK, cp.Q3_5Y], "p26_q3_statarb", slow_source=None)
    with pytest.raises(ValueError, match="没有登记必跑联合运行"):
        cp.joint_specs26({**MATRIX, "track4a_5y_full_stress": {"mandatory_runs": []}}, MATRIX24, ["p26_q3_carry", cp.Q3_MK, cp.Q3_5Y], "p26_q3_carry", slow_source=None)


def test_trigger_consistency_reports_every_tampered_field() -> None:
    recomputed = {"passed": True, "candidates": {"a": {"checks": {"x": True, "y": False}}, "b": {"checks": {"x": True, "y": True}}}, "best": {"candidate": "b"}}
    landed = json.loads(json.dumps(recomputed))
    assert cp.trigger_consistency("K_SLOW", landed, recomputed, best_key="best")["consistent"] is True
    for change, wrong in (
        (lambda d: d.update(passed=False), ["passed"]), (lambda d: d["candidates"].pop("a"), ["candidates", "checks"]), (lambda d: d["candidates"]["a"]["checks"].update(y=True), ["checks"]),
        (lambda d: d.update(best={"candidate": "a"}), ["best"]), (lambda d: d.update(best=None), ["best"]),
    ):
        tampered = json.loads(json.dumps(recomputed))
        change(tampered)
        verdict = cp.trigger_consistency("K_SLOW", tampered, recomputed, best_key="best")
        assert verdict["consistent"] is False and [key for key, same in verdict["checks"].items() if not same] == wrong
    with pytest.raises(FileNotFoundError, match="尚未落盘"):
        cp.trigger_consistency("K_SLOW", None, recomputed, best_key="best")


def _view(sharpe: float, *, ann: float, drawdown: float, margin: float = 0.37, triggers: int = 3) -> dict[str, Any]:
    return {"sharpe": sharpe, "ann_return": ann, "max_drawdown": drawdown, "min_margin_ratio": margin, "n_triggers": triggers}


def test_q_v3_promotion_judges_five_items_and_only_the_winner_gets_c_and_d() -> None:
    limits = dict(MATRIX["promotion_gates_q_v3_dev_only"]["criteria"])
    by_tag = {
        cp.BASE_TAG: {cp.BASELINE_RECENT: _view(2.309, ann=0.4268, drawdown=-0.1173), "q_win": _view(2.40, ann=0.45, drawdown=-0.10), "q_low": _view(2.20, ann=0.45, drawdown=-0.10, margin=0.30, triggers=9),
                      "q_dd": _view(2.40, ann=0.45, drawdown=-0.12), cp.Q3_MK: _view(2.0, ann=0.4, drawdown=-0.1)},
        cp.STRESS_TAG: {cp.BASELINE_RECENT: _view(2.05, ann=0.4, drawdown=-0.1), "q_win": _view(2.06, ann=0.4, drawdown=-0.1), "q_low": _view(2.06, ann=0.4, drawdown=-0.1),
                        "q_dd": _view(2.06, ann=0.4, drawdown=-0.1), cp.Q3_MK: _view(2.38, ann=0.4, drawdown=-0.1)},
        cp.MAKER_TAG: {cp.BASELINE_RECENT: _view(2.4, ann=0.4, drawdown=-0.1), "q_win": _view(2.4, ann=0.4, drawdown=-0.1), "q_low": _view(2.4, ann=0.4, drawdown=-0.1),
                       "q_dd": _view(2.4, ann=0.4, drawdown=-0.1), cp.Q3_MK: _view(2.38, ann=0.4, drawdown=-0.1)},
    }
    five = {run_id: {"segments": {cp.BASE_TAG: {"full_5y": {"sharpe": full}, "early_era": {"sharpe": early}}}} for run_id, full, early in ((cp.Q3_5Y, 1.70, 1.30), (cp.BASELINE_5Y, 1.62, 1.34))}
    out = cp.q_v3_promotion26(by_tag, five, ["q_win", "q_low", "q_dd"], best_q3="q_win", limits=limits, gate_1="passed", sealed=True)
    assert out["thresholds"] == limits and out["best_q3"] == "q_win"
    win = out["candidates"]["q_win"]
    assert win["passed"] is True and win["n_passed"] == 5 and win["failed"] == [] and win["undeterminable"] == [] and out["passed_all"] == [{"run_id": "q_win", "recent_sharpe_008": 2.40}]
    assert win["checks"]["c"]["touch_maker_sharpe"] == 2.38 and win["checks"]["d"]["early_sharpe"] == 1.30 and win["checks"]["d"]["baseline_early_sharpe"] == 1.34
    low = out["candidates"]["q_low"]
    assert low["passed"] is False and low["failed"] == ["a", "c", "d", "e"] and low["undeterminable"] == ["c", "d"] and low["n_passed"] == 1
    assert low["checks"]["c"]["determinable"] is False and low["checks"]["c"]["passed"] is False and low["checks"]["c"]["touch_maker_sharpe"] is None
    deep = out["candidates"]["q_dd"]
    assert deep["failed"] == ["b", "c", "d"] and deep["n_passed"] == 2 and deep["checks"]["b"]["calmar_gain"] < 0.30
    failed_gate = cp.q_v3_promotion26(by_tag, five, ["q_win"], best_q3="q_win", limits=limits, gate_1="failed", sealed=True)
    assert failed_gate["candidates"]["q_win"]["failed"] == ["e"] and failed_gate["passed_all"] == []
    calmar = cp.q_v3_promotion26(by_tag, five, ["q_win"], best_q3=None, limits=limits, gate_1="passed", sealed=True)
    assert calmar["candidates"]["q_win"]["failed"] == ["c", "d"] and calmar["candidates"]["q_win"]["undeterminable"] == ["c", "d"]
    assert cp.capacity_object(out)["run_id"] == "q_win" and cp.capacity_object(failed_gate)["run_id"] == cp.CAPACITY_BASELINE
    assert cp.capacity_object(None)["passed_all"] == [] and cp.capacity_object(out)["passed_all"] == ["q_win"]


# ======================================================================================
# 二、伪造入库树
# ======================================================================================
def _series(key: str, target: float, n_days: int, *, base: Mapping[str, list[float]] | None = None) -> dict[str, list[float]]:
    """合成日收益：第 i 组 ≈ target + 0.04 × (i − 1)，净夏普由 ``_tuned`` 精确调到目标；给 ``base`` 时在它的路径上只平移均值。"""
    out: dict[str, list[float]] = {}
    for index, group in enumerate(GROUPS):
        noise = rng_normal(key, index, n_days) if base is None else np.asarray(base[group], dtype=float)
        out[group] = T20C._tuned(noise, target + 0.04 * (index - 1)).tolist()
    return out


def rng_normal(key: str, index: int, n_days: int) -> np.ndarray:
    return np.random.default_rng(8800 + zlib.crc32(key.encode()) % 1000 + index).normal(0.0, SD, n_days)


def _joint26(run_id: str, spec: Mapping[str, Any], series: Mapping[str, list[float]], window: Mapping[str, Any], tier_targets: Mapping[str, float]) -> dict[str, Any]:
    """一场阶段二十六联合运行的入库汇总：``series`` 是基准档的日收益，其余档由它调到登记的净夏普（Taker 档的触价场与理想场逐位相同）。"""
    netting, modelled = bool(spec["netting"]), spec["maker"] != qp.MAKER_IDEAL
    preset = c24.AI_RULE_PRESETS[str(spec["ai_rules"])]
    calendar = list(window["calendar"])
    groups: dict[str, Any] = {}
    for group in GROUPS:
        own = np.asarray(series[group], dtype=float)
        levels: dict[str, Any] = {}
        for tag in c24.LEVEL_TAGS:
            values = series[group] if tag == cp.BASE_TAG else T20C._tuned(own, tier_targets[tag]).tolist()
            legs = {leg: T24._maker_leg(n) for leg, n in T24.MAKER_COUNTS} if modelled and tag == cp.MAKER_TAG else None
            level = T24._joint_level(values, netting=netting, maker_legs=legs, triggers=3, margin=0.37)
            level["daily"]["dates"] = calendar
            levels[tag] = level
        groups[group] = {"levels": levels}
    summary: dict[str, Any] = {
        "run_id": run_id, "run_name": run_id, "created_at": "2026-12-27T00:00:00+00:00", "smoke": False, "stage": qd.STAGE_P26, "elapsed_sec": 2.0,
        "data": {"smoke": False, "end": c24.DEV_END_ISO},
        "window": {"panel_start": "2020-07-01T00:00:00+00:00", "panel_end": c24.DEV_END_ISO, "oos_start": window["oos"][0], "oos_end": c24.DEV_END_ISO, "n_days": window["n_days"]},
        "cost": {"fee_perp_one_way": 0.0008, "fee_spot_one_way": 0.001, "stress_levels": [0.0005, 0.0008, 0.001, 0.0015]},
        "units": list(GROUPS), "median_unit": "g2",
        "ai": {
            "enabled": True, "group_preds_mode": cp.q24.GROUP_MODE, "budget": dict(spec["budget"]),
            "trading": {"entry_thresh": c24.TIER_DB03[0], "exit_thresh": c24.TIER_DB03[1], "rebalance_deadband": c24.TIER_DB03[2], "signal_mode": "cs_demean", "weight_state_mode": "mtm",
                        "decision_hours": 24, "execution_watch": False, "regime_scale_mode": preset["regime"], "resize_fraction": preset["resize"],
                        **{key: preset["switches"] for key in c22.P0_SWITCHES}, **spec["budget"]},
            "reused_predictions_from": {"mode": cp.q24.GROUP_MODE, "run_id": spec["ai_sources"][0], "sha256_pinned": True, "n_folds": window["n_folds"], "fold_offset": window["fold_offset"]},
        },
        "groups": groups,
        "aggregate": {"levels": {tag: {key: T24._range([groups[g]["levels"][tag]["metrics"][key] for g in GROUPS]) for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown")}
                                 for tag in c24.LEVEL_TAGS}},
        "extra_ai_legs": {name: {"prediction_run": source} for name, source in spec["extra_legs"]},
    }
    if netting:
        summary["netting"] = {tag: {"netting_fee_rebate": T24._spread_block(0.0007), "netting_notional_saved": T24._spread_block(0.85), "netting_share_of_fees": T24._spread_block(0.0038),
                                    "netting_n_hours_with_netting": T24._spread_block(13.0), "netting_identity_error": T24._spread_block(1e-14, 0.0)} for tag in c24.LEVEL_TAGS}
    if modelled:
        summary["maker_fill_model"] = {"model": spec["maker"], "units": {group: {leg: T24._maker_leg(n) for leg, n in T24.MAKER_COUNTS} for group in GROUPS}}
    return summary


def _snapshot26(spec: Mapping[str, Any]) -> str:
    resolved = {"margin_guard": dict(c24.MARGIN_GUARD), "internal_netting": bool(spec["netting"]), "maker_fill_model": spec["maker"]}
    return yaml.safe_dump({"note": "fixture", "config": {"carry": {"rules": dict(spec["carry_rules"])}}, "resolved": resolved}, sort_keys=False)


def _rule_tree26(root: Path) -> None:
    """5 年纯规则参照：一条账本 × 五档的逐日净值、由它算出的入库汇总与配置快照里的初始权益；另写分支柱审计。"""
    days = list(FIVE["calendar"])
    own = np.asarray(_series("p26_t3_5y", 1.25, FIVE["n_days"])["g2"], dtype=float)
    nav: dict[str, Any] = {"date": days}
    rows: dict[str, Any] = {}
    for tag, factor in (("0.0500%", 1.06), ("0.0800%", 1.0), ("0.1000%", 0.95), ("0.1500%", 0.85), ("maker", 1.10)):
        returns = own if factor == 1.0 else T20C._tuned(own, float(bt.sharpe_of(own)) * factor)
        base = mt.performance_metrics(returns, 365)
        metrics = {key: float(base[key]) for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")}
        metrics.update(n_days=len(days), total_return=float(np.cumprod(1.0 + returns)[-1] - 1.0))
        nav["portfolio_maker" if tag == "maker" else f"portfolio_{float(tag.rstrip('%')) / 100.0:.4f}"] = np.cumprod(1.0 + returns)
        rows[tag] = {"cost_one_way": 0.0003 if tag == "maker" else float(tag.rstrip("%")) / 100.0, "tag": "maker" if tag == "maker" else "stress", **metrics}
    (root / "outputs" / cp.T3_5Y).mkdir(parents=True)
    pl.DataFrame(nav).write_csv(root / "outputs" / cp.T3_5Y / "daily_nav.csv")
    folder = root / cp.T3_5Y_DIR
    folder.mkdir(parents=True)
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"initial_equity": 1.0}}}}), encoding="utf-8")
    summary = {
        "run_id": cp.T3_5Y, "run_name": cp.T3_5Y, "smoke": False,
        "window": {"panel_start": "2020-07-01T00:00:00+00:00", "panel_end": c24.DEV_END_ISO, "oos_start": FIVE["oos"][0], "oos_end": c24.DEV_END_ISO, "n_days": FIVE["n_days"]},
        "data": {"smoke": False, "source": "outputs/p25_dev_carry_5y_panels/panel", "end": c24.DEV_END_ISO}, "cost": {"fee_perp_one_way": 0.0008},
        "metrics": dict(rows["0.0800%"]), "stress": [rows[tag] for tag in c24.TAKER_TAGS], "maker_stress": dict(rows["maker"]), "account": {},
    }
    (folder / "summary.json").write_text(json.dumps(jsonable(summary)), encoding="utf-8")
    audit = T24._pillar_audit()
    audit.update(window={"start": days[0], "end": days[-1], "n_days": len(days)}, n_decision_days=len(days))
    (root / cp.T3_5Y_AUDIT).parent.mkdir(parents=True)
    (root / cp.T3_5Y_AUDIT).write_text(json.dumps(audit), encoding="utf-8")


def _seal(label: str, n: int = 5) -> dict[str, Any]:
    return {"label": label, "right_edge": "2026-05-31T23:00:00+00:00", "n_series": n, "max_end": "2026-05-31"}


def _statarb(seals: list[dict[str, Any]] | None) -> dict[str, Any]:
    order = [str(item["id"]) for item in MATRIX[cp.STATARB_SECTION]["mandatory_runs"]]
    candidates: dict[str, Any] = {}
    for index, name in enumerate([*order, cp.STATARB_BEST_CELL]):
        checks = {"sharpe_008_5y": False, "sharpe_008_recent": False, "max_drawdown_5y": False, "sharpe_015_5y": False, "ann_turnover": True, "abs_corr_vs_regime_d": True, "abs_corr_vs_t3": True}
        candidates[name] = {
            "kind": "cell" if name == cp.STATARB_BEST_CELL else "run", "mode": "off", "signal_label": "fixture", "decision_hours": 24,
            "sharpe_008_5y": -0.4 - 0.2 * index, "sharpe_008_recent": -0.3, "max_drawdown_5y": 0.4, "sharpe_015_5y": -0.6, "ann_turnover": 50.0 + index,
            "abs_corr_vs_regime_d": 0.05, "abs_corr_vs_t3": 0.01, "checks": checks, "failed": [key for key, ok in checks.items() if not ok], "suspended": False, "passed": False,
        }
        if seals is not None:
            seals.append(_seal(f"统计套利 {name}"))
    return {
        "stage": cp.STAGE, "track": "statarb", "gate": "K_STATARB", "base_tag": cp.BASE_TAG, "thresholds": MATRIX[cp.STATARB_SECTION]["pass_gate_k_statarb"],
        "best_run": {"placeholder": cp.STATARB_BEST_PLACEHOLDER, "run": max(order, key=lambda name: candidates[name]["sharpe_008_5y"]), "order": order, "scored": {}},
        "best_cell": cp.STATARB_BEST_CELL, "candidates": candidates, "n_passed": 0, "passed": False, "track3_best": None, "trigger_run": cp.STATARB_TRIGGER_RUN,
        "rule": "fixture", "conventions": {}, "evidence": {},
    }


def _slow() -> dict[str, Any]:
    gate = MATRIX[ce.P26_SECTION][ce.P26_GATE]
    targets = {"p26_h72_lgbm_28": 1.02, "p26_h72_lgbm_pm": 1.31, "p26_h72_mlp_28": 1.20, "p26_h72_blend_28": 1.34, "p26_h168_lgbm_28": 1.30, "p26_h168_lgbm_pm": 1.26,
               "p26_h168_mlp_28": 1.25, "p26_h168_blend_28": 1.36}
    candidates: dict[str, Any] = {}
    for name, kind in ce.p26_candidate_order(MATRIX):
        target, best = targets.get(name, 1.10), name == "p26_h168_blend_28"
        values = {"median_sharpe_008": target, "median_sharpe_015": target * 0.9, "recent10_sharpe_008": target * 0.95, "ann_turnover": 40.0 if best else 90.0, "abs_corr_vs_regime_d": 0.3}
        checks = {"median_sharpe_008": target >= float(gate["min_sharpe_008"]), "median_sharpe_015": target * 0.9 >= float(gate["min_sharpe_015"]),
                  "recent10_sharpe_008": target * 0.95 >= float(gate["min_recent10_sharpe_008"]), "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
                  "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"])}
        seed_range = 0.12 if best else 0.40
        candidates[name] = {"kind": kind, "source": name, "path": "A", "mode": "off", "stride": 1, **values, "seed_range_008": seed_range, "checks": checks,
                            "passed": all(checks.values()), "q3_eligible": all(checks.values()) and seed_range <= float(gate[ce.P26_MAX_SEED_RANGE])}
    top = "p26_h168_blend_28"
    return {
        "stage": ce.P26_STAGE, "track": "slow", "gate": "K_SLOW", "primary_tag": ce.P26_PRIMARY, "thresholds": gate, "candidates": candidates, "passed": True,
        "best": {"label": "Track2_best", "candidate": top, **{key: candidates[top][key] for key in ("kind", "source", "path", "mode", "stride", "median_sharpe_008", "seed_range_008")}},
        "n_passed": 1, "trigger_run": ce.P26_TRIGGER_RUN, "rule": "fixture", "conventions": {},
    }


def _ai_check(name: str, kind: str) -> dict[str, Any]:
    return {"identity": 1e-14, "n_verified": 15, "kind": kind, "source": name, "elapsed_sec": 60.0, "workers": 3 if "mlp" in name else 1, "model": "fixture", "blend": None, "n_features": 28}


def _capacity(run_id: str) -> dict[str, Any]:
    tiers = [
        {"capital_usd": capital, "participation": {"p50": 0.0001 * k, "p95": 0.001 * k, "p99": 0.01 * k, "max": 0.05 * k}, "n_with_market_data": 3800, "notional_share_without_market_data": 0.0,
         "share_p_gt_1pct": 0.1 * k, "share_p_gt_5pct": 0.0, "impact_cost_total": 0.01 * k, "impact_cost_annual": 0.001 * k, "sharpe_net": 2.3 - 0.03 * k, "sharpe_decay": 0.03 * k,
         "within_decay_limit": 0.03 * k <= 0.15}
        for k, capital in enumerate(cp.CAP_TIERS, start=1)
    ]
    return {
        "run_id": run_id, "basis": "fixture", "passed_all": [run_id], "window": {"start": RECENT["calendar"][0], "end": RECENT["calendar"][-1], "n_days": RECENT["n_days"]},
        "base_sharpe": 2.3, "n_fills": 3800, "sum_notional": 19.0, "initial_equity": 1.0, "fills": {"ai": {"label": "AI 腿", "n_fills": 3800}},
        "coverage": {"n_with_volume": 3800, "n_without_volume": 0, "n_with_sigma": 3800, "n_without_sigma": 0, "n_with_both": 3800, "n_without_both": 0,
                     "notional_share_with_both": 1.0, "notional_share_without_both": 0.0},
        "sqrt_impact_coef": 0.5, "sigma_window_hours": 24, "max_sharpe_decay": 0.15, "tiers": tiers, "capacity_cap": {"capital_usd": 300_000.0, "note": "fixture"}, "conventions": {"ledger": "fixture"},
    }


_CARRY: dict[str, Any] = {}


def _patch(mp: pytest.MonkeyPatch, root: Path) -> None:
    """统计套利 / Track 2 的触发判定、Track 2 的登记核对、容量审计与 DSR 试验池以固定值注入（各自的读取函数另有用例）；基线引用值取这棵树重算出的读数。
    Carry 的三段指标第一次按真实函数读取（逐小时账本），之后各次重建复用这份读数——覆盖层里的用例从不改 Carry 的输入。"""
    if not _CARRY:
        seals: list[dict[str, Any]] = []
        _CARRY.update(data=cp.carry_inputs26(root, seals=seals), seals=seals)
    mp.setattr(cp, "carry_inputs26", lambda root_, seals=None: (seals.extend(dict(item) for item in _CARRY["seals"]) if seals is not None else None, json.loads(json.dumps(_CARRY["data"])))[1])
    base = c24.joint_view(ec._read_summary(root / cp.JOINT_DIR / cp.BASELINE_RECENT / "summary.json"))
    stress = c24.joint_view(ec._read_summary(root / cp.JOINT_DIR / cp.BASELINE_RECENT / "summary.json"), cp.STRESS_TAG)
    touch = c24.joint_view(ec._read_summary(root / cp.JOINT_DIR / cp.BASELINE_RECENT_MK / "summary.json"), cp.MAKER_TAG)
    mp.setattr(cp, "BASELINE_BOOK", {"recent_sharpe_008": base["sharpe"], "recent_ann_return": base["ann_return"], "recent_mdd": abs(float(base["max_drawdown"])),
                                     "recent_sharpe_015": stress["sharpe"], "recent_touch_maker_sharpe": touch["sharpe"]})
    mp.setattr(cp, "statarb_trigger", lambda root_, matrix=None, *, seals=None: _statarb(seals))
    mp.setattr(cp.ce, "p26_slow_trigger", lambda root_, matrix: _slow())
    mp.setattr(cp, "check_ai_input26", lambda root_, name, kind, matrix, seals: (seals.append(_seal(f"AI {name}")), _ai_check(name, kind))[1])
    mp.setattr(cp, "capacity_audit", lambda root_, run_id, *, seals=None: _capacity(run_id))
    mp.setattr(cp.dsr, "trial_pool_summary", lambda scan: {"n_runs": 8, "n_raw": 24, "n_eff": 2.80, "sr_var_daily": 3e-04, "expected_max_sr": 0.93, "window": {"n_days": 1918}})
    mp.setattr(cp.c21, "gate7_facts", lambda scan, pool, run_ids: {code: {"run_id": run_id, "unit": "g2", "dsr_neff": 0.97, "dsr_nraw": 0.70, "n_passed": 3, "n_units": 3, "passed": True, "all_groups_passed": True}
                                                                for code, run_id in run_ids.items()})


def _fixture_tree26(root: Path) -> None:
    T26T._carry_tree26(root)  # 三场 5 年 Carry（真实的三段指标与触发判定）+ 阶段二十六矩阵
    shutil.copy(REPO_ROOT / c24.MATRIX_PATH, root / c24.MATRIX_PATH)
    carry, trigger = cp.build_carry26(root)
    cp.write_carry26_outputs(root, carry, trigger)
    for folder, name, document in ((cp.STATARB_OUT, cp.STATARB_TRIGGER, _statarb(None)), (ce.P26_OUT_DIR, ce.P26_TRIGGER_FILE, _slow())):
        (root / folder).mkdir(parents=True)
        (root / folder / name).write_text(json.dumps(jsonable(document), ensure_ascii=False), encoding="utf-8")
    for run_id in (cp.BASELINE_RECENT, cp.BASELINE_RECENT_MK):
        folder = root / cp.JOINT_DIR / run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(jsonable(T24._joint_summary(run_id, EXPECTED24[run_id]))), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(T24._joint_snapshot(EXPECTED24[run_id]), encoding="utf-8")
    specs = cp.joint_specs26(MATRIX, MATRIX24, PLAN, cp.Q3_FULL, slow_source="p26_h168_blend_28")
    v2 = _series("v2_5y", 1.62, FIVE["n_days"])
    series: dict[str, dict[str, list[float]]] = {
        cp.Q_BASE_5Y: _series("base_5y", 1.41, FIVE["n_days"]), cp.BASELINE_5Y: v2, cp.Q3_5Y: _series("q3_5y", 1.70, FIVE["n_days"], base=v2),
        "p26_q3_carry": _series("q3_carry", 2.33, RECENT["n_days"]), "p26_q3_slow": _series("q3_slow", 2.20, RECENT["n_days"]), cp.Q3_FULL: _series("q3_full", 2.45, RECENT["n_days"]),
    }
    series[cp.Q3_MK] = series[cp.Q3_FULL]  # 触价场与理想场的四个 Taker 档逐位相同
    for run_id, spec in specs.items():
        middle = float(np.median([bt.sharpe_of(np.asarray(values, dtype=float)) for values in series[run_id].values()]))
        targets = {tag: middle * factor for tag, factor in T20C.FACTORS.items()}
        if run_id == cp.Q3_FULL:
            targets[cp.STRESS_TAG] = 2.21
        if run_id == cp.Q3_MK:
            targets.update({cp.STRESS_TAG: 2.21, cp.MAKER_TAG: 2.41})
        folder = root / cp.JOINT_DIR / run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(jsonable(_joint26(run_id, spec, series[run_id], cp.WINDOWS[str(spec["window"])], targets))), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(_snapshot26(spec), encoding="utf-8")
    _rule_tree26(root)


def _rebuild(root: Path, mp: pytest.MonkeyPatch, **kwargs: Any) -> dict[str, Any]:
    _patch(mp, root)
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    kwargs.setdefault("gate_1", "passed")  # 与入库报告同一档的 Gate 1 结论；要「未知 / 未通过」的用例自己显式传
    kwargs.setdefault("gate_1_note", "fixture 通过")
    kwargs.setdefault("scan", {"included": [{"run_id": name} for name, kind in ce.p26_candidate_order(MATRIX) if kind != "cell"]})  # 只有「在不在扫描里」用到它
    return cp.build_p26_report(root, **kwargs)


def _fingerprint(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def landed_p26(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, Any]]]:
    root = tmp_path_factory.mktemp("p26_tree")
    _fixture_tree26(root)
    before = _fingerprint(root)
    mp = pytest.MonkeyPatch()
    try:
        built = _rebuild(root, mp)
    finally:
        mp.undo()
    yield root, built
    assert _fingerprint(root) == before, "基准树被某个用例原地改写了：改写必须走 T22._replace_file（硬链接的覆盖层）"


# ======================================================================================
# 三、伪造入库树上的整份报告
# ======================================================================================
@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_five_questions(landed_p26: tuple[Path, dict[str, Any]]) -> None:
    root, built = landed_p26
    data, markdown = built["data"], built["markdown"]
    assert_tables_well_formed(markdown)
    assert not re.search(r"\bnan\b|\bNone\b|\{|\}", re.sub(r"`[^`]*`", "", markdown)), "报告里有未渲染的值"
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["created_at"] == FIXED.isoformat() and data["boot"] == SMALL_BOOT and len(data["answers"]) == 5 == len({item["q"] for item in data["answers"]})
    assert [item["q"][:2] for item in data["answers"]] == ["Q1", "Q2", "Q3", "Q4", "Q5"] and all(len(item["a"]) > 40 for item in data["answers"])
    assert "## 首页五问" in markdown and "## 判决一览" in markdown and "## Track 4C" in markdown and "## 口径与说明" in markdown
    seal, checks = data["seal_check"], data["checks"]
    assert seal["checked_inputs"] == seal["expected_inputs"] == 33 == len(seal["inputs"]) and seal["max_end"] == "2026-05-31"
    assert seal["n_series"] == 12 + 14 * 5 + 6 * 5 + 9 * 15 + 5 == 252 and checks["triggers_consistent"] is True
    assert checks["identity_max"] < 1e-9 and checks["netting_identity_max"] <= 1e-13 and checks["n_verified_series"] == 14 * 15 + 9 * 15 == 345
    assert set(checks["joint"]) == {cp.BASELINE_RECENT, cp.BASELINE_RECENT_MK, *specs_of(root)} and checks["joint"][cp.Q3_FULL]["extra_legs"] == ["slow_ai"]
    # Track 1 / 3：真实读取 + 落盘判定一致；Track 2：注入的判定（过线，胜出 p26_h168_blend_28）
    assert data["track1"]["trigger"]["passed"] is True and data["track1"]["trigger"]["track1_best"] == "p26_carry_t15_econ10" and data["track1"]["landed_trigger"]["consistent"]
    assert data["track2"]["trigger"]["passed"] is True and data["track2"]["trigger"]["best"]["candidate"] == "p26_h168_blend_28" and data["track3"]["trigger"]["passed"] is False
    assert [list(item) for item in data["track2"]["order"]] == [[name, kind] for name, kind in ce.p26_candidate_order(MATRIX)]
    # Track 4A：5 年窗三场（+ 胜出 Q_v3）的早期 / 近期 / 全期与纯规则参照核对
    assert data["track4a"]["runs"] == [cp.T3_5Y, cp.Q_BASE_5Y, cp.BASELINE_5Y, cp.Q3_5Y] and data["track4a"]["rule_check"]["n_series"] == 5
    five = data["track4a"]["five_year"]
    assert five[cp.Q3_5Y]["segments"][cp.BASE_TAG]["full_5y"]["sharpe"] == pytest.approx(1.70, abs=1e-6)
    assert five[cp.Q3_5Y]["segments"][cp.BASE_TAG]["early_era"]["n_days"] == 1005 and five[cp.T3_5Y]["segments"][cp.BASE_TAG]["recent_era"]["n_days"] == 913
    assert set(five[cp.T3_5Y]["slices"]) == {"519", "LUNA", "FTX"} and data["track4a"]["taker_identical"]["equal"] is True
    assert set(data["track4a"]["bootstrap"]) == {f"{cp.BASELINE_5Y} − {cp.Q_BASE_5Y}", f"{cp.BASELINE_5Y} − {cp.T3_5Y}", f"{cp.Q3_5Y} − {cp.BASELINE_5Y}"}
    assert set(data["track4a"]["bootstrap"][f"{cp.Q3_5Y} − {cp.BASELINE_5Y}"]) == {"full_5y", "early_era", "recent_era"}
    # Track 4B：触发清单 = 过线的两个门槛 + 合体场 + 胜出候选的两个核验；胜出 = 近期窗基准档净夏普最高的 p26_q3_full，五条门禁全过
    joint, promotion = data["track4b"], data["track4b"]["promotion"]
    assert joint["plan"] == PLAN and joint["best_q3"] == cp.Q3_FULL and joint["recent_candidates"] == ["p26_q3_carry", "p26_q3_slow", cp.Q3_FULL]
    assert joint["views"][cp.BASE_TAG][cp.Q3_FULL]["sharpe"] == pytest.approx(2.45, abs=1e-6) and joint["views"][cp.MAKER_TAG][cp.Q3_MK]["sharpe"] == pytest.approx(2.41, abs=1e-6)
    assert joint["specs"][cp.Q3_5Y]["window"] == "five_year" and joint["specs"][cp.Q3_5Y]["maker"] == qp.BAR_TOUCH and joint["baseline_specs"][cp.BASELINE_RECENT]["budget"] == "1.00x"
    assert promotion["passed_all"] == [{"run_id": cp.Q3_FULL, "recent_sharpe_008": pytest.approx(2.45, abs=1e-6)}] and promotion["candidates"][cp.Q3_FULL]["n_passed"] == 5
    for run_id in ("p26_q3_carry", "p26_q3_slow"):  # ③ ④ 只对胜出候选判定：其余候选这两条不可判定、也不记通过
        item = promotion["candidates"][run_id]
        assert item["passed"] is False and item["undeterminable"] == ["c", "d"] and {"c", "d"} <= set(item["failed"]) and item["n_passed"] == 5 - len(item["failed"])
        assert item["checks"]["c"]["touch_maker_sharpe"] is None and "full_5y_sharpe" not in item["checks"]["d"]
    assert promotion["candidates"]["p26_q3_slow"]["checks"]["a"]["passed"] is False and promotion["candidates"]["p26_q3_carry"]["checks"]["a"]["passed"] is True
    assert promotion["candidates"][cp.Q3_FULL]["checks"]["c"]["touch_maker_sharpe"] == pytest.approx(2.41, abs=1e-6)
    assert promotion["candidates"][cp.Q3_FULL]["checks"]["d"]["full_5y_sharpe"] == pytest.approx(1.70, abs=1e-6) and promotion["candidates"][cp.Q3_FULL]["checks"]["d"]["passed"] is True
    assert set(joint["bootstrap"]) == {f"{run_id} − {cp.BASELINE_RECENT}" for run_id in joint["recent_candidates"]} | {f"{cp.Q3_MK} − {cp.BASELINE_RECENT_MK}（仅 Maker 档）"}
    assert set(joint["bootstrap"][f"{cp.Q3_MK} − {cp.BASELINE_RECENT_MK}（仅 Maker 档）"]) == {"weights", cp.MAKER_TAG}
    for contrast in joint["bootstrap"].values():  # 每个对照 × 每个档：点估计落在自己的 90% 区间里
        for tag, block in contrast.items():
            if tag != "weights":
                assert block["sharpe"]["n_boot"] == SMALL_BOOT["n_boot"] and block["sharpe"]["ci_low"] <= block["sharpe"]["point"] <= block["sharpe"]["ci_high"]
    for spans in data["track4a"]["bootstrap"].values():
        assert set(spans) == {"full_5y", "early_era", "recent_era"}
        for contrast in spans.values():
            assert set(contrast) == {"weights", *cp.JOINT_TAGS} and all(contrast[tag]["total_return"]["ci_low"] <= contrast[tag]["total_return"]["point"] for tag in cp.JOINT_TAGS)
    # Track 4C：审计对象 = 五条门禁全过的 Q_v3（注入的审计）；第七项只观察
    assert data["track4c"]["run_id"] == cp.Q3_FULL and data["track4c"]["capacity_cap"]["capital_usd"] == 300_000.0
    assert data["gate7"]["n_passed"] == 8 == len(data["gate7"]["by_code"]) and data["gate7"]["not_in_scan"] == [] and data["gate7"]["pool"]["n_eff"] == 2.80
    decisions = data["decisions"]
    assert decisions["nomination"] == "none" and decisions["capacity"]["run_id"] == cp.Q3_FULL and decisions["q_v3"]["passed_all"] == promotion["passed_all"]
    assert decisions["K_CARRY26"]["best"] == "p26_carry_t15_econ10" and decisions["K_STATARB"]["best"] is None and decisions["K_SLOW"]["trigger_run"] == "p26_q3_slow"
    for text in ("p26_q3_full", "p26_q_v2_5y", "p26_t3_5y", "p26_carry_t15_econ10", "p26_statarb_ou_pca3_24h", "全过", "不过线", "2.309"):
        assert text in markdown, text


def specs_of(root: Path) -> set[str]:
    return {path.name for path in (root / cp.JOINT_DIR).iterdir() if path.name.startswith("p26_")}


@pytest.mark.slow
def test_report_with_a_failed_gate_passes_no_q_v3_and_audits_the_baseline(landed_p26: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, built = landed_p26
    data = _rebuild(root, monkeypatch, gate_1="failed", gate_1_note="fixture 未通过")["data"]
    assert data["track4b"]["promotion"]["passed_all"] == [] and data["track4b"]["promotion"]["candidates"][cp.Q3_FULL]["failed"] == ["e"]
    assert data["track4c"]["run_id"] == cp.CAPACITY_BASELINE and data["decisions"]["capacity"]["run_id"] == cp.CAPACITY_BASELINE
    assert built["data"]["gate_1"] == "passed"  # 被拒绝的调用不碰上一份报告


def _joint_edit(root: Path, run_id: str, change: Any) -> None:
    T22._edit(root / cp.JOINT_DIR / run_id / "summary.json", change)


REFUSALS: dict[str, tuple[Any, str]] = {
    # 条件触发的联合运行：未触发却落盘 / 达触发却没有跑齐 / 缺 5 年窗必跑场
    "untriggered_landed": (lambda root: shutil.copytree(root / cp.JOINT_DIR / cp.Q3_MK, root / cp.JOINT_DIR / "p26_q3_statarb"), "落盘与触发判定不符"),
    "trigger_without_run": (lambda root: shutil.rmtree(root / cp.JOINT_DIR / "p26_q3_slow"), "落盘与触发判定不符"),
    "mandatory_missing": (lambda root: shutil.rmtree(root / cp.JOINT_DIR / cp.BASELINE_5Y), "尚未落盘"),
    # 联合运行：阶段 / 窗口 / 指标重算 / Carry 段 / 扩展 AI 腿 / 触价场的 Taker 档
    "joint_stage": (lambda root: _joint_edit(root, "p26_q3_carry", lambda d: d.update(stage=qd.STAGE_P24)), "阶段二十六联合运行"),
    "joint_window": (lambda root: _joint_edit(root, cp.Q3_5Y, lambda d: d["window"].update(n_days=1917)), "不是登记的"),
    "joint_metric": (lambda root: _joint_edit(root, "p26_q3_carry", lambda d: d["groups"]["g2"]["levels"][cp.BASE_TAG]["metrics"].update(sharpe=9.0)), "重算"),
    "joint_carry_rules": (lambda root: T22._edit_yaml(root / cp.JOINT_DIR / "p26_q3_carry" / "config_snapshot.yaml", lambda d: d["config"]["carry"]["rules"].update(entry_ann_fund_7d=0.15)), "Carry 段"),
    "joint_extra_legs": (lambda root: _joint_edit(root, "p26_q3_slow", lambda d: d.update(extra_ai_legs={})), "扩展 AI 腿"),
    "joint_taker_tiers": (lambda root: _joint_edit(root, cp.Q3_MK, lambda d: d["netting"]["0.1000%"]["netting_fee_rebate"].update(median=0.0009)), "不逐位相同"),
    "joint_sealed": (lambda root: _joint_edit(root, cp.Q3_5Y, lambda d: d["window"].update(panel_end="2026-06-30T23:00:00+00:00")), "越过"),
    # 三个触发判定落盘的与重算的不同；纯规则参照的逐日净值 / 面板来源；基线引用值
    "carry_trigger": (lambda root: T22._edit(root / cp.CARRY26_OUT / cp.CARRY26_TRIGGER, lambda d: d.update(passed=False)), "触发判定与按落盘汇总重算的不一致.*K_CARRY26"),
    "slow_trigger": (lambda root: T22._edit(root / ce.P26_OUT_DIR / ce.P26_TRIGGER_FILE, lambda d: d["candidates"]["p26_h72_lgbm_28"]["checks"].update(ann_turnover=True)), "K_SLOW"),
    "slow_best": (lambda root: T22._edit(root / ce.P26_OUT_DIR / ce.P26_TRIGGER_FILE, lambda d: d.update(best=None)), "K_SLOW"),
    "statarb_trigger": (lambda root: T22._edit(root / cp.STATARB_OUT / cp.STATARB_TRIGGER, lambda d: d.update(passed=True)), "K_STATARB"),
    "rule_nav": (lambda root: _scale_nav(root), "重算"),
    "rule_panel": (lambda root: T22._edit(root / cp.T3_5Y_DIR / "summary.json", lambda d: d["data"].update(source="outputs/p13a_dev_panels/panel")), "5 年开发面板"),
    "rule_window": (lambda root: T22._edit(root / cp.T3_5Y_DIR / "summary.json", lambda d: d["window"].update(oos_start="2021-03-02T00:00:00+00:00")), "5 年窗"),
    "rule_missing": (lambda root: (root / cp.T3_5Y_DIR / "summary.json").unlink(), "No such file or directory: .*summary.json"),
    "audit_missing": (lambda root: (root / cp.T3_5Y_AUDIT).unlink(), "pillar_regime_audit_5y.json"),
}


def _scale_nav(root: Path) -> None:
    nav = pl.read_csv(root / "outputs" / cp.T3_5Y / "daily_nav.csv").with_columns((pl.col("portfolio_0.0008") * 1.01).alias("portfolio_0.0008"))
    T22._replace_file(root / "outputs" / cp.T3_5Y / "daily_nav.csv", lambda tmp: nav.write_csv(tmp))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p26: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    root, built = landed_p26
    change, match = REFUSALS[name]
    copied = T22._copy_tree(root, tmp_path)
    change(copied)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        _rebuild(copied, monkeypatch)
    assert built["data"]["gate_1"] == "passed"  # 被拒绝的调用不碰上一份报告


@pytest.mark.slow
def test_report_records_a_drifted_quoted_baseline_book_instead_of_refusing(landed_p26: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, built = landed_p26
    _patch(monkeypatch, root)
    assert all(item["consistent"] for item in built["data"]["track4b"]["book_check"].values()), (built["data"]["track4b"]["book_check"], cp.BASELINE_BOOK)
    assert "项都与重算一致" in built["markdown"]
    monkeypatch.setattr(cp, "BASELINE_BOOK", {**cp.BASELINE_BOOK, "recent_sharpe_008": 9.0, "recent_touch_maker_sharpe": round(built["data"]["track4b"]["baseline_book"]["recent_touch_maker_sharpe"], 2)})
    data = cp.build_p26_report(root, created_at=FIXED, boot=SMALL_BOOT, gate_1="passed", scan={"included": []})["data"]
    check = data["track4b"]["book_check"]
    assert check["recent_sharpe_008"] == {"quoted": 9.0, "recomputed": built["data"]["track4b"]["baseline_book"]["recent_sharpe_008"], "consistent": False}
    assert check["recent_touch_maker_sharpe"]["consistent"] is True  # 按引用位数四舍五入后一致
    assert data["track4b"]["promotion"] == built["data"]["track4b"]["promotion"]  # 门槛照登记值判定，不随引用值变


def test_quoted_match_rounds_the_recomputed_value_to_the_quoted_precision() -> None:
    assert cp.quoted_match(2.3750384, 2.38) and cp.quoted_match(2.3087370, 2.309) and cp.quoted_match(0.42684, 0.4268) and cp.quoted_match(2.0499, 2.05)
    assert not cp.quoted_match(2.0406654, 2.05) and not cp.quoted_match(None, 2.38) and not cp.quoted_match(float("nan"), 2.38)
    check = cp.book_check26({"recent_sharpe_008": 2.3087370, "recent_ann_return": 0.42684, "recent_mdd": 0.11734, "recent_sharpe_015": 2.0406654, "recent_touch_maker_sharpe": 2.3750384}, cp.BASELINE_BOOK)
    assert [key for key, item in check.items() if not item["consistent"]] == ["recent_sharpe_015"] and list(check) == list(cp.BOOK_LABELS)


@pytest.mark.slow
def test_the_entry_writes_the_report_only_with_a_real_record_for_passed(landed_p26: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, built = landed_p26
    copied = T22._copy_tree(root, tmp_path)
    _patch(monkeypatch, copied)
    real = cp.build_p26_report  # 入口不接 Bootstrap / 试验池参数：这里换成登记设置的小样本（正式报告按矩阵登记的 10,000 次跑）
    monkeypatch.setattr(cp, "build_p26_report", lambda root_, **kwargs: real(root_, **{"boot": SMALL_BOOT, "scan": SCAN, **kwargs}))
    with pytest.raises(SystemExit) as refused:
        cli(["--gate-1", "passed", "--root", str(copied)])
    assert refused.value.code == 2 and not (copied / cp.OUT_DIR).exists()
    with pytest.raises(SystemExit):
        cli(["--gate-1", "passed", "--gate-1-note", "手写", "--root", str(copied)])
    with pytest.raises(SystemExit):
        cli(["--gate-1", "failed", "--gate-1-note", "x", "--test-record", "missing.json", "--root", str(copied)])
    assert cli(["--root", str(copied)]) == 0  # unknown + 依据原文
    assert (copied / cp.OUT_DIR / "comparison.json").exists() and "Gate 1 测试记录：**unknown**" in (copied / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert cli(["--gate-1", "failed", "--gate-1-note", "fixture 未通过", "--root", str(copied)]) == 0
    data = json.loads((copied / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert data["gate_1"] == "failed" and data["gate_1_note"] == "fixture 未通过" and data["decisions"]["q_v3"]["passed_all"] == []
    assert built["data"]["gate_1"] == "passed"
    fresh = T22._copy_tree(root, tmp_path)  # 容量审计：与报告出自同一次构建，只写一次，第二次在构建之前就拒绝
    _patch(monkeypatch, fresh)
    assert cli(["--capacity-audit", "--root", str(fresh)]) == 0
    audit = json.loads((fresh / cp.OUT_DIR / cp.CAPACITY_JSON).read_text(encoding="utf-8"))
    assert audit == json.loads((fresh / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))["track4c"]  # 与报告出自同一次构建
    assert audit["run_id"] == cp.CAPACITY_BASELINE and audit["passed_all"] == []  # Gate 1 = unknown 时没有五条全过的 Q_v3：回落到 Q_v2 基线
    assert (fresh / cp.OUT_DIR / cp.CAPACITY_MD).read_text(encoding="utf-8") == "\n".join(cp.render_capacity_markdown(audit)) + "\n"
    before = (fresh / cp.OUT_DIR / "comparison.json").read_bytes()
    with pytest.raises(FileExistsError, match="容量审计只写一次"):
        cli(["--capacity-audit", "--root", str(fresh)])
    assert (fresh / cp.OUT_DIR / "comparison.json").read_bytes() == before
    with pytest.raises(FileExistsError, match="只写一次"):
        cp.write_capacity_outputs(fresh, audit)


# ======================================================================================
# 四、落盘复现（只在全量档运行）
# ======================================================================================
@pytest.mark.skipif(not (REPO_ROOT / cp.OUT_DIR / "comparison.json").exists(), reason="本机没有阶段二十六的入库对比报告（依赖不入库的本地明细）")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p26_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p26_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
