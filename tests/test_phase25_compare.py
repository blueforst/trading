"""阶段二十五：联合层横向对比模块与入口的测试（docs/PHASE25_REGISTER.md 第 3.4 / 3.5 节与第 6 节）。

覆盖：
1. 模块登记：``compare_p25.py`` 进 ``JOINT_MODULES``、入口复用阶段二十二-FIX 的 Gate 记录器（只换入口名与必测范围）、产出目录与 Track 3 的三件文件；
2. 纯函数：条件触发的 Q_v3 运行清单、K_CARRY 五条判定与胜出者、Carry 三段指标按段起点重新基化（与逐配对记录的退出原因）、触发判定的落盘一致性、
   联合账户 Q_v3 的五条晋级门禁；
3. 一场 5 年 Carry 的登记核对（窗口 / 阶段 / 仓库相对路径 / 日净值复利）与拒绝路径；
4. 落盘复现（只在全量档运行；申请生产登记册夹具）。

伪造入库树上的整份报告用例本轮没有做（时间预算）：整份报告的装配由第 4 条的入库复现用例覆盖。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import test_phase12a_quad_and_tcn as T12
import test_phase5_carry as T5
import yaml
from landed_paths import needs_rule_sources

import scripts.compare_phase25 as entry
from scripts import compare_phase24 as entry24
from src.carry import backtester as cb
from src.carry import pipeline as cpl
from src.config import REPO_ROOT
from src.indep_ai.report import jsonable
from src.joint import compare_p25 as cp

MATRIX = cp.load_matrix(REPO_ROOT)
LIMITS = MATRIX["promotion_gates_q_v3_dev_only"]["criteria"]
SEGMENTS = ("full_5y", "early_era", "recent_era")


# ======================================================================================
# 一、登记与入口
# ======================================================================================
def test_compare_p25_is_registered_in_the_joint_layer_and_the_entry_reuses_the_gate_recorder() -> None:
    assert "compare_p25.py" in T12.JOINT_MODULES and "quad_pillar.py" in T12.JOINT_MODULES
    assert entry.CRITICAL_GLOBS == (*entry24.CRITICAL_GLOBS, "tests/test_phase25_*.py") and entry.RECORD_TOOL == "scripts/compare_phase25.py --record-tests"
    assert len(entry.QUESTIONS) == len(entry.LABELS) == len(cp.QUESTIONS) == 4 and {key for key, _ in cp.QUESTIONS} == set(entry.QUESTIONS)
    assert cp.OUT_DIR == "reports/joint/phase25_orthogonal_pillars" and cp.MATRIX_PATH == "docs/phase25_matrix.yaml" and cp.POOL_UNTIL == "阶段二十五"
    assert cp.CARRY_OUT == "reports/carry/phase25_carry_5y" and cp.CARRY_FILES == ("segments.md", "segments.json", "trigger.json")
    assert cp.CARRY_RUNS == ("p25_carry_base_5y", "p25_carry_wide_5y", "p25_carry_econ_5y") and cp.CARRY_TRIGGER_RUN == "p25_q3_carry_v2"
    assert {item[0] for item in cp.CARRY_SEGMENTS} == set(SEGMENTS) and [item[3] for item in cp.CARRY_SEGMENTS] == [1918, 1005, 913]
    assert cp.AI_RUNS.keys() == {"p25_mid_lgbm_28", "p25_mid_lgbm_pm", "p25_h8_lgbm_28", "p25_h8_lgbm_pm", "p25_h4_lgbm_pm"} and len(cp.TRACK_CELLS["mid"]) == 6
    matrix_runs = {str(item["id"]) for item in MATRIX["track1_midcap_ai"]["mandatory_runs"]} | {str(item["id"]) for item in MATRIX["track2_short_horizon_ai"]["mandatory_runs"]}
    assert matrix_runs == set(cp.AI_RUNS) and set(cp.MID_GUARD) >= {"universe.rank_min", "trading.max_adv_participation"}
    assert float(LIMITS["sharpe_008_strictly_above"]) == 2.309 and float(LIMITS["ann_return_min"]) == 0.4268 and float(LIMITS["touch_maker_sharpe_min"]) == 2.38
    assert int(LIMITS["max_deleverage_triggers"]) == 6 and float(LIMITS["min_margin_ratio_floor"]) == 0.35 and int(cp.NEFF_BASELINE * 100) == 278


def test_q3_plan_lists_exactly_the_triggered_joint_runs() -> None:
    none = {"K_MID": False, "K_SHORT": False, "K_CARRY": False}
    assert cp.q3_plan(none) == []  # 三轨都不过线：零运行
    assert cp.q3_plan({**none, "K_MID": True}) == ["p25_q3_midcap", "p25_q3_full_mk"]
    assert cp.q3_plan({**none, "K_CARRY": True}) == ["p25_q3_carry_v2", "p25_q3_full_mk"]
    two = {**none, "K_MID": True, "K_SHORT": True}
    assert cp.q3_plan(two) == ["p25_q3_midcap", "p25_q3_short", "p25_q3_full", "p25_q3_full_mk"]
    assert cp.q3_plan({"K_MID": True, "K_SHORT": True, "K_CARRY": True}) == ["p25_q3_carry_v2", "p25_q3_midcap", "p25_q3_short", "p25_q3_full", "p25_q3_full_mk"]
    assert cp.q3_legs("p25_q3_midcap", two) == [("midcap_ai", 0.6)] and cp.q3_legs("p25_q3_short", two) == [("short_ai", 0.5)]
    assert cp.q3_legs(cp.FULL_RUN, two) == [("midcap_ai", 0.6), ("short_ai", 0.5)] and cp.q3_legs("p25_q3_carry_v2", two) == []
    assert cp.q3_legs("p25_q3_full_mk", two) == []  # 触价核验场的腿来自它的来源场，由报告按落盘的最高夏普场解析


# ======================================================================================
# 二、Track 3：三段指标与 K_CARRY
# ======================================================================================
def _ledger(days: int, *, start: str = "2021-03-01", daily: float = 0.0002) -> pl.DataFrame:
    hours = pl.datetime_range(
        datetime.fromisoformat(f"{start}T00:00:00+00:00"), datetime.fromisoformat(f"{start}T00:00:00+00:00") + pl.duration(days=days) - pl.duration(hours=1),
        interval="1h", time_zone="UTC", eager=True,
    ).dt.strftime("%Y-%m-%dT%H:%M:%S%.3f+0000")
    step = float(np.log1p(daily) / 24.0)
    equity = np.exp(step * np.arange(hours.len()))
    held = (np.arange(hours.len()) % 48) < 24  # 一天持仓、一天空仓交替
    return pl.DataFrame({
        "timestamp": hours, "equity": equity, "spot_weight": pl.Series(np.where(held, 0.3, 0.0)), "perp_gross_notional": pl.Series(np.where(held, 0.3, 0.0)),
        "margin_ratio": pl.Series(np.where(held, 0.5, np.nan)), "margin_guard": (np.arange(hours.len()) % 48) == 23,
        "carry_n_halvings": np.isin(np.arange(hours.len()), (30, 31)) + 2 * (np.arange(hours.len()) == 150),  # 逐小时的减半次数：第 30 / 31 小时各 1 次、第 150 小时 2 次
    })


def test_carry_segment_rebases_at_the_segment_start_and_counts_exits() -> None:
    ledger = _ledger(10)
    trades = pl.DataFrame({
        "exit_time": ["2021-03-02T08:00:00.000+0000", "2021-03-04T08:00:00.000+0000", "2021-03-08T08:00:00.000+0000", None],
        "exit_reason": [cb.EXIT_SIGNAL, cb.EXIT_BASIS, cb.EXIT_STALE, cb.EXIT_OPEN],
    })
    full = cp.carry_segment(ledger, "2021-03-01", "2021-03-10", initial=1.0, trades=trades)
    assert full["n_days"] == 10 and full["n_hours"] == 240 and full["initial_equity"] == 1.0
    assert full["total_return"] == pytest.approx(float(ledger["equity"][-1]) - 1.0, rel=1e-12) and full["end_equity"] == pytest.approx(ledger["equity"][-1])
    assert full["avg_spot_utilization"] == pytest.approx(0.15) and full["min_margin_ratio"] == pytest.approx(0.5)  # 最低保证金率只在持仓小时上取
    assert (full["n_exit_signal"], full["n_exit_basis"], full["n_exit_stale"], full["n_closed"]) == (1, 1, 1, 3) and full["margin_guard_hours"] == 5
    assert full["n_halvings"] == 4 and full["sharpe"] is not None and full["max_drawdown"] <= 0.0 < 1e-12
    first = cp.carry_segment(ledger, "2021-03-01", "2021-03-05", initial=1.0)
    second = cp.carry_segment(ledger, "2021-03-06", "2021-03-10")  # 段初权益缺省取段起点之前最后一小时（2021-03-05 23:00）的权益
    assert second["initial_equity"] == pytest.approx(ledger["equity"][119]) and (first["n_days"], second["n_days"]) == (5, 5)
    assert (1.0 + first["total_return"]) * (1.0 + second["total_return"]) - 1.0 == pytest.approx(full["total_return"], rel=1e-9)
    with pytest.raises(ValueError, match="之前没有账本小时"):
        cp.carry_segment(ledger, "2021-02-20", "2021-03-02")
    with pytest.raises(ValueError, match="没有任何小时"):
        cp.carry_segment(ledger, "2021-05-01", "2021-05-02")


def _carry_data(*, early: float, recent: float, stress: float, gain: float) -> dict[str, Any]:
    def run(early_value: float, recent_value: float, stress_value: float, margin: float | None = 0.55) -> dict[str, Any]:
        full = early_value + recent_value
        base_block = {"total_return": full, "sharpe": 3.4, "max_drawdown": -0.012, "min_margin_ratio": margin, "n_exit_basis": 1}
        early_block, recent_block = {"total_return": early_value, "sharpe": 3.0, "max_drawdown": -0.01, "min_margin_ratio": margin}, {"total_return": recent_value}
        return {"segments": {
            "full_5y": {"base": base_block, "tiers": {cp.STRESS_TAG: {"total_return": stress_value}}},
            "early_era": {"base": early_block, "tiers": {cp.STRESS_TAG: {"total_return": stress_value / 2.0}}},
            "recent_era": {"base": recent_block, "tiers": {cp.STRESS_TAG: {"total_return": stress_value / 2.0}}},
        }}

    return {"segments": [{"name": name} for name in SEGMENTS], "labels": dict(cp.CARRY_SEGMENT_LABELS), "runs": {
        cp.CARRY_BASE: run(0.10, 0.08, 0.15), "p25_carry_wide_5y": run(0.10 + early, 0.08 + recent, 0.15 + stress), "p25_carry_econ_5y": run(0.10 + gain, 0.08 + 0.01, 0.15 + 0.02),
    }}


def test_k_carry_verdict_judges_five_items_and_picks_the_higher_full_return() -> None:
    data = _carry_data(early=0.02, recent=0.02, stress=0.01, gain=0.05)
    verdict = cp.k_carry_verdict(data, matrix=MATRIX)
    wide, econ = verdict["candidates"]["p25_carry_wide_5y"], verdict["candidates"]["p25_carry_econ_5y"]
    assert all(wide["checks"].values()) and wide["passed"] and wide["values"]["full_cum_ret_gain"] == pytest.approx(0.04)
    assert econ["passed"] and econ["checks"]["beat_base_early_cum_ret"] and econ["checks"]["beat_base_recent_cum_ret"]
    assert verdict["passed"] and verdict["track3_best"] == "p25_carry_econ_5y" and verdict["trigger_run"] == "p25_q3_carry_v2"  # 两者都过：取 5 年累计净收益更高者
    failed = cp.k_carry_verdict(_carry_data(early=-0.01, recent=0.02, stress=-0.01, gain=0.01), matrix=MATRIX)
    block = failed["candidates"]["p25_carry_wide_5y"]
    assert not block["passed"] and set(block["failed"]) == {"beat_base_early_cum_ret", "min_full_5y_cum_ret_gain_pct", "margin_and_stress"}
    assert failed["candidates"]["p25_carry_econ_5y"]["failed"] == ["min_full_5y_cum_ret_gain_pct"] and not failed["passed"] and failed["track3_best"] is None
    thin = _carry_data(early=0.05, recent=0.05, stress=0.05, gain=0.05)
    thin["runs"]["p25_carry_wide_5y"]["segments"]["full_5y"]["base"]["min_margin_ratio"] = 0.39
    assert "margin_and_stress" in cp.k_carry_verdict(thin, matrix=MATRIX)["candidates"]["p25_carry_wide_5y"]["failed"]
    lines = cp.render_carry_markdown(data, verdict)
    assert lines[0].startswith("# 阶段二十五 Track 3") and "过线，Track3_best = p25_carry_econ_5y" in "\n".join(lines)
    T5.assert_tables_well_formed("\n".join(lines))


def test_trigger_consistency_reports_every_tampered_field() -> None:
    data = _carry_data(early=0.02, recent=0.02, stress=0.01, gain=0.05)
    rebuilt = cp.k_carry_verdict(data, matrix=MATRIX)
    assert cp.carry_trigger_consistency(json.loads(json.dumps(rebuilt)), rebuilt)["consistent"]
    landed = json.loads(json.dumps(rebuilt))
    landed["passed"], landed["track3_best"] = False, None
    landed["candidates"]["p25_carry_wide_5y"]["values"]["full_sharpe"] = 9.9
    report = cp.carry_trigger_consistency(landed, rebuilt)
    assert not report["consistent"] and {key for key, ok in report["checks"].items() if not ok} == {"passed", "track3_best", "value:p25_carry_wide_5y:full_sharpe"}
    mid = {"passed": True, "trigger_run": "p25_q3_midcap", "checks": {"a": True}, "thresholds": {"x": 1.1}, "best": {"cell": "c", "source_run": "r", "path": "D", "mode": "defensive"}, "values": {"v": 0.5, "none": None}}
    assert cp.trigger_consistency(json.loads(json.dumps(mid)), mid, ("cell", "source_run"))["consistent"]
    other = json.loads(json.dumps(mid))
    other["best"]["source_run"], other["values"]["v"] = "another_run", 0.50000000000001  # 不在核对键里的字段变了不算；数值差 1e-14 在容差内
    checked = cp.trigger_consistency(other, mid, ("cell",))
    assert checked["consistent"] and not cp.trigger_consistency({**other, "values": {"v": 0.6, "none": None}}, mid, ("cell",))["consistent"]


# ======================================================================================
# 三、Track 4：Q_v3 的五条晋级门禁
# ======================================================================================
def _run(base: float, stress: float, maker: float, ann: float, drawdown: float, *, triggers: int = 2, margin: float = 0.4) -> dict[str, Any]:
    groups = ("g1", "g2", "g3")
    return {
        cp.BASE_TAG: base, cp.STRESS_TAG: stress, cp.MAKER_TAG: maker, "ann_return": ann, "max_drawdown": drawdown, "calmar": ann / abs(drawdown),
        "group_sharpes": dict.fromkeys(groups, base), "group_triggers": dict.fromkeys(groups, triggers), "group_min_margin_ratio": dict.fromkeys(groups, margin),
        "groups": list(groups),
    }


def _by_tag(base: dict[str, Any], runs: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for tag in cp.JOINT_TAGS:
        out[tag] = {cp.BASELINE_JOINT: {**base, "sharpe": base[tag]}, cp.LEGACY_JOINT: {**base, "sharpe": base[tag] - 0.5}}
        out[tag].update({run_id: {**view, "sharpe": view[tag]} for run_id, view in runs.items()})
    return out


def test_q_v3_promotion_judges_five_items_and_needs_the_touch_maker_run() -> None:
    base = {"calmar": 0.4268 / 0.1173, "group_triggers": {"g1": 2, "g2": 2, "g3": 2}, "group_min_margin_ratio": {"g1": 0.38, "g2": 0.38, "g3": 0.38}, cp.BASE_TAG: 2.3087, cp.STRESS_TAG: 2.0407, cp.MAKER_TAG: 2.375, "ann_return": 0.4268, "max_drawdown": -0.1173}
    runs = {"p25_q3_midcap": _run(2.5, 2.1, 2.4, 0.45, -0.10), cp.MK_RUN: _run(2.6, 2.06, 2.39, 0.52, -0.118)}
    verdict = cp.q_v3_promotion(_by_tag(base, runs), limits=LIMITS, gate_1="passed", sealed=True)
    midcap, mk = verdict["candidates"]["p25_q3_midcap"], verdict["candidates"][cp.MK_RUN]
    assert midcap["failed"] == ["c_stress_and_maker"] and midcap["n_passed"] == 4 and midcap["checks"]["c_stress_and_maker"]["touch_maker_sharpe"] is None
    assert mk["passed"] and verdict["passed"] == [cp.MK_RUN] and cp.LEGACY_JOINT not in verdict["candidates"]
    assert mk["checks"]["b_drawdown"]["shallower"] is False and mk["checks"]["b_drawdown"]["calmar_gain"] >= 0.30  # 回撤更深，但卡玛比率提升 ≥ +0.30 且回撤 ≤ 12%
    again = cp.q_v3_promotion(_by_tag(base, {**runs, cp.MK_RUN: _run(2.6, 2.06, 2.39, 0.52, -0.13)}), limits=LIMITS, gate_1="unknown", sealed=True)
    assert again["candidates"][cp.MK_RUN]["failed"] == ["b_drawdown", "e_gate_and_seal"] and again["passed"] == []
    risky = _by_tag(base, {**runs, "p25_q3_midcap": _run(2.5, 2.1, 2.4, 0.45, -0.10, triggers=7, margin=0.30)})
    assert "d_margin_and_triggers" in cp.q_v3_promotion(risky, limits=LIMITS, gate_1="passed", sealed=True)["candidates"]["p25_q3_midcap"]["failed"]
    with pytest.raises(ValueError, match="对不上"):
        cp.q_v3_promotion(_by_tag({**base, "ann_return": 0.3}, runs), limits=LIMITS)
    assert [len(row) for row in cp._promotion_rows(verdict)] == [7, 7]


# ======================================================================================
# 四、一场 5 年 Carry 的登记核对
# ======================================================================================
def _carry_tree(root: Path, run_id: str = cp.CARRY_BASE) -> dict[str, Any]:
    days = 1918
    daily = np.full(days, 0.0001)
    nav = pl.DataFrame({"date": [str((datetime(2021, 3, 1) + __import__("datetime").timedelta(days=index)).date()) for index in range(days)], "carry_0.0008": np.cumprod(1.0 + daily)})
    (root / "outputs" / run_id).mkdir(parents=True)
    nav.write_csv(root / "outputs" / run_id / "daily_nav.csv")
    (root / cp.CARRY_DIR / run_id).mkdir(parents=True)
    (root / cp.CARRY_DIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": {"account": {"initial_equity": 1.0}}}), encoding="utf-8")
    summary = {
        "run_id": run_id, "stage": cpl.STAGE_P25, "smoke": False,
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": days, "panel_end": "2026-05-31T23:00:00+00:00"},
        "data": {"end": "2026-05-31T23:00:00+00:00", "source": cp.PANEL_TEXT.replace("p13a_dev_panels/panel", "p25_dev_carry_5y_panels/panel")},
        "account": {"max_balance_sheet_error": 1e-14}, "metrics": {"total_return": float(np.prod(1.0 + daily) - 1.0)}, "cost": {"fee_perp_one_way": 0.0008},
    }
    return summary


def test_check_carry_run_verifies_the_window_stage_paths_and_the_nav_compounding(tmp_path: Path) -> None:
    summary = _carry_tree(tmp_path)
    record = cp.check_carry_run(tmp_path, cp.CARRY_BASE, summary)
    assert record == {"run_id": cp.CARRY_BASE, "right_edge": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00",
                      "source": "outputs/p25_dev_carry_5y_panels/panel", "n_days": 1918}
    assert cp.carry_tag(0.0015) == "0.1500%" and cp.carry_tag(0.0008) == "0.0800%"
    for _name, change, pattern in (
        ("smoke", {"smoke": True}, "阶段二十五运行"), ("stage", {"stage": "x"}, "阶段二十五运行"), ("run", {"run_id": "p25_carry_wide_5y"}, "阶段二十五运行"),
        ("window", {"window": {**summary["window"], "oos_start": "2021-03-02T00:00:00+00:00"}}, "完整 5 年窗"),
        ("seal", {"window": {**summary["window"], "panel_end": "2026-06-30T23:00:00+00:00"}}, "越过"),
        ("path", {"data": {**summary["data"], "source": "E:\\\\repo\\\\outputs\\\\p25_dev_carry_5y_panels\\\\panel"}}, "仓库相对路径"),
        ("identity", {"account": {"max_balance_sheet_error": 1e-6}}, "资产负债表恒等式"),
        ("return", {"metrics": {"total_return": 0.9}}, "对不上"),
    ):
        with pytest.raises(ValueError, match=pattern):
            cp.check_carry_run(tmp_path, cp.CARRY_BASE, {**summary, **change})


def test_carry_outputs_are_written_once_and_the_cli_refuses_to_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _carry_data(early=0.02, recent=0.02, stress=0.01, gain=0.05)
    trigger = cp.k_carry_verdict(data, matrix=MATRIX)
    written = cp.write_carry_outputs(tmp_path, data, trigger)
    assert [path.name for path in written] == list(cp.CARRY_FILES) and all(path.exists() for path in written)
    assert json.loads((tmp_path / cp.CARRY_OUT / cp.CARRY_TRIGGER).read_text(encoding="utf-8"))["passed"] is True
    with pytest.raises(FileExistsError, match="只写一次"):
        cp.write_carry_outputs(tmp_path, data, trigger)
    (tmp_path / "docs").mkdir()
    (tmp_path / cp.MATRIX_PATH).write_text((REPO_ROOT / cp.MATRIX_PATH).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(cp, "carry_inputs", lambda root, seals=None: data)
    with pytest.raises(FileExistsError):
        entry.main(["--carry-report", "--root", str(tmp_path)])


# ======================================================================================
# 五、落盘复现（只在全量档运行）
# ======================================================================================
@pytest.mark.skipif(not (REPO_ROOT / cp.OUT_DIR / "comparison.json").exists(), reason="本机没有阶段二十五的入库对比报告（依赖不入库的本地明细）")
@pytest.mark.slow
@needs_rule_sources()
def test_landed_p25_report_is_reproduced_from_the_landed_runs(production_rule_sources: Any) -> None:
    landed = json.loads((REPO_ROOT / cp.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p25_report(  # 带上入库报告的生成时间：Markdown 的「生成」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"]
    )
    assert json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False)) == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    T5.assert_tables_well_formed(built["markdown"])
