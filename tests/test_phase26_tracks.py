"""阶段二十六：Track 1（干净版 Carry 10%）的横向对比底座与 Track 2 零重训格登记的测试（docs/PHASE26_REGISTER.md 第 4 节、口径 K26-2 / K26-6 / K26-7）。

覆盖：
1. 模块登记：联合层模块集合锁、导入只落在允许的根、门槛常数照录矩阵、Track 2 的 14 个候选与六个格照录矩阵；
2. 纯函数：``K_CARRY26`` 五条判定与胜出场、失败条目的中文说明、``_aligned_corr`` 取两条序列较晚的起点；
3. 合成 Carry 树（三场 5 年 Carry、各四档逐小时账本 + 逐日净值 + 逐配对记录；基准档的段累计净收益按任务书引用值确定性地造出来）：
   三段指标、引用值核对、触发判定、只写一次、入口、登记核对的拒绝路径；
4. 落盘复现（只在全量档运行）。
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import test_phase22_compare as T22
import yaml
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

import scripts.compare_phase26 as entry
from scripts.compare_phase26 import main as cli
from src.carry import backtester as cb
from src.carry import metrics as cm
from src.config import REPO_ROOT
from src.indep_ai import cells as ce
from src.indep_ai import compare_p23 as c23
from src.indep_ai.report import jsonable
from src.joint import compare_p25 as c25
from src.joint import compare_p26 as cp

FIXED = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
MATRIX = cp.load_matrix(REPO_ROOT)
EARLY_HOURS, RECENT_HOURS = 1005 * 24, 913 * 24
# 三场 Carry 的基准档：运行名 → (早期段累计净收益, 近期段累计净收益, 缺线强平笔数, 最低保证金率)；基准的两段取任务书引用值
CARRY26: dict[str, tuple[float, float, int, float]] = {
    cp.CARRY26_BASE: (0.1540, 0.0835, 0, 0.29), "p26_carry_t15_econ10": (0.1763, 0.0974, 0, 0.2836), "p26_carry_t20_econ10": (0.1750, 0.0950, 2, 0.28),
}
TIER_FILES: dict[str, str] = {"0.0800%": "hourly_ledger.csv", "0.0500%": "hourly_ledger_0.0005.csv", "0.1000%": "hourly_ledger_0.0010.csv", "0.1500%": "hourly_ledger_0.0015.csv"}


# ======================================================================================
# 一、模块登记与纯函数
# ======================================================================================
def test_compare_p26_is_registered_in_the_joint_layer_and_stays_inside_its_boundaries() -> None:
    import test_phase12a_quad_and_tcn as T12

    module = REPO_ROOT / "src" / "joint" / "compare_p26.py"
    script = REPO_ROOT / "scripts" / "compare_phase26.py"
    assert module.exists() and script.exists() and "compare_p26.py" in T12.JOINT_MODULES
    assert src_roots(imported_modules(module)) <= T12.JOINT_ALLOWED
    assert cp.OUT_DIR == "reports/joint/phase26_slow_statarb_carry" and cp.STAGE.startswith("阶段二十六") and cp.MATRIX_PATH == "docs/phase26_matrix.yaml"
    assert cp.CARRY26_OUT == "reports/carry/phase26_carry_5y" and cp.STATARB_OUT == "reports/stat_arb/phase26_statarb" and cp.CARRY26_TRIGGER_RUN == "p26_q3_carry"
    assert cp.CARRY26_RUNS == (cp.CARRY26_BASE, "p26_carry_t15_econ10", "p26_carry_t20_econ10") and cp.CARRY26_BASE == "p25_carry_base_5y"
    assert entry.RECORD_TOOL == "scripts/compare_phase26.py --record-tests" and entry.CRITICAL_GLOBS[-1] == "tests/test_phase26_*.py"
    assert entry.CRITICAL_GLOBS[:-1] == entry.previous.CRITICAL_GLOBS
    for name in ("build_p26_report", "render_p26_markdown", "q3_plan26", "q_v3_promotion26", "check_joint_run26", "check_ai_input26", "check_rule_run26"):
        assert name in cp.__all__ and callable(getattr(cp, name))
    assert tuple(cp.p26_answers.__code__.co_varnames[:1]) == ("data",) and tuple(cp.p26_decisions.__code__.co_varnames[:1]) == ("data",)


def test_module_registers_the_carry_gate_and_the_fourteen_slow_candidates_verbatim() -> None:
    assert cp.K_CARRY26_LIMITS == MATRIX["track1_clean_carry_5y"]["pass_gate_k_carry26"]
    assert [str(item["id"]) for item in MATRIX["track1_clean_carry_5y"]["mandatory_runs"]] == ["p26_carry_t15_econ10", "p26_carry_t20_econ10"]
    assert cp.CARRY26_BOOK == {"early_era": 0.1540, "recent_era": 0.0835, "full_5y": 0.2504, "cum_ret_015": 0.2359}
    track = MATRIX[ce.P26_SECTION]
    assert ce.P26_MATRIX_PATH == cp.MATRIX_PATH == "docs/phase26_matrix.yaml" and ce.P26_STAGE.startswith("阶段二十六") and cp.STAGE.startswith("阶段二十六")
    runs = [str(item["id"]) for item in track["mandatory_runs"]]
    order = ce.p26_candidate_order(MATRIX)
    assert [name for name, _ in order] == [*runs, *[str(item["id"]) for item in track["mandatory_cells"]]] and len(order) == 14
    assert [kind for _, kind in order] == ["run", "run", "run", "blend", "run", "run", "run", "blend", "cell", "cell", "cell", "cell", "cell", "cell"]
    gate = track[ce.P26_GATE]
    assert ce.P26_MAX_SEED_RANGE in gate and float(gate[ce.P26_MAX_SEED_RANGE]) == 0.30 and float(gate["max_ann_turnover"]) == 45.0
    cells = ce.p26_all_cells(MATRIX)
    assert [cell.id for cell in cells] == [str(item["id"]) for item in track["mandatory_cells"]]
    assert [cell.path for cell in cells] == ["D", "A", "D", "D", "A", "D"] and [cell.stride for cell in cells] == [1, 3, 1, 1, 7, 1]
    assert [cell.mode for cell in cells].count(ce.REGIME_OFF) == 0 and all(cell.resize_fraction == 0.5 for cell in cells if cell.path == "D")


def test_p26_rules_change_only_the_matrix_keys_of_the_source_run() -> None:
    cells = {cell.id: cell for cell in ce.p26_all_cells(MATRIX)}
    base = ce.p26_rules(REPO_ROOT, cells["p26_h72_blend_reg_d"])
    stride = ce.p26_rules(REPO_ROOT, cells["p26_h168_blend_s7_reg"])
    assert base.resize_fraction == 0.5 and stride.resize_fraction is None
    assert (int(stride.decision_stride_days), int(stride.decision_day_phase)) == (7, 0)
    assert (int(base.decision_stride_days), int(base.decision_day_phase)) == (int(ce.p26_params(REPO_ROOT, cells["p26_h72_blend_reg_d"]).rules.decision_stride_days), int(base.decision_day_phase))
    for cell in cells.values():
        rules = ce.p26_rules(REPO_ROOT, cell)
        assert rules.regime_scale_mode == cell.mode != ce.REGIME_OFF and rules.execution_watch is True and int(rules.regime_defillama_lag) == 1
        assert (rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband) == c23.TIER_DB03
        assert rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative
    with pytest.raises(KeyError, match="不在 Phase 26 登记的格清单里"):
        ce.p26_find_cell(MATRIX, "p26_h72_blend_x")


def test_k_carry26_verdict_judges_five_items_and_picks_the_higher_full_return() -> None:
    def segments(early: float, recent: float, *, stress: float | None = None, drawdown: float = -0.002, sharpe: float = 7.0, stale: int = 0, halvings: int = 9, margin: float = 0.29) -> dict[str, Any]:
        full = (1.0 + early) * (1.0 + recent) - 1.0
        block = {"total_return": full, "max_drawdown": drawdown, "sharpe": sharpe, "min_margin_ratio": margin, "n_exit_stale": stale, "n_exit_basis": 0, "n_halvings": halvings}
        return {
            "early_era": {"base": {**block, "total_return": early}}, "recent_era": {"base": {**block, "total_return": recent}},
            "full_5y": {"base": block, "tiers": {cp.STRESS_TAG: {"total_return": full - 0.0145 if stress is None else stress}}},
        }

    base = segments(0.1540, 0.0835)
    better = segments(0.1763, 0.0974)
    higher = segments(0.1900, 0.1000)
    data = {"runs": {cp.CARRY26_BASE: {"segments": base}, "p26_carry_t15_econ10": {"segments": better}, "p26_carry_t20_econ10": {"segments": higher}}}
    verdict = cp.k_carry26_verdict(data, MATRIX)
    assert verdict["passed"] is True and verdict["track1_best"] == "p26_carry_t20_econ10" and verdict["trigger_run"] == "p26_q3_carry"
    assert verdict["thresholds"] == MATRIX["track1_clean_carry_5y"]["pass_gate_k_carry26"]
    assert all(item["passed"] and item["failed"] == [] for item in verdict["candidates"].values())
    # 早期段没有跑赢 / 0.15% 档没有跑赢基准（基准档的 0.15% 档 = 0.2504 − 0.0145）
    failing = {
        "p26_carry_t15_econ10": segments(0.1535, 0.1100), "p26_carry_t20_econ10": segments(0.1763, 0.0974, stress=0.2358),
    }
    verdict = cp.k_carry26_verdict({"runs": {cp.CARRY26_BASE: {"segments": base}, **{run: {"segments": item} for run, item in failing.items()}}}, MATRIX)
    assert verdict["passed"] is False and verdict["track1_best"] is None
    assert verdict["candidates"]["p26_carry_t15_econ10"]["failed"] == ["beat_base_early_cum_ret"]
    assert verdict["candidates"]["p26_carry_t20_econ10"]["failed"] == ["gain_and_stress"]
    stale = cp.k_carry26_verdict({"runs": {cp.CARRY26_BASE: {"segments": base}, "p26_carry_t15_econ10": {"segments": segments(0.1763, 0.0974, stale=1)}}}, MATRIX)
    assert stale["candidates"]["p26_carry_t15_econ10"]["failed"] == ["drawdown_sharpe_exits"]
    assert "缺线强平 1" in " ".join(cp.carry26_failure_labels(stale["candidates"]["p26_carry_t15_econ10"], stale["thresholds"]))
    deep = cp.k_carry26_verdict({"runs": {cp.CARRY26_BASE: {"segments": base}, "p26_carry_t15_econ10": {"segments": segments(0.1763, 0.0974, drawdown=-0.0155)}}}, MATRIX)
    assert deep["candidates"]["p26_carry_t15_econ10"]["failed"] == ["drawdown_sharpe_exits"]
    thin = cp.k_carry26_verdict({"runs": {cp.CARRY26_BASE: {"segments": base}, "p26_carry_t15_econ10": {"segments": segments(0.1763, 0.0974, margin=0.26, halvings=30)}}}, MATRIX)
    assert thin["candidates"]["p26_carry_t15_econ10"]["failed"] == ["margin_and_halvings"]
    assert cp.k_carry26_verdict({"runs": {cp.CARRY26_BASE: {"segments": base}}}, MATRIX)["candidates"] == {}


def test_aligned_corr_takes_the_later_of_the_two_starts() -> None:
    days = [(datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=index)).strftime("%Y-%m-%d") for index in range(50)]
    values = np.sin(np.arange(50) / 3.0) * 0.01
    shifted = np.cos(np.arange(50) / 3.0) * 0.01
    rho = cp._aligned_corr(days, values, days[2:], shifted[2:], start=None, label="x")
    assert rho == pytest.approx(float(np.corrcoef(values[2:], shifted[2:])[0, 1]), abs=1e-12)
    assert cp._aligned_corr(days, values, days, values, start=days[10], label="x") == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="重叠"):
        cp._aligned_corr(days, values, [f"2030-{index:04d}" for index in range(50)], shifted, start=None, label="x")


# ======================================================================================
# 二、合成 Carry 树
# ======================================================================================
def _equity(early: float, recent: float) -> np.ndarray:
    """基准档的逐小时权益：两段各自等比增长，段末权益恰好是 1 + 段累计净收益；每个自然日乘一个 ±1e-6 的交替扰动（各段最后一天不扰动），
    让日收益有确定的波动而不改变任何一段的段末读数。"""
    hours = np.arange(EARLY_HOURS + RECENT_HOURS)
    trend = np.where(hours < EARLY_HOURS, (1.0 + early) ** ((hours + 1) / EARLY_HOURS), (1.0 + early) * (1.0 + recent) ** ((hours + 1 - EARLY_HOURS) / RECENT_HOURS))
    day = hours // 24
    sign = np.where(day % 2 == 0, 1.0, -1.0)
    sign[np.isin(day, ((EARLY_HOURS - 1) // 24, (EARLY_HOURS + RECENT_HOURS - 1) // 24))] = 0.0
    return trend * (1.0 + 1e-6 * sign)


def _tier_targets(early: float, recent: float, base_full_015: float) -> dict[str, tuple[float, float]]:
    """各成本档的 (早期段, 近期段) 累计净收益：0.15% 档的 5 年累计恰好是 ``base_full_015``（基准场即任务书引用值 0.2359）。"""
    recent_stress = recent - 0.0001
    early_stress = (1.0 + base_full_015) / (1.0 + recent_stress) - 1.0
    return {"0.0500%": (early + 0.006, recent + 0.004), "0.0800%": (early, recent), "0.1000%": (early - 0.004, recent - 0.002), "0.1500%": (early_stress, recent_stress),
            "maker": (early + 0.008, recent + 0.005)}


def _write_ledger(path: Path, equity: np.ndarray, margin: float, halvings: int) -> None:
    start = datetime(2021, 3, 1, tzinfo=UTC)
    hours = np.arange(equity.size)
    pl.DataFrame({
        "timestamp": [f"{start + timedelta(hours=int(hour)):%Y-%m-%dT%H:%M:%S}+00:00" for hour in hours],
        "equity": equity, "spot_weight": np.full(equity.size, 0.3), "perp_gross_notional": np.full(equity.size, 100.0), "margin_ratio": np.full(equity.size, margin),
        "margin_guard": np.zeros(equity.size, dtype=int), "carry_n_halvings": (hours < halvings).astype(int),
    }).write_csv(path)


def _carry_tree26(root: Path) -> None:
    (root / "docs").mkdir(parents=True)
    shutil.copy(REPO_ROOT / cp.MATRIX_PATH, root / cp.MATRIX_PATH)
    days = [(datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=index)).strftime("%Y-%m-%d") for index in range(EARLY_HOURS // 24 + RECENT_HOURS // 24)]
    for run_id, (early, recent, stale, margin) in CARRY26.items():
        out, report = root / "outputs" / run_id, root / cp.CARRY_DIR / run_id
        out.mkdir(parents=True)
        report.mkdir(parents=True)
        (report / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": {"account": {"initial_equity": 1.0}}}), encoding="utf-8")
        targets = _tier_targets(early, recent, 0.2359 if run_id == cp.CARRY26_BASE else (1.0 + early) * (1.0 + recent) - 1.0 - 0.0145)
        nav: dict[str, Any] = {"date": days}
        for tag, (tier_early, tier_recent) in targets.items():
            equity = _equity(tier_early, tier_recent)
            if tag in TIER_FILES:
                _write_ledger(out / TIER_FILES[tag], equity, margin, 9 if tag == "0.0800%" else 0)
            nav[f"carry_{float(tag.rstrip('%')) / 100.0:.4f}" if tag != "maker" else "carry_maker"] = equity[23::24]
        pl.DataFrame(nav).write_csv(out / "daily_nav.csv")
        base = np.asarray(nav["carry_0.0008"], dtype=float)
        metrics = cm.performance(pl.Series("date", days), base, initial_equity=1.0, hourly_equity=_equity(early, recent), periods_per_year=365)
        pl.DataFrame({
            "exit_time": ["2022-06-15T08:00:00+00:00", *["2024-03-01T08:00:00+00:00"] * stale], "exit_reason": [cb.EXIT_SIGNAL, *[cb.EXIT_STALE] * stale],
        }).write_csv(out / "trades.csv")
        summary = {
            "run_id": run_id, "run_name": run_id, "created_at": FIXED.isoformat(), "smoke": False, "stage": cp.CARRY26_STAGES[run_id[:4]],
            "data": {"smoke": False, "source": "outputs/p25_dev_carry_5y_panels/panel", "start": "2020-07-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00"},
            "window": {"panel_start": "2020-07-01T00:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00", "oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00",
                       "n_hours": EARLY_HOURS + RECENT_HOURS, "n_days": len(days), "n_pairs_traded": 84, "pool_size_min": 11, "pool_size_median": 15.0, "pool_size_max": 15},
            "config_line": "fixture", "cost": {"fee_perp_one_way": 0.0008, "fee_spot_one_way": 0.001, "stress_levels": [0.0005, 0.0008, 0.001, 0.0015]},
            "metrics": {**metrics, "n_days": len(days)}, "account": {"max_balance_sheet_error": 0.0, "n_halvings": 9, "min_margin_ratio": margin, "avg_spot_utilization": 0.3},
        }
        (report / "summary.json").write_text(json.dumps(jsonable(summary)), encoding="utf-8")


@pytest.fixture(scope="module")
def carry26(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, Any], dict[str, Any]]]:
    root = tmp_path_factory.mktemp("p26_carry")
    _carry_tree26(root)
    seals: list[dict[str, Any]] = []
    data = cp.carry_inputs26(root, seals=seals)
    trigger = cp.k_carry26_verdict(data, MATRIX)
    yield root, data, trigger
    assert not (root / cp.CARRY26_OUT).exists(), "基准树只读：落盘用例必须在覆盖层里跑"


def test_carry26_tree_reproduces_the_book_and_fires_the_carry_gate(carry26: tuple[Path, dict[str, Any], dict[str, Any]]) -> None:
    root, data, trigger = carry26
    base = data["runs"][cp.CARRY26_BASE]["segments"]
    assert base["early_era"]["base"]["total_return"] == pytest.approx(0.1540, abs=1e-9) and base["recent_era"]["base"]["total_return"] == pytest.approx(0.0835, abs=1e-9)
    # 5 年累计 = (1 + 0.1540) × (1 + 0.0835) − 1 = 0.250359：引用值 0.2504 是四舍五入到万分位的读数，读取函数的容差 5e-5 刚好覆盖
    assert base["full_5y"]["base"]["total_return"] == pytest.approx(0.2504, abs=5e-5) and base["full_5y"]["tiers"][cp.STRESS_TAG]["total_return"] == pytest.approx(0.2359, abs=1e-9)
    assert base["early_era"]["base"]["n_days"] == 1005 and base["recent_era"]["base"]["n_days"] == 913 and base["full_5y"]["base"]["n_days"] == 1918
    assert base["full_5y"]["base"]["min_margin_ratio"] == 0.29 and base["full_5y"]["base"]["n_halvings"] == 9
    assert data["labels"] == dict(c25.CARRY_SEGMENT_LABELS) and [item["name"] for item in data["segments"]] == ["full_5y", "early_era", "recent_era"]
    assert trigger["passed"] is True and trigger["track1_best"] == "p26_carry_t15_econ10" and trigger["trigger_run"] == "p26_q3_carry"
    t20 = trigger["candidates"]["p26_carry_t20_econ10"]
    assert t20["passed"] is False and t20["failed"] == ["drawdown_sharpe_exits"] and t20["values"]["n_exit_stale"] == 2
    t15 = trigger["candidates"]["p26_carry_t15_econ10"]
    assert t15["passed"] and t15["values"]["full_cum_ret_gain"] == pytest.approx(1.1763 * 1.0974 - 1.1540 * 1.0835, abs=1e-9)
    markdown = "\n".join(cp.render_carry26_markdown(data, trigger)) + "\n"
    assert_tables_well_formed(markdown)
    assert "K_CARRY26：过线，Track1_best = p26_carry_t15_econ10" in markdown and "不过线" in markdown


def test_carry26_outputs_are_written_once_and_the_cli_writes_them(carry26: tuple[Path, dict[str, Any], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, data, trigger = carry26
    copied = T22._copy_tree(root, tmp_path)
    assert cli(["--carry-report", "--root", str(copied)]) == 0
    written = sorted(path.relative_to(copied).as_posix() for path in (copied / cp.CARRY26_OUT).iterdir())
    assert written == sorted(f"{cp.CARRY26_OUT}/{name}" for name in cp.CARRY26_FILES)
    landed = json.loads((copied / cp.CARRY26_OUT / cp.CARRY26_TRIGGER).read_text(encoding="utf-8"))
    assert landed["passed"] is True and landed["track1_best"] == "p26_carry_t15_econ10"
    with pytest.raises(FileExistsError, match="只写一次"):
        cli(["--carry-report", "--root", str(copied)])
    assert json.loads((copied / cp.CARRY26_OUT / cp.CARRY26_SEGMENTS_JSON).read_text(encoding="utf-8"))["runs"].keys() == set(cp.CARRY26_RUNS)


@pytest.mark.slow
def test_carry26_inputs_refuse_tampered_runs(carry26: tuple[Path, dict[str, Any], dict[str, Any]], tmp_path: Path) -> None:
    root, _, _ = carry26
    run = "p26_carry_t15_econ10"

    def scale_ledger(copied: Path) -> None:  # 基准档账本的权益从第二个小时起放大 1%：逐日净值不动，段累计净收益与任务书引用值对不上
        ledger = pl.read_csv(copied / "outputs" / cp.CARRY26_BASE / "hourly_ledger.csv")
        ledger = ledger.with_columns(pl.when(pl.int_range(pl.len()) > 0).then(pl.col("equity") * 1.01).otherwise(pl.col("equity")).alias("equity"))
        T22._replace_file(copied / "outputs" / cp.CARRY26_BASE / "hourly_ledger.csv", lambda tmp: ledger.write_csv(tmp))

    def wrong_nav(copied: Path) -> None:
        nav = pl.read_csv(copied / "outputs" / run / "daily_nav.csv").with_columns((pl.col("carry_0.0008") * 1.01).alias("carry_0.0008"))
        T22._replace_file(copied / "outputs" / run / "daily_nav.csv", lambda tmp: nav.write_csv(tmp))

    def edit(key: str, change: Any) -> Any:
        return lambda copied: T22._edit(copied / cp.CARRY_DIR / run / "summary.json", lambda d: d.update({key: change(d[key])}))

    for change, pattern in (
        (edit("stage", lambda block: "x"), "登记阶段运行"),
        (edit("window", lambda block: {**block, "oos_start": "2021-03-02T00:00:00+00:00"}), "完整 5 年窗"),
        (edit("data", lambda block: {**block, "end": "2026-06-30T23:00:00+00:00"}), "越过"),
        (edit("data", lambda block: {**block, "source": "outputs/p13a_dev_panels/panel"}), "纯开发窗导出面板"),
        (edit("account", lambda block: {**block, "max_balance_sheet_error": 1e-6}), "资产负债表恒等式"),
        (edit("metrics", lambda block: {**block, "total_return": 0.9}), "对不上"),
        (wrong_nav, "对不上"),
        (scale_ledger, "任务书引用值"),
        (lambda copied: (copied / "outputs" / run / "hourly_ledger_0.0015.csv").unlink(), "hourly_ledger_0.0015"),
    ):
        copied = T22._copy_tree(root, tmp_path)
        change(copied)
        with pytest.raises((ValueError, FileNotFoundError), match=pattern):
            cp.carry_inputs26(copied)


# ======================================================================================
# 三、落盘复现（只在全量档运行；Carry 与统计套利的封存核验在各自的读取函数里）
# ======================================================================================
def _landed(relative: str) -> Any:
    return pytest.mark.historical(pytest.mark.skipif(not (REPO_ROOT / relative).exists(), reason=f"本机没有入库的 {relative}（依赖不入库的本地明细）"))


@_landed(f"{cp.CARRY26_OUT}/{cp.CARRY26_SEGMENTS_MD}")
@pytest.mark.slow
def test_landed_carry26_outputs_are_reproduced_from_the_landed_runs() -> None:
    landed = (REPO_ROOT / cp.CARRY26_OUT / cp.CARRY26_SEGMENTS_MD).read_text(encoding="utf-8")
    data, trigger = cp.build_carry26(REPO_ROOT)
    assert (REPO_ROOT / cp.CARRY26_OUT / cp.CARRY26_SEGMENTS_JSON).read_text(encoding="utf-8") == json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n"
    assert (REPO_ROOT / cp.CARRY26_OUT / cp.CARRY26_TRIGGER).read_text(encoding="utf-8") == json.dumps(jsonable(trigger), ensure_ascii=False, indent=2) + "\n"
    assert "\n".join(cp.render_carry26_markdown(data, trigger)) + "\n" == landed
    assert_tables_well_formed(landed)


@_landed(f"{cp.STATARB_OUT}/{cp.STATARB_MD}")
@pytest.mark.slow
def test_landed_statarb_trigger_is_reproduced_from_the_landed_runs() -> None:
    trigger = cp.statarb_trigger(REPO_ROOT, MATRIX)
    assert (REPO_ROOT / cp.STATARB_OUT / cp.STATARB_TRIGGER).read_text(encoding="utf-8") == json.dumps(jsonable(trigger), ensure_ascii=False, indent=2) + "\n"
    landed = (REPO_ROOT / cp.STATARB_OUT / cp.STATARB_MD).read_text(encoding="utf-8")
    assert "\n".join(cp.render_statarb_markdown(trigger)) + "\n" == landed
    assert_tables_well_formed(landed)
