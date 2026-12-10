"""横向对比脚本的测试（``src/compare.py`` + ``scripts/compare_runs.py``，docs/PHASE1_V2_SPEC.md 第 3 节）。

用结构 ``pipeline.build_summary`` 一致的假汇总搭出 6 个实验，逐格核对主对比表、Gate 判定、v1 基线缺失项的补算与标注，
以及命令行入口；最后检查仓库里入库的 6 份运行汇总确实覆盖整个消融矩阵。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.compare import (
    EXPERIMENTS,
    GATE_LABELS,
    MAIN_HEADER,
    MARK,
    REPORT_FILES,
    STRESS_COSTS,
    build_report,
    comparison_markdown,
    config_line,
    supplement_from_outputs,
    write_report,
)
from src.config import REPO_ROOT, UTC

ALL_PASSED = {key: True for key, _ in GATE_LABELS}


def fake_summary(exp_index: int, *, v1_format: bool, acceptance: dict[str, bool] | None = None) -> tuple[dict, dict]:
    """第 ``exp_index`` 个实验的假汇总与其配置快照的 ``resolved`` 段。

    数字是 (实验, 相位) 的确定函数 ``x = 实验序号 + 相位序号 / 10``，便于逐格核对。``v1_format=True`` 模拟阶段一基线的
    汇总：没有净口径指标、压力测试表与逐折信息。
    """
    exp = EXPERIMENTS[exp_index]
    eight_hour = exp_index <= 2
    offsets = [0, 4] if eight_hour else [0, 12]
    freq = 8 if eight_hour else 24
    results = {}
    for j, offset in enumerate(offsets):
        x = exp_index + j / 10
        metrics = {
            "mean_rank_ic": round(0.10 + 0.01 * x, 6),
            "ic_t_stat": 20.0 + x,
            "ic_positive_rate": 0.6 + 0.01 * x,
            "quantile_ann_return": [-0.5 + 0.1 * x, -0.25, 0.0, 0.25, 0.5 + 0.1 * x],
            "quantile_monotonic": True,
            "price_only": {"ann_return": 0.8 + x, "sharpe": 1.5, "max_drawdown": -0.1},
            "after_funding": {"ann_return": 0.2 + x, "sharpe": 0.4 + 0.1 * x, "max_drawdown": -0.2},
            "ann_return": -0.1 + 0.05 * x,
            "sharpe": -0.3 + 0.1 * x,
            "max_drawdown": -0.5 + 0.05 * x,
            "sum_funding_ret": 1.6 + x,
            "sum_cost_ret": -1.3 - x,
            "daily_turnover": 1.5 + x,
            "avg_turnover": (1.5 + x) * freq / 24,
            "break_even_cost_one_way": 0.0002 + 0.00001 * x,
            "n_no_rebalance": 0 if j == 0 else 1,
        }
        entry: dict = {"metrics": metrics, "n_samples": 1, "elapsed_sec": 1.0}
        if not v1_format:
            metrics.update(
                {
                    "net_rank_ic": round(0.08 + 0.01 * x, 6),
                    "net_ic": {"ic_t_stat": 15.0 + x, "ic_positive_rate": 0.55 + 0.01 * x},
                    "net_quantile_ann_return": [-0.4 + 0.1 * x, -0.2, 0.0, 0.2, 0.4 + 0.1 * x],
                    "net_quantile_monotonic": True,
                }
            )
            entry["stress"] = [
                {"cost_one_way": cost, "sharpe": sharpe}
                for cost, sharpe in zip(STRESS_COSTS, (0.05 + 0.1 * x, -0.3 + 0.1 * x, -0.5, -0.7), strict=True)
            ]
            entry["fold_net_rank_ic"] = {"n_folds": 4, "mean": 0.07, "median": 0.07, "min": 0.01, "max": 0.12, "positive_rate": 1.0}
        results[f"offset_{offset}"] = entry
    summary: dict = {
        "run_id": exp.run_id,
        "run_name": exp.run_id,
        "created_at": "2026-12-10T09:00:00+00:00",
        "smoke": False,
        "data": {"source": "fake"},
        "oos_offsets_hours": offsets,
        "trend_daily_return_correlation": 0.5 + 0.01 * exp_index,
        "results": results,
        "acceptance": {**ALL_PASSED, **(acceptance or {})},
    }
    if not v1_format:
        summary["freq_hours"] = freq
        summary["target_mode"] = "net_funding"
        summary["acceptance"]["passed"] = all(summary["acceptance"].values())
    portfolio = {"weighting": "equal" if exp_index <= 1 else "inv_vol", "enter_k": 10, "exit_k": 15 if exp_index <= 1 else 20}
    if not v1_format:  # v1 的快照里没有这两个键
        portfolio.update(score_ema_alpha=0.5 if exp_index == 5 else 1.0, short_min_funding=-0.0005 if exp_index == 4 else None)
    resolved = {
        "freq_hours": freq,
        "label": {"hold_hours": freq, **({} if v1_format else {"target_mode": "net_funding"})},
        "splitter": {"embargo_hours": 24 if eight_hour else 48},
        "portfolio": portfolio,
    }
    return summary, resolved


def write_reports(root: Path, *, acceptance: dict[str, bool] | None = None) -> Path:
    """在 ``root/reports/<run_id>/`` 下写出 6 个实验的 summary.json 与 config_snapshot.yaml。"""
    for index in range(len(EXPERIMENTS)):
        summary, resolved = fake_summary(index, v1_format=index == 0, acceptance=acceptance)
        folder = root / "reports" / EXPERIMENTS[index].run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": resolved}), encoding="utf-8")
    return root / "reports"


def md_rows(markdown: str, title: str) -> list[list[str]]:
    """标题为 ``title`` 的二级小节里第一张表：``[表头, *数据行]``。"""
    lines = markdown.split("\n")
    start = lines.index(f"## {title}")
    rows = []
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[:1] + rows[2:]


def phase(report: dict, exp_index: int, j: int) -> dict:
    exp = report["experiments"][exp_index]
    return exp["phases"][f"offset_{exp['offsets'][j]}"]


# --------------------------------------------------------------------------------------
# Gate 判定
# --------------------------------------------------------------------------------------
class TestGates:
    @pytest.mark.parametrize(
        "acceptance, gate_2, gate_3",
        [
            ({}, True, True),
            ({"rank_ic_ge_0.025_all_offsets": False}, False, True),
            ({"quantile_monotonic_all_offsets": False}, False, True),
            ({"sharpe_ge_1.5_all_offsets": False}, True, False),
            ({"max_drawdown_within_20pct_all_offsets": False}, True, False),
            ({"positive_sharpe_all_offsets": False}, True, False),
            ({"trend_consistent": False}, True, False),
        ],
    )
    def test_gate_2_and_gate_3_follow_the_acceptance_flags(self, tmp_path, acceptance, gate_2, gate_3):
        report = build_report(write_reports(tmp_path, acceptance=acceptance), None, gate_1="passed")
        for exp in report["experiments"]:
            assert exp["gates"]["gate_1"] == "passed"
            assert exp["gates"]["gate_2"] is gate_2 and exp["gates"]["gate_3"] is gate_3

    def test_gate_2_basis_is_the_training_target(self, tmp_path):
        report = build_report(write_reports(tmp_path), None)
        assert [exp["gate_2_basis"] for exp in report["experiments"]] == ["fwd_ret"] + ["net_fwd_ret"] * 5

    def test_gate_1_is_only_what_the_caller_reports(self, tmp_path):
        reports = write_reports(tmp_path)
        unknown = comparison_markdown(build_report(reports, None))
        assert "Gate 1（防泄露与账务单元测试全绿）：未判定——生成报告时未提供 pytest 结果" in unknown
        told = comparison_markdown(build_report(reports, None, gate_1="failed", gate_1_note="1 failed"))
        assert "Gate 1（防泄露与账务单元测试全绿）：未通过（1 failed）" in told
        with pytest.raises(ValueError, match="gate_1"):
            build_report(reports, None, gate_1="maybe")


# --------------------------------------------------------------------------------------
# 主对比表
# --------------------------------------------------------------------------------------
class TestMainTable:
    def test_every_experiment_and_phase_is_one_row_with_all_required_fields(self, tmp_path):
        markdown = comparison_markdown(build_report(write_reports(tmp_path), None, gate_1="passed"))
        header, *body = md_rows(markdown, "主对比表（实验 × 相位）")
        assert header == MAIN_HEADER and len(body) == 12  # 6 个实验 × 2 个相位
        assert [row[0] for row in body] == [exp.label for exp in EXPERIMENTS for _ in range(2)]
        assert [row[1] for row in body] == [f"`{exp.run_id}`" for exp in EXPERIMENTS for _ in range(2)]
        assert [row[3] for row in body] == [str(o) for o in ([0, 4] * 3 + [0, 12] * 3)]
        # Exp E、相位 12（x = 5.1）与 Exp A、相位 0（x = 1.0）逐格核对
        exp_e, exp_a = body[11], body[2]
        assert exp_e[2] == "24H · net_funding · inv_vol · 10/20 · EMA α=0.5"
        assert (exp_e[4], exp_e[5], exp_e[6], exp_e[7]) == ("0.1310", "0.1510", "590.00%", "0.91")
        assert (exp_e[8], exp_e[9], exp_e[10], exp_e[11], exp_e[12]) == ("15.50%", "0.21", "-24.50%", "0.56", "0.025%")
        assert (exp_e[13], exp_e[14], exp_e[15], exp_e[16]) == ("670.00%", "-640.00%", "660.00%", "0.550")
        assert exp_e[17:] == ["通过", "通过", "通过"]
        assert exp_a[2] == "8H · net_funding · equal · 10/15"
        assert (exp_a[4], exp_a[5], exp_a[11]) == ("0.0900", "0.1100", "0.15")
        assert MARK not in "".join(cell for row in body[2:] for cell in row)  # v2 实验的数值都来自各自的汇总，没有补算

    def test_baseline_values_are_supplemented_from_local_outputs_and_marked(self, tmp_path):
        root = tmp_path / "with_outputs"
        reports = write_reports(root)
        folder = root / "outputs" / EXPERIMENTS[0].run_id / "offset_0"
        folder.mkdir(parents=True)
        write_oos(folder)
        (folder / "stress_test.csv").write_text("cost_one_way,sharpe\n0.0005,-0.44\n0.0008,-0.87\n", encoding="utf-8")
        report = build_report(reports, root / "outputs", gate_1="unknown")
        first = phase(report, 0, 0)
        assert first["supplemented_from_outputs"] == ["net_rank_ic", "net_quantile_ann_return", "net_quantile_monotonic", "stress"]
        assert first["low_cost_net_sharpe"] == pytest.approx(-0.44)
        assert first["net_rank_ic"] == pytest.approx(expected_net_ic(folder), rel=1e-12)
        assert phase(report, 0, 1)["supplemented_from_outputs"] == []  # 相位 4 没有本地明细
        _, *body = md_rows(comparison_markdown(report), "主对比表（实验 × 相位）")
        offset0, offset4 = body[0], body[1]
        assert offset0[4] == f"{first['net_rank_ic']:.4f}{MARK}" and offset0[11] == "-0.44" + MARK
        assert offset0[17:] == ["未判定", "通过", "通过"]
        assert offset4[4] == "-" and offset4[11] == "-" and MARK not in "".join(offset4)

    def test_baseline_without_local_outputs_shows_dashes(self, tmp_path):
        report = build_report(write_reports(tmp_path), tmp_path / "outputs")  # 明细目录不存在
        for j in range(2):
            assert phase(report, 0, j)["supplemented_from_outputs"] == []
            assert phase(report, 0, j)["net_rank_ic"] is None and phase(report, 0, j)["low_cost_net_sharpe"] is None
        markdown = comparison_markdown(report)
        _, *body = md_rows(markdown, "主对比表（实验 × 相位）")
        assert MARK not in "".join(cell for row in body for cell in row)  # 没有任何数值是补算来的（说明文字里的 † 不算）
        # v2 实验自己的汇总里就有这些项，不需要本地明细（Exp C、相位 0：x = 3.0）
        assert phase(report, 3, 0)["net_rank_ic"] == pytest.approx(0.11)
        assert phase(report, 3, 0)["low_cost_net_sharpe"] == pytest.approx(0.35)

    def test_supplementary_tables(self, tmp_path):
        report = build_report(write_reports(tmp_path), None, gate_1="passed")
        markdown = comparison_markdown(report)
        assert markdown.count("\n## ") == 5
        _, *gates = md_rows(markdown, "验收判定明细")
        assert len(gates) == 6 and gates[0][2] == "fwd_ret" and gates[1][2] == "net_fwd_ret"
        assert gates[0][3:] == ["通过"] * 8
        lines = markdown.split("\n")
        price_start = lines.index("标的收益口径 `fwd_ret`：")
        net_start = lines.index("资金费率后净收益口径 `net_fwd_ret`：")
        price_rows = [line for line in lines[price_start:net_start] if line.startswith("|")]
        net_end = next(i for i in range(net_start + 1, len(lines)) if lines[i].startswith("## "))
        net_rows = [line for line in lines[net_start:net_end] if line.startswith("|")]
        assert len(price_rows) == 14 and len(net_rows) == 14  # 表头 + 分隔线 + 12 行        assert price_rows[2].startswith("| 基线对照 | 0 | -50.0% | -25.0% | 0.0% | 25.0% | 50.0% | 是 |")
        assert net_rows[2] == "| 基线对照 | 0 | - | - | - | - | - | - |"  # 基线汇总里没有净口径分层，也没有本地明细
        assert net_rows[4].startswith("| Exp A | 0 | -30.0% | -20.0% |")
        _, *stress = md_rows(markdown, "成本压力测试（扣真实资金费率后的净夏普）与未调仓截面数")
        assert stress[1] == ["基线对照", "4", "-", "-", "-", "-", "1"]
        assert stress[2] == ["Exp A", "0", "0.15", "-0.20", "-0.50", "-0.70", "0"]
        _, *ic = md_rows(markdown, "RankIC 细节与逐折汇总（每个测试月一折，净收益口径）")
        assert ic[0][2:] == ["-", "-", "20.00", "60.0%", "-", "-", "-", "-"]
        assert ic[2][2:] == ["16.00", "56.0%", "21.00", "61.0%", "4", "0.0700", "0.0700", "100.0%"]

    def test_config_line(self):
        assert config_line({"freq_hours": 8, "target_mode": "price", "weighting": "equal", "enter_k": 10, "exit_k": 15}) == "8H · price · equal · 10/15"
        assert config_line({"freq_hours": 24, "target_mode": "net_funding", "weighting": "inv_vol", "enter_k": 10, "exit_k": 20,
                            "score_ema_alpha": 1.0, "short_min_funding": -0.0005}) == "24H · net_funding · inv_vol · 10/20 · 空头保护 -0.05%"
        assert config_line({}) == "price"


# --------------------------------------------------------------------------------------
# 补算口径与落盘
# --------------------------------------------------------------------------------------
def write_oos(folder: Path) -> None:
    """一小份样本外预测：3 个截面 × 12 个合约，分数与净收益同向但带噪声，资金费率各不相同。"""
    rng = np.random.default_rng(11)
    rows = []
    for i, hour in enumerate((0, 8, 16)):
        for j in range(12):
            funding = -0.001 + 0.0002 * j
            rows.append(
                (
                    dt.datetime(2024, 1, 1, hour, tzinfo=UTC) + dt.timedelta(days=7 * i),
                    f"S{j:02d}/USDT:USDT",
                    float(j) / 12 + rng.normal(0.0, 0.1),
                    float(j) / 100 + rng.normal(0.0, 0.01),
                    funding,
                )
            )
    frame = pl.DataFrame(
        rows,
        orient="row",
        schema={
            "timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64,
            "fwd_ret": pl.Float64, "funding_hold": pl.Float64,
        },
    )
    frame.write_parquet(folder / "oos_predictions.parquet")


def expected_net_ic(folder: Path) -> float:
    """独立的参考计算：逐截面 Spearman（价格收益 − 资金费率）的均值。"""
    oos = pl.read_parquet(folder / "oos_predictions.parquet")
    net = oos.with_columns((pl.col("fwd_ret") - pl.col("funding_hold")).alias("net"))
    return float(net.group_by("timestamp").agg(pl.corr("score", "net", method="spearman").alias("ic"))["ic"].mean())


class TestSupplementAndFiles:
    def test_supplement_reproduces_the_pipeline_numbers_from_the_written_predictions(self, tmp_path):
        folder = tmp_path / "offset_0"
        folder.mkdir()
        write_oos(folder)
        (folder / "stress_test.csv").write_text("cost_one_way,sharpe\n0.0005,0.05\n", encoding="utf-8")
        extra = supplement_from_outputs(folder, 8)
        assert extra["net_rank_ic"] == pytest.approx(expected_net_ic(folder), rel=1e-12)
        assert len(extra["net_quantile_ann_return"]) == 5 and isinstance(extra["net_quantile_monotonic"], bool)
        assert extra["stress"] == [{"cost_one_way": 0.0005, "sharpe": 0.05}]
        # 净收益口径的年化按 8H 的每年 1095 期折算；换成 24H 则是 365 期
        assert supplement_from_outputs(folder, 24)["net_quantile_ann_return"] == pytest.approx(
            [v * 365.0 / 1095.0 for v in extra["net_quantile_ann_return"]], rel=1e-12
        )

    def test_supplement_tolerates_missing_files(self, tmp_path):
        empty = tmp_path / "nothing"
        empty.mkdir()
        assert supplement_from_outputs(empty, 8) == {}
        write_oos(empty)  # 只有预测、没有压力测试表
        assert set(supplement_from_outputs(empty, 8)) == {"net_rank_ic", "net_quantile_ann_return", "net_quantile_monotonic"}

    def test_written_json_and_markdown_come_from_the_same_report(self, tmp_path):
        reports = write_reports(tmp_path)
        report = build_report(reports, None, gate_1="passed", gate_1_note="232 passed")
        out_dir = tmp_path / "ablation"
        assert write_report(report, out_dir) == out_dir
        assert {p.name for p in out_dir.iterdir()} == set(REPORT_FILES)
        written = json.loads((out_dir / REPORT_FILES[1]).read_text(encoding="utf-8"))
        assert written["gate_1"] == {"status": "passed", "note": "232 passed"}
        assert [exp["run_id"] for exp in written["experiments"]] == [exp.run_id for exp in EXPERIMENTS]
        assert written["experiments"][5]["phases"]["offset_12"]["net_rank_ic"] == pytest.approx(0.131)
        assert (out_dir / REPORT_FILES[0]).read_text(encoding="utf-8") == comparison_markdown(report)
        assert "2026" in written["created_at"]  # 时间戳可序列化

    def test_missing_summary_is_reported_with_its_path(self, tmp_path):
        reports = write_reports(tmp_path)
        (reports / EXPERIMENTS[3].run_id / "summary.json").unlink()
        with pytest.raises(FileNotFoundError, match=EXPERIMENTS[3].run_id):
            build_report(reports, None)

    def test_frequency_must_be_available(self, tmp_path):
        reports = write_reports(tmp_path)
        (reports / EXPERIMENTS[0].run_id / "config_snapshot.yaml").unlink()  # v1 汇总本身也没有 freq_hours
        with pytest.raises(ValueError, match="调仓周期"):
            build_report(reports, None)


def test_cli_writes_the_report(tmp_path):
    reports = write_reports(tmp_path)
    out_dir = tmp_path / "comparison"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "compare_runs.py"),
            "--reports-dir", str(reports), "--no-outputs", "--out-dir", str(out_dir),
            "--gate1", "passed", "--gate1-note", "uv run pytest -q → 232 passed",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {p.name for p in out_dir.iterdir()} == set(REPORT_FILES)
    assert "Gate 1（防泄露与账务单元测试全绿）：通过（uv run pytest -q → 232 passed）" in (out_dir / "comparison.md").read_text(
        encoding="utf-8"
    )
    refused = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "compare_runs.py"), "--reports-dir", str(reports), "--gate1", "maybe"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert refused.returncode != 0 and "invalid choice" in refused.stderr


def test_committed_reports_cover_the_whole_matrix():
    """入库的 6 份运行汇总必须覆盖规格书里的全部实验，且配置与矩阵一致；入库的对比报告与这些汇总数字相符。"""
    report = build_report(REPO_ROOT / "reports", None, gate_1="unknown")
    experiments = report["experiments"]
    assert [exp["run_id"] for exp in experiments] == [exp.run_id for exp in EXPERIMENTS]
    assert [exp["offsets"] for exp in experiments] == [[0, 4]] * 3 + [[0, 12]] * 3
    assert [exp["config_line"] for exp in experiments] == [
        "8H · price · equal · 10/15",
        "8H · net_funding · equal · 10/15",
        "8H · net_funding · inv_vol · 10/20",
        "24H · net_funding · inv_vol · 10/20",
        "24H · net_funding · inv_vol · 10/20 · 空头保护 -0.05%",
        "24H · net_funding · inv_vol · 10/20 · EMA α=0.5",
    ]
    comparison = json.loads((REPO_ROOT / "reports" / "phase1_v2_ablation" / "comparison.json").read_text(encoding="utf-8"))
    assert [exp["run_id"] for exp in comparison["experiments"]] == [exp.run_id for exp in EXPERIMENTS]
    for fresh, saved in zip(experiments, comparison["experiments"], strict=True):
        for key, values in fresh["phases"].items():
            for field in ("price_rank_ic", "net_sharpe", "net_ann_return", "max_drawdown", "daily_turnover", "sum_funding_ret"):
                assert values[field] == pytest.approx(saved["phases"][key][field], rel=1e-12), (fresh["run_id"], key, field)
