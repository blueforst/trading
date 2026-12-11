"""横向对比脚本的测试（``src/compare.py`` + ``scripts/compare_runs.py``，docs/PHASE1_V2_SPEC.md 第 3 节、PHASE3_STF_SPEC.md 第 5 节、
PHASE3_V2_SPEC.md 第 3 节）。

用结构 ``pipeline.build_summary`` 一致的假汇总搭出对比矩阵里的实验，逐格核对主对比表、Gate 判定、v1 基线缺失项的补算与标注，
以及命令行入口；阶段三的对比矩阵另核对市场暴露、分年度净值与逐折训练概况三张表；阶段三 v2 的矩阵另核对五分位均值 / 中位数、
空头端 G1、多空分腿、最佳轮分布与空头毒区诊断表。最后检查仓库里入库的运行汇总确实覆盖整个矩阵，且入库的对比报告与这些汇总
数字相符。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.compare import (
    DIAGNOSTIC_HEADER,
    DIAGNOSTIC_SKIP,
    DIAGNOSTIC_SOURCE,
    EXPERIMENTS,
    EXPOSURE_KEYS,
    EPOCH_HEADER,
    FOLD_HEADER,
    G1_HEADER,
    GATE_LABELS,
    LEG_HEADER,
    MAIN_HEADER,
    MARK,
    MATRICES,
    N_GROUPS,
    PHASE3_EXPERIMENTS,
    PHASE3_V2_EXPERIMENTS,
    QUANTILE_MEAN_MEDIAN_HEADER,
    REPORT_FILES,
    STRESS_COSTS,
    V2_SUPPLEMENTED_KEYS,
    build_report,
    comparison_markdown,
    config_line,
    epoch_distribution,
    stage3_markdown,
    supplement_from_outputs,
    write_report,
)
from src.config import REPO_ROOT, UTC
from src.data.synthetic import BTC_SYMBOL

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
        assert len(price_rows) == 14 and len(net_rows) == 14  # 表头 + 分隔线 + 12 行
        assert price_rows[2].startswith("| 基线对照 | 0 | -50.0% | -25.0% | 0.0% | 25.0% | 50.0% | 是 |")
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


# --------------------------------------------------------------------------------------
# 阶段三对比矩阵（docs/PHASE3_STF_SPEC.md 第 5 节）
# --------------------------------------------------------------------------------------
D0 = dt.datetime(2024, 1, 2, tzinfo=UTC)  # 迷你账本首行（建仓截面）所在的 UTC 零点
H1 = dt.timedelta(hours=1)
YEARS = (2023, 2024, 2025, 2026)
NET_NAV = {2023: 0.95, 2024: 1.2, 2025: 0.9, 2026: 1.1}  # 各年净净值倍数（随实验序号上浮 1%）
BETA = 0.5  # 迷你账本：组合每天的净值变动 = BETA × 当日 BTC 窗口收益
OOS_WINDOW = {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-29T00:00:00+00:00"}
RUN_LABELS = [exp.label for exp in PHASE3_EXPERIMENTS]
RUN_IDS = [f"`{exp.run_id}`" for exp in PHASE3_EXPERIMENTS]
PHASES = [["0", "4"], ["0", "12"], ["0", "12"], ["0", "12"]]


def fake_stage3_summary(index: int) -> tuple[dict, dict]:
    """阶段三对比矩阵里第 ``index`` 个实验的假汇总（``index`` 同 :data:`PHASE3_EXPERIMENTS`）。

    基线沿用 v1 格式；其余三个与 Exp E 同构（24H、inv_vol、EMA α=0.5），净夏普随 ``index`` 递增以便区分。Exp E 的汇总与
    基线一样生成于报告新增 ``realized_btc_beta`` 之前，所以这两份里没有 beta；两次阶段三运行的汇总另带 beta、分年度净值、
    逐折信息与 ``phase3`` 一节，配置快照里的切分键是 ``split``。
    """
    exp = PHASE3_EXPERIMENTS[index]
    summary, resolved = fake_summary(0 if index == 0 else 5, v1_format=index == 0)
    summary["run_id"] = summary["run_name"] = exp.run_id
    for j, offset in enumerate(summary["oos_offsets_hours"]):
        entry = summary["results"][f"offset_{offset}"]
        entry["metrics"].update(sharpe=round(entry["metrics"]["sharpe"] + 0.25 * index, 6), **OOS_WINDOW)
        if index >= 2:
            entry["metrics"].update(
                realized_btc_beta=round(0.1 * (index + 1) + 0.01 * j, 6),
                btc_daily_return_correlation=round(0.2 + 0.01 * j, 6),
                n_btc_days=900 + j,
            )
            entry["yearly"] = [
                {
                    "year": year,
                    "n_periods": 90,
                    "price_only_nav": NET_NAV[year] + 0.1,
                    "after_funding_nav": NET_NAV[year] + 0.05,
                    "net_nav": round(NET_NAV[year] + 0.01 * index, 6),
                    "sum_price_pnl": 0.1,
                    "sum_funding_paid": 0.05,
                    "sum_cost": -0.05,
                }
                for year in YEARS
            ]
            # 键与真实运行的汇总相同：训练窗口的起止与耗时不在其中（pipeline.FOLD_HIDDEN_COLS），见下方对真实汇总的契约测试
            entry["folds"] = [
                {
                    "fold": fold,
                    "test_start": f"20{23 + fold}-12-01T00:00:00+00:00",
                    "test_end": f"20{24 + fold}-03-01T00:00:00+00:00",  # 不含：与真实汇总相同，写成末个测试月之后那个月的 1 日
                    "n_train_sections": 3_874 + 1_000 * fold,
                    "n_valid_sections": 434 + 100 * fold,
                    "best_epoch": 1 + fold,
                    "epochs_run": 4,
                    "valid_rank_ic": round(0.05 * (fold + 1), 6),
                    "pretrain_epochs": 3 if index == 3 else 0,
                    "test_net_rank_ic": round(0.03 * (fold + 1) + 0.01 * j, 6),
                }
                for fold in range(2)
            ]
    if index >= 2:
        resolved.pop("splitter")
        resolved.update(split={"embargo_hours": 72}, panel_dir="data/panel")
        summary["phase3"] = {
            "model": {"n_parameters": 739_477},
            "train": {"max_epochs": 8, "patience": 3},
            "pretrain": {"enabled": index == 3, "epochs": 3, "stride_hours": 4, "mask_ratio": 0.35},
            "n_folds": 2,
            "elapsed_sec": 3600.0 * index,
            "peak_vram_mib": 890.0 + index,
            "device": "cuda:0",
            "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU" if index == 2 else "",  # Run2 留空：应回落到 device
        }
    return summary, resolved


def write_stage3_reports(root: Path, *, tune: Callable[[int, dict, dict], None] | None = None) -> Path:
    """在 ``root/reports/<run_id>/`` 下写出阶段三对比矩阵的 4 份 summary.json 与 config_snapshot.yaml。

    ``tune(index, summary, resolved)`` 在落盘前改写第 ``index`` 个实验的汇总与配置。
    """
    for index, exp in enumerate(PHASE3_EXPERIMENTS):
        summary, resolved = fake_stage3_summary(index)
        if tune is not None:
            tune(index, summary, resolved)
        folder = root / "reports" / exp.run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": resolved}), encoding="utf-8")
    return root / "reports"


def md_tables(markdown: str, title: str) -> list[list[list[str]]]:
    """标题为 ``title`` 的二级小节里的全部表格，每张是 ``[表头, *数据行]``。"""
    lines = markdown.split("\n")
    start = lines.index(f"## {title}")
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(set(cell) <= {"-", ":"} for cell in cells):  # 跳过表头下的分隔行
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def saw_tooth_opens() -> dict[dt.datetime, float]:
    """BTC 永续自 D0 前两天起 8 天的逐小时开盘价：每小时 −2% ~ +2%、五小时一循环的锯齿路径。"""
    hours, first = 24 * 8, D0 - dt.timedelta(days=2)
    closes = np.exp(np.cumsum([0.01 * ((h % 5) - 2) for h in range(hours)]))
    return {first + h * H1: float(100.0 * closes[h]) for h in range(hours)}


def write_btc_panel(panel_dir: Path, opens: dict[dt.datetime, float], *, symbol: str = BTC_SYMBOL) -> None:
    """把 ``{时刻: 开盘价}`` 写成按月分区的迷你面板（只有 symbol / timestamp / open 三列）。"""
    frame = pl.DataFrame(
        {"timestamp": list(opens), "symbol": [symbol] * len(opens), "open": list(opens.values())},
        schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "open": pl.Float64},
    ).with_columns(_month=pl.col("timestamp").dt.strftime("%Y-%m"))
    for (month,), part in frame.partition_by("_month", maintain_order=True, as_dict=True).items():
        year, number = month.split("-")
        folder = panel_dir / f"year={year}" / f"month={int(number)}"
        folder.mkdir(parents=True)
        part.drop("_month").write_parquet(folder / "data.parquet")


def write_ledger(folder: Path, opens: dict[dt.datetime, float], freq: int) -> None:
    """四天的迷你账本（每天 UTC 零点一行）：首日建仓，之后每天的净值变动 = BETA × 当日 BTC 窗口收益。

    窗口与 :func:`src.pipeline.btc_exposure` 的时钟规则相同：``D_k − freq + 1h`` 的开盘价建仓、``D_k + 1h`` 的开盘价平仓。
    """
    nav, rows = 1.0, []
    for k in range(4):
        day = D0 + dt.timedelta(days=k)
        if k:
            nav *= 1.0 + BETA * (opens[day + H1] / opens[day - dt.timedelta(hours=freq) + H1] - 1.0)
        rows.append((day, nav, 0.5))
    pl.DataFrame(
        rows, schema={"timestamp": pl.Datetime("ms", "UTC"), "nav": pl.Float64, "gross_exposure": pl.Float64}, orient="row"
    ).write_csv(folder / "ledger.csv")


def expected_exposure(folder: Path, opens: dict[dt.datetime, float], freq: int) -> dict:
    """独立的参考计算：读回写出的账本，纯 Python 求每日的组合收益与 BTC 窗口收益，再用 ``numpy.polyfit`` / ``corrcoef``。"""
    ledger = pl.read_csv(folder / "ledger.csv", try_parse_dates=True)
    x, y = [], []
    for previous, row in zip(ledger.slice(0, ledger.height - 1).iter_rows(named=True), ledger.slice(1).iter_rows(named=True), strict=True):
        if previous["gross_exposure"] > 0:  # 本行入账的是上一行调仓后的持仓损益
            t_in, t_out = row["timestamp"] - dt.timedelta(hours=freq) + H1, row["timestamp"] + H1
            x.append(opens[t_out] / opens[t_in] - 1.0)
            y.append(row["nav"] / previous["nav"] - 1.0)
    return {
        "realized_btc_beta": pytest.approx(float(np.polyfit(x, y, 1)[0]), rel=1e-9),
        "btc_daily_return_correlation": pytest.approx(float(np.corrcoef(x, y)[0, 1]), rel=1e-9),
        "n_btc_days": len(x),
    }


def fit_oos_window_to_ledger(index: int, summary: dict, resolved: dict) -> None:
    """把样本外起止改到与迷你账本一致：首 / 末个信号时刻 = 首 / 末行入账时刻 − 调仓周期。"""
    freq = int(resolved["freq_hours"])
    start, end = D0 - dt.timedelta(hours=freq), D0 + dt.timedelta(days=3) - dt.timedelta(hours=freq)
    for entry in summary["results"].values():
        entry["metrics"].update(oos_start=start.isoformat(), oos_end=end.isoformat())


EXP_E_LINE = "24H · net_funding · inv_vol · 10/20 · EMA α=0.5"
SECTIONS = [
    "主对比表（实验 × 相位）",
    "市场暴露：样本外组合日收益对 BTC 日收益（基准成本档）",
    "分年度净值倍数（标的 / 扣资金费率后 / 再扣单边 0.08% 成本）",
    "验收判定明细",
    "五组分层年化收益（按样本外分数升序分组，第 5 组分数最高；资金费率后净收益口径，未扣成本）",
    "成本压力测试（扣真实资金费率后的净夏普）与未调仓截面数",
    "RankIC 细节与逐折汇总（阶段一每月一折、阶段三每季度一折；净收益口径）",
    "阶段三训练概况（每折可选 Stage 1 → Stage 2，按验证集 24H 净 RankIC 早停）",
]
# 8 行 = 4 个实验 × 各 2 个相位：(实验, run_id, 相位)
ROW_KEYS = [(label, run_id, offset) for label, run_id, offsets in zip(RUN_LABELS, RUN_IDS, PHASES, strict=True) for offset in offsets]


class TestPhase3Matrix:
    def test_four_experiments_and_the_phase1_report_gains_no_keys(self, tmp_path):
        assert set(MATRICES) == {"phase1_v2", "phase3", "phase3_v2"} and MATRICES["phase3"].stage3 and not MATRICES["phase1_v2"].stage3
        assert not MATRICES["phase3"].v2 and not MATRICES["phase1_v2"].v2  # v2 的附加表只在阶段三 v2 的矩阵里
        reports = write_stage3_reports(tmp_path / "p3")
        report = build_report(reports, None, matrix="phase3")
        assert (report["matrix"], report["title"]) == ("phase3", MATRICES["phase3"].title)
        assert [exp["run_id"] for exp in report["experiments"]] == [exp.run_id for exp in PHASE3_EXPERIMENTS]
        assert [exp["offsets"] for exp in report["experiments"]] == [[0, 4], [0, 12], [0, 12], [0, 12]]
        assert [exp["config_line"] for exp in report["experiments"]] == ["8H · price · equal · 10/15"] + [EXP_E_LINE] * 3
        assert [exp["gate_2_basis"] for exp in report["experiments"]] == ["fwd_ret"] + ["net_fwd_ret"] * 3
        assert [exp["config"]["embargo_hours"] for exp in report["experiments"]] == [24, 48, 72, 72]  # 阶段三读的是 split
        assert ["training" in exp for exp in report["experiments"]] == [False, False, True, True]
        # 阶段一的对比报告保持原样：不多出矩阵名、训练概况与市场暴露
        reports_v1 = write_reports(tmp_path / "v1")
        phase1 = build_report(reports_v1, None)
        assert "matrix" not in phase1 and "title" not in phase1
        assert "training" not in phase1["experiments"][0]
        assert not {"realized_btc_beta", "yearly", "oos_start"} & set(phase1["experiments"][0]["phases"]["offset_0"])
        with pytest.raises(ValueError, match="matrix"):
            build_report(reports, None, matrix="phase2")
        with pytest.raises(FileNotFoundError, match="p3_stf_s2_only"):  # 阶段三的实验没跑：如实报错，不用别的运行顶替
            build_report(reports_v1, None, matrix="phase3")

    def test_eight_sections_and_the_three_new_tables(self, tmp_path):
        report = build_report(write_stage3_reports(tmp_path), None, gate_1="passed", matrix="phase3")
        markdown = comparison_markdown(report)
        assert markdown == stage3_markdown(report)  # 阶段三的矩阵走自己的排版
        assert markdown.startswith(f"# {MATRICES['phase3'].title}\n")
        assert [line[3:] for line in markdown.split("\n") if line.startswith("## ")] == SECTIONS
        header, *body = md_rows(markdown, SECTIONS[0])
        assert header == MAIN_HEADER
        assert [(row[0], row[1], row[3]) for row in body] == ROW_KEYS
        run2 = body[7]  # P3-Run2、相位 12
        assert (run2[2], run2[4], run2[5], run2[9], run2[17:]) == (EXP_E_LINE, "0.1310", "0.1510", "0.96", ["通过"] * 3)
        assert MARK not in "".join(cell for row in body for cell in row)  # 没有本地明细：没有任何补算

        (exposure,) = md_tables(markdown, SECTIONS[1])
        assert exposure[0] == ["实验", "run_id", "相位", "realized BTC beta", "与 BTC 日收益相关系数", "参与回归的交易日数"]
        assert [(row[0], row[1], row[2]) for row in exposure[1:]] == ROW_KEYS
        # 基线与 Exp E 的汇总生成于新增这项之前：没有本地明细时显示 -
        assert [row[3:] for row in exposure[1:]] == [["-"] * 3] * 4 + [
            ["0.300", "0.200", "900"], ["0.310", "0.210", "901"], ["0.400", "0.200", "900"], ["0.410", "0.210", "901"],
        ]

        (yearly,) = md_tables(markdown, SECTIONS[2])
        names = ("标的", "扣资金费率后", "净")
        assert yearly[0] == ["实验", "run_id", "相位", *[f"{label} {name}" for label in ("2023-12", "2024", "2025", "2026-01~11") for name in names], "全期净净值"]
        assert [row[:3] for row in yearly[1:]] == [row[:3] for row in exposure[1:]]
        assert yearly[1][3:] == ["-"] * 13  # 基线的汇总里没有分年度净值
        run1 = yearly[5]  # P3-Run1、相位 12
        assert run1[3:6] == ["1.050", "1.000", "0.970"] and run1[6:9] == ["1.300", "1.250", "1.220"]
        assert run1[9:12] == ["1.000", "0.950", "0.920"] and run1[12:15] == ["1.200", "1.150", "1.120"]
        assert run1[15] == f"{0.97 * 1.22 * 0.92 * 1.12:.3f}"  # 全期 = 各年净净值倍数连乘

        resources, folds = md_tables(markdown, SECTIONS[7])
        assert resources[0] == ["实验", "run_id", "参数量", "设备", "折数", "轮数上限 / 耐心", "总用时（分钟）", "显存峰值 (MiB)", "Stage 1 预训练"]
        assert resources[1] == ["P3-Run1", RUN_IDS[2], "739,477", "NVIDIA GeForce RTX 3060 Laptop GPU", "2", "8 / 3", "120.0", "892", "未启用（纯 Stage 2）"]
        assert resources[2] == ["P3-Run2", RUN_IDS[3], "739,477", "cuda:0", "2", "8 / 3", "180.0", "893", "每折 3 轮（步长 4h，遮挡 35% 的 Patch）"]
        assert folds[0] == ["实验", "相位", "折", "测试窗", "训练截面", "验证截面", "Stage 1 轮数", "最优轮 / 轮数", "验证 RankIC", "样本外净 RankIC"]
        assert [(row[0], row[1], row[2]) for row in folds[1:]] == [
            (label, offset, str(fold)) for label in RUN_LABELS[2:] for offset in PHASES[2] for fold in range(2)
        ]
        assert folds[1][3:] == ["2023-12 ~ 2024-02", "3,874", "434", "-", "1 / 4", "0.0500", "0.0300"]  # 测试窗不含 test_end 所在月
        assert folds[2][3:6] == ["2024-12 ~ 2025-02", "4,874", "534"] and folds[5][6:] == ["3", "1 / 4", "0.0500", "0.0300"]  # P3-Run2
        assert folds[3][6:] == ["-", "1 / 4", "0.0500", "0.0400"] and folds[8][6:] == ["3", "2 / 4", "0.1000", "0.0700"]

    def test_old_runs_get_their_beta_from_the_local_ledger_and_panel(self, tmp_path):
        root = tmp_path / "with_outputs"
        reports = write_stage3_reports(root, tune=fit_oos_window_to_ledger)
        opens = saw_tooth_opens()
        write_btc_panel(root / "panel", opens)
        for index, freq in ((0, 8), (1, 24)):
            folder = root / "outputs" / PHASE3_EXPERIMENTS[index].run_id / "offset_0"
            folder.mkdir(parents=True)
            write_ledger(folder, opens, freq)
        report = build_report(reports, root / "outputs", matrix="phase3", panel_dir=root / "panel")
        for index in (0, 1):
            folder = root / "outputs" / PHASE3_EXPERIMENTS[index].run_id / "offset_0"
            got = phase(report, index, 0)
            assert {key: got[key] for key in EXPOSURE_KEYS} == expected_exposure(folder, opens, 8 if index == 0 else 24)
            assert got["realized_btc_beta"] == pytest.approx(BETA, abs=1e-9)  # 账本就是按这个 beta 造的
            assert got["btc_daily_return_correlation"] == pytest.approx(1.0, rel=1e-9) and got["n_btc_days"] == 3
            assert got["supplemented_from_outputs"] == ["realized_btc_beta"]  # 与 beta 一起补的三项只记一笔
            assert phase(report, index, 1)["realized_btc_beta"] is None  # 另一个相位没有本地账本
        (exposure,) = md_tables(comparison_markdown(report), SECTIONS[1])
        assert [row[3:] for row in exposure[1:5]] == [["0.500†", "1.000†", "3"], ["-", "-", "-"]] * 2
        assert [row[3] for row in exposure[5:]] == ["0.300", "0.310", "0.400", "0.410"]  # 阶段三的汇总里本来就有，不标 †

    @pytest.mark.parametrize("missing", ["panel", "btc_rows", "nav_column", "outputs"])
    def test_beta_stays_empty_when_the_ledger_or_the_btc_prices_are_unavailable(self, tmp_path, missing):
        root = tmp_path / missing
        reports = write_stage3_reports(root, tune=fit_oos_window_to_ledger)
        folder = root / "outputs" / PHASE3_EXPERIMENTS[1].run_id / "offset_0"
        folder.mkdir(parents=True)
        write_ledger(folder, saw_tooth_opens(), 24)
        panel_dir = root / "panel"
        if missing != "panel":  # "btc_rows"：面板里只有别的合约
            write_btc_panel(panel_dir, saw_tooth_opens(), symbol="ETH/USDT:USDT" if missing == "btc_rows" else BTC_SYMBOL)
        if missing == "nav_column":
            pl.read_csv(folder / "ledger.csv").drop("nav").write_csv(folder / "ledger.csv")
        outputs = None if missing == "outputs" else root / "outputs"
        report = build_report(reports, outputs, matrix="phase3", panel_dir=panel_dir)
        for index in (0, 1):
            for j in range(2):
                assert phase(report, index, j)["realized_btc_beta"] is None
                assert "realized_btc_beta" not in phase(report, index, j)["supplemented_from_outputs"]


def test_cli_writes_the_phase3_report(tmp_path):
    reports = write_stage3_reports(tmp_path)
    out_dir = tmp_path / "ablation"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "compare_runs.py"),
            "--matrix", "phase3", "--reports-dir", str(reports), "--no-outputs", "--out-dir", str(out_dir),
            "--gate1", "failed", "--gate1-note", "1 failed",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {p.name for p in out_dir.iterdir()} == set(REPORT_FILES)
    markdown = (out_dir / "comparison.md").read_text(encoding="utf-8")
    assert markdown.startswith(f"# {MATRICES['phase3'].title}\n")
    assert "Gate 1（防泄露与账务单元测试全绿）：未通过（1 failed）" in markdown
    assert MARK not in "\n".join(line for line in markdown.split("\n") if line.startswith("|"))  # --no-outputs：没有补算
    written = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    assert written["matrix"] == "phase3"
    assert [exp["run_id"] for exp in written["experiments"]] == [exp.run_id for exp in PHASE3_EXPERIMENTS]
    assert "training" not in written["experiments"][1] and written["experiments"][3]["training"]["n_parameters"] == 739477


def test_committed_phase3_report_matches_the_committed_summaries():
    """入库的阶段三对比报告覆盖规格里的 4 个实验，且与入库的运行汇总数字相符（两次阶段三运行的 beta 与分年度净值也在其中）。"""
    report = build_report(REPO_ROOT / "reports", None, matrix="phase3")  # 不读本地明细：带 † 的数值不在这里复算
    experiments = report["experiments"]
    assert [exp["run_id"] for exp in experiments] == [exp.run_id for exp in PHASE3_EXPERIMENTS]
    assert [exp["offsets"] for exp in experiments] == [[0, 4], [0, 12], [0, 12], [0, 12]]
    assert [exp["config_line"] for exp in experiments] == ["8H · price · equal · 10/15"] + [EXP_E_LINE] * 3
    comparison = json.loads((REPO_ROOT / MATRICES["phase3"].out_dir / "comparison.json").read_text(encoding="utf-8"))
    for fresh, saved in zip(experiments, comparison["experiments"], strict=True):
        assert fresh.get("training") == saved.get("training")
        for key, values in fresh["phases"].items():
            stored = saved["phases"][key]
            fields = ("price_rank_ic", "net_sharpe", "net_ann_return", "max_drawdown", "daily_turnover", "sum_funding_ret", "yearly")
            for field in fields:
                assert values[field] == stored[field], (fresh["run_id"], key, field)
            for field in EXPOSURE_KEYS:  # 基线与 Exp E 的 beta 只存在于入库报告里（来自本地明细补算）
                assert values[field] is None or values[field] == stored[field], (fresh["run_id"], key, field)
            if fresh["run_id"].startswith("p3_"):
                assert values["realized_btc_beta"] is not None and values["n_btc_days"] > 500


def test_fake_stage3_summaries_only_use_keys_that_real_runs_write():
    """假汇总各层的键都必须是真实运行汇总里确有的键。

    否则按假汇总写出的排版代码会在真实数据上缺键：逐折表最初按假汇总里的 ``train_start`` 排版，而汇总的折表里没有这一列。
    """
    folder = REPO_ROOT / "reports" / "p3_stf_pretrain_s1s2"
    real = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    fake, fake_resolved = fake_stage3_summary(3)
    entry, fake_entry = real["results"]["offset_0"], fake["results"]["offset_0"]
    assert fake_entry.keys() <= entry.keys() and fake["phase3"].keys() <= real["phase3"].keys()
    for name in ("metrics", "yearly", "folds", "stress"):
        real_part, fake_part = entry[name], fake_entry[name]
        real_keys = real_part.keys() if name == "metrics" else real_part[0].keys()
        fake_keys = fake_part.keys() if name == "metrics" else fake_part[0].keys()
        assert fake_keys <= real_keys, name
    real_resolved = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    assert fake_resolved.keys() <= real_resolved.keys()
    for section in ("label", "split", "portfolio"):
        assert fake_resolved[section].keys() <= real_resolved[section].keys(), section


# --------------------------------------------------------------------------------------
# 阶段三 v2 对比矩阵（docs/PHASE3_V2_SPEC.md 第 3 节）
# --------------------------------------------------------------------------------------
V2_LABELS = [exp.label for exp in PHASE3_V2_EXPERIMENTS]
V2_IDS = [f"`{exp.run_id}`" for exp in PHASE3_V2_EXPERIMENTS]
SETTINGS = ["skip=0、无保护", "skip=0、双保护", "skip=5、无保护", "skip=5、双保护"]
V2_SECTIONS = [
    "主对比表（实验 × 相位）",
    "市场暴露：样本外组合日收益对 BTC 日收益（基准成本档）",
    "分年度净值倍数（标的 / 扣资金费率后 / 再扣单边 0.08% 成本）",
    "验收判定明细",
    "五组分层年化收益（按样本外分数升序分组，第 5 组分数最高；资金费率后净收益口径，未扣成本）",
    "五分位年化收益：均值 vs 中位数（资金费率后净收益口径，未扣成本）",
    "空头端 G1 与多空价差：均值 vs 中位数",
    "多空分腿：累计价格 PnL 与资金费率付息（逐期简单加总，未扣交易成本）",
    "成本压力测试（扣真实资金费率后的净夏普）与未调仓截面数",
    "RankIC 细节与逐折汇总（阶段一每月一折、阶段三每季度一折；净收益口径）",
    "阶段三训练概况（每折可选 Stage 1 → Stage 2；早停指标见“各折最佳 Epoch 分布”一节）",
    "各折最佳 Epoch 分布（确认 1-Epoch 瞬时过拟合是否缓解）",
    "空头毒区诊断：在 P3.5-Run2 样本外预测上重放 4 组组合层设置（零重训）",
]
GUARD_LABEL = "funding_last ≥ -0.03% 且 σ 百分位 ≤ 80% 才新开空"


def fake_v2_summary(index: int) -> tuple[dict, dict]:
    """阶段三 v2 对比矩阵里第 ``index`` 个实验的假汇总（``index`` 同 :data:`PHASE3_V2_EXPERIMENTS`）。

    Exp E 与 P3-Run1 / P3-Run2 沿用阶段三矩阵里对应的假汇总（换成各自的 run_id）。五分位中位数按真实汇总的情况给出：Exp E 的
    汇总生成于新增中位数之前，所以没有中位数。P3.5 的三次另带验证集早停指标的取值、实际训练的折数与复用信息（键与真实
    运行的汇总相同）。
    """
    exp = PHASE3_V2_EXPERIMENTS[index]
    summary, resolved = fake_stage3_summary((1, 2, 3, 2, 2, 2)[index])
    summary["run_id"] = summary["run_name"] = exp.run_id
    for j, offset in enumerate(summary["oos_offsets_hours"]):
        entry = summary["results"][f"offset_{offset}"]
        metrics, x = entry["metrics"], index + j / 10
        metrics["legs"] = {
            side: {
                "n_positions": 100,
                "sum_price_pnl": round(base + 0.01 * x, 6),
                "sum_funding_paid": paid,
                "avg_period_return": 0.0001,
                "avg_period_funding": 0.00002,
            }
            for side, base, paid in (("long", 0.10, 0.02), ("short", 0.50, 0.30))
        }
        metrics["net_long_short_spread_ann_return"] = round(0.70 + 0.01 * x, 6)  # 价差的均值在 Exp E 的汇总里本来就有
        metrics["net_long_short_spread_sharpe"] = 1.0
        if index >= 1:
            metrics["net_quantile_median_ann_return"] = [round(value - 0.05, 6) for value in metrics["net_quantile_ann_return"]]
            metrics["net_long_short_spread_median_ann_return"] = round(0.80 + 0.01 * x, 6)
        if index >= 3:
            for fold in entry["folds"]:
                fold["valid_metric"] = round(0.10 * (fold["fold"] + 1), 6)
    if index >= 3:
        summary["phase3"]["train"].update(val_metric="ls_net_sharpe", max_epochs=12)
        summary["phase3"]["n_folds_trained"] = 0 if index == 5 else 2
        summary["phase3"]["reused_predictions"] = (
            {"source_dir": "outputs/p35_stf_pnl_loss", "source_run_id": "p35_stf_pnl_loss", "source_fingerprint": "0123456789abcdef"}
            if index == 5
            else "None"  # 落盘的汇总把 None 写成字符串（pipeline._jsonable）
        )
    if index == 5:
        resolved["portfolio"].update(short_min_funding=-0.0003, short_max_vol_rank=0.8)
    return summary, resolved


def write_v2_reports(root: Path) -> Path:
    """在 ``root/reports/<run_id>/`` 下写出阶段三 v2 对比矩阵的 6 份 summary.json 与 config_snapshot.yaml。"""
    for index, exp in enumerate(PHASE3_V2_EXPERIMENTS):
        summary, resolved = fake_v2_summary(index)
        folder = root / "reports" / exp.run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": resolved}), encoding="utf-8")
    return root / "reports"


def fake_diagnostic() -> dict:
    """空头毒区诊断的假重放结果：4 组设置 × 2 个相位，结构与 :func:`src.phase3.short_guard_diagnostic` 的返回值相同。"""
    rows = []
    for i, setting in enumerate(SETTINGS):
        for j, offset in enumerate((0, 12)):
            x = i + j / 10
            rows.append(
                {
                    "setting": setting,
                    "offset_hours": offset,
                    "short_rank_skip": 0 if i < 2 else DIAGNOSTIC_SKIP,
                    "short_min_funding": -0.0003 if i % 2 else None,
                    "short_max_vol_rank": 0.8 if i % 2 else None,
                    "metrics": {
                        "sharpe": round(0.5 + 0.1 * x, 6),
                        "ann_return": round(0.12 + 0.01 * x, 6),
                        "max_drawdown": round(-0.08 - 0.001 * x, 6),
                        "sum_funding_ret": 0.30,
                        "legs": {
                            "long": {"sum_price_pnl": 0.10, "sum_funding_paid": 0.02},
                            "short": {"sum_price_pnl": round(0.40 + 0.01 * x, 6), "sum_funding_paid": 0.20},
                        },
                    },
                }
            )
    return {"source_run_id": DIAGNOSTIC_SOURCE, "skip": DIAGNOSTIC_SKIP, "rows": rows}


V2_KEYS = [(label, offset) for label in V2_LABELS for offset in ("0", "12")]  # 12 行 = 6 个实验 × 各 2 个相位


class TestPhase3V2Matrix:
    def test_six_experiments_and_the_shared_sections_are_unchanged(self, tmp_path):
        assert MATRICES["phase3_v2"].stage3 and MATRICES["phase3_v2"].v2 and MATRICES["phase3_v2"].out_dir == "reports/phase3_v2_ablation"
        report = build_report(write_v2_reports(tmp_path), None, gate_1="passed", matrix="phase3_v2")
        assert (report["matrix"], report["title"]) == ("phase3_v2", MATRICES["phase3_v2"].title)
        assert report["short_guard_diagnostic"] is None  # 没有提供重放结果：如实记为 None
        experiments = report["experiments"]
        assert [exp["run_id"] for exp in experiments] == [exp.run_id for exp in PHASE3_V2_EXPERIMENTS]
        assert [exp["offsets"] for exp in experiments] == [[0, 12]] * 6
        assert [exp["config_line"] for exp in experiments] == [EXP_E_LINE] * 5 + [f"{EXP_E_LINE} · 空头保护 -0.03%"]
        assert [exp["gate_2_basis"] for exp in experiments] == ["net_fwd_ret"] * 6  # 六个实验的训练目标都是净收益
        assert ["training" in exp for exp in experiments] == [False, True, True, True, True, True]
        markdown = comparison_markdown(report)
        assert markdown == stage3_markdown(report) and markdown.startswith(f"# {MATRICES['phase3_v2'].title}\n")
        assert [line[3:] for line in markdown.split("\n") if line.startswith("## ")] == V2_SECTIONS
        assert V2_SECTIONS[:5] == SECTIONS[:5] and V2_SECTIONS[8:10] == SECTIONS[5:7]  # 与阶段三矩阵共用的小节原样保留
        assert "修复 `cap_weights()`" in markdown  # 如实提示：Exp E 与 P3-Run1 / Run2 生成于裁判层修复之前
        header, *body = md_rows(markdown, V2_SECTIONS[0])
        assert header == MAIN_HEADER and [(row[0], row[3]) for row in body] == V2_KEYS
        assert [row[1] for row in body] == [run_id for run_id in V2_IDS for _ in ("0", "12")]
        assert MARK not in "\n".join(line for line in markdown.split("\n") if line.startswith("|"))  # 没有本地明细：表格里没有任何补算

    def test_quantile_mean_median_g1_and_leg_tables(self, tmp_path):
        markdown = comparison_markdown(build_report(write_v2_reports(tmp_path), None, matrix="phase3_v2"))
        (mean_median,) = md_tables(markdown, V2_SECTIONS[5])
        assert mean_median[0] == QUANTILE_MEAN_MEDIAN_HEADER == [
            "实验", "相位", *[f"G{i} {name}" for i in range(1, N_GROUPS + 1) for name in ("均值", "中位数")], "单调",
        ]
        assert [(row[0], row[1]) for row in mean_median[1:]] == V2_KEYS
        run2 = mean_median[1 + 4 * 2 + 1]  # P3.5-Run2、相位 12
        assert run2[2:] == ["11.0%", "6.0%", "-20.0%", "-25.0%", "0.0%", "-5.0%", "20.0%", "15.0%", "91.0%", "86.0%", "是"]
        exp_e = mean_median[1]  # Exp E、相位 0：汇总里没有中位数，也没有本地明细
        assert exp_e[2:] == ["10.0%", "-", "-20.0%", "-", "0.0%", "-", "20.0%", "-", "90.0%", "-", "是"]

        (g1,) = md_tables(markdown, V2_SECTIONS[6])
        assert g1[0] == G1_HEADER and [(row[0], row[1]) for row in g1[1:]] == V2_KEYS
        assert g1[1 + 4 * 2 + 1][2:] == ["11.0%", "6.0%", "5.0%", "91.0%", "86.0%", "74.1%", "84.1%"]  # G1 的均值比中位数高 5 个百分点
        assert g1[1][2:] == ["10.0%", "-", "-", "90.0%", "-", "70.0%", "-"]  # 价差的均值在 Exp E 的汇总里本来就有

        (legs,) = md_tables(markdown, V2_SECTIONS[7])
        assert legs[0] == LEG_HEADER == [
            "实验", "相位", "多头腿累计价格 PnL", "多头腿累计资金费率付息", "空头腿累计价格 PnL", "空头腿累计资金费率付息",
        ]
        assert [(row[0], row[1]) for row in legs[1:]] == V2_KEYS and legs[1 + 4 * 2 + 1][2:] == ["14.10%", "2.00%", "54.10%", "30.00%"]

    def test_fold_table_early_stopping_column_and_epoch_distribution(self, tmp_path):
        report = build_report(write_v2_reports(tmp_path), None, matrix="phase3_v2")
        markdown = comparison_markdown(report)
        resources, folds = md_tables(markdown, V2_SECTIONS[10])
        assert resources[0] == [
            "实验", "run_id", "参数量", "设备", "折数", "轮数上限 / 耐心", "总用时（分钟）", "显存峰值 (MiB)", "Stage 1 预训练",
        ]
        assert [row[0] for row in resources[1:]] == V2_LABELS[1:]
        assert [row[7] for row in resources[1:]] == ["892", "893", "892", "892", "-"]  # 复用的运行没有训练：不报显存峰值
        assert folds[0] == [*FOLD_HEADER, "验证集早停指标"]  # v2 的折表多一列：早停指标在最优轮上的取值
        assert [(row[0], row[1], row[2]) for row in folds[1:]] == [
            (label, offset, str(fold)) for label in V2_LABELS[1:] for offset in ("0", "12") for fold in range(2)
        ]
        assert [row[-1] for row in folds[1:]] == ["-", "-"] * 4 + ["0.1000", "0.2000"] * 6  # 阶段三 v1 的汇总里没有这一项
        assert folds[1][7:10] == ["1 / 4", "0.0500", "0.0300"] and folds[6][7:] == ["2 / 4", "0.1000", "0.0600", "-"]  # P3-Run2、相位 0、第 1 折
        assert folds[10][7:] == ["2 / 4", "0.1000", "0.0600", "0.2000"]  # P3.5-Run1、相位 0、第 1 折

        (epochs,) = md_tables(markdown, V2_SECTIONS[11])
        assert epochs[0] == EPOCH_HEADER
        spread = "第 1 轮 × 1 · 第 2 轮 × 1"
        assert epochs[1:] == [
            ["P3-Run1", V2_IDS[1], "2", spread, "1", "1.5", "8", "8 / 3", "验证集 RankIC", "本次训练 2 / 2 折"],
            ["P3-Run2", V2_IDS[2], "2", spread, "1", "1.5", "8", "8 / 3", "验证集 RankIC", "本次训练 2 / 2 折"],
            ["P3.5-Run1", V2_IDS[3], "2", spread, "1", "1.5", "8", "12 / 3", "验证集多空净收益夏普", "本次训练 2 / 2 折"],
            ["P3.5-Run2", V2_IDS[4], "2", spread, "1", "1.5", "8", "12 / 3", "验证集多空净收益夏普", "本次训练 2 / 2 折"],
            ["P3.5-Run3", V2_IDS[5], "2", spread, "1", "1.5", "8", "12 / 3", "验证集多空净收益夏普", "复用 `p35_stf_pnl_loss` 的样本外预测，未训练"],
        ]
        training = report["experiments"][5]["training"]
        assert training["best_epoch"] == {"n_folds": 2, "counts": {"1": 1, "2": 1}, "n_best_epoch_1": 1, "median_best_epoch": 1.5, "total_epochs_run": 8}
        assert (training["val_metric"], training["n_folds_trained"], training["reused_predictions"]["source_run_id"]) == ("ls_net_sharpe", 0, "p35_stf_pnl_loss")
        old = report["experiments"][1]["training"]
        assert (old["val_metric"], old["n_folds_trained"], old["reused_predictions"]) == ("rank_ic", 2, None)  # v1 的汇总里没有这两个键

    def test_epoch_distribution_counts_ties_and_reports_the_median(self):
        folds = [{"fold": i, "best_epoch": epoch, "epochs_run": run} for i, (epoch, run) in enumerate([(1, 4), (3, 7), (1, 4), (2, 5), (3, 3), (1, 9)])]
        assert epoch_distribution(folds) == {  # 排序后 1, 1, 1, 2, 3, 3：中位数 = (1 + 2) / 2
            "n_folds": 6, "counts": {"1": 3, "2": 1, "3": 2}, "n_best_epoch_1": 3, "median_best_epoch": 1.5, "total_epochs_run": 32,
        }
        assert epoch_distribution(folds + [{"fold": 6, "best_epoch": 4, "epochs_run": 4}])["median_best_epoch"] == 2.0  # 奇数折：取中间一个
        assert epoch_distribution([]) == {"n_folds": 0, "counts": {}, "n_best_epoch_1": 0, "median_best_epoch": None, "total_epochs_run": 0}

    def test_short_guard_diagnostic_table_is_the_last_section(self, tmp_path):
        report = build_report(write_v2_reports(tmp_path), None, gate_1="passed", matrix="phase3_v2", diagnostic=fake_diagnostic())
        markdown = comparison_markdown(report)
        assert [line[3:] for line in markdown.split("\n") if line.startswith("## ")] == V2_SECTIONS
        assert "没有重放结果" not in markdown
        (table,) = md_tables(markdown, V2_SECTIONS[12])
        assert table[0] == DIAGNOSTIC_HEADER == [
            "设置", "相位", "skip", "空头新开空条件", "净夏普", "净年化", "最大回撤", "累计资金费率付息",
            "空头腿累计价格 PnL", "空头腿累计资金费率付息", "多头腿累计价格 PnL",
        ]
        assert [row[:4] for row in table[1:]] == [
            ["skip=0、无保护", "0", "0", "无"],
            ["skip=0、无保护", "12", "0", "无"],
            ["skip=0、双保护", "0", "0", GUARD_LABEL],
            ["skip=0、双保护", "12", "0", GUARD_LABEL],
            ["skip=5、无保护", "0", "5", "无"],
            ["skip=5、无保护", "12", "5", "无"],
            ["skip=5、双保护", "0", "5", GUARD_LABEL],
            ["skip=5、双保护", "12", "5", GUARD_LABEL],
        ]
        assert table[1][4:] == ["0.50", "12.00%", "-8.00%", "30.00%", "40.00%", "20.00%", "10.00%"]
        assert table[2][4:] == ["0.51", "12.10%", "-8.01%", "30.00%", "40.10%", "20.00%", "10.00%"]
        assert table[5][4:] == ["0.70", "14.00%", "-8.20%", "30.00%", "42.00%", "20.00%", "10.00%"]  # skip=5、无保护、相位 0
        assert table[-1][4:] == ["0.81", "15.10%", "-8.31%", "30.00%", "43.10%", "20.00%", "10.00%"]  # skip=5、双保护、相位 12
        assert markdown.rstrip("\n").split("\n")[-1] == "| " + " | ".join(table[-1]) + " |"  # 诊断表排在报告的最后
        out_dir = write_report(report, tmp_path / "ablation")
        written = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
        assert written["matrix"] == "phase3_v2" and written["short_guard_diagnostic"] == fake_diagnostic()
        assert (out_dir / "comparison.md").read_text(encoding="utf-8") == markdown
        assert [exp["run_id"] for exp in written["experiments"]] == [exp.run_id for exp in PHASE3_V2_EXPERIMENTS]

    def test_without_a_diagnostic_the_report_says_so(self, tmp_path):
        markdown = comparison_markdown(build_report(write_v2_reports(tmp_path), None, matrix="phase3_v2"))
        assert md_tables(markdown, V2_SECTIONS[12]) == []
        assert markdown.rstrip("\n").split("\n")[-1].startswith("没有重放结果：生成报告时未提供")

    def test_medians_of_old_runs_come_from_the_local_predictions_and_are_marked(self, tmp_path):
        """Exp E 的汇总里没有五分位中位数：有本地样本外预测时按它补算（与 ``pipeline.quantile_median_summary`` 同口径）。"""
        root = tmp_path / "with_outputs"
        reports = write_v2_reports(root)
        level, slope = [0.01, 0.02, 0.03, 0.04, 0.05], [0.001, 0.002, 0.003, 0.004, 0.005]  # 每组两个合约、组内逐期收益相同
        rows = []
        for t in range(3):  # 三个截面、每个 10 个合约：各组的逐期收益 = level + t × slope，中位数取中间那一期（t = 1）
            stamp = dt.datetime(2024, 1, 2, tzinfo=UTC) + dt.timedelta(days=t)
            rows += [(stamp, f"S{i:02d}/USDT:USDT", float(i), level[i // 2] + t * slope[i // 2], 0.0) for i in range(10)]
        folder = root / "outputs" / "p1v2_expE_net_24h_ema" / "offset_0"
        folder.mkdir(parents=True)
        pl.DataFrame(
            rows,
            orient="row",
            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64, "fwd_ret": pl.Float64, "funding_hold": pl.Float64},
        ).write_parquet(folder / "oos_predictions.parquet")
        report = build_report(reports, root / "outputs", matrix="phase3_v2")
        got = phase(report, 0, 0)
        ppy = 365  # 24H 调仓
        assert got["net_quantile_median_ann_return"] == pytest.approx([(a + b) * ppy for a, b in zip(level, slope, strict=True)], rel=1e-12)
        spread = (level[4] - level[0]) + (slope[4] - slope[0])  # G5 − G1 的逐期价差，同样取中间那一期
        assert got["net_long_short_spread_median_ann_return"] == pytest.approx(spread * ppy, rel=1e-12)
        assert got["supplemented_from_outputs"] == list(V2_SUPPLEMENTED_KEYS)
        assert phase(report, 0, 1)["net_quantile_median_ann_return"] is None  # 另一个相位没有本地预测
        assert phase(report, 4, 0)["supplemented_from_outputs"] == []  # P3.5 的汇总里本来就有，不补
        (mean_median,) = md_tables(comparison_markdown(report), V2_SECTIONS[5])
        assert mean_median[1][3::2] == [f"{(a + b) * ppy * 100:.1f}%{MARK}" for a, b in zip(level, slope, strict=True)]  # 中位数（年化）带 †
        assert MARK not in "".join(mean_median[2]) and MARK not in "".join(mean_median[1 + 4 * 2 + 1])


def test_cli_writes_the_v2_report(tmp_path):
    reports = write_v2_reports(tmp_path)
    out_dir = tmp_path / "ablation"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "compare_runs.py"),
            "--matrix", "phase3_v2", "--reports-dir", str(reports), "--no-outputs", "--out-dir", str(out_dir),
            "--gate1", "passed", "--gate1-note", "uv run pytest -q → 999 passed",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {p.name for p in out_dir.iterdir()} == set(REPORT_FILES)
    markdown = (out_dir / "comparison.md").read_text(encoding="utf-8")
    assert markdown.startswith(f"# {MATRICES['phase3_v2'].title}\n")
    assert [line[3:] for line in markdown.split("\n") if line.startswith("## ")] == V2_SECTIONS
    assert "Gate 1（防泄露与账务单元测试全绿）：通过（uv run pytest -q → 999 passed）" in markdown
    assert "没有重放结果" in markdown  # --no-outputs：既不补算，也不做空头毒区诊断
    written = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    assert written["matrix"] == "phase3_v2" and written["short_guard_diagnostic"] is None
    assert written["experiments"][5]["training"]["best_epoch"]["counts"] == {"1": 1, "2": 1}


def test_fake_v2_summaries_only_use_keys_that_real_runs_write():
    """假汇总各层的键都必须是真实运行汇总里确有的键（否则按假汇总写出的排版代码会在真实数据上缺键）。"""
    folder = REPO_ROOT / "reports" / "p35_stf_volscaled"
    real = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    real_resolved = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    entry = real["results"]["offset_0"]
    for index in (3, 4, 5):
        fake, fake_resolved = fake_v2_summary(index)
        fake_entry = fake["results"]["offset_0"]
        assert fake_entry.keys() <= entry.keys() and fake["phase3"].keys() <= real["phase3"].keys(), index
        for name in ("metrics", "yearly", "folds", "stress"):
            real_part, fake_part = entry[name], fake_entry[name]
            real_keys = real_part.keys() if name == "metrics" else real_part[0].keys()
            fake_keys = fake_part.keys() if name == "metrics" else fake_part[0].keys()
            assert fake_keys <= real_keys, (index, name, sorted(fake_keys - real_keys))
        assert fake_resolved.keys() <= real_resolved.keys()
        for section in ("label", "split", "portfolio"):
            assert fake_resolved[section].keys() <= real_resolved[section].keys(), section


def test_committed_v2_report_matches_the_committed_summaries():
    """入库的阶段三 v2 对比报告覆盖规格里的 6 个实验、与入库的运行汇总数字相符；诊断里 skip=0 的两组逐项等于 Run 2 / Run 3。"""
    report = build_report(REPO_ROOT / "reports", None, matrix="phase3_v2")  # 不读本地明细：带 † 的数值不在这里复算
    experiments = report["experiments"]
    assert [exp["run_id"] for exp in experiments] == [exp.run_id for exp in PHASE3_V2_EXPERIMENTS]
    assert [exp["offsets"] for exp in experiments] == [[0, 12]] * 6
    comparison = json.loads((REPO_ROOT / MATRICES["phase3_v2"].out_dir / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["matrix"] == "phase3_v2"
    for fresh, saved in zip(experiments, comparison["experiments"], strict=True):
        assert fresh.get("training") == saved.get("training")
        for key, values in fresh["phases"].items():
            stored = saved["phases"][key]
            for field in ("price_rank_ic", "net_sharpe", "net_ann_return", "max_drawdown", "daily_turnover", "sum_funding_ret", "yearly", "legs"):
                assert values[field] == stored[field], (fresh["run_id"], key, field)
            for field in V2_SUPPLEMENTED_KEYS:  # Exp E 的中位数只存在于入库报告里（来自本地预测补算）
                assert values[field] is None or values[field] == stored[field], (fresh["run_id"], key, field)
    saved = comparison["experiments"]
    assert [exp["training"]["best_epoch"]["counts"] for exp in saved[1:4]] == [  # 入库汇总里的事实：v1 的 1-Epoch 过拟合与 v2 的铺开
        {"1": 12}, {"1": 8, "2": 4}, {"1": 3, "2": 3, "3": 2, "5": 1, "6": 1, "9": 1, "11": 1},
    ]
    assert saved[5]["training"]["best_epoch"] == saved[4]["training"]["best_epoch"]  # Run 3 复用 Run 2：同一批训练
    assert saved[1]["training"]["val_metric"] == "rank_ic" and saved[4]["training"]["val_metric"] == "ls_net_sharpe"
    assert (saved[5]["training"]["n_folds_trained"], saved[5]["training"]["reused_predictions"]["source_run_id"]) == (0, "p35_stf_pnl_loss")
    diagnostic = comparison["short_guard_diagnostic"]
    assert (diagnostic["source_run_id"], diagnostic["skip"]) == (DIAGNOSTIC_SOURCE, DIAGNOSTIC_SKIP)
    assert [(row["setting"], row["offset_hours"], row["short_rank_skip"]) for row in diagnostic["rows"]] == [
        (setting, offset, skip) for setting, skip in zip(SETTINGS, (0, 0, 5, 5), strict=True) for offset in (0, 12)
    ]
    for position, run_id in enumerate(("p35_stf_pnl_loss", "p35_stf_pnl_guarded")):  # skip=0 的两组就是这两次运行本身
        summary = json.loads((REPO_ROOT / "reports" / run_id / "summary.json").read_text(encoding="utf-8"))
        for j, offset in enumerate((0, 12)):
            replayed = diagnostic["rows"][position * 2 + j]["metrics"]
            stored = summary["results"][f"offset_{offset}"]["metrics"]
            for field in ("sharpe", "ann_return", "max_drawdown", "sum_funding_ret", "legs"):
                assert replayed[field] == stored[field], (run_id, offset, field)
