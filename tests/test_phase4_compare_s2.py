"""阶段四 Stage 2 双分支横向对比的测试（``src/cta/compare_s2.py`` + ``scripts/compare_phase4_s2.py``，规格书第 4 节）。

用结构与 ``pipeline.build_summary`` / ``build_diagnostics`` 一致的假汇总搭出六场实验（四场纯规则 + 两场 AI），逐格核对
核心 OOS 指标、成本压力测试与夏普弹性、分年度净值、AI 专项诊断四张表，以及最低交易线、Gate 3 与双分支优胜裁决；
另有命令行入口、各种拒绝条件，以及“入库的对比报告与入库的汇总相符”的一致性检查（历史档：入库汇总登记到 2026-11-30、含封存期，
来源不合规时按元数据核验 skip、不读取——第三轮独立验收 §4）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from landed_paths import needs_dev_window_reports

from scripts.compare_phase4_s2 import main as s2_cli
from src.config import REPO_ROOT
from src.cta import compare_s2 as c2

PERIODS = ("2023-12", "2024", "2025", "2026-01~11")
PERIOD_NAV = (0.95, 1.20, 0.90, 1.10)
WINDOW = {
    "oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00", "n_days": 1096, "n_months": 36,
    "n_pool_symbols": 59, "panel_start": "2022-11-01T00:00:00+00:00", "panel_end": "2026-11-30T23:00:00+00:00",
}
SHARPE = (0.57, 0.95, 1.20, 1.05, 0.80, 0.90)
DRAWDOWN = (-0.38, -0.25, -0.18, -0.16, -0.22, -0.20)
N_TRADES = (1641, 820, 610, 540, 480, 505)
BTC_NAV = (0.20, 1.20, 0.80, 1.30)


def _product(values) -> float:
    out = 1.0
    for value in values:
        out *= value
    return out


def fake_perf(index: int, cost_index: int = 1) -> dict:
    """第 ``index`` 场实验在第 ``cost_index`` 档成本（1 = 基准 0.08%）下的绩效，数字是序号的确定函数。"""
    offset = 1 - cost_index
    drawdown = round(DRAWDOWN[index] + 0.005 * offset, 6)
    return {
        "n_days": 1096, "total_return": round(0.2 * (index + 1) + 0.01 * offset, 6), "ann_return": round(0.04 * (index + 1) + 0.003 * offset, 6),
        "ann_vol": round(0.30 - 0.02 * index, 6), "sharpe": round(SHARPE[index] + 0.02 * offset, 6), "sortino": round(0.5 * (index + 1), 6),
        "max_drawdown": drawdown, "max_drawdown_hourly": round(drawdown - 0.01, 6),
        "calmar": round((0.04 * (index + 1) + 0.003 * offset) / abs(drawdown), 6), "win_rate": 0.5,
        "realized_btc_beta": round(0.05 * (index + 1), 6), "btc_daily_return_correlation": 0.1, "n_btc_days": 1096,
    }


def _fold_day(month_index: int) -> str:
    """第 ``month_index`` 个月（2023-01 记 1）的 1 号 00:00 UTC。"""
    return f"{2023 + (month_index - 1) // 12}-{(month_index - 1) % 12 + 1:02d}-01T00:00:00+00:00"


def fake_ai_diagnostics(run_id: str, auc: float = 0.51, mapping: dict | None = None) -> dict:
    linear = run_id.endswith("sizing")
    return {
        "run_id": run_id, "smoke": False,
        "window": {"oos_start": WINDOW["oos_start"], "oos_end": WINDOW["oos_end"], "n_folds": 12},
        "params": {"mapping": mapping or ({"kind": "linear", "threshold": None, "floor": 0.3, "span": 0.25} if linear
                                           else {"kind": "hard_filter", "threshold": 0.38, "floor": None, "span": None})},
        "mapping_stats": {"n_rows": 640, "n_zero": 160 if not linear else 90, "n_partial": 0 if not linear else 120,
                          "n_full": 480 if not linear else 430, "mean_positive": 1.0 if not linear else 0.8},
        "oos": {"n": 630, "n_positive": 250, "base_rate": 0.397, "mean_p": 0.44, "auc": auc, "brier": 0.23},
        "folds": [
            {
                "fold": k, "test_start": _fold_day(9 + 3 * k), "test_end": _fold_day(12 + 3 * k),
                "n_train": 100 * k, "n_purged": 3, "train_base_rate": 0.4, "fallback": "insufficient" if k <= 2 else None,
                "train_first_signal": None, "train_last_signal": None, "n_test": 50, "n_test_labeled": 49, "test_win_rate": 0.4,
                "test_mean_p": 0.44, "auc": round(0.5 + 0.01 * (k % 3), 4), "brier": 0.22, "hmm": {"available": True, "n_obs": 900 * k},
            }
            for k in range(1, 13)
        ],
        "calibration": [
            {"bin": b, "n": 100 * b, "p_lo": 0.1 * (b - 1), "p_hi": 0.1 * b, "mean_p": 0.1 * b - 0.05, "win_rate": round(0.25 + 0.05 * b, 4),
             "gap": round(0.25 + 0.05 * b - (0.1 * b - 0.05), 4)}
            for b in range(1, 6)
        ],
        "selection": {
            "skipped": {"n": 150, "win_rate": 0.30, "avg_net_pnl": -0.002, "sum_net_pnl": -0.30},
            "passed": {"n": 480, "win_rate": 0.45, "avg_net_pnl": 0.001, "sum_net_pnl": 0.48},
        },
        "tail_audit": {
            "n_closed": 630, "top_count": 32,
            "top_5pct": {"n_big": 32, "sum_net_pnl": 1.20, "kept": {"n": 28, "win_rate": 1.0, "avg_net_pnl": 0.0375, "sum_net_pnl": 1.05},
                         "killed": {"n": 4, "win_rate": 1.0, "avg_net_pnl": 0.0375, "sum_net_pnl": 0.15}},
            "above_3pct": {"n_big": 20, "sum_net_pnl": 0.90, "kept": {"n": 18, "win_rate": 1.0, "avg_net_pnl": 0.045, "sum_net_pnl": 0.81},
                           "killed": {"n": 2, "win_rate": 1.0, "avg_net_pnl": 0.045, "sum_net_pnl": 0.09}},
            "union": {"n_big": 34, "sum_net_pnl": 1.26, "kept": {"n": 30, "win_rate": 1.0, "avg_net_pnl": 0.04, "sum_net_pnl": 1.20},
                      "killed": {"n": 4, "win_rate": 1.0, "avg_net_pnl": 0.015, "sum_net_pnl": 0.06}},
        },
        "importance": [{"feature": f"feature_{i:02d}", "mean_gain_share": round(0.1 - 0.005 * i, 4), "n_folds": 10} for i in range(10)],
    }


def fake_summary(index: int, diagnostics: dict | None = None) -> dict:
    run = c2.RUNS[index]
    return {
        "run_id": run.run_id, "run_name": run.run_id, "created_at": "2026-12-11T08:00:00+00:00", "smoke": False,
        "data": {"smoke": False, "source": "fake", "n_rows": 1, "n_symbols": 1, "start": WINDOW["panel_start"], "end": WINDOW["panel_end"]},
        "window": dict(WINDOW), "config_line": "4H · Top 10 · 多空",
        "cost": {"fee_one_way": 0.0008, "stress_levels": list(c2.STRESS_COSTS), "all_levels": list(c2.STRESS_COSTS)},
        "metrics": fake_perf(index),
        "stress": [{"cost_one_way": cost, **fake_perf(index, c), "n_trades": N_TRADES[index]} for c, cost in enumerate(c2.STRESS_COSTS)],
        "trades": {
            "n_trades": N_TRADES[index], "n_open_end": 2, "win_rate": round(0.30 + 0.02 * index, 6), "profit_factor": round(1.0 + 0.1 * index, 6),
            "sum_price_pnl": round(0.02 * (index + 1), 6), "sum_fees": round(0.01 * (index + 1), 6),
            "sum_funding_pnl": round(-0.001 * (index + 1), 6), "sum_net_pnl": 0.0,
        },
        "yearly": [
            {"period": period, "year": int(period[:4]), "n_days": 90, "nav": round(value + 0.01 * (index + 1), 6), "start_date": "", "end_date": ""}
            for period, value in zip(PERIODS, PERIOD_NAV, strict=True)
        ],
        "btc_buy_and_hold": {
            "stress": [
                {"cost_one_way": cost, **{k: v for k, v in fake_perf(0, c).items() if k != "realized_btc_beta"},
                 "sum_funding_pnl": -0.02, "sum_fees": round(0.0016 + 0.001 * c, 6)}
                for c, cost in enumerate(c2.STRESS_COSTS)
            ],
            "yearly": [{"period": period, "year": int(period[:4]), "nav": value, "n_days": 90} for period, value in zip(PERIODS, BTC_NAV, strict=True)],
        },
        "acceptance": {"sharpe_ge_1.5": False, "max_drawdown_within_20pct": False, "passed": False},
        "gates": {"gate_3": False},
        "stage2": {"entry_multipliers": {"n_rows": diagnostics["mapping_stats"]["n_rows"]}} if diagnostics else None,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run(root: Path, index: int, summary: dict, diagnostics: dict | None = None) -> None:
    run = c2.RUNS[index]
    folder = root / ("meta_ai" if run.branch == c2.AI else "cta") / run.run_id
    write_json(folder / "summary.json", summary)
    if run.branch == c2.AI:
        write_json(folder / "ai_diagnostics.json", diagnostics)


@pytest.fixture
def matrix(tmp_path: Path) -> Path:
    """六场实验的假汇总：四场纯规则在 ``cta/``，两场 AI（回放汇总 + 训练诊断）在 ``meta_ai/``。"""
    for index, run in enumerate(c2.RUNS):
        diagnostics = fake_ai_diagnostics(run.run_id) if run.branch == c2.AI else None
        write_run(tmp_path, index, fake_summary(index, diagnostics), diagnostics)
    return tmp_path


def build(root: Path, **kwargs) -> dict:
    return c2.build_s2_comparison(root / "cta", root / "meta_ai", gate_1=kwargs.pop("gate_1", "passed"), **kwargs)


def rewrite(root: Path, index: int, *, summary=None, diagnostics=None) -> None:
    """改写第 ``index`` 场实验的汇总 / 诊断（不给的那份保持原样）。"""
    run = c2.RUNS[index]
    folder = root / ("meta_ai" if run.branch == c2.AI else "cta") / run.run_id
    if summary is not None:
        write_json(folder / "summary.json", summary)
    if diagnostics is not None:
        write_json(folder / "ai_diagnostics.json", diagnostics)


def load(root: Path, index: int) -> dict:
    run = c2.RUNS[index]
    return json.loads((root / ("meta_ai" if run.branch == c2.AI else "cta") / run.run_id / "summary.json").read_text(encoding="utf-8"))


def load_ai(root: Path, index: int) -> dict:
    return json.loads((root / "meta_ai" / c2.RUNS[index].run_id / "ai_diagnostics.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# 四张表
# --------------------------------------------------------------------------------------
def test_core_oos_metrics_table(matrix):
    text = c2.comparison_markdown(build(matrix))
    # R1（序号 1）：总收益 / 年化 / 波动 / 夏普 / Calmar / 回撤 / beta / 笔数 / 胜率 / 盈亏比 / Σ价格 / Σ资金费 / Σ费用
    assert "| R1 | 40.00% | 8.00% | 28.00% | 0.95 | 0.32 | -25.00% | 0.100 | 820 | 32.00% | 1.10 | 4.00% | -0.20% | 2.00% |" in text
    assert "| A1 | 100.00% | 20.00% | 22.00% | 0.80 | 0.91 | -22.00% | 0.250 | 480 | 38.00% | 1.40 | 10.00% | -0.50% | 5.00% |" in text
    btc = next(line for line in text.splitlines() if line.startswith(f"| {c2.BTC_LABEL} |"))
    assert btc == "| BTC 买入持有 | 20.00% | 4.00% | 30.00% | 0.57 | 0.11 | -38.00% | 1.000 | 1（持有到底） | 100.00% | - | 22.26% | -2.00% | 0.26% |"
    # Σ 价格 PnL = 总收益 20% − 资金费收支（−2%）+ 费用 0.26%


def test_stress_table_and_sharpe_elasticity(matrix):
    report = build(matrix)
    text = c2.comparison_markdown(report)
    assert "| R1 | 0.97 / -24.50% / 8.30% | 0.95 / -25.00% / 8.00% | 0.93 / -25.50% / 7.70% | 0.91 / -26.00% / 7.40% |" in text
    assert "| R1 | 0.97 | 0.95 | 0.02 | 2.11% |" in text  # 弹性：0.05% 档减基准档，再除以基准档的绝对值
    elasticity = {item["label"]: item for item in report["sharpe_elasticity"]}
    assert elasticity["R1"]["delta"] == pytest.approx(0.02) and elasticity["A2"]["delta"] == pytest.approx(0.02)
    assert elasticity[c2.BTC_LABEL]["delta"] == pytest.approx(0.02) and len(elasticity) == 7
    assert set(elasticity["A1"]) == {"label", "run_id", "sharpe_cheap", "sharpe_base", "delta"}


def test_yearly_multiples_table(matrix):
    text = c2.comparison_markdown(build(matrix))
    assert "| R1 | 0.9700x | 1.2200x | 0.9200x | 1.1200x |" in text  # 各段 = 基准倍数 + 0.01 ×（序号 + 1）
    assert f"| {c2.BTC_LABEL} | 0.2000x | 1.2000x | 0.8000x | 1.3000x | {_product(BTC_NAV):.4f}x |" in text


def test_ai_diagnostic_tables(matrix):
    text = c2.comparison_markdown(build(matrix))
    assert "| A1 | 硬过滤 p ≥ 0.38 | 12 | 2 | 630 | 39.70% | 0.5100 | 0.2300 | 640 | 160 / 0 / 480 |" in text
    assert "| A2 | 线性缩放 (0.3 ~ 0.55) | 12 | 2 | 630 | 39.70% | 0.5100 | 0.2300 | 640 | 90 / 120 / 430 |" in text
    assert "| A1 | 1 | 2023-12-01 | 2024-03-01 | 100 | 3 | 50 | 49 | 40.00% | 0.5100 | 0.2200 | insufficient |" in text
    assert "| A2 | 12 | 2026-09-01 | 2026-12-01 | 1200 | 3 | 50 | 49 | 40.00% | 0.5000 | 0.2200 | - |" in text
    assert text.count("| insufficient |") == 4  # 两场 AI 各有 2 个降级折
    assert "| A1 | 3 | 300 | [0.200, 0.300] | 0.2500 | 40.00% | 0.1500 |" in text
    assert "| A2 | 被跳过（meta_mult ≤ 0） | 150 | 30.00% | -0.00200 | -30.00% |" in text
    assert "| A1 | 放行（meta_mult > 0） | 480 | 45.00% | 0.00100 | 48.00% |" in text
    assert "| A1 | 净损益排名前 5% | 32 | 28 | 4 | 15.00% | 0.03750 |" in text
    assert "| A2 | 两者并集 | 34 | 30 | 4 | 6.00% | 0.01500 |" in text
    assert "| feature_00 | 0.1000 | 0.1000 |" in text and "| feature_09 | 0.0550 | 0.0550 |" in text  # Top 10


# --------------------------------------------------------------------------------------
# 门槛与裁决
# --------------------------------------------------------------------------------------
def test_rules_win_by_default(matrix):
    report = build(matrix)
    verdict = report["verdict"]
    assert verdict["best_rule"] == {"run_id": "p4s2_cta_r2_micro", "label": "R2", "sharpe": 1.20, "max_drawdown": -0.18, "meets_trade_line": True}
    assert [(item["label"], item["ai_wins"]) for item in verdict["ai"]] == [("A1", False), ("A2", False)]
    assert verdict["winner"] is None
    assert report["decision"] == "优先采用纯规则分支：R2（没有任何 AI 实验同时满足≥ 300 笔、回撤不深于最优纯规则、净夏普高出 ≥ 0.15、OOS AUC > 0.53）"
    assert "**裁决：" + report["decision"] + "**" in c2.comparison_markdown(report)


def test_ai_wins_only_when_all_four_conditions_hold(matrix):
    def with_a1(overrides):
        sharpe, drawdown, auc, trades = (overrides.get(key) for key in ("sharpe", "drawdown", "auc", "trades"))
        summary, diagnostics = load(matrix, 4), load_ai(matrix, 4)
        if sharpe is not None:
            summary["metrics"]["sharpe"] = sharpe
        if drawdown is not None:
            summary["metrics"]["max_drawdown"] = drawdown
        if auc is not None:
            diagnostics["oos"]["auc"] = auc
        if trades is not None:
            summary["trades"]["n_trades"] = trades
        rewrite(matrix, 4, summary=summary, diagnostics=diagnostics)
        return build(matrix)["verdict"]

    strong = {"sharpe": 1.40, "drawdown": -0.17, "auc": 0.56}  # 净夏普高出 R2（1.20）0.20、回撤更浅、AUC 过线
    verdict = with_a1(strong)
    assert [verdict["winner"]] == ["A1"] and [item["ai_wins"] for item in verdict["ai"]] == [True, False]
    assert "AI 分支胜出：A1" in build(matrix)["decision"]
    edge = verdict["ai"][0]
    assert (edge["best_rule_sharpe"], edge["best_rule_max_drawdown"], edge["oos_auc"]) == (1.20, -0.18, 0.56)
    assert {key: edge[key] for key in ("enough_trades", "same_drawdown", "sharpe_edge", "auc_above_floor")} == dict.fromkeys(
        ("enough_trades", "same_drawdown", "sharpe_edge", "auc_above_floor"), True
    )
    for label, kwargs in (
        ("夏普领先不足 0.15", dict(sharpe=1.34)),  # 1.34 < 1.20 + 0.15
        ("回撤更深", dict(drawdown=-0.19)),  # -0.19 < -0.18
        ("交易数不足", dict(trades=299)),
        ("AUC 没过线", dict(auc=0.53)),  # 需要严格大于 0.53
    ):
        verdict = with_a1({**strong, **kwargs})
        assert verdict["winner"] is None, label
        assert [item["ai_wins"] for item in verdict["ai"]] == [False, False], label
    assert with_a1({"sharpe": 1.35, "drawdown": -0.18, "auc": 0.531, "trades": 300})["winner"] == "A1"  # 三个边界恰好达标


def test_best_rule_skips_runs_below_the_trade_line(matrix):
    summary = load(matrix, 2)
    summary["trades"]["n_trades"] = 120  # R2 夏普最高但不到 300 笔：不能当“最优纯规则”
    rewrite(matrix, 2, summary=summary)
    report = build(matrix)
    assert report["verdict"]["best_rule"]["label"] == "R3" and "| R2 | 120 | 交易数不足（未通过） | 未通过 | 通过 | 未通过 |" in c2.comparison_markdown(report)
    assert report["verdict"]["best_rule"]["sharpe"] == 1.05
    for index in range(4):  # 四场纯规则全部不到 300 笔：退回夏普最高的一场，并如实注明它不满足交易线
        summary = load(matrix, index)
        summary["trades"]["n_trades"] = 99
        rewrite(matrix, index, summary=summary)
    report = build(matrix)
    assert report["verdict"]["best_rule"]["label"] == "R2" and report["verdict"]["best_rule"]["meets_trade_line"] is False
    assert "**不满足**最低交易线" in c2.comparison_markdown(report)


def test_gates_and_gate_1_status(matrix):
    report = build(matrix)
    gates = {row["label"]: row["gates"] for row in report["runs"]}
    assert gates["R2"] == {"n_trades": 610, "enough_trades": True, "sharpe_ge_1.5": False, "max_drawdown_within_20pct": True, "gate_3": False}
    assert gates["P4-Run3"]["max_drawdown_within_20pct"] is False and gates["R3"]["gate_3"] is False
    assert all(row["gate_3"] is False for row in gates.values())  # 没有一场夏普到 1.5
    summary = load(matrix, 3)
    summary["metrics"].update(sharpe=1.6, max_drawdown=-0.15)
    rewrite(matrix, 3, summary=summary)
    assert build(matrix)["runs"][3]["gates"]["gate_3"] is True
    assert c2.run_gates({"sharpe": 1.5, "max_drawdown": -0.20}, 300)["gate_3"] is True  # 三个门槛的边界值都算达标
    assert c2.run_gates({"sharpe": None, "max_drawdown": -0.10}, 400) == {
        "n_trades": 400, "enough_trades": True, "sharpe_ge_1.5": False, "max_drawdown_within_20pct": True, "gate_3": False,
    }
    assert c2.run_gates({"sharpe": 2.0, "max_drawdown": 0.0}, None)["gate_3"] is False
    failed = build(matrix, gate_1="failed", gate_1_note="1 failed")
    assert failed["decision"] == "Gate 1 未通过：本轮不产生任何实盘候选，也不做分支取舍"
    assert failed["gate_1"] == {"status": "failed", "note": "1 failed"} and "**Gate 1（pytest 全绿）：未通过**" in c2.comparison_markdown(failed)
    assert "unknown" in c2.comparison_markdown(build(matrix, gate_1="unknown"))


def test_report_structure_and_thresholds(matrix):
    report = build(matrix, gate_1_note="uv run pytest -q → 全部通过")
    text = c2.comparison_markdown(report)
    for heading in ("## 实验矩阵", "### 核心 OOS 指标", "## 成本压力测试", "### 夏普弹性", "## 分年度净值倍数",
                    "## AI 分支专项诊断", "### 逐折 OOS AUC / Brier", "### 预测概率与真实胜率的校准分箱",
                    "### 被跳过单 vs 放行单", "### 肥尾审计", "### LightGBM 平均特征重要性 Top 10", "## 门槛与双分支裁决", "## 口径说明"):
        assert heading in text, heading
    assert report["thresholds"] == {"min_trades": 300, "gate_3_sharpe": 1.5, "gate_3_max_drawdown": -0.2, "ai_sharpe_edge": 0.15, "ai_auc_floor": 0.53}
    assert [row["label"] for row in report["runs"]] == ["P4-Run3", "R1", "R2", "R3", "A1", "A2"]
    assert "hmm" not in report["runs"][4]["ai"]["folds"][0]  # HMM 参数留在分支二自己的诊断里，不进对比报告
    json.dumps(c2._jsonable(report), allow_nan=False)
    assert "| A1 | `p4s2_ai_a1_filter` | AI Meta-Labeling | 接在 P4-Run3 候选池上" in text
    assert "| R2 | `p4s2_cta_r2_micro` | 纯规则 CTA | 相对 R1" in text


def test_rejections(matrix, tmp_path):
    with pytest.raises(FileNotFoundError, match="p4_cta_ls_fguard"):
        build(tmp_path / "empty")  # 缺全部汇总
    (matrix / "cta" / "p4s2_cta_r1_slow" / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="p4s2_cta_r1_slow"):
        build(matrix)
    write_run(matrix, 1, fake_summary(1))
    summary = load(matrix, 0)
    summary["smoke"] = True
    rewrite(matrix, 0, summary=summary)
    with pytest.raises(ValueError, match="冒烟测试"):
        build(matrix)
    write_run(matrix, 0, fake_summary(0))
    summary = load(matrix, 5)
    summary["window"]["oos_end"] = "2026-10-31T23:00:00+00:00"
    rewrite(matrix, 5, summary=summary)
    with pytest.raises(ValueError, match="窗口不一致"):
        build(matrix)
    write_run(matrix, 5, fake_summary(5, fake_ai_diagnostics(c2.RUNS[5].run_id)), fake_ai_diagnostics(c2.RUNS[5].run_id))
    summary = load(matrix, 5)
    summary["stage2"]["entry_multipliers"]["n_rows"] = 639  # 回放读入的乘数与训练产出的不是同一份
    rewrite(matrix, 5, summary=summary)
    with pytest.raises(ValueError, match="不是同一次产物"):
        build(matrix)
    (matrix / "meta_ai" / "p4s2_ai_a2_sizing" / "ai_diagnostics.json").unlink()
    with pytest.raises(FileNotFoundError, match="ai_diagnostics"):
        build(matrix)
    diagnostics = fake_ai_diagnostics(c2.RUNS[5].run_id)
    diagnostics["smoke"] = True
    write_run(matrix, 5, fake_summary(5, diagnostics), diagnostics)
    with pytest.raises(ValueError, match="冒烟测试"):
        build(matrix)
    with pytest.raises(ValueError, match="gate_1"):
        build(matrix, gate_1="maybe")


def test_cli_writes_the_report(matrix, tmp_path, capsys):
    out = tmp_path / "out"
    code = s2_cli([
        "--reports-dir", str(matrix / "cta"), "--ai-reports-dir", str(matrix / "meta_ai"), "--out-dir", str(out),
        "--gate1", "passed", "--gate1-note", "uv run pytest -q → 全部通过",
    ])
    assert code == 0 and sorted(p.name for p in out.iterdir()) == sorted(c2.REPORT_FILES)
    report = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert report["gate_1"] == {"status": "passed", "note": "uv run pytest -q → 全部通过"}
    assert report["verdict"]["best_rule"]["label"] == "R2" and report["thresholds"]["min_trades"] == 300
    assert "裁决：优先采用纯规则分支：R2" in capsys.readouterr().out
    saved = (out / "comparison.md").read_text(encoding="utf-8").splitlines()
    rebuilt = c2.comparison_markdown(build(matrix, gate_1_note="uv run pytest -q → 全部通过")).splitlines()
    assert saved[3:] == rebuilt[3:]  # 只有“生成时间”一行（下标 2）不同
    with pytest.raises(FileNotFoundError):
        s2_cli(["--reports-dir", str(matrix / "cta"), "--ai-reports-dir", str(tmp_path / "none")])


@needs_dev_window_reports(*(f"{c2.CTA_REPORTS_DIR if run.branch == c2.RULE else c2.AI_REPORTS_DIR}/{run.run_id}" for run in c2.RUNS))
def test_committed_stage2_reports_match_the_committed_comparison():
    """历史档 · 入库的双分支对比报告必须与入库的六场汇总相符（真实归档复现；适用范围：六场入库运行的配置快照都登记在开发窗内的检出上才运行——
    本机登记到 2026-11-30，按 ``needs_dev_window_reports`` 的元数据核验 skip、不读取。重跑了实验就要重新生成对比）。"""
    committed = REPO_ROOT / c2.OUT_DIR / "comparison.json"
    if not committed.exists():
        pytest.skip("双分支对比报告尚未生成")
    report = c2.build_s2_comparison(REPO_ROOT / c2.CTA_REPORTS_DIR, REPO_ROOT / c2.AI_REPORTS_DIR)
    saved = json.loads(committed.read_text(encoding="utf-8"))
    def strip(payload: dict) -> dict:
        return {key: value for key, value in payload.items() if key not in ("generated_at", "gate_1")}

    assert strip(json.loads(json.dumps(c2._jsonable(report)))) == strip(saved)
    assert (REPO_ROOT / c2.OUT_DIR / "comparison.md").read_text(encoding="utf-8") == c2.comparison_markdown(saved)
