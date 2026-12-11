"""阶段四 CTA 横向对比的测试（``src/cta/compare.py`` + ``scripts/compare_cta.py``，docs/PHASE4_CTA_SPEC.md 第 4 节）。

用结构与 ``pipeline.build_summary`` 一致的假汇总搭出三场 CTA 与 Exp E，逐格核对样本外表现、成本压力测试、交易统计、
多空分腿、分年度净值与逐币贡献六张表，以及 Gate 标注、Exp E 市场暴露从本地明细补算并标 † 的接线、命令行入口与各种
拒绝条件。最后检查仓库里入库的运行汇总确实覆盖整个矩阵，假汇总只用了真实汇总里确有的键，且入库的对比报告与这些汇总
数字相符。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from src.config import REPO_ROOT
from src.cta import compare as cc
from src.cta import pipeline as cp

PERIODS = ("2023-12", "2024", "2025", "2026-01~11")
PERIOD_NAV = (0.95, 1.20, 0.90, 1.10)  # 各区间净值倍数（随实验序号上浮 0.01）
PERIOD_DAYS = (31, 366, 365, 334)
BTC_NAV = (0.20, 1.20, 0.80, 1.30)  # BTC 买入持有的分年度倍数
EXP_E_NAV = {2023: 0.955, 2024: 0.856, 2025: 1.284, 2026: 1.156}
WINDOW = {
    "panel_start": "2022-11-01T00:00:00+00:00", "panel_end": "2026-11-30T23:00:00+00:00",
    "oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00",
    "n_hours": 26304, "n_days": 1096, "n_months": 36, "n_pool_symbols": 59, "n_pool_rows_outside_judge_mask": 8,
    "n_months_pool_differs_from_judge_mask": 8,
}


def _product(values) -> float:
    out = 1.0
    for value in values:
        out *= value
    return out


def _perf(x: int, cost_index: int | None = None) -> dict:
    """一场 CTA 第 ``x`` 号实验的绩效；``cost_index`` 给出时是第几档成本（1 = 基准 0.08%）。"""
    if cost_index is None:
        cost_index = 1
    return {
        "n_days": 1096,
        "total_return": _product(value + 0.01 * x for value in PERIOD_NAV) - 1.0,
        "ann_return": round(0.03 * x + 0.005 * (1 - cost_index), 6),
        "ann_vol": round(0.10 + 0.01 * x, 6),
        "sharpe": round(0.30 * x + 0.04 * (1 - cost_index), 6),
        "sortino": round(0.40 * x, 6),
        "max_drawdown": round(-0.05 * x - 0.005 * cost_index + 0.005, 6),
        "max_drawdown_hourly": round(-0.06 * x, 6),
        "calmar": round((0.03 * x + 0.005 * (1 - cost_index)) / (0.05 * x + 0.005 * cost_index - 0.005), 6),
        "win_rate": 0.5,
        "realized_btc_beta": round(0.05 * x, 6),
        "btc_daily_return_correlation": round(0.10 * x, 6),
        "n_btc_days": 1000,
    }


def fake_cta_summary(run: cc.CtaRun, index: int) -> dict:
    """第 ``index`` 场 CTA 的假汇总（结构见 ``pipeline.build_summary``）；数字是实验序号的确定函数 ``x = index + 1``。"""
    x = index + 1
    long_only = run.run_id == "p4_cta_long_only"
    navs = [round(value + 0.01 * x, 6) for value in PERIOD_NAV]
    symbols = [f"S{i:02d}/USDT:USDT" for i in range(10)]
    if index == 1:  # Run 2 的前 10 名里多了一个别的合约：核对并集与“未上榜显示 -”
        symbols[-1] = "S10/USDT:USDT"
    return {
        "run_id": run.run_id,
        "run_name": run.run_id,
        "created_at": "2026-12-11T08:00:00+00:00",
        "smoke": False,
        "data": {"smoke": False, "source": "fake", "n_rows": 1, "n_symbols": 1, "start": "2022-11-01T00:00:00+00:00",
                 "end": "2026-11-30T23:00:00+00:00"},
        "window": dict(WINDOW),
        "config_line": "4H · Top 10 · 多空 · 吊灯 3×ATR · 防拥挤关",
        "cost": {"fee_one_way": 0.0008, "stress_levels": [0.0005, 0.0008, 0.001, 0.0015], "all_levels": [0.0005, 0.0008, 0.001, 0.0015]},
        "metrics": _perf(x),
        "stress": [{"cost_one_way": cost, **_perf(x, c), "n_trades": 100 * x} for c, cost in enumerate(cc.STRESS_COSTS)],
        "trades": {
            "n_trades": 100 * x, "n_open_end": x, "win_rate": round(0.30 + 0.05 * x, 6), "avg_win": 0.02, "avg_loss": -0.01,
            "profit_factor": round(1.2 + 0.1 * x, 6), "expectancy": 0.001, "avg_holding_hours": float(50 + 10 * x),
            "median_holding_hours": 40.0, "max_holding_hours": 300.0, "n_exit_stop": 60 * x, "n_exit_decay": 35 * x, "n_exit_stale": 5 * x,
            "exit_share_stop": 0.6, "exit_share_decay": 0.35, "exit_share_stale": 0.05,
            "one_way_notional_multiple": round(11.7 * x, 6), "monthly_one_way_turnover": round(11.7 * x / 36, 6),
            "daily_one_way_turnover": round(11.7 * x / 1096, 6), "avg_weight": 0.12, "n_crowd_halved": 0, "n_expired_opens": 0,
            "max_alloc_gross_leverage": 1.5, "max_mtm_gross_leverage": 1.6, "avg_gross_leverage": 0.9, "avg_n_positions": 4.0,
            "time_in_market": 0.98, "sum_price_pnl": 0.03, "sum_fees": 0.05, "sum_funding_pnl": -0.01, "sum_net_pnl": -0.03,
            "open_net_pnl_end": 0.004,
        },
        "legs": {
            "long": {"n_trades": 100 * x if long_only else 60 * x, "n_open_end": 0, "sum_price_pnl": round(0.05 * x, 6),
                     "sum_funding_pnl": round(-0.01 * x, 6), "sum_fees": 0.005, "sum_net_pnl": round(0.035 * x, 6), "win_rate": 0.4,
                     "avg_holding_hours": 60.0, "avg_weight": 0.12, "n_exit_stop": 36 * x, "n_exit_decay": 20 * x, "n_exit_stale": 4 * x},
            "short": {"n_trades": 0 if long_only else 40 * x, "n_open_end": 0, "sum_price_pnl": 0.0 if long_only else round(-0.02 * x, 6),
                      "sum_funding_pnl": 0.0 if long_only else round(0.01 * x, 6), "sum_fees": 0.0, "sum_net_pnl": 0.0,
                      "win_rate": None if long_only else 0.35, "avg_holding_hours": None if long_only else 40.0, "avg_weight": None,
                      "n_exit_stop": 0, "n_exit_decay": 0, "n_exit_stale": 0},
        },
        "yearly": [
            {"period": period, "year": int(period[:4]), "n_days": days, "nav": nav, "start_date": f"{period[:4]}-01-01",
             "end_date": f"{period[:4]}-12-31"}
            for period, days, nav in zip(PERIODS, PERIOD_DAYS, navs, strict=True)
        ],
        "symbols": [
            {"symbol": symbol, "n_trades": 30 - i + x, "n_long": 20, "n_short": 10, "n_exit_stop": 10, "n_exit_decay": 10,
             "sum_price_pnl": 0.01, "sum_funding_pnl": -0.001, "sum_fees": 0.002, "sum_net_pnl": round(0.001 * (x + 1) - 0.0001 * i, 6),
             "win_rate": 0.4, "avg_holding_hours": 60.0, "avg_weight": 0.12}
            for i, symbol in enumerate(symbols)
        ],
        "pools": [{"month_start": "2023-12-01T00:00:00+00:00", "symbols": symbols, "adv_usd": [1e9] * 10, "in_judge_mask": [True] * 10}],
        "btc_buy_and_hold": {
            "stress": [
                {"cost_one_way": cost, "n_days": 1096, "total_return": round(_product(BTC_NAV) - 1.0 - 0.001 * c, 6),
                 "ann_return": 0.35 - 0.001 * c, "ann_vol": 0.55, "sharpe": round(0.6 - 0.02 * c, 6), "sortino": 0.8,
                 "max_drawdown": -0.30, "max_drawdown_hourly": -0.31, "calmar": 1.1, "win_rate": 0.55,
                 "realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0,
                 "sum_funding_pnl": -0.12, "sum_fees": 0.0016 + 0.001 * c}
                for c, cost in enumerate(cc.STRESS_COSTS)
            ],
            "yearly": [{"period": period, "year": int(period[:4]), "n_days": days, "nav": nav, "start_date": "", "end_date": ""}
                       for period, days, nav in zip(PERIODS, PERIOD_DAYS, BTC_NAV, strict=True)],
        },
        "acceptance": {"sharpe_ge_1.5": x == 5, "max_drawdown_within_20pct": True, "stage2_reference_sharpe_ge_1.0": x == 5,
                       "passed": x == 5},
        "gates": {"gate_3": x == 5},
        "elapsed_sec": 60.0 * x,
    }


def fake_exp_e_summary() -> dict:
    """Exp E 的假汇总（结构见 ``pipeline.build_summary`` 的阶段一版本）：生成于报告新增 realized_btc_beta 之前，所以没有 beta。"""
    results = {}
    for j, offset in enumerate((0, 12)):
        y = j + 1
        results[f"offset_{offset}"] = {
            "metrics": {
                "oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-29T00:00:00+00:00", "n_oos_rows": 61848,
                "n_valid_rows": 61847, "n_cross_sections": 1095, "universe_size_median": 57.0, "mean_rank_ic": 0.1014,
                "std_rank_ic": 0.19, "icir": 0.53, "icir_annualized": 16.6, "ic_t_stat": 17.7, "ic_positive_rate": 0.706,
                "net_rank_ic": 0.094, "net_ic": {"ic_t_stat": 16.39, "ic_positive_rate": 0.686}, "quantile_ann_return": [0.0] * 5,
                "quantile_mean_excess": [0.0] * 5, "quantile_excess_t_stat": [0.0] * 5, "quantile_monotonic": False,
                "long_short_spread_ann_return": -0.1, "long_short_spread_sharpe": -0.5, "net_quantile_ann_return": [0.0] * 5,
                "net_quantile_mean_excess": [0.0] * 5, "net_quantile_excess_t_stat": [0.0] * 5, "net_quantile_monotonic": False,
                "net_long_short_spread_ann_return": -0.5, "net_long_short_spread_sharpe": -1.0, "n_ledger_periods": 1096,
                "n_cross_sections_total": 1095, "n_no_rebalance": 0, "no_rebalance_timestamps": [], "avg_turnover": 0.33 * y,
                "daily_turnover": round(0.32 * y, 6), "sum_gross_ret": 0.5, "sum_funding_ret": 0.8, "sum_cost_ret": -0.2,
                "break_even_cost_one_way": 0.002,
                "legs": {
                    "long": {"n_positions": 10949, "sum_price_pnl": round(0.25 * y, 6), "sum_funding_paid": 0.07,
                             "avg_period_return": 0.0, "avg_period_funding": 0.0},
                    "short": {"n_positions": 10950, "sum_price_pnl": round(1.25 * y, 6), "sum_funding_paid": 0.75,
                              "avg_period_return": 0.0, "avg_period_funding": 0.0},
                },
                "price_only": {"ann_return": 0.5, "ann_vol": 0.4, "sharpe": 1.3, "sortino": 1.5, "max_drawdown": -0.4,
                               "calmar": 1.2, "win_rate": 0.5, "n_periods": 1096},
                "after_funding": {"ann_return": 0.17, "ann_vol": 0.4, "sharpe": 0.6, "sortino": 0.7, "max_drawdown": -0.4,
                                  "calmar": 0.4, "win_rate": 0.5, "n_periods": 1096},
                "total_return": round(0.2 * y, 6), "ann_return": round(0.06 * y, 6), "ann_vol": 0.36,
                "sharpe": round(0.30 + 0.05 * y, 6), "sortino": 0.5, "max_drawdown": round(-0.47 + 0.01 * y, 6),
                "calmar": 0.14, "win_rate": 0.5, "acceptance": {},
            },
            "yearly": [
                {"year": year, "n_periods": days, "price_only_nav": 1.0, "after_funding_nav": 1.0,
                 "net_nav": round(EXP_E_NAV[year] + 0.01 * y, 6), "sum_price_pnl": 0.0, "sum_funding_paid": 0.0, "sum_cost": 0.0}
                for year, days in zip((2023, 2024, 2025, 2026), PERIOD_DAYS, strict=True)
            ],
            "stress": [
                {"cost_one_way": cost, "n_periods": 1096, "ann_return": round(0.06 * y + 0.004 * (1 - c), 6), "ann_vol": 0.36,
                 "sharpe": round(0.30 + 0.05 * y + 0.02 * (1 - c), 6), "sortino": 0.6, "max_drawdown": round(-0.47 + 0.01 * y - 0.01 * c, 6),
                 "calmar": 0.14, "win_rate": 0.5, "avg_turnover": 0.33 * y, "total_return": 0.2 * y}
                for c, cost in enumerate(cc.STRESS_COSTS)
            ],
            "folds": [], "fold_rank_ic": {}, "fold_net_rank_ic": {}, "feature_importance": [], "n_samples": 1, "elapsed_sec": 1.0,
        }
    return {
        "run_id": cc.EXP_E_RUN_ID, "run_name": cc.EXP_E_RUN_ID, "created_at": "2026-12-10T09:08:43+00:00", "smoke": False,
        "data": {"source": "fake", "n_rows": 1, "n_symbols": 1, "start": "2022-11-01T00:00:00+00:00", "end": "2026-11-30T23:00:00+00:00"},
        "freq_hours": 24, "target_mode": "net_funding", "oos_offsets_hours": [0, 12], "trend_daily_return_correlation": 0.3596,
        "results": results,
        "acceptance": {"rank_ic_ge_0.025_all_offsets": True, "quantile_monotonic_all_offsets": False, "sharpe_ge_1.5_all_offsets": False,
                       "max_drawdown_within_20pct_all_offsets": False, "positive_sharpe_all_offsets": True, "trend_consistent": True,
                       "passed": False},
        "gates": {"gate_2": False, "gate_3": False},
    }


def write_reports(root: Path, *, tune: Callable[[cc.CtaRun, dict], None] | None = None) -> Path:
    """在 ``root/reports/<run_id>/`` 下写出三场 CTA 与 Exp E 的 ``summary.json``。"""
    for index, run in enumerate(cc.CTA_RUNS):
        summary = fake_cta_summary(run, index)
        if tune is not None:
            tune(run, summary)
        folder = root / "reports" / run.run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    folder = root / "reports" / cc.EXP_E_RUN_ID
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(fake_exp_e_summary()), encoding="utf-8")
    return root / "reports"


def md_rows(markdown: str, title: str) -> list[list[str]]:
    """标题为 ``title`` 的二级小节里第一张表：``[表头, *数据行]``。"""
    lines = markdown.split("\n")
    rows = []
    for line in lines[lines.index(f"## {title}") + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[:1] + rows[2:]


def build(tmp_path: Path, **kwargs) -> dict:
    return cc.build_cta_comparison(write_reports(tmp_path), **kwargs)


# --------------------------------------------------------------------------------------
# 六张对比表
# --------------------------------------------------------------------------------------
def test_main_table_lists_every_experiment_with_its_own_conventions(tmp_path):
    report = build(tmp_path, gate_1="passed", gate_1_note="uv run pytest -q → 全部通过")
    rows = md_rows(cc.comparison_markdown(report), "样本外表现（基准成本档：单边 0.08% + 真实资金费率）")
    assert rows[0] == ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "realized BTC beta", "BTC 日收益相关系数"]
    assert [row[0] for row in rows[1:]] == ["P4-Run1", "P4-Run2", "P4-Run3", "BTC 买入持有", "Exp E（相位 0）", "Exp E（相位 12）"]
    for index in range(3):
        perf = _perf(index + 1)
        assert rows[1 + index] == [
            f"P4-Run{index + 1}", f"{perf['total_return']:.2%}", f"{perf['ann_return']:.2%}", f"{perf['ann_vol']:.2%}", f"{perf['sharpe']:.2f}",
            f"{perf['calmar']:.2f}", f"{perf['max_drawdown']:.2%}", f"{perf['realized_btc_beta']:.2f}", f"{perf['btc_daily_return_correlation']:.2f}",
        ]
    btc = report["btc_buy_and_hold"]["stress"][0.0008]
    assert rows[4] == ["BTC 买入持有", f"{btc['total_return']:.2%}", "34.90%", "55.00%", "0.58", "1.10", "-30.00%", "-", "-"]
    assert rows[5] == ["Exp E（相位 0）", "20.00%", "6.00%", "36.00%", "0.35", "0.14", "-46.00%", "-", "-"]
    assert rows[6] == ["Exp E（相位 12）", "40.00%", "12.00%", "36.00%", "0.40", "0.14", "-45.00%", "-", "-"]  # 没有 beta：不读明细时显示 -
    assert report["gate_1"] == {"status": "passed", "note": "uv run pytest -q → 全部通过"}
    assert report["btc_buy_and_hold"]["source_run"] == "p4_cta_long_short"
    assert report["btc_buy_and_hold"]["stress"] == report["cta_runs"][2]["btc_buy_and_hold"]["stress"]


def test_stress_table_shows_sharpe_drawdown_and_return_per_cost_level(tmp_path):
    rows = md_rows(cc.comparison_markdown(build(tmp_path)), "成本压力测试（净夏普 / 最大回撤 / 净年化，各档均已扣除真实资金费率）")
    assert rows[0] == ["实验", "0.05%", "0.08%", "0.10%", "0.15%"]
    assert rows[1] == ["P4-Run1", "0.34 / -4.50% / 3.50%", "0.30 / -5.00% / 3.00%", "0.26 / -5.50% / 2.50%", "0.22 / -6.00% / 2.00%"]
    assert rows[2] == ["P4-Run2", "0.64 / -9.50% / 6.50%", "0.60 / -10.00% / 6.00%", "0.56 / -10.50% / 5.50%", "0.52 / -11.00% / 5.00%"]
    assert rows[4] == ["BTC 买入持有", "0.60 / -30.00% / 35.00%", "0.58 / -30.00% / 34.90%", "0.56 / -30.00% / 34.80%", "0.54 / -30.00% / 34.70%"]
    assert rows[5] == ["Exp E（相位 0）", "0.37 / -46.00% / 6.40%", "0.35 / -47.00% / 6.00%", "0.33 / -48.00% / 5.60%", "0.31 / -49.00% / 5.20%"]


def test_trade_statistics_table(tmp_path):
    report = build(tmp_path)
    rows = md_rows(cc.comparison_markdown(report), "交易统计（基准成本档）")
    assert rows[0][1:] == ["已平仓笔数", "单边成交额倍数", "月均单边换手", "胜率", "盈亏比", "平均持仓小时", "止损出场占比", "趋势衰减出场占比", "缺线强平占比"]
    assert rows[1] == ["P4-Run1", "100", "11.70x", "32.50%", "35.00%", "1.30", "60.0", "60.00%", "35.00%", "5.00%"]
    assert rows[2] == ["P4-Run2", "200", "23.40x", "65.00%", "40.00%", "1.40", "70.0", "60.00%", "35.00%", "5.00%"]
    assert rows[3] == ["P4-Run3", "300", "35.10x", "97.50%", "45.00%", "1.50", "80.0", "60.00%", "35.00%", "5.00%"]
    assert rows[4] == ["BTC 买入持有", "1（持有到底）", "1.00x", f"{1 / 36:.2%}", "0.00%", "-", "26304", "-", "-", "-"]  # 假数据里 BTC 亏损
    assert rows[5] == ["Exp E（相位 0）", "—（每日调仓组合）", "-", "-", "-", "-", "24", "-", "-", "-"]
    assert "其日均换手为 32.00% / 64.00%" in cc.comparison_markdown(report)


def test_leg_table_separates_long_and_short_legs(tmp_path):
    rows = md_rows(cc.comparison_markdown(build(tmp_path)), "多空分腿（基准成本档，初始净值单位；资金费率收支 + 为收入）")
    assert rows[0] == ["实验", "多头笔数", "多头累计价格 PnL", "多头累计资金费率收支", "多头胜率", "空头笔数", "空头累计价格 PnL", "空头累计资金费率收支", "空头胜率"]
    assert rows[1] == ["P4-Run1", "60", "5.00%", "-1.00%", "40.00%", "40", "-2.00%", "1.00%", "35.00%"]
    assert rows[2] == ["P4-Run2", "200", "10.00%", "-2.00%", "40.00%", "0", "0.00%", "0.00%", "-"]  # 纯多头：空头一行全为 0
    assert rows[4] == ["Exp E（相位 0）", "10,949", "25.00%", "-7.00%", "-", "10,950", "125.00%", "-75.00%", "-"]  # 付息 > 0 换算成收入 > 0


def test_yearly_table_covers_the_four_periods_and_the_total(tmp_path):
    rows = md_rows(cc.comparison_markdown(build(tmp_path)), "分年度净值倍数（基准成本档）")
    assert rows[0] == ["实验", *PERIODS, "全期"]
    assert rows[1] == ["P4-Run1", "0.9600x", "1.2100x", "0.9100x", "1.1100x", f"{_product(v + 0.01 for v in PERIOD_NAV):.4f}x"]
    assert rows[3] == ["P4-Run3", "0.9800x", "1.2300x", "0.9300x", "1.1300x", f"{_product(v + 0.03 for v in PERIOD_NAV):.4f}x"]
    assert rows[4] == ["BTC 买入持有", "0.2000x", "1.2000x", "0.8000x", "1.3000x", f"{_product(BTC_NAV):.4f}x"]
    assert rows[5] == ["Exp E（相位 0）", "0.9650x", "0.8660x", "1.2940x", "1.1660x", f"{_product(v + 0.01 for v in EXP_E_NAV.values()):.4f}x"]


def test_symbol_contribution_table_unions_the_runs_and_marks_unlisted(tmp_path):
    rows = md_rows(cc.comparison_markdown(build(tmp_path)), "逐币贡献（各场交易最频繁的前 10 个合约的并集，基准成本档）")
    assert rows[0] == ["合约", "P4-Run1 交易次数", "P4-Run1 累计净损益", "P4-Run2 交易次数", "P4-Run2 累计净损益", "P4-Run3 交易次数", "P4-Run3 累计净损益"]
    assert [row[0] for row in rows[1:]] == [f"S{i:02d}" for i in range(10)] + ["S10"]  # 按三场合计交易次数降序
    assert rows[1] == ["S00", "31", "0.20%", "32", "0.30%", "33", "0.40%"]
    assert rows[10] == ["S09", "22", "0.11%", "-", "-", "24", "0.31%"]  # Run 2 的前 10 名里没有 S09
    assert rows[11] == ["S10", "-", "-", "23", "0.21%", "-", "-"]
    report = build(tmp_path)
    del report["cta_runs"][1]["symbols"][0]  # Run 2 的榜首不再是 S00：合计后 S01 排第一
    assert md_rows(cc.comparison_markdown(report), "逐币贡献（各场交易最频繁的前 10 个合约的并集，基准成本档）")[1] == ["S01", "30", "0.19%", "31", "0.29%", "32", "0.39%"]
    del report["cta_runs"][0]["symbols"][0]
    rows = md_rows(cc.comparison_markdown(report), "逐币贡献（各场交易最频繁的前 10 个合约的并集，基准成本档）")
    assert [row[0] for row in rows[1:]] == [f"S{i:02d}" for i in range(1, 10)] + ["S00", "S10"]  # 只剩 Run3 榜上的 S00 排到后面
    assert rows[-2] == ["S00", "-", "-", "-", "-", "33", "0.40%"]


# --------------------------------------------------------------------------------------
# 实验矩阵、Gate、Exp E 补算与拒绝条件
# --------------------------------------------------------------------------------------
def test_matrix_table_and_gates(tmp_path):
    report = build(tmp_path, gate_1="failed", gate_1_note="x")
    rows = md_rows(cc.comparison_markdown(report), "实验矩阵")
    assert rows[0] == ["实验", "run_id", "关键设置", "Gate 3"]
    assert [row[0] for row in rows[1:]] == ["P4-Run1", "P4-Run2", "P4-Run3", "Exp E"]
    assert [row[1] for row in rows[1:]] == ["`p4_cta_long_short`", "`p4_cta_long_only`", "`p4_cta_ls_fguard`", "`p1v2_expE_net_24h_ema`"]
    assert [row[2] for row in rows[1:4]] == [run.change for run in cc.CTA_RUNS]
    assert rows[1][3] == "未通过" and rows[3][3] == "未通过" and rows[4][3] == "未通过"
    assert rows[4][0] == "Exp E" and "不重跑" in rows[4][2]
    markdown = cc.comparison_markdown(report)
    assert "Gate 1（防泄露与账务单元测试全绿）：**未通过**（failed；x）" in markdown
    assert "## 口径说明" in markdown and "n_pool_rows_outside_judge_mask" in markdown
    assert not any(cc.MARK in line for line in markdown.split("\n") if line.startswith("|"))  # 不读本地明细：表里没有带 † 的数值


def test_exp_e_exposure_is_supplemented_from_outputs_and_marked(tmp_path, monkeypatch):
    calls = []

    def fake_supplement(folder: Path, freq_hours: int, btc_open) -> dict:
        calls.append((folder, freq_hours))
        return {"realized_btc_beta": -0.078 if folder.name == "offset_0" else -0.090, "btc_daily_return_correlation": 0.02,
                "n_btc_days": 900}

    monkeypatch.setattr(cc, "supplement_exposure", fake_supplement)
    monkeypatch.setattr(cc, "_btc_open", lambda panel_dir, start, end: object())
    outputs, panel = tmp_path / "outputs", tmp_path / "panel"
    report = cc.build_cta_comparison(write_reports(tmp_path), outputs_dir=outputs, panel_dir=panel)
    first, second = report["exp_e"]["offsets"]
    assert first["exposure"]["realized_btc_beta"] == -0.078 and second["exposure"]["realized_btc_beta"] == -0.090
    assert first["supplemented_from_outputs"] == second["supplemented_from_outputs"] == [
        "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days"
    ]
    assert calls == [(outputs / cc.EXP_E_RUN_ID / "offset_0", 24), (outputs / cc.EXP_E_RUN_ID / "offset_12", 24)]
    rows = md_rows(cc.comparison_markdown(report), "样本外表现（基准成本档：单边 0.08% + 真实资金费率）")
    assert rows[5][-2:] == [f"-0.08{cc.MARK}", f"0.02{cc.MARK}"] and rows[6][-2:] == [f"-0.09{cc.MARK}", f"0.02{cc.MARK}"]
    assert rows[1][-2:] == ["0.05", "0.10"] and rows[4][-2:] == ["-", "-"]  # CTA 的 beta 本来就在汇总里，BTC 参照不报


def test_exp_e_exposure_stays_blank_when_the_panel_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "_btc_open", lambda panel_dir, start, end: None)
    report = cc.build_cta_comparison(write_reports(tmp_path), outputs_dir=tmp_path / "outputs", panel_dir=tmp_path / "panel")
    assert all(row["exposure"] == {name: None for name in ("realized_btc_beta", "btc_daily_return_correlation", "n_btc_days")}
               for row in report["exp_e"]["offsets"])
    assert all(row["supplemented_from_outputs"] == [] for row in report["exp_e"]["offsets"])


def test_refuses_smoke_summaries_missing_files_and_mismatched_windows(tmp_path):
    reports = write_reports(tmp_path, tune=lambda run, summary: summary.update(smoke=run is cc.CTA_RUNS[0]))
    with pytest.raises(ValueError, match="冒烟测试"):
        cc.build_cta_comparison(reports)
    reports = write_reports(tmp_path, tune=lambda run, summary: summary["window"].update(n_days=1095) if run is cc.CTA_RUNS[2] else None)
    with pytest.raises(ValueError, match="样本外窗口不一致"):
        cc.build_cta_comparison(reports)
    reports = write_reports(tmp_path)
    (reports / cc.CTA_RUNS[2].run_id / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="p4_cta_ls_fguard"):
        cc.build_cta_comparison(reports)
    with pytest.raises(FileNotFoundError, match="p1v2_expE_net_24h_ema"):
        cc.load_exp_e(reports / "nowhere")
    with pytest.raises(ValueError, match="gate_1"):
        cc.build_cta_comparison(write_reports(tmp_path), gate_1="maybe")
    assert cc.load_cta_run(cc.CTA_RUNS[0], write_reports(tmp_path))["gate_3"] is False


def test_cli_writes_the_report(tmp_path):
    reports = write_reports(tmp_path)
    out_dir = tmp_path / "comparison"
    note = "uv run pytest -q → 全部通过"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "compare_cta.py"),
            "--reports-dir", str(reports), "--no-outputs", "--out-dir", str(out_dir),
            "--gate1", "passed", "--gate1-note", note,
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {p.name for p in out_dir.iterdir()} == set(cc.REPORT_FILES)
    assert f"Gate 1（防泄露与账务单元测试全绿）：**通过**（passed；{note}）" in (out_dir / "comparison.md").read_text(
        encoding="utf-8"
    )
    stored = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    assert [run["label"] for run in stored["cta_runs"]] == ["P4-Run1", "P4-Run2", "P4-Run3"]
    assert stored["btc_buy_and_hold"]["stress"]["0.0008"]["sharpe"] == pytest.approx(0.58)  # JSON 里的成本档键是字符串
    assert stored["exp_e"]["offsets"][0]["stress"]["0.0008"]["sharpe"] == pytest.approx(0.35)
    refused = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "compare_cta.py"), "--reports-dir", str(reports), "--gate1", "maybe"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    assert refused.returncode != 0 and "invalid choice" in refused.stderr


# --------------------------------------------------------------------------------------
# 入库汇总与入库报告
# --------------------------------------------------------------------------------------
def test_committed_reports_cover_the_whole_matrix():
    """入库的三场 CTA 汇总覆盖规格书第 4 节的矩阵，窗口与规则开关和锁定配置一致。"""
    report = cc.build_cta_comparison(REPO_ROOT / "reports")
    runs = report["cta_runs"]
    assert [run["run_id"] for run in runs] == [run.run_id for run in cc.CTA_RUNS]
    assert (report["window"]["oos_start"], report["window"]["oos_end"]) == ("2023-12-01T00:00:00+00:00", "2026-11-30T23:00:00+00:00")
    assert (report["window"]["n_days"], report["window"]["n_months"]) == (1096, 36)
    assert [run["config_line"] for run in runs] == [
        "4H · Top 10 · 多空 · 吊灯 3×ATR · 防拥挤关", "4H · Top 10 · 纯多头 · 吊灯 3×ATR · 防拥挤关", "4H · Top 10 · 多空 · 吊灯 3×ATR · 防拥挤开（×0.5）",
    ]
    assert runs[1]["legs"]["short"]["n_trades"] == 0 and runs[0]["legs"]["short"]["n_trades"] > 0
    assert all(run["window"]["n_pool_rows_outside_judge_mask"] == runs[0]["window"]["n_pool_rows_outside_judge_mask"] for run in runs)
    assert [row["period"] for row in runs[0]["yearly"]] == list(PERIODS)
    assert [row["offset_hours"] for row in report["exp_e"]["offsets"]] == [0, 12]
    assert (report["exp_e"]["gate_2"], report["exp_e"]["gate_3"]) == (False, False)


def test_fake_summaries_only_use_keys_that_real_runs_write(tmp_path):
    """假汇总各层的键都必须是真实运行汇总里确有的键（否则按假汇总写出的排版代码会在真实数据上缺键）。"""
    real = json.loads((REPO_ROOT / "reports" / cc.CTA_RUNS[0].run_id / "summary.json").read_text(encoding="utf-8"))
    fake = fake_cta_summary(cc.CTA_RUNS[0], 0)
    assert fake.keys() <= real.keys() and fake["window"].keys() <= real["window"].keys()
    assert fake["metrics"].keys() <= real["metrics"].keys() and fake["trades"].keys() <= real["trades"].keys()
    for side in ("long", "short"):
        assert fake["legs"][side].keys() <= real["legs"][side].keys()
    for name, rows in (("stress", real["stress"]), ("yearly", real["yearly"]), ("symbols", real["symbols"]),
                       ("btc", real["btc_buy_and_hold"]["stress"]), ("btc_yearly", real["btc_buy_and_hold"]["yearly"])):
        fake_rows = {"stress": fake["stress"], "yearly": fake["yearly"], "symbols": fake["symbols"],
                     "btc": fake["btc_buy_and_hold"]["stress"], "btc_yearly": fake["btc_buy_and_hold"]["yearly"]}[name]
        assert fake_rows[0].keys() <= rows[0].keys(), name
    assert fake["acceptance"].keys() <= real["acceptance"].keys() and fake["btc_buy_and_hold"].keys() <= real["btc_buy_and_hold"].keys()
    assert set(fake["trades"]) == set(cp.TRADE_KEYS) and set(fake["metrics"]) == set(cp.PERFORMANCE_KEYS)
    real_e = json.loads((REPO_ROOT / "reports" / cc.EXP_E_RUN_ID / "summary.json").read_text(encoding="utf-8"))
    fake_e = fake_exp_e_summary()
    assert fake_e.keys() <= real_e.keys()
    for key in ("offset_0", "offset_12"):
        entry = real_e["results"][key]
        assert fake_e["results"][key].keys() <= entry.keys()
        assert fake_e["results"][key]["metrics"].keys() <= entry["metrics"].keys()
        assert fake_e["results"][key]["stress"][0].keys() <= entry["stress"][0].keys()
        assert fake_e["results"][key]["yearly"][0].keys() <= entry["yearly"][0].keys()
    assert set(cc.PERFORMANCE_KEYS) == set(cp.PERFORMANCE_KEYS)


def test_committed_report_matches_the_committed_summaries():
    """入库的阶段四对比报告覆盖规格里的全部对象，且与入库的运行汇总数字相符。"""
    report = cc.build_cta_comparison(REPO_ROOT / "reports")  # 不读本地明细：带 † 的数值不在这里复算
    stored = json.loads((REPO_ROOT / cc.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert [run["run_id"] for run in stored["cta_runs"]] == [run.run_id for run in cc.CTA_RUNS]
    for fresh, saved in zip(report["cta_runs"], stored["cta_runs"], strict=True):
        for field in ("config_line", "metrics", "trades", "legs", "yearly", "symbols", "acceptance", "gate_3", "window"):
            assert fresh[field] == saved[field], (fresh["run_id"], field)
        assert {str(cost): row for cost, row in fresh["stress"].items()} == saved["stress"]
        assert fresh["summary_path"].endswith(saved["summary_path"].split("reports")[-1])
    assert stored["btc_buy_and_hold"]["yearly"] == report["cta_runs"][0]["btc_buy_and_hold"]["yearly"]
    assert {str(cost): row for cost, row in report["cta_runs"][0]["btc_buy_and_hold"]["stress"].items()} == stored["btc_buy_and_hold"]["stress"]
    for fresh, saved in zip(report["exp_e"]["offsets"], stored["exp_e"]["offsets"], strict=True):
        for field in ("ann_return", "ann_vol", "sharpe", "calmar", "max_drawdown", "total_return", "daily_turnover", "yearly", "legs"):
            assert fresh[field] == saved[field], (fresh["offset_hours"], field)
        assert {str(cost): row for cost, row in fresh["stress"].items()} == saved["stress"]
        assert saved["exposure"]["realized_btc_beta"] is not None
        assert saved["exposure"]["btc_daily_return_correlation"] is not None
        assert saved["supplemented_from_outputs"] == ["realized_btc_beta", "btc_daily_return_correlation", "n_btc_days"]
    # Exp E 的 beta 与阶段三对比矩阵里同一口径的补算值一致（同一个裁判层函数、同一份本地明细）
    phase3 = json.loads((REPO_ROOT / "reports" / "phase3_v2_ablation" / "comparison.json").read_text(encoding="utf-8"))
    exp_e = next(exp for exp in phase3["experiments"] if exp["run_id"] == cc.EXP_E_RUN_ID)
    for offset, row in zip((0, 12), stored["exp_e"]["offsets"], strict=True):
        assert row["exposure"]["realized_btc_beta"] == pytest.approx(exp_e["phases"][f"offset_{offset}"]["realized_btc_beta"], rel=1e-9)
    markdown = (REPO_ROOT / cc.OUT_DIR / "comparison.md").read_text(encoding="utf-8")
    for title in ("实验矩阵", "样本外表现", "成本压力测试", "交易统计", "多空分腿", "分年度净值倍数", "逐币贡献", "口径说明"):
        assert f"## {title}" in markdown, title
    assert markdown.count(cc.MARK) >= 4  # Exp E 两个相位的 beta 与相关系数都带 †
