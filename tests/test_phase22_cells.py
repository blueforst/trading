"""阶段二十二：全部格的运行库（``src/indep_ai/cells.py``）与入口 ``scripts/run_phase22_cells.py``。

格清单对登记的 ``docs/phase22_matrix.yaml``（78 格、无重复）、规则构造（资金档 / 最小名义 / 不豁免 / 执行档 / 共同基线的保守复核）、
受限成交统计、落盘三件套与「每格只跑一次」的拒绝覆盖；一条 slow 冒烟用例在合成面板上把 A 路径的 21 个格各跑一遍。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import polars as pl
import pytest
import yaml

import scripts.run_phase22_cells as entry
import test_phase18_order_review as T18
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex


@pytest.fixture(scope="module")
def matrix() -> dict:
    return ce.load_matrix(REPO_ROOT)


# ======================================================================================
# 一、格清单
# ======================================================================================
def test_all_cells_match_the_registered_matrix(matrix):
    cells = ce.all_cells(matrix)
    ids = [cell.id for cell in cells]
    assert len(cells) == 78 and len(set(ids)) == 78
    assert {path: sum(cell.path == path for cell in cells) for path in ("A", "B", "C", "D")} == {"A": 29, "B": 21, "C": 14, "D": 14}
    assert sum(cell.constrained for cell in cells) == 66 and sum(cell.identity for cell in cells) == 1 and sum(cell.strict for cell in cells) == 2
    for name in ("p22_a_g3f3_k1000_u5", "p22_a_g3f3_k1000_u10_strict", "p22_a_g3f3_k1000_cont", "p22_r1_db06_k1000_u5", "p22_b_g3f3", "p22_b_g2_k3000_u10",
                 "p22_c_t2_k2000_u5", "p22_d_g3f3_k1000_u10", "p22_x_g3f3_x4", "p22_r2_db06", "p22_x_t2_x6"):
        assert name in ids, name
    cell = ce.find_cell(matrix, "p22_a_g3f3_k1000_u5_strict")
    assert (cell.obj, cell.capital, cell.min_notional, cell.strict, cell.constrained) == ("G3F3-db06", 1000.0, 5.0, True, True)
    assert ce.find_cell(matrix, "p22_a_g3f3_k1000_cont").identity and not ce.find_cell(matrix, "p22_a_g3f3_k1000_cont").constrained
    assert ce.find_cell(matrix, "p22_b_g3f3").capital is None and not ce.find_cell(matrix, "p22_b_g3f3").constrained
    with pytest.raises(KeyError):
        ce.find_cell(matrix, "p22_a_g3f3_k1500_u7")  # 没有登记的资金档 / 最小名义


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default="")
    parser.add_argument("--path", default="")
    parser.add_argument("--constrained", action="store_true")
    return parser


def test_select_filters_by_path_and_constrained_flag(matrix):
    parser = _parser()
    picked = entry.select(matrix, parser.parse_args(["--path", "A", "--constrained"]))
    assert len(picked) == 24 and all(cell.path == "A" and cell.constrained for cell in picked)  # 18 + 2 不豁免 + P1 的 4
    picked = entry.select(matrix, parser.parse_args(["--cells", "p22_b_g3f3,p22_a_g3f3_k1000_u5"]))
    assert [cell.id for cell in picked] == ["p22_b_g3f3", "p22_a_g3f3_k1000_u5"]
    with pytest.raises(SystemExit):
        entry.select(matrix, parser.parse_args([]))  # 既没有 --cells 也没有 --path
    with pytest.raises(SystemExit, match="不在登记的格清单里"):
        entry.select(matrix, parser.parse_args(["--cells", "p22_a_g3f3_k1500_u7"]))


# ======================================================================================
# 二、规则构造
# ======================================================================================
def test_cell_rules_apply_capital_minimum_and_strict_mode(matrix):
    base = ce.object_rules(REPO_ROOT, matrix, "G3F3-db06")
    constrained = ce.cell_rules(base, ce.find_cell(matrix, "p22_a_g3f3_k2000_u10"))
    assert (constrained.initial_equity, constrained.min_notional, constrained.reduce_exempt, constrained.min_notional_strict) == (2000.0, 10.0, True, False)
    strict = ce.cell_rules(base, ce.find_cell(matrix, "p22_a_g3f3_k1000_u5_strict"))
    assert (strict.initial_equity, strict.min_notional, strict.reduce_exempt, strict.min_notional_strict) == (1000.0, 5.0, False, True)
    assert strict.phase22 and constrained.phase22 and not base.phase22
    identity = ce.cell_rules(base, ce.find_cell(matrix, "p22_a_g3f3_k1000_cont"))
    assert identity.initial_equity == 1000.0 and identity.min_notional == 0.0 and not identity.phase22
    swapped = ce.object_rules(REPO_ROOT, matrix, "G3F3-db06e4")
    assert ce.cell_rules(swapped, ce.find_cell(matrix, "p22_x_g3f3_x4")) == swapped  # 连续数量的补充格：规则原样
    for name in ("p22_b_g3f3", "p22_b_g3f3_k1000_u5", "p22_c_t2", "p22_d_g3f3"):
        with pytest.raises(NotImplementedError):
            ce.cell_rules(base, ce.find_cell(matrix, name))  # P0-C 的引擎尚未接入


def test_object_rules_apply_the_registered_tier_and_the_baseline_switches(matrix):
    g3f3 = ce.object_rules(REPO_ROOT, matrix, "G3F3-db06")
    assert (g3f3.entry_thresh, g3f3.exit_thresh, g3f3.rebalance_deadband) == (0.0030, 0.0006, 0.06)
    swapped = ce.object_rules(REPO_ROOT, matrix, "G3F3-db06e4")  # 2 × 2 互换：同一份预测 + T2-db06 的退出阈值
    assert (swapped.entry_thresh, swapped.exit_thresh, swapped.rebalance_deadband) == (0.0030, 0.0004, 0.06)
    t2 = ce.object_rules(REPO_ROOT, matrix, "T2-db06")
    assert (t2.exit_thresh, ce.object_rules(REPO_ROOT, matrix, "T2-db06e6").exit_thresh) == (0.0004, 0.0006)
    baseline = ce.object_rules(REPO_ROOT, matrix, "G2-0-new")
    assert baseline.order_review_conservative and baseline.deadband_post_scale and baseline.order_risk_review  # 统一 P0 四开关里的三个
    assert baseline.signal_mode == bt.CS_DEMEAN and baseline.weight_state_mode == bt.MTM and baseline.net_exposure_cap == 0.2
    for code in ("G3F3-db06", "T2-db06"):
        rules = ce.object_rules(REPO_ROOT, matrix, code)
        assert rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative
        assert rules.initial_equity == 1.0 and rules.max_gross_leverage == 1.0 and rules.max_single_weight == 0.15 and rules.net_exposure_cap == 0.2


# ======================================================================================
# 三、受限成交统计、落盘
# ======================================================================================
def test_position_rows_and_execution_stats_on_a_hand_example():
    start = dt.datetime(2021, 3, 1, tzinfo=dt.timezone.utc)
    dense = T18.make_dense(n=2, hours=72)  # 价格恒为 1：1 单位 = 1 U
    fills = pl.DataFrame(
        [(start, "S00/USDT:USDT", "open", 1.0, 12.0, 12.0, 0.0008, 0.0, 0.012, "open", 12.0, None),
         (start + dt.timedelta(hours=24), "S00/USDT:USDT", "resize", 1.0, -9.0, 3.0, 0.0008, 0.0, 0.003, "open", -9.0, None),
         (start, "S01/USDT:USDT", "open", 1.0, -30.0, -30.0, 0.0008, 0.0, -0.03, "open", -30.0, None)],
        schema={**bt.FILL_SCHEMA, "req_qty": pl.Float64, "exec_note": pl.String}, orient="row",
    )
    rows = ce.position_rows(dense, fills, 0, 71)
    assert rows[0][0][:24].tolist() == [12.0] * 24 and rows[0][0][24:].tolist() == [3.0] * 48  # 第 24 小时的减仓之后留下 3 U 的残仓
    assert set(rows[0][1].tolist()) == {1.0} and rows[1][0].tolist() == [-30.0] * 72 and list(rows) == [0, 1]
    events = pl.DataFrame(
        [(1, start, "S01/USDT:USDT", "open", "new", "rejected", "min_notional", 4.0, 0.0, 1.0, 1.0, 4.0, 0.0, False)],
        schema=ex.EXECUTION_EVENT_SCHEMA, orient="row",
    )
    counts = dict.fromkeys(ex.EXECUTION_COUNT_KEYS, 0.0)
    counts["n_rejected_min_notional"] = 1.0
    stats = ce.execution_stats(dense, pl.DataFrame({"equity": [1000.0] * 72}), fills, events, counts, min_notional=5.0, margin_simulated=False, start_hour=0, end_hour=71)
    assert stats["n_orders_requested"] == 4 and stats["fills"]["count"] == 3 and stats["rejected"]["count"] == 1
    assert stats["rejected"]["notional"] == 4.0 and stats["rejected"]["share_of_requested"] == pytest.approx(4.0 / 55.0)
    assert stats["rejected"]["by_kind"] == {"open": {"count": 1, "notional": 4.0}} and stats["rounded"] == {"count": 0, "rounded_notional_lost": 0.0, "by_kind": {}}
    assert stats["residual"] == {"hours": 48, "episodes": 1, "max_run_hours": 48, "max_notional": 3.0}
    assert stats["margin_rejected"] is None and stats["effective"]["gross_mean"] == pytest.approx((42.0 * 24 + 33.0 * 48) / 72 / 1000.0)
    assert stats["order_notional"] == {"p10": pytest.approx(5.5), "p50": pytest.approx(10.5), "p90": pytest.approx(24.6)}  # 请求名义 [4, 9, 12, 30]


def _summary(**changes) -> dict:
    level = {"metrics": {"sharpe": 1.2, "total_return": 0.5, "max_drawdown": -0.1}, "turnover": {"monthly_one_way_turnover": 5.0}, "turnover_annual": 60.0,
             "pnl": {"sum_fees": 0.3}}
    stats = {
        "n_orders_requested": 10, "order_notional": {"p10": 1.0, "p50": 2.0, "p90": 3.0}, "fills": {"count": 9, "notional": 20.0, "by_kind": {"open": 9}},
        "rejected": {"count": 1, "notional": 2.0, "share_of_requested": 0.1, "by_kind": {"open": {"count": 1, "notional": 2.0}}},
        "rounded": {"count": 0, "rounded_notional_lost": 0.0, "by_kind": {}}, "blocked": {"count": 0, "by_kind": {}},
        "post_fill": {"reduce": 1, "stuck": 0, "infeasible": 0, "cut_notional": 0.5}, "partial": 0, "drift_differs": 0, "margin_rejected": None,
        "residual": {"hours": 3, "episodes": 1, "max_run_hours": 3, "max_notional": 4.0}, "effective": {"gross_mean": 0.6, "abs_net_mean": 0.1},
    }
    summary = {
        "cell": "p22_a_g3f3_k1000_u5", "stage": "阶段二十二", "path": "A", "object": "G3F3-db06", "constrained": True, "identity": False, "capital": 1000.0,
        "min_notional": 5.0, "min_notional_strict": False, "margin_rate": None, "predictions": "outputs/p21_g03_f03_db06",
        "reused_predictions_from": "outputs/p21_g03_f03_db06", "rules_source": "configs/indep_ai/p21_g03_f03_db06.yaml",
        "tier": {"entry": 0.003, "exit": 0.0006, "deadband": 0.06}, "cost": {"base_tag": "0.0800%", "levels": ["0.0800%"]}, "n_rows": 100,
        "rules": {"initial_equity": 1000.0, "min_notional": 5.0, "qty_step": None, "margin_rate": None, "reduce_exempt": True, "min_notional_strict": False,
                  "entry_thresh": 0.003, "exit_thresh": 0.0006, "rebalance_deadband": 0.06,
                  "order_review_conservative": True, "deadband_post_scale": True, "order_risk_review": True},
        "groups": {"g1": {"levels": {"0.0800%": level}, "phases": {}}}, "execution": {"g1": stats},
    }
    summary.update(changes)
    return summary


def test_markdown_renders_constrained_continuous_and_identity_cells():
    text = ce.cell_markdown(_summary())
    assert "| g1 | 1.2000 | 50.00% | -10.00% | 60.0× | 0.3000 | 10 | 9 | 1（10.00%） | 0 | 0 | 1 / 0 | 3（1） | 0.600 |" in text
    assert "open 1 笔 / 2.0 U" in text and "未模拟" in text and "只减仓豁免" in text
    assert "资金档 1000 USDT；最小名义 5 U" in text
    assert "不豁免" in ce.cell_markdown(_summary(min_notional_strict=True))
    phases = {str(hour): {"metrics": {"sharpe": 0.5 + hour / 100}} for hour in bt.PHASE_HOURS}
    flat = {"metrics": {"sharpe": 1.0, "total_return": 0.2, "max_drawdown": -0.05}, "turnover": {"monthly_one_way_turnover": 4.0}, "turnover_annual": 48.0,
            "pnl": {"sum_fees": 0.2}}
    continuous = _summary(constrained=False, identity=False, min_notional=0.0, capital=1.0, cell="p22_b_g3f3", path="B", groups={"g1": {"levels": {"0.0800%": flat}, "phases": phases}}, execution={})
    text = ce.cell_markdown(continuous)
    assert "未模拟（连续数量）" in text and "| g1 | 0.0800% | 1.0000 | 20.00% | -5.00% | 48.0× | 0.2000 |" in text
    assert "| g1 | 0.5000 | 0.5400 | 0.5800 | 0.6200 | 0.6600 | 0.7000 |" in text
    assert "资金档 单位净值账本（initial_equity = 1）；" in text and "USDT" not in text  # 连续数量格是归一化到 1 的入库账本，不写成 1 USDT
    identity = _summary(identity=True, constrained=False, min_notional=0.0, cell="p22_a_g3f3_k1000_cont", execution={},
                        identity_check={"g1": {"max_rel_daily_return_diff": 1e-15, "sharpe_diff": 2e-16, "n_days": 1918}})
    text = ce.cell_markdown(identity)
    assert "收益率不变核对" in text and "1.000e-15" in text and "UTC 00" not in text  # 核对格不做单相位
    assert "资金档 1000 USDT；最小名义 未模拟（连续数量）" in text


def test_write_cell_lands_three_files_and_refuses_to_overwrite(tmp_path):
    summary = _summary()
    details = {"ledger_g1": pl.DataFrame({"equity": [1.0, 1.1]}), "fills_g1": pl.DataFrame(schema=bt.FILL_SCHEMA)}
    snapshot = yaml.safe_dump({"cell": {"cell": summary["cell"]}, "resolved": {"trading": {"initial_equity": 1000.0}}})
    runs = ce.write_cell(tmp_path, summary, details, snapshot)
    assert sorted(path.name for path in runs.iterdir()) == ["config_snapshot.yaml", "summary.json", "summary.md"]
    assert json.loads((runs / "summary.json").read_text(encoding="utf-8"))["cell"] == "p22_a_g3f3_k1000_u5"
    assert yaml.safe_load((runs / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]["trading"]["initial_equity"] == 1000.0
    assert (tmp_path / ce.DETAIL_DIR / "p22_a_g3f3_k1000_u5" / "ledger_g1.csv").exists()
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.write_cell(tmp_path, summary, details, snapshot)


def test_cell_snapshot_carries_the_cell_rules_into_the_trading_section(matrix):
    snapshot = yaml.safe_load(ce.cell_snapshot(REPO_ROOT, matrix, _summary(object="G2-0-new")))
    trading = snapshot["resolved"]["trading"]
    assert (trading["initial_equity"], trading["min_notional"], trading["reduce_exempt"], trading["min_notional_strict"]) == (1000.0, 5.0, True, False)
    assert (trading["order_review_conservative"], trading["deadband_post_scale"], trading["order_risk_review"]) == (True, True, True)
    assert (trading["exit_thresh"], trading["entry_thresh"]) == (0.0006, 0.003)  # 登记的执行档也写进快照
    assert snapshot["cell"] == {"cell": "p22_a_g3f3_k1000_u5", "path": "A", "object": "G2-0-new", "capital": 1000.0, "min_notional": 5.0, "min_notional_strict": False}


# ======================================================================================
# 四、冒烟：合成面板上把 A 路径的 21 个格各跑一遍（slow）
# ======================================================================================
@pytest.mark.slow
def test_smoke_runs_every_a_path_cell_on_the_synthetic_world(matrix):
    assert entry.main(["--path", "A", "--smoke-test"]) == 0
    fake = REPO_ROOT / entry.SMOKE_DIR
    runs = fake / ce.RUNS_DIR
    landed = sorted(path.name for path in runs.iterdir())
    assert len(landed) == 21 and {"p22_a_g3f3_k1000_cont", "p22_a_g3f3_k1000_u5_strict", "p22_a_g2_k3000_u10", "p22_a_t2_k2000_u5"} <= set(landed)
    identity = json.loads((runs / "p22_a_g3f3_k1000_cont" / "summary.json").read_text(encoding="utf-8"))
    assert identity["identity"] and all(part["max_rel_daily_return_diff"] <= 1e-12 for part in identity["identity_check"].values())
    constrained = json.loads((runs / "p22_a_g3f3_k1000_u5" / "summary.json").read_text(encoding="utf-8"))
    assert constrained["constrained"] and set(constrained["execution"]) == {"g1", "g2", "g3"} and constrained["cost"]["levels"] == ["0.0800%"]
    assert constrained["window"]["n_folds"] == 2 and constrained["capital"] == 1000.0 and constrained["min_notional"] == 5.0
    strict = json.loads((runs / "p22_a_g3f3_k1000_u5_strict" / "summary.json").read_text(encoding="utf-8"))
    assert strict["rules"]["reduce_exempt"] is False and strict["rules"]["min_notional_strict"] is True
    for cell_id in landed:
        assert sorted(path.name for path in (runs / cell_id).iterdir()) == ["config_snapshot.yaml", "summary.json", "summary.md"]
        assert (fake / ce.DETAIL_DIR / cell_id / "fills_g1.csv").exists()
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.write_cell(fake, constrained, {}, "cell: {}\n")
