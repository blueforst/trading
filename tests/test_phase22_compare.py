"""阶段二十二：千 U 永续合约执行与 AI 稳定性修复的横向对比模块测试（docs/PHASE22_REGISTER.md 第 6 ~ 7 节）。

覆盖：
1. 模块登记：格清单常数与 ``docs/phase22_matrix.yaml`` 逐项相同、主检验与诊断配对、阶段隔离（不导入其他分支、字符串常量里没有 outputs 路径）、
   模块集合锁与 ``__all__``、DSR 的阶段标签；
2. 纯函数与只读部件：逐折日历、6 相位下限、受阻订单 / 子策略 / 重建链 / 训练登记的统计、格视图、本地明细的交叉核对（缺失记 None、对不上报错）；
3. 伪造入库树上的完整报告（78 个格 + P1 两场，叠在阶段二十一的合成树上）：首页四问与建议清单、配对区间、G2 六项双参照（C 的一条账本记
   「不适用」）、第七项观察门槛的扫描 / 修正口径、逐折切片、登记核对；
4. 拒绝路径（缺格、篡改窗口 / 资金档 / 开关 / 指纹 / 风险预算 / 恒等式 / 复用来源 / 明细对不上）、入口与落盘复现。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
import test_phase9_indep_ai as T9
import test_phase10_ai_r15 as T10
import test_phase20_compare as T20C
import test_phase21_grad_balance as T21
import yaml
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed
from test_phase22_fix_gate1 import VALID as GATE1_RECORD

import src.indep_ai as src_indep_ai
import scripts.compare_phase22 as entry22
from scripts.compare_phase22 import LABELS, QUESTIONS
from scripts.compare_phase22 import main as cli22
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import compare_p22 as cp
from src.indep_ai import dsr
from src.indep_ai import pipeline as ai
from src.judge import metrics as mt

GROUPS, TAG, FACTORS = T20C.GROUPS, T20C.TAG, T20C.FACTORS
N_DAYS, DATES, RECENT_DAYS = T20C.N_DAYS, T20C.DATES, T20C.RECENT_DAYS
FIXED, SMALL_BOOT = T20C.FIXED, dict(T20C.SMALL_BOOT)
CALENDAR = {"fit_start": "2020-07-01", "oos_start": "2021-03-01", "oos_end": "2026-05-31 23:00:00", "test_months": 3, "n_folds": 21, "val_days": 30, "purge_hours": 24}
WINDOW = {"start": "2021-03-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00", "n_days": N_DAYS, "n_folds": 21}
MATRIX = ce.load_matrix(REPO_ROOT)
DECLARED = {"hours": list(cp.PHASES), "select_by_trade": True}
# 新合成的代码 → (全期净夏普, 每组递增 = 极差的一半, 年化单边换手, 近 10 折净夏普)。
# 两格 2 × 2 互换故意做成一大一小：配对区间一正一负都不跨 0，用来核对「稳定改善 / 稳定退步」两种判读。
SPEC22: dict[str, tuple[float, float, float, float]] = {
    "B-G3F3": (1.30, 0.10, 40.0, 1.40), "B-T2": (1.15, 0.12, 40.0, 1.50), "B-G2": (1.25, 0.08, 38.0, 1.60),
    "C-G3F3": (1.40, 0.0, 45.0, 1.50), "C-T2": (1.30, 0.0, 40.0, 1.60),
    "D-G3F3": (1.25, 0.10, 95.0, 1.45), "D-T2": (1.10, 0.22, 28.0, 1.50),
    "R1-db03": (1.45, 0.12, 85.0, 1.40), "R2-db03": (1.50, 0.10, 85.0, 1.45), "R1-db06": (1.35, 0.12, 41.0, 1.50), "R2-db06": (1.40, 0.05, 41.0, 1.55),
    "G3F3-db06e4": (2.30, 0.25, 44.0, 2.40), "T2-db06e6": (-0.10, 0.26, 47.0, 0.00),
}
# 已在阶段二十 / 二十一合成树里的参照
SPEC_REF: dict[str, tuple[float, float, float, float]] = {
    "G3F3-db06": T21.SPEC21["G3F3-db06"], "T2-db06": T20C.SPEC["T2-db06"], "G2-0-new": T20C.SPEC["G2-0-new"], "R0": T21.SPEC21["G3F3"],
    "C0-seq": T20C.SPEC["C0-seq"], cp.REGISTERED: T20C.SPEC["G2-0-registered"],
}
LOO_OFFSETS = (-0.05, 0.0, 0.08)  # C 的留一组八种子集成相对九种子账本的净夏普偏移
# G2 六项：对正式参照（0.963 / 极差 0.274）与新基线（1.162 / 极差 0.124）六项全过的候选
REVIEW_REGISTERED_22 = ["B-G3F3", "B-T2", "B-G2", "R1-db03", "R1-db06", "R2-db03", "R2-db06"]
REVIEW_NEW_BASELINE_22 = ["R2-db06"]
ITEM_DIVERGENT_22 = ["C-T2", "D-G3F3"]  # 两套参照都不通过、但未过的项不同
STOP_CONTRAST = "2 × 2：T2-db06e6 − T2-db06（同一预测，exit 0.0004 → 0.0006）"
STABLE_CONTRAST = "2 × 2：G3F3-db06e4 − G3F3-db06（同一预测，exit 0.0006 → 0.0004）"
CELLS_WITH_DETAILS = ("p22_b_g3f3", "p22_a_g3f3_k1000_u5")


# ======================================================================================
# 一、模块登记与纯函数
# ======================================================================================
def test_compare_p22_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p22.py"
    script = REPO_ROOT / "scripts" / "compare_phase22.py"
    assert module.exists() and script.exists() and "compare_p22" in src_indep_ai.__all__ and "compare_p22" in src_indep_ai.__dict__
    assert "compare_p22.py" in T9.INDEP_MODULES and "compare_p22.py" in T10.INDEP_MODULES
    assert src_roots(imported_modules(module)) <= T20C.SHARED | {"src.indep_ai"}
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in T9.string_constants(module) if token in text})
    assert not hits, f"compare_p22.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= T20C.SHARED | {"src.indep_ai"}
    assert cp.OUT_DIR == "reports/indep_ai/phase22_execution_stability" and cp.RUNS_DIR == ce.RUNS_DIR == f"{cp.OUT_DIR}/runs" and cp.REPORT == "comparison"
    assert cp.STAGE.startswith("阶段二十二") and cp.OUT_DIR == "reports/indep_ai/phase22_execution_stability"
    assert len(QUESTIONS) == len(LABELS) == 4 and QUESTIONS == ("seed", "budget", "blocked", "reward")
    assert tuple(cp.p22_answers.__code__.co_varnames[:1]) == ("data",) and tuple(cp.p22_decisions.__code__.co_varnames[:1]) == ("data",)
    assert dsr.phase_of("p22_r1_six") == "阶段二十二" and dsr.phase_of("p21_g05_f03") == "阶段二十一" and dsr.PHASES.index(("p22_", "阶段二十二")) == dsr.PHASES.index(("p23_", "阶段二十三")) - 1
    assert ce.DETAIL_DIR == f"{cp.c9.DETAILS_DIR}/p22_cells" and ce.RUNS_DIR == cp.RUNS_DIR


def test_module_registers_the_cell_matrix_the_contrasts_and_the_gates_verbatim() -> None:
    assert cp.PHASES == tuple(MATRIX["phases"]) and cp.RESIZE_FRACTION == float(MATRIX["resize_fraction"])
    assert cp.CAPITALS == tuple(float(value) for value in MATRIX["capital"]) and cp.MIN_NOTIONALS == tuple(float(value) for value in MATRIX["min_notional"])
    assert cp.IDENTITY_CELL == MATRIX["identity_cell"]["id"] and cp.LANDED["R1-db03"] == cp.P1_TRAINING == MATRIX["training"]["run_id"]
    assert list(cp.PHASES) == MATRIX["training"]["trade_phases"] and MATRIX["training"]["select_by_trade"] is True
    cells = ce.all_cells(MATRIX)
    assert len(cells) == cp.N_REPLAY_CELLS == 78
    constrained = cp.constrained_cells(MATRIX)
    assert len(constrained) == 67 and sum(item["identity"] for item in constrained) == 1
    assert {path: sum(item["path"] == path and not item["identity"] for item in constrained) for path in "ABCD"} == {"A": 24, "B": 18, "C": 12, "D": 12}
    assert set(cp.CONTINUOUS.values()) | {cp.IDENTITY_CELL} == {cell.id for cell in cells if not cell.constrained}
    for item in constrained:  # 受限格的连续参照：A 路径取同一对象，B / C / D 取同路径同对象的连续数量格
        cell = ce.find_cell(MATRIX, item["cell"])
        assert (item["path"], item["object"], item["capital"], item["min_notional"], item["strict"]) == (cell.path, cell.obj, cell.capital, cell.min_notional, cell.strict)
        assert item["reference"] == (cp.OBJECT_A[cell.obj] if cell.path == "A" else cp.PATH_CODE[cell.path][cell.obj])
    assert list(cp.MAIN_CONTRASTS) == [cp.MAIN_1, cp.MAIN_3, cp.MAIN_4] and len(cp.DIAGNOSTIC_CONTRASTS) == 20
    assert all("②" not in name for name in cp.MAIN_CONTRASTS) and cp.MAIN_3 not in cp.DIAGNOSTIC_CONTRASTS  # 主检验 ② 缺数据、不执行
    assert cp.MAIN_CONTRASTS[cp.MAIN_1] == {"B-G3F3": 1.0, "G3F3-db06": -1.0} and cp.MAIN_CONTRASTS[cp.MAIN_4] == {"R2-db03": 1.0, "R1-db03": -1.0}
    assert set(cp.CANDIDATES) == {"B-G3F3", "B-T2", "B-G2", "C-G3F3", "C-T2", "D-G3F3", "D-T2", "R1-db03", "R1-db06", "R2-db03", "R2-db06"}
    assert cp.SINGLE_LEDGER == ("C-G3F3", "C-T2") and set(cp.CANDIDATES) <= set(cp.TABLE_CODES) and set(cp.LANDED) <= set(cp.TABLE_CODES)
    assert (cp.CONTRACT_CAP, cp.CONTRACT_SINGLE, cp.CONTRACT_NET_CAP) == (1.0, 0.15, 0.2) and cp.MAIN_CAPITAL == 1000.0 and cp.FOLD_MONTHS == 3
    assert set(cp.CONTINUOUS) & set(cp.LANDED) == set() and set(cp.LANDED) & set(cp.REF_RUNS) == set() and set(cp.P0A_VIEW) == {"G3F3", "G3F3-db06", "T2-db06", "G2-0-new"}


def test_fold_windows_follow_the_registered_calendar() -> None:
    windows = cp.fold_windows()
    assert len(windows) == 21 and windows[0] == ("折01", "2021-03-01", "2021-05-31") and windows[-1] == ("折21", "2026-03-01", "2026-05-31")
    assert windows[6] == ("折07", "2022-09-01", "2022-11-30") and windows[12] == ("折13", "2024-03-01", "2024-05-31")  # 跨年
    covered = [day for _, start, end in windows for day in DATES if start <= day <= end]
    assert covered == DATES  # 每一天恰好落在了一折里，顺序不变


def test_phase_floor_counts_only_complete_six_phase_tables() -> None:
    full = {str(hour): 1.0 - 0.1 * k for k, hour in enumerate(cp.PHASES)}
    assert cp.phase_floor({"phases": full}) == pytest.approx(0.5) and cp.phase_floor({"phases": {}}) is None
    assert cp.phase_floor({"phases": {**full, "20": None}}) is None and cp.phase_floor({"phases": {"0": 1.0}}) is None


# ======================================================================================
# 二、合成入库树：78 个格、P1 两场、P0-A 汇总（叠在阶段二十一的合成树上）
# ======================================================================================
def _series22(seed: int, target: float, step: float, recent: float, groups: tuple[str, ...]) -> dict[str, list[float]]:
    """合成日收益：第 i 组全期净夏普 ≈ target + step × (i − 1)、近 10 折 ≈ recent + step × (i − 1)（单组时没有递增）。"""
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for i, group in enumerate(groups):
        offset = step * (i - 1) if len(groups) == 3 else 0.0
        past, rec = rng.normal(0.0, 0.01, N_DAYS - RECENT_DAYS), rng.normal(0.0, 0.01, RECENT_DAYS)
        rec = T20C._tuned(rec, recent + offset)
        low, high = -0.02, 0.02
        for _ in range(100):
            mid = 0.5 * (low + high)
            if bt.sharpe_of(np.concatenate([past + mid, rec])) < target + offset:
                low = mid
            else:
                high = mid
        out[group] = np.concatenate([past + 0.5 * (low + high), rec]).tolist()
    return out


def _made22(spec: tuple[float, float, float, float], seed: int) -> dict[str, Any]:
    """一场入库运行的合成数字（与阶段二十 / 二十一同一套结构）。"""
    target, step, turnover, recent = spec
    series = _series22(seed, target, step, recent, GROUPS)
    levels = {
        group: {tag: T20C._level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0, 0.8 * factor, 0.4 * factor, 0.8 * factor) for tag, factor in FACTORS.items()}
        for group, values in series.items()
    }
    for group, values in series.items():
        levels[group][TAG].update(daily_dates=DATES, daily_returns=values)
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(values))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)}
              for group, values in series.items()}
    return {"series": series, "levels": levels, "phases": phases, "turnover": turnover, "net": 0.8}


def _level22(values: list[float], factor: float, turnover: float, capital: float) -> dict[str, Any]:
    """一格的一个成本档：账本单位是资金档（连续数量格 = 1），成交名义之和 = 年化换手 × 5.25 年 × 资金档。"""
    block = T20C._level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0 * capital, 0.8 * capital * factor, 0.4 * capital * factor, 0.8 * factor)
    block.update(turnover_annual=turnover, traded_multiple=turnover * 5.25, max_target_leverage=0.95, max_mtm_leverage=0.99)
    return block


def _spec_of(cell: ce.Cell) -> tuple[float, float, float, float]:
    """一个格的合成读数：连续数量格取登记的 SPEC22；受限格 = 连续参照 − 0.05（换手少 1×）；收益率不变核对格与 G3F3-db06 相同。"""
    if not (cell.constrained or cell.identity):
        return SPEC22[next(code for code, cell_id in cp.CONTINUOUS.items() if cell_id == cell.id)]
    if cell.identity:
        return SPEC_REF["G3F3-db06"]
    reference = cp.OBJECT_A[cell.obj] if cell.path == "A" else cp.PATH_CODE[cell.path][cell.obj]
    target, step, turnover, recent = {**SPEC_REF, **SPEC22}[reference]
    return target - 0.05, step, turnover - 1.0, recent - 0.05


def _rules(cell: ce.Cell) -> dict[str, Any]:
    entry, exit_, deadband = (float(value) for value in MATRIX["objects"][cell.obj]["tier"])
    return {
        "entry_thresh": entry, "exit_thresh": exit_, "rebalance_deadband": deadband, "decision_hours": 24,
        "initial_equity": float(cell.capital) if (cell.constrained or cell.identity) else 1.0, "min_notional": float(cell.min_notional or 0.0),
        "qty_step": None, "margin_rate": None, "reduce_exempt": not cell.strict, "min_notional_strict": cell.strict,
        "max_gross_leverage": 1.0, "max_single_weight": 0.15, "net_exposure_cap": 0.2, "weak_entry_filter_quantile": 0.0,
        "phase_budget": list(cp.PHASES) if cell.path == "B" else None, "resize_fraction": cp.RESIZE_FRACTION if cell.path == "D" else None,
    }


def _execution(index: int, capital: float) -> dict[str, Any]:
    """一组的受阻订单统计（与 run_phase22_cells 的 execution_stats 同构；下标 0 / 1 / 2 = g1 / g2 / g3）。"""
    scale = capital / 1000.0
    return {
        "n_orders_requested": 4000 + 100 * index, "requested_notional": 200000.0 * scale,
        "order_notional": {"p10": 2.0 * scale, "p50": 45.0 * scale, "p90": 104.0 * scale},
        "fills": {"count": 3960 + 90 * index, "orders_filled": 3958 + 90 * index, "notional": 199000.0 * scale, "by_kind": {"open": 1383}},
        "rejected": {"count": 40 + 4 * index, "notional": 100.0 * scale, "share_of_requested": 0.0005,
                     "by_kind": {"open": {"count": 30.0 + 3 * index, "notional": 70.0 * scale}, "resize": {"count": 10.0 + index, "notional": 30.0 * scale}}},
        "rounded": {"count": 0.0, "rounded_notional_lost": 0.0, "by_kind": {}}, "blocked": {"count": 0.0, "by_kind": {}},
        "post_fill": {"reduce": 44.0, "stuck": 0.0, "infeasible": 0.0, "cut_notional": 0.4 * scale}, "partial": 0, "drift_differs": 0, "margin_rejected": None,
        "residual": {"hours": 799.0, "episodes": 16.0, "max_run_hours": 605.0, "max_notional": 4.99 * scale},
        "effective": {"gross_mean": 0.29, "gross_p10_p50_p90": {"p10": 0.05, "p50": 0.27, "p90": 0.52}, "abs_net_mean": 0.09},
    }


def _budget(index: int, capital: float) -> dict[str, Any]:
    """B 的一组子策略统计（summary 里 levels[档]["phase22c"]["phase_budget"]；损益与名义随资金档缩放，归一后各资金档相同）。"""
    return {
        "phases": list(cp.PHASES), "budget_share": 1.0 / 6, "view_multiplier": 6, "n_budget_decisions": [320] * 6,
        "n_budget_orders": [600 + 10 * k + index for k in range(6)], "n_budget_fills": [500 + 10 * k + 2 * index for k in range(6)],
        "n_budget_netted_fills": 2900 + 10 * index, "n_budget_internal_offset": 120 + index, "internal_offset_notional": 5.0 * capital,
        "n_budget_account_reduces": 9 + index, "account_reduce_notional": 0.3 * capital, "n_budget_max_identity_error": 1e-14 * (index + 1),
        "max_sub_symbol_weight": 0.15 + 0.004 * index,
        "sub_pnl": [
            {"phase": hour, "price_pnl": 0.01 * capital * (k + 1), "funding": -0.001 * capital, "fees": 0.002 * capital * (k + 1), "open_end": 3 + k % 2}
            for k, hour in enumerate(cp.PHASES)
        ],
    }


def _sha(source: str, groups: tuple[str, ...]) -> dict[str, str]:
    return {group: hashlib.sha256(f"{source}/{group}".encode()).hexdigest()[:32] for group in groups}


def _cell_summary(cell: ce.Cell) -> dict[str, Any]:
    """一格的入库汇总（与 cells.run_cell 的结构相同）。"""
    single, nine = cell.constrained or cell.identity, cell.path == "C"
    capital = float(cell.capital) if single else 1.0
    groups = ("g9",) if nine else GROUPS
    target, step, turnover, recent = _spec_of(cell)
    series = _series22(2200 + int(target * 1000) + int(step * 10000) + int(turnover) + int(recent * 100), target, step, recent, groups)
    tags = [TAG] if single else list(FACTORS)
    levels = {group: {tag: _level22(series[group], FACTORS[tag], turnover, capital) for tag in tags} for group in groups}
    for index, group in enumerate(groups):
        levels[group][TAG].update(daily_dates=DATES, daily_returns=series[group])
        for tag in tags:
            if cell.path == "B":
                levels[group][tag]["phase22c"] = {"phase_budget": _budget(index, capital)}
            elif cell.path == "D":
                levels[group][tag]["phase22c"] = {"resize_fraction": cp.RESIZE_FRACTION}
    entry = MATRIX["objects"][cell.obj]
    source = str(entry.get("training") or entry["predictions"]) if nine else str(entry["predictions"])
    phases = {} if cell.path == "B" else {
        group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(series[group]))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)} for group in groups
    }
    rules = _rules(cell)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": ai.STAGE_P22, "path": cell.path, "object": cell.obj, "constrained": cell.constrained, "identity": cell.identity,
        "capital": capital, "min_notional": float(cell.min_notional or 0.0), "min_notional_strict": cell.strict, "qty_step": None, "margin_rate": None,
        "reduce_exempt": not cell.strict, "predictions": str(entry["predictions"]), "reused_predictions_from": source, "rules_source": str(entry["rules"]),
        "tier": {"entry": rules["entry_thresh"], "exit": rules["exit_thresh"], "deadband": rules["rebalance_deadband"]},
        "switches": {"signal_mode": "cs_demean", "weight_state_mode": "mtm", "deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True},
        "cost": {"base_tag": TAG, "fee_one_way": 0.0008, "levels": tags}, "window": dict(WINDOW), "n_rows": 689172,
        "prediction_sha256": _sha(source, groups), "rules": rules, "groups": {group: {"levels": levels[group], "phases": phases.get(group, {})} for group in groups},
        "execution": {group: _execution(index, capital) for index, group in enumerate(groups)} if cell.constrained else {},
        "path_switch": {"phase_budget": list(cp.PHASES) if cell.path == "B" else None, "resize_fraction": cp.RESIZE_FRACTION if cell.path == "D" else None},
        "elapsed_sec": 1.0,
    }
    if nine:
        base = levels["g9"][TAG]["metrics"]["sharpe"]
        leave = {}
        for k, offset in enumerate(LOO_OFFSETS, start=1):
            level = _level22(series["g9"], 1.0, turnover, capital)
            level["metrics"]["sharpe"] = base + offset
            leave[f"loo_g{k}"] = {"dropped_seeds": [int(seed) for seed in MATRIX["groups"][k - 1]], "level": level}
        summary["nine_seed"] = {
            "fingerprint": ce.TRAINING_FINGERPRINTS[source], "n_markers": 189, "group_check": "逐位复现已入库的 predictions_g1 / g2 / g3",
            "two_level_max_abs_diff": 3e-17, "seeds": [int(seed) for seed in MATRIX["seeds"]], "leave_one_out": leave,
        }
    if cell.identity:
        summary["identity_check"] = {group: {"max_rel_daily_return_diff": 1e-15 * (index + 1), "sharpe_diff": 1e-12, "n_days": N_DAYS} for index, group in enumerate(groups)}
    return summary


def _write_cell(root: Path, cell: ce.Cell) -> dict[str, Any]:
    summary = _cell_summary(cell)
    folder = root / cp.RUNS_DIR / cell.id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({
        "cell": {key: summary[key] for key in ("cell", "path", "object", "capital", "min_notional", "min_notional_strict", "path_switch")},
        "note": "fixture", "config": {"run": {"name": "fixture"}},
        "resolved": {"folds": dict(CALENDAR), "data": {"end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"}},
    }, sort_keys=False), encoding="utf-8")
    (folder / "summary.md").write_text("# fixture\n", encoding="utf-8")
    return summary


def _write_cell_details(root: Path, summary: dict[str, Any]) -> None:
    """一格的本地账本 / 成交明细（10 笔成交 = 入库 8 笔 + 缺线强平 2 笔；开头 48 小时空仓；期末权益 − 初始权益 = 净损益）。"""
    folder = root / ce.DETAIL_DIR / summary["cell"]
    folder.mkdir(parents=True)
    start, capital = datetime(2021, 3, 1, tzinfo=UTC), float(summary["capital"])
    for group in summary["groups"]:
        level = summary["groups"][group]["levels"][TAG]
        net, traded = float(level["pnl"]["net"]), float(level["turnover"]["one_way_traded_multiple"])
        equity = np.linspace(capital, capital + net, 240)
        flat = np.array([k < 48 for k in range(240)])
        pl.DataFrame({
            "timestamp": [start + timedelta(hours=k) for k in range(240)], "equity": equity, "n_long": (~flat).astype(int), "n_short": 0,
            "gross_notional": np.where(flat, 0.0, 0.5 * equity),
        }).write_csv(folder / f"ledger_{group}.csv")
        pl.DataFrame({
            "time": [start + timedelta(hours=48 + 12 * k) for k in range(10)],
            "notional": [traded / 10.0 * (1.0 if k % 2 == 0 else -1.0) for k in range(10)], "kind": ["open"] * 8 + ["stale_close"] * 2,
        }).write_csv(folder / f"fills_{group}.csv")


def _pick(k: int) -> dict[str, Any]:
    """第 k 折的并行选轮登记（合成；每折的验证窗每个相位都有样本）。"""
    return {
        "alt_best_epoch": 3 + (k % 3), "huber_best_epoch": 2 + (k % 4), "diverged": (3 + k % 3) != (2 + k % 4), "alt_best_criterion": 0.010 + 0.001 * (k % 3),
        "criterion_at_huber_best": 0.012 + 0.001 * (k % 4), "val_window": {"start": 1000, "end": 1719, "n_days": 30.0},
        "val_decisions": {str(hour): 28 + hour % 5 for hour in cp.PHASES}, "val_fills": {str(hour): 20 + hour % 3 for hour in cp.PHASES},
    }


def _p1_snapshot(run_id: str) -> dict[str, Any]:
    document = T20C._snapshot("T2")
    config = document["config"]
    config["run"].update(name=run_id, fold_cache=True)
    config["folds"] = dict(CALENDAR)
    config["model"]["params"].update(trade_phases=list(cp.PHASES), select_by_trade=True)
    config["model"]["params"]["cost_aware"].update(lambda_fee=0.30, lambda_gross=0.03)
    config["trading"].update(entry_thresh=0.0030, exit_thresh=0.0006, rebalance_deadband=0.06)
    return document


def _write_p1_run(root: Path, code: str) -> dict[str, Any]:
    run_id = cp.LANDED[code]
    made = _made22(SPEC22[code], 3300 + int(SPEC22[code][0] * 1000))
    trained = code == "R1-db03"
    summary = T20C._summary(run_id, made, code="G3F3", stage=ai.STAGE_P22, trained=trained, execution=True)
    summary["model"]["trade_phases"] = dict(DECLARED)
    if trained:
        summary["workers"] = 3
        summary["trade_selection"] = {"rule": "fixture", "params": dict(DECLARED), "alt": {}}
        summary["model"]["cost_aware"] = {"lambda_fee": 0.30, "lambda_gross": 0.03, "chunk_days": 20}
        for group in summary["runs"].values():
            for folds in group["training"]["members"].values():
                for fold in folds:
                    fold["cost_aware"].update(lambda_fee=0.30, lambda_gross=0.03, trade_phases={"hours": list(cp.PHASES), "select_by_trade": _pick(fold["fold"])})
    else:
        # 与入库汇总同一写法：dir 带中文注释，另带 run_id / granularity / alt
        summary["reused_predictions_from"] = {
            "dir": f"{cp.c9.DETAILS_DIR}/{cp.P1_TRAINING}（predictions_alt_<组>.parquet，并行选轮检查点）", "run_id": cp.P1_TRAINING,
            "granularity": "ensemble_group", "alt": True,
        }
        summary["reused_alt"] = True
    folder = root / cp.c9.AI_DIR / run_id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_p1_snapshot(run_id), sort_keys=False), encoding="utf-8")
    T20C._write_details(root, run_id, summary)
    return summary


def _set_calendar(root: Path, run_id: str) -> None:
    """给合成树里已有的快照补上完整的折日历（逐折表与登记核对都要它）。"""
    path = root / cp.c9.AI_DIR / run_id / "config_snapshot.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["config"]["folds"] = dict(CALENDAR)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _p0a_document() -> dict[str, Any]:
    """P0-A 的诊断汇总（只保留对比模块读的结构）：四条对象三对组合计。"""
    pairs = ("g1-g2", "g1-g3", "g2-g3")
    objects, verdicts = {}, {}
    for code in cp.P0A_VIEW:
        blocks = {}
        for j, pair in enumerate(pairs):
            share = 0.6 + 0.1 * j
            blocks[pair] = {"n_decisions": 1918, "n_divergent_decisions": 1700 + 30 * j, "stages": [
                {"stage": cp.ENTRY_STAGE, "n_episodes": 40 + 5 * j, "days": 1500, "abs_equity_diff_share": share},
                {"stage": "分数过平仓门槛", "n_episodes": 10, "days": 200, "abs_equity_diff_share": 1.0 - share},
            ]}
        objects[code] = {
            "pairs": blocks, "training": {group: {"folds": [{"range": 2 * (k % 4), "all_equal": k % 7 == 0} for k in range(21)]} for group in GROUPS},
            "score_dispersion": {pair: {"raw_corr": 0.85 + 0.02 * j, "entry_cross_differs_share": 0.10 + 0.01 * j} for j, pair in enumerate(pairs)},
        }
        verdicts[code] = {pair: {"verdict": cp.ENTRY_STAGE} for pair in pairs}
    return {"objects": objects, "verdicts": verdicts, "stage": "fixture"}


def _fixture_tree(root: Path) -> None:
    T21._fixture_tree(root)  # 阶段二十的 11 场、两条参照、Phase 19 的 P0 重放、T3_ASVOL 的本地逐日净值与阶段二十一的 8 场
    (root / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / ce.MATRIX_PATH, root / ce.MATRIX_PATH)
    for run_id in (cp.REGISTERED_RUN, cp.LANDED["G3F3-db06"], cp.LANDED["T2-db06"], cp.LANDED["R0"]):
        _set_calendar(root, run_id)
    for code in cp.P1_RUNS:
        _write_p1_run(root, code)
    for cell in ce.all_cells(MATRIX):
        summary = _write_cell(root, cell)
        if cell.id in CELLS_WITH_DETAILS:
            _write_cell_details(root, summary)
    (root / cp.OUT_DIR).mkdir(parents=True, exist_ok=True)
    (root / cp.OUT_DIR / f"{cp.P0A_REPORT}.json").write_text(json.dumps(_p0a_document()), encoding="utf-8")
    _normalise_daily(root)
    _seal_cells(root)


def _compounded(values: Sequence[float]) -> float:
    return float(np.prod(1.0 + np.asarray(values, dtype=float)) - 1.0)


def _resync(block: dict[str, Any], returns: Sequence[float]) -> None:
    """把一个档的登记指标改成这条日收益序列按锁定裁判层公式的重算值（与真实流水线同构：指标由序列算出来，不是手填的）。"""
    base = mt.performance_metrics(np.asarray(returns, dtype=float), 365)
    if "metrics" in block:
        block["metrics"].update({key: float(base[key]) for key in cp.RECOMPUTED}, total_return=_compounded(returns), n_days=len(returns))
    else:  # Phase 19 P0 重放的紧凑结构：档里只有平铺的标量
        block.update({key: float(base[key]) for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown")}, total_return=_compounded(returns))


def _seal_cells(root: Path) -> None:
    """合成树里的格按真实落盘顺序走完最后一步：三件套写完之后写完成标记（``cells._seal_cell``），状态才是 completed。"""
    for cell in ce.all_cells(MATRIX):
        ce._seal_cell(root / cp.RUNS_DIR / cell.id)


def _reseal(root: Path, cell_id: str) -> None:
    """改过一格的产物之后重写完成标记——模拟「落盘时就是这样」的可信来源，内容核验要在这之后才轮得到；只验标记本身的用例不重打。"""
    ce._seal_cell(root / cp.RUNS_DIR / cell_id)


def _normalise_daily(root: Path) -> None:
    """给合成树补齐逐组逐档的日收益序列（与入库汇总同构：每个成本档都带开发验证窗 1,918 天的日历），并把各档的 ``total_return`` 改成这条序列的
    实际复利值——阶段二十二-FIX 起 ``check_inputs`` 逐组逐档核对起止 / 天数 / 日历 / 有限 / 复利一致。基准档原有的日收益序列一个数都不动。
    返工复验 D 起每一档的指标都由该档自己的日收益重算：非基准档另有一条序列（在基准档序列上平移，净夏普调到该档原登记的值），登记指标改成这条
    序列的重算值——五档成本的净夏普读数不变，其余指标随序列。"""
    assert DATES == list(cp.DEV_CALENDAR), "合成日历必须就是登记的开发验证窗"

    def walk(node: Any) -> bool:
        touched = False
        if isinstance(node, dict):
            levels = node.get("levels")
            if isinstance(levels, dict) and isinstance(levels.get(TAG), dict) and (returns := levels[TAG].get("daily_returns") or node.get("daily_returns")) is not None:
                node["daily_dates"] = DATES
                node["daily_returns"] = returns
                base = returns
                for tag, block in levels.items():
                    if tag != TAG and "metrics" in block:  # 返工复验 D：非基准档另有一条序列（净夏普调到该档原登记的值）
                        own = T20C._tuned(np.asarray(base), float(block["metrics"]["sharpe"])).tolist()
                    else:
                        own = base
                    block["daily_dates"], block["daily_returns"] = DATES, own
                    if "metrics" in block:
                        block["metrics"]["total_return"] = _compounded(own)
                        _resync(block, own)  # 返工 07 / 复验 D：每一档登记的指标由该档的序列重算后才核对——合成树的指标同样由序列算出
                    else:  # Phase 19 P0 重放的紧凑结构：档里没有 metrics，日收益挂在 per_group 这一层，只有基准档的指标由这条序列重算
                        block["total_return"] = _compounded(own)
                        if tag == TAG:
                            _resync(block, own)
                touched = True
            touched = any([walk(value) for value in node.values()]) or touched  # 列表先行：any 短路会漏掉后面的兄弟节点
        elif isinstance(node, list):
            touched = any([walk(value) for value in node])
        return touched

    for path in sorted(root.rglob("summary.json")) + sorted(root.rglob("p0_replay.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if walk(document):
            path.write_text(json.dumps(document), encoding="utf-8")


# ======================================================================================
# 三、只读部件：受阻订单、子策略、重建链、训练登记、本地明细
# ======================================================================================
def test_budget_blocked_and_nine_facts_read_back_the_cell_summary() -> None:
    constrained = _cell_summary(ce.find_cell(MATRIX, "p22_b_t2_k2000_u10"))
    facts = cp.budget_facts(constrained)
    assert facts["capital"] == 2000.0 and facts["n_subs"] == 6 and [part["phase"] for part in facts["subs"]] == list(cp.PHASES)
    assert [part["decisions"] for part in facts["subs"]] == [320.0] * 6 and facts["subs"][3]["orders"] == 631.0 and facts["subs"][3]["fills"] == 532.0
    assert facts["subs"][0]["price_pnl"] == pytest.approx(0.01) and facts["subs"][5]["fees"] == pytest.approx(0.012) and facts["subs"][5]["funding"] == pytest.approx(-0.001)
    assert [part["open_end"] for part in facts["subs"]] == [3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
    med = facts["median"]
    assert (med["n_budget_netted_fills"], med["n_budget_internal_offset"], med["n_budget_account_reduces"]) == (2910.0, 121.0, 10.0)
    assert med["internal_offset_notional"] == pytest.approx(5.0) and med["account_reduce_notional"] == pytest.approx(0.3)
    assert med["n_budget_max_identity_error"] == pytest.approx(3e-14)  # 误差取各组的最大值，不取中位数
    assert facts["max_target_leverage"] == 0.95 and facts["max_mtm_leverage"] == 0.99 and facts["max_sub_symbol_weight"] == pytest.approx(0.158)
    blocked = cp.blocked_facts(constrained)
    assert (blocked["n_orders_requested"], blocked["fills/count"], blocked["rejected/count"], blocked["post_fill/reduce"], blocked["residual/hours"]) == (4100.0, 4050.0, 44.0, 44.0, 799.0)
    assert blocked["rejected/share_of_requested"] == pytest.approx(0.0005) and blocked["drift_differs"] == 0.0 and blocked["rounded/count"] == 0.0
    assert blocked["rejected_by_kind"]["open"] == {"count": 33.0, "notional": pytest.approx(140.0)} and blocked["rejected_by_kind"]["resize"]["count"] == 11.0
    assert blocked["order_notional"]["p50"] == pytest.approx(90.0) and blocked["simulated"] == [] and (blocked["min_notional"], blocked["strict"]) == (10.0, False)
    tampered = json.loads(json.dumps(constrained))
    for row in tampered["execution"].values():
        row["qty_step"] = 0.001
    tampered["qty_step"], tampered["margin_rate"] = 0.001, 0.05
    assert cp.blocked_facts(tampered)["simulated"] == ["margin_rate", "qty_step"]
    nine = _cell_summary(ce.find_cell(MATRIX, "p22_c_g3f3"))
    view = cp.cell_view(nine)
    facts = cp.nine_facts(nine, view)
    assert facts["n_markers"] == 189 and facts["loo_range"] == pytest.approx(0.13) and list(facts["loo"]) == ["loo_g1", "loo_g2", "loo_g3"]
    assert facts["loo"]["loo_g3"]["sharpe"] == pytest.approx(SPEC22["C-G3F3"][0] + 0.08, abs=1e-6) and facts["turnover"] == pytest.approx(45.0)
    assert view["groups"] == ["g9"] and view["spread"] == 0.0 and view["sharpe"] == pytest.approx(SPEC22["C-G3F3"][0], abs=1e-6)
    view_b = cp.cell_view(constrained)
    assert view_b["phases"] == {} and cp.phase_floor(view_b) is None and view_b["sharpe"] == pytest.approx(SPEC22["B-T2"][0] - 0.05, abs=1e-6)
    assert view_b["turnover"] == pytest.approx(SPEC22["B-T2"][2] - 1.0) and view_b["fees"] == pytest.approx(0.4) and view_b["total_return"] == pytest.approx(0.8)
    continuous = cp.cell_view(_cell_summary(ce.find_cell(MATRIX, "p22_d_g3f3")))
    assert continuous["tags"] == list(FACTORS) and cp.phase_floor(continuous) == pytest.approx(SPEC22["D-G3F3"][0], abs=1e-6)
    assert continuous["window"] == dict(WINDOW)
    assert continuous["cost"]["maker"]["sharpe"] == pytest.approx(SPEC22["D-G3F3"][0] * 1.1, abs=1e-6)


def test_training_facts_summarise_the_parallel_checkpoint_record() -> None:
    summary = T20C._summary(cp.P1_TRAINING, _made22(SPEC22["R1-db03"], 1), code="G3F3", stage=ai.STAGE_P22, trained=True, execution=True)
    bare = cp.training_facts(summary, cp.P1_TRAINING)
    assert bare["n_fits"] == 189 and bare["n_diverged"] is None and bare["val_decisions"] is None and bare["criterion_gain_median"] is None and bare["workers"] == 1
    summary["workers"] = 3
    for group in summary["runs"].values():
        for folds in group["training"]["members"].values():
            for fold in folds:
                fold["cost_aware"]["trade_phases"] = {"hours": list(cp.PHASES), "select_by_trade": _pick(fold["fold"])}
    facts = cp.training_facts(summary, cp.P1_TRAINING)
    picks = [_pick(k) for k in range(21)]
    diverged = sum(pick["diverged"] for pick in picks)
    assert facts["n_diverged"] == 9 * diverged and facts["diverged_share"] == pytest.approx(diverged / 21)
    assert facts["huber_best_median"] == 3.0 and facts["trade_best_median"] == 4.0  # 逐折中位数：k % 4 的众数是 0、k % 3 的中位是 1
    assert facts["criterion_gain_median"] == pytest.approx(float(np.median([pick["criterion_at_huber_best"] - pick["alt_best_criterion"] for pick in picks])))
    assert facts["val_decisions"] == {str(hour): float(28 + hour % 5) for hour in cp.PHASES} and facts["val_fills"] == {str(hour): float(20 + hour % 3) for hour in cp.PHASES}
    assert facts["workers"] == 3 and facts["n_epochs_median"] == pytest.approx(19.0) and facts["best_epoch"]["median"] == 4.0 and facts["train_seconds"] == pytest.approx(7560.0)
    for group in summary["runs"].values():  # 没有验证窗成交登记的折不参与该相位的成交中位数
        for folds in group["training"]["members"].values():
            for fold in folds:
                fold["cost_aware"]["trade_phases"]["select_by_trade"]["val_fills"] = None
    assert cp.training_facts(summary, cp.P1_TRAINING)["val_fills"] == {str(hour): None for hour in cp.PHASES}


def test_cell_local_facts_cross_checks_the_summary_and_reports_missing_details(tmp_path: Path) -> None:
    summary = _cell_summary(ce.find_cell(MATRIX, "p22_a_g3f3_k1000_u5"))
    assert cp.cell_local_facts(tmp_path, summary) is None  # 明细不在本机 → None，不猜数
    _write_cell_details(tmp_path, summary)
    facts = cp.cell_local_facts(tmp_path, summary)
    assert facts is not None and facts["median"]["holding_share"] == pytest.approx(0.8) and facts["median"]["n_fills"] == 10
    assert facts["median"]["longest_flat_stretch_days"] == pytest.approx(2.0) and facts["median"]["avg_gross_exposure"] == pytest.approx(0.4)
    tampered = json.loads(json.dumps(summary))  # 账本期末权益对不上入库净损益
    tampered["groups"]["g2"]["levels"][TAG]["pnl"]["net"] += 1.0
    with pytest.raises(ValueError, match="期末权益"):
        cp.cell_local_facts(tmp_path, tampered)
    tampered = json.loads(json.dumps(summary))  # 成交名义之和对不上入库换手
    tampered["groups"]["g2"]["levels"][TAG]["turnover"]["one_way_traded_multiple"] += 5.0
    with pytest.raises(ValueError, match="成交名义之和"):
        cp.cell_local_facts(tmp_path, tampered)
    tampered = json.loads(json.dumps(summary))
    tampered["groups"]["g3"]["levels"][TAG]["counts"]["n_fills"] += 1
    with pytest.raises(ValueError, match="成交明细"):
        cp.cell_local_facts(tmp_path, tampered)


def test_fold_facts_slice_every_fold_of_the_daily_series() -> None:
    view = cp.cell_view(_cell_summary(ce.find_cell(MATRIX, "p22_x_g3f3_x4")))
    folds = cp.fold_facts(view)
    assert list(folds) == [name for name, _, _ in cp.fold_windows()]
    assert sum(fold["n_days"]["median"] for fold in folds.values()) == N_DAYS and folds["折21"]["n_days"] == {"median": 92.0, "min": 92.0, "max": 92.0}
    assert all(set(fold) == {"n_days", "sharpe", "total_return", "start", "end"} for fold in folds.values())
    assert folds["折01"]["sharpe"]["max"] - folds["折01"]["sharpe"]["min"] > 0.0  # 三组各不相同


def test_equivalent_cells_pair_the_same_scenario_and_refuse_a_mismatch() -> None:
    registered = {cell.id: cell for cell in ce.all_cells(MATRIX)}
    cells = {cell_id: _cell_summary(cell) for cell_id, cell in registered.items() if cell.constrained}
    pairs = cp.equivalent_cells(registered, cells)
    first_tier = {
        cell.id for cell in registered.values()
        if cell.constrained and not cell.strict and not cell.identity and cell.capital == 1000.0 and cell.min_notional == 5.0 and cell.id.replace("k1000_u5", "k2000_u10") in registered
    }  # P1 两格受限复核只有 1,000 U，没有孪生格
    assert len(pairs) == len(first_tier) == 10  # 不豁免的补充格与收益率不变核对格不参与
    assert {item["cell"] for item in pairs} == first_tier
    assert all(item["twin"] == item["cell"].replace("k1000_u5", "k2000_u10") and item["ratio"] == 0.005 and item["max_abs_diff"] == 0.0 for item in pairs)
    tampered = json.loads(json.dumps(cells["p22_a_g3f3_k2000_u10"]))  # 同一情景的两次落盘日收益却不同
    tampered["groups"]["g2"]["levels"][TAG]["daily_returns"][3] += 1e-6
    with pytest.raises(ValueError, match="同一情景"):
        cp.equivalent_cells(registered, {**cells, "p22_a_g3f3_k2000_u10": tampered})


# ======================================================================================
# 四、合成入库树上的整份报告、拒绝路径、入口与落盘复现
# ======================================================================================
def _fingerprint(root: Path) -> dict[str, str]:
    """基准树的逐文件指纹（路径 → SHA-256）：模块结束时核对它一个字节都没被改过。"""
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*")) if path.is_file()}


_DISK: dict[str, Any] = {"baseline_bytes": 0, "baseline_files": 0, "overlays": []}  # 临时盘占用记录：基准树的表观大小，与每一份覆盖层硬链接了多少文件


@pytest.fixture(scope="module")
def landed_p22(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p22_tree")
    _fixture_tree(root)
    files = [path for path in root.rglob("*") if path.is_file()]
    _DISK.update(baseline_bytes=sum(path.stat().st_size for path in files), baseline_files=len(files), overlays=[])
    before = _fingerprint(root)
    yield root, cp.build_p22_report(root, created_at=FIXED, gate_1="passed", gate_1_note="fixture 通过", boot=SMALL_BOOT)
    assert _fingerprint(root) == before, "基准树被某个用例原地改写了（覆盖层的硬链接被截断写入会改到基准）：改写必须走 _replace_file"


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    return cp.build_p22_report(root, **kwargs)


def _replace_file(path: Path, write: Any) -> None:
    """在覆盖层里改写一个文件的唯一办法：写临时文件再改名——替换的只是本层的目录项。硬链接过的文件绝不原地截断写入（那会改到基准树）。"""
    tmp = path.with_name(path.name + ".editing")
    write(tmp)
    os.replace(tmp, path)


def _copy_tree(root: Path, tmp_path: Path) -> Path:
    """基准树的私有覆盖层（阶段二十二-FIX 返工 10）：目录是真的、文件是硬链接——零数据拷贝，删除 / 复制目录只动本层。
    复验时每份坏树都是整棵复制（45 份约 3.44 GB，小盘上直接写满）；文件系统不支持硬链接时才退回复制。"""
    copied = tmp_path / f"broken{len(list(tmp_path.iterdir()))}"
    copied.mkdir()
    linked = 0
    for source in sorted(root.rglob("*")):
        target = copied / source.relative_to(root)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        try:
            os.link(source, target)
            linked += 1
        except OSError:
            shutil.copy2(source, target)
    _DISK["overlays"].append((linked, sum(1 for path in copied.rglob("*") if path.is_file())))
    return copied


def _edit(path: Path, change: Any) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    _replace_file(path, lambda tmp: tmp.write_text(json.dumps(document), encoding="utf-8"))


def _edit_yaml(path: Path, change: Any) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(document)
    _replace_file(path, lambda tmp: tmp.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8"))


def _edit_cell(root: Path, cell_id: str, change: Any) -> None:
    _edit(root / cp.RUNS_DIR / cell_id / "summary.json", change)
    _reseal(root, cell_id)


def _edit_cell_snapshot(root: Path, cell_id: str, change: Any) -> None:
    _edit_yaml(root / cp.RUNS_DIR / cell_id / "config_snapshot.yaml", change)
    _reseal(root, cell_id)


def _edit_run(root: Path, run_id: str, change: Any) -> None:
    _edit(root / cp.c9.AI_DIR / run_id / "summary.json", change)


@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p22: tuple[Path, dict[str, Any]]) -> None:
    _, built = landed_p22
    data, markdown = built["data"], built["markdown"]
    kpi, boot, promo, gate7 = data["kpi"], data["bootstrap"], data["promotion"], data["gate7"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["n_cells"] == 78 and data["window"]["n_folds"] == 21 and data["recent"] == cp.RECENT and data["landed"] == cp.LANDED
    assert data["candidates"] == list(cp.CANDIDATES) and list(data["bootstrap"]) == [*cp.MAIN_CONTRASTS, *cp.DIAGNOSTIC_CONTRASTS] and len(data["bootstrap"]) == 23
    assert len(data["constrained_bootstrap"]) == 66 and len(data["constrained"]) == 67 and data["table_codes"] == list(cp.TABLE_CODES)
    twins = data["equivalent_cells"]  # 同一情景的两次独立落盘：逐对列出，报告里如实标注
    assert len(twins) == 10 and all(item["max_abs_diff"] == 0.0 and item["twin"] == item["cell"].replace("k1000_u5", "k2000_u10") for item in twins)
    assert "`p22_a_g3f3_k1000_u5` 与 `p22_a_g3f3_k2000_u10`（最小名义 / 权益 0.50%）" in markdown and "不是两份独立证据" in markdown
    assert cp.POOL_UNTIL == "阶段二十二" and f"只计 {cp.POOL_UNTIL} 及更早阶段入库的运行" in markdown  # 第七项的试验池只计到本阶段
    for code, (target, step, turnover, recent) in {**SPEC22, **SPEC_REF}.items():  # 每一场 / 格的总览数都回到登记的合成读数
        view = kpi[code]
        assert view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
    for item in data["constrained"]:  # 受限格：USDT 账本按资金档归一后回到「连续参照 − 0.05」
        if item["identity"]:
            continue
        target, step, turnover, recent = _spec_of(ce.find_cell(MATRIX, item["cell"]))
        view = kpi[item["cell"]]
        assert view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
        landed_summary = json.loads((landed_p22[0] / cp.RUNS_DIR / item["cell"] / "summary.json").read_text(encoding="utf-8"))
        assert view["fees"] == pytest.approx(0.4) and view["total_return"] == pytest.approx(
            float(np.median([_compounded(landed_summary["groups"][group]["levels"][TAG]["daily_returns"]) for group in landed_summary["groups"]]))
        )
    assert kpi[cp.IDENTITY_CELL]["sharpe"] == pytest.approx(SPEC_REF["G3F3-db06"][0], abs=1e-6)
    # 点估计 = 两场跨组中位数之差；全期与近 10 折各自的样本数
    assert boot[cp.MAIN_1]["full"]["sharpe"]["point"] == pytest.approx(kpi["B-G3F3"]["sharpe"] - kpi["G3F3-db06"]["sharpe"], abs=1e-12)
    assert boot[cp.MAIN_3]["full"]["sharpe"]["point"] == pytest.approx(0.35, abs=1e-6)
    assert boot[cp.MAIN_4]["recent"]["sharpe"]["point"] == pytest.approx(kpi["R2-db03"]["recent_sharpe"] - kpi["R1-db03"]["recent_sharpe"], abs=1e-12)
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS and item["recent"]["sharpe"]["n_days"] == RECENT_DAYS
               for item in (*boot.values(), *data["constrained_bootstrap"].values()))
    assert all(set(item["stable"]) == {"label", "code", "stable", "regression"} for item in boot.values())
    assert boot[STOP_CONTRAST]["stable"]["code"] == "regression" and boot[STABLE_CONTRAST]["stable"]["code"] == "stable"
    assert boot[cp.MAIN_1]["stable"]["code"] == "insufficient"  # +0.25 的全期区间跨 0：证据不足
    assert list(data["constrained_bootstrap"])[0] == "p22_a_g3f3_k1000_u5 − G3F3-db06" and list(data["constrained_bootstrap"])[-1] == "p22_r2_db06_k1000_u10 − R2-db06"
    # G2 六项：两套参照分别给出复核名单，分歧逐项列出；C 的一条账本记不适用、不记通过
    assert promo["review_list"] == {"vs_registered": REVIEW_REGISTERED_22, "vs_new_baseline": REVIEW_NEW_BASELINE_22}
    assert promo["vs_registered"]["sharpe"] == pytest.approx(0.963, abs=1e-6) and promo["vs_new_baseline"]["spread"] == pytest.approx(0.124, abs=1e-6)
    for cand in cp.SINGLE_LEDGER:
        check = promo["candidates"][cand]["vs_registered"]["checks"]["seed_range"]
        assert check["passed"] is False and check["not_applicable"] is True and check["value"] == 0.0
    assert sorted(promo["divergence"]) == sorted(set(REVIEW_REGISTERED_22) - set(REVIEW_NEW_BASELINE_22))
    assert sorted(promo["item_divergence"]) == ITEM_DIVERGENT_22
    assert promo["candidates"]["D-G3F3"]["vs_registered"]["failed"] == ["turnover"]
    assert promo["candidates"]["D-G3F3"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "seed_range", "turnover"]
    assert promo["candidates"]["C-T2"]["vs_registered"]["failed"] == ["seed_range"] and promo["candidates"]["C-T2"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "seed_range"]
    assert promo["candidates"]["R2-db06"]["vs_new_baseline"]["n_core_passed"] == 6 and promo["candidates"]["B-G3F3"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "seed_range"]
    assert data["correlation"]["complete"] and all(data["correlation"]["by_code"][cand]["n_days"] == data["correlation"]["rule"]["n_days"] for cand in cp.CANDIDATES)
    # 6 相位下限、第七项观察门槛（扫描口径与修正口径）
    assert data["phase_floor"]["B-G3F3"] is None and data["phase_floor"]["D-G3F3"] == pytest.approx(SPEC22["D-G3F3"][0], abs=1e-6)
    assert data["phase_floor"][cp.REGISTERED] == pytest.approx(0.963, abs=1e-6)
    pool, corrected = gate7["pool"], gate7["corrected"]
    assert set(gate7["by_code"]) == set(cp.P1_RUNS) and all(fact["n_units"] == 3 and fact["unit"] == "g2" for fact in gate7["by_code"].values())
    assert all(fact["passed"] == (fact["dsr_neff"] >= cp.DSR_PASS) and fact["passed_nraw"] == (fact["dsr_nraw"] >= cp.DSR_PASS) for fact in gate7["by_code"].values())
    assert gate7["n_passed"] == sum(gate7["by_code"][code]["passed"] for code in cp.P1_RUNS)
    assert gate7["n_all_groups_passed"] == sum(gate7["by_code"][code]["all_groups_passed"] for code in cp.P1_RUNS)
    assert corrected["pool"]["n_raw"] == pool["n_raw"] - 3 and corrected["pool"]["n_runs"] == pool["n_runs"] - 1
    assert set(corrected["by_code"]) == {"R1-db03"} and corrected["by_code"]["R1-db03"]["passed"] == (corrected["by_code"]["R1-db03"]["dsr_neff"] >= cp.DSR_PASS)
    assert (gate7["duplicate_series_in_scan"], gate7["independent_trainings"], gate7["evaluation_variants"], gate7["replay_cells_outside_pool"]) == (3, 1, 2, 78)
    assert corrected["folded_run"] == cp.LANDED["R2-db03"]
    # 各路径的细节
    budget = data["budget"]["B-G3F3"]
    assert budget["capital"] == 1.0 and len(budget["subs"]) == 6 and budget["subs"][4]["phase"] == 16 and budget["subs"][4]["orders"] == 641.0
    assert budget["median"]["n_budget_netted_fills"] == 2910.0 and budget["median"]["internal_offset_notional"] == pytest.approx(5.0) and budget["max_mtm_leverage"] == 0.99
    assert budget["max_sub_symbol_weight"] == pytest.approx(0.158)  # 各组里的最大值
    assert set(data["budget"]) == {code for code in cp.CONTINUOUS if code.startswith("B-")} | {item["cell"] for item in data["constrained"] if item["path"] == "B"}
    assert data["budget"]["p22_b_g2_k3000_u5"]["median"]["internal_offset_notional"] == pytest.approx(5.0)
    assert set(data["nine"]) == set(cp.SINGLE_LEDGER) and data["nine"]["C-T2"]["loo_range"] == pytest.approx(0.13) and data["nine"]["C-G3F3"]["n_markers"] == 189
    blocked = data["blocked"]["p22_a_g3f3_k1000_u5"]
    assert (blocked["n_orders_requested"], blocked["rejected/count"], blocked["rejected_by_kind"]["open"]["count"], blocked["simulated"]) == (4100.0, 44.0, 33.0, [])
    assert len(data["blocked"]) == 66 and cp.IDENTITY_CELL not in data["blocked"]
    single = data["blocked"]["p22_c_t2_k1000_u10"]  # 单组格：中位数就是那一组
    assert (single["n_orders_requested"], single["rejected/count"], single["rejected_by_kind"]["open"]["count"]) == (4000.0, 40.0, 30.0)
    for fact in data["p0a"].values():  # 三对组合计：开仓门槛 135 / 165 段、4500 / 5100 天、绝对权益差均值 0.7
        assert fact["n_verdict_entry"] == 3 and fact["n_pairs"] == 3 and fact["top_stage"] == cp.ENTRY_STAGE
        assert fact["entry"]["episode_share"] == pytest.approx(135.0 / 165.0) and fact["entry"]["days_share"] == pytest.approx(4500.0 / 5100.0)
        assert fact["entry"]["abs_equity_diff_share"] == pytest.approx(0.7) and fact["same_best_epoch_folds"] == {group: 3 for group in GROUPS}
        assert fact["best_epoch_range_median"] == 2.0 and fact["sharpe"] == pytest.approx(kpi[fact["view"]]["sharpe"])
    one = data["training"]["R1-db03"]
    picks = [_pick(k) for k in range(21)]
    assert set(data["training"]) == set(cp.TRAINED_RUNS) and one["n_fits"] == 189 and one["workers"] == 3
    assert one["n_diverged"] == 9 * sum(pick["diverged"] for pick in picks) and one["huber_best_median"] == 3.0 and one["trade_best_median"] == 4.0
    assert one["val_decisions"] == {str(hour): float(28 + hour % 5) for hour in cp.PHASES} and data["training"]["R0"]["n_diverged"] is None
    # 防空仓清单、逐折切片、稳健性、收益率不变核对
    assert data["local_facts_complete"]["B-G3F3"] and data["anti_flat"]["B-G3F3"]["holding_share"] == pytest.approx(0.8) and data["anti_flat"]["B-G3F3"]["n_fills"] == 10
    assert not data["local_facts_complete"]["C-G3F3"] and data["anti_flat"]["C-G3F3"]["n_fills"] is None and data["anti_flat"]["C-G3F3"]["max_drawdown"] is not None
    assert all(data["local_facts_complete"][code] for code in (*cp.LANDED, *cp.REF_RUNS, cp.REGISTERED))
    assert sum(fold["n_days"]["median"] for fold in data["folds"]["R1-db03"].values()) == N_DAYS and len(data["folds"]["B-T2"]) == 21
    assert data["robustness"]["R1-db03"]["cost"]["maker"]["sharpe"] == pytest.approx(SPEC22["R1-db03"][0] * 1.1, abs=1e-6)
    assert data["robustness"]["B-G3F3"]["phases"] == {} and data["robustness"]["R1-db03"]["eras"][cp.RECENT]["n_days"]["median"] == RECENT_DAYS
    identity = data["identity"]
    assert identity["cell"] == cp.IDENTITY_CELL and identity["reference"] == "G3F3-db06" and len(identity["checks"]) == 3
    assert identity["kpi"]["sharpe"] == pytest.approx(SPEC_REF["G3F3-db06"][0], abs=1e-6) and data["identity_max"] < 1e-9
    # 首页四问与建议清单
    answers, decisions = data["answers"], data["decisions"]
    # 合成树的 T3_ASVOL 登记在开发窗内：相关性证据齐全，G2 第 5 项照常判定，suspended 为 None
    assert set(answers) == set(QUESTIONS) and set(decisions) == {"keep", "stop", "data_needed", "note", "suspended"} and len(decisions["data_needed"]) == 3
    assert decisions["suspended"] is None and promo["suspension"]["active"] is False and data["seal_check"]["sealed"] is True and data["seal_check"]["checked_inputs"] == 86
    assert decisions["keep"] == sorted(set(REVIEW_REGISTERED_22) | set(REVIEW_NEW_BASELINE_22)) and decisions["stop"] == [STOP_CONTRAST]
    assert "四条对象新起段数最多的环节都是「分数过开仓门槛」" in answers["seed"] and "不适用" in answers["seed"] and "3 / 3 对" in answers["seed"]
    assert all(code in answers["seed"] for code in cp.P0A_VIEW) and "G3F3 三对组合计" in answers["seed"]  # 四条对象都列了
    assert "+0.250 [" in answers["budget"] and "没有放大账户" in answers["budget"]
    assert "p22_a_g3f3_k1000_u5（A · G3F3-db06，5 U）" in answers["blocked"] and "p22_r1_db06_k1000_u5（A · R1-db06" in answers["blocked"]
    assert "模拟了数量步长或保证金的格：没有" in answers["blocked"] and "本轮不执行" in answers["blocked"] and "p22_a_g3f3_k1000_cont 与已入库" in answers["blocked"]
    assert "+0.350 [" in answers["reward"] and "+0.050 [" in answers["reward"] and "--workers 3" in answers["reward"]
    assert all("nan" not in text.lower() and "None" not in text for text in answers.values())
    assert_tables_well_formed(markdown)
    for text in ("## 0. 首页直答", "### 4.1 主检验", "### 4.3 受限对连续", "### 5.2 C（九种子集成）", "### 6.2 逐折净夏普", "## 7. 登记核对", "## 8. 口径说明"):
        assert text in markdown
    assert "| R1-db03 |" in markdown and "| 折01 |" in markdown and "不适用（B 不做单相位）" in markdown and "nan" not in markdown.lower()
    assert _rows_between(markdown, "## 2. ", "## 3. ") == 67 and _rows_between(markdown, "### 4.3 ", "## 5. ") == 66  # 66 个受限格 + 收益率不变核对行
    assert _rows_between(markdown, "### 4.1 ", "### 4.2 ", "| ") == 5 and _rows_between(markdown, "### 4.2 ", "### 4.3 ", "| ") == 22  # 表头两行 + 主检验三行 / 诊断二十行


def _rows_between(markdown: str, start: str, end: str, prefix: str = "| p22_") -> int:
    """Markdown 里两个小节标题之间以 ``prefix`` 开头的表行数。"""
    section = markdown.split(start, 1)[1].split(end, 1)[0]
    return sum(1 for line in section.splitlines() if line.startswith(prefix))


def _tamper_fills(root: Path) -> None:
    path = root / ce.DETAIL_DIR / "p22_b_g3f3" / "fills_g1.csv"
    frame = pl.read_csv(path).with_columns((pl.col("notional") * 1.01).alias("notional"))
    _replace_file(path, frame.write_csv)


# 每一种篡改 → (在哪一道被拒绝, 改法, 应当抛出的异常, 报错原文里必须出现的片段)。
#
# 返工复验 · 测试精简实验 1：把「单格 / 单场的错误」与「整份报告的接线」拆开。此前每一种篡改都建一份硬链接覆盖层、再把整份报告重建一遍
# （56 种 × 约 5 秒 = 293 个 worker 秒，占 Gate 1 档全部用例耗时的近一成），可其中一大半检验的只是「check_inputs 逐格调用的 _check_cell /
# 逐场调用的 check_run_series 认不认得这种错」。现在按「错误在哪一道被拒绝」分类：
#   * "cell"      这一格的汇总被改：把改过的汇总直接交给 _check_cell（内存里改，不建覆盖层、不重建报告）；
#   * "snapshot"  这一格的配置快照被改：同上，快照文档在内存里改（拦截 _yaml）；
#   * "run"       入库运行的汇总被改：交给 check_inputs 逐场调用的 check_run_series；
#   * "inputs"    要把全部输入放在一起才看得出的错误（恒等式总额、跨场声明、窗口、运行快照）：交给 check_inputs（内存里改）；
#   * "wiring"    只能走整条链路的（缺格 / 多格、矩阵文件、本地明细、P0-A、正式参照）：硬链接覆盖层 + 整份报告重建，照旧。
# 测试 ID 一个没变（同一个参数化函数、同一组名字）；「整份报告确实把每个从盘上读出来的汇总交给 _check_cell / check_run_series」另由
# test_the_report_builder_hands_every_loaded_input_to_its_content_check 守住。
# 改法：cell / snapshot / run 是 (格或运行, 对深拷贝的改动)；inputs 是 ("landed" | "snapshot" | "cell", 运行或格, 对深拷贝的改动)；wiring 是对覆盖层的改动。
REFUSALS: dict[str, tuple[str, Any, type[Exception], str]] = {
    "window": ("cell", ("p22_b_g3f3", lambda s: s["window"].update(end="2026-06-30T23:00:00+00:00")), ValueError, "窗口"),
    "capital": ("cell", ("p22_a_g3f3_k1000_u5", lambda s: s.update(capital=2000.0)), ValueError, "资金档"),
    "path_switch": ("cell", ("p22_b_g3f3", lambda s: s["path_switch"].update(phase_budget=[0, 12])), ValueError, "路径开关"),
    "d_switch": ("cell", ("p22_d_g3f3", lambda s: s["path_switch"].update(resize_fraction=None)), ValueError, "路径开关"),
    "a_switch": ("cell", ("p22_x_t2_x6", lambda s: s["path_switch"].update(resize_fraction=0.5)), ValueError, "不该带路径开关"),
    "nine_fingerprint": ("cell", ("p22_c_t2", lambda s: s["nine_seed"].update(fingerprint="0" * 32)), ValueError, "输入指纹"),
    "nine_markers": ("cell", ("p22_c_g3f3", lambda s: s["nine_seed"].update(n_markers=188)), ValueError, "输入指纹"),
    "identity_differs": ("cell", (cp.IDENTITY_CELL, lambda s: s["identity_check"]["g2"].update(sharpe_diff=1e-3)), ValueError, "收益率变了"),
    "risk_budget": ("cell", ("p22_x_t2_x6", lambda s: s["rules"].update(net_exposure_cap=0.3)), ValueError, "风险预算"),
    "weak_filter": ("cell", ("p22_x_t2_x6", lambda s: s["rules"].update(weak_entry_filter_quantile=0.1)), ValueError, "弱信号滤网"),
    "p0_switch": ("cell", ("p22_x_t2_x6", lambda s: s["switches"].update(order_review_conservative=False)), ValueError, "统一 P0"),
    "tier": ("cell", ("p22_x_t2_x6", lambda s: s["rules"].update(entry_thresh=0.002)), ValueError, "执行档"),
    "snapshot_capital": ("snapshot", ("p22_b_g3f3", lambda d: d["cell"].update(capital=2000.0)), ValueError, "快照格定义"),
    "snapshot_calendar": ("snapshot", ("p22_b_g3f3", lambda d: d["resolved"]["folds"].update(test_months=2)), ValueError, "折日历"),
    "snapshot_sealed": ("snapshot", ("p22_b_g3f3", lambda d: d["resolved"]["data"].update(sealed_from="2026-07-01 00:00:00")), ValueError, "封存起点"),
    # 阶段二十二-FIX P0-2：逐组逐档日收益序列的严格核验——末日记成 2026-06-01、重复日期、缺口、乱序、NaN / Inf、复利与入库总收益不一致、天数不足
    "daily_sealed_end": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g2"]["levels"][TAG]["daily_dates"].__setitem__(-1, "2026-06-01")), ValueError, "越过封存起点"),
    "daily_duplicate": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g1"]["levels"]["0.1500%"]["daily_dates"].__setitem__(10, cp.DEV_CALENDAR[9])), ValueError, "重复日期"),
    "daily_gap": (
        "cell", ("p22_d_g3f3", lambda s: (s["groups"]["g3"]["levels"][TAG]["daily_dates"].pop(100), s["groups"]["g3"]["levels"][TAG]["daily_returns"].pop(100))),
        ValueError, "天数",
    ),
    "daily_disorder": (
        # 交换相邻两天的日期：起止与天数都不变，只有日历的逐日核对能认出乱序
        "cell", ("p22_d_g3f3", lambda s: s["groups"]["g1"]["levels"][TAG]["daily_dates"].__setitem__(
            slice(200, 202), list(reversed(s["groups"]["g1"]["levels"][TAG]["daily_dates"][200:202])),
        )),
        ValueError, "乱序",
    ),
    "daily_nan": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g2"]["levels"][TAG]["daily_returns"].__setitem__(7, float("nan"))), ValueError, "NaN / Inf"),
    "daily_inf": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g2"]["levels"]["maker"]["daily_returns"].__setitem__(7, float("inf"))), ValueError, "NaN / Inf"),
    "daily_compound": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g1"]["levels"][TAG]["daily_returns"].__setitem__(3, 0.01)), ValueError, "复利总收益"),
    "daily_short": (
        "cell", ("p22_d_g3f3", lambda s: (s["groups"]["g1"]["levels"][TAG]["daily_dates"].pop(), s["groups"]["g1"]["levels"][TAG]["daily_returns"].pop())),
        ValueError, "天数",
    ),
    # 阶段二十二-FIX P1-4：账务恒等式误差必须登记在册、是有限的非负实数——缺证不再当成 0 放行（入库运行同样核验）
    "identity_missing": ("cell", ("p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].pop("identity_error")), ValueError, "没有登记账务恒等式误差"),
    "identity_null": (
        "cell", ("p22_a_g3f3_k1000_u5", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error=None)), ValueError, "没有登记账务恒等式误差",
    ),
    "identity_negative": ("cell", ("p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error=-1e-12)), ValueError, "为负"),
    "identity_nan": ("cell", ("p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error=float("nan"))), ValueError, "不是有限数"),
    "identity_inf": ("cell", ("p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error=float("-inf"))), ValueError, "不是有限数"),
    "identity_string": ("cell", ("p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error="1e-12")), ValueError, "不是数"),
    # 返工 07：集成组与成本档的期望来自登记矩阵（格与入库运行同样核验）、日收益与日期一对一、每一档的指标由日收益重算
    "drop_group_cell": ("cell", ("p22_b_t2", lambda s: s["groups"].pop("g3")), ValueError, "drop_group"),
    "trailing_zero_cell": ("cell", ("p22_d_g3f3", lambda s: s["groups"]["g1"]["levels"][TAG]["daily_returns"].append(0.0)), ValueError, "trailing_zero"),
    "fake_sharpe_cell": (
        "cell", ("p22_b_g3f3", lambda s: s["groups"]["g2"]["levels"][TAG]["metrics"].update(sharpe=s["groups"]["g2"]["levels"][TAG]["metrics"]["sharpe"] + 0.1)),
        ValueError, "fake_sharpe",
    ),
    "r1_daily_sealed_end": ("run", ("p22_r1_six", lambda s: s["runs"]["g3"]["levels"][TAG]["daily_dates"].__setitem__(-1, "2026-06-01")), ValueError, "越过封存起点"),
    "r1_identity": ("run", ("p22_r1_six", lambda s: s["runs"]["g1"]["levels"][TAG].update(identity_error=1e-6)), ValueError, "恒等式"),
    "r1_identity_missing": ("run", ("p22_r1_six", lambda s: s["runs"]["g1"]["levels"][TAG].pop("identity_error")), ValueError, "没有登记账务恒等式误差"),
    "drop_group_run": ("run", ("p22_r1_six", lambda s: (s["seeds"].pop(1), s["runs"].pop("g2"))), ValueError, "drop_group"),
    "cost_tier_run": (
        "run", ("p22_r1_six", lambda s: (s["cost"]["order"].pop(), [s["runs"][g]["levels"].pop("maker") for g in s["seeds"]])), ValueError, "成本档",
    ),
    "fake_sharpe_run": ("run", ("p22_r2_six", lambda s: s["runs"]["g3"]["levels"][TAG]["metrics"].update(ann_vol=0.123)), ValueError, "fake_sharpe"),
    # 返工复验 D：每一个带日收益序列的成本档都重算展示指标（非基准档同样核验）；缺一个必需指标同样拒绝
    "missing_metric_run_tier": (
        "run", (cp.LANDED["T2-db06"], lambda s: s["runs"]["g1"]["levels"]["maker"]["metrics"].pop("calmar")), ValueError, "没有登记必需的指标.*calmar",
    ),
    # 要把全部输入放在一起才看得出的错误：恒等式总额（_check_cell 只返回误差，门槛在 check_inputs）、同一对象各路径的预测指纹、跨场声明、窗口、
    # 运行的配置快照、同一情景的两格
    "identity_error": ("inputs", ("cell", "p22_x_t2_x6", lambda s: s["groups"]["g1"]["levels"][TAG].update(identity_error=1e-6)), ValueError, "恒等式"),
    "sha": (  # 同一对象各路径的预测指纹要互相一致：错在「这一格与同一对象的别的格不同」，单独看这一格看不出来
        "inputs", ("cell", "p22_a_g3f3_k1000_u5", lambda s: s["prediction_sha256"].update(g1="ff" * 16)), ValueError, "指纹或来源不一致",
    ),
    "reused_alt": ("inputs", ("landed", "p22_r2_six", lambda s: s.update(reused_alt=False)), ValueError, "--reuse-alt"),
    "reused_dir": ("inputs", ("landed", "p22_r2_six", lambda s: s.update(reused_predictions_from={"dir": "outputs/other"})), ValueError, "并行选轮预测"),
    "r1_reuse": ("inputs", ("landed", "p22_r1_six", lambda s: s.update(reused_predictions_from={"dir": "outputs/x"})), ValueError, "预测复用"),
    "r1_selection": ("inputs", ("landed", "p22_r1_six", lambda s: s.pop("trade_selection")), ValueError, "选轮登记"),
    "r1_declared": ("inputs", ("landed", "p22_r1_six", lambda s: s["model"].update(trade_phases={"hours": [0]})), ValueError, "六时点交易项训练"),
    "r1_window": ("inputs", ("landed", "p22_r1_six", lambda s: s["window"].update(oos_end="2026-06-30T23:00:00+00:00")), ValueError, "窗口"),
    "r1_sealed": ("inputs", ("landed", "p22_r1_six", lambda s: s["window"].update(panel_end="2026-07-31T23:00:00+00:00")), ValueError, "封存起点"),
    "r1_snapshot": ("inputs", ("snapshot", "p22_r2_six", lambda d: d["config"]["model"]["params"].update(select_by_trade=False)), ValueError, "并行选轮"),
    "r1_calendar": ("inputs", ("snapshot", "p22_r1_six", lambda d: d["config"]["folds"].update(test_months=1)), ValueError, "折日历"),
    "landed_calendar": ("inputs", ("snapshot", cp.LANDED["G3F3-db06"], lambda d: d["config"]["folds"].pop("test_months")), ValueError, "折日历"),
    "twin_returns": (
        # 交换两天的日收益：复利总收益、净夏普、年化波动都不变（否则先被逐组逐档的复利 / 指标重算核验拒绝），只有「同一情景逐位相同」
        # 这一道会拒绝它（最大回撤随次序变，所以指标按交换后的序列重算）
        "inputs", ("cell", "p22_d_t2_k2000_u10", lambda s: (
            s["groups"]["g3"]["levels"][TAG]["daily_returns"].__setitem__(slice(5, 7), list(reversed(s["groups"]["g3"]["levels"][TAG]["daily_returns"][5:7]))),
            _resync(s["groups"]["g3"]["levels"][TAG], s["groups"]["g3"]["levels"][TAG]["daily_returns"]),
        )),
        ValueError, "同一情景",
    ),
    # 只能走整条链路的：落盘状态（缺格 / 多格）、矩阵文件、本地明细、P0-A、正式参照（在报告装配里核对）
    "missing_cell": ("wiring", lambda root: shutil.rmtree(root / cp.RUNS_DIR / "p22_d_t2_k3000_u10"), FileNotFoundError, "缺"),
    "extra_cell": ("wiring", lambda root: shutil.copytree(root / cp.RUNS_DIR / "p22_d_t2_k3000_u10", root / cp.RUNS_DIR / "p22_extra"), FileNotFoundError, "多"),
    "matrix": ("wiring", lambda root: _edit_yaml(root / ce.MATRIX_PATH, lambda d: d.update(phases=[0, 12])), ValueError, "格清单"),
    "p0a": ("wiring", lambda root: (root / cp.OUT_DIR / f"{cp.P0A_REPORT}.json").unlink(), FileNotFoundError, "P0-A"),
    "details": ("wiring", lambda root: _tamper_fills(root), ValueError, "成交名义之和"),
    "fake_sharpe_registered_tier": (
        "wiring", lambda root: _edit_run(root, cp.REGISTERED_RUN, lambda s: s["runs"]["g2"]["levels"]["0.1000%"]["metrics"].update(sharpe=9.9)),
        ValueError, "fake_sharpe.*0.1000% 档",
    ),
}

# 落盘状态不是 completed 的格（不重打标记）：一个字节都不读（``current_reports``）→ (改法, 报错里必须出现的落盘状态原因)
UNTRUSTED: dict[str, tuple[Any, str]] = {
    "marker_missing": (lambda root: (root / cp.RUNS_DIR / "p22_b_t2" / ce.COMPLETE_MARK).unlink(), "历史产物清单"),
    "summary_edited": (
        lambda root: _replace_file(root / cp.RUNS_DIR / "p22_b_t2" / "summary.json", lambda tmp: tmp.write_bytes((root / cp.RUNS_DIR / "p22_b_t2" / "summary.json").read_bytes() + b" ")),
        "落盘之后被改过",
    ),
    "report_missing": (lambda root: (root / cp.RUNS_DIR / "p22_b_t2" / "summary.md").unlink(), "recoverable"),
    "marker_garbage": (
        lambda root: _replace_file(root / cp.RUNS_DIR / "p22_b_t2" / ce.COMPLETE_MARK, lambda tmp: tmp.write_text("{", encoding="utf-8")), "完成标记读不出",
    ),
    "snapshot_swapped": (
        lambda root: _replace_file(
            root / cp.RUNS_DIR / "p22_b_t2" / "config_snapshot.yaml",
            lambda tmp: tmp.write_bytes((root / cp.RUNS_DIR / "p22_b_g3f3" / "config_snapshot.yaml").read_bytes()),
        ),
        "与完成标记对不上",
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(UNTRUSTED))
def test_report_reads_no_cell_whose_landing_state_is_not_completed(landed_p22: tuple[Path, dict[str, Any]], tmp_path: Path, name: str) -> None:
    """``current_reports``：没有完成标记又不在历史产物清单里、落盘之后被改过、只差派生文件、标记读不出、派生文件被换——状态都不是 completed，不读。"""
    root, built = landed_p22
    copied = _copy_tree(root, tmp_path)
    mutate, why = UNTRUSTED[name]
    mutate(copied)
    for attempt in (lambda: cp.load_cells(copied), lambda: _rebuild(copied)):
        with pytest.raises(ValueError, match="current_reports") as refused:
            attempt()
        assert why in str(refused.value) and f"{ce.STATE_COMPLETED}：不读取" in str(refused.value)
    assert built["data"]["n_cells"] == 78 and built["data"]["input_trust"]["current_reports"] == {"sealed": 78, "legacy": 0}


def test_input_trust_helpers_take_the_expected_sets_from_the_registry_and_recompute_metrics_from_the_series() -> None:
    assert cp.expected_groups(MATRIX) == ["g1", "g2", "g3"] and cp.expected_groups(MATRIX, nine=True) == ["g9"]
    with pytest.raises(ValueError, match="集成组"):
        cp.expected_groups({**MATRIX, "groups": MATRIX["groups"][:2]})
    cp.check_groups("一场", ["g1", "g2", "g3"], cp.expected_groups(MATRIX))
    for actual in (["g1", "g2"], ["g1", "g2", "g3", "g4"], ["g3", "g2", "g1"], ["g1", "g1", "g3"], []):  # 少一组 / 多一组 / 换序 / 重名 / 全丢
        with pytest.raises(ValueError, match="drop_group"):
            cp.check_groups("一场", actual, cp.expected_groups(MATRIX))
    cp.check_cost_tiers("一场", {"levels": list(FACTORS), "base_tag": TAG}, list(FACTORS))
    for cost in ({"levels": [TAG], "base_tag": TAG}, {"levels": list(FACTORS)[:-1], "base_tag": TAG}, {"levels": list(FACTORS), "base_tag": "maker"}):
        with pytest.raises(ValueError, match="成本档"):
            cp.check_cost_tiers("一场", cost, list(FACTORS))
    values = T20C._tuned(np.random.default_rng(7).normal(0.0, 0.01, 400), 1.25)
    metrics = {**T20C._level(1.25, 1.0, 0.8, 0.4, 0.3)["metrics"], "total_return": _compounded(values), "n_days": 400}  # 手填的年化波动 0.1 / 最大回撤
    with pytest.raises(ValueError, match="fake_sharpe.*ann_return"):  # 手填的年化收益 ret / 5.25 与序列的复利年化不同（年化波动 / 最大回撤同理）
        cp.verify_series_metrics("一场的 g1 组基准档", {"metrics": metrics, "daily_returns": values})
    again = cp.recomputed_metrics(values)
    assert again["sharpe"] == pytest.approx(1.25, abs=1e-9) and again["n_days"] == 400 and set(again) == {*cp.RECOMPUTED, "total_return", "n_days"}
    metrics.update(again)
    assert cp.verify_series_metrics("一场的 g1 组基准档", {"metrics": metrics, "daily_returns": values}) == again
    for key, value in (("sharpe", 9.9), ("max_drawdown", -0.5), ("total_return", 0.0), ("n_days", 399), ("win_rate", None)):
        with pytest.raises(ValueError, match=f"fake_sharpe.*{key}"):
            cp.verify_series_metrics("一场的 g1 组基准档", {"metrics": {**metrics, key: value}, "daily_returns": values})
    assert cp.REQUIRED_METRICS == (*cp.RECOMPUTED, "total_return") and cp.REPLAY_REQUIRED == ("sharpe", "total_return", "ann_return", "ann_vol", "max_drawdown")
    flat = {key: again[key] for key in cp.REPLAY_REQUIRED} | {"worst_month": -0.05, "net": 0.8}  # P0 重放的平铺结构：replay_view 展示的、能由日收益重算的那几个
    assert cp.verify_series_metrics("重放", {**flat, "daily_returns": values}) == again
    with pytest.raises(ValueError, match="fake_sharpe"):
        cp.verify_series_metrics("重放", {**flat, "sharpe": 1.0, "daily_returns": values})
    with pytest.raises(ValueError, match="fake_sharpe.*没有登记必需的指标.*ann_vol"):  # 紧凑结构缺一个能重算的展示指标：不再「没有就跳过」
        cp.verify_series_metrics("重放", {**{key: value for key, value in flat.items() if key != "ann_vol"}, "daily_returns": values})
    with pytest.raises(ValueError, match="fake_sharpe.*没有登记必需的指标.*calmar"):  # 入库汇总的结构缺 calmar
        cp.verify_series_metrics("一场", {"metrics": {key: value for key, value in metrics.items() if key != "calmar"}, "daily_returns": values})


@pytest.mark.parametrize("key", ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate", "total_return"))  # = cp.REQUIRED_METRICS
def test_a_cost_tier_with_a_daily_series_must_register_and_match_every_required_metric(key: str) -> None:
    """返工复验 D（参数化的小成本档样本）：非基准档带日收益序列时，登记的每个必需指标都必须在、且与日收益重算逐项相同。"""
    values = T20C._tuned(np.random.default_rng(11).normal(0.0, 0.01, 400), 1.1)
    metrics = {**cp.recomputed_metrics(values), "worst_month": -0.05}

    def levels(tag: str, block: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {t: (block if t == tag else T20C._level(0.5, 1.0, 0.8, 0.4, 0.3)) for t in FACTORS}  # 没有序列的档不在核验范围内

    for tag in ("0.0500%", "maker"):
        assert cp.verify_tier_metrics("一场的 g1 组", levels(tag, {"metrics": dict(metrics), "daily_returns": values}), [tag]) == 1
        wrong = 9.9 if key != "max_drawdown" else -9.9
        with pytest.raises(ValueError, match=f"fake_sharpe.*{tag} 档.*{key}"):
            cp.verify_tier_metrics("一场的 g1 组", levels(tag, {"metrics": {**metrics, key: wrong}, "daily_returns": values}), [tag])
        with pytest.raises(ValueError, match=f"fake_sharpe.*{tag} 档.*没有登记必需的指标.*{key}"):
            cp.verify_tier_metrics("一场的 g1 组", levels(tag, {"metrics": {k: v for k, v in metrics.items() if k != key}, "daily_returns": values}), [tag])
    with pytest.raises(ValueError, match="fake_sharpe.*没有登记必需的指标") as refused:  # 缺的逐个列出来，不替人猜
        cp.verify_series_metrics("一场的 g1 组", {"metrics": {k: v for k, v in metrics.items() if k in ("sharpe", "total_return", "n_days")}, "daily_returns": values})
    assert sorted(str(refused.value).split("[")[1].split("]")[0].replace("'", "").split(", ")) == sorted(set(cp.REQUIRED_METRICS) - {"sharpe", "total_return"})


def test_a_registered_cost_tier_without_a_daily_series_is_refused() -> None:
    """登记了成本档却没有日收益序列：展示用的指标无从重算，直接拒绝（不是跳过）。"""
    values = T20C._tuned(np.random.default_rng(11).normal(0.0, 0.01, 400), 1.1)
    good = {"metrics": cp.recomputed_metrics(values), "daily_returns": values}
    assert cp.verify_tier_metrics("一场的 g1 组", {"0.0500%": good, "maker": T20C._level(0.5, 1.0, 0.8, 0.4, 0.3)}, ["0.0500%"]) == 1  # 不在清单里的档不管
    with pytest.raises(ValueError, match="fake_sharpe.*maker 档没有日收益序列"):
        cp.verify_tier_metrics("一场的 g1 组", {"0.0500%": good, "maker": T20C._level(0.5, 1.0, 0.8, 0.4, 0.3)}, ["0.0500%", "maker"])
    with pytest.raises(ValueError, match="maker 档没有日收益序列"):
        cp.require_series("一场的 g1 组", {"0.0500%": good, "maker": T20C._level(0.5, 1.0, 0.8, 0.4, 0.3)}, ["0.0500%", "maker"])
    assert cp.require_series("一场的 g1 组", {"0.0500%": good}, ["0.0500%"]) is None


def test_identity_error_must_be_registered_finite_and_non_negative() -> None:
    """阶段二十二-FIX P1-4 的判定函数本身：按资金档归一；缺证 / 负数 / 非有限数 / 非数值一律拒绝。"""
    assert cp._identity_error({"identity_error": 5e-7}, "x", 1000.0) == pytest.approx(5e-10, rel=1e-12) and cp._identity_error({"identity_error": 0.0}, "x") == 0.0
    for block, match in [
        ({}, "没有登记"), ({"identity_error": None}, "没有登记"), ({"identity_error": -1e-12}, "为负"), ({"identity_error": float("nan")}, "不是有限数"),
        ({"identity_error": float("inf")}, "不是有限数"), ({"identity_error": "1e-12"}, "不是数"), ({"identity_error": True}, "不是数"),
    ]:
        with pytest.raises(ValueError, match=match):
            cp._identity_error(block, "x")


class _Inputs:
    """基准树上的全部输入（每个 worker 只读一次）：矩阵、登记的格、落盘标记、78 格汇总、入库运行汇总。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.matrix = ce.load_matrix(root)
        self.registered = {cell.id: cell for cell in ce.all_cells(self.matrix)}
        self.markers = cp.cell_markers(root, self.matrix)
        self.cells = cp.load_cells(root, markers=self.markers)
        self.landed = {code: cp._summary(root, run_id) for code, run_id in cp.LANDED.items()}


@pytest.fixture(scope="module")
def landed_inputs(landed_p22: tuple[Path, dict[str, Any]]) -> _Inputs:
    return _Inputs(landed_p22[0])


def _with_snapshot(monkeypatch: pytest.MonkeyPatch, path: Path, change: Any) -> None:
    """在内存里改一份配置快照：拦截 ``compare_p22._yaml``，问到这份快照就返回改过的文档，其余照旧读盘。"""
    real = cp._yaml
    document = real(path)
    change(document)
    monkeypatch.setattr(cp, "_yaml", lambda asked: copy.deepcopy(document) if asked == path else real(asked))


def _refused_in_memory(inputs: _Inputs, where: str, target: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """把一种篡改送到它该被拒绝的那一道（见 REFUSALS 上面的分类）；内存里改，不建覆盖层、不重建报告。"""
    root = inputs.root
    if where == "cell":
        cell_id, change = target
        altered = copy.deepcopy(cp.ec._read_summary(root / cp.RUNS_DIR / cell_id / "summary.json"))
        change(altered)
        cp._check_cell(root, inputs.registered[cell_id], altered, inputs.matrix, {}, [])
    elif where == "snapshot":
        cell_id, change = target
        _with_snapshot(monkeypatch, root / cp.RUNS_DIR / cell_id / "config_snapshot.yaml", change)
        cp._check_cell(root, inputs.registered[cell_id], cp.ec._read_summary(root / cp.RUNS_DIR / cell_id / "summary.json"), inputs.matrix, {}, [])
    elif where == "run":
        run_id, change = target
        altered = copy.deepcopy(inputs.landed[next(code for code, run in cp.LANDED.items() if run == run_id)])
        change(altered)
        cp.check_run_series(run_id, altered, cp.expected_groups(inputs.matrix), f"入库运行 {run_id}")
    else:
        kind, key, change = target
        cells, landed = inputs.cells, dict(inputs.landed)
        if kind == "cell":
            cells = {**cells, key: copy.deepcopy(cells[key])}
            change(cells[key])
        elif kind == "landed":
            code = next(code for code, run_id in cp.LANDED.items() if run_id == key)
            landed[code] = copy.deepcopy(landed[code])
            change(landed[code])
        else:
            _with_snapshot(monkeypatch, root / cp.c9.AI_DIR / key / "config_snapshot.yaml", change)
        cp.check_inputs(root, cells, inputs.matrix, landed, markers=inputs.markers)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_report_refuses_missing_tampered_or_unregistered_inputs(
    landed_p22: tuple[Path, dict[str, Any]], landed_inputs: _Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    where, target, kind, match = REFUSALS[name]
    if where == "wiring":
        copied = _copy_tree(landed_p22[0], tmp_path)
        target(copied)
        with pytest.raises(kind, match=match):
            _rebuild(copied)
        assert landed_p22[1]["data"]["n_cells"] == 78 and landed_p22[1]["data"]["gate_1"] == "passed"  # 被拒绝的调用不碰上一份报告
        return
    with pytest.raises(kind, match=match):
        _refused_in_memory(landed_inputs, where, target, monkeypatch)


@pytest.mark.slow
def test_the_report_builder_hands_every_loaded_input_to_its_content_check(landed_p22: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """实验 1 的接线保证（上面那些「直接送给 _check_cell / check_run_series」的用例靠它连回整份报告）：整份报告只调一次 check_inputs，
    check_inputs 把 78 个格逐个、把入库运行逐场交给内容核对，交出去的正是 ``load_cells`` / ``_summary`` 从盘上读出来的那些汇总对象本身
    （所以读进来之后被改过的汇总一定到得了 _check_cell）；落盘标记在报告装配里只核一次。"""
    root, _ = landed_p22
    seen: dict[str, list[Any]] = {"inputs": [], "cells": [], "runs": [], "markers": []}
    real_inputs, real_cell, real_run, real_markers = cp.check_inputs, cp._check_cell, cp.check_run_series, cp.cell_markers

    def markers_once(*args: Any) -> Any:
        seen["markers"].append(1)
        return real_markers(*args)

    def check_inputs(root_: Path, cells: Any, matrix: Any, landed: Any, **kwargs: Any) -> Any:
        seen["inputs"].append((cells, landed, kwargs))
        return real_inputs(root_, cells, matrix, landed, **kwargs)

    def check_cell(root_: Path, cell: Any, summary: Any, matrix: Any, shares: Any, seals: Any) -> Any:
        seen["cells"].append((cell.id, summary))
        return real_cell(root_, cell, summary, matrix, shares, seals)

    def check_run(run_id: str, summary: Any, groups_expected: Any, label: str) -> Any:
        seen["runs"].append((run_id, summary))
        return real_run(run_id, summary, groups_expected, label)

    monkeypatch.setattr(cp, "check_inputs", check_inputs)
    monkeypatch.setattr(cp, "_check_cell", check_cell)
    monkeypatch.setattr(cp, "check_run_series", check_run)
    monkeypatch.setattr(cp, "cell_markers", markers_once)
    _rebuild(root)
    ((cells, landed, kwargs),) = seen["inputs"]
    registered = sorted(cell.id for cell in ce.all_cells(ce.load_matrix(root)))
    assert sorted(cells) == registered and sorted(cell_id for cell_id, _ in seen["cells"]) == registered
    assert all(summary is cells[cell_id] for cell_id, summary in seen["cells"])  # 逐格核对拿到的就是 load_cells 读出来的那个对象
    assert all(cells[key] == cp.ec._read_summary(root / cp.RUNS_DIR / key / "summary.json") for key in registered)  # …而它就是盘上的汇总
    assert all(landed[code] == cp._summary(root, run_id) for code, run_id in cp.LANDED.items())
    assert sorted(run_id for run_id, _ in seen["runs"]) == sorted([*cp.LANDED.values(), cp.REGISTERED_RUN])  # 入库运行五场 + 正式参照
    assert all(summary is landed[code] for code, run_id in cp.LANDED.items() for run, summary in seen["runs"] if run == run_id)
    assert sorted(kwargs) == ["markers"] and len(seen["markers"]) == 1  # 落盘标记只核一次，check_inputs 留记录用的是同一次的结果


@pytest.mark.slow
def test_report_records_how_its_inputs_were_trusted(landed_p22: tuple[Path, dict[str, Any]]) -> None:
    root, built = landed_p22
    trust = built["data"]["input_trust"]
    assert trust["current_reports"] == {"sealed": 78, "legacy": 0} and trust["groups"] == ["g1", "g2", "g3"] and trust["cost_tiers"] == list(FACTORS)
    assert trust["base_tag"] == TAG and trust["metric_tol"] == 1e-9
    # 返工复验 D：带日收益序列的每一档都重算——格按各自的档数（连续数量五档 / 受限格只有基准档 / C 一条账本）、入库运行与正式参照五档、
    # Phase 19 P0 重放只有基准档有序列
    assert trust["series_verified"] == sum(len(s["groups"]) * len(s["cost"]["levels"]) for s in cp.load_cells(root).values()) + 3 * len(cp.LEVEL_TAGS) * (len(cp.LANDED) + 1) + 3 * len(cp.REF_RUNS)
    assert trust["series_verified"] > sum(len(summary["groups"]) for summary in cp.load_cells(root).values()) and trust["required_metrics"] == list(cp.REQUIRED_METRICS)


@pytest.mark.slow
def test_check_inputs_recomputes_every_cost_tier_of_cells_and_landed_runs(landed_p22: tuple[Path, dict[str, Any]]) -> None:
    """返工复验 D 的真实接线（内存里改，不碰树）：``check_inputs`` 对连续数量格的五档、C 的一条账本、受限格的基准档、入库运行的五档逐档重算——
    任何一档的登记指标被改、缺一个必需指标、缺日收益序列都必须被拒绝。正式参照那一路在报告装配里，走 REFUSALS 的整报告重建。"""
    root, built = landed_p22
    matrix, cells = ce.load_matrix(root), cp.load_cells(root)
    landed = {code: cp._summary(root, run_id) for code, run_id in cp.LANDED.items()}
    trust = cp.check_inputs(root, cells, matrix, landed)["trust"]
    assert trust["series_verified"] == built["data"]["input_trust"]["series_verified"] - 3 * len(cp.REF_RUNS) - 3 * len(cp.LEVEL_TAGS)
    cases = [
        ("cells", "p22_d_g3f3", lambda s: s["groups"]["g1"]["levels"]["0.1500%"]["metrics"].update(sharpe=9.9), "fake_sharpe.*0.1500% 档.*sharpe"),
        ("cells", "p22_c_t2", lambda s: s["groups"]["g9"]["levels"]["maker"]["metrics"].update(calmar=-3.0), "fake_sharpe.*maker 档.*calmar"),
        ("cells", "p22_a_g3f3_k1000_u5", lambda s: s["groups"]["g2"]["levels"][TAG]["metrics"].update(win_rate=None), "没有登记必需的指标.*win_rate"),
        ("cells", "p22_b_g3f3", lambda s: s["groups"]["g3"]["levels"]["0.0500%"].pop("daily_returns"), "g3 组里，0.0500% 档没有日收益序列"),
        ("landed", "R1-db03", lambda s: s["runs"]["g3"]["levels"]["maker"]["metrics"].update(sortino=9.9), "fake_sharpe.*maker 档.*sortino"),
        ("landed", "T2-db06", lambda s: s["runs"]["g1"]["levels"]["0.1000%"]["metrics"].pop("ann_return"), "没有登记必需的指标.*ann_return"),
    ]
    for kind, key, change, match in cases:
        altered = copy.deepcopy((cells if kind == "cells" else landed)[key])
        change(altered)
        changed = {**(cells if kind == "cells" else landed), key: altered}
        with pytest.raises(ValueError, match=match):
            cp.check_inputs(root, changed if kind == "cells" else cells, matrix, changed if kind == "landed" else landed)


@pytest.mark.slow
def test_report_refuses_an_unknown_gate_1(landed_p22: tuple[Path, dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_p22_report(landed_p22[0], gate_1="maybe")


@pytest.mark.slow
def test_a_broken_tree_is_an_overlay_of_hardlinks_not_a_copy(landed_p22: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    """临时盘占用（返工 10）：基准树只建一次；每份坏树是硬链接覆盖层，不复制数据；在覆盖层里改写不会改到基准。"""
    root, _ = landed_p22
    baseline = _fingerprint(root)
    copied = _copy_tree(root, tmp_path)
    assert _fingerprint(copied) == baseline
    linked, files = _DISK["overlays"][-1]
    assert files == _DISK["baseline_files"] and linked in (0, files)  # 同一个文件系统上要么全部硬链接，要么（不支持硬链接时）全部复制
    name = f"{cp.RUNS_DIR}/p22_b_g3f3/summary.json"
    _edit_cell(copied, "p22_b_g3f3", lambda s: s["window"].update(end="2026-06-30T23:00:00+00:00"))
    assert _fingerprint(root) == baseline and _fingerprint(copied)[name] != baseline[name]  # 改写只落在覆盖层
    print(f"\n[overlay] 基准树 {_DISK['baseline_bytes'] / 2**20:.1f} MiB / {_DISK['baseline_files']} 个文件；这份覆盖层硬链接 {linked} 个、复制 {files - linked} 个")


@pytest.mark.slow
def test_compare_phase22_cli_writes_the_report_under_the_registered_folder(
    landed_p22: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root, built = landed_p22
    copied = _copy_tree(root, tmp_path)
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    # 阶段二十二-FIX P2：passed 必须带在当前提交上产出的测试记录；依据原文的生成与各项拒绝在 tests/test_phase22_fix_gate1.py 里逐项核对
    record = tmp_path / "gate1.json"
    record.write_text(json.dumps(GATE1_RECORD), encoding="utf-8")
    monkeypatch.setattr(entry22, "git_head", lambda folder: GATE1_RECORD["commit"])
    monkeypatch.setattr(entry22, "git_dirty", lambda folder: False)  # 消费记录时的第三个时点：工作区干净
    monkeypatch.setattr(entry22, "gate_note", lambda item: "fixture 通过")
    with pytest.raises(SystemExit) as stopped:
        cli22(["--root", str(copied), "--gate-1", "passed"])
    assert stopped.value.code == 2 and "真实测试记录" in capsys.readouterr().err
    assert cli22(["--root", str(copied), "--gate-1", "passed", "--test-record", str(record)]) == 0
    out = capsys.readouterr().out
    folder = copied / cp.OUT_DIR
    assert (folder / "comparison.md").exists() and (folder / "comparison.json").exists()
    assert str(folder / "comparison.md").replace("\\", "/") in out.replace("\\", "/") and all(label in out for label in LABELS)
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["bootstrap"][cp.MAIN_1]["full"]["sharpe"]["n_boot"] == 200
    assert landed["answers"] == built["data"]["answers"] and list(landed["bootstrap"]) == [*cp.MAIN_CONTRASTS, *cp.DIAGNOSTIC_CONTRASTS]
    strip = lambda text: [line for line in text.splitlines() if not line.startswith("> 生成时间")]  # noqa: E731  只有生成时间一行不同
    assert strip((folder / "comparison.md").read_text(encoding="utf-8")) == strip(built["markdown"])


@pytest.mark.skipif(
    not (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists()
    or not all((REPO_ROOT / cp.RUNS_DIR / cell_id / "summary.json").exists() for cell_id in cp.CONTINUOUS.values()),
    reason="本机没有阶段二十二的入库汇总与对比报告（依赖不入库的本地明细）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p22_report_is_reproduced_from_the_landed_runs() -> None:
    from src.indep_ai.report import jsonable

    landed = json.loads((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p22_report(  # 带上入库报告的生成时间：Markdown 的「生成时间」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"],
    )
    fresh = json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False))
    assert fresh == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
