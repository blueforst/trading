"""阶段二十：横向对比 ``compare_p20`` 与入口 ``scripts/compare_phase20.py`` 的测试。

纯函数逐分支手算核对（统一视图、配对 Bootstrap 与 ``eval_common._paired_boot`` 一致、G2 六项两套参照、相关性、锚点逐位核对、
配置差异键、防空仓清单的交叉核对、训练 / 执行 / 弱信号滤网事实）；合成入库树走通整份报告（含拒绝路径与入口）；入库报告的落盘复现。
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
import yaml

import test_phase14_g2 as T14
import test_phase9_indep_ai as T9

import src.indep_ai as src_indep_ai
from scripts.compare_phase20 import LABELS, QUESTIONS, main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p20 as cp
from src.indep_ai import eval_common as ec
from src.indep_ai import pipeline as ai
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}
GROUPS = ("g1", "g2", "g3")
TAG = ec.BASE_TAG
FACTORS = {"0.0500%": 0.9, "0.0800%": 1.0, "0.1000%": 0.95, "0.1500%": 0.85, "maker": 1.1}
N_DAYS = len(T14.P14_DAYS)
DATES = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]
RECENT_DAYS = sum(1 for day in DATES if day >= "2023-12-01")


def test_compare_p20_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p20.py"
    script = REPO_ROOT / "scripts" / "compare_phase20.py"
    assert module.exists() and script.exists() and "compare_p20" in src_indep_ai.__all__ and "compare_p20" in src_indep_ai.__dict__
    assert src_roots(imported_modules(module)) <= SHARED | {"src.indep_ai"}
    texts = T9.string_constants(module)
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in texts if token in text})
    assert not hits, f"compare_p20.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= SHARED | {"src.indep_ai"}
    assert cp.OUT_DIR == "reports/indep_ai/phase20_c2_turnover" and cp.REPORT == "comparison"
    assert cp.BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90} and cp.RECENT == cp.c9.P14_RECENT
    assert (cp.RECENT_START, cp.RECENT_END) == ("2023-12-01", "2026-05-31") and cp.TURNOVER_CAP == 90.0
    assert list(cp.RUNS) == ["E0", "E1", "E2", "E3", "E4", "T1", "T2", "T3", "T1-db06", "T2-db06", "T3-db06"]
    assert cp.RUNS["E0"] == "p20_e0_base" and cp.RUNS["T3-db06"] == "p20_t3_db06" and cp.ANCHOR == "E0"
    assert cp.CANDIDATES == ("E1", "E2", "E3", "E4", "T1", "T2", "T3", "T1-db06", "T2-db06", "T3-db06") and cp.BASES == ("C0-seq", "C2-fix")
    assert cp.REF_RUNS == {"C2-fix": "p19_a3_c2_fix", "C0-seq": "p16_c0_seq", "G2-0-new": "p18_or_g2_0"} and cp.REGISTERED_RUN == "p13a_base"
    assert len(cp.CONTRASTS) == 27 and set(cp.STAGE1_STEPS) <= set(cp.CONTRASTS) and set(cp.CROSS_STEPS) <= set(cp.CONTRASTS)
    assert all(f"{cand}−{base}" in cp.CONTRASTS for cand in cp.CANDIDATES for base in cp.BASES)
    assert cp.LAMBDA_FEE == {"T1": 0.3, "T2": 0.6, "T3": 1.0} and cp.CROSS == {"T1-db06": "T1", "T2-db06": "T2", "T3-db06": "T3"}
    assert cp.MATRIX["E4"][:5] == (0.0030, 0.0004, 0.06, 0.10, 60) and cp.MATRIX["T3"][:6] == (0.0020, 0.0004, 0.03, 0.0, None, 1.0)
    assert cp.MATRIX["T2-db06"][6] == "p20_t2_c2_f06" and cp.EXECUTION == {key: True for key in cp.P0_SWITCHES}
    assert len(QUESTIONS) == len(LABELS) == 4


# ======================================================================================
# 一、合成的一场运行：同一组数字既能写成入库汇总，也能写成 P0 重放
# ======================================================================================
def _series(seed: int, target: float) -> dict[str, list[float]]:
    """三个集成组的合成日收益：净夏普接近 ``target + 0.03 i``（逐组略不同，极差非零）。"""
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for i, group in enumerate(GROUPS):
        raw = rng.normal(0.0, 0.01, N_DAYS)
        low, high = -0.02, 0.02
        for _ in range(90):
            mid = 0.5 * (low + high)
            if bt.sharpe_of(raw + mid) < target + 0.03 * i:
                low = mid
            else:
                high = mid
        out[group] = (raw + 0.5 * (low + high)).tolist()
    return out


def _level(sharpe: float, turnover_month: float, net: float, fees: float, ret: float) -> dict[str, Any]:
    return {
        "metrics": {"n_days": N_DAYS, "total_return": ret, "ann_return": ret / 5.25, "ann_vol": 0.1, "sharpe": sharpe, "sortino": sharpe,
                    "max_drawdown": -0.08 * abs(sharpe), "max_drawdown_hourly": -0.1, "calmar": 1.0, "win_rate": 0.5, "worst_month": -0.05, "worst_quarter": -0.1},
        "pnl": {"sum_price_pnl": net + fees, "sum_funding": 0.0, "sum_fees": fees, "unrealized_end": 0.0, "net": net},
        "turnover": {"monthly_one_way_turnover": turnover_month, "daily_one_way_turnover": turnover_month / 30.0, "one_way_traded_multiple": turnover_month * 63.0},
        "identity_error": 1e-15,
        "counts": {"n_decisions": 1900, "n_orders": 900, "n_fills": 8, "n_exit_pool": 80, "n_stale_closes": 2, "n_suppressed_resize": 1500,
                   "n_review_compressed": 300, "n_review_cut": 30, "n_review_forced": 500, "n_review_frozen": 40, "n_risk_reduce": 500},  # 成交明细 = 8 + 2 行
    }


def _numbers(seed: int, sharpe: float, turnover: float, net: float = 0.8, fees: float = 0.4, ret: float = 0.8) -> dict[str, Any]:
    """一场合成运行的全部数字：逐组日收益、逐组逐档水平、逐组相位净夏普。"""
    series = _series(seed, sharpe)
    levels = {
        group: {tag: _level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0, net * factor, fees * factor, ret * factor) for tag, factor in FACTORS.items()}
        for group, values in series.items()
    }
    for group, values in series.items():  # 只有基准档带日收益序列（与入库汇总同构）
        levels[group][TAG].update(daily_dates=DATES, daily_returns=values)
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(values))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)}
              for group, values in series.items()}
    return {"series": series, "levels": levels, "phases": phases, "turnover": turnover, "net": net}


def _fold(k: int, lambda_fee: float, execution: bool) -> dict[str, Any]:
    return {
        "fold": k, "best_epoch": 3 + (k % 3), "n_epochs": 9 + k, "val_loss": 0.30 + 0.001 * k, "seconds": 40.0, "peak_gpu_mb": 130.0, "peak_rss_mb": 2000.0,
        "cost_aware": {
            "short_slope_fixed": True, "lambda_fee": lambda_fee, "lambda_gross": 0.1, "n_chunks": 11 + 4 * k,
            "identity_max": 1e-15, "best": {"g": 0.40 + 0.001 * k, "f": 0.02, "n_fills": 800, "n_decision_fills": 700},
            **({"execution": dict(cp.EXECUTION)} if execution else {}),
            "grad_terms": {
                "epochs": 9 + k,
                "median": {"norm_pred": 0.10, "norm_fee": 0.012 * lambda_fee / 0.1, "norm_gross": 0.48, "clip_rate": 0.3,
                           "cos_pred_fee": 0.05, "cos_pred_gross": 0.04, "cos_fee_gross": -0.1},
                "last": {}, "n_steps": 100 + 10 * k, "n_clipped": 30,
                "directions": {"fills": {"long": 300, "short": 200, "flat": 100}, "decisions": {"long": 400, "short": 300, "flat": 200}},
            },
        },
    }


def _training(lambda_fee: float, execution: bool, index: int) -> dict[str, Any]:
    """第 ``index`` 个集成组的 3 个种子 × 21 折的逐折训练登记（成本感知块按 ``lambda_fee`` 缩放费用梯度；``execution`` 给出时登记 P0 三个执行开关）。"""
    return {"folds": [], "members": {str(member): [_fold(k, lambda_fee, execution) for k in range(21)] for member in cp.c9.P11_LOCKED_GROUPS[index]}}


def _summary(run_id: str, made: dict[str, Any], *, code: str, stage: str | None = None, weak: bool = False, trained: bool | None = None,
             execution: bool = True) -> dict[str, Any]:
    entry, exit_, deadband, quantile, lookback, fee, reuse = cp.MATRIX[code] if code in cp.RUNS else (0.002, 0.0004, 0.03, 0.0, None, 0.1, "x")
    trained = code in cp.LAMBDA_FEE if trained is None else trained
    fee = cp.SKELETON["lambda_fee"] if fee is None else fee  # Stage 1 / 交叉重放沿用配置里的 λ_f（零训练回放里不生效）
    runs: dict[str, Any] = {}
    for index, group in enumerate(GROUPS):
        runs[group] = {
            "levels": made["levels"][group], "phases": made["phases"][group], "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05, "icir": 0.2, "n_periods": 10}}},
            "training": _training(fee, execution, index) if trained else {"folds": [], "members": {}},
        }
        if weak:
            runs[group]["levels"][TAG]["weak_entry_filter"] = {"quantile": quantile, "lookback_days": lookback, "n_candidate_days": 1500, "n_history_short_days": 60,
                                                               "n_weak_stay": 90 + 10 * GROUPS.index(group), "n_weak_exit": 30, "n_rejected": 120 + 10 * GROUPS.index(group),
                                                               "affected_notional": 3.0}
    summary: dict[str, Any] = {
        "run_id": run_id, "run_name": run_id, "smoke": False, "stage": stage or ai.STAGE_P20, "seeds": list(GROUPS), "median_seed": "g2", "elapsed_sec": 1234.0,
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00",
                   "panel_start": "2020-01-01T00:00:00+00:00", "n_days": N_DAYS, "n_folds": 21},
        "cost": {"order": list(FACTORS), "base_tag": TAG},
        "model": {"kind": "mlp_multitask", "n_params": 9637, "n_features": 28, "params": {"hidden1": 96, "short_slope_fixed": True},
                  "cost_aware": {"lambda_fee": fee, "lambda_gross": 0.1, "chunk_days": 20}},
        "runs": runs, "aggregate": {"levels": {}, "phases": {}, "yearly": [], "diagnostics": {}},
        "reused_predictions_from": {"dir": f"outputs/{reuse}", "run_id": reuse, "granularity": "ensemble_group"} if not trained and code in cp.RUNS else None,
    }
    if weak:
        summary["weak_entry_filter"] = {"rule": bt.WEAK_ENTRY_FILTER_RULE, "quantile": quantile, "lookback_days": lookback,
                                        "base": {group: runs[group]["levels"][TAG]["weak_entry_filter"] for group in GROUPS}}
    return summary


def _replay_run(run_id: str, made: dict[str, Any]) -> dict[str, Any]:
    """同一组数字写成 Phase 19 ``p0_replay.json`` 的一场（compact 结构）。"""
    per_group: dict[str, Any] = {}
    for group in GROUPS:
        levels = {}
        for tag, block in made["levels"][group].items():
            levels[tag] = {
                "sharpe": block["metrics"]["sharpe"], "total_return": block["metrics"]["total_return"], "max_drawdown": block["metrics"]["max_drawdown"],
                "ann_return": block["metrics"]["ann_return"], "ann_vol": block["metrics"]["ann_vol"], "worst_month": block["metrics"]["worst_month"],
                "net": block["pnl"]["net"], "fees": block["pnl"]["sum_fees"], "funding": block["pnl"]["sum_funding"],
                "turnover_annual": 12.0 * block["turnover"]["monthly_one_way_turnover"], "turnover_scaled_multiple": block["turnover"]["one_way_traded_multiple"],
                "identity_error": block["identity_error"],
            }
        per_group[group] = {
            "levels": levels, "phases": {hour: block["metrics"]["sharpe"] for hour, block in made["phases"][group].items()},
            "facts": {"avg_gross_exposure": 0.5, "holding_share": 0.99, "longest_flat_stretch_days": 3.0, "turnover_scaled": made["turnover"] * 0.55, "n_fills": 900},
            "daily_dates": DATES, "daily_returns": made["series"][group],
        }
    levels: dict[str, Any] = {}
    for tag in FACTORS:
        blocks = [per_group[group]["levels"][tag] for group in GROUPS]
        levels[tag] = {
            "metrics": {key: {"median": float(np.median([b[key] for b in blocks])), "min": min(b[key] for b in blocks), "max": max(b[key] for b in blocks)} for key in ("sharpe", "total_return")},
            "pnl": {"net": {"median": float(np.median([b["net"] for b in blocks])), "min": min(b["net"] for b in blocks), "max": max(b["net"] for b in blocks)}},
            "turnover": {"monthly_one_way_turnover": {"median": float(np.median([b["turnover_annual"] for b in blocks])) / 12.0, "min": 0.0, "max": 0.0}},
        }
    return {
        "run_id": run_id, "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_folds": 21}, "max_identity_error": 1e-15,
        "aggregate": {"levels": levels, "phases": {hour: {"metrics": {"sharpe": {"median": 1.0, "min": 0.9, "max": 1.1}}} for hour in bt.PHASE_HOURS},
                      "groups": list(GROUPS), "per_group": per_group,
                      "anti_flat_median": {"avg_gross_exposure": 0.5, "holding_share": 0.99, "longest_flat_stretch_days": 3.0, "turnover_scaled": made["turnover"] * 0.55,
                                           "max_drawdown": -0.1, "worst_month": -0.05, "fees": 0.4, "sharpe": 1.0, "turnover": made["turnover"]}},
    }



# ======================================================================================
# 二、纯函数
# ======================================================================================
def _med(values: Sequence[float]) -> float:
    return float(np.median(list(values)))


def test_views_compute_medians_spread_turnover_and_recent_by_hand() -> None:
    made = _numbers(11, 1.20, 100.0)
    summary = _summary("p20_e1_db06", made, code="E1")
    view = cp.summary_view(summary)
    sharpes = [made["levels"][g][TAG]["metrics"]["sharpe"] for g in GROUPS]
    assert view["sharpe"] == _med(sharpes) and view["spread"] == pytest.approx(max(sharpes) - min(sharpes), abs=1e-12)
    assert view["turnover"] == 100.0 and view["net"] == 0.8 and view["fees"] == 0.4 and view["funding"] == 0.0
    assert view["recent_sharpe"] == _med([ec._slice_stats(DATES, made["series"][g], "2023-12-01", "2026-05-31")["sharpe"] for g in GROUPS])
    assert view["fee_share_of_pre_fee"] == pytest.approx(0.4 / 1.2) and view["identity_max"] == 1e-15
    assert view["cost"]["maker"]["sharpe"] == _med([s * 1.1 for s in sharpes]) and view["cost"]["0.1500%"]["turnover"] == 100.0
    assert list(view["phases"]) == [str(hour) for hour in bt.PHASE_HOURS] and set(view["slices"]) == {name for name, _, _ in (*cp.c9.P13_ERAS, *cp.c9.P13_CRASHES)}
    assert view["slices"][cp.RECENT]["n_days"]["median"] == RECENT_DAYS and view["daily"]["g1"] == (DATES, made["series"]["g1"])
    replay = cp.replay_view(_replay_run("p16_c0_seq", made))
    assert (replay["sharpe"], replay["spread"], replay["net"], replay["fees"]) == (view["sharpe"], view["spread"], view["net"], view["fees"])
    assert replay["turnover"] == pytest.approx(100.0) and replay["recent_sharpe"] == view["recent_sharpe"] and replay["daily"] == view["daily"]
    assert replay["phases"] == view["phases"] and replay["cost"]["maker"]["sharpe"] == view["cost"]["maker"]["sharpe"]
    with pytest.raises(ValueError, match="集成组或成本档不完整"):
        cp.summary_view({**summary, "cost": {**summary["cost"], "base_tag": "0.2000%"}})


def test_paired_contrast_matches_eval_common_and_rejects_bad_inputs() -> None:
    rng = np.random.default_rng(20)
    days = DATES[-1000:]  # 覆盖近 10 折的起点（配对对照另算近 10 折切片）
    left = _numbers(1, 1.0, 80.0)
    right = _numbers(2, 1.1, 70.0)
    for made in (left, right):
        for group in GROUPS:
            made["series"][group] = rng.normal(0.0006, 0.01, len(days)).tolist()
    views = {"E1": cp.summary_view(_summary("p20_e1_db06", left, code="E1")), "E0": cp.summary_view(_summary("p20_e0_base", right, code="E0"))}
    for code in views:
        views[code]["daily"] = {g: (days, views[code]["daily"][g][1]) for g in GROUPS}
    boot = {"block_days": 10, "n_boot": 200, "seed": 20261215, "confidence": 0.90}
    for metric in ("sharpe", "total_return"):
        mine = cp.paired_contrast(views, {"E1": 1.0, "E0": -1.0}, metric=metric, boot=boot)
        ref = ec._paired_boot({g: views["E1"]["daily"][g] for g in GROUPS}, {g: views["E0"]["daily"][g] for g in GROUPS}, metric=metric, **boot)
        for key in ("point", "ci_low", "ci_high", "n_days", "n_series", "excludes_zero", "seed", "block_days", "n_boot"):
            assert mine[key] == ref[key], (metric, key)
        assert mine["levels"] == {"E1": ref["left"], "E0": ref["right"]}
    cache: dict[Any, Any] = {}
    first = cp.paired_contrast(views, {"E1": 1.0, "E0": -1.0}, metric="sharpe", boot=boot, cache=cache)
    again = cp.paired_contrast(views, {"E0": 1.0, "E1": -1.0}, metric="sharpe", boot=boot, cache=cache)
    assert len(cache) == 1 and again["point"] == pytest.approx(-first["point"], abs=1e-12)
    assert (again["ci_low"], again["ci_high"]) == pytest.approx((-first["ci_high"], -first["ci_low"]), abs=1e-12)
    recent = cp.paired_contrast(views, {"E1": 1.0, "E0": -1.0}, metric="sharpe", start="2023-12-01", boot=boot, cache=cache)
    assert recent["n_days"] == RECENT_DAYS and len(cache) == 2 and recent["start"] == "2023-12-01"
    with pytest.raises(ValueError, match="metric 只能是"):
        cp.paired_contrast(views, {"E1": 1.0}, metric="calmar", boot=boot)
    with pytest.raises(KeyError, match="缺少场次"):
        cp.paired_contrast(views, {"T1": 1.0, "E0": -1.0}, metric="sharpe", boot=boot)


def _view(sharpe: float, spread: float, turnover: float, recent: float, rho_series: list[float] | None = None) -> dict[str, Any]:
    return {"sharpe": sharpe, "spread": spread, "turnover": turnover, "recent_sharpe": recent, "groups": list(GROUPS), "run_id": "x",
            "daily": {g: (DATES[-300:], list(rho_series or np.zeros(300))) for g in GROUPS}}


def test_promotion_and_correlation_use_both_references_and_the_overlap_window() -> None:
    rng = np.random.default_rng(21)
    near = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    nav = np.cumprod(1.0 + rng.normal(0.0, 0.01, len(near)))
    t3 = {"dates": [day.strftime("%Y-%m-%d") for day in near][1:], "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": "fixture"}
    noise = rng.normal(0.0, 0.01, 300).tolist()  # 三组共用同一段噪声：与 T3_ASVOL 的相关系数逐组相同
    views = {
        "E1": _view(1.40, 0.11, 85.0, 1.10, noise),  # 对两套参照都应六项全过
        "E2": _view(1.30, 0.30, 120.0, 0.90, noise),  # 极差与换手不过
        "E3": _view(1.05, 0.20, 80.0, 0.50, noise),  # 净夏普提升与近期净夏普不过
        "G2-0-new": _view(1.16, 0.12, 58.0, 1.62, noise),
    }
    registered = _view(0.96, 0.27, 67.0, 1.29, noise)
    correlation = cp.correlation_facts(views, t3, codes=("E1", "E2", "E3"))
    assert correlation["complete"] and correlation["segment"] == cp.c9.P13_RULE_SEGMENT
    expected = float(np.corrcoef(noise, t3["returns"][-300:])[0, 1])
    assert all(correlation["by_code"][c]["n_days"] == 300 and correlation["by_code"][c]["max_abs"] == pytest.approx(abs(expected), abs=1e-12) for c in ("E1", "E2", "E3"))
    assert abs(expected) < 0.20 and all(correlation["by_code"][c]["median"] == pytest.approx(expected, abs=1e-12) for c in ("E1", "E2", "E3"))
    empty = cp.correlation_facts(views, None, codes=("E1",))
    assert empty["complete"] is False and empty["by_code"]["E1"] == {"groups": {g: None for g in GROUPS}, "median": None, "max_abs": None, "n_days": 0}
    with pytest.MonkeyPatch.context() as patch:
        for cand in cp.CANDIDATES:
            views.setdefault(cand, views["E2"])
        patch.setattr(cp, "CANDIDATES", ("E1", "E2", "E3"))
        promo = cp.p20_promotion(views, registered, correlation, gate_1="passed", sealed=True)
    assert promo["vs_registered"]["run_id"] == "p13a_base" and promo["vs_registered"]["spread"] == 0.27
    assert promo["vs_new_baseline"]["run_id"] == "p18_or_g2_0" and promo["vs_new_baseline"]["sharpe"] == 1.16
    assert promo["review_list"] == {"vs_registered": ["E1"], "vs_new_baseline": ["E1"]} and promo["divergence"] == {}
    assert promo["candidates"]["E1"]["vs_registered"]["passed"] and promo["candidates"]["E1"]["vs_registered"]["gain"] == pytest.approx(1.40 - 0.96)
    assert promo["candidates"]["E2"]["vs_registered"]["failed"] == ["seed_range", "turnover"]
    assert set(promo["candidates"]["E3"]["vs_registered"]["failed"]) == {"sharpe_gain", "recent_sharpe"}
    assert not cp.p20_promotion(views, registered, correlation, gate_1="unknown")["candidates"]["E1"]["vs_registered"]["passed"]  # Gate 1 未知 → 第 6 项不过
    strict = cp.p20_promotion(views, {**registered, "spread": 0.10}, correlation, gate_1="passed", sealed=True)  # 正式参照的极差比 E1 更小 → 两套判定分歧
    assert strict["candidates"]["E1"]["vs_registered"]["failed"] == ["seed_range"] and strict["candidates"]["E1"]["vs_new_baseline"]["passed"]
    assert strict["divergence"]["E1"]["vs_registered"] == ["seed_range"] and strict["review_list"] == {"vs_registered": [], "vs_new_baseline": ["E1"]}
    missing = cp.correlation_facts(views, None, codes=("E1",))
    assert "corr" in cp.p20_promotion(views, registered, missing, gate_1="passed", sealed=True)["candidates"]["E1"]["vs_new_baseline"]["failed"]


def test_anchor_check_is_bit_for_bit_and_expected_diff_follows_the_matrix() -> None:
    made = _numbers(5, 1.5, 200.0)
    anchor = _summary("p20_e0_base", made, code="E0")
    twin = _replay_run("p19_a3_c2_fix", made)
    result = cp.anchor_check(anchor, twin)
    assert result == {"max_abs_diff": 0.0, "n_values": 3 * 5 * 7 + 3 * N_DAYS}
    assert cp.expected_diff("E0") == {"run.name", "trading.deadband_post_scale", "trading.order_risk_review", "trading.order_review_conservative", "trading.weak_entry_filter_quantile"}
    assert cp.expected_diff("E1") == cp.expected_diff("E0") | {"trading.entry_thresh", "trading.rebalance_deadband"}
    assert cp.expected_diff("E3") == cp.expected_diff("E0") | {"trading.entry_thresh", "trading.exit_thresh", "trading.rebalance_deadband"}
    assert cp.expected_diff("E4") == cp.expected_diff("E1") | {"trading.weak_entry_filter_lookback_days"}
    assert cp.expected_diff("T2") == cp.expected_diff("E0") | {"model.params.cost_aware.lambda_fee"}
    assert cp.expected_diff("T3-db06") == cp.expected_diff("E1") | {"model.params.cost_aware.lambda_fee"}
    for mutate, _message in (
        (lambda s: s["runs"]["g2"]["levels"]["0.1000%"]["metrics"].update(sharpe=s["runs"]["g2"]["levels"]["0.1000%"]["metrics"]["sharpe"] + 1e-12), "sharpe"),
        (lambda s: s["runs"]["g1"]["levels"][TAG]["pnl"].update(sum_fees=s["runs"]["g1"]["levels"][TAG]["pnl"]["sum_fees"] + 1e-9), "fees"),
        (lambda s: s["runs"]["g1"]["levels"][TAG]["turnover"].update(monthly_one_way_turnover=s["runs"]["g1"]["levels"][TAG]["turnover"]["monthly_one_way_turnover"] + 1e-9), "turnover_annual"),
        (lambda s: s["runs"]["g3"]["levels"][TAG]["daily_returns"].__setitem__(10, s["runs"]["g3"]["levels"][TAG]["daily_returns"][10] + 1e-12), "日收益序列"),
    ):
        broken = json.loads(json.dumps(anchor))
        mutate(broken)
        with pytest.raises(ValueError, match="锚点"):
            cp.anchor_check(broken, json.loads(json.dumps(twin)))
    with pytest.raises(ValueError, match="集成组或成本档"):
        cp.anchor_check(anchor, {**json.loads(json.dumps(twin)), "aggregate": {**twin["aggregate"], "groups": ["g1", "g2"]}})


def _write_details(root: Path, run_id: str, summary: dict[str, Any]) -> None:
    folder = root / cp.c9.DETAILS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    start = datetime(2021, 3, 1, tzinfo=UTC)
    for group in GROUPS:
        level = summary["runs"][group]["levels"][TAG]
        net, traded = float(level["pnl"]["net"]), float(level["turnover"]["one_way_traded_multiple"])
        hours = 240
        equity = np.linspace(1.0, 1.0 + net, hours)  # 期末权益 − 1 = 净损益
        flat = np.array([k < 48 for k in range(hours)])  # 开头 48 小时空仓
        pl.DataFrame({
            "timestamp": [start + timedelta(hours=k) for k in range(hours)], "equity": equity, "n_long": (~flat).astype(int), "n_short": 0,
            "gross_notional": np.where(flat, 0.0, 0.5 * equity),
        }).write_csv(folder / f"ledger_base_{group}.csv")
        fill_hours = [48 + 12 * k for k in range(10)]
        pl.DataFrame({"time": [start + timedelta(hours=h) for h in fill_hours], "notional": [traded / 10.0 * (1 if k % 2 == 0 else -1) for k in range(10)],
                      "kind": ["open"] * 8 + ["stale_close"] * 2}).write_csv(folder / f"fills_base_{group}.csv")


def test_local_facts_cross_checks_the_summary_and_reports_missing_details(tmp_path: Path) -> None:
    made = _numbers(7, 1.1, 120.0)
    summary = _summary("p20_t1_c2_f03", made, code="T1")
    assert cp.local_facts(tmp_path, "p20_t1_c2_f03", summary) is None  # 明细不在本机 → None，不猜数
    _write_details(tmp_path, "p20_t1_c2_f03", summary)
    facts = cp.local_facts(tmp_path, "p20_t1_c2_f03", summary)
    for group in GROUPS:
        level = summary["runs"][group]["levels"][TAG]
        net, traded = float(level["pnl"]["net"]), float(level["turnover"]["one_way_traded_multiple"])
        equity = np.linspace(1.0, 1.0 + net, 240)
        before = np.concatenate(([1.0], equity[:-1]))
        scaled = float(sum(traded / 10.0 / before[48 + 12 * k] for k in range(10)))
        assert facts["groups"][group]["n_fills"] == 10 and facts["groups"][group]["holding_share"] == pytest.approx(1.0 - 48 / 240)
        assert facts["groups"][group]["longest_flat_stretch_days"] == pytest.approx(2.0)
        assert facts["groups"][group]["avg_gross_exposure"] == pytest.approx(float(np.mean(np.where(np.arange(240) < 48, 0.0, 0.5 * equity) / equity)))
        assert facts["groups"][group]["turnover_scaled"] == pytest.approx(scaled / (N_DAYS / 365.0))
    assert set(facts["median"]) == set(cp.LOCAL_KEYS) and facts["median"]["n_fills"] == 10.0
    row = cp.anti_flat(cp.summary_view(summary), facts)
    assert row["holding_share"] == pytest.approx(0.8) and row["fee_share_of_pre_fee"] == pytest.approx(0.4 / 1.2) and row["max_drawdown"] == _med([summary["runs"][g]["levels"][TAG]["metrics"]["max_drawdown"] for g in GROUPS])
    assert set(cp.anti_flat(cp.summary_view(summary), None)) == set(cp.LOCAL_KEYS) | {"max_drawdown", "worst_month", "fee_share_of_pre_fee", "ann_vol"}
    tampered = json.loads(json.dumps(summary))
    tampered["runs"]["g1"]["levels"][TAG]["turnover"]["one_way_traded_multiple"] += 1e-6
    with pytest.raises(ValueError, match="成交名义之和"):
        cp.local_facts(tmp_path, "p20_t1_c2_f03", tampered)
    tampered = json.loads(json.dumps(summary))
    tampered["runs"]["g2"]["levels"][TAG]["pnl"]["net"] += 1e-6
    with pytest.raises(ValueError, match="期末权益"):
        cp.local_facts(tmp_path, "p20_t1_c2_f03", tampered)
    tampered = json.loads(json.dumps(summary))  # 入库成交笔数 + 缺线强平 ≠ 明细行数
    tampered["runs"]["g1"]["levels"][TAG]["counts"]["n_stale_closes"] = 3
    with pytest.raises(ValueError, match="成交明细 10 行与入库成交笔数 8 \\+ 缺线强平 3 对不上"):
        cp.local_facts(tmp_path, "p20_t1_c2_f03", tampered)


def test_training_count_weak_facts_and_stage1_rows() -> None:
    made = _numbers(9, 1.3, 95.0)
    trained = cp.training_facts(_summary("p20_t2_c2_f06", made, code="T2"), "p20_t2_c2_f06")
    assert trained["n_fits"] == 189 and trained["execution"] == cp.EXECUTION and trained["identity_max"] == 1e-15
    assert trained["best_epoch"] == {"median": 4.0, "min": 3.0, "max": 5.0} and trained["n_first_epoch_best"] == 0 and trained["train_seconds"] == pytest.approx(189 * 40.0)
    assert trained["cost_aware_locked"]["lambda_fee"] == 0.6 and trained["peak_gpu_mb"] == 130.0
    grad = trained["grad"]
    assert grad["n_folds"] == 189 and grad["median"]["norm_fee"] == pytest.approx(0.072) and grad["fee_over_pred"] == pytest.approx(0.72)
    assert grad["gross_over_pred"] == pytest.approx(4.8) and grad["fill_short_share"] == pytest.approx(200 / 600) and grad["n_clipped"] == 189 * 30
    assert grad["directions"]["fills"] == {"long": 189 * 300, "short": 189 * 200, "flat": 189 * 100}
    legacy = _summary("p19_a3_c2_fix", made, code="C2-fix", trained=True, execution=False, stage="阶段十九（fixture）")
    old = cp.training_facts(legacy, "p19_a3_c2_fix")
    assert old["execution"] is None and old["cost_aware_locked"]["lambda_fee"] == 0.1 and old["grad"]["fee_over_pred"] == pytest.approx(0.12)
    with pytest.raises(ValueError, match="没有逐折训练登记"):
        cp.training_facts(_summary("p20_t1_db06", made, code="T1-db06"), "p20_t1_db06")
    counts = cp.count_facts(_summary("p20_e2_db08", made, code="E2"))
    assert counts["median"] == {"n_decisions": 1900.0, "n_fills": 8.0, "n_exit_pool": 80.0, "n_stale_closes": 2.0, "n_suppressed_resize": 1500.0,
                                "n_review_compressed": 300.0, "n_review_cut": 30.0, "n_review_frozen": 40.0, "n_risk_reduce": 500.0}
    assert cp.COUNT_LABELS[cp.COUNT_KEYS[1:].index("n_review_frozen")] == "复核冻结无解的决策点" and len(cp.COUNT_LABELS) == len(cp.COUNT_KEYS) - 1
    assert "n_review_forced" not in counts["median"]  # 与必要减仓是同一事件，不单列
    assert cp.weak_filter_facts(_summary("p20_e1_db06", made, code="E1")) is None
    weak = cp.weak_filter_facts(_summary("p20_e4_weak10", made, code="E4", weak=True))
    assert weak["median"]["n_rejected"] == 130.0 and weak["median"]["n_weak_stay"] == 100.0 and weak["median"]["n_weak_exit"] == 30.0 and (weak["quantile"], weak["lookback_days"]) == (0.10, 60)
    assert weak["groups"]["g3"]["n_rejected"] == 140 and weak["median"]["n_candidate_days"] == 1500.0
    assert weak["pivot_group"] == "g2" and weak["pivot"] == {key: weak["groups"]["g2"][key] for key in cp.WEAK_KEYS}  # 合计笔数 130 = 跨组中位数的那一组
    assert weak["pivot"]["n_weak_stay"] == 100 and weak["pivot"]["n_weak_stay"] + weak["pivot"]["n_weak_exit"] == weak["pivot"]["n_rejected"]  # 整组可加
    views = {"E0": cp.summary_view(_summary("p20_e0_base", _numbers(1, 1.5, 200.0), code="E0")), "E1": cp.summary_view(_summary("p20_e1_db06", _numbers(29, 1.3, 80.0), code="E1"))}
    views.update({code: cp.summary_view(_summary(cp.RUNS[code], _numbers(30 + k, 1.2, 70.0 + 20 * k), code=code)) for k, code in enumerate(("E2", "E3", "E4"))})
    promo = {"vs_registered": {"spread": 0.27}, "vs_new_baseline": {"spread": 0.12}}
    rows = cp.stage1_rows(views, promo)
    assert [row["code"] for row in rows] == ["E0", "E1", "E2", "E3", "E4"] and rows[1]["turnover_under_cap"] and not rows[0]["turnover_under_cap"]
    assert rows[1]["sharpe_retention"] == pytest.approx(views["E1"]["sharpe"] / views["E0"]["sharpe"]) and rows[1]["spread"] == pytest.approx(0.06, abs=1e-6)
    assert rows[1]["spread_below_registered"] and rows[1]["spread_below_new_baseline"] and rows[3]["weak_quantile"] == 0.0 and rows[4]["weak_quantile"] == 0.10



# ======================================================================================
# 三、合成入库树：整份报告、拒绝路径、入口与落盘复现
# ======================================================================================
# 代码 → (全期净夏普, 每组递增 = 极差的一半, 年化单边换手, 近 10 折净夏普)
SPEC: dict[str, tuple[float, float, float, float]] = {
    "C0-seq": (1.108, 0.246, 91.3, 1.056), "C2-fix": (1.578, 0.2345, 200.2, 1.797), "G2-0-new": (1.162, 0.062, 58.0, 1.618),
    "G2-0-registered": (0.963, 0.137, 66.9, 1.286),
    "E0": (1.578, 0.2345, 200.2, 1.797), "E1": (1.40, 0.20, 110.0, 1.5), "E2": (1.25, 0.10, 85.0, 1.3), "E3": (1.05, 0.08, 60.0, 0.5), "E4": (1.42, 0.12, 80.0, 1.4),
    "T1": (1.50, 0.15, 120.0, 1.5), "T2": (1.45, 0.14, 100.0, 1.4), "T3": (1.38, 0.12, 85.0, 1.3),
    "T1-db06": (1.35, 0.05, 70.0, 1.3), "T2-db06": (1.30, 0.14, 60.0, 1.2), "T3-db06": (1.25, 0.12, 50.0, 1.2),
}
REVIEW_REGISTERED = ["E2", "E4", "T3", "T1-db06", "T3-db06"]  # 对正式参照（0.963 / 极差 0.274）六项全过
REVIEW_NEW_BASELINE = ["T1-db06"]  # 对新基线（1.162 / 极差 0.124）六项全过


def _tuned(noise: np.ndarray, target: float) -> np.ndarray:
    low, high = -0.02, 0.02
    for _ in range(100):
        mid = 0.5 * (low + high)
        if bt.sharpe_of(noise + mid) < target:
            low = mid
        else:
            high = mid
    return noise + 0.5 * (low + high)


def _made(code: str) -> dict[str, Any]:
    """按 ``SPEC`` 合成的一场：近 10 折净夏普与全期净夏普都精确调到目标（逐组递增 ``step``），成本档按 ``FACTORS`` 缩放。"""
    target, step, turnover, recent = SPEC[code]
    n_recent = RECENT_DAYS
    rng = np.random.default_rng(1000 + int(target * 1000) + int(step * 10000) + int(turnover) + int(recent * 100))  # 同一组参数 → 同一组数字（锚点与 C2-fix）
    series: dict[str, list[float]] = {}
    for i, group in enumerate(GROUPS):
        past, rec = rng.normal(0.0, 0.01, N_DAYS - n_recent), rng.normal(0.0, 0.01, n_recent)
        rec = _tuned(rec, recent + step * (i - 1))
        low, high = -0.02, 0.02
        for _ in range(100):
            mid = 0.5 * (low + high)
            if bt.sharpe_of(np.concatenate([past + mid, rec])) < target + step * (i - 1):
                low = mid
            else:
                high = mid
        series[group] = np.concatenate([past + 0.5 * (low + high), rec]).tolist()
    levels = {
        group: {tag: _level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0, 0.8 * factor, 0.4 * factor, 0.8 * factor) for tag, factor in FACTORS.items()}
        for group, values in series.items()
    }
    for group, values in series.items():
        levels[group][TAG].update(daily_dates=DATES, daily_returns=values)
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(values))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)}
              for group, values in series.items()}
    return {"series": series, "levels": levels, "phases": phases, "turnover": turnover, "net": 0.8}


def _snapshot(code: str) -> dict[str, Any]:
    entry, exit_, deadband, quantile, lookback, fee, _ = cp.MATRIX[code] if code in cp.RUNS else (0.002, 0.0004, 0.03, 0.0, None, 0.1, None)
    fee = cp.SKELETON["lambda_fee"] if fee is None else fee  # Stage 1 沿用骨架的 λ_f（零训练回放里不生效）
    trading: dict[str, Any] = {"entry_thresh": entry, "exit_thresh": exit_, "rebalance_deadband": deadband, "decision_hours": 24, "signal_mode": "cs_demean"}
    if code in cp.RUNS:
        trading.update({key: True for key in cp.P0_SWITCHES})
        trading["weak_entry_filter_quantile"] = quantile
        if quantile > 0.0:
            trading["weak_entry_filter_lookback_days"] = lookback
    return {"config": {
        "run": {"name": cp.RUNS.get(code, cp.REF_RUNS.get(code, cp.REGISTERED_RUN))},
        "data": {"panel_dir": f"{cp.c9.DETAILS_DIR}/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
        "model": {"kind": "mlp_multitask", "params": {"hidden1": 96, "short_slope_fixed": True, "cost_aware": {"chunk_days": 20, "lambda_fee": fee, "lambda_gross": 0.1}}},
        "trading": trading,
    }}


RUN_OF = {code: cp.RUNS.get(code, cp.REF_RUNS.get(code, cp.REGISTERED_RUN)) for code in SPEC}


def _write_run(root: Path, code: str) -> dict[str, Any]:
    made = _made(code)
    run_id = RUN_OF[code]
    summary = _summary(
        run_id, made, code=code, weak=code == "E4", trained=code in (*cp.LAMBDA_FEE, "C2-fix"), execution=code != "C2-fix",
        stage=None if code in cp.RUNS else "fixture",
    )
    folder = root / cp.c9.AI_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot(code), sort_keys=False), encoding="utf-8")
    if code in (*cp.RUNS, cp.REGISTERED):
        _write_details(root, run_id, summary)
    return made


def _fixture_tree(root: Path) -> None:
    made = {code: _write_run(root, code) for code in SPEC}
    assert made["C2-fix"] == made["E0"]  # 锚点：同一组数字
    folder = root / cp.P0_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{cp.P0_REPORT}.json").write_text(json.dumps({
        "created_at": "2026-12-21T12:00:00+00:00", "base_tag": TAG, "elapsed_sec": 1.0,
        "rules": {"deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True}, "alt_runs": {},
        "runs": {cp.REF_RUNS[code]: _replay_run(cp.REF_RUNS[code], made[code]) for code in cp.REF_RUNS},
    }), encoding="utf-8")
    rng = np.random.default_rng(19)
    near_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, len(near_days)))
    detail = root / cp.c9.DETAILS_DIR / cp.c9.P13_RULE_RUN
    detail.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": [day.strftime("%Y-%m-%d") for day in near_days], cp.c9.NAV_COLUMN: nav}).write_csv(detail / "daily_nav.csv")
    rule_folder = root / cp.c9.RULE_DIR / cp.c9.P13_RULE_RUN
    rule_folder.mkdir(parents=True, exist_ok=True)
    # 合成树的 T3_ASVOL 登记在开发窗内（配置快照的数据右端 2026-05-31）：来源核验只认这份快照，没有它对照器按「无法核验」拒绝读取
    (rule_folder / "config_snapshot.yaml").write_text(yaml.safe_dump({
        "note": "fixture", "config": {"data": {"start": "2022-11-01", "end": "2026-05-31 23:00:00", "oos_start": "2023-12-01", "oos_end": "2026-05-31 23:00:00"}},
    }, sort_keys=False), encoding="utf-8")
    (rule_folder / "summary.json").write_text(json.dumps({
        "stress": [{"cost_one_way": 0.0008, "tag": TAG, **{key: 0.1 for key in cp.c9.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{key: 0.1 for key in cp.c9.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(nav)},
        "config_line": "fixture", "metrics": {**{key: 0.1 for key in cp.c9.METRIC_KEYS}, "total_return": float(nav[-1] - 1.0)}, "pillars": {}, "yearly": [],
    }), encoding="utf-8")


FIXED = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
SMALL_BOOT = {**cp.BOOT, "n_boot": 200}


@pytest.fixture(scope="module")
def landed_p20(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p20_tree")
    _fixture_tree(root)
    return root, cp.build_p20_report(root, created_at=FIXED, gate_1="passed", gate_1_note="fixture 通过", boot=SMALL_BOOT)


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    return cp.build_p20_report(root, **kwargs)


def _copy_tree(root: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(root, tmp_path / f"broken{len(list(tmp_path.iterdir()))}"))


def _edit(path: Path, change: Any) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")



@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p20) -> None:
    _, built = landed_p20
    data, markdown = built["data"], built["markdown"]
    kpi, boot, promo = data["kpi"], data["bootstrap"], data["promotion"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["window"]["n_folds"] == 21 and data["recent"] == cp.RECENT and data["runs"] == cp.RUNS
    assert data["candidates"] == list(cp.CANDIDATES) and list(data["bootstrap"]) == list(cp.CONTRASTS)
    assert data["anchor"] == {"max_abs_diff": 0.0, "n_values": 3 * 5 * 7 + 3 * N_DAYS}
    for code, (target, step, turnover, recent) in SPEC.items():  # 每一场的总览数都回到 SPEC
        view = kpi[code]
        assert view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
        assert view["group_sharpes"] == {group: pytest.approx(target + step * (i - 1), abs=1e-6) for i, group in enumerate(GROUPS)}  # 跨组中位 = 目标
    assert kpi["E0"]["sharpe"] == kpi["C2-fix"]["sharpe"] and data["registered_kpi"]["spread"] == pytest.approx(0.274, abs=1e-6)
    # 点估计 = 两场跨组中位数之差（与区间点估计同口径）
    assert boot["E1−E0"]["full"]["sharpe"]["point"] == pytest.approx(kpi["E1"]["sharpe"] - kpi["E0"]["sharpe"], abs=1e-12)
    assert boot["T1-db06−T1"]["full"]["sharpe"]["point"] == pytest.approx(kpi["T1-db06"]["sharpe"] - kpi["T1"]["sharpe"], abs=1e-12)
    assert boot["E4−C0-seq"]["recent"]["sharpe"]["point"] == pytest.approx(kpi["E4"]["recent_sharpe"] - kpi["C0-seq"]["recent_sharpe"], abs=1e-12)
    levels = boot["E3−C2-fix"]["full"]["total_return"]["levels"]  # 累计净收益差 = 各场基准档日收益复利后的跨组中位数之差
    assert boot["E3−C2-fix"]["full"]["total_return"]["point"] == pytest.approx(levels["E3"] - levels["C2-fix"], abs=1e-12) and set(levels) == {"E3", "C2-fix"}
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS and item["recent"]["sharpe"]["n_days"] == RECENT_DAYS for item in boot.values())
    assert all(set(item["stable"]) == {"label", "code", "stable", "regression"} for item in boot.values())
    # G2 六项：两套参照分别给出复核名单，分歧逐项列出
    assert promo["review_list"] == {"vs_registered": REVIEW_REGISTERED, "vs_new_baseline": REVIEW_NEW_BASELINE}
    assert sorted(promo["divergence"]) == ["E2", "E4", "T3", "T3-db06"]
    assert promo["vs_registered"]["sharpe"] == pytest.approx(0.963, abs=1e-6) and promo["vs_new_baseline"]["spread"] == pytest.approx(0.124, abs=1e-6)
    assert promo["candidates"]["E1"]["vs_registered"]["failed"] == ["seed_range", "turnover"]
    assert promo["candidates"]["E3"]["vs_registered"]["failed"] == ["sharpe_gain", "recent_sharpe"]
    assert promo["candidates"]["T2-db06"]["vs_registered"]["failed"] == ["seed_range"] and promo["candidates"]["T2-db06"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "seed_range"]
    assert data["correlation"]["complete"] and all(data["correlation"]["by_code"][cand]["n_days"] == len(data["correlation"]["rule"]["dates"]) for cand in cp.CANDIDATES)
    table = {row["code"]: row for row in data["stage1_table"]}
    assert [code for code, row in table.items() if row["turnover_under_cap"]] == ["E2", "E3", "E4"]
    assert [code for code in ("E2", "E3", "E4") if table[code]["spread_below_registered"]] == ["E2", "E3", "E4"]
    assert [code for code in ("E2", "E3", "E4") if table[code]["spread_below_new_baseline"]] == []
    assert table["E2"]["sharpe_retention"] == pytest.approx(SPEC["E2"][0] / SPEC["E0"][0]) and table["E4"]["weak_quantile"] == 0.10
    trained = data["training"]
    assert trained["C2-fix"]["execution"] is None and trained["T1"]["execution"] == cp.EXECUTION and trained["T1"]["n_fits"] == 189
    assert [trained[code]["grad"]["fee_over_pred"] for code in ("C2-fix", "T1", "T2", "T3")] == pytest.approx([0.12, 0.36, 0.72, 1.2])
    assert all(data["local_facts_complete"].values()) and data["anti_flat"]["E1"]["holding_share"] == pytest.approx(0.8)
    assert data["anti_flat"]["E1"]["n_fills"] == 10.0 and data["anti_flat"]["C0-seq"]["avg_gross_exposure"] == 0.5
    assert data["anti_flat"]["C0-seq"]["turnover_scaled"] == pytest.approx(SPEC["C0-seq"][2] * 0.55)
    assert data["weak_filter"]["E4"]["median"]["n_rejected"] == 130.0 and data["weak_filter"]["E1"] is None
    assert data["counts"]["E2"]["median"]["n_review_compressed"] == 300.0 and data["matrix"]["E4"]["weak_lookback_days"] == 60
    assert data["robustness"]["E1"]["cost"]["maker"]["sharpe"] == pytest.approx(SPEC["E1"][0] * 1.1, abs=1e-6)
    assert data["robustness"]["E1"]["eras"][cp.RECENT]["n_days"]["median"] == RECENT_DAYS
    answers = data["answers"]
    assert list(answers) == list(QUESTIONS) and all(text and "**" not in text and "|" not in text for text in answers.values())
    assert f"年化单边换手 {kpi['E0']['turnover']:.1f}×" in answers["stage1"] and "换手压到 90× 及以下的零训练档：E2、E3、E4。" in answers["stage1"]
    assert "C2-fix（λ_f = 0.1，Phase 19 在旧执行规则下训练）是 0.120" in answers["stage2"]
    assert "T1（λ_f = 0.3）0.360 → T2（λ_f = 0.6）0.720 → T3（λ_f = 1.0）1.200" in answers["stage2"]
    assert "登记第 3.2 节的预期约 0.35× / 0.65× / 1.00×，实测达到或超过预期的是 T1、T2、T3：相对 C2-fix，λ_f 放大到 3 / 6 / 10 倍时，‖∇fee‖ 只放大到 3.00 / 6.00 / 10.00 倍，‖∇pred‖ 也变为 1.00 / 1.00 / 1.00 倍。" in answers["stage2"]
    assert cp.EXPECTED_FEE_OVER_PRED == {"T1": 0.35, "T2": 0.65, "T3": 1.00}
    under_stage2 = [code for code in (*cp.LAMBDA_FEE, *cp.CROSS) if kpi[code]["turnover"] <= 90.0]
    assert f"Stage 2 里换手压到 90× 及以下的档：{'、'.join(under_stage2)}；" in answers["stage2"]
    assert "进入复核名单的候选 E2、E4、T3、T1-db06、T3-db06" in answers["g2"]
    assert "对正式参照 p13a_base 通过 5 个，对新基线 p18_or_g2_0 通过 1 个" in answers["g2"] and "两套参照下整体判定不同的候选：E2、E4、T3、T3-db06。" in answers["g2"]
    partial = [cand for cand in cp.CANDIDATES if promo["candidates"][cand]["vs_registered"]["failed"] != promo["candidates"][cand]["vs_new_baseline"]["failed"]
               and cand not in promo["divergence"]]
    assert sorted(promo["item_divergence"]) == sorted(partial) and all(promo["item_divergence"][cand]["vs_registered"] == promo["candidates"][cand]["vs_registered"]["failed"] for cand in partial)
    assert (f"逐项通过项不同的候选：{'、'.join(partial)}（见第 5 节）。" in answers["g2"]) if partial else ("两套参照的逐项判定完全相同。" in answers["g2"])
    assert "E1 对正式参照 4/6（未过：种子组极差、换手）" in answers["g2"] and "E3 对正式参照 4/6（未过：净夏普提升、近期净夏普）" in answers["g2"]
    under_text = [row["code"] for row in data["stage1_table"][1:] if row["turnover_under_cap"]]
    assert "逐位相同（" in answers["review"] and "下一轮建议（都留研发团队裁定）" in answers["review"]
    positions = [answers["review"].find(f"{code}（对正式参照") for code in under_text]  # 每个换手达标的候选按登记顺序标出还卡在哪一项
    assert all(pos >= 0 for pos in positions) and positions == sorted(positions)
    for code in under_text:  # 「净夏普提升过线 / 差 x」与「种子组极差过线 / 差 y」逐项对得上 G2 六项的数值
        checks = promo["candidates"][code]["vs_registered"]["checks"]
        for key in ("sharpe_gain", "seed_range"):
            check = checks[key]
            limit = check.get("threshold", check.get("ceiling"))
            gap = (limit - check["value"]) if key in cp._ABOVE else (check["value"] - limit)
            expect = cp.FAILED_LABELS[key] + ("过线" if check["passed"] else f"差 {gap:.3f}")
            assert expect in answers["review"], (code, key, expect)
    assert "E4 的弱信号滤网在基准档拒绝 130 笔（g2 组，其合计笔数等于跨组中位数 130；保持空仓 100、反手降级为只平旧仓 30；" in answers["review"]
    assert "对正式参照：" in answers["review"] and "；对新基线：" in answers["review"]
    near = [cand for cand, entry in promo["candidates"].items() if len(entry["vs_registered"]["failed"]) == 1 and entry["vs_registered"]["failed"][0] != "gate_1"]
    if near:
        listed = answers["review"].split("对正式参照只差一项的候选：")[1].split("；这些差距")[0].split("、")  # 按登记顺序列出，每项「代码（差某项 差距）」
        assert [item.split("（差")[0] for item in listed] == near and all(item.startswith(f"{cand}（差") and item.endswith("）") for item, cand in zip(listed, near, strict=True))
    else:
        assert "对正式参照没有只差一项的候选" in answers["review"]
    for cand in near:  # 差距 = 门槛 − 实际（要高于门槛的两项）或 实际 − 门槛（要低于门槛的三项），与未过项的数值一致
        key = promo["candidates"][cand]["vs_registered"]["failed"][0]
        check = promo["candidates"][cand]["vs_registered"]["checks"][key]
        limit = check.get("threshold", check.get("ceiling"))
        assert cp._gap(key, check) == f"{(limit - check['value']) if key in cp._ABOVE else (check['value'] - limit):.3f}"
    for header in ("## 0. 首页直答（四问）", "## 1. 登记与锚点核对", "## 2. Stage 1", "## 3. Stage 2", "### 3.1 训练诊断", "## 4. 登记对照的配对 Bootstrap",
                   "## 5. G2 六项核心门槛", "## 6. 防空仓清单与执行计数", "## 7. 稳健性复核", "## 8. 口径说明"):
        assert header in markdown, header
    assert "| E0 | entry 0.0020 / exit 0.0004 / 死区 0.03 | 关闭 |" in markdown and "| E4 |" in markdown and "| T3-db06 |" in markdown
    assert "| 0.1（Phase 19 `C2-fix`，旧执行规则下训练） |" in markdown and "| 1.0（`p20_t3_c2_f10`，统一 P0 执行基线下训练） |" in markdown
    assert "| 代码 | 决策点 | " + " | ".join(cp.COUNT_LABELS) + " |" in markdown and "复核无解禁止" not in markdown  # 冻结无解决策点 ≠ 必要减仓
    assert "| 成交明细行数 |" in markdown and "`E4` 的弱信号滤网触发统计（基准档；下列分解取 `g2` 组的整组数字——它的合计笔数 130 就是三个集成组合计笔数的跨组中位数" in markdown
    assert "三个集成组各自的合计笔数：g1 120 / g2 130 / g3 140。" in markdown
    assert_tables_well_formed(markdown)
    assert "**" not in "\n".join(line for line in markdown.splitlines() if line.startswith(("①", "②", "③", "④")))


@pytest.mark.slow
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p20, tmp_path: Path) -> None:
    root, _ = landed_p20

    def tree(remove: str = "", *, summary: tuple[str, Any] | None = None, snapshot: str = "", replay: Any = None) -> Path:
        copied = _copy_tree(root, tmp_path)
        if remove:
            shutil.rmtree(copied / remove)
        if summary:
            _edit(copied / cp.c9.AI_DIR / summary[0] / "summary.json", summary[1])
        if snapshot:  # 快照里多出一个登记矩阵之外的键
            path = copied / cp.c9.AI_DIR / snapshot / "config_snapshot.yaml"
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            document["config"]["trading"]["funding_filter_24h_cap"] = 0.0009
            path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        if replay:
            _edit(copied / cp.P0_DIR / f"{cp.P0_REPORT}.json", replay)
        return copied

    def bump(document: dict[str, Any], run_id: str, group: str = "g1") -> None:
        level = document["runs"][group]["levels"][TAG]
        level["metrics"]["sharpe"] = level["metrics"]["sharpe"] + 1e-9

    cases: list[tuple[str, Any, str, type[Exception]]] = [
        ("缺少实验汇总", lambda: tree(remove=f"{cp.c9.AI_DIR}/{cp.RUNS['T3-db06']}"), "p20_t3_db06", FileNotFoundError),
        ("缺少登记的参照", lambda: tree(replay=lambda d: d["runs"].pop("p16_c0_seq")), "C0-seq", FileNotFoundError),
        ("P0 重放的规则", lambda: tree(replay=lambda d: d["rules"].update(order_review_conservative=False)), "没有同时打开", ValueError),
        ("锚点", lambda: tree(summary=(cp.RUNS["E0"], lambda d: bump(d, "x"))), "锚点 p20_e0_base", ValueError),
        ("配置差异", lambda: tree(snapshot=cp.RUNS["E1"]), "差异不是登记", ValueError),
        ("恒等式", lambda: tree(summary=(cp.RUNS["T1"], lambda d: d["runs"]["g2"]["levels"][TAG].update(identity_error=1e-6))), "恒等式最大误差", ValueError),
        ("复用来源", lambda: tree(summary=(cp.RUNS["E2"], lambda d: d["reused_predictions_from"].update(dir="outputs/p19_a2_c2_gross_fix"))), "预测复用来源", ValueError),
        ("训练登记", lambda: tree(summary=(cp.RUNS["T2"], lambda d: d["runs"]["g3"]["training"]["members"]["2026"][0]["cost_aware"].pop("execution"))), "没有登记训练内回放", ValueError),
        ("滤网登记", lambda: tree(summary=(cp.RUNS["E4"], lambda d: d.pop("weak_entry_filter"))), "弱信号滤网登记", ValueError),
        ("阶段", lambda: tree(summary=(cp.RUNS["T1"], lambda d: d.update(stage="阶段十九（fixture）"))), "没有登记为阶段二十", ValueError),
        ("封存", lambda: tree(summary=(cp.RUNS["T3"], lambda d: d["window"].update(panel_end="2026-12-01T23:00:00+00:00"))), "越过了封存起点", ValueError),
        ("窗口", lambda: tree(summary=(cp.RUNS["E3"], lambda d: d["window"].update(n_folds=20))), "不是登记的 21 折开发验证窗", ValueError),
        ("训练却复用", lambda: tree(summary=(cp.RUNS["T1"], lambda d: d.update(reused_predictions_from={"dir": "outputs/x", "run_id": "x"}))), "应为本场训练，却登记了复用来源", ValueError),
        ("应当复用", lambda: tree(summary=(cp.RUNS["T1-db06"], lambda d: d.update(reused_predictions_from=None))), "预测复用来源", ValueError),
    ]
    for _name, make, message, kind in cases:
        copied = make()
        with pytest.raises(kind, match=message):
            _rebuild(copied)
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p20_report(root, gate_1="green", boot=SMALL_BOOT)
    # 本地明细与入库汇总对不上：防空仓清单拒绝采信
    copied = _copy_tree(root, tmp_path)
    path = copied / cp.c9.DETAILS_DIR / cp.RUNS["E1"] / "fills_base_g1.csv"
    fills = pl.read_csv(path)
    fills.with_columns(pl.col("notional") * 1.01).write_csv(path)
    with pytest.raises(ValueError, match="成交名义之和"):
        _rebuild(copied)


@pytest.mark.slow
def test_compare_phase20_cli_writes_the_report_under_the_registered_folder(landed_p20, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    root, built = landed_p20
    copied = _copy_tree(root, tmp_path)
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    assert cli(["--root", str(copied), "--gate-1", "passed", "--gate-1-note", "fixture 通过"]) == 0
    out = capsys.readouterr().out
    folder = copied / cp.OUT_DIR
    assert (folder / "comparison.md").exists() and (folder / "comparison.json").exists()
    assert str(folder / "comparison.md").replace("\\", "/") in out.replace("\\", "/") and all(label in out for label in LABELS)
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["bootstrap"]["E1−E0"]["full"]["sharpe"]["n_boot"] == 200
    assert landed["answers"] == built["data"]["answers"]
    strip = lambda text_: [line for line in text_.splitlines() if not line.startswith("- 生成时间：")]  # noqa: E731  只有生成时间一行不同
    assert strip((folder / "comparison.md").read_text(encoding="utf-8")) == strip(built["markdown"])


@pytest.mark.skipif(
    not (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists()
    or not all((REPO_ROOT / cp.c9.AI_DIR / run_id / "summary.json").exists() for run_id in cp.RUNS.values()),
    reason="本机没有阶段二十的入库汇总与对比报告（依赖不入库的本地明细）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p20_report_is_reproduced_from_the_landed_runs() -> None:
    from src.indep_ai.report import jsonable

    landed = json.loads((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p20_report(  # 带上入库报告的生成时间：Markdown 的「生成时间」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"],
    )
    fresh = json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False))
    assert fresh == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8")
