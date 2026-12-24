"""阶段十九：横向对比 ``compare_p19`` 与入口 ``scripts/compare_phase19.py`` 的测试。

纯函数逐分支手算核对（跨组中位、稳定改善的四个结果、配对 Bootstrap 与 ``eval_common._paired_boot`` 一致、G2 六项两套参照、
相关性、绩效与稳健性汇总）；合成入库树走通整份报告（含拒绝路径）；入库报告的落盘复现。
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
from landed_paths import write_rule_source
import yaml

import test_phase14_g2 as T14
import test_phase17_compare as T17

import src.indep_ai as src_indep_ai
import test_phase9_indep_ai as T9
from scripts.compare_phase19 import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p19 as cp
from src.indep_ai import eval_common as ec
from src.indep_ai import reject_model as rm
from src.indep_ai import report as ar
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}
GROUPS = ("g1", "g2", "g3")
TAG = ec.BASE_TAG
DAYS = ["2021-03-01"]  # placeholder overwritten below


def _days(start: str = "2021-03-01", n: int = 400) -> list[str]:
    import datetime as dt

    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(days=k)).isoformat() for k in range(n)]


PAST = _days("2021-03-01", 400)  # 2021-03-01 .. 2022-04-04（含近期窗？不含 2023-12）


def test_compare_p19_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p19.py"
    script = REPO_ROOT / "scripts" / "compare_phase19.py"
    assert module.exists() and script.exists() and "compare_p19" in src_indep_ai.__all__ and "compare_p19" in src_indep_ai.__dict__
    assert src_roots(imported_modules(module)) <= SHARED | {"src.indep_ai"}
    texts = T9.string_constants(module)
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in texts if token in text})
    assert not hits, f"compare_p19.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= SHARED | {"src.indep_ai"}
    assert cp.OUT_DIR == "reports/indep_ai/phase19_reward" and cp.REPORT == "comparison"
    assert cp.BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90} and cp.RECENT == cp.c9.P14_RECENT
    assert (cp.RECENT_START, cp.RECENT_END) == ("2023-12-01", "2026-05-31")
    assert cp.RUNS["C2-fix"] == "p19_a3_c2_fix" and cp.RUNS["B3"] == "p19_b3_both" and cp.RUNS["G2-0-new"] == "p18_or_g2_0"
    assert cp.REGISTERED_RUN == "p13a_base" and cp.CANDIDATES == (*cp.P1A_CANDIDATES, *cp.P1B_CANDIDATES)
    assert cp.MAIN_A == "C2-fix−C2g-fix" and cp.MAIN_B == "B3−B0"
    assert cp.ALT_RUNS == {"B1-alt": "p19_b1_vol", "B2-alt": "p19_b2_ic", "B3-alt": "p19_b3_both"}


# ======================================================================================
# 一、纯函数
# ======================================================================================
def _run(run_id: str, series: dict[str, list[float]], turnover: float = 60.0, *, dates: Sequence[str] | None = None,
         sharpe: float | None = None) -> dict[str, Any]:
    """合成的一场重放（``aggregate`` 与 ``per_group`` 的字段结构，与 ``p0_replay.json`` 的 compact 同构）。"""
    dates = list(dates or PAST)
    values = {g: np.asarray(v, dtype=float) for g, v in series.items()}
    levels = {"0.0500%": {"metrics": {"sharpe": {"median": 1.1, "min": 1.0, "max": 1.2}}}, "0.1000%": {"metrics": {"sharpe": {"median": 0.5, "min": 0.4, "max": 0.6}}}}
    levels["maker"] = {"metrics": {"sharpe": {"median": 0.8, "min": 0.7, "max": 0.9}}}
    levels["0.1500%"] = {"metrics": {"sharpe": {"median": 0.2, "min": 0.1, "max": 0.3}}}
    base_vals = {g: {"sharpe": float(bt.sharpe_of(values[g])) if sharpe is None else sharpe, "total_return": float(np.prod(1.0 + values[g]) - 1.0)} for g in series}
    med = lambda key: {"median": float(np.median([base_vals[g][key] for g in series])), "min": min(base_vals[g][key] for g in series), "max": max(base_vals[g][key] for g in series)}  # noqa: E731
    levels["0.0800%"] = {
        "metrics": {"sharpe": med("sharpe"), "total_return": med("total_return"), "max_drawdown": {"median": -0.1, "min": -0.2, "max": -0.05}, "worst_month": {"median": -0.05, "min": -0.06, "max": -0.04}},
        "pnl": {"net": {"median": 0.5, "min": 0.4, "max": 0.6}, "sum_fees": {"median": 0.1, "min": 0.09, "max": 0.11}, "sum_funding": {"median": -0.01, "min": -0.02, "max": 0.0}},
        "turnover": {"monthly_one_way_turnover": {"median": turnover / 12.0, "min": turnover / 12.0, "max": turnover / 12.0}, "one_way_traded_multiple": {"median": 100.0, "min": 90.0, "max": 110.0}},
    }
    per_group = {
        g: {"levels": {"0.0800%": {**base_vals[g]}}, "phases": {"0": 1.0}, "facts": {},
            "daily_dates": dates, "daily_returns": values[g].tolist()}
        for g in series
    }
    return {
        "run_id": run_id, "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_folds": 21},
        "aggregate": {
            "levels": levels, "phases": {str(h): {"metrics": {"sharpe": {"median": 0.5 + 0.1 * k}}} for k, h in enumerate((0, 4, 8, 12, 16, 20))},
            "groups": list(series), "per_group": per_group,
            "anti_flat_median": {"avg_gross_exposure": 0.4, "holding_share": 0.99, "longest_flat_stretch_days": 3.0, "turnover_scaled": 40.0, "sharpe": 1.0, "turnover": 60.0},
        },
        "max_identity_error": 1e-14,
    }


def test_paired_contrast_equals_eval_common_paired_boot_for_a_pair() -> None:
    rng = np.random.default_rng(19)
    dates = _days("2021-03-01", 500)
    a = _run("p19_a3_c2_fix", {g: rng.normal(0.0006, 0.01, 500).tolist() for g in GROUPS}, dates=dates)
    b = _run("p19_a2_c2_gross_fix", {g: rng.normal(0.0002, 0.012, 500).tolist() for g in GROUPS}, dates=dates)
    replay = {"runs": {"p19_a3_c2_fix": a, "p19_a2_c2_gross_fix": b}, "alt_runs": {}}
    boot = {"block_days": 10, "n_boot": 200, "seed": 20261215, "confidence": 0.90}
    for metric in ("sharpe", "total_return"):
        mine = cp.paired_contrast(replay, {"C2-fix": 1.0, "C2g-fix": -1.0}, metric=metric, boot=boot)
        left = {g: (dates, a["aggregate"]["per_group"][g]["daily_returns"]) for g in GROUPS}
        right = {g: (dates, b["aggregate"]["per_group"][g]["daily_returns"]) for g in GROUPS}
        ref = ec._paired_boot(left, right, metric=metric, **boot)
        for key in ("point", "ci_low", "ci_high", "n_days", "n_series", "excludes_zero", "seed", "block_days", "n_boot"):
            assert mine[key] == ref[key], (metric, key)
        assert mine["levels"] == {"C2-fix": ref["left"], "C2g-fix": ref["right"]}
    # 反向权重：区间端点取负（线性插值只在浮点误差内）
    fwd = cp.paired_contrast(replay, {"C2-fix": 1.0, "C2g-fix": -1.0}, metric="sharpe", boot=boot)
    rev = cp.paired_contrast(replay, {"C2-fix": -1.0, "C2g-fix": 1.0}, metric="sharpe", boot=boot)
    assert rev["point"] == pytest.approx(-fwd["point"], abs=1e-12)
    assert (rev["ci_low"], rev["ci_high"]) == pytest.approx((-fwd["ci_high"], -fwd["ci_low"]), abs=1e-12)
    with pytest.raises(ValueError, match="metric 只能是"):
        cp.paired_contrast(replay, {"C2-fix": 1.0}, metric="calmar")


def test_paired_contrast_alt_reads_alt_runs_and_cache_is_transparent() -> None:
    rng = np.random.default_rng(20)
    dates = _days("2021-03-01", 300)
    main = _run("p19_b3_both", {g: rng.normal(0.0004, 0.01, 300).tolist() for g in GROUPS}, dates=dates)
    alt = _run("p19_b3_both_alt", {g: rng.normal(0.0005, 0.01, 300).tolist() for g in GROUPS}, dates=dates)
    base = _run("p16_c0_seq", {g: rng.normal(0.0003, 0.01, 300).tolist() for g in GROUPS}, dates=dates)
    replay = {"runs": {"p19_b3_both": main, "p16_c0_seq": base}, "alt_runs": {"p19_b3_both": alt}}
    boot = {"block_days": 10, "n_boot": 100, "seed": 20261215, "confidence": 0.90}
    cache: dict[Any, Any] = {}
    plain = cp.paired_contrast(replay, {"B3-alt": 1.0, "C0-seq": -1.0}, metric="sharpe", boot=boot, alt=True)
    cached = cp.paired_contrast(replay, {"B3-alt": 1.0, "C0-seq": -1.0}, metric="sharpe", boot=boot, alt=True, cache=cache)
    assert plain == cached and cache
    left = {g: (dates, alt["aggregate"]["per_group"][g]["daily_returns"]) for g in GROUPS}
    right = {g: (dates, base["aggregate"]["per_group"][g]["daily_returns"]) for g in GROUPS}
    ref = ec._paired_boot(left, right, metric="sharpe", **boot)
    assert plain["point"] == ref["point"] and plain["ci_low"] == ref["ci_low"] and plain["ci_high"] == ref["ci_high"]
    with pytest.raises(FileNotFoundError, match="p19_b3_both"):
        cp.paired_contrast({"runs": {"p16_c0_seq": base}, "alt_runs": {}}, {"B3-alt": 1.0, "C0-seq": -1.0}, metric="sharpe", boot=boot, alt=True)


@pytest.mark.parametrize(
    ("full", "recent", "code"),
    [
        ({"sharpe": {"ci_low": 0.01, "ci_high": 0.2, "point": 0.1}, "total_return": {"ci_low": 0.02, "ci_high": 0.3, "point": 0.15}},
         {"sharpe": {"point": 0.05}, "total_return": {"point": 0.02}}, "stable"),
        ({"sharpe": {"ci_low": 0.01, "ci_high": 0.2, "point": 0.1}, "total_return": {"ci_low": 0.02, "ci_high": 0.3, "point": 0.15}},
         {"sharpe": {"point": 0.05}, "total_return": {"point": -0.02}}, "recent_worse"),
        ({"sharpe": {"ci_low": -0.3, "ci_high": -0.05, "point": -0.18}, "total_return": {"ci_low": -0.4, "ci_high": -0.1, "point": -0.2}},
         {"sharpe": {"point": -0.1}, "total_return": {"point": -0.1}}, "regression"),
        ({"sharpe": {"ci_low": -0.1, "ci_high": 0.1, "point": 0.0}, "total_return": {"ci_low": 0.02, "ci_high": 0.3, "point": 0.15}},
         {"sharpe": {"point": 0.05}, "total_return": {"point": 0.02}}, "insufficient"),
        ({"sharpe": {"ci_low": None, "ci_high": None, "point": 0.1}, "total_return": {"ci_low": 0.02, "ci_high": 0.3, "point": 0.15}},
         {"sharpe": {"point": 0.05}, "total_return": {"point": 0.02}}, "insufficient"),
        ({"sharpe": {"ci_low": -0.3, "ci_high": -0.05, "point": -0.18}, "total_return": {"ci_low": -0.4, "ci_high": 0.10, "point": -0.2}},
         {"sharpe": {"point": -0.1}, "total_return": {"point": -0.1}}, "insufficient"),
    ],
)
def test_stable_gain_has_exactly_the_registered_four_outcomes(full: dict[str, Any], recent: dict[str, Any], code: str) -> None:
    verdict = cp.stable_gain(full, recent)
    assert verdict["code"] == code and verdict["stable"] == (code == "stable") and verdict["regression"] == (code == "regression")
    assert verdict["label"] in {"稳定改善", "全期区间下界都高于 0，但近 10 折点估计退步——不叫稳定改善", "稳定退步", "证据不足（区间跨 0）"}


def test_review_actions_text_and_flag_render_the_audit_counts() -> None:
    actions = {"compressed": 75738, "cut": 9360, "forced": 78581, "risk_reduce": 78581, "infeasible": 1266, "eff_breach": 37, "pre_breach": 10357}
    assert cp._review_actions_text(actions) == "压缩 75,738 / 撤销 9,360 / 必要减仓 78,581 / 无解 1,266 / 有效组合仍超限 37"
    assert cp._review_actions_text({"cut": 3}) == "撤销 3" and cp._review_actions_text({"forced": 5}) == "-"  # forced 与 risk_reduce 同值，不重复渲染
    assert cp._review_actions_text({}) == "-" and cp._review_actions_text(None) == "-" and cp._review_actions_text("x") == "-"
    assert cp._flag(True) == "通过" and cp._flag(False) == "未通过" and cp._flag(None) == "未通过"


def test_performance_facts_cost_phase_and_slices() -> None:
    rng = np.random.default_rng(21)
    dates = _days("2021-03-01", 800)  # 2021-03-01 .. 2023-05-09（足够覆盖一段时代与崩盘？不含）
    run = _run("x", {g: rng.normal(0.0004, 0.01, 800).tolist() for g in GROUPS}, dates=dates, turnover=72.0)
    perf = cp.performance_facts(run)
    assert perf["sharpe"]["median"] == pytest.approx(float(np.median([bt.sharpe_of(np.asarray(run["aggregate"]["per_group"][g]["daily_returns"])) for g in GROUPS])))
    assert perf["turnover"]["median"] == pytest.approx(72.0) and perf["fees"]["median"] == 0.1 and perf["net"]["median"] == 0.5
    assert perf["anti_flat"]["avg_gross_exposure"] == 0.4 and perf["recent_sharpe"] is None  # 日期窗里没有 2023-12+
    costs = cp.cost_table(run)
    assert set(costs) == {"0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"} and costs["0.0800%"]["turnover"] == 72.0
    phases = cp.phase_table(run)
    assert list(phases) == ["0", "4", "8", "12", "16", "20"] and phases["0"] == 0.5 and phases["20"] == pytest.approx(1.0)
    slices = cp.slice_tables(run, (("era", "2021-03-01", "2021-12-31"), ("crash", "2021-05-12", "2021-05-25")))
    assert slices["era"]["n_days"]["median"] == 306.0 and slices["crash"]["n_days"]["median"] == 14.0
    assert set(slices["era"]["groups"]) == set(GROUPS) and slices["era"]["total_return"]["median"] is not None
    rob = cp.robustness_facts(run)
    assert set(rob) == {"cost", "phases", "eras", "crashes"} and set(rob["eras"]) == {name for name, _, _ in cp.c9.P13_ERAS}


def test_correlation_facts_uses_the_overlap_window_only() -> None:
    rng = np.random.default_rng(22)
    dates = _days("2023-12-01", 200)
    series = {g: rng.normal(0.0004, 0.01, 200).tolist() for g in GROUPS}
    run = _run("p19_a3_c2_fix", series, dates=dates)
    replay = {"runs": {"p19_a3_c2_fix": run}}
    t3 = {"dates": dates, "returns": rng.normal(0.0002, 0.01, 200).tolist(), "source": "x"}
    facts = cp.correlation_facts(replay, t3, codes=("C2-fix",))
    assert facts["complete"] and facts["by_code"]["C2-fix"]["n_days"] == 200
    for g in GROUPS:
        expected = float(np.corrcoef(series[g], t3["returns"])[0, 1])
        assert facts["by_code"]["C2-fix"]["groups"][g] == pytest.approx(expected, abs=1e-12)
    assert facts["by_code"]["C2-fix"]["max_abs"] == pytest.approx(max(abs(float(np.corrcoef(series[g], t3["returns"])[0, 1])) for g in GROUPS))
    assert cp.correlation_facts(replay, None, codes=("C2-fix",))["complete"] is False
    # 重叠只取共同日期
    t3_short = {"dates": dates[50:], "returns": t3["returns"][50:], "source": "x"}
    short = cp.correlation_facts(replay, t3_short, codes=("C2-fix",))
    assert short["by_code"]["C2-fix"]["n_days"] == 150


# ======================================================================================
# 二、合成入库树：整份报告、拒绝路径、入口与落盘复现
# ======================================================================================
N_DAYS = len(T14.P14_DAYS)
DATES = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]
SHARPE_TARGET = {
    "C1-fix": 1.25, "C2g-fix": 1.50, "C2-fix": 1.20, "C1-old": 0.90, "C2g-old": 0.15, "C2-old": 0.16,
    "C0-seq": 1.10, "B1": 1.14, "B2": 1.16, "B3": 1.22, "G2-0-new": 1.16,
}
TURNOVER_OF = {
    "C1-fix": 62.0, "C2g-fix": 202.0, "C2-fix": 91.0, "C1-old": 71.0, "C2g-old": 111.0, "C2-old": 92.0,
    "C0-seq": 91.0, "B1": 88.0, "B2": 96.0, "B3": 104.0, "G2-0-new": 66.0,
}
P1B_CS = {"B1": ("inv_sigma", 0.0), "B2": ("none", 0.10), "B3": ("inv_sigma", 0.10)}
TAGS = (("0.0500%", 0.9), ("0.0800%", 1.0), ("0.1000%", 1.15), ("0.1500%", 1.35), ("maker", 0.8))


def _series(seed: int, target: float) -> dict[str, list[float]]:
    """三个集成组的合成日收益：净夏普接近 ``target + 0.03 i``（逐组略不同，种子极差非零）。"""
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


def _config(run_id: str, *, short_slope_fixed: bool = False, cs_loss: tuple[str, float] | None = None,
            order_review_conservative: bool = False, p0_rules: bool = False) -> dict[str, Any]:
    """合成配置快照（与真实阶段十九配置同构；差异键与 ``cp.ALLOWED_DIFF`` 逐项对应）。"""
    trading: dict[str, Any] = {"entry_thresh": 0.002, "exit_thresh": 0.0004, "rebalance_deadband": 0.03,
                               "decision_hours": 24, "signal_mode": "cs_demean", "funding_filter_24h_cap": 0.0008}
    if p0_rules:
        trading["deadband_post_scale"] = True
        trading["order_risk_review"] = True
    if order_review_conservative:
        trading["order_review_conservative"] = True
    params: dict[str, Any] = {"hidden1": 96, "hidden2": 64, "dropout": 0.2, "lr": 0.001}
    if short_slope_fixed:
        params["short_slope_fixed"] = True
    if cs_loss is not None:
        params["cs_loss"] = {"vol_weight_mode": cs_loss[0], "lambda_ic": cs_loss[1]}
    return {"config": {
        "run": {"name": run_id},
        "data": {"panel_dir": "outputs/p13a_dev_panels/panel", "start": "2020-01-01",
                 "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
        "model": {"kind": "mlp_multitask", "params": params},
        "trading": trading,
    }}


def _snapshot_for(code: str, run_id: str) -> dict[str, Any]:
    if code in cp.P1A_CANDIDATES:
        return _config(run_id, short_slope_fixed=True)
    if code in cp.P1B_CANDIDATES:
        return _config(run_id, cs_loss=P1B_CS[code], order_review_conservative=True, p0_rules=True)
    if code == "G2-0-new":
        return _config(run_id, p0_rules=True)
    return _config(run_id)


def _patch_summary(summary: dict[str, Any], code: str) -> dict[str, Any]:
    """补上阶段十九报告用到的逐折训练诊断块（cost_aware / grad_terms / cs_loss）与逐组汇总（p1a_legacy）。"""
    for i, run in enumerate(summary["runs"].values()):
        for folds in run["training"]["members"].values():
            for fold in folds:
                if code in ("C1-old", "C2g-old", "C2-old"):
                    fold["cost_aware"] = {"best": {"g": 0.10 + 0.01 * i, "f": 0.01}, "identity_max": 1e-15}
                elif code in cp.P1A_CANDIDATES:
                    fold["cost_aware"] = {
                        "best": {"g": 0.10 + 0.01 * i, "f": 0.01}, "identity_max": 0.0,
                        "grad_terms": {
                            "median": {"norm_pred": 0.07, "norm_fee": 0.005, "norm_gross": 0.0, "clip_rate": 0.0,
                                       "cos_pred_fee": 0.0, "cos_pred_gross": None, "cos_fee_gross": None},
                            "n_steps": 100, "n_clipped": 2,
                            "directions": {"fills": {"long": 50, "short": 30, "flat": 20}, "decisions": {"long": 60, "short": 40, "flat": 10}},
                        },
                    }
                else:  # C0-seq / B1 / B2 / B3：纯监督路径，无最佳轮 g / f
                    fold["cost_aware"] = {"best": None, "identity_max": 0.0}
                if code in cp.P1B_CANDIDATES:
                    mode, lam = P1B_CS[code]
                    fold["cs_loss"] = {
                        "vol_weight_mode": mode, "lambda_ic": lam, "n_fit_sections": 10, "n_fit_valid_sections": 9,
                        "n_fit_degenerate_sections": 1, "n_val_sections": 5, "n_val_valid_sections": 5, "n_val_degenerate_sections": 0,
                        "val_loss_weighted": 0.30 + 0.001 * i, "val_ic_loss": 0.80, "alt_best_epoch": fold["best_epoch"],
                    }
    params = summary["model"]["params"]
    if code in cp.P1A_CANDIDATES:
        params["short_slope_fixed"] = True
        summary["model"]["cost_aware"] = {"chunk_days": 20, "lambda_fee": 0.1 if code in ("C1-fix", "C2-fix") else 0.0,
                                          "lambda_gross": 0.0 if code in ("C1-fix", "C2g-fix") else 0.1}
    elif code in ("C1-old", "C2g-old", "C2-old"):
        summary["model"]["cost_aware"] = {"chunk_days": 20, "lambda_fee": 0.1 if code in ("C1-old", "C2-old") else 0.0,
                                          "lambda_gross": 0.0 if code in ("C1-old", "C2g-old") else 0.1}
    elif code in cp.P1B_CANDIDATES:
        mode, lam = P1B_CS[code]
        params["cs_loss"] = summary["model"]["cs_loss"] = {"vol_weight_mode": mode, "lambda_ic": lam}
    return summary


def _aggregate_from_runs(summary: dict[str, Any]) -> None:
    """把逐组基准档的净损益 / 月换手 / 净夏普的中位写进 ``aggregate.levels``（p1a_legacy 只读这几项）。"""
    base = summary["cost"]["base_tag"]
    groups = list(summary["runs"])
    agg = summary["aggregate"]["levels"][base]
    for key, getter in (("turnover", lambda g: {"monthly_one_way_turnover": summary["runs"][g]["levels"][base]["turnover"]["monthly_one_way_turnover"]}),
                        ("pnl", lambda g: {"net": summary["runs"][g]["levels"][base]["pnl"]["net"]})):
        for field_name in getter(groups[0]):
            vals = [float(getter(g)[field_name]) for g in groups]
            block = agg.setdefault(key, {}).setdefault(field_name, {})
            block.update(median=float(np.median(vals)), min=min(vals), max=max(vals))
    vals = [float(summary["runs"][g]["levels"][base]["metrics"]["sharpe"]) for g in groups]
    agg["metrics"]["sharpe"] = {"median": float(np.median(vals)), "min": min(vals), "max": max(vals)}


def _p2_report() -> dict[str, Any]:
    def stat(value: float, spread: float = 0.05) -> dict[str, float]:
        return {"median": value, "min": value - spread, "max": value + spread}

    def account(label: str, sharpe: float, ret: float, turnover: float, rejects: float) -> dict[str, Any]:
        median = {"sharpe": stat(sharpe), "total_return": stat(ret), "turnover_annual": stat(turnover), "n_rejects": stat(rejects)}
        return {"label": label, "median": median, "active": {"median": median}, "recent": {"median": median}}

    def block(point: float, low: float, high: float) -> dict[str, Any]:
        return {"point": point, "ci_low": low, "ci_high": high, "n_boot": 10000, "seed": 20261215, "block_days": 10, "confidence": 0.9}

    accounts = {
        "base": account("① 原策略（无拒单）", 1.10, 1.10, 91.0, 0.0),
        "rule": account("② 纯规则对照（同类候选绝对值最低 10%）", 1.22, 1.30, 88.0, 224.0),
        "model": account("③ 模型（岭回归 Ŷ < 0 时拒一笔）", 0.91, 0.81, 84.0, 357.0),
        "paired": account("④ 配对诊断（③ 触发日用最弱信号替代）", 1.08, 1.05, 90.0, 339.0),
    }
    contrasts: dict[str, Any] = {}
    for name in ("model_vs_base", "model_vs_rule", "paired_vs_model", "rule_vs_base"):
        for span in ("full", "active", "recent"):
            contrasts[f"{name}_{span}"] = {
                "sharpe": block(0.10, -0.20, 0.30), "total_return": block(0.15, -0.30, 0.45),
            }
    buckets = {
        label: {"median": {"n": stat(100.0), "mean_actual_y_bp": stat(1.0), "median_actual_y_bp": stat(0.5),
                           "sum_actual_y_bp": stat(100.0), "share_negative": stat(0.4)}}
        for label in rm.BUCKET_LABELS
    }
    return {
        "created_at": "2026-12-20T01:07:10+00:00", "stage": rm.STAGE, "source": "p18_or_c0_seq",
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_folds": 21},
        "warmup_folds": rm.WARMUP_FOLDS, "bootstrap_settings": dict(cp.BOOT),
        "accounts": accounts, "bootstrap": contrasts, "buckets": buckets,
        "rejections": {
            "median": {"n_rejected": stat(357.0), "n_actual_profitable": stat(204.0), "n_actual_losing": stat(134.0),
                       "sum_actual_y_bp": stat(619.0)},
            "max_identity_error_bp": 1e-12, "max_decomp_residual_bp": 1e-12,
        },
        "forced_changes": {"median": {"n_risk_reduce_delta": stat(0.0)}},
        "training": {"n_fits": {"g1": 17, "g2": 17, "g3": 17}},
        "verdict": {"text": "主比较 ③ 对 ①（全期）：证据不足（区间跨 0）；保留更简单方案（无拒单原策略或纯规则对照）。", "keep_simple": True},
        "warmup_equal": True, "max_identity_error": 1e-15, "rules": {"model": "fixture", "rule": "fixture", "paired": "fixture"},
        "features": list(rm.FEATURE_NAMES),
    }


def _p0_records() -> dict[str, dict[str, Any]]:
    return {
        "repro_baseline.json": {
            "checks": {"gradient": {"n_mismatch": 18, "n_cases": 54, "mirror_mismatch": 18, "exit_code": 1},
                       "order_review": {"filled_over_limit": True, "validity_changes_orders": True, "exit_code": 1}},
            "verdict": {"both_baseline_checks_fail": True},
        },
        "repro_fixed.json": {
            "checks": {"gradient": {"n_mismatch": 0, "n_cases": 54, "mirror_mismatch": 0, "passed": True},
                       "order_review": {"new_passed": True, "new_switch_exit_code": 0}},
            "verdict": {"gradient_passed": True, "order_review_new_switch_passed": True, "both_passed": True},
        },
        "review_audit.json": {
            "aggregate": {
                "n_runs": 15, "affected_orders_total": 399888, "affected_notional_total": 19152.87,
                "review_actions_total": {"compressed": 75738, "cut": 9360, "forced": 78581, "risk_reduce": 78581, "infeasible": 1266,
                                         "eff_breach": 37, "pre_breach": 10357},
                "runs_net_improved": 8, "runs_net_worsened": 7, "min_delta_net_median": -0.1949, "max_delta_net_median": 0.2825,
                "min_delta_fees_median": -0.01, "max_delta_fees_median": 0.02,
                "max_old_pre_net_over_pp": 17.38, "max_old_pre_gross_over_pp": 18.62,
                "max_new_eff_net_over_pp": 12.17, "max_new_eff_gross_over_pp": 6.28,
                "max_new_post_net_over_pp": 10.5, "max_new_post_gross_over_pp": 5.4,
                "checks_all_passed": True, "missing_local_details": [],
            },
            "runs": {  # 两条参照账户的逐组账本（累计净收益）：保守复核对现役路线与正式参照的影响方向相反
                "p18_or_c0_seq": {
                    "groups": {"g1": {"old": {"pnl": {"net": 1.5}}, "new": {"pnl": {"net": 1.1}}},
                               "g2": {"old": {"pnl": {"net": 1.6}}, "new": {"pnl": {"net": 1.62}}},
                               "g3": {"old": {"pnl": {"net": 0.97}}, "new": {"pnl": {"net": 0.89}}}},
                    "rollup": {"old_net_median": 1.5, "new_net_median": 1.1, "delta_net_median": -0.08, "delta_fees_median": -0.03},
                },
                "p18_or_g2_0": {
                    "groups": {"g1": {"old": {"pnl": {"net": 0.8}}, "new": {"pnl": {"net": 0.9}}},
                               "g2": {"old": {"pnl": {"net": 1.1}}, "new": {"pnl": {"net": 0.95}}},
                               "g3": {"old": {"pnl": {"net": 0.7}}, "new": {"pnl": {"net": 0.94}}}},
                    "rollup": {"old_net_median": 0.8, "new_net_median": 0.94, "delta_net_median": 0.1, "delta_fees_median": -0.02},
                },
            },
        },
        "reward_acceptance.json": {
            "tolerance_bp": 1e-9,
            "hand_checks": {"passed": True, "open_plus_6bp": {"a_bp": -0.2, "b_bp": 0.0, "passed": True},
                            "open_plus_30bp": {"a_bp": 2.2, "b_bp": 0.0, "passed": True},
                            "reverse_minus_12bp": {"a_bp": -0.4, "b_bp": -0.8, "passed": True}},
            "real": {"passed": True, "n_rows": 19},
        },
    }


def _fixture_tree(root: Path) -> dict[str, dict[str, list[float]]]:
    """合成的阶段十九入库树：11 场汇总与快照、P0 重放、P0 三份记录、P2 报告、T3_ASVOL 本地逐日净值与 p13a_base 参照。"""
    made: dict[str, dict[str, list[float]]] = {}
    replay: dict[str, Any] = {
        "created_at": "2026-12-20T12:00:00+00:00", "runs": {}, "alt_runs": {}, "base_tag": TAG,
        "rules": {"deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True},
    }
    for k, (code, run_id) in enumerate(cp.RUNS.items()):
        series = _series(1900 + k, SHARPE_TARGET[code])
        made[code] = series
        replay["runs"][run_id] = _run(run_id, series, turnover=TURNOVER_OF[code], dates=DATES)
        summary = T17._summary(run_id, series, TURNOVER_OF[code], deadband=None, reused=None, suppressed=0)
        summary["stage"] = "阶段十九 P1（fixture）"
        _aggregate_from_runs(summary)
        _patch_summary(summary, code)
        folder = root / cp.c9.AI_DIR / run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot_for(code, run_id), sort_keys=False), encoding="utf-8")
    for alt_code, run_id in cp.ALT_RUNS.items():
        replay["alt_runs"][run_id] = _run(f"{run_id}_alt", _series(2900 + len(replay["alt_runs"]), SHARPE_TARGET[alt_code.split("-")[0]] + 0.02),
                                          turnover=TURNOVER_OF[alt_code.split("-")[0]], dates=DATES)
    folder = root / cp.c9.AI_DIR / "p18_or_c0_seq"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_config("p18_or_c0_seq", p0_rules=True), sort_keys=False), encoding="utf-8")
    phase18 = T17._summary("p18_or_c0_seq", made["C0-seq"], TURNOVER_OF["C0-seq"], deadband=None, reused=None, suppressed=0)  # 阶段十八新基线（保守复核关闭）
    _aggregate_from_runs(phase18)
    (folder / "summary.json").write_text(json.dumps(phase18), encoding="utf-8")
    registered = T17._summary(cp.REGISTERED_RUN, _series(3900, 1.00), 5.3, deadband=None, reused=None, suppressed=0)
    reg_folder = root / cp.c9.AI_DIR / cp.REGISTERED_RUN
    reg_folder.mkdir(parents=True, exist_ok=True)
    (reg_folder / "summary.json").write_text(json.dumps(registered), encoding="utf-8")

    out = root / cp.OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "p0_replay.json").write_text(json.dumps(replay), encoding="utf-8")
    for name, document in _p0_records().items():
        (out / name).write_text(json.dumps(document), encoding="utf-8")
    p2_folder = root / cp.P2_DIR
    p2_folder.mkdir(parents=True, exist_ok=True)
    (p2_folder / f"{cp.P2_REPORT}.json").write_text(json.dumps(_p2_report()), encoding="utf-8")

    rng = np.random.default_rng(19)
    near_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]
    nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, len(near_days)))
    dates = [day.strftime("%Y-%m-%d") for day in near_days]
    detail = root / cp.c9.DETAILS_DIR / cp.c9.P13_RULE_RUN
    detail.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": dates, cp.c9.NAV_COLUMN: nav}).write_csv(detail / "daily_nav.csv")
    write_rule_source(root, cp.c9.P13_RULE_RUN)
    rule_folder = root / cp.c9.RULE_DIR / cp.c9.P13_RULE_RUN
    rule_folder.mkdir(parents=True, exist_ok=True)
    (rule_folder / "summary.json").write_text(json.dumps({
        "stress": [{"cost_one_way": 0.0008, "tag": TAG, **{key: 0.1 for key in cp.c9.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{key: 0.1 for key in cp.c9.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(nav)},
        "config_line": "fixture", "metrics": {**{key: 0.1 for key in cp.c9.METRIC_KEYS}, "total_return": float(nav[-1] - 1.0)},
        "pillars": {}, "yearly": [],
    }), encoding="utf-8")
    return made


FIXED = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def landed_p19(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = tmp_path_factory.mktemp("p19_tree")
    made = _fixture_tree(root)
    built = cp.build_p19_report(root, created_at=FIXED, gate_1="passed", gate_1_note="fixture 通过",
                                boot={**cp.BOOT, "n_boot": 200})
    return root, made, built


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", {**cp.BOOT, "n_boot": 200})
    return cp.build_p19_report(root, **kwargs)


def _copy_tree(root: Path, tmp_path: Path) -> Path:
    target = tmp_path / f"broken{len(list(tmp_path.iterdir()))}"
    return Path(shutil.copytree(root, target))


@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p19) -> None:
    root, _, built = landed_p19
    data, markdown = built["data"], built["markdown"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True
    assert data["window"]["n_folds"] == 21 and data["recent"] == cp.RECENT and data["runs"] == cp.RUNS
    assert data["candidates"] == list(cp.CANDIDATES) and data["p1a_candidates"] == list(cp.P1A_CANDIDATES)
    assert list(data["bootstrap"]) == list(cp.CONTRASTS)
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS for item in data["bootstrap"].values())
    # 点估计 = 两场重放跨组中位数之差（与区间点估计同口径）
    kpi = data["replay_kpi"]
    assert data["bootstrap"][cp.MAIN_A]["full"]["sharpe"]["point"] == pytest.approx(kpi["C2-fix"]["sharpe"] - kpi["C2g-fix"]["sharpe"], abs=1e-12)
    assert data["bootstrap"][cp.MAIN_B]["full"]["sharpe"]["point"] == pytest.approx(kpi["B3"]["sharpe"] - kpi["C0-seq"]["sharpe"], abs=1e-12)
    interaction = data["bootstrap"]["interaction"]["full"]["sharpe"]["point"]
    assert interaction == pytest.approx((kpi["B3"]["sharpe"] - kpi["B2"]["sharpe"]) - (kpi["B1"]["sharpe"] - kpi["C0-seq"]["sharpe"]), abs=1e-12)
    assert data["bootstrap"]["interaction"]["weights"] == cp.CONTRASTS["interaction"][1]
    assert data["bootstrap"]["B3-alt−B3"]["kind"] == cp.CONTRASTS["B3-alt−B3"][0] and "note" in data["bootstrap"]["B3-alt−B3"]
    assert data["bootstrap"]["B3-alt−B3"]["full"]["sharpe"]["point"] == pytest.approx(
        data["alt_kpi"]["B3-alt"]["sharpe"] - data["replay_kpi"]["B3"]["sharpe"], abs=1e-12
    )
    assert data["bootstrap"]["B3-alt−B0"]["full"]["sharpe"]["point"] == pytest.approx(
        data["alt_kpi"]["B3-alt"]["sharpe"] - data["replay_kpi"]["C0-seq"]["sharpe"], abs=1e-12
    )
    assert set(data["alt_kpi"]) == set(cp.ALT_RUNS) and list(data["replay_kpi"]) == [c for c in cp.KPI_CODES if c in cp.RUNS]
    assert data["training"]["C1-fix"]["best_g"] is not None and data["training"]["C1-old"]["grad"] is None
    assert data["training"]["C1-fix"]["grad"]["n_folds"] == 189 and data["training"]["C1-fix"]["n_fits"] == 189
    assert data["training"]["C0-seq"]["best_g"] is None and data["training"]["B1"]["cs_loss"]["alt_epoch_differs"] == 0
    assert data["training"]["B1"]["cs_loss"]["n_folds"] == 189
    assert data["training"]["B1"]["cs_loss"]["n_folds"] == 189 and data["training"]["B3"]["cs_loss"]["val_loss_weighted"] is not None
    assert data["registration"]["C2-fix"]["short_slope_fixed"] is True and data["registration"]["C0-seq"]["short_slope_fixed"] is False
    assert data["registration"]["B2"]["cs_loss"] == {"vol_weight_mode": "none", "lambda_ic": 0.10}
    promotion = data["promotion"]
    for cand in cp.CANDIDATES:
        for ref in ("vs_registered", "vs_new_baseline"):
            entry = promotion["candidates"][cand][ref]
            assert entry["n_core_passed"] == sum(1 for check in entry["checks"].values() if check["passed"])
            assert entry["failed"] == [key for key, check in entry["checks"].items() if not check["passed"]]
            assert entry["passed"] == (entry["n_core_passed"] == 6)
    assert promotion["vs_registered"]["run_id"] == cp.REGISTERED_RUN and promotion["vs_new_baseline"]["run_id"] == cp.RUNS["G2-0-new"]
    assert promotion["vs_registered"]["sharpe"] == pytest.approx(data["promotion"]["vs_registered"]["sharpe"])
    assert data["correlation"]["complete"] is True and set(data["correlation"]["by_code"]) == set(cp.CANDIDATES)
    assert all(data["correlation"]["by_code"][c]["n_days"] == 912 for c in cp.CANDIDATES)
    rob = data["robustness"]
    assert set(rob) == set(cp.KPI_CODES) and all(set(item) == {"cost", "phases", "eras", "crashes"} for item in rob.values())
    assert set(rob["C2-fix"]["eras"]) == {name for name, _, _ in cp.c9.P13_ERAS}
    assert set(rob["C2-fix"]["crashes"]) == {name for name, _, _ in cp.c9.P13_CRASHES}
    assert data["p0"]["repro_fixed_verdict"]["both_passed"] is True and data["p0"]["review_audit"]["checks_all_passed"] is True
    assert data["p0"]["repro_baseline_checks"]["gradient"] == {"n_mismatch": 18, "n_cases": 54, "mirror_mismatch": 18}
    assert data["p0"]["reward_acceptance"]["passed"] is True and data["p0"]["reward_acceptance"]["n_rows"] == 19
    assert data["p2"]["verdict"]["keep_simple"] is True and data["p2"]["warmup_folds"] == rm.WARMUP_FOLDS
    assert data["caveats"] == list(cp.P19_CAVEATS)
    answers = data["answers"]
    assert set(answers) == {"p1a", "p1b", "p2", "route"}
    text = json.dumps(answers, ensure_ascii=False)
    assert "nan" not in text and "None" not in text and "**" not in text and "E:" not in text
    assert "保留更简单方案" in answers["p2"] and "没有候选通过" in answers["route"] or "候选复核名单" in answers["route"]
    assert "B3-alt − B3" in answers["p1b"] and "并行选轮对照" in answers["p1b"]
    # 呈现自检：判定文字不再被外层括号包成嵌套括号；审计动作计数渲染成文字；P0 放行条件逐项列出；P2 方括号口径写明
    assert "）（" not in text and "（证据不足（区间跨 0））" not in text
    assert "未提名候选对正式参照的通过项数与未过项：" in answers["route"] or all(
        promotion["candidates"][cand]["vs_registered"]["passed"] for cand in cp.CANDIDATES
    )
    assert "{'compressed'" not in markdown and "压缩 75,738 / 撤销 9,360 / 必要减仓 78,581 / 无解 1,266 / 有效组合仍超限 37" in markdown
    for piece in ("P0 放行条件（登记第 2 节", "Gate 1 = passed", "旧路径与入库汇总逐项对账 通过", "保守订单复核对两条参照账户的影响",
                  "方括号是跨组范围，不是 Bootstrap 区间", "g1 -0.4000", "有效组合仍超限只出现在无解的决策点"):
        assert piece in markdown, piece
    accounts = data["p0"]["review_audit_accounts"]
    assert set(accounts) == {"C0-seq", "G2-0-new"}
    assert accounts["C0-seq"]["delta_net_by_group"] == pytest.approx({"g1": -0.4, "g2": 0.02, "g3": -0.08})
    assert accounts["C0-seq"]["old_sharpe"] > 0.0 and accounts["G2-0-new"]["old_sharpe"] > 0.0
    assert_tables_well_formed(markdown)
    for piece in ("## 0. 首页直答（四问）", "## 1. P0 放行核对（零训练）", "## 2. P1-A 历史复验", "## 3. P1-B 截面损失",
                  "## 4. P2 增量拒单", "## 5. G2 六项核心门槛", "## 6. 稳健性复核", "## 7. 口径说明",
                  "口径说明，请研发团队确认", "封存盲测集（2026-06-01 起）", "18/54 → 0/54", "并行选轮对照"):
        assert piece in markdown, piece
    assert str(root) not in markdown and markdown.startswith(f"# {cp.STAGE}")
    for code in ("C0-seq", "C2-fix", "C2g-fix", "B3", "G2-0-new"):
        assert markdown.count(f"| {code} |") >= 2, code


@pytest.mark.slow
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p19, tmp_path: Path) -> None:
    root, _, _ = landed_p19
    with pytest.raises(ValueError, match="gate_1 只能是"):
        _rebuild(root, gate_1="maybe")

    def edit_json(broken: Path, path: Path, change: Any) -> None:
        document = json.loads(path.read_text(encoding="utf-8"))
        change(document)
        path.write_text(json.dumps(document), encoding="utf-8")

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "p0_replay.json", lambda d: d["runs"].pop(cp.RUNS["B3"]))
    with pytest.raises(FileNotFoundError, match="缺少登记的场次"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "p0_replay.json", lambda d: d["rules"].__setitem__("order_review_conservative", False))
    with pytest.raises(ValueError, match="没有同时打开"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "p0_replay.json", lambda d: d["runs"][cp.RUNS["C0-seq"]].__setitem__("max_identity_error", 1e-3))
    with pytest.raises(ValueError, match="最大误差"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "p0_replay.json",
              lambda d: d["runs"][cp.RUNS["C0-seq"]]["window"].__setitem__("n_folds", 12))
    with pytest.raises(ValueError, match="不是登记的 21 折开发验证窗"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    snap = broken / cp.c9.AI_DIR / cp.RUNS["B1"] / "config_snapshot.yaml"
    config = yaml.safe_load(snap.read_text(encoding="utf-8"))
    config["config"]["model"]["params"]["cs_loss"]["lambda_ic"] = 0.2
    snap.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="cs_loss 为"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    snap = broken / cp.c9.AI_DIR / cp.RUNS["C1-fix"] / "config_snapshot.yaml"
    config = yaml.safe_load(snap.read_text(encoding="utf-8"))
    config["config"]["trading"]["order_review_conservative"] = True
    snap.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="差异不是登记的"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.c9.AI_DIR / cp.RUNS["C0-seq"] / "summary.json",
              lambda s: s["window"].__setitem__("panel_end", "2026-06-01T00:00:00+00:00"))
    with pytest.raises(ValueError, match="越过了封存起点"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "repro_fixed.json", lambda d: d["verdict"].__setitem__("both_passed", False))
    with pytest.raises(ValueError, match="未全部通过"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "review_audit.json", lambda d: d["aggregate"].__setitem__("checks_all_passed", False))
    with pytest.raises(ValueError, match="没有全部通过"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    edit_json(broken, broken / cp.OUT_DIR / "reward_acceptance.json", lambda d: d["real"].__setitem__("passed", False))
    with pytest.raises(ValueError, match="合成验收例或真实数据只读核对未通过"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    (broken / cp.P2_DIR / f"{cp.P2_REPORT}.json").unlink()
    with pytest.raises(FileNotFoundError, match="缺少P2 报告"):
        _rebuild(broken)

    broken = _copy_tree(root, tmp_path)
    (broken / cp.c9.AI_DIR / cp.RUNS["B1"] / "config_snapshot.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="缺少配置快照"):
        _rebuild(broken)


@pytest.mark.slow
def test_compare_phase19_cli_writes_the_report_under_the_registered_folder(
    landed_p19, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _, _ = landed_p19
    monkeypatch.setattr(cp, "BOOT", {**cp.BOOT, "n_boot": 120})
    assert cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "fixture 通过"]) == 0
    printed = capsys.readouterr().out.replace("\\", "/")
    assert f"{str(root / cp.OUT_DIR / cp.REPORT).replace(chr(92), '/')}.md" in printed
    for piece in ("① 梯度修复改变了多少：", "② 截面损失能否改善扣费后表现：", "③ 拒单的盈利是否超过错失的机会：", "④ 下一轮保留哪条路线："):
        assert piece in printed, piece
    landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["boot"]["n_boot"] == 120
    assert landed["runs"] == cp.RUNS
    markdown = (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8")
    assert markdown.startswith(f"# {cp.STAGE}") and "fixture 通过" in markdown
    with pytest.raises(SystemExit):
        cli(["--root", str(root), "--gate-1", "maybe"])
    _assert_landed_p19_rebuild_matches(root, boot={**cp.BOOT, "n_boot": 120})


def _assert_landed_p19_rebuild_matches(root: Path, *, boot: dict[str, Any] | None = None) -> None:
    """入库复现断言：重建的 JSON 除生成时间外逐键相同，Markdown 逐字节相同（合成入库树与真实入库树共用）。"""
    landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    rebuilt = cp.build_p19_report(
        root, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"],
        boot=boot or cp.BOOT,
    )
    assert json.loads(json.dumps(ar.jsonable(rebuilt["data"]), ensure_ascii=False)) == landed
    assert (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8") == rebuilt["markdown"]
    assert_tables_well_formed(rebuilt["markdown"]) and "E:" not in rebuilt["markdown"]


@pytest.mark.skipif(
    not ((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists() and all(
        (REPO_ROOT / cp.c9.AI_DIR / run_id / "summary.json").exists()
        for run_id in cp.RUNS.values()
    ) and (REPO_ROOT / cp.OUT_DIR / "p0_replay.json").exists()
         and (REPO_ROOT / cp.c9.DETAILS_DIR / cp.c9.P13_RULE_RUN / "daily_nav.csv").exists()),
    reason="阶段十九横向对比报告尚未入库，或十一场运行的入库汇总 / 本地 T3_ASVOL 逐日净值不齐（缺一不可复现）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p19_report_is_reproduced_from_the_landed_runs() -> None:
    _assert_landed_p19_rebuild_matches(REPO_ROOT)
