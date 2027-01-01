"""DSR 评估（Bailey & López de Prado 2014）与 Phase 9 ~ 22 只读历史体检的测试。

纯函数逐项手算核对（正态手算基准、非正态项、无定义边界、N = 1 退化、N_eff 的全相关 / 正交 / 等相关边界、矩估计与锁定裁判层的夏普逐位一致）；
伪造入库树上的试验池统计、封存断言（越界即报错、非开发窗的 summary.json 一个字节都不打开）、体检报告与入口（只写审计目录、不改写任何
既有文件）；真实入库树上的封存核对与落盘复现。
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
import yaml

import src.indep_ai as src_indep_ai
import test_phase9_indep_ai as T9
from scripts.audit_dsr_history import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p20 as cp20
from src.indep_ai import compare_p9 as c9
from src.indep_ai import dsr
from src.indep_ai import eval_common as ec
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}
ND = NormalDist()
GROUPS = ("g1", "g2", "g3")
TAG = "0.0800%"
EMC = 0.5772156649015329
NAMED = dict(dsr.STRATEGIES)
NAMED_RUNS = [run_id for _, run_id in dsr.STRATEGIES]
OLD_RUNS = (  # Phase 9 ~ 12 的 23 场非开发窗入库运行：快照是 12 折 / 8 折，summary.json 里内嵌 2026-06-01 之后的日收益，审计一个字节都不能打开
    "p9_ai_b1_ridge", "p9_ai_b2_lgbm", "p9_ai_b3_catboost", "p9_ai_n1_tcn30k", "p9_ai_n2_tcn100k", "p9_ai_n3_tcn300k",
    "p10_ai_m_b1_ridge", "p10_ai_m_b2_lgbm", "p10_ai_m_b3_catboost", "p10_ai_m_n2_tcn100k", "p10_ai_r_b2_lgbm", "p10_ai_r_b3_catboost", "p10_ai_r_n2_tcn100k",
    "p11_ai_a0_rb2_ctrl", "p11_ai_a1_rb2_ens", "p11_ai_a2_rb2_fund", "p11_ai_a3_rb2_ens_fund", "p11_ai_r_n3_tcn300k", "p11_ai_rb2_seeds_ext",
    "p12a_ai_n2_fund", "p12a_ai_n2_zscore_fund", "p12b_blind_b_a3", "p12b_blind_b_a3_seeds",
)


def _phi(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _psr(sr: float, n_obs: int, skew: float, kurt: float, benchmark: float = 0.0) -> float:
    """测试侧的独立实现（``statistics.NormalDist`` 做分位、显式写出 Mertens 方差）。"""
    return ND.cdf((sr - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))


def _emax(n: float, var: float) -> float:
    return 0.0 if n == 1 else math.sqrt(var) * ((1.0 - EMC) * ND.inv_cdf(1.0 - 1.0 / n) + EMC * ND.inv_cdf(1.0 - 1.0 / (n * math.e)))


# ======================================================================================
# 一、纯函数：PSR / 期望最大夏普 / N_eff / DSR 的手算核对与边界
# ======================================================================================
def test_psr_normal_baseline_matches_the_hand_calculation():
    sr, t = 0.05, 101
    expected = _phi(sr * math.sqrt(t - 1) / math.sqrt(1.0 + sr * sr / 2.0))  # Lo (2002)：正态下 Mertens 方差退化为 (1 + ŜR²/2)/T
    assert dsr.probabilistic_sharpe_ratio(sr, t) == pytest.approx(expected, rel=0.0, abs=1.0e-15)
    assert dsr.probabilistic_sharpe_ratio(sr, t, skew=0.0, kurt=3.0) == dsr.probabilistic_sharpe_ratio(sr, t)
    assert dsr.probabilistic_sharpe_ratio(sr, t, benchmark=0.03) == pytest.approx(_phi(0.02 * 10.0 / math.sqrt(1.0 + 0.00125)), rel=0.0, abs=1.0e-15)
    assert dsr.probabilistic_sharpe_ratio(0.0, t) == 0.5
    assert dsr.probabilistic_sharpe_ratio(-sr, t) == pytest.approx(1.0 - dsr.probabilistic_sharpe_ratio(sr, t), rel=0.0, abs=1.0e-15)
    assert dsr.probabilistic_sharpe_ratio(sr, t) < dsr.probabilistic_sharpe_ratio(sr, t + 100) < dsr.probabilistic_sharpe_ratio(2.0 * sr, t + 100) < 1.0
    assert dsr.probabilistic_sharpe_ratio(sr, t, benchmark=sr) == 0.5 and dsr.probabilistic_sharpe_ratio(sr, t, benchmark=2.0 * sr) < 0.5


def test_psr_non_normal_terms_follow_the_mertens_variance():
    sr, t, skew, kurt = 0.04, 250, -0.6, 7.0
    expected = _phi(sr * math.sqrt(t - 1) / math.sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    got = dsr.probabilistic_sharpe_ratio(sr, t, skew=skew, kurt=kurt)
    assert got == pytest.approx(expected, rel=0.0, abs=1.0e-15) and 0.0 < got < 1.0
    normal = dsr.probabilistic_sharpe_ratio(sr, t)
    assert got < normal  # 负偏 + 厚尾：Mertens 方差变大，PSR 变小
    assert dsr.probabilistic_sharpe_ratio(sr, t, skew=-skew) > normal  # 正偏：方差变小，PSR 变大
    assert dsr.probabilistic_sharpe_ratio(sr, t, kurt=kurt) < normal  # 只有厚尾：方差变大
    assert dsr.probabilistic_sharpe_ratio(sr, t, skew=skew) < dsr.probabilistic_sharpe_ratio(sr, t, skew=-skew)
    mertens = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr  # 峰度用的是 Pearson 口径：把 3 当成超额峰度会算出另一个数
    assert mertens == pytest.approx(1.0 + 0.024 + 1.5 * 0.0016, rel=1.0e-15) and dsr.probabilistic_sharpe_ratio(sr, t, skew=skew, kurt=kurt - 3.0) != pytest.approx(got)


@pytest.mark.parametrize(
    "sr, n_obs, kwargs",
    [
        (0.05, 1, {}), (0.05, 2.5, {}), (float("nan"), 100, {}), (float("inf"), 100, {}),
        (1.0, 100, {"skew": 2.0}), (0.05, 100, {"kurt": 0.5}), (0.05, 100, {"skew": float("nan")}), (0.05, 100, {"benchmark": float("inf")}),
    ],
)
def test_psr_rejects_undefined_inputs(sr: float, n_obs: Any, kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        dsr.probabilistic_sharpe_ratio(sr, n_obs, **kwargs)


def test_sharpe_moments_match_hand_computed_moments_and_the_judge_definition():
    r = np.array([0.02, -0.01, 0.015, 0.0, -0.005, 0.01])
    m = dsr.sharpe_moments(r)
    mean, n = sum(r.tolist()) / r.size, r.size
    m2 = sum((x - mean) ** 2 for x in r.tolist()) / n
    m3 = sum((x - mean) ** 3 for x in r.tolist()) / n
    m4 = sum((x - mean) ** 4 for x in r.tolist()) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in r.tolist()) / (n - 1))
    assert m["n_obs"] == 6
    assert m["sr"] == pytest.approx(mean / std, rel=1.0e-15) and m["sr_annual"] == bt.sharpe_of(r) and m["sr_annual"] == m["sr"] * math.sqrt(365.0)
    assert m["skew"] == pytest.approx(m3 / m2 ** 1.5, rel=1.0e-15) and m["kurt"] == pytest.approx(m4 / m2 ** 2, rel=1.0e-15)
    assert m["kurt"] >= 1.0 and m["sr_annual"] > 0.0
    sample = np.random.default_rng(11).normal(0.0, 0.01, 200_000)  # 大样本正态：偏度 ≈ 0、Pearson 峰度 ≈ 3（不是超额峰度的 0）
    big = dsr.sharpe_moments(sample)
    assert abs(big["skew"]) < 0.02 and 2.95 < big["kurt"] < 3.05
    for bad in (np.ones(50), np.array([0.01]), np.array([[0.01, 0.02]]), np.array([0.01, np.nan, 0.02])):
        with pytest.raises(ValueError):
            dsr.sharpe_moments(bad)


def test_expected_max_sharpe_matches_the_hand_formula_and_degenerates_at_one():
    assert dsr.expected_max_sharpe(1, 0.0002) == 0.0 and dsr.expected_max_sharpe(1.0, 0.0) == 0.0 and dsr.expected_max_sharpe(3, 0.0) == 0.0
    var = 0.0002
    for n in (2, 3, 2.8, 10, 186.0):
        assert dsr.expected_max_sharpe(n, var) == pytest.approx(_emax(n, var), rel=1.0e-15)
    values = [dsr.expected_max_sharpe(n, var) for n in (2, 3, 10, 100)]
    assert values == sorted(values) and values[0] > 0.0  # N 越大期望最大值越大；N = 2 时已经是正数
    assert dsr.expected_max_sharpe(10, 0.0008) == pytest.approx(2.0 * dsr.expected_max_sharpe(10, 0.0002), rel=1.0e-15)  # ∝ √V
    for n, bad in ((0.5, var), (0.0, var), (float("nan"), var), (3, -1.0), (3, float("inf")), (1.0e16, var)):
        with pytest.raises(ValueError):
            dsr.expected_max_sharpe(n, bad)


def test_effective_num_trials_bounds_and_closed_forms():
    n = 7
    assert dsr.effective_num_trials(np.eye(n)) == pytest.approx(float(n), rel=1.0e-12)  # 全部正交 → N
    assert dsr.effective_num_trials(np.ones((n, n))) == pytest.approx(1.0, abs=1.0e-10)  # 全部完全相关 → 1
    assert dsr.effective_num_trials(np.ones((1, 1))) == 1.0
    for rho in (0.2, 0.5, 0.9):  # 等相关矩阵：特征值 1 + (N−1)ρ 与 1 − ρ（N−1 重）
        corr = np.full((n, n), rho)
        np.fill_diagonal(corr, 1.0)
        eigen = np.array([1.0 + (n - 1) * rho] + [1.0 - rho] * (n - 1))
        assert dsr.effective_num_trials(corr) == pytest.approx(eigen.sum() ** 2 / np.sum(eigen ** 2), rel=1.0e-10)
    value = dsr.effective_num_trials(np.corrcoef(np.random.default_rng(7).normal(size=(12, 5000))))  # 近似正交的随机序列
    assert 1.0 <= value <= 12.0 and value > 11.0
    broken = np.full((n, n), 0.5)
    np.fill_diagonal(broken, 1.0)
    for bad in (np.ones((3, 4)), np.ones((0, 0)), np.triu(broken), broken * 0.9, np.array([[1.0, np.nan], [np.nan, 1.0]])):
        with pytest.raises(ValueError):
            dsr.effective_num_trials(bad)


def test_dsr_is_psr_against_the_expected_maximum_and_degenerates_to_psr_at_one():
    sr, t, skew, kurt = 0.0576, 1918, -0.12, 10.5
    trials = np.array([0.02, 0.04, 0.06])
    var = dsr.trial_sharpe_variance(trials)
    assert var == float(np.var(trials, ddof=1)) == pytest.approx(0.0004, rel=1.0e-12)  # 偏差 ±0.02：平方和 0.0008，除以 (3 − 1)
    got = dsr.deflated_sharpe_ratio(sr, t, skew=skew, kurt=kurt, n_trials=3.0, sr_var=var)
    assert got == pytest.approx(_psr(sr, t, skew, kurt, _emax(3.0, var)), rel=0.0, abs=1.0e-15)
    psr = dsr.probabilistic_sharpe_ratio(sr, t, skew=skew, kurt=kurt)
    assert dsr.deflated_sharpe_ratio(sr, t, skew=skew, kurt=kurt, n_trials=1.0, sr_var=var) == psr  # N = 1：DSR 就是 PSR
    assert dsr.deflated_sharpe_ratio(sr, t, skew=skew, kurt=kurt, n_trials=3.0, sr_var=0.0) == psr
    assert got < psr and dsr.deflated_sharpe_ratio(sr, t, skew=skew, kurt=kurt, n_trials=186.0, sr_var=var) < got
    with pytest.raises(ValueError):
        dsr.trial_sharpe_variance([0.02])
    with pytest.raises(ValueError):
        dsr.deflated_sharpe_ratio(sr, t, skew=skew, kurt=kurt, n_trials=0.5, sr_var=var)


# ======================================================================================
# 二、伪造入库树：试验池统计与封存断言
# ======================================================================================
DEV_RUNS = (*NAMED_RUNS, "p99_extra_0", "p99_extra_1", "p99_extra_2")
OLD_EXAMPLES = ("p9_ai_b1_ridge", "p11_ai_a3_rb2_ens_fund")


def _series(seed: int, target: float, n_days: int) -> np.ndarray:
    """合成日收益：净夏普恰好是 ``target``（年化），各组独立。"""
    values = np.random.default_rng(seed).normal(0.0, 0.01, n_days)
    return values + (target / math.sqrt(365.0) * values.std(ddof=1) - values.mean())


def _write_run(
    root: Path, run_id: str, *, targets: tuple[float, float, float] = (0.9, 1.0, 1.1), seed: int = 0, n_days: int = 240, start: date = date(2021, 3, 1),
    folds: int = 21, oos: tuple[str, str] = ("2021-03-01", "2026-05-31"), data_end: str = "2026-05-31 23:00:00", sealed_from: str = "2026-06-01 00:00:00",
    kind: str = "mlp_multitask", smoke: bool = False, summary_folds: int | None = None, tamper: float = 0.0, with_snapshot: bool = True,
) -> dict[str, Any]:
    """一场合成的入库运行（成员键名照真实汇总）：配置快照 + 基准档逐集成组日收益。"""
    days = [(start + timedelta(days=offset)).isoformat() for offset in range(n_days)]
    returns = {unit: _series(seed + index, target, n_days) for index, (unit, target) in enumerate(zip(GROUPS, targets, strict=True))}
    sharpes = {unit: bt.sharpe_of(values) for unit, values in returns.items()}
    median = float(np.median(list(sharpes.values())))
    summary = {
        "run_id": run_id, "smoke": smoke, "model": {"kind": kind},
        "window": {"panel_end": data_end, "oos_start": f"{oos[0]}T00:00:00+00:00", "oos_end": f"{oos[1]}T23:00:00+00:00", "n_days": n_days, "n_folds": summary_folds or folds},
        "cost": {"base_tag": TAG}, "seeds": list(GROUPS), "median_seed": "g2",
        "runs": {
            unit: {"levels": {TAG: {"daily_dates": days, "daily_returns": returns[unit].tolist(), "metrics": {"sharpe": sharpes[unit] + tamper, "n_days": n_days}}}}
            for unit in GROUPS
        },
        "aggregate": {"levels": {TAG: {"metrics": {"sharpe": {"median": median, "min": min(sharpes.values()), "max": max(sharpes.values()), "median_seed": median}}}}},
    }
    folder = root / dsr.AI_DIR / run_id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    snapshot = {
        "note": "伪造快照", "config": {"run": {"name": run_id}, "data": {"end": data_end, "sealed_from": sealed_from},
                                    "folds": {"oos_start": oos[0], "oos_end": f"{oos[1]} 23:00:00", "n_folds": folds}}, "resolved": {},
    }
    if with_snapshot:
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
    return {"folder": folder, "days": days, "returns": returns, "sharpes": sharpes}


def _build_tree(root: Path) -> dict[str, dict[str, Any]]:
    """体检名单 10 场（年化净夏普从 2.6 一路抬到 4.8，保证通过 / 未通过都出现）+ 3 场其他阶段 + 2 场非开发窗 + 1 个横向对比目录。"""
    made: dict[str, dict[str, Any]] = {}
    for index, run_id in enumerate(NAMED_RUNS):  # 种子按 10 分段：各场、各集成组的序列互不相同（相邻运行共用种子会让相关系数恒为 1）
        made[run_id] = _write_run(root, run_id, targets=(2.6 + 0.2 * index, 2.8 + 0.2 * index, 3.0 + 0.2 * index), seed=100 + 10 * index)
    for index in range(3):
        made[f"p99_extra_{index}"] = _write_run(root, f"p99_extra_{index}", targets=(3.0, 3.1, 3.2), seed=200 + 10 * index)
    for run_id in OLD_EXAMPLES:  # 12 折旧汇总：内容故意写成非法 JSON，被打开就会炸
        old = _write_run(root, run_id, folds=12, oos=("2023-12-01", "2026-11-30"), data_end="2026-11-30 23:00:00", sealed_from="")
        (old["folder"] / "summary.json").write_text("NOT JSON", encoding="utf-8")
    (root / dsr.AI_DIR / "phase9_ai_round1").mkdir(parents=True)
    return made


def _spy_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    opened: list[Path] = []
    original = Path.read_text

    def spy(self: Path, *args: Any, **kwargs: Any) -> str:
        opened.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    return opened


def test_trial_pool_statistics_on_a_fabricated_tree(tmp_path: Path) -> None:
    made = _build_tree(tmp_path)
    pool = dsr.summarize_dev_trial_pool(tmp_path)
    n_runs, n_raw = len(DEV_RUNS), 3 * len(DEV_RUNS)
    assert (pool["n_runs"], pool["n_raw"]) == (n_runs, n_raw) and pool["sealed"] is True and pool["sealed_from"] == "2026-06-01" and pool["base_tag"] == TAG
    assert (pool["window"]["n_folds"], pool["window"]["first_date"], pool["window"]["last_date"], pool["window"]["n_days"]) == (21, "2021-03-01", "2021-10-26", 240)
    matrix = np.vstack([made[run_id]["returns"][unit] for run_id in DEV_RUNS for unit in GROUPS])
    sr_daily = matrix.mean(axis=1) / matrix.std(axis=1, ddof=1)
    assert pool["sr_var_daily"] == pytest.approx(sr_daily.var(ddof=1), rel=1.0e-12) and pool["sr_var_ddof"] == 1
    eigen = np.linalg.eigvalsh(np.corrcoef(matrix))
    n_eff = float(eigen.sum() ** 2 / np.sum(eigen ** 2))
    assert pool["n_eff"] == pytest.approx(n_eff, rel=1.0e-10) and 1.0 < n_eff < n_raw
    assert pool["expected_max_sr"]["n_raw"]["daily"] == pytest.approx(_emax(n_raw, sr_daily.var(ddof=1)), rel=1.0e-12)
    assert pool["expected_max_sr"]["n_eff"]["daily"] == pytest.approx(_emax(pool["n_eff"], sr_daily.var(ddof=1)), rel=1.0e-12)
    assert pool["expected_max_sr"]["n_eff"]["annual"] == pytest.approx(pool["expected_max_sr"]["n_eff"]["daily"] * math.sqrt(365.0), rel=1.0e-15)
    assert pool["expected_max_sr"]["n_eff"]["daily"] < pool["expected_max_sr"]["n_raw"]["daily"]
    assert pool["sr_daily"] == {
        "mean": pytest.approx(float(sr_daily.mean())), "median": pytest.approx(float(np.median(sr_daily))), "min": pytest.approx(float(sr_daily.min())),
        "max": pytest.approx(float(sr_daily.max())),
    }
    assert [(entry["run_id"], entry["unit"]) for entry in pool["included"]] == [(run_id, unit) for run_id in sorted(DEV_RUNS) for unit in GROUPS]
    assert all(abs(entry["sharpe_gap"]) <= 1.0e-9 and entry["n_days"] == 240 for entry in pool["included"])
    assert pool["runs"][0]["median_unit"] == "g2" and all(run["median_unit"] == "g2" for run in pool["runs"])
    assert [(block["phase"], block["n_runs"], block["n_trials"]) for block in pool["by_phase"]] == [
        ("阶段十六", 1, 3), ("阶段十八", 1, 3), ("阶段十九", 3, 9), ("阶段二十", 5, 15), ("其他", 3, 9),
    ]
    assert {entry["run_id"] for entry in pool["skipped"]} == {*OLD_EXAMPLES, "phase9_ai_round1"}
    assert all("未打开" in entry["reason"] and entry["snapshot"]["n_folds"] == "12" for entry in pool["skipped"] if entry["run_id"] in OLD_EXAMPLES)
    assert next(entry for entry in pool["skipped"] if entry["run_id"] == "phase9_ai_round1")["reason"].startswith("无 summary.json")


def test_scan_until_keeps_later_phases_out_of_the_pool_without_opening_their_summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """各阶段的横向对比只按「本阶段及更早」的试验池算第七项：晚于 until 的运行记进未纳入清单（写明原因），汇总一个字节都不打开。"""
    _build_tree(tmp_path)
    assert dsr.later_phases("阶段十九") == {"阶段二十", "阶段二十一", "阶段二十二", "阶段二十三", "阶段二十四", "阶段二十五", "阶段二十六", "阶段二十七", "阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"}
    assert dsr.later_phases("阶段二十三") == {"阶段二十四", "阶段二十五", "阶段二十六", "阶段二十七", "阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"} and dsr.later_phases("阶段二十四") == {"阶段二十五", "阶段二十六", "阶段二十七", "阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"}
    assert dsr.later_phases("阶段二十五") == {"阶段二十六", "阶段二十七", "阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"} and dsr.later_phases("阶段二十六") == {"阶段二十七", "阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"}
    assert dsr.later_phases("阶段二十七") == {"阶段二十八", "阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"} and dsr.later_phases("阶段二十八") == {"阶段二十九", "阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"}
    assert dsr.later_phases("阶段二十九") == {"阶段三十", "阶段三十二", "阶段三十三", "阶段三十四"} and dsr.later_phases("阶段三十") == {"阶段三十二", "阶段三十三", "阶段三十四"} and dsr.later_phases("阶段三十二") == {"阶段三十三", "阶段三十四"} and dsr.later_phases("阶段三十三") == {"阶段三十四"} and dsr.later_phases("阶段三十四") == set()  # 阶段三十 / 三十二 / 三十三 / 三十四 Step 0 在尾部追加了 p30_ / p32_ / p33_ / p34_
    with pytest.raises(ValueError, match="until"):
        dsr.later_phases("阶段九十九")
    opened = _spy_reads(monkeypatch)
    scan = dsr.scan_dev_runs(tmp_path, until="阶段十九")
    runs = [run["run_id"] for run in scan["included"]]
    assert not any(run_id.startswith("p20_") for run_id in runs) and any(run_id.startswith("p19_") for run_id in runs)
    assert {run["phase"] for run in scan["included"]} == {"阶段十六", "阶段十八", "阶段十九", "其他"}  # 未知前缀的运行照常纳入
    dropped = [entry for entry in scan["skipped"] if entry["run_id"].startswith("p20_")]
    assert len(dropped) == 5 and all("晚于 阶段十九" in entry["reason"] and "未打开" in entry["reason"] for entry in dropped)
    assert not any(path.name == "summary.json" and path.parent.name.startswith("p20_") for path in opened)
    assert {run["run_id"] for run in dsr.scan_dev_runs(tmp_path)["included"]} == set(DEV_RUNS)  # 缺省口径不变：全部纳入


def test_non_dev_summaries_are_never_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _build_tree(tmp_path)
    opened = _spy_reads(monkeypatch)
    pool = dsr.summarize_dev_trial_pool(tmp_path)
    texts = {path.as_posix() for path in opened}
    for run_id in OLD_EXAMPLES:  # 旧汇总只读了配置快照，summary.json 一个字节都没打开（内容是非法 JSON，打开就会炸）
        assert (tmp_path / dsr.AI_DIR / run_id / "config_snapshot.yaml").as_posix() in texts
        assert (tmp_path / dsr.AI_DIR / run_id / "summary.json").as_posix() not in texts
    assert all((tmp_path / dsr.AI_DIR / run_id / "summary.json").as_posix() in texts for run_id in DEV_RUNS)
    assert pool["n_runs"] == len(DEV_RUNS)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"start": date(2026, 1, 1), "n_days": 200}, "越出 21 折开发窗"),  # 日收益的最后一天到 2026-07-19，越过 2026-06-01 的封存线
        ({"summary_folds": 12}, "配置快照认定 21 折开发窗"),
        ({"tamper": 0.01}, "对不上"),
        ({"smoke": True}, "冒烟"),
    ],
)
def test_trial_pool_refuses_inconsistent_or_sealed_series(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    _write_run(tmp_path, "p13a_base", **kwargs)
    with pytest.raises(ValueError, match=message):
        dsr.summarize_dev_trial_pool(tmp_path)


def test_unverifiable_directories_are_skipped_without_opening_their_summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = _write_run(tmp_path, "p13a_base", with_snapshot=False)
    (broken["folder"] / "config_snapshot.yaml").write_text("- not a mapping\n", encoding="utf-8")
    _write_run(tmp_path, "p13a_f1_pool_guard", with_snapshot=False)
    _write_run(tmp_path, "p20_e2_db08")
    opened = _spy_reads(monkeypatch)
    pool = dsr.summarize_dev_trial_pool(tmp_path)
    texts = {path.as_posix() for path in opened}
    reasons = {entry["run_id"]: entry["reason"] for entry in pool["skipped"]}
    assert [run["run_id"] for run in pool["runs"]] == ["p20_e2_db08"]
    assert set(reasons) == {"p13a_base", "p13a_f1_pool_guard"} and all("未打开" in reason for reason in reasons.values())
    assert (broken["folder"] / "summary.json").as_posix() not in texts
    (tmp_path / dsr.AI_DIR / "summary.json").write_text("{}", encoding="utf-8")  # 散文件不是目录
    assert dsr.summarize_dev_trial_pool(tmp_path)["n_runs"] == 1
    with pytest.raises(FileNotFoundError):
        dsr.summarize_dev_trial_pool(tmp_path / "nowhere")


# ======================================================================================
# 三、体检报告、入口与登记
# ======================================================================================
def _assert_same_report(root: Path, landed_json: str, landed_md: str) -> dict[str, Any]:
    """落盘复现的共用核对：重新生成的报告与落盘版本除 ``created_at`` / 生成时间行外逐项相同。"""
    built = dsr.build_dsr_audit(root)
    fresh, landed = json.loads(json.dumps(built["data"], ensure_ascii=False)), json.loads(landed_json)
    assert {key: value for key, value in fresh.items() if key != "created_at"} == {key: value for key, value in landed.items() if key != "created_at"}
    before, after = landed_md.splitlines(), built["markdown"].splitlines()
    assert len(before) == len(after) and sum(a != b for a, b in zip(before, after, strict=True)) <= 1
    assert all(a == b for a, b in zip(before, after, strict=True) if not a.startswith("- 生成时间"))
    return landed


def test_audit_on_a_fabricated_tree(tmp_path: Path) -> None:
    made = _build_tree(tmp_path)
    built = dsr.build_dsr_audit(tmp_path)
    data, pool, markdown = built["data"], built["data"]["pool"], built["markdown"]
    assert_tables_well_formed(markdown)
    assert [s["code"] for s in data["strategies"]] == list(NAMED) and data["n_strategies"] == 10 and data["threshold"] == 0.95 and data["sealed"] is True
    passed = {s["code"] for s in data["strategies"] if s["passed"]}
    assert passed and passed != set(NAMED)  # 通过 / 未通过都要出现
    assert data["n_passed"] == len(passed) and data["n_passed_nraw"] == sum(s["dsr_nraw"] >= 0.95 for s in data["strategies"])
    assert data["n_all_groups_passed"] == sum(s["n_passed"] == s["n_units"] for s in data["strategies"])
    var = pool["sr_var_daily"]
    for s in data["strategies"]:
        run = made[s["run_id"]]
        assert s["unit"] == "g2" and s["n_units"] == 3 and set(s["groups"]) == set(GROUPS) and s["sr_annual"] == run["sharpes"]["g2"]
        for unit, group in s["groups"].items():
            r = run["returns"][unit]
            mean, std = float(r.mean()), float(r.std(ddof=1))
            m2 = float(np.mean((r - mean) ** 2))
            skew, kurt, sr = float(np.mean((r - mean) ** 3)) / m2 ** 1.5, float(np.mean((r - mean) ** 4)) / m2 ** 2, mean / std
            assert (group["n_obs"], group["sr"], group["skew"], group["kurt"]) == pytest.approx((240, sr, skew, kurt), rel=1.0e-15)
            assert group["psr"] == pytest.approx(_psr(sr, 240, skew, kurt), rel=0.0, abs=1.0e-15)
            assert group["dsr_neff"] == pytest.approx(_psr(sr, 240, skew, kurt, _emax(pool["n_eff"], var)), rel=0.0, abs=1.0e-15)
            assert group["dsr_nraw"] == pytest.approx(_psr(sr, 240, skew, kurt, _emax(pool["n_raw"], var)), rel=0.0, abs=1.0e-15)
            assert group["passed"] == (group["dsr_neff"] >= 0.95) and group["dsr_nraw"] <= group["dsr_neff"] <= group["psr"]
        assert s["n_passed"] == sum(g["passed"] for g in s["groups"].values())
        assert s["units_passed"] == [unit for unit in GROUPS if s["groups"][unit]["passed"]]
        assert (s["dsr_neff_min"], s["dsr_neff_max"]) == (min(g["dsr_neff"] for g in s["groups"].values()), max(g["dsr_neff"] for g in s["groups"].values()))
        assert all(s[key] == s["groups"]["g2"][key] for key in ("psr", "dsr_neff", "dsr_nraw", "passed", "skew", "kurt", "sr_annual"))
        run_ids = {run["run_id"] for run in pool["runs"]}
        assert f"| {s['code']} | `{s['run_id']}` | g2 |" in markdown and s["run_id"] in run_ids
    for text in ("一个字节都没有读", "一个字节都没有打开", "不构成提名或晋级判定", "## 6. 口径与局限", "p99_extra_0", "两套 N 的差距来自试验池的同源程度", "本审计自己的输出目录"):
        assert text in markdown, text
    assert "dsr_audit" not in {entry["run_id"] for entry in pool["skipped"]} and data["window_kind"].startswith("历史研究对照窗")
    with pytest.raises(ValueError, match="列数"):
        dsr._table(("a", "b"), [("x|y", "z"), ("1", "2")])


def test_audit_refuses_when_a_named_run_is_missing(tmp_path: Path) -> None:
    _write_run(tmp_path, "p20_e2_db08")
    with pytest.raises(ValueError, match="体检名单里的运行不在 21 折开发池里"):
        dsr.build_dsr_audit(tmp_path)


def test_cli_writes_only_the_audit_pair_and_touches_no_landed_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _build_tree(tmp_path)
    before = {path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert cli(["--root", str(tmp_path)]) == 0
    folder = tmp_path / dsr.OUT_DIR
    assert sorted(path.name for path in folder.iterdir()) == ["summary.json", "summary.md"]
    after = {path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert set(after) - set(before) == {"reports/indep_ai/dsr_audit/summary.json", "reports/indep_ai/dsr_audit/summary.md"}  # 只多出审计目录的两份文件
    assert all(after[name] == content for name, content in before.items())  # 既有文件（含旧汇总）逐字节不变
    assert_tables_well_formed((folder / "summary.md").read_text(encoding="utf-8"))
    landed = _assert_same_report(tmp_path, (folder / "summary.json").read_text(encoding="utf-8"), (folder / "summary.md").read_text(encoding="utf-8"))
    assert landed["n_strategies"] == 10 and "created_at" in landed and landed["sealed"] is True
    out = capsys.readouterr().out
    assert "dsr_audit" in out and all(code in out for code in NAMED)


def test_dsr_is_registered_isolated_and_re_exported_by_eval_common() -> None:
    module, script = REPO_ROOT / "src" / "indep_ai" / "dsr.py", REPO_ROOT / "scripts" / "audit_dsr_history.py"
    assert module.exists() and script.exists() and "dsr" in src_indep_ai.__all__ and "dsr" in src_indep_ai.__dict__ and "dsr.py" in T9.INDEP_MODULES
    assert src_roots(imported_modules(module)) <= SHARED | {"src.indep_ai"} and src_roots(imported_modules(script)) <= SHARED | {"src.indep_ai"}
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in T9.string_constants(module) if token in text})
    assert not hits, f"dsr.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    for name in ("probabilistic_sharpe_ratio", "expected_max_sharpe", "effective_num_trials", "deflated_sharpe_ratio", "sharpe_moments", "summarize_dev_trial_pool"):
        assert name in ec.__all__ and getattr(ec, name) is getattr(dsr, name) and getattr(c9, name) is getattr(dsr, name), name
    assert not {"scan_dev_runs", "build_dsr_audit", "trial_pool_summary"} & set(ec.__all__)  # 扫描与报告只住在 dsr 模块里
    assert (dsr.DSR_PASS, dsr.DEV_FOLDS, dsr.DEV_START, dsr.DEV_END, dsr.SEALED_FROM) == (0.95, 21, "2021-03-01", "2026-05-31", "2026-06-01")
    assert (dsr.AI_DIR, dsr.BASE_TAG, dsr.PERIODS_PER_YEAR) == (ec.AI_DIR, ec.BASE_TAG, 365.0)
    assert (dsr.OUT_DIR, dsr.REPORT) == ("reports/indep_ai/dsr_audit", "summary")
    for code in ("G2-0-new", "C0-seq", "C2-fix"):  # 代号 → run_id 沿用阶段二十对比模块
        assert NAMED[code] == cp20.REF_RUNS[code]
    for code in ("E2", "T2", "T3", "T2-db06", "T1-db06"):
        assert NAMED[code] == cp20.RUNS[code]
    assert NAMED["C1-fix"] == "p19_a1_c1_fix" and NAMED["B3"] == "p19_b3_both" and [code for code in NAMED] == list(NAMED)


# ======================================================================================
# 四、真实入库树：封存核对与落盘复现
# ======================================================================================
@pytest.mark.slow
def test_real_dev_pool_stays_inside_the_seal_and_never_opens_the_old_summaries(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (REPO_ROOT / dsr.AI_DIR).is_dir():
        pytest.skip("检出里没有入库汇总")
    opened = _spy_reads(monkeypatch)
    pool = dsr.summarize_dev_trial_pool(REPO_ROOT)
    texts = {path.as_posix() for path in opened}
    assert not {(REPO_ROOT / dsr.AI_DIR / run_id / "summary.json").as_posix() for run_id in OLD_RUNS} & texts  # 23 场旧汇总一个字节都没打开
    assert all((REPO_ROOT / dsr.AI_DIR / run_id / "summary.json").as_posix() in texts for run_id in NAMED_RUNS)
    assert pool["sealed"] is True and pool["sealed_from"] == "2026-06-01" and pool["window"]["last_date"] == "2026-05-31" and pool["window"]["n_days"] == 1918
    assert max(abs(entry["sharpe_gap"]) for entry in pool["included"]) <= 1.0e-9 and pool["n_raw"] == sum(len(run["units"]) for run in pool["runs"])
    assert set(NAMED_RUNS) <= {run["run_id"] for run in pool["runs"]} and not set(OLD_RUNS) & {run["run_id"] for run in pool["runs"]}
    skipped = {entry["run_id"]: entry["reason"] for entry in pool["skipped"]}
    assert set(OLD_RUNS) <= set(skipped) and all("未打开" in skipped[run_id] for run_id in OLD_RUNS)
    assert "dsr_audit" not in skipped and "p19_p2" in skipped and skipped["p19_p2"].startswith("无 summary.json")


@pytest.mark.slow
def test_landed_dsr_report_is_reproduced_from_the_landed_runs() -> None:
    landed_json, landed_md = REPO_ROOT / dsr.OUT_DIR / f"{dsr.REPORT}.json", REPO_ROOT / dsr.OUT_DIR / f"{dsr.REPORT}.md"
    if not (landed_json.exists() and landed_md.exists()):
        pytest.skip("审计报告尚未落盘")
    landed = _assert_same_report(REPO_ROOT, landed_json.read_text(encoding="utf-8"), landed_md.read_text(encoding="utf-8"))
    assert_tables_well_formed(landed_md.read_text(encoding="utf-8"))
    assert landed["n_strategies"] == len(NAMED) and set(NAMED_RUNS) <= {run["run_id"] for run in landed["pool"]["runs"]}
    assert [s["code"] for s in landed["strategies"]] == list(NAMED)
