"""【独立 AI 线 · DSR】Deflated Sharpe Ratio（Bailey & López de Prado 2014）评估与 21 折开发池的只读试验统计。

全部在**非年化的日频夏普口径**下计算：``ŜR = mean(r_d) / std(r_d, ddof=1)``，``T`` 是日收益样本数；年化净夏普只是
``ŜR × √365``（与锁定裁判层 :func:`src.judge.metrics.performance_metrics` 同一公式），本模块只在展示时换算。

* :func:`probabilistic_sharpe_ratio`：``PSR[SR*] = Φ((ŜR − SR*)·√(T−1) / √(1 − γ3·ŜR + (γ4−1)/4·ŜR²))``——γ3 是日收益偏度、
  γ4 是 Pearson 峰度（正态为 3），根号里是 Mertens (2002) 的夏普估计方差（正态时退化为 Lo (2002) 的 ``(1 + ŜR²/2)/T``）；
* :func:`expected_max_sharpe`：``E[max] ≈ √V·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))``——γ 是 Euler–Mascheroni 常数，V 是各次
  试验夏普估计的方差，N 是（有效的）独立试验数；``N = 1`` 或 ``V = 0`` 时为 0；
* :func:`effective_num_trials`：日收益相关矩阵特征值 λ 的有效秩 ``N_eff = (Σλ)² / Σλ²``——全部完全相关时为 1，全部正交时为 N；
* :func:`deflated_sharpe_ratio`：以 ``SR₀ = E[max]`` 为基准的 PSR（``N = 1`` 时与 PSR 逐位相同）；
* :func:`summarize_dev_trial_pool`：只读扫描 ``reports/indep_ai/*/``，纳入 21 折开发验证窗（``2021-03-01 ~ 2026-05-31``）基准成本档
  （0.08%）的入库账本级日收益，输出 ``n_raw`` / ``n_eff`` / ``sr_var_daily`` 与纳入清单；
* :func:`build_dsr_audit`：Phase 9 ~ 22 入库运行的只读历史体检报告。

封存红线：每场先读 ``config_snapshot.yaml`` 认定 21 折开发窗，认定了才打开 ``summary.json``——Phase 9 ~ 12 的旧汇总是 12 折、样本外延伸到
``2026-11-30``（文件里内嵌 ``2026-06-01`` 之后的日收益），Phase 12-B 的盲测汇总也不在开发窗，这些文件一个字节都不打开；纳入的每一条序列
另断言最后一天不晚于 ``2026-05-31``。本模块只读入库汇总与配置快照，不读任何本地明细，不重跑、不调参、不改任何阈值。

分支隔离：只依赖共享底座与本分支的 :mod:`src.indep_ai.backtester`（复算入库净夏普做读前核对）与 :mod:`src.indep_ai.report`
（表格与 JSON 工具），受同一条双向 AST 隔离约束；:mod:`src.indep_ai.eval_common` 把这里的评估函数原样 re-export，本模块不反向导入它。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import yaml

from ..config import DEV_SEALED_FROM, UTC
from . import backtester as bt
from .report import clock, jsonable, md_table

AI_DIR = "reports/indep_ai"
BASE_TAG = "0.0800%"  # 入库汇总里带逐日收益序列的基准成本档（fee_one_way = 0.0008）
PERIODS_PER_YEAR = 365.0  # 日线 365 天年化（bt.sharpe_of 与锁定裁判层同一常数）
EULER_GAMMA = 0.5772156649015329
DSR_PASS = 0.95  # 体检的通过线：中位集成组的 DSR(N_eff) ≥ 0.95（只描述，不构成提名或晋级判定）
DEV_FOLDS, DEV_START, DEV_END = 21, "2021-03-01", "2026-05-31"  # 21 折开发验证窗（AGENTS.md 第 6.1 节；右端之外是封存盲测集）
SEALED_FROM = DEV_SEALED_FROM.date().isoformat()
SHARPE_TOLERANCE = 1e-9  # 读前核对：复算净夏普对入库净夏普（与 eval_common.load_ai_run 同一口径）
OUT_DIR = "reports/indep_ai/dsr_audit"
REPORT = "summary"
STAGE = "DSR 历史体检 · Phase 9 ~ 22（Deflated Sharpe Ratio，Bailey & López de Prado 2014）"
TRIAL_UNIT = "一场入库运行 × 一个集成组，即入库账本级日收益序列"
WINDOW_KIND = "历史研究对照窗（21 折开发验证窗 2021-03-01 ~ 2026-05-31，按 AGENTS.md 第 6 节属于开发与内部验证池）"
_NORMAL = NormalDist()
PHASES: tuple[tuple[str, str], ...] = (  # run_id 前缀 → 阶段（纳入清单按阶段汇总；前缀长的在前）
    ("p13a2_", "阶段十三-A2"), ("p13a_", "阶段十三-A"), ("p14_", "阶段十四-G2"), ("p15_", "阶段十五-B"), ("p16_", "阶段十六"), ("p17_", "阶段十七"),
    ("p18_", "阶段十八"), ("p19_", "阶段十九"), ("p20_", "阶段二十"), ("p21_", "阶段二十一"), ("p22_", "阶段二十二"), ("p23_", "阶段二十三"),
    ("p24_", "阶段二十四"), ("p25_", "阶段二十五"), ("p26_", "阶段二十六"), ("p27_", "阶段二十七"), ("p28_", "阶段二十八"), ("p29_", "阶段二十九"),
    ("p30_", "阶段三十"), ("p32_", "阶段三十二"), ("p33_", "阶段三十三"), ("p34_", "阶段三十四"),
    # 阶段二十一 / 二十二 / 二十三 / 二十四 / 二十五 / 二十六 / 二十七 / 二十八 / 二十九 / 三十 / 三十二 / 三十三 / 三十四：只追加前缀标签，统计口径不变
)
STRATEGIES: tuple[tuple[str, str], ...] = (  # 体检名单：(代号, run_id)；前五个的代号沿用阶段二十对比模块的 REF_RUNS / 阶段十九登记
    ("G2-0-new", "p18_or_g2_0"), ("C0-seq", "p16_c0_seq"), ("C1-fix", "p19_a1_c1_fix"), ("C2-fix", "p19_a3_c2_fix"), ("B3", "p19_b3_both"),
    ("E2", "p20_e2_db08"), ("T2", "p20_t2_c2_f06"), ("T2-db06", "p20_t2_db06"), ("T3", "p20_t3_c2_f10"), ("T1-db06", "p20_t1_db06"),
)

__all__ = [
    "probabilistic_sharpe_ratio", "expected_max_sharpe", "effective_num_trials", "deflated_sharpe_ratio", "sharpe_moments", "trial_sharpe_variance",
    "scan_dev_runs", "trial_pool_summary", "summarize_dev_trial_pool", "build_dsr_audit",
]


# ======================================================================================
# 一、统计量（全部是非年化的日频口径）
# ======================================================================================
def _norm_cdf(z: float) -> float:
    return _NORMAL.cdf(z)


def _norm_ppf(p: float) -> float:
    return _NORMAL.inv_cdf(p)


def _finite(name: str, value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数，得到 {value!r}")
    return number


def sharpe_moments(returns: Any) -> dict[str, float]:
    """一条日收益序列的非年化夏普 ``ŜR = mean / std(ddof=1)``、年化净夏普 ``ŜR × √365``、偏度 γ3、Pearson 峰度 γ4 与样本数 T。

    ``γ3 = m3 / m2^{3/2}``、``γ4 = m4 / m2²``，``m_k = (1/T)·Σ(r − mean)^k`` 是总体矩的矩估计（正态样本的 γ4 期望约为 ``3(T−1)/(T+1)``）。
    序列须为一维、至少 2 个有限值且样本标准差为正；年化净夏普与 :func:`src.indep_ai.backtester.sharpe_of` 逐位相同。"""
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("日收益须是一维序列且至少有 2 个观测")
    if not np.all(np.isfinite(values)):
        raise ValueError("日收益里有非有限值")
    mean, std = float(values.mean()), float(values.std(ddof=1))
    if not std > 0.0:
        raise ValueError("日收益的样本标准差为 0，夏普无定义")
    centered = values - mean
    m2 = float(np.mean(centered ** 2))
    sr = mean / std
    return {
        "n_obs": int(values.size), "sr": sr, "sr_annual": sr * math.sqrt(PERIODS_PER_YEAR),
        "skew": float(np.mean(centered ** 3)) / m2 ** 1.5, "kurt": float(np.mean(centered ** 4)) / m2 ** 2,
    }


def probabilistic_sharpe_ratio(sr: float, n_obs: int, *, skew: float = 0.0, kurt: float = 3.0, benchmark: float = 0.0) -> float:
    """概率夏普 ``PSR[SR*] = Φ((ŜR − SR*)·√(T−1) / √(1 − γ3·ŜR + (γ4−1)/4·ŜR²))``（Bailey & López de Prado 2014 式 (4)）。

    ``sr`` 是**非年化**的日频夏普估计，``n_obs`` 是日收益样本数 T，``skew`` / ``kurt`` 是日收益的偏度与 Pearson 峰度（缺省取正态的 0 / 3，
    此时退化为 Lo 2002 的 ``Φ(ŜR·√(T−1)/√(1 + ŜR²/2))``），``benchmark`` 是被检验的基准夏普 SR*（缺省 0）。根号里的 Mertens 方差项
    不为正时 PSR 无定义，直接报错。"""
    for name, value in (("sr", sr), ("skew", skew), ("kurt", kurt), ("benchmark", benchmark)):
        _finite(name, value)
    count = _finite("n_obs", n_obs)
    if count < 2.0 or count != int(count):
        raise ValueError(f"n_obs 须是不小于 2 的整数，得到 {n_obs!r}")
    if kurt < 1.0:
        raise ValueError(f"Pearson 峰度不小于 1，得到 {kurt!r}")
    variance = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if not variance > 0.0:
        raise ValueError(f"Mertens 方差项 1 − γ3·ŜR + (γ4−1)/4·ŜR² = {variance!r} 不为正，PSR 无定义")
    return _norm_cdf((sr - benchmark) * math.sqrt(count - 1.0) / math.sqrt(variance))


def expected_max_sharpe(n_trials: float, sr_var: float) -> float:
    """N 次独立试验的期望最大夏普 ``E[max] ≈ √V·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))``（同文式 (5)）。

    ``sr_var`` 是各次试验**非年化日频**夏普估计的方差 V，``n_trials`` 是独立试验数 N（可以是 :func:`effective_num_trials` 给出的非整数）；
    ``N = 1`` 或 ``V = 0`` 时期望最大值就是 0，DSR 退化为 PSR。展开式在 N 略大于 1（约 1.26 以下）时会给出负值，按公式如实返回。"""
    count, variance = _finite("n_trials", n_trials), _finite("sr_var", sr_var)
    if count < 1.0:
        raise ValueError(f"n_trials 不小于 1，得到 {n_trials!r}")
    if variance < 0.0:
        raise ValueError(f"sr_var 不小于 0，得到 {sr_var!r}")
    if count == 1.0 or variance == 0.0:
        return 0.0
    if count >= 1.0e15:
        raise ValueError(f"n_trials = {n_trials!r} 太大，1 − 1/N 在浮点数下已经是 1")
    return math.sqrt(variance) * (
        (1.0 - EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / count) + EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (count * math.e))
    )


def effective_num_trials(corr: Any) -> float:
    """有效试验数：相关矩阵特征值 λ 的有效秩 ``N_eff = (Σλ)² / Σλ²``（相关矩阵的迹是 N，全部完全相关 → 1，全部正交 → N）。

    入参是各试验日收益的 Pearson 相关矩阵（方阵、对称、对角线为 1）；数值上略为负的特征值截到 0，结果不小于 1。"""
    matrix = np.asarray(corr, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("corr 须是非空方阵")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("corr 里有非有限值")
    if not np.allclose(matrix, matrix.T, atol=1.0e-8, rtol=0.0) or not np.allclose(np.diag(matrix), 1.0, atol=1.0e-8, rtol=0.0):
        raise ValueError("corr 须是对称矩阵且对角线为 1")
    eigen = np.clip(np.linalg.eigvalsh((matrix + matrix.T) / 2.0), 0.0, None)
    total = float(eigen.sum())
    if not total > 0.0:
        raise ValueError("corr 的特征值之和不为正")
    return max(1.0, total * total / float(np.sum(eigen * eigen)))


def trial_sharpe_variance(sr_values: Any) -> float:
    """各次试验非年化日频夏普的样本方差（``ddof = 1``；至少 2 个有限值）。"""
    values = np.asarray(sr_values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("sr_values 须是一维序列且至少有 2 个有限值")
    return float(np.var(values, ddof=1))


def deflated_sharpe_ratio(sr: float, n_obs: int, *, skew: float, kurt: float, n_trials: float, sr_var: float) -> float:
    """紧缩夏普 ``DSR = PSR[SR₀]``，基准 ``SR₀ = expected_max_sharpe(n_trials, sr_var)``；``n_trials = 1`` 时与 PSR 逐位相同。"""
    return probabilistic_sharpe_ratio(sr, n_obs, skew=skew, kurt=kurt, benchmark=expected_max_sharpe(n_trials, sr_var))


# ======================================================================================
# 二、21 折开发池的只读扫描：先看配置快照认定窗口，认定了才打开入库汇总
# ======================================================================================
def phase_of(run_id: str) -> str:
    for prefix, label in PHASES:
        if run_id.startswith(prefix):
            return label
    return "其他"


def _snapshot_facts(config: dict[str, Any]) -> dict[str, str]:
    """配置快照 ``config`` 段里的窗口事实（日期只取前 10 位；``n_folds`` 在配置里可能是字符串）。"""
    data, folds = config.get("data") or {}, config.get("folds") or {}
    return {
        "n_folds": str(folds.get("n_folds", "")), "oos_start": str(folds.get("oos_start", ""))[:10], "oos_end": str(folds.get("oos_end", ""))[:10],
        "data_end": str(data.get("end", ""))[:10], "sealed_from": str(data.get("sealed_from", ""))[:10],
    }


def _is_dev_window(facts: dict[str, str]) -> bool:
    return (
        facts["n_folds"] == str(DEV_FOLDS) and facts["oos_start"] == DEV_START and facts["oos_end"] == DEV_END
        and facts["data_end"] == DEV_END and facts["sealed_from"] == SEALED_FROM
    )


def _describe(facts: dict[str, str]) -> str:
    return f"{facts['n_folds'] or '?'} 折，样本外 {facts['oos_start'] or '?'} ~ {facts['oos_end'] or '?'}，数据右端 {facts['data_end'] or '?'}"


def _median_unit(landed: dict[str, float], declared: str) -> str:
    """一场运行的中位集成组：入库账本单元里净夏普居中的那一个（奇数个单元时就是入库汇总登记的 ``median_seed``）。"""
    order = sorted(landed, key=lambda unit: (landed[unit], unit))
    if len(order) % 2:
        middle = order[len(order) // 2]
        if declared in landed and abs(landed[declared] - landed[middle]) > SHARPE_TOLERANCE:
            raise ValueError(f"入库汇总登记的中位单元 {declared} 的净夏普 {landed[declared]!r} 不是居中的 {landed[middle]!r}")
        return middle
    middle = float(np.median(list(landed.values())))
    return min(order[len(order) // 2 - 1: len(order) // 2 + 1], key=lambda unit: (abs(landed[unit] - middle), unit != declared))


def _load_dev_run(run_id: str, path: Path) -> dict[str, Any]:
    """一场已被配置快照认定为 21 折开发窗的入库运行：打开汇总，逐集成组核对基准档日收益，并断言不越出开发窗（即不越封存线）。"""
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke"):
        raise ValueError(f"{run_id} 的汇总来自冒烟测试（合成数据），不能进入 DSR 试验池")
    window = summary.get("window") or {}
    facts = {
        "n_folds": str(window.get("n_folds", "")), "oos_start": str(window.get("oos_start", ""))[:10], "oos_end": str(window.get("oos_end", ""))[:10],
        "data_end": str(window.get("panel_end", ""))[:10], "sealed_from": SEALED_FROM,
    }
    if not _is_dev_window(facts):
        raise ValueError(f"{run_id} 的配置快照认定 21 折开发窗，但入库汇总的窗口是 {_describe(facts)}")
    if str((summary.get("cost") or {}).get("base_tag")) != BASE_TAG:
        raise ValueError(f"{run_id} 的基准成本档不是 {BASE_TAG}")
    units = [str(unit) for unit in summary.get("seeds") or []]
    if not units or len(set(units)) != len(units):
        raise ValueError(f"{run_id} 的入库账本单元（seeds）为空或有重复")
    series, dates, landed = {}, {}, {}
    for unit in units:
        level = ((summary.get("runs") or {}).get(unit) or {}).get("levels", {}).get(BASE_TAG)
        if not level:
            raise ValueError(f"{run_id}/{unit} 的入库汇总里没有基准档 {BASE_TAG} 的明细")
        days = [str(day)[:10] for day in level.get("daily_dates") or []]
        values = np.asarray(level.get("daily_returns") or [], dtype=float)
        if values.ndim != 1 or values.size < 2 or len(days) != values.size:
            raise ValueError(f"{run_id}/{unit} 的基准档日收益与日期长度不一致，或不足 2 天")
        if any(later <= earlier for earlier, later in zip(days[:-1], days[1:], strict=True)):
            raise ValueError(f"{run_id}/{unit} 的基准档日期不是严格递增")
        if days[0] < DEV_START or days[-1] > DEV_END:
            raise ValueError(
                f"{run_id}/{unit} 的基准档日收益越出 21 折开发窗 {DEV_START} ~ {DEV_END}（{days[0]} ~ {days[-1]}；{SEALED_FROM} 起是封存盲测集）"
            )
        if window.get("n_days") != values.size:
            raise ValueError(f"{run_id}/{unit} 的基准档天数 {values.size} 与入库汇总 window.n_days {window.get('n_days')!r} 不一致")
        moments = sharpe_moments(values)
        target = level.get("metrics", {}).get("sharpe")
        if target is None or not math.isfinite(float(target)):
            raise ValueError(f"{run_id}/{unit} 的入库汇总里基准档净夏普缺失（{target!r}）")
        target = float(target)
        if abs(moments["sr_annual"] - target) > SHARPE_TOLERANCE or abs(bt.sharpe_of(values) - target) > SHARPE_TOLERANCE:
            raise ValueError(f"{run_id}/{unit} 的基准档日收益与入库净夏普对不上（复算 {moments['sr_annual']!r} 对入库 {target!r}）")
        series[unit], dates[unit], landed[unit] = values, days, target
    if any(dates[unit] != dates[units[0]] for unit in units):
        raise ValueError(f"{run_id} 的各集成组日期轴不一致")
    median = ((((summary.get("aggregate") or {}).get("levels") or {}).get(BASE_TAG) or {}).get("metrics") or {}).get("sharpe") or {}
    return {
        "run_id": run_id, "phase": phase_of(run_id), "model_kind": str((summary.get("model") or {}).get("kind")), "units": units,
        "median_unit": _median_unit(landed, str(summary.get("median_seed"))), "landed_median_sharpe": median.get("median"),
        "series": series, "dates": dates, "landed_sharpe": landed,
    }


def later_phases(until: str) -> set[str]:
    """:data:`PHASES` 里排在 ``until`` 之后的全部阶段标签（``until`` 必须是其中一个标签）。"""
    labels = [label for _, label in PHASES]
    if until not in labels:
        raise ValueError(f"until 必须是 PHASES 里的阶段标签之一，收到 {until!r}")
    return set(labels[labels.index(until) + 1:])


def scan_dev_runs(root: Path, ai_dir: str = AI_DIR, *, until: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """只读扫描 ``<root>/<ai_dir>/`` 下的入库运行目录，返回 ``{"included": [...], "skipped": [...]}``。

    每个目录按固定次序判定：没有 ``summary.json`` 的不是一场运行（跳过）→ 没有可解析的 ``config_snapshot.yaml`` 就无法认定窗口
    （跳过，汇总未打开）→ 快照不是 21 折开发窗（跳过，汇总未打开）→ 认定了才打开 ``summary.json`` 逐集成组核对
    （:func:`_load_dev_run`：任何一项对不上直接报错，而不是静默跳过）。本审计自己的输出目录不参与扫描。``included`` 里每场运行的
    ``series`` 是内存里的数组，不直接进 JSON。``until``（阶段标签）给出时，晚于它的阶段入库的运行记进 ``skipped``（写明原因）而不进试验池——
    各阶段的横向对比报告据此只按「本阶段及更早」的试验池计算第七项，之后入库的运行不会改变已入库报告的复现。"""
    folder = Path(root) / ai_dir
    if not folder.is_dir():
        raise FileNotFoundError(f"缺少入库汇总目录 {folder}")
    dropped = later_phases(until) if until is not None else set()
    included: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for run_dir in sorted(folder.iterdir(), key=lambda path: path.name):
        if not run_dir.is_dir():
            continue
        run_id, summary_path, snapshot_path = run_dir.name, run_dir / "summary.json", run_dir / "config_snapshot.yaml"
        if run_id == Path(OUT_DIR).name:
            continue  # 本审计自己的输出目录不参与扫描（否则报告第一次生成与之后重生成的未纳入清单会差一项）
        if not summary_path.exists():
            skipped.append({"run_id": run_id, "reason": "无 summary.json（不是一场运行的入库目录）"})
            continue
        try:
            facts = _snapshot_facts(yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))["config"]) if snapshot_path.exists() else None
        except (yaml.YAMLError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            facts = None
        if facts is None:
            skipped.append({"run_id": run_id, "reason": "没有可解析的 config_snapshot.yaml，无法认定窗口；summary.json 未打开"})
            continue
        if not _is_dev_window(facts):
            skipped.append({"run_id": run_id, "reason": f"非 21 折开发窗（快照：{_describe(facts)}）；summary.json 未打开", "snapshot": facts})
            continue
        if phase_of(run_id) in dropped:
            skipped.append({"run_id": run_id, "reason": f"晚于 {until} 的阶段入库的运行；试验池只计到 {until}，summary.json 未打开"})
            continue
        included.append(_load_dev_run(run_id, summary_path))
    return {"included": included, "skipped": skipped}


# ======================================================================================
# 三、试验池统计：n_raw / n_eff / sr_var_daily 与纳入清单
# ======================================================================================
def trial_pool_summary(scan: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """:func:`scan_dev_runs` 的纳入序列 → 试验池统计（全部可 JSON 化）。

    * ``n_runs`` 纳入的运行数，``n_raw`` 纳入的账本级序列数（一个试验 = 一场运行的一个集成组）；
    * ``sr_var_daily``：各试验非年化日频夏普的样本方差（``ddof = 1``）；
    * ``n_eff``：各试验日收益相关矩阵特征值的有效秩（:func:`effective_num_trials`）；
    * ``expected_max_sr``：按 ``n_raw`` 与按 ``n_eff`` 的期望最大夏普（日频与年化）；
    * ``included`` / ``runs`` / ``by_phase`` / ``skipped``：纳入清单与未纳入清单。纳入序列的日期轴必须完全一致。"""
    runs = scan["included"]
    trials = [(run, unit) for run in runs for unit in run["units"]]
    if len(trials) < 2:
        raise ValueError("试验池至少要有两条日收益序列")
    axes = {tuple(run["dates"][unit]) for run, unit in trials}
    if len(axes) != 1:
        raise ValueError("纳入序列的日期轴不一致，无法对齐到同一组日期")
    days = list(next(iter(axes)))
    matrix = np.vstack([run["series"][unit] for run, unit in trials])
    sr_daily = matrix.mean(axis=1) / matrix.std(axis=1, ddof=1)
    sr_annual = sr_daily * math.sqrt(PERIODS_PER_YEAR)
    corr = np.corrcoef(matrix)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    eigen = np.linalg.eigvalsh(corr)[::-1]
    n_raw, n_eff = len(trials), effective_num_trials(corr)
    sr_var = trial_sharpe_variance(sr_daily)
    owner = np.asarray([run["run_id"] for run, _ in trials])
    off = ~np.eye(n_raw, dtype=bool)
    same = owner[:, None] == owner[None, :]
    expected = {
        label: {"daily": expected_max_sharpe(count, sr_var), "annual": expected_max_sharpe(count, sr_var) * math.sqrt(PERIODS_PER_YEAR)}
        for label, count in (("n_raw", n_raw), ("n_eff", n_eff))
    }
    phases: dict[str, dict[str, Any]] = {}
    for run in runs:
        block = phases.setdefault(run["phase"], {"phase": run["phase"], "n_runs": 0, "n_trials": 0})
        block["n_runs"] += 1
        block["n_trials"] += len(run["units"])
    return {
        "window": {"n_folds": DEV_FOLDS, "oos_start": DEV_START, "oos_end": DEV_END, "first_date": days[0], "last_date": days[-1], "n_days": len(days)},
        "base_tag": BASE_TAG, "sealed": True, "sealed_from": SEALED_FROM, "trial_unit": TRIAL_UNIT,
        "n_runs": len(runs), "n_raw": n_raw, "n_eff": n_eff,
        "sr_var_daily": sr_var, "sr_var_ddof": 1, "sr_std_daily": math.sqrt(sr_var), "sr_std_annual": math.sqrt(sr_var * PERIODS_PER_YEAR),
        "sr_daily": {"mean": float(sr_daily.mean()), "median": float(np.median(sr_daily)), "min": float(sr_daily.min()), "max": float(sr_daily.max())},
        "expected_max_sr": expected,
        "eigen": {"top": [float(value) for value in eigen[:8]], "top_share": float(eigen[0] / n_raw), "n_above_one": int((eigen > 1.0).sum())},
        "correlation": {
            "mean": float(corr[off].mean()), "median": float(np.median(corr[off])), "min": float(corr[off].min()), "max": float(corr[off].max()),
            "mean_within_run": float(corr[same & off].mean()) if (same & off).any() else None,
            "mean_between_run": float(corr[~same & off].mean()) if (~same & off).any() else None,
        },
        "by_phase": [phases[label] for _, label in PHASES if label in phases] + [block for key, block in phases.items() if key not in {label for _, label in PHASES}],
        "runs": [
            {
                "run_id": run["run_id"], "phase": run["phase"], "model_kind": run["model_kind"], "units": list(run["units"]), "n_days": len(run["dates"][run["units"][0]]),
                "sharpe_annual": {unit: float(sr_annual[index]) for index, (run_, unit) in enumerate(trials) if run_ is run},
                "median_unit": run["median_unit"], "landed_median_sharpe": run["landed_median_sharpe"],
            }
            for run in runs
        ],
        "included": [
            {
                "run_id": run["run_id"], "phase": run["phase"], "unit": unit, "n_days": len(run["dates"][unit]), "sr_daily": float(sr_daily[index]),
                "sr_annual": float(sr_annual[index]), "landed_sharpe": run["landed_sharpe"][unit], "sharpe_gap": float(sr_annual[index]) - run["landed_sharpe"][unit],
            }
            for index, (run, unit) in enumerate(trials)
        ],
        "skipped": scan["skipped"],
    }


def summarize_dev_trial_pool(root: Path, ai_dir: str = AI_DIR) -> dict[str, Any]:
    """只读扫描 + 试验池统计一步到位：``{n_runs, n_raw, n_eff, sr_var_daily, included, skipped, ...}``（见 :func:`trial_pool_summary`）。"""
    return trial_pool_summary(scan_dev_runs(root, ai_dir))


# ======================================================================================
# 四、Phase 9 ~ 22 的只读历史体检
# ======================================================================================
DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("夏普口径", "非年化日频 ŜR = mean(r_d) / std(r_d, ddof=1)，T 为日收益样本数；年化净夏普 = ŜR × √365，只用于展示"),
    ("PSR", "PSR[SR*] = Φ((ŜR − SR*)·√(T−1) / √(1 − γ3·ŜR + (γ4−1)/4·ŜR²))；γ3 是偏度、γ4 是 Pearson 峰度（正态为 3），都取矩估计"),
    ("E[max]", "E[max] ≈ √V·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))；γ = 0.5772156649…，V = sr_var_daily，N 取 n_raw 或 n_eff"),
    ("N_eff", "N_eff = (Σλ)² / Σλ²，λ 是各试验日收益相关矩阵的特征值；全部完全相关 → 1，全部正交 → N"),
    ("DSR", "DSR(N) = 以 SR₀ = E[max](N, V) 为基准的 PSR；N = 1 时与 PSR 逐位相同"),
    ("试验单元", f"{TRIAL_UNIT}；只纳入 21 折开发窗基准成本档 {BASE_TAG} 的入库日收益"),
    ("中位集成组", "一场运行的入库账本单元里净夏普居中的那一个（即入库汇总登记的 median_seed）；总表一行取它的整条序列，SR / 偏度 / 峰度 / PSR / DSR 同源"),
    ("通过线", f"中位集成组的 DSR(N_eff) ≥ {DSR_PASS:.2f}；只描述，不构成提名或晋级判定"),
)


def _evaluate(returns: np.ndarray, pool: dict[str, Any]) -> dict[str, Any]:
    """一条账本级日收益在试验池口径下的 PSR / DSR（N 取 n_eff 与 n_raw 两套并列）。"""
    moments = sharpe_moments(returns)
    extra = {"psr": probabilistic_sharpe_ratio(moments["sr"], moments["n_obs"], skew=moments["skew"], kurt=moments["kurt"])}
    for key, count in (("dsr_neff", pool["n_eff"]), ("dsr_nraw", pool["n_raw"])):
        extra[key] = deflated_sharpe_ratio(moments["sr"], moments["n_obs"], skew=moments["skew"], kurt=moments["kurt"], n_trials=count, sr_var=pool["sr_var_daily"])
    extra["passed"] = extra["dsr_neff"] >= DSR_PASS
    return {**moments, **extra}


def build_dsr_audit(root: Path, ai_dir: str = AI_DIR) -> dict[str, Any]:
    """Phase 9 ~ 22 入库运行的只读历史体检：试验池统计 + 体检名单（:data:`STRATEGIES`）逐集成组的 PSR / DSR，返回 ``{"data", "markdown"}``。"""
    scan = scan_dev_runs(root, ai_dir)
    pool = trial_pool_summary(scan)
    by_run = {run["run_id"]: run for run in scan["included"]}
    missing = [run_id for _, run_id in STRATEGIES if run_id not in by_run]
    if missing:
        raise ValueError(f"体检名单里的运行不在 21 折开发池里：{missing}")
    strategies = []
    for code, run_id in STRATEGIES:
        run = by_run[run_id]
        groups = {unit: _evaluate(run["series"][unit], pool) for unit in run["units"]}
        passed = [unit for unit in run["units"] if groups[unit]["passed"]]
        strategies.append({
            "code": code, "run_id": run_id, "phase": run["phase"], "model_kind": run["model_kind"], "unit": run["median_unit"], **groups[run["median_unit"]],
            "n_units": len(groups), "n_passed": len(passed), "units_passed": passed,
            "dsr_neff_min": min(group["dsr_neff"] for group in groups.values()), "dsr_neff_max": max(group["dsr_neff"] for group in groups.values()),
            "groups": groups,
        })
    data = jsonable({
        "created_at": datetime.now(UTC).isoformat(), "stage": STAGE, "window_kind": WINDOW_KIND, "threshold": DSR_PASS, "sealed": True, "sealed_from": SEALED_FROM,
        "definitions": [{"name": name, "text": text} for name, text in DEFINITIONS], "pool": pool, "strategies": strategies, "n_strategies": len(strategies),
        "n_passed": sum(strategy["passed"] for strategy in strategies),
        "n_passed_nraw": sum(strategy["dsr_nraw"] >= DSR_PASS for strategy in strategies),
        "n_all_groups_passed": sum(strategy["n_passed"] == strategy["n_units"] for strategy in strategies),
    })
    return {"data": data, "markdown": _render(data)}


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """``md_table`` + 落盘前自检：每行竖线数与表头相同（单元格里混进竖线直接报错）。"""
    table = md_table(header, rows)
    width = table.splitlines()[0].count("|")
    if any(line.count("|") != width for line in table.splitlines()):
        raise ValueError(f"表格列数不一致（表头 {header[0]!r}）")
    return table


def _yes(ok: bool) -> str:
    return "通过" if ok else "未通过"


def _four(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _render(data: dict[str, Any]) -> str:
    pool, strategies, expected = data["pool"], data["strategies"], data["pool"]["expected_max_sr"]
    corr, eigen = pool["correlation"], pool["eigen"]
    sr, old = pool["sr_daily"], [entry for entry in pool["skipped"] if "snapshot" in entry]
    lines = [
        f"# {STAGE}", "",
        f"- 生成时间：{clock(data['created_at'])} UTC（`scripts/audit_dsr_history.py`，只读入库汇总与配置快照，不重跑、不调参、不改任何阈值）。",
        "- 窗口性质：历史研究对照窗——21 折开发验证窗 `2021-03-01 ~ 2026-05-31` 按 AGENTS.md 第 6 节属于开发与内部验证池，本报告只是开发期的只读统计体检，"
        "不是未见样本外的证据，不构成提名或晋级判定。",
        f"- 封存红线：封存盲测集（`{SEALED_FROM}` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；配置快照不是 21 折开发窗的入库汇总"
        "（Phase 9 ~ 12 的 12 折旧汇总、Phase 12-B 盲测汇总）一个字节都没有打开（第 5 节）。",
        "- 口径：全部在非年化的日频夏普口径下计算，年化净夏普 = 日频夏普 × √365 只用于展示（第 6 节）。",
        "",
        "## 1. 体检总表", "",
        f"试验池（第 2 节）：`n_raw` = {pool['n_raw']}（{pool['n_runs']} 场入库运行 × 各自的集成组）、`n_eff` = {pool['n_eff']:.4f}、"
        f"`sr_var_daily` = {pool['sr_var_daily']:.6e}；期望最大夏普 E[max]（年化）按 `n_raw` 是 {expected['n_raw']['annual']:.4f}、按 `n_eff` 是 "
        f"{expected['n_eff']['annual']:.4f}。通过线：中位集成组的 DSR(N_eff) ≥ {data['threshold']:.2f}。体检名单 {data['n_strategies']} 条策略里 "
        f"DSR(N_eff) 通过 {data['n_passed']} 条、DSR(N_raw) 通过 {data['n_passed_nraw']} 条；全部集成组 DSR(N_eff) 都通过的有 {data['n_all_groups_passed']} 条。"
        f"两套 N 的差距来自试验池的同源程度：账本级序列的日收益非对角相关均值 {_four(corr['mean'])}（同一场运行内 {_four(corr['mean_within_run'])}），"
        f"第一特征值占 {eigen['top_share']:.2%}。",
        "",
        _table(
            ("策略", "run_id", "中位集成组", "T", "年化净夏普", "日频夏普", "偏度 γ3", "峰度 γ4", "PSR", "DSR(N_eff)", "DSR(N_raw)", f"DSR(N_eff) ≥ {data['threshold']:.2f}", "集成组通过"),
            [
                (
                    strategy["code"], f"`{strategy['run_id']}`", strategy["unit"], str(strategy["n_obs"]), f"{strategy['sr_annual']:.3f}", f"{strategy['sr']:.5f}",
                    f"{strategy['skew']:+.3f}", f"{strategy['kurt']:.2f}", f"{strategy['psr']:.4f}", f"{strategy['dsr_neff']:.4f}", f"{strategy['dsr_nraw']:.4f}",
                    _yes(strategy["passed"]), f"{strategy['n_passed']} / {strategy['n_units']}",
                )
                for strategy in strategies
            ],
        ),
        "",
        "## 2. 试验池（当前真实的全开发池）", "",
        _table(
            ("项", "值"),
            [
                ("纳入运行数 `n_runs`", str(pool["n_runs"])),
                (f"账本级序列数 `n_raw`（{TRIAL_UNIT}）", str(pool["n_raw"])),
                ("有效试验数 `n_eff`（相关矩阵特征值有效秩）", f"{pool['n_eff']:.4f}"),
                ("`sr_var_daily`（各试验日频夏普的样本方差，ddof = 1）", f"{pool['sr_var_daily']:.6e}"),
                ("日频夏普标准差 √V（年化 √(365·V)）", f"{pool['sr_std_daily']:.6f}（{pool['sr_std_annual']:.4f}）"),
                ("日频夏普 mean / median / min / max", f"{sr['mean']:.5f} / {sr['median']:.5f} / {sr['min']:.5f} / {sr['max']:.5f}"),
                ("E[max] 日频（年化）按 `n_raw`", f"{expected['n_raw']['daily']:.6f}（{expected['n_raw']['annual']:.4f}）"),
                ("E[max] 日频（年化）按 `n_eff`", f"{expected['n_eff']['daily']:.6f}（{expected['n_eff']['annual']:.4f}）"),
                ("日收益相关矩阵：非对角 mean / median / min / max", f"{corr['mean']:.4f} / {corr['median']:.4f} / {corr['min']:.4f} / {corr['max']:.4f}"),
                ("平均相关：同一场运行内 / 跨运行", f"{_four(corr['mean_within_run'])} / {_four(corr['mean_between_run'])}"),
                ("特征值前 8（降序）", "、".join(f"{value:.4f}" for value in eigen["top"])),
                ("第一特征值占比 / 大于 1 的特征值个数", f"{eigen['top_share']:.4f} / {eigen['n_above_one']}"),
                (f"日期轴（T = {pool['window']['n_days']} 天）", f"{pool['window']['first_date']} ~ {pool['window']['last_date']}"),
            ],
        ),
        "",
        "按阶段：", "",
        _table(("阶段", "纳入运行数", "账本级序列数"), [(block["phase"], str(block["n_runs"]), str(block["n_trials"])) for block in pool["by_phase"]]),
        "",
        "## 3. 纳入清单", "",
        _table(
            ("run_id", "阶段", "模型", "各集成组年化净夏普", "中位集成组", "入库跨组中位"),
            [
                (
                    f"`{run['run_id']}`", run["phase"], run["model_kind"], "、".join(f"{unit} {run['sharpe_annual'][unit]:.3f}" for unit in run["units"]),
                    run["median_unit"], f"{run['landed_median_sharpe']:.3f}",
                )
                for run in pool["runs"]
            ],
        ),
        "",
        "## 4. 逐集成组明细", "",
        _table(
            ("策略", "run_id", "集成组", "年化净夏普", "偏度 γ3", "峰度 γ4", "PSR", "DSR(N_eff)", "DSR(N_raw)", f"DSR(N_eff) ≥ {data['threshold']:.2f}"),
            [
                (
                    strategy["code"], f"`{strategy['run_id']}`", unit, f"{group['sr_annual']:.3f}", f"{group['skew']:+.3f}", f"{group['kurt']:.2f}",
                    f"{group['psr']:.4f}", f"{group['dsr_neff']:.4f}", f"{group['dsr_nraw']:.4f}", _yes(group["passed"]),
                )
                for strategy in strategies for unit, group in strategy["groups"].items()
            ],
        ),
        "",
        f"## 5. 未纳入清单（{len(pool['skipped'])} 个目录；有 summary.json 的一律未打开）", "",
        "本审计自己的输出目录 `dsr_audit` 不参与扫描；其余每个目录先看 `config_snapshot.yaml`，快照认定不是 21 折开发窗的，`summary.json` 一个字节都不打开。",
        "",
        _table(("目录", "原因"), [(f"`{entry['run_id']}`", entry["reason"]) for entry in pool["skipped"]]),
        "",
        "## 6. 口径与局限", "",
        _table(("项", "口径"), [(name, text) for name, text in DEFINITIONS]),
        "",
        "- DSR 校正的是「从 N 次试验里挑最好」的选择偏差与非正态收益下的夏普标准误；21 折开发窗在每个阶段都被反复检视（看到基准档结果后才登记下一轮），"
        "这部分信息泄露不在 N 的计数之内，DSR 通过不等于策略被证实。",
        "- `sr_var_daily` 是同一开发窗上各试验夏普的截面方差（论文口径），同时包含试验之间的真实差异与抽样噪声。",
        "- `n_eff` 度量的是试验之间**收益路径**的相关结构：账本级序列高度同源时有效试验数很小，它不等于尝试过的配置数；所以 DSR(N_eff) 与 DSR(N_raw) "
        "两套并列给出，不选择性采用其一。",
        "- 偏度 / 峰度取矩估计：正偏度缩小 Mertens 方差项（抬高 PSR），高峰度放大它（压低 PSR）；峰度很高的序列对 PSR / DSR 的正态近似更敏感。",
        f"- Phase 9 ~ 12 的 {len(old)} 场旧汇总（快照不是 21 折开发窗：12 折的样本外延伸到 `2026-11-30`、Phase 12-B 盲测的 8 折在早期历史窗）不在开发池里，"
        "本审计没有打开它们：它们既不在试验池里，也不在体检名单里。",
        "",
    ]
    return "\n".join(lines)
