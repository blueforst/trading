"""Phase 31B 归因复核：18 格（3 集成组 × 6 UTC 决策时点）偏秩相关。

主审对象只有一个：``xlag_corr_btc_168h``；另三个阶段三十一-A 的族冠军走完全相同的函数作只读附表（修订 3）。
只依赖 numpy / polars 与本包（AST 隔离不变：不导入 ``src.data_ext`` / ``src.paper`` / ``src.indep_ai``）。

口径（docs/PHASE31B_REGISTER.md K31B-9 ~ K31B-13）：
- 一个格 = 一个集成组 ``g`` × 一个决策时点 ``p ∈ {0, 4, 8, 12, 16, 20}``，只用 ``timestamp`` 的 UTC 小时等于 ``p`` 的预测行；
- 标签 = 预测文件里的 ``y_true``（24H 含资金费收益；秩与截面去均值后的残差收益完全相同）；右端越出开发窗的行标签为 NaN、自然被剔除；
- 每个决策时点 ``t`` 的有效币种集合 ``S_t``：剔除 BTC 自身，探针 / 标签 / 预测 / ``F_VOL_RANGE`` 族因子 / 月初 ADV 排名全部有限，且 ``|S_t| ≥ 8``；
- 四个控制量：截距 + 秩(预测) + 秩(F_VOL_RANGE 族因子) + 秩(月初 ADV 排名)——秩都在 ``S_t`` 内取（并列平均秩）；
  族因子按阶段三十一-A ``attribution.family_factors`` 的定义在当期池的全截面上算（含 BTC，与 31-A 同值），再在 ``S_t`` 内取秩；
  ADV 排名 = ``attribution.build_monthly_pools`` 的月初因果 30D ADV 排名（与 ``src.indep_ai.universe`` 同口径），本身无并列、秩即自身；
- 偏秩相关 = 秩(探针) 与 秩(标签) 各自对控制矩阵最小二乘投影后的残差的 Pearson 相关；
- 原始 RankIC（并列展示）= 秩(探针) 与 秩(标签) 在同一 ``S_t`` 上的 Pearson 相关（= Spearman）。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

MAIN_PROBE = "xlag_corr_btc_168h"
APPENDIX_PROBES: tuple[str, ...] = ("xlag_btc_beta_resid_24h", "path_lower_wick_24h", "oi_price_div_24h")
PHASES: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
MIN_MEMBERS = 8
EARLY_END = "2023-11-30"  # 早期段 2021-03-01 ~ 2023-11-30；近期段 2023-12-01 ~ 2026-05-31
PERIODS: tuple[str, ...] = ("full", "early", "recent")


def avg_ranks(values: np.ndarray) -> np.ndarray:
    """并列平均秩（与 ``residuals._avg_ranks`` 同式）。"""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_values = values[order]
    k = 0
    while k < n:
        m = k
        while m + 1 < n and sorted_values[m + 1] == sorted_values[k]:
            m += 1
        ranks[order[k : m + 1]] = 0.5 * (k + m) + 1.0
        k = m + 1
    return ranks


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return float("nan")
    return float((a * b).sum() / denominator)


def partial_rank_corr(
    probe: np.ndarray, label: np.ndarray, controls: Sequence[np.ndarray]
) -> tuple[float, float]:
    """一个决策时点的 ``(偏秩相关, 原始 RankIC)``；``controls`` 的每一项与 ``probe`` / ``label`` 同长（在 ``S_t`` 上）。"""
    rx, ry = avg_ranks(probe), avg_ranks(label)
    raw = _pearson(rx, ry)
    columns = [np.ones(rx.size)]
    for control in controls:
        columns.append(avg_ranks(np.asarray(control, dtype=np.float64)))
    design = np.column_stack(columns)
    beta_x, *_ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, *_ = np.linalg.lstsq(design, ry, rcond=None)
    partial = _pearson(rx - design @ beta_x, ry - design @ beta_y)
    return partial, raw


def day_blocks(days: Sequence[str]) -> list[tuple[int, int, str]]:
    """按 ``days``（行同序的 ISO 日期串）切出连续时点块 ``[(起, 止, 日期)]``。"""
    blocks: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(days) + 1):
        if i == len(days) or days[i] != days[start]:
            blocks.append((start, i, days[start]))
            start = i
    return blocks


def scan_cells(
    probes_by_name: Mapping[str, np.ndarray],
    labels: np.ndarray,
    predictions: np.ndarray,
    family_factor: np.ndarray,
    adv_rank: np.ndarray,
    exclude: np.ndarray,
    days: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """对一个格的全部行做逐时点偏秩相关。``*_by_name`` 的数组都与行同序（同一时点的行连续）。

    返回 ``{探针: {"partial": 逐时点数组, "raw": 逐时点数组, "n_members": 逐时点有效币种数, "days": 时点日期, "n_rows": 行数,
    "n_excluded_btc": 剔除的 BTC 行数}}``；无效时点记 NaN。"""
    labels = np.asarray(labels, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    family_factor = np.asarray(family_factor, dtype=np.float64)
    adv_rank = np.asarray(adv_rank, dtype=np.float64)
    exclude = np.asarray(exclude, dtype=bool)
    blocks = day_blocks(list(days))
    out: dict[str, dict[str, Any]] = {}
    for name, probe in probes_by_name.items():
        probe = np.asarray(probe, dtype=np.float64)
        partial = np.full(len(blocks), np.nan)
        raw = np.full(len(blocks), np.nan)
        members = np.zeros(len(blocks), dtype=np.int64)
        for bi, (a, b, _) in enumerate(blocks):
            keep = ~exclude[a:b] & np.isfinite(probe[a:b]) & np.isfinite(labels[a:b]) & np.isfinite(predictions[a:b]) & np.isfinite(family_factor[a:b]) & np.isfinite(adv_rank[a:b])
            n = int(keep.sum())
            members[bi] = n
            if n < MIN_MEMBERS:
                continue
            partial[bi], raw[bi] = partial_rank_corr(probe[a:b][keep], labels[a:b][keep], (predictions[a:b][keep], family_factor[a:b][keep], adv_rank[a:b][keep]))
        out[name] = {
            "partial": partial, "raw": raw, "n_members": members, "days": [d for _, _, d in blocks], "n_rows": int(labels.size),
            "n_excluded_btc": int(exclude.sum()),
        }
    return out


def period_mask(days: Sequence[str], period: str) -> np.ndarray:
    days_arr = np.asarray(days)
    if period == "full":
        return np.ones(days_arr.size, dtype=bool)
    if period == "early":
        return days_arr <= EARLY_END
    if period == "recent":
        return days_arr > EARLY_END
    raise ValueError(period)


def summarize(scan: Mapping[str, Any]) -> dict[str, Any]:
    """一个格 × 一个探针的汇总：全期 / 早期 / 近期的偏秩相关与原始 RankIC 均值、有效时点数、覆盖率。"""
    summary: dict[str, Any] = {}
    days = scan["days"]
    for period in PERIODS:
        mask = period_mask(days, period)
        n_times = int(mask.sum())
        part, raw = scan["partial"][mask], scan["raw"][mask]
        valid_p, valid_r = np.isfinite(part), np.isfinite(raw)
        summary[period] = {
            "mean_partial": float(part[valid_p].mean()) if valid_p.any() else None,
            "n_valid_partial": int(valid_p.sum()), "n_times": n_times,
            "coverage": float(valid_p.sum()) / n_times if n_times else None,
            "positive_rate": float((part[valid_p] > 0).mean()) if valid_p.any() else None,
            "mean_raw_rank_ic": float(raw[valid_r].mean()) if valid_r.any() else None,
            "n_valid_raw": int(valid_r.sum()),
            "mean_members": float(scan["n_members"][mask].mean()) if n_times else None,
        }
    return summary


def cell_summary_row(group: str, phase: int, summary: Mapping[str, Any]) -> dict[str, Any]:
    return {"group": group, "phase": phase, **{f"{period}_{key}": value for period in PERIODS for key, value in summary[period].items()}}


def median_over_cells(rows: Sequence[Mapping[str, Any]], period: str, key: str = "mean_partial") -> float | None:
    values = [row[f"{period}_{key}"] for row in rows if row.get(f"{period}_{key}") is not None]
    return float(np.median(values)) if values else None


def main_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """主判定（只对主审探针、只看 18 格的汇总行）：预先固定正方向；早、近期 18 格偏秩相关中位数均为正，且近期至少 2 个种子组各有 ≥ 4 个时点为正。"""
    by_group: dict[str, dict[str, float]] = {}
    for row in rows:
        by_group.setdefault(str(row["group"]), {})[str(row["phase"])] = row["recent_mean_partial"]
    early_median, recent_median = median_over_cells(rows, "early"), median_over_cells(rows, "recent")
    per_group = {g: {"n_phases": len(v), "n_positive": sum(1 for x in v.values() if x is not None and x > 0.0),
                     "phases_positive": sorted(int(p) for p, x in v.items() if x is not None and x > 0.0)} for g, v in by_group.items()}
    n_groups_ok = sum(1 for g, info in per_group.items() if info["n_phases"] > 0 and info["n_positive"] >= 4)
    checks = {
        "early_median_positive": early_median is not None and early_median > 0.0,
        "recent_median_positive": recent_median is not None and recent_median > 0.0,
        "recent_min_two_groups_with_four_positive_phases": n_groups_ok >= 2,
    }
    return {
        "direction": "positive (pre-registered)", "early_median": early_median, "recent_median": recent_median,
        "full_median": median_over_cells(rows, "full"), "n_cells": len(rows), "per_group_recent": per_group,
        "n_groups_with_four_positive_phases": n_groups_ok, "checks": checks, "passed": all(checks.values()),
    }
