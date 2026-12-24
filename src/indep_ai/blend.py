"""【独立 AI 线 · 阶段二十三 Track 2】异构预测级融合：两个独立源运行的同组预测，在每个决策时点的截面上做 Z-score 50 / 50 融合。

公式（docs/PHASE23_REGISTER.md 第 3.2 (C) 节，零自由参数）：在两个源预测的共同有效成员集合 ``V_t`` 上
（:math:`|V_t| \\geq 4` 且两侧截面样本标准差都 ``> 10^{-8}``，否则该时点不发新信号、已有持仓顺延）

.. math:: z^{(A)}_{t,i} = \\frac{s^{(A)}_{t,i} - \\mu^{(A)}_t}{\\sigma^{(A)}_t},\\quad
   s^{\\text{blend}}_{t,i} = \\frac{\\sigma^{(A)}_t + \\sigma^{(B)}_t}{2} \\left(0.5\\, z^{(A)}_{t,i} + 0.5\\, z^{(B)}_{t,i}\\right)

纯单时间戳横截面算子：不读任何别的时点、没有可调常数；均值与样本标准差（``ddof = 1``）、最少成员数与标准差下限
都与回测器 ``signal_mode: cs_zscore`` 的 :func:`src.indep_ai.backtester.zscore_scores` 同一口径。只有纯函数，不读写任何文件。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import backtester as bt

BLEND_MODE = "cross_sectional_zscore_blend"
BLEND_WEIGHT_A = 0.5  # 两侧等权（0.5 × z_A + 0.5 × z_B）
BLEND_RULE = (
    "异构预测级融合：每个决策时点在两个源预测的共同有效成员上（至少 4 个、两侧截面样本标准差都 > 1e-8，否则该时点不发新信号、"
    "已有持仓顺延）各做横截面 Z-score，s_blend = ((σ_A + σ_B) / 2) × (0.5 × z_A + 0.5 × z_B)"
)


def _blocks(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    """按决策时点切成的连续行段 ``[(起, 止)]``（要求行按决策时点升序）。"""
    if hour_idx.size and bool((np.diff(hour_idx) < 0).any()):
        raise ValueError("blend：预测的行没有按决策时点升序排列")
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    bounds = np.concatenate(([0], edges, [hour_idx.size]))
    return [(int(first), int(stop)) for first, stop in zip(bounds[:-1], bounds[1:], strict=True)]


def blend_group(
    hour_idx: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, *, min_members: int = bt.CS_ZSCORE_MIN_MEMBERS,
    std_floor: float = bt.CS_ZSCORE_STD_FLOOR,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """一份对齐好的组级预测 ``(决策小时下标, 源 A 分数, 源 B 分数)`` → ``(保留下来的行下标, 融合分数, 逐时点统计)``。

    两个数组逐行对应同一条样本（调用方已核对主键一致）。被跳过的时点的全部行不进入返回结果（回测器在这些时点看不到预测）。
    """
    hour_idx, score_a, score_b = (np.asarray(values) for values in (hour_idx, score_a, score_b))
    if not (hour_idx.size == score_a.size == score_b.size):
        raise ValueError(f"blend：三个数组的长度不一致 {hour_idx.size} / {score_a.size} / {score_b.size}")
    kept: list[np.ndarray] = []
    blended: list[float] = []
    n_small = n_flat = 0
    sigma_gap: list[float] = []
    for first, stop in _blocks(hour_idx):
        a, b = score_a[first:stop], score_b[first:stop]
        n = stop - first
        if n < min_members:
            n_small += 1
            continue
        mean_a, mean_b = math.fsum(a.tolist()) / n, math.fsum(b.tolist()) / n
        sigma_a = math.sqrt(math.fsum(((value - mean_a) ** 2 for value in a.tolist())) / (n - 1))
        sigma_b = math.sqrt(math.fsum(((value - mean_b) ** 2 for value in b.tolist())) / (n - 1))
        if not (sigma_a > std_floor and sigma_b > std_floor):
            n_flat += 1
            continue
        kept.append(np.arange(first, stop))
        blended.extend(
            (0.5 * (sigma_a + sigma_b)) * (BLEND_WEIGHT_A * (value - mean_a) / sigma_a + (1.0 - BLEND_WEIGHT_A) * (other - mean_b) / sigma_b)
            for value, other in zip(a.tolist(), b.tolist(), strict=True)
        )
        sigma_gap.append(abs(sigma_a - sigma_b) / max(0.5 * (sigma_a + sigma_b), 1e-300))
    rows = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int64)
    return rows, np.asarray(blended, dtype=np.float64), {
        "n_timestamps": len(_blocks(hour_idx)), "n_rows_in": int(hour_idx.size), "n_rows_out": int(rows.size),
        "n_timestamps_kept": len(kept), "n_skipped_few_members": n_small, "n_skipped_flat": n_flat,
        "mean_abs_sigma_gap": float(np.mean(sigma_gap)) if sigma_gap else None,
    }


def blend_members(left: dict[str, Any], right: dict[str, Any], hour_idx: np.ndarray, *, left_label: str, right_label: str) -> dict[str, Any]:
    """两个源运行同一集成组的组级预测（:func:`src.indep_ai.pipeline.load_reused_groups` 的产物，已各自与当前样本表对齐）→ 一份
    与之同构的融合预测 ``{rows, pred, fold_ids, training, member_folds, source, blend}``。

    严格校验：两份预测的样本行下标与折号逐一相同（任何一处不同立即报错，不做插补或丢弃）；``sigma_day`` 由样本表按行提供、无需比较。
    """
    rows_l, rows_r = np.asarray(left["rows"]), np.asarray(right["rows"])
    if rows_l.shape != rows_r.shape or not np.array_equal(rows_l, rows_r):
        raise ValueError("blend 拒绝：两个源预测的样本行不一致（主键没有对齐到同一张样本表）")
    if not np.array_equal(np.asarray(left["fold_ids"]), np.asarray(right["fold_ids"])):
        raise ValueError("blend 拒绝：两个源预测的折号不一致")
    kept, blended, stats = blend_group(np.asarray(hour_idx)[rows_l], np.asarray(left["pred"], dtype=np.float64), np.asarray(right["pred"], dtype=np.float64))
    # 逐成员逐折训练诊断：两个源的成员各带自己的源运行名（与集成运行 training.members 同构：{成员: [逐折登记]}；键里不带冒号，
    # 报告的成员名渲染把带冒号的键读成「子模型:种子」）
    folds = {f"{key}（{label}）": rows for label, member in ((left_label, left), (right_label, right)) for key, rows in (member.get("member_folds") or {}).items()}
    return {
        "rows": rows_l[kept], "pred": blended, "fold_ids": np.asarray(left["fold_ids"])[kept], "training": [], "member_folds": folds,
        "source": None, "blend": {**stats, "left": left_label, "right": right_label, "left_source": left.get("source"), "right_source": right.get("source")},
    }


__all__ = ["BLEND_MODE", "BLEND_RULE", "BLEND_WEIGHT_A", "blend_group", "blend_members"]
