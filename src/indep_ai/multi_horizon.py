"""【独立 AI 线 · 阶段二十八 Track 1】零重训信号层大小周期结合：多个周期的已入库组级预测在每个决策时点的截面上合成。

（docs/PHASE28_REGISTER.md 第 3.2 节、口径 K28-2 / K28-3；零训练、零调参、零自由参数以外的常数。）

两种事前锁定的结合规则：

1. ``weighted``——信号层多周期加权融合：决策时点 :math:`t` 的截面上各源先标准化
   :math:`z^{(h)}_{t,j} = (p^{(h)}_{t,j} - \\mu^{(h)}_t) / \\sigma^{(h)}_t`，再按锁定的正权重合成并乘回 24H 源当期的截面标准差
   （保持精确的 24H 收益量纲）：:math:`\\hat{y}^{mh}_{t,j} = \\sigma^{(24)}_t \\sum_h w_h z^{(h)}_{t,j}`。
2. ``macro_gate``——非对称「大周期方向门控 + 24H 敏捷择时」：预测原值不变，只把慢源在同一决策时点的截面 Z-score 交给回测器的
   ``entry_gate``（:mod:`src.indep_ai.backtester`，默认关闭的 ``trading.macro_gate_min_z``）：逆大周期的强噪音信号只拦新开 / 反手新腿，
   不阻碍已有持仓按 24H 平仓止损。拦截规则本身在回测器里，这里只算门控分数。

纯单时间戳横截面算子：均值与样本标准差（``ddof = 1``）、最少成员数（:data:`src.indep_ai.backtester.CS_ZSCORE_MIN_MEMBERS`）与标准差下限
（:data:`src.indep_ai.backtester.CS_ZSCORE_STD_FLOOR`）都与回测器 ``signal_mode: cs_zscore`` 的 ``zscore_scores`` 同一口径；成员不足或截面退化的
时点不合成（它的全部行不进合成预测，回测器在这些时点看不到预测、持仓顺延——与 :mod:`src.indep_ai.blend` 同口径）。只有纯函数，不读写任何文件。
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import backtester as bt

WEIGHTED, MACRO_GATE = "weighted", "macro_gate"
MH_MODES: tuple[str, ...] = (WEIGHTED, MACRO_GATE)
MH_MIN_MEMBERS = bt.CS_ZSCORE_MIN_MEMBERS  # 一个决策时点的截面至少 4 个有效成员才合成
MH_STD_FLOOR = bt.CS_ZSCORE_STD_FLOOR  # 截面样本标准差不超过它视为退化
MH_RULES: dict[str, str] = {
    WEIGHTED: (
        "信号层多周期加权融合：每个决策时点在全部源的共同有效成员上（至少 4 个、各源截面样本标准差都 > 1e-8，否则该时点不发新信号、"
        "已有持仓顺延）各做横截面 Z-score，y_mh = σ_24 × Σ_h w_h z_h（保持 24H 收益量纲）"
    ),
    MACRO_GATE: (
        "非对称大周期方向门控：24H 预测原值用于全部持仓维持与平仓；只在进入状态机前，对 sign(s_24) × z_slow < macro_gate_min_z 的合约把发往"
        "新开仓 / 反手判断的入场分数置零（只拦逆大周期的新开与反手新腿，不阻碍已有持仓按 24H 平仓止损）"
    ),
}


def _sections(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    """按决策时点切成的连续行段 ``[(起, 止)]``（要求行按决策时点升序）。"""
    if hour_idx.size and bool((np.diff(hour_idx) < 0).any()):
        raise ValueError("multi_horizon：预测的行没有按决策时点升序排列")
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    bounds = np.concatenate(([0], edges, [hour_idx.size]))
    return [(int(first), int(stop)) for first, stop in zip(bounds[:-1], bounds[1:], strict=True)]


def section_stats(values: np.ndarray) -> tuple[float, float, bool]:
    """一个决策时点的截面 ``(均值, 样本标准差 ddof = 1, 是否可合成)``：成员不足 :data:`MH_MIN_MEMBERS` 个、含非有限值或标准差不超过
    :data:`MH_STD_FLOOR` 时不可合成。求和用 ``math.fsum``（与 :func:`src.indep_ai.blend.blend_group` 同一算式）。"""
    n = int(values.size)
    if n < MH_MIN_MEMBERS or not bool(np.isfinite(values).all()):
        return 0.0, 0.0, False
    mean = math.fsum(values.tolist()) / n
    sigma = math.sqrt(math.fsum(((float(value) - mean) ** 2 for value in values.tolist())) / (n - 1))
    return mean, sigma, sigma > MH_STD_FLOOR


def weighted_group(
    hour_idx: np.ndarray, scores: Mapping[str, np.ndarray], weights: Mapping[str, float], *, main: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """一份对齐好的组级预测 ``(决策小时下标, {源名: 分数})`` → ``(保留下来的行下标, 合成分数, 逐时点统计)``。

    每个源一行一条样本、逐行对应同一条样本（调用方已核对主键一致）；权重是正数且和为 1（只核对，不归一化）；``main`` 是量纲来源
    （合成结果乘回它当期的截面标准差）。被跳过的时点的全部行不进入返回结果。
    """
    names = list(scores)
    if not names or main not in names or set(weights) != set(names):
        raise ValueError(f"multi_horizon：源 {sorted(names)}、权重 {sorted(weights)} 与量纲来源 {main!r} 不一致")
    for name in names:
        weight = float(weights[name])
        if not (weight > 0.0) or not np.isfinite(weight):
            raise ValueError(f"multi_horizon：{name} 的权重必须是正的有限数，得到 {weights[name]!r}")
        if np.asarray(scores[name]).shape != hour_idx.shape:
            raise ValueError(f"multi_horizon：{name} 的分数与决策小时下标长度不一致")
    total = math.fsum(float(value) for value in weights.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"multi_horizon：权重之和必须是 1，得到 {total!r}")
    kept: list[np.ndarray] = []
    blended: list[float] = []
    n_small = n_flat = 0
    sigma_main: list[float] = []
    sections = _sections(hour_idx)
    for first, stop in sections:
        block = {name: np.asarray(scores[name][first:stop], dtype=np.float64) for name in names}
        stats = {name: section_stats(block[name]) for name in names}
        if any(not stats[name][2] for name in names):
            if any(int(block[name].size) < MH_MIN_MEMBERS for name in names):
                n_small += 1
            else:
                n_flat += 1
            continue
        kept.append(np.arange(first, stop))
        sigma = stats[main][1]
        sigma_main.append(sigma)
        blended.extend(
            sigma * math.fsum(float(weights[name]) * (float(block[name][k]) - stats[name][0]) / stats[name][1] for name in names)
            for k in range(stop - first)
        )
    rows = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int64)
    return rows, np.asarray(blended, dtype=np.float64), {
        "n_timestamps": len(sections), "n_rows_in": int(hour_idx.size), "n_rows_out": int(rows.size),
        "n_timestamps_kept": len(kept), "n_skipped_few_members": n_small, "n_skipped_flat": n_flat,
        "mean_sigma_main": float(np.mean(sigma_main)) if sigma_main else None,
    }


def _aligned(sources: Mapping[str, Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """多个源运行同一集成组的组级预测：样本行下标与折号逐一相同（任何一处不同立即报错，不做插补或丢弃）。"""
    names = list(sources)
    rows0, folds0 = np.asarray(sources[names[0]]["rows"]), np.asarray(sources[names[0]]["fold_ids"])
    for name in names[1:]:
        if np.asarray(sources[name]["rows"]).shape != rows0.shape or not np.array_equal(np.asarray(sources[name]["rows"]), rows0):
            raise ValueError(f"multi_horizon 拒绝：源 {name} 的样本行下标与 {names[0]} 不一致（主键没有对齐到同一张样本表）")
        if not np.array_equal(np.asarray(sources[name]["fold_ids"]), folds0):
            raise ValueError(f"multi_horizon 拒绝：源 {name} 的折号与 {names[0]} 不一致")
    return rows0, folds0


def weighted_members(
    sources: Mapping[str, Mapping[str, Any]], hour_idx: np.ndarray, *, weights: Mapping[str, float], main: str, labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """多个源运行同一集成组的组级预测（:func:`src.indep_ai.pipeline.load_reused_groups` 的产物，已各自与当前样本表对齐）→ 一份与之同构的
    合成预测 ``{rows, pred, fold_ids, training, member_folds, source, multi_horizon}``（``sigma_day`` 由样本表按行提供、无需比较）。

    ``labels`` 是各源在逐成员训练登记里显示的源运行名。
    """
    rows, fold_ids = _aligned(sources)
    kept, blended, stats = weighted_group(np.asarray(hour_idx)[rows], {name: sources[name]["pred"] for name in sources}, weights, main=main)
    text = labels or {}
    # 逐成员逐折训练诊断：各源的成员各带自己的源运行名（与集成运行 training.members 同构；键里不带冒号）
    folds = {f"{key}（{text.get(name, name)}）": values for name in sources for key, values in (sources[name].get("member_folds") or {}).items()}
    return {
        "rows": rows[kept], "pred": blended, "fold_ids": fold_ids[kept], "training": [], "member_folds": folds,
        "source": None, "multi_horizon": {**stats, "mode": WEIGHTED, "weights": {name: float(weights[name]) for name in sources}, "main": main,
                                           "sources": {name: text.get(name, sources[name].get("source")) for name in sources}},
    }


def gate_scores(
    hour_idx: np.ndarray, symbol_idx: np.ndarray, slow: np.ndarray,
) -> tuple[dict[int, dict[int, float]], dict[str, Any]]:
    """慢源的组级预测 → 回测器的 ``entry_gate``：``({决策小时下标: {合约下标: z_slow}}, 统计)``。

    每个决策时点的截面 Z-score 与 :func:`weighted_group` 同一算式（``ddof = 1``）；成员不足或截面退化的时点不出现（回测器在这些时点不门控），
    个数记在统计的 ``n_skipped_sections`` 里。
    """
    hour_idx, symbol_idx, slow = np.asarray(hour_idx), np.asarray(symbol_idx), np.asarray(slow, dtype=np.float64)
    if not (hour_idx.size == symbol_idx.size == slow.size):
        raise ValueError(f"multi_horizon：门控的三个数组长度不一致 {hour_idx.size} / {symbol_idx.size} / {slow.size}")
    gate: dict[int, dict[int, float]] = {}
    n_skipped = 0
    sections = _sections(hour_idx)
    for first, stop in sections:
        values = slow[first:stop]
        mean, sigma, ok = section_stats(values)
        if not ok:
            n_skipped += 1
            continue
        gate[int(hour_idx[first])] = {
            int(j): (float(value) - mean) / sigma for j, value in zip(symbol_idx[first:stop].tolist(), values.tolist(), strict=True)
        }
    return gate, {"n_timestamps": len(sections), "n_timestamps_gated": len(gate), "n_skipped_sections": n_skipped, "n_rows": int(slow.size)}


__all__ = [
    "MACRO_GATE", "MH_MIN_MEMBERS", "MH_MODES", "MH_RULES", "MH_STD_FLOOR", "WEIGHTED", "gate_scores", "section_stats", "weighted_group", "weighted_members",
]
