"""【分支二 · AI Meta-Labeling / 体制识别】Purged Expanding Walk-Forward 与锁定的 LightGBM（docs/PHASE4_STAGE2_SPEC.md 3.4–3.5）。

标签与折
--------
* 标签：``y_i = 1[net_pnl_i > 0]``——候选单在基准成本（单边 0.08%）+ 真实资金费率下是否盈利（``net_pnl`` 取自分支一
  经文件接口导出的候选池 ``trades.csv``，初始净值单位）。窗口末仍未平仓的单没有已实现标签，只做预测、不进任何训练集与指标统计。
* 折：样本外窗口 ``[oos_start, oos_end + 1h)`` 按自然月切成每折 3 个月的 ``F_1..F_K``（锁定窗口下 ``K = 12``），
  第 ``k`` 折为 ``[T_k, T_{k+1})``。
* **严格 Purge**：第 ``k`` 折的训练集只含 ``signal_time < T_k`` **且** ``exit_time < T_k`` 的已平仓候选单；任何跨越 ``T_k``
  边界尚未平仓的单子一律踢出（它的最终盈亏依赖 ``T_k`` 之后的价格）。测试集是 ``T_k <= signal_time < T_{k+1}`` 的全部候选单。
* **HMM 逐折独立**：第 ``k`` 折的 HMM 只用闭合时刻早于 ``T_k`` 的 BTC 柱做 EM 与标准化，参数冻结后从面板首根柱一路
  **Forward-Only** 过滤到 ``T_{k+1}``；训练行与测试行的 ``hmm_chop_prob`` 都取这一套过滤概率（每个时点只用它及之前的观测）。
* **模型**：超参由规格书事前锁定（:class:`ModelParams` 的默认值），零搜参。某折训练样本少于 ``min_train_samples``、
  只有单一类别或根本没有训练样本时降级输出训练集基础胜率（空训练集取 0.5），不报错。

本模块不回放账本、不算绩效：它只产出每个样本外候选单的盈利概率 ``p``，映射成 ``meta_mult`` 后交给分支一回放。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from .features import FEATURES, TABLE_FEATURES, TS_US, feature_matrix
from .hmm import CHOP, ER_DIMENSION, TREND, GaussianHmm, HmmParams, fit_hmm, forward_filter, stationary_distribution

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
FOLD_MONTHS = 3  # 每折 3 个自然月（规格书 3.4：12 折季度滚动）
MIN_HMM_OBS = 2  # 拟合 HMM 需要的最少完整观测数（低于它该折的 hmm_chop_prob 全部缺失）
CALIBRATION_BINS = 5
HARD_FILTER, LINEAR = "hard_filter", "linear"
EMPTY_BASE_RATE = 0.5  # 训练集为空时的中性概率（没有基础胜率可用）


def epoch_us(stamp: datetime) -> int:
    """UTC 时刻 → 纪元微秒（整数，无浮点误差）。"""
    return (stamp.astimezone(UTC) - EPOCH) // timedelta(microseconds=1)


def _series_us(series: pl.Series) -> np.ndarray:
    return series.cast(TS_US).dt.epoch("us").to_numpy()


# --------------------------------------------------------------------------------------
# 参数（默认值即规格书锁定的常数）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WalkForwardParams:
    min_train_samples: int = 100  # 训练样本不足时降级输出基础胜率

    def __post_init__(self) -> None:
        if self.min_train_samples < 1:
            raise ValueError("min_train_samples 必须 >= 1")


@dataclass(frozen=True)
class ModelParams:
    """锁定的 LightGBM 超参（强正则浅树）。字段与默认值逐项来自规格书 3.4，零搜参。"""

    objective: str = "binary"
    max_depth: int = 3
    num_leaves: int = 7
    min_child_samples: int = 40
    learning_rate: float = 0.03
    n_estimators: int = 150
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.7
    reg_lambda: float = 5.0
    random_state: int = 42
    n_jobs: int = 4
    verbose: int = -1

    def __post_init__(self) -> None:
        if self.objective != "binary":
            raise ValueError("规格书锁定 objective = binary")
        if min(self.max_depth, self.num_leaves, self.min_child_samples, self.n_estimators, self.n_jobs) < 1:
            raise ValueError("max_depth / num_leaves / min_child_samples / n_estimators / n_jobs 必须 >= 1")
        if self.learning_rate <= 0 or self.reg_lambda < 0:
            raise ValueError("learning_rate 必须 > 0，reg_lambda 必须 >= 0")
        if not 0.0 < self.subsample <= 1.0 or not 0.0 < self.colsample_bytree <= 1.0:
            raise ValueError("subsample 与 colsample_bytree 必须在 (0, 1] 内")
        if self.subsample_freq < 0:
            raise ValueError("subsample_freq 必须 >= 0")

    def kwargs(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MappingParams:
    """盈利概率 → 入场权重乘数（规格书 3.5）：``hard_filter`` 为 ``p >= threshold`` 取 1 否则 0；``linear`` 为
    ``clip((p − floor) / span, 0, 1)``。"""

    kind: str
    threshold: float | None = None
    floor: float | None = None
    span: float | None = None

    def __post_init__(self) -> None:
        if self.kind == HARD_FILTER:
            if self.threshold is None or not 0.0 <= self.threshold <= 1.0:
                raise ValueError("hard_filter 需要 0 <= threshold <= 1")
        elif self.kind == LINEAR:
            if self.floor is None or self.span is None or self.span <= 0:
                raise ValueError("linear 需要 floor 与 span > 0")
        else:
            raise ValueError(f"mapping 只能是 {HARD_FILTER} 或 {LINEAR}，得到 {self.kind!r}")

    def apply(self, p: np.ndarray) -> np.ndarray:
        """把盈利概率映射成 ``meta_mult ∈ [0, 1]``；缺失的概率按 0 处理（不开仓）。"""
        scores = np.asarray(p, dtype=float)
        if self.kind == HARD_FILTER:
            return (np.nan_to_num(scores, nan=-1.0) >= self.threshold).astype(float)
        return np.clip((np.nan_to_num(scores, nan=-1.0) - self.floor) / self.span, 0.0, 1.0)


# --------------------------------------------------------------------------------------
# 折与 Purge
# --------------------------------------------------------------------------------------
def _add_months(stamp: datetime, months: int) -> datetime:
    index = stamp.year * 12 + (stamp.month - 1) + months
    return stamp.replace(year=index // 12, month=index % 12 + 1)


def fold_bounds(start: datetime, end: datetime, months: int = FOLD_MONTHS) -> list[tuple[datetime, datetime]]:
    """把 ``[start, end)`` 切成每块 ``months`` 个自然月的折（锚定在 ``start``），返回各折的 ``[T_k, T_{k+1})``。"""
    if end <= start:
        raise ValueError("折的终点必须晚于起点")
    bounds = [start]
    while (nxt := _add_months(bounds[-1], months)) < end:
        bounds.append(nxt)
    bounds.append(end)
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def purged_train_mask(signal_us: np.ndarray, exit_us: np.ndarray, is_open: np.ndarray, boundary_us: int) -> np.ndarray:
    """第 ``k`` 折（边界 ``T_k``）的训练行掩码：``signal_time < T_k`` 且 ``exit_time < T_k`` 且已平仓。"""
    return (
        (np.asarray(signal_us) < boundary_us) & (np.asarray(exit_us) < boundary_us) & ~np.asarray(is_open, dtype=bool)
    )


# --------------------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------------------
def _paired(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels, scores = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = np.isfinite(labels) & np.isfinite(scores)
    return labels[mask].astype(int), scores[mask]


def roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """ROC AUC（Mann–Whitney 秩和，并列取平均秩）；任一类缺失或没有样本时为 ``None``。"""
    labels, scores = _paired(y, p)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if not n_pos or not n_neg:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(labels.size)
    i = 0
    while i < labels.size:
        j = i
        while j + 1 < labels.size and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(y: np.ndarray, p: np.ndarray) -> float | None:
    """Brier 分数 ``mean((p − y)^2)``；没有样本时为 ``None``。"""
    labels, scores = _paired(y, p)
    return float(np.mean((scores - labels) ** 2)) if labels.size else None


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = CALIBRATION_BINS) -> list[dict[str, Any]]:
    """预测概率的等频分箱校准表（缺省 5 档）：每档的样本数、预测区间、平均预测概率、真实胜率与差值。"""
    labels, scores = _paired(y, p)
    if labels.size == 0:
        return []
    edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, bins + 1)))  # 预测值大量并列时档数会减少
    if edges.size < 2:  # 预测概率全部相同（例如整段都是降级折）：只有一档
        edges = np.repeat(scores[0], 2)
    index = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, edges.size - 2)
    rows: list[dict[str, Any]] = []
    for k in range(edges.size - 1):
        chosen = index == k
        if not chosen.any():
            continue
        mean_p = float(scores[chosen].mean())
        win_rate = float(labels[chosen].mean())
        rows.append(
            {
                "bin": k + 1, "n": int(chosen.sum()), "p_lo": float(scores[chosen].min()), "p_hi": float(scores[chosen].max()),
                "mean_p": mean_p, "win_rate": win_rate, "gap": win_rate - mean_p,
            }
        )
    return rows


def importance_table(models: list[LGBMClassifier | None], features: tuple[str, ...] = FEATURES) -> list[dict[str, Any]]:
    """各折 LightGBM 的增益重要性（每折先归一成占比再跨折平均，折数不同权重也不同）；按平均占比降序。"""
    shares = []
    for model in models:
        if model is None:
            continue
        gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
        shares.append(gain / gain.sum() if gain.sum() > 0 else np.zeros(len(features)))
    mean = np.mean(shares, axis=0) if shares else np.zeros(len(features))
    order = sorted(range(len(features)), key=lambda i: (-mean[i], features[i]))
    return [{"feature": features[i], "mean_gain_share": float(mean[i]), "n_folds": len(shares)} for i in order]


def oos_summary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """一组带标签样本外的整体 AUC / Brier（各折预测拼在一起后统计）。"""
    labels, scores = _paired(y, p)
    return {
        "n": int(labels.size), "n_positive": int(labels.sum()),
        "base_rate": float(labels.mean()) if labels.size else None,
        "mean_p": float(scores.mean()) if scores.size else None,
        "auc": roc_auc(labels, scores), "brier": brier_score(labels, scores),
    }


# --------------------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------------------
def make_model(params: ModelParams = ModelParams()) -> LGBMClassifier:
    """按锁定超参新建分类器。"""
    return LGBMClassifier(**params.kwargs())


def fit_fold(
    x_train: np.ndarray, y_train: np.ndarray, params: ModelParams = ModelParams(), min_train_samples: int = 100
) -> tuple[LGBMClassifier | None, float, str | None]:
    """训练一折。返回 ``(模型, 训练集基础胜率, 降级原因)``；模型为 ``None`` 表示降级输出基础胜率。"""
    n = int(y_train.size)
    base_rate = float(np.mean(y_train)) if n else EMPTY_BASE_RATE
    reason = None
    if n == 0:
        reason = "empty"
    elif n < min_train_samples:
        reason = "insufficient"
    elif np.unique(y_train).size < 2:
        reason = "single_class"
    if reason is not None:
        return None, base_rate, reason
    model = make_model(params)
    model.fit(x_train, y_train)
    return model, base_rate, None


def hmm_summary(model: GaussianHmm | None) -> dict[str, Any]:
    """一折 HMM 的参数摘要（原始量纲）：各状态的 ``er_20`` / 对数收益均值、转移矩阵与平稳分布。"""
    if model is None:
        return {"available": False}
    states = (CHOP, TREND)
    return {
        "available": True, "n_obs": model.n_obs, "n_iter": model.n_iter, "converged": model.converged,
        "log_likelihood": model.log_likelihood,
        "state_er_mean": [model.state_mean(s, ER_DIMENSION) for s in states],
        "state_log_ret_mean": [model.state_mean(s, 0) for s in states],
        "transition": model.transition.tolist(), "initial": model.initial.tolist(),
        "stationary": stationary_distribution(model.transition).tolist(),
    }


def _bar_index(btc_time_us: np.ndarray, signal_us: np.ndarray) -> np.ndarray:
    """每个候选单的 ``signal_time`` 对应的 BTC 柱下标（要求闭合时刻完全相等）；对不上记 −1。"""
    if btc_time_us.size == 0:
        return np.full(signal_us.size, -1)
    position = np.minimum(np.searchsorted(btc_time_us, signal_us), btc_time_us.size - 1)
    return np.where(btc_time_us[position] == signal_us, position, -1)


@dataclass(frozen=True)
class WalkForwardResult:
    """逐折 Walk-Forward 的结果（数组都与输入的候选表等长同序）。"""

    fold: np.ndarray  # 候选单所属折的序号（1 起）；不在任何折里为 0
    hmm_chop_prob: np.ndarray  # 各折 HMM 的前向过滤概率；不在折里或该折 HMM 不可用时为 NaN
    p: np.ndarray  # 样本外的盈利概率；不在样本外窗口里的候选单为 NaN
    folds: list[dict[str, Any]]  # 逐折诊断（训练 / 测试规模、AUC、Brier、降级原因、HMM 摘要）
    models: list[LGBMClassifier | None]  # 各折模型（降级折为 None）
    hmms: list[GaussianHmm | None]  # 各折 HMM
    train_index: list[np.ndarray]  # 各折训练行在候选表里的下标
    test_index: list[np.ndarray]  # 各折测试行在候选表里的下标


def walk_forward(
    frame: pl.DataFrame,
    btc_time_us: np.ndarray,
    btc_obs: np.ndarray,
    oos_start: datetime,
    window_end: datetime,
    *,
    hmm: HmmParams | None = None,
    model: ModelParams | None = None,
    wf: WalkForwardParams | None = None,
) -> WalkForwardResult:
    """Purged Expanding Walk-Forward（见模块文档）。

    Args:
        frame: 全部候选单（含预热期），每行有 ``signal_time / exit_time / is_open / label``（未平仓为 NaN）与 15 个特征
            （:data:`TABLE_FEATURES`），按 ``(signal_time, symbol, side)`` 升序。
        btc_time_us / btc_obs: BTC 保留柱的闭合时刻（纪元微秒，升序）与观测矩阵（:func:`src.meta_ai.features.btc_observations`）。
        oos_start / window_end: 样本外窗口 ``[oos_start, window_end)``，``window_end = oos_end + 1h``。
        hmm / model / wf: HMM、LightGBM 与 Walk-Forward 参数；``None`` 即规格书锁定值。
    """
    hmm, model, wf = hmm or HmmParams(), model or ModelParams(), wf or WalkForwardParams()
    n = frame.height
    signal_us = _series_us(frame["signal_time"]).astype(np.int64)
    exit_us = _series_us(frame["exit_time"]).astype(np.int64)
    is_open = frame["is_open"].to_numpy().astype(bool)
    label = frame["label"].to_numpy().astype(float)
    has_label = np.isfinite(label)
    base = feature_matrix(frame, TABLE_FEATURES)
    times = np.asarray(btc_time_us, dtype=np.int64)
    obs = np.asarray(btc_obs, dtype=float)
    bar_index = _bar_index(times, signal_us)

    fold_of = np.zeros(n, dtype=np.int64)
    chop_all = np.full(n, np.nan)
    p_all = np.full(n, np.nan)
    folds_info: list[dict[str, Any]] = []
    models: list[LGBMClassifier | None] = []
    hmms: list[GaussianHmm | None] = []
    train_index: list[np.ndarray] = []
    test_index: list[np.ndarray] = []
    stamps = frame["signal_time"].to_list()
    for k, (t0, t1) in enumerate(fold_bounds(oos_start, window_end), start=1):
        b0, b1 = epoch_us(t0), epoch_us(t1)
        train = purged_train_mask(signal_us, exit_us, is_open, b0) & has_label
        test = (signal_us >= b0) & (signal_us < b1)
        # 被 Purge 踢出的跨折单：信号在 T_k 之前、但 T_k 时还没平仓（或根本没平仓），它们的最终盈亏依赖 T_k 之后的价格
        purged = (signal_us < b0) & has_label & ~train
        # ---- HMM：只用 T_k 之前闭合的 BTC 柱拟合，再一路 Forward-Only 过滤到 T_{k+1} ----
        history = obs[times < b0]
        hmm_k = fit_hmm(history, hmm) if np.isfinite(history).all(axis=1).sum() >= MIN_HMM_OBS else None
        last = int(np.searchsorted(times, b1))
        chop = forward_filter(obs[:last], hmm_k)[:, CHOP] if hmm_k is not None else np.full(last, np.nan)
        usable = (bar_index >= 0) & (bar_index < last)  # 只取 T_{k+1} 之前闭合的 BTC 柱
        hmm_col = np.full(n, np.nan)
        if usable.any():
            hmm_col[usable] = chop[bar_index[usable]]
        # ---- 训练与预测 ----
        x_train = np.column_stack([base[train], hmm_col[train]])
        model_k, base_rate, fallback = fit_fold(x_train, label[train].astype(int), model, wf.min_train_samples)
        rows = np.nonzero(test)[0]
        if model_k is None:
            p_test = np.full(rows.size, base_rate)
        else:
            p_test = model_k.predict_proba(np.column_stack([base[rows], hmm_col[rows]]))[:, 1]
        p_all[rows] = p_test
        fold_of[rows] = k
        chop_all[rows] = hmm_col[rows]
        models.append(model_k)
        hmms.append(hmm_k)
        train_rows = np.nonzero(train)[0]
        train_index.append(train_rows)
        test_index.append(rows)
        summary = oos_summary(label[rows], p_test)
        folds_info.append(
            {
                "fold": k, "test_start": t0.isoformat(), "test_end": t1.isoformat(),
                "n_train": int(train_rows.size), "n_purged": int(purged.sum()), "train_base_rate": base_rate if train_rows.size else None,
                "train_first_signal": stamps[train_rows[0]].isoformat() if train_rows.size else None,
                "train_last_signal": stamps[train_rows[-1]].isoformat() if train_rows.size else None,
                "fallback": fallback, "n_test": int(rows.size), "n_test_labeled": summary["n"],
                "test_win_rate": summary["base_rate"], "test_mean_p": summary["mean_p"],
                "auc": summary["auc"], "brier": summary["brier"],
                "hmm": hmm_summary(hmm_k),
            }
        )
    if np.isinf(p_all).any():
        raise RuntimeError("样本外预测里出现了无穷大概率")
    return WalkForwardResult(fold_of, chop_all, p_all, folds_info, models, hmms, train_index, test_index)


def finalize_predictions(frame: pl.DataFrame, result: WalkForwardResult, mapping: MappingParams) -> pl.DataFrame:
    """候选表 + Walk-Forward 结果 → 带 ``fold / p / meta_mult`` 的完整预测表（行序不变，``hmm_chop_prob`` 补进 16 个特征）。

    只有落在样本外窗口里的候选单才有 ``p`` 与 ``meta_mult``；其余行（预热期）与缺失的 ``hmm_chop_prob`` 一律为 null。
    """
    p = np.asarray(result.p, dtype=float)
    in_oos = np.isfinite(p)
    mult = np.full(p.size, np.nan)
    mult[in_oos] = mapping.apply(p[in_oos])

    def column(name: str, values: np.ndarray, dtype: pl.DataType) -> pl.Expr:
        return pl.Series(name, values, dtype=dtype).fill_nan(None).alias(name)

    return frame.with_columns(
        column("hmm_chop_prob", result.hmm_chop_prob, pl.Float64),
        column("fold", result.fold, pl.Int64),
        column("p", p, pl.Float64),
        column("meta_mult", mult, pl.Float64),
    )


__all__ = [
    "CALIBRATION_BINS", "FOLD_MONTHS", "HARD_FILTER", "LINEAR", "MappingParams", "ModelParams", "WalkForwardParams", "WalkForwardResult",
    "brier_score", "calibration_table", "epoch_us", "finalize_predictions", "fit_fold", "fold_bounds", "hmm_summary", "importance_table",
    "make_model", "oos_summary", "purged_train_mask", "roc_auc", "walk_forward",
]
