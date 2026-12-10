"""LightGBM 基线模型：回归 / Huber / LambdaRank（docs/PHASE1_SPEC.md 5.1）。

* 默认 ``objective=huber``（抑制离群值），保守正则化：``learning_rate=0.03, num_leaves=15,
  min_child_samples=100, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, n_estimators=300``；
* ``n_estimators`` 固定；或按**训练窗内尾部时间切片**做早停（``early_stopping_rounds > 0``），绝不用测试窗早停；
* LightGBM 的 ``subsample``（行采样）只有在 ``subsample_freq > 0`` 时才生效，这里固定为 1，使配置的 0.8 真正起作用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .base import ModelBase

OBJECTIVES = ("huber", "regression", "lambdarank")
N_RELEVANCE_LEVELS = 31  # LambdaRank 相关度等级 0..30（LightGBM 默认 label_gain 的上限）


@dataclass(frozen=True)
class LGBMParams:
    objective: str = "huber"
    n_estimators: int = 300
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    huber_delta: float = 1.0  # objective=huber 的 alpha
    early_stopping_rounds: int = 0  # 0 = 固定 n_estimators
    valid_fraction: float = 0.1  # 早停时训练窗尾部时间切片的占比
    seed: int = 42
    n_jobs: int = -1

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective 必须是 {OBJECTIVES} 之一，得到 {self.objective!r}")
        if min(self.n_estimators, self.num_leaves, self.min_child_samples) < 1 or self.n_jobs == 0:
            raise ValueError("n_estimators / num_leaves / min_child_samples 必须 >= 1 且 n_jobs != 0")
        if not 0.0 < self.subsample <= 1.0 or not 0.0 < self.colsample_bytree <= 1.0:
            raise ValueError("subsample 与 colsample_bytree 必须在 (0, 1] 内")
        if not 0.0 < self.valid_fraction < 1.0:
            raise ValueError("valid_fraction 必须在 (0, 1) 内")
        if self.early_stopping_rounds < 0:
            raise ValueError("early_stopping_rounds 必须 >= 0")


def _group_sizes(group: np.ndarray) -> np.ndarray:
    """按组连续排列的组 id → 各组样本数。"""
    group = np.asarray(group)
    if group.size == 0:
        return np.array([], dtype=np.int64)
    return np.diff(np.r_[0, np.flatnonzero(np.diff(group)) + 1, group.size])


def relevance_labels(y: np.ndarray, group: np.ndarray) -> np.ndarray:
    """把组内连续分数转成 ``0..N_RELEVANCE_LEVELS-1`` 的整数相关度（组内分数越高相关度越大）。

    要求样本已按 ``group`` 连续且升序排列。并列分数取平均名次（得到相同的相关度）；单样本组取最高等级。
    """
    y = np.asarray(y, dtype=float)
    group = np.asarray(group)
    if y.shape != group.shape or y.ndim != 1:
        raise ValueError("y 与 group 必须是等长的一维数组")
    if np.any(np.diff(group) < 0):
        raise ValueError("样本必须按 group 连续且升序排列")
    order = np.lexsort((-y, group))  # 先按组，再按 y 降序
    grouped, ranked = group[order], y[order]
    sizes = np.diff(np.r_[0, np.flatnonzero(np.diff(grouped)) + 1, grouped.size])
    per_row = np.repeat(sizes, sizes)
    group_start = np.repeat(np.cumsum(sizes) - sizes, sizes)
    # 并列段（同组且同分数）取段内平均的组内名次（0 = y 最大）
    new_run = np.r_[True, (grouped[1:] != grouped[:-1]) | (ranked[1:] != ranked[:-1])]
    run_id = np.cumsum(new_run) - 1
    run_start = np.flatnonzero(new_run)
    run_len = np.diff(np.r_[run_start, ranked.size])
    position = run_start[run_id] + (run_len[run_id] - 1) / 2.0 - group_start
    fraction = np.where(per_row > 1, (per_row - 1 - position) / np.maximum(per_row - 1, 1), 1.0)
    out = np.empty(grouped.size, dtype=np.int32)
    out[order] = np.rint(fraction * (N_RELEVANCE_LEVELS - 1)).astype(np.int32)
    return out


class LGBMModel(ModelBase):
    """LightGBM 回归 / Huber / LambdaRank 包装。"""

    name = "lgbm"

    def __init__(self, params: LGBMParams, feature_names: Sequence[str]) -> None:
        super().__init__(feature_names)
        self.params = params
        self.estimator: Any = None
        self.best_iteration: int | None = None  # 早停选出的轮数；固定轮数时为 None

    def _build(self) -> Any:
        import lightgbm as lgb

        p = self.params
        common: dict[str, Any] = dict(
            n_estimators=p.n_estimators,
            learning_rate=p.learning_rate,
            num_leaves=p.num_leaves,
            min_child_samples=p.min_child_samples,
            subsample=p.subsample,
            subsample_freq=1,  # 行采样生效的前提
            colsample_bytree=p.colsample_bytree,
            reg_alpha=p.reg_alpha,
            reg_lambda=p.reg_lambda,
            random_state=p.seed,
            n_jobs=p.n_jobs,
            verbose=-1,
        )
        if p.objective == "lambdarank":
            return lgb.LGBMRanker(objective="lambdarank", label_gain=list(range(N_RELEVANCE_LEVELS)), **common)
        if p.objective == "huber":
            return lgb.LGBMRegressor(objective="huber", alpha=p.huber_delta, **common)
        return lgb.LGBMRegressor(objective="regression", **common)

    @staticmethod
    def _tail_split(timestamps: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        """训练窗内按时间切出尾部 ``fraction`` 的截面作验证集（早停用）。返回 ``(训练掩码, 验证掩码)``。"""
        unique = np.unique(timestamps)
        n_valid = max(1, int(round(fraction * unique.size)))
        if n_valid >= unique.size:
            raise ValueError("验证切片占比过大，训练窗内没有剩余的训练截面")
        valid = timestamps >= unique[-n_valid]
        return ~valid, valid

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        group: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "LGBMModel":
        import lightgbm as lgb

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (X.shape[0],):
            raise ValueError("X 必须是二维且与 y 行数一致")
        valid = np.isfinite(y)
        X, y = X[valid], y[valid]
        group = None if group is None else np.asarray(group)[valid]
        timestamps = None if timestamps is None else np.asarray(timestamps)[valid]
        if X.shape[0] == 0:
            raise ValueError("没有有效训练样本")

        callbacks: list[Any] = [lgb.log_evaluation(0)]
        train_idx = np.ones(X.shape[0], dtype=bool)
        valid_idx: np.ndarray | None = None
        if self.params.early_stopping_rounds > 0:
            if timestamps is None:
                raise ValueError("早停需要 timestamps 以便在训练窗内做尾部时间切片")
            train_idx, valid_idx = self._tail_split(timestamps, self.params.valid_fraction)
            callbacks.append(lgb.early_stopping(self.params.early_stopping_rounds, verbose=False))

        estimator = self._build()
        if self.params.objective == "lambdarank":
            if group is None:
                raise ValueError("lambdarank 需要 group（截面 id）")
            labels = relevance_labels(y, group)
            eval_kwargs: dict[str, Any] = {}
            if valid_idx is not None:
                eval_kwargs = dict(
                    eval_X=X[valid_idx], eval_y=labels[valid_idx], eval_group=[_group_sizes(group[valid_idx])]
                )
            estimator.fit(
                X[train_idx],
                labels[train_idx],
                group=_group_sizes(group[train_idx]),
                callbacks=callbacks,
                **eval_kwargs,
            )
        elif valid_idx is None:
            estimator.fit(X[train_idx], y[train_idx], callbacks=callbacks)
        else:
            estimator.fit(X[train_idx], y[train_idx], eval_X=X[valid_idx], eval_y=y[valid_idx], callbacks=callbacks)
        self.estimator = estimator
        # 未早停时 sklearn 接口的 best_iteration_ 为 0（表示使用全部树）
        self.best_iteration = int(getattr(estimator, "best_iteration_", 0)) or None
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("模型尚未拟合")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 and X.size:
            raise ValueError("X 必须是二维矩阵")
        return np.asarray(self.estimator.predict(X, num_iteration=self.best_iteration), dtype=float)

    @property
    def n_trees_used(self) -> int:
        """实际使用的树数（早停时为最优轮数）。"""
        if self.estimator is None:
            return 0
        return int(self.best_iteration or self.params.n_estimators)

    def feature_importance(self) -> dict[str, float]:
        """按增益归一化的特征重要性（和为 1；全部为 0 时各特征均分）。"""
        if self.estimator is None:
            raise RuntimeError("模型尚未拟合")
        gain = np.asarray(self.estimator.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = gain.sum()
        return {name: float(g / total) if total > 0 else 0.0 for name, g in zip(self.feature_names, gain)}
