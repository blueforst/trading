"""统一模型接口（实验层）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class ModelBase(ABC):
    """所有模型实现同一接口：``fit(X, y, ...)`` 之后 ``predict(X)``。

    * ``X`` 是 ``(n_samples, n_features)`` 的 float 矩阵，列顺序与 ``feature_names`` 一致；
    * ``y`` 是训练目标（一期为截面 RankNorm 标签，取值 ``[-1, 1]``）；
    * ``group`` 是每个样本所属截面（分组）的整数 id，只有排序类目标需要；
    * ``timestamps`` 是每个样本的时间戳，只用于训练窗内部的尾部验证切片（早停），绝不涉及测试窗。
    """

    name: str = "base"

    def __init__(self, feature_names: Sequence[str]) -> None:
        self.feature_names: list[str] = list(feature_names)

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        group: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "ModelBase":
        """在训练样本上拟合，返回自身。"""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回与 ``X`` 行数一致的分数（越大越看多）。"""

    def feature_importance(self) -> dict[str, float]:
        """特征重要性（和为 1）；不支持的模型抛 ``NotImplementedError``。"""
        raise NotImplementedError(f"{type(self).__name__} 不提供特征重要性")
