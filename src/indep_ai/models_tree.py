"""【独立 AI 线 · B1 / B2 / B3】表格基线：岭回归、LightGBM、CatBoost（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 3.1）。

三组模型吃同一份 28 维同源表格特征，超参是规格书锁定的值：

* **B1** ``sklearn.linear_model.Ridge(alpha=100.0)``，折内拟合段的中位数填补 + 标准化 + ``[-5, 5]`` 截断
  （:class:`src.indep_ai.dataset.TableScaler`）；
* **B2** ``LGBMRegressor(objective="huber", alpha=0.05, learning_rate=0.03, num_leaves=15, max_depth=5,
  min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=10.0,
  n_estimators=1000)``，验证段早停 50 轮；
* **B3** ``CatBoostRegressor(loss_function="Huber:delta=0.05", learning_rate=0.03, depth=5, l2_leaf_reg=10.0,
  subsample=0.8, iterations=1500, early_stopping_rounds=50)``。

树模型原生处理 NaN，不做填补与标准化。``lightgbm`` / ``catboost`` / ``scikit-learn`` 都只在各自的训练函数里导入，
所以没装 ``indep_ai`` extra 时本模块与 B1 / B2 仍可照常使用。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
* 早停盯的是**验证段上与训练目标同一种 Huber 损失**（LightGBM 显式给出 ``eval_metric="huber"``；CatBoost 缺省就用损失函数本身）；
* 种子：LightGBM ``random_state``、CatBoost ``random_seed``；岭回归是解析解，种子不影响结果；
* LightGBM 另给 ``deterministic=True, force_col_wise=True``（同一种子在同样的数据上逐位可复现，与线程数无关），
  CatBoost 另给 ``allow_writing_files=False``（不在工作目录留下 ``catboost_info/``）；它们不改变模型与超参；
* 拟合与早停用 Winsorize 到 ``[-0.25, 0.25]`` 的标签（调用方传入 ``label_clip``），预测值本身不截断。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset import FoldFit, TableScaler
from .models_tcn import huber_loss

RIDGE, LGBM, CATBOOST = "ridge", "lgbm", "catboost"
BLEND = "lgbm_catboost_blend"  # 阶段十三-A：LightGBM 与 CatBoost 的异构双树集成（不是一个可拟合的模型，是两个子模型的等权合成）
TREE_MODELS: tuple[str, ...] = (RIDGE, LGBM, CATBOOST)


@dataclass(frozen=True)
class BlendParams:
    """双树集成（docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 3）：LightGBM 与 CatBoost 各自沿用 B2 / B3 的锁定超参。"""

    lgbm: LgbmParams
    catboost: CatBoostParams


@dataclass(frozen=True)
class RidgeParams:
    alpha: float = 100.0

    def __post_init__(self) -> None:
        if self.alpha < 0:
            raise ValueError("alpha 必须 >= 0")


@dataclass(frozen=True)
class LgbmParams:
    objective: str = "huber"
    alpha: float = 0.05
    learning_rate: float = 0.03
    num_leaves: int = 15
    max_depth: int = 5
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 10.0
    n_estimators: int = 1000
    early_stopping_rounds: int = 50

    def __post_init__(self) -> None:
        if self.n_estimators < 1 or self.early_stopping_rounds < 1:
            raise ValueError("n_estimators 与 early_stopping_rounds 必须 >= 1")


@dataclass(frozen=True)
class CatBoostParams:
    loss_function: str = "Huber:delta=0.05"
    learning_rate: float = 0.03
    depth: int = 5
    l2_leaf_reg: float = 10.0
    subsample: float = 0.8
    iterations: int = 1500
    early_stopping_rounds: int = 50

    def __post_init__(self) -> None:
        if self.iterations < 1 or self.early_stopping_rounds < 1:
            raise ValueError("iterations 与 early_stopping_rounds 必须 >= 1")


def _clip_target(y: np.ndarray, rows: np.ndarray, label_clip: float) -> np.ndarray:
    return np.clip(np.asarray(y[rows], dtype=np.float64), -label_clip, label_clip)


def fit_predict_ridge(
    tab: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray, params: RidgeParams, seed: int,
    *, label_clip: float, table_clip: float,
) -> FoldFit:
    """B1：折内拟合段估计预处理统计量，岭回归解析解，预测测试段。"""
    from sklearn.linear_model import Ridge

    started = time.perf_counter()
    scaler = TableScaler.fit(tab, fit, table_clip)
    target = _clip_target(y, fit, label_clip)
    model = Ridge(alpha=params.alpha)
    model.fit(scaler.transform(tab[fit]), target)
    prediction = model.predict(scaler.transform(tab[test])).astype(np.float64)
    validation = model.predict(scaler.transform(tab[val])).astype(np.float64)
    info: dict[str, Any] = {
        "model": RIDGE, "alpha": params.alpha, "n_features": int(tab.shape[1]), "n_fit": int(fit.size), "n_val": int(val.size),
        "n_test": int(test.size), "val_loss": huber_loss(validation, _clip_target(y, val, label_clip), 0.05),
        "best_epoch": None, "n_epochs": None, "seconds": time.perf_counter() - started, "seed": seed,
    }
    return FoldFit(pred_test=prediction, info=info)


def fit_predict_lgbm(
    tab: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray, params: LgbmParams, seed: int,
    *, label_clip: float, return_model: bool = False, sample_weight: np.ndarray | None = None, eval_weight: np.ndarray | None = None,
) -> FoldFit:
    """B2：LightGBM Huber 目标 + 验证段早停（最佳迭代数用于预测）。

    ``return_model`` 为真时把拟合后的模型一并返回（``FoldFit.model``；阶段十三的前瞻模拟盘冻结权重与特征重要性用），
    训练与预测本身一个比特都不变；缺省仍返回 ``None``，与阶段九的汇总结构相同。

    阶段十三-A2 的分层样本加权（规格书 2.2）：``sample_weight``（拟合段，与 ``fit`` 等长）传给 ``LGBMRegressor.fit``，
    ``eval_weight``（验证段，与 ``val`` 等长）传给 ``eval_sample_weight``，早停盯的是加权后的 Huber 验证损失。两个都不给时
    走阶段九的原调用（逐字相同）。``val_loss`` 仍是不加权的 Huber 验证损失（跨场可比的诊断量）；加权后的另记 ``val_loss_weighted``。
    """
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation

    started = time.perf_counter()
    model = LGBMRegressor(
        objective=params.objective, alpha=params.alpha, learning_rate=params.learning_rate, num_leaves=params.num_leaves,
        max_depth=params.max_depth, min_child_samples=params.min_child_samples, subsample=params.subsample,
        subsample_freq=params.subsample_freq, colsample_bytree=params.colsample_bytree, reg_alpha=params.reg_alpha,
        reg_lambda=params.reg_lambda, n_estimators=params.n_estimators, random_state=seed, deterministic=True,
        force_col_wise=True, verbosity=-1,
    )
    # 阶段十七-ENG（补充 3）：LightGBM 4.7 起 ``eval_set`` 弃用（LGBMDeprecationWarning，497 条 pytest 告警的来源），改用等价的
    # ``eval_X`` / ``eval_y``——验证集逐位相同（单测锁死同种子预测逐位一致），``eval_sample_weight`` 等其余参数不变
    validation = (tab[val], _clip_target(y, val, label_clip))
    callbacks = [early_stopping(params.early_stopping_rounds, verbose=False), log_evaluation(0)]
    if sample_weight is None and eval_weight is None:
        model.fit(tab[fit], _clip_target(y, fit, label_clip), eval_X=validation[0], eval_y=validation[1], eval_metric="huber", callbacks=callbacks)
    else:  # 阶段十三-A2：拟合段与早停验证段同权（验证段权重缺省时不传 eval_sample_weight）
        weighted = {"sample_weight": sample_weight, **({"eval_sample_weight": [eval_weight]} if eval_weight is not None else {})}
        model.fit(
            tab[fit], _clip_target(y, fit, label_clip), eval_X=validation[0], eval_y=validation[1], eval_metric="huber", callbacks=callbacks, **weighted,
        )
    best = int(model.best_iteration_ or params.n_estimators)
    prediction = model.predict(tab[test], num_iteration=best).astype(np.float64)
    validation = model.predict(tab[val], num_iteration=best).astype(np.float64)
    info: dict[str, Any] = {
        "model": LGBM, "best_epoch": best, "n_epochs": int(model.n_estimators_), "n_features": int(tab.shape[1]),
        "n_fit": int(fit.size), "n_val": int(val.size), "n_test": int(test.size), "seed": seed,
        "val_loss": huber_loss(validation, _clip_target(y, val, label_clip), 0.05), "seconds": time.perf_counter() - started,
    }
    if eval_weight is not None:
        info["val_loss_weighted"] = huber_loss(validation, _clip_target(y, val, label_clip), 0.05, weight=eval_weight)
    return FoldFit(pred_test=prediction, info=info, model=model if return_model else None)


def fit_predict_catboost(
    tab: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray, params: CatBoostParams, seed: int,
    *, label_clip: float, return_model: bool = False, sample_weight: np.ndarray | None = None, eval_weight: np.ndarray | None = None,
) -> FoldFit:
    """B3：CatBoost Huber 损失 + 验证段早停（自动回到最优迭代）。``return_model`` 的含义与 :func:`fit_predict_lgbm` 相同。

    阶段十三-A2 的分层样本加权（规格书 2.2）：``sample_weight`` 传给 ``CatBoostRegressor.fit``；验证段的权重 ``eval_weight``
    经 ``Pool(..., weight=)`` 作为 ``eval_set`` 传入（CatBoost 的验证集权重只能放在 Pool 里），早停盯的是加权后的 Huber 验证损失。
    两个都不给时走阶段九的原调用（逐字相同）；``val_loss`` 仍是不加权的，加权后的另记 ``val_loss_weighted``。
    """
    from catboost import CatBoostRegressor

    started = time.perf_counter()
    model = CatBoostRegressor(
        loss_function=params.loss_function, learning_rate=params.learning_rate, depth=params.depth,
        l2_leaf_reg=params.l2_leaf_reg, subsample=params.subsample, iterations=params.iterations,
        early_stopping_rounds=params.early_stopping_rounds, random_seed=seed, verbose=False, allow_writing_files=False,
    )
    if sample_weight is None and eval_weight is None:
        model.fit(tab[fit], _clip_target(y, fit, label_clip), eval_set=(tab[val], _clip_target(y, val, label_clip)))
    elif eval_weight is None:
        model.fit(tab[fit], _clip_target(y, fit, label_clip), eval_set=(tab[val], _clip_target(y, val, label_clip)), sample_weight=sample_weight)
    else:  # 阶段十三-A2：拟合段与早停验证段同权
        from catboost import Pool

        model.fit(
            tab[fit], _clip_target(y, fit, label_clip), eval_set=Pool(tab[val], label=_clip_target(y, val, label_clip), weight=eval_weight),
            sample_weight=sample_weight,
        )
    best = int(model.get_best_iteration()) + 1
    prediction = model.predict(tab[test]).astype(np.float64)
    validation = model.predict(tab[val]).astype(np.float64)
    info: dict[str, Any] = {
        "model": CATBOOST, "best_epoch": best, "n_epochs": int(model.tree_count_), "n_features": int(tab.shape[1]),
        "n_fit": int(fit.size), "n_val": int(val.size), "n_test": int(test.size), "seed": seed,
        "val_loss": huber_loss(validation, _clip_target(y, val, label_clip), 0.05), "seconds": time.perf_counter() - started,
    }
    if eval_weight is not None:
        info["val_loss_weighted"] = huber_loss(validation, _clip_target(y, val, label_clip), 0.05, weight=eval_weight)
    return FoldFit(pred_test=prediction, info=info, model=model if return_model else None)


def gain_share(model: Any, kind: str) -> np.ndarray:
    """拟合后的树模型各特征的 gain 占比（只读诊断，阶段十三-A 的特征重要性 Top-15 用）。

    LightGBM 取 ``feature_importance(importance_type="gain")``；CatBoost 没有按 gain 分解的接口，取它自己的默认重要性
    ``get_feature_importance(type="PredictionValuesChange")``（各特征对预测值的平均改变量，与训练、预测无关）后同样归一成占比。
    口径说明：两个子模型的占比来源不同（LightGBM 是分裂增益，CatBoost 是预测值改变量），跨子模型合并的平均只作定性参考。
    """
    if kind == LGBM:
        gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    elif kind == CATBOOST:
        gain = np.asarray(model.get_feature_importance(type="PredictionValuesChange"), dtype=np.float64)
    else:
        raise ValueError(f"gain 占比只对 LightGBM / CatBoost 有定义，得到 {kind!r}")
    total = float(gain.sum())
    return gain / total if total > 0.0 else np.full(gain.shape, np.nan)


__all__ = [
    "BLEND", "CATBOOST", "LGBM", "RIDGE", "TREE_MODELS", "BlendParams", "CatBoostParams", "LgbmParams", "RidgeParams", "fit_predict_catboost",
    "fit_predict_lgbm", "fit_predict_ridge", "gain_share",
]
