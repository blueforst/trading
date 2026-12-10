"""LightGBM 基线模型包装（src/models/lgbm_ranker.py）的单元测试：三种目标、早停、确定性与错误路径。"""
from __future__ import annotations

import numpy as np
import pytest

from src.models.lgbm_ranker import N_RELEVANCE_LEVELS, LGBMModel, LGBMParams, _group_sizes, relevance_labels

N_TS, N_SYM, N_FEAT = 40, 25, 5
NAMES = [f"f{i}" for i in range(N_FEAT)]


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """带真实信号的小样本：y 依赖前两个特征，按截面分组。"""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(N_TS), N_SYM)
    X = rng.normal(size=(group.size, N_FEAT))
    y = 0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.5, size=group.size)
    return X, y, group


class TestFitPredict:
    @pytest.mark.parametrize("objective", ["huber", "regression", "lambdarank"])
    def test_learns_the_planted_signal(self, objective):
        X, y, group = _data()
        model = LGBMModel(LGBMParams(objective=objective, n_estimators=60), NAMES)
        scores = model.fit(X, y, group=group, timestamps=group).predict(X)
        assert scores.shape == (X.shape[0],) and np.isfinite(scores).all()
        assert np.corrcoef(scores, y)[0, 1] > 0.5
        assert model.n_trees_used == 60 and model.best_iteration is None

    def test_same_seed_is_deterministic(self):
        X, y, _ = _data()
        params = LGBMParams(n_estimators=30, subsample=0.5, colsample_bytree=0.5)
        a = LGBMModel(params, NAMES).fit(X, y).predict(X)
        b = LGBMModel(params, NAMES).fit(X, y).predict(X)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_give_different_models(self):
        X, y, _ = _data()
        a = LGBMModel(LGBMParams(n_estimators=30, subsample=0.5, colsample_bytree=0.5, seed=1), NAMES).fit(X, y).predict(X)
        b = LGBMModel(LGBMParams(n_estimators=30, subsample=0.5, colsample_bytree=0.5, seed=2), NAMES).fit(X, y).predict(X)
        assert not np.array_equal(a, b)

    def test_row_subsampling_is_active(self):
        """LightGBM 的 subsample 需要 subsample_freq > 0 才生效，否则同种子换 subsample 结果不变。"""
        X, y, _ = _data()
        a = LGBMModel(LGBMParams(n_estimators=30, subsample=0.2), NAMES).fit(X, y).predict(X)
        b = LGBMModel(LGBMParams(n_estimators=30, subsample=1.0), NAMES).fit(X, y).predict(X)
        assert not np.allclose(a, b)

    def test_non_finite_targets_are_dropped(self):
        X, y, _ = _data()
        keep = np.ones(y.size, dtype=bool)
        keep[[3, 7, 11]] = False
        y = y.copy()
        y[~keep] = np.nan
        with_nan = LGBMModel(LGBMParams(n_estimators=20), NAMES).fit(X, y).predict(X)
        pre_filtered = LGBMModel(LGBMParams(n_estimators=20), NAMES).fit(X[keep], y[keep]).predict(X)
        np.testing.assert_array_equal(with_nan, pre_filtered)

    def test_feature_importance_is_normalized_gain(self):
        X, y, _ = _data()
        model = LGBMModel(LGBMParams(n_estimators=40), NAMES).fit(X, y)
        importance = model.feature_importance()
        assert list(importance) == NAMES
        assert sum(importance.values()) == pytest.approx(1.0)
        assert importance["f0"] > importance["f4"] and importance["f1"] > importance["f4"]


class TestEarlyStopping:
    def test_tail_split_is_used_and_trees_are_capped(self):
        X, y, group = _data()
        params = LGBMParams(n_estimators=500, early_stopping_rounds=5, valid_fraction=0.25)
        model = LGBMModel(params, NAMES).fit(X, y, timestamps=group)
        assert model.best_iteration is not None
        assert 0 < model.n_trees_used < params.n_estimators
        train_mask, valid_mask = model._tail_split(group, params.valid_fraction)
        assert train_mask.sum() + valid_mask.sum() == group.size
        # 验证集是时间上最后 25% 的截面，且与训练集不相交
        assert group[valid_mask].min() >= group[train_mask].max() + 1

    def test_tail_split_keeps_whole_cross_sections(self):
        """验证切片按“截面”而不是按行数切：同一时间戳的行不会被拆到训练与验证两边。"""
        timestamps = np.repeat(np.arange(10), np.r_[np.full(9, 100), 7])  # 最后一个截面只有 7 行
        train, valid = LGBMModel._tail_split(timestamps, 0.2)
        assert set(timestamps[valid]) == {8, 9} and set(timestamps[train]) == set(range(8))
        assert train.sum() + valid.sum() == timestamps.size
        with pytest.raises(ValueError, match="验证切片占比过大"):
            LGBMModel._tail_split(timestamps, 0.999)

    def test_early_stopping_requires_timestamps(self):
        X, y, _ = _data()
        with pytest.raises(ValueError, match="早停需要 timestamps"):
            LGBMModel(LGBMParams(early_stopping_rounds=5), NAMES).fit(X, y)

    def test_early_stopping_with_lambdarank(self):
        X, y, group = _data()
        model = LGBMModel(
            LGBMParams(objective="lambdarank", n_estimators=300, early_stopping_rounds=5), NAMES
        ).fit(X, y, group=group, timestamps=group)
        assert 0 < model.n_trees_used <= 300


class TestRelevanceLabels:
    def test_higher_score_gets_higher_relevance_within_group(self):
        group = np.repeat(np.arange(3), 4)
        y = np.array([0.9, -0.4, 0.1, 0.5, -1.0, -0.9, 0.0, 1.0, 0.2, 0.2, -0.2, 0.4])
        labels = relevance_labels(y, group)
        assert labels.dtype == np.int32 and labels.min() >= 0 and labels.max() <= N_RELEVANCE_LEVELS - 1
        for g in range(3):
            part = labels[group == g]
            order = np.argsort(-y[group == g])
            assert np.all(np.diff(part[order]) <= 0)  # y 降序时相关度不增
        assert labels[0] == N_RELEVANCE_LEVELS - 1 and labels[1] == 0

    def test_ties_share_a_label_and_unsorted_groups_raise(self):
        labels = relevance_labels(np.array([0.3, 0.3, 0.3, -0.5, 0.5]), np.array([0, 0, 0, 1, 1]))
        assert len(set(labels[:3].tolist())) == 1  # 三个并列分数 → 平均名次 → 同一相关度
        assert labels[3] == 0 and labels[4] == N_RELEVANCE_LEVELS - 1
        with pytest.raises(ValueError, match="升序"):
            relevance_labels(np.array([0.1, 0.2]), np.array([1, 0]))
        with pytest.raises(ValueError):
            relevance_labels(np.ones(3), np.ones(2))

    def test_group_sizes(self):
        assert _group_sizes(np.array([0, 0, 1, 1, 1, 4])).tolist() == [2, 3, 1]
        assert _group_sizes(np.array([], dtype=int)).tolist() == []


class TestErrors:
    def test_predict_before_fit(self):
        with pytest.raises(RuntimeError, match="尚未拟合"):
            LGBMModel(LGBMParams(), NAMES).predict(np.zeros((2, N_FEAT)))

    def test_lambdarank_needs_group(self):
        X, y, _ = _data()
        with pytest.raises(ValueError, match="lambdarank 需要 group"):
            LGBMModel(LGBMParams(objective="lambdarank"), NAMES).fit(X, y)

    def test_empty_training_set(self):
        with pytest.raises(ValueError, match="没有有效训练样本"):
            LGBMModel(LGBMParams(), NAMES).fit(np.zeros((0, N_FEAT)), np.zeros(0))

    def test_shape_mismatch(self):
        X, y, _ = _data()
        with pytest.raises(ValueError, match="行数一致"):
            LGBMModel(LGBMParams(), NAMES).fit(X, y[:-1])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"objective": "quantile"},
            {"n_estimators": 0},
            {"num_leaves": 0},
            {"min_child_samples": 0},
            {"subsample": 0.0},
            {"subsample": 1.5},
            {"colsample_bytree": 0.0},
            {"valid_fraction": 1.0},
            {"early_stopping_rounds": -1},
            {"n_jobs": 0},
        ],
    )
    def test_invalid_params(self, kwargs):
        with pytest.raises(ValueError):
            LGBMParams(**kwargs)
