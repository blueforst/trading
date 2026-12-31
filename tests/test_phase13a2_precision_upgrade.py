"""阶段十三-A2：独立 AI 线三点精准手术（docs/PHASE13A2_SPEC.md）。

一、三个开关默认关闭、取值校验；截面 Z-score 信号沿用阶段十二-A 已落地的实现（常数、算式、退化分支与状态机门槛都锁定）；
二、滑动训练窗的折边界（手算的 21 折表、历史不足的折截断在拟合起点、月末钳制、隔离带与验证段不变、分区行随折走）；
三、训练池分层样本权重（因果判定、原样传进 LightGBM / CatBoost 的拟合与早停、加权验证损失、逐折登记）；
四、扩展特征分组（列名与维数、留下的列与 20 维全开逐位相同、横截面排名落在正确的位置）；
五、零回归（老配置的快照与联合层快照不多出新键；运行名、封存闸与窗口标注认得 ``p13a2_``；
    A3 / CatBoost 冒烟的黄金摘要与四场 ``p13a_*`` 的入库逐字节复现见 test_phase13a_ai_upgrade，本轮改动后照常通过）；
六、三份配置只差登记过的键、封存声明、无绝对路径 / 密钥；
七、冒烟与报告（登记块、抬头、Markdown 表格、黄金摘要）。
横向对比（规格书第 4 节的七项判定）在伪造的入库树上的手算核对见第八节。
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
import yaml

import test_phase10_ai_r15 as T10  # noqa: E402
import test_phase13a_ai_upgrade as T13  # noqa: E402
from src.config import DEV_SEALED_FROM, REPO_ROOT, UTC, load_config
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import models_tree as tr
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import universe as un
from src.joint import quad_pipeline as qd
from scripts.compare_phase13a2 import main as compare_cli  # noqa: E402

HOUR = timedelta(hours=1)
DAY = 24 * HOUR
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
F1_CONFIG = AI_DIR / "p13a_f1_pool_guard.yaml"
P13A2_RUNS = (("P13A2_S1", "p13a2_s1_roll_weight"), ("P13A2_S2", "p13a2_s2_pruned_zscore"), ("P13A2_S3", "p13a2_s3_rank_blend_zscore"))
P13A2_STEMS = tuple(stem for _, stem in P13A2_RUNS)
GROUP_SEEDS = ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))
TIERS = {"trade_pool": 1.0, "extra_pool": 0.3}  # 规格书 2.2 锁定
PRUNED = ["btc_rel", "cs_rank", "basis"]  # 规格书 2.3 锁定的三个维度组
ZSCORE = {"signal_mode": "cs_zscore", "entry_thresh": 1.0, "exit_thresh": 0.25}  # 规格书 2.4 锁定
ROLLING = 24  # 规格书 2.1 锁定
quiet, flat_config, key_differences = T10.quiet, T10.flat_config, T10.key_differences
text_digest, json_digest = T10.text_digest, T10.json_digest
CAL = ds.FoldParams(  # 阶段十三-A2 三场共用的 21 折日历（与阶段十三-A 四场相同）
    fit_start=datetime(2020, 7, 1, tzinfo=UTC), oos_start=datetime(2021, 3, 1, tzinfo=UTC), oos_end=datetime(2026, 5, 31, 23, tzinfo=UTC),
    test_months=3, n_folds=21, val_days=30, purge_hours=24,
)
# 24 个月滑动窗下逐折的拟合段起点（手算：max(2020-07-01, val_start − 24 个自然月)；val_start = test_start − 30 天）
ROLLING_STARTS = (
    "2020-07-01", "2020-07-01", "2020-07-01", "2020-07-01", "2020-07-01", "2020-07-01",  # 历史不足 24 个月：截断在拟合起点
    "2020-08-02", "2020-11-01", "2021-01-30", "2021-05-02", "2021-08-02", "2021-11-01", "2022-01-31", "2022-05-02",
    "2022-08-02", "2022-11-01", "2023-01-30", "2023-05-02", "2023-08-02", "2023-11-01", "2024-01-30",
)


def config_of(stem: str) -> dict[str, Any]:
    return load_config(AI_DIR / f"{stem}.yaml")


def params_of(stem: str) -> ai.AiParams:
    return ai.load_params(config_of(stem), run_id=stem)


def smoke_of(stem: str) -> tuple[dict[str, Any], str]:
    """一份配置的离线冒烟（合成面板，不落任何文件）与其配置快照文本（冒烟口径）。"""
    cfg = copy.deepcopy(config_of(stem))
    cfg["run"].update(output_dir="p13a2_golden_unused", reports_dir="p13a2_golden_unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    return summary, ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg)))


def tables_are_well_formed(markdown: str) -> bool:
    """每张 Markdown 表（连续以 ``|`` 开头的行）里各行的竖线数一致（单元格里的 ``|`` 会把一行拆坏）。"""
    widths: list[int] = []

    def flush() -> bool:
        nonlocal widths
        ok = len(set(widths)) == 1
        widths = []
        return ok

    for line in markdown.splitlines():
        if line.startswith("|"):
            widths.append(line.count("|"))
        elif widths and not flush():
            return False
    return not widths or flush()


# ======================================================================================
# 一、开关默认关闭与取值校验；截面 Z-score 沿用阶段十二-A 的实现
# ======================================================================================
def test_the_three_switches_default_off_and_validate_their_values():
    assert ds.FoldParams().rolling_fit_months is None and un.UniverseParams().train_tier_weights is None
    assert ds.WindowParams().extended_feature_groups is None and ds.feature_names(True) == (*ds.TABLE_FEATURES, *ds.AUX_FEATURES)
    assert ds.feature_names(True, None) == ds.feature_names(True) and ds.feature_width(True, None) == 48
    incumbent = ai.load_params(load_config(T13.A3_CONFIG), run_id="unit")
    assert not incumbent.phase13a2 and incumbent.n_extended == () and not params_of("p13a_f1_pool_guard").phase13a2
    assert not ai.is_phase13a2(incumbent) and ai.is_phase13a2(params_of("p13a_f1_pool_guard")) is False
    for bad in (0, -3, 2.5, True, "24"):
        with pytest.raises(ValueError, match="rolling_fit_months"):
            ds.FoldParams(rolling_fit_months=bad)
    assert ai._rolling_months(None) is None and ai._rolling_months(24) == 24
    for bad in ((), ["basis", "basis"], ["nope"], ["basis", "nope"]):
        with pytest.raises(ValueError, match="extended_feature_groups"):
            ds.WindowParams(extended_features=True, extended_feature_groups=bad)
    with pytest.raises(ValueError, match="只在 extended_features 开启时"):
        ds.WindowParams(extended_feature_groups=["basis"])
    with pytest.raises(ValueError, match="必须是维度组名的列表"):
        ai._feature_groups("btc_rel")
    assert ai._feature_groups(None) is None and ai._feature_groups(["basis", "btc_rel"]) == ("btc_rel", "basis")  # 固定先后，与书写顺序无关
    for bad in ({"trade_pool": 1.0}, {"trade_pool": 1.0, "extra_pool": 0.3, "x": 1.0}, [1.0, 0.3], "1/0.3"):
        with pytest.raises(ValueError, match="train_tier_weights"):
            ai._tier_weights(bad)
    assert ai._tier_weights(None) is None and dataclasses.asdict(ai._tier_weights(TIERS)) == TIERS
    for bad in ((0.0, 0.3), (1.0, -0.3), (1.0, float("nan")), (float("inf"), 0.3)):
        with pytest.raises(ValueError, match="正的有限数"):
            un.TierWeights(*bad)
    with pytest.raises(ValueError, match="train_top_n > top_n"):
        un.UniverseParams(train_tier_weights=un.TierWeights(**TIERS))  # 没有解耦：没有「扩展池」可言
    with pytest.raises(ValueError, match="train_top_n > top_n"):
        un.UniverseParams(train_top_n=20, train_min_adv_usd=2.0e7, train_tier_weights=un.TierWeights(**TIERS))  # 训练池不比交易池宽
    wide = un.UniverseParams(train_top_n=50, train_min_adv_usd=2.0e7, train_tier_weights=un.TierWeights(**TIERS))
    assert wide.train_tier_weights == un.TierWeights(**TIERS) and wide.top_n == 20 and wide.train_top_n == 50
    ridge = copy.deepcopy(config_of("p13a2_s1_roll_weight"))
    ridge["model"] = {"kind": tr.RIDGE, "params": {"alpha": 100.0}}
    with pytest.raises(ValueError, match="只支持"):  # 分层权重只定义在树模型上
        ai.load_params(ridge)
    assert ai.WEIGHTED_MODELS == (tr.LGBM, tr.CATBOOST, tr.BLEND)


def test_cs_zscore_is_the_landed_phase_12a_implementation_with_the_locked_thresholds():
    assert bt.SIGNAL_MODES == (bt.RAW, bt.CS_DEMEAN, bt.CS_ZSCORE) and bt.TradingRules().signal_mode == bt.RAW
    assert (bt.CS_ZSCORE_MIN_MEMBERS, bt.CS_ZSCORE_STD_FLOOR) == (4, 1e-8)  # 阶段十二-A 已落地并锁定的常数：本轮不改代码，只换配置
    values = np.array([0.010, 0.021, -0.008, 0.002, 0.015])
    z = bt.zscore_scores(dict(enumerate(values.tolist())))
    mean, std = values.mean(), values.std(ddof=1)
    assert z == pytest.approx({k: (value - mean) / std for k, value in enumerate(values)}, rel=1e-12)  # 单时间戳截面、样本标准差 ddof=1
    assert bt.zscore_scores({0: 0.0, 1: 2.0, 2: 1.0}) is None  # |S_t| < 4：退化
    assert bt.zscore_scores({0: 0.01, 1: 0.01, 2: 0.01, 3: 0.01}) is None  # 标准差为 0：退化
    assert bt.zscore_scores({0: 0.0, 1: 1e-9, 2: -1e-9, 3: 0.0}) is None  # 样本标准差 8.2e-10 ≤ 1e-8：退化
    assert bt.zscore_scores({0: 0.0, 1: 2e-8, 2: -2e-8, 3: 0.0}) is not None  # 1.6e-8，刚过下限
    rules = bt.TradingRules(**{**T10.ALL_ON, "signal_mode": bt.CS_ZSCORE, "entry_thresh": ZSCORE["entry_thresh"], "exit_thresh": ZSCORE["exit_thresh"]})
    assert rules.phase10 and not rules.phase13 and not rules.phase11  # cs_zscore 只是阶段十映射的一个取值：不冒充阶段十一 / 十三的开关
    assert bt.decide_target(0.0, 1.01, 0.1, rules) == (0.1, bt.OPEN) and bt.decide_target(0.0, -1.01, 0.1, rules) == (-0.1, bt.OPEN)
    assert bt.decide_target(0.0, 0.99, 0.1, rules) == (0.0, bt.STAY) and bt.decide_target(0.0, -0.99, 0.1, rules) == (0.0, bt.STAY)
    assert bt.decide_target(0.1, 0.24, 0.1, rules) == (0.0, bt.EXIT) and bt.decide_target(-0.1, -0.24, 0.1, rules) == (0.0, bt.EXIT)
    assert bt.decide_target(0.1, 0.26, 0.1, rules) == (0.1, bt.HOLD) and bt.decide_target(0.1, -1.01, 0.1, rules) == (-0.1, bt.REVERSE)


# ======================================================================================
# 二、滑动训练窗的折边界
# ======================================================================================
def test_the_rolling_window_matches_the_hand_computed_fold_table_and_never_crosses_the_fit_floor():
    rolling, expanding = ds.build_folds(dataclasses.replace(CAL, rolling_fit_months=ROLLING)), ds.build_folds(CAL)
    assert [fold.fit_start.date().isoformat() for fold in rolling] == list(ROLLING_STARTS) and len(rolling) == 21
    assert [fold.fit_start for fold in expanding] == [CAL.fit_start] * 21  # 开关关闭：固定起点的扩张窗，逐位不变
    for new, old in zip(rolling, expanding, strict=True):
        assert new.fit_start == max(CAL.fit_start, ds._minus_months(new.val_start, ROLLING))  # 规格书 2.1：max(fit_start, val_start − M 个月)
        assert new.fit_start <= new.fit_end and CAL.fit_start <= new.fit_start >= old.fit_start  # 绝不越界，也绝不早于扩张窗的起点
        assert new.fit_start > old.fit_start or new.index < 6  # 第 6 折起才真的滑起来
        # 拟合段右端（val_start − purge）与验证段 [test_start − 30d, test_start − 24h] 不变；测试段不变
        assert (new.fit_end, new.val_start, new.val_end, new.test_start, new.test_end) == (old.fit_end, old.val_start, old.val_end, old.test_start, old.test_end)
        assert new.fit_end == new.val_start - timedelta(hours=CAL.purge_hours) and new.val_end == new.test_start - timedelta(hours=CAL.purge_hours)
    short = ds.build_folds(dataclasses.replace(CAL, rolling_fit_months=200))  # 200 个月比全部历史都长：每一折都截断在拟合起点
    assert [fold.fit_start for fold in short] == [CAL.fit_start] * 21
    half = ds.build_folds(dataclasses.replace(CAL, rolling_fit_months=6))  # 6 个月窗：最早一折的起点是 2020-07-30，没有一折需要截断
    assert all(fold.fit_start == ds._minus_months(fold.val_start, 6) > CAL.fit_start for fold in half)
    assert [fold.fit_start.date().isoformat() for fold in half[:3]] == ["2020-07-30", "2020-11-02", "2021-02-02"]


def test_month_end_dates_clamp_to_the_last_day_of_the_target_month():
    assert ds._minus_months(datetime(2021, 3, 31, tzinfo=UTC), 1) == datetime(2021, 2, 28, tzinfo=UTC)
    assert ds._minus_months(datetime(2024, 3, 31, tzinfo=UTC), 1) == datetime(2024, 2, 29, tzinfo=UTC)  # 闰年
    assert ds._minus_months(datetime(2021, 5, 31, 12, tzinfo=UTC), 3) == datetime(2021, 2, 28, 12, tzinfo=UTC)
    assert ds._minus_months(datetime(2023, 1, 30, tzinfo=UTC), 24) == datetime(2021, 1, 30, tzinfo=UTC)  # 日与时刻不变
    assert ds._minus_months(datetime(2023, 2, 28, tzinfo=UTC), 12) == datetime(2022, 2, 28, tzinfo=UTC)


def _hour_table(hours: list[datetime], start: datetime) -> ds.SampleTable:
    n = len(hours)
    return ds.SampleTable(
        symbols=("X/USDT:USDT",), start=start, month_starts=(start,), symbol_idx=np.zeros(n, dtype=np.int32),
        hour_idx=np.array([(stamp - start) // HOUR for stamp in hours], dtype=np.int64), month_idx=np.zeros(n, dtype=np.int32),
        n_valid=np.full(n, 168), eligible=np.ones(n, dtype=bool), y=np.full(n, 0.01), sigma_day=np.full(n, 0.02),
        seq=np.zeros((n, 6, 168), dtype=np.float32), tab=np.zeros((n, 28)),
    )


def test_the_split_codes_follow_the_rolling_window_so_old_regimes_drop_out_of_the_fit_segment():
    start = datetime(2020, 7, 1, tzinfo=UTC)
    cal = ds.FoldParams(fit_start=start, oos_start=datetime(2021, 3, 1, tzinfo=UTC), oos_end=datetime(2021, 8, 31, 23, tzinfo=UTC),
                        test_months=3, n_folds=2, val_days=30, purge_hours=24, rolling_fit_months=6)
    stamps = [datetime(2020, 7, 15, tzinfo=UTC), datetime(2020, 8, 1, tzinfo=UTC), datetime(2020, 12, 1, tzinfo=UTC), datetime(2021, 2, 1, tzinfo=UTC),
              datetime(2021, 3, 5, tzinfo=UTC), datetime(2021, 5, 15, tzinfo=UTC), datetime(2021, 7, 1, tzinfo=UTC)]
    table = _hour_table(stamps, start)
    rolling, expanding = ds.split_codes(table, ds.build_folds(cal)), ds.split_codes(table, ds.build_folds(dataclasses.replace(cal, rolling_fit_months=None)))
    assert [fold.fit_start.date().isoformat() for fold in ds.build_folds(cal)] == ["2020-07-30", "2020-11-02"]  # max(起点, val_start − 6 个月)
    # 折 0：拟合 [2020-07-30, 2021-01-29]、验证 [2021-01-30, 02-28]、测试 [03-01, 05-31]；折 1：拟合 [2020-11-02, 2021-05-01]、验证 [05-02, 05-31]、测试 [06-01, 08-31]
    none, fit, val, test = ds.SPLIT_NONE, ds.SPLIT_FIT, ds.SPLIT_VAL, ds.SPLIT_TEST
    assert rolling.T.tolist() == [[none, fit, fit, val, test, test, none], [none, none, fit, fit, fit, val, test]]
    assert expanding.T.tolist() == [[fit, fit, fit, val, test, test, none], [fit, fit, fit, fit, fit, val, test]]
    got_fit, got_val, got_test = ds.split_indices(table, rolling, 1)
    assert [stamps[k].date().isoformat() for k in got_fit] == ["2020-12-01", "2021-02-01", "2021-03-05"]  # 07-15 / 08-01 已滑出折 1 的拟合段
    assert [stamps[k].date().isoformat() for k in got_val] == ["2021-05-15"] and [stamps[k].date().isoformat() for k in got_test] == ["2021-07-01"]
    assert [stamps[k].date().isoformat() for k in ds.split_indices(table, expanding, 1)[0]] == ["2020-07-15", "2020-08-01", "2020-12-01", "2021-02-01", "2021-03-05"]


# ======================================================================================
# 三、训练池分层样本权重
# ======================================================================================
@pytest.fixture(scope="module")
def decoupled() -> Any:
    """冒烟台历上的解耦世界（交易池 Top 4、训练池 Top 10）：与 test_phase13a_ai_upgrade 的同一个构造。"""
    return T13.decoupled_world()


def test_tier_weights_follow_the_causal_trade_pool_flag(decoupled) -> None:
    table = decoupled.table
    assert ai.tier_weights(table, None) is None  # 开关关闭：不加权，走原路径
    weights = ai.tier_weights(table, un.TierWeights(**TIERS))
    assert weights.shape == (table.n,) and weights.dtype == np.float64 and set(np.unique(weights)) == {0.3, 1.0}
    assert np.array_equal(weights, np.where(table.in_trade_pool, 1.0, 0.3))
    for m, stamp in enumerate(table.month_starts):  # 因果：每一行只看自己所在月份、用月初之前的历史构建的交易池成员
        rows = np.flatnonzero(table.month_idx == m)
        flagged = {table.symbols[j] for j in table.symbol_idx[rows[weights[rows] == 1.0]]}
        assert flagged == set(decoupled.universe.pools[stamp]) and flagged < set(decoupled.train.pools[stamp])
    with pytest.raises(ValueError, match="解耦"):
        ai.tier_weights(SimpleNamespace(in_trade_pool=None), un.TierWeights(**TIERS))


class _Recorder:
    """顶替 LGBMRegressor / CatBoostRegressor：只记下 ``fit`` 收到的全部关键字参数。"""

    calls: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> _Recorder:
        _Recorder.calls.append({"n_fit": int(X.shape[0]), **kwargs})
        self.best_iteration_, self.n_estimators_, self.tree_count_ = 3, 10, 4
        return self

    def predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        return np.zeros(X.shape[0])

    def get_best_iteration(self) -> int:
        return 2


def same_eval(left: Any, right: Any) -> bool:
    """``eval_set`` 的结构化相等（LightGBM 是 ``[(X, y)]``，CatBoost 是 ``(X, y)`` 或带权重的 ``Pool``）。
    阶段十七-ENG 起 LightGBM 改用等价的 ``eval_X`` / ``eval_y``（弃用 ``eval_set`` 告警的来源），这里统一还原成 ``[(X, y)]``。"""
    if hasattr(left, "get_weight"):
        return same(left.get_features(), right[0]) and same(left.get_label(), right[1])
    return len(left) == len(right) and all(same(np.asarray(a[0]), np.asarray(b[0])) and same(np.asarray(a[1]), np.asarray(b[1])) for a, b in zip(left, right, strict=True))


def eval_pair(call: dict[str, Any]) -> list[tuple[Any, Any]]:
    """从 ``fit`` 收到的关键字里取验证集：LightGBM 的 ``eval_X`` / ``eval_y`` 还原成 ``[(X, y)]``，CatBoost 的 ``eval_set`` 原样。"""
    if "eval_X" in call or "eval_y" in call:
        return [(call["eval_X"], call["eval_y"])]
    return call["eval_set"] if isinstance(call["eval_set"], list) else [call["eval_set"]]


def test_the_tier_weights_reach_the_fit_and_the_early_stopping_validation_of_each_tree_model(monkeypatch) -> None:
    import catboost
    import lightgbm

    monkeypatch.setattr(lightgbm, "LGBMRegressor", _Recorder)
    monkeypatch.setattr(catboost, "CatBoostRegressor", _Recorder)
    rng = np.random.default_rng(1313)
    tab, target = rng.normal(size=(300, 7)), rng.normal(scale=0.01, size=300)
    fit, val, test = np.arange(0, 200), np.arange(200, 260), np.arange(260, 300)
    clipped = np.clip(target[val], -0.25, 0.25)
    tiers = np.where(np.arange(300) % 4 == 0, TIERS["trade_pool"], TIERS["extra_pool"])

    def call(fitter: Any, spec: Any, **weights: np.ndarray | None) -> tuple[dict[str, Any], ds.FoldFit]:
        _Recorder.calls.clear()
        result = fitter(tab, target, fit, val, test, spec, 42, label_clip=0.25, **weights)
        return _Recorder.calls[0], result

    for fitter, spec in ((tr.fit_predict_lgbm, tr.LgbmParams()), (tr.fit_predict_catboost, tr.CatBoostParams())):
        light = fitter is tr.fit_predict_lgbm
        plain, result = call(fitter, spec)  # 不给权重：阶段九的原调用——fit 收不到任何权重参数
        assert not {"sample_weight", "eval_sample_weight"} & set(plain) and "val_loss_weighted" not in result.info and plain["n_fit"] == 200
        assert same_eval(eval_pair(plain), [(tab[val], clipped)]) and (not light or "eval_set" not in plain)
        if light:  # 阶段十七-ENG：LightGBM 走 eval_X / eval_y（不再触发 eval_set 的弃用告警），CatBoost 仍是 eval_set
            assert "eval_X" in plain and "eval_y" in plain and "eval_set" not in plain
        weighted, result = call(fitter, spec, sample_weight=tiers[fit], eval_weight=tiers[val])
        assert np.array_equal(weighted["sample_weight"], tiers[fit]) and "val_loss_weighted" in result.info
        if light:
            assert same_eval(eval_pair(weighted), eval_pair(plain)) and len(weighted["eval_sample_weight"]) == 1 and plain["eval_metric"] == "huber"
            assert np.array_equal(weighted["eval_sample_weight"][0], tiers[val]) and weighted["eval_metric"] == "huber"
            assert [type(item) for item in weighted["callbacks"]] == [type(item) for item in plain["callbacks"]]  # 早停的轮数与口径不变
        else:
            assert isinstance(weighted["eval_set"], catboost.Pool)  # CatBoost 的验证集权重只能放进 Pool：早停盯的是加权验证损失
            got = np.asarray(weighted["eval_set"].get_weight(), dtype=np.float64)  # Pool 以 float32 存权重（0.3 回读成 0.3000000119…）
            assert got[0] == 1.0 and got[1] == float(np.float32(TIERS["extra_pool"])) and got.shape == (60,)
            assert np.allclose(got, tiers[val], rtol=1e-6, atol=0.0) and weighted["eval_set"].get_features().dtype == np.float32
            # CatBoost 的 Pool 把浮点特征存成 float32（库的固有行为，与阶段九 B3 / 阶段十三-A 双树集成的 CatBoost 子模型相同）
            assert np.allclose(weighted["eval_set"].get_features(), tab[val], rtol=1e-6, atol=1e-6) and weighted["eval_set"].get_features().shape == (60, 7)
            assert weighted["eval_set"].get_features().shape == (60, 7) and np.allclose(weighted["eval_set"].get_label(), clipped, rtol=1e-6, atol=1e-9)
        only_fit, _ = call(fitter, spec, sample_weight=tiers[fit])  # 只给拟合权重：验证段不加权
        assert np.array_equal(only_fit["sample_weight"], tiers[fit]) and "eval_sample_weight" not in only_fit
        if light:
            assert "eval_X" in only_fit and "eval_y" in only_fit and "eval_set" not in only_fit
        else:
            assert not hasattr(only_fit["eval_set"], "get_weight")


def test_weighted_fitting_changes_the_fit_is_reproducible_and_reports_the_weighted_validation_loss() -> None:
    rng = np.random.default_rng(1313)
    tab, target = rng.normal(size=(900, 6)), rng.normal(scale=0.01, size=900)
    fit, val, test = np.arange(0, 600), np.arange(600, 750), np.arange(750, 900)
    tiers = np.where(rng.random(900) < 0.4, TIERS["trade_pool"], TIERS["extra_pool"])  # 单测用的随机两层权重
    params = tr.LgbmParams(num_leaves=7, min_child_samples=20, n_estimators=60, early_stopping_rounds=10)

    def run(weights: tuple[np.ndarray | None, np.ndarray | None], seed: int = 42) -> ds.FoldFit:
        return tr.fit_predict_lgbm(tab, target, fit, val, test, params, seed, label_clip=1.0, return_model=True, sample_weight=weights[0], eval_weight=weights[1])

    plain, ones, tiered = run((None, None)), run((np.ones(600), np.ones(150))), run((tiers[fit], tiers[val]))
    assert np.allclose(ones.pred_test, plain.pred_test, rtol=0.0, atol=1e-12) and "val_loss_weighted" not in plain.info  # 全 1 的权重 = 不加权
    assert not np.allclose(tiered.pred_test, plain.pred_test, rtol=0.0, atol=1e-6)  # 0.3 的那一层确实被降权：预测变了
    assert np.array_equal(run((tiers[fit], tiers[val])).pred_test, tiered.pred_test)  # 同一种子、同一份权重：逐位可复现
    validation = tiered.model.predict(tab[val], num_iteration=tiered.info["best_epoch"]).astype(np.float64)
    error = np.abs(validation - np.clip(target[val], -1.0, 1.0))
    loss = np.where(error <= 0.05, 0.5 * error * error, 0.05 * (error - 0.025))
    assert tiered.info["val_loss"] == pytest.approx(float(loss.mean()), rel=1e-12)  # val_loss 仍是不加权的（跨场可比）
    assert tiered.info["val_loss_weighted"] == pytest.approx(float(np.average(loss, weights=tiers[val])), rel=1e-12)  # 早停实际盯的那个
    assert tiered.info["val_loss_weighted"] != pytest.approx(tiered.info["val_loss"], rel=1e-6)
    assert tr.huber_loss(validation, target[val], 0.05, weight=np.ones(150)) == tr.huber_loss(validation, target[val], 0.05)


def test_fit_fold_passes_the_tier_weights_and_registers_the_tier_counts(decoupled, monkeypatch) -> None:
    table = decoupled.table
    seen: dict[str, Any] = {}

    def fake(tab: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray, spec: Any, seed: int, **kwargs: Any) -> ds.FoldFit:
        seen.update(fit=fit, val=val, test=test, **kwargs)
        return ds.FoldFit(pred_test=np.zeros(test.size), info={"best_epoch": 5, "n_epochs": 9, "val_loss": 0.01, "val_loss_weighted": 0.02})

    monkeypatch.setattr(tr, "fit_predict_lgbm", fake)
    params = SimpleNamespace(
        window=decoupled.window, model_kind=tr.LGBM, model_params=tr.LgbmParams(), universe=SimpleNamespace(train_tier_weights=un.TierWeights(**TIERS)),
    )
    _, _, row, model = ai.fit_fold(decoupled, params, 0, 42)
    expected = np.where(table.in_trade_pool, 1.0, 0.3)
    assert np.array_equal(seen["sample_weight"], expected[seen["fit"]]) and np.array_equal(seen["eval_weight"], expected[seen["val"]])
    assert model is None and "return_model" in seen and not seen["return_model"]
    trade = table.in_trade_pool
    assert row["tier_counts"] == {
        "fit_trade": int(trade[seen["fit"]].sum()), "fit_extra": int(seen["fit"].size - trade[seen["fit"]].sum()),
        "val_trade": int(trade[seen["val"]].sum()), "val_extra": int(seen["val"].size - trade[seen["val"]].sum()),
    } and row["tier_counts"]["fit_extra"] > 0 and row["tier_counts"]["fit_trade"] > 0
    assert row["weight_sum_fit"] == pytest.approx(float(seen["sample_weight"].sum())) and row["val_loss_weighted"] == 0.02
    plain = SimpleNamespace(**{**vars(params), "universe": SimpleNamespace(train_tier_weights=None)})
    _, _, row, _ = ai.fit_fold(decoupled, plain, 0, 42)
    assert seen["sample_weight"] is None and seen["eval_weight"] is None  # 开关关闭：模型一个权重都收不到
    assert not {"tier_counts", "weight_sum_fit", "weight_sum_val", "val_loss_weighted"} & set(row)  # 逐折诊断不多出任何键（已入库汇总的结构不变）
    with pytest.raises(ValueError, match="只定义在"):
        ai.fit_fold(decoupled, SimpleNamespace(**{**vars(params), "model_kind": ai.TCN}), 0, 42)


# ======================================================================================
# 四、扩展特征分组
# ======================================================================================
SUBSETS: tuple[tuple[str, ...] | None, ...] = (None, tuple(PRUNED), ("basis",), ("cs_rank", "micro_5m"), ("micro_5m",), ("btc_rel",))


def same(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and bool((((left == right) | (np.isnan(left) & np.isnan(right)))).all())


@pytest.fixture(scope="module")
def feature_tables() -> dict[tuple[str, ...] | None, ds.SampleTable]:
    """冒烟台历上的解耦世界，扩展特征按不同维度组各铺一张样本表（扩展面板由行情确定性合成；全部计算都不看决策时点及之后）。"""
    panel = make_synthetic_panel(**ai.SMOKE_PANEL)
    dense = un.build_dense(panel, T13.CAL0, T13.CAL0 + timedelta(hours=T13.N_HOURS - 1))
    universe = un.monthly_pools(dense, T13.FIT_START, T13.OOS_END, T13.TRADE)
    train = un.monthly_pools(dense, T13.FIT_START, T13.OOS_END, T13.WIDE)
    return {
        groups: ds.build_samples(
            dense, train.pools, T13.FIT_START, T13.OOS_END, ds.WindowParams(extended_features=True, extended_feature_groups=groups),
            trade_pools=universe.pools, aux=ds.synthetic_aux(dense), btc_symbol="BTC/USDT:USDT",
        )
        for groups in SUBSETS
    }


@pytest.mark.slow
def test_feature_groups_pick_canonical_columns_that_are_bit_identical_to_the_full_twenty(feature_tables) -> None:
    full, pruned = feature_tables[None], feature_tables[tuple(PRUNED)]
    assert full.tab.shape[1] == 48 and pruned.tab.shape[1] == 42 and full.n == pruned.n
    assert ds.extended_names(None) == ds.AUX_FEATURES and ds.extended_names(tuple(PRUNED)) == (*ds.BTC_REL_FEATURES, *ds.CS_RANK_FEATURES, *ds.BASIS_FEATURES)
    assert ds.extended_names(("basis", "btc_rel")) == (*ds.BTC_REL_FEATURES, *ds.BASIS_FEATURES)  # 固定先后，与书写顺序无关
    assert not set(ds.extended_names(tuple(PRUNED))) & set(ds.MICRO_FEATURES) and len(ds.extended_names(tuple(PRUNED))) == 14
    for groups in SUBSETS:
        names, part = ds.extended_names(groups), feature_tables[groups]
        assert ds.feature_names(True, groups) == (*ds.TABLE_FEATURES, *names) and part.tab.shape == (full.n, 28 + len(names))
        columns = [28 + ds.AUX_FEATURES.index(name) for name in names]
        assert same(part.tab[:, :28], full.tab[:, :28]) and same(part.tab[:, 28:], full.tab[:, columns])  # 留下的列一个比特都不变
        assert np.isfinite(part.tab[:, 28:]).any()  # 不是一列空壳
    for groups in SUBSETS:
        names = ds.extended_names(groups)
        ranks = [28 + k for k, name in enumerate(names) if name in ds.CS_RANK_FEATURES]
        assert bool(ranks) == (("cs_rank" in groups) if groups is not None else True)  # 横截面排名只在选了 cs_rank 组（或缺省全选）时才有
        if ranks:  # 排名在截面上确实有先后（不是常量列）；入窗不合格的行没有排名（NaN）
            column, finite = feature_tables[groups].tab[:, ranks], np.isfinite(feature_tables[groups].tab[:, ranks]).all(axis=1)
            assert finite.any() and not finite.all() and (np.ptp(column[finite], axis=0) > 0.0).all() and np.isnan(column[~finite]).all()


@pytest.mark.slow
def test_tampering_the_cutoff_and_everything_after_leaves_the_pruned_features_unchanged() -> None:
    """防泄露闸门（AGENTS.md 第 3 节铁律 4）：随机篡改截止时刻及之后的全部价格、成交额与资金费率，截止时刻之前的决策时点上
    42 维特征逐元素完全一致；标签只对整个 24h 窗口都落在截止时刻之前的行要求不变。"""
    world = T10.build_world(make_synthetic_panel(**ai.SMOKE_PANEL))
    window = ds.WindowParams(extended_features=True, extended_feature_groups=tuple(PRUNED))

    def table_of(part: Any) -> ds.SampleTable:
        return ds.build_samples(part.dense, part.universe.pools, T13.FIT_START, T13.OOS_END, window, aux=ds.synthetic_aux(part.dense), btc_symbol="BTC/USDT:USDT")

    whole = table_of(world)
    cutoff = T10.CUTOFFS[1]
    other = T10.build_world(T10.tamper(world.panel, cutoff))
    later = table_of(other)
    assert whole.tab.shape[1] == 42 and later.n == whole.n and tuple(other.dense.symbols) == tuple(world.dense.symbols)
    stamps = np.array([whole.start + int(hour) * HOUR for hour in whole.hour_idx])
    keep = stamps < cutoff
    assert keep.any() and not keep.all()
    for name in ("tab", "seq", "sigma_day", "eligible"):  # 截止时刻之前的决策时点：特征、序列、波动与资格逐位不变
        left, right = getattr(whole, name)[keep], getattr(later, name)[keep]
        assert (np.array_equal(left, right) if left.dtype == bool else T10.nan_equal(left, right)), name
    assert not same(whole.tab[~keep], later.tab[~keep])  # 截止时刻之后的决策时点确实变了（篡改生效）
    labelled = stamps + 24 * HOUR < cutoff
    assert labelled.any() and T10.nan_equal(whole.y[labelled], later.y[labelled]) and not T10.nan_equal(whole.y[keep], later.y[keep])


# ======================================================================================
# 五、零回归
# ======================================================================================
OLDER_CONFIGS = ("p11_ai_a3_rb2_ens_fund", "p10_ai_r_b3_catboost", "p13a_base", "p13a_f1_pool_guard", "p13a_f2_rich_features", "p13a_f3_rank_blend")
NEW_KEYS = (("folds", "rolling_fit_months"), ("universe", "train_tier_weights"), ("window", "extended_feature_groups"))


def assert_free_of_new_keys(resolved: dict[str, Any]) -> None:
    for section, key in NEW_KEYS:
        assert key not in resolved[section], (section, key)


@pytest.mark.parametrize("name", OLDER_CONFIGS)
def test_older_configs_keep_their_snapshots_free_of_the_new_keys(name: str) -> None:
    cfg = load_config(AI_DIR / f"{name}.yaml")
    params = ai.load_params(cfg, run_id=name)
    document = yaml.safe_load(ai.snapshot(cfg, params))
    assert_free_of_new_keys(document["resolved"])
    assert "十三-A2" not in document["note"] and not params.phase13a2 and not ai.is_phase13a2(params)
    bare = dataclasses.asdict(params.folds)
    assert "rolling_fit_months" in bare and bare.pop("rolling_fit_months") is None  # 解析后的参数带默认值 None，快照里不写
    assert bare.pop("time_decay_half_life_days", None) is None  # 阶段三十 Track 2 的 folds 键同理（缺省 None，快照里不写）
    assert ai.fold_section(cfg, params.folds) == bare


def test_the_joint_layer_snapshot_of_the_locked_champion_carries_none_of_the_new_keys() -> None:
    path = REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml"
    params = qd.load_quad_params(load_config(path))
    document = yaml.safe_load(qd.snapshot(load_config(path), params))
    assert_free_of_new_keys(document["resolved"]["ai"])  # 联合层的快照与阶段十二-B 落盘时逐字节相同（阶段十二-B 的入库复现测试另行锁定）


def test_run_names_with_letter_and_digit_suffixes_are_recognised_by_the_stage_seal_and_the_window_note() -> None:
    for name, phase in (("p12a_ai_n2_fund", "12"), ("p13a_base", "13"), ("p13a2_s1_roll_weight", "13"), ("p14_blind", "14"), ("p9_ai_b1_ridge", "9")):
        assert ai.PHASE_RUN_ID.match(name).group(1) == phase, name
    assert ai.PHASE_RUN_ID.match("unit") is None and ai.PHASE_RUN_ID.match("p13a2x") is None
    base = params_of("p13a_base")
    for name, thirteen, a2 in (("p13a_base", True, False), ("p13a2_unit", True, True), ("p13a2x_unit", False, False), ("p12a_ai_n2_fund", False, False),
                               ("p11_ai_a3_rb2_ens_fund", False, False), ("p14_unit", False, False)):
        renamed = dataclasses.replace(base, run_name=name)
        assert ai.is_phase13(renamed) is thirteen and ai.is_phase13a2(renamed) is a2, name
    switched = dataclasses.replace(params_of("p13a_f1_pool_guard"), folds=dataclasses.replace(CAL, rolling_fit_months=ROLLING))
    assert switched.phase13a2 and ai.is_phase13a2(switched) and ai.is_phase13(switched)
    for part in ("folds", "universe", "window"):
        on = {"folds": dataclasses.replace(base, folds=dataclasses.replace(CAL, rolling_fit_months=6)),
              "universe": dataclasses.replace(base, universe=un.UniverseParams(train_top_n=50, train_min_adv_usd=2.0e7, train_tier_weights=un.TierWeights(**TIERS))),
              "window": dataclasses.replace(base, window=ds.WindowParams(extended_features=True, extended_feature_groups=("basis",)))}[part]
        assert on.phase13a2 and on.phase13 and not base.phase13a2, part
    window = {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00"}
    for run_id in ("p13a2_s1_roll_weight", "p13a_base", "p12a_quad_q1", "p11_ai_a3_rb2_ens_fund", "phase9_sample_inventory"):  # 窗口碰到对照窗：抬头都注明
        assert rp.research_window_note({"smoke": False, "run_id": run_id, "window": window}) == rp.RESEARCH_WINDOW_NOTE, run_id
    assert rp.research_window_note({"smoke": True, "run_id": "p13a2_s1_roll_weight", "window": window}) is None  # 冒烟不标
    early = {"oos_start": "2021-02-01T00:00:00+00:00", "oos_end": "2022-10-31T23:00:00+00:00"}
    assert rp.research_window_note({"smoke": False, "run_id": "p13a2_s1_roll_weight", "window": early}) is None  # 完全落在对照窗之前
    assert rp.research_window_note({"smoke": False, "run_id": "p7_unit", "window": window}) is None  # 阶段八之前不标


def test_phase_13a2_runs_must_declare_the_dev_seal(tmp_path: Path) -> None:
    cfg = T13._cfg(tmp_path / "nope")
    cfg["run"]["name"] = "p13a2_unit"
    cfg["data"].pop("sealed_from")
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())
    cfg["data"]["sealed_from"] = "2026-07-01 00:00:00"  # 声明了但不是制度锁定的那一个：同样拒绝
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())


def test_reuse_preds_treats_the_new_switches_as_part_of_the_config_identity() -> None:
    s1, f1 = params_of("p13a2_s1_roll_weight"), params_of("p13a_f1_pool_guard")
    flat = T10.flat_config(ai._reuse_signature(s1))
    assert flat["folds.rolling_fit_months"] == ROLLING and flat["universe.train_tier_weights.trade_pool"] == TIERS["trade_pool"]
    mine, theirs = ai._flatten(ai._reuse_signature(s1)), ai._flatten(ai._reuse_signature(f1))
    differing = {key for key in mine.keys() | theirs.keys() if key not in mine or key not in theirs or mine[key] != theirs[key]}
    assert differing == {  # 滑动窗 / 分层加权不同的两场不能互相复用预测（老配置那一侧的 train_tier_weights 是值为 None 的叶子）
        "folds.rolling_fit_months", "universe.train_tier_weights", "universe.train_tier_weights.trade_pool", "universe.train_tier_weights.extra_pool",
    }
    assert ai._reuse_signature(f1) == ai._reuse_signature(ai.load_params(load_config(F1_CONFIG), run_id="f1"))


# ======================================================================================
# 六、三份配置
# ======================================================================================
REGISTERED: dict[str, tuple[str, set[str], tuple[str, ...]]] = {  # (父配置, 登记的差异键, 允许整个前缀不同的段)
    "p13a2_s1_roll_weight": ("p13a_f1_pool_guard", {"run.name", "folds.rolling_fit_months", "universe.train_tier_weights.trade_pool", "universe.train_tier_weights.extra_pool"}, ()),
    "p13a2_s2_pruned_zscore": (
        "p13a2_s1_roll_weight",
        {"run.name", "diagnostics.feature_importance", "trading.entry_thresh", "trading.exit_thresh", "trading.signal_mode", "window.cs_rank_pool",
         "window.extended_feature_groups", "window.extended_features"},
        (),
    ),
    "p13a2_s3_rank_blend_zscore": ("p13a2_s2_pruned_zscore", {"run.name", "window.label_mode"}, ("model.",)),
}


@pytest.mark.parametrize("stem", P13A2_STEMS)
def test_each_config_differs_from_its_parent_only_in_the_registered_keys(stem: str) -> None:
    parent, keys, prefixes = REGISTERED[stem]
    old, new = flat_config(load_config(AI_DIR / f"{parent}.yaml")), flat_config(config_of(stem))
    diff = key_differences(old, new)
    allowed = keys | {key for frame in (old, new) for key in frame if key.startswith(prefixes)}
    assert diff == allowed, sorted(diff ^ allowed)
    child = config_of(stem)
    assert new["run.name"] == stem and child["run"]["seeds"] == [seed for group in GROUP_SEEDS for seed in group]
    assert child["run"]["ensemble_groups"] == [list(group) for group in GROUP_SEEDS]
    # 21 折开发验证窗（AGENTS.md 第 6.1 节）：与阶段十三-A 四场同一份面板、同一切分、同一个封存声明
    assert new["data.end"] == new["folds.oos_end"] == "2026-05-31 23:00:00" and new["data.sealed_from"] == "2026-06-01 00:00:00"
    assert new["data.start"] == "2020-01-01" and new["folds.fit_start"] == "2020-07-01" and new["folds.oos_start"] == "2021-03-01"
    assert new["folds.n_folds"] == 21 and new["folds.test_months"] == 3 and new["folds.val_days"] == 30 and new["folds.purge_hours"] == 24
    assert new["folds.rolling_fit_months"] == ROLLING and child["universe"]["train_tier_weights"] == TIERS
    assert new["data.panel_dir"] == "outputs/p13a_dev_panels/panel" and new["data.aux_panel_dir"] == "outputs/p13a_dev_panels/aux_panel"
    assert child["trading"]["crash_guard"] == {"enabled": True, **T13.GUARD}
    assert new["universe.top_n"] == 20 and new["universe.min_adv_usd"] == 50_000_000 and new["universe.train_top_n"] == 50 and new["universe.train_min_adv_usd"] == 20_000_000
    assert {key: value for key, value in new.items() if key.startswith("trading.") and key not in ("trading.entry_thresh", "trading.exit_thresh", "trading.signal_mode")} == {
        key: value for key, value in flat_config(load_config(F1_CONFIG)).items() if key.startswith("trading.") and key not in ("trading.entry_thresh", "trading.exit_thresh", "trading.signal_mode")
    }  # 其余交易映射（防抖死区、资金费过滤、净敞口上限、组合波动目标……）与 P13_F1 逐键相同


@pytest.mark.parametrize("stem", P13A2_STEMS)
def test_the_configs_have_no_macro_section_no_absolute_path_and_no_secret(stem: str) -> None:
    cfg, flat = config_of(stem), flat_config(config_of(stem))
    assert "macro" not in cfg and not any("macro" in key.lower() for key in flat)
    for key, value in flat.items():
        assert not any(word in key.lower() for word in ("secret", "password", "api_key", "token")), key
        if isinstance(value, str):
            assert not re.match(r"^[A-Za-z]:[\\/]|^/|^file:", value), (stem, key, value)
            assert "secret" not in value.lower() and "password" not in value.lower(), (stem, key, value)


def test_the_three_configs_carry_exactly_the_locked_constants_of_the_spec() -> None:
    s1, s2, s3 = (params_of(stem) for _, stem in P13A2_RUNS)
    for params in (s1, s2, s3):
        assert params.sealed_from == DEV_SEALED_FROM and params.data_end == datetime(2026, 5, 31, 23, tzinfo=UTC) and params.data_end < DEV_SEALED_FROM
        assert params.folds.rolling_fit_months == ROLLING and params.universe.train_tier_weights == un.TierWeights(**TIERS)
        assert params.rules.crash_guard == bt.CrashGuard(**T13.GUARD) and params.rules.funding_filter_24h_cap == 0.0008
        assert params.rules.decision_hours == 24 and params.rules.weight_state_mode == bt.MTM and params.rules.net_exposure_cap == 0.20
        assert params.rules.portfolio_vol_target_ann == 0.15 and params.rules.rebalance_deadband == 0.03 and params.rules.target_vol_ann == 0.15
        assert params.rules.phase10 and params.rules.phase11 and params.rules.phase13 and params.phase13 and params.phase13a2 and params.needs_aux
        assert params.ensemble_groups == GROUP_SEEDS and params.repetitions == ("g1", "g2", "g3") and params.seeds == tuple(seed for group in GROUP_SEEDS for seed in group)
        assert ai.is_phase13(params) and ai.is_phase13a2(params)
        folds = ai.build_folds(params.folds)
        assert len(folds) == 21 and folds[0].test_start == datetime(2021, 3, 1, tzinfo=UTC) and folds[-1].test_end == datetime(2026, 5, 31, 23, tzinfo=UTC)
        assert [fold.fit_start.date().isoformat() for fold in folds] == list(ROLLING_STARTS)
        assert params.aux_panel_dir == (REPO_ROOT / "outputs" / "p13a_dev_panels" / "aux_panel").resolve()
        snapshot = yaml.safe_load(ai.snapshot(config_of(params.run_name), params))["resolved"]
        assert snapshot["folds"]["rolling_fit_months"] == ROLLING and snapshot["universe"]["train_tier_weights"] == TIERS
        assert ("extended_feature_groups" in snapshot["window"]) is (params.window.extended_feature_groups is not None)
        assert datetime.fromisoformat(snapshot["data"]["sealed_from"]) == DEV_SEALED_FROM
        assert snapshot["data"]["panel_dir"] == "outputs/p13a_dev_panels/panel"  # 阶段十七-ENG：快照里的仓内路径记成 POSIX 相对路径
        assert params.panel_dir == (REPO_ROOT / snapshot["data"]["panel_dir"]).resolve()
        assert "滑动训练窗 24 个自然月" in params.config_line() and "训练池分层加权（交易池 1 / 扩展池 0.3，拟合与早停同权）" in params.config_line()
    assert s1.model_kind == tr.LGBM and s1.window.extended_features is False and s1.n_extended == () and s1.feature_importance is False
    assert s1.window.label_mode == "cs_residual" and s1.rules.signal_mode == bt.CS_DEMEAN and (s1.rules.entry_thresh, s1.rules.exit_thresh) == (0.002, 0.0004)
    assert "开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%" in s1.config_line() and "扩展特征" not in s1.config_line()
    for params in (s2, s3):  # S2 / S3：精简 14 维 + 截面 Z-score 门槛
        assert params.window.extended_features and params.window.extended_feature_groups == tuple(PRUNED) and params.window.cs_rank_pool == ds.CS_RANK_TRAIN
        assert params.n_extended == (*ds.BTC_REL_FEATURES, *ds.CS_RANK_FEATURES, *ds.BASIS_FEATURES) and len(params.n_extended) == 14
        assert params.rules.signal_mode == bt.CS_ZSCORE and (params.rules.entry_thresh, params.rules.exit_thresh) == (ZSCORE["entry_thresh"], ZSCORE["exit_thresh"])
        assert params.feature_importance and (params.model_kind == tr.LGBM) is (params is s2)
        line = params.config_line()
        assert "+14 维扩展特征（BTC 相对强弱 4 / 横截面排名 6 / 期现基差 4；横截面排名参照池 train）" in line
        assert "开仓/反手门槛 |z| > 1σ、平仓门槛 |z| < 0.25σ" in line and "预测单时点横截面 Z-score" in line
    assert s2.window.label_mode == "cs_residual" and s3.window.label_mode == "cs_rank_gauss"
    assert s3.model_kind == tr.BLEND and isinstance(s3.model_params, tr.BlendParams)
    a3, b3 = flat_config(load_config(T13.A3_CONFIG)), flat_config(load_config(AI_DIR / "p10_ai_r_b3_catboost.yaml"))
    assert {key.removeprefix("model.params.lgbm."): value for key, value in flat_config(config_of("p13a2_s3_rank_blend_zscore")).items() if key.startswith("model.params.lgbm.")} == {
        key.removeprefix("model.params."): value for key, value in a3.items() if key.startswith("model.params.")
    }  # LightGBM 子模型沿用 B2 的锁定超参
    assert {key.removeprefix("model.params.catboost."): value for key, value in flat_config(config_of("p13a2_s3_rank_blend_zscore")).items() if key.startswith("model.params.catboost.")} == {
        key.removeprefix("model.params."): value for key, value in b3.items() if key.startswith("model.params.")
    }  # CatBoost 子模型沿用 B3 的锁定超参


# ======================================================================================
# 七、冒烟与报告
# ======================================================================================
@pytest.fixture(scope="module")
def smokes() -> dict[str, tuple[dict[str, Any], str]]:
    return {stem: smoke_of(stem) for _, stem in P13A2_RUNS}


@pytest.mark.slow
def test_each_smoke_registers_exactly_its_switches(smokes) -> None:
    for _, stem in P13A2_RUNS:
        summary, snapshot = smokes[stem]
        later = stem != "p13a2_s1_roll_weight"
        blend = stem == "p13a2_s3_rank_blend_zscore"
        assert summary["stage"] == ai.STAGE_P13A2 and summary["run_name"] == stem and summary["smoke"] is True
        upgrade = summary["upgrade"]
        assert upgrade["rolling_fit_months"] == ROLLING and upgrade["tier_weights"] == TIERS
        assert upgrade["feature_groups"] == (list(PRUNED) if later else None) and upgrade["label_mode"] == ("cs_rank_gauss" if blend else "cs_residual")
        assert upgrade["train_pool"] == {"top_n": 50, "min_adv_usd": 20_000_000.0, "trade_top_n": 20, "trade_min_adv_usd": 50_000_000.0}
        assert upgrade["crash_guard"] == {**T13.GUARD, "window_hours": 72} and (upgrade["blend"] is not None) is blend
        if later:
            assert upgrade["extended_features"] == {"n_base": 28, "n_extended": 14, "names": list(ds.extended_names(tuple(PRUNED))), "cs_rank_pool": "train"}
        else:
            assert upgrade["extended_features"] is None
        assert summary["model"]["n_features"] == (42 if later else 28) and ("feature_importance" in summary) is later
        assert summary["mapping"]["signal_mode"] == ("cs_zscore" if later else "cs_demean") and summary["seeds"] == ["g1", "g2", "g3"]
        assert all(fold["fit_start"] == ai.SMOKE_FIT_START.isoformat() for fold in summary["folds"])  # 冒烟台历不足 24 个月：每一折都截断在拟合起点
        for run in summary["runs"].values():
            for folds in run["training"]["members"].values():
                for fold in folds:  # 逐折登记：分层计数与权重和自洽（合成面板的训练池与交易池重合，扩展池为空）
                    counts = fold["tier_counts"]
                    assert counts["fit_trade"] + counts["fit_extra"] == fold["n_fit"] and counts["val_trade"] + counts["val_extra"] == fold["n_val"]
                    expected_fit = counts["fit_trade"] * TIERS["trade_pool"] + counts["fit_extra"] * TIERS["extra_pool"]
                    assert fold["weight_sum_fit"] == pytest.approx(expected_fit) and "val_loss_weighted" in fold
        resolved = yaml.safe_load(snapshot)["resolved"]
        assert resolved["folds"]["rolling_fit_months"] == ROLLING and resolved["universe"]["train_tier_weights"] == TIERS
        assert ("extended_feature_groups" in resolved["window"]) is later and "十三-A2" in yaml.safe_load(snapshot)["note"]
        for run in summary["runs"].values():
            for level in run["levels"].values():
                assert level["identity_error"] < 1e-9 and "crash_guard" in level
    assert not (REPO_ROOT / "p13a2_golden_unused").exists()  # save=False：不落任何文件


@pytest.mark.slow
def test_the_smoke_reports_render_exactly_the_registered_blocks(smokes) -> None:
    texts = {stem: rp.summary_markdown(summary) for stem, (summary, _) in smokes.items()}
    s1, s2, s3 = (texts[stem] for _, stem in P13A2_RUNS)
    for text in texts.values():
        assert f"— {ai.STAGE_P13A2}样本外报告" in text and tables_are_well_formed(text) and "样本外报告样本外报告" not in text
        assert "历史研究对照窗" not in text  # 冒烟不标窗口性质
        lines = text.splitlines()
        assert any(line.startswith("- 滑动训练窗：每折的拟合段只取验证段起点之前 24 个自然月（`max(folds.fit_start, val_start − 24 个月)`") for line in lines)
        assert any(line.startswith("- 训练池分层加权：拟合与早停同权——样本所在月份的交易池成员权重 1、只在训练扩展池里的样本权重 0.3") for line in lines)
        assert any(line.startswith("- 崩盘防线：只用决策时点之前已闭合的数据") for line in lines)  # 继承自 P13_F1 的登记照旧
        assert any(line.startswith("- 训练 / 交易币池解耦：训练池取月度 Top 50") for line in lines)
    assert "扩展特征" not in s1 and "+14 维扩展特征" not in s1 and "预测单时点横截面 Z-score" not in s1 and "双树集成" not in s1
    assert "开仓/反手门槛 ±0.2000%、维持门槛 ±0.0400%" in s1 and "标签口径：训练与早停用单时间戳横截面去均值的残差标签" in s1
    for text in (s2, s3):
        assert any(
            line.startswith("- 扩展特征：在 28 维之上加 14 维（BTC 相对强弱 4 / 横截面排名 6 / 期现基差 4），排名特征的参照池 = 训练池（样本表在决策时点的全部行）；"
                            "未选入的维度组：5 分钟微结构 6（`window.extended_feature_groups`）")
            for line in text.splitlines()
        )
        assert "+14 维扩展特征（BTC 相对强弱 4 / 横截面排名 6 / 期现基差 4；横截面排名参照池 train）" in text
        assert "预测单时点横截面 Z-score（cs_zscore；至少 4 个有效预测且样本标准差 > 1e-08）" in text
        assert "开仓/反手门槛 |z| > 1σ、平仓门槛 |z| < 0.25σ" in text
    assert "双树集成：" in s3 and "cs_rank_gauss" in s3 and "双树集成" not in s2 and "cs_rank_gauss" not in s2
    assert "样本外报告（B2 LightGBM + B3 CatBoost 等权集成）" in s3 and "样本外报告（B2 LightGBM）" in s2
    f1 = rp.summary_markdown(T13.smoke_of(F1_CONFIG)[0])  # 老配置的报告一字不变：阶段十三-A 的 F1 冒烟不写这三行、仍标阶段十三-A
    assert not any(word in f1 for word in ("滑动训练窗", "训练池分层加权", "十三-A2", "未选入的维度组")) and f"— {ai.STAGE_P13}样本外报告" in f1


# 阶段十三-A2 三份配置的冒烟黄金值（SHA-256）：在正式实验启动之前的代码上抓取。训练路径、汇总结构或快照渲染的任何改动都会在这里露出来。
GOLDEN_13A2: dict[str, str] = {
    "smoke_p13a2_s1_roll_weight_summary": "e686018ca26c773a2dd46b261db2c6d84e66bc3ae1f1d5b586bef1eb4428782f",
    "smoke_p13a2_s1_roll_weight_snapshot": "f22ed21d7ecf37425f34c7048f15be24acb862c2c3e0a5d6b8e425766732bab3",
    "smoke_p13a2_s2_pruned_zscore_summary": "bbc1ac8dbefa7f638dc30ff22435485394558fb5feb710fd8f44b6f6f539502a",
    "smoke_p13a2_s2_pruned_zscore_snapshot": "7369bee6ef556a0595e6b130435f63e5ed72658619f86b7562ab462837aaea90",
    "smoke_p13a2_s3_rank_blend_zscore_summary": "5ec86fc4f66e8e79ab26ebfd9b286ca991035315fca997910c9744a5af8cca2b",
    "smoke_p13a2_s3_rank_blend_zscore_snapshot": "8752bb0d7c575623bc0b1dbe3b090c6bd948e1b4ba0ca592ee3b70af852cace6",
}


@pytest.mark.slow
def test_the_three_smokes_are_bit_identical_to_the_captured_golden(smokes) -> None:
    out: dict[str, str] = {}
    for _, stem in P13A2_RUNS:
        summary, snapshot = smokes[stem]
        out[f"smoke_{stem}_summary"] = json_digest(T13.stable(summary))
        out[f"smoke_{stem}_snapshot"] = text_digest(snapshot.replace(str(REPO_ROOT), "<ROOT>"))
    assert len(GOLDEN_13A2) == 6 and out == GOLDEN_13A2


def p13a2_landed() -> bool:
    """三场的汇总都已入库，本地还有它们的配置（入库逐字节复现测试要读的东西）。"""
    return all((REPO_ROOT / "reports" / "indep_ai" / run_id / name).exists() for _, run_id in P13A2_RUNS for name in ("summary.json", "summary.md", "config_snapshot.yaml"))


@pytest.mark.skipif(not p13a2_landed(), reason="阶段十三-A2 三场的汇总尚未入库")
@pytest.mark.parametrize("code, run_id", P13A2_RUNS)
def test_committed_phase13a2_summaries_regenerate_byte_for_byte(code: str, run_id: str) -> None:
    folder = REPO_ROOT / "reports" / "indep_ai" / run_id
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    config = config_of(run_id)
    committed = (folder / "summary.md").read_text(encoding="utf-8")
    assert summary["run_id"] == run_id and summary["smoke"] is False and summary["stage"] == ai.STAGE_P13A2
    assert summary["window"]["n_folds"] == 21 and summary["window"]["oos_start"].startswith("2021-03-01T00:00")
    assert datetime.fromisoformat(summary["window"]["panel_end"]) < DEV_SEALED_FROM  # 面板与样本外都止于封存起点之前
    assert "历史研究对照窗" in "\n".join(committed.splitlines()[:8])  # 正式报告的抬头注明 P0-05（窗口碰到 2023-12 ~ 2026-11）
    assert [fold["fit_start"][:10] for fold in summary["folds"]] == list(ROLLING_STARTS)  # 逐折登记的就是 24 个月滑动窗的边界
    assert tables_are_well_formed(committed)
    assert committed == rp.summary_markdown(summary)
    assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == T10.normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    if not (REPO_ROOT / "outputs" / run_id).exists():  # 本地明细目录不在（换一台机器 / 干净的 worktree）：只核对入库的三个汇总文件
        pytest.skip("本地明细目录 outputs/ 不在")
    assert (REPO_ROOT / "outputs" / run_id / "config_snapshot.yaml").exists()  # 本地明细目录还在（预测与账本不入库）
# ======================================================================================
# 八、横向对比（规格书第 4 节的七项判定）在伪造的入库树上的手算核对
# ======================================================================================
P13A2_MADE = {  # 候选三场的构造参数：三个集成组在 2021-03 ~ 2023-11 / 2023-12 ~ 2026-05 两段各自的净夏普目标、与规则日收益的 β、月度单边换手、LUNA 切片净收益
    "P13A2_S1": {"early": (1.28, 1.30, 1.32), "recent": (0.98, 1.00, 1.02), "beta": 0.12, "turnover": 5.0, "luna": -0.05},
    "P13A2_S2": {"early": (1.40, 1.42, 1.44), "recent": (1.08, 1.10, 1.12), "beta": 0.32, "turnover": 8.0, "luna": -0.04},
    "P13A2_S3": {"early": (1.50, 1.75, 2.00), "recent": (0.30, 0.50, 0.70), "beta": 0.12, "turnover": 6.0, "luna": -0.08},
}
A2_TURNOVER = {"P13_BASE": 3.0, "P13_F1": 3.4, "P13_F3": 3.0, **{code: spec["turnover"] for code, spec in P13A2_MADE.items()}}  # 月度单边换手
WIDE = [3.0] + [0.0] * 19  # 一个决策时点的 20 个预测：一枝独秀（去均值后的最大绝对值 = 2.85 × 尺度，最大 |z| = 4.25）
FLAT = [1.0] * 9 + [0.9] + [-1.0] * 10  # 几乎对称的两点分布：最大 |z| = 0.979 < 门槛 1.00，Z-score 场这一折整折开不了仓
A2_GROUPS = ("g1", "g2", "g3")


def _a2_returns(
    rng: np.random.Generator, beta: float, luna: float, early_target: float, recent_target: float, near: dict[str, float],
) -> list[float]:
    """一段日收益：与规则重叠的日子 = β × 规则日收益 + 噪声，其余是噪声；LUNA 切片覆写成复利净收益约 ``luna``；再把 2023-12-01 之前与之后
    两段各自平移一个常数漂移，使两段各自的净夏普恰为目标值（二分求解；平移量很小，LUNA 切片的净收益只在千分位上变）。"""
    days = [day.strftime("%Y-%m-%d") for day in T13.P13_DAYS]
    raw = np.array([beta * near.get(day, 0.0) + rng.normal(0.0, 0.01) for day in days])
    hole = [k for k, day in enumerate(days) if "2022-05-07" <= day <= "2022-05-18"]
    raw[hole] = (1.0 + luna) ** (1.0 / len(hole)) - 1.0
    early = np.array([day < "2023-12-01" for day in days])
    for mask, target in ((early, early_target), (~early, recent_target)):
        low, high = -0.01, 0.01
        for _ in range(200):
            mid = 0.5 * (low + high)
            if bt.sharpe_of(raw[mask] + mid) < target:
                low = mid
            else:
                high = mid
        raw[mask] += 0.5 * (low + high)
    return raw.tolist()


def _p13a2_summary(code: str, run_id: str, made: dict[str, list[float]], k: int) -> dict[str, Any]:
    """一场的入库汇总（伪造）：与真实汇总同构的窗口 / 折分区 / 映射 / 开关登记 / 逐 (成员, 折) 的分层登记。"""
    pool, guard, extended, blend, _, tiers = cp.P13A2_SWITCHES[code]
    rolling = None if code in cp.P13A2_REFERENCE else cp.P13A2_ROLLING_MONTHS
    folds = [dict(ds.fold_row(fold), fold_id=fold.index) for fold in ds.build_folds(dataclasses.replace(CAL, rolling_fit_months=rolling))]
    names = list(ds.feature_names(True, tuple(PRUNED) if code in cp.P13A2_CANDIDATES else None))
    runs: dict[str, Any] = {}
    for n, group in enumerate(A2_GROUPS):
        returns = made[group]
        sharpe = bt.sharpe_of(np.asarray(returns))
        crash = None if code == cp.P13A2_BASE else {"block": 10 + 10 * k, "degrade": k}
        levels = {tag: T13._p13_level_block(sharpe * T13.P13_TAG_FACTOR[tag], A2_TURNOVER[code], 0.02 + 0.01 * k, crash) for tag in T13.P13_TAGS}
        levels["0.0800%"].update(daily_dates=[day.strftime("%Y-%m-%d") for day in T13.P13_DAYS], daily_returns=returns)
        members = {}
        for member in (("lgbm", "catboost") if blend else ("lgbm",)):
            for seed in GROUP_SEEDS[n]:
                rows = []
                for fold in folds:
                    row: dict[str, Any] = {"fold": fold["fold_id"], "best_epoch": 5 if fold["fold_id"] == 3 else 60}  # 第 4 折全体成员早停
                    if tiers:
                        row.update(
                            n_fit=150, n_val=30, tier_counts={"fit_trade": 100, "fit_extra": 50, "val_trade": 20, "val_extra": 10},
                            weight_sum_fit=100 * 1.0 + 50 * 0.3, weight_sum_val=20 * 1.0 + 10 * 0.3, val_loss=0.1, val_loss_weighted=0.09,
                        )
                    rows.append(row)
                members[f"{member}:{seed}" if blend else str(seed)] = rows  # 单模型按种子登记成员，双树集成按「子模型:种子」
        runs[group] = {
            "levels": levels, "training": {"folds": [], "members": members},
            "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05 + 0.01 * k, "icir": 0.2 + 0.01 * k, "n_periods": 10}}, "folds": []},
            "phases": {}, "pnl": levels["0.0800%"]["pnl"],
        }
    share = [0.5 / 28] * 28 + [0.5 / (len(names) - 28)] * (len(names) - 28) if extended else None
    kinds = ("lgbm", "catboost") if blend else ("lgbm",)
    upgrade: dict[str, Any] = {
        "train_pool": {**cp.P13_TRAIN_POOL} if pool else None,
        "crash_guard": {**T13.GUARD, "window_hours": 72} if guard else None,
        "extended_features": {"n_base": 28, "n_extended": len(names) - 28, "names": names[28:], "cs_rank_pool": "train"} if extended else None,
        "label_mode": "cs_rank_gauss" if blend else "cs_residual",
        "blend": {"members": ["lgbm", "catboost"], "weight": 0.5, "demeaned_within": "decision_timestamp"} if blend else None,
    }
    if code in cp.P13A2_CANDIDATES:
        upgrade.update(rolling_fit_months=cp.P13A2_ROLLING_MONTHS, tier_weights={**TIERS}, feature_groups=list(PRUNED) if extended else None)
    return {
        "run_id": run_id, "run_name": run_id, "smoke": False, "stage": ai.STAGE_P13A2 if code in cp.P13A2_CANDIDATES else ai.STAGE_P13,
        "seeds": list(A2_GROUPS), "median_seed": "g2",
        "window": {"oos_start": CAL.oos_start.isoformat(), "oos_end": CAL.oos_end.isoformat(), "panel_end": CAL.oos_end.isoformat(), "n_days": len(T13.P13_DAYS), "n_folds": 21},
        "cost": {"order": list(T13.P13_TAGS), "base_tag": "0.0800%"}, "phase_order": [], "folds": folds,
        "model": {"kind": tr.BLEND if blend else tr.LGBM, "label": code, "detail": "fixture", "n_params": None, "params": {"x": 1.0}},
        "aggregate": {"levels": {tag: {"metrics": {"sharpe": 0.0}} for tag in T13.P13_TAGS}, "phases": {}, "diagnostics": {}, "yearly": []},
        "mapping": {
            "decision_hours": 24, "signal_mode": "cs_zscore" if code in cp.P13A2_ZSCORE_RUNS else "cs_demean", "weight_state_mode": "mtm",
            "net_exposure_cap": 0.2, "portfolio_vol_target_ann": 0.15, "portfolio_vol_lookback_days": 20, "portfolio_vol_min_days": 15,
            "portfolio_vol_scale_min": 0.25, "portfolio_vol_scale_max": 1.0,
        },
        "funding_filter": {"cap": 0.0008, "window_hours": 24},
        "ensemble": {"n_groups": 3, "groups": [
            {"id": group, "seeds": list(seeds), "members": [{"seed": seed, "source": None, "rank_ic": 0.05, "n_predictions": 1} for seed in seeds]}
            for group, seeds in zip(A2_GROUPS, GROUP_SEEDS, strict=True)
        ]},
        "upgrade": upgrade,
        "feature_importance": None if share is None else {"names": names, "mean": share, "by_model": {kind: list(share) for kind in kinds}, "n_models": {kind: 63 for kind in kinds}},
        "inventory": {"totals": {}}, "runs": runs,
    }


def _p13a2_snapshot(root: Path, run_id: str, code: str) -> None:
    zscore = code in cp.P13A2_ZSCORE_RUNS
    rolling = None if code in cp.P13A2_REFERENCE else cp.P13A2_ROLLING_MONTHS
    resolved = {key: value.isoformat() if isinstance(value, datetime) else value for key, value in dataclasses.asdict(dataclasses.replace(CAL, rolling_fit_months=rolling)).items()}
    config = {
        "data": {"panel_dir": "outputs/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
        "trading": {"entry_thresh": 1.0 if zscore else 0.002, "exit_thresh": 0.25 if zscore else 0.0004, "rebalance_deadband": 0.03},
    }
    (root / cp.AI_DIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": config, "resolved": {"folds": resolved}}), encoding="utf-8")


def _p13a2_details(root: Path, run_id: str, k: int, zscore: bool) -> None:
    """一场的本地明细（伪造）：基准档账本（5 月 28 日起与整个 6 月空仓）、成交（3 ~ 5 月各有成交、6 月没有）、样本外预测与逐笔防线事件。"""
    folder = root / cp.DETAILS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    flat_from = datetime(2021, 5, 28, tzinfo=UTC)
    block, degrade = 10 + 10 * k, k
    for group in A2_GROUPS:
        hours = [datetime(2021, 3, 1, tzinfo=UTC) + HOUR * h for h in range(24 * (31 + 30 + 31 + 30))]
        pl.DataFrame({
            "timestamp": [stamp.strftime("%Y-%m-%dT%H:%M:%S%z") for stamp in hours],
            "n_long": [0 if stamp >= flat_from else 2 for stamp in hours], "n_short": [0 if stamp >= flat_from else 1 for stamp in hours],
        }).write_csv(folder / f"ledger_base_{group}.csv")
        pl.DataFrame({"time": [datetime(2021, month, 1, tzinfo=UTC).strftime("%Y-%m-%dT%H:00:00%z") for month in (3, 4, 5)]}).write_csv(folder / f"fills_base_{group}.csv")
        rows = []
        for fold in range(21):
            for t in range(10):  # 每折 10 个决策时点；第 6 折（下标 5）的截面太平，去均值 / Z-score 后都够不着开仓门槛
                stamp = datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=40 * fold + t)
                rows.extend((stamp, fold, value * (0.01 if zscore else 0.001)) for value in (FLAT if fold == 5 else WIDE))
            if zscore and fold == 7:
                stamp = datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=40 * 7 + 20)
                rows.extend((stamp, fold, 0.1 * (i + 1)) for i in range(3))  # 只有 3 个成员：退化
                rows.extend((stamp + HOUR, fold, 0.5) for _ in range(20))  # 截面标准差为 0：退化
        pl.DataFrame(rows, orient="row", schema=[("timestamp", pl.Datetime("us", "UTC")), ("fold", pl.Int64), ("y_hat", pl.Float64)]).write_parquet(
            folder / f"predictions_{group}.parquet"
        )
        if block:
            events = [
                (datetime(2022, 5, 10, tzinfo=UTC) + HOUR * n, n, "X/USDT:USDT", "block_open" if n < block else "degrade_reverse", 0.05, 0.05, -0.3, -0.4, None, n < block, True, False)
                for n in range(block + degrade)
            ]
            pl.DataFrame(events, schema=bt.CRASH_SCHEMA, orient="row").write_csv(folder / f"crash_guard_events_{group}.csv")


def _p13a2_tree(root: Path) -> dict[str, Any]:
    """伪造的「六场已入库」仓库：`T3_ASVOL` 的入库汇总与本地逐日净值来自阶段十三-A 的伪造树（它的四场日收益也留着，`P13_BASE` / `P13_F1` /
    `P13_F3` 在这里改写成带折分区与分层登记的六场口径），三场候选的日收益按 :data:`P13A2_MADE` 构造。返回构造用的日收益与规则序列供手算核对。"""
    made = T13._p13_tree(root)
    rng = np.random.default_rng(113)
    made["made"].update({
        code: {
            group: _a2_returns(rng, spec["beta"], spec["luna"], early, recent, made["near"])
            for group, early, recent in zip(A2_GROUPS, spec["early"], spec["recent"], strict=True)
        }
        for code, spec in P13A2_MADE.items()
    })
    for k, (code, run_id) in enumerate(cp.P13A2_RUNS):
        T13.P9._write_json(root / cp.AI_DIR / run_id / "summary.json", _p13a2_summary(code, run_id, made["made"][code], k))
        _p13a2_snapshot(root, run_id, code)
        _p13a2_details(root, run_id, k, code in cp.P13A2_ZSCORE_RUNS)
    return made


@pytest.fixture(scope="module")
def landed_p13a2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p13a2_landed")
    return root, _p13a2_tree(root)


@contextmanager
def _summary_patched(root: Path, run_id: str, mutate) -> Iterator[None]:
    """临时改写一场的入库汇总（退出时逐字节还原）。"""
    path = root / cp.AI_DIR / run_id / "summary.json"
    original = path.read_bytes()
    summary = json.loads(original.decode("utf-8"))
    mutate(summary)
    T13.P9._write_json(path, summary)
    try:
        yield
    finally:
        path.write_bytes(original)


def _set(path: str, value: Any):
    """返回一个按点分路径改写嵌套汇总的函数：数字段是列表下标（``folds.10.fit_start``、``runs.g1.training.members.lgbm:42.0.n_fit``）。"""
    keys = path.split(".")

    def apply(summary: dict[str, Any]) -> None:
        node: Any = summary
        for key in keys[:-1]:
            node = node[int(key)] if isinstance(node, list) else node[key]
        node[int(keys[-1]) if isinstance(node, list) else keys[-1]] = value
    return apply


def _slice(values: list[float], start: str, end: str) -> np.ndarray:
    """一段日期闭区间上的日收益（按构造时的日历切）。"""
    return np.asarray([value for day, value in zip(T13.P13_DAYS, values, strict=True) if start <= day.strftime("%Y-%m-%d") <= end], dtype=float)


def _med(block: dict[str, float]) -> float:
    return float(np.median(list(block.values())))


@pytest.mark.slow
def test_p13a2_comparison_matches_hand_computed_numbers_and_the_registered_verdicts(landed_p13a2) -> None:
    root, made = landed_p13a2
    report = cp.build_p13a2_comparison(root, gate_1="passed", gate_1_note="1234 passed")
    data, markdown = report["data"], report["markdown"]
    assert data["codes"] == [code for code, _ in cp.P13A2_RUNS] and data["reference"] == ["P13_BASE", "P13_F1", "P13_F3"]
    assert data["candidates"] == ["P13A2_S1", "P13A2_S2", "P13A2_S3"] and data["facts"]["sealed"] and data["gate_1"] == "passed"
    assert data["facts"]["thresholds"]["P13A2_S1"] == {"entry_thresh": 0.002, "exit_thresh": 0.0004} == data["facts"]["thresholds"]["P13_F1"]
    assert data["facts"]["thresholds"]["P13A2_S2"] == {"entry_thresh": 1.0, "exit_thresh": 0.25} == data["facts"]["thresholds"]["P13A2_S3"]
    assert data["facts"]["signal_modes"]["P13A2_S2"] == "cs_zscore" and data["facts"]["signal_modes"]["P13A2_S1"] == "cs_demean"
    days = [day.strftime("%Y-%m-%d") for day in T13.P13_DAYS]
    common = [day for day in days if day in made["near"]]
    rule = np.asarray([made["near"][day] for day in common])
    full, recent, luna, rho = {}, {}, {}, {}
    for code, _ in cp.P13A2_RUNS:
        series = made["made"][code]
        full[code] = {group: float(bt.sharpe_of(np.asarray(values))) for group, values in series.items()}
        recent[code] = {group: float(bt.sharpe_of(_slice(values, "2023-12-01", "2026-05-31"))) for group, values in series.items()}
        luna[code] = {group: float(np.prod(1.0 + _slice(values, "2022-05-07", "2022-05-18")) - 1.0) for group, values in series.items()}
        rho[code] = {group: float(np.corrcoef(np.asarray([values[days.index(day)] for day in common]), rule)[0, 1]) for group, values in series.items()}
        run = data["runs"][code]
        for group in A2_GROUPS:
            assert run["seed_levels"][group]["0.0800%"]["sharpe"] == pytest.approx(full[code][group], abs=1e-12)
            assert run["seed_turnover_annual"][group]["0.0800%"] == pytest.approx(12.0 * A2_TURNOVER[code])
            assert data["eras"][code][cp.P13A2_RECENT]["groups"][group]["sharpe"] == pytest.approx(recent[code][group], abs=1e-12)
            assert data["crashes"][code]["LUNA"]["groups"][group]["total_return"] == pytest.approx(luna[code][group], abs=1e-12)
            assert data["correlation"]["segments"][cp.P13_RULE_SEGMENT][code]["groups"][group] == pytest.approx(rho[code][group], abs=1e-12)
        segment = data["correlation"]["segments"][cp.P13_RULE_SEGMENT][code]
        assert segment["window"] == ["2023-12-02", "2026-05-31"] and segment["n_days"] == len(common) == 912  # 只在六场与 T3_ASVOL 的重叠窗上
        assert data["correlation"]["max_abs_median"][code] == pytest.approx(abs(_med(rho[code])), abs=1e-15)
    sliding = [row["fit_start"][:10] for row in data["runs"]["P13A2_S1"]["fold_rows"]]
    assert sliding == list(ROLLING_STARTS) == [row["fit_start"][:10] for row in data["runs"]["P13A2_S3"]["fold_rows"]]
    assert [row["fit_start"][:10] for row in data["runs"]["P13_F1"]["fold_rows"]] == ["2020-07-01"] * 21
    promotion, base = data["promotion"], data["promotion"]["base"]
    assert promotion["recent_era"] == cp.P13A2_RECENT == "2023-12 ~ 2026-05（近期多轮切换周期）" and promotion["sealed"]
    assert base["sharpe"] == pytest.approx(_med(full["P13_BASE"]), abs=1e-12) and base["recent_sharpe"] == pytest.approx(_med(recent["P13_BASE"]), abs=1e-12)
    assert base["spread"] == pytest.approx(0.20, abs=0.01) and base["turnover"] == pytest.approx(36.0) and base["luna_return"] == pytest.approx(-0.10, abs=0.005)
    assert promotion["nominated"] == ["P13A2_S1"]
    assert {code: item["n_passed"] for code, item in promotion["candidates"].items()} == {"P13A2_S1": 7, "P13A2_S2": 5, "P13A2_S3": 4}
    checks = {code: promotion["candidates"][code]["checks"] for code in cp.P13A2_CANDIDATES}
    assert [key for key, check in checks["P13A2_S1"].items() if not check["passed"]] == []
    assert [key for key, check in checks["P13A2_S2"].items() if not check["passed"]] == ["turnover", "corr"]  # 换手 96.0× > 90.0×；β = 0.32 → ρ ≈ 0.30
    assert [key for key, check in checks["P13A2_S3"].items() if not check["passed"]] == ["recent_sharpe", "seed_range", "luna_loss_cut"]  # 子时代 0.50；极差大于基准；LUNA 只减亏约 30%
    for code, spec in P13A2_MADE.items():
        item = checks[code]
        assert list(item) == [key for key, _ in cp.P13A2_CHECKS] == ["sharpe_gain", "recent_sharpe", "seed_range", "luna_loss_cut", "turnover", "corr", "gate_1"]
        assert item["sharpe_gain"]["value"] == pytest.approx(_med(full[code]) - _med(full["P13_BASE"]), abs=1e-12)
        assert item["sharpe_gain"]["passed"] == (_med(full[code]) - _med(full["P13_BASE"]) >= 0.15) and item["sharpe_gain"]["passed"]
        assert item["recent_sharpe"]["value"] == pytest.approx(spec["recent"][1], abs=1e-6)  # 子时代的目标就是构造时的目标
        assert item["seed_range"]["value"] == pytest.approx(max(full[code].values()) - min(full[code].values()), abs=1e-12)
        expected = (_med(luna[code]) - _med(luna["P13_BASE"])) / -_med(luna["P13_BASE"])
        assert item["luna_loss_cut"]["value"] == pytest.approx(expected, abs=1e-12) and item["luna_loss_cut"]["passed"] == (expected >= 0.40)
        assert item["turnover"]["value"] == pytest.approx(12.0 * spec["turnover"]) and item["turnover"]["passed"] == (12.0 * spec["turnover"] <= 90.0)
        assert item["corr"]["value"] == pytest.approx(abs(_med(rho[code])), abs=1e-12) and item["corr"]["signed"] == pytest.approx(_med(rho[code]), abs=1e-12)
        assert item["corr"]["passed"] == (_med(rho[code]) <= 0.20) and item["gate_1"] == {
            "label": "Gate 1 全部绿灯且封存断言（max(timestamp) < 2026-06-01）100% 通过", "value": "passed", "sealed": True, "passed": True,
        }
    assert checks["P13A2_S3"]["luna_loss_cut"]["value"] == pytest.approx(0.30, abs=0.02) and checks["P13A2_S2"]["turnover"]["value"] == 96.0
    wide, flat = np.asarray(WIDE), np.asarray(FLAT)
    z_wide, z_flat = ((values - values.mean()) / values.std(ddof=1) for values in (wide, flat))
    assert abs(z_flat).max() < 1.0 < abs(z_wide).max()  # 构造的前提：太平的截面够不着门槛，一枝独秀的够得着
    for code in cp.P13A2_ZSCORE_RUNS:
        facts = data["signals"][code]
        for group in A2_GROUPS:  # 每折 10 个决策时点 × 21 折 + 第 8 折的 2 个退化时点（3 个成员 / 截面标准差为 0）
            assert facts["groups"][group] == {
                "n_timestamps": 212, "min_members": 3, "min_sigma": 0.0, "n_degenerate": 2, "max_abs_z": pytest.approx(float(abs(z_wide).max()), abs=1e-12), "n_active": 200,
            }
        assert (facts["n_timestamps"], facts["min_members"], facts["n_degenerate"], facts["n_active"], facts["entry_thresh"]) == (636, 3, 6, 600, 1.0)
        assert facts["max_abs_z"] == pytest.approx(float(abs(z_wide).max()), abs=1e-12) and facts["min_sigma"] == 0.0
    assert data["signals"]["P13_BASE"] is None and data["signals"]["P13A2_S1"] is None  # cs_demean 场不读预测
    for code, _ in cp.P13A2_RUNS:
        facts = data["flat"][code]
        share = 816 / 2928  # 5 月 28 ~ 31 日的 96 小时 + 整个 6 月的 720 小时空仓
        assert facts["flat_hour_share"] == {"median": share, "min": share, "max": share}
        assert facts["no_fill_months_any"] == ["2021-06"] == facts["no_fill_months_all"]
        assert facts["below_entry_folds"] == ["2022-06 ~ 2022-08"] and facts["early_stop_folds"] == ["2021-12 ~ 2022-02"]
        assert facts["entry_thresh"] == data["facts"]["thresholds"][code]["entry_thresh"]
    assert data["crash_blocks"]["P13A2_S1"]["LUNA"]["total"] == {"block_open": 120, "degrade_reverse": 9, "cancel_pending": 0}
    assert data["crash_blocks"]["P13A2_S3"]["LUNA"]["n_events"] == 195 and data["crash_blocks"]["P13A2_S2"]["FTX"]["n_events"] == 0 and cp.P13A2_BASE not in data["crash_blocks"]
    top = data["importance"]["P13A2_S2"]["top"]
    assert [row["name"] for row in top] == [*ds.extended_names(tuple(PRUNED)), ds.TABLE_FEATURES[0]]  # 14 维扩展特征各 1/28，原 28 维各 1/56
    assert {row["group"] for row in top} == {"BTC 相对", "横截面排名", "期现基差", "原 28 维"} and data["importance"]["P13A2_S2"]["n_extended_in_top"] == 14
    assert data["importance"]["P13A2_S2"]["extended_share"] == pytest.approx(0.5) and data["importance"]["P13A2_S2"]["top_share"] == pytest.approx(0.5 + 0.5 / 28)
    assert list(top[0]["by_model"]) == ["lgbm"] and list(data["importance"]["P13A2_S3"]["top"][0]["by_model"]) == ["lgbm", "catboost"]
    assert [row["group"] for row in data["importance"]["P13_F3"]["top"]] == ["BTC 相对"] * 4 + ["横截面排名"] * 6 + ["期现基差"] * 4 + ["5m 微结构"]
    assert tables_are_well_formed(markdown)
    for title in (
        "## 1. 21 折全窗总表", "## 2. 三段时代稳定性拆解", "## 3. 三大历史崩盘切片", "## 4. 与纯规则 T3_ASVOL 的日收益相关性",
        "## 5a. 特征重要性 Top-15 · P13_F3", "## 5b. 特征重要性 Top-15 · P13A2_S2", "## 5c. 特征重要性 Top-15 · P13A2_S3",
        "## 6a. 三点手术的受控增量", "## 6b. 逐折拟合段", "## 7a. 事前登记晋级判定", "## 7b. 逐项判定", "## 8. 截面 Z-score 的退化分支核对",
        "## 9. 空仓月份与早停折", "## 10. 5m 微结构特征的覆盖", "## 11. 口径说明",
    ):
        assert title in markdown, title
    assert "提名 `P13A2_S1` 作为 Phase 14 半年盲测的候选冠军" in markdown and "`P13A2_S1` 7 / 7" in markdown and "| P13A2_S2 | 5 / 7 | 不提名 |" in markdown
    assert "✗ 96.0" in markdown and re.search(r"✓ \+0\.\d{3}", markdown) and "✓ 减亏 " in markdown and "✗ 0.500" in markdown  # S2 的换手；S1 的夏普提升；S3 的子时代 0.50
    assert "| 1 | 2021-03-01 ~ 2021-05-31 | 2020-07-01 | 2020-07-01 |" in markdown and f"| 21 | 2026-03-01 ~ 2026-05-31 | 2020-07-01 | {ROLLING_STARTS[20]} |" in markdown
    assert "两场共有 12 个决策时点落进了退化分支" in markdown and "前 6 折历史不足 24 个月" in markdown  # 每组 2 个 × 3 组 × 2 场
    assert "本轮三场都没有选入" in markdown and data["aux_coverage"] is None and f"本地扩展面板 `{cp.P13_AUX_DIR}` 不在" in markdown
    unknown = cp.build_p13a2_comparison(root)["data"]["promotion"]  # Gate 1 未知：第 7 项不通过，S1 只剩 6 项
    assert unknown["nominated"] == [] and unknown["candidates"]["P13A2_S1"]["n_passed"] == 6 and not unknown["candidates"]["P13A2_S1"]["checks"]["gate_1"]["passed"]


@pytest.mark.slow
def test_p13a2_comparison_refuses_inconsistent_inputs(landed_p13a2) -> None:
    root, _ = landed_p13a2
    counts = {"fit_trade": 100, "fit_extra": 50, "val_trade": 20, "val_extra": 10}
    for run_id, mutate, message in (
        ("p13a2_s1_roll_weight", _set("upgrade.rolling_fit_months", 12), "滑动窗"),
        ("p13a2_s1_roll_weight", _set("upgrade.tier_weights", {"trade_pool": 1.0, "extra_pool": 0.5}), "分层权重"),
        ("p13a2_s1_roll_weight", _set("upgrade.tier_weights", None), "开关与登记不符"),
        ("p13a2_s1_roll_weight", _set("stage", ai.STAGE_P13), "没有登记为阶段十三-A2"),
        ("p13a2_s1_roll_weight", _set("folds.10.fit_start", "2020-07-01T00:00:00+00:00"), "逐折分区"),
        ("p13a2_s1_roll_weight", _set("runs.g1.training.members.42.0.tier_counts.fit_extra", 0), "有一层没有样本"),
        ("p13a2_s1_roll_weight", _set("runs.g1.training.members.42.3.weight_sum_fit", 100.0), "权重和"),
        ("p13a2_s1_roll_weight", _set("window.panel_end", "2026-06-01T00:00:00+00:00"), "不在封存起点之前"),
        ("p13a_f1_pool_guard", _set("runs.g1.training.members.42.0.tier_counts", counts), "没有开分层加权"),
        ("p13a2_s2_pruned_zscore", _set("upgrade.feature_groups", ["btc_rel"]), "扩展特征分组登记"),
        ("p13a2_s2_pruned_zscore", _set("upgrade.extended_features.n_extended", 20), "精简的 14 维"),
        ("p13a2_s2_pruned_zscore", _set("mapping.signal_mode", "cs_demean"), "信号口径"),
        ("p13a2_s2_pruned_zscore", _set("mapping.weight_state_mode", "target"), "交易映射开关"),
        ("p13a2_s2_pruned_zscore", _set("model.params", {"x": 2.0}), "模型超参不一致"),
        ("p13a2_s2_pruned_zscore", _set("ensemble.groups.0.seeds", [1, 2, 3]), "集成分组"),
        ("p13a2_s3_rank_blend_zscore", _set("upgrade.label_mode", "cs_residual"), "标签口径"),
        ("p13a2_s3_rank_blend_zscore", _set("model.kind", "lgbm"), "模型登记不符"),
        ("p13a_f3_rank_blend", _set("funding_filter.cap", 0.0006), "资金费过滤"),
        ("p13a_f3_rank_blend", _set("upgrade.blend", None), "开关与登记不符"),
        ("p13a_base", _set("window.oos_end", "2026-06-30T23:00:00+00:00"), "样本外窗口 / 折数不一致"),
    ):
        with _summary_patched(root, run_id, mutate), pytest.raises(ValueError, match=message):
            cp.build_p13a2_comparison(root)
    for run_id, section, key, value, message in (  # 配置快照：封存声明、门槛、滑动窗登记、防抖死区
        ("p13a2_s1_roll_weight", ("config", "data"), "sealed_from", "2026-07-01 00:00:00", "没有把数据右端封在"),
        ("p13a2_s2_pruned_zscore", ("config", "trading"), "entry_thresh", 0.9, "信号口径"),
        ("p13a2_s1_roll_weight", ("resolved", "folds"), "rolling_fit_months", None, "folds.rolling_fit_months 与开关登记不符"),
        ("p13a_f1_pool_guard", ("resolved", "folds"), "rolling_fit_months", 24, "folds.rolling_fit_months 与开关登记不符"),
        ("p13a_base", ("config", "trading"), "rebalance_deadband", 0.02, "rebalance_deadband"),
    ):
        path = root / cp.AI_DIR / run_id / "config_snapshot.yaml"
        original = path.read_bytes()
        document = yaml.safe_load(original.decode("utf-8"))
        if value is None:
            document[section[0]][section[1]].pop(key)
        else:
            document[section[0]][section[1]][key] = value
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        try:
            with pytest.raises(ValueError, match=message):
                cp.build_p13a2_comparison(root)
        finally:
            path.write_bytes(original)
    third = root / cp.AI_DIR / "p13a2_s3_rank_blend_zscore" / "summary.json"
    original = third.read_bytes()
    third.unlink()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        cp.build_p13a2_comparison(root)
    payload = json.loads(original.decode("utf-8"))
    payload["smoke"] = True
    T13.P9._write_json(third, payload)
    with pytest.raises(ValueError, match="冒烟测试"):
        cp.build_p13a2_comparison(root)
    third.write_bytes(original)
    events = root / cp.DETAILS_DIR / "p13a2_s1_roll_weight" / "crash_guard_events_g2.csv"
    text = events.read_text(encoding="utf-8")
    events.write_text("\n".join(text.splitlines()[:-1]) + "\n", encoding="utf-8")  # 少一行：与入库汇总的计数对不上
    with pytest.raises(ValueError, match="条事件对不上"):
        cp.build_p13a2_comparison(root)
    events.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p13a2_comparison(root, gate_1="green")
    assert cp.build_p13a2_comparison(root, gate_1="passed")["data"]["promotion"]["nominated"] == ["P13A2_S1"]  # 全部还原之后照常


@pytest.mark.slow
def test_the_p13a2_compare_cli_writes_both_reports_and_prints_the_verdicts(landed_p13a2, capsys) -> None:
    root, _ = landed_p13a2
    assert compare_cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "1234 passed"]) == 0
    out = root / cp.P13A2_OUT_DIR
    assert sorted(path.name for path in out.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "1234 passed" and data["promotion"]["nominated"] == ["P13A2_S1"]
    assert "series" not in json.dumps(data) and "daily_returns" not in json.dumps(data)  # 进 JSON 的部分不带逐组日收益序列
    printed = capsys.readouterr().out
    assert "提名 P13A2_S1" in printed and "P13A2_S2 5 / 7" in printed and "中位 ρ" in printed and "退化时点 6 个" in printed and "第 6 项 ✗" in printed
    assert tables_are_well_formed((out / "comparison.md").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_p13a2_local_facts_say_so_when_the_details_are_missing(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _p13a2_tree(root)
    folder = root / cp.DETAILS_DIR / "p13a2_s2_pruned_zscore"
    for group in A2_GROUPS:
        (folder / f"predictions_{group}.parquet").unlink()
    data = cp.build_p13a2_comparison(root)["data"]
    assert data["signals"]["P13A2_S2"] is None and data["signals"]["P13A2_S3"]["n_degenerate"] == 6  # 明说缺失，不编造
    markdown = cp.build_p13a2_comparison(root)["markdown"]
    assert "| P13A2_S2 | - | - | - | - | - | - | - |" in markdown and "| P13A2_S3 | g1 |" in markdown and "本地明细缺失的行记 -" in markdown
    (folder / "ledger_base_g1.csv").unlink()
    data = cp.build_p13a2_comparison(root)["data"]
    assert data["flat"]["P13A2_S2"] is None and data["flat"]["P13A2_S3"]["below_entry_folds"] == ["2022-06 ~ 2022-08"]
    assert "| P13A2_S2 | - | - | - | - | - |" in cp.build_p13a2_comparison(root)["markdown"]
    model = cp.load_p13a2_run("P13A2_S1", "p13a2_s1_roll_weight", root)
    assert cp.load_signal_facts(root, model, 1.0) is None  # cs_demean 场不读预测
    with pytest.raises(ValueError, match="只认识 cs_demean / cs_zscore"):
        cp.load_flat_facts(root, model, 0.002, signal_mode="raw")


@pytest.mark.slow
def test_the_p13a2_compare_script_touches_only_the_shared_base_and_indep_ai() -> None:
    assert T13.script_roots("compare_phase13a2.py") <= T13.SHARED | {"src.indep_ai"} and "src.indep_ai" in T13.script_roots("compare_phase13a2.py")


def p13a2_comparison_ready() -> bool:
    """阶段十三-A2 的对比报告已入库，本地还有它要读的明细：`T3_ASVOL` 的逐日净值、六场的基准档账本、两场 Z-score 场的样本外预测、开发面板的扩展面板。"""
    return all(
        (REPO_ROOT / path).exists()
        for path in (
            *(f"{cp.P13A2_OUT_DIR}/comparison.{suffix}" for suffix in ("md", "json")), f"{cp.DETAILS_DIR}/{cp.P13_RULE_RUN}/daily_nav.csv",
            *(f"{cp.DETAILS_DIR}/{run_id}/ledger_base_g1.csv" for _, run_id in cp.P13A2_RUNS),
            *(f"{cp.DETAILS_DIR}/{run_id}/predictions_g1.parquet" for run_id in ("p13a2_s2_pruned_zscore", "p13a2_s3_rank_blend_zscore")),
            str(cp.P13_AUX_DIR),
        )
    )


@pytest.mark.skipif(not p13a2_comparison_ready(), reason="阶段十三-A2 的对比报告尚未生成，或本地没有它要读的明细")
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_committed_phase13a2_comparison_regenerates_byte_for_byte():
    saved = json.loads((REPO_ROOT / cp.P13A2_OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = cp.build_p13a2_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态与备注以入库的为准
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    lines = report["markdown"].splitlines()
    assert tables_are_well_formed(report["markdown"])
    committed = (REPO_ROOT / cp.P13A2_OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[:3] == lines[:3] and committed[2].startswith("- 窗口性质：")
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    regenerated = json.loads(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False))
    assert {key: value for key, value in regenerated.items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}
