"""阶段三防泄露扰动测试（docs/PHASE3_STF_SPEC.md 第 6 节第 3 点，**强制闸门**）。

随机篡改 ``cutoff`` 及之后的全部行情面板与宏观日线，断言：
1. ``cutoff`` 之前的输入序列张量与宏观状态逐元素一致（误差为 0）；
2. 训练窗完全落在 ``cutoff`` 之前的各折（Stage 1 + Stage 2）产出的权重、训练历史与样本外预测逐元素一致；
3. 只给 ``cutoff`` 之前的数据（前缀不变性），此前的一切中间量与全量计算一致；
4. 贯穿 ``run_phase3`` 的端到端核对：落盘的检查点、样本外预测，以及 ``cutoff`` 之前的组合权重与账本逐元素一致。

每一项都配正向对照：训练窗越过 ``cutoff`` 的折、``cutoff`` 之后的预测确实被改动（测试不是空转）。
全程只用合成面板，缩小尺寸的模型在 CPU 上跑；正式运行与这里走的是同一条代码路径（``src.phase3.train_fold``）。
"""
from __future__ import annotations

import copy
import datetime as dt
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

import src.phase3 as p3
from src.config import REPO_ROOT, UTC, load_config
from src.data.macro import MacroParams, add_macro_states, available_ts_expr, make_synthetic_macro
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.dl.dataset import MAIN_HORIZON, PanelDataset, SampleParams, SplitParams
from src.dl.train import setup_runtime
from src.judge import labels as lb
from src.judge import universe as un

H1 = timedelta(hours=1)
SETTLED = (72 + 1) * H1  # 一个截面的全部标签走完需要的时长（72h 持有 + 1h 建仓）
PRICE_COLS = ("open", "high", "low", "close", "mark_close")
VOLUME_COLS = ("volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume")
N_SYMBOLS, N_DAYS, SEQ_LEN = 24, 160, 32
UNIVERSE = un.UniverseParams(top_n=20)
LABEL = lb.LabelParams(hold_hours=MAIN_HORIZON, target_mode="net_funding")
SPLIT = SplitParams(train_months=2, max_train_months=3, test_months=1, step_months=1, embargo_hours=72)  # 4 折：2024-03 ~ 06
SAMPLE = SampleParams(train_stride_hours=2)
TINY = dict(patch_len=8, stride=4, d_model=32, n_heads=4, dim_ff=32, dropout=0.0, n_temporal_layers=1, n_xs_layers=1, film_hidden=16)
# 第 1 折的测试窗起点之后 1 小时：第 0、1 折的训练数据（含标签与 Stage 1 采样池）全部早于它，第 2 折的训练窗越过它。
# 取在奇数整点是有意的：截面步长是 2h，最后一个落在它之前的截面恰好离它 1 小时——只偷看 1 根 K 线的泄露也会在这里现形。
CUTOFF = dt.datetime(2024, 4, 1, 1, tzinfo=UTC)
# 输入张量的扰动测试用一组时刻各异的截断点：奇数整点抓“偷看 1 根”，带分钟的时刻抓“偷看 2 根及以上”
CUTOFFS = (
    dt.datetime(2024, 4, 1, 1, tzinfo=UTC),
    dt.datetime(2024, 3, 15, 13, tzinfo=UTC),
    dt.datetime(2024, 5, 20, 23, tzinfo=UTC),
    dt.datetime(2024, 3, 8, 5, 30, tzinfo=UTC),
)


def tiny_config() -> dict:
    """正式配置的缩小版，与下面的 ``base`` 夹具一一对应。"""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "p3_stf_s2_only.yaml"))
    cfg["data"].update(start="2024-01-01", eval_start="2024-01-01", end="2024-06-10")
    cfg["judge"]["universe"]["top_n"] = N_SYMBOLS
    cfg["phase3"].update(seq_len=SEQ_LEN, n_symbols_max=N_SYMBOLS, offsets=[0], model=dict(TINY))
    cfg["phase3"]["splitter"].update(train_months=2, max_train_months=3, test_months=1, step_months=1)
    cfg["phase3"]["train"].update(max_epochs=2, patience=1, micro_batch_size=8, grad_accum_steps=2, lr=3e-3, amp_dtype="fp32")
    cfg["phase3"]["pretrain"].update(enabled=False, epochs=1, stride_hours=24)
    return cfg


def redirected(cfg: dict, root: Path) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["run"]["output_dir"] = str(root / "outputs")
    cfg["run"]["reports_dir"] = str(root / "reports")
    return cfg


def build(panel: pl.DataFrame, macro_daily: pl.DataFrame, *, eval_end: datetime | None = None) -> PanelDataset:
    start, last = panel["timestamp"].min(), panel["timestamp"].max()
    return PanelDataset.build(
        panel,
        universe=UNIVERSE,
        label=LABEL,
        macro_daily=macro_daily,
        seq_len=SEQ_LEN,
        split=SPLIT,
        sample=SAMPLE,
        aux_horizons=(8, 72),
        btc_symbol=BTC_SYMBOL,
        eval_start=start,
        eval_end=eval_end or last - timedelta(hours=LABEL.horizon_hours),
    )


def stamps_of(dataset: PanelDataset) -> list[datetime]:
    return dataset.section_frame()["timestamp"].to_list()


def tamper_panel(panel: pl.DataFrame, cutoff: datetime, rng: np.random.Generator) -> pl.DataFrame:
    """篡改 ``timestamp >= cutoff`` 的全部行情：价格 × 对数正态冲击、成交额 × 冲击、资金费率与成交笔数换成随机数。"""
    future = (panel["timestamp"] >= cutoff).to_numpy()
    n_future = int(future.sum())

    def shock(sigma: float) -> np.ndarray:
        factor = np.ones(panel.height)
        factor[future] = np.exp(rng.normal(0.0, sigma, n_future))
        return factor

    funding = panel["funding_rate"].to_numpy().copy()
    funding[future] = rng.uniform(-0.003, 0.003, n_future)
    count = panel["count"].to_numpy().copy()
    count[future] = rng.integers(1, 99_999, n_future)
    return panel.with_columns(
        [(pl.col(col) * shock(0.5)).alias(col) for col in PRICE_COLS]
        + [(pl.col(col) * shock(1.0)).alias(col) for col in VOLUME_COLS]
        + [pl.Series("funding_rate", funding, dtype=pl.Float64), pl.Series("count", count, dtype=pl.Int64)]
    )


def tamper_macro(raw: pl.DataFrame, cutoff: datetime, rng: np.random.Generator) -> pl.DataFrame:
    """篡改可见时刻 ``available_ts >= cutoff`` 的全部宏观日线（收盘价 × 冲击）。"""
    future = (raw.select(available_ts_expr(22).alias("_a"))["_a"] >= cutoff).to_numpy()
    factor = np.ones(raw.height)
    factor[future] = np.exp(rng.normal(0.0, 0.05, int(future.sum())))
    return raw.with_columns(pl.col("close") * factor)


def assert_same_state(left: dict, right: dict) -> None:
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def assert_states_differ(left: dict, right: dict) -> None:
    assert any(not torch.equal(left[key], right[key]) for key in left)


def without_timing(history: list[dict]) -> list[dict]:
    """训练历史去掉墙钟耗时（每一步的损失、验证 RankIC、学习率都保留）。"""
    return [{key: value for key, value in record.items() if key != "seconds"} for record in history]


def assert_predictions_same(left: pl.DataFrame, right: pl.DataFrame) -> None:
    """``cutoff`` 之前的样本外预测逐元素一致：预测 ``(timestamp, symbol, score, sigma_vol)`` 只依赖 cutoff 之前的数据；
    收益列 ``fwd_ret / funding_hold / exec_ok`` 要用到 t + 25h 的平仓 K 线，只在平仓 K 线严格早于 cutoff 的行上比较。"""
    before = pl.col("timestamp") < CUTOFF
    keys = ["timestamp", "symbol", "score", "sigma_vol"]
    assert_frame_equal(left.filter(before).select(keys), right.filter(before).select(keys), check_exact=True)
    settled = pl.col("timestamp") + pl.duration(hours=LABEL.horizon_hours) < CUTOFF
    if left.filter(settled).height:  # 标签区间已经结清的行：收益列也逐元素一致
        assert_frame_equal(left.filter(settled), right.filter(settled), check_exact=True)


def train(params, dataset: PanelDataset, fold, dev) -> tuple[dict, np.ndarray]:
    """一折的完整训练（不落盘）+ 在 offset=0 的 24H 截面上打分。"""
    split = dataset.fold_split(fold)
    return p3.train_fold(params, dataset, split, fold, np.intersect1d(split.test, dataset.sections_at(0, MAIN_HORIZON)), dev)


@pytest.fixture(scope="module")
def base() -> SimpleNamespace:
    panel = make_synthetic_panel(n_symbols=N_SYMBOLS, n_hours=24 * N_DAYS, seed=3)
    macro_params = MacroParams(file=Path("unused.parquet"), start=date(2023, 9, 3), end=date(2024, 6, 30))
    macro_raw = make_synthetic_macro(macro_params, seed=1)
    params = p3.load_phase3_params(tiny_config(), run_id="gate")
    return SimpleNamespace(
        panel=panel,
        macro_params=macro_params,
        macro_raw=macro_raw,
        macro_daily=add_macro_states(macro_raw, macro_params),
        dataset=build(panel, add_macro_states(macro_raw, macro_params)),
        params=params,
        dev=setup_runtime("cpu", 0),
    )


def tampered_world(base: SimpleNamespace, cutoff: datetime, seed: int) -> tuple[PanelDataset, pl.DataFrame, pl.DataFrame]:
    """行情与宏观日线都从 ``cutoff`` 起被随机篡改的数据集。"""
    rng = np.random.default_rng(seed)
    panel = tamper_panel(base.panel, cutoff, rng)
    macro_daily = add_macro_states(tamper_macro(base.macro_raw, cutoff, rng), base.macro_params)
    return build(panel, macro_daily), panel, macro_daily


def assert_prefix_identical(left: PanelDataset, right: PanelDataset, cutoff: datetime) -> None:
    """``cutoff`` 之前的截面：成员、输入序列张量、宏观状态逐位一致；标签用到的最后一根 K 线（t + 73h）严格早于 ``cutoff`` 的
    成员，目标与收益列逐位一致。"""
    stamps = stamps_of(left)
    before = np.flatnonzero(np.array([stamp < cutoff for stamp in stamps]))
    assert before.size > 400 and stamps_of(right)[: before.size] == stamps[: before.size]
    whole_left, whole_right = left.gather(before), right.gather(before)
    assert whole_left["x"].shape == whole_right["x"].shape
    for name in ("x", "mask", "macro"):
        np.testing.assert_array_equal(whole_left[name], whole_right[name], err_msg=name)  # 误差为 0
    settled = np.flatnonzero(np.array([stamp + SETTLED < cutoff for stamp in stamps]))
    members_left, members_right = left.flat_members(settled), right.flat_members(settled)
    assert np.array_equal(members_left, members_right)
    for name in ("mem_targets", "mem_valid", "mem_net_return", "mem_outcome"):
        np.testing.assert_array_equal(getattr(left, name)[members_left], getattr(right, name)[members_right], err_msg=name)


# --------------------------------------------------------------------------------------
# 1. 输入张量
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("cutoff", CUTOFFS, ids=[stamp.isoformat() for stamp in CUTOFFS])
def test_inputs_before_the_cutoff_are_bitwise_identical(base, cutoff):
    tampered, _, _ = tampered_world(base, cutoff, seed=11)
    assert_prefix_identical(base.dataset, tampered, cutoff)
    # 正向对照：cutoff 之后的输入确实被改动
    stamps = stamps_of(base.dataset)
    after = np.flatnonzero(np.array([stamp >= cutoff for stamp in stamps]))[:200]
    assert after.size > 100
    assert not np.array_equal(base.dataset.gather(after)["x"], tampered.gather(after)["x"])


def test_training_is_bitwise_reproducible_on_identical_data(base):
    """闸门的前提：同一份数据、同一个种子，两次训练逐位相同（否则“篡改前后一致”无从谈起）。"""
    fold = base.dataset.folds[0]
    first = train(base.params, base.dataset, fold, base.dev)
    second = train(base.params, base.dataset, fold, base.dev)
    assert_same_state(first[0]["model_state"], second[0]["model_state"])
    assert without_timing(first[0]["train_history"]) == without_timing(second[0]["train_history"])
    np.testing.assert_array_equal(first[1], second[1])


def test_prefix_invariance(base):
    """只给 ``cutoff`` 及之前的行情与宏观日线，此前的一切中间量必须与全量计算逐位相同（没有任何全历史统计量）。"""
    panel = base.panel.filter(pl.col("timestamp") <= CUTOFF)
    macro_daily = base.macro_daily.filter(pl.col("date") < CUTOFF.date())  # 当天的日线要到 22:00 才可见
    truncated = build(panel, macro_daily, eval_end=CUTOFF)
    stamps = stamps_of(base.dataset)
    settled = np.flatnonzero(np.array([stamp + SETTLED < CUTOFF for stamp in stamps]))
    assert settled.size > 500 and stamps_of(truncated)[: settled.size] == stamps[: settled.size]
    whole_left, whole_right = base.dataset.gather(settled), truncated.gather(settled)
    assert whole_left["x"].shape == whole_right["x"].shape
    for name in ("x", "mask", "macro", "targets", "valid"):
        np.testing.assert_array_equal(whole_left[name], whole_right[name], err_msg=name)
    members_left, members_right = base.dataset.flat_members(settled), truncated.flat_members(settled)
    assert np.array_equal(members_left, members_right)
    for name in ("mem_targets", "mem_valid", "mem_net_return", "mem_outcome"):
        np.testing.assert_array_equal(getattr(base.dataset, name)[members_left], getattr(truncated, name)[members_right], err_msg=name)


# --------------------------------------------------------------------------------------
# 2. 训练折产出的权重与样本外预测（规格书指定的断言）
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("pretrain", [False, True])
def test_folds_trained_before_the_cutoff_reproduce_weights_and_predictions(base, pretrain):
    params = replace(base.params, pretrain=replace(base.params.pretrain, enabled=pretrain))
    tampered, _, _ = tampered_world(base, CUTOFF, seed=11)
    control, compared = 0, 0
    for fold in base.dataset.folds:
        left, right = train(params, base.dataset, fold, base.dev), train(params, tampered, fold, base.dev)
        if fold.test_start > CUTOFF:  # 正向对照：训练窗越过 cutoff 的折，权重被改动
            control += 1
            assert_states_differ(left[0]["model_state"], right[0]["model_state"])
            continue
        assert_same_state(left[0]["model_state"], right[0]["model_state"])  # 权重逐元素一致
        assert without_timing(left[0]["train_history"]) == without_timing(right[0]["train_history"])
        assert left[0]["valid_rank_ic"] == right[0]["valid_rank_ic"] and left[0]["best_epoch"] == right[0]["best_epoch"]
        if pretrain:  # Stage 1 的采样池同样落在 cutoff 之前：预训练出的编码器逐位相同
            assert_same_state(left[0]["pretrain_state"], right[0]["pretrain_state"])
            assert without_timing(left[0]["pretrain_history"]) == without_timing(right[0]["pretrain_history"])
        else:
            assert left[0]["pretrain_state"] is None and right[0]["pretrain_state"] is None
        # 样本外：cutoff 之前的截面逐元素一致；之后的截面被改动
        sections = np.intersect1d(base.dataset.fold_split(fold).test, base.dataset.sections_at(0, MAIN_HORIZON))
        stamps = np.array(stamps_of(base.dataset))[sections]
        before = np.repeat(stamps < CUTOFF, np.diff(base.dataset.sec_ptr)[sections])
        assert np.isfinite(left[1]).all() and np.isfinite(right[1]).all()
        np.testing.assert_array_equal(left[1][before], right[1][before])
        compared += int(before.sum())
        if (~before).any():  # cutoff 之后的样本外预测被改动
            assert (left[1][~before] != right[1][~before]).mean() > 0.5
    assert control == 2 and compared > 500  # 4 折里 2 折越过 cutoff；2 折安全的折在 cutoff 之前留下了五百多行样本外预测


def test_macro_tampering_from_the_cutoff_leaves_earlier_states_and_safe_folds_untouched(base):
    tampered = build(base.panel, add_macro_states(tamper_macro(base.macro_raw, CUTOFF, np.random.default_rng(5)), base.macro_params))
    stamps = np.array(stamps_of(base.dataset))
    before = stamps < CUTOFF
    np.testing.assert_array_equal(base.dataset.macro[before], tampered.macro[before])  # cutoff 之前的宏观状态误差为 0
    np.testing.assert_array_equal(
        base.dataset.gather(np.flatnonzero(before))["x"], tampered.gather(np.flatnonzero(before))["x"]
    )
    assert not np.array_equal(base.dataset.macro[~before], tampered.macro[~before])  # 之后的宏观状态变了
    for fold in base.dataset.folds:
        left, right = train(base.params, base.dataset, fold, base.dev), train(base.params, tampered, fold, base.dev)
        if fold.test_start <= CUTOFF:
            assert_same_state(left[0]["model_state"], right[0]["model_state"])
        else:  # 正向对照：宏观状态经 FiLM 进入模型，训练窗越过 cutoff 的折权重被改动
            assert_states_differ(left[0]["model_state"], right[0]["model_state"])


def test_a_trading_day_bar_is_invisible_inside_the_dataset_until_22_utc(base):
    day = date(2024, 3, 13)  # 周三；前一个交易日是 3-12
    evening = dt.datetime(2024, 3, 13, 22, tzinfo=UTC)
    factor = pl.when(pl.col("date") == day).then(1.5).otherwise(1.0)
    tampered = build(base.panel, add_macro_states(base.macro_raw.with_columns(pl.col("close") * factor), base.macro_params))
    index = {stamp: i for i, stamp in enumerate(stamps_of(base.dataset))}
    morning, last_hour, close = (index[stamp] for stamp in (dt.datetime(2024, 3, 13, 0, tzinfo=UTC), dt.datetime(2024, 3, 13, 20, tzinfo=UTC), evening))
    assert morning < last_hour < close
    before = np.arange(base.dataset.n_sections) < close
    np.testing.assert_array_equal(base.dataset.macro[before], tampered.macro[before])  # 当天 0:00 ~ 20:00 都还是前一交易日的状态
    assert not np.array_equal(base.dataset.macro[close], tampered.macro[close])  # 22:00 起才看得到当天的日线
    same = np.array([morning, last_hour])
    np.testing.assert_array_equal(base.dataset.gather(same)["x"], tampered.gather(same)["x"])  # 行情没动：输入序列不变


# --------------------------------------------------------------------------------------
# 3. 贯穿 run_phase3 的端到端核对
# --------------------------------------------------------------------------------------
def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def test_the_whole_pipeline_matches_before_the_cutoff(tmp_path, base):
    """行情与宏观日线从 cutoff 起被篡改后重跑全流程：cutoff 之前的检查点、样本外预测、组合权重与账本逐元素一致。"""
    cfg = tiny_config()
    cfg["phase3"]["pretrain"]["enabled"] = True
    _, panel, macro_daily = tampered_world(base, CUTOFF, seed=23)
    outputs = {}
    for name, frame, macro in (("base", base.panel, base.macro_daily), ("tampered", panel, macro_daily)):
        root = tmp_path / name
        p3.run_phase3(redirected(cfg, root), device="cpu", run_id="gate", panel=frame, macro_daily=macro)
        outputs[name] = root / "outputs" / "gate"
    left, right = outputs["base"], outputs["tampered"]
    folds = base.dataset.folds
    safe = [fold.index for fold in folds if fold.test_start <= CUTOFF]
    stale = [fold.index for fold in folds if fold.test_start > CUTOFF]
    assert len(safe) == 2 and len(stale) == 2
    for i in safe:
        a, b = (load(folder / "checkpoints" / f"fold_{i:02d}.pt") for folder in (left, right))
        assert_same_state(a["model_state"], b["model_state"])  # 每折的最优权重逐位相同
        assert without_timing(a["train_history"]) == without_timing(b["train_history"]) and a["valid_rank_ic"] == b["valid_rank_ic"]
        a, b = (load(folder / "checkpoints" / f"fold_{i:02d}_pretrain.pt") for folder in (left, right))
        assert_same_state(a["encoder_state"], b["encoder_state"])  # Stage 1 预训练出的编码器逐位相同
    for i in stale:  # 正向对照
        assert_states_differ(
            load(left / "checkpoints" / f"fold_{i:02d}.pt")["model_state"], load(right / "checkpoints" / f"fold_{i:02d}.pt")["model_state"]
        )
    for i in range(len(folds)):
        a = pl.read_parquet(left / "fold_oos" / f"oos_fold_{i:02d}.parquet").sort("timestamp", "symbol")
        b = pl.read_parquet(right / "fold_oos" / f"oos_fold_{i:02d}.parquet").sort("timestamp", "symbol")
        assert_predictions_same(a, b)
        after = pl.col("timestamp") >= CUTOFF
        if a.filter(after).height:  # 正向对照：cutoff 之后的样本外预测被改动
            assert (a.filter(after)["score"] != b.filter(after)["score"]).mean() > 0.5
    predictions = [pl.read_parquet(folder / "offset_0" / "oos_predictions.parquet") for folder in (left, right)]
    assert_predictions_same(*predictions)
    settled = pl.col("timestamp") + pl.duration(hours=LABEL.horizon_hours) < CUTOFF
    assert predictions[0].filter(settled).height > 100  # offset=0 上有大量已经结清的样本外行参与了比较
    for name in ("portfolio_weights.csv", "rank_scores.csv"):  # 只依赖 cutoff 及之前的分数
        a, b = (pl.read_csv(folder / "offset_0" / name, try_parse_dates=True).sort("timestamp", "symbol") for folder in (left, right))
        assert a.filter(pl.col("timestamp") < CUTOFF).height > 100
        assert_frame_equal(a.filter(pl.col("timestamp") < CUTOFF), b.filter(pl.col("timestamp") < CUTOFF), check_exact=True)
    # 账本与净值：信号时刻 t 的一期收益要用到 t + 25h 的平仓 K 线，所以只核对平仓 K 线严格早于 cutoff 的期
    settled = pl.col("timestamp") + pl.duration(hours=LABEL.horizon_hours) < CUTOFF
    for name in ("ledger.csv", "nav.csv"):
        a = pl.read_csv(left / "offset_0" / name, try_parse_dates=True).sort("timestamp")
        b = pl.read_csv(right / "offset_0" / name, try_parse_dates=True).sort("timestamp")
        assert a.filter(settled).height > 20
        assert_frame_equal(a.filter(settled), b.filter(settled), check_exact=True)
