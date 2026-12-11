"""阶段三 v2 的单测（docs/PHASE3_V2_SPEC.md 第 4 节第 1 点）。

覆盖规格书点名的各项：

* ``vol_scaled_net`` 目标：非对称截断 [−5, +10]、零前视、缺失值处理；
* ``portfolio_pnl`` 损失：数值稳定性、微批次梯度累积与整批计算严格等价（rtol=1e-5）、下行惩罚的非对称性、反向传播无 NaN / Inf；
* ``ls_net_sharpe`` 验证早停指标的计算与“按它选最优轮”；
* ``short_max_vol_rank`` 与 ``short_rank_skip``：严格因果、多空无重叠、空头不足 k 个时的权重封顶、默认关闭时与 v1 逻辑逐字节一致；
* ``funding_last`` 在阶段三管线里的接线与防泄露（篡改 t 之后的资金费率不改变 t 时刻的权重）；
* ``--reuse-predictions``、指纹、三份锁定配置与冒烟。

期望值全部用独立的 Python / numpy 算术从公式手工推出，不借助被测实现。全程只用合成面板，缩小尺寸的模型在 CPU 上跑。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from polars.testing import assert_frame_equal
from rich.console import Console

import src.dl.train as tr
import src.phase3 as p3
from src.config import REPO_ROOT, UTC, load_config
from src.data.macro import MacroParams, add_macro_states, make_synthetic_macro
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.dl.dataset import (
    MAIN_HORIZON,
    TARGET_TRANSFORMS,
    VOL_SCALED_CLIP,
    PanelDataset,
    SampleParams,
    SplitParams,
    add_return_labels,
    add_vol_scaled_labels,
)
from src.dl.losses import (
    LOSS_MODES,
    NET_HUBER_WEIGHT,
    LossParams,
    ic_usable,
    loss_normalizers,
    loss_terms,
    neg_pearson_ic,
    normalize_terms,
    portfolio_pnl_loss,
)
from src.dl.model import HEADS, MAIN_HEAD, ModelParams, STFModel
from src.dl.train import (
    LS_K,
    VAL_METRICS,
    TrainParams,
    fit_fold,
    long_short_returns,
    ls_net_sharpe,
    setup_runtime,
    validation_metrics,
    validation_rank_ic,
)
from src.judge import backtester as bt
from src.judge import labels as lb
from src.judge import portfolio as pf
from src.judge import universe as un

H1 = timedelta(hours=1)
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
CPU = torch.device("cpu")
N_SYMBOLS, N_DAYS, SEQ_LEN = 24, 160, 32
UNIVERSE = un.UniverseParams(top_n=20)
LABEL = lb.LabelParams(hold_hours=MAIN_HORIZON, target_mode="net_funding")
SPLIT = SplitParams(train_months=2, max_train_months=3, test_months=1, step_months=1, embargo_hours=72)
TINY = dict(patch_len=8, stride=4, d_model=32, n_heads=4, dim_ff=32, dropout=0.0, n_temporal_layers=1, n_xs_layers=1, film_hidden=16)
PNL = LossParams(mode="portfolio_pnl", net_huber_weight=0.25)  # P3.5-Run2 的损失参数（其余取规格书的缺省值）
SCORE_EPS = 1e-6  # 组合权重里标准化分数的平滑项：分母 sqrt(σ² + SCORE_EPS²)（docs/PHASE3_V2_SPEC.md 1.2）
MAIN_WEIGHT = "heads.pred_net_24h.weight"
V2_CONFIGS = ("p35_stf_volscaled", "p35_stf_pnl_loss", "p35_stf_pnl_guarded")
RUN_FILES = {"summary.md", "summary.json", "config_snapshot.yaml", "folds.csv", "checkpoints", "fold_oos"}
METRIC_KEYS = (  # 逐项比较两次评估时用这些指标
    "sharpe", "ann_return", "max_drawdown", "sum_funding_ret", "sum_cost_ret", "daily_turnover", "total_return", "net_rank_ic",
    "mean_rank_ic", "price_only", "after_funding", "legs", "n_no_rebalance",
)


def tiny(**overrides) -> ModelParams:
    return ModelParams(seq_len=SEQ_LEN, **{**TINY, **overrides})


def train_params(**overrides) -> TrainParams:
    return TrainParams(
        **{"max_epochs": 2, "patience": 2, "micro_batch_size": 8, "grad_accum_steps": 2, "lr": 3e-3, "amp_dtype": "fp32", **overrides}
    )


def set_path(cfg: dict, path: str, value) -> None:
    *parents, last = path.split(".")
    node = cfg
    for key in parents:
        node = node[key]
    node[last] = value


def tiny_config(root: Path, **overrides) -> dict:
    """v1 配置（p3_stf_s2_only.yaml）的缩小版，产物目录指到临时目录；``overrides`` 按点号路径写入 v2 的开关。"""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "p3_stf_s2_only.yaml"))
    cfg["run"].update(output_dir=str(root / "outputs"), reports_dir=str(root / "reports"))
    cfg["data"].update(start="2024-01-01", eval_start="2024-01-01", end="2024-06-10")
    cfg["judge"]["universe"]["top_n"] = N_SYMBOLS
    cfg["phase3"].update(seq_len=SEQ_LEN, n_symbols_max=N_SYMBOLS, offsets=[0], model=dict(TINY))
    cfg["phase3"]["splitter"].update(train_months=2, max_train_months=3, test_months=1, step_months=1)
    cfg["phase3"]["train"].update(max_epochs=2, patience=2, micro_batch_size=8, grad_accum_steps=2, lr=3e-3, amp_dtype="fp32")
    cfg["phase3"]["pretrain"].update(enabled=False, epochs=1, stride_hours=24)
    for path, value in overrides.items():
        set_path(cfg, path, value)
    return cfg


def stamps_of(dataset: PanelDataset) -> list[dt.datetime]:
    return dataset.section_frame()["timestamp"].to_list()


def build_dataset(panel: pl.DataFrame, macro_daily: pl.DataFrame, **sample) -> PanelDataset:
    start, last = panel["timestamp"].min(), panel["timestamp"].max()
    return PanelDataset.build(
        panel,
        universe=UNIVERSE,
        label=LABEL,
        macro_daily=macro_daily,
        seq_len=SEQ_LEN,
        split=SPLIT,
        sample=SampleParams(train_stride_hours=2, **sample),
        aux_horizons=(8, 72),
        btc_symbol=BTC_SYMBOL,
        eval_start=start,
        eval_end=last - timedelta(hours=LABEL.horizon_hours),
    )


def run_tiny(root: Path, world: SimpleNamespace, run_id: str, *, panel: pl.DataFrame | None = None, overrides: dict | None = None, **options) -> dict:
    """缩小配置的一次端到端运行（v1 的默认设置，除非在 ``overrides`` 里给出 v2 的开关）。"""
    return p3.run_phase3(
        tiny_config(root, **(overrides or {})), device="cpu", run_id=run_id, panel=panel if panel is not None else world.panel,
        macro_daily=world.macro_daily, console=Console(quiet=True), **options,
    )


def fake_training(monkeypatch) -> list[int]:
    """把训练换成确定性的假分数（每折一个种子，与行情无关）：只核对组合层接线的用例不必每次都训练。"""
    calls: list[int] = []

    def fake(params, dataset, split, fold, test_sections, dev, *, con=None):
        calls.append(fold.index)
        flat = dataset.flat_members(test_sections)
        info = {
            "pretrain_epochs": 0, "pretrain_last_loss": None, "pretrain_n_windows": 0, "pretrain_state": None, "pretrain_history": None,
            "peak_vram_mib": 0.0, "best_epoch": 1, "epochs_run": 1, "valid_rank_ic": 0.0, "valid_metric": 0.0,
            "train_history": [], "model_state": {},
        }
        return info, np.random.default_rng(1000 + fold.index).normal(0.0, 1.0, flat.size)

    monkeypatch.setattr(p3, "train_fold", fake)
    return calls


def metrics_of(summary: dict, offset: int = 0) -> dict:
    return summary["results"][f"offset_{offset}"]["metrics"]


def fold_rows(summary: dict, offset: int = 0) -> list[dict]:
    return [{key: value for key, value in row.items() if key != "resumed"} for row in summary["results"][f"offset_{offset}"]["folds"]]


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成面板 + 两套数据集：v1 的 RankNorm 目标与 v2 的 vol_scaled_net 目标（其余完全相同）。"""
    panel = make_synthetic_panel(n_symbols=N_SYMBOLS, n_hours=24 * N_DAYS, seed=3)
    start, last = panel["timestamp"].min(), panel["timestamp"].max()
    macro_params = MacroParams(file=Path("unused.parquet"), start=(start - timedelta(days=130)).date(), end=last.date())
    macro_daily = add_macro_states(make_synthetic_macro(macro_params, seed=1), macro_params)
    history = lb.add_volatility_scale(un.add_symbol_history(panel.sort(["symbol", "timestamp"]), UNIVERSE), LABEL)
    return SimpleNamespace(
        panel=panel,
        macro_params=macro_params,
        macro_daily=macro_daily,
        history=history,
        start=start,
        ranked=build_dataset(panel, macro_daily),
        scaled=build_dataset(panel, macro_daily, target_transform="vol_scaled_net"),
    )


# --------------------------------------------------------------------------------------
# 1. vol_scaled_net：非对称波动率缩放净收益目标
# --------------------------------------------------------------------------------------
def manual_vol_scaled(ret: np.ndarray, sigma: np.ndarray, tradable: np.ndarray, hold: int, eps: float) -> np.ndarray:
    """独立算术（一次一个截面）：有效样本上算中位数，再除以 max(σ, eps)·√h 并截断；无效样本为 nan。"""
    ret, sigma = np.asarray(ret, dtype=float), np.asarray(sigma, dtype=float)
    ok = tradable & np.isfinite(ret) & np.isfinite(sigma) & (sigma >= 0)
    out = np.full(ret.size, np.nan)
    if ok.any():
        z = (ret[ok] - np.median(ret[ok])) / (np.maximum(sigma[ok], eps) * math.sqrt(hold))
        out[ok] = np.clip(z, VOL_SCALED_CLIP[0], VOL_SCALED_CLIP[1])
    return out


def label_frame(rows: list[tuple[dt.datetime, str, float | None, float | None, bool]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        orient="row",
        schema={
            "timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "net_fwd_ret": pl.Float64,
            "sigma_vol": pl.Float64, "tradable": pl.Boolean,
        },
    )


def test_vol_scaled_labels_match_the_manual_formula():
    rng = np.random.default_rng(0)
    rows = []
    stamps = [T0 + i * 24 * H1 for i in range(4)]
    for ts in stamps:
        for j in range(12):
            rows.append((ts, f"S{j:02d}/USDT:USDT", float(rng.normal(0.0, 0.4)), float(rng.uniform(1e-4, 0.08)), True))
    rows[3] = (rows[3][0], rows[3][1], 0.03, 1e-9, True)  # σ 小于 eps：分母取 eps
    rows[7] = (rows[7][0], rows[7][1], 0.0, 0.02, True)
    frame = label_frame(rows)
    for hold in (8, 24, 72):
        got = add_vol_scaled_labels(frame, replace(LABEL, hold_hours=hold), ret_col="net_fwd_ret")
        assert got.columns == [*frame.columns, "label"] and got.height == frame.height
        for ts in stamps:
            part = got.filter(pl.col("timestamp") == ts)
            expected = manual_vol_scaled(
                part["net_fwd_ret"].to_numpy(), part["sigma_vol"].to_numpy(), part["tradable"].to_numpy(), hold, LABEL.eps
            )
            np.testing.assert_allclose(part["label"].to_numpy(), expected, rtol=0, atol=1e-15)
            assert part["label"].is_not_null().all()
    # 持有期进入分母的 √h：同一笔收益、同一个 σ，24H 的目标是 8H 的 √(8/24) 倍（都没有撞到截断）
    eight = add_vol_scaled_labels(frame, replace(LABEL, hold_hours=8), ret_col="net_fwd_ret")["label"].to_numpy()
    day = add_vol_scaled_labels(frame, LABEL, ret_col="net_fwd_ret")["label"].to_numpy()
    inside = (np.abs(eight) < 5.0) & (eight * math.sqrt(8 / 24) < 10.0)  # 两个持有期都没有撞到截断的样本
    assert inside.sum() > 20
    np.testing.assert_allclose(day[inside], (eight * math.sqrt(8 / 24))[inside], rtol=1e-12, atol=1e-15)
    assert_frame_equal(
        add_return_labels(frame, LABEL, ret_col="net_fwd_ret", transform="vol_scaled_net"),
        add_vol_scaled_labels(frame, LABEL, ret_col="net_fwd_ret"),
        check_exact=True,
    )


def test_clipping_is_asymmetric_at_minus_five_and_plus_ten():
    # 12 个有效样本的收益关于 0 对称 → 截面中位数为 0；σ = 0.01、持有期 24H → 分母 0.01·√24 ≈ 0.049
    scale = 0.01 * math.sqrt(24)
    rets = [-0.5, -0.2, -0.1, -0.05, -0.01, -0.001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5]
    rows = [(T0, f"S{j:02d}/USDT:USDT", r, 0.01, True) for j, r in enumerate(rets)]
    labeled = add_vol_scaled_labels(label_frame(rows), LABEL, ret_col="net_fwd_ret").sort("symbol")
    got = labeled["label"].to_list()
    assert VOL_SCALED_CLIP == (-5.0, 10.0)
    assert got[0] == VOL_SCALED_CLIP[0] and got[-1] == VOL_SCALED_CLIP[1]  # ∓0.5 → z ≈ ∓10.2：左端截到 −5，右端截到 +10
    assert got[1] == pytest.approx(-0.2 / scale, abs=1e-12) and got[-2] == pytest.approx(0.2 / scale, abs=1e-12)  # z ≈ ∓4.1 原样保留
    assert got[2] == pytest.approx(-0.1 / scale, abs=1e-12) and got[-3] == pytest.approx(0.1 / scale, abs=1e-12)
    assert got[5] == pytest.approx(-0.001 / scale, abs=1e-15) and got[6] == pytest.approx(0.001 / scale, abs=1e-15)  # 关于 0 对称
    values = labeled["label"]
    assert values.max() == VOL_SCALED_CLIP[1] and values.min() == VOL_SCALED_CLIP[0]
    assert (values > 5.0).sum() == 1 and (values < -5.0).sum() == 0  # 右侧保留到 +10 的空间，左侧只到 −5


def test_missing_values_stay_null_and_never_enter_the_median():
    good = [(T0, f"S{j:02d}/USDT:USDT", 0.01 * j, 0.02, True) for j in range(10)]
    broken = [  # 收益缺失 / 无穷、σ 缺失 / 为负 / 无穷、不可交易：目标一律为 null
        (T0, "B0/USDT:USDT", None, 0.02, True),
        (T0, "B1/USDT:USDT", float("inf"), 0.02, True),
        (T0, "B2/USDT:USDT", 7.0, None, True),
        (T0, "B3/USDT:USDT", 7.0, -0.01, True),
        (T0, "B4/USDT:USDT", 7.0, float("nan"), True),
        (T0, "B5/USDT:USDT", 7.0, 0.02, False),
    ]
    labeled = add_vol_scaled_labels(label_frame([*good, *broken]), LABEL, ret_col="net_fwd_ret")
    assert labeled.filter(pl.col("symbol").str.starts_with("B"))["label"].is_null().all()  # 缺失 → null（不参与训练）
    clean = add_vol_scaled_labels(label_frame(good), LABEL, ret_col="net_fwd_ret")
    assert clean["label"].is_not_null().all()
    # 带极端值的无效样本不进中位数：有效样本的目标与“根本没有这些行”时逐位相同
    assert_frame_equal(labeled.filter(pl.col("symbol").str.starts_with("S")).sort("symbol"), clean.sort("symbol"), check_exact=True)
    with pytest.raises(ValueError, match="截断区间"):
        add_vol_scaled_labels(label_frame(good), LABEL, ret_col="net_fwd_ret", clip=(5.0, -5.0))


def test_vol_scaled_dataset_targets_come_from_the_judge_columns(world):
    """数据集里的三个收益头 = clip((net_fwd_ret − 截面中位数) / (max(σ, eps)·√h))；两个辅助头与 RankNorm 数据集逐位相同。"""
    dataset, reference, history = world.scaled, world.ranked, world.history
    assert dataset.sample.target_transform == "vol_scaled_net" and dataset.describe()["target_transform"] == "vol_scaled_net"
    assert np.array_equal(dataset.mem_valid, reference.mem_valid)  # 有效集相同：两种变换只在同一批样本上定义
    np.testing.assert_array_equal(dataset.mem_targets[:, 3:], reference.mem_targets[:, 3:], err_msg="vol / fund 辅助头仍是 RankNorm")
    assert np.isnan(dataset.mem_targets[~dataset.mem_valid]).all() and dataset.mem_valid.any() and (~dataset.mem_valid).any()
    low, high = VOL_SCALED_CLIP
    values = dataset.mem_targets[dataset.mem_valid, :3]
    assert values.min() >= low and values.max() <= high
    assert not np.allclose(values, reference.mem_targets[reference.mem_valid, :3])  # 与 RankNorm 标签不是同一个东西
    stamps = stamps_of(dataset)
    chosen = sorted({*np.linspace(5, dataset.n_sections - 60, 8).astype(int).tolist(), dataset.n_sections // 2, dataset.n_sections - 1})
    for s in chosen:
        flat = dataset.flat_members(np.array([s]))
        symbols = dataset.symbol_names[dataset.mem_symbol_id[flat]].tolist()
        price, funding, sigma = dataset.mem_outcome[flat].T
        ones, valid = np.ones(len(symbols), dtype=bool), dataset.mem_valid[flat]
        expected = manual_vol_scaled(price - np.nan_to_num(funding), sigma, ones, MAIN_HORIZON, LABEL.eps)
        np.testing.assert_allclose(dataset.mem_targets[flat, 0][valid], expected[valid], rtol=1e-6, atol=1e-12)
        # 8H / 72H 两个头：直接用裁判层的执行收益与持仓期资金费率算
        grid = un.add_universe_mask(history.filter(pl.col("timestamp") == stamps[s]), history, UNIVERSE)
        order = grid["symbol"].to_list()
        assert symbols == sorted(grid.filter(pl.col("tradable"))["symbol"].to_list())
        for column, hold in ((1, 8), (2, 72)):
            net_h = lb.add_forward_returns(grid, history, replace(LABEL, hold_hours=hold))["net_fwd_ret"].to_numpy()
            net_h = net_h[[order.index(symbol) for symbol in symbols]]
            expected = manual_vol_scaled(net_h, sigma, ones, hold, LABEL.eps)
            np.testing.assert_allclose(dataset.mem_targets[flat, column][valid], expected[valid], rtol=1e-6, atol=1e-12)


def test_vol_scaled_targets_before_a_cutoff_ignore_the_tampered_future(world):
    """零前视：随机篡改 cutoff 及之后的全部行情，标签区间右端（t + 73h）严格早于 cutoff 的成员，目标与收益列逐位不变。"""
    cutoff = dt.datetime(2024, 4, 1, 1, tzinfo=UTC)
    rng = np.random.default_rng(11)
    future = (world.panel["timestamp"] >= cutoff).to_numpy()
    n_future = int(future.sum())
    funding = world.panel["funding_rate"].to_numpy().copy()
    funding[future] = rng.uniform(-0.003, 0.003, n_future)

    def shocked(sigma: float) -> np.ndarray:
        factor = np.ones(world.panel.height)
        factor[future] = np.exp(rng.normal(0.0, sigma, n_future))
        return factor

    tampered = world.panel.with_columns(
        [(pl.col(col) * pl.Series(shocked(0.5))).alias(col) for col in ("open", "high", "low", "close", "mark_close")]
        + [pl.Series("funding_rate", funding, dtype=pl.Float64)]
    )
    other = build_dataset(tampered, world.macro_daily, target_transform="vol_scaled_net")
    stamps = np.array(stamps_of(world.scaled))
    settled = np.flatnonzero(np.array([stamp + 73 * H1 < cutoff for stamp in stamps]))
    assert settled.size > 400
    left, right = world.scaled.flat_members(settled), other.flat_members(settled)
    assert np.array_equal(left, right)
    for name in ("mem_targets", "mem_valid", "mem_net_return", "mem_outcome"):
        np.testing.assert_array_equal(getattr(world.scaled, name)[left], getattr(other, name)[right], err_msg=name)
    whole_left, whole_right = world.scaled.gather(settled), other.gather(settled)
    for name in ("x", "mask", "macro", "net_ret_24h"):  # 截止时刻之前的输入序列与净收益（误差为 0）
        np.testing.assert_array_equal(whole_left[name], whole_right[name], err_msg=name)
    after = np.flatnonzero(np.array([stamp >= cutoff for stamp in stamps]))[:200]
    assert not np.array_equal(world.scaled.gather(after)["x"], other.gather(after)["x"])  # 正向对照：之后的输入确实变了
    crossing = np.flatnonzero(np.array([cutoff - 73 * H1 < stamp < cutoff for stamp in stamps]))
    left, right = world.scaled.flat_members(crossing), other.flat_members(crossing)
    assert not np.array_equal(world.scaled.mem_targets[left], other.mem_targets[right])  # 标签区间越过 cutoff 的目标被改动


def test_gather_returns_the_raw_net_return_zeroed_outside_valid_members(world):
    for dataset in (world.ranked, world.scaled):
        sections = np.array([3, 40, 41, 120, dataset.n_sections - 5])
        raw = dataset.gather(sections)
        net = raw["net_ret_24h"]
        assert net.shape == raw["valid"].shape and net.dtype == np.float32 and np.isfinite(net).all()
        for row, s in enumerate(sections):
            flat = dataset.flat_members(np.array([s]))
            n = len(flat)
            assert not net[row, n:].any()  # 填充位为 0
            valid = dataset.mem_valid[flat]
            np.testing.assert_array_equal(net[row, :n][valid], dataset.mem_net_return[flat][valid].astype(np.float32))
            assert not net[row, :n][~valid].any()  # 目标缺失的成员：净收益记 0，不进入损失
        assert set(raw) == {"x", "mask", "targets", "valid", "macro", "net_ret_24h"}


def test_invalid_transforms_are_rejected():
    assert TARGET_TRANSFORMS == ("rank_norm", "vol_scaled_net") and SampleParams().target_transform == "rank_norm"
    with pytest.raises(ValueError, match="target_transform"):
        SampleParams(target_transform="rank_gauss")
    with pytest.raises(ValueError, match="target_transform"):
        add_return_labels(label_frame([]), LABEL, ret_col="net_fwd_ret", transform="winsor")


# --------------------------------------------------------------------------------------
# 2. portfolio_pnl：可微组合净收益 + 非对称下行惩罚
# --------------------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def manual_pnl_loss(scores: np.ndarray, returns: np.ndarray, valid: np.ndarray, params: LossParams) -> np.ndarray:
    """独立算术：逐截面的标准化分数 → 两个 Softmax → Dollar-Neutral 权重 → 组合收益 → 效用损失。"""
    out = np.zeros(scores.shape[0])
    for b in range(scores.shape[0]):
        keep = valid[b]
        if keep.sum() < 2:
            continue  # 有效币不足 2 个的截面记 0
        score = np.where(keep, scores[b], 0.0).astype(np.float64)
        z = (score - score[keep].mean()) / np.sqrt(score[keep].std() ** 2 + SCORE_EPS**2)  # 总体标准差，只在有效币上算
        long_w = softmax(np.where(keep, z / params.pnl_tau, -np.inf))
        short_w = softmax(np.where(keep, -z / params.pnl_tau, -np.inf))
        weights = 0.5 * long_w - 0.5 * short_w
        pnl = 100.0 * float(np.sum(weights * np.clip(np.where(keep, returns[b], 0.0), *params.pnl_ret_clip)))
        out[b] = -pnl + params.pnl_var_weight * pnl**2 + params.pnl_downside_weight * max(0.0, -pnl) ** 2
    return out


def random_batch(seed: int, batch: int = 9, width: int = 14):
    rng = np.random.default_rng(seed)
    valid = rng.random((batch, width)) > 0.3
    valid[:, :4] = True
    valid[0, 1:] = False  # 只有 1 个有效币
    valid[1] = False  # 一个有效币都没有
    scores, returns = rng.normal(0.0, 3.0, (batch, width)), rng.normal(0.0, 0.15, (batch, width))
    scores[~valid], returns[~valid] = np.nan, np.inf  # 无效位上的 NaN / Inf 必须被忽略
    return scores, returns, valid


def as_tensors(scores, returns, valid):
    return (
        torch.tensor(np.nan_to_num(scores, nan=0.0), dtype=torch.float32),
        torch.tensor(np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32),
        torch.tensor(valid),
    )


def test_portfolio_pnl_loss_matches_the_manual_formula():
    scores, returns, valid = random_batch(0)
    got = portfolio_pnl_loss(*as_tensors(scores, returns, valid), PNL)
    assert got.dtype == torch.float32 and got.shape == (scores.shape[0],)
    expected = manual_pnl_loss(scores, returns, valid, PNL)
    assert got[:2].tolist() == [0.0, 0.0] == expected[:2].tolist()  # 有效币不足 2 个的截面记 0
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-5, atol=1e-6)
    sharper = LossParams(mode="portfolio_pnl", pnl_tau=0.05, pnl_var_weight=0.0, pnl_downside_weight=0.0, pnl_ret_clip=(-0.2, 0.3))
    got = portfolio_pnl_loss(*as_tensors(scores, returns, valid), sharper)
    np.testing.assert_allclose(got.numpy(), manual_pnl_loss(scores, returns, valid, sharper), rtol=1e-5, atol=1e-6)


def test_portfolio_weights_are_dollar_neutral_and_monotone_in_the_score():
    from src.dl.losses import _portfolio_weights

    torch.manual_seed(3)
    mask = torch.rand(4, 12) > 0.3
    mask[:, :5] = True
    mask[0, 5:] = False
    score = torch.randn(4, 12)
    tau = 0.25
    weights = _portfolio_weights(score * mask, mask, tau)
    assert torch.all(weights[~mask] == 0)  # 无效币的权重恰为 0
    torch.testing.assert_close(weights.sum(dim=1), torch.zeros(4), rtol=0, atol=1e-6)  # 多头腿 Softmax 合计 +50%、空头腿 −50%：净敞口为 0
    for row in range(4):
        keep = mask[row]
        value = score[row][keep].double()
        z = (value - value.mean()) / torch.sqrt(value.var(correction=0) + SCORE_EPS**2)  # 均值与方差只在有效币上算
        expected = 0.5 * torch.softmax(z / tau, dim=0) - 0.5 * torch.softmax(-z / tau, dim=0)
        torch.testing.assert_close(weights[row][keep].double(), expected, rtol=1e-5, atol=1e-7)
        assert (torch.diff(expected[torch.argsort(z)]) > 0).all()  # f(z) = e^{z/τ}/A − e^{−z/τ}/B 的导数恒正：权重随分数严格递增
        # 多空分界不是恰好 z = 0：w_i > 0 ⟺ e^{2z_i/τ} > A/B（上尾更肥时分界略高于 0）。规格书公式的固有性质
        boundary = 0.5 * tau * (torch.logsumexp(z / tau, dim=0) - torch.logsumexp(-z / tau, dim=0))
        assert torch.equal(weights[row][keep] > 0, z > boundary) and abs(float(boundary)) < 1.0


def test_downside_penalty_is_asymmetric():
    """组合收益 −10% 的损失（30）显著大于 +10% 的盈利的对称值（5）：−10 → 10 + 0.05·100 + 0.15·100；+10 → −10 + 0.05·100。"""
    scores = torch.tensor([[3.0, -3.0, 3.0, -3.0]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    share = math.exp(4.0) / (math.exp(4.0) + math.exp(-4.0))  # z = ±1、τ = 0.25 → logits ±4：两多两空，同侧的两个币各占 share / 2
    weight = 0.5 * (share / 2.0) - 0.5 * ((1.0 - share) / 2.0)  # |w| ≈ 0.2498
    r = 0.10 / (4.0 * weight)  # 令组合收益恰为 ∓10%：100 × Σ w·r = 100 × 4 × w × r
    rally = torch.tensor([[r, -r, r, -r]])  # 做多的涨、做空的跌：+10%
    squeeze = torch.tensor([[-r, r, -r, r]])  # 做空的币被轧空：−10%
    up = portfolio_pnl_loss(scores, rally, valid, PNL).item()
    down = portfolio_pnl_loss(scores, squeeze, valid, PNL).item()
    assert up == pytest.approx(-10.0 + 0.05 * 100.0, rel=1e-3)
    assert down == pytest.approx(10.0 + 0.05 * 100.0 + 0.15 * 100.0, rel=1e-3)
    assert down > 0 > up and down > 5 * abs(up)
    no_downside = LossParams(mode="portfolio_pnl", pnl_downside_weight=0.0)
    assert down - portfolio_pnl_loss(scores, squeeze, valid, no_downside).item() == pytest.approx(15.0, rel=1e-3)
    assert up - portfolio_pnl_loss(scores, rally, valid, no_downside).item() == pytest.approx(0.0, abs=1e-4)  # 盈利一侧没有这一项


def test_a_squeezed_short_costs_far_more_than_the_same_move_earns_and_its_score_is_pushed_up():
    """轧空情景：分数最低的币（被做空）暴涨带来的损失，远大于它暴跌带来的盈利；梯度方向是抬高这个币的分数（少做空它）。"""
    scores = torch.linspace(2.0, -2.0, 16).unsqueeze(0).requires_grad_(True)
    valid = torch.ones(1, 16, dtype=torch.bool)
    squeeze = torch.zeros(1, 16)
    squeeze[0, -1] = 0.60  # 被做空的末位币 +60%（在截断区间内）
    windfall = torch.zeros(1, 16)
    windfall[0, -1] = -0.60  # 对照：同一个币 −60%
    loss_squeeze = portfolio_pnl_loss(scores, squeeze, valid, PNL).sum()
    loss_windfall = portfolio_pnl_loss(scores, windfall, valid, PNL).sum()
    assert loss_squeeze > 0 > loss_windfall and loss_squeeze.item() > 4 * abs(loss_windfall.item())
    loss_squeeze.backward()
    gradient = scores.grad[0, -1].item()
    assert math.isfinite(gradient) and gradient < 0  # 沿负梯度走一步 → 这个币的分数上升 → 不再被排在最末被做空
    stepped = (scores.detach() - 0.5 * scores.grad).detach()
    assert portfolio_pnl_loss(stepped, squeeze, valid, PNL).item() < loss_squeeze.item()


def total_loss(scores: torch.Tensor, net_return: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor, params: LossParams,
               rows: slice, normalizers: dict[str, float]) -> torch.Tensor:
    heads = {name: scores[rows, :, i] for i, name in enumerate(HEADS)}
    targets = torch.zeros(*valid[rows].shape, len(HEADS))
    terms = loss_terms(heads, targets, valid[rows], weight[rows], params, net_return=net_return[rows])
    return torch.stack(list(normalize_terms(terms, normalizers).values())).sum()


def test_micro_batch_gradient_accumulation_equals_the_full_batch():
    """各 micro-batch 共用整个优化器 batch 的归一化分母 → 累积梯度与整批一次算严格相同（rtol=1e-5）。"""
    torch.manual_seed(0)
    batch, width = 11, 9
    _, returns, valid_np = random_batch(1, batch, width)
    valid = torch.tensor(valid_np)
    weight = torch.tensor([0.3, 1.0, 2.0, 1.0, 0.5, 1.5, 1.0, 0.8, 2.5, 0.2, 1.0])
    net_return = torch.tensor(np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32)
    whole = torch.randn(batch, width, len(HEADS), requires_grad=True)
    micro = [(0, 1), (1, 4), (4, 9), (9, 11)]
    shared = loss_normalizers(valid, weight)
    total_loss(whole, net_return, valid, weight, PNL, slice(None), shared).backward()
    accumulated = whole.detach().clone().requires_grad_(True)
    for lo, hi in micro:
        total_loss(accumulated, net_return, valid, weight, PNL, slice(lo, hi), shared).backward()
    torch.testing.assert_close(accumulated.grad, whole.grad, rtol=1e-5, atol=1e-7)
    invalid = ~torch.tensor(valid_np).repeat_interleave(len(HEADS), dim=1)
    assert torch.isfinite(whole.grad).all() and whole.grad.reshape(batch, -1)[invalid].abs().sum() == 0  # 无效位没有梯度
    # 对照：让每个 micro-batch 用自己的分母，梯度就不一样了（各段的可用户面数与权重不同）
    wrong = whole.detach().clone().requires_grad_(True)
    for lo, hi in micro:
        total_loss(wrong, net_return, valid, weight, PNL, slice(lo, hi), loss_normalizers(valid[lo:hi], weight[lo:hi])).backward()
    assert not torch.allclose(wrong.grad, whole.grad, rtol=1e-3, atol=1e-5)


def test_accumulation_through_the_model_equals_one_full_batch(world):
    """真实的模型前向（eval 模式、fp32、CPU）：12 个截面整批算，与拆成 3 个 micro-batch 累积，损失与全部参数的梯度一致。"""
    dataset = world.scaled
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    sections = split.train[:: max(1, len(split.train) // 12)][:12]
    assert len(sections) == 12
    raw = dataset.gather(sections)
    valid = torch.from_numpy(raw["valid"])
    weight = torch.from_numpy(dataset.decay_weights(sections, fold.train_end))
    net_return = torch.from_numpy(raw["net_ret_24h"])
    normalizers = loss_normalizers(valid, weight)

    def run(parts: list[slice]) -> tuple[float, dict[str, torch.Tensor]]:
        torch.manual_seed(5)
        model = STFModel(tiny()).eval()  # 固定初始化、关闭丢弃：两次前向的差别只来自分组方式
        total = torch.zeros(())
        for part in parts:
            outputs = model(torch.from_numpy(raw["x"][part]), valid[part], torch.from_numpy(raw["macro"][part]))
            terms = loss_terms(
                outputs, torch.from_numpy(raw["targets"][part]), valid[part], weight[part], PNL, net_return=net_return[part]
            )
            total = total + torch.stack(list(normalize_terms(terms, normalizers).values())).sum()
        total.backward()
        # Stage 1 的重建头（mask_token / reconstruct.*）不参与监督训练，梯度为 None：按 0 记
        return float(total.detach()), {name: torch.zeros_like(p) if p.grad is None else p.grad.clone() for name, p in model.named_parameters()}

    full_loss, full_grad = run([slice(None)])
    micro_loss, micro_grad = run([slice(0, 5), slice(5, 6), slice(6, 12)])
    assert micro_loss == pytest.approx(full_loss, rel=1e-5)
    assert full_grad.keys() == micro_grad.keys() and full_grad[MAIN_WEIGHT].abs().sum() > 0
    assert all(full_grad[name].abs().sum() == 0 for name in ("mask_token", "reconstruct.weight", "reconstruct.bias"))
    for name in full_grad:
        # 批量矩阵乘的求和次序随 batch 形状变化：参数梯度按各自的量级比较（实测相对偏差 ≤ 1.5e-5；损失函数层面是 rtol=1e-5）
        scale = float(full_grad[name].abs().max())
        assert torch.isfinite(micro_grad[name]).all(), name
        torch.testing.assert_close(micro_grad[name], full_grad[name], rtol=0, atol=1e-4 * scale, msg=lambda text, name=name: f"{name}: {text}")


def test_portfolio_pnl_is_numerically_stable_and_backpropagates_finite_gradients():
    huge = torch.full((1, 6), 1.0e4, dtype=torch.float16)  # fp16 的预测：先转 float32 再算
    huge[0, 0], huge[0, 1] = 2.0e4, -2.0e4
    flat = torch.full((1, 6), 0.7, dtype=torch.float32)  # 截面内分数完全相同（标准差为 0）
    mixed = torch.tensor([[float("nan"), float("inf"), 1.0, -1.0, 0.0, 5.0]])  # 无效位上是 NaN / Inf
    scores = torch.cat([huge.float(), flat, mixed, torch.zeros(3, 6)]).requires_grad_(True)
    returns = torch.tensor([[9.0] * 6, [-1.0] * 6, [1e9, -1e9, 0.02, -0.02, 0.0, 1.0], [0.0] * 6, [3.0] * 6, [0.0] * 6])
    valid = torch.tensor(
        [[True] * 6, [True] * 6, [True, False, False, True, True, False], [True] + [False] * 5, [False] * 6, [True, False, False, False, False, False]]
    )
    loss = portfolio_pnl_loss(scores, returns, valid, PNL)
    assert torch.isfinite(loss).all() and loss[1].item() == 0.0 and loss[3:].tolist() == [0.0, 0.0, 0.0]  # 无差异 / 不足 2 个 / 全无效
    loss.sum().backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[1].abs().sum() == 0  # 分数没有差异的截面：损失为 0，梯度也是 0（不是 NaN）
    assert scores.grad[3:].abs().sum() == 0  # 有效币不足 2 个的截面不产生梯度
    assert scores.grad[2, [1, 2, 5]].abs().sum() == 0  # 无效位上的 NaN / Inf 不产生梯度
    assert torch.isfinite(scores.grad[0]).all() and scores.grad[0].abs().sum() > 0  # fp16 量级的预测：梯度有限且非 0
    # 单币净收益被截断到 [−0.5, +1.0]：±1e9 与恰好落在边界上的收益给出同一个损失
    boundary = torch.tensor([[0.0, 0.0, 1.0, -0.5, 0.0, 0.0]])
    wild = torch.tensor([[0.0, 0.0, 50.0, -50.0, 0.0, 0.0]])
    assert portfolio_pnl_loss(mixed, boundary, valid[2:3], PNL).item() == pytest.approx(
        portfolio_pnl_loss(mixed, wild, valid[2:3], PNL).item(), rel=1e-6
    )
    for bad in (torch.zeros(1, 5), torch.zeros(6)):
        with pytest.raises(ValueError, match="形状"):
            portfolio_pnl_loss(mixed, bad, valid[2:3], PNL)


def test_ic_terms_of_degenerate_sections_are_zero_and_produce_no_gradient():
    """有效币不足 2 个、或截面内没有差异的截面：NegPearsonIC 取 0 且不产生梯度，可用截面的取值与梯度逐位不变。

    v1 在这里会反向出 NaN（sqrt 在 0 处的导数是 inf，0 × inf），一个退化截面就能污染整个 batch 的梯度。
    """
    torch.manual_seed(0)
    pred, target = torch.randn(4, 6), torch.randn(4, 6)
    valid = torch.ones(4, 6, dtype=torch.bool)
    valid[0, 1:] = False
    valid[1] = False
    target[2] = 0.0  # 可用，但目标在截面内没有差异
    mixed = pred.clone().requires_grad_(True)
    mixed_ic = neg_pearson_ic(mixed, target, valid)
    (mixed_ic * ic_usable(valid).float()).sum().backward()
    alone = pred[3:].clone().requires_grad_(True)  # 只留下正常截面：走原来的表达式
    alone_ic = neg_pearson_ic(alone, target[3:], valid[3:])
    alone_ic.sum().backward()
    assert mixed_ic[:3].abs().sum() == 0 and alone_ic.item() != 0
    assert torch.isfinite(mixed.grad).all() and mixed.grad[:3].abs().sum() == 0
    assert torch.equal(mixed_ic[3:], alone_ic) and torch.equal(mixed.grad[3:], alone.grad)  # torch.equal：逐位相同
    centered = pred[3:] - pred[3:].mean(dim=1, keepdim=True)
    other = target[3:] - target[3:].mean(dim=1, keepdim=True)
    pearson = ((centered * other).sum() / (centered.norm() * other.norm())).item()
    assert alone_ic.item() == pytest.approx(-pearson, rel=1e-6)
    # 经由 loss_terms：含退化截面的 micro-batch 在两种模式下梯度都有限，且不改变正常截面的损失项
    for params in (LossParams(), PNL):
        score = torch.zeros(4, 6, requires_grad=True)
        heads = {name: score for name in HEADS}
        targets = target.unsqueeze(2).expand(-1, -1, len(HEADS))
        whole = loss_terms(heads, targets, valid, torch.ones(4), params, net_return=torch.zeros(4, 6))
        part = loss_terms({name: value[3:] for name, value in heads.items()}, targets[3:], valid[3:], torch.ones(1), params, net_return=torch.zeros(1, 6))
        torch.stack(list(normalize_terms(whole, {"ic": 2.0, "huber": 5.0}).values())).sum().backward()
        assert torch.isfinite(score.grad).all() and set(part) == set(whole)
        for key, value in whole.items():
            if key.endswith((".ic", ".pnl")):
                assert torch.equal(value.detach(), part[key]), key  # 截面级：退化截面不贡献（记 0）
            else:
                assert value.item() >= part[key].item() > 0  # 元素级：退化截面里有效的样本照常计入 Huber


def test_only_the_main_head_swaps_its_ic_term_for_the_pnl_term():
    torch.manual_seed(1)
    scores, returns, valid_np = random_batch(2)
    score, net_return, valid = as_tensors(scores, returns, valid_np)
    weight = torch.ones(valid_np.shape[0])
    heads = {name: score for name in HEADS}
    targets = torch.randn(*valid.shape, len(HEADS))
    plain = loss_terms(heads, targets, valid, weight, LossParams())
    portfolio = loss_terms(heads, targets, valid, weight, PNL, net_return=net_return)
    assert set(portfolio) == (set(plain) - {"pred_net_24h.ic"}) | {"pred_net_24h.pnl"}
    for name in HEADS[1:3]:  # 8H / 72H 辅助收益头原样不动：仍是 NegPearsonIC + 0.5·Huber
        assert torch.equal(portfolio[f"{name}.ic"], plain[f"{name}.ic"]) and torch.equal(portfolio[f"{name}.huber"], plain[f"{name}.huber"])
    for name in HEADS[3:]:
        assert torch.equal(portfolio[f"{name}.huber"], plain[f"{name}.huber"])
    torch.testing.assert_close(portfolio[f"{MAIN_HEAD}.huber"] * 2.0, plain[f"{MAIN_HEAD}.huber"], rtol=1e-6, atol=1e-7)  # 0.25 对 0.5
    usable = torch.tensor(valid_np.sum(axis=1) >= 2).float()
    expected = (weight * usable * torch.tensor(manual_pnl_loss(scores, returns, valid_np, PNL), dtype=torch.float32)).sum()
    assert portfolio[f"{MAIN_HEAD}.pnl"].item() == pytest.approx(expected.item(), rel=1e-5)
    assert PNL.net_huber_weight == 0.25 and NET_HUBER_WEIGHT == 0.5 and LOSS_MODES == ("ic_huber", "portfolio_pnl")
    normalizers = loss_normalizers(valid, weight)  # .pnl 项用截面级的分母（与 .ic 相同），.huber 项用元素级的分母
    normalized = normalize_terms(portfolio, normalizers)
    assert normalized[f"{MAIN_HEAD}.pnl"].item() == pytest.approx(portfolio[f"{MAIN_HEAD}.pnl"].item() / normalizers["ic"], rel=1e-6)
    assert normalized[f"{MAIN_HEAD}.huber"].item() == pytest.approx(portfolio[f"{MAIN_HEAD}.huber"].item() / normalizers["huber"], rel=1e-6)
    assert all(value.item() == 0.0 for value in normalize_terms(portfolio, {"ic": 0.0, "huber": 0.0}).values())
    muted = replace(PNL, head_weights=(0.0, 0.25, 0.25, 0.2, 0.2))
    zero = loss_terms(heads, targets, valid, weight, muted, net_return=net_return)
    assert zero[f"{MAIN_HEAD}.pnl"].item() == 0.0 == zero[f"{MAIN_HEAD}.huber"].item()  # 权重为 0 的头不贡献损失
    assert torch.equal(
        loss_terms(heads, targets, valid, weight, LossParams(), net_return=net_return)[f"{MAIN_HEAD}.ic"], plain[f"{MAIN_HEAD}.ic"]
    )  # ic_huber 模式忽略净收益
    with pytest.raises(ValueError, match="net_return"):
        loss_terms(heads, targets, valid, weight, PNL)
    with pytest.raises(ValueError, match="net_return"):
        loss_terms(heads, targets, valid, weight, PNL, net_return=net_return[:, :3])


def test_invalid_v2_loss_train_and_sample_params_are_rejected():
    for kwargs, message in (
        ({"mode": "rank_ic"}, "mode"),
        ({"mode": "portfolio_pnl", "pnl_tau": 0.0}, "pnl_tau"),
        ({"pnl_var_weight": -0.1}, "pnl_var_weight"),
        ({"pnl_downside_weight": -1.0}, "pnl_downside_weight"),
        ({"pnl_ret_clip": (1.0, -1.0)}, "pnl_ret_clip"),
        ({"pnl_ret_clip": (-0.5, float("inf"))}, "pnl_ret_clip"),
        ({"pnl_ret_clip": (-0.5,)}, "pnl_ret_clip"),
    ):
        with pytest.raises(ValueError, match=message):
            LossParams(**kwargs)
    defaults = LossParams()  # 缺省保持 v1 行为
    assert (defaults.mode, defaults.pnl_tau, defaults.pnl_var_weight, defaults.pnl_downside_weight, defaults.pnl_ret_clip) == (
        "ic_huber", 0.25, 0.05, 0.15, (-0.50, 1.00)
    )
    with pytest.raises(ValueError, match="val_metric"):
        TrainParams(val_metric="calmar")
    assert TrainParams().val_metric == "rank_ic" and VAL_METRICS == ("rank_ic", "ls_net_sharpe")
    with pytest.raises(ValueError, match="target_transform"):
        SampleParams(target_transform="")


# --------------------------------------------------------------------------------------
# 3. ls_net_sharpe：验证集早停指标
# --------------------------------------------------------------------------------------
def ls_frame(stamps: list[dt.datetime], scores: list[np.ndarray], returns: list[np.ndarray]) -> pl.DataFrame:
    rows = []
    for ts, score, ret in zip(stamps, scores, returns, strict=True):
        rows += [(ts, f"S{j:02d}/USDT:USDT", float(s), float(r)) for j, (s, r) in enumerate(zip(score, ret, strict=True))]
    return pl.DataFrame(
        rows,
        orient="row",
        schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64, "net_fwd_ret": pl.Float64},
    )


def manual_spreads(frame: pl.DataFrame, k: int = LS_K) -> np.ndarray:
    """独立算术：每个截面按（分数降序、合约名升序）排，取前 k 与后 k 个等权，k = min(k, n // 2)，n < 4 跳过。"""
    out = []
    for _, part in frame.group_by("timestamp", maintain_order=True):
        order = sorted(part.iter_rows(named=True), key=lambda r: (-r["score"], r["symbol"]))
        n = len(order)
        if n < 4:
            continue
        kk = min(k, n // 2)
        assert not {r["symbol"] for r in order[:kk]} & {r["symbol"] for r in order[n - kk :]}  # 多空不重叠
        out.append(0.5 * float(np.mean([r["net_fwd_ret"] for r in order[:kk]])) - 0.5 * float(np.mean([r["net_fwd_ret"] for r in order[n - kk :]])))
    return np.array(out)


def test_long_short_returns_match_the_manual_top_and_bottom_means():
    rng = np.random.default_rng(0)
    sizes = [3, 4, 5, 7, 20, 21, 40, 2, 60]  # 3 与 2：不足 4 个有效币，跳过；7 → k = 3；20 → k = 10；21 → k = 10
    stamps = [T0 + 6 * H1 * i for i in range(len(sizes))]
    scores = [np.round(rng.normal(size=n), 1) for n in sizes]  # 保留一位小数：制造并列分数
    returns = [rng.normal(0.0, 0.1, size=n) for n in sizes]
    frame = ls_frame(stamps, scores, returns)
    got = long_short_returns(frame.sample(fraction=1.0, shuffle=True, seed=3))
    assert len(got) == len(sizes) - 2 and LS_K == 10
    np.testing.assert_allclose(got, manual_spreads(frame), rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(got, long_short_returns(frame))  # 结果不依赖输入的行序
    seven = ls_frame(stamps[3:4], scores[3:4], returns[3:4])
    order = sorted(seven.iter_rows(named=True), key=lambda r: (-r["score"], r["symbol"]))
    expected = 0.5 * np.mean([r["net_fwd_ret"] for r in order[:3]]) - 0.5 * np.mean([r["net_fwd_ret"] for r in order[4:]])
    assert long_short_returns(seven)[0] == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="k 必须"):
        long_short_returns(frame, k=0)


def test_ls_net_sharpe_formula():
    assert ls_net_sharpe(np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0)  # mean 2 / std(ddof=1) 1
    assert ls_net_sharpe(np.array([0.3, 0.3, 0.3])) == pytest.approx(0.3)  # 标准差为 0：退回均值
    assert ls_net_sharpe(np.array([0.7])) == pytest.approx(0.7)  # 样本数不足 2：退回均值
    assert math.isnan(ls_net_sharpe(np.array([])))
    assert ls_net_sharpe(np.array([1.0, np.nan, 3.0, np.inf])) == pytest.approx(2.0 / math.sqrt(2.0))  # 非有限的截面不参与：均值 2 / 样本标准差 √2
    assert ls_net_sharpe(np.array([0.3, 0.3 + 1e-13])) == pytest.approx(0.3, abs=1e-12)  # 标准差小于 1e-12：退回均值


def test_validation_metrics_agree_with_the_judge_rank_ic_and_the_manual_sharpe(world):
    dataset = world.ranked
    dev = setup_runtime("cpu", 0)
    model = STFModel(tiny()).eval()
    split = dataset.fold_split(dataset.folds[1])
    options = dict(device=dev, batch_size=64, amp_dtype="fp32")
    scores = validation_metrics(model, dataset, split.valid, **options)
    assert set(scores) == set(VAL_METRICS)
    assert scores["rank_ic"] == validation_rank_ic(model, dataset, split.valid, **options)  # 同一次推理、同一个裁判层函数
    frame = tr._scored_valid_frame(model, dataset, split.valid, **options)
    assert scores["ls_net_sharpe"] == pytest.approx(ls_net_sharpe(manual_spreads(frame)), rel=1e-9)


def test_fit_fold_selects_the_best_epoch_by_the_configured_metric(world, monkeypatch):
    dataset = world.ranked
    fold = dataset.folds[0]
    full = dataset.fold_split(fold)
    split = replace(full, train=full.train[:8], valid=full.valid[:6])  # 只留少量截面：这里核对的是早停逻辑
    dev = setup_runtime("cpu", 0)
    scripted = {"rank_ic": [0.10, 0.08, 0.09, 0.07], "ls_net_sharpe": [0.1, 0.5, 0.4, 0.6]}  # 两个指标的最优轮不同
    seen: list[int] = []

    def fake(model, dataset_, sections, **kwargs):
        seen.append(len(seen) + 1)
        return {name: values[min(len(seen), len(values)) - 1] for name, values in scripted.items()}  # 之后各轮沿用末轮的值

    monkeypatch.setattr(tr, "validation_metrics", fake)

    def fit(**settings):
        seen.clear()
        return fit_fold(
            STFModel(tiny()), dataset, split, fold, loss_params=LossParams(), train_params=train_params(**settings), device=dev, seed=1
        )

    by_ic = fit(max_epochs=4, patience=3)
    by_ls = fit(max_epochs=4, patience=3, val_metric="ls_net_sharpe")
    assert (by_ic.best_epoch, by_ic.epochs_run, by_ic.best_valid_ic, by_ic.best_valid_metric) == (1, 4, 0.10, 0.10)
    assert (by_ls.best_epoch, by_ls.epochs_run, by_ls.best_valid_ic, by_ls.best_valid_metric) == (4, 4, 0.07, 0.6)
    assert [r["valid_metric"] for r in by_ic.history] == scripted["rank_ic"] and [r["valid_metric"] for r in by_ls.history] == scripted["ls_net_sharpe"]
    for fit_result in (by_ic, by_ls):
        assert [r["epoch"] for r in fit_result.history] == [1, 2, 3, 4] and [r["valid_rank_ic"] for r in fit_result.history] == scripted["rank_ic"]
        assert fit_result.history[fit_result.best_epoch - 1]["valid_rank_ic"] == fit_result.best_valid_ic  # 两个指标都如实记录
        assert all(math.isfinite(v) for record in fit_result.history for v in record.values())
    stopped = fit(max_epochs=6, patience=1, val_metric="ls_net_sharpe")
    assert (stopped.best_epoch, stopped.epochs_run, stopped.best_valid_metric) == (2, 3, 0.5)  # 第 3 轮（0.4）没有超过第 2 轮（0.5）→ 早停


def test_training_one_fold_with_the_v2_settings_reads_only_train_and_valid_sections(world, monkeypatch):
    """新目标 + 组合损失 + 夏普早停一起跑一折：全程只读训练 / 验证截面，产物有限。"""
    dataset = world.scaled
    fold = dataset.folds[0]
    full = dataset.fold_split(fold)
    split = replace(full, train=full.train[:16], valid=full.valid[:8])
    requested: list[list[int]] = []
    real = PanelDataset.gather

    def spy(self, sections):
        requested.append(np.asarray(sections).tolist())
        return real(self, sections)

    monkeypatch.setattr(PanelDataset, "gather", spy)
    fit = fit_fold(
        STFModel(tiny()), dataset, split, fold, loss_params=PNL, train_params=train_params(max_epochs=2, val_metric="ls_net_sharpe"),
        device=setup_runtime("cpu", 0), seed=4,
    )
    assert set(np.concatenate(requested).tolist()) == set(split.train.tolist()) | set(split.valid.tolist())
    assert 1 <= fit.best_epoch <= fit.epochs_run == 2 and all(math.isfinite(v) for r in fit.history for v in r.values())
    assert all(torch.isfinite(t).all() for t in fit.state.values())


# --------------------------------------------------------------------------------------
# 4. 空头保护（裁判层，默认关闭）
# --------------------------------------------------------------------------------------
SYMBOLS = [f"S{i:02d}/USDT:USDT" for i in range(30)]
SCORE_SCHEMA = {
    "timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "score": pl.Float64, "sigma_vol": pl.Float64, "funding_last": pl.Float64,
}


def market(stamps: list[dt.datetime], *, sigma_of=None, score_of=None, funding_of=None) -> pl.DataFrame:
    """30 个合约的预测框：缺省分数随序号升、σ 随序号降（S00 分数最低、波动最高）。"""
    sigma_of = sigma_of or (lambda i, t: 0.10 - 0.002 * i)
    score_of = score_of or (lambda i, t: float(i))
    funding_of = funding_of or (lambda i, t: 0.0001)
    rows = [
        (ts, symbol, score_of(i, t), sigma_of(i, t), funding_of(i, t))
        for t, ts in enumerate(stamps)
        for i, symbol in enumerate(SYMBOLS)
    ]
    return pl.DataFrame(rows, orient="row", schema=SCORE_SCHEMA).with_columns(tradable=pl.lit(True), exec_ok=pl.lit(True))


def side_of(targets: pf.PortfolioTargets, ts: dt.datetime, side: int) -> list[str]:
    return targets.weights.filter((pl.col("timestamp") == ts) & (pl.col("side") == side))["symbol"].sort().to_list()


def short_weights(targets: pf.PortfolioTargets, ts: dt.datetime) -> pl.Series:
    return targets.weights.filter((pl.col("timestamp") == ts) & (pl.col("side") == -1))["weight"].abs()


def banned_at(targets: pf.PortfolioTargets, ts: dt.datetime) -> set[str]:
    assert targets.rank_scores is not None
    return set(targets.rank_scores.filter((pl.col("timestamp") == ts) & pl.col("no_enter_short"))["symbol"].to_list())


def test_short_max_vol_rank_keeps_the_most_volatile_out_of_new_shorts():
    scores = market([T0])
    base = pf.build_target_weights(scores, pf.PortfolioParams())
    assert side_of(base, T0, -1) == SYMBOLS[:10] and base.rank_scores is None  # 不启用：分数最低的 10 个被做空
    guarded = pf.build_target_weights(scores, pf.PortfolioParams(short_max_vol_rank=0.80))
    # 30 个合约的 σ 百分位秩（升序平均秩 / 30）：S00..S05 是第 25..30 名 → 0.833..1.00 > 0.80，禁止新开空；
    # S06 是第 24 名 = 0.80，恰好不拦（严格大于才拦）
    assert banned_at(guarded, T0) == set(SYMBOLS[:6])
    # 候选仍是分数最低的 enter_k = 10 个：其中 6 个被拦 → 只开 4 个空，不从第 11 名以后补位
    assert side_of(guarded, T0, -1) == SYMBOLS[6:10]
    short = short_weights(guarded, T0)
    assert short.max() == pytest.approx(0.10, abs=1e-15) and short.sum() == pytest.approx(0.40, abs=1e-12)  # 0.5 / 4 超过单币上限 → 封顶
    assert guarded.log.row(0, named=True)["n_short"] == 4
    wider = pf.build_target_weights(scores, pf.PortfolioParams(short_max_vol_rank=0.80, enter_k=16, exit_k=20))
    assert side_of(wider, T0, -1) == SYMBOLS[6:16]  # 候选窗口放宽到 16 个：被拦的 6 个之后，第 7 低 ~ 第 16 低补上
    assert side_of(wider, T0, 1) == side_of(guarded, T0, 1) == side_of(base, T0, 1) == SYMBOLS[-10:]  # 多头不受影响


def test_vol_percentile_uses_average_ranks_so_ties_crossing_the_threshold_are_banned_together():
    tied = market([T0], sigma_of=lambda i, t: 0.10 - 0.002 * (5 if i == 6 else i))  # S06 与 S05 同为最高波动一档
    guarded = pf.build_target_weights(tied, pf.PortfolioParams(short_max_vol_rank=0.80))
    ranks = tied["sigma_vol"].rank(method="average").to_list()  # S05、S06 并列第 25.5 名 → 0.85 > 0.80：两个都拦
    assert banned_at(guarded, T0) == {s for s, r in zip(SYMBOLS, ranks, strict=True) if r / len(SYMBOLS) > 0.80} == set(SYMBOLS[:7])
    assert side_of(guarded, T0, -1) == SYMBOLS[7:10]  # 前 10 个候选里 7 个被拦（含并列的 S06）


def test_held_shorts_stay_until_they_fall_out_of_exit_k_under_the_vol_guard():
    t0, t1, t2 = T0, T0 + 24 * H1, T0 + 48 * H1

    def score(i, t):
        return float(i) if t < 2 else (float(60 - i) if i < 2 else float(i))  # t2：S00、S01 跳到分数最高

    def sigma(i, t):
        if t == 0:
            return 0.05  # t0：σ 全相同（百分位 0.517）→ 没有人被拦
        return 0.9 if i < 12 else 0.05  # 之后：S00..S11 是波动最高的 40%

    guarded = pf.build_target_weights(market([t0, t1, t2], sigma_of=sigma, score_of=score), pf.PortfolioParams(short_max_vol_rank=0.6))
    assert side_of(guarded, t0, -1) == SYMBOLS[:10] and banned_at(guarded, t0) == set()
    assert side_of(guarded, t1, -1) == SYMBOLS[:10] and banned_at(guarded, t1) == set(SYMBOLS[:12])  # 已持有的空头不被拦掉
    # t2：S00、S01 跌出前 15 名被平仓；能补位的只有候选窗口里的第 9、10 顺位（S10、S11），它们正被拦 → 不补，空头只剩 8 个
    assert side_of(guarded, t2, -1) == SYMBOLS[2:10] and not set(side_of(guarded, t2, 1)) & set(SYMBOLS[:2])
    assert short_weights(guarded, t2).len() == 8 and short_weights(guarded, t2).sum() == pytest.approx(0.5, abs=1e-12)  # 0.5 / 8 = 6.25% 未触顶


def test_shorts_falling_short_of_k_are_capped_at_max_abs_weight():
    scores = market([T0], sigma_of=lambda i, t: 0.05 if i < 3 else 0.5)  # 只有 S00..S02 是低波动
    for weighting in ("equal", "inv_vol"):
        targets = pf.build_target_weights(scores, pf.PortfolioParams(weighting=weighting, short_max_vol_rank=0.10))
        short = short_weights(targets, T0)
        assert short.len() == 3 and side_of(targets, T0, -1) == SYMBOLS[:3]  # 另 7 个候选正被拦
        assert short.max() == pytest.approx(0.10, abs=1e-15) and short.sum() == pytest.approx(0.30, abs=1e-12)  # 3 × 10%，凑不满 0.5
        long = targets.weights.filter((pl.col("timestamp") == T0) & (pl.col("side") == 1))["weight"]
        assert long.sum() == pytest.approx(0.5, abs=1e-12)  # 多头不受影响
    skipped = pf.build_target_weights(market([T0]), pf.PortfolioParams(weighting="equal", short_rank_skip=5))
    short = short_weights(skipped, T0)  # 只开极值跳过时候选仍然充足：空头照样是 10 个
    assert short.len() == 10 and short.max() == pytest.approx(0.05, abs=1e-15)


def test_short_rank_skip_drops_the_extremes_and_renumbers():
    scores = market([T0])
    base = pf.build_target_weights(scores, pf.PortfolioParams())
    skipped = pf.build_target_weights(scores, pf.PortfolioParams(short_rank_skip=5))
    assert side_of(skipped, T0, -1) == SYMBOLS[5:15]  # 跳过分数最低的 5 个：第 6 低成为空头第 1 顺位
    assert not set(side_of(skipped, T0, -1)) & set(SYMBOLS[:5])
    assert side_of(skipped, T0, 1) == side_of(base, T0, 1) and skipped.log.equals(base.log)  # 多头与日志不受影响
    assert skipped.rank_scores.height == 30 and not skipped.rank_scores["no_enter_short"].any()  # 只跳过、不保护：没有人被拦
    everything = pf.build_target_weights(scores, pf.PortfolioParams(short_rank_skip=30))  # 跳过的人数 ≥ 候选数
    assert not side_of(everything, T0, -1) and side_of(everything, T0, 1) == SYMBOLS[-10:]
    assert everything.log.row(0, named=True)["n_short"] == 0


def test_a_held_short_that_becomes_an_extreme_is_closed_at_that_rebalance():
    t0, t1 = T0, T0 + 24 * H1
    params = pf.PortfolioParams(short_rank_skip=5)

    def newcomers(i, t):  # t1：S25..S29 掉到最低
        return float(i) if t == 0 else (float(-100 + i) if i >= 25 else float(i))

    def held(i, t):  # t1：正在做空的 S14..S18 掉到最低
        return float(i) if t == 0 else (float(-100 + i) if 14 <= i <= 18 else float(i))

    first = pf.build_target_weights(market([t0, t1], score_of=newcomers), params)
    assert side_of(first, t0, -1) == SYMBOLS[5:15]
    # t1：S25..S29 是新的最低 5 名（被跳过，不开空）；原持有的 S05..S14 名次后移成 6..15，仍在 exit_k = 15 内 → 继续持有
    assert side_of(first, t1, -1) == SYMBOLS[5:15]
    second = pf.build_target_weights(market([t0, t1], score_of=held), params)
    assert side_of(second, t0, -1) == SYMBOLS[5:15]
    # t1：S14..S18 成了最低 5 名 → 其中已持有的 S14 本次平仓（被跳过的极值不再持有）；空出的 1 个名额由第 1 顺位 S00 补上
    assert side_of(second, t1, -1) == [SYMBOLS[0], *SYMBOLS[5:14]]
    assert side_of(second, t1, 1) == SYMBOLS[-10:]  # 多头不受影响


def test_guards_are_strictly_causal():
    """严格因果：篡改某截面之后的 σ、funding_last 与分数，此前的权重、日志与排名输入逐位不变；之后的权重确实被改动。"""
    rng = np.random.default_rng(7)
    stamps = [T0 + i * 24 * H1 for i in range(14)]
    frame = market(
        stamps,
        sigma_of=lambda i, t: float(rng.uniform(0.01, 0.12)),
        funding_of=lambda i, t: None if (i + t) % 7 == 0 else float(rng.normal(0.0, 0.0006)),
        score_of=lambda i, t: float(rng.normal()),
    )
    settings = [
        pf.PortfolioParams(weighting="inv_vol", score_ema_alpha=0.5, short_min_funding=-0.0003, short_max_vol_rank=0.8, short_rank_skip=3),
        pf.PortfolioParams(short_max_vol_rank=0.6),
        pf.PortfolioParams(weighting="inv_vol", score_ema_alpha=0.5, short_rank_skip=4),
    ]
    for params in settings:
        whole = pf.build_target_weights(frame, params)
        for cut in (3, 7, 12):
            later = pl.col("timestamp") > stamps[cut]
            tampered = frame.with_columns(
                pl.when(later).then(pl.col("sigma_vol") * 3.0).otherwise(pl.col("sigma_vol")).alias("sigma_vol"),
                pl.when(later).then(pl.lit(-0.01)).otherwise(pl.col("funding_last")).alias("funding_last"),
                pl.when(later).then(-pl.col("score")).otherwise(pl.col("score")).alias("score"),
            )
            other = pf.build_target_weights(tampered, params)
            before = pl.col("timestamp") <= stamps[cut]
            assert_frame_equal(whole.weights.filter(before), other.weights.filter(before), check_exact=True)
            assert_frame_equal(whole.rank_scores.filter(before), other.rank_scores.filter(before), check_exact=True)
            assert_frame_equal(whole.log.filter(before), other.log.filter(before), check_exact=True)
            if cut < 13:  # 正向对照
                assert not whole.weights.filter(~before).equals(other.weights.filter(~before))


def test_guarded_shorts_never_overlap_longs_and_follow_the_rules():
    """随机电池：多空无重叠；被拦的合约只可能是上一截面已持有的空头；被跳过的极值不会被做空；权重不超过上限。"""
    rng = np.random.default_rng(8)
    stamps = [T0 + i * 24 * H1 for i in range(25)]
    frame = market(
        stamps,
        sigma_of=lambda i, t: float(rng.uniform(0.005, 0.2)),
        funding_of=lambda i, t: None if (i * 3 + t) % 11 == 0 else float(rng.normal(0.0, 0.0008)),
        score_of=lambda i, t: float(np.round(rng.normal(), 2)),
    ).with_columns(exec_ok=~((pl.col("symbol") == SYMBOLS[3]) & (pl.col("timestamp") == stamps[9])))  # 某个截面一个合约不可执行
    combinations = (
        ("equal", 1.0, -0.0003, None, 0, 0.10), ("equal", 1.0, -0.0003, 0.8, 5, 0.10), ("inv_vol", 1.0, None, 0.7, 3, 0.12),
        ("inv_vol", 0.5, -0.0005, 0.9, 7, 0.10), ("equal", 0.5, -0.0003, 0.95, 1, 0.06), ("inv_vol", 1.0, -0.0003, None, 9, 0.10),
    )
    fewest_by_vol_guard = []
    for weighting, alpha, funding, vol_rank, skip, cap in combinations:
        targets = pf.build_target_weights(
            frame, pf.PortfolioParams(weighting=weighting, score_ema_alpha=alpha, short_min_funding=funding, short_max_vol_rank=vol_rank,
                                      short_rank_skip=skip, max_abs_weight=cap)
        )
        ranks = targets.rank_scores
        assert ranks is not None
        weight = targets.weights["weight"].abs()
        assert (weight.filter(targets.weights["side"] == -1) <= cap + 1e-12).all()  # 受保护的空头：单币权重不超过上限
        if weighting == "inv_vol":
            assert (weight <= cap + 1e-12).all()  # 多头腿：波动率倒数权重经 water-filling 封顶
        held: set[str] = set()
        fewest = 10
        for _, part in ranks.group_by("timestamp", maintain_order=True):
            ts = part["timestamp"][0]
            longs, shorts = side_of(targets, ts, 1), side_of(targets, ts, -1)
            assert len(set(longs)) == len(longs) and len(set(shorts)) == len(shorts) and not set(longs) & set(shorts)
            assert set(longs) | set(shorts) <= set(part["symbol"].to_list())
            extremes = set(part.sort(["rank_score", "symbol"], descending=[False, True]).head(skip)["symbol"].to_list())
            assert not set(shorts) & extremes  # 被跳过的极值不会出现在空头里
            assert set(shorts) & banned_at(targets, ts) <= held  # 被拦的合约只可能是上一截面已持有的空头
            held = set(shorts)
            fewest = min(fewest, len(shorts))
        if vol_rank is not None:
            fewest_by_vol_guard.append(fewest)
    assert min(fewest_by_vol_guard) < 10  # 波动率保护确实让一些截面的空头不足 k 个（封顶由上一条断言覆盖）


def test_default_switches_reproduce_the_previous_logic_bitwise():
    """默认关闭（short_max_vol_rank=None、short_rank_skip=0）时，权重、日志与排名输入与 v1 逻辑的独立重写逐字节相同。"""
    rng = np.random.default_rng(9)

    def reference(scores: pl.DataFrame, p: dict) -> tuple[list, list, list | None]:
        weights, log = [], []
        ranks = [] if (p["ema"] < 1.0 or p["funding"] is not None) else None
        held = {1: set(), -1: set()}
        ema: dict[str, float] = {}
        for (ts,), part in scores.sort(["timestamp", "symbol"]).group_by("timestamp", maintain_order=True):
            rows = [
                r for r in part.iter_rows(named=True)
                if r["tradable"] and r["exec_ok"] and r["score"] is not None and math.isfinite(r["score"])
                and (p["weighting"] == "equal" or (r["sigma_vol"] is not None and math.isfinite(r["sigma_vol"]) and r["sigma_vol"] > 0))
            ]
            n = len(rows)
            if n < p["min_universe"]:
                log.append((ts, n, 0, 0, False))
                continue
            if p["ema"] < 1.0:  # 只用本期分数与上一个截面的平滑分数
                current = {r["symbol"]: r["score"] for r in rows}
                ema = {s: v if s not in ema else p["ema"] * v + (1.0 - p["ema"]) * ema[s] for s, v in current.items()}
            for r in rows:
                r["ranked"] = ema[r["symbol"]] if p["ema"] < 1.0 else r["score"]
            top = sorted(sorted(rows, key=lambda r: r["symbol"]), key=lambda r: -r["ranked"])  # 稳定排序：同分按合约名
            bottom = sorted(sorted(rows, key=lambda r: r["symbol"], reverse=True), key=lambda r: r["ranked"])
            banned = {r["symbol"] for r in rows if p["funding"] is not None and r["funding_last"] is not None and r["funding_last"] < p["funding"]}
            if ranks is not None:
                ranks.extend((ts, r["symbol"], float(r["score"]), float(r["ranked"]), r["symbol"] in banned) for r in rows)

            def pick(order: list, mine: set, blocked: set, no_enter: set) -> list[str]:
                rank = {r["symbol"]: i + 1 for i, r in enumerate(order)}
                keep = sorted((s for s in mine if s in rank and rank[s] <= p["exit_k"]), key=rank.__getitem__)
                enter = sorted(
                    (r["symbol"] for r in order if r["symbol"] not in mine and r["symbol"] not in blocked and r["symbol"] not in no_enter
                     and rank[r["symbol"]] <= p["enter_k"]),
                    key=rank.__getitem__,
                )
                return keep + enter[: max(0, p["k"] - len(keep))]

            longs, shorts = pick(top, held[1], held[-1], set()), pick(bottom, held[-1], held[1], banned)
            inverse = {r["symbol"]: 1.0 / r["sigma_vol"] for r in rows}

            def weights_of(names: list[str], gross: float, inverse: dict[str, float]) -> np.ndarray:
                if p["weighting"] == "inv_vol":
                    return pf.cap_weights(np.array([inverse[s] for s in names], dtype=float), gross, p["cap"]) if names else np.array([])
                return np.full(len(names), gross / len(names)) if names else np.array([])

            w_long, w_short = weights_of(longs, p["long"], inverse), weights_of(shorts, p["short"], inverse)
            if p["funding"] is not None:  # 空头可能不足 k 个：单币权重一律不超过上限
                w_short = np.minimum(w_short, p["cap"])
            weights.extend((ts, s, float(w), 1) for s, w in zip(longs, w_long, strict=True))
            weights.extend((ts, s, float(-w), -1) for s, w in zip(shorts, w_short, strict=True))
            log.append((ts, n, len(longs), len(shorts), True))
            held = {1: set(longs), -1: set(shorts)}
        return weights, log, ranks

    stamps = [T0 + i * 24 * H1 for i in range(30)]
    scores = market(
        stamps,
        sigma_of=lambda i, t: float(np.round(rng.lognormal(-3.4, 0.7), 6)),
        funding_of=lambda i, t: None if (i + 2 * t) % 9 == 0 else float(np.round(rng.normal(0.0, 0.0007), 6)),
        score_of=lambda i, t: float(np.round(rng.normal(), 1)),  # 一位小数：大量并列分数
    ).with_columns(
        tradable=~(((pl.col("symbol").str.slice(1, 2).cast(pl.Int32) + pl.col("timestamp").rank("ordinal")) % 13) == 0),
        exec_ok=~((pl.col("symbol") == SYMBOLS[7]) & pl.col("timestamp").is_in(stamps[5:9])),
    )
    cases = [
        dict(weighting="equal", k=10, enter_k=10, exit_k=15, cap=0.10, long=0.5, short=0.5, min_universe=20, ema=1.0, funding=None),
        dict(weighting="inv_vol", k=10, enter_k=10, exit_k=20, cap=0.10, long=0.5, short=0.5, min_universe=20, ema=1.0, funding=None),
        dict(weighting="inv_vol", k=10, enter_k=10, exit_k=20, cap=0.10, long=0.5, short=0.5, min_universe=20, ema=0.5, funding=None),
        dict(weighting="equal", k=8, enter_k=8, exit_k=12, cap=0.10, long=0.5, short=0.5, min_universe=25, ema=0.3, funding=-0.0004),
        dict(weighting="inv_vol", k=10, enter_k=10, exit_k=20, cap=0.12, long=0.5, short=0.5, min_universe=20, ema=1.0, funding=-0.0002),
        dict(weighting="inv_vol", k=10, enter_k=10, exit_k=15, cap=0.15, long=0.5, short=0.5, min_universe=20, ema=0.7, funding=-0.0006),
    ]
    ts_type = scores.schema["timestamp"]
    w_schema = {"timestamp": ts_type, "symbol": pl.String, "weight": pl.Float64, "side": pl.Int8}
    l_schema = {"timestamp": ts_type, "n_eligible": pl.UInt32, "n_long": pl.UInt32, "n_short": pl.UInt32, "rebalanced": pl.Boolean}
    r_schema = {"timestamp": ts_type, "symbol": pl.String, "score": pl.Float64, "rank_score": pl.Float64, "no_enter_short": pl.Boolean}
    for p in cases:
        params = pf.PortfolioParams(
            weighting=p["weighting"], k=p["k"], enter_k=p["enter_k"], exit_k=p["exit_k"], max_abs_weight=p["cap"], long_gross=p["long"],
            short_gross=p["short"], min_universe=p["min_universe"], score_ema_alpha=p["ema"], short_min_funding=p["funding"],
        )
        assert params.short_max_vol_rank is None and params.short_rank_skip == 0  # 默认关闭
        targets = pf.build_target_weights(scores, params)
        w_rows, l_rows, r_rows = reference(scores, p)
        assert_frame_equal(targets.weights, pl.DataFrame(w_rows, schema=w_schema, orient="row").sort(["timestamp", "symbol"]), check_exact=True)
        assert_frame_equal(targets.log, pl.DataFrame(l_rows, schema=l_schema, orient="row"), check_exact=True)
        if r_rows is None:
            assert targets.rank_scores is None
        else:
            assert_frame_equal(targets.rank_scores, pl.DataFrame(r_rows, schema=r_schema, orient="row"), check_exact=True)
        assert targets.weights.height > 100 and targets.weights["weight"].abs().max() <= p["cap"] + 1e-12


def test_guard_parameters_are_validated():
    assert pf.PortfolioParams().short_max_vol_rank is None and pf.PortfolioParams().short_rank_skip == 0
    assert pf.PortfolioParams(short_max_vol_rank=1.0, short_rank_skip=7).short_max_vol_rank == 1.0
    for kwargs, message in (
        ({"short_max_vol_rank": 0.0}, "short_max_vol_rank"), ({"short_max_vol_rank": 1.2}, "short_max_vol_rank"), ({"short_rank_skip": -1}, "short_rank_skip"),
    ):
        with pytest.raises(ValueError, match=message):
            pf.PortfolioParams(**kwargs)
    bare = market([T0]).drop("sigma_vol")
    with pytest.raises(ValueError, match="short_max_vol_rank 需要 scores 含 sigma_vol"):
        pf.build_target_weights(bare, pf.PortfolioParams(short_max_vol_rank=0.8))
    with pytest.raises(ValueError, match="short_min_funding 需要 scores 含 funding_last"):
        pf.build_target_weights(bare.drop("funding_last"), pf.PortfolioParams(short_min_funding=-0.0003))


# --------------------------------------------------------------------------------------
# 5. funding_last 在阶段三管线里的接线与防泄露
# --------------------------------------------------------------------------------------
GUARD = {"judge.portfolio.short_min_funding": 0.0001, "judge.portfolio.short_max_vol_rank": 0.6}  # 合成面板上会频繁触发


def test_funding_last_in_phase3_is_the_same_column_phase1_uses(world):
    """阶段三拼上的 funding_last = 阶段一空头保护带进组合层的那一列（一期因子的原始值），并与独立的向前填充逐行相同。"""
    from src.pipeline import build_samples, load_phase1_params, prepare_panel

    params = load_phase1_params(load_config(REPO_ROOT / "configs" / "p1v2_expD_net_24h_fguard.yaml"))
    params = replace(params, eval_start=world.start, eval_end=world.panel["timestamp"].max() - timedelta(hours=LABEL.horizon_hours))
    history, factors = prepare_panel(world.panel, params)
    carried = build_samples(history, factors, params, 0, keep_raw=True).select(
        "timestamp", "symbol", pl.col("funding_last__raw").alias("funding_last")
    ).sort(["timestamp", "symbol"])
    assert params.portfolio.short_min_funding is not None and carried.height > 500 and carried["funding_last"].n_unique() > 10
    got = p3.funding_last_for(world.panel, carried, BTC_SYMBOL).sort(["timestamp", "symbol"])
    assert_frame_equal(got, carried, check_exact=True)
    assert_frame_equal(p3.attach_funding_last(carried.drop("funding_last"), world.panel, BTC_SYMBOL).sort(["timestamp", "symbol"]), carried, check_exact=True)
    assert p3.attach_funding_last(carried, world.panel, BTC_SYMBOL).equals(carried)  # 已有这一列时原样返回
    expected = []  # 独立算术：逐合约、按时间把非零资金费率向前填充
    for (symbol,), part in world.panel.sort(["timestamp", "symbol"]).group_by("symbol", maintain_order=True):
        last = None
        for stamp, rate in zip(part["timestamp"], part["funding_rate"], strict=True):
            if rate is not None and rate != 0 and math.isfinite(rate):
                last = rate
            expected.append((stamp, symbol, last))
    manual = pl.DataFrame(expected, orient="row", schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "funding_last": pl.Float64})
    manual = manual.join(carried.select("timestamp", "symbol"), on=["timestamp", "symbol"], how="semi").sort(["timestamp", "symbol"])
    assert_frame_equal(got, manual, check_exact=True)


def read_weights(out: Path) -> pl.DataFrame:
    return pl.read_csv(out / "offset_0" / "portfolio_weights.csv", try_parse_dates=True).sort(["timestamp", "symbol"])


def read_ranks(out: Path) -> pl.DataFrame:
    return pl.read_csv(out / "offset_0" / "rank_scores.csv", try_parse_dates=True).sort(["timestamp", "symbol"])


def read_oos(out: Path) -> pl.DataFrame:
    return pl.read_parquet(out / "offset_0" / "oos_predictions.parquet").sort(["timestamp", "symbol"])


def banned_at_time(ranks: pl.DataFrame, ts: dt.datetime) -> set[str]:
    return set(ranks.filter((pl.col("timestamp") == ts) & pl.col("no_enter_short"))["symbol"].to_list())


def test_guarded_runs_carry_funding_last_in_their_predictions(tmp_path, world, monkeypatch):
    fake_training(monkeypatch)
    run_tiny(tmp_path, world, "r", overrides=GUARD)
    out = tmp_path / "outputs" / "r"
    oos = read_oos(out)
    assert oos.columns == [*p3.OOS_COLUMNS, "funding_last"] and read_ranks(out).height > 0  # 启用负费率保护：带上严格截至 t 的 funding_last
    assert_frame_equal(oos.select("timestamp", "symbol", "funding_last"), p3.funding_last_for(world.panel, oos, BTC_SYMBOL).sort(["timestamp", "symbol"]), check_exact=True)
    plain = tmp_path / "plain"
    run_tiny(plain, world, "r")  # 不启用保护：样本外预测的列集与 v1 完全相同，账本仍用未裁剪的真实收益列
    plain_oos = read_oos(plain / "outputs" / "r")
    assert plain_oos.columns == list(p3.OOS_COLUMNS) and plain_oos.height == oos.height > 0
    keys = ["timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok", "score"]
    assert_frame_equal(oos.select(keys), plain_oos.select(keys), check_exact=True)  # 同一批预测与未裁剪的裁判层列：只多出 funding_last
    assert plain_oos.filter(pl.col("exec_ok"))["funding_hold"].is_not_null().all()


def test_future_funding_rates_never_change_a_sections_own_weights(tmp_path, world, monkeypatch):
    """篡改信号时刻 t 之后（含它自己的持仓期 (t, t+25h]，即未来的 funding_hold）的资金费率：t 时刻的权重逐位不变。"""
    fake_training(monkeypatch)
    run_tiny(tmp_path / "base", world, "r", overrides=GUARD)
    base_out, hold_out = tmp_path / "base" / "outputs" / "r", tmp_path / "hold" / "outputs" / "r"
    weights = read_weights(base_out)
    first = weights["timestamp"].min()
    assert (weights["timestamp"].dt.hour() == 0).all() and weights["timestamp"].max() > first + 14 * 24 * H1
    window = (pl.col("timestamp") > first) & (pl.col("timestamp") <= first + 14 * 24 * H1)
    tampered = world.panel.with_columns(pl.when(window).then(pl.lit(-0.02)).otherwise(pl.col("funding_rate")).alias("funding_rate"))
    run_tiny(tmp_path / "hold", world, "r", panel=tampered, overrides=GUARD)
    other = read_weights(hold_out)
    own = pl.col("timestamp") == first
    assert_frame_equal(weights.filter(own), other.filter(own), check_exact=True)  # t 时刻的权重只依赖 t 及之前的资金费率
    keys = ["timestamp", "symbol", "score", "funding_last"]
    left, right = read_oos(base_out).filter(own), read_oos(hold_out).filter(own)
    assert_frame_equal(left.select(keys), right.select(keys), check_exact=True)
    assert (right["funding_hold"] < -0.3).all() and not left["funding_hold"].equals(right["funding_hold"])  # 正向对照：t 的持仓期资金费率变了
    nxt = other.filter(pl.col("timestamp") > first)["timestamp"].min()  # 下一个调仓截面：funding_last = −2% → 全部被拦
    assert nxt <= first + 14 * 24 * H1
    ranks = read_ranks(hold_out)
    assert banned_at_time(ranks, nxt) == set(ranks.filter(pl.col("timestamp") == nxt)["symbol"].to_list())
    assert set(other.filter(pl.col("timestamp") == nxt).filter(pl.col("side") == -1)["symbol"].to_list()) <= set(weights.filter(own)["symbol"].to_list())  # 不再新开空


def test_tampering_funding_at_or_before_the_section_flips_the_guard_there(tmp_path, world, monkeypatch):
    """对照：把 t 时刻及之前的资金费率改成极端负值 → t 时刻的空头候选全被拦（说明用的是 funding_last 本身）。"""
    fake_training(monkeypatch)
    run_tiny(tmp_path / "base", world, "r", overrides=GUARD)
    base_out, past_out = tmp_path / "base" / "outputs" / "r", tmp_path / "past" / "outputs" / "r"
    weights = read_weights(base_out)
    first = weights["timestamp"].min()
    assert weights.filter(pl.col("timestamp") == first).filter(pl.col("side") == -1).height > 0  # 原本第一个截面新开了空头
    past = (pl.col("timestamp") > first - 4 * H1) & (pl.col("timestamp") <= first)
    tampered = world.panel.with_columns(pl.when(past).then(pl.lit(-0.02)).otherwise(pl.col("funding_rate")).alias("funding_rate"))
    run_tiny(tmp_path / "past", world, "r", panel=tampered, overrides=GUARD)
    other = read_weights(past_out)
    assert other["timestamp"].min() == first  # 成员与调仓截面不受资金费率影响
    assert other.filter(pl.col("timestamp") == first).filter(pl.col("side") == -1).height == 0  # funding_last = −2% < 0.01% → 一个都不开
    ranks = read_ranks(past_out)
    everyone = set(ranks.filter(pl.col("timestamp") == first)["symbol"].to_list())
    assert len(everyone) > 15 and banned_at_time(ranks, first) == everyone
    assert banned_at_time(read_ranks(base_out), first) <= everyone


# --------------------------------------------------------------------------------------
# 6. 复用样本外预测（--reuse-predictions）与裁判层重放
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def runs(tmp_path_factory, world) -> SimpleNamespace:
    """一次真实训练（无保护，4 折），再复用它的样本外预测得到带保护的运行。"""
    root = tmp_path_factory.mktemp("p35_reuse")
    source = run_tiny(root, world, "src")
    guarded = run_tiny(root, world, "guarded", overrides=GUARD, reuse_predictions=root / "outputs" / "src")
    return SimpleNamespace(root=root, source=source, guarded=guarded, src_dir=root / "outputs" / "src")


def test_reuse_never_trains_and_reproduces_the_guarded_run(tmp_path, world, runs, monkeypatch):
    calls = fake_training(monkeypatch)  # 任何一次训练都会留下记录
    again = run_tiny(tmp_path, world, "again", overrides=GUARD, reuse_predictions=runs.src_dir)
    assert calls == [] and again["phase3"]["n_folds"] == 4
    assert metrics_of(again) == metrics_of(runs.guarded)
    assert [row["resumed"] for row in again["results"]["offset_0"]["folds"]] == [True] * 4
    info = again["phase3"]
    assert info["n_folds_trained"] == 0 and info["fingerprint"] == runs.source["phase3"]["fingerprint"]
    assert Path(info["reused_predictions"]["source_dir"]) == runs.src_dir and info["reused_predictions"]["source_run_id"] == "src"
    assert info["reused_predictions"]["source_fingerprint"] == info["fingerprint"]
    assert runs.source["phase3"]["reused_predictions"] is None and runs.source["phase3"]["n_folds_trained"] == 4
    assert fold_rows(again) == fold_rows(runs.source)  # 训练信息原样带过来：逐折的最优轮与验证指标与源运行相同
    assert [row["resumed"] for row in runs.source["results"]["offset_0"]["folds"]] == [False] * 4
    markdown = (tmp_path / "reports" / "again" / "summary.md").read_text(encoding="utf-8")
    assert "样本外预测复用自" in markdown and "本次未训练" in markdown


def test_reusing_with_the_same_portfolio_reproduces_the_source(tmp_path, world, runs, monkeypatch):
    calls = fake_training(monkeypatch)
    same = run_tiny(tmp_path, world, "same", reuse_predictions=runs.src_dir)
    assert calls == [] and same["phase3"]["n_folds_trained"] == 0
    assert metrics_of(same) == metrics_of(runs.source)  # 只有输出目录不同的配置：结果与源运行逐项相同


def test_reuse_keeps_checkpoints_so_that_resume_still_works(tmp_path, world, runs, monkeypatch):
    calls = fake_training(monkeypatch)
    run_tiny(tmp_path, world, "r", overrides=GUARD, reuse_predictions=runs.src_dir)
    out = tmp_path / "outputs" / "r"
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [f"fold_{i:02d}.pt" for i in range(4)]
    assert sorted(p.name for p in (out / "fold_oos").iterdir()) == [f"oos_fold_{i:02d}.parquet" for i in range(4)]
    resumed = run_tiny(tmp_path, world, "r", overrides=GUARD, resume=True)
    assert calls == [] and resumed["phase3"]["n_folds_trained"] == 0 and resumed["phase3"]["reused_predictions"] is None
    assert metrics_of(resumed) == metrics_of(runs.guarded)


def test_reuse_refuses_a_mismatched_fingerprint(tmp_path, world, runs, monkeypatch):
    fake_training(monkeypatch)
    for path, value in (
        ("phase3.train.lr", 1e-4), ("phase3.train.val_metric", "ls_net_sharpe"), ("phase3.sample.target_transform", "vol_scaled_net"),
        ("phase3.loss.mode", "portfolio_pnl"), ("run.seed", 7),
    ):
        with pytest.raises(ValueError, match="指纹"):
            run_tiny(tmp_path, world, "bad", overrides={**GUARD, path: value}, reuse_predictions=runs.src_dir)
    assert not (tmp_path / "reports" / "bad").exists() and not (tmp_path / "outputs" / "bad" / "fold_oos").exists()


def test_reuse_refuses_predictions_for_other_offsets(tmp_path, world, runs, monkeypatch):
    fake_training(monkeypatch)
    with pytest.raises(ValueError, match="不一致"):  # 源运行只评了 offset 0
        run_tiny(tmp_path, world, "bad", overrides={**GUARD, "phase3.offsets": [12]}, reuse_predictions=runs.src_dir)


def test_reuse_accepts_a_source_with_extra_offsets(tmp_path, world, monkeypatch):
    fake_training(monkeypatch)
    wide = run_tiny(tmp_path / "wide", world, "wide", overrides={"phase3.offsets": [0, 12]})
    narrow = run_tiny(tmp_path / "narrow", world, "narrow", reuse_predictions=tmp_path / "wide" / "outputs" / "wide")
    assert narrow["oos_offsets_hours"] == [0] and metrics_of(narrow, 0) == metrics_of(wide, 0)
    kept = pl.read_parquet(tmp_path / "narrow" / "outputs" / "narrow" / "fold_oos" / "oos_fold_00.parquet")
    assert kept["timestamp"].dt.hour().unique().to_list() == [0]


def test_reuse_refuses_a_missing_source_or_a_corrupted_checkpoint(tmp_path, world, runs, monkeypatch):
    fake_training(monkeypatch)
    with pytest.raises(ValueError, match="无法复用第 0 折"):
        run_tiny(tmp_path / "empty", world, "bad", overrides=GUARD, reuse_predictions=tmp_path / "nothing")
    broken = tmp_path / "broken"
    shutil.copytree(runs.src_dir, broken / "src")
    (broken / "src" / "checkpoints" / "fold_02.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="无法复用第 2 折"):
        run_tiny(broken, world, "bad", overrides=GUARD, reuse_predictions=broken / "src")


def test_short_guard_grid_and_replay_portfolio_reproduce_the_run_summaries(tmp_path, world, runs):
    base = p3.load_phase3_params(tiny_config(tmp_path), run_id="unit")
    guarded = p3.load_phase3_params(tiny_config(tmp_path, **GUARD), run_id="unit")
    settings = p3.short_guard_grid(base, guarded, skip=5)
    assert [name for name, _ in settings] == ["skip=0、无保护", "skip=0、双保护", "skip=5、无保护", "skip=5、双保护"]
    assert [(p.portfolio.short_rank_skip, p.portfolio.short_min_funding, p.portfolio.short_max_vol_rank) for _, p in settings] == [
        (0, None, None), (0, 0.0001, 0.6), (5, None, None), (5, 0.0001, 0.6),
    ]
    rows = p3.replay_portfolio(runs.src_dir, settings, panel=world.panel)
    assert [(row["setting"], row["offset_hours"]) for row in rows] == [(name, 0) for name, _ in settings]
    for row, reference in zip(rows[:2], (runs.source, runs.guarded), strict=True):  # 前两组就是那两次运行
        for key in METRIC_KEYS:
            assert row["metrics"][key] == metrics_of(reference)[key], key
    assert rows[1]["metrics"]["realized_btc_beta"] is not None  # 给了面板：市场暴露照常算出
    assert rows[2]["metrics"]["legs"]["short"]["sum_price_pnl"] != rows[0]["metrics"]["legs"]["short"]["sum_price_pnl"]  # 跳过极值改变了空头腿
    with pytest.raises(ValueError, match="skip 必须"):
        p3.short_guard_grid(base, guarded, skip=0)
    with pytest.raises(FileNotFoundError, match="不是一次完整运行"):
        p3.replay_portfolio(tmp_path / "empty", settings, panel=world.panel)
    funding_only = p3.load_phase3_params(tiny_config(tmp_path, **{"judge.portfolio.short_min_funding": -0.0003}), run_id="unit")
    with pytest.raises(ValueError, match="需要面板"):
        p3.replay_portfolio(runs.src_dir, [("x", funding_only)], panel=None)
    assert p3.replay_portfolio(runs.src_dir, [("x", base)], panel=None)[0]["metrics"]["sharpe"] == metrics_of(runs.source)["sharpe"]


def test_short_guard_diagnostic_replays_four_settings_from_the_run_snapshots(tmp_path, world, runs):
    """空头毒区诊断入口（横向对比报告用）：两份配置取自两次运行入库的配置快照；skip=0 的两组逐项复现这两次运行。"""
    diagnostic = p3.short_guard_diagnostic(
        runs.root / "reports", runs.root / "outputs", source="src", guarded="guarded", panel=world.panel
    )
    assert (diagnostic["source_run_id"], diagnostic["skip"]) == ("src", p3.DIAGNOSTIC_SKIP)
    rows = diagnostic["rows"]
    assert [(row["setting"], row["offset_hours"], row["short_rank_skip"]) for row in rows] == [
        ("skip=0、无保护", 0, 0), ("skip=0、双保护", 0, 0), ("skip=5、无保护", 0, 5), ("skip=5、双保护", 0, 5),
    ]
    assert [row["short_min_funding"] for row in rows] == [None, 0.0001, None, 0.0001]  # 阈值来自各自运行的配置快照
    assert [row["short_max_vol_rank"] for row in rows] == [None, 0.6, None, 0.6]
    for row, reference in zip(rows[:2], (runs.source, runs.guarded), strict=True):  # 前两组就是那两次运行本身
        for key in METRIC_KEYS:
            assert row["metrics"][key] == metrics_of(reference)[key], key
    assert rows[2]["metrics"]["legs"]["short"]["sum_price_pnl"] != rows[0]["metrics"]["legs"]["short"]["sum_price_pnl"]
    assert p3.DIAGNOSTIC_RUNS == ("p35_stf_pnl_loss", "p35_stf_pnl_guarded")  # 正式诊断复用的两次运行
    with pytest.raises(FileNotFoundError, match="config_snapshot.yaml"):
        p3.short_guard_diagnostic(tmp_path, runs.root / "outputs", source="missing", guarded="guarded", panel=world.panel)


def test_replay_keeps_the_funding_guard_on_at_every_offset(tmp_path, world, monkeypatch):
    """两个相位的重放：每个相位都要拼上自己的 funding_last。

    回归：缓存只按第一个相位的截面算时，第二个相位一行都拼不上，资金费率保护在那里悄悄失效（只剩波动率保护）。
    """
    fake_training(monkeypatch)
    wide = run_tiny(tmp_path, world, "wide", overrides={"phase3.offsets": [0, 12]})
    guarded = run_tiny(
        tmp_path, world, "guarded", overrides={**GUARD, "phase3.offsets": [0, 12]}, reuse_predictions=tmp_path / "outputs" / "wide"
    )
    plain_params = p3.load_phase3_params(tiny_config(tmp_path, **{"phase3.offsets": [0, 12]}), run_id="unit")
    guard_params = p3.load_phase3_params(tiny_config(tmp_path, **GUARD, **{"phase3.offsets": [0, 12]}), run_id="unit")
    settings = p3.short_guard_grid(plain_params, guard_params, skip=5)
    rows = p3.replay_portfolio(tmp_path / "outputs" / "wide", settings, panel=world.panel)
    assert [(row["setting"], row["offset_hours"]) for row in rows] == [(name, offset) for name, _ in settings for offset in (0, 12)]
    for position, reference in ((0, wide), (1, guarded)):  # skip=0 的两组在两个相位上逐项等于那两次运行
        for j, offset in enumerate((0, 12)):
            for key in METRIC_KEYS:
                assert rows[position * 2 + j]["metrics"][key] == metrics_of(reference, offset)[key], key
    for j, offset in enumerate((0, 12)):  # 同一个 skip 下，双保护在两个相位上都确实改变了空头腿（否则上面的相等说明不了什么）
        assert rows[2 + j]["metrics"]["legs"]["short"] != rows[j]["metrics"]["legs"]["short"], offset
        assert rows[6 + j]["metrics"]["legs"]["short"] != rows[4 + j]["metrics"]["legs"]["short"], offset


# --------------------------------------------------------------------------------------
# 7. 指纹与三份锁定配置
# --------------------------------------------------------------------------------------
def flatten(node: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in node.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def test_fingerprint_tracks_the_v2_keys_and_ignores_the_portfolio(world):
    params = p3.load_phase3_params(tiny_config(Path("unused")), run_id="unit")
    panel, macro = world.panel, world.macro_daily
    mark = p3.fingerprint(params, panel, macro)
    assert len(mark) == 16 and mark == p3.fingerprint(params, panel, macro)
    changed = [
        replace(params, sample=replace(params.sample, target_transform="vol_scaled_net")),
        replace(params, sample=replace(params.sample, train_stride_hours=6)),
        replace(params, train=replace(params.train, val_metric="ls_net_sharpe")),
        replace(params, train=replace(params.train, max_epochs=12)),
        replace(params, loss=replace(params.loss, mode="portfolio_pnl")),
        replace(params, loss=replace(params.loss, net_huber_weight=0.25)),
        replace(params, loss=replace(params.loss, pnl_tau=0.5)),
        replace(params, loss=replace(params.loss, pnl_downside_weight=0.3)),
        replace(params, loss=replace(params.loss, pnl_ret_clip=(-0.4, 0.9))),
        replace(params, model=replace(params.model, dropout=0.25)),
    ]
    assert all(p3.fingerprint(other, panel, macro) != mark for other in changed)
    same = [  # 组合、成本与输出位置不参与训练：指纹不变
        replace(params, portfolio=replace(params.portfolio, short_min_funding=-0.0003, short_max_vol_rank=0.8, short_rank_skip=5)),
        replace(params, cost=replace(params.cost, fee_one_way=0.001)), replace(params, run_id="other"),
    ]
    assert all(p3.fingerprint(other, panel, macro) == mark for other in same)


def test_locked_v2_configs_follow_the_spec(world):
    v1 = flatten(load_config(REPO_ROOT / "configs" / "p3_stf_s2_only.yaml"))
    flat = {name: flatten(load_config(REPO_ROOT / "configs" / f"{name}.yaml")) for name in V2_CONFIGS}
    run1, run2, run3 = (flat[name] for name in V2_CONFIGS)
    assert set(v1) <= set(run1) <= set(run2) <= set(run3)  # Run 1 仍是 IC + Huber（不带 portfolio_pnl 的四个超参）；Run 1、2 不开空头保护
    assert set(run2) - set(run1) == {"phase3.loss.pnl_tau", "phase3.loss.pnl_var_weight", "phase3.loss.pnl_downside_weight", "phase3.loss.pnl_ret_clip"}
    assert set(run3) - set(run2) == {"judge.portfolio.short_min_funding", "judge.portfolio.short_max_vol_rank"}
    assert sorted(key for key in run1 if run1[key] != v1.get(key)) == [  # Run 1 相对 v1：训练动力学 + 目标变换 + 早停指标
        "phase3.loss.mode", "phase3.model.dropout", "phase3.sample.target_transform", "phase3.sample.train_stride_hours",
        "phase3.train.lr", "phase3.train.max_epochs", "phase3.train.val_metric", "phase3.train.weight_decay", "run.name",
    ]
    assert sorted(key for key in run2 if run2[key] != run1.get(key)) == [  # Run 2 相对 Run 1：只把损失换成 portfolio_pnl
        "phase3.loss.mode", "phase3.loss.net_huber_weight", "phase3.loss.pnl_downside_weight", "phase3.loss.pnl_ret_clip",
        "phase3.loss.pnl_tau", "phase3.loss.pnl_var_weight", "run.name",
    ]
    assert sorted(key for key in run3 if run3[key] != run2.get(key)) == [  # Run 3 相对 Run 2：只开两个空头保护
        "judge.portfolio.short_max_vol_rank", "judge.portfolio.short_min_funding", "run.name",
    ]
    loaded = {name: p3.load_phase3_params(load_config(REPO_ROOT / "configs" / f"{name}.yaml"), run_id=name) for name in V2_CONFIGS}
    for name, p in loaded.items():
        assert p.run_name == name and p.seed == 42
        assert (p.eval_start, p.eval_end) == (datetime(2022, 12, 1, tzinfo=UTC), datetime(2026, 11, 30, 23, tzinfo=UTC))
        assert p.offsets == (0, 12) and p.freq_hours == MAIN_HORIZON == p.label.hold_hours and p.pretrain.enabled is False
        assert p.label == lb.LabelParams(hold_hours=24, exec_price="open", vol_window_bars=168, eps=1e-8, target_mode="net_funding")
        assert p.universe == un.UniverseParams(top_n=60) and p.n_symbols_max == 60 and p.aux_horizons == (8, 72)
        assert p.split == SplitParams(train_months=12, max_train_months=36, test_months=3, step_months=3, embargo_hours=72)
        # docs/PHASE3_V2_SPEC.md 1.4 的事前锁定超参
        assert p.sample == SampleParams(train_stride_hours=6, target_transform="vol_scaled_net")
        assert p.model == ModelParams(dropout=0.25)  # 其余维度与 v1 逐项相同
        assert p.train == TrainParams(max_epochs=12, patience=3, lr=2e-4, weight_decay=0.03, val_metric="ls_net_sharpe")
        assert p.cost == bt.CostParams(fee_one_way=0.0008, stress_levels=(0.0005, 0.0008, 0.001, 0.0015))
    portfolio = dict(exit_k=20, weighting="inv_vol", score_ema_alpha=0.5)
    assert loaded[V2_CONFIGS[0]].portfolio == pf.PortfolioParams(**portfolio) == loaded[V2_CONFIGS[1]].portfolio
    assert loaded[V2_CONFIGS[2]].portfolio == pf.PortfolioParams(**portfolio, short_min_funding=-0.0003, short_max_vol_rank=0.80)
    assert loaded[V2_CONFIGS[0]].loss == LossParams()
    assert loaded[V2_CONFIGS[1]].loss == loaded[V2_CONFIGS[2]].loss == PNL
    # 指纹：Run 3 与 Run 2 的训练完全相同（只有组合不同），所以能复用；Run 1 的损失不同
    marks = {name: p3.fingerprint(p, world.panel, world.macro_daily) for name, p in loaded.items()}
    assert marks[V2_CONFIGS[1]] == marks[V2_CONFIGS[2]] != marks[V2_CONFIGS[0]]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("phase3", "sample", "target_transform"), "rank_gauss", "target_transform"),
        (("phase3", "train", "val_metric"), "calmar", "val_metric"),
        (("phase3", "loss", "mode"), "rank_ic", "mode"),
        (("phase3", "loss", "pnl_tau"), 0.0, "pnl_tau"),
        (("phase3", "loss", "pnl_ret_clip"), [0.5, -0.5], "pnl_ret_clip"),
        (("judge", "portfolio", "short_max_vol_rank"), 1.5, "short_max_vol_rank"),
        (("judge", "portfolio", "short_rank_skip"), -2, "short_rank_skip"),
    ],
)
def test_invalid_v2_config_values_are_rejected(path, value, message):
    cfg = tiny_config(Path("unused"))
    set_path(cfg, ".".join(path), value)
    with pytest.raises(ValueError, match=message):
        p3.load_phase3_params(cfg, run_id="unit")


# --------------------------------------------------------------------------------------
# 8. 冒烟：三份 v2 配置的全链路（合成面板，CPU）
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def smoke(tmp_path_factory) -> SimpleNamespace:
    """Run 1、Run 2 各自训练，Run 3 复用 Run 2 的样本外预测（与正式实验相同的调用方式）。"""
    root = tmp_path_factory.mktemp("p35_smoke")

    def config(name: str) -> dict:
        cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / f"{name}.yaml"))
        cfg["run"].update(output_dir=str(root / "outputs"), reports_dir=str(root / "reports"))
        return cfg

    summaries = {name: p3.run_phase3(config(name), smoke=True, device="cpu", run_id=name, console=Console(quiet=True)) for name in V2_CONFIGS[:2]}
    summaries[V2_CONFIGS[2]] = p3.run_phase3(
        config(V2_CONFIGS[2]), smoke=True, device="cpu", run_id=V2_CONFIGS[2], reuse_predictions=root / "outputs" / V2_CONFIGS[1],
        console=Console(quiet=True),
    )
    return SimpleNamespace(root=root, summaries=summaries)


def test_smoke_test_runs_the_v2_configs_end_to_end(smoke):
    for name, summary in smoke.summaries.items():
        assert summary["smoke"] is True and summary["data"]["source"] == "synthetic" and summary["run_name"] == name
        info = summary["phase3"]
        assert info["n_folds"] == 2 and info["device"] == "cpu" and info["peak_vram_mib"] == 0.0
        assert info["sample"]["target_transform"] == "vol_scaled_net" and info["train"]["val_metric"] == "ls_net_sharpe"
        assert info["train"]["max_epochs"] == 2 and info["pretrain"]["enabled"] is False  # 冒烟只缩小尺寸，不改实验开关
        out = smoke.root / "outputs" / name
        assert {p.name for p in out.iterdir()} == RUN_FILES | {"offset_0", "offset_12"}
        folds = pl.read_csv(out / "folds.csv", try_parse_dates=True)
        assert folds.columns == [*p3.FOLD3_SCHEMA, "offset_hours"] and folds.height == 4
        assert folds["valid_metric"].dtype == pl.Float64 and folds.select(pl.col("valid_metric").is_finite().all()).item()
        markdown = (out / "summary.md").read_text(encoding="utf-8")
        for text in ("阶段三 Crypto-STF 样本外报告", "非对称波动率缩放标签", "按验证集多空净收益夏普早停", "验证多空净收益夏普", "dropout 0.25"):
            assert text in markdown, text
        for offset in (0, 12):
            result = summary["results"][f"offset_{offset}"]
            assert len(result["stress"]) == 4 and all(row["epochs_run"] <= 2 for row in result["folds"])
            assert all(math.isfinite(row["valid_metric"]) and math.isfinite(row["valid_rank_ic"]) for row in result["folds"])
    first, second, third = (smoke.summaries[name] for name in V2_CONFIGS)
    assert first["phase3"]["loss"]["mode"] == "ic_huber" and second["phase3"]["loss"] == third["phase3"]["loss"]
    assert "可微 Dollar-Neutral 组合净收益损失" in (smoke.root / "outputs" / V2_CONFIGS[1] / "summary.md").read_text(encoding="utf-8")
    assert "可微 Dollar-Neutral 组合净收益损失" not in (smoke.root / "outputs" / V2_CONFIGS[0] / "summary.md").read_text(encoding="utf-8")
    assert first["phase3"]["fingerprint"] != second["phase3"]["fingerprint"] == third["phase3"]["fingerprint"]
    for name in V2_CONFIGS[:2]:
        assert smoke.summaries[name]["phase3"]["n_folds_trained"] == 2 and smoke.summaries[name]["phase3"]["reused_predictions"] is None
    assert not (smoke.root / "reports").exists()  # 冒烟汇总不进随代码入库的目录


def test_smoke_run3_reuses_run2_predictions_and_applies_the_guards(smoke):
    third = smoke.summaries[V2_CONFIGS[2]]
    reused = third["phase3"]["reused_predictions"]
    assert third["phase3"]["n_folds_trained"] == 0 and reused["source_run_id"] == V2_CONFIGS[1]
    assert Path(reused["source_dir"]) == smoke.root / "outputs" / V2_CONFIGS[1] and reused["source_fingerprint"] == third["phase3"]["fingerprint"]
    source, out = (smoke.root / "outputs" / name for name in V2_CONFIGS[1:])  # Run 2（被复用的源）与 Run 3（带保护）
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == ["fold_00.pt", "fold_01.pt"]
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    for text in ("空头新开仓 funding_last 下限 = -0.0003", "空头新开仓波动率百分位上限 = 0.8", "样本外预测复用自", "本次未训练"):
        assert text in markdown, text
    for offset in (0, 12):
        folder = f"offset_{offset}"
        assert pl.read_parquet(out / folder / "oos_predictions.parquet").columns == [*p3.OOS_COLUMNS, "funding_last"]
        plain = pl.read_parquet(source / folder / "oos_predictions.parquet")
        assert plain.columns == list(p3.OOS_COLUMNS)
        assert_frame_equal(  # 同一批分数
            pl.read_parquet(out / folder / "oos_predictions.parquet").select("timestamp", "symbol", "score"), plain.select("timestamp", "symbol", "score"), check_exact=True
        )
        guarded = pl.read_csv(out / folder / "portfolio_weights.csv", try_parse_dates=True)
        assert guarded.height > 100 and not guarded.equals(pl.read_csv(source / folder / "portfolio_weights.csv", try_parse_dates=True))
        ranks = pl.read_csv(out / folder / "rank_scores.csv", try_parse_dates=True)
        assert ranks["no_enter_short"].mean() > 0.05  # 波动率最高的约 20% 不新开空
    assert [row["resumed"] for row in third["results"]["offset_0"]["folds"]] == [True, True]


def test_reuse_predictions_cli(tmp_path, smoke):
    """真实的命令行入口：Run 3 的配置 + ``--reuse-predictions`` 指向 Run 2 的冒烟产物（冒烟模式下不读本地数据），不训练。"""
    config = tmp_path / "config.yaml"
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / f"{V2_CONFIGS[2]}.yaml"))
    cfg["run"].update(output_dir=str(tmp_path / "outputs"), reports_dir=str(tmp_path / "reports"))
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "run_phase3.py"), "--config", str(config), "--device", "cpu",
            "--run-id", "cli", "--smoke-test", "--reuse-predictions", str(smoke.root / "outputs" / V2_CONFIGS[1]),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    assert "复用" in done.stdout and "本次训练 0/2 折" in done.stdout and "Traceback" not in done.stderr
    out = tmp_path / "outputs" / "cli"
    assert {p.name for p in out.iterdir()} == RUN_FILES | {"offset_0", "offset_12"}
    assert not (tmp_path / "reports").exists()  # 冒烟汇总不进随代码入库的目录
    snapshot = yaml.safe_load((out / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert (snapshot["resolved"]["portfolio"]["short_min_funding"], snapshot["resolved"]["portfolio"]["short_max_vol_rank"]) == (-0.0003, 0.8)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["phase3"]["n_folds_trained"] == 0 and summary["phase3"]["reused_predictions"]["source_run_id"] == V2_CONFIGS[1]
    for offset in (0, 12):  # 与进程内直接调用得到的 Run 3 冒烟结果逐项相同
        got = summary["results"][f"offset_{offset}"]["metrics"]
        assert {key: got[key] for key in METRIC_KEYS} == {key: value for key, value in smoke.summaries[V2_CONFIGS[2]]["results"][f"offset_{offset}"]["metrics"].items() if key in METRIC_KEYS}
