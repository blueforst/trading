"""阶段三模型、损失、数据集、训练与编排的单测（docs/PHASE3_STF_SPEC.md 第 6 节第 2 点）。

必测项：张量形状、**Padding Mask 严格隔离**（任意篡改 ``mask == False`` 位置的币种序列，所有有效币的输出差异严格为 0）、
FiLM 调制梯度流通、IC Loss 数值稳定性、``--smoke-test`` 命令行端到端。另覆盖：10 通道与手工实现一致（含裁剪）、
季度扩展滚动切分与 72h 隔离 / Purge、标签全部来自锁定的裁判层、梯度累积与整批等价、Stage 1 只更新时序编码器、
两份锁定配置的内容与校验、``--resume``。

全程只用合成面板（不读取本地面板、不联网），模型用缩小尺寸在 CPU 上跑；
防泄露扰动测试见 ``tests/test_phase3_anti_leakage.py``。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from torch import nn

import src.phase3 as p3
from src.config import REPO_ROOT, UTC, load_config
from src.data.macro import MACRO_FEATURES, MacroParams, add_macro_states, align_macro_hourly, make_synthetic_macro
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.dl import dataset as dsm
from src.dl.dataset import (
    CHANNELS,
    CHANNEL_NAMES,
    MAIN_HORIZON,
    TARGET_NAMES,
    PanelDataset,
    SampleParams,
    SequenceStore,
    SplitParams,
    add_future_log_vol,
    channel_frame,
    expanding_folds,
)
from src.dl.losses import LossParams, ic_usable, loss_normalizers, loss_terms, neg_pearson_ic, normalize_terms
from src.dl.model import ENCODER_PREFIXES, HEADS, MAIN_HEAD, ModelParams, STFModel, parameter_groups, patchify
from src.dl.pretrain import (
    PRETRAIN_ONLY_PREFIXES,
    PretrainParams,
    channel_scale,
    masked_patch_loss,
    pretrain_encoder,
    random_patch_mask,
)
from src.dl.train import (
    AMP_DTYPES,
    TrainParams,
    autocast,
    fit_fold,
    lr_schedule,
    peak_vram_mib,
    predict,
    setup_runtime,
    validation_rank_ic,
)
from src.judge import backtester as bt
from src.judge import labels as lb
from src.judge import metrics as mt
from src.judge import portfolio as pf
from src.judge import universe as un

H1 = timedelta(hours=1)
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
CPU = torch.device("cpu")
N_SYMBOLS, N_DAYS, SEQ_LEN = 24, 160, 32  # 24 个合约 × 160 天 → 2024-01 ~ 2024-06，共 6 个自然月
UNIVERSE = un.UniverseParams(top_n=20)
LABEL = lb.LabelParams(hold_hours=MAIN_HORIZON, target_mode="net_funding")
SPLIT = SplitParams(train_months=2, max_train_months=3, test_months=1, step_months=1, embargo_hours=72)
SAMPLE = SampleParams(train_stride_hours=2)
TINY = dict(  # 缩小尺寸：结构、前向与损失与正式模型完全相同，只为在 CPU 上快速跑完
    patch_len=8, stride=4, d_model=32, n_heads=4, dim_ff=32, dropout=0.0, n_temporal_layers=1, n_xs_layers=1, film_hidden=16,
)
CONFIGS = {"p3_stf_s2_only": False, "p3_stf_pretrain_s1s2": True}  # 配置名 → phase3.pretrain.enabled
MASK = torch.tensor([[1, 1, 1, 0, 0, 1], [0, 1, 0, 1, 1, 1], [1, 0, 1, 1, 0, 0]], dtype=torch.bool)


def tiny(**overrides) -> ModelParams:
    return ModelParams(seq_len=SEQ_LEN, **{**TINY, **overrides})


def train_params(**overrides) -> TrainParams:
    return TrainParams(
        **{"max_epochs": 2, "patience": 2, "micro_batch_size": 8, "grad_accum_steps": 2, "lr": 3e-3, "amp_dtype": "fp32", **overrides}
    )


def config_of(name: str = "p3_stf_s2_only") -> dict:
    return load_config(REPO_ROOT / "configs" / f"{name}.yaml")


def tiny_config(**overrides) -> dict:
    """正式配置的缩小版，与下面的 ``world`` 夹具一一对应（同一个币池、标签、切分、采样与模型尺寸）。"""
    cfg = copy.deepcopy(config_of())
    cfg["data"].update(start="2024-01-01", eval_start="2024-01-01", end="2024-06-10")
    cfg["judge"]["universe"]["top_n"] = N_SYMBOLS
    cfg["phase3"].update(seq_len=SEQ_LEN, n_symbols_max=N_SYMBOLS, offsets=[0], model=dict(TINY))
    cfg["phase3"]["splitter"].update(train_months=2, max_train_months=3, test_months=1, step_months=1)
    cfg["phase3"]["train"].update(max_epochs=1, patience=1, micro_batch_size=8, grad_accum_steps=2, lr=3e-3, amp_dtype="fp32")
    cfg["phase3"]["pretrain"].update(enabled=False, epochs=1, stride_hours=24)
    for path, value in overrides.items():
        node = cfg
        *parents, last = path.split(".")
        for key in parents:
            node = node[key]
        node[last] = value
    return cfg


def redirected(cfg: dict, root: Path) -> dict:
    """把产物目录指到临时目录：测试绝不写入仓库的 outputs/ 或 reports/。"""
    cfg = copy.deepcopy(cfg)
    cfg["run"]["output_dir"] = str(root / "outputs")
    cfg["run"]["reports_dir"] = str(root / "reports")
    return cfg


def stamps_of(dataset: PanelDataset) -> list[dt.datetime]:
    return dataset.section_frame()["timestamp"].to_list()


def average_ranks(values: np.ndarray) -> np.ndarray:
    """平均秩（并列取平均，从 1 起）。"""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def rank_norm(values: np.ndarray) -> np.ndarray:
    """裁判层的截面 RankNorm：``2 (rank − 0.5) / n − 1``。"""
    return 2.0 * (average_ranks(values) - 0.5) / len(values) - 1.0


def huber(error: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(error)
    return np.where(absolute <= delta, 0.5 * error**2, delta * (absolute - 0.5 * delta))


def garbage(kind: str, shape: tuple[int, ...]) -> torch.Tensor:
    if kind == "random":
        return torch.from_numpy(np.random.default_rng(7).normal(0.0, 5.0, shape).astype(np.float32))
    return torch.full(shape, {"huge": 1.0e6, "nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[kind])


def block_parameters(d: int, ff: int) -> int:
    """一个 Pre-Norm Transformer 层的参数个数：注意力的投影 + 两个 LayerNorm + 前馈。"""
    attention = 3 * d * d + 3 * d + d * d + d
    norms = 2 * (2 * d)
    feed_forward = d * ff + ff + ff * d + d
    return attention + norms + feed_forward


def expected_parameters(p: ModelParams) -> int:
    d, patches = p.d_model, p.n_patches
    encoder = p.patch_len * p.n_features * d + d + patches * d + d  # Patch 投影 + 位置编码 + [MASK] token
    return (
        encoder
        + p.n_temporal_layers * block_parameters(d, p.dim_ff)
        + 2 * d  # temporal_norm
        + d * p.patch_len * p.n_features
        + p.patch_len * p.n_features  # 重建头
        + 2 * d * d
        + d  # 池化
        + p.n_macro * p.film_hidden
        + p.film_hidden
        + p.film_hidden * 2 * d
        + 2 * d  # FiLM
        + p.n_xs_layers * block_parameters(d, p.dim_ff)
        + 2 * d  # xs_norm
        + len(HEADS) * (d + 1)  # 预测头
    )


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """一次构建：合成面板、对应的合成宏观日线、内存常驻数据集，以及裁判层的逐合约历史。"""
    panel = make_synthetic_panel(n_symbols=N_SYMBOLS, n_hours=24 * N_DAYS, seed=3)
    start, last = panel["timestamp"].min(), panel["timestamp"].max()
    macro_params = MacroParams(file=Path("unused.parquet"), start=(start - timedelta(days=130)).date(), end=last.date())
    macro_daily = add_macro_states(make_synthetic_macro(macro_params, seed=1), macro_params)
    dataset = PanelDataset.build(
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
        eval_end=last - timedelta(hours=LABEL.horizon_hours),
    )
    history = lb.add_volatility_scale(un.add_symbol_history(panel.sort(["symbol", "timestamp"]), UNIVERSE), LABEL)
    return SimpleNamespace(panel=panel, dataset=dataset, macro_daily=macro_daily, history=history, start=start)


# --------------------------------------------------------------------------------------
# 1. 模型
# --------------------------------------------------------------------------------------
def test_patchify_slices_patches_in_time_major_order():
    x = torch.arange(2 * 20 * 3, dtype=torch.float32).reshape(2, 20, 3)
    patches = patchify(x, patch_len=4, stride=2)
    assert patches.shape == (2, 9, 12)  # P = (20 − 4) // 2 + 1
    for s in range(2):
        for p in range(9):
            assert torch.equal(patches[s, p].reshape(4, 3), x[s, 2 * p : 2 * p + 4])
    assert ModelParams().n_patches == 41 and ModelParams(seq_len=64).n_patches == 15


def test_parameter_count_matches_the_documented_architecture():
    """规格书 3.1~3.4 给出的维度 → 逐项手算的参数个数（规格书标题里“约 3M~5M”是估计值，实际约 74 万）。"""
    full = ModelParams()
    assert STFModel(full).n_parameters == expected_parameters(full) == 739_477
    assert STFModel(ModelParams(seq_len=64)).n_parameters == expected_parameters(ModelParams(seq_len=64)) == 736_149
    assert STFModel(tiny()).n_parameters == expected_parameters(tiny())


def test_forward_shapes_and_heads():
    torch.manual_seed(0)
    params = tiny()
    model = STFModel(params).eval()
    x, macro = torch.randn(3, 7, SEQ_LEN, 10), torch.randn(3, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 1, 0], [1, 0, 1, 1, 0, 0, 1]], dtype=torch.bool)
    out = model(x, mask, macro)
    assert tuple(out) == HEADS and MAIN_HEAD == "pred_net_24h" and len(TARGET_NAMES) == len(HEADS)  # 目标与预测头按顺序一一对应
    assert all(value.shape == (3, 7) for value in out.values())
    assert all(torch.equal(value[~mask], torch.zeros_like(value[~mask])) for value in out.values())  # 无效位恒为 0
    tokens = model.encode(x.reshape(-1, SEQ_LEN, 10))
    assert tokens.shape == (21, params.n_patches, params.d_model)
    reconstructed = params.patch_len * params.n_features
    assert model.reconstruct_patches(tokens).shape == (21, params.n_patches, reconstructed)


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("kind", ["random", "huge", "nan", "inf", "-inf"])
def test_padding_is_strictly_isolated(mode, kind):
    """规格书的强制验证：任意篡改 ``mask == False`` 位置的币种序列，所有有效币的输出差异严格为 0（逐位相等）。"""
    torch.manual_seed(0)
    model = STFModel(tiny(dropout=0.3))  # 带 Dropout：训练模式下的随机流只取决于张量形状
    model.train(mode == "train")
    x, macro = torch.randn(3, 6, SEQ_LEN, 10), torch.randn(3, 4)

    def run(sequences: torch.Tensor) -> dict[str, torch.Tensor]:
        torch.manual_seed(123)
        return model(sequences, MASK, macro)

    base = run(x)
    tampered = x.clone()
    tampered[~MASK] = garbage(kind, (int((~MASK).sum()), SEQ_LEN, 10))
    again = run(tampered)
    for name in HEADS:
        assert torch.equal(base[name][MASK], again[name][MASK]), name
        assert torch.equal(again[name][~MASK], torch.zeros_like(again[name][~MASK])), name


def test_padding_isolation_has_teeth():
    """对照：去掉 key padding mask 后填充位的内容确实会串进有效币；改动一个有效币也会改变其他有效币（跨币种注意力在工作）。"""
    torch.manual_seed(0)
    params = tiny()
    model = STFModel(params).eval()
    x, macro = torch.randn(3, 6, SEQ_LEN, 10), torch.randn(3, 4)
    block = model.cross_sectional[0]
    hidden = torch.randn(3, 6, params.d_model)
    polluted = hidden.clone()
    polluted[~MASK] = 50.0
    with torch.no_grad():
        assert torch.equal(block(hidden, key_padding_mask=~MASK)[MASK], block(polluted, key_padding_mask=~MASK)[MASK])
        assert not torch.equal(block(hidden)[MASK], block(polluted)[MASK])
        moved = x.clone()
        moved[0, 0] += 0.5  # 第一个截面的一个有效币
        after = model(moved, MASK, macro)
        assert not torch.equal(model(x, MASK, macro)[MAIN_HEAD][0, 1], after[MAIN_HEAD][0, 1])


def test_film_starts_as_identity_then_gradient_flows_through_it():
    torch.manual_seed(0)
    model = STFModel(tiny())
    last = model.film[-1]
    assert torch.count_nonzero(last.weight) == 0 == torch.count_nonzero(last.bias)  # 最后一层零初始化
    x, macro, targets = torch.randn(3, 6, SEQ_LEN, 10), torch.randn(3, 4), torch.randn(3, 6, len(HEADS))
    with torch.no_grad():
        zero, given = model(x, MASK, torch.zeros(3, 4)), model(x, MASK, macro)
    assert all(torch.equal(zero[name][MASK], given[name][MASK]) for name in HEADS)  # 初始时 gamma = beta = 0：恒等调制

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    def backward(states: torch.Tensor) -> None:
        optimizer.zero_grad()
        terms = normalize_terms(loss_terms(model(x, MASK, states), targets, MASK, torch.ones(3), LossParams()), {"ic": 3.0, "huber": 18.0})
        torch.stack(list(terms.values())).sum().backward()

    backward(macro)
    assert torch.count_nonzero(last.weight.grad) > 0
    assert torch.count_nonzero(model.film[0].weight.grad) == 0  # 最后一层还是 0：梯度此刻到不了第一层
    optimizer.step()
    assert torch.count_nonzero(last.weight) > 0
    backward(macro)
    assert torch.count_nonzero(model.film[0].weight.grad) > 0  # 最后一层一旦非零，梯度就流通到第一层
    with torch.no_grad():
        zero, given = model(x, MASK, torch.zeros(3, 4)), model(x, MASK, macro)
    assert not torch.equal(zero[MAIN_HEAD][MASK], given[MAIN_HEAD][MASK])  # 输出开始依赖宏观状态


def test_forward_composition_matches_the_documented_formula():
    """时序编码 + 池化 → FiLM ``(1 + gamma) h + beta`` → 带 key padding mask 的跨币种层 → 各头，逐位一致。"""
    torch.manual_seed(0)
    params = tiny()
    model = STFModel(params).eval()
    nn.init.normal_(model.film[-1].weight, std=0.1)
    mask = torch.tensor([[1, 1, 0, 1, 1], [0, 1, 1, 1, 0]], dtype=torch.bool)
    x, macro = torch.randn(2, 5, SEQ_LEN, 10), torch.randn(2, 4)
    with torch.no_grad():
        tokens = model.encode(x.reshape(-1, SEQ_LEN, params.n_features))
        h_time = model.pool(torch.cat([tokens[:, -1], tokens.mean(dim=1)], dim=-1)).reshape(2, 5, -1)
        gamma, beta = model.film(macro).chunk(2, dim=-1)
        hidden = (1.0 + gamma.unsqueeze(1)) * h_time + beta.unsqueeze(1)
        for block in model.cross_sectional:
            hidden = block(hidden, key_padding_mask=~mask)
        hidden = model.xs_norm(hidden)
        expected = {name: head(hidden).squeeze(-1) for name, head in model.heads.items()}
        got = model(x, mask, macro)
    for name in HEADS:
        assert torch.equal(got[name], torch.where(mask, expected[name], torch.zeros(())))


def test_encoder_transfer_touches_only_the_temporal_encoder():
    torch.manual_seed(0)
    source, target = STFModel(tiny()), STFModel(tiny())
    before = {name: p.detach().clone() for name, p in target.named_parameters()}
    with torch.no_grad():
        for name, param in source.named_parameters():
            if name.startswith(ENCODER_PREFIXES):
                param.add_(1.0)
    state = source.encoder_state()
    assert set(state) == {name for name in source.state_dict() if name.startswith(ENCODER_PREFIXES)}
    assert not any(name.startswith(PRETRAIN_ONLY_PREFIXES) for name in state)
    target.load_encoder(state)
    for name, param in target.named_parameters():
        if name.startswith(ENCODER_PREFIXES):
            assert torch.equal(param, state[name]) and not torch.equal(param, before[name])
        else:  # 池化、FiLM、跨币种注意力、各预测头保持初始化状态
            assert torch.equal(param, before[name]), name
    with pytest.raises(ValueError, match="不匹配"):
        target.load_encoder({"heads.pred_net_24h.weight": target.heads[MAIN_HEAD].weight.detach().clone()})  # 多余的非编码器权重
    with pytest.raises(ValueError, match="不匹配"):
        target.load_encoder({name: tensor for name, tensor in state.items() if name != "patch_embed.weight"})


def test_parameter_groups_apply_decay_and_the_encoder_lr_mult():
    model = STFModel(tiny())
    names = {id(param): name for name, param in model.named_parameters()}
    plain = parameter_groups(model, weight_decay=0.01)
    assert all(group["lr_mult"] == 1.0 for group in plain)  # 没有预训练编码器：不区分学习率
    assert {id(param) for group in plain for param in group["params"]} == set(names)  # 每个参数恰好属于一组
    for group in plain:
        for param in group["params"]:  # 偏置、LayerNorm、位置编码、[MASK] token 不做权重衰减
            no_decay = param.ndim == 1 or names[id(param)] in ("pos_embed", "mask_token")
            assert group["weight_decay"] == (0.0 if no_decay else 0.01), names[id(param)]
    pretrained = parameter_groups(model, weight_decay=0.01, encoder_lr_mult=0.3)
    rates = {names[id(param)]: group["lr_mult"] for group in pretrained for param in group["params"]}
    assert set(rates) == set(names.values()) and set(rates.values()) == {0.3, 1.0}
    assert {name for name, mult in rates.items() if mult == 0.3} == {name for name in names.values() if name.startswith(ENCODER_PREFIXES)}


@pytest.mark.parametrize("kwargs", [{"d_model": 30}, {"dropout": 1.0}, {"n_temporal_layers": 0}, {"patch_len": 33}, {"n_heads": 3}])
def test_invalid_model_params_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ModelParams(seq_len=SEQ_LEN, **kwargs)


# --------------------------------------------------------------------------------------
# 2. 损失
# --------------------------------------------------------------------------------------
def test_neg_pearson_ic_matches_numpy():
    rng = np.random.default_rng(0)
    pred, target, valid = rng.normal(size=(6, 9)), rng.normal(size=(6, 9)), rng.random((6, 9)) > 0.3
    valid[:, 0] = True
    pred[~valid], target[~valid] = np.nan, np.inf  # 无效位上的 NaN / Inf 必须被忽略
    got = neg_pearson_ic(torch.tensor(pred, dtype=torch.float32), torch.tensor(target, dtype=torch.float32), torch.tensor(valid))
    assert got.dtype == torch.float32 and got.shape == (6,)
    for b in range(6):
        expected = -np.corrcoef(pred[b, valid[b]], target[b, valid[b]])[0, 1]
        assert got[b].item() == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_neg_pearson_ic_is_numerically_stable():
    ones, other = torch.ones(2, 4), torch.randn(2, 4)
    every = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    single = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    none = torch.zeros(2, 4, dtype=torch.bool)
    # 预测或目标在截面内没有差异（方差为 0）：IC 记 0，不是 NaN
    assert neg_pearson_ic(ones, other, every)[0].item() == 0.0 == neg_pearson_ic(other, ones, every)[0].item()
    assert neg_pearson_ic(other, other, single).tolist() == [0.0, 0.0]  # 有效币不足 2 个的截面
    assert torch.isfinite(neg_pearson_ic(torch.full((2, 4), float("nan")), other, none)).all()  # 整个截面都没有有效币
    assert ic_usable(every).tolist() == [True, False] and ic_usable(single).tolist() == [False, False]
    big = torch.tensor([[1.0e4, 2.0e4, 3.0e4, 4.0e4]], dtype=torch.float16)  # 平方和 1e16 远超 fp16 的上限：先转 float32 再算
    assert neg_pearson_ic(big, big.float(), torch.tensor([[True, True, True, True]])).item() == pytest.approx(-1.0)
    assert neg_pearson_ic(big, big.float(), torch.tensor([[True, True, True, False]])).item() == pytest.approx(-1.0)
    pred, target = torch.tensor([[1.0, 3.0, float("nan"), float("inf")]]), torch.tensor([[2.0, 4.0, float("-inf"), 1.0]])
    two = torch.tensor([[True, True, False, False]])
    assert neg_pearson_ic(pred, target, two).item() == pytest.approx(-1.0)
    assert loss_normalizers(two, torch.tensor([2.0])) == {"ic": 2.0, "huber": 4.0}
    assert loss_normalizers(every, torch.tensor([1.0, 2.0])) == {"ic": 1.0, "huber": 6.0}


def test_loss_terms_match_the_manual_weights():
    rng = np.random.default_rng(1)
    batch, width = 5, 8
    outputs = {name: torch.tensor(rng.normal(size=(batch, width)), dtype=torch.float32) for name in HEADS}
    targets = torch.tensor(rng.normal(size=(batch, width, len(HEADS))), dtype=torch.float32)
    valid = torch.tensor(rng.random((batch, width)) > 0.25)
    valid[:, :3] = True
    targets[~valid] = float("nan")
    weight = torch.tensor([0.5, 1.0, 2.0, 1.5, 1.0])
    params = LossParams()
    assert params.head_weights == (1.0, 0.25, 0.25, 0.20, 0.20) and params.net_huber_weight == 0.5
    terms = loss_terms(outputs, targets, valid, weight, params)
    assert set(terms) == {f"{name}.ic" for name in HEADS[:3]} | {f"{name}.huber" for name in HEADS}
    usable = (valid.sum(dim=1) >= 2).numpy()
    assert torch.isfinite(torch.stack(list(terms.values()))).all()  # 无效位上的 NaN 目标不传播
    for i, name in enumerate(HEADS):
        head_weight = params.weight_of[name]
        huber_weight = params.net_huber_weight if name.startswith("pred_net_") else 1.0
        error = np.where(valid.numpy(), outputs[name].numpy() - targets[..., i].numpy(), 0.0)
        manual = head_weight * huber_weight * (huber(error, params.huber_delta) * valid.numpy() * weight.numpy()[:, None]).sum()
        assert terms[f"{name}.huber"].item() == pytest.approx(manual, rel=1e-5, abs=1e-6), name
        if name.startswith("pred_net_"):
            ics = [-np.corrcoef(outputs[name][b][valid[b]].numpy(), targets[b, :, i][valid[b]].numpy())[0, 1] for b in range(batch)]
            manual_ic = head_weight * (weight.numpy()[usable] * np.array(ics)[usable]).sum()
            assert terms[f"{name}.ic"].item() == pytest.approx(manual_ic, rel=1e-5, abs=1e-6), name
    normalizers = loss_normalizers(valid, weight)
    assert normalizers == {
        "ic": pytest.approx(weight[torch.tensor(usable)].sum().item()),
        "huber": pytest.approx((weight * valid.sum(dim=1).float()).sum().item(), rel=1e-6),
    }
    zero = loss_terms(outputs, targets, valid, weight, LossParams(head_weights=(0.0, 0.25, 0.25, 0.20, 0.20)))
    assert zero["pred_net_24h.ic"].item() == 0.0 == zero["pred_net_24h.huber"].item()  # 权重为 0 的头不贡献损失
    normalized = normalize_terms(terms, normalizers)
    assert normalized["pred_net_24h.ic"].item() == pytest.approx(terms["pred_net_24h.ic"].item() / normalizers["ic"], rel=1e-6)
    assert normalized["pred_vol_24h.huber"].item() == pytest.approx(terms["pred_vol_24h.huber"].item() / normalizers["huber"], rel=1e-6)
    assert all(value.item() == 0.0 for value in normalize_terms(terms, {"ic": 0.0, "huber": 0.0}).values())


def test_gradient_accumulation_equals_a_full_batch():
    """各 micro-batch 共用整个优化器 batch 的归一化分母 → 累积梯度与整批一次算相同（只差浮点求和次序）。"""
    torch.manual_seed(0)
    batch, width = 8, 7
    weight = torch.tensor([0.3, 1.0, 2.0, 1.0, 0.5, 1.5, 1.0, 0.8])
    valid = torch.rand(batch, width) > 0.3
    valid[:, :4] = True
    targets = torch.randn(batch, width, len(HEADS))
    targets[~valid] = float("nan")
    params = LossParams()
    whole = torch.randn(batch, width, len(HEADS), requires_grad=True)

    def total(scores: torch.Tensor, rows: slice, normalizers: dict[str, float]) -> torch.Tensor:
        heads = {name: scores[rows, :, i] for i, name in enumerate(HEADS)}
        terms = loss_terms(heads, targets[rows], valid[rows], weight[rows], params)
        return torch.stack(list(normalize_terms(terms, normalizers).values())).sum()

    micro = [(0, 3), (3, 5), (5, 8)]
    shared = loss_normalizers(valid, weight)
    total(whole, slice(None), shared).backward()
    split = whole.detach().clone().requires_grad_(True)
    for lo, hi in micro:
        total(split, slice(lo, hi), shared).backward()
    torch.testing.assert_close(split.grad, whole.grad, rtol=1e-5, atol=1e-7)
    # 对照：如果错误地让每个 micro-batch 用自己的分母，梯度就不一样了（各段的有效币数不同）
    wrong = whole.detach().clone().requires_grad_(True)
    for lo, hi in micro:
        total(wrong, slice(lo, hi), loss_normalizers(valid[lo:hi], weight[lo:hi])).backward()
    assert not torch.allclose(wrong.grad, whole.grad, rtol=1e-3, atol=1e-5)


def test_invalid_loss_train_and_pretrain_params_are_rejected():
    with pytest.raises(ValueError, match="huber_delta"):
        LossParams(huber_delta=0.0)
    with pytest.raises(ValueError, match="head_weights"):
        LossParams(head_weights=(1.0, 0.25))
    with pytest.raises(ValueError, match="head_weights"):
        LossParams(head_weights=(0.0, 0.0, 0.0, 0.0, 0.0))


def test_total_loss_pushes_predictions_toward_the_target():
    """符号回归测试：沿总损失的负梯度走一步，主头与目标的截面相关（IC）必须上升。"""
    torch.manual_seed(0)
    params = LossParams()
    target = torch.randn(2, 12, len(HEADS))
    valid = torch.tensor([[True] * 12, [True] * 8 + [False] * 4])
    weight = torch.tensor([1.0, 0.5])
    scores = torch.randn(2, 12, len(HEADS), requires_grad=True)
    heads = {name: scores[..., i] for i, name in enumerate(HEADS)}
    terms = normalize_terms(loss_terms(heads, target, valid, weight, params), loss_normalizers(valid, weight))
    before = -neg_pearson_ic(heads[MAIN_HEAD], target[..., 0], valid)
    torch.stack(list(terms.values())).sum().backward()
    with torch.no_grad():
        stepped = (scores - 0.5 * scores.grad).detach()
    after = -neg_pearson_ic(stepped[..., 0], target[..., 0], valid)
    assert (after > before).all()
    raw = loss_terms(heads, target, valid, weight, params)
    for name in HEADS[:3]:  # 每一项的符号：.ic 项 = −IC 的加权和，.huber 项恒为正
        i = HEADS.index(name)
        usable = (valid.sum(dim=1) >= 2).float()
        expected = params.weight_of[name] * (weight * usable * neg_pearson_ic(heads[name], target[..., i], valid)).sum()
        assert raw[f"{name}.ic"].item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6), name
    assert all(value.item() > 0 for key, value in raw.items() if key.endswith(".huber"))
    with pytest.raises(ValueError, match="patience"):
        TrainParams(patience=0)
    with pytest.raises(ValueError, match="warmup_ratio"):
        TrainParams(warmup_ratio=1.0)
    with pytest.raises(ValueError, match="amp_dtype"):
        TrainParams(amp_dtype="fp8")
    with pytest.raises(ValueError, match="mask_ratio"):
        PretrainParams(mask_ratio=1.0)
    with pytest.raises(ValueError, match="stride_hours"):
        PretrainParams(stride_hours=0)
    with pytest.raises(ValueError, match="embargo_hours"):
        SplitParams(embargo_hours=0)
    with pytest.raises(ValueError, match="max_train_months"):
        SplitParams(train_months=6, max_train_months=3)
    with pytest.raises(ValueError, match="train_stride_hours"):
        SampleParams(train_stride_hours=0)
    with pytest.raises(ValueError, match="valid_fraction"):
        SampleParams(valid_fraction=1.0)
    with pytest.raises(ValueError, match="decay_half_life_days"):
        SampleParams(decay_half_life_days=0)


# --------------------------------------------------------------------------------------
# 3. 数据集
# --------------------------------------------------------------------------------------
def wild_bars(seed: int) -> tuple[pl.DataFrame, dict[str, list[dict]]]:
    """带极端值的 K 线：单根翻倍 / 腰斩、零成交额、缺资金费率、缺标记价、十字星、无效价格、BTC 缺线。"""
    rng = np.random.default_rng(seed)
    hours_of = {BTC_SYMBOL: [h for h in range(130) if h not in (50, 51)], "AAA/USDT:USDT": list(range(10, 120)), "BBB/USDT:USDT": list(range(120))}
    columns = ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate", "mark_close")
    rows: dict[str, list[dict]] = {}
    frames = []
    for symbol, hours in hours_of.items():
        rows[symbol] = []
        for h in hours:
            close = 100.0 * math.exp(rng.normal(0.0, 0.05))
            close *= 2.0 if h % 17 == 0 else (0.5 if h % 19 == 0 else 1.0)  # 单根翻倍 / 腰斩：log_ret_1h 触到 ±0.25
            if symbol == "AAA/USDT:USDT" and h == 77:
                close = 0.0  # 无效价格：对数收益缺失，记 0
            open_ = close * (1.04 if h % 5 == 0 else 0.97)
            high = max(open_, close) * (2.0 if h % 23 == 0 else 1.01)  # hl_range 触到 0.30
            low = min(open_, close) * (0.5 if h % 29 == 0 else 0.99)
            if h % 7 == 0:
                open_ = high = low = close  # 十字星：振幅为 0
            quote = 0.0 if h % 11 == 0 else (1.0e9 if h % 13 == 0 else 1.0e6)  # 成交额暴增 / 为零：log_vol_chg 触到 ±5
            rows[symbol].append(
                {
                    "hour": h,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "quote_volume": quote,
                    "taker_buy_quote_volume": None if h % 9 == 0 else (2.0 * quote if h % 4 == 0 else 0.6 * quote),
                    "funding_rate": None if h % 6 == 0 else (0.05 if h % 31 == 0 else (-0.005 if h % 3 == 0 else 0.0001)),
                    "mark_close": None if h % 8 == 0 else (close * 0.9 if h % 10 == 0 else close * 1.1),
                }
            )
        frames.append(
            pl.DataFrame(
                {
                    "symbol": pl.Series([symbol] * len(hours), dtype=pl.String),
                    "timestamp": pl.Series([T0 + h * H1 for h in hours], dtype=pl.Datetime("ms", "UTC")),
                    **{col: pl.Series([row[col] for row in rows[symbol]], dtype=pl.Float64) for col in columns},
                }
            )
        )
    return pl.concat(frames, how="vertical").sort(["symbol", "timestamp"]), rows


def manual_channels(rows: list[dict], btc_log_ret: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """10 个通道逐根 K 线的手工实现（math），返回 ``(裁剪后, 裁剪前的原始值)``。"""
    clipped, raw_all = [], []
    for t, row in enumerate(rows):
        previous = rows[t - 1]["close"] if t else None
        log_ret = 0.0 if previous is None or previous <= 0.0 or row["close"] <= 0.0 else math.log(row["close"]) - math.log(previous)
        span = row["high"] - row["low"]
        quote = row["quote_volume"] or 0.0
        window = [r["quote_volume"] or 0.0 for r in rows[max(0, t - 23) : t + 1]]  # 最近 24 根（不足 24 根用已有的）
        mark = row["mark_close"]
        raw = [
            log_ret,
            span / (row["close"] + dsm.EPS),
            (row["close"] - row["open"]) / (span + dsm.EPS),
            (row["high"] - max(row["open"], row["close"])) / (span + dsm.EPS),
            (min(row["open"], row["close"]) - row["low"]) / (span + dsm.EPS),
            math.log((quote + 1.0) / (sum(window) / len(window) + 1.0)),
            (row["taker_buy_quote_volume"] or 0.0) / (quote + dsm.EPS) - 0.5,
            (row["funding_rate"] or 0.0) * 100.0,
            ((row["close"] - mark) / (mark + dsm.EPS)) * 100.0 if mark is not None else 0.0,
            0.0 if previous is None or previous <= 0.0 or row["close"] <= 0.0 else log_ret - btc_log_ret.get(row["hour"], 0.0),
        ]
        raw_all.append(raw)
        clipped.append([min(max(value, low), high) for value, (_, low, high) in zip(raw, CHANNELS, strict=True)])
    return np.array(clipped), np.array(raw_all)


def test_channels_match_an_independent_implementation_with_clipping():
    frame, rows = wild_bars(3)
    compact = frame.sort(["symbol", "timestamp"])
    channels = channel_frame(compact, btc_symbol=BTC_SYMBOL)
    assert channels.columns[-len(CHANNEL_NAMES) :] == list(CHANNEL_NAMES) == [name for name, _, _ in CHANNELS]
    assert all(channels.schema[name] == pl.Float32 for name in CHANNEL_NAMES) and channels.height == compact.height
    btc = rows[BTC_SYMBOL]
    btc_log_ret = {row["hour"]: 0.0 if i == 0 else math.log(row["close"]) - math.log(btc[i - 1]["close"]) for i, row in enumerate(btc)}
    raws = []
    for symbol, bars in rows.items():
        part = channels.filter(pl.col("symbol") == symbol).sort("timestamp")
        expected, raw = manual_channels(bars, btc_log_ret)
        np.testing.assert_allclose(part.select(CHANNEL_NAMES).to_numpy(), expected, rtol=1e-5, atol=1e-7, err_msg=symbol)
        raws.append(raw)
    raw = np.vstack(raws)
    assert np.isfinite(channels.select(CHANNEL_NAMES).to_numpy()).all()
    # 通道下标 → 测试数据里确实触到的裁剪边界。log_vol_chg = ln((q + 1) / (mean24 + 1)) 的分母含当根，
    # 上限天然是 ln(24) < 5，所以只有下界 −5 触得到。
    touched = {0: "+-", 1: "+", 5: "-", 6: "+", 7: "+", 8: "+-", 9: "+-"}
    for index, bounds in touched.items():
        _, low, high = CHANNELS[index]
        if "+" in bounds:
            assert (raw[:, index] > high).any(), CHANNEL_NAMES[index]
        if "-" in bounds:
            assert (raw[:, index] < low).any(), CHANNEL_NAMES[index]
    # BTC 在 50、51 点缺线：rel_ret_btc_1h 退化为自身的对数收益
    bbb = channels.filter(pl.col("symbol") == "BBB/USDT:USDT").sort("timestamp")
    hours = ((bbb["timestamp"] - T0).dt.total_hours()).to_numpy()
    np.testing.assert_array_equal(bbb["rel_ret_btc_1h"].to_numpy()[np.isin(hours, [50, 51])], bbb["log_ret_1h"].to_numpy()[np.isin(hours, [50, 51])])
    assert (bbb["rel_ret_btc_1h"].to_numpy()[~np.isin(hours, [50, 51])] != bbb["log_ret_1h"].to_numpy()[~np.isin(hours, [50, 51])]).any()
    no_btc = channel_frame(compact.filter(pl.col("symbol") != BTC_SYMBOL), btc_symbol=BTC_SYMBOL)  # 面板里没有 BTC
    np.testing.assert_array_equal(no_btc["rel_ret_btc_1h"].to_numpy(), no_btc["log_ret_1h"].to_numpy())


def test_sequence_store_keeps_one_compact_copy_and_respects_symbol_boundaries():
    channels = np.random.default_rng(0).normal(size=(12, 10)).astype(np.float32)
    symbol_ids = np.array([0] * 5 + [1] * 7)
    store = SequenceStore(channels, symbol_ids, np.arange(12) * 3_600_000, seq_len=4)
    assert (store.n_rows, store.n_bytes) == (12, 12 * 10 * 4)
    assert np.shares_memory(store.channels, channels) and store._windows.shape == (9, 1, 4, 10)  # 只有一份通道矩阵，窗口是它的视图
    assert np.shares_memory(store._windows, store.channels) and store._windows.strides[-1] == 4
    window = store.windows(np.array([3, 4]))  # 取出时才拷贝
    np.testing.assert_array_equal(window[0], channels[0:4])
    np.testing.assert_array_equal(window[1], channels[1:5])
    assert store.has_window(np.arange(12)).tolist() == [False] * 3 + [True] * 2 + [False] * 3 + [True] * 4
    with pytest.raises(ValueError, match="完整窗口"):
        store.windows(np.array([6]))  # 第二个合约从第 5 行开始，历史不足
    with pytest.raises(ValueError, match="越界"):
        store.windows(np.array([12]))
    with pytest.raises(ValueError, match="NaN"):
        SequenceStore(np.full((6, 10), np.nan, dtype=np.float32), np.zeros(6, dtype=int), np.arange(6), seq_len=4)
    with pytest.raises(ValueError, match="排序"):
        SequenceStore(channels, symbol_ids[::-1], np.arange(12), seq_len=4)
    with pytest.raises(ValueError, match="行数"):
        SequenceStore(channels[:4], symbol_ids[:4], np.arange(4), seq_len=8)


def test_future_log_vol_matches_a_manual_time_exact_window():
    rng = np.random.default_rng(5)
    hours_of = {"AAA": list(range(101)), "BBB": [h for h in range(101) if not 30 <= h <= 35 and h != 60]}
    returns, frames = {}, []
    for symbol, hours in hours_of.items():
        log_close = np.log(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(hours)))))
        log_ret = np.r_[np.nan, np.diff(log_close)]
        returns[symbol] = dict(zip(hours, log_ret, strict=True))
        frames.append(
            pl.DataFrame(
                {
                    "symbol": pl.Series([symbol] * len(hours), dtype=pl.String),
                    "timestamp": pl.Series([T0 + h * H1 for h in hours], dtype=pl.Datetime("ms", "UTC")),
                    "log_ret_1h": pl.Series(log_ret).fill_nan(None),
                }
            )
        )
    history = pl.concat(frames, how="vertical").sort(["symbol", "timestamp"])
    for stride in (1, 2):
        got = {(s, t): v for s, t, v in add_future_log_vol(history, hold_hours=24, stride_hours=stride).rows()}
        expected = {}
        for symbol, hours in hours_of.items():
            present = {h: r for h, r in returns[symbol].items() if not np.isnan(r)}
            for t in hours:
                if t % stride:
                    continue
                window = [present[h] for h in range(t + 1, t + 25) if h in present]  # 按时间精确取 (t, t+24] 内实际存在的收益
                value = None
                if t + 24 <= hours[-1] and len(window) >= 2 and np.var(window, ddof=1) > 0:
                    value = math.log(np.std(window, ddof=1))
                expected[(symbol, T0 + t * H1)] = value
        assert got.keys() == expected.keys()
        for key, value in got.items():
            assert (value is None) == (expected[key] is None), key  # 缺线 / 末尾不足 24 小时 → null
            if value is not None:
                assert value == pytest.approx(expected[key], rel=1e-9), key


def test_expanding_folds_follow_the_quarterly_schedule():
    months = [(y, m) for y in range(2022, 2027) for m in range(1, 13) if (2022, 12) <= (y, m) <= (2026, 11)]
    params = SplitParams()
    floor = dt.datetime(2022, 12, 1, tzinfo=UTC)
    folds = expanding_folds(months, params, train_floor=floor)
    assert len(folds) == 12 and [fold.index for fold in folds] == list(range(12))
    for i, fold in enumerate(folds):
        first = months[12 + 3 * i]
        assert fold.test_start == dt.datetime(first[0], first[1], 1, tzinfo=UTC)  # 每季度一个测试窗
        assert fold.train_end == fold.test_start - timedelta(hours=72) and fold.n_test_months == 3
    assert [fold.train_start for fold in folds] == [floor] * 9 + [dt.datetime(2023, m, 1, tzinfo=UTC) for m in (3, 6, 9)]
    assert folds[0].test_start == dt.datetime(2023, 12, 1, tzinfo=UTC) and folds[-1].test_end == dt.datetime(2026, 12, 1, tzinfo=UTC)
    # 训练窗从 12 个月起逐折扩展 3 个月、到 36 个月封顶：折 0~8 的名义起点都在评估起点，之后逐季右移
    nominal = [months[max(0, 3 * i - 24)] for i in range(12)]
    assert [dt.datetime(year, month, 1, tzinfo=UTC) for year, month in nominal] == [fold.train_start for fold in folds]
    shorter = expanding_folds(months[:-1], params, train_floor=floor)  # 最后一个测试窗不足 3 个月
    assert len(shorter) == 12 and shorter[-1].n_test_months == 2 and shorter[-1].test_end == dt.datetime(2026, 11, 1, tzinfo=UTC)
    # 训练起点不早于地板：地板抬到 2023-04 后，前 10 折的起点被钉在地板上，之后才右移
    raised = expanding_folds(months, params, train_floor=dt.datetime(2023, 4, 1, tzinfo=UTC))
    assert [fold.train_start for fold in raised] == [dt.datetime(2023, 4, 1, tzinfo=UTC)] * 10 + [
        dt.datetime(2023, 6, 1, tzinfo=UTC), dt.datetime(2023, 9, 1, tzinfo=UTC)
    ]
    assert expanding_folds(months[:12], params, train_floor=floor) == []  # 不够一个训练窗：没有折


def test_fold_split_purges_and_embargoes(world):
    dataset = world.dataset
    stamps = stamps_of(dataset)
    longest = dataset.max_horizon + 1  # 信号 t 的标签右端 = t + 73h（72h 持有 + 1h 建仓）
    assert dataset.max_horizon == 72 and len(dataset.folds) == 4  # 2024-03 ~ 2024-06 各一个测试月
    for fold in dataset.folds:
        split = dataset.fold_split(fold)
        train_all = [i for i, t in enumerate(stamps) if fold.train_start <= t < fold.train_end and t + longest * H1 < fold.test_start]
        n_valid = max(1, round(dataset.sample.valid_fraction * len(train_all)))
        valid = train_all[-n_valid:]
        first_valid = stamps[valid[0]]
        cutoff = min(first_valid - dataset.sample.valid_gap_hours * H1, first_valid - longest * H1 - dt.timedelta(microseconds=1))
        train = [i for i in train_all if stamps[i] <= cutoff]
        test = [i for i, t in enumerate(stamps) if fold.test_start <= t < fold.test_end]
        assert split.train.tolist() == train and split.valid.tolist() == valid and split.test.tolist() == test
        assert len(train) >= 1 and not set(train) & set(valid)
        assert train + valid == sorted(train + valid)  # 训练段整段早于验证段
        assert stamps[train[-1]] + longest * H1 < first_valid  # 训练样本的标签在验证段开始前已经走完（Purge）
        assert stamps[train[-1]] <= first_valid - 72 * H1  # 且距验证段起点不少于 72h（隔离）
        assert stamps[train_all[-1]] + longest * H1 < fold.test_start  # 裁判层的 Purge：训练标签不跨过测试窗起点
        assert len(train_all) - len(train) >= 24  # 隔离 + Purge 确实剔掉了一段截面
        assert not (set(train) | set(valid)) & set(test)


def test_decay_weights_follow_the_half_life_formula(world):
    dataset = world.dataset
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    stamps = stamps_of(dataset)
    lag_days = np.array([(fold.train_end - stamps[i]).total_seconds() / 86_400 for i in split.train])
    weights = dataset.decay_weights(split.train, fold.train_end)
    np.testing.assert_allclose(weights, np.exp(-np.log(2.0) * lag_days / 180.0), rtol=1e-6)
    assert (np.diff(weights) > 0).all() and weights.max() < 1.0  # 越近的截面权重越大，且不超过 1
    weekly = replace(dataset, sample=SampleParams(train_stride_hours=2, decay_half_life_days=7.0))
    np.testing.assert_allclose(weekly.decay_weights(split.train[:1], fold.train_end)[0], 0.5 ** (lag_days[0] / 7.0), rtol=1e-6)


def test_labels_and_outcomes_come_from_the_judge_layer(world):
    """执行收益 / 持仓期资金费率 / 24H 净收益 RankNorm 标签与手工实现逐个成员一致（t+1 开盘建仓，t+1+H 开盘平仓）。"""
    dataset, panel = world.dataset, world.panel
    rows = panel.select("symbol", "timestamp", "open", "funding_rate")
    opening = {(s, t): o for s, t, o in zip(rows["symbol"], rows["timestamp"], rows["open"], strict=True)}
    funding = {(s, t): f for s, t, f in zip(rows["symbol"], rows["timestamp"], rows["funding_rate"], strict=True)}

    def forward(symbol: str, t: dt.datetime) -> tuple[float | None, float | None]:
        entry, exit_ = t + H1, t + 25 * H1
        if (symbol, entry) not in opening or (symbol, exit_) not in opening:
            return None, None  # 建仓或平仓那根 K 线缺失（下架、缺线）
        owed = sum(funding[(symbol, exit_ - k * H1)] or 0.0 for k in range(24) if (symbol, exit_ - k * H1) in funding)
        return opening[(symbol, exit_)] / opening[(symbol, entry)] - 1.0, owed

    stamps = stamps_of(dataset)
    broken = np.flatnonzero(~np.isfinite(dataset.mem_outcome[:, 0]))  # 建仓或平仓 K 线缺失的 (截面, 合约)
    assert broken.size > 0
    broken_section = int(np.searchsorted(dataset.sec_ptr, broken[0], side="right") - 1)
    chosen = sorted({*np.linspace(40, dataset.n_sections - 100, 6).astype(int).tolist(), broken_section})
    for s in chosen:
        ts = stamps[s]
        flat = dataset.flat_members(np.array([s]))
        symbols = dataset.symbol_names[dataset.mem_symbol_id[flat]].tolist()
        outcomes, targets = dataset.mem_outcome[flat], dataset.mem_targets[flat]
        manual = {symbol: forward(symbol, ts) for symbol in symbols}
        for i, symbol in enumerate(symbols):
            expected_return, expected_funding = manual[symbol]
            if expected_return is None:
                assert math.isnan(outcomes[i, 0]) and math.isnan(outcomes[i, 1])
            else:
                assert outcomes[i, 0] == pytest.approx(expected_return, rel=1e-12, abs=1e-15)
                assert outcomes[i, 1] == pytest.approx(expected_funding, abs=1e-15)
        net = np.array([np.nan if manual[symbol][0] is None else manual[symbol][0] - manual[symbol][1] for symbol in symbols])
        sigma = outcomes[:, 2]
        eligible = np.isfinite(net) & np.isfinite(sigma)
        z = (net[eligible] - np.median(net[eligible])) / np.maximum(sigma[eligible], LABEL.eps)
        expected = np.full(len(symbols), np.nan)
        expected[eligible] = rank_norm(z)
        keep = dataset.mem_valid[flat]  # 5 个目标齐全的成员：缺任何一个的成员整行不参与训练
        np.testing.assert_allclose(targets[keep, 0], expected[keep], rtol=1e-6, equal_nan=True)
        assert np.isnan(targets[~keep]).all()
        np.testing.assert_allclose(dataset.mem_net_return[flat], net, rtol=1e-12, equal_nan=True)
        assert symbols == sorted(symbols)  # 截面内按合约名升序
        assert (dataset.store.has_window(dataset.mem_row[flat])).all()  # 可交易成员都有足够的历史组成输入序列


def test_labels_match_a_direct_judge_call_for_every_head(world):
    """数据集里 5 个目标 = 直接调用裁判层函数在同一个截面上算出的标签（核对“哪个头接哪个标签”的接线）。"""
    dataset, history = world.dataset, world.history
    stamps = stamps_of(dataset)
    broken = np.flatnonzero(~np.isfinite(world.dataset.mem_outcome[:, 0]))[0]
    s = int(np.searchsorted(dataset.sec_ptr, broken, side="right") - 1)  # 挑一个有成员缺建仓 / 平仓 K 线的截面
    flat = dataset.flat_members(np.array([s]))
    symbols = dataset.symbol_names[dataset.mem_symbol_id[flat]].tolist()
    grid = un.add_universe_mask(history.filter(pl.col("timestamp") == stamps[s]), history, UNIVERSE)

    def labels(frame: pl.DataFrame, ret_col: str, vol_col: str) -> dict[str, float]:
        labeled = lb.add_rank_labels(frame, LABEL, ret_col=ret_col, vol_col=vol_col)
        return {symbol: value for symbol, value in zip(labeled["symbol"], labeled["label"], strict=True) if value is not None}

    expected = {}
    for hold in (8, 24, 72):
        lab = replace(LABEL, hold_hours=hold)
        expected[f"label_{hold}h"] = labels(lb.add_forward_returns(grid, history, lab), "net_fwd_ret", "sigma_vol")
    base = lb.add_forward_returns(grid, history, LABEL)
    vol = add_future_log_vol(history, MAIN_HORIZON, stride_hours=SAMPLE.train_stride_hours)
    expected["vol_24h"] = labels(base.join(vol, on=["symbol", "timestamp"], how="left").with_columns(pl.lit(1.0).alias("_one")), dsm.VOL_COL, "_one")
    expected["fund_24h"] = labels(base.with_columns(pl.lit(1.0).alias("_one")), "funding_hold", "_one")
    matrix = np.array([[expected[name].get(symbol, np.nan) for name in TARGET_NAMES] for symbol in symbols])
    complete = np.isfinite(matrix).all(axis=1)
    assert (~complete).any()  # 这个截面上有成员缺了某个目标（建仓或平仓 K 线缺线）
    assert np.array_equal(dataset.mem_valid[flat], complete)  # 5 个目标齐全才参与训练
    assert np.isnan(dataset.mem_targets[flat][~complete]).all()  # 缺任何一个 → 整行记 NaN
    np.testing.assert_allclose(dataset.mem_targets[flat][complete], matrix[complete], rtol=1e-6, equal_nan=True)


def test_members_are_exactly_the_tradable_universe(world):
    dataset, history = world.dataset, world.history
    stamps = stamps_of(dataset)
    sections = np.arange(0, dataset.n_sections, 97)  # 隔着抽查：覆盖上市、下架前后与随机缺线的截面
    for s in sections:
        row = un.add_universe_mask(history.filter(pl.col("timestamp") == stamps[s]), history, UNIVERSE)
        expected = sorted(row.filter(pl.col("tradable"))["symbol"].to_list())
        got = sorted(dataset.symbol_names[dataset.mem_symbol_id[dataset.sec_ptr[s] : dataset.sec_ptr[s + 1]]].tolist())
        assert got == expected, stamps[s]
    frame = dataset.member_frame(sections)
    assert frame.columns == ["timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok"]
    assert frame.height == int(np.diff(dataset.sec_ptr)[sections].sum()) and frame.height > 100
    assert (frame["exec_ok"] == frame["fwd_ret"].is_not_null()).all()
    counts = np.diff(dataset.sec_ptr)
    assert counts.max() <= UNIVERSE.top_n and 10 <= np.median(counts) <= UNIVERSE.top_n
    described = dataset.describe()
    assert described["n_members"] == len(dataset.mem_row) and described["n_members_valid"] == int(dataset.mem_valid.sum())
    assert described["n_symbols"] == N_SYMBOLS and described["n_folds"] == 4 and described["seq_len"] == SEQ_LEN


def test_gather_pads_to_the_largest_section(world):
    dataset = world.dataset
    counts = np.diff(dataset.sec_ptr)
    sections = np.array([int(np.argmax(counts)), int(np.argmin(counts))])
    raw = dataset.gather(sections)
    width = int(counts[sections].max())
    assert raw["x"].shape == (2, width, SEQ_LEN, len(CHANNEL_NAMES)) and raw["macro"].shape == (2, 4)
    for row, s in enumerate(sections):
        flat = dataset.flat_members(np.array([s]))
        n = len(flat)
        assert raw["mask"][row, :n].all() and not raw["mask"][row, n:].any()
        assert not raw["x"][row, n:].any() and not raw["valid"][row, n:].any()  # 填充位全 0
        np.testing.assert_array_equal(raw["x"][row, :n], dataset.store.windows(dataset.mem_row[flat]))
        np.testing.assert_array_equal(raw["valid"][row, :n], dataset.mem_valid[flat])
        np.testing.assert_array_equal(raw["targets"][row, :n], dataset.mem_targets[flat])
        assert np.isnan(raw["targets"][row, n:]).all()
        np.testing.assert_array_equal(raw["macro"][row], dataset.macro[s])
    assert np.isfinite(raw["x"]).all()
    with pytest.raises(ValueError, match="没有任何可交易成员"):
        dataset.gather(np.array([], dtype=np.int64))


def test_macro_states_reach_each_section_asof_22_utc(world):
    dataset = world.dataset
    stamps = stamps_of(dataset)
    expected = align_macro_hourly(world.macro_daily, stamps).select(MACRO_FEATURES).to_numpy().astype(np.float32)
    np.testing.assert_array_equal(dataset.macro, expected)
    assert dataset.macro.shape == (dataset.n_sections, 4) and np.isfinite(dataset.macro).all()
    index = {stamp: i for i, stamp in enumerate(stamps)}
    morning = index[dt.datetime(2024, 3, 13, 20, tzinfo=UTC)]  # 交易日当天的 20:00 与 22:00
    evening = index[dt.datetime(2024, 3, 13, 22, tzinfo=UTC)]
    midnight = index[dt.datetime(2024, 3, 13, 0, tzinfo=UTC)]
    assert np.array_equal(dataset.macro[morning], dataset.macro[midnight])  # 22:00 之前沿用的是前一交易日的状态
    assert (dataset.macro[morning] != dataset.macro[evening]).any()  # 22:00 起才是当日的状态


def test_pretrain_pool_stays_inside_the_training_window(world):
    dataset = world.dataset
    ts_ms = dataset.store.ts_ms

    def to_ms(stamp: dt.datetime) -> int:
        return int(stamp.timestamp() * 1000)

    for fold in (*dataset.folds[:2], dataset.folds[-1]):
        for stride in (4, 24):
            pool = dataset.pretrain_pool(fold, stride)
            assert pool.size > 0 and (np.diff(pool) > 0).all()
            assert ((ts_ms[pool] >= to_ms(fold.train_start)) & (ts_ms[pool] <= to_ms(fold.train_end))).all()  # 不晚于 test_start − 72h
            assert (((ts_ms[pool] // 3_600_000) % 24) % stride == 0).all()
            assert dataset.store.has_window(pool).all() and dataset.price_valid[pool].all()
            assert len(np.unique(dataset.store.symbol_ids[pool])) > int(np.diff(dataset.sec_ptr).max())  # 不限于可交易币池
    with pytest.raises(ValueError, match="stride_hours"):
        dataset.pretrain_pool(dataset.folds[0], 0)
    with pytest.raises(ValueError, match="aux_horizons"):
        PanelDataset.build(
            world.panel, universe=UNIVERSE, label=LABEL, macro_daily=world.macro_daily, seq_len=SEQ_LEN, split=SPLIT,
            sample=SAMPLE, aux_horizons=(MAIN_HORIZON,), btc_symbol=BTC_SYMBOL, eval_start=world.start, eval_end=world.start,
        )


def test_dataset_needs_full_histories_and_complete_macro_states(world, tmp_path):
    """可交易成员历史不足 T 根、或采样截面上宏观状态缺失时直接报错，而不是悄悄丢样本。"""
    panel = world.panel.filter(pl.col("timestamp") >= dt.datetime(2024, 3, 30, tzinfo=UTC))  # 人为截短历史：多数合约不足 T 根
    with pytest.raises(RuntimeError, match="无法组成输入序列"):
        PanelDataset.build(
            panel, universe=replace(UNIVERSE, min_list_bars=24), label=LABEL, macro_daily=world.macro_daily, seq_len=SEQ_LEN * 10,
            split=SPLIT, sample=SAMPLE, aux_horizons=(8, 72), btc_symbol=BTC_SYMBOL,
            eval_start=panel["timestamp"].min(), eval_end=panel["timestamp"].min() + 3 * timedelta(days=31),
        )
    macro_params = MacroParams(file=tmp_path / "m.parquet", start=date(2024, 2, 1), end=date(2024, 6, 30))
    late = add_macro_states(make_synthetic_macro(macro_params, seed=1), macro_params)  # 预热到 4 月底才够：1 月的截面没有状态
    with pytest.raises(RuntimeError, match="宏观状态在采样截面上有缺失"):
        PanelDataset.build(
            world.panel, universe=UNIVERSE, label=LABEL, macro_daily=late, seq_len=SEQ_LEN, split=SPLIT, sample=SAMPLE,
            aux_horizons=(8, 72), btc_symbol=BTC_SYMBOL, eval_start=world.start, eval_end=world.start + 3 * timedelta(days=31),
        )


# --------------------------------------------------------------------------------------
# 4. 训练
# --------------------------------------------------------------------------------------
MAIN_WEIGHT = "heads.pred_net_24h.weight"


def test_lr_schedule_amp_and_runtime_helpers():
    factor = lr_schedule(total_steps=100, warmup_steps=10)
    assert factor(0) == pytest.approx(0.1) and factor(8) == pytest.approx(0.9)  # 线性预热
    assert factor(9) == pytest.approx(1.0) and 0.0 < factor(55) < 1.0  # 预热结束，之后余弦退火
    assert factor(100) == 0.0 and factor(150) == 0.0
    assert set(AMP_DTYPES) == {"fp16", "bf16", "fp32"}
    with autocast(CPU, "fp16"):
        assert not torch.is_autocast_enabled("cuda")  # CPU 上不开混合精度
    assert peak_vram_mib(CPU) == 0.0 and setup_runtime("cpu", 7) == CPU
    setup_runtime("cpu", 7)
    first = torch.rand(3)
    setup_runtime("cpu", 7)
    assert torch.equal(first, torch.rand(3))  # 固定随机种子
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            setup_runtime("cuda", 7)


def test_fit_fold_selects_the_best_validation_epoch(world):
    dataset = world.dataset
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    dev = setup_runtime("cpu", 0)

    def run(settings: TrainParams) -> object:
        return fit_fold(
            STFModel(tiny()), dataset, split, fold, loss_params=LossParams(), train_params=settings, device=dev, seed=1
        )

    fit = run(train_params(max_epochs=3, patience=3))
    assert 1 <= fit.best_epoch <= fit.epochs_run == 3 == len(fit.history)
    best = max(fit.history, key=lambda record: record["valid_rank_ic"])
    assert best["epoch"] == fit.best_epoch and fit.best_valid_ic == best["valid_rank_ic"]
    assert all(math.isfinite(value) for record in fit.history for value in record.values())
    rates = [record["lr"] for record in fit.history]
    assert rates[0] > rates[1] > rates[2] == 0.0  # 学习率逐轮退火到 0
    STFModel(tiny()).load_state_dict(fit.state, strict=True)  # 最优权重完整可载入
    assert all(value.device.type == "cpu" for value in fit.state.values())
    stopped = run(train_params(max_epochs=6, patience=1))
    assert stopped.epochs_run - stopped.best_epoch <= 1  # 验证 RankIC 连续 patience 轮不提升即停


def test_gradient_accumulation_matches_a_full_batch_end_to_end(world):
    """同一个优化器 batch 拆成 2 个 micro-batch 累积，与整批一次算训练出的权重相同。"""
    dataset = world.dataset
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    dev = setup_runtime("cpu", 0)

    def run(**settings):
        torch.manual_seed(0)  # 两次训练从同一份初始化出发
        return fit_fold(
            STFModel(tiny()), dataset, split, fold, loss_params=LossParams(),
            train_params=train_params(max_epochs=1, **settings), device=dev, seed=5,
        )

    accumulated = run(micro_batch_size=4, grad_accum_steps=2)
    whole = run(micro_batch_size=8, grad_accum_steps=1)
    assert accumulated.state.keys() == whole.state.keys()
    d = tiny().d_model
    for key in accumulated.state:
        if key.endswith("attention.in_proj_bias"):  # 偏置按 Q | K | V 排成三段
            kept = torch.cat([accumulated.state[key][:d], accumulated.state[key][2 * d :]])
            torch.testing.assert_close(kept, torch.cat([whole.state[key][:d], whole.state[key][2 * d :]]), rtol=1e-4, atol=1e-6)
            # K 段的梯度在数学上恰为 0（给每个键加同一个偏置 = 对 logits 平移，softmax 不变），只剩浮点舍入噪声；
            # Adam 会把噪声放大成 ±学习率量级的游走。它不改变模型输出，所以只断言差值有界，函数层面的等价见下
            drift = (accumulated.state[key][d : 2 * d] - whole.state[key][d : 2 * d]).abs().max()
            assert drift < train_params().lr
            continue
        torch.testing.assert_close(accumulated.state[key], whole.state[key], rtol=1e-4, atol=1e-6)

    def scores_of(state: dict) -> np.ndarray:
        model = STFModel(tiny())
        model.load_state_dict(state)
        return predict(model, dataset, split.valid, device=dev)[1]

    np.testing.assert_allclose(scores_of(accumulated.state), scores_of(whole.state), rtol=1e-4, atol=1e-6)  # 两份权重函数等价
    smaller = run(micro_batch_size=4, grad_accum_steps=1)
    assert not torch.allclose(accumulated.state[MAIN_WEIGHT], smaller.state[MAIN_WEIGHT], rtol=1e-4, atol=1e-6)  # 等效 batch 确实不同
    assert not np.allclose(scores_of(accumulated.state), scores_of(smaller.state), rtol=1e-4, atol=1e-6)


def test_encoder_lr_mult_applies_only_with_a_pretrained_encoder(world, monkeypatch):
    dataset = world.dataset
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    dev = setup_runtime("cpu", 0)
    reference = STFModel(tiny())
    total = sum(p.numel() for p in reference.parameters())
    encoder = sum(p.numel() for name, p in reference.named_parameters() if name.startswith(ENCODER_PREFIXES))
    seen = []
    real = torch.optim.AdamW

    def recording(groups, lr, **kwargs):
        sizes = {}
        for group in groups:
            sizes[float(group["lr"])] = sizes.get(float(group["lr"]), 0) + sum(p.numel() for p in group["params"])
        seen.append(sizes)
        return real(groups, lr, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", recording)
    for pretrained in (False, True):
        seen.clear()
        fit_fold(
            STFModel(tiny()), dataset, split, fold, loss_params=LossParams(), train_params=train_params(max_epochs=1),
            device=dev, seed=2, pretrained_encoder=pretrained,
        )
        if pretrained:  # 编码器的参数用 lr × 0.3，其余参数用 lr
            assert seen == [{3e-3: total - encoder, 3e-3 * 0.3: encoder}]
        else:
            assert seen == [{3e-3: total}]
    assert 0 < encoder < total


def test_training_never_reads_test_sections(world, monkeypatch):
    dataset = world.dataset
    fold = dataset.folds[0]
    split = dataset.fold_split(fold)
    dev = setup_runtime("cpu", 0)
    requested = []
    real = PanelDataset.gather

    def spy(self, sections):
        requested.append(np.asarray(sections, dtype=np.int64).tolist())
        return real(self, sections)

    monkeypatch.setattr(PanelDataset, "gather", spy)
    fit_fold(
        STFModel(tiny()), dataset, split, fold, loss_params=LossParams(), train_params=train_params(max_epochs=2), device=dev, seed=3
    )
    allowed = set(split.train.tolist()) | set(split.valid.tolist())
    assert requested and all(set(sections) <= allowed for sections in requested)  # 训练只读训练段与验证段
    assert set(np.concatenate(requested).tolist()) == allowed  # 两段都被用到
    for pretrain in (False, True):  # 完整的一折：测试截面只在最后一步打分时出现
        requested.clear()
        params = p3.load_phase3_params(tiny_config(**{"phase3.pretrain.enabled": pretrain}), run_id="unit")
        info, scores = p3.train_fold(params, dataset, split, fold, split.test, dev)
        assert scores.shape == (len(dataset.flat_members(split.test)),) and np.isfinite(scores).all()
        touched = np.concatenate(requested)
        first_test = int(np.flatnonzero(np.isin(touched, split.test))[0])
        assert set(touched[:first_test].tolist()) <= allowed  # 最后一次训练 / 验证之前，没有任何测试截面被读过
        assert set(touched[first_test:].tolist()) <= set(split.test.tolist())  # 之后只剩测试截面
        assert (info["pretrain_state"] is not None) == pretrain and info["epochs_run"] == 1


def test_predict_scores_every_tradable_member(world):
    dataset = world.dataset
    dev = setup_runtime("cpu", 0)
    model = STFModel(tiny()).eval()
    tests = [dataset.fold_split(fold).test for fold in dataset.folds]
    sections = np.intersect1d(dataset.sections_at(0, MAIN_HORIZON), np.concatenate(tests))
    flat, scores = predict(model, dataset, sections[[3, 1, 2, 0]], device=dev)  # 乱序传入：内部按时间排序
    assert np.array_equal(flat, dataset.flat_members(np.sort(sections[[3, 1, 2, 0]])))
    assert scores.shape == flat.shape and np.isfinite(scores).all()
    assert (~dataset.mem_valid[flat]).any()  # 目标缺失的成员（样本外末尾、标签还没走完）照样被打分
    alone_flat, alone = predict(model, dataset, sections[:4], device=dev)
    np.testing.assert_allclose(alone, scores[: alone.size], rtol=1e-4, atol=1e-6)  # 截面之间互不影响
    raw = dataset.gather(sections[:1])
    with torch.no_grad():
        inputs = (torch.from_numpy(raw["x"]), torch.from_numpy(raw["mask"]), torch.from_numpy(raw["macro"]))
        manual = model(*inputs)[MAIN_HEAD][torch.from_numpy(raw["mask"])].numpy()
    np.testing.assert_allclose(scores[: raw["mask"].sum()], manual, rtol=1e-5, atol=1e-6)  # 分数 = 模型在该截面全部成员上的前向


def test_validation_rank_ic_is_the_mean_sectional_spearman(world):
    """验证集 24H 净收益 RankIC：逐截面 Spearman 秩相关的均值，与手工实现一致（和样本外报告用的是同一个裁判层函数）。"""
    dataset = world.dataset
    dev = setup_runtime("cpu", 0)
    model = STFModel(tiny()).eval()
    split = dataset.fold_split(dataset.folds[0])
    flat, scores = predict(model, dataset, split.valid, device=dev)
    frame = dataset.valid_frame(split.valid).with_columns(pl.Series("score", scores[dataset.mem_valid[flat]]))
    manual = [
        np.corrcoef(average_ranks(part["score"].to_numpy()), average_ranks(part[dsm.NET_RETURN_COL].to_numpy()))[0, 1]
        for _, part in frame.group_by("timestamp", maintain_order=True)
    ]
    assert len(manual) == len(split.valid)
    got = validation_rank_ic(model, dataset, split.valid, device=dev, batch_size=64, amp_dtype="fp32")
    assert got == pytest.approx(float(np.mean(manual)), rel=1e-6, abs=1e-7)
    assert got == pytest.approx(float(mt.rank_ic_table(frame, target_col=dsm.NET_RETURN_COL)["rank_ic"].mean()), rel=1e-6, abs=1e-12)


class FixedReconstruction(nn.Module):
    """替身重建头：无视输入，恒返回预设张量（用来证明损失只看被遮挡的 Patch）。"""

    def __init__(self, tensor: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("out", tensor.clone())

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.out.expand(encoded.shape[0], -1, -1)


def test_patch_mask_hides_exactly_the_configured_share_of_patches():
    torch.manual_seed(0)
    patches = tiny().n_patches
    mask, n_masked = random_patch_mask(200, patches, 0.35, CPU)
    assert n_masked == round(0.35 * patches) and mask.shape == (200, patches) and mask.dtype == torch.bool
    assert (mask.sum(dim=1) == n_masked).all() and not mask.all()  # 每条序列遮挡的 Patch 数相同，且不会全部遮挡
    again, _ = random_patch_mask(200, patches, 0.35, CPU)
    assert not torch.equal(mask, again)  # 位置随机
    with pytest.raises(ValueError, match="mask_ratio"):
        random_patch_mask(4, 4, 0.9, CPU)


def test_channel_scale_maps_each_clip_range_onto_minus_one_plus_one():
    center, half = channel_scale(8)
    assert center.shape == half.shape == (8 * len(CHANNELS),)
    center, half = center.reshape(8, len(CHANNELS)), half.reshape(8, len(CHANNELS))
    assert (center == center[0]).all() and (half == half[0]).all()  # 按 patchify 的时间主序布局逐 Patch 重复
    lows = np.array([low for _, low, _ in CHANNELS])
    highs = np.array([high for _, _, high in CHANNELS])
    np.testing.assert_allclose((lows - center[0]) / half[0], -1.0, atol=1e-12)
    np.testing.assert_allclose((highs - center[0]) / half[0], 1.0, atol=1e-12)


def test_masked_loss_only_scores_the_masked_patches():
    torch.manual_seed(0)
    params = tiny()
    model = STFModel(params).eval()
    center, half = channel_scale(params.patch_len)
    x = torch.randn(6, SEQ_LEN, params.n_features)
    patch_mask, n_masked = random_patch_mask(6, params.n_patches, 0.35, CPU)
    target = (patchify(x, params.patch_len, params.stride) - torch.tensor(center, dtype=torch.float32)) / torch.tensor(
        half, dtype=torch.float32
    )
    with torch.no_grad():
        nn.init.normal_(model.reconstruct.weight, std=0.05)
        reconstructed = model.reconstruct_patches(model.encode(x, patch_mask)).detach()
    manual = huber(reconstructed[patch_mask].numpy() - target[patch_mask].numpy(), 1.0).mean()
    assert int(patch_mask.sum()) == 6 * n_masked
    assert masked_patch_loss(model, x, patch_mask, huber_delta=1.0).item() == pytest.approx(manual, rel=1e-5, abs=1e-7)
    model.reconstruct = FixedReconstruction(target)

    def loss() -> float:
        return masked_patch_loss(model, x, patch_mask, huber_delta=1.0).item()

    assert loss() == 0.0  # 被遮挡的 Patch 全部重建正确
    model.reconstruct.out[~patch_mask] += 7.0  # 只改未被遮挡位置的重建结果
    assert loss() == 0.0
    model.reconstruct.out[patch_mask] += 1.0  # 改被遮挡位置：每个元素的 Huber(1) = 0.5
    assert loss() == pytest.approx(0.5, abs=1e-6)


def test_masked_patches_cannot_leak_their_own_content():
    torch.manual_seed(0)
    params = tiny(patch_len=4, stride=4)  # Patch 不重叠：每根 K 线只属于一个 Patch
    model = STFModel(params).eval()
    x = torch.randn(5, SEQ_LEN, params.n_features)
    patch_mask, _ = random_patch_mask(5, params.n_patches, 0.5, CPU)
    hidden_rows = torch.from_numpy(np.repeat(patch_mask.numpy(), params.patch_len, axis=1))  # [S, T]：被遮挡 Patch 覆盖的 K 线
    tampered = x.clone()
    tampered[hidden_rows] += 1.0
    with torch.no_grad():
        assert torch.equal(model.encode(x, patch_mask), model.encode(tampered, patch_mask))  # 被遮挡的内容进不了编码器
        assert not torch.equal(model.encode(x), model.encode(tampered))  # 不遮挡时，同样的改动会改变编码


def test_pretraining_updates_only_the_encoder_and_is_reproducible(world):
    dataset = world.dataset
    fold = dataset.folds[0]
    dev = setup_runtime("cpu", 0)
    pool = dataset.pretrain_pool(fold, 24)
    settings = dict(
        params=PretrainParams(epochs=2, stride_hours=24, lr=1e-2),
        sequences_per_micro_batch=96,
        grad_accum_steps=1,
        device=dev,
        amp_dtype="fp32",
    )

    def run(seed: int):
        torch.manual_seed(0)
        model = STFModel(tiny())
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        return model, before, pretrain_encoder(model, dataset, pool, seed=seed, **settings)

    model, before, fit = run(3)
    names = dict(model.named_parameters())
    changed = {name for name, param in names.items() if not torch.equal(param.detach(), before[name])}
    allowed = {name for name in names if name.startswith((*ENCODER_PREFIXES, *PRETRAIN_ONLY_PREFIXES))}
    assert changed <= allowed  # 只有 [MASK] token、重建头与时序编码器被更新
    assert {"temporal.0.attention.in_proj_weight", "temporal_norm.weight", "patch_embed.weight", "reconstruct.weight", "mask_token"} <= changed
    assert changed.isdisjoint({"pool.weight", "film.0.weight", "cross_sectional.0.ff.0.weight", "heads.pred_net_24h.weight"})
    assert all(p.requires_grad for p in model.parameters())  # 预训练结束后，Stage 2 可以训练全部参数
    assert fit.epochs == 2 == len(fit.history) and fit.n_pool == pool.size and fit.n_windows_seen == 2 * pool.size
    assert all(math.isfinite(value) for record in fit.history for value in record.values())
    assert fit.history[-1]["loss"] < fit.history[0]["loss"]  # 重建损失在下降
    assert set(fit.encoder_state) == {name for name in names if name.startswith(ENCODER_PREFIXES)}
    again, _, _ = run(3)
    assert all(torch.equal(p, q) for (_, p), (_, q) in zip(model.named_parameters(), again.named_parameters(), strict=True))  # 同种子逐位可复现
    other, _, _ = run(4)
    assert not torch.equal(model.temporal[0].attention.in_proj_weight, other.temporal[0].attention.in_proj_weight)
    target = STFModel(tiny())
    target.load_encoder(fit.encoder_state)
    assert torch.equal(target.temporal[0].attention.in_proj_weight, model.temporal[0].attention.in_proj_weight)


# --------------------------------------------------------------------------------------
# 5. 锁定配置与指纹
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


def test_locked_configs_differ_only_by_the_pretraining_switch():
    flat = {name: flatten(config_of(name)) for name in CONFIGS}
    left, right = (flat[name] for name in CONFIGS)
    assert left.keys() == right.keys()
    assert sorted(key for key in left if left[key] != right[key]) == ["phase3.pretrain.enabled", "run.name"]
    assert [left["phase3.pretrain.enabled"], right["phase3.pretrain.enabled"]] == [False, True]


def test_locked_configs_follow_the_spec():
    for name, pretrained in CONFIGS.items():
        cfg = config_of(name)
        p = p3.load_phase3_params(cfg, run_id="unit")
        assert p.pretrain.enabled is pretrained and p.run_name == name and p.seed == 42
        # 样本外 2023-12-01 ~ 2026-11-30：12 折 × 3 个月，与阶段一基线同窗口
        assert (p.eval_start, p.eval_end) == (datetime(2022, 12, 1, tzinfo=UTC), datetime(2026, 11, 30, 23, tzinfo=UTC))
        assert p.offsets == (0, 12) and p.freq_hours == MAIN_HORIZON == p.label.hold_hours
        assert p.label == lb.LabelParams(hold_hours=24, exec_price="open", vol_window_bars=168, eps=1e-8, target_mode="net_funding")
        assert p.universe == un.UniverseParams(top_n=60) and p.n_symbols_max == 60 and p.aux_horizons == (8, 72)
        assert p.split == SplitParams(train_months=12, max_train_months=36, test_months=3, step_months=3, embargo_hours=72)
        assert p.sample == SampleParams(train_stride_hours=2, valid_fraction=0.1, valid_gap_hours=72, decay_half_life_days=180.0)
        assert p.model == ModelParams()  # 规格书第 3 节的维度逐项照录
        assert p.loss == LossParams()
        assert p.train == TrainParams(
            max_epochs=8, patience=3, micro_batch_size=8, grad_accum_steps=4, lr=1e-3, weight_decay=0.01,
            warmup_ratio=0.1, grad_clip=1.0, amp_dtype="fp16", encoder_lr_mult=0.3,
        )
        assert p.pretrain == PretrainParams(enabled=pretrained)
        assert p.cost == bt.CostParams(fee_one_way=0.0008, stress_levels=(0.0005, 0.0008, 0.001, 0.0015))
        assert p.portfolio == pf.PortfolioParams(exit_k=20, weighting="inv_vol", score_ema_alpha=0.5)
        assert (p.macro.start, p.macro.end, p.macro.available_hour_utc, p.macro.z_window_days, p.macro.z_clip) == (
            date(2022, 8, 1), date(2026, 11, 30), 22, 60, 5.0
        )
        # 裁判层口径与 Exp E 逐项相同（24H、净收益标签、inv_vol、EMA 0.5、基准单边 0.08%）
        experiment_e = load_config(REPO_ROOT / "configs" / "p1v2_expE_net_24h_ema.yaml")["judge"]
        assert set(cfg["judge"]) <= set(experiment_e) and all(cfg["judge"][key] == experiment_e[key] for key in cfg["judge"])
        months = [(y, m) for y in range(2022, 2027) for m in range(1, 13) if (2022, 12) <= (y, m) <= (2026, 11)]
        folds = expanding_folds(months, p.split, train_floor=p.eval_start)
        assert len(folds) == 12 and folds[0].test_start == datetime(2023, 12, 1, tzinfo=UTC) and folds[-1].test_end == p.eval_end + H1


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("judge", "hold_hours"), 8, "固定为 24H"),
        (("judge", "freq_hours"), 12, "固定为 24H"),
        (("judge", "label", "target_mode"), "price", "net_funding"),
        (("phase3", "splitter", "embargo_hours"), 24, "隔离期"),
        (("judge", "universe", "top_n"), 80, "n_symbols_max"),
        (("phase3", "offsets"), [1, 12], "整除"),
        (("phase3", "aux_horizons"), [8, 24], "aux_horizons"),
        (("phase3", "model", "seq_len"), 64, "seq_len"),
        (("phase3", "train", "amp_dtype"), "fp8", "amp_dtype"),
        (("phase3", "optimizer"), {}, "不认识的参数"),
        (("mystery",), {}, "顶层段"),
        (("data", "eval_start"), "2022-10-01", "不能早于 data.start"),
        (("macro", "lookahead"), True, "不认识的参数"),
    ],
)
def test_invalid_phase3_configs_are_rejected(path, value, message):
    cfg = config_of()
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        p3.load_phase3_params(cfg, run_id="unit")


def test_fingerprint_tracks_everything_that_changes_training(world):
    params = p3.load_phase3_params(tiny_config(), run_id="unit")
    panel, macro = world.panel, world.macro_daily
    mark = p3.fingerprint(params, panel, macro)
    assert len(mark) == 16 and mark == p3.fingerprint(params, panel, macro)
    different = [
        replace(params, seed=7),
        replace(params, train=replace(params.train, lr=1e-2)),
        replace(params, pretrain=replace(params.pretrain, enabled=True)),
        replace(params, sample=replace(params.sample, train_stride_hours=1)),
        replace(params, universe=replace(params.universe, top_n=18)),
        replace(params, macro=replace(params.macro, available_hour_utc=21)),
    ]
    assert all(p3.fingerprint(other, panel, macro) != mark for other in different)
    assert p3.fingerprint(params, panel.head(-1), macro) != mark  # 数据范围变了
    assert p3.fingerprint(params, panel, macro.head(-1)) != mark
    elsewhere = Path("elsewhere")
    same = [
        replace(params, run_id="other", output_dir=elsewhere, reports_dir=elsewhere),  # 输出位置
        replace(params, offsets=(0, 12)),  # 评估相位
        replace(params, cost=replace(params.cost, fee_one_way=0.001)),  # 回测成本不参与训练
        replace(params, universe=replace(params.universe, stablecoin_bases=frozenset(sorted(params.universe.stablecoin_bases, reverse=True)))),
    ]
    assert all(p3.fingerprint(other, panel, macro) == mark for other in same)  # 集合的顺序不影响指纹


# --------------------------------------------------------------------------------------
# 6. 冒烟测试、断点续训与落盘约定
# --------------------------------------------------------------------------------------
OFFSET_FILES = {
    "oos_predictions.parquet", "ledger.csv", "nav.csv", "portfolio_weights.csv", "portfolio_log.csv", "rank_scores.csv",
    "quantile_returns.csv", "quantile_summary.csv", "stress_test.csv", "yearly.csv",
}
RUN_FILES = {"summary.md", "summary.json", "config_snapshot.yaml", "folds.csv", "checkpoints", "fold_oos"}
REPORTED = (
    "mean_rank_ic", "net_rank_ic", "sharpe", "max_drawdown", "realized_btc_beta", "btc_daily_return_correlation",
    "quantile_median_ann_return", "net_long_short_spread_median_ann_return",
)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory) -> SimpleNamespace:
    """正式配置 + 冒烟缩小参数，在 CPU 上跑一遍全流程（产物写到临时目录）。"""
    root = tmp_path_factory.mktemp("phase3_smoke")
    cfg = redirected(config_of(), root)
    started = time.perf_counter()
    summary = p3.run_phase3(cfg, smoke=True, device="cpu", run_id="smoke")
    return SimpleNamespace(root=root, cfg=cfg, summary=summary, seconds=time.perf_counter() - started, out=root / "outputs" / "smoke")


def test_smoke_profile_shrinks_only_the_size():
    full = p3.load_phase3_params(config_of(), run_id="full")
    smoke = p3.load_phase3_params(config_of(), smoke=True)
    assert "smoke" in smoke.run_id and (p3.SMOKE_SYMBOLS, p3.SMOKE_SEQ_LEN, p3.SMOKE_EPOCHS, p3.SMOKE_FOLDS) == (20, 64, 2, 2)
    assert smoke.model == replace(full.model, seq_len=64)  # 结构不变，只有序列长度缩小
    assert smoke.train == replace(full.train, max_epochs=2, patience=2)
    assert smoke.split == replace(full.split, train_months=3, max_train_months=3)
    assert smoke.pretrain == replace(full.pretrain, epochs=2)  # 冒烟不改变实验开关
    assert smoke.portfolio == replace(full.portfolio, min_universe=10) and (smoke.max_folds, full.max_folds) == (2, None)
    assert (smoke.loss, smoke.sample, smoke.seed, smoke.offsets, smoke.aux_horizons) == (
        full.loss, full.sample, full.seed, full.offsets, full.aux_horizons
    )


def test_smoke_run_goes_end_to_end_on_the_cpu(smoke, record_property):
    record_property("smoke-seconds-cpu", f"{smoke.seconds:.1f}")
    summary = smoke.summary
    assert summary["smoke"] is True and summary["data"]["source"] == "synthetic" and summary["data"]["n_symbols"] == 20
    assert summary["oos_offsets_hours"] == [0, 12] and summary["run_id"] == "smoke" and summary["run_name"] == "p3_stf_s2_only"
    phase3 = summary["phase3"]
    assert phase3["n_folds"] == 2 and phase3["device"] == "cpu" and phase3["peak_vram_mib"] == 0.0
    assert phase3["model"]["n_parameters"] == 736_149 and phase3["dataset"]["n_folds"] == 3  # 数据集 3 折，冒烟只跑前 2 折
    assert phase3["macro"]["available_hour_utc"] == 22 and phase3["deterministic_attention"] is True
    for offset in (0, 12):
        result = summary["results"][f"offset_{offset}"]
        metrics = result["metrics"]
        assert result["n_samples"] > 0 and result["feature_importance"] == []  # 深度模型没有单因子重要性
        assert [row["fold"] for row in result["folds"]] == [0, 1] and all(row["epochs_run"] <= 2 for row in result["folds"])
        assert all(metrics[key] is not None for key in REPORTED)  # 第 0 节新增的报告指标同样作用于阶段三
        assert len(metrics["quantile_median_ann_return"]) == 5 and len(result["stress"]) == 4
        assert metrics["oos_start"] == datetime(2024, 4, 1, offset, tzinfo=UTC)
    assert set(summary["gates"]) == {"gate_2", "gate_3"}  # Gate 1（防泄露与账务单测）由 pytest 判定


def test_smoke_outputs_are_complete_and_stay_out_of_the_tracked_reports(smoke):
    out = smoke.out
    assert {p.name for p in out.iterdir()} == RUN_FILES | {"offset_0", "offset_12"}
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == ["fold_00.pt", "fold_01.pt"]
    assert sorted(p.name for p in (out / "fold_oos").iterdir()) == ["oos_fold_00.parquet", "oos_fold_01.parquet"]
    for offset in (0, 12):
        assert {p.name for p in (out / f"offset_{offset}").iterdir()} == OFFSET_FILES
    assert not (smoke.root / "reports").exists()  # 冒烟汇总没有实际意义：不进入随代码入库的目录
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["phase3"]["fingerprint"] == smoke.summary["phase3"]["fingerprint"] and summary["run_id"] == "smoke"
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    for text in ("阶段三 Crypto-STF 样本外报告", "合成面板（冒烟测试，指标无实际意义）", "逐折训练概况", "市场暴露", "中位数年化收益", "验收门槛"):
        assert text in markdown, text
    folds = pl.read_csv(out / "folds.csv", try_parse_dates=True)
    assert folds.columns == [*p3.FOLD3_SCHEMA, "offset_hours"]
    windows = {}
    for offset in (0, 12):
        oos = pl.read_parquet(out / f"offset_{offset}" / "oos_predictions.parquet")
        assert oos.columns == ["timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok", "score"]
        assert (oos["timestamp"].dt.hour() == offset).all() and oos["score"].is_finite().all()
        rows = folds.filter(pl.col("offset_hours") == offset).sort("fold")
        assert rows["fold"].to_list() == [0, 1] and rows["resumed"].to_list() == [False, False]
        bounded = rows.select(pl.col(c).abs().le(1.0).all() for c in ("valid_rank_ic", "test_rank_ic", "test_net_rank_ic"))
        assert bounded.row(0) == (True, True, True)
        for row in rows.to_dicts():  # 每折的样本外预测只落在它自己的测试窗内
            inside = oos.filter((pl.col("timestamp") >= row["test_start"]) & (pl.col("timestamp") < row["test_end"]))
            assert inside.height == row["n_test"] > 0
        windows[offset] = oos["timestamp"].unique().sort().to_list()
    assert windows[12] == [stamp + 12 * H1 for stamp in windows[0]]  # 两个相位覆盖同一段时间，截面互不重叠
    assert windows[0][0] == datetime(2024, 4, 1, tzinfo=UTC)
    blob = torch.load(out / "checkpoints" / "fold_00.pt", map_location="cpu", weights_only=True)
    assert blob["format"] == p3.CHECKPOINT_FORMAT and blob["fold"] == 0 and blob["pretrain_epochs"] == 0
    assert blob["fingerprint"] == summary["phase3"]["fingerprint"]
    STFModel(replace(ModelParams(), seq_len=64)).load_state_dict(blob["model_state"], strict=True)
    assert not list((out / "checkpoints").glob("*_pretrain.pt"))  # 本实验未启用 Stage 1


class Retrained(Exception):
    """测试用的哨兵：一旦真的进入训练就立刻中断（省掉训练时间）。"""


def test_resume_reuses_finished_folds_and_retrains_stale_ones(smoke, monkeypatch):
    calls = []
    real = p3.train_fold

    def spy(*args, **kwargs):
        calls.append(args[3].index)  # train_fold(params, dataset, split, fold, test_sections, device)
        return real(*args, **kwargs)

    monkeypatch.setattr(p3, "train_fold", spy)
    saved = {path.name: path.read_bytes() for path in (smoke.out / "fold_oos").iterdir()}
    resumed = p3.run_phase3(smoke.cfg, smoke=True, device="cpu", run_id="smoke", resume=True)
    assert calls == []  # 两折都读回检查点与样本外预测，没有重新训练
    assert resumed["phase3"]["fingerprint"] == smoke.summary["phase3"]["fingerprint"]
    for offset in (0, 12):
        assert resumed["results"][f"offset_{offset}"]["metrics"] == smoke.summary["results"][f"offset_{offset}"]["metrics"]
        assert [row["resumed"] for row in resumed["results"][f"offset_{offset}"]["folds"]] == [True, True]
    assert {path.name: path.read_bytes() for path in (smoke.out / "fold_oos").iterdir()} == saved

    def refuse(*args, **kwargs):
        calls.append(args[3].index)
        raise Retrained

    monkeypatch.setattr(p3, "train_fold", refuse)
    (smoke.out / "checkpoints" / "fold_01.pt").write_bytes(b"corrupted")
    calls.clear()
    with pytest.raises(Retrained):
        p3.run_phase3(smoke.cfg, smoke=True, device="cpu", run_id="smoke", resume=True)
    assert calls == [1]  # 第 0 折照常读回，只有检查点坏掉的第 1 折要重训
    stale = copy.deepcopy(smoke.cfg)
    stale["run"]["seed"] = 7
    calls.clear()
    with pytest.raises(Retrained):
        p3.run_phase3(stale, smoke=True, device="cpu", run_id="smoke", resume=True)
    assert calls == [0]  # 种子变了 → 指纹不同 → 从第 0 折起重训
    calls.clear()
    with pytest.raises(Retrained):
        p3.run_phase3(smoke.cfg, smoke=True, device="cpu", run_id="smoke")  # 不带 --resume：一律重训
    assert calls == [0]


def test_smoke_test_cli_runs_end_to_end(tmp_path):
    cfg = redirected(config_of(), tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "run_phase3.py"),
            "--config", str(config), "--smoke-test", "--device", "cpu", "--run-id", "cli",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    assert "冒烟模式" in done.stdout and "Traceback" not in done.stderr
    assert {p.name for p in (tmp_path / "outputs" / "cli").iterdir()} == RUN_FILES | {"offset_0", "offset_12"}
    assert not (tmp_path / "reports").exists()  # 冒烟不往入库目录写东西


def test_a_real_run_puts_only_summaries_in_the_tracked_reports(tmp_path):
    """非冒烟路径（带 Stage 1）：``reports/<run_id>/`` 只有三个汇总文件，明细与检查点全部留在 ``outputs/<run_id>/``。"""
    cfg = redirected(tiny_config(**{"phase3.pretrain.enabled": True}), tmp_path)
    macro_params = MacroParams(file=Path("unused.parquet"), start=date(2023, 9, 3), end=date(2024, 6, 30))
    macro_daily = add_macro_states(make_synthetic_macro(macro_params, seed=1), macro_params)
    panel = make_synthetic_panel(n_symbols=N_SYMBOLS, n_hours=24 * N_DAYS, seed=3)
    summary = p3.run_phase3(cfg, device="cpu", run_id="tiny", panel=panel, macro_daily=macro_daily)
    assert summary["smoke"] is False and summary["data"]["source"].startswith("调用方传入的内存面板")
    assert summary["oos_offsets_hours"] == [0] and summary["phase3"]["n_folds"] == 4
    folds = summary["results"]["offset_0"]["folds"]
    assert [row["fold"] for row in folds] == [0, 1, 2, 3]
    assert all(row["pretrain_epochs"] == 1 and row["pretrain_n_windows"] > 0 and math.isfinite(row["pretrain_last_loss"]) for row in folds)
    out, tracked = tmp_path / "outputs" / "tiny", tmp_path / "reports" / "tiny"
    assert sorted(p.name for p in tracked.iterdir()) == ["config_snapshot.yaml", "summary.json", "summary.md"]  # 入库目录只有汇总
    for name in ("summary.json", "summary.md", "config_snapshot.yaml"):  # 三个汇总文件与 outputs/ 里的副本逐字节相同（同阶段一）
        assert (tracked / name).read_bytes() == (out / name).read_bytes(), name
    assert {p.name for p in out.iterdir()} == RUN_FILES | {"offset_0"}
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == sorted(
        f"fold_{i:02d}{suffix}" for i in range(4) for suffix in (".pt", "_pretrain.pt")
    )
    snapshot = yaml.safe_load((tracked / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"]["run_id"] == "tiny" and snapshot["config"]["phase3"]["pretrain"]["enabled"] is True
    assert Path(snapshot["resolved"]["reports_dir"]) == tmp_path / "reports"  # 不因为副本写进 outputs/ 而被改写
    assert snapshot["acceptance"] == summary["acceptance"]
    markdown = (tracked / "summary.md").read_text(encoding="utf-8")
    assert "阶段三 Crypto-STF 样本外报告" in markdown and "冒烟测试" not in markdown and "Stage 1 预训练：每折 1 轮" in markdown
