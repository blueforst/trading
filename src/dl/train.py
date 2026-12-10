"""Stage 2 训练与推理（docs/PHASE3_STF_SPEC.md 第 3 节第 4 点、第 4 节，实验层）。

* **AMP + 梯度累积**：``micro_batch_size`` 个截面为一个 micro-batch，``grad_accum_steps`` 个 micro-batch 累积成一个优化器步；
  损失的归一化分母只依赖目标与权重，所以累积后的梯度与“整批一次算”严格相同；
* **验证早停**：只用训练窗时间尾部的验证截面（见 :meth:`src.dl.dataset.PanelDataset.fold_split`），按验证集 24H 净收益
  RankIC 选最优 checkpoint，**绝不接触测试窗**；
* **断点续训**：训练本身不落盘，由调用方在每折结束后保存最优权重（见 ``src/phase3.py``）。

早停轮数、学习率等规格书未给定的训练超参一律来自配置文件（``configs/p3_*.yaml`` 的 ``phase3.train``），代码里只有缺省值。
"""
from __future__ import annotations

import contextlib
import math
import os
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import torch
from rich.console import Console

from ..judge import metrics as mt
from ..judge import splitter as sp
from .dataset import NET_RETURN_COL, FoldSplit, PanelDataset
from .losses import LossParams, loss_normalizers, loss_terms, normalize_terms
from .model import MAIN_HEAD, STFModel, parameter_groups

AMP_DTYPES: dict[str, torch.dtype | None] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


@dataclass(frozen=True)
class TrainParams:
    max_epochs: int = 6  # 最多训练的轮数（每轮把训练截面完整过一遍）
    patience: int = 2  # 验证集 RankIC 连续多少轮没有提升就早停
    micro_batch_size: int = 8  # 一个 micro-batch 的截面数
    grad_accum_steps: int = 4  # 累积多少个 micro-batch 更新一次（等效 B = 32）
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1  # 线性预热步数占总步数的比例，之后余弦退火到 0
    grad_clip: float = 1.0
    amp_dtype: str = "fp16"  # fp16（RTX 3060 等）| bf16（L4 / A100 等）| fp32
    encoder_lr_mult: float = 0.3  # 载入了 Stage 1 预训练编码器时，编码器学习率 = lr × 该倍率
    valid_batch_size: int = 64  # 验证 / 推理时一个 batch 的截面数
    log_every_steps: int = 100  # 每隔多少个优化器步打印一次训练损失

    def __post_init__(self) -> None:
        if min(self.max_epochs, self.patience, self.micro_batch_size, self.grad_accum_steps, self.valid_batch_size) < 1:
            raise ValueError("max_epochs / patience / micro_batch_size / grad_accum_steps / valid_batch_size 必须 >= 1")
        if self.lr <= 0 or self.weight_decay < 0 or not 0.0 <= self.warmup_ratio < 1.0 or self.grad_clip <= 0:
            raise ValueError("lr / grad_clip 必须 > 0，weight_decay >= 0，warmup_ratio 在 [0, 1) 内")
        if self.encoder_lr_mult <= 0 or self.amp_dtype not in AMP_DTYPES:
            raise ValueError(f"encoder_lr_mult 必须 > 0，amp_dtype 必须是 {tuple(AMP_DTYPES)} 之一")
        if self.log_every_steps < 1:
            raise ValueError("log_every_steps 必须 >= 1")


@dataclass
class FoldFit:
    """一折 Stage 2 训练的结果。"""

    state: dict[str, torch.Tensor]  # 验证集 RankIC 最优那一轮的权重（CPU 上）
    best_epoch: int
    best_valid_ic: float
    epochs_run: int
    history: list[dict[str, float]] = field(default_factory=list)  # 每轮的训练损失、验证 RankIC、学习率与耗时
    seconds: float = 0.0
    peak_vram_mib: float = 0.0


def setup_runtime(device: str, seed: int) -> torch.device:
    """选择设备并固定随机性，返回设备。

    * ``device="auto"``：有 CUDA 就用 GPU，否则 CPU；
    * 固定 Python / numpy / torch 的随机种子；GPU 上关闭 cuDNN 的自动算法挑选，并关闭 flash / memory-efficient
      注意力内核（它们的反向传播用到非确定的原子加），注意力统一走确定的数学实现。
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("请求了 CUDA 设备，但当前 PyTorch 不可用 CUDA")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS 归约顺序固定（须在首次使用 CUDA 之前设置）
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    return dev


def autocast(device: torch.device, amp_dtype: str | None) -> contextlib.AbstractContextManager:
    """GPU 上的自动混合精度；CPU 或 ``fp32`` 时为空上下文。"""
    dtype = AMP_DTYPES[amp_dtype or "fp32"]
    if dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def lr_schedule(total_steps: int, warmup_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps  # 线性预热
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))  # 余弦退火到 0

    return factor


def peak_vram_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 2**20


@torch.no_grad()
def predict(
    model: STFModel,
    dataset: PanelDataset,
    sections: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """对给定截面的**全部可交易成员**打分（主头 ``pred_net_24h``）。

    返回 ``(flat, score)``：``flat`` 是这些截面（按时间升序）的成员下标（:meth:`PanelDataset.flat_members`），
    ``score`` 与之间序。推理只依赖截面自身的输入，截面之间互不影响。
    """
    model.eval()
    sections = np.sort(np.asarray(sections, dtype=np.int64))
    flat = dataset.flat_members(sections)
    scores = np.empty(flat.size, dtype=np.float64)
    offset = 0
    with torch.inference_mode(), autocast(device, amp_dtype):
        for start in range(0, len(sections), batch_size):
            raw = dataset.gather(sections[start : start + batch_size])
            mask = torch.from_numpy(raw["mask"]).to(device)
            x_seq = torch.from_numpy(raw["x"]).to(device, non_blocking=True)
            macro = torch.from_numpy(raw["macro"]).to(device, non_blocking=True)
            out = model(x_seq, mask, macro)[MAIN_HEAD][mask].float().cpu().numpy()
            scores[offset : offset + out.size] = out
            offset += out.size
    assert offset == flat.size
    return flat, scores


def validation_rank_ic(
    model: STFModel,
    dataset: PanelDataset,
    sections: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    amp_dtype: str | None,
) -> float:
    """验证集 24H 净收益 RankIC：逐截面 Spearman 秩相关的均值（用裁判层的 :func:`src.judge.metrics.rank_ic_table` 计算，
    与样本外报告里的净 RankIC 是同一个函数、同一个收益列）。"""
    flat, scores = predict(model, dataset, sections, device=device, batch_size=batch_size, amp_dtype=amp_dtype)
    frame = dataset.valid_frame(sections).with_columns(pl.Series("score", scores[dataset.mem_valid[flat]]))
    ic = mt.rank_ic_table(frame, target_col=NET_RETURN_COL)["rank_ic"]
    return float(ic.mean()) if ic.len() else float("nan")


def _micro_batches(raw: dict[str, np.ndarray], size: int) -> Iterator[dict[str, np.ndarray]]:
    n = raw["x"].shape[0]
    for start in range(0, n, size):
        yield {key: value[start : start + size] for key, value in raw.items()}


def fit_fold(
    model: STFModel,
    dataset: PanelDataset,
    split: FoldSplit,
    fold: sp.Fold,
    *,
    loss_params: LossParams,
    train_params: TrainParams,
    device: torch.device,
    seed: int,
    pretrained_encoder: bool = False,
    console: Console | None = None,
) -> FoldFit:
    """一折的 Stage 2 训练：按验证集 24H 净收益 RankIC 早停，返回最优那一轮的权重。

    Args:
        pretrained_encoder: ``model`` 是否已载入 Stage 1 预训练的时序编码器（是则编码器用 ``lr × encoder_lr_mult``）。
        seed: 该折的随机种子（丢弃、截面打乱顺序）。
    """
    con = console or Console(quiet=True)
    tp = train_params
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model.to(device)
    groups = parameter_groups(model, weight_decay=tp.weight_decay, encoder_lr_mult=tp.encoder_lr_mult if pretrained_encoder else None)
    optimizer = torch.optim.AdamW([{**group, "lr": tp.lr * float(group["lr_mult"])} for group in groups], lr=tp.lr)
    train_sections = np.asarray(split.train, dtype=np.int64)
    weight_all = dataset.decay_weights(train_sections, fold.train_end)
    batch_size = tp.micro_batch_size * tp.grad_accum_steps
    steps_per_epoch = math.ceil(len(train_sections) / batch_size)
    warmup_steps = max(1, int(tp.warmup_ratio * steps_per_epoch * tp.max_epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule(steps_per_epoch * tp.max_epochs, warmup_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and tp.amp_dtype == "fp16")

    best_ic, best_state, best_epoch, stale = -math.inf, None, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(1, tp.max_epochs + 1):
        model.train()
        order = rng.permutation(len(train_sections))
        sums: dict[str, float] = {}
        epoch_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), batch_size), start=1):
            chosen = order[start : start + batch_size]
            raw = dataset.gather(train_sections[chosen])
            # 整个优化器 batch 的归一化分母：只依赖目标与权重，各 micro-batch 共用
            normalizers = loss_normalizers(torch.from_numpy(raw["valid"]), torch.from_numpy(weight_all[chosen]))
            if normalizers["huber"] <= 0:
                continue
            micro = list(_micro_batches(raw, tp.micro_batch_size))
            for i, part in enumerate(micro, start=1):
                targets = torch.from_numpy(part["targets"]).to(device)
                valid = torch.from_numpy(part["valid"]).to(device)
                weight = torch.from_numpy(weight_all[chosen][(i - 1) * tp.micro_batch_size : i * tp.micro_batch_size]).to(device)
                with autocast(device, tp.amp_dtype):
                    outputs = model(torch.from_numpy(part["x"]).to(device, non_blocking=True), valid, torch.from_numpy(part["macro"]).to(device))
                normalized = normalize_terms(loss_terms(outputs, targets, valid, weight, loss_params), normalizers)
                loss = torch.stack(list(normalized.values())).sum()
                scaler.scale(loss).backward()
                for key, value in normalized.items():
                    sums[key] = sums.get(key, 0.0) + float(value.detach())
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if tp.log_every_steps and step % tp.log_every_steps == 0:
                shown = {k: v / step for k, v in sums.items()}
                con.print(
                    f"      epoch {epoch} step {step}/{steps_per_epoch}  loss {sum(shown.values()):.4f}  "
                    f"main IC {-shown[f'{MAIN_HEAD}.ic']:.4f}  lr {scheduler.get_last_lr()[0]:.2e}"
                )
        valid_ic = validation_rank_ic(
            model, dataset, split.valid, device=device, batch_size=tp.valid_batch_size, amp_dtype=tp.amp_dtype
        )
        n_steps = max(1, steps_per_epoch)
        record: dict[str, float] = {
            "epoch": epoch,
            "train_loss": sum(sums.values()) / n_steps,
            "valid_rank_ic": valid_ic,
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": time.perf_counter() - epoch_started,
            "peak_vram_mib": peak_vram_mib(device),
            **{f"train_{key}": value / n_steps for key, value in sums.items()},
        }
        history.append(record)
        improved = valid_ic > best_ic
        if improved:
            best_ic, best_epoch, stale = valid_ic, epoch, 0
            best_state = {key: value.detach().to("cpu").clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        con.print(
            f"    fold {fold.index} epoch {epoch}/{tp.max_epochs}  train loss {record['train_loss']:.4f}  "
            f"valid RankIC {valid_ic:.4f}{' *' if improved else ''}  {record['seconds']:.0f}s"
            + (f"  peak VRAM {record['peak_vram_mib']:.0f} MiB" if device.type == "cuda" else "")
        )
        if stale >= tp.patience:
            con.print(f"    fold {fold.index} 早停：验证集 RankIC 连续 {stale} 轮没有提升")
            break
    if best_state is None:
        raise RuntimeError(f"第 {fold.index} 折的验证集 RankIC 始终无法计算（没有可用的验证截面）")
    model.load_state_dict(best_state)
    return FoldFit(
        state=best_state,
        best_epoch=best_epoch,
        best_valid_ic=float(best_ic),
        epochs_run=len(history),
        history=history,
        seconds=time.perf_counter() - started,
        peak_vram_mib=peak_vram_mib(device),
    )
