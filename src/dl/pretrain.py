"""Stage 1：全市场无标注自监督预训练（docs/PHASE3_STF_SPEC.md 第 4 节第 1 点，实验层）。

按折严格防泄露：只用当前折 ``train_start <= timestamp <= train_end`` 内**全部合约**（不限于可交易币池）的 1H 原始序列，
输入窗口只向后看，不涉及任何标签，因此测试窗的数据不会进入预训练。

做法：随机遮挡每条序列 ``mask_ratio`` 的时间 Patch（用可学习 [MASK] token 替换），经时序编码器 + 轻量线性重建头，
对**被遮挡 Patch** 的 10 通道做 Huber 重建损失。完成后由调用方用 :meth:`src.dl.model.STFModel.load_encoder`
把时序编码器权重载入 Stage 2。

重建目标的量纲：10 个通道的裁剪范围相差两个数量级（如 ``log_ret_1h`` 是 ±0.25、上下影线是 [0, 1]），直接对原始数值算
Huber 会让大量纲通道主导损失。这里按规格书给定的裁剪范围做**固定的仿射缩放**（每个通道映射到 [−1, 1]）——
常数来自规格书的表格，不从任何数据估计，不违反“严禁全历史均值方差标准化”。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console

from .dataset import CHANNELS, PanelDataset
from .model import ENCODER_PREFIXES, STFModel, patchify
from .train import autocast, lr_schedule, peak_vram_mib

PRETRAIN_ONLY_PREFIXES: tuple[str, ...] = ("mask_token", "reconstruct.")  # 只在 Stage 1 使用、不迁移到 Stage 2


@dataclass(frozen=True)
class PretrainParams:
    enabled: bool = False  # false = 纯 Stage 2（P3-Run1）；true = 每折先 Stage 1 再 Stage 2（P3-Run2）
    stride_hours: int = 4  # 采样时间窗的步长
    epochs: int = 3  # 每折预训练的轮数（每轮把采样池过一遍）
    mask_ratio: float = 0.35
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.stride_hours < 1 or self.epochs < 1:
            raise ValueError("pretrain.stride_hours 与 pretrain.epochs 必须 >= 1")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("pretrain.mask_ratio 必须在 (0, 1) 内")
        if self.lr <= 0 or self.weight_decay < 0 or not 0.0 <= self.warmup_ratio < 1.0 or self.grad_clip <= 0 or self.huber_delta <= 0:
            raise ValueError("pretrain 的 lr / grad_clip / huber_delta 必须 > 0，weight_decay >= 0，warmup_ratio 在 [0, 1) 内")


@dataclass
class PretrainFit:
    """一折 Stage 1 预训练的结果。"""

    encoder_state: dict[str, torch.Tensor]  # 待载入 Stage 2 的时序编码器权重
    history: list[dict[str, float]]  # 每轮的重建损失、学习率与耗时
    n_pool: int  # 采样池里的窗口数
    n_windows_seen: int  # 实际见过的窗口数
    epochs: int  # 实际训练的轮数
    seconds: float
    peak_vram_mib: float


def channel_scale(patch_len: int) -> tuple[np.ndarray, np.ndarray]:
    """重建目标的仿射缩放（由规格书的裁剪范围给出）：返回按 ``patchify`` 的时间主序布局展开的 ``(中心, 半宽)``。"""
    low = np.array([lo for _, lo, _ in CHANNELS], dtype=np.float64)
    high = np.array([hi for _, _, hi in CHANNELS], dtype=np.float64)
    center, half = (low + high) / 2.0, (high - low) / 2.0
    return np.tile(center, patch_len), np.tile(half, patch_len)


def random_patch_mask(sequences: int, n_patches: int, mask_ratio: float, device: torch.device) -> tuple[torch.Tensor, int]:
    """每条序列等概率无放回地遮挡 ``round(mask_ratio × P)`` 个 Patch（不放回）。返回 ``(mask [S, P], 每条被遮挡的 Patch 数)``。"""
    n_masked = max(1, int(round(mask_ratio * n_patches)))
    if n_masked >= n_patches:
        raise ValueError("mask_ratio 过大：不能遮挡全部 Patch")
    noise = torch.rand(sequences, n_patches, device=device)
    chosen = noise.topk(n_masked, dim=1).indices
    return torch.zeros_like(noise, dtype=torch.bool).scatter_(1, chosen, True), n_masked


def masked_patch_loss(
    model: STFModel, x_seq: torch.Tensor, patch_mask: torch.Tensor, *, huber_delta: float
) -> torch.Tensor:
    """被遮挡 Patch 的 Huber 重建损失（对该 micro-batch 内全部被遮挡元素取平均）。"""
    reconstructed = model.reconstruct_patches(model.encode(x_seq, patch_mask))
    center, half = (torch.tensor(v, dtype=torch.float32, device=x_seq.device) for v in channel_scale(model.params.patch_len))
    target = (patchify(x_seq, model.params.patch_len, model.params.stride) - center) / half
    errors = F.huber_loss(reconstructed.float()[patch_mask], target[patch_mask], delta=huber_delta, reduction="none")
    return errors.mean()


def pretrain_encoder(
    model: STFModel,
    dataset: PanelDataset,
    pool: np.ndarray,
    *,
    params: PretrainParams,
    sequences_per_micro_batch: int,
    grad_accum_steps: int,
    device: torch.device,
    seed: int,
    amp_dtype: str,
    console: Console | None = None,
) -> PretrainFit:
    """在采样池 ``pool``（窗口末根行号）上做 Masked Patch 预训练，原地更新 ``model`` 的时序编码器。

    一个优化器步 = ``grad_accum_steps`` 个 micro-batch，每个 micro-batch ``sequences_per_micro_batch`` 条序列
    （与 Stage 2 的单步序列数相同：``micro_batch_size × N_max``）。
    """
    con = console or Console(quiet=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    if pool.size == 0:
        raise RuntimeError("Stage 1 的采样池为空")
    model.to(device)
    names = dict(model.named_parameters())
    trainable = [name for name in names if name.startswith(ENCODER_PREFIXES) or name.startswith(PRETRAIN_ONLY_PREFIXES)]
    for name, param in names.items():
        param.requires_grad_(name in trainable)  # 只训练时序编码器、[MASK] token 与重建头
    trainable_params = [names[name] for name in trainable]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in trainable_params if p.ndim > 1], "weight_decay": params.weight_decay},
            {"params": [p for p in trainable_params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=params.lr,
    )
    batch_size = sequences_per_micro_batch * grad_accum_steps
    steps_per_epoch = math.ceil(pool.size / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_schedule(steps_per_epoch * params.epochs, max(1, int(params.warmup_ratio * steps_per_epoch * params.epochs)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == "fp16")
    history: list[dict[str, float]] = []
    seen = 0
    for epoch in range(1, params.epochs + 1):
        model.train()
        order = np.random.default_rng(np.random.SeedSequence([seed, 10_000 + epoch])).permutation(pool.size)
        epoch_started, epoch_loss, epoch_windows = time.perf_counter(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, order.size, batch_size):
            chosen = pool[order[start : start + batch_size]]
            n_micro = math.ceil(len(chosen) / sequences_per_micro_batch)
            for i in range(n_micro):
                rows = chosen[i * sequences_per_micro_batch : (i + 1) * sequences_per_micro_batch]
                x_seq = torch.from_numpy(dataset.sequences(rows)).to(device, non_blocking=True)
                with autocast(device, amp_dtype):
                    patch_mask, _ = random_patch_mask(x_seq.shape[0], model.params.n_patches, params.mask_ratio, device)
                    loss = masked_patch_loss(model, x_seq, patch_mask, huber_delta=params.huber_delta)
                scaler.scale(loss / n_micro).backward()
                epoch_loss += float(loss.detach()) * len(rows)
                epoch_windows += len(rows)
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, params.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        seen += epoch_windows
        record = {
            "epoch": epoch,
            "loss": epoch_loss / max(1, epoch_windows),
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": time.perf_counter() - epoch_started,
            "peak_vram_mib": peak_vram_mib(device),
        }
        history.append(record)
        con.print(
            f"    fold Stage 1 epoch {epoch}/{params.epochs}  masked-patch Huber {record['loss']:.4f}  "
            f"{record['seconds']:.0f}s" + (f"  peak VRAM {record['peak_vram_mib']:.0f} MiB" if device.type == "cuda" else "")
        )
    for param in model.parameters():
        param.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    return PretrainFit(
        encoder_state=model.encoder_state(),
        history=history,
        n_pool=int(pool.size),
        n_windows_seen=int(seen),
        epochs=params.epochs,
        seconds=time.perf_counter() - started,
        peak_vram_mib=peak_vram_mib(device),
    )
