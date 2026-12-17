"""【独立 AI 线 · 阶段十五-B 第二批】双分支因果 TCN（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 3.2）。

三路表征拼接后经融合层接与 ``M0``（G2-P）完全相同的 5 个线性任务头（主任务 24H 含资金费横截面残差收益 + 4 个辅助头）：

* **分支 A（小时行情）**：既有 ``[6, 168]`` 1H 因果序列（折内按拟合段标准化）→ ``Conv1d(6, C_h, 1)`` 输入投影 → 5 个左侧膨胀因果
  残差块（阶段九的 :class:`CausalBlock` 原样复用：膨胀 ``[1, 2, 4, 8, 16]``、核 3、LayerNorm + GELU + Dropout，感受野 125h）→
  掩码池化表征 ``concat(末步特征, 有效槽均值)`` ``[2 C_h]``；
* **分支 B（5 分钟衍生品）**：``[8, 288]`` 分钟网格序列（4 个数值通道 + 4 个掩码通道，:mod:`src.indep_ai.grid_5m` 的 S0 / S1 / S2
  视图）→ ``Conv1d(8, C_m, 1)`` → 7 个残差块（膨胀 ``[1, 2, 4, 8, 16, 32, 64]``，感受野 509 槽 ≥ 288 槽）→ 掩码池化表征 ``[2 C_m]``；
  **整窗没有任何有效槽时该表征硬置零**（S0 的每一个样本都是这样）；
* **分支 C（静态表格）**：原 28 维表格特征（折内 :class:`src.indep_ai.dataset.TableScaler`，绝不带扩展特征）原样 ``[28]``；
* **融合层**：``Linear(2 C_h + 2 C_m + 28, F) → LayerNorm(F) → GELU → Dropout``，再接 5 个 ``Linear(F, 1)``。

可训练参数量闭式（:func:`param_count`）：``30 C_h² + 37 C_h``（分支 A）+ ``42 C_m² + 51 C_m``（分支 B）+ ``(2 C_h + 2 C_m + 29) F``
（融合层）+ ``2 F``（LayerNorm）+ ``5 (F + 1)``（任务头）。缺省 ``C_h = 40``、``C_m = 32``、``F = 96`` 共 **111,405** 个参数，
落在规格书锁定的 ``100,000 ~ 150,000`` 里（配置偏离这个范围直接报错；训练时另与实际可训练张量元素总数核对）。

训练口径与 ``G2-P`` 完全相同（规格书 1.1，零搜索）：``AdamW(lr=1e-3, weight_decay=1e-3)``、梯度裁剪 ``max_norm=1.0``、
``SmoothL1Loss(beta=1.0)``（折内标准化尺度）、批量 256（``accum_steps > 1`` 时按相同步数做梯度累积保持等效批量）、最多 30 轮、
按验证段**主任务**损失早停（耐心 6 轮），恢复验证最优权重；每个目标先按登记范围截断、再在拟合段上标准化；推理时主任务输出
还原回收益单位。``curves`` 为真时另记同口径（``eval()`` 模式、float32）训练曲线（阶段十五-B 规格书 1.2），拟合段只在最优权重上算一次（见下文）。

工程提速（研发团队 2026-12-17 指示；三组 ``S0`` / ``S1`` / ``S2`` 同一口径，网络结构、损失与种子都不变）：

* **不再整折常驻显存**：输入张量全程留在 CPU（float32），训练时逐微批 ``pin_memory()`` 后 ``non_blocking=True`` 送设备，评估逐批送设备；
  评估批量 :data:`EVAL_BATCH` = 512；
* **CUDA 混合精度**：训练前向在 ``torch.autocast("cuda", dtype=torch.bfloat16)`` 下做（bf16 不需要梯度缩放；SmoothL1 由 autocast 自动升回
  float32 计算），``cudnn.benchmark = True``、关闭确定性算法（``use_deterministic_algorithms(False)``）；随机种子照旧固定，所以
  ``S0`` / ``S1`` / ``S2`` 仍是同口径对照，但同一份配置跨进程不再保证逐位相同。早停的验证损失、测试段预测与同口径曲线一律在 float32 下
  评估；CPU 设备保持 float32 + 确定性算法。进程级的这些开关只在本函数内生效，结束（含异常）时恢复调用前的值；
* **分钟分支短路**：视图是 S0（数值与掩码全置零），或调用方确认这一批样本的分钟窗口都没有有效槽（``forward(…, minute_empty=True)``）
  时，分钟分支的表征恒为 0，直接生成全零 ``[B, 2 C_m]``，不前向也不反向 ``self.minute``（与原式完全相同）；
* **拟合段曲线只在最优权重上算一次**：``curves`` 为真时验证段曲线逐轮照记（早停本来就要算这一次验证预测），拟合段曲线在早停结束、
  恢复最优权重之后只前向一次，写进 :obj:`FoldFit` 的 ``info["curve_best"]``，不再逐轮把整个拟合段重新前向一遍。

``torch`` 只在本模块内惰性导入：没装 ``indep_ai`` extra 时导入本模块与 :func:`param_count` 照常可用。
"""
from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import grid_5m as g5
from . import models_mlp as mlp
from .dataset import N_CHANNELS, N_FEATURES, FoldFit, TableScaler
from .models_tcn import KERNEL, device_info, huber_loss, peak_rss_mb, pick_device, trainable_params

TCN_DUAL = "tcn_dual"
DILATIONS_HOUR: tuple[int, ...] = (1, 2, 4, 8, 16)  # 分支 A：阶段九 TCN 的 5 个残差块
DILATIONS_MINUTE: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)  # 分支 B：7 个残差块，感受野 509 槽 >= 288 槽
RECEPTIVE_FIELD_HOUR = 1 + 2 * (KERNEL - 1) * sum(DILATIONS_HOUR)  # 125h
RECEPTIVE_FIELD_MINUTE = 1 + 2 * (KERNEL - 1) * sum(DILATIONS_MINUTE)  # 509 槽
N_HEADS = 1 + len(mlp.AUX_NAMES)  # 主任务 + 4 个辅助头（与 M0 相同）
PARAM_RANGE = (100_000, 150_000)  # 规格书 3.2 锁定的总参数量区间
EVAL_BATCH = 512  # 评估（早停的验证预测 / 测试段预测 / 同口径曲线）每批送设备的样本数（研发团队 2026-12-17：由 1024 降到 512，压显存峰值）

_CLASSES: dict[str, type] | None = None


@dataclass(frozen=True)
class DualParams:
    """双分支因果 TCN 的事前锁定结构与训练超参（规格书 1.1 / 3.2；零搜索）。"""

    channels_hour: int = 40
    channels_minute: int = 32
    fusion: int = 96
    minute_view: str = g5.VIEW_RAW  # zero = S0 / hour_mean = S1 / raw = S2
    dropout: float = 0.20
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 256
    accum_steps: int = 1  # 梯度累积步数：等效批量 = batch_size（微批 = batch_size // accum_steps）
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    aux_weight: float = 0.25
    # 工程提速（研发团队 2026-12-17 指示；只在 CUDA 设备上生效，CPU 一律 float32 + 确定性算法）
    mixed_precision: bool = True  # 训练前向 torch.autocast("cuda", dtype=torch.bfloat16)；评估仍用 float32
    cudnn_benchmark: bool = True  # torch.backends.cudnn.benchmark
    deterministic: bool = False  # torch.use_deterministic_algorithms / cudnn.deterministic（种子照旧固定；跨进程不再保证逐位相同）
    device: str = "auto"  # auto | cpu | cuda

    def __post_init__(self) -> None:
        if min(self.channels_hour, self.channels_minute, self.fusion, self.batch_size, self.accum_steps, self.max_epochs, self.patience) < 1:
            raise ValueError("channels_hour / channels_minute / fusion / batch_size / accum_steps / max_epochs / patience 必须 >= 1")
        if self.batch_size % self.accum_steps:
            raise ValueError(f"batch_size 必须能被 accum_steps 整除（等效批量 = batch_size），得到 {self.batch_size} 与 {self.accum_steps}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.smooth_l1_beta <= 0 or self.aux_weight <= 0:
            raise ValueError("lr / grad_clip / smooth_l1_beta / aux_weight 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")
        if self.minute_view not in g5.VIEWS:
            raise ValueError(f"minute_view 只能是 {g5.VIEWS} 之一，得到 {self.minute_view!r}")
        total = param_count(self)
        if not PARAM_RANGE[0] <= total <= PARAM_RANGE[1]:
            raise ValueError(f"双分支因果 TCN 的总参数量 {total:,} 不在规格书锁定的 {PARAM_RANGE[0]:,} ~ {PARAM_RANGE[1]:,} 内")


def branch_param_count(channels: int, in_channels: int, blocks: int) -> int:
    """一个分支的可训练参数量：输入投影 ``in × C + C`` + 每个残差块 ``6 C² + 6 C``（两个核 3 的因果卷积 + 两个 LayerNorm）。"""
    return in_channels * channels + channels + blocks * (6 * channels * channels + 6 * channels)


def param_count(params: DualParams | None = None) -> int:
    """可训练参数量的闭式（见模块文档）；``params`` 缺省是登记的结构。"""
    p = params or DualParams()
    concat = 2 * p.channels_hour + 2 * p.channels_minute + N_FEATURES
    return int(
        branch_param_count(p.channels_hour, N_CHANNELS, len(DILATIONS_HOUR))
        + branch_param_count(p.channels_minute, g5.N_GRID_CHANNELS, len(DILATIONS_MINUTE))
        + concat * p.fusion + p.fusion + 2 * p.fusion + N_HEADS * (p.fusion + 1)
    )


def _classes() -> dict[str, type]:
    """惰性构建 ``{"branch": Branch, "dual": DualTcn}``（首次调用时才导入 torch；残差块复用阶段九的定义）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        from .models_tcn import _classes as tcn_classes

        causal_block = tcn_classes()[1]

        class Branch(nn.Module):
            def __init__(self, in_channels: int, channels: int, dilations: tuple[int, ...], dropout: float) -> None:
                super().__init__()
                self.proj = nn.Conv1d(in_channels, channels, kernel_size=1)
                self.blocks = nn.ModuleList(causal_block(channels, dilation, dropout) for dilation in dilations)

            def forward(self, x: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
                """``[B, in, L]`` → ``[B, 2C]``：末步特征 + 按 ``mask`` ``[B, L]`` 加权的全程均值（第 l 步只依赖第 l 步及之前的输入）。"""
                h = self.proj(x)
                for block in self.blocks:
                    h = block(h)
                mean = (h * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1.0)
                return torch.cat([h[:, :, -1], mean], dim=1)

        class DualTcn(nn.Module):
            def __init__(self, params: DualParams, in_table: int) -> None:
                super().__init__()
                self.hour = Branch(N_CHANNELS, params.channels_hour, DILATIONS_HOUR, params.dropout)
                self.minute = Branch(g5.N_GRID_CHANNELS, params.channels_minute, DILATIONS_MINUTE, params.dropout)
                self.minute_channels, self.minute_all_empty = params.channels_minute, params.minute_view == g5.VIEW_ZERO
                self.fusion = nn.Linear(2 * params.channels_hour + 2 * params.channels_minute + in_table, params.fusion)
                self.norm = nn.LayerNorm(params.fusion)
                self.drop = nn.Dropout(params.dropout)
                self.heads = nn.ModuleList([nn.Linear(params.fusion, 1) for _ in range(N_HEADS)])

            def forward(self, x_hour: "torch.Tensor", x_minute: "torch.Tensor", x_table: "torch.Tensor", minute_empty: bool | None = None) -> "torch.Tensor":
                """``minute_empty``：调用方声明这一批的每个样本整窗都没有有效分钟槽（True）/ 至少有一个有效槽（False）；缺省时自己看
                ``present`` 判断（一次设备 → 主机同步）。S0 的视图（数值与掩码全置零）或整批全空时分钟分支的表征恒为 0：直接生成
                全零 ``[B, 2 C_m]``，不前向也不反向 ``self.minute``——与原式完全相同。"""
                rep_hour = self.hour(x_hour, x_hour[:, N_CHANNELS - 1, :])
                present = x_minute[:, g5.N_GRID_VALUES :, :].amax(dim=1)  # [B, 288]：该槽至少有一个通道有效
                row_present = present.amax(dim=1) > 0  # [B]：整窗至少有一个有效槽
                if minute_empty is None:
                    minute_empty = not bool(row_present.any())
                if self.minute_all_empty or minute_empty:
                    rep_minute = x_minute.new_zeros((x_hour.shape[0], 2 * self.minute_channels))
                else:
                    rep_minute = self.minute(x_minute, present) * row_present.unsqueeze(1).to(torch.float32)
                z = self.drop(F.gelu(self.norm(self.fusion(torch.cat([rep_hour, rep_minute, x_table], dim=1)))))
                return torch.cat([head(z) for head in self.heads], dim=1)  # [B, 5]：第 0 列是主任务

        _CLASSES = {"branch": Branch, "dual": DualTcn}
    return _CLASSES


def build_dual(params: DualParams, in_table: int = N_FEATURES):
    """构造双分支因果 TCN（``torch`` 在这里才惰性导入）。"""
    return _classes()["dual"](params, in_table)


def _predict(
    model, hour: Any, minute: Any, table: Any, device: str, batch: int = EVAL_BATCH, empty: np.ndarray | None = None,
) -> np.ndarray:
    """``eval()`` 模式下、float32（不开 autocast）分批预测 ``[m, 5]``（输入留在 CPU，逐批送设备）。``empty`` 是与各行对齐的布尔向量
    （True = 该样本的分钟窗口整窗没有有效槽）：整批都为 True 时告诉模型跳过分钟分支（:meth:`DualTcn.forward` 的 ``minute_empty``）。"""
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for a in range(0, hour.shape[0], batch):
            flag = None if empty is None else bool(empty[a:a + batch].all())
            part = model(hour[a:a + batch].to(device), minute[a:a + batch].to(device), table[a:a + batch].to(device), minute_empty=flag)
            out.append(part.float().cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.empty((0, N_HEADS), dtype=np.float64)


def fit_predict_dual(
    seq: np.ndarray, minute: np.ndarray, tab: np.ndarray, main_target: np.ndarray, aux_targets: dict[str, np.ndarray] | None,
    fit: np.ndarray, val: np.ndarray, test: np.ndarray, params: DualParams, seed: int, *, label_clip: float, table_clip: float,
    feature_names: Sequence[str] | None = None, curves: bool = False,
) -> FoldFit:
    """在一折上训练双分支因果 TCN 并预测测试段。

    Args:
        seq: 已按本折拟合段标准化好的小时序列 ``[n, 6, 168]``（float32；``valid_mask`` 通道不标准化）。
        minute: 分钟分支输入 ``[m, 8, 288]``（float32），行序 = ``concat(fit, val, test)``，已按本折拟合段完成标准化并构造成
            ``params.minute_view`` 指定的视图（:func:`src.indep_ai.grid_5m.minute_branch_input`）。
        tab: 28 维同源表格特征 ``[n, 28]``（含 NaN）；中位数填补与标准化统计量只来自拟合段。
        main_target / aux_targets / fit / val / test / params / seed / label_clip / table_clip: 与
            :func:`src.indep_ai.models_mlp.fit_predict_mlp` 同一口径（多任务）。
    """
    import torch
    import torch.nn.functional as F

    started = time.perf_counter()
    if aux_targets is None or set(aux_targets) != set(mlp.AUX_NAMES):
        raise ValueError(f"双分支因果 TCN 需要全部 {len(mlp.AUX_NAMES)} 个辅助标签 {mlp.AUX_NAMES}")
    tab, seq, minute = np.asarray(tab), np.asarray(seq), np.asarray(minute)
    fit, val, test = (np.asarray(part, dtype=np.int64) for part in (fit, val, test))
    rows = np.concatenate([fit, val, test])
    if tab.ndim != 2 or tab.shape[1] < 1 or tab.shape[0] != np.asarray(main_target).shape[0] or seq.shape[:2] != (tab.shape[0], N_CHANNELS):
        raise ValueError(f"表格特征须是 [n, d]（d >= 1）且与主任务标签、小时序列 [n, {N_CHANNELS}, L] 同行，得到 {tab.shape} 与 {seq.shape}")
    if minute.shape != (rows.size, g5.N_GRID_CHANNELS, g5.WINDOW_SLOTS):
        raise ValueError(f"分钟分支输入须是 [{rows.size}, {g5.N_GRID_CHANNELS}, {g5.WINDOW_SLOTS}]（行序 = concat(fit, val, test)），得到 {minute.shape}")
    names = list(feature_names) if feature_names is not None else None
    if names is not None and len(names) != int(tab.shape[1]):
        raise ValueError(f"feature_names 有 {len(names)} 个名字，与表格特征的 {tab.shape[1]} 列对不上")
    device = pick_device(params.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    on_cuda = device == "cuda"
    use_amp = on_cuda and params.mixed_precision  # CUDA 混合精度（bf16 的指数范围与 float32 相同，不需要梯度缩放）；CPU 设备保持 float32
    cudnn_benchmark, deterministic = (params.cudnn_benchmark, params.deterministic) if on_cuda else (False, True)

    # 折内仅用拟合段估计中位数填补与标准化统计量；拟合段整列缺失的列估计不出统计量，对全部行固定填 0.0
    scaler = TableScaler.fit(tab, fit, table_clip, zero_unestimatable=True)
    all_nan = [int(column) for column in np.flatnonzero(scaler.all_nan)]
    n_fit, n_val = int(fit.size), int(val.size)
    main_raw, mu_main, std_main = mlp._scale_target(main_target, fit, (mlp.MAIN_CLIP_FLOOR, mlp.MAIN_CLIP_CEIL))
    main_norm = (main_raw[rows] - mu_main) / (std_main + 1e-8)
    y_main = torch.from_numpy(np.where(np.isfinite(main_norm), main_norm, 0.0).astype(np.float32))
    matrix = np.full((rows.size, len(mlp.AUX_NAMES)), np.nan, dtype=np.float64)  # 折内标准化的辅助标签（保留 NaN 供曲线按有效标签取样本）
    aux_stats: dict[str, dict[str, float]] = {}
    for h, name in enumerate(mlp.AUX_NAMES):
        clipped, mu, std = mlp._scale_target(aux_targets[name], fit, mlp.AUX_CLIPS[name])
        matrix[:, h] = (clipped[rows] - mu) / (std + 1e-8)
        aux_stats[name] = {"mu": mu, "std": std}
    y_aux = torch.from_numpy(np.nan_to_num(matrix, nan=0.0).astype(np.float32))

    # 输入张量全程留在 CPU（float32），不整折常驻显存：训练逐微批 pin_memory() 后 non_blocking 送设备，评估逐批送设备
    hour_t = torch.from_numpy(np.ascontiguousarray(seq[rows], dtype=np.float32))
    minute_t = torch.from_numpy(np.ascontiguousarray(minute, dtype=np.float32))
    table_t = torch.from_numpy(np.ascontiguousarray(scaler.transform(tab[rows]).astype(np.float32)))
    fit_parts = (hour_t[:n_fit], minute_t[:n_fit], table_t[:n_fit], y_main[:n_fit], y_aux[:n_fit])
    empty = minute[:, g5.N_GRID_VALUES :, :].max(axis=(1, 2)) == 0  # 整窗没有任何有效槽：分钟分支的表征恒为 0，不必前向
    empty_fit = torch.from_numpy(empty[:n_fit])
    y_val_main = y_main[n_fit:n_fit + n_val]
    mask_fit_np = np.isfinite(matrix[:n_fit])
    if curves:  # 同口径曲线用的目标：训练送进网络、早停也盯着的同一份 float32 目标（辅助头另带有效标签掩码）
        aux_fit = (y_aux[:n_fit].numpy(), mask_fit_np)
        aux_val = (y_aux[n_fit:n_fit + n_val].numpy(), np.isfinite(matrix[n_fit:n_fit + n_val]))
    val_parts = (hour_t[n_fit:n_fit + n_val], minute_t[n_fit:n_fit + n_val], table_t[n_fit:n_fit + n_val])
    test_parts = (hour_t[n_fit + n_val:], minute_t[n_fit + n_val:], table_t[n_fit + n_val:])
    flags = (  # 进程级的 torch 开关：只在下面这段里改，结束时（含异常）恢复调用前的值
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
    )
    try:
        # 工程提速（研发团队 2026-12-17 指示）：CUDA 上 cudnn.benchmark、关闭确定性算法、训练前向 bf16 autocast（评估一律 float32）；
        # CPU 设备保持原口径（cudnn.benchmark 关、确定性算法开）。种子照旧固定：S0 / S1 / S2 仍是同口径对照。
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = cudnn_benchmark, not deterministic
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = build_dual(params, int(tab.shape[1])).to(device)
        n_params = trainable_params(model)
        if n_params != param_count(params):
            raise RuntimeError(f"双分支因果 TCN 的实际参数量 {n_params} 与闭式 {param_count(params)} 不一致")
        optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        micro, n_aux = params.batch_size // params.accum_steps, len(mlp.AUX_NAMES)
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        history: list[dict[str, Any]] = []
        best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
        skipped = {"fit": 0, "fit_total": 0}  # 分钟分支被短路掉的训练微批（S0 全部；S1 / S2 是整批都没有有效分钟槽的微批）

        def send(part: Any, index_cpu: Any) -> Any:
            """CPU 侧按索引取出一个微批：CUDA 上 ``pin_memory()`` 后 ``non_blocking=True`` 送设备（页锁内存上的异步拷贝）。"""
            picked = part[index_cpu]
            return picked.pin_memory().to(device, non_blocking=True) if on_cuda else picked.to(device)

        def loss_of(out: "torch.Tensor", target_main: "torch.Tensor", yb_aux: Any, b: int, weight: float) -> "torch.Tensor":
            """一个微批的训练损失 × ``weight``：主任务 SmoothL1 + ``aux_weight`` × 各辅助头在该批有效标签上的 SmoothL1。"""
            total = F.smooth_l1_loss(out[:, 0], target_main, beta=params.smooth_l1_beta)
            for h in range(n_aux):
                count = int(counts[b, h])
                if count:
                    rows_h = padded[b, h, :count]
                    total = total + params.aux_weight * F.smooth_l1_loss(out[rows_h, h + 1], yb_aux[rows_h, h], beta=params.smooth_l1_beta)
            return total * weight

        for epoch in range(1, params.max_epochs + 1):
            clock = time.perf_counter()
            model.train()
            order = rng.permutation(n_fit)
            picks, counts = mlp._aux_picks(order, mask_fit_np, micro)  # 每个微批各辅助头的有效标签下标：CPU 上一次算好，整轮只送设备一次
            padded = torch.from_numpy(picks).to(device)
            epoch_loss = torch.zeros((), dtype=torch.float64, device=device)
            starts = list(range(0, n_fit, micro))
            for g in range(0, len(starts), params.accum_steps):  # 每 accum_steps 个微批做一次参数更新（等效批量 = batch_size）
                group = starts[g:g + params.accum_steps]
                weight = 1.0 / len(group)
                optimizer.zero_grad(set_to_none=True)
                for b, a in enumerate(group):
                    index_cpu = torch.from_numpy(order[a:a + micro])
                    minute_empty = bool(empty_fit[index_cpu].all())
                    skipped["fit"] += int(minute_empty or model.minute_all_empty)
                    skipped["fit_total"] += 1
                    with autocast:
                        out = model(*(send(part, index_cpu) for part in fit_parts[:3]), minute_empty=minute_empty)
                        loss = loss_of(out, send(fit_parts[3], index_cpu), send(fit_parts[4], index_cpu), g + b, weight)
                    loss.backward()
                    epoch_loss += loss.detach().double() * index_cpu.numel() * len(group)  # 设备侧 float64 累加，每轮只读回一次
                torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
                optimizer.step()
            val_out = _predict(model, *val_parts, device, empty=empty[n_fit:n_fit + n_val])
            val_loss = huber_loss(val_out[:, 0], y_val_main.numpy(), params.smooth_l1_beta)
            entry: dict[str, Any] = {"epoch": epoch, "train_loss": float(epoch_loss) / max(n_fit, 1), "val_loss": val_loss}
            if curves:  # 验证段曲线逐轮照记（早停本来就要算这一次验证预测）；拟合段曲线等恢复最优权重后只算一次（curve_best）
                entry["val"] = mlp._segment_curve(
                    val_out, y_val_main.numpy(), aux_val[0], aux_val[1], int(np.isfinite(main_norm[n_fit:n_fit + n_val]).sum()), params, mlp.MLP_MULTITASK,
                )
            entry["seconds"] = time.perf_counter() - clock
            history.append(entry)
            if val_loss < best_loss:  # NaN 永远不会更小
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            else:
                stale += 1
                if stale >= params.patience:
                    break
        if best_state is None:  # 验证损失全程 NaN：保留末轮权重并如实记录
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        model.load_state_dict(best_state)
        out_test = _predict(model, *test_parts, device, empty=empty[n_fit + n_val:])
        pred_test = out_test[:, 0] * std_main + mu_main
        hour_params = branch_param_count(params.channels_hour, N_CHANNELS, len(DILATIONS_HOUR))
        minute_params = branch_param_count(params.channels_minute, g5.N_GRID_CHANNELS, len(DILATIONS_MINUTE))
        info: dict[str, Any] = {
            **device_info(device), "model": TCN_DUAL, "n_params": n_params, "n_features": int(tab.shape[1]),
            "minute_view": params.minute_view,
            "n_params_by_branch": {"hour": hour_params, "minute": minute_params, "fusion_and_heads": n_params - hour_params - minute_params},
            "receptive_fields": {"hour_hours": RECEPTIVE_FIELD_HOUR, "minute_slots": RECEPTIVE_FIELD_MINUTE},
            "n_empty_minute_window": {
                "fit": int(empty[:n_fit].sum()), "val": int(empty[n_fit:n_fit + n_val].sum()), "test": int(empty[n_fit + n_val:].sum()),
            },
            "best_epoch": best_epoch, "n_epochs": len(history), "val_loss": None if best_loss == float("inf") else best_loss,
            "history": history, "n_fit": n_fit, "n_val": n_val, "n_test": int(test.size), "seed": seed,
            "seconds": time.perf_counter() - started, "peak_rss_mb": peak_rss_mb(),
            "peak_gpu_mb": (torch.cuda.max_memory_allocated() // 2**20) if on_cuda else None,
            "target_stats": {"main": {"mu": mu_main, "std": std_main}, **aux_stats},
            "all_nan_columns": all_nan,
            "all_nan_feature_names": None if names is None else [names[column] for column in all_nan],
            "feature_names": names, "pin_memory": on_cuda, "mixed_precision": use_amp,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "deterministic": torch.are_deterministic_algorithms_enabled(),
            "eval_batch": EVAL_BATCH, "n_minute_skipped_batches": dict(skipped), "accum_steps": params.accum_steps,
        }
        if curves:  # 同口径曲线：早停结束、恢复最优权重之后，拟合段与验证段在 float32 下各前向一次（不再逐轮重推整个拟合段）
            clock = time.perf_counter()
            fit_curve = mlp._segment_curve(
                _predict(model, *fit_parts[:3], device, empty=empty[:n_fit]), y_main[:n_fit].numpy(), aux_fit[0], aux_fit[1],
                int(np.isfinite(main_norm[:n_fit]).sum()), params, mlp.MLP_MULTITASK,
            )
            val_curve = mlp._segment_curve(
                _predict(model, *val_parts, device, empty=empty[n_fit:n_fit + n_val]), y_val_main.numpy(), aux_val[0], aux_val[1],
                int(np.isfinite(main_norm[n_fit:n_fit + n_val]).sum()), params, mlp.MLP_MULTITASK,
            )
            info["curve_best"] = {"epoch": best_epoch, "fit": fit_curve, "val": val_curve, "seconds": time.perf_counter() - clock}
            if 1 <= best_epoch <= len(history):
                history[best_epoch - 1]["fit"] = fit_curve  # 逐轮的拟合段曲线只有最优轮这一个点
        return FoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None)
    finally:
        (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = flags[0], flags[1]
        torch.use_deterministic_algorithms(flags[2])
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags[3], flags[4]


__all__ = [
    "DILATIONS_HOUR", "DILATIONS_MINUTE", "EVAL_BATCH", "N_HEADS", "PARAM_RANGE", "RECEPTIVE_FIELD_HOUR", "RECEPTIVE_FIELD_MINUTE", "TCN_DUAL",
    "DualParams", "branch_param_count", "build_dual", "fit_predict_dual", "param_count",
]
