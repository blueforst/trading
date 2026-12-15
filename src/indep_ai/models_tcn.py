"""【独立 AI 线 · N1 / N2 / N3】同构共享权重因果 TCN（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 3.2）。

三档网络只差隐藏通道宽度 ``C``（30 / 56 / 96），其余完全相同：

* 输入投影 ``Conv1d(6, C, kernel_size=1)``；
* 5 个因果扩张残差块（``dilation ∈ [1, 2, 4, 8, 16]``，``kernel_size = 3``）：每块
  ``CausalConv1d → LayerNorm(C) → GELU → Dropout(0.20) → CausalConv1d → LayerNorm(C) → GELU → Dropout(0.20) + Residual``；
  LayerNorm 锁定在**通道维**上（无分组约束），感受野 ``1 + 2 × 3 × (1 + 2 + 4 + 8 + 16) = 125h``；
* 读出头：``concat(h[:, :, -1], masked_mean(h, valid_mask)) → Linear(2C, C) → GELU → Dropout(0.20) → Linear(C, 1)``。

可训练参数量 ``32 C² + 39 C + 1``：C = 30 / 56 / 96 分别是 29,971 / 102,537 / 298,657。

训练预算（三档统一）：``HuberLoss(delta=0.05)``、``AdamW(lr=1e-3, weight_decay=1e-2)``、梯度裁剪 ``max_norm=1.0``、
``CosineAnnealingLR(T_max=30, eta_min=1e-5)``、``batch_size=256``、最多 30 轮、验证段 Huber Loss 早停 ``patience=6``，
训练结束恢复验证最优权重。

因果性
------
因果卷积只在序列左侧补零（等价于规格书的「两侧各补 ``dilation × (k − 1)`` 后切掉右端」），第 ``l`` 个时间步的输出只依赖
第 ``l`` 步及之前的输入；读出头只取最后一步与全程掩码加权均值。``torch`` 只在本模块内惰性导入：没装 ``indep_ai`` extra
时 :func:`param_count` 照常可用，训练函数会给出明确的报错。

口径说明（工程侧确定）
----------------------
* 批内打乱顺序与各随机层由种子决定（``torch.manual_seed(seed)`` + ``numpy.random.default_rng(seed)``），并开启确定性算法；
* 训练 / 验证损失用 Winsorize 到 ``[-0.25, 0.25]`` 的标签（调用方传入 ``label_clip``），预测值本身不截断；
* 每轮的验证 RankIC 只是训练曲线的诊断，样本外 IC 一律由锁定裁判层 ``src.judge.metrics`` 在未截断标签上计算。
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .dataset import N_CHANNELS, FoldFit

DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
KERNEL = 3
TCN = "tcn"
RECEPTIVE_FIELD_HOURS = 1 + 2 * (KERNEL - 1) * sum(DILATIONS)  # 125h


def param_count(channels: int) -> int:
    """可训练参数量的闭式：``7C``（输入投影）+ ``5 × (6C² + 6C)``（残差块）+ ``2C² + 2C + 1``（读出头）。"""
    return 32 * channels * channels + 39 * channels + 1


@dataclass(frozen=True)
class TcnParams:
    channels: int = 56
    batch_size: int = 256
    eval_batch_size: int = 4096
    max_epochs: int = 30
    patience: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    t_max: int = 30
    eta_min: float = 1e-5
    dropout: float = 0.20
    huber_delta: float = 0.05
    device: str = "auto"  # auto | cpu | cuda

    def __post_init__(self) -> None:
        if self.channels < 1:
            raise ValueError("channels 必须 >= 1")
        if min(self.batch_size, self.eval_batch_size, self.max_epochs, self.patience, self.t_max) < 1:
            raise ValueError("batch_size / eval_batch_size / max_epochs / patience / t_max 必须 >= 1")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def pick_device(name: str = "auto") -> str:
    """``auto``：``torch.cuda.is_available()`` 为真用 CUDA，否则回退 CPU。"""
    if name != "auto":
        return name
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def device_info(device: str) -> dict[str, Any]:
    """记录所用设备：torch 版本、CUDA 版本、设备名与显存。"""
    import torch

    info: dict[str, Any] = {"device": device, "torch_version": torch.__version__, "cuda_version": torch.version.cuda}
    if device == "cuda":
        index = torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(index)
        info["device_total_memory_mb"] = torch.cuda.get_device_properties(index).total_memory // 2**20
    return info


def peak_rss_mb() -> float | None:
    """进程自启动以来的峰值常驻内存（MB）；取不到时为 None。"""
    try:
        if sys.platform == "win32":
            import ctypes
            import ctypes.wintypes

            size_t = ctypes.c_size_t

            class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", size_t), ("WorkingSetSize", size_t),
                    ("QuotaPeakPagedPoolUsage", size_t), ("QuotaPagedPoolUsage", size_t),
                    ("QuotaPeakNonPagedPoolUsage", size_t), ("QuotaNonPagedPoolUsage", size_t),
                    ("PagefileUsage", size_t), ("PeakPagefileUsage", size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            query = ctypes.windll.psapi.GetProcessMemoryInfo
            query.argtypes = (ctypes.wintypes.HANDLE, ctypes.POINTER(Counters), ctypes.wintypes.DWORD)
            if not query(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return counters.PeakWorkingSetSize / 2**20
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except Exception:  # noqa: BLE001 - 诊断信息取不到不应中断训练
        return None


_CLASSES: tuple[type, type, type] | None = None


def _classes() -> tuple[type, type, type]:
    """惰性构建 ``(CausalConv1d, CausalBlock, CausalTCN)`` 三个类（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # CUDA >= 10.2 上确定性算法要求的工作区配置
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class CausalConv1d(nn.Conv1d):
            """因果一维卷积：只在左侧补 ``dilation × (k − 1)`` 个零，输出长度与输入相同。"""

            def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
                super().__init__(in_channels, out_channels, kernel_size, dilation=dilation)
                self.left = dilation * (kernel_size - 1)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                if self.left == 0:
                    return super().forward(x)
                return super().forward(F.pad(x, (self.left, 0)))

        class CausalBlock(nn.Module):
            def __init__(self, channels: int, dilation: int, dropout: float) -> None:
                super().__init__()
                self.conv1 = CausalConv1d(channels, channels, KERNEL, dilation)
                self.norm1 = nn.LayerNorm(channels)
                self.conv2 = CausalConv1d(channels, channels, KERNEL, dilation)
                self.norm2 = nn.LayerNorm(channels)
                self.drop = nn.Dropout(dropout)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.drop(F.gelu(self._norm(self.norm1, self.conv1(x))))
                h = self.drop(F.gelu(self._norm(self.norm2, self.conv2(h))))
                return x + h

            @staticmethod
            def _norm(norm: "nn.LayerNorm", h: "torch.Tensor") -> "torch.Tensor":
                return norm(h.transpose(1, 2)).transpose(1, 2)  # LayerNorm 作用在通道维 [B, L, C]

        class CausalTCN(nn.Module):
            def __init__(self, channels: int, dropout: float = 0.20) -> None:
                super().__init__()
                self.channels = channels
                self.proj = nn.Conv1d(N_CHANNELS, channels, kernel_size=1)
                self.blocks = nn.ModuleList(CausalBlock(channels, d, dropout) for d in DILATIONS)
                self.fc1 = nn.Linear(2 * channels, channels)
                self.fc2 = nn.Linear(channels, 1)
                self.drop = nn.Dropout(dropout)

            def features(self, x: "torch.Tensor") -> "torch.Tensor":
                """残差栈输出的逐时间步特征 ``[B, C, L]``（第 l 步只依赖第 l 步及之前的输入）。"""
                h = self.proj(x)
                for block in self.blocks:
                    h = block(h)
                return h

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.features(x)
                mask = x[:, N_CHANNELS - 1, :]  # valid_mask 通道：[B, L]
                mean = (h * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1.0)
                z = self.drop(F.gelu(self.fc1(torch.cat([h[:, :, -1], mean], dim=1))))
                return self.fc2(z).squeeze(1)

        _CLASSES = (CausalConv1d, CausalBlock, CausalTCN)
    return _CLASSES

def build_tcn(channels: int, dropout: float = 0.20):
    """构造规格书 3.2 的 ``CausalTCN``（``torch`` 在这里才惰性导入）。"""
    return _classes()[2](channels, dropout)


def trainable_params(model) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def _predict(model, x, device: str, batch: int) -> np.ndarray:
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for a in range(0, len(x), batch):
            out.append(model(x[a : a + batch].to(device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.array([], dtype=np.float64)


def huber_loss(pred: np.ndarray, target: np.ndarray, delta: float, *, weight: np.ndarray | None = None) -> float:
    """``torch.nn.HuberLoss`` 的同一公式（NumPy 版，float64）：误差不超过 ``delta`` 时 ``0.5 e²``，否则 ``delta (|e| − 0.5 delta)``。

    ``weight`` 给出时（阶段十三-A2 的分层样本权重，只用于树模型的加权验证损失诊断）取逐样本损失的加权和 ÷ 权重和；不给时是不加权的均值。"""
    error = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    loss = np.where(error <= delta, 0.5 * error * error, delta * (error - 0.5 * delta))
    return float(loss.mean()) if weight is None else float(np.average(loss, weights=np.asarray(weight, dtype=np.float64)))


def section_rank_ic(scores: np.ndarray, targets: np.ndarray, sections: np.ndarray) -> float | None:
    """逐截面 RankIC 的均值（锁定裁判层 :func:`src.judge.metrics.rank_ic_table` / :func:`ic_summary`）。"""
    if scores.size == 0:
        return None
    table = pl.DataFrame({"timestamp": sections, "score": scores, "fwd_ret": targets})
    return mt.ic_summary(mt.rank_ic_table(table)["rank_ic"], 365.0)["mean_rank_ic"]


def train_tcn_fold(
    seq: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray, sections: np.ndarray,
    params: TcnParams, seed: int, *, label_clip: float,
) -> FoldFit:
    """在一折上训练 TCN 并预测测试段。

    Args:
        seq: 已按本折拟合段标准化好的序列通道 ``[n, 6, L]``（float32）。
        y: 未截断的标签 ``[n]``；拟合 / 验证损失用截断到 ``±label_clip`` 的值。
        fit / val / test: 三个分区的行下标。
        sections: 每行所属的 4H 截面（小时下标），只用来算逐轮验证 RankIC。
    """
    import torch

    causal_tcn = _classes()[2]
    device = pick_device(params.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False  # 全精度 fp32，三档模型与各次运行之间逐位可比
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(seed)
    rows = np.concatenate([fit, val, test])
    x = torch.from_numpy(np.ascontiguousarray(seq[rows], dtype=np.float32))
    target = torch.from_numpy(np.clip(np.asarray(y[rows], dtype=np.float64), -label_clip, label_clip).astype(np.float32))
    n_fit, n_val = fit.size, val.size
    x_fit, y_fit = x[:n_fit], target[:n_fit]
    x_val, y_val = x[n_fit : n_fit + n_val], target[n_fit : n_fit + n_val]
    x_test = x[n_fit + n_val :]
    raw_val = np.asarray(y[val], dtype=np.float64)
    model = causal_tcn(params.channels, params.dropout).to(device)
    n_params = trainable_params(model)
    if n_params != param_count(params.channels):
        raise RuntimeError(f"C={params.channels} 的实际参数量 {n_params} 与闭式 {param_count(params.channels)} 不一致")
    optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params.t_max, eta_min=params.eta_min)
    loss_fn = torch.nn.HuberLoss(delta=params.huber_delta)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    started = time.perf_counter()
    for epoch in range(1, params.max_epochs + 1):
        clock = time.perf_counter()
        model.train()
        order = rng.permutation(n_fit)
        total = 0.0
        for a in range(0, n_fit, params.batch_size):
            index = torch.from_numpy(order[a : a + params.batch_size])
            loss = loss_fn(model(x_fit[index].to(device)), y_fit[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            optimizer.step()
            total += float(loss.detach()) * index.numel()  # 按批大小加权 = 全拟合段的平均 Huber Loss
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        prediction = _predict(model, x_val, device, params.eval_batch_size)
        val_loss = huber_loss(prediction, y_val.numpy(), params.huber_delta)
        val_ic = section_rank_ic(prediction, raw_val, sections[val])
        history.append(
            {"epoch": epoch, "lr": lr, "train_loss": total / n_fit, "val_loss": val_loss, "val_rank_ic": val_ic,
             "seconds": time.perf_counter() - clock}
        )
        if val_loss < best_loss:  # NaN 永远不会更小
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= params.patience:
                break
    if best_state is None:  # 验证损失全程 NaN（空验证段）：保留末轮权重并如实记录
        best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    prediction = _predict(model, x_test, device, params.eval_batch_size)
    info: dict[str, Any] = {
        **device_info(device), "n_params": n_params, "best_epoch": best_epoch, "n_epochs": len(history),
        "best_val_loss": None if best_loss == float("inf") else best_loss, "history": history,
        "n_fit": int(n_fit), "n_val": int(n_val), "n_test": int(test.size),
        "train_seconds": time.perf_counter() - started, "peak_rss_mb": peak_rss_mb(),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() // 2**20) if device == "cuda" else None,
    }
    return FoldFit(pred_test=prediction, info=info, model=model)


def save_tcn(model, path) -> None:
    """把权重写到 ``outputs/`` 下的 ``*.pt``（不入库）。"""
    import torch

    torch.save(model.state_dict(), path)


__all__ = [
    "DILATIONS", "KERNEL", "RECEPTIVE_FIELD_HOURS", "TCN", "TcnParams", "build_tcn", "device_info", "huber_loss", "param_count",
    "peak_rss_mb", "pick_device", "save_tcn", "section_rank_ic", "torch_available", "train_tcn_fold", "trainable_params",
]