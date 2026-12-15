"""【独立 AI 线 · G2-S / G2-P】轻量单任务 / 多任务 MLP（docs/PHASE14_G2_SPEC.md 第 4 节）。

两组模型共用同一副紧凑共享主干（``28 → 96 → 64``，约 9.5k 参数）：

* ``Linear(28, 96) → LayerNorm(96) → GELU → Dropout(0.20)``
* ``Linear(96, 64) → LayerNorm(64) → GELU → Dropout(0.20)``

输出头：

* **G2-S**（``model.kind: mlp_single``）：1 个线性头 ``Linear(64, 1)``，预测标准化后的 24H 含资金费横截面残差收益；
* **G2-P**（``model.kind: mlp_multitask``）：5 个独立线性头，主任务（权重 1.0）与 4 个辅助任务（各 0.25）：
  ``ret_4h_res``（4H 横截面残差收益）、``ret_12h_res``（12H 横截面残差收益）、``vol_24h``（未来 24H 已实现波动率）、
  ``mdd_24h``（未来 24H 最大下行幅度）。

严格因果与归一化
----------------
* 折内**仅用拟合段**：表格特征用 :class:`src.indep_ai.dataset.TableScaler`（中位数填补 + 标准化 + ``[-5, 5]`` 截断）；
  每个目标先按登记的截断范围截断，再在拟合段上估计均值 / 标准差并做 ``(y - mu_fit) / (std_fit + 1e-8)``；
* 辅助标签缺失（NaN）只屏蔽该样本对应辅助头的损失，不影响主任务样本保留；
* 推理时主任务输出还原回收益单位 ``pred = y_hat_main * std_fit + mu_fit``，交给 D0 / D1；
* 训练超参事前锁定、零搜索：``AdamW(lr=1e-3, weight_decay=1e-3)``、梯度裁剪 ``max_norm=1.0``、
  ``SmoothL1Loss(beta=1.0)``（折内标准化尺度下等价 Huber）、批量 256、最多 30 轮、按验证段**主任务** Huber 损失早停
  （耐心 6 轮），恢复验证主任务最优权重。

``torch`` 只在本模块的训练函数里惰性导入：没装 ``indep_ai`` extra 时导入本模块与 :func:`param_count` 照常可用。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset import FoldFit, TableScaler
from .models_tcn import device_info, huber_loss, peak_rss_mb, pick_device

MLP_SINGLE, MLP_MULTITASK = "mlp_single", "mlp_multitask"
MLP_KINDS: tuple[str, ...] = (MLP_SINGLE, MLP_MULTITASK)
N_INPUT = 28  # 与 P13_BASE 完全相同的 28 维同源表格特征
HIDDEN1, HIDDEN2 = 96, 64
ACTIVATION = "GELU"
AUX_NAMES: tuple[str, ...] = ("ret_4h_res", "ret_12h_res", "vol_24h", "mdd_24h")
AUX_CLIPS: dict[str, tuple[float, float]] = {
    "ret_4h_res": (-0.15, 0.15), "ret_12h_res": (-0.20, 0.20), "vol_24h": (0.0, 0.50), "mdd_24h": (-0.50, 0.0),
}
MAIN_CLIP_FLOOR = -0.25  # 主任务截断 ±0.25（与 P13_BASE 的 cs_residual 逐位一致）
MAIN_CLIP_CEIL = 0.25


@dataclass(frozen=True)
class MlpParams:
    """G2-S / G2-P 的事前锁定训练超参（规格书 4.1；零搜索）。"""

    hidden1: int = HIDDEN1
    hidden2: int = HIDDEN2
    dropout: float = 0.20
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    aux_weight: float = 0.25
    device: str = "auto"  # auto | cpu | cuda

    def __post_init__(self) -> None:
        if self.hidden1 < 1 or self.hidden2 < 1 or self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("hidden1 / hidden2 / batch_size / max_epochs / patience 必须 >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.smooth_l1_beta <= 0 or self.aux_weight <= 0:
            raise ValueError("lr / grad_clip / smooth_l1_beta / aux_weight 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")


def n_heads(kind: str) -> int:
    if kind not in MLP_KINDS:
        raise ValueError(f"MLP 模型类型只能是 {MLP_KINDS}，得到 {kind!r}")
    return 1 if kind == MLP_SINGLE else 1 + len(AUX_NAMES)


def param_count(kind: str = MLP_SINGLE, in_features: int = N_INPUT, params: MlpParams | None = None) -> int:
    """可训练参数量的闭式：主干 + 输出头（单任务 1 个 / 多任务 5 个 ``Linear(64, 1)``）。"""
    p = params or MlpParams()
    trunk = (
        in_features * p.hidden1 + p.hidden1 + 2 * p.hidden1  # Linear(28, 96) + LayerNorm(96)
        + p.hidden1 * p.hidden2 + p.hidden2 + 2 * p.hidden2  # Linear(96, 64) + LayerNorm(64)
    )
    return int(trunk + n_heads(kind) * (p.hidden2 + 1))


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构建 ``{"single": MlpSingle, "multitask": MlpMultitask}``（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _Trunk(nn.Module):
            def __init__(self, in_features: int, hidden1: int, hidden2: int, dropout: float) -> None:
                super().__init__()
                self.fc1 = nn.Linear(in_features, hidden1)
                self.norm1 = nn.LayerNorm(hidden1)
                self.fc2 = nn.Linear(hidden1, hidden2)
                self.norm2 = nn.LayerNorm(hidden2)
                self.drop = nn.Dropout(dropout)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.drop(F.gelu(self.norm1(self.fc1(x))))
                return self.drop(F.gelu(self.norm2(self.fc2(h))))

        class MlpSingle(nn.Module):
            def __init__(self, in_features: int, hidden1: int, hidden2: int, dropout: float) -> None:
                super().__init__()
                self.trunk = _Trunk(in_features, hidden1, hidden2, dropout)
                self.head = nn.Linear(hidden2, 1)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                return self.head(self.trunk(x)).squeeze(1)

        class MlpMultitask(nn.Module):
            def __init__(self, in_features: int, hidden1: int, hidden2: int, dropout: float) -> None:
                super().__init__()
                self.trunk = _Trunk(in_features, hidden1, hidden2, dropout)
                self.heads = nn.ModuleList([nn.Linear(hidden2, 1) for _ in range(1 + len(AUX_NAMES))])

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.trunk(x)
                return torch.cat([head(h) for head in self.heads], dim=1)  # [B, 5]：第 0 列是主任务

        _CLASSES = {"single": MlpSingle, "multitask": MlpMultitask}
    return _CLASSES


def build_mlp(kind: str, params: MlpParams, in_features: int = N_INPUT):
    """构造 G2-S / G2-P 的共享主干网络（``torch`` 在这里才惰性导入）。"""
    if kind not in MLP_KINDS:
        raise ValueError(f"MLP 模型类型只能是 {MLP_KINDS}，得到 {kind!r}")
    cls = _classes()["single" if kind == MLP_SINGLE else "multitask"]
    return cls(in_features, params.hidden1, params.hidden2, params.dropout)


def trainable_params(model) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def _predict(model, x, device: str, batch: int = 4096) -> np.ndarray:
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for a in range(0, len(x), batch):
            part = model(x[a:a + batch].to(device))
            out.append(part.float().cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.array([], dtype=np.float64)


def _scale_target(raw: np.ndarray, fit: np.ndarray, clip: tuple[float, float]) -> tuple[np.ndarray, float, float]:
    """按登记的截断范围截断后在拟合段（只认有限值）上估计均值 / 标准差。返回 ``(截断后的原始目标, mu, std)``。"""
    clipped = np.clip(np.asarray(raw, dtype=np.float64), clip[0], clip[1])
    values = clipped[fit]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return clipped, 0.0, 1.0
    mu = float(finite.mean())
    std = float(finite.std())
    return clipped, mu, float(std if std > 0.0 else 1.0)


def fit_predict_mlp(
    tab: np.ndarray, main_target: np.ndarray, aux_targets: dict[str, np.ndarray] | None, fit: np.ndarray, val: np.ndarray,
    test: np.ndarray, params: MlpParams, kind: str, seed: int, *, label_clip: float, table_clip: float,
) -> FoldFit:
    """在一折上训练 G2-S / G2-P 并预测测试段。

    Args:
        tab: 28 维同源表格特征 ``[n, 28]``（含 NaN）。
        main_target: 未截断的主任务标签 ``[n]``（与 P13_BASE 的 ``cs_residual`` 逐位一致）；训练前截断到 ``±label_clip``。
        aux_targets: 多任务时的 4 个辅助标签 ``{名称: [n]}``（``AUX_NAMES`` 的每个名称都要有）；单任务时为 None。
        fit / val / test: 三个分区的行下标。
        params / kind / seed / label_clip / table_clip: 锁定超参、模型类型、随机种子与截断常数。
    """
    import torch
    import torch.nn.functional as F

    if kind not in MLP_KINDS:
        raise ValueError(f"MLP 模型类型只能是 {MLP_KINDS}，得到 {kind!r}")
    if kind == MLP_MULTITASK and (aux_targets is None or set(aux_targets) != set(AUX_NAMES)):
        raise ValueError(f"多任务 MLP 需要全部 {len(AUX_NAMES)} 个辅助标签 {AUX_NAMES}")

    started = time.perf_counter()
    device = pick_device(params.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(seed)

    scaler = TableScaler.fit(tab, fit, table_clip)
    rows = np.concatenate([fit, val, test])
    x_all = scaler.transform(tab[rows]).astype(np.float32)  # 只变换本次用到的行；统计量只来自拟合段

    main_raw, mu_main, std_main = _scale_target(main_target, fit, (MAIN_CLIP_FLOOR, MAIN_CLIP_CEIL))
    main_norm = (main_raw[rows] - mu_main) / (std_main + 1e-8)
    n_fit, n_val = int(fit.size), int(val.size)
    y_main = torch.from_numpy(np.where(np.isfinite(main_norm), main_norm, 0.0).astype(np.float32))

    y_aux: torch.Tensor | None = None
    aux_stats: dict[str, dict[str, float]] = {}
    if kind == MLP_MULTITASK:
        assert aux_targets is not None
        matrix = np.full((rows.size, len(AUX_NAMES)), np.nan, dtype=np.float64)
        for h, name in enumerate(AUX_NAMES):
            clipped, mu, std = _scale_target(aux_targets[name], fit, AUX_CLIPS[name])
            norm = (clipped[rows] - mu) / (std + 1e-8)
            matrix[:, h] = norm
            aux_stats[name] = {"mu": mu, "std": std}
        y_aux = torch.from_numpy(np.nan_to_num(matrix, nan=0.0).astype(np.float32))
        aux_mask = torch.from_numpy(np.isfinite(matrix))
    else:
        aux_mask = None

    x = torch.from_numpy(np.ascontiguousarray(x_all))
    x_fit, y_fit_main = x[:n_fit], y_main[:n_fit]
    x_val = x[n_fit:n_fit + n_val]
    y_val_main = y_main[n_fit:n_fit + n_val]
    y_fit_aux = y_aux[:n_fit] if y_aux is not None else None
    mask_fit_aux = aux_mask[:n_fit] if aux_mask is not None else None
    x_test = x[n_fit + n_val:]

    model = build_mlp(kind, params).to(device)
    n_params = trainable_params(model)
    if n_params != param_count(kind, tab.shape[1], params):
        raise RuntimeError(f"{kind} 的实际参数量 {n_params} 与闭式 {param_count(kind, tab.shape[1], params)} 不一致")
    optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0

    def loss_of(out: "torch.Tensor", target_main: "torch.Tensor", target_aux, mask_aux) -> "torch.Tensor":
        if kind == MLP_SINGLE:
            return F.smooth_l1_loss(out, target_main, beta=params.smooth_l1_beta)
        main = F.smooth_l1_loss(out[:, 0], target_main, beta=params.smooth_l1_beta)
        total = main
        for h in range(len(AUX_NAMES)):
            if mask_aux is None:
                continue
            on = mask_aux[:, h]
            if bool(on.any()):
                head = F.smooth_l1_loss(out[on, h + 1], target_aux[on, h], beta=params.smooth_l1_beta)
                total = total + params.aux_weight * head
        return total

    for epoch in range(1, params.max_epochs + 1):
        clock = time.perf_counter()
        model.train()
        order = rng.permutation(n_fit)
        total_loss = 0.0
        for a in range(0, n_fit, params.batch_size):
            index = torch.from_numpy(order[a:a + params.batch_size])
            out = model(x_fit[index].to(device))
            yb = y_fit_main[index].to(device)
            yb_aux = y_fit_aux[index].to(device) if y_fit_aux is not None else None
            mb_aux = mask_fit_aux[index].to(device) if mask_fit_aux is not None else None
            loss = loss_of(out, yb, yb_aux, mb_aux)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            optimizer.step()
            total_loss += float(loss.detach()) * index.numel()
        val_out = _predict(model, x_val, device)
        if kind == MLP_SINGLE:
            val_main = val_out.reshape(-1)
        else:
            val_main = val_out[:, 0]
        val_loss = huber_loss(val_main, y_val_main.numpy(), params.smooth_l1_beta)
        history.append({
            "epoch": epoch, "train_loss": total_loss / max(n_fit, 1), "val_loss": val_loss,
            "seconds": time.perf_counter() - clock,
        })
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
    out_test = _predict(model, x_test, device)
    if kind == MLP_SINGLE:
        pred_test = out_test.reshape(-1) * std_main + mu_main
    else:
        pred_test = out_test[:, 0] * std_main + mu_main
    info: dict[str, Any] = {
        **device_info(device), "model": kind, "n_params": n_params, "n_features": int(tab.shape[1]),
        "best_epoch": best_epoch, "n_epochs": len(history), "val_loss": None if best_loss == float("inf") else best_loss,
        "history": history, "n_fit": n_fit, "n_val": n_val, "n_test": int(test.size), "seed": seed,
        "seconds": time.perf_counter() - started, "peak_rss_mb": peak_rss_mb(),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() // 2**20) if device == "cuda" else None,
        "target_stats": {"main": {"mu": mu_main, "std": std_main}, **aux_stats},
    }
    return FoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None)


__all__ = [
    "ACTIVATION", "AUX_CLIPS", "AUX_NAMES", "HIDDEN1", "HIDDEN2", "MAIN_CLIP_CEIL", "MAIN_CLIP_FLOOR", "MLP_KINDS", "MLP_MULTITASK", "MLP_SINGLE",
    "N_INPUT", "MlpParams", "build_mlp", "fit_predict_mlp", "n_heads", "param_count", "trainable_params",
]
