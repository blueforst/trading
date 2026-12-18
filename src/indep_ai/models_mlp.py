"""【独立 AI 线 · G2-S / G2-P】轻量单任务 / 多任务 MLP（docs/PHASE14_G2_SPEC.md 第 4 节）。

两组模型共用同一副紧凑共享主干（阶段十四登记的结构是 ``28 → 96 → 64``，G2-P 9,637 个参数；阶段十五-B 起输入宽度与两个隐藏层
宽度都取自配置，缺省值与阶段十四逐位相同）：

* ``Linear(d, hidden1) → LayerNorm(hidden1) → GELU → Dropout(0.20)``（``d`` 是表格特征的真实列数：28 维，或带扩展特征的 34 维等；
  绝不为适配别的宽度静默截列，参数量另与实际可训练张量元素总数核对）
* ``Linear(hidden1, hidden2) → LayerNorm(hidden2) → GELU → Dropout(0.20)``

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

阶段十五-B（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 1.2）
--------------------------------------------------------
* ``curves=True`` 时每轮结束另记**同口径训练曲线**：同一轮权重、``eval()`` 模式（Dropout 关闭）下拟合段与验证段的主任务
  SmoothL1（另存各辅助头损失、总损失与有效样本数），用的是训练与早停的同一份 float32 目标，验证段主任务损失与早停量逐位相同；
  曲线只读、不消耗随机数，开或关预测逐位相同；
* 单折的特征与目标张量整块常驻设备、小批量只在设备侧按索引切片（逐批送进网络的取值与逐批 CPU → GPU 搬运逐位相同，
  Dropout 随机数的消耗次序也不变，所以同种子的预测逐位不变）。

``torch`` 只在本模块的训练函数里惰性导入：没装 ``indep_ai`` extra 时导入本模块与 :func:`param_count` 照常可用。
"""
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset import FoldFit, TableScaler
from .models_tcn import device_info, huber_loss, peak_rss_mb, pick_device
from .train_schedule import SAMPLE_SHUFFLE, SAMPLE_TIME  # 阶段十八 P1：样本次序的两个取值（缺省 shuffle 走原代码路径）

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


def _segment_curve(
    out: np.ndarray, target_main: np.ndarray, target_aux: np.ndarray | None, valid_aux: np.ndarray | None, n_main_finite: int,
    params: MlpParams, kind: str,
) -> dict[str, Any]:
    """同一轮权重、``eval()`` 模式（Dropout 关闭）下一段样本的损失（阶段十五-B 规格书 1.2 的同口径训练曲线）。

    ``out`` 是 :func:`_predict` 在这一轮权重上的输出。主任务与各辅助头都是折内标准化尺度上的 SmoothL1（``beta = smooth_l1_beta``），
    用的是训练送进网络、早停也盯着的**同一份 float32 目标**：验证段的主任务损失与早停量逐位相同，拟合段的主任务损失是同一个函数在
    拟合段上的取值；辅助头只看标签有效的样本；总损失与训练同一合成式（主任务 + ``aux_weight`` × 各辅助头，某头在本段没有任何有效
    标签时不计入）。``n_main`` / ``n_main_finite`` / ``n_aux`` 是有效样本数。
    """
    main = out.reshape(-1) if kind == MLP_SINGLE else out[:, 0]
    curve: dict[str, Any] = {"main_loss": float(huber_loss(main, target_main, params.smooth_l1_beta)), "n_main": int(target_main.size)}
    curve["n_main_finite"] = int(n_main_finite)
    total = curve["main_loss"]
    if kind == MLP_MULTITASK and target_aux is not None and valid_aux is not None:
        losses: dict[str, float | None] = {}
        counts: dict[str, int] = {}
        for h, name in enumerate(AUX_NAMES):
            valid = valid_aux[:, h]
            counts[name] = int(valid.sum())
            losses[name] = None
            if valid.any():
                losses[name] = float(huber_loss(out[valid, h + 1], target_aux[valid, h], params.smooth_l1_beta))
                total += params.aux_weight * losses[name]
        curve["aux_losses"], curve["n_aux"] = losses, counts
    curve["total_loss"] = total
    return curve


def _aux_picks(order: np.ndarray, mask: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """整轮每个批、每个辅助头上「有效标签」的批内下标（numpy，之后整块送设备一次）。

    ``counts[b, h]`` 是第 ``b`` 批第 ``h`` 个辅助头的有效标签个数，``padded[b, h, :counts[b, h]]`` 是它们在批内的升序下标
    （其余位置补 0，不参与计算）。旧实现每步在设备上做 ``mask.any()`` 与布尔取数，各是一次强制同步；这里在 CPU 上按同一份
    打乱次序一次算完，每步只在设备侧切片，取到的样本与旧实现逐个相同。
    """
    n_batches = (order.size + batch - 1) // batch
    counts = np.zeros((n_batches, mask.shape[1]), dtype=np.int64)
    padded = np.zeros((n_batches, mask.shape[1], min(batch, order.size) if order.size else 0), dtype=np.int64)
    for b in range(n_batches):
        rows_b = order[b * batch:(b + 1) * batch]
        for h in range(mask.shape[1]):
            picked = np.flatnonzero(mask[rows_b, h])
            counts[b, h] = picked.size
            padded[b, h, :picked.size] = picked
    return padded, counts


def fit_predict_mlp(
    tab: np.ndarray, main_target: np.ndarray, aux_targets: dict[str, np.ndarray] | None, fit: np.ndarray, val: np.ndarray,
    test: np.ndarray, params: MlpParams, kind: str, seed: int, *, label_clip: float, table_clip: float,
    feature_names: Sequence[str] | None = None, curves: bool = False, sample_order: str | None = None,
) -> FoldFit:
    """在一折上训练 G2-S / G2-P 并预测测试段。

    Args:
        tab: 28 维同源表格特征 ``[n, 28]``（含 NaN）。
        main_target: 未截断的主任务标签 ``[n]``（与 P13_BASE 的 ``cs_residual`` 逐位一致）；训练前截断到 ``±label_clip``。
        aux_targets: 多任务时的 4 个辅助标签 ``{名称: [n]}``（``AUX_NAMES`` 的每个名称都要有）；单任务时为 None。
        fit / val / test: 三个分区的行下标。
        params / kind / seed / label_clip / table_clip: 锁定超参、模型类型、随机种子与截断常数。
        sample_order: 阶段十八 P1 的每轮样本次序；None / ``shuffle`` = 缺省的打乱次序（与阶段十四及以前逐位相同），``time`` = 按时间升序。
    """
    import torch
    import torch.nn.functional as F

    if kind not in MLP_KINDS:
        raise ValueError(f"MLP 模型类型只能是 {MLP_KINDS}，得到 {kind!r}")
    if kind == MLP_MULTITASK and (aux_targets is None or set(aux_targets) != set(AUX_NAMES)):
        raise ValueError(f"多任务 MLP 需要全部 {len(AUX_NAMES)} 个辅助标签 {AUX_NAMES}")
    if sample_order not in (None, SAMPLE_SHUFFLE, SAMPLE_TIME):  # 阶段十八 P1：None / shuffle 走原来的打乱次序（逐位不变）
        raise ValueError(f"sample_order 只能是 None / {SAMPLE_SHUFFLE} / {SAMPLE_TIME}，得到 {sample_order!r}")
    time_ordered = sample_order == SAMPLE_TIME

    started = time.perf_counter()
    tab = np.asarray(tab)
    if tab.ndim != 2 or tab.shape[1] < 1 or tab.shape[0] != np.asarray(main_target).shape[0]:
        raise ValueError(f"表格特征必须是 [n, d]（d >= 1）且与主任务标签同行，得到 {tab.shape} 与 {np.asarray(main_target).shape}")
    in_features = int(tab.shape[1])  # 阶段十五-B：输入宽度取自真实特征列数（28 维缺省行为不变，绝不静默截列）
    names = list(feature_names) if feature_names is not None else None
    if names is not None and len(names) != in_features:
        raise ValueError(f"feature_names 有 {len(names)} 个名字，与表格特征的 {in_features} 列对不上")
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

    # 折内仅用拟合段估计中位数填补与标准化统计量；拟合段整列缺失的列估计不出统计量，对全部行固定填 0.0（规格书 2）
    scaler = TableScaler.fit(tab, fit, table_clip, zero_unestimatable=True)
    all_nan = [int(column) for column in np.flatnonzero(scaler.all_nan)]
    rows = np.concatenate([fit, val, test])
    x_all = scaler.transform(tab[rows]).astype(np.float32)  # 只变换本次用到的行；统计量只来自拟合段

    main_raw, mu_main, std_main = _scale_target(main_target, fit, (MAIN_CLIP_FLOOR, MAIN_CLIP_CEIL))
    main_norm = (main_raw[rows] - mu_main) / (std_main + 1e-8)
    n_fit, n_val = int(fit.size), int(val.size)
    y_main = torch.from_numpy(np.where(np.isfinite(main_norm), main_norm, 0.0).astype(np.float32))

    y_aux: torch.Tensor | None = None
    matrix: np.ndarray | None = None  # 多任务时是折内标准化的辅助标签（保留 NaN，供同口径曲线按有效标签取样本）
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

    x = torch.from_numpy(np.ascontiguousarray(x_all))
    # 阶段十五-B：单折的特征与目标张量整块常驻设备，小批量只在设备侧按索引切片。逐批送进网络的取值与旧实现
    # （CPU 侧切片后逐批搬运）逐位相同，Dropout 随机数的消耗次序也不变，所以同种子的预测逐位不变。
    x_fit, x_val, x_test = x[:n_fit].to(device), x[n_fit:n_fit + n_val].to(device), x[n_fit + n_val:].to(device)
    y_fit_main, y_val_main = y_main[:n_fit].to(device), y_main[n_fit:n_fit + n_val]
    y_fit_aux = y_aux[:n_fit].to(device) if y_aux is not None else None
    # 辅助标签的有效掩码留在 CPU：每批各辅助头的有效下标在 CPU 上算好再送设备，不做设备上的 .any() / 布尔取数
    # （那两步在 Windows 显示驱动下每步都要强制同步约 2 ms，是旧实现每步约 14 ms 的主因）；取到的样本与旧实现逐个相同
    mask_fit_np = np.isfinite(matrix) if matrix is not None else None
    resident_bytes = x_fit.nbytes + y_fit_main.nbytes + (y_fit_aux.nbytes if y_fit_aux is not None else 0)
    if curves:  # 同口径曲线用的目标：训练送进网络、早停也盯着的同一份 float32 目标（辅助头另带有效标签掩码）
        y_fit_np, y_val_np = y_main[:n_fit].numpy(), y_main[n_fit:n_fit + n_val].numpy()
        aux_fit = (None, None) if matrix is None else (y_aux[:n_fit].numpy(), mask_fit_np[:n_fit])
        aux_val = (None, None) if matrix is None else (y_aux[n_fit:n_fit + n_val].numpy(), np.isfinite(matrix[n_fit:n_fit + n_val]))

    model = build_mlp(kind, params, in_features=in_features).to(device)
    n_params = trainable_params(model)
    if n_params != param_count(kind, tab.shape[1], params):
        raise RuntimeError(f"{kind} 的实际参数量 {n_params} 与闭式 {param_count(kind, tab.shape[1], params)} 不一致")
    optimizer = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0

    n_aux = len(AUX_NAMES) if kind == MLP_MULTITASK else 0

    def loss_of(out: "torch.Tensor", target_main: "torch.Tensor", index, picks, b: int) -> "torch.Tensor":
        """训练损失（取值与阶段十四逐位相同）：主任务是 SmoothL1；辅助头只在该批有有效标签时计入，取有效标签样本的平均。"""
        main = F.smooth_l1_loss(out[:, 0], target_main, beta=params.smooth_l1_beta) if kind == MLP_MULTITASK else F.smooth_l1_loss(
            out, target_main, beta=params.smooth_l1_beta
        )
        total = main
        if n_aux:
            padded, counts = picks
            used = False
            for h in range(n_aux):
                count = int(counts[b, h])
                if count:
                    rows_h = padded[b, h, :count]
                    if not used:  # 该批至少有一个辅助头有有效标签时才取辅助标签
                        yb_aux, used = y_fit_aux[index], True
                    head = F.smooth_l1_loss(out[rows_h, h + 1], yb_aux[rows_h, h], beta=params.smooth_l1_beta)
                    total = total + params.aux_weight * head
        return total

    for epoch in range(1, params.max_epochs + 1):
        clock = time.perf_counter()
        model.train()
        order = np.arange(n_fit, dtype=np.int64) if time_ordered else rng.permutation(n_fit)  # 按时间升序（拟合段行下标本已按时间、合约升序）
        order_gpu = torch.from_numpy(order).to(device)  # 整轮的打乱次序一次送上设备，每步只在设备侧切片
        picks = None
        if mask_fit_np is not None:
            padded, counts = _aux_picks(order, mask_fit_np, params.batch_size)
            picks = (torch.from_numpy(padded).to(device), counts)
        epoch_loss = torch.zeros((), dtype=torch.float64, device=device)
        for b, a in enumerate(range(0, n_fit, params.batch_size)):
            index = order_gpu[a:a + params.batch_size]
            out = model(x_fit[index])
            loss = loss_of(out, y_fit_main[index], index, picks, b)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
            optimizer.step()
            epoch_loss += loss.detach().double() * index.numel()  # 设备侧 float64 累加（与旧实现的逐批 float 累加逐位相同），每轮只读回一次
        total_loss = float(epoch_loss)
        val_out = _predict(model, x_val, device)
        if kind == MLP_SINGLE:
            val_main = val_out.reshape(-1)
        else:
            val_main = val_out[:, 0]
        val_loss = huber_loss(val_main, y_val_main.numpy(), params.smooth_l1_beta)
        entry: dict[str, Any] = {"epoch": epoch, "train_loss": total_loss / max(n_fit, 1), "val_loss": val_loss}
        if curves:  # 同一轮权重、Dropout 关闭的 eval() 模式：拟合段与验证段各算一遍同口径损失（不消耗随机数，不影响训练）
            entry["fit"] = _segment_curve(
                _predict(model, x_fit, device), y_fit_np, aux_fit[0], aux_fit[1], int(np.isfinite(main_norm[:n_fit]).sum()), params, kind
            )
            entry["val"] = _segment_curve(
                val_out, y_val_np, aux_val[0], aux_val[1], int(np.isfinite(main_norm[n_fit:n_fit + n_val]).sum()), params, kind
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
        # 阶段十五-B：拟合段整列缺失（估计不出填补 / 标准化统计量，对全部行固定填 0.0）的列，供调用方单列告警
        "all_nan_columns": all_nan,
        "all_nan_feature_names": None if names is None else [names[column] for column in all_nan],
        "feature_names": names,
        "resident_mb": resident_bytes / 2**20,  # 常驻设备的拟合段特征 / 目标张量合计（MB）
    }
    if curves:  # 最佳轮（验证主任务损失最低）上的同口径曲线：拟合段与验证段的主任务 / 辅助头 / 总损失与有效样本数
        info["curve_best"] = None if not history or not 1 <= best_epoch <= len(history) else {"epoch": best_epoch, **history[best_epoch - 1]}
    return FoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None)


__all__ = [
    "ACTIVATION", "AUX_CLIPS", "AUX_NAMES", "HIDDEN1", "HIDDEN2", "MAIN_CLIP_CEIL", "MAIN_CLIP_FLOOR", "MLP_KINDS", "MLP_MULTITASK", "MLP_SINGLE",
    "N_INPUT", "MlpParams", "build_mlp", "fit_predict_mlp", "n_heads", "param_count", "trainable_params",
]
