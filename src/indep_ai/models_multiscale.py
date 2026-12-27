"""【独立 AI 线 · 阶段二十八 Track 3】原生多尺度多头网络 ``model.kind: mlp_multiscale``（docs/PHASE28_TASK_SPEC.md 第 3.1 节、
docs/PHASE28_REGISTER.md 第 3.4 节与口径 K28-8 ~ K28-10；零改动锁定的 ``models_mlp.py``）。

骨架（Pre-LN 瓶颈残差主干，约 55k 参数——现役 ``96→64`` 多任务 MLP 的 5.5 ~ 5.8 倍）：

* ``Stem``：``Linear(D_in, 160) → LayerNorm(160) → GELU → Dropout(0.25)``；
* ``ResBlock``（Pre-LN 瓶颈残差）：``h + Dropout(Linear(96, 160)(Dropout(GELU(Linear(160, 96)(LN(h))))))``；
* ``Readout``：``LN(160) → Linear(160, 96) → GELU → Dropout(0.25) → LN(96)``；
* ``head_ret = Linear(96, 3)``：``[p̂_24, p̂_72, p̂_168]``（各自的折内标准化尺度）；``head_risk = Linear(96, 4)``：``[ret_4h_res, ret_12h_res, vol_24h, mdd_24h]``。

``forward`` 返回 ``[N, 11]``（口径 K28-8：交易预测放在第 0 列，:func:`src.indep_ai.cost_aware.fit_predict_cost_aware` 的交易项、预测还原与
辅助头读法原样复用）：

* 第 ``0`` 列 ``ŷ_trade``：``head_24h`` 时就是 ``p̂_24``；``scale_gate`` 时是 ``Σ_k g_k (p̂_k std_k + mu_k)`` 折回 24H 头的标准化尺度
  （三个头的 ``(mu, std)`` 作为不参与训练的缓冲区登记），于是既有管线还原第 0 列得到的正是收益单位的门控合成分数；
* 第 ``1 ~ 4`` 列：4 个风险辅助头（``models_mlp.AUX_NAMES`` 顺序）；第 ``5 ~ 7`` 列：``[p̂_24, p̂_72, p̂_168]``；
* 第 ``8 ~ 10`` 列：门控权重 ``[g_24, g_72, g_168]``（``head_24h`` 固定 ``[1, 0, 0]``、无参数；``scale_gate`` 是 ``softmax(Linear(96, 3))``，
  ``Linear`` 严格零初始化 → 初始权重 ``[1/3, 1/3, 1/3]``）。

闭式参数量（:func:`param_count`）：``D_in = 42, head_24h``：55,143；``D_in = 42, scale_gate``：55,434；``D_in = 28, scale_gate``：53,194。
``torch`` 只在构网与预测的函数里惰性导入。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models_mlp import AUX_NAMES, trainable_params  # noqa: F401  trainable_params 由 cost_aware 复用

MLP_MULTISCALE = "mlp_multiscale"
FUSION_HEAD_24H, FUSION_SCALE_GATE = "head_24h", "scale_gate"
FUSION_MODES: tuple[str, ...] = (FUSION_HEAD_24H, FUSION_SCALE_GATE)
MULTISCALE_HORIZONS: tuple[int, ...] = (24, 72, 168)
MULTISCALE_CLIPS: tuple[float, ...] = (0.25, 0.40, 0.50)
N_HORIZON_HEADS = 3
N_HEADS_OUT = 11  # [ŷ_trade, 风险辅助 × 4, p̂_24, p̂_72, p̂_168, g_24, g_72, g_168]
TRADE_COL, HORIZON_COL, GATE_COL = 0, 5, 8  # forward 输出里三组列的起点（风险辅助头占 1 ~ 4）
SCALE_BASE_HOURS = 24
LABEL_REACH_HOURS = max(MULTISCALE_HORIZONS)  # 一份样本的标签所依赖的最晚 K 线距决策时点的小时数（strict_v2 的两处分界按它严格截断）
RULE_TEXT = (
    "原生多尺度多头网络（阶段二十八 Track 3）：Pre-LN 瓶颈残差主干 160→96→160 + Readout 96，三个周期头 [24, 72, 168]（标签 = H 小时含资金费收益"
    "在同一决策时点内去均值 → 按 [0.25, 0.40, 0.50] 截断 → ÷√(H/24) → 折内标准化），4 个风险辅助头；交易预测 = 24H 头（head_24h）或三头按"
    "凸门控 softmax(Linear(96, 3)) 还原到收益单位后的加权和再折回 24H 标准化尺度（scale_gate）；监督项 = SmoothL1(24) + 0.50 × [SmoothL1(72) +"
    " SmoothL1(168)] + 0.25 × 风险辅助头（scale_gate 另加 0.50 × SmoothL1(交易预测, 24)）；早停 head_24h 看验证段 24H 头 Huber、scale_gate 看三头"
    " Huber 的算术平均；交易项、梯度裁剪与 M0 的时间块路径相同；边界按 168h 的标签跨度严格截断。"
)


def horizon_scale(hours: int) -> float:
    """``√(H / 24)``：把 H 小时标签归一到 24H 收益量纲的除数。"""
    return math.sqrt(hours / SCALE_BASE_HOURS)


@dataclass(frozen=True)
class MsParams:
    """``mlp_multiscale`` 的事前锁定超参（规格书 3.1；零搜索）。``boundary_version`` / ``short_slope_fixed`` / ``cost_aware`` 块不在这里
    （它们由 :mod:`src.indep_ai.train_schedule` 与 :func:`src.indep_ai.pipeline.load_params` 单独解析）。"""

    stem_width: int = 160
    bottleneck_width: int = 96
    readout_width: int = 96
    dropout: float = 0.25
    multi_horizons: tuple[int, ...] = MULTISCALE_HORIZONS
    horizon_clips: tuple[float, ...] = MULTISCALE_CLIPS
    horizon_aux_weight: float = 0.50
    risk_aux_weight: float = 0.25
    mix_sup_weight: float = 0.50
    fusion_mode: str = FUSION_HEAD_24H
    lr: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    device: str = "auto"

    def __post_init__(self) -> None:
        if min(self.stem_width, self.bottleneck_width, self.readout_width, self.max_epochs, self.patience) < 1:
            raise ValueError("stem_width / bottleneck_width / readout_width / max_epochs / patience 必须 >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.smooth_l1_beta <= 0:
            raise ValueError("lr / grad_clip / smooth_l1_beta 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")
        if tuple(self.multi_horizons) != MULTISCALE_HORIZONS:
            raise ValueError(f"multi_horizons 只能是登记的 {MULTISCALE_HORIZONS}，得到 {tuple(self.multi_horizons)!r}")
        if tuple(self.horizon_clips) != MULTISCALE_CLIPS:
            raise ValueError(f"horizon_clips 只能是登记的 {MULTISCALE_CLIPS}，得到 {tuple(self.horizon_clips)!r}")
        if self.fusion_mode not in FUSION_MODES:
            raise ValueError(f"fusion_mode 只能是 {FUSION_MODES}，得到 {self.fusion_mode!r}")
        if min(self.horizon_aux_weight, self.risk_aux_weight, self.mix_sup_weight) <= 0:
            raise ValueError("horizon_aux_weight / risk_aux_weight / mix_sup_weight 必须 > 0")


def param_count(in_features: int, params: MsParams) -> int:
    """可训练参数量的闭式：Stem + 瓶颈残差块 + Readout + 两个头（+ ``scale_gate`` 的门控层）。"""
    w, b, r = params.stem_width, params.bottleneck_width, params.readout_width
    stem = in_features * w + w + 2 * w  # Linear(D_in, 160) + LayerNorm(160)
    block = 2 * w + (w * b + b) + (b * w + w)  # LN(160) + Linear(160, 96) + Linear(96, 160)
    readout = 2 * w + (w * r + r) + 2 * r  # LN(160) + Linear(160, 96) + LN(96)
    heads = r * N_HORIZON_HEADS + N_HORIZON_HEADS + r * len(AUX_NAMES) + len(AUX_NAMES)  # head_ret + head_risk
    gate = r * N_HORIZON_HEADS + N_HORIZON_HEADS if params.fusion_mode == FUSION_SCALE_GATE else 0
    return int(stem + block + readout + heads + gate)


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构网类（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class MlpMultiscale(nn.Module):
            def __init__(self, in_features: int, params: MsParams) -> None:
                super().__init__()
                self.fusion_mode = params.fusion_mode
                w, b, r, drop = params.stem_width, params.bottleneck_width, params.readout_width, params.dropout
                self.stem_fc, self.stem_ln, self.stem_drop = nn.Linear(in_features, w), nn.LayerNorm(w), nn.Dropout(drop)
                self.block_ln, self.block_fc1, self.block_fc2, self.block_drop = nn.LayerNorm(w), nn.Linear(w, b), nn.Linear(b, w), nn.Dropout(drop)
                self.read_ln, self.read_fc, self.read_drop, self.read_out_ln = nn.LayerNorm(w), nn.Linear(w, r), nn.Dropout(drop), nn.LayerNorm(r)
                self.head_ret = nn.Linear(r, N_HORIZON_HEADS)
                self.head_risk = nn.Linear(r, len(AUX_NAMES))
                self.gate = nn.Linear(r, N_HORIZON_HEADS) if params.fusion_mode == FUSION_SCALE_GATE else None
                if self.gate is not None:  # 严格零初始化：初始门控权重 [1/3, 1/3, 1/3]
                    nn.init.zeros_(self.gate.weight)
                    nn.init.zeros_(self.gate.bias)
                # 三个周期头的折内 (mu, std)：把各头还原到收益单位再按 24H 头折回标准化尺度；不参与训练（scale_gate 之外为 0 / 1 的占位）
                self.register_buffer("head_mu", torch.zeros(N_HORIZON_HEADS))
                self.register_buffer("head_std", torch.ones(N_HORIZON_HEADS))

            def set_head_stats(self, mu: Any, std: Any) -> None:
                self.head_mu.copy_(torch.as_tensor(np.asarray(mu, dtype=np.float32)))
                self.head_std.copy_(torch.as_tensor(np.asarray(std, dtype=np.float32)))

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.stem_drop(F.gelu(self.stem_ln(self.stem_fc(x))))
                h = h + self.block_drop(self.block_fc2(self.block_drop(F.gelu(self.block_fc1(self.block_ln(h))))))
                z = self.read_out_ln(self.read_drop(F.gelu(self.read_fc(self.read_ln(h)))))
                horizon = self.head_ret(z)  # [N, 3]：[p̂_24, p̂_72, p̂_168]（各自的标准化尺度）
                risk = self.head_risk(z)  # [N, 4]
                if self.gate is None:
                    gate = F.one_hot(torch.zeros((x.shape[0],), dtype=torch.long, device=horizon.device), N_HORIZON_HEADS).to(horizon.dtype)
                    trade = horizon[:, 0]
                else:
                    gate = F.softmax(self.gate(z), dim=-1)  # 凸权重 Σ g = 1
                    raw = horizon * self.head_std + self.head_mu  # 各头还原到收益单位（÷ √(H/24) 之后同尺度）
                    trade = ((gate * raw).sum(dim=-1) - self.head_mu[0]) / self.head_std[0]  # 折回 24H 头的标准化尺度
                return torch.cat([trade[:, None], risk, horizon, gate], dim=1)  # [N, 11]

        _CLASSES = {"multiscale": MlpMultiscale}
    return _CLASSES


def build_multiscale(params: MsParams, *, in_features: int, head_stats: tuple[Any, Any] | None = None):
    """构造 ``mlp_multiscale``；``head_stats = (mu[3], std[3])`` 是三个周期头在拟合段上的 (均值, 标准差)，``scale_gate`` 必给。"""
    model = _classes()["multiscale"](in_features, params)
    if params.fusion_mode == FUSION_SCALE_GATE:
        if head_stats is None:
            raise ValueError("scale_gate 需要三个周期头的拟合段 (mu, std)（head_stats）")
        model.set_head_stats(*head_stats)
    return model


def last_shared_layer(model) -> Any:
    """共享主干的最后一层带参数的层（Readout 的 ``Linear(160, 96)``）：梯度诊断读它的参数。"""
    return model.read_fc


def gate_weights(output: Any) -> Any:
    """``forward`` 输出里的门控权重 ``[N, 3]``（第 8 ~ 10 列）。"""
    return output[:, GATE_COL:GATE_COL + N_HORIZON_HEADS]


def horizon_predictions(output: Any) -> Any:
    """``forward`` 输出里的三个周期头 ``[N, 3]``（第 5 ~ 7 列）。"""
    return output[:, HORIZON_COL:HORIZON_COL + N_HORIZON_HEADS]


__all__ = [
    "FUSION_HEAD_24H", "FUSION_MODES", "FUSION_SCALE_GATE", "GATE_COL", "HORIZON_COL", "LABEL_REACH_HOURS", "MLP_MULTISCALE", "MULTISCALE_CLIPS",
    "MULTISCALE_HORIZONS", "N_HEADS_OUT", "N_HORIZON_HEADS", "RULE_TEXT", "SCALE_BASE_HOURS", "TRADE_COL", "MsParams", "build_multiscale",
    "gate_weights", "horizon_predictions", "horizon_scale", "last_shared_layer", "param_count", "trainable_params",
]
