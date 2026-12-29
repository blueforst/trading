"""【独立 AI 线 · 阶段三十二 Track 3】第三模型家族：成本感知滚动 4H 因果序列 TCN ``tcn_ca``（docs/PHASE32_REGISTER.md 口径 K32-6）。

输入（零改 ``dataset.py``、零 28 维手工表格列）：直接读 ``world.table.seq`` ``[N, 6, 168]``（通道 ``0 = r_1h, 1 = hl_range,
2 = log_qvol_rel, 3 = taker_imb, 4 = funding_rate, 5 = valid_mask``；``[t − 168h, t − 1h]`` 严格因果），:func:`aggregate_4h_bars` 把它切成
42 个连续 4 小时块 ``[N, 6, 42]``（第 41 块恒为 ``[t − 4h, t − 1h]``——全部 6 个 UTC 时点 ``00 / 04 / 08 / 12 / 16 / 20`` 都是 0 小时陈旧性）：
``cnt = valid_mask.sum(−1)``、``valid_4h = cnt ≥ 2``、``denom = max(cnt, 1)``；通道 0 ``clip(Σ r·m, ±0.50)``；通道 1 ~ 3 有效小时均值；
通道 4 ``clip(Σ f·m, ±0.02)``；通道 5 ``valid_4h``；``valid_4h == 0`` 的槽位通道 0 ~ 4 置 0。折内标准化严格复用
``dataset.seq_statistics(seq_4h, fit)`` + ``dataset.standardize_seq``（只看拟合段、截断 ±5.0、无效槽保持 0.0）。

网络（``model.kind: tcn_ca``；构网后强断言可训练参数量恰 **16,365**）：

* 输入投影 ``Conv1d(6, 24, kernel_size=1)``（168）；
* 4 个因果扩张残差块（``C = 24, k = 3, dilations = (1, 2, 4, 8)``，左侧补零 ``(k − 1)·d``、通道维 ``LayerNorm(24)``、GELU、Dropout 0.20；
  块的实现与 :mod:`src.indep_ai.models_tcn` 的 ``CausalConv1d`` / ``CausalBlock`` 同一个类，``torch.use_deterministic_algorithms(True)`` 下确定），
  每块 ``2 × (24·24·3 + 24) + 2 × 2·24 = 3,600``，合计 14,400；感受野 ``1 + Σ 2·d = 61`` 根 4H 柱 = 244h；
* 读出 ``concat(h[:, :, −1], masked_mean(h, valid_4h))``（48）``→ Linear(48, 32) → LayerNorm(32)``（1,632）``→ GELU → Dropout(0.20) →
  5 个 ``Linear(32, 1)``（165）：第 0 列 24H 主任务，第 1 ~ 4 列与 ``M0`` 完全相同的辅助头。

``forward`` 返回 ``[B, 5]``。``torch`` 只在构网函数里惰性导入。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TCN_CA = "tcn_ca"
SEQ_BARS = 42  # 168h / 4h
BAR_HOURS = 4
IN_CHANNELS = 6
CHANNELS = 24
KERNEL = 3
DILATIONS: tuple[int, ...] = (1, 2, 4, 8)
READOUT_HIDDEN = 32
N_HEADS = 5
DROPOUT = 0.20
CLIP_R_4H = 0.50
CLIP_FUNDING_4H = 0.02
MIN_VALID_PER_BAR = 2
RECEPTIVE_FIELD_BARS = 1 + sum(4 * d for d in DILATIONS)  # 每块两段 k = 3 的因果卷积各扩 2·d：1 + 4 × (1 + 2 + 4 + 8) = 61 根 4H 柱 = 244h
RULE_TEXT = (
    "滚动 4H 因果序列 TCN：table.seq [N, 6, 168] 聚合为 [N, 6, 42]（每块有效小时 ≥ 2），折内 fit 段标准化截断 ±5；"
    "Conv1d(6, 24, 1) + 4 个因果扩张残差块（k = 3，dilations 1 / 2 / 4 / 8，RF = 61 柱 = 244h）+ concat(末柱, 掩码均值) → Linear(48, 32) → 5 头"
)


@dataclass(frozen=True)
class TcnCaParams:
    """阶段三十二 Track 3 的事前锁定常数（``model.params``；零搜索）。训练超参与 ``M0`` 同值，网络常数照录规格书 5.2 节。"""

    channels: int = CHANNELS
    kernel_size: int = KERNEL
    readout_hidden: int = READOUT_HIDDEN
    dropout: float = DROPOUT
    lr: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    aux_weight: float = 0.25
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.channels < 1 or self.kernel_size < 1 or self.readout_hidden < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("channels / kernel_size / readout_hidden / max_epochs / patience 必须 >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0.0 or self.weight_decay < 0.0 or self.grad_clip <= 0.0 or self.smooth_l1_beta <= 0.0 or self.aux_weight <= 0.0:
            raise ValueError("lr / grad_clip / smooth_l1_beta / aux_weight 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")

    @property
    def dilations(self) -> tuple[int, ...]:
        return DILATIONS


def param_count(params: TcnCaParams | None = None) -> int:
    """可训练参数量的闭式（规格书 5.2 节）：``6·C + C + 4 × [2·(C·C·k + C) + 4·C] + (2C·H + H + 2H) + 5·(H + 1)``；默认 = 168 + 4 × 3,600 + 1,632 + 165 = **16,365**。"""
    p = params or TcnCaParams()
    proj = IN_CHANNELS * p.channels + p.channels
    block = 2 * (p.channels * p.channels * p.kernel_size + p.channels) + 4 * p.channels
    readout = 2 * p.channels * p.readout_hidden + p.readout_hidden + 2 * p.readout_hidden
    heads = N_HEADS * (p.readout_hidden + 1)
    return int(proj + len(DILATIONS) * block + readout + heads)


def aggregate_4h_bars(seq: np.ndarray) -> np.ndarray:
    """``[N, 6, 168]`` → ``[N, 6, 42]`` 滚动因果 4H 柱（模块文档）。只读每个块内部的 4 个小时槽位，任何输出槽位不依赖它之后的输入。"""
    seq = np.asarray(seq)
    if seq.ndim != 3 or seq.shape[1] != IN_CHANNELS or seq.shape[2] != SEQ_BARS * BAR_HOURS:
        raise ValueError(f"aggregate_4h_bars 需要 [N, {IN_CHANNELS}, {SEQ_BARS * BAR_HOURS}] 的序列，得到 {seq.shape}")
    blocks = seq.reshape(seq.shape[0], IN_CHANNELS, SEQ_BARS, BAR_HOURS)
    mask = blocks[:, IN_CHANNELS - 1, :]  # [N, 42, 4]
    count = mask.sum(axis=-1)
    valid = (count >= float(MIN_VALID_PER_BAR)).astype(np.float32)  # [N, 42]
    denom = np.maximum(count, 1.0)
    out = np.zeros((seq.shape[0], IN_CHANNELS, SEQ_BARS), dtype=np.float32)
    out[:, 0] = np.clip((blocks[:, 0] * mask).sum(axis=-1), -CLIP_R_4H, CLIP_R_4H)
    for channel in (1, 2, 3):
        out[:, channel] = (blocks[:, channel] * mask).sum(axis=-1) / denom
    out[:, 4] = np.clip((blocks[:, 4] * mask).sum(axis=-1), -CLIP_FUNDING_4H, CLIP_FUNDING_4H)
    out[:, : IN_CHANNELS - 1] *= valid[:, None, :]
    out[:, IN_CHANNELS - 1] = valid
    return out


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构建 ``TcnCa``（残差块复用 :mod:`src.indep_ai.models_tcn` 的 ``CausalBlock``；首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        from . import models_tcn

        _, causal_block, _ = models_tcn._classes()  # 残差块与阶段九 / 十五-B 的因果 TCN 同一个类（k = models_tcn.KERNEL）
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class TcnCa(nn.Module):
            def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...], dropout: float, readout_hidden: int) -> None:
                super().__init__()
                if models_tcn.KERNEL != kernel_size:
                    raise ValueError(f"tcn_ca 的卷积核 k = {kernel_size} 与 models_tcn.CausalBlock 的 k = {models_tcn.KERNEL} 不一致")
                self.proj = nn.Conv1d(IN_CHANNELS, channels, kernel_size=1)
                self.blocks = nn.ModuleList(causal_block(channels, d, dropout) for d in dilations)
                self.fc = nn.Linear(2 * channels, readout_hidden)
                self.norm = nn.LayerNorm(readout_hidden)
                self.drop = nn.Dropout(dropout)
                self.heads = nn.ModuleList(nn.Linear(readout_hidden, 1) for _ in range(N_HEADS))

            def features(self, x: "torch.Tensor") -> "torch.Tensor":
                """残差栈输出的逐柱特征 ``[B, C, 42]``（第 l 柱只依赖第 l 柱及之前的输入）。"""
                h = self.proj(x)
                for block in self.blocks:
                    h = block(h)
                return h

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h = self.features(x)
                mask = x[:, IN_CHANNELS - 1, :]  # valid_4h 通道：[B, 42]
                mean = (h * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True).clamp_min(1.0)
                z = self.drop(F.gelu(self.norm(self.fc(torch.cat([h[:, :, -1], mean], dim=1)))))
                return torch.cat([head(z) for head in self.heads], dim=1)  # [B, 5]：第 0 列是主任务

        _CLASSES = {"tcn_ca": TcnCa}
    return _CLASSES


def build_tcn_ca(params: TcnCaParams):
    """构网并强断言实际可训练参数量与闭式相等（恰 16,365）；``torch`` 在这里才惰性导入。"""
    from .models_mlp import trainable_params

    model = _classes()["tcn_ca"](params.channels, params.kernel_size, DILATIONS, params.dropout, params.readout_hidden)
    n_params = trainable_params(model)
    if n_params != param_count(params):
        raise RuntimeError(f"tcn_ca 的实际参数量 {n_params} 与闭式 {param_count(params)} 不一致")
    return model


__all__ = [
    "TCN_CA", "SEQ_BARS", "BAR_HOURS", "IN_CHANNELS", "CHANNELS", "KERNEL", "DILATIONS", "READOUT_HIDDEN", "N_HEADS", "DROPOUT", "CLIP_R_4H",
    "CLIP_FUNDING_4H", "MIN_VALID_PER_BAR", "RECEPTIVE_FIELD_BARS", "RULE_TEXT", "TcnCaParams", "param_count", "aggregate_4h_bars", "build_tcn_ca",
]
