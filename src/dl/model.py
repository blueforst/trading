"""时空多任务模型（docs/PHASE3_STF_SPEC.md 第 3 节，实验层）。

Crypto-STF = PatchTST 时序编码器 + FiLM 宏观门控 + 跨币种自注意力 + 多任务预测头::

    x_seq:  [B, N, T=168, F=10]   N 个可交易币各自的 10 通道因果序列
    mask:   [B, N]                True = 有效（可交易且历史长度足够）
    x_macro:[B, 4]                严格收盘后对齐的 QQQ / DXY / VIX 状态

1. 时序编码：每个币的 [T, F] 按 patch_len / stride 切成 P 个 Patch（展平后线性投影 + 可学习位置编码），
   经 n_temporal_layers 层 Pre-Norm Transformer；拼接最后一个 Patch 与全序列平均池化，投影回 d_model → h_time。
2. FiLM：x_macro → 2 层 MLP（最后一层零初始化）→ gamma / beta，h = (1 + gamma) * h_time + beta。
3. 跨币种自注意力：n_xs_layers 层 Pre-Norm Transformer 在 N 维交互，``key_padding_mask = ~mask``——
   无效位**不作为键值参与任何注意力权重**，其数值不会影响有效币的输出（单测逐元素验证）。
4. 多任务头：pred_net_24h（主头）、pred_net_8h / pred_net_72h、pred_vol_24h / pred_fund_24h，各一层线性。

Pre-Norm 层按定义手写（``x + Dropout(Attn(LN(x)))``、``x + Dropout(FFN(LN(x)))``），不使用 ``nn.TransformerEncoder``：
内置实现在推理模式下会切换到融合快路径 / 嵌套张量，行为随模式变化，不便于对“填充位隔离”做严格验证。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

HEADS: tuple[str, ...] = ("pred_net_24h", "pred_net_8h", "pred_net_72h", "pred_vol_24h", "pred_fund_24h")
TARGETS: tuple[str, ...] = HEADS  # 训练目标的顺序与预测头一一对应
MAIN_HEAD = "pred_net_24h"
ENCODER_PREFIXES: tuple[str, ...] = ("patch_embed.", "pos_embed", "temporal.", "temporal_norm.")  # Stage 1 预训练并迁移的部分


@dataclass(frozen=True)
class ModelParams:
    seq_len: int = 168  # T
    n_features: int = 10  # F
    n_macro: int = 4
    patch_len: int = 8
    stride: int = 4
    d_model: int = 128
    n_heads: int = 4
    dim_ff: int = 256
    dropout: float = 0.15
    n_temporal_layers: int = 3
    n_xs_layers: int = 2
    film_hidden: int = 64

    def __post_init__(self) -> None:
        if self.seq_len < self.patch_len or min(self.patch_len, self.stride, self.n_features, self.n_macro) < 1:
            raise ValueError("需要 seq_len >= patch_len，且 patch_len / stride / n_features / n_macro >= 1")
        if self.d_model % self.n_heads or min(self.d_model, self.n_heads, self.dim_ff, self.film_hidden) < 1:
            raise ValueError("d_model 必须能被 n_heads 整除，且各维度 >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.n_temporal_layers < 1 or self.n_xs_layers < 1:
            raise ValueError("时序层与跨币种层的数量必须 >= 1")

    @property
    def n_patches(self) -> int:
        """每个序列切出的 Patch 数：``(T − patch_len) // stride + 1``（T=168、patch 8、stride 4 → 41）。"""
        return (self.seq_len - self.patch_len) // self.stride + 1


def patchify(x: torch.Tensor, patch_len: int, stride: int) -> torch.Tensor:
    """``[S, T, F] → [S, P, patch_len * F]``：第 p 个 Patch 是第 ``p * stride`` 起的 ``patch_len`` 根 K 线，按时间主序展平。"""
    n_patches = (x.shape[1] - patch_len) // stride + 1
    return torch.stack([x[:, i * stride : i * stride + patch_len] for i in range(n_patches)], dim=1).flatten(2)


class EncoderBlock(nn.Module):
    """Pre-Norm Transformer 层。``key_padding_mask`` 为 True 的位置不作为键参与注意力（值被置为 −inf，权重恰为 0）。"""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_attention = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff: nn.Module = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        normalized = self.norm_attention(x)
        attended = self.attention(normalized, normalized, normalized, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = x + self.dropout(attended)
        return x + self.dropout(self.ff(self.norm_ff(x)))


class STFModel(nn.Module):
    """Crypto-STF：时序编码器（Stage 1 预训练的对象）+ FiLM + 跨币种自注意力 + 多任务头（Stage 2）。"""

    def __init__(self, params: ModelParams) -> None:
        super().__init__()
        self.params = params
        d = params.d_model
        self.patch_embed = nn.Linear(params.patch_len * params.n_features, d)
        self.pos_embed = nn.Parameter(torch.empty(1, params.n_patches, d))
        self.mask_token = nn.Parameter(torch.empty(1, 1, d))  # Stage 1 的可学习 [MASK] token
        self.temporal = nn.ModuleList(
            EncoderBlock(d, params.n_heads, params.dim_ff, params.dropout) for _ in range(params.n_temporal_layers)
        )
        self.temporal_norm = nn.LayerNorm(d)
        self.reconstruct = nn.Linear(d, params.patch_len * params.n_features)  # Stage 1 的轻量线性重建头
        self.pool = nn.Linear(2 * d, d)
        self.film: nn.Module = nn.Sequential(nn.Linear(params.n_macro, params.film_hidden), nn.GELU(), nn.Linear(params.film_hidden, 2 * d))
        self.cross_sectional = nn.ModuleList(
            EncoderBlock(d, params.n_heads, params.dim_ff, params.dropout) for _ in range(params.n_xs_layers)
        )
        self.xs_norm = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({name: nn.Linear(d, 1) for name in HEADS})
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        last = self.film[-1]
        nn.init.zeros_(last.weight)  # FiLM 最后一层零初始化：初始时 gamma = beta = 0，调制为恒等
        nn.init.zeros_(last.bias)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encoder_state(self) -> dict[str, torch.Tensor]:
        """Stage 1 预训练并迁移到 Stage 2 的时序编码器权重（不含 [MASK] token 与重建头）。"""
        return {name: tensor.detach().clone() for name, tensor in self.state_dict().items() if name.startswith(ENCODER_PREFIXES)}

    def load_encoder(self, state: dict[str, torch.Tensor]) -> None:
        """载入时序编码器权重；其余模块（池化、FiLM、跨币种注意力、各预测头）保持初始化状态。"""
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(key.startswith(ENCODER_PREFIXES) for key in missing):
            raise ValueError(f"时序编码器权重与模型不匹配：缺少 {missing}，多余 {unexpected}")

    def encode(self, x_seq: torch.Tensor, patch_mask: torch.Tensor | None = None) -> torch.Tensor:
        """单币时序编码：``[S, T, F] → [S, P, d_model]``。

        ``patch_mask``（Stage 1）：``[S, P]``，为 True 的 Patch 在投影后用可学习 [MASK] token 替换。
        """
        tokens = self.patch_embed(patchify(x_seq, self.params.patch_len, self.params.stride)) + self.pos_embed
        if patch_mask is not None:
            tokens = torch.where(patch_mask.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
        for block in self.temporal:
            tokens = block(tokens)
        return self.temporal_norm(tokens)

    def reconstruct_patches(self, encoded: torch.Tensor) -> torch.Tensor:
        """Stage 1 的重建头：``[S, P, d_model] → [S, P, patch_len * F]``（与 :func:`patchify` 同一布局）。"""
        return self.reconstruct(encoded)

    def forward(self, x_seq: torch.Tensor, mask: torch.Tensor, x_macro: torch.Tensor) -> dict[str, torch.Tensor]:
        """Stage 2 前向。返回各预测头的 ``[B, N]`` 分数，无效位为 0。

        无效位的输入先被清零：即使调用方在填充位放了任意数值（包括 NaN / Inf），也不会进入有效币的计算。
        """
        batch, n_symbols, seq_len, n_features = x_seq.shape
        valid = mask.unsqueeze(-1).unsqueeze(-1)
        x = torch.where(valid, x_seq, torch.zeros((), dtype=x_seq.dtype, device=x_seq.device))
        tokens = self.encode(x.reshape(batch * n_symbols, seq_len, n_features))
        pooled = torch.cat([tokens[:, -1, :], tokens.mean(dim=1)], dim=-1)  # 最后一个 Patch + 全序列平均池化
        h_time = self.pool(pooled).reshape(batch, n_symbols, -1)
        gamma, beta = self.film(x_macro).chunk(2, dim=-1)
        h = (1.0 + gamma.unsqueeze(1)) * h_time + beta.unsqueeze(1)
        for block in self.cross_sectional:
            h = block(h, key_padding_mask=~mask)
        h = self.xs_norm(h)
        scores = {name: head(h).squeeze(-1) for name, head in self.heads.items()}
        return {name: torch.where(mask, value, torch.zeros((), dtype=value.dtype, device=value.device)) for name, value in scores.items()}


def parameter_groups(model: STFModel, *, weight_decay: float, encoder_lr_mult: float | None = None) -> list[dict[str, object]]:
    """AdamW 的参数组（每组的 ``lr_mult`` 由训练循环乘到基础学习率上）。

    * 偏置、LayerNorm、位置编码与 [MASK] token 不做权重衰减；
    * ``encoder_lr_mult`` 不为 ``None`` 时（Stage 2 载入了 Stage 1 预训练的时序编码器），编码器的学习率 = 基础学习率 × 倍率。
    """
    groups: dict[tuple[bool, float], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay = param.ndim > 1 and not name.endswith("bias") and not name.startswith(("pos_embed", "mask_token"))
        mult = encoder_lr_mult if encoder_lr_mult is not None and name.startswith(ENCODER_PREFIXES) else 1.0
        groups.setdefault((decay, mult), []).append(param)
    return [
        {"params": params, "weight_decay": weight_decay if decay else 0.0, "lr_mult": mult}
        for (decay, mult), params in groups.items()
    ]
