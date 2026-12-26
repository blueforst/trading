"""【独立 AI 线 · 阶段二十四 Track 1B】横截面注意力多任务网络 ``mlp_cs_attn``（docs/PHASE24_REGISTER.md 第 3.4 节）。

在每个 4H 决策时点，把入池的 ``N_t <= 20`` 个合约的 28 维表格特征（与 ``M0`` 完全相同的折内 ``TableScaler`` 标准化）作为一个无序集合
``[T, N, D]``，经 1 层置换等变的横截面多头自注意力做币间交互，再接与 ``M0`` 相同的 5 个任务头：

* **Stem**：``Linear(D, 64) -> LayerNorm(64) -> GELU -> Dropout(0.2)``；
* **Pre-LN 横截面多头自注意力**（无位置编码）：``embed_dim 64``、4 个头（``d_head 16``），手写确定性 ``math`` 多头注意力
  （``qkv = Linear(64, 192)``、``out = Linear(64, 64)``，``QK^T / sqrt(d_head)`` + softmax；参数量与 ``nn.MultiheadAttention`` 完全一致），
  注意力权重上 ``Dropout(0.2)``；残差 ``H1 = H0 + Dropout(MHA(LN1(H0)))``；``key_padding_mask`` 屏蔽补零槽位；
* **Pre-LN 逐币前馈**：``Linear(64, 96) -> GELU -> Dropout(0.2) -> Linear(96, 64)``；残差 ``H2 = H1 + Dropout(FFN(LN2(H1)))``；
* **输出**：``LN_out(64)`` 后接 ``Linear(64, 5)``（主头 ``ret_24h_res`` + 4 个辅助头，与 ``M0`` 的 5 个头逐一对应）。

参数量闭式（``D = 28``）：Stem 1,984 + LN1 128 + MHA 16,640 + LN2 128 + FFN 12,448 + LN_out 128 + Head 325 = **31,781**
（:func:`cs_attn_param_count`；构网后强断言与 :func:`src.indep_ai.models_mlp.trainable_params` 相等）。

严格因果：注意力只在同一个决策时点的截面内做——任何一行只读它自己的特征与同一时点其他合约的特征，不跨时刻；补零槽位的输入在进入
网络之前被置成 0（:meth:`CsAttnModel.forward_rows`），有效币的输出与补零槽位里原来的内容严格无关。

训练在 :func:`src.indep_ai.cost_aware.fit_predict_cost_aware` 的时间块路径上（``model.kind: mlp_cs_attn`` 只配 ``model.params.cost_aware``）：
一个时间块的全部行按截面补零拼成 ``[T_chunk, max_N, D]`` 一次前向，监督损失与交易项的算式与 ``M0`` 逐项相同。

``torch`` 只在构网与预测的函数里惰性导入：没装 ``indep_ai`` extra 时导入本模块与 :func:`cs_attn_param_count` 照常可用。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models_mlp import AUX_NAMES, N_INPUT

CS_ATTN = "mlp_cs_attn"
N_HEADS_OUT = 1 + len(AUX_NAMES)  # 输出头的列数：主头 + 4 个辅助头（与 M0 相同）
PREDICT_SECTIONS = 4096  # 预测时一次前向的截面数上限（一个截面永不拆开：约 4,096 × 20 行）


@dataclass(frozen=True)
class CsAttnParams:
    """阶段二十四 Track 1B 的事前锁定结构常数与训练超参（规格书 3.1 / 3.2 节；零搜索）。训练超参的键名与 ``MlpParams`` 相同。"""

    stem_dim: int = 64
    num_heads: int = 4
    ffn_hidden: int = 96
    dropout: float = 0.20
    lr: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    aux_weight: float = 0.25
    device: str = "auto"  # auto | cpu | cuda

    def __post_init__(self) -> None:
        if self.stem_dim < 8 or self.ffn_hidden < 1 or self.num_heads < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("stem_dim / ffn_hidden / num_heads / max_epochs / patience 必须 >= 1（stem_dim >= 8）")
        if self.stem_dim % self.num_heads:
            raise ValueError("stem_dim 必须能被 num_heads 整除（每个头的维度 d_head = stem_dim / num_heads）")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0 or self.weight_decay < 0 or self.grad_clip <= 0 or self.smooth_l1_beta <= 0 or self.aux_weight <= 0:
            raise ValueError("lr / grad_clip / smooth_l1_beta / aux_weight 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")


def cs_attn_param_count(in_features: int = N_INPUT, params: CsAttnParams | None = None) -> int:
    """可训练参数量的闭式（规格书 3.1 第 5 条）：Stem（线性 + LayerNorm）+ LN1 + MHA（``Linear(w, 3w)`` + ``Linear(w, w)``）+ LN2 +
    FFN（``Linear(w, f)`` + ``Linear(f, w)``）+ LN_out + 输出头 ``Linear(w, 5)``。"""
    p = params or CsAttnParams()
    width = p.stem_dim
    stem = in_features * width + width + 2 * width
    attention = width * 3 * width + 3 * width + width * width + width
    ffn = width * p.ffn_hidden + p.ffn_hidden + p.ffn_hidden * width + width
    return int(stem + 2 * width + attention + 2 * width + ffn + 2 * width + width * N_HEADS_OUT + N_HEADS_OUT)


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构建 ``{"attention": CsSelfAttention, "model": CsAttnModel}``（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class CsSelfAttention(nn.Module):
            """手写的标准多头自注意力（只在一个截面的 N 个成员之间做；``[T, N, w]`` 的时间维是批维，各时刻互不串扰）。

            ``qkv = Linear(w, 3w)`` 一次算出查询 / 键 / 值，``out_proj = Linear(w, w)``——参数量与 ``nn.MultiheadAttention(w, h)`` 逐项相同。
            ``key_padding_mask`` 为真的位置是补零槽位：分数置 ``-inf``，softmax 之后权重恰好是 0，不参与任何加权和。
            ``dropout``（训练态）作用在注意力权重上。"""

            def __init__(self, width: int, heads: int, dropout: float) -> None:
                super().__init__()
                self.num_heads, self.head_dim = heads, width // heads
                self.qkv = nn.Linear(width, 3 * width)
                self.out_proj = nn.Linear(width, width)
                self.dropout = dropout

            def forward(self, x: "torch.Tensor", key_padding_mask: "torch.Tensor") -> "torch.Tensor":
                t, n, width = x.shape
                query, key, value = self.qkv(x).chunk(3, dim=-1)

                def split(part: "torch.Tensor") -> "torch.Tensor":  # [T, N, w] -> [T, H, N, d_head]
                    return part.view(t, n, self.num_heads, self.head_dim).transpose(1, 2)

                scores = torch.matmul(split(query), split(key).transpose(-2, -1)) / math.sqrt(self.head_dim)
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
                weights = F.dropout(torch.softmax(scores, dim=-1), self.dropout, self.training)
                context = torch.matmul(weights, split(value)).transpose(1, 2).reshape(t, n, width)
                return self.out_proj(context)

        class CsAttnModel(nn.Module):
            """横截面注意力多任务网络。``forward_sections`` 直接吃 ``[T, N, D]`` 与补零掩码；``forward_rows`` 是给按行组织的训练 /
            预测路径用的入口——给出每一行所在的截面号，补零拼成 3D 批、前向之后按原顺序收回成 ``[B, 5]``。"""

            def __init__(self, in_features: int, p: CsAttnParams) -> None:
                super().__init__()
                self.in_features, self.stem_dim, self.num_heads = in_features, p.stem_dim, p.num_heads
                self.stem = nn.Linear(in_features, p.stem_dim)
                self.stem_norm = nn.LayerNorm(p.stem_dim)
                self.ln1 = nn.LayerNorm(p.stem_dim)
                self.attn = CsSelfAttention(p.stem_dim, p.num_heads, p.dropout)
                self.ln2 = nn.LayerNorm(p.stem_dim)
                self.ffn = nn.Sequential(nn.Linear(p.stem_dim, p.ffn_hidden), nn.GELU(), nn.Dropout(p.dropout), nn.Linear(p.ffn_hidden, p.stem_dim))
                self.ln_out = nn.LayerNorm(p.stem_dim)
                self.head = nn.Linear(p.stem_dim, N_HEADS_OUT)
                self.drop = nn.Dropout(p.dropout)

            def forward_sections(self, x: "torch.Tensor", key_padding_mask: "torch.Tensor") -> "torch.Tensor":
                """``x`` ``[T, N, D]``（补零槽位已置 0）、``key_padding_mask`` ``[T, N]``（True = 补零槽位）→ ``[T, N, 5]``。"""
                h0 = self.drop(F.gelu(self.stem_norm(self.stem(x))))
                h1 = h0 + self.drop(self.attn(self.ln1(h0), key_padding_mask))
                h2 = h1 + self.drop(self.ffn(self.ln2(h1)))
                return self.head(self.ln_out(h2))

            def forward_rows(self, rows: "torch.Tensor", sections: "torch.Tensor") -> "torch.Tensor":
                """``rows`` ``[B, D]`` 与每行的截面号 ``sections`` ``[B]``（任意非负整数，截面内保持原有先后）→ ``[B, 5]``（原行序）。

                截面号先升序去重重编号；同一个截面的行在第二维上依次落位，空出的槽位输入为 0、掩码为真。"""
                unique, inverse = torch.unique(sections, return_inverse=True)
                n_sections = int(unique.numel())
                counts = torch.bincount(inverse, minlength=n_sections)
                width = int(counts.max())
                order = torch.argsort(inverse, stable=True)
                starts = torch.cumsum(counts, 0) - counts
                slot = torch.arange(order.numel(), device=rows.device) - starts[inverse[order]]
                packed = torch.zeros(n_sections, width, self.in_features, dtype=rows.dtype, device=rows.device)
                valid = torch.zeros(n_sections, width, dtype=torch.bool, device=rows.device)
                packed[inverse[order], slot] = rows[order]
                valid[inverse[order], slot] = True
                picked = self.forward_sections(packed, ~valid)[inverse[order], slot]
                out = torch.empty_like(picked)
                out[order] = picked
                return out

            def forward(self, rows: "torch.Tensor", sections: "torch.Tensor") -> "torch.Tensor":
                return self.forward_rows(rows, sections)

        _CLASSES = {"attention": CsSelfAttention, "model": CsAttnModel}
    return _CLASSES


def build_cs_attn(params: CsAttnParams, in_features: int = N_INPUT):
    """构造 ``mlp_cs_attn``（``torch`` 在这里才惰性导入）；实际可训练参数量与闭式不符即报错。"""
    model = _classes()["model"](in_features, params)
    from .models_mlp import trainable_params  # 不在模块顶层导入也行（models_mlp 本身不依赖 torch）：放在这里只为让闭式核对与构网同处一步

    n_params = trainable_params(model)
    if n_params != cs_attn_param_count(in_features, params):
        raise RuntimeError(
            f"mlp_cs_attn 的实际参数量 {n_params} 与闭式 {cs_attn_param_count(in_features, params)} 不一致"
        )
    return model


def last_shared_layer(model) -> Any:
    """只读梯度诊断里的「共享层最后一层」（对应 ``M0`` 的 ``trunk.fc2``）：FFN 的第二个线性层 ``Linear(ffn_hidden, stem_dim)``。"""
    return model.ffn[3]


def section_ids(hour_idx: np.ndarray) -> np.ndarray:
    """每一行所在的截面号：同一个决策时点（``hour_idx`` 相同）的行是同一个截面；编号按时刻升序、从 0 起（``int64``）。"""
    return np.unique(np.asarray(hour_idx, dtype=np.int64), return_inverse=True)[1].astype(np.int64)


def predict_sections(model, x: Any, sections: np.ndarray, device: str, max_sections: int = PREDICT_SECTIONS) -> np.ndarray:
    """``eval`` 模式、不带梯度地预测 ``[n, D]`` 的行（已在 ``device`` 上）→ ``[n, 5]``（``float64`` numpy）。

    ``sections`` 是每一行的截面号（:func:`section_ids`），必须非降（行按时点排好了）；一次前向至多 ``max_sections`` 个截面，
    截面边界上切批——一个截面永远不拆开，所以结果与批的切法无关。"""
    import torch

    sec = np.asarray(sections, dtype=np.int64)
    if sec.ndim != 1 or sec.size != int(x.shape[0]):
        raise ValueError(f"截面号的个数 {sec.size} 与行数 {int(x.shape[0])} 不一致")
    if sec.size and bool((np.diff(sec) < 0).any()):
        raise ValueError("predict_sections 要求行按截面号非降排列（一个截面不能拆到两批里）")
    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        start = 0
        while start < sec.size:
            unique, counts = np.unique(sec[start:], return_counts=True)
            take = int(unique[:max_sections].size)
            stop = start + int(counts[:take].sum())
            out.append(model(x[start:stop], torch.from_numpy(sec[start:stop]).to(device)).float().cpu().numpy())
            start = stop
    return np.concatenate(out).astype(np.float64) if out else np.zeros((0, N_HEADS_OUT), dtype=np.float64)


__all__ = [
    "CS_ATTN", "N_HEADS_OUT", "PREDICT_SECTIONS", "CsAttnParams", "build_cs_attn", "cs_attn_param_count", "last_shared_layer",
    "predict_sections", "section_ids",
]
