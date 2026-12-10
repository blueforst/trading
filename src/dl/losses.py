"""多任务复合损失（docs/PHASE3_STF_SPEC.md 第 3 节第 4 点，实验层）。

* 收益类头（主头 24H、辅头 8H / 72H）：``NegPearsonICLoss + 0.5 * HuberLoss``，权重依次为 1 / 0.25 / 0.25；
* 辅头 ``vol_24h`` / ``fund_24h``：``HuberLoss``，权重各 0.20；
* 全部按截面的有效掩码与截面的指数时间衰减权重 ``w_b`` 加权。

数值约定
--------
* 所有求和都在 float32 里做（传入 fp16 的预测会先转成 float32），避免半精度下的平方和溢出；
* IC 的分母加 ``eps``：预测或目标在截面内没有差异（方差为 0）时 IC 为 0 而不是 NaN；
* 有效币不足 2 个的截面不参与 IC 类损失（记 0，且不计入分母）。

为了配合梯度累积，这里返回的是**未归一化的加权和**；归一化用的分母只取决于目标与权重（不依赖预测），
所以可以在一个优化器 batch 的各 micro-batch 之间共用，累加后的梯度与“整批一次算”严格相同。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import HEADS, TARGETS

EPS = 1e-8
NET_HUBER_WEIGHT = 0.5


@dataclass(frozen=True)
class LossParams:
    huber_delta: float = 1.0
    net_huber_weight: float = NET_HUBER_WEIGHT  # 收益类头里 Huber 项的系数
    head_weights: tuple[float, ...] = (1.0, 0.25, 0.25, 0.20, 0.20)  # 依次对应 pred_net_24h / 8h / 72h / vol_24h / fund_24h

    def __post_init__(self) -> None:
        if self.huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")
        if len(self.head_weights) != len(HEADS):
            raise ValueError(f"head_weights 必须恰好给出 {len(HEADS)} 个权重（依次对应 {HEADS}）")
        if min(self.head_weights) < 0 or sum(self.head_weights) <= 0:
            raise ValueError("head_weights 必须 >= 0 且不全为 0")

    @property
    def weight_of(self) -> dict[str, float]:
        return dict(zip(HEADS, self.head_weights, strict=True))


def _clean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """转 float32 并把无效位置置 0（防止 NaN / Inf 参与求和）。"""
    return torch.where(valid, values.float(), torch.zeros((), dtype=torch.float32, device=values.device)).nan_to_num(
        nan=0.0, posinf=0.0, neginf=0.0
    )


def neg_pearson_ic(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """逐截面的负 Pearson 相关 ``[B]``；有效币不足 2 个或方差为 0 的截面取 0（调用方用 :func:`ic_usable` 剔除）。"""
    pred, target = _clean(pred, valid), _clean(target, valid)
    mask = valid.float()
    n = mask.sum(dim=1)
    pred_centered = (pred - (pred * mask).sum(dim=1, keepdim=True) / n.clamp(min=1).unsqueeze(1)) * mask
    target_centered = (target - (target * mask).sum(dim=1, keepdim=True) / n.clamp(min=1).unsqueeze(1)) * mask
    covariance = (pred_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt((pred_centered**2).sum(dim=1) * (target_centered**2).sum(dim=1))
    return -(covariance / (denominator + EPS)).nan_to_num(nan=0.0)


def ic_usable(valid: torch.Tensor) -> torch.Tensor:
    """``[B]``：有效币不少于 2 个的截面才计入 IC 类损失的分母。"""
    return valid.sum(dim=1) >= 2


def weighted_huber_sum(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor, delta: float) -> torch.Tensor:
    """逐元素 Huber 损失按样本权重 ``w_b`` 的加权和（标量，未归一化）。"""
    errors = F.huber_loss(_clean(pred, valid), _clean(target, valid), delta=delta, reduction="none")
    return (errors * valid.float() * weight.unsqueeze(1)).sum()


def loss_normalizers(valid: torch.Tensor, weight: torch.Tensor) -> dict[str, float]:
    """一个 batch 的归一化分母：IC 类 = Σ_b w_b·[截面可用]，Huber 类 = Σ_b w_b·有效币数。只依赖目标与权重。"""
    usable = ic_usable(valid).float()
    return {"ic": float((weight * usable).sum()), "huber": float((weight * valid.float().sum(dim=1)).sum())}


def loss_terms(
    outputs: dict[str, torch.Tensor],
    targets: torch.Tensor,
    valid: torch.Tensor,
    weight: torch.Tensor,
    params: LossParams,
) -> dict[str, torch.Tensor]:
    """各预测头损失的未归一化加权和（已乘上各头的权重与 Huber 系数）。

    键为 ``<预测头>.ic`` 或 ``<预测头>.huber``；收益类头两项都有，``vol`` / ``fund`` 头只有 ``huber``。

    Args:
        outputs: 模型输出，各头 ``[B, N]``。
        targets: ``[B, N, len(HEADS)]``，最后一维与 :data:`src.dl.model.TARGETS` 同序。
        valid: ``[B, N]``，True = 该样本的 5 个目标全部有效。
        weight: ``[B]``，各截面的时间衰减权重。
    """
    if targets.shape[:2] != valid.shape or targets.shape[2] != len(TARGETS):
        raise ValueError(f"targets 的形状应为 {(*valid.shape, len(TARGETS))}，得到 {tuple(targets.shape)}")
    per_head = {name: targets[..., i] for i, name in enumerate(TARGETS)}
    usable = ic_usable(valid).float() * weight
    terms: dict[str, torch.Tensor] = {}
    for name, head_weight in params.weight_of.items():
        if name.startswith("pred_net_"):
            # NegPearsonIC：neg_pearson_ic 返回的已经是 −IC（逐截面），直接加权求和即为损失项
            terms[f"{name}.ic"] = head_weight * (usable * neg_pearson_ic(outputs[name], per_head[name], valid)).sum()
            terms[f"{name}.huber"] = (
                head_weight
                * params.net_huber_weight
                * weighted_huber_sum(outputs[name], per_head[name], valid, weight, params.huber_delta)
            )
        else:
            terms[f"{name}.huber"] = head_weight * weighted_huber_sum(outputs[name], per_head[name], valid, weight, params.huber_delta)
    return terms


def normalize_terms(terms: dict[str, torch.Tensor], normalizers: dict[str, float]) -> dict[str, torch.Tensor]:
    """把加权和除以归一化分母：``.ic`` 项用 IC 的分母，``.huber`` 项用 Huber 的分母（分母为 0 的项记 0）。

    ``normalizers`` 是**整个优化器 batch** 的分母，所以梯度累积时各 micro-batch 的梯度相加，与整批一次算严格相同。
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in terms.items():
        scale = normalizers["ic" if key.endswith(".ic") else "huber"]
        out[key] = value / scale if scale > 0 else value * 0.0
    return out
