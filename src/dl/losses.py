"""多任务复合损失（docs/PHASE3_STF_SPEC.md 第 3 节第 4 点，实验层）。

* 收益类头（主头 24H、辅头 8H / 72H）：``NegPearsonICLoss + 0.5 * HuberLoss``，权重依次为 1 / 0.25 / 0.25；
* 辅头 ``vol_24h`` / ``fund_24h``：``HuberLoss``，权重各 0.20；
* 全部按截面的有效掩码与截面的指数时间衰减权重 ``w_b`` 加权。

阶段三 v2（docs/PHASE3_V2_SPEC.md 1.2）：``mode="portfolio_pnl"`` 时主头的 NegPearsonIC 换成**可微组合净收益 +
非对称下行惩罚**（:func:`portfolio_pnl_loss`），主头总损失 = ``head_weights[0]·(pnl 项 + net_huber_weight·huber 项)``；
8H / 72H 辅助收益头与两个辅助回归头不变，所以这个模式下 ``net_huber_weight`` 只作用于主头（辅助收益头固定用 v1 的
:data:`NET_HUBER_WEIGHT`）。主头的组合项按键 ``.pnl`` 归入截面级的归一化分母（与 ``.ic`` 相同），所以同样与微批次梯度
累积严格等价。

数值约定
--------
* 所有求和都在 float32 里做（传入 fp16 的预测会先转成 float32），避免半精度下的平方和溢出；
* IC 的分母加 ``eps``：预测或目标在截面内没有差异（方差为 0）时 IC 为 0 而不是 NaN；
* 有效币不足 2 个的截面不参与 IC 类损失与组合损失（记 0，且不计入分母）。

为了配合梯度累积，这里返回的是**未归一化的加权和**；归一化用的分母只取决于目标与权重（不依赖预测），
所以可以在一个优化器 batch 的各 micro-batch 之间共用，累加后的梯度与“整批一次算”严格相同。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import HEADS, MAIN_HEAD, TARGETS

EPS = 1e-8
NET_HUBER_WEIGHT = 0.5
SCORE_EPS = 1e-6  # 组合权重里标准化分数的平滑项：分母 sqrt(σ² + SCORE_EPS²)
LOSS_MODES = ("ic_huber", "portfolio_pnl")


@dataclass(frozen=True)
class LossParams:
    huber_delta: float = 1.0
    net_huber_weight: float = NET_HUBER_WEIGHT  # 收益类头里 Huber 项的系数
    head_weights: tuple[float, ...] = (1.0, 0.25, 0.25, 0.20, 0.20)  # 依次对应 pred_net_24h / 8h / 72h / vol_24h / fund_24h
    mode: str = "ic_huber"  # ic_huber | portfolio_pnl（主头换成可微组合净收益损失）
    pnl_tau: float = 0.25  # Softmax 温度
    pnl_var_weight: float = 0.05  # 组合收益方差的惩罚系数
    pnl_downside_weight: float = 0.15  # 下行半方差（max(0, −R)²）的惩罚系数
    pnl_ret_clip: tuple[float, float] = (-0.50, 1.00)  # 损失里单币 24H 净收益的数值稳定截断

    def __post_init__(self) -> None:
        if self.huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")
        if len(self.head_weights) != len(HEADS):
            raise ValueError(f"head_weights 必须恰好给出 {len(HEADS)} 个权重（依次对应 {HEADS}）")
        if min(self.head_weights) < 0 or sum(self.head_weights) <= 0:
            raise ValueError("head_weights 必须 >= 0 且不全为 0")
        if self.mode not in LOSS_MODES:
            raise ValueError(f"mode 必须是 {LOSS_MODES} 之一，得到 {self.mode!r}")
        if self.pnl_tau <= 0:
            raise ValueError("pnl_tau 必须 > 0")
        if self.pnl_var_weight < 0 or self.pnl_downside_weight < 0:
            raise ValueError("pnl_var_weight / pnl_downside_weight 必须 >= 0")
        if len(self.pnl_ret_clip) != 2:
            raise ValueError(f"pnl_ret_clip 必须是 (下界, 上界) 两个数，得到 {self.pnl_ret_clip!r}")
        low, high = self.pnl_ret_clip
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(f"pnl_ret_clip 必须是有限的 (下界, 上界) 且下界 < 上界，得到 {self.pnl_ret_clip}")

    @property
    def weight_of(self) -> dict[str, float]:
        return dict(zip(HEADS, self.head_weights, strict=True))


def _clean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """转 float32 并把无效位置置 0（防止 NaN / Inf 参与求和）。"""
    return torch.where(valid, values.float(), torch.zeros((), dtype=torch.float32, device=values.device)).nan_to_num(
        nan=0.0, posinf=0.0, neginf=0.0
    )


def neg_pearson_ic(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """逐截面的负 Pearson 相关 ``[B]``；有效币不足 2 个或方差为 0 的截面取 0，且**不产生梯度**（调用方用 :func:`ic_usable` 剔除）。

    这类截面正向本来就是 0，但 ``sqrt`` 在 0 处的导数是 inf，``0 × inf`` 会让它们的梯度变成 NaN 并污染整个 batch。
    所以先算到平方和，开方与除法只对可用的截面做；全部截面都可用时（真实数据如此）仍是原来的表达式，数值逐位不变。
    """
    pred, target = _clean(pred, valid), _clean(target, valid)
    mask = valid.float()
    n = mask.sum(dim=1)
    pred_centered = (pred - (pred * mask).sum(dim=1, keepdim=True) / n.clamp(min=1).unsqueeze(1)) * mask
    target_centered = (target - (target * mask).sum(dim=1, keepdim=True) / n.clamp(min=1).unsqueeze(1)) * mask
    covariance = (pred_centered * target_centered).sum(dim=1)
    squared = (pred_centered**2).sum(dim=1) * (target_centered**2).sum(dim=1)
    live = ic_usable(valid) & (squared > 0)
    if bool(live.all()):
        return -(covariance / (torch.sqrt(squared) + EPS)).nan_to_num(nan=0.0)
    keep = live.nonzero(as_tuple=True)[0]
    ic = -(covariance[keep] / (torch.sqrt(squared[keep]) + EPS)).nan_to_num(nan=0.0)
    return torch.zeros(valid.shape[0], dtype=torch.float32, device=pred.device).index_copy(0, keep, ic)


def ic_usable(valid: torch.Tensor) -> torch.Tensor:
    """``[B]``：有效币不少于 2 个的截面才计入 IC 类损失的分母。"""
    return valid.sum(dim=1) >= 2


def weighted_huber_sum(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor, delta: float) -> torch.Tensor:
    """逐元素 Huber 损失按样本权重 ``w_b`` 的加权和（标量，未归一化）。"""
    errors = F.huber_loss(_clean(pred, valid), _clean(target, valid), delta=delta, reduction="none")
    return (errors * valid.float() * weight.unsqueeze(1)).sum()


def _portfolio_weights(score: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """可微的 Dollar-Neutral 权重 ``0.5·softmax(s̃/τ) − 0.5·softmax(−s̃/τ)``。

    ``score`` 是清洗过的主头分数（无效位为 0），``mask`` 是同形状的有效掩码，**每个截面至少要有 2 个有效币**。
    ``s̃ = (s − μ) / sqrt(σ² + SCORE_EPS²)`` 的均值与方差只在有效币上算；无效位在 Softmax 前置为 −inf，权重恰为 0，
    其数值不参与任何计算。分母写成 ``sqrt(σ² + ε²)`` 而不是 ``σ + ε``：截面内分数完全相同（σ = 0）时权重与梯度都是 0，
    ``sqrt`` 在 0 处的导数不会把梯度变成 NaN。
    """
    count = mask.sum(dim=1, keepdim=True).float()
    mean = (score * mask).sum(dim=1, keepdim=True) / count
    deviation = (score - mean) * mask
    std = torch.sqrt((deviation**2).sum(dim=1, keepdim=True) / count + SCORE_EPS**2)
    z = deviation / std
    return 0.5 * torch.softmax(torch.where(mask, z / tau, float("-inf")), dim=1) - 0.5 * torch.softmax(
        torch.where(mask, -z / tau, float("-inf")), dim=1
    )


def portfolio_pnl_loss(
    pred: torch.Tensor, net_return: torch.Tensor, valid: torch.Tensor, params: LossParams
) -> torch.Tensor:
    """逐截面的可微组合效用损失（docs/PHASE3_V2_SPEC.md 1.2），返回 ``[B]``（float32）::

        R_t[%] = 100 · Σ_i w_{t,i} · clip(r_net_{t,i}, pnl_ret_clip)
        ℓ_t    = −R_t + pnl_var_weight · R_t² + pnl_downside_weight · max(0, −R_t)²

    ``w = 0.5·softmax(s̃/τ) − 0.5·softmax(−s̃/τ)`` 是由主头分数构造的 Dollar-Neutral 权重（:func:`_portfolio_weights`）。
    每个截面的损失只取决于它自己的分数与净收益，所以各项可以逐截面相加（与微批次梯度累积严格等价）。
    有效币不足 2 个的截面记 0，调用方用 :func:`ic_usable` 把它们排除在分母之外。
    """
    if pred.shape != valid.shape or net_return.shape != valid.shape:
        raise ValueError(f"pred / net_return 的形状应与 valid 相同 {tuple(valid.shape)}，得到 {tuple(pred.shape)} / {tuple(net_return.shape)}")
    usable = ic_usable(valid)
    out = torch.zeros(valid.shape[0], dtype=torch.float32, device=pred.device)
    if not bool(usable.any()):
        return out
    weights = _portfolio_weights(_clean(pred, valid)[usable], valid[usable], params.pnl_tau)
    low, high = params.pnl_ret_clip
    pnl_pct = 100.0 * (weights * _clean(net_return, valid)[usable].clamp(low, high)).sum(dim=1)
    loss = -pnl_pct + params.pnl_var_weight * pnl_pct**2 + params.pnl_downside_weight * torch.clamp(-pnl_pct, min=0.0) ** 2
    return out.index_copy(0, usable.nonzero(as_tuple=True)[0], loss)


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
    *,
    net_return: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """各预测头损失的未归一化加权和（已乘上各头的权重与 Huber 系数）。

    键为 ``<预测头>.ic``、``<预测头>.pnl`` 或 ``<预测头>.huber``：收益类头默认两项都有（``.ic`` + ``.huber``），
    ``mode="portfolio_pnl"`` 时主头是 ``.pnl`` + ``.huber``，``vol`` / ``fund`` 头只有 ``.huber``。

    Args:
        outputs: 模型输出，各头 ``[B, N]``。
        targets: ``[B, N, len(HEADS)]``，最后一维与 :data:`src.dl.model.TARGETS` 同序。
        valid: ``[B, N]``，True = 该样本的 5 个目标全部有效。
        weight: ``[B]``，各截面的时间衰减权重。
        net_return: ``[B, N]``，各样本的 24H 资金费率后净收益 r − F（:meth:`PanelDataset.gather` 的 ``net_ret_24h``，
            无效位为 0）。只有 ``mode="portfolio_pnl"`` 时用到，其余模式下忽略。
    """
    if targets.shape[:2] != valid.shape or targets.shape[2] != len(TARGETS):
        raise ValueError(f"targets 的形状应为 {(*valid.shape, len(TARGETS))}，得到 {tuple(targets.shape)}")
    if net_return is not None and net_return.shape != valid.shape:
        raise ValueError(f"net_return 的形状应为 {tuple(valid.shape)}，得到 {tuple(net_return.shape)}")
    per_head = {name: targets[..., i] for i, name in enumerate(TARGETS)}
    usable = ic_usable(valid).float() * weight
    portfolio = params.mode == "portfolio_pnl"
    terms: dict[str, torch.Tensor] = {}
    for name, head_weight in params.weight_of.items():
        if name.startswith("pred_net_"):
            if name == MAIN_HEAD and portfolio:
                # 可微组合净收益损失：逐截面可加，与 NegPearsonIC 一样按截面的权重与可用性加权求和
                if net_return is None:
                    raise ValueError("mode=portfolio_pnl 需要传入 24H 净收益 net_return（PanelDataset.gather 的 net_ret_24h）")
                terms[f"{name}.pnl"] = head_weight * (usable * portfolio_pnl_loss(outputs[name], net_return, valid, params)).sum()
            else:
                # NegPearsonIC：neg_pearson_ic 返回的已经是 −IC（逐截面），直接加权求和即为损失项
                terms[f"{name}.ic"] = head_weight * (usable * neg_pearson_ic(outputs[name], per_head[name], valid)).sum()
            # portfolio_pnl 模式下 net_huber_weight 只作用于主头；8H / 72H 辅助收益头沿用 v1 的 0.5
            huber_weight = params.net_huber_weight if (name == MAIN_HEAD or not portfolio) else NET_HUBER_WEIGHT
            terms[f"{name}.huber"] = (
                head_weight * huber_weight * weighted_huber_sum(outputs[name], per_head[name], valid, weight, params.huber_delta)
            )
        else:
            terms[f"{name}.huber"] = head_weight * weighted_huber_sum(outputs[name], per_head[name], valid, weight, params.huber_delta)
    return terms


def normalize_terms(terms: dict[str, torch.Tensor], normalizers: dict[str, float]) -> dict[str, torch.Tensor]:
    """把加权和除以归一化分母：``.ic`` / ``.pnl`` 项用截面级的分母，``.huber`` 项用元素级的分母（分母为 0 的项记 0）。

    ``normalizers`` 是**整个优化器 batch** 的分母，所以梯度累积时各 micro-batch 的梯度相加，与整批一次算严格相同。
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in terms.items():
        scale = normalizers["ic" if key.endswith((".ic", ".pnl")) else "huber"]
        out[key] = value / scale if scale > 0 else value * 0.0
    return out
