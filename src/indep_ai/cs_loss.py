"""【独立 AI 线 · 阶段十九 §4.2】横截面损失开关：波动率倒数加权主头（V）与风险调整截面 Pearson IC 损失（I）。

docs/PHASE19_REGISTER.md 4.2（设计文档《Phase 19｜交易奖励函数与持仓决策设计》第 4 节 B 组）：

* ``model.params.cs_loss: {vol_weight_mode: "inv_sigma" | "none", lambda_ic: 0.0 | 0.10}``——缺省不写即关闭，
  关闭时训练路径（C0-seq 纯监督时间块训练）逐位不变；
* **V**（``vol_weight_mode: inv_sigma``）：只替换主头损失——``u = 1 / clip(σ, 0.01, 0.30)`` 在同一时间截面内归一为均值 1 的权重，
  再加权主头 SmoothL1（折内标准化目标空间，与 P 同一份 SmoothL1）；输出仍还原为收益率；
* **I**（``lambda_ic: 0.10``）：各有效时间截面（至少 4 个有效成员）的
  ``1 − PearsonCorr(预测收益, 实际残差收益 / clip(σ, 0.01, 0.30))`` 等权均值；退化截面（成员不足 4 或分母退化）屏蔽并计数；
  ``L = P + 0.10 × I``（V + I 时为 ``V + 0.10 × I``）；
* **早停对照**：主选轮始终保留原验证主头 Huber；另逐轮存验证预测，在已训轮次里按「对应主头损失 + 0.10 × 验证 IC 项」选轮
  （仅凭验证段，每折固定后生成测试成绩；两种方式不按测试结果拼接）。

本模块顶层只导入 NumPy（``torch`` 只在训练 / 张量函数里惰性导入）；输入、阈值与公式全部来自登记，零可调参数。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

VOL_NONE, VOL_INV_SIGMA = "none", "inv_sigma"
VOL_MODES: tuple[str, ...] = (VOL_NONE, VOL_INV_SIGMA)
LAMBDA_IC_VALUES: tuple[float, ...] = (0.0, 0.10)
VAL_SELECT_IC_COEF = 0.10  # 早停对照里的验证 IC 项系数（登记 4.2 的 0.10）
SIGMA_MIN, SIGMA_MAX = 0.01, 0.30
IC_MIN_MEMBERS = 4
IC_EPS = 1e-8
VAR_FLOOR = 1e-12  # 目标截面方差 ≤ 它视为退化（屏蔽并计数）
RULE_TEXT = (
    "横截面损失（阶段十九 P1-B，默认关闭）：V = 主头 SmoothL1 按 u = 1 / clip(σ, 0.01, 0.30) 在同一决策时点内归一为均值 1 的权重加权"
    "（折内标准化目标空间，与 P 同一份 SmoothL1）；I = 各有效时间截面（至少 4 个有效成员，退化截面屏蔽并计数）的"
    " 1 − PearsonCorr(预测收益, 实际残差收益 / clip(σ, 0.01, 0.30)) 等权均值，L = P + λ_ic × I（V + I 时为 V + λ_ic × I）；"
    "早停主选轮仍盯原验证主头 Huber，另逐轮存验证预测、在已训轮次里按「对应主头损失 + 0.10 × 验证 IC 项」并行选轮"
    "（仅凭验证段选轮，两种方式不按测试结果拼接）。"
)


@dataclass(frozen=True)
class CsLossParams:
    """``model.params.cs_loss`` 的两个事前锁定开关（缺省不写 = 关闭 = 原 C0-seq 逐位相同）。"""

    vol_weight_mode: str = VOL_NONE
    lambda_ic: float = 0.0

    def __post_init__(self) -> None:
        if self.vol_weight_mode not in VOL_MODES:
            raise ValueError(f"model.params.cs_loss.vol_weight_mode 只能是 {VOL_MODES}，得到 {self.vol_weight_mode!r}")
        value = float(self.lambda_ic)
        if value not in LAMBDA_IC_VALUES:
            raise ValueError(f"model.params.cs_loss.lambda_ic 只能是 {LAMBDA_IC_VALUES} 之一，得到 {self.lambda_ic!r}")
        object.__setattr__(self, "lambda_ic", value)

    @property
    def enabled(self) -> bool:
        return self.vol_weight_mode != VOL_NONE or self.lambda_ic != 0.0


def clip_sigma(sigma: np.ndarray | float) -> np.ndarray:
    """登记的日波动截断 ``clip(σ, 0.01, 0.30)``。"""
    return np.clip(np.asarray(sigma, dtype=np.float64), SIGMA_MIN, SIGMA_MAX)


def section_weights(sigma: np.ndarray, hour_idx: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """V 的截面权重：``u = 1 / clip(σ, 0.01, 0.30)``，同一时间截面内归一为均值 1；无效行权重 0。"""
    sigma, hours = np.asarray(sigma, dtype=np.float64), np.asarray(hour_idx, dtype=np.int64)
    ok = np.isfinite(sigma) & np.isfinite(hours)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    clipped = np.where(ok, clip_sigma(np.where(np.isfinite(sigma), sigma, SIGMA_MIN)), 1.0)
    u = np.where(ok, 1.0 / clipped, 0.0)
    _, inverse = np.unique(hours, return_inverse=True)
    groups = int(inverse.max()) + 1 if inverse.size else 0
    counts = np.bincount(inverse[ok], minlength=groups) if inverse.size else np.zeros(0, dtype=np.int64)
    sums = np.bincount(inverse, weights=u, minlength=groups) if inverse.size else np.zeros(0)
    mean_u = np.where(counts > 0, sums / np.maximum(counts, 1), 1.0)
    return np.where(ok, u / mean_u[inverse], 0.0)


def prepare_sections(hour_idx: np.ndarray, raw_target: np.ndarray, sigma: np.ndarray) -> dict[str, Any]:
    """把一个批次（时间块 / 验证段）按决策时点分组，登记 IC 损失用的静态数组。

    ``raw_target`` 是样本的原始残差收益（已按主标签截断范围截断，收益率单位）；``target_star = raw_target / clip(σ)`` 是
    风险调整目标。``section_index`` 是每行所属的截面（0 .. n_sections−1 按小时下标升序）；``counts`` 是该截面有效成员数；
    ``mean_t`` / ``sst`` 是 ``target_star`` 在有效成员上的均值与平方离差和；``valid_sections`` 是成员数 ≥ 4 且
    ``sst > VAR_FLOOR`` 的截面，其余（成员不足 / 退化）屏蔽并计数。所有静态量只用同一份输入，不读未来。
    """
    hours = np.asarray(hour_idx, dtype=np.int64)
    raw = np.asarray(raw_target, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    if hours.shape != raw.shape or hours.shape != sig.shape:
        raise ValueError("prepare_sections 的 hour_idx / raw_target / sigma 形状必须一致")
    valid_rows = np.isfinite(hours) & np.isfinite(raw) & np.isfinite(sig) & (sig > 0.0)
    clipped = np.where(valid_rows, clip_sigma(np.where(np.isfinite(sig), sig, SIGMA_MIN)), 1.0)
    target_star = np.where(valid_rows, raw / clipped, 0.0)
    if hours.size:
        unique, inverse = np.unique(hours, return_inverse=True)
    else:
        unique, inverse = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    n_sections = int(unique.size)
    inverse = inverse.astype(np.int64)
    counts = np.bincount(inverse, weights=valid_rows.astype(np.float64), minlength=n_sections).astype(np.float64) if n_sections else np.zeros(0)
    sums = np.bincount(inverse, weights=np.where(valid_rows, target_star, 0.0), minlength=n_sections) if n_sections else np.zeros(0)
    mean_t = np.where(counts > 0.0, sums / np.maximum(counts, 1.0), 0.0)
    centered = np.where(valid_rows, target_star - mean_t[inverse], 0.0)
    sst = np.bincount(inverse, weights=centered * centered, minlength=n_sections) if n_sections else np.zeros(0)
    valid_sections = (counts >= IC_MIN_MEMBERS) & (sst > VAR_FLOOR)
    return {
        "hours": unique, "section_index": inverse, "counts": counts, "mean_t": mean_t, "sst": sst,
        "valid_rows": valid_rows, "valid_sections": valid_sections, "target_star": target_star,
        "n_sections": n_sections, "n_degenerate": int((~valid_sections).sum()) if n_sections else 0,
        "n_valid_sections": int(valid_sections.sum()) if n_sections else 0,
    }


def numpy_ic_loss(pred_return: np.ndarray, prep: dict[str, Any], *, eps: float = IC_EPS) -> dict[str, Any]:
    """一段样本上的 I：各有效截面的 ``1 − PearsonCorr(预测收益, target_star)`` 等权均值（NumPy 版，验证段用）。"""
    pred = np.asarray(pred_return, dtype=np.float64)
    if pred.shape != prep["target_star"].shape:
        raise ValueError("numpy_ic_loss：预测与截面登记的形状必须一致")
    valid_rows, inverse = prep["valid_rows"], prep["section_index"]
    n_sections = int(prep["n_sections"])
    mean_t, sst, valid_sections = prep["mean_t"], prep["sst"], prep["valid_sections"]
    if n_sections == 0 or not valid_sections.any():
        return {"loss": None, "mean_rho": None, "n_sections": n_sections, "n_valid_sections": 0, "n_degenerate": int(prep["n_degenerate"])}
    rows = valid_rows & np.isfinite(pred)
    sec = inverse[rows]
    value = pred[rows]
    sums = np.bincount(sec, weights=value, minlength=n_sections)
    counts_here = np.bincount(sec, minlength=n_sections).astype(np.float64)
    mean_p = np.where(counts_here > 0.0, sums / np.maximum(counts_here, 1.0), 0.0)
    cp = value - mean_p[sec]
    ct = prep["target_star"][rows] - mean_t[sec]
    s_p2 = np.bincount(sec, weights=cp * cp, minlength=n_sections)
    s_pt = np.bincount(sec, weights=cp * ct, minlength=n_sections)
    rho = s_pt / (np.sqrt(s_p2 + eps) * np.sqrt(sst + eps))
    sel = valid_sections & (counts_here > 0.0)
    if not sel.any():
        return {"loss": None, "mean_rho": None, "n_sections": n_sections, "n_valid_sections": 0, "n_degenerate": int(prep["n_degenerate"])}
    return {
        "loss": float(np.mean(1.0 - rho[sel])), "mean_rho": float(np.mean(rho[sel])), "n_sections": n_sections,
        "n_valid_sections": int(sel.sum()), "n_degenerate": int(n_sections - sel.sum()),
    }


def smooth_l1_elementwise(pred: np.ndarray, target: np.ndarray, beta: float) -> np.ndarray:
    """PyTorch ``F.smooth_l1_loss(..., beta, reduction="none")`` 的同一算式（NumPy 版）。"""
    error = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    return np.where(error < beta, 0.5 * error * error / beta, error - 0.5 * beta)


def numpy_weighted_smooth_l1(pred: np.ndarray, target: np.ndarray, weights: np.ndarray, beta: float) -> float:
    """加权主头 SmoothL1（V 的验证段损失）：逐样本元素损失 × 权重后取均值。"""
    return float(np.mean(smooth_l1_elementwise(pred, target, beta) * np.asarray(weights, dtype=np.float64)))


def sections_to_torch(prep: dict[str, Any], device: str) -> dict[str, Any]:
    """把 :func:`prepare_sections` 的静态数组转换成设备张量（一次性；不消耗随机数）。"""
    import torch

    return {
        "target_star": torch.tensor(prep["target_star"], dtype=torch.float64, device=device),
        "section_index": torch.tensor(prep["section_index"], dtype=torch.long, device=device),
        "counts": torch.tensor(prep["counts"], dtype=torch.float64, device=device),
        "mean_t": torch.tensor(prep["mean_t"], dtype=torch.float64, device=device),
        "sst": torch.tensor(prep["sst"], dtype=torch.float64, device=device),
        "valid_rows": torch.tensor(prep["valid_rows"], dtype=torch.bool, device=device),
        "valid_sections": torch.tensor(prep["valid_sections"], dtype=torch.bool, device=device),
        "n_valid_sections": int(prep["n_valid_sections"]),
        "n_sections": int(prep["n_sections"]),
        "n_degenerate": int(prep["n_degenerate"]),
    }


def torch_ic_loss(pred_return: Any, tensors: dict[str, Any], *, eps: float = IC_EPS) -> Any:
    """可导的截面 Pearson IC 损失（训练用）：``mean_{有效截面}(1 − ρ_t)``，无有效截面时返回 0（仍挂在计算图上）。"""
    import torch

    if tensors["n_valid_sections"] == 0:
        return pred_return.sum() * 0.0
    sec, counts, mean_t, sst = tensors["section_index"], tensors["counts"], tensors["mean_t"], tensors["sst"]
    rows = tensors["valid_rows"]
    n_sections = int(counts.numel())
    zero = torch.zeros(n_sections, dtype=torch.float64, device=pred_return.device)
    mean_p = zero.index_add(0, sec, torch.where(rows, pred_return, torch.zeros_like(pred_return))) / counts.clamp_min(1.0)
    cp = pred_return - mean_p[sec]
    ct = tensors["target_star"] - mean_t[sec]
    s_p2 = zero.index_add(0, sec, torch.where(rows, cp * cp, torch.zeros_like(cp)))
    s_pt = zero.index_add(0, sec, torch.where(rows, cp * ct, torch.zeros_like(cp)))
    denom = torch.sqrt(s_p2 + eps) * torch.sqrt(sst + eps)
    rho = s_pt / denom.where(denom > 0.0, torch.ones_like(denom))
    sel = tensors["valid_sections"]
    return (1.0 - rho[sel]).mean()


__all__ = [
    "CsLossParams", "IC_EPS", "IC_MIN_MEMBERS", "LAMBDA_IC_VALUES", "RULE_TEXT", "SIGMA_MAX", "SIGMA_MIN", "VAL_SELECT_IC_COEF", "VAR_FLOOR",
    "VOL_INV_SIGMA", "VOL_MODES", "VOL_NONE", "clip_sigma", "numpy_ic_loss", "numpy_weighted_smooth_l1", "prepare_sections",
    "section_weights", "sections_to_torch", "smooth_l1_elementwise", "torch_ic_loss",
]
