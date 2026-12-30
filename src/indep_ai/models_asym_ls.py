"""【独立 AI 线 · 阶段三十二 Track 2】多空解耦 + 路径 / 终点双挤空头风险网络 ``mlp_asym_ls``（docs/PHASE32_REGISTER.md 口径 K32-4 / K32-5）。

网络（``d = 28, h1 = 96, hb = 48, n_aux = 4, dropout = 0.20``；构网后强断言可训练参数量恰 **13,015**）：

* 共享层 ``Linear(d, 96) → LayerNorm(96) → GELU → Dropout(0.20)`` → ``h_sh``；
* 多头分支 ``Linear(96, 48) → LayerNorm(48) → GELU → Dropout(0.20)`` → ``h_L`` → ``head_long: Linear(48, 1)`` = ``s_L``；
* 空头分支 ``Linear(96, 48) → LayerNorm(48) → GELU → Dropout(0.20)`` → ``h_S`` → ``head_short: Linear(48, 1)`` = ``s_S``、
  ``head_squeeze: Linear(48, 1)`` = 挤空对数几率 ``z_sq``（``p_sq = sigmoid(z_sq)``）；
* 方向主输出 ``ŷ_dir = s_L − s_S``（唯一净标量）；4 个辅助头 ``aux_heads: Linear(96, 4)`` 接在 ``concat(h_L, h_S)`` 上。

``forward`` 返回 ``[B, 6]``：第 0 列 ``ŷ_dir``、第 1 ~ 4 列辅助头（与 ``M0`` 同目标同序）、第 5 列 ``z_sq``。

标签与损失（全部只用 ``[t, t + 24h]``，零改 ``dataset.py``）：

* :func:`forward_mup_24h`：``mup_24h = max(high[t..t+23h]) / open[t] − 1``（24 根 K 线全部有效且 ``open[t] > 0``，否则 NaN——与
  ``dataset.forward_aux_labels`` 的 ``mdd_24h`` 逐行同有效规则）；
* :func:`squeeze_labels`：``e_sq = 1[(y_res_raw > +0.08) or (mup_24h > +0.12)]``，两者任一缺失记 NaN（只屏蔽 BCE 项）；
* :func:`asym_weights`：``w_asym = 1 + (right_weight − 1) · e_sq · 1[ŷ_dir.detach() < y_main]``（训练期挤空头只做多任务监督、不篡改 ``ŷ_dir``）；
* :func:`pos_weight`：``min(n_neg_fit / max(n_pos_fit, 1), cap)``，只在拟合段估计；
* 零重训评估期的两个因果门控（:func:`sqgate` / :func:`unif_short`）只用逐折登记的拟合段常数
  ``τ_fit,80 = Quantile_0.80(p_sq | fit)`` 与 ``c_fit = mean_{fit, ŷ_dir<0}(1 − κ · max(p_sq − τ, 0) / max(1 − τ, 1e-6))``（:func:`fit_constants`）。

``torch`` 只在构网函数里惰性导入。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .models_mlp import AUX_NAMES

MLP_ASYM_LS = "mlp_asym_ls"
N_INPUT = 28
HIDDEN_SHARED, HIDDEN_BRANCH = 96, 48
DROPOUT = 0.20
ENDPOINT_GT = 0.08  # 终点挤空：y_res_raw > +8%
PATH_MUP_GT = 0.12  # 盘中路径挤空：mup_24h > +12%
ASYM_RIGHT_WEIGHT = 1.5  # e_sq = 1 且 ŷ_dir < y_main 的样本主损失权重
SQUEEZE_LOSS_WEIGHT = 0.25
SQUEEZE_POS_WEIGHT_CAP = 10.0
GATE_KAPPA = 0.75
GATE_FIT_QUANTILE = 0.80
SQ_COL = 5  # forward 输出里挤空对数几率所在的列
RULE_TEXT = (
    "多空解耦 + 路径 / 终点双挤空头：共享 28→96 → 多头分支 96→48 与空头分支 96→48，ŷ_dir = s_L − s_S；head_squeeze 挂在空头分支隐表示上，"
    "标签 e_sq = 1[(y_res_raw > +0.08) or (max high[t..t+23h] / open[t] − 1 > +0.12)]；主损失 = mean((1 + 0.5·e_sq·1[ŷ_dir.detach() < y]) · SmoothL1)，"
    "另加 0.25 × 辅助头 + 0.25 × BCEWithLogits(z_sq, e_sq, pos_weight_fit)；评估期 M3 / CTRL 只用拟合段常数、零重训"
)


@dataclass(frozen=True)
class AsymLsParams:
    """阶段三十二 Track 2 的事前锁定常数（``model.params``；零搜索）。训练超参与 ``M0`` 同值；损失 / 门控常数照录规格书 4.2 ~ 4.3 节。"""

    hidden_shared: int = HIDDEN_SHARED
    hidden_branch: int = HIDDEN_BRANCH
    dropout: float = DROPOUT
    lr: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 30
    patience: int = 6
    grad_clip: float = 1.0
    smooth_l1_beta: float = 1.0
    aux_weight: float = 0.25
    device: str = "auto"
    asym_right_weight: float = ASYM_RIGHT_WEIGHT
    squeeze_loss_weight: float = SQUEEZE_LOSS_WEIGHT
    squeeze_pos_weight_cap: float = SQUEEZE_POS_WEIGHT_CAP
    endpoint_gt: float = ENDPOINT_GT
    path_mup_gt: float = PATH_MUP_GT
    gate_kappa: float = GATE_KAPPA
    gate_fit_quantile: float = GATE_FIT_QUANTILE

    def __post_init__(self) -> None:
        if self.hidden_shared < 1 or self.hidden_branch < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("hidden_shared / hidden_branch / max_epochs / patience 必须 >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 内")
        if self.lr <= 0.0 or self.weight_decay < 0.0 or self.grad_clip <= 0.0 or self.smooth_l1_beta <= 0.0 or self.aux_weight <= 0.0:
            raise ValueError("lr / grad_clip / smooth_l1_beta / aux_weight 必须 > 0，weight_decay 必须 >= 0")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device 只能是 auto / cpu / cuda")
        if not (self.asym_right_weight >= 1.0 and self.squeeze_loss_weight >= 0.0 and self.squeeze_pos_weight_cap >= 1.0):
            raise ValueError("asym_right_weight 必须 >= 1，squeeze_loss_weight 必须 >= 0，squeeze_pos_weight_cap 必须 >= 1")
        if not (self.endpoint_gt > 0.0 and self.path_mup_gt > 0.0):
            raise ValueError("endpoint_gt / path_mup_gt 必须 > 0（挤空事件是大幅上涨）")
        if not (0.0 <= self.gate_kappa <= 1.0 and 0.0 <= self.gate_fit_quantile < 1.0):
            raise ValueError("gate_kappa 必须在 [0, 1] 内，gate_fit_quantile 必须在 [0, 1) 内")


def param_count(in_features: int = N_INPUT, params: AsymLsParams | None = None) -> int:
    """可训练参数量的闭式（规格书 4.2 节）：``(d·h1 + 3·h1) + (h1·hb + 3·hb + (hb + 1)) + (h1·hb + 3·hb + 2(hb + 1)) + n_aux·(2·hb + 1)``；
    默认 ``(28, 96, 48, 4)`` = 2,976 + 4,801 + 4,850 + 388 = **13,015**。"""
    p = params or AsymLsParams()
    shared = in_features * p.hidden_shared + 3 * p.hidden_shared  # Linear(d, h1) + LayerNorm(h1)
    long_branch = p.hidden_shared * p.hidden_branch + 3 * p.hidden_branch + (p.hidden_branch + 1)  # + head_long
    short_branch = p.hidden_shared * p.hidden_branch + 3 * p.hidden_branch + 2 * (p.hidden_branch + 1)  # + head_short + head_squeeze
    aux = len(AUX_NAMES) * (2 * p.hidden_branch + 1)  # aux_heads: Linear(2·hb, 4)
    return int(shared + long_branch + short_branch + aux)


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构建 ``MlpAsymLs``（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class MlpAsymLs(nn.Module):
            def __init__(self, in_features: int, hidden_shared: int, hidden_branch: int, dropout: float) -> None:
                super().__init__()
                self.shared_fc = nn.Linear(in_features, hidden_shared)
                self.shared_norm = nn.LayerNorm(hidden_shared)
                self.long_fc = nn.Linear(hidden_shared, hidden_branch)
                self.long_norm = nn.LayerNorm(hidden_branch)
                self.short_fc = nn.Linear(hidden_shared, hidden_branch)
                self.short_norm = nn.LayerNorm(hidden_branch)
                self.head_long = nn.Linear(hidden_branch, 1)
                self.head_short = nn.Linear(hidden_branch, 1)
                self.head_squeeze = nn.Linear(hidden_branch, 1)
                self.aux_heads = nn.Linear(2 * hidden_branch, len(AUX_NAMES))
                self.drop = nn.Dropout(dropout)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                h_shared = self.drop(F.gelu(self.shared_norm(self.shared_fc(x))))
                h_long = self.drop(F.gelu(self.long_norm(self.long_fc(h_shared))))
                h_short = self.drop(F.gelu(self.short_norm(self.short_fc(h_shared))))
                direction = self.head_long(h_long) - self.head_short(h_short)  # ŷ_dir = s_L − s_S（唯一净标量）
                aux = self.aux_heads(torch.cat([h_long, h_short], dim=1))
                return torch.cat([direction, aux, self.head_squeeze(h_short)], dim=1)  # [B, 6]

        _CLASSES = {"asym": MlpAsymLs}
    return _CLASSES


def build_asym_ls(params: AsymLsParams, in_features: int = N_INPUT):
    """构网并强断言实际可训练参数量与闭式相等（恰 13,015）；``torch`` 在这里才惰性导入。"""
    from .models_mlp import trainable_params

    model = _classes()["asym"](in_features, params.hidden_shared, params.hidden_branch, params.dropout)
    n_params = trainable_params(model)
    if n_params != param_count(in_features, params):
        raise RuntimeError(f"mlp_asym_ls 的实际参数量 {n_params} 与闭式 {param_count(in_features, params)} 不一致")
    return model


def forward_mup_24h(dense: Any, sym: np.ndarray, hour: np.ndarray, window: int = 24) -> np.ndarray:
    """未来 24H 盘中最大上行幅度 ``max(high[t..t+23h]) / open[t] − 1``（规格书 4.3 节；与 ``mdd_24h`` 逐行同有效规则：``[t, t+23h]`` 全部 24 根 K 线
    有效且 ``open[t] > 0``，否则 NaN；越出面板同样 NaN）。"""
    sym, hour = np.asarray(sym), np.asarray(hour)
    n = sym.size
    if n == 0:
        return np.array([], dtype=np.float64)
    n_hours = dense.n_hours
    high_stack = np.full((n, window), np.nan, dtype=np.float64)
    open_t = np.full(n, np.nan, dtype=np.float64)
    ok_t = (hour < n_hours) & dense.valid[sym, np.where(hour < n_hours, hour, 0)]
    open_t[ok_t] = dense.open[sym[ok_t], hour[ok_t]]
    all_ok = np.ones(n, dtype=bool)
    for k in range(window):
        h = hour + k
        inside = h < n_hours
        ok = inside & dense.valid[sym, np.where(inside, h, 0)]
        all_ok &= ok
        high_stack[:, k] = np.where(ok, dense.high[sym, np.where(inside, h, 0)], np.nan)
    with np.errstate(invalid="ignore"):
        return np.where(all_ok & ok_t, np.nanmax(high_stack, axis=1) / open_t - 1.0, np.nan)


def squeeze_labels(y_res_raw: np.ndarray, mup_24h: np.ndarray, *, endpoint_gt: float = ENDPOINT_GT, path_mup_gt: float = PATH_MUP_GT) -> np.ndarray:
    """联合挤空事件标签 ``e_sq = 1[(y_res_raw > endpoint_gt) or (mup_24h > path_mup_gt)]``；任一输入缺失记 NaN（训练只屏蔽 BCE 项）。"""
    y, m = np.asarray(y_res_raw, dtype=np.float64), np.asarray(mup_24h, dtype=np.float64)
    both = np.isfinite(y) & np.isfinite(m)
    return np.where(both, ((y > endpoint_gt) | (m > path_mup_gt)).astype(np.float64), np.nan)


def pos_weight(e_sq_fit: np.ndarray, cap: float = SQUEEZE_POS_WEIGHT_CAP) -> tuple[float, int, int]:
    """拟合段的 ``pos_weight = min(n_neg / max(n_pos, 1), cap)``（只数标签有效的样本）；返回 ``(pos_weight, n_pos, n_neg)``。"""
    values = np.asarray(e_sq_fit, dtype=np.float64)
    valid = np.isfinite(values)
    n_pos, n_neg = int((values[valid] == 1.0).sum()), int((values[valid] == 0.0).sum())
    return float(min(n_neg / max(n_pos, 1), cap)), n_pos, n_neg


def sqgate(y_dir: Any, p_sq: Any, tau: float, kappa: float = GATE_KAPPA) -> np.ndarray:
    """``M3`` 的空头挤空门控（规格书 4.3 节）：``ŷ_M3 = ŷ + ReLU(−ŷ) · κ · max(p_sq − τ, 0) / max(1 − τ, 1e-6)``——只削弱空头、绝不翻正、
    多头不变。"""
    y, p = np.asarray(y_dir, dtype=np.float64), np.asarray(p_sq, dtype=np.float64)
    return y + np.maximum(-y, 0.0) * kappa * np.maximum(p - tau, 0.0) / max(1.0 - tau, 1e-6)


def unif_short(y_dir: Any, c_fit: float) -> np.ndarray:
    """``CTRL`` 的等空头敞口统一减空对照：``ŷ ≥ 0`` 不变、``ŷ < 0`` 乘 ``c_fit``。"""
    y = np.asarray(y_dir, dtype=np.float64)
    return np.where(y >= 0.0, y, c_fit * y)


def fit_constants(y_dir_fit: Any, p_sq_fit: Any, *, quantile: float = GATE_FIT_QUANTILE, kappa: float = GATE_KAPPA) -> dict[str, float]:
    """只用拟合段估计的两个因果常数：``tau_fit_80 = Quantile_quantile(p_sq | fit)`` 与
    ``c_fit = mean_{fit, ŷ_dir < 0}(1 − κ · max(p_sq − τ, 0) / max(1 − τ, 1e-6))``（``M3`` 在拟合段空头侧的平均缩放因子）。
    拟合段没有任何有效 ``p_sq`` 时 ``τ = 1``（门控恒不触发），没有任何空头样本时 ``c_fit = 1``。"""
    y, p = np.asarray(y_dir_fit, dtype=np.float64), np.asarray(p_sq_fit, dtype=np.float64)
    valid = np.isfinite(p)
    tau = float(np.quantile(p[valid], quantile)) if valid.any() else 1.0
    short = valid & np.isfinite(y) & (y < 0.0)
    if short.any():
        factor = 1.0 - kappa * np.maximum(p[short] - tau, 0.0) / max(1.0 - tau, 1e-6)
        c_fit = float(factor.mean())
    else:
        c_fit = 1.0
    return {"tau_fit": tau, "c_fit": c_fit, "n_short_fit": int(short.sum()), "n_valid_p_sq_fit": int(valid.sum())}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank-sum 口径的 AUROC（ties 记 0.5）；只数标签有效的样本，正例或负例为空时 None。"""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(y)
    s, y = s[valid], y[valid]
    pos, neg = y == 1.0, y == 0.0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    k = 0
    while k < s.size:  # 平均秩（并列取平均）
        j = k
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[k]:
            j += 1
        ranks[order[k : j + 1]] = 0.5 * (k + j) + 1.0
        k = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier(scores: np.ndarray, labels: np.ndarray) -> float | None:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(y)
    return float(np.mean((s[valid] - y[valid]) ** 2)) if valid.any() else None


__all__ = [
    "MLP_ASYM_LS", "N_INPUT", "HIDDEN_SHARED", "HIDDEN_BRANCH", "DROPOUT", "ENDPOINT_GT", "PATH_MUP_GT", "ASYM_RIGHT_WEIGHT",
    "SQUEEZE_LOSS_WEIGHT", "SQUEEZE_POS_WEIGHT_CAP", "GATE_KAPPA", "GATE_FIT_QUANTILE", "SQ_COL", "RULE_TEXT", "AsymLsParams", "param_count",
    "build_asym_ls", "forward_mup_24h", "squeeze_labels", "pos_weight", "sqgate", "unif_short", "fit_constants", "auroc", "brier",
]
