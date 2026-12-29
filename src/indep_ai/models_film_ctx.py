"""【独立 AI 线 · 阶段三十 Track 3】体制内化 FiLM × 跨币种截面上下文 MLP ``mlp_film_ctx``（docs/PHASE30_REGISTER.md 第 3.6 节 / 口径 K30-12）。

清偿研究纲领 v3.0 的 Debt-1（体制条件化）与 Debt-2（跨币种截面上下文）的前哨：在 ``M0`` 骨架（``mlp_multitask``：28 → 96 → 64，5 个线性头）
上加两个**全零初始化**的新增部件，参数量恰 **10,501 = 9,637 + 96 + 768**（:func:`film_ctx_param_count`；构网后强断言）：

* **跨币种截面上下文残差（Debt-2）**：``h1 = GELU(LN1(fc1(x)))`` 之后，在同一个决策时点的截面 ``s`` 内算 ``mu_s = section_mean(h1, s)``
  （``index_add_`` 实现），输出 ``h1 = Dropout(h1 + tanh(cs_alpha) * (h1 − mu_s))``；``cs_alpha`` 形状 ``[96]``、全零初始化；
* **FiLM 体制条件调制（Debt-1）**：``h2 = GELU(LN2(fc2(h1)))`` 之后，``gamma, beta = Linear(5 → 128)(c_t).chunk(2)``（权重与偏置全零），
  输出 ``h2 = Dropout((1 + 0.5 · tanh(gamma)) · h2 + 0.5 · tanh(beta))``——幅值有界 ``[0.5×, 1.5×]`` / ``±0.5``；
* **5 维纯内生因果市场上下文** ``c_t``（零新增外部数据；:func:`raw_section_context`）：同一决策时点全部有效合约上，原始未标准化
  ``ret_24h`` / ``ret_168h`` 的均值、``vol_24h`` 均值 ÷ (``vol_168h`` 均值 + 1e-8)、``ret_24h > 0`` 的占比、``ret_24h`` 的总体标准差；
  折内标准化只用拟合段（每行等权）、截断 ``±5``、NaN 置 0（:func:`fit_standardization` / :func:`standardize_context`）。

零初始化的两个新增部件不消耗随机数流（``torch.random.fork_rng``），主干与输出头直接取 ``models_mlp.build_mlp`` 构造的同一组模块：
同一种子下 ``MlpFilmCtx`` 的初始权重、第一轮起的 Dropout 掩码与 ``M0`` 逐位相同，初始化时 ``eval`` 模式的输出与 ``MlpMultitask(x)``
逐元素相同（两个 tanh 都恰为 0）。

输出只依赖本行特征、同一截面全部行的特征与本截面的 ``c_t``：截面内行乱序、截面的批切法都不改变任何一行的输出（一个截面永不拆开）。
严格因果：截面与 ``c_t`` 都只用同一决策时点已知的原始特征，标准化统计量只用拟合段。

``torch`` 只在构网与预测的函数里惰性导入：没装 ``indep_ai`` extra 时导入本模块与 :func:`film_ctx_param_count` 照常可用。
"""
from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np

from .dataset import TABLE_FEATURES
from .models_mlp import MLP_MULTITASK, AUX_NAMES, N_INPUT, MlpParams, build_mlp, param_count, trainable_params

MLP_FILM_CTX = "mlp_film_ctx"
N_HEADS_OUT = 1 + len(AUX_NAMES)  # 输出头的列数：主头 + 4 个辅助头（与 M0 相同）
CTX_DIM = 5
CTX_NAMES: tuple[str, ...] = ("mkt_ret_24h_mean", "mkt_ret_168h_mean", "mkt_vol_ratio", "mkt_breadth_24h", "mkt_cs_disp_24h")
CTX_COLUMNS: tuple[str, ...] = ("ret_24h", "ret_168h", "vol_24h", "vol_168h")  # 原始未标准化的表格列（TABLE_FEATURES）
CTX_CLIP = 5.0  # 标准化后的截断
VOL_RATIO_EPS = 1e-8
MOD_SCALE = 0.5  # FiLM：(1 + 0.5 · tanh(gamma)) · h2 + 0.5 · tanh(beta)
PREDICT_SECTIONS = 4096  # 预测时一次前向的截面数上限（一个截面永不拆开）
HIGH_VOL_RATIO = 1.0  # 诊断分组：原始 mkt_vol_ratio ≥ 1.0 记「高波动突变」（口径 K30-12）
BREADTH_HIGH, BREADTH_LOW = 0.7, 0.3  # 诊断分组：广度 > 0.7 / < 0.3


def film_ctx_param_count(in_features: int = N_INPUT, params: MlpParams | None = None) -> int:
    """可训练参数量的闭式：``M0``（``mlp_multitask``）+ ``cs_alpha[hidden1]`` + FiLM ``Linear(5 → 2 · hidden2)``。"""
    p = params or MlpParams()
    return param_count(MLP_MULTITASK, in_features, p) + p.hidden1 + (CTX_DIM * 2 * p.hidden2 + 2 * p.hidden2)


def context_columns(names: Sequence[str] | None) -> tuple[int, ...]:
    """四个原始列在表格特征里的下标：``names`` 为 None 时按 :data:`TABLE_FEATURES`；给出时必须恰好包含这四列（列名对不上即报错）。"""
    labels = list(names) if names is not None else list(TABLE_FEATURES)
    missing = [name for name in CTX_COLUMNS if name not in labels]
    if missing:
        raise ValueError(f"mlp_film_ctx 需要原始表格列 {CTX_COLUMNS}，给定的特征名里缺 {missing}")
    return tuple(labels.index(name) for name in CTX_COLUMNS)


def raw_section_context(tab: np.ndarray, hour_idx: np.ndarray, columns: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """每个决策时点（截面）的 5 维**原始**市场上下文。

    返回 ``(每行的截面号 [n]（按时刻升序、从 0 起）, 每个截面的上下文 [S, 5])``。五个量只在截面内四个原始列都有限的行上计算；
    截面里一个有效行都没有时五维全 NaN（标准化后置 0）；只有一个有效行时离散度记 0.0（总体标准差）。"""
    hours = np.asarray(hour_idx, dtype=np.int64)
    if hours.ndim != 1 or hours.size != int(tab.shape[0]):
        raise ValueError(f"hour_idx 的个数 {hours.size} 与表格行数 {int(tab.shape[0])} 不一致")
    sections = np.unique(hours, return_inverse=True)[1].astype(np.int64)
    n_sections = int(sections.max()) + 1 if hours.size else 0
    ret24, ret168, vol24, vol168 = (np.asarray(tab[:, int(column)], dtype=np.float64) for column in columns)
    ok = np.isfinite(ret24) & np.isfinite(ret168) & np.isfinite(vol24) & np.isfinite(vol168)
    count = np.bincount(sections[ok], minlength=n_sections).astype(np.float64)
    denom = np.where(count > 0.0, count, np.nan)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(sections[ok], weights=values[ok], minlength=n_sections) / denom

    mean24, mean168 = mean(ret24), mean(ret168)
    second = np.bincount(sections[ok], weights=ret24[ok] ** 2, minlength=n_sections) / denom
    breadth = np.bincount(sections[ok & (ret24 > 0.0)], minlength=n_sections) / denom
    ctx = np.column_stack([
        mean24, mean168, mean(vol24) / (mean(vol168) + VOL_RATIO_EPS), breadth, np.sqrt(np.maximum(second - mean24**2, 0.0)),
    ])
    ctx[~np.isfinite(ctx) & ~np.isnan(ctx)] = np.nan  # 0 / 0 之类的无效值一律记 NaN
    return sections, ctx


def fit_standardization(ctx_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """折内标准化的 ``(mean, std)``：逐维在拟合段全部行上估计（每行等权、只认有限值）；没有可估行或 std ≤ 0 时记 ``(0, 1)``。"""
    values = np.asarray(ctx_rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != CTX_DIM:
        raise ValueError(f"上下文必须是 [n, {CTX_DIM}]，得到 {values.shape}")
    mean, std = np.zeros(CTX_DIM), np.ones(CTX_DIM)
    for column in range(CTX_DIM):
        finite = values[np.isfinite(values[:, column]), column]
        if finite.size:
            mean[column] = float(finite.mean())
            spread = float(finite.std())
            std[column] = spread if spread > 0.0 else 1.0
    return mean, std


def standardize_context(ctx: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float = CTX_CLIP) -> np.ndarray:
    """z-score → NaN 置 0 → 截断 ``±clip``。"""
    z = (np.asarray(ctx, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)
    z = np.where(np.isfinite(z), z, 0.0)
    return np.clip(z, -clip, clip)


def section_ids(hour_idx: np.ndarray) -> np.ndarray:
    """每一行所在的截面号：同一个决策时点（``hour_idx`` 相同）的行是同一个截面；编号按时刻升序、从 0 起（``int64``）。"""
    return np.unique(np.asarray(hour_idx, dtype=np.int64), return_inverse=True)[1].astype(np.int64)


_CLASSES: dict[str, type] | None = None


def _classes() -> dict[str, type]:
    """惰性构建 ``{"model": MlpFilmCtx}``（首次调用时才导入 torch）。"""
    global _CLASSES
    if _CLASSES is None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class MlpFilmCtx(nn.Module):
            """``forward_rows(rows, sections, ctx)``：``rows`` ``[B, D]``、每行的截面号 ``sections`` ``[B]``（任意非负整数）、本行的上下文
            ``ctx`` ``[B, 5]``（同一截面的行取同一个 ``c_t``）→ ``[B, 5]``（原行序）。``return_modulation=True`` 时另返回 FiLM 调制前的
            ``(gamma, beta)``（各 ``[B, hidden2]``，只读诊断用）。"""

            def __init__(self, trunk: nn.Module, heads: nn.ModuleList, hidden1: int, params: MlpParams) -> None:
                super().__init__()
                self.trunk, self.heads = trunk, heads
                with torch.random.fork_rng(devices=[]):  # 零初始化的两个新增部件不消耗随机数流（口径 K30-12）
                    self.cs_alpha = nn.Parameter(torch.zeros(hidden1))
                    self.film = nn.Linear(CTX_DIM, 2 * params.hidden2)
                    nn.init.zeros_(self.film.weight)
                    nn.init.zeros_(self.film.bias)

            def forward_rows(self, rows: "torch.Tensor", sections: "torch.Tensor", ctx: "torch.Tensor", return_modulation: bool = False):
                unique, inverse = torch.unique(sections, return_inverse=True)
                counts = torch.bincount(inverse, minlength=int(unique.numel())).to(rows.dtype)
                h1 = F.gelu(self.trunk.norm1(self.trunk.fc1(rows)))
                total = torch.zeros((int(unique.numel()), h1.shape[1]), dtype=h1.dtype, device=h1.device).index_add_(0, inverse, h1)
                mu_s = total / counts.unsqueeze(1)
                h1 = self.trunk.drop(h1 + torch.tanh(self.cs_alpha) * (h1 - mu_s[inverse]))
                h2 = F.gelu(self.trunk.norm2(self.trunk.fc2(h1)))
                gamma, beta = self.film(ctx).chunk(2, dim=-1)
                h2 = self.trunk.drop((1.0 + MOD_SCALE * torch.tanh(gamma)) * h2 + MOD_SCALE * torch.tanh(beta))
                out = torch.cat([head(h2) for head in self.heads], dim=1)
                return (out, gamma, beta) if return_modulation else out

            def forward(self, rows: "torch.Tensor", sections: "torch.Tensor", ctx: "torch.Tensor", return_modulation: bool = False):
                return self.forward_rows(rows, sections, ctx, return_modulation=return_modulation)

        _CLASSES = {"model": MlpFilmCtx}
    return _CLASSES


def build_film_ctx(params: MlpParams, in_features: int = N_INPUT):
    """构造 ``mlp_film_ctx``：主干与输出头就是 ``models_mlp.build_mlp(mlp_multitask)`` 构造的那一组（同一种子逐位相同），再挂上零初始化的
    两个新增部件；实际可训练参数量与闭式不符即报错。"""
    if in_features != N_INPUT:
        raise ValueError(f"mlp_film_ctx 只定义在 {N_INPUT} 维表格特征上，得到 {in_features} 维")
    base = build_mlp(MLP_MULTITASK, params, in_features)
    model = _classes()["model"](base.trunk, base.heads, params.hidden1, params)
    n_params = trainable_params(model)
    if n_params != film_ctx_param_count(in_features, params):
        raise RuntimeError(f"mlp_film_ctx 的实际参数量 {n_params} 与闭式 {film_ctx_param_count(in_features, params)} 不一致")
    return model


def last_shared_layer(model) -> Any:
    """只读梯度诊断里的「共享层最后一层」（对应 ``M0`` 的 ``trunk.fc2``）。"""
    return model.trunk.fc2


def predict_sections(
    model, x: Any, sections: np.ndarray, ctx: Any, device: str, max_sections: int = PREDICT_SECTIONS
) -> np.ndarray:
    """``eval`` 模式、不带梯度地预测 ``[n, D]`` 的行（``x`` / ``ctx`` 已在 ``device`` 上）→ ``[n, 5]``（``float64`` numpy）。

    ``sections`` 是每一行的截面号（:func:`section_ids`），必须非降；一次前向至多 ``max_sections`` 个截面，截面边界上切批——
    一个截面永远不拆开，所以结果与批的切法无关。"""
    import torch

    sec = np.asarray(sections, dtype=np.int64)
    if sec.ndim != 1 or sec.size != int(x.shape[0]) or int(ctx.shape[0]) != int(x.shape[0]):
        raise ValueError("截面号的个数与行数不一致")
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
            out.append(model(x[start:stop], torch.from_numpy(sec[start:stop]).to(device), ctx[start:stop]).float().cpu().numpy())
            start = stop
    return np.concatenate(out).astype(np.float64) if out else np.zeros((0, N_HEADS_OUT), dtype=np.float64)


def modulation_groups(
    sections: np.ndarray, gamma: np.ndarray, beta: np.ndarray, raw_ctx: np.ndarray
) -> dict[str, Any]:
    """只读诊断（口径 K30-12）：每个截面先对 ``hidden2`` 维取均值得到 ``gamma_s`` / ``beta_s``（取 FiLM 实际的调制量 ``0.5 · tanh(·)``；
    ``c_t`` 跨币共享，同截面内逐行相同、同截面 std 恒为 0），组内报告截面均值与时序标准差（总体）。分组用**原始**上下文：
    高波动突变 ``mkt_vol_ratio ≥ 1.0`` / 低波动 ``< 1.0``、广度 ``> 0.7`` / ``< 0.3``。"""
    sec = np.asarray(sections, dtype=np.int64)
    n_sections = int(sec.max()) + 1 if sec.size else 0
    count = np.bincount(sec, minlength=n_sections).astype(np.float64)
    denom = np.where(count > 0.0, count, np.nan)

    def section_mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(sec, weights=np.asarray(values, dtype=np.float64).mean(axis=1), minlength=n_sections) / denom

    gamma_s, beta_s = section_mean(gamma), section_mean(beta)
    gamma = np.asarray(gamma, dtype=np.float64)
    first = np.zeros(n_sections, dtype=np.int64)
    first[sec[::-1]] = np.arange(sec.size)[::-1] if sec.size else []  # 每个截面第一行的下标
    within = float(np.abs(gamma - gamma[first][sec]).max()) if sec.size else 0.0  # 同截面逐行相对第一行的最大绝对偏差（c_t 跨币共享 → 恒为 0）
    vol, breadth = raw_ctx[:, 2], raw_ctx[:, 3]

    def group(mask: np.ndarray) -> dict[str, Any]:
        picked = mask & np.isfinite(gamma_s) & np.isfinite(beta_s)
        n = int(picked.sum())
        return {
            "n_sections": n,
            "gamma_mean": float(gamma_s[picked].mean()) if n else None, "gamma_time_std": float(gamma_s[picked].std()) if n else None,
            "beta_mean": float(beta_s[picked].mean()) if n else None, "beta_time_std": float(beta_s[picked].std()) if n else None,
            "cross_sectional_std": 0.0,
        }

    return {
        "n_sections": n_sections, "cs_within_section_abs_dev_max": within,
        "groups": {
            "vol_ratio_ge_1": group(np.isfinite(vol) & (vol >= HIGH_VOL_RATIO)), "vol_ratio_lt_1": group(np.isfinite(vol) & (vol < HIGH_VOL_RATIO)),
            "breadth_gt_0_7": group(np.isfinite(breadth) & (breadth > BREADTH_HIGH)), "breadth_lt_0_3": group(np.isfinite(breadth) & (breadth < BREADTH_LOW)),
            "all": group(np.ones(n_sections, dtype=bool)),
        },
    }


__all__ = [
    "MLP_FILM_CTX", "N_HEADS_OUT", "CTX_DIM", "CTX_NAMES", "CTX_COLUMNS", "CTX_CLIP", "VOL_RATIO_EPS", "MOD_SCALE", "PREDICT_SECTIONS",
    "film_ctx_param_count", "context_columns", "raw_section_context", "fit_standardization", "standardize_context", "section_ids",
    "build_film_ctx", "last_shared_layer", "predict_sections", "modulation_groups",
]
