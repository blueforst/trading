"""【分支二 · AI Meta-Labeling / 体制识别】因果前向 2 态对角高斯 HMM（纯 NumPy，零额外依赖）。

规格：docs/PHASE4_STAGE2_SPEC.md 3.3。观测序列取在 BTC 的 4H 柱上，3 维观测向量
``x_t = [log_ret_t, ATR_14,t / C_t, er_20,t]``。本模块只负责“给一串观测，拟合模型并做前向过滤”，
观测怎么来、训练窗怎么切由 :mod:`src.meta_ai.features` 与 :mod:`src.meta_ai.train` 决定。

防泄露约定
----------
1. **标准化**：各维的均值 / 样本标准差只在训练窗的观测上估计（:func:`standardizer`），之后冻结，测试期照用；
2. **EM 参数估计**（:func:`fit_hmm`，Baum-Welch）：只在给进来的训练窗观测上做，最多 ``max_iter`` 轮，固定种子初始化；
3. **标签语义锁定**（防 label switching）：拟合完按两个状态内 ``er_20`` 均值升序重排，**0 号状态恒为 chop（低效率震荡）**，
   1 号状态恒为 trend（高效率趋势）；
4. **测试期只做 Forward-Only 过滤**（:func:`forward_filter`）：逐步递推
   ``alpha_t(k) ∝ N(x_t | mu_k, Sigma_k) * sum_j alpha_{t-1}(j) A_jk``（每步归一化），输出 ``alpha_t(0)`` 即
   ``hmm_chop_prob``。本模块**没有实现也不调用** Viterbi 或前向-后向平滑：``alpha_t`` 只依赖 ``x_1..x_t``。
   递推的起点取转移矩阵的平稳分布；观测缺失（NaN）的那一步只做预测、不做更新，状态分布照常向后传递。

``fit_hmm`` 内部的 Baum-Welch 需要在训练窗里做前向-后向，那是参数估计，不产生任何供测试期使用的平滑概率。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ER_DIMENSION = 2  # 观测向量 [log_ret, ATR / C, er_20] 里 er_20 的下标：状态编号按它排序
CHOP, TREND = 0, 1


@dataclass(frozen=True)
class HmmParams:
    n_states: int = 2
    max_iter: int = 50
    tol: float = 1e-6  # 对数似然的提升小于它就提前停止
    seed: int = 42
    var_floor: float = 1e-6  # 方差下限，防止某个状态塌缩到一个点上

    def __post_init__(self) -> None:
        if self.n_states != 2:
            raise ValueError("规格书锁定 n_states = 2（chop / trend）")
        if self.max_iter < 1:
            raise ValueError("max_iter 必须 >= 1")
        if self.tol <= 0:
            raise ValueError("tol 必须 > 0")
        if self.var_floor <= 0:
            raise ValueError("var_floor 必须 > 0")


@dataclass(frozen=True)
class GaussianHmm:
    """对角协方差高斯 HMM（均值与方差在标准化后的空间里），状态 0 = chop、状态 1 = trend。"""

    means: np.ndarray  # [K, D]
    variances: np.ndarray  # [K, D]
    transition: np.ndarray  # [K, K]，transition[i, j] = P(state_{t+1} = j | state_t = i)
    initial: np.ndarray  # [K]，EM 估计出的初始分布
    center: np.ndarray  # [D]，训练窗各维的均值
    scale: np.ndarray  # [D]，训练窗各维的样本标准差（为 0 的维记 1.0）
    n_iter: int  # 实际跑的 EM 轮数
    converged: bool  # 是否在 max_iter 之前收敛
    log_likelihood: float  # 收敛那一轮在训练观测上的对数似然
    n_obs: int  # 参与估计的观测数

    def state_mean(self, state: int, dimension: int) -> float:
        """某个状态在某一维上的均值（换回原始量纲）。"""
        return float(self.means[state, dimension] * self.scale[dimension] + self.center[dimension])


def standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """训练窗观测各维的均值与样本标准差（ddof=1）；标准差为 0 的维记 1.0。``x`` 里必须没有缺失行。"""
    values = np.asarray(x, dtype=float)
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    return center, np.where(scale > 0.0, scale, 1.0)


def _log_gaussian(z: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """标准化观测 ``z`` 在各状态对角高斯下的对数密度，``[N, K]``。"""
    diff = z[:, None, :] - means[None, :, :]
    return (-0.5 * (np.log(2.0 * math.pi * variances[None, :, :]) + diff * diff / variances[None, :, :])).sum(axis=2)


def log_emissions(x: np.ndarray, hmm: GaussianHmm) -> np.ndarray:
    """``log N(x_t | mu_k, Sigma_k)``，``[N, K]``；输入是原始量纲的观测，内部用冻结的均值 / 标准差标准化。"""
    return _log_gaussian((np.asarray(x, dtype=float) - hmm.center) / hmm.scale, hmm.means, hmm.variances)


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """转移矩阵的平稳分布（左特征向量，特征值 1）；矩阵退化、解不出合法概率分布时退回均匀分布。"""
    matrix = np.asarray(transition, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(matrix.T)
    index = int(np.argmin(np.abs(eigenvalues - 1.0)))
    vector = np.real(eigenvectors[:, index])
    total = float(vector.sum())
    uniform = np.full(matrix.shape[0], 1.0 / matrix.shape[0])
    if abs(eigenvalues[index] - 1.0) > 1e-8 or not np.isfinite(vector).all() or abs(total) < 1e-12:
        return uniform
    vector = vector / total  # 特征向量的整体符号是任意的：按和归一化后必须是非负的概率分布
    return vector if (vector >= 0.0).all() else uniform


def forward_filter(x: np.ndarray, hmm: GaussianHmm, start: np.ndarray | None = None) -> np.ndarray:
    """严格 Forward-Only 前向递推，返回逐步的过滤分布 ``alpha``，``[N, K]``（每行和为 1）。

    ``alpha_t`` 只用到 ``x_t`` 与 ``alpha_{t-1}``：``alpha_t ∝ emission_t * (alpha_{t-1} @ A)``。起点 ``start``
    缺省取平稳分布；观测缺失（NaN）的那一步没有发射概率，只做一步预测 ``alpha_{t-1} @ A``。
    每一步都归一化后再往下递推；发射概率按每步的最大状态缩放（只差一个归一化常数），不会下溢 / 上溢。
    """
    values = np.asarray(x, dtype=float)
    n, k = values.shape[0], hmm.transition.shape[0]
    alpha = np.empty((n, k))
    state = stationary_distribution(hmm.transition) if start is None else np.asarray(start, dtype=float) / np.sum(start)
    complete = ~np.isnan(values).any(axis=1)
    slot = np.full(n, -1)
    slot[complete] = np.arange(int(complete.sum()))
    if complete.any():
        log_b = log_emissions(values[complete], hmm)
        emissions = np.exp(log_b - log_b.max(axis=1, keepdims=True))  # [N_complete, K]，每行最大值为 1
    else:
        emissions = np.empty((0, k))
    for t in range(n):
        state = state @ hmm.transition  # 预测：与 x_t 无关
        if slot[t] >= 0:
            state = state * emissions[slot[t]]  # 更新：只用 x_t
        alpha[t] = state / state.sum()
        state = alpha[t]
    return alpha


def chop_probability(x: np.ndarray, hmm: GaussianHmm, start: np.ndarray | None = None) -> np.ndarray:
    """``hmm_chop_prob_t = P(State_t = chop | x_1..x_t)``，即前向过滤分布的 0 号分量。"""
    return forward_filter(x, hmm, start)[:, CHOP]


def _em_step(
    z: np.ndarray, means: np.ndarray, variances: np.ndarray, transition: np.ndarray, initial: np.ndarray, var_floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """一轮 EM（Baum-Welch，带缩放）：E 步的前向-后向 + M 步。返回更新后的 ``(means, variances, transition, initial)``
    与**更新前**参数在 ``z`` 上的对数似然。``z`` 是标准化后的训练观测，没有缺失行。"""
    log_b = _log_gaussian(z, means, variances)
    offset = log_b.max(axis=1)
    emissions = np.exp(log_b - offset[:, None])  # 每步按最大值缩放，防下溢
    n, k = log_b.shape
    alpha, scales = np.empty((n, k)), np.empty(n)
    alpha[0] = initial * emissions[0]
    scales[0] = alpha[0].sum()
    alpha[0] /= scales[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ transition) * emissions[t]
        scales[t] = alpha[t].sum()
        alpha[t] /= scales[t]
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = (transition @ (emissions[t + 1] * beta[t + 1])) / scales[t + 1]
    log_likelihood = float(np.log(scales).sum() + offset.sum())
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    # xi_t(i, j) ∝ alpha_t(i) A_ij emission_{t+1}(j) beta_{t+1}(j)：逐步归一化等价于除以 scales[t+1]
    xi = alpha[:-1, :, None] * transition[None, :, :] * (emissions[1:] * beta[1:])[:, None, :]
    xi /= xi.sum(axis=(1, 2), keepdims=True)
    weight = gamma.sum(axis=0)
    new_means = (gamma.T @ z) / weight[:, None]
    new_variances = np.maximum((gamma.T @ (z * z)) / weight[:, None] - new_means * new_means, var_floor)
    new_transition = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
    return new_means, new_variances, new_transition, gamma[0], log_likelihood


def fit_hmm(x: np.ndarray, params: HmmParams = HmmParams()) -> GaussianHmm:
    """在一个训练窗的观测上做 EM（Baum-Welch，对角协方差），并锁定状态编号（0 = 低效率的 chop）。

    含缺失（NaN）的观测行不参与估计。初始化固定种子：随机取两条观测当初始均值、方差取全窗方差、
    转移矩阵 ``[[0.9, 0.1], [0.1, 0.9]]``、初始分布均匀。最多 ``params.max_iter`` 轮，对数似然提升
    小于 ``params.tol`` 时提前停止。
    """
    complete = np.asarray(x, dtype=float)
    complete = complete[~np.isnan(complete).any(axis=1)]
    k, n = params.n_states, complete.shape[0]
    if n < 2:
        raise ValueError("训练窗里至少要有 2 条完整观测才能拟合 HMM")
    center, scale = standardizer(complete)
    z = (complete - center) / scale
    rng = np.random.default_rng(params.seed)
    means = z[rng.choice(n, size=k, replace=False)].copy()
    variances = np.tile(z.var(axis=0), (k, 1)) + params.var_floor
    transition = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(transition, 0.9)
    initial = np.full(k, 1.0 / k)
    log_likelihood, converged, iterations = -math.inf, False, 0
    for iteration in range(1, params.max_iter + 1):
        iterations = iteration
        previous = log_likelihood
        means, variances, transition, initial, log_likelihood = _em_step(
            z, means, variances, transition, initial, params.var_floor
        )
        # log_likelihood 是“更新前”参数的似然：提升不足一轮 tol 即视为收敛，停止再更新
        converged = log_likelihood - previous < params.tol
        if converged:
            break
    order = np.argsort(means[:, ER_DIMENSION], kind="stable")  # 标签语义锁定：按状态内 er_20 均值升序 → 0 号是 chop
    return GaussianHmm(
        means=means[order], variances=variances[order], transition=transition[order][:, order], initial=initial[order],
        center=center, scale=scale, n_iter=iterations, converged=converged, log_likelihood=log_likelihood, n_obs=int(n),
    )


__all__ = [
    "CHOP", "ER_DIMENSION", "TREND", "GaussianHmm", "HmmParams", "chop_probability", "fit_hmm", "forward_filter", "log_emissions",
    "stationary_distribution", "standardizer",
]
