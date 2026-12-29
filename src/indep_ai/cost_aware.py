"""【独立 AI 线 · 阶段十六 Step 2】交易成本感知训练（docs/PHASE16_COST_AWARE_SPEC.md 第 3 节；第一批 ``C0-seq / C1 / C2-gross / C2``）。

在 ``M0`` 骨架（28 维 → 96 → 64，5 个头，9,637 参数）与 D0 规则上，把拟合段按 **20 个自然日** 切成时间块，按时间顺序逐块训练：

* **监督项**（``Lpred``）：保留全部 4H 五头监督样本——一块内的样本作为一个整批算主任务 SmoothL1 + ``aux_weight`` × 各辅助头
  （辅助头取块内有效标签的平均），与 :func:`src.indep_ai.models_mlp.fit_predict_mlp` 的损失逐项同一算式；
* **交易项**：只用块内每个 UTC 00 主决策（当月币池 + 已持有 / 未成交的合约）按 D0 规则做一次**精确**回放
  （:func:`src.indep_ai.backtester.run_backtest`，从上一块末的账户状态接着跑，账户状态跨块连续），得到实际的成交与逐小时账本：
  ``G = (已实现 + 未实现价格损益 + 资金费) / E``、``F = Σ(0.0008 × 成交名义) / E``、``R = G − F``（``E`` 是当日 0 点决策前的权益）；
* **反传**：精确回放不可导，梯度只经「决策驱动的成交数量」回传——每笔成交的目标权重对分数的导数用事前登记的光滑代理
  （:func:`surrogate_slope`：开仓 / 反手门槛与持仓维持门槛的 sigmoid 门、同向调仓死区的 sigmoid 门）在当前分数处线性化
  ``t(s) = t0 + c · (s − s0)``，所以当前分数处的可导账本与精确回放逐笔相同；退池、缺线强平等强制动作照常入账但截断决策梯度；
  每块结束后账户状态原样（不带梯度）交给下一块，每轮从同一初始状态起，验证 / 测试段从不接触训练末状态；
* **损失**：``g = G/0.01``、``f = F/0.01``（块内逐日平均）；``C0-seq = Lpred``、``C1 = Lpred + λ_f·f``、
  ``C2-gross = Lpred − λ_g·g``、``C2 = Lpred + λ_f·f − λ_g·g``——四场共用同一套切块、初始化、优化器与早停，只差两个系数；
  ``λ_f = 0`` 的 ``C2`` 与 ``C2-gross`` 在同一批数据、同一随机数下损失与梯度逐位相同；
* 一块一次优化器步：``loss = Lpred(块) + λ_f·f − λ_g·g``，梯度裁剪后 AdamW 一步；早停仍只看验证段主任务 Huber 损失（与 C0 相同）。

``torch`` 只在训练函数里惰性导入。全部常数来自 ``model.params.cost_aware``（缺省 None = 关闭，走阶段十五及以前的原代码路径）。

阶段二十（docs/PHASE20_REGISTER.md 第 2.2 节）：订单复核（``trading.order_risk_review`` / ``trading.order_review_conservative``）打开时交易项
同样可用——训练内每个时间块的精确回放用完整规则（含复核的压缩 / 撤销 / 必要减仓），账务恒等式照旧逐块断言；可导成交的数量锚定在复核后的
**最终指令权重**上，线性斜率乘「最终指令权重 / 状态机原始目标权重」这个常系数（把复核的压缩系数一并包括进来）；被撤销的新腿、压到 0 的
反手新腿、订单复核追加的 ``risk_reduce`` 必要减仓与其它强制动作只记账、不回传。``decision_stride_days > 1`` 与弱信号滤网仍只配纯监督路径。

阶段二十二 P1（docs/PHASE22_REGISTER.md 第 5 节）：``model.params.trade_phases``（缺省 None = 上面的单时点路径）把训练交易项改成
**六时点等权**——拟合段的 4H 决策样本按 UTC 小时分给各相位，每个相位维护自己的日频训练账本（自己的前序持仓、以该相位的决策小时为日界、
``1/E`` 的 ``E`` 取该相位决策小时之前那一刻的权益；相位 0 与单时点路径逐位相同），时间块与块边界的切法不变，最后一块的右端取全部相位里
最后一个主决策之后的第 23 小时；交易项 = ``Lpred + mean_h(λ_f·f_h − λ_g·g_h)``，一块仍只更新一次模型（梯度不放大六倍）。
``model.params.select_by_trade``（只配 ``trade_phases``）在同一条训练轨迹上并行保留另一份检查点：在已访问的轮次里取
「验证主任务 Huber + 同尺度六时点实际交易项」最小的轮次（平局取最早），验证段从空仓起、只用已有的验证窗、在 eval 模式下逐相位回放，
不改训练的随机数、模型模式与梯度；主检查点（Huber 选轮）与并行检查点的测试预测都返回（:class:`_CsFoldFit`）。
``trade_phases = [0]`` 的退化路径与单时点路径逐位相同。
"""

from __future__ import annotations

import bisect
import dataclasses
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl

from . import backtester as bt
from . import cs_loss as csl
from . import models_asym_ls as als
from . import models_multiscale as msm
from . import models_tcn_ca as tca
from . import train_schedule as ts
from .dataset import FoldFit, forward_aux_labels, forward_labels, residual_labels, seq_statistics, standardize_seq
from .models_mlp import AUX_NAMES, _aux_picks, _predict, _scale_target, _segment_curve
from .models_tcn import device_info, huber_loss, peak_rss_mb, pick_device
from .universe import DensePanel

RETURN_SCALE = 0.01  # g / f 的分母：把日度损益率换算成「1%」为单位
COST_VARIANTS: dict[
    str, tuple[float, float]
] = {  # 事前登记的四场：λ_f（费用项系数）、λ_g（税前盈亏项系数）
    "c0_seq": (0.0, 0.0),
    "c1_fee": (0.1, 0.0),
    "c2_gross": (0.0, 0.1),
    "c2_net": (0.1, 0.1),
}


@dataclass(frozen=True)
class CostAwareParams:
    """阶段十六交易成本感知训练的事前锁定常数（``model.params.cost_aware``；只配 ``model.kind: mlp_multitask``）。"""

    chunk_days: int = 20
    lambda_fee: float = 0.1  # λ_f
    lambda_gross: float = 0.1  # λ_g
    return_scale: float = RETURN_SCALE
    surrogate_tau: float = (
        0.0004  # 开仓 / 反手 / 持仓维持三道门槛 sigmoid 门的温度（分数单位）
    )
    surrogate_tau_deadband: float = 0.0075  # 同向调仓死区 sigmoid 门的温度（权重单位）

    def __post_init__(self) -> None:
        if self.chunk_days < 1:
            raise ValueError("cost_aware.chunk_days 必须 >= 1")
        if not (0.0 <= self.lambda_fee <= 1.0 and 0.0 <= self.lambda_gross <= 1.0):
            raise ValueError("cost_aware.lambda_fee / lambda_gross 必须在 [0, 1] 内")
        if (
            self.return_scale <= 0.0
            or self.surrogate_tau <= 0.0
            or self.surrogate_tau_deadband <= 0.0
        ):
            raise ValueError(
                "cost_aware.return_scale / surrogate_tau / surrogate_tau_deadband 必须 > 0"
            )

    @property
    def enabled(self) -> bool:
        return bool(self.lambda_fee or self.lambda_gross)


@dataclass(frozen=True)
class TradePhases:
    """阶段二十二 P1：训练交易项的决策相位（``model.params.trade_phases``）与并行选轮开关（``model.params.select_by_trade``）。

    ``hours`` 是互不相同的 UTC 小时（升序）；``(0,)`` 且不并行选轮 = 关闭（单时点路径，逐位不变）。"""

    hours: tuple[int, ...] = (0,)
    select_by_trade: bool = False

    def __post_init__(self) -> None:
        if not self.hours:
            raise ValueError("model.params.trade_phases 不能为空")
        if tuple(sorted(set(self.hours))) != tuple(self.hours) or any(
            isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour < 24 for hour in self.hours
        ):
            raise ValueError(f"model.params.trade_phases 必须是 0 ~ 23 互不相同的整数（升序），得到 {self.hours!r}")
        if not isinstance(self.select_by_trade, bool):
            raise ValueError(f"model.params.select_by_trade 只能是 true / false，得到 {self.select_by_trade!r}")

    @property
    def enabled(self) -> bool:
        return self.hours != (0,) or self.select_by_trade

    def declared(self) -> dict[str, Any]:
        """进入 model 段（指纹 / 快照 / 复用核对）的声明；只在开关打开时出现。"""
        return {"hours": [int(hour) for hour in self.hours], **({"select_by_trade": True} if self.select_by_trade else {})}


def parse_trade_phases(raw_params: Mapping[str, Any]) -> TradePhases | None:
    """``model.params.trade_phases`` / ``model.params.select_by_trade``：两个键都没有时返回 None（单时点路径）。

    ``trade_phases`` 必须是列表；``select_by_trade`` 只在显式声明 ``trade_phases`` 时才有意义。"""
    if "trade_phases" not in raw_params and "select_by_trade" not in raw_params:
        return None
    hours = raw_params.get("trade_phases")
    if hours is None:
        raise ValueError("model.params.select_by_trade 只配显式声明的 model.params.trade_phases")
    if not isinstance(hours, (list, tuple)):
        raise ValueError(f"model.params.trade_phases 必须是 UTC 小时的列表，得到 {hours!r}")
    return TradePhases(tuple(hours), raw_params.get("select_by_trade", False))


@dataclass(frozen=True)
class _CsFoldFit(FoldFit):
    """带并行选轮对照测试预测的 FoldFit（阶段十九 P1-B 的 cs_loss / 阶段二十二 P1 的 select_by_trade；结构仍是 FrozenInstanceError 的冻结 dataclass）。"""

    pred_test_alt: np.ndarray | None = None


@dataclass(frozen=True)
class _P32FoldFit(_CsFoldFit):
    """阶段三十二 Track 2 ``mlp_asym_ls`` 的 FoldFit：另带测试段每一行的挤空概率 ``sigmoid(z_sq)``（主检查点 / 并行检查点各一份，与 ``pred_test``
    同行序；零重训的 M3 / CTRL 门控与挤空头 AUROC 审计读它）。"""

    squeeze_prob: np.ndarray | None = None
    squeeze_prob_alt: np.ndarray | None = None


def weighted_smooth_l1(pred: Any, target: Any, weights: Any, beta: float) -> Any:
    """阶段三十 Track 2：按样本权重加权的 SmoothL1——``Σ(w × loss) / Σw``（逐元素 ``reduction="none"`` 后加权平均；权重全为 1 时等于算术平均）。"""
    import torch.nn.functional as F

    return (F.smooth_l1_loss(pred, target, beta=beta, reduction="none") * weights).sum() / weights.sum()


def checked_decay(decay: Any, n_fit: int | None = None) -> np.ndarray | None:
    """阶段三十 Track 2 的拟合段样本权重（``folds.time_decay_half_life_days``）：``None`` 原样返回（关闭）；给出时必须是与拟合段等长的一维有限正数、
    均值恰为 1.0（1e-12；规格书 4.1 的归一化）。"""
    if decay is None:
        return None
    decay = np.asarray(decay, dtype=np.float64)
    if decay.ndim != 1 or not np.isfinite(decay).all() or (decay <= 0.0).any() or (n_fit is not None and decay.size != n_fit):
        raise ValueError("folds.time_decay_half_life_days 的拟合段样本权重必须是有限正数的一维数组（与拟合段等长）")
    if abs(float(decay.mean()) - 1.0) > 1e-12:
        raise ValueError(f"时间衰减权重的均值必须恰为 1.0（得到 {float(decay.mean())!r}）")
    return decay


def _sigmoid(z: float) -> float:
    if z < -709.0:  # exp(-z) 超出 double 的范围（math.exp 抛 OverflowError）：σ(z) 取渐近值 exp(z)（下溢为 0）。阶段二十八：55k 参数的网络在
        return math.exp(z)  # 未训练的头几轮会给出 |z| 上千的分数；|z| ≤ 709 时仍是原式，既有路径逐位不变
    if z > 709.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def _sigmoid_prime(z: float) -> float:
    s = _sigmoid(z)
    return s * (1.0 - s)


def surrogate_slope(
    state_weight: float,
    w_base: float,
    score: float,
    rules: bt.TradingRules,
    tau: float,
    tau_deadband: float,
    *,
    short_slope_fixed: bool = True,
) -> float:
    """事前登记的光滑代理在当前分数 ``score``（去均值后）处的导数 ``dT/ds``（权重单位 / 分数单位）。

    * 空仓：``T(s) = w_base · [σ((s − a)/τ) − σ((−s − a)/τ)]``（做多 / 做空两道开仓门之差）；
    * 持多（``state_weight > 0``）：``p_exit = σ((x − s)/τ)``、``p_rev = σ((−s − a)/τ)``、``p_hold = 1 − p_exit − p_rev``，
      ``T = p_hold · T_h − w_base · p_rev``，``T_h = w + (w_base − w) · σ((|w_base − w| − d)/τ_d)`` 不依赖分数；
    * 持空：持多的镜像。``short_slope_fixed=True``（缺省，阶段十九 P0 修正：``phase16_surrogate_gradient_check.py`` 与镜像恒等式
      ``T(−w, −s) = −T(w, s) ⇒ T′(−w, −s) = T′(w, s)`` 都以它为参照）在镜像分数 ``−score`` 处直接取多头斜率；
      ``short_slope_fixed=False``（显式，历史复现）沿用阶段十六的整体取负写法，与提交 ``21df74b`` 的 ``surrogate_slope`` 逐位相同
      （训练侧缺省 ``AiParams.short_slope_fixed=False``，由 :func:`fit_predict_cost_aware` 显式传入 False 以保持旧路径逐字节复现）。
    ``a`` = 开仓 / 反手门槛，``x`` = 持仓维持门槛，``d`` = 同向调仓死区。"""
    a, x, d = rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband
    if state_weight == 0.0:
        return (w_base / tau) * (
            _sigmoid_prime((score - a) / tau) + _sigmoid_prime((-score - a) / tau)
        )
    held = abs(state_weight)
    resize = held + (w_base - held) * _sigmoid((abs(w_base - held) - d) / tau_deadband)
    if state_weight > 0.0:
        p_exit, p_rev = (
            _sigmoid_prime((x - score) / tau),
            _sigmoid_prime((-score - a) / tau),
        )
        return (p_exit + p_rev) / tau * resize + (w_base / tau) * p_rev
    p_exit, p_rev = _sigmoid_prime((score + x) / tau), _sigmoid_prime((score - a) / tau)
    if short_slope_fixed:  # 阶段十九 P0：持空直接取镜像多头斜率（多头分支在 −score 处：x−(−s)、−(−s)−a），不再整体乘负号
        return (p_exit + p_rev) / tau * resize + (w_base / tau) * p_rev
    return -(p_exit + p_rev) / tau * resize - (w_base / tau) * p_rev


@dataclass(frozen=True)
class Chunk:
    """一个时间块：拟合段里落在同一 ``chunk_days`` 天桶里的样本（在拟合下标里的位置，升序）、回放窗口的小时下标（含两端）。"""

    positions: (
        np.ndarray
    )  # 这一块的拟合样本在拟合段里的位置 [m]（4H 决策时钟的全部样本）
    decisions: np.ndarray  # 其中 UTC 00 主决策的样本位置 [k]（升序）
    start: int
    end: int
    phase_decisions: tuple[np.ndarray, ...] = ()  # 阶段二十二 P1：各相位（按传入顺序）主决策的样本位置；单时点时是 (decisions,)


def build_chunks(
    hour_idx: np.ndarray, panel_start_day: int, chunk_days: int, *, phases: Sequence[int] = (0,)
) -> list[Chunk]:
    """把拟合段样本（给出它们的小时下标）按决策日期切成时间块：桶 = (自 1970-01-01 的天数) // chunk_days。
    第一块从拟合段第一个样本的时点起，最后一块到最后一个主决策之后的第 23 小时止，中间按桶的首日 0 点切分，逐块首尾相接、
    小时不重不漏；没有任何 UTC 00 主决策的桶并入前一块（只贡献监督样本）。

    ``phases``（阶段二十二 P1）：主决策所在的 UTC 小时；最后一个主决策取全部相位里最晚的那个，各相位的决策样本另存
    ``phase_decisions``。缺省 ``(0,)`` 与阶段十六逐位相同。"""
    if hour_idx.size == 0:
        return []
    clock = hour_idx % 24
    day = panel_start_day + hour_idx // 24
    bucket = day // chunk_days
    order = np.argsort(hour_idx, kind="stable")
    groups = np.flatnonzero(np.diff(bucket[order])) + 1
    parts = np.split(order, groups)
    starts = [
        24 * (int(bucket[part[0]]) * chunk_days - panel_start_day) for part in parts
    ]
    starts[0] = int(hour_idx[order[0]])
    decision_hours = hour_idx[np.isin(clock, phases)]
    last_decision = (
        int(decision_hours.max()) if decision_hours.size else int(hour_idx.max())
    )
    out: list[Chunk] = []
    for number, part in enumerate(parts):
        per_phase = tuple(np.sort(part[clock[part] == hour]) for hour in phases)
        decisions = per_phase[0] if phases == (0,) else part[np.isin(clock[part], phases)]
        if decisions.size:
            end = (
                starts[number + 1] - 1
                if number + 1 < len(parts)
                else last_decision + 23
            )
            out.append(
                Chunk(
                    positions=np.sort(part),
                    decisions=np.sort(decisions),
                    start=starts[number],
                    end=end,
                    phase_decisions=per_phase,
                )
            )
        elif out:
            out[-1] = Chunk(
                positions=np.sort(np.concatenate([out[-1].positions, part])),
                decisions=out[-1].decisions,
                start=out[-1].start,
                end=out[-1].end,
                phase_decisions=tuple(
                    np.sort(np.concatenate([kept, extra])) for kept, extra in zip(out[-1].phase_decisions, per_phase, strict=True)
                ),
            )
    return out


def panel_start_day(dense: DensePanel) -> int:
    """稠密面板第 0 小时所在的日期距 1970-01-01 的天数。"""
    return dense.start.date().toordinal() - date(1970, 1, 1).toordinal()


# --------------------------------------------------------------------------------------
# 可导交易层：一块的精确回放 + 线性化的可导账本
# --------------------------------------------------------------------------------------
@dataclass
class ChunkCost:
    """一块的交易项：``g`` / ``f`` 是对模型参数可导的标量（torch float64；这一块没有任何成交时是 0），``exact`` 是精确回放的只读统计。"""

    g: Any
    f: Any
    exact: dict[str, Any]


_LAST_VALID: dict[
    int, tuple[DensePanel, np.ndarray]
] = {}  # 稠密面板对象（保活，避免 id 复用）→ 各 (合约, 小时) 之前（含）最后一根有效 K 线的下标（-1 = 还没有）


def fast_fit_enabled() -> bool:
    """只影响训练与训练内选轮，默认关闭；环境变量由 spawn 子进程继承。"""
    value = os.environ.get("TRADING_FAST_FIT", "0")
    if value not in ("0", "1"):
        raise ValueError("TRADING_FAST_FIT 只接受 0 或 1")
    return value == "1"


def last_valid_index(dense: DensePanel) -> np.ndarray:
    """``[合约, 小时] → 截至该小时（含）最后一根有效 1H K 线的下标``（int32；还没有有效 K 线为 -1）。整块面板算一次、按面板对象缓存。"""
    hit = _LAST_VALID.get(id(dense))
    if hit is None or hit[0] is not dense:
        idx = np.where(
            dense.valid, np.arange(dense.n_hours, dtype=np.int64)[None, :], -1
        )
        hit = (dense, np.maximum.accumulate(idx, axis=1).astype(np.int32))
        if len(_LAST_VALID) > 3:
            _LAST_VALID.clear()
        _LAST_VALID[id(dense)] = hit
    return hit[1]


DECISION_KINDS: tuple[str, ...] = (bt.OPEN, bt.REVERSE, bt.EXIT, bt.RESIZE)


def chunk_cost(
    dense: DensePanel,
    result: bt.BacktestResult,
    trace: Any,
    keys: Mapping[tuple[int, int], int],
    scores: Any,
    rules: bt.TradingRules,
    params: CostAwareParams,
    *,
    entry_equity: float,
    entry_unrealized: float,
    carried: Mapping[int, float],
    short_slope_fixed: bool = False,
    phase: int = 0,
    coverage_days: bool = False,
    fast_fit: bool = False,
) -> ChunkCost:
    """一块的交易项（模块文档「交易项」与「反传」两段）。

    ``result`` 是这一块带只读决策追踪的精确回放（:func:`src.indep_ai.backtester.run_backtest`，``return_state=True``）；
    ``keys`` 是 ``{(小时下标, 合约下标): 行号}``（这一块主决策样本的顺序），``scores`` 是这些样本去均值后的分数（torch，可导）；
    ``carried`` 是块起点时各合约的持仓数量（常量）。每笔成交后的数量在 ``[成交小时, 同一合约下一笔成交小时)`` 上不变，这一段的
    逐日 ``1/E`` 归一价格损益与资金费是它的系数；手续费 = 费率 × 成交价 × |数量变化|，符号取精确回放的方向。当前分数处的可导账本
    与精确回放逐笔相同（``identity_*``）。全部成交用一次向量化表达式合成，反传只是一次很小的图。

    ``phase``（阶段二十二 P1）：主决策所在的 UTC 小时——日界 ``(小时 − phase) // 24``，``E`` 取该相位决策小时之前那一刻的权益；
    缺省 0 与阶段十六逐位相同。``coverage_days`` 为真时天数一律按覆盖的小时数折算（验证窗的右端不对齐任何相位的日界，
    六个相位要同一把尺）；缺省假时相位 0 数日界（阶段十六口径）、其余相位按覆盖小时折算。"""
    import torch

    h0, h1 = dense.hour_index(result.start), dense.hour_index(result.end)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    ledger, fills = result.ledger, result.fills
    before, after = bt.fill_quantities(
        fills, initial={dense.symbols[j]: qty for j, qty in carried.items()}
    )
    n = int(fills.height)
    hour = np.array(
        [dense.hour_index(t) for t in fills["time"]], dtype=np.int64
    ).reshape(n)
    symbol = np.array([index_of[s] for s in fills["symbol"]], dtype=np.int64).reshape(n)
    price, rate = (
        fills["price"].to_numpy().astype(float).reshape(n),
        fills["fee_rate"].to_numpy().astype(float).reshape(n),
    )
    at_open = (fills["priced_by"] == "open").to_numpy().reshape(n)
    names, kinds = fills["symbol"].to_list(), fills["kind"].to_list()
    held = {j: qty for j, qty in carried.items() if qty != 0.0}
    involved = sorted({*symbol.tolist(), *held})
    if not involved:  # 这一块既没有成交、也没有带进来的持仓：交易项恒为 0（留在分数的计算图上，梯度为 0）
        zero = scores.sum() * 0.0
        return ChunkCost(
            g=zero,
            f=zero,
            exact={
                "g": 0.0,
                "f": 0.0,
                "n_days": (h1 - h0 + 1) / 24.0 if coverage_days or phase != 0 else int(np.unique(np.arange(h0, h1 + 1) // 24).size),
                "n_fills": 0,
                "n_decision_fills": 0,
                "slope_abs_sum": 0.0,
                "identity_g": 0.0,
                "identity_f": 0.0,
                **(
                    {
                        "direction_counts": {
                            "fills": {"long": 0, "short": 0, "flat": 0},
                            "decisions": {"long": 0, "short": 0, "flat": 0},
                        }
                    }
                    if short_slope_fixed
                    else {}
                ),
            },
        )
    rows_of = {j: row for row, j in enumerate(involved)}
    if fast_fit:
        # 先限定小时区间，再按行取值；避免反复复制每个合约的全部历史。
        index = last_valid_index(dense)
        rows_involved = np.asarray(involved, dtype=np.int64)
        prior_index = np.full((len(involved), h1 - h0 + 1), -1, dtype=np.int32)  # prior_index[:, i] = 截至第 i 小时之前（不含）最后一根有效 K 线
        if h0 >= 1:  # 面板第一小时之前没有任何 K 线：那一个小时之前记 -1
            prior_index[:] = index[rows_involved, h0 - 1:h1]
        else:
            prior_index[:, 1:] = index[rows_involved, :h1]
    else:
        index = last_valid_index(dense)[np.asarray(involved, dtype=np.int64)]
        prior_index = np.full((len(involved), h1 - h0 + 1), -1, dtype=np.int32)  # prior_index[:, i] = 截至第 i 小时之前（不含）最后一根有效 K 线
        if h0 >= 1:  # 面板第一小时之前没有任何 K 线：那一个小时之前记 -1
            prior_index[:, 0] = index[:, h0 - 1]
            prior_index[:, 1:] = index[:, h0:h1]
        else:
            prior_index[:, 1:] = index[:, :h1]
    prev = np.where(prior_index >= 0, dense.close[np.asarray(involved, dtype=np.int64)[:, None], np.maximum(prior_index, 0)], np.nan)  # 块起点之前也用整块面板的最后有效价
    grid = np.asarray(involved, dtype=np.int64)[:, None]
    cols = np.arange(h0, h1 + 1)[None, :]
    valid = dense.valid[grid, cols]
    opening = np.where(valid, dense.open[grid, cols], prev)
    closing = np.where(valid, dense.close[grid, cols], prev)
    # A_h（前收 → 开盘）与 B_h（开盘 → 收盘）：缺线小时两者都是 0；面板上第一根有效 K 线没有前收，A 记 0（没有任何持有段会用到它）
    move_open = np.where(valid & np.isfinite(prev), opening - prev, 0.0)
    move_close = np.where(valid, closing - opening, 0.0)
    rates = dense.funding_rate[grid, cols]
    fund = np.where(np.isfinite(rates), -closing * np.nan_to_num(rates), 0.0)
    hours = np.arange(h0, h1 + 1)
    day = (hours - phase) // 24
    equity = ledger["equity"].to_numpy()
    day_start = 24 * day + phase - 1
    day_equity = np.where(
        day_start >= h0, equity[np.maximum(day_start - h0, 0)], entry_equity
    )  # 该相位当日决策前的权益（0 点决策 = 前一日 23 点末）
    weight = 1.0 / day_equity
    n_days = (h1 - h0 + 1) / 24.0 if coverage_days or phase != 0 else int(np.unique(day).size)  # 阶段二十二 P1：块边界与日界不重合的相位按覆盖小时折算天数（六路等权）
    # 前缀和：C[:, i] = Σ_{h < i} weight_h × move_h（i = 0..n_w，前导 0）
    cum_open, cum_close, cum_fund = (
        np.concatenate(
            [np.zeros((len(involved), 1)), np.cumsum(arr * weight[None, :], axis=1)],
            axis=1,
        )
        for arr in (move_open, move_close, fund)
    )
    next_fill, previous_fill = (
        np.full(n, h1 + 1, dtype=np.int64),
        np.full(n, -1, dtype=np.int64),
    )
    first_fill: dict[int, int] = {}
    for k in range(n - 1, -1, -1):
        next_fill[k] = first_fill.get(int(symbol[k]), h1 + 1)
        first_fill[int(symbol[k])] = int(hour[k])
    last_fill: dict[int, int] = {}
    for k in range(n):
        previous_fill[k] = last_fill.get(int(symbol[k]), -1)
        last_fill[int(symbol[k])] = k

    def segment(
        rows: np.ndarray, first: np.ndarray, stop: np.ndarray, entering: np.ndarray
    ) -> np.ndarray:
        """持有段 ``[first, stop)`` 的价格损益 + 资金费系数（逐日 1/E 归一）。``entering`` 为真的段在 ``first`` 小时的开盘建仓
        （不吃前收 → 开盘那一段）；``stop <= h1`` 的段吃到下一笔成交所在小时的前收 → 开盘那一段。"""
        a, b = first - h0, np.minimum(stop, h1 + 1) - h0
        coef = (
            cum_open[rows, b]
            - cum_open[rows, a]
            + cum_close[rows, b]
            - cum_close[rows, a]
            + cum_fund[rows, b]
            - cum_fund[rows, a]
        )
        coef = coef - np.where(entering, move_open[rows, a] * weight[a], 0.0)
        inside = stop <= h1
        coef[inside] += (
            move_open[rows[inside], stop[inside] - h0] * weight[stop[inside] - h0]
        )
        return coef

    orders = trace.filter(pl.col("order").is_not_null()) if trace.height else trace
    by_symbol: dict[str, tuple[list[int], list[int]]] = {}
    for row, (name, stamp) in enumerate(
        zip(orders["symbol"].to_list(), orders["hour_idx"].to_list(), strict=True)
    ):
        stamps, rows_ = by_symbol.setdefault(name, ([], []))
        stamps.append(int(stamp))
        rows_.append(row)
    columns = {
        name: orders[name].to_list()
        for name in (
            "score",
            "w_base",
            "state_weight",
            "raw_weight",
            "final_weight",
            "s_vol",
            "equity_dec",
            "raw_kind",
            "filter_action",
            "has_score",
            "order",
        )
    }
    chosen, score_row, slope, s0, final, scale = [], [], [], [], [], []
    fill_directions = {"long": 0, "short": 0, "flat": 0}  # 阶段十九 P0 只读诊断（仅当 short_slope_fixed 时写入 exact）
    for k in range(n):
        if not at_open[k] or kinds[k] in (bt.EXIT_POOL, bt.STALE_CLOSE):
            continue
        stamps, rows_ = by_symbol.get(names[k], ([], []))
        at = bisect.bisect_right(stamps, int(hour[k])) - 1
        if (
            at < 0 or columns["filter_action"][rows_[at]] is not None
        ):  # 资金费过滤 / 崩盘防线的裁决：决策梯度截断
            continue
        row, key = rows_[at], (stamps[at], int(symbol[k]))
        if (
            key not in keys
            or not columns["has_score"][row]
            or columns["raw_kind"][row] not in DECISION_KINDS
            or not math.isfinite(columns["w_base"][row])
        ):
            continue
        if columns["order"][row] == bt.RISK_REDUCE:
            continue  # 阶段二十：订单复核追加的必要减仓是风控动作，数量按常量、不回传（订单复核关闭时不会出现这个指令动作）
        base, state = float(columns["w_base"][row]), float(columns["state_weight"][row])
        value = surrogate_slope(
            state,
            base,
            float(columns["score"][row]),
            rules,
            params.surrogate_tau,
            params.surrogate_tau_deadband,
            short_slope_fixed=short_slope_fixed,
        )
        raw_weight, target = (
            float(columns["raw_weight"][row]),
            float(columns["final_weight"][row]),
        )
        value *= (
            target / raw_weight if raw_weight != 0.0 else float(columns["s_vol"][row])
        )  # 账户级缩放（常量）
        if (
            columns["raw_kind"][row] == bt.RESIZE
            and abs(state) > 0.0
            and abs(base - abs(state)) <= rules.rebalance_deadband
        ):
            value = 0.0  # 状态机没有要求调仓（账户级缩放或盯市漂移出了死区）：目标权重不依赖分数
        chosen.append(k)
        fill_directions["long" if target > 0.0 else "short" if target < 0.0 else "flat"] += 1
        score_row.append(keys[key])
        slope.append(value)
        s0.append(float(columns["score"][row]))
        final.append(target)
        scale.append(float(columns["equity_dec"][row]) / price[k])
    q = torch.tensor(
        after, dtype=torch.float64, device=scores.device
    )  # 缺省：数量是常量（强制动作，或决策发生在更早的块里 → 梯度在块边界截断）
    if chosen:
        picked = torch.tensor(chosen, dtype=torch.long)
        # Python float 列表不给 dtype 时 torch 按缺省建成 float32：数量必须全程 float64（与精确回放逐位对得上）
        q = q.index_put(
            (picked,),
            (
                torch.tensor(final, dtype=torch.float64, device=scores.device)
                + torch.tensor(slope, dtype=torch.float64, device=scores.device)
                * (
                    scores[torch.tensor(score_row, dtype=torch.long)]
                    - torch.tensor(s0, dtype=torch.float64, device=scores.device)
                )
            )
            * torch.tensor(scale, dtype=torch.float64, device=scores.device),
        )
    rows = np.array([rows_of[int(j)] for j in symbol], dtype=np.int64).reshape(n)
    coef_g = segment(rows, hour, next_fill, at_open)
    has_previous = previous_fill >= 0
    previous_q = torch.tensor(before, dtype=torch.float64, device=scores.device)
    if has_previous.any():
        previous_q = previous_q.index_put(
            (torch.tensor(np.flatnonzero(has_previous)),),
            q[torch.tensor(previous_fill[has_previous])],
        )
    sign = np.where(after > before, 1.0, np.where(after < before, -1.0, 0.0)).reshape(n)
    coef_f = weight[hour - h0] * rate * price * sign
    carried_symbols = [j for j in involved if j in held]
    if fast_fit:
        # 每个带入合约仍按原顺序计入一次，合并逐币的小数组运算。
        carried_qty = [held[j] for j in carried_symbols]
        if carried_symbols:
            carried_coef = segment(
                np.asarray([rows_of[j] for j in carried_symbols], dtype=np.int64),
                np.full(len(carried_symbols), h0, dtype=np.int64),
                np.asarray([first_fill.get(j, h1 + 1) for j in carried_symbols], dtype=np.int64),
                np.zeros(len(carried_symbols), dtype=bool),
            ).tolist()
        else:
            carried_coef = []
    else:
        carried_coef, carried_qty = [], []
        for j in carried_symbols:
            value = segment(
                np.array([rows_of[j]]),
                np.array([h0]),
                np.array([first_fill.get(j, h1 + 1)]),
                np.array([False]),
            )[0]
            carried_coef.append(value)
            carried_qty.append(held[j])
    price_flow = ledger["price_pnl"].to_numpy() + ledger["funding_pnl"].to_numpy()
    exact_g, unrealized, prior = (
        float(np.sum(weight * price_flow)),
        ledger["unrealized"].to_numpy(),
        entry_unrealized,
    )
    for value in np.unique(day):  # 逐日的浮动变化（块首日用块起点前的浮动）
        last_hour = int(np.flatnonzero(day == value)[-1])
        exact_g += float(weight[last_hour] * (unrealized[last_hour] - prior))
        prior = float(unrealized[last_hour])
    exact_f = float(np.sum(weight * ledger["fees"].to_numpy()))
    carried_term = (
        torch.tensor(carried_coef, dtype=torch.float64, device=scores.device)
        @ torch.tensor(carried_qty, dtype=torch.float64, device=scores.device)
        if carried_coef
        else 0.0
    )
    anchor = scores.sum() * 0.0  # 一块里只有强制成交时交易项也留在分数的计算图上（数值不变、梯度为 0）
    g = (
        (torch.tensor(coef_g, dtype=torch.float64, device=scores.device) @ q + carried_term)
        / n_days
        / params.return_scale
        + anchor
    )
    f = (
        torch.tensor(coef_f, dtype=torch.float64, device=scores.device)
        @ (q - previous_q)
        / n_days
        / params.return_scale
        + anchor
    )
    exact = {
        "g": exact_g / n_days / params.return_scale,
        "f": exact_f / n_days / params.return_scale,
        "n_days": n_days,
        "n_fills": n,
        "n_decision_fills": len(chosen),
        "slope_abs_sum": float(sum(abs(value) for value in slope)),
        "identity_g": abs(float(g.detach()) - exact_g / n_days / params.return_scale),
        "identity_f": abs(float(f.detach()) - exact_f / n_days / params.return_scale),
    }
    if not (
        exact["identity_g"] <= 1e-8 and exact["identity_f"] <= 1e-8
    ):  # NaN 同样拒绝
        raise RuntimeError(
            f"可导账本在当前分数处与精确回放对不上（G 差 {exact['identity_g']:.3e}，F 差 {exact['identity_f']:.3e}）"
        )
    if short_slope_fixed:  # 阶段十九 P0 只读诊断：多空方向分布（只在开关打开时进入登记，缺省字典逐键不变）
        decisions_directions = {"long": 0, "short": 0, "flat": 0}
        for row in range(len(columns["state_weight"])):
            if columns["has_score"][row] and columns["raw_kind"][row] in DECISION_KINDS:
                weight = float(columns["final_weight"][row])
                decisions_directions["long" if weight > 0.0 else "short" if weight < 0.0 else "flat"] += 1
        exact["direction_counts"] = {"fills": fill_directions, "decisions": decisions_directions}
    return ChunkCost(g=g, f=f, exact=exact)


# --------------------------------------------------------------------------------------
# 分块训练：一块一次优化器步
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PhaseInput:
    """阶段二十二 P1：一个相位的主决策样本在训练里反复用到的东西（含义与 :class:`PreparedChunk` 的同名字段相同，``hour`` 是相位的 UTC 小时）。"""

    hour: int
    decisions: Any
    group: Any
    counts: Any
    hours: np.ndarray
    symbols: np.ndarray
    sigma: np.ndarray
    keys: dict[tuple[int, int], int]


@dataclass
class PreparedChunk:
    """一块在训练里反复用到的东西（按折准备一次）：主决策样本的设备下标、去均值分组、回放用的预测数组与辅助头有效下标。

    ``replay`` 为假的纯监督快速路径（λ_f = λ_g = 0）只准备监督项用到的 ``index`` / ``picks`` / ``rows`` / ``n_decisions``，
    回放专用的 ``decisions`` / ``group`` / ``counts`` / ``hours`` / ``symbols`` / ``sigma`` / ``keys`` 留空（None / 空数组 / 空表）。
    """

    chunk: Chunk
    index: Any  # 这一块全部拟合样本在拟合段里的位置（设备张量）
    decisions: Any  # 其中主决策样本的位置（设备张量）
    group: Any  # 主决策样本的去均值组号（同一决策时点同一组，设备张量）
    counts: Any  # 每组样本数（设备张量）
    hours: np.ndarray
    symbols: np.ndarray
    sigma: np.ndarray
    keys: dict[tuple[int, int], int]
    picks: Any
    rows: int
    n_decisions: int  # 这一块 UTC 00 主决策样本的个数（登记用；快速路径同样计数）
    phase_inputs: tuple[PhaseInput, ...] = ()  # 阶段二十二 P1：各相位的主决策输入（回放路径上至少有相位 0 一个；快速路径留空）


def prepare_chunks(
    chunks: Sequence[Chunk],
    table: Any,
    fit: np.ndarray,
    mask_fit: np.ndarray,
    device: str,
    *,
    replay: bool = True,
    phases: Sequence[int] = (0,),
) -> list[PreparedChunk]:
    """逐块准备训练输入。``phases``（阶段二十二 P1）给出主决策所在的 UTC 小时：回放路径上每个相位各备一份 :class:`PhaseInput`
    （相位 0 的一份同时留在原字段上）；缺省 ``(0,)`` 与阶段十六逐位相同。"""
    import torch

    out: list[PreparedChunk] = []
    empty = np.empty(0, dtype=np.int64)
    for chunk in chunks:
        n_decisions = int(chunk.decisions.size)
        if not replay:  # 阶段十七-ENG 快速路径：λ_f = λ_g = 0 时时间块回放本来就不执行，回放专用的输入不构造、不搬运
            padded, counts = _aux_picks(chunk.positions, mask_fit, int(chunk.positions.size))
            out.append(
                PreparedChunk(
                    chunk=chunk,
                    index=torch.from_numpy(chunk.positions).to(device),
                    decisions=None,
                    group=None,
                    counts=None,
                    hours=empty,
                    symbols=empty,
                    sigma=np.empty(0, dtype=np.float64),
                    keys={},
                    picks=(torch.from_numpy(padded).to(device), counts),
                    rows=int(chunk.positions.size),
                    n_decisions=n_decisions,
                )
            )
            continue
        inputs = tuple(
            _phase_input(
                chunk.phase_decisions[k] if chunk.phase_decisions else (chunk.decisions if hour == 0 else np.empty(0, dtype=np.int64)),
                table, fit, device, hour,
            )
            for k, hour in enumerate(phases)
        )
        first = inputs[0]  # 相位 0 的输入同时留在原字段上（单时点路径与阶段十六逐位相同）
        padded, counts = _aux_picks(
            chunk.positions, mask_fit, int(chunk.positions.size)
        )
        out.append(
            PreparedChunk(
                chunk=chunk,
                index=torch.from_numpy(chunk.positions).to(device),
                decisions=first.decisions,
                group=first.group,
                counts=first.counts,
                hours=first.hours,
                symbols=first.symbols,
                sigma=first.sigma,
                keys=first.keys,
                picks=(torch.from_numpy(padded).to(device), counts),
                rows=int(chunk.positions.size),
                n_decisions=n_decisions,
                phase_inputs=inputs,
            )
        )
    return out


def _phase_input(
    positions: np.ndarray, table: Any, fit: np.ndarray, device: str, hour: int
) -> PhaseInput:
    """一个相位的主决策样本：去均值分组、回放用的预测数组与 ``(小时, 合约) → 行号``（同一时点同一合约只允许一行）。"""
    import torch

    rows = fit[positions]
    hours, symbols = table.hour_idx[rows], table.symbol_idx[rows]
    keys = {
        (int(h), int(symbol)): k
        for k, (h, symbol) in enumerate(zip(hours, symbols, strict=True))
    }
    if len(keys) != hours.size:
        raise ValueError("同一决策时点上出现了重复的 (合约) 样本")
    unique, group = np.unique(hours, return_inverse=True)
    return PhaseInput(
        hour=hour,
        decisions=torch.from_numpy(positions).to(device),
        group=torch.from_numpy(np.asarray(group, dtype=np.int64)).to(device),
        counts=torch.from_numpy(
            np.bincount(group, minlength=unique.size).astype(np.float64)
        ).to(device),
        hours=hours.astype(np.int64),
        symbols=symbols.astype(np.int64),
        sigma=table.sigma_day[rows].astype(np.float64),
        keys=keys,
    )


def _state_equity(
    state: bt.BacktestState | None, rules: bt.TradingRules
) -> tuple[float, float, dict[int, float]]:
    """块起点前的权益、浮动与各合约数量（初始状态：现金 = 初始净值、空仓）。"""
    if state is None:
        return float(rules.initial_equity), 0.0, {}
    carried = {j: pos.qty for j, pos in state.positions.items() if pos.qty != 0.0}
    unrealized = math.fsum(
        pos.qty * (pos.last_price - pos.avg_cost)
        for pos in state.positions.values()
        if pos.qty != 0.0
    )
    return float(state.cash + unrealized), float(unrealized), carried


def _sum(parts: list[Any]) -> Any:
    """依次相加（单个元素原样返回，单时点路径逐位不变）。"""
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _merge_phase_sums(total: dict[str, dict[str, Any]] | None, part: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """阶段二十二 P1 只读登记：把这一块的各相位读数累加到本轮的合计上。"""
    out = {hour: dict(values) for hour, values in (total or {}).items()}
    for hour, values in part.items():
        kept = out.setdefault(hour, {})
        for key, value in values.items():
            kept[key] = kept.get(key, 0) + value
    return out


def _validation_inputs(
    world: Any, table: Any, val: np.ndarray, device: str, trade: TradePhases | None, fold: int
) -> tuple[tuple[PhaseInput, ...], tuple[int, int]]:
    """阶段二十二 P1：``select_by_trade`` 的验证窗相位输入——验证段样本按 UTC 小时分给各相位，回放窗口是这一折已有的验证窗
    ``[val_start, val_end]``（含两端，返回它的小时下标）；其余情形返回空。"""
    if trade is None or not trade.select_by_trade:
        return (), (0, 0)
    window = world.folds[fold]
    start, end = world.dense.hour_index(window.val_start), world.dense.hour_index(window.val_end)
    clock, inputs = table.hour_idx[val] % 24, []
    for hour in trade.hours:
        positions = np.flatnonzero(clock == hour)  # 验证段内的位置（与 x_val 同一下标）
        hours = table.hour_idx[val[positions]]
        if positions.size and not (start <= int(hours.min()) and int(hours.max()) <= end):
            raise ValueError(f"第 {fold} 折的验证段决策样本落在验证窗 [val_start, val_end] 之外")
        inputs.append(_phase_input(positions, table, val, device, hour))
    return tuple(inputs), (start, end)


def _validation_trade_terms(
    rules: bt.TradingRules, ca: CostAwareParams, model: Any, x_val: Any, std_main: float, mu_main: float, device: str,
    dense: DensePanel, pools: dict[datetime, list[str]], cost: Any, val_inputs: tuple[PhaseInput, ...], val_window: tuple[int, int],
    rows_forward: Any = None, fit_index: np.ndarray | None = None,
) -> tuple[list[float], list[float], list[int]]:
    """阶段二十二 P1：验证窗上逐相位的实际交易项（只读、不带梯度）——从空仓起、只用验证窗、eval 模式，日界与缩放与训练项同一函数
    （:func:`chunk_cost`）；返回各相位的 ``f``、``g`` 与成交笔数。``rows_forward``（阶段三十 Track 3 的 ``mlp_film_ctx``）给出时，验证段的
    行经它前向（连同截面号与上下文）；缺省 ``_predict(model, …)``（逐位不变）。"""
    import torch

    start, end = val_window
    fees, gross, fills = [], [], []
    with torch.no_grad():
        for inp in val_inputs:
            if rows_forward is not None:  # 阶段三十 Track 3：训练交易项同一算式（张量上 double 乘尺度）再搬回主存
                raw = (rows_forward(inp.decisions)[:, 0].double() * std_main + mu_main).detach().cpu().numpy()
            else:
                raw = _predict(model, x_val[inp.decisions], device)[:, 0] * std_main + mu_main
            group, counts = inp.group.cpu().numpy(), inp.counts.cpu().numpy()
            means = np.bincount(group, weights=raw, minlength=counts.size) / counts
            trace: list[tuple] = []
            result = bt.run_backtest(
                dense, pools, bt.Predictions(inp.hours, inp.symbols, raw, inp.sigma), rules, cost,
                start=dense.time_of(start), end=dense.time_of(end), decision_trace=trace,
                phase_hours=None if inp.hour == 0 else (inp.hour,), _fit_valid_index=fit_index,
            )  # 阶段二十四 Track 0：调用方传进来的 ``rules`` 已剥掉只读观测开关 ``execution_watch``（交易项的算式不读它）
            terms = chunk_cost(
                dense, result, result.decision_trace, inp.keys, torch.tensor(raw - means[group], dtype=torch.float64), rules, ca,
                entry_equity=float(rules.initial_equity), entry_unrealized=0.0, carried={}, phase=inp.hour, coverage_days=True, fast_fit=fit_index is not None,
            )
            fees.append(float(terms.exact["f"]))
            gross.append(float(terms.exact["g"]))
            fills.append(int(terms.exact["n_fills"]))
    return fees, gross, fills


def _aggregate_grad_terms(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    """阶段十九 P0 只读梯度诊断的逐折汇总：全轮中位数、末轮读数、裁剪前后计数与多空方向分布。"""
    rows = [entry["grad_terms"] for entry in history if entry.get("grad_terms") is not None]
    if not rows:
        return None

    def med(key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return float(np.median(values)) if values else None

    last = rows[-1]
    return {
        "epochs": len(rows),
        "median": {key: med(key) for key in ("norm_pred", "norm_fee", "norm_gross", "clip_rate", "cos_pred_fee", "cos_pred_gross", "cos_fee_gross")},
        "last": {key: last[key] for key in ("norm_pred", "norm_fee", "norm_gross", "clip_rate", "cos_pred_fee", "cos_pred_gross", "cos_fee_gross")},
        "n_steps": int(sum(row["n_steps"] for row in rows)), "n_clipped": int(sum(row["n_clipped"] for row in rows)),
        "directions": {
            key: {side: int(sum(row["directions"][key][side] for row in rows)) for side in ("long", "short", "flat")}
            for key in ("fills", "decisions")
        },
    }


def _training_switches_off(params: Any) -> bool:
    """阶段十八的三个训练开关是否全关（``boundary_version`` 只是切分口径，不算在内：只写 strict_v2 的训练安排对象在这里也算关闭）。"""
    schedule = getattr(params, "train_schedule", None)
    return schedule is None or (schedule.sample_order == ts.SAMPLE_SHUFFLE and schedule.label_horizon_hours is None and not schedule.shuffle_chunks)


def _shared_layer(model: Any, kind: str) -> Any:
    """阶段十九 P0 只读梯度诊断取梯度的「共享层最后一层」：``mlp_multitask`` / ``mlp_film_ctx`` 是 ``trunk.fc2``，``mlp_cs_attn`` 是它的
    :func:`last_shared_layer`，阶段三十二的 ``mlp_asym_ls`` 是共享层 ``shared_fc``、``tcn_ca`` 是读出 ``fc``（只是诊断的取点，不改任何数值）。"""
    if kind == csa_kind():
        from . import models_cs_attn as csa

        return csa.last_shared_layer(model)
    if kind == als.MLP_ASYM_LS:
        return model.shared_fc
    if kind == tca.TCN_CA:
        return model.fc
    return model.trunk.fc2


def csa_kind() -> str:
    from . import models_cs_attn as csa

    return csa.CS_ATTN


def _asym_fold_state(predict_part: Any, std_main: float, mu_main: float, spec: Any) -> tuple[np.ndarray, dict[str, float]]:
    """阶段三十二 Track 2：当前权重下（eval 模式）测试段每一行的挤空概率 ``sigmoid(z_sq)`` 与只用拟合段估计的两个因果常数
    （:func:`src.indep_ai.models_asym_ls.fit_constants`：``τ_fit,80`` 与 ``c_fit``；口径 K32-5）。"""
    out_test = predict_part("test")
    p_sq_test = 1.0 / (1.0 + np.exp(-np.asarray(out_test[:, als.SQ_COL], dtype=np.float64)))
    out_fit = predict_part("fit")
    p_sq_fit = 1.0 / (1.0 + np.exp(-np.asarray(out_fit[:, als.SQ_COL], dtype=np.float64)))
    consts = als.fit_constants(
        out_fit[:, 0] * std_main + mu_main, p_sq_fit, quantile=spec.gate_fit_quantile, kappa=spec.gate_kappa
    )
    return p_sq_test, consts


def fit_predict_cost_aware(
    world: Any, params: Any, fold: int, seed: int, *, curves: bool = False, cs_loss: "csl.CsLossParams | None" = None,
    trade_phases: TradePhases | None = None, decay: np.ndarray | None = None, aux_labels: dict[str, np.ndarray] | None = None,
) -> FoldFit:
    """在一折上按时间块训练 ``M0`` 骨架的多任务 MLP 并预测测试段（模块文档；数据准备、初始化、优化器、早停与
    :func:`src.indep_ai.models_mlp.fit_predict_mlp` 逐项相同，只把一轮的打乱小批量换成「按时间顺序、一块一步」）。

    阶段十九 P1-B（``cs_loss`` 给出且 ``enabled`` 时）：只替换拟合段的主任务损失（V：波动率倒数截面加权；I：另加
    ``lambda_ic × 截面 Pearson IC`` 损失），早停首选仍盯原验证主头 Huber；另逐轮存验证预测，在已训轮次里按「对应主头损失 +
    ``0.10 × 验证 IC``」并行选轮，两种方式不按测试结果拼接。``cs_loss`` 为 None / 关闭时与阶段十六逐位相同。

    阶段二十二 P1（``trade_phases``）：训练交易项改成各相位独立账本的等权平均（模块文档）；``select_by_trade`` 时每轮另在验证窗上
    逐相位做一次实际回放（eval 模式、不带梯度、从空仓起），取「验证主任务 Huber + 同尺度交易项」最小的已访问轮次为并行检查点。
    ``trade_phases`` 为 None / 全关时与阶段十九逐位相同。

    阶段三十 Track 2（``decay`` 给出时，``folds.time_decay_half_life_days``）：拟合段样本权重（与 ``fit`` 等长、均值 1）——一块的监督项
    主头与每个辅助头各按自己的有效样本加权（``Σ(w × loss) / Σw``），交易项 ``λ_f f − λ_g g`` 乘以该块拟合样本的平均权重
    ``w_chunk_mean``（规格书 4.1 节）；验证损失不加权。``decay`` 为 None 时算式逐位不变。

    阶段三十 Track 3（``model.kind: mlp_film_ctx``，docs/PHASE30_REGISTER.md 第 3.6 节 / 口径 K30-12）：``M0`` 骨架 + 跨币种截面上下文残差
    + FiLM 体制条件调制（:mod:`src.indep_ai.models_film_ctx`）。每一行连同自己所在的截面号与 5 维标准化市场上下文一起交给模型；
    多时点 / 并行选轮 / 训练曲线都支持，``cs_loss`` 与训练安排三个开关不配。"""
    import torch
    import torch.nn.functional as F

    from . import models_cs_attn as csa
    from . import models_film_ctx as fc
    from . import models_mlp as mlp

    ca = params.cost_aware
    if ca is None:
        raise ValueError(
            "fit_predict_cost_aware 只在 model.params.cost_aware 声明时调用"
        )
    rules, spec = params.rules, params.model_params
    cs_attn = params.model_kind == csa.CS_ATTN  # 阶段二十四 Track 1B：横截面注意力多任务网络（口径 K11：只定义在单时点、28 维、交易项打开的时间块路径上）
    film = params.model_kind == fc.MLP_FILM_CTX  # 阶段三十 Track 3：体制内化 FiLM × 截面上下文 MLP（只定义在 28 维、交易项打开的时间块路径上）
    asym = params.model_kind == als.MLP_ASYM_LS  # 阶段三十二 Track 2：多空解耦 + 路径 / 终点双挤空头网络（口径 K32-4 / K32-5）
    tcn_ca = params.model_kind == tca.TCN_CA  # 阶段三十二 Track 3：滚动 4H 因果序列 TCN（口径 K32-6；输入是序列，不是 28 维表格）
    if params.model_kind != mlp.MLP_MULTITASK and not cs_attn and not film and not asym and not tcn_ca:
        raise ValueError(
            f"交易成本感知训练只配 model.kind: mlp_multitask（M0 骨架）、mlp_cs_attn（阶段二十四 Track 1B）、mlp_film_ctx（阶段三十 Track 3）、"
            f"mlp_asym_ls（阶段三十二 Track 2）或 tcn_ca（阶段三十二 Track 3），得到 {params.model_kind!r}"
        )
    if asym or tcn_ca:  # 阶段三十二：两个新架构只定义在交易项打开的时间块路径上（多时点 / 并行选轮 / 曲线登记可用）；其余组合声明即报错
        unsupported = [
            name for name, given in (
                ("cs_loss（横截面损失）", cs_loss is not None), ("folds.time_decay_half_life_days（时间衰减）", decay is not None),
                ("训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）", not _training_switches_off(params)),
                ("弱信号滤网", rules.phase20), ("主动调仓日历", rules.decision_stride_days > 1),
                ("因果暴跌防线", rules.selloff), ("λ_f = λ_g = 0 的纯监督路径", not ca.enabled),
            ) if given
        ]
        if unsupported:
            raise ValueError(f"{params.model_kind} 不支持：{'、'.join(unsupported)}")
    if film:
        unsupported = [
            name for name, given in (
                ("cs_loss（横截面损失）", cs_loss is not None),
                ("训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）", not _training_switches_off(params)),
                ("弱信号滤网", rules.phase20), ("主动调仓日历", rules.decision_stride_days > 1),
                ("λ_f = λ_g = 0 的纯监督路径", not ca.enabled),
            ) if given
        ]
        if unsupported:
            raise ValueError(f"mlp_film_ctx 不支持：{'、'.join(unsupported)}")
    decay = checked_decay(decay)  # 阶段三十 Track 2：拟合段样本权重（None = 关闭）；与拟合段等长在拿到 fit 之后再核对一次
    if cs_attn:
        unsupported = [
            name for name, given in (
                ("trade_phases / select_by_trade（多时点）", trade_phases is not None), ("cs_loss（横截面损失）", cs_loss is not None),
                ("训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）", not _training_switches_off(params)),
                ("diagnostics.training_curves", curves),
                ("弱信号滤网", rules.phase20), ("主动调仓日历", rules.decision_stride_days > 1),
                ("λ_f = λ_g = 0 的纯监督路径", not ca.enabled),
            ) if given
        ]
        if unsupported:
            raise ValueError(f"mlp_cs_attn 不支持：{'、'.join(unsupported)}")
    # 阶段二十四 Track 0：训练 / 验证回放里的逐小时事后敞口观测是只读的，交易项的算式不读它——训练内回放把它关掉（Phase 23 登记追加 4：
    # 它让训练内回放的单块耗时多 20% ~ 50%）；最终的样本外评估回放在 pipeline 里继续用 params.rules（观测照常产出、覆盖完整）
    train_rules = dataclasses.replace(rules, execution_watch=False) if rules.execution_watch else rules
    if (
        rules.calibration is not None
        or rules.crash_guard is not None
        or rules.no_reversal
        or rules.decision_hours != 24
        or rules.signal_mode != bt.CS_DEMEAN
    ):
        raise ValueError(
            "交易成本感知训练只在 D0 规则上定义（无 D1 校准、无崩盘防线、不反手关闭、每日 UTC 00 决策、cs_demean）"
        )
    if ca.enabled and rules.decision_stride_days > 1:  # 阶段十八 P0：可导账本的交易项没有定义主动调仓日历下的成交；纯监督快速路径（λ_f = λ_g = 0）不回放，不受影响
        raise ValueError(
            "model.params.cost_aware 的交易项（λ_f / λ_g > 0）没有定义主动调仓日历下的可导账本："
            "decision_stride_days 只能配纯监督路径（λ_f = λ_g = 0）"
        )
    if ca.enabled and rules.phase20:  # 阶段二十：时间块的分块续跑会重置弱信号滤网的历史，交易项的可导账本没有定义它；纯监督快速路径不回放，不受影响
        raise ValueError(
            "model.params.cost_aware 的交易项（λ_f / λ_g > 0）没有定义弱信号滤网下的可导账本（时间块的分块续跑会重置滤网历史）："
            "trading.weak_entry_filter_quantile 只能配纯监督路径（λ_f = λ_g = 0）或零训练回放"
        )
    schedule = getattr(params, "train_schedule", None)  # 阶段十八 P1：训练安排（None = 全关，逐块按时间顺序，与阶段十六逐位相同）
    slope_fixed = bool(getattr(params, "short_slope_fixed", False))  # 阶段十九 P0：持空代理梯度符号修正（默认关闭 = 阶段十六原行为）
    shuffle = schedule is not None and schedule.shuffle_chunks
    if shuffle and ca.enabled:
        raise ValueError("cost_aware.shuffle_chunks 只配纯监督路径（λ_f = λ_g = 0）：交易项的可导账本按时间接力，块序不能乱")
    cs = cs_loss if (cs_loss is not None and cs_loss.enabled) else None  # 阶段十九 P1-B：横截面损失（None / 关闭 = 阶段十六原路径）
    if cs is not None and ca.enabled:
        raise ValueError("model.params.cs_loss 只配 cost_aware 的纯监督路径（λ_f = λ_g = 0）：交易项的可导账本不接受截面损失")
    if decay is not None and cs is not None:  # 阶段三十 Track 2：时间衰减与截面损失是两种拟合段加权，没有合成的口径
        raise ValueError("folds.time_decay_half_life_days 不与 model.params.cs_loss 同时使用")
    trade = trade_phases if (trade_phases is not None and trade_phases.enabled) else None  # 阶段二十二 P1：None / 全关 = 阶段十六原路径
    if trade is not None and not ca.enabled:
        raise ValueError("model.params.trade_phases / select_by_trade 只配交易项打开的 cost_aware 训练（λ_f / λ_g > 0）")
    started = time.perf_counter()
    table = world.table
    fit, val, test = ts.split_rows(table, world.codes, world.folds[fold], schedule, params.window.hold_hours)  # 阶段二十二-FIX P0-1：带版本的边界切分
    decay = checked_decay(decay, int(fit.size))
    target = table.y_fit
    if aux_labels is None:  # 阶段三十一-B：调用方（pipeline.fit_fold）已经算好同一份辅助标签时直接复用（同一函数、同一输入，逐位相同）
        aux_labels = forward_aux_labels(
            world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours
        )
    aux_targets = {name: aux_labels[name] for name in AUX_NAMES}
    tab = np.asarray(table.tab)
    if tab.ndim != 2 or tab.shape[0] != np.asarray(target).shape[0]:
        raise ValueError(
            f"表格特征必须是 [n, d] 且与主任务标签同行，得到 {tab.shape} 与 {np.asarray(target).shape}"
        )
    names = (
        list(params.table_feature_names)
        if getattr(params, "table_feature_names", None) is not None
        else None
    )
    if names is not None and len(names) != tab.shape[1]:
        raise ValueError(
            f"feature_names 有 {len(names)} 个名字，与表格特征的 {tab.shape[1]} 列对不上"
        )
    device = pick_device(spec.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    rows = np.concatenate([fit, val, test])
    n_fit, n_val = int(fit.size), int(val.size)
    seq_stats: dict[str, list[float]] | None = None
    if tcn_ca:  # 阶段三十二 Track 3：输入是 table.seq 聚合的滚动 4H 因果柱 [R, 6, 42]（零 28 维表格列）；标准化统计量只用拟合段（口径 K32-6）
        seq4 = tca.aggregate_4h_bars(np.asarray(table.seq)[rows])
        mu_seq, sigma_seq = seq_statistics(seq4, np.arange(n_fit))
        x_all = standardize_seq(seq4, mu_seq, sigma_seq, params.window)
        scaler, all_nan, in_features = None, [], tca.IN_CHANNELS * tca.SEQ_BARS
        seq_stats = {"mu": [float(v) for v in mu_seq], "sigma": [float(v) for v in sigma_seq], "valid_bar_share_fit": float(seq4[:n_fit, tca.IN_CHANNELS - 1, :].mean())}
    else:
        in_features = int(tab.shape[1])
        scaler = mlp.TableScaler.fit(
            tab, fit, params.window.table_clip, zero_unestimatable=True
        )  # 折内只用拟合段估计填补与标准化
        all_nan = [int(column) for column in np.flatnonzero(scaler.all_nan)]
        x_all = scaler.transform(tab[rows]).astype(np.float32)
    main_raw, mu_main, std_main = _scale_target(
        target, fit, (mlp.MAIN_CLIP_FLOOR, mlp.MAIN_CLIP_CEIL)
    )
    main_norm = (main_raw[rows] - mu_main) / (std_main + 1e-8)
    y_main = torch.from_numpy(
        np.where(np.isfinite(main_norm), main_norm, 0.0).astype(np.float32)
    )
    matrix = np.full((rows.size, len(AUX_NAMES)), np.nan, dtype=np.float64)
    aux_stats: dict[str, dict[str, float]] = {}
    for h, name in enumerate(AUX_NAMES):
        clipped, mu, std = _scale_target(aux_targets[name], fit, mlp.AUX_CLIPS[name])
        matrix[:, h] = (clipped[rows] - mu) / (std + 1e-8)
        aux_stats[name] = {"mu": mu, "std": std}
    y_aux = torch.from_numpy(np.nan_to_num(matrix, nan=0.0).astype(np.float32))
    x = torch.from_numpy(np.ascontiguousarray(x_all))
    x_fit, x_val, x_test = (
        x[:n_fit].to(device),
        x[n_fit : n_fit + n_val].to(device),
        x[n_fit + n_val :].to(device),
    )
    y_fit_main, y_val_main = y_main[:n_fit].to(device), y_main[n_fit : n_fit + n_val]
    sq_state: dict[str, Any] | None = None  # 阶段三十二 Track 2：挤空事件标签 / pos_weight（只在 mlp_asym_ls 上存在；其余模型 None、这一段不存在）
    if asym:
        if table.y_residual is None:
            raise ValueError("mlp_asym_ls 需要 cs_residual 标签（table.y_residual）：挤空事件标签的终点条件读原始残差标签 y_res_raw")
        mup = als.forward_mup_24h(world.dense, table.symbol_idx[rows], table.hour_idx[rows], window=params.window.hold_hours)
        e_sq_all = als.squeeze_labels(
            np.asarray(table.y_residual)[rows], mup, endpoint_gt=spec.endpoint_gt, path_mup_gt=spec.path_mup_gt
        )  # 1[(y_res_raw > 0.08) or (mup_24h > 0.12)]，任一缺失记 NaN（只屏蔽 BCE 项）
        pos_w, n_pos, n_neg = als.pos_weight(e_sq_all[:n_fit], spec.squeeze_pos_weight_cap)  # 只在拟合段估计（口径 K32-5）
        sq_state = {
            "labels": torch.from_numpy(np.nan_to_num(e_sq_all[:n_fit], nan=0.0).astype(np.float32)).to(device),
            "valid": torch.from_numpy(np.isfinite(e_sq_all[:n_fit])).to(device),
            "pos_weight": torch.tensor(float(pos_w), dtype=torch.float32, device=device),
            "pos_weight_fit": float(pos_w), "n_pos_fit": int(n_pos), "n_neg_fit": int(n_neg),
            "e_sq_test": e_sq_all[n_fit + n_val :],  # 测试段的实现标签：只供样本外 AUROC / Brier 的只读诊断
        }
    y_fit_aux = y_aux[:n_fit].to(device)
    mask_fit = np.isfinite(matrix)
    if curves:
        y_fit_np, y_val_np = (
            y_main[:n_fit].numpy(),
            y_main[n_fit : n_fit + n_val].numpy(),
        )
        aux_fit, aux_val = (
            (y_aux[:n_fit].numpy(), mask_fit[:n_fit]),
            (y_aux[n_fit : n_fit + n_val].numpy(), mask_fit[n_fit : n_fit + n_val]),
        )
    if film:  # 阶段三十 Track 3：构网时断言实际参数量与闭式一致（恰 10,501）
        model = fc.build_film_ctx(spec, in_features=in_features).to(device)
        n_params = mlp.trainable_params(model)
    elif cs_attn:  # 阶段二十四 Track 1B：构网时断言实际参数量与闭式一致；每行记下自己所在的截面号（同一个决策时点的入池合约是一个截面）
        model = csa.build_cs_attn(spec, in_features=in_features).to(device)
        n_params = mlp.trainable_params(model)
    elif asym:  # 阶段三十二 Track 2：多空解耦 + 挤空头网络（构网时断言恰 13,015；口径 K32-4）
        model = als.build_asym_ls(spec, in_features=in_features).to(device)
        n_params = mlp.trainable_params(model)
    elif tcn_ca:  # 阶段三十二 Track 3：滚动 4H 因果序列 TCN（构网时断言恰 16,365；口径 K32-6）
        model = tca.build_tcn_ca(spec).to(device)
        n_params = mlp.trainable_params(model)
    else:
        model = mlp.build_mlp(mlp.MLP_MULTITASK, spec, in_features=in_features).to(device)
        n_params = mlp.trainable_params(model)
        if n_params != mlp.param_count(mlp.MLP_MULTITASK, tab.shape[1], spec):
            raise RuntimeError(
                f"mlp_multitask 的实际参数量 {n_params} 与闭式 {mlp.param_count(mlp.MLP_MULTITASK, tab.shape[1], spec)} 不一致"
            )
    splits: dict[str, tuple[Any, np.ndarray]] = {"fit": (x_fit, fit), "val": (x_val, val), "test": (x_test, test)}

    def forward_rows(part: str, selector: "torch.Tensor") -> "torch.Tensor":
        """按行组织的一次前向（``selector`` 在 ``part`` 这一段里选行）：``mlp_cs_attn`` 连同每行的截面号一起交给模型（它自己补零拼成 [T, N, D]）；
        ``mlp_film_ctx`` 另带本行的标准化市场上下文。"""
        x_part = splits[part][0]
        if film:
            return model(x_part[selector], sections[part][selector], ctx[part][selector])
        return model(x_part[selector], sections[part][selector]) if cs_attn else model(x_part[selector])

    def predict_part(part: str) -> np.ndarray:
        """``eval`` 模式、不带梯度地预测一整段：``mlp_cs_attn`` 按截面补零拼批、``mlp_film_ctx`` 带上下文按截面切批（一个截面永不拆开；结果与批的切法无关）。"""
        x_part = splits[part][0]
        if film:
            return fc.predict_sections(model, x_part, section_ids[part], ctx[part], device)
        if not cs_attn:
            return _predict(model, x_part, device)
        return csa.predict_sections(model, x_part, section_ids[part], device)

    section_ids: dict[str, np.ndarray] = {}
    sections: dict[str, Any] = {}
    ctx: dict[str, Any] = {}
    if cs_attn:
        section_ids = {name: csa.section_ids(table.hour_idx[rows_of]) for name, (_, rows_of) in splits.items()}
        sections = {name: torch.from_numpy(values).to(device) for name, values in section_ids.items()}
    raw_ctx: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ctx_stats: tuple[np.ndarray, np.ndarray] | None = None
    if film:  # 阶段三十 Track 3：每行的截面号 + 5 维市场上下文（同一决策时点的原始未标准化特征上算；标准化统计量只用拟合段的行，口径 K30-12）
        columns = fc.context_columns(names)
        raw_ctx = {name: fc.raw_section_context(tab[rows_of], table.hour_idx[rows_of], columns) for name, (_, rows_of) in splits.items()}
        ctx_stats = fc.fit_standardization(raw_ctx["fit"][1][raw_ctx["fit"][0]])
        section_ids = {name: pair[0] for name, pair in raw_ctx.items()}
        sections = {name: torch.from_numpy(values).to(device) for name, values in section_ids.items()}
        ctx = {
            name: torch.from_numpy(fc.standardize_context(pair[1], *ctx_stats)[pair[0]].astype(np.float32)).to(device)
            for name, pair in raw_ctx.items()
        }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dense, pools, cost = (
        world.dense,
        dict(world.universe.pools),
        params.cost.levels[params.cost.base_tag],
    )
    chunk_phases = (0,) if trade is None else trade.hours
    chunks = prepare_chunks(
        build_chunks(table.hour_idx[fit], panel_start_day(dense), ca.chunk_days, phases=chunk_phases),
        table,
        fit,
        mask_fit[:n_fit],
        device,
        replay=ca.enabled,  # 阶段十七-ENG：λ_f = λ_g = 0 的纯监督快速路径不准备回放专用输入（与完整路径的监督项逐位相同）
        phases=chunk_phases,
    )
    seal = (
        dense.hour_index(world.folds[fold].val_start)
        if hasattr(world.folds[fold], "val_start")
        else (
            int(table.hour_idx[np.concatenate([val, test])].min())
            if val.size + test.size
            else dense.n_hours
        )
    )
    if (
        chunks and chunks[-1].chunk.end >= seal
    ):  # 封存断言：时间块的回放只读拟合段的小时
        raise ValueError(
            f"时间块回放读到了验证 / 测试段的小时（最后一块到 {chunks[-1].chunk.end}，验证段从 {seal} 起）"
        )
    n_aux = len(AUX_NAMES)
    decay_t = None if decay is None else torch.from_numpy(decay.astype(np.float32)).to(device)  # 阶段三十 Track 2：拟合段样本权重（float32，与目标同精度）
    chunk_w = (
        {} if decay is None else {id(item): float(decay[np.asarray(item.chunk.positions)].mean()) for item in chunks}
    )  # 每块拟合样本的平均权重 w_chunk_mean：交易项按它同比例缩放（规格书 4.1 节；块序打乱时按键取，不依赖枚举下标）
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale, best_cost = float("inf"), 0, None, 0, None
    identity_max = 0.0
    cs_weighted = cs is not None and cs.vol_weight_mode == csl.VOL_INV_SIGMA
    cs_ic = cs is not None and cs.lambda_ic > 0.0
    cs_fit_inputs: list[dict[str, Any]] = []
    cs_val_weights_np: np.ndarray | None = None
    cs_val_prep: dict[str, Any] | None = None
    alt_best_criterion, alt_best_epoch, alt_best_state = float("inf"), 0, None
    if cs is not None:  # 每块与验证段的截面静态量：只用折内拟合段 / 验证段自己的输入，不读测试段
        for item in chunks:
            rows_c = fit[item.chunk.positions]
            hours_c, sigma_c, raw_c = table.hour_idx[rows_c], table.sigma_day[rows_c], main_raw[rows_c]
            prep_c = csl.prepare_sections(hours_c, raw_c, sigma_c)
            cs_fit_inputs.append({
                "weights": torch.from_numpy(csl.section_weights(sigma_c, hours_c).astype(np.float32)).to(device) if cs_weighted else None,
                "ic": csl.sections_to_torch(prep_c, device) if cs_ic else None,
                "n_sections": int(prep_c["n_sections"]), "n_valid_sections": int(prep_c["n_valid_sections"]),
                "n_degenerate": int(prep_c["n_degenerate"]),
            })
        val_rows_c = np.asarray(val)
        cs_val_prep = csl.prepare_sections(table.hour_idx[val_rows_c], main_raw[val_rows_c], table.sigma_day[val_rows_c])
        cs_val_weights_np = (
            csl.section_weights(table.sigma_day[val_rows_c], table.hour_idx[val_rows_c]) if cs_weighted else None
        )

    def loss_of(
        out: "torch.Tensor", index: "torch.Tensor", picks: tuple
    ) -> "torch.Tensor":
        """一块的监督项：与 :func:`src.indep_ai.models_mlp.fit_predict_mlp` 的 ``loss_of`` 同一算式（整块作一个批）。

        阶段三十 Track 2（``decay`` 给出时）：主头与每个辅助头各按自己的有效样本加权（``Σ(w × loss) / Σw``）；不给时算式逐位不变。"""
        padded, counts = picks
        if decay_t is None:
            total = F.smooth_l1_loss(out[:, 0], y_fit_main[index], beta=spec.smooth_l1_beta)
        else:
            total = weighted_smooth_l1(out[:, 0], y_fit_main[index], decay_t[index], spec.smooth_l1_beta)
        yb_aux, used = None, False
        for h in range(n_aux):
            count = int(counts[0, h])
            if count:
                if not used:
                    yb_aux, used = y_fit_aux[index], True
                if decay_t is None:
                    total = total + spec.aux_weight * F.smooth_l1_loss(
                        out[padded[0, h, :count], h + 1],
                        yb_aux[padded[0, h, :count], h],
                        beta=spec.smooth_l1_beta,
                    )
                else:
                    rows_h = padded[0, h, :count]
                    total = total + spec.aux_weight * weighted_smooth_l1(out[rows_h, h + 1], yb_aux[rows_h, h], decay_t[rows_h], spec.smooth_l1_beta)
        return total

    def cs_loss_of(out: "torch.Tensor", chunk_i: int, index: "torch.Tensor") -> "torch.Tensor":
        """阶段十九 P1-B：一块的监督项（P；V 时主头权重 u 截面归一后加权 SmoothL1；I 时另加 lambda_ic × 截面 Pearson IC 损失）。"""
        extra = cs_fit_inputs[chunk_i]
        if extra["weights"] is not None:
            element = F.smooth_l1_loss(out[:, 0], y_fit_main[index], beta=spec.smooth_l1_beta, reduction="none")
            total = (element * extra["weights"]).mean()
        else:
            total = F.smooth_l1_loss(out[:, 0], y_fit_main[index], beta=spec.smooth_l1_beta)
        padded, counts = chunks[chunk_i].picks
        yb_aux, used = None, False
        for h in range(n_aux):
            count = int(counts[0, h])
            if count:
                if not used:
                    yb_aux, used = y_fit_aux[index], True
                total = total + spec.aux_weight * F.smooth_l1_loss(
                    out[padded[0, h, :count], h + 1], yb_aux[padded[0, h, :count], h], beta=spec.smooth_l1_beta,
                )
        if extra["ic"] is not None:
            pred_ret = out[:, 0].double() * std_main + mu_main
            total = total + cs.lambda_ic * csl.torch_ic_loss(pred_ret, extra["ic"])
        return total

    def asym_loss_of(out: "torch.Tensor", index: "torch.Tensor", picks: tuple) -> "torch.Tensor":
        """阶段三十二 Track 2（口径 K32-5）一块的监督项：``mean(w_asym · SmoothL1(ŷ_dir, y_main)) + aux_weight × 各辅助头
        + squeeze_loss_weight × BCEWithLogits(z_sq, e_sq, pos_weight_fit)``；``w_asym = 1 + (right_weight − 1) · e_sq · 1[ŷ_dir.detach() < y_main]``
        （挤空事件只做多任务监督、不反向篡改 ŷ_dir）；块内没有有效挤空标签时 BCE 项为 0。"""
        padded, counts = picks
        labels, valid = sq_state["labels"][index], sq_state["valid"][index]
        under = (out[:, 0].detach() < y_fit_main[index]).to(torch.float32) * labels
        weights = 1.0 + (spec.asym_right_weight - 1.0) * under
        total = (weights * F.smooth_l1_loss(out[:, 0], y_fit_main[index], beta=spec.smooth_l1_beta, reduction="none")).mean()
        yb_aux, used = None, False
        for h in range(n_aux):
            count = int(counts[0, h])
            if count:
                if not used:
                    yb_aux, used = y_fit_aux[index], True
                total = total + spec.aux_weight * F.smooth_l1_loss(
                    out[padded[0, h, :count], h + 1], yb_aux[padded[0, h, :count], h], beta=spec.smooth_l1_beta,
                )
        if bool(valid.any()):
            total = total + spec.squeeze_loss_weight * F.binary_cross_entropy_with_logits(
                out[valid, als.SQ_COL], labels[valid], pos_weight=sq_state["pos_weight"]
            )
        return total

    fit_index = last_valid_index(dense) if ca.enabled and fast_fit_enabled() else None
    val_inputs, val_window = _validation_inputs(world, table, val, device, trade, fold)  # 阶段二十二 P1：select_by_trade 的验证窗相位输入（其余为空）
    order_rng = np.random.default_rng(seed) if shuffle else None  # 打乱块序用独立的生成器：不动 torch / numpy 的全局随机数流（关闭时逐位不变）
    for epoch in range(1, spec.max_epochs + 1):
        clock = time.perf_counter()
        states: dict[int, bt.BacktestState | None] = {}  # 每轮从同一初始状态起（各相位各一份账户状态）；训练末状态从不交给验证 / 测试
        sums = {
            "lpred": 0.0,
            "g": 0.0,
            "f": 0.0,
            "n_fills": 0,
            "n_decision_fills": 0,
            "slope": 0.0,
            "days": 0.0,
            "rows": 0.0,
        }
        if slope_fixed:  # 阶段十九 P0 只读梯度诊断（开关关闭时不出现；旧路径的 history 与登记逐字节不变）
            sums["grad"] = {
                "pred_sq": 0.0, "fee_sq": 0.0, "gross_sq": 0.0,  # 每块每轮梯度范数平方之和
                "dot_pf": 0.0, "dot_pg": 0.0, "dot_fg": 0.0,  # 两两点积之和
                "n_steps": 0, "n_clipped": 0,
                "fill_long": 0, "fill_short": 0, "fill_flat": 0,
                "decision_long": 0, "decision_short": 0, "decision_flat": 0,
            }
        for chunk_i, item in enumerate(chunks if order_rng is None else [chunks[k] for k in ts.chunk_order(order_rng, len(chunks), shuffle=True)]):  # 阶段十八 P1：可打乱块序
            model.train()
            index = item.index
            out = forward_rows("fit", index)
            if asym:  # 阶段三十二 Track 2：非对称右尾主损失 + 挤空 BCE（口径 K32-5）
                pred_loss = loss = asym_loss_of(out, index, item.picks)
            elif cs is None:
                pred_loss = loss = loss_of(out, index, item.picks)
            else:
                pred_loss = loss = cs_loss_of(out, chunk_i, index)
            fee_term = gross_term = None
            sums["lpred"] += float(loss.detach()) * item.rows
            sums["rows"] += item.rows
            if ca.enabled:
                model.eval()  # 交易项的预测不经过 Dropout：不消耗随机数，四场的随机数流逐位相同
                fee_terms, gross_terms, phase_sums = [], [], {}
                for ph in item.phase_inputs:  # 单时点：只有相位 0 一个输入，与阶段十六的路径逐步相同；六时点：各相位自己的账本与账户状态，交易项等权平均
                    raw = forward_rows("fit", ph.decisions)[:, 0].double() * std_main + mu_main
                    means = (
                        torch.zeros(
                            int(ph.counts.numel()), dtype=torch.float64, device=device
                        ).index_add_(0, ph.group, raw)
                        / ph.counts
                    )
                    entry_equity, entry_unrealized, carried = _state_equity(states.get(ph.hour), rules)
                    trace: list[tuple] = []
                    result = bt.run_backtest(
                        dense,
                        pools,
                        bt.Predictions(
                            ph.hours, ph.symbols, raw.detach().cpu().numpy(), ph.sigma
                        ),
                        train_rules,
                        cost,
                        start=dense.time_of(item.chunk.start),
                        end=dense.time_of(item.chunk.end),
                        init_state=states.get(ph.hour), _fit_valid_index=fit_index,
                        return_state=True,
                        decision_trace=trace,
                        phase_hours=None if ph.hour == 0 else (ph.hour,),  # 阶段二十二 P1：该相位每天只在 ph.hour 决策（相位 0 = 主回测口径）
                    )
                    terms = chunk_cost(
                        dense,
                        result,
                        result.decision_trace,
                        ph.keys,
                        raw - means[ph.group],
                        rules,
                        ca,
                        entry_equity=entry_equity,
                        entry_unrealized=entry_unrealized,
                        carried=carried,
                        short_slope_fixed=slope_fixed,
                        phase=ph.hour, fast_fit=fit_index is not None,
                    )
                    states[ph.hour] = result.state
                    exact = terms.exact
                    fee_terms.append(ca.lambda_fee * terms.f)
                    gross_terms.append(-ca.lambda_gross * terms.g)
                    sums["g"] += exact["g"] * exact["n_days"]
                    sums["f"] += exact["f"] * exact["n_days"]
                    sums["days"] += exact["n_days"]
                    sums["n_fills"] += exact["n_fills"]
                    sums["n_decision_fills"] += exact["n_decision_fills"]
                    sums["slope"] += exact["slope_abs_sum"]
                    identity_max = max(
                        identity_max, exact["identity_g"], exact["identity_f"]
                    )
                    if slope_fixed:
                        counts_dirs = exact["direction_counts"]
                        for side in ("long", "short", "flat"):
                            sums["grad"][f"fill_{side}"] += int(counts_dirs["fills"][side])
                            sums["grad"][f"decision_{side}"] += int(counts_dirs["decisions"][side])
                    if len(item.phase_inputs) > 1:  # 阶段二十二 P1 只读登记：各相位的日频读数（单时点路径不出现）
                        phase_sums[str(ph.hour)] = {"g": exact["g"] * exact["n_days"], "f": exact["f"] * exact["n_days"], "n_days": exact["n_days"],
                                                   "n_fills": exact["n_fills"], "n_decision_fills": exact["n_decision_fills"]}
                fee_term, gross_term = _sum(fee_terms) / len(fee_terms), _sum(gross_terms) / len(gross_terms)  # 六路等权（单时点时除以 1，逐位不变）
                if decay is None:
                    loss = loss + fee_term + gross_term
                else:  # 阶段三十 Track 2：交易项乘以该块拟合样本的平均权重（与 L_pred 同量纲、同比例缩放）
                    loss = loss + chunk_w[id(item)] * (fee_term + gross_term)
                if phase_sums:
                    sums["phases"] = _merge_phase_sums(sums.get("phases"), phase_sums)
            optimizer.zero_grad(set_to_none=True)
            if slope_fixed:  # 阶段十九 P0 只读梯度诊断：裁剪前，三项对共享层最后一层（trunk.fc2 的权重与偏置）的梯度
                shared = list(_shared_layer(model, params.model_kind).parameters())

                def _flat(loss_term, _shared=shared, _device=device):
                    if loss_term is None:
                        return torch.zeros(sum(p.numel() for p in _shared), dtype=torch.float64, device=_device)
                    grads = torch.autograd.grad(loss_term, _shared, retain_graph=True, allow_unused=True)
                    parts = [torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for g, p in zip(grads, _shared, strict=True)]
                    return torch.cat(parts).double()

                z, v_fee, v_gross = _flat(pred_loss), _flat(fee_term), _flat(gross_term)
                sums["grad"]["pred_sq"] += float(z.pow(2).sum())
                sums["grad"]["fee_sq"] += float(v_fee.pow(2).sum())
                sums["grad"]["gross_sq"] += float(v_gross.pow(2).sum())
                sums["grad"]["dot_pf"] += float((z * v_fee).sum())
                sums["grad"]["dot_pg"] += float((z * v_gross).sum())
                sums["grad"]["dot_fg"] += float((v_fee * v_gross).sum())
                sums["grad"]["n_steps"] += 1
            loss.backward()
            pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            if slope_fixed and float(pre_clip) > spec.grad_clip:
                sums["grad"]["n_clipped"] += 1
            optimizer.step()
        val_out = predict_part("val")
        val_loss = huber_loss(val_out[:, 0], y_val_main.numpy(), spec.smooth_l1_beta)
        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": sums["lpred"] / max(int(sums["rows"]), 1),
            "val_loss": val_loss,
        }
        if cs is not None:  # 阶段十九 P1-B：早停对照（只凭验证段选轮；不改上面的主选轮）
            ones = np.ones(int(y_val_main.numel()), dtype=np.float64)
            val_main_w = csl.numpy_weighted_smooth_l1(
                val_out[:, 0], y_val_main.numpy(), cs_val_weights_np if cs_val_weights_np is not None else ones, spec.smooth_l1_beta,
            )
            val_ic_info = csl.numpy_ic_loss(val_out[:, 0] * std_main + mu_main, cs_val_prep)
            val_ic = val_ic_info["loss"]
            alt_criterion = val_main_w + csl.VAL_SELECT_IC_COEF * (0.0 if val_ic is None else val_ic)
            improved = alt_criterion < alt_best_criterion
            if improved:
                alt_best_criterion, alt_best_epoch = alt_criterion, epoch
                alt_best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            entry["cs"] = {"val_main": val_main_w, "val_ic": val_ic, "alt": alt_criterion, "alt_best": bool(improved)}
        if trade is not None and trade.select_by_trade:  # 阶段二十二 P1：验证窗上逐相位实际回放（eval 模式、不带梯度、从空仓起）
            val_fees, val_gross, val_fills = _validation_trade_terms(
                train_rules, ca, model, x_val, std_main, mu_main, device, dense, pools, cost, val_inputs, val_window,
                fit_index=fit_index, rows_forward=(lambda selector: forward_rows("val", selector)) if film else None,  # 阶段三十 Track 3：截面号 + 上下文一起交给模型
            )
            trade_criterion = val_loss + float(np.mean([ca.lambda_fee * f - ca.lambda_gross * g for f, g in zip(val_fees, val_gross, strict=True)]))
            improved = trade_criterion < alt_best_criterion  # 平局取最早（NaN 永远不会更小）
            if improved:
                alt_best_criterion, alt_best_epoch = trade_criterion, epoch
                alt_best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            entry["trade_select"] = {"f": val_fees, "g": val_gross, "n_fills": val_fills, "criterion": trade_criterion, "alt_best": bool(improved)}
        if slope_fixed:  # 阶段十九 P0 只读梯度诊断（开关关闭时不出现）
            g = sums["grad"]
            n = max(int(g["n_steps"]), 1)
            np_s, nf_s, ng_s = g["pred_sq"] / n, g["fee_sq"] / n, g["gross_sq"] / n

            def _cos(dot: float, a: float, b: float) -> float | None:
                if a <= 0.0 or b <= 0.0:
                    return None
                return float(max(-1.0, min(1.0, dot / math.sqrt(a * b))))

            entry["grad_terms"] = {
                "n_steps": int(g["n_steps"]), "n_clipped": int(g["n_clipped"]),
                "clip_rate": float(g["n_clipped"]) / n,
                "norm_pred": math.sqrt(np_s), "norm_fee": math.sqrt(nf_s), "norm_gross": math.sqrt(ng_s),
                "cos_pred_fee": _cos(g["dot_pf"] / n, np_s, nf_s),
                "cos_pred_gross": _cos(g["dot_pg"] / n, np_s, ng_s),
                "cos_fee_gross": _cos(g["dot_fg"] / n, nf_s, ng_s),
                "directions": {
                    "fills": {k: int(g[f"fill_{k}"]) for k in ("long", "short", "flat")},
                    "decisions": {k: int(g[f"decision_{k}"]) for k in ("long", "short", "flat")},
                },
            }
        if ca.enabled:
            entry["cost"] = {
                "g": sums["g"] / sums["days"],
                "f": sums["f"] / sums["days"],
                "n_fills": int(sums["n_fills"]),
                "n_decision_fills": int(sums["n_decision_fills"]),
                "slope_abs_sum": sums["slope"],
                "lpred": sums["lpred"] / max(int(sums["rows"]), 1),
                **({"phases": {hour: {**part, "g": part["g"] / part["n_days"], "f": part["f"] / part["n_days"]} for hour, part in sums["phases"].items()}}
                   if "phases" in sums else {}),  # 阶段二十二 P1：各相位的日频均值（单时点路径不出现）
            }
        if curves:
            entry["fit"] = _segment_curve(
                predict_part("fit") if film else _predict(model, x_fit, device),  # 阶段三十 Track 3：带截面号与上下文预测（其余模型逐位不变）
                y_fit_np,
                aux_fit[0],
                aux_fit[1],
                int(np.isfinite(main_norm[:n_fit]).sum()),
                spec,
                mlp.MLP_MULTITASK,
            )
            entry["val"] = _segment_curve(
                val_out,
                y_val_np,
                aux_val[0],
                aux_val[1],
                int(np.isfinite(main_norm[n_fit : n_fit + n_val]).sum()),
                spec,
                mlp.MLP_MULTITASK,
            )
        entry["seconds"] = time.perf_counter() - clock
        history.append(entry)
        if val_loss < best_loss:  # NaN 永远不会更小
            best_loss, best_epoch, stale, best_cost = (
                val_loss,
                epoch,
                0,
                entry.get("cost"),
            )
            best_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= spec.patience:
                break
    if best_state is None:  # 验证损失全程 NaN：保留末轮权重并如实记录
        best_state = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }
    model.load_state_dict(best_state)
    pred_test = predict_part("test")[:, 0] * std_main + mu_main
    asym_info: dict[str, Any] | None = None  # 阶段三十二 Track 2：拟合段因果常数 τ_fit,80 / c_fit（R1 与并行检查点 R2 各一份）与样本外 AUROC / Brier（只读诊断）
    squeeze_prob: np.ndarray | None = None
    if asym:
        assert sq_state is not None
        squeeze_prob, r1 = _asym_fold_state(predict_part, std_main, mu_main, spec)
        asym_info = {
            "pos_weight_fit": sq_state["pos_weight_fit"], "n_pos_fit": sq_state["n_pos_fit"], "n_neg_fit": sq_state["n_neg_fit"],
            "endpoint_gt": spec.endpoint_gt, "path_mup_gt": spec.path_mup_gt, "kappa": spec.gate_kappa, "fit_quantile": spec.gate_fit_quantile,
            "r1": r1, "r2": None,
            "oos": {
                "auroc": als.auroc(squeeze_prob, sq_state["e_sq_test"]), "brier": als.brier(squeeze_prob, sq_state["e_sq_test"]),
                "n_valid": int(np.isfinite(sq_state["e_sq_test"]).sum()), "n_pos": int((sq_state["e_sq_test"] == 1.0).sum()),
                "mean_p_sq": float(np.mean(squeeze_prob)),
            },
        }
    tcn_info: dict[str, Any] | None = None
    if tcn_ca:  # 阶段三十二 Track 3 只读诊断：聚合与标准化的逐折登记
        assert seq_stats is not None
        tcn_info = {
            "n_bars": tca.SEQ_BARS, "bar_hours": tca.BAR_HOURS, "receptive_field_bars": tca.RECEPTIVE_FIELD_BARS, "channels": tca.CHANNELS,
            "dilations": list(tca.DILATIONS), "kernel": tca.KERNEL, "clip_r_4h": tca.CLIP_R_4H, "clip_funding_4h": tca.CLIP_FUNDING_4H,
            "min_valid_1h_per_bar": tca.MIN_VALID_PER_BAR, "seq_stats": seq_stats, "rule": tca.RULE_TEXT,
        }
    film_info: dict[str, Any] | None = None
    if film:  # 阶段三十 Track 3 只读诊断（口径 K30-12）：abs(tanh(cs_alpha)) 的均值 / 最大；测试段的 FiLM 调制量按原始市场上下文分组
        model.eval()
        with torch.no_grad():
            _, gamma, beta = model(x_test, sections["test"], ctx["test"], return_modulation=True)
        alpha = model.cs_alpha.detach()
        film_info = {
            "cs_alpha_abs_mean": float(torch.tanh(alpha).abs().mean()), "cs_alpha_abs_max": float(torch.tanh(alpha).abs().max()),
            "n_params_added": int(n_params - mlp.param_count(mlp.MLP_MULTITASK, in_features, spec)),
            "ctx_names": list(fc.CTX_NAMES), "standardization": {"mean": [float(v) for v in ctx_stats[0]], "std": [float(v) for v in ctx_stats[1]]},
            "test": fc.modulation_groups(
                section_ids["test"], (fc.MOD_SCALE * torch.tanh(gamma)).cpu().numpy(), (fc.MOD_SCALE * torch.tanh(beta)).cpu().numpy(), raw_ctx["test"][1]
            ),
        }
    cs_alt_pred: np.ndarray | None = None
    cs_info: dict[str, Any] | None = None
    trade_info: dict[str, Any] | None = None
    squeeze_prob_alt: np.ndarray | None = None
    if trade is not None and trade.select_by_trade:  # 阶段二十二 P1：并行检查点（交易项选轮）的测试预测——主选轮权重先还原，再还原对照权重；两种方式不拼接
        visited = [item for item in history if "trade_select" in item]
        if alt_best_state is not None:
            model.load_state_dict(alt_best_state)
            cs_alt_pred = predict_part("test")[:, 0] * std_main + mu_main  # 阶段三十 Track 3：predict_part 对其余模型就是 _predict（逐位不变）
            if asym:  # 阶段三十二 Track 2：并行检查点的挤空概率与它自己的拟合段常数（R2 附表用）
                assert asym_info is not None
                squeeze_prob_alt, asym_info["r2"] = _asym_fold_state(predict_part, std_main, mu_main, spec)
        else:
            cs_alt_pred = pred_test.copy()
            squeeze_prob_alt = None if squeeze_prob is None else squeeze_prob.copy()
        model.load_state_dict(best_state)
        best_visit = visited[alt_best_epoch - 1] if visited and 1 <= alt_best_epoch <= len(visited) else None
        trade_info = {
            "alt_best_epoch": alt_best_epoch, "huber_best_epoch": best_epoch, "diverged": alt_best_epoch != best_epoch,
            "alt_best_criterion": None if alt_best_criterion == float("inf") else alt_best_criterion,
            "criterion_at_huber_best": None if not visited or not 1 <= best_epoch <= len(visited) else visited[best_epoch - 1]["trade_select"]["criterion"],
            "val_window": {"start": val_window[0], "end": val_window[1], "n_days": (val_window[1] - val_window[0] + 1) / 24.0},
            "val_decisions": {str(inp.hour): int(np.asarray(inp.hours).size) for inp in val_inputs},
            "val_fills": None if best_visit is None else {str(inp.hour): int(count) for inp, count in zip(val_inputs, best_visit["trade_select"]["n_fills"], strict=True)},
        }
    if cs is not None:  # 阶段十九 P1-B：并行选轮对照的测试预测（主选轮权重先还原，再还原对照权重；两种方式不拼接）
        if alt_best_state is not None:
            model.load_state_dict(alt_best_state)
            cs_alt_pred = _predict(model, x_test, device)[:, 0] * std_main + mu_main
        else:
            cs_alt_pred = pred_test.copy()
        sel = [e for e in history if "cs" in e]
        at_best = sel[best_epoch - 1] if sel and 1 <= best_epoch <= len(sel) else None
        cs_info = {
            "vol_weight_mode": cs.vol_weight_mode, "lambda_ic": cs.lambda_ic,
            "n_fit_sections": int(sum(e["n_sections"] for e in cs_fit_inputs)),
            "n_fit_valid_sections": int(sum(e["n_valid_sections"] for e in cs_fit_inputs)),
            "n_fit_degenerate_sections": int(sum(e["n_degenerate"] for e in cs_fit_inputs)),
            "n_val_sections": int(cs_val_prep["n_sections"]),
            "n_val_valid_sections": int(cs_val_prep["n_valid_sections"]),
            "n_val_degenerate_sections": int(cs_val_prep["n_degenerate"]),
            "val_loss_weighted": None if at_best is None else at_best["cs"]["val_main"],
            "val_ic_loss": None if at_best is None else at_best["cs"]["val_ic"],
            "alt_best_epoch": alt_best_epoch,
            "alt_best_criterion": None if alt_best_criterion == float("inf") else alt_best_criterion,
        }
    info: dict[str, Any] = {
        **device_info(device),
        "model": params.model_kind,
        "n_params": n_params,
        "n_features": in_features,
        "best_epoch": best_epoch,
        "n_epochs": len(history),
        "val_loss": None if best_loss == float("inf") else best_loss,
        "history": history,
        "n_fit": n_fit,
        "n_val": n_val,
        "n_test": int(test.size),
        "seed": seed,
        "seconds": time.perf_counter() - started,
        "peak_rss_mb": peak_rss_mb(),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() // 2**20)
        if device == "cuda"
        else None,
        "target_stats": {"main": {"mu": mu_main, "std": std_main}, **aux_stats},
        "all_nan_columns": all_nan,
        "all_nan_feature_names": None
        if names is None
        else [names[column] for column in all_nan],
        "feature_names": names,
        "resident_mb": (x_fit.nbytes + y_fit_main.nbytes + y_fit_aux.nbytes) / 2**20,
        **({"cs_loss": cs_info} if cs_info is not None else {}),
        **({"film_ctx": film_info} if film_info is not None else {}),  # 阶段三十 Track 3：体制内化 FiLM 的只读诊断（其余模型没有这个键）
        **({"asym_ls": asym_info} if asym_info is not None else {}),  # 阶段三十二 Track 2：拟合段常数与样本外挤空头诊断（其余模型没有这个键）
        **({"tcn_ca": tcn_info} if tcn_info is not None else {}),  # 阶段三十二 Track 3：聚合 / 标准化的逐折登记（其余模型没有这个键）
        "cost_aware": {
            **({"short_slope_fixed": True} if slope_fixed else {}),
            **({"time_decay": {"half_life_days": float(params.folds.time_decay_half_life_days), "w_min": float(decay.min()), "w_max": float(decay.max()),
                               "chunk_mean_min": float(min(chunk_w.values())), "chunk_mean_max": float(max(chunk_w.values()))}}
               if decay is not None else {}),  # 阶段三十 Track 2：拟合段样本权重的逐折登记（只描述；关闭时没有这个键，旧登记逐字节不变）
            "lambda_fee": ca.lambda_fee,
            "lambda_gross": ca.lambda_gross,
            "chunk_days": ca.chunk_days,
            "return_scale": ca.return_scale,
            "surrogate_tau": ca.surrogate_tau,
            "surrogate_tau_deadband": ca.surrogate_tau_deadband,
            "n_chunks": len(chunks),
            "n_decision_rows": int(sum(item.n_decisions for item in chunks)),
            "identity_max": identity_max,
            "best": best_cost,
            "last": history[-1].get("cost") if history else None,
            **({"execution": {"deadband_post_scale": rules.deadband_post_scale, "order_risk_review": rules.order_risk_review,
                              "order_review_conservative": rules.order_review_conservative}}
               if ca.enabled and (rules.deadband_post_scale or rules.order_risk_review) else {}),  # 阶段二十：训练内回放用到的 P0 执行开关（交易项关闭或全关时不出现，旧登记逐字节不变）
            **({"grad_terms": _aggregate_grad_terms(history)} if slope_fixed else {}),
            **({"trade_phases": {"hours": [int(hour) for hour in trade.hours], **({"select_by_trade": trade_info} if trade_info is not None else {})}}
               if trade is not None else {}),  # 阶段二十二 P1：六时点交易项与并行选轮（全关时没有这个键，旧登记逐字节不变）
        },
    }
    if curves:
        info["curve_best"] = (
            None
            if not history or not 1 <= best_epoch <= len(history)
            else {"epoch": best_epoch, **history[best_epoch - 1]}
        )
    if asym:  # 阶段三十二 Track 2：主检查点 / 并行检查点的测试段挤空概率随 FoldFit 一起交给流水线（落盘 squeeze_probs_<组>.parquet）
        return _P32FoldFit(
            pred_test=pred_test.astype(np.float64), info=info, model=None, pred_test_alt=None if cs_alt_pred is None else cs_alt_pred.astype(np.float64),
            squeeze_prob=None if squeeze_prob is None else squeeze_prob.astype(np.float64),
            squeeze_prob_alt=None if squeeze_prob_alt is None else squeeze_prob_alt.astype(np.float64),
        )
    if cs is not None or (trade is not None and trade.select_by_trade):  # 并行选轮对照的测试预测（阶段十九 P1-B / 阶段二十二 P1；子类字段，不改 dataset.py 的冻结 FoldFit）
        return _CsFoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None, pred_test_alt=cs_alt_pred.astype(np.float64))
    return FoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None)


GATE_STD_NOTE = (
    "std = 该折全部测试样本（时间 × 币种）的总体标准差（时间离散与币间离散混在一起）；cross_sectional_std_mean = 先在每个决策时点上跨"
    "有效币种算权重的总体标准差（单币截面记 NaN、不计入平均），再对有效时点取算术平均；temporal_mean_std = 先算每个决策时点上的截面均值，"
    "再算该均值序列跨时间的总体标准差（全部时点）"
)


def multiscale_early_stopping_loss(hubers: Sequence[float], gate: bool) -> float:
    """``mlp_multiscale`` 的早停量（口径 K28-9；阶段三十 D01 抽成纯函数、算式逐位不变）：``head_24h`` = 验证段 24H 头的 Huber；
    ``scale_gate``（``gate`` 为真）= 24H / 72H / 168H 三头验证 Huber 的算术平均——与训练曲线小节里的「24H 主头损失」不是同一个量。"""
    return float(hubers[0]) if not gate else float(np.mean(hubers))


def gate_weight_dispersion(weights: Any, hour_idx: Any) -> dict[str, Any]:
    """阶段三十 Step 0 的外审缺陷 D02（docs/PHASE30_TASK_SPEC.md 2.1 节）：把 ``mlp_multiscale`` 测试段门控权重 ``[n, H]`` 的离散度拆成
    「同截面币间」与「时序」两个口径。``hour_idx`` 是每一行的决策时点（相同时点 = 同一个截面）。逐列返回：

    * ``cross_sectional_std_mean``：每个截面上（成员数 >= 2）权重的总体标准差，再对有效截面取算术平均；没有有效截面记 NaN；
    * ``temporal_mean_std``：每个截面（成员数 >= 1）的权重均值序列的总体标准差；
    * ``n_sections`` / ``n_single_member_sections``：截面数与单币截面数。纯函数、只描述，不改任何预测。"""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"gate_weight_dispersion 需要 [n, H] 的权重，得到 {w.shape}")
    hours = np.asarray(hour_idx, dtype=np.int64)
    if hours.ndim != 1 or hours.size != w.shape[0]:
        raise ValueError(f"gate_weight_dispersion 的决策时点个数 {hours.size} 与权重行数 {w.shape[0]} 不一致")
    unique, inverse = np.unique(hours, return_inverse=True)
    sec = inverse.astype(np.int64)
    n_sections = int(unique.size)
    counts = np.bincount(sec, minlength=n_sections).astype(np.float64)
    cross, temporal = [], []
    for k in range(w.shape[1]):
        column = w[:, k]
        means = np.bincount(sec, weights=column, minlength=n_sections) / np.maximum(counts, 1.0)
        squares = np.bincount(sec, weights=(column - means[sec]) ** 2, minlength=n_sections)
        std = np.sqrt(squares / np.maximum(counts, 1.0))
        multi = counts >= 2.0
        cross.append(float(np.mean(std[multi])) if multi.any() else math.nan)
        temporal.append(float(np.std(means)) if n_sections else math.nan)
    return {
        "cross_sectional_std_mean": cross, "temporal_mean_std": temporal, "n_sections": n_sections,
        "n_single_member_sections": int((counts < 2.0).sum()), "std_note": GATE_STD_NOTE,
    }


def fit_predict_multiscale(
    world: Any, params: Any, fold: int, seed: int, *, curves: bool = False,
) -> FoldFit:
    """阶段二十八 Track 3：在一折上按时间块训练原生多尺度多头网络 ``mlp_multiscale`` 并预测测试段（口径 K28-8 ~ K28-10）。

    数据准备（折内 ``TableScaler``）、初始化、优化器、20 日时间块、交易项（:func:`chunk_cost` 经可导账本精确回放原始逐小时回测器，
    状态逐块接力）、梯度裁剪、早停框架与 :func:`fit_predict_cost_aware` 的单时点路径逐项相同；只有三处不同：

    * 监督项（K28-9）：``SmoothL1(p̂_24, ỹ_24) + horizon_aux_weight × [SmoothL1(p̂_72, ỹ_72) + SmoothL1(p̂_168, ỹ_168)] + risk_aux_weight × L_risk``，
      ``scale_gate`` 另加 ``mix_sup_weight × SmoothL1(ŷ_trade, ỹ_24)``。``ỹ_H`` = H 小时含资金费收益在同一决策时点内去均值
      （:func:`src.indep_ai.dataset.residual_labels`）→ 按 ``horizon_clips`` 截断 → ÷ √(H / 24) → 折内（拟合段）标准化；各头只看自己标签
      有效的样本（下标在 CPU 上按块一次算好，与 ``_aux_picks`` 同样的做法），风险辅助头的读法与 M0 相同；
    * 早停：``head_24h`` 看验证段 24H 头 Huber（与 M0 相同），``scale_gate`` 看验证段三头 Huber 的算术平均（各头只看标签有效的行）；
    * 边界：``split_rows`` 的标签跨度按 :data:`src.indep_ai.models_multiscale.LABEL_REACH_HOURS`（168）严格截断。

    交易预测是 ``forward`` 输出的第 0 列，按 24H 头的 ``(mu, std)`` 还原到收益单位：``head_24h`` 时就是 ``p̂_24``；``scale_gate`` 时是
    三个头各自还原后的凸加权 和 ``Σ_k g_k (p̂_k std_k + mu_k)``（模型里折回 24H 标准化尺度放进第 0 列）。测试段的门控权重
    ``[g_24, g_72, g_168]`` 的均值与标准差进 ``info["multiscale"]``（只描述）。配置约束在 :func:`src.indep_ai.pipeline.load_params`
    里已拦，这里再拦一次（训练函数被直接调用时同样拒绝）。"""
    import torch
    import torch.nn.functional as F

    from . import models_mlp as mlp

    ca = params.cost_aware
    if ca is None or not ca.enabled:
        raise ValueError("fit_predict_multiscale 只在 model.params.cost_aware 的交易项打开（λ_f / λ_g > 0）时调用")
    if params.model_kind != msm.MLP_MULTISCALE:
        raise ValueError(f"fit_predict_multiscale 只拟合 model.kind: {msm.MLP_MULTISCALE}，得到 {params.model_kind!r}")
    rules, spec = params.rules, params.model_params
    schedule = getattr(params, "train_schedule", None)
    if schedule is None or schedule.boundary_version != ts.BOUNDARY_STRICT_V2:
        raise ValueError("mlp_multiscale 只配 model.params.boundary_version: strict_v2（168H 头的标签必须严格落在本段内）")
    if not _training_switches_off(params):
        raise ValueError("mlp_multiscale 不配训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）")
    if getattr(params, "cs_loss", None) is not None or getattr(params, "trade_phases", None) is not None:
        raise ValueError("mlp_multiscale 不配 cs_loss / trade_phases / select_by_trade")
    if (
        rules.calibration is not None
        or rules.crash_guard is not None
        or rules.no_reversal
        or rules.decision_hours != 24
        or rules.signal_mode != bt.CS_DEMEAN
        or rules.phase_budget is not None
    ):
        raise ValueError(
            "交易成本感知训练只在 D0 规则上定义（无 D1 校准、无崩盘防线、不反手关闭、每日 UTC 00 决策、cs_demean、单时点）"
        )
    if rules.decision_stride_days > 1:
        raise ValueError(
            "model.params.cost_aware 的交易项（λ_f / λ_g > 0）没有定义主动调仓日历下的可导账本：decision_stride_days 只能配纯监督路径或零训练回放"
        )
    if rules.phase20:
        raise ValueError(
            "model.params.cost_aware 的交易项（λ_f / λ_g > 0）没有定义弱信号滤网下的可导账本：trading.weak_entry_filter_quantile 只能配纯监督路径或零训练回放"
        )
    if int(params.window.hold_hours) != 24:
        raise ValueError("mlp_multiscale 只配 window.hold_hours: 24（交易预测是 24H 量纲；72 / 168H 只是辅助头）")
    slope_fixed = bool(getattr(params, "short_slope_fixed", False))
    started = time.perf_counter()
    table = world.table
    fit, val, test = ts.split_rows(
        table, world.codes, world.folds[fold], schedule, params.window.hold_hours, reach_hours=msm.LABEL_REACH_HOURS
    )  # 阶段二十八：按 168h 的标签跨度严格截断（口径 K28-10）
    tab = np.asarray(table.tab)
    if tab.ndim != 2:
        raise ValueError(f"表格特征必须是 [n, d]，得到 {tab.shape}")
    in_features = int(tab.shape[1])
    names = list(params.table_feature_names) if getattr(params, "table_feature_names", None) is not None else None
    if names is not None and len(names) != in_features:
        raise ValueError(f"feature_names 有 {len(names)} 个名字，与表格特征的 {in_features} 列对不上")
    device = pick_device(spec.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    scaler = mlp.TableScaler.fit(
        tab, fit, params.window.table_clip, zero_unestimatable=True
    )  # 折内只用拟合段估计填补与标准化
    all_nan = [int(column) for column in np.flatnonzero(scaler.all_nan)]
    rows = np.concatenate([fit, val, test])
    x_all = scaler.transform(tab[rows]).astype(np.float32)
    horizons = list(msm.MULTISCALE_HORIZONS)
    norm_h, mask_h, stats_h = multiscale_targets(table, world.dense, spec, fit, rows)  # 三个周期头的训练目标（口径 K28-9）
    mu_main, std_main = stats_h[0]  # 交易预测按 24H 头的尺度还原
    n_fit, n_val = int(fit.size), int(val.size)
    aux_labels = forward_aux_labels(
        world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours
    )
    matrix = np.full((rows.size, len(AUX_NAMES)), np.nan, dtype=np.float64)
    aux_stats: dict[str, dict[str, float]] = {}
    for h, name in enumerate(AUX_NAMES):
        clipped, mu, std = _scale_target(aux_labels[name], fit, mlp.AUX_CLIPS[name])
        matrix[:, h] = (clipped[rows] - mu) / (std + 1e-8)
        aux_stats[name] = {"mu": mu, "std": std}
    y_h = [torch.from_numpy(np.where(m, n, 0.0).astype(np.float32)) for n, m in zip(norm_h, mask_h, strict=True)]
    y_fit_h = [tensor[:n_fit].to(device) for tensor in y_h]
    y_val_h = [tensor[n_fit : n_fit + n_val].numpy() for tensor in y_h]
    m_fit_h, m_val_h = [m[:n_fit] for m in mask_h], [m[n_fit : n_fit + n_val] for m in mask_h]
    y_aux = torch.from_numpy(np.nan_to_num(matrix, nan=0.0).astype(np.float32))
    x = torch.from_numpy(np.ascontiguousarray(x_all))
    x_fit, x_val, x_test = (
        x[:n_fit].to(device),
        x[n_fit : n_fit + n_val].to(device),
        x[n_fit + n_val :].to(device),
    )
    y_fit_aux = y_aux[:n_fit].to(device)
    mask_fit = np.isfinite(matrix)
    model = msm.build_multiscale(
        spec, in_features=in_features,
        head_stats=([mu for mu, _ in stats_h], [std for _, std in stats_h]) if spec.fusion_mode == msm.FUSION_SCALE_GATE else None,
    ).to(device)
    n_params = mlp.trainable_params(model)
    if n_params != msm.param_count(in_features, spec):  # 口径 K28-10：实际可训练张量元素总数与闭式强断言相等
        raise RuntimeError(
            f"mlp_multiscale 的实际参数量 {n_params} 与闭式 {msm.param_count(in_features, spec)} 不一致"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # 阶段二十四 Track 0：训练内回放不带逐小时事后敞口观测（只读观测，交易项的算式不读它）
    train_rules = dataclasses.replace(rules, execution_watch=False) if rules.execution_watch else rules
    dense, pools, cost = (
        world.dense,
        dict(world.universe.pools),
        params.cost.levels[params.cost.base_tag],
    )
    chunks = prepare_chunks(
        build_chunks(table.hour_idx[fit], panel_start_day(dense), ca.chunk_days, phases=(0,)),
        table,
        fit,
        mask_fit[:n_fit],
        device,
        replay=True,
        phases=(0,),
    )
    seal = (
        dense.hour_index(world.folds[fold].val_start)
        if hasattr(world.folds[fold], "val_start")
        else (
            int(table.hour_idx[np.concatenate([val, test])].min())
            if val.size + test.size
            else dense.n_hours
        )
    )
    if chunks and chunks[-1].chunk.end >= seal:  # 封存断言：时间块的回放只读拟合段的小时
        raise ValueError(
            f"时间块回放读到了验证 / 测试段的小时（最后一块到 {chunks[-1].chunk.end}，验证段从 {seal} 起）"
        )
    # 各块各周期头的有效标签：块内下标（取 forward 输出的行）与拟合段下标（取目标），CPU 上按折一次算好
    horizon_picks: list[list[tuple[Any, Any]]] = []
    for item in chunks:
        positions = item.chunk.positions
        picks = []
        for k in range(len(horizons)):
            relative = np.flatnonzero(m_fit_h[k][positions])
            picks.append((torch.from_numpy(relative).to(device), torch.from_numpy(positions[relative]).to(device)))
        horizon_picks.append(picks)
    n_aux = len(AUX_NAMES)
    history: list[dict[str, Any]] = []
    best_loss, best_epoch, best_state, stale, best_cost = float("inf"), 0, None, 0, None
    identity_max = 0.0
    gate = spec.fusion_mode == msm.FUSION_SCALE_GATE

    def loss_of(out: "torch.Tensor", chunk_i: int, index: "torch.Tensor", item: Any) -> tuple["torch.Tensor", "torch.Tensor"]:
        """一块的监督项（口径 K28-9；整块作一个批）。返回 ``(预测项, 风险辅助项)``，总损失 = 预测项 + risk_aux_weight × 风险辅助项。"""

        def masked(col: int, relative: "torch.Tensor", target_pos: "torch.Tensor", head: int) -> "torch.Tensor":
            return F.smooth_l1_loss(out[relative, col], y_fit_h[head][target_pos], beta=spec.smooth_l1_beta)

        total = None
        for k, (relative, target_pos) in enumerate(horizon_picks[chunk_i]):
            if relative.numel() == 0:
                continue
            term = masked(msm.HORIZON_COL + k, relative, target_pos, k)
            total = term if total is None else total + spec.horizon_aux_weight * term
        if gate and horizon_picks[chunk_i][0][0].numel():
            term = masked(msm.TRADE_COL, *horizon_picks[chunk_i][0], 0)
            total = term if total is None else total + spec.mix_sup_weight * term
        pred_loss = out.sum() * 0.0 if total is None else total
        risk = out.sum() * 0.0
        padded, counts = item.picks
        for h in range(n_aux):
            count = int(counts[0, h])
            if count:
                risk = risk + F.smooth_l1_loss(
                    out[padded[0, h, :count], h + 1],
                    y_fit_aux[index][padded[0, h, :count], h],
                    beta=spec.smooth_l1_beta,
                )
        return pred_loss, risk

    def _horizon_curve(block: np.ndarray, targets: list[np.ndarray], valid_list: list[np.ndarray]) -> dict[str, Any]:
        """一段样本上三个周期头的 SmoothL1（各头只看标签有效的样本；验证段的读数与早停量逐位相同）。"""
        losses: dict[str, float | None] = {}
        counts: dict[str, int] = {}
        for k, hours in enumerate(horizons):
            valid = valid_list[k]
            counts[str(hours)] = int(valid.sum())
            losses[str(hours)] = None
            if valid.any():
                losses[str(hours)] = float(huber_loss(block[valid, msm.HORIZON_COL + k], targets[k][valid], spec.smooth_l1_beta))
        return {"losses": losses, "n_valid": counts}

    y_fit_h_np = [tensor[:n_fit].numpy() for tensor in y_h]

    for epoch in range(1, spec.max_epochs + 1):
        clock = time.perf_counter()
        state: bt.BacktestState | None = None  # 每轮从同一初始状态起（空仓）；训练末状态从不交给验证 / 测试
        sums = {"lpred": 0.0, "g": 0.0, "f": 0.0, "n_fills": 0, "n_decision_fills": 0, "slope": 0.0, "days": 0.0, "rows": 0.0}
        if slope_fixed:  # 阶段十九 P0 只读梯度诊断（开关关闭时不出现）
            sums["grad"] = {
                "pred_sq": 0.0, "fee_sq": 0.0, "gross_sq": 0.0,
                "dot_pf": 0.0, "dot_pg": 0.0, "dot_fg": 0.0,
                "n_steps": 0, "n_clipped": 0,
                "fill_long": 0, "fill_short": 0, "fill_flat": 0,
                "decision_long": 0, "decision_short": 0, "decision_flat": 0,
            }
        for chunk_i, item in enumerate(chunks):
            model.train()
            index = item.index
            out = model(x_fit[index])
            pred_loss, risk_term = loss_of(out, chunk_i, index, item)
            loss = pred_loss + spec.risk_aux_weight * risk_term
            sums["lpred"] += float(loss.detach()) * item.rows
            sums["rows"] += item.rows
            model.eval()  # 交易项的预测不经过 Dropout：不消耗随机数
            ph = item.phase_inputs[0]  # 单时点：只有相位 0 一个输入
            raw = model(x_fit[ph.decisions])[:, msm.TRADE_COL].double() * std_main + mu_main
            means = (
                torch.zeros(int(ph.counts.numel()), dtype=torch.float64, device=device).index_add_(0, ph.group, raw) / ph.counts
            )
            entry_equity, entry_unrealized, carried = _state_equity(state, rules)
            trace: list[tuple] = []
            result = bt.run_backtest(
                dense,
                pools,
                bt.Predictions(ph.hours, ph.symbols, raw.detach().cpu().numpy(), ph.sigma),
                train_rules,
                cost,
                start=dense.time_of(item.chunk.start),
                end=dense.time_of(item.chunk.end),
                init_state=state,
                return_state=True,
                decision_trace=trace,
                phase_hours=None,
            )
            terms = chunk_cost(
                dense, result, result.decision_trace, ph.keys, raw - means[ph.group], rules, ca,
                entry_equity=entry_equity, entry_unrealized=entry_unrealized, carried=carried,
                short_slope_fixed=slope_fixed, phase=ph.hour,
            )
            state = result.state
            exact = terms.exact
            fee_term, gross_term = ca.lambda_fee * terms.f, -ca.lambda_gross * terms.g
            sums["g"] += exact["g"] * exact["n_days"]
            sums["f"] += exact["f"] * exact["n_days"]
            sums["days"] += exact["n_days"]
            sums["n_fills"] += exact["n_fills"]
            sums["n_decision_fills"] += exact["n_decision_fills"]
            sums["slope"] += exact["slope_abs_sum"]
            identity_max = max(identity_max, exact["identity_g"], exact["identity_f"])
            if slope_fixed:
                counts_dirs = exact["direction_counts"]
                for side in ("long", "short", "flat"):
                    sums["grad"][f"fill_{side}"] += int(counts_dirs["fills"][side])
                    sums["grad"][f"decision_{side}"] += int(counts_dirs["decisions"][side])
            loss = loss + fee_term + gross_term
            optimizer.zero_grad(set_to_none=True)
            if slope_fixed:  # 裁剪前，三项对共享主干最后一层（Readout 的 Linear(160, 96)）的梯度
                shared = list(msm.last_shared_layer(model).parameters())

                def _flat(loss_term, _shared=shared, _device=device):
                    if loss_term is None:
                        return torch.zeros(sum(p.numel() for p in _shared), dtype=torch.float64, device=_device)
                    grads = torch.autograd.grad(loss_term, _shared, retain_graph=True, allow_unused=True)
                    parts = [torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for g, p in zip(grads, _shared, strict=True)]
                    return torch.cat(parts).double()

                z, v_fee, v_gross = _flat(pred_loss), _flat(fee_term), _flat(gross_term)
                sums["grad"]["pred_sq"] += float(z.pow(2).sum())
                sums["grad"]["fee_sq"] += float(v_fee.pow(2).sum())
                sums["grad"]["gross_sq"] += float(v_gross.pow(2).sum())
                sums["grad"]["dot_pf"] += float((z * v_fee).sum())
                sums["grad"]["dot_pg"] += float((z * v_gross).sum())
                sums["grad"]["dot_fg"] += float((v_fee * v_gross).sum())
                sums["grad"]["n_steps"] += 1
            loss.backward()
            pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
            if slope_fixed and float(pre_clip) > spec.grad_clip:
                sums["grad"]["n_clipped"] += 1
            optimizer.step()
        val_out = _predict(model, x_val, device)
        hubers = []
        for k in range(len(horizons)):  # 各头只看标签有效的行；验证行已经 strict_v2 清洗
            valid = m_val_h[k]
            hubers.append(float(huber_loss(val_out[valid, msm.HORIZON_COL + k], y_val_h[k][valid], spec.smooth_l1_beta)) if valid.any() else math.nan)
        val_loss = multiscale_early_stopping_loss(hubers, gate)  # 早停量（口径 K28-9；阶段三十 D01 抽成纯函数，算式不变）
        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": sums["lpred"] / max(int(sums["rows"]), 1),
            "val_loss": val_loss,
            "val_horizon": hubers,
        }
        if slope_fixed:
            g = sums["grad"]
            n = max(int(g["n_steps"]), 1)
            np_s, nf_s, ng_s = g["pred_sq"] / n, g["fee_sq"] / n, g["gross_sq"] / n

            def _cos(dot: float, a: float, b: float) -> float | None:
                if a <= 0.0 or b <= 0.0:
                    return None
                return float(max(-1.0, min(1.0, dot / math.sqrt(a * b))))

            entry["grad_terms"] = {
                "n_steps": int(g["n_steps"]), "n_clipped": int(g["n_clipped"]),
                "clip_rate": float(g["n_clipped"]) / n,
                "norm_pred": math.sqrt(np_s), "norm_fee": math.sqrt(nf_s), "norm_gross": math.sqrt(ng_s),
                "cos_pred_fee": _cos(g["dot_pf"] / n, np_s, nf_s),
                "cos_pred_gross": _cos(g["dot_pg"] / n, np_s, ng_s),
                "cos_fee_gross": _cos(g["dot_fg"] / n, nf_s, ng_s),
                "directions": {
                    "fills": {k: int(g[f"fill_{k}"]) for k in ("long", "short", "flat")},
                    "decisions": {k: int(g[f"decision_{k}"]) for k in ("long", "short", "flat")},
                },
            }
        entry["cost"] = {
            "g": sums["g"] / sums["days"],
            "f": sums["f"] / sums["days"],
            "n_fills": int(sums["n_fills"]),
            "n_decision_fills": int(sums["n_decision_fills"]),
            "slope_abs_sum": sums["slope"],
            "lpred": sums["lpred"] / max(int(sums["rows"]), 1),
        }
        if curves:
            fit_out = _predict(model, x_fit, device)
            for side, block, targets, valid_list in (("fit", fit_out, y_fit_h_np, m_fit_h), ("val", val_out, y_val_h, m_val_h)):
                # 与 M0 同口径的主任务 / 辅助头曲线（主任务 = 24H 头）；总损失换成 K28-9 的合成式，另记三个周期头的读数
                reordered = np.concatenate([block[:, msm.HORIZON_COL : msm.HORIZON_COL + 1], block[:, 1:1 + n_aux]], axis=1)
                aux, valid_aux = (y_aux[:n_fit].numpy(), mask_fit[:n_fit]) if side == "fit" else (y_aux[n_fit : n_fit + n_val].numpy(), mask_fit[n_fit : n_fit + n_val])
                curve = _segment_curve(
                    reordered, np.where(valid_list[0], targets[0], 0.0), aux, valid_aux, int(valid_list[0].sum()),
                    SimpleNamespace(aux_weight=spec.risk_aux_weight, smooth_l1_beta=spec.smooth_l1_beta), mlp.MLP_MULTITASK,
                )
                horizon = _horizon_curve(block, targets, valid_list)
                total = curve["main_loss"]
                for hours in horizons[1:]:
                    if horizon["losses"][str(hours)] is not None:
                        total += spec.horizon_aux_weight * horizon["losses"][str(hours)]
                if gate:
                    valid = valid_list[0]
                    mix = float(huber_loss(block[valid, msm.TRADE_COL], targets[0][valid], spec.smooth_l1_beta)) if valid.any() else math.nan
                    curve["mix_loss"] = mix
                    total += spec.mix_sup_weight * mix
                curve["horizons"], curve["total_loss"] = horizon, total
                entry[side] = curve
        entry["seconds"] = time.perf_counter() - clock
        history.append(entry)
        if val_loss < best_loss:  # NaN 永远不会更小
            best_loss, best_epoch, stale, best_cost = (val_loss, epoch, 0, entry.get("cost"))
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= spec.patience:
                break
    if best_state is None:  # 验证损失全程 NaN：保留末轮权重并如实记录
        best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_out = _predict(model, x_test, device)
    pred_test = test_out[:, msm.TRADE_COL] * std_main + mu_main
    weights = test_out[:, msm.GATE_COL : msm.GATE_COL + len(horizons)]
    best_entry = history[best_epoch - 1] if history and 1 <= best_epoch <= len(history) else None  # 最佳轮（验证损失全程 NaN 时为 None）
    with_curves = bool(curves and best_entry is not None and "fit" in best_entry)
    info: dict[str, Any] = {
        **device_info(device),
        "model": params.model_kind,
        "n_params": n_params,
        "n_features": in_features,
        "best_epoch": best_epoch,
        "n_epochs": len(history),
        "val_loss": None if best_loss == float("inf") else best_loss,
        "history": history,
        "n_fit": n_fit,
        "n_val": n_val,
        "n_test": int(test.size),
        "seed": seed,
        "seconds": time.perf_counter() - started,
        "peak_rss_mb": peak_rss_mb(),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated() // 2**20) if device == "cuda" else None,
        "target_stats": {"main": {"mu": mu_main, "std": std_main}, **aux_stats},
        "all_nan_columns": all_nan,
        "all_nan_feature_names": None if names is None else [names[column] for column in all_nan],
        "feature_names": names,
        "resident_mb": (x_fit.nbytes + y_fit_h[0].nbytes + y_fit_aux.nbytes) / 2**20,
        "multiscale": {  # 口径 K28-10：门控诊断（只描述）
            "fusion_mode": spec.fusion_mode,
            "gate_weights": {  # 阶段三十 D02：std = 该折全部测试样本（时间 × 币种）的总体标准差；另拆出同截面币间与时序两个口径（只描述）
                "mean": [float(v) for v in weights.mean(axis=0)], "std": [float(v) for v in weights.std(axis=0)],
                **gate_weight_dispersion(weights, table.hour_idx[test]),
            },
            "val_horizon_huber": None if best_entry is None else [float(v) for v in best_entry["val_horizon"]],
            "fit_horizon_huber": None if not with_curves else [None if v is None else float(v) for v in best_entry["fit"]["horizons"]["losses"].values()],  # 同口径曲线里最佳轮的拟合段读数
            "mix_huber": None if (not gate or not with_curves) else {side: best_entry[side]["mix_loss"] for side in ("fit", "val")},  # scale_gate 的交易预测对 24H 标签的 Huber
            "n_valid_labels": {str(hours): {"fit": int(m_fit_h[k].sum()), "val": int(m_val_h[k].sum())} for k, hours in enumerate(horizons)},
            "head_stats": {str(hours): {"mu": stats_h[k][0], "std": stats_h[k][1], "clip": float(spec.horizon_clips[k])} for k, hours in enumerate(horizons)},
            "label_reach_hours": int(msm.LABEL_REACH_HOURS),
        },
        "cost_aware": {
            **({"short_slope_fixed": True} if slope_fixed else {}),
            "lambda_fee": ca.lambda_fee,
            "lambda_gross": ca.lambda_gross,
            "chunk_days": ca.chunk_days,
            "return_scale": ca.return_scale,
            "surrogate_tau": ca.surrogate_tau,
            "surrogate_tau_deadband": ca.surrogate_tau_deadband,
            "n_chunks": len(chunks),
            "n_decision_rows": int(sum(item.n_decisions for item in chunks)),
            "identity_max": identity_max,
            "best": best_cost,
            "last": history[-1].get("cost") if history else None,
            **({"execution": {"deadband_post_scale": rules.deadband_post_scale, "order_risk_review": rules.order_risk_review,
                              "order_review_conservative": rules.order_review_conservative}}
               if rules.deadband_post_scale or rules.order_risk_review else {}),  # 训练内回放用到的 P0 执行开关（与 M0 的登记同构）
            **({"grad_terms": _aggregate_grad_terms(history)} if slope_fixed else {}),
        },
    }
    if curves:
        info["curve_best"] = None if not history or not 1 <= best_epoch <= len(history) else {"epoch": best_epoch, **history[best_epoch - 1]}
    return FoldFit(pred_test=pred_test.astype(np.float64), info=info, model=None)


def multiscale_targets(
    table: Any, dense: Any, spec: Any, fit: np.ndarray, rows: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[float, float]]]:
    """阶段二十八 Track 3：三个周期头的训练目标（口径 K28-9）。``ỹ_H`` = H 小时含资金费收益在同一决策时点内去均值（``residual_labels``）→ 按
    ``horizon_clips`` 截断 → ÷ √(H / 24) → 在拟合段 ``fit`` 上标准化（``_scale_target`` 同一算式；截断范围随除数一起缩放）。返回
    ``(rows 上的标准化目标 [3][len(rows)], 有效掩码 [3][len(rows)], 各头的 (mu, std) [3])``；第 0 个是 24H 头——``hold_hours = 24`` 且
    ``cs_residual`` 标签时它与 ``table.y_fit`` 逐位相同（样本表只对入窗资格成立的行出标签，这里的成员集合同样只取这些行），交易预测按它的
    ``(mu, std)`` 还原。"""
    norm_h: list[np.ndarray] = []
    mask_h: list[np.ndarray] = []
    stats_h: list[tuple[float, float]] = []
    for hours, clip in zip(msm.MULTISCALE_HORIZONS, spec.horizon_clips, strict=True):
        raw = np.where(table.eligible, forward_labels(dense, table.symbol_idx, table.hour_idx, hours), np.nan)  # 与 build_samples 同一成员集合
        bound = float(clip) / msm.horizon_scale(hours)
        clipped, mu, std = _scale_target(residual_labels(table.hour_idx, raw) / msm.horizon_scale(hours), fit, (-bound, bound))
        norm_h.append((clipped[rows] - mu) / (std + 1e-8))
        mask_h.append(np.isfinite(norm_h[-1]))
        stats_h.append((mu, std))
    return norm_h, mask_h, stats_h


__all__ = [
    "COST_VARIANTS",
    "DECISION_KINDS",
    "GATE_STD_NOTE",
    "checked_decay",
    "weighted_smooth_l1",
    "RETURN_SCALE",
    "Chunk",
    "ChunkCost",
    "CostAwareParams",
    "PhaseInput",
    "PreparedChunk",
    "TradePhases",
    "build_chunks",
    "chunk_cost",
    "fit_predict_cost_aware",
    "fit_predict_multiscale",
    "gate_weight_dispersion",
    "multiscale_early_stopping_loss",
    "panel_start_day",
    "multiscale_targets",
    "parse_trade_phases",
    "prepare_chunks",
    "surrogate_slope",
]
