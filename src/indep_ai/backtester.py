"""【独立 AI 线 · 交易映射与账本】成本感知滞后死区 4H 交易映射 + 逐小时净仓位与资金费账本
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 4 节）。

全部 6 组模型共用同一套交易映射、仓位上限与执行成本，门槛是基于基准单边成本 0.08% 锁死的物理阈值，不随模型调整。

成本感知滞后死区状态机（每个 4H 决策点、每个有有效预测的币池合约）
------------------------------------------------------------------
记当前决策权重状态为 ``w_cur``（空仓 0 / 持多 > 0 / 持空 < 0），基础权重
``w_base = min(0.15, (0.15 / sqrt(365)) / (sigma_day × sqrt(6)))``，其中 ``sigma_day = clip(过去 72h 有效 1H 对数收益标准差 ×
sqrt(24), 0.01, 0.30)``：

* **空仓**：``y_hat > +0.0020`` 开多 ``+w_base``；``y_hat < -0.0020`` 开空 ``-w_base``；否则保持空仓；
* **持多**：``y_hat < -0.0020`` 反手做空；``y_hat < +0.0004`` 平仓；否则维持多头——仅当 ``|w_base - w_cur| > 0.03`` 时调到
  ``w_base``，否则不发指令、仓位原样不动；
* **持空**：对称（``y_hat > +0.0020`` 反手做多；``y_hat > -0.0004`` 平仓；否则 ``|w_base - |w_cur|| > 0.03`` 才调仓）；
* **退池**：持仓合约在当月刷新后不在币池内 → 目标权重 0（下一根有效 1H 开盘平仓）；
* **账户总杠杆上限**：``Σ |w_target| > 1.00`` 时全部目标等比缩放（包括这次本该「维持」的持仓）。

账本模型（逐小时事件驱动；初始权益 ``E0 = 1.0``，单位即初始净值）
-----------------------------------------------------------------
* **净仓位**：每币只记一个净持仓数量 ``qty`` 与平均成本；目标名义 = 目标权重 × 决策时点权益 ``E_dec``，
  **订单名义 = 目标名义 − 当前按撮合价计的持仓名义**，成交后 ``qty = 目标名义 / 撮合价``（全平的目标名义为 0，
  数量精确归零，不留浮点残渣）；
* **撮合价**：``t`` 时刻生成的指令在该小时 1H ``open`` 成交并计单边费用；该合约缺线则顺延到之后第一根有效 1H ``open``
  （到那时仍按原决策的目标名义成交）；同一合约的新指令取代旧指令；
* **资金费**：结算小时结束时仍持仓，则 ``funding_pnl = -qty × close_t × funding_rate_t``（正费率下多头付息、空头收息；
  在结算小时开盘才建仓的仓位承担这一笔，开盘平仓的不承担）；结算小时的 K 线无效时没有结算；
* **缺线保护**：连续 ``stale_hours``（24）小时没有有效 K 线 → 持仓按最后有效 ``close`` 强平并计 **Taker** 费用，
  该合约未成交的指令作废；强平记录留在真实账本里；
* **权益**：``E_t = cash + Σ qty × (last_price - avg_cost)``，逐小时按 ``close`` 盯市，缺线小时沿用最后有效 ``close``；
  恒等式 ``E_end - E0 = Σ价格损益 + Σ资金费 - Σ费用 + 期末浮动盈亏``；
* 窗口结束时仍未平仓的仓位按最后有效 ``close`` 挂在账上，不计期末平仓费。

每个小时 ``t``（1H 柱 ``[t, t+1h)``）内的事件顺序
------------------------------------------------
0. 月初刷新当月币池；1. 4H 决策点（状态机 + 杠杆上限 → 排队指令）；2. 开盘成交；3. 资金费结算；
4. 盯市与缺线保护；5. 记一行账本。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 没有有效预测的 ``(合约, 决策点)``（输入窗口不合格）不发出任何指令，仓位顺延到下一个有效决策点，缺线由小时级保护兜底；
2. 「维持」= 不发指令：仓位不随行情或权益变化再平衡，下一次调仓只发生在开 / 反手 / 平仓或 ``w_base`` 越出防抖死区时；
3. 杠杆上限约束的是**决策时点的目标权重之和**；持仓不调仓时，盯市名义杠杆会随行情漂移（另报 ``max_mtm_leverage``）；
4. 6 相位日频敏感性重放只把决策点限制在每天固定的一个 UTC 小时，其余规则、预测与成本完全不变。

阶段十 Round 1.5 交易映射修复（docs/PHASE10_AI_R15_SPEC.md 1.2 ~ 1.5；4 个开关默认关闭）
--------------------------------------------------------------------------------------
开关全关时本模块与阶段九逐字节一致（:attr:`TradingRules.phase10` 为 False，走上面的原代码路径）。任一开关开启后，每个决策点
的目标权重按固定顺序经 :func:`map_targets` 流水线得到（全纯函数，零参数搜索）：

1. **状态机输出初始目标权重**：``signal_mode: cs_demean`` 先在同一决策时点的币池内对有效预测去均值（成员 ``|V_t| < 2`` 时
   当期不进入状态机、持仓顺延）；``weight_state_mode: mtm`` 让状态机读入各持仓的真实盯市权重 ``qty × last_price / E_dec``
   （``target`` 读上一次决策留下的目标权重）；
2. **净敞口硬约束** ``net_exposure_cap``：净多（净空）超过上限时只把多头（空头）目标等比乘到恰好达标，另一侧不动、不翻转符号；
3. **组合级因果波动率缩放** ``portfolio_vol_target_ann``：只用截至 ``t`` 已闭合的最近 ``portfolio_vol_lookback_days`` 个自然日
   （UTC 23:00 日权益）的组合自身日收益，``s_vol = clip(target / (std × sqrt(365)), scale_min, scale_max)``，全部目标权重乘以
   ``s_vol``（不足 ``min_days`` 天或波动近零时 ``s_vol = 1``）；
4. **总名义杠杆硬上限**：``Σ |w| > max_gross_leverage`` 时等比缩到上限。

映射开启后目标权重是**被执行**的：状态机给出开 / 反手 / 平 / 调仓的合约与退池合约照常发指令；其余已有持仓（维持，或本期没有
有效预测）的最终目标权重与当前权重（``mtm``：盯市权重；``target``：状态机目标权重）之差超过 ``rebalance_deadband`` 时发
``resize``。``decision_hours: 24`` 时主回测每天只在 00:00 UTC 决策一次（6 相位敏感性仍按每天固定的一个 UTC 小时决策）。

阶段十一：历史 24 小时方向资金费负担过滤（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 2.3；开关默认关闭）
------------------------------------------------------------------------------------------------------
``funding_filter_24h_cap`` 为 ``None``（默认）时本模块的一切输出与阶段九 / 阶段十逐字节相同，也不多出任何键。给出上限后，
在每个决策时点 ``t``、对状态机刚给出**开仓**或**反手**的合约，按它的新方向 ``d``（做多 +1 / 做空 −1）计算::

    burden(t, s, d) = d × Σ_{τ ∈ [t − 24h, t)} funding_rate(τ, s)

窗口严格不含 ``t`` 时刻本身（8 小时结算制下是前一日 00:00 / 08:00 / 16:00 UTC 三次已结算费率；非结算小时为 0）。
``burden >= cap`` 时：空仓新开仓被拦截（保持空仓，尚未成交的开仓指令撤销）；反手降级为**只平旧仓**、不建新反向仓位；
缺线顺延至今仍未成交的建腿指令（空仓开仓、与现持仓方向相反的反手）在每个决策点按同一口径重新复核（:func:`pending_entry_blocks`），
达到阈值的同样撤销 / 降级；
平仓、同向调仓、退池平仓、缺线强平都不受影响。窗口里有 K 线无效的小时槽（资金费率缺失）时沿用原决策不拦截，只计数。
过滤发生在状态机之后、账户级约束（净敞口上限 → 组合波动缩放 → 总名义杠杆上限）之前；阈值在全部成本档保持不变，
不修改训练标签，也不从预测分数里扣减历史费率，账本仍按真实结算计费。

阶段十二-A：横截面 Z-score 映射（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 2.2；``trading.signal_mode: cs_zscore``，默认关闭）
----------------------------------------------------------------------------------------------------------------------------
``signal_mode`` 取第三个值 ``cs_zscore`` 时（:func:`zscore_scores`），在同一决策时点的币池有效预测集合 ``V_t`` 上算
``z = (y_hat − 均值) / 样本标准差``，再送进同一个状态机：开仓 / 反手与平仓的门槛直接复用 ``trading.entry_thresh`` /
``trading.exit_thresh``（锁定 1.0σ / 0.25σ），所以 ``|z| > 1.0`` 开仓或反手、``|z| < 0.25`` 平仓、其间维持。``|V_t| < 4`` 或
样本标准差不超过 ``1e-8`` 时这一期不进入状态机（已有持仓顺延，见 :func:`_decision_scores`）。``raw`` / ``cs_demean`` 两条老路径
的代码与数值不变。

阶段十七-ENG：缩放后死区（``trading.deadband_post_scale``，默认关闭；docs/PHASE17_ENG_FIX_SPEC.md 修复 1）
----------------------------------------------------------------------------------------------------------
开关关闭时本模块与阶段十六逐位一致。开启后，状态机给出的同向调仓（``resize``）不再无条件发出：统一在 :func:`map_targets` 的账户级
缩放之后按「最终目标权重与当前权重之差 > ``rebalance_deadband``」决定发不发——状态机在缩放之前拿未缩放的定仓权重比出的死区，
经账户级缩放后往往只剩一笔名义不到死区一半的空转成交。被抑制时 ``target`` 状态下目标权重保持上一次的取值、顺延未成交的旧调仓指令
撤销；开仓 / 反手 / 平仓 / 退池不变。

本模块另有一组**只读**事后诊断（不改任何交易，全部是纯函数）：:func:`position_episodes` 把成交明细切成「持仓段」
（每段从一次开仓或反手新腿开始，到该合约回到空仓或再次反手为止），:func:`funding_bucket_attribution` 按开仓决策时刻的
历史资金费负担给持仓段分桶，:func:`filter_counterfactual` 给被过滤拦截的开仓 / 反手新腿算一笔反事实的 24 小时损益。

``run_backtest(..., flat_windows=...)`` 是规格书 4.3.4「完整重放」附录专用的诊断入口：落在给定小时窗口 ``[起, 止)`` 内的每个
决策点都强制空仓（全部持仓发平仓指令、不建任何新仓），窗口之外一切照旧。它缺省为空、**配置里没有对应的键**，只能由诊断命令行
传入窗口——任何日期都进不了策略规则；正式账本（:func:`replay`）从不经过它。

阶段十八 P0（docs/PHASE18_REGISTER.md 第 2 节；两个开关默认关闭）
------------------------------------------------------------------
* ``trading.order_risk_review``：账户级约束之后对最后一版有效订单做一次复核（规则见 :mod:`src.indep_ai.order_review`）——真实保留仓位 +
  仍然有效的订单在决策价上必须满足净敞口上限与总名义上限；超限时先压缩会加重违规的新增，仍不够才让可成交的仓位穿过死区做必要减仓
  （成交动作 ``risk_reduce``，费用单独标记），缺线的冻结仓位不动。开关关闭时本模块与阶段十七逐位一致，``max_net_exposure`` 仍读目标净敞口。
* ``trading.decision_stride_days`` / ``trading.decision_day_phase``：默认关闭的**主动调仓日历**——以 :data:`REBALANCE_ANCHOR`（2021-03-01 UTC）
  为日历锚点、跨折连续，每 ``stride`` 个自然日只有 ``phase`` 那一天读预测、走状态机；其余日子只做风险控制（退池、账户级约束、订单复核、
  顺延挂单的成交、资金费、缺线保护）。「主动信号」与「风险检查」分开：跳过日不是跳过决策点。``stride > 1`` 时 :func:`replay` 另在基准档
  把其余全部相位各重放一遍（``day_phase_sensitivity``）。
* ``run_backtest(..., exposure_trace=...)`` 是只读的敞口追踪（:class:`ExposureTrace`）：每个决策点的约束后目标、有效订单组合、真实成交后
  组合与小时末盯市组合，外加逐合约明细与逐小时盯市敞口；不改任何交易，缺省不记录。

阶段二十：弱信号滤网（``trading.weak_entry_filter_quantile``，默认关闭；docs/PHASE20_REGISTER.md 第 2.3 节）
----------------------------------------------------------------------------------------------------------
分位为 ``0.0``（默认）时本模块与阶段十九逐位一致，也不多出任何键。开启后（只配阶段十映射 + ``decision_hours: 24``），在每个有可选新腿候选
（状态机在资金费过滤与崩盘防线之后给出 ``open`` / ``reverse`` 的合约）的决策日：取 ``|score|`` 最小的候选，若它不高于**过去
``weak_entry_filter_lookback_days`` 个已完成决策日**里同 ``kind`` 候选 ``|score|`` 的 ``quantile`` 分位，就拒绝这一笔——空仓新开保持空仓
（``stay``）、反手降级为只平旧仓（``exit``）。历史在本条回放内按决策日积累、当日决策做完之后才追加（严格因果），不足回看天数不拒；
口径与 Phase 19 P2 的纯规则对照 ②（:func:`src.indep_ai.reject_model.rule_should_reject`）逐条一致（:func:`weak_entry_reject`）。

阶段二十七 Track 1：因果预测平滑（``trading.pred_ema_halflife_days``，默认 ``None`` = 关闭；docs/PHASE27_REGISTER.md 第 3.2 节、口径 K27-2）
----------------------------------------------------------------------------------------------------------------------------
开启后每个合约的原始有效预测在进入 ``cs_demean / cs_zscore`` 之前先做一次按决策点维护的指数移动平均（:class:`_PredEMA`）：
``α = 1 − 2^(−Δd / H)``，``ỹ = (1 − α) · ỹ_prev + α · ŷ``，``Δd`` 是距该合约上一次有效决策点的天数；首期取原始预测，合约退池或距上一次
有效决策点超过 :data:`PRED_EMA_RESET_GAP_DAYS` 天时重置。状态只在读预测、走状态机的决策点更新，绝不读取任何未来值；开关关闭时
:func:`_decision_scores` 的代码路径与数值逐位不变。
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..judge import metrics as mt
from .batch2_features import REGIME_B3, REGIME_DEFENSIVE, REGIME_LAGS, REGIME_MODES, REGIME_OFF, REGIME_SYMMETRIC, REGIME_RULE, RegimeScale, regime_rule
from .dataset import AuxPanel
from . import execution as ex
from .execution import EXECUTION_EVENT_SCHEMA, DiscreteExecution, ExecRules
from .order_review import (
    CUT, COMPRESSED, FORCED, FROZEN, ORDER_REVIEW_CONSERVATIVE_RULE, ORDER_REVIEW_RULE, REVIEW_COUNT_KEYS, REVIEW_TOL, RISK_REDUCE,
    SCENARIO_KEYS, ReviewItem, effective_before_review, review_orders, review_orders_scenarios, scenario_audit,
)
from .universe import DensePanel

OPEN, REVERSE, EXIT, EXIT_POOL, RESIZE, HOLD, STAY = "open", "reverse", "exit", "exit_pool", "resize", "hold", "stay"
KEPT = "kept"  # 阶段十：本期没有有效预测、也没有退池的已有持仓（权重照账面值进入缩放流水线）
RAW, CS_DEMEAN, CS_ZSCORE = "raw", "cs_demean", "cs_zscore"  # trading.signal_mode（cs_zscore 为阶段十二-A 新增，默认仍是 raw）
TARGET, MTM = "target", "mtm"  # trading.weight_state_mode
SIGNAL_MODES: tuple[str, ...] = (RAW, CS_DEMEAN, CS_ZSCORE)
CS_ZSCORE_MIN_MEMBERS = 4  # cs_zscore：截面的差要求至少 4 个有效预测，否则本期不发新信号、已有持仓维持不变
CS_ZSCORE_STD_FLOOR = 1e-8  # cs_zscore：截面的差不超过它视为退化截面，同样不发新信号
WEIGHT_STATE_MODES: tuple[str, ...] = (TARGET, MTM)
ACTIONS: tuple[str, ...] = (OPEN, REVERSE, EXIT, EXIT_POOL, RESIZE)  # 状态机 / 退池给出、必然发指令的动作
PHASE10_TRADING_KEYS: tuple[str, ...] = (  # 阶段十新增的 trading 键（默认值 = 阶段九原行为）
    "signal_mode", "weight_state_mode", "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days",
    "portfolio_vol_min_days", "portfolio_vol_scale_min", "portfolio_vol_scale_max",
)
PHASE11_TRADING_KEYS: tuple[str, ...] = ("funding_filter_24h_cap",)  # 阶段十一新增的 trading 键（默认值 = 关闭）
PHASE13_TRADING_KEYS: tuple[str, ...] = ("crash_guard",)  # 阶段十三-A 新增的 trading 键（默认值 = 关闭）
PHASE14_TRADING_KEYS: tuple[str, ...] = ("calibration",)  # 阶段十四-G2 新增的 trading 键（默认值 = 关闭）
CALIBRATION_MIN_DAYS = 60  # D1 冷启动：折前可用的更早决策日（UTC 00:00 截面所在自然日）至少 60 天
CALIBRATION_MIN_SAMPLES = 600  # D1 冷启动：折前有效样本数至少 600 个
CALIBRATION_BETA_MIN, CALIBRATION_BETA_MAX = 0.0, 2.0  # 校准斜率的截断范围
CALIBRATION_EPS = 1e-12  # 回归分母的数值保护
CALIBRATION_HOUR = 0  # 主决策的 UTC 小时（6 相位回放各相位只用同一小时的历史截面）
FUNDING_FILTER_HOURS = 24  # 历史方向资金费负担的回看窗口 [t − 24h, t)
BLOCK_OPEN, DEGRADE_REVERSE = "block_open", "degrade_reverse"  # 资金费过滤的两种动作（逐笔事件表）
CANCEL_PENDING = "cancel_pending"  # 崩盘防线的第三种动作：撤销顺延未成交的做多建腿指令
CRASH_GUARD_HOURS = 72  # 崩盘防线的回看窗口 [t − 72h, t − 1h]（规格书 3 实验 1）
EXIT_FLIP = "exit_flip"  # 阶段十六不反手对照（trading.no_reversal 开启时才出现）：状态机给出的反手改为只平旧仓，下一次决策按原规则重新判断
STALE_CLOSE = "stale_close"  # 缺线超过 stale_hours 后按最后有效 close 的强平（Taker 费）
EXIT_KINDS: tuple[str, ...] = (EXIT, EXIT_FLIP, EXIT_POOL, STALE_CLOSE)  # 成交后数量精确归零的成交动作（:func:`fill_quantities`）
PHASE16_TRADING_KEYS: tuple[str, ...] = ("no_reversal",)  # 阶段十六新增的 trading 键（默认值 = 关闭 = 阶段十五及以前的原行为）
PHASE17_TRADING_KEYS: tuple[str, ...] = ("deadband_post_scale",)  # 阶段十七-ENG 新增的 trading 键（默认值 = 关闭 = 阶段十六及以前的原行为）
DEADBAND_POST_SCALE_RULE = (
    "同向调仓的死区比较挪到账户级约束（净敞口上限 → 组合波动缩放 → 总名义杠杆上限）之后：最终目标权重与当前权重之差不超过 "
    "rebalance_deadband 时不发调仓指令（状态机给出的 resize 被抑制时，target 状态下目标权重保持上一次的取值、顺延未成交的旧调仓指令撤销）；"
    "开仓 / 反手 / 平仓 / 退池不变"
)
QTY_TOLERANCE = 1e-12  # position_episodes：成交后数量的绝对值不超过它即视为回到空仓（增量累加会留下浮点残渣）
# ---- 阶段十八 P0：订单复核与主动调仓日历（docs/PHASE18_REGISTER.md 第 2 / 3 节；全部默认关闭 = 阶段十七及以前的原行为）----
PHASE18_TRADING_KEYS: tuple[str, ...] = ("order_risk_review", "decision_stride_days", "decision_day_phase")
# ---- 阶段十九 P0：保守订单复核（默认关闭；字段排在 order_risk_review 之前，旧键相对位置不变）----
PHASE19_TRADING_KEYS: tuple[str, ...] = ("order_review_conservative",)
# ---- 阶段二十：弱信号滤网（默认关闭；字段排在 decision_hours 之后、order_review_conservative 之前，旧键相对位置不变）----
PHASE20_TRADING_KEYS: tuple[str, ...] = ("weak_entry_filter_quantile", "weak_entry_filter_lookback_days")
# ---- 阶段二十二 P0-B：千 U 账户的离散数量成交（docs/PHASE22_REGISTER.md 第 3 节；全部默认关闭 = 连续数量账本 = 阶段二十一及以前的原行为）----
PHASE22_TRADING_KEYS: tuple[str, ...] = ("min_notional", "qty_step", "margin_rate", "reduce_exempt", "min_notional_strict")
# ---- 阶段二十二 P0-C：六时点组合账户（B）与部分调仓（D）（docs/PHASE22_REGISTER.md 第 4 节；全部默认关闭 = 阶段二十一及以前的原行为）----
PHASE22C_TRADING_KEYS: tuple[str, ...] = ("phase_budget", "resize_fraction")
P22FIX_TRADING_KEYS: tuple[str, ...] = ("execution_watch",)  # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测（默认关闭）
# ---- 阶段二十三 Track 0：因果 Regime 风险缩放（docs/PHASE23_REGISTER.md 第 3.2 (B) 节；研发团队裁决 K5 / K6；默认关闭 = 阶段二十二-FIX 逐字节一致）----
PHASE25_TRADING_KEYS: tuple[str, ...] = ("max_adv_participation", "reference_capital_usd")  # 阶段二十五 Track 1：中市值流动性参与度硬帽（默认关闭）
ADV_PARTICIPATION_WINDOW_BARS = 720  # 参与度硬帽用的因果 30 天 ADV 窗口（小时槽位；开启时 pipeline 核对它与币池的 adv_window_bars 相同）
ADV_CAP_COUNT_KEY = "n_adv_capped"  # 开关打开时 counts 里多出的计数：ADV 上限压低了原单币基础权重的 (决策点, 合约) 个数
PHASE23_TRADING_KEYS: tuple[str, ...] = ("regime_scale_mode", "regime_defillama_lag")
REGIME_CODE: dict[str, str] = {REGIME_DEFENSIVE: "R0_DEF", REGIME_SYMMETRIC: "R0_SYM", REGIME_B3: "R1_B3"}  # 登记里的模式代号（R1_B3 = 阶段二十九 Track 4A）
PHASE_BUDGET_RULE = (
    "六时点组合账户：每个相位一个子策略（等权风险预算 1/n），只更新到期的子策略，它的目标先过与单账户相同的限仓流水线（按它那份预算）；"
    "订单复核在合并的有效账本上做（账户级上限按相位数放大判定，只压各道指令超出受保护基线的新增）；"
    "同一合约上各子策略的指令先在内部净额，净额非零才有外部成交、只对净额计一次手续费；必要减仓是账户级指令、按子持仓数量等比回分"
)
RESIZE_FRACTION_RULE = (
    "部分调仓：可选的同向调整（未被死区抑制的 resize 与出了防抖死区的 hold / kept）只执行目标差额的这一比例；"
    "开仓、反手、平仓、退池与必要减仓不变"
)
# ---- 阶段二十七 Track 1：因果预测平滑（docs/PHASE27_REGISTER.md 第 3.2 节 / 口径 K27-2；默认 None = 关闭 = 阶段二十六及以前的原行为）----
PHASE27_TRADING_KEYS: tuple[str, ...] = ("pred_ema_halflife_days",)
PHASE28_TRADING_KEYS: tuple[str, ...] = ("macro_gate_min_z",)  # 阶段二十八 Track 1 新增的 trading 键（默认 None = 关闭）
# ---- 阶段三十 Track 1：慢入快出的不对称执行（docs/PHASE30_REGISTER.md 第 3.4 节 / 口径 K30-4；默认 None = 关闭 = 阶段二十九及以前的原行为）----
PHASE30_TRADING_KEYS: tuple[str, ...] = ("resize_reduce_fraction", "open_fraction")
ASYMMETRIC_EXEC_RULE = (
    "慢入快出：空仓新开（open）的目标权重乘 open_fraction；同向调仓（resize）里减仓的一侧（|目标| < |当前|）按 resize_reduce_fraction 执行差额、"
    "加仓的一侧沿用 resize_fraction；平仓、反手、退池与必要减仓保持 1.0，不减速"
)
RESIZE_ADD_COUNT, RESIZE_REDUCE_COUNT = "resize_add", "resize_reduce"  # 开关打开时 counts 里多出的计数：发出的同向调仓指令按加仓 / 减仓分列
# ---- 阶段三十二 Track 1：多批分时组合账户 × Regime / 部分调仓兼容（Track 1A）与因果暴跌防线（Track 1B；docs/PHASE32_REGISTER.md 口径 K32-1 ~ K32-3；默认关闭 = 阶段三十一及以前的原行为）----
PHASE32_TRADING_KEYS: tuple[str, ...] = ("phase_budget_allow_regime_resize", "selloff_open_fraction", "selloff_btc_7d_thresh")
SELLOFF_WINDOW_HOURS = 168  # 暴跌防线的回看窗口：决策时点 i 只读 close[i − 169] 与 close[i − 1]（相隔 168 小时）
SELLOFF_DEFAULT_THRESH = -0.05  # selloff_btc_7d_thresh 的缺省值（开关关闭时的取值，不进指纹 / 快照）
SELLOFF_RULE = (
    "因果暴跌防线：决策时点 BTC 的 168h 收益 close[i−1]/close[i−169] − 1 < selloff_btc_7d_thresh（只读 ≤ i−1 的 K 线）时，"
    "状态机的空仓新开（open，账面权重恰为 0）目标权重乘 selloff_open_fraction；0.0 即拦截并撤销未成交的开仓指令；"
    "平仓、反手、同向调仓、退池与必要减仓恒为 1.0，非触发日不变"
)
SELLOFF_STAY, SELLOFF_SCALE = "selloff_stay", "selloff_scale"  # 只读追踪：因果暴跌防线把空仓新开拦截 / 乘比例（逐笔事件与决策追踪的 filter_action）
SELLOFF_BLOCKED_COUNT, SELLOFF_SCALED_COUNT = "n_selloff_open_blocked", "n_selloff_open_scaled"  # 开关打开时 counts 里多出的计数
# ---- 阶段三十三 Track 1B / 2A / 2B（docs/PHASE33_REGISTER.md 口径 K33-3 / K33-4 / K33-5；默认关闭 = 阶段三十二及以前的原行为）----
PHASE33_TRADING_KEYS: tuple[str, ...] = ("exchange_filter_profile", "exclude_top_adv_k", "short_weight_scale")
EXCHANGE_FILTER_PROFILES: tuple[str, ...] = ("binance_usdm", "binance_usdm_u10")  # 与 src.indep_ai.exchange_filters.PROFILES 同键
# ---- 阶段三十四 Track 1A（docs/PHASE34_REGISTER.md 口径 K34-1；默认关闭 = 阶段三十三及以前的原行为）----
PHASE34_TRADING_KEYS: tuple[str, ...] = ("affordability_mode",)
AFFORD_SKIP, AFFORD_REALLOC = "skip_unaffordable", "skip_and_reallocate"  # trading.affordability_mode 的两个合法值
AFFORDABILITY_MODES: tuple[str, ...] = (AFFORD_SKIP, AFFORD_REALLOC)
AFFORD_EPS = 1e-12  # 最小可执行名义里「恰好落在步长整数倍上」的浮点保护（规格书 3.1.1 公式）
AFFORD_STAY, AFFORD_EXIT, AFFORD_HOLD = "afford_stay", "afford_exit", "afford_hold"  # 第一遍预演的改写（决策追踪的 filter_action）
AFFORD_STAY_LATE, AFFORD_EXIT_LATE, AFFORD_HOLD_LATE = "afford_stay_late", "afford_exit_late", "afford_hold_late"  # 第二遍经 net_cap 压缩后仍跌破门槛的纯抑制落地
# 返工（P0-1 ③）：订单复核之后、发单之前的复核后终检——复核压缩后的风险增加型指令实际发单名义 < M_j(i) 的单次抑制（不重跑复核）
AFFORD_STAY_REVIEW, AFFORD_EXIT_REVIEW, AFFORD_HOLD_REVIEW = "afford_stay_review", "afford_exit_review", "afford_hold_review"
AFFORD_COUNT_KEYS: tuple[str, ...] = ("n_skip_open", "n_degrade_reverse", "n_skip_resize", "n_late_suppress", "n_post_review_suppress", "n_undetermined")
AFFORDABILITY_RULE = (
    "因果可执行预算守卫：横截面去均值不变（保留 BTC / ETH 锚点）；状态机 / 前置过滤 / 空头缩放之后先做一次纯函数预演 map_targets，逐合约按**真实发单权重**"
    "判定（返工 P0-1：空仓新开乘 open_fraction / selloff_open_fraction 之后的 |w_emit|·E_i、同向加仓乘 resize_fraction 之后的实际增量 |w_emit − w_book|·E_i、"
    "hold / kept 越过 rebalance_deadband 触发的同向加仓同样进守卫、反手的新腿 |w_final|·E_i）< M_j(i) 即——空仓新开改记 stay、反手降级为只平旧仓 exit、"
    "同向加仓改记 hold（initial = 账面权重）；同向减仓在 reduce_exempt 下豁免（min_notional_strict 不豁免时同样判定）；任何平仓 / 退池 / 强平不拦截。"
    "M_j(i) 以严格早于 i 的最后一根有效收盘价为参考价、按逐币 (min_notional, qty_step) 取最小可下单名义；无有效历史收盘价则无法判定、保持原流程。"
    "skip_unaffordable：改写后再正式走一遍 map_targets，第二遍经 net_cap 压缩后仍跌破门槛的单次抑制落地；订单复核之后再加一道复核后终检——复核压缩后的"
    "open / reverse / 同向加仓 resize 实际发单名义仍 < M_j(i) 的单次抑制为不发单（reverse 降级为只平旧仓 exit），不重跑复核（抑制风险增加只会降低敞口）；"
    "skip_and_reallocate：第二遍之前把被跳过的多头 / 空头初始预算按比例等比再分配给同侧活跃合约（open / reverse / hold / resize 且同号非零），逐币硬截顶 max_single_weight，"
    "多出部分不溢出、不突破上限，该侧无活跃幸存币则不分配"
)
AFFORD_EVENT_SCHEMA: dict[str, pl.DataType] = {  # 阶段三十四 Track 1A 开启时每一条被跳过 / 降级 / 抑制 / 再分配的合约一行
    "hour_idx": pl.Int64, "symbol": pl.String, "action": pl.String, "state_kind": pl.String, "direction": pl.Int8,
    "weight_init": pl.Float64, "weight_final1": pl.Float64, "trade_notional": pl.Float64,  # 被判不可成交的那笔交易名义（权重 × 决策权益）
    "min_notional_eff": pl.Float64, "price": pl.Float64, "equity": pl.Float64,  # M_j(i)、严格因果参考价、决策权益
    "weight_added": pl.Float64,  # 再分配加上去的权重（只有 reallocate 行非 0）
}
SELLOFF_SCHEMA: dict[str, pl.DataType] = {  # 阶段三十二 Track 1B 暴跌防线开启时，每一条被拦截 / 乘比例的空仓新开一行
    "hour_idx": pl.Int64, "symbol": pl.String, "action": pl.String, "state_kind": pl.String, "direction": pl.Int8,
    "weight_before": pl.Float64, "weight_after": pl.Float64, "notional": pl.Float64, "score": pl.Float64, "btc_168h_ret": pl.Float64,
}
PRED_EMA_RESET_GAP_DAYS = 7.0  # 距上一次有效决策点超过 7 天（按 > 比较）的合约以当期原始预测重新初始化，不跨月沿用陈旧值
PRED_EMA_RULE = (
    "按合约维护原始有效预测的指数移动平均：α = 1 − 2^(−Δd / H)，Δd 为距上一次有效决策点的天数、H 为半衰期（天）；首期取原始预测，"
    "退池或缺席超过 7 天重置；平滑发生在截面去均值 / 标准化之前，只用已过去的决策点"
)
WEAK_STAY, WEAK_EXIT = "weak_stay", "weak_exit"  # 弱信号滤网把空仓新开 / 反手降级（逐笔事件与决策追踪的 filter_action）
WEAK_ENTRY_FILTER_RULE = (
    "有可选新腿候选的决策日，取 |score| 最小的候选；若它的 |score| 不高于过去 weak_entry_filter_lookback_days 个已完成决策日里同 kind 候选"
    " |score| 的 weak_entry_filter_quantile 分位，拒绝这一笔（空仓新开保持空仓并撤销未成交的开仓指令，反手降级为只平旧仓）；"
    "历史不足回看天数不拒，每个决策日至多拒绝一笔"
)
MACRO_STAY, MACRO_EXIT = "macro_stay", "macro_exit"  # 阶段二十八 Track 1：大周期方向门控把空仓新开 / 反手降级（逐笔事件与决策追踪的 filter_action）
MACRO_GATE_RULE = (
    "非对称大周期方向门控：每个决策时点，状态机动作为 open / reverse 且 sign(24H 截面去均值分数) × z_slow < macro_gate_min_z 的候选被拦"
    "（空仓新开保持空仓并撤销未成交的开仓指令，反手降级为只平旧仓）；hold / resize / exit 不受影响，已有持仓按 24H 平仓止损"
)
CONSERVATIVE_SCENARIOS: tuple[str, ...] = ("long_only", "short_only", "all_filled", "pending_restore")
REBALANCE_ANCHOR = date(2021, 3, 1)  # 主动调仓日历的锚点（UTC）：相位按「(日期 − 锚点) % stride」计，跨折连续，不依赖回放起点
PHASE_SENSITIVITY_KEYS: tuple[str, ...] = (  # replay().day_phase_sensitivity 里每个相位保留的字段（基准档）
    "metrics", "pnl", "turnover", "counts", "identity_error", "max_target_leverage", "max_mtm_leverage", "order_review", "rebalance_calendar",
    "daily_dates", "daily_returns",
)
EXPOSURE_DECISION_SCHEMA: dict[str, pl.DataType] = {  # ExposureTrace.decisions：阶段十映射下每个决策点一行（逐小时回放里补齐成交后 / 小时刻两项）
    "hour_idx": pl.Int64, "equity_dec": pl.Float64, "signal": pl.Boolean,  # signal：这个决策点读预测、走状态机（主动调仓日的相位）
    "n_orders": pl.UInt32,
    "target_net": pl.Float64,  # 约束后目标（map_targets 的最终目标权重）
    "target_gross": pl.Float64,
    "pre_net": pl.Float64,  # 复核之前的有效订单组合（真实保留仓位 + 状态机 / 账户级约束之后要发的指令 + 顺延旧单）
    "pre_gross": pl.Float64,
    "eff_net": pl.Float64,  # 复核之后的有效订单组合（开关关闭时与 pre 相同）
    "eff_gross": pl.Float64,
    "frozen_net": pl.Float64,  # 冻结（当前缺线）合约自己的合计
    "frozen_gross": pl.Float64,
    "n_frozen": pl.UInt32, "n_compressed": pl.UInt32, "n_cut": pl.UInt32, "n_forced": pl.UInt32, "infeasible": pl.Boolean,
    "post_net": pl.Float64,  # 真实成交后组合：同一小时开盘成交之后，按开盘价、同一决策权益
    "post_gross": pl.Float64, "post_equity": pl.Float64,
    "mtm_net": pl.Float64,  # 小时刻盯市组合：账本该小时收盘
    "mtm_gross": pl.Float64, "mtm_equity": pl.Float64,
    "n_filled": pl.UInt32,  # 这个小时成交的指令数
}
EXPOSURE_HOUR_SCHEMA: dict[str, pl.DataType] = {  # ExposureTrace.hours：逐小时盯市敞口
    "hour_idx": pl.Int64, "mtm_net": pl.Float64, "mtm_gross": pl.Float64, "n_frozen": pl.UInt32,
}
EXPOSURE_CONTRACT_SCHEMA: dict[str, pl.DataType] = {  # ExposureTrace.contracts：每个决策点、每个进入最终目标的合约一行
    "hour_idx": pl.Int64,  # 决策时点（小时下标）
    "symbol": pl.String,
    "tradable": pl.Boolean,  # 这一小时有有效 K 线（指令能成交）
    "retained_w": pl.Float64,  # 真实保留权重 qty × 最后有效价 / 决策权益（空仓 0）
    "pending_w": pl.Float64,  # 这次没有新指令时仍然有效的顺延旧单此刻的权重；没有旧单为 null
    "pre_label": pl.String,  # 复核之前有效的指令（这次要发的，或仍然有效的顺延旧单）；没有指令为 null
    "pre_w": pl.Float64,  # 复核之前这个合约在有效订单组合里的权重（指令的目标；缺线的减仓单按保留仓位；没有指令 = 保留仓位）
    "target_w": pl.Float64,  # 账户级约束之后的目标权重（复核之前；不发指令的合约也有）
    "order": pl.String,  # 最终发出的指令（复核可以压缩 / 撤销 / 改写 / 追加 risk_reduce）；没有为 null
    "order_w": pl.Float64,  # 最终指令的目标权重；没有指令为 null
    "eff_w": pl.Float64,  # 有效订单组合里这个合约的权重（发了指令取指令权重，否则取旧单或保留仓位）
    "note": pl.String,  # 复核标记 compressed / cut / forced_reduce；未改写为 null
}
PENDING_EXIT, PENDING_STAY = "pending_exit", "pending_stay"  # 只读追踪：顺延未成交的建腿指令被资金费过滤降级 / 撤销
CRASH_EXIT, CRASH_STAY = "crash_exit", "crash_stay"  # 只读追踪：崩盘防线把反手做多降级 / 拦截新开多
NO_REVERSAL_RULE = "状态机给出的反手改为只平旧仓（exit_flip），下一次决策按原规则重新判断是否开新仓；其余规则不变"
FUNDING_BUCKET_EDGES: tuple[float, ...] = (0.0003, 0.0006, 0.0008)  # 只读诊断：历史 24h 方向负担分桶的边界 <3 / [3, 6) / [6, 8) / >= 8 bps
FUNDING_BUCKET_LABELS: tuple[str, ...] = ("< 3 bps", "[3, 6) bps", "[6, 8) bps", ">= 8 bps")
VOL_FLOOR = 1e-8  # 年化已实现波动率不超过它时视为零
PHASE_HOURS: tuple[int, ...] = (0, 4, 8, 12, 16, 20)
PHASE_NOT_APPLICABLE = "not_applicable (decision_hours < 24)"  # 阶段二十五 Track 2：decision_hours < 24 时不是决策点的相位不重放，汇总里如实标注
MAKER = "maker"


@dataclass(frozen=True)
class CrashGuard:
    """阶段十三-A 的因果崩盘 / 脱锚接飞刀防线的事前锁定阈值（docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 1；:func:`crash_state`）。

    决策时点 ``t`` 上任一条件触发：``close[t−1h] / close[t−25h] − 1 <= drop_24h``、``close[t−1h] / max(high[t−72h..t−1h]) − 1 <=
    drawdown_72h``、``|mark_close[t−1h] − index_close[t−1h]| / index_close[t−1h] >= depeg``。
    """

    drop_24h: float = -0.25
    drawdown_72h: float = -0.35
    depeg: float = 0.03

    def __post_init__(self) -> None:
        if not -1.0 < self.drop_24h < 0.0 or not -1.0 < self.drawdown_72h < 0.0 or self.depeg <= 0.0:
            raise ValueError("crash_guard 的阈值必须是 drop_24h / drawdown_72h ∈ (−1, 0)、depeg > 0")


@dataclass(frozen=True)
class Calibration:
    """阶段十四-G2 的决策线 D1（因果线性收益校准，docs/PHASE14_G2_SPEC.md 第 3 节）：折前用更早测试折的样本外预测估计斜率
    ``beta_k``，折内固定不更新，把横截面去均值预测替换成 ``tilde_s = beta_k * s`` 再送进原状态机。"""

    beta_min: float = CALIBRATION_BETA_MIN
    beta_max: float = CALIBRATION_BETA_MAX
    min_days: int = CALIBRATION_MIN_DAYS
    min_samples: int = CALIBRATION_MIN_SAMPLES
    hour: int = CALIBRATION_HOUR

    def __post_init__(self) -> None:
        if not 0.0 <= self.beta_min < self.beta_max:
            raise ValueError("calibration 的 beta 范围必须满足 0 <= beta_min < beta_max")
        if self.min_days < 1 or self.min_samples < 1:
            raise ValueError("calibration 的 min_days / min_samples 必须 >= 1")
        if not 0 <= self.hour < 24:
            raise ValueError("calibration.hour 必须在 [0, 24) 内")


@dataclass(frozen=True)
class TradingRules:
    entry_thresh: float = 0.0020
    exit_thresh: float = 0.0004
    rebalance_deadband: float = 0.03
    target_vol_ann: float = 0.15
    n_eff: float = 6.0
    max_single_weight: float = 0.15
    max_gross_leverage: float = 1.0
    sigma_min: float = 0.01
    sigma_max: float = 0.30
    stale_hours: int = 24
    initial_equity: float = 1.0
    periods_per_year: int = 365
    # ---- 阶段二十二-FIX 返工 08：连续数量路径上的全账户事后敞口观测（默认关闭；排在 P0-C / P0-B 的键之前：那些键的相对位置被测试锁定）----
    # ---- 阶段二十三 Track 0：因果 Regime 风险缩放（默认关闭；排在 execution_watch 之前——那个键必须紧挨 phase_budget，其余旧键的相对位置不变；docs/PHASE23_REGISTER.md 第 3.2 (B) 节、口径 K5 / K6）----
    # ---- 阶段三十二 Track 1（默认关闭；排在全部新键之前——从 resize_reduce_fraction 起的旧键相对位置被测试锁定；docs/PHASE32_REGISTER.md 口径 K32-1 ~ K32-3）----
    # ---- 阶段三十四 Track 1A（默认关闭；排在阶段三十三的键之前——旧键相对位置全部不变；docs/PHASE34_REGISTER.md 口径 K34-1）----
    affordability_mode: str | None = None  # 因果可执行预算守卫：None = 关闭；"skip_unaffordable" / "skip_and_reallocate"
    # ---- 阶段三十三 Track 1B / 2A / 2B（默认关闭；排在阶段三十二的键之前——旧键相对位置全部不变；docs/PHASE33_REGISTER.md 口径 K33-3 / K33-4 / K33-5）----
    exchange_filter_profile: str | None = None  # Track 1B：逐币真实交易所过滤器档案（binance_usdm / binance_usdm_u10；None = 关闭，逐字节不变）
    exclude_top_adv_k: int = 0  # Track 2A：月初币池按严格因果 30d ADV 排名剔除前 k 名（0 = 关闭）
    short_weight_scale: float = 1.0  # Track 2B：map_targets 之前把状态机的空头初始权重统一乘这个比例（1.0 = 关闭）
    phase_budget_allow_regime_resize: bool = False  # Track 1A：多批分时组合账户同时兼容 regime_scale_mode 与 resize_fraction（默认 False = 原互斥报错）
    selloff_open_fraction: float | None = None  # Track 1B：BTC 168h 收益低于阈值时空仓新开的目标权重乘这一比例（0.0 = 拦截）；None = 关闭
    selloff_btc_7d_thresh: float = SELLOFF_DEFAULT_THRESH  # Track 1B 的触发阈值（只在 selloff_open_fraction 打开时允许非缺省值；须 < 0）
    # ---- 阶段三十 Track 1：慢入快出的不对称执行（默认 None = 关闭；排在全部新键之前——从 macro_gate_min_z 起的旧键相对位置被测试锁定）----
    resize_reduce_fraction: float | None = None  # D：同向减仓只执行目标差额的这一比例（加仓沿用 resize_fraction）；None = 关闭
    open_fraction: float | None = None  # 空仓新开的目标权重乘这一比例；None = 关闭
    # ---- 阶段二十八 Track 1：非对称大周期方向门控（默认 None = 关闭；排在全部新键之前——从 pred_ema_halflife_days 起的旧键相对位置被测试锁定）----
    macro_gate_min_z: float | None = None  # 慢周期截面 Z-score 的门控下限：sign(s) × z_slow < 它时空仓新开保持空仓、反手降级为只平旧仓；None = 关闭
    # ---- 阶段二十七 Track 1：因果预测平滑（默认 None = 关闭；排在全部新键之前——从 max_adv_participation 起的旧键相对位置被测试锁定）----
    pred_ema_halflife_days: float | None = None  # 原始有效预测的 EMA 半衰期（天），α = 1 − 2^(−Δd / H)；None = 关闭
    # ---- 阶段二十五 Track 1：中市值流动性参与度硬帽（默认关闭；排在阶段二十三 Track 0 的两个键之前——从 regime_scale_mode 起的旧键相对位置被测试锁定）----
    max_adv_participation: float | None = None  # 单币目标名义占该币当月因果 30 日 ADV 的上限比例（如 0.002 = 0.2%）；None = 关闭
    reference_capital_usd: float = 100_000.0  # 换算名义金额用的参考组合资金（USDT）；只在 max_adv_participation 开启时生效
    regime_scale_mode: str = REGIME_OFF  # "off" = 关闭；"defensive"（R0_DEF：m = clip(0.50 + R, 0.50, 1.00)）/ "symmetric"（R0_SYM：m = 0.60 + 0.65 × R）
    # / "r1_b3_defensive"（R1_B3，阶段二十九：同 R0_DEF 的防御式，得分换成 8 指标的 R_b3；序列由 batch3_features.regime_scale_b3 生成）
    regime_defillama_lag: int = 1  # Regime 得分里 DefiLlama 稳定币市值的日度滞后：1 = T−1（正式）、2 = T−2（滞后敏感性格）
    execution_watch: bool = False  # 打开时连续数量账本也在每个撮合小时全部成交之后量一次净 / 总敞口（与离散路径同一时点、同一决策权益）；只观测、不改任何成交
    # ---- 阶段二十二 P0-C（默认关闭；排在 P0-B 的离散数量键之前）----
    phase_budget: tuple[int, ...] | None = None  # B：六时点分批决策的子策略 UTC 小时（升序、等权风险预算）；None = 关闭
    resize_fraction: float | None = None  # D：可选的同向调整只执行目标差额的这一比例；None = 关闭
    # ---- 阶段二十二 P0-B：离散数量成交（默认关闭 = 连续数量账本；字段排在 decision_hours 之前：阶段二十的测试锁定弱信号滤网紧跟 decision_hours，旧键的相对位置全部不变）----
    min_notional: float = 0.0  # 新增风险的最小名义（USDT；账户权益单位）；0 = 不模拟
    qty_step: float | None = None  # 数量步长；None = 不模拟
    margin_rate: float | None = None  # 全仓初始保证金率；None = 不模拟
    reduce_exempt: bool = True  # 只减仓部分不受最小名义约束（币安过滤器的 reduceOnly 豁免；历史生效情况未核实）
    min_notional_strict: bool = False  # 不豁免的敏感性格：只减仓同样受最小名义约束（要求 min_notional > 0 且 reduce_exempt = false）
    decision_hours: int = 4
    # ---- 阶段二十：弱信号滤网（默认关闭 = 阶段十九及以前的原行为；排在 order_review_conservative 之前，旧键相对位置不变）----
    weak_entry_filter_quantile: float = 0.0
    weak_entry_filter_lookback_days: int = 60
    # ---- 阶段十九 P0：保守订单复核（默认关闭 = 阶段十八原行为；字段排在 order_risk_review 之前，旧键相对位置不变）----
    order_review_conservative: bool = False
    # ---- 阶段十八 P0：订单复核与主动调仓日历（默认关闭 = 阶段十七及以前的原行为；排在 deadband_post_scale 之前，旧键的相对位置不变）----
    order_risk_review: bool = False
    decision_stride_days: int = 1
    decision_day_phase: int = 0
    # ---- 阶段十七-ENG：缩放后死区（默认关闭 = 原行为；同向调仓的死区比较挪到账户级缩放之后；排在 no_reversal 之前，不破坏旧键的相对位置）----
    deadband_post_scale: bool = False
    # ---- 阶段十六：不反手对照（默认关闭 = 原行为；纯规则对照开关，只改状态机的两个反手分支；排在阶段十四 / 十三-A / 十一 / 十的键之前：那些键的位置被测试锁定）----
    no_reversal: bool = False
    # ---- 阶段十四-G2：决策线 D1 因果线性校准（默认关闭 = None；排在阶段十三-A 的键之前，阶段十 / 十一的键位置不动）----
    calibration: Calibration | None = None
    # ---- 阶段十三-A：因果崩盘 / 脱锚接飞刀防线（默认关闭 = None；排在阶段十 / 十一键之前：那两组键的字段位置被测试锁定）----
    crash_guard: CrashGuard | None = None
    # ---- 阶段十一：历史 24 小时方向资金费负担过滤（默认关闭 = None；docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 2.3）----
    # 排在阶段十的 8 个键之前：那 8 个键必须仍是本类最后 8 个字段（阶段十的测试如此锁定）
    funding_filter_24h_cap: float | None = None
    # ---- 阶段十 Round 1.5 交易映射修复（默认关闭 = 阶段九原行为，docs/PHASE10_AI_R15_SPEC.md 1.2 ~ 1.5）----
    signal_mode: str = RAW
    weight_state_mode: str = TARGET
    net_exposure_cap: float | None = None
    portfolio_vol_target_ann: float | None = None
    portfolio_vol_lookback_days: int = 20
    portfolio_vol_min_days: int = 15
    portfolio_vol_scale_min: float = 0.25
    portfolio_vol_scale_max: float = 1.00

    def __post_init__(self) -> None:
        if min(self.entry_thresh, self.exit_thresh, self.rebalance_deadband, self.target_vol_ann, self.n_eff) <= 0:
            raise ValueError("门槛、目标波动与 N_eff 必须 > 0")
        if not 0.0 < self.exit_thresh <= self.entry_thresh:
            raise ValueError("需要 0 < exit_thresh <= entry_thresh")
        if not 0.0 < self.sigma_min < self.sigma_max:
            raise ValueError("需要 0 < sigma_min < sigma_max")
        if self.max_single_weight <= 0 or self.max_gross_leverage <= 0 or self.initial_equity <= 0:
            raise ValueError("权重上限、杠杆上限与初始权益必须 > 0")
        if self.stale_hours < 1 or self.decision_hours < 1 or 24 % self.decision_hours:
            raise ValueError("stale_hours 必须 >= 1，decision_hours 必须能整除 24 小时")
        if self.funding_filter_24h_cap is not None and self.funding_filter_24h_cap <= 0:
            raise ValueError("funding_filter_24h_cap 必须 > 0 或为 null")
        if self.crash_guard is not None and not self.phase10:
            raise ValueError("crash_guard 只与阶段十交易映射同时使用（阶段十三-A 的四组配置都开启 cs_demean / mtm / 净敞口上限 / 组合波动缩放）")
        if self.calibration is not None and not self.phase10:
            raise ValueError("calibration 只与阶段十交易映射同时使用（阶段十四-G2 的 D1 配置都开启 cs_demean / mtm / 净敞口上限 / 组合波动缩放）")
        if self.calibration is not None and self.signal_mode != CS_DEMEAN:
            raise ValueError("calibration（D1）只配合 signal_mode: cs_demean 使用：校准作用在截面去均值后的预测分数上（规格书 3.2）")
        if self.no_reversal and not self.phase10:
            raise ValueError("no_reversal（阶段十六不反手对照）只与阶段十交易映射同时使用（对照四组都开启 cs_demean / mtm / 净敞口上限 / 组合波动缩放）")
        if self.deadband_post_scale and not self.phase10:
            raise ValueError("deadband_post_scale（阶段十七-ENG 缩放后死区）只与阶段十交易映射同时使用（死区比较挪到账户级缩放之后）")
        if self.decision_stride_days < 1 or isinstance(self.decision_stride_days, bool):
            raise ValueError("decision_stride_days 必须 >= 1（1 = 每日决策）")
        if not 0 <= self.decision_day_phase < self.decision_stride_days:
            raise ValueError("decision_day_phase 必须落在 [0, decision_stride_days) 内")
        if self.decision_stride_days > 1 and (self.decision_hours != 24 or not self.phase10):
            raise ValueError("decision_stride_days > 1（主动调仓日历）只与 decision_hours = 24 的阶段十交易映射同时使用（每日 UTC 00 风险检查照常）")
        if self.order_risk_review and not self.phase10:
            raise ValueError("order_risk_review（阶段十八 P0 订单复核）只与阶段十交易映射同时使用（复核的是账户级约束之后的最后一版订单）")
        if self.order_review_conservative and not (self.order_risk_review and self.phase10):
            raise ValueError("order_review_conservative（阶段十九 P0 保守订单复核）要求 trading.order_risk_review: true 且 phase10")
        if not 0.0 <= self.weak_entry_filter_quantile < 1.0:
            raise ValueError("weak_entry_filter_quantile 必须落在 [0, 1) 内（0 = 关闭）")
        if isinstance(self.weak_entry_filter_lookback_days, bool) or self.weak_entry_filter_lookback_days < 1:
            raise ValueError("weak_entry_filter_lookback_days 必须 >= 1")
        if self.weak_entry_filter_quantile > 0.0 and not self.phase10:
            raise ValueError("weak_entry_filter_quantile > 0（阶段二十弱信号滤网）只与阶段十交易映射同时使用")
        if self.weak_entry_filter_quantile > 0.0 and self.decision_hours != 24:
            raise ValueError("weak_entry_filter_quantile > 0（阶段二十弱信号滤网）只配 decision_hours = 24（每日一个决策日）")
        if self.signal_mode not in SIGNAL_MODES:
            raise ValueError(f"signal_mode 只能是 {SIGNAL_MODES} 之一，得到 {self.signal_mode!r}")
        if self.weight_state_mode not in WEIGHT_STATE_MODES:
            raise ValueError(f"weight_state_mode 只能是 {WEIGHT_STATE_MODES} 之一，得到 {self.weight_state_mode!r}")
        if self.net_exposure_cap is not None and not 0.0 < self.net_exposure_cap <= self.max_gross_leverage:
            raise ValueError("net_exposure_cap 必须落在 (0, max_gross_leverage] 内或为 null")
        if self.portfolio_vol_target_ann is not None and self.portfolio_vol_target_ann <= 0:
            raise ValueError("portfolio_vol_target_ann 必须 > 0 或为 null")
        if self.portfolio_vol_lookback_days < 1 or not 1 <= self.portfolio_vol_min_days <= self.portfolio_vol_lookback_days:
            raise ValueError("需要 portfolio_vol_lookback_days >= 1 且 1 <= portfolio_vol_min_days <= portfolio_vol_lookback_days")
        if not 0.0 < self.portfolio_vol_scale_min <= self.portfolio_vol_scale_max:
            raise ValueError("需要 0 < portfolio_vol_scale_min <= portfolio_vol_scale_max")
        if self.min_notional < 0.0 or isinstance(self.min_notional, bool):
            raise ValueError("min_notional 必须 >= 0（0 = 不模拟最小名义）")
        if self.qty_step is not None and not (self.qty_step > 0.0 and math.isfinite(self.qty_step)):
            raise ValueError("qty_step 必须 > 0 且有限，或为 null")
        if self.margin_rate is not None and self.margin_rate <= 0.0:
            raise ValueError("margin_rate 必须 > 0 或为 null")
        if self.min_notional_strict and (self.min_notional <= 0.0 or self.reduce_exempt):
            raise ValueError("min_notional_strict（不豁免的敏感性格）要求 min_notional > 0 且 reduce_exempt: false")
        if self.max_adv_participation is not None and (
            isinstance(self.max_adv_participation, bool) or not math.isfinite(self.max_adv_participation)
            or not 0.0 < self.max_adv_participation <= 1.0
        ):
            raise ValueError("max_adv_participation 必须落在 (0, 1] 内或为 null")
        if isinstance(self.reference_capital_usd, bool) or not math.isfinite(self.reference_capital_usd) or self.reference_capital_usd <= 0.0:
            raise ValueError("reference_capital_usd 必须 > 0 且有限")
        if self.pred_ema_halflife_days is not None:
            if isinstance(self.pred_ema_halflife_days, bool) or not math.isfinite(self.pred_ema_halflife_days) or self.pred_ema_halflife_days <= 0.0:
                raise ValueError("pred_ema_halflife_days 必须 > 0 且有限，或为 null")
            if not self.phase10:
                raise ValueError("pred_ema_halflife_days（阶段二十七 Track 1 因果预测平滑）只与阶段十交易映射同时使用")
            if self.phase_budget is not None:
                raise ValueError("pred_ema_halflife_days 不与 phase_budget（六时点组合账户引擎）同时使用")
        if self.macro_gate_min_z is not None:  # 阶段二十八 Track 1：大周期方向门控只配 cs_demean 的 A / D 路径
            if isinstance(self.macro_gate_min_z, bool) or not math.isfinite(self.macro_gate_min_z) or self.macro_gate_min_z >= 0.0:
                raise ValueError("macro_gate_min_z 必须是负的有限数或为 null（门控只拦逆大周期的新腿）")
            if not self.phase10 or self.signal_mode != CS_DEMEAN:
                raise ValueError("macro_gate_min_z（阶段二十八 Track 1 大周期方向门控）只与阶段十映射 + cs_demean 同时使用")
            if self.phase_budget is not None:
                raise ValueError("macro_gate_min_z 不与 phase_budget（六时点组合账户引擎）同时使用")
        if self.max_adv_participation is not None and not self.phase10:
            raise ValueError("max_adv_participation（阶段二十五 Track 1 流动性参与度硬帽）只与阶段十交易映射同时使用")
        if self.max_adv_participation is not None and self.phase_budget is not None:
            raise ValueError("max_adv_participation 不与 phase_budget（六时点组合账户引擎）同时使用")
        if self.phase22 and not self.phase10:
            raise ValueError("min_notional / qty_step / margin_rate（阶段二十二 P0-B 离散数量成交）只与阶段十交易映射同时使用")
        if self.phase_budget is not None:
            if not isinstance(self.phase_budget, tuple):  # YAML 里的列表统一成元组（冻结数据类）
                object.__setattr__(self, "phase_budget", tuple(self.phase_budget))
            if (
                not self.phase_budget or tuple(sorted(set(self.phase_budget))) != tuple(self.phase_budget)
                or any(isinstance(hour, bool) or not isinstance(hour, int) or not 0 <= hour < 24 for hour in self.phase_budget)
            ):
                raise ValueError("phase_budget 必须是 0 ~ 23 互不相同的整数（升序）")
            if not self.phase10:
                raise ValueError("phase_budget（六时点组合账户）只与阶段十交易映射同时使用")
            if self.resize_fraction is not None and not self.phase_budget_allow_regime_resize:  # 阶段三十二 Track 1A：开关打开时放行（口径 K32-2）
                raise ValueError("phase_budget 不与 resize_fraction 同时使用（B 与 D 各自只相对 A 改一项）")
            if self.crash_guard is not None or self.calibration is not None or self.no_reversal or self.decision_stride_days > 1 or self.phase20:
                raise ValueError("phase_budget（六时点组合账户）不支持崩盘防线、D1 校准、弱信号滤网、不反手与主动调仓日历")
            if self.signal_mode != CS_DEMEAN or self.weight_state_mode != MTM or self.decision_hours != 24:
                raise ValueError("phase_budget（六时点组合账户）只配 cs_demean 信号、mtm 状态口径与 decision_hours = 24")
        if self.resize_fraction is not None:
            if not 0.0 < self.resize_fraction <= 1.0:
                raise ValueError("resize_fraction 必须在 (0, 1] 内")
            if not self.phase10:
                raise ValueError("resize_fraction（部分调仓）只与阶段十交易映射同时使用")
        for key in PHASE30_TRADING_KEYS:  # 阶段三十 Track 1：慢入快出的两个键（默认 None = 关闭）
            value = getattr(self, key)
            if value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{key} 必须落在 (0, 1] 内或为 null")
            if not self.phase10:
                raise ValueError(f"{key}（阶段三十 Track 1 慢入快出）只与阶段十交易映射同时使用")
            if self.phase_budget is not None:
                raise ValueError(f"{key} 不与 phase_budget（六时点组合账户引擎）同时使用")
        if self.resize_reduce_fraction is not None and self.resize_fraction is None:
            raise ValueError("resize_reduce_fraction（同向减仓比例）要求 trading.resize_fraction 给出（它细分 D 路径的减仓一侧）")
        if self.regime_scale_mode not in (REGIME_OFF, *REGIME_MODES):
            raise ValueError(
                f"regime_scale_mode 只能是 {REGIME_OFF!r} / {REGIME_DEFENSIVE!r} / {REGIME_SYMMETRIC!r} / {REGIME_B3!r}，得到 {self.regime_scale_mode!r}"
            )
        if isinstance(self.regime_defillama_lag, bool) or self.regime_defillama_lag not in REGIME_LAGS:
            raise ValueError(f"regime_defillama_lag 只能是 {list(REGIME_LAGS)}（DefiLlama 的 T−1 / T−2 日度滞后），得到 {self.regime_defillama_lag!r}")
        if self.regime_scale_mode != REGIME_OFF:
            if not (self.phase10 and self.deadband_post_scale):
                raise ValueError("regime_scale_mode（阶段二十三 Track 0）只与阶段十交易映射 + deadband_post_scale 同时使用（统一 P0 执行基线）")
            if self.phase_budget is not None and not self.phase_budget_allow_regime_resize:  # 阶段三十二 Track 1A：开关打开时放行（口径 K32-2）
                raise ValueError("regime_scale_mode 不与 phase_budget（B 路径的六时点组合账户）同时使用（阶段二十三只登记 A / D 两条路径）")
        elif self.regime_defillama_lag != 1:
            raise ValueError("regime_defillama_lag 只与 regime_scale_mode 同时使用（模式为 off 时保持缺省 1）")
        if self.phase_budget_allow_regime_resize:  # 阶段三十二 Track 1A（docs/PHASE32_REGISTER.md 口径 K32-2）：只对多批组合账户有意义
            if not self.phase_budget:
                raise ValueError("phase_budget_allow_regime_resize（阶段三十二 Track 1A）要求 phase_budget 已给出（它放行的是多批组合账户与 regime_scale_mode / resize_fraction 的组合）")
        if self.selloff_open_fraction is not None:  # 阶段三十二 Track 1B：因果暴跌防线（口径 K32-3）
            fraction = self.selloff_open_fraction
            if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
                raise ValueError("selloff_open_fraction 必须落在 [0, 1] 内或为 null（0 = 拦截空仓新开）")
            if not self.phase10:
                raise ValueError("selloff_open_fraction（阶段三十二 Track 1B 因果暴跌防线）只与阶段十交易映射同时使用")
            if self.open_fraction is not None or self.phase_budget is not None:
                raise ValueError("selloff_open_fraction 不与 open_fraction / phase_budget 同时使用")
            thresh = self.selloff_btc_7d_thresh
            if isinstance(thresh, bool) or not math.isfinite(thresh) or thresh >= 0.0:
                raise ValueError("selloff_btc_7d_thresh 必须是负的有限数（本轮全部实验锁定 -0.05）")
        elif self.selloff_btc_7d_thresh != SELLOFF_DEFAULT_THRESH:
            raise ValueError("selloff_btc_7d_thresh 只与 selloff_open_fraction 同时使用（开关关闭时保持缺省 -0.05）")
        if self.affordability_mode is not None:  # 阶段三十四 Track 1A（口径 K34-1）：因果可执行预算守卫
            if self.affordability_mode not in AFFORDABILITY_MODES:
                raise ValueError(f"affordability_mode 只能是 None 或 {list(AFFORDABILITY_MODES)} 之一，得到 {self.affordability_mode!r}")
            if not self.phase10:
                raise ValueError("affordability_mode（阶段三十四 Track 1A 因果可执行预算守卫）只与阶段十交易映射同时使用")
            if self.exchange_filter_profile is None and self.min_notional == 0.0:
                raise ValueError(
                    "affordability_mode 开启时必须提供逐币过滤器档案（exchange_filter_profile）或 min_notional > 0：连续无过滤器配置下没有最小可执行名义，空开关拒绝装载"
                )
            if self.phase_budget is not None:
                raise ValueError("affordability_mode 不与 phase_budget（六时点组合账户引擎）同时使用")
        if self.exchange_filter_profile is not None:
            if self.exchange_filter_profile not in EXCHANGE_FILTER_PROFILES:
                raise ValueError(f"exchange_filter_profile 只能是 {list(EXCHANGE_FILTER_PROFILES)} 之一或 null，得到 {self.exchange_filter_profile!r}")
            if not self.phase10:
                raise ValueError("exchange_filter_profile（阶段三十三 Track 1B 逐币交易所过滤器）只与阶段十交易映射同时使用")
            if self.phase_budget is not None:
                raise ValueError("exchange_filter_profile 不与 phase_budget（六时点组合账户引擎）同时使用")
        if isinstance(self.exclude_top_adv_k, bool) or not isinstance(self.exclude_top_adv_k, int) or self.exclude_top_adv_k < 0:
            raise ValueError(f"exclude_top_adv_k 必须是非负整数（0 = 关闭），得到 {self.exclude_top_adv_k!r}")
        if self.exclude_top_adv_k > 0:
            if not self.phase10:
                raise ValueError("exclude_top_adv_k（阶段三十三 Track 2A 剔除大市值）只与阶段十交易映射同时使用")
            if self.phase_budget is not None:
                raise ValueError("exclude_top_adv_k 不与 phase_budget（六时点组合账户引擎）同时使用")
        if isinstance(self.short_weight_scale, bool) or not isinstance(self.short_weight_scale, (int, float)) or not math.isfinite(float(self.short_weight_scale)) \
                or not 0.0 < float(self.short_weight_scale) <= 1.0:
            raise ValueError(f"short_weight_scale 必须落在 (0, 1] 内（1.0 = 关闭），得到 {self.short_weight_scale!r}")
        if float(self.short_weight_scale) != 1.0:
            if not self.phase10:
                raise ValueError("short_weight_scale（阶段三十三 Track 2B 空头预算缩放）只与阶段十交易映射同时使用")
            if self.phase_budget is not None:
                raise ValueError("short_weight_scale 不与 phase_budget（六时点组合账户引擎）同时使用")
            if self.signal_mode not in (CS_DEMEAN, CS_ZSCORE):
                raise ValueError("short_weight_scale 只配 cs_demean / cs_zscore（在 map_targets 之前作用于状态机给出的空头权重）")

    @property
    def phase10(self) -> bool:
        """任一阶段十映射开关开启（预测去均值 / 盯市权重状态 / 净敞口上限 / 组合波动缩放）；全关时走阶段九的原代码路径。"""
        return (
            self.signal_mode != RAW or self.weight_state_mode != TARGET or self.net_exposure_cap is not None
            or self.portfolio_vol_target_ann is not None
        )

    @property
    def phase23(self) -> bool:
        """阶段二十三 Track 0 的因果 Regime 风险缩放开启（``regime_scale_mode`` 不为 ``off``）。"""
        return self.regime_scale_mode != REGIME_OFF

    @property
    def phase11(self) -> bool:
        """阶段十一的历史资金费负担过滤开启（``funding_filter_24h_cap`` 不为 None）。"""
        return self.funding_filter_24h_cap is not None

    @property
    def phase13(self) -> bool:
        """阶段十三-A 的崩盘 / 脱锚接飞刀防线开启（``crash_guard`` 不为 None）。"""
        return self.crash_guard is not None

    @property
    def phase14(self) -> bool:
        """阶段十四-G2 的决策线 D1 因果线性校准开启（``calibration`` 不为 None）。"""
        return self.calibration is not None

    @property
    def phase16(self) -> bool:
        """阶段十六的不反手对照开启（``no_reversal``）：状态机的反手改为只平旧仓（动作记 ``exit_flip``）。"""
        return self.no_reversal

    @property
    def phase17(self) -> bool:
        """阶段十七-ENG 的缩放后死区开启（``deadband_post_scale``）：同向调仓的死区比较挪到账户级缩放之后。"""
        return self.deadband_post_scale

    @property
    def phase18(self) -> bool:
        """阶段十八 P0 的任一开关开启（订单复核 / 主动调仓日历）。"""
        return self.order_risk_review or self.decision_stride_days > 1

    @property
    def phase19(self) -> bool:
        """阶段十九 P0 的开关开启（保守订单复核）。"""
        return self.order_review_conservative

    @property
    def phase20(self) -> bool:
        """阶段二十的弱信号滤网开启（``weak_entry_filter_quantile > 0``）。"""
        return self.weak_entry_filter_quantile > 0.0

    @property
    def phase22(self) -> bool:
        """阶段二十二 P0-B 的离散数量成交开启（``min_notional > 0`` / ``qty_step`` / ``margin_rate`` 任一给出）。"""
        return self.min_notional > 0.0 or self.qty_step is not None or self.margin_rate is not None

    @property
    def phase22c(self) -> bool:
        """阶段二十二 P0-C 的开关开启（``phase_budget`` / ``resize_fraction`` 任一给出）。"""
        return self.phase_budget is not None or self.resize_fraction is not None

    @property
    def phase25_adv_cap(self) -> bool:
        """阶段二十五 Track 1 的流动性参与度硬帽开启（``max_adv_participation`` 给出）。"""
        return self.max_adv_participation is not None

    @property
    def phase27(self) -> bool:
        """阶段二十七 Track 1 的因果预测平滑开启（``pred_ema_halflife_days`` 给出）。"""
        return self.pred_ema_halflife_days is not None

    @property
    def phase28(self) -> bool:
        """阶段二十八 Track 1 的大周期方向门控开启（``macro_gate_min_z`` 给出）。"""
        return self.macro_gate_min_z is not None

    @property
    def phase30(self) -> bool:
        """阶段三十 Track 1 的慢入快出开启（``resize_reduce_fraction`` / ``open_fraction`` 任一给出）。"""
        return self.resize_reduce_fraction is not None or self.open_fraction is not None

    @property
    def selloff(self) -> bool:
        """阶段三十二 Track 1B 的因果暴跌防线开启（``selloff_open_fraction`` 给出）。"""
        return self.selloff_open_fraction is not None

    @property
    def phase33_filter(self) -> bool:
        """阶段三十三 Track 1B 的逐币交易所过滤器开启（``exchange_filter_profile`` 给出）。"""
        return self.exchange_filter_profile is not None

    @property
    def phase34_afford(self) -> bool:
        """阶段三十四 Track 1A 的因果可执行预算守卫开启（``affordability_mode`` 给出）。"""
        return self.affordability_mode is not None

    @property
    def discrete(self) -> bool:
        """离散数量成交引擎是否接管开盘成交：阶段二十二 P0-B 的三个键任一给出，或阶段三十三 Track 1B 的逐币档案给出。"""
        return self.phase22 or self.exchange_filter_profile is not None


def causal_btc_168h_returns(dense: DensePanel, btc_symbol: str) -> np.ndarray:
    """阶段三十二 Track 1B 的纯因果 BTC 168h 收益序列（docs/PHASE32_REGISTER.md 口径 K32-3）：``[n_hours]``，小时下标 ``i >= 169`` 处为
    ``close[i − 1] / close[i − 169] − 1``（两根 K 线都有效、都有限且分母 ``> 0``，否则 NaN）；``i < 169`` 恒 NaN。严格只读 ``≤ i − 1`` 的 K 线——
    篡改任何 ``>= i`` 的未来 K 线，``i`` 处及之前的取值不变。"""
    j = dense.index_of(btc_symbol)
    close = np.asarray(dense.close[j], dtype=np.float64)
    valid = np.asarray(dense.valid[j], dtype=bool)
    n = close.size
    out = np.full(n, np.nan, dtype=np.float64)
    reach = SELLOFF_WINDOW_HOURS + 1
    if n >= reach:
        first = close[: n - reach]  # close[i − 169]，i = 169 … n − 1（共 n − 169 个）
        last = close[SELLOFF_WINDOW_HOURS : n - 1]  # close[i − 1]
        ok = valid[: n - reach] & valid[SELLOFF_WINDOW_HOURS : n - 1] & np.isfinite(first) & np.isfinite(last) & (first > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[reach:] = np.where(ok, last / first - 1.0, np.nan)
    return out


def signal_day(now: datetime, rules: TradingRules) -> bool:
    """这个决策时点是否读预测、走状态机（主动调仓日历）：``stride = 1`` 恒为真；否则 ``(now.date() − REBALANCE_ANCHOR).days % stride ==
    decision_day_phase``。锚点是固定日历日期，所以相位跨折连续、与回放起点无关；锚点之前的日期按同一算式取模。"""
    if rules.decision_stride_days == 1:
        return True
    return (now.date() - REBALANCE_ANCHOR).days % rules.decision_stride_days == rules.decision_day_phase


class ExposureTrace:
    """只读的敞口追踪（``run_backtest(..., exposure_trace=ExposureTrace())``；缺省不记录、不改任何交易）。

    * ``decisions``：阶段十映射下每个决策点一行（:data:`EXPOSURE_DECISION_SCHEMA`）——约束后目标、有效订单组合（复核前 / 后）、冻结仓位自己的
      合计、复核计数；同一小时开盘成交之后与小时末分别补上「真实成交后组合」（按开盘价、同一决策权益）与「小时末盯市组合」；
    * ``contracts``：每个决策点、每个进入最终目标的合约一行（:data:`EXPOSURE_CONTRACT_SCHEMA`）；
    * ``hours``：逐小时 ``(hour_idx, 盯市净敞口, 盯市总名义, 冻结合约数)``（:data:`EXPOSURE_HOUR_SCHEMA`）。
    """

    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []
        self.contracts: list[tuple] = []
        self.hours: list[tuple] = []

    def frames(self) -> dict[str, pl.DataFrame]:
        return {
            "decisions": pl.DataFrame(self.decisions, schema=EXPOSURE_DECISION_SCHEMA, orient="row"),
            "contracts": pl.DataFrame(self.contracts, schema=EXPOSURE_CONTRACT_SCHEMA, orient="row"),
            "hours": pl.DataFrame(self.hours, schema=EXPOSURE_HOUR_SCHEMA, orient="row"),
        }


@dataclass(frozen=True)
class CostSpec:
    fee_one_way: float
    taker_one_way: float
    tag: str = ""


def cost_levels(fee_one_way: float, stress_levels: tuple[float, ...], maker_fee: float, maker_taker: float) -> dict[str, CostSpec]:
    """四档永续单边（含基准）+ 小资金 Maker 专项档，键是 ``f"{cost:.4%}"``（Maker 档为 ``maker``）。"""
    levels = {f"{cost:.4%}": CostSpec(cost, cost) for cost in sorted({*stress_levels, fee_one_way})}
    levels[MAKER] = CostSpec(maker_fee, maker_taker, MAKER)
    return levels


# --------------------------------------------------------------------------------------
# 交易映射（纯函数）
# --------------------------------------------------------------------------------------
def base_weight(sigma_day: np.ndarray | float, rules: TradingRules, adv_cap: float | None = None) -> np.ndarray:
    """单币波动率定仓的基础目标绝对权重 ``min(单币上限, (target_vol / sqrt(365)) / (sigma_day × sqrt(N_eff)))``。

    单币上限缺省是 ``max_single_weight``；阶段二十五 Track 1 给出 ``adv_cap``（:func:`adv_participation_caps` 里该合约当月的值）时
    收紧为 ``min(max_single_weight, adv_cap)``；``adv_cap`` 为 None 时与原式逐位相同。
    """
    sigma = np.clip(np.asarray(sigma_day, dtype=np.float64), rules.sigma_min, rules.sigma_max)
    limit = rules.max_single_weight if adv_cap is None else min(rules.max_single_weight, adv_cap)
    with np.errstate(invalid="ignore"):
        return np.minimum(limit, rules.target_vol_ann / math.sqrt(365.0) / (sigma * math.sqrt(rules.n_eff)))


def adv_participation_caps(dense: DensePanel, members: Sequence[int], month_start: datetime, rules: TradingRules) -> dict[int, float]:
    """阶段二十五 Track 1：``month_start`` 当月币池各合约的单币权重上限
    ``min(max_single_weight, max_adv_participation × ADV_j / reference_capital_usd)``（:class:`TradingRules` 的两个新键）。

    ``ADV_j`` 是合约 j 在 ``month_start`` 的因果 30 天日均成交额，与 :func:`src.indep_ai.universe.monthly_cross_section` 的 ``adv_usd`
    同一算式：截断时刻 ``month_start − 1h`` 之前 :data:`ADV_PARTICIPATION_WINDOW_BARS` 个小时槽位的有效成交额之和 / 槽位数 × 24
    （面板起点之前的槽位不计）。只收紧单币上限（新开 / 加仓的目标权重），不拦截退池与平仓。
    """
    cutoff = dense.hour_index(month_start) - 1
    if cutoff < 0:
        raise ValueError(f"{month_start} 之前没有可用的 K 线，无法计算参与度硬帽的 ADV")
    window = ADV_PARTICIPATION_WINDOW_BARS
    caps: dict[int, float] = {}
    for j in members:
        total = dense.cum_qv[j, cutoff] - (dense.cum_qv[j, cutoff - window] if cutoff - window >= 0 else 0.0)
        adv = total / window * 24.0
        caps[j] = min(rules.max_single_weight, rules.max_adv_participation * adv / rules.reference_capital_usd)
    return caps


def decide_target(w_cur: float, y_hat: float, w_base: float, rules: TradingRules) -> tuple[float, str]:
    """成本死区状态转移：返回 ``(目标权重, 动作)``；动作为 ``hold`` / ``stay`` 时不发指令。

    阶段十六的不反手对照（``rules.no_reversal``，默认关闭）：两个反手分支改为 ``(0, exit_flip)``——先平旧仓，下一次决策时状态机读到
    空仓、按同一套规则重新判断是否开新仓；其余分支逐位不变。
    """
    flip = (0.0, EXIT_FLIP) if rules.no_reversal else None
    if w_cur == 0.0:
        if y_hat > rules.entry_thresh:
            return w_base, OPEN
        if y_hat < -rules.entry_thresh:
            return -w_base, OPEN
        return 0.0, STAY
    if w_cur > 0.0:
        if y_hat < -rules.entry_thresh:
            return flip or (-w_base, REVERSE)
        if y_hat < rules.exit_thresh:
            return 0.0, EXIT
        if abs(w_base - w_cur) > rules.rebalance_deadband:
            return w_base, RESIZE
        return w_cur, HOLD
    if y_hat > rules.entry_thresh:
        return flip or (w_base, REVERSE)
    if y_hat > -rules.exit_thresh:
        return 0.0, EXIT
    if abs(w_base - abs(w_cur)) > rules.rebalance_deadband:
        return -w_base, RESIZE
    return w_cur, HOLD


def leverage_scale(weights: dict[int, float], cap: float) -> float:
    """把 ``Σ |w|`` 等比缩放至上限 ``cap`` 所需的系数（不超过上限时为 1）。"""
    gross = math.fsum(abs(w) for w in weights.values())
    return min(1.0, cap / gross) if gross > 0.0 else 1.0


# --------------------------------------------------------------------------------------
# 阶段十交易映射流水线（纯函数；规格书 1.2、1.4、1.5）
# --------------------------------------------------------------------------------------
def gross_and_net(weights: Mapping[int, float]) -> tuple[float, float]:
    """``(Σ|w|, L − S)``：总名义杠杆与净敞口（多头之和 − 空头之和，与 :func:`cap_net_exposure` 的校验同一算式）。"""
    longs = [w for w in weights.values() if w > 0.0]
    shorts = [-w for w in weights.values() if w < 0.0]
    return math.fsum(abs(w) for w in weights.values()), math.fsum(longs) - math.fsum(shorts)


def demean_scores(scores: Mapping[int, float]) -> dict[int, float] | None:
    """``signal_mode: cs_demean``：同一决策时点内对全部有效预测去均值 ``y - fsum(y over V_t) / |V_t|``。

    成员不足 2 个时返回 None（当期不进入状态机、持仓顺延）。
    """
    if len(scores) < 2:
        return None
    mean = math.fsum(scores.values()) / len(scores)
    return {j: value - mean for j, value in scores.items()}


def zscore_scores(scores: Mapping[int, float]) -> dict[int, float] | None:
    """``signal_mode: cs_zscore``（阶段十二-A，规格书 2.2）：同一决策时点内对全部有效预测做横截面 Z-score
    ``z = (y − fsum(y over V_t) / |V_t|) / sigma_t``，``sigma_t`` 是样本标准差（``ddof = 1``）。

    成员不足 :data:`CS_ZSCORE_MIN_MEMBERS` 个，或 ``sigma_t`` 不超过 :data:`CS_ZSCORE_STD_FLOOR` 时返回 None（当期不进入状态机、
    持仓顺延）。只用当前决策时点的预测截面，不读任何别的时点。
    """
    n = len(scores)
    if n < CS_ZSCORE_MIN_MEMBERS:
        return None
    mean = math.fsum(scores.values()) / n
    sigma = math.sqrt(math.fsum((value - mean) ** 2 for value in scores.values()) / (n - 1))
    if not sigma > CS_ZSCORE_STD_FLOOR:
        return None
    return {j: (value - mean) / sigma for j, value in scores.items()}


def cap_net_exposure(weights: Mapping[int, float], cap: float | None) -> dict[int, float]:
    """净敞口硬约束（规格书 1.5 第 2 步）：净敞口的绝对值超过 ``cap`` 时，只把超出的那一侧（多头或空头）等比乘到恰好达标，
    另一侧一个比特都不动，不翻转任何符号；``cap`` 为 None 或未超标时原样返回。"""
    out = dict(weights)
    if cap is None:
        return out
    longs = [j for j, w in out.items() if w > 0.0]
    shorts = [j for j, w in out.items() if w < 0.0]
    long_sum, short_sum = math.fsum(out[j] for j in longs), math.fsum(-out[j] for j in shorts)
    net = long_sum - short_sum
    if abs(net) <= cap:
        return out
    side, heavy = (longs, long_sum) if net > 0.0 else (shorts, short_sum)
    light = short_sum if net > 0.0 else long_sum
    factor = (light + cap) / heavy  # 恒 < 1：重侧缩放后 净敞口 = ±cap
    for j in side:
        out[j] *= factor
    # 浮点尾差：等比缩放后 |L − S| 可能比上限高出 1 ~ 2 个 ulp，把重侧绝对值最大的权重逐 ulp 下调，直到严格不超
    for _ in range(64):
        long_sum, short_sum = math.fsum(out[j] for j in longs), math.fsum(-out[j] for j in shorts)
        if abs(long_sum - short_sum) <= cap:
            break
        largest = max(side, key=lambda j: (abs(out[j]), -j))
        out[largest] = math.nextafter(out[largest], 0.0)
    return out


def fit_gross(weights: Mapping[int, float], cap: float) -> dict[int, float]:
    """总名义杠杆硬上限（规格书 1.5 第 4 步）：``Σ |w| > cap`` 时全部目标等比缩放，并把浮点尾差逐 ulp 修到严格 ``Σ |w| <= cap``。"""
    out = dict(weights)
    gross = gross_and_net(out)[0]
    if gross <= cap or gross <= 0.0:
        return out
    out = {j: w * (cap / gross) for j, w in out.items()}
    for _ in range(64):
        if gross_and_net(out)[0] <= cap:
            break
        largest = max(out, key=lambda j: (abs(out[j]), -j))
        out[largest] = math.nextafter(out[largest], 0.0)
    return out


def vol_scale(day_equity: Sequence[float], rules: TradingRules) -> tuple[float, int, float | None]:
    """组合级因果波动率缩放系数（规格书 1.5 第 3 步）。返回 ``(s_vol, 参与计算的日收益个数, 年化已实现波动率或 None)``。

    ``day_equity`` 是截至上一根已闭合 K 线、各 UTC 自然日 23:00 的权益（升序）；首日收益的前值取初始权益。
    只取最近 ``portfolio_vol_lookback_days`` 个日收益：不足 ``portfolio_vol_min_days`` 天或年化波动不超过 ``VOL_FLOOR`` 时
    ``s_vol = 1``；权益序列出现非正或非有限值时波动率没有定义，取最保守的 ``scale_min``。
    """
    target = rules.portfolio_vol_target_ann
    if target is None:
        return 1.0, 0, None
    lookback = rules.portfolio_vol_lookback_days
    if lookback > 0 and len(day_equity) > lookback:  # 阶段三十一-B：已闭合的日子足够多时用不到初始权益，直接取尾部（与整条拼接后切片逐位相同，省掉每次决策复制整条日权益）
        points = np.asarray(day_equity[-(lookback + 1):], dtype=np.float64)
    else:
        points = np.asarray([rules.initial_equity, *day_equity][-(lookback + 1):], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):  # 权益为 0 或非有限值时留给下面的检查按最保守取值
        returns = points[1:] / points[:-1] - 1.0
    n_days = int(returns.size)
    if n_days < rules.portfolio_vol_min_days:
        return 1.0, n_days, None
    if not np.all(np.isfinite(points)) or np.any(points <= 0.0):
        return float(rules.portfolio_vol_scale_min), n_days, None
    sigma = float(returns.std(ddof=1)) * math.sqrt(float(rules.periods_per_year))
    if sigma <= VOL_FLOOR:
        return 1.0, n_days, sigma
    return float(np.clip(target / sigma, rules.portfolio_vol_scale_min, rules.portfolio_vol_scale_max)), n_days, sigma


def map_targets(
    initial: Mapping[int, float], *, rules: TradingRules, day_equity: Sequence[float], stages: dict[int, tuple[bool, bool, bool]] | None = None,
    regime: float | None = None,
) -> tuple[dict[int, float], dict[str, Any]]:
    """阶段十目标权重流水线（规格书 1.5 第 2 ~ 4 步，固定顺序）：净敞口硬约束 → 组合波动缩放 → 总名义杠杆上限。

    ``initial`` 是状态机（经 ``signal_mode`` 与 ``weight_state_mode``）和退池给出的初始目标权重；返回最终目标权重与一行诊断。
    ``stages``（阶段十六只读追踪用，缺省 None = 不输出、逐位不变）给出时逐合约记下 ``(被净敞口上限改写, 被组合波动缩放改写,
    被总杠杆上限改写)``：按每一步前后的权重是否逐位相等判定，未改写的步骤那一位为 False。

    ``regime``（阶段二十三 Track 0，缺省 ``None`` = 关闭 = 原分支、零额外计算）给出决策时点的 Regime 系数 ``m_t`` 时按研发团队裁决
    的 K5 流水线走：``eff_scale = s_vol × m_t`` 乘在组合波动缩放这一步上；``eff_scale > 1.0``（只有 symmetric 模式会放大）时先把
    每个合约截到 ``±max_single_weight``，再把净敞口上限重跑一次；之后的总名义上限、缩放后死区与订单复核都不变。
    """
    weights = dict(initial)
    info: dict[str, Any] = dict(zip(("gross_before", "net_before"), gross_and_net(weights), strict=True))
    weights = cap_net_exposure(weights, rules.net_exposure_cap)
    if stages is not None:
        stages.update((j, (w != initial[j], False, False)) for j, w in weights.items())
    scale, n_days, sigma = vol_scale(day_equity, rules)
    if regime is None:
        after_vol = {j: w * scale for j, w in weights.items()}
    else:
        effective = scale * regime
        after_vol = {j: w * effective for j, w in weights.items()}
        if effective > 1.0:
            after_vol = cap_net_exposure(
                {j: min(max(w, -rules.max_single_weight), rules.max_single_weight) for j, w in after_vol.items()}, rules.net_exposure_cap
            )
        info.update(regime_m=regime)
    final = fit_gross(after_vol, rules.max_gross_leverage)
    if stages is not None:
        stages.update((j, (stages[j][0], after_vol[j] != weights[j], final[j] != after_vol[j])) for j in weights)
    info.update(s_vol=scale, vol_days=n_days, sigma=sigma)
    info.update(zip(("gross_after", "net_after"), gross_and_net(final), strict=True))
    return final, info


# --------------------------------------------------------------------------------------
# 阶段十一资金费过滤（纯函数；规格书 2.3）
# --------------------------------------------------------------------------------------
def funding_burden(
    dense: DensePanel, symbol: int, hour: int, direction: float, *, hours: int = FUNDING_FILTER_HOURS
) -> tuple[float, int]:
    """决策时刻 ``hour``（小时下标）、合约 ``symbol``、方向 ``direction``（+1 做多 / −1 做空）的历史方向资金费负担。

    返回 ``(burden, 缺失的小时槽数)``：``burden = direction × Σ funding_rate(τ)``，τ 只取 ``[hour − hours, hour)``，**严格不含
    ``hour`` 时刻本身**；窗口里 K 线无效的小时槽（资金费率为 NaN）与落在面板起点之前的槽位不参与求和，按个数计入第二项。
    """
    rates = dense.funding_rate[symbol]
    start = max(hour - hours, 0)
    window = rates[start:hour]
    missing = np.isnan(window)
    return direction * float(np.sum(np.where(missing, 0.0, window))), (start - (hour - hours)) + int(missing.sum())


def funding_filter_decisions(
    weights: Mapping[int, float], kinds: Mapping[int, str], burdens: Mapping[int, tuple[float, int]], cap: float | None
) -> dict[int, str]:
    """资金费过滤的裁决：对状态机刚给出 ``open`` / ``reverse`` 的合约，返回需要改写的 ``{合约: 新动作}``。

    按新方向（``weights[j]`` 的符号）算出的 ``burden >= cap`` 时，空仓新开仓改记 ``stay``（拦截，保持空仓），反手改记 ``exit``
    （降级为只平旧仓，不建新反向仓位）。``burdens`` 里带缺失槽位（第二项 > 0）的合约沿用原动作，由调用方计数；平仓、同向调仓、
    退池平仓不经过这里。``cap`` 为 None（开关关闭）时返回空。
    """
    out: dict[int, str] = {}
    if cap is None:
        return out
    for j, kind in kinds.items():
        if kind in (OPEN, REVERSE) and burdens[j][1] == 0 and burdens[j][0] >= cap:
            out[j] = STAY if kind == OPEN else EXIT
    return out


def inside_windows(hour: int, windows: Sequence[tuple[int, int]]) -> bool:
    """时刻 ``hour``（小时下标）是否落在任一 ``[起, 止)`` 小时窗口内（只读诊断 ``flat_windows`` 用）。"""
    return any(start <= hour < stop for start, stop in windows)


def pending_entry_blocks(
    positions: Mapping[int, Any], pending: Mapping[int, Any], kinds: Mapping[int, str], hour: int, dense: DensePanel, cap: float | None,
) -> tuple[dict[int, str], list[tuple], int, int]:
    """缺线顺延至今仍未成交的建腿指令（空仓开仓，或与现持仓方向相反的反手）在每个决策点重新过一遍资金费过滤。

    状态机只在给出 ``open`` / ``reverse`` 时经过过滤；但读目标权重时，顺延未成交的开仓指令在状态机眼里已经是持仓（``w_cur``），
    盯市权重状态下没有新预测的合约也不再进状态机——这两种情况下指令会带着「当初放行」的结论绕过之后的决策点。这里按指令自己的
    方向重算历史负担：达到阈值的，未成交的开仓指令撤销（``stay``），未成交的反手指令降级为只平旧仓（``exit``）；回看窗口里有
    缺失槽位时沿用原指令并计数。``kinds`` 是状态机这一刻给出的动作，已经重新给出 ``open`` / ``reverse`` 的合约走正常流程、不在这里处理。
    返回 ``({合约: 新动作}, 被拦截的逐条事件, 回退次数, 其中按已有费率本会拦截的次数)``；``cap`` 为 None 时各项皆空。
    """
    out: dict[int, str] = {}
    events: list[tuple] = []
    fallback = would = 0
    if cap is None:
        return out, events, fallback, would
    for j, order in pending.items():
        qty = positions[j].qty if j in positions else 0.0
        if order.weight == 0.0 or (qty != 0.0 and qty * order.weight > 0.0) or kinds.get(j) in (OPEN, REVERSE):
            continue  # 不是建腿指令（平仓 / 同向调仓），或状态机这一刻已经重新给出开仓 / 反手
        burden, n_missing = funding_burden(dense, j, hour, 1.0 if order.weight > 0.0 else -1.0)
        if n_missing:
            fallback, would = fallback + 1, would + int(burden >= cap)
        elif burden >= cap:
            degrade = qty != 0.0
            out[j] = EXIT if degrade else STAY
            events.append(
                (hour, dense.symbols[j], DEGRADE_REVERSE if degrade else BLOCK_OPEN, 1 if order.weight > 0.0 else -1, abs(order.weight),
                 abs(order.target_notional), burden)
            )
    return out, events, fallback, would


# --------------------------------------------------------------------------------------
# 阶段十三-A：因果崩盘 / 脱锚接飞刀防线（纯函数；规格书 3 实验 1）
# --------------------------------------------------------------------------------------
def crash_state(dense: DensePanel, aux: AuxPanel | None, symbol: int, hour: int, guard: CrashGuard) -> tuple[np.ndarray, np.ndarray]:
    """决策时刻 ``hour``（小时下标）上合约 ``symbol`` 的三道防线读数。返回 ``(命中与否 [3], 读数 [3])``，读数缺失的那一项为 NaN 且不命中。

    只用已闭合窗口 ``[hour − 72, hour)``（末尾一根 ``hour − 1`` 恰在决策时刻闭合），缺哪一项就跳过哪一项：

    * 24h 收益：``close[hour−1] / close[hour−25] − 1 <= drop_24h``（两端都要是有效 K 线）；
    * 72h 高点回撤：``close[hour−1] / max(high[hour−72 .. hour−1]) − 1 <= drawdown_72h``（末根有效且窗口里至少一根有效 high）；
    * 标记 / 指数脱锚：``|mark_close[hour−1] − index_close[hour−1]| / index_close[hour−1] >= depeg``（两者都要有效、指数价为正；
      ``aux`` 没有指数价即跳过）。
    """
    readings = np.full(3, np.nan)
    if hour >= 25:
        last, before = dense.close[symbol, hour - 1], dense.close[symbol, hour - 25]
        if last > 0.0 and before > 0.0:
            readings[0] = last / before - 1.0
    if hour >= 1:
        last = dense.close[symbol, hour - 1]
        high = dense.high[symbol, max(hour - CRASH_GUARD_HOURS, 0):hour]
        valid = high[np.isfinite(high) & (high > 0.0)]
        if last > 0.0 and valid.size:
            readings[1] = last / float(valid.max()) - 1.0
        if aux is not None:
            mark, index = aux.mark_close[symbol, hour - 1], aux.index_close[symbol, hour - 1]
            if np.isfinite(mark) and np.isfinite(index) and index > 0.0:
                readings[2] = abs(float(mark) - float(index)) / float(index)
    hit = np.array([readings[0] <= guard.drop_24h, readings[1] <= guard.drawdown_72h, readings[2] >= guard.depeg])
    return hit, readings


def crash_guard_decisions(
    weights: Mapping[int, float], kinds: Mapping[int, str], positions: Mapping[int, Any], pending: Mapping[int, Any],
    dense: DensePanel, aux: AuxPanel | None, hour: int, guard: CrashGuard,
) -> tuple[dict[int, str], list[tuple]]:
    """崩盘防线的裁决：对状态机刚给出 ``open`` / ``reverse`` 且**新方向为做多**的合约，返回需要改写的 ``{合约: 新动作}`` 与逐条事件。

    任一道防线触发：空仓新开多仓改记 ``stay``（拦截，保持空仓），反手做多改记 ``exit``（降级为只平旧仓、不建多头）；空头开仓、
    同向调仓、平仓、退池平仓不经过这里。顺延至今仍未成交的**做多建腿指令**（读目标权重的状态下状态机会把它当成持仓、不再给出
    ``open`` / ``reverse``）也重过一遍防线：未成交的开仓指令撤销（事件 ``cancel_pending``），未成交的反手做多指令降级为只平旧仓。
    """
    out: dict[int, str] = {}
    events: list[tuple] = []
    for j, kind in kinds.items():
        if kind not in (OPEN, REVERSE) or weights[j] <= 0.0:
            continue
        hit, readings = crash_state(dense, aux, j, hour, guard)
        if hit.any():
            degrade = kind == REVERSE
            out[j] = EXIT if degrade else STAY
            events.append((dense.time_of(hour), hour, dense.symbols[j], DEGRADE_REVERSE if degrade else BLOCK_OPEN, abs(weights[j]), abs(weights[j]), *readings, *hit))
    for j, order in pending.items():
        qty = positions[j].qty if j in positions else 0.0
        if order.weight <= 0.0 or (qty != 0.0 and qty * order.weight > 0.0) or kinds.get(j) in (OPEN, REVERSE):
            continue  # 不是做多的建腿指令，或状态机这一刻已经重新给出开仓 / 反手
        hit, readings = crash_state(dense, aux, j, hour, guard)
        if hit.any():
            degrade = qty != 0.0
            out[j] = EXIT if degrade else STAY
            events.append(
                (dense.time_of(hour), hour, dense.symbols[j], DEGRADE_REVERSE if degrade else CANCEL_PENDING, abs(order.weight), abs(order.target_notional),
                 *readings, *hit)
            )
    return out, events


# --------------------------------------------------------------------------------------
# 阶段二十：弱信号滤网（纯函数；docs/PHASE20_REGISTER.md 第 2.3 节）
# --------------------------------------------------------------------------------------
def weak_entry_reject(
    candidates: Sequence[tuple[int, str, str, float]], history: Sequence[Sequence[tuple[str, float]]], *, history_days: int, quantile: float,
) -> tuple[int | None, float | None, int]:
    """弱信号滤网的裁决（纯函数）：``candidates`` 是这个决策日的可选新腿候选 ``[(合约下标, 合约名, kind, score), ...]``，``history`` 是过去
    已完成决策日的列表（旧 → 新，每项是该日 ``[(kind, |score|), ...]``，没有候选的日子是空列表）。

    与 Phase 19 P2 纯规则对照 ②（:func:`src.indep_ai.reject_model.rule_should_reject`）逐条一致：没有候选或历史不足 ``history_days`` 日不拒；
    最弱候选 = ``|score|`` 最小（同分按合约名字典序、再按合约下标）；取历史里与它同 ``kind`` 的候选 ``|score|`` 合并样本的 ``quantile`` 分位
    （线性插值）为阈值，最弱候选的 ``|score|`` 不高于阈值即拒绝。返回 ``(被拒合约下标或 None, 阈值或 None, 同类历史候选数)``。"""
    if not candidates or len(history) < history_days:
        return None, None, 0
    j, _, kind, score = min(candidates, key=lambda item: (abs(item[3]), item[1], item[0]))
    pooled = [abs(value) for day in history for (candidate_kind, value) in day if candidate_kind == kind]
    if not pooled:
        return None, None, 0
    threshold = float(np.quantile(np.asarray(pooled, dtype=np.float64), quantile))
    return (j, threshold, len(pooled)) if abs(score) <= threshold else (None, threshold, len(pooled))


class _WeakFilter:
    """弱信号滤网在一条回放里的状态（只在开关开启时构造）：过去若干已完成决策日的候选历史、逐笔事件与计数。历史只属于这一次
    :func:`run_backtest` 调用（分块续跑会重置，所以滤网不配成本感知训练的交易项）；``day`` 暂存当前决策日的候选，决策做完之后才进历史。"""

    __slots__ = ("history", "events", "counts", "day")

    def __init__(self, rules: TradingRules) -> None:
        self.history: deque[list[tuple[str, float]]] = deque(maxlen=rules.weak_entry_filter_lookback_days)
        self.events: list[tuple] = []
        self.day: list[tuple[str, float]] = []
        self.counts: dict[str, int] = {"n_candidate_days": 0, "n_history_short_days": 0, "n_weak_stay": 0, "n_weak_exit": 0}


# --------------------------------------------------------------------------------------
# 阶段三十四 Track 1A：因果可执行预算守卫（纯函数 + 一条回放的状态；docs/PHASE34_REGISTER.md 口径 K34-1）
# --------------------------------------------------------------------------------------
def affordability_floor(min_notional: float, step: float | None, price: float) -> float:
    """合约 ``j`` 在决策时点的最小有效下单名义 ``M_j(i)``（规格书 3.1.1 公式）：有步长且参考价 ``> 0`` 时取「不小于 min_notional 的最小步长整数倍
    名义」与 ``min_notional`` 的较大者——与 :class:`src.indep_ai.execution.DiscreteExecution` 新增风险向零取整后 ``|qty| × 校验价 < min_notional 即拒单``
    的裁决逐笔等价（请求名义 ``>= M`` 恰好可成交、``< M`` 恰好被拒）；无步长或参考价非正时就是 ``min_notional``。纯函数。"""
    if step is None or not (price > 0.0) or not math.isfinite(price):
        return float(min_notional)
    unit = step * price
    steps = math.ceil((float(min_notional) - AFFORD_EPS) / unit)
    return max(float(min_notional), max(steps, 0) * unit)


def last_valid_close_before(dense: DensePanel, symbol: int, hour: int) -> float | None:
    """严格早于 ``hour`` 的最后一根有效 1H 收盘价（决策时点已闭合、已知；**不读 ``open[hour]`` / ``close[hour]``**）；窗口里没有有效 K 线、或那根
    收盘价非有限 / 非正时返回 ``None``（无法判定）。只读 ``≤ hour − 1`` 的 K 线——篡改任何 ``>= hour`` 的未来 K 线，取值 0 比特变化。经
    ``cum_valid`` 二分定位，不逐小时回扫。"""
    if hour <= 0:
        return None
    seen_count = int(dense.cum_valid[symbol, hour - 1])
    if seen_count <= 0:
        return None
    seen = int(np.searchsorted(dense.cum_valid[symbol], seen_count, side="left"))  # 第 seen_count 根有效 K 线的下标（必然 <= hour − 1）
    value = float(dense.close[symbol, seen])
    return value if math.isfinite(value) and value > 0.0 else None


def afford_candidates(kinds: Mapping[int, str], weights: Mapping[int, float], book: Mapping[int, float], rules: TradingRules | None) -> list[int]:
    """守卫要判定最小可执行名义的合约（这一决策点会发风险增加型指令的那些）：状态机动作为 ``open / reverse / resize`` 的合约，加上 ``rules`` 给出时
    ``hold / kept`` 里越过 ``rebalance_deadband``（发单循环会把它改记 ``resize``）的已有持仓；``rules`` 为 None（最小调用口径）时只有前者。"""
    out = []
    for j, kind in kinds.items():
        if kind in (OPEN, REVERSE, RESIZE):
            if kind == RESIZE and rules is not None and rules.deadband_post_scale and j in book and abs(weights[j] - book[j]) <= rules.rebalance_deadband:
                continue  # 缩放后死区抑制的 resize 不发指令：没有可判定的发单
            out.append(j)
        elif rules is not None and kind in (HOLD, KEPT) and j in book and abs(weights[j] - book[j]) > rules.rebalance_deadband:
            out.append(j)
    return out


def affordability_judgement(
    kinds: Mapping[int, str], final_1: Mapping[int, float], book: Mapping[int, float], floors: Mapping[int, float], equity: float,
    *, rules: TradingRules | None = None, selloff_active: bool = False,
) -> dict[int, float]:
    """裁决（纯函数）：返回 ``{合约: 这笔交易**实际发出**的名义}`` 里不可成交（``< floors[j] = M_j(i)``）的那些。

    ``rules`` 给出时按真实发单权重判定（返工 P0-1，与发单循环 :func:`_phase10_decision` 同一个纯函数 :func:`_adjust_order_weight`）：

    - ``open``：``|w_emit| × E_i``，``w_emit = _adjust_order_weight(OPEN, w_final, w_book, selloff_active)``（乘 open_fraction / selloff_open_fraction）；
    - ``reverse``：新腿 ``|w_final| × E_i``（反手不减速）；``resize`` 与 ``hold / kept`` 越过 ``rebalance_deadband`` 触发的同向加仓：实际增量
      ``|w_emit − w_book| × E_i``，``w_emit = _adjust_order_weight(RESIZE, w_final, w_book)``；同向减仓在 ``reduce_exempt``（非 ``min_notional_strict``）下豁免；
    - ``exit / exit_pool / exit_flip / stay`` 与没出死区的 ``hold / kept``、缩放后死区抑制的 ``resize`` 一律不判——任何平仓无条件放行。

    ``rules`` 为 None = 返工前的最小调用口径（不缩放、不看 hold / kept、减仓不豁免），与返工前逐位相同。``floors`` 里没有的合约（无有效历史收盘价、无法判定）不判。"""
    out: dict[int, float] = {}
    for j in afford_candidates(kinds, final_1, book, rules):
        kind = kinds[j]
        held = book.get(j, 0.0)
        if kind == RESIZE or kind in (HOLD, KEPT):
            if rules is None:
                notional = abs(final_1[j] - held) * equity
            else:
                reducing = held != 0.0 and final_1[j] * held > 0.0 and abs(final_1[j]) < abs(held)
                if reducing and not rules.min_notional_strict:
                    continue
                notional = abs(_adjust_order_weight(rules, RESIZE, final_1[j], held) - held) * equity
        elif kind == OPEN:
            notional = abs(_adjust_order_weight(rules, OPEN, final_1[j], held, selloff_active=selloff_active) if rules is not None else final_1[j]) * equity
        else:  # reverse：新腿全部名义都是新增风险，不减速
            notional = abs(final_1[j]) * equity
        floor = floors.get(j)
        if floor is not None and notional < floor:
            out[j] = float(notional)
    return out


def reallocate_budget(
    initial: dict[int, float], kinds: Mapping[int, str], budget_long: float, budget_short: float, max_single_weight: float,
) -> dict[int, float]:
    """``skip_and_reallocate`` 的再分配（纯函数，在 :func:`affordability_judgement` 的改写之后调用）：把被跳过的多头 / 空头**初始**预算按比例等比加给同侧
    仍在活跃集合中的合约（``kinds[j] ∈ (open, reverse, hold, resize)`` 且 ``initial[j]`` 同号非零），逐币硬截顶 ``max_single_weight``——多出部分不溢出到
    对侧、也不再分给同侧其它合约、不突破上限；该侧没有活跃幸存币则不分配。返回 ``{合约: 加上去的权重}``（只含非零）。"""
    added: dict[int, float] = {}
    for sign, budget in ((1.0, budget_long), (-1.0, budget_short)):
        if not budget > 0.0:
            continue
        active = [j for j in sorted(initial) if kinds[j] in (OPEN, REVERSE, HOLD, RESIZE) and initial[j] * sign > 0.0]
        if not active:
            continue
        total = math.fsum(abs(initial[j]) for j in active)
        for j in active:
            share = budget * abs(initial[j]) / total
            room = max(max_single_weight - abs(initial[j]), 0.0)
            give = min(share, room)
            if give > 0.0:
                initial[j] += sign * give
                added[j] = sign * give
    return added


class _AffordGuard:
    """因果可执行预算守卫在一条回放里的状态（只在 ``trading.affordability_mode`` 开启时构造；关闭时 ``_phase10_decision`` 收到 None、这一段不存在）：
    ``(min_notional, qty_step)`` 的查表（逐币档案或全局参数）、逐笔事件与计数。逐币查表与 :class:`src.indep_ai.execution.DiscreteExecution` 的 ``_filter``
    同源：逐币档案命中取它、未列名取档案默认、再没有就取全局 ``min_notional`` / ``qty_step``。"""

    __slots__ = ("mode", "dense", "rules", "_table", "_default", "events", "counts", "skipped_notional", "reallocated_notional", "_budget", "_pass1")

    def __init__(self, rules: TradingRules, dense: DensePanel) -> None:
        if rules.affordability_mode is None:
            raise ValueError("_AffordGuard 只在 trading.affordability_mode 开启时构造")
        self.mode, self.dense, self.rules = rules.affordability_mode, dense, rules
        self._table = exchange_filters(rules.exchange_filter_profile)
        default = exchange_filter_default(rules.exchange_filter_profile)
        self._default = (default[0], default[1]) if default is not None else (float(rules.min_notional), rules.qty_step)
        self.events: list[tuple] = []
        self.counts: dict[str, int] = dict.fromkeys(AFFORD_COUNT_KEYS, 0)
        self.skipped_notional = 0.0
        self.reallocated_notional = 0.0
        self._budget: dict[float, float] = {1.0: 0.0, -1.0: 0.0}
        self._pass1: tuple[int, set[int]] = (-1, set())  # 第一遍在这个决策点已改写过的合约：第二遍只落地、不重复计数

    def _filter(self, symbol: str) -> tuple[float, float | None]:
        """与 :meth:`DiscreteExecution._filter` 同一查表顺序的 ``(min_notional, qty_step)``。"""
        if self._table is not None:
            hit = self._table.get(symbol)
            if hit is not None:
                step = getattr(hit, "qty_step", None)
                return float(hit.min_notional), None if step is None else float(step)
        return self._default

    def floors(self, i: int, equity: float, symbols: Collection[int]) -> dict[int, float]:
        """这一决策点各合约的最小可执行名义 ``M_j(i)``（无法判定的合约不在返回里，计入 ``n_undetermined``）。"""
        out: dict[int, float] = {}
        for j in symbols:
            price = last_valid_close_before(self.dense, j, i)
            if price is None:
                self.counts["n_undetermined"] += 1
                continue
            min_notional, step = self._filter(self.dense.symbols[j])
            out[j] = affordability_floor(min_notional, step, price)
        return out

    def _price(self, j: int, i: int) -> float:
        return float(last_valid_close_before(self.dense, j, i) or math.nan)

    def _rewrite(self, j: int, kind: str, weights: dict[int, float], kinds: dict[int, str], book: Mapping[int, float], late: bool, *, count: bool = True) -> str:
        """一笔不可成交的 ``open / reverse / resize``（含 ``hold / kept`` 越过死区触发的同向加仓）的改写（作用在 ``weights / kinds`` 上）：
        ``open → 0 / stay``、``reverse → 0 / exit``（只平旧仓）、``resize / hold / kept → book / hold``。``count`` 为假时只落地、不计数（第一遍已计过）。"""
        if kind == OPEN:
            weights[j], kinds[j], action = 0.0, STAY, AFFORD_STAY_LATE if late else AFFORD_STAY
            if count:
                self.counts["n_skip_open"] += 1
        elif kind == REVERSE:
            weights[j], kinds[j], action = 0.0, EXIT, AFFORD_EXIT_LATE if late else AFFORD_EXIT
            if count:
                self.counts["n_degrade_reverse"] += 1
        else:
            weights[j], kinds[j], action = book[j], HOLD, AFFORD_HOLD_LATE if late else AFFORD_HOLD
            if count:
                self.counts["n_skip_resize"] += 1
        if late and count:
            self.counts["n_late_suppress"] += 1
        return action

    def judge(
        self, i: int, initial: dict[int, float], kinds: dict[int, str], book: Mapping[int, float], final_1: Mapping[int, float], equity: float,
        filter_action: dict[int, str], *, selloff_active: bool = False,
    ) -> None:
        """第一遍预演之后的裁决（按真实发单权重，:func:`affordability_judgement`）：改写 ``initial / kinds``、记事件与计数，并把被跳过的多头 / 空头初始预算
        留给 ``skip_and_reallocate``。``selloff_active`` 与正式发单取同一个值：暴跌防线乘过比例的开仓权重在这里同样乘。"""
        floors = self.floors(i, equity, afford_candidates(kinds, final_1, book, self.rules))
        unaffordable = affordability_judgement(kinds, final_1, book, floors, equity, rules=self.rules, selloff_active=selloff_active)
        budget = {1.0: 0.0, -1.0: 0.0}
        for j in sorted(unaffordable):
            kind, w_init = kinds[j], initial[j]
            action = self._rewrite(j, kind, initial, kinds, book, late=False)
            filter_action[j] = action
            self.skipped_notional += unaffordable[j]
            if kind in (OPEN, REVERSE) and w_init != 0.0:
                budget[1.0 if w_init > 0.0 else -1.0] += abs(w_init)
            self.events.append((
                i, self.dense.symbols[j], action, kind, 1 if w_init > 0.0 else -1, w_init, final_1[j], unaffordable[j], floors[j], self._price(j, i), equity, 0.0,
            ))
        self._budget = budget
        self._pass1 = (i, set(unaffordable))

    def reallocate(self, i: int, initial: dict[int, float], kinds: dict[int, str], equity: float) -> None:
        """``skip_and_reallocate``：第一遍改写之后、第二遍正式 ``map_targets`` 之前把预算等比再分配给同侧活跃合约。"""
        if self.mode != AFFORD_REALLOC:
            return
        added = reallocate_budget(initial, kinds, self._budget[1.0], self._budget[-1.0], self.rules.max_single_weight)
        for j, give in added.items():
            self.reallocated_notional += abs(give) * equity
            self.events.append((i, self.dense.symbols[j], "afford_reallocate", kinds[j], 1 if give > 0.0 else -1, initial[j] - give, initial[j], abs(give) * equity,
                                math.nan, self._price(j, i), equity, give))

    def settle(
        self, i: int, final: dict[int, float], kinds: dict[int, str], book: Mapping[int, float], equity: float, info: dict[str, Any], filter_action: dict[int, str],
        *, selloff_active: bool = False,
    ) -> None:
        """第二遍正式 ``map_targets`` 之后：经 ``net_cap`` 压缩仍跌破 ``M_j(i)`` 的 ``open / reverse / resize``（按真实发单权重）做一次纯抑制落地（不触发第三遍）。
        第一遍已改写过的合约（改写成账面权重后 ``map_targets`` 的缩放可能让它再次越过死区）在这里只落地、不重复计数。"""
        floors = self.floors(i, equity, afford_candidates(kinds, final, book, self.rules))
        unaffordable = affordability_judgement(kinds, final, book, floors, equity, rules=self.rules, selloff_active=selloff_active)
        seen = self._pass1[1] if self._pass1[0] == i else set()
        for j in sorted(unaffordable):
            kind = kinds[j]
            before = final[j]
            action = self._rewrite(j, kind, final, kinds, book, late=True, count=j not in seen)
            if j not in seen:  # 第一遍已计过并写进追踪的合约：这里只落地，追踪里保留第一遍的动作名
                filter_action[j] = action
                self.events.append((i, self.dense.symbols[j], action, kind, 1 if before > 0.0 else -1, before, before, unaffordable[j], floors[j], self._price(j, i), equity, 0.0))
        if unaffordable:
            info.update(zip(("gross_after", "net_after"), gross_and_net(final), strict=True))

    def settle_reviewed(
        self, i: int, reviewed: Mapping[int, ReviewItem], book: Mapping[int, float], equity: float, filter_action: dict[int, str],
    ) -> dict[int, tuple[str | None, float, str]]:
        """复核后终检（返工 P0-1 ③；订单复核在 ``settle`` 之后，压缩后的指令不再复判）：对 ``reviewed`` 里风险增加型的最终指令——``open`` / ``reverse`` /
        同向加仓 ``resize``（已乘比例的权重 ``item.weight`` 就是发单循环要发的权重）——复核压缩后的实际发单名义 ``< M_j(i)`` 时单次抑制：
        ``open → 不发单 / 0``、``reverse → 只平旧仓 exit``、同向加仓 ``resize → 不发单 / 账面权重``。只抑制风险增加，严格保持复核可行性，不重跑
        :func:`review_orders`；顺延的旧单、被撤销、必要减仓、平旧仓与同向减仓一律不动，不改 ``reviewed`` 本身。返回 ``{合约: (最终动作, 目标权重, 事件动作)}``。"""
        floors = self.floors(i, equity, [j for j, item in reviewed.items() if self._risk_increasing(item, book.get(j, 0.0))])
        out: dict[int, tuple[str | None, float, str]] = {}
        for j in sorted(floors):
            item = reviewed[j]
            held = book.get(j, 0.0)
            notional = abs(item.weight - held) * equity if item.label == RESIZE else abs(item.weight) * equity
            if not notional < floors[j]:
                continue
            if item.label == OPEN:
                label, weight, action = None, 0.0, AFFORD_STAY_REVIEW
            elif item.label == REVERSE:
                label, weight, action = EXIT, 0.0, AFFORD_EXIT_REVIEW
            else:
                label, weight, action = None, held, AFFORD_HOLD_REVIEW
            out[j] = (label, weight, action)
            filter_action[j] = action
            self.counts["n_post_review_suppress"] += 1
            self.events.append((
                i, self.dense.symbols[j], action, str(item.label), 1 if item.weight > held else -1, item.weight, item.weight, notional, floors[j], self._price(j, i), equity, 0.0,
            ))
        return out

    @staticmethod
    def _risk_increasing(item: ReviewItem, held: float) -> bool:
        """复核结论是不是风险增加型指令：空仓新开、反手的新腿、或同向加仓（目标比账面重）；顺延的旧单与被撤销的不算。"""
        if item.carried or item.cancel or item.label not in (OPEN, REVERSE, RESIZE):
            return False
        return item.label != RESIZE or (held != 0.0 and item.weight * held > 0.0 and abs(item.weight) > abs(held))

    def summary(self) -> dict[str, Any]:
        """账本级汇总（``BacktestResult.affordability``；逐笔事件表另存，不进 evaluate 的汇总）：按币拆解 ``BTC / ETH / other`` 的跳过 / 降级 / 抑制笔数与名义。"""
        by_symbol: dict[str, dict[str, float]] = {"BTC": {}, "ETH": {}, "other": {}}
        for row in self.events:
            if row[2] == "afford_reallocate":
                continue
            name = row[1].split("/")[0]
            key = name if name in ("BTC", "ETH") else "other"
            part = by_symbol[key]
            part[row[2]] = part.get(row[2], 0) + 1
            part["skipped_notional"] = part.get("skipped_notional", 0.0) + row[7]
        return {
            "mode": self.mode, "rule": AFFORDABILITY_RULE, "counts": {key: int(value) for key, value in self.counts.items()},
            "skipped_notional": float(self.skipped_notional), "reallocated_notional": float(self.reallocated_notional),
            "by_symbol": {key: {name: (int(value) if name != "skipped_notional" else float(value)) for name, value in part.items()} for key, part in by_symbol.items()},
        }


@dataclass(frozen=True)
class Predictions:
    """一份样本外预测表：``(hour_idx, symbol_idx) -> (y_hat, sigma_day)``。"""

    hour_idx: np.ndarray
    symbol_idx: np.ndarray
    y_hat: np.ndarray
    sigma_day: np.ndarray

    def lookup(self) -> dict[tuple[int, int], tuple[float, float]]:
        finite = np.isfinite(self.y_hat) & np.isfinite(self.sigma_day)
        return {
            (int(h), int(j)): (float(p), float(s))
            for h, j, p, s, ok in zip(self.hour_idx, self.symbol_idx, self.y_hat, self.sigma_day, finite, strict=True)
            if ok
        }

# --------------------------------------------------------------------------------------
# 逐小时净仓位账本
# --------------------------------------------------------------------------------------
LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("ms", "UTC"),
    "equity": pl.Float64,  # 该小时收盘后的权益（初始净值单位）
    "cash": pl.Float64,  # E0 + 已实现价格损益 + 资金费收支 − 费用
    "unrealized": pl.Float64,  # 持仓浮动盈亏（按最后有效 close）
    "gross_notional": pl.Float64,  # Σ |qty| × 最后有效 close
    "n_long": pl.UInt32,
    "n_short": pl.UInt32,
    # 以下四列是该小时内的流量（不是累计值）
    "price_pnl": pl.Float64,  # 成交了结的已实现价格损益
    "funding_pnl": pl.Float64,  # 资金费收支（+ 为收入）
    "fees": pl.Float64,  # 成交费用
    "traded": pl.Float64,  # 成交的订单名义（单边）
}
FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": pl.Datetime("ms", "UTC"),
    "symbol": pl.String,
    "kind": pl.String,  # 决策动作 open / reverse / exit / exit_pool / resize，或 stale_close（缺线强平）
    "price": pl.Float64,
    "qty_delta": pl.Float64,  # 成交数量（带符号；永续合约的张数）
    "notional": pl.Float64,  # 订单名义 = 数量变动 × 撮合价（即 目标名义 − 成交前按撮合价计的持仓名义）
    "fee_rate": pl.Float64,
    "fee": pl.Float64,
    "weight": pl.Float64,  # 该指令的目标权重（缺线强平为 0）
    "priced_by": pl.String,  # open / last_close
}
SYMBOL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "price_pnl": pl.Float64, "funding_pnl": pl.Float64, "fees": pl.Float64,
    "unrealized_end": pl.Float64, "net_pnl": pl.Float64,
}
TRACE_SCHEMA: dict[str, pl.DataType] = {  # 阶段十映射开启时每个决策点一行（BacktestResult.trace）
    "hour_idx": pl.Int64,
    "s_vol": pl.Float64,  # 组合波动缩放系数（不足天数或未开启时为 1）
    "vol_days": pl.Int32,  # 参与计算 s_vol 的已闭合日收益个数
    "sigma": pl.Float64,  # 年化已实现波动率（未计算时为 null）
    "gross_before": pl.Float64,  # 流水线之前的 Σ|初始目标权重|
    "gross_after": pl.Float64,  # 流水线之后的 Σ|最终目标权重|（即决策时点的目标杠杆）
    "net_before": pl.Float64,  # 流水线之前的净敞口 Σw
    "net_after": pl.Float64,  # 流水线之后的净敞口 Σw
    "n_orders": pl.UInt32,  # 本决策点发出的指令数
}
FILTER_SCHEMA: dict[str, pl.DataType] = {  # 阶段十一资金费过滤开启时，每一条被拦截的开仓 / 反手一行
    "hour_idx": pl.Int64,  # 决策时点（小时下标）
    "symbol": pl.String,
    "action": pl.String,  # block_open（空仓新开被拦截）/ degrade_reverse（反手降级为只平旧仓）
    "direction": pl.Int8,  # 被拦截的新方向：+1 做多 / −1 做空
    "weight": pl.Float64,  # 状态机给出的目标权重绝对值（账户级约束之前）
    "notional": pl.Float64,  # 受影响名义 = |目标权重| × 决策时点权益（初始净值单位）
    "burden": pl.Float64,  # 决策时点的历史 24h 方向资金费负担
}
FILTER_COUNT_KEYS: tuple[str, ...] = (
    "n_blocked_open", "n_degraded_reverse", "n_missing_fallback", "n_missing_would_block", "affected_notional"
)
CRASH_SCHEMA: dict[str, pl.DataType] = {  # 阶段十三-A 崩盘防线开启时，每一条被拦截的开仓 / 反手 / 撤销的未成交做多建腿指令一行
    "timestamp": pl.Datetime("ms", "UTC"),  # 决策时点（横向对比的崩盘切片按它取事件）
    "hour": pl.Int64, "symbol": pl.String, "action": pl.String, "weight": pl.Float64, "notional": pl.Float64,
    "drop_24h": pl.Float64, "drawdown_72h": pl.Float64, "depeg": pl.Float64,  # 三道防线的读数（该项缺失即跳过时为 null）
    "hit_drop": pl.Boolean, "hit_drawdown": pl.Boolean, "hit_depeg": pl.Boolean,
}
CRASH_COUNT_KEYS: tuple[str, ...] = (
    "n_block_open", "n_degrade_reverse", "n_cancel_pending", "n_hit_drop", "n_hit_drawdown", "n_hit_depeg", "affected_notional"
)
WEAK_FILTER_SCHEMA: dict[str, pl.DataType] = {  # 阶段二十弱信号滤网开启时，每一条被拒绝的可选新腿一行
    "hour_idx": pl.Int64,  # 决策时点（小时下标）
    "symbol": pl.String,
    "action": pl.String,  # weak_stay（空仓新开被拒绝，保持空仓）/ weak_exit（反手降级为只平旧仓）
    "kind": pl.String,  # 被拒候选的 kind：open / reverse
    "direction": pl.Int8,  # 被拒绝的新方向：+1 做多 / −1 做空
    "weight": pl.Float64,  # 状态机给出的目标权重绝对值（账户级约束之前）
    "notional": pl.Float64,  # 受影响名义 = |目标权重| × 决策时点权益（初始净值单位）
    "score": pl.Float64,  # 被拒候选送入状态机的分数（带符号）
    "threshold": pl.Float64,  # 过去若干已完成决策日里同 kind 候选 |score| 的分位阈值
    "n_pooled": pl.UInt32,  # 同类历史候选数
    "n_history_days": pl.UInt32,  # 判断时已有的已完成决策日数
}
MACRO_GATE_SCHEMA: dict[str, pl.DataType] = {  # 阶段二十八 Track 1 大周期方向门控开启时，每一条被拦截的新腿一行
    "hour_idx": pl.Int64,  # 决策时点（小时下标）
    "symbol": pl.String,
    "action": pl.String,  # macro_stay（空仓新开被拦截，保持空仓）/ macro_exit（反手降级为只平旧仓）
    "kind": pl.String,  # 被拦候选的 kind：open / reverse
    "direction": pl.Int8,  # 被拦截的新方向：+1 做多 / −1 做空
    "weight": pl.Float64,  # 状态机给出的目标权重绝对值（账户级约束之前）
    "notional": pl.Float64,  # 受影响名义 = |目标权重| × 决策时点权益（初始净值单位）
    "score": pl.Float64,  # 送入状态机的 24H 截面去均值分数（带符号）
    "z_slow": pl.Float64,  # 慢源在同一决策时点的截面 Z-score
}
DECISION_TRACE_SCHEMA: dict[str, pl.DataType] = {  # 阶段十六只读决策追踪：每个决策点、每个进入最终目标的合约一行（run_backtest(decision_trace=...) 给出时才记录）
    "hour_idx": pl.Int64,  # 决策时点（小时下标）
    "symbol": pl.String,
    "in_pool": pl.Boolean,  # 在当月币池里
    "has_score": pl.Boolean,  # 这一刻有有效预测、进了状态机
    "score": pl.Float64,  # 送入状态机的分数（cs_demean：去均值后的预测）；没有预测为 null
    "sigma_day": pl.Float64,
    "w_base": pl.Float64,  # 波动率定仓的基础目标权重
    "state_weight": pl.Float64,  # 送入状态机的当前权重（mtm：调仓前的盯市权重）
    "book_weight": pl.Float64,  # 账面权重（含未成交指令的目标权重）
    "prev_target": pl.Float64,  # 上一次决策留下的目标权重
    "raw_kind": pl.String,  # 状态机的原始动作 open / reverse / exit / exit_flip / resize / hold / stay；没有预测为 null
    "raw_weight": pl.Float64,  # 状态机的目标权重（过滤与账户级约束之前）
    "filter_action": pl.String,  # 之后的改写：block_open / degrade_reverse / pending_exit / pending_stay / crash_exit / crash_stay / weak_stay / weak_exit；没有为 null
    "final_kind": pl.String,  # 过滤后的动作（kept = 本期没有预测的持仓；exit_pool = 退池）
    "final_weight": pl.Float64,  # 账户级约束之后的目标权重
    "order": pl.String,  # 最终发出的指令 open / reverse / exit / exit_pool / exit_flip / resize；没有指令为 null
    "s_vol": pl.Float64,  # 组合波动缩放系数
    "equity_dec": pl.Float64,  # 决策时点权益
    "acct_net": pl.Boolean,  # 这个合约的目标权重被净敞口上限改写（流水线前后逐位比较）
    "acct_vol": pl.Boolean,  # 被组合波动缩放改写
    "acct_gross": pl.Boolean,  # 被总杠杆上限改写
}
EPISODE_SCHEMA: dict[str, pl.DataType] = {  # position_episodes：一次开仓 / 反手新腿，到该合约回到空仓或再次反手为止
    "symbol": pl.String,
    "direction": pl.Int8,  # +1 多头段 / −1 空头段
    "entry_time": pl.Datetime("ms", "UTC"),  # 新腿成交时刻
    "exit_time": pl.Datetime("ms", "UTC"),  # 回到空仓或反手的成交时刻；期末仍持仓为 null
    "entry_hour": pl.Int64,
    "exit_hour": pl.Int64,  # 期末仍持仓：窗口最后一小时的下标
    "holding_hours": pl.Float64,
    "entry_price": pl.Float64,
    "exit_price": pl.Float64,  # 期末仍持仓的段：最后有效收盘价
    "entry_notional": pl.Float64,  # 新腿建仓名义（初始净值单位）
    "traded_notional": pl.Float64,  # 段内全部成交的单边名义之和（建仓、调仓、平仓）
    "n_resizes": pl.UInt32,
    "price_pnl": pl.Float64,  # 段内了结的价格损益
    "funding_pnl": pl.Float64,  # 段内的资金费收支（+ 为收入）
    "fees": pl.Float64,  # 段内的手续费（反手那一笔成交的费用按平旧 / 建新名义分摊）
    "unrealized_end": pl.Float64,  # 期末浮动盈亏（已了结的段为 0）
    "net_pnl": pl.Float64,  # price_pnl + funding_pnl − fees + unrealized_end
    "is_open": pl.Boolean,
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions", "n_orders", "n_fills", "n_deferred", "n_stale_closes", "n_exit_pool", "n_open_end",
)


@dataclass
class _Pos:
    """一个合约的净持仓（数量带符号：多头为正）与逐币种损益归因。"""

    qty: float = 0.0
    avg_cost: float = 0.0
    last_price: float = float("nan")
    stale: int = 0  # 连续缺线小时数
    w_cur: float = 0.0  # 上一次决策留下的目标权重（状态机口径）
    realized: float = 0.0
    funding: float = 0.0
    fees: float = 0.0


@dataclass(frozen=True)
class _Order:
    target_notional: float  # 目标权重 × 决策时点权益
    decision_time: datetime
    weight: float
    kind: str


@dataclass(frozen=True)
class BacktestResult:
    start: datetime
    end: datetime
    cost: CostSpec
    rules: TradingRules
    ledger: pl.DataFrame
    fills: pl.DataFrame
    symbols: pl.DataFrame
    equity: np.ndarray
    timestamps: pl.Series
    counts: dict[str, int]
    pnl: dict[str, float]  # sum_price_pnl / sum_funding / sum_fees / unrealized_end / net
    identity_error: float
    max_target_leverage: float  # 决策时点 Σ|w_target| 的最大值
    max_mtm_leverage: float  # 盯市 Σ|qty × close| / 权益 的最大值
    trace: pl.DataFrame | None = None  # 阶段十映射开启时每个决策点一行（TRACE_SCHEMA），否则 None
    funding_filter: dict[str, Any] | None = None  # 阶段十一资金费过滤开启时 {cap, window_hours, events, counts}，否则 None
    crash_guard: dict[str, Any] | None = None  # 阶段十三-A 崩盘防线开启时 {thresholds, window_hours, events, counts}，否则 None
    decision_trace: pl.DataFrame | None = None  # 阶段十六只读追踪（调用方给出 decision_trace 列表时才有），否则 None
    no_reversal: dict[str, Any] | None = None  # 阶段十六不反手对照开启时 {n_exit_flip, rule}，否则 None
    state: BacktestState | None = None  # 阶段十六：return_state 为真时是窗口末的账户状态（分块续跑用），否则 None
    exposure: ExposureTrace | None = None  # 阶段十八 P0：调用方给出 exposure_trace 时才有，否则 None
    review: dict[str, Any] | None = None  # 阶段十八 P0：订单复核打开时的账本级汇总（有效订单组合的超限次数 / 最大值、复核计数、必要减仓的费用），否则 None
    calendar: dict[str, Any] | None = None  # 阶段十八：主动调仓日历（decision_stride_days > 1）的登记，否则 None
    weak_filter: dict[str, Any] | None = None  # 阶段二十：弱信号滤网开启时 {quantile, lookback_days, rule, events, counts}，否则 None
    macro_gate: dict[str, Any] | None = None  # 阶段二十八 Track 1：大周期方向门控开启时 {min_z, rule, events, counts}，否则 None
    execution: dict[str, Any] | None = None  # 阶段二十二 P0-B：离散数量成交开启时 {min_notional, qty_step, margin_rate, reduce_exempt, min_notional_strict, events, counts}，否则 None
    budget: dict[str, Any] | None = None  # 阶段二十二 P0-C 的 B：六时点组合账户的分子策略统计（逐子策略成交 / 持仓归因、净额与内部抵消、数量守恒误差），否则 None
    watch_rows: list[dict[str, Any]] | None = None  # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测行（trading.execution_watch 打开时才有；离散路径的行在 execution["watch"]）
    watch_coverage: dict[str, int] | None = None  # 观测覆盖：窗口内小时数 / 实际量过的小时数 / 因权益不为正没量的小时数（开关打开时才有）
    selloff: dict[str, Any] | None = None  # 阶段三十二 Track 1B：因果暴跌防线开启时 {fraction, thresh, window_hours, rule, n_active_hours, events, counts}，否则 None
    affordability: dict[str, Any] | None = None  # 阶段三十四 Track 1A：因果可执行预算守卫开启时 {mode, rule, counts, skipped_notional, reallocated_notional, by_symbol, events}，否则 None


@dataclass(frozen=True)
class BacktestState:
    """阶段十六：逐小时回放的账户状态——各合约的持仓（含平均成本 / 最后有效价 / 缺线计数 / 目标权重）、未成交指令、现金与各 UTC 自然日
    23:00 的权益（组合级缩放只读它）。分块续跑时把上一块末的状态原样交给下一次 :func:`run_backtest`（``init_state``），
    账本、成交与一条连续回放逐位相同（缺省不导出、不续跑，逐位不变）。"""

    positions: dict[int, _Pos]
    pending: dict[int, _Order]
    cash: float
    day_equity: tuple[float, ...]
    pred_ema: dict[int, tuple[float, int]] | None = None  # 阶段二十七 Track 1：预测平滑的状态 {合约: (平滑值, 上次有效决策点的小时下标)}；开关关闭时为 None

    def copy(self) -> BacktestState:
        return BacktestState(
            {j: dataclasses.replace(pos) for j, pos in self.positions.items()}, dict(self.pending), self.cash, tuple(self.day_equity),
            None if self.pred_ema is None else dict(self.pred_ema),
        )


def _apply_fill(pos: _Pos, price: float, target: float) -> float:
    """按成交价 ``price`` 把净持仓调到成交后的目标数量 ``target``（= 目标名义 / 成交价）：更新数量与平均成本，
    返回这笔成交了结的已实现价格损益。数量直接赋成 ``target`` 而不是累加增量：全平的目标名义为 0，数量精确归零，
    不会留下浮点残渣把已平仓的合约继续记成持仓。"""
    old, new = pos.qty, target
    realized = 0.0
    if old == 0.0 or old * new > 0.0 and abs(new) >= abs(old):  # 建仓或加仓：平均成本按数量加权，不了结任何仓位
        pos.avg_cost = price if old == 0.0 else (pos.avg_cost * old + price * (new - old)) / new
    elif old * new > 0.0:  # 减仓：只了结减掉的那一部分
        realized = (price - pos.avg_cost) * (old - new)
    else:  # 平仓或反手：旧仓位全部了结，反手的剩余部分以成交价重新建仓
        realized = (price - pos.avg_cost) * old
        pos.avg_cost = price
    pos.qty = new
    if pos.qty == 0.0:
        pos.avg_cost = 0.0
    return realized


def _unrealized(positions: dict[int, _Pos]) -> float:
    return math.fsum(pos.qty * (pos.last_price - pos.avg_cost) for pos in positions.values() if pos.qty != 0.0)


def _book_weights(
    positions: dict[int, _Pos], pending: dict[int, _Order], equity_dec: float, rules: TradingRules
) -> tuple[dict[int, float], dict[int, float]]:
    """``(账面当前权重, 送入状态机的 w_cur)``。

    ``target``：两者都是上一次决策留下的目标权重 ``w_cur``（阶段九口径）；``mtm``：状态机读真实盯市权重
    ``qty × last_price / E_dec``，指令尚未成交（数量为 0）的合约状态机读到 0，但账面按指令的目标权重计入敞口。
    """
    mtm = rules.weight_state_mode == MTM
    book: dict[int, float] = {}
    state: dict[int, float] = {}
    for j, pos in positions.items():
        if mtm:
            held = pos.qty != 0.0 and equity_dec > 0.0
            weight = pos.qty * pos.last_price / equity_dec if held else 0.0
        else:
            held = pos.w_cur != 0.0
            weight = pos.w_cur
        if held:
            book[j] = weight
        if weight != 0.0:
            state[j] = weight
    if mtm:
        for j, order in pending.items():
            if positions[j].qty == 0.0 and order.weight != 0.0:
                book.setdefault(j, order.weight)
    return book, state


class _PredEMA:
    """阶段二十七 Track 1 的因果预测平滑状态（只在 ``trading.pred_ema_halflife_days`` 开启时构造；docs/PHASE27_REGISTER.md 口径 K27-2）。

    每个合约记 ``(平滑值, 上一次有效决策点的小时下标)``。:meth:`smooth` 在一个决策点上对全部有效预测更新状态并返回平滑后的
    ``(预测, sigma_day)``：首期取原始预测；距上一次有效决策点超过 :data:`PRED_EMA_RESET_GAP_DAYS` 天的合约以当期原始预测重新初始化
    （``n_resets`` 计数）；否则 ``α = 1 − 2^(−Δd / H)``、``ỹ = (1 − α) · ỹ_prev + α · ŷ``。:meth:`retire` 在月初币池刷新时删掉不在新池里的
    合约。只读当前与过去的决策点，不读任何未来值。
    """

    __slots__ = ("halflife_days", "state", "n_resets")

    def __init__(self, rules: TradingRules) -> None:
        assert rules.pred_ema_halflife_days is not None
        self.halflife_days = float(rules.pred_ema_halflife_days)
        self.state: dict[int, tuple[float, int]] = {}
        self.n_resets = 0

    def retire(self, members: Collection[int]) -> None:
        """月初币池刷新之后调用：不在当月币池里的合约状态删除（退池不跨月沿用）。"""
        for j in [j for j in self.state if j not in members]:
            del self.state[j]

    def smooth(self, valid: Mapping[int, tuple[float, float]], i: int) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        for j, (raw, sigma) in valid.items():
            prev = self.state.get(j)
            if prev is None:
                value = raw
            else:
                gap_days = (i - prev[1]) / 24.0
                if gap_days > PRED_EMA_RESET_GAP_DAYS:
                    value, self.n_resets = raw, self.n_resets + 1
                elif i == prev[1]:
                    value = prev[0]  # 同一决策点上的第二次调用（只读诊断）：状态不动
                else:
                    alpha = 1.0 - 2.0 ** (-gap_days / self.halflife_days)
                    value = (1.0 - alpha) * prev[0] + alpha * raw
            self.state[j] = (value, i)
            out[j] = (value, sigma)
        return out

    def snapshot(self) -> dict[int, tuple[float, int]]:
        return dict(self.state)


def _decision_scores(
    lookup: dict, current: Sequence[int], i: int, rules: TradingRules, *, beta: float = 1.0, ema: _PredEMA | None = None,
) -> dict[int, tuple[float, float]] | None:
    """进入状态机的 ``(去均值 / 标准化) 预测, sigma_day)``；``cs_demean`` 下有效预测不足 2 个、``cs_zscore`` 下不足 4 个或截面退化的
    时候返回 None（当期不进入状态机）。

    阶段十四-G2 的 D1（``rules.calibration`` 开启时）：截面去均值后的分数再乘上该折固定的校准斜率 ``beta``（``tilde_s = beta * s_i``，
    规格书 3.2）；``beta = 1.0`` 时与 D0 逐位相同。
    阶段二十七 Track 1（``ema`` 给出时，即 ``rules.pred_ema_halflife_days`` 开启；缺省 None = 这一段不存在）：有效预测先过因果 EMA
    （:class:`_PredEMA`），再去均值 / 标准化。
    """
    valid = {j: lookup[(i, j)] for j in current if (i, j) in lookup}
    if ema is not None:
        valid = ema.smooth(valid, i)
    if rules.signal_mode == RAW:
        return valid
    if rules.signal_mode == CS_ZSCORE:  # 阶段十二-A：横截面 Z-score（开关关闭时走不到这里，cs_demean 的算式不变）
        scores = zscore_scores({j: hit[0] for j, hit in valid.items()})
    else:
        scores = demean_scores({j: hit[0] for j, hit in valid.items()})
    if scores is None:
        return None
    if rules.calibration is not None and beta != 1.0:
        scores = {j: value * beta for j, value in scores.items()}
    return {j: (scores[j], hit[1]) for j, hit in valid.items()}


@dataclass(frozen=True)
class _DecisionPlan:
    """一个决策点在复核之前的「最后一版订单」（阶段十八 P0；只在订单复核或敞口追踪打开时计算，纯读取、不改任何状态）：
    ``orders`` 是状态机与账户级约束之后这次要发的指令 ``{合约: (动作, 目标权重)}``；``carry`` 是这次没有新指令、仍然有效的顺延旧单
    ``{合约: (动作, 此刻的有效权重)}``；``retained`` 是全部有关合约的真实保留权重；``frozen`` 是这一小时成交不了的合约。"""

    orders: dict[int, tuple[str, float]]
    carry: dict[int, tuple[str, float]]
    retained: dict[int, float]
    frozen: set[int]


def _partial_resize(rules: TradingRules, weight: float, held: float) -> float:
    """阶段二十二 P0-C 的 D（``trading.resize_fraction``）：可选的同向调整目标 = 当前权重 + 比例 × (目标 − 当前权重)。开关关闭时原样返回。"""
    return weight if rules.resize_fraction is None else held + rules.resize_fraction * (weight - held)


def _adjust_order_weight(
    rules: TradingRules, label: str, weight: float, held: float, *, selloff_active: bool = False,
) -> float:
    """阶段三十 Track 1 的慢入快出（``trading.open_fraction`` / ``trading.resize_reduce_fraction``，docs/PHASE30_REGISTER.md 第 3.4 节 / 口径 K30-4）：

    - ``open``：只在 ``held == 0.0``（账面权重恰为 0 的空仓新开）且 ``weight != 0.0`` 时目标乘 ``open_fraction``；
    - ``resize``：``resize_fraction`` 给出时目标 = ``held + 比例 × (weight − held)``，其中减仓一侧（``held != 0``、同号且 ``|weight| < |held|``）
      在 ``resize_reduce_fraction`` 给出时用它的比例（比例为 1.0 时直接取目标权重，不做 ``held + 1 × (weight − held)`` 的舍入），加仓一侧沿用 ``resize_fraction``；
    - 其余动作（``exit`` / ``exit_flip`` / ``reverse`` / ``exit_pool`` / ``risk_reduce`` …）原样返回——平仓与反手绝不减速。

    阶段三十二 Track 1B（``selloff_active`` 给出，即 ``rules.selloff_open_fraction`` 打开且这个决策时点触发；docs/PHASE32_REGISTER.md 口径 K32-3）：
    ``open`` 且 ``held == 0.0`` 且 ``weight != 0.0`` 时目标再乘 ``selloff_open_fraction``（与 ``open_fraction`` 互斥；比例 0.0 的拦截在状态机之后改记 ``stay``，
    不经这里）。``_decision_plan``（订单复核的核算）与 :func:`_phase10_decision`（正式发单）共用这一个纯函数，两处对同一笔指令给出同一个权重。
    全部开关都关闭时逐位等于 :func:`_partial_resize` 的原行为（D 自己的算式不变）。"""
    if label == OPEN and rules.open_fraction is not None and held == 0.0 and weight != 0.0:
        return rules.open_fraction * weight
    if label == OPEN and selloff_active and rules.selloff_open_fraction is not None and held == 0.0 and weight != 0.0:
        return rules.selloff_open_fraction * weight
    if label == RESIZE and rules.resize_fraction is not None:
        if rules.resize_reduce_fraction is not None and held != 0.0 and weight * held > 0.0 and abs(weight) < abs(held):
            return weight if rules.resize_reduce_fraction == 1.0 else held + rules.resize_reduce_fraction * (weight - held)
        return held + rules.resize_fraction * (weight - held)
    return weight


def _decision_plan(
    final: Mapping[int, float], kinds: Mapping[int, str], book: Mapping[int, float], positions: Mapping[int, _Pos], pending: Mapping[int, _Order],
    equity_dec: float, rules: TradingRules, tradable: Callable[[int], bool], *, selloff_active: bool = False,
) -> _DecisionPlan:
    """把 :func:`_phase10_decision` 的发单规则在一个决策点上原样推演一遍（不发指令、不改状态）。与下面的正式发单逐步同一套判断：
    ``stay`` 撤销未成交的开仓指令；缩放后死区抑制的 ``resize`` 不发、顺延的旧调仓指令一并撤销；其余按动作必发，``hold`` / ``kept``
    只在出了防抖死区时发 ``resize``。``selloff_active``（阶段三十二 Track 1B）与正式发单取同一个值：暴跌防线乘过比例的开仓权重在这里同样乘。"""
    orders: dict[int, tuple[str, float]] = {}
    carry: dict[int, tuple[str, float]] = {}
    for j in sorted(final):
        weight, kind = final[j], kinds[j]
        held = book.get(j, 0.0)
        resize = kind in (HOLD, KEPT) and j in book and abs(weight - held) > rules.rebalance_deadband
        suppressed = rules.deadband_post_scale and kind == RESIZE and j in book and abs(weight - held) <= rules.rebalance_deadband
        if kind not in (HOLD, STAY, KEPT) or resize:
            if not suppressed:
                label_ = RESIZE if resize and kind != RESIZE else kind
                orders[j] = (label_, _adjust_order_weight(rules, label_, weight, held, selloff_active=selloff_active))  # 阶段二十二 P0-C 的 D、阶段三十 Track 1 的慢入快出与阶段三十二 Track 1B 的暴跌防线：与正式发单同一个纯函数
            elif j in pending and pending[j].kind == RESIZE:
                continue  # 顺延未成交的旧调仓指令一并撤销
        stale = pending.get(j)
        if stale is not None and kind != STAY and j not in orders:
            carry[j] = (stale.kind, stale.target_notional / equity_dec)
    retained = {
        j: (pos.qty * pos.last_price / equity_dec if pos is not None and pos.qty != 0.0 and equity_dec > 0.0 else 0.0)
        for j, pos in ((j, positions.get(j)) for j in final)
    }
    # 阶段十九 P0（order_review_conservative）：冻结判定不再读当小时 dense.valid（整根 K 线未闭合的收盘信息不得用于开盘委托）；
    # 保守复核本身以「未确认订单不释放额度」的最坏上下侧核算覆盖缺线情形（不依赖这个小时能不能成交）。
    frozen = set() if rules.order_review_conservative else {j for j in final if not tradable(j)}
    return _DecisionPlan(orders, carry, retained, frozen)


def _phase10_decision(
    positions: dict[int, _Pos], pending: dict[int, _Order], current: Sequence[int], lookup: dict, i: int, now: datetime,
    equity_dec: float, rules: TradingRules, day_equity: list[float], exits: dict[int, tuple[float, str]], counts: dict[str, int],
    dense: DensePanel, filter_rows: list[tuple], filter_fallback: list[int], flat: bool = False, *, aux: AuxPanel | None = None,
    crash_rows: list[tuple] | None = None, beta: float = 1.0, decision_trace: list[tuple] | None = None, signal: bool = True,
    exposure: ExposureTrace | None = None, review_scenarios: dict[str, Any] | None = None,
    reward_probe: list[dict[str, Any]] | None = None, reward_reject: Collection[int] = (), weak: _WeakFilter | None = None,
    regime: float | None = None, adv_cap: Mapping[int, float] | None = None, ema: _PredEMA | None = None,
    entry_gate: Mapping[int, float] | None = None, macro_events: list[tuple] | None = None,
    fit_bases: dict[float, float] | None = None, selloff_active: bool = False, selloff_rows: list[tuple] | None = None,
    selloff_ret: float = math.nan, short_gate: Mapping[int, float] | None = None, afford: _AffordGuard | None = None,
) -> tuple[float, tuple]:
    """阶段十映射下一个决策点的全部动作：算出最终目标权重并按「动作必发指令、其余持仓越出防抖死区才调仓」发指令。

    ``exits`` 是退池合约的 ``(0, exit_pool)`` 目标。返回 ``(决策时点 Σ|w_target|, 一行诊断)``。阶段十一的资金费过滤（开启时）
    插在状态机之后、账户级约束之前：``filter_rows`` 记下被拦截的开仓 / 反手，``filter_fallback`` 是 ``[回退次数, 其中本会被拦截的次数]``。
    阶段十三-A 的崩盘防线（``rules.crash_guard`` 开启时）插在资金费过滤之后、账户级约束之前：只拦截新方向为做多的开仓 / 反手，
    ``crash_rows`` 记下每一条事件。``flat`` 为真（只读诊断的强制空仓窗口）时这一刻不读任何预测：``exits`` 里已是全部持仓的平仓目标，
    于是只平不开。

    阶段十六的只读决策追踪（``decision_trace`` 给出时每个决策点、每个进入 ``final`` 的合约追加一行 :data:`DECISION_TRACE_SCHEMA`：
    调仓前的盯市权重、送入状态机的分数、状态机的原始动作与目标、资金费过滤的裁决、约束后的目标、最终发出的指令）：只读、不改任何数值。

    阶段十七-ENG 的缩放后死区（``rules.deadband_post_scale``，默认关闭）：状态机给出的 ``resize`` 统一在 :func:`map_targets` 输出 ``final``
    之后按 ``|最终目标权重 − 当前权重| > rebalance_deadband`` 决定发不发指令，没出死区的不发（追踪里 ``final_kind`` 仍是 ``resize``、
    ``order`` 为空）；``open`` / ``reverse`` / ``exit`` / ``exit_pool`` / ``exit_flip`` 不变。

    阶段十八 P0（``rules.order_risk_review``，默认关闭）：发单之前先按同一套规则推演出「最后一版订单」（:func:`_decision_plan`），交给
    :func:`src.indep_ai.order_review.review_orders` 复核，再以复核结论发单——被压缩的新增改目标权重，被撤销的不发，反手的新腿压到 0 记
    ``exit``，必要的风险减仓记 ``risk_reduce``，没被改写的顺延旧单原样留着；开关关闭时这一段不存在。``signal`` 为假（主动调仓日历的
    跳过日，``trading.decision_stride_days > 1``）时这一刻不读预测：只有退池与账户级约束，持仓全部按账面权重进流水线。
    ``exposure`` 给出时另记只读的敞口追踪（:class:`ExposureTrace`），不改任何数值。

    阶段二十（``weak`` 给出时，即 ``rules.phase20``；缺省 None = 这一段不存在）：资金费过滤与崩盘防线之后、组合约束之前过弱信号滤网
    （:func:`weak_entry_reject`）——被拒的空仓新开改记 ``stay``（目标 0，未成交的开仓指令随之撤销）、反手降级为只平旧仓的 ``exit``；
    这个决策日的候选（拒绝之前的全部候选）在裁决之后才追加进历史。
    阶段二十八 Track 1（``entry_gate`` 给出时，即 ``rules.macro_gate_min_z``；缺省 None = 这一段不存在）：弱信号滤网之后、组合约束之前过
    大周期方向门控——状态机动作为 ``open`` / ``reverse`` 且 ``sign(分数) × z_slow < macro_gate_min_z`` 的候选：空仓新开改记 ``stay``、反手
    降级为只平旧仓的 ``exit``；``hold`` / ``resize`` / ``exit`` 不受影响（:data:`MACRO_GATE_RULE`）。
    阶段三十四 Track 1A（``afford`` 给出时，即 ``rules.affordability_mode``；缺省 None = 这一段不存在）：空头缩放之后、正式 ``map_targets`` 之前先做一次
    纯函数预演，以真实缩放后的目标权重逐合约判定最小可执行名义（:class:`_AffordGuard`）；第二遍正式映射之后再做一次纯抑制落地。返工 P0-1 之后两遍都按
    **真实发单权重**判定（乘 open_fraction / resize_fraction / selloff_open_fraction 之后的名义与增量，``hold / kept`` 越过死区触发的同向加仓同样进守卫，
    同向减仓豁免），订单复核之后另有复核后终检 :meth:`_AffordGuard.settle_reviewed`。
    """
    book, state = _book_weights(positions, pending, equity_dec, rules)
    if weak is not None:
        weak.day = []
    if flat or not signal:
        if not signal:
            counts["n_skipped_decisions"] = counts.get("n_skipped_decisions", 0) + 1  # 主动调仓日历的跳过日（只在 decision_stride_days > 1 时出现这个计数键）
        scores = None
    else:
        scores = _decision_scores(lookup, current, i, rules, beta=beta, ema=ema)
    initial: dict[int, float] = dict.fromkeys(exits, 0.0)
    kinds: dict[int, str] = {j: kind for j, (_, kind) in exits.items()}
    raw: dict[int, tuple[float, float, float, float, str]] = {}  # 追踪用：合约 → (分数, sigma_day, w_base, 状态机目标权重, 状态机动作)
    filter_action: dict[int, str] = {}  # 追踪用：合约 → 之后的改写（block_open / degrade_reverse / pending_* / crash_*）
    if equity_dec > 0.0 and scores is not None:
        for j in current:
            hit = scores.get(j)
            if hit is not None:
                capped = None if adv_cap is None else adv_cap.get(j)  # 阶段二十五 Track 1：当月 ADV 参与度硬帽（关闭时 None、逐位不变）
                base = fit_bases[hit[1]] if fit_bases is not None else float(base_weight(hit[1], rules, capped))
                if capped is not None and base < float(base_weight(hit[1], rules)):
                    counts[ADV_CAP_COUNT_KEY] = counts.get(ADV_CAP_COUNT_KEY, 0) + 1
                weight, kind = decide_target(state.get(j, 0.0), hit[0], base, rules)
                initial[j], kinds[j] = weight, kind
                raw[j] = (hit[0], hit[1], base, weight, kind)
        cap = rules.funding_filter_24h_cap
        if cap is not None:
            candidates = [j for j, kind in kinds.items() if kind in (OPEN, REVERSE)]
            burdens = {j: funding_burden(dense, j, i, 1.0 if initial[j] > 0.0 else -1.0) for j in candidates}
            changed = funding_filter_decisions(initial, kinds, burdens, cap)
            for j in candidates:
                burden, n_missing = burdens[j]
                if j in changed:
                    filter_rows.append(
                        (i, dense.symbols[j], BLOCK_OPEN if kinds[j] == OPEN else DEGRADE_REVERSE, 1 if initial[j] > 0.0 else -1,
                         abs(initial[j]), abs(initial[j]) * equity_dec, burden)
                    )
                    filter_action[j] = BLOCK_OPEN if kinds[j] == OPEN else DEGRADE_REVERSE
                    initial[j], kinds[j] = 0.0, changed[j]
                elif n_missing:  # 回看窗口里有缺失的结算费率：沿用原决策不拦截，只计数
                    filter_fallback[0] += 1
                    filter_fallback[1] += int(burden >= cap)
        blocked, late, fallback, would = pending_entry_blocks(positions, pending, kinds, i, dense, cap)
        filter_rows.extend(late)
        filter_fallback[0] += fallback
        filter_fallback[1] += would
        for j, kind in blocked.items():  # 顺延至今仍未成交的建腿指令：撤销（stay）或降级为只平旧仓（exit）
            filter_action[j] = PENDING_EXIT if kind == EXIT else PENDING_STAY
            initial[j], kinds[j] = 0.0, kind
        guard = rules.crash_guard
        if guard is not None:  # 阶段十三-A：崩盘 / 脱锚接飞刀防线（开关关闭时这一段不存在）
            if crash_rows is None:
                raise RuntimeError("crash_guard 开启时调用方必须给出 crash_rows")
            changed, events = crash_guard_decisions(initial, kinds, positions, pending, dense, aux, i, guard)
            crash_rows.extend(events)
            for j, kind in changed.items():  # 拦截：保持空仓（stay）；降级：只平旧仓（exit）
                filter_action[j] = CRASH_EXIT if kind == EXIT else CRASH_STAY
                initial[j], kinds[j] = 0.0, kind
        if weak is not None:  # 阶段二十：弱信号滤网（开关关闭时 weak 为 None，这一段不存在）
            weak.day = [
                (j, dense.symbols[j], kinds[j], raw[j][0])
                for j in sorted(kinds) if kinds[j] in (OPEN, REVERSE) and j in raw and math.isfinite(raw[j][0])
            ]
            if weak.day:
                weak.counts["n_candidate_days"] += 1
                reject, threshold, pooled = weak_entry_reject(
                    weak.day, weak.history, history_days=rules.weak_entry_filter_lookback_days, quantile=rules.weak_entry_filter_quantile
                )
                if reject is None and len(weak.history) < rules.weak_entry_filter_lookback_days:
                    weak.counts["n_history_short_days"] += 1
                if reject is not None:
                    action = WEAK_STAY if kinds[reject] == OPEN else WEAK_EXIT
                    weak.events.append(
                        (i, dense.symbols[reject], action, kinds[reject], 1 if initial[reject] > 0.0 else -1, abs(initial[reject]),
                         abs(initial[reject]) * equity_dec, raw[reject][0], threshold, pooled, len(weak.history))
                    )
                    filter_action[reject] = action
                    initial[reject], kinds[reject] = 0.0, STAY if action == WEAK_STAY else EXIT
                    weak.counts["n_weak_stay" if action == WEAK_STAY else "n_weak_exit"] += 1
        if entry_gate is not None and macro_events is not None:  # 阶段二十八 Track 1：大周期方向门控（开关关闭时 entry_gate 为 None，这一段不存在）
            for j in sorted(initial):
                z_slow = entry_gate.get(j)
                if kinds[j] not in (OPEN, REVERSE) or j not in raw or z_slow is None or not math.isfinite(z_slow):
                    continue
                score = raw[j][0]
                if (1.0 if score > 0.0 else -1.0 if score < 0.0 else 0.0) * z_slow < rules.macro_gate_min_z:
                    action = MACRO_STAY if kinds[j] == OPEN else MACRO_EXIT
                    macro_events.append(
                        (i, dense.symbols[j], action, kinds[j], 1 if initial[j] > 0.0 else -1, abs(initial[j]), abs(initial[j]) * equity_dec, score, z_slow)
                    )
                    filter_action[j] = action
                    initial[j], kinds[j] = 0.0, STAY if action == MACRO_STAY else EXIT
        if selloff_active and rules.selloff_open_fraction == 0.0:  # 阶段三十二 Track 1B：暴跌防线比例 0.0 → 拦截空仓新开（保持空仓、撤销未成交的开仓指令；开关关闭时这一段不存在）
            for j in sorted(initial):
                if kinds[j] == OPEN and book.get(j, 0.0) == 0.0 and initial[j] != 0.0:
                    if selloff_rows is not None:
                        score = raw[j][0] if j in raw else math.nan
                        selloff_rows.append(
                            (i, dense.symbols[j], SELLOFF_STAY, OPEN, 1 if initial[j] > 0.0 else -1, abs(initial[j]), 0.0, abs(initial[j]) * equity_dec, score, selloff_ret)
                        )
                    filter_action[j] = SELLOFF_STAY
                    initial[j], kinds[j] = 0.0, STAY
                    counts[SELLOFF_BLOCKED_COUNT] = counts.get(SELLOFF_BLOCKED_COUNT, 0) + 1
                    counts[SELLOFF_SCALED_COUNT] = counts.get(SELLOFF_SCALED_COUNT, 0) + 1
    if weak is not None:  # 当日决策做完之后才把这一天的候选（拒绝之前的全部候选）追加进历史：只用严格早于本决策日的信息
        weak.history.append([(kind, abs(score)) for _, _, kind, score in weak.day])
        weak.day = []
    for j, weight in book.items():  # 本期没有有效预测也没有退池的持仓：权重照账面值进入流水线
        if j not in initial:
            initial[j], kinds[j] = weight, KEPT
    if reward_probe is not None:  # 阶段十九 第 3 节：24H 双路径增量价值的只读探针（不改任何交易；缺省 None 时这一段不存在）
        valid_scores = {int(j): (float(score), float(sigma)) for j, (score, sigma) in (scores or {}).items()}
        cand_rows: list[dict[str, Any]] = []
        for j in sorted(initial):
            if kinds.get(j) in (OPEN, REVERSE) and initial[j] != 0.0:  # 资金费过滤与崩盘防线之后、组合约束之前的可选新腿
                pos = positions.get(j)
                held_weight = float(pos.qty * pos.last_price / equity_dec) if (pos is not None and pos.qty != 0.0 and equity_dec > 0.0) else 0.0
                score, sigma, base_w = (raw[j][0], raw[j][1], raw[j][2]) if j in raw else (None, None, None)
                rank = None if score is None else 1 + sum(1 for value, _ in valid_scores.values() if value > float(score))
                cand_rows.append({
                    "symbol_idx": int(j), "symbol": dense.symbols[j], "kind": str(kinds[j]),
                    "target_weight": float(initial[j]), "held_weight": held_weight,
                    "score": None if score is None else float(score), "sigma_day": None if sigma is None else float(sigma),
                    "w_base": None if base_w is None else float(base_w), "score_rank": rank, "n_scores": len(valid_scores),
                })
        reward_probe.append({"hour_idx": int(i), "equity_dec": float(equity_dec), "scores": valid_scores, "candidates": cand_rows})
    if reward_reject:  # 阶段十九 第 3 节路径 B：在组合约束之前拒绝一笔可选新腿（空仓 → 保持空仓并撤旧开仓单；反手 → 降级只平旧仓）
        for j in sorted(initial):
            if j in reward_reject and kinds.get(j) in (OPEN, REVERSE) and initial[j] != 0.0:
                pos = positions.get(j)
                held_qty = pos.qty if pos is not None else 0.0
                initial[j] = 0.0
                kinds[j] = STAY if held_qty == 0.0 else EXIT
    if rules.short_weight_scale != 1.0:  # 阶段三十三 Track 2B：map_targets 之前把状态机给出的空头初始权重统一乘比例（多头与 CLOSE 不变）
        initial = {j: (w * rules.short_weight_scale if w < 0.0 else w) for j, w in initial.items()}
    if short_gate:  # 阶段三十三 Track 2B（口径 K33-6）：去均值之后的逐合约空头门控——只对 w < 0 的初始权重乘 factor ∈ (0, 1]，多头与平仓不动（零截面均值漂移、零多头误翻号）
        initial = {j: (w * float(short_gate.get(j, 1.0)) if w < 0.0 else w) for j, w in initial.items()}
    if afford is not None:  # 阶段三十四 Track 1A：因果可执行预算守卫（开关关闭时 afford 为 None，这一段不存在、逐位走原代码路径）
        final_1, _ = map_targets(initial, rules=rules, day_equity=day_equity, regime=regime)  # 第一遍预演：纯函数、无副作用（不出 stages）
        afford.judge(i, initial, kinds, book, final_1, equity_dec, filter_action, selloff_active=selloff_active)
        afford.reallocate(i, initial, kinds, equity_dec)
    stages: dict[int, tuple[bool, bool, bool]] | None = {} if decision_trace is not None else None  # 阶段十六只读追踪：逐合约的账户级约束改写
    final, info = map_targets(initial, rules=rules, day_equity=day_equity, stages=stages, regime=regime)  # 阶段二十三 Track 0：regime=None 时是原分支
    if afford is not None:  # 第二遍经 net_cap 压缩后仍跌破最小可执行名义的 open / reverse / resize：一次纯抑制落地（不触发第三遍）
        afford.settle(i, final, kinds, book, equity_dec, info, filter_action, selloff_active=selloff_active)
    plan = _decision_plan(final, kinds, book, positions, pending, equity_dec, rules, lambda j: bool(dense.valid[j, i]), selloff_active=selloff_active) if rules.order_risk_review or exposure is not None else None
    reviewed: dict[int, Any] | None = None
    review: dict[str, Any] | None = None
    if plan is not None and rules.order_risk_review:  # 阶段十八 P0：对最后一版订单做复核（开关关闭时不存在这一段）
        reviewed, review = review_orders(
            plan.orders, retained=plan.retained, pending=plan.carry, frozen=plan.frozen, net_cap=rules.net_exposure_cap,
            gross_cap=rules.max_gross_leverage, exit_kinds=(EXIT, EXIT_FLIP, EXIT_POOL), exit_label=EXIT,
            conservative=rules.order_review_conservative,
        )
        for key in REVIEW_COUNT_KEYS:
            counts[key] = counts.get(key, 0) + int(review[key])
        if rules.order_review_conservative and review_scenarios is not None:  # 阶段十九 P0：保守四场景只读登记
            for name, stats in review_orders_scenarios(
                reviewed, plan.retained, net_cap=rules.net_exposure_cap, gross_cap=rules.max_gross_leverage, pending=set(plan.carry),
            ).items():
                part = review_scenarios.setdefault(name, {"n_decisions": 0, "n_breach": 0, "max_net_over": 0.0, "max_gross_over": 0.0})
                part["n_decisions"] += 1
                part["n_breach"] += int(stats["n_breach"])
                part["max_net_over"] = max(part["max_net_over"], float(stats["net_over"]))
                part["max_gross_over"] = max(part["max_gross_over"], float(stats["gross_over"]))
    # 阶段三十四 Track 1A 返工（P0-1 ③）：订单复核之后、发单之前的复核后终检——复核压缩后的 open / reverse / 同向加仓 resize 实际发单名义 < M_j(i)
    # 的单次抑制（只降低敞口、不重跑复核）；afford 为 None（守卫关闭）或没有复核结论时这一段不存在
    post_review = afford.settle_reviewed(i, reviewed, book, equity_dec, filter_action) if afford is not None and reviewed is not None else None
    n_orders = 0
    for j in sorted(final):
        weight, kind = final[j], kinds[j]
        pos = positions.setdefault(j, _Pos())
        prev_target = pos.w_cur
        pos.w_cur = weight
        if kind == STAY and j in pending:  # 尚未成交的开仓指令：当期信号已不支持开仓 → 撤单
            pending.pop(j, None)
        resize = kind in (HOLD, KEPT) and j in book and abs(weight - book[j]) > rules.rebalance_deadband
        # 阶段十七-ENG（trading.deadband_post_scale，默认关闭）：状态机在账户级缩放之前拿未缩放的定仓权重比出的 resize，缩放后的最终目标
        # 并没有出当前权重的死区 → 不发这笔空转指令；开关关闭时 suppress 恒为 False，逐位走原代码路径
        suppress = rules.deadband_post_scale and kind == RESIZE and j in book and abs(weight - book[j]) <= rules.rebalance_deadband
        label = None
        if suppress:
            stale = pending.get(j)
            if stale is not None and stale.kind == RESIZE:  # 顺延未成交的旧调仓指令一并撤销：这一刻的结论是不需要调仓
                pending.pop(j, None)
            if rules.weight_state_mode == TARGET:  # 没有发出指令，账面目标权重保持上一次决策留下的取值
                pos.w_cur = prev_target
            counts["n_suppressed_resize"] = counts.get("n_suppressed_resize", 0) + 1  # 只在开关打开时出现这个计数键
        elif kind not in (HOLD, STAY, KEPT) or resize:
            label = RESIZE if resize and kind != RESIZE else kind
            # 阶段二十二 P0-C 的 D（部分调仓）与阶段三十 Track 1（慢入快出）：与 _decision_plan 共用同一个纯函数；两个开关都关闭时这一段不存在
            if (label == RESIZE and rules.resize_fraction is not None) or (label == OPEN and rules.open_fraction is not None):
                weight = _adjust_order_weight(rules, label, weight, book.get(j, 0.0))
                pos.w_cur = weight
            elif label == OPEN and selloff_active and rules.selloff_open_fraction is not None:  # 阶段三十二 Track 1B：暴跌防线的比例 > 0（与 open_fraction 互斥；比例 0.0 的拦截在上面已改记 stay）
                before = weight
                weight = _adjust_order_weight(rules, label, weight, book.get(j, 0.0), selloff_active=True)
                if weight != before:
                    pos.w_cur = weight
                    counts[SELLOFF_SCALED_COUNT] = counts.get(SELLOFF_SCALED_COUNT, 0) + 1
                    if selloff_rows is not None:
                        selloff_rows.append(
                            (i, dense.symbols[j], SELLOFF_SCALE, OPEN, 1 if before > 0.0 else -1, abs(before), abs(weight), abs(weight) * equity_dec,
                             raw[j][0] if j in raw else math.nan, selloff_ret)
                        )
        carried = False
        if reviewed is not None:
            # 阶段十八 P0：以复核结论改写这一笔（压缩 / 撤销 / 降级 / 追加必要减仓）。顺延的旧单没被改写就原样留着（追踪里仍记这道继续
            # 有效的旧指令，但不重新排队）；复核没有改写的指令与账面目标权重都保持原路径的结论，发单规则（取代旧指令、退池只计一次）不变
            item = reviewed[j]
            if item.cancel:
                pending.pop(j, None)
            carried = item.carried and j in pending
            if carried:
                label = pending[j].kind
            elif item.label != label or (item.label is not None and item.weight != weight):
                label, weight = item.label, item.weight
                pos.w_cur = item.effective
        if post_review is not None and j in post_review:
            # 复核后终检的抑制：open → 不发单（未成交的开仓指令随之撤销，与 stay 同一口径）、reverse → 只平旧仓 exit（照常排队）、同向加仓 → 不发单（账面权重）
            label, weight, action = post_review[j]
            pos.w_cur = weight
            if action == AFFORD_STAY_REVIEW and j in pending:
                pending.pop(j, None)
        if label is not None and not carried:
            prior = pending.get(j)
            repeated = prior is not None and prior.kind == label and label == EXIT_POOL
            pending[j] = _Order(weight * equity_dec, now, weight, label)  # 同一合约的新指令取代旧指令
            if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                n_orders += 1
                if label == EXIT_POOL:
                    counts["n_exit_pool"] += 1
                if rules.phase30 and label == RESIZE:  # 阶段三十 Track 1：发出的同向调仓指令按加仓 / 减仓分列（只在开关打开时出现这两个计数键）
                    held_now = book.get(j, 0.0)
                    reducing = held_now != 0.0 and weight * held_now > 0.0 and abs(weight) < abs(held_now)
                    counts[RESIZE_REDUCE_COUNT if reducing else RESIZE_ADD_COUNT] = counts.get(RESIZE_REDUCE_COUNT if reducing else RESIZE_ADD_COUNT, 0) + 1
        if decision_trace is not None:  # 阶段十六只读追踪：这一刻这个合约的来龙去脉（不改任何数值）
            score, sigma, base, raw_weight, raw_kind = raw.get(j, (None, None, None, None, None))
            decision_trace.append((
                i, dense.symbols[j], j in current, j in raw, score, sigma, base, state.get(j, 0.0), book.get(j, 0.0), prev_target,
                raw_kind, raw_weight, filter_action.get(j), kind, weight, label, info["s_vol"], equity_dec, *stages[j],
            ))
    if exposure is not None:  # 阶段十八 P0：只读的敞口追踪（约束后目标 / 有效订单组合 / 逐合约明细；成交后与小时末两项由逐小时回放补齐）
        assert plan is not None
        pre = effective_before_review(plan.orders, plan.carry, plan.retained, plan.frozen, (EXIT, EXIT_FLIP, EXIT_POOL))  # 复核前 = 旧路径这一小时的真实组合
        eff = {j: reviewed[j].effective for j in final} if reviewed is not None else pre
        frozen = {j: eff[j] for j in plan.frozen}
        exposure.decisions.append({
            "hour_idx": i, "equity_dec": equity_dec, "signal": bool(signal), "n_orders": n_orders,
            "target_net": info["net_after"], "target_gross": info["gross_after"],
            "pre_net": math.fsum(pre.values()), "pre_gross": math.fsum(abs(value) for value in pre.values()),
            "eff_net": math.fsum(eff.values()), "eff_gross": math.fsum(abs(value) for value in eff.values()),
            "frozen_net": math.fsum(frozen.values()), "frozen_gross": math.fsum(abs(value) for value in frozen.values()),
            "n_frozen": len(frozen), "n_compressed": int(review["n_review_compressed"]) if review else 0,
            "n_cut": int(review["n_review_cut"]) if review else 0, "n_forced": int(review["n_review_forced"]) if review else 0,
            "infeasible": bool(review and review["infeasible"]),
        })
        for j in sorted(final):
            order = plan.orders.get(j)
            item = reviewed.get(j) if reviewed is not None else None
            if item is not None:
                final_label, order_w, note = item.label, (item.weight if item.label is not None else None), item.note
            else:
                final_label, order_w, note = (
                    order[0] if order else plan.carry[j][0] if j in plan.carry else None,
                    order[1] if order else plan.carry[j][1] if j in plan.carry else None, None,
                )
            # 复核之前的有效指令与权重：这次要发的指令、顺延的旧单（缺线的减仓单按保留仓位计）、都没有就是保留仓位——逐合约之和 = 决策行的 pre
            exposure.contracts.append((
                i, dense.symbols[j], bool(dense.valid[j, i]) if rules.order_review_conservative else j not in plan.frozen,
                plan.retained[j], plan.carry[j][1] if j in plan.carry else None,
                order[0] if order else plan.carry[j][0] if j in plan.carry else None, pre[j], final[j], final_label, order_w, eff[j], note,
            ))
    return info["gross_after"], (
        i, info["s_vol"], info["vol_days"], info["sigma"], info["gross_before"], info["gross_after"], info["net_before"],
        info["net_after"], n_orders,
    )


def _restore_flat_marks(
    idle: list[tuple[int, _Pos]], dense: DensePanel, valid_index: np.ndarray, first: int, last: int,
) -> None:
    """让空仓且无挂单的合约追平 [first, last]。只读截至 last 的最后有效价，整段缺线则保留起始状态。"""
    if last < first:
        return
    for j, pos in idle:
        seen = int(valid_index[j, last])
        if seen < first:
            pos.stale += last - first + 1
        else:
            pos.last_price = float(dense.close[j, seen])
            pos.stale = last - seen


class _LazyColumn:
    """``_TrainLedger[column]``：``to_numpy()``（``chunk_cost`` 对账本列的读法）与按行迭代（账本尾部对流量列求 ``math.fsum``）。"""

    __slots__ = ("_values",)

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def to_numpy(self) -> np.ndarray:
        return self._values

    def __iter__(self):
        return iter(self._values.tolist())

    def __len__(self) -> int:
        return int(self._values.size)


class _TrainLedger:
    """阶段三十一-B C2：训练内快速路径的稀疏账本（``_fit_valid_index`` 给出时代替逐小时 ``pl.DataFrame``）。

    只在事件小时（``_train_events``）记行。其余小时与「什么都不发生」等价：四个流量列（``price_pnl`` / ``funding_pnl`` / ``fees`` / ``traded``）
    恰为 0.0——与逐小时账本在这些小时上的值逐位相同（没有成交与结算的小时流量本来就是 0.0），权益类列留 NaN。``chunk_cost`` 只在日界
    （该相位每日决策前的权益）与块末读权益类列，这些小时都在事件集合里。接口与 ``BacktestResult.ledger[column].to_numpy()`` / ``height`` 相同；
    ``to_frame()`` 只给测试与诊断用（非事件小时的权益类列为 NaN）。"""

    __slots__ = ("_dense", "_h0", "n", "_cols", "events")
    _ORDER: tuple[str, ...] = ("equity", "cash", "unrealized", "gross_notional", "n_long", "n_short", "price_pnl", "funding_pnl", "fees", "traded")
    _FLOWS: tuple[str, ...] = ("price_pnl", "funding_pnl", "fees", "traded")

    def __init__(self, dense: DensePanel, h0: int, h1: int) -> None:
        self._dense, self._h0, self.n = dense, int(h0), int(h1) - int(h0) + 1
        self._cols = {name: (np.zeros(self.n) if name in self._FLOWS else np.full(self.n, np.nan)) for name in self._ORDER}
        self.events = np.zeros(self.n, dtype=bool)

    def row(self, k: int, values: tuple[float, ...]) -> None:
        for name, value in zip(self._ORDER, values, strict=True):
            self._cols[name][k] = value
        self.events[k] = True

    @property
    def height(self) -> int:
        return self.n

    def __getitem__(self, column: str) -> _LazyColumn:
        if column == "timestamp":
            return _LazyColumn(np.array([self._dense.time_of(self._h0 + k) for k in range(self.n)], dtype=object))
        return _LazyColumn(self._cols[column])

    def to_frame(self) -> pl.DataFrame:
        stamps = pl.Series("timestamp", list(self["timestamp"].to_numpy()), dtype=pl.Datetime("ms", "UTC"))
        frame = pl.DataFrame({name: pl.Series(name, self._cols[name], dtype=pl.Float64) for name in self._ORDER})
        return frame.with_columns(pl.col("n_long").fill_nan(0).cast(pl.UInt32), pl.col("n_short").fill_nan(0).cast(pl.UInt32)).insert_column(0, stamps)  # 非事件小时 n_long / n_short 记 0


def _train_static_events(
    dense: DensePanel, stamps: Sequence[datetime], pointer: int, lo: int, hi: int, phases: tuple[int, ...] | None, rules: TradingRules,
) -> set[int]:
    """训练内快速路径里与持仓无关的事件小时（每块算一次）：决策小时 ∪ 23 点（``day_equity``）∪ ``chunk_cost`` 的日界（该相位每日决策前的权益，
    也就是前一日块的最后一小时）∪ 块内月初刷新 ∪ 两端。"""
    hours = np.arange(lo, hi + 1)
    stale_hours = int(rules.stale_hours)
    if hours.size == 0:
        return set()
    if stale_hours <= 0:  # 任何一根缺线都触发保护：退回逐小时
        return set(hours.tolist())
    hod = (dense.start.hour + hours) % 24
    phase_hours_arr = np.asarray(tuple(phases), dtype=np.int64) if phases is not None else None  # run_backtest 传入的是 frozenset：np.isin 不接受集合
    if rules.decision_hours == 24:
        mask = np.isin(hod, phase_hours_arr) if phases is not None else hod == 0
    else:
        mask = hours % rules.decision_hours == 0
        if phases is not None:
            mask &= np.isin(hod, phase_hours_arr)
    events = set(hours[mask].tolist())
    events.update(hours[hod == 23].tolist())
    for phase in phases if phases is not None else (0,):
        for day in np.unique((hours - phase) // 24):
            boundary = 24 * int(day) + phase - 1
            if lo <= boundary <= hi:
                events.add(boundary)
    end_time = dense.time_of(hi)
    for stamp in stamps[pointer:]:
        if stamp > end_time:
            break
        if stamp >= dense.start:
            k = dense.hour_index(stamp)
            if k >= lo:
                events.add(k)
    events.add(lo)
    events.add(hi)
    return events


def _next_decision_hour(dense: DensePanel, lo: int, hi: int, phases: tuple[int, ...] | None, rules: TradingRules) -> int:
    """``[lo, hi]`` 内的第一个决策小时（``decision_hours == 24`` 的相位口径；没有决策小时或其它口径时返回 ``hi``）。"""
    if rules.decision_hours == 24:
        base = dense.start.hour + lo
        first = min(lo + ((p - base) % 24) for p in (tuple(phases) if phases is not None else (0,)))
        return first if first <= hi else hi
    return hi


def _train_events(
    dense: DensePanel, positions: Mapping[int, _Pos], pending: Mapping[int, _Order], lo: int, hi: int,
    phases: tuple[int, ...] | None, rules: TradingRules, static: set[int],
) -> set[int]:
    """训练内快速路径的事件小时集合：只有这些小时可能改变账本、跨块状态或 ``chunk_cost`` 读取的日界权益。

    = ``static``（本块一次算好的 :func:`_train_static_events`）∪ 持仓合约的非零结算小时 ∪ 持仓 / 挂单合约的缺线强平候选小时（某根有效 K 线之后
    连续 ``stale_hours`` 根缺线，或块首已带缺线计数）∪ 挂单之后第一根有效 K 线。与持仓有关的这一部分只看到下一次决策小时为止：每次决策之后
    调用方都会重算（决策必改挂单 / 成交集合），跨过决策小时的缺线候选届时由「已带缺线计数」那一条覆盖。"""
    stale_hours = int(rules.stale_hours)
    if stale_hours <= 0:  # 任何一根缺线都触发保护：退回逐小时
        return set(range(lo, hi + 1))
    events = set(static)
    events.add(lo)  # 决策 / 成交之后的第一个小时总在集合里：顺延指令可能在它开盘成交
    limit = min(hi, _next_decision_hour(dense, lo, hi, phases, rules))
    rows = [j for j, pos in positions.items() if pos.qty != 0.0 or j in pending]
    if rows:
        rows_arr = np.asarray(rows, dtype=np.int64)
        held = [j for j, pos in positions.items() if pos.qty != 0.0]
        if held:
            rates = dense.funding_rate[np.asarray(held, dtype=np.int64), lo : limit + 1]  # 行下标与列切片一起给：只物化这一块，不复制整行历史
            hit = (rates == rates) & (rates != 0.0)
            events.update((lo + np.flatnonzero(hit.any(axis=0))).tolist())
        valid = dense.valid[rows_arr, lo : limit + 1]
        n = valid.shape[1]
        if n > stale_hours:
            # 第 k 列有效且 (k, k + stale_hours] 全缺线  ⟺  累计有效根数在 k 与 k + stale_hours 上相同（cum_valid 按面板缓存，不必再累加）
            cum = dense.cum_valid[rows_arr, lo : limit + 1]
            candidate = valid[:, : n - stale_hours] & (cum[:, stale_hours:] == cum[:, : n - stale_hours])
            events.update((lo + stale_hours + np.flatnonzero(candidate.any(axis=0))).tolist())
        for j in rows:  # 已带缺线计数的合约：若继续缺线，stale 在这一小时达到 stale_hours
            h = lo + stale_hours - 1 - int(positions[j].stale)
            if lo <= h <= hi:
                events.add(h)
    for j in pending:
        ahead = np.flatnonzero(dense.valid[j, lo + 1 : limit + 1])
        if ahead.size:
            events.add(lo + 1 + int(ahead[0]))
    return events


def run_backtest(
    dense: DensePanel, pools: dict[datetime, list[str]], preds: Predictions, rules: TradingRules, cost: CostSpec, *,
    start: datetime, end: datetime, phase_hours: tuple[int, ...] | None = None,
    flat_windows: Sequence[tuple[int, int]] = (), aux: AuxPanel | None = None,
    calibration_betas: Mapping[tuple[int, int], float] | None = None,
    folds: Sequence[Any] | None = None, decision_trace: list[tuple] | None = None,
    init_state: BacktestState | None = None, return_state: bool = False, exposure_trace: ExposureTrace | None = None,
    reward_probe: list[dict[str, Any]] | None = None, reward_reject: Mapping[int, Collection[int]] | None = None,
    decision_hook: Callable[..., None] | None = None, regime_scale: RegimeScale | None = None,
    entry_gate: Mapping[int, Mapping[int, float]] | None = None,
    _fit_valid_index: np.ndarray | None = None, selloff_returns: np.ndarray | None = None,
    maker_fill_hook: Callable[[str, int, int, float, float, float], tuple[float, float, bool]] | None = None,
    short_gate: Mapping[int, Mapping[int, float]] | None = None,
) -> BacktestResult:
    """在 ``[start, end]`` 的 1H 整点网格上逐小时回放（事件顺序见模块文档）。

    Args:
        pools: ``month_start -> 当月币池成员``（:func:`src.indep_ai.universe.monthly_pools`）。
        preds: 样本外预测（只有带有限预测值的 ``(决策时点, 合约)`` 才会进入状态机）。
        phase_hours: 给出时只在每天这些 UTC 小时做决策（6 相位日频敏感性重放）；缺省在每个 ``decision_hours`` 决策点决策
            （``decision_hours = 24`` 时主回测每天只在 00:00 UTC 决策一次）。
        flat_windows: 只读诊断专用（缺省为空，正式账本从不传入）：``[起, 止)`` 小时下标窗口，窗口内每个决策点强制空仓。
        aux: 阶段十三-A 的扩展面板（``rules.crash_guard`` 开启时必给：防线要读 ``mark_close`` / ``index_close``；关闭时不读）。
        calibration_betas / folds: 阶段十四-G2 的 D1 校准斜率 ``{(折号, 决策 UTC 小时): beta}`` 与各折的测试窗口（``Fold`` 对象，
            只读 ``test_start`` / ``test_end``）；``rules.calibration`` 开启时按当前小时所在的测试折与该小时的 beta 乘到去均值分数上，
            缺省 beta = 1.0（等价 D0）。
        decision_trace: 阶段十六只读追踪（缺省 None = 不记录、逐位不变）：给出一个列表时，阶段十映射下每个决策点、每个进入最终
            目标的合约追加一行 :data:`DECISION_TRACE_SCHEMA`，结果放在 :attr:`BacktestResult.decision_trace`；不改任何交易。
        init_state / return_state: 阶段十六的分块续跑（缺省 None / False = 从初始状态起、不导出，逐位不变）：给出 ``init_state``
            （上一次 :func:`run_backtest` 在 ``return_state=True`` 下导出的 :class:`BacktestState`）时从那一份账户状态接着回放，
            ``return_state`` 为真时把窗口末的账户状态放在 :attr:`BacktestResult.state`。
        exposure_trace: 阶段十八 P0 的只读敞口追踪（缺省 None = 不记录、逐位不变）：给出一个 :class:`ExposureTrace` 时要求阶段十映射，
            每个决策点与每个小时各追加记录（模块文档），结果同时放在 :attr:`BacktestResult.exposure`；不改任何交易。
        decision_hook: 阶段二十二 P0-A 的只读钩子（缺省 None = 不存在、逐位不变；docs/PHASE22_REGISTER.md 第 2.2 节第 3 步）：阶段十映射下
            每个决策点在决策**之前**以 ``(小时下标, 时刻, 账户状态副本, 当月币池, 退池目标, 决策权益)`` 调用一次——副本是决策前账户状态的
            深拷贝，钩子在副本上做的任何事都不回到这条回放（:mod:`src.indep_ai.divergence` 用它算同一时点换分数的反事实订单）。
        regime_scale: 阶段二十三 Track 0 的因果 Regime 缩放序列（缺省 ``None`` = 关闭、逐位不变）：``trading.regime_scale_mode`` 打开时必给，
            与 ``dense`` 同一小时轴、模式与 DefiLlama 滞后一致；每个决策点把自己那个小时的系数 ``m_t`` 交给 :func:`map_targets`
            （口径 K5）。关闭时给出序列、或打开时没给，都直接报错——不存在「声明了却不生效」的回放。
        entry_gate: 阶段二十八 Track 1 的大周期方向门控分数（缺省 ``None`` = 关闭、逐位不变）：``trading.macro_gate_min_z`` 打开时必给，
            ``{小时下标: {合约下标: z_slow}}``（:func:`src.indep_ai.multi_horizon.gate_scores`）；每个决策点把自己那个小时的映射交给
            :func:`_phase10_decision`，只拦逆大周期的 ``open`` / ``reverse`` 新腿。关闭时给出、或打开时没给，都直接报错。
        selloff_returns: 阶段三十二 Track 1B 的因果 BTC 168h 收益序列（缺省 ``None`` = 关闭、逐位不变）：``trading.selloff_open_fraction`` 打开时
            必给，:func:`causal_btc_168h_returns` 的 ``[n_hours]`` 输出（与 ``dense`` 同一小时轴）；每个决策点只读自己那个小时的取值判定是否触发，
            触发时只缩放 / 拦截状态机的空仓新开。关闭时给出、或打开时没给，都直接报错。
    """
    if rules.crash_guard is not None and aux is None:
        raise ValueError("rules.crash_guard 开启时必须给出扩展面板 aux（标记价 / 指数价）")
    if entry_gate is None:  # 阶段二十八 Track 1：大周期方向门控的开关与门控分数必须同时给出 / 同时不给出
        if rules.macro_gate_min_z is not None:
            raise ValueError("trading.macro_gate_min_z 打开时必须给出门控分数 entry_gate（multi_horizon.gate_scores）")
    elif rules.macro_gate_min_z is None:
        raise ValueError("entry_gate 只在 trading.macro_gate_min_z 打开时传入（关闭 = 原路径，逐位不变）")
    selloff_on: np.ndarray | None = None  # 阶段三十二 Track 1B：因果暴跌防线的触发序列（开关关闭时 None、这一段不存在）
    if selloff_returns is None:
        if rules.selloff:
            raise ValueError(
                "trading.selloff_open_fraction 打开时必须给出因果 BTC 168h 收益序列 selloff_returns（backtester.causal_btc_168h_returns(dense, btc_symbol)）"
            )
    elif not rules.selloff:
        raise ValueError("selloff_returns 只在 trading.selloff_open_fraction 打开时传入（关闭 = 原路径，逐位不变）")
    else:
        values = np.asarray(selloff_returns, dtype=np.float64)
        if values.shape != (dense.n_hours,):
            raise ValueError(f"selloff_returns 必须是与稠密面板同一小时轴的 [n_hours] 序列，得到 {values.shape}（面板 {dense.n_hours} 小时）")
        selloff_on = np.isfinite(values) & (values < rules.selloff_btc_7d_thresh)
    if short_gate is not None and not rules.phase10:  # 阶段三十三 Track 2B：去均值后的空头门控只在阶段十交易映射下有定义
        raise ValueError("short_gate（阶段三十三 Track 2B 去均值后空头门控）只与阶段十交易映射同时使用")
    selloff_rows: list[tuple] = []  # 阶段三十二 Track 1B：每一条被拦截 / 乘比例的空仓新开一行（开关关闭时始终为空、不进结果）
    if regime_scale is None:
        if rules.phase23:
            raise ValueError(
                "trading.regime_scale_mode 打开时必须给出 Regime 缩放序列 regime_scale（src.indep_ai.batch2_features.regime_scale；"
                "r1_b3_defensive 走 src.indep_ai.batch3_features.regime_scale_b3）"
            )
    elif not rules.phase23:
        raise ValueError("regime_scale 只在 trading.regime_scale_mode 打开时传入（关闭 = 阶段二十二-FIX 的原路径，逐位不变）")
    elif (
        regime_scale.mode != rules.regime_scale_mode or regime_scale.defillama_lag != rules.regime_defillama_lag
        or regime_scale.start != dense.start or regime_scale.n_hours != dense.n_hours
    ):
        raise ValueError("regime_scale 与规则 / 稠密面板不一致：模式、DefiLlama 滞后、小时轴起点与长度都要相同")
    if rules.phase_budget is not None:  # 阶段二十二 P0-C 的 B 路径：六时点组合账户引擎（docs/PHASE22_REGISTER.md 第 4.1 节；缺省 None 时这一行不存在）
        if phase_hours is not None:  # 只给一个相位的 B 就是 A 的单相位回放（测试锁定逐字节相同），不做单相位敏感性
            raise ValueError("phase_budget（六时点组合账户）不做单相位重放：单相位回放请关掉它直接跑 A")
        return ex.run_budget(
            dense, pools, preds, rules, cost, phases=rules.phase_budget, start=start, end=end, init_state=init_state, return_state=return_state,
            decision_trace=decision_trace, exposure_trace=exposure_trace, reward_probe=reward_probe, reward_reject=reward_reject,
            decision_hook=decision_hook, flat_windows=flat_windows, regime_scale=regime_scale,  # 阶段三十二 Track 1A：R0_DEF 透传进多批组合账户（口径 K32-2；None 时逐位不变）
        )
    if exposure_trace is not None and not rules.phase10:
        raise ValueError("exposure_trace 只在阶段十交易映射下有定义（约束后目标 / 有效订单组合都是映射流水线的量）")
    lookup = preds.lookup()
    fit_bases = None
    if _fit_valid_index is not None:
        # 仅训练用连续数量路径。特殊账户、外部钩子或离散撮合仍走原版。
        if not rules.phase10 or rules.discrete or rules.execution_watch or decision_hook is not None or exposure_trace is not None:
            _fit_valid_index = None
        elif rules.max_adv_participation is None and lookup:
            # 用同一公式一次计算所有有效波动率的基础权重，不改变打分、截面或交易顺序。
            sigmas = list(dict.fromkeys(pair[1] for pair in lookup.values()))
            fit_bases = dict(zip(sigmas, base_weight(np.asarray(sigmas), rules).tolist(), strict=True))
    # 阶段三十一-B：训练内快速路径（_fit_valid_index 给出）不建只读的敞口追踪——它的全部读者（账本级复核汇总、四场景审计、成交后的小时末更新）
    # 在训练里都被跳过；训练项读的账本 / 成交 / 决策追踪 / 跨块状态与评估路径逐位相同（tests/test_fast_fit_replay.py 逐字段比对）
    exposure = exposure_trace if exposure_trace is not None else (ExposureTrace() if rules.order_risk_review and _fit_valid_index is None else None)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    stamps = sorted(pools)
    fold_of: dict[int, int] = {}
    fold_betas: dict[int, dict[int, float]] = {}
    if rules.calibration is not None and folds:
        for k, fold in enumerate(folds):
            first_i = max(0, dense.hour_index(fold.test_start) if fold.test_start >= dense.start else 0)
            last_i = min(dense.n_hours - 1, dense.hour_index(fold.test_end) if fold.test_end <= dense.end else dense.n_hours - 1)
            if last_i < first_i:
                continue
            hour_map = (
                {int(hour): float(beta) for (fold_k, hour), beta in calibration_betas.items() if int(fold_k) == k}
                if calibration_betas is not None else {}
            )
            if hour_map:
                fold_betas[k] = hour_map
                for hour_i in range(first_i, last_i + 1):
                    fold_of[hour_i] = k

    def beta_at(hour_i: int, hour_of_day: int) -> float:
        if rules.calibration is None:
            return 1.0
        k = fold_of.get(hour_i)
        if k is None:
            return 1.0
        return float(fold_betas.get(k, {}).get(int(hour_of_day), 1.0))
    phases = None if phase_hours is None else frozenset(phase_hours)
    positions: dict[int, _Pos] = {} if init_state is None else {j: dataclasses.replace(pos) for j, pos in init_state.positions.items()}
    pending: dict[int, _Order] = {} if init_state is None else dict(init_state.pending)
    rows: list[tuple] = []
    fill_rows: list[tuple] = []
    trace_rows: list[tuple] = []  # 阶段十映射开启时每个决策点一行
    filter_rows: list[tuple] = []  # 阶段十一资金费过滤开启时每一条被拦截的开仓 / 反手一行
    crash_rows: list[tuple] = []  # 阶段十三-A 崩盘防线开启时每一条被拦截的开仓 / 反手 / 撤销的做多指令一行
    filter_fallback = [0, 0]  # [回看窗口有缺失、沿用原决策的次数, 其中按已有费率本会被拦截的次数]
    counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
    scenario_stats: dict[str, Any] | None = {} if rules.order_review_conservative and _fit_valid_index is None else None  # 阶段十九 P0：四个保守场景的只读统计（训练内快速路径不登记：没有读者）
    weak = _WeakFilter(rules) if rules.phase20 else None  # 阶段二十：弱信号滤网的历史只属于这一次回放（开关关闭时不存在）
    afford = _AffordGuard(rules, dense) if rules.affordability_mode is not None else None  # 阶段三十四 Track 1A：因果可执行预算守卫（开关关闭时不存在）
    macro_rows: list[tuple] = []  # 阶段二十八 Track 1：大周期方向门控的逐笔事件（开关关闭时始终为空、不进结果）
    ema = _PredEMA(rules) if rules.pred_ema_halflife_days is not None else None  # 阶段二十七 Track 1：因果预测平滑的状态（开关关闭时不存在）
    if ema is not None and init_state is not None and init_state.pred_ema is not None:
        ema.state = dict(init_state.pred_ema)  # 分块续跑：上一块末的平滑状态原样接力（与连续回放逐位相同）
    symbol_filters = exchange_filters(rules.exchange_filter_profile)
    filter_default = exchange_filter_default(rules.exchange_filter_profile)
    discrete = None if not rules.discrete else DiscreteExecution(ExecRules(  # 阶段二十二 P0-B / 阶段三十三 Track 1B：离散数量成交只在开关打开时接管「开盘成交」这一步
        rules.min_notional, rules.qty_step, rules.margin_rate, not rules.min_notional_strict, rules.min_notional_strict, rules.net_exposure_cap,
        rules.max_gross_leverage, symbol_filters=symbol_filters, filter_default=filter_default,
    ))
    # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测（只观测）。离散路径的观测一直开着（P1-1），这里就是同一个对象
    watch = discrete if discrete is not None else (
        DiscreteExecution(ExecRules(0.0, None, None, True, False, rules.net_exposure_cap, rules.max_gross_leverage)) if rules.execution_watch else None
    )
    last_equity = rules.initial_equity if init_state is None else init_state.cash + _unrealized(positions)  # 上一小时末的权益（顺延指令在非决策小时成交时复核用）
    start_index = dense.hour_index(start)

    def validation_close(j: int, i: int) -> float:  # 阶段二十二 P0-B：撮合小时之前最后一根有效 K 线的收盘价（决策时点已知；窗口内没有就退回开盘价）
        k = i - 1
        while k >= start_index and not dense.valid[j, k]:
            k -= 1
        return float(dense.close[j, k]) if k >= start_index else float(dense.open[j, i])
    if rules.deadband_post_scale:  # 阶段十七-ENG：被抑制的状态机调仓次数（开关关闭时没有这个键，counts 与阶段十六逐字节相同）
        counts["n_suppressed_resize"] = 0
    cash = rules.initial_equity if init_state is None else init_state.cash
    current: list[int] = []
    current_set: set[int] = set()
    pointer = 0
    adv_caps: dict[int, float] | None = None  # 阶段二十五 Track 1：当月币池各合约的单币权重上限（开关关闭时恒为 None、逐位不变）
    max_target = max_mtm = 0.0
    day_equity: list[float] = [] if init_state is None else list(init_state.day_equity)  # 各 UTC 自然日 23:00 的权益（升序）：组合级波动缩放只读其中已闭合的日子

    def book(pos: _Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        """以 ``price`` 把合约 ``j`` 的净持仓调到 ``target_qty``；成交名义 = 数量变动 × ``price``（计费口径）。"""
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = _apply_fill(pos, price, target_qty)
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        flows[0] += pnl - fee  # 现金收支
        flows[1] += pnl  # 本小时已实现价格损益
        flows[2] += fee  # 本小时费用
        flows[3] += abs(notional)  # 本小时成交名义
        fill_rows.append((now, dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))

    # 两次决策之间，不会给空仓且无挂单的合约发新单。持仓、未成交单始终逐小时处理。
    # 使用原字典的顺序，保证资金费、盯市与费用的浮点运算顺序相同。
    marking = positions
    idle: list[tuple[int, _Pos]] = []
    idle_start = start_index
    # 阶段三十一-B C2：训练内快速路径的稀疏账本——只在事件小时（_train_events）处理并记行，持仓 / 挂单合约的标记在每个事件小时一次追平；
    # 离散成交、事后敞口观测、敞口追踪任一在场时不启用（它们逐小时读状态）。
    end_index = dense.hour_index(end)
    lazy = _fit_valid_index is not None and discrete is None and watch is None and exposure_trace is None
    marking_items = list(marking.items())
    events: set[int] = set()
    train_ledger = _TrainLedger(dense, start_index, end_index) if lazy else None
    prev_event = start_index - 1
    if lazy:
        static_events = _train_static_events(dense, stamps, pointer, start_index, end_index, phases, rules)  # 与持仓无关的事件：本块一次
        events = _train_events(dense, positions, pending, start_index, end_index, phases, rules, static_events)
    for i in range(dense.hour_index(start), end_index + 1):
        if lazy and i not in events:
            continue
        now = dense.time_of(i)
        while pointer < len(stamps) and stamps[pointer] <= now:  # 0) 月初刷新当月币池
            month_members = pools[stamps[pointer]]
            if rules.exclude_top_adv_k > 0:  # 阶段三十三 Track 2A：月初按严格因果 30d ADV 排名（monthly_pools 已按 adv_rank 升序）剔除前 k 名
                month_members = month_members[rules.exclude_top_adv_k:]
            current = [index_of[s] for s in month_members if s in index_of]
            current_set = set(current)
            if rules.max_adv_participation is not None:  # 阶段二十五 Track 1：月初刷新当月币池的 ADV 参与度硬帽（关闭时这一行不存在）
                adv_caps = adv_participation_caps(dense, current, stamps[pointer], rules)
            if ema is not None and stamps[pointer] >= start:  # 阶段二十七 Track 1：月初刷新之后删掉不在新池里的合约的预测平滑状态（退池不跨月沿用；关闭时这一行不存在）。
                # 只对回放起点及之后的月初刷新执行：分块续跑的首个小时会把起点之前的全部月度币池按顺序补刷新一遍，那里的状态是上一块
                # 末原样接力的、已经按当时的币池清理过——再按旧池清理会误删（单测核对分块续跑与连续回放逐位相同）
                ema.retire(current_set)
            pointer += 1
        if lazy:
            # 事件小时：持仓 / 挂单合约的标记一次追平到 i − 1（与逐小时循环在第 i 小时之前的状态逐位相同）；
            # 中间小时因缺线顺延的挂单照记（挂单集合只在本小时处理时才变）
            _restore_flat_marks(marking_items, dense, _fit_valid_index, prev_event + 1, i - 1)
            if pending and i - prev_event > 1:
                counts["n_deferred"] += int((~dense.valid[np.fromiter(sorted(pending), dtype=np.int64), prev_event + 1 : i]).sum())
            prev_event = i
        flows = [0.0, 0.0, 0.0, 0.0]  # [现金收支, 价格损益, 费用, 成交名义]
        funding_flow = 0.0
        filled_before = len(fill_rows)
        decided = None
        n_decisions_before = counts["n_decisions"]
        # 1) 决策点：缺省每个 decision_hours 小时一次；decision_hours = 24 时每天只在 00:00 UTC 一次（相位重放按固定小时）
        if ((now.hour in phases if phases is not None else now.hour == 0) if rules.decision_hours == 24
                else i % rules.decision_hours == 0 and (phases is None or now.hour in phases)):
            if _fit_valid_index is not None:
                _restore_flat_marks(idle, dense, _fit_valid_index, idle_start, i - 1)
                idle_start = i
            targets: dict[int, tuple[float, str]] = {}
            flat = bool(flat_windows) and inside_windows(i, flat_windows)  # 只读诊断：窗口内的决策点强制空仓
            for j, pos in positions.items():  # 退池：持仓合约不在当月币池 → 目标 0（强制空仓窗口里：全部持仓 → 目标 0）
                if pos.qty != 0.0 or j in pending:
                    if flat:
                        targets[j] = (0.0, EXIT)
                    elif j not in current_set:
                        targets[j] = (0.0, EXIT_POOL)
            equity_dec = cash + _unrealized(positions)
            if decision_hook is not None:  # 阶段二十二 P0-A 只读钩子（缺省 None 时这一行不存在）：决策之前交出账户状态的深拷贝，副本用完即弃
                decision_hook(
                    i, now, BacktestState(positions, pending, cash, tuple(day_equity)).copy(), list(current), dict(targets), equity_dec
                )
            if rules.phase10:  # 阶段十交易映射：净敞口上限 → 组合波动缩放 → 总杠杆上限，目标权重被执行
                decided = len(exposure.decisions) if exposure is not None else None
                gross, row = _phase10_decision(
                    positions, pending, current, lookup, i, now, equity_dec, rules, day_equity, targets, counts, dense, filter_rows,
                    filter_fallback, flat, aux=aux, crash_rows=crash_rows, beta=beta_at(i, now.hour), decision_trace=decision_trace,
                    signal=signal_day(now, rules), exposure=exposure, review_scenarios=scenario_stats,
                    reward_probe=reward_probe, reward_reject=() if reward_reject is None else reward_reject.get(i, ()), weak=weak,
                    regime=None if regime_scale is None else float(regime_scale.multipliers[i]),
                    adv_cap=adv_caps, ema=ema,
                    entry_gate=None if entry_gate is None else entry_gate.get(i), macro_events=macro_rows if entry_gate is not None else None,
                    fit_bases=fit_bases,
                    **({} if selloff_on is None else {"selloff_active": bool(selloff_on[i]), "selloff_rows": selloff_rows, "selloff_ret": float(selloff_returns[i])}),  # 阶段三十二 Track 1B：只读本小时的触发状态（开关关闭时不出现）
                    short_gate=None if short_gate is None else short_gate.get(i),  # 阶段三十三 Track 2B：去均值后的空头目标权重只减不增（缺省 None = 原路径逐位不变）
                    afford=afford,  # 阶段三十四 Track 1A：因果可执行预算守卫（缺省 None = 原路径逐位不变）
                )
                max_target = max(max_target, gross)
                counts["n_decisions"] += 1
                counts["n_orders"] += row[-1]
                trace_rows.append(row)
            else:  # 阶段九原映射（开关全关，逐字节不变）
                if equity_dec > 0.0 and not flat:
                    for j in current:  # 币池内有有效预测的合约才进入状态机
                        hit = lookup.get((i, j))
                        if hit is not None:
                            targets[j] = decide_target(positions[j].w_cur if j in positions else 0.0, hit[0], float(base_weight(hit[1], rules, None if adv_caps is None else adv_caps.get(j))), rules)
                    cap = rules.funding_filter_24h_cap
                    if cap is not None:  # 阶段十一资金费过滤（开关关闭时这一段不存在）：状态机之后、杠杆上限之前
                        candidates = [j for j, (_, kind) in targets.items() if kind in (OPEN, REVERSE)]
                        weights = {j: targets[j][0] for j in candidates}
                        kinds = {j: targets[j][1] for j in candidates}
                        burdens = {j: funding_burden(dense, j, i, 1.0 if weights[j] > 0.0 else -1.0) for j in candidates}
                        changed = funding_filter_decisions(weights, kinds, burdens, cap)
                        for j in candidates:
                            burden, n_missing = burdens[j]
                            if j in changed:
                                filter_rows.append(
                                    (i, dense.symbols[j], BLOCK_OPEN if targets[j][1] == OPEN else DEGRADE_REVERSE,
                                     1 if targets[j][0] > 0.0 else -1, abs(targets[j][0]), abs(targets[j][0]) * equity_dec, burden)
                                )
                                if targets[j][1] == OPEN:  # 尚未成交的开仓指令一并撤销
                                    pending.pop(j, None)
                                targets[j] = (0.0, changed[j])
                            elif n_missing:  # 回看窗口里有缺失的结算费率：沿用原决策不拦截，只计数
                                filter_fallback[0] += 1
                                filter_fallback[1] += int(burden >= cap)
                    blocked, late, fallback, would = pending_entry_blocks(
                        positions, pending, {j: kind for j, (_, kind) in targets.items()}, i, dense, cap
                    )
                    filter_rows.extend(late)
                    filter_fallback[0] += fallback
                    filter_fallback[1] += would
                    for j, kind in blocked.items():  # 顺延至今仍未成交的建腿指令：撤销（stay）或降级为只平旧仓（exit）
                        positions[j].w_cur, targets[j] = 0.0, (0.0, kind)
                        if kind == STAY:
                            pending.pop(j, None)
                weights = {j: pos.w_cur for j, pos in positions.items() if pos.w_cur != 0.0 and j not in targets}
                weights.update({j: w for j, (w, _) in targets.items()})
                scale = leverage_scale(weights, rules.max_gross_leverage)
                if scale < 1.0:  # 触及账户杠杆上限：这次本该「维持」的持仓也要调到缩放后的目标
                    targets.update({j: (w * scale, RESIZE) for j, w in weights.items() if j not in targets})
                max_target = max(max_target, math.fsum(abs(w) for w in weights.values()) * scale)
                counts["n_decisions"] += 1
                for j in sorted(targets):
                    weight, kind = targets[j]
                    weight *= scale
                    pos = positions.setdefault(j, _Pos())
                    pos.w_cur = weight
                    if kind not in (HOLD, STAY):  # 维持 / 保持空仓不发指令，仓位原样不动
                        prior = pending.get(j)
                        repeated = prior is not None and prior.kind == kind and kind == EXIT_POOL
                        pending[j] = _Order(weight * equity_dec, now, weight, kind)  # 同一合约的新指令取代旧指令
                        if not repeated:  # 缺线期间每个决策点重申的同一道退池指令只算一次
                            counts["n_orders"] += 1
                            if kind == EXIT_POOL:
                                counts["n_exit_pool"] += 1
        # 2) 开盘成交：缺线的合约顺延到之后第一根有效 1H open
        if discrete is None:  # 连续数量账本（缺省）：开盘按「目标名义 ÷ 开盘价」一步到位
            equity_now = equity_dec if decided is not None else last_equity  # 返工 08：与离散路径同一决策权益（顺延指令在非决策小时成交时取上一小时末的权益）
            mark = lambda j, hour=i: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price  # noqa: E731
            before = watch.exposure(positions, equity_now, mark) if watch is not None and equity_now > 0.0 else None
            deferred = opened = 0
            for j in sorted(pending):
                if not dense.valid[j, i]:
                    counts["n_deferred"] += 1
                    deferred += 1
                    continue
                order = pending.pop(j)
                price = float(dense.open[j, i])
                target_qty = order.target_notional / price  # 全平的目标名义为 0 → 目标数量精确为 0
                notional = (target_qty - positions[j].qty) * price
                if abs(notional) > 1e-12:  # 目标与现状无差的指令不产生成交
                    if watch is not None and ex.split_order(positions[j].qty, target_qty)[1] != 0.0:
                        opened += 1  # 这一笔带新增风险（与离散路径 opened 同一口径）
                    book(positions[j], j, order.kind, price, target_qty, cost.fee_one_way, "open", order.weight, flows)
                    counts["n_fills"] += 1
            if watch is not None:  # 阶段二十二-FIX 返工 08：本小时全部成交之后、资金费结算与盯市之前（与离散路径同一时点）
                watch.observe_hour(i, now, positions, equity_now, mark, opened=opened, deferred=deferred, before=before)
        else:  # 阶段二十二 P0-B：离散数量成交（最小名义 / 步长 / 保证金 / 成交之后复核）接管这一步；缺线的指令照旧顺延
            ready = [(j, pending[j]) for j in sorted(pending) if dense.valid[j, i]]
            counts["n_deferred"] += len(pending) - len(ready)
            for j, _ in ready:
                del pending[j]
            filled = len(fill_rows)
            hour = i
            terms_of = None
            if maker_fill_hook is not None:  # 阶段三十三 Track 1B：联合层的触价撮合模型（bar_touch_fallback）——离散引擎按同一撮合价与费率成交
                terms_of = lambda j, side, hour=hour: maker_fill_hook(dense.symbols[j], side, hour, float(dense.open[j, hour]), cost.fee_one_way, cost.taker_one_way)
            discrete.fill_hour(  # 顺延指令在非决策小时成交时，复核用的权益取上一小时末的权益
                hour, now, ready, positions, equity_dec if decided is not None else last_equity, cost.fee_one_way,
                symbol_of=lambda j: dense.symbols[j], open_of=lambda j, hour=hour: float(dense.open[j, hour]),
                mark_of=lambda j, hour=hour: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price,
                validation_price=lambda j, hour=hour: validation_close(j, hour), book=book, flows=flows,
                frozen=len(pending) - len(ready),  # 这一小时因缺线顺延的指令腿数（事后敞口观测的原因登记）
                terms_of=terms_of,
            )
            counts["n_fills"] += len(fill_rows) - filled
        if exposure is not None and decided is not None:  # 阶段十八 P0：真实成交后组合——同一小时开盘成交之后，按开盘价（缺线的沿用最后有效价）、同一决策权益
            opened = {
                j: (float(dense.open[j, i]) if dense.valid[j, i] else pos.last_price)
                for j, pos in positions.items() if pos.qty != 0.0
            }
            post_equity = cash + flows[0] + math.fsum(pos.qty * (opened[j] - pos.avg_cost) for j, pos in positions.items() if pos.qty != 0.0)
            post = {j: positions[j].qty * price / post_equity for j, price in opened.items()} if post_equity > 0.0 else {}
            exposure.decisions[decided].update(
                post_net=math.fsum(post.values()), post_gross=math.fsum(abs(value) for value in post.values()), post_equity=post_equity,
                n_filled=len(fill_rows) - filled_before,
            )
        if _fit_valid_index is not None and i == idle_start:
            marking = {j: pos for j, pos in positions.items() if pos.qty != 0.0 or j in pending}
            idle = [(j, pos) for j, pos in positions.items() if j not in marking]
            marking_items = list(marking.items())  # 阶段三十一-B C2：事件小时追平用的快照（同一批对象，顺序不变）
        # 3) 资金费结算：结算小时结束时仍持仓的合约（结算小时 K 线无效则没有结算）
        for j, pos in marking.items():
            rate = dense.funding_rate[j, i]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(dense.close[j, i]) * float(rate)
                pos.funding += pnl
                funding_flow += pnl
                flows[0] += pnl
        # 4) 盯市与缺线保护
        for j, pos in list(marking.items()):
            if dense.valid[j, i]:
                pos.last_price = float(dense.close[j, i])
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= rules.stale_hours and (pos.qty != 0.0 or j in pending):
                if pos.qty != 0.0:  # 按最后有效 close 强平并计 Taker 费用，留在真实账本里
                    book(pos, j, STALE_CLOSE, pos.last_price, 0.0, cost.taker_one_way, "last_close", 0.0, flows)
                    if discrete is not None:  # 阶段二十二 P0-B：缺线强平不经过离散引擎，成交标记记 (NaN, None) 与成交明细逐行对齐
                        discrete.notes.append((math.nan, None))
                    counts["n_stale_closes"] += 1
                pending.pop(j, None)  # 缺线超过 stale_hours 的未成交指令作废
                pos.w_cur = 0.0
        # 5) 记一行账本
        cash += flows[0]
        unrealized = _unrealized(marking)
        equity = cash + unrealized
        last_equity = equity  # 阶段二十二 P0-B：下一小时顺延指令成交时复核用的权益（缺省路径上只是多一次赋值，不改任何数值）
        gross = math.fsum(abs(pos.qty) * pos.last_price for pos in marking.values() if pos.qty != 0.0)
        if equity > 0.0:
            max_mtm = max(max_mtm, gross / equity)
        counts_row = (sum(1 for p in marking.values() if p.qty > 0.0), sum(1 for p in marking.values() if p.qty < 0.0))
        if lazy:  # 阶段三十一-B C2：稀疏账本只在事件小时记行（其余小时的流量恰为 0.0、权益类列留 NaN）
            train_ledger.row(i - start_index, (equity, cash, unrealized, gross, *counts_row, flows[1], funding_flow, flows[2], flows[3]))
        else:
            rows.append((now, equity, cash, unrealized, gross, *counts_row, flows[1], funding_flow, flows[2], flows[3]))
        if now.hour == 23:
            day_equity.append(equity)  # 该自然日 23:00 的权益已闭合，之后的决策点才可以用它
        if exposure_trace is not None:  # 阶段十八 P0：小时末盯市组合与逐小时敞口
            held = {j: pos.qty * pos.last_price for j, pos in positions.items() if pos.qty != 0.0}
            net_w = math.fsum(held.values()) / equity if equity > 0.0 else 0.0
            gross_w = math.fsum(abs(value) for value in held.values()) / equity if equity > 0.0 else 0.0
            exposure_trace.hours.append((i, net_w, gross_w, sum(1 for j in held if not dense.valid[j, i])))
            if decided is not None:
                exposure_trace.decisions[decided].update(mtm_net=net_w, mtm_gross=gross_w, mtm_equity=equity)
        if lazy and i < end_index and (counts["n_decisions"] != n_decisions_before or len(fill_rows) > filled_before):
            events = _train_events(dense, positions, pending, i + 1, end_index, phases, rules, static_events)  # 持仓 / 挂单集合变了：之后的事件小时重算
    if _fit_valid_index is not None:
        _restore_flat_marks(idle, dense, _fit_valid_index, idle_start, dense.hour_index(end))
    # 阶段三十一-B C2：训练内快速路径用稀疏账本（_TrainLedger，训练项只经 chunk_cost 读）；评估路径照常构造逐小时 DataFrame
    ledger = train_ledger if lazy else pl.DataFrame(rows, schema=LEDGER_SCHEMA, orient="row")
    equity = ledger["equity"].to_numpy()
    symbol_rows = [
        (
            dense.symbols[j], pos.realized, pos.funding, pos.fees,
            pos.qty * (pos.last_price - pos.avg_cost) if pos.qty != 0.0 else 0.0,
        )
        for j, pos in sorted(positions.items())
        if pos.qty != 0.0 or pos.realized or pos.funding or pos.fees  # 有过成交、资金费或期末仍持仓的合约
    ]
    # 阶段三十一-B：训练内快速路径不建逐合约汇总表、映射追踪表与账本级复核汇总（训练项都不读；评估路径原样构造）
    symbols = None if _fit_valid_index is not None else pl.DataFrame(
        [(symbol, a, b, c, d, a + b - c + d) for symbol, a, b, c, d in symbol_rows], schema=SYMBOL_SCHEMA, orient="row"
    )
    pnl = {
        "sum_price_pnl": math.fsum(ledger["price_pnl"]), "sum_funding": math.fsum(ledger["funding_pnl"]),
        "sum_fees": math.fsum(ledger["fees"]), "unrealized_end": _unrealized(positions),
    }
    pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
    counts["n_open_end"] = sum(1 for pos in positions.values() if pos.qty != 0.0)
    funding_filter = None  # 阶段十一资金费过滤：开关关闭时没有这个键，逐笔事件与计数只在这里开启时才产生
    if rules.funding_filter_24h_cap is not None:
        events = pl.DataFrame(filter_rows, schema=FILTER_SCHEMA, orient="row")
        funding_filter = {
            "cap": rules.funding_filter_24h_cap, "window_hours": FUNDING_FILTER_HOURS, "events": events,
            "counts": {
                "n_blocked_open": int((events["action"] == BLOCK_OPEN).sum()) if events.height else 0,
                "n_degraded_reverse": int((events["action"] == DEGRADE_REVERSE).sum()) if events.height else 0,
                "n_missing_fallback": filter_fallback[0], "n_missing_would_block": filter_fallback[1],
                "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
            },
        }
    crash_guard = None  # 阶段十三-A 崩盘防线：开关关闭时没有这个键，逐笔事件与计数只在这里开启时才产生
    if rules.crash_guard is not None:
        events = pl.DataFrame(crash_rows, schema=CRASH_SCHEMA, orient="row")
        crash_guard = {
            "thresholds": dataclasses.asdict(rules.crash_guard), "window_hours": CRASH_GUARD_HOURS, "events": events,
            "counts": {
                "n_block_open": int((events["action"] == BLOCK_OPEN).sum()) if events.height else 0,
                "n_degrade_reverse": int((events["action"] == DEGRADE_REVERSE).sum()) if events.height else 0,
                "n_cancel_pending": int((events["action"] == CANCEL_PENDING).sum()) if events.height else 0,
                "n_hit_drop": int(events["hit_drop"].sum()) if events.height else 0,
                "n_hit_drawdown": int(events["hit_drawdown"].sum()) if events.height else 0,
                "n_hit_depeg": int(events["hit_depeg"].sum()) if events.height else 0,
                "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
            },
        }
    review = None
    if rules.order_risk_review and exposure is not None:  # 阶段十八 P0：订单复核的账本级汇总（开关关闭时没有这个键）
        cap, limit, tol = rules.net_exposure_cap, rules.max_gross_leverage, REVIEW_TOL
        over = lambda net, gross: ((cap is not None and abs(net) > cap + tol) or gross > limit + tol)  # noqa: E731
        reduced = [row for row in fill_rows if row[2] == RISK_REDUCE]
        review = {
            "rule": ORDER_REVIEW_CONSERVATIVE_RULE if rules.order_review_conservative else ORDER_REVIEW_RULE,
            "net_cap": cap, "gross_cap": limit, "tol": tol, "n_decisions": len(exposure.decisions),
            "n_pre_breach": sum(1 for row in exposure.decisions if over(row["pre_net"], row["pre_gross"])),
            "n_eff_breach": sum(1 for row in exposure.decisions if over(row["eff_net"], row["eff_gross"])),
            "n_infeasible": int(counts.get("n_review_frozen", 0)),
            "max_pre_net": max((abs(row["pre_net"]) for row in exposure.decisions), default=0.0),
            "max_pre_gross": max((row["pre_gross"] for row in exposure.decisions), default=0.0),
            "max_eff_net": max((abs(row["eff_net"]) for row in exposure.decisions), default=0.0),
            "max_eff_gross": max((row["eff_gross"] for row in exposure.decisions), default=0.0),
            **{key: int(counts.get(key, 0)) for key in ("n_review_compressed", "n_review_cut", "n_review_forced", "n_risk_reduce")},
            "risk_reduce_fills": len(reduced), "risk_reduce_notional": math.fsum(abs(row[5]) for row in reduced),
            "risk_reduce_fees": math.fsum(row[7] for row in reduced),
            **({"conservative": True, "scenarios": scenario_audit(
                exposure.frames()["contracts"].to_dicts(), net_cap=cap, gross_cap=limit, tol=tol)}
               if rules.order_review_conservative and exposure.decisions else {}),
        }
    calendar = None
    weak_filter = None
    if weak is not None:  # 阶段二十：弱信号滤网的登记（开关关闭时没有这个键）
        events = pl.DataFrame(weak.events, schema=WEAK_FILTER_SCHEMA, orient="row")
        weak_filter = {
            "quantile": rules.weak_entry_filter_quantile, "lookback_days": rules.weak_entry_filter_lookback_days, "rule": WEAK_ENTRY_FILTER_RULE,
            "events": events,
            "counts": {
                **weak.counts, "n_rejected": events.height,
                "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
            },
        }
    macro_gate = None
    if entry_gate is not None:  # 阶段二十八 Track 1：大周期方向门控的登记（开关关闭时没有这个键）
        events = pl.DataFrame(macro_rows, schema=MACRO_GATE_SCHEMA, orient="row")
        macro_gate = {
            "min_z": rules.macro_gate_min_z, "rule": MACRO_GATE_RULE, "events": events,
            "counts": {
                "n_macro_stay": int((events["action"] == MACRO_STAY).sum()) if events.height else 0,
                "n_macro_exit": int((events["action"] == MACRO_EXIT).sum()) if events.height else 0,
                "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
            },
        }
    if rules.decision_stride_days > 1:  # 阶段十八：主动调仓日历的登记（开关关闭时没有这个键）
        calendar = {
            "stride_days": rules.decision_stride_days, "day_phase": rules.decision_day_phase, "anchor": REBALANCE_ANCHOR.isoformat(),
            "n_decisions": int(counts["n_decisions"]), "n_skipped_decisions": int(counts.get("n_skipped_decisions", 0)),
        }
    fills = pl.DataFrame(fill_rows, schema=FILL_SCHEMA, orient="row")
    if discrete is not None:  # 阶段二十二 P0-B：逐笔成交另带请求数量与执行标记（开关关闭时成交明细的列逐字节不变）
        if len(discrete.notes) != fills.height:
            raise AssertionError("离散成交引擎的执行标记与成交明细没有逐行对齐")
        fills = fills.with_columns(
            pl.Series("req_qty", [note[0] for note in discrete.notes], dtype=pl.Float64),
            pl.Series("exec_note", [note[1] for note in discrete.notes], dtype=pl.String),
        )
    execution = None if discrete is None else {  # 开关关闭时没有这个键
        "min_notional": rules.min_notional, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate,
        "reduce_exempt": rules.reduce_exempt, "min_notional_strict": rules.min_notional_strict,
        "events": pl.DataFrame(discrete.events, schema=EXECUTION_EVENT_SCHEMA, orient="row"), "counts": {key: float(value) for key, value in discrete.counts.items()},
        "watch": ex.watch_frame(discrete.watch),  # 阶段二十二-FIX 返工 08：结算之后仍超限的小时
        **({"exchange_filter_profile": rules.exchange_filter_profile, "by_symbol": discrete.symbol_stats()} if rules.exchange_filter_profile is not None else {}),
    }
    return BacktestResult(
        start=start, end=end, cost=cost, rules=rules, ledger=ledger, fills=fills,
        symbols=symbols, equity=equity, timestamps=ledger["timestamp"], counts=dict(counts), pnl=pnl,
        identity_error=abs(float(equity[-1]) - rules.initial_equity - pnl["net"]), max_target_leverage=max_target,
        max_mtm_leverage=max_mtm,
        trace=pl.DataFrame(trace_rows, schema=TRACE_SCHEMA, orient="row") if rules.phase10 and _fit_valid_index is None else None,
        funding_filter=funding_filter,
        crash_guard=crash_guard,
        decision_trace=None if decision_trace is None else pl.DataFrame(decision_trace, schema=DECISION_TRACE_SCHEMA, orient="row"),
        no_reversal=None if not rules.no_reversal else {
            "n_exit_flip": int((pl.DataFrame(fill_rows, schema=FILL_SCHEMA, orient="row")["kind"] == EXIT_FLIP).sum()), "rule": NO_REVERSAL_RULE,
        },
        state=None if not return_state else BacktestState(positions, pending, cash, tuple(day_equity), None if ema is None else ema.snapshot()),
        exposure=exposure, review=review, calendar=calendar, weak_filter=weak_filter, execution=execution, macro_gate=macro_gate,
        watch_rows=None if watch is None or discrete is not None else list(watch.watch),  # 阶段二十二-FIX 返工 08（开关关闭时两项都是 None）
        watch_coverage=None if watch is None or not rules.execution_watch else dict(watch.coverage),
        selloff=None if selloff_on is None else {  # 阶段三十二 Track 1B：因果暴跌防线的登记（开关关闭时没有这个键）
            "fraction": rules.selloff_open_fraction, "thresh": rules.selloff_btc_7d_thresh, "window_hours": SELLOFF_WINDOW_HOURS, "rule": SELLOFF_RULE,
            "n_active_hours": int(selloff_on.sum()),
            "events": pl.DataFrame(selloff_rows, schema=SELLOFF_SCHEMA, orient="row"),
            "counts": {key: int(counts.get(key, 0)) for key in (SELLOFF_BLOCKED_COUNT, SELLOFF_SCALED_COUNT)},
        },
        affordability=None if afford is None else {  # 阶段三十四 Track 1A：因果可执行预算守卫的登记（开关关闭时没有这个键）
            **afford.summary(), "events": pl.DataFrame(afford.events, schema=AFFORD_EVENT_SCHEMA, orient="row"),
        },
    )


def fill_quantities(fills: pl.DataFrame, *, initial: Mapping[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """逐合约还原一份成交明细（:data:`FILL_SCHEMA`，逐行按时间先后）里每一笔成交前后的持仓数量 ``(before, after)``，口径与
    :func:`_apply_fill` 一致：数量直接取成交后的目标数量、不累加增量——全平（``kind`` 属于平仓类、目标名义为 0）之后精确归零，不留
    浮点残渣（按增量累加会在平仓后留下 1e-17 量级的残渣，把下一笔开仓误判成反手）；其余成交 ``after = before + qty_delta``。
    开仓类成交要求 ``before`` 恰为 0、平仓类成交要求 ``qty_delta = −before``，对不上即报错。阶段十六的换手归因用，只读。
    ``initial``（阶段十六的分块回放）给出这份明细起点时各合约已有的数量，缺省 None = 全部从空仓起。

    对账容差（阶段二十）：按增量累加的浮点误差尺度是这条明细里该合约**累计成交数量之和**（带入数量 + Σ |qty_delta|），不是当前持仓的
    大小——保守订单复核会把反手的新腿压到接近 0，一笔大反手之后只剩很小的仓位，累加大数量时留下的 1e-15 量级绝对误差相对这个小仓位
    会超过 1e-12；回测器自己的持仓是逐笔直接赋成目标数量、没有这项累加误差。容差 = 1e-12 × 累计尺度（n 笔成交的累加误差上界是
    n × 2.2e-16 × 累计尺度，几千笔之内都在容差里）；真正的数量不符（漏一笔、错一个数量级）仍会报错。"""
    if fills.height == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    before, after = np.zeros(fills.height), np.zeros(fills.height)
    deltas = fills["qty_delta"].to_numpy().astype(float)
    held: dict[str, float] = dict(initial or {})
    scale: dict[str, float] = {symbol: abs(qty) for symbol, qty in held.items()}  # 阶段二十：每个合约累计成交数量之和（对账容差的尺度）
    for k, (symbol, kind, delta) in enumerate(zip(fills["symbol"].to_list(), fills["kind"].to_list(), deltas, strict=True)):
        prior = held.get(symbol, 0.0)
        raw = 0.0 if kind in EXIT_KINDS else prior + delta
        after[k] = 0.0 if abs(raw) <= QTY_TOLERANCE else raw  # 阶段三十三：只减仓离零取整把持仓一次平掉时，按增量回放只剩 ulp 残渣，与 position_episodes 同口径精确归零（引擎内部持仓已是 0）
        before[k] = prior
        if kind == OPEN and prior != 0.0:
            raise ValueError(f"成交明细第 {k} 行（{symbol} {kind}）从空仓建仓却读到已有持仓：before={prior!r} delta={delta!r}")
        scale[symbol] = scale.get(symbol, 0.0) + abs(delta)
        if abs(after[k] - prior - delta) > 1e-12 * scale[symbol] + QTY_TOLERANCE:
            raise ValueError(f"成交明细第 {k} 行（{symbol} {kind}）与持仓数量对不上：before={prior!r} delta={delta!r} after={after[k]!r}")
        held[symbol] = after[k]
    return before, after


def fill_realized_pnl(fills: pl.DataFrame, *, initial: Mapping[str, float] | None = None) -> np.ndarray:
    """一份成交明细（:data:`FILL_SCHEMA`，逐行按时间先后）里每一笔成交了结的已实现价格损益：逐合约按 :func:`_apply_fill` 的
    平均成本口径重放（与账本的 ``price_pnl`` 同一算式；合计等于 ``Σ price_pnl``）。阶段十六的换手归因用，只读。"""
    if fills.height == 0:
        return np.array([], dtype=np.float64)
    out = np.zeros(fills.height, dtype=np.float64)
    _, after = fill_quantities(fills, initial=initial)
    start: dict[str, float] = dict(initial or {})
    held: dict[str, _Pos] = {}
    for k, (symbol, target, price) in enumerate(zip(fills["symbol"].to_list(), after, fills["price"].to_numpy(), strict=True)):
        pos = held.setdefault(symbol, _Pos())
        if symbol in start:  # 分块回放：这一块起点时已持有的数量，按回测器的口径需要平均成本才能算了结损益，这里只保证数量连续
            pos.qty, pos.avg_cost = start.pop(symbol), float(price)
        out[k] = _apply_fill(pos, float(price), float(target))
    return out

# --------------------------------------------------------------------------------------
# 绩效、分年度、集中度与冲击日诊断
# --------------------------------------------------------------------------------------
PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate",
    "worst_month", "worst_quarter", "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
)
_NO_BTC: dict[str, Any] = {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}


def daily_equity(timestamps: pl.Series, equity: np.ndarray) -> tuple[list[date], np.ndarray]:
    """日权益：每个 UTC 自然日最后一个小时的权益（UTC 每日 23:00）。返回 ``(日期, 权益)``。"""
    values = np.asarray(equity, dtype=float)
    if values.size == 0:
        return [], values
    days = timestamps.dt.date().to_list()
    is_last = np.append(np.array(days[:-1], dtype=object) != np.array(days[1:], dtype=object), True)
    return [day for day, last in zip(days, is_last, strict=True) if last], values[is_last]


def daily_returns(daily: np.ndarray, *, initial_equity: float) -> np.ndarray:
    """日简单收益 ``r_d = E_d / E_{d-1} - 1``（首日的前值取初始权益）。"""
    values = np.asarray(daily, dtype=float)
    return values / np.concatenate(([initial_equity], values[:-1])) - 1.0 if values.size else values


def sharpe_of(returns: np.ndarray, periods_per_year: float = 365.0) -> float:
    """净夏普（日线 365 天年化，锁定裁判层 :func:`src.judge.metrics.performance_metrics`）。"""
    return float(mt.performance_metrics(np.asarray(returns, dtype=float), periods_per_year)["sharpe"])


def btc_daily_returns(dense: DensePanel, symbol: str, start: datetime, end: datetime) -> dict[date, float]:
    """参照合约的日收益：每个 UTC 自然日最后一根有效 1H K 线的 ``close`` 对前一日；首日的前值取 ``start`` 前一天的日收盘。"""
    j = dense.index_of(symbol)
    valid_close = np.where(dense.valid[j], dense.close[j], np.nan)
    first = dense.hour_index(start) - 24
    closes: dict[int, float] = {}
    for day in range((dense.hour_index(end) - first) // 24 + 1):
        window = valid_close[first + 24 * day : first + 24 * (day + 1)]
        finite = window[np.isfinite(window)]
        if finite.size:
            closes[day] = float(finite[-1])
    origin = (start - timedelta(days=1)).date()
    return {
        (origin + timedelta(days=day)): closes[day] / closes[day - 1] - 1.0
        for day in sorted(closes) if day >= 1 and (origin + timedelta(days=day)) >= start.date()
    }


def _btc_exposure(returns: np.ndarray, btc: np.ndarray) -> dict[str, Any]:
    x, y = np.asarray(btc, dtype=float), np.asarray(returns, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2:
        return {**_NO_BTC, "n_btc_days": int(x.size)}
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return {
        "realized_btc_beta": sxy / sxx if sxx > 0 else None,
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None,
        "n_btc_days": int(x.size),
    }


def performance(
    dates: list[date], daily: np.ndarray, *, hourly_equity: np.ndarray, btc_ret: dict[date, float], initial_equity: float,
    periods_per_year: int,
) -> dict[str, Any]:
    """日权益序列上的绩效指标（年化 / 夏普 / 回撤走锁定裁判层；小时级最大回撤另按逐小时权益、含初始权益点）。"""
    values = np.asarray(daily, dtype=float)
    if values.size == 0:
        return dict.fromkeys(PERFORMANCE_KEYS)
    returns = daily_returns(values, initial_equity=initial_equity)
    base = mt.performance_metrics(returns, periods_per_year)
    frame = pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date), "ret": returns}).with_columns(
        pl.col("date").dt.year().alias("y"), pl.col("date").dt.month().alias("m"), pl.col("date").dt.quarter().alias("q")
    )
    compound = (pl.col("ret") + 1.0).product() - 1.0
    worst_month = frame.group_by("y", "m").agg(compound.alias("value"))["value"].min()
    worst_quarter = frame.group_by("y", "q").agg(compound.alias("value"))["value"].min()
    exposure = _btc_exposure(returns, np.array([btc_ret.get(day, np.nan) for day in dates], dtype=float))
    return {
        "n_days": int(values.size), "total_return": float(values[-1] / initial_equity - 1.0),
        **{key: base[key] for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")},
        "max_drawdown_hourly": mt.max_drawdown(np.concatenate(([initial_equity], np.asarray(hourly_equity, dtype=float)))),
        "worst_month": float(worst_month), "worst_quarter": float(worst_quarter), **exposure,
    }


def _period_label(first: date, last: date) -> str:
    """区间标签：完整自然年 → ``2024``；否则 ``2023-12``、``2026-01~11``。"""
    if first == date(first.year, 1, 1) and last == date(first.year, 12, 31):
        return str(first.year)
    head, tail = f"{first.year}-{first.month:02d}", f"{last.month:02d}"
    return head if first.month == last.month else f"{head}~{tail}"


def yearly_multiples(dates: list[date], daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    if not dates:
        return []
    rows: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for year in sorted({day.year for day in dates}):
        picked = [k for k, day in enumerate(dates) if day.year == year]
        end_equity = float(daily[picked[-1]])
        rows.append(
            {"year": year, "period": _period_label(dates[picked[0]], dates[picked[-1]]), "n_days": len(picked),
             "nav": end_equity / start_equity, "start_date": dates[picked[0]].isoformat(), "end_date": dates[picked[-1]].isoformat()}
        )
        start_equity = end_equity
    return rows


def concentration(symbols: pl.DataFrame) -> dict[str, Any]:
    """逐币种净损益的集中度：Top-1 / Top-3 贡献币种占全部净损益与占盈利币种净损益合计的比例（分母不为正时记 None）。"""
    if symbols.height == 0:
        return {"n_symbols": 0, "sum_net_pnl": 0.0, "top1": None, "top3": None}
    ranked = symbols.sort(["net_pnl", "symbol"], descending=[True, False])
    total, positive = float(ranked["net_pnl"].sum()), float(ranked.filter(pl.col("net_pnl") > 0)["net_pnl"].sum())

    def block(rows: pl.DataFrame) -> dict[str, Any]:
        amount = float(rows["net_pnl"].sum())
        return {
            "symbols": rows["symbol"].to_list(), "net_pnl": amount,
            "share_of_net": amount / total if total > 0 else None, "share_of_positive": amount / positive if positive > 0 else None,
        }

    return {
        "n_symbols": int(ranked.height), "sum_net_pnl": total, "top1": block(ranked.head(1)), "top3": block(ranked.head(3)),
        "top_symbols": ranked.head(5).to_dicts(),
    }


def shock_days(
    dates: list[date], returns: np.ndarray, *, top_quantile: float = 0.05, leave: int = 2
) -> dict[str, Any]:
    """24H 冲击日聚类：剔除最赚钱的 ``leave`` 个冲击后的剩余净夏普。

    * **冲击日** = 日净收益落在全样本最高的 ``top_quantile``（缺省 5%）之内的日子（含边界）；
    * **冲击** = 冲击日里按 24H 相邻（自然日连续）聚成的一簇，按簇内复利收益从高到低排序；
    * 剔除前 ``leave`` 个冲击的全部日子，在剩余日子的日收益上重算净夏普（365 天年化）；
    * 另给一个不依赖分位阈值的朴素口径 ``leave_best_days_sharpe``：直接剔除单日收益最高的 ``leave`` 天。
    """
    values = np.asarray(returns, dtype=float)
    if values.size == 0:
        return {"threshold_return": None, "n_shocks": 0, "shocks": [], "leave_sharpe": None, "leave_n_days": 0,
                "leave_best_days_sharpe": None, "best_days": []}
    threshold = float(np.quantile(values, 1.0 - top_quantile))
    clusters: list[list[int]] = []
    for k in np.flatnonzero(values >= threshold):  # 下标升序：与前一个冲击日相邻（相差不超过 24h）就归入同一簇
        if clusters and (dates[int(k)] - dates[clusters[-1][-1]]).days <= 1:
            clusters[-1].append(int(k))
        else:
            clusters.append([int(k)])

    def gain(cluster: list[int]) -> float:
        return float(np.prod(1.0 + values[cluster]) - 1.0)

    ranked = sorted(clusters, key=lambda cluster: -gain(cluster))
    removed = {k for cluster in ranked[:leave] for k in cluster}
    best = [int(k) for k in np.argsort(-values, kind="stable")[:leave]]

    def left(excluded: set[int]) -> float | None:
        kept = [k for k in range(values.size) if k not in excluded]
        return sharpe_of(values[kept]) if kept else None

    return {
        "threshold_return": threshold, "n_shocks": len(ranked),
        "shocks": [
            {"start": dates[c[0]].isoformat(), "end": dates[c[-1]].isoformat(), "n_days": len(c), "return": gain(c)}
            for c in ranked[:5]
        ],
        "leave_sharpe": left(removed), "leave_n_days": values.size - len(removed),
        "leave_best_days_sharpe": left(set(best)),
        "best_days": [{"date": dates[k].isoformat(), "return": float(values[k])} for k in sorted(best)],
    }


# --------------------------------------------------------------------------------------
# 一次重放的完整评价
# --------------------------------------------------------------------------------------
def evaluate(
    result: BacktestResult, *, btc_ret: dict[date, float], shock_top_quantile: float = 0.05, with_series: bool = False
) -> dict[str, Any]:
    """一条账本的绩效、分年度净值倍数、换手、损益拆解、集中度与冲击日诊断。``with_series`` 时另带日收益序列。"""
    dates, daily = daily_equity(result.timestamps, result.equity)
    periods_per_year = result.rules.periods_per_year
    returns = daily_returns(daily, initial_equity=result.rules.initial_equity)
    traded, n_days = math.fsum(result.ledger["traded"]), len(dates)
    out: dict[str, Any] = {
        "metrics": performance(
            dates, daily, hourly_equity=result.equity, btc_ret=btc_ret, initial_equity=result.rules.initial_equity,
            periods_per_year=periods_per_year,
        ),
        "pnl": dict(result.pnl),
        "yearly": yearly_multiples(dates, daily, initial_equity=result.rules.initial_equity),
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": traded / (n_days / 30.4375) if n_days else None,
            "daily_one_way_turnover": traded / n_days if n_days else None,
        },
        "concentration": concentration(result.symbols),
        "shock": shock_days(dates, returns, top_quantile=shock_top_quantile),
        "counts": dict(result.counts), "identity_error": result.identity_error,
        "max_target_leverage": result.max_target_leverage, "max_mtm_leverage": result.max_mtm_leverage,
        "sum_price_pnl": result.pnl["sum_price_pnl"], "sum_funding": result.pnl["sum_funding"], "sum_fees": result.pnl["sum_fees"],
    }
    if result.rules.phase22c:  # 阶段二十二 P0-C：D 的比例 / B 的分子策略统计（开关关闭时没有这个键）
        out["phase22c"] = {
            **({"resize_fraction": result.rules.resize_fraction} if result.rules.resize_fraction is not None else {}),
            **({"phase_budget": {"phases": [int(hour) for hour in result.rules.phase_budget], **(result.budget or {})}}
               if result.rules.phase_budget is not None else {}),
        }
    if result.rules.phase30:  # 阶段三十 Track 1：慢入快出的开关登记与指令计数（开关关闭时没有这个键）
        out["phase30_exec"] = {
            **({"open_fraction": result.rules.open_fraction} if result.rules.open_fraction is not None else {}),
            **({"resize_reduce_fraction": result.rules.resize_reduce_fraction} if result.rules.resize_reduce_fraction is not None else {}),
            "n_resize_add": int(result.counts.get(RESIZE_ADD_COUNT, 0)), "n_resize_reduce": int(result.counts.get(RESIZE_REDUCE_COUNT, 0)),
            "rule": ASYMMETRIC_EXEC_RULE,
        }
    if result.trace is not None:  # 阶段十映射：组合波动缩放的分布与约束后的净敞口
        scaled = result.trace["s_vol"].to_numpy()
        out["vol_scale"] = {
            "n_decisions": int(result.trace.height), "n_scaled": int((scaled < 1.0).sum()), "min": float(scaled.min()),
            "median": float(np.median(scaled)), "mean": float(scaled.mean()),
        }
        if result.rules.net_exposure_cap is not None:
            out["max_net_exposure"] = float(np.abs(result.trace["net_after"].to_numpy()).max(initial=0.0))
    if result.funding_filter is not None:  # 阶段十一：资金费过滤的触发计数（逐笔事件表另存 outputs/，不进汇总）
        out["funding_filter"] = {
            "cap": result.funding_filter["cap"], "window_hours": result.funding_filter["window_hours"], **result.funding_filter["counts"],
        }
    if result.no_reversal is not None:  # 阶段十六：不反手对照这一条账本里反手转平仓的次数（开关关闭时没有这个键）
        out["no_reversal"] = dict(result.no_reversal)
    if result.review is not None:  # 阶段十八 P0：订单复核的账本级汇总（开关关闭时没有这个键）
        out["order_review"] = dict(result.review)
    if result.calendar is not None:  # 阶段十八：主动调仓日历的登记（decision_stride_days > 1）
        out["rebalance_calendar"] = dict(result.calendar)
    if result.weak_filter is not None:  # 阶段二十：弱信号滤网的触发计数（逐笔事件表另存 outputs/，不进汇总；开关关闭时没有这个键）
        out["weak_entry_filter"] = {
            "quantile": result.weak_filter["quantile"], "lookback_days": result.weak_filter["lookback_days"], **result.weak_filter["counts"],
        }
    if result.macro_gate is not None:  # 阶段二十八 Track 1：大周期方向门控的触发计数（逐笔事件表另存 outputs/，不进汇总；开关关闭时没有这个键）
        out["macro_gate"] = {"min_z": result.macro_gate["min_z"], **result.macro_gate["counts"]}
    if result.selloff is not None:  # 阶段三十二 Track 1B：因果暴跌防线的触发计数（逐笔事件表另存，不进汇总；开关关闭时没有这个键）
        out["selloff"] = {key: result.selloff[key] for key in ("fraction", "thresh", "window_hours", "n_active_hours")} | result.selloff["counts"]
    if result.affordability is not None:  # 阶段三十四 Track 1A：因果可执行预算守卫的统计块 affordability_guard（逐笔事件表另存，不进汇总；开关关闭时没有这个键）
        out["affordability_guard"] = {key: value for key, value in result.affordability.items() if key != "events"}
    if result.execution is not None:  # 阶段二十二 P0-B：离散数量成交的计数（逐笔事件表另存 outputs/，不进汇总；开关关闭时没有这个键）
        out["execution"] = {key: value for key, value in result.execution.items() if key not in ("events", "counts", "watch", "by_symbol")} | result.execution["counts"]
        if result.execution.get("by_symbol") is not None:  # 阶段三十三 Track 1B：逐币过滤统计（只在逐币档案打开时出现）
            out["execution"]["by_symbol"] = result.execution["by_symbol"]
    if result.watch_coverage is not None:  # 阶段二十二-FIX 返工 08：事后敞口观测的覆盖（trading.execution_watch 打开时才有）
        out["execution_watch_coverage"] = dict(result.watch_coverage)
    if with_series:
        out["daily_dates"] = [day.isoformat() for day in dates]
        out["daily_returns"] = returns.tolist()
    return out


def exchange_filters(profile: str | None) -> dict[str, Any] | None:
    """阶段三十三 Track 1B：逐币交易所过滤器档案 → 合约 → SymbolFilter 的只读映射（None = 关闭，逐字节不变）。"""
    if profile is None:
        return None
    from . import exchange_filters as xf

    return dict(xf.PROFILES[xf.check_profile(profile)])


def exchange_filter_default(profile: str | None) -> tuple[float, float | None] | None:
    """逐币档案里未列名合约的默认 ``(min_notional, qty_step)``（None = 关闭）。"""
    if profile is None:
        return None
    from . import exchange_filters as xf

    item = xf.PROFILE_DEFAULTS[xf.check_profile(profile)]
    return float(item.min_notional), None if item.qty_step is None else float(item.qty_step)


def replay(
    dense: DensePanel, pools: dict[datetime, list[str]], preds: Predictions, rules: TradingRules, levels: dict[str, CostSpec], *,
    base_tag: str, start: datetime, end: datetime, btc_ret: dict[date, float], phases: tuple[int, ...] = PHASE_HOURS,
    shock_top_quantile: float = 0.05, aux: AuxPanel | None = None,
    calibration_betas: Mapping[tuple[int, int], float] | None = None, folds: Sequence[Any] | None = None,
    regime_scale: RegimeScale | None = None, entry_gate: Mapping[int, Mapping[int, float]] | None = None,
    selloff_returns: np.ndarray | None = None,
    maker_fill_hook: Callable[[str, int, int, float, float, float], tuple[float, float, bool]] | None = None,
    short_gate: Mapping[int, Mapping[int, float]] | None = None,
) -> dict[str, Any]:
    """5 档成本各做一次完整独立重放，另在基准档上做 ``phases`` 个相位的日频敏感性重放（预测不变，只限制决策时点）。

    日收益序列缺省只随基准档落盘；阶段十映射开启后每档都带（组合波动缩放让各档账本各有自己的路径，对比报告要在基准档与
    压力档上分别做区块重采样）。``aux`` 是阶段十三-A 的扩展面板（崩盘防线开启时必给）。``regime_scale`` 是阶段二十三 Track 0
    的 Regime 缩放序列（``trading.regime_scale_mode`` 打开时必给；关闭时不传 = 原路径），每档与每个相位的重放都用同一条序列
    （各相位的系数只在与其相同 UTC 小时的历史上取样，因果性对每个相位各自成立）。``selloff_returns``（阶段三十二 Track 1B）同理：
    ``trading.selloff_open_fraction`` 打开时必给，每档与每个相位都用同一条因果 BTC 168h 收益序列。
    """
    out: dict[str, Any] = {"levels": {}, "phases": {}}
    if regime_scale is not None:  # 阶段二十三 Track 0：序列在回放窗口上的只读描述（开关关闭时没有这个键）
        first = max(0, dense.hour_index(start)) if start >= dense.start else 0
        last = min(dense.n_hours, dense.hour_index(end) + 1) if end <= dense.end else dense.n_hours
        out["regime"] = {
            "mode": regime_scale.mode, "code": REGIME_CODE[regime_scale.mode], "defillama_lag": regime_scale.defillama_lag, "rule": regime_rule(regime_scale.mode),
            **regime_scale.window(first, max(first, last)),
        }
    for tag, cost in levels.items():
        result = run_backtest(
            dense, pools, preds, rules, cost, start=start, end=end, aux=aux, calibration_betas=calibration_betas, folds=folds,
            regime_scale=regime_scale, entry_gate=entry_gate, selloff_returns=selloff_returns, maker_fill_hook=maker_fill_hook,
            short_gate=short_gate,
        )
        out["levels"][tag] = evaluate(
            result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=tag == base_tag or rules.phase10
        )
        if result.crash_guard is not None:  # 阶段十三-A：每档的防线计数（开关关闭时没有这个键）
            out["levels"][tag]["crash_guard"] = result.crash_guard["counts"]
        if result.no_reversal is not None:  # 阶段十六：不反手对照每档的转平仓次数（开关关闭时没有这个键）
            out["levels"][tag]["no_reversal"] = dict(result.no_reversal)
        if tag == base_tag:
            out["ledger"] = result.ledger
            out["fills"] = result.fills
            if result.funding_filter is not None:  # 阶段十一：基准档的逐笔过滤事件（只读对账表用，开关关闭时没有这个键）
                out["funding_filter_events"] = result.funding_filter["events"]
            if result.crash_guard is not None:  # 阶段十三-A：基准档的逐笔防线事件（崩盘切片的拦截次数统计用）
                out["crash_guard_events"] = result.crash_guard["events"]
            if result.weak_filter is not None:  # 阶段二十：基准档的逐笔弱信号滤网事件（只读对账用，开关关闭时没有这个键）
                out["weak_entry_filter_events"] = result.weak_filter["events"]
            if result.macro_gate is not None:  # 阶段二十八 Track 1：基准档的逐笔大周期方向门控事件（只读对账用；开关关闭时没有这个键）
                out["macro_gate_events"] = result.macro_gate["events"]
            if result.selloff is not None:  # 阶段三十二 Track 1B：基准档的逐笔暴跌防线事件（只读账单用；开关关闭时没有这个键）
                out["selloff_events"] = result.selloff["events"]
                out["selloff"] = {key: value for key, value in result.selloff.items() if key != "events"}
            if result.affordability is not None:  # 阶段三十四 Track 1A：基准档的逐笔守卫事件（跳过 / 降级 / 抑制 / 再分配；开关关闭时没有这个键）
                out["affordability_events"] = result.affordability["events"]
            if result.execution is not None:  # 阶段二十二 P0-B：基准档的逐笔离散成交事件（拒单 / 舍入 / 部分成交 / 成交之后复核；开关关闭时没有这个键）
                out["execution_events"] = result.execution["events"]
                out["execution_watch"] = result.execution["watch"]  # 阶段二十二-FIX P1-1：结算之后全账户仍超限的小时（只观测，只在有超限小时时有行）
            elif result.watch_rows is not None:  # 阶段二十二-FIX 返工 08：连续数量路径上的事后敞口观测（trading.execution_watch 打开时才有）
                out["execution_watch"] = ex.watch_frame(result.watch_rows)
            if result.watch_coverage is not None:
                out["execution_watch_coverage"] = dict(result.watch_coverage)
    base = levels[base_tag]
    hours = tuple(hour for hour in phases if rules.decision_hours == 24 or hour % rules.decision_hours == 0)  # 阶段二十五 Track 2：decision_hours < 24 时只有它的整数倍小时才是决策点
    if len(hours) != len(phases):  # 被跳过的 24H-only 相位如实标注（decision_hours = 4 时六个相位全部适用，不出现这个键）
        out["phase_sensitivity"] = {
            "applicable_hours": list(hours), "not_applicable_hours": [hour for hour in phases if hour not in hours],
            "note": f"{PHASE_NOT_APPLICABLE}：日频相位重放只在 decision_hours 的整数倍 UTC 小时才有决策点",
        }
    for hour in hours:
        result = run_backtest(
            dense, pools, preds, rules, base, start=start, end=end, phase_hours=(hour,), aux=aux,
            calibration_betas=calibration_betas, folds=folds, regime_scale=regime_scale, entry_gate=entry_gate, selloff_returns=selloff_returns,
            short_gate=short_gate,
        )
        out["phases"][str(hour)] = evaluate(result, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile)
    if rules.decision_stride_days > 1:  # 阶段十八：主动调仓日历的相位敏感性——基准档上其余全部相位各一条完整逐小时重放（主相位就是上面那条）
        out["day_phase_sensitivity"] = {}
        for phase in range(rules.decision_stride_days):
            if phase == rules.decision_day_phase:
                out["day_phase_sensitivity"][str(phase)] = {key: out["levels"][base_tag][key] for key in PHASE_SENSITIVITY_KEYS if key in out["levels"][base_tag]}
                continue
            shifted = dataclasses.replace(rules, decision_day_phase=phase)
            other = run_backtest(
                dense, pools, preds, shifted, base, start=start, end=end, aux=aux, calibration_betas=calibration_betas, folds=folds, regime_scale=regime_scale,
                selloff_returns=selloff_returns, short_gate=short_gate,
            )
            evaluated = evaluate(other, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=True)
            out["day_phase_sensitivity"][str(phase)] = {key: value for key, value in evaluated.items() if key in PHASE_SENSITIVITY_KEYS}
    return out


# --------------------------------------------------------------------------------------
# 阶段十一只读诊断：持仓段、历史资金费分桶与过滤对账（纯函数，不改任何交易）
# --------------------------------------------------------------------------------------
COUNTERFACTUAL_SCHEMA: dict[str, pl.DataType] = {  # filter_counterfactual：每条被拦截的开仓 / 反手新腿的 24 小时反事实损益
    **FILTER_SCHEMA,
    "entry_hour": pl.Int64,  # 反事实成交的小时下标（缺线顺延到窗口内第一根有效 K 线）
    "exit_hour": pl.Int64,  # 了结的小时下标；期末仍挂着 = 面板最后一小时
    "filled": pl.Boolean,  # 窗口内有过有效 K 线、指令本会成交
    "closed": pl.Boolean,  # 了结价有效（否则按最后有效收盘价挂在账上）
    "price_pnl": pl.Float64,
    "funding_pnl": pl.Float64,
    "fees": pl.Float64,
    "unrealized_end": pl.Float64,
    "net_pnl": pl.Float64,
}


def _settled_funding(dense: DensePanel, symbol: int, start: int, stop: int, qty: float) -> float:
    """``qty``（带符号）的仓位在 ``[start, stop)`` 各小时按账本规则承担的资金费：结算小时（资金费率有限且非零）结束时仍持仓，
    ``−qty × close × rate``；该小时 K 线无效（资金费率为 NaN）时没有结算。"""
    rates = dense.funding_rate[symbol, start:stop]
    on = np.isfinite(rates) & (rates != 0.0)
    return -qty * float(np.sum(dense.close[symbol, start:stop][on] * rates[on])) if on.any() else 0.0


def position_episodes(dense: DensePanel, fills: pl.DataFrame) -> pl.DataFrame:
    """把一份成交明细按合约切成「持仓段」（:data:`EPISODE_SCHEMA`）：每段从一次开仓或反手新腿的成交开始，到该合约回到空仓或
    再次反手的那笔成交结束；段内的同向调仓算在同一段里。

    各段的损益按账本自己的规则重算：价格损益沿用 :func:`_apply_fill` 的平均成本口径；反手那一笔成交的手续费按「平旧仓名义 /
    建新腿名义」分摊给前后两段；资金费只读 ``[entry_hour, exit_hour)``（建仓当小时付、开盘平仓的小时不付）。期末仍持仓的段
    ``is_open`` 为真、没有离场时刻，``unrealized_end`` = 数量 ×（最后有效收盘价 − 平均成本），与账本的期末浮动同一算式。

    阶段十七-ENG 修复：成交后的数量口径与 :func:`turnover.holding_episodes` 完全一致——明确全平的成交动作（``kind`` 属于
    :data:`EXIT_KINDS`）之后数量直接归零，其余成交按增量累加后绝对值不超过 :data:`QTY_TOLERANCE` 也归零（``old + (target − old)``
    不一定恰等于 ``target``，按增量累加会在全平之后留下 1e-17 ~ 1e-13 量级的浮点残渣，把下一段开仓并进上一段）。
    """
    if fills.height == 0:
        return pl.DataFrame(schema=EPISODE_SCHEMA)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    rows: list[tuple] = []

    def settle(episode: dict[str, Any], timeline: list[tuple[int, float]], stop: int, price: float, *, floating: float | None) -> None:
        """了结一段：``floating`` 为 None 表示已回到空仓，否则是期末仍持仓的浮动盈亏（可以为 0）。"""
        funding, edges = 0.0, (*timeline, (stop, 0.0))
        for (first, qty), (following, _) in zip(edges[:-1], edges[1:], strict=True):  # 两个成交之间数量不变
            funding += _settled_funding(dense, episode["j"], first, following, qty)
        is_open = floating is not None
        unrealized = floating or 0.0
        fees, price_pnl = episode["fees"], episode["price_pnl"]
        rows.append(
            (
                episode["symbol"], episode["direction"], dense.time_of(episode["entry_hour"]),
                None if is_open else dense.time_of(stop), episode["entry_hour"], stop, float(stop - episode["entry_hour"]),
                episode["entry_price"], price, episode["entry_notional"], episode["traded"], episode["resizes"], price_pnl, funding, fees,
                unrealized, price_pnl + funding - fees + unrealized, is_open,
            )
        )

    for (name,), part in fills.sort("time").group_by("symbol", maintain_order=True):
        j, pos = index_of[name], _Pos()
        episode: dict[str, Any] | None = None
        timeline: list[tuple[int, float]] = []
        for row in part.iter_rows(named=True):
            price, rate = row["price"], row["fee_rate"]
            old = pos.qty
            new = 0.0 if row["kind"] in EXIT_KINDS else pos.qty + row["qty_delta"]  # 全平类成交之后数量精确归零
            if abs(new) <= QTY_TOLERANCE:
                new = 0.0
            pnl = _apply_fill(pos, price, new)
            hour = dense.hour_index(row["time"])
            if old == 0.0 and new != 0.0:  # 空仓开仓：新的一段
                episode = {
                    "symbol": name, "j": j, "direction": 1 if new > 0.0 else -1, "entry_hour": hour, "entry_price": price,
                    "entry_notional": abs(new) * price, "traded": abs(new) * price, "resizes": 0, "price_pnl": 0.0, "fees": abs(new) * price * rate,
                }
                timeline = [(hour, new)]
            elif episode is not None and old * new < 0.0:  # 反手：同一笔成交了结旧段（平旧部分）、建新段（新腿部分）
                closing = abs(old) * price
                episode["price_pnl"] += pnl
                episode["fees"] += closing * rate
                episode["traded"] += closing
                settle(episode, timeline, hour, price, floating=None)
                opening = abs(new) * price
                episode = {
                    "symbol": name, "j": j, "direction": 1 if new > 0.0 else -1, "entry_hour": hour, "entry_price": price,
                    "entry_notional": opening, "traded": opening, "resizes": 0, "price_pnl": 0.0, "fees": opening * rate,
                }
                timeline = [(hour, new)]
            elif episode is not None:  # 同向调仓（加仓 / 减仓）或全平
                episode["price_pnl"] += pnl
                episode["fees"] += row["fee"]
                episode["traded"] += abs(row["notional"])
                episode["resizes"] += int(new != 0.0)
                timeline.append((hour, new))
                if new == 0.0:
                    settle(episode, timeline, hour, price, floating=None)
                    episode, timeline = None, []
        if episode is not None:  # 期末仍持仓：按最后有效收盘价挂在账上
            last = int(np.flatnonzero(dense.valid[j])[-1])
            last_price = float(dense.close[j, last])
            settle(episode, timeline, dense.n_hours, last_price, floating=pos.qty * (last_price - pos.avg_cost))
    return pl.DataFrame(rows, schema=EPISODE_SCHEMA, orient="row")


def decision_hour_of(dense: DensePanel, hour: int, decision_hours: int) -> int:
    """不晚于 ``hour`` 的最近一个决策点（小时下标）：缺线顺延成交的指令，是它成交之前最后一个决策点（重新）发出的。"""
    return hour - ((dense.start.hour + hour) % decision_hours)


def funding_bucket_attribution(
    dense: DensePanel, episodes: pl.DataFrame, *, decision_hours: int = 24, hours: int = FUNDING_FILTER_HOURS,
    edges: tuple[float, ...] = FUNDING_BUCKET_EDGES,
) -> dict[str, Any]:
    """只读诊断（规格书 2.4）：按开仓决策时刻的历史方向资金费负担，把全部持仓段（新开仓与反手新腿）分成 ``len(edges) + 1`` 档
    （缺省 ``< 3 / [3, 6) / [6, 8) / >= 8 bps``），逐档给出笔数与占比、平均持仓时长、价格损益、资金费、手续费、期末浮动与净损益。

    负担为负（持仓方向是收息一方）的段落在第一档；回看窗口里有缺失小时槽的段照常分桶（负担只按已有的费率求和），
    段数记在 ``n_missing``。调用方在每个种子 / 集成组内部先逐段加总，再跨种子取中位数。
    """
    plain = len(edges) + 1 == len(FUNDING_BUCKET_LABELS) and edges == FUNDING_BUCKET_EDGES
    labels = FUNDING_BUCKET_LABELS if plain else tuple(f"第 {k + 1} 档" for k in range(len(edges) + 1))
    out: dict[str, Any] = {"hours": hours, "edges": list(edges), "labels": list(labels), "n_episodes": int(episodes.height), "n_missing": 0, "buckets": []}
    if episodes.height == 0:
        out["buckets"] = [_bucket_row(k, labels, edges, None) for k in range(len(edges) + 1)]
        return out
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    burdens = np.empty(episodes.height)
    for k, row in enumerate(episodes.iter_rows(named=True)):
        value, n_missing = funding_burden(
            dense, index_of[row["symbol"]], decision_hour_of(dense, row["entry_hour"], decision_hours), float(row["direction"]), hours=hours
        )
        burdens[k], out["n_missing"] = value, out["n_missing"] + int(n_missing > 0)
    which = pl.Series("bucket", np.searchsorted(np.asarray(edges, dtype=float), burdens, side="right"), dtype=pl.Int64)
    for k in range(len(edges) + 1):
        out["buckets"].append(_bucket_row(k, labels, edges, episodes.filter(which == k)))
    return out


def _bucket_row(k: int, labels: tuple[str, ...], edges: tuple[float, ...], part: pl.DataFrame | None) -> dict[str, Any]:
    """分桶表的一档：``part`` 是落在这一档的持仓段（没有则为空表）。"""
    n = 0 if part is None else part.height

    def total(key: str) -> float:
        return math.fsum(part[key].to_list()) if n else 0.0

    return {
        "label": labels[k], "low": edges[k - 1] if k else None, "high": edges[k] if k < len(edges) else None, "n_episodes": n,
        "n_open": int(part["is_open"].sum()) if n else 0,
        "avg_holding_hours": float(part["holding_hours"].mean()) if n else None,
        **{key: total(key) for key in ("price_pnl", "funding_pnl", "fees", "unrealized_end", "net_pnl")},
    }


def filter_counterfactual(dense: DensePanel, events: pl.DataFrame, *, hold_hours: int, fee_one_way: float) -> pl.DataFrame:
    """过滤专项对账的逐笔反事实（规格书 2.3.4）：每一条被拦截的开仓 / 反手新腿，假如没有被拦截，这条新腿在真实行情与真实
    资金费率上的 ``hold_hours`` 小时损益（:data:`COUNTERFACTUAL_SCHEMA`）。

    口径（工程侧确定，请研发团队确认）：新腿按决策时点的名义在窗口内第一根有效 K 线的开盘价建仓；``hold_hours`` 小时后的
    开盘价了结（了结价无效或越出面板时按最后有效收盘价挂在账上，计「期末浮动」、不计平仓费）；资金费按账本规则逐小时结算；
    手续费 = 成交名义 × ``fee_one_way``。窗口内始终没有有效 K 线的指令不会成交（``filled`` 为假），各损益为 0。
    """
    if events.height == 0:
        return pl.DataFrame(schema=COUNTERFACTUAL_SCHEMA)
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    rows: list[tuple] = []
    for event in events.iter_rows(named=True):
        j, direction, notional = index_of[event["symbol"]], float(event["direction"]), float(event["notional"])
        first, last = event["hour_idx"], min(event["hour_idx"] + hold_hours, dense.n_hours)
        valid = np.flatnonzero(dense.valid[j, first:last])
        zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
        if not valid.size or notional <= 0.0:
            rows.append((*event.values(), last, last, False, False, *zeros))
            continue
        entry, exit_hour = first + int(valid[0]), first + int(valid[0]) + hold_hours
        entry_price, qty = float(dense.open[j, entry]), direction * notional / float(dense.open[j, entry])
        closed = exit_hour < dense.n_hours and bool(dense.valid[j, exit_hour])
        stop = exit_hour if closed else dense.n_hours
        last_valid = int(np.flatnonzero(dense.valid[j, first:stop])[-1]) + first
        exit_price = float(dense.open[j, exit_hour]) if closed else float(dense.close[j, last_valid])
        price_pnl = qty * (exit_price - entry_price) if closed else 0.0
        unrealized = 0.0 if closed else qty * (exit_price - entry_price)
        funding = _settled_funding(dense, j, entry, stop, qty)
        fees = notional * fee_one_way + (abs(qty) * exit_price * fee_one_way if closed else 0.0)
        rows.append((*event.values(), entry, stop, True, closed, price_pnl, funding, fees, unrealized, price_pnl + funding - fees + unrealized))
    return pl.DataFrame(rows, schema=COUNTERFACTUAL_SCHEMA, orient="row")


def _reconciliation_row(part: pl.DataFrame, n_months: float | None) -> dict[str, Any]:
    """过滤专项对账的一行（一个方向或合计）：逐笔反事实在同一份账本内部的加总，各分量之和就是净损益。"""
    n = part.height

    def total(column: str) -> float:
        return math.fsum(part[column].to_list()) if n else 0.0

    notional = total("notional")
    return {
        "n_blocked_open": int((part["action"] == BLOCK_OPEN).sum()) if n else 0,
        "n_degraded_reverse": int((part["action"] == DEGRADE_REVERSE).sum()) if n else 0,
        "n_events": n, "affected_notional": notional,
        "foregone_notional_monthly": notional / n_months if n_months and notional else None,  # 没有成交的开仓名义 / 月
        **{column: total(column) for column in ("price_pnl", "unrealized_end", "funding_pnl", "fees", "net_pnl")},
    }


def filter_reconciliation(counterfactual: pl.DataFrame, *, n_months: float | None) -> dict[str, Any]:
    """过滤专项对账表（规格书 2.3.4）：逐方向（做多 / 做空）汇总逐笔反事实——拦截新开次数、反手降级平仓次数、受影响名义、
    少成交的开仓名义折合每月、价格损益、期末浮动、资金费、手续费与净损益，另给不分方向的合计。全部是同一个种子 / 集成组
    内部的加总（所以各分量之和就是净损益），跨种子取中位数由报告层完成。"""
    if counterfactual.height == 0:
        empty = pl.DataFrame(schema=COUNTERFACTUAL_SCHEMA)
        return {"n_months": n_months, "long": _reconciliation_row(empty, n_months), "short": _reconciliation_row(empty, n_months),
                "total": _reconciliation_row(empty, n_months)}
    return {
        "n_months": n_months,
        "long": _reconciliation_row(counterfactual.filter(pl.col("direction") == 1), n_months),
        "short": _reconciliation_row(counterfactual.filter(pl.col("direction") == -1), n_months),
        "total": _reconciliation_row(counterfactual, n_months),
    }


__all__ = [
    "ACTIONS", "BLOCK_OPEN", "COUNTERFACTUAL_SCHEMA", "COUNT_KEYS", "CS_DEMEAN", "CS_ZSCORE", "CS_ZSCORE_MIN_MEMBERS",
    "CS_ZSCORE_STD_FLOOR", "CostSpec", "DEGRADE_REVERSE", "EXIT", "EXIT_POOL",
    "EPISODE_SCHEMA", "FILL_SCHEMA", "FILTER_COUNT_KEYS", "FILTER_SCHEMA", "HOLD", "KEPT", "LEDGER_SCHEMA", "MAKER", "MTM", "OPEN",
    "PERFORMANCE_KEYS", "PHASE10_TRADING_KEYS", "PHASE11_TRADING_KEYS", "PHASE_HOURS", "PHASE_NOT_APPLICABLE", "RAW", "Predictions", "REVERSE", "RESIZE", "STAY",
    "SYMBOL_SCHEMA", "SIGNAL_MODES", "TARGET", "TRACE_SCHEMA", "VOL_FLOOR", "TradingRules", "WEIGHT_STATE_MODES", "BacktestResult",
    "FUNDING_BUCKET_EDGES", "FUNDING_BUCKET_LABELS", "FUNDING_FILTER_HOURS",
    "DEADBAND_POST_SCALE_RULE", "PHASE17_TRADING_KEYS", "QTY_TOLERANCE",
    "PHASE18_TRADING_KEYS", "PHASE19_TRADING_KEYS", "ORDER_REVIEW_CONSERVATIVE_RULE", "CONSERVATIVE_SCENARIOS", "REBALANCE_ANCHOR", "PHASE_SENSITIVITY_KEYS", "EXPOSURE_DECISION_SCHEMA", "EXPOSURE_CONTRACT_SCHEMA",
    "PHASE20_TRADING_KEYS", "WEAK_STAY", "WEAK_EXIT", "WEAK_ENTRY_FILTER_RULE", "WEAK_FILTER_SCHEMA", "PHASE22_TRADING_KEYS",
    "PHASE22C_TRADING_KEYS", "PHASE_BUDGET_RULE", "RESIZE_FRACTION_RULE", "P22FIX_TRADING_KEYS",
    "PHASE25_TRADING_KEYS", "ADV_PARTICIPATION_WINDOW_BARS", "ADV_CAP_COUNT_KEY", "adv_participation_caps",
    "EXECUTION_EVENT_SCHEMA",
    "PHASE23_TRADING_KEYS", "REGIME_CODE", "REGIME_RULE",  # 阶段二十三 / 二十九的 Regime 模式登记（R1_B3 的规则原文经 batch2_features.regime_rule）
    "EXPOSURE_HOUR_SCHEMA", "ExposureTrace", "signal_day", "ORDER_REVIEW_RULE", "REVIEW_COUNT_KEYS", "REVIEW_TOL", "RISK_REDUCE", "COMPRESSED",
    "CUT", "FORCED", "FROZEN", "review_orders", "SCENARIO_KEYS",
    "base_weight", "btc_daily_returns", "cap_net_exposure", "concentration", "cost_levels", "daily_equity", "daily_returns",
    "decision_hour_of", "decide_target", "demean_scores", "evaluate", "filter_counterfactual", "filter_reconciliation", "fit_gross",
    "funding_bucket_attribution", "funding_burden", "funding_filter_decisions", "gross_and_net", "inside_windows", "leverage_scale",
    "map_targets",
    "BacktestState", "pending_entry_blocks", "performance", "position_episodes", "replay", "run_backtest", "sharpe_of", "shock_days", "vol_scale",
    "yearly_multiples", "zscore_scores", "weak_entry_reject",
    "PHASE30_TRADING_KEYS", "ASYMMETRIC_EXEC_RULE", "RESIZE_ADD_COUNT", "RESIZE_REDUCE_COUNT",  # 阶段三十 Track 1：慢入快出
    "PHASE32_TRADING_KEYS", "SELLOFF_WINDOW_HOURS", "SELLOFF_DEFAULT_THRESH", "SELLOFF_RULE", "SELLOFF_STAY", "SELLOFF_SCALE",  # 阶段三十二 Track 1：多批 × Regime 兼容键与因果暴跌防线
    "SELLOFF_BLOCKED_COUNT", "SELLOFF_SCALED_COUNT", "SELLOFF_SCHEMA", "causal_btc_168h_returns",
    "PHASE33_TRADING_KEYS", "EXCHANGE_FILTER_PROFILES", "exchange_filters", "exchange_filter_default",
]
