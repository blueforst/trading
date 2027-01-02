"""【联合统一账户层 · 阶段十二-A】T3_ASVOL（CTA + Carry + OI_Rev 三条规则腿）+ A3（AI 腿）在同一份现金与保证金池里的四支柱
逐小时联合回放（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1 节）。

本包是仓库里**唯一**可以同时调用 ``src/portfolio/``（规则三支柱的账户、引擎与编排）与 ``src/indep_ai/``（AI 线的交易状态机）
的顶层包；五个既有分支与 ``src/portfolio/`` 都不反向导入这里（``tests/test_phase12a_quad_and_tcn.py`` 的 AST 隔离测试双向锁定）。
本模块不改任何引擎：规则三腿用的就是 :class:`src.portfolio.tri_pillar.TriPillarAccount` 的子类 :class:`QuadAccount`，
AI 腿 :class:`AiLeg` 只读复用 ``src.indep_ai.backtester`` 的纯函数（状态机、映射流水线、资金费过滤、成交与平均成本口径）。

账户
----
沿用三支柱的资产负债表并加进第 4 条独立永续腿::

    Total_Equity   = USDT_Cash + Spot_Market_Value + Perp_UPnL(CTA) + Perp_UPnL(Carry) + Perp_UPnL(OI_Rev) + Perp_UPnL(AI)
    Futures_Equity = USDT_Cash + Perp_UPnL(全部四条永续腿)

* **保守独立计费**：四个子账本各自全额收取手续费并结算真实资金费，CTA / OI_Rev 与 AI 在同一小时对同一合约持相反方向也不撮合；
* **同小时推进顺序**（CTA 引擎仍是主循环，账户的六个小时钩子依次驱动 Carry → OI_Rev → AI）：
  ``open`` 时刻先平仓 / 减仓、再开仓 / 加仓；上一小时盘后 ``Futures_Equity / Perp_Gross_Notional < 30%`` 时本小时开盘先按原规则
  把 Carry 全部配对减半（只动 Carry）；结算小时盘尾各腿结算真实资金费；决策点的排队顺序是 CTA (4H) → Carry (8H) → OI_Rev (4H) →
  AI（每天 00:00 UTC）；
* **共享 ``2.2 × Futures_Equity`` 永续名义硬约束**：AI 腿在每个决策点排完队后，账户按「成交后预留开仓费的权益口径」算额度——
  其它三条腿已持仓与仍在排队的开仓名义 + AI 腿成交后的总名义不得超过 ``2.2 × Futures_Equity``。超出时**只等比缩减 AI 腿当次的
  新开仓 / 加仓名义**（平仓 / 减仓与缺线强平永不拦截，反手缩到 0 时降级为只平旧仓；绝不强平 Carry）；
* **各腿波动率定仓**：规则三腿沿用 ``s_vol_source: account``（CTA 与 OI_Rev 的 ``s_vol`` 读四支柱账户总权益的日收益）；
  AI 腿的组合波动缩放改读**自身归因日收益** ``r_ai,d = AI 当日损益 / 前一日收盘账户总权益``（:meth:`QuadAccount.close_day`）。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. **规则腿的开仓额度同样扣掉 AI 腿**：CTA / OI_Rev / Carry 的账户级额度公式里「其它腿已持仓 + 仍在排队的开仓名义」包含 AI 腿
   （三支柱账户原本就是三条腿互相扣减，这里按同一机制扩成四条腿）。只有这样「账户全部 4 条永续腿的总名义不得超过
   2.2 × Futures_Equity」才在**每一个**决策点上都成立；否则规则腿在 04:00 / 08:00 … 的决策点可以在 AI 腿持仓之上把总名义顶破
   上限，进而触发 30% 保证金警戒去减半 Carry。规格书只写明了「超限时仅等比缩减 AI 当次新开仓」，没有写规则腿的额度是否扣 AI，
   这里取让硬约束名副其实的一种；它意味着 AI 腿持仓很重时规则腿的新开仓会被挤小（简报第 2 问的「规则腿衰减」因此有两个来源）。
2. **AI 腿定仓与账面权重都按账户总权益**：目标名义 = 目标权重 × 决策时点账户总权益（与三支柱「各腿都按账户总权益定仓」同一口径），
   ``Q1`` 的 0.60× / ``Q2`` 的 1.00× 是相对账户总权益的风险预算。
3. **AI 腿的组合波动缩放**：``s_vol_ai = clip(ai_target_vol_ann / sigma_20d, 0.25, 1.00)`` 里的 ``sigma_20d`` 是 ``r_ai,d`` 最近 20 个
   已闭合日的样本标准差 × √365（不足 15 天或波动近零时取 1），用的仍是 :func:`src.indep_ai.backtester.vol_scale` 同一个函数：
   归因日收益按日复利还原成一条「权益」序列喂给它，还原出的日收益与 ``r_ai,d`` 之差在 1e-16 量级。
4. **约束只在决策点检查**：与规则腿的额度公式一样，按上一小时收盘的盯市口径算额度并为 AI 腿自己的成交费预留权益；缺线顺延的
   指令到成交时仍按决策时点（已缩减后）的目标名义成交，它的名义在别的腿的额度里一直被扣着。盘中价格漂移可以让盘后的名义杠杆
   略高于决策点的上限（T3_ASVOL 自己也有），另报盘后超限的小时数，不作断言。
5. **AI 腿的盯市名义杠杆** = AI 腿总名义 / 账户总权益（单跑的 AI 线是除以自己的权益）。

阶段十二-B 的两个默认关闭开关（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 2.2 / 2.3，口径见 docs/PHASE12B_AMENDMENT_01.md 第 6 节）
----------------------------------------------------------------------------------------------------------
* **盘后全永续腿保证金警戒**（:class:`MarginGuard`，``account.margin_guard_mode: all_perp_deleverage``）：盘后 ``margin_ratio < 30%`` **或**
  ``Perp_Gross_Notional / Futures_Equity > 2.50`` 时触发，下一小时 ``on_open_reduce`` 的最前面把四条永续腿（Carry 配对 + CTA + OI_Rev + AI）
  按统一系数 ``f = min(1, 2.0 × Futures_Equity / Perp_Gross_Notional)``（盘后取值）等比减仓，全部按紧急 Taker 费率；新模式下它**取代**
  原先「只减半 Carry」的动作。缺省 ``carry_only`` 时本模块的代码路径与阶段十二-A 逐位相同。
* **AI 腿延迟成交**（``ai.execution_delay_hours``，缺省 0）：排队指令记下自己的决策时刻，成交时刻不早于「决策时刻 + N 小时」。

阶段二十四 Track 3 的三项升级（docs/PHASE24_REGISTER.md 第 3.6 节、口径 K18 ~ K22；全部默认关闭，关闭时与阶段十二-A / 十二-B 逐位相同）
----------------------------------------------------------------------------------------------------------
* **AI 腿对接阶段十八 ~ 二十三的规则**：:class:`AiLeg` 把规则原样交给 :func:`src.indep_ai.backtester._phase10_decision`（缩放后死区、
  订单复核 / 保守订单复核、D 路径的部分调仓都在那里生效），另可带一条 :class:`src.indep_ai.batch2_features.RegimeScale`（``trading.regime_scale_mode``
  打开时必给）并在决策点把 ``m_t`` 传进去；
* **跨支柱内部轧差**（``carry.account.internal_netting``，缺省关闭）：四条永续腿在同一撮合小时按 1H ``open`` 成交的常规单（严格排除 Carry 现货腿、
  止损 / 缺线强平与盘后紧急降杠杆）按合约配对，``Q_match = min(Q+, Q-)`` 的部分按 ``rebate = 2 × Q_match × P × min(r̄+, r̄-)`` 把手续费作为独立科目
  返还现金（各腿的持仓与自己的费用科目不动）；逐小时账本多出 ``netting_notional_saved`` / ``netting_fee_rebate`` 两列，恒等式
  ``equity − E0 = CTA + Carry + OI_Rev + AI + Σ rebate`` 的绝对误差断言 ``<= 1e-13``；
* **真实 1H 触价回退 Maker 撮合模型**（``cost.maker_fill_model: bar_touch_fallback``，缺省 ``ideal``；只在 ``maker`` 档生效）：每笔常规开盘成交
  买入 ``low < open`` / 卖出 ``high > open`` 严格击穿才按 ``open`` + Maker 费率成交，否则按该小时 ``close`` + Taker 费率回退；数量按
  「目标名义 ÷ 成交价」重算；紧急成交（止损 / 强平 / 降杠杆）与 CTA 的限价分批止盈价格与费率都不变。
  三条规则腿的引擎只多了一处「账户要看成交时才调用」的探针（``account.watch_fills`` / ``fill_terms`` / ``note_fill``），账户不看时零改动。

阶段二十五的扩展 AI 腿（``extra_ai_legs``，缺省空列表 = 阶段二十四逐位相同）
----------------------------------------------------------------------------------------------------------
* :class:`QuadAccount` 除主 AI 腿（``self.ai``）外还可挂 1 ~ 2 条扩展 AI 腿（``self.extra_ai``，每条是 ``(名字, AiLeg)``；
  :class:`AiLeg` 新增 ``name`` 属性，成交探针 / 轧差记账用它当腿标签）。所有 AI 腿与三条规则腿共用同一份现金与保证金池：
  同一个 ``2.2 × Futures_Equity`` 总名义硬上限（:meth:`QuadAccount.cap_factor` 扣掉**其它** AI 腿的已持仓 + 排队开仓名义）、
  同一个 ``all_perp_deleverage`` 盘后保证金警戒（触发时全部永续腿按同一系数等比减仓）、同一份跨支柱内部轧差与同一个触价 Maker 模型。
* 决策与开仓顺序固定：CTA → Carry → OI_Rev → 主 AI → 各扩展腿（按声明顺序）；波动率定仓每腿各自归因
  （``vol_points(leg)`` / ``close_day(leg)`` 只动本腿的日权益序列）。
* 逐小时账本的 ``ai_*`` 各列仍是**全部 AI 腿的聚合**（恒等式 / 归因 / 轧差机械不变），每小时的断言保证聚合 = 主腿 + Σ 扩展腿；
  挂了扩展腿时账本才追加每条扩展腿每小时的流量列 ``xai_<名字>_{realized_pnl, fees, funding_pnl, unrealized, gross_notional,
  traded_notional}``（:func:`xai_ledger_columns`）。:func:`ai_legs_attribution` 从这样的账本算出主腿单独 / 各扩展腿的逐日归因事实
  与「全部支柱 × 全部 AI 腿」的日收益相关矩阵。
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field as dataclasses_field, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from ..carry import backtester as cb
from ..carry import metrics as cm
from ..carry.signals import HOUR
from ..cta import backtester as cta
from ..indep_ai import backtester as bt
from ..indep_ai import execution as ex
from ..indep_ai.universe import DensePanel
from ..oi_rev import backtester as ob
from ..portfolio import tri_pillar as tp

NAN = float("nan")
AI = "ai"
QUAD_PILLARS: tuple[str, ...] = (*tp.PILLARS, AI)
QUAD_LABELS: dict[str, str] = {**tp.PILLAR_LABELS, AI: "AI"}
AI_LEDGER_COLUMNS: dict[str, pl.DataType] = {
    "ai_gross_notional": pl.Float64,
    "ai_unrealized": pl.Float64,
    "ai_gross_leverage": pl.Float64,  # AI 腿总名义 / 账户总权益
    "n_ai_long": pl.UInt32,
    "n_ai_short": pl.UInt32,
    # 以下四列是该小时内的流量（不是累计值）
    "ai_realized_pnl": pl.Float64,
    "ai_fees": pl.Float64,
    "ai_funding_pnl": pl.Float64,
    "ai_traded_notional": pl.Float64,
    # 2.2× 硬约束的诊断：本小时的决策点上 AI 腿的新开 / 加仓是否被等比缩减、被缩减掉的名义（初始净值单位）
    "ai_cap_touched": pl.Boolean,
    "ai_cap_scaled_notional": pl.Float64,
}
QUAD_LEDGER_SCHEMA: dict[str, pl.DataType] = {**tp.TRI_LEDGER_SCHEMA, **AI_LEDGER_COLUMNS}
AI_FLAT_ROW: dict[str, Any] = {name: False if dtype == pl.Boolean else 0 for name, dtype in AI_LEDGER_COLUMNS.items()}  # 不挂 AI 腿时 AI 各列记 0
# 各支柱的累计损益 = (进账列之和 − 出账列之和) 的累计 + 期末浮盈（三条规则腿与 tri_pillar._PILLAR_FLOWS 同一口径）
QUAD_FLOWS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    **tp._PILLAR_FLOWS,
    AI: (("ai_realized_pnl", "ai_funding_pnl"), ("ai_fees",), "ai_unrealized"),
}
_OPEN, _ADD, _REVERSE, _REDUCE = "open", "add", "reverse", "reduce"  # AI 腿排队指令相对现持仓的分类（2.2× 缩减用）
CARRY_ONLY, DELEVERAGE_MODE = "carry_only", "all_perp_deleverage"  # 盘后保证金警戒的两种模式（阶段十二-B 2.2）
DELEVERAGE = "deleverage"  # 主动降杠杆的成交 / 平仓原因（四条腿的逐笔记录里共用这一个标签）
DELEVERAGE_TOL = 1e-9  # 「减仓系数是否为 1」的比较容差（浮点尾差）
# ---- 阶段二十四 Track 3（全部默认关闭）----
MAKER_IDEAL, BAR_TOUCH = "ideal", "bar_touch_fallback"  # maker 档的撮合模型：全部常规单按 Maker 成交 / 1H 触价回退
MAKER_FILL_MODELS: tuple[str, ...] = (MAKER_IDEAL, BAR_TOUCH)
NETTING_COLUMNS: dict[str, pl.DataType] = {  # 轧差打开时账本才多出的两列（本小时的流量）
    "netting_notional_saved": pl.Float64,  # Σ_s 2 × Q_match × P_(t,s)（初始净值单位）
    "netting_fee_rebate": pl.Float64,  # Σ_s 2 × Q_match × P_(t,s) × min(r̄+, r̄−)（计入 usdt_cash 的返还）
}
QUAD_LEDGER_SCHEMA_NETTING: dict[str, pl.DataType] = {**QUAD_LEDGER_SCHEMA, **NETTING_COLUMNS}
NETTING_TOL = 1e-13  # 四支柱 + 轧差恒等式的绝对误差上限（规格书第 5.1 节 B；标定窗口 = 阶段二十四的近期窗）
NETTING_TOL_HOURS = 21_912  # 标定 NETTING_TOL 的窗口小时数（2023-12-01 ~ 2026-05-31）；阶段二十六口径 K26-17
NETTING_TOL_EQUITY = 3.0  # 标定窗口里的期末权益上限（初始净值倍数）：阶段二十四 / 二十五 / 二十六近期窗各场各档的期末权益都不超过 2.8 倍
FILL_STAT_KEYS: tuple[str, ...] = (  # 触价模型逐腿的计数（每遍重放各记各的）
    "n_regular", "notional_regular", "n_maker", "notional_maker", "n_taker_fallback", "notional_taker_fallback",
    "maker_fee_notional", "fallback_fee_notional", "ideal_fee_notional", "adverse_slippage_notional",
)
# ---- 阶段二十五：扩展 AI 腿（全部默认关闭——顶层键 extra_ai_legs 缺省或为空列表时与阶段二十四逐位相同）----
XAI_NAME = "[a-z][a-z0-9_]*"  # 扩展腿名字的正则（小写字母开头的小写字母 / 数字 / 下划线）
XAI_RESERVED: frozenset[str] = frozenset({AI, "rule", *tp.PILLARS})  # 扩展腿不许占用的腿标签
XAI_FLOW_KEYS: tuple[str, ...] = (  # 每条扩展腿在账本上的流量 / 存量列的后缀（列名 = f"xai_{名字}_{后缀}"）
    "realized_pnl", "fees", "funding_pnl", "unrealized", "gross_notional", "traded_notional",
)


def xai_ledger_columns(names: Sequence[str]) -> dict[str, pl.DataType]:
    """扩展 AI 腿的逐小时账本列（只在挂了扩展腿时并入账本 schema；否则账本与阶段二十四逐列相同）。"""
    return {f"xai_{name}_{key}": pl.Float64 for name in names for key in XAI_FLOW_KEYS}


def check_xai_name(name: Any) -> str:
    """扩展 AI 腿的名字校验：小写字母开头的 ``[a-z][a-z0-9_]*``，不许占用规则腿与主 AI 腿的标签（返回原名字）。"""
    if not isinstance(name, str) or not re.fullmatch(XAI_NAME, name):
        raise ValueError(f"extra_ai_legs 的名字必须匹配正则 {XAI_NAME!r}（小写字母开头），得到 {name!r}")
    if name in XAI_RESERVED:
        raise ValueError(f"extra_ai_legs 的名字不许占用既有腿标签 {sorted(XAI_RESERVED)}，得到 {name!r}")
    return name


@dataclass(frozen=True)
class _BarBook:
    """一个市场（永续或现货）在回放窗口上的 1H K 线：``index`` 是合约 → 行下标，数组 ``[合约, 小时]``（缺线为 NaN）。"""

    index: dict[str, int]
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


class BarTouchFillModel:
    """阶段二十四 Track 3 (C)：真实 1H 触价回退的 Maker 撮合模型（只有纯定价；逐腿的计数记在账户里）。

    买入（``side > 0``）要求 ``low[i] < open[i]`` 严格击穿、卖出（``side < 0``）要求 ``high[i] > open[i]`` 严格击穿：击穿按 ``open`` + Maker 费率
    成交（``at_open`` 为真），否则在小时末按 ``close[i]`` + Taker 费率回退（``at_open`` 为假）。只在 ``maker`` 档由编排层挂到账户上。"""

    def __init__(self, start: datetime, perp: _BarBook, spot: _BarBook) -> None:
        self.start, self.perp, self.spot = start, perp, spot

    def terms(
        self, symbol: str, side: int, i: int, price: float, rate_maker: float, rate_taker: float, *, spot: bool = False,
    ) -> tuple[float, float, bool]:
        """``(成交价, 费率, 是否按开盘价成交)``；``price`` 是这一笔本来按 ``open[i]`` 成交的价格。"""
        book = self.spot if spot else self.perp
        j = book.index.get(symbol)
        if j is None or not 0 <= i < book.close.shape[1]:
            raise ValueError(f"触价撮合模型没有 {symbol} 在第 {i} 小时的 K 线（按开盘价成交的合约必须有自己的 K 线）")
        high, low, close = float(book.high[j, i]), float(book.low[j, i]), float(book.close[j, i])
        if not (np.isfinite(high) and np.isfinite(low) and np.isfinite(close)):
            raise ValueError(f"触价撮合模型读到的 {symbol} 第 {i} 小时 K 线不完整（high / low / close 必须全部有限）")
        touched = low < price if side > 0 else high > price  # 买入 low < open / 卖出 high > open，严格击穿
        if touched:
            return price, rate_maker, True
        return close, rate_taker, False


def build_bar_touch_model(perp: pl.DataFrame, spot: pl.DataFrame, *, start: datetime, n_hours: int) -> BarTouchFillModel:
    """用回放读的永续 / 现货面板（含 ``high / low / close``）铺出回放窗口 ``[start, start + n_hours)`` 上的两本 K 线。"""
    def book(frame: pl.DataFrame, key: str) -> _BarBook:
        symbols = sorted(set(frame[key].to_list()))
        index = {symbol: j for j, symbol in enumerate(symbols)}
        hours = ((pl.col("timestamp") - pl.lit(start)).dt.total_hours()).cast(pl.Int64)
        rows = frame.filter((hours >= 0) & (hours < n_hours)).select(
            pl.col(key).replace_strict(index, default=None, return_dtype=pl.Int64).alias("_j"), hours.alias("_i"), "high", "low", "close",
        ).drop_nulls("_j")
        arrays = {name: np.full((len(symbols), n_hours), NAN) for name in ("high", "low", "close")}
        if rows.height:
            j, i = rows["_j"].to_numpy(), rows["_i"].to_numpy()
            for name in arrays:
                arrays[name][j, i] = rows[name].to_numpy().astype(float)
        return _BarBook(index=index, **arrays)

    return BarTouchFillModel(start, book(perp, "symbol"), book(spot, "spot_symbol"))


@dataclass(frozen=True)
class MarginGuard:
    """盘后保证金警戒（阶段十二-B 2.2）。``mode`` 为 ``carry_only``（原规则：跌破 30% 时下一小时把全部 Carry 配对减半）或
    ``all_perp_deleverage``（四条永续腿等比降杠杆到 ``target_leverage``）。联合层自己解析并持有，不进入 ``src/carry`` 的 ``AccountParams``。"""

    mode: str
    trigger_leverage: float = 2.50  # 盘后 Perp_Gross_Notional / Futures_Equity 超过它即触发（与保证金率条件二者满足其一）
    target_leverage: float = 2.00  # 减仓后的目标杠杆

    def __post_init__(self) -> None:
        if self.mode not in (CARRY_ONLY, DELEVERAGE_MODE):
            raise ValueError(f"margin_guard_mode 只能是 {CARRY_ONLY!r} 或 {DELEVERAGE_MODE!r}，得到 {self.mode!r}")
        if self.trigger_leverage <= 0.0 or not 0.0 < self.target_leverage <= self.trigger_leverage:
            raise ValueError("deleverage_trigger_leverage 必须 > 0，且 0 < deleverage_target_leverage <= deleverage_trigger_leverage")

    @property
    def active(self) -> bool:
        return self.mode == DELEVERAGE_MODE


@dataclass(frozen=True)
class CapPlan:
    """AI 腿全部排队指令成交后的名义关于缩减系数 ``f ∈ [0, 1]`` 的线性表达。

    成交后 AI 腿总名义 = ``fixed_gross + f × new_gross``，成交名义（计费口径，含平旧腿）= ``fixed_traded + f × new_traded``；
    ``f = 1`` 是状态机给出的原始指令，``f`` 越小当次新开 / 加仓越少。没有新开 / 加仓时 ``new_gross`` 为 0。
    """

    fixed_gross: float
    new_gross: float
    fixed_traded: float
    new_traded: float


class StandaloneAccount:
    """AI 腿的独立账本：自己的现金、自己的日权益、没有任何额度约束（只给与 :func:`src.indep_ai.backtester.run_backtest`
    逐项对账的测试用）。方法名与 :class:`QuadAccount` 给 AI 腿的那一组相同；``leg`` 由 :meth:`AiLeg.bind_account` 登记。"""

    leg: AiLeg

    def __init__(self, initial_equity: float) -> None:
        self.cash = initial_equity
        self.points: list[float] = []  # 各 UTC 自然日 23:00 的本腿权益（升序）

    def post(self, amount: float) -> None:
        self.cash += amount

    def equity(self) -> float:
        return self.cash + bt._unrealized(self.leg.positions)

    def vol_points(self, leg: AiLeg | None = None) -> list[float]:
        return self.points

    def cap_factor(self, leg: AiLeg, plan: CapPlan) -> float:
        return 1.0

    def close_day(self, leg: AiLeg) -> None:
        self.points.append(self.equity())


class AiLeg:
    """第 4 条腿：AI 线的净仓位引擎，只持有仓位并通过 ``account`` 记账。

    账户协议（:class:`QuadAccount` 实现同名方法后即可挂载；:class:`StandaloneAccount` 是同一协议的独立账本）：
    ``post``（现金收支）、``equity``（定仓用的账户总权益）、``vol_points``（组合波动缩放读的日权益序列）、
    ``cap_factor(leg, plan)``（2.2× 硬约束下 AI 腿当次新开 / 加仓的缩减系数）、``close_day(leg)``（23:00 收账后的日界记账）。

    每个小时 ``t`` 内的事件顺序与独立 AI 线（:func:`src.indep_ai.backtester.run_backtest`）逐步相同：月初刷新币池 → 决策点
    （退池 / 强制空仓 → 状态机 → 资金费过滤 → 账户级约束 → 2.2× 缩减 → 排队）→ ``open`` 成交（先减后加；缺线的合约顺延到之后
    第一根有效 1H ``open``）→ 资金费结算 → 盯市与缺线保护 → 日界记账。只支持阶段十映射开启的规则（``A3`` 的 ``mtm`` 等开关）。
    ``flat_windows`` 是只读压力重放专用的强制空仓窗口（小时下标的 ``[起, 止)``）：窗口内每个决策点全部持仓平掉、不建任何新仓；
    缺省为空、只能由命令行经编排层传入，配置里没有对应的键，正式账本从不经过它。

    钩子收到的 ``i`` 是账户循环相对**回放窗口起点**的小时序号，而稠密面板从**面板读取起点**铺起（比回放窗口早若干个月的预热段）：
    本腿读面板一律按时刻 ``t`` 换算面板下标，不使用 ``i``。
    """

    def __init__(
        self, dense: DensePanel, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *,
        account: Any = None, flat_windows: Sequence[tuple[int, int]] = (), execution_delay_hours: int = 0,
        regime_scale: Any = None, name: str = AI, selloff_returns: Any = None,
    ) -> None:
        if name != AI:  # 主腿用缺省标签 "ai"；扩展腿的名字由配置给出（账本列 / 轧差与触价记账都用它当腿标签），不许占用既有腿标签
            check_xai_name(name)
        if not rules.phase10:
            raise ValueError("联合账户的 AI 腿只支持阶段十映射开启的交易规则（A3：cs_demean / mtm / 净敞口上限 / 组合波动缩放）")
        if isinstance(execution_delay_hours, bool) or int(execution_delay_hours) != execution_delay_hours or execution_delay_hours < 0:
            raise ValueError(f"execution_delay_hours 必须是非负整数，得到 {execution_delay_hours!r}")
        self.dense, self.pools, self.rules, self.cost = dense, pools, rules, cost
        self.account = StandaloneAccount(rules.initial_equity) if account is None else account
        self.lookup = preds.lookup()
        self.index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
        self.stamps = sorted(pools)
        self.flat = tuple(flat_windows)
        self.delay = timedelta(hours=int(execution_delay_hours))  # 阶段十二-B 2.3：排队指令最早在「决策时刻 + delay」的 open 成交
        self.execution_delay_hours = int(execution_delay_hours)
        # 阶段二十四 Track 3 (A)：因果 Regime 缩放序列（trading.regime_scale_mode 打开时必给，关闭时不传）——与独立 AI 线的 run_backtest 同一套核对
        if rules.regime_scale_mode == bt.REGIME_OFF:
            if regime_scale is not None:
                raise ValueError("regime_scale 只在 trading.regime_scale_mode 打开时传入（关闭 = 原路径，逐位不变）")
        elif regime_scale is None:
            raise ValueError("trading.regime_scale_mode 打开时必须给出 Regime 缩放序列 regime_scale（src.indep_ai.batch2_features.regime_scale）")
        elif (
            regime_scale.mode != rules.regime_scale_mode or regime_scale.defillama_lag != rules.regime_defillama_lag
            or regime_scale.start != dense.start or regime_scale.n_hours != dense.n_hours
        ):
            raise ValueError("regime_scale 与规则 / 稠密面板不一致：模式、DefiLlama 滞后、小时轴起点与长度都要相同")
        self.regime_scale = regime_scale
        # 阶段三十二 Track 1B：因果暴跌防线（trading.selloff_open_fraction 打开时必给 bt.causal_btc_168h_returns 的 [n_hours] 序列，与本腿稠密面板同一小时轴；
        # 关闭时不传 = 原路径，逐位不变）。决策时点触发与否在 on_decided 里按面板下标查，与独立 AI 线的 run_backtest 同一算式
        if not rules.selloff:
            if selloff_returns is not None:
                raise ValueError("selloff_returns 只在 trading.selloff_open_fraction 打开时传入（关闭 = 原路径，逐位不变）")
        elif selloff_returns is None or len(selloff_returns) != dense.n_hours:
            raise ValueError("trading.selloff_open_fraction 打开时必须给出与稠密面板同一小时轴的 BTC 168h 因果收益序列 selloff_returns（bt.causal_btc_168h_returns）")
        self.selloff_returns = None if selloff_returns is None else np.asarray(selloff_returns, dtype=np.float64)
        self.selloff_rows: list[tuple] = []  # 暴跌防线的逐笔事件（拦截 / 乘比例；开关关闭时恒为空）
        self.name = name  # 阶段二十五：本腿在账户里的标签（主腿 "ai"；扩展腿是配置给的名字，账本列前缀 f"xai_{name}_"）
        self.n_delay_deferred = 0  # 因延迟成交而顺延的（指令, 小时）次数；延迟为 0 时恒为 0
        self.n_deleverage_fills = 0  # 主动降杠杆的成交笔数（不计入 n_fills）
        self.positions: dict[int, bt._Pos] = {}
        self.pending: dict[int, bt._Order] = {}
        # 阶段三十三 Track 1B（口径 K33-3）：逐币交易所过滤器 / 阶段二十二离散数量成交在联合 AI 腿上激活（关闭时 None、逐字节不变）
        self.discrete: ex.DiscreteExecution | None = None
        if rules.discrete:
            self.discrete = ex.DiscreteExecution(ex.ExecRules(
                rules.min_notional, rules.qty_step, rules.margin_rate, not rules.min_notional_strict, rules.min_notional_strict,
                rules.net_exposure_cap, rules.max_gross_leverage,
                symbol_filters=bt.exchange_filters(rules.exchange_filter_profile),
                filter_default=bt.exchange_filter_default(rules.exchange_filter_profile),
            ))
        self._terms_seen: dict[int, tuple[float, float, bool]] = {}
        self._discrete_requested_notional = 0.0
        # 阶段三十四 Track 1A（口径 K34-1 / K34-2）：因果可执行预算守卫与独立 AI 线同一个 _AffordGuard（决策时点权益是 self.account.equity()、
        # 规则已含 ai_scale——与 bt._phase10_decision 单源同算；开关关闭时 None、逐字节不变）
        self.afford = bt._AffordGuard(rules, dense) if rules.affordability_mode is not None else None
        self.fill_rows: list[tuple] = []
        self.trace_rows: list[tuple] = []
        self.filter_rows: list[tuple] = []
        self.filter_fallback = [0, 0]  # [回看窗口有缺失、沿用原决策的次数, 其中按已有费率本会被拦截的次数]
        self.counts: dict[str, int] = dict.fromkeys(bt.COUNT_KEYS, 0)
        self.current: list[int] = []
        self.current_set: set[int] = set()
        self.pointer = 0
        self.max_target = self.max_mtm = 0.0
        self.realized = self.funding = self.fees = 0.0  # 本腿累计（初始净值单位）
        self.flow = [0.0, 0.0, 0.0]  # 本小时的 [已实现价格损益, 费用, 成交名义]
        self.funding_flow = 0.0  # 本小时的资金费收支（+ 为收入）
        self.cap_touched_now = False
        self.cap_scaled_now = 0.0
        self.n_cap_hours = 0  # AI 腿的新开 / 加仓被 2.2× 上限缩减的决策点数
        self.cap_scaled_total = 0.0  # 被缩减掉的新开 / 加仓名义合计（初始净值单位）
        self.pred_ema = bt._PredEMA(rules) if rules.pred_ema_halflife_days is not None else None  # 阶段二十七 Track 1：因果预测平滑的状态（关闭时 None）
        if account is None:
            self.bind_account(StandaloneAccount(rules.initial_equity))

    def bind_account(self, account: Any) -> None:
        """挂账户（统一账户或缺省的独立账本）：独立账本靠 ``leg`` 找回本腿的持仓，统一账户自己持有本腿。"""
        self.account = account
        if isinstance(account, StandaloneAccount):
            account.leg = self

    # ---- 持仓的名义 ----
    def unrealized(self) -> float:
        return bt._unrealized(self.positions)

    def gross_notional(self) -> float:
        return math.fsum(abs(pos.qty) * pos.last_price for pos in self.positions.values() if pos.qty != 0.0)

    def reserved_gross(self) -> float:
        """别的腿的账户级额度里要扣掉的 AI 名义：已持仓 + 仍在排队的开仓 / 加仓指令将新增的名义（都按最新价）。"""
        extra = 0.0
        for j, order in self.pending.items():
            pos = self.positions.get(j)
            held = abs(pos.qty * pos.last_price) if pos is not None and pos.qty != 0.0 else 0.0
            extra += max(0.0, abs(order.target_notional) - held)
        return self.gross_notional() + extra

    def cap_plan(self) -> tuple[CapPlan, list[tuple[int, str, float, float]]]:
        """把全部排队指令按相对现持仓的方向分类，并汇总成 :class:`CapPlan`。

        每条指令记 ``(合约, 类别, 现持仓名义, 目标名义)``：空仓开仓 / 反手的新腿整条是「当次新开」；同向加仓只有增量是「当次
        加仓」，已有部分不动；同向减仓 / 全平永不拦截。没有排队指令的持仓照现值计入固定部分。
        """
        orders: list[tuple[int, str, float, float]] = []
        fixed_gross = new_gross = fixed_traded = new_traded = 0.0
        for j in sorted(self.pending):
            order, pos = self.pending[j], self.positions.get(j)
            target = order.target_notional
            held = pos.qty * pos.last_price if pos is not None and pos.qty != 0.0 else 0.0
            if held == 0.0 or target * held < 0.0:  # 空仓开仓 / 反手
                orders.append((j, _REVERSE if held != 0.0 else _OPEN, held, target))
                new_gross += abs(target)
                new_traded += abs(target)
                fixed_traded += abs(held)
            elif abs(target) > abs(held):  # 同向加仓
                orders.append((j, _ADD, held, target))
                fixed_gross += abs(held)
                new_gross += abs(target) - abs(held)
                new_traded += abs(target) - abs(held)
            else:  # 同向减仓 / 全平
                orders.append((j, _REDUCE, held, target))
                fixed_gross += abs(target)
                fixed_traded += abs(held) - abs(target)
        fixed_gross += math.fsum(abs(pos.qty) * pos.last_price for j, pos in self.positions.items() if pos.qty != 0.0 and j not in self.pending)
        return CapPlan(fixed_gross, new_gross, fixed_traded, new_traded), orders

    def _apply_cap(self) -> None:
        """决策点排完队后向账户要缩减系数；小于 1 时等比改写当次全部新开 / 加仓指令（已有持仓与平仓指令一个比特都不动）。"""
        plan, orders = self.cap_plan()
        if plan.new_gross <= 0.0:
            return
        factor = self.account.cap_factor(self, plan)
        if not factor < 1.0:
            return
        for j, kind, held, target in orders:
            if kind == _REDUCE:
                continue
            order = self.pending[j]
            if kind == _ADD:
                scaled = math.copysign(abs(held) + factor * (abs(target) - abs(held)), target)
            else:
                scaled = factor * target
            weight = order.weight * (scaled / target)
            name = order.kind if scaled != 0.0 else bt.EXIT  # 反手被缩到 0：降级为只平旧仓
            self.pending[j] = bt._Order(scaled, order.decision_time, weight, name)
            self.positions[j].w_cur = weight
        self.cap_touched_now = True
        self.cap_scaled_now = (1.0 - factor) * plan.new_gross
        self.n_cap_hours += 1
        self.cap_scaled_total += self.cap_scaled_now

    # ---- 钩子 0：小时开始 ----
    def on_hour_begin(self, t: datetime, i: int) -> None:
        """月初刷新当月币池（只保留行情数组里有的合约），并清空本小时的资金流。"""
        while self.pointer < len(self.stamps) and self.stamps[self.pointer] <= t:
            month_members = self.pools[self.stamps[self.pointer]]
            if self.rules.exclude_top_adv_k > 0:  # 阶段三十三 Track 2A：月初按严格因果 30d ADV 排名（monthly_pools 按 adv_rank 升序）剔除前 k 名
                month_members = month_members[self.rules.exclude_top_adv_k:]
            self.current = [self.index_of[s] for s in month_members if s in self.index_of]
            self.current_set = set(self.current)
            self.pointer += 1
            if self.pred_ema is not None:  # 阶段二十七 Track 1：退池合约的预测平滑状态删除（与独立 AI 线的 run_backtest 同一步；关闭时这一行不存在）
                self.pred_ema.retire(self.current_set)
        self.flow = [0.0, 0.0, 0.0]
        self.funding_flow = 0.0
        self.cap_touched_now = False
        self.cap_scaled_now = 0.0

    # ---- 阶段二十四 Track 3 (C)：账户挂了触价撮合模型时才改价 / 报成交（缺省账户不看成交，一个比特都不变）----
    def _watching(self) -> bool:
        return getattr(self.account, "watch_fills", False)

    def _terms(self, j: int, side: int, t: datetime, price: float, rate: float) -> tuple[float, float, bool]:
        if not self._watching():
            return price, rate, True
        return self.account.fill_terms(self.name, self.dense.symbols[j], side, t, price, rate, self.cost.taker_one_way)

    def _note(
        self, j: int, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float, target_qty_at_open: float, held: float
    ) -> None:
        if self._watching():
            self.account.note_fill(
                self.name, self.dense.symbols[j], side, qty, price, rate, at_open, open_price, abs(target_qty_at_open - held) * open_price,
                self.cost.fee_one_way,
            )

    def _selloff_at(self, hour: int) -> dict[str, Any]:
        """阶段三十二 Track 1B：这个面板下标的暴跌防线状态（给 :func:`bt._phase10_decision` 的三个关键字）。"""
        ret = float(self.selloff_returns[hour])  # type: ignore[index]
        return {"selloff_active": bool(np.isfinite(ret) and ret < self.rules.selloff_btc_7d_thresh), "selloff_rows": self.selloff_rows, "selloff_ret": ret}

    # ---- 钩子 1：决策 ----
    def on_decided(self, t: datetime, i: int) -> None:
        """决策点（排队指令，不动现金）：退池 / 强制空仓 → 状态机与映射流水线（与独立 AI 线同一个函数）→ 2.2× 缩减。"""
        hour = self.dense.hour_index(t)
        if not (t.hour == 0 if self.rules.decision_hours == 24 else hour % self.rules.decision_hours == 0):
            return
        flat = bool(self.flat) and bt.inside_windows(hour, self.flat)
        targets: dict[int, tuple[float, str]] = {}
        for j, pos in self.positions.items():
            if pos.qty != 0.0 or j in self.pending:
                if flat:  # 只读压力重放：窗口内的决策点强制空仓
                    targets[j] = (0.0, bt.EXIT)
                elif j not in self.current_set:
                    targets[j] = (0.0, bt.EXIT_POOL)
        gross, row = bt._phase10_decision(
            self.positions, self.pending, self.current, self.lookup, hour, t, self.account.equity(), self.rules, self.account.vol_points(self),
            targets, self.counts, self.dense, self.filter_rows, self.filter_fallback, flat,
            # 阶段二十四 Track 3 (A)：决策时点的 Regime 系数 m_t（关闭时 None = 原分支）
            regime=None if self.regime_scale is None else float(self.regime_scale.multipliers[hour]),
            # 阶段二十七 Track 1：因果预测平滑的状态（关闭时 None = 这一段不存在）
            ema=self.pred_ema,
            # 阶段三十二 Track 1B：因果暴跌防线（关闭时三个键都不传 = 原路径逐位不变；打开时与 run_backtest 同一判定：有限且 < 阈值即触发）
            **({} if self.selloff_returns is None else self._selloff_at(hour)),
            # 阶段三十四 Track 1A：因果可执行预算守卫（关闭时 None = 原路径逐位不变）
            afford=self.afford,
        )
        self.max_target = max(self.max_target, gross)
        self.counts["n_decisions"] += 1
        self.counts["n_orders"] += row[-1]
        self.trace_rows.append(row)
        self._apply_cap()

    # ---- 钩子 2 / 3：开盘成交（先减后加）----
    def _fills(self, t: datetime, i: int, *, increase: bool) -> None:
        """排队指令按 1H ``open`` 成交：``increase`` 为假时只成交减仓 / 全平，为真时只成交开仓 / 加仓 / 反手。

        该小时没有有效 K 线的指令顺延到之后第一根有效 1H ``open``（到那时仍按排队的目标名义成交），顺延的小时数在减仓那一遍里计一次。
        ``execution_delay_hours > 0`` 时，指令在「决策时刻 + 延迟」之前同样顺延（阶段十二-B 2.3 的延迟成交压测）。
        """
        dense, positions = self.dense, self.positions
        hour = self.dense.hour_index(t)  # 账户循环的 i 相对回放窗口起点编号，稠密面板相对面板读取起点编号：一律按时刻 t 换算
        if self.discrete is not None:
            self._fills_discrete(t, hour, increase=increase)
            return
        for j in sorted(self.pending):
            order = self.pending.get(j)
            if order is None:
                continue
            if self.delay and t < order.decision_time + self.delay:
                if not increase:
                    self.n_delay_deferred += 1
                continue
            if not dense.valid[j, hour]:
                if not increase:
                    self.counts["n_deferred"] += 1
                continue
            pos = positions[j]
            price = float(dense.open[j, hour])
            open_price = price
            open_target = order.target_notional / price  # 按开盘价的目标数量：只用来给指令分类（回退价不改指令的方向与类别）
            opening = pos.qty == 0.0 or pos.qty * open_target < 0.0 or abs(open_target) > abs(pos.qty)
            if opening != increase:
                continue
            del self.pending[j]
            if abs((open_target - pos.qty) * price) <= 1e-12:  # 目标与现状无差的指令不产生成交
                continue
            rate, at_open = self.cost.fee_one_way, True
            side = 1 if open_target > pos.qty else -1  # 方向按开盘价下的目标数量定（回退价只改成交价与费率，不改指令方向）
            if self._watching():  # 阶段二十四 Track 3 (C)：maker 档的触价撮合模型（回退时按 close 成交，数量按成交价重算）
                price, rate, at_open = self._terms(j, side, t, price, rate)
            target_qty = order.target_notional / price  # 全平的目标名义为 0 → 目标数量精确为 0
            qty_delta = target_qty - pos.qty
            held = pos.qty  # 成交前的持仓数量（_fill 之后 pos.qty 就是成交后的数量）
            self._fill(pos, j, t, order.kind, price, target_qty, rate, order.weight, "open" if at_open else "close")
            self._note(j, side, qty_delta, price, rate, at_open, open_price, open_target, held)
            self.counts["n_fills"] += 1

    def _fills_discrete(self, t: datetime, hour: int, *, increase: bool) -> None:
        """阶段三十三 Track 1B：离散数量成交引擎接管 AI 腿的开盘成交（逐币 minNotional / qty_step / reduceOnly 豁免，成交之后复核）。

        与连续路径同一小时顺序：``increase=False`` 只处理纯减仓 / 全平指令（``split_order`` 的新增风险部分为 0），``increase=True``
        处理其余指令（空仓开仓 / 加仓 / 反手，反手的平旧与开新在引擎里原子处理、新腿被拒时只成交平旧）。缺线与延迟顺延语义不变。"""
        dense, positions, discrete_rules = self.dense, self.positions, self.discrete
        assert discrete_rules is not None
        ready: list[tuple[int, Any]] = []
        for j in sorted(self.pending):
            order = self.pending.get(j)
            if order is None:
                continue
            if self.delay and t < order.decision_time + self.delay:
                if not increase:
                    self.n_delay_deferred += 1
                continue
            if not dense.valid[j, hour]:
                if not increase:
                    self.counts["n_deferred"] += 1
                continue
            price_open = float(dense.open[j, hour])
            open_target = order.target_notional / price_open
            pos = positions[j]
            opening = pos.qty == 0.0 or pos.qty * open_target < 0.0 or abs(open_target) > abs(pos.qty)
            if opening != increase:
                continue
            del self.pending[j]
            requested = abs((open_target - pos.qty) * price_open)
            if self._watching():
                self._discrete_requested_notional = getattr(self, "_discrete_requested_notional", 0.0) + requested
            ready.append((j, order))
        frozen = len(self.pending)
        if not ready:
            return
        self._terms_seen = {}
        terms_of = None
        if self._watching():
            def terms_of(j: int, side: int) -> tuple[float, float, bool]:
                price_open = float(dense.open[j, hour])
                out = self._terms(j, side, t, price_open, self.cost.fee_one_way)
                self._terms_seen[j] = out
                return out
        start_index = dense.hour_index(dense.start) if hour >= dense.hour_index(dense.start) else 0

        def validation_price(j: int, hour: int = hour) -> float:
            k = hour - 1
            while k >= start_index and not dense.valid[j, k]:
                k -= 1
            return float(dense.close[j, k]) if k >= start_index else float(dense.open[j, hour])

        def book(pos: bt._Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
            old_qty = pos.qty
            self._fill(pos, j, t, kind, price, target_qty, rate, weight, priced_by)
            if self._watching():
                delta = target_qty - old_qty
                open_price = float(dense.open[j, hour])
                seen = self._terms_seen.get(j)
                at_open = True if seen is None else bool(seen[2])
                self.account.note_fill(
                    self.name, dense.symbols[j], 1 if delta > 0.0 else -1, delta, price, rate, at_open, open_price,
                    abs(delta) * open_price, self.cost.fee_one_way,
                )

        before_rows = len(self.fill_rows)
        discrete_rules.fill_hour(
            hour, t, ready, positions, self.account.equity(), self.cost.fee_one_way,
            symbol_of=lambda j: dense.symbols[j], open_of=lambda j: float(dense.open[j, hour]),
            mark_of=lambda j: float(dense.open[j, hour]) if dense.valid[j, hour] else positions[j].last_price,
            validation_price=validation_price, book=book, flows=self.flow, frozen=frozen, terms_of=terms_of,
        )
        self.counts["n_fills"] += len(self.fill_rows) - before_rows

    def execution_block(self) -> dict[str, Any] | None:
        """阶段三十三 Track 1B：AI 腿离散引擎的逐币统计（关闭时 None）。"""
        if self.discrete is None:
            return None
        stats = self.discrete.symbol_stats()
        counts = {key: float(value) for key, value in self.discrete.counts.items()}
        return {
            "profile": self.rules.exchange_filter_profile, "counts": counts, "by_symbol": stats,
            "rejected_notional": float(self.discrete.counts.get("rejected_notional", 0.0)),
            "requested_notional": float(getattr(self, "_discrete_requested_notional", 0.0)),
            "rounded_notional_lost": float(self.discrete.counts.get("rounded_notional_lost", 0.0)),
            "affordability_guard": None if self.afford is None else self.afford.summary(),  # 阶段三十四 Track 1A：守卫统计块（关闭时 None）
        }

    def affordability_events(self) -> list[tuple]:
        """阶段三十四 Track 1A：守卫的逐笔事件（开关关闭时恒为空）。"""
        return [] if self.afford is None else list(self.afford.events)

    def _fill(
        self, pos: bt._Pos, j: int, t: datetime, kind: str, price: float, target_qty: float, rate: float, weight: float, priced_by: str,
    ) -> None:
        """以 ``price`` 把合约 ``j`` 的净持仓调到 ``target_qty``：平均成本口径沿用独立 AI 线的函数，成交名义 = 数量变动 × ``price``
        （计费口径），现金收支 ``已实现损益 − 费用`` 立刻记入账户。"""
        qty_delta = target_qty - pos.qty
        notional = qty_delta * price
        pnl = bt._apply_fill(pos, price, target_qty)
        fee = abs(notional) * rate
        pos.realized += pnl
        pos.fees += fee
        self.realized += pnl
        self.fees += fee
        self.flow[0] += pnl
        self.flow[1] += fee
        self.flow[2] += abs(notional)
        self.account.post(pnl - fee)
        self.fill_rows.append((t, self.dense.symbols[j], kind, price, qty_delta, notional, rate, fee, weight, priced_by))

    def on_open_reduce(self, t: datetime, i: int) -> None:
        self._fills(t, i, increase=False)

    def on_open_increase(self, t: datetime, i: int) -> None:
        self._fills(t, i, increase=True)

    def deleverage(self, t: datetime, i: int, factor: float) -> dict[str, float]:
        """主动降杠杆（阶段十二-B 2.2，由 :meth:`QuadAccount` 在 ``on_open_reduce`` 的最前面调用）：全部持仓的数量乘以 ``factor``
        （``1 − factor`` 的部分按紧急 Taker 费率落袋），该小时有有效 K 线的合约按 1H ``open`` 成交、没有的按最后有效 ``close``。
        排队中的指令不改写。返回本步的 ``{realized, fees, traded}``（初始净值单位）。"""
        hour = self.dense.hour_index(t)
        before = (self.flow[0], self.flow[1], self.flow[2])
        for j, pos in list(self.positions.items()):
            if pos.qty == 0.0:
                continue
            if self.dense.valid[j, hour]:
                price, priced_by = float(self.dense.open[j, hour]), "open"
            else:
                price, priced_by = pos.last_price, "last_close"
            self._fill(pos, j, t, DELEVERAGE, price, pos.qty * factor, self.cost.taker_one_way, pos.w_cur * factor, priced_by)
            self.n_deleverage_fills += 1
        return {"realized": self.flow[0] - before[0], "fees": self.flow[1] - before[1], "traded": self.flow[2] - before[2]}

    # ---- 钩子 4：资金费结算 ----
    def on_settled(self, t: datetime, i: int) -> None:
        """结算小时结束时仍持仓的合约 ``funding_pnl = −qty × close × rate``（正费率下多头付息；本小时开盘才建仓的仓位同样承担，
        开盘平仓的不承担；K 线无效的小时没有结算）。"""
        hour = self.dense.hour_index(t)  # 同 _fills：面板下标按时刻换算，不用账户循环的 i
        for j, pos in self.positions.items():
            rate = self.dense.funding_rate[j, hour]
            if pos.qty != 0.0 and rate == rate and rate != 0.0:
                pnl = -pos.qty * float(self.dense.close[j, hour]) * float(rate)
                pos.funding += pnl
                self.funding += pnl
                self.funding_flow += pnl
                self.account.post(pnl)

    # ---- 钩子 5：盯市、缺线保护与日界记账 ----
    def on_hour_end(self, t: datetime, i: int) -> None:
        """盯市（缺线小时沿用最后有效 ``close``）；连续 ``stale_hours`` 小时没有有效 K 线 → 按最后有效 ``close`` 强平并计 Taker 费用，
        未成交的指令作废。23:00 小时收账后让账户做 AI 腿的日界记账（``s_vol_ai`` 只用已闭合的完整日）。"""
        hour = self.dense.hour_index(t)  # 同 _fills：面板下标按时刻换算，不用账户循环的 i
        for j, pos in list(self.positions.items()):
            if self.dense.valid[j, hour]:
                pos.last_price = float(self.dense.close[j, hour])
                pos.stale = 0
            else:
                pos.stale += 1
            if pos.stale >= self.rules.stale_hours and (pos.qty != 0.0 or j in self.pending):
                if pos.qty != 0.0:
                    self._fill(pos, j, t, "stale_close", pos.last_price, 0.0, self.cost.taker_one_way, 0.0, "last_close")
                    self.counts["n_stale_closes"] += 1
                self.pending.pop(j, None)
                pos.w_cur = 0.0
        equity = self.account.equity()
        if equity > 0.0:
            self.max_mtm = max(self.max_mtm, self.gross_notional() / equity)
        if t.hour == 23:
            self.account.close_day(self)

    def result(
        self, *, start: datetime, end: datetime, timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, prefix: str = AI,
    ) -> bt.BacktestResult:
        """把本腿状态整理成与独立 AI 线同构的 :class:`src.indep_ai.backtester.BacktestResult`。

        ``ledger`` 是四支柱账户账本（:data:`QUAD_LEDGER_SCHEMA`）：本腿账本的权益 / 现金两列是账户口径，持仓与流量各列取 ``ai_*``；
        扩展腿传 ``prefix="xai_<名字>"``——流量与存量六列取自己的 ``xai_`` 列（逐小时多空腿数没有逐腿列，记 0 占位，逐笔明细在 fills 里）。
        ``identity_error`` 是本腿自己的恒等式「累计净损益 −（Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动）」的绝对值。
        """
        if prefix == AI:
            leg = ledger.select(
                "timestamp", "equity", pl.col("usdt_cash").alias("cash"), pl.col("ai_unrealized").alias("unrealized"),
                pl.col("ai_gross_notional").alias("gross_notional"), pl.col("n_ai_long").alias("n_long"), pl.col("n_ai_short").alias("n_short"),
                pl.col("ai_realized_pnl").alias("price_pnl"), pl.col("ai_funding_pnl").alias("funding_pnl"), pl.col("ai_fees").alias("fees"),
                pl.col("ai_traded_notional").alias("traded"),
            )
        else:
            leg = ledger.select(
                "timestamp", "equity", pl.col("usdt_cash").alias("cash"), pl.col(f"{prefix}_unrealized").alias("unrealized"),
                pl.col(f"{prefix}_gross_notional").alias("gross_notional"), pl.lit(0, dtype=pl.UInt32).alias("n_long"),
                pl.lit(0, dtype=pl.UInt32).alias("n_short"), pl.col(f"{prefix}_realized_pnl").alias("price_pnl"),
                pl.col(f"{prefix}_funding_pnl").alias("funding_pnl"), pl.col(f"{prefix}_fees").alias("fees"),
                pl.col(f"{prefix}_traded_notional").alias("traded"),
            )
        symbol_rows = [
            (
                self.dense.symbols[j], pos.realized, pos.funding, pos.fees,
                pos.qty * (pos.last_price - pos.avg_cost) if pos.qty != 0.0 else 0.0,
            )
            for j, pos in sorted(self.positions.items())
            if pos.qty != 0.0 or pos.realized or pos.funding or pos.fees  # 有过成交、资金费或期末仍持仓的合约
        ]
        symbols = pl.DataFrame(
            [(symbol, a, b, c, d, a + b - c + d) for symbol, a, b, c, d in symbol_rows], schema=bt.SYMBOL_SCHEMA, orient="row"
        )
        pnl = {
            "sum_price_pnl": math.fsum(leg["price_pnl"]), "sum_funding": math.fsum(leg["funding_pnl"]),
            "sum_fees": math.fsum(leg["fees"]), "unrealized_end": bt._unrealized(self.positions),
        }
        pnl["net"] = pnl["sum_price_pnl"] + pnl["sum_funding"] - pnl["sum_fees"] + pnl["unrealized_end"]
        self.counts["n_open_end"] = sum(1 for pos in self.positions.values() if pos.qty != 0.0)
        funding_filter = None  # 阶段十一资金费过滤：开关关闭时没有这个键（与独立 AI 线相同）
        if self.rules.funding_filter_24h_cap is not None:
            events = pl.DataFrame(self.filter_rows, schema=bt.FILTER_SCHEMA, orient="row")
            funding_filter = {
                "cap": self.rules.funding_filter_24h_cap, "window_hours": bt.FUNDING_FILTER_HOURS, "events": events,
                "counts": {
                    "n_blocked_open": int((events["action"] == bt.BLOCK_OPEN).sum()) if events.height else 0,
                    "n_degraded_reverse": int((events["action"] == bt.DEGRADE_REVERSE).sum()) if events.height else 0,
                    "n_missing_fallback": self.filter_fallback[0], "n_missing_would_block": self.filter_fallback[1],
                    "affected_notional": float(events["notional"].sum()) if events.height else 0.0,
                },
            }
        return bt.BacktestResult(
            start=start, end=end, cost=self.cost, rules=self.rules, ledger=leg, fills=pl.DataFrame(self.fill_rows, schema=bt.FILL_SCHEMA, orient="row"),
            symbols=symbols, equity=np.asarray(equity, dtype=float), timestamps=timestamps, counts=dict(self.counts), pnl=pnl,
            identity_error=abs(pnl["net"] - (self.realized + self.funding - self.fees + pnl["unrealized_end"])),
            max_target_leverage=self.max_target, max_mtm_leverage=self.max_mtm,
            trace=pl.DataFrame(self.trace_rows, schema=bt.TRACE_SCHEMA, orient="row"),
            funding_filter=funding_filter,
        )

    def cap_stats(self) -> dict[str, Any]:
        """2.2× 硬约束的诊断：被缩减的决策点数与被缩减掉的新开 / 加仓名义合计。"""
        return {"n_cap_decisions": self.n_cap_hours, "cap_scaled_notional": self.cap_scaled_total}

class _SmallcapFilterAudit:
    """阶段三十三 Track 1B（口径 K33-3）：规则腿交易所过滤器只读审计（零改 cta / carry / oi_rev 引擎）。

    挂在 :meth:`QuadAccount.note_fill` 上，逐笔收集三条规则腿（腿标签 cta / oi / carry）的常规成交。账户在启用审计的配置里以 USDT
    计价（``initial_equity`` = 资金档 $1,000 / $2,000 / $3,000），成交名义 ``|qty| × price`` 直接是 USDT。返工单 R1 之后的口径：

    * **规则腿逐币成交统计**（``legs``）：``n_fills`` / ``notional`` = 引擎成交探针报上来的常规成交；``n_all_fills_below_min`` /
      ``all_notional_below_min`` = **全部**成交里名义低于该币 ``min_notional`` 的笔数与名义——它含只减仓的平仓成交（真实下单走
      ``reduceOnly`` 豁免、不会被拦），且探针只报常规成交（止损 / 缺线强平这类紧急平仓与分批止盈不报），所以它只是描述量，
      **不是**被拦笔数；``step_dev`` = 数量落到 ``qty_step`` 整数倍要舍掉的名义 ``|qty − round(qty/step)×step| × price``（USDT）
      的中位 / P95 / 最大；
    * **规则腿被拦开仓**（``blocked_entries``，:meth:`blocked_trades`）：**逐笔交易表**里开仓名义 ``0 < 名义 < min_notional`` 的交易
      （CTA / OI_Rev 按 ``|qty| × entry_price``，Carry 按永续腿 ``perp_notional``）——真实离散下单下这些交易根本开不出来；逐币给
      笔数、开仓名义合计与其中期末未平仓的笔数；
    * **AI 腿**（``ai``）：唯一权威来源是 :class:`src.indep_ai.execution.DiscreteExecution` 的 ``symbol_stats()``——真实的
      ``n_rejected_min_notional``（新增风险被拒）/ ``n_rejected_min_notional_reduce``（不豁免时只减仓被拒）/ 被拒名义 / 步长舍入差额 /
      残仓小时。已经按步长取整的 AI 成交**不再**经 ``note_fill`` 混入逐币统计（取整后的数量再算 ``step_dev`` 恒为 0，只减仓的平仓
      也不该被记成「低于最小名义」）。

    ``conservative_equity``：把被 ``min_notional`` 拦下的规则腿开仓交易的完整净盈亏从账户日权益里**累计**剔除——已平仓的按离场日、
    期末未平仓的按末日一次性计入，之后的每一天都带着这笔剔除（返工前只在离场当天减一次、次日弹回，是假的 1 ~ 2 日脉冲）——
    再重算保守实盘修正夏普 / 年化 / 最大回撤；与在线离散 AI 腿合在一起给出千 U 真实可执行区间。"""

    LEGS = ("cta", "carry", "oi")  # 经 note_fill 审计的规则腿；AI 腿（ai / xai_*）的成交不走这里
    FOCUS = ("BTC/USDT:USDT", "ETH/USDT:USDT")
    IDENTITY_TOL = 1e-9  # 累计剔除之和与被拦交易净盈亏合计的恒等式容差（USDT）

    def __init__(self, profile: str, initial_equity: float) -> None:
        from . import exchange_filters as xf

        self.profile = xf.check_profile(profile)
        self.initial_equity = float(initial_equity)
        self.by_leg: dict[str, dict[str, dict[str, Any]]] = {leg: {} for leg in self.LEGS}

    def _cell(self, leg: str, symbol: str) -> dict[str, Any]:
        block = self.by_leg.setdefault(leg, {})
        if symbol not in block:
            block[symbol] = {"n_fills": 0, "notional": 0.0, "n_all_fills_below_min": 0, "all_notional_below_min": 0.0, "step_dev": []}
        return block[symbol]

    def record(
        self, leg: str, symbol: str, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float,
        ideal_notional: float, rate_maker: float,
    ) -> None:
        """一笔常规成交（与 :meth:`QuadAccount.note_fill` 同一参数）：规则腿按该币过滤器统计；AI 腿的成交不经这里（见类说明）。"""
        from . import exchange_filters as xf

        if leg not in self.LEGS:
            return  # AI 腿在线离散成交：逐币统计以 DiscreteExecution.symbol_stats() 为准，不用取整后的 note_fill 覆盖
        usd = abs(float(qty)) * float(price)
        if usd == 0.0:
            return
        sym = xf.normalize_symbol(symbol)
        filt = xf.filter_for(self.profile, sym)
        cell = self._cell(leg, sym)
        cell["n_fills"] += 1
        cell["notional"] += usd
        if usd < filt.min_notional:
            cell["n_all_fills_below_min"] += 1
            cell["all_notional_below_min"] += usd
        if filt.qty_step is not None:
            step = float(filt.qty_step)
            cell["step_dev"].append(abs(abs(qty) - round(abs(qty) / step) * step) * float(price))

    @staticmethod
    def _stats(cell: dict[str, Any]) -> dict[str, Any]:
        dev = np.asarray(cell["step_dev"], dtype=np.float64)
        return {
            "n_fills": int(cell["n_fills"]), "notional": float(cell["notional"]),
            "n_all_fills_below_min": int(cell["n_all_fills_below_min"]), "all_notional_below_min": float(cell["all_notional_below_min"]),
            "n_step_rounded": int(dev.size),
            "step_dev_median": float(np.median(dev)) if dev.size else None,
            "step_dev_p95": float(np.percentile(dev, 95)) if dev.size else None,
            "step_dev_max": float(dev.max()) if dev.size else None,
        }

    @staticmethod
    def _sum(cells: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
        """跨币种相加：计数键（``n_*`` / ``residual_hours``）按整数、名义键按 ``math.fsum``。"""
        out: dict[str, Any] = {}
        for key in keys:
            values = [cell.get(key) or 0 for cell in cells]
            out[key] = int(sum(int(value) for value in values)) if key.startswith("n_") or key == "residual_hours" else math.fsum(float(value) for value in values)
        return out

    @classmethod
    def _focus(cls, per: Mapping[str, Mapping[str, Any]], *, additive: Sequence[str]) -> dict[str, Any]:
        """单列 BTC / ETH、其余汇总：``additive`` 是可以跨币种相加的键（计数与名义）。"""
        others = [cell for sym, cell in per.items() if sym not in cls.FOCUS]
        everything = list(per.values())
        return {
            "BTC": per.get(cls.FOCUS[0]), "ETH": per.get(cls.FOCUS[1]),
            "other": {**cls._sum(others, additive), "n_symbols": len(others)},
            "total": {**cls._sum(everything, additive), "n_symbols": len(everything)},
        }

    AI_ADDITIVE: tuple[str, ...] = (
        "n_orders", "n_filled", "n_rejected_min_notional", "n_rejected_min_notional_reduce", "rejected_notional", "rounded_notional_lost",
        "n_step_rounded", "residual_hours",
    )

    def blocked_trades(self, trades: Mapping[str, Any]) -> list[dict[str, Any]]:
        """规则腿逐笔交易里开仓名义 ``0 < 名义 < 该币 min_notional`` 的交易（真实离散下单下开不出来的那些）：逐笔带完整净盈亏、
        离场日与是否期末未平仓。``trades`` 是 ``{"cta": 表, "oi": 表, "carry": 表}``（缺的腿跳过）。"""
        from . import exchange_filters as xf

        out: list[dict[str, Any]] = []

        def note(leg: str, symbol: str, entry_time: Any, exit_time: Any, entry_notional: float, net_pnl: float, is_open: bool) -> None:
            sym = xf.normalize_symbol(symbol)
            filt = xf.filter_for(self.profile, sym)
            if entry_notional <= 0.0 or entry_notional >= filt.min_notional:
                return
            if not math.isfinite(net_pnl):
                raise ValueError(f"{leg} {sym} 开仓 {entry_time} 的交易净盈亏不是有限数（{net_pnl!r}），保守修正拒绝继续")
            out.append({
                "leg": leg, "symbol": sym, "entry_time": entry_time, "exit_time": exit_time, "entry_notional": float(entry_notional),
                "net_pnl": float(net_pnl), "is_open": bool(is_open),
            })

        for leg in ("cta", "oi"):
            table = trades.get(leg)
            if table is None or not table.height:
                continue
            for row in table.select("symbol", "entry_time", "exit_time", "qty", "entry_price", "price_pnl", "funding_pnl", "fee_open", "fee_exit", "is_open").iter_rows(named=True):
                net = float(row["price_pnl"] or 0.0) + float(row["funding_pnl"] or 0.0) - float(row["fee_open"] or 0.0) - float(row["fee_exit"] or 0.0)
                note(leg, row["symbol"], row["entry_time"], row["exit_time"], abs(float(row["qty"])) * float(row["entry_price"]), net, bool(row["is_open"]))
        carry = trades.get("carry")
        if carry is not None and carry.height:
            for row in carry.select("perp_symbol", "entry_time", "exit_time", "perp_notional", "net_pnl", "is_open").iter_rows(named=True):
                note("carry", row["perp_symbol"], row["entry_time"], row["exit_time"], abs(float(row["perp_notional"])), float(row["net_pnl"]), bool(row["is_open"]))
        return out

    @classmethod
    def _blocked_summary(cls, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def agg(part: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            return {"n": len(part), "notional": float(math.fsum(float(item["entry_notional"]) for item in part)), "n_open": sum(1 for item in part if item["is_open"])}
        others = [item for item in items if item["symbol"] not in cls.FOCUS]
        return {"BTC": agg([item for item in items if item["symbol"] == cls.FOCUS[0]]), "ETH": agg([item for item in items if item["symbol"] == cls.FOCUS[1]]),
                "other": {**agg(others), "n_symbols": len({item["symbol"] for item in others})}, "total": agg(items)}

    def summary(self, *, ai_by_symbol: Mapping[str, Any] | None = None, trades: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """审计块：规则腿逐腿 × 逐币的成交统计与被拦开仓（``trades`` 给出逐笔交易表）；AI 腿另附离散引擎的逐币统计（若给出）。"""
        out: dict[str, Any] = {"profile": self.profile, "initial_equity": self.initial_equity, "legs": {}, "ai": None}
        blocked = self.blocked_trades(trades or {})
        keys = ("n_fills", "notional", "n_all_fills_below_min", "all_notional_below_min", "n_step_rounded")
        for leg, block in self.by_leg.items():
            per = {sym: self._stats(cell) for sym, cell in sorted(block.items())}
            focus = self._focus(per, additive=keys)
            for name in ("other", "total"):
                total_notional = float(focus[name]["notional"])
                focus[name]["below_min_share"] = focus[name]["all_notional_below_min"] / total_notional if total_notional > 0.0 else None
            focus["symbols"] = per
            focus["blocked_entries"] = self._blocked_summary([item for item in blocked if item["leg"] == leg])
            out["legs"][leg] = focus
        if ai_by_symbol is not None:
            per = {str(sym): dict(stats) for sym, stats in sorted(ai_by_symbol.items())}
            out["ai"] = {"source": "DiscreteExecution.symbol_stats()", **self._focus(per, additive=self.AI_ADDITIVE), "symbols": per}
        return out

    def conservative_equity(
        self, ledger: pl.DataFrame, trades: Mapping[str, Any], *, initial_equity: float, btc_ret: Any = None,
    ) -> dict[str, Any]:
        """保守实盘修正（口径 K33-3）：规则腿逐笔交易里开仓名义低于该币 ``min_notional`` 的交易整笔剔除——**严格累计**：已平仓的按
        离场日把完整净盈亏从账户日权益里扣掉，期末未平仓的（``is_open`` 或没有离场时间、开仓日在窗口内）按末日计入，之后的每一天
        都带着这笔剔除；末日累计剔除必须等于被拦交易净盈亏合计（恒等式误差 ≤ :data:`IDENTITY_TOL`）。任一日修正净值 ≤ 0 如实记
        ``insolvent``（破产），夏普 / 年化 / 回撤记 ``None``，不拿负净值去算复利年化。"""
        removed_all = self.blocked_trades(trades)
        dates, daily = cm.daily_equity(ledger["timestamp"], ledger["equity"].to_numpy())
        day_list = [d for d in dates.to_list()]
        if not day_list:
            return {"n_blocked_rule_trades": 0, "n_open_removed": 0, "removed_net_pnl": 0.0, "removed_share_of_total_pnl": None, "blocked_trades": [],
                    "removed_cumulative_end": 0.0, "identity_error": 0.0, "insolvent": False, "conservative": {"total_return": None, "ann_return": None, "sharpe": None, "max_drawdown": None},
                    "original": {"total_return": None, "ann_return": None, "sharpe": None, "max_drawdown": None}}
        index_of_day = {day: k for k, day in enumerate(day_list)}
        first_day, last_day = day_list[0], day_list[-1]
        removed: list[dict[str, Any]] = []
        removed_by_day: dict[Any, float] = {}
        n_open_removed = 0
        for item in removed_all:
            entry_time, exit_time, is_open = item["entry_time"], item["exit_time"], bool(item["is_open"])
            entry_date = entry_time.date() if hasattr(entry_time, "date") else None
            record = {**item, "entry_time": str(entry_time), "exit_time": None if is_open or exit_time is None else str(exit_time)}
            if is_open or exit_time is None:  # 期末未平仓：开仓日在窗口内才有「末日」可记
                if entry_date is None or not (first_day <= entry_date <= last_day):
                    continue
                day, record["removed_on"] = last_day, "last_day"
                n_open_removed += 1
            else:
                day = exit_time.date()
                if day not in index_of_day:
                    raise ValueError(f"{item['leg']} {item['symbol']} 开仓 {entry_time} 的被拦交易离场日 {day} 不在账本日历 [{first_day}, {last_day}] 内，保守修正拒绝继续")
                record["removed_on"] = str(day)
            removed.append(record)
            removed_by_day[day] = removed_by_day.get(day, 0.0) + float(item["net_pnl"])
        corrected: list[float] = []
        cumulative = 0.0
        for day, value in zip(day_list, daily, strict=True):
            cut = removed_by_day.get(day)
            if cut is not None:
                cumulative += cut
            corrected.append(float(value) - cumulative)
        removed_total = math.fsum(float(item["net_pnl"]) for item in removed)
        identity_error = abs(cumulative - removed_total)
        if identity_error > self.IDENTITY_TOL:
            raise AssertionError(f"保守修正的累计剔除 {cumulative!r} 与被拦交易净盈亏合计 {removed_total!r} 不等（误差 {identity_error}）")
        corrected_arr = np.asarray(corrected, dtype=np.float64)
        insolvent = bool(np.any(corrected_arr <= 0.0))  # 只说修正序列：原始读数是否破产由它自己的序列判断（二次返工 V2-P1-4）
        original_arr = np.asarray(daily, dtype=np.float64)

        def metrics(series: np.ndarray) -> dict[str, Any]:
            # 二次返工 V2-P1-4：按**传入序列自身**判断破产——修正序列资不抵债时不得顺带把正常的 ``original`` 指标也置空
            if bool(np.any(series <= 0.0)) or series.size == 0:
                return {"total_return": None, "ann_return": None, "sharpe": None, "max_drawdown": None}
            prev = np.r_[initial_equity, series[:-1]]
            returns = series / prev - 1.0
            running = np.maximum.accumulate(series)
            return {
                "total_return": float(series[-1] / initial_equity - 1.0),
                "ann_return": float((series[-1] / initial_equity) ** (365.0 / max(1, series.size)) - 1.0),
                "sharpe": float(bt.sharpe_of(returns)), "max_drawdown": float((series / running - 1.0).min()),
            }

        total_pnl = float(ledger["equity"][-1]) - float(initial_equity) if ledger.height else 0.0
        by_leg: dict[str, dict[str, Any]] = {}
        for item in removed:
            part = by_leg.setdefault(item["leg"], {"n": 0, "net_pnl": 0.0})
            part["n"] += 1
            part["net_pnl"] += float(item["net_pnl"])
        return {
            "n_blocked_rule_trades": len(removed), "n_open_removed": n_open_removed,
            "removed_net_pnl": removed_total, "removed_by_leg": by_leg,
            "removed_share_of_total_pnl": removed_total / total_pnl if total_pnl != 0.0 else None,
            "blocked_trades": removed, "removed_cumulative_end": cumulative, "identity_error": identity_error, "insolvent": insolvent,
            "conservative": metrics(corrected_arr), "original": metrics(original_arr),
        }


class QuadAccount(tp.TriPillarAccount):
    """四支柱统一账户：三支柱账户 + 第 4 条 AI 腿（``s_vol_source`` 固定为 ``account``）。

    ``ai`` 为 ``None`` 即不挂 AI 腿（``Q0``）：此时每一个钩子、每条公式都直接走
    :class:`src.portfolio.tri_pillar.TriPillarAccount` 的原样，账本逐位相同。挂了 AI 腿之后：六个小时钩子在原顺序的末位驱动 AI 腿；
    资产负债表、期货保证金率与 30% 保证金警戒把 AI 腿的永续浮盈与名义一并计入；三条规则腿的账户级额度都扣掉 AI 腿
    （已持仓 + 仍在排队的开仓 / 加仓）；AI 腿决策点排完队后由 :meth:`cap_factor` 给出 2.2× 硬约束下的缩减系数；账本多出 ``ai_*`` 各列。
    """

    def __init__(
        self, carry: cb.CarryEngine, params: cb.AccountParams, oi: Any = None, ai: AiLeg | None = None, *, n_hours: int | None = None,
        guard: MarginGuard | None = None, netting: bool = False, fill_model: BarTouchFillModel | None = None, regime_overlay: Any = None,
        extra_ai_legs: Sequence[tuple[str, AiLeg]] = (),
        spot_collateral_ratio: float = 0.0,
        carry_enabled: bool = True,
        smallcap_filter_profile: str | None = None,
    ) -> None:
        # 阶段二十四 Track 3：regime_overlay 是阶段二十四 Track 2 的纯规则外部体制叠加（缺省 None = 关闭，原样转给三支柱账户）
        super().__init__(
            carry, params, oi, s_vol_source=tp.S_VOL_SOURCES[0], n_hours=n_hours, regime_overlay=regime_overlay, carry_enabled=carry_enabled
        )
        self.ai = ai
        # 阶段三十三 Track 1B（口径 K33-3）：非 None 时 note_fill 上挂载规则腿交易所过滤审计（只读；审计逻辑在各支柱引擎外，零改引擎）
        if smallcap_filter_profile is not None:
            from . import exchange_filters as _xf  # 包内导入（模块在本包内）
            if smallcap_filter_profile not in _xf.PROFILES:
                raise ValueError(f"smallcap_filter_profile 只能是 {sorted(_xf.PROFILES)} 之一或 None，得到 {smallcap_filter_profile!r}")
        self.smallcap_filter_profile = smallcap_filter_profile
        self.filter_audit: _SmallcapFilterAudit | None = (
            None if smallcap_filter_profile is None else _SmallcapFilterAudit(smallcap_filter_profile, params.initial_equity)
        )
        # 阶段二十七 Track 3：统一保证金账户的现货质押折算比例（缺省 0.0 = Classic 分离钱包；为 0 时下面每一个相关方法都走原式，逐位不变）
        self.spot_collateral_ratio = check_spot_collateral_ratio(spot_collateral_ratio)
        # 阶段二十五：扩展 AI 腿（缺省空 = 阶段二十四逐位相同）。全部 AI 腿与规则腿共用同一份现金与保证金池、同一个 2.2× 上限、
        # 同一个盘后保证金警戒、同一份轧差与 Maker 模型；钩子顺序 = 主腿之后按声明顺序。
        self.extra_ai: tuple[tuple[str, AiLeg], ...] = tuple(extra_ai_legs)
        if self.extra_ai and ai is None:
            raise ValueError("extra_ai_legs 需要先有主 AI 腿（ai）：扩展腿是在主腿之上再挂的独立 AI 腿")
        seen: set[str] = set()
        for name, leg in self.extra_ai:
            check_xai_name(name)
            if name in seen:
                raise ValueError(f"extra_ai_legs 的名字重复：{name!r}")
            seen.add(name)
            if not isinstance(leg, AiLeg):
                raise ValueError(f"extra_ai_legs[{name}] 必须是 AiLeg 实例，得到 {type(leg).__name__}")
            if leg.name != name:  # 腿自己的标签必须与登记的名字一致（日权益序列 / 账本列 / 轧差与触价记账都按名字找）
                raise ValueError(f"extra_ai_legs[{name}] 的腿标签是 {leg.name!r}，与登记的名字不一致（构造 AiLeg 时传 name=...）")
        self._ai_points: list[float] = []  # AI 腿归因日收益按日复利还原的「权益」序列（组合波动缩放只读已闭合的日子）
        self._ai_pnl_prev = 0.0  # 上一日收盘时 AI 腿的累计损益（含浮动）
        self._ai_day_close = params.initial_equity  # 上一日收盘的账户总权益（首日的前值取初始净值）
        self._ai_day_full = False  # 当前自然日是否从 00:00 起完整落在窗口里
        # 扩展腿各自的日界记账状态（与主腿同一组口径，每腿一份：23:00 收账时各腿被盯市的先后不同，分母各记各的）
        self._extra_ai_points: dict[str, list[float]] = {name: [] for name, _ in self.extra_ai}
        self._extra_ai_pnl_prev: dict[str, float] = dict.fromkeys(self._extra_ai_points, 0.0)
        self._extra_ai_day_close: dict[str, float] = dict.fromkeys(self._extra_ai_points, params.initial_equity)
        # 阶段十二-B 2.2：guard 为 None（缺省 carry_only）时以下状态全程不被读写，每个钩子都走阶段十二-A 的原样
        self.guard = guard if guard is not None and guard.active else None
        self._pending_deleverage: dict[str, Any] | None = None  # 盘后触发、等下一小时开盘执行的那一次降杠杆
        self.deleverage_rows: list[dict[str, Any]] = []  # 每执行一次降杠杆记一行（盘后取值、减仓系数、四条腿各自的落袋损益 / 费用 / 成交名义）
        self._oi_deleverage: dict[tuple[str, datetime], list[tuple[datetime, float, float, float, float]]] = {}  # OI_Rev 降杠杆的侧账
        # 阶段二十四 Track 3：跨支柱内部轧差（缺省关闭）与 maker 档的触价撮合模型（缺省 None = ideal）；两者都关闭时以下状态全程不被读写
        self.netting = bool(netting)
        self.fill_model = fill_model
        self.open_fills: list[tuple[str, float, float, float, str]] = []  # 本小时按开盘价成交的常规单 (合约, 带符号数量, 价格, 费率, 腿)
        self.netting_rebate_now = self.netting_saved_now = 0.0
        self.netting_rebate_total = self.netting_saved_total = 0.0
        self.n_netting_hours = self.n_netting_symbol_hours = 0
        self.netting_saved_by_legs: dict[str, float] = {}  # 「买侧腿 × 卖侧腿」→ 累计节省名义
        self.fill_counts: dict[str, dict[str, float]] = {leg: dict.fromkeys(FILL_STAT_KEYS, 0) for leg in QUAD_PILLARS}
        self.fill_counts.update({name: dict.fromkeys(FILL_STAT_KEYS, 0) for name, _ in self.extra_ai})  # 扩展腿的触价计数（挂了才有键）

    # ---- 阶段二十四 Track 3：成交探针（三条规则腿的引擎只在 watch_fills 为真时调用）----
    @property
    def watch_fills(self) -> bool:
        """轧差、触价撮合模型或阶段三十三 Track 1B 的过滤器审计（``smallcap_filter_profile``）打开时为真：引擎据此决定是否向账户
        问成交价 / 报成交；为假时引擎一个比特都不变。"""
        return self.netting or self.fill_model is not None or self.smallcap_filter_profile is not None

    def _hour_of(self, t: datetime) -> int:
        return int(round((t - self.carry.bars.start).total_seconds() / 3600.0))

    def fill_terms(
        self, leg: str, symbol: str, side: int, t: datetime, price: float, rate: float, rate_taker: float, *, spot: bool = False,
    ) -> tuple[float, float, bool]:
        """一笔常规开盘成交在触价模型下的 ``(成交价, 费率, 是否按开盘价成交)``；没有模型时原样返回。"""
        if self.fill_model is None:
            return price, rate, True
        return self.fill_model.terms(symbol, side, self._hour_of(t), price, rate, rate_taker, spot=spot)

    def note_fill(
        self, leg: str, symbol: str, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float,
        ideal_notional: float, rate_maker: float,
    ) -> None:
        """一笔常规成交成交之后：触价模型的逐腿计数（名义 / Maker 与回退的笔数与费用 / 逆向滑点）；轧差打开且按开盘价成交时进本小时的配对池。

        ``ideal_notional`` 是这一笔单若按 ``open_price`` 以 Maker 成交时的名义（按名义下单的开仓单 = 目标名义；按数量成交的平仓单 =
        ``|qty| × open_price``）：「相对理想 Maker 多付的手续费」以它为基准。"""
        if qty == 0.0:
            return
        if self.fill_model is not None:
            row = self.fill_counts[leg]
            row["n_regular"] += 1
            row["notional_regular"] += abs(qty) * price  # 名义按成交价计（回退时数量按成交价重算，名义不变）
            row["ideal_fee_notional"] += ideal_notional * rate_maker  # 同一笔单若按开盘价以 Maker 成交本该付的手续费
            if at_open:
                row["n_maker"] += 1
                row["notional_maker"] += abs(qty) * price
                row["maker_fee_notional"] += abs(qty) * price * rate
            else:
                row["n_taker_fallback"] += 1
                row["notional_taker_fallback"] += abs(qty) * price
                row["fallback_fee_notional"] += abs(qty) * price * rate
                row["adverse_slippage_notional"] += (price - open_price) * qty  # 买入在更高的 close / 卖出在更低的 close 成交为正（不利）
        if self.filter_audit is not None:  # 阶段三十三 Track 1B：逐腿 × 逐币过滤器审计（只读；不改任何成交）
            self.filter_audit.record(leg, symbol, side, qty, price, rate, at_open, open_price, ideal_notional, rate_maker)
        if self.netting and at_open:
            self.open_fills.append((symbol, side * abs(qty), price, rate, leg))

    def _settle_netting(self) -> None:
        """本小时全部四条腿的开盘成交结束之后：逐合约配对买单与卖单，``Q_match = min(Q+, Q-)`` 的部分按保守公式返还手续费。

        ``rebate = 2 × Q_match × P × min(r̄+, r̄-)``（``r̄`` 是该侧成交量加权费率）直接计入 ``usdt_cash``；同一合约同一撮合小时的开盘成交必然
        同价，不同价即报错（账本有问题，结论作废）。"""
        buys: dict[str, list[tuple[float, float, float, str]]] = {}
        sells: dict[str, list[tuple[float, float, float, str]]] = {}
        for symbol, qty, price, rate, leg in self.open_fills:
            (buys if qty > 0.0 else sells).setdefault(symbol, []).append((abs(qty), price, rate, leg))
        self.open_fills = []
        rebate = saved = 0.0
        for symbol, items in buys.items():
            other = sells.get(symbol)
            if not other:
                continue
            q_plus, q_minus = math.fsum(item[0] for item in items), math.fsum(item[0] for item in other)
            matched = min(q_plus, q_minus)
            if matched <= 0.0:
                continue
            prices = [item[1] for item in (*items, *other)]
            if max(prices) != min(prices):
                raise RuntimeError(f"内部轧差：{symbol} 在同一撮合小时的开盘成交不同价（{min(prices)} ~ {max(prices)}），账本有问题，结论作废")
            price = prices[0]
            r_plus = math.fsum(q * r for q, _, r, _ in items) / q_plus
            r_minus = math.fsum(q * r for q, _, r, _ in other) / q_minus
            part = 2.0 * matched * price
            rebate += part * min(r_plus, r_minus)
            saved += part
            key = "+".join(sorted({leg for *_, leg in items})) + "×" + "+".join(sorted({leg for *_, leg in other}))
            self.netting_saved_by_legs[key] = self.netting_saved_by_legs.get(key, 0.0) + part
            self.n_netting_symbol_hours += 1
        if rebate != 0.0:
            self.post(rebate)
        self.netting_rebate_now, self.netting_saved_now = rebate, saved
        self.netting_rebate_total += rebate
        self.netting_saved_total += saved
        if saved > 0.0:
            self.n_netting_hours += 1

    def _netting_columns(self) -> dict[str, Any]:
        return {"netting_notional_saved": self.netting_saved_now, "netting_fee_rebate": self.netting_rebate_now}

    def netting_stats(self) -> dict[str, Any]:
        """本场轧差的汇总（打开时才有）：返还手续费、节省名义、有配对的小时数与合约小时数、按「买侧腿 × 卖侧腿」的节省名义。"""
        return {
            "fee_rebate": self.netting_rebate_total, "notional_saved": self.netting_saved_total,
            "n_hours_with_netting": self.n_netting_hours, "n_symbol_hours": self.n_netting_symbol_hours,
            "notional_saved_by_legs": dict(sorted(self.netting_saved_by_legs.items())),
        }

    def fill_stats(self) -> dict[str, Any]:
        """触价撮合模型逐腿（另加四腿合计 ``total``）的披露：常规单笔数与名义、Maker 成交率（按笔数 / 按名义）、回退 Taker 的逆向滑点（bps）、
        相对理想 Maker 多付的手续费。"""
        def block(row: dict[str, float]) -> dict[str, Any]:
            n, notional = row["n_regular"], row["notional_regular"]
            return {
                **row,
                "maker_fill_rate_by_count": row["n_maker"] / n if n else None,
                "maker_fill_rate_by_notional": row["notional_maker"] / notional if notional else None,
                "adverse_slippage_bps": row["adverse_slippage_notional"] / notional * 1e4 if notional else None,
                "fee_paid_notional": row["maker_fee_notional"] + row["fallback_fee_notional"],
                "extra_fee_vs_ideal": row["maker_fee_notional"] + row["fallback_fee_notional"] - row["ideal_fee_notional"],
            }

        out = {leg: block(row) for leg, row in self.fill_counts.items()}
        total = {key: math.fsum(row[key] for row in self.fill_counts.values()) for key in FILL_STAT_KEYS}
        out["total"] = block(total)
        return out

    # ---- 现金与权益 ----
    def ai_legs(self) -> tuple[AiLeg, ...]:
        """全部 AI 腿（主腿在前、扩展腿按声明顺序；不挂主腿时为空）。"""
        return () if self.ai is None else (self.ai, *(leg for _, leg in self.extra_ai))

    def ai_unrealized(self) -> float:
        return math.fsum(leg.unrealized() for leg in self.ai_legs())

    def ai_gross_notional(self) -> float:
        return math.fsum(leg.gross_notional() for leg in self.ai_legs())

    def ai_reserved_gross(self) -> float:
        """三条规则腿的账户级额度里要扣掉的 AI 名义（每条 AI 腿已持仓 + 仍在排队的开仓 / 加仓之和）；不挂 AI 腿时为 0。"""
        return math.fsum(leg.reserved_gross() for leg in self.ai_legs())

    def _extra_upnl(self) -> float:
        return super()._extra_upnl() if self.ai is None else super()._extra_upnl() + self.ai_unrealized()

    def _extra_gross(self) -> float:
        return super()._extra_gross() if self.ai is None else super()._extra_gross() + self.ai_gross_notional()

    def equity(self) -> float:
        """总权益 = USDT 现金 + 现货市值 + Carry 空头浮盈 + CTA 多空浮盈 + OI_Rev 多空浮盈 + 全部 AI 腿浮盈。"""
        return super().equity() if self.ai is None else super().equity() + self.ai_unrealized()

    def futures_equity(self) -> float:
        """期货保证金权益 = USDT 现金 + 全部永续腿的浮盈（Classic，缺省）；统一保证金的只读参考另加 ``spot_collateral_ratio × 现货市值``。"""
        base = super().futures_equity() if self.ai is None else super().futures_equity() + self.ai_unrealized()
        if self.spot_collateral_ratio == 0.0:
            return base
        return base + self.spot_collateral_ratio * self.carry.spot_market_value()

    def current_perp_leverage(self) -> float:
        """阶段二十七 Track 3 的账户协议（Carry 机会型副档的放行闸）：开盘前全账户**已持**永续总名义（Carry 空头 + CTA + OI_Rev + 全部 AI 腿）
        ÷ 当前 ``futures_equity()``；分母不为正记 ``inf``。只读已持仓，不含任何仍在排队的指令。"""
        equity = self.futures_equity()
        return math.inf if equity <= 0.0 else (self.carry.perp_gross_notional() + self._extra_gross()) / equity

    def new_perp_room(self) -> float:
        """账户级上限下 Carry 还能新开的永续名义（Classic 时与三支柱账户逐位相同；统一保证金参考下买现货只占用 ``(1 − ratio) × 名义``）。"""
        if self.spot_collateral_ratio == 0.0:
            return super().new_perp_room()
        return cb.perp_room(
            self.futures_equity(), self.carry.perp_gross_notional(), self._extra_gross(), self.params.max_futures_leverage,
            self.carry.cost, min(self.carry.rules.entry_basis_min, 0.0), self.spot_collateral_ratio,
        )

    # ---- 规则腿的账户级额度（扣掉 AI 腿；公式其余部分与三支柱账户逐项相同）----
    def cta_leverage_cap(self) -> float:
        if self.ai is None:
            return super().cta_leverage_cap()
        leverage, equity = self.params.max_futures_leverage, self.equity()
        room = (
            leverage * self.futures_equity() - self.carry.perp_gross_notional() - self.oi_gross_notional() - self.oi_pending_gross()
            - self.ai_reserved_gross()
        )
        fee = self.cta.fee if self.cta is not None else 0.0
        return max(room, 0.0) / ((1.0 + leverage * fee) * equity) if equity > 0.0 else 0.0

    def oi_leverage_cap(self, engine: Any) -> float:
        if self.ai is None:
            return super().oi_leverage_cap(engine)
        leverage, equity = self.params.max_futures_leverage, self.equity()
        blocked = (
            self.carry.perp_gross_notional() + self.carry_pending_gross() + self.cta_gross_notional() + self.cta_pending_gross()
            + self.ai_reserved_gross()
        )
        return max(leverage * self.futures_equity() - blocked, 0.0) / ((1.0 + leverage * engine.fee) * equity) if equity > 0.0 else 0.0

    # ---- AI 腿的协议 ----
    def vol_points(self, leg: AiLeg | None = None) -> list[float]:
        """AI 腿组合波动缩放读的序列：本腿（``leg`` 为 None 即主腿）自身归因日收益 ``r,d`` 按日复利还原（口径见模块文档第 3 条）。"""
        if leg is None or leg is self.ai:
            return self._ai_points
        return self._extra_ai_points[leg.name]

    def close_day(self, leg: AiLeg) -> None:
        """AI 腿的日界记账（23:00 小时收账后由各 AI 腿调用，只动本腿的序列）：``r,d = 本腿当日损益 / 前一日收盘账户总权益``；
        不从 00:00 起的头一天不算。主腿维持阶段十二-A 的原状态；每条扩展腿各记各的前值与分母（各腿被盯市的先后不同）。"""
        pnl = leg.realized + leg.funding - leg.fees + bt._unrealized(leg.positions)
        if leg is self.ai:
            if self._ai_day_full:
                base = self._ai_points[-1] if self._ai_points else self.params.initial_equity
                self._ai_points.append(base * (1.0 + (pnl - self._ai_pnl_prev) / self._ai_day_close))
            self._ai_pnl_prev = pnl
            self._ai_day_close = self.equity()
            return
        points = self._extra_ai_points[leg.name]
        if self._ai_day_full:
            base = points[-1] if points else self.params.initial_equity
            points.append(base * (1.0 + (pnl - self._extra_ai_pnl_prev[leg.name]) / self._extra_ai_day_close[leg.name]))
        self._extra_ai_pnl_prev[leg.name] = pnl
        self._extra_ai_day_close[leg.name] = self.equity()

    def cap_factor(self, leg: AiLeg, plan: CapPlan) -> float:
        """2.2× 硬约束下 AI 腿（主腿或任一扩展腿）当次新开 / 加仓的缩减系数 ``f``（没有新开 / 加仓时为 1）。

        成交后须满足 ``其它腿（已持仓 + 仍在排队的开仓）+ 本腿成交后总名义 <= leverage × 成交后的 Futures_Equity``，左右两边都是
        ``f`` 的线性函数，解出 ``f`` 后截到 ``[0, 1]``。**其它 AI 腿的已持仓与仍在排队的开仓名义一并扣掉**（否则两条腿各自独立拿额度
        会顶破 2.2×）；成交后的期货保证金权益要扣掉本小时全部排队开仓的费用，以及同小时仍在排队的 Carry 新开配对买现货占用的现金
        （现货市值不计入 Futures_Equity，与 :func:`src.carry.backtester.perp_room` 对 Carry 自己新开的处理同一口径）；规则三腿排在
        AI 腿前面决策，它们仍在排队的开仓在这里都已计入名义。
        """
        if plan.new_gross <= 0.0:
            return 1.0
        leverage, fee = self.params.max_futures_leverage, leg.cost.fee_one_way
        carry_pending, cta_pending, oi_pending = self.carry_pending_gross(), self.cta_pending_gross(), self.oi_pending_gross()
        others = (
            self.carry.perp_gross_notional() + carry_pending + self.cta_gross_notional() + cta_pending + self.oi_gross_notional() + oi_pending
        )
        if any(leg is other for other in self.ai_legs()):  # 本腿是账户自己的 AI 腿：其余 AI 腿（已持仓 + 排队开仓名义）一并扣掉，
            others += math.fsum(other.reserved_gross() for other in self.ai_legs() if other is not leg)  # 否则两条腿各自独立拿额度会顶破 2.2×
        # （外来 leg 只出现在单测的假腿里：plan.fixed_gross 已含它的持仓，维持阶段十二-A 的公式不变。）
        cost = self.carry.cost
        spot_use = 1.0 + cost.spot_one_way + cost.fee_perp_one_way  # 买现货对期货保证金权益的占用（Classic：现货市值不计入）
        if self.spot_collateral_ratio != 0.0:  # 阶段二十七 Track 3：统一保证金参考下只占用 (1 − ratio) × 名义
            spot_use = 1.0 - self.spot_collateral_ratio + cost.spot_one_way + cost.fee_perp_one_way
        reserved = (  # 排队中的规则腿开仓成交后对期货保证金权益的压缩
            carry_pending * spot_use
            + cta_pending * (self.cta.fee if self.cta is not None else 0.0)
            + oi_pending * (self.oi.fee if self.oi is not None else 0.0)
        )
        room = leverage * (self.futures_equity() - reserved) - others - plan.fixed_gross - leverage * fee * plan.fixed_traded
        return min(1.0, max(0.0, room / (plan.new_gross + leverage * fee * plan.new_traded)))

    # ---- 小时钩子：先规则三腿（三支柱账户的原顺序），最后主 AI 腿与各扩展腿（按声明顺序）----
    def on_hour_begin(self, t: datetime, i: int) -> None:
        super().on_hour_begin(t, i)
        if self.ai is not None:
            if t.hour == 0 or i == 0:
                self._ai_day_full = t.hour == 0
            self.ai.on_hour_begin(t, i)
            for _, leg in self.extra_ai:
                leg.on_hour_begin(t, i)
        if self.netting:  # 阶段二十四 Track 3 (B)：本小时的开盘成交池清空
            self.open_fills = []
            self.netting_rebate_now = self.netting_saved_now = 0.0

    def on_decided(self, t: datetime, i: int) -> None:
        super().on_decided(t, i)
        if self.ai is not None:
            self.ai.on_decided(t, i)
            for _, leg in self.extra_ai:
                leg.on_decided(t, i)

    def on_open_reduce(self, t: datetime, i: int) -> None:
        if self._pending_deleverage is not None:
            self._deleverage(t, i)
        super().on_open_reduce(t, i)
        if self.ai is not None:
            self.ai.on_open_reduce(t, i)
            for _, leg in self.extra_ai:
                leg.on_open_reduce(t, i)

    def on_open_increase(self, t: datetime, i: int) -> None:
        super().on_open_increase(t, i)
        if self.ai is not None:
            self.ai.on_open_increase(t, i)
            for _, leg in self.extra_ai:
                leg.on_open_increase(t, i)
        if self.netting:  # 阶段二十四 Track 3 (B)：全部腿本小时的开盘成交全部结束，配对并把返还的手续费记入现金
            self._settle_netting()

    def on_settled(self, t: datetime, i: int) -> None:
        super().on_settled(t, i)
        if self.ai is not None:
            self.ai.on_settled(t, i)
            for _, leg in self.extra_ai:
                leg.on_settled(t, i)

    def on_hour_end(self, t: datetime, i: int) -> None:
        """盘后：Carry 盯市与缺线保护 → OI 盯市与缺线保护 → 主 AI 与各扩展腿盯市与缺线保护 → 记一行账本（含保证金警戒检查；
        ``all_perp_deleverage`` 模式下另按杠杆条件检查并登记下一小时开盘的降杠杆）。统一保证金参考（``spot_collateral_ratio`` 非零）打开时
        账本行的 ``futures_equity`` / ``margin_ratio`` 读折算后的权益（阶段二十七 Track 3）。"""
        if self.ai is None and self.guard is None and not self.netting and self.spot_collateral_ratio == 0.0:
            return super().on_hour_end(t, i)
        if self.carry_enabled:  # 阶段三十三 Track 1A（口径 K33-1）：carry.enabled = false 时跳过 Carry 钩子
            self.carry.on_hour_end(t, i)
        if self.oi is not None:
            self.oi.on_hour_end(t, i)
        if self.ai is not None:
            self.ai.on_hour_end(t, i)
            for _, leg in self.extra_ai:
                leg.on_hour_end(t, i)
        row: dict[str, Any] = {
            "timestamp": t,
            **cb.settle_hour(
                self.carry, usdt_cash=self.usdt_cash, extra_upnl=self._extra_upnl(), extra_gross=self._extra_gross(),
                spot_collateral=self.spot_collateral_ratio * self.carry.spot_market_value() if self.spot_collateral_ratio != 0.0 else 0.0,
            ),
            **self._cta_columns(),
            **self._oi_columns(),
            **({} if self.ai is None else self._ai_columns()),
            **(self._netting_columns() if self.netting else {}),  # 阶段二十四 Track 3 (B)：轧差打开时账本才多这两列
        }
        if self.guard is not None:
            self._check_margin_guard(t, i, row)
        self.rows.append(row)
        if self.pillar_daily_returns is not None:
            self._book_pillar_day(t, i, row)

    # ---- 阶段十二-B 2.2：盘后全永续腿保证金警戒（all_perp_deleverage）----
    def _check_margin_guard(self, t: datetime, i: int, row: dict[str, Any]) -> None:
        """盘后检查（账本行的全账户口径）：``margin_ratio < 30%`` 或 ``Perp_Gross / Futures_Equity > trigger`` 时登记下一小时开盘的降杠杆。

        新模式的动作是「四条腿等比降杠杆」，**取代**原先只减半 Carry 的动作：:func:`src.carry.backtester.settle_hour` 在跌破警戒线时
        置的减半标记在这里撤掉。减仓系数按盘后取值 ``f = min(1, target × Futures_Equity / Perp_Gross)``；期货保证金权益已不为正时取 0
        （全部平掉）。窗口的最后一个小时才触发的那一次没有下一小时可以执行：它留在 ``_pending_deleverage`` 里，只计入统计。
        """
        guard = self.guard
        assert guard is not None
        self.carry.halve_pending = False
        gross, futures = float(row["perp_gross_notional"]), float(row["futures_equity"])
        leverage = gross / futures if futures > 0.0 else math.inf
        by_margin, by_leverage = bool(row["margin_guard"]), leverage > guard.trigger_leverage
        if gross <= 0.0 or not (by_margin or by_leverage):
            return
        ratio = float(row["margin_ratio"])
        self._pending_deleverage = {
            "trigger_index": i, "by_margin_ratio": by_margin, "by_leverage": by_leverage,
            "leverage_after_hours": leverage if math.isfinite(leverage) else None, "margin_ratio_after_hours": ratio if ratio == ratio else None,
            "futures_equity": futures, "perp_gross_notional": gross,
            "factor": min(1.0, guard.target_leverage * futures / gross) if futures > 0.0 else 0.0,
        }

    @staticmethod
    def _close_carried_pair(engine: cb.CarryEngine, j: int, t: datetime, i: int) -> None:
        """降杠杆系数为 0 时配对的数量已经减到 0：按引擎自己的行格式把这笔配对了结入表（价格与 :meth:`cb.CarryEngine._reduce` 同一取法）。"""
        pos, bars = engine.held[j], engine.bars
        spot_ok, perp_ok = bool(bars.spot_valid[j, i]), bool(bars.perp_valid[j, i])
        ps = float(bars.spot_open[j, i]) if spot_ok else pos.last_spot
        pp = float(bars.perp_open[j, i]) if perp_ok else engine._stale_perp_price(pos, ps, spot_ok)[0]
        fees = pos.fee_spot_open + pos.fee_spot_close + pos.fee_perp_open + pos.fee_perp_close
        engine.trade_rows.append(engine._trade_row(pos, t, ps, pp, DELEVERAGE, False, pos.realized_spot, pos.realized_perp, pos.funding, fees))
        del engine.held[j]
        engine.pending_exits = [(q, r) for q, r in engine.pending_exits if q != j]

    def _deleverage(self, t: datetime, i: int) -> None:
        """下一小时开盘的第一次动作：四条永续腿按同一系数 ``f`` 等比减仓（``1 − f`` 的部分落袋），全部按紧急 Taker 费率。
        有有效 K 线的合约按 1H ``open`` 成交，没有的按最后有效 ``close``；各腿仍在排队的新开 / 平仓指令不改写，减完之后照常进行。

        CTA 用它自带的分批减仓字段（``partial_*``），Carry 用 ``_reduce``，AI 腿用本包的 ``_fill``；OI_Rev 引擎没有部分减仓字段，
        由联合层记侧账，回放结束后并回它的逐笔表（:func:`_fold_oi_deleverage`）。
        """
        pending = self._pending_deleverage
        self._pending_deleverage = None
        assert pending is not None
        factor, legs = float(pending["factor"]), {}
        # ---- Carry：两条腿按同一比例减仓（_reduce 对 HALVE 动作一律取 Taker 费率，并把落袋的损益与费用累计在配对上）----
        engine, flow = self.carry, self.carry.flow
        flow_before = dict(flow)
        if self.carry_enabled:
            for j in list(engine.held):
                engine._reduce(j, t, i, 1.0 - factor, action=cb.HALVE, reason=DELEVERAGE)
                if factor <= 0.0:
                    self._close_carried_pair(engine, j, t, i)
        legs["carry"] = {
            "realized": flow["realized_pnl"] - flow_before["realized_pnl"], "fees_spot": flow["fee_spot"] - flow_before["fee_spot"],
            "fees_perp": flow["fee_perp"] - flow_before["fee_perp"], "traded": flow["traded"] - flow_before["traded"],
        }
        # ---- CTA：与分批止盈同一套字段（partial_pnl / partial_fee），整笔了结时走引擎自己的 close_position ----
        runner = self.cta
        if runner is not None:
            bars = runner.bars
            before = (runner.flow_realized, runner.flow_fees, runner.flow_traded)
            for symbol in list(runner.positions):
                pos = runner.positions[symbol]
                if pos.qty == 0.0:
                    continue
                if not hasattr(pos, "partial_pnl"):
                    raise ValueError("all_perp_deleverage 只支持带分批减仓字段的 CTA 引擎（离散突破模式）")
                j = runner.index[symbol]
                price = float(bars.open[j, i]) if not np.isnan(bars.close[j, i]) else pos.last_price
                qty = pos.qty * (1.0 - factor)
                pnl = pos.side * qty * (price - pos.entry_price)
                fee = qty * price * runner.fee_taker
                runner._post(pnl - fee)
                runner.flow_realized += pnl
                runner.flow_fees += fee
                runner.flow_traded += qty * price
                pos.qty -= qty
                pos.partial_pnl += pnl
                pos.partial_fee += fee
                if factor <= 0.0:
                    runner.close_position(pos, t, price, DELEVERAGE)
            legs["cta"] = {
                "realized": runner.flow_realized - before[0], "fees": runner.flow_fees - before[1], "traded": runner.flow_traded - before[2],
            }
        # ---- OI_Rev：引擎没有部分减仓字段，联合层记侧账（逐小时流量照常记进引擎，账本恒等式才成立）----
        engine = self.oi
        if engine is not None:
            before = (engine.flow_realized, engine.flow_fees, engine.flow_traded)
            for symbol in list(engine.positions):
                pos = engine.positions[symbol]
                if pos.qty == 0.0:
                    continue
                price = float(engine.bars.open[engine.index[symbol], i]) if engine._has_bar(engine.index[symbol], i) else pos.last_price
                qty = pos.qty * (1.0 - factor)
                realized = pos.side * qty * (price - pos.entry_price)
                fee = qty * price * engine.fee_taker
                engine._post(realized - fee)
                engine.flow_realized += realized
                engine.flow_fees += fee
                engine.flow_traded += qty * price
                pos.qty -= qty
                self._oi_deleverage.setdefault((symbol, pos.entry_time), []).append((t, price, qty, realized, fee))
            legs["oi"] = {
                "realized": engine.flow_realized - before[0], "fees": engine.flow_fees - before[1], "traded": engine.flow_traded - before[2],
            }
        # ---- AI 腿（主腿与全部扩展腿按同一系数）----
        if self.ai is not None:
            legs["ai"] = self.ai.deleverage(t, i, factor)
            for name, leg in self.extra_ai:
                legs[name] = leg.deleverage(t, i, factor)
        self.deleverage_rows.append({
            "time": t, "index": i, **pending,
            **{f"{leg}_{name}": value for leg, part in legs.items() for name, value in part.items()},
            "n_positions_closed": sum(1 for leg, part in legs.items() if part["traded"] > 0.0 and factor <= 0.0),
        })

    def deleverage_stats(self) -> dict[str, Any] | None:
        """本场降杠杆的汇总（``all_perp_deleverage`` 模式才有；其余模式为 ``None``，汇总里不出现这个键）。

        腿键为四支柱 + 各扩展腿（扩展腿只在挂了它们时才多出键；关闭 = 阶段十二-B 的键集不变）。"""
        if self.guard is None:
            return None
        guard, rows = self.guard, self.deleverage_rows
        unexecuted = self._pending_deleverage is not None  # 窗口最后一个小时盘后才触发，没有下一小时可以执行
        triggers = [*rows, *([self._pending_deleverage] if unexecuted else [])]
        pillar_names = (*QUAD_PILLARS, *(name for name, _ in self.extra_ai))
        fee_keys: dict[str, tuple[str, ...]] = {
            "cta": ("cta_fees",), "carry": ("carry_fees_spot", "carry_fees_perp"), "oi": ("oi_fees",), "ai": ("ai_fees",),
            **{name: (f"{name}_fees",) for name, _ in self.extra_ai},
        }
        factors = [float(row["factor"]) for row in rows]
        leverages = [row["leverage_after_hours"] for row in triggers if row["leverage_after_hours"] is not None]
        ratios = [row["margin_ratio_after_hours"] for row in triggers if row["margin_ratio_after_hours"] is not None]

        def total(key: str) -> float:
            return math.fsum(float(row.get(key, 0.0)) for row in rows)

        return {
            "mode": guard.mode, "trigger_leverage": guard.trigger_leverage, "target_leverage": guard.target_leverage,
            "n_triggers": len(triggers), "n_executions": len(rows), "n_unexecuted_end": int(unexecuted),
            "n_by_margin_ratio": sum(1 for row in triggers if row["by_margin_ratio"]),
            "n_by_leverage": sum(1 for row in triggers if row["by_leverage"]),
            "max_leverage_after_hours_at_trigger": max(leverages) if leverages else None,
            "min_margin_ratio_at_trigger": min(ratios) if ratios else None,
            "factor_min": min(factors) if factors else None, "factor_median": float(np.median(factors)) if factors else None,
            "n_positions_closed_total": int(total("n_positions_closed")),
            "realized": {leg: total(f"{leg}_realized") for leg in pillar_names},
            "traded_notional": {leg: total(f"{leg}_traded") for leg in pillar_names},
            "fees": {leg: math.fsum(total(key) for key in keys) for leg, keys in fee_keys.items()},
            "fees_total": math.fsum(total(key) for keys in fee_keys.values() for key in keys),
        }

    def _ai_columns(self) -> dict[str, Any]:
        """账本的 AI 腿列：``ai_*`` 各列是**全部 AI 腿的聚合**（恒等式 / 归因 / 轧差机械只认聚合），挂了扩展腿时再追加每条扩展腿
        自己的 ``xai_<名字>_*`` 流量 / 存量六列，并断言聚合 = 主腿 + Σ 扩展腿（对不上即账本有问题，结论作废）。"""
        legs = self.ai_legs()
        main = self.ai
        assert main is not None
        equity, gross = self.equity(), math.fsum(leg.gross_notional() for leg in legs)
        row: dict[str, Any] = {
            "ai_gross_notional": gross,
            "ai_unrealized": math.fsum(leg.unrealized() for leg in legs),
            "ai_gross_leverage": gross / equity if equity > 0.0 else NAN,
            "n_ai_long": sum(1 for leg in legs for p in leg.positions.values() if p.qty > 0.0),
            "n_ai_short": sum(1 for leg in legs for p in leg.positions.values() if p.qty < 0.0),
            "ai_realized_pnl": math.fsum(leg.flow[0] for leg in legs),
            "ai_fees": math.fsum(leg.flow[1] for leg in legs),
            "ai_traded_notional": math.fsum(leg.flow[2] for leg in legs),
            "ai_funding_pnl": math.fsum(leg.funding_flow for leg in legs),
            "ai_cap_touched": any(leg.cap_touched_now for leg in legs),
            "ai_cap_scaled_notional": math.fsum(leg.cap_scaled_now for leg in legs),
        }
        if self.extra_ai:
            parts: dict[str, tuple[float, float, list[float]]] = {  # 列名 → (聚合值, 主腿值, [各扩展腿值])
                "ai_gross_notional": (gross, main.gross_notional(), [leg.gross_notional() for _, leg in self.extra_ai]),
                "ai_unrealized": (row["ai_unrealized"], main.unrealized(), [leg.unrealized() for _, leg in self.extra_ai]),
                "ai_realized_pnl": (row["ai_realized_pnl"], main.flow[0], [leg.flow[0] for _, leg in self.extra_ai]),
                "ai_fees": (row["ai_fees"], main.flow[1], [leg.flow[1] for _, leg in self.extra_ai]),
                "ai_traded_notional": (row["ai_traded_notional"], main.flow[2], [leg.flow[2] for _, leg in self.extra_ai]),
                "ai_funding_pnl": (row["ai_funding_pnl"], main.funding_flow, [leg.funding_flow for _, leg in self.extra_ai]),
                "ai_cap_scaled_notional": (row["ai_cap_scaled_notional"], main.cap_scaled_now, [leg.cap_scaled_now for _, leg in self.extra_ai]),
            }
            for name, leg in self.extra_ai:
                row[f"xai_{name}_realized_pnl"] = leg.flow[0]
                row[f"xai_{name}_fees"] = leg.flow[1]
                row[f"xai_{name}_funding_pnl"] = leg.funding_flow
                row[f"xai_{name}_unrealized"] = leg.unrealized()
                row[f"xai_{name}_gross_notional"] = leg.gross_notional()
                row[f"xai_{name}_traded_notional"] = leg.flow[2]
            for column, (aggregate, mine, theirs) in parts.items():
                rest = math.fsum(theirs)
                assert abs(aggregate - (mine + rest)) <= 1e-12 * (1.0 + abs(aggregate)), f"AI 腿聚合列 {column} ≠ 主腿 + Σ扩展腿（{aggregate} vs {mine} + {rest}）"
        return row

@dataclass(frozen=True)
class QuadResult:
    """一次四支柱统一账户回放的结果：规则三腿的部分（与 :class:`src.portfolio.tri_pillar.TriPillarResult` 同构，``tri`` 里的账本
    就是四支柱账本）+ AI 腿的逐笔记录 + 2.2× 约束的诊断。这里没有的属性原样转给 ``tri``（组合层的汇总函数据此直接复用）。"""

    tri: tp.TriPillarResult
    ai_result: bt.BacktestResult | None  # None = 未挂 AI 腿
    ai_cap: dict[str, Any] | None  # {n_cap_decisions, cap_scaled_notional}；None = 未挂 AI 腿
    deleverage: dict[str, Any] | None = None  # 阶段十二-B：all_perp_deleverage 的统计（含逐次记录 events）；None = 未开启
    ai_delay: dict[str, Any] | None = None  # 阶段十二-B：AI 腿延迟成交的诊断（execution_delay_hours > 0 时才有）；None = 缺省
    netting: dict[str, Any] | None = None  # 阶段二十四 Track 3 (B)：跨支柱内部轧差的汇总（打开时才有）；None = 关闭
    fill_model: dict[str, Any] | None = None  # 阶段二十四 Track 3 (C)：触价撮合模型的逐腿披露（挂了模型才有）；None = ideal / 非 maker 档
    extra_ai_results: dict[str, bt.BacktestResult] = dataclasses_field(default_factory=dict)  # 阶段二十五：各扩展腿的结果（名字 → 结果；空 = 未挂）
    extra_ai_cap: dict[str, dict[str, Any]] = dataclasses_field(default_factory=dict)  # 阶段二十五：各扩展腿的 2.2× 约束诊断（空 = 未挂）
    filter_audit: dict[str, Any] | None = None  # 阶段三十三 Track 1B：规则腿过滤器只读审计（profile 打开时才有）
    ai_execution: dict[str, Any] | None = None  # 阶段三十三 Track 1B：AI 腿离散引擎统计（profile / phase22 打开时才有）

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tri, name)


def _fold_oi_deleverage(
    result: ob.OiResult, partials: Mapping[tuple[str, datetime], list[tuple[datetime, float, float, float, float]]],
) -> ob.OiResult:
    """把 OI_Rev 腿主动降杠杆落袋的价格损益与费用并回它的逐笔表：引擎没有部分减仓字段，联合层回放时记的是侧账
    ``{(合约, 入场时刻): [(时刻, 价格, 数量, 落袋价格损益, 费用), ...]}``。并回后逐笔表的 ``price_pnl / fee_exit / net_pnl`` 合计
    与账户账本里 OI 腿的对应流量一致。"""
    extra = pl.DataFrame(
        [
            (symbol, entry, math.fsum(item[3] for item in items), math.fsum(item[4] for item in items))
            for (symbol, entry), items in partials.items()
        ],
        schema={"symbol": pl.String, "entry_time": ob.TS, "_dl_pnl": pl.Float64, "_dl_fees": pl.Float64},
        orient="row",
    )
    zeroed = pl.col("_dl_pnl").fill_null(0.0), pl.col("_dl_fees").fill_null(0.0)
    trades = (
        result.trades.join(extra, on=["symbol", "entry_time"], how="left")
        .with_columns(
            (pl.col("price_pnl") + zeroed[0]).alias("price_pnl"), (pl.col("fee_exit") + zeroed[1]).alias("fee_exit"),
            (pl.col("net_pnl") + zeroed[0] - zeroed[1]).alias("net_pnl"),
        )
        .drop("_dl_pnl", "_dl_fees")
    )
    return replace(result, trades=trades)


def run_quad(
    cta_inputs: Any,
    cta_params: Any,
    carry_inputs: Any,
    carry_params: Any,
    carry_cost: cb.CarryCost,
    oi_inputs: Any = None,
    oi_params: Any = None,
    *,
    cta_cost: float = 0.0008,
    cta_fee_taker: float | None = None,
    oi_cost: float | None = None,
    oi_fee_taker: float | None = None,
    with_cta: bool = True,
    ai: AiLeg | None = None,
    guard: MarginGuard | None = None,
    netting: bool = False,
    fill_model: BarTouchFillModel | None = None,
    regime_overlay: Any = None,
    extra_ai_legs: Sequence[tuple[str, AiLeg]] = (),
    spot_collateral_ratio: float = 0.0,
    carry_enabled: bool = True,
    smallcap_filter_profile: str | None = None,
    maker_fill_hook: Any = None,
) -> QuadResult:
    """在 ``[oos_start, oos_end]`` 的 1H 整点网格上联合回放四条腿（``s_vol_source`` 固定为 ``account``）。

    规则三腿的构造、校验与推进顺序和 :func:`src.portfolio.tri_pillar.run_tri_pillar` 逐项相同；``ai`` 为 ``None`` 即三支柱账户，
    账本与 ``T3_ASVOL`` 逐位一致。AI 腿的稠密面板须覆盖整个回放窗口。``guard`` 是阶段十二-B 的盘后保证金警戒（缺省 ``None`` =
    原规则，代码路径不变；``all_perp_deleverage`` 时四条腿等比降杠杆）。
    阶段二十四 Track 3 的三个参数缺省关闭：``netting``（跨支柱内部轧差，打开时账本多两列）、``fill_model``（maker 档的触价撮合模型）、
    ``regime_overlay``（Track 2 的纯规则外部体制叠加，小时轴必须与回放窗口一致）。
    ``extra_ai_legs`` 是阶段二十五的扩展 AI 腿（缺省空 = 阶段二十四逐位相同；每条是 ``(名字, AiLeg)``，须先有主腿，稠密面板与
    初始净值须与规则三腿一致，挂了它们时账本才追加 ``xai_*`` 各列）。
    ``spot_collateral_ratio`` 是阶段二十七 Track 3 的统一保证金现货质押折算比例（缺省 ``0.0`` = Classic 分离钱包，代码路径与数值逐位不变）。
    """
    bars = carry_inputs.bars
    if regime_overlay is not None and (regime_overlay.scale.n_hours != bars.n_hours or regime_overlay.scale.start != bars.start):
        raise ValueError(
            f"Regime 缩放序列的小时轴（起点 {regime_overlay.scale.start}，{regime_overlay.scale.n_hours} 小时）必须与回放窗口（起点 {bars.start}，{bars.n_hours} 小时）一致"
        )
    for label, other in (("CTA", cta_inputs.bars if with_cta else None), ("OI_Rev", oi_inputs.bars if oi_inputs is not None else None)):
        if other is not None and (other.start != bars.start or other.n_hours != bars.n_hours):
            raise ValueError(f"{label} 腿与 Carry 腿的回放窗口必须相同（起点与小时数一致）")
    if cta_params.oos_start != carry_params.oos_start or cta_params.oos_end != carry_params.oos_end:
        raise ValueError("CTA 与 Carry 的样本外窗口必须相同")
    if cta_params.engine.initial_equity != carry_params.account.initial_equity:
        raise ValueError("CTA 与 Carry 必须共用同一个初始净值")
    if (oi_inputs is None) != (oi_params is None):
        raise ValueError("oi_inputs 与 oi_params 必须同时给出（挂 OI 腿）或同时为 None（不挂）")
    if oi_inputs is not None and (
        oi_params.oos_start != carry_params.oos_start or oi_params.oos_end != carry_params.oos_end
        or oi_params.engine.initial_equity != carry_params.account.initial_equity
    ):
        raise ValueError("OI_Rev 腿的样本外窗口与初始净值必须与 Carry 腿相同")
    if ai is not None:
        if ai.rules.initial_equity != carry_params.account.initial_equity:
            raise ValueError("AI 腿与规则三腿必须共用同一个初始净值")
        if not (ai.dense.start <= bars.start and ai.dense.hour_index(bars.end) < ai.dense.n_hours):
            raise ValueError("AI 腿的稠密面板没有覆盖整个回放窗口")
    if extra_ai_legs and ai is None:
        raise ValueError("extra_ai_legs 需要先有主 AI 腿（ai）：扩展腿是在主腿之上再挂的独立 AI 腿")
    for name, leg in extra_ai_legs:
        if not isinstance(leg, AiLeg):
            raise ValueError(f"extra_ai_legs[{name}] 必须是 AiLeg 实例，得到 {type(leg).__name__}")
        if leg.rules.initial_equity != carry_params.account.initial_equity:
            raise ValueError(f"扩展 AI 腿 {name} 与规则三腿必须共用同一个初始净值")
        if not (leg.dense.start <= bars.start and leg.dense.hour_index(bars.end) < leg.dense.n_hours):
            raise ValueError(f"扩展 AI 腿 {name} 的稠密面板没有覆盖整个回放窗口")
    carry = cb.CarryEngine(bars, carry_inputs.pools, carry_params.rules, carry_params.account, carry_cost)
    oi_engine = None
    if oi_inputs is not None:
        oi_engine = ob.OiEngine(
            oi_inputs.bars, oi_inputs.signals, oi_inputs.pools, oi_params.rules, oi_params.sizing, oi_params.engine, oi_cost or 0.0,
            bar_hours=oi_params.signals.bar_hours, fee_taker=oi_fee_taker,
        )
    account = QuadAccount(
        carry, carry_params.account, oi_engine, ai, n_hours=bars.n_hours, guard=guard, netting=netting, fill_model=fill_model,
        regime_overlay=regime_overlay, extra_ai_legs=extra_ai_legs, spot_collateral_ratio=spot_collateral_ratio,
        carry_enabled=carry_enabled, smallcap_filter_profile=smallcap_filter_profile,
    )
    carry.account = account
    if oi_engine is not None:
        oi_engine.bind_account(account)
    if ai is not None:
        ai.bind_account(account)
    for _, leg in extra_ai_legs:
        leg.bind_account(account)
    cta_result = None
    if with_cta:
        cta_result = cta.run_engine(
            cta_inputs.bars, cta_inputs.signals, cta_inputs.members, cta_params.rules, cta_params.sizing, cta_params.engine,
            cta_cost, bar_hours=cta_params.signals.bar_hours, entry_score=cta_params.signals.entry_score,
            exit_score=cta_params.signals.exit_score, account=account, fee_taker=cta_fee_taker, continuous=cta_params.continuous,
        )  # CTA 引擎是主循环：每个小时在固定位置调用账户钩子，钩子里依次驱动 Carry、OI 与 AI 引擎
    else:  # 与 CTA 主循环调用钩子的顺序相同
        for i in range(bars.n_hours):
            account.step(bars.start + i * HOUR, i)
    end_time = bars.end + HOUR
    carry.finish(end_time)
    oi_result = None
    if oi_engine is not None:
        oi_engine.finish(end_time)
        oi_result = oi_engine.result()
        if account._oi_deleverage:  # 阶段十二-B：把降杠杆落袋的损益与费用并回 OI_Rev 的逐笔表
            oi_result = _fold_oi_deleverage(oi_result, account._oi_deleverage)
    schema: dict[str, pl.DataType] = dict(QUAD_LEDGER_SCHEMA)
    if account.extra_ai:  # 阶段二十五：挂了扩展腿时账本才追加每条扩展腿的 xai_* 列（在轧差两列之前）
        schema.update(xai_ledger_columns([name for name, _ in account.extra_ai]))
    if netting:  # 阶段二十四 Track 3 (B)：轧差打开时账本才多两列
        schema.update(NETTING_COLUMNS)
    ledger = pl.DataFrame(
        account.rows if ai is not None else [{**row, **AI_FLAT_ROW} for row in account.rows],
        schema=schema,
    )
    timestamps = ledger["timestamp"] if ledger.height else bars.timestamps
    equity = ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, carry_params.account.initial_equity)
    deleverage = None
    if account.guard is not None:  # 执行降杠杆的那些小时收账后的全账户名义杠杆（减仓是否把杠杆压回目标）
        deleverage = account.deleverage_stats()
        assert deleverage is not None
        after = [
            float(ledger["perp_gross_notional"][row["index"]] / ledger["futures_equity"][row["index"]]) for row in account.deleverage_rows
            if 0.0 < ledger["futures_equity"][row["index"]] and ledger["perp_gross_notional"][row["index"]] > 0.0
        ]
        deleverage["max_leverage_after_hours_post_execution"] = max(after) if after else None
        deleverage["n_executions_above_target"] = sum(
            1 for value in after if value > account.guard.target_leverage * (1.0 + DELEVERAGE_TOL)
        )
        deleverage["events"] = list(account.deleverage_rows)
        if ai is not None:
            deleverage["ai_n_deleverage_fills"] = ai.n_deleverage_fills
            for name, leg in extra_ai_legs:  # 阶段二十五：各扩展腿的降杠杆成交笔数（挂了才有键）
                deleverage[f"xai_{name}_n_deleverage_fills"] = leg.n_deleverage_fills
    ai_delay = None if ai is None or not ai.execution_delay_hours else {
        "execution_delay_hours": ai.execution_delay_hours, "n_delay_deferred": ai.n_delay_deferred,
    }
    carry_result = cb.CarryResult(
        start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cost=carry_cost,
        timestamps=timestamps, equity=equity, ledger=ledger,
        trades=pl.DataFrame(carry.trade_rows, schema=cb.PAIR_TRADE_SCHEMA, orient="row"),
        fills=pl.DataFrame(carry.fill_rows, schema=cb.FILL_SCHEMA, orient="row"), counts=dict(carry.counts),
    )
    filter_audit = None
    if account.filter_audit is not None:
        trades = {"cta": None if cta_result is None else cta_result.trades, "carry": carry_result.trades, "oi": None if oi_result is None else oi_result.trades}
        ai_exec = None if ai is None else ai.execution_block()
        audit = account.filter_audit.summary(ai_by_symbol=None if ai_exec is None else ai_exec["by_symbol"], trades=trades)
        audit["conservative_equity"] = account.filter_audit.conservative_equity(ledger, trades, initial_equity=carry_params.account.initial_equity)
        filter_audit = audit
    ai_execution = None if ai is None else ai.execution_block()
    return QuadResult(
        tri=tp.TriPillarResult(
            start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cta_cost=cta_cost,
            cta_fee_taker=cta_cost if cta_fee_taker is None else cta_fee_taker, carry_cost=carry_cost,
            oi_cost=None if oi_engine is None else oi_engine.fee, oi_fee_taker=None if oi_engine is None else oi_engine.fee_taker,
            timestamps=timestamps, equity=equity, ledger=ledger, cta_result=cta_result, carry_result=carry_result, oi_result=oi_result,
        ),
        ai_result=None if ai is None else ai.result(start=bars.start, end=bars.end, timestamps=timestamps, equity=equity, ledger=ledger),
        ai_cap=None if ai is None else ai.cap_stats(),
        extra_ai_results={
            name: leg.result(start=bars.start, end=bars.end, timestamps=timestamps, equity=equity, ledger=ledger, prefix=f"xai_{name}")
            for name, leg in extra_ai_legs
        },
        extra_ai_cap={name: leg.cap_stats() for name, leg in extra_ai_legs},
        deleverage=deleverage, ai_delay=ai_delay,
        netting=account.netting_stats() if netting else None,  # 阶段二十四 Track 3
        fill_model=None if fill_model is None else account.fill_stats(),
        filter_audit=filter_audit, ai_execution=ai_execution,
    )


# --------------------------------------------------------------------------------------
# 四支柱的归因、相关性与账务自检
# --------------------------------------------------------------------------------------
def pillar_series(ledger: pl.DataFrame, pillar: str) -> pl.Series:
    """某一支柱的累计损益（已实现 − 费用 + 资金费，再加浮动），逐小时，初始净值单位。"""
    inflow, outflow, floating = QUAD_FLOWS[pillar]
    net = sum(ledger[column] for column in inflow) - sum(ledger[column] for column in outflow)
    return net.cum_sum() + ledger[floating]


def xai_series(ledger: pl.DataFrame, name: str) -> pl.Series:
    """某条扩展 AI 腿的累计损益（与 :func:`pillar_series` 同一口径，流量列是 ``xai_<名字>_*``），逐小时，初始净值单位。"""
    net = ledger[f"xai_{name}_realized_pnl"] + ledger[f"xai_{name}_funding_pnl"] - ledger[f"xai_{name}_fees"]
    return net.cum_sum() + ledger[f"xai_{name}_unrealized"]


def ai_legs_attribution(ledger: pl.DataFrame, *, initial_equity: float, names: Sequence[str] = ()) -> dict[str, Any]:
    """阶段二十五：主 AI 腿（单独）与各扩展腿的逐日归因（从带 ``xai_*`` 列的账本算，纯函数）。

    账本上的 ``ai_*`` 各列是全部 AI 腿的聚合，主腿单独的序列 = 聚合 − Σ 扩展腿（逐小时相减，先减名字靠前的）；各扩展腿直接读自己的
    ``xai_<名字>_*`` 列（:func:`xai_series`）。日收益与 :func:`daily_returns` 同一口径：本腿当日累计损益的日增量 / 前一日收盘的
    **账户总权益**（首日的前值取初始净值）。返回：

    * ``"legs"``：``{"ai": 主腿事实, 名字: 扩展腿事实}``，每条腿的事实是 ``{net_pnl, ann_return, ann_vol, sharpe, max_drawdown,
      annual_one_way_turnover, max_mtm_leverage, n_days}``（净损益与换手是初始净值单位；年化收益 / 回撤在该腿日收益复利还原的
      「权益曲线」上算；年化单边换手 = 成交名义合计 / 年数（天数 ÷ 365）；最高盯市杠杆 = 本腿总名义 / 账户总权益的小时最大值）；
    * ``"pairwise_correlation"``：{cta, carry, oi, ai(主腿单独), 各扩展腿} 的日收益相关矩阵（:func:`correlation_matrix`，扩展腿的
      展示名就是自己的名字）。
    """
    names = list(names)
    if ledger.height == 0:
        return {"legs": {}, "pairwise_correlation": {"labels": [], "matrix": None, "pairs": {}, "n_days": 0}}
    legs: dict[str, pl.Series] = {pillar: pillar_series(ledger, pillar) for pillar in tp.PILLARS}
    main = pillar_series(ledger, AI)
    for name in names:
        main = main - xai_series(ledger, name)  # 主腿单独 = 全体 AI 腿聚合 − Σ 扩展腿（按声明顺序逐条相减）
    legs[AI] = main
    legs.update({name: xai_series(ledger, name) for name in names})
    frame = pl.DataFrame({"timestamp": ledger["timestamp"], "equity": ledger["equity"]})
    for key, series in legs.items():
        frame = frame.with_columns(series.alias(f"{key}_pnl"))
    days = frame["timestamp"].dt.date()
    last = (days != days.shift(-1)).fill_null(True)  # 每个 UTC 自然日最后一个小时
    daily = frame.filter(last).with_columns(days.filter(last).alias("date")).drop("timestamp")
    prev = daily["equity"].shift(1).fill_null(initial_equity)
    daily = daily.with_columns(
        *[((daily[f"{key}_pnl"] - daily[f"{key}_pnl"].shift(1).fill_null(0.0)) / prev).alias(f"{key}_ret") for key in legs]
    )
    n_days = int(daily.height)
    equity_hourly = ledger["equity"].to_numpy()
    gross_extra = {name: ledger[f"xai_{name}_gross_notional"].to_numpy() for name in names}
    gross_main = ledger["ai_gross_notional"].to_numpy().copy()
    for column in gross_extra.values():  # 主腿单独的总名义 = 聚合 − Σ 扩展腿（逐小时）
        gross_main -= column.astype(float)
    traded = {  # 各腿的全期单边成交名义（初始净值单位；Carry 的账本列名与另两腿不同）
        "cta": float(ledger["cta_traded_notional"].sum()), "carry": float(ledger["carry_traded"].sum()),
        "oi": float(ledger["oi_traded_notional"].sum()),
        AI: float(ledger["ai_traded_notional"].sum()) - math.fsum(float(ledger[f"xai_{name}_traded_notional"].sum()) for name in names),
        **{name: float(ledger[f"xai_{name}_traded_notional"].sum()) for name in names},
    }
    n_years = n_days / 365.0

    def facts(key: str) -> dict[str, Any]:
        returns = daily[f"{key}_ret"].to_numpy().astype(float)
        finite = returns[np.isfinite(returns)]
        curve = initial_equity * np.cumprod(1.0 + finite) if finite.size else np.array([])
        running_max = np.maximum.accumulate(curve) if finite.size else curve
        drawdown = float((curve / running_max - 1.0).min()) if finite.size else None
        gross = gross_main if key == AI else gross_extra[key]
        positive = equity_hourly > 0.0
        leverage = float((np.abs(gross)[positive] / equity_hourly[positive]).max()) if bool(positive.any()) else None
        std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        return {
            "net_pnl": float(legs[key][-1]),
            "ann_return": float(curve[-1] / initial_equity) ** (365.0 / n_days) - 1.0 if n_days and finite.size else None,
            "ann_vol": std * math.sqrt(365.0) if finite.size > 1 else None,
            "sharpe": float(bt.sharpe_of(finite)) if finite.size > 1 and std > 0.0 else None,
            "max_drawdown": drawdown,
            "annual_one_way_turnover": traded[key] / n_years if n_years > 0.0 else None,
            "max_mtm_leverage": leverage,
            "n_days": n_days,
        }

    pillar_keys = (*tp.PILLARS, AI, *names)
    labels = {**QUAD_LABELS, **{name: name for name in names}}
    return {
        "legs": {key: facts(key) for key in (AI, *names)},
        "pairwise_correlation": correlation_matrix(daily, pillar_keys, labels=labels),
    }


def quad_attribution(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """全期损益的四支柱归因（初始净值单位）：各腿的累计损益、占比与来源拆解。

    ``equity_end − E0 = CTA + Carry + OI_Rev + AI``，``attribution_error`` 是这条恒等式逐小时的最大绝对误差。
    """
    if ledger.height == 0:
        return {
            "total_pnl": 0.0, "attribution_error": 0.0, "funding_net_total": 0.0, "fees_total": 0.0,
            **{f"{p}_pnl": 0.0 for p in QUAD_PILLARS}, **{f"{p}_share_of_pnl": None for p in QUAD_PILLARS},
            "cta_sum_realized_pnl": 0.0, "cta_sum_fees": 0.0, "cta_sum_funding_pnl": 0.0, "cta_unrealized_end": 0.0,
            "carry_sum_basis_pnl": 0.0, "carry_sum_funding_pnl": 0.0, "carry_sum_fees_spot": 0.0, "carry_sum_fees_perp": 0.0,
            "carry_unrealized_end": 0.0,
            "oi_sum_realized_pnl": 0.0, "oi_sum_fees": 0.0, "oi_sum_funding_pnl": 0.0, "oi_unrealized_end": 0.0,
            "ai_sum_realized_pnl": 0.0, "ai_sum_fees": 0.0, "ai_sum_funding_pnl": 0.0, "ai_unrealized_end": 0.0,
        } | ({**{key: 0.0 for key in NETTING_KEYS}, "netting_share_of_fees": None} if "netting_fee_rebate" in ledger.columns else {})
    pnl = {p: float(pillar_series(ledger, p)[-1]) for p in QUAD_PILLARS}
    total = float(ledger["equity"][-1]) - initial_equity
    netting = netting_totals(ledger, total)  # 阶段二十四 Track 3 (B)：轧差打开时另把返还的手续费作为独立科目（关闭时没有这些键）

    def total_of(*columns: str) -> float:
        return float(sum(float(ledger[column].sum()) for column in columns))

    def share(value: float) -> float | None:
        return value / total + 0.0 if total != 0.0 else None  # + 0.0 把 -0.0 归成 0.0

    return {
        "total_pnl": total,
        "cta_pnl": pnl["cta"], "carry_pnl": pnl["carry"], "oi_pnl": pnl["oi"], "ai_pnl": pnl["ai"],
        "cta_share_of_pnl": share(pnl["cta"]), "carry_share_of_pnl": share(pnl["carry"]),
        "oi_share_of_pnl": share(pnl["oi"]), "ai_share_of_pnl": share(pnl["ai"]),
        "attribution_error": abs(total - sum(pnl.values()) - netting.get("netting_fee_rebate", 0.0)),
        **netting,
        "cta_sum_realized_pnl": total_of("cta_realized_pnl"), "cta_sum_fees": total_of("cta_fees"), "cta_sum_funding_pnl": total_of("cta_funding_pnl"),
        "cta_unrealized_end": float(ledger["cta_unrealized"][-1]),
        "carry_sum_basis_pnl": total_of("carry_realized_pnl"), "carry_sum_funding_pnl": total_of("carry_funding_pnl"),
        "carry_sum_fees_spot": total_of("carry_fees_spot"), "carry_sum_fees_perp": total_of("carry_fees_perp"),
        "carry_unrealized_end": float(ledger["carry_unrealized"][-1]),
        "oi_sum_realized_pnl": total_of("oi_realized_pnl"), "oi_sum_fees": total_of("oi_fees"), "oi_sum_funding_pnl": total_of("oi_funding_pnl"),
        "oi_unrealized_end": float(ledger["oi_unrealized"][-1]),
        "ai_sum_realized_pnl": total_of("ai_realized_pnl"), "ai_sum_fees": total_of("ai_fees"), "ai_sum_funding_pnl": total_of("ai_funding_pnl"),
        "ai_unrealized_end": float(ledger["ai_unrealized"][-1]),
        "funding_net_total": total_of(*(f"{p}_funding_pnl" for p in QUAD_PILLARS)),
        "fees_total": total_of("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees", "ai_fees"),
    }


NETTING_KEYS: tuple[str, ...] = ("netting_fee_rebate", "netting_notional_saved", "netting_share_of_fees", "netting_identity_error")


def netting_totals(ledger: pl.DataFrame, total_pnl: float) -> dict[str, Any]:
    """阶段二十四 Track 3 (B)：轧差打开时账本里两列的全期合计、返还占四腿手续费合计的比例与全期恒等式误差
    ``|total_pnl − (CTA + Carry + OI_Rev + AI) − Σ rebate|``（``total_pnl = equity_end − E0``）；关闭时是空字典。"""
    if "netting_fee_rebate" not in ledger.columns:
        return {}
    rebate, saved = float(ledger["netting_fee_rebate"].sum()), float(ledger["netting_notional_saved"].sum())
    fees = float(sum(float(ledger[column].sum()) for column in ("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees", "ai_fees")))
    pillars = sum(float(pillar_series(ledger, p)[-1]) for p in QUAD_PILLARS)
    return {
        "netting_fee_rebate": rebate, "netting_notional_saved": saved,
        "netting_share_of_fees": rebate / fees if fees != 0.0 else None,
        "netting_identity_error": abs(total_pnl - pillars - rebate),
    }


SPOT_COLLATERAL_MAX = 0.90  # 阶段二十七 Track 3：统一保证金现货质押折算比例的上限（登记口径 K27-9）


def check_spot_collateral_ratio(value: Any) -> float:
    """校验 ``carry.account.spot_collateral_ratio``：有限实数、``0.0 ≤ ratio ≤ 0.90``；``0.0`` = Classic 分离钱包（缺省，逐位不变）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= SPOT_COLLATERAL_MAX:
        raise ValueError(f"carry.account.spot_collateral_ratio 必须是 [0, {SPOT_COLLATERAL_MAX}] 内的数（0 = Classic 分离钱包），得到 {value!r}")
    return float(value)


def netting_identity_tol(n_hours: int, end_equity: float) -> float:
    """轧差恒等式断言的上限（阶段二十六口径 K26-17）：注册常数 :data:`NETTING_TOL` 是阶段二十四在近期窗（21,912 小时、期末权益不超过 2.8 倍
    初始净值）上标定的绝对误差上限；账务恒等式的浮点残差随累计小时数与权益量级放大（各列累计和的舍入误差 ~ 累计项数 × ulp(权益)：近期窗各场实测
    1.7e-14 ~ 4.0e-14，5 年窗实测到 1.3e-13），所以窗口更长或期末权益更高时上限按两者放大——近期窗上恒等于 :data:`NETTING_TOL`
    （阶段二十四 ~ 二十六近期窗的全部运行行为与汇总文字逐字节不变）。``end_equity`` 是期末权益 / 初始净值（引擎取账本末行，横向对比取 1 + total_return，
    两边算出同一个数）。"""
    return NETTING_TOL * max(1.0, float(n_hours) / NETTING_TOL_HOURS) * max(1.0, float(end_equity) / NETTING_TOL_EQUITY)


def quad_account_check(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, float]:
    """账本自检：逐小时资产负债表恒等式 ``equity = USDT_Cash + Spot_MV + Perp_UPnL`` 与四支柱归因恒等式
    ``equity = E0 + CTA + Carry + OI_Rev + AI`` 的最大绝对误差；轧差打开时（阶段二十四 Track 3）归因恒等式另加逐小时的轧差返还，
    并把同一误差另记为 ``max_netting_identity_error``（编排层按 ``NETTING_TOL`` 断言）。"""
    if ledger.height == 0:
        return {"max_balance_sheet_error": 0.0, "max_attribution_error": 0.0}
    balance = (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max()
    total_pnl = sum(pillar_series(ledger, p) for p in QUAD_PILLARS)
    out: dict[str, float] = {}
    if "netting_fee_rebate" in ledger.columns:
        total_pnl = total_pnl + ledger["netting_fee_rebate"].cum_sum()
        out["max_netting_identity_error"] = 0.0
    attribution = (ledger["equity"] - (initial_equity + total_pnl)).abs().max()
    out.update({"max_balance_sheet_error": float(balance), "max_attribution_error": float(attribution)})
    if "max_netting_identity_error" in out:
        out["max_netting_identity_error"] = float(attribution)
    return out


def daily_returns(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> pl.DataFrame:
    """四支柱的日收益：``(date, equity, cta_ret, carry_ret, oi_ret, ai_ret)``，各腿当日损益 / 前一日收盘的总权益（首日取初始净值）。"""
    frame = pl.DataFrame({"timestamp": timestamps, "equity": np.asarray(equity, dtype=float)})
    for pillar in QUAD_PILLARS:
        frame = frame.with_columns(pillar_series(ledger, pillar).alias(f"{pillar}_pnl"))
    if frame.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "equity": pl.Float64, **{f"{p}_ret": pl.Float64 for p in QUAD_PILLARS}})
    days = frame["timestamp"].dt.date()
    last = (days != days.shift(-1)).fill_null(True)  # 每个 UTC 自然日最后一个小时
    daily = frame.filter(last).with_columns(days.filter(last).alias("date")).drop("timestamp")
    prev = daily["equity"].shift(1).fill_null(initial_equity)
    return daily.select(
        "date", "equity",
        *[((daily[f"{p}_pnl"] - daily[f"{p}_pnl"].shift(1).fill_null(0.0)) / prev).alias(f"{p}_ret") for p in QUAD_PILLARS],
    )


def correlation_matrix(
    daily: pl.DataFrame, pillars: tuple[str, ...] = QUAD_PILLARS, *, labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """各腿日收益的两两相关系数：``matrix`` 是按 ``pillars`` 排序的方阵（对角线为 1，方差为 0 的腿所在行列记 None），
    ``pairs`` 是 ``"A|B"`` 键的字典。只取两者都有值的日子。``labels`` 是腿名 → 展示名的映射（缺省 :data:`QUAD_LABELS`；
    阶段二十五的扩展腿标签不在里面，由调用方补齐）。"""
    lookup = QUAD_LABELS if labels is None else labels
    columns = {pillar: daily[f"{pillar}_ret"].to_numpy() for pillar in pillars}
    pairs: dict[str, float | None] = {
        f"{a}|{b}": tp._pearson(columns[a], columns[b]) for i, a in enumerate(pillars) for b in pillars[i + 1 :]
    }

    def cell(a: str, b: str) -> float | None:
        if a == b:
            return 1.0 if np.isfinite(columns[a]).any() and np.nanvar(columns[a]) > 0.0 else None
        return pairs[f"{a}|{b}"] if pillars.index(a) < pillars.index(b) else pairs[f"{b}|{a}"]

    return {
        "labels": [lookup[p] for p in pillars], "matrix": [[cell(a, b) for b in pillars] for a in pillars],
        "pairs": pairs, "n_days": int(daily.height),
    }


def pillar_correlation(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """各腿日收益的相关系数矩阵（全样本与分年度），另报四腿同日都亏损的日子占比（窗口内没有盈亏的腿，相关系数记 None）。"""
    daily = daily_returns(timestamps, equity, ledger, initial_equity=initial_equity)
    if daily.height == 0:
        return {
            "labels": [QUAD_LABELS[p] for p in QUAD_PILLARS], "matrix": None, "pairs": {}, "n_days": 0, "all_negative_share": None,
            "rule_negative_share": None, "by_year": [],
        }
    by_year = []
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        block = correlation_matrix(part.drop("_year"))
        by_year.append({"year": int(year), "n_days": int(part.height), "matrix": block["matrix"], "pairs": block["pairs"]})
    negative = np.column_stack([(daily[f"{p}_ret"].to_numpy() < 0.0) for p in QUAD_PILLARS])
    return {
        **correlation_matrix(daily), "all_negative_share": float(np.mean(negative.all(axis=1))) if len(QUAD_PILLARS) else None,
        # 规则三腿同日都亏损的日子占比（不挂 AI 腿时 AI 腿没有盈亏，四腿口径恒为 0，报告改读这一项）
        "rule_negative_share": float(np.mean(negative[:, : len(tp.PILLARS)].all(axis=1))), "by_year": by_year,
    }


def yearly_table(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> list[dict[str, Any]]:
    """分年度：净值倍数 + 四条腿各自的贡献（各腿当年损益 / 年初总权益，四者之和 = 倍数 − 1）+ 当年的相关系数矩阵。"""
    dates, nav = cm.daily_equity(timestamps, equity)
    labels = {row["year"]: row for row in cm.yearly_multiples(dates, nav, initial_equity=initial_equity)}
    by_year = {row["year"]: row for row in pillar_correlation(timestamps, equity, ledger, initial_equity=initial_equity)["by_year"]}
    keys = tuple(f"{p}_contribution" for p in QUAD_PILLARS)
    frame = pl.DataFrame({"date": timestamps.dt.date(), "equity": ledger["equity"]})
    for pillar, key in zip(QUAD_PILLARS, keys, strict=True):
        frame = frame.with_columns(pillar_series(ledger, pillar).alias(key))
    if frame.height == 0:
        return []
    days = frame["date"]
    daily = frame.filter((days != days.shift(-1)).fill_null(True))
    rows: list[dict[str, Any]] = []
    start_equity, start = initial_equity, dict.fromkeys(keys, 0.0)
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        end_equity, end = float(part["equity"][-1]), {key: float(part[key][-1]) for key in keys}
        base = labels.get(int(year), {})
        rows.append({
            "period": base.get("period", str(year)), "year": int(year), "n_days": base.get("n_days"), "nav": end_equity / start_equity,
            **{key: (end[key] - start[key]) / start_equity for key in keys}, "start_date": part["date"][0].isoformat(),
            "end_date": part["date"][-1].isoformat(), "correlation": by_year.get(int(year), {}),
        })
        start_equity, start = end_equity, end
    return rows


def pillar_risks(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """各腿自身的年化波动与波动贡献占比：``r_p`` = 该腿当日损益 / 前一日收盘总权益，``ann_vol`` 是它的样本标准差 × √365，
    ``vol_contribution = cov(r_p, r_total) / var(r_total)``（``r_total`` 是账户日收益），四腿之和为 1。"""
    out: dict[str, Any] = {"n_days": 0, **{p: {"ann_vol": None, "vol_contribution": None} for p in QUAD_PILLARS}}
    daily = daily_returns(timestamps, equity, ledger, initial_equity=initial_equity)
    if not daily.height:
        return out
    total = daily["equity"].to_numpy()
    r_total = total / np.r_[initial_equity, total[:-1]] - 1.0
    variance = float(np.var(r_total))
    out["n_days"] = int(daily.height)
    for pillar in QUAD_PILLARS:
        returns = daily[f"{pillar}_ret"].to_numpy()
        finite = returns[np.isfinite(returns)]
        out[pillar] = {
            "ann_vol": float(np.std(finite, ddof=1)) * math.sqrt(tp.VOL_ANNUALIZATION_DAYS) if finite.size > 1 else None,
            "vol_contribution": (
                float(np.mean((returns - returns.mean()) * (r_total - r_total.mean())) / variance)
                if finite.size == returns.size and variance > 0.0 else None
            ),
        }
    return out


__all__ = [
    "AI", "AI_FLAT_ROW", "AI_LEDGER_COLUMNS", "CARRY_ONLY", "DELEVERAGE", "DELEVERAGE_MODE", "QUAD_FLOWS", "QUAD_LABELS", "QUAD_LEDGER_SCHEMA",
    "QUAD_PILLARS", "XAI_FLOW_KEYS", "XAI_NAME", "XAI_RESERVED", "AiLeg", "CapPlan", "MarginGuard", "QuadAccount", "QuadResult",
    "StandaloneAccount", "ai_legs_attribution", "check_xai_name", "correlation_matrix", "daily_returns", "pillar_correlation", "pillar_risks",
    "pillar_series", "quad_account_check", "quad_attribution", "run_quad", "xai_ledger_columns", "xai_series", "yearly_table",
    "NETTING_TOL_EQUITY", "NETTING_TOL_HOURS", "SPOT_COLLATERAL_MAX", "check_spot_collateral_ratio", "netting_identity_tol",
]
