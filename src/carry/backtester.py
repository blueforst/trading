"""【支柱 B · 引擎】Delta 中性期现资金费率套利引擎（docs/PHASE5_DUAL_PILLAR_SPEC.md 3.2、第 4 节）。

每个配对 = 现货多头 + 1× 永续空头，按乘数 ``M`` 做严格 1:1 的底层币数对冲：买 ``Q_spot = N / P_spot`` 个币，做空
``Q_perp = Q_spot / M`` 张永续（``M`` = 一张永续对应的现货计价币数）。价格同涨同跌时方向性损益抵消，净损益只来自
**基差变化 + 资金费净额 − 四条腿的手续费**。

账本模型（绝对金额账本；现金收支全部经 ``account.post``，权益由 ``account.equity`` 给出）
----------------------------------------------------------------------------------------
* **现货腿买入**：从账户现金实扣买币本金 ``N`` 与现货手续费 ``N × fee_spot``——买现货的钱是真的花出去了；
* **永续腿开空**：不占用本金，只扣开仓手续费 ``N_perp × fee_perp``；持有期间按 ``-Q_perp × (C_perp - P_perp,entry)`` 计浮盈；
* **平仓**：卖出全部现货回笼 ``Q × P_spot``（扣现货平仓费），买回永续把已实现损益 ``Q_perp × (P_entry - P_exit)`` 入现金
  （扣永续平仓费）；
* **资金费**：结算小时**结束前一直持有**的空头入账 ``+Q_perp × C_perp × funding_rate``（正费率收钱、负费率付钱）。
  在结算小时开盘才建仓的配对不计当小时结算，在结算小时开盘平仓的配对也不计（与分支一的差别见模块末尾「口径说明」）；
* **权益恒等式**：``Total_Equity = USDT_Cash + Spot_Market_Value + Perp_Unrealized_PnL``，
  ``Futures_Equity = USDT_Cash + Perp_Unrealized_PnL``（账户里全部永续合约的保证金权益）。

事件顺序（每个小时 ``t``，1H 柱 ``[t, t+1h)``；统一账户按同样的顺序调用这些钩子）
------------------------------------------------------------------------------------
0. ``on_hour_begin``：月初刷新当月套利池（掉出池子的已持仓不强平，只是当月不能再新开仓）；
1. ``on_decided``（每 8 小时，``00:00 / 08:00 / 16:00 UTC``）：用 ``t - 1h`` 那根已闭合 K 线的信号做开平仓决策，排队到开盘成交；
   持仓：``|basis| > 3%`` → 紧急退出；满 ``min_hold_hours`` 后 ``ann_fund_3d < 0`` 或 ``ann_fund_7d < 0.05`` → 常规退出；
   空仓且在当月池内：``ann_fund_7d >= 0.15`` 且 ``ann_fund_3d >= 0.15`` 且 ``basis >= -0.001`` → 按 ``ann_fund_7d`` 降序分配；
2. ``on_open_reduce``（开盘，先减后加）：保证金警戒减半 → 排队的平仓（任一端缺线的配对顺延到之后第一根两腿都有效的 K 线；
   缺线强平的配对，没有有效 K 线的那条腿按最后有效 ``close`` 成交）；
3. ``on_open_increase``：排队的新开仓（两腿都要有有效 K 线才成交，到下一个决策点仍未成交则作废）；
4. ``on_settled``：资金费结算；
5. ``on_hour_end``：盯市；任一端连续 24 小时缺线 → 排队紧急强平，且该配对当月不再新开仓；
6. 账户在盘后记一行账本并检查保证金警戒线（``Futures_Equity / Perp_Gross_Notional < 30%`` → 下一小时开盘把全部配对减半，
   卖出一半现货回笼现金补保证金；仍然不足则再减半）。

成交价与费率
------------
* 两腿都在该小时 1H ``open`` 成交；只有一条腿有有效 K 线时（强平 / 减半），另一条腿按它最后有效的 ``close`` 成交并在
  成交明细里标 ``priced_by = "last_close"``（阶段七的基差锚定定价见下方「阶段七可选口径」）；
* ``fee_spot = spot_fee_multiple × fee_perp``（规格书锁定 1.25）。常规开平仓用常规费率；紧急退出（期现脱锚、缺线强平）与
  保证金减半用 Taker 费率 ``fee_perp_taker_one_way``（缺省与常规档相同）。小资金 Maker 专项档见 :data:`MAKER_RATES`。

阶段七可选口径（docs/PHASE7_RISK_PARITY_SPEC.md 2.2；默认 ``"last_close"``，账本与阶段五 / 六逐字节相同）
----------------------------------------------------------------------------------------------------
* ``rules.suspended_perp_pricing = "basis_anchored"``：永续腿停牌缺线而现货腿有效时，永续腿的强平价与盯市价不再沿用停牌前的
  最后有效 ``close``，而是 ``现货价 × M × (1 + 最后有效基差)``（最后有效基差 = 最后一个两腿在同一小时都有效的收盘基差），
  成交明细里标 ``priced_by = "basis_anchored"``。两条腿都缺线、或建仓后还没有出现过有效基差时，仍按最后有效 ``close``。
  缺线的小时数照旧按 K 线是否有效计，与定价口径无关。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 决策时刻 ``T`` 读 ``T - 1h`` 那根已闭合 K 线的信号（与分支一“4H 柱闭合才可见、下一根 1H open 成交”同一约定）；
   决策用的那根 K 线任一端缺线时，本次不对该配对做常规决策（缺线由第 5 步的小时级保护兜底）；
2. 期现脱锚 ``|basis| > 3%`` 在 8 小时决策点上用 ``T - 1h`` 的基差检查（不受 72 小时最短持仓限制）；缺线保护按**小时**检查；
3. 结算小时开盘才建仓的配对不计当小时资金费：实盘资金费按结算时点的持仓快照收取，开盘才成交的新仓收不到这一笔
   （分支一对多空对称地计这一笔；套利空头永远在结算时点建仓，照搬会系统性多收一笔）；
4. “剩余现货配额充足”按字面执行：剩余配额不足一个目标权重时跳过该配对，不做部分建仓；账户级 ``2.2×`` 期货保证金上限
   同理，超出可开额度的配对直接跳过；
5. 缺线强平后的配对，到当月结束前不再新开仓（沿用规格书“缺线 → 当月剔除配对”的精神，没有另设参数）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from .signals import HOUR, NAN, PairBars, signal_at
from .universe import next_month

TS = pl.Datetime("ms", "UTC")
EXIT_SIGNAL, EXIT_BASIS, EXIT_STALE, EXIT_OPEN = "signal_exit", "emergency_basis", "emergency_stale", "open"
EXIT_REASONS: tuple[str, ...] = (EXIT_SIGNAL, EXIT_BASIS, EXIT_STALE, EXIT_OPEN)
EXIT_COUNTS: dict[str, str] = {EXIT_SIGNAL: "n_exit_signal", EXIT_BASIS: "n_exit_basis", EXIT_STALE: "n_exit_stale"}  # 平仓原因 → 计数键
OPEN, CLOSE, HALVE = "open", "close", "halve"
SPOT, PERP = "spot", "perp"
BUY, SELL = "buy", "sell"
SUSPENDED_PRICING: tuple[str, ...] = ("last_close", "basis_anchored")  # 停牌永续腿的定价口径（阶段七；默认 last_close）
LAST_CLOSE, BASIS_ANCHORED = SUSPENDED_PRICING
# 小资金 Maker 调仓专项档（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）：常规调仓永续 0.03% / 现货 0.075%，紧急平仓 0.08% / 0.10%
MAKER_RATES: dict[str, float] = {
    "fee_perp_one_way": 0.0003, "fee_spot_one_way": 0.00075, "fee_perp_taker_one_way": 0.0008, "fee_spot_taker_one_way": 0.0010,
}

FILL_SCHEMA: dict[str, pl.DataType] = {
    "time": TS,
    "perp_symbol": pl.String,
    "spot_symbol": pl.String,
    "leg": pl.String,  # spot / perp
    "action": pl.String,  # open / close / halve
    "side": pl.String,  # buy / sell
    "qty": pl.Float64,  # 成交数量（现货 = 币数；永续 = 张数）
    "price": pl.Float64,
    "notional": pl.Float64,
    "fee": pl.Float64,
    "reason": pl.String,  # 平仓原因；开仓为 null
    "priced_by": pl.String,  # open / last_close（缺线腿按最后有效 close 成交）/ basis_anchored（阶段七：缺线的永续腿按现货价 × M × (1 + 最后有效基差)）
}
PAIR_TRADE_SCHEMA: dict[str, pl.DataType] = {
    "perp_symbol": pl.String,
    "spot_symbol": pl.String,
    "multiplier": pl.Int64,
    "signal_time": TS,  # 产生开仓决策的时刻
    "entry_time": TS,
    "entry_spot_price": pl.Float64,
    "entry_perp_price": pl.Float64,
    "exit_time": TS,  # 未平仓时为窗口末尾
    "exit_spot_price": pl.Float64,  # 最后一次减仓的成交价（未平仓时为最后有效 close）
    "exit_perp_price": pl.Float64,
    "qty_spot": pl.Float64,  # 建仓数量（现货币数）
    "notional": pl.Float64,  # 建仓现货本金 = weight × equity_at_entry
    "perp_notional": pl.Float64,  # 建仓时的空头名义额
    "weight": pl.Float64,
    "equity_at_entry": pl.Float64,  # 定仓用的决策时点权益
    "adv_rank": pl.Int64,  # 开仓决策时在当月套利池里的名次
    "entry_ann_fund_7d": pl.Float64,
    "holding_hours": pl.Float64,
    "exit_reason": pl.String,
    "n_halvings": pl.Int64,
    "is_open": pl.Boolean,
    "spot_pnl": pl.Float64,  # 现货腿已实现损益（未平仓时含浮动）
    "perp_pnl": pl.Float64,  # 永续空头腿已实现损益（未平仓时含浮动）
    "funding_pnl": pl.Float64,  # + 为收入
    "fee_spot_open": pl.Float64,
    "fee_spot_close": pl.Float64,  # 含减半时卖出一半现货的费用；未平仓时不含期末卖出的费用
    "fee_perp_open": pl.Float64,
    "fee_perp_close": pl.Float64,
    "net_pnl": pl.Float64,  # spot_pnl + perp_pnl + funding_pnl − 四腿费用
}
ACCOUNT_LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": TS,
    # 资产负债表（该小时收盘后）
    "equity": pl.Float64,
    "usdt_cash": pl.Float64,
    "spot_mv": pl.Float64,
    "perp_upnl": pl.Float64,
    # 期货保证金
    "perp_gross_notional": pl.Float64,  # 账户里全部永续合约的名义额
    "futures_equity": pl.Float64,
    "margin_ratio": pl.Float64,  # futures_equity / perp_gross_notional；没有永续仓位时为 NaN
    "margin_guard": pl.Boolean,  # 本小时盘后触发保证金警戒（下一小时开盘把全部配对减半）
    # Carry 持仓
    "n_pairs": pl.UInt32,
    "spot_weight": pl.Float64,  # spot_mv / equity
    "carry_perp_notional": pl.Float64,
    "carry_unrealized": pl.Float64,  # 现货浮动 + 永续空头浮动
    # 以下六列是该小时内的流量（不是累计值）
    "carry_realized_pnl": pl.Float64,  # 现货腿 + 永续腿的已实现损益（基差盈亏）
    "carry_fees_spot": pl.Float64,
    "carry_fees_perp": pl.Float64,
    "carry_funding_pnl": pl.Float64,
    "carry_traded": pl.Float64,  # 四条腿的成交额之和
    "carry_n_halvings": pl.UInt32,  # 本小时发生的保证金减半次数（0 / 1）
}
COUNT_KEYS: tuple[str, ...] = (
    "n_decisions",  # 8H 决策点数
    "n_entry_signals",  # 满足三道开仓条件的 (配对, 决策点) 数
    "n_blocked_positions",  # 因同时持仓上限被挡
    "n_blocked_spot_quota",  # 因现货配额不足被挡
    "n_blocked_margin",  # 因账户级期货保证金上限被挡
    "n_blocked_month",  # 因当月缺线强平过被挡
    "n_expired_opens",  # 到下一个决策点仍未成交而作废的开仓
    "n_exit_signal", "n_exit_basis", "n_exit_stale",
    "n_halvings",  # 全程保证金减半次数
    "margin_guard_hours",  # 盘后处于保证金警戒线以下的小时数
)
# ---- 阶段二十七 Track 3：闲置保证金机会型副档（docs/PHASE27_REGISTER.md 第 3.4 节、口径 K27-8；CarryRules 的四个 idle_* 键默认全 None = 关闭）----
# 开关打开时 counts 另多出下面四个键；关闭时没有这些键（与阶段二十六及以前逐字节相同）
IDLE_COUNT_KEYS: tuple[str, ...] = (
    "n_idle_entry_signals",  # 满足机会型区间与基差条件的 (配对, 决策点) 数
    "n_idle_blocked_leverage",  # 因账户杠杆 / 现货占用闸关闭而被挡的机会型候选 (配对, 决策点) 数
    "n_idle_blocked_spot",  # 因机会型现货封顶（排队之后含排队的现货总权重 <= idle_max_spot_weight）被挡的候选数
    "n_idle_opens",  # 成交的机会型配对数
)
IDLE_TIER, MAIN_TIER = "idle", "main"
IDLE_RULE_KEYS: tuple[str, ...] = ("idle_entry_ann_fund", "idle_exit_ann_fund_7d", "idle_max_perp_leverage", "idle_max_spot_weight")


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CarryRules:
    """开平仓规则与配额（规格书 3.2 的锁定常数）。"""

    eval_hours: int = 8
    entry_ann_fund_7d: float = 0.15
    entry_ann_fund_3d: float = 0.15
    entry_basis_min: float = -0.0010
    exit_ann_fund_3d: float = 0.0
    exit_ann_fund_7d: float = 0.05
    min_hold_hours: int = 72
    emergency_basis_abs: float = 0.03
    stale_hours: int = 24
    max_positions: int = 5
    pair_spot_weight: float = 0.12
    max_total_spot_weight: float = 0.60
    suspended_perp_pricing: str = LAST_CLOSE  # 阶段七：停牌永续腿的定价口径（见模块文档「阶段七可选口径」）
    # ---- 阶段二十七 Track 3：闲置保证金机会型副档（四个键默认全 None = 关闭；须同时声明或全为 None；docs/PHASE27_REGISTER.md 口径 K27-8）----
    idle_entry_ann_fund: float | None = None  # 机会型开仓的 7 日年化资金费下限（主档与机会型之间的区间 [idle, entry)）
    idle_exit_ann_fund_7d: float | None = None  # 开关打开时全部既有持仓（主档与机会型）的 7 日年化离场线
    idle_max_perp_leverage: float | None = None  # 放行机会型开仓的账户条件：开盘前已持永续总杠杆 <= 该值
    idle_max_spot_weight: float | None = None  # 放行与封顶：排队之后含排队的现货总权重不超过该值

    def __post_init__(self) -> None:
        if self.eval_hours < 1 or 24 % self.eval_hours != 0:
            raise ValueError("eval_hours 必须能整除 24 小时")
        if min(self.min_hold_hours, self.stale_hours, self.max_positions) < 1:
            raise ValueError("min_hold_hours / stale_hours / max_positions 必须 >= 1")
        if self.pair_spot_weight <= 0 or self.max_total_spot_weight <= 0:
            raise ValueError("pair_spot_weight 与 max_total_spot_weight 必须 > 0")
        if self.pair_spot_weight > self.max_total_spot_weight:
            raise ValueError("pair_spot_weight 不能超过 max_total_spot_weight")
        if self.emergency_basis_abs <= 0:
            raise ValueError("emergency_basis_abs 必须 > 0")
        if self.suspended_perp_pricing not in SUSPENDED_PRICING:
            raise ValueError(f"suspended_perp_pricing 只能是 {SUSPENDED_PRICING} 之一，得到 {self.suspended_perp_pricing!r}")
        idle = (self.idle_entry_ann_fund, self.idle_exit_ann_fund_7d, self.idle_max_perp_leverage, self.idle_max_spot_weight)
        if any(value is not None for value in idle):  # 阶段二十七 Track 3：四个键须同时声明，且都是正的有限数
            if any(value is None for value in idle):
                raise ValueError("机会型副档的四个键 idle_entry_ann_fund / idle_exit_ann_fund_7d / idle_max_perp_leverage / idle_max_spot_weight 须同时声明或全为 null")
            if any(not math.isfinite(float(value)) or float(value) <= 0 for value in idle):
                raise ValueError("机会型副档的四个键都必须 > 0 且有限")
            if not self.idle_entry_ann_fund < self.entry_ann_fund_7d:
                raise ValueError("idle_entry_ann_fund 必须小于 entry_ann_fund_7d（机会型区间是 [idle_entry, entry)）")
            if self.idle_max_spot_weight > self.max_total_spot_weight:
                raise ValueError("idle_max_spot_weight 不能超过 max_total_spot_weight")

    @property
    def idle_tier(self) -> bool:
        """阶段二十七 Track 3 的机会型副档开启（四个 ``idle_*`` 键全部给出）。"""
        return self.idle_entry_ann_fund is not None


@dataclass(frozen=True)
class AccountParams:
    """账户级资金与保证金闸门（规格书第 4 节）。"""

    initial_equity: float = 1.0
    max_futures_leverage: float = 2.2
    margin_ratio_floor: float = 0.30

    def __post_init__(self) -> None:
        if self.initial_equity <= 0:
            raise ValueError("initial_equity 必须 > 0")
        if self.max_futures_leverage <= 0:
            raise ValueError("max_futures_leverage 必须 > 0")
        if not 0.0 <= self.margin_ratio_floor < 1.0:
            raise ValueError("margin_ratio_floor 必须在 [0, 1) 内")


@dataclass(frozen=True)
class CarryCost:
    """四条腿的费率：常规档现货单边 = ``spot_fee_multiple × fee_perp_one_way``；紧急平仓另用 Taker 费率。

    ``fee_spot_one_way`` / ``fee_spot_taker_one_way`` 给出时直接采用（小资金 Maker 专项档的现货费率与永续费率不再是 1.25 倍关系）。
    """

    fee_perp_one_way: float = 0.0008
    spot_fee_multiple: float = 1.25
    fee_perp_taker_one_way: float | None = None  # None = 与常规档相同
    fee_spot_one_way: float | None = None  # None = fee_perp_one_way × spot_fee_multiple
    fee_spot_taker_one_way: float | None = None  # None = perp_taker_one_way × spot_fee_multiple

    def __post_init__(self) -> None:
        if self.fee_perp_one_way < 0 or self.spot_fee_multiple <= 0:
            raise ValueError("费率必须 >= 0 且 spot_fee_multiple 必须 > 0")
        for rate in (self.fee_perp_taker_one_way, self.fee_spot_one_way, self.fee_spot_taker_one_way):
            if rate is not None and rate < 0:
                raise ValueError("费率必须 >= 0")

    @property
    def spot_one_way(self) -> float:
        return self.fee_perp_one_way * self.spot_fee_multiple if self.fee_spot_one_way is None else self.fee_spot_one_way

    @property
    def perp_taker_one_way(self) -> float:
        return self.fee_perp_one_way if self.fee_perp_taker_one_way is None else self.fee_perp_taker_one_way

    @property
    def spot_taker_one_way(self) -> float:
        if self.fee_spot_taker_one_way is not None:
            return self.fee_spot_taker_one_way
        return self.perp_taker_one_way * self.spot_fee_multiple

    @property
    def round_trip_one_way_sum(self) -> float:
        """一进一出四条腿的费率之和（按现货名义近似）：2 × (fee_spot + fee_perp)。"""
        return 2.0 * (self.spot_one_way + self.fee_perp_one_way)


# --------------------------------------------------------------------------------------
# 账户协议与单支柱账本
# --------------------------------------------------------------------------------------
class SpotCashAccount:
    """单支柱账本（``Y1``）：``USDT_Cash`` + 现货市值 + 本引擎的永续空头浮盈。

    同时是套利引擎看到的账户接口——统一账户（``src/portfolio/``）实现同名方法后即可挂载同一个引擎：
    ``post``（现金收支）、``equity``（总权益）、``futures_equity``（期货保证金权益）、``new_perp_room``（账户级上限下还能新开的永续名义）。
    """

    def __init__(self, engine: CarryEngine, params: AccountParams) -> None:
        self.engine, self.params = engine, params
        self.usdt_cash = params.initial_equity
        self.rows: list[dict[str, Any]] = []

    def post(self, amount: float) -> None:
        self.usdt_cash += amount

    def equity(self) -> float:
        return self.usdt_cash + self.engine.spot_market_value() + self.engine.perp_unrealized()

    def futures_equity(self) -> float:
        return self.usdt_cash + self.engine.perp_unrealized()

    def new_perp_room(self) -> float:
        return perp_room(
            self.futures_equity(), self.engine.perp_gross_notional(), 0.0, self.params.max_futures_leverage, self.engine.cost,
            min(self.engine.rules.entry_basis_min, 0.0),
        )

    def current_perp_leverage(self) -> float:
        """阶段二十七 Track 3 的账户协议：开盘前本引擎已持永续总名义 ÷ 当前 ``futures_equity``（分母不为正记 ``inf``；只读已持仓）。"""
        equity = self.futures_equity()
        return math.inf if equity <= 0.0 else self.engine.perp_gross_notional() / equity

    def close_hour(self, t: datetime) -> None:
        """盘后记一行账本（含保证金警戒检查）。"""
        self.rows.append({"timestamp": t, **settle_hour(self.engine, usdt_cash=self.usdt_cash)})


def perp_room(
    futures_equity: float, carry_gross: float, extra_gross: float, leverage: float, cost: CarryCost, worst_basis: float,
    spot_collateral_ratio: float = 0.0,
) -> float:
    """账户级上限 ``2.2 × Futures_Equity`` 下还能新开的**永续名义**（单支柱账本与统一账户共用）。

    新开一个配对会立刻压低期货保证金权益：买现货花掉 ``N`` 的现金（``USDT_Cash`` 减少，现货市值不计入 ``Futures_Equity``），
    两条腿再各付一笔开仓费。设现货名义 ``N``、永续名义 ``P = N × (1 + basis)``，成交后仍须满足
    ``已有名义 + P <= leverage × (Futures_Equity − N × (1 + fee_spot) − P × fee_perp)``，即

    ``P × [1 + leverage × fee_perp + leverage × (1 + fee_spot) / (1 + basis)] <= leverage × Futures_Equity − 已有名义``。

    右边的余额除以方括号（``basis`` 取允许的最深贴水，结果偏保守）就是这里返回的额度；``extra_gross`` 是账户里不属于本引擎的
    永续名义（统一账户的 CTA 腿；单支柱为 0）。只按成交前的权益算额度的话，成交后的名义敞口会超出上限。
    ``spot_collateral_ratio``（阶段二十七 Track 3 的只读情景参考，缺省 ``0.0`` = 原式）是现货市值计入期货保证金权益的比例：
    非零时买现货只占用 ``(1 − ratio) × N`` 的期货保证金权益。
    """
    divisor = 1.0 + leverage * cost.fee_perp_one_way + leverage * (1.0 + cost.spot_one_way) / (1.0 + worst_basis)
    if spot_collateral_ratio != 0.0:
        divisor = 1.0 + leverage * cost.fee_perp_one_way + leverage * (1.0 - spot_collateral_ratio + cost.spot_one_way) / (1.0 + worst_basis)
    return (leverage * futures_equity - carry_gross - extra_gross) / divisor


def settle_hour(
    engine: CarryEngine, *, usdt_cash: float, extra_upnl: float = 0.0, extra_gross: float = 0.0, spot_collateral: float = 0.0
) -> dict[str, Any]:
    """盘后结算：按资产负债表恒等式拼出本小时账本行里 Carry 与账户层面的各列（不含 ``timestamp``），并执行保证金警戒检查。

    ``extra_upnl`` / ``extra_gross`` 是账户里不属于本引擎的永续浮盈与名义额（统一账户的 CTA 腿；单支柱为 0）。
    ``perp_upnl`` 与 ``perp_gross_notional`` 记的是**全账户**的口径，所以 ``Futures_Equity / Perp_Gross_Notional`` 是账户级保证金率。
    ``spot_collateral``（阶段二十七 Track 3，缺省 ``0.0`` = 原式）是现货市值里计入期货保证金权益的部分（统一保证金账户的质押折算），
    非零时账本行的 ``futures_equity`` / ``margin_ratio`` 与 30% 警戒线都读折算后的权益。
    """
    params = engine.params
    spot_mv, upnl, gross = engine.spot_market_value(), engine.perp_unrealized(), engine.perp_gross_notional()
    perp_upnl, perp_gross = upnl + extra_upnl, gross + extra_gross
    equity, futures_equity = usdt_cash + spot_mv + perp_upnl, usdt_cash + perp_upnl
    if spot_collateral != 0.0:
        futures_equity = usdt_cash + perp_upnl + spot_collateral
    ratio = futures_equity / perp_gross if perp_gross > 0.0 else NAN
    guard = perp_gross > 0.0 and ratio < params.margin_ratio_floor
    if guard:  # 盘后跌破警戒线：下一小时开盘把全部 Carry 配对减半
        engine.halve_pending = True
        engine.counts["margin_guard_hours"] += 1
    return {
        "equity": equity, "usdt_cash": usdt_cash, "spot_mv": spot_mv, "perp_upnl": perp_upnl,
        "perp_gross_notional": perp_gross, "futures_equity": futures_equity, "margin_ratio": ratio, "margin_guard": guard,
        "n_pairs": len(engine.held), "spot_weight": spot_mv / equity if equity > 0.0 else NAN,
        "carry_perp_notional": gross, "carry_unrealized": engine.unrealized(),
        "carry_realized_pnl": engine.flow["realized_pnl"], "carry_fees_spot": engine.flow["fee_spot"],
        "carry_fees_perp": engine.flow["fee_perp"], "carry_funding_pnl": engine.flow["funding_pnl"],
        "carry_traded": engine.flow["traded"], "carry_n_halvings": engine.flow["n_halvings"],
    }


# --------------------------------------------------------------------------------------
# 引擎
# --------------------------------------------------------------------------------------
@dataclass
class _Pair:
    j: int
    qty_spot: float
    qty_perp: float
    signal_time: datetime
    entry_time: datetime
    entry_spot_price: float
    entry_perp_price: float
    notional: float
    perp_notional: float
    weight: float
    equity_at_entry: float
    adv_rank: int
    entry_ann_fund_7d: float
    last_spot: float
    last_perp: float
    realized_spot: float = 0.0
    realized_perp: float = 0.0
    funding: float = 0.0
    fee_spot_open: float = 0.0
    fee_spot_close: float = 0.0
    fee_perp_open: float = 0.0
    fee_perp_close: float = 0.0
    stale_hours: int = 0
    n_halvings: int = 0
    force_close: bool = False
    last_basis: float = NAN  # 最后一次两腿同一小时都有效时的收盘基差（阶段七 basis_anchored 的锚；出现之前为 NaN）


@dataclass(frozen=True)
class _OpenOrder:
    j: int
    weight: float
    equity_at_entry: float
    signal_time: datetime
    expire_time: datetime
    adv_rank: int
    ann_fund_7d: float
    tier: str = MAIN_TIER  # 阶段二十七 Track 3：main（主档）/ idle（机会型副档）；开关关闭时恒为 main


@dataclass(frozen=True)
class CarryResult:
    start: datetime
    end: datetime
    initial_equity: float
    cost: CarryCost
    timestamps: pl.Series
    equity: np.ndarray
    ledger: pl.DataFrame
    trades: pl.DataFrame  # 每个配对持仓一段（开仓 → 平仓 / 期末未平仓）
    fills: pl.DataFrame  # 逐腿成交明细
    counts: dict[str, int]

    @property
    def dates(self) -> pl.Series:
        return self.timestamps.dt.date()


class CarryEngine:
    """套利引擎：只持有配对仓位并通过 ``account`` 记账，自身不保存现金。钩子的调用顺序见模块文档。"""

    def __init__(
        self, bars: PairBars, pools: dict[datetime, list[str]], rules: CarryRules, params: AccountParams, cost: CarryCost
    ) -> None:
        self.bars, self.rules, self.params, self.cost = bars, rules, params, cost
        self.multipliers = bars.multipliers  # 各配对一张永续对应的现货计价币数 M（行情数组构造之后不再改变）
        self.index = bars.pair_index
        self.month_stamps = sorted(pools)
        self.pools = pools
        self.current_pool: list[int] = []
        self.pool_ptr = 0
        self.account: Any = None  # 账户（SpotCashAccount 或统一账户），由 run_carry_backtest / src/portfolio 挂载
        self.held: dict[int, _Pair] = {}
        self.pending_opens: list[_OpenOrder] = []
        self.pending_exits: list[tuple[int, str]] = []
        self.halve_pending = False
        self.blocked_until: dict[int, datetime] = {}  # 缺线强平的配对 → 当月结束时刻（之前不再新开仓）
        self.fill_rows: list[tuple] = []
        self.trade_rows: list[tuple] = []
        self.counts: dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
        if rules.idle_tier:  # 阶段二十七 Track 3：机会型副档打开时 counts 另多出四个键（关闭时没有，逐字节不变）
            self.counts.update(dict.fromkeys(IDLE_COUNT_KEYS, 0))
        self.flow = self._zero_flow()

    # ---- 持仓的市值与名义 ----
    def spot_market_value(self) -> float:
        return sum(pos.qty_spot * pos.last_spot for pos in self.held.values())

    def perp_unrealized(self) -> float:
        return sum(pos.qty_perp * (pos.entry_perp_price - pos.last_perp) for pos in self.held.values())

    def perp_gross_notional(self) -> float:
        return sum(pos.qty_perp * pos.last_perp for pos in self.held.values())

    def unrealized(self) -> float:
        """现货腿浮动 + 永续空头浮动。"""
        return sum(
            pos.qty_spot * (pos.last_spot - pos.entry_spot_price)
            + pos.qty_perp * (pos.entry_perp_price - pos.last_perp)
            for pos in self.held.values()
        )

    @staticmethod
    def _zero_flow() -> dict[str, float]:
        return {"realized_pnl": 0.0, "fee_spot": 0.0, "fee_perp": 0.0, "funding_pnl": 0.0, "traded": 0.0, "n_halvings": 0}

    def _post(self, amount: float) -> None:
        assert self.account is not None, "套利引擎尚未挂载账户"
        self.account.post(amount)

    # ---- 钩子 0：小时开始 ----
    def on_hour_begin(self, t: datetime) -> None:
        self.flow = self._zero_flow()
        while self.pool_ptr < len(self.month_stamps) and self.month_stamps[self.pool_ptr] <= t:
            members = self.pools[self.month_stamps[self.pool_ptr]]
            self.current_pool = [self.index[s] for s in members if s in self.index]
            self.pool_ptr += 1
            self.blocked_until = {j: until for j, until in self.blocked_until.items() if until > t}

    # ---- 钩子 1：决策 ----
    def _legs_valid(self, j: int, i: int) -> bool:
        return bool(self.bars.perp_valid[j, i] and self.bars.spot_valid[j, i])

    def _queue_exit(self, j: int, reason: str) -> None:
        if not any(q == j for q, _ in self.pending_exits):
            self.pending_exits.append((j, reason))
            self.counts[EXIT_COUNTS[reason]] += 1

    def on_decided(self, t: datetime, i: int) -> None:
        if t.hour % self.rules.eval_hours:
            return
        self._decide(t, i)

    def _decide(self, t: datetime, i: int) -> None:
        assert self.account is not None
        rules, bars = self.rules, self.bars
        self.counts["n_decisions"] += 1
        kept = [order for order in self.pending_opens if order.expire_time > t]
        self.counts["n_expired_opens"] += len(self.pending_opens) - len(kept)
        self.pending_opens = kept
        equity = self.account.equity()
        # (a) 持仓：紧急期现脱锚退出；满最短持仓后的常规退出
        queued = {j for j, _ in self.pending_exits}
        for j, pos in list(self.held.items()):
            if j in queued:
                continue
            signal = signal_at(bars, j, i - 1)
            if signal is None:
                continue
            ann7, ann3, basis = signal
            if abs(basis) > rules.emergency_basis_abs:
                self._queue_exit(j, EXIT_BASIS)
            elif (
                (t - pos.entry_time) >= timedelta(hours=rules.min_hold_hours)
                and (ann3 < rules.exit_ann_fund_3d or ann7 < self.exit_line_7d)
            ):
                self._queue_exit(j, EXIT_SIGNAL)
        if equity <= 0.0:
            return
        # (b) 空仓且在当月套利池内：开仓。按 ann_fund_7d 降序分配，受持仓数、现货配额与账户级保证金上限约束
        room_positions = rules.max_positions - len(self.held) - len(self.pending_opens)
        spot_room = rules.max_total_spot_weight - self.spot_market_value() / equity
        perp_room = self.account.new_perp_room()
        pending = {order.j for order in self.pending_opens}
        candidates: list[tuple[float, float, int, int]] = []
        for rank, j in enumerate(self.current_pool, start=1):
            if j in self.held or j in pending:
                continue
            if t < self.blocked_until.get(j, t):  # 当月缺线强平过：不再新开仓
                self.counts["n_blocked_month"] += 1
                continue
            signal = signal_at(bars, j, i - 1)
            if signal is None:
                continue
            ann7, ann3, basis = signal
            if ann7 >= rules.entry_ann_fund_7d and ann3 >= rules.entry_ann_fund_3d and basis >= rules.entry_basis_min:
                candidates.append((ann7, basis, rank, j))
        candidates.sort(key=lambda item: (-item[0], item[2]))
        for ann7, basis, rank, j in candidates:
            self.counts["n_entry_signals"] += 1
            notional = rules.pair_spot_weight * equity
            if len(self.pending_opens) >= room_positions:
                self.counts["n_blocked_positions"] += 1
            elif notional / equity > spot_room:
                self.counts["n_blocked_spot_quota"] += 1
            elif notional * (1.0 + basis) > perp_room:
                self.counts["n_blocked_margin"] += 1
            else:
                self.pending_opens.append(
                    _OpenOrder(j, rules.pair_spot_weight, equity, t, t + timedelta(hours=rules.eval_hours), rank, ann7)
                )
                spot_room -= notional / equity
                perp_room -= notional * (1.0 + basis)
        if rules.idle_tier:  # 阶段二十七 Track 3：机会型副档排在主档之后（开关关闭时这一段不存在）
            self._decide_idle(t, i, equity, room_positions, spot_room, perp_room, pending)

    @property
    def exit_line_7d(self) -> float:
        """常规退出的 7 日年化离场线：机会型副档打开时全部既有持仓（主档与机会型开的）按 ``idle_exit_ann_fund_7d``，否则按 ``exit_ann_fund_7d``。"""
        return self.rules.exit_ann_fund_7d if self.rules.idle_exit_ann_fund_7d is None else float(self.rules.idle_exit_ann_fund_7d)

    def _decide_idle(
        self, t: datetime, i: int, equity: float, room_positions: int, spot_room: float, perp_room: float, pending: set[int]
    ) -> None:
        """闲置保证金机会型副档（docs/PHASE27_REGISTER.md 口径 K27-8）：只读一次账户开盘前的已持永续总杠杆 ``current_perp_leverage()``，
        杠杆闸（``<= idle_max_perp_leverage``）与现货占用闸（含排队开仓的现货总权重 ``< idle_max_spot_weight``）都开时才放行
        ``[idle_entry, entry)`` 区间的候选（排序在主档之后、同按 ``ann_fund_7d`` 降序），仍受持仓数、主档现货配额与账户级保证金上限约束，
        另加机会型封顶：排队之后（含排队）的现货总权重不超过 ``idle_max_spot_weight``。全因果：只读已持仓与本轮主档已排队的指令。"""
        rules, bars = self.rules, self.bars
        assert rules.idle_entry_ann_fund is not None and rules.idle_max_perp_leverage is not None and rules.idle_max_spot_weight is not None
        if not hasattr(self.account, "current_perp_leverage"):  # 三支柱账户不实现这个协议（单支柱账本与四支柱账户各实现一份）
            raise ValueError("机会型副档需要账户协议 current_perp_leverage()：只有单支柱账本与四支柱统一账户实现")
        queued_spot = (self.spot_market_value() + math.fsum(order.weight * order.equity_at_entry for order in self.pending_opens)) / equity
        gate = self.account.current_perp_leverage() <= float(rules.idle_max_perp_leverage) and queued_spot < float(rules.idle_max_spot_weight)
        candidates: list[tuple[float, float, int, int]] = []
        for rank, j in enumerate(self.current_pool, start=1):
            if j in self.held or j in pending:
                continue
            if t < self.blocked_until.get(j, t):  # 当月缺线强平过：不再新开仓
                continue
            signal = signal_at(bars, j, i - 1)
            if signal is None:
                continue
            ann7, ann3, basis = signal
            main = ann7 >= rules.entry_ann_fund_7d and ann3 >= rules.entry_ann_fund_3d
            if not main and ann7 >= float(rules.idle_entry_ann_fund) and basis >= rules.entry_basis_min:
                candidates.append((ann7, basis, rank, j))
        candidates.sort(key=lambda item: (-item[0], item[2]))
        for ann7, basis, rank, j in candidates:
            self.counts["n_idle_entry_signals"] += 1
            if not gate:
                self.counts["n_idle_blocked_leverage"] += 1
                continue
            notional = rules.pair_spot_weight * equity
            if queued_spot + notional / equity > float(rules.idle_max_spot_weight):
                self.counts["n_idle_blocked_spot"] += 1
            elif len(self.pending_opens) >= room_positions:
                self.counts["n_blocked_positions"] += 1
            elif notional / equity > spot_room:
                self.counts["n_blocked_spot_quota"] += 1
            elif notional * (1.0 + basis) > perp_room:
                self.counts["n_blocked_margin"] += 1
            else:
                self.pending_opens.append(
                    _OpenOrder(j, rules.pair_spot_weight, equity, t, t + timedelta(hours=rules.eval_hours), rank, ann7, IDLE_TIER)
                )
                queued_spot += notional / equity
                spot_room -= notional / equity
                perp_room -= notional * (1.0 + basis)

    # ---- 成交 ----
    def _fill(
        self, t: datetime, j: int, leg: str, action: str, side: str, qty: float, price: float, notional: float, fee: float,
        reason: str | None, priced_by: str,
    ) -> None:
        pair = self.bars.pairs.row(j, named=True)
        self.fill_rows.append((
            t, pair["perp_symbol"], pair["spot_symbol"], leg, action, side, qty, price, notional, fee, reason, priced_by
        ))

    # ---- 阶段二十四 Track 3：成交探针（只有挂了要看成交的账户——联合层的跨支柱轧差 / 触价撮合模型——时才被调用；否则零改动）----
    def _watching(self) -> bool:
        return self.account is not None and getattr(self.account, "watch_fills", False)

    def _fill_terms(
        self, symbol: str, side: int, t: datetime, price: float, rate: float, rate_taker: float, *, spot: bool = False,
    ) -> tuple[float, float, bool]:
        return self.account.fill_terms("carry", symbol, side, t, price, rate, rate_taker, spot=spot)

    def _note_fill(
        self, symbol: str, side: int, qty: float, price: float, rate: float, at_open: bool, open_price: float, ideal_notional: float,
        rate_maker: float,
    ) -> None:
        self.account.note_fill("carry", symbol, side, qty, price, rate, at_open, open_price, ideal_notional, rate_maker)

    def _open(self, order: _OpenOrder, t: datetime, i: int) -> None:
        bars, cost = self.bars, self.cost
        j = order.j
        multiplier = float(self.multipliers[j])
        ps, pp = float(bars.spot_open[j, i]), float(bars.perp_open[j, i])
        rate_spot, rate_perp = cost.spot_one_way, cost.fee_perp_one_way
        spot_open, perp_open, at_open_spot, at_open_perp = ps, pp, True, True  # 现货腿不进轧差 / 披露，只有永续腿记下开盘价
        pair = None
        if self._watching():  # 阶段二十四 Track 3 (C)：maker 档两条腿各自的触价撮合（现货腿的回退价是现货 close）
            pair = bars.pairs.row(j, named=True)
            ps, rate_spot, at_open_spot = self._fill_terms(pair["spot_symbol"], 1, t, ps, rate_spot, cost.spot_taker_one_way, spot=True)
            pp, rate_perp, at_open_perp = self._fill_terms(pair["perp_symbol"], -1, t, pp, rate_perp, cost.perp_taker_one_way)
        notional = order.weight * order.equity_at_entry
        qty_spot = notional / ps
        qty_perp = qty_spot / multiplier
        perp_notional = qty_perp * pp
        ideal_perp = notional / spot_open / multiplier * perp_open  # 两条腿都按开盘价成交时的永续腿名义（现货腿的数量决定永续腿的数量）
        fee_spot, fee_perp = notional * rate_spot, perp_notional * rate_perp
        self._post(-(notional + fee_spot + fee_perp))  # 买币本金 + 两条腿的开仓费，实打实从现金里扣
        self.flow["fee_spot"] += fee_spot
        self.flow["fee_perp"] += fee_perp
        self.flow["traded"] += notional + perp_notional
        self.held[j] = _Pair(
            j=j, qty_spot=qty_spot, qty_perp=qty_perp, signal_time=order.signal_time, entry_time=t, entry_spot_price=ps,
            entry_perp_price=pp, notional=notional, perp_notional=perp_notional, weight=order.weight,
            equity_at_entry=order.equity_at_entry, adv_rank=order.adv_rank, entry_ann_fund_7d=order.ann_fund_7d,
            last_spot=ps, last_perp=pp, fee_spot_open=fee_spot, fee_perp_open=fee_perp,
        )
        if order.tier == IDLE_TIER:  # 阶段二十七 Track 3：成交的机会型配对（开关关闭时没有这个键、也不会走到这里）
            self.counts["n_idle_opens"] += 1
        self._fill(t, j, SPOT, OPEN, BUY, qty_spot, ps, notional, fee_spot, None, "open" if at_open_spot else "close")
        self._fill(t, j, PERP, OPEN, SELL, qty_perp, pp, perp_notional, fee_perp, None, "open" if at_open_perp else "close")
        if self._watching():  # 阶段二十四 Track 3：只有永续空头腿进轧差（现货腿不进）
            self._note_fill(pair["perp_symbol"], -1, qty_perp, pp, rate_perp, at_open_perp, perp_open, ideal_perp, cost.fee_perp_one_way)

    def _stale_perp_price(self, pos: _Pair, spot_price: float, spot_ok: bool) -> tuple[float, str]:
        """缺线永续腿的成交 / 盯市价与定价标签：默认是最后有效 ``close``；``basis_anchored`` 且现货腿有效时是 ``现货价 × M × (1 + 最后有效基差)``。"""
        if spot_ok and self.rules.suspended_perp_pricing == BASIS_ANCHORED and pos.last_basis == pos.last_basis:
            return spot_price * float(self.multipliers[pos.j]) * (1.0 + pos.last_basis), BASIS_ANCHORED
        return pos.last_perp, LAST_CLOSE

    def _reduce(self, j: int, t: datetime, i: int, frac: float, *, action: str, reason: str | None) -> None:
        """两条腿按同一比例减仓：有有效 K 线的腿按 1H open 成交，缺线的腿按最后有效 close（或阶段七的基差锚定价）成交。"""
        bars, cost, pos = self.bars, self.cost, self.held[j]
        urgent = action != CLOSE or reason == EXIT_BASIS or reason == EXIT_STALE
        rate_spot = cost.spot_taker_one_way if urgent else cost.spot_one_way
        rate_perp = cost.perp_taker_one_way if urgent else cost.fee_perp_one_way
        spot_ok, perp_ok = bool(bars.spot_valid[j, i]), bool(bars.perp_valid[j, i])
        ps = float(bars.spot_open[j, i]) if spot_ok else pos.last_spot
        if perp_ok:
            pp, priced_by = float(bars.perp_open[j, i]), OPEN
        else:
            pp, priced_by = self._stale_perp_price(pos, ps, spot_ok)
        at_open_spot, at_open_perp, pair, perp_open = spot_ok, perp_ok, None, pp
        spot_priced_by = "open" if spot_ok else "last_close"
        if not urgent and self._watching():  # 阶段二十四 Track 3 (C)：常规平仓两条腿各自的触价撮合（紧急平仓价格与费率不变）
            pair = bars.pairs.row(j, named=True)
            if spot_ok:
                ps, rate_spot, at_open_spot = self._fill_terms(pair["spot_symbol"], -1, t, ps, rate_spot, cost.spot_taker_one_way, spot=True)
                spot_priced_by = "open" if at_open_spot else "close"  # 触价回退：按现货 close 成交
            if perp_ok:
                pp, rate_perp, at_open_perp = self._fill_terms(pair["perp_symbol"], 1, t, pp, rate_perp, cost.perp_taker_one_way)
        qty_spot, qty_perp = pos.qty_spot * frac, pos.qty_perp * frac
        spot_value = qty_spot * ps
        realized_spot = qty_spot * (ps - pos.entry_spot_price)
        realized_perp = qty_perp * (pos.entry_perp_price - pp)
        fee_spot, fee_perp = spot_value * rate_spot, qty_perp * pp * rate_perp
        self._post(spot_value + realized_perp - fee_spot - fee_perp)
        pos.qty_spot -= qty_spot
        pos.qty_perp -= qty_perp
        pos.realized_spot += realized_spot
        pos.realized_perp += realized_perp
        pos.fee_spot_close += fee_spot
        pos.fee_perp_close += fee_perp
        self.flow["realized_pnl"] += realized_spot + realized_perp
        self.flow["fee_spot"] += fee_spot
        self.flow["fee_perp"] += fee_perp
        self.flow["traded"] += spot_value + qty_perp * pp
        self._fill(t, j, SPOT, action, SELL, qty_spot, ps, spot_value, fee_spot, reason, spot_priced_by)
        self._fill(t, j, PERP, action, BUY, qty_perp, pp, qty_perp * pp, fee_perp, reason, "close" if perp_ok and not at_open_perp else priced_by)
        if not urgent and perp_ok and qty_perp != 0.0 and self._watching():  # 阶段二十四 Track 3：只有永续腿进轧差（现货腿不进）
            self._note_fill(pair["perp_symbol"], 1, qty_perp, pp, rate_perp, at_open_perp, perp_open, abs(qty_perp) * perp_open, cost.fee_perp_one_way)
        if action == HALVE:
            pos.n_halvings += 1
            self.counts["n_halvings"] += 1
            self.flow["n_halvings"] += 1
            return
        fees = pos.fee_spot_open + pos.fee_spot_close + pos.fee_perp_open + pos.fee_perp_close
        spot_pnl, perp_pnl = pos.realized_spot, pos.realized_perp
        self.trade_rows.append(self._trade_row(pos, t, ps, pp, reason or EXIT_SIGNAL, False, spot_pnl, perp_pnl, pos.funding, fees))
        del self.held[j]
        self.pending_exits = [(q, r) for q, r in self.pending_exits if q != j]
        if reason == EXIT_STALE:  # 缺线强平的配对：当月不再新开仓
            self.blocked_until[j] = next_month(t)

    def _trade_row(
        self, pos: _Pair, exit_time: datetime, ps: float, pp: float, reason: str, is_open: bool, spot_pnl: float, perp_pnl: float,
        funding: float, fees: float,
    ) -> tuple:
        pair = self.bars.pairs.row(pos.j, named=True)
        return (
            pair["perp_symbol"], pair["spot_symbol"], int(pair["multiplier"]), pos.signal_time, pos.entry_time,
            pos.entry_spot_price, pos.entry_perp_price, exit_time, ps, pp, pos.notional / pos.entry_spot_price, pos.notional,
            pos.perp_notional, pos.weight, pos.equity_at_entry, pos.adv_rank, pos.entry_ann_fund_7d,
            (exit_time - pos.entry_time) / HOUR, reason, pos.n_halvings, is_open, spot_pnl, perp_pnl, funding,
            pos.fee_spot_open, pos.fee_spot_close, pos.fee_perp_open, pos.fee_perp_close, spot_pnl + perp_pnl + funding - fees,
        )

    # ---- 钩子 2 / 3：开盘成交（先减后加） ----
    def on_open_reduce(self, t: datetime, i: int) -> None:
        if self.halve_pending and self.held:  # 保证金警戒：全部配对减半，卖出一半现货回笼现金补期货保证金
            for j in list(self.held):
                self._reduce(j, t, i, 0.5, action=HALVE, reason="margin_halve")
            self.halve_pending = False
        for j, reason in list(self.pending_exits):
            pos = self.held.get(j)
            if pos is not None and (self._legs_valid(j, i) or pos.force_close):
                self._reduce(j, t, i, 1.0, action=CLOSE, reason=reason)

    def on_open_increase(self, t: datetime, i: int) -> None:
        for order in list(self.pending_opens):
            if self._legs_valid(order.j, i):
                self._open(order, t, i)
                self.pending_opens.remove(order)

    # ---- 钩子 4：资金费结算 ----
    def on_settled(self, t: datetime, i: int) -> None:
        bars = self.bars
        for pos in self.held.values():
            f = bars.funding[pos.j, i]
            if f != f or f == 0.0 or pos.entry_time >= t:  # 本小时开盘才建仓的配对不计当小时结算
                continue
            pnl = pos.qty_perp * float(bars.perp_close[pos.j, i]) * float(f)
            pos.funding += pnl
            self._post(pnl)
            self.flow["funding_pnl"] += pnl

    # ---- 钩子 5：盯市与缺线保护 ----
    def on_hour_end(self, t: datetime, i: int) -> None:
        anchored = self.rules.suspended_perp_pricing == BASIS_ANCHORED
        for j, pos in self.held.items():
            ps, pp = self.bars.spot_close[j, i], self.bars.perp_close[j, i]
            if ps == ps:
                pos.last_spot = float(ps)
            if pp == pp:
                pos.last_perp = float(pp)
            elif anchored and ps == ps and pos.last_basis == pos.last_basis:
                # 阶段七：停牌永续腿盯市在 现货价 × M × (1 + 最后有效基差) 上，而不是停在停牌前的最后有效 close
                pos.last_perp = float(ps) * float(self.multipliers[j]) * (1.0 + pos.last_basis)
            basis = self.bars.basis[j, i]
            if basis == basis:  # 两腿在本小时都有效：记下收盘基差
                pos.last_basis = float(basis)
            if ps == ps and pp == pp:
                pos.stale_hours = 0
            else:
                pos.stale_hours += 1
                if pos.stale_hours >= self.rules.stale_hours and not pos.force_close:
                    pos.force_close = True
                    self._queue_exit(j, EXIT_STALE)

    def finish(self, end_time: datetime) -> None:
        """窗口结束时仍未平仓的配对按最后有效 close 入表（``is_open``），不计期末卖出与买回的费用。"""
        for pos in self.held.values():
            spot_pnl = pos.realized_spot + pos.qty_spot * (pos.last_spot - pos.entry_spot_price)
            perp_pnl = pos.realized_perp + pos.qty_perp * (pos.entry_perp_price - pos.last_perp)
            fees = pos.fee_spot_open + pos.fee_spot_close + pos.fee_perp_open + pos.fee_perp_close
            self.trade_rows.append(
                self._trade_row(pos, end_time, pos.last_spot, pos.last_perp, EXIT_OPEN, True, spot_pnl, perp_pnl, pos.funding, fees)
            )


def run_carry_backtest(
    bars: PairBars, pools: dict[datetime, list[str]], rules: CarryRules, params: AccountParams, cost: CarryCost
) -> CarryResult:
    """单支柱回放（``Y1``）：在 ``[bars.start, bars.end]`` 的 1H 整点网格上逐小时推进，返回账本、逐配对记录与逐腿成交明细。"""
    engine = CarryEngine(bars, pools, rules, params, cost)
    account = SpotCashAccount(engine, params)
    engine.account = account
    for i in range(bars.n_hours):
        t = bars.start + timedelta(hours=i)
        engine.on_hour_begin(t)
        engine.on_decided(t, i)
        engine.on_open_reduce(t, i)
        engine.on_open_increase(t, i)
        engine.on_settled(t, i)
        engine.on_hour_end(t, i)
        account.close_hour(t)
    engine.finish(bars.end + HOUR)
    ledger = pl.DataFrame(account.rows, schema=ACCOUNT_LEDGER_SCHEMA)
    return CarryResult(
        start=bars.start, end=bars.end, initial_equity=params.initial_equity, cost=cost,
        timestamps=ledger["timestamp"] if ledger.height else bars.timestamps,
        equity=ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, params.initial_equity),
        ledger=ledger, trades=pl.DataFrame(engine.trade_rows, schema=PAIR_TRADE_SCHEMA, orient="row"),
        fills=pl.DataFrame(engine.fill_rows, schema=FILL_SCHEMA, orient="row"), counts=dict(engine.counts),
    )


def pair_pnl_breakdown(trades: pl.DataFrame) -> dict[str, Any]:
    """逐配对记录加总：价格（基差）损益、资金费净额、四腿费用与净损益（初始净值单位；只计已平仓）。"""
    closed = trades.filter(~pl.col("is_open")) if trades.height else trades

    def total(column: str) -> float:
        return float(closed[column].sum()) if closed.height else 0.0

    return {
        "n_trades": closed.height,
        "sum_spot_pnl": total("spot_pnl"),
        "sum_perp_pnl": total("perp_pnl"),
        "sum_basis_pnl": total("spot_pnl") + total("perp_pnl"),
        "sum_funding_pnl": total("funding_pnl"),
        "sum_fees_spot": total("fee_spot_open") + total("fee_spot_close"),
        "sum_fees_perp": total("fee_perp_open") + total("fee_perp_close"),
        "sum_net_pnl": total("net_pnl"),
    }


def min_margin_ratio(ledger: pl.DataFrame) -> float | None:
    """全程最低期货保证金率 ``Futures_Equity / Perp_Gross_Notional``（只在有永续仓位的小时上取；从未持仓时为 None）。"""
    if ledger.height == 0:
        return None
    ratios = ledger.filter(pl.col("perp_gross_notional") > 0.0)["margin_ratio"].drop_nulls().to_numpy()
    ratios = ratios[np.isfinite(ratios)]
    return float(ratios.min()) if ratios.size else None


__all__ = [
    "ACCOUNT_LEDGER_SCHEMA", "AccountParams", "COUNT_KEYS", "CarryCost", "CarryEngine", "CarryResult", "CarryRules", "EXIT_BASIS",
    "EXIT_OPEN", "EXIT_REASONS", "EXIT_SIGNAL", "EXIT_STALE", "FILL_SCHEMA", "HOUR", "IDLE_COUNT_KEYS", "IDLE_RULE_KEYS", "IDLE_TIER", "MAKER_RATES",
    "MAIN_TIER", "NAN", "PAIR_TRADE_SCHEMA", "SpotCashAccount", "min_margin_ratio", "pair_pnl_breakdown", "perp_room",
    "run_carry_backtest", "settle_hour", "SUSPENDED_PRICING",
]
