"""【统一账户组合层 · 阶段六】同一现金与保证金池里的三支柱逐小时联合回放（docs/PHASE6_TRI_PILLAR_SPEC.md 第 4 节）。

三条策略**不是**把日收益率线性相加：CTA 腿、Carry 腿与 OI 反转腿共用一个账户（初始净值 ``E0``），现金、现货与永续浮盈
合并成一张资产负债表，每个小时按固定顺序推进：

    Total_Equity   = USDT_Cash + Spot_Market_Value + Perp_UPnL(CTA) + Perp_UPnL(Carry) + Perp_UPnL(OI_Rev)
    Futures_Equity = USDT_Cash + Perp_UPnL(全部永续)            （账户里全部永续合约的保证金权益）

本模块是阶段五 ``UnifiedAccount``（:mod:`src.portfolio.dual_pillar`）的三支柱扩展：**不挂 OI 腿时每个钩子、每条公式都与
阶段五完全相同**，账本逐位一致（``tests/test_phase6_tri_pillar.py`` 核对“禁用 oi_rev ≡ P1”）。

账户对三个引擎各实现一组协议
--------------------------
* CTA 引擎（``src/cta/backtester.py`` 的 ``_Runner`` 是主循环）：``post``、``equity``、``cash_balance``、``cta_leverage_cap``，
  外加六个小时钩子——账户在钩子里先驱动 Carry 引擎、再驱动 OI 引擎，并在 ``on_hour_end`` 记一行账本；
* Carry 引擎（``src/carry/backtester.py`` 的 ``CarryEngine``）：``post``、``equity``、``futures_equity``、``new_perp_room``；
* OI 引擎（``src/oi_rev/backtester.py`` 的 ``OiEngine``）：``post``、``equity``、``cash_balance``、``oi_leverage_cap``。

资金与保证金硬约束（与阶段五完全一致，只是把 OI 腿的名义也计入账户合计）
--------------------------------------------------------------------
1. 账户全部永续名义（Carry 空头 + CTA 多空 + OI_Rev 多空）在决策时点不得超过 ``2.2 × Futures_Equity``：额度按**成交后**的
   权益算——各腿的新开仓都先把开仓费从额度里预留，三条腿互相扣掉对方已有的名义与**仍在排队**的开仓指令，
   超出部分只缩减 / 跳过新增加仓，绝不强平 Carry；
2. 某小时盘后 ``Futures_Equity / Perp_Gross_Notional < 30%`` 时，下一小时开盘 Carry 引擎把全部配对减半（卖出一半现货回笼
   USDT），仍然不足则再减半；保证金警戒只动 Carry，CTA 与 OI 腿不因此减仓（阶段五原口径）；
3. **保守独立计费**：三个子账本各自全额收取手续费，即使 CTA 做空与 OI_Rev 做多同一个永续也不做撮合省费。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
* 各腿都按账户**总权益**定仓（现金 + 现货市值 + 全部永续浮盈），不是只按期货保证金权益；
* 同一小时的 4H 决策点上三腿的先后是 CTA → Carry（8H）→ OI_Rev：决策只排队、不动现金，三者互不影响；成交都在该小时
  ``open``，先减后加。Carry 的可开额度沿用阶段五公式，不扣 CTA / OI 腿仍在排队的开仓指令（那些指令到 Carry 的下一个决策点
  早已成交或作废），但扣掉两条腿已成交的名义；CTA 与 OI 腿的可开额度都扣掉其它腿已成交与仍在排队的名义；
* OI 腿自身的总名义杠杆上限 ``max_gross_leverage × s_vol(t)`` 与账户级额度取小。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from ..carry import backtester as cb
from ..carry.signals import HOUR
from ..cta import backtester as cta
from ..oi_rev import backtester as ob
from .dual_pillar import UNIFIED_LEDGER_SCHEMA

NAN = float("nan")
OI_LEDGER_COLUMNS: dict[str, pl.DataType] = {
    "oi_gross_notional": pl.Float64,
    "oi_unrealized": pl.Float64,
    "oi_gross_leverage": pl.Float64,  # OI_Rev 总名义 / 总权益
    "n_oi_long": pl.UInt32,
    "n_oi_short": pl.UInt32,
    # 以下四列是该小时内的流量（不是累计值）
    "oi_realized_pnl": pl.Float64,
    "oi_fees": pl.Float64,
    "oi_funding_pnl": pl.Float64,
    "oi_traded_notional": pl.Float64,
}
TRI_LEDGER_SCHEMA: dict[str, pl.DataType] = {**UNIFIED_LEDGER_SCHEMA, **OI_LEDGER_COLUMNS}  # 阶段五账本的全部列 + OI 腿各列
PILLARS: tuple[str, ...] = ("cta", "carry", "oi")
PILLAR_LABELS: dict[str, str] = {"cta": "CTA", "carry": "Carry", "oi": "OI_Rev"}
# 各支柱的累计损益 = (进账列之和 − 出账列之和) 的累计 + 期末浮盈
_PILLAR_FLOWS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "cta": (("cta_realized_pnl", "cta_funding_pnl"), ("cta_fees",), "cta_unrealized"),
    "carry": (("carry_realized_pnl", "carry_funding_pnl"), ("carry_fees_spot", "carry_fees_perp"), "carry_unrealized"),
    "oi": (("oi_realized_pnl", "oi_funding_pnl"), ("oi_fees",), "oi_unrealized"),
}


class TriPillarAccount:
    """三支柱统一账户：共享 USDT 现金池，同时是三个引擎看到的账户对象。

    CTA 引擎是主循环（构造时通过 :meth:`bind_runner` 登记，之后每个小时在固定位置调用六个钩子）；不带 CTA 时由
    :func:`run_tri_pillar` 自己的循环按同样顺序推进。``oi`` 为 ``None`` 即不含 OI 腿：此时每个钩子与每条公式都退回阶段五
    ``UnifiedAccount`` 的原样。
    """

    def __init__(self, carry: cb.CarryEngine, params: cb.AccountParams, oi: Any = None) -> None:
        self.carry, self.params, self.oi = carry, params, oi
        self.cta: Any = None  # CTA 引擎（_Runner / ContinuousRunner），由 bind_runner 登记
        self.usdt_cash = params.initial_equity
        self.rows: list[dict[str, Any]] = []
        self.now: datetime | None = None  # 当前小时（on_hour_begin 记下，用来判断排队的开仓指令是否已作废）

    def bind_runner(self, runner: Any) -> None:
        self.cta = runner

    # ---- 现金与权益 ----
    def post(self, amount: float) -> None:
        """现金收支入账：三个引擎的每一笔已实现损益、手续费、资金费与现货本金进出都走这里。"""
        self.usdt_cash += amount

    def cash_balance(self) -> float:
        return self.usdt_cash

    def cta_unrealized(self) -> float:
        return self.cta.unrealized() if self.cta is not None else 0.0

    def cta_gross_notional(self) -> float:
        return self.cta.gross_notional() if self.cta is not None else 0.0

    def cta_pending_gross(self) -> float:
        """CTA 腿仍在排队、到当前时刻尚未作废的开仓指令名义额。"""
        if self.cta is None:
            return 0.0
        return sum(order.notional for order in self.cta.pending_opens if self.now is None or order.expire_time > self.now)

    def oi_unrealized(self) -> float:
        return self.oi.unrealized() if self.oi is not None else 0.0

    def oi_gross_notional(self) -> float:
        return self.oi.gross_notional() if self.oi is not None else 0.0

    def oi_pending_gross(self) -> float:
        """OI 腿仍在排队、到当前时刻尚未作废的开仓指令名义额。"""
        if self.oi is None:
            return 0.0
        return sum(order.notional for order in self.oi.pending_opens if self.now is None or order.expire_time > self.now)

    def carry_pending_gross(self) -> float:
        """Carry 腿仍在排队的新开配对的永续名义（按现货本金近似，基差很小）。"""
        return sum(order.weight * order.equity_at_entry for order in self.carry.pending_opens)

    def _extra_upnl(self) -> float:
        return self.cta_unrealized() + self.oi_unrealized()

    def _extra_gross(self) -> float:
        return self.cta_gross_notional() + self.oi_gross_notional()

    def equity(self) -> float:
        """总权益 = USDT 现金 + 现货市值 + Carry 空头浮盈 + CTA 多空浮盈 + OI_Rev 多空浮盈。"""
        return self.usdt_cash + self.carry.spot_market_value() + self.carry.perp_unrealized() + self.cta_unrealized() + self.oi_unrealized()

    def futures_equity(self) -> float:
        """期货保证金权益 = USDT 现金 + 全部永续浮盈。"""
        return self.usdt_cash + self.carry.perp_unrealized() + self.cta_unrealized() + self.oi_unrealized()

    # ---- CTA 引擎的协议 ----
    def cta_leverage_cap(self) -> float:
        """CTA 总名义 / 总权益 的上限：账户级 ``leverage × Futures_Equity`` 扣掉 Carry 空头名义与 OI 腿（已成交 + 排队）后还剩的额度。

        新开仓的手续费会立刻压低 ``Futures_Equity``，所以额度先除以 ``1 + leverage × fee``，成交后名义敞口正好顶在上限之内。
        不挂 OI 腿时与阶段五 :meth:`src.portfolio.dual_pillar.UnifiedAccount.cta_leverage_cap` 逐位相同。
        """
        leverage, equity = self.params.max_futures_leverage, self.equity()
        room = leverage * self.futures_equity() - self.carry.perp_gross_notional() - self.oi_gross_notional() - self.oi_pending_gross()
        fee = self.cta.fee if self.cta is not None else 0.0
        return max(room, 0.0) / ((1.0 + leverage * fee) * equity) if equity > 0.0 else 0.0

    # ---- Carry 引擎的协议 ----
    def new_perp_room(self) -> float:
        """账户级上限下 Carry 还能新开的永续名义：扣掉 Carry 空头、CTA 与 OI 腿已成交的名义（阶段五公式，多减一项 OI 名义）。"""
        return cb.perp_room(
            self.futures_equity(), self.carry.perp_gross_notional(), self._extra_gross(), self.params.max_futures_leverage,
            self.carry.cost, min(self.carry.rules.entry_basis_min, 0.0),
        )

    # ---- OI 引擎的协议 ----
    def oi_leverage_cap(self, engine: Any) -> float:
        """OI_Rev 总名义 / 总权益 的上限（账户级额度）：扣掉 Carry 空头名义、CTA 腿（已成交 + 排队）与 Carry 排队中的新开配对，
        并预留本腿新开仓手续费对期货保证金权益的影响。"""
        leverage, equity = self.params.max_futures_leverage, self.equity()
        blocked = (
            self.carry.perp_gross_notional() + self.carry_pending_gross() + self.cta_gross_notional() + self.cta_pending_gross()
        )
        room = leverage * self.futures_equity() - blocked
        return max(room, 0.0) / ((1.0 + leverage * engine.fee) * equity) if equity > 0.0 else 0.0

    # ---- 小时钩子：先 Carry、后 OI，各自按与单支柱相同的顺序推进 ----
    def on_hour_begin(self, t: datetime, i: int) -> None:
        self.now = t
        self.carry.on_hour_begin(t)
        if self.oi is not None:
            self.oi.on_hour_begin(t, i)

    def on_decided(self, t: datetime, i: int) -> None:
        self.carry.on_decided(t, i)
        if self.oi is not None:
            self.oi.on_decided(t, i)

    def on_open_reduce(self, t: datetime, i: int) -> None:
        self.carry.on_open_reduce(t, i)  # 保证金警戒减半 + 排队的平仓
        if self.oi is not None:
            self.oi.on_open_reduce(t, i)

    def on_open_increase(self, t: datetime, i: int) -> None:
        self.carry.on_open_increase(t, i)  # 排队的新开仓
        if self.oi is not None:
            self.oi.on_open_increase(t, i)  # 排队的新开仓 + 盘中硬止损

    def on_settled(self, t: datetime, i: int) -> None:
        self.carry.on_settled(t, i)  # 资金费结算
        if self.oi is not None:
            self.oi.on_settled(t, i)

    def on_hour_end(self, t: datetime, i: int) -> None:
        """盘后：Carry 盯市与缺线保护 → OI 盯市与缺线保护 → 记一行账本（含保证金警戒检查）。此时 CTA 引擎已完成本小时的盯市。"""
        self.carry.on_hour_end(t, i)
        if self.oi is not None:
            self.oi.on_hour_end(t, i)
        self.rows.append({
            "timestamp": t,
            **cb.settle_hour(self.carry, usdt_cash=self.usdt_cash, extra_upnl=self._extra_upnl(), extra_gross=self._extra_gross()),
            **self._cta_columns(),
            **self._oi_columns(),
        })

    def _cta_columns(self) -> dict[str, Any]:
        if self.cta is None:
            return {
                "cta_gross_notional": 0.0, "cta_unrealized": 0.0, "cta_gross_leverage": NAN, "n_long": 0, "n_short": 0,
                "cta_realized_pnl": 0.0, "cta_fees": 0.0, "cta_funding_pnl": 0.0, "cta_traded_notional": 0.0,
            }
        equity = self.equity()
        gross = self.cta.gross_notional()
        return {
            "cta_gross_notional": gross,
            "cta_unrealized": self.cta.unrealized(),
            "cta_gross_leverage": gross / equity if equity > 0.0 else NAN,
            "n_long": sum(1 for p in self.cta.positions.values() if p.side == 1),
            "n_short": sum(1 for p in self.cta.positions.values() if p.side == -1),
            "cta_realized_pnl": self.cta.flow_realized,
            "cta_fees": self.cta.flow_fees,
            "cta_funding_pnl": self.cta.flow_funding,
            "cta_traded_notional": self.cta.flow_traded,
        }

    def _oi_columns(self) -> dict[str, Any]:
        if self.oi is None:
            return {
                "oi_gross_notional": 0.0, "oi_unrealized": 0.0, "oi_gross_leverage": NAN, "n_oi_long": 0, "n_oi_short": 0,
                "oi_realized_pnl": 0.0, "oi_fees": 0.0, "oi_funding_pnl": 0.0, "oi_traded_notional": 0.0,
            }
        equity = self.equity()
        gross = self.oi.gross_notional()
        return {
            "oi_gross_notional": gross,
            "oi_unrealized": self.oi.unrealized(),
            "oi_gross_leverage": gross / equity if equity > 0.0 else NAN,
            "n_oi_long": self.oi.n_long(),
            "n_oi_short": self.oi.n_short(),
            "oi_realized_pnl": self.oi.flow_realized,
            "oi_fees": self.oi.flow_fees,
            "oi_funding_pnl": self.oi.flow_funding,
            "oi_traded_notional": self.oi.flow_traded,
        }

    def step(self, t: datetime, i: int) -> None:
        """不带 CTA 时的整小时推进入口（与 CTA 主循环调用六个钩子的顺序相同；``i`` 是 ``t`` 在 1H 网格上的下标）。"""
        self.on_hour_begin(t, i)
        self.on_decided(t, i)
        self.on_open_reduce(t, i)
        self.on_open_increase(t, i)
        self.on_settled(t, i)
        self.on_hour_end(t, i)


@dataclass(frozen=True)
class TriPillarResult:
    """一次三支柱统一账户回放的结果：账户账本 + 三条腿各自的逐笔记录。"""

    start: datetime
    end: datetime
    initial_equity: float
    cta_cost: float  # CTA 腿常规调仓的单边费率
    cta_fee_taker: float  # CTA 腿紧急平仓的费率
    carry_cost: cb.CarryCost
    oi_cost: float | None  # OI 腿常规调仓的单边费率；None = 未挂 OI 腿
    oi_fee_taker: float | None  # OI 腿紧急平仓的费率
    timestamps: pl.Series
    equity: np.ndarray
    ledger: pl.DataFrame  # TRI_LEDGER_SCHEMA
    cta_result: cta.EngineResult | None  # CTA 腿的逐笔记录 / 止损线 / 成交明细；其 ledger 的权益与现金两列是账户口径
    carry_result: cb.CarryResult  # Carry 腿；其 ledger 就是上面的账户账本（含全部 Carry 与账户列）
    oi_result: ob.OiResult | None  # OI 腿的逐笔记录 / 波动率缩放历史；None = 未挂 OI 腿


def run_tri_pillar(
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
) -> TriPillarResult:
    """在 ``[oos_start, oos_end]`` 的 1H 整点网格上联合回放三条腿（不挂 OI 腿即阶段五的双支柱）。

    Args:
        cta_inputs / cta_params: :func:`src.cta.pipeline.prepare_cta_inputs` 的输出与 :class:`src.cta.pipeline.CtaParams`。
        carry_inputs / carry_params: :func:`src.carry.pipeline.prepare_carry_inputs` 的输出与 :class:`src.carry.pipeline.CarryParams`
            （``carry_params.account`` 即账户级参数，``carry_params.rules`` 里的现货配额取三支柱的 9% / 45%）。
        carry_cost: Carry 四条腿的费率。
        oi_inputs / oi_params: :func:`src.oi_rev.pipeline.prepare_oi_inputs` 的输出与 :class:`src.oi_rev.pipeline.OiParams`；
            ``None`` = 不挂 OI 腿。
        cta_cost / cta_fee_taker: CTA 腿常规调仓 / 紧急平仓的费率。
        oi_cost / oi_fee_taker: OI 腿常规调仓 / 紧急平仓的费率（挂了 OI 腿才用；``fee_taker`` 为 ``None`` 时与常规档相同）。
        with_cta: ``False`` = 不带 CTA 腿（由本函数自己的循环推进钩子）。
    """
    bars = carry_inputs.bars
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
    carry = cb.CarryEngine(bars, carry_inputs.pools, carry_params.rules, carry_params.account, carry_cost)
    oi_engine = None
    if oi_inputs is not None:
        oi_engine = ob.OiEngine(
            oi_inputs.bars, oi_inputs.signals, oi_inputs.pools, oi_params.rules, oi_params.sizing, oi_params.engine, oi_cost or 0.0,
            bar_hours=oi_params.signals.bar_hours, fee_taker=oi_fee_taker,
        )
    account = TriPillarAccount(carry, carry_params.account, oi_engine)
    carry.account = account
    if oi_engine is not None:
        oi_engine.bind_account(account)
    cta_result = None
    if with_cta:
        cta_result = cta.run_engine(
            cta_inputs.bars, cta_inputs.signals, cta_inputs.members, cta_params.rules, cta_params.sizing, cta_params.engine,
            cta_cost, bar_hours=cta_params.signals.bar_hours, entry_score=cta_params.signals.entry_score,
            exit_score=cta_params.signals.exit_score, account=account, fee_taker=cta_fee_taker, continuous=cta_params.continuous,
        )  # CTA 引擎是主循环：每个小时在固定位置调用账户钩子，钩子里驱动 Carry 与 OI 引擎
    else:  # 与 CTA 主循环调用钩子的顺序相同
        for i in range(bars.n_hours):
            account.step(bars.start + i * HOUR, i)
    end_time = bars.end + HOUR
    carry.finish(end_time)
    oi_result = None
    if oi_engine is not None:
        oi_engine.finish(end_time)
        oi_result = oi_engine.result()
    ledger = pl.DataFrame(account.rows, schema=TRI_LEDGER_SCHEMA)
    timestamps = ledger["timestamp"] if ledger.height else bars.timestamps
    equity = ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, carry_params.account.initial_equity)
    carry_result = cb.CarryResult(
        start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cost=carry_cost,
        timestamps=timestamps, equity=equity, ledger=ledger,
        trades=pl.DataFrame(carry.trade_rows, schema=cb.PAIR_TRADE_SCHEMA, orient="row"),
        fills=pl.DataFrame(carry.fill_rows, schema=cb.FILL_SCHEMA, orient="row"), counts=dict(carry.counts),
    )
    return TriPillarResult(
        start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cta_cost=cta_cost,
        cta_fee_taker=cta_cost if cta_fee_taker is None else cta_fee_taker, carry_cost=carry_cost,
        oi_cost=None if oi_engine is None else oi_engine.fee, oi_fee_taker=None if oi_engine is None else oi_engine.fee_taker,
        timestamps=timestamps, equity=equity, ledger=ledger, cta_result=cta_result, carry_result=carry_result, oi_result=oi_result,
    )


# --------------------------------------------------------------------------------------
# 三支柱的归因与相关性
# --------------------------------------------------------------------------------------
def pillar_series(ledger: pl.DataFrame, pillar: str) -> pl.Series:
    """某一支柱的累计损益（已实现 − 费用 + 资金费，再加浮动），逐小时，初始净值单位。"""
    inflow, outflow, floating = _PILLAR_FLOWS[pillar]
    net = sum(ledger[column] for column in inflow) - sum(ledger[column] for column in outflow)
    return net.cum_sum() + ledger[floating]


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """两个序列的相关系数；只取两者都有限的点，不足两个或方差为 0 时为 None。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return sxy / math.sqrt(sxx * syy) if sxx > 0.0 and syy > 0.0 else None


def daily_pillar_returns(
    timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float, pillars: tuple[str, ...] = PILLARS
) -> pl.DataFrame:
    """三支柱的日收益：``(date, equity, cta_ret, carry_ret, oi_ret)``，各支柱当日损益 / 前一日收盘的总权益（首日取初始净值）。

    ``pillars`` 指定账本里有哪些支柱（阶段五的双支柱账本只有 ``cta`` / ``carry``）。
    """
    frame = pl.DataFrame({"timestamp": timestamps, "equity": np.asarray(equity, dtype=float)})
    for pillar in pillars:
        frame = frame.with_columns(pillar_series(ledger, pillar).alias(f"{pillar}_pnl"))
    if frame.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "equity": pl.Float64, **{f"{p}_ret": pl.Float64 for p in pillars}})
    days = frame["timestamp"].dt.date()
    last = (days != days.shift(-1)).fill_null(True)  # 每个 UTC 自然日最后一个小时
    daily = frame.filter(last).with_columns(days.filter(last).alias("date")).drop("timestamp")
    prev = daily["equity"].shift(1).fill_null(initial_equity)
    return daily.select(
        "date", "equity",
        *[((daily[f"{p}_pnl"] - daily[f"{p}_pnl"].shift(1).fill_null(0.0)) / prev).alias(f"{p}_ret") for p in pillars],
    )


def correlation_matrix(daily: pl.DataFrame, pillars: tuple[str, ...] = PILLARS) -> dict[str, Any]:
    """各支柱日收益的两两相关系数：``matrix`` 是按 ``pillars`` 排序的方阵（对角线为 1，方差为 0 的腿所在行列记 None），
    ``pairs`` 是 ``"A|B"`` 键的字典。只取两者都有值的日子。"""
    columns = {pillar: daily[f"{pillar}_ret"].to_numpy() for pillar in pillars}
    pairs: dict[str, float | None] = {}
    for a_index, a in enumerate(pillars):
        for b in pillars[a_index + 1 :]:
            pairs[f"{a}|{b}"] = _pearson(columns[a], columns[b])
    matrix: list[list[float | None]] = []
    for a in pillars:
        row_: list[float | None] = []
        for b in pillars:
            if a == b:
                row_.append(1.0 if np.isfinite(columns[a]).any() and np.nanvar(columns[a]) > 0.0 else None)
            else:
                first, second = sorted((a, b), key=pillars.index)
                row_.append(pairs[f"{first}|{second}"])
        matrix.append(row_)
    return {"labels": [PILLAR_LABELS[p] for p in pillars], "matrix": matrix, "pairs": pairs, "n_days": int(daily.height)}


def pillar_correlation(
    timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float, pillars: tuple[str, ...] = PILLARS
) -> dict[str, Any]:
    """各支柱日收益的相关系数矩阵（全样本与分年度），另报三支柱同日都亏损的日子占比。"""
    daily = daily_pillar_returns(timestamps, equity, ledger, initial_equity=initial_equity, pillars=pillars)
    if daily.height == 0:
        return {"labels": [PILLAR_LABELS[p] for p in pillars], "matrix": None, "pairs": {}, "n_days": 0, "all_negative_share": None, "by_year": []}
    by_year = []
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        block = correlation_matrix(part.drop("_year"), pillars)
        by_year.append({"year": int(year), "n_days": int(part.height), "matrix": block["matrix"], "pairs": block["pairs"]})
    negative = np.column_stack([(daily[f"{p}_ret"].to_numpy() < 0.0) for p in pillars])
    all_negative = float(np.mean(negative.all(axis=1))) if len(pillars) else None
    return {**correlation_matrix(daily, pillars), "all_negative_share": all_negative, "by_year": by_year}


def pillar_attribution(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """全期损益的三支柱归因（初始净值单位）：各支柱的累计损益、占比与损益来源拆解。

    ``equity_end − E0 = CTA 累计损益 + Carry 累计损益 + OI_Rev 累计损益``（``attribution_error`` 是这条恒等式的最大绝对误差）。
    """
    if ledger.height == 0:
        return {
            "total_pnl": 0.0, "cta_pnl": 0.0, "carry_pnl": 0.0, "oi_pnl": 0.0, "cta_share_of_pnl": None, "carry_share_of_pnl": None,
            "oi_share_of_pnl": None, "attribution_error": 0.0, "cta_sum_realized_pnl": 0.0, "cta_sum_fees": 0.0, "cta_sum_funding_pnl": 0.0,
            "cta_unrealized_end": 0.0, "carry_sum_basis_pnl": 0.0, "carry_sum_funding_pnl": 0.0, "carry_sum_fees_spot": 0.0,
            "carry_sum_fees_perp": 0.0, "carry_unrealized_end": 0.0, "oi_sum_realized_pnl": 0.0, "oi_sum_fees": 0.0,
            "oi_sum_funding_pnl": 0.0, "oi_unrealized_end": 0.0, "funding_net_total": 0.0, "fees_total": 0.0,
        }
    cta_pnl, carry_pnl, oi_pnl = (float(pillar_series(ledger, p)[-1]) for p in PILLARS)
    total = float(ledger["equity"][-1]) - initial_equity

    def total_of(*columns: str) -> float:
        return float(sum(float(ledger[column].sum()) for column in columns))

    def share(value: float) -> float | None:
        return value / total + 0.0 if total != 0.0 else None  # + 0.0 把 -0.0 归成 0.0

    return {
        "total_pnl": total,
        "cta_pnl": cta_pnl,
        "carry_pnl": carry_pnl,
        "oi_pnl": oi_pnl,
        "cta_share_of_pnl": share(cta_pnl),
        "carry_share_of_pnl": share(carry_pnl),
        "oi_share_of_pnl": share(oi_pnl),
        "attribution_error": abs(total - cta_pnl - carry_pnl - oi_pnl),
        "cta_sum_realized_pnl": total_of("cta_realized_pnl"),
        "cta_sum_fees": total_of("cta_fees"),
        "cta_sum_funding_pnl": total_of("cta_funding_pnl"),
        "cta_unrealized_end": float(ledger["cta_unrealized"][-1]),
        "carry_sum_basis_pnl": total_of("carry_realized_pnl"),
        "carry_sum_funding_pnl": total_of("carry_funding_pnl"),
        "carry_sum_fees_spot": total_of("carry_fees_spot"),
        "carry_sum_fees_perp": total_of("carry_fees_perp"),
        "carry_unrealized_end": float(ledger["carry_unrealized"][-1]),
        "oi_sum_realized_pnl": total_of("oi_realized_pnl"),
        "oi_sum_fees": total_of("oi_fees"),
        "oi_sum_funding_pnl": total_of("oi_funding_pnl"),
        "oi_unrealized_end": float(ledger["oi_unrealized"][-1]),
        "funding_net_total": total_of("cta_funding_pnl", "carry_funding_pnl", "oi_funding_pnl"),
        "fees_total": total_of("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees"),
    }


def yearly_pillars(timestamps: pl.Series, ledger: pl.DataFrame, *, initial_equity: float) -> list[dict[str, Any]]:
    """分年度的三支柱贡献：各支柱当年损益 / 年初总权益（三者之和 = 当年净值倍数 − 1）。"""
    frame = pl.DataFrame({"date": timestamps.dt.date(), "equity": ledger["equity"]})
    for pillar, key in (("cta", "cta_contribution"), ("carry", "carry_contribution"), ("oi", "oi_contribution")):
        frame = frame.with_columns(pillar_series(ledger, pillar).alias(key))
    if frame.height == 0:
        return []
    days = frame["date"]
    daily = frame.filter((days != days.shift(-1)).fill_null(True))
    keys = ("cta_contribution", "carry_contribution", "oi_contribution")
    rows: list[dict[str, Any]] = []
    start_equity, start = initial_equity, dict.fromkeys(keys, 0.0)
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        end_equity, end = float(part["equity"][-1]), {key: float(part[key][-1]) for key in keys}
        rows.append({
            "year": int(year),
            "nav": end_equity / start_equity,
            **{key: (end[key] - start[key]) / start_equity for key in keys},
            "start_date": part["date"][0].isoformat(),
            "end_date": part["date"][-1].isoformat(),
        })
        start_equity, start = end_equity, end
    return rows


def account_check(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, float]:
    """账本自检：资产负债表恒等式与三支柱归因恒等式（``equity = E0 + CTA + Carry + OI_Rev``）的最大绝对误差。"""
    if ledger.height == 0:
        return {"max_balance_sheet_error": 0.0, "max_attribution_error": 0.0}
    balance = (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max()
    total_pnl = sum(pillar_series(ledger, p) for p in PILLARS)
    attribution = (ledger["equity"] - (initial_equity + total_pnl)).abs().max()
    return {"max_balance_sheet_error": float(balance), "max_attribution_error": float(attribution)}


__all__ = [
    "OI_LEDGER_COLUMNS", "PILLAR_LABELS", "PILLARS", "TRI_LEDGER_SCHEMA", "TriPillarAccount", "TriPillarResult", "account_check",
    "correlation_matrix", "daily_pillar_returns", "pillar_attribution", "pillar_correlation", "pillar_series", "run_tri_pillar",
    "yearly_pillars",
]
