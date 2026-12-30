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

阶段七：三支柱独立波动率定仓（docs/PHASE7_RISK_PARITY_SPEC.md 2.3；``s_vol_source = "pillar"``）
--------------------------------------
默认的 ``"account"`` 模式下，CTA 与 OI_Rev 两条腿的 ``s_vol(t)`` 都按**账户总权益**的日收益计算（公式各自不变），含 CTA 高波动的
全账户把 OI_Rev 的 ``s_vol`` 一并压低。``"pillar"`` 模式改由账户在每个 UTC 日界（23:00 收盘后）为两条方向性支柱分别记账：

    r_p,d = Pillar_p 当日损益 / 前一日收盘的总权益        （首日的前值取初始净值）

当日损益 = 当日逐小时净流量（已实现 + 资金费 − 费用）之和 + 当日收盘浮动 − 前一日收盘浮动。各腿在每个 4H 决策点通过
:meth:`TriPillarAccount.pillar_returns` 取到**本支柱**已结束的完整日的日收益序列，再用与自己单支柱引擎完全相同的
``vol_scale``（最近 ``vol_lookback_days`` 个日收益的样本标准差 × √365，``clip(vol_target_ann / sigma, min, max)``）定仓。
完整日的判定与引擎一致：不从 00:00 起的头一天不算，窗口的最后一个小时即使不到 23:00 也按日界处理。Carry 腿不做波动率定仓。

阶段二十四 Track 2：外部体制叠加（docs/PHASE24_REGISTER.md 第 3.5 节；默认关闭）
--------------------------------------------------------------------------------
``regime_overlay`` 缺省 ``None`` = 关闭：引擎读不到任何新状态，本类与阶段五 ~ 二十三的每个钩子、每条公式逐字节
相同。打开时它是一个 :class:`src.portfolio.regime.RegimeOverlay`（外部因果 Regime 的逐小时乘数序列 + 目标支柱
``("cta", "oi")`` 的子集），引擎在自己的 4H 决策点通过 ``account.regime_overlay``（属性探针）取本支柱目标小时
``i`` 的乘数 ``m_t``，只乘在**新开仓**的目标权重上（与 ``entry_multipliers`` / ``s_vol`` 同一乘数口径）；已有持仓
的止损、保本、止盈、衰减退出与缺线保护一律不碰，Carry 腿没有新开仓乘数。
"""
from __future__ import annotations

import math
from collections.abc import Callable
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
from .regime import RegimeOverlay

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
S_VOL_SOURCES: tuple[str, ...] = ("account", "pillar")  # s_vol 的日收益来源（阶段七；默认 account = 账户总权益）
DIRECTIONAL_PILLARS: tuple[str, ...] = ("cta", "oi")  # 做波动率定仓的两条腿（Carry 不做）
VOL_ANNUALIZATION_DAYS = 365.0  # 与两个引擎的 vol_scale 同一年化口径


class TriPillarAccount:
    """三支柱统一账户：共享 USDT 现金池，同时是三个引擎看到的账户对象。

    CTA 引擎是主循环（构造时通过 :meth:`bind_runner` 登记，之后每个小时在固定位置调用六个钩子）；不带 CTA 时由
    :func:`run_tri_pillar` 自己的循环按同样顺序推进。``oi`` 为 ``None`` 即不含 OI 腿：此时每个钩子与每条公式都退回阶段五
    ``UnifiedAccount`` 的原样。

    ``s_vol_source``（阶段七）：``"account"``（默认）时 CTA 与 OI_Rev 各自按账户总权益的日收益算 ``s_vol``，本类不提供
    :meth:`pillar_returns`（返回 ``None``）；``"pillar"`` 时在每个完整 UTC 日的 23:00 收盘后为两条腿分别记一条归因日收益，
    引擎在决策点通过 :meth:`pillar_returns` 取用。``n_hours`` 是回放窗口的小时数（判定末日是否完整）。
    ``regime_overlay``（阶段二十四 Track 2）：外部体制叠加包，``None`` = 关闭（缺省；引擎按属性探针读取，关闭时零改动）。
    """

    def __init__(
        self, carry: cb.CarryEngine, params: cb.AccountParams, oi: Any = None, *, s_vol_source: str = "account", n_hours: int | None = None,
        regime_overlay: RegimeOverlay | None = None, carry_enabled: bool = True,
    ) -> None:
        if s_vol_source not in S_VOL_SOURCES:
            raise ValueError(f"s_vol_source 只能是 {S_VOL_SOURCES} 之一，得到 {s_vol_source!r}")
        if not isinstance(carry_enabled, bool):
            raise ValueError(f"carry_enabled 只能是 true / false，得到 {carry_enabled!r}")
        self.carry, self.params, self.oi = carry, params, oi
        # 阶段三十三 Track 1A（口径 K33-1）：carry.enabled = false 时跳过 Carry 全部六个小时钩子（纯永续三支柱，缺省 True 逐字节不变）
        self.carry_enabled = carry_enabled
        self.cta: Any = None  # CTA 引擎（_Runner / ContinuousRunner），由 bind_runner 登记
        self.usdt_cash = params.initial_equity
        self.rows: list[dict[str, Any]] = []
        self.now: datetime | None = None  # 当前小时（on_hour_begin 记下，用来判断排队的开仓指令是否已作废）
        # 阶段七的独立波动率记账（"account" 模式下 pillar_daily_returns 为 None，下面其余状态全程不被读写）
        self.s_vol_source = s_vol_source
        self.n_hours = n_hours
        self.pillar_daily_returns: dict[str, list[float]] | None = (
            {pillar: [] for pillar in DIRECTIONAL_PILLARS} if s_vol_source == "pillar" else None  # 不能用 fromkeys：两个键会共用同一个列表
        )
        self._pillar_cum: dict[str, float] = dict.fromkeys(DIRECTIONAL_PILLARS, 0.0)  # 累计净流量（已实现 + 资金费 − 费用）
        self._pillar_prev: dict[str, float] = dict.fromkeys(DIRECTIONAL_PILLARS, 0.0)  # 上一日收盘时的累计损益（含浮动）
        self._day_close_prev = params.initial_equity  # 上一日收盘的总权益（首日的前值取初始净值）
        self._day_is_full = False  # 当前自然日是否从 00:00 起完整落在窗口里
        # 阶段二十四 Track 2：外部体制叠加（None = 关闭；两个引擎在各自 4H 决策点按属性探针读取，关闭时零改动）
        self.regime_overlay = regime_overlay

    def regime_multiplier(self, pillar: str, i: int) -> float | None:
        """阶段二十四 Track 2：小时 ``i``（相对回放窗口起点）目标支柱的体制乘数 ``m_t``。

        叠加关闭、或 ``pillar``（``"cta"`` / ``"oi"``）不在叠加目标里 → ``None``（引擎按原路径，一个比特都不变）。"""
        overlay = self.regime_overlay
        if overlay is None or pillar not in overlay.targets:
            return None
        return overlay.multiplier_for(pillar, i)  # 阶段二十九 Track 3 起可能逐支柱合成（阶段二十四的叠加仍是 scale.multipliers）

    def bind_runner(self, runner: Any) -> None:
        self.cta = runner

    # ---- 阶段七：独立波动率 ----
    def pillar_returns(self, pillar: str) -> list[float] | None:
        """独立波动率模式下某一方向性支柱（``"cta"`` / ``"oi"``）已结束的完整 UTC 日的归因日收益（时间升序）；账户模式为 ``None``。"""
        if self.pillar_daily_returns is None:
            return None
        return self.pillar_daily_returns[pillar]

    def _book_pillar_day(self, t: datetime, i: int, row: dict[str, Any]) -> None:
        """独立波动率模式的日界记账：累计各支柱的净流量；每个日界记一条归因日收益。

        完整日的判定与两个单支柱引擎逐步相同：不从 00:00 起的头一天不算；23:00 小时收账，窗口的最后一个小时即使不到 23:00 也按
        日界处理（当天从 00:00 起才算完整日，否则只更新前值）。
        """
        assert self.pillar_daily_returns is not None and self.n_hours is not None
        if t.hour == 0 or i == 0:
            self._day_is_full = t.hour == 0
        for pillar in DIRECTIONAL_PILLARS:
            inflow, outflow, _ = _PILLAR_FLOWS[pillar]
            self._pillar_cum[pillar] += sum(row[column] for column in inflow) - sum(row[column] for column in outflow)
        if not (t.hour == 23 or i + 1 == self.n_hours):
            return
        for pillar in DIRECTIONAL_PILLARS:
            pnl = self._pillar_cum[pillar] + row[_PILLAR_FLOWS[pillar][2]]  # 当日收盘时的累计损益（含浮动）
            if self._day_is_full:
                self.pillar_daily_returns[pillar].append((pnl - self._pillar_prev[pillar]) / self._day_close_prev)
            self._pillar_prev[pillar] = pnl
        self._day_close_prev = row["equity"]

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
        if self.carry_enabled:
            self.carry.on_hour_begin(t)
        if self.oi is not None:
            self.oi.on_hour_begin(t, i)

    def on_decided(self, t: datetime, i: int) -> None:
        if self.carry_enabled:
            self.carry.on_decided(t, i)
        if self.oi is not None:
            self.oi.on_decided(t, i)

    def on_open_reduce(self, t: datetime, i: int) -> None:
        if self.carry_enabled:
            self.carry.on_open_reduce(t, i)  # 保证金警戒减半 + 排队的平仓
        if self.oi is not None:
            self.oi.on_open_reduce(t, i)

    def on_open_increase(self, t: datetime, i: int) -> None:
        if self.carry_enabled:
            self.carry.on_open_increase(t, i)  # 排队的新开仓
        if self.oi is not None:
            self.oi.on_open_increase(t, i)  # 排队的新开仓 + 盘中硬止损

    def on_settled(self, t: datetime, i: int) -> None:
        if self.carry_enabled:
            self.carry.on_settled(t, i)  # 资金费结算
        if self.oi is not None:
            self.oi.on_settled(t, i)

    def on_hour_end(self, t: datetime, i: int) -> None:
        """盘后：Carry 盯市与缺线保护 → OI 盯市与缺线保护 → 记一行账本（含保证金警戒检查）。此时 CTA 引擎已完成本小时的盯市。"""
        if self.carry_enabled:
            self.carry.on_hour_end(t, i)
        if self.oi is not None:
            self.oi.on_hour_end(t, i)
        row: dict[str, Any] = {
            "timestamp": t,
            **cb.settle_hour(self.carry, usdt_cash=self.usdt_cash, extra_upnl=self._extra_upnl(), extra_gross=self._extra_gross()),
            **self._cta_columns(),
            **self._oi_columns(),
        }
        self.rows.append(row)
        if self.pillar_daily_returns is not None:  # 阶段七的独立波动率：日界记账
            self._book_pillar_day(t, i, row)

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
    s_vol_source: str = "account",
    regime_overlay: RegimeOverlay | None = None,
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
        s_vol_source: CTA 与 OI_Rev 的 ``s_vol`` 用哪条日收益序列（阶段七）——``"account"``（默认，账户总权益）或
            ``"pillar"``（各支柱自身的归因日收益；需要挂 OI 腿，且只在离散 CTA 模式下实现）。
        regime_overlay: 阶段二十四 Track 2 的外部体制叠加包（:class:`src.portfolio.regime.RegimeOverlay`）；
            ``None`` = 关闭（缺省，逐字节原路径）。打开时其缩放序列必须与回放窗口同一小时轴（起点与小时数一致）。
    """
    if s_vol_source not in S_VOL_SOURCES:
        raise ValueError(f"s_vol_source 只能是 {S_VOL_SOURCES} 之一，得到 {s_vol_source!r}")
    if s_vol_source == "pillar":
        if oi_inputs is None:
            raise ValueError("独立波动率定仓（s_vol_source = 'pillar'）只用于挂了 OI 腿的三支柱账户")
        if with_cta and cta_params.rules.mode != "discrete":
            raise ValueError("独立波动率定仓（s_vol_source = 'pillar'）只在离散 CTA 模式下实现")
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
    if regime_overlay is not None:  # 阶段二十四 Track 2：小时轴必须与回放窗口一致（起点与小时数）
        scale = regime_overlay.scale
        if scale.n_hours != bars.n_hours or scale.start != bars.start:
            raise ValueError(
                f"Regime 缩放序列的小时轴（起点 {scale.start}，{scale.n_hours} 小时）必须与回放窗口（起点 {bars.start}，{bars.n_hours} 小时）一致"
            )
    carry = cb.CarryEngine(bars, carry_inputs.pools, carry_params.rules, carry_params.account, carry_cost)
    oi_engine = None
    if oi_inputs is not None:
        oi_engine = ob.OiEngine(
            oi_inputs.bars, oi_inputs.signals, oi_inputs.pools, oi_params.rules, oi_params.sizing, oi_params.engine, oi_cost or 0.0,
            bar_hours=oi_params.signals.bar_hours, fee_taker=oi_fee_taker,
        )
    account = TriPillarAccount(
        carry, carry_params.account, oi_engine, s_vol_source=s_vol_source, n_hours=bars.n_hours, regime_overlay=regime_overlay
    )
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


# --------------------------------------------------------------------------------------
# 阶段七：各支柱的 s_vol 与波动贡献诊断
# --------------------------------------------------------------------------------------
def vol_history_from_equity(
    timestamps: pl.Series, equity: np.ndarray, *, initial_equity: float, bar_hours: int,
    vol_scale: Callable[[list[float]], tuple[int, float, float]],
) -> pl.DataFrame:
    """由账户权益序列离线重算某一腿在 ``"account"`` 模式下的 ``s_vol(t)`` 历史（``cta.VOL_HISTORY_SCHEMA``）。

    记账规则与引擎逐步相同：不从 00:00 起的头一天不算；23:00 小时的收盘权益记一个日收益（首日的前值取初始净值），窗口的最后
    一个小时即使不到 23:00 也按日界处理（当天从 00:00 起才算）；每个 4H 决策点只用此前已结束的完整日，``vol_scale`` 是该腿
    自己的缩放函数与定仓参数。用来给 ``"account"`` 模式的已入库实验（如 T2）补算各支柱的 ``s_vol`` 诊断。
    """
    hours = timestamps.dt.hour().to_numpy()
    values = np.asarray(equity, dtype=float)
    rows: list[tuple] = []
    daily: list[float] = []
    day_close_prev, day_is_full = initial_equity, False
    for i, (hour, close) in enumerate(zip(hours, values, strict=True)):
        if hour % bar_hours == 0:  # 决策点在小时开始
            n_days, ann, scale = vol_scale(daily)
            rows.append((timestamps[i], n_days, ann, scale))
        if hour == 0 or i == 0:
            day_is_full = hour == 0
        if hour == 23 or i + 1 == hours.size:
            if day_is_full:
                daily.append(close / day_close_prev - 1.0)
            day_close_prev = close
    return pl.DataFrame(rows, schema=cta.VOL_HISTORY_SCHEMA, orient="row")


def _leg_vol_block(history: pl.DataFrame | None, sizing: Any, avg_weight: float | None) -> dict[str, Any]:
    """一条腿的 ``s_vol`` 统计：决策点数、预热期前后的平均缩放因子、已实现波动的平均与平均权重。"""
    out: dict[str, Any] = {
        "vol_target_ann": sizing.vol_target_ann, "vol_lookback_days": sizing.vol_lookback_days, "vol_min_days": sizing.vol_min_days,
        "vol_scale_min": sizing.vol_scale_min, "vol_scale_max": sizing.vol_scale_max, "n_decisions": 0, "n_decisions_warmup": 0,
        "avg_scale": None, "avg_scale_warm": None, "min_scale": None, "max_scale": None, "avg_realized_vol_ann": None,
        "avg_weight": avg_weight,
    }
    if history is None or history.height == 0 or sizing.vol_target_ann is None:
        return out
    warmed = history.filter(pl.col("n_days") >= sizing.vol_min_days)
    scales = history["scale"]
    out.update(
        n_decisions=int(history.height),
        n_decisions_warmup=int(history.height - warmed.height),
        avg_scale=float(scales.mean()),
        avg_scale_warm=float(warmed["scale"].mean()) if warmed.height else None,
        min_scale=float(scales.min()),
        max_scale=float(scales.max()),
        avg_realized_vol_ann=float(warmed["vol_ann"].mean()) if warmed.height else None,
    )
    return out


def vol_parity_block(
    ledger: pl.DataFrame, *, s_vol_source: str, initial_equity: float, cta: dict[str, Any], oi: dict[str, Any]
) -> dict[str, Any]:
    """阶段七的波动率诊断：CTA / OI_Rev 各自的 ``s_vol`` 统计与平均权重，以及三条腿的独立波动与波动贡献占比。

    ``cta`` / ``oi`` 各给 ``history``（该腿的 ``s_vol`` 历史）、``sizing``（该腿的定仓参数）与 ``avg_weight``（已平仓平均权重）。
    日收益 ``r_p`` = 支柱当日损益 / 前一日收盘总权益；``ann_vol`` 是它全程的样本标准差 × √365；
    ``vol_contribution`` = cov(r_p, r_total) / var(r_total)（``r_total`` 是账户日收益），三条腿之和为 1。
    """
    legs = {
        "cta": _leg_vol_block(cta.get("history"), cta["sizing"], cta.get("avg_weight")),
        "oi": _leg_vol_block(oi.get("history"), oi["sizing"], oi.get("avg_weight")),
    }
    risks: dict[str, Any] = {pillar: {"ann_vol": None, "vol_contribution": None} for pillar in PILLARS}
    n_days = 0
    if ledger.height:
        daily = daily_pillar_returns(ledger["timestamp"], ledger["equity"].to_numpy(), ledger, initial_equity=initial_equity)
        total = daily["equity"].to_numpy()
        r_total = total / np.r_[initial_equity, total[:-1]] - 1.0
        variance = float(np.var(r_total))
        n_days = int(daily.height)
        for pillar in PILLARS:
            returns = daily[f"{pillar}_ret"].to_numpy()
            finite = returns[np.isfinite(returns)]
            ann = float(np.std(finite, ddof=1)) * math.sqrt(VOL_ANNUALIZATION_DAYS) if finite.size > 1 else None
            contribution = (
                float(np.mean((returns - returns.mean()) * (r_total - r_total.mean())) / variance)
                if finite.size == returns.size and variance > 0.0 else None
            )
            risks[pillar] = {"ann_vol": ann, "vol_contribution": contribution}
    return {
        "s_vol_source": s_vol_source, "n_days": n_days,
        "cta": {**legs["cta"], **risks["cta"]}, "carry": risks["carry"], "oi": {**legs["oi"], **risks["oi"]},
    }


__all__ = [
    "DIRECTIONAL_PILLARS", "OI_LEDGER_COLUMNS", "PILLAR_LABELS", "PILLARS", "S_VOL_SOURCES", "TRI_LEDGER_SCHEMA", "TriPillarAccount",
    "TriPillarResult", "account_check", "correlation_matrix", "daily_pillar_returns", "pillar_attribution", "pillar_correlation",
    "pillar_series", "run_tri_pillar", "vol_history_from_equity", "vol_parity_block", "yearly_pillars",
]
