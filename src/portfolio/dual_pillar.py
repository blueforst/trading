"""【统一账户组合层 · 阶段五】同一现金与保证金池里的双支柱逐小时联合回放（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 4 节）。

两条策略**不是**把日收益率线性相加：CTA 腿与 Carry 腿共用一个账户（初始净值 ``E0``），现金、现货与永续浮盈合并成
一张资产负债表，每个小时按固定顺序推进：

    Total_Equity   = USDT_Cash + Spot_Market_Value + Perp_Unrealized_PnL
    Futures_Equity = USDT_Cash + Perp_Unrealized_PnL            （账户里全部永续合约的保证金权益）

账户对两个引擎各实现一组协议
--------------------------
* CTA 引擎（``src/cta/backtester.py`` 的 ``_Runner`` 或 ``src/cta/continuous.py`` 的 ``ContinuousRunner`` 是主循环）：
  ``post``（现金收支）、``equity``（定仓用的总权益）、``cash_balance``、``cta_leverage_cap``（CTA 总名义 / 总权益的上限），
  外加六个小时钩子——账户在这些钩子里按同样的顺序驱动 Carry 引擎（先减后加、资金费结算、盘后盯市与保证金警戒）；
* Carry 引擎（``src/carry/backtester.py`` 的 ``CarryEngine``）：``post``、``equity``、``futures_equity``、``new_perp_room``。

资金与保证金硬约束
------------------
1. Carry 现货总配置上限 ``max_total_spot_weight``（双支柱 45%：5 个币 × 9%），天然保留 ≥ 55% 现金在期货保证金池；
2. CTA 总分配名义杠杆上限 ``cta.sizing.max_gross_leverage``（双支柱 1.0，再乘 ``s_vol(t)``）；
3. **账户级期货保证金安全闸门**：账户全部永续名义（Carry 空头 + CTA 多空）不得超过 ``2.2 × Futures_Equity``
   （CTA 只缩减 / 跳过加仓部分，Carry 超出可开额度的配对直接跳过）；额度按**成交后**的权益算——新开 Carry 配对要花现货本金
   （现金移出期货保证金池）并付开仓费，新开 CTA 仓位要付开仓费，这些都先从额度里预留（:func:`src.carry.backtester.perp_room`）；
   某小时盘后 ``Futures_Equity / Perp_Gross_Notional < 30%`` 时，下一小时开盘 Carry 引擎把全部配对减半
   （卖出一半现货回笼 USDT，模拟实盘现货划转补保证金），仍然不足则再减半。
4. **保守独立计费**：两个子账本各自全额收取手续费，即使 Carry 做空与 CTA 做多同一个永续也不做撮合省费。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
* CTA 腿按账户**总权益**定仓（现金 + 现货市值 + 全部永续浮盈），不是只按期货保证金权益；
* 保证金警戒只触发 Carry 配对减半（规格书原文），CTA 腿不因此减仓——账户级上限只约束 CTA 的新增加仓；
* CTA 腿在 ``t`` 的 4H 决策与 Carry 腿在 ``t`` 的 8H 决策在同一小时相遇时，CTA 先决策（只排队、不动现金），两者互不影响；
  两者的成交都在该小时 ``open``，先减后加。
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

TS = pl.Datetime("ms", "UTC")
NAN = float("nan")
UNIFIED_LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": TS,
    # 资产负债表（该小时收盘后）
    "equity": pl.Float64,  # Total_Equity
    "usdt_cash": pl.Float64,
    "spot_mv": pl.Float64,
    "perp_upnl": pl.Float64,  # Carry 空头 + CTA 多空的全部浮盈
    # 期货保证金（账户级）
    "perp_gross_notional": pl.Float64,  # Carry 空头名义 + CTA 总名义
    "futures_equity": pl.Float64,
    "margin_ratio": pl.Float64,  # Futures_Equity / Perp_Gross_Notional；没有永续仓位时为 NaN
    "margin_guard": pl.Boolean,  # 本小时盘后触发保证金警戒（下一小时开盘把全部 Carry 配对减半）
    # Carry 持仓
    "n_pairs": pl.UInt32,
    "spot_weight": pl.Float64,  # 现货市值 / 总权益
    "carry_perp_notional": pl.Float64,
    "carry_unrealized": pl.Float64,
    # CTA 持仓
    "cta_gross_notional": pl.Float64,
    "cta_unrealized": pl.Float64,
    "cta_gross_leverage": pl.Float64,  # CTA 总名义 / 总权益
    "n_long": pl.UInt32,
    "n_short": pl.UInt32,
    # 以下各列是该小时内的流量（不是累计值）
    "carry_realized_pnl": pl.Float64,
    "carry_fees_spot": pl.Float64,
    "carry_fees_perp": pl.Float64,
    "carry_funding_pnl": pl.Float64,
    "carry_traded": pl.Float64,  # Carry 四条腿的成交额之和
    "carry_n_halvings": pl.UInt32,
    "cta_realized_pnl": pl.Float64,
    "cta_fees": pl.Float64,
    "cta_funding_pnl": pl.Float64,
    "cta_traded_notional": pl.Float64,
}
LEDGER_VALUE_COLUMNS: tuple[str, ...] = tuple(name for name in UNIFIED_LEDGER_SCHEMA if name != "timestamp")
CTA_COLUMNS: tuple[str, ...] = ("cta_gross_notional", "cta_unrealized", "cta_gross_leverage", "n_long", "n_short")


class UnifiedAccount:
    """统一账户：共享 USDT 现金池，同时是两个引擎看到的账户对象。

    CTA 引擎是主循环：它在构造时通过 :meth:`bind_runner` 把自己登记到账户上，之后每个小时在固定位置调用六个钩子，
    账户在钩子里驱动 Carry 引擎并在 ``on_hour_end`` 记一行账本。不带 CTA 时（``cta=None``）由
    :func:`run_unified_account` 自己的循环按同样顺序推进——此时结果应与单支柱 ``run_carry_backtest`` 逐位相同
    （``tests/test_phase5_portfolio.py``）。
    """

    def __init__(self, carry: cb.CarryEngine, params: cb.AccountParams) -> None:
        self.carry, self.params = carry, params
        self.cta: Any = None  # CTA 引擎（_Runner / ContinuousRunner），由 bind_runner 登记
        self.usdt_cash = params.initial_equity
        self.rows: list[dict[str, Any]] = []

    def bind_runner(self, runner: Any) -> None:
        self.cta = runner

    # ---- 现金与权益 ----
    def post(self, amount: float) -> None:
        """现金收支入账：两个引擎的每一笔已实现损益、手续费、资金费与现货本金进出都走这里。"""
        self.usdt_cash += amount

    def cash_balance(self) -> float:
        return self.usdt_cash

    def cta_unrealized(self) -> float:
        return self.cta.unrealized() if self.cta is not None else 0.0

    def cta_gross_notional(self) -> float:
        return self.cta.gross_notional() if self.cta is not None else 0.0

    def equity(self) -> float:
        """总权益 = USDT 现金 + 现货市值 + Carry 空头浮盈 + CTA 多空浮盈。"""
        return self.usdt_cash + self.carry.spot_market_value() + self.carry.perp_unrealized() + self.cta_unrealized()

    def futures_equity(self) -> float:
        """期货保证金权益 = USDT 现金 + 全部永续浮盈。"""
        return self.usdt_cash + self.carry.perp_unrealized() + self.cta_unrealized()

    # ---- CTA 引擎的协议 ----
    def cta_leverage_cap(self) -> float:
        """CTA 总名义 / 总权益 的上限：账户级 ``leverage × Futures_Equity`` 扣掉 Carry 空头名义后还剩的额度。

        新开仓的手续费会立刻压低 ``Futures_Equity``，所以额度先除以 ``1 + leverage × fee``，成交后名义敞口正好顶在上限之内。
        """
        leverage, equity = self.params.max_futures_leverage, self.equity()
        room = leverage * self.futures_equity() - self.carry.perp_gross_notional()
        fee = self.cta.fee if self.cta is not None else 0.0
        return max(room, 0.0) / ((1.0 + leverage * fee) * equity) if equity > 0.0 else 0.0

    # ---- Carry 引擎的协议 ----
    def new_perp_room(self) -> float:
        """账户级上限下还能新开的永续名义：扣掉 Carry 空头与 CTA 腿已有的名义，并预留新开配对自身对期货保证金权益的影响。"""
        return cb.perp_room(
            self.futures_equity(), self.carry.perp_gross_notional(), self.cta_gross_notional(), self.params.max_futures_leverage,
            self.carry.cost, min(self.carry.rules.entry_basis_min, 0.0),
        )

    # ---- 小时钩子：按与单支柱相同的顺序驱动 Carry 引擎 ----
    def on_hour_begin(self, t: datetime, i: int) -> None:
        self.carry.on_hour_begin(t)

    def on_decided(self, t: datetime, i: int) -> None:
        self.carry.on_decided(t, i)

    def on_open_reduce(self, t: datetime, i: int) -> None:
        self.carry.on_open_reduce(t, i)  # 保证金警戒减半 + 排队的平仓

    def on_open_increase(self, t: datetime, i: int) -> None:
        self.carry.on_open_increase(t, i)  # 排队的新开仓

    def on_settled(self, t: datetime, i: int) -> None:
        self.carry.on_settled(t, i)  # 资金费结算

    def on_hour_end(self, t: datetime, i: int) -> None:
        """盘后：Carry 盯市与缺线保护 → 记一行账本（含保证金警戒检查）。此时 CTA 引擎已完成本小时的盯市。"""
        self.carry.on_hour_end(t, i)
        self.rows.append({
            "timestamp": t,
            **cb.settle_hour(self.carry, usdt_cash=self.usdt_cash, extra_upnl=self.cta_unrealized(), extra_gross=self.cta_gross_notional()),
            **self._cta_columns(),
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

    def close_hour(self, t: datetime, i: int) -> None:
        """不带 CTA 时的盘后入口（与 :meth:`on_hour_end` 相同；``i`` 是 ``t`` 在 1H 网格上的下标）。"""
        self.on_hour_end(t, i)


@dataclass(frozen=True)
class UnifiedResult:
    """一次统一账户回放的结果：账户账本 + 两条腿各自的逐笔记录。"""

    start: datetime
    end: datetime
    initial_equity: float
    cta_cost: float  # CTA 腿常规调仓的单边费率
    cta_fee_taker: float  # CTA 腿紧急平仓的费率
    carry_cost: cb.CarryCost
    timestamps: pl.Series
    equity: np.ndarray
    ledger: pl.DataFrame  # UNIFIED_LEDGER_SCHEMA
    cta_result: cta.EngineResult | None  # CTA 腿的逐笔记录 / 止损线 / 成交明细；其 ledger 的权益与现金两列是账户口径
    carry_result: cb.CarryResult  # Carry 腿；其 ledger 就是上面的账户账本（含全部 Carry 与账户列）


def run_unified_account(
    cta_inputs: Any,
    cta_params: Any,
    carry_inputs: Any,
    carry_params: Any,
    carry_cost: cb.CarryCost,
    *,
    cta_cost: float = 0.0008,
    cta_fee_taker: float | None = None,
    with_cta: bool = True,
) -> UnifiedResult:
    """在 ``[oos_start, oos_end]`` 的 1H 整点网格上联合回放两条腿。

    Args:
        cta_inputs / cta_params: :func:`src.cta.pipeline.prepare_cta_inputs` 的输出与 :class:`src.cta.pipeline.CtaParams`。
        carry_inputs / carry_params: :func:`src.carry.pipeline.prepare_carry_inputs` 的输出与 :class:`src.carry.pipeline.CarryParams`
            （``carry_params.account`` 即账户级参数，``carry_params.rules`` 里的现货配额取双支柱的 9% / 45%）。
        carry_cost: Carry 四条腿的费率。
        cta_cost / cta_fee_taker: CTA 腿常规调仓 / 紧急平仓的费率。
        with_cta: ``False`` = 只跑 Carry（用于核对“统一账户不带 CTA ≡ 单支柱账本”）。
    """
    bars = carry_inputs.bars
    if cta_inputs.bars.start != bars.start or cta_inputs.bars.n_hours != bars.n_hours:
        raise ValueError("两条腿的回放窗口必须相同（起点与小时数一致）")
    if cta_params.oos_start != carry_params.oos_start or cta_params.oos_end != carry_params.oos_end:
        raise ValueError("两条腿的样本外窗口必须相同")
    if cta_params.engine.initial_equity != carry_params.account.initial_equity:
        raise ValueError("两条腿必须共用同一个初始净值")
    carry = cb.CarryEngine(bars, carry_inputs.pools, carry_params.rules, carry_params.account, carry_cost)
    account = UnifiedAccount(carry, carry_params.account)
    carry.account = account
    cta_result = None
    if with_cta:
        cta_result = cta.run_engine(
            cta_inputs.bars, cta_inputs.signals, cta_inputs.members, cta_params.rules, cta_params.sizing, cta_params.engine,
            cta_cost, bar_hours=cta_params.signals.bar_hours, entry_score=cta_params.signals.entry_score,
            exit_score=cta_params.signals.exit_score, account=account, fee_taker=cta_fee_taker, continuous=cta_params.continuous,
        )  # CTA 引擎是主循环：每个小时在固定位置调用账户钩子，钩子里驱动 Carry 引擎
    else:  # 与 src/carry/backtester.run_carry_backtest 的循环逐步相同
        for i in range(bars.n_hours):
            t = bars.start + i * HOUR
            account.on_hour_begin(t, i)
            account.on_decided(t, i)
            account.on_open_reduce(t, i)
            account.on_open_increase(t, i)
            account.on_settled(t, i)
            account.close_hour(t, i)
    end_time = bars.end + HOUR
    carry.finish(end_time)
    ledger = pl.DataFrame(account.rows, schema=UNIFIED_LEDGER_SCHEMA)
    timestamps = ledger["timestamp"] if ledger.height else bars.timestamps
    equity = ledger["equity"].to_numpy() if ledger.height else np.full(bars.n_hours, carry_params.account.initial_equity)
    carry_result = cb.CarryResult(
        start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cost=carry_cost,
        timestamps=timestamps, equity=equity, ledger=ledger,
        trades=pl.DataFrame(carry.trade_rows, schema=cb.PAIR_TRADE_SCHEMA, orient="row"),
        fills=pl.DataFrame(carry.fill_rows, schema=cb.FILL_SCHEMA, orient="row"), counts=dict(carry.counts),
    )
    return UnifiedResult(
        start=bars.start, end=bars.end, initial_equity=carry_params.account.initial_equity, cta_cost=cta_cost,
        cta_fee_taker=cta_cost if cta_fee_taker is None else cta_fee_taker, carry_cost=carry_cost, timestamps=timestamps,
        equity=equity, ledger=ledger, cta_result=cta_result, carry_result=carry_result,
    )


# --------------------------------------------------------------------------------------
# 两支柱的归因与相关性
# --------------------------------------------------------------------------------------
def pillar_series(ledger: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    """两支柱各自的累计损益（已实现 − 费用 + 资金费，再加浮动），逐小时，初始净值单位。``equity = E0 + CTA + Carry``。"""
    cta_pnl = (
        ledger["cta_realized_pnl"] - ledger["cta_fees"] + ledger["cta_funding_pnl"]
    ).cum_sum() + ledger["cta_unrealized"]
    carry_pnl = (
        ledger["carry_realized_pnl"] - ledger["carry_fees_spot"] - ledger["carry_fees_perp"] + ledger["carry_funding_pnl"]
    ).cum_sum() + ledger["carry_unrealized"]
    return cta_pnl, carry_pnl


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


def daily_pillar_returns(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> pl.DataFrame:
    """两支柱的日收益：``(date, equity, cta_ret, carry_ret)``，各支柱当日损益 / 前一日收盘的总权益（首日取初始净值）。"""
    cta_pnl, carry_pnl = pillar_series(ledger)
    frame = pl.DataFrame({"timestamp": timestamps, "equity": np.asarray(equity, dtype=float), "cta_pnl": cta_pnl, "carry_pnl": carry_pnl})
    if frame.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "equity": pl.Float64, "cta_ret": pl.Float64, "carry_ret": pl.Float64})
    days = frame["timestamp"].dt.date()
    last = (days != days.shift(-1)).fill_null(True)  # 每个 UTC 自然日最后一个小时
    daily = frame.filter(last).with_columns(days.filter(last).alias("date")).drop("timestamp")
    prev = daily["equity"].shift(1).fill_null(initial_equity)
    return daily.select(
        "date", "equity",
        ((daily["cta_pnl"] - daily["cta_pnl"].shift(1).fill_null(0.0)) / prev).alias("cta_ret"),
        ((daily["carry_pnl"] - daily["carry_pnl"].shift(1).fill_null(0.0)) / prev).alias("carry_ret"),
    )


def pillar_correlation(timestamps: pl.Series, equity: np.ndarray, ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """两支柱日收益的相关系数 ``ρ(CTA, Carry)``：全样本与分年度，另报两者同时为负的日子占比。"""
    daily = daily_pillar_returns(timestamps, equity, ledger, initial_equity=initial_equity)
    if daily.height == 0:
        return {"rho": None, "n_days": 0, "both_negative_share": None, "by_year": []}
    cta, carry = daily["cta_ret"].to_numpy(), daily["carry_ret"].to_numpy()
    by_year = []
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        by_year.append({"year": int(year), "rho": _pearson(part["cta_ret"].to_numpy(), part["carry_ret"].to_numpy()), "n_days": int(part.height)})
    both = float(np.mean((cta < 0.0) & (carry < 0.0))) if cta.size else None
    return {"rho": _pearson(cta, carry), "n_days": int(daily.height), "both_negative_share": both, "by_year": by_year}


def pillar_attribution(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, Any]:
    """全期损益的两支柱归因（初始净值单位）：各支柱的累计损益、占比与损益来源拆解。

    ``equity_end − E0 = CTA 累计损益 + Carry 累计损益``（``attribution_error`` 是这条恒等式的最大绝对误差）。
    """
    if ledger.height == 0:
        return {
            "total_pnl": 0.0, "cta_pnl": 0.0, "carry_pnl": 0.0, "cta_share_of_pnl": None, "carry_share_of_pnl": None,
            "attribution_error": 0.0, "cta_sum_realized_pnl": 0.0, "cta_sum_fees": 0.0, "cta_sum_funding_pnl": 0.0,
            "cta_unrealized_end": 0.0, "carry_sum_basis_pnl": 0.0, "carry_sum_funding_pnl": 0.0, "carry_sum_fees_spot": 0.0,
            "carry_sum_fees_perp": 0.0, "carry_unrealized_end": 0.0, "funding_net_total": 0.0, "fees_total": 0.0,
        }
    cta_pnl, carry_pnl = pillar_series(ledger)
    total = float(ledger["equity"][-1]) - initial_equity

    def total_of(*columns: str) -> float:
        return float(sum(float(ledger[column].sum()) for column in columns))

    return {
        "total_pnl": total,
        "cta_pnl": float(cta_pnl[-1]),
        "carry_pnl": float(carry_pnl[-1]),
        "cta_share_of_pnl": float(cta_pnl[-1]) / total if total != 0.0 else None,
        "carry_share_of_pnl": float(carry_pnl[-1]) / total if total != 0.0 else None,
        "attribution_error": abs(total - float(cta_pnl[-1]) - float(carry_pnl[-1])),
        "cta_sum_realized_pnl": total_of("cta_realized_pnl"),
        "cta_sum_fees": total_of("cta_fees"),
        "cta_sum_funding_pnl": total_of("cta_funding_pnl"),
        "cta_unrealized_end": float(ledger["cta_unrealized"][-1]),
        "carry_sum_basis_pnl": total_of("carry_realized_pnl"),
        "carry_sum_funding_pnl": total_of("carry_funding_pnl"),
        "carry_sum_fees_spot": total_of("carry_fees_spot"),
        "carry_sum_fees_perp": total_of("carry_fees_perp"),
        "carry_unrealized_end": float(ledger["carry_unrealized"][-1]),
        "funding_net_total": total_of("cta_funding_pnl", "carry_funding_pnl"),
        "fees_total": total_of("cta_fees", "carry_fees_spot", "carry_fees_perp"),
    }


def yearly_pillars(timestamps: pl.Series, ledger: pl.DataFrame, *, initial_equity: float) -> list[dict[str, Any]]:
    """分年度的两支柱贡献：各支柱当年损益 / 年初总权益（两者之和 = 当年净值倍数 − 1）。"""
    cta_pnl, carry_pnl = pillar_series(ledger)
    frame = pl.DataFrame({"date": timestamps.dt.date(), "equity": ledger["equity"], "cta_pnl": cta_pnl, "carry_pnl": carry_pnl})
    if frame.height == 0:
        return []
    days = frame["date"]
    daily = frame.filter((days != days.shift(-1)).fill_null(True))
    rows: list[dict[str, Any]] = []
    start_equity, start_cta, start_carry = initial_equity, 0.0, 0.0
    for (year,), part in daily.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        end_equity, end_cta, end_carry = float(part["equity"][-1]), float(part["cta_pnl"][-1]), float(part["carry_pnl"][-1])
        rows.append({
            "year": int(year),
            "nav": end_equity / start_equity,
            "cta_contribution": (end_cta - start_cta) / start_equity,
            "carry_contribution": (end_carry - start_carry) / start_equity,
            "start_date": part["date"][0].isoformat(),
            "end_date": part["date"][-1].isoformat(),
        })
        start_equity, start_cta, start_carry = end_equity, end_cta, end_carry
    return rows


def account_check(ledger: pl.DataFrame, *, initial_equity: float) -> dict[str, float]:
    """账本自检：资产负债表恒等式与两支柱归因恒等式（``equity = E0 + CTA 累计损益 + Carry 累计损益``）的最大绝对误差。"""
    if ledger.height == 0:
        return {"max_balance_sheet_error": 0.0, "max_attribution_error": 0.0}
    balance = (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max()
    cta_pnl, carry_pnl = pillar_series(ledger)
    attribution = (ledger["equity"] - (initial_equity + cta_pnl + carry_pnl)).abs().max()
    return {"max_balance_sheet_error": float(balance), "max_attribution_error": float(attribution)}


__all__ = [
    "CTA_COLUMNS", "LEDGER_VALUE_COLUMNS", "UNIFIED_LEDGER_SCHEMA", "UnifiedAccount", "UnifiedResult", "account_check",
    "daily_pillar_returns", "pillar_attribution", "pillar_correlation", "pillar_series", "run_unified_account", "yearly_pillars",
]
