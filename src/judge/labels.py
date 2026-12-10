"""【锁定裁判层】防泄露标签（docs/PHASE1_SPEC.md 3.1 / 3.3）。

时间约定
--------
* ``timestamp`` 是 1H K 线的**开盘时间**；信号 K 线 ``t`` 收盘后（即 ``t + 1h``）产生特征与预测分数。
* 建仓价 ``P_exec(t+1)``：``t+1`` 这根 K 线的开盘价（或配置为更保守的 ``vwap = quote_volume / volume``）。
* 持有 ``H`` 小时后的平仓价 ``P_exec(t+1+H)``；单期执行收益率 ``r = P_exec(t+1+H) / P_exec(t+1) - 1``。
* 训练目标（只用于模型训练，回测核算永远用真实 ``r``）::

      y = RankNorm_{[-1,1]}( (r - median_{j in U_t}(r_j)) / max(sigma^{168h}, eps) )

  其中 ``U_t`` 是 t 时刻的可交易币池，``sigma^{168h}`` 是截至 t 的 7 天 1H 对数收益率标准差。
  ``RankNorm_{[-1,1]}`` 取 ``2 * (rank - 0.5) / n - 1``（平均秩，截面内均值为 0）。

* ``LabelParams.target_mode``（docs/PHASE1_V2_SPEC.md 1.1）决定训练目标用哪种收益：``price``（缺省，上式的
  ``r``）或 ``net_funding``（``r - F``，即扣除持仓期资金费率后的净收益 ``net_fwd_ret``）。**账本口径不受影响**：
  回测永远分别用真实的 ``r`` 与 ``F`` 核算标的收益与资金费率收支。

* 调仓相位：信号 K 线开盘时刻满足 ``hour % freq_hours == offset_hours``（默认 8H、offset=0 → 00/08/16 UTC；
  offset=4 → 04/12/20 UTC），建仓发生在其后的下一根 K 线开盘。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import polars as pl

TARGET_MODES = ("price", "net_funding")


@dataclass(frozen=True)
class LabelParams:
    hold_hours: int = 8  # H
    exec_price: str = "open"  # open | vwap
    vol_window_bars: int = 168
    eps: float = 1e-8
    target_mode: str = "price"  # price | net_funding：训练目标用标的收益还是资金费率后净收益（不影响账本口径）

    def __post_init__(self) -> None:
        if self.hold_hours < 1:
            raise ValueError("hold_hours 必须 >= 1")
        if self.exec_price not in ("open", "vwap"):
            raise ValueError("exec_price 必须是 open 或 vwap")
        if self.vol_window_bars < 2:
            raise ValueError("vol_window_bars 必须 >= 2")
        if self.eps <= 0:
            raise ValueError("eps 必须 > 0")
        if self.target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode 必须是 {TARGET_MODES} 之一，得到 {self.target_mode!r}")

    @property
    def horizon_hours(self) -> int:
        """信号 t 的标签用到的最后一个价格时刻距 t 的小时数：1 + H（平仓 K 线的开盘时间）。"""
        return self.hold_hours + 1

    @property
    def target_return_col(self) -> str:
        """训练目标所依据的收益列：``price`` → ``fwd_ret``；``net_funding`` → ``net_fwd_ret``。"""
        return "net_fwd_ret" if self.target_mode == "net_funding" else "fwd_ret"


def rebalance_mask(freq_hours: int, offset_hours: int) -> pl.Expr:
    """调仓截面的信号 K 线掩码：K 线开盘时刻满足 ``hour % freq_hours == offset_hours``。"""
    if freq_hours < 1 or not 0 <= offset_hours < freq_hours:
        raise ValueError(f"需要 freq_hours >= 1 且 0 <= offset_hours < freq_hours，得到 {freq_hours}, {offset_hours}")
    return (pl.col("timestamp").dt.hour() % freq_hours) == offset_hours


def rebalance_timeline(
    start: datetime, end: datetime, freq_hours: int, offset_hours: int, *, time_unit: str = "ms"
) -> pl.Series:
    """``[start, end]`` 内全部调仓截面的信号 K 线时间戳（逐小时网格上满足调仓相位者，含没有任何数据的时点）。"""
    hours = pl.datetime_range(start, end, interval="1h", closed="both", time_unit=time_unit, eager=True)
    return hours.to_frame("timestamp").filter(rebalance_mask(freq_hours, offset_hours))["timestamp"]


def exec_price_expr(mode: str) -> pl.Expr:
    """成交价表达式：``open``，或 ``vwap = quote_volume / volume``（无成交时为 null）。"""
    if mode == "open":
        return pl.col("open")
    if mode == "vwap":
        return pl.when(pl.col("volume") > 0).then(pl.col("quote_volume") / pl.col("volume")).otherwise(None)
    raise ValueError(f"exec_price 必须是 open 或 vwap，得到 {mode!r}")


def add_volatility_scale(frame: pl.DataFrame, params: LabelParams) -> pl.DataFrame:
    """逐合约后视的波动率缩放量。

    新增 ``log_ret_1h``（1H 对数收益率）与 ``sigma_vol``（截至 t、``vol_window_bars`` 根 1H 对数收益率的
    样本标准差 ddof=1；窗口内不足 ``vol_window_bars`` 个有效值时为 null）。
    要求同一合约内按时间升序。
    """
    log_close = pl.when(pl.col("close") > 0).then(pl.col("close").log()).otherwise(None)
    return frame.with_columns(log_close.diff().over("symbol").alias("log_ret_1h")).with_columns(
        pl.col("log_ret_1h").rolling_std(params.vol_window_bars).over("symbol").alias("sigma_vol")
    )


def add_forward_returns(grid: pl.DataFrame, history: pl.DataFrame, params: LabelParams) -> pl.DataFrame:
    """执行延迟收益率与持仓期累计资金费率（按时间戳精确对齐）。

    ``grid`` 是 ``history`` 的子集（调仓截面的行）。新增列：

    * ``fwd_ret``：``r = P_exec(t+1+H) / P_exec(t+1) - 1``；
    * ``funding_hold``：持仓周期 ``(t+1, t+1+H]`` 内结算的累计资金费率 ``F``；
    * ``label_end_ts``：标签用到的最后一个价格时刻（``t + 1 + H``），供 Purged 切分使用；
    * ``net_fwd_ret``（仅 ``params.target_mode == "net_funding"`` 时新增）：``fwd_ret - funding_hold``，
      即资金费率后净收益 ``r - F``，只用于训练目标；``fwd_ret`` 为 null 时仍为 null。

    建仓或平仓那根 K 线缺失（下架、停摆、缺线）时 ``fwd_ret`` 为 null；持仓期内个别 K 线缺失不影响
    ``F``（只累计实际存在的结算记录）。
    """
    fund_cum = pl.col("funding_rate").fill_null(0.0).cum_sum().over("symbol")
    base = history.select(
        "symbol", "timestamp", exec_price_expr(params.exec_price).alias("_px"), fund_cum.alias("_fcum")
    )
    entry = base.rename({"timestamp": "ts_entry", "_px": "px_entry", "_fcum": "fcum_entry"})
    exit_ = base.rename({"timestamp": "ts_exit", "_px": "px_exit", "_fcum": "fcum_exit"})
    joined = (
        grid.with_columns(
            ts_entry=pl.col("timestamp") + pl.duration(hours=1),
            ts_exit=pl.col("timestamp") + pl.duration(hours=params.horizon_hours),
        )
        .join(entry, on=["symbol", "ts_entry"], how="left")
        .join(exit_, on=["symbol", "ts_exit"], how="left")
    )
    out = (
        joined.with_columns(
            fwd_ret=pl.when((pl.col("px_entry") > 0) & (pl.col("px_exit") > 0))
            .then(pl.col("px_exit") / pl.col("px_entry") - 1.0)
            .otherwise(None),
            funding_hold=pl.col("fcum_exit") - pl.col("fcum_entry"),
            label_end_ts=pl.col("ts_exit"),
        )
        .drop("ts_entry", "ts_exit", "px_entry", "px_exit", "fcum_entry", "fcum_exit")
    )
    if params.target_mode == "net_funding":
        # 训练目标用的资金费率后净收益 r - F；账本仍然分别用 fwd_ret 与 funding_hold 核算
        out = out.with_columns(net_return_expr().alias("net_fwd_ret"))
    return out


def net_return_expr(ret_col: str = "fwd_ret", funding_col: str = "funding_hold") -> pl.Expr:
    """资金费率后净收益 ``r - F``（``F`` 缺失按 0；``r`` 缺失时结果仍为缺失）。只用于训练目标与指标，不进账本。"""
    return pl.col(ret_col) - pl.col(funding_col).fill_null(0.0)


def add_rank_labels(
    frame: pl.DataFrame,
    params: LabelParams,
    *,
    mask_col: str = "tradable",
    ret_col: str | None = None,
    vol_col: str = "sigma_vol",
) -> pl.DataFrame:
    """训练目标 ``label``：只在 ``tradable`` 且目标收益、``sigma_vol`` 有效的样本上定义，其余为 null。

    目标收益列由 ``params.target_mode`` 决定（``price`` → ``fwd_ret``，``net_funding`` → ``net_fwd_ret``），
    除非调用方显式给出 ``ret_col``。
    """
    ret_col = ret_col or params.target_return_col
    eligible = (
        pl.col(mask_col)
        & pl.col(ret_col).is_not_null()
        & pl.col(ret_col).is_finite()
        & pl.col(vol_col).is_not_null()
        & pl.col(vol_col).is_finite()
        & (pl.col(vol_col) >= 0)
    ).fill_null(False)
    sub = frame.filter(eligible).with_columns(
        (
            (pl.col(ret_col) - pl.col(ret_col).median().over("timestamp"))
            / pl.max_horizontal(pl.col(vol_col), pl.lit(params.eps))
        ).alias("_z")
    )
    sub = sub.with_columns(
        _n=pl.col("_z").count().over("timestamp"),
        _rank=pl.col("_z").rank(method="average").over("timestamp"),
    ).with_columns(label=2.0 * (pl.col("_rank") - 0.5) / pl.col("_n") - 1.0)
    return frame.join(sub.select("symbol", "timestamp", "label"), on=["symbol", "timestamp"], how="left")
