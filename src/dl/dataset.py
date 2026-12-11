"""内存常驻滑动序列数据集（docs/PHASE3_STF_SPEC.md 第 2 节，实验层）。

1. **10 通道因果序列**（T = 168，F = 10）：直接由 1H 面板逐合约向后计算，全部是局部因果变换 + 稳健截断，
   **没有任何全历史均值方差标准化**；缺失与非有限值记 0。按合约紧凑存放成一个 float32 数组（零拷贝切片）。
2. **季度扩展滚动切分**：每 3 个自然月重训一次，训练窗起点固定在评估起点、随折扩展到 ``max_train_months`` 个月封顶；
   隔离期 ``embargo_hours``（72h），并沿用裁判层的 Purge 口径——训练样本标签区间的右端必须严格早于测试窗起点。
3. **全小时滑动采样 + 指数时间衰减**：训练窗内每 ``train_stride_hours`` 取一个截面，截面权重
   ``w(t) = exp(−ln2 · (train_end − t) / 半衰期)``。

标签全部来自锁定的裁判层：执行收益与持仓期资金费率（:func:`src.judge.labels.add_forward_returns`，净收益口径）、
截面 RankNorm 标签（:func:`src.judge.labels.add_rank_labels`）、可交易币池（:func:`src.judge.universe.add_universe_mask`）、
训练 / 测试掩码（:func:`src.judge.splitter.train_mask` / :func:`src.judge.splitter.test_mask`）。
本模块只负责把它们组织成截面与张量，不定义任何收益或标签口径。

口径说明（规格书未写明、由工程侧确定）
------------------------------------
* 输入窗口取该合约**最近 T 根实际 K 线**（面板不补缺线行，与一期因子的“最近 N 根 K 线”一致）；
* 5 个目标（24H / 8H / 72H 净收益的 RankNorm 标签、未来 24H 对数实现波动率与累计资金费率的截面 RankNorm）里
  有任何一个缺失的样本不参与训练；样本外的可交易合约无论目标是否缺失都会被打分；
* ``vol`` / ``fund`` 两个辅助回归目标同样做截面 RankNorm（取值 (−1, 1)），使 Huber 损失与其他头在同一量纲上。

阶段三 v2（docs/PHASE3_V2_SPEC.md 1.1）：``sample.target_transform="vol_scaled_net"`` 时三个收益头改为非对称波动率缩放的
净收益目标（:func:`add_vol_scaled_labels`，截断 [−5, +10]，不做 RankNorm），两个辅助头仍是截面 RankNorm；有效集与 RankNorm
标签完全相同。两种变换下 :meth:`PanelDataset.gather` 都另外返回 ``net_ret_24h``（24H 净收益 r − F 本身），只供
``portfolio_pnl`` 损失计算可微组合收益，**不进入任何输入特征**。
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from rich.console import Console

from ..config import UTC
from ..data.macro import macro_matrix
from ..judge import labels as lb
from ..judge import splitter as sp
from ..judge import universe as un

EPS = 1e-8
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000
MAIN_HORIZON = 24  # 主头持有期（= 调仓周期）
N_TARGETS = 5
TS_TYPE = pl.Datetime("ms", "UTC")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
TARGET_TRANSFORMS = ("rank_norm", "vol_scaled_net")  # 三个收益头的目标变换
VOL_SCALED_CLIP = (-5.0, 10.0)  # vol_scaled_net 的截断区间：左端 −5、右端 +10，刻意不对称以保留轧空长尾

# (名称, 下界, 上界)：规格书 2.1 的 10 个通道及其裁剪范围
CHANNELS: tuple[tuple[str, float, float], ...] = (
    ("log_ret_1h", -0.25, 0.25),
    ("hl_range", 0.0, 0.30),
    ("body_ratio", -1.0, 1.0),
    ("upper_wick", 0.0, 1.0),
    ("lower_wick", 0.0, 1.0),
    ("log_vol_chg", -5.0, 5.0),
    ("taker_buy_ratio", -0.5, 0.5),
    ("funding_scaled", -3.0, 3.0),
    ("mark_basis_scaled", -5.0, 5.0),
    ("rel_ret_btc_1h", -0.25, 0.25),
)
CHANNEL_NAMES: tuple[str, ...] = tuple(name for name, _, _ in CHANNELS)
TARGET_NAMES: tuple[str, ...] = ("label_24h", "label_8h", "label_72h", "vol_24h", "fund_24h")  # 与模型的 5 个预测头同序
VOL_COL = "ln_rv"
NET_RETURN_COL = "net_fwd_ret"  # 资金费率后净收益 r − F（裁判层 labels.add_forward_returns 的列名）


@dataclass(frozen=True)
class SplitParams:
    train_months: int = 12  # 首折训练窗长度（之后每折扩展 step_months 个月）
    max_train_months: int = 36  # 扩展窗上限
    test_months: int = 3
    step_months: int = 3
    embargo_hours: int = 72

    def __post_init__(self) -> None:
        if min(self.train_months, self.test_months, self.step_months, self.embargo_hours) < 1:
            raise ValueError("train_months / test_months / step_months / embargo_hours 必须 >= 1")
        if self.max_train_months < self.train_months:
            raise ValueError("max_train_months 不能小于 train_months")


@dataclass(frozen=True)
class SampleParams:
    train_stride_hours: int = 2  # 训练窗内的截面采样步长（1 = 逐小时）
    valid_fraction: float = 0.1  # 训练窗尾部作为验证集的截面占比
    valid_gap_hours: int = 72  # 训练段与验证段之间的隔离
    decay_half_life_days: float = 180.0  # 指数时间衰减的半衰期
    target_transform: str = "rank_norm"  # rank_norm | vol_scaled_net：三个收益头的目标变换（docs/PHASE3_V2_SPEC.md 1.1）

    def __post_init__(self) -> None:
        if self.train_stride_hours < 1:
            raise ValueError("train_stride_hours 必须 >= 1")
        if not 0.0 < self.valid_fraction < 1.0:
            raise ValueError("valid_fraction 必须在 (0, 1) 内")
        if self.valid_gap_hours < 0 or self.decay_half_life_days <= 0:
            raise ValueError("valid_gap_hours 必须 >= 0 且 decay_half_life_days 必须 > 0")
        if self.target_transform not in TARGET_TRANSFORMS:
            raise ValueError(f"target_transform 必须是 {TARGET_TRANSFORMS} 之一，得到 {self.target_transform!r}")


def _to_ms(stamp: datetime) -> int:
    return int(round((stamp - _EPOCH).total_seconds() * 1000))


def _to_datetime(ts_ms: np.ndarray) -> list[datetime]:
    return [_EPOCH + timedelta(milliseconds=int(ms)) for ms in np.asarray(ts_ms).tolist()]


def _timestamps(values: Sequence[datetime] | np.ndarray) -> pl.Series:
    """毫秒整数或 aware datetime → ``Datetime(ms, UTC)`` 列。"""
    series = pl.Series(values) if not isinstance(values, pl.Series) else values
    if series.dtype.is_integer():
        return series.cast(TS_TYPE)
    return series.cast(TS_TYPE)


# --------------------------------------------------------------------------------------
# 10 通道
# --------------------------------------------------------------------------------------
def channel_frame(compact: pl.DataFrame, *, btc_symbol: str = "BTC/USDT:USDT") -> pl.DataFrame:
    """规格书 2.1 的 10 个通道。``compact`` 须按 ``(symbol, timestamp)`` 排序；逐合约向后计算，缺失 / 非有限值记 0。"""
    sym = pl.col("symbol")
    close, open_, high, low = pl.col("close"), pl.col("open"), pl.col("high"), pl.col("low")
    log_close = pl.when(close > 0).then(close.log()).otherwise(None)
    base = compact.select(
        "symbol", "timestamp", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate", "mark_close"
    ).with_columns(log_close.diff().over(sym).alias("_lr"))
    btc = base.filter(sym == btc_symbol).select("timestamp", pl.col("_lr").alias("_btc_lr"))
    base = (
        base.join(btc, on="timestamp", how="left")
        if btc.height
        else base.with_columns(pl.lit(None, dtype=pl.Float64).alias("_btc_lr"))
    ).sort(["symbol", "timestamp"])
    span = high - low
    quote = pl.col("quote_volume").fill_null(0.0)
    taker = pl.col("taker_buy_quote_volume").fill_null(0.0)
    raw: dict[str, pl.Expr] = {
        "log_ret_1h": pl.col("_lr"),
        "hl_range": (high - low) / (close + EPS),
        "body_ratio": (close - open_) / (span + EPS),
        "upper_wick": (high - pl.max_horizontal(open_, close)) / (span + EPS),
        "lower_wick": (pl.min_horizontal(open_, close) - low) / (span + EPS),
        "log_vol_chg": ((quote + 1.0) / (quote.rolling_mean(24, min_samples=1).over(sym) + 1.0)).log(),
        "taker_buy_ratio": taker / (quote + EPS) - 0.5,
        "funding_scaled": pl.col("funding_rate").fill_null(0.0) * 100.0,
        "mark_basis_scaled": ((close - pl.col("mark_close")) / (pl.col("mark_close") + EPS)) * 100.0,
        "rel_ret_btc_1h": pl.col("_lr") - pl.col("_btc_lr").fill_null(0.0),
    }

    def channel(name: str, lo: float, hi: float) -> pl.Expr:
        value = raw[name]
        return pl.when(value.is_finite()).then(value.clip(lo, hi)).otherwise(0.0).fill_null(0.0).cast(pl.Float32).alias(name)

    return base.with_columns(channel(*spec) for spec in CHANNELS)


class SequenceStore:
    """按合约紧凑存放的 float32 通道矩阵 ``[n_rows, F]``；窗口是它上面的零拷贝视图。"""

    def __init__(self, channels: np.ndarray, symbol_ids: np.ndarray, ts_ms: np.ndarray, seq_len: int) -> None:
        channels = np.ascontiguousarray(channels, dtype=np.float32)
        symbol_ids, ts_ms = np.asarray(symbol_ids), np.asarray(ts_ms, dtype=np.int64)
        if channels.ndim != 2 or len(symbol_ids) != len(channels) or len(ts_ms) != len(channels):
            raise ValueError("channels 须为二维，且与 symbol_ids / ts_ms 等长")
        if len(channels) < seq_len or np.any(np.diff(symbol_ids) < 0):
            raise ValueError("行数须不少于 seq_len，且按 (symbol, timestamp) 排序（同一合约连续）")
        if not np.isfinite(channels).all():
            raise ValueError("通道矩阵含有 NaN / Inf")
        self.channels, self.symbol_ids, self.ts_ms, self.seq_len = channels, symbol_ids, ts_ms, seq_len
        first_of_row = np.r_[0, np.flatnonzero(np.diff(symbol_ids)) + 1][symbol_ids]  # 每行所属合约的首行
        self.position = np.arange(len(channels)) - first_of_row  # 该行是所属合约的第几根 K 线（从 0 起）
        self._windows = sliding_window_view(channels, (seq_len, channels.shape[1]), axis=(0, 1))

    @property
    def n_rows(self) -> int:
        return len(self.channels)

    @property
    def n_bytes(self) -> int:
        return self.channels.nbytes

    def has_window(self, rows: np.ndarray) -> np.ndarray:
        """这些行往前取 ``seq_len`` 根 K 线能否组成完整窗口（同一合约内、不越界）。"""
        return self.position[np.asarray(rows, dtype=np.int64)] >= self.seq_len - 1

    def windows(self, end_rows: np.ndarray) -> np.ndarray:
        """以 ``end_rows`` 各行为末根的窗口 ``[n, T, F]``（取出时才拷贝）。调用方须先用 :meth:`has_window` 校验。"""
        ends = np.asarray(end_rows, dtype=np.int64)
        if ends.size == 0:
            return np.empty((0, self.seq_len, self.channels.shape[1]), dtype=np.float32)
        if ends.min() < self.seq_len - 1 or ends.max() >= self.n_rows:
            raise ValueError("窗口末根越界")
        if not self.has_window(ends).all():
            raise ValueError("存在不足以组成完整窗口的行（跨合约或历史长度不足）")
        return self._windows[ends - (self.seq_len - 1), 0]


# --------------------------------------------------------------------------------------
# 未来实现波动率（辅助头的目标之一）
# --------------------------------------------------------------------------------------
def add_future_log_vol(history: pl.DataFrame, hold_hours: int, *, stride_hours: int = 1) -> pl.DataFrame:
    """未来 ``hold_hours`` 小时的对数实现波动率 ``ln(RV)``，返回 ``(symbol, timestamp, ln_rv)``（只保留采样小时上的行）。

    RV 是持仓窗口 ``(t, t + H]`` 内各根 1H K 线对数收益的样本标准差（ddof=1）。按时间精确计算：先把每个合约补成逐小时
    稠密网格（缺线小时为 null），窗口内的累计量用窗口两端整点处的累计和相减；窗口内有效收益不足 2 个或 RV = 0 时为 null。
    信号 K 线自身的对数收益是否缺失（该合约的第一根 K 线）不影响它——未来波动率只看 t 之后。
    """
    dense = history.select("symbol", "timestamp", "log_ret_1h").with_columns(pl.lit(True).alias("_bar")).upsample(
        time_column="timestamp", every="1h", group_by="symbol", maintain_order=True
    )
    ret = pl.col("log_ret_1h")
    present = ret.is_not_null()
    squared = (ret**2).fill_null(0.0).cum_sum().over("symbol")
    total = ret.fill_null(0.0).cum_sum().over("symbol")
    count = present.cast(pl.Int64).cum_sum().over("symbol")
    n = count.shift(-hold_hours).over("symbol") - count
    window_total = total.shift(-hold_hours).over("symbol") - total
    variance = ((squared.shift(-hold_hours).over("symbol") - squared) - window_total**2 / n.clip(1)) / (n - 1).clip(1)
    return (
        dense.with_columns(_n=n, _var=variance)
        .filter(pl.col("_bar").fill_null(False) & (pl.col("timestamp").dt.hour() % stride_hours == 0))
        .select(
            "symbol",
            "timestamp",
            pl.when((pl.col("_n") >= 2) & (pl.col("_var") > 0)).then(pl.col("_var").sqrt().log()).alias(VOL_COL),
        )
    )


# --------------------------------------------------------------------------------------
# 收益头的目标变换
# --------------------------------------------------------------------------------------
def add_vol_scaled_labels(
    frame: pl.DataFrame,
    label: lb.LabelParams,
    *,
    ret_col: str,
    vol_col: str = "sigma_vol",
    mask_col: str = "tradable",
    clip: tuple[float, float] = VOL_SCALED_CLIP,
) -> pl.DataFrame:
    """非对称波动率缩放的净收益目标（docs/PHASE3_V2_SPEC.md 1.1），新增列 ``label``::

        y = clip( (ret − median_{U_t}(ret)) / (max(sigma_vol, eps) · sqrt(H)),  −5,  +10 )

    ``ret`` 是裁判层的 ``net_fwd_ret``（r − F），``sigma_vol`` 与 ``eps`` 取裁判层的后视波动率与 :attr:`LabelParams.eps`
    （与 ``add_rank_labels`` 用的是同一列、同一个 eps），持有期 ``H = label.hold_hours``。

    不做 RankNorm：保留山寨币轧空的右偏肥尾，所以截断区间左端 −5、右端 +10 刻意不对称。
    有效集与 :func:`src.judge.labels.add_rank_labels` 完全相同——``mask_col`` 为真且目标收益、``sigma_vol`` 有效的样本，
    其余为 null（缺失值不参与训练）。
    """
    if clip[0] >= clip[1]:
        raise ValueError(f"截断区间必须是 (下界, 上界) 且下界 < 上界，得到 {clip}")
    eligible = (
        pl.col(mask_col)
        & pl.col(ret_col).is_not_null()
        & pl.col(ret_col).is_finite()
        & pl.col(vol_col).is_not_null()
        & pl.col(vol_col).is_finite()
        & (pl.col(vol_col) >= 0)
    ).fill_null(False)
    scale = pl.max_horizontal(pl.col(vol_col), pl.lit(label.eps)) * math.sqrt(label.hold_hours)
    sub = frame.filter(eligible).with_columns(
        ((pl.col(ret_col) - pl.col(ret_col).median().over("timestamp")) / scale).alias("_z")
    )
    sub = sub.with_columns(label=pl.col("_z").clip(clip[0], clip[1]))
    return frame.join(sub.select("symbol", "timestamp", "label"), on=["symbol", "timestamp"], how="left")


def add_return_labels(frame: pl.DataFrame, label: lb.LabelParams, *, ret_col: str, transform: str) -> pl.DataFrame:
    """收益头的目标：``rank_norm`` 调裁判层的 :func:`src.judge.labels.add_rank_labels`，``vol_scaled_net`` 调 :func:`add_vol_scaled_labels`。"""
    if transform == "rank_norm":
        return lb.add_rank_labels(frame, label, ret_col=ret_col)
    if transform == "vol_scaled_net":
        return add_vol_scaled_labels(frame, label, ret_col=ret_col)
    raise ValueError(f"target_transform 必须是 {TARGET_TRANSFORMS} 之一，得到 {transform!r}")


# --------------------------------------------------------------------------------------
# 切分
# --------------------------------------------------------------------------------------
def expanding_folds(months: Sequence[tuple[int, int]], params: SplitParams, *, train_floor: datetime) -> list[sp.Fold]:
    """季度滚动 + 带上限的扩展窗。

    ``months`` 是样本覆盖的自然月；第一个测试窗 = 首月 + ``train_months``。第 i 折的训练窗长度为
    ``min(max_train_months, train_months + i * step_months)`` 个月，但起点不早于 ``train_floor``。
    ``train_end = test_start − embargo_hours``（不含）；返回裁判层的 :class:`src.judge.splitter.Fold`。
    """
    months = sorted(set(months))
    folds: list[sp.Fold] = []
    i = params.train_months
    while i < len(months):
        n_covered = min(params.test_months, len(months) - i)
        first, last = months[i], months[i + n_covered - 1]
        test_start = sp.month_start(*first)
        span = min(params.max_train_months, params.train_months + len(folds) * params.step_months)
        folds.append(
            sp.Fold(
                index=len(folds),
                train_start=max(train_floor, sp.month_start(*sp.add_months(first[0], first[1], -span))),
                train_end=test_start - timedelta(hours=params.embargo_hours),
                test_start=test_start,
                test_end=sp.month_start(*sp.add_months(last[0], last[1], 1)),
                n_test_months=n_covered,
            )
        )
        i += params.step_months
    return folds


@dataclass(frozen=True)
class FoldSplit:
    train: np.ndarray  # 训练截面下标
    valid: np.ndarray  # 验证截面下标（训练窗时间尾部）
    test: np.ndarray  # 测试截面下标


# --------------------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PanelDataset:
    """采样截面及其成员的全部原料：序列窗口、5 个目标、裁判层评估要用的收益列、宏观状态。"""

    store: SequenceStore
    symbol_names: np.ndarray  # 合约 id → 名称（按名称升序编号）
    sec_ts_ms: np.ndarray  # [n_sections] 采样截面的时间戳（毫秒，升序）
    sec_ptr: np.ndarray  # [n_sections + 1] 各截面在成员数组中的起止
    mem_row: np.ndarray  # [n_members] 窗口末根在紧凑数组里的行号
    mem_symbol_id: np.ndarray  # [n_members]
    mem_targets: np.ndarray  # [n_members, 5] float32；5 个目标里有缺失的成员整行 NaN
    mem_valid: np.ndarray  # [n_members] 5 个目标是否全部有效
    mem_net_return: np.ndarray  # [n_members] 24H 资金费率后净收益 r − F（缺失为 NaN），只用于验证集 / 报告的 RankIC
    mem_outcome: np.ndarray  # [n_members, 3] float64：24H 执行收益、24H 持仓期资金费率、sigma_vol（缺失为 NaN）
    macro: np.ndarray  # [n_sections, 4] float32
    folds: tuple[sp.Fold, ...]
    sample: SampleParams
    aux_horizons: tuple[int, ...]
    eval_start: datetime
    eval_end: datetime
    price_valid: np.ndarray  # [n_rows] 每根 K 线的价格与成交额是否有效（Stage 1 采样用：剔除下架后的僵尸 K 线）

    # ---- 构建 ----
    @classmethod
    def build(
        cls,
        panel: pl.DataFrame,
        *,
        universe: un.UniverseParams,
        label: lb.LabelParams,
        macro_daily: pl.DataFrame,
        seq_len: int,
        split: SplitParams,
        sample: SampleParams,
        aux_horizons: Sequence[int],
        btc_symbol: str,
        eval_start: datetime,
        eval_end: datetime,
        console: Console | None = None,
    ) -> PanelDataset:
        """由 1H 面板构建数据集。``eval_end`` 须已让出一个标签区间（与 :func:`src.pipeline.fit_eval_window` 的口径相同）。"""
        con = console or Console(quiet=True)
        started = time.perf_counter()
        aux = tuple(sorted(int(h) for h in aux_horizons))
        if not aux or MAIN_HORIZON in aux or min(aux) < 1:
            raise ValueError(f"aux_horizons 不能为空、不能包含主头持有期 {MAIN_HORIZON}，且都必须 >= 1")
        net_label = replace(label, hold_hours=MAIN_HORIZON, target_mode="net_funding")  # 阶段三一律用净收益标签

        compact = panel.sort(["symbol", "timestamp"]).with_row_index("row_idx")
        history = lb.add_volatility_scale(un.add_symbol_history(compact, universe), net_label)
        channels = channel_frame(history, btc_symbol=btc_symbol)
        symbol_names = np.asarray(sorted(history["symbol"].unique().to_list()))
        symbol_id = {name: i for i, name in enumerate(symbol_names)}
        ids = history["symbol"].replace_strict(symbol_id, return_dtype=pl.Int32).to_numpy()
        ts_ms = history["timestamp"].dt.epoch(time_unit="ms").to_numpy().astype(np.int64)
        store = SequenceStore(channels.select(CHANNEL_NAMES).to_numpy(), ids, ts_ms, seq_len)
        con.print(
            f"  通道矩阵 {store.n_rows:,} 行 × {len(CHANNEL_NAMES)} 通道（float32，{store.n_bytes / 2**20:,.0f} MiB，"
            f"按合约紧凑常驻），窗口 T = {seq_len} 为零拷贝视图"
        )

        hour = pl.col("timestamp").dt.hour()
        grid = history.filter(
            (hour % sample.train_stride_hours == 0) & (pl.col("timestamp") >= eval_start) & (pl.col("timestamp") <= eval_end)
        )
        grid = un.add_universe_mask(grid, history, universe)
        grid = grid.select("row_idx", "symbol", "timestamp", "tradable", "sigma_vol")
        for h in (MAIN_HORIZON, *aux):
            lab = replace(net_label, hold_hours=h)
            grid = lb.add_forward_returns(grid, history, lab).rename(
                {
                    "fwd_ret": f"fwd_ret_{h}h",
                    "funding_hold": f"funding_hold_{h}h",
                    "label_end_ts": f"label_end_{h}h",
                    "net_fwd_ret": f"net_fwd_ret_{h}h",
                }
            )
            # 三个收益头的目标：默认是裁判层的截面 RankNorm；vol_scaled_net 是非对称截断的波动率缩放净收益
            grid = add_return_labels(
                grid, lab, ret_col=f"net_fwd_ret_{h}h", transform=sample.target_transform
            ).rename({"label": f"label_{h}h"})
        grid = grid.join(
            add_future_log_vol(history, MAIN_HORIZON, stride_hours=sample.train_stride_hours), on=["symbol", "timestamp"], how="left"
        )
        grid = grid.with_columns(pl.lit(1.0).alias("_one"))  # vol_col 恒为 1：add_rank_labels 即对原始值做截面 RankNorm
        grid = lb.add_rank_labels(grid, net_label, ret_col=VOL_COL, vol_col="_one").rename({"label": "vol_24h"})  # 辅助头保持 RankNorm
        grid = lb.add_rank_labels(grid, net_label, ret_col=f"funding_hold_{MAIN_HORIZON}h", vol_col="_one").rename({"label": "fund_24h"})
        con.print(f"  采样截面上的币池与标签就绪：{grid.height:,} 行（{time.perf_counter() - started:.1f}s）")

        tradable = grid["tradable"].to_numpy().astype(bool)
        rows = grid["row_idx"].to_numpy().astype(np.int64)
        has_window = store.has_window(rows)
        if int((tradable & ~has_window).sum()):
            raise RuntimeError(
                f"{int((tradable & ~has_window).sum()):,} 个可交易的 (截面, 合约) 历史不足 {seq_len} 根 K 线，无法组成输入序列"
            )
        members = grid.filter(pl.Series(tradable & has_window))
        targets = np.column_stack([members[c].to_numpy() for c in TARGET_NAMES]).astype(np.float32)
        valid = np.isfinite(targets).all(axis=1)
        targets[~valid] = np.nan
        mem_ts = members["timestamp"].dt.epoch(time_unit="ms").to_numpy().astype(np.int64)
        mem_sym = members["symbol"].replace_strict(symbol_id, return_dtype=pl.Int32).to_numpy().astype(np.int32)
        order = np.lexsort((mem_sym, mem_ts))  # 成员按 (timestamp, symbol) 升序
        price, funding = (members[c].to_numpy().astype(np.float64) for c in (f"fwd_ret_{MAIN_HORIZON}h", f"funding_hold_{MAIN_HORIZON}h"))
        sec_ts, sec_start = np.unique(mem_ts[order], return_index=True)
        macro = macro_matrix(macro_daily, _to_datetime(sec_ts)).astype(np.float32)
        if np.isnan(macro).any():
            first = _to_datetime(sec_ts[np.isnan(macro).any(axis=1)])[0]
            raise RuntimeError(f"宏观状态在采样截面上有缺失（最早出现在 {first:%Y-%m-%d %H:%M} UTC）：请检查宏观数据的起点与预热")
        dataset = cls(
            store=store,
            symbol_names=symbol_names,
            sec_ts_ms=sec_ts,
            sec_ptr=np.append(sec_start, len(mem_ts)).astype(np.int64),
            mem_row=members["row_idx"].to_numpy().astype(np.int64)[order],
            mem_symbol_id=mem_sym[order],
            mem_targets=targets[order],
            mem_valid=valid[order],
            mem_net_return=(price - np.nan_to_num(funding))[order],
            mem_outcome=np.column_stack([price, funding, members["sigma_vol"].to_numpy().astype(np.float64)])[order],
            macro=macro,
            folds=(),
            sample=sample,
            aux_horizons=aux,
            eval_start=eval_start,
            eval_end=eval_end,
            price_valid=history["price_valid"].to_numpy().astype(bool),
        )
        folds = tuple(expanding_folds(dataset.months, split, train_floor=eval_start))
        if not folds:
            raise RuntimeError(f"样本覆盖的自然月不足以构成第一个训练窗（需要超过 {split.train_months} 个月）")
        con.print(
            f"  采样截面 {dataset.n_sections:,} 个（步长 {sample.train_stride_hours}h），可交易成员 {len(dataset.mem_row):,} 个，"
            f"其中 5 个目标齐全的 {int(dataset.mem_valid.sum()):,} 个；{len(folds)} 折"
        )
        return replace(dataset, folds=folds)

    # ---- 基本量 ----
    @property
    def n_sections(self) -> int:
        return len(self.sec_ts_ms)

    @property
    def max_horizon(self) -> int:
        return max(MAIN_HORIZON, *self.aux_horizons)

    @property
    def months(self) -> list[tuple[int, int]]:
        """采样截面覆盖的自然月（升序去重）。"""
        return sorted({(ts.year, ts.month) for ts in _to_datetime(self.sec_ts_ms)})

    @property
    def sec_hour(self) -> np.ndarray:
        return (self.sec_ts_ms // MS_PER_HOUR) % 24

    def sections_at(self, offset_hours: int, freq_hours: int) -> np.ndarray:
        """开盘时刻满足 ``hour % freq_hours == offset_hours`` 的采样截面下标（即某个调仓相位的截面）。"""
        return np.flatnonzero(self.sec_hour % freq_hours == offset_hours)

    def section_frame(self) -> pl.DataFrame:
        """每个截面一行：信号时刻与最长的标签区间右端（供裁判层的切分表达式使用）。"""
        return pl.DataFrame(
            {
                "timestamp": _timestamps(self.sec_ts_ms),
                "label_end_ts": _timestamps(self.sec_ts_ms + (self.max_horizon + 1) * MS_PER_HOUR),
            }
        )

    def flat_members(self, sections: np.ndarray) -> np.ndarray:
        """这些截面的全部成员在成员数组中的下标（截面顺序，截面内按合约名升序）。"""
        sections = np.atleast_1d(np.asarray(sections, dtype=np.int64))
        starts, counts = self.sec_ptr[sections], np.diff(self.sec_ptr)[sections]
        return np.arange(int(counts.sum())) + np.repeat(starts - np.r_[0, np.cumsum(counts)[:-1]], counts)

    def decay_weights(self, sections: np.ndarray, train_end: datetime) -> np.ndarray:
        """截面的指数时间衰减权重 ``w(t) = exp(−ln2 · (train_end − t) / 半衰期)``。"""
        lag_days = (_to_ms(train_end) - self.sec_ts_ms[np.asarray(sections, dtype=np.int64)]) / MS_PER_DAY
        return np.exp(-np.log(2.0) * lag_days / self.sample.decay_half_life_days).astype(np.float32)

    # ---- 切分 ----
    def fold_split(self, fold: sp.Fold) -> FoldSplit:
        """一折的训练 / 验证 / 测试截面。

        * 训练窗：裁判层的 Purge 口径（:func:`src.judge.splitter.train_mask`，标签右端取最长持有期）；
        * 验证集：训练窗时间尾部的 ``valid_fraction`` 截面；训练段与验证段之间留 ``valid_gap_hours``，
          并按与测试窗相同的口径 Purge（训练样本的标签右端严格早于验证段起点）；
        * 测试窗：:func:`src.judge.splitter.test_mask`。
        """
        flags = (
            self.section_frame()
            .select(
                sp.train_mask(fold, label_end_col="label_end_ts").alias("train"),
                sp.test_mask(fold).alias("test"),
            )
            .to_numpy()
        )
        train_all, test = np.flatnonzero(flags[:, 0]), np.flatnonzero(flags[:, 1])
        if train_all.size == 0 or test.size == 0:
            raise RuntimeError(f"第 {fold.index} 折没有可用的训练或测试截面（{fold.train_start} ~ {fold.test_end}）")
        n_valid = max(1, int(round(self.sample.valid_fraction * train_all.size)))
        if n_valid >= train_all.size:
            raise RuntimeError(f"第 {fold.index} 折训练截面太少（{train_all.size}），切不出验证集")
        valid = train_all[-n_valid:]
        first_valid = int(self.sec_ts_ms[valid[0]])
        cutoff = min(
            first_valid - self.sample.valid_gap_hours * MS_PER_HOUR,  # 隔离
            first_valid - (self.max_horizon + 1) * MS_PER_HOUR - 1,  # Purge：t + 1 + 最长持有期 < 验证段起点
        )
        n_train = int(np.searchsorted(self.sec_ts_ms[train_all], cutoff, side="right"))
        if n_train == 0:
            raise RuntimeError(f"第 {fold.index} 折隔离与 Purge 之后没有训练截面")
        return FoldSplit(train=train_all[:n_train], valid=valid, test=test)

    # ---- 取批量 ----
    def gather(self, sections: np.ndarray) -> dict[str, np.ndarray]:
        """一组截面的张量原料：``x [B, N, T, F]``、``mask [B, N]``、``targets [B, N, 5]``、``valid [B, N]``、``macro [B, 4]``、
        ``net_ret_24h [B, N]``。

        ``N`` 取这批截面里成员数的最大值；成员不足的截面在尾部补零，``mask`` 为 False。
        ``net_ret_24h`` 是 24H 资金费率后净收益 r − F 本身（float32），无效 / 缺失 / 填充位置为 0；它只供 ``portfolio_pnl``
        损失计算可微组合收益，不进入任何输入特征。
        """
        sections = np.atleast_1d(np.asarray(sections, dtype=np.int64))
        counts = np.diff(self.sec_ptr)[sections]
        total = int(counts.sum())
        if total == 0:
            raise ValueError("截面没有任何可交易成员")
        flat = self.flat_members(sections)
        batch_index = np.repeat(np.arange(len(sections)), counts)
        slot_index = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        shape = (len(sections), int(counts.max()))
        x = np.zeros((*shape, self.store.seq_len, len(CHANNEL_NAMES)), dtype=np.float32)
        x[batch_index, slot_index] = self.store.windows(self.mem_row[flat])
        mask, valid = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
        mask[batch_index, slot_index] = True
        valid[batch_index, slot_index] = self.mem_valid[flat]
        targets = np.full((*shape, N_TARGETS), np.nan, dtype=np.float32)
        targets[batch_index, slot_index] = self.mem_targets[flat]
        net_return = np.zeros(shape, dtype=np.float32)
        net_return[batch_index, slot_index] = np.where(self.mem_valid[flat], self.mem_net_return[flat], 0.0)
        return {
            "x": x, "mask": mask, "targets": targets, "valid": valid, "macro": self.macro[sections],
            "net_ret_24h": np.nan_to_num(net_return, nan=0.0, posinf=0.0, neginf=0.0),
        }

    def sequences(self, end_rows: np.ndarray) -> np.ndarray:
        """以给定末根行号取窗口序列 ``[n, T, F]``（Stage 1 直接按序列采样）。"""
        return self.store.windows(end_rows)

    def member_frame(self, sections: np.ndarray) -> pl.DataFrame:
        """这些截面的全部可交易成员：裁判层评估需要的列（缺失为 null）。"""
        sections = np.atleast_1d(np.asarray(sections, dtype=np.int64))
        flat = self.flat_members(sections)
        price, funding, sigma = self.mem_outcome[flat].T
        return pl.DataFrame(
            {
                "timestamp": _timestamps(np.repeat(self.sec_ts_ms[sections], np.diff(self.sec_ptr)[sections])),
                "symbol": pl.Series(self.symbol_names[self.mem_symbol_id[flat]]),
                "fwd_ret": pl.Series(price).fill_nan(None),
                "funding_hold": pl.Series(funding).fill_nan(None),
                "sigma_vol": pl.Series(sigma).fill_nan(None),
            }
        ).with_columns(exec_ok=(pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite()).fill_null(False))

    def valid_frame(self, sections: np.ndarray) -> pl.DataFrame:
        """这些截面上目标齐全的成员：验证集 RankIC 用的 ``(timestamp, symbol, net_fwd_ret, valid)``。"""
        sections = np.atleast_1d(np.asarray(sections, dtype=np.int64))
        flat = self.flat_members(sections)
        keep = self.mem_valid[flat]  # 只保留 5 个目标齐全的成员
        stamps = np.repeat(self.sec_ts_ms[sections], np.diff(self.sec_ptr)[sections])[keep]
        return pl.DataFrame(
            {
                "timestamp": _timestamps(stamps),
                "symbol": pl.Series(self.symbol_names[self.mem_symbol_id[flat]][keep]),
                NET_RETURN_COL: pl.Series(self.mem_net_return[flat][keep]),
            }
        )

    def pretrain_pool(self, fold: sp.Fold, stride_hours: int) -> np.ndarray:
        """Stage 1 的采样池：当前折 ``train_start <= timestamp <= train_end`` 内、步长整点、末根价格有效且历史足够组成窗口的
        **全部合约**（不限于可交易币池）的窗口末根行号。"""
        if stride_hours < 1:
            raise ValueError("pretrain 的 stride_hours 必须 >= 1")
        hour = (self.store.ts_ms // MS_PER_HOUR) % 24
        keep = (
            self.store.has_window(np.arange(self.store.n_rows))
            & (hour % stride_hours == 0)
            & (self.store.ts_ms >= _to_ms(fold.train_start))
            & (self.store.ts_ms <= _to_ms(fold.train_end))
            & self.price_valid
        )
        return np.flatnonzero(keep)

    def describe(self) -> dict[str, object]:
        """数据概况（写入运行汇总）。"""
        return {
            "n_rows": int(self.store.n_rows),
            "n_symbols": int(len(self.symbol_names)),
            "channel_mib": self.store.n_bytes / 2**20,
            "seq_len": int(self.store.seq_len),
            "sample_stride_hours": self.sample.train_stride_hours,
            "target_transform": self.sample.target_transform,
            "n_sections": self.n_sections,
            "n_members": int(len(self.mem_row)),
            "n_members_valid": int(self.mem_valid.sum()),
            "members_valid_ratio": float(self.mem_valid.mean()) if len(self.mem_valid) else None,
            "members_per_section_median": float(np.median(np.diff(self.sec_ptr))) if self.n_sections else None,
            "n_folds": len(self.folds),
        }
