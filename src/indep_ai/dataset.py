"""【独立 AI 线 · 数据集】4H 决策时钟、168h 因果特征、24H 含资金费标签、12 折严格 Purged 切分与样本盘点
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 2.3 ~ 2.5）。

决策时钟与输入窗口
------------------
每 4 小时 UTC 整点 ``t`` 是一个决策时点；样本 ``(t, 合约 i)`` 的输入窗口是 ``t`` 之前已闭合的 168 根 1H K 线
``[t - 168h, t - 1h]``，**只读这 168 根，绝不读取 ``t`` 及之后的任何字段**（窗口第一根的前一根 ``t - 169h`` 也在窗口之外，
不读取，所以它的 ``r_1h`` 记 0.0）。入窗资格：窗口内有效 K 线数 ``>= 152`` 且最后一根 ``t - 1h`` 有效。

* **序列通道** ``[6, 168]``（规格书 2.3 (a)）：``r_1h``、``hl_range``、``log_qvol_rel``、``taker_imb``、``funding_rate``、
  ``valid_mask``；缺失槽位一律 0.0 并由 ``valid_mask = 0`` 标记，**绝不后向填充**；
* **同源表格特征** 28 维（规格书 2.3 (b)），全部由同一个窗口的逐槽位数组做尾部求和得到。

表格特征里规格书只给了名字的三项，工程口径如下（请研发团队确认）：
* ``qvol_rel_4h`` / ``qvol_rel_24h``：最近 4 / 24 个有效槽位上通道 ``log_qvol_rel`` 的均值（对数成交额相对 168h 均值的超额）；
* ``qvol_rel_24h_std``：最近 24 个有效槽位上通道 ``log_qvol_rel`` 的样本标准差。

标签
----
``y = open[t + 24h] / open[t] - 1 - Σ_{h ∈ [t, t+24h)} funding[h]``：持有 1 单位永续多仓 24 小时的真实收益
（多头在正费率下付息，所以减去资金费）。``t`` 或 ``t + 24h`` 的 K 线无效时标签为 NaN，只从拟合 / 验证样本里剔除；
**测试段交易回放不因标签缺失剔除标的**。资金费只在结算小时的 K 线有效时计入（与回测引擎同一规则）。

训练目标的口径 ``window.label_mode``（阶段十新增，默认 ``absolute``；docs/PHASE10_AI_R15_SPEC.md 1.1）
----------------------------------------------------------------------------------------
* ``absolute``：阶段九原口径，训练与早停直接用 ``y``；
* ``cs_residual``：在每个 4H 决策时点 ``t`` 内部，对当月币池中全部有有效标签的合约 ``S_t``（``|S_t| >= 2``，否则该时点全部记 NaN）
  做单时间戳横截面去均值 ``y_res = y - mean(y over S_t)``；训练与早停用截断到 ``±label_clip`` 的残差，样本外诊断（RankIC / RMSE）
  与逐小时交易账本仍用未截断的真实价格与真实资金费率。残差只由同一时刻 ``t`` 的币池成员算出，绝不跨时间戳汇总。
  ``SampleTable.y`` 始终是绝对标签，残差放在 ``SampleTable.y_residual``，拟合 / 早停取 :attr:`SampleTable.y_fit`。

12 折严格 Purged 滚动切分
------------------------
每 3 个自然月一折；第 k 折的测试段 ``[T_test, T_end]``，验证段 ``[T_test - 30 天, T_test - 24h]``，拟合段从固定的
``fit_start``（2023-05-01）到 ``T_val - 24h``。于是每个拟合 / 验证标签的右端 ``t + 24h`` 都不晚于下一分区的起点，
同一时刻的全部币种只落在唯一分区。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ..config import UTC
from ..judge.splitter import add_months
from .universe import (
    DENSE_COLUMNS, HOUR, REASON_ADV, REASON_LISTING, REASON_MISSING, REASON_NONE, REASON_RANK, DensePanel, UniverseResult,
    pool_shortfall,
)

N_CHANNELS = 6
TABLE_FEATURES: tuple[str, ...] = (
    "ret_4h", "ret_12h", "ret_24h", "ret_72h", "ret_168h",
    "vol_12h", "vol_24h", "vol_72h", "vol_168h",
    "mom_vol_24h", "mom_vol_72h", "mom_vol_168h",
    "hl_mean_12h", "hl_mean_24h", "hl_mean_168h",
    "qvol_rel_4h", "qvol_rel_24h", "qvol_rel_24h_std",
    "taker_imb_4h", "taker_imb_12h", "taker_imb_24h", "taker_imb_72h", "taker_imb_168h",
    "fund_sum_24h", "fund_sum_72h", "fund_sum_168h", "fund_last_nonzero",
    "pos_in_168h",
)
N_FEATURES = len(TABLE_FEATURES)
LABEL_ABSOLUTE, LABEL_RESIDUAL = "absolute", "cs_residual"  # window.label_mode
LABEL_MODES: tuple[str, ...] = (LABEL_ABSOLUTE, LABEL_RESIDUAL)
MIN_CS_MEMBERS = 2  # 单时间戳去均值（标签或预测）要求的最少成员数，不足时该时点不参与
SPLIT_NONE, SPLIT_FIT, SPLIT_VAL, SPLIT_TEST = 0, 1, 2, 3
SPLIT_NAMES: dict[int, str] = {SPLIT_NONE: "none", SPLIT_FIT: "fit", SPLIT_VAL: "val", SPLIT_TEST: "test"}


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowParams:
    """输入窗口、标签与各通道预截断范围（规格书 2.3 / 2.4 的锁定常数）。"""

    window_bars: int = 168
    min_valid_bars: int = 152
    decision_hours: int = 4
    hold_hours: int = 24
    label_clip: float = 0.25
    clip_r_1h: float = 0.25
    clip_hl_range: float = 0.30
    clip_log_qvol: float = 6.0
    clip_taker_imb: float = 1.0
    clip_funding: float = 0.005
    std_eps: float = 1e-8
    std_clip: float = 5.0
    table_clip: float = 5.0
    mom_eps: float = 1e-6
    pos_eps: float = 1e-8
    label_mode: str = LABEL_ABSOLUTE

    def __post_init__(self) -> None:
        if self.label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode 只能是 {LABEL_MODES} 之一，得到 {self.label_mode!r}")
        if self.window_bars < 2 or not 1 <= self.min_valid_bars <= self.window_bars:
            raise ValueError("需要 window_bars >= 2 且 1 <= min_valid_bars <= window_bars")
        if self.decision_hours < 1 or 24 % self.decision_hours:
            raise ValueError("decision_hours 必须能整除 24 小时")
        if self.hold_hours < 1:
            raise ValueError("hold_hours 必须 >= 1")
        if min(self.label_clip, self.clip_r_1h, self.clip_hl_range, self.clip_log_qvol, self.clip_taker_imb, self.clip_funding) <= 0:
            raise ValueError("截断范围必须 > 0")


@dataclass(frozen=True)
class FoldParams:
    """12 折滚动切分（规格书 2.5）。"""

    fit_start: datetime = datetime(2023, 5, 1, tzinfo=UTC)
    oos_start: datetime = datetime(2023, 12, 1, tzinfo=UTC)
    oos_end: datetime = datetime(2026, 11, 30, 23, tzinfo=UTC)
    test_months: int = 3
    n_folds: int = 12
    val_days: int = 30
    purge_hours: int = 24

    def __post_init__(self) -> None:
        if min(self.test_months, self.n_folds, self.val_days, self.purge_hours) < 1:
            raise ValueError("test_months / n_folds / val_days / purge_hours 必须 >= 1")


@dataclass(frozen=True)
class Fold:
    """一折的三个分区（决策时点的闭区间）。"""

    index: int
    test_start: datetime  # 含
    test_end: datetime  # 含：该折最后一个决策时点
    val_start: datetime  # 含
    val_end: datetime  # 含：= test_start - purge_hours
    fit_start: datetime  # 含：固定为 FoldParams.fit_start
    fit_end: datetime  # 含：= val_start - purge_hours


def _shift_months(ts: datetime, delta: int) -> datetime:
    """``ts`` 平移 ``delta`` 个自然月（日与时刻不变）。"""
    year, month = add_months(ts.year, ts.month, delta)
    return ts.replace(year=year, month=month)


def build_folds(params: FoldParams) -> list[Fold]:
    """``n_folds`` 折，每折 ``test_months`` 个自然月，恰好铺满 ``[oos_start, oos_end]``；不铺满时直接报错。"""
    purge = timedelta(hours=params.purge_hours)
    folds: list[Fold] = []
    for k in range(params.n_folds):
        test_start = _shift_months(params.oos_start, k * params.test_months)
        next_start = _shift_months(params.oos_start, (k + 1) * params.test_months)
        test_end = min(next_start - HOUR, params.oos_end)
        if not test_start <= test_end < next_start:
            raise ValueError(f"第 {k} 折的测试段 [{test_start}, {test_end}] 不落在其自然月内")
        val_start = test_start - timedelta(days=params.val_days)
        folds.append(
            Fold(
                index=k, test_start=test_start, test_end=test_end, val_start=val_start, val_end=test_start - purge,
                fit_start=params.fit_start, fit_end=val_start - purge,
            )
        )
    if folds[-1].test_end != params.oos_end:
        raise ValueError(
            f"n_folds × test_months = {params.n_folds * params.test_months} 个月铺不满样本外窗口 [{params.oos_start}, {params.oos_end}]"
        )
    if params.fit_start > folds[0].fit_end:
        raise ValueError(f"fit_start {params.fit_start} 晚于首折拟合段终点 {folds[0].fit_end}，首折没有拟合样本")
    return folds


def fold_row(fold: Fold) -> dict[str, str]:
    """一折的起止时刻（ISO 串），供盘点报告与汇总 JSON 使用。"""
    return {name: getattr(fold, name).isoformat() for name in ("test_start", "test_end", "val_start", "val_end", "fit_start", "fit_end")}


@dataclass(frozen=True)
class FoldFit:
    """一折训练的产物：测试段预测（与测试行下标对齐）、训练诊断，以及可保存的网络本身（表格模型为 None）。"""

    pred_test: np.ndarray
    info: dict[str, Any]
    model: object = None


# --------------------------------------------------------------------------------------
# 候选样本与特征
# --------------------------------------------------------------------------------------
@dataclass
class SampleTable:
    """全部候选样本 ``(决策时点, 合约)`` 的一张表（按时间、合约升序）。"""

    symbols: tuple[str, ...]
    start: datetime  # 稠密面板的第 0 小时
    month_starts: tuple[datetime, ...]
    symbol_idx: np.ndarray  # [n] int32：合约在稠密面板里的下标
    hour_idx: np.ndarray  # [n] int64：决策时点在稠密面板小时轴上的下标
    month_idx: np.ndarray  # [n] int32：决策时点所在月份在 month_starts 里的下标
    n_valid: np.ndarray  # [n] 输入窗口内的有效 K 线数（窗口不完整时为 0）
    eligible: np.ndarray  # [n] 入窗资格
    y: np.ndarray  # [n] 24H 含资金费持有收益（缺失或不合格时为 NaN）
    sigma_day: np.ndarray  # [n] 过去 72h 已实现波动折算的日波动（未截断；不合格样本为 NaN）
    seq: np.ndarray  # [n, 6, L] float32：未标准化的原始序列通道（不合格样本全 0）
    tab: np.ndarray  # [n, 28] float64：同源表格特征（不合格样本全 NaN）
    y_residual: np.ndarray | None = None  # [n] 或 None：cs_residual 标签（单时间戳去均值；absolute 模式为 None）

    @property
    def n(self) -> int:
        return int(self.hour_idx.size)

    @property
    def y_fit(self) -> np.ndarray:
        """拟合 / 早停用的训练目标：``absolute`` 模式就是 ``y`` 本身，``cs_residual`` 模式是残差标签。"""
        return self.y if self.y_residual is None else self.y_residual

    def time_of(self, row: int) -> datetime:
        return self.start + int(self.hour_idx[row]) * HOUR


def candidate_pairs(
    dense: DensePanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, decision_hours: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[datetime, ...]]:
    """``[first, last]`` 内每个 4H 决策时点 × 当月币池成员的全部候选样本 ``(合约下标, 小时下标, 月份下标), 月初列表``。"""
    stamps = tuple(sorted(pools))
    if not stamps:
        raise ValueError("币池为空：没有任何月初刷新时刻")
    clock = np.arange(dense.hour_index(first), dense.hour_index(last) + 1)
    clock = clock[((dense.start.hour + clock) % decision_hours) == 0]
    month_of = np.searchsorted(np.array([dense.hour_index(stamp) for stamp in stamps]), clock, side="right") - 1
    if clock.size and month_of.min() < 0:
        raise ValueError("币池没有覆盖到第一个决策时点所在的月份")
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
    syms, hours, months = [], [], []
    for m, stamp in enumerate(stamps):
        rows = np.flatnonzero(month_of == m)
        members = [index_of[s] for s in pools[stamp] if s in index_of]
        if rows.size == 0 or not members:
            continue
        hours.append(np.repeat(clock[rows], len(members)))
        syms.append(np.tile(np.array(members, dtype=np.int64), rows.size))
        months.append(np.full(rows.size * len(members), m, dtype=np.int32))
    if not hours:
        empty = np.array([], dtype=np.int64)
        return empty.astype(np.int32), empty, np.array([], dtype=np.int32), stamps
    return np.concatenate(syms), np.concatenate(hours), np.concatenate(months), stamps


def _window(arr: np.ndarray, sym: np.ndarray, hour: np.ndarray, length: int) -> np.ndarray:
    """每个样本的输入窗口 ``[hour - length, hour)``，形状 ``[n, length]``。"""
    view = np.lib.stride_tricks.sliding_window_view(arr, length, axis=1)
    return view[sym, hour - length]


def _tail_stats(x: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """最近 ``k`` 个槽位里有效槽位上的 ``(和, 平方和, 个数)``。"""
    tail, on = x[:, -k:], mask[:, -k:]
    return (tail * on).sum(1), (tail * tail * on).sum(1), on.sum(1)


def _tail_mean(x: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    total, _, count = _tail_stats(x, mask, k)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _sample_std(total: np.ndarray, total_sq: np.ndarray, count: np.ndarray) -> np.ndarray:
    """由 ``(和, 平方和, 个数)`` 得样本标准差（ddof=1）；有效个数不足 2 时为 NaN。"""
    out = np.full(total.shape, np.nan)
    ok = count >= 2
    out[ok] = np.sqrt(np.maximum((total_sq[ok] - total[ok] ** 2 / count[ok]) / (count[ok] - 1), 0.0))
    return out


def window_features(
    dense: DensePanel, sym: np.ndarray, hour: np.ndarray, params: WindowParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """入窗样本的 ``(seq, tab, sigma_day)``：原始序列通道 ``[n, 6, L]``、28 维表格特征 ``[n, 28]``、未截断的日波动 ``[n]``。

    调用方须先确认入窗资格（窗口完整、有效 K 线达标且最后一根有效）；全部计算只用 ``[hour - L, hour)`` 的槽位。
    """
    length, n = params.window_bars, sym.size
    m = _window(dense.valid, sym, hour, length).astype(np.float64)
    close, high, low = (_window(getattr(dense, name), sym, hour, length) for name in ("close", "high", "low"))
    qv, tb, fr = (_window(getattr(dense, name), sym, hour, length) for name in DENSE_COLUMNS[6:])
    on = m > 0
    r = np.zeros_like(m)
    r[:, 1:] = np.where(on[:, 1:] & on[:, :-1], np.log(close[:, 1:] / close[:, :-1]), 0.0)  # 窗口第一根：前一根在窗口外，记 0
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where(on, (high - low) / close, 0.0)
        lv = np.where(on, np.log(qv + 1.0), 0.0)
        ti = np.where(on, 2.0 * tb / qv - 1.0, 0.0)
    fd = np.where(on, fr, 0.0)
    count = m.sum(1)
    lq = np.where(on, lv - (lv.sum(1) / np.maximum(count, 1))[:, None], 0.0)  # 对数成交额相对窗口内有效均值的超额

    def tail(x: np.ndarray, k: int) -> np.ndarray:
        return x[:, length - k:].sum(1)

    feats: dict[str, np.ndarray] = {}
    vols: dict[int, np.ndarray] = {}
    for k in (4, 12, 24, 72, 168):
        feats[f"ret_{k}h"] = np.where(on[:, -1], tail(r, k), np.nan)  # 窗口末尾无有效价时为 NaN
    for k in (12, 24, 72, 168):
        vols[k] = feats[f"vol_{k}h"] = _sample_std(*_tail_stats(r, m, k))
    for k in (24, 72, 168):
        feats[f"mom_vol_{k}h"] = feats[f"ret_{k}h"] / (vols[k] * math.sqrt(k) + params.mom_eps)
    for k in (12, 24, 168):
        feats[f"hl_mean_{k}h"] = _tail_mean(hl, m, k)
    feats["qvol_rel_24h_std"] = _sample_std(*_tail_stats(lq, m, 24))
    for k in (4, 24):
        feats[f"qvol_rel_{k}h"] = _tail_mean(lq, m, k)
    qv0 = np.where(on, qv, 0.0)
    for k in (4, 12, 24, 72, 168):  # 各子窗内成交额加权的主动买卖失衡
        denom = tail(qv0, k)
        feats[f"taker_imb_{k}h"] = np.where(denom > 0, 2.0 * tail(ti * qv0, k) / denom - 1.0, np.nan)
    for k in (24, 72, 168):
        feats[f"fund_sum_{k}h"] = tail(fd, k)
    nonzero = fd != 0
    feats["fund_last_nonzero"] = np.where(
        nonzero.any(1), fd[np.arange(n), length - 1 - np.argmax(nonzero[:, ::-1], axis=1)], 0.0
    )  # 168h 内最近一次非零资金费率，无则 0.0
    low_min = np.where(on, low, np.inf).min(1)  # 窗口内有效 K 线的最高 / 最低（缺线槽位不参与：ndarray.min 会传播 NaN）
    high_max = np.where(on, high, -np.inf).max(1)
    feats["pos_in_168h"] = np.where(on[:, -1], (close[:, -1] - low_min) / (high_max - low_min + params.pos_eps), np.nan)
    tab = np.column_stack([feats[name] for name in TABLE_FEATURES])
    seq = np.stack(
        [
            np.clip(r, -params.clip_r_1h, params.clip_r_1h), np.clip(hl, 0.0, params.clip_hl_range),
            np.clip(lq, -params.clip_log_qvol, params.clip_log_qvol), np.clip(ti, -params.clip_taker_imb, params.clip_taker_imb),
            np.clip(fd, -params.clip_funding, params.clip_funding), m,
        ],
        axis=1,
    ).astype(np.float32)
    return seq, tab, vols[72] * math.sqrt(24.0)

# --------------------------------------------------------------------------------------
# 标签与样本表
# --------------------------------------------------------------------------------------
def forward_labels(dense: DensePanel, sym: np.ndarray, hour: np.ndarray, hold_hours: int) -> np.ndarray:
    """24H 含资金费持有收益 ``open[t + H] / open[t] - 1 - Σ f``；``t`` 或 ``t + H`` 的 K 线无效（或越出面板）时为 NaN。"""
    inside = hour + hold_hours < dense.n_hours
    exit_hour = np.where(inside, hour + hold_hours, 0)
    entry, exit_ = dense.open[sym, hour], dense.open[sym, exit_hour]
    cum = dense.cum_funding
    funding = cum[sym, np.maximum(exit_hour - 1, 0)] - np.where(hour >= 1, cum[sym, np.maximum(hour - 1, 0)], 0.0)
    ok = inside & (entry > 0) & (exit_ > 0)  # 无效 K 线的开盘价为 NaN，比较结果为 False
    return np.where(ok, exit_ / entry - 1.0 - funding, np.nan)


def residual_labels(hour_idx: np.ndarray, y: np.ndarray, min_members: int = MIN_CS_MEMBERS) -> np.ndarray:
    """``cs_residual`` 标签（规格书 1.1）：同一决策时点内对全部有效标签去均值，``y_res = y - fsum(y over S_t) / |S_t|``。

    行须按决策时点升序排列（同一时点的合约相邻）。某个时点的有效标签不足 ``min_members`` 个时，该时点全部记 NaN；
    标签本来缺失（不合格样本、``t`` 或 ``t + 24h`` 缺线）的行同样是 NaN。只用同一时刻 ``t`` 的成员，绝不跨时间戳汇总。
    """
    hour_idx, y = np.asarray(hour_idx), np.asarray(y, dtype=np.float64)
    if hour_idx.ndim != 1 or y.shape != hour_idx.shape:
        raise ValueError("hour_idx 必须是一维数组，且与 y 同形")
    if hour_idx.size and np.any(hour_idx[1:] < hour_idx[:-1]):
        raise ValueError("样本必须按决策时点升序排列（同一时点的合约相邻）")
    out = np.full(y.shape, np.nan)
    if not hour_idx.size:
        return out
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    for start, stop in zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True):
        block = y[start:stop]
        members = np.flatnonzero(np.isfinite(block))
        if members.size < min_members:
            continue
        mean = math.fsum(block[members]) / members.size
        out[start + members] = block[members] - mean
    return out


def build_samples(
    dense: DensePanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, params: WindowParams
) -> SampleTable:
    """``[first, last]`` 内全部候选样本的特征、标签与入窗资格。``cs_residual`` 模式另算残差标签 ``y_residual``（``y`` 仍是绝对标签）。"""
    sym, hour, month, stamps = candidate_pairs(dense, pools, first, last, params.decision_hours)
    n, length = sym.size, params.window_bars
    full = hour >= length
    end = np.maximum(hour - 1, 0)
    n_valid = np.zeros(n, dtype=np.int64)
    inner = end - length >= 0
    n_valid[full] = dense.cum_valid[sym[full], end[full]] - np.where(
        inner[full], dense.cum_valid[sym[full], np.maximum(end[full] - length, 0)], 0
    )
    eligible = full & (n_valid >= params.min_valid_bars) & dense.valid[sym, end]
    seq = np.zeros((n, N_CHANNELS, length), dtype=np.float32)
    tab = np.full((n, N_FEATURES), np.nan)
    sigma, y = np.full(n, np.nan), np.full(n, np.nan)
    rows = np.flatnonzero(eligible)
    if rows.size:
        seq[rows], tab[rows], sigma[rows] = window_features(dense, sym[rows], hour[rows], params)
        y[rows] = forward_labels(dense, sym[rows], hour[rows], params.hold_hours)
    residual = residual_labels(hour, y) if params.label_mode == LABEL_RESIDUAL else None
    return SampleTable(
        symbols=dense.symbols, start=dense.start, month_starts=stamps, symbol_idx=sym.astype(np.int32), hour_idx=hour,
        month_idx=month, n_valid=n_valid, eligible=eligible, y=y, sigma_day=sigma, seq=seq, tab=tab, y_residual=residual,
    )


# --------------------------------------------------------------------------------------
# 切分与折内因果标准化
# --------------------------------------------------------------------------------------
def _hours(start: datetime, ts: datetime) -> int:
    return int((ts - start) / HOUR)


def split_codes(table: SampleTable, folds: list[Fold]) -> np.ndarray:
    """``[n, n_folds]`` 的分区代码（:data:`SPLIT_NONE` / FIT / VAL / TEST）；同一时刻的全部币种只落在唯一分区。"""
    codes = np.zeros((table.n, len(folds)), dtype=np.int8)
    ranges = ("fit", "val", "test")
    for k, fold in enumerate(folds):
        for code, name in zip((SPLIT_FIT, SPLIT_VAL, SPLIT_TEST), ranges, strict=True):
            low, high = _hours(table.start, getattr(fold, f"{name}_start")), _hours(table.start, getattr(fold, f"{name}_end"))
            codes[(table.hour_idx >= low) & (table.hour_idx <= high), k] = code
    return codes


def split_indices(table: SampleTable, codes: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """第 ``fold`` 折的 ``(fit, val, test)`` 行下标：拟合 / 验证只收训练目标有效（``y_fit`` 有限）的入窗样本，测试段收全部入窗样本（标签可缺）。"""
    column = codes[:, fold]
    labeled = table.eligible & np.isfinite(table.y_fit)
    return (
        np.flatnonzero((column == SPLIT_FIT) & labeled),
        np.flatnonzero((column == SPLIT_VAL) & labeled),
        np.flatnonzero((column == SPLIT_TEST) & table.eligible),
    )


def seq_statistics(seq: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """折内标准化的 ``(mu, sigma)``：只看 ``rows``（拟合段）上 ``valid_mask == 1`` 的元素，逐通道估计均值与总体标准差。

    ``valid_mask`` 通道（第 5 通道）不标准化：``mu = 0``、``sigma = 1``。
    """
    mu, sigma = np.zeros(N_CHANNELS), np.ones(N_CHANNELS)
    on = seq[rows, N_CHANNELS - 1, :] > 0.5
    count = int(on.sum())
    if count == 0:
        raise ValueError("拟合段没有任何有效槽位，无法估计标准化统计量")
    for c in range(N_CHANNELS - 1):
        x = seq[rows, c, :].astype(np.float64)
        mu[c] = (x * on).sum() / count
        sigma[c] = math.sqrt(max((x * x * on).sum() / count - mu[c] ** 2, 0.0))
    return mu, sigma


def standardize_seq(seq: np.ndarray, mu: np.ndarray, sigma: np.ndarray, params: WindowParams) -> np.ndarray:
    """按给定的 ``(mu, sigma)`` 标准化序列通道：``clip((x - mu) / (sigma + eps), ±clip)``；缺失槽位保持 0.0，``valid_mask`` 不变。"""
    out = np.empty_like(seq)
    on = seq[:, N_CHANNELS - 1, :] > 0.5
    for c in range(N_CHANNELS - 1):
        x = (seq[:, c, :].astype(np.float64) - mu[c]) / (sigma[c] + params.std_eps)
        out[:, c, :] = np.clip(x, -params.std_clip, params.std_clip) * on
    out[:, N_CHANNELS - 1, :] = seq[:, N_CHANNELS - 1, :]
    return out


@dataclass(frozen=True)
class TableScaler:
    """B1 岭回归的折内预处理：中位数填补 NaN + 均值方差标准化 + 截断（统计量只来自拟合段）。"""

    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    clip: float

    @classmethod
    def fit(cls, tab: np.ndarray, rows: np.ndarray, clip: float) -> TableScaler:
        x = tab[rows]
        if x.shape[0] == 0:
            raise ValueError("拟合段为空，无法估计预处理统计量")
        with np.errstate(all="ignore"):
            median = np.nan_to_num(np.nanmedian(x, axis=0), nan=0.0)  # 整列都缺失时中位数记 0
            filled = np.where(np.isnan(x), median, x)
            std = filled.std(axis=0)
        return cls(median=median, mean=filled.mean(axis=0), std=np.where(std > 0, std, 1.0), clip=clip)

    def transform(self, tab: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(tab), self.median, tab)
        return np.clip((filled - self.mean) / self.std, -self.clip, self.clip)

# --------------------------------------------------------------------------------------
# 样本盘点
# --------------------------------------------------------------------------------------
REASON_KEYS: dict[str, str] = {
    REASON_LISTING: "removed_listing", REASON_MISSING: "removed_missing", REASON_ADV: "removed_adv",
    REASON_RANK: "removed_rank", REASON_NONE: "removed_no_candidate",
}
SPLIT_KEYS: tuple[tuple[str, str], ...] = (("fit", "拟合"), ("val", "验证"), ("test", "测试"))


def sample_inventory(
    table: SampleTable, universe: UniverseResult, folds: list[Fold], window: WindowParams, top_n: int
) -> dict:
    """逐折样本盘点（单位是币种窗口 = ``(决策时点, 合约)`` 对）。每个分区的漏斗恒等式::

        上限 (分区 4H 时点数 × top_n) + 隔离带 (时点数 × top_n)
          = 实际使用 + 币池空位 (上市不足 / 缺线超标 / 成交额不足 / 名次不够 / 没有候选)
            + 入窗不合格 (缺线超标) + 标签缺失 + 24h 跨界隔离

    * 币池空位按「分区时点 ∪ 隔离带时点」统计；「24h 跨界隔离」是隔离带 ``(分区末, 下一分区起点)`` 里的全部币种窗口
      （只有拟合 / 验证段有，测试段恒为 0）；
    * 测试段不因标签缺失剔除标的，「标签缺失」在测试段恒为 0；拟合 / 验证段的「实际使用」按训练目标
      :attr:`SampleTable.y_fit` 是否有效来数（``cs_residual`` 模式下，单时间戳成员不足 2 个的时点整体记「标签缺失」，
      与 :func:`split_indices` 同一口径）；
    * ``identity_error`` 是恒等式两边的差，按构造恒为 0（不为 0 说明样本表没有覆盖全部决策时点，直接报错）。

    ``table`` 须覆盖 ``[fit_start, oos_end]`` 内的全部决策时点。
    """
    pools, frame = universe.pools, universe.frame
    stamps = tuple(sorted(pools))
    starts = np.array([_hours(table.start, stamp) for stamp in stamps])
    members = np.array([len(pools[stamp]) for stamp in stamps])
    parts = [frame.filter(frame["month_start"] == stamp) for stamp in stamps]
    shortfall = {key: np.array([pool_shortfall(part, top_n)[reason] for part in parts]) for reason, key in REASON_KEYS.items()}
    month_info = [
        {
            "month_start": stamp.isoformat(), "candidates": int(part.height), "qualified": int(part["qualified"].sum()),
            "members": int(members[k]), **{key: int(shortfall[key][k]) for key in shortfall},
        }
        for k, (stamp, part) in enumerate(zip(stamps, parts, strict=True))
    ]
    step = window.decision_hours
    hour = table.hour_idx

    def block(low: datetime, high: datetime, *, keep_unlabeled: bool, gap_end: datetime | None) -> dict:
        first, last = _hours(table.start, low), _hours(table.start, high)
        grid = np.arange(first, last + 1, step)
        gap = np.arange(last + step, _hours(table.start, gap_end), step) if gap_end is not None else np.array([], dtype=np.int64)
        month = np.searchsorted(starts, np.concatenate([grid, gap]), side="right") - 1
        rows = (hour >= first) & (hour <= last)
        eligible = rows & table.eligible
        used = eligible if keep_unlabeled else eligible & np.isfinite(table.y_fit)
        in_split = month[: grid.size]
        out: dict = {
            "start": low.isoformat(), "end": high.isoformat(), "n_clock": int(grid.size),
            "pool_size_avg": float(members[in_split].mean()) if grid.size else None,
            "upper_bound": int(grid.size * top_n),
            "pool_slots": int(members[in_split].sum()),
            **{key: int(values[month].sum()) for key, values in shortfall.items()},
            "removed_window_invalid": int((rows & ~table.eligible).sum()),
            "removed_label_missing": 0 if keep_unlabeled else int((eligible & ~np.isfinite(table.y_fit)).sum()),
            "n_sections": int(np.unique(hour[used]).size), "n_windows": int(used.sum()),
            "n_purge_clock": int(gap.size),
            "removed_purge": int(((hour >= gap[0]) & (hour <= gap[-1])).sum()) if gap.size else 0,
        }
        removed = sum(out[key] for key in ("removed_purge", "removed_window_invalid", "removed_label_missing", *shortfall))
        out["identity_error"] = out["upper_bound"] + out["n_purge_clock"] * top_n - out["n_windows"] - removed
        if out["identity_error"] != 0:
            raise ValueError(f"[{low} ~ {high}] 的样本漏斗不闭合（差 {out['identity_error']}）：样本表没有覆盖全部决策时点")
        return out

    rows_out: list[dict] = []
    count_keys = ("n_clock", "upper_bound", "pool_slots", *REASON_KEYS.values(), "removed_window_invalid", "removed_label_missing",
                  "n_purge_clock", "removed_purge", "n_sections", "n_windows")
    for fold in folds:
        splits = {
            "fit": block(fold.fit_start, fold.fit_end, keep_unlabeled=False, gap_end=fold.val_start),
            "val": block(fold.val_start, fold.val_end, keep_unlabeled=False, gap_end=fold.test_start),
            "test": block(fold.test_start, fold.test_end, keep_unlabeled=True, gap_end=None),
        }
        in_test = [info for info, stamp in zip(month_info, stamps, strict=True) if fold.test_start <= stamp <= fold.test_end]
        sizes = [info["members"] for info in in_test]
        rows_out.append({
            "fold_id": fold.index, **fold_row(fold), "splits": splits, "n_test_months": len(in_test),
            "candidates_avg": float(np.mean([info["candidates"] for info in in_test])),
            "qualified_avg": float(np.mean([info["qualified"] for info in in_test])),
            "members_avg": float(np.mean(sizes)), "members_min": int(min(sizes)), "members_max": int(max(sizes)),
        })
    totals = {
        name: {key: int(sum(row["splits"][name][key] for row in rows_out)) for key in count_keys}
        | {"pool_size_avg": _weighted_pool_avg(rows_out, name)}
        for name, _ in SPLIT_KEYS
    }
    return {"folds": rows_out, "months": month_info, "totals": totals}


def _weighted_pool_avg(rows: list[dict], name: str) -> float | None:
    """按 4H 时点数加权的平均币池大小。"""
    clocks = sum(row["splits"][name]["n_clock"] for row in rows)
    slots = sum(row["splits"][name]["pool_slots"] for row in rows)
    return slots / clocks if clocks else None

__all__ = [
    "LABEL_ABSOLUTE", "LABEL_MODES", "LABEL_RESIDUAL", "MIN_CS_MEMBERS", "N_CHANNELS", "N_FEATURES", "REASON_KEYS", "SPLIT_FIT",
    "SPLIT_KEYS", "SPLIT_NAMES", "SPLIT_NONE", "SPLIT_TEST", "SPLIT_VAL", "TABLE_FEATURES", "Fold", "FoldParams", "SampleTable",
    "TableScaler", "WindowParams", "build_folds", "build_samples", "candidate_pairs", "fold_row", "forward_labels", "residual_labels",
    "sample_inventory", "split_codes", "split_indices", "seq_statistics", "standardize_seq", "window_features",
]