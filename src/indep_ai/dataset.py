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
  与逐小时交易账本仍用未截断的真实价格与真实资金费。残差只由同一时刻 ``t`` 的币池成员算出，绝不跨时间戳汇总。
  ``SampleTable.y`` 始终是绝对标签，残差放在 ``SampleTable.y_residual``，拟合 / 早停取 :attr:`SampleTable.y_fit`。
* ``cs_rank_gauss``（阶段十三-A，docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 3）：同一决策时点内把有效标签映射成均匀分位
  ``u = (平均名次 − 0.5) / n``，再经截断标准正态分位函数 ``clip(Φ⁻¹(u), ±2.5)``（:func:`rank_gauss_labels`）；折内的缩放
  （fit 段标签横截面标准差的中位数，:func:`rank_gauss_scale`）由 :func:`src.indep_ai.pipeline.fit_fold` 按折乘上。
* ``cs_vol_orth``（阶段三十四 Track 2 开关 B，docs/PHASE34_REGISTER.md 口径 K34-4）：在每个决策时点 ``t`` 内，仅对 ``y_res`` 有效且 ``vol_168h``
  有限的样本集合 ``S_t`` 做对波动率的截面正交化 ``y⊥ = r̃ − γ̂_t ṽ``（:func:`vol_orth_labels`；``|S_t| < 4`` 或 ``Σṽ² <= 1e-12`` 的时点退回标准
  ``y_res``）。``y`` 与 ``y_residual`` 保持原始口径，``y⊥`` 放在 ``SampleTable.y_vol_orth``，拟合 / 早停取 :attr:`SampleTable.y_fit`。

阶段十三-A 的扩展（开关默认关闭，全关时与阶段十二逐位一致）
--------------------------------------------------------------
* **训练 / 交易币池解耦**（``universe.train_top_n`` / ``train_min_adv_usd``）：样本表按训练池铺行，``SampleTable.in_trade_pool``
  标记每一行是否在交易池内；测试段只对交易池内的行出预测（:func:`split_indices`），拟合 / 验证段用全部行；
* **扩展特征**（``window.extended_features``）：在 28 维之后追加 20 维（:data:`AUX_FEATURES`）——相对 BTC 的 4 维、同一决策时点
  截面内的百分位排名 6 维、来自扩展面板 ``aux_panel`` 的溢价 / 基差 4 维与 5m 微结构聚合 6 维；aux 只读 ``[t − 168h, t − 1h]``
  （:class:`AuxPanel`、:func:`extended_features`、:func:`cross_section_ranks`），缺失原样留 NaN。

阶段十三-A2 的三个默认关闭开关（docs/PHASE13A2_SPEC.md 第 2 节；全关时与阶段十三-A 逐位一致）
----------------------------------------------------------------------------------------
* **滑动训练窗**（``folds.rolling_fit_months``）：第 k 折的拟合段起点 = ``max(folds.fit_start, val_start − M 个自然月)``（:func:`build_folds`），
  历史不足 M 个月的折自然截断在 ``folds.fit_start``；拟合段右端与验证段不变；
* **训练池分层样本加权**（``universe.train_tier_weights``）：:class:`SampleTable.in_trade_pool` 为真的行（当月因果 Top-20 交易池成员）权重
  ``trade_pool``，只在训练扩展池里的行权重 ``extra_pool``；拟合段与早停验证段同权（:func:`src.indep_ai.models_tree`）；
* **扩展特征分组**（``window.extended_feature_groups``）：只追加 :data:`AUX_GROUPS` 里选中的维度组（:func:`extended_names`），留下的列与 20 维全开时逐位相同。

截面 Z-score 信号（``trading.signal_mode: cs_zscore``）沿用阶段十二-A 已落地的实现（:func:`src.indep_ai.backtester.zscore_scores`）。


12 折严格 Purged 滚动切分
------------------------
每 3 个自然月一折；第 k 折的测试段 ``[T_test, T_end]``，验证段 ``[T_test - 30 天, T_test - 24h]``，拟合段从固定的
``fit_start``（2023-05-01）到 ``T_val - 24h``。于是每个拟合 / 验证标签的右端 ``t + 24h`` 都不晚于下一分区的起点，
同一时刻的全部币种只落在唯一分区。
"""
from __future__ import annotations

import calendar
import dataclasses
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl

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
LABEL_RANK_GAUSS = "cs_rank_gauss"  # window.label_mode（阶段十三-A 新增，默认仍是 absolute）
LABEL_VOL_ORTH = "cs_vol_orth"  # window.label_mode（阶段三十四 Track 2 开关 B 新增，默认仍是 absolute；docs/PHASE34_REGISTER.md 口径 K34-4）
LABEL_MODES: tuple[str, ...] = (LABEL_ABSOLUTE, LABEL_RESIDUAL, LABEL_RANK_GAUSS, LABEL_VOL_ORTH)
VOL_ORTH_MIN_MEMBERS, VOL_ORTH_VAR_EPS = 4, 1e-12  # cs_vol_orth：|S_t| < 4 或 Σ(v − v̄)² <= 1e-12 时退回标准 y_res；γ̂ 的分母加 1e-12
MIN_CS_MEMBERS = 2  # 单时间戳去均值（标签或预测）要求的最少成员数，不足时该时点不参与
SPLIT_NONE, SPLIT_FIT, SPLIT_VAL, SPLIT_TEST = 0, 1, 2, 3
SPLIT_NAMES: dict[int, str] = {SPLIT_NONE: "none", SPLIT_FIT: "fit", SPLIT_VAL: "val", SPLIT_TEST: "test"}
# ---- 阶段十三-A：横截面排名的参照池与 20 维扩展特征（docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 2）----
CS_RANK_TRAIN, CS_RANK_TRADE = "train", "trade"  # window.cs_rank_pool：train = 样本表在 t 时刻的全部行（训练池），trade = 只看交易池成员
CS_RANK_POOLS: tuple[str, ...] = (CS_RANK_TRAIN, CS_RANK_TRADE)
BTC_REL_FEATURES: tuple[str, ...] = ("ret_24h_rel_btc", "ret_72h_rel_btc", "ret_168h_rel_btc", "vol_24h_rel_btc")
CS_RANK_FEATURES: tuple[str, ...] = (
    "cs_rank_ret_24h", "cs_rank_ret_72h", "cs_rank_vol_24h", "cs_rank_qvol_rel_24h", "cs_rank_taker_imb_24h", "cs_rank_fund_sum_24h",
)
CS_RANK_SOURCES: tuple[str, ...] = ("ret_24h", "ret_72h", "vol_24h", "qvol_rel_24h", "taker_imb_24h", "fund_sum_24h")  # 与上一一对应
BASIS_FEATURES: tuple[str, ...] = ("basis_1h", "basis_24h_mean", "basis_72h_z", "mark_index_spread_1h")
MICRO_FEATURES: tuple[str, ...] = (
    "oi_chg_4h", "oi_chg_24h", "oi_5m_max_drop_24h", "taker_5m_tail_imb_24h", "ls_smart_retail_div_24h", "ls_top_pos_chg_24h",
)
AUX_FEATURES: tuple[str, ...] = (*BTC_REL_FEATURES, *CS_RANK_FEATURES, *BASIS_FEATURES, *MICRO_FEATURES)  # 20 维，追加在 28 维之后
# ---- 阶段十三-A2：扩展特征的四个维度组（docs/PHASE13A2_SPEC.md 2.3；window.extended_feature_groups 只选其中几组，缺省 = 全部）----
AUX_GROUPS: dict[str, tuple[str, ...]] = {"btc_rel": BTC_REL_FEATURES, "cs_rank": CS_RANK_FEATURES, "basis": BASIS_FEATURES, "micro_5m": MICRO_FEATURES}
AUX_GROUP_NAMES: tuple[str, ...] = tuple(AUX_GROUPS)  # 固定先后：btc_rel → cs_rank → basis → micro_5m（与 AUX_FEATURES 的列序一致）
AUX_GROUP_OF: dict[str, str] = {name: group for group, members in AUX_GROUPS.items() for name in members}
AUX_GROUP_LABELS: dict[str, str] = {"btc_rel": "BTC 相对强弱", "cs_rank": "横截面排名", "basis": "期现基差", "micro_5m": "5 分钟微结构"}  # 报告里的中文组名
AUX_COLUMNS: tuple[str, ...] = (
    "mark_close", "premium_close", "index_close", "m5_oi_close", "m5_oi_min_step_chg", "m5_taker_ratio_q90_q10",
    "m5_top_ls_acc_close", "m5_global_ls_acc_close", "m5_top_ls_pos_close",
)  # 进稠密数组的扩展面板列（mark_close 取自 panel，其余取自 aux_panel）
REL_VOL_CLIP = (0.1, 10.0)  # vol_24h_rel_btc 的比值截断
BASIS_CLIP = 0.05  # basis_1h / mark_index_spread_1h 的截断
Z_CLIP = 5.0  # basis_72h_z 的截断
OI_CHG_CLIP = 0.50  # oi_chg_4h / oi_chg_24h / ls_top_pos_chg_24h 的截断
GAUSS_CLIP = 2.5  # cs_rank_gauss：clip(Φ⁻¹(u), ±2.5)
FEATURE_CHUNK_ROWS = 100_000  # 表格特征按行分块计算（每行只看自己的窗口，分块不改变任何一个数）


def extended_names(groups: Sequence[str] | None = None) -> tuple[str, ...]:
    """选中的扩展特征列，固定按 :data:`AUX_FEATURES` 的先后；``groups`` 为 None（缺省）时是全部 20 维（阶段十三-A 原行为）。

    阶段十三-A2（规格书 2.3）：``groups`` 给出维度组名（:data:`AUX_GROUP_NAMES` 的子集）时只保留这些组的列——与配置里书写的先后无关，
    每一列的取值与 20 维全开时逐位相同（各列独立计算，这里只是挑列）。"""
    if groups is None:
        return AUX_FEATURES
    return tuple(name for name in AUX_FEATURES if AUX_GROUP_OF[name] in set(groups))


def feature_names(extended: bool, groups: Sequence[str] | None = None) -> tuple[str, ...]:
    """表格特征的列名：28 维，``extended`` 时另带扩展特征（``groups`` 选出的那些；缺省 20 维）。"""
    return (*TABLE_FEATURES, *extended_names(groups)) if extended else TABLE_FEATURES


def feature_width(extended: bool, groups: Sequence[str] | None = None) -> int:
    return len(feature_names(extended, groups))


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
    # ---- 阶段十三-A（默认关闭；docs/PHASE13A_AI_UPGRADE_SPEC.md 3 实验 2）----
    extended_features: bool = False  # 28 维之后另带 20 维扩展特征（需要 data.aux_panel_dir）
    cs_rank_pool: str = CS_RANK_TRAIN  # 横截面排名 6 维的参照池：train = 样本表在 t 时刻的全部行（训练池）；trade = 只看交易池成员
    # ---- 阶段十三-A2（默认关闭；docs/PHASE13A2_SPEC.md 2.3）----
    extended_feature_groups: tuple[str, ...] | None = None  # 只追加哪几个维度组（AUX_GROUP_NAMES 的非空子集）；None = 全部 4 组 20 维

    def __post_init__(self) -> None:
        if self.label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode 只能是 {LABEL_MODES} 之一，得到 {self.label_mode!r}")
        if self.cs_rank_pool not in CS_RANK_POOLS:
            raise ValueError(f"cs_rank_pool 只能是 {CS_RANK_POOLS} 之一，得到 {self.cs_rank_pool!r}")
        if self.cs_rank_pool != CS_RANK_TRAIN and not self.extended_features:
            raise ValueError("cs_rank_pool 只在 extended_features 开启时才有意义（横截面排名特征是扩展特征的一部分）")
        if self.extended_feature_groups is not None:  # 阶段十三-A2：维度组是登记过的名字、不重复、不为空，且只在扩展特征开启时有意义
            groups = self.extended_feature_groups
            if not self.extended_features:
                raise ValueError("extended_feature_groups 只在 extended_features 开启时才有意义（它是从 20 维扩展特征里挑维度组）")
            if not groups or len(set(groups)) != len(groups) or set(groups) - set(AUX_GROUP_NAMES):
                raise ValueError(f"extended_feature_groups 必须是 {AUX_GROUP_NAMES} 的非空子集（不重复），得到 {list(groups)!r}")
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
    rolling_fit_months: int | None = None  # 阶段十三-A2：滑动训练窗的月数（None = 从 fit_start 起的扩张窗，原行为）
    time_decay_half_life_days: float | None = None  # 阶段三十 Track 2：拟合段样本权重的指数时间衰减半衰期（天；None = 等权，原行为）

    def __post_init__(self) -> None:
        if min(self.test_months, self.n_folds, self.val_days, self.purge_hours) < 1:
            raise ValueError("test_months / n_folds / val_days / purge_hours 必须 >= 1")
        months = self.rolling_fit_months
        if months is not None and (isinstance(months, bool) or not isinstance(months, int) or months < 1):
            raise ValueError("rolling_fit_months 必须是 >= 1 的整数或 null（不滑动）")
        half_life = self.time_decay_half_life_days
        if half_life is not None and (isinstance(half_life, bool) or not math.isfinite(half_life) or half_life <= 0.0):
            raise ValueError("time_decay_half_life_days 必须 > 0 且有限，或为 null（等权）")


@dataclass(frozen=True)
class Fold:
    """一折的三个分区（决策时点的闭区间）。"""

    index: int
    test_start: datetime  # 含
    test_end: datetime  # 含：该折最后一个决策时点
    val_start: datetime  # 含
    val_end: datetime  # 含：= test_start - purge_hours
    fit_start: datetime  # 含：扩张窗时固定为 FoldParams.fit_start；滑动窗时 = max(folds.fit_start, val_start − rolling_fit_months 个自然月)
    fit_end: datetime  # 含：= val_start - purge_hours


def _shift_months(ts: datetime, delta: int) -> datetime:
    """``ts`` 平移 ``delta`` 个自然月（日与时刻不变）。"""
    year, month = add_months(ts.year, ts.month, delta)
    return ts.replace(year=year, month=month)


def _minus_months(ts: datetime, months: int) -> datetime:
    """``ts`` 往前 ``months`` 个自然月：日与时刻不变，目标月没有这一天时取该月最后一天（规格书 2.1 的 ``add_months(val_start, -M)``）。"""
    year, month = add_months(ts.year, ts.month, -months)
    return ts.replace(year=year, month=month, day=min(ts.day, calendar.monthrange(year, month)[1]))


def build_folds(params: FoldParams) -> list[Fold]:
    """``n_folds`` 折，每折 ``test_months`` 个自然月，恰好铺满 ``[oos_start, oos_end]``；不铺满时直接报错。

    阶段十三-A2（``rolling_fit_months = M``，规格书 2.1）：第 k 折的拟合段起点改为 ``max(fit_start, val_start − M 个自然月)``——历史不足
    M 个月的折自然截断在 ``fit_start``；拟合段右端（``val_start − purge``）与验证段不变。缺省（None）仍是固定起点的扩张窗，逐位不变。"""
    purge = timedelta(hours=params.purge_hours)
    folds: list[Fold] = []
    for k in range(params.n_folds):
        test_start = _shift_months(params.oos_start, k * params.test_months)
        next_start = _shift_months(params.oos_start, (k + 1) * params.test_months)
        test_end = min(next_start - HOUR, params.oos_end)
        if not test_start <= test_end < next_start:
            raise ValueError(f"第 {k} 折的测试段 [{test_start}, {test_end}] 不落在其自然月内")
        val_start = test_start - timedelta(days=params.val_days)
        fit_start = params.fit_start if params.rolling_fit_months is None else max(params.fit_start, _minus_months(val_start, params.rolling_fit_months))
        folds.append(
            Fold(
                index=k, test_start=test_start, test_end=test_end, val_start=val_start, val_end=test_start - purge,
                fit_start=fit_start, fit_end=val_start - purge,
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
    tab: np.ndarray  # [n, 28] float64：同源表格特征（不合格样本全 NaN；window.extended_features 开启时是 [n, 48]，或只带选中维度组的 [n, 28 + 列数]）
    y_residual: np.ndarray | None = None  # [n] 或 None：cs_residual 标签（单时间戳去均值；absolute 模式为 None）
    in_trade_pool: np.ndarray | None = None  # [n] bool 或 None：训练 / 交易币池解耦时每一行是否在交易池内（不解耦为 None）
    y_rank_gauss: np.ndarray | None = None  # [n] 或 None：cs_rank_gauss 标签的 Z 值（折内缩放在 fit_fold 里乘；其他模式为 None）
    y_vol_orth: np.ndarray | None = None  # [n] 或 None：cs_vol_orth 标签 y⊥（阶段三十四 Track 2；cs_residual 的 y_res 对 vol_168h 截面正交化后的残差；其他模式为 None）

    @property
    def n(self) -> int:
        return int(self.hour_idx.size)

    @property
    def y_fit(self) -> np.ndarray:
        """拟合 / 早停用的训练目标：``absolute`` 模式就是 ``y`` 本身，``cs_residual`` 模式是残差标签，``cs_rank_gauss`` 模式是
        排序高斯 Z 值（折内缩放不改变它是否有效，所以选行与早停都用它；拟合时另乘 :func:`rank_gauss_scale`），``cs_vol_orth`` 模式是
        对 ``vol_168h`` 正交化后的残差 ``y⊥``（阶段三十四；``y`` / ``y_residual`` 仍是原始口径，OOS 诊断与账本不读它）。"""
        if self.y_rank_gauss is not None:
            return self.y_rank_gauss
        if self.y_vol_orth is not None:
            return self.y_vol_orth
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
    dense: DensePanel, sym: np.ndarray, hour: np.ndarray, params: WindowParams, *, aux: AuxPanel | None = None,
    btc: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """入窗样本的 ``(seq, tab, sigma_day)``：原始序列通道 ``[n, 6, L]``、28 维表格特征 ``[n, 28]``、未截断的日波动 ``[n]``。

    调用方须先确认入窗资格（窗口完整、有效 K 线达标且最后一根有效）；全部计算只用 ``[hour - L, hour)`` 的槽位。
    ``params.extended_features`` 开启时另需 ``aux``（扩展面板）与 ``btc``（:func:`btc_context` 的输出），表格特征变为 ``[n, 48]``
    （横截面排名 6 维留给 :func:`build_samples` 对整张表填入）；关闭时走阶段九原代码路径，逐位不变。阶段十三-A2 的
    ``params.extended_feature_groups`` 给出时，20 维先全部算出、再只留选中维度组的列（``[n, 28 + 选中列数]``），留下的列逐位不变。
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
    if params.extended_features:
        if aux is None or btc is None:
            raise ValueError("window.extended_features 开启时必须给出扩展面板 aux 与 BTC 同步特征 btc")
        extra = extended_features(dense, aux, sym, hour, feats, btc, params)
        if params.extended_feature_groups is not None:  # 阶段十三-A2：只留选中维度组的列（先全算再挑列，留下的列一个比特都不变）
            extra = extra[:, [AUX_FEATURES.index(name) for name in extended_names(params.extended_feature_groups)]]
        tab = np.column_stack([tab, extra])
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


def vol_orth_labels(
    hour_idx: np.ndarray, y_res: np.ndarray, vol: np.ndarray, *, min_members: int = VOL_ORTH_MIN_MEMBERS, var_eps: float = VOL_ORTH_VAR_EPS,
) -> np.ndarray:
    """``cs_vol_orth`` 标签（阶段三十四 Track 2 开关 B，docs/PHASE34_REGISTER.md 口径 K34-4）：在每个决策时点 ``t`` 内，仅对残差标签有效且
    ``vol_168h`` 有限的样本集合 ``S_t`` 做「对波动率的截面正交化」——中心化 ``ṽ = v − v̄_t``、``r̃ = y_res − ȳ_t``，
    ``γ̂_t = Σṽr̃ / (Σṽ² + 1e-12)``，``y⊥ = r̃ − γ̂_t ṽ``（未截断；截断仍由拟合器按 ``label_clip`` 做）。

    ``|S_t| < min_members`` 或 ``Σṽ² <= var_eps`` 的时点退回标准 ``y_res``（该时点全部有效残差行）；``y_res`` 有效但 ``vol`` 缺失的行不在
    ``S_t`` 里，记 NaN（没有属于它的正交化目标）。只用同一时刻 ``t`` 的成员，绝不跨时间戳汇总。行须按决策时点升序排列（同一时点的合约相邻）。
    """
    hour_idx, y_res, vol = np.asarray(hour_idx), np.asarray(y_res, dtype=np.float64), np.asarray(vol, dtype=np.float64)
    if hour_idx.ndim != 1 or y_res.shape != hour_idx.shape or vol.shape != hour_idx.shape:
        raise ValueError("hour_idx 必须是一维数组，且与 y_res / vol 同形")
    if hour_idx.size and np.any(hour_idx[1:] < hour_idx[:-1]):
        raise ValueError("样本必须按决策时点升序排列（同一时点的合约相邻）")
    out = np.full(y_res.shape, np.nan)
    for start, stop in _blocks(hour_idx):
        block = y_res[start:stop]
        members = np.flatnonzero(np.isfinite(block))
        if members.size == 0:
            continue
        both = members[np.isfinite(vol[start + members])]
        if both.size < min_members:
            out[start + members] = block[members]
            continue
        v, r = vol[start + both], block[both]
        v_bar, r_bar = math.fsum(v) / v.size, math.fsum(r) / r.size
        vt, rt = v - v_bar, r - r_bar
        var = math.fsum(vt * vt)
        if var <= var_eps:
            out[start + members] = block[members]
            continue
        gamma = math.fsum(vt * rt) / (var + var_eps)
        out[start + both] = rt - gamma * vt
    return out


def build_samples(
    dense: DensePanel, pools: dict[datetime, list[str]], first: datetime, last: datetime, params: WindowParams, *,
    trade_pools: dict[datetime, list[str]] | None = None, aux: AuxPanel | None = None, btc_symbol: str | None = None,
) -> SampleTable:
    """``[first, last]`` 内全部候选样本的特征、标签与入窗资格。``cs_residual`` / ``cs_rank_gauss`` 模式另算对应的训练目标（``y`` 仍是绝对标签）。

    阶段十三-A：``trade_pools`` 给出交易池时样本表按训练池 ``pools`` 铺行并标记 ``in_trade_pool``（测试段只对交易池内的行出预测）；
    ``params.extended_features`` 开启时另需 ``aux``（扩展面板）与 ``btc_symbol``。表格特征按行分块计算（:data:`FEATURE_CHUNK_ROWS`）：
    每行只看自己的窗口，分块与一次算完逐位相同。
    """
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
    tab = np.full((n, feature_width(params.extended_features, params.extended_feature_groups)), np.nan)
    sigma, y = np.full(n, np.nan), np.full(n, np.nan)
    rows = np.flatnonzero(eligible)
    btc = btc_context(dense, btc_symbol, hour[rows], params) if params.extended_features else None
    for low in range(0, rows.size, FEATURE_CHUNK_ROWS):  # 每行只看自己的窗口：分块不改变任何一个数
        part = rows[low:low + FEATURE_CHUNK_ROWS]
        seq[part], tab[part], sigma[part] = window_features(dense, sym[part], hour[part], params, aux=aux, btc=btc)
        y[part] = forward_labels(dense, sym[part], hour[part], params.hold_hours)
    in_trade = None
    if trade_pools is not None:
        index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}
        in_trade = np.zeros(n, dtype=bool)
        for m, stamp in enumerate(stamps):
            in_trade |= (month == m) & np.isin(sym, [index_of[s] for s in trade_pools.get(stamp, []) if s in index_of])
    if params.extended_features:  # 横截面排名 6 维：对整张表在同一决策时点内计算后填入（参照池见 window.cs_rank_pool；列的位置随选中的维度组走）
        members = in_trade if params.cs_rank_pool == CS_RANK_TRADE else None
        names = extended_names(params.extended_feature_groups)
        for name, source in zip(CS_RANK_FEATURES, CS_RANK_SOURCES, strict=True):
            if name in names:  # 阶段十三-A2 没选 cs_rank 维度组时没有这些列
                tab[:, N_FEATURES + names.index(name)] = cross_section_ranks(tab[:, TABLE_FEATURES.index(source)], hour, members)
    residual = residual_labels(hour, y) if params.label_mode in (LABEL_RESIDUAL, LABEL_VOL_ORTH) else None
    rank = rank_gauss_labels(hour, y) if params.label_mode == LABEL_RANK_GAUSS else None
    vol_orth = None  # 阶段三十四 Track 2 开关 B：cs_vol_orth 的 y⊥（其他模式为 None；vol_168h 是 28 维里的同源列，位置固定）
    if params.label_mode == LABEL_VOL_ORTH:
        vol_orth = vol_orth_labels(hour, residual, tab[:, TABLE_FEATURES.index("vol_168h")])
    return SampleTable(
        symbols=dense.symbols, start=dense.start, month_starts=stamps, symbol_idx=sym.astype(np.int32), hour_idx=hour,
        month_idx=month, n_valid=n_valid, eligible=eligible, y=y, sigma_day=sigma, seq=seq, tab=tab, y_residual=residual,
        in_trade_pool=in_trade, y_rank_gauss=rank, y_vol_orth=vol_orth,
    )


# --------------------------------------------------------------------------------------
# 阶段十四-G2：多任务辅助标签与前向标签窗口（docs/PHASE14_G2_SPEC.md 第 4 节）
# --------------------------------------------------------------------------------------
AUX_LABEL_NAMES: tuple[str, ...] = ("ret_4h_res", "ret_12h_res", "vol_24h", "mdd_24h")  # 与 models_mlp.AUX_NAMES 同名同序
AUX_LABEL_HORIZONS: dict[str, int] = {"ret_4h_res": 4, "ret_12h_res": 12, "vol_24h": 24, "mdd_24h": 24}  # 各辅助标签的标签区间右端 = t + 该小时数（<= 24）
LABEL_WINDOW_HOURS = 24  # 主标签与全部辅助标签的最晚右端：折内 purge_hours = 24 的隔离带正好覆盖


def forward_aux_labels(
    dense: DensePanel, sym: np.ndarray, hour: np.ndarray, window: int,
) -> dict[str, np.ndarray]:
    """阶段十四-G2 · 多任务辅助标签（全部只用 ``[t, t + window)`` 之后的价格 / 资金费，最晚在 ``t + 24h`` 结束）：

    * ``ret_4h_res`` / ``ret_12h_res``：未来 4H / 12H 含资金费收益 ``open[t+h] / open[t] - 1 - sum(funding[t..t+h))``，再在每个 4H
      决策时点内横截面去均值（与主标签 ``cs_residual`` 同一口径，只用同一时点全部入窗样本，**不按币池裁剪**，保持样本量）；
    * ``vol_24h``：未来 24H 已实现波动 ``sqrt(sum_{h=t}^{t+23} r_h^2)``，``r_h = log(close[h] / close[h-1])`` 是相邻小时有效
      ``close`` 的对数收益（与 :func:`window_features` 的 ``r_1h`` 同一算式；任一小时无效即记 NaN），截断到 ``[0, 0.50]``；
    * ``mdd_24h``：未来 24H 最大下行幅度 ``min(low[t..t+23h]) / open[t] - 1``（含 ``t`` 小时的低价），截断到 ``[-0.50, 0]``。

    说明（口径说明，请研发团队确认）：
    - 辅助标签与主标签同一行 ``(t, symbol)``，全部在 ``t + 24h`` 之前或正好在 ``t + 24h`` 结束，严格落在 ``purge_hours = 24`` 的隔离带内；
    - 标签缺线（``t`` / ``t + h`` K 线无效或越界）记 NaN，训练时只屏蔽该辅助头的损失（主任务样本保留）；
    - ``r_1h`` 的窗口是 ``[t, t + 24h)``，正好 24 个 1 小时收益，末日为 ``t + 24h`` 的收盘对 ``t + 23h`` 的收盘；
    - 输入序列在 ``[t - 168h, t - 1h]``，辅助标签在 ``[t, t + 24h]``，两段不重叠。
    """
    sym, hour = np.asarray(sym), np.asarray(hour)
    n = sym.size
    out: dict[str, np.ndarray] = {}
    if n == 0:
        for name in AUX_LABEL_NAMES:
            out[name] = np.array([], dtype=np.float64)
        return out
    n_hours = dense.n_hours
    r = np.zeros((n, window), dtype=np.float64)  # 未来逐 1H 对数收益（无效处 0）
    valid_h = np.zeros((n, window), dtype=bool)
    for k in range(window):
        h = hour + k
        inside = h < n_hours
        hh = np.where(inside, h, 0)
        prev = np.where(inside & (h >= 1), h - 1, 0)
        ok = inside & (h >= 1) & dense.valid[sym, hh] & dense.valid[sym, prev]
        # 窗口内的第一个小时（k = 0 时 h = t）：前一根 t - 1h 在输入窗口内，这几个小时都按同一算式算收益
        r[:, k] = np.where(ok, np.log(dense.close[sym, hh] / dense.close[sym, prev]), 0.0)
        valid_h[:, k] = ok
    # vol_24h：sqrt(sum(r_1h^2))，要求全部 24 个小时有效；缺小时记 NaN
    out["vol_24h"] = np.where(valid_h.all(axis=1), np.sqrt((r * r).sum(axis=1)), np.nan)
    # mdd_24h：min(low[t..t+23h]) / open[t] - 1；缺任意一根有效 low / open 时记 NaN
    low_stack = np.full((n, window), np.nan, dtype=np.float64)
    open_t = np.full(n, np.nan, dtype=np.float64)
    ok_t = (hour < n_hours) & dense.valid[sym, np.where(hour < n_hours, hour, 0)]
    open_t[ok_t] = dense.open[sym[ok_t], hour[ok_t]]
    all_low_ok = np.ones(n, dtype=bool)
    for k in range(window):
        h = hour + k
        inside = h < n_hours
        ok = inside & dense.valid[sym, np.where(inside, h, 0)]
        all_low_ok &= ok
        low_stack[:, k] = np.where(ok, dense.low[sym, np.where(inside, h, 0)], np.nan)
    with np.errstate(invalid="ignore"):
        out["mdd_24h"] = np.where(all_low_ok & ok_t, np.nanmin(low_stack, axis=1) / open_t - 1.0, np.nan)
    # ret_4h_res / ret_12h_res：同一算式（含资金费），再按决策时点横截面去均值
    cum = dense.cum_funding
    for name, hz in (("ret_4h_res", 4), ("ret_12h_res", 12)):
        exit_hour = hour + hz
        inside = exit_hour < n_hours
        exit_safe = np.where(inside, exit_hour, 0)
        entry, ex = dense.open[sym, hour], dense.open[sym, exit_safe]
        funding = cum[sym, np.maximum(exit_safe - 1, 0)] - np.where(hour >= 1, cum[sym, np.maximum(hour - 1, 0)], 0.0)
        ok = inside & (entry > 0) & (ex > 0) & (hour < n_hours)
        raw = np.where(ok, ex / entry - 1.0 - funding, np.nan)
        out[name] = residual_labels(hour, raw)
    return out


def label_window_end(dense: DensePanel, hour_idx: np.ndarray, horizon_hours: int) -> np.ndarray:
    """每行标签区间的右端（小时下标，含）：``t + horizon_hours``；用于因果隔离带校验。"""
    h = np.asarray(hour_idx)
    return h + int(horizon_hours)


# --------------------------------------------------------------------------------------
# 阶段十三-A：扩展面板、BTC 相对语境、横截面排名与排序高斯标签（docs/PHASE13A_AI_UPGRADE_SPEC.md 2.2 / 3）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuxPanel:
    """扩展面板的稠密数组：与 :class:`DensePanel` 同一合约顺序、同一起点与小时轴；没有记录的槽位为 NaN。"""

    mark_close: np.ndarray
    premium_close: np.ndarray
    index_close: np.ndarray
    m5_oi_close: np.ndarray
    m5_oi_min_step_chg: np.ndarray
    m5_taker_ratio_q90_q10: np.ndarray
    m5_top_ls_acc_close: np.ndarray
    m5_global_ls_acc_close: np.ndarray
    m5_top_ls_pos_close: np.ndarray

    def column(self, name: str) -> np.ndarray:
        return getattr(self, name)


def build_aux(dense: DensePanel, frame: pl.DataFrame) -> AuxPanel:
    """扩展面板长表（键 ``(symbol, timestamp)``，列见 :data:`AUX_COLUMNS`）→ :class:`AuxPanel`。

    ``symbol`` 不在稠密面板里的行丢弃；落在 ``[start, end]`` 之外的小时报错；非有限值一律记 NaN。
    """
    frame = frame.filter(pl.col("symbol").is_in(list(dense.symbols)))
    shape = (dense.n_symbols, dense.n_hours)
    j = hours = np.array([], dtype=np.int64)
    if frame.height:
        order = {symbol: k for k, symbol in enumerate(dense.symbols)}
        j = frame.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
        hours = frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
        if hours.min() < 0 or hours.max() >= dense.n_hours:
            raise ValueError("扩展面板里有落在 [start, end] 之外的小时，请先按窗口裁剪")
    out: dict[str, np.ndarray] = {}
    for name in AUX_COLUMNS:
        arr = np.full(shape, np.nan)
        if frame.height:
            values = frame[name].to_numpy().astype(np.float64)
            arr[j, hours] = np.where(np.isfinite(values), values, np.nan)
        out[name] = arr
    return AuxPanel(**out)


def synthetic_aux(dense: DensePanel) -> AuxPanel:
    """冒烟 / 合成面板用的扩展面板：由行情确定性生成（溢价 0、标记价与指数价都等于收盘价、微结构为常数），只供端到端冒烟。"""
    valid, close = dense.valid, dense.close
    cum = np.cumsum(np.where(valid, dense.quote_volume, 0.0), axis=1)
    constant = lambda value: np.where(valid, value, np.nan)  # noqa: E731 - 局部的常数填充小工具
    return AuxPanel(
        mark_close=close.copy(), premium_close=constant(0.0), index_close=close.copy(), m5_oi_close=np.where(valid, cum + 1.0, np.nan),
        m5_oi_min_step_chg=constant(0.0), m5_taker_ratio_q90_q10=constant(0.05), m5_top_ls_acc_close=constant(1.0),
        m5_global_ls_acc_close=constant(1.0), m5_top_ls_pos_close=constant(1.0),
    )


def read_aux_panel(folder: str | Path, *, start: datetime, end: datetime) -> pl.DataFrame:
    """读 ``aux_panel/`` 的按月分区（``<folder>/year=*/month=*/*.parquet``，规格书 2.2 的列），只取 ``[start, end]`` 内的行。

    返回 ``(timestamp, symbol)`` 升序的长表；调用方须像面板一样对它断言 ``max(timestamp) < sealed_from``。
    """
    folder = Path(folder)
    if not any(folder.glob("year=*/month=*/*.parquet")):
        raise FileNotFoundError(
            f"未找到扩展面板分区：{folder.as_posix()}/year=*/month=*/*.parquet（请先执行 scripts/build_p13a_dev_panels.py）"
        )
    return (
        pl.scan_parquet(f"{folder.resolve().as_posix()}/year=*/month=*/*.parquet")
        .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).collect().sort(["timestamp", "symbol"])
    )


def btc_context(dense: DensePanel, symbol: str, hour: np.ndarray, params: WindowParams) -> tuple[np.ndarray, np.ndarray]:
    """BTC 在各决策时点上的同源表格特征：``(去重升序的决策时点, [时点数, 28])``，供相对 BTC 的 4 维扩展特征按行对齐。

    BTC 的入窗资格与任何样本相同（有效 K 线达标且最后一根有效），不合格的时点整行 NaN；``dense`` 里没有 ``symbol`` 时报错。
    """
    hours = np.unique(hour)
    j = dense.symbols.index(symbol)
    length = params.window_bars
    full = hours >= length
    end = np.maximum(hours - 1, 0)
    inner = end - length >= 0
    n_valid = np.zeros(hours.size, dtype=np.int64)
    n_valid[full] = dense.cum_valid[j, end[full]] - np.where(inner[full], dense.cum_valid[j, np.maximum(end[full] - length, 0)], 0)
    rows = np.flatnonzero(full & (n_valid >= params.min_valid_bars) & dense.valid[j, end])
    tab = np.full((hours.size, N_FEATURES), np.nan)
    if rows.size:  # BTC 自己只需要 28 维同源特征：关掉扩展开关再算，不读扩展面板
        _, tab[rows], _ = window_features(
            dense, np.full(rows.size, j), hours[rows], dataclasses.replace(params, extended_features=False, extended_feature_groups=None, cs_rank_pool=CS_RANK_TRAIN)
        )
    return hours, tab


def _blocks(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    """按决策时点升序排列的样本里，每个时点的 ``[起, 止)`` 行区间。"""
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    return list(zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """名次 ``1..n``，并列取平均名次。"""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def cross_section_ranks(values: np.ndarray, hour_idx: np.ndarray, members: np.ndarray | None = None) -> np.ndarray:
    """同一决策时点内的百分位排名 ``[0, 1]``：对该时点里（``members`` 为真且）取值有限的成员，``(平均名次 − 1) / (成员数 − 1)``。

    并列取平均名次；成员数不足 2 个的时点、取值缺失或不在 ``members`` 里的行记 NaN。只在同一时刻的截面内计算，绝不跨时间戳。
    """
    values, hour_idx = np.asarray(values, dtype=np.float64), np.asarray(hour_idx)
    out = np.full(values.shape, np.nan)
    if not hour_idx.size:
        return out
    allowed = np.ones(values.shape, dtype=bool) if members is None else np.asarray(members, dtype=bool)
    for start, stop in _blocks(hour_idx):
        picked = np.flatnonzero(allowed[start:stop] & np.isfinite(values[start:stop]))
        if picked.size >= MIN_CS_MEMBERS:
            out[start + picked] = (_average_ranks(values[start + picked]) - 1.0) / (picked.size - 1.0)
    return out


def rank_gauss_labels(hour_idx: np.ndarray, y: np.ndarray, min_members: int = MIN_CS_MEMBERS) -> np.ndarray:
    """``cs_rank_gauss`` 标签（规格书 3 实验 3）：同一决策时点内把有效标签映射成均匀分位 ``u = (平均名次 − 0.5) / n``，再经截断标准
    正态分位函数 ``clip(Φ⁻¹(u), ±2.5)``。

    输出是量纲无关的 Z 值；折内的缩放（fit 段标签横截面标准差的中位数）由 :func:`rank_gauss_scale` 按折乘上。成员不足
    ``min_members`` 的时点、标签缺失的行记 NaN。行须按决策时点升序排列（同一时点的合约相邻）。
    """
    hour_idx, y = np.asarray(hour_idx), np.asarray(y, dtype=np.float64)
    out = np.full(y.shape, np.nan)
    normal = NormalDist()
    for start, stop in _blocks(hour_idx):
        picked = np.flatnonzero(np.isfinite(y[start:stop]))
        if picked.size < min_members:
            continue
        u = (_average_ranks(y[start + picked]) - 0.5) / picked.size
        out[start + picked] = np.clip([normal.inv_cdf(float(value)) for value in u], -GAUSS_CLIP, GAUSS_CLIP)
    return out


def rank_gauss_scale(hour_idx: np.ndarray, y: np.ndarray, rows: np.ndarray) -> float:
    """折内缩放：``rows``（本折拟合段）里每个决策时点有效标签的横截面样本标准差（``ddof=1``，成员 >= 2）的中位数。

    规格书 3 实验 3 的「折内 fit 段标签横截面标准差中位数」：调用方传入的是**原始 24H 标签**（``table.y``），结果乘在无量纲的
    排序高斯 Z 值上，使训练目标回到与 ``entry_thresh`` 可比的收益量纲；只看本折拟合段，不碰验证 / 测试段。
    """
    hour, values = np.asarray(hour_idx)[rows], np.asarray(y, dtype=np.float64)[rows]
    order = np.argsort(hour, kind="stable")
    hour, values = hour[order], values[order]
    stds: list[float] = []
    for start, stop in _blocks(hour):
        picked = np.flatnonzero(np.isfinite(values[start:stop]))
        if picked.size >= 2:
            stds.append(float(np.std(values[start + picked], ddof=1)))
    if not stds:
        raise ValueError("拟合段没有任何带 >= 2 个有效标签的决策时点，无法估计排序高斯标签的折内缩放")
    return float(np.median(stds))


def _finite_parts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(缺失记 0 的取值, 有效掩码)``：``_tail_*`` 只认这种形态（无效槽位不参与求和）。"""
    on = np.isfinite(x)
    return np.where(on, x, 0.0), on.astype(np.float64)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """比值；分母不是正的有限数时记 NaN（绝不产生 inf）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = numerator / denominator
    return np.where(np.isfinite(denominator) & (denominator > 0.0), out, np.nan)


def _tail_min(x: np.ndarray, k: int) -> np.ndarray:
    """最近 ``k`` 个槽位里有效取值的最小值；一个有效值都没有时为 NaN（±inf 哨兵：ndarray.min 会传播 NaN）。"""
    tail = x[:, -k:]
    return np.where(np.isfinite(tail).any(1), np.where(np.isfinite(tail), tail, np.inf).min(1), np.nan)


def extended_features(
    dense: DensePanel, aux: AuxPanel, sym: np.ndarray, hour: np.ndarray, feats: dict[str, np.ndarray],
    btc: tuple[np.ndarray, np.ndarray], params: WindowParams,
) -> np.ndarray:
    """阶段十三-A 的 20 维扩展特征 ``[n, 20]``（规格书 3 实验 2），列顺序见 :data:`AUX_FEATURES`。

    横截面排名 6 维要看同一时点的全部行，由 :func:`build_samples` 对整张表计算后填入，这里先留 NaN。其余 14 维只读
    ``[hour − L, hour)`` 的槽位（``L = window_bars``）与 BTC 在同一批决策时点上的同源特征；任何缺失（扩展面板没有记录、
    2020-09 之前没有 5m metrics、BTC 窗口不合格）原样留 NaN，不填补。
    """
    length, n = params.window_bars, sym.size
    hours, table = btc
    if n and not hours.size:
        raise ValueError("BTC 同步窗口的表格特征为空，无法计算相对 BTC 的扩展特征")
    at = np.searchsorted(hours, hour)
    if hours.size and (int(at.max(initial=0)) >= hours.size or not np.array_equal(hours[np.minimum(at, hours.size - 1)], hour)):
        raise ValueError("BTC 同步窗口的表格特征没有覆盖全部决策时点")
    ref = table[np.minimum(at, max(hours.size - 1, 0))] if hours.size else np.full((n, N_FEATURES), np.nan)
    at_ = TABLE_FEATURES.index
    out: dict[str, np.ndarray] = {
        "ret_24h_rel_btc": feats["ret_24h"] - ref[:, at_("ret_24h")],
        "ret_72h_rel_btc": feats["ret_72h"] - ref[:, at_("ret_72h")],
        "ret_168h_rel_btc": feats["ret_168h"] - ref[:, at_("ret_168h")],
        "vol_24h_rel_btc": np.clip(_ratio(feats["vol_24h"], ref[:, at_("vol_24h")]), *REL_VOL_CLIP),
    }

    def window(name: str) -> np.ndarray:
        return _window(aux.column(name), sym, hour, length)

    # B. 永续溢价与基差维度（aux_panel）
    premium, index, mark = window("premium_close"), window("index_close"), window("mark_close")
    prem0, prem_on = _finite_parts(premium)
    basis = np.clip(premium[:, -1], -BASIS_CLIP, BASIS_CLIP)
    total, total_sq, count = _tail_stats(prem0, prem_on, 72)
    mean72 = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    out["basis_1h"] = basis
    out["basis_24h_mean"] = _tail_mean(prem0, prem_on, 24)
    out["basis_72h_z"] = np.clip(_ratio(basis - mean72, _sample_std(total, total_sq, count) + params.std_eps), -Z_CLIP, Z_CLIP)
    out["mark_index_spread_1h"] = np.clip(_ratio(mark[:, -1] - index[:, -1], index[:, -1]), -BASIS_CLIP, BASIS_CLIP)

    # C. 5 分钟微结构聚合维度（aux_panel 的 metrics_5m 小时聚合）
    oi, step, tail = window("m5_oi_close"), window("m5_oi_min_step_chg"), window("m5_taker_ratio_q90_q10")
    top_acc, all_acc, top_pos = window("m5_top_ls_acc_close"), window("m5_global_ls_acc_close"), window("m5_top_ls_pos_close")
    out["oi_chg_4h"] = np.clip(_ratio(oi[:, -1], oi[:, -5]) - 1.0, -OI_CHG_CLIP, OI_CHG_CLIP)
    out["oi_chg_24h"] = np.clip(_ratio(oi[:, -1], oi[:, -25]) - 1.0, -OI_CHG_CLIP, OI_CHG_CLIP)
    out["oi_5m_max_drop_24h"] = _tail_min(step, 24)
    tail0, tail_on = _finite_parts(tail)
    out["taker_5m_tail_imb_24h"] = _tail_mean(tail0, tail_on, 24)
    div0, div_on = _finite_parts(np.log(_ratio(top_acc, all_acc)))
    out["ls_smart_retail_div_24h"] = _tail_mean(div0, div_on, 24)
    out["ls_top_pos_chg_24h"] = np.clip(_ratio(top_pos[:, -1], top_pos[:, -25]) - 1.0, -OI_CHG_CLIP, OI_CHG_CLIP)
    return np.column_stack([out.get(name, np.full(n, np.nan)) for name in AUX_FEATURES])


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
    """第 ``fold`` 折的 ``(fit, val, test)`` 行下标：拟合 / 验证只收训练目标有效（``y_fit`` 有限）的入窗样本，测试段收全部入窗样本（标签可缺）。

    训练 / 交易币池解耦时（``table.in_trade_pool`` 不为 None）测试段只收交易池内的行：测试段预测与交易只看交易池。
    """
    column = codes[:, fold]
    labeled = table.eligible & np.isfinite(table.y_fit)
    tested = table.eligible if table.in_trade_pool is None else table.eligible & table.in_trade_pool
    return (
        np.flatnonzero((column == SPLIT_FIT) & labeled),
        np.flatnonzero((column == SPLIT_VAL) & labeled),
        np.flatnonzero((column == SPLIT_TEST) & tested),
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
    """B1 岭回归的折内预处理：中位数填补 NaN + 均值方差标准化 + 截断（统计量只来自拟合段）。

    阶段十五-B（规格书 2「缺失与标准化」）：``fit(..., zero_unestimatable=True)`` 时另记下拟合段**整列缺失**的列（``all_nan``），
    这些列估计不出填补中位数与标准化统计量，变换后对**全部行**（拟合 / 验证 / 测试）固定填 ``0.0`` 并由调用方单列告警。
    缺省（``zero_unestimatable=False``）是阶段九 ~ 十四的原行为，一个比特都不变。
    """

    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    clip: float
    all_nan: np.ndarray | None = None  # [d] bool：拟合段整列缺失的列；None = 不启用「无法估计的列固定填 0」

    @classmethod
    def fit(cls, tab: np.ndarray, rows: np.ndarray, clip: float, *, zero_unestimatable: bool = False) -> TableScaler:
        x = tab[rows]
        if x.shape[0] == 0:
            raise ValueError("拟合段为空，无法估计预处理统计量")
        with np.errstate(all="ignore"), warnings.catch_warnings():
            # 阶段十七-ENG（补充 3）：整列缺失是已登记的情形（zero_unestimatable 时由 all_nan 标注并有调用方单列告警），
            # 不把 np.nanmedian 的 All-NaN RuntimeWarning 抛给上层
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nan_to_num(np.nanmedian(x, axis=0), nan=0.0)  # 整列都缺失时中位数记 0
            filled = np.where(np.isnan(x), median, x)
            std = filled.std(axis=0)
        return cls(
            median=median, mean=filled.mean(axis=0), std=np.where(std > 0, std, 1.0), clip=clip,
            all_nan=np.isnan(x).all(axis=0) if zero_unestimatable else None,
        )

    def transform(self, tab: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(tab), self.median, tab)
        out = np.clip((filled - self.mean) / self.std, -self.clip, self.clip)
        if self.all_nan is not None and self.all_nan.any():
            out[:, self.all_nan] = 0.0
        return out

# --------------------------------------------------------------------------------------
# 样本盘点
# --------------------------------------------------------------------------------------
REASON_KEYS: dict[str, str] = {
    REASON_LISTING: "removed_listing", REASON_MISSING: "removed_missing", REASON_ADV: "removed_adv",
    REASON_RANK: "removed_rank", REASON_NONE: "removed_no_candidate",
}
SPLIT_KEYS: tuple[tuple[str, str], ...] = (("fit", "拟合"), ("val", "验证"), ("test", "测试"))


@dataclass(frozen=True)
class TrainPools:
    """训练 / 交易币池解耦时的训练池（阶段十三-A，规格书 3 实验 1）：样本表按它铺行，交易池仍是传给 :func:`sample_inventory` 的 ``universe``。"""

    universe: UniverseResult
    top_n: int


def sample_inventory(
    table: SampleTable, universe: UniverseResult, folds: list[Fold], window: WindowParams, top_n: int, *, train: TrainPools | None = None,
) -> dict:
    """逐折样本盘点（单位是币种窗口 = ``(决策时点, 合约)`` 对）。每个分区的漏斗恒等式::

        上限 (分区 4H 时点数 × top_n) + 隔离带 (时点数 × top_n)
          = 实际使用 + 币池空位 (上市不足 / 缺线超标 / 成交额不足 / 名次不够 / 没有候选)
            + 入窗不合格 (缺线超标) + 标签缺失 + 24h 跨界隔离

    * 币池空位按「分区时点 ∪ 隔离带时点」统计；「24h 跨界隔离」是隔离带 ``(分区末, 下一分区起点)`` 里的全部币种窗口
      （只有拟合 / 验证段有，测试段恒为 0）；
    * 测试段不因标签缺失剔除标的，「标签缺失」在测试段恒为 0；拟合 / 验证段的「实际使用」按训练目标
      :attr:`SampleTable.y_fit` 是否有效来数（``cs_residual`` / ``cs_rank_gauss`` 模式下，单时间戳成员不足 2 个的时点整体记
      「标签缺失」，与 :func:`split_indices` 同一口径）；
    * ``identity_error`` 是恒等式两边的差，按构造恒为 0（不为 0 说明样本表没有覆盖全部决策时点，直接报错）。

    训练 / 交易币池解耦时（``train`` 给出、``table.in_trade_pool`` 不为 None）：上限与币池空位按训练池（``train.top_n``）计，
    测试段里不在交易池内的行另记 ``removed_not_trade_pool``（它们不出预测、不交易）；``pool_size_avg`` 是训练池的均值，
    测试段另带 ``trade_pool_size_avg``。不解耦时各键与阶段九逐项相同。

    ``table`` 须覆盖 ``[fit_start, oos_end]`` 内的全部决策时点。
    """
    pools, frame = universe.pools, universe.frame
    stamps = tuple(sorted(pools))
    starts = np.array([_hours(table.start, stamp) for stamp in stamps])
    members = np.array([len(pools[stamp]) for stamp in stamps])
    parts = [frame.filter(frame["month_start"] == stamp) for stamp in stamps]
    shortfall = {key: np.array([pool_shortfall(part, top_n)[reason] for part in parts]) for reason, key in REASON_KEYS.items()}
    decoupled = train is not None and table.in_trade_pool is not None
    bound_n, bound_members, bound_shortfall = top_n, members, shortfall
    if decoupled:
        bound_n, bound_members = train.top_n, np.array([len(train.universe.pools[stamp]) for stamp in stamps])
        bound_parts = [train.universe.frame.filter(train.universe.frame["month_start"] == stamp) for stamp in stamps]
        bound_shortfall = {key: np.array([pool_shortfall(part, train.top_n)[reason] for part in bound_parts]) for reason, key in REASON_KEYS.items()}
    trade = np.ones(table.n, dtype=bool) if table.in_trade_pool is None else table.in_trade_pool
    month_info = [
        {
            "month_start": stamp.isoformat(), "candidates": int(part.height), "qualified": int(part["qualified"].sum()),
            "members": int(members[k]), **{key: int(shortfall[key][k]) for key in shortfall},
            **({"train_members": int(bound_members[k])} if decoupled else {}),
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
        kept = rows & (trade if keep_unlabeled else True)  # 只有测试段按交易池裁行：拟合 / 验证段用训练池的全部行
        eligible = kept & table.eligible
        used = eligible if keep_unlabeled else eligible & np.isfinite(table.y_fit)
        in_split = month[: grid.size]
        out: dict = {
            "start": low.isoformat(), "end": high.isoformat(), "n_clock": int(grid.size),
            "pool_size_avg": float(bound_members[in_split].mean()) if grid.size else None,
            "upper_bound": int(grid.size * bound_n),
            "pool_slots": int(bound_members[in_split].sum()),
            **{key: int(values[month].sum()) for key, values in bound_shortfall.items()},
            "removed_not_trade_pool": int((rows & ~trade).sum()) if decoupled and keep_unlabeled else 0,
            "removed_window_invalid": int((kept & ~table.eligible).sum()),
            "removed_label_missing": 0 if keep_unlabeled else int((eligible & ~np.isfinite(table.y_fit)).sum()),
            "n_sections": int(np.unique(hour[used]).size), "n_windows": int(used.sum()),
            "n_purge_clock": int(gap.size),
            "removed_purge": int(((hour >= gap[0]) & (hour <= gap[-1])).sum()) if gap.size else 0,
        }
        if decoupled and keep_unlabeled:
            out["trade_pool_size_avg"] = float(members[in_split].mean()) if grid.size else None
        removed = sum(out[key] for key in ("removed_purge", "removed_not_trade_pool", "removed_window_invalid", "removed_label_missing", *shortfall))
        out["identity_error"] = out["upper_bound"] + out["n_purge_clock"] * bound_n - out["n_windows"] - removed
        if out["identity_error"] != 0:
            raise ValueError(f"[{low} ~ {high}] 的样本漏斗不闭合（差 {out['identity_error']}）：样本表没有覆盖全部决策时点")
        if not decoupled:
            out.pop("removed_not_trade_pool")
        return out

    rows_out: list[dict] = []
    count_keys = ("n_clock", "upper_bound", "pool_slots", *REASON_KEYS.values(), "removed_window_invalid", "removed_label_missing",
                  "n_purge_clock", "removed_purge", "n_sections", "n_windows")
    if decoupled:
        count_keys = (*count_keys, "removed_not_trade_pool")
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
    "AUX_COLUMNS", "AUX_FEATURES", "AUX_GROUP_LABELS", "AUX_LABEL_HORIZONS", "AUX_LABEL_NAMES", "LABEL_WINDOW_HOURS", "AUX_GROUP_NAMES", "AUX_GROUP_OF", "AUX_GROUPS", "AuxPanel", "BASIS_FEATURES",
    "BTC_REL_FEATURES", "CS_RANK_FEATURES",
    "CS_RANK_POOLS", "CS_RANK_SOURCES", "CS_RANK_TRADE", "CS_RANK_TRAIN", "Fold", "FoldFit", "FoldParams", "LABEL_ABSOLUTE", "LABEL_MODES",
    "LABEL_RANK_GAUSS", "LABEL_RESIDUAL", "LABEL_VOL_ORTH", "MICRO_FEATURES", "MIN_CS_MEMBERS", "N_CHANNELS", "N_FEATURES", "REASON_KEYS", "SPLIT_FIT", "SPLIT_KEYS",
    "SPLIT_NAMES", "SPLIT_NONE", "SPLIT_TEST", "SPLIT_VAL", "TABLE_FEATURES", "SampleTable", "TableScaler", "TrainPools", "VOL_ORTH_MIN_MEMBERS",
    "VOL_ORTH_VAR_EPS", "WindowParams",
    "btc_context", "build_aux", "build_folds", "build_samples", "candidate_pairs", "cross_section_ranks", "extended_features", "extended_names",
    "feature_names", "feature_width", "fold_row", "forward_aux_labels", "forward_labels", "label_window_end", "rank_gauss_labels", "rank_gauss_scale", "read_aux_panel", "residual_labels",
    "vol_orth_labels",
    "sample_inventory", "split_codes", "split_indices", "seq_statistics", "standardize_seq", "synthetic_aux", "window_features",
]