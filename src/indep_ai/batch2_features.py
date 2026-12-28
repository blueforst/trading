"""【独立 AI 线 · 阶段二十三】Batch 2 开发特征面板的只读加载、特征组拼接与因果 Regime 缩放序列。

面板由联合层的数据适配器导出到 ``outputs/p23_dev_batch2_panel/``（两份只读 Parquet；docs/PHASE23_REGISTER.md 第 3.5 节与口径 K10），
本模块是独立 AI 线里唯一的读取者：读入时硬断言 ``max(timestamp) < DEV_SEALED_FROM``。AST 双向隔离——不导入数据扩展线与联合层的任何模块。

* **Track 1 特征拼接**（口径 K9）：开关 ``window.batch2_feature_groups``（缺省 ``null`` = 关闭；``["pack_p"]`` 或 ``["pack_p", "pack_m"]``）
  由 :func:`parse_groups` 解析，:func:`attach` 把逐币种列按 ``(合约, 决策小时)``、市场级列按决策小时对齐到样本表的行，追加在
  ``SampleTable.tab`` 的 28 维（及扩展特征）之后；``dataset.py`` 零改动，标准化仍只在折内拟合段上估计。
* **Track 0 因果 Regime 缩放**：:func:`regime_scale` 由市场级小时特征生成严格因果的滚动经验百分位得分与乘性缩放系数
  （登记第 3.2 (B) 节，研发团队裁决 K6 的公式）；回测器另一个默认关闭的开关 ``trading.regime_scale_mode`` 消费它。
* **冒烟**：:func:`synthetic_batch2` 由合成行情确定性生成结构相同的两份面板，只写 ``outputs/``。

只读统计工具（Pack P 机械 Pre-Check 用）：:func:`average_ranks` / :func:`spearman` / :func:`newey_west_t` / :func:`daily_spearman`。
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, REPO_ROOT, assert_sealed
from .universe import HOUR, DensePanel

# --------------------------------------------------------------------------------------
# 面板与特征组
# --------------------------------------------------------------------------------------
LOCAL_ROOT = "outputs"
PANEL_SUBDIR = "p23_dev_batch2_panel"
PER_SYMBOL_FILE = "per_symbol_1h.parquet"
MARKET_FILE = "market_1h.parquet"
KEY_COLUMNS: tuple[str, ...] = ("symbol", "timestamp")

PACK_P, PACK_M = "pack_p", "pack_m"
PACK_B3 = "b3_core"  # 阶段二十九 Track 4A：Batch 3 跨市场核心 4 列（面板与拼接住在 batch3_features.py；这里只登记组名与列名，供 parse_groups / feature_names 认识它）
PER_SYMBOL_COLUMNS: tuple[str, ...] = ("prem_z_168h", "prem_chg_24h", "prem_range_rel_hl")  # Pack P：逐币种溢价衍生（面板逐币种表的特征列）
PANEL_PER_SYMBOL_COLUMNS: tuple[str, ...] = (*PER_SYMBOL_COLUMNS, "hl_mean_24h")  # 面板逐币种表里可读的全部列（另带导出时用的 hl_mean_24h，只供 Pre-Check 核对）
MARKET_FEATURES: tuple[str, ...] = ("stable_mcap_chg_30d", "btc_iv_rv_spread", "btc_dvol_chg_24h", "cb_btc_vol_share_24h", "dvol_avail")  # Pack M
B3_CORE: tuple[str, ...] = ("vix_level", "dxy_chg_30d", "btc_term_slope", "defi_tvl_chg_30d")  # b3_core（docs/PHASE29_REGISTER.md 口径 K29-16）
STABLE_LAG2 = "stable_mcap_chg_30d_lag2d"  # DefiLlama T−2 对照列（Track 0 的滞后敏感性格专用，不进任何特征组）
MARKET_COLUMNS: tuple[str, ...] = (*MARKET_FEATURES, STABLE_LAG2)  # 市场级表的全部特征列
GROUPS: dict[str, tuple[str, ...]] = {PACK_P: PER_SYMBOL_COLUMNS, PACK_M: MARKET_FEATURES, PACK_B3: B3_CORE}
GROUP_LABELS: dict[str, str] = {PACK_P: "溢价衍生 Pack P", PACK_M: "市场级正交 Pack M", PACK_B3: "Batch 3 跨市场核心 b3_core"}
ALLOWED_GROUPS: tuple[tuple[str, ...], ...] = ((PACK_P,), (PACK_P, PACK_M), (PACK_P, PACK_M, PACK_B3))

MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000

# --------------------------------------------------------------------------------------
# 因果 Regime 缩放（登记第 3.2 (B) 节；零自由参数）
# --------------------------------------------------------------------------------------
REGIME_OFF, REGIME_DEFENSIVE, REGIME_SYMMETRIC, REGIME_B3 = "off", "defensive", "symmetric", "r1_b3_defensive"
REGIME_MODES: tuple[str, ...] = (REGIME_DEFENSIVE, REGIME_SYMMETRIC, REGIME_B3)  # 阶段二十九 Track 4A 追加 r1_b3_defensive（R1_B3，口径 K29-16）
REGIME_MODE_LABELS: dict[str, str] = {REGIME_DEFENSIVE: "R0_DEF", REGIME_SYMMETRIC: "R0_SYM", REGIME_B3: "R1_B3"}
REGIME_INDICATORS: tuple[tuple[str, float], ...] = (  # (列名, 符号)
    ("stable_mcap_chg_30d", 1.0), ("btc_iv_rv_spread", 1.0), ("btc_dvol_chg_24h", 1.0), ("cb_btc_vol_share_24h", -1.0),
)
REGIME_B3_INDICATORS: tuple[tuple[str, float], ...] = (  # R1_B3 的 8 个指标：R0_DEF 的 4 个 + Batch 3 的 4 个（VIX / DXY 负向，期限斜率 / DeFi TVL 正向）
    *REGIME_INDICATORS, ("vix_level", -1.0), ("dxy_chg_30d", -1.0), ("btc_term_slope", 1.0), ("defi_tvl_chg_30d", 1.0),
)
REGIME_DEFILLAMA = "stable_mcap_chg_30d"
REGIME_LAGS: tuple[int, ...] = (1, 2)  # DefiLlama 的日度滞后：1 = T−1（正式）、2 = T−2（滞后敏感性格）
REGIME_LOOKBACK_DAYS = 365  # 历史窗口 [t − 365d, t − 1d]，只在与 t 相同 UTC 小时的日度序列上取样
REGIME_MIN_DAYS = 90  # 窗口内有限观测不足 90 个时该指标不参与
REGIME_MIN_ACTIVE = 2  # 参与指标不足 2 个时得分取中性值
REGIME_NEUTRAL = 0.5
REGIME_FORMULA: dict[str, tuple[float, float, float, float]] = {  # 模式 → (截距, 斜率, 下限, 上限)：m = clip(截距 + 斜率 × R, 下限, 上限)
    REGIME_DEFENSIVE: (0.50, 1.00, 0.50, 1.00),
    REGIME_SYMMETRIC: (0.60, 0.65, 0.60, 1.25),
    REGIME_B3: (0.50, 1.00, 0.50, 1.00),  # 阶段二十九：与 defensive 同一防御式，得分换成 8 指标的 R_b3
}
REGIME_RULE = "Regime 缩放：四个带符号市场级指标在 [t−365d, t−1d] 同一 UTC 小时历史上的因果经验百分位取平均，乘在组合波动缩放系数上"
REGIME_RULES: dict[str, str] = {
    REGIME_DEFENSIVE: REGIME_RULE, REGIME_SYMMETRIC: REGIME_RULE,
    REGIME_B3: "Regime 缩放（R1_B3）：R0_DEF 的 4 个指标 + Batch 3 的 vix_level(−) / dxy_chg_30d(−) / btc_term_slope(+) / defi_tvl_chg_30d(+) 共 8 个带符号指标在 "
    "[t−365d, t−1d] 同一 UTC 小时历史上的因果经验百分位取平均，clip(0.50 + R_b3, 0.50, 1.00) 乘在组合波动缩放系数上",
}


def regime_rule(mode: str) -> str:
    """某个模式的规则原文（登记文本；未登记的模式回退到 R0 的写法）。"""
    return REGIME_RULES.get(mode, REGIME_RULE)

# 只读统计的约定（与阶段二十二-A 审计同一口径：不足 5 个成员的截面跳过、Newey-West 滞后 7 天）
MIN_CS_MEMBERS = 5
NW_LAG = 7


def default_panel_dir() -> Path:
    return REPO_ROOT / LOCAL_ROOT / PANEL_SUBDIR


def parse_groups(value: Any) -> tuple[str, ...] | None:
    """``window.batch2_feature_groups``：``null`` / 缺省 = 关闭；只接受 ``["pack_p"]``、``["pack_p", "pack_m"]`` 或 ``["pack_p", "pack_m", "b3_core"]``
    （阶段二十九），其他取值报错。"""
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"window.batch2_feature_groups 只能是 null 或 {PACK_P} / {PACK_M} / {PACK_B3} 的前缀列表，得到 {value!r}")
    groups = tuple(str(item) for item in value)
    if groups not in ALLOWED_GROUPS:
        allowed = " / ".join(str(list(item)) for item in ALLOWED_GROUPS)
        raise ValueError(f"window.batch2_feature_groups 只能是 null、{allowed}，得到 {list(groups)!r}")
    return groups


def feature_names(groups: Sequence[str] | None) -> tuple[str, ...]:
    """一组特征组展开后的列名（固定先后：Pack P 的 3 列，然后 Pack M 的 5 列）。"""
    return tuple(name for group in groups or () for name in GROUPS[group])


def file_identity(path: Path) -> dict[str, Any]:
    """一个文件的身份：字节数与 SHA-256（折缓存指纹、复用签名与配置快照登记的都是它）。"""
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def panel_identity(panel_dir: Path) -> dict[str, dict[str, Any]]:
    """Batch 2 面板两份 Parquet 的身份（``{文件名: {sha256, size}}``）。"""
    return {PER_SYMBOL_FILE: file_identity(Path(panel_dir) / PER_SYMBOL_FILE), MARKET_FILE: file_identity(Path(panel_dir) / MARKET_FILE)}


# --------------------------------------------------------------------------------------
# 只读加载（硬断言封存）
# --------------------------------------------------------------------------------------
def _assert_file_sealed(path: Path, sealed_from: datetime, name: str) -> None:
    """先只扫时间戳一列：整份文件的最大时刻必须严格早于封存起点（越过即拒绝，一个特征值都不读）。"""
    latest = pl.scan_parquet(path).select(pl.col("timestamp").max()).collect().item()
    if latest is not None and latest.astimezone(UTC) >= sealed_from:
        raise ValueError(f"{name} 读到了封存起点之后的数据：max(timestamp) = {latest.isoformat()} >= {sealed_from.isoformat()}（AGENTS.md 第 6 节）")


def _load_panel(
    path: Path, columns: Sequence[str], sealed_from: datetime, name: str, *, symbols: Sequence[str] | None = None,
    start: datetime | None = None, end: datetime | None = None, keys: pl.DataFrame | None = None,
    key_columns: Sequence[str] = KEY_COLUMNS,
) -> pl.DataFrame:
    key_columns = tuple(key_columns)
    if not path.is_file():
        raise FileNotFoundError(f"{name}：找不到 {path}（先跑 scripts/build_p23_dev_panels.py --target batch2）")
    _assert_file_sealed(path, sealed_from, name)
    scan = pl.scan_parquet(path).select(*key_columns, *columns)
    if symbols is not None:
        scan = scan.filter(pl.col("symbol").is_in(list(symbols)))
    if start is not None:
        scan = scan.filter(pl.col("timestamp") >= start)
    if end is not None:
        scan = scan.filter(pl.col("timestamp") <= end)
    if keys is not None:  # 只要这些主键的行（样本表里的候选样本）；主键唯一性仍对读回的全部行断言
        scan = scan.join(keys.select(*key_columns).lazy(), on=list(key_columns), how="semi")
    frame = scan.collect()
    assert_sealed(frame, sealed_from, name)
    if frame.select(pl.struct(key_columns).n_unique()).item() != frame.height:
        raise ValueError(f"{name}：{path.name} 的主键 ({', '.join(key_columns)}) 有重复")
    return frame.sort(*key_columns)


def load_per_symbol(
    panel_dir: Path, names: Sequence[str], *, sealed_from: datetime | None = None, symbols: Sequence[str] | None = None,
    start: datetime | None = None, end: datetime | None = None, keys: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """逐币种表：只读需要的特征列（主键唯一、``max(timestamp) < sealed_from``），可按合约、时间窗与主键集合过滤。

    ``sealed_from`` 缺省取开发与内部验证池的封存起点 ``DEV_SEALED_FROM``（2026-06-01）：这条读取路径没有不封存的取值。
    ``keys`` 给出 ``(symbol, timestamp)`` 主键表时只读回这些行（半连接；封存断言在此之前对整份文件的时间戳做过）。"""
    names = tuple(names)
    if unknown := sorted(set(names) - set(PANEL_PER_SYMBOL_COLUMNS)):
        raise ValueError(f"逐币种表没有这些列：{unknown}（可选：{list(PANEL_PER_SYMBOL_COLUMNS)}）")
    return _load_panel(
        Path(panel_dir) / PER_SYMBOL_FILE, names, sealed_from or DEV_SEALED_FROM, f"Batch 2 逐币种面板 {panel_dir}", symbols=symbols,
        start=start, end=end, keys=keys,
    )


def load_market(
    panel_dir: Path, *, sealed_from: datetime | None = None, columns: Sequence[str] = MARKET_COLUMNS, start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    """市场级表（1H UTC 整点一行）：只读需要的特征列（时刻唯一、整点对齐、``max(timestamp) < sealed_from``；缺省同上）。"""
    columns = tuple(columns)
    if unknown := sorted(set(columns) - set(MARKET_COLUMNS)):
        raise ValueError(f"市场级表没有这些列：{unknown}（可选：{list(MARKET_COLUMNS)}）")
    frame = _load_panel(
        Path(panel_dir) / MARKET_FILE, columns, sealed_from or DEV_SEALED_FROM, f"Batch 2 市场面板 {panel_dir}", start=start, end=end,
        key_columns=("timestamp",),
    )
    if frame.height and not (frame["timestamp"].dt.epoch("ms") % MS_PER_HOUR == 0).all():
        raise ValueError("Batch 2 市场面板的 timestamp 不全是 1H UTC 整点")
    return frame


# --------------------------------------------------------------------------------------
# 对齐到样本表
# --------------------------------------------------------------------------------------
def _epoch_ms(stamp: datetime) -> int:
    return int(stamp.timestamp() * 1000)


def _hour_index(frame: pl.DataFrame, start: datetime, n_hours: int, name: str) -> np.ndarray:
    epoch = frame["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    origin = _epoch_ms(start)
    if epoch.size and bool(((epoch - origin) % MS_PER_HOUR != 0).any()):
        raise ValueError(f"{name} 的 timestamp 没有落在稠密面板的小时轴上（起点 {start.isoformat()}）")
    hours = (epoch - origin) // MS_PER_HOUR
    if epoch.size and (int(hours.min()) < 0 or int(hours.max()) >= n_hours):
        raise ValueError(f"{name} 的 timestamp 越出稠密面板的小时轴 [{start.isoformat()}, +{n_hours}h)")
    return hours


def to_grid(frame: pl.DataFrame, column: str, symbols: Sequence[str], start: datetime, n_hours: int) -> np.ndarray:
    """逐币种列 → ``[合约, 小时]`` 稠密数组（与 :class:`DensePanel` 同一合约顺序与小时轴）；没有记录的槽位为 NaN。"""
    grid = np.full((len(symbols), n_hours), np.nan)
    if not frame.height:
        return grid
    index = {name: k for k, name in enumerate(symbols)}
    unknown = sorted(set(frame["symbol"].unique().to_list()) - set(index))
    if unknown:
        raise ValueError(f"面板里有 {len(unknown)} 个合约没有落在稠密面板的合约轴上（如 {unknown[0]}）：拒绝，不悄悄丢行")
    rows = frame["symbol"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    grid[rows, _hour_index(frame, start, n_hours, column)] = frame[column].to_numpy().astype(np.float64)
    return grid


def to_hour_grid(frame: pl.DataFrame, column: str, start: datetime, n_hours: int) -> np.ndarray:
    """市场级列 → ``[小时]`` 数组；没有记录的小时为 NaN。"""
    grid = np.full(n_hours, np.nan)
    if not frame.height:
        return grid
    grid[_hour_index(frame, start, n_hours, column)] = frame[column].to_numpy().astype(np.float64)
    return grid


def attach(
    symbol_idx: np.ndarray, hour_idx: np.ndarray, dense: DensePanel, per_symbol: pl.DataFrame, market: pl.DataFrame, names: Sequence[str]
) -> np.ndarray:
    """样本表的 Batch 2 列 ``[n, len(names)]``：逐币种列按 ``(合约下标, 决策小时下标)``、市场级列按决策小时取值；没有记录的行为 NaN。

    逐币种列用排序后的线性主键二分查找（不铺整张 ``[合约, 小时]`` 稠密数组）；主键重复由 :func:`load_per_symbol` / :func:`synthetic_batch2` 保证不出现。"""
    names = tuple(names)
    if unknown := sorted(set(names) - set(PANEL_PER_SYMBOL_COLUMNS) - set(MARKET_FEATURES)):
        raise ValueError(f"Batch 2 面板没有这些列：{unknown}")
    symbol_idx, hour_idx = np.asarray(symbol_idx), np.asarray(hour_idx)
    out = np.full((symbol_idx.size, len(names)), np.nan)
    if not symbol_idx.size:
        return out
    linear = order = None
    if per_symbol.height and any(name in PANEL_PER_SYMBOL_COLUMNS for name in names):
        index = {name: k for k, name in enumerate(dense.symbols)}
        keys = (
            per_symbol["symbol"].replace_strict(index, return_dtype=pl.Int64).to_numpy() * dense.n_hours
            + _hour_index(per_symbol, dense.start, dense.n_hours, "逐币种面板")
        )
        order = np.argsort(keys, kind="stable")
        linear = keys[order]
    lookup = symbol_idx * dense.n_hours + hour_idx
    for k, name in enumerate(names):
        if name in PANEL_PER_SYMBOL_COLUMNS:
            if linear is None:
                continue
            at = np.minimum(np.searchsorted(linear, lookup), linear.size - 1)
            hit = linear[at] == lookup  # 没有记录的行：定位到的主键与自己的不同，保持 NaN
            if hit.any():
                out[hit, k] = per_symbol[name].to_numpy().astype(np.float64)[order][at[hit]]
        else:
            out[:, k] = to_hour_grid(market, name, dense.start, dense.n_hours)[hour_idx]
    return out


# --------------------------------------------------------------------------------------
# 因果 Regime 缩放
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeScale:
    """回测器消费的 Regime 缩放序列（与 :class:`DensePanel` 同一小时轴）。没有市场级记录的小时系数为 1.0、``n_active = −1``。"""

    mode: str
    defillama_lag: int
    start: datetime
    multipliers: np.ndarray  # [n_hours] float64
    scores: np.ndarray  # [n_hours] float64：合成得分 R_t（没有记录的小时为 NaN）
    n_active: np.ndarray  # [n_hours] int16：参与的指标数（没有记录的小时为 −1）

    @property
    def n_hours(self) -> int:
        return int(self.multipliers.size)

    def window(self, first: int, stop: int) -> dict[str, Any]:
        """``[first, stop)`` 小时上的只读描述：系数的均值与分位、贴上下限的占比、取中性得分的占比。"""
        m = self.multipliers[first:stop]
        if m.size == 0:
            return {"n_hours": 0}
        low, high = REGIME_FORMULA[self.mode][2:]
        scores = self.scores[first:stop]
        return {
            "n_hours": int(m.size), "mean": float(m.mean()), "min": float(m.min()), "max": float(m.max()),
            "p10": float(np.quantile(m, 0.10)), "p50": float(np.quantile(m, 0.50)), "p90": float(np.quantile(m, 0.90)),
            "share_at_low": float((m <= low + 1e-12).mean()), "share_at_high": float((m >= high - 1e-12).mean()),
            "share_neutral": float((np.isfinite(scores) & (np.abs(scores - REGIME_NEUTRAL) < 1e-12)).mean()),
            "mean_active": float(self.n_active[first:stop][self.n_active[first:stop] >= 0].mean()) if (self.n_active[first:stop] >= 0).any() else None,
        }


def _rolling_percentile(y: np.ndarray) -> np.ndarray:
    """同一 UTC 小时的日度序列 ``y``（有缺失的日子为 NaN）→ 每一天的严格因果经验百分位。

    第 ``d`` 天只看 ``y[d − 365 : d]``（严格早于 d 的 365 天）里的有限观测：``p = (#小于 + 0.5 × #等于) / n``；``n < 90`` 或当天
    的值为 NaN 时记 NaN（该指标不参与）。"""
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    out = np.full(n, np.nan)
    if n == 0:
        return out
    pad = np.concatenate((np.full(REGIME_LOOKBACK_DAYS, np.nan), y))[:-1]
    window = np.lib.stride_tricks.sliding_window_view(pad, REGIME_LOOKBACK_DAYS)  # 第 d 行 = y[d − 365 : d]
    current = y[:, None]
    count = np.isfinite(window).sum(axis=1)
    ok = (count >= REGIME_MIN_DAYS) & np.isfinite(y)
    if ok.any():
        value = ((window < current).sum(axis=1) + 0.5 * (window == current).sum(axis=1)) / np.maximum(count, 1)
        out[ok] = value[ok]
    return out


def regime_score(
    market: pl.DataFrame, *, defillama_lag: int = 1, indicators: tuple[tuple[str, float], ...] = REGIME_INDICATORS,
) -> dict[str, np.ndarray]:
    """市场级表 → 每个市场级记录的合成得分 ``R_t`` 与参与指标数（登记第 3.2 (B) 节；``indicators`` 缺省是 R0_DEF 的四个，阶段二十九的 R1_B3 给八个）。"""
    if defillama_lag not in REGIME_LAGS:
        raise ValueError(f"DefiLlama 的日度滞后只能是 {list(REGIME_LAGS)}，得到 {defillama_lag!r}")
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    if epoch.size and bool((epoch % MS_PER_HOUR != 0).any()):
        raise ValueError("Regime 序列要求市场级表的 timestamp 是 1H UTC 整点")
    first = int(epoch.min()) if epoch.size else 0
    day0 = first - first % MS_PER_DAY
    days, hours = (epoch - day0) // MS_PER_DAY, (epoch % MS_PER_DAY) // MS_PER_HOUR
    n_days = int(days.max()) + 1 if epoch.size else 0
    percentiles = np.full((len(indicators), n_days, 24), np.nan)
    for j, (name, sign) in enumerate(indicators):
        if name not in market.columns:
            raise ValueError(f"Regime 序列要求市场级表有列 {name}（R1_B3 的另 4 个指标来自 Batch 3 宏面板，经 batch3_features.regime_scale_b3 拼接）")
        column = STABLE_LAG2 if name == REGIME_DEFILLAMA and defillama_lag == 2 else name
        values = np.full((n_days, 24), np.nan)
        values[days, hours] = sign * market[column].to_numpy().astype(np.float64)
        for hour in range(24):
            percentiles[j, :, hour] = _rolling_percentile(values[:, hour])
    n_active = np.isfinite(percentiles).sum(axis=0)
    total = np.nansum(percentiles, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(n_active >= REGIME_MIN_ACTIVE, total / np.maximum(n_active, 1), REGIME_NEUTRAL)
    return {"timestamp_ms": epoch, "score": score[days, hours], "n_active": n_active[days, hours].astype(np.int16)}


def regime_multiplier(score: Any, mode: str) -> np.ndarray:
    """得分 → 乘性缩放系数：``defensive`` 为 ``clip(0.50 + 1.00 × R, 0.50, 1.00)``，``symmetric`` 为 ``0.60 + 0.65 × R``，``r1_b3_defensive`` 同 defensive
    （得分换成 8 指标的 R_b3）。"""
    if mode not in REGIME_FORMULA:
        raise ValueError(f"trading.regime_scale_mode 只能是 {REGIME_OFF!r} / {REGIME_DEFENSIVE!r} / {REGIME_SYMMETRIC!r} / {REGIME_B3!r}，得到 {mode!r}")
    intercept, slope, low, high = REGIME_FORMULA[mode]
    return np.clip(intercept + slope * np.asarray(score, dtype=np.float64), low, high)


def regime_scale(
    market: pl.DataFrame, mode: str, *, start: datetime, n_hours: int, defillama_lag: int = 1, indicators: tuple[tuple[str, float], ...] = REGIME_INDICATORS,
) -> RegimeScale:
    """市场级表 → 与稠密面板同一小时轴的 :class:`RegimeScale`（时刻 ``t`` 的系数只用 ``t`` 当天的记录与严格更早的历史）。``indicators`` 缺省是
    R0_DEF 的四个；``r1_b3_defensive`` 要传 :data:`REGIME_B3_INDICATORS` 并保证表里有 Batch 3 的四列（见 ``batch3_features.regime_scale_b3``）。"""
    if mode == REGIME_OFF:
        raise ValueError("regime_scale：模式为 off 时不生成序列（关闭 = 回测器的原路径）")
    if mode == REGIME_B3 and indicators is REGIME_INDICATORS:
        raise ValueError("r1_b3_defensive 需要 8 个指标（REGIME_B3_INDICATORS）与带 Batch 3 四列的市场级表，请走 batch3_features.regime_scale_b3")
    score = regime_score(market, defillama_lag=defillama_lag, indicators=indicators)
    multipliers, scores, active = np.ones(n_hours), np.full(n_hours, np.nan), np.full(n_hours, -1, dtype=np.int16)
    if score["timestamp_ms"].size:
        hours = (score["timestamp_ms"] - _epoch_ms(start)) // MS_PER_HOUR
        inside = (hours >= 0) & (hours < n_hours)
        multipliers[hours[inside]] = regime_multiplier(score["score"][inside], mode)
        scores[hours[inside]] = score["score"][inside]
        active[hours[inside]] = score["n_active"][inside]
    return RegimeScale(mode=mode, defillama_lag=defillama_lag, start=start, multipliers=multipliers, scores=scores, n_active=active)


# --------------------------------------------------------------------------------------
# 冒烟：由合成行情确定性生成结构相同的面板
# --------------------------------------------------------------------------------------
def _rolling(a: np.ndarray, window: int, fn: Any) -> np.ndarray:
    """沿最后一维的严格因果滚动统计：第 h 列只用 ``[h − window, h − 1]``（前置补 NaN；全 NaN 的窗口结果是 NaN / 0）。"""
    a = np.asarray(a, dtype=np.float64)
    pad = np.concatenate((np.full((*a.shape[:-1], window), np.nan), a), axis=-1)[..., :-1]
    view = np.lib.stride_tricks.sliding_window_view(pad, window, axis=-1)
    with np.errstate(all="ignore"):
        return fn(view)


def _mean(view: np.ndarray) -> np.ndarray:
    count = _count(view)
    with np.errstate(all="ignore"):
        return np.where(count > 0, np.nansum(view, axis=-1) / np.maximum(count, 1.0), np.nan)


def _std(view: np.ndarray) -> np.ndarray:
    count, mean = _count(view), _mean(view)
    with np.errstate(all="ignore"):
        return np.sqrt(np.nansum((view - mean[..., None]) ** 2, axis=-1) / np.maximum(count - 1.0, 1.0))


def _count(view: np.ndarray) -> np.ndarray:
    return np.isfinite(view).sum(axis=-1).astype(np.float64)


def _stamps(start: datetime, hours: np.ndarray) -> pl.Series:
    return pl.Series([start + HOUR * int(hour) for hour in hours], dtype=pl.Datetime("ms", "UTC"))


def synthetic_batch2(dense: DensePanel, *, seed: int = 23) -> tuple[pl.DataFrame, pl.DataFrame]:
    """合成面板（冒烟 / 调用方传入内存面板的运行）：由行情与固定种子确定性生成，列名、主键与正式面板相同、数值无研究含义。"""
    rng = np.random.default_rng(seed)
    n_symbols, n_hours = dense.n_symbols, dense.n_hours
    noise = rng.standard_normal((n_symbols, n_hours))
    ar = np.zeros_like(noise)
    ar[:, 0] = noise[:, 0]
    for hour in range(1, n_hours):
        ar[:, hour] = 0.9 * ar[:, hour - 1] + 0.1 * noise[:, hour]
    close = 1e-4 * ar
    high = close + 2e-5 * np.abs(rng.standard_normal((n_symbols, n_hours)))
    low = close - 2e-5 * np.abs(rng.standard_normal((n_symbols, n_hours)))
    prem_z = (close - _rolling(close, 168, _mean)) / (_rolling(close, 168, _std) + 1e-8)
    prem_range = _rolling(high - low, 24, _mean)
    prem_chg = _rolling(close, 24, _mean) - np.concatenate((np.full((n_symbols, 24), np.nan), _rolling(close, 24, _mean)[:, :-24]), axis=1)
    with np.errstate(all="ignore"):
        hl = np.where(dense.valid, (dense.high - dense.low) / dense.close, np.nan)
    hl_valid = _rolling(hl, 24, _count)
    hl_mean = _rolling(hl, 24, _mean)
    with np.errstate(invalid="ignore"):
        rel = np.where(
            (hl_valid >= 16) & np.isfinite(prem_range) & np.isfinite(hl_mean),
            np.clip(np.log((prem_range + 1e-6) / (hl_mean + 1e-4)), -6.0, 2.0), np.nan,
        )
    symbols = np.asarray(dense.symbols)[np.flatnonzero(dense.valid) // n_hours]
    hours = np.flatnonzero(dense.valid) % n_hours
    per_symbol = pl.DataFrame(
        {
            "symbol": symbols, "timestamp": _stamps(dense.start, hours),
            "prem_z_168h": prem_z[dense.valid], "prem_chg_24h": prem_chg[dense.valid], "prem_range_rel_hl": rel[dense.valid],
        }
    )
    market_noise = rng.standard_normal((n_hours, 4))
    market_ar = np.zeros_like(market_noise)
    market_ar[0] = market_noise[0]
    for hour in range(1, n_hours):
        market_ar[hour] = 0.95 * market_ar[hour - 1] + 0.05 * market_noise[hour]
    no_dvol = np.arange(n_hours) < 24 * 20  # 前 20 天没有 DVOL：与 Deribit 的历史起点同构（dvol_avail = 0.0、DVOL 列保持 NaN）
    lag2 = np.concatenate((np.full(48, np.nan), market_ar[:-48, 0])) if n_hours > 48 else np.full(n_hours, np.nan)
    market = pl.DataFrame(
        {
            "timestamp": _stamps(dense.start, np.arange(n_hours)),
            "stable_mcap_chg_30d": market_ar[:, 0], "btc_iv_rv_spread": np.where(no_dvol, np.nan, market_ar[:, 1]),
            "btc_dvol_chg_24h": np.where(no_dvol, np.nan, market_ar[:, 2]), "cb_btc_vol_share_24h": market_ar[:, 3],
            "dvol_avail": np.where(no_dvol, 0.0, 1.0), STABLE_LAG2: lag2,
        }
    )
    return per_symbol, market


# --------------------------------------------------------------------------------------
# 只读统计（Pack P 机械 Pre-Check）
# --------------------------------------------------------------------------------------
def average_ranks(values: np.ndarray) -> np.ndarray:
    """并列取平均名次（1 起）；全部为 1 维有限值。"""
    _, inverse, counts = np.unique(np.asarray(values, dtype=np.float64), return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]


def spearman(a: np.ndarray, b: np.ndarray, *, min_pairs: int = 3) -> float | None:
    """Spearman 秩相关（两边都有限的配对；配对不足 ``min_pairs`` 或任一侧名次无变异时 ``None``）。"""
    x, y = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(f"spearman：两个数组的长度不一致 {x.size} / {y.size}")
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < min_pairs:
        return None
    ra, rb = average_ranks(x[mask]), average_ranks(y[mask])
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else None


def newey_west_t(values: np.ndarray, lag: int = NW_LAG) -> float | None:
    """均值的 Newey-West t 统计量（Bartlett 权重 ``1 − l / (lag + 1)``；与阶段二十二-A 审计同一口径）。"""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return None
    centred = x - x.mean()
    long_run = float((centred * centred).sum()) / n
    for shift in range(1, lag + 1):
        long_run += 2.0 * (1.0 - shift / (lag + 1)) * float((centred[shift:] * centred[:-shift]).sum()) / n
    return float(x.mean() / math.sqrt(long_run / n)) if long_run > 0 else None


def daily_spearman(feature: np.ndarray, other: np.ndarray, rows_day: np.ndarray, n_days: int) -> np.ndarray:
    """逐决策日的截面 Spearman(feature, other)（成员 = 两者都有限的样本；不足 ``MIN_CS_MEMBERS`` 个成员的日子记 NaN）。"""
    out = np.full(n_days, np.nan)
    if rows_day.size == 0:
        return out
    edges = np.flatnonzero(np.diff(rows_day)) + 1
    for start, stop in zip(np.concatenate(([0], edges)), np.concatenate((edges, [rows_day.size])), strict=True):
        block_f, block_o = feature[start:stop], other[start:stop]
        mask = np.isfinite(block_f) & np.isfinite(block_o)
        if int(mask.sum()) >= MIN_CS_MEMBERS:
            value = spearman(block_f[mask], block_o[mask], min_pairs=MIN_CS_MEMBERS)
            if value is not None:
                out[rows_day[start]] = value
    return out


# --------------------------------------------------------------------------------------
# Pack P 机械 Pre-Check（登记第 3.2 (A) 节；口径 K10：合并截面 Spearman 定准入、逐日截面均值只作参照）
# --------------------------------------------------------------------------------------
PACK_P_ADMIT_RHO = 0.45  # max |Spearman ρ| 不超过它 → Pack P 锁定为 3 维；否则自动剔除 prem_range_rel_hl、锁定 2 维
PACK_P_IF_ADMITTED: tuple[str, ...] = ("prem_z_168h", "prem_chg_24h", "prem_range_rel_hl")
PACK_P_IF_REJECTED: tuple[str, ...] = ("prem_z_168h", "prem_chg_24h")
ERAS: tuple[tuple[str, str, str], ...] = (  # 三时代（与横向对比的同一分段；恰好铺满 21 折）
    ("2021-03 ~ 2022-11", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11", "2022-12-01", "2023-11-30"),
    ("2023-12 ~ 2026-05", "2023-12-01", "2026-05-31"),
)


def _mean_block(values: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    part = values[mask & np.isfinite(values)]
    if part.size == 0:
        return {"n_days": 0, "mean": None, "std": None, "icir": None}
    std = float(part.std(ddof=1)) if part.size >= 2 else 0.0
    return {"n_days": int(part.size), "mean": float(part.mean()), "std": std if part.size >= 2 else None, "icir": float(part.mean()) / std if std > 0 else None}


def pack_p_precheck(
    feature: np.ndarray, table_features: np.ndarray, labels: np.ndarray, rows_day: np.ndarray, n_days: int,
    day_fold: np.ndarray, day_era: np.ndarray, *, names: Sequence[str], admit_rho: float = PACK_P_ADMIT_RHO,
) -> dict[str, Any]:
    """``prem_range_rel_hl`` 的机械准入统计（纯函数；行按 ``rows_day`` 升序）。

    * **合并截面正交性**（定准入）：把全部选中行（21 折测试窗、每日 00:00 UTC 决策、入窗资格成立）合并成一个截面，对 28 维同源特征逐列算
      Spearman（两边都有限的配对），取 ``max |ρ|``；不超过 ``admit_rho`` 即准入；
    * **逐日截面均值**（只作参照）：逐决策日 Spearman 的均值与 ICIR；
    * **截面 Rank IC**：对 ``labels``（残差标签）的逐日 Spearman——全期、三时代、逐折、近 10 折与 Newey-West t。
    """
    feature, table_features, labels = np.asarray(feature, dtype=np.float64), np.asarray(table_features, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    orthogonal: list[dict[str, Any]] = []
    for k, name in enumerate(names):
        pooled = spearman(feature, table_features[:, k], min_pairs=30)
        daily = daily_spearman(feature, table_features[:, k], rows_day, n_days)
        block = _mean_block(daily, np.ones(n_days, dtype=bool))
        orthogonal.append({
            "name": name, "n_pairs": int((np.isfinite(feature) & np.isfinite(table_features[:, k])).sum()), "pooled_rho": pooled,
            "daily_mean": block["mean"], "daily_icir": block["icir"], "n_days": block["n_days"],
        })
    scored = [entry for entry in orthogonal if entry["pooled_rho"] is not None]
    worst = max(scored, key=lambda entry: abs(entry["pooled_rho"])) if scored else None
    admitted = worst is not None and abs(worst["pooled_rho"]) <= admit_rho
    ic = daily_spearman(feature, labels, rows_day, n_days)
    base = _mean_block(ic, np.ones(n_days, dtype=bool))
    finite = ic[np.isfinite(ic)]
    per_fold = [{"fold": k, **_mean_block(ic, day_fold == k)} for k in range(int(day_fold.max()) + 1)] if day_fold.size and (day_fold >= 0).any() else []
    recent = [entry["mean"] for entry in per_fold[-10:] if entry["mean"] is not None]
    return {
        "n_rows": int(feature.size), "n_rows_feature_finite": int(np.isfinite(feature).sum()),
        "orthogonality": orthogonal,
        "max_abs_rho": None if worst is None else abs(worst["pooled_rho"]), "max_abs_rho_feature": None if worst is None else worst["name"],
        "daily_reference_max_abs_mean": max((abs(entry["daily_mean"]) for entry in orthogonal if entry["daily_mean"] is not None), default=None),
        "rank_ic": {
            **base, "std": float(finite.std(ddof=1)) if finite.size >= 2 else None,
            "t_iid": base["icir"] * math.sqrt(finite.size) if base["icir"] is not None else None,
            "t_newey_west": newey_west_t(ic), "newey_west_lag_days": NW_LAG, "positive_share": float((finite > 0).mean()) if finite.size else None,
            "eras": [{**_mean_block(ic, day_era == k), "label": label} for k, (label, _, _) in enumerate(ERAS)],
            "per_fold": per_fold, "recent_10_fold_mean": float(np.mean(recent)) if recent else None,
        },
        "verdict": {"threshold": admit_rho, "admitted": bool(admitted), "pack_p": list(PACK_P_IF_ADMITTED if admitted else PACK_P_IF_REJECTED)},
    }


__all__ = [
    "B3_CORE", "ERAS", "GROUPS", "GROUP_LABELS", "MARKET_COLUMNS", "MARKET_FEATURES", "MARKET_FILE", "PACK_B3", "PACK_M", "PACK_P", "PACK_P_ADMIT_RHO",
    "PACK_P_IF_ADMITTED", "PACK_P_IF_REJECTED", "PANEL_PER_SYMBOL_COLUMNS", "PER_SYMBOL_COLUMNS", "PER_SYMBOL_FILE",
    "REGIME_B3", "REGIME_B3_INDICATORS", "REGIME_DEFENSIVE", "REGIME_DEFILLAMA", "REGIME_FORMULA", "REGIME_INDICATORS", "REGIME_LAGS",
    "REGIME_LOOKBACK_DAYS", "REGIME_MIN_ACTIVE", "REGIME_MIN_DAYS", "REGIME_MODES", "REGIME_MODE_LABELS", "REGIME_NEUTRAL", "REGIME_OFF",
    "REGIME_RULE", "REGIME_RULES", "REGIME_SYMMETRIC", "STABLE_LAG2",
    "RegimeScale", "attach", "average_ranks", "daily_spearman", "default_panel_dir", "feature_names", "file_identity", "load_market",
    "load_per_symbol", "newey_west_t", "pack_p_precheck", "panel_identity", "parse_groups", "regime_multiplier", "regime_rule", "regime_scale",
    "regime_score", "spearman", "synthetic_batch2", "to_grid", "to_hour_grid",
]
