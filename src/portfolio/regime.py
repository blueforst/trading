"""【统一账户组合层 · 阶段二十四 Track 2】纯规则三支柱的外部因果 Regime 缩放（按锁定公式独立实现）。

`R0_DEF` 的公式与登记口径（docs/PHASE24_REGISTER.md 第 3.5 节、口径 K14 / K15）与独立 AI 线在阶段二十三
落地的因果 Regime 缩放完全同一套：四个带符号市场级指标在 ``[t − 365d, t − 1d]`` 的**同一 UTC 小时**历史上取
严格因果的经验百分位（窗口内有限观测 ≥ 90 才参与），≥ 2 个指标参与时取平均得合成得分 ``R_t``（否则取中性
0.5），乘数 ``m_t = clip(0.50 + 1.00 × R_t, 0.50, 1.00)``；DefiLlama 稳定币市值用 T−1 日度滞后。架构隔离
（组合层不得导入第 5 分支）要求本模块按同一锁定公式用纯 NumPy **独立复刻**，并在单测
（``tests/test_phase24_rule_regime.py``）里断言两个实现对同一输入面板的输出**最大绝对差 = 0.0**。

* :func:`load_market_panel`：只读市场级面板（1H UTC 整点一行、时刻唯一），读入前先只扫时间戳一列、硬断言
  ``max(timestamp) < DEV_SEALED_FROM``（越过封存起点即拒绝，一个特征值都不读）；
* :func:`regime_scale`：市场级表 → 与回放窗口同一小时轴的 :class:`RegimeScale`（``.multipliers`` 逐小时系数、
  ``.scores`` 合成得分、``.n_active`` 参与指标数）；时刻 ``t`` 的系数只用 ``t`` 当天的记录与严格更早的历史；
* :class:`RegimeOverlay`：交给统一账户（:mod:`src.portfolio.tri_pillar`）的叠加包（缩放序列 + 目标支柱）；
  ``None`` = 关闭（引擎读不到任何新状态，原路径逐字节不变）。
* :func:`synthetic_market`：冒烟专用的合成市场级面板（确定性噪声，数值无研究含义，只写内存 / ``outputs/``）。

阶段二十九 Track 3（docs/PHASE29_REGISTER.md 第 3.4 节、口径 K29-14）在同一接线点上新增三个**默认关闭**的零参数开关，每个都是一条与回放
窗口同一小时轴的乘数序列，按目标支柱合成（同一支柱上多个开关的乘数相乘）后交给 :class:`RegimeOverlay`：

* ``cta_inverse_r_scale``：``m_cta = clip(1.50 − R_t, 0.50, 1.00)``（``R_t`` 与 ``R0_DEF`` 同一合成得分，斜率取负），只乘 CTA 新开仓；
* ``oi_dvol_gate_min_pct``：``btc_dvol_chg_24h`` 的 365 日因果分位 ``>= 阈值`` 才允许 OI_Rev 开新仓（分位缺失时中性放行 → 乘数 1.0；否则 0.0）；
* ``tradfi_guard``：``S_tradfi = mean(pct(−VIX), pct(−HY_OAS), pct(−DXY_30d))``（Batch 3 面板，``n < 90`` 不参与、有效 ``< 2`` 取 0.50），
  ``clip(0.50 + S_tradfi, 0.50, 1.00)`` 乘 CTA 与 OI_Rev 的新开仓。
全关时 :class:`RegimeOverlay` 的构造、字段与行为与阶段二十四逐字节相同（引擎读到的仍是 ``scale.multipliers``）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM

# --------------------------------------------------------------------------------------
# 锁定的公式常数（与登记第 3.5 节逐项一致）
# --------------------------------------------------------------------------------------
MARKET_PANEL = "outputs/p23_dev_batch2_panel/market_1h.parquet"  # 市场级面板的缺省路径（portfolio.regime_market_panel 可改）
BATCH3_PANEL = "outputs/p29_dev_batch3_panel/macro_1h.parquet"  # Batch 3 宏面板的缺省路径（portfolio.batch3_market_panel 可改；阶段二十九 Track 3）
REGIME_OFF, REGIME_DEFENSIVE = "off", "defensive"
REGIME_CODE: dict[str, str] = {REGIME_DEFENSIVE: "R0_DEF"}  # 登记里的模式代号
# 阶段二十九 Track 3 的三个默认关闭开关（配置键 = 这里的名字）
CTA_INVERSE_R, OI_DVOL_GATE, TRADFI_GUARD = "cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard"
BARBELL_SWITCHES: tuple[str, ...] = (CTA_INVERSE_R, OI_DVOL_GATE, TRADFI_GUARD)
BARBELL_TARGETS: dict[str, tuple[str, ...]] = {CTA_INVERSE_R: ("cta",), OI_DVOL_GATE: ("oi",), TRADFI_GUARD: ("cta", "oi")}
OI_DVOL_INDICATOR = "btc_dvol_chg_24h"  # 波动冲击门控读的指标（方向 +1：分位高 = 波动放大）
TRADFI_INDICATORS: tuple[tuple[str, float], ...] = (("vix_level", -1.0), ("hy_oas_level", -1.0), ("dxy_chg_30d", -1.0))  # TradFi 压力：三项都是负向
BARBELL_RULE: dict[str, str] = {
    CTA_INVERSE_R: "CTA 新开仓目标权重 × clip(1.50 − R_t, 0.50, 1.00)，R_t 与 R0_DEF 同一合成得分",
    OI_DVOL_GATE: "OI_Rev 新开仓门控：btc_dvol_chg_24h 的 365 日因果分位 >= 阈值才放行（分位缺失中性放行；平仓 / 止损不受限）",
    TRADFI_GUARD: "CTA 与 OI_Rev 新开仓目标权重 × clip(0.50 + S_tradfi, 0.50, 1.00)，S_tradfi = mean(pct(−VIX), pct(−HY_OAS), pct(−DXY_30d))",
}
REGIME_INDICATORS: tuple[tuple[str, float], ...] = (  # (列名, 符号)：稳定的 +28 天市值变化 / IV−RV 利差 / DVOL 日变化为正贡献，Coinbase 成交占比为负贡献
    ("stable_mcap_chg_30d", 1.0), ("btc_iv_rv_spread", 1.0), ("btc_dvol_chg_24h", 1.0), ("cb_btc_vol_share_24h", -1.0),
)
REGIME_DEFILLAMA = "stable_mcap_chg_30d"  # DefiLlama 的日度滞后锁定 T−1（口径 K14；没有 T−2 敏感性格）
REGIME_LOOKBACK_DAYS = 365  # 历史窗口 [t − 365d, t − 1d]，只在与 t 相同 UTC 小时的日度序列上取样
REGIME_MIN_DAYS = 90  # 窗口内有限观测不足 90 个时该指标不参与
REGIME_MIN_ACTIVE = 2  # 参与指标不足 2 个时得分取中性值
REGIME_NEUTRAL = 0.5
REGIME_FORMULA: dict[str, tuple[float, float, float, float]] = {  # 模式 → (截距, 斜率, 下限, 上限)：m = clip(截距 + 斜率 × R, 下限, 上限)
    REGIME_DEFENSIVE: (0.50, 1.00, 0.50, 1.00),
    CTA_INVERSE_R: (1.50, -1.00, 0.50, 1.00),  # 阶段二十九 Track 3：R_t = 0.5（中性）时乘数恰为 1.0
    TRADFI_GUARD: (0.50, 1.00, 0.50, 1.00),
    OI_DVOL_GATE: (0.0, 0.0, 0.0, 1.0),  # 门控：乘数只有 0（拦截）/ 1（放行）两档
}
REGIME_RULE = "Regime 缩放：四个带符号市场级指标在 [t−365d, t−1d] 同一 UTC 小时历史上的因果经验百分位取平均，乘在新开仓目标权重上"
REGIME_TARGET_PILLARS: tuple[str, ...] = ("cta", "oi")  # 叠加允许的目标支柱（统一账户的支柱名；配置里 OI_Rev 写作 oi_rev）
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000


# --------------------------------------------------------------------------------------
# 只读加载（硬断言封存）
# --------------------------------------------------------------------------------------
def file_identity(path: Path) -> dict[str, Any]:
    """一个文件的身份：字节数与 SHA-256（运行汇总登记市场级面板来源用）。"""
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def load_market_panel(path: str | Path) -> pl.DataFrame:
    """市场级面板（1H UTC 整点一行）→ 只读 Regime 需要的五列（时刻唯一、整点对齐）。

    先只扫时间戳一列：整份文件的最大时刻必须严格早于 :data:`src.config.DEV_SEALED_FROM`（2026-06-01），
    越过封存起点即拒绝（一个特征值都不读）。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"市场级面板：找不到 {path}（先跑 Batch 2 开发批面板导出）")
    latest = pl.scan_parquet(path).select(pl.col("timestamp").max()).collect().item()
    if latest is not None and latest.astimezone(UTC) >= DEV_SEALED_FROM:
        raise ValueError(
            f"市场级面板 {path.name} 读到了封存起点之后的数据：max(timestamp) = {latest.isoformat()} >= "
            f"{DEV_SEALED_FROM.isoformat()}（AGENTS.md 第 6 节）"
        )
    frame = pl.read_parquet(path).select("timestamp", *(name for name, _ in REGIME_INDICATORS)).sort("timestamp")
    if frame.height:
        if frame.select(pl.struct("timestamp").n_unique()).item() != frame.height:
            raise ValueError(f"市场级面板 {path.name} 的 timestamp 有重复")
        if not (frame["timestamp"].dt.epoch("ms") % MS_PER_HOUR == 0).all():
            raise ValueError(f"市场级面板 {path.name} 的 timestamp 不全是 1H UTC 整点")
    return frame


def load_batch3_panel(path: str | Path) -> pl.DataFrame:
    """Batch 3 宏面板（1H UTC 整点一行）→ 只读 ``tradfi_guard`` 需要的三列 + 时刻（时刻唯一、整点对齐；先只扫时间戳硬断言封存）。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch 3 宏面板：找不到 {path}（先跑阶段二十九 Track 1 的面板导出）")
    latest = pl.scan_parquet(path).select(pl.col("timestamp").max()).collect().item()
    if latest is not None and latest.astimezone(UTC) >= DEV_SEALED_FROM:
        raise ValueError(
            f"Batch 3 宏面板 {path.name} 读到了封存起点之后的数据：max(timestamp) = {latest.isoformat()} >= "
            f"{DEV_SEALED_FROM.isoformat()}（AGENTS.md 第 6 节）"
        )
    names = tuple(name for name, _ in TRADFI_INDICATORS)
    frame = pl.read_parquet(path).select("timestamp", *names).sort("timestamp")
    if frame.height:
        if frame.select(pl.struct("timestamp").n_unique()).item() != frame.height:
            raise ValueError(f"Batch 3 宏面板 {path.name} 的 timestamp 有重复")
        if not (frame["timestamp"].dt.epoch("ms") % MS_PER_HOUR == 0).all():
            raise ValueError(f"Batch 3 宏面板 {path.name} 的 timestamp 不全是 1H UTC 整点")
    return frame


def synthetic_market(start: datetime, n_hours: int, *, seed: int = 24) -> pl.DataFrame:
    """冒烟专用的合成市场级面板：与正式面板同列名、由固定种子确定性生成，数值无研究含义。"""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_hours, len(REGIME_INDICATORS)))
    ar = np.zeros_like(noise)
    ar[0] = noise[0]
    for hour in range(1, n_hours):
        ar[hour] = 0.95 * ar[hour - 1] + 0.05 * noise[hour]
    stamps = pl.Series([start + timedelta(hours=hour) for hour in range(n_hours)], dtype=pl.Datetime("ms", "UTC"))
    return pl.DataFrame({"timestamp": stamps, **{name: ar[:, j] for j, (name, _) in enumerate(REGIME_INDICATORS)}})


# --------------------------------------------------------------------------------------
# 因果 Regime 缩放（与登记第 3.5 节同一锁定公式；独立复刻，零上层依赖）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeScale:
    """回放窗口消费的 Regime 缩放序列（与回放小时轴同一原点与长度）。没有市场级记录的小时系数为 1.0、``n_active = −1``。"""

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


@dataclass(frozen=True)
class RegimeOverlay:
    """统一账户的体制叠加包（缺省 ``None`` = 关闭）：缩放序列 + 目标支柱（:data:`REGIME_TARGET_PILLARS` 的账户支柱名）。

    阶段二十九 Track 3 起 ``pillar_multipliers`` 可给每个目标支柱一条**合成后**的乘数序列（同一支柱上多个开关的乘数相乘，与 ``scale`` 同一小时轴）；
    ``None``（缺省，阶段二十四的叠加）时每个目标支柱都读 ``scale.multipliers``。``components`` 登记参与的开关名（只读）。"""

    scale: RegimeScale
    targets: tuple[str, ...]
    pillar_multipliers: dict[str, np.ndarray] | None = None
    components: tuple[str, ...] = ()
    component_scales: dict[str, RegimeScale] | None = None  # 阶段二十九 Track 3：逐开关的序列（汇总统计用）

    def __post_init__(self) -> None:
        if not self.targets:
            raise ValueError("RegimeOverlay 的目标支柱不能为空（关闭 = 不传叠加包）")
        if unknown := sorted(set(self.targets) - set(REGIME_TARGET_PILLARS)):
            raise ValueError(f"RegimeOverlay 的目标支柱只能是 {REGIME_TARGET_PILLARS}，得到 {unknown}")
        if not hasattr(self.scale, "multipliers"):
            raise ValueError("RegimeOverlay.scale 必须提供 multipliers（与回放窗口同一小时轴的系数序列）")
        if self.pillar_multipliers is not None:
            if unknown := sorted(set(self.pillar_multipliers) - set(self.targets)):
                raise ValueError(f"逐支柱乘数只能给目标支柱，多出 {unknown}")
            for pillar, series in self.pillar_multipliers.items():
                if np.asarray(series).shape != (self.scale.n_hours,):
                    raise ValueError(f"支柱 {pillar} 的乘数序列必须与回放窗口同一小时轴（{self.scale.n_hours} 小时）")

    def multiplier_for(self, pillar: str, i: int) -> float | None:
        """小时 ``i``（相对窗口起点）目标支柱的体制乘数 ``m_t``；该支柱不在目标里 → ``None``（引擎按原路径）。"""
        if pillar not in self.targets:
            return None
        if self.pillar_multipliers is not None and pillar in self.pillar_multipliers:
            return float(self.pillar_multipliers[pillar][i])
        return float(self.scale.multipliers[i])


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


def _indicator_percentiles(
    market: pl.DataFrame, *, defillama_lag: int, indicators: tuple[tuple[str, float], ...] = REGIME_INDICATORS,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    """市场级表 → ``(epoch_ms, day0_ms, days, hours, 逐指标 × 逐日 × 逐 UTC 小时的因果百分位)``（共同内部步骤）。"""
    if defillama_lag != 1:
        raise ValueError(f"Track 2 的 DefiLlama 日度滞后锁定为 T−1（defillama_lag = 1），得到 {defillama_lag!r}")
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    if epoch.size and bool((epoch % MS_PER_HOUR != 0).any()):
        raise ValueError("Regime 序列要求市场级表的 timestamp 是 1H UTC 整点")
    first = int(epoch.min()) if epoch.size else 0
    day0 = first - first % MS_PER_DAY
    days, hours = (epoch - day0) // MS_PER_DAY, (epoch % MS_PER_DAY) // MS_PER_HOUR
    n_days = int(days.max()) + 1 if epoch.size else 0
    percentiles = np.full((len(indicators), n_days, 24), np.nan)
    for j, (name, sign) in enumerate(indicators):
        values = np.full((n_days, 24), np.nan)
        values[days, hours] = sign * market[name].to_numpy().astype(np.float64)
        for hour in range(24):
            percentiles[j, :, hour] = _rolling_percentile(values[:, hour])
    return epoch, int(day0), days, hours, percentiles


def regime_score(
    market: pl.DataFrame, *, defillama_lag: int = 1, indicators: tuple[tuple[str, float], ...] = REGIME_INDICATORS,
) -> dict[str, np.ndarray]:
    """市场级表 → 每个市场级记录的合成得分 ``R_t`` 与参与指标数（登记第 3.5 节；``indicators`` 缺省是 R0_DEF 的四个，阶段二十九 Track 3 另给
    TradFi 三项）。"""
    epoch, _, days, hours, percentiles = _indicator_percentiles(market, defillama_lag=defillama_lag, indicators=indicators)
    n_active = np.isfinite(percentiles).sum(axis=0)
    total = np.nansum(percentiles, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(n_active >= REGIME_MIN_ACTIVE, total / np.maximum(n_active, 1), REGIME_NEUTRAL)
    return {"timestamp_ms": epoch, "score": score[days, hours], "n_active": n_active[days, hours].astype(np.int16)}


def regime_detail(
    market: pl.DataFrame, *, defillama_lag: int = 1, indicators: tuple[tuple[str, float], ...] = REGIME_INDICATORS,
) -> dict[str, Any]:
    """只读体检用：每个市场级记录上**逐指标**的因果百分位（与 :func:`regime_score` 同一套内部计算）。

    返回 ``{"timestamp_ms", "day0_ms", 指标名 → [n] float64}``；体检脚本据此把每个决策日 00:00 UTC 的百分位
    分到低 / 中 / 高三分位（口径 K15），合成得分另用 :func:`regime_score` 分一次。"""
    epoch, day0, days, hours, percentiles = _indicator_percentiles(market, defillama_lag=defillama_lag, indicators=indicators)
    out: dict[str, Any] = {"timestamp_ms": epoch, "day0_ms": day0}
    for j, (name, _) in enumerate(indicators):
        out[name] = percentiles[j, days, hours]
    return out


def regime_multiplier(score: Any, mode: str) -> np.ndarray:
    """得分 → 乘性缩放系数：``defensive`` 为 ``clip(0.50 + 1.00 × R, 0.50, 1.00)``；阶段二十九 Track 3 的 ``cta_inverse_r_scale`` / ``tradfi_guard``
    同一张 :data:`REGIME_FORMULA` 表（门控 ``oi_dvol_gate_min_pct`` 不走这里，见 :func:`barbell_scale`）。"""
    if mode not in (REGIME_DEFENSIVE, CTA_INVERSE_R, TRADFI_GUARD):
        raise ValueError(f"乘数公式只登记了 {REGIME_DEFENSIVE!r} / {CTA_INVERSE_R!r} / {TRADFI_GUARD!r}，得到 {mode!r}")
    intercept, slope, low, high = REGIME_FORMULA[mode]
    return np.clip(intercept + slope * np.asarray(score, dtype=np.float64), low, high)


def regime_scale(market: pl.DataFrame, mode: str, *, start: datetime, n_hours: int, defillama_lag: int = 1) -> RegimeScale:
    """市场级表 → 与回放窗口同一小时轴的 :class:`RegimeScale`（时刻 ``t`` 的系数只用 ``t`` 当天的记录与严格更早的历史）。"""
    if mode == REGIME_OFF:
        raise ValueError("regime_scale：模式为 off 时不生成序列（关闭 = 引擎的原路径）")
    score = regime_score(market, defillama_lag=defillama_lag)
    multipliers, scores, active = np.ones(n_hours), np.full(n_hours, np.nan), np.full(n_hours, -1, dtype=np.int16)
    if score["timestamp_ms"].size:
        origin = int(start.timestamp() * 1000)  # 与小时轴同一原点的纪元毫秒
        hours = (score["timestamp_ms"] - origin) // MS_PER_HOUR
        inside = (hours >= 0) & (hours < n_hours)
        multipliers[hours[inside]] = regime_multiplier(score["score"][inside], mode)
        scores[hours[inside]] = score["score"][inside]
        active[hours[inside]] = score["n_active"][inside]
    return RegimeScale(mode=mode, defillama_lag=defillama_lag, start=start, multipliers=multipliers, scores=scores, n_active=active)


def barbell_scale(market: pl.DataFrame, switch: str, *, start: datetime, n_hours: int, gate_min_pct: float | None = None) -> RegimeScale:
    """阶段二十九 Track 3 的一个开关 → 与回放窗口同一小时轴的 :class:`RegimeScale`（没有市场级记录的小时系数 1.0、``n_active = −1``）。

    Args:
        switch: :data:`BARBELL_SWITCHES` 之一；``oi_dvol_gate_min_pct`` 必须给 ``gate_min_pct``（分位低于阈值 → 0.0，分位缺失 → 中性放行 1.0）。
        market: ``cta_inverse_r_scale`` / ``oi_dvol_gate_min_pct`` 读 Batch 2 市场级表（与 R0_DEF 同一来源），``tradfi_guard`` 读 Batch 3 宏面板。
    """
    if switch == CTA_INVERSE_R:
        score = regime_score(market)
        stamps, values, active = score["timestamp_ms"], score["score"], score["n_active"]
    elif switch == TRADFI_GUARD:
        score = regime_score(market, indicators=TRADFI_INDICATORS)
        stamps, values, active = score["timestamp_ms"], score["score"], score["n_active"]
    elif switch == OI_DVOL_GATE:
        if gate_min_pct is None or not 0.0 < gate_min_pct < 1.0:
            raise ValueError(f"oi_dvol_gate_min_pct 需要 (0, 1) 内的阈值，得到 {gate_min_pct!r}")
        detail = regime_detail(market, indicators=((OI_DVOL_INDICATOR, 1.0),))
        pct = detail[OI_DVOL_INDICATOR]
        stamps, values, active = detail["timestamp_ms"], pct, np.where(np.isfinite(pct), 1, -1).astype(np.int16)
    else:
        raise ValueError(f"barbell_scale 不认识开关 {switch!r}（只能是 {BARBELL_SWITCHES}）")
    multipliers, scores, counts = np.ones(n_hours), np.full(n_hours, np.nan), np.full(n_hours, -1, dtype=np.int16)
    if stamps.size:
        origin = int(start.timestamp() * 1000)  # 与小时轴同一原点的纪元毫秒
        hours = (stamps - origin) // MS_PER_HOUR
        inside = (hours >= 0) & (hours < n_hours)
        if switch == OI_DVOL_GATE:
            picked = values[inside]
            multipliers[hours[inside]] = np.where(np.isfinite(picked) & (picked < gate_min_pct), 0.0, 1.0)
        else:
            multipliers[hours[inside]] = regime_multiplier(values[inside], switch)
        scores[hours[inside]] = values[inside]
        counts[hours[inside]] = active[inside]
    return RegimeScale(mode=switch, defillama_lag=1, start=start, multipliers=multipliers, scores=scores, n_active=counts)


def synthetic_batch3_market(start: datetime, n_hours: int, *, seed: int = 29) -> pl.DataFrame:
    """阶段二十九 Track 3 冒烟专用的合成 Batch 3 宏面板：只含 ``tradfi_guard`` 的三列（确定性噪声，数值无研究含义）。"""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_hours, len(TRADFI_INDICATORS)))
    ar = np.zeros_like(noise)
    ar[0] = noise[0]
    for hour in range(1, n_hours):
        ar[hour] = 0.95 * ar[hour - 1] + 0.05 * noise[hour]
    stamps = pl.Series([start + timedelta(hours=hour) for hour in range(n_hours)], dtype=pl.Datetime("ms", "UTC"))
    return pl.DataFrame({"timestamp": stamps, **{name: ar[:, j] for j, (name, _) in enumerate(TRADFI_INDICATORS)}})


def decision_stats(scale: RegimeScale, mask: np.ndarray) -> dict[str, Any]:
    """布尔掩码选中的小时（如样本外窗口的 4H 决策小时）上系数的只读统计（汇总登记用，字段与 :meth:`RegimeScale.window` 同名）。"""
    m = scale.multipliers[mask]
    if m.size == 0:
        return {"n_hours": 0}
    low, high = REGIME_FORMULA[scale.mode][2:]
    scores = scale.scores[mask]
    active = scale.n_active[mask]
    return {
        "n_hours": int(m.size), "mean": float(m.mean()), "min": float(m.min()), "max": float(m.max()),
        "p10": float(np.quantile(m, 0.10)), "p50": float(np.quantile(m, 0.50)), "p90": float(np.quantile(m, 0.90)),
        "share_at_low": float((m <= low + 1e-12).mean()), "share_at_high": float((m >= high - 1e-12).mean()),
        "share_neutral": float((np.isfinite(scores) & (np.abs(scores - REGIME_NEUTRAL) < 1e-12)).mean()),
        "mean_active": float(active[active >= 0].mean()) if (active >= 0).any() else None,
    }


__all__ = [
    "BARBELL_RULE", "BARBELL_SWITCHES", "BARBELL_TARGETS", "BATCH3_PANEL", "CTA_INVERSE_R", "MARKET_PANEL", "OI_DVOL_GATE", "OI_DVOL_INDICATOR",
    "TRADFI_GUARD", "TRADFI_INDICATORS", "barbell_scale", "load_batch3_panel", "synthetic_batch3_market",
    "REGIME_CODE", "REGIME_DEFENSIVE", "REGIME_DEFILLAMA", "REGIME_FORMULA", "REGIME_INDICATORS",
    "REGIME_LOOKBACK_DAYS", "REGIME_MIN_ACTIVE", "REGIME_MIN_DAYS", "REGIME_NEUTRAL", "REGIME_OFF", "REGIME_RULE",
    "REGIME_TARGET_PILLARS", "RegimeOverlay", "RegimeScale", "decision_stats", "file_identity", "load_market_panel",
    "regime_detail", "regime_multiplier", "regime_scale", "regime_score", "synthetic_market",
]
