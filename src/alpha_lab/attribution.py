"""【Alpha Lab · 阶段 31A Track 1 · 数据底座与解剖 A / B】独立重算 28 维特征、月度成熟 Top-20 币池、
逐小时账本重建、盈利行为拆解（多空腿 / 持仓生命周期 / ADV 层级 / 市场状态）与 5 大行为族归因。

边界铁律：本模块只导入标准库、``numpy``、``polars`` 与共享底座（``src.config`` / ``src.judge``）；
不导入任何策略分支、``src.data_ext`` 或 ``src.paper``；所有面板读取前断言 ``max(timestamp) < 2026-06-01``。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM
from ..judge.universe import DEFAULT_STABLECOIN_BASES

HOUR = timedelta(hours=1)
TS = pl.Datetime("ms", "UTC")
DEV_START = datetime(2021, 3, 1, tzinfo=UTC)
DEV_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
EARLY_START, EARLY_END = "2021-03-01", "2023-11-30"
RECENT_START, RECENT_END = "2023-12-01", "2026-05-31"
N_DEV_DAYS = 1918

# --------------------------------------------------------------------------------------
# 常量：28 维表格特征（与锁定定义同列序）、5 大行为族、币池常数
# --------------------------------------------------------------------------------------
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
N_FEATURES = 28
BEHAVIOR_GROUPS: dict[str, tuple[str, ...]] = {
    "F_MOM_REV": ("ret_4h", "ret_12h", "ret_24h", "ret_72h", "ret_168h", "pos_in_168h"),
    "F_VOL_RANGE": ("vol_12h", "vol_24h", "vol_72h", "vol_168h", "mom_vol_24h", "mom_vol_72h", "mom_vol_168h",
                    "hl_mean_12h", "hl_mean_24h", "hl_mean_168h"),
    "F_FUNDING": ("fund_sum_24h", "fund_sum_72h", "fund_sum_168h", "fund_last_nonzero"),
    "F_VOLUME": ("qvol_rel_4h", "qvol_rel_24h", "qvol_rel_24h_std"),
    "F_ORDERFLOW": ("taker_imb_4h", "taker_imb_12h", "taker_imb_24h", "taker_imb_72h", "taker_imb_168h"),
}
BEHAVIOR_GROUP_ORDER: tuple[str, ...] = tuple(BEHAVIOR_GROUPS)
BEHAVIOR_LABELS = {
    "F_MOM_REV": "动量与短期反转", "F_VOL_RANGE": "波动率与振幅", "F_FUNDING": "资金费拥挤",
    "F_VOLUME": "成交量异动", "F_ORDERFLOW": "主动买卖失衡",
}
HOLDING_BUCKETS: tuple[tuple[str, int, int], ...] = (("Day 1", 1, 1), ("Day 2–3", 2, 3), ("Day 4–7", 4, 7), ("Day 8+", 8, 9999))
ADV_TIERS: tuple[tuple[str, int, int], ...] = (("Tier 1", 1, 5), ("Tier 2", 6, 12), ("Tier 3", 13, 20))

MIN_LIST_BARS = 4320
ADV_WINDOW_BARS = 720
MIN_ADV_USD = 50_000_000.0
TOP_N = 20
MISSING_WINDOW_BARS = 168
MAX_MISSING_RATIO = 0.05
STABLECOIN_BASES = frozenset(DEFAULT_STABLECOIN_BASES)

# 审计对象：代号 → (predictions 目录名, ledger 路径模板, 是否有账本)
RUN_SPECS: dict[str, dict[str, str]] = {
    "LGBM_28": {"run_id": "p23_lgbm_base_v2", "pred_dir": "p23_lgbm_base_v2", "ledger": "p23_lgbm_base_v2/ledger_base_{g}.csv"},
    "MLP_28": {"run_id": "p23_mlp_base_v2", "pred_dir": "p23_mlp_base_v2", "ledger": "p23_mlp_base_v2/ledger_base_{g}.csv"},
    "BL_28_R1": {"run_id": "p23_blend_base_v2_r1", "pred_dir": "p23_blend_base_v2_r1", "ledger": "p23_blend_base_v2_r1/ledger_base_{g}.csv"},
    "REGIME_D": {"run_id": "p23_blend_best_regime_d", "pred_dir": "p23_blend_base_v2_r1", "ledger": "p23_cells/p23_blend_best_regime_d/ledger_{g}.csv"},
    "MH_7030": {"run_id": "p28_mh_24_168_7030", "pred_dir": "p28_mh_24_168_7030", "ledger": "p28_mh_cells/p28_mh_24_168_7030/ledger_{g}.csv"},
}
FILL_TEMPLATES: dict[str, str] = {
    "LGBM_28": "p23_lgbm_base_v2/fills_base_{g}.csv",
    "MLP_28": "p23_mlp_base_v2/fills_base_{g}.csv",
    "BL_28_R1": "p23_blend_base_v2_r1/fills_base_{g}.csv",
    "REGIME_D": "p23_cells/p23_blend_best_regime_d/fills_{g}.csv",
    "MH_7030": "p28_mh_cells/p28_mh_24_168_7030/fills_{g}.csv",
}
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")


# --------------------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------------------
def _to_utc(stamp: datetime | date) -> datetime:
    if isinstance(stamp, datetime):
        return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
    return datetime(stamp.year, stamp.month, stamp.day, tzinfo=UTC)


def assert_dev_sealed(frame: pl.DataFrame, name: str, *, column: str = "timestamp") -> None:
    """断言面板的时间列严格早于封存起点 ``2026-06-01``（空表放行）。"""
    if frame.height == 0:
        return
    latest = frame[column].max()
    if latest is None:
        return
    latest = latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest.astimezone(UTC)
    if latest >= DEV_SEALED_FROM:
        raise ValueError(f"{name} 读到了封存起点之后的数据：max({column}) = {latest.isoformat()} >= {DEV_SEALED_FROM.isoformat()}")


def panel_files(folder: str | Path) -> list[str]:
    folder = Path(folder)
    files = sorted(folder.glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到按月分区的面板：{folder.as_posix()}/year=*/month=*/*.parquet")
    return [f.as_posix() for f in files]


@dataclass
class DenseData:
    """``[合约, 小时]`` 稠密数组（无效槽位为 NaN）；``start`` 是第 0 小时。"""

    symbols: tuple[str, ...]
    start: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote_volume: np.ndarray
    funding_rate: np.ndarray
    valid: np.ndarray
    _cum_valid: np.ndarray | None = None

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_hours(self) -> int:
        return int(self.valid.shape[1])

    @property
    def end(self) -> datetime:
        return self.start + self.n_hours * HOUR

    def index_of(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def hour_index(self, ts: datetime) -> int:
        ts = _to_utc(ts)
        delta = ts - self.start
        i, rest = divmod(int(delta.total_seconds()), 3600)
        if rest or delta.microseconds or delta.days < 0:
            raise ValueError(f"{ts} 不在 [{self.start}, {self.end}] 的 1H 整点网格上")
        return i

    def time_of(self, i: int) -> datetime:
        return self.start + i * HOUR

    @property
    def cum_valid(self) -> np.ndarray:
        if self._cum_valid is None:
            self._cum_valid = np.cumsum(self.valid, axis=1, dtype=np.int32)
        return self._cum_valid

    def bars_before(self, j: int, i: int, window: int) -> int:
        return int(self.cum_valid[j, i] - (self.cum_valid[j, i - window] if i - window >= 0 else 0))

    def cum_qv_window(self, cutoff: int) -> np.ndarray:
        """过去 ``ADV_WINDOW_BARS`` 小时槽位成交额之和（缺线记 0；含 ``cutoff`` 共 720 槽）。"""
        valid_qv = np.where(self.valid, self.quote_volume, 0.0)
        lo = max(cutoff - ADV_WINDOW_BARS + 1, 0)
        return valid_qv[:, lo:cutoff + 1].sum(axis=1)


def is_valid_expr() -> pl.Expr:
    price = pl.col("open", "high", "low", "close", "quote_volume")
    return pl.all_horizontal([price.is_not_null() & price.is_finite() & (price > 0)]).fill_null(False)


def build_dense(frame: pl.DataFrame, start: datetime, end: datetime, name: str = "panel") -> DenseData:
    assert_dev_sealed(frame, name)
    if frame.height == 0:
        raise ValueError("面板为空")
    start = _to_utc(start)
    end = _to_utc(end)
    if end < start:
        raise ValueError("end 不能早于 start")
    n_hours = int((end - start).total_seconds()) // 3600 + 1
    symbols = tuple(sorted(frame["symbol"].unique().to_list()))
    order = {s: k for k, s in enumerate(symbols)}
    j = frame.select(pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    hours = frame.select(((pl.col("timestamp") - pl.lit(start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    if hours.min() < 0 or hours.max() >= n_hours:
        raise ValueError("面板里有落在 [start, end] 之外的 K 线")
    ok = frame.select(is_valid_expr()).to_series().to_numpy()
    shape = (len(symbols), n_hours)
    arrays = [np.full(shape, np.nan) for _ in range(7)]
    for target, column in zip(arrays[:4], ("open", "high", "low", "close"), strict=True):
        values = frame[column].to_numpy().astype(np.float64)
        target[j, hours] = np.where(ok, values, np.nan)
    for target, column in zip(arrays[4:], ("quote_volume", "taker_buy_quote_volume", "funding_rate"), strict=True):
        values = frame[column].to_numpy().astype(np.float64)
        values = np.where(np.isnan(values), 0.0, values)
        target[j, hours] = np.where(ok, values, np.nan)
    valid = np.zeros(shape, dtype=bool)
    valid[j, hours] = ok
    return DenseData(
        symbols=symbols, start=start, open=arrays[0], high=arrays[1], low=arrays[2], close=arrays[3], quote_volume=arrays[4],
        taker_buy_quote_volume=arrays[5], funding_rate=arrays[6], valid=valid,
    )


def read_dense(folder: str | Path, start: datetime, end: datetime, *, columns: tuple[str, ...] | None = None, name: str = "panel") -> DenseData:
    """读按月分区面板（只取 ``[start, end]`` 内的行）→ :class:`DenseData`；先断言封存边界。"""
    need = ("timestamp", "symbol", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate")
    files = panel_files(folder)
    lf = pl.scan_parquet(files)
    full = lf.select(["timestamp"]).collect()
    assert_dev_sealed(full, name)
    del full
    frame = lf.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end)).select(list(columns or need)).collect()
    assert_dev_sealed(frame, name)
    return build_dense(frame, start, end, name)


def month_floor(ts: datetime) -> datetime:
    return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month(ts: datetime) -> datetime:
    if ts.month == 12:
        return month_floor(ts).replace(year=ts.year + 1, month=1)
    return month_floor(ts).replace(month=ts.month + 1)


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    out: list[datetime] = []
    cur = month_floor(start)
    while cur <= end:
        out.append(cur)
        cur = next_month(cur)
    return out


# --------------------------------------------------------------------------------------
# 月度成熟 Top-20 币池（与锁定口径逐项相同，独立实现）
# --------------------------------------------------------------------------------------
@dataclass
class MonthlyPools:
    pools: dict[datetime, list[str]]
    ranks: dict[datetime, dict[str, int]]  # month_start -> {symbol: pool_rank}
    frame: pl.DataFrame


def _monthly_cross_section(dense: DenseData, stamp: datetime) -> pl.DataFrame:
    cutoff = dense.hour_index(stamp) - 1
    n_bars = dense.cum_valid[:, cutoff].astype(np.int64)
    bars_window = n_bars - np.where(cutoff - MISSING_WINDOW_BARS >= 0, dense.cum_valid[:, cutoff - MISSING_WINDOW_BARS], 0)
    adv = (dense.cum_qv_window(cutoff) / ADV_WINDOW_BARS) * 24.0
    frame = pl.DataFrame({
        "symbol": list(dense.symbols),
        "base": [s.split("/")[0] for s in dense.symbols],
        "n_bars_cum": pl.Series(n_bars, dtype=pl.Int64),
        "adv_usd": pl.Series(adv, dtype=pl.Float64),
        "bars_in_window": pl.Series(bars_window, dtype=pl.Int64),
    }).with_columns(missing_ratio=1.0 - pl.col("bars_in_window") / MISSING_WINDOW_BARS)
    frame = frame.filter((pl.col("n_bars_cum") > 0) & ~pl.col("base").is_in(sorted(STABLECOIN_BASES)))
    qualified = frame.filter(
        (pl.col("n_bars_cum") >= MIN_LIST_BARS) & (pl.col("missing_ratio") <= MAX_MISSING_RATIO) & (pl.col("adv_usd") >= MIN_ADV_USD)
    ).sort(["adv_usd", "symbol"], descending=[True, False]).with_columns(
        pl.int_range(1, pl.len() + 1).cast(pl.UInt32).alias("adv_rank")
    )
    return qualified.filter(pl.col("adv_rank") <= TOP_N).sort("adv_rank")


def build_monthly_pools(dense: DenseData, first: datetime, last: datetime) -> MonthlyPools:
    stamps = month_starts(first, last)
    pools: dict[datetime, list[str]] = {}
    ranks: dict[datetime, dict[str, int]] = {}
    frames = []
    for stamp in stamps:
        frame = _monthly_cross_section(dense, stamp)
        frame = frame.with_columns(pl.lit(stamp).cast(TS).alias("month_start"))
        frames.append(frame)
        members = frame.sort("adv_rank")["symbol"].to_list()
        pools[stamp] = members
        ranks[stamp] = {s: int(r) for s, r in zip(frame["symbol"].to_list(), frame["adv_rank"].to_list(), strict=True)}
    all_frame = pl.concat(frames, how="vertical") if frames else pl.DataFrame()
    return MonthlyPools(pools=pools, ranks=ranks, frame=all_frame)


# --------------------------------------------------------------------------------------
# 28 维表格特征（锁定定义的独立重算，与 src.indep_ai.dataset.window_features 同式）
# --------------------------------------------------------------------------------------
def _tail_stats(x: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tail, on = x[:, -k:], mask[:, -k:]
    return (tail * on).sum(1), (tail * tail * on).sum(1), on.sum(1)


def _tail_mean(x: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    total, _, count = _tail_stats(x, mask, k)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _sample_std(total: np.ndarray, total_sq: np.ndarray, count: np.ndarray) -> np.ndarray:
    out = np.full(total.shape, np.nan)
    ok = count >= 2
    out[ok] = np.sqrt(np.maximum((total_sq[ok] - total[ok] ** 2 / count[ok]) / (count[ok] - 1), 0.0))
    return out


def _window(arr: np.ndarray, sym: np.ndarray, hour: np.ndarray, length: int) -> np.ndarray:
    view = np.lib.stride_tricks.sliding_window_view(arr, length, axis=1)
    return view[sym, hour - length]


def table_features(
    dense: DenseData, sym: np.ndarray, hour: np.ndarray, *, window_bars: int = 168, mom_eps: float = 1e-6, pos_eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """``(tab [n, 28], sigma_day [n])``：窗口 ``[hour − 168, hour − 1]`` 的 28 维表格特征与 72h 日波动（未截断）。"""
    sym = np.asarray(sym, dtype=np.int64)
    hour = np.asarray(hour, dtype=np.int64)
    length, n = window_bars, sym.size
    if n == 0:
        return np.full((0, N_FEATURES), np.nan), np.zeros(0)
    m = _window(dense.valid, sym, hour, length).astype(np.float64)
    close, high, low = (_window(getattr(dense, name), sym, hour, length) for name in ("close", "high", "low"))
    qv, tb, fr = (_window(getattr(dense, name), sym, hour, length) for name in ("quote_volume", "taker_buy_quote_volume", "funding_rate"))
    on = m > 0
    r = np.zeros_like(m)
    r[:, 1:] = np.where(on[:, 1:] & on[:, :-1], np.log(close[:, 1:] / close[:, :-1]), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where(on, (high - low) / close, 0.0)
        lv = np.where(on, np.log(qv + 1.0), 0.0)
        ti = np.where(on, 2.0 * tb / qv - 1.0, 0.0)
    fd = np.where(on, fr, 0.0)
    count = m.sum(1)
    lq = np.where(on, lv - (lv.sum(1) / np.maximum(count, 1))[:, None], 0.0)

    def tail(x: np.ndarray, k: int) -> np.ndarray:
        return x[:, length - k:].sum(1)

    feats: dict[str, np.ndarray] = {}
    vols: dict[int, np.ndarray] = {}
    for k in (4, 12, 24, 72, 168):
        feats[f"ret_{k}h"] = np.where(on[:, -1], tail(r, k), np.nan)
    for k in (12, 24, 72, 168):
        vols[k] = feats[f"vol_{k}h"] = _sample_std(*_tail_stats(r, m, k))
    for k in (24, 72, 168):
        feats[f"mom_vol_{k}h"] = feats[f"ret_{k}h"] / (vols[k] * math.sqrt(k) + mom_eps)
    for k in (12, 24, 168):
        feats[f"hl_mean_{k}h"] = _tail_mean(hl, m, k)
    feats["qvol_rel_24h_std"] = _sample_std(*_tail_stats(lq, m, 24))
    for k in (4, 24):
        feats[f"qvol_rel_{k}h"] = _tail_mean(lq, m, k)
    qv0 = np.where(on, qv, 0.0)
    for k in (4, 12, 24, 72, 168):
        denom = tail(qv0, k)
        feats[f"taker_imb_{k}h"] = np.where(denom > 0, 2.0 * tail(ti * qv0, k) / denom - 1.0, np.nan)
    for k in (24, 72, 168):
        feats[f"fund_sum_{k}h"] = tail(fd, k)
    nonzero = fd != 0
    feats["fund_last_nonzero"] = np.where(
        nonzero.any(1), fd[np.arange(n), length - 1 - np.argmax(nonzero[:, ::-1], axis=1)], 0.0
    )
    low_min = np.where(on, low, np.inf).min(1)
    high_max = np.where(on, high, -np.inf).max(1)
    feats["pos_in_168h"] = np.where(on[:, -1], (close[:, -1] - low_min) / (high_max - low_min + pos_eps), np.nan)
    tab = np.column_stack([feats[name] for name in TABLE_FEATURES])
    return tab, vols[72] * math.sqrt(24.0)


# --------------------------------------------------------------------------------------
# 扩展面板（aux_panel）读取：premium_close / m5_oi_close / m5_top_ls_pos_close
# --------------------------------------------------------------------------------------
AUX_NEEDED: tuple[str, ...] = ("premium_close", "m5_oi_close", "m5_top_ls_pos_close")


def read_aux_grid(folder: str | Path, dense: DenseData) -> dict[str, np.ndarray]:
    """读 ``aux_panel`` 的按月分区 → 与 ``dense`` 同轴同符号序的 ``[S, T]`` 数组（缺记录为 NaN）。"""
    files = sorted(Path(folder).glob("year=*/month=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"未找到扩展面板分区：{Path(folder).as_posix()}/year=*/month=*/*.parquet")
    lf = pl.scan_parquet([f.as_posix() for f in files])
    stamps = lf.select(["timestamp"]).collect()
    assert_dev_sealed(stamps, "aux_panel")
    del stamps
    frame = lf.select(["symbol", "timestamp", *AUX_NEEDED]).collect()
    assert_dev_sealed(frame, "aux_panel")
    index = {s: k for k, s in enumerate(dense.symbols)}
    frame = frame.filter(pl.col("symbol").is_in(list(dense.symbols)))
    shape = (dense.n_symbols, dense.n_hours)
    j = frame.select(pl.col("symbol").replace_strict(index, default=None, return_dtype=pl.Int64)).to_series().to_numpy()
    h = frame.select(((pl.col("timestamp") - pl.lit(dense.start)).dt.total_hours()).cast(pl.Int64)).to_series().to_numpy()
    out: dict[str, np.ndarray] = {}
    for name in AUX_NEEDED:
        arr = np.full(shape, np.nan)
        values = frame[name].to_numpy().astype(np.float64)
        if j.size:
            if h.min() < 0 or h.max() >= dense.n_hours:
                raise ValueError("aux_panel 有小时落在 dense 轴之外")
            arr[j, h] = np.where(np.isfinite(values), values, np.nan)
        out[name] = arr
    return out


# --------------------------------------------------------------------------------------
# 预测 / 成交 / 账本读取
# --------------------------------------------------------------------------------------
def read_predictions(outputs_root: str | Path, run_key: str, group: str, *, hour: int = 0) -> pl.DataFrame:
    """读组级样本外预测并只保留 UTC ``hour`` 点的行（缺省 00:00 日频截面）。"""
    spec = RUN_SPECS[run_key]
    path = Path(outputs_root) / spec["pred_dir"] / f"predictions_{group}.parquet"
    frame = pl.read_parquet(path)
    assert_dev_sealed(frame, f"{path.name}")
    return frame.filter(pl.col("timestamp").dt.hour() == hour).sort(["timestamp", "symbol"])


def read_fills(outputs_root: str | Path, run_key: str, group: str, start: datetime, end: datetime) -> pl.DataFrame:
    path = Path(outputs_root) / FILL_TEMPLATES[run_key].format(g=group)
    frame = pl.read_csv(path, try_parse_dates=False)
    hours = frame.select(
        ((pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.3f%z", time_unit="ms") - pl.lit(_to_utc(start))).dt.total_hours()).cast(pl.Int64)
    ).to_series().to_numpy()
    out = frame.with_columns(pl.Series("hour_idx", hours))
    lo, hi = 0, int((_to_utc(end) - _to_utc(start)).total_seconds()) // 3600
    return out.filter((pl.col("hour_idx") >= lo) & (pl.col("hour_idx") <= hi))


def read_ledger_csv(outputs_root: str | Path, run_key: str, group: str) -> pl.DataFrame:
    spec = RUN_SPECS[run_key]
    if run_key in ("LGBM_28", "MLP_28", "BL_28_R1"):
        path = Path(outputs_root) / spec["ledger"].format(g=group)
    else:
        path = Path(outputs_root) / spec["ledger"].format(g=group)
    return pl.read_csv(path)


# --------------------------------------------------------------------------------------
# 逐小时账本重建（从逐笔成交 + 面板重建每币持仓 / 权益 / 行为归因）
# --------------------------------------------------------------------------------------
@dataclass
class ReconResult:
    run_key: str
    group: str
    symbols: tuple[str, ...]  # 成交里出现过的合约（重建的紧凑轴）
    dense_idx: np.ndarray
    hourly_equity: np.ndarray
    hourly_price_pnl: np.ndarray
    hourly_funding: np.ndarray
    hourly_fees: np.ndarray
    hourly_traded: np.ndarray
    daily_dates: list[str]
    daily_returns: np.ndarray
    weights_daily: np.ndarray  # [n_days, M]：UTC 00:00 盯市权重
    daily_hour_indices: np.ndarray
    # 解剖 A
    side: dict[str, Any] = field(default_factory=dict)
    horizon: dict[str, Any] = field(default_factory=dict)
    tier: dict[str, Any] = field(default_factory=dict)
    identity: dict[str, float] = field(default_factory=dict)
    # 逐日 / 逐币小时贡献（内部用）
    hourly_pnl_symbols: np.ndarray | None = None

    def weights_by_day(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for d, day in enumerate(self.daily_dates):
            row = self.weights_daily[d]
            nz = np.flatnonzero(row != 0.0)
            out[day] = {self.symbols[k]: float(row[k]) for k in nz}
        return out


def _side_split_for_fill(old: float, new: float, price: float, qty_delta: float, fee: float) -> tuple[float, float, float]:
    """按方向拆分一笔成交的费用：返回 ``(实现损益方向, 费用归旧仓侧, 费用归新仓侧)``。"""
    if old == 0.0:
        return 0.0, 0.0, fee
    if new == 0.0 or old * new > 0.0:
        return 0.0, fee, 0.0
    closed = abs(old) * price
    opened = abs(new) * price
    total = closed + opened
    fee_old = fee * closed / total if total > 0 else fee
    return 0.0, fee_old, fee - fee_old


def reconstruct(
    dense: DenseData, fills: pl.DataFrame, run_key: str, group: str, start: datetime, end: datetime, pools: MonthlyPools,
    *, tier_attribution: bool = True,
) -> ReconResult:
    """从 fills 重建逐小时账本（验证与入库账本逐小时权益一致），并计算解剖 A 的四张表与 UTC 00:00 权重。"""
    start = _to_utc(start)
    end = _to_utc(end)
    h0 = dense.hour_index(start)
    h1 = dense.hour_index(end)
    T = h1 - h0 + 1

    if fills.height:
        compact_syms = tuple(sorted(fills["symbol"].unique().to_list()))
    else:
        compact_syms = ()
    M = len(compact_syms)
    sym_pos = {s: k for k, s in enumerate(compact_syms)}
    dense_idx = np.array([dense.index_of(s) for s in compact_syms], dtype=np.int64)

    qty = np.zeros(M)
    avg = np.zeros(M)
    last = np.full(M, np.nan)
    realized = np.zeros(M)
    funding_acc = np.zeros(M)
    fees_acc = np.zeros(M)
    open_hour = np.full(M, -1, dtype=np.int64)  # 当前同向持仓段的建仓小时（绝对小时下标）
    # 分侧累计
    price_long = price_short = fund_long = fund_short = fee_long = fee_short = 0.0
    sym_side_net = {"long": np.zeros(M), "short": np.zeros(M)}

    fills_by_hour: list[list[tuple]] = [[] for _ in range(T)]
    # fills["hour_idx"] 是相对回放起点 start 的小时下标（read_fills 用它自己的 start 参数算），必须与这里的 T 对齐
    if fills.height:
        fi = fills.with_columns(
            pl.col("symbol").replace_strict(sym_pos, return_dtype=pl.Int64).alias("_j"),
            pl.col("hour_idx").cast(pl.Int64).alias("_h"),
            pl.col("price").cast(pl.Float64),
            pl.col("qty_delta").cast(pl.Float64),
            pl.col("fee").cast(pl.Float64),
            pl.col("kind").cast(pl.String),
        )
        rows = fi.select(["_h", "_j", "price", "qty_delta", "fee", "kind"]).sort(["_h"]).iter_rows()
        for h, j, price, qty_delta, fee, kind in rows:
            if 0 <= h < T:
                fills_by_hour[int(h)].append((int(j), float(price), float(qty_delta), float(fee), str(kind)))
    # 成交里未覆盖的 stale_close 在 fills 里已有；这里只重建撮合后的持仓
    hourly_equity = np.zeros(T)
    hourly_price = np.zeros(T)
    hourly_funding = np.zeros(T)
    hourly_fees = np.zeros(T)
    hourly_traded = np.zeros(T)
    hourly_pnl_sym = np.zeros((T, M)) if M else np.zeros((T, 0))

    # 只用 [h0, h1] 小时窗的切片：面板可以是整段历史，重建只沿回放窗口前进
    span = slice(h0, h1 + 1)
    close_c = dense.close[dense_idx, span] if M else np.zeros((0, T))
    valid_c = dense.valid[dense_idx, span] if M else np.zeros((0, T), dtype=bool)
    fund_c = dense.funding_rate[dense_idx, span] if M else np.zeros((0, T))

    # 月度池 rank（按小时）用于 Tier 归因：预先铺每个紧凑币每个小时的名次（0 = 不在池）
    rank_hour = np.zeros((M, T), dtype=np.int16)
    if M and tier_attribution:
        for stamp in pools.pools:
            s_i = max(dense.hour_index(stamp), h0)
            e_dt = next_month(stamp)
            e_i = min(dense.hour_index(e_dt) if e_dt <= dense.end else h1 + 1, h1 + 1)
            if e_i <= s_i:
                continue
            for sym, rank in pools.ranks.get(stamp, {}).items():
                k = sym_pos.get(sym)
                if k is not None:
                    rank_hour[k, s_i - h0:e_i - h0] = rank

    bucket_pnl = np.zeros(len(HOLDING_BUCKETS))
    bucket_hours = np.zeros(len(HOLDING_BUCKETS))
    bucket_traded = np.zeros(len(HOLDING_BUCKETS))
    tier_gross = np.zeros((len(ADV_TIERS) + 1, T))  # 0..2 tiers, last = off-pool
    tier_net = np.zeros(len(ADV_TIERS) + 1)
    tier_long = np.zeros(len(ADV_TIERS) + 1)
    tier_short = np.zeros(len(ADV_TIERS) + 1)

    cash = 1.0

    def bucket_of(day: int) -> int:
        for b, (_, lo, hi) in enumerate(HOLDING_BUCKETS):
            if lo <= day <= hi:
                return b
        return len(HOLDING_BUCKETS) - 1

    day_indices: list[int] = []
    weights_rows: list[np.ndarray] = []
    daily_dates: list[str] = []

    for k in range(T):
        h = h0 + k
        now = dense.time_of(h)
        # 小时开始前的状态
        pre_qty = qty.copy()
        pre_eq = 1.0 + realized + funding_acc - fees_acc + np.where(qty != 0.0, np.nan_to_num(qty * (last - avg), nan=0.0), 0.0)
        pre_bucket = np.full(M, -1, dtype=np.int8)
        if M:
            nz = pre_qty != 0.0
            if nz.any():
                days_held = ((h - open_hour[nz]) // 24 + 1).astype(np.int64)
                for b, (_, lo, hi) in enumerate(HOLDING_BUCKETS):
                    pre_bucket[nz] = np.where((days_held >= lo) & (days_held <= hi), b, pre_bucket[nz])
        traded_now = np.zeros(M)
        fee_now = np.zeros(M)
        rp_now = np.zeros(M)

        for j, price, qd, fee, _kind in fills_by_hour[k]:
            old = qty[j]
            new = old + qd
            # 费用分侧
            _, fee_old, fee_new = _side_split_for_fill(old, new, price, qd, fee)
            if fee_old > 0.0:
                if old > 0:
                    fee_long += fee_old
                    sym_side_net["long"][j] -= fee_old
                elif old < 0:
                    fee_short += fee_old
                    sym_side_net["short"][j] -= fee_old
            if fee_new > 0.0:
                if new > 0:
                    fee_long += fee_new
                    sym_side_net["long"][j] -= fee_new
                elif new < 0:
                    fee_short += fee_new
                    sym_side_net["short"][j] -= fee_new
            # 已实现价格损益（平均成本法）
            rp = 0.0
            if old == 0.0 or (old * new > 0.0 and abs(new) >= abs(old)):
                avg[j] = price if old == 0.0 else (avg[j] * old + price * (new - old)) / new
            elif old * new > 0.0:
                rp = (price - avg[j]) * (old - new)
            else:
                rp = (price - avg[j]) * old
                avg[j] = price if new != 0.0 else 0.0
            if rp != 0.0:
                realized[j] += rp
                if old > 0:
                    price_long += rp
                    sym_side_net["long"][j] += rp
                elif old < 0:
                    price_short += rp
                    sym_side_net["short"][j] += rp
            fees_acc[j] += fee
            # 持仓段：新开 / 加仓 / 反手重置建仓小时
            if old == 0.0 and new != 0.0:
                open_hour[j] = h
            elif old * new < 0.0:  # 反手：新方向仓位从本小时起算
                open_hour[j] = h
            qty[j] = new
            if qty[j] == 0.0:
                avg[j] = 0.0
                open_hour[j] = -1
            # 侧净头寸
            notional = abs(qd) * price
            traded_now[j] += notional
            fee_now[j] += fee
            rp_now[j] += rp
        # 资金费
        f_pnl_vec = np.zeros(M)
        if M:
            fr = fund_c[:, k]
            c_now = close_c[:, k]
            held_mask = qty != 0.0
            ok_f = held_mask & np.isfinite(fr) & (fr != 0.0) & np.isfinite(c_now)
            f_pnl_vec[ok_f] = -qty[ok_f] * c_now[ok_f] * fr[ok_f]
            if ok_f.any():
                for j in np.flatnonzero(ok_f):
                    if qty[j] > 0:
                        fund_long += f_pnl_vec[j]
                        sym_side_net["long"][j] += f_pnl_vec[j]
                    else:
                        fund_short += f_pnl_vec[j]
                        sym_side_net["short"][j] += f_pnl_vec[j]
            funding_acc += f_pnl_vec
            # 盯市
            valid_now = valid_c[:, k] & np.isfinite(c_now)
            last = np.where(valid_now, c_now, last)
        post_eq = 1.0 + realized + funding_acc - fees_acc + (np.where(qty != 0.0, np.nan_to_num(qty * (last - avg), nan=0.0), 0.0) if M else 0.0)
        delta = post_eq - pre_eq
        if M:
            hourly_pnl_sym[k] = delta
        # 归属时间段：有仓（pre 有仓 → 旧段；pre 无仓、post 有仓 → 新段 Day 1）
        if M:
            pre_nz = pre_qty != 0.0
            post_nz = qty != 0.0
            assign = np.full(M, -1, dtype=np.int8)
            assign[pre_nz] = pre_bucket[pre_nz]
            new_pos = (~pre_nz) & post_nz
            assign[new_pos] = 0
            left = (assign < 0) & (delta != 0.0)
            assign[left] = 0
            for b in range(len(HOLDING_BUCKETS)):
                mask_b = assign == b
                if mask_b.any():
                    bucket_pnl[b] += float(delta[mask_b].sum())
            # 持仓小时数：本小时结束时持有的币按所在段计；新开仓的小时计入 Day 1
            if post_nz.any():
                for b in range(len(HOLDING_BUCKETS)):
                    sel = post_nz & (assign == b)
                    bucket_hours[b] += float(sel.sum())
            # 换手：成交名义按本小时结束时的持仓所在段（平仓后为 0 时按旧段）
            nz_tr = traded_now != 0.0
            if nz_tr.any():
                tr_assign = assign.copy()
                tr_assign[post_nz & (tr_assign < 0)] = 0
                for b in range(len(HOLDING_BUCKETS)):
                    sel = nz_tr & (tr_assign == b)
                    bucket_traded[b] += float(traded_now[sel].sum())
            # Tier 归因（逐小时，全部持仓币的毛名义与 delta）
            if tier_attribution and (post_nz.any() or pre_nz.any()):
                gross_vec = np.where(post_nz, np.abs(qty) * np.where(np.isfinite(last), last, 0.0), 0.0)
                ranks_now = rank_hour[:, k]
                tier_of = np.full(M, len(ADV_TIERS), dtype=np.int8)
                for t_i, (_, lo, hi) in enumerate(ADV_TIERS):
                    tier_of[(ranks_now >= lo) & (ranks_now <= hi)] = t_i
                # 归属：本小时结束时有仓按持仓所在层级与符号；本小时平仓（post 无仓、pre 有仓）的已实现损益按平仓前层级与符号归属
                side_sign = np.where(post_nz, np.sign(qty), np.where(pre_nz, np.sign(pre_qty), 0.0))
                active = post_nz | (pre_nz & (delta != 0.0))
                for t_i in range(len(ADV_TIERS) + 1):
                    m_t = active & (tier_of == t_i)
                    if m_t.any():
                        tier_gross[t_i, k] = float(gross_vec[post_nz & (tier_of == t_i)].sum())
                        tier_net[t_i] += float(delta[m_t].sum())
                        mm = m_t & (side_sign > 0)
                        if mm.any():
                            tier_long[t_i] += float(delta[mm].sum())
                        ms = m_t & (side_sign < 0)
                        if ms.any():
                            tier_short[t_i] += float(delta[ms].sum())
        cash = 1.0 + float(realized.sum()) + float(funding_acc.sum()) - float(fees_acc.sum()) if M else 1.0
        unreal = float(np.where(qty != 0.0, np.nan_to_num(qty * (last - avg), nan=0.0), 0.0).sum()) if M else 0.0
        eq = cash + unreal
        hourly_equity[k] = eq
        hourly_price[k] = float(rp_now.sum())
        hourly_funding[k] = float(f_pnl_vec.sum())
        hourly_fees[k] = float(fee_now.sum())
        hourly_traded[k] = float(traded_now.sum())
        if now.hour == 0:
            day_indices.append(h)
            daily_dates.append(now.date().isoformat())
            w = np.where(qty != 0.0, qty * last / eq, 0.0) if M and eq > 0 else np.zeros(M)
            weights_rows.append(w.astype(np.float64))

    weights_daily = np.vstack(weights_rows) if weights_rows else np.zeros((0, M))
    # 日权益（23:00）× 日收益：从逐小时权益取每日最后一个小时（23:00）
    day_equity_values: list[float] = []
    days_out: list[str] = []
    for k in range(T):
        now = dense.time_of(h0 + k)
        if now.hour == 23:
            days_out.append(now.date().isoformat())
            day_equity_values.append(float(hourly_equity[k]))
    de = np.asarray(day_equity_values, dtype=np.float64)
    daily_returns = de / np.concatenate(([1.0], de[:-1])) - 1.0 if de.size else de

    # 分侧净利：未实现期末按最终持仓符号
    unreal_end_long = float(np.where(qty > 0, qty * (last - avg), 0.0).sum()) if M else 0.0
    unreal_end_short = float(np.where(qty < 0, qty * (last - avg), 0.0).sum()) if M else 0.0
    long_net = price_long + fund_long - fee_long + unreal_end_long
    short_net = price_short + fund_short - fee_short + unreal_end_short
    # 逐币侧净利用于胜率 / 盈亏比
    final_unreal = np.where(qty > 0, qty * (last - avg), 0.0) if M else np.zeros(0)
    final_unreal_s = np.where(qty < 0, qty * (last - avg), 0.0) if M else np.zeros(0)
    side_net_long = sym_side_net["long"] + (final_unreal if M else 0.0)
    side_net_short = sym_side_net["short"] + (final_unreal_s if M else 0.0)

    def _win(profits: np.ndarray) -> dict[str, Any]:
        if profits.size == 0:
            return {"n_symbols": 0, "n_positive": 0, "win_rate": None, "profit_loss_ratio": None}
        pos = float(profits[profits > 0].sum())
        neg = float(-profits[profits < 0].sum())
        return {
            "n_symbols": int(profits.size), "n_positive": int((profits > 0).sum()),
            "win_rate": float((profits > 0).mean()), "profit_loss_ratio": float(pos / neg) if neg > 0 else None,
        }

    total_net = long_net + short_net
    side = {
        "long": {"price_pnl": float(price_long), "funding_pnl": float(fund_long), "fees": float(fee_long), "unrealized_end": unreal_end_long,
                 "net_pnl": float(long_net), "share": float(long_net / total_net) if total_net != 0 else None, **_win(side_net_long[side_net_long != 0] if M else np.zeros(0))},
        "short": {"price_pnl": float(price_short), "funding_pnl": float(fund_short), "fees": float(fee_short), "unrealized_end": unreal_end_short,
                  "net_pnl": float(short_net), "share": float(short_net / total_net) if total_net != 0 else None, **_win(side_net_short[side_net_short != 0] if M else np.zeros(0))},
    }
    horizon = {
        "buckets": [
            {"label": label, "pnl": float(bucket_pnl[b]), "share": float(bucket_pnl[b] / total_net) if total_net != 0 else None,
             "hours": float(bucket_hours[b]), "avg_pnl_per_day": float(bucket_pnl[b] / bucket_hours[b] * 24.0) if bucket_hours[b] > 0 else None,
             "traded_share": float(bucket_traded[b] / float(hourly_traded.sum())) if hourly_traded.sum() > 0 else None}
            for b, (label, _, _) in enumerate(HOLDING_BUCKETS)
        ]
    }
    total_gross_sum = float(tier_gross.sum())
    gross_sum_per_tier = tier_gross.sum(axis=1)
    tier = {
        "tiers": [
            {"label": label, "avg_gross_share": float(gross_sum_per_tier[t_i] / total_gross_sum) if total_gross_sum > 0 else None,
             "long_net": float(tier_long[t_i]), "short_net": float(tier_short[t_i]), "total_net": float(tier_net[t_i]),
             "share": float(tier_net[t_i] / total_net) if total_net != 0 else None}
            for t_i, (label, _, _) in enumerate(ADV_TIERS)
        ],
        "off_pool": {"avg_gross_share": float(gross_sum_per_tier[-1] / total_gross_sum) if total_gross_sum > 0 else None,
                     "long_net": float(tier_long[-1]), "short_net": float(tier_short[-1]), "total_net": float(tier_net[-1]),
                     "share": float(tier_net[-1] / total_net) if total_net != 0 else None},
    }
    identity = {
        "final_equity": float(hourly_equity[-1]) if T else 1.0,
        "sum_price_pnl": float(hourly_price.sum()), "sum_funding": float(hourly_funding.sum()), "sum_fees": float(hourly_fees.sum()),
        "unrealized_end": float(unreal_end_long + unreal_end_short),
        "net": float(total_net),
        "identity_error": float(abs((hourly_equity[-1] - 1.0) - (float(hourly_price.sum()) + float(hourly_funding.sum()) - float(hourly_fees.sum()) + unreal_end_long + unreal_end_short))) if T else 0.0,
        "side_sum_error": float(abs(total_net - (float(hourly_equity[-1]) - 1.0))) if T else 0.0,
    }
    return ReconResult(
        run_key=run_key, group=group, symbols=compact_syms, dense_idx=dense_idx, hourly_equity=hourly_equity,
        hourly_price_pnl=hourly_price, hourly_funding=hourly_funding, hourly_fees=hourly_fees, hourly_traded=hourly_traded,
        daily_dates=days_out, daily_returns=daily_returns, weights_daily=weights_daily, daily_hour_indices=np.array(day_indices, dtype=np.int64),
        side=side, horizon=horizon, tier=tier, identity=identity, hourly_pnl_symbols=hourly_pnl_sym,
    )


# --------------------------------------------------------------------------------------
# 行情状态（市场状态归因）
# --------------------------------------------------------------------------------------
MARKET_STATES: tuple[tuple[str, str], ...] = (
    ("big_up", "大涨日 (BTC > +2.5%)"),
    ("mild_up", "温和上涨 (+1% ~ +2.5%)"),
    ("flat", "横盘震荡 (|BTC| ≤ 1%)"),
    ("mild_down", "温和下跌 (-2.5% ~ -1%)"),
    ("crash", "暴跌日 (BTC < -2.5%)"),
    ("v_reversal", "V型逼空反转日"),
)


def market_states(dense: DenseData, pools: MonthlyPools, start: datetime, end: datetime) -> dict[str, dict[str, Any]]:
    """按 UTC 日计算 BTC 24h 收益、月度池广度与 6 状态表（返回 day -> 状态）。"""
    btc = dense.symbols.index("BTC/USDT:USDT")
    day = start.date()
    last = end.date()
    # 每日 23:00 close
    closes: dict[date, float] = {}
    bc = dense.close[btc]
    for d in range(int((last - day).days) + 1):
        cur = date.fromordinal(day.toordinal() + d)
        stamp = datetime(cur.year, cur.month, cur.day, 23, tzinfo=UTC)
        i = dense.hour_index(stamp)
        if dense.valid[btc, i]:
            closes[cur] = float(bc[i])
    # 月度池成员 close
    out: dict[str, dict[str, Any]] = {}
    for d in range(int((last - day).days) + 1):
        cur = date.fromordinal(day.toordinal() + d)
        prev = date.fromordinal(cur.toordinal() - 1)
        if cur not in closes or prev not in closes or closes[prev] == 0:
            continue
        btc_ret = closes[cur] / closes[prev] - 1.0
        # 当月池
        ms = datetime(cur.year, cur.month, 1, tzinfo=UTC)
        members = pools.pools.get(ms)
        if members is None:
            members = []
        up = 0
        tot = 0
        stamp_cur = datetime(cur.year, cur.month, cur.day, 23, tzinfo=UTC)
        stamp_prev = datetime(prev.year, prev.month, prev.day, 23, tzinfo=UTC)
        i_cur, i_prev = dense.hour_index(stamp_cur), dense.hour_index(stamp_prev)
        for sym in members:
            j = dense.symbols.index(sym)
            if dense.valid[j, i_cur] and dense.valid[j, i_prev] and dense.close[j, i_prev] > 0:
                tot += 1
                if dense.close[j, i_cur] > dense.close[j, i_prev]:
                    up += 1
        breadth = up / tot if tot else float("nan")
        # 前 7 日 BTC 累计收益（截至前一日）
        prev7 = date.fromordinal(cur.toordinal() - 8)
        prev7_ret = closes.get(prev, float("nan")) / closes[prev7] - 1.0 if prev7 in closes else float("nan")
        if btc_ret > 0.025:
            state = "big_up"
        elif btc_ret > 0.01:
            state = "mild_up"
        elif btc_ret >= -0.01:
            state = "flat"
        elif btc_ret >= -0.025:
            state = "mild_down"
        else:
            state = "crash"
        v = bool(np.isfinite(prev7_ret) and prev7_ret < -0.05 and np.isfinite(breadth) and breadth >= 0.75)
        out[cur.isoformat()] = {
            "btc_ret": float(btc_ret), "breadth": None if not np.isfinite(breadth) else float(breadth),
            "prev7_btc_ret": None if not np.isfinite(prev7_ret) else float(prev7_ret), "state": state, "v_reversal": v,
        }
    return out


def state_attribution(recon: ReconResult, states: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """把一条重建日收益按 6 状态汇总：天数 / 日均收益 bps / 累计贡献 bps 与占总收益份额。"""
    rows: dict[str, list[float]] = {key: [] for key, _ in MARKET_STATES}
    for day, ret in zip(recon.daily_dates, recon.daily_returns, strict=True):
        st = states.get(day)
        if st is None:
            continue
        rows[st["state"]].append(float(ret))
        if st["v_reversal"]:
            rows["v_reversal"].append(float(ret))
    total_sum = float(np.sum(recon.daily_returns))
    total_pnl = float(recon.hourly_equity[-1] - 1.0)
    out_rows: dict[str, Any] = {}
    for key, label in MARKET_STATES:
        vals = np.asarray(rows[key], dtype=float)
        s = float(vals.sum()) if vals.size else 0.0
        out_rows[key] = {
            "label": label, "n_days": int(vals.size), "mean_daily_return_bps": float(vals.mean() * 1e4) if vals.size else None,
            "sum_return_bps": float(s * 1e4), "share_of_total_return_sum": float(s / total_sum) if total_sum != 0 else None,
            "cumulative_return": float(np.prod(1.0 + vals) - 1.0) if vals.size else None,
            "share_of_total_pnl": float(s / total_pnl) if total_pnl != 0 else None,
        }
    return out_rows


def _median_of(values: list[Any]) -> Any:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and not math.isfinite(v))]
    if not vals:
        return None
    return float(np.median(np.asarray(vals, dtype=float)))


def _median_attrib(recons: dict[str, ReconResult]) -> dict[str, Any]:
    """三个集成组取中位数的解剖 A 四张表。"""
    def med(section: str, path: list[str]) -> Any:
        return _median_of([_dig(r.side if section == "side" else r.horizon if section == "horizon" else r.tier, path) for r in recons.values()])

    out: dict[str, Any] = {"side": {}, "horizon": {"buckets": []}, "tier": {"tiers": []}}
    for leg in ("long", "short"):
        out["side"][leg] = {
            "price_pnl": med("side", [leg, "price_pnl"]), "funding_pnl": med("side", [leg, "funding_pnl"]),
            "fees": med("side", [leg, "fees"]), "unrealized_end": med("side", [leg, "unrealized_end"]),
            "net_pnl": med("side", [leg, "net_pnl"]), "share": med("side", [leg, "share"]),
            "win_rate": med("side", [leg, "win_rate"]), "profit_loss_ratio": med("side", [leg, "profit_loss_ratio"]),
        }
    for b, (label, _, _) in enumerate(HOLDING_BUCKETS):
        out["horizon"]["buckets"].append({
            "label": label,
            "pnl": med("horizon", ["buckets", str(b), "pnl"]), "share": med("horizon", ["buckets", str(b), "share"]),
            "hours": med("horizon", ["buckets", str(b), "hours"]), "avg_pnl_per_day": med("horizon", ["buckets", str(b), "avg_pnl_per_day"]),
            "traded_share": med("horizon", ["buckets", str(b), "traded_share"]),
        })
    for t_i, (label, _, _) in enumerate(ADV_TIERS):
        out["tier"]["tiers"].append({
            "label": label,
            "avg_gross_share": med("tier", ["tiers", str(t_i), "avg_gross_share"]),
            "long_net": med("tier", ["tiers", str(t_i), "long_net"]), "short_net": med("tier", ["tiers", str(t_i), "short_net"]),
            "total_net": med("tier", ["tiers", str(t_i), "total_net"]), "share": med("tier", ["tiers", str(t_i), "share"]),
        })
    out["tier"]["off_pool"] = {
        "avg_gross_share": med("tier", ["off_pool", "avg_gross_share"]), "long_net": med("tier", ["off_pool", "long_net"]),
        "short_net": med("tier", ["off_pool", "short_net"]), "total_net": med("tier", ["off_pool", "total_net"]),
        "share": med("tier", ["off_pool", "share"]),
    }
    return out


def _dig(obj: Any, path: list[str]) -> Any:
    cur = obj
    for key in path:
        if isinstance(cur, list):
            cur = cur[int(key)]
        elif isinstance(cur, dict):
            cur = cur[key]
        else:
            return None
    return cur


# --------------------------------------------------------------------------------------
# 解剖 A 总表：3 个账本审计对象 × 3 群组重建
# --------------------------------------------------------------------------------------
def anatomy_a(
    dense: DenseData, pools: MonthlyPools, outputs_root: str | Path, start: datetime, end: datetime,
) -> dict[str, Any]:
    """解剖 A：对 BL_28_R1、REGIME_D、MH_7030 重建 3 组账本，取中位并附逐组恒等式核对。"""
    states = market_states(dense, pools, start, end)
    audit_runs = ("BL_28_R1", "REGIME_D", "MH_7030")
    out: dict[str, Any] = {"runs": {}, "identity": {}, "market_states": states}
    for run_key in audit_runs:
        recons: dict[str, ReconResult] = {}
        identity_rows: dict[str, Any] = {}
        for g in GROUPS:
            fills = read_fills(outputs_root, run_key, g, start, end)
            recon = reconstruct(dense, fills, run_key, g, start, end, pools)
            recons[g] = recon
            ledger = read_ledger_csv(outputs_root, run_key, g)
            led_eq = ledger["equity"].to_numpy().astype(np.float64)
            max_diff = float(np.max(np.abs(recon.hourly_equity - led_eq))) if led_eq.size == recon.hourly_equity.size else float("inf")
            identity_rows[g] = {
                "equity_recon_vs_ledger_max_abs": max_diff, "identity_error": recon.identity["identity_error"],
                "side_sum_error": recon.identity["side_sum_error"], "final_equity": recon.identity["final_equity"],
                "ledger_final_equity": float(led_eq[-1]) if led_eq.size else None,
            }
        med = _median_attrib(recons)
        state_blocks = {g: state_attribution(r, states) for g, r in recons.items()}
        med_states: dict[str, Any] = {}
        for key, label in MARKET_STATES:
            med_states[key] = {
                "label": label,
                "n_days": int(np.median([b[key]["n_days"] for b in state_blocks.values()])),
                "mean_daily_return_bps": _median_of([b[key]["mean_daily_return_bps"] for b in state_blocks.values()]),
                "sum_return_bps": _median_of([b[key]["sum_return_bps"] for b in state_blocks.values()]),
                "cumulative_return": _median_of([b[key]["cumulative_return"] for b in state_blocks.values()]),
                "share_of_total_return_sum": _median_of([b[key]["share_of_total_return_sum"] for b in state_blocks.values()]),
                "share_of_total_pnl": _median_of([b[key]["share_of_total_pnl"] for b in state_blocks.values()]),
            }
        out["runs"][run_key] = {**med, "market_states": med_states}
        out["identity"][run_key] = identity_rows
    # 市场状态原始日表（供报告附注 / 测试）
    out["market_state_day_counts"] = {
        "total_days": len(states),
        "n_big_up": sum(1 for v in states.values() if v["state"] == "big_up"),
        "n_v_reversal": sum(1 for v in states.values() if v["v_reversal"]),
    }
    return out


# --------------------------------------------------------------------------------------
# 解剖 B：28 维 5 大行为族归因
# --------------------------------------------------------------------------------------
def _cs_blocks(hour_idx: np.ndarray) -> list[tuple[int, int]]:
    if hour_idx.size == 0:
        return []
    edges = np.flatnonzero(np.diff(hour_idx)) + 1
    return list(zip(np.concatenate(([0], edges)), np.concatenate((edges, [hour_idx.size])), strict=True))


def _avg_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    sv = values[order]
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sv[stop + 1] == sv[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    rx, ry = _avg_ranks(x), _avg_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def _cs_spearman_series(x: np.ndarray, y: np.ndarray, blocks: list[tuple[int, int]]) -> np.ndarray:
    out = np.full(len(blocks), np.nan)
    for bi, (a, b) in enumerate(blocks):
        xb, yb = x[a:b], y[a:b]
        ok = np.isfinite(xb) & np.isfinite(yb)
        if ok.sum() >= 3:
            out[bi] = _spearman(xb[ok], yb[ok])
    return out


def _cs_zscore(x: np.ndarray, blocks: list[tuple[int, int]], *, ddof: int = 0) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    for a, b in blocks:
        xb = x[a:b]
        ok = np.isfinite(xb)
        if ok.sum() < 2:
            continue
        mu = float(xb[ok].mean())
        sd = float(xb[ok].std(ddof=ddof))
        if sd > 0:
            out[a:b] = np.where(ok, (xb - mu) / sd, 0.0)
        else:
            out[a:b] = np.where(ok, 0.0, 0.0)
    return out


def _cs_zscore_with_mask(x: np.ndarray, blocks: list[tuple[int, int]], *, ddof: int = 0) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros(x.shape)
    mask = np.zeros(x.shape, dtype=bool)
    for a, b in blocks:
        xb = x[a:b]
        ok = np.isfinite(xb)
        mask[a:b] = ok
        if ok.sum() < 2:
            continue
        mu = float(xb[ok].mean())
        sd = float(xb[ok].std(ddof=ddof))
        out[a:b] = np.where(ok, (xb - mu) / sd if sd > 0 else 0.0, 0.0)
    return out, mask


def family_factors(tab: np.ndarray, blocks: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    """5 个行为族的截面标准化因子：族内每列先截面去均值 / 标准差（ddof=0），再对有效列取等权平均（无有效列为 NaN）。"""
    at = {name: k for k, name in enumerate(TABLE_FEATURES)}
    out: dict[str, np.ndarray] = {}
    for fam in BEHAVIOR_GROUP_ORDER:
        cols = []
        for cname in BEHAVIOR_GROUPS[fam]:
            z, m = _cs_zscore_with_mask(tab[:, at[cname]], blocks)
            cols.append((z, m))
        total = np.zeros(tab.shape[0])
        count = np.zeros(tab.shape[0])
        for z, m in cols:
            total += z
            count += m.astype(float)
        out[fam] = np.where(count > 0, total / np.maximum(count, 1.0), np.nan)
    return out


def _ridge_fit_r2(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    """带截距（不罚）的岭回归拟合与 R²（y 已按日中心化）。"""
    n, p = x.shape
    if n == 0 or p == 0:
        return float("nan"), np.zeros(p)
    xtx = x.T @ x + lam * np.eye(p)
    xty = x.T @ y
    beta = np.linalg.solve(xtx, xty)
    pred = x @ beta
    sse = float(((y - pred) ** 2).sum())
    sst = float((y * y).sum())
    return (1.0 - sse / sst if sst > 0 else float("nan")), beta


def anatomy_b(
    dense: DenseData, outputs_root: str | Path, start: datetime, end: datetime, *, tab: np.ndarray | None = None, rows: pl.DataFrame | None = None,
    weights_by_run: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """解剖 B：5 大行为族对 4 个目标预测与持仓的解释度 + 线性暴露 / 非线性 PnL 拆解。

    ``rows`` 是全期 UTC 00:00 预测行（``timestamp,symbol``，可按任一运行取）；``tab`` 是同序 28 维特征。
    ``weights_by_run``：{run_key: {day: {symbol: weight}}}（UTC 00:00 盯市权重，来自账本重建）。
    """
    targets = ("LGBM_28", "MLP_28", "BL_28_R1", "MH_7030")
    if rows is None:
        base = read_predictions(outputs_root, "BL_28_R1", "g1")
        rows = base.select(["timestamp", "symbol"])
    if tab is None:
        hour_idx = np.array([dense.hour_index(t.to_pydatetime()) for t in rows["timestamp"].to_list()], dtype=np.int64)
        sym_idx = np.array([dense.index_of(s) for s in rows["symbol"].to_list()], dtype=np.int64)
        tab, _ = table_features(dense, sym_idx, hour_idx)
    day_keys = [t.date().isoformat() for t in rows["timestamp"].to_list()]
    # 按日分块
    day_arr = np.array(day_keys)
    blocks = []
    a = 0
    while a < len(day_arr):
        b = a
        while b + 1 < len(day_arr) and day_arr[b + 1] == day_arr[a]:
            b += 1
        blocks.append((a, b + 1))
        a = b + 1
    block_days = [day_arr[a] for a, _ in blocks]
    fam = family_factors(tab, blocks)
    tab_z = np.column_stack([_cs_zscore(tab[:, k], blocks) for k in range(N_FEATURES)])
    n_rows = tab.shape[0]
    # 时期掩码
    day_early = np.array([d <= EARLY_END for d in day_arr])
    day_recent = ~day_early
    out: dict[str, Any] = {"feature_names": list(TABLE_FEATURES), "groups": list(BEHAVIOR_GROUP_ORDER), "targets": {}}
    # 子周期：用来切块的子集（保持块内完整）
    def subset_rows(mask: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return idx, []
        # 行按日已连续：直接取连续段
        pieces = []
        start = idx[0]
        prev = idx[0]
        for k in idx[1:]:
            if k != prev + 1:
                pieces.append((start, prev + 1))
                start = k
            prev = k
        pieces.append((start, prev + 1))
        return idx, pieces

    for target in targets:
        pred = read_predictions(outputs_root, target, "g1")
        if pred.height != n_rows:
            raise ValueError("预测行数与基准行不一致")
        # 核对键序
        if not (pred["timestamp"].to_list() == rows["timestamp"].to_list() and pred["symbol"].to_list() == rows["symbol"].to_list()):
            pred = pred.sort(["timestamp", "symbol"])
            if not (pred["timestamp"].to_list() == rows["timestamp"].to_list() and pred["symbol"].to_list() == rows["symbol"].to_list()):
                raise ValueError("预测与特征行无法对齐")
        yhat = pred["y_hat"].to_numpy().astype(np.float64)
        yhat_z, yhat_mask = _cs_zscore_with_mask(yhat, blocks)
        yhat_z = np.where(np.isfinite(yhat), yhat_z, np.nan)
        # 单特征 / 族因子的平均截面 Spearman
        feat_sp: dict[str, Any] = {}
        for k, name in enumerate(TABLE_FEATURES):
            ic = _cs_spearman_series(tab[:, k], yhat, blocks)
            feat_sp[name] = _summ_ic(ic, block_days)
        fam_sp: dict[str, Any] = {}
        for g in BEHAVIOR_GROUP_ORDER:
            ic = _cs_spearman_series(fam[g], yhat, blocks)
            fam_sp[g] = _summ_ic(ic, block_days)

        # 增量 R²（Drop-one-group ΔR²，岭 λ=1e-2）：全期 / 早期 / 近期
        def delta_r2(row_mask: np.ndarray, pieces: list[tuple[int, int]], *, yhat: np.ndarray = yhat, yhat_z: np.ndarray = yhat_z) -> dict[str, Any]:
            if len(pieces) == 0:
                return {"r2_full": None, "drop_one": {}, "n_rows": 0}
            # 样本内 y：按日 z 分（缺失记 0 并屏蔽）
            yy = np.where(row_mask, yhat_z, 0.0)
            yy = np.where(np.isfinite(yy), yy, 0.0)
            col_mask = row_mask & np.isfinite(yhat)
            X_full = tab_z[col_mask]
            y_full = yy[col_mask]
            Xf = np.where(np.isfinite(X_full), X_full, 0.0)
            # 有效：行内特征全非 NaN 的保留；为了保留样本，缺失填 0（z 分后在均值处）
            r2_full, beta_full = _ridge_fit_r2(Xf, y_full, 1e-2)
            drop: dict[str, Any] = {}
            for g in BEHAVIOR_GROUP_ORDER:
                keep = [k for k, name in enumerate(TABLE_FEATURES) if name not in BEHAVIOR_GROUPS[g]]
                r2_without, _ = _ridge_fit_r2(Xf[:, keep], y_full, 1e-2)
                drop[g] = {"r2_without": r2_without, "delta_r2": (r2_full - r2_without) if r2_without is not None else None}
            return {"r2_full": r2_full, "drop_one": drop, "n_rows": int(y_full.size), "beta_full_sum": float(beta_full.sum())}

        # 用块级掩码切子周期（块与日期对齐）
        early_blocks = [(a, b) for a, b in blocks if day_arr[a] <= EARLY_END]
        recent_blocks = [(a, b) for a, b in blocks if day_arr[a] > EARLY_END]
        r2_terms = {}
        for label, row_mask, pieces in (
            ("full", np.ones(n_rows, dtype=bool), blocks),
            ("early", day_early, early_blocks),
            ("recent", day_recent, recent_blocks),
        ):
            r2_terms[label] = delta_r2(row_mask, pieces)

        # 线性暴露 PnL vs 非线性交互 PnL 拆解（逐日岭回归投影 w 到 5 个族因子，λ=1e-2）
        y_true = pred["y_true"].to_numpy().astype(np.float64)
        y_res = np.full(n_rows, np.nan)
        for a, b in blocks:
            yb = y_true[a:b]
            ok = np.isfinite(yb)
            if ok.sum() >= 2:
                y_res[a:b] = np.where(ok, yb - float(yb[ok].mean()), np.nan)
        linear_terms = {g: 0.0 for g in BEHAVIOR_GROUP_ORDER}
        nonlin = 0.0
        actual = 0.0
        beta_acc = {g: [] for g in BEHAVIOR_GROUP_ORDER}
        wmap = None if weights_by_run is None else weights_by_run.get(target)
        n_days_used = 0
        if wmap is not None:
            for (a, b), day in zip(blocks, block_days, strict=True):
                if day not in wmap:
                    continue
                syms = rows["symbol"].to_list()[a:b]
                w = np.array([wmap[day].get(s, 0.0) for s in syms], dtype=np.float64)
                yb = y_res[a:b]
                ok = np.isfinite(yb)
                if ok.sum() < 5:
                    continue
                F = np.column_stack([
                    _cs_zscore(fam[g][a:b], [(0, b - a)]) for g in BEHAVIOR_GROUP_ORDER
                ])
                # 用有效列（族因子非 NaN 的行）
                valid_row = ok & np.all(np.isfinite(F), axis=1)
                if valid_row.sum() < 5:
                    continue
                Fv = F[valid_row]
                wv = w[valid_row]
                yv = yb[valid_row]
                # 加入未罚截距：中心化 w 与 F（F 已均值为 0），拟合斜率为 (F′F + λI)⁻¹ F′w
                Fm = Fv - Fv.mean(axis=0)
                wm = wv - wv.mean()
                xtx = Fm.T @ Fm + 1e-2 * np.eye(Fm.shape[1])
                beta = np.linalg.solve(xtx, Fm.T @ wm)
                for k_g, g in enumerate(BEHAVIOR_GROUP_ORDER):
                    linear_terms[g] += float((beta[k_g] * Fm[:, k_g] * yv).sum())
                    beta_acc[g].append(float(beta[k_g]))
                w_lin = wv.mean() + Fm @ beta
                nonlin += float(((wv - w_lin) * yv).sum())
                actual += float((wv * yv).sum())
                n_days_used += 1
        total_lin = sum(linear_terms.values())
        total_decomp = total_lin + nonlin
        out_target = {
            "feature_spearman_with_yhat": feat_sp,
            "family_spearman_with_yhat": fam_sp,
            "delta_r2": r2_terms,
            "pnl_decomposition": {
                "n_days_used": n_days_used, "actual_pnl": actual, "linear_total": total_lin, "nonlinear": nonlin,
                "decomp_sum": total_decomp,
                "linear_share": float(total_lin / actual) if actual != 0 else None,
                "nonlinear_share": float(nonlin / actual) if actual != 0 else None,
                "families": {
                    g: {"linear_pnl": linear_terms[g], "share_of_actual": float(linear_terms[g] / actual) if actual != 0 else None,
                        "mean_beta": float(np.mean(beta_acc[g])) if beta_acc[g] else None}
                    for g in BEHAVIOR_GROUP_ORDER
                },
            },
        }
        out["targets"][target] = out_target
    return out


def _summ_ic(ic: np.ndarray, block_days: list[str], block_days_idx: list[str] | None = None) -> dict[str, Any]:
    days = block_days if block_days_idx is None else block_days_idx
    ic = np.asarray(ic, dtype=float)
    finite = np.isfinite(ic)

    def part(mask: np.ndarray) -> dict[str, Any]:
        vals = ic[mask & finite]
        if vals.size == 0:
            return {"n_days": 0, "mean_rank_ic": None, "icir": None, "t_stat": None}
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if vals.size > 1 else float("nan")
        icir = mean / sd if sd and sd > 0 else float("nan")
        return {"n_days": int(vals.size), "mean_rank_ic": mean, "icir": float(icir) if np.isfinite(icir) else None,
                "t_stat": float(icir * math.sqrt(vals.size)) if np.isfinite(icir) else None}

    day_arr = np.asarray(days)
    return {
        "full": part(np.ones(ic.size, dtype=bool)),
        "early": part(day_arr <= EARLY_END),
        "recent": part(day_arr > EARLY_END),
    }


# --------------------------------------------------------------------------------------
# 序列化
# --------------------------------------------------------------------------------------
def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


__all__ = [
    "ADV_TIERS", "BEHAVIOR_GROUPS", "BEHAVIOR_GROUP_ORDER", "BEHAVIOR_LABELS", "DenseData", "EARLY_END", "EARLY_START", "GROUPS",
    "HOLDING_BUCKETS", "MARKET_STATES", "MonthlyPools", "N_DEV_DAYS", "N_FEATURES", "RECENT_END", "RECENT_START", "RUN_SPECS", "ReconResult",
    "TABLE_FEATURES", "anatomy_a", "anatomy_b", "assert_dev_sealed", "build_dense", "build_monthly_pools", "family_factors", "jsonable",
    "market_states", "read_aux_grid", "read_dense", "read_fills", "read_ledger_csv", "read_predictions", "reconstruct", "state_attribution",
    "table_features", "write_json",
]
