"""【独立 AI 线 · 阶段十五-B 第二批】开发期严格 5 分钟时间网格的读取、288 槽窗口与三种分钟分支视图
（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 3.1 ~ 3.2）。

网格产物由 ``scripts/build_p15_5m_grid.py`` 经联合层的只读适配器从 ``data_ext/`` 导出到 ``outputs/p15_dev_5m_grid/grid/``
（按月分区，只有至少一个通道有效的 ``(合约, 槽位)`` 才出行）；独立 AI 线只读 ``outputs/`` 下的导出结果，
**不导入**数据扩展底座或联合层（AST 隔离测试双向锁定）。

窗口与因果
----------
决策时刻 ``t`` 的分钟窗口严格是 ``[t − 24h, t)`` 共 288 个固定槽（最后一个允许的槽是 ``t − 5min``）：次日 00:00 决策之前，
前一天 23:55 可用、当天 00:00 不可用。差分通道（``dlog_oi_5m`` / ``dlog_top_pos_5m``）在导出时只在相邻两槽恰好相隔 5 分钟时
计算（绝不跨缺口）；这里再把每个窗口的**第一个槽**强制屏蔽——它的前一个槽在窗口之外，不向窗外借值。网格里没有记录的槽位
就是全零（数值 0、掩码 0），与「掩码置 0」同一形态。

标准化与三种视图（先完成差分与标准化，再构造视图；:func:`minute_branch_input`）
------------------------------------------------------------------------------------
* 折内只在本折拟合段的**有效槽**上估计每个通道的均值与总体标准差（:func:`grid_statistics`），``clip((x − mu) / (sigma + eps), ±clip)``，
  无效槽保持 0（:func:`standardize_grid`）；某通道在拟合段没有任何有效槽时 ``mu = 0``、``sigma = 1``；
* ``S2``（``raw``）：完整 288 槽按时间排列的 5 分钟序列；
* ``S1``（``hour_mean``）：每小时内各通道的**有效槽**替换为该小时有效槽的均值，掩码位置不变（保留小时均值与缺失位置、抹去
  小时内轨迹；均值按取值升序排序后累加，所以同一小时内交换两个有效槽，结果逐位不变）；
* ``S0``（``zero``）：数值与掩码全置零（分钟分支结构保留）。
模型输入 ``[8, 288]`` = 4 个数值通道 + 4 个 0 / 1 掩码通道；整窗没有任何有效槽时分钟分支的输出固定为 0（模型里硬置零）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import assert_sealed
from .universe import DensePanel

SLOT_MS = 300_000  # 一个网格槽位 = 5 分钟
GRID_MIN_VALID_OI = 6  # 某小时有效 OI 记录不足它：整小时屏蔽（与导出同一常数）
SLOTS_PER_HOUR = 12
WINDOW_SLOTS = 288  # [t − 24h, t) = 24 × 12 个固定槽
WINDOW_HOURS = WINDOW_SLOTS // SLOTS_PER_HOUR
VALUE_COLUMNS: tuple[str, ...] = ("dlog_oi_5m", "log_taker_5m", "log_ls_div_5m", "dlog_top_pos_5m")
MASK_COLUMNS: tuple[str, ...] = ("mask_dlog_oi_5m", "mask_log_taker_5m", "mask_log_ls_div_5m", "mask_dlog_top_pos_5m")
DIFF_CHANNELS: tuple[int, ...] = (0, 3)  # 相邻差分通道在 VALUE_COLUMNS 里的位置：窗口的第一个槽强制屏蔽
N_GRID_VALUES = len(VALUE_COLUMNS)
N_GRID_CHANNELS = 2 * N_GRID_VALUES  # 4 个数值通道 + 4 个掩码通道
VIEW_ZERO, VIEW_HOUR_MEAN, VIEW_RAW = "zero", "hour_mean", "raw"
VIEWS: tuple[str, ...] = (VIEW_ZERO, VIEW_HOUR_MEAN, VIEW_RAW)
VIEW_LABELS: dict[str, str] = {
    VIEW_ZERO: "S0：分钟分支结构保留，数值与掩码全置零", VIEW_HOUR_MEAN: "S1：每小时内各通道有效槽替换为该小时有效槽均值",
    VIEW_RAW: "S2：完整 288 槽按时间排列的 5 分钟序列",
}
GRID_FILE = "grid.parquet"
GRID_SUBDIR = "grid"
KEY_STRIDE = 10**7  # keys = 合约下标 × KEY_STRIDE + 槽位下标（槽位下标远小于它）
VIEW_CHUNK_ROWS = 20_000  # 视图变换按行分块（每行只看自己的窗口，分块不改变任何一个数）


@dataclass(frozen=True)
class Grid5m:
    """严格 5 分钟网格的紧凑数组，按 ``keys``（合约下标 × :data:`KEY_STRIDE` + 槽位下标）升序；没有记录的槽位就是全零。

    ``values`` ``[N, 4]`` float32（掩码为 0 处已是 0）、``masks`` ``[N, 4]`` uint8（0 / 1）；槽位下标 0 对应 ``start``（稠密面板的
    第 0 小时），时间轴共 ``n_slots`` = 小时数 × 12 个槽。
    """

    keys: np.ndarray
    values: np.ndarray
    masks: np.ndarray
    start: datetime
    n_slots: int
    info: dict[str, Any]

    @property
    def n_rows(self) -> int:
        return int(self.keys.size)


def _epoch_ms(value: datetime) -> int:
    """aware datetime → 毫秒纪元（整数运算，不经浮点）。"""
    return int(value.timestamp()) * 1000 + value.microsecond // 1000


def load_grid_5m(
    folder: str | Path, dense: DensePanel, *, symbols: np.ndarray, start: datetime, end: datetime, sealed_from: datetime,
) -> Grid5m:
    """读 ``outputs/p15_dev_5m_grid/grid/`` 的按月分区 → :class:`Grid5m`（与 ``dense`` 同一合约顺序、同一起点的时间轴）。

    只保留 ``symbols``（样本表里出现过的合约下标）的行；时间戳必须落在 ``[start, end]`` 所在的小时里且 ``max(timestamp) < sealed_from``
    （违反直接 ``ValueError``，AGENTS.md 第 6.3 节）；同一 ``(合约, 槽位)`` 出现多行、掩码不是 0 / 1、时间戳不在 5 分钟边界上
    都直接报错——绝不取舍、绝不吸附。
    """
    folder = Path(folder)
    files = sorted((folder / GRID_SUBDIR).glob(f"year=*/month=*/{GRID_FILE}"))  # 导出根目录下的 grid/（scripts/build_p15_5m_grid.py 的落盘布局）
    if not files:
        raise FileNotFoundError(
            f"未找到 5 分钟时间网格分区：{folder.as_posix()}/{GRID_SUBDIR}/year=*/month=*/{GRID_FILE}（请先执行 scripts/build_p15_5m_grid.py）"
        )
    if sealed_from is None:
        raise ValueError("读取 5 分钟时间网格必须给出 sealed_from（开发验证池的封存起点）")
    stamps = pl.scan_parquet([path.as_posix() for path in files]).select(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last")).collect().row(0)
    if stamps[0] is None or stamps[1] is None:
        raise ValueError(f"5 分钟时间网格 {folder.as_posix()} 里没有任何记录")
    assert_sealed(
        pl.DataFrame({"timestamp": [stamps[1]]}, schema={"timestamp": pl.Datetime("ms", "UTC")}), sealed_from, f"5 分钟时间网格 {folder.as_posix()}"
    )
    first, last = start - timedelta(minutes=5), end + timedelta(minutes=5 * (SLOTS_PER_HOUR - 1))
    if stamps[0] < first or stamps[1] > last:
        raise ValueError(f"5 分钟网格的时间范围 {stamps[0]} ~ {stamps[1]} 越出读取窗口 [{start.isoformat()}, {end.isoformat()}] 的小时轴")
    allowed = np.unique(np.asarray(symbols, dtype=np.int64))
    order = {symbol: k for k, symbol in enumerate(dense.symbols)}
    schema = {"sym": pl.Int64, "slot": pl.Int64, **{name: pl.Float32 for name in VALUE_COLUMNS}, **{name: pl.UInt8 for name in MASK_COLUMNS}}
    parts: list[pl.DataFrame] = []
    for path in files:
        part = (
            pl.scan_parquet(path.as_posix())
            .select(
                pl.col("symbol").replace_strict(order, default=None, return_dtype=pl.Int64).alias("sym"),
                (pl.col("timestamp").dt.replace_time_zone(None).cast(pl.Int64) - _epoch_ms(dense.start)).alias("_ms"),
                *[pl.col(name) for name in (*VALUE_COLUMNS, *MASK_COLUMNS)],
            )
            .filter(pl.col("sym").is_not_null() & pl.col("sym").is_in(allowed.tolist()))
            .collect()
        )
        if (part["_ms"] % SLOT_MS != 0).any():  # 非整 5 分钟的槽位在导出时已剔除；读到的网格里再出现就是产物损坏
            raise ValueError(f"{path.as_posix()} 里有不在 5 分钟边界上的时间戳，产物损坏")
        parts.append(part.with_columns((pl.col("_ms") // SLOT_MS).alias("slot")).select(list(schema)))
    frame = pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema=schema)
    if frame.height == 0:
        raise ValueError(f"5 分钟时间网格里没有样本表涉及的任何合约（{allowed.size} 个合约下标）的记录")
    masks = frame[MASK_COLUMNS].to_numpy().astype(np.uint8)
    if not np.isin(masks, (0, 1)).all():
        raise ValueError("5 分钟网格的掩码列出现 0 / 1 之外的取值，产物损坏")
    values = np.where(masks > 0, frame[VALUE_COLUMNS].to_numpy().astype(np.float32), np.float32(0.0))
    keys = frame["sym"].to_numpy().astype(np.int64) * KEY_STRIDE + frame["slot"].to_numpy().astype(np.int64)
    order_idx = np.argsort(keys, kind="stable")
    keys, values, masks = keys[order_idx], np.ascontiguousarray(values[order_idx]), np.ascontiguousarray(masks[order_idx])
    if keys.size > 1 and not (np.diff(keys) > 0).all():
        raise ValueError("5 分钟网格里同一 (合约, 槽位) 出现多行，产物损坏")
    n_slots = int(dense.n_hours) * SLOTS_PER_HOUR
    if int(keys[-1] % KEY_STRIDE) >= n_slots or int(keys[-1]) >= len(dense.symbols) * KEY_STRIDE:
        raise ValueError("5 分钟网格的槽位下标越出稠密面板的小时轴")
    info = {
        "source": folder.as_posix(), "n_rows": int(keys.size), "n_symbols": int(np.unique(keys // KEY_STRIDE).size),
        "first": stamps[0].isoformat(), "last": stamps[1].isoformat(), "n_slots": n_slots,
    }
    return Grid5m(keys=keys, values=values, masks=masks, start=dense.start, n_slots=n_slots, info=info)


def synthetic_grid_5m(dense: DensePanel, symbols: np.ndarray) -> Grid5m:
    """冒烟 / 合成面板用的网格：由稠密行情确定性生成（每小时 12 个槽；数值只供端到端冒烟，没有真实含义）。

    有效 K 线的小时各有 12 个槽（差分通道在上一小时无效时屏蔽该小时第一个槽）；排序后下标能被 7 整除的合约每小时只有前 5 个槽
    （不足 6 条有效 OI，那些小时整段没有记录），下标能被 11 整除的合约每 37 个小时整段没有记录（制造整窗全屏蔽的样本）。
    """
    picked = np.unique(np.asarray(symbols, dtype=np.int64))
    hours = np.arange(dense.n_hours)
    blocks = []
    for j, symbol in enumerate(picked):
        hour = np.repeat(hours, SLOTS_PER_HOUR)
        slot_in_hour = np.tile(np.arange(SLOTS_PER_HOUR), dense.n_hours)
        present = dense.valid[symbol, hour]
        if j % 7 == 0:
            present &= slot_in_hour < 5  # 该合约每小时只有 5 条记录：掩码全 0，不出行
        if j % 11 == 0:
            present &= (hour % 37) != 0  # 整段没有记录的小时
        # 与导出同一道小时屏蔽：某小时有效 OI 记录不足 6 条时全部槽的掩码置 0（这样的行不出行）
        present &= np.repeat(present.reshape(-1, SLOTS_PER_HOUR).sum(axis=1) >= GRID_MIN_VALID_OI, SLOTS_PER_HOUR)
        previous = np.concatenate(([False], present[:-1]))
        masks = np.column_stack([present & previous if c in DIFF_CHANNELS else present for c in range(N_GRID_VALUES)]).astype(np.uint8)
        phase = hour / 7.0 + slot_in_hour
        values = np.column_stack([
            0.01 * np.sin(phase), 0.2 * np.cos(hour / 11.0 + slot_in_hour / 3.0), 0.05 * np.sin(hour / 5.0 + slot_in_hour / 2.0),
            0.02 * np.cos(hour / 13.0 + slot_in_hour / 4.0),
        ]).astype(np.float32) * masks
        keep = masks.any(axis=1)
        blocks.append((symbol * KEY_STRIDE + hour * SLOTS_PER_HOUR + slot_in_hour, values, masks, keep))
    keys = np.concatenate([block[0][block[3]] for block in blocks])
    values = np.ascontiguousarray(np.concatenate([block[1][block[3]] for block in blocks]))
    masks = np.ascontiguousarray(np.concatenate([block[2][block[3]] for block in blocks]))
    n_slots = int(dense.n_hours) * SLOTS_PER_HOUR
    return Grid5m(keys=keys, values=values, masks=masks, start=dense.start, n_slots=n_slots, info={"source": "synthetic", "n_rows": int(keys.size)})


def minute_windows(grid: Grid5m, sym: np.ndarray, hour_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个样本 ``(合约, 决策时点)`` 的 288 槽窗口 ``[t − 24h, t)``：``(values [n, 4, 288] float32, masks [n, 4, 288] uint8)``。

    窗口严格是 ``[t − 24h, t)``：最后一个槽是 ``t − 5min``，``t`` 及之后的槽绝不入窗；差分通道的第一个槽强制屏蔽。
    网格里没有记录的槽位是 0 / 0。``sym`` / ``hour_idx`` 是样本表里的合约下标与决策时点的小时下标。
    """
    sym, hour = np.asarray(sym, dtype=np.int64), np.asarray(hour_idx, dtype=np.int64)
    if sym.ndim != 1 or sym.shape != hour.shape:
        raise ValueError("sym 与 hour_idx 必须是同形的一维数组")
    values = np.zeros((hour.size, N_GRID_VALUES, WINDOW_SLOTS), dtype=np.float32)
    masks = np.zeros((hour.size, N_GRID_VALUES, WINDOW_SLOTS), dtype=np.uint8)
    if hour.size == 0:
        return values, masks
    begin = hour * SLOTS_PER_HOUR - WINDOW_SLOTS
    if begin.min() < 0:
        raise ValueError(f"决策时点的小时下标最小是 {int(hour.min())}：早于 24h 的分钟窗口，样本表须从第 24 小时之后开始")
    _scatter(grid, sym, begin, values, masks)
    for c in DIFF_CHANNELS:  # 窗口第一个槽的差分要用到窗口之外的前一个槽：强制屏蔽，不向窗外借值
        masks[:, c, 0], values[:, c, 0] = 0, np.float32(0.0)
    return values, masks


def minute_masks(grid: Grid5m, sym: np.ndarray, hour_idx: np.ndarray) -> np.ndarray:
    """只取窗口的掩码 ``[n, 4, 288]``（覆盖率统计用；与 :func:`minute_windows` 同一窗口与同一屏蔽规则）。"""
    sym, hour = np.asarray(sym, dtype=np.int64), np.asarray(hour_idx, dtype=np.int64)
    if sym.ndim != 1 or sym.shape != hour.shape:
        raise ValueError("sym 与 hour_idx 必须是同形的一维数组")
    masks = np.zeros((hour.size, N_GRID_VALUES, WINDOW_SLOTS), dtype=np.uint8)
    if hour.size == 0:
        return masks
    begin = hour * SLOTS_PER_HOUR - WINDOW_SLOTS
    if begin.min() < 0:
        raise ValueError(f"决策时点的小时下标最小是 {int(hour.min())}：早于 24h 的分钟窗口，样本表须从第 24 小时之后开始")
    _scatter(grid, sym, begin, None, masks)
    for c in DIFF_CHANNELS:
        masks[:, c, 0] = 0
    return masks


def _scatter(grid: Grid5m, sym: np.ndarray, begin: np.ndarray, values: np.ndarray | None, masks: np.ndarray) -> None:
    """把网格里落在每个样本窗口 ``[begin, begin + 288)`` 内的行按槽位写进稠密窗口（就地修改）。"""
    low = np.searchsorted(grid.keys, sym * KEY_STRIDE + begin, side="left")
    high = np.searchsorted(grid.keys, sym * KEY_STRIDE + begin + WINDOW_SLOTS, side="left")
    counts = high - low
    rows = np.repeat(np.arange(sym.size), counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    picked = np.repeat(low, counts) + offsets
    position = grid.keys[picked] - sym[rows] * KEY_STRIDE - begin[rows]
    for c in range(N_GRID_VALUES):
        masks[rows, c, position] = grid.masks[picked, c]
        if values is not None:
            values[rows, c, position] = grid.values[picked, c]


def grid_statistics(values: np.ndarray, masks: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """折内标准化的 ``(mu, sigma)``：只看 ``rows``（拟合段）上掩码为 1 的槽，逐通道估计均值与总体标准差（与序列通道的
    :func:`src.indep_ai.dataset.seq_statistics` 同一算式）；某通道在拟合段没有任何有效槽时 ``mu = 0``、``sigma = 1``。"""
    mu, sigma = np.zeros(N_GRID_VALUES), np.ones(N_GRID_VALUES)
    for c in range(N_GRID_VALUES):
        on = masks[rows, c] > 0
        count = int(on.sum())
        if count == 0:
            continue
        x = values[rows, c][on].astype(np.float64)
        mu[c] = x.sum() / count
        sigma[c] = math.sqrt(max((x * x).sum() / count - mu[c] ** 2, 0.0))
    return mu, sigma


def standardize_grid(values: np.ndarray, masks: np.ndarray, mu: np.ndarray, sigma: np.ndarray, *, eps: float, clip: float) -> np.ndarray:
    """按给定的 ``(mu, sigma)`` 标准化数值通道：``clip((x − mu) / (sigma + eps), ±clip)``；无效槽保持 0.0。"""
    out = np.zeros(values.shape, dtype=np.float32)
    for c in range(N_GRID_VALUES):
        on = masks[:, c] > 0
        x = (values[:, c].astype(np.float64) - mu[c]) / (sigma[c] + eps)
        out[:, c] = np.clip(x, -clip, clip) * on
    return out


def hour_mean_view(values: np.ndarray, masks: np.ndarray, *, chunk: int = VIEW_CHUNK_ROWS) -> np.ndarray:
    """``S1`` 视图：每小时内各通道的**有效槽**替换为该小时有效槽的均值，无效槽保持 0（掩码不变）。

    均值在 float64 里按取值升序排序后累加（:func:`numpy.cumsum` 顺序固定），再转回 float32：结果只取决于该小时有效槽的
    **取值集合**，所以同一小时内交换两个有效槽，输出逐位不变。
    """
    out = np.zeros(values.shape, dtype=np.float32)
    for low in range(0, values.shape[0], chunk):
        v = values[low:low + chunk].reshape(-1, N_GRID_VALUES, WINDOW_HOURS, SLOTS_PER_HOUR)
        m = masks[low:low + chunk].reshape(-1, N_GRID_VALUES, WINDOW_HOURS, SLOTS_PER_HOUR)
        count = m.sum(axis=-1)
        ordered = np.sort(np.where(m > 0, v, np.inf), axis=-1).astype(np.float64)
        running = np.cumsum(ordered, axis=-1)
        total = np.take_along_axis(running, np.maximum(count, 1)[..., None] - 1, axis=-1)[..., 0]
        mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)
        out[low:low + chunk] = np.where(m > 0, mean[..., None], 0.0).astype(np.float32).reshape(-1, N_GRID_VALUES, WINDOW_SLOTS)
    return out


def minute_branch_input(values: np.ndarray, masks: np.ndarray, view: str) -> np.ndarray:
    """分钟分支的模型输入 ``[n, 8, 288]`` float32（前 4 个数值通道、后 4 个 0 / 1 掩码通道）。

    ``values`` / ``masks`` 须已按本折拟合段完成差分与标准化（:func:`standardize_grid`）；``view`` 是 :data:`VIEWS` 之一。
    """
    if view not in VIEWS:
        raise ValueError(f"分钟分支视图只能是 {VIEWS} 之一，得到 {view!r}")
    if view == VIEW_ZERO:
        return np.zeros((values.shape[0], N_GRID_CHANNELS, WINDOW_SLOTS), dtype=np.float32)
    shown = hour_mean_view(values, masks) if view == VIEW_HOUR_MEAN else values
    return np.concatenate([shown, masks.astype(np.float32)], axis=1)


def window_any_valid(masks: np.ndarray) -> np.ndarray:
    """每个样本的窗口里是否至少有一个有效槽 ``[n]``（整窗全屏蔽时分钟分支的输出固定为 0）。"""
    return masks.any(axis=(1, 2))


def _group_sum(groups: np.ndarray, values: np.ndarray, n_groups: int) -> list[int]:
    """按组求和（整数计数）：``np.bincount`` 的权重是浮点，先四舍五入再取整，计数恒为精确整数。"""
    return np.rint(np.bincount(groups, weights=np.asarray(values, dtype=np.float64), minlength=n_groups)).astype(np.int64).tolist()


def coverage_by_group(masks: np.ndarray, groups: np.ndarray, n_groups: int) -> dict[str, Any]:
    """按样本分组（如月份）的覆盖率（只描述）：每组样本数、逐通道的有效槽占比（有效槽数 ÷ (288 × 样本数)）、至少有一个有效槽的
    小时数占比（÷ (24 × 样本数)）与整窗全屏蔽的样本数。``masks`` 是 :func:`minute_masks` 的输出，``groups`` 是每个样本的组号。"""
    groups = np.asarray(groups, dtype=np.int64)
    if masks.shape[0] != groups.size:
        raise ValueError("masks 与 groups 的行数对不上")
    size = np.bincount(groups, minlength=n_groups).astype(np.int64)
    out: dict[str, Any] = {"n": size.tolist()}
    for c, name in enumerate(VALUE_COLUMNS):
        slot_on = masks[:, c, :].reshape(-1, WINDOW_HOURS, SLOTS_PER_HOUR)  # 行数写成 −1：选样为空（0 行）时也能变形
        out[name] = {
            "valid_slots": _group_sum(groups, slot_on.sum(axis=(1, 2)), n_groups),
            "hours_any": _group_sum(groups, slot_on.any(axis=2).sum(axis=1), n_groups),
        }
    out["n_empty_window"] = _group_sum(groups, (~window_any_valid(masks)).astype(np.int64), n_groups)
    any_slot = masks.max(axis=1).reshape(-1, WINDOW_HOURS, SLOTS_PER_HOUR)  # 任一通道有效的槽 / 小时
    out["any"] = {
        "valid_slots": _group_sum(groups, any_slot.sum(axis=(1, 2)), n_groups),
        "hours_any": _group_sum(groups, any_slot.any(axis=2).sum(axis=1), n_groups),
    }
    return out


def coverage_report(
    grid: Grid5m, table: Any, *, oos_start: datetime, slice_start: datetime, slice_end: datetime,
    folds: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """入池样本的 5 分钟覆盖率（规格书 3.1「先看覆盖再训练」；只描述，不进任何计分）。

    对样本表里全部入窗样本取 ``minute_masks`` 的窗口，按**决策月份**分组，在三种选样上各出一份逐通道的覆盖率：

    * ``trade_utc00``：Top-20 交易池成员（``table.in_trade_pool``）且在每日 UTC 00 的决策时点（主比较口径）；
    * ``trade_4h``：Top-20 交易池成员的全部 4H 决策时点；
    * ``train_4h``：训练池（样本表的全部行）的全部 4H 决策时点。

    每份都按决策时刻拆成「样本外起点前」与「样本外窗内」两组：``t < oos_start`` 的样本只会出现在各折的拟合段（拟合专用期），
    ``t >= oos_start`` 的样本在唯一一折里是测试样本（同时也是更晚各折的训练来源）。逐通道给出有效槽占比（有效槽数 ÷ (288 × 样本数)）、
    至少有一个有效槽的小时占比（÷ (24 × 样本数)）与整窗全屏蔽的样本数；``slice`` 另把 ``[slice_start, slice_end]`` 的月份汇总成一组。

    ``folds`` 是调用方按与训练完全相同的切分给出的逐折行下标（``[{"fold", "test_start", "test_end", "fit", "val", "test"}, ...]``，
    元素都是样本表的行下标）：给出时另出 ``folds`` 块，在 ``trade_utc00`` 与 ``train_4h`` 两种选样上逐折 × 拟合 / 验证 / 测试分区
    统计同一组覆盖率——模型在每一折里真正拿去拟合的样本有多少带分钟分支输入。
    """
    sym, hour, eligible = table.symbol_idx, table.hour_idx, table.eligible
    rows = np.flatnonzero(eligible)
    masks = minute_masks(grid, sym[rows], hour[rows])
    month = table.month_idx[rows]
    n_months = len(table.month_starts)
    utc00 = (table.start.hour + hour[rows]) % 24 == 0  # 每日 UTC 00 的决策时点
    trade = np.ones(rows.size, dtype=bool) if table.in_trade_pool is None else table.in_trade_pool[rows]

    def hour_of(stamp: datetime) -> int:  # 时刻 → 小时下标（样本表的决策时点都是整点）
        return int((stamp - table.start) / timedelta(hours=1))

    tested = hour[rows] >= hour_of(oos_start)
    in_slice = (hour[rows] >= hour_of(slice_start)) & (hour[rows] <= hour_of(slice_end))

    def block(pick: np.ndarray) -> dict[str, Any]:
        return coverage_by_group(masks[pick], month[pick], n_months)

    out: dict[str, Any] = {
        "months": [stamp.strftime("%Y-%m") for stamp in table.month_starts], "n_eligible": int(rows.size), "window_slots": WINDOW_SLOTS,
        "note": "有效槽占比 = 该通道有效槽数 / (288 × 样本数)；有效小时占比 = 至少有一个该通道有效槽的小时数 / (24 × 样本数)；"
                "样本外起点前 = 决策时刻早于样本外起点的样本（只会出现在拟合段），样本外窗内 = 样本外窗里的样本（在唯一一折里是测试样本，"
                "也是更晚各折的训练来源）",
        "selections": {},
    }
    picks = {"trade_utc00": trade & utc00, "trade_4h": trade, "train_4h": np.ones(rows.size, dtype=bool)}
    for name, pick in picks.items():
        chosen_fit, chosen_test = pick & ~tested, pick & tested
        out["selections"][name] = {
            "fit": block(chosen_fit), "test": block(chosen_test),
            "slice_fit": _slice_totals(masks[chosen_fit & in_slice]), "slice_test": _slice_totals(masks[chosen_test & in_slice]),
        }
    if folds:
        where = np.full(hour.size, -1, dtype=np.int64)  # 样本表行下标 → 入窗样本里的位置（不在入窗样本里 = −1）
        where[rows] = np.arange(rows.size)
        out["folds"] = {}
        for name in ("trade_utc00", "train_4h"):
            pick = picks[name]
            per_fold = []
            for fold in folds:
                entry: dict[str, Any] = {
                    "fold": int(fold["fold"]), "test_start": str(fold["test_start"]), "test_end": str(fold["test_end"]),
                }
                for split in ("fit", "val", "test"):
                    at = where[np.asarray(fold[split], dtype=np.int64)]
                    at = at[at >= 0]  # 分区里不是入窗样本的行不参与
                    entry[split] = _slice_totals(masks[at[pick[at]]])
                per_fold.append(entry)
            out["folds"][name] = per_fold
    return out


def _slice_totals(masks: np.ndarray) -> dict[str, Any]:
    """一组样本的覆盖率汇总（与 :func:`coverage_by_group` 的逐组统计同一口径，只是把全部样本并成一组）。"""
    n = int(masks.shape[0])
    any_slot = masks.max(axis=1).reshape(n, WINDOW_HOURS, SLOTS_PER_HOUR) if n else np.zeros((0, WINDOW_HOURS, SLOTS_PER_HOUR), dtype=np.uint8)
    out: dict[str, Any] = {
        "n": n, "n_empty_window": int((~window_any_valid(masks)).sum()) if n else 0,
        "any": {
            "valid_slots": int(any_slot.sum()), "valid_ratio": float(any_slot.sum() / max(WINDOW_SLOTS * n, 1)),
            "hours_any": int(any_slot.any(axis=2).sum()), "hours_ratio": float(any_slot.any(axis=2).sum() / max(WINDOW_HOURS * n, 1)),
        },
    }
    for c, name in enumerate(VALUE_COLUMNS):
        on = masks[:, c, :].reshape(n, WINDOW_HOURS, SLOTS_PER_HOUR)
        out[name] = {
            "valid_slots": int(on.sum()), "valid_ratio": float(on.sum() / max(WINDOW_SLOTS * n, 1)),
            "hours_any": int(on.any(axis=2).sum()), "hours_ratio": float(on.any(axis=2).sum() / max(WINDOW_HOURS * n, 1)),
        }
    return out


__all__ = [
    "DIFF_CHANNELS", "GRID_FILE", "GRID_MIN_VALID_OI", "GRID_SUBDIR", "KEY_STRIDE", "MASK_COLUMNS", "N_GRID_CHANNELS", "N_GRID_VALUES", "SLOTS_PER_HOUR",
    "SLOT_MS", "VALUE_COLUMNS", "VIEW_CHUNK_ROWS", "VIEW_HOUR_MEAN", "VIEW_LABELS", "VIEW_RAW", "VIEW_ZERO", "VIEWS", "WINDOW_HOURS",
    "WINDOW_SLOTS", "Grid5m", "coverage_by_group", "coverage_report", "grid_statistics", "hour_mean_view", "load_grid_5m", "minute_branch_input",
    "minute_masks", "minute_windows", "standardize_grid", "synthetic_grid_5m", "window_any_valid",
]
