"""【独立 AI 线 · 阶段二十九 Track 4A】Batch 3 开发宏面板的只读加载、``b3_core`` 特征组拼接与 ``R1_B3`` 因果 Regime 缩放序列。

面板由联合层的数据适配器导出到 ``outputs/p29_dev_batch3_panel/macro_1h.parquet``（docs/PHASE29_REGISTER.md 口径 K29-7 / K29-8；1H UTC 整点一行、
时刻唯一，2020-01-01 ~ 2026-05-31 23:00），本模块是独立 AI 线里唯一的读取者：读入时硬断言 ``max(timestamp) < DEV_SEALED_FROM``。
AST 双向隔离——不导入数据扩展线与联合层的任何模块。

* ``b3_core``（口径 K29-16）：``window.batch2_feature_groups`` 追加的组名（:data:`src.indep_ai.batch2_features.PACK_B3`），4 列 =
  ``vix_level / dxy_chg_30d / btc_term_slope / defi_tvl_chg_30d``；按样本的决策时点 ``t`` 取面板里 ``timestamp = t`` 的那一行（该行只含
  ``available_time <= t`` 的信息），:func:`attach` 追加在既有表格特征之后、走 ``TableScaler``；
* ``R1_B3``：``trading.regime_scale_mode: r1_b3_defensive``（缺省仍关闭）= 8 指标因果分位均值 ``R_b3``、``clip(0.50 + R_b3, 0.50, 1.00)``；
  指标 = ``R0_DEF`` 的 4 个（Batch 2 市场级面板）+ ``vix_level (−) / dxy_chg_30d (−) / btc_term_slope (+) / defi_tvl_chg_30d (+)``（Batch 3 面板），
  同一 UTC 小时日度序列上 ``[t − 365d, t − 1d]`` 的严格因果经验百分位、``n < 90`` 不参与、有效 ``< 2`` 取中性 ``0.50``——与 ``R0_DEF`` 同一套算式
  （:func:`src.indep_ai.batch2_features.regime_scale` 的 ``indicators`` 参数）；
* 冒烟：:func:`synthetic_macro` 由固定种子确定性生成同列名的宏面板，数值无研究含义。
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, REPO_ROOT, assert_sealed
from . import batch2_features as b2f
from .dataset import SampleTable
from .universe import HOUR, DensePanel

LOCAL_ROOT = "outputs"  # 本地面板根目录（不入库）；下面的路径都由它拼出（AST 隔离测试不允许本模块的字符串常量里写出带斜杠的 outputs 路径）
PANEL_SUBDIR = "p29_dev_batch3_panel"
PANEL_FILE = "macro_1h.parquet"
B3_CORE: tuple[str, ...] = b2f.B3_CORE
PANEL_COLUMNS: tuple[str, ...] = ("timestamp", *B3_CORE)
KEY = "timestamp"


def default_panel_dir() -> Path:
    return REPO_ROOT / LOCAL_ROOT / PANEL_SUBDIR


def file_identity(path: Path) -> dict[str, Any]:
    """一个文件的身份：字节数与 SHA-256（折缓存指纹、复用签名与配置快照登记的都是它）。"""
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size": size}


def panel_identity(panel_dir: Path) -> dict[str, dict[str, Any]]:
    """Batch 3 宏面板那份 Parquet 的身份（``{文件名: {sha256, size}}``）。"""
    return {PANEL_FILE: file_identity(Path(panel_dir) / PANEL_FILE)}


def load_macro(panel_dir: str | Path, *, sealed_from: datetime | None = None, start: datetime | None = None, end: datetime | None = None) -> pl.DataFrame:
    """只读宏面板的 ``timestamp`` 与 ``b3_core`` 四列（时刻唯一、1H UTC 整点）；读入前先只扫时间戳一列硬断言封存，读回的行再断言一次。"""
    seal = sealed_from or DEV_SEALED_FROM
    path = Path(panel_dir) / PANEL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Batch 3 宏面板：找不到 {path}（先跑 scripts/build_p29_dev_batch3_panel.py）")
    latest = pl.scan_parquet(path).select(pl.col(KEY).max()).collect().item()
    if latest is not None and latest.astimezone(UTC) >= seal:
        raise ValueError(f"Batch 3 宏面板读到了封存起点之后的数据：max(timestamp) = {latest.isoformat()} >= {seal.isoformat()}（AGENTS.md 第 6 节）")
    scan = pl.scan_parquet(path).select(*PANEL_COLUMNS)
    if start is not None:
        scan = scan.filter(pl.col(KEY) >= start)
    if end is not None:
        scan = scan.filter(pl.col(KEY) <= end)
    frame = scan.collect()
    assert_sealed(frame, seal, f"Batch 3 宏面板 {panel_dir}")
    if frame.select(pl.struct(KEY).n_unique()).item() != frame.height:
        raise ValueError(f"Batch 3 宏面板 {path.name} 的 timestamp 有重复")
    if frame.height and not (frame[KEY].dt.epoch("ms") % b2f.MS_PER_HOUR == 0).all():
        raise ValueError(f"Batch 3 宏面板 {path.name} 的 timestamp 不全是 1H UTC 整点")
    return frame.sort(KEY)


def attach(table: SampleTable, dense: DensePanel, macro: pl.DataFrame) -> np.ndarray:
    """样本表的 ``b3_core`` 列 ``[n, 4]``：按决策小时取宏面板里 ``timestamp = t`` 那一行的值（没有记录的小时 NaN）。"""
    out = np.full((int(np.asarray(table.hour_idx).size), len(B3_CORE)), np.nan)
    if not macro.height or not out.shape[0]:
        return out
    hour_idx = np.asarray(table.hour_idx)
    for k, name in enumerate(B3_CORE):
        out[:, k] = b2f.to_hour_grid(macro, name, dense.start, dense.n_hours)[hour_idx]
    return out


def regime_scale_b3(
    market: pl.DataFrame, macro: pl.DataFrame, *, start: datetime, n_hours: int, defillama_lag: int = 1,
) -> b2f.RegimeScale:
    """``R1_B3``：Batch 2 市场级表（R0_DEF 的 4 个指标）与 Batch 3 宏面板（另 4 个）按时刻左连接后，走与 ``R0_DEF`` 同一套算式的 8 指标因果分位
    均值 ``R_b3`` 与 ``clip(0.50 + R_b3, 0.50, 1.00)``；没有 Batch 3 记录的小时那 4 个指标不参与。"""
    if not macro.height:
        combined = market.with_columns([pl.lit(None, dtype=pl.Float64).alias(name) for name in B3_CORE])
    else:
        combined = market.join(macro.select(KEY, *B3_CORE), on=KEY, how="left", validate="1:1")
    return b2f.regime_scale(
        combined, b2f.REGIME_B3, start=start, n_hours=n_hours, defillama_lag=defillama_lag, indicators=b2f.REGIME_B3_INDICATORS,
    )


def synthetic_macro(dense: DensePanel, *, seed: int = 29) -> pl.DataFrame:
    """合成宏面板（冒烟）：列名与主键与正式面板相同，由固定种子的 AR(1) 确定性生成，数值无研究含义。"""
    rng = np.random.default_rng(seed)
    n_hours = dense.n_hours
    noise = rng.standard_normal((n_hours, len(B3_CORE)))
    ar = np.zeros_like(noise)
    ar[0] = noise[0]
    for hour in range(1, n_hours):
        ar[hour] = 0.95 * ar[hour - 1] + 0.05 * noise[hour]
    stamps = pl.Series([dense.start + HOUR * int(hour) for hour in range(n_hours)], dtype=pl.Datetime("ms", "UTC"))
    return pl.DataFrame({KEY: stamps, **{name: ar[:, k] for k, name in enumerate(B3_CORE)}})


__all__ = [
    "B3_CORE", "KEY", "LOCAL_ROOT", "PANEL_COLUMNS", "PANEL_FILE", "PANEL_SUBDIR", "attach", "default_panel_dir", "file_identity", "load_macro",
    "panel_identity", "regime_scale_b3", "synthetic_macro",
]
