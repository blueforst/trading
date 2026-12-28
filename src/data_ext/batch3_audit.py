"""【数据扩展底座 · Batch 3 审计】Phase 29 Track 1 只读开发窗审计：覆盖率与质量、因果证明、正交性与 Regime 三分位体检
（docs/PHASE29_REGISTER.md 口径 K29-8；只描述、不筛选、不提名）。

只读 ``data_ext/batch3/`` 的正式版本（经 :func:`src.data_ext.batch3.load_batch3` 的只读闸门）、导出面板 ``outputs/p29_dev_batch3_panel/``、
开发面板里 BTC 的 1H 行与四条策略的入库汇总（读前经配置快照认定 21 折开发窗，认定不了的汇总一个字节都不打开）；断言全部读入不越
``2026-06-01 00:00 UTC``。零模型训练、零调参。写 ``reports/data_ext/batch3_audit.{md,json}``（入口 ``scripts/data_ext/audit_batch3.py``）。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable

import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, UTC
from .batch2 import HOUR_MS, assert_before_seal
from .batch2_audit import PANEL_COLUMNS, spearman
from .batch2_reference import TABLE_FEATURES, build_dense, table_features
from .batch2_stats import TIER_LABELS, conditional_terciles, load_dev_strategy, strategy_daily
from .batch3 import DATASET_OF, LANDING, SOURCES, batch3_root, load_batch3
from .batch3_features import BATCH2_MARKET_COLUMNS, PANEL_END, PANEL_START

DAY_MS = 86_400_000
REPORT = "batch3_audit"
OUT_DIR = "reports/data_ext"
PANEL_REL = "outputs/p29_dev_batch3_panel"
PANEL_FILE, EXPORT_AUDIT = "macro_1h.parquet", "export_audit.json"
OOS_START, OOS_END = datetime(2021, 3, 1, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC)
BTC = "BTC/USDT:USDT"
MIN_PAIRS = 30
JUMP_Z = 10.0
STRATEGIES: tuple[tuple[str, str, str], ...] = (  # (代号, reports/indep_ai 下的目录, run_id)：四条既有策略的基准档日收益
    ("REGIME_D", "phase23_orthogonal_alpha/runs", "p23_blend_best_regime_d"),
    ("MH7030", "phase28_mh/runs", "p28_mh_24_168_7030"),
    ("LGBM_PM", "", "p23_lgbm_pm"),
    ("C0-seq", "", "p16_c0_seq"),
)
TERCILE_COLUMNS: tuple[str, ...] = (
    "stable_mcap_chg_30d", "defi_tvl_chg_30d", "cb_btc_prem_z_168h", "dxy_chg_30d", "vix_chg_20d", "nasdaq_ret_30d",  # M_t 的六个指标
    "btc_iv_rv_spread", "btc_q_front_basis_ann", "eth_btc_dvol_spread", "deribit_binance_btc_fund_spread_7d",  # D_t 的四个（基差用原始年化值）
    "vix_level", "btc_term_slope",  # R1_B3 另加的两个
)
FWD_HOURS = (168, 720)
STAGE = "Phase 29 Track 1 · data_ext Batch 3 跨市场数据源审计（只读开发窗 2020-01-01 ~ 2026-05-31 23:00 UTC）"


class CausalBreach(RuntimeError):
    """导出审计里某一列在某个时点用到了 ``available_time > t`` 的记录：审计停止、不出报告。"""


VALUE_COLUMN: dict[str, str] = {  # 覆盖率 / 质量统计看的数值列（按数据集）
    DATASET_OF["fred"]: "value", DATASET_OF["defillama"]: "value", DATASET_OF["cm"]: "close", DATASET_OF["funding"]: "interest_1h",
}


# --------------------------------------------------------------------------------------
# 读入（全部带封存断言）
# --------------------------------------------------------------------------------------
def load_macro_panel(path: Path | str) -> pl.DataFrame:
    """导出面板 ``macro_1h.parquet``：先只扫时间戳一列，越过封存起点即拒绝；再要求时刻唯一、整点对齐。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Batch 3 开发宏面板：找不到 {path.as_posix()}（先跑 scripts/build_p29_dev_batch3_panel.py）")
    latest = pl.scan_parquet(path).select(pl.col("timestamp").max()).collect().item()
    if latest is None or latest.astimezone(UTC) >= DEV_SEALED_FROM:
        raise ValueError(f"Batch 3 开发宏面板 {path.as_posix()} 的时间戳越界或为空：max = {latest}")
    frame = pl.read_parquet(path).sort("timestamp")
    if frame.select(pl.struct("timestamp").n_unique()).item() != frame.height or not (frame["timestamp"].dt.epoch("ms") % HOUR_MS == 0).all():
        raise ValueError("Batch 3 开发宏面板的 timestamp 有重复或不是 1H UTC 整点")
    assert_before_seal(frame["timestamp"], what="Batch 3 开发宏面板")
    return frame


def decision_days(start: datetime = OOS_START, end: datetime = OOS_END) -> np.ndarray:
    """21 折开发验证窗内每天 00:00 UTC 的纪元毫秒（两端都含）。"""
    first, last = int(start.timestamp()) * 1000, int(end.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()) * 1000
    return np.arange(first, last + DAY_MS, DAY_MS, dtype=np.int64)


def daily_columns(panel: pl.DataFrame, names: tuple[str, ...], day_t_ms: np.ndarray) -> dict[str, np.ndarray]:
    """面板里每天 00:00 UTC 那一行的若干列 → 逐日序列（缺的日子 NaN）。"""
    stamps = panel["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    row_of = {int(value): k for k, value in enumerate(stamps)}
    rows = np.array([row_of.get(int(ms), -1) for ms in day_t_ms], dtype=np.int64)
    found = rows >= 0
    return {name: np.where(found, panel[name].to_numpy()[np.maximum(rows, 0)], np.nan) for name in names}


# --------------------------------------------------------------------------------------
# (a) 覆盖率与质量
# --------------------------------------------------------------------------------------
def _robust_jump_share(values: np.ndarray) -> float | None:
    diff = np.diff(values[np.isfinite(values)])
    if diff.size < 10:
        return None
    median = np.median(diff)
    mad = np.median(np.abs(diff - median)) * 1.4826
    return float((np.abs(diff - median) > JUMP_Z * max(mad, 1e-12)).mean()) if mad > 0 else 0.0


def coverage(frames: dict[str, pl.DataFrame | None]) -> dict[str, Any]:
    """逐源的覆盖率与质量：行数、时间范围、分组数、重复 / 乱序 / 非有限值、稳健 z > 10 的跳变占比；季合约另报合约数与 DTE 有效覆盖。"""
    out: dict[str, Any] = {}
    for source in SOURCES:
        frame = frames.get(source)
        landing = LANDING[DATASET_OF[source]]
        if frame is None:
            out[source] = {"dataset": landing.dataset, "available": False}
            continue
        stamp = landing.stamp
        stamps = frame[stamp]
        groups = frame[landing.label].unique().to_list()
        per_group: dict[str, Any] = {}
        for name in sorted(groups):
            part = frame.filter(pl.col(landing.label) == name).sort(stamp)
            values = part[VALUE_COLUMN[landing.dataset]].to_numpy().astype(np.float64)
            if landing.dataset in (DATASET_OF["fred"], DATASET_OF["defillama"]):
                gap = part.select(pl.col(stamp).cast(pl.Int64).diff().max()).item()  # 相邻观测相隔的天数
                gap_hours = None if gap is None else int(gap) * 24
            else:
                gap_hours = part.select(pl.col(stamp).dt.epoch("ms").diff().max() / HOUR_MS).item()
            per_group[name] = {
                "n_rows": part.height, "first": str(part[stamp].min()), "last": str(part[stamp].max()),
                "non_finite_share": float(1.0 - np.isfinite(values).mean()) if values.size else None,
                "max_gap_hours": None if gap_hours is None else int(gap_hours), "jump_share": _robust_jump_share(values) if landing.dataset != DATASET_OF["cm"] else None,
            }
        entry: dict[str, Any] = {
            "dataset": landing.dataset, "available": True, "n_rows": frame.height, "n_groups": len(groups), "groups": per_group,
            "first": str(stamps.min()), "last": str(stamps.max()), "n_duplicate_keys": frame.height - frame.unique(subset=list(landing.keys)).height,
            "n_unsorted": int((stamps.diff().dt.total_seconds() < 0).sum()) if frame.height > 1 else 0,
        }
        if source == "cm":
            contracts = sorted(groups)
            quarterly = [name for name in contracts if not name.endswith("_PERP")]
            entry.update(
                n_quarterly_contracts=len(quarterly), quarterly_contracts=quarterly, n_perp=len(contracts) - len(quarterly),
                non_finite_close_share=float(1.0 - np.isfinite(frame["close"].to_numpy()).mean()),
            )
        out[source] = entry
    return out


# --------------------------------------------------------------------------------------
# (b) 因果证明：来自导出审计（逐列最晚 available_time − t、边界抽样、join_asof 独立重算）
# --------------------------------------------------------------------------------------
def causal_summary(export_audit: Mapping[str, Any]) -> dict[str, Any]:
    causal = export_audit.get("causal") or {}
    columns = causal.get("columns") or {}
    worst = {name: entry["max_available_minus_t_ms"] for name, entry in columns.items()}
    offenders = {name: value for name, value in worst.items() if value is not None and value > 0}
    if offenders:
        raise CausalBreach(f"导出审计里这些列用到了 available_time 晚于 t 的记录：{offenders}")
    samples = causal.get("boundary_samples") or {}
    if any(not entry["passed"] for entry in samples.values()):
        raise CausalBreach(f"导出审计的边界抽样没有全部通过：{samples}")
    recheck = causal.get("asof_recheck") or {}
    if any(not entry["identical"] for entry in recheck.values()):
        raise CausalBreach(f"导出审计的 join_asof 独立重算不一致：{recheck}")
    return {
        "n_columns": len(columns), "max_available_minus_t_ms": max((v for v in worst.values() if v is not None), default=None),
        "n_columns_with_proof": sum(1 for v in worst.values() if v is not None), "boundary_samples": samples, "asof_recheck": recheck,
        "convention": "每一列在时点 t 只用 available_time ≤ t 的记录；max(available_time − t) 取全部有限小时的最大值（毫秒）",
    }


# --------------------------------------------------------------------------------------
# (c) 正交性：对 BTC 的 28 维同源表格特征与 Batch 2 市场级列的逐日 Spearman
# --------------------------------------------------------------------------------------
def btc_reference(repo_root: Path, day_t_ms: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray], int]:
    """开发面板里 BTC 的 1H 行 → 21 折窗内每天 00:00 UTC 的 28 维表格特征与 7d / 30d 前向收益（含资金费）。返回 ``(特征 [天, 28], {跨度: 收益}, 配对数)``。"""
    folder = (repo_root / "outputs/p13a_dev_panels/panel").resolve()
    btc = pl.scan_parquet(f"{folder.as_posix()}/*/*/data.parquet").filter(pl.col("symbol") == BTC).select(*PANEL_COLUMNS).collect()
    assert_before_seal(btc["timestamp"], what="开发面板 BTC 行")
    dense = build_dense(btc, PANEL_START, PANEL_END)
    hour = ((day_t_ms - int(dense.start.timestamp() * 1000)) // HOUR_MS).astype(np.int64)
    sym = np.zeros(hour.size, dtype=np.int64)
    with np.errstate(all="ignore"):
        tab = table_features(dense, sym, hour)
    close, funding = dense.close[0], dense.funding_rate[0]
    logp = np.where(np.isfinite(close) & (close > 0), np.log(np.where(close > 0, close, 1.0)), np.nan)
    cum = np.concatenate((np.zeros(1), np.cumsum(np.where(np.isfinite(funding), funding, 0.0))))  # 资金费按结算小时累计
    forward: dict[int, np.ndarray] = {}
    for span in FWD_HOURS:
        tail = hour + span
        inside = tail < dense.n_hours
        with np.errstate(invalid="ignore", divide="ignore"):
            value = np.full(hour.size, np.nan)
            value[inside] = np.exp(logp[tail[inside]] - logp[hour[inside]] + cum[tail[inside]] - cum[hour[inside]]) - 1.0
        forward[span] = np.where(inside & np.isfinite(logp[hour]), value, np.nan)
    return tab, forward, int(np.isfinite(tab[:, 0]).sum())


def orthogonality(daily: dict[str, np.ndarray], tab: np.ndarray) -> dict[str, Any]:
    """每个 Batch 3 列对 28 维同源表格特征与 Batch 2 市场级列的逐日 Spearman（两边都有限的天数 ≥ ``MIN_PAIRS``）：最大 |ρ| 与最相关的旧列。"""
    rows: list[dict[str, Any]] = []
    matrix: dict[str, list[float | None]] = {}
    for name in ("cb_btc_prem_z_168h", *(key for key in daily if key not in BATCH2_MARKET_COLUMNS and key != "cb_btc_prem_z_168h")):  # 只报 Batch 3 的列（Batch 2 市场级列作参照）
        if name not in daily:
            continue
        feature = daily[name]
        best_table: tuple[float, str, int] | None = None
        best_market: tuple[float, str, int] | None = None
        matrix[name] = []
        for j, old in enumerate(TABLE_FEATURES):
            mask = np.isfinite(feature) & np.isfinite(tab[:, j])
            rho = spearman(feature[mask], tab[mask, j]) if int(mask.sum()) >= MIN_PAIRS else None
            matrix[name].append(rho)
            if rho is not None and (best_table is None or abs(rho) > abs(best_table[0])):
                best_table = (rho, old, int(mask.sum()))
        for other in BATCH2_MARKET_COLUMNS:
            if other == name or other not in daily:
                continue
            mask = np.isfinite(feature) & np.isfinite(daily[other])
            rho = spearman(feature[mask], daily[other][mask]) if int(mask.sum()) >= MIN_PAIRS else None
            if rho is not None and (best_market is None or abs(rho) > abs(best_market[0])):
                best_market = (rho, other, int(mask.sum()))
        rows.append({
            "column": name, "n_days": int(np.isfinite(feature).sum()),
            "max_abs_rho_vs_28": None if best_table is None else abs(best_table[0]), "most_correlated_28": None if best_table is None else best_table[1], "rho_28": None if best_table is None else best_table[0],
            "max_abs_rho_vs_batch2": None if best_market is None else abs(best_market[0]), "most_correlated_batch2": None if best_market is None else best_market[1], "rho_batch2": None if best_market is None else best_market[0],
        })
    return {"rows": rows, "matrix": matrix, "columns_28": list(TABLE_FEATURES), "batch2_columns": list(BATCH2_MARKET_COLUMNS), "min_pairs": MIN_PAIRS}


# --------------------------------------------------------------------------------------
# (d) Regime 三分位体检（全窗三分位，只描述）
# --------------------------------------------------------------------------------------
def tercile_check(daily: dict[str, np.ndarray], forward: dict[int, np.ndarray], strategies: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in TERCILE_COLUMNS:
        feature = daily[name]
        targets: dict[str, dict[str, np.ndarray]] = {f"btc_fwd_{span // 24}d": {span: forward[span]} for span in FWD_HOURS}
        targets.update(strategies)
        entry: dict[str, Any] = {"column": name, "n_days": int(np.isfinite(feature).sum()), "spearman": {}, "terciles": {}}
        for code, units in targets.items():
            entry["spearman"][code] = _median([spearman(feature, series) for series in units.values()])
            entry["terciles"][code] = conditional_terciles(feature, units)
        rows.append(entry)
    return {"columns": rows, "targets": [*(f"btc_fwd_{span // 24}d" for span in FWD_HOURS), *strategies], "strategies": list(strategies)}


def _median(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return float(np.median(finite)) if finite else None


def load_cell_strategy(folder: Path) -> dict[str, Any]:
    """一个零重训格的基准档日收益（逐集成组）。格的汇总没有 ``seeds / runs`` 块：读入闸门改为汇总自带的 ``window``（必须是 21 折开发窗
    ``2021-03-01 ~ 2026-05-31``）、非冒烟、基准档 ``0.0800%``；日期严格递增且不越出开发窗。任何一项对不上直接报错。"""
    snapshot, summary_path = folder / "config_snapshot.yaml", folder / "summary.json"
    if not snapshot.exists() or not summary_path.exists():
        raise FileNotFoundError(f"{folder.as_posix()} 缺少 config_snapshot.yaml 或 summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    window = summary.get("window") or {}
    facts = {"n_folds": str(window.get("n_folds", "")), "start": str(window.get("start", ""))[:10], "end": str(window.get("end", ""))[:10]}
    if summary.get("smoke") or facts != {"n_folds": "21", "start": "2021-03-01", "end": "2026-05-31"}:
        raise ValueError(f"{folder.name} 的汇总不是 21 折开发窗的正式格（{facts}；smoke={summary.get('smoke')}）")
    if str((summary.get("cost") or {}).get("base_tag")) != "0.0800%":
        raise ValueError(f"{folder.name} 的基准成本档不是 0.0800%")
    groups = summary.get("groups") or {}
    series: dict[str, np.ndarray] = {}
    dates: list[str] | None = None
    for unit, block in groups.items():
        level = (block.get("levels") or {}).get("0.0800%")
        if not level:
            raise ValueError(f"{folder.name}/{unit} 的汇总里没有基准档 0.0800% 的明细")
        days = [str(day)[:10] for day in level.get("daily_dates") or []]
        values = np.asarray(level.get("daily_returns") or [], dtype=float)
        if values.ndim != 1 or values.size < 2 or len(days) != values.size:
            raise ValueError(f"{folder.name}/{unit} 的基准档日收益与日期长度不一致")
        if any(later <= earlier for earlier, later in zip(days[:-1], days[1:], strict=True)) or days[0] < "2021-03-01" or days[-1] > "2026-05-31":
            raise ValueError(f"{folder.name}/{unit} 的基准档日期不是严格递增或越出 21 折开发窗")
        if dates is not None and dates != days:
            raise ValueError(f"{folder.name} 的各集成组日期轴不一致")
        dates, series[unit] = days, values
    return {"run_id": folder.name, "units": list(groups), "dates": dates or [], "series": series}


def load_strategies(repo_root: Path, day_t_ms: np.ndarray, log: Callable[[str], None] = print) -> dict[str, dict[str, np.ndarray]]:
    """四条既有策略的基准档日收益对齐到决策日（训练场走 :func:`src.data_ext.batch2_stats.load_dev_strategy` 的读入闸门，零重训格走
    :func:`load_cell_strategy`）。"""
    out: dict[str, dict[str, np.ndarray]] = {}
    for code, sub, run_id in STRATEGIES:
        folder = repo_root / "reports/indep_ai" / sub if sub else repo_root / "reports/indep_ai"
        out[code] = strategy_daily(load_cell_strategy(folder / run_id) if sub else load_dev_strategy(run_id, folder), day_t_ms)
        log(f"[audit] 策略 {code} = {run_id}：{len(out[code])} 个集成组")
    return out


# --------------------------------------------------------------------------------------
# 总装与渲染
# --------------------------------------------------------------------------------------
def build_audit_report(
    repo_root: Path | str, data_ext_root: Path | str, *, gate_1: str = "unknown", gate_1_note: str = "", log: Callable[[str], None] = print,
) -> dict[str, Any]:
    repo, root = Path(repo_root), batch3_root(data_ext_root)
    panel_dir = repo / PANEL_REL
    export = json.loads((panel_dir / EXPORT_AUDIT).read_text(encoding="utf-8"))
    panel = load_macro_panel(panel_dir / PANEL_FILE)
    frames: dict[str, pl.DataFrame | None] = {}
    for item in export["publication_check"]:
        frames[item["source"]] = load_batch3(root, item["dataset"]) if not item["degraded"] else None
    day_t_ms = decision_days()
    names = tuple(name for name in TERCILE_COLUMNS if name in panel.columns)
    daily = daily_columns(panel, (*names, *BATCH2_MARKET_COLUMNS, "cb_btc_prem_z_168h", *tuple(name for name in panel.columns if name not in names and name not in BATCH2_MARKET_COLUMNS and name != "timestamp")), day_t_ms)
    tab, forward, n_pairs = btc_reference(repo, day_t_ms)
    strategies = load_strategies(repo, day_t_ms, log)
    data = {
        "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": {"start": PANEL_START.isoformat(), "end": PANEL_END.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "decision_clock": "每天 00:00 UTC，21 折开发验证窗 2021-03-01 ~ 2026-05-31", "n_days": int(day_t_ms.size),
        "seal_assertions": "全部读入（Batch 3 四源正式版本、导出面板、开发面板 BTC 行、四条策略汇总）都断言不越 2026-06-01；策略汇总读前经配置快照认定 21 折开发窗",
        "publication_check": export["publication_check"], "degraded": export.get("degraded") or [],
        "panel": {"file": f"{PANEL_REL}/{PANEL_FILE}", "n_rows": panel.height, "columns": list(panel.columns), "identity": export.get("identity"), "coverage": export.get("coverage")},
        "coverage_sources": coverage(frames),
        "causal": causal_summary(export), "orthogonality": orthogonality(daily, tab), "n_pairs_btc_reference": n_pairs,
        "terciles": tercile_check(daily, forward, strategies),
        "strategy_runs": [{"code": code, "run_id": run_id, "folder": f"reports/indep_ai/{sub}" if sub else "reports/indep_ai"} for code, sub, run_id in STRATEGIES],
    }
    return {"data": data, "markdown": render(data)}


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return "—" if not math.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list[Any]], digits: int = 3) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(":" + "-" * 3 for _ in header) + " |"]
    lines += ["| " + " | ".join(_fmt(cell, digits) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _tier_cell(block: dict[str, Any]) -> str:
    terciles = block.get("terciles") or {}
    parts = [f"{TIER_LABELS[tier]} {_fmt((terciles.get(tier) or {}).get('mean_bps'), 2)}" for tier in TIERS if tier in terciles]
    return " / ".join(parts) if parts else "—"


TIERS = ("low", "mid", "high")


def render(data: dict[str, Any]) -> str:
    cov = data["coverage_sources"]
    causal, orth, terc = data["causal"], data["orthogonality"], data["terciles"]
    lines = [f"# {STAGE}", "", f"> Gate 1：{data['gate_1']}" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else ""), "",
             f"> 决策时钟：{data['decision_clock']}；面板 `{data['panel']['file']}`（{data['panel']['n_rows']:,} 行 × {len(data['panel']['columns'])} 列）。只读体检、不构成任何特征或模型的提名。", ""]
    lines += ["## (a) 覆盖率与质量", "", _table(
        ["源", "数据集", "可得", "行数", "分组数", "最早", "最晚", "重复键", "乱序"],
        [[s, cov[s]["dataset"], cov[s].get("available", False), cov[s].get("n_rows"), cov[s].get("n_groups"), cov[s].get("first", "—"), cov[s].get("last", "—"), cov[s].get("n_duplicate_keys"), cov[s].get("n_unsorted")] for s in SOURCES],
    ), ""]
    cm = cov.get("cm") or {}
    if cm.get("available"):
        lines += [f"COIN-M：季度交割合约 {cm['n_quarterly_contracts']} 个、永续 {cm['n_perp']} 个；收盘非有限值占比 {_fmt(cm['non_finite_close_share'], 4)}。", ""]
    lines += ["## (b) 因果证明", "",
              f"- 逐列 `max(available_time − t)` 的最大值：{causal['max_available_minus_t_ms']} 毫秒（{causal['n_columns_with_proof']} / {causal['n_columns']} 列有证明；要求 ≤ 0）。",
              "- as-of 水平列的边界抽样（记录的 `available_time` 前一小时不得用到它、当小时必须用到它）：" + "；".join(
                  f"`{name}` {entry['n_checked']} 条 {'通过' if entry['passed'] else '未通过'}" for name, entry in causal["boundary_samples"].items()) + "。",
              "- `join_asof` 独立重算：" + "；".join(f"`{name}` 最大绝对差 {entry['max_abs_diff']:g}" for name, entry in causal["asof_recheck"].items()) + "。", ""]
    lines += ["## (c) 正交性（逐日 Spearman，21 折窗）", "", _table(
        ["列", "天数", "对 28 维 max abs rho", "最相关的旧特征", "对 Batch 2 市场级 max abs rho", "最相关的 Batch 2 列"],
        [[row["column"], row["n_days"], row["max_abs_rho_vs_28"], row["most_correlated_28"], row["max_abs_rho_vs_batch2"], row["most_correlated_batch2"]] for row in orth["rows"]],
    ), "", f"配对不足 {orth['min_pairs']} 天的列不计算。Batch 3 的派生列都是市场级（同一时点对全部币种相同），不做截面 Rank IC。", ""]
    lines += ["## (d) Regime 三分位体检（全窗三分位，只描述）", "", _table(
        ["列", "天数"] + [f"{target} 低 / 中 / 高（bps）" for target in terc["targets"]],
        [[row["column"], row["n_days"], *[_tier_cell(row["terciles"][target]) for target in terc["targets"]]] for row in terc["columns"]],
    ), "", "各档数字是该档日收益的日均（bps，跨集成组中位）；三分位边界取全窗样本的 1/3 与 2/3，只作描述、不是可交易的切分。", ""]
    lines += ["## 策略来源", "", _table(["代号", "run_id", "目录"], [[item["code"], item["run_id"], item["folder"]] for item in data["strategy_runs"]]), "",
              "## 封存与读入闸门", "", data["seal_assertions"], ""]
    return "\n".join(lines)
