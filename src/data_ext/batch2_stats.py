"""【数据扩展底座 · Batch 2 审计 · 统计与报告】21 折开发窗的截面 Rank IC、正交性、Regime 分位统计与 ``batch2_audit.{md,json}`` 的渲染
（docs/PHASE22A_REGISTER.md 第 5.5 ~ 5.8 节与第 6 节）。

只描述、不筛参、不训练、不提名：每个候选特征只报登记里写明的统计量（均值 / ICIR / 逐日与 Newey-West t / 三时代 / 近 10 折 / 条件三分位），
不设任何通过线。策略基准档日收益的读入有闸门：先读 ``config_snapshot.yaml`` 认定 21 折开发窗，认定了才打开 ``summary.json``，
打开后断言基准档与全部日期都落在开发窗内；认定不了的汇总一个字节都不打开。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from .batch2 import DATASET_OF, DEV_END, DEV_SEALED_FROM, DEV_START, SOURCES, SPECS
from .batch2_audit import (
    ALL_FEATURES, COIN_FEATURES, ERAS, MARKET_FEATURES, AuditInputs, build_audit_inputs, spearman,
)
from .batch2_reference import N_FOLDS, OOS_END, OOS_START, TABLE_FEATURES, fold_bounds

UTC = timezone.utc
AI_DIR = "reports/indep_ai"
OUT_DIR = "reports/data_ext"
REPORT = "batch2_audit"
BASE_TAG = "0.0800%"  # 入库汇总里带逐日收益序列的基准成本档（fee_one_way = 0.0008）
STRATEGIES: tuple[tuple[str, str], ...] = (  # (代号, run_id)：前两条来自任务书第 3 节，后两条来自执行指令 Step 3 (d)
    ("G3F3-db06", "p21_g03_f03_db06"), ("T2-db06", "p20_t2_db06"), ("T2", "p20_t2_c2_f06"), ("C0-seq", "p16_c0_seq"),
)
DEV_FACTS: dict[str, str] = {"n_folds": str(N_FOLDS), "oos_start": OOS_START.date().isoformat(), "oos_end": OOS_END.date().isoformat(),
                             "data_end": DEV_END.date().isoformat(), "sealed_from": DEV_SEALED_FROM.date().isoformat()}
MIN_CS_MEMBERS = 5  # Rank IC 的最少截面成员数（登记第 5.7 节）
NW_LAG = 7  # Newey-West 的滞后天数（Bartlett 权重）
MIN_PAIRS = 30  # 秩相关的最少配对数
PERIODS_PER_YEAR = 365.0
STAGE = "Phase 22-A · data_ext Batch 2 免费正交数据源审计（只读开发窗 2020-01-01 ~ 2026-05-31 23:00 UTC）"
SOURCE_OF: dict[str, str] = {name: source for source in SOURCES for name in SPECS[source].candidates}


# --------------------------------------------------------------------------------------
# 策略基准档日收益的读入闸门
# --------------------------------------------------------------------------------------
def _snapshot_facts(config: dict[str, Any]) -> dict[str, str]:
    data, folds = config.get("data") or {}, config.get("folds") or {}
    return {
        "n_folds": str(folds.get("n_folds", "")), "oos_start": str(folds.get("oos_start", ""))[:10], "oos_end": str(folds.get("oos_end", ""))[:10],
        "data_end": str(data.get("end", ""))[:10], "sealed_from": str(data.get("sealed_from", ""))[:10],
    }


def load_dev_strategy(run_id: str, ai_dir: str | Path) -> dict[str, Any]:
    """一场入库运行的基准档日收益（逐集成组）。读入闸门见模块说明；任何一项对不上直接报错（不静默跳过）。"""
    folder = Path(ai_dir) / run_id
    snapshot, summary_path = folder / "config_snapshot.yaml", folder / "summary.json"
    if not snapshot.exists() or not summary_path.exists():
        raise FileNotFoundError(f"{folder.as_posix()} 缺少 config_snapshot.yaml 或 summary.json")
    facts = _snapshot_facts((yaml.safe_load(snapshot.read_text(encoding="utf-8")) or {}).get("config") or {})
    if facts != DEV_FACTS:
        raise ValueError(f"{run_id} 的配置快照不是 21 折开发窗（{facts}）；summary.json 未打开")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))  # 快照认定之后才打开
    if summary.get("smoke"):
        raise ValueError(f"{run_id} 的汇总来自冒烟测试（合成数据）")
    if str((summary.get("cost") or {}).get("base_tag")) != BASE_TAG:
        raise ValueError(f"{run_id} 的基准成本档不是 {BASE_TAG}")
    window = summary.get("window") or {}
    seen = {
        "n_folds": str(window.get("n_folds", "")), "oos_start": str(window.get("oos_start", ""))[:10], "oos_end": str(window.get("oos_end", ""))[:10],
        "data_end": str(window.get("panel_end", ""))[:10], "sealed_from": DEV_FACTS["sealed_from"],
    }
    if seen != DEV_FACTS:
        raise ValueError(f"{run_id} 的配置快照认定了开发窗，但入库汇总的窗口是 {seen}")
    units = [str(unit) for unit in summary.get("seeds") or []]
    if not units or len(set(units)) != len(units):
        raise ValueError(f"{run_id} 的集成组为空或有重复")
    series: dict[str, np.ndarray] = {}
    dates: list[str] | None = None
    for unit in units:
        level = ((summary.get("runs") or {}).get(unit) or {}).get("levels", {}).get(BASE_TAG)
        if not level:
            raise ValueError(f"{run_id}/{unit} 的入库汇总里没有基准档 {BASE_TAG} 的明细")
        days = [str(day)[:10] for day in level.get("daily_dates") or []]
        values = np.asarray(level.get("daily_returns") or [], dtype=float)
        if values.ndim != 1 or values.size < 2 or len(days) != values.size:
            raise ValueError(f"{run_id}/{unit} 的基准档日收益与日期长度不一致，或不足 2 天")
        if any(later <= earlier for earlier, later in zip(days[:-1], days[1:], strict=True)):
            raise ValueError(f"{run_id}/{unit} 的基准档日期不是严格递增")
        if days[0] < DEV_FACTS["oos_start"] or days[-1] > DEV_FACTS["oos_end"]:
            raise ValueError(f"{run_id}/{unit} 的基准档日收益越出 21 折开发窗（{days[0]} ~ {days[-1]}；{DEV_FACTS['sealed_from']} 起封存）")
        if dates is not None and dates != days:
            raise ValueError(f"{run_id} 的各集成组日期轴不一致")
        dates, series[unit] = days, values
    return {"run_id": run_id, "units": units, "dates": dates or [], "series": series}


def strategy_daily(strategy: dict[str, Any], day_t_ms: np.ndarray) -> dict[str, np.ndarray]:
    """把逐集成组的日收益对齐到决策日（D 日的收益覆盖 ``[D 00:00, D + 1 00:00)``，与 ``t = D 00:00`` 的特征配对）；缺日记 NaN。"""
    index = {day: k for k, day in enumerate(strategy["dates"])}
    keys = [datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d") for ms in day_t_ms]
    return {unit: np.array([values[index[day]] if day in index else np.nan for day in keys]) for unit, values in strategy["series"].items()}


# --------------------------------------------------------------------------------------
# 截面 Rank IC 与正交性
# --------------------------------------------------------------------------------------
def newey_west_t(values: np.ndarray, lag: int = NW_LAG) -> float | None:
    """均值的 Newey-West t 统计量（Bartlett 权重 ``1 − l / (lag + 1)``，截尾到非负）。"""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return None
    centred = x - x.mean()
    long_run = float((centred * centred).sum()) / n
    for shift in range(1, lag + 1):
        long_run += 2.0 * (1.0 - shift / (lag + 1)) * float((centred[shift:] * centred[:-shift]).sum()) / n
    return float(x.mean() / math.sqrt(long_run / n)) if long_run > 0 else None


def daily_rank_ic(feature: np.ndarray, y_residual: np.ndarray, eligible: np.ndarray, row_day: np.ndarray, n_days: int) -> np.ndarray:
    """每个决策日的截面 Spearman(feature, y_res)（成员 = 入窗资格成立且特征与标签都有限的样本；不足 ``MIN_CS_MEMBERS`` 记 NaN）。"""
    out = np.full(n_days, np.nan)
    if row_day.size == 0:
        return out
    edges = np.flatnonzero(np.diff(row_day)) + 1
    for start, stop in zip(np.concatenate(([0], edges)), np.concatenate((edges, [row_day.size])), strict=True):
        block_f, block_y = feature[start:stop], y_residual[start:stop]
        mask = eligible[start:stop] & np.isfinite(block_f) & np.isfinite(block_y)
        if int(mask.sum()) >= MIN_CS_MEMBERS:
            out[row_day[start]] = spearman(block_f[mask], block_y[mask])
    return out


def _mean_block(values: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    part = values[mask & np.isfinite(values)]
    if part.size == 0:
        return {"n_days": 0, "mean": None, "icir": None}
    std = float(part.std(ddof=1)) if part.size >= 2 else 0.0
    return {"n_days": int(part.size), "mean": float(part.mean()), "icir": float(part.mean()) / std if std > 0 else None}


def ic_summary(ic: np.ndarray, day_fold: np.ndarray, day_era: np.ndarray) -> dict[str, Any]:
    """一个候选特征的 IC 汇总：全期均值 / 标准差 / ICIR / 逐日 t / Newey-West t / IC > 0 占比、三时代、逐折均值与近 10 折均值。"""
    base = _mean_block(ic, np.ones(ic.size, dtype=bool))
    if not base["n_days"]:
        return base
    values = ic[np.isfinite(ic)]
    eras = [{**_mean_block(ic, day_era == k), "label": label} for k, (label, _, _) in enumerate(ERAS)]
    per_fold = [{"fold": k, **_mean_block(ic, day_fold == k)} for k in range(N_FOLDS)]
    recent = [entry["mean"] for entry in per_fold[N_FOLDS - 10:] if entry["mean"] is not None]
    return {
        **base, "std": float(values.std(ddof=1)) if values.size >= 2 else None,
        "t_iid": base["icir"] * math.sqrt(values.size) if base["icir"] is not None else None,
        "t_newey_west": newey_west_t(values), "positive_share": float((values > 0).mean()), "eras": eras, "per_fold": per_fold,
        "recent_10_fold_mean": float(np.mean(recent)) if recent else None,
    }


def orthogonality(inputs: AuditInputs) -> dict[str, Any]:
    """(c) 正交性：每个候选特征对 28 维同源表格特征的 Spearman（入窗资格成立、两边都有限的样本对），报 ``max |ρ|``、最相关的旧特征与配对数；
    16 × 28 的完整矩阵一并返回。不设阈值。"""
    samples, eligible = inputs.samples, inputs.samples.eligible
    candidates = {name: inputs.coin[:, k] for k, name in enumerate(COIN_FEATURES)}
    candidates.update({name: inputs.market[inputs.row_day, k] for k, name in enumerate(MARKET_FEATURES)})
    matrix = np.full((len(ALL_FEATURES), len(TABLE_FEATURES)), np.nan)
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(ALL_FEATURES):
        feature = candidates[name]
        best: tuple[float, str, int] | None = None
        for j, old in enumerate(TABLE_FEATURES):
            mask = eligible & np.isfinite(feature) & np.isfinite(samples.tab[:, j])
            if int(mask.sum()) < MIN_PAIRS:
                continue
            rho = spearman(feature[mask], samples.tab[mask, j])
            if rho is None:
                continue
            matrix[i, j] = rho
            if best is None or abs(rho) > abs(best[0]):
                best = (rho, old, int(mask.sum()))
        rows.append({
            "feature": name, "source": SOURCE_OF[name], "dataset": DATASET_OF[SOURCE_OF[name]], "n_rows": int((eligible & np.isfinite(feature)).sum()),
            "max_abs_rho": abs(best[0]) if best else None, "most_correlated": best[1] if best else None, "rho": best[0] if best else None,
            "n_pairs_at_max": best[2] if best else None,
        })
    return {"rows": rows, "matrix": matrix.tolist(), "columns": list(TABLE_FEATURES), "features": list(ALL_FEATURES), "min_pairs": MIN_PAIRS}

# --------------------------------------------------------------------------------------
# Regime 分位统计
# --------------------------------------------------------------------------------------
def _median(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return float(np.median(finite)) if finite else None


def _slice_stats(values: np.ndarray) -> dict[str, Any]:
    """一段日收益的描述：天数、日均收益（bps）、日胜率、年化夏普（× √365）、累计收益、最大回撤。"""
    n = values.size
    if n == 0:
        return {"n_days": 0, "mean_bps": None, "hit_rate": None, "sharpe": None, "cumulative": None, "max_drawdown": None}
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n >= 2 else 0.0
    equity = np.concatenate(([1.0], np.cumprod(1.0 + values)))
    return {
        "n_days": n, "mean_bps": mean * 1e4, "hit_rate": float((values > 0).mean()),
        "sharpe": mean / std * math.sqrt(PERIODS_PER_YEAR) if std > 0 else None,
        "cumulative": float(equity[-1] - 1.0), "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1.0).min()),
    }


TIERS: tuple[str, ...] = ("low", "mid", "high")
TIER_LABELS: dict[str, str] = {"low": "低", "mid": "中", "high": "高"}
STAT_KEYS: tuple[str, ...] = ("n_days", "mean_bps", "hit_rate", "sharpe", "cumulative", "max_drawdown")


def conditional_terciles(feature: np.ndarray, returns: dict[str, np.ndarray]) -> dict[str, Any]:
    """条件三分位（分位边界取全窗样本的 1/3 与 2/3，只作描述、不是可交易的切分）：逐集成组算每档统计，再取各组中位。

    常数特征（分位边界切不开）不切；某个集成组的有效样本不足 ``3 × MIN_PAIRS`` 天时跳过；没有任何组可算时 ``terciles`` 为空。"""
    finite = np.isfinite(feature)
    empty: dict[str, Any] = {"n_days": int(finite.sum()), "n_groups": 0, "per_group": {}, "terciles": {}}
    if not finite.any() or np.ptp(feature[finite]) == 0.0:
        return empty
    per_group: dict[str, dict[str, dict[str, Any]]] = {}
    for unit, values in returns.items():
        mask = finite & np.isfinite(values)
        picked = values[mask][np.argsort(feature[mask], kind="mergesort")]
        if picked.size < 3 * MIN_PAIRS:
            continue
        low, high = picked.size // 3, picked.size - picked.size // 3
        per_group[unit] = {"low": _slice_stats(picked[:low]), "mid": _slice_stats(picked[low:high]), "high": _slice_stats(picked[high:])}
    out: dict[str, Any] = {"n_days": int(finite.sum()), "n_groups": len(per_group), "per_group": per_group, "terciles": {}}
    for tier in TIERS if per_group else ():
        out["terciles"][tier] = {
            key: _median([per_group[unit][tier][key] for unit in per_group]) for key in STAT_KEYS
        }
    return out


def regime_stats(inputs: AuditInputs, aligned: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """(d-市场级) 每个市场级候选特征对两个前向市场量与四条策略基准档日收益的 Spearman，以及对每条策略的条件三分位统计。"""
    targets: dict[str, np.ndarray] = {"future_cs_dispersion": inputs.dispersion, "future_btc_vol": inputs.btc_forward_vol}
    rows: list[dict[str, Any]] = []
    for k, name in enumerate(MARKET_FEATURES):
        feature = inputs.market[:, k]
        correlations = {key: spearman(feature, series) for key, series in targets.items()}
        correlations.update({code: _median([spearman(feature, series) for series in units.values()]) for code, units in aligned.items()})
        rows.append({
            "feature": name, "source": SOURCE_OF[name], "n_days": int(np.isfinite(feature).sum()), "spearman": correlations,
            "terciles": {code: conditional_terciles(feature, units) for code, units in aligned.items()},
        })
    return {"targets": list(targets), "features": rows, "strategies": [code for code in aligned]}


# --------------------------------------------------------------------------------------
# 总装
# --------------------------------------------------------------------------------------
STOP_LABELS = {"seal_assertions": "封存断言", "causal_assertions": "因果对齐全局断言", "locked_and_indep_ai_untouched": "锁定区与 `src/indep_ai/` 零改动"}


def _plain(value: Any) -> Any:
    """numpy / datetime / Path / NaN → 可直接进 JSON 的原生对象（NaN 与无穷记 None）。"""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_audit_report(
    root: str | Path, data_ext_root: str | Path | None = None, *, gate_1: str = "unknown", gate_1_note: str = "", log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """只读总装审计报告：取数与对齐（:mod:`src.data_ext.batch2_audit`）→ 正交性 / Rank IC / Regime → ``{"data": …, "markdown": …}``。"""
    root = Path(root)
    inputs = build_audit_inputs(root, data_ext_root, log=log)
    samples = inputs.samples
    aligned: dict[str, dict[str, np.ndarray]] = {}
    landed: list[dict[str, Any]] = []
    for code, run_id in STRATEGIES:
        strategy = load_dev_strategy(run_id, root / AI_DIR)
        aligned[code] = strategy_daily(strategy, inputs.day_t_ms)
        landed.append({
            "code": code, "run_id": run_id, "units": strategy["units"], "n_days": len(strategy["dates"]),
            "first": strategy["dates"][0] if strategy["dates"] else None, "last": strategy["dates"][-1] if strategy["dates"] else None,
        })
    log("[stats] 正交性 …")
    ortho = orthogonality(inputs)
    # 最相关的旧特征自身的截面 Rank IC（全期均值）：读第 4 节时对照「候选比它最像的旧特征多说了什么」
    base_ic = {
        name: ic_summary(daily_rank_ic(samples.tab[:, j], samples.y_residual, samples.eligible, inputs.row_day, inputs.n_days), inputs.day_fold, inputs.day_era)["mean"]
        for j, name in enumerate(TABLE_FEATURES) if name in {row["most_correlated"] for row in ortho["rows"]}
    }
    for row in ortho["rows"]:
        row["most_correlated_ic"] = base_ic.get(row["most_correlated"]) if row["most_correlated"] else None
    log("[stats] 截面 Rank IC …")
    ranking = {
        name: {"feature": name, **ic_summary(daily_rank_ic(inputs.coin[:, k], samples.y_residual, samples.eligible, inputs.row_day, inputs.n_days), inputs.day_fold, inputs.day_era)}
        for k, name in enumerate(COIN_FEATURES)
    }
    log("[stats] Regime 分位 …")
    regime = regime_stats(inputs, aligned)
    members = np.bincount(inputs.row_day[samples.eligible & np.isfinite(samples.y_residual)], minlength=inputs.n_days)[:-1]  # 最后一个决策日没有前向 24H 标签
    data = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "stage": STAGE,
        "window_kind": "历史研究对照窗（21 折开发验证窗 2021-03-01 ~ 2026-05-31，按 AGENTS.md 第 6 节属于开发与内部验证池）",
        "sealed": True, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": inputs.window,
        "decision_clock": "每天 00:00 UTC（主回测 trading.decision_hours = 24）", "n_days": inputs.n_days, "n_rows": samples.n,
        "n_eligible_rows": int(samples.eligible.sum()), "n_rows_with_label": int((samples.eligible & np.isfinite(samples.y_residual)).sum()),
        "members_per_day": {"min": int(members.min()), "median": float(np.median(members)), "max": int(members.max()), "n_days_without_label": int((members == 0).sum())},
        "features": {"per_symbol": list(COIN_FEATURES), "market": list(MARKET_FEATURES), "base": list(TABLE_FEATURES)},
        "ingest": inputs.ingest, "coverage": inputs.coverage, "causal": inputs.causal, "orthogonality": ortho,
        "rank_ic": {"features": list(COIN_FEATURES), "min_members": MIN_CS_MEMBERS, "newey_west_lag_days": NW_LAG, "eras": [label for label, _, _ in ERAS],
                    "by_feature": ranking},
        "regime": regime, "strategies": landed,
        "stop_conditions": {
            "seal_assertions": "通过：开发面板、Batch 2 四类源与策略汇总的全部读入都断言不越 2026-06-01 00:00 UTC",
            "causal_assertions": "通过：全部决策时点上各源 as-of 记录的 available_time 都不晚于决策时点（见「因果对齐证明」的全局核对）",
            "locked_and_indep_ai_untouched": "本轮 src/indep_ai/ 与锁定区零改动；参照由 src/data_ext/batch2_reference.py 逐位复刻、测试对照原实现",
        },
    }
    return {"data": _plain(data), "markdown": _render(_plain(data))}

# --------------------------------------------------------------------------------------
# Markdown 渲染（数字全部由数据插值；表格单元格里的竖线一律替换掉）
# --------------------------------------------------------------------------------------
def _cell(value: Any) -> str:
    return "—" if value is None else str(value).replace("|", "/").replace("\n", " ")


def _num(value: Any, digits: int = 4, scale: float = 1.0, suffix: str = "") -> str:
    if value is None:
        return "—"
    number = float(value) * scale
    return f"{0.0 if number == 0 else number:.{digits}f}{suffix}"  # 不打印 -0.0


def _count(value: Any) -> str:
    """整数（或整数的中位数）带千分位；其余保留 1 位小数。"""
    if value is None:
        return "—"
    number = float(value)
    return f"{int(number):,}" if number.is_integer() else f"{number:.1f}"


def _moment(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M UTC")


def _top_jumps(series: dict[str, Any], n: int = 2) -> str:
    """稳健 z 最大的 ``n`` 个跳变：时刻（合约）z。"""
    return "、".join(f"{o['time']}" + (f"（{o['symbol']}）" if o.get("symbol") else "") + f" z = {o['z']:.0f}" for o in (series.get("top_outliers") or [])[:n]) or "—"


def _units(entry: dict[str, Any]) -> str:
    """采集单元 ok / missing / failed（源 1 另带 .CHECKSUM 核对数）。"""
    if not entry:
        return "—"
    out = f"{entry.get('n_ok', '—')} / {entry.get('n_missing', '—')} / {entry.get('n_failed', '—')}"
    return out + (f"（.CHECKSUM 核对 {entry['n_checksum_verified']:,}）" if entry.get("n_checksum_verified") is not None else "")


def _pct(value: Any, digits: int = 1) -> str:
    return "—" if value is None else f"{float(value) * 100:.{digits}f}%"


def _mib(value: Any) -> str:
    return "—" if value is None else f"{float(value) / 1024 ** 2:.1f} MiB"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    """GFM 表：表头、分隔行（每列 ``---``）与数据行；单元格里的竖线已由 :func:`_cell` 替换掉。"""
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _source_status(data: dict[str, Any], source: str) -> dict[str, Any]:
    return (data.get("ingest") or {}).get("sources", {}).get(source, {})


def _render_coverage(data: dict[str, Any]) -> str:
    coverage, parts = data["coverage"], []
    premium, cross = coverage["premium"], coverage["premium"].get("panel_crosscheck") or {}
    ingest = data["ingest"].get("sources", {})
    premium_source = ingest.get("premium", {})
    parts.append(
        "### 1.1 逐源覆盖率与质量\n\n"
        + _table(
            ["源 / 标的", "采集状态", "采集单元 ok / missing / failed", "预期窗口（UTC）", "实际起止", "行数", "覆盖率", "最大连续缺口", "异常值比例", "原始快照", "Parquet"],
            [
                ["源 1 溢价指数（全网格）", premium_source.get("status"), _units(premium_source), f"{DEV_START:%Y-%m-%d} ~ {DEV_END:%Y-%m-%d %H:%M}", f"{premium['landing']['first']} ~ {premium['landing']['last']}",
                 _count(premium["landing"]["n_rows"]), _pct(cross.get("coverage")), f"{premium['grid']['max_gap_hours']:,} 小时（{premium['grid'].get('max_gap_symbol') or '—'}）",
                 _pct(premium["grid"]["outlier_ratio"], 3), _mib(premium_source.get("raw_bytes")), _mib(premium_source.get("parquet_bytes"))],
                *[
                    [f"源 2 Coinbase {product}", ingest.get("coinbase", {}).get("status"), _units(ingest.get("coinbase", {})) if product == "BTC-USD" else "同上",
                     f"{SPECS['coinbase'].start:%Y-%m-%d %H:%M} ~ {SPECS['coinbase'].end:%Y-%m-%d %H:%M}",
                     f"{coverage[f'coinbase_{product}']['first']} ~ {coverage[f'coinbase_{product}']['last']}", _count(coverage[f"coinbase_{product}"]["n_rows"]),
                     _pct(coverage[f"coinbase_{product}"]["coverage"]), f"{coverage[f'coinbase_{product}']['max_gap_hours']} 小时",
                     _pct(coverage[f"coinbase_{product}"]["outlier_ratio"], 3), _mib(ingest.get("coinbase", {}).get("raw_bytes")) if product == "BTC-USD" else "同上",
                     _mib(ingest.get("coinbase", {}).get("parquet_bytes")) if product == "BTC-USD" else "同上"]
                    for product in ("BTC-USD", "ETH-USD")
                ],
                ["源 3 DefiLlama 稳定币", ingest.get("defillama", {}).get("status"), _units(ingest.get("defillama", {})), f"{DEV_START:%Y-%m-%d} ~ 2026-05-31",
                 f"{coverage['defillama']['first']} ~ {coverage['defillama']['last']}", _count(coverage["defillama"]["n_rows"]), _pct(coverage["defillama"]["coverage"]),
                 f"{coverage['defillama']['max_gap_days']} 天", _pct(coverage["defillama"]["outlier_ratio"], 3), _mib(ingest.get("defillama", {}).get("raw_bytes")),
                 _mib(ingest.get("defillama", {}).get("parquet_bytes"))],
                *[
                    [f"源 4 Deribit DVOL {currency}", ingest.get("deribit", {}).get("status"), _units(ingest.get("deribit", {})) if currency == "BTC" else "同上",
                     f"{SPECS['deribit'].start:%Y-%m-%d %H:%M} ~ {SPECS['deribit'].end:%Y-%m-%d %H:%M}",
                     f"{coverage[f'deribit_{currency}']['first']} ~ {coverage[f'deribit_{currency}']['last']}", _count(coverage[f"deribit_{currency}"]["n_rows"]),
                     _pct(coverage[f"deribit_{currency}"]["coverage"]), f"{coverage[f'deribit_{currency}']['max_gap_hours']} 小时",
                     _pct(coverage[f"deribit_{currency}"]["outlier_ratio"], 3), "—" if currency == "BTC" else "同上",
                     _mib(ingest.get("deribit", {}).get("parquet_bytes")) if currency == "BTC" else "同上"]
                    for currency in ("BTC", "ETH")
                ],
            ],
        )
    )
    parts.append(
        f"\n\n异常值 = 相邻两根（日频为相邻两天）收盘价之差的稳健 z > 10 的占比；采集单元 = ok / missing / failed（missing = 桶里没有这个月的归档，是确定结果）；"
        f"覆盖率：小时频源 = 行数 / 预期窗口的小时槽位数，源 1 = 开发面板 {cross.get('n_panel_rows', 0):,} 行里配上溢价 K 线的占比（见 1.3），"
        f"源 1 的最大连续缺口在 [标的, 小时] 稠密网格上计（标的不在开发面板里的月份也算缺口）。Deribit 两行共用一份原始快照与 Parquet 体积，合计 "
        + _mib(ingest.get("deribit", {}).get("raw_bytes")) + " / " + _mib(ingest.get("deribit", {}).get("parquet_bytes")) + "。"
    )
    parts.append(
        f"\n\n稳健 z 最大的跳变（各取前两个，完整五个在 JSON 的 `top_outliers`）：源 1 {_top_jumps(premium['grid'])}；"
        f"源 2 BTC-USD {_top_jumps(coverage['coinbase_BTC-USD'])}、ETH-USD {_top_jumps(coverage['coinbase_ETH-USD'])}；"
        f"源 3 {_top_jumps(coverage['defillama'])}；源 4 BTC {_top_jumps(coverage['deribit_BTC'])}、ETH {_top_jumps(coverage['deribit_ETH'])}。"
    )
    rows = [
        ["源 1 溢价指数", premium["landing"]["n_duplicates"], premium["landing"]["n_unsorted"], premium["landing"]["n_bad_value"], premium["landing"].get("n_rows_outside_panel_pairs")],
        ["源 2 Coinbase", coverage["coinbase_BTC-USD"]["landing"]["n_duplicates"] + coverage["coinbase_ETH-USD"]["landing"]["n_duplicates"],
         coverage["coinbase_BTC-USD"]["landing"]["n_unsorted"] + coverage["coinbase_ETH-USD"]["landing"]["n_unsorted"],
         coverage["coinbase_BTC-USD"]["landing"]["n_bad_value"] + coverage["coinbase_ETH-USD"]["landing"]["n_bad_value"], "—"],
        ["源 3 DefiLlama", coverage["defillama"]["landing"]["n_duplicates"], coverage["defillama"]["landing"]["n_unsorted"], coverage["defillama"]["landing"]["n_bad_value"], "—"],
        ["源 4 Deribit", coverage["deribit_BTC"]["landing"]["n_duplicates"] + coverage["deribit_ETH"]["landing"]["n_duplicates"],
         coverage["deribit_BTC"]["landing"]["n_unsorted"] + coverage["deribit_ETH"]["landing"]["n_unsorted"],
         coverage["deribit_BTC"]["landing"]["n_bad_value"] + coverage["deribit_ETH"]["landing"]["n_bad_value"], "—"],
    ]
    parts.append(
        "\n\n### 1.2 落盘质量（按落盘顺序）\n\n"
        + _table(["源", "(键, 时间戳) 重复行", "同一键内时间乱序行", "取值缺失 / 非有限行（价格类另计非正；溢价可为负，不计）", "不在开发面板 (标的, 月) 组合里的行"], rows)
    )
    parts.append(
        f"\n\n### 1.3 源 1 对回开发面板与 `aux_panel`\n\n"
        f"- 开发面板 {cross.get('n_panel_rows', '—'):,} 行，其中配上 Batch 2 溢价 K 线的 {cross.get('n_panel_rows_with_premium', '—'):,} 行"
        f"（{_pct(cross.get('coverage'))}）；Batch 2 落盘 {cross.get('n_premium_rows', '—'):,} 行，其中 {cross.get('n_premium_rows_without_panel', '—'):,} 行在面板里没有同一 (标的, 小时) 的 K 线"
        f"（面板按因果 `volume > 0` 过滤过，这些行如实落盘、不进任何特征）。\n"
        f"- 与开发面板 `aux_panel` 的 `premium_close / premium_high / premium_low` 逐行对照（{cross.get('n_aux_months', '—')} 个月、{cross.get('n_compared', '—'):,} 行两边都有值）："
        f"最大绝对差 close {_num((cross.get('max_abs_diff') or {}).get('close'), 10)} / high {_num((cross.get('max_abs_diff') or {}).get('high'), 10)} / "
        f"low {_num((cross.get('max_abs_diff') or {}).get('low'), 10)}；收盘价的 Spearman {_num(cross.get('spearman_close'), 8)}。"
    )
    missing = cross.get("missing_pairs") or []
    if cross.get("n_panel_rows_without_premium"):
        listed = "、".join(f"{item['symbol']} {item['period']}（{item['n_rows']:,} 行）" for item in missing) or "没有"
        parts.append(
            f"\n- 面板里没配上溢价 K 线的 {cross['n_panel_rows_without_premium']:,} 行：{cross.get('n_panel_rows_in_missing_pairs', 0):,} 行落在桶里没有归档的 {len(missing)} 个 (标的, 月)——{listed}；"
            f"其余 {cross['n_panel_rows_without_premium'] - cross.get('n_panel_rows_in_missing_pairs', 0):,} 行所在的月份有归档，但归档里没有该小时的 K 线。"
        )
        if cross.get("n_panel_rows_without_premium_but_aux"):
            by_source = cross.get("n_aux_only_by_batch1_source") or {}
            meaning = {"rest_backfill": "归档空洞的 REST 定点回补", "monthly": "归档本身，即桶里的月度归档在 Batch 1 下载之后被重写过", "不在 Batch 1 的开发窗里": "Batch 1 的开发窗里也没有"}
            split = "、".join(f"`{name}` {count:,} 行（{meaning.get(name, name)}）" for name, count in by_source.items()) or "未核对"
            parts.append(
                f"- `aux_panel` 的溢价列有值、Batch 2 却没有同一 (标的, 小时) 的行的有 {cross['n_panel_rows_without_premium_but_aux']:,} 行（Batch 2 只重落月度归档）；"
                f"这些行在 Batch 1 同一数据集里的来源：{split}。"
                + (f"反过来 Batch 2 有、`aux_panel` 没有的有 {cross['n_premium_rows_without_aux']:,} 行。" if cross.get("n_premium_rows_without_aux") else "Batch 2 有而 `aux_panel` 没有的行为 0。")
            )
        parts.append(
            "- 缺口最大的 (标的, 月)：" + "、".join(f"{item['symbol']} {item['period']}（{item['n_rows']:,} 行）" for item in cross.get("top_unmatched_pairs") or []) + "。"
        )
    return "\n".join(parts)


def _render_causal(data: dict[str, Any]) -> str:
    causal, names = data["causal"], {
        "premium_all_rows": "源 1 溢价指数（全部样本行）", "coinbase_btc_prem": "源 2 Coinbase BTC 溢价（派生序列）", "coinbase_eth_prem": "源 2 Coinbase ETH 溢价（派生序列）",
        "coinbase_btc_vol_share": "源 2 Coinbase 成交额占比（派生序列）", "deribit_btc": "源 4 BTC DVOL", "deribit_eth_btc_spread": "源 4 ETH−BTC DVOL 差（派生序列）",
        "defillama": "源 3 DefiLlama 稳定币",
    }
    parts = [
        "### 2.1 边界时点抽样（BTC 一侧；`滞后 = (t − available_time) / 1h`，必须 ≥ 0；下一根记录在 t 时尚未可用，所以没有被采用）\n\n",
        _table(
            ["决策时点 (UTC)", "源", "采用的原始记录", "可用时刻", "滞后 (h)", "下一根记录", "下一根可用时刻", "下一根滞后 (h)"],
            [[row["time"], row["source"], row.get("used_record") or row.get("note"), row.get("used_available"), _num(row.get("lag_hours"), 1),
              row.get("next_record") or "（之后没有记录）", row.get("next_available"), _num(row.get("next_lag_hours"), 1)] for row in causal["boundary"]],
        ),
        "\n\n小时频源的 `available_time = open_time + 1h`；DefiLlama 的 `available_time = snap_date + 1 个自然日`（强制滞后 1 个完整自然日）。\n\n",
        "### 2.2 全局核对（审计用到的全部决策时点 / 样本行）\n\n",
        _table(
            ["序列", "决策时点 / 样本行数", "max(available_time − t) (h)", "滞后最小 (h)", "滞后中位 (h)", "滞后最大 (h)"],
            [[names[key], _count(entry["n"]), _num(entry["max_lead_hours"], 1), _num(entry["lag_min_hours"], 1), _num(entry["lag_median_hours"], 1), _num(entry["lag_max_hours"], 1)]
             for key, entry in causal["global"].items() if key in names],
        ),
        f"\n\n全部序列的 `max(available_time − t) ≤ 0`（任何一处大于 0 都会在取数阶段直接报错、不出报告）。Deribit 历史起点 2021-03-24 之前没有可用记录，"
        f"有 DVOL 可用的决策日占 {_pct(causal['global'].get('dvol_available_share_of_days'))}；此前 4 个 DVOL 候选特征恒为 NaN，不前向回填。",
    ]
    return "\n".join(parts)


def _render_orthogonality(data: dict[str, Any]) -> str:
    ortho = data["orthogonality"]
    rows = [[row["feature"], row["source"], f"{row['n_rows']:,}", _num(row["max_abs_rho"]), row.get("most_correlated"), _num(row["rho"]), _count(row.get("n_pairs_at_max")),
             _num(row.get("most_correlated_ic"))] for row in ortho["rows"]]
    return (
        f"在 {data['n_days']:,} 个决策日、入窗资格成立的样本对上（每个候选至少 {ortho['min_pairs']} 对才计算），16 个候选特征各自对 28 维同源表格特征的 "
        "Spearman 秩相关：`max |ρ|` 取该候选对 28 维里绝对值最大的一维。不设阈值、不做筛选；16 × 28 的完整矩阵在 JSON 的 `orthogonality.matrix`。"
        "最后一列是最相关的旧特征自身对 `ret_24h_res` 的全期截面 Rank IC（与第 4 节同一口径），只作读第 4 节时的对照。\n\n"
        + _table(["候选特征", "源", "有效样本行", "max abs(ρ)", "最相关的旧特征", "该维 ρ", "该维配对数", "该旧特征自身的 IC"], rows)
    )


def _render_ic(data: dict[str, Any]) -> str:
    ranking, bounds = data["rank_ic"], fold_bounds()
    eras = ranking["eras"]
    header = ["候选特征", "天数 N", "均值 IC", "标准差", "ICIR", "t（逐日）", "t（Newey-West）", "IC > 0 占比", *eras, "近 10 折均值"]
    rows = []
    for name in ranking["features"]:
        entry = ranking["by_feature"][name]
        if not entry["n_days"]:
            rows.append([name, 0])
            continue
        rows.append([
            name, _count(entry["n_days"]), _num(entry["mean"]), _num(entry["std"]), _num(entry["icir"]), _num(entry["t_iid"], 2), _num(entry["t_newey_west"], 2),
            _pct(entry["positive_share"]), *[_num(era["mean"]) for era in entry["eras"]], _num(entry["recent_10_fold_mean"]),
        ])
    parts = [
        "### 4.1 全期、三时代与近 10 折\n\n",
        f"每个决策日的截面 Spearman(候选特征, `ret_24h_res`)：成员 = 当月因果 Top-20 币池里入窗资格成立、特征与残差标签都有限的样本"
        f"（不足 {ranking['min_members']} 个成员的时点跳过）。ICIR = 均值 / 标准差；t（逐日）= ICIR × √N；Newey-West 的滞后 {ranking['newey_west_lag_days']} 天"
        f"（Bartlett 权重）。三时代 {eras[0]} / {eras[1]} / {eras[2]} 恰好铺满 21 折，第三段就是近 10 折。\n\n",
        _table(header, rows),
        "\n\n### 4.2 逐折均值 IC\n\n",
        _table(
            ["折", "测试段"] + ranking["features"],
            [[k, f"{start:%Y-%m-%d} ~ {end:%Y-%m-%d}"]
             + [(_num(ranking["by_feature"][name]["per_fold"][k]["mean"]) + f"（{ranking['by_feature'][name]['per_fold'][k]['n_days']} 天）") if ranking["by_feature"][name]["n_days"] else "—"
                for name in ranking["features"]] for k, (start, end) in enumerate(bounds)],
        ),
    ]
    return "\n".join(parts)


def _render_regime(data: dict[str, Any]) -> str:
    regime, codes = data["regime"], data["regime"]["strategies"]
    label = {"future_cs_dispersion": "未来 24H 截面离散度", "future_btc_vol": "未来 24H BTC 波动率"}
    parts = [
        "### 5.1 读入的策略基准档日收益（`0.0800%` 档；读前经配置快照认定 21 折开发窗）\n\n",
        _table(["代号", "run_id", "集成组", "天数", "起止"], [[s["code"], s["run_id"], " / ".join(s["units"]), s["n_days"], f"{s['first']} ~ {s['last']}"] for s in data["strategies"]]),
        "\n\n### 5.2 市场级特征与两个前向市场量、策略日收益的 Spearman（策略一侧逐集成组计算后取中位）\n\n",
        _table(
            ["候选特征", "源", "天数", *[label[key] for key in regime["targets"]], *codes],
            [[row["feature"], row["source"], row["n_days"], *[_num(row["spearman"][key]) for key in regime["targets"]], *[_num(row["spearman"][code]) for code in codes]]
             for row in regime["features"]],
        ),
    ]
    for number, code in enumerate(codes, start=3):
        rows = []
        for row in regime["features"]:
            terciles = row["terciles"][code]["terciles"]
            if not terciles or terciles["low"].get("mean_bps") is None:
                rows.append([row["feature"], "—", "—", "—", "—", "—", "—"])
                continue
            low, high = terciles["low"], terciles["high"]
            rows.append([
                row["feature"], _count(low["n_days"]), _num(low["mean_bps"], 1), _num(high["mean_bps"], 1), _num(high["mean_bps"] - low["mean_bps"], 1) if low["mean_bps"] is not None and high["mean_bps"] is not None else "—",
                _num(low["sharpe"], 2), _num(high["sharpe"], 2),
            ])
        parts.append(
            f"\n\n### 5.{number} `{code}` 的条件三分位（按特征在全窗样本上的 1/3 与 2/3 分位切低 / 中 / 高；逐集成组计算后取中位）\n\n"
            + _table(["候选特征", "档内天数（低档）", "低档日均 (bps)", "高档日均 (bps)", "高 − 低 (bps)", "低档年化夏普", "高档年化夏普"], rows)
        )
    parts.append(
        "\n\n三分位的分位边界用全窗样本，只作描述，不是可交易的切分；日胜率、累计收益与最大回撤见 JSON 的 `regime.features[*].terciles`。"
    )
    return "\n".join(parts)


def _render(data: dict[str, Any]) -> str:
    ortho_rows = [row for row in data["orthogonality"]["rows"] if row["max_abs_rho"] is not None]
    most = max(ortho_rows, key=lambda row: row["max_abs_rho"]) if ortho_rows else None
    ic_rows = [row for row in data["rank_ic"]["by_feature"].values() if row["n_days"]]
    best = max(ic_rows, key=lambda row: abs(row["mean"])) if ic_rows else None
    statuses = "、".join(f"{name} {((data['ingest'].get('sources') or {}).get(name) or {}).get('status', '未采集')}" for name in SOURCES)
    members = data["members_per_day"]
    head = [
        f"# {STAGE}", "",
        f"> 生成：{data['created_at']}｜窗口性质：{data['window_kind']}。只读 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`，"
        f"`{_moment(data['window']['sealed_from'])}` 起的封存盲测集与实盘前瞻封存区一个字节都没有读（每一处读入都断言 `max(timestamp) < 2026-06-01`）。",
        f"> Gate 1：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}｜本轮零模型训练、零调参：只描述，不筛选、不提名、不裁定。",
        "",
        "## 0. 速览（数字全部由数据插值）", "",
        f"- **采集状态**：{statuses}。",
        f"- **样本**：{data['n_days']:,} 个决策日（决策时钟：{data['decision_clock']}），币池样本 {data['n_rows']:,} 行，入窗资格成立 {data['n_eligible_rows']:,} 行，"
        f"其中带残差标签 {data['n_rows_with_label']:,} 行；每日带标签的成员数最小 {members['min']} / 中位 {members['median']:.0f} / 最大 {members['max']}"
        f"（最后一个决策日没有前向 24H 标签，不计；其余决策日里没有任何带标签成员的有 {members['n_days_without_label']} 个）。",
        *([f"- **正交性**：16 个候选特征里 `max |ρ|` 最大的是 `{most['feature']}`（{most['max_abs_rho']:.3f}，对 `{most['most_correlated']}`）；完整表见第 3 节。"]
          if most else ["- **正交性**：没有可计算的配对。"]),
        *([f"- **逐币种 Rank IC**：全期均值绝对值最大的是 `{best['feature']}`（{best['mean']:+.4f}，ICIR {best['icir']:+.3f}，Newey-West t {best['t_newey_west']:+.2f}）；"
           "三时代与逐折见第 4 节。"] if best else ["- **逐币种 Rank IC**：没有可计算的截面。"]),
        "- **Regime**：市场级特征对两个前向市场量与四条策略日收益的 Spearman、条件三分位见第 5 节。",
        "", "## 1. 覆盖率与质量", "",
    ]
    body = [
        _render_coverage(data), "", "## 2. 因果对齐证明", "", _render_causal(data), "", "## 3. 正交性体检（对现有 28 维特征）", "",
        _render_orthogonality(data), "", "## 4. 21 折开发窗截面 Rank IC（逐币种候选特征对 `ret_24h_res`）", "", _render_ic(data), "",
        "## 5. Regime 分位统计（市场级候选特征）", "", _render_regime(data), "",
        "## 6. 口径与声明", "",
        "- 决策时点 = 每天 00:00 UTC；截面成员 = 当月因果 Top-20 币池里入窗资格成立的样本；标签 = 24H 含资金费收益在同一时点内去均值"
        "（与独立 AI 线的 `cs_residual` 同一口径）。",
        "- 28 维同源表格特征、币池、标签与残差由 `src/data_ext/batch2_reference.py` 按锁定定义逐位复刻（AST 隔离不允许 import `src.indep_ai`），"
        "测试在合成面板上对照原实现要求最大绝对差为 0；`src/indep_ai/` 本轮零改动。",
        "- 候选特征的窗口、有效槽位下限（ceil(2W/3)）、标准差口径（ddof = 1）、Binance 现货参照价与 DVOL / 100 的换算见登记第 4 节；"
        "任一输入缺失记 NaN，不插值、不回填。",
        "- DefiLlama 的时间戳按 UTC 00:00 快照解释并强制滞后 1 个完整自然日；其聚合发布延迟无法从响应里核对，是否再追加缓冲留研发团队裁定。",
        "- 三分位边界用全窗样本，只作描述；本报告不构成任何特征、模型或策略的提名与晋级判定。",
        "", "## 7. 停止条件核对", "",
        *[f"- {STOP_LABELS.get(key, key)}：{value}。" for key, value in data["stop_conditions"].items()], "",
    ]
    return "\n".join(head + body)

