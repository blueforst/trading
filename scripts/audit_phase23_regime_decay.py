#!/usr/bin/env python
"""阶段二十三 Track 0 · 全窗事后分位 vs 因果滚动分位的衰减审计（只读诊断；docs/PHASE23_REGISTER.md 第 4.1 节、矩阵 ``causal_vs_fullsample_tercile_decay``）。

因果 Regime 缩放（登记第 3.2 (B) 节）在决策时刻 ``t`` 只用同一 UTC 小时的日度序列在 ``[t − 365d, t − 1d]`` 里的有限观测计算经验百分位
（窗口不足 90 天或当天缺失则该指标不参与）。这里构造一个**全窗事后分位**对照：同一 UTC 小时序列的**全部**开发窗（2020-01-01 ~
2026-05-31）有限观测（含 ``t`` 自身及其后全部记录）里 ``x_{j,t}`` 的经验百分位——它不是可交易的信号，只用来量「用上未来信息后，
得分与系数变多少、按分位的已实现收益分离度衰掉多少」。

输出（``reports/indep_ai/phase23_orthogonal_alpha/regime_decay_audit.{md,json}``）：

1. 逐指标：因果分位对全窗分位的合并 Spearman、平均绝对差、同三分位占比（按三时代分段）；
2. 合成得分 R 与两个模式的系数 m：同样的对齐统计 + 均值差；
3. 已实现分离度：把锚点基准格（``G2-0-new`` / ``D-G3F3`` / ``R2-db03``）的基准档（8 bp）日收益按因果 / 全窗分位的三分位分桶，
   各桶的日均收益与夏普；「衰减」= 因果分位的高−低桶夏普差 对 全窗分位的高−低桶夏普差。

只读 ``outputs/p23_dev_batch2_panel``（硬断言封存）与三份已入库来源（K4 的同一份）；不重放任何策略、不改任何文件、零调参。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.config import DEV_SEALED_FROM, REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import batch2_features as b2f  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402

OUT_DIR = "reports/indep_ai/phase23_orthogonal_alpha"
REPORT = "regime_decay_audit"
ANCHORS = ("g2", "d_g3f3", "r2")
SMOKE_DIR = "outputs/_smoke_p23_decay"
OOS_START = date(2021, 3, 1)
OOS_END = date(2026, 5, 31)
ERAS: tuple[tuple[str, date, date], ...] = (
    ("2021-03 ~ 2022-11", date(2021, 3, 1), date(2022, 11, 30)),
    ("2022-12 ~ 2023-11", date(2022, 12, 1), date(2023, 11, 30)),
    ("2023-12 ~ 2026-05", date(2023, 12, 1), date(2026, 5, 31)),
)


def _epoch_days(stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UTC 毫秒时间戳 → (小时轴相对日 0 的天数, 一天内小时, 日 0 的毫秒)。"""
    day0 = stamps - stamps % b2f.MS_PER_DAY
    return day0, (stamps % b2f.MS_PER_DAY) // b2f.MS_PER_HOUR, day0


def fullsample_scores(market: pl.DataFrame, *, defillama_lag: int = 1) -> dict[str, np.ndarray]:
    """全窗事后分位：每个指标、每个 UTC 小时，用整个开发窗里该小时序列的全部有限观测算 ``x_{j,t}`` 的经验百分位。"""
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    day0, hour, _ = _epoch_days(epoch)
    days = (epoch - int(day0.min())) // b2f.MS_PER_DAY
    n_days = int(days.max()) + 1
    percentiles = np.full((len(b2f.REGIME_INDICATORS), n_days, 24), np.nan)
    for j, (name, sign) in enumerate(b2f.REGIME_INDICATORS):
        column = b2f.STABLE_LAG2 if name == b2f.REGIME_DEFILLAMA and defillama_lag == 2 else name
        values = np.full((n_days, 24), np.nan)
        values[days, hour] = sign * market[column].to_numpy().astype(np.float64)
        for h in range(24):
            y = values[:, h]
            finite = np.isfinite(y)
            n_all = int(finite.sum())
            if n_all == 0:
                continue
            ref = y[finite]
            for d in np.flatnonzero(finite):
                percentiles[j, d, h] = ((ref < y[d]).sum() + 0.5 * (ref == y[d]).sum()) / n_all
    active = np.isfinite(percentiles).sum(axis=0)
    total = np.nansum(percentiles, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(active >= b2f.REGIME_MIN_ACTIVE, total / np.maximum(active, 1), b2f.REGIME_NEUTRAL)
    return {"days": days, "hour": hour, "percentiles": percentiles, "score": score[days, hour], "n_active": active[days, hour].astype(np.int16)}


def _causal_percentiles(market: pl.DataFrame) -> dict[str, np.ndarray]:
    """因果滚动分位（与 :func:`core.batch2_features.regime_score` 同一算式，这里把逐指标分位也留下来供对齐统计）。"""
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    day0, hour, _ = _epoch_days(epoch)
    days = (epoch - int(day0.min())) // b2f.MS_PER_DAY
    n_days = int(days.max()) + 1
    percentiles = np.full((len(b2f.REGIME_INDICATORS), n_days, 24), np.nan)
    for j, (name, sign) in enumerate(b2f.REGIME_INDICATORS):
        values = np.full((n_days, 24), np.nan)
        values[days, hour] = sign * market[name].to_numpy().astype(np.float64)
        for h in range(24):
            percentiles[j, :, h] = b2f._rolling_percentile(values[:, h])
    active = np.isfinite(percentiles).sum(axis=0)
    total = np.nansum(percentiles, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(active >= b2f.REGIME_MIN_ACTIVE, total / np.maximum(active, 1), b2f.REGIME_NEUTRAL)
    return {"days": days, "hour": hour, "percentiles": percentiles, "score": score[days, hour], "n_active": active[days, hour].astype(np.int16)}


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    return b2f.spearman(x, y, min_pairs=30)


def _same_tercile(a: np.ndarray, b: np.ndarray) -> float | None:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) == 0:
        return None
    ta = np.floor(np.clip(a[mask], 0.0, 1.0 - 1e-12) * 3).astype(int)
    tb = np.floor(np.clip(b[mask], 0.0, 1.0 - 1e-12) * 3).astype(int)
    return float((ta == tb).mean())


def _stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 2:
        return {"n": int(mask.sum())}
    d = a[mask] - b[mask]
    return {
        "n": int(mask.sum()), "spearman": _spearman(a[mask], b[mask]), "mean_abs_diff": float(np.mean(np.abs(d))),
        "mean_diff": float(np.mean(d)), "same_tercile": _same_tercile(a[mask], b[mask]),
    }


def _by_eras(dates: list[date], a: np.ndarray, b: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for label, lo, hi in ERAS:
        mask = np.array([lo <= d <= hi for d in dates], dtype=bool)
        out.append({"label": label, **_stats(a[mask], b[mask])})
    return out


def _tercile_returns(dates: list[str], returns: list[float], score: np.ndarray, score_ms: np.ndarray) -> dict[str, Any]:
    """把日收益按得分三分位分桶（当日决策时点的得分；得分缺失的日子不进任何桶）。"""
    lookup = {int(ms): float(value) for ms, value in zip(score_ms, score, strict=True) if np.isfinite(value)}
    picked: list[tuple[str, float, float]] = []
    for day, value in zip(dates, returns, strict=True):
        ms = int(datetime.fromisoformat(day + "T00:00:00+00:00").timestamp() * 1000)
        if ms in lookup:
            picked.append((day, float(value), lookup[ms]))
    if not picked:
        return {"n": 0, "buckets": None, "high_minus_low_sharpe": None}
    feel = np.array([item[2] for item in picked])
    lo, hi = np.quantile(feel, [1.0 / 3.0, 2.0 / 3.0])
    out: dict[str, Any] = {"n": len(picked), "thresholds": [float(lo), float(hi)], "buckets": {}}
    for label, mask in (("low", feel <= lo), ("mid", (feel > lo) & (feel <= hi)), ("high", feel > hi)):
        arr = np.array([item[1] for item, flag in zip(picked, mask, strict=True) if flag], dtype=np.float64)
        out["buckets"][label] = {
            "n": int(arr.size), "mean_daily": float(arr.mean()) if arr.size else None,
            "sharpe": float(bt.sharpe_of(arr)) if arr.size >= 2 else None,
        }
    spread = None
    if out["buckets"]["high"]["sharpe"] is not None and out["buckets"]["low"]["sharpe"] is not None:
        spread = out["buckets"]["high"]["sharpe"] - out["buckets"]["low"]["sharpe"]
    out["high_minus_low_sharpe"] = spread
    return out


def analyse(market: pl.DataFrame, references: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """在给定的市场级面板与三锚点基准档日收益上做全部对齐统计与已实现分离度统计（纯函数：合成冒烟与正式共用）。"""
    causal, full = _causal_percentiles(market), fullsample_scores(market)
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    dates = [datetime.fromtimestamp(int(ms) / 1000, tz=UTC).date() for ms in epoch]
    in_oos = np.array([OOS_START <= d <= OOS_END for d in dates], dtype=bool)
    hour0 = causal["hour"] == 0
    indicators: list[dict[str, Any]] = []
    for j, (name, _sign) in enumerate(b2f.REGIME_INDICATORS):
        a, b = causal["percentiles"][j, causal["days"], causal["hour"]], full["percentiles"][j, full["days"], full["hour"]]
        indicators.append({"name": name, "all": _stats(a, b), "eras": _by_eras(dates, a, b)})
    r_c, r_f = causal["score"], full["score"]
    score_block = {"all": _stats(r_c, r_f), "eras": _by_eras(dates, r_c, r_f)}
    modes: dict[str, Any] = {}
    for mode in (b2f.REGIME_DEFENSIVE, b2f.REGIME_SYMMETRIC):
        m_c = b2f.regime_multiplier(np.nan_to_num(r_c, nan=b2f.REGIME_NEUTRAL), mode)
        m_f = b2f.regime_multiplier(np.nan_to_num(r_f, nan=b2f.REGIME_NEUTRAL), mode)
        modes[mode] = {"all": _stats(m_c, m_f), "eras": _by_eras(dates, m_c, m_f)}
    realized: dict[str, Any] = {}
    for anchor in ANCHORS:
        groups: dict[str, Any] = {}
        for group, block in references[anchor].items():
            keep = hour0 & in_oos
            groups[group] = {
                "causal": _tercile_returns(block["dates"], block["returns"], r_c[keep], epoch[keep]),
                "fullsample": _tercile_returns(block["dates"], block["returns"], r_f[keep], epoch[keep]),
            }
        realized[anchor] = groups
    return {"indicators": indicators, "score": score_block, "multipliers": modes, "realized": realized}


def build_report(root: Path) -> dict[str, Any]:
    started = time.perf_counter()
    market = b2f.load_market(b2f.default_panel_dir(), sealed_from=DEV_SEALED_FROM)
    references = {anchor: ce.p23_load_base_reference(root, anchor) for anchor in ANCHORS}
    body = analyse(market, references)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": "阶段二十三 Track 0 · 全窗事后分位 vs 因果滚动分位衰减审计（只读诊断）",
        "inputs": {
            "panel": b2f.default_panel_dir().as_posix(), "n_market_rows": int(market.height),
            "window": [str(market["timestamp"].min()), str(market["timestamp"].max())],
            "oos_start": OOS_START.isoformat(), "oos_end": OOS_END.isoformat(),
        },
        **body, "elapsed_sec": time.perf_counter() - started,
    }


def _f(value: Any, spec: str) -> str:
    return "—" if value is None else format(value, spec)


def render(report: dict[str, Any]) -> str:
    lines = [
        "# 阶段二十三 Track 0 · 全窗事后分位 vs 因果滚动分位衰减审计", "",
        f"- 生成时刻：{report['generated_at']}；只读诊断，不重放策略、不改任何交易、零调参。",
        f"- 面板 `{report['inputs']['panel']}`：{report['inputs']['n_market_rows']:,} 小时，{report['inputs']['window'][0][:16]} ~ {report['inputs']['window'][1][:16]} UTC；"
        f"已实现分离度只用样本外主评估 {report['inputs']['oos_start']} ~ {report['inputs']['oos_end']} 的 UTC 00 决策时点。",
        "- **因果分位**（登记第 3.2 (B) 节）只在同一 UTC 小时序列的 `[t − 365d, t − 1d]` 有限观测里排名、窗口不足 90 天不参与；"
        "**全窗分位**是同一序列在整个开发窗的全部有限观测（含 t 及其后）里排名——不可交易，只作对照。", "",
        "## 逐指标：因果分位对全窗分位的对齐", "",
        "| 指标 | 合并 Spearman | 平均绝对差 | 同三分位 | 三时代 Spearman | 三时代同三分位 |", "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for block in report["indicators"]:
        a = block["all"]
        eras = " / ".join(_f(e.get("spearman"), "+.3f") for e in block["eras"])
        tc = " / ".join(_f(e.get("same_tercile"), ".1%") for e in block["eras"])
        lines.append(
            f"| `{block['name']}` | {_f(a.get('spearman'), '+.4f')} | {_f(a.get('mean_abs_diff'), '.4f')} | {_f(a.get('same_tercile'), '.1%')} | {eras} | {tc} |"
        )
    s = report["score"]["all"]
    lines += [
        "", "## 合成得分 R 与系数 m", "",
        f"- 得分 R：合并 Spearman {_f(s.get('spearman'), '+.4f')}，平均绝对差 {_f(s.get('mean_abs_diff'), '.4f')}，同三分位 {_f(s.get('same_tercile'), '.1%')}；三时代："
        + "；".join(f"{e['label']} Spearman {_f(e.get('spearman'), '+.3f')} / 同三分位 {_f(e.get('same_tercile'), '.1%')}" for e in report["score"]["eras"]),
        "",
        "| 模式 | Spearman | 系数平均绝对差 | 均值差 |", "| :--- | ---: | ---: | ---: |",
    ]
    for mode, block in report["multipliers"].items():
        lines.append(f"| `{mode}` | {_f(block['all'].get('spearman'), '+.4f')} | {_f(block['all'].get('mean_abs_diff'), '.4f')} | {_f(block['all'].get('mean_diff'), '+.4f')} |")
    lines += ["", "## 已实现三分位分离度（锚点基准格基准档日收益，UTC 00 决策时点）", ""]
    for anchor, groups in report["realized"].items():
        lines += [
            f"### 锚点 `{anchor}`", "",
            "| 组 | 分位 | 低桶夏普 | 中桶夏普 | 高桶夏普 | 高−低 | 高桶日均 | 低桶日均 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group, block in groups.items():
            for kind, label in (("causal", "因果"), ("fullsample", "全窗")):
                b = (block[kind] or {}).get("buckets") or {}
                if not b:
                    continue
                lines.append(
                    f"| {group} | {label} | {_f(b['low']['sharpe'], '+.3f')} | {_f(b['mid']['sharpe'], '+.3f')} | {_f(b['high']['sharpe'], '+.3f')} | "
                    f"{_f(block[kind].get('high_minus_low_sharpe'), '+.3f')} | {_f(b['high']['mean_daily'], '+.4%')} | {_f(b['low']['mean_daily'], '+.4%')} |"
                )
        lines.append("")
    lines += ["只读体检、只描述；判决只在横向对比报告里。", ""]
    return "\n".join(lines)


def smoke(root: Path) -> dict[str, Any]:
    """合成面板走通同一条链路（只写 ``outputs/_smoke_p23_decay/``）：短日历的合成行情 + 合成 Batch 2 市场级面板 + 伪日收益。"""
    import yaml

    cfg = yaml.safe_load((root / "configs/indep_ai/p23_lgbm_base_v2.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    market = b2f.synthetic_batch2(world.dense)[1]
    epoch = market["timestamp"].dt.epoch("ms").to_numpy().astype(np.int64)
    midnight = epoch[(epoch % b2f.MS_PER_DAY) == 0]
    day_strings = [datetime.fromtimestamp(int(ms) / 1000, tz=UTC).date().isoformat() for ms in midnight]
    rng = np.random.default_rng(19)
    references = {anchor: {f"g{k}": {"dates": day_strings, "returns": list(0.001 * rng.standard_normal(len(day_strings)))} for k in (1, 2, 3)} for anchor in ANCHORS}
    body = analyse(market, references)
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "stage": "smoke",
        "inputs": {"panel": "synthetic", "n_market_rows": int(market.height), "window": [str(market["timestamp"].min()), str(market["timestamp"].max())],
                   "oos_start": OOS_START.isoformat(), "oos_end": OOS_END.isoformat()},
        **body, "elapsed_sec": 0.0, "smoke": True,
    }
    out = root / SMOKE_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{REPORT}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / f"{REPORT}.md").write_text(render(report), encoding="utf-8", newline=chr(10))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十三 Track 0 全窗事后分位 vs 因果滚动分位衰减审计（只读）")
    parser.add_argument("--smoke-test", action="store_true", help="合成市场级面板走通同一条链路，只写 outputs/")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.smoke_test:
        smoke(root)
        print(f"冒烟完成：{SMOKE_DIR}/（没有写入 reports/）")
        return 0
    report = build_report(root)
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{REPORT}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / f"{REPORT}.md").write_text(render(report), encoding="utf-8", newline="\n")
    print(f"写入 {OUT_DIR}/{REPORT}.{{md,json}}（{report['elapsed_sec']:.1f} 秒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
