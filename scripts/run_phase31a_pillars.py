"""Phase 31A Track 2 入口：四类新独立盈利机制 × 8 个事前锁定零调参候选的 5 年盲筛。

用法::

    python scripts/run_phase31a_pillars.py --outputs-root E:/E_workspace/trading/outputs \
        [--reports-root E:/E_workspace/trading/reports] [--reports-dir reports/alpha_lab/phase31a_pillars] \
        [--configs-dir configs/alpha_lab] [--only p31a_n1_leadlag_catchup]

* 只读 5 年面板（``<outputs-root>/p25_dev_carry_5y_panels/panel``，断言 max(timestamp) < 2026-06-01）、Batch 2 / Batch 3 市场级面板、
  ``p13a_dev_panels/aux_panel``（N2 pre_drift 的溢价同号确认）；参考日收益从 ``<reports-root>/...`` 与 ``<outputs-root>/p26_t3_5y`` 只读。
* 每个候选只跑一次（8 场串行），落盘 ``<reports-dir>/runs/<id>/summary.{json,md}``；8 场齐备后按 ``K_NEW_PILLAR31A`` 机械生成
  ``<reports-dir>/trigger.{json,md}``。
* 明细（基准档逐小时账本 / 成交）写到 ``<outputs-root>/p31a_pillars/<id>/{ledger,fills}.parquet``（只写 ``p31a_*``，不碰 p30_*）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.alpha_lab import attribution as at  # noqa: E402
from src.alpha_lab import pillars_engine as pe  # noqa: E402
from src.alpha_lab import pillars_strategies as ps  # noqa: E402

CANDIDATE_ORDER: tuple[str, ...] = (
    "p31a_n1_leadlag_catchup",
    "p31a_n1_leadlag_overreact",
    "p31a_n2_settle_post_rev",
    "p31a_n2_settle_pre_drift",
    "p31a_n3_vol_squeeze_bo",
    "p31a_n3_iv_rv_prem",
    "p31a_n4_btc_alt_dvol",
    "p31a_n4_btc_alt_mom",
)
THRESHOLDS: dict[str, float] = {
    "sharpe_5y_08_ge": 0.85,
    "sharpe_5y_15_ge": 0.65,
    "sharpe_5y_touch_maker_ge": 0.90,
    "sharpe_early_08_ge": 0.50,
    "sharpe_recent_08_ge": 0.70,
    "max_drawdown_le": 0.18,
    "max_turnover": 60.0,
    "max_abs_rho_qv3": 0.25,
    "max_abs_rho_regime_d": 0.25,
    "max_abs_rho_t3_5y": 0.25,
    "max_identity_err": 1.0e-13,
}
SEALED_FROM = "2026-06-01T00:00:00+00:00"
Q3_REL = "joint/p29_q3_best_5y/summary.json"
REGIME_REL = "indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json"
T3_SUMMARY_REL = "portfolio/p26_t3_5y/summary.json"
T3_NAV_REL = "p26_t3_5y/daily_nav.csv"


# --------------------------------------------------------------------------------------
# 参照日收益读取（K31A-22）
# --------------------------------------------------------------------------------------
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0.0 else float("nan")


def _pair(a_dates: list[str], a_ret: np.ndarray, b_dates: list[str], b_ret: np.ndarray, name: str) -> float:
    if list(a_dates) != list(b_dates):
        raise ValueError(f"相关性参照 {name} 的日期向量与候选日收益不一致（长度 {len(b_dates)} 对 {len(a_dates)}）")
    return _pearson(a_ret, b_ret)


def load_q3(reports_root: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    data = json.loads((reports_root / Q3_REL).read_text(encoding="utf-8"))
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for g in at.GROUPS:
        daily = data["groups"][g]["levels"][pe.BASE_TAG]["daily"]
        out[g] = (list(daily["dates"]), np.asarray(daily["returns"], dtype=np.float64))
    return out


def load_regime_d(reports_root: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    data = json.loads((reports_root / REGIME_REL).read_text(encoding="utf-8"))
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for g in at.GROUPS:
        lv = data["groups"][g]["levels"][pe.BASE_TAG]
        out[g] = (list(lv["daily_dates"]), np.asarray(lv["daily_returns"], dtype=np.float64))
    return out


def load_t3(outputs_root: Path, reports_root: Path) -> tuple[list[str], np.ndarray]:
    summary = json.loads((reports_root / T3_SUMMARY_REL).read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("p26_t3_5y summary 不是 JSON 对象")
    nav_path = outputs_root / T3_NAV_REL
    if not nav_path.is_file():
        raise FileNotFoundError(f"未找到 p26_t3_5y 日净值：{nav_path.as_posix()}")
    with nav_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "date" not in rows[0] or "portfolio_0.0008" not in rows[0]:
        raise ValueError("p26_t3_5y daily_nav.csv 缺 date / portfolio_0.0008 列")
    dates = [r["date"] for r in rows]
    nav = np.asarray([float(r["portfolio_0.0008"]) for r in rows], dtype=np.float64)
    ret = nav / np.concatenate(([1.0], nav[:-1])) - 1.0
    return dates, ret


def correlations(
    dates: list[str], returns: np.ndarray, q3: dict[str, tuple[list[str], np.ndarray]],
    regime: dict[str, tuple[list[str], np.ndarray]], t3: tuple[list[str], np.ndarray],
) -> dict[str, Any]:
    q3_rhos = {g: _pair(dates, returns, *q3[g], f"q3_{g}") for g in at.GROUPS}
    rg_rhos = {g: _pair(dates, returns, *regime[g], f"regime_d_{g}") for g in at.GROUPS}
    t3_rho = _pair(dates, returns, *t3, "t3_5y")
    return {
        "qv3": {"per_group": q3_rhos, "median_abs": float(np.median([abs(v) for v in q3_rhos.values()]))},
        "regime_d": {"per_group": rg_rhos, "median_abs": float(np.median([abs(v) for v in rg_rhos.values()]))},
        "t3_5y": {"rho": t3_rho, "abs": abs(t3_rho)},
    }


# --------------------------------------------------------------------------------------
# 单个候选：一次回放 + 落盘
# --------------------------------------------------------------------------------------
def _md_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN"
    return f"{float(value):.{digits}f}"


def _md_pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN"
    return f"{float(value) * 100.0:+.{digits}f}%"


def _escaper(text: Any) -> str:
    return str(text).replace("|", "\\|")


def md_table(header: list[str], rows: list[list[str]], *, left: int = 1) -> str:
    sep = "|" + "|".join([":---"] * left + ["---:"] * (len(header) - left)) + "|"
    out = ["| " + " | ".join(header) + " |", sep]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def summarize_run(cfg: dict[str, Any], result_pack: dict[str, Any], corr: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    base = result_pack["levels"][pe.BASE_TAG]
    levels = {}
    for tag, ev in result_pack["levels"].items():
        levels[tag] = {
            "metrics": ev["metrics"], "segments": ev["segments"], "pnl": ev["pnl"], "turnover": ev["turnover"],
            "exposure": ev["exposure"], "counts": ev["counts"], "identity_error": ev["identity_error"],
            "max_target_leverage": ev["max_target_leverage"], "max_mtm_leverage": ev["max_mtm_leverage"],
        }
    phases = {}
    for phase, ev in result_pack["phases"].items():
        phases[phase] = None if ev is None else {
            "metrics": ev["metrics"], "turnover": ev["turnover"], "exposure": ev["exposure"], "counts": ev["counts"],
            "identity_error": ev["identity_error"],
        }
    return {
        "meta": {
            "phase": "phase31a", "track": "track2_new_pillars", "run_id": cfg["run_id"], "family": cfg.get("family"),
            "strategy": cfg["strategy"], "dev_start": pe.WINDOW_START.isoformat(), "dev_end": pe.WINDOW_END.isoformat(),
            "n_days": pe.N_DEV_DAYS, "base_tag": pe.BASE_TAG, "sealed_from": SEALED_FROM,
            "config": cfg, "cost_tiers_taker": list(pe.TAKER_TIERS), "maker_touch_one_way": pe.MAKER_TOUCH_ONE_WAY,
            "maker_fallback_taker": pe.MAKER_FALLBACK_TAKER, "stale_hours": pe.STALE_HOURS,
        },
        "levels": levels,
        "phases": phases,
        "identity_error_max": result_pack["identity_error_max"],
        "daily_dates": base["daily_dates"],
        "daily_returns": base["daily_returns"],
        "correlations": corr,
        "extra": extra,
    }


def render_run_md(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    cfg = meta["config"]
    levels = summary["levels"]
    base = levels[pe.BASE_TAG]
    seg = base["segments"]
    corr = summary["correlations"]
    lines: list[str] = []
    lines.append(f"# Phase 31A Track 2 · {meta['run_id']}")
    lines.append("")
    lines.append(f"- 家族：`{meta['family']}`（策略 `{meta['strategy']}`）；配置：`configs/alpha_lab/{meta['run_id']}.yaml`。")
    lines.append(
        f"- 窗口：`{meta['dev_start']}` ~ `{meta['dev_end']}`（{meta['n_days']} 天，5 年开发验证窗）；基准成本档 `{meta['base_tag']}`；"
        f"缺线 `{meta['stale_hours']}h` 强平；账务恒等式最大误差 `{summary['identity_error_max']:.3e}`。"
    )
    lines.append(f"- 说明：{cfg.get('description', '')}")
    lines.append("")
    lines.append("## 1. 五档成本 + 分段 + 换手")
    lines.append("")
    rows = []
    for tag in pe.LEVEL_TAGS:
        ev = levels[tag]
        mm = ev["metrics"]
        row = [
            tag, _md_num(mm["sharpe"], 3), _md_pct(mm["ann_return"]), _md_pct(mm["max_drawdown"]),
            _md_pct(mm["total_return"]), _md_num(ev["turnover"]["annual_one_way_turnover"], 1),
            _md_num(ev["exposure"]["held_share"], 2),
        ]
        if tag == pe.MAKER:
            c = ev["counts"]
            row.append(f"{_md_num(c.get('maker_fill_rate_by_count'))} / {_md_num(c.get('fallback_fill_rate_by_count'))}")
        else:
            row.append("—")
        rows.append(row)
    lines.append(md_table(
        ["成本档", "净夏普", "年化收益", "最大回撤", "累计收益", "年化单边换手", "持仓占比", "Maker / 回退 笔数占比"], rows,
    ))
    lines.append("")
    lines.append("## 2. 双时代分段（基准档 0.08%）")
    lines.append("")
    rows = []
    for name, block in seg.items():
        rows.append([
            name, str(block.get("n_days", 0)), _md_num(block.get("sharpe"), 3), _md_pct(block.get("total_return")),
            _md_pct(block.get("max_drawdown")),
        ])
    lines.append(md_table(["分段", "天数", "净夏普", "区间收益", "最大回撤"], rows))
    lines.append("")
    lines.append("## 3. 6 相位敏感性（基准档，K31A-14）")
    lines.append("")
    rows = []
    for phase, ev in summary["phases"].items():
        if ev is None:
            rows.append([phase, "not_applicable", "—", "—", "—"])
        else:
            rows.append([phase, _md_num(ev["metrics"]["sharpe"], 3), _md_pct(ev["metrics"]["total_return"]), _md_num(ev["turnover"]["annual_one_way_turnover"], 1), _md_num(ev["counts"]["n_fills"])])
    lines.append(md_table(["相位（UTC 小时）", "净夏普", "累计收益", "年化单边换手", "成交笔数"], rows))
    lines.append("")
    lines.append("## 4. 与三条参照的严格机制正交性（基准档日收益 |ρ|，K31A-22）")
    lines.append("")
    rows = [
        ["`p29_q3_best_5y`", " / ".join(f"{g} {_md_num(corr['qv3']['per_group'][g], 3)}" for g in at.GROUPS), _md_num(corr["qv3"]["median_abs"], 4)],
        ["`REGIME_D`", " / ".join(f"{g} {_md_num(corr['regime_d']['per_group'][g], 3)}" for g in at.GROUPS), _md_num(corr["regime_d"]["median_abs"], 4)],
        ["`p26_t3_5y`", _md_num(corr["t3_5y"]["rho"], 3), _md_num(corr["t3_5y"]["abs"], 4)],
    ]
    lines.append(md_table(["参照", "逐集成组 ρ", "\\|ρ\\|（三组中位 / 单序列）"], rows))
    lines.append("")
    lines.append("## 5. 账务恒等式与成交统计（基准档）")
    lines.append("")
    c = base["counts"]
    rows = [
        ["决策点数", str(c.get("n_decisions"))], ["指令数", str(c.get("n_orders"))], ["成交笔数", str(c.get("n_fills"))],
        ["缺线顺延次数", str(c.get("n_deferred"))], ["缺线强平笔数", str(c.get("n_stale_closes"))],
        ["价格损益", _md_num(base["pnl"]["sum_price_pnl"], 4)], ["资金费净额", _md_num(base["pnl"]["sum_funding"], 4)],
        ["手续费", _md_num(base["pnl"]["sum_fees"], 4)], ["期末浮动损益", _md_num(base["pnl"]["unrealized_end"], 4)],
        ["净损益", _md_num(base["pnl"]["net"], 4)], ["恒等式误差", f"`{base['identity_error']:.3e}`"],
        ["目标杠杆最大值", _md_num(base["max_target_leverage"], 3)], ["盯市杠杆最大值", _md_num(base["max_mtm_leverage"], 3)],
    ]
    lines.append(md_table(["项目", "值"], rows, left=1))
    lines.append("")
    return "\n".join(lines) + "\n"


def run_one(
    run_id: str, cfg: dict[str, Any], dense: at.DenseData, pools: at.MonthlyPools, market: dict[str, np.ndarray],
    premium: np.ndarray | None, outputs_root: Path, reports_root: Path, reports_dir: Path, console=print,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    strategy = ps.build_strategy(cfg, dense, pools, market=market, premium=premium)
    pack = pe.run_strategy(dense, strategy, start=pe.WINDOW_START, end=pe.WINDOW_END, phases=pe.PHASES)
    q3, regime, t3 = load_q3(reports_root), load_regime_d(reports_root), load_t3(outputs_root, reports_root)
    base = pack["levels"][pe.BASE_TAG]
    corr = correlations(base["daily_dates"], np.asarray(base["daily_returns"], dtype=np.float64), q3, regime, t3)
    extra: dict[str, Any] = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "daily_dates": base["daily_dates"],
    }
    summary = summarize_run(cfg, pack, corr, extra)
    run_dir = reports_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    at.write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(render_run_md(summary), encoding="utf-8", newline="\n")
    # 明细写到 outputs/p31a_pillars/<id>/（只写 p31a_*）
    detail_dir = outputs_root / "p31a_pillars" / run_id
    detail_dir.mkdir(parents=True, exist_ok=True)
    pack["ledger"].write_parquet(detail_dir / "ledger.parquet")
    pack["fills"].write_parquet(detail_dir / "fills.parquet")
    console(
        f"[pillars] {run_id}: sharpe08={base['metrics']['sharpe']:.3f} sharpe15={pack['levels'][pe.STRESS_TAG]['metrics']['sharpe']:.3f} "
        f"maker={pack['levels'][pe.MAKER]['metrics']['sharpe']:.3f} early={base['segments']['early_era']['sharpe']:.3f} "
        f"recent={base['segments']['recent_era']['sharpe']:.3f} mdd={base['metrics']['max_drawdown']:.3f} "
        f"turn={base['turnover']['annual_one_way_turnover']:.1f}x rho_q3={corr['qv3']['median_abs']:.3f} "
        f"rho_rg={corr['regime_d']['median_abs']:.3f} rho_t3={corr['t3_5y']['abs']:.3f} ({time.perf_counter() - t0:.1f}s)"
    )
    return summary


# --------------------------------------------------------------------------------------
# 触发判定（K_NEW_PILLAR31A，11 项）
# --------------------------------------------------------------------------------------
def build_trigger(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    runs: dict[str, Any] = {}
    passed_ids: list[str] = []
    for run_id in CANDIDATE_ORDER:
        if run_id not in summaries:
            continue
        s = summaries[run_id]
        levels = s["levels"]
        base = levels[pe.BASE_TAG]
        maker = levels[pe.MAKER]
        stress = levels[pe.STRESS_TAG]
        early = base["segments"]["early_era"]["sharpe"]
        recent = base["segments"]["recent_era"]["sharpe"]
        mdd = base["metrics"]["max_drawdown"]
        turnover = base["turnover"]["annual_one_way_turnover"]
        corr = s["correlations"]
        checks: dict[str, Any] = {}

        def add(key: str, value: float, op: str, threshold: float, box: dict[str, Any] = checks) -> None:
            ok = bool(value >= threshold) if op == ">=" else bool(value <= threshold)
            box[key] = {"value": float(value), "op": op, "threshold": float(threshold), "passed": ok}

        add("sharpe_5y_08_ge", base["metrics"]["sharpe"], ">=", THRESHOLDS["sharpe_5y_08_ge"])
        add("sharpe_5y_15_ge", stress["metrics"]["sharpe"], ">=", THRESHOLDS["sharpe_5y_15_ge"])
        add("sharpe_5y_touch_maker_ge", maker["metrics"]["sharpe"], ">=", THRESHOLDS["sharpe_5y_touch_maker_ge"])
        add("sharpe_early_08_ge", early, ">=", THRESHOLDS["sharpe_early_08_ge"])
        add("sharpe_recent_08_ge", recent, ">=", THRESHOLDS["sharpe_recent_08_ge"])
        add("max_drawdown_le", mdd, ">=", -THRESHOLDS["max_drawdown_le"])  # max_drawdown >= -0.18
        checks["max_drawdown_le"]["threshold"] = -THRESHOLDS["max_drawdown_le"]
        add("max_turnover", turnover, "<=", THRESHOLDS["max_turnover"])
        add("max_abs_rho_qv3", corr["qv3"]["median_abs"], "<=", THRESHOLDS["max_abs_rho_qv3"])
        add("max_abs_rho_regime_d", corr["regime_d"]["median_abs"], "<=", THRESHOLDS["max_abs_rho_regime_d"])
        add("max_abs_rho_t3_5y", corr["t3_5y"]["abs"], "<=", THRESHOLDS["max_abs_rho_t3_5y"])
        add("max_identity_err", s["identity_error_max"], "<=", THRESHOLDS["max_identity_err"])
        n_passed = sum(1 for c in checks.values() if c["passed"])
        passed = n_passed == len(checks)
        runs[run_id] = {
            "family": s["meta"]["family"], "checks": checks, "n_passed": int(n_passed), "passed": bool(passed),
            "sharpe_5y_08": float(base["metrics"]["sharpe"]),
        }
        if passed:
            passed_ids.append(run_id)
    best = None
    if passed_ids:
        best = max(passed_ids, key=lambda rid: (runs[rid]["sharpe_5y_08"], -CANDIDATE_ORDER.index(rid)))
    return {
        "meta": {
            "phase": "phase31a", "track": "track2_new_pillars", "gate": "K_NEW_PILLAR31A", "sealed_from": SEALED_FROM,
            "window": [pe.WINDOW_START.isoformat(), pe.WINDOW_END.isoformat()], "n_days": pe.N_DEV_DAYS, "base_tag": pe.BASE_TAG,
        },
        "thresholds": THRESHOLDS,
        "runs": runs,
        "n_candidates": len(runs),
        "passed_ids": passed_ids,
        "new_pillar_best": best,
    }


def render_trigger_md(trigger: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Phase 31A Track 2 · `K_NEW_PILLAR31A` 机械判定（trigger）")
    lines.append("")
    lines.append(
        f"- 窗口 `{trigger['meta']['window'][0]}` ~ `{trigger['meta']['window'][1]}`（{trigger['meta']['n_days']} 天）；基准档 `{trigger['meta']['base_tag']}`；"
        f"封存起点 `{trigger['meta']['sealed_from']}`。"
    )
    lines.append(f"- 通过全部 11 项门槛的候选数：**{len(trigger['passed_ids'])} / {trigger['n_candidates']}**；`New_pillar_best` = `{trigger['new_pillar_best']}`。")
    lines.append("")
    lines.append("## 1. 逐候选检查（11 项）")
    lines.append("")
    keys = [
        ("sharpe_5y_08_ge", "5y 0.08% 夏普", "≥"), ("sharpe_5y_15_ge", "5y 0.15% 夏普", "≥"),
        ("sharpe_5y_touch_maker_ge", "5y Maker 夏普", "≥"), ("sharpe_early_08_ge", "早期 0.08% 夏普", "≥"),
        ("sharpe_recent_08_ge", "近期 0.08% 夏普", "≥"), ("max_drawdown_le", "最大回撤", "≥"),
        ("max_turnover", "年化单边换手", "≤"), ("max_abs_rho_qv3", "\\|ρ\\| Q_v3", "≤"),
        ("max_abs_rho_regime_d", "\\|ρ\\| REGIME_D", "≤"), ("max_abs_rho_t3_5y", "\\|ρ\\| T3_5y", "≤"),
        ("max_identity_err", "恒等式误差", "≤"),
    ]
    header = ["候选"] + [label for _, label, _ in keys] + ["通过"]
    rows = []
    for run_id, block in trigger["runs"].items():
        row = [f"`{run_id}`"]
        for key, _, _ in keys:
            c = block["checks"][key]
            mark = "✓" if c["passed"] else "✗"
            row.append(f"{_md_num(c['value'], 3)} {mark}")
        row.append(f"{block['n_passed']} / {len(block['checks'])}")
        rows.append(row)
    lines.append(md_table(header, rows))
    lines.append("")
    lines.append("## 2. 阈值")
    lines.append("")
    rows = []
    for key, label, op in keys:
        th = trigger["thresholds"].get(key)
        if key == "max_drawdown_le":
            rows.append([label, "最大回撤 ≥ -0.18（即回撤 ≤ 18.0%）"])
        elif key == "max_identity_err":
            rows.append([label, f"{op} {th:.1e}"])
        else:
            rows.append([label, f"{op} {_md_num(th, 4)}"])
    lines.append(md_table(["检查", "阈值"], rows))
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 31A Track 2：8 个新支柱候选 5 年零调参盲筛")
    parser.add_argument("--outputs-root", required=True, help="只读既有面板的 outputs 根目录（主仓库）")
    parser.add_argument("--reports-root", default=None, help="只读参照报告根目录（缺省 = outputs-root 的同级 reports）")
    parser.add_argument("--reports-dir", default="reports/alpha_lab/phase31a_pillars", help="本报告落盘目录（相对仓库根）")
    parser.add_argument("--configs-dir", default="configs/alpha_lab", help="8 份配置目录（相对仓库根）")
    parser.add_argument("--only", default=None, help="只跑指定候选（调试用；正式运行不传）")
    parser.add_argument("--no-trigger", action="store_true", help="只写单场 summary，不生成 trigger（调试用）")
    args = parser.parse_args(argv)
    outputs_root = Path(args.outputs_root).resolve()
    reports_root = Path(args.reports_root).resolve() if args.reports_root else outputs_root.parent / "reports"
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = REPO_ROOT / reports_dir
    configs_dir = Path(args.configs_dir)
    if not configs_dir.is_absolute():
        configs_dir = REPO_ROOT / configs_dir
    t0 = time.perf_counter()
    dense = pe.read_5y_dense(outputs_root)
    pools = at.build_monthly_pools(dense, pe.WINDOW_START, datetime(2026, 5, 1, tzinfo=UTC))
    market = {
        "btc_iv_rv_spread": pe.read_market_grid(outputs_root, dense, rel="p23_dev_batch2_panel/market_1h.parquet", column="btc_iv_rv_spread", name="market_1h"),
        "eth_btc_dvol_spread": pe.read_market_grid(outputs_root, dense, rel="p29_dev_batch3_panel/macro_1h.parquet", column="eth_btc_dvol_spread", name="macro_1h"),
    }
    premium = pe.read_premium_grid(outputs_root, dense)
    print(f"[pillars] 面板 {dense.n_symbols} 合约 × {dense.n_hours} 小时，{len(pools.pools)} 个月度币池（{time.perf_counter() - t0:.1f}s）")
    ids = [args.only] if args.only else list(CANDIDATE_ORDER)
    summaries: dict[str, dict[str, Any]] = {}
    for run_id in ids:
        cfg_path = configs_dir / f"{run_id}.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"未找到候选配置：{cfg_path.as_posix()}")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("run_id") != run_id:
            raise ValueError(f"配置 {cfg_path.name} 的 run_id 与文件名不一致：{cfg.get('run_id')!r}")
        summaries[run_id] = run_one(run_id, cfg, dense, pools, market, premium, outputs_root, reports_root, reports_dir)
    if not args.only and not args.no_trigger:
        trigger = build_trigger(summaries)
        reports_dir.mkdir(parents=True, exist_ok=True)
        at.write_json(reports_dir / "trigger.json", trigger)
        (reports_dir / "trigger.md").write_text(render_trigger_md(trigger), encoding="utf-8", newline="\n")
        print(f"[pillars] trigger: passed={len(trigger['passed_ids'])}/{trigger['n_candidates']} best={trigger['new_pillar_best']}")
    print(f"[pillars] 完成（{time.perf_counter() - t0:.1f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
