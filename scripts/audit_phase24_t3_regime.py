#!/usr/bin/env python
"""阶段二十四 Track 2 的只读体检与触发判据读数（docs/PHASE24_REGISTER.md 第 3.5 / 4.3 节，口径 K15 / K16）。

两个只读子命令（都拒绝覆盖已存在的报告）：
* 缺省：分支柱因果三分位体检 → ``reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}``。
  读已入库的纯规则参照 ``p23_ref_t3_dev`` 的逐小时账本（按阶段五的口径重算各支柱日收益：当日损益 / 前一日收盘总权益）
  与市场级面板，对 4 个 A 类因果滚动分位指标与已锁定的 ``R0_DEF`` 合成得分 ``R_t``，把每个决策日分到低 ``[0, 1/3)`` /
  中 ``[1/3, 2/3)`` / 高 ``[2/3, 1]`` 三桶（合成得分另分一次），输出每根支柱（总账户 / CTA / Carry / OI_Rev）的
  年化夏普（日均值 / 日样本标准差 × √365）、日均 bps 与累计收益。**纯只读诊断：任何规则符号都不因此改写，严禁看表反调。**
* ``--trigger RUN [RUN...]``：写入触发判据读数 → ``reports/portfolio/phase24_t3_regime/trigger.json``（口径 K16）。
  对参照 ``p23_ref_t3_dev`` 逐场算：0.08% 档净夏普增量（> +0.03）、日线最大回撤恶化（<= 0.5 个百分点）、
  0.15% 档净夏普增量（> 0）；三式同时成立才过线，两场都过线时 ``track2_best`` 取 0.08% 档增量较大的一场。
  数字一律取各场 ``summary.json`` 成本档行里流水线算好的值，不另行重算。

用法：
    uv run python scripts/audit_phase24_t3_regime.py
    uv run python scripts/audit_phase24_t3_regime.py --trigger p24_t3_reg_cta p24_t3_reg_dir
    uv run python scripts/audit_phase24_t3_regime.py --smoke-test   # 合成数据冒烟，写到临时目录
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry import report as cr  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.portfolio import regime as rg  # noqa: E402
from src.portfolio import tri_pillar as tp  # noqa: E402

AUDIT_DIR = "reports/portfolio/phase24_t3_regime"
AUDIT_MD, AUDIT_JSON = "pillar_regime_audit.md", "pillar_regime_audit.json"
TRIGGER_JSON = "trigger.json"
REFERENCE = "p23_ref_t3_dev"
LEDGER_CSV = Path("outputs/p23_ref_t3_dev/hourly_ledger.csv")
CONFIG_SNAPSHOT = Path("reports/portfolio/p23_ref_t3_dev/config_snapshot.yaml")
WINDOW_START, WINDOW_END = date(2023, 12, 1), date(2026, 5, 31)
N_WINDOW_DAYS = 913  # 2023-12-01 ~ 2026-05-31（纯开发窗）
TS_FORMAT = "%Y-%m-%dT%H:%M:%S%.f%z"  # 账本 CSV 的时间戳格式（polars 写出的带毫秒与 +0000 偏移）
FORMULA_VERSION = (
    "R0_DEF v1（阶段二十三登记第 3.2 (B) 节锁定的因果公式：365 天窗口 / 最少 90 个观测 / 最少 2 个参与指标 / 中性 0.5 / "
    "DefiLlama 滞后 T−1 / m = clip(0.50 + R, 0.50, 1.00)；阶段二十四口径 K14 / K15）"
)
BUCKETS: tuple[str, ...] = ("low", "mid", "high")
BUCKET_LABELS: dict[str, str] = {"low": "低 [0, 1/3)", "mid": "中 [1/3, 2/3)", "high": "高 [2/3, 1]", "na": "无分位 / 中性"}
PILLARS: tuple[str, ...] = ("total", "cta", "carry", "oi")  # total 另算（权益比），其余走 daily_pillar_returns
PILLAR_LABELS: dict[str, str] = {"total": "总账户", "cta": "CTA", "carry": "Carry", "oi": "OI_Rev"}
TIER_BASE, TIER_STRESS = 0.0008, 0.0015  # 0.08% 基准档与 0.15% 压力档（成本档行的 cost_one_way）
TRIGGER_TEXT = "delta_sharpe_008 > 0.03 且 mdd_worsening <= 0.005 且 delta_sharpe_015 > 0（K16：三式同时成立才过线）"
INDICATOR_LABELS: dict[str, str] = {
    "stable_mcap_chg_30d": "稳定币市值 30 日变化（+）", "btc_iv_rv_spread": "BTC IV−RV 利差（+）",
    "btc_dvol_chg_24h": "BTC DVOL 24H 变化（+）", "cb_btc_vol_share_24h": "Coinbase 成交占比（−）",
}


# --------------------------------------------------------------------------------------
# 输入
# --------------------------------------------------------------------------------------
def initial_equity(snapshot: Path) -> float:
    """参照运行的初始净值（config_snapshot.yaml 的 carry.account.initial_equity）。"""
    cfg = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
    return float(cfg["config"]["carry"]["account"]["initial_equity"])


AuditWindow = tuple[date, date, int]  # (体检窗起点, 终点, 天数)


def pillar_daily(ledger: pl.DataFrame, equity0: float, *, expect_full: bool = True, window: AuditWindow | None = None) -> pl.DataFrame:
    """逐小时账本 → 各支柱日收益（:func:`src.portfolio.tri_pillar.daily_pillar_returns`，与流水线同一口径），截到体检窗。

    总账户的日收益 = 当日收盘权益 / 前一日收盘权益 − 1（首日的前值取初始净值，与 ``vol_parity_block`` 同一口径）。
    ``window`` 缺省是阶段二十四的纯开发窗（2023-12-01 ~ 2026-05-31，913 天）；阶段二十六的 5 年体检另给窗口。"""
    start, end, n_days = window or (WINDOW_START, WINDOW_END, N_WINDOW_DAYS)
    stamps = ledger["timestamp"]
    if stamps.dtype == pl.String:
        stamps = stamps.str.to_datetime(format=TS_FORMAT, time_unit="ms", time_zone="UTC")
    daily = tp.daily_pillar_returns(stamps, ledger["equity"].to_numpy(), ledger, initial_equity=equity0, pillars=PILLARS[1:])
    daily = daily.with_columns(
        ((pl.col("equity") / pl.col("equity").shift(1).fill_null(equity0)) - 1.0).alias("total_ret")
    ).filter((pl.col("date") >= start) & (pl.col("date") <= end))
    if expect_full and daily.height != n_days:
        raise ValueError(f"参照账本的日收益只有 {daily.height} 天，预期 {n_days} 天（{start} ~ {end}）")
    return daily


def decision_scores(market: pl.DataFrame) -> pl.DataFrame:
    """市场级面板 → 每个决策日（00:00 UTC 记录）的逐指标因果百分位与 R0_DEF 合成得分（与 regime_scale 同一套内部计算）。"""
    detail, score = rg.regime_detail(market), rg.regime_score(market)
    epoch = detail["timestamp_ms"]
    at00 = (epoch % rg.MS_PER_DAY) // rg.MS_PER_HOUR == 0  # 决策日的 00:00 UTC 记录（与体检口径同一取样小时）
    days = (epoch[at00] // rg.MS_PER_DAY).astype(np.int64)  # 绝对 UTC 日序（1970-01-01 起算）
    stamps = [date(1970, 1, 1) + timedelta(days=int(day)) for day in days]
    return pl.DataFrame(
        {
            "date": pl.Series(stamps, dtype=pl.Date),
            **{name: detail[name][at00] for name, _ in rg.REGIME_INDICATORS},
            "score": score["score"][at00],
            "n_active": score["n_active"][at00],
        }
    ).sort("date")


# --------------------------------------------------------------------------------------
# 分桶与统计（口径 K15）
# --------------------------------------------------------------------------------------
def bucket_of(percentile: float) -> str:
    """``[0, 1/3)`` / ``[1/3, 2/3)`` / ``[2/3, 1]``；无因果分位（NaN）记 ``na``，绝不静默丢弃。"""
    if not math.isfinite(percentile):
        return "na"
    if percentile < 1.0 / 3.0:
        return "low"
    if percentile < 2.0 / 3.0:
        return "mid"
    return "high"


def score_bucket_of(score: float) -> str:
    """合成得分 ``R_t`` 的分桶：中性 0.5（参与指标不足 2 个）或缺失 → ``na`` 桶，其余同 :func:`bucket_of`。"""
    if not math.isfinite(score) or abs(score - rg.REGIME_NEUTRAL) < 1e-12:
        return "na"
    return bucket_of(score)


def bucket_stats(returns: np.ndarray) -> dict[str, Any]:
    """一个桶的日收益统计：天数、年化夏普（日均值 / 样本标准差 × √365）、日均 bps、累计收益（复利）。"""
    n = int(returns.size)
    if n == 0:
        return {"n_days": 0, "sharpe": None, "mean_bps": None, "total_return": None}
    std = float(returns.std(ddof=1)) if n >= 2 else 0.0
    mean = float(returns.mean())
    return {
        "n_days": n,
        "sharpe": mean / std * math.sqrt(365.0) if n >= 2 and std > 0.0 else None,
        "mean_bps": mean * 1e4,
        "total_return": float(np.prod(1.0 + returns) - 1.0),
    }


def build_audit(
    daily: pl.DataFrame, market: pl.DataFrame, meta: dict[str, Any], *, window: AuditWindow | None = None, reference: str = REFERENCE, title: str = "阶段二十四 Track 2",
) -> tuple[str, dict[str, Any]]:
    """体检正文：Markdown 与 JSON（同一份数据的两种读法）。``window`` / ``reference`` / ``title`` 缺省是阶段二十四的取值（入库报告逐字节复现）。"""
    start, end, _ = window or (WINDOW_START, WINDOW_END, N_WINDOW_DAYS)
    scores = decision_scores(market)
    missing = daily.join(scores.select("date"), on="date", how="anti")
    if missing.height:
        raise ValueError(f"{missing.height} 个决策日在市场级面板里没有 00:00 UTC 记录（如 {missing['date'][0]}）：拒绝静默丢天")
    scores = scores.join(daily.select("date"), on="date", how="semi")  # 市场面板可能覆盖预热段：只留体检窗内的决策日
    values = {name: scores[name].to_numpy() for name, _ in rg.REGIME_INDICATORS}
    score_values = scores["score"].to_numpy()
    factors: list[dict[str, Any]] = []
    for name, sign in rg.REGIME_INDICATORS:
        masks = {b: np.asarray([bucket_of(p) == b for p in values[name]], dtype=bool) for b in (*BUCKETS, "na")}
        factors.append({
            "kind": "indicator", "name": name, "sign": sign, "label": INDICATOR_LABELS[name],
            "buckets": {pillar: {bucket: bucket_stats(daily[f"{pillar}_ret"].to_numpy()[mask]) for bucket, mask in masks.items()}
                        for pillar in PILLARS},
        })
    masks = {b: np.asarray([score_bucket_of(s) == b for s in score_values], dtype=bool) for b in (*BUCKETS, "na")}
    factors.append({
        "kind": "composite", "name": "r0_def_score", "sign": 1.0, "label": "R0_DEF 合成得分 R_t",
        "buckets": {pillar: {bucket: bucket_stats(daily[f"{pillar}_ret"].to_numpy()[mask]) for bucket, mask in masks.items()}
                    for pillar in PILLARS},
    })
    neutral_days = int((scores["n_active"].to_numpy() < rg.REGIME_MIN_ACTIVE).sum())
    return markdown(factors, meta, neutral_days, int(scores.height), window=window, reference=reference, title=title), {
        "formula_version": FORMULA_VERSION,
        "window": {"start": start.isoformat(), "end": end.isoformat(), "n_days": int(daily.height)},
        "meta": meta, "n_decision_days": int(scores.height),
        "n_neutral_days": neutral_days,  # 合成得分取中性 0.5（参与指标 < 2）的决策日数
        "bucket_rule": "low [0, 1/3) / mid [1/3, 2/3) / high [2/3, 1]；na = 无因果分位（窗口不足 90 个观测或当日缺值）或合成得分取中性 0.5",
        "read_only_note": "纯只读诊断：本表不构成任何规则符号改写或调参依据（严禁事后看表反调）。",
        "factors": factors,
    }


def markdown(
    factors: list[dict[str, Any]], meta: dict[str, Any], neutral_days: int, n_days: int, *, window: AuditWindow | None = None,
    reference: str = REFERENCE, title: str = "阶段二十四 Track 2",
) -> str:
    start, end, span = window or (WINDOW_START, WINDOW_END, N_WINDOW_DAYS)
    header = [
        f"# {title} · 纯规则三支柱的外部因果体制体检（{start} ~ {end}，{span} 天）",
        "",
        f"- 公式版本：{FORMULA_VERSION}",
        f"- 输入：参照 `{reference}` 的逐小时账本（{meta['ledger_rows']:,} 行，初始净值 {meta['initial_equity']:g}，"
        f"日收益按阶段五口径重算：当日损益 / 前一日收盘总权益）+ 市场级面板（{meta['market_rows']:,} 行，"
        f"SHA-256 `{str(meta.get('market_sha256', ''))[:16]}…`）；决策日取样小时 00:00 UTC",
        f"- 覆盖：{n_days} 个决策日全部对上账本日（缺失即报错，不静默丢天）；合成得分取中性 0.5 的决策日 {neutral_days} 天",
        "- 分桶（口径 K15）：低 `[0, 1/3)` / 中 `[1/3, 2/3)` / 高 `[2/3, 1]`；四个指标各自分桶，合成得分 `R_t` 另分一次；"
        "无因果分位或中性得分的日期单独记入「无分位 / 中性」行，绝不静默丢弃",
        "- **纯只读诊断：本表只描述历史，不构成任何规则符号改写或调参依据（严禁事后看表反调）。**",
    ]
    sections: list[cr.Section] = []
    for factor in factors:
        rows: list[tuple[str, ...]] = []
        for bucket in (*BUCKETS, "na"):
            for pillar in PILLARS:
                stats = factor["buckets"][pillar][bucket]
                rows.append((
                    BUCKET_LABELS[bucket], PILLAR_LABELS[pillar], str(stats["n_days"]), cr.fmt(stats["sharpe"], 2),
                    cr.fmt(stats["mean_bps"], 1), cr.fmt(stats["total_return"], 2, pct=True),
                ))
        sections.append(cr.Section(
            f"{factor['label']} × 支柱日收益（决策日 {start} ~ {end}）",
            ("分位桶", "支柱", "天数", "年化夏普", "日均 bps", "累计收益"), tuple(rows),
            note="年化夏普 = 日均值 / 日样本标准差 × √365；日均 bps = 日均值 × 1e4；累计收益按桶内日收益复利。天数不足 2 或样本标准差为 0 时夏普记 -。",
        ))
    return cr.markdown_report(header, sections)


def assert_tables_well_formed(text: str) -> None:
    """每张表每一行的竖线数都与表头相同（与 ``tests/test_phase5_carry.py`` 同一道检查，落盘前自检）。"""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].startswith("| ") and index + 1 < len(lines) and lines[index + 1].startswith("| ---"):
            width, row = lines[index].count("|"), index
            while row < len(lines) and lines[row].startswith("|"):
                assert lines[row].count("|") == width, f"第 {row + 1} 行的列数与表头不一致：{lines[row][:80]}"
                row += 1
            index = row
        else:
            index += 1
    assert not any("\\times" in raw or "&#" in raw for raw in lines), "报告里有未渲染的 LaTeX / HTML 实体"


# --------------------------------------------------------------------------------------
# 触发判据（口径 K16）
# --------------------------------------------------------------------------------------
def tier_metrics(summary: dict[str, Any], tier: float) -> dict[str, Any]:
    """某成本档的流水线指标行（``stress`` 里 ``cost_one_way`` 相等的那一行；数字一律不重算）。"""
    rows = [row for row in summary["stress"] if abs(float(row["cost_one_way"]) - tier) < 1e-12]
    if len(rows) != 1:
        raise ValueError(f"summary.json 的 stress 行里找不到唯一的 {tier:.4%} 档（{len(rows)} 行）")
    return rows[0]


def trigger_entry(summary: dict[str, Any], ref_base: dict[str, Any], ref_stress: dict[str, Any]) -> dict[str, Any]:
    base, stress = tier_metrics(summary, TIER_BASE), tier_metrics(summary, TIER_STRESS)
    delta_008 = float(base["sharpe"]) - float(ref_base["sharpe"])
    delta_015 = float(stress["sharpe"]) - float(ref_stress["sharpe"])
    mdd_change = float(base["max_drawdown"]) - float(ref_base["max_drawdown"])  # 负 = 更深（更差）
    mdd_worsening = max(float(ref_base["max_drawdown"]) - float(base["max_drawdown"]), 0.0)
    conditions = {
        "delta_sharpe_008_gt_0.03": bool(delta_008 > 0.03),
        "mdd_worsening_le_0.005": bool(mdd_worsening <= 0.005),
        "delta_sharpe_015_gt_0": bool(delta_015 > 0.0),
    }
    return {
        "sharpe_008": float(base["sharpe"]), "delta_sharpe_008": delta_008,
        "sharpe_015": float(stress["sharpe"]), "delta_sharpe_015": delta_015,
        "max_drawdown": float(base["max_drawdown"]), "max_drawdown_change": mdd_change, "mdd_worsening": mdd_worsening,
        "total_return": float(base["total_return"]),
        "conditions": conditions,
        "passed": bool(all(conditions.values())),
    }


def build_trigger(reference_dir: Path, run_ids: list[str], *, reports_root: Path | None = None) -> dict[str, Any]:
    """各场 ``summary.json`` → 触发判据读数；``reports_root`` 缺省是仓里的 ``reports/portfolio``（冒烟时指向合成目录）。"""
    reports_root = REPO_ROOT / "reports" / "portfolio" if reports_root is None else reports_root
    ref_summary = json.loads((reference_dir / "summary.json").read_text(encoding="utf-8"))
    ref_base, ref_stress = tier_metrics(ref_summary, TIER_BASE), tier_metrics(ref_summary, TIER_STRESS)
    runs = {}
    for run_id in run_ids:
        path = reports_root / run_id / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"触发判据：找不到 {path}（先跑正式回放）")
        runs[run_id] = trigger_entry(json.loads(path.read_text(encoding="utf-8")), ref_base, ref_stress)
    passing = [run_id for run_id, entry in runs.items() if entry["passed"]]
    best = max(passing, key=lambda run_id: runs[run_id]["delta_sharpe_008"]) if passing else None
    return {
        "reference": REFERENCE,
        "caliber": TRIGGER_TEXT,
        "tiers": {"base": "0.0800%", "stress": "0.1500%"},
        "reference_metrics": {
            "sharpe_008": float(ref_base["sharpe"]), "sharpe_015": float(ref_stress["sharpe"]),
            "max_drawdown": float(ref_base["max_drawdown"]), "total_return": float(ref_base["total_return"]),
        },
        "runs": runs,
        "track2_best": best,
    }


# --------------------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------------------
def smoke_inputs() -> tuple[pl.DataFrame, pl.DataFrame, float, dict[str, Any]]:
    """合成冒烟输入：确定性噪声的逐小时账本与市场级面板（数值无研究含义，只验证流程；账本与面板同一小时轴）。"""
    rng = np.random.default_rng(15)
    n_hours, equity0 = (N_WINDOW_DAYS + 400) * 24, 1.0  # 预热 400 天 + 体检窗，账本与面板同轴
    start = datetime.combine(WINDOW_START - timedelta(days=400), datetime.min.time(), tzinfo=timezone.utc)
    market = rg.synthetic_market(start, n_hours)
    stamps = pl.Series([start + timedelta(hours=h) for h in range(n_hours)], dtype=pl.Datetime("ms", "UTC"))
    flows = {name: rng.standard_normal(n_hours) * 1e-4 for name in (
        "cta_realized_pnl", "cta_funding_pnl", "cta_fees", "cta_unrealized", "carry_realized_pnl", "carry_funding_pnl",
        "carry_fees_spot", "carry_fees_perp", "carry_unrealized", "oi_realized_pnl", "oi_funding_pnl", "oi_fees", "oi_unrealized",
    )}
    ledger = pl.DataFrame({"timestamp": stamps, "equity": equity0 + np.cumsum(sum(flows.values())), **flows})
    meta = {"ledger_rows": int(ledger.height), "initial_equity": equity0, "market_rows": int(market.height),
            "market_sha256": "0" * 64, "source": "synthetic"}
    return ledger, market, equity0, meta


def smoke_summaries(folder: Path, run_ids: list[str]) -> Path:
    """合成冒烟的参照与各场 summary.json（stress 行只有 0.08% / 0.15% 两档；数值无研究含义）。"""
    def summary(sharpe_008: float, sharpe_015: float, mdd: float) -> dict[str, Any]:
        return {"stress": [
            {"cost_one_way": TIER_BASE, "sharpe": sharpe_008, "max_drawdown": mdd, "total_return": 0.5},
            {"cost_one_way": TIER_STRESS, "sharpe": sharpe_015, "max_drawdown": mdd - 0.004, "total_return": 0.45},
        ]}
    reference = folder / REFERENCE
    reference.mkdir(parents=True)
    (reference / "summary.json").write_text(json.dumps(summary(1.20, 1.05, -0.13)), encoding="utf-8")
    for index, run_id in enumerate(run_ids):
        target = folder / run_id
        target.mkdir(parents=True)
        (target / "summary.json").write_text(json.dumps(summary(1.24 + 0.01 * index, 1.02 + 0.02 * index, -0.126)), encoding="utf-8")
    return folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十四 Track 2：纯规则三支柱的外部体制体检与触发判据（只读）")
    parser.add_argument("--reports-dir", default=AUDIT_DIR, help="报告目录（缺省 reports/portfolio/phase24_t3_regime）")
    parser.add_argument("--ledger", default=str(REPO_ROOT / LEDGER_CSV), help="参照运行的逐小时账本 CSV")
    parser.add_argument("--market", default=str(REPO_ROOT / rg.MARKET_PANEL), help="市场级面板 Parquet（读入前硬断言封存）")
    parser.add_argument("--snapshot", default=str(REPO_ROOT / CONFIG_SNAPSHOT), help="参照运行的配置快照（读初始净值）")
    parser.add_argument("--trigger", nargs="+", metavar="RUN_ID", help="写入触发判据读数 trigger.json（给正式运行的 run_id 列表）")
    parser.add_argument("--reference-dir", default=str(REPO_ROOT / "reports" / "portfolio" / REFERENCE), help="参照运行的报告目录")
    parser.add_argument("--smoke-test", action="store_true", help="合成数据冒烟：全部写到临时目录，不读任何真实文件")
    args = parser.parse_args(argv)
    if args.smoke_test:
        reports_dir = Path(tempfile.mkdtemp(prefix="p24_t3_regime_smoke_"))
        if args.trigger:  # 冒烟模式连参照与各场汇总一起合成，不碰任何真实报告
            reports_root = Path(tempfile.mkdtemp(prefix="p24_t3_regime_smoke_runs_"))
            reference_dir = smoke_summaries(reports_root, args.trigger) / REFERENCE
        else:
            ledger, market, equity0, meta = smoke_inputs()
            daily = pillar_daily(ledger, equity0, expect_full=False)
    elif args.trigger:
        reports_dir, reference_dir, reports_root = Path(args.reports_dir), Path(args.reference_dir), None
    else:
        reports_dir = Path(args.reports_dir)
        equity0 = initial_equity(Path(args.snapshot))
        ledger_path = Path(args.ledger)
        if not ledger_path.is_file():
            raise SystemExit(f"找不到参照账本 {ledger_path}（先跑 {REFERENCE}）")
        ledger = pl.read_csv(ledger_path)
        daily = pillar_daily(ledger, equity0)
        market = rg.load_market_panel(Path(args.market))
        meta = {
            "ledger_rows": int(ledger.height), "initial_equity": equity0, "market_rows": int(market.height),
            "market_sha256": rg.file_identity(Path(args.market))["sha256"], "ledger": str(ledger_path),
            "market_panel": str(Path(args.market)), "reference": REFERENCE,
        }
    if args.trigger:
        target = reports_dir / TRIGGER_JSON
        if target.exists():
            raise SystemExit(f"拒绝覆盖已存在的报告：{target}（触发判据只读一次）")
        payload = build_trigger(reference_dir, args.trigger, reports_root=reports_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"触发判据已写入 {target}：track2_best = {payload['track2_best']}")
        for run_id, entry in payload["runs"].items():
            print(
                f"  {run_id}: ΔSharpe(0.08%) = {entry['delta_sharpe_008']:+.4f}, ΔSharpe(0.15%) = {entry['delta_sharpe_015']:+.4f}, "
                f"MDD 恶化 = {entry['mdd_worsening']:.4%} → {'过线' if entry['passed'] else '不过线'}"
            )
        return 0
    md_path, json_path = reports_dir / AUDIT_MD, reports_dir / AUDIT_JSON
    if md_path.exists() or json_path.exists():
        raise SystemExit(f"拒绝覆盖已存在的报告：{md_path} / {json_path}（体检只读一次）")
    text, payload = build_audit(daily, market, meta)
    assert_tables_well_formed(text)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8")
    json_path.write_text(json.dumps(cr.jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"体检报告已写入 {md_path} 与 {json_path}（只读诊断，不构成任何规则改写依据）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
