"""【阶段九 · 横向对比】Part A 纯规则线 2×2 归因封口 + Part B 独立 AI 线首轮六模型对照
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 1.2 / 4.3 / 5 节）。

脚本入口见 ``scripts/compare_phase9.py``。两张报告都不重跑、不重算回测、不调参：

* **Part A** ``reports/portfolio/phase9_rule_2x2/comparison.md`` / ``.json``：T2 / T2_PSVOL / T3_ASVOL / T3 的 2×2 因子表、
  行差 / 列差与交互项 ``(T3 - T3_ASVOL) - (T2_PSVOL - T2)``；``T3_ASVOL`` 是纯对照，不设通过 / 失败判据；
* **Part B** ``reports/indep_ai/phase9_ai_round1/comparison.md`` / ``.json``：B1–B3 + N1–N3 的同台对照、共同日期区块重采样的
  净夏普差、与 ``T3`` 的日收益相关系数及 ``T3`` 亏损区间里的同期表现、三条预登记裁决。

数据来源与分支隔离的唯一例外
----------------------------
入库汇总（``summary.json``）是全部数字的来源。入库文件里没有两样东西：各场纯规则实验的**日收益序列**与**最差自然月**，
而规格书要求与 ``T3`` 的日收益相关系数、共同日期区块重采样和四场的最差自然月。所以本模块另读各场纯规则实验的本地逐日净值
``outputs/<run_id>/daily_nav.csv``（不入库的明细），只取基准成本档那一列，并逐场与入库汇总的天数、期末净值交叉核对
（对不上直接报错）。这是 ``src/indep_ai`` 里唯一出现其他分支 ``reports/`` / ``outputs/`` 路径的模块，AST 隔离测试据此登记。
AI 六组的日收益序列就在各自的入库汇总里（基准档 ``daily_returns``），不需要读明细。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 区块重采样用**循环区块**：每次有放回抽 ``ceil(n / 10)`` 个连续 10 天的日期区块（首尾相接，每个日期被抽中的概率相同），
   截回 ``n`` 天后对每条序列重算净夏普（日线 365 天年化）；七条序列（六组模型 + T3）共用同一组区块，90% 置信区间取
   重采样分布的 5% / 95% 分位；
2. 各 AI 模型进入相关性与重采样的日收益取**中位种子**在基准 0.08% 档的那一条（与主表同一口径），另报三个种子各自与 T3 的相关系数区间；
3. 预登记裁决里的「至少 2/3 种子为正」按基准 0.08% 档逐种子判定，「0.10% 成本下仍为正且日线 MDD ≤ 25%」按 0.10% 档的中位值判定；
4. 「容量过拟合信号」里的「验证 / 扣费夏普」取基准 0.08% 档的中位扣费净夏普（折内验证段只记录验证损失，没有验证夏普）；
   「超过半数折」按全部种子 × 折（每组 36 折次）里 ``best_epoch == 1`` 的占比判定；
5. ``T3`` 回撤期取 T3 日线最大回撤的峰谷区间（峰值为回撤起点的次日）；另按任务书点名报告 2024 Q2 自然季度。参照区间里
   各序列的「区间复利收益」只对日子连续的区间计算——``T3`` 亏损日的日子不连续，只报平均日收益与为正的天数占比。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import REPO_ROOT, UTC
from . import backtester as bt
from .report import RESEARCH_WINDOW_NOTE, clock, fmt, jsonable, md_table, mult, pct, research_window_note, span

RULE_OUT_DIR = "reports/portfolio/phase9_rule_2x2"
AI_OUT_DIR = "reports/indep_ai/phase9_ai_round1"
RULE_DIR = "reports/portfolio"
AI_DIR = "reports/indep_ai"
DETAILS_DIR = "outputs"
COMPARISON_FILES = ("comparison.md", "comparison.json")
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
GATE_1_LABELS = {"passed": "通过", "failed": "未通过", "unknown": "未知"}
DASH = "-"

LEVELS: tuple[tuple[str, float | str], ...] = (
    ("0.0500%", 0.0005), ("0.0800%", 0.0008), ("0.1000%", 0.001), ("0.1500%", 0.0015), ("maker", "maker"),
)
LEVEL_LABELS = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}
BASE_TAG, STRESS_TAG = "0.0800%", "0.1000%"
NAV_COLUMN = "portfolio_0.0008"  # 本地逐日净值里的基准成本档
QUAD_KEYS = ("sharpe", "ann_return", "max_drawdown", "max_drawdown_hourly")
METRIC_KEYS = QUAD_KEYS + ("ann_vol", "calmar", "total_return", "sortino")
RENDERS = (lambda value: fmt(value, 2), pct, pct, pct)
DELTA_LABELS = ("Δ夏普", "Δ年化", "Δ日线MDD", "Δ小时MDD")
PILLARS: tuple[tuple[str, str], ...] = (("cta", "CTA"), ("carry", "Carry"), ("oi", "OI_Rev"))
VOL_SOURCES: tuple[tuple[str, str], ...] = (("account", "`account`（账户总收益）"), ("pillar", "`pillar`（各支柱自身收益）"))
PARAM_SETS: tuple[tuple[str, str], ...] = (("T2", "T2 参数组"), ("T3", "T3 参数组"))
CELL = {("account", "T2"): "T2", ("account", "T3"): "T3_ASVOL", ("pillar", "T2"): "T2_PSVOL", ("pillar", "T3"): "T3"}  # 2×2 的四个格子
EXPECTED_DIFF = {"portfolio.s_vol_source"}  # 「只改波动率来源」的两场之间允许出现的全部差异键
RUN_INFO_KEY = "run.name"  # 运行信息，不算参数差异

BLOCK_DAYS, BOOT_B, BOOT_SEED, BOOT_CONFIDENCE = 10, 1000, 42, 0.90  # 规格书 4.3：10 天区块、B = 1000、种子 42
VALID_SHARPE_FLOOR, VALID_MDD_CEILING = 0.50, 0.25  # 规格书 5.2「有效基线成立」门槛
TABLE_CODES, TCN_CODES = ("B1", "B2", "B3"), ("N1", "N2", "N3")
T3_CODE = "T3"
LOSING_LABEL = "T3 亏损日（日收益 < 0）"  # 日子不连续的参照区间：只报平均日收益与为正的天数占比，不报复利收益
FOCUS_QUARTER = ("2024-04-01", "2024-06-30")  # 任务书第三节第 5 问点名要看的 2024 Q2
PERIODS: tuple[str, ...] = ("2023-12", "2024", "2025", "2026-01~11")


@dataclass(frozen=True)
class RuleRun:
    code: str
    run_id: str
    vol_source: str  # account / pillar
    params: str  # T2 / T3
    change: str


RULE_RUNS: tuple[RuleRun, ...] = (
    RuleRun("T2", "p6_port_t2_tri_pillar_o2", "account", "T2", "阶段六三支柱基线（s_vol 取账户总权益）"),
    RuleRun("T2_PSVOL", "p8_ctrl_t2_pillar_svol", "pillar", "T2", "T2 唯一改动：portfolio.s_vol_source: account → pillar"),
    RuleRun("T3_ASVOL", "p9_ctrl_t3_acct_svol", "account", "T3", "T3 唯一改动：portfolio.s_vol_source: pillar → account（本轮新增）"),
    RuleRun("T3", "p7_port_t3_rp_base", "pillar", "T3", "阶段七纯风险平价对照（portfolio.s_vol_source: pillar）"),
)
AI_RUNS: tuple[tuple[str, str], ...] = (
    ("B1", "p9_ai_b1_ridge"), ("B2", "p9_ai_b2_lgbm"), ("B3", "p9_ai_b3_catboost"),
    ("N1", "p9_ai_n1_tcn30k"), ("N2", "p9_ai_n2_tcn100k"), ("N3", "p9_ai_n3_tcn300k"),
)
SEED_KEYS = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "calmar", "worst_month")
TRAIN_KEYS = ("fold", "best_epoch", "n_epochs", "val_loss", "seconds", "peak_gpu_mb", "peak_rss_mb")


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {path}（该实验尚未运行，或 run_id 不符）")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke"):
        raise ValueError(f"{path} 的汇总来自冒烟测试（合成数据），不能进入对比报告")
    return summary


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def _signed(value: Any, render) -> str:
    """带正号的差值文本：``+0.16`` / ``-0.63%``。"""
    return DASH if _blank(value) else ("+" if value > 0 else "") + render(value)


def _gap(left: Any, right: Any) -> Any:
    return None if _blank(left) or _blank(right) else left - right


def _plain(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _clock(value: Any) -> str:
    return datetime.fromisoformat(str(value)).astimezone(UTC).isoformat()


def _tag(cost: Any) -> str:
    return "maker" if cost == "maker" else f"{float(cost):.4%}"


def _month_returns(dates: list[str], nav: np.ndarray) -> dict[str, float]:
    """逐月复利收益：当月最后一个净值 / 上月最后一个净值 − 1（首月的上期净值取初始净值 1）。"""
    out: dict[str, float] = {}
    base, start = 1.0, 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or dates[i][:7] != dates[start][:7]:
            out[dates[start][:7]] = float(nav[i - 1] / base - 1.0)
            base, start = float(nav[i - 1]), i
    return out


def _daily_returns(nav: np.ndarray) -> np.ndarray:
    return nav / np.concatenate(([1.0], nav[:-1])) - 1.0


def _drawdown_episode(nav: np.ndarray) -> tuple[int, int, float]:
    """日线最大回撤的峰值日、谷值日（下标）与深度。"""
    trough = int(np.argmin(nav / np.maximum.accumulate(nav) - 1.0))
    return int(np.argmax(nav[: trough + 1])), trough, float(nav[trough] / nav[: trough + 1].max() - 1.0)


def _daily_nav(path: Path, summary: dict[str, Any]) -> dict[str, Any] | None:
    """一场纯规则实验的本地逐日净值（基准成本档），与入库汇总交叉核对；文件不在时返回 None。"""
    if not path.exists():
        return None
    frame = pl.read_csv(path, columns=["date", NAV_COLUMN])
    nav = frame[NAV_COLUMN].to_numpy().astype(float)
    metrics, window = summary["metrics"], summary["window"]
    end = 1.0 + float(metrics["total_return"])
    if len(nav) != int(window["n_days"]) or abs(float(nav[-1]) - end) > 1e-9:
        raise ValueError(f"{path.as_posix()} 与入库汇总对不上（天数 {len(nav)} vs {window['n_days']}；期末净值 {nav[-1]!r} vs {end!r}）")
    return {"dates": [str(day) for day in frame["date"].to_list()], "nav": nav}


def _flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten(value, path))
        else:
            out[path] = value
    return out


def config_diff(root: Path, base: RuleRun, other: RuleRun) -> dict[str, Any]:
    """两场入库配置快照（``config_snapshot.yaml`` 的 ``config`` 段，即锁定的原始配置）的逐键差异。

    ``changed``：两边都写明但取值不同的键（基线值 → 本实验值）；``only_one_side``：只有一边写明的键（另一边的快照早于该键）。
    运行信息类的 ``run.name`` 不计。
    """
    def flat(run: RuleRun) -> dict[str, Any]:
        snapshot = yaml.safe_load((root / RULE_DIR / run.run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))
        return _flatten(snapshot["config"])

    left, right = flat(base), flat(other)
    changed = {key: [left[key], right[key]] for key in sorted(left.keys() & right.keys()) if left[key] != right[key] and key != RUN_INFO_KEY}
    return {"changed": changed, "only_one_side": sorted(key for key in left.keys() ^ right.keys() if key != RUN_INFO_KEY)}


def load_rule_run(run: RuleRun, root: Path) -> dict[str, Any]:
    """一场纯规则实验：入库汇总里的基准档指标、5 档成本、支柱损益 / 风险贡献与分年度净值，外加本地补算的最差自然月。"""
    summary = _read_summary(root / RULE_DIR / run.run_id / "summary.json")
    recorded = (summary.get("vol_parity") or {}).get("s_vol_source")
    if recorded is not None and recorded != run.vol_source:
        raise ValueError(f"{run.run_id} 入库汇总里的 s_vol_source 是 {recorded}，与 2×2 表登记的 {run.vol_source} 不符")
    parity = summary.get("vol_parity") or {}
    levels: dict[str, Any] = {}
    for row in list(summary["stress"]) + [summary["maker_stress"]]:
        levels[_tag(row["cost_one_way"] if row.get("tag") != "maker" else "maker")] = {key: row.get(key) for key in METRIC_KEYS}
    daily = _daily_nav(root / DETAILS_DIR / run.run_id / "daily_nav.csv", summary)
    months = _month_returns(daily["dates"], daily["nav"]) if daily else {}
    worst = min(months, key=months.get) if months else None
    return {
        "code": run.code, "run_id": run.run_id, "vol_source": run.vol_source, "params": run.params, "change": run.change,
        "config_line": summary["config_line"], "window": dict(summary["window"]),
        "metrics": {key: summary["metrics"].get(key) for key in METRIC_KEYS},
        "levels": levels,
        "pillars": {
            name: {
                "pnl": summary["pillars"].get(f"{name}_pnl"), "share": summary["pillars"].get(f"{name}_share_of_pnl"),
                "risk_contribution": (parity.get(name) or {}).get("vol_contribution"),
            }
            for name, _ in PILLARS
        },
        "yearly": [{"period": row["period"], "n_days": row["n_days"], "nav": row["nav"]} for row in summary["yearly"]],
        "worst_month": {"month": worst, "return": months[worst]} if worst else None,
        "daily_source": f"{DETAILS_DIR}/{run.run_id}/daily_nav.csv" if daily else None,
        "daily": daily,
    }


def rule_quad(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """2×2 因子表：四个格子、行差（T3 − T2 参数）、列差（pillar − account）与交互项。全部用未取整的入库数值计算。"""
    cells = {key: {code: run["metrics"][key] for code, run in runs.items()} for key in QUAD_KEYS}
    quad = {key: {source: {params: cells[key][CELL[source, params]] for params, _ in PARAM_SETS} for source, _ in VOL_SOURCES} for key in QUAD_KEYS}

    def difference(left: Any, right: Any) -> Any:
        return _gap(left, right)

    row_diff = {source: {key: difference(quad[key][source]["T3"], quad[key][source]["T2"]) for key in QUAD_KEYS} for source, _ in VOL_SOURCES}
    col_diff = {params: {key: difference(quad[key]["pillar"][params], quad[key]["account"][params]) for key in QUAD_KEYS} for params, _ in PARAM_SETS}
    interaction = {key: difference(col_diff["T3"][key], col_diff["T2"][key]) for key in QUAD_KEYS}

    def average(left: Any, right: Any) -> Any:
        return None if _blank(left) or _blank(right) else (left + right) / 2.0  # 主效应 = 另一个因子的两个水平上的平均

    return {
        "cells": cells, "row_diff": row_diff, "col_diff": col_diff, "interaction": interaction,
        "main_vol_source": {key: average(col_diff["T2"][key], col_diff["T3"][key]) for key in QUAD_KEYS},
        "main_params": {key: average(row_diff["account"][key], row_diff["pillar"][key]) for key in QUAD_KEYS},
    }


# --------------------------------------------------------------------------------------
# Part A 报告
# --------------------------------------------------------------------------------------
def _ratio(part: Any, whole: Any) -> Any:
    return None if _blank(part) or _blank(whole) or whole == 0 else part / whole


def rule_markdown(report: dict[str, Any]) -> str:
    runs, quad = report["runs"], report["quad"]
    deltas = report["config_diffs"]

    def show(code: str) -> str:
        metrics = runs[code]["metrics"]
        return f"`{code}`：{fmt(metrics['sharpe'], 2)} / {pct(metrics['ann_return'])} / {pct(metrics['max_drawdown'])}"

    def delta(block: dict[str, Any]) -> str:
        return " / ".join(f"{label} {_signed(block[key], render)}" for label, key, render in zip(DELTA_LABELS, QUAD_KEYS, RENDERS, strict=True))

    names = {"sharpe": "净夏普", "ann_return": "净年化", "max_drawdown": "日线最大回撤", "max_drawdown_hourly": "小时级最大回撤"}
    lines = list(report["header"])
    lines += [
        "", "## 2×2 因子对照表（基准成本档；每格：净夏普 / 净年化 / 日线最大回撤 / 小时级最大回撤；差值用未取整的入库数值计算后再取整）", "",
        md_table(
            ["波动率依据 \\ 定仓参数组", "T2 参数组", "T3 参数组", "行差（T3 − T2 参数）"],
            [
                [label, show(CELL[source, "T2"]), show(CELL[source, "T3"]), delta(quad["row_diff"][source])]
                for source, label in VOL_SOURCES
            ]
            + [["**列差（pillar − account）**", delta(quad["col_diff"]["T2"]), delta(quad["col_diff"]["T3"]), f"**交互项** = (T3 − T3_ASVOL) − (T2_PSVOL − T2)：{delta(quad['interaction'])}"]],
        ),
        "", "### 交互项拆解", "",
        "交互项 = 「pillar 相对 account 的提升」在两组定仓参数下的差 = 「T3 参数相对 T2 参数的提升」在两种波动率来源下的差；"
        "两个主效应各自是另一个因子的两个水平上的平均。规格书没有给交互项预设大小判据，下表只按数值描述。", "",
        md_table(
            ["指标", "主效应：波动率来源（pillar − account）", "主效应：定仓参数组（T3 − T2）", "交互项", "交互项 ÷ 波动率来源主效应", "交互项 ÷ 定仓参数主效应"],
            [
                [name, _signed(quad["main_vol_source"][key], render), _signed(quad["main_params"][key], render), _signed(quad["interaction"][key], render),
                 _signed(_ratio(quad["interaction"][key], quad["main_vol_source"][key]), pct), _signed(_ratio(quad["interaction"][key], quad["main_params"][key]), pct)]
                for key, name, render in zip(QUAD_KEYS, names.values(), RENDERS, strict=True)
            ],
        ),
        "", "## 四场实验逐项（基准成本档：永续单边 0.08% + 真实资金费率）", "",
        md_table(
            ["实验", "run_id", "相对基线的改动", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤", "Calmar", "最差自然月",
             *(f"净值倍数 {period}" for period in PERIODS)],
            [
                [f"`{code}`", f"`{run['run_id']}`", run["change"], fmt(run["metrics"]["sharpe"], 2), pct(run["metrics"]["ann_return"]),
                 pct(run["metrics"]["ann_vol"]), pct(run["metrics"]["max_drawdown"]), pct(run["metrics"]["max_drawdown_hourly"]),
                 fmt(run["metrics"]["calmar"], 2),
                 f"{run['worst_month']['month']}（{pct(run['worst_month']['return'])}）" if run["worst_month"] else DASH,
                 *(mult(next((row["nav"] for row in run["yearly"] if row["period"] == period), None)) for period in PERIODS)]
                for code, run in runs.items()
            ],
        ),
        "", "## 成本压力（5 档成本；每档都是完整独立重放的账本，全部扣除真实资金费率）", "",
        md_table(
            ["实验", "档位", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤"],
            [
                [f"`{code}`", LEVEL_LABELS[tag], fmt(run["levels"][tag]["sharpe"], 2), pct(run["levels"][tag]["ann_return"]),
                 pct(run["levels"][tag]["ann_vol"]), pct(run["levels"][tag]["max_drawdown"]), pct(run["levels"][tag]["max_drawdown_hourly"])]
                for code, run in runs.items() for tag, _ in LEVELS
            ],
        ),
        "", "## 各支柱风险贡献与损益占比（基准成本档）", "",
        "风险贡献 = cov(支柱日收益, 账户日收益) / var(账户日收益)，取各场入库汇总的 `vol_parity` 段；"
        "`account` 模式的两场（`T2`、`T3_ASVOL`）入库汇总里没有这一段（该诊断只在 `pillar` 模式下落盘），按「只读已入库汇总」记 -，不另行补算。", "",
        md_table(
            ["实验", *(f"{label} 风险贡献" for _, label in PILLARS), *(f"{label} 损益占比" for _, label in PILLARS), *(f"{label} 净损益" for _, label in PILLARS)],
            [
                [f"`{code}`", *(pct(run["pillars"][name]["risk_contribution"]) for name, _ in PILLARS),
                 *(pct(run["pillars"][name]["share"]) for name, _ in PILLARS), *(pct(run["pillars"][name]["pnl"]) for name, _ in PILLARS)]
                for code, run in runs.items()
            ],
        ),
        "", "## 受控差异核对（两场入库配置快照的 `config` 段逐键比较；`run.name` 属运行信息，不计）", "",
        "只在一侧写明的键是快照版本先后造成的（例如 T2 的阶段六快照早于阶段七才引入的几个键），这里如实列出、不并入差异键；"
        "「定仓参数组」两栏只比较两边都写明的键。", "",
        md_table(
            ["对照", "取值不同的键（基线值 → 本实验值）", "只在一侧写明的键", "核对"],
            [
                [label, "、".join(f"`{key}`：{_plain(a)} → {_plain(b)}" for key, (a, b) in item["changed"].items()) or DASH,
                 "、".join(f"`{key}`" for key in item["only_one_side"]) or DASH, report["config_checks"][label]]
                for label, item in deltas.items()
            ],
        ),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Part B 读取与统计
# --------------------------------------------------------------------------------------
def load_ai_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一组 AI 模型的入库汇总：3 种子中位 / 区间、5 档成本、6 相位、逐种子指标、逐折训练诊断与基准档日收益序列。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    order = [str(tag) for tag in summary["cost"]["order"]]
    seeds = [str(seed) for seed in summary["seeds"]]
    runs = summary["runs"]
    base_tag = str(summary["cost"]["base_tag"])
    daily = {}
    for seed in seeds:
        level = runs[seed]["levels"][base_tag]
        returns = np.asarray(level["daily_returns"], dtype=float)
        if abs(bt.sharpe_of(returns) - float(level["metrics"]["sharpe"])) > 1e-9:  # 入库的日收益必须复现入库的净夏普
            raise ValueError(f"{run_id} 种子 {seed} 的基准档日收益序列与入库净夏普对不上，不能用于相关性与重采样")
        daily[seed] = ([str(day) for day in level["daily_dates"]], [float(value) for value in returns])
    return {
        "code": code, "run_id": run_id, "label": summary["model"]["label"], "kind": summary["model"]["kind"],
        "n_params": summary["model"]["n_params"], "detail": summary["model"]["detail"],
        "seeds": seeds, "median_seed": str(summary["median_seed"]), "window": dict(summary["window"]),
        "base_tag": str(summary["cost"]["base_tag"]),
        "levels": {tag: summary["aggregate"]["levels"][tag] for tag in order},
        "phases": {str(hour): summary["aggregate"]["phases"][str(hour)] for hour in summary["phase_order"]},
        "diagnostics": summary["aggregate"]["diagnostics"], "yearly": summary["aggregate"]["yearly"],
        "seed_levels": {
            seed: {tag: {key: runs[seed]["levels"][tag]["metrics"].get(key) for key in SEED_KEYS} for tag in order} for seed in seeds
        },
        "seed_net": {seed: runs[seed]["levels"][base_tag]["pnl"].get("net") for seed in seeds},  # 基准档净损益（含期末浮动）：集中度占比的分母
        "training": {
            seed: [{key: fold.get(key) for key in TRAIN_KEYS} for fold in runs[seed]["training"]["folds"]] for seed in seeds
        },
        "daily": daily,
    }


def align_series(series: dict[str, tuple[list[str], list[float]]]) -> tuple[list[str], dict[str, np.ndarray]]:
    """把多条日收益序列对齐到共同日期（取交集，按日期升序）。"""
    common: set[str] | None = None
    for dates, _ in series.values():
        common = set(dates) if common is None else common & set(dates)
    if not common:
        raise ValueError("各条日收益序列没有共同日期")
    order = sorted(common)
    out: dict[str, np.ndarray] = {}
    for name, (dates, values) in series.items():
        position = {day: i for i, day in enumerate(dates)}
        out[name] = np.asarray(values, dtype=float)[[position[day] for day in order]]
    return order, out


def correlation_matrix(returns: dict[str, np.ndarray]) -> dict[str, dict[str, float | None]]:
    """日收益的 Pearson 相关系数矩阵（对角线记 null）。"""
    out: dict[str, dict[str, float | None]] = {}
    for left, values in returns.items():
        out[left] = {}
        for right, other in returns.items():
            if left == right:
                out[left][right] = None
                continue
            value = float(np.corrcoef(values, other)[0, 1])
            out[left][right] = None if not math.isfinite(value) else value
    return out


def block_bootstrap(
    returns: dict[str, np.ndarray], *, block_days: int = BLOCK_DAYS, n_boot: int = BOOT_B, seed: int = BOOT_SEED,
    confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """共同日期的循环区块重采样（口径见模块文档）：每次有放回抽 ``ceil(n / block_days)`` 个连续日期区块（首尾相接），
    截回 ``n`` 天后对每条序列重算净夏普；所有序列共用同一组区块。返回各序列净夏普的置信区间与每一对序列的净夏普差。"""
    names = list(returns)
    n = len(returns[names[0]])
    if n < 2 or any(len(values) != n for values in returns.values()):
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block_days)))
    index = ((starts[:, :, None] + np.arange(block_days)) % n).reshape(n_boot, -1)[:, :n]
    alpha = (1.0 - confidence) / 2.0
    sharpe, level = {}, {}
    for name, values in returns.items():
        sample = values[index]
        std = sample.std(axis=1, ddof=1)
        sharpe[name] = np.divide(sample.mean(axis=1), std, out=np.full(n_boot, np.nan), where=std > 0) * math.sqrt(365.0)  # 与 bt.sharpe_of 同一公式
        level[name] = {"point": bt.sharpe_of(values), **_interval(sharpe[name], alpha)}
    diffs = {}
    for left, right in combinations(names, 2):
        bounds = _interval(sharpe[left] - sharpe[right], alpha)
        low, high = bounds["ci_low"], bounds["ci_high"]
        diffs[f"{left}|{right}"] = {
            "left": left, "right": right, "point": level[left]["point"] - level[right]["point"],
            "ci_low": low, "ci_high": high, "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
        }
    return {
        "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "levels": level, "diffs": diffs,
    }


def _interval(values: np.ndarray, alpha: float) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"ci_low": None, "ci_high": None}
    return {"ci_low": float(np.quantile(finite, alpha)), "ci_high": float(np.quantile(finite, 1.0 - alpha))}


def t3_context(dates: list[str], returns: dict[str, np.ndarray], t3_daily: dict[str, Any]) -> dict[str, Any]:
    """T3 亏损日、T3 最差自然月、T3 日线最大回撤区间与 2024 Q2 里各条序列的同期表现（平均日收益、区间复利收益、为正的天数占比）。"""
    months = _month_returns(t3_daily["dates"], t3_daily["nav"])
    worst = min(months, key=months.get)
    peak, trough, depth = _drawdown_episode(t3_daily["nav"])
    first, last = t3_daily["dates"][peak], t3_daily["dates"][trough]
    masks = {
        LOSING_LABEL: np.array([value < 0 for value in returns[T3_CODE]]),
        f"T3 最差自然月 {worst}": np.array([day[:7] == worst for day in dates]),
        f"T3 最大回撤区间 {first} → {last}": np.array([first < day <= last for day in dates]),
        f"2024 Q2（{FOCUS_QUARTER[0]} ~ {FOCUS_QUARTER[1]}）": np.array([FOCUS_QUARTER[0] <= day <= FOCUS_QUARTER[1] for day in dates]),
    }
    out: dict[str, Any] = {
        "t3_worst_month": worst, "t3_worst_month_return": months[worst],
        "t3_drawdown": {"peak_date": first, "trough_date": last, "depth": depth},
        "intervals": {},
    }
    for label, mask in masks.items():
        rows: dict[str, Any] = {}
        for name, values in returns.items():
            picked = values[mask]
            rows[name] = (
                None if picked.size == 0
                else {
                    "mean_return": float(picked.mean()), "cum_return": float(np.prod(1.0 + picked) - 1.0), "positive_share": float((picked > 0).mean()),
                    "flat": bool(np.all(picked == 0.0)),  # 这段日子里没有盈亏（空仓）
                }
            )
        out["intervals"][label] = {"n_days": int(mask.sum()), "contiguous": label != LOSING_LABEL, "series": rows}
    return out


# --------------------------------------------------------------------------------------
# 预登记裁决（规格书第 5.2 节，运行前锁定；这里只做判定，不含任何可调口径）
# --------------------------------------------------------------------------------------
def _median(model: dict[str, Any], tag: str, group: str, key: str) -> Any:
    return ((model["levels"][tag].get(group) or {}).get(key) or {}).get("median")


def _seed_sharpe(model: dict[str, Any], seed: str, tag: str) -> Any:
    return model["seed_levels"][seed][tag]["sharpe"]


def verdict_valid_baseline(model: dict[str, Any], *, sharpe_floor: float = VALID_SHARPE_FLOOR, mdd_ceiling: float = VALID_MDD_CEILING) -> dict[str, Any]:
    """有效基线成立：基准 0.08% 中位净夏普 ≥ ``sharpe_floor``、0.10% 中位净夏普为正且日线 MDD 不深于 ``mdd_ceiling``、至少 2/3 种子为正。"""
    base, stress, mdd = (_median(model, tag, "metrics", key) for tag, key in ((BASE_TAG, "sharpe"), (STRESS_TAG, "sharpe"), (STRESS_TAG, "max_drawdown")))
    positive = {tag: sum(1 for seed in model["seeds"] if (_seed_sharpe(model, seed, tag) or 0.0) > 0.0) for tag in (BASE_TAG, STRESS_TAG)}
    checks = {
        "median_sharpe_base": base is not None and base >= sharpe_floor,
        "median_sharpe_stress_positive": stress is not None and stress > 0.0,
        "median_daily_mdd_stress": mdd is not None and mdd >= -mdd_ceiling,
        "two_of_three_seeds_positive_base": positive[BASE_TAG] >= 2,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "values": {
            "median_sharpe_base": base, "sharpe_floor": sharpe_floor, "median_sharpe_stress": stress, "median_daily_mdd_stress": mdd,
            "mdd_ceiling": mdd_ceiling, "n_seeds_positive": positive, "n_seeds": len(model["seeds"]),
        },
    }


def verdict_n2_expansion(models: dict[str, dict[str, Any]], *, expanded: str = "N2", smaller: str = "N1") -> dict[str, Any]:
    """N2 扩容支持：N2 相对 N1 与最佳表格基线（B1–B3 中基准档中位净夏普最高者）在基准 0.08% 均实现中位净夏普提升、
    至少 2/3 种子同向，且 0.10% 成本下保持正增量。种子按同号配对（42 对 42 …）。"""
    best = max(TABLE_CODES, key=lambda code: _median(models[code], BASE_TAG, "metrics", "sharpe") or -math.inf)
    pairs: dict[str, Any] = {}
    for other in (smaller, best):
        same = sum(1 for seed in models[expanded]["seeds"] if (_seed_sharpe(models[expanded], seed, BASE_TAG) or 0.0) > (_seed_sharpe(models[other], seed, BASE_TAG) or 0.0))
        gains = {tag: _gap(_median(models[expanded], tag, "metrics", "sharpe"), _median(models[other], tag, "metrics", "sharpe")) for tag in (BASE_TAG, STRESS_TAG)}
        pairs[other] = {
            "base_gain": gains[BASE_TAG], "stress_gain": gains[STRESS_TAG], "same_direction_seeds": same, "n_seeds": len(models[expanded]["seeds"]),
            "passed": all(gains[tag] is not None and gains[tag] > 0.0 for tag in (BASE_TAG, STRESS_TAG)) and same >= 2,
        }
    return {"expanded": expanded, "best_table_baseline": best, "pairs": pairs, "passed": all(pair["passed"] for pair in pairs.values())}


def verdict_capacity(models: dict[str, dict[str, Any]], *, first_epoch: int = 1) -> dict[str, Any]:
    """容量过拟合信号：N3（对 N2）或 N2（对 N1）超过半数折次在第 1 个训练轮达到验证最优，且基准档中位扣费净夏普劣于较小模型。"""
    pairs: dict[str, Any] = {}
    for bigger, smaller in (("N3", "N2"), ("N2", "N1")):
        epochs = [fold["best_epoch"] for seed in models[bigger]["training"] for fold in models[bigger]["training"][seed]]
        epochs = [epoch for epoch in epochs if epoch is not None]
        first = sum(1 for epoch in epochs if epoch == first_epoch)
        share = first / len(epochs) if epochs else None
        big, small = (_median(models[code], BASE_TAG, "metrics", "sharpe") for code in (bigger, smaller))
        worse = big is not None and small is not None and big < small
        pairs[f"{bigger} 对 {smaller}"] = {
            "bigger": bigger, "smaller": smaller, "n_fold_runs": len(epochs), "n_first_epoch_best": first, "share": share,
            "more_than_half": share is not None and share > 0.5, "bigger_median_sharpe": big, "smaller_median_sharpe": small,
            "sharpe_worse_than_smaller": worse, "signal": share is not None and share > 0.5 and worse,
        }
    return {"pairs": pairs, "signal": any(pair["signal"] for pair in pairs.values())}


def next_step(verdicts: dict[str, Any]) -> dict[str, str]:
    """按三条预登记规则的先后给出下一轮方向（只转述规则，不另设判据）。"""
    if verdicts["capacity_overfit"]["signal"]:
        return {"priority": "AI 4", "text": "触发容量过拟合信号：明确记录停止本轮扩容，下一轮优先执行 AI 4（拉长 2019–2020 历史 + 扩大训练池至 Top 100）"}
    if verdicts["n2_expansion"]["passed"]:
        return {"priority": "AI 3 / AI 4", "text": "N2 扩容获得支持：支持进入 AI 3（多任务）/ AI 4（拉长 2019–2020 历史 + 扩大训练池至 Top 100）"}
    if verdicts["valid_baseline"]["passed"]:
        return {"priority": "研发团队裁定", "text": "有效基线成立，但 N2 扩容未获支持：本轮不继续扩容（不进入 AI 5），下一轮方向由研发团队裁定"}
    return {"priority": "以纯规则分支为准", "text": "首轮未建立有效基线：按双分支对照铁律以纯规则分支为准，下一轮方向由研发团队裁定"}


# --------------------------------------------------------------------------------------
# Part B 报告
# --------------------------------------------------------------------------------------
Block = tuple[str, str, list[str], list[list[str]]]  # 一张表：(标题, 说明, 表头, 行)


def _two(value: Any) -> str:
    return fmt(value, 2)


def _four(value: Any) -> str:
    return fmt(value, 4)


def _cell(model: dict[str, Any], tag: str, group: str, key: str, render) -> str:
    """``中位 [min, max]``；汇总里没有这一项时记 -。"""
    return span((model["levels"][tag].get(group) or {}).get(key), render)


def _positive_seeds(model: dict[str, Any], tag: str) -> int:
    return sum(1 for seed in model["seeds"] if (_seed_sharpe(model, seed, tag) or 0.0) > 0.0)


def _positive_net(model: dict[str, Any]) -> int:
    """基准档净损益为正的种子数：集中度占比的分母是净损益，净损益不为正的种子没有占比（不参与中位数与区间）。"""
    return sum(1 for value in model["seed_net"].values() if value is not None and value > 0.0)


def _performance_sections(report: dict[str, Any]) -> list[Block]:
    models, codes = report["models"], report["codes"]
    names = [f"种子 {seed}" for seed in models[codes[0]]["seeds"]]
    sections: list[Block] = [
        (
            "一页对照（基准成本档：永续单边 0.08% + 真实资金费率；每格：3 种子中位数 [min, max]）",
            "RankIC 取全部样本外拼接的真实标签；换手 = 成交的订单名义（单边，初始净值单位）/ 月数；Σ资金费收支以 + 为收入。",
            ["模型", "run_id", "可训练参数量", "RankIC", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤", "Calmar", "最差月份", "月均单边换手",
             "Σ价格损益", "Σ资金费收支", "Σ费用"],
            [
                [f"`{code}` {model['label']}", f"`{model['run_id']}`", fmt(model["n_params"], 0), span(model["diagnostics"].get("mean_rank_ic"), _four),
                 _cell(model, model["base_tag"], "metrics", "sharpe", _two), _cell(model, model["base_tag"], "metrics", "ann_return", pct),
                 _cell(model, model["base_tag"], "metrics", "ann_vol", pct), _cell(model, model["base_tag"], "metrics", "max_drawdown", pct),
                 _cell(model, model["base_tag"], "metrics", "max_drawdown_hourly", pct), _cell(model, model["base_tag"], "metrics", "calmar", _two),
                 _cell(model, model["base_tag"], "metrics", "worst_month", pct), _cell(model, model["base_tag"], "turnover", "monthly_one_way_turnover", pct),
                 _cell(model, model["base_tag"], "pnl", "sum_price_pnl", pct), _cell(model, model["base_tag"], "pnl", "sum_funding", pct),
                 _cell(model, model["base_tag"], "pnl", "sum_fees", pct)]
                for code, model in models.items()
            ],
        ),
        (
            "0.08% 基准档与 0.10% 压力档（任务书第三节第 3 问；每格：3 种子中位数 [min, max]）",
            "换手与回撤在各成本档各自独立重放的账本上计算。",
            ["模型", "档位", "净夏普", "净年化", "月均单边换手", "日线最大回撤", "小时级最大回撤", "净夏普为正的种子"],
            [
                [f"`{code}`", LEVEL_LABELS[tag], _cell(model, tag, "metrics", "sharpe", _two), _cell(model, tag, "metrics", "ann_return", pct),
                 _cell(model, tag, "turnover", "monthly_one_way_turnover", pct), _cell(model, tag, "metrics", "max_drawdown", pct),
                 _cell(model, tag, "metrics", "max_drawdown_hourly", pct), f"{_positive_seeds(model, tag)} / {len(model['seeds'])}"]
                for code, model in models.items() for tag in (BASE_TAG, STRESS_TAG)
            ],
        ),
        (
            "逐种子净夏普（固定 3 个种子 [42, 1024, 2026]；B1 岭回归是解析解，三个种子结果相同）",
            "",
            ["模型", *names, "中位种子", "为正的种子（0.08%）", "为正的种子（0.10%）"],
            [
                [f"`{code}`", *(fmt(_seed_sharpe(model, seed, BASE_TAG), 2) for seed in model["seeds"]), model["median_seed"],
                 f"{_positive_seeds(model, BASE_TAG)} / {len(model['seeds'])}", f"{_positive_seeds(model, STRESS_TAG)} / {len(model['seeds'])}"]
                for code, model in models.items()
            ],
        ),
        (
            "成本压力（5 档净夏普；每格：3 种子中位数 [min, max]）",
            "四档永续单边 0.05% / 0.08% / 0.10% / 0.15% 另加小资金 Maker 专项档（常规调仓 0.03%、缺线强平 0.08%），各档都已扣除真实资金费率。",
            ["模型", *(LEVEL_LABELS[tag] for tag, _ in LEVELS)],
            [[f"`{code}`", *(_cell(model, tag, "metrics", "sharpe", _two) for tag, _ in LEVELS)] for code, model in models.items()],
        ),
        (
            "成本压力（5 档日线最大回撤；每格：3 种子中位数 [min, max]）",
            "",
            ["模型", *(LEVEL_LABELS[tag] for tag, _ in LEVELS)],
            [[f"`{code}`", *(_cell(model, tag, "metrics", "max_drawdown", pct) for tag, _ in LEVELS)] for code, model in models.items()],
        ),
    ]
    hours = list(models[codes[0]]["phases"])
    phase_rows = []
    for code, model in models.items():
        medians = [(model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in hours]
        known = [value for value in medians if not _blank(value)]
        phase_rows.append(
            [f"`{code}`", *(span(model["phases"][hour]["metrics"].get("sharpe"), _two) for hour in hours), fmt(max(known) - min(known), 2) if known else DASH,
             fmt(min(known), 2) if known else DASH]
        )
    sections.append(
        (
            "6 相位日频敏感性（基准成本档；同一份样本外预测，只在每天固定的一个 UTC 小时决策；每格：3 种子中位数 [min, max]）",
            "中位极差 = 6 个相位的中位净夏普最大值 − 最小值；越大说明结果对决策时点的重叠方式越敏感。",
            ["模型", *(f"{int(hour):02d}:00" for hour in hours), "中位极差", "全相位中位最小值"], phase_rows,
        )
    )
    capacity_rows = []
    for code, model in models.items():
        by_seed, epochs, run, seconds = [], [], [], []
        for seed in model["seeds"]:
            by_seed.append(" ".join(fmt(fold["best_epoch"], 0) for fold in model["training"][seed] if fold["best_epoch"] is not None))
            epochs += [fold["best_epoch"] for fold in model["training"][seed] if fold["best_epoch"] is not None]
            run += [fold["n_epochs"] for fold in model["training"][seed] if fold["n_epochs"] is not None]
            seconds += [fold["seconds"] for fold in model["training"][seed] if fold["seconds"] is not None]
        gpu = [fold["peak_gpu_mb"] for seed in model["seeds"] for fold in model["training"][seed] if fold["peak_gpu_mb"] is not None]
        rss = [fold["peak_rss_mb"] for seed in model["seeds"] for fold in model["training"][seed] if fold["peak_rss_mb"] is not None]
        capacity_rows.append(
            [f"`{code}`", fmt(model["n_params"], 0), span(model["diagnostics"].get("mean_rank_ic"), _four),
             span(model["diagnostics"].get("icir"), _two), span(model["diagnostics"].get("ic_t_stat"), _two), span(model["diagnostics"].get("rmse"), pct),
             " / ".join(by_seed) if epochs else DASH, f"{sum(1 for epoch in epochs if epoch == 1)} / {len(epochs)}" if epochs else DASH,
             fmt(float(np.median(epochs)), 1) if epochs else DASH, fmt(float(np.mean(run)), 2) if run else DASH, fmt(float(np.sum(seconds)), 1) if seconds else DASH,
             fmt(max(gpu), 0) if gpu else DASH, fmt(max(rss), 0) if rss else DASH]
        )
    sections.append(
        (
            "预测诊断、容量与过拟合（全部种子 × 折；N1–N3 每组 36 折次）",
            "「第 1 个训练轮即最优」= 验证损失在第一个训练轮就最低、之后再未改善的折次；最佳训练轮一栏按种子 42 / 1024 / 2026 的顺序逐折列出。"
            "B2 / B3 的「轮」是早停选出的最佳迭代数；B1 是解析解，记 -。显存 / 内存峰值是各折次里的最大值。",
            ["模型", "实际参数量", "RankIC", "ICIR", "IC t 统计量", "OOS RMSE", "逐种子逐折最佳训练轮", "第 1 轮即最优的折次", "最佳轮中位数", "平均跑过的轮数",
             "训练耗时合计（秒）", "显存峰值（MB）", "进程内存峰值（MB）"], capacity_rows,
        )
    )
    sections.append(
        (
            "分年度净值倍数（基准成本档；每格：3 种子中位数 [min, max]）",
            "",
            ["模型", *PERIODS],
            [
                [f"`{code}`", *(span(next((row["nav"] for row in model["yearly"] if row["period"] == period), None), mult) for period in PERIODS)]
                for code, model in models.items()
            ],
        )
    )
    sections.append(
        (
            "单币集中度与冲击日（基准成本档；每格：3 种子中位数 [min, max]）",
            "冲击日 = 日净收益落在全样本最高的 5% 的日子，相邻冲击日聚成一个冲击。占比只对净损益为正的种子计算（净损益为 0 或为负的种子没有占比，"
            "也不参与中位数与区间）：全部种子都不为正时记 -；只有 1 个种子为正时区间退化成一个点。",
            ["模型", "净损益为正的种子", "Top-1 贡献币种占全部净损益", "Top-3 贡献币种占全部净损益", "剔除最赚钱 2 个冲击后的剩余净夏普", "剔除单日收益最高的 2 天后的净夏普"],
            [
                [f"`{code}`", f"{_positive_net(model)} / {len(model['seeds'])}", _cell(model, model["base_tag"], "concentration", "top1_share_of_net", pct),
                 _cell(model, model["base_tag"], "concentration", "top3_share_of_net", pct),
                 _cell(model, model["base_tag"], "shock", "leave_sharpe", _two), _cell(model, model["base_tag"], "shock", "leave_best_days_sharpe", _two)]
                for code, model in models.items()
            ],
        )
    )
    return sections


def _context_sections(report: dict[str, Any]) -> list[Block]:
    codes, names = report["codes"], report["names"]
    corr, boot, context = report["correlation"], report["bootstrap"], report["t3_context"]
    if corr is None or boot is None or context is None:
        return [
            (
                "与纯规则 T3 的相关性、T3 亏损区间表现与区块重采样",
                f"缺少 T3 的本地逐日净值 `{report['t3_daily_source']}`（不入库的明细），本节各格记 -；Part A 的 2×2 归因不受影响。",
                ["项目"], [[DASH]],
            )
        ]
    sections: list[Block] = [
        (
            f"日收益相关系数矩阵（基准成本档；六组模型取中位种子；共同日期 {report['n_days']} 天）",
            "最右一列是各模型三个种子各自与 T3 的相关系数区间 [min, max]；对角线记 -。",
            ["序列", *names, "与 T3 的相关系数：三个种子 [min, max]"],
            [
                [f"`{name}`", *(fmt(corr[name][other], 3) for other in names),
                 f"[{fmt(report['seed_correlation'][name]['min'], 3)}, {fmt(report['seed_correlation'][name]['max'], 3)}]" if name in codes else DASH]
                for name in names
            ],
        )
    ]
    drawdown = context["t3_drawdown"]
    sections.append(
        (
            "T3 的参照区间（基准成本档的本地逐日净值）",
            "",
            ["项目", "取值"],
            [
                ["T3 最差自然月", f"{context['t3_worst_month']}（{pct(context['t3_worst_month_return'])}）"],
                ["T3 日线最大回撤区间", f"{drawdown['peak_date']}（峰）→ {drawdown['trough_date']}（谷），深度 {pct(drawdown['depth'])}"],
            ],
        )
    )
    for label, block in context["intervals"].items():
        contiguous = block.get("contiguous", True)
        rows = []
        for name in names:
            stats = block["series"][name]
            if stats is None:
                rows.append([f"`{name}`", *(3 * [DASH])])
            elif stats.get("flat", False):  # 这段日子里没有盈亏：谈不上复利收益，也谈不上为正的天数
                rows.append([f"`{name}`", pct(stats["mean_return"]), "空仓", DASH])
            elif not contiguous:
                rows.append([f"`{name}`", pct(stats["mean_return"]), DASH, pct(stats["positive_share"])])
            else:
                rows.append([f"`{name}`", pct(stats["mean_return"]), pct(stats["cum_return"]), pct(stats["positive_share"])])
        sections.append(
            (
                f"{label}：各序列的同期表现（共 {block['n_days']} 天）",
                ("区间复利收益 = Π(1 + 日收益) − 1；为正的天数占比只在该区间的日子里计算。" if contiguous
                 else "这些日子不连续，不计算复利收益，只给平均日收益与为正的天数占比。")
                + "除 `T3` 一行是参照外，其余都是 AI 模型的中位种子；「空仓」= 这段日子里没有盈亏。",
                ["序列", "平均日收益", "区间复利收益", "为正的天数占比"], rows,
            )
        )
    levels = boot["levels"]
    sections.append(
        (
            f"共同日期区块重采样：各序列净夏普的 {boot['confidence']:.0%} 置信区间（循环 {boot['block_days']} 天区块，B = {boot['n_boot']}，种子 {boot['seed']}）",
            "每次重采样有放回抽取连续 10 天的日期区块并截回原长度，七条序列共用同一组区块；净夏普按日线 365 天年化。",
            ["序列", "净夏普（原样本）", "置信区间"],
            [[f"`{name}`", fmt(level["point"], 2), f"[{fmt(level['ci_low'], 2)}, {fmt(level['ci_high'], 2)}]"] for name, level in levels.items()],
        )
    )
    sections.append(
        (
            f"共同日期区块重采样：每一对序列的净夏普差（A − B）及 {boot['confidence']:.0%} 置信区间",
            "「不含 0」= 置信区间整体落在 0 的一侧；这只描述重采样下的不确定性，不是验收标准。",
            ["A − B", "净夏普差（原样本）", "置信区间", "不含 0"],
            [
                [f"`{item['left']}` − `{item['right']}`", _signed(item["point"], _two), f"[{_signed(item['ci_low'], _two)}, {_signed(item['ci_high'], _two)}]",
                 "是" if item["excludes_zero"] else "否"]
                for item in boot["diffs"].values()
            ],
        )
    )
    t3_sharpe = levels[T3_CODE]["point"]
    rows = []
    for code in codes:
        item = boot["diffs"][f"{code}|{T3_CODE}"]
        rows.append(
            [f"`{code}`", fmt(levels[code]["point"], 2), fmt(t3_sharpe, 2), _signed(item["point"], _two),
             f"[{_signed(item['ci_low'], _two)}, {_signed(item['ci_high'], _two)}]", "跑赢" if item["point"] > 0 else "未跑赢", "是" if item["excludes_zero"] else "否"]
        )
    sections.append(
        (
            "同窗同成本对照纯规则 T3（双分支对照铁律的事实陈述，不构成验收）",
            "铁律要求 AI 分支在同一成本档、同一窗口上显著跑赢纯规则分支才算胜出，否则以纯规则分支为准；下表只陈述事实，是否「显著」由研发团队裁定。",
            ["模型", "净夏普（0.08%）", f"{T3_CODE} 净夏普（0.08%）", "净夏普差（模型 − T3）", "净夏普差的置信区间", "点估计跑赢 T3", "差值区间不含 0"], rows,
        )
    )
    return sections


def _verdict_sections(report: dict[str, Any]) -> list[Block]:
    codes = report["codes"]
    verdicts = report["verdicts"]
    valid = verdicts["valid_baseline"]["models"]
    rows = []
    for code in codes:
        values, checks = valid[code]["values"], valid[code]["checks"]
        rows.append(
            [f"`{code}`", f"{fmt(values['median_sharpe_base'], 2)}（{'达成' if checks['median_sharpe_base'] else '未达成'}）",
             f"{fmt(values['median_sharpe_stress'], 2)}（{'达成' if checks['median_sharpe_stress_positive'] else '未达成'}）",
             f"{pct(values['median_daily_mdd_stress'])}（{'达成' if checks['median_daily_mdd_stress'] else '未达成'}）",
             f"{values['n_seeds_positive'][BASE_TAG]} / {values['n_seeds']}（{'达成' if checks['two_of_three_seeds_positive_base'] else '未达成'}）",
             "**成立**" if valid[code]["passed"] else "不成立"]
        )
    expansion, capacity = verdicts["n2_expansion"], verdicts["capacity_overfit"]
    return [
        (
            "预登记裁决 1：有效基线成立（至少 1 组模型的全部门槛同时达成）",
            f"门槛：基准 0.08% 中位净夏普 ≥ {VALID_SHARPE_FLOOR:.2f}；0.10% 中位净夏普 > 0 且日线最大回撤不深于 {VALID_MDD_CEILING:.0%}；基准档至少 2/3 种子为正。"
            f"**总体：{'成立' if verdicts['valid_baseline']['passed'] else '不成立'}**。",
            ["模型", "0.08% 中位净夏普", "0.10% 中位净夏普", "0.10% 日线最大回撤", "为正的种子（0.08%）", "判定"], rows,
        ),
        (
            "预登记裁决 2：N2 扩容支持",
            f"最佳表格基线 = `{expansion['best_table_baseline']}`（B1–B3 里基准档中位净夏普最高者）。门槛：两组对照各自在 0.08% 与 0.10% 的中位净夏普增量都 > 0，"
            f"且至少 2/3 种子同向。**总体：{'支持' if expansion['passed'] else '不支持'}**。",
            ["N2 相对", "0.08% 中位净夏普增量", "0.10% 中位净夏普增量", "N2 更高的同号种子", "判定"],
            [
                [f"`{other}`", _signed(pair["base_gain"], _two), _signed(pair["stress_gain"], _two), f"{pair['same_direction_seeds']} / {pair['n_seeds']}",
                 "**支持**" if pair["passed"] else "不支持"]
                for other, pair in expansion["pairs"].items()
            ],
        ),
        (
            "预登记裁决 3：容量过拟合信号",
            "门槛：超过半数折次在第 1 个训练轮达到验证最优，且基准档中位扣费净夏普劣于较小模型；任一组触发即记信号。"
            f"**总体：{'触发' if capacity['signal'] else '未触发'}**。",
            ["对照", "折次", "第 1 轮即最优的折次", "较大模型 0.08% 中位净夏普", "较小模型 0.08% 中位净夏普", "劣于较小模型", "信号"],
            [
                [label, str(pair["n_fold_runs"]), f"{pair['n_first_epoch_best']}（{pct(pair['share'], 1)}；{'超过半数' if pair['more_than_half'] else '未过半'}）",
                 fmt(pair["bigger_median_sharpe"], 2), fmt(pair["smaller_median_sharpe"], 2), "是" if pair["sharpe_worse_than_smaller"] else "否",
                 "**触发**" if pair["signal"] else "未触发"]
                for label, pair in capacity["pairs"].items()
            ],
        ),
        (
            "下一轮方向（只转述预登记规则）",
            "本轮结果落在历史研究对照窗上：无论裁决如何，都只是研究对照，最终实盘裁决须留待 2026-12 之后的新增前向数据验证。",
            ["优先级", "说明"], [[f"**{verdicts['next_step']['priority']}**", verdicts["next_step"]["text"]]],
        ),
    ]


def ai_markdown(report: dict[str, Any]) -> str:
    lines = list(report["header"])
    for title, note, header, rows in _performance_sections(report) + _context_sections(report) + _verdict_sections(report):
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(header, rows))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 组装与落盘
# --------------------------------------------------------------------------------------
RULE_PAIRS: dict[str, tuple[str, str]] = {  # 对照 → (基线, 本实验)，取值不同的键由入库配置快照逐键比较得出
    "波动率来源 · account 行：T2_PSVOL 对 T2": ("T2", "T2_PSVOL"),
    "波动率来源 · pillar 行：T3 对 T3_ASVOL": ("T3_ASVOL", "T3"),
    "定仓参数组 · T2 列：T3_ASVOL 对 T2": ("T2", "T3_ASVOL"),
    "定仓参数组 · T3 列：T3 对 T2_PSVOL": ("T2_PSVOL", "T3"),
}


def _gate_text(gate_1: str, gate_1_note: str) -> str:
    return f"{GATE_1_LABELS[gate_1]}（{gate_1}{'；' + gate_1_note if gate_1_note else ''}）"


def build_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成 Part A（纯规则 2×2 归因）与 Part B（AI 首轮六模型对照）两张报告。

    Returns:
        ``{"rule": {"markdown", "data"}, "ai": {"markdown", "data"}}``；落盘用 :func:`write_report`。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()

    # ---- Part A
    runs = {run.code: load_rule_run(run, root) for run in RULE_RUNS}
    windows = {(_clock(run["window"]["oos_start"]), _clock(run["window"]["oos_end"]), run["window"]["n_days"]) for run in runs.values()}
    if len(windows) != 1:
        raise ValueError(f"四场纯规则实验的样本外窗口不一致，不能同台对比：{sorted(windows)}")
    window = dict(next(iter(runs.values()))["window"])
    by_code = {run.code: run for run in RULE_RUNS}
    diffs = {label: config_diff(root, by_code[base], by_code[other]) for label, (base, other) in RULE_PAIRS.items()}
    checks: dict[str, str] = {}
    for label in RULE_PAIRS:
        item = diffs[label]
        if label.startswith("波动率来源"):
            keys = set(item["changed"]) | set(item["only_one_side"])
            if not keys <= EXPECTED_DIFF:
                checks[label] = "否（出现预期之外的差异键）"
            elif not item["changed"]:  # 基线的快照早于该键：缺省值就是 account，只有本实验把它显式写成 pillar
                checks[label] = "是（只改了 portfolio.s_vol_source；基线快照早于该键，缺省值即 account）"
            else:
                checks[label] = "是（只改了 portfolio.s_vol_source）"
    columns = [set(diffs[label]["changed"]) for label in RULE_PAIRS if label.startswith("定仓参数组")]
    for label in RULE_PAIRS:
        if label.startswith("定仓参数组"):
            checks[label] = "是（两列的定仓差异键相同）" if columns[0] == columns[1] else "否（两列的差异键不同）"
    t3_source = runs[T3_CODE]["daily_source"]
    note = research_window_note({"run_id": "p9_compare", "smoke": False, "window": {"oos_start": window["oos_start"], "oos_end": window["oos_end"]}})
    rule_data = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "research_window_note": note,
        "runs": {code: {key: value for key, value in run.items() if key != "daily"} for code, run in runs.items()},
        "quad": rule_quad(runs), "config_diffs": diffs, "config_checks": checks, "t3_daily_source": t3_source,
    }
    rule_header = [
        "# 阶段九 Part A：纯规则线 2×2 归因封口（波动率来源 × 定仓参数组）", "",
        *( [f"- 窗口性质：{RESEARCH_WINDOW_NOTE}"] if note else [] ),
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_months']} 个自然月；四场相同）",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：全部数字取自已入库的运行汇总 `reports/portfolio/<run_id>/summary.json` 与配置快照（基准成本档：永续单边 0.08% + 真实资金费率）。"
        "入库汇总里没有最差自然月，这一项由各场本地逐日净值 `outputs/<run_id>/daily_nav.csv`（不入库的明细）的基准成本档补算，"
        "并逐场与入库汇总的天数、期末净值交叉核对。本报告不重跑、不重算回测、不调参；`T3_ASVOL` 是纯对照，不设通过 / 失败判据。",
    ]

    # ---- Part B
    models = {code: load_ai_run(code, run_id, root) for code, run_id in AI_RUNS}
    codes = list(models)
    edges = (datetime.fromisoformat(str(window["oos_start"])), datetime.fromisoformat(str(window["oos_end"])))  # 两个流水线的时间串格式可能不同
    misplaced = [
        model["run_id"] for model in models.values()
        if (datetime.fromisoformat(str(model["window"]["oos_start"])), datetime.fromisoformat(str(model["window"]["oos_end"]))) != edges
    ]
    if misplaced:
        raise ValueError(f"这些 AI 模型的样本外窗口与纯规则四场不一致，不能同台对比：{misplaced}")
    if len({tuple(model["seeds"]) for model in models.values()}) != 1:
        raise ValueError("六组 AI 模型的种子不相同，不能按同号种子配对")
    names = [*codes, T3_CODE]
    corr = boot = context = seed_corr = None
    n_days = None
    t3 = runs[T3_CODE]["daily"]
    if t3 is not None:  # T3 的日收益：本地逐日净值（已与入库汇总交叉核对）
        series = {code: models[code]["daily"][models[code]["median_seed"]] for code in codes}
        series[T3_CODE] = (t3["dates"], _daily_returns(t3["nav"]).tolist())
        dates, returns = align_series(series)
        n_days = len(dates)
        boot = block_bootstrap(returns)
        corr = correlation_matrix(returns)
        context = t3_context(dates, returns, t3)
        seed_corr = {}
        for code in codes:
            values = {}
            for seed in models[code]["seeds"]:
                _, pair = align_series({code: models[code]["daily"][seed], T3_CODE: series[T3_CODE]})
                values[seed] = float(np.corrcoef(pair[code], pair[T3_CODE])[0, 1])
            seed_corr[code] = {"min": float(np.min(list(values.values()))), "max": float(np.max(list(values.values()))), "seeds": values}
    verdicts: dict[str, Any] = {
        "valid_baseline": {"models": {code: verdict_valid_baseline(model) for code, model in models.items()}},
        "n2_expansion": verdict_n2_expansion(models), "capacity_overfit": verdict_capacity(models),
    }
    verdicts["valid_baseline"]["passed"] = any(item["passed"] for item in verdicts["valid_baseline"]["models"].values())
    verdicts["next_step"] = next_step(verdicts)
    ai_data = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "research_window_note": note,
        "codes": codes, "names": names, "models": {code: {key: value for key, value in model.items() if key != "daily"} for code, model in models.items()},
        "t3_daily_source": t3_source, "t3_metrics": runs[T3_CODE]["metrics"], "t3_worst_month": runs[T3_CODE]["worst_month"],
        "n_days": n_days, "correlation": corr, "seed_correlation": seed_corr, "bootstrap": boot, "t3_context": context, "verdicts": verdicts,
    }
    ai_header = [
        "# 阶段九 Part B：独立 AI 线首轮六模型对照（B1–B3 + N1–N3）与预登记裁决", "",
        *( [f"- 窗口性质：{RESEARCH_WINDOW_NOTE}"] if note else [] ),
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天；六组模型与纯规则 `T3` 同窗）",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：六组模型取自已入库的运行汇总 `reports/indep_ai/<run_id>/summary.json`（基准档日收益序列就在汇总里）；`T3` 的指标取自其入库汇总，"
        f"日收益取自本地逐日净值 `{t3_source}`（不入库的明细，已与入库汇总的天数、期末净值交叉核对）。本报告不重跑、不重训、不调参。",
        "- 口径：每格是 3 个固定种子 [42, 1024, 2026] 的中位数 [min, max]（逐项指标在 3 个种子上取中位数与最小 / 最大值）；基准成本档为永续单边 0.08% + 真实资金费率；"
        "净夏普在日权益序列上按 365 天年化。预登记裁决只按规格书第 5.2 节的原文判定，不含任何可调口径。",
    ]
    return {
        "rule": {"markdown": rule_markdown({"header": rule_header, "runs": runs, "quad": rule_data["quad"], "config_diffs": diffs, "config_checks": checks}), "data": rule_data},
        "ai": {
            "markdown": ai_markdown({
                "header": ai_header, "models": models, "codes": codes, "names": names, "n_days": n_days, "correlation": corr,
                "seed_correlation": seed_corr, "bootstrap": boot, "t3_context": context, "verdicts": verdicts, "t3_daily_source": t3_source,
            }),
            "data": ai_data,
        },
    }


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写一张报告的 ``comparison.md`` / ``comparison.json``，返回 Markdown 的路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(report["markdown"], encoding="utf-8", newline="\n")
    (out_dir / "comparison.json").write_text(json.dumps(jsonable(report["data"]), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return out_dir / "comparison.md"


__all__ = [
    "AI_OUT_DIR", "AI_RUNS", "RULE_OUT_DIR", "RULE_RUNS", "align_series", "block_bootstrap", "build_comparison", "config_diff", "correlation_matrix",
    "load_ai_run", "load_rule_run", "next_step", "rule_markdown", "rule_quad", "t3_context", "verdict_capacity", "verdict_n2_expansion",
    "verdict_valid_baseline", "write_report",
]


