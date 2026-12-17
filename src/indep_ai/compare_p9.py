"""【阶段九 · 横向对比】Part A 纯规则线 2×2 归因封口 + Part B 独立 AI 线首轮六模型对照
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 1.2 / 4.3 / 5 节）。

脚本入口见 ``scripts/compare_phase9.py``。两张报告都不重跑、不重算回测、不调参：

* **Part A** ``reports/portfolio/phase9_rule_2x2/comparison.md`` / ``.json``：T2 / T2_PSVOL / T3_ASVOL / T3 的 2×2 因子表、
  行差 / 列差与交互项 ``(T3 - T3_ASVOL) - (T2_PSVOL - T2)``；``T3_ASVOL`` 是纯对照，不设通过 / 失败判据；
* **Part B** ``reports/indep_ai/phase9_ai_round1/comparison.md`` / ``.json``：B1–B3 + N1–N3 的同台对照、共同日期区块重采样的
  净夏普差、与 ``T3`` 的日收益相关系数及 ``T3`` 亏损区间里的同期表现、三条预登记裁决；
* **阶段十 Round 1.5** ``reports/indep_ai/phase10_ai_r15/comparison.md`` / ``.json``（:func:`build_p10_comparison`，入口
  ``scripts/compare_phase10.py``）：Group M（纯映射修复）对阶段九原版、Group R（残差标签）对 Group M、三条预登记裁决，以及与
  ``T3_ASVOL`` / ``T3`` 的日收益相关系数、参照区间表现和 50/50 事前等波动拼合诊断。
* **阶段十一 双路归因** ``reports/indep_ai/phase11_dual_audit/comparison.md`` / ``.json``（:func:`build_p11_comparison`，入口
  ``scripts/compare_phase11.py``）：R_B2 的预测集成 × 资金费过滤 2×2（``A0`` ~ ``A3``）、``R_N3`` 对 ``R_N2`` 的配对、7 项 AI 有效基线
  与逐组「继续 / 证据不足 / 停止」、冲击依赖与 ``2026-08-19 ~ 22`` 只读附录、``2024-09-01`` 共同活跃期诊断、与 ``T3_ASVOL`` 的逐种子
  互补性，以及三项只读诊断（资金费分桶 / 预测幅值分布与死区拦截率 / 6 相位均值与极值）。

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

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC
from ..judge import metrics as mt
from . import backtester as bt
from . import dataset as ds
from . import grid_5m as g5
from . import models_tcn_dual as dual
from .pipeline import STAGE_P13, STAGE_P13A2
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


def _block_sharpes(values: np.ndarray, index: np.ndarray, n_boot: int) -> np.ndarray:
    """一条日收益序列在每个重采样样本上的净夏普（与 :func:`src.indep_ai.backtester.sharpe_of` 同一公式；样本标准差为 0 的重采样记 NaN）。
    阶段九的 :func:`block_bootstrap` 与阶段十的 :func:`paired_block_bootstrap` 共用它：两侧各只有 1 个种子时，两者的差值区间逐位相同。"""
    sample = values[index]
    std = sample.std(axis=1, ddof=1)
    return np.divide(sample.mean(axis=1), std, out=np.full(n_boot, np.nan), where=std > 0) * math.sqrt(365.0)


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
    index = _block_index(n, block_days, n_boot, seed)
    alpha = (1.0 - confidence) / 2.0
    sharpe, level = {}, {}
    for name, values in returns.items():
        sharpe[name] = _block_sharpes(values, index, n_boot)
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


# ======================================================================================
# 阶段十 Round 1.5 横向对比（docs/PHASE10_AI_R15_SPEC.md 第 3 节；入口 scripts/compare_phase10.py）
# ======================================================================================
# 阶段九的 AST 隔离测试把 ``src/indep_ai`` 的模块集合精确锁死为九个、且要求既有测试零修改，所以阶段十的对比与阶段九的
# 对比同住本模块（它就是已登记的唯一跨分支只读例外）。两条对比的判定函数互不调用，阶段十只复用上面的读取、对齐、
# 区块重采样与差值工具；同样不重跑、不重算回测、不调参。
P10_OUT_DIR = "reports/indep_ai/phase10_ai_r15"
P10_RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)：Group M 纯映射修复 + Group R 残差标签
    ("M_B1", "p10_ai_m_b1_ridge"), ("M_B2", "p10_ai_m_b2_lgbm"), ("M_B3", "p10_ai_m_b3_catboost"), ("M_N2", "p10_ai_m_n2_tcn100k"),
    ("R_B2", "p10_ai_r_b2_lgbm"), ("R_B3", "p10_ai_r_b3_catboost"), ("R_N2", "p10_ai_r_n2_tcn100k"),
)
P10_ORIGINALS: dict[str, str] = {"M_B1": "B1", "M_B2": "B2", "M_B3": "B3", "M_N2": "N2"}  # Group M 各场对应的阶段九原版
P10_RESIDUAL_PAIRS: tuple[tuple[str, str, str], ...] = (("B2", "R_B2", "M_B2"), ("B3", "R_B3", "M_B3"), ("N2", "R_N2", "M_N2"))
P10_RULES: tuple[tuple[str, str], ...] = (("T3_ASVOL", "p9_ctrl_t3_acct_svol"), ("T3", "p7_port_t3_rp_base"))
RISK_KEYS: tuple[str, ...] = ("max_mtm_leverage", "max_target_leverage", "max_net_exposure")
MAPPING_BETA_CAP, MAPPING_MDD_FLOOR, MAPPING_B3_SHARPE_FLOOR = 0.15, 0.25, 0.60  # 裁决 1（规格书第 3 节 1）
R15_VOL_CEILING, R15_LEVERAGE_CEILING = 0.22, 1.30  # 裁决 2 的波动与盯市杠杆上限（夏普 / 回撤 / 种子门槛沿用 VALID_*）
P10_FOCUS_MONTH = "2024-04"  # 规格书点名的参照月份（T3_ASVOL 的最差自然月）
BLEND_LOOKBACK, BLEND_MIN_DAYS = 20, 15  # 50/50 事前等波动：与锁定的组合波动缩放同一组回看常数
PHASE_TAGS: tuple[str, str] = (BASE_TAG, STRESS_TAG)
PERFORMANCE_CELLS: tuple[tuple[str, str, str], ...] = (  # (键, 组, 标签)
    ("sharpe", "metrics", "净夏普"), ("ann_return", "metrics", "净年化"), ("ann_vol", "metrics", "年化波动"),
    ("max_drawdown", "metrics", "日线最大回撤"), ("max_drawdown_hourly", "metrics", "小时级最大回撤"),
    ("monthly_one_way_turnover", "turnover", "月均单边换手"), ("realized_btc_beta", "metrics", "realized BTC beta"),
)


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _seed_stats(values: Any) -> dict[str, Any]:
    """一组种子上的 ``{median, min, max, n}``（缺失值不参与；``n`` 是参与计算的种子数）。"""
    numbers = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not numbers:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers), "n": len(numbers)}


def _risk(model: dict[str, Any], tag: str, key: str, inner: str | None = None) -> dict[str, Any]:
    """逐种子的风控统计（盯市杠杆 / 目标杠杆 / 净敞口 / 波动缩放）在种子上的中位数与区间。"""
    blocks = (model["seed_risk"][seed][tag] for seed in model["seeds"])
    return _seed_stats(block[key] if inner is None else block[key].get(inner) for block in blocks)


def flat_stretch(series: dict[str, tuple[list[str], list[float]]]) -> dict[str, dict[str, Any]]:
    """一份逐种子日收益里的空仓期（只读描述）：样本外窗口开头连续为 0 的天数、首个非零日收益的日期、全窗口日收益为 0 的天数。
    日收益恰为 0 = 那一天没有持仓也没有成交；预测幅度低于开仓门槛时状态机不开仓，各场实际在市的日子可能不同。"""
    out: dict[str, dict[str, Any]] = {}
    for seed, (dates, returns) in series.items():
        values = np.asarray(returns, dtype=float)
        nonzero = np.flatnonzero(values != 0.0)
        first = int(nonzero[0]) if nonzero.size else int(values.size)
        out[seed] = {
            "leading_flat_days": first, "first_traded_day": dates[first] if nonzero.size else None,
            "flat_days": int((values == 0.0).sum()), "n_days": int(values.size),
        }
    return out


def load_p10_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场阶段十运行（或阶段九参照）的入库汇总：:func:`load_ai_run` 的全部内容，外加映射开关、残差标签标记、预测复用来源、
    逐种子的盯市杠杆 / 目标杠杆 / 净敞口 / 波动缩放，以及每个落盘了日收益的成本档的逐种子序列。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    run = load_ai_run(code, run_id, root)
    order, seeds = [str(tag) for tag in summary["cost"]["order"]], [str(seed) for seed in summary["seeds"]]
    series: dict[str, dict[str, tuple[list[str], list[float]]]] = {}
    for tag in order:
        series[tag] = {}
        for seed in seeds:
            level = summary["runs"][seed]["levels"][tag]
            if "daily_returns" not in level:
                continue
            returns = np.asarray(level["daily_returns"], dtype=float)
            if abs(bt.sharpe_of(returns) - float(level["metrics"]["sharpe"])) > 1e-9:  # 入库的日收益必须复现入库净夏普
                raise ValueError(f"{run_id} 种子 {seed} 的 {tag} 档日收益序列与入库净夏普对不上，不能用于重采样")
            series[tag][seed] = ([str(day) for day in level["daily_dates"]], [float(value) for value in returns])
    run.update(
        mapping=summary.get("mapping"), label_mode=summary.get("label_mode"), stage=summary.get("stage"),
        reused_predictions_from=summary.get("reused_predictions_from"), series=series, params=summary["model"]["params"],
        seed_risk={
            seed: {
                tag: {**{key: summary["runs"][seed]["levels"][tag].get(key) for key in RISK_KEYS},
                      "vol_scale": summary["runs"][seed]["levels"][tag].get("vol_scale") or {}}
                for tag in order
            }
            for seed in seeds
        },
    )
    return run


def _public(model: dict[str, Any]) -> dict[str, Any]:
    """进 comparison.json 的部分：不带逐种子日收益序列（大块明细留在入库汇总里）。"""
    return {key: value for key, value in model.items() if key not in ("daily", "series")}


def mapping_changes(models: dict[str, dict[str, Any]], originals: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group M 各场相对阶段九原版的逐项变化（任务书第三节第 1 问）：0.08% 与 0.10% 两档的净夏普 / 年化波动 / BTC beta /
    月均换手 / 日线与小时级最大回撤 / 盯市名义杠杆最高。每项 ``{before, after, delta}``，都是 3 种子中位数（盯市杠杆取
    各种子最大值的中位数）。"""
    out: dict[str, dict[str, Any]] = {}
    for m_code, code in P10_ORIGINALS.items():
        new, old = models[m_code], originals[code]
        out[m_code] = {"original": code, "run_id": models[m_code]["run_id"], "original_run_id": originals[code]["run_id"]}
        for tag in PHASE_TAGS:
            cells: dict[str, dict[str, Any]] = {}
            for key, group, _ in PERFORMANCE_CELLS:
                before, after = _median(old, tag, group, key), _median(new, tag, group, key)
                cells[key] = {"before": before, "after": after, "delta": _gap(after, before)}
            before, after = _risk(old, tag, "max_mtm_leverage")["median"], _risk(new, tag, "max_mtm_leverage")["median"]
            cells["max_mtm_leverage"] = {"before": before, "after": after, "delta": _gap(after, before)}
            out[m_code][tag] = cells
    return out


# --------------------------------------------------------------------------------------
# 预登记裁决（规格书第 3 节，运行前锁定；这里只做判定，不含任何可调口径）
# --------------------------------------------------------------------------------------
def verdict_mapping_repair(
    models: dict[str, dict[str, Any]], originals: dict[str, dict[str, Any]], *, beta_cap: float = MAPPING_BETA_CAP,
    mdd_floor: float = MAPPING_MDD_FLOOR, b3_sharpe_floor: float = MAPPING_B3_SHARPE_FLOOR,
) -> dict[str, Any]:
    """裁决 1 · 映射修复有效性：``M_N2`` 的 0.08% 中位净夏普由负转正且 ``|realized BTC beta| <= beta_cap``；
    ``M_B3`` 的 0.10% 中位日线最大回撤不深于 ``mdd_floor``，且 0.08% 中位净夏普 ``>= b3_sharpe_floor``。全部按 3 种子中位数判定。"""
    n2, n2_old, b3, b3_old = models["M_N2"], originals["N2"], models["M_B3"], originals["B3"]
    sharpe = _median(n2, BASE_TAG, "metrics", "sharpe")
    beta = _median(n2, BASE_TAG, "metrics", "realized_btc_beta")
    mdd, b3_sharpe = _median(b3, STRESS_TAG, "metrics", "max_drawdown"), _median(b3, BASE_TAG, "metrics", "sharpe")
    checks = {
        "m_n2_base_sharpe_positive": sharpe is not None and sharpe > 0.0,
        "m_n2_abs_btc_beta_within_cap": beta is not None and abs(beta) <= beta_cap,
        "m_b3_stress_daily_mdd": mdd is not None and mdd >= -mdd_floor,
        "m_b3_base_sharpe": b3_sharpe is not None and b3_sharpe >= b3_sharpe_floor,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "values": {
            "m_n2_sharpe_base": sharpe, "n2_sharpe_base": _median(n2_old, BASE_TAG, "metrics", "sharpe"),
            "m_n2_btc_beta": beta, "n2_btc_beta": _median(n2_old, BASE_TAG, "metrics", "realized_btc_beta"), "beta_cap": beta_cap,
            "m_b3_daily_mdd_stress": mdd, "b3_daily_mdd_stress": _median(b3_old, STRESS_TAG, "metrics", "max_drawdown"),
            "mdd_floor": mdd_floor, "m_b3_sharpe_base": b3_sharpe, "b3_sharpe_floor": b3_sharpe_floor,
        },
    }


def verdict_round15_baseline(
    model: dict[str, Any], *, sharpe_floor: float = VALID_SHARPE_FLOOR, mdd_ceiling: float = VALID_MDD_CEILING,
    vol_ceiling: float = R15_VOL_CEILING, leverage_ceiling: float = R15_LEVERAGE_CEILING, n_phases: int = len(bt.PHASE_HOURS),
) -> dict[str, Any]:
    """裁决 2 · Round 1.5 有效基线（规格书第 3 节 2），七项同时达成：

    * 0.08% 基准档 3 种子中位净夏普 ``>= sharpe_floor``，且至少 2/3 种子为正；
    * 0.10% 压力档中位净夏普 ``> 0`` 且日线最大回撤不深于 ``mdd_ceiling``；
    * 6 相位日频敏感性全部相位的中位净夏普为正；
    * 实际年化波动 ``<= vol_ceiling``、盯市名义杠杆最高 ``<= leverage_ceiling``。这两项是风控目标，按**每一个种子**判定
      （取 3 个种子的最大值）；``passed_on_seed_medians`` 另给按种子中位数判定的结果，两种口径都落盘。
    """
    base, stress = _median(model, BASE_TAG, "metrics", "sharpe"), _median(model, STRESS_TAG, "metrics", "sharpe")
    mdd = _median(model, STRESS_TAG, "metrics", "max_drawdown")
    positive = sum(1 for seed in model["seeds"] if (_seed_sharpe(model, seed, BASE_TAG) or 0.0) > 0.0)
    needed = -(-2 * len(model["seeds"]) // 3)  # 至少 2/3 的种子为正
    phases = [(model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in model["phases"]]
    vol = _seed_stats(model["seed_levels"][seed][BASE_TAG]["ann_vol"] for seed in model["seeds"])
    leverage = _risk(model, BASE_TAG, "max_mtm_leverage")

    def within(stats: dict[str, Any], ceiling: float, key: str) -> bool:
        return stats[key] is not None and stats[key] <= ceiling

    checks = {
        "median_sharpe_base": base is not None and base >= sharpe_floor,
        "two_thirds_seeds_positive_base": positive >= needed,
        "median_sharpe_stress_positive": stress is not None and stress > 0.0,
        "median_daily_mdd_stress": mdd is not None and mdd >= -mdd_ceiling,
        "all_six_phases_positive": len(phases) == n_phases and all(value is not None and value > 0.0 for value in phases),
        "ann_vol_within_ceiling_every_seed": within(vol, vol_ceiling, "max"),
        "mtm_leverage_within_ceiling_every_seed": within(leverage, leverage_ceiling, "max"),
    }
    on_medians = {
        **checks, "ann_vol_within_ceiling_every_seed": within(vol, vol_ceiling, "median"),
        "mtm_leverage_within_ceiling_every_seed": within(leverage, leverage_ceiling, "median"),
    }
    return {
        "passed": all(checks.values()), "checks": checks, "passed_on_seed_medians": all(on_medians.values()),
        "values": {
            "median_sharpe_base": base, "sharpe_floor": sharpe_floor, "median_sharpe_stress": stress, "median_daily_mdd_stress": mdd,
            "mdd_ceiling": mdd_ceiling, "n_seeds_positive": positive, "n_seeds_needed": needed, "n_seeds": len(model["seeds"]),
            "phase_medians": phases, "ann_vol": vol, "vol_ceiling": vol_ceiling, "max_mtm_leverage": leverage,
            "leverage_ceiling": leverage_ceiling,
        },
    }


# --------------------------------------------------------------------------------------
# 配对区块重采样、残差标签增益与 50/50 事前等波动拼合
# --------------------------------------------------------------------------------------
def _block_index(n: int, block_days: int, n_boot: int, seed: int) -> np.ndarray:
    """循环区块重采样的下标 ``[n_boot, n]``：每次有放回抽 ``ceil(n / block_days)`` 个连续 ``block_days`` 天的区块（首尾相接），截回 ``n`` 天。"""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block_days)))
    return ((starts[:, :, None] + np.arange(block_days)) % n).reshape(n_boot, -1)[:, :n]


def paired_block_bootstrap(
    left: dict[str, tuple[list[str], list[float]]], right: dict[str, tuple[list[str], list[float]]], *, block_days: int = BLOCK_DAYS,
    n_boot: int = BOOT_B, seed: int = BOOT_SEED, confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """两条策略各若干个种子的日收益共用同一组循环区块：每次重采样对每条序列重算净夏普，再取「左侧种子中位数 − 右侧种子中位数」，
    置信区间取重采样分布的分位（区块口径与 :func:`block_bootstrap` 相同，统计量换成跨种子中位数之差）。点估计是两条策略各自
    跨种子中位净夏普之差，与入库汇总的口径一致。"""
    left_seeds, right_seeds = sorted(left), sorted(right)
    if not left_seeds or not right_seeds:
        raise ValueError("两侧都要有至少一个种子的日收益序列")
    source = {f"left:{s}": left[s] for s in left_seeds}
    source.update({f"right:{s}": right[s] for s in right_seeds})
    names = list(source)
    _, aligned = align_series(source)
    n, cut = aligned[names[0]].size, len(left_seeds)
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    sharpe = np.vstack([_block_sharpes(aligned[name], index, n_boot) for name in names])  # [序列, 重采样]
    diff = np.median(sharpe[:cut], axis=0) - np.median(sharpe[cut:], axis=0)
    bounds = _interval(diff, (1.0 - confidence) / 2.0)
    left_point = float(np.median([bt.sharpe_of(aligned[name]) for name in names[:cut]]))
    right_point = float(np.median([bt.sharpe_of(aligned[name]) for name in names[cut:]]))
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "n_series": len(names),
        "left_sharpe": left_point, "right_sharpe": right_point, "point": left_point - right_point, "ci_low": low, "ci_high": high,
        "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
    }


def verdict_residual_gain(
    models: dict[str, dict[str, Any]], pairs: tuple[tuple[str, str, str], ...] = P10_RESIDUAL_PAIRS
) -> dict[str, Any]:
    """裁决 3 · 残差标签增益：逐对比较 ``R − M`` 在 0.08% 与 0.10% 的中位净夏普增量，并给 10 天循环区块重采样的 90% 置信区间。
    规格书没有给这一条的通过阈值，所以只描述：``summary`` 数出点估计为正、区间不含 0 的配对数。"""
    out: dict[str, Any] = {"pairs": {}, "n_pairs": len(pairs)}
    for name, r_code, m_code in pairs:
        left, right = models[r_code], models[m_code]
        item: dict[str, Any] = {"residual": r_code, "mapping": m_code}
        for label, tag in (("base", BASE_TAG), ("stress", STRESS_TAG)):
            before, after = _median(right, tag, "metrics", "sharpe"), _median(left, tag, "metrics", "sharpe")
            boot = paired_block_bootstrap(left["series"][tag], right["series"][tag]) if left["series"].get(tag) and right["series"].get(tag) else None
            item[label] = {
                "tag": tag, "median_sharpe_mapping": before, "median_sharpe_residual": after, "gain": _gap(after, before), "bootstrap": boot,
                "positive_and_excludes_zero": boot is not None and boot["point"] > 0.0 and boot["excludes_zero"],
            }
        out["pairs"][name] = item
    out["summary"] = {
        label: {
            "n_positive": sum(1 for item in out["pairs"].values() if (item[label]["gain"] or 0.0) > 0.0),
            "n_ci_excluding_zero": sum(1 for item in out["pairs"].values() if item[label]["bootstrap"] and item[label]["bootstrap"]["excludes_zero"]),
            "n_positive_and_excluding_zero": sum(1 for item in out["pairs"].values() if item[label]["positive_and_excludes_zero"]),
        }
        for label in ("base", "stress")
    }
    return out


def equal_vol_blend(
    ai: np.ndarray, rule: np.ndarray, *, lookback: int = BLEND_LOOKBACK, min_days: int = BLEND_MIN_DAYS
) -> dict[str, Any]:
    """50/50 事前等波动拼合（规格书第 3 节 4 的只读诊断）：第 d 天两条腿的权重由截至 d − 1 的最近 ``lookback`` 个已闭合日的
    已实现波动按 ``1 / σ`` 归一得到（两条腿事前等风险）；已闭合日不足 ``lookback`` 天时用上全部已闭合日；不足 ``min_days`` 天、
    或某条腿的波动近零时按资金 50 / 50。"""
    ai, rule = np.asarray(ai, dtype=float), np.asarray(rule, dtype=float)
    if ai.ndim != 1 or ai.shape != rule.shape:
        raise ValueError("两条腿的日收益必须是一维等长序列（已对齐到共同日期）")
    weight = np.full(ai.size, 0.5)
    for day in range(min_days, ai.size):
        first = max(0, day - lookback)  # 已闭合日不足 lookback 天时用上全部已闭合日（至少 min_days 天）
        sigma_ai, sigma_rule = ai[first:day].std(ddof=1), rule[first:day].std(ddof=1)
        if sigma_ai > bt.VOL_FLOOR and sigma_rule > bt.VOL_FLOOR:
            weight[day] = (1.0 / sigma_ai) / (1.0 / sigma_ai + 1.0 / sigma_rule)
    return {"returns": weight * ai + (1.0 - weight) * rule, "weight_ai": weight, "lookback": lookback, "min_days": min_days}


def _nav_metrics(returns: np.ndarray, dates: list[str]) -> dict[str, Any]:
    """一条日收益序列的绩效（净值 = Π(1 + r)，锁定裁判层的指标定义；小时级回撤这里按日净值计算）。"""
    nav = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    metrics = bt.performance(
        [datetime.fromisoformat(day).date() for day in dates], nav, hourly_equity=nav, btc_ret={}, initial_equity=1.0, periods_per_year=365
    )
    return {key: metrics[key] for key in ("total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown")}


# --------------------------------------------------------------------------------------
# 与现役纯规则基准的互补性（只读诊断，规格书第 3 节 4）
# --------------------------------------------------------------------------------------
def rule_context(
    dates: list[str], returns: dict[str, np.ndarray], code: str, daily: dict[str, Any], focus_month: str | None = None
) -> dict[str, Any]:
    """某条纯规则序列的亏损日、最差自然月、日线最大回撤区间（点名月份不是最差月时另列一行）里各条序列的同期表现。"""
    months = _month_returns(daily["dates"], daily["nav"])
    worst = min(months, key=months.get)
    peak, trough, depth = _drawdown_episode(daily["nav"])
    first, last = daily["dates"][peak], daily["dates"][trough]
    masks = {
        f"{code} 亏损日（日收益 < 0）": np.array([value < 0 for value in returns[code]]),
        f"{code} 最差自然月 {worst}": np.array([day[:7] == worst for day in dates]),
        f"{code} 最大回撤区间 {first} → {last}": np.array([first < day <= last for day in dates]),
    }
    if focus_month and focus_month != worst:
        masks[f"{focus_month}（规格书点名的月份）"] = np.array([day[:7] == focus_month for day in dates])
    out: dict[str, Any] = {
        "code": code, "worst_month": worst, "worst_month_return": months[worst],
        "drawdown": {"peak_date": first, "trough_date": last, "depth": depth}, "intervals": {},
    }
    for label, mask in masks.items():
        rows: dict[str, Any] = {}
        for name, values in returns.items():
            picked = values[mask]
            rows[name] = (
                None if picked.size == 0
                else {
                    "mean_return": float(picked.mean()), "cum_return": float(np.prod(1.0 + picked) - 1.0),
                    "positive_share": float((picked > 0).mean()), "flat": bool(np.all(picked == 0.0)),  # flat = 这段日子里没有盈亏
                }
            )
        out["intervals"][label] = {"n_days": int(mask.sum()), "contiguous": "亏损日" not in label, "series": rows}
    return out


def complementarity(
    models: dict[str, dict[str, Any]], rules: dict[str, dict[str, Any]], *, passed: list[str]
) -> dict[str, Any]:
    """七场模型（中位种子、基准档）与 ``T3_ASVOL`` / ``T3`` 的日收益相关系数、``T3_ASVOL`` 参照区间里的同期表现、各模型对
    ``T3_ASVOL`` 的净夏普差（共同日期区块重采样区间），以及通过有效基线的模型的 50/50 事前等波动拼合。缺 ``T3_ASVOL`` 的
    本地逐日净值时相关各格为 None。"""
    anchor = P10_RULES[0][0]
    if rules[anchor]["daily"] is None:
        return {"source": None, "correlation": None, "seed_correlation": None, "context": None, "bootstrap": None, "blend": [], "n_days": None}
    series = {code: model["daily"][model["median_seed"]] for code, model in models.items()}
    for code, _ in P10_RULES:
        if rules[code]["daily"] is not None:
            series[code] = (rules[code]["daily"]["dates"], _daily_returns(rules[code]["daily"]["nav"]).tolist())
    dates, returns = align_series(series)
    seed_corr = {}
    for code, model in models.items():
        values = {}
        for seed in model["seeds"]:
            _, pair = align_series({code: model["daily"][seed], anchor: series[anchor]})
            values[seed] = float(np.corrcoef(pair[code], pair[anchor])[0, 1])
        seed_corr[code] = {"min": float(np.min(list(values.values()))), "max": float(np.max(list(values.values()))), "seeds": values}
    boot = block_bootstrap(returns)
    blend = []
    for code in passed:
        result = equal_vol_blend(returns[code], returns[anchor])
        weights = result["weight_ai"]
        blend.append({
            "code": code, "seed": models[code]["median_seed"], "lookback": result["lookback"], "min_days": result["min_days"],
            "blend": _nav_metrics(result["returns"], dates), "ai": _nav_metrics(returns[code], dates), "rule": _nav_metrics(returns[anchor], dates),
            "weight_ai_mean": float(weights.mean()), "weight_ai_min": float(weights.min()), "weight_ai_max": float(weights.max()),
        })
    return {
        "source": rules[anchor]["daily_source"], "n_days": len(dates), "names": list(returns), "correlation": correlation_matrix(returns),
        "seed_correlation": seed_corr, "context": rule_context(dates, returns, anchor, rules[anchor]["daily"], P10_FOCUS_MONTH),
        "bootstrap": {"levels": boot["levels"], "diffs": {code: boot["diffs"][f"{code}|{anchor}"] for code in models}}, "blend": blend,
    }


def check_p10_runs(models: dict[str, dict[str, Any]], originals: dict[str, dict[str, Any]]) -> None:
    """受控实验的自洽核对：七场的交易映射开关必须逐键相同；Group R 相对 Group M 只多出 ``label_mode: cs_residual``；
    阶段九参照不得带阶段十的键。对不上直接报错（配置没有按登记的方式跑）。"""
    mappings = {json.dumps(model["mapping"], sort_keys=True) for model in models.values()}
    if len(mappings) != 1 or None in mappings:
        raise ValueError("七场阶段十运行的交易映射开关不一致（或缺少 mapping 段），不是同一套映射下的受控实验")
    for code, model in models.items():
        residual = code.startswith("R_")
        if (model["label_mode"] == "cs_residual") != residual or (not residual and model["label_mode"] is not None):
            raise ValueError(f"{code} 的标签口径 {model['label_mode']!r} 与所在组别不符（Group R = cs_residual，Group M = absolute）")
        if residual:  # Group R 没有阶段九原版：它的对照是同一模型的 Group M（下面单独核对）
            continue
        original = originals[P10_ORIGINALS[code]]
        if original["mapping"] is not None or original["label_mode"] is not None:
            raise ValueError(f"阶段九参照 {original['run_id']} 带着阶段十的开关，不能当作原版")
        if original["params"] != model["params"] or original["kind"] != model["kind"]:
            raise ValueError(f"{code} 与阶段九参照 {original['run_id']} 的模型配置不同，不能当作「只改映射」的对照")
    for _name, r_code, m_code in P10_RESIDUAL_PAIRS:
        left, right = models[r_code], models[m_code]
        if left["params"] != right["params"] or left["kind"] != right["kind"]:
            raise ValueError(f"{r_code} 与 {m_code} 的模型配置不同，不能当作「只改标签」的对照")


# --------------------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------------------
def _mapping_text(mapping: dict[str, Any]) -> str:
    return (
        f"{mapping['decision_hours']}H 决策（每天 00:00 UTC）、预测去均值（{mapping['signal_mode']}）、"
        f"状态机读{'盯市权重' if mapping['weight_state_mode'] == bt.MTM else '目标权重'}（{mapping['weight_state_mode']}）、"
        f"净敞口上限 {mapping['net_exposure_cap']:.2f}、组合波动目标 {mapping['portfolio_vol_target_ann']:.0%}"
        f"（{mapping['portfolio_vol_lookback_days']} 日回看 / 至少 {mapping['portfolio_vol_min_days']} 日 / "
        f"缩放 [{mapping['portfolio_vol_scale_min']:g}, {mapping['portfolio_vol_scale_max']:.2f}]）"
    )


def build_p10_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成阶段十 Round 1.5 的对比报告；返回 ``{"markdown", "data"}``，落盘用 :func:`write_report`。

    数据来源：七场阶段十运行与阶段九参照 ``B1 / B2 / B3 / N2`` 的入库汇总（日收益序列就在汇总里）；``T3_ASVOL`` 与 ``T3`` 的
    指标取自各自的入库汇总，日收益取自本地逐日净值 ``outputs/<run_id>/daily_nav.csv``（不入库的明细，已与入库汇总交叉核对）。
    不重跑、不重训、不调参；三条裁决只按规格书第 3 节的原文判定。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    models = {code: load_p10_run(code, run_id, root) for code, run_id in P10_RUNS}
    originals = {code: load_p10_run(code, run_id, root) for code, run_id in AI_RUNS if code in P10_ORIGINALS.values()}
    rule_runs = {run.code: run for run in RULE_RUNS}
    rules = {code: load_rule_run(rule_runs[code], root) for code, _ in P10_RULES}
    check_p10_runs(models, originals)
    windows = {
        (_clock(run["window"]["oos_start"]), _clock(run["window"]["oos_end"]), run["window"]["n_days"])
        for run in (*models.values(), *originals.values(), *rules.values())
    }
    if len(windows) != 1:
        raise ValueError(f"阶段十七场、阶段九参照与纯规则两场的样本外窗口不一致，不能同台对比：{sorted(windows)}")
    if len({tuple(run["seeds"]) for run in (*models.values(), *originals.values())}) != 1:
        raise ValueError("七场阶段十运行与阶段九参照的种子不相同，不能按同号种子比较")
    window = dict(rules[P10_RULES[0][0]]["window"])
    note = research_window_note({"run_id": "p10_compare", "smoke": False, "window": {"oos_start": window["oos_start"], "oos_end": window["oos_end"]}})
    codes = list(models)
    baseline = {code: verdict_round15_baseline(model) for code, model in models.items()}
    passed = [code for code, item in baseline.items() if item["passed"]]
    verdicts: dict[str, Any] = {
        "mapping_repair": verdict_mapping_repair(models, originals),
        "valid_baseline": {"models": baseline, "passed": passed, "n_passed": len(passed)},
        "residual_gain": verdict_residual_gain(models),
    }
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "research_window_note": note,
        "codes": codes, "groups": {"M": [code for code in codes if code.startswith("M_")], "R": [code for code in codes if code.startswith("R_")]},
        "mapping": models[codes[0]]["mapping"], "runs": {code: _public(model) for code, model in models.items()},
        "originals": {code: _public(model) for code, model in originals.items()},
        "rules": {code: {key: value for key, value in run.items() if key != "daily"} for code, run in rules.items()},
        "mapping_vs_phase9": mapping_changes(models, originals), "verdicts": verdicts,
        "flat_stretch": {code: flat_stretch(model["series"][BASE_TAG]) for code, model in {**models, **originals}.items()},
        "strongest": max(codes, key=lambda code: _median(models[code], BASE_TAG, "metrics", "sharpe") or -math.inf),
        "complementarity": complementarity(models, rules, passed=passed),
        "thresholds": {
            "mapping_repair": {"beta_cap": MAPPING_BETA_CAP, "mdd_floor": MAPPING_MDD_FLOOR, "m_b3_sharpe_floor": MAPPING_B3_SHARPE_FLOOR},
            "valid_baseline": {
                "sharpe_floor": VALID_SHARPE_FLOOR, "mdd_ceiling": VALID_MDD_CEILING, "vol_ceiling": R15_VOL_CEILING,
                "leverage_ceiling": R15_LEVERAGE_CEILING,
            },
            "bootstrap": {"block_days": BLOCK_DAYS, "n_boot": BOOT_B, "seed": BOOT_SEED, "confidence": BOOT_CONFIDENCE},
            "blend": {"lookback": BLEND_LOOKBACK, "min_days": BLEND_MIN_DAYS},
        },
    }
    header = [
        "# 阶段十独立 AI 线 Round 1.5：交易映射修复 + 横截面残差标签对照（Group M / Group R）与预登记裁决", "",
        *( [f"- 窗口性质：{RESEARCH_WINDOW_NOTE}"] if note else [] ),
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天；七场 AI 运行、阶段九参照与纯规则 "
        "`T3_ASVOL` / `T3` 同窗）",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：七场阶段十运行与阶段九参照 `B1` / `B2` / `B3` / `N2` 取自已入库的运行汇总 `reports/indep_ai/<run_id>/summary.json`"
        "（日收益序列就在汇总里）；`T3_ASVOL` / `T3` 的指标取自其入库汇总，日收益取自本地逐日净值 `outputs/<run_id>/daily_nav.csv`"
        "（不入库的明细，已与入库汇总的天数、期末净值交叉核对）。本报告不重跑、不重训、不调参。",
        f"- 交易映射（七场相同）：{_mapping_text(data['mapping'])}；Group M 用绝对收益标签，Group R 用单时间戳横截面残差标签"
        "（相对 Group M 的唯一改动）",
        "- 口径：每格是 3 个固定种子 [42, 1024, 2026] 的中位数 [min, max]（逐项指标在 3 个种子上取中位数与最小 / 最大值）；"
        "基准成本档为永续单边 0.08% + 真实资金费率；净夏普在日权益序列上按 365 天年化。预登记裁决只按规格书第 3 节的原文判定，"
        "不含任何可调口径。",
    ]
    return {"markdown": p10_markdown(data, header), "data": data}


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _risk_span(model: dict[str, Any], tag: str, key: str, digits: int = 3) -> str:
    return span(_risk(model, tag, key), lambda value: fmt(value, digits))


def _p10_performance_sections(data: dict[str, Any]) -> list[Block]:
    runs, originals, codes = data["runs"], data["originals"], data["codes"]
    every = [*codes, *originals]  # 七场阶段十运行 + 四场阶段九参照（同一张表里标「阶段九」）
    names = [f"种子 {seed}" for seed in runs[codes[0]]["seeds"]]

    def name(code: str) -> str:
        return f"`{code}`" if code in runs else f"`{code}`（阶段九）"

    def model_of(code: str) -> dict[str, Any]:
        return runs[code] if code in runs else originals[code]

    def leverage(model: dict[str, Any], tag: str) -> str:
        return _risk_span(model, tag, "max_mtm_leverage")

    sections: list[Block] = [(
        "一页对照（基准成本档：永续单边 0.08% + 真实资金费率；每格：3 种子中位数 [min, max]）",
        "「盯市名义杠杆最高」= 逐小时 Σ|持仓 × 最新价| / 权益 的最大值在 3 个种子上的中位数 [min, max]；RankIC 取全部样本外拼接的真实标签。",
        ["模型", "run_id", "RankIC", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤", "realized BTC beta", "月均单边换手",
         "盯市名义杠杆最高"],
        [
            [name(code), f"`{model_of(code)['run_id']}`", span(model_of(code)["diagnostics"].get("mean_rank_ic"), _four),
             _cell(model_of(code), BASE_TAG, "metrics", "sharpe", _two), _cell(model_of(code), BASE_TAG, "metrics", "ann_return", pct),
             _cell(model_of(code), BASE_TAG, "metrics", "ann_vol", pct), _cell(model_of(code), BASE_TAG, "metrics", "max_drawdown", pct),
             _cell(model_of(code), BASE_TAG, "metrics", "max_drawdown_hourly", pct),
             _cell(model_of(code), BASE_TAG, "metrics", "realized_btc_beta", lambda value: fmt(value, 3)),
             _cell(model_of(code), BASE_TAG, "turnover", "monthly_one_way_turnover", pct), leverage(model_of(code), BASE_TAG)]
            for code in every
        ],
    )]
    sections.append((
        "0.08% 基准档与 0.10% 压力档（每格：3 种子中位数 [min, max]）",
        "换手、回撤与盯市杠杆在各成本档各自独立重放的账本上计算（组合波动缩放让各档账本各有自己的路径）。",
        ["模型", "档位", "净夏普", "净年化", "月均单边换手", "日线最大回撤", "小时级最大回撤", "realized BTC beta", "盯市名义杠杆最高",
         "净夏普为正的种子"],
        [
            [name(code), LEVEL_LABELS[tag], _cell(model_of(code), tag, "metrics", "sharpe", _two), _cell(model_of(code), tag, "metrics", "ann_return", pct),
             _cell(model_of(code), tag, "turnover", "monthly_one_way_turnover", pct), _cell(model_of(code), tag, "metrics", "max_drawdown", pct),
             _cell(model_of(code), tag, "metrics", "max_drawdown_hourly", pct),
             _cell(model_of(code), tag, "metrics", "realized_btc_beta", lambda value: fmt(value, 3)), leverage(model_of(code), tag),
             f"{_positive_seeds(model_of(code), tag)} / {len(model_of(code)['seeds'])}"]
            for code in every for tag in PHASE_TAGS
        ],
    ))
    changes = data["mapping_vs_phase9"]

    def arrow(cell: dict[str, Any], render) -> str:
        if cell["before"] is None and cell["after"] is None:
            return DASH
        return f"{render(cell['before'])} → {render(cell['after'])}（{_signed(cell['delta'], render)}）"

    cells = (  # (档, 标签, 键, 文字, 渲染)：任务书第三节第 1 问点名的指标
        (BASE_TAG, "0.08%", "sharpe", "净夏普", _two), (BASE_TAG, "0.08%", "ann_vol", "年化波动", pct),
        (BASE_TAG, "0.08%", "realized_btc_beta", "realized BTC beta", lambda value: fmt(value, 3)),
        (BASE_TAG, "0.08%", "max_mtm_leverage", "盯市名义杠杆最高", lambda value: fmt(value, 3)),
        (STRESS_TAG, "0.10%", "sharpe", "净夏普", _two), (STRESS_TAG, "0.10%", "monthly_one_way_turnover", "月均单边换手", pct),
        (STRESS_TAG, "0.10%", "max_drawdown", "日线最大回撤", pct), (STRESS_TAG, "0.10%", "max_drawdown_hourly", "小时级最大回撤", pct),
    )
    sections.append((
        "映射修复前后：Group M 对阶段九原版（每格：阶段九原版 → Group M（变化）；都是 3 种子中位数）",
        "交易映射是两组之间唯一的差别：阶段九原版是 4H 决策、预测不去均值、状态机读目标权重、没有净敞口上限与组合波动缩放。",
        ["指标", *(f"`{m_code}` 对 `{code}`" for m_code, code in P10_ORIGINALS.items())],
        [[f"{label} {text}", *(arrow(changes[m_code][tag][key], render) for m_code in P10_ORIGINALS)] for tag, label, key, text, render in cells],
    ))
    sections.append((
        "逐种子净夏普（固定 3 个种子 [42, 1024, 2026]；B1 / M_B1 岭回归是解析解，三个种子结果相同）",
        "",
        ["模型", *names, "中位种子", "为正的种子（0.08%）", "为正的种子（0.10%）"],
        [
            [name(code), *(fmt(_seed_sharpe(model_of(code), seed, BASE_TAG), 2) for seed in model_of(code)["seeds"]),
             model_of(code)["median_seed"], f"{_positive_seeds(model_of(code), BASE_TAG)} / {len(model_of(code)['seeds'])}",
             f"{_positive_seeds(model_of(code), STRESS_TAG)} / {len(model_of(code)['seeds'])}"]
            for code in every
        ],
    ))
    sections.append((
        "成本压力（5 档净夏普；每格：3 种子中位数 [min, max]）",
        "四档永续单边 0.05% / 0.08% / 0.10% / 0.15% 另加小资金 Maker 专项档（常规调仓 0.03%、缺线强平 0.08%），各档都已扣除真实资金费率。",
        ["模型", *(LEVEL_LABELS[tag] for tag, _ in LEVELS)],
        [[name(code), *(_cell(model_of(code), tag, "metrics", "sharpe", _two) for tag, _ in LEVELS)] for code in every],
    ))
    hours = list(runs[codes[0]]["phases"])
    rows = []
    for code in every:
        model = model_of(code)
        medians = [(model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in hours]
        known = [value for value in medians if not _blank(value)]
        rows.append(
            [name(code), *(span(model["phases"][hour]["metrics"].get("sharpe"), _two) for hour in hours),
             fmt(max(known) - min(known), 2) if known else DASH, fmt(min(known), 2) if known else DASH,
             "是" if known and len(known) == len(hours) and min(known) > 0 else "否"]
        )
    sections.append((
        "6 相位日频敏感性（基准成本档；同一份样本外预测，每天只在一个固定的 UTC 小时决策；每格：3 种子中位数 [min, max]）",
        "阶段十的主回测就是 00:00 相位（每天只在 00:00 UTC 决策）；中位极差 = 6 个相位中位净夏普的最大值 − 最小值。",
        ["模型", *(f"{int(hour):02d}:00" for hour in hours), "中位极差", "全相位中位最小值", "6 相位全正"], rows,
    ))
    sections.append((
        "预测诊断（全部样本外拼接；每格：3 种子中位数 [min, max]）",
        "Group R 的模型学的是残差标签：「RankIC（残差）」按单时间戳排序与对绝对收益的 RankIC 逐位相等，「RMSE（残差）」才是它的训练目标上的误差。",
        ["模型", "RankIC", "RankIC（残差）", "ICIR", "IC t 统计量", "RMSE（绝对标签）", "RMSE（残差标签）"],
        [
            [name(code), span(model["diagnostics"].get("mean_rank_ic"), _four),
             span(model["diagnostics"].get("mean_rank_ic_residual"), _four) if "mean_rank_ic_residual" in model["diagnostics"] else DASH,
             span(model["diagnostics"].get("icir"), _two), span(model["diagnostics"].get("ic_t_stat"), _two),
             span(model["diagnostics"].get("rmse"), pct),
             span(model["diagnostics"].get("rmse_residual"), pct) if "rmse_residual" in model["diagnostics"] else DASH]
            for code, model in ((code, model_of(code)) for code in every)
        ],
    ))
    sections.append((
        "分年度净值倍数（基准成本档；每格：3 种子中位数 [min, max]）",
        "",
        ["模型", *PERIODS],
        [[name(code), *(span(next((row["nav"] for row in model_of(code)["yearly"] if row["period"] == period), None), mult) for period in PERIODS)]
         for code in every],
    ))
    flat = data["flat_stretch"]

    def flat_cell(code: str, seed: str) -> str:
        item = flat[code][seed]
        if item["first_traded_day"] is None:
            return f"全窗口空仓（{item['n_days']} 天）"
        return f"{item['first_traded_day'][:10]}（开头空仓 {item['leading_flat_days']} 天 / 全窗口 {item['flat_days']} 天）"

    sections.append((
        "空仓期（基准成本档；日收益恰为 0 的日子 = 当天没有持仓也没有成交）",
        "每格：首个非零日收益的日子（括号里是样本外窗口开头连续空仓的天数 / 全窗口日收益为 0 的天数）。预测幅度低于开仓门槛时状态机"
        "不开仓，所以同一段样本外窗口里各场实际在市的天数可能不同——比较回撤、换手与两条标签的净夏普差时要连同这张表一起看。",
        ["模型", *names], [[name(code), *(flat_cell(code, seed) for seed in runs[codes[0]]["seeds"])] for code in every],
    ))
    return sections


def _mark(ok: bool) -> str:
    return "达成" if ok else "未达成"


def _p10_verdict_sections(data: dict[str, Any]) -> list[Block]:
    codes, verdicts, limits = data["codes"], data["verdicts"], data["thresholds"]
    repair, values, checks = verdicts["mapping_repair"], verdicts["mapping_repair"]["values"], verdicts["mapping_repair"]["checks"]
    beta_cap, mdd_floor = limits["mapping_repair"]["beta_cap"], limits["mapping_repair"]["mdd_floor"]
    b3_floor = limits["mapping_repair"]["m_b3_sharpe_floor"]
    sections: list[Block] = [(
        "预登记裁决 1：映射修复有效性（Group M 对阶段九原版）",
        f"**总体：{'有效' if repair['passed'] else '未完全有效'}**——四项同时达成记为有效；夏普、beta 与回撤都是 3 种子中位数。",
        ["条件", "取值（阶段九原版 → Group M）", "门槛", "判定"],
        [
            ["`M_N2` 的 0.08% 中位净夏普由负转正", f"`N2` {fmt(values['n2_sharpe_base'], 2)} → `M_N2` {fmt(values['m_n2_sharpe_base'], 2)}", "> 0",
             _mark(checks["m_n2_base_sharpe_positive"])],
            ["`M_N2` 的 realized BTC beta 绝对值", f"`N2` {fmt(values['n2_btc_beta'], 3)} → `M_N2` {fmt(values['m_n2_btc_beta'], 3)}",
             f"≤ {beta_cap:.2f}", _mark(checks["m_n2_abs_btc_beta_within_cap"])],
            ["`M_B3` 的 0.10% 中位日线最大回撤", f"`B3` {pct(values['b3_daily_mdd_stress'])} → `M_B3` {pct(values['m_b3_daily_mdd_stress'])}",
             f"不深于 {pct(mdd_floor, 0)}", _mark(checks["m_b3_stress_daily_mdd"])],
            ["`M_B3` 的 0.08% 中位净夏普", fmt(values["m_b3_sharpe_base"], 2), f"≥ {b3_floor:.2f}", _mark(checks["m_b3_base_sharpe"])],
        ],
    )]
    baseline, valid = verdicts["valid_baseline"], limits["valid_baseline"]
    rows = []
    for code in codes:
        item = baseline["models"][code]
        v, c = item["values"], item["checks"]
        phases = [value for value in v["phase_medians"] if not _blank(value)]
        verdict = "**成立**" if item["passed"] else "不成立"
        if not item["passed"] and item["passed_on_seed_medians"]:
            verdict += "（波动与杠杆若按种子中位数判定则成立）"
        rows.append(
            [f"`{code}`",
             f"{fmt(v['median_sharpe_base'], 2)}（{_mark(c['median_sharpe_base'])}）",
             f"{v['n_seeds_positive']} / {v['n_seeds']}（{_mark(c['two_thirds_seeds_positive_base'])}）",
             f"{fmt(v['median_sharpe_stress'], 2)}（{_mark(c['median_sharpe_stress_positive'])}）",
             f"{pct(v['median_daily_mdd_stress'])}（{_mark(c['median_daily_mdd_stress'])}）",
             f"{fmt(min(phases), 2) if phases else DASH}（{_mark(c['all_six_phases_positive'])}）",
             f"{pct(v['ann_vol']['median'])} / {pct(v['ann_vol']['max']) if not _blank(v['ann_vol']['max']) else DASH}"
             f"（{_mark(c['ann_vol_within_ceiling_every_seed'])}）",
             f"{fmt(v['max_mtm_leverage']['median'], 2)}x / {fmt(v['max_mtm_leverage']['max'], 2)}x"
             f"（{_mark(c['mtm_leverage_within_ceiling_every_seed'])}）", verdict]
        )
    passed = baseline["passed"]
    sections.append((
        "预登记裁决 2：Round 1.5 有效基线（七场中至少 1 场七项全部达成）",
        f"门槛：0.08% 中位净夏普 ≥ {valid['sharpe_floor']:.2f} 且至少 2/3 种子为正；0.10% 中位净夏普 > 0 且日线最大回撤不深于 "
        f"{valid['mdd_ceiling']:.0%}；6 相位全部为正；年化波动 ≤ {valid['vol_ceiling']:.0%}、盯市名义杠杆最高 ≤ {valid['leverage_ceiling']:.2f}x。"
        f"年化波动与盯市杠杆两格写的是「3 种子中位数 / 3 个种子里的最大值」，按最大值（每一个种子）判定。"
        f"**总体：{'成立' if passed else '不成立'}（{baseline['n_passed']} / {len(codes)} 场全部达成"
        f"{'：' + '、'.join(f'`{code}`' for code in passed) if passed else ''}）**",
        ["模型", "0.08% 中位净夏普", "为正的种子（0.08%）", "0.10% 中位净夏普", "0.10% 日线最大回撤", "6 相位中位净夏普的最小值",
         "年化波动：中位 / 最大", "盯市名义杠杆最高：中位 / 最大", "判定"], rows,
    ))
    gain = verdicts["residual_gain"]
    rows = []
    for item in gain["pairs"].values():
        for label, text in (("base", "0.08%"), ("stress", "0.10%")):
            block, boot = item[label], item[label]["bootstrap"]
            rows.append(
                [f"`{item['residual']}` 对 `{item['mapping']}`", text, fmt(block["median_sharpe_mapping"], 2), fmt(block["median_sharpe_residual"], 2),
                 _signed(block["gain"], _two), f"[{_signed(boot['ci_low'], _two)}, {_signed(boot['ci_high'], _two)}]" if boot else DASH,
                 ("是" if boot["excludes_zero"] else "否") if boot else DASH]
            )
    summary = gain["summary"]
    sections.append((
        f"预登记裁决 3：残差标签增益（Group R 对 Group M；净夏普差与 {BOOT_CONFIDENCE:.0%} 区块重采样区间）",
        f"规格书没有给这一条的通过阈值，只描述。中位净夏普增量 = R 的 3 种子中位数 − M 的 3 种子中位数；区间来自 R 与 M 各 3 个种子的日收益"
        f"共用同一组 {BLOCK_DAYS} 天循环区块（B = {BOOT_B}，种子 {BOOT_SEED}），每次重采样取「R 的种子中位数 − M 的种子中位数」。"
        f"0.08% 档：点估计为正 {summary['base']['n_positive']} / {gain['n_pairs']}、区间不含 0 {summary['base']['n_ci_excluding_zero']} / {gain['n_pairs']}；"
        f"0.10% 档：点估计为正 {summary['stress']['n_positive']} / {gain['n_pairs']}、区间不含 0 {summary['stress']['n_ci_excluding_zero']} / {gain['n_pairs']}。",
        ["对照（R 对 M）", "档位", "M 中位净夏普", "R 中位净夏普", "增量（R − M）", "增量的 90% 置信区间", "区间不含 0"], rows,
    ))
    return sections


def _p10_context_sections(data: dict[str, Any]) -> list[Block]:
    codes, comp = data["codes"], data["complementarity"]
    anchor = P10_RULES[0][0]
    if comp["correlation"] is None:
        return [
            (
                "与现役最优纯规则 T3_ASVOL 的相关性、参照区间表现与 50/50 拼合",
                "缺少 T3_ASVOL 的本地逐日净值（不入库的明细），本节各格记 -；三条预登记裁决不受影响。", ["项目"], [[DASH]],
            )
        ]
    names, levels = comp["names"], comp["bootstrap"]["levels"]
    sections: list[Block] = [(
        f"日收益相关系数矩阵（基准成本档；七场模型取中位种子；共同日期 {comp['n_days']} 天）",
        "最右一列是各模型三个种子各自与 T3_ASVOL 的相关系数区间 [min, max]；对角线记 -。",
        ["序列", *names, "与 T3_ASVOL 的相关系数：三个种子 [min, max]"],
        [
            [f"`{name}`", *(fmt(comp["correlation"][name][other], 3) for other in names),
             f"[{fmt(comp['seed_correlation'][name]['min'], 3)}, {fmt(comp['seed_correlation'][name]['max'], 3)}]" if name in codes else DASH]
            for name in names
        ],
    )]
    anchor_sharpe = levels[anchor]["point"]
    sections.append((
        "同窗同成本对照现役最优纯规则 T3_ASVOL（双分支对照铁律的事实陈述，不构成验收）",
        f"铁律要求 AI 分支在同一成本档、同一窗口上显著跑赢纯规则分支才算胜出，否则以纯规则分支为准；T3_ASVOL 的净夏普 "
        f"{fmt(anchor_sharpe, 2)} 取自共同日期上的本地逐日净值。下表只陈述事实，是否「显著」由研发团队裁定。",
        ["模型", "净夏普（0.08%）", "T3_ASVOL 净夏普（0.08%）", "净夏普差（模型 − T3_ASVOL）", "净夏普差的 90% 置信区间", "点估计跑赢 T3_ASVOL",
         "差值区间不含 0"],
        [
            [f"`{code}`", fmt(levels[code]["point"], 2), fmt(anchor_sharpe, 2), _signed(item["point"], _two),
             f"[{_signed(item['ci_low'], _two)}, {_signed(item['ci_high'], _two)}]", "跑赢" if item["point"] > 0 else "未跑赢",
             "是" if item["excludes_zero"] else "否"]
            for code, item in comp["bootstrap"]["diffs"].items()
        ],
    ))
    context, drawdown = comp["context"], comp["context"]["drawdown"]
    sections.append((
        "T3_ASVOL 的参照区间（基准成本档的本地逐日净值）",
        "",
        ["项目", "取值"],
        [
            ["T3_ASVOL 最差自然月", f"{context['worst_month']}（{pct(context['worst_month_return'])}）"],
            ["T3_ASVOL 日线最大回撤区间", f"{drawdown['peak_date']}（峰）→ {drawdown['trough_date']}（谷），深度 {pct(drawdown['depth'])}"],
        ],
    ))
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
                + "七场模型都是各自的中位种子（基准档）；`T3_ASVOL` 一行是参照；「空仓」= 这段日子里没有盈亏。",
                ["序列", "平均日收益", "区间复利收益", "为正的天数占比"], rows,
            )
        )
    blend, blend_cfg = comp["blend"], data["thresholds"]["blend"]
    if not blend:
        sections.append(("50/50 事前等波动拼合诊断（只读）", "没有模型通过「有效基线成立」，按规格书第 3 节 4 不给出拼合诊断。", ["项目"], [[DASH]]))
        return sections
    sections.append((
        "50/50 事前等波动拼合诊断（只读；仅对通过「有效基线」的模型给出）",
        f"**这不是真实统一账户账本**，只作阶段十一统一账户联合回放的立项依据：两条腿各自的基准档账本按日净值拼接，第 d 天的权重只用"
        f"截至 d − 1 的最近 {blend_cfg['lookback']} 个已闭合日的已实现波动按 1 / σ 归一（不足 {blend_cfg['min_days']} 天或某条腿波动近零时"
        "按资金 50 / 50），不计两层之间的调仓成本，也不考虑保证金共用与腿间风控联动。",
        ["模型（中位种子）", "AI 净夏普", "T3_ASVOL 净夏普", "拼合净夏普", "拼合净年化", "拼合年化波动", "拼合日线最大回撤", "日收益相关系数",
         "AI 腿平均权重（最小 ~ 最大）"],
        [
            [
                f"`{item['code']}`（种子 {item['seed']}）", fmt(item["ai"]["sharpe"], 2), fmt(item["rule"]["sharpe"], 2),
                fmt(item["blend"]["sharpe"], 2), pct(item["blend"]["ann_return"]), pct(item["blend"]["ann_vol"]),
                pct(item["blend"]["max_drawdown"]), fmt(comp["correlation"][item["code"]][anchor], 3),
                f"{pct(item['weight_ai_mean'], 1)}（{pct(item['weight_ai_min'], 1)} ~ {pct(item['weight_ai_max'], 1)}）",
            ]
            for item in blend
        ],
    ))
    return sections


P10_NOTES: tuple[str, ...] = (
    "裁决 2 的「年化波动 ≤ 22%、盯市名义杠杆最高 ≤ 1.30×」是风控目标，按每一个种子判定（取 3 个种子的最大值）；其余各项按 3 种子"
    "中位数（为正的种子数按种子逐个数）。若这两项改按种子中位数判定，结果见 comparison.json 里的 passed_on_seed_medians。",
    "裁决 3 的置信区间：R 与 M 各 3 个种子的该档日收益共用同一组 10 天循环区块（B = 1000，种子 42），每次重采样对每条序列重算净夏普后取"
    "「R 的种子中位数 − M 的种子中位数」；点估计是两边各自跨种子中位净夏普之差。规格书没有给这一条的通过阈值。",
    "「映射修复前后」里的盯市名义杠杆最高，是各个种子「逐小时 Σ abs(持仓 × 最新价) / 权益 的最大值」在 3 个种子上的中位数；"
    "B1 / M_B1 岭回归是解析解，三个种子结果相同，区间退化成一个点。",
    "相关系数与 50/50 拼合用各模型基准档中位种子的日收益；T3_ASVOL / T3 的日收益取自本地逐日净值（不入库的明细）。",
)


def _p10_note_section(data: dict[str, Any]) -> Block:
    reused = [code for code in data["codes"] if data["runs"][code].get("reused_predictions_from")]
    trained = [code for code in data["codes"] if not data["runs"][code].get("reused_predictions_from")]
    if reused:
        reuse_note = (
            f"样本外预测的来源：{', '.join(f'`{code}`' for code in reused)} 复用源运行已入库的样本外预测（data / universe / folds / window / "
            "model / seeds 六段配置逐键一致、预测文件完整，本场没有重新训练，逐折训练诊断照抄源运行，来源目录见各自的 summary.json）；"
            f"{', '.join(f'`{code}`' for code in trained)} 都是本场重新训练。"
        )
    else:
        reuse_note = "七场的样本外预测都是本场重新训练得到的，没有使用 --reuse-preds。"
    notes = (*P10_NOTES, reuse_note)
    return ("口径说明（工程侧确定，请研发团队确认）", "", ["#", "说明"], [[str(k + 1), text] for k, text in enumerate(notes)])


def p10_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = _p10_performance_sections(data) + _p10_verdict_sections(data) + _p10_context_sections(data) + [_p10_note_section(data)]
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return "\n".join(lines)


# ======================================================================================
# 阶段十一双路归因横向对比（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 第 4 节；入口 scripts/compare_phase11.py）
# ======================================================================================
# 与阶段十同理（模块集合被阶段九的隔离测试精确锁死），阶段十一的对比也住在本模块，只复用上面的读取、对齐、区块重采样与裁决
# 工具；同样不重跑、不重训、不调参。本节另读三类本地明细（都不入库，读前都与入库汇总交叉核对）：各场 AI 运行的样本外预测
# 与基准档账本（只读诊断 #2）、规则实验的逐日净值（互补性），以及 R_N2 的只读附录重放产物。
P11_OUT_DIR = "reports/indep_ai/phase11_dual_audit"
P11_RUNS: tuple[tuple[str, str, str, str], ...] = (  # (代号, run_id, 预测输入, 资金费过滤)：规格书 2.1 的 2×2 与规格书 3.1 的配对
    ("A0", "p11_ai_a0_rb2_ctrl", "原 R_B2 的 3 个单模型", "关"),
    ("A1", "p11_ai_a1_rb2_ens", "3 组不重叠 3 种子的原始预测等权集成", "关"),
    ("A2", "p11_ai_a2_rb2_fund", "原 R_B2 的 3 个单模型", "开（8 bps / 24h）"),
    ("A3", "p11_ai_a3_rb2_ens_fund", "3 组不重叠 3 种子的原始预测等权集成", "开（8 bps / 24h）"),
    ("R_N2", "p10_ai_r_n2_tcn100k", "R_N2 的 3 个单模型", "关"),
    ("R_N3", "p11_ai_r_n3_tcn300k", "R_N3 的 3 个单模型", "关"),
)
P11_REFERENCE = ("R_B2", "p10_ai_r_b2_lgbm")  # A0 的核对对象：A0 复用它的样本外预测，两场账本应逐项相同
P11_PAIRS: tuple[tuple[str, str, str], ...] = (  # (名称, 左, 右)：规格书 4.3.2 点名的五组配对
    ("A1 − A0", "A1", "A0"), ("A2 − A0", "A2", "A0"), ("A3 − A1", "A3", "A1"), ("A3 − A2", "A3", "A2"), ("R_N3 − R_N2", "R_N3", "R_N2"),
)
P11_LOCKED_GROUPS: tuple[tuple[int, int, int], ...] = ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))  # 规格书 2.2.1
P11_FUNDING_CAP = 0.0008  # 规格书 2.3.2：A2 / A3 锁定的唯一阈值
P11_ACTIVE_START = "2024-09-01"  # 规格书 4.3.5：共同活跃期起点（原树模型全部种子都已发生首笔成交的首日）
P11_ACTIVE_PAIRS: tuple[tuple[str, str, str], ...] = (("B2", "R_B2", "M_B2"), ("B3", "R_B3", "M_B3"), ("N2", "R_N2", "M_N2"))  # cs_residual (R) 对 absolute (M)
P11_TREE_MODELS: tuple[str, ...] = ("M_B2", "M_B3", "R_B2", "R_B3")  # 「原树模型」：共同活跃期起点那句话说的是这四场
P11_ACTIVE_RUNS: tuple[tuple[str, str], ...] = (  # 只在共同活跃期诊断里用到的另外四场阶段十运行
    ("M_B2", "p10_ai_m_b2_lgbm"), ("M_B3", "p10_ai_m_b3_catboost"), ("M_N2", "p10_ai_m_n2_tcn100k"), ("R_B3", "p10_ai_r_b3_catboost"),
)
P11_RULE_ANCHOR, P11_RULE_RUN = "T3_ASVOL", "p9_ctrl_t3_acct_svol"  # 互补性的规则参照：现役最优纯规则（RULE_RUNS 里的同名实验）
P11_APPENDIX_WINDOW = ("2026-08-19", "2026-08-22")  # 规格书 4.3.4 点名的只读附录窗口（含两端）；删日重算与完整重放分表，严禁写入规则
P11_DD_WINDOW = ("2024-03-05", "2024-06-16")  # 规格书 4.3.6 点名的规则最大回撤期
P11_FOCUS_MONTH = "2024-04"  # 规格书点名的参照月份
P11_ENTRY_THRESH = 0.0020  # 规格书 3.3：±20 bps 的开仓 / 反手门槛（与锁定配置的 trading.entry_thresh 相同）
P11_DIAG_CODES: tuple[str, ...] = ("A0", "R_N2", "R_N3")  # 只读诊断 #2 的三组（A0 即 R_B2 的预测）
P11_RN2_APPENDIX = "p11_diag_r_n2_appendix"  # R_N2 的附录「完整重放」所在的本地产物目录（只读诊断重放，不入库）
P11_RN2_CHANNELS, P11_RN3_CHANNELS = 56, 96
PNL_KEYS: tuple[str, ...] = ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")
SHOCK_KEYS: tuple[str, ...] = ("threshold_return", "n_shocks", "leave_sharpe", "leave_best_days_sharpe")
FILTER_KEYS: tuple[str, ...] = ("n_blocked_open", "n_degraded_reverse", "n_missing_fallback", "n_missing_would_block", "affected_notional")
RECON_KEYS: tuple[str, ...] = (
    "n_blocked_open", "n_degraded_reverse", "n_events", "affected_notional", "foregone_notional_monthly", "price_pnl", "unrealized_end",
    "funding_pnl", "fees", "net_pnl",
)
BUCKET_KEYS: tuple[tuple[str, str], ...] = (
    ("n_episodes", "持仓段数"), ("avg_holding_hours", "平均持仓小时"), ("price_pnl", "Σ价格损益"), ("funding_pnl", "Σ资金费"),
    ("fees", "Σ手续费"), ("net_pnl", "Σ净损益"),
)
VERDICT_LABELS = ("继续", "证据不足", "停止")
BASELINE_CHECK_LABELS: dict[str, str] = {  # 7 项 AI 有效基线的逐项文字（verdict_round15_baseline 的 checks 键）
    "median_sharpe_base": "0.08% 中位净夏普 ≥ 0.50", "two_thirds_seeds_positive_base": "至少 2/3 重复在 0.08% 档为正",
    "median_sharpe_stress_positive": "0.10% 中位净夏普 > 0", "median_daily_mdd_stress": "0.10% 日线最大回撤不深于 25%",
    "all_six_phases_positive": "6 相位全部为正", "ann_vol_within_ceiling_every_seed": "年化波动 ≤ 22%（每一个重复）",
    "mtm_leverage_within_ceiling_every_seed": "盯市名义杠杆最高 ≤ 1.30x（每一个重复）",
}


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def load_p11_run(code: str, run_id: str, root: Path, *, inputs: str | None = None, funding: str | None = None) -> dict[str, Any]:
    """一场阶段十一运行（或参照）的入库汇总：:func:`load_p10_run` 的全部内容，外加 2×2 的登记信息（预测输入 / 资金费过滤）、
    集成分组、逐种子的损益拆解 / 换手 / 冲击日诊断 / 训练损失、资金费过滤的逐方向对账与触发计数、A0 的资金费分桶表，
    以及只读附录的完整重放。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    run = load_p10_run(code, run_id, root)
    seeds, order = [str(seed) for seed in summary["seeds"]], [str(tag) for tag in summary["cost"]["order"]]
    base_tag = str(summary["cost"]["base_tag"])
    levels = {seed: summary["runs"][seed]["levels"] for seed in seeds}
    training = {seed: summary["runs"][seed]["training"] for seed in seeds}

    def losses(folds: list[dict[str, Any]]) -> list[Any]:
        return [fold.get("train_loss") for fold in folds]

    run.update(
        inputs=inputs, funding_filter=funding, stage=summary.get("stage"), elapsed=summary.get("elapsed_sec"),
        ensemble=summary.get("ensemble"), funding_filter_block=summary.get("funding_filter"),
        read_only_diagnostics=bool(summary.get("read_only_diagnostics")), appendix=summary.get("flat_window_replay"),
        seed_pnl={seed: {tag: {key: levels[seed][tag]["pnl"].get(key) for key in PNL_KEYS} for tag in order} for seed in seeds},
        seed_turnover={seed: {tag: levels[seed][tag]["turnover"].get("monthly_one_way_turnover") for tag in order} for seed in seeds},
        seed_shock={seed: {tag: {key: (levels[seed][tag].get("shock") or {}).get(key) for key in SHOCK_KEYS} for tag in order} for seed in seeds},
        seed_filter={seed: {key: value for key, value in (levels[seed][base_tag].get("funding_filter") or {}).items() if key != "reconciliation"} for seed in seeds},
        seed_reconciliation={seed: (levels[seed][base_tag].get("funding_filter") or {}).get("reconciliation") for seed in seeds},
        buckets={seed: levels[seed][base_tag].get("funding_buckets") for seed in seeds},
        seed_rank_ic={seed: summary["runs"][seed]["diagnostics"]["global"]["rank_ic"]["mean_rank_ic"] for seed in seeds},
        train_loss={seed: losses(training[seed]["folds"]) for seed in seeds},
        member_train_loss={
            str(member): losses(folds) for seed in seeds for member, folds in (training[seed].get("members") or {}).items()
        },
    )
    return run


def _p11_public(model: dict[str, Any]) -> dict[str, Any]:
    """进 comparison.json 的部分：不带逐种子日收益序列，也不带附录重放的日收益序列（明细留在入库汇总与本地产物里）。"""
    out = _public(model)
    if out.get("appendix"):
        out["appendix"] = {
            **out["appendix"],
            "repetitions": {
                seed: {tag: {key: value for key, value in level.items() if key not in ("daily_dates", "daily_returns")} for tag, level in block["levels"].items()}
                for seed, block in out["appendix"]["repetitions"].items()
            },
        }
    return out


def check_p11_runs(models: dict[str, dict[str, Any]], reference: dict[str, Any], root_path: Path) -> dict[str, Any]:
    """受控实验的自洽核对与 A0 对入库 R_B2 的逐项核对；任何一项对不上直接报错（配置没有按登记的方式跑）。返回 A0 核对的最大偏差。"""
    mappings = {json.dumps(model["mapping"], sort_keys=True) for model in (*models.values(), reference)}
    if len(mappings) != 1 or None in mappings:
        raise ValueError("阶段十一六场、R_B2 参照的交易映射开关不一致（或缺少 mapping 段），不是同一套映射下的受控实验")
    switches = {"A0": (False, False), "A1": (True, False), "A2": (False, True), "A3": (True, True)}
    for code, (ensemble, funding) in switches.items():
        model = models[code]
        on = (model["funding_filter_block"] or {}).get("cap") is not None
        if bool(model["ensemble"]) != ensemble or on != funding:
            raise ValueError(f"{code} 的开关与 2×2 登记不符（预测集成 {bool(model['ensemble'])} / 资金费过滤 {on}）")
        if funding and model["funding_filter_block"]["cap"] != P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值 {model['funding_filter_block']['cap']} 不是锁定的 {P11_FUNDING_CAP}")
        if ensemble and [tuple(group["seeds"]) for group in model["ensemble"]["groups"]] != list(P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与规格书 2.2.1 锁定的三组不符")
    for code in ("R_N2", "R_N3"):
        if models[code]["ensemble"] or (models[code]["funding_filter_block"] or {}).get("cap") is not None:
            raise ValueError(f"{code} 应关闭预测集成与资金费过滤")
    for code in ("A0", "A1", "A2", "A3"):
        if models[code]["params"] != reference["params"] or models[code]["kind"] != reference["kind"]:
            raise ValueError(f"{code} 与 R_B2 的模型配置不同，不能当作「只改集成 / 过滤」的对照")
    n2, n3 = models["R_N2"]["params"], models["R_N3"]["params"]
    if (
        {key: value for key, value in n2.items() if key != "channels"} != {key: value for key, value in n3.items() if key != "channels"}
        or (n2["channels"], n3["channels"]) != (P11_RN2_CHANNELS, P11_RN3_CHANNELS)
    ):
        raise ValueError("R_N3 相对 R_N2 不止改了 model.params.channels（56 → 96），不能当作同条件配对")
    singles = [models[code]["seeds"] for code in ("A0", "A2", "R_N2", "R_N3")] + [reference["seeds"]]
    if any(seeds != singles[0] for seeds in singles):
        raise ValueError("A0 / A2 / R_N2 / R_N3 / R_B2 的种子不相同，不能按同号种子比较")
    cells = [
        abs(float(models["A0"]["seed_levels"][seed][tag][key]) - float(reference["seed_levels"][seed][tag][key]))
        for seed in reference["seeds"] for tag, _ in LEVELS
        for key in SEED_KEYS
        if not _blank(models["A0"]["seed_levels"][seed][tag][key]) and not _blank(reference["seed_levels"][seed][tag][key])
    ]
    biggest = max(cells) if cells else None
    if biggest is None or biggest > 1e-9:
        raise ValueError(f"A0 与已入库的 R_B2 对不上（逐种子、逐成本档指标的最大偏差 {biggest!r}），A0 不能充当核对基线")
    for model in (*models.values(), reference):  # 开仓 / 反手门槛是只读诊断 #2 的分界：入库配置快照里必须是规格书 3.3 的 ±20 bps
        snapshot = yaml.safe_load((root_path / AI_DIR / model["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        if float(snapshot["trading"]["entry_thresh"]) != P11_ENTRY_THRESH:
            raise ValueError(f"{model['run_id']} 的 trading.entry_thresh {snapshot['trading']['entry_thresh']} 不是规格书 3.3 的 ±{P11_ENTRY_THRESH:.4%}")
    return {"max_abs_diff": biggest, "n_cells": len(cells)}


# --------------------------------------------------------------------------------------
# 统计：中位净夏普区间、6 相位汇总、配对检验、离散度、资金费过滤对账、分桶、R_N3 配对裁决
# --------------------------------------------------------------------------------------
def median_sharpe_interval(series: dict[str, tuple[list[str], list[float]]]) -> dict[str, Any]:
    """一组重复单元的跨单元中位净夏普在循环区块重采样下的区间（与 :func:`paired_block_bootstrap` 同一组区块口径，只看一侧）。"""
    names = sorted(series)
    if not names:
        raise ValueError("至少要有一个重复单元的日收益序列")
    _, aligned = align_series({name: series[name] for name in names})
    n = aligned[names[0]].size
    index = _block_index(n, BLOCK_DAYS, BOOT_B, BOOT_SEED)
    boot = np.median(np.vstack([_block_sharpes(aligned[name], index, BOOT_B) for name in names]), axis=0)
    bounds = _interval(boot, (1.0 - BOOT_CONFIDENCE) / 2.0)
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "point": float(np.median([bt.sharpe_of(aligned[name]) for name in names])), "ci_low": low, "ci_high": high, "n_days": n,
        "above_zero": low is not None and low > 0.0, "below_zero": high is not None and high < 0.0,
    }


def phase_summary(model: dict[str, Any]) -> dict[str, Any]:
    """只读诊断 #3（规格书 4.2）：6 个相位的中位净夏普及其均值 / 最小值 / 最大值。"""
    medians = {hour: (model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in model["phases"]}
    known = [value for value in medians.values() if not _blank(value)]
    return {
        "medians": medians, "mean": float(np.mean(known)) if known else None, "min": min(known) if known else None,
        "max": max(known) if known else None, "n_phases": len(known),
    }


def p11_pairs(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """规格书 4.3.2 的五组配对：0.08% 与 0.10% 两档的中位净夏普差、配对区块重采样的 90% 置信区间，以及按位置配对时左侧更好的
    重复数（集成组 g1 / g2 / g3 对应 A0 的种子 42 / 1024 / 2026，其余按同号种子）。"""
    out: dict[str, Any] = {}
    for name, left, right in P11_PAIRS:
        item: dict[str, Any] = {"left": left, "right": right}
        for label, tag in (("base", BASE_TAG), ("stress", STRESS_TAG)):
            first, second = models[left], models[right]
            boot = (
                paired_block_bootstrap(first["series"][tag], second["series"][tag])
                if first["series"].get(tag) and second["series"].get(tag) else None
            )
            a, b = _median(first, tag, "metrics", "sharpe"), _median(second, tag, "metrics", "sharpe")
            item[label] = {
                "tag": tag, "median_sharpe_left": a, "median_sharpe_right": b, "gain": _gap(a, b), "bootstrap": boot,
                "n_left_better": sum(
                    1 for x, y in zip(first["seeds"], second["seeds"], strict=True)
                    if (_seed_sharpe(first, x, tag) or 0.0) > (_seed_sharpe(second, y, tag) or 0.0)
                ),
                "n_pairs": len(first["seeds"]),
                "improved": boot is not None and boot["point"] > 0.0 and boot["excludes_zero"],
                "worsened": boot is not None and boot["point"] < 0.0 and boot["excludes_zero"],
            }
        out[name] = item
    return out


def p11_dispersion(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """规格书 4.3.3：逐组给出 0.08% 与 0.10% 两档上各重复的净夏普、最好 / 最差重复的间距、最差重复的净夏普与月均单边换手的中位数。"""
    out: dict[str, Any] = {}
    for code, model in models.items():
        block: dict[str, Any] = {}
        for tag in PHASE_TAGS:
            sharpes = [_seed_sharpe(model, seed, tag) for seed in model["seeds"]]
            known = [float(value) for value in sharpes if not _blank(value)]
            block[tag] = {
                "sharpes": dict(zip(model["seeds"], sharpes, strict=True)), "best": max(known) if known else None,
                "worst": min(known) if known else None, "spread": max(known) - min(known) if known else None,
                "median": float(np.median(known)) if known else None,
                "monthly_one_way_turnover": _median(model, tag, "turnover", "monthly_one_way_turnover"),
            }
        out[code] = block
    return out


def p11_ensemble_verdict(dispersion: dict[str, Any], pairs: dict[str, Any]) -> dict[str, Any]:
    """规格书 2.1 / 4.3.3 的 A1 − A0 归因：集成是否压低跨种子离散度（最好 / 最差重复的间距变小）并保住中位净夏普（不降低）。
    两项在 0.08% 与 0.10% 两档上分别判定，这里只描述事实。"""
    rows: dict[str, Any] = {}
    for label, tag in (("base", BASE_TAG), ("stress", STRESS_TAG)):
        ensemble, single = dispersion["A1"][tag], dispersion["A0"][tag]
        pair = pairs["A1 − A0"][label]
        rows[label] = {
            "tag": tag, "spread_single": single["spread"], "spread_ensemble": ensemble["spread"],
            "spread_ratio": _ratio(ensemble["spread"], single["spread"]), "worst_single": single["worst"], "worst_ensemble": ensemble["worst"],
            "median_single": single["median"], "median_ensemble": ensemble["median"], "gain": pair["gain"], "bootstrap": pair["bootstrap"],
            "dispersion_narrowed": None if _blank(ensemble["spread"]) or _blank(single["spread"]) else ensemble["spread"] < single["spread"],
            "median_kept": None if _blank(ensemble["median"]) or _blank(single["median"]) else ensemble["median"] >= single["median"],
        }
    narrowed, kept = (all(row[key] for row in rows.values()) for key in ("dispersion_narrowed", "median_kept"))
    if narrowed and kept:
        text = "A1 在两档上都压低了跨种子离散度，且没有拉低中位净夏普"
    elif narrowed:
        text = "A1 压低了跨种子离散度，但拉低了中位净夏普（稳定性与收益的权衡，如实记录）"
    elif kept:
        text = "A1 保住了中位净夏普，但没有压低跨种子离散度"
    else:
        text = "A1 既没有压低跨种子离散度，也没有保住中位净夏普"
    return {"levels": rows, "text": text}


def p11_funding_verdict(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """规格书 2.3 / 4.3.3 的 A2 − A0 账本对账（同号种子配对，基准成本档）：少付的资金费、放弃的价格损益、费用变化与净损益变化。
    「少付的资金费足以覆盖放弃的价格收益」等价于过滤后净损益不下降；省资金费但净利下降 → 直接判定停止该过滤规则；
    全期触发次数为 0 → 无有效检验。"""
    before_run, after_run = models["A0"], models["A2"]
    rows: list[dict[str, Any]] = []
    for seed in after_run["seeds"]:
        before, after, count = before_run["seed_pnl"][seed][BASE_TAG], after_run["seed_pnl"][seed][BASE_TAG], after_run["seed_filter"][seed]
        row: dict[str, Any] = {
            "seed": seed, "funding_before": before["sum_funding"], "funding_after": after["sum_funding"],
            "price_before": before["sum_price_pnl"], "price_after": after["sum_price_pnl"], "fees_before": before["sum_fees"],
            "fees_after": after["sum_fees"], "net_before": before["net"], "net_after": after["net"],
            "turnover_before": before_run["seed_turnover"][seed][BASE_TAG], "turnover_after": after_run["seed_turnover"][seed][BASE_TAG],
            "n_blocked_open": count.get("n_blocked_open"), "n_degraded_reverse": count.get("n_degraded_reverse"),
        }
        row["funding_saved"] = _gap(row["funding_after"], row["funding_before"])  # + = 少付
        row["price_forgone"] = _gap(row["price_before"], row["price_after"])  # + = 放弃了价格收益
        row["fees_change"] = _gap(row["fees_after"], row["fees_before"])
        row["net_change"] = _gap(row["net_after"], row["net_before"])
        row["covered"] = None if _blank(row["net_change"]) else row["net_change"] >= 0.0
        rows.append(row)
    summary = {key: _seed_stats(row[key] for row in rows) for key in ("funding_saved", "price_forgone", "fees_change", "net_change")}
    triggers = sum(int(row["n_blocked_open"] or 0) + int(row["n_degraded_reverse"] or 0) for row in rows)
    if triggers == 0:
        verdict = "无有效检验（全期触发 0 次，按规格书不得事后下调阈值重跑）"
    elif (summary["funding_saved"]["median"] if summary["funding_saved"]["median"] is not None else 0.0) <= 0.0:
        verdict = "停止该过滤规则：过滤后资金费支出没有下降"
    elif (summary["net_change"]["median"] or 0.0) < 0.0:
        verdict = "停止该过滤规则：省资金费但净利下降"
    else:
        verdict = "基准档净利没有下降（历史对照窗内的事实，需前向验证）"
    return {"seeds": rows, "summary": summary, "n_triggers": triggers, "n_covered": sum(1 for row in rows if row["covered"]),
            "verdict": verdict, "stop": "停止" in verdict}


def p11_reconciliation(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """规格书 2.3.4 的过滤专项对账：逐方向（做多 / 做空 / 合计）的逐笔反事实 24 小时损益，先在每个重复单元内部加总、再取中位数。"""
    out: dict[str, Any] = {}
    for code in ("A2", "A3"):
        parts, seeds = models[code]["seed_reconciliation"], models[code]["seeds"]
        out[code] = {
            "tested": any((parts[seed] or {}).get("total", {}).get("n_events") for seed in seeds),
            "parts": {
                part: {key: _seed_stats((parts[seed] or {}).get(part, {}).get(key) for seed in seeds) for key in RECON_KEYS}
                for part in ("long", "short", "total")
            },
        }
    return out


def p11_buckets(model: dict[str, Any]) -> dict[str, Any] | None:
    """只读诊断 #1（规格书 2.4）：A0 的持仓段按开仓决策时刻的历史 24h 方向资金费负担分桶，逐桶在 3 个种子上取中位数与区间；
    另给各桶资金费占全部资金费收支的比例（判断拖累来自尾部尖峰还是日常持仓）。"""
    holders = [block for block in model["buckets"].values() if block]
    if not holders:
        return None

    def totals(block: dict[str, Any]) -> dict[str, Any]:
        n = block["n_episodes"]
        out = {"n_episodes": n}
        for key, _ in BUCKET_KEYS[1:]:
            if key == "avg_holding_hours":
                out[key] = math.fsum((part["avg_holding_hours"] or 0.0) * part["n_episodes"] for part in block["buckets"]) / n if n else None
            else:
                out[key] = math.fsum(part[key] for part in block["buckets"])
        return out

    whole = [totals(block) for block in holders]
    rows: list[dict[str, Any]] = []
    for k, label in enumerate(holders[0]["labels"]):
        count = [block["buckets"][k]["n_episodes"] for block in holders]
        row: dict[str, Any] = {
            "label": label, "n_episodes": _seed_stats(count),
            "share": _seed_stats(c / t if t else None for c, t in zip(count, (w["n_episodes"] for w in whole), strict=True)),
            "funding_share": _seed_stats(
                b["buckets"][k]["funding_pnl"] / w["funding_pnl"] if w["funding_pnl"] else None
                for b, w in zip(holders, whole, strict=True)
            ),
        }
        row.update({key: _seed_stats(block["buckets"][k][key] for block in holders) for key, _ in BUCKET_KEYS[1:]})
        rows.append(row)
    total = {key: _seed_stats(w[key] for w in whole) for key, _ in BUCKET_KEYS}
    return {"labels": list(holders[0]["labels"]), "edges": holders[0]["edges"], "hours": holders[0]["hours"], "buckets": rows, "total": total,
            "n_missing": _seed_stats(block["n_missing"] for block in holders)}


def verdict_n3_capacity(
    expanded: dict[str, Any], smaller: dict[str, Any], *, vol_ceiling: float = R15_VOL_CEILING, leverage_ceiling: float = R15_LEVERAGE_CEILING,
    mdd_ceiling: float = VALID_MDD_CEILING,
) -> dict[str, Any]:
    """规格书 3.2 配对保留标准（R_N3 对 R_N2，按同号种子 42 / 1024 / 2026 逐一配对）：0.08% 与 0.10% 两档的中位净夏普都提高；
    每档至少 2/3 配对种子同向改善；风控门槛（年化波动、最大小时盯市杠杆按每一个种子判定，0.10% 档日线最大回撤按中位数判定）。
    只有 RankIC 提高而交易净夏普没有改善时记「暂停继续扩容」；即便通过也不自动启动百万参数模型。"""
    gains = {tag: _gap(_median(expanded, tag, "metrics", "sharpe"), _median(smaller, tag, "metrics", "sharpe")) for tag in PHASE_TAGS}
    same = {
        tag: sum(
            1 for seed in expanded["seeds"] if (_seed_sharpe(expanded, seed, tag) or 0.0) > (_seed_sharpe(smaller, seed, tag) or 0.0)
        ) for tag in PHASE_TAGS
    }
    vol = _seed_stats(expanded["seed_levels"][seed][BASE_TAG]["ann_vol"] for seed in expanded["seeds"])
    leverage = _risk(expanded, BASE_TAG, "max_mtm_leverage")
    mdd = _median(expanded, STRESS_TAG, "metrics", "max_drawdown")
    ic_gain = _gap(expanded["diagnostics"]["mean_rank_ic"]["median"], smaller["diagnostics"]["mean_rank_ic"]["median"])
    checks = {
        "median_sharpe_improved_base": gains[BASE_TAG] is not None and gains[BASE_TAG] > 0.0,
        "median_sharpe_improved_stress": gains[STRESS_TAG] is not None and gains[STRESS_TAG] > 0.0,
        "two_thirds_paired_seeds_improved_base": same[BASE_TAG] >= 2,
        "two_thirds_paired_seeds_improved_stress": same[STRESS_TAG] >= 2,
        "ann_vol_within_ceiling_every_seed": vol["max"] is not None and vol["max"] <= vol_ceiling,
        "mtm_leverage_within_ceiling_every_seed": leverage["max"] is not None and leverage["max"] <= leverage_ceiling,
        "daily_mdd_stress": mdd is not None and mdd >= -mdd_ceiling,
    }
    passed = all(checks.values())
    ic_only = ic_gain is not None and ic_gain > 0.0 and not (checks["median_sharpe_improved_base"] and checks["median_sharpe_improved_stress"])
    text = (
        "保留：配对标准全部达成（仍不自动启动百万参数模型）" if passed else
        "暂停继续扩容：只有 RankIC 提高，交易净夏普没有改善" if ic_only else "不保留：配对标准没有全部达成"
    )
    return {
        "passed": passed, "checks": checks, "rank_ic_gain": ic_gain, "ic_only": ic_only, "text": text, "n_same_direction": same,
        "values": {
            "gain_base": gains[BASE_TAG], "gain_stress": gains[STRESS_TAG], "ann_vol": vol, "vol_ceiling": vol_ceiling,
            "max_mtm_leverage": leverage, "leverage_ceiling": leverage_ceiling, "median_daily_mdd_stress": mdd, "mdd_ceiling": mdd_ceiling,
        },
    }


# --------------------------------------------------------------------------------------
# 逐组结论、共同活跃期、只读附录、与 T3_ASVOL 的互补性、只读诊断 #2
# --------------------------------------------------------------------------------------
def p11_conclusions(
    models: dict[str, dict[str, Any]], baseline: dict[str, Any], sharpe_ci: dict[str, Any], funding: dict[str, Any], pairs: dict[str, Any]
) -> dict[str, Any]:
    """逐组结论「继续 / 证据不足 / 停止」（任务书第 3 节第 4 问；映射规则见口径说明），依次判定：
    A2 的资金费过滤被判停止（规格书 4.3.3「省资金费但净利下降 → 直接判定停止该过滤规则」，或支出根本没有下降）→ 停止，
    先于基线判定（过滤这一问已经有了否定的答案，A2 自身指标达标不改变它）；A2 的过滤全期触发 0 次 → 证据不足（无有效检验，
    按规格书不得事后下调阈值重跑）；7 项 AI 有效基线全部达成 → 继续（进入前向验证，不等于验收）；0.08% 档跨重复中位净夏普的
    90% 区块重采样区间整体小于 0 → 停止；其余 → 证据不足（列出没达成的项）。"""
    interaction = (
        pairs["A3 − A1"]["base"]["improved"] and pairs["A3 − A2"]["base"]["improved"]
        and not pairs["A1 − A0"]["base"]["improved"] and not pairs["A2 − A0"]["base"]["improved"]
    )
    out: dict[str, Any] = {}
    for code, model in models.items():
        item, interval = baseline["models"][code], sharpe_ci[code]
        failed = [key for key, ok in item["checks"].items() if not ok]
        tally = f"{len(item['checks']) - len(failed)} / {len(item['checks'])}"
        missing = ("；未达成：" + "、".join(BASELINE_CHECK_LABELS[key] for key in failed)) if failed else ""
        if code == "A2" and funding["stop"]:
            verdict, reason = VERDICT_LABELS[2], f"{funding['verdict']}；7 项 AI 有效基线达成 {tally}{missing}"
        elif code == "A2" and funding["n_triggers"] == 0:
            verdict, reason = VERDICT_LABELS[1], f"资金费过滤无有效检验（全期触发 0 次，按规格书不得事后下调阈值重跑）；7 项 AI 有效基线达成 {tally}{missing}"
        elif item["passed"]:
            verdict, reason = VERDICT_LABELS[0], "7 项 AI 有效基线全部达成（只表示值得进入前向验证，不等于验收）"
        elif interval["below_zero"]:
            verdict, reason = (
                VERDICT_LABELS[2], f"0.08% 档跨重复中位净夏普 {interval['point']:.2f}，90% 区块重采样区间 "
                f"[{interval['ci_low']:.2f}, {interval['ci_high']:.2f}] 整体小于 0"
            )
        elif code == "A3" and interaction:
            verdict, reason = VERDICT_LABELS[1], "只有 A3 相对 A1 / A2 的改善显著：标为待验证交互"
        else:
            verdict, reason = VERDICT_LABELS[1], "未达成 7 项基线里的：" + "、".join(BASELINE_CHECK_LABELS[key] for key in failed)
        out[code] = {
            "verdict": verdict, "reason": reason, "failed_checks": failed, "n_passed": len(item["checks"]) - len(failed),
            "n_checks": len(item["checks"]), "analogy": bool(model["ensemble"]),
            "phase_mean": phase_summary(model)["mean"],
        }
    out["interaction_only"] = interaction
    return out


def _from_day(series: dict[str, tuple[list[str], list[float]]], start: str) -> dict[str, tuple[list[str], list[float]]]:
    """各条日收益序列截取到 ``start``（含）之后，保留其后的全部空仓日。"""
    return {
        name: ([day for day in dates if day >= start], [value for day, value in zip(dates, values, strict=True) if day >= start])
        for name, (dates, values) in series.items()
    }


def _pair_gain(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    boot = paired_block_bootstrap(left, right)
    return {key: boot[key] for key in ("point", "ci_low", "ci_high", "excludes_zero", "n_days")} | {"gain": boot["point"]}


def active_period(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """规格书 4.3.5：共同活跃期（起点 ``P11_ACTIVE_START``，保留其后全部空仓日，不改变正式统计起点）上各场逐种子 / 逐组重算的
    基准档指标（中位数 [min, max]），以及阶段十 cs_residual (R) 对 absolute (M) 三对在全期与共同活跃期上的净夏普差。"""
    cut = {code: _from_day(model["daily"], P11_ACTIVE_START) for code, model in runs.items()}
    stats: dict[str, Any] = {}
    for code in runs:
        rows = [_nav_metrics(values, dates) for dates, values in cut[code].values()]
        days = next(iter(cut[code].values()))[0]
        stats[code] = {
            "n_days": len(days), "first_day": days[0] if days else None,
            **{key: _seed_stats(row[key] for row in rows) for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown")},
        }
    differences: dict[str, Any] = {}
    for name, r_code, m_code in P11_ACTIVE_PAIRS:
        differences[name] = {
            "residual": r_code, "mapping": m_code,
            "full_base": _pair_gain(runs[r_code]["series"][BASE_TAG], runs[m_code]["series"][BASE_TAG]),
            "full_stress": _pair_gain(runs[r_code]["series"][STRESS_TAG], runs[m_code]["series"][STRESS_TAG]),
            "active_base": _pair_gain(cut[r_code], cut[m_code]),
        }
    firsts = {
        f"{code}:{seed}": item["first_traded_day"]
        for code in P11_TREE_MODELS for seed, item in flat_stretch(runs[code]["series"][BASE_TAG]).items()
    }  # 规格书把起点定在「原树模型全部种子都已发生首笔成交的首日」：这里用入库的基准档日收益如实核对这句话
    latest = max((day for day in firsts.values() if day), default=None)
    return {
        "start": P11_ACTIVE_START, "runs": stats, "residual_vs_absolute": differences, "tree_first_traded_days": firsts,
        "latest_tree_first_trade": latest, "start_matches": latest is not None and latest[:10] == P11_ACTIVE_START,
    }


def load_local_appendix(root: Path, expected: dict[str, Any], *, folder: str = P11_RN2_APPENDIX) -> dict[str, Any] | None:
    """读本地只读诊断产物里的「窗口内强制空仓」重放（R_N2 的附录：不入库），并核对该产物的正式账本与入库汇总逐项相同
    （同一份样本外预测）；产物不存在时返回 None。"""
    path = root / DETAILS_DIR / folder / "summary.json"
    if not path.exists():
        return None
    summary = _read_summary(path)
    cells = [
        abs(float(summary["runs"][seed]["levels"][tag]["metrics"][key]) - float(expected["seed_levels"][seed][tag][key]))
        for seed in expected["seeds"] for tag, _ in LEVELS for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown")
        if not _blank(summary["runs"][seed]["levels"][tag]["metrics"].get(key)) and not _blank(expected["seed_levels"][seed][tag][key])
    ]
    biggest = max(cells) if cells else None
    if biggest is None or biggest > 1e-9:
        raise ValueError(f"{path.as_posix()} 的正式账本与入库的 R_N2 对不上（最大偏差 {biggest!r}），它的附录重放不能使用")
    return summary.get("flat_window_replay")


def appendix_block(models: dict[str, dict[str, Any]], local: dict[str, Any] | None) -> dict[str, Any]:
    """规格书 4.3.4 的只读附录（窗口 ``P11_APPENDIX_WINDOW``，基准成本档）。表 1「删日重算」：把窗口内的日子从各重复的日收益
    序列里删掉后重算；表 2「完整重放」：各场汇总里由诊断命令行触发的「窗口内强制空仓」重放（R_N2 取本地产物）。两表严格分开，
    窗口只是复核对象，不是规则。"""
    first, last = P11_APPENDIX_WINDOW
    keys = ("sharpe", "ann_return", "ann_vol", "max_drawdown")
    out: dict[str, Any] = {"window": [first, last], "dropped": {}, "replay": {}, "replay_source": {}}
    for code, model in models.items():
        rows: dict[str, Any] = {}
        for seed in model["seeds"]:
            dates, returns = model["daily"][seed]
            values = np.asarray(returns, dtype=float)
            inside = np.array([first <= day <= last for day in dates])
            kept = [day for day, keep in zip(dates, (~inside).tolist(), strict=True) if keep]
            rows[seed] = {
                "window_return": float(np.prod(1.0 + values[inside]) - 1.0) if inside.any() else None, "n_days": int(inside.sum()),
                "full": _nav_metrics(values, dates), "dropped": _nav_metrics(values[~inside], kept),
            }
        out["dropped"][code] = {
            "seeds": rows, "n_days": _seed_stats(row["n_days"] for row in rows.values()),
            "window_return": _seed_stats(row["window_return"] for row in rows.values()),
            **{scope: {key: _seed_stats(row[scope][key] for row in rows.values()) for key in keys} for scope in ("full", "dropped")},
        }
        source = model["appendix"]
        if source is None and local is not None and code == "R_N2":
            source, out["replay_source"][code] = local, f"{DETAILS_DIR}/{P11_RN2_APPENDIX}/summary.json"
        else:
            out["replay_source"][code] = "summary.json" if source else None
        if source is None:
            out["replay"][code] = None
            continue
        if [[start[:10], end[:10]] for start, end in source["windows"]] != [[first, last]]:
            raise ValueError(f"{code} 的附录重放窗口 {source['windows']} 不是规格书点名的 {first} ~ {last}")
        if any(seed not in source["repetitions"] for seed in model["seeds"]):
            raise ValueError(f"{code} 的附录重放没有覆盖它的全部重复单元 {model['seeds']}，重放与正式账本不是同一组重复")
        levels = {seed: source["repetitions"][seed]["levels"][BASE_TAG] for seed in model["seeds"]}
        out["replay"][code] = {
            "seeds": {
                seed: {key: value for key, value in level.items() if key not in ("daily_dates", "daily_returns")}
                for seed, level in levels.items()
            },
            **{key: _seed_stats(level["metrics"][key] for level in levels.values()) for key in keys},
        }
    return out


def p11_complementarity(models: dict[str, dict[str, Any]], rules: dict[str, dict[str, Any]], *, passed: list[str]) -> dict[str, Any]:
    """规格书 4.3.6：逐种子 / 逐组与 ``T3_ASVOL`` 的日收益相关系数、规则亏损日的平均收益、``P11_FOCUS_MONTH`` 的收益、规则最大
    回撤期（``P11_DD_WINDOW``）的收益；缺 ``T3_ASVOL`` 的本地逐日净值时各格为 None。通过有效基线的组另给 50/50 事前等波动拼合。"""
    anchor = P11_RULE_ANCHOR
    rule = rules[anchor]
    empty: dict[str, Any] = {"source": None, "rule": None, "seeds": None, "groups": None, "blend": [], "units": None}
    if rule["daily"] is None:
        return empty
    rule_series = (rule["daily"]["dates"], _daily_returns(rule["daily"]["nav"]).tolist())
    out: dict[str, Any] = {
        "source": rule["daily_source"], "rule": {}, "seeds": {}, "groups": {}, "blend": [],
        "units": {code: "ensemble" if model["ensemble"] else "seed" for code, model in models.items()},  # 重复单元：集成组还是单模型种子
    }
    fields = ("correlation", "rule_losing_mean_return", "focus_month_return", "dd_window_return")

    def context(dates: list[str], values: np.ndarray, rule_values: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        masks = {
            "losing": rule_values < 0.0, "month": np.array([day[:7] == P11_FOCUS_MONTH for day in dates]),
            "dd": np.array([P11_DD_WINDOW[0] <= day <= P11_DD_WINDOW[1] for day in dates]),
        }

        def compound(mask: np.ndarray) -> float | None:
            return float(np.prod(1.0 + values[mask]) - 1.0) if mask.any() else None

        correlation = float(np.corrcoef(values, rule_values)[0, 1])
        return (
            {
                "correlation": correlation if math.isfinite(correlation) else None,  # 某一侧日收益恒定（如全程空仓）时相关系数没有定义
                "rule_losing_mean_return": float(values[masks["losing"]].mean()) if masks["losing"].any() else None,
                "n_rule_losing_days": int(masks["losing"].sum()), "focus_month_return": compound(masks["month"]),
                "dd_window_return": compound(masks["dd"]), "dd_window_n_days": int(masks["dd"].sum()),
            },
            masks,
        )

    for code, model in models.items():
        rows: dict[str, Any] = {}
        for seed in model["seeds"]:
            dates, aligned = align_series({code: model["daily"][seed], anchor: rule_series})
            rows[seed], _ = context(dates, aligned[code], aligned[anchor])
        out["seeds"][code] = rows
        out["groups"][code] = {key: _seed_stats(row[key] for row in rows.values()) for key in fields}
    dates, aligned = align_series({code: model["daily"][model["median_seed"]] for code, model in models.items()} | {anchor: rule_series})
    out["rule"], masks = context(dates, aligned[anchor], aligned[anchor])
    out["rule"]["correlation"] = None  # 规则序列与自己的相关系数没有意义
    out["n_days"] = len(dates)
    out["rule"]["n_rule_losing_days"] = int(masks["losing"].sum())
    for code in passed:
        result = equal_vol_blend(aligned[code], aligned[anchor])
        weights = result["weight_ai"]
        out["blend"].append({
            "code": code, "seed": models[code]["median_seed"], "lookback": result["lookback"], "min_days": result["min_days"],
            "blend": _nav_metrics(result["returns"], dates), "ai": _nav_metrics(aligned[code], dates),
            "rule": _nav_metrics(aligned[anchor], dates), "weight_ai_mean": float(weights.mean()),
            "weight_ai_min": float(weights.min()), "weight_ai_max": float(weights.max()),
        })
    return out


PREDICTION_COLUMNS_P11: tuple[str, ...] = ("timestamp", "symbol", "y_true", "y_hat")


def signal_funnel(code: str, model: dict[str, Any], root: Path, *, entry_thresh: float = P11_ENTRY_THRESH) -> dict[str, Any] | None:
    """只读诊断 #2（规格书 3.3）：读本地样本外预测 ``outputs/<run_id>/predictions_seed*.parquet`` 与基准档账本
    ``ledger_base_seed*.csv``，给出主回测决策时点上「去均值后预测分数」的离散度与分位数、跨过开仓门槛的信号占比、
    日均有效持仓币数、日均总名义杠杆与最大小时盯市杠杆。任一文件缺失时返回 None；文件在时先与入库汇总交叉核对
    （由预测重算的 RankIC、由账本复算的最大盯市杠杆），对不上直接报错。"""
    folder = root / DETAILS_DIR / model["run_id"]
    decision_hours = int((model["mapping"] or {}).get("decision_hours", 4))
    rows: dict[str, Any] = {}
    for seed in model["seeds"]:
        pred_path, ledger_path = folder / f"predictions_seed{seed}.parquet", folder / f"ledger_base_seed{seed}.csv"
        if not (pred_path.exists() and ledger_path.exists()):
            return None
        frame = pl.read_parquet(pred_path, columns=list(PREDICTION_COLUMNS_P11)).filter(
            pl.col("y_true").is_not_null() & pl.col("y_true").is_finite() & pl.col("y_hat").is_not_null() & pl.col("y_hat").is_finite()
        )
        ic = mt.rank_ic_table(frame.rename({"y_hat": "score", "y_true": "fwd_ret"}))
        recomputed = mt.ic_summary(ic["rank_ic"], 365.0)["mean_rank_ic"]
        if abs(float(recomputed) - float(model["seed_rank_ic"][seed])) > 1e-9:
            raise ValueError(f"{pred_path.name} 重算的 RankIC {recomputed!r} 与入库汇总 {model['seed_rank_ic'][seed]!r} 对不上")
        at = frame.filter((pl.col("timestamp").dt.hour() % decision_hours) == 0)  # 主回测用到的决策时点
        demeaned: list[float] = []
        for part in at.partition_by("timestamp", maintain_order=True):
            scores = bt.demean_scores(dict(zip(part["symbol"].to_list(), part["y_hat"].to_list(), strict=True)))
            if scores is not None:
                demeaned.extend(scores.values())
        signed = np.asarray(demeaned, dtype=float)
        size = np.abs(signed)
        ledger = pl.read_csv(ledger_path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
        equity, gross = ledger["equity"].to_numpy().astype(float), ledger["gross_notional"].to_numpy().astype(float)
        leverage = np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0)  # 与引擎同一算式：权益 > 0 时才记盯市杠杆
        if abs(float(leverage.max()) - float(model["seed_risk"][seed][BASE_TAG]["max_mtm_leverage"])) > 1e-9:
            raise ValueError(f"{ledger_path.name} 复算的最大盯市杠杆与入库汇总对不上")
        day_end = ledger.filter(pl.col("timestamp").dt.hour() == 23)
        rows[seed] = {
            "n_signals": int(size.size), "std": float(signed.std(ddof=1)) if size.size > 1 else None,
            "p75": float(np.quantile(size, 0.75)) if size.size else None, "p90": float(np.quantile(size, 0.90)) if size.size else None,
            "p95": float(np.quantile(size, 0.95)) if size.size else None,
            "share_above_entry": float((size > entry_thresh).mean()) if size.size else None,
            "avg_daily_positions": float((day_end["n_long"] + day_end["n_short"]).mean()),
            "avg_daily_gross_leverage": float((day_end["gross_notional"] / day_end["equity"]).mean()) if day_end.height else None,
            "max_hourly_mtm_leverage": float(leverage.max()),
        }
    return {
        "run_id": model["run_id"], "decision_hours": decision_hours, "entry_thresh": entry_thresh, "seeds": rows,
        **{key: _seed_stats(row[key] for row in rows.values()) for key in next(iter(rows.values()))},
    }


# --------------------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------------------
def build_p11_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成阶段十一双路归因的对比报告；返回 ``{"markdown", "data"}``，落盘用 :func:`write_report`。

    数据来源：A0 ~ A3、R_N2、R_N3 与参照 R_B2（另加共同活跃期诊断用到的 M_B2 / M_B3 / M_N2 / R_B3）的入库汇总（日收益序列
    就在汇总里）；``T3_ASVOL`` 的指标取自其入库汇总、日收益取自本地逐日净值；只读诊断 #2 另读各场的本地样本外预测与基准档
    账本，R_N2 的附录「完整重放」读本地只读诊断产物——本地明细都先与入库汇总交叉核对。不重跑、不重训、不调参；裁决只按
    规格书第 2 ~ 4 节的原文判定。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    models = {code: load_p11_run(code, run_id, root, inputs=inputs, funding=funding) for code, run_id, inputs, funding in P11_RUNS}
    reference = load_p11_run(*P11_REFERENCE, root)
    extra = {code: load_p10_run(code, run_id, root) for code, run_id in P11_ACTIVE_RUNS}
    rule_runs = {run.code: run for run in RULE_RUNS}
    if rule_runs[P11_RULE_ANCHOR].run_id != P11_RULE_RUN:
        raise ValueError(f"T3_ASVOL 的 run_id 登记不符：{rule_runs[P11_RULE_ANCHOR].run_id} != {P11_RULE_RUN}")
    rules = {P11_RULE_ANCHOR: load_rule_run(rule_runs[P11_RULE_ANCHOR], root)}
    a0_check = check_p11_runs(models, reference, root)
    every = {**models, P11_REFERENCE[0]: reference}
    windows = {
        (_clock(run["window"]["oos_start"]), _clock(run["window"]["oos_end"]), run["window"]["n_days"])
        for run in (*every.values(), *extra.values(), *rules.values())
    }
    if len(windows) != 1:
        raise ValueError(f"阶段十一六场、R_B2 与阶段十的另四场参照、T3_ASVOL 的样本外窗口不一致，不能同台对比：{sorted(windows)}")
    window = dict(rules[P11_RULE_ANCHOR]["window"])
    note = research_window_note({"run_id": "p11_compare", "smoke": False, "window": {"oos_start": window["oos_start"], "oos_end": window["oos_end"]}})
    codes = list(models)
    baseline = {code: verdict_round15_baseline(model) for code, model in models.items()}
    passed = [code for code, item in baseline.items() if item["passed"]]
    sharpe_ci = {code: median_sharpe_interval(model["daily"]) for code, model in models.items()}
    pairs = p11_pairs(models)
    dispersion = p11_dispersion(models)
    funding = p11_funding_verdict(models)
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "research_window_note": note, "codes": codes,
        "a0_check": a0_check,
        "runs": {code: _p11_public(model) for code, model in models.items()}, "reference": _p11_public(reference),
        "extra": {code: _public(model) for code, model in extra.items()},
        "rules": {code: {key: value for key, value in run.items() if key != "daily"} for code, run in rules.items()},
        "phase_summary": {code: phase_summary(model) for code, model in models.items()},
        "baseline": {"models": baseline, "passed": passed, "n_passed": len(passed)}, "sharpe_ci": sharpe_ci, "pairs": pairs,
        "dispersion": dispersion, "funding": funding, "reconciliation": p11_reconciliation(models),
        "ensemble": p11_ensemble_verdict(dispersion, pairs), "n3": verdict_n3_capacity(models["R_N3"], models["R_N2"]),
        "conclusions": p11_conclusions(models, {"models": baseline}, sharpe_ci, funding, pairs),
        "active": active_period({**every, **extra}), "appendix": appendix_block(models, load_local_appendix(root, models["R_N2"])),
        "complementarity": p11_complementarity(models, rules, passed=passed),
        "flat": {code: flat_stretch(model["series"][BASE_TAG]) for code, model in every.items()},
        "funnel": {code: signal_funnel(code, models[code], root) for code in P11_DIAG_CODES}, "buckets": p11_buckets(models["A0"]),
        "thresholds": {
            "valid_baseline": {"sharpe_floor": VALID_SHARPE_FLOOR, "mdd_ceiling": VALID_MDD_CEILING, "vol_ceiling": R15_VOL_CEILING,
                               "leverage_ceiling": R15_LEVERAGE_CEILING},
            "n3": {"vol_ceiling": R15_VOL_CEILING, "leverage_ceiling": R15_LEVERAGE_CEILING, "mdd_ceiling": VALID_MDD_CEILING},
            "bootstrap": {"block_days": BLOCK_DAYS, "n_boot": BOOT_B, "seed": BOOT_SEED, "confidence": BOOT_CONFIDENCE},
            "blend": {"lookback": BLEND_LOOKBACK, "min_days": BLEND_MIN_DAYS},
            "funding_cap": P11_FUNDING_CAP, "ensemble_groups": [list(group) for group in P11_LOCKED_GROUPS],
            "entry_thresh": P11_ENTRY_THRESH, "appendix_window": list(P11_APPENDIX_WINDOW), "active_start": P11_ACTIVE_START,
            "dd_window": list(P11_DD_WINDOW), "focus_month": P11_FOCUS_MONTH,
        },
    }
    conclusions, n3 = data["conclusions"], data["n3"]
    passed_text = "、".join(f"`{code}`" for code in passed) if passed else "没有一组"
    interaction = pairs["A3 − A1"]["base"]["improved"] and pairs["A3 − A2"]["base"]["improved"]  # A3 相对两个单因子都显著改善（0.08% 档）
    header = [
        "# 阶段十一 · 独立 AI 线双路归因：R_B2 预测集成 × 资金费过滤 2×2、R_N3 配对与只读诊断", "",
        f"- 窗口性质：{RESEARCH_WINDOW_NOTE}。**本报告的全部结论都需要 2026-12 之后的前向数据验证，不构成验收。**",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天；六场 AI 运行、R_B2 参照与纯规则 "
        "`T3_ASVOL` 同窗，标注为「历史研究对照窗（2023-12-01 ~ 2026-11-30 UTC）」）",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：A0 ~ A3、R_N2、R_N3 与参照 `R_B2`（另加共同活跃期诊断用到的 `M_B2` / `M_B3` / `M_N2` / `R_B3`）取自已入库的运行汇总 "
        "`reports/indep_ai/<run_id>/summary.json`（日收益序列就在汇总里）；`T3_ASVOL` 的指标取自其入库汇总，日收益取自本地逐日净值 "
        "`outputs/<run_id>/daily_nav.csv`。只读诊断 #2 另读各场本地的样本外预测与基准档账本，R_N2 的附录「完整重放」读本地只读诊断产物"
        "（都不入库，读前都与入库汇总交叉核对）。本报告不重跑、不重训、不调参。",
        "- 登记的两个默认关闭的开关：**原始预测等权集成** = 3 组不重叠 3 种子 [42, 1042, 2042] / [1024, 2024, 3024] / [2026, 3026, 4026] "
        "先平均原始预测、再送进去均值与状态机，每组唯一一条账本；**资金费过滤** = 开仓决策时点之前 24h 的方向资金费负担 ≥ 8 bps 时空仓"
        "新开被拦截、反手降级为只平旧仓（阈值在全部 5 档成本上不变，只作开仓风控）。",
        "- 口径：`A0` / `A2` / `R_N2` / `R_N3` 每格是 3 个固定种子 [42, 1024, 2026] 的中位数 [min, max]；`A1` / `A3` 每格是 3 个集成重复组"
        "（g1 / g2 / g3）的中位数 [min, max]，属于本轮新增的**类比评价**，与原始 3 种子单模型的计分分栏单列、不互相替换——跨组离散度"
        "下降只反映对训练随机性更稳，3 组仍共享同一段市场行情。基准成本档为永续单边 0.08% + 真实资金费率；净夏普在日权益序列上按 "
        "365 天年化；7 项 AI 有效基线用未四舍五入的入库数值判定。",
        f"- 结论摘要（历史对照窗内的事实，需前向验证）：A1 预测集成 —— {data['ensemble']['text']}；A2 资金费过滤 —— {funding['verdict']}；"
        f"A3 交互 —— {'0.08% 档相对 A1 与 A2 都有区间不含 0 的净夏普改善' if interaction else '0.08% 档没有同时相对 A1 与 A2 取得区间不含 0 的净夏普改善'}；"
        f"R_N3 —— {n3['text']}；7 项 AI 有效基线全部达成：{passed_text}；逐组结论："
        + "、".join(f"`{code}` {conclusions[code]['verdict']}" for code in codes) + "。",
    ]
    return {"markdown": p11_markdown(data, header), "data": data}


# --------------------------------------------------------------------------------------
# 报告：主对照表与 2×2 / 配对归因
# --------------------------------------------------------------------------------------
def _p11_every(data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """主表里的七行：六场阶段十一运行 + 参照 R_B2。"""
    return [*((code, data["runs"][code]) for code in data["codes"]), (P11_REFERENCE[0], data["reference"])]


def _p11_name(code: str) -> str:
    return f"`{code}`" + ("（A0 的核对对象）" if code == P11_REFERENCE[0] else "")


def _spread(stats: dict[str, Any] | None, render) -> str:
    """``_seed_stats`` 的结果 → ``中位 [min, max]``（与 :func:`span` 同一写法）。"""
    return span(stats, render)


def _interval_text(boot: dict[str, Any] | None) -> str:
    return f"[{_signed(boot['ci_low'], _two)}, {_signed(boot['ci_high'], _two)}]" if boot else DASH


def _p11_main_sections(data: dict[str, Any]) -> list[Block]:
    runs, codes = data["runs"], data["codes"]
    every = _p11_every(data)
    phases = data["phase_summary"]
    checks = data["baseline"]["models"]
    sections: list[Block] = [(
        "一页对照（基准成本档：永续单边 0.08% + 真实资金费率；每格：中位数 [min, max]）",
        "A0 / A2 / R_N2 / R_N3 是 3 个固定种子 [42, 1024, 2026]；A1 / A3 是 3 个集成重复组（g1 / g2 / g3，类比评价）。RankIC 取全部样本外"
        "拼接的真实标签（A1 / A3 是等权平均后的预测）；「6 相位中位净夏普」= 6 个日频相位各自的中位净夏普的均值 / 最小值 / 最大值"
        "（只读诊断 #3）；「7 项基线」= 4.1 节七项里达成的项数。",
        ["代号", "run_id", "预测输入", "资金费过滤", "可训练参数量", "RankIC", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤",
         "月均单边换手", "盯市名义杠杆最高", "6 相位中位净夏普：均值 / 最小 / 最大", "7 项基线达成"],
        [
            [
                _p11_name(code), f"`{model['run_id']}`", model.get("inputs") or "原 R_B2 的 3 个单模型", model.get("funding_filter") or "关",
                fmt(model["n_params"], 0), span(model["diagnostics"].get("mean_rank_ic"), _four),
                _cell(model, BASE_TAG, "metrics", "sharpe", _two), _cell(model, BASE_TAG, "metrics", "ann_return", pct),
                _cell(model, BASE_TAG, "metrics", "ann_vol", pct), _cell(model, BASE_TAG, "metrics", "max_drawdown", pct),
                _cell(model, BASE_TAG, "metrics", "max_drawdown_hourly", pct), _cell(model, BASE_TAG, "turnover", "monthly_one_way_turnover", pct),
                _risk_span(model, BASE_TAG, "max_mtm_leverage"),
                " / ".join(fmt(phases[code][key], 2) for key in ("mean", "min", "max")) if code in phases else DASH,
                f"{sum(checks[code]['checks'].values())} / {len(checks[code]['checks'])}" if code in checks else DASH,
            ]
            for code, model in every
        ],
    )]
    sections.append((
        "0.08% 基准档与 0.10% 压力档（每格：中位数 [min, max]）",
        "换手、回撤与盯市杠杆在各成本档各自独立重放的账本上计算；Σ资金费收支以 + 为收入，损益为初始净值单位。",
        ["代号", "档位", "净夏普", "净年化", "月均单边换手", "日线最大回撤", "小时级最大回撤", "盯市名义杠杆最高", "Σ价格损益", "Σ资金费收支",
         "Σ费用", "净夏普为正的重复"],
        [
            [_p11_name(code), LEVEL_LABELS[tag], _cell(model, tag, "metrics", "sharpe", _two), _cell(model, tag, "metrics", "ann_return", pct),
             _cell(model, tag, "turnover", "monthly_one_way_turnover", pct), _cell(model, tag, "metrics", "max_drawdown", pct),
             _cell(model, tag, "metrics", "max_drawdown_hourly", pct), _risk_span(model, tag, "max_mtm_leverage"),
             _cell(model, tag, "pnl", "sum_price_pnl", pct), _cell(model, tag, "pnl", "sum_funding", pct), _cell(model, tag, "pnl", "sum_fees", pct),
             f"{_positive_seeds(model, tag)} / {len(model['seeds'])}"]
            for code, model in every for tag in PHASE_TAGS
        ],
    ))
    dispersion = data["dispersion"]
    sections.append((
        "逐种子 / 逐集成组净夏普与跨重复离散度（规格书 4.3.3）",
        "A1 / A3 的三个重复是集成组 g1 / g2 / g3（分别以种子 42 / 1024 / 2026 为首），不是单模型种子；「最好 − 最差」= 各重复净夏普的极差。"
        "3 组集成共享同一段市场行情，离散度变小只说明对训练随机性更稳。",
        ["代号", "0.08%：各重复净夏普", "中位", "最好 − 最差", "最差重复", "0.10%：各重复净夏普", "中位", "最好 − 最差", "最差重复",
         "月均单边换手（0.08% 中位）"],
        [
            [_p11_name(code), " / ".join(fmt(value, 2) for value in dispersion[code][BASE_TAG]["sharpes"].values()),
             fmt(dispersion[code][BASE_TAG]["median"], 2), fmt(dispersion[code][BASE_TAG]["spread"], 2), fmt(dispersion[code][BASE_TAG]["worst"], 2),
             " / ".join(fmt(value, 2) for value in dispersion[code][STRESS_TAG]["sharpes"].values()),
             fmt(dispersion[code][STRESS_TAG]["median"], 2), fmt(dispersion[code][STRESS_TAG]["spread"], 2), fmt(dispersion[code][STRESS_TAG]["worst"], 2),
             pct(dispersion[code][BASE_TAG]["monthly_one_way_turnover"])]
            for code in codes
        ],
    ))
    sections.append((
        "成本压力（5 档净夏普；每格：中位数 [min, max]）",
        "四档永续单边 0.05% / 0.08% / 0.10% / 0.15% 另加小资金 Maker 专项档，各档都完整独立重放并扣除真实资金费率；A2 / A3 的资金费过滤阈值在全部档位上不变。",
        ["代号", *(LEVEL_LABELS[tag] for tag, _ in LEVELS)],
        [[_p11_name(code), *(_cell(model, tag, "metrics", "sharpe", _two) for tag, _ in LEVELS)] for code, model in every],
    ))
    hours = list(runs[codes[0]]["phases"])
    rows = []
    for code, model in every:
        summary = phases.get(code) or phase_summary(model)
        rows.append(
            [_p11_name(code), *(fmt(summary["medians"][hour], 2) for hour in hours), fmt(summary["mean"], 2), fmt(summary["min"], 2),
             fmt(summary["max"], 2), "是" if summary["n_phases"] == len(hours) and summary["min"] > 0 else "否"]
        )
    sections.append((
        "6 相位日频敏感性（基准成本档；同一份样本外预测，每天只在一个固定的 UTC 小时决策；每格：各相位的中位净夏普）",
        "阶段十 / 十一的主回测就是 00:00 相位（主裁决严格锁死在 00:00 UTC）。最右三列是只读诊断 #3（规格书 4.2）：6 个相位中位净夏普的"
        "均值 / 最小值 / 最大值，防止单一相位的抽签噪声遮蔽集成、过滤或扩容的真实方向。",
        ["代号", *(f"{int(hour):02d}:00" for hour in hours), "均值", "最小值", "最大值", "6 相位全正"], rows,
    ))
    sections.append((
        "分年度净值倍数（基准成本档；每格：中位数 [min, max]）",
        "",
        ["代号", *PERIODS],
        [
            [_p11_name(code), *(span(next((row["nav"] for row in model["yearly"] if row["period"] == period), None), mult) for period in PERIODS)]
            for code, model in every
        ],
    ))
    flat = data["flat"]

    def flat_cell(code: str) -> str:
        model = data["runs"].get(code) or data["reference"]
        unit = "集成组" if model["ensemble"] else "种子"
        return "；".join(
            f"{unit} {seed}：{item['first_traded_day'][:10]}（{item['leading_flat_days']} / {item['flat_days']}）" if item["first_traded_day"] is not None
            else f"{unit} {seed}：全窗口空仓（{item['n_days']} 天）"
            for seed, item in flat[code].items()
        )

    sections.append((
        "空仓期（基准成本档；日收益恰为 0 的日子 = 当天没有持仓也没有成交）",
        "每格列出全部重复：首个非零日收益的日子，括号里是样本外窗口开头连续空仓的天数 / 全窗口日收益为 0 的天数。同一段样本外窗口里各场实际在市的日子"
        "可能不同（预测幅度低于开仓门槛时状态机不开仓），比较回撤、换手与净夏普差时要连同这张表一起看；共同活跃期诊断（4.3.5）的起点见下文。",
        ["代号", "各重复：首个非零日收益的日子（开头空仓天数 / 全窗口空仓天数）"],
        [[_p11_name(code), flat_cell(code)] for code, _ in every],
    ))
    return sections


def _p11_attribution_sections(data: dict[str, Any]) -> list[Block]:
    sections: list[Block] = []
    rows = []
    for item in data["pairs"].values():
        for label, text in (("base", "0.08%"), ("stress", "0.10%")):
            block, boot = item[label], item[label]["bootstrap"]
            judged = (
                "改善（区间不含 0）" if block["improved"] else "恶化（区间不含 0）" if block["worsened"] else "证据不足（区间跨 0）"
            ) if boot else DASH
            rows.append(
                [f"`{item['left']}` − `{item['right']}`", text, fmt(block["median_sharpe_left"], 2), fmt(block["median_sharpe_right"], 2),
                 _signed(block["gain"], _two), _interval_text(boot), ("是" if boot["excludes_zero"] else "否") if boot else DASH, judged,
                 f"{block['n_left_better']} / {block['n_pairs']}"]
            )
    sections.append((
        f"配对检验：五组对照的中位净夏普差与 {BOOT_CONFIDENCE:.0%} 配对区块重采样区间（规格书 4.3.2）",
        f"两侧各重复单元的该档日收益对齐到共同交易日期，共用同一组 {BLOCK_DAYS} 天循环区块（B = {BOOT_B}，种子 {BOOT_SEED}）；每次重采样先对"
        "每条序列重算净夏普，再取「左侧重复的中位数 − 右侧重复的中位数」。区间跨 0 标为「证据不足」。「左侧更好的重复」按位置配对："
        "集成组 g1 / g2 / g3 对应 A0 的种子 42 / 1024 / 2026，其余按同号种子。",
        ["对照（左 − 右）", "档位", "左侧中位净夏普", "右侧中位净夏普", "差（左 − 右）", "差的 90% 置信区间", "区间不含 0", "判读",
         "左侧更好的重复"], rows,
    ))
    ensemble = data["ensemble"]
    rows = []
    for label, text in (("base", "0.08%"), ("stress", "0.10%")):
        row = ensemble["levels"][label]
        rows.append(
            [text, fmt(row["spread_single"], 2), fmt(row["spread_ensemble"], 2), _signed(_gap(row["spread_ensemble"], row["spread_single"]), _two),
             fmt(row["worst_single"], 2), fmt(row["worst_ensemble"], 2), fmt(row["median_single"], 2), fmt(row["median_ensemble"], 2),
             _signed(row["gain"], _two) + " " + _interval_text(row["bootstrap"]),
             DASH if row["dispersion_narrowed"] is None else ("是" if row["dispersion_narrowed"] else "否"),
             DASH if row["median_kept"] is None else ("是" if row["median_kept"] else "否")]
        )
    sections.append((
        "预测集成归因：A1 − A0（规格书 2.1 / 4.3.3；压低跨种子随机性、保住净夏普是两个分开的问题）",
        f"**{ensemble['text']}**。离散度 = 各重复净夏普的「最好 − 最差」；A1 的重复是集成组、A0 的重复是单模型种子，两者是分栏的类比评价"
        "（3 组集成仍共享同一段行情，离散度下降只反映对训练随机性更稳）。",
        ["档位", "A0：最好 − 最差", "A1：最好 − 最差", "间距变化（A1 − A0）", "A0：最差种子", "A1：最差集成组", "A0：中位净夏普",
         "A1：中位净夏普", "中位净夏普差（A1 − A0）与 90% 区间", "离散度是否下降", "中位净夏普是否保住"], rows,
    ))
    funding = data["funding"]
    rows = [
        [
            f"种子 {row['seed']}", str(row["n_blocked_open"]), str(row["n_degraded_reverse"]),
            f"{pct(row['funding_before'])} → {pct(row['funding_after'])}（少付 {_signed(row['funding_saved'], pct)}）",
            f"{pct(row['price_before'])} → {pct(row['price_after'])}（放弃 {_signed(row['price_forgone'], pct)}）",
            f"{pct(row['fees_before'])} → {pct(row['fees_after'])}（{_signed(row['fees_change'], pct)}）",
            f"{pct(row['net_before'])} → {pct(row['net_after'])}（{_signed(row['net_change'], pct)}）",
            f"{pct(row['turnover_before'])} → {pct(row['turnover_after'])}",
            DASH if row["covered"] is None else ("是" if row["covered"] else "否"),
        ]
        for row in funding["seeds"]
    ]
    summary = funding["summary"]
    rows.append(
        ["3 种子中位数", DASH, DASH, _signed(summary["funding_saved"]["median"], pct), _signed(summary["price_forgone"]["median"], pct),
         _signed(summary["fees_change"]["median"], pct), _signed(summary["net_change"]["median"], pct), DASH,
         f"{funding['n_covered']} / {len(funding['seeds'])}"]
    )
    sections.append((
        "资金费过滤归因：A2 − A0 的账本对账（规格书 2.3.4 / 4.3.3；同号种子配对，基准成本档）",
        f"**{funding['verdict']}**（3 个种子的「拦截新开 + 反手降级」合计 {funding['n_triggers']} 次；净损益没有下降的种子 {funding['n_covered']} / "
        f"{len(funding['seeds'])}）。"
        "「少付」「放弃」以 + 为多：少付的资金费是否足以覆盖放弃的价格收益，等价于看净损益变化是否不为负。月均单边换手 = 成交的订单名义"
        "（单边，初始净值单位）/ 月数。",
        ["种子", "拦截新开次数", "反手降级次数", "Σ资金费收支：过滤前 → 后", "Σ价格损益：前 → 后", "Σ费用：前 → 后", "净损益：前 → 后",
         "月均单边换手：前 → 后", "少付的资金费覆盖了放弃的收益"], rows,
    ))
    reconciliation = data["reconciliation"]
    for code in ("A2", "A3"):
        block = reconciliation[code]
        parts = block["parts"]
        rows = [
            [label, *(_spread(parts[part][key], render) for key, render in (
                ("n_blocked_open", lambda v: fmt(v, 0)), ("n_degraded_reverse", lambda v: fmt(v, 0)), ("affected_notional", lambda v: fmt(v, 4)),
                ("foregone_notional_monthly", lambda v: fmt(v, 4)), ("price_pnl", lambda v: fmt(v, 4)), ("unrealized_end", lambda v: fmt(v, 4)),
                ("funding_pnl", lambda v: fmt(v, 4)), ("fees", lambda v: fmt(v, 4)), ("net_pnl", lambda v: fmt(v, 4)),
            ))]
            for label, part in (("做多", "long"), ("做空", "short"), ("合计", "total"))
        ]
        sections.append((
            f"资金费过滤专项对账：`{code}` 的逐笔反事实（规格书 2.3.4；每格：各重复单元内部先加总，再取中位数 [min, max]）"
            + ("" if block["tested"] else "——**无有效检验（全期触发 0 次）**"),
            "反事实 = 假设被拦截的新腿照常成交：窗口内第一根有效 K 线的开盘价建仓、持有 24 小时后在开盘价了结，期间按真实结算付资金费、手续费一进一出"
            "两笔；反事实净损益为正 = 过滤放弃了收益，为负 = 过滤避开了亏损。它只衡量被拦截指令自己的 24 小时损益，"
            + ("过滤前后两条账本的总差异见上面的 A2 − A0 对账表。" if code == "A2" else
               "`A3` 是集成组，不做同号种子的过滤前后对账（单模型上的总差异见上面的 A2 − A0 对账表）。")
            + "全期触发 0 次时按规格书不得事后下调阈值重跑。",
            ["方向", "拦截新开次数", "反手降级次数", "受影响名义", "少成交的开仓名义 / 月", "反事实 24h 价格损益", "反事实期末浮动", "反事实 24h 资金费收支",
             "反事实 24h 手续费", "反事实 24h 净损益"], rows,
        ))
    buckets = data["buckets"]
    if buckets is None:
        sections.append(("只读诊断 #1：A0 持仓段按历史 24h 资金费负担分桶的归因", "A0 的入库汇总里没有分桶表（该场运行时没有开 --read-only-diagnostics）。", ["项目"], [[DASH]]))
        return sections
    rows = [
        [row["label"], _spread(row["n_episodes"], lambda v: fmt(v, 0)), _spread(row["share"], lambda v: pct(v, 1)),
         _spread(row["avg_holding_hours"], lambda v: fmt(v, 1)), _spread(row["price_pnl"], lambda v: fmt(v, 4)),
         _spread(row["funding_pnl"], lambda v: fmt(v, 4)), _spread(row["funding_share"], lambda v: pct(v, 1)),
         _spread(row["fees"], lambda v: fmt(v, 4)), _spread(row["net_pnl"], lambda v: fmt(v, 4))]
        for row in buckets["buckets"]
    ]
    total = buckets["total"]
    rows.append(
        ["合计", _spread(total["n_episodes"], lambda v: fmt(v, 0)), DASH, _spread(total["avg_holding_hours"], lambda v: fmt(v, 1)),
         _spread(total["price_pnl"], lambda v: fmt(v, 4)), _spread(total["funding_pnl"], lambda v: fmt(v, 4)), "100.0%",
         _spread(total["fees"], lambda v: fmt(v, 4)), _spread(total["net_pnl"], lambda v: fmt(v, 4))]
    )
    edges = " / ".join(f"{value:.4%}" for value in buckets["edges"])
    sections.append((
        f"只读诊断 #1：A0 持仓段按历史 {buckets['hours']}h 方向资金费负担分桶的归因（规格书 2.4；基准成本档；每格：3 种子中位数 [min, max]）",
        f"持仓段 = 同一合约从净持仓由 0 变为非 0（新开仓或反手新腿）到回到 0 的连续区间；归属档位 = 建仓所在决策时点之前 {buckets['hours']}h（不含该时点）"
        f"该合约已结算资金费率之和 × 段方向（分界 {edges}，即 < 3 / [3, 6) / [6, 8) / ≥ 8 bps；负值落在第一档）。「占全部资金费收支」= 该档的 "
        "Σ资金费 / 全部持仓段的 Σ资金费（两者同为负时为正占比，越大说明资金费拖累越集中在这一档）。各分量在同一个种子内可加，表里的中位数跨种子取、"
        f"未必可加；零交易改动、零搜参。回看窗口里有缺线小时槽的持仓段：{_spread(buckets['n_missing'], lambda v: fmt(v, 0))} 段。",
        ["历史 24h 方向资金费负担", "持仓段数", "段数占比", "平均持仓小时", "Σ价格损益", "Σ资金费", "占全部资金费收支", "Σ手续费", "Σ净损益"], rows,
    ))
    return sections


# --------------------------------------------------------------------------------------
# 报告：R_N3 配对与训练遥测、只读诊断 #2、冲击依赖与只读附录
# --------------------------------------------------------------------------------------
def _fold_seconds(model: dict[str, Any]) -> list[float]:
    return [float(fold["seconds"]) for seed in model["seeds"] for fold in model["training"][seed] if fold["seconds"] is not None]


def _fold_gpu(model: dict[str, Any]) -> list[float]:
    return [float(fold["peak_gpu_mb"]) for seed in model["seeds"] for fold in model["training"][seed] if fold["peak_gpu_mb"] is not None]


def training_seconds(model: dict[str, Any]) -> float | None:
    """一场运行全部折次的训练耗时合计（秒）。"""
    seconds = _fold_seconds(model)
    return float(np.sum(seconds)) if seconds else None


def median_fold_seconds(model: dict[str, Any]) -> float | None:
    seconds = _fold_seconds(model)
    return float(np.median(seconds)) if seconds else None


def peak_gpu_mb(model: dict[str, Any]) -> float | None:
    gpu = _fold_gpu(model)
    return max(gpu) if gpu else None


def _training_cost(model: dict[str, Any]) -> tuple[str, str, str]:
    """训练耗时合计（秒 / 小时）、单折耗时中位数与显存峰值的展示文本。"""
    total, median, gpu = training_seconds(model), median_fold_seconds(model), peak_gpu_mb(model)
    return (
        DASH if total is None else f"{total:,.0f} 秒（{total / 3600.0:.1f} 小时）", DASH if median is None else f"{median:,.1f} 秒",
        DASH if gpu is None else f"{gpu:,.0f}",
    )


def _wall_clock(seconds: Any) -> str:
    return DASH if _blank(seconds) else f"{float(seconds):,.0f} 秒（{float(seconds) / 3600.0:.1f} 小时）"


def _p11_n3_sections(data: dict[str, Any]) -> list[Block]:
    runs, verdict = data["runs"], data["n3"]
    n2, n3 = runs["R_N2"], runs["R_N3"]
    rows = []
    for code, model in (("R_N2", n2), ("R_N3", n3)):
        rows.append(
            [f"`{code}`", f"`{model['run_id']}`", f"{model['n_params']:,}", f"C = {model['params']['channels']}",
             span(model["diagnostics"]["mean_rank_ic"], _four), _cell(model, BASE_TAG, "metrics", "sharpe", _two),
             _cell(model, STRESS_TAG, "metrics", "sharpe", _two), _cell(model, BASE_TAG, "turnover", "monthly_one_way_turnover", pct),
             _risk_span(model, BASE_TAG, "max_mtm_leverage"), _cell(model, STRESS_TAG, "metrics", "max_drawdown", pct),
             _cell(model, BASE_TAG, "metrics", "ann_vol", pct)]
        )
    sections: list[Block] = [(
        "R_N3 对 R_N2：同条件配对（残差标签 + 阶段十映射全开；只把因果 TCN 的通道从 56 加到 96）",
        "两场都是 3 个固定种子 [42, 1024, 2026] × 12 折（同号种子逐一配对）；训练成本见下一张表。",
        ["代号", "run_id", "可训练参数量", "通道数", "RankIC", "净夏普（0.08%）", "净夏普（0.10%）", "月均单边换手（0.08%）",
         "盯市名义杠杆最高（0.08%）", "日线最大回撤（0.10%）", "年化波动（0.08%）"], rows,
    )]
    cost = {code: _training_cost(model) for code, model in (("R_N2", n2), ("R_N3", n3))}
    elapsed = {code: model.get("elapsed") for code, model in (("R_N2", n2), ("R_N3", n3))}

    def ratio(left: Any, right: Any) -> str:
        return _signed(_ratio(left, right), lambda value: fmt(value, 2)) + "x"

    pairs = (
        ("可训练参数量", fmt(n2["n_params"], 0), fmt(n3["n_params"], 0), ratio(n3["n_params"], n2["n_params"])),
        ("训练耗时合计（36 个折次）", cost["R_N2"][0], cost["R_N3"][0], ratio(training_seconds(n3), training_seconds(n2))),
        ("单折训练耗时中位数", cost["R_N2"][1], cost["R_N3"][1], ratio(median_fold_seconds(n3), median_fold_seconds(n2))),
        ("显存峰值（MB）", cost["R_N2"][2], cost["R_N3"][2], ratio(peak_gpu_mb(n3), peak_gpu_mb(n2))),
        ("墙钟耗时（读数据 + 训练 + 全部成本档与相位重放）", _wall_clock(elapsed["R_N2"]), _wall_clock(elapsed["R_N3"]),
         ratio(elapsed["R_N3"], elapsed["R_N2"])),
    )
    sections.append((
        "训练成本：R_N2 对 R_N3（任务书第 3 节第 3 问）",
        "训练耗时 = 各折 `seconds` 的合计 / 中位数（只在训练上计时）；显存峰值 = 各折 `peak_gpu_mb` 的最大值；墙钟耗时 = 入库汇总的 "
        "`elapsed_sec`。R_N2 是阶段十的入库运行、R_N3 是本场单卡独占训练，两场的墙钟耗时都含同样口径的 5 档成本与 6 相位重放"
        "（R_N3 另含只读诊断与附录重放，且两场的机器状态不同，墙钟倍率只作粗略参照）。",
        ["项目", "`R_N2`（C = 56）", "`R_N3`（C = 96）", "R_N3 / R_N2"],
        [[name, before, after, change] for name, before, after, change in pairs],
    ))
    values, checks = verdict["values"], verdict["checks"]
    limits = data["thresholds"]["n3"]

    def median_sharpe(model: dict[str, Any], tag: str) -> Any:
        return _median(model, tag, "metrics", "sharpe")

    n2_med, n3_med = median_sharpe(n2, BASE_TAG), median_sharpe(n3, BASE_TAG)
    n2_stress, n3_stress = median_sharpe(n2, STRESS_TAG), median_sharpe(n3, STRESS_TAG)
    vol, leverage = values["ann_vol"], values["max_mtm_leverage"]
    same = verdict["n_same_direction"]
    rows = [
        ["0.08% 档中位净夏普相对 R_N2 提高", f"{fmt(n2_med, 2)} → {fmt(n3_med, 2)}（{_signed(values['gain_base'], _two)}）", "> 0",
         _mark(checks["median_sharpe_improved_base"])],
        ["0.10% 档中位净夏普相对 R_N2 提高", f"{fmt(n2_stress, 2)} → {fmt(n3_stress, 2)}（{_signed(values['gain_stress'], _two)}）", "> 0",
         _mark(checks["median_sharpe_improved_stress"])],
        ["每档至少 2/3 配对种子同向改善（42 / 1024 / 2026 逐一配对）",
         f"0.08%：{same[BASE_TAG]} / 3；0.10%：{same[STRESS_TAG]} / 3", "各档 ≥ 2",
         _mark(checks["two_thirds_paired_seeds_improved_base"] and checks["two_thirds_paired_seeds_improved_stress"])],
        ["R_N3 的年化波动（0.08% 档）", f"{pct(vol['median'])} / {pct(vol['max']) if not _blank(vol['max']) else DASH}",
         f"≤ {limits['vol_ceiling']:.0%}（按每一个种子）", _mark(checks["ann_vol_within_ceiling_every_seed"])],
        ["R_N3 的最大小时盯市名义杠杆（0.08% 档）",
         f"{fmt(leverage['median'], 2)}x / {fmt(leverage['max'], 2)}x", f"≤ {limits['leverage_ceiling']:.2f}x（按每一个种子）",
         _mark(checks["mtm_leverage_within_ceiling_every_seed"])],
        ["R_N3 的日线最大回撤（0.10% 档）", pct(values["median_daily_mdd_stress"]), f"不深于 {pct(limits['mdd_ceiling'], 0)}",
         _mark(checks["daily_mdd_stress"])],
        ["RankIC 的变化（只描述，不进判定）",
         f"{fmt(n2['diagnostics']['mean_rank_ic']['median'], 4)} → {fmt(n3['diagnostics']['mean_rank_ic']['median'], 4)}"
         f"（{_signed(verdict['rank_ic_gain'], _four)}）", DASH, DASH],
    ]
    sections.append((
        "R_N3 配对保留标准（规格书 3.2）",
        f"**{verdict['text']}**。只有 RankIC 提高而交易净夏普没有改善时暂停继续扩容；即便通过本项，也不在本阶段自动启动百万参数模型。",
        ["条件", "取值（R_N2 → R_N3）", "门槛", "判定"], rows,
    ))
    rows = []
    for code, model in (("R_N2", n2), ("R_N3", n3)):
        for seed in model["seeds"]:
            folds = model["training"][seed]
            best = [fold["best_epoch"] for fold in folds if fold["best_epoch"] is not None]
            validation = [fold["val_loss"] for fold in folds if fold["val_loss"] is not None]
            losses = [value for value in model["train_loss"][seed] if value is not None]
            cost = _training_cost({**model, "seeds": [seed]})
            rows.append(
                [f"`{code}`", f"种子 {seed}", " ".join(fmt(value, 0) for value in best), fmt(float(np.median(losses)), 6) if losses else DASH,
                 fmt(float(np.median(validation)), 6) if validation else DASH, *cost]
            )
    sections.append((
        "训练遥测（规格书 3.2.1；逐种子 × 12 折）",
        "训练 / 验证损失 = 各折最佳 epoch 上的训练集 / 验证集损失的逐折中位数（R_N2 是阶段十的入库运行，当时没有记录训练损失，记 -）；"
        "逐折明细（含每折的最佳 epoch、耗时与显存峰值）见两场各自的 summary.json 与 summary.md。",
        ["代号", "种子", "逐折最佳 epoch", "最佳 epoch 上的训练损失（中位数）", "验证损失（中位数）", "训练耗时合计（12 折）",
         "单折耗时中位数", "显存峰值（MB）"], rows,
    ))
    return sections


def _p11_signal_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for code in P11_DIAG_CODES:
        block = data["funnel"][code]
        if block is None:
            rows.append([f"`{code}`", *(9 * [DASH])])
            continue
        rows.append(
            [f"`{code}`", _spread(block["n_signals"], lambda v: fmt(v, 0)), _spread(block["std"], lambda v: fmt(v, 4)),
             _spread(block["p75"], lambda v: fmt(v, 4)), _spread(block["p90"], lambda v: fmt(v, 4)), _spread(block["p95"], lambda v: fmt(v, 4)),
             _spread(block["share_above_entry"], lambda v: pct(v, 1)), _spread(block["avg_daily_positions"], lambda v: fmt(v, 1)),
             _spread(block["avg_daily_gross_leverage"], lambda v: pct(v, 1)), _spread(block["max_hourly_mtm_leverage"], lambda v: fmt(v, 3))]
        )
    threshold = f"{data['thresholds']['entry_thresh']:.4%}"
    missing = [code for code in P11_DIAG_CODES if data["funnel"][code] is None]
    return [(
        f"只读诊断 #2：预测幅值分布与 ±{threshold} 死区拦截率（规格书 3.3；基准成本档；每格：3 种子中位数 [min, max]）",
        "y_hat_demean = 主回测决策时点（每天 00:00 UTC）上同一截面内对有效预测去均值后的分数，与引擎 cs_demean 用的是同一个函数；"
        f"P75 / P90 / P95 是 |y_hat_demean| 的分位数，「跨过门槛的信号占比」= |y_hat_demean| > {threshold}（开仓 / 反手门槛）的 (时点, 合约) 占比"
        "——占比小说明绝大多数信号死在映射阈值上，瓶颈更可能在信号映射而不是模型容量。日均有效持仓币数 / 日均总名义杠杆取基准档账本每天"
        " 23:00 的值；最大小时盯市杠杆与入库汇总逐项核对。数据取自本地的样本外预测与基准档账本，读前已用它们复算入库的 RankIC"
        + (f"。缺少本地明细的组记 -：{'、'.join(f'`{code}`' for code in missing)}。" if missing else "。"),
        ["代号", "信号数", "y_hat_demean 的 std", "P75（abs）", "P90（abs）", "P95（abs）", f"跨过 ±{threshold} 门槛的信号占比",
         "日均有效持仓币数", "日均总名义杠杆", "最大小时盯市杠杆"], rows,
    )]


def _p11_shock_sections(data: dict[str, Any]) -> list[Block]:
    runs, codes = data["runs"], data["codes"]
    rows = []
    for code in codes:
        model = runs[code]
        rows.append(
            [f"`{code}`", span(_shock_stats(model, "threshold_return"), lambda v: pct(v, 2)), span(_shock_stats(model, "n_shocks"), lambda v: fmt(v, 0)),
             span(_shock_stats(model, "leave_sharpe"), _two), span(_shock_stats(model, "leave_best_days_sharpe"), _two),
             _cell(model, BASE_TAG, "metrics", "sharpe", _two)]
        )
    sections: list[Block] = [(
        "冲击依赖：shock_days 统计（规格书 4.3.4；基准成本档；每格：中位数 [min, max]）",
        "冲击日 = 日净收益落在全样本最高 5% 的日子，相邻冲击日聚成一个冲击；「剔除最赚钱 2 个冲击后的净夏普」= 去掉簇内复利收益最大的两个冲击"
        "之后剩余日子的净夏普，「剔除单日收益最高的 2 天」是不依赖分位阈值的朴素口径。最右一列是原账本的净夏普，便于对照。",
        ["代号", "冲击日门槛（日收益 95% 分位）", "冲击个数", "剔除最赚钱 2 个冲击后的净夏普", "剔除单日收益最高的 2 天后的净夏普",
         "原账本净夏普"], rows,
    )]
    appendix = data["appendix"]
    first, last = appendix["window"]
    rows = []
    for code in codes:
        block = appendix["dropped"][code]
        full, dropped = block["full"], block["dropped"]
        rows.append(
            [f"`{code}`", _spread(block["window_return"], pct), _spread(block["n_days"], lambda v: fmt(v, 0)),
             _spread(full["sharpe"], _two), _spread(dropped["sharpe"], _two), _spread(full["ann_return"], pct), _spread(dropped["ann_return"], pct),
             _spread(full["ann_vol"], pct), _spread(dropped["ann_vol"], pct), _spread(full["max_drawdown"], pct),
             _spread(dropped["max_drawdown"], pct)]
        )
    sections.append((
        f"只读附录 · 表 1「删日重算」：{first} ~ {last} 四天的贡献（规格书 4.3.4；基准成本档；每格：中位数 [min, max]）",
        "只做算术：把这几天从各重复的日收益序列里删掉后重算指标（不是重放——其后各天的仓位、权益路径与波动缩放都没有变）。「窗口内复利收益」= "
        "这几天在原账本上的 Π(1 + 日收益) − 1，即它们对全期净收益的贡献。这组日期只是复核对象，严禁写入任何交易或训练的过滤逻辑。",
        ["代号", "窗口内复利收益", "窗口天数", "原账本净夏普", "删日后净夏普", "原账本净年化", "删日后净年化", "原账本年化波动", "删日后年化波动",
         "原账本日线最大回撤", "删日后日线最大回撤"], rows,
    ))
    rows = []
    for code in codes:
        block = appendix["replay"][code]
        if block is None:
            rows.append([f"`{code}`", "本地产物不存在，未重放", *(6 * [DASH])])
            continue
        gain = _gap(block["sharpe"]["median"], appendix["dropped"][code]["full"]["sharpe"]["median"])
        rows.append(
            [f"`{code}`", appendix["replay_source"][code], _spread(block["sharpe"], _two), _signed(gain, _two),
             _spread(block["ann_return"], pct), _spread(block["ann_vol"], pct), _spread(block["max_drawdown"], pct),
             fmt(max(seed["max_gross_inside"] for seed in block["seeds"].values()), 4)]
        )
    sections.append((
        f"只读附录 · 表 2「完整重放」：{first} ~ {last} 窗口内强制空仓后的完整重放（规格书 4.3.4；基准成本档；每格：中位数 [min, max]）",
        "窗口之内每个决策点都强制空仓（全部持仓平掉、不建任何新仓），窗口之外一切照旧，其后的仓位、权益路径与组合波动缩放都随重放自然演变——"
        "与表 1 的删日重算是两回事，两张表严格分开。重放用同一份样本外预测，由各场运行时的只读诊断命令行触发，窗口不写在任何配置或策略规则里；"
        "R_N2 的重放取自本地的只读诊断产物（不入库，其正式账本已与入库汇总逐项核对）。「窗口内最大持仓名义」= 窗口起点发不出平仓指令的合约"
        "（缺线）残留的名义，按引擎既有规则顺延平掉。",
        ["代号", "重放结果来源", "强制空仓后净夏普", "相对原账本的变化", "强制空仓后净年化", "强制空仓后年化波动", "强制空仓后日线最大回撤",
         "窗口内最大持仓名义"], rows,
    ))
    return sections


# --------------------------------------------------------------------------------------
# 报告：共同活跃期、与 T3_ASVOL 的互补性、裁决、逐组结论与口径说明
# --------------------------------------------------------------------------------------
def _shock_stats(model: dict[str, Any], key: str) -> dict[str, Any]:
    return _seed_stats(model["seed_shock"][seed][BASE_TAG][key] for seed in model["seeds"])


def _p11_active_sections(data: dict[str, Any]) -> list[Block]:
    active = data["active"]
    labels = {
        "M_B2": "`M_B2`（阶段十，绝对收益标签）", "M_B3": "`M_B3`（阶段十，绝对收益标签）", "M_N2": "`M_N2`（阶段十，绝对收益标签）",
        "R_B3": "`R_B3`（阶段十，残差标签）",
    }
    rows = [
        [
            labels.get(code) or _p11_name(code), str(active["runs"][code]["n_days"]),
            _spread(active["runs"][code]["sharpe"], _two), _spread(active["runs"][code]["ann_return"], pct),
            _spread(active["runs"][code]["ann_vol"], pct), _spread(active["runs"][code]["max_drawdown"], pct),
        ]
        for code in (*(code for code, _ in _p11_every(data)), "M_B2", "M_B3", "M_N2", "R_B3")
    ]
    sections: list[Block] = [(
        f"实际可比活跃期只读诊断：{active['start']} ~ 样本外末日的共同活跃区间（规格书 4.3.5；基准成本档；每格：中位数 [min, max]）",
        f"起点 {active['start']} 是规格书点名的日子——四个原树模型（`M_B2` / `M_B3` / `R_B2` / `R_B3`）全部种子里最晚的首个非零日收益日子"
        f"（{active['latest_tree_first_trade']}{'，两者一致' if active['start_matches'] else '，**两者不一致，如实列出，起点仍按规格书**'}）；各重复的基准档"
        "日收益截取到该区间后重算（净值从 1 起算，保留其后全部空仓日）。这只是诊断，不改变任何正式统计的起点，也不进入任何裁决。",
        ["代号", "天数", "净夏普", "净年化", "年化波动", "日线最大回撤"], rows,
    )]
    rows = [
        [
            f"`{item['residual']}` 对 `{item['mapping']}`",
            f"{_signed(item['full_base']['gain'], _two)} {_interval_text(item['full_base'])}",
            f"{_signed(item['full_stress']['gain'], _two)} {_interval_text(item['full_stress'])}",
            f"{_signed(item['active_base']['gain'], _two)} {_interval_text(item['active_base'])}",
        ]
        for item in active["residual_vs_absolute"].values()
    ]
    sections.append((
        "阶段十 absolute (M) 对 cs_residual (R) 的净夏普差（R − M 的 3 种子中位数之差与 90% 配对区块重采样区间）",
        "同一张表里并列全期与共同活跃期：原树模型在样本外窗口开头有一段空仓期，全期与活跃期的差异来自这段日子。",
        ["对照（R 对 M）", "全期 · 0.08%", "全期 · 0.10%", f"共同活跃期（{active['start']} 起）· 0.08%"], rows,
    ))
    return sections


def _p11_context_sections(data: dict[str, Any]) -> list[Block]:
    comp, codes = data["complementarity"], data["codes"]
    anchor = P11_RULE_ANCHOR
    if comp["groups"] is None:
        return [(
            "与现役最优纯规则 T3_ASVOL 的互补性与 50/50 拼合",
            f"缺少 T3_ASVOL 的本地逐日净值 `{DETAILS_DIR}/{P11_RULE_RUN}/daily_nav.csv`（不入库的明细），本节各格记 -；其余各节不受影响。",
            ["项目"], [[DASH]],
        )]
    rule, dd = comp["rule"], data["thresholds"]["dd_window"]
    sections: list[Block] = []
    rows = [
        [f"`{code}`", _spread(comp["groups"][code]["correlation"], lambda value: fmt(value, 3)),
         _spread(comp["groups"][code]["rule_losing_mean_return"], lambda value: pct(value, 2)),
         _spread(comp["groups"][code]["focus_month_return"], pct), _spread(comp["groups"][code]["dd_window_return"], pct)]
        for code in codes
    ]
    rows.append(["`T3_ASVOL`（参照）", DASH, pct(rule["rule_losing_mean_return"]), pct(rule["focus_month_return"]), pct(rule["dd_window_return"])])
    sections.append((
        "与 T3_ASVOL 的互补性（规格书 4.3.6；基准成本档；每格：各重复的中位数 [min, max]）",
        f"「规则亏损日平均收益」= T3_ASVOL 日收益 < 0 的 {rule['n_rule_losing_days']} 天里 AI 的平均日收益（正 = 在规则亏钱的日子里赚钱）；"
        f"「{data['thresholds']['focus_month']} 收益」= 该自然月的 Π(1 + 日收益) − 1；「规则最大回撤期收益」= {dd[0]} ~ {dd[1]}（{rule['dd_window_n_days']} 天）"
        "的 Π(1 + 日收益) − 1。T3_ASVOL 的日收益取自本地逐日净值，已与入库汇总交叉核对。",
        ["代号", "与 T3_ASVOL 的日收益相关系数", "规则亏损日平均收益", f"{data['thresholds']['focus_month']} 收益", f"规则最大回撤期收益（{dd[0]} ~ {dd[1]}）"],
        rows,
    ))
    labels = {"ensemble": "集成组 ", "seed": "种子 "}
    rows = [
        [f"`{code}`", labels[comp["units"][code]] + str(seed), fmt(row["correlation"], 3), pct(row["rule_losing_mean_return"]), pct(row["focus_month_return"]),
         pct(row["dd_window_return"])]
        for code in codes for seed, row in comp["seeds"][code].items()
    ]
    sections.append((
        "与 T3_ASVOL 的互补性：逐种子 / 逐集成组",
        "A1 / A3 的重复是集成组（g1 / g2 / g3），其余是单模型种子。「规则亏损日平均收益」为正 = 在规则亏钱的日子里赚钱；"
        "「规则最大回撤期收益」为正 = 在规则自己最深的一段回撤里没有跟着亏。",
        ["代号", "重复", "与 T3_ASVOL 的日收益相关系数", "规则亏损日平均收益", f"{data['thresholds']['focus_month']} 收益", "规则最大回撤期收益"],
        rows,
    ))
    metrics, worst = data["rules"][anchor]["metrics"], data["rules"][anchor]["worst_month"]
    best = max(codes, key=lambda code: _median(data["runs"][code], BASE_TAG, "metrics", "sharpe") or -math.inf)
    sections.append((
        "三个问题分开回答（规格书 4.1）：(1) AI 有效基线 (2) 能否替代纯规则线 (3) 组合层 Gate 3",
        f"(1) 见「AI 有效基线 7 项」与逐组结论；(2) 双分支对照铁律要求 AI 分支在同一成本档、同一窗口、可比风险下**显著**领先纯规则分支才算胜出，"
        f"否则以纯规则分支为准——T3_ASVOL 同窗同成本的净夏普 {fmt(metrics['sharpe'], 2)}、年化 {pct(metrics['ann_return'])}、日线最大回撤 "
        f"{pct(metrics['max_drawdown'])}、最差自然月 {worst['month']}（{pct(worst['return'])}），六场里基准档中位净夏普最高的是 `{best}`"
        f"（{fmt(_median(data['runs'][best], BASE_TAG, 'metrics', 'sharpe'), 2)}），下表只陈述事实，是否「显著」由研发团队裁定；"
        "(3) 组合层 Gate 3（3 年 0.08% 净夏普 ≥ 1.5 且日线 MDD ≤ 20%）是对统一账户组合的验收口径，本报告的任何一格都不构成它的通过或不通过。",
        ["代号", "AI 基准档中位净夏普", "AI 基准档中位年化波动", "T3_ASVOL 净夏普", "T3_ASVOL 年化波动", "净夏普差（AI − T3_ASVOL）"],
        [
            [f"`{code}`", fmt(_median(data["runs"][code], BASE_TAG, "metrics", "sharpe"), 2), _cell(data["runs"][code], BASE_TAG, "metrics", "ann_vol", pct),
             fmt(metrics["sharpe"], 2), pct(metrics["ann_vol"]),
             _signed(_gap(_median(data["runs"][code], BASE_TAG, "metrics", "sharpe"), metrics["sharpe"]), _two)]
            for code in codes
        ],
    ))
    blend, blend_cfg = comp["blend"], data["thresholds"]["blend"]
    if not blend:
        sections.append((
            "50/50 事前等波动拼合诊断（只读）",
            "没有一组通过「AI 有效基线」，按规格书 4.3.6 不给出拼合诊断；真实共享保证金的统一账户四支柱回放留待后续独立阶段。", ["项目"], [[DASH]],
        ))
        return sections
    sections.append((
        "50/50 事前等波动拼合诊断（只读；仅对通过「AI 有效基线」的组给出）",
        f"**这不是真实统一账户账本**，只作后续统一账户联合回放的立项依据：两条腿各自的基准档账本按日净值拼接，第 d 天的权重只用截至 d − 1 的最近 "
        f"{blend_cfg['lookback']} 个已闭合日的已实现波动按 1 / σ 归一（不足 {blend_cfg['min_days']} 天或某条腿波动近零时按资金 50 / 50），"
        "不计两层之间的调仓成本，也不考虑保证金共用与腿间风控联动。",
        ["组（中位重复）", "AI 净夏普", "T3_ASVOL 净夏普", "拼合净夏普", "拼合净年化", "拼合年化波动", "拼合日线最大回撤", "日收益相关系数",
         "AI 腿平均权重（最小 ~ 最大）"],
        [
            [
                f"`{item['code']}`（重复 {item['seed']}）", fmt(item["ai"]["sharpe"], 2), fmt(item["rule"]["sharpe"], 2),
                fmt(item["blend"]["sharpe"], 2), pct(item["blend"]["ann_return"]), pct(item["blend"]["ann_vol"]), pct(item["blend"]["max_drawdown"]),
                fmt(comp["groups"][item["code"]]["correlation"]["median"], 3),
                f"{pct(item['weight_ai_mean'], 1)}（{pct(item['weight_ai_min'], 1)} ~ {pct(item['weight_ai_max'], 1)}）",
            ]
            for item in blend
        ],
    ))
    return sections


def _p11_verdict_sections(data: dict[str, Any]) -> list[Block]:
    codes, baseline, valid = data["codes"], data["baseline"], data["thresholds"]["valid_baseline"]
    rows = []
    for code in codes:
        item = baseline["models"][code]
        v, c = item["values"], item["checks"]
        phases = [value for value in v["phase_medians"] if not _blank(value)]
        verdict = "**成立**" if item["passed"] else "不成立"
        if not item["passed"] and item["passed_on_seed_medians"]:
            verdict += "（波动与杠杆若按重复中位数判定则成立）"
        rows.append(
            [f"`{code}`",
             f"{fmt(v['median_sharpe_base'], 2)}（{_mark(c['median_sharpe_base'])}）",
             f"{v['n_seeds_positive']} / {v['n_seeds']}（{_mark(c['two_thirds_seeds_positive_base'])}）",
             f"{fmt(v['median_sharpe_stress'], 2)}（{_mark(c['median_sharpe_stress_positive'])}）",
             f"{pct(v['median_daily_mdd_stress'])}（{_mark(c['median_daily_mdd_stress'])}）",
             f"{fmt(min(phases), 2) if phases else DASH}（{_mark(c['all_six_phases_positive'])}）",
             f"{pct(v['ann_vol']['median'])} / {pct(v['ann_vol']['max']) if not _blank(v['ann_vol']['max']) else DASH}"
             f"（{_mark(c['ann_vol_within_ceiling_every_seed'])}）",
             f"{fmt(v['max_mtm_leverage']['median'], 2)}x / {fmt(v['max_mtm_leverage']['max'], 2)}x"
             f"（{_mark(c['mtm_leverage_within_ceiling_every_seed'])}）", verdict]
        )
    passed, n = baseline["passed"], baseline["n_passed"]
    sections: list[Block] = [(
        "AI 有效基线 7 项（规格书 4.1；逐项用未四舍五入的入库数值判定）",
        f"门槛：0.08% 中位净夏普 ≥ {valid['sharpe_floor']:.2f} 且至少 2/3 重复为正；0.10% 中位净夏普 > 0 且日线最大回撤不深于 {valid['mdd_ceiling']:.0%}；"
        f"6 相位全部为正；年化波动 ≤ {valid['vol_ceiling']:.0%}、盯市名义杠杆最高 ≤ {valid['leverage_ceiling']:.2f}x。年化波动与盯市杠杆两格写的是"
        f"「中位数 / 重复里的最大值」，按最大值（每一个重复）判定；A1 / A3 按规格书以 3 组集成作等价口径（重复 = 集成组）。"
        f"**总体：{'成立' if passed else '不成立'}（{n} / {len(codes)} 组达成全部 7 项{'：' + '、'.join(f'`{code}`' for code in passed) if passed else ''}）**",
        ["代号", "0.08% 中位净夏普", "为正的重复（0.08%）", "0.10% 中位净夏普", "0.10% 日线最大回撤", "6 相位中位净夏普的最小值",
         "年化波动：中位 / 最大", "盯市名义杠杆最高：中位 / 最大", "判定"], rows,
    )]
    conclusions, ci = data["conclusions"], data["sharpe_ci"]
    rows = []
    for code in codes:
        item, interval = conclusions[code], ci[code]
        rows.append(
            [f"`{code}`", f"**{item['verdict']}**", item["reason"],
             "、".join(BASELINE_CHECK_LABELS[key] for key in item["failed_checks"]) if item["failed_checks"] else DASH,
             f"{fmt(interval['point'], 2)} {_interval_text(interval)}", fmt(item["phase_mean"], 2) if not _blank(item["phase_mean"]) else DASH,
             "是（3 组集成，类比评价）" if item["analogy"] else "否（3 个单模型种子）"]
        )
    sections.append((
        "逐组结论：继续 / 证据不足 / 停止（任务书第 3 节第 4 问；映射规则见口径说明）",
        "「继续」只表示值得进入前向验证，不等于通过验收；历史对照窗已被反复检视，任何一组都没有未见样本外的证据。最右两列用来对照 6 相位的"
        "均值（只读诊断 #3）：单一 00:00 相位的抽签噪声可能遮蔽集成、过滤或扩容的真实方向。",
        ["代号", "结论", "依据", "未达成的基线项", "0.08% 档跨重复中位净夏普与 90% 区块重采样区间", "6 相位中位净夏普均值", "是否类比评价（集成组）"],
        rows,
    ))
    return sections


# --------------------------------------------------------------------------------------
# 口径说明与报告组装
# --------------------------------------------------------------------------------------
def _p11_notes(data: dict[str, Any]) -> list[str]:
    """口径说明（工程侧确定，请研发团队确认）：能从入库数据核实的数字（A0 核对、共同活跃期起点）都从数据里取。"""
    check, active = data["a0_check"], data["active"]
    return [
        f"`A0` 是 `R_B2` 的复刻核对：同一份样本外预测、同一套映射，只是换了配置与 run_id 重新出账；入库前逐种子、逐成本档与已入库的 "
        f"`R_B2` 核对（{check['n_cells']} 格指标，最大偏差 {'0' if not check['max_abs_diff'] else format(check['max_abs_diff'], '.1e')}），所以 `A0` 充当 2×2 的基线。"
        "`A1` / `A3` 的重复单元是 "
        "3 个集成组（g1 / g2 / g3），与单模型种子是分栏的**类比评价**：3 组集成仍共享同一段行情，离散度下降只反映对训练随机性更稳。",
        f"配对检验的区间：两侧各重复单元的该档日收益对齐到共同交易日期，共用同一组 {BLOCK_DAYS} 天循环区块（B = {BOOT_B}，种子 {BOOT_SEED}），"
        "每次重采样先对每条序列重算净夏普，再取「左侧重复的中位数 − 右侧重复的中位数」，90% 区间取重采样分布的 5% / 95% 分位；点估计是"
        "两边各自跨重复中位净夏普之差。「左侧更好的重复」按位置配对：集成组 g1 / g2 / g3 对应种子 42 / 1024 / 2026，其余按同号种子。",
        "逐组「继续 / 证据不足 / 停止」是工程侧的机械映射（规格书只对资金费过滤给了点名的停止条件，其余由任务书第 3 节第 4 问要求逐组给出），"
        "依次判定：先判 `A2` 的资金费过滤——同号种子的账本对账「省资金费但净利下降」或「支出没有下降」→ 停止（规格书 4.3.3「直接判定停止该"
        "过滤规则」，先于基线判定：过滤这一问已有否定的答案，`A2` 自身指标达标不改变它），全期触发 0 次 → 证据不足（无有效检验，不得事后"
        "下调阈值重跑）；其余各组 7 项 AI 有效基线全部达成 → 继续（只表示值得进入前向验证，不等于验收）；0.08% 档跨重复中位净夏普的 90% "
        "区块重采样区间整体小于 0 → 停止；只有 `A3` 相对 `A1` 与 `A2` 都显著改善、而 `A1` / `A2` 各自相对 `A0` 都不显著 → 证据不足"
        "（记为待验证的交互）；其余 → 证据不足，并列出未达成的基线项。`A3` 是集成组，不做同号对账，只在 7 项与区间上判定。"
        "这套映射不构成验收口径，请研发团队确认或改写。",
        "`A2` 的「少付的资金费是否覆盖了放弃的价格收益」等价于同号种子、基准档的净损益变化是否不为负（Σ价格损益 + Σ资金费收支 − Σ费用 + "
        "期末浮动）；「过滤专项对账」另算每条被拦截指令的反事实 24 小时损益（窗口内第一根有效 K 线的开盘价建仓、持有 24 小时后在开盘价了结，"
        "含手续费一进一出两笔与真实结算的资金费），逐笔先在每个重复单元内部加总、再取中位数。回看窗口（决策时点之前 24h，不含该时点）里有任一"
        "小时槽缺失时沿用原决策并单独计数（`n_missing_fallback` / `n_missing_would_block`），比规格书「某结算小时缺失」更保守。",
        f"共同活跃期（规格书 4.3.5）从 {active['start']} 起：四个原树模型（`M_B2` / `M_B3` / `R_B2` / `R_B3`）全部种子里最晚的首个非零日收益日子是 "
        f"{active['latest_tree_first_trade']}"
        + ("，与规格书点名的起点一致。" if active["start_matches"] else "，**与规格书点名的起点不一致（如实列出；起点仍按规格书锁定，请研发团队确认）**。")
        + "各重复的基准档日收益截取到该区间后重算（净值从 1 起算，保留其后的空仓日），只是诊断，不改变任何正式统计的起点，也不进入任何裁决。",
        "只读附录的两张表严格分开：表 1「删日重算」只是在日收益序列上做算术（其后各天的仓位、权益路径与波动缩放都没有变）；表 2「完整重放」"
        "是窗口内每个决策点强制空仓后的完整重放（其后的仓位、权益路径与波动缩放随重放自然演变），窗口只来自各场运行时的诊断命令行"
        "（`--flat-window-replay`），不写在任何配置或策略规则里，严禁写成交易或训练的过滤条件。`R_N2` 是阶段十的入库运行，其重放取自本地"
        "的只读诊断产物（不入库，产物里的正式账本已与入库汇总逐项核对）。",
        f"只读诊断 #2 的决策时点 = 每天 00:00 UTC（与主回测相同）；去均值用引擎的同一个函数，分界是锁定配置的开仓 / 反手门槛 "
        f"±{data['thresholds']['entry_thresh']:.4%}（入库配置快照逐场核对）。信号占比、日均持仓与名义杠杆都取自本地的样本外预测与基准档账本，"
        "读之前先用它们复算入库的 RankIC 与最大盯市杠杆（对不上直接报错）；本地明细缺失的组记 -，不另行补跑。",
        "只读诊断 #1 的归属档位 = 建仓所在决策时点之前 24h（不含该时点）该合约已结算资金费率之和 × 段方向；各分量在同一个种子内可加，"
        "表里的中位数跨种子取、未必可加。`R_N3` 的配对保留标准里，年化波动与盯市名义杠杆是风控目标、按每一个种子判定（取最大值）；"
        "`R_N2` 是阶段十的入库运行，当时没有记录训练损失，训练遥测表里记 -。",
        "与 `T3_ASVOL` 的互补性：`T3_ASVOL` 的日收益取自本地逐日净值（不入库的明细，已与入库汇总的天数、期末净值交叉核对），AI 各组用基准档"
        "日收益；缺这份明细时本节各格记 -，其余各节不受影响。50/50 事前等波动拼合只对通过「AI 有效基线」的组给出，且**不是真实统一账户账本**"
        "（不计两层之间的调仓成本，也不考虑保证金共用与腿间风控联动），只作后续统一账户联合回放的立项依据。",
        "双分支对照铁律要求 AI 分支在同一成本档、同一窗口、可比风险下显著领先纯规则分支才算胜出，否则以纯规则分支为准；本报告里与 "
        "`T3_ASVOL` 的对照只陈述事实，是否「显著」由研发团队裁定。组合层 Gate 3 是对统一账户组合的验收口径，本报告的任何一格都不构成它的"
        "通过或不通过。",
    ]


def _p11_note_section(data: dict[str, Any]) -> Block:
    notes = _p11_notes(data)
    return ("口径说明（工程侧确定，请研发团队确认）", "", ["#", "说明"], [[str(k + 1), text] for k, text in enumerate(notes)])


_NEGATIVE_ZERO = re.compile(r"(?<![\d.\-])-0\.00(?!\d)")  # 定宽文本里的「-0.00」：数值上是 -0.00x 的极小负数，展示时写成 0.00（JSON 里仍记原值）


def p11_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = (
        _p11_main_sections(data) + _p11_verdict_sections(data) + _p11_attribution_sections(data) + _p11_n3_sections(data)
        + _p11_signal_sections(data) + _p11_shock_sections(data) + _p11_active_sections(data) + _p11_context_sections(data)
        + [_p11_note_section(data)]
    )
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return _NEGATIVE_ZERO.sub("0.00", "\n".join(lines))



# --------------------------------------------------------------------------------------
# 阶段十三-A：独立 AI 线特征、币池与风控升级的横向对比（docs/PHASE13A_AI_UPGRADE_SPEC.md 第 4 ~ 5 节）
# --------------------------------------------------------------------------------------
P13_OUT_DIR = "reports/indep_ai/phase13a_ai_upgrade"
P13_RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)：对照组 + 三个候选（规格书 3）
    ("P13_BASE", "p13a_base"), ("P13_F1", "p13a_f1_pool_guard"), ("P13_F2", "p13a_f2_rich_features"), ("P13_F3", "p13a_f3_rank_blend"),
)
P13_BASE, P13_CANDIDATES = "P13_BASE", ("P13_F1", "P13_F2", "P13_F3")
P13_DEV_START, P13_DEV_END = "2021-03-01", "2026-05-31"  # 21 折开发验证窗（AGENTS.md 第 6.1 节；右端之外是封存盲测集）
P13_ERAS: tuple[tuple[str, str, str], ...] = (  # (名称, 起, 止)：规格书 4.2 的三段时代（日收益按日期闭区间切）
    ("2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX）", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11（低波动震荡筑底）", "2022-12-01", "2023-11-30"),
    ("2023-12 ~ 2026-05（近期多轮切换周期）", "2023-12-01", "2026-05-31"),
)
P13_CRASHES: tuple[tuple[str, str, str], ...] = (("519", "2021-05-12", "2021-05-25"), ("LUNA", "2022-05-07", "2022-05-18"), ("FTX", "2022-11-06", "2022-11-16"))
P13_TREND_WINDOWS: tuple[tuple[str, str, str], ...] = (("2021-03 ~ 2021-12", "2021-03-01", "2021-12-31"), ("2022-01 ~ 2022-10", "2022-01-01", "2022-10-31"))
P13_TREND_WHOLE = ("2021-03 ~ 2022-10（整个子区间，只描述）", "2021-03-01", "2022-10-31")  # 任务书停止条件的字面区间：只描述，不参与 consistent
P13_PROMOTION: dict[str, float] = {"sharpe_gain": 0.15, "luna_loss_cut": 0.40, "turnover_ratio": 1.15, "abs_corr": 0.20}  # 规格书 5
P13_CRASH_GUARD: dict[str, float] = {"drop_24h": -0.25, "drawdown_72h": -0.35, "depeg": 0.03}  # 规格书 3 实验 1 锁定的三道阈值
P13_TRAIN_POOL: dict[str, Any] = {"top_n": 50, "min_adv_usd": 20_000_000.0, "trade_top_n": 20, "trade_min_adv_usd": 50_000_000.0}
P13_FEATURE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (  # 20 维扩展特征的四个维度组（规格书 3 实验 2）
    ("BTC 相对", ds.BTC_REL_FEATURES), ("横截面排名", ds.CS_RANK_FEATURES), ("期现基差", ds.BASIS_FEATURES), ("5m 微结构", ds.MICRO_FEATURES),
)
P13_RULE_ANCHOR, P13_RULE_RUN = P11_RULE_ANCHOR, P11_RULE_RUN  # 规则参照：现役最优纯规则 T3_ASVOL 的本地逐日净值（入库运行从 2023-12-01 起）
P13_RULE_SEGMENT = "与 T3_ASVOL 的重叠窗"  # 相关性只算得到这一段：开发验证窗的前半段没有任何已入库的 T3_ASVOL 逐日净值，本模块也不读联合层产物
P13_BLIND_AI = ("B_A3", "p12b_blind_b_a3")  # P13_BASE 趋势核对的参照：同一套 A3 配置在盲测窗上的账本
P13_N_FOLDS = 21
P13_AUX_DIR = "outputs/p13a_dev_panels/aux_panel"  # 开发面板的扩展面板（本地明细；横向对比只读它来说明 5m 微结构列的覆盖）
P13_AUX_COLUMNS: tuple[tuple[str, str], ...] = (  # (扩展面板列, 用到它的扩展特征)：覆盖率只用来说明缺失从哪里来，不进入任何判定
    ("m5_oi_close", "oi_chg_4h / oi_chg_24h / oi_5m_max_drop_24h"),
    ("m5_taker_ratio_q90_q10", "taker_5m_tail_imb_24h"),
    ("m5_top_ls_pos_close", "ls_top_pos_chg_24h"),
    ("m5_global_ls_acc_close", "ls_smart_retail_div_24h"),
)
P13_AUX_SPARSE = 0.50  # 一段时代里某列的非空占比低于它，就在报告里点名这一列「覆盖不足一半」
P13_FLAT_FILES = ("ledger_base_{seed}.csv", "fills_base_{seed}.csv", "predictions_{seed}.parquet")  # outputs/<run_id>/ 下的基准档本地明细
P13_EARLY_STOP_ROUNDS = 10  # 「全体成员的最佳提升轮都不超过它」的折记作早停折（只描述）


def load_p13_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场阶段十三-A 运行的入库汇总：:func:`load_p11_run` 的全部内容，外加升级开关登记、特征重要性、逐组逐档的防线计数、
    RankIC / ICIR、年化换手与手续费。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    run = load_p11_run(code, run_id, root)
    seeds, order = [str(seed) for seed in summary["seeds"]], [str(tag) for tag in summary["cost"]["order"]]
    levels = {seed: summary["runs"][seed]["levels"] for seed in seeds}
    run.update(
        upgrade=summary.get("upgrade"), feature_importance=summary.get("feature_importance"), inventory=summary.get("inventory"),
        seed_crash={seed: {tag: levels[seed][tag].get("crash_guard") for tag in order} for seed in seeds},
        seed_ic={seed: summary["runs"][seed]["diagnostics"]["global"]["rank_ic"] for seed in seeds},
        seed_turnover_annual={seed: {tag: 12.0 * float(levels[seed][tag]["turnover"]["monthly_one_way_turnover"]) for tag in order} for seed in seeds},
        seed_fees={seed: {tag: levels[seed][tag]["pnl"].get("sum_fees") for tag in order} for seed in seeds},
        member_best_epoch={
            str(member): [{"fold": fold.get("fold"), "best_epoch": fold.get("best_epoch")} for fold in folds]
            for seed in seeds for member, folds in (summary["runs"][seed]["training"].get("members") or {}).items()
        },
        fold_windows=[(str(fold.get("test_start")), str(fold.get("test_end"))) for fold in summary.get("folds") or []],
    )
    return run


def check_p13_runs(models: dict[str, dict[str, Any]], root_path: Path) -> dict[str, Any]:
    """四场的受控实验自洽核对（阶段、窗口、映射、集成分组、开关登记、封存声明）；任何一项对不上直接报错。"""
    expected = {
        "P13_BASE": (False, False, False, False), "P13_F1": (True, True, False, False),
        "P13_F2": (True, True, True, False), "P13_F3": (True, True, True, True),
    }  # (训练池解耦, 崩盘防线, 扩展特征, 双树集成)
    windows = {(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_folds"]) for run in models.values()}
    if len(windows) != 1 or len(models) != len(P13_RUNS) or list(models) != [code for code, _ in P13_RUNS]:
        raise ValueError("阶段十三-A 四场的样本外窗口 / 折数不一致，或场次与登记不符，不能同台对比")
    window = next(iter(models.values()))["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], window["n_folds"]) != (P13_DEV_START, P13_DEV_END, P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    mappings = {json.dumps(run["mapping"], sort_keys=True) for run in models.values()}
    if len(mappings) != 1 or None in mappings:
        raise ValueError("四场的交易映射开关不一致（或缺少 mapping 段），不是同一套映射下的受控实验")
    thresholds: set[tuple[Any, Any]] = set()  # (开仓 / 反手门槛, 维持门槛)：四场必须相同
    for code, (pool, guard, extended, blend) in expected.items():
        run, upgrade = models[code], models[code]["upgrade"]
        if run["stage"] != STAGE_P13 or upgrade is None:
            raise ValueError(f"{code} 没有登记为阶段十三-A 的运行")
        on = (upgrade["train_pool"] is not None, upgrade["crash_guard"] is not None, upgrade["extended_features"] is not None, upgrade["blend"] is not None)
        if on != (pool, guard, extended, blend):
            raise ValueError(f"{code} 的开关与登记不符（训练池 / 防线 / 扩展特征 / 双树集成 = {on}，应为 {(pool, guard, extended, blend)}）")
        if pool and upgrade["train_pool"] != P13_TRAIN_POOL:
            raise ValueError(f"{code} 的训练池登记 {upgrade['train_pool']} 不是规格书锁定的 {P13_TRAIN_POOL}")
        if guard and {key: upgrade["crash_guard"][key] for key in P13_CRASH_GUARD} != P13_CRASH_GUARD:
            raise ValueError(f"{code} 的崩盘防线阈值不是规格书锁定的 {P13_CRASH_GUARD}")
        if extended and upgrade["extended_features"]["cs_rank_pool"] != "train":
            raise ValueError(f"{code} 的横截面排名参照池 {upgrade['extended_features']['cs_rank_pool']} 不是登记的 train")
        if extended and run["feature_importance"] is None:
            raise ValueError(f"{code} 没有特征重要性（规格书 4.5 要求 P13_F2 / P13_F3 跨折平均 gain 占比）")
        if [tuple(group["seeds"]) for group in run["ensemble"]["groups"]] != list(P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与规格书锁定的三组不符")
        if (run["funding_filter_block"] or {}).get("cap") != P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值不是沿用的 {P11_FUNDING_CAP}")
        snapshot = yaml.safe_load((root_path / AI_DIR / run["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        if str(snapshot["data"].get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snapshot["data"].get("end", ""))[:10] != P13_DEV_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if snapshot["data"].get("panel_dir") != "outputs/p13a_dev_panels/panel":
            raise ValueError(f"{run['run_id']} 的面板目录 {snapshot['data'].get('panel_dir')!r} 不是 data_ext 导出的开发验证面板")
        thresholds.add((snapshot.get("trading", {}).get("entry_thresh"), snapshot.get("trading", {}).get("exit_thresh")))
    if len(thresholds) != 1:
        raise ValueError(f"四场的开仓 / 维持门槛不一致：{sorted(thresholds, key=repr)}")
    kinds = {code: models[code]["kind"] for code in models}
    if kinds["P13_BASE"] != kinds["P13_F1"] or kinds["P13_F1"] != kinds["P13_F2"] or models["P13_BASE"]["params"] != models["P13_F2"]["params"]:
        raise ValueError("P13_BASE / P13_F1 / P13_F2 的模型不是同一个（规格书：前两组只改币池与防线、第三组只加特征）")
    entry, exit_ = next(iter(thresholds))
    return {"window": dict(window), "kinds": kinds, "thresholds": {"entry_thresh": entry, "exit_thresh": exit_}}


def load_aux_coverage(root: Path) -> dict[str, dict[str, Any]] | None:
    """本地扩展面板里 5m 微结构各列在每段时代内的非空占比（只读 ``outputs/p13a_dev_panels/aux_panel``；面板不在时返回 None）。

    占比按面板全部 (合约, 小时) 行计算（不看币池与决策时钟），只用来说明缺失从哪里来，不进入任何判定；时代按 :data:`P13_ERAS`
    的日期闭区间切，三段之外的行不计。
    """
    folder = root / P13_AUX_DIR
    if not folder.exists():
        return None
    frame = pl.scan_parquet(str(folder / "**" / "*.parquet")).select("timestamp", *(name for name, _ in P13_AUX_COLUMNS)).collect()
    if frame.height == 0 or frame["timestamp"].null_count():
        raise ValueError("扩展面板为空或时间戳有空值，不能统计覆盖率")
    day = frame["timestamp"].dt.date().cast(pl.Utf8)
    bounds = [(day >= start) & (day <= end) for _, start, end in P13_ERAS]
    out: dict[str, dict[str, Any]] = {}
    for (name, _, _), inside in zip(P13_ERAS, bounds, strict=True):
        part = frame.filter(inside)
        out[name] = {
            "n_rows": int(part.height),
            **{column: (float(part[column].is_not_null().mean()) if part.height else None) for column, _ in P13_AUX_COLUMNS},
        }
    return out


def _next_month(month: str) -> str:
    year, number = int(month[:4]), int(month[5:7])
    return f"{year + number // 12}-{number % 12 + 1:02d}"


def _month_ranges(months: list[str]) -> str:
    """把连续的月份（``YYYY-MM``）压成区间：``["2023-07", "2023-08", "2023-11"]`` → ``2023-07 ~ 2023-08、2023-11``；空列表记 -。"""
    spans: list[list[str]] = []
    for month in sorted(set(months)):
        if spans and _next_month(spans[-1][1]) == month:
            spans[-1][1] = month
        else:
            spans.append([month, month])
    return DASH if not spans else "、".join(f"{first} ~ {last}" if first != last else first for first, last in spans)


def load_flat_facts(
    root: Path, model: dict[str, Any], entry_thresh: float, *, signal_mode: str = "cs_demean",
) -> dict[str, Any] | None:
    """一场运行基准档的空仓与早停事实（只读本地明细与入库汇总里的逐折登记；只描述，不进入任何判定；明细缺失返回 None）。

    * 空仓小时占比：``outputs/<run_id>/ledger_base_<seed>.csv`` 里多头与空头持仓数都为 0 的小时；
    * 没有成交的月份：样本外窗内（按账本时间戳的年月枚举）该月一次成交都没有的月份，分「任一集成组」与「全部集成组」；
    * 预测整折低于开仓门槛的测试窗：``predictions_<seed>.parquet`` 里单时点去均值后的预测在该折内的最大绝对值 < ``entry_thresh``
      （任一集成组）；``signal_mode="cs_zscore"``（阶段十三-A2）时信号换成同一决策时点内的截面 Z-score（ddof=1）；
    * 早停折：全体成员的最佳提升轮都不超过 :data:`P13_EARLY_STOP_ROUNDS` 的测试窗。
    """
    if signal_mode not in ("cs_demean", "cs_zscore"):
        raise ValueError(f"load_flat_facts 只认识 cs_demean / cs_zscore 两种信号，收到 {signal_mode!r}")
    folder = root / DETAILS_DIR / model["run_id"]
    if not all((folder / pattern.format(seed=seed)).exists() for seed in model["seeds"] for pattern in P13_FLAT_FILES):
        return None
    per_seed: dict[str, Any] = {}
    for seed in model["seeds"]:
        ledger = pl.read_csv(folder / f"ledger_base_{seed}.csv", columns=["timestamp", "n_long", "n_short"])
        fills = pl.read_csv(folder / f"fills_base_{seed}.csv", columns=["time"])
        months = sorted(set(ledger["timestamp"].str.slice(0, 7).to_list()))
        have = set(fills["time"].str.slice(0, 7).to_list())
        per_seed[seed] = {
            "flat_hour_share": float(ledger.filter((pl.col("n_long") == 0) & (pl.col("n_short") == 0)).height) / ledger.height,
            "no_fill_months": [month for month in months if month not in have],
        }
    shares = [block["flat_hour_share"] for block in per_seed.values()]
    windows = model["fold_windows"]

    def text(k: int) -> str:
        return f"{windows[k][0][:7]} ~ {windows[k][1][:7]}" if k < len(windows) else f"折 {k}"

    below: set[int] = set()
    if entry_thresh is not None:
        for seed in model["seeds"]:
            demeaned = pl.col("y_hat") - pl.col("y_hat").mean().over("timestamp")
            signal = demeaned if signal_mode == "cs_demean" else demeaned / pl.col("y_hat").std(ddof=1).over("timestamp")
            frame = pl.read_parquet(folder / f"predictions_{seed}.parquet", columns=["timestamp", "fold", "y_hat"]).with_columns(signal.abs().alias("score"))
            below.update(int(fold) for fold in frame.group_by("fold").agg(pl.col("score").max()).filter(pl.col("score") < entry_thresh)["fold"].to_list())
    epochs: dict[int, int] = {}
    for folds in model["member_best_epoch"].values():
        for fold in folds:
            if fold["best_epoch"] is not None:
                epochs[int(fold["fold"])] = max(epochs.get(int(fold["fold"]), 0), int(fold["best_epoch"]))
    lists = [set(block["no_fill_months"]) for block in per_seed.values()]
    return {
        "seeds": per_seed, "entry_thresh": entry_thresh,
        "flat_hour_share": {"median": float(np.median(shares)), "min": float(min(shares)), "max": float(max(shares))},
        "no_fill_months_any": sorted(set().union(*lists)), "no_fill_months_all": sorted(set.intersection(*lists)),
        "below_entry_folds": [text(k) for k in sorted(below)],
        "early_stop_folds": [text(k) for k in sorted(epochs) if epochs[k] <= P13_EARLY_STOP_ROUNDS],
    }


def _slice_stats(dates: list[str], returns: list[float] | np.ndarray, start: str, end: str) -> dict[str, Any]:
    """一段闭区间 ``[start, end]`` 上的日收益统计：天数、复利净收益、年化夏普、区间内日线最大回撤。"""
    values = np.asarray([value for day, value in zip(dates, returns, strict=True) if start <= day <= end], dtype=float)
    if not values.size:
        return {"n_days": 0, "total_return": None, "sharpe": None, "max_drawdown": None}
    nav = np.concatenate(([1.0], np.cumprod(1.0 + values)))
    return {
        "n_days": int(values.size), "total_return": float(nav[-1] - 1.0), "sharpe": float(bt.sharpe_of(values)) if values.size >= 2 else None,
        "max_drawdown": float(np.min(nav / np.maximum.accumulate(nav) - 1.0)),
    }


def _across_groups(per_group: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    """跨集成组的中位数 [min, max]；任何一组缺失即 None。"""
    values = [per_group[group][key] for group in sorted(per_group)]
    if not values or any(value is None for value in values):
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}


def p13_slices(model: dict[str, Any], windows: tuple[tuple[str, str, str], ...], tag: str = BASE_TAG) -> dict[str, dict[str, Any]]:
    """一场运行在若干日期窗口上的逐组统计（基准档日收益）与跨组中位数 [min, max]。"""
    out: dict[str, dict[str, Any]] = {}
    for name, start, end in windows:
        per_group = {group: _slice_stats(*model["series"][tag][group], start, end) for group in model["seeds"]}
        out[name] = {
            **{key: _across_groups(per_group, key) for key in ("total_return", "sharpe", "max_drawdown")},
            "n_days": per_group[model["seeds"][0]]["n_days"], "groups": per_group,
        }
    return out


def _aligned_rho(left: tuple[list[str], list[float]], right: tuple[list[str], list[float]]) -> tuple[float | None, int, list[str]]:
    """两组日收益在共同日期上的皮尔逊相关系数、共同天数与共同日期（不足 3 天或任一侧方差为 0 时系数记 None）。"""
    table = {day: value for day, value in zip(*left, strict=True)}
    pairs = [(day, table[day], value) for day, value in zip(*right, strict=True) if day in table]
    if len(pairs) < 3:
        return None, len(pairs), [day for day, _, _ in pairs]
    a, b = (np.asarray([pair[k] for pair in pairs], dtype=float) for k in (1, 2))
    if a.std() == 0.0 or b.std() == 0.0:
        return None, len(pairs), [day for day, _, _ in pairs]
    return float(np.corrcoef(a, b)[0, 1]), len(pairs), [day for day, _, _ in pairs]


def p13_correlation(models: dict[str, dict[str, Any]], rules: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """各实验与纯规则 ``T3_ASVOL`` 的日收益相关系数：只在 :data:`P13_RULE_SEGMENT` 这一段重叠窗上算——现役最优纯规则的入库运行从 2023-12-01 起，
    开发验证窗的前半段没有任何已入库的 ``T3_ASVOL`` 逐日净值（同一套规则在早期历史盲测窗上的单跑是联合层产物，独立 AI 线的隔离锁不允许本模块
    读它）；每格给逐集成组的 ρ、跨组中位数与 max abs。``rules`` 缺本地逐日净值时整段记 None。"""
    out: dict[str, Any] = {"segments": {}}
    for name, series in rules.items():
        if series is None:
            out["segments"][name] = None
            continue
        per_code = {}
        for code, model in models.items():
            per_group = {group: _aligned_rho(model["daily"][group], (series["dates"], series["returns"])) for group in model["seeds"]}
            rhos = [value for value, _, _ in per_group.values() if value is not None]
            per_code[code] = {
                "groups": {group: value for group, (value, _, _) in per_group.items()}, "n_days": max(len(days) for _, _, days in per_group.values()),
                "window": [per_group[model["seeds"][0]][2][0], per_group[model["seeds"][0]][2][-1]] if per_group[model["seeds"][0]][2] else [],
                "median": float(np.median(rhos)) if rhos else None, "max_abs": float(max(abs(value) for value in rhos)) if rhos else None,
            }
        out["segments"][name] = per_code
    worst = {
        code: max(
            (abs(block[code]["median"]) for block in out["segments"].values() if block and block[code]["median"] is not None), default=None
        )
        for code in models
    }
    out["max_abs_median"] = worst
    out["complete"] = all(block is not None for block in out["segments"].values())
    return out


def load_crash_events(root: Path, run: dict[str, Any], tag: str = BASE_TAG) -> dict[str, pl.DataFrame]:
    """各集成组基准档的逐笔崩盘防线事件（本地 ``crash_guard_events_<组>.csv``），行数与入库汇总的基准档计数交叉核对；没有文件的组不在返回里。"""
    out: dict[str, pl.DataFrame] = {}
    for group in run["seeds"]:
        path = root / DETAILS_DIR / run["run_id"] / f"crash_guard_events_{group}.csv"
        counts = run["seed_crash"][group][tag]
        if not path.exists():
            continue
        frame = pl.read_csv(path, try_parse_dates=True)
        if list(frame.columns) != list(bt.CRASH_SCHEMA) or counts is None:
            raise ValueError(f"{path.as_posix()} 的列与崩盘防线事件表的登记不符")
        recorded = counts["n_block_open"] + counts["n_degrade_reverse"] + counts["n_cancel_pending"]
        if frame.height != recorded:
            raise ValueError(f"{path.as_posix()} 有 {frame.height} 行，与入库汇总基准档的 {recorded} 条事件对不上")
        out[group] = frame
    return out


def p13_crash_blocks(events: dict[str, pl.DataFrame], start: str, end: str) -> dict[str, Any]:
    """一段闭区间 ``[start, end]``（按日期）内各组的防线拦截计数（按动作）与跨组合计。"""
    low = datetime.fromisoformat(start).replace(tzinfo=UTC)
    high = datetime.fromisoformat(end).replace(tzinfo=UTC) + timedelta(days=1)
    actions = (bt.BLOCK_OPEN, bt.DEGRADE_REVERSE, bt.CANCEL_PENDING)
    per_group = {
        group: {action: int(((part["action"] == action) & (part["timestamp"] >= low) & (part["timestamp"] < high)).sum()) for action in actions}
        for group, part in events.items()
    }
    total = {action: sum(block[action] for block in per_group.values()) for action in actions}
    return {"groups": per_group, "total": total, "n_events": sum(total.values())}


def p13_importance(model: dict[str, Any], *, top: int = 15) -> dict[str, Any] | None:
    """一场运行的特征重要性 Top-``top``（规格书 4.5：跨折平均 gain 占比）：按全部子模型合在一起的平均占比排序，另记 20 维扩展特征的合计占比。"""
    block = model["feature_importance"]
    if not block:
        return None
    names, mean = list(block["names"]), list(block["mean"])
    group_of = {name: label for label, members in P13_FEATURE_GROUPS for name in members}
    order = sorted(range(len(names)), key=lambda k: -mean[k])[:top]
    return {
        "top": [
            {"rank": rank + 1, "name": names[i], "group": group_of.get(names[i], "原 28 维"), "mean": mean[i],
             "by_model": {kind: values[i] for kind, values in block["by_model"].items()}}
            for rank, i in enumerate(order)
        ],
        "n_models": block["n_models"], "extended_share": float(sum(mean[i] for i in range(len(names)) if names[i] in group_of)),
        "top_share": float(sum(mean[i] for i in order)), "n_extended_in_top": sum(names[i] in group_of for i in order),
    }


def p13_trend(base: dict[str, Any], blind_ai: dict[str, Any]) -> dict[str, Any]:
    """趋势核对（任务书的停止条件之一）：``P13_BASE`` 与同一套 A3 配置在早期历史盲测窗上的账本 ``B_A3`` 在两个日历段上的净收益是否同号。

    事前写进来的核对就是这两个日历段（``consistent`` 只看它们）；返回值另带整个 ``2021-03 ~ 2022-10`` 子区间的一行（``descriptive``，
    只描述），因为任务书的原文是「在 2021-03 ~ 2022-10 子区间趋势严重背离」。
    """
    windows = [*P13_TREND_WINDOWS, P13_TREND_WHOLE]
    mine, theirs = p13_slices(base, windows), p13_slices(blind_ai, windows)
    rows = []
    for k, (name, _, _) in enumerate(windows):
        left, right = mine[name]["total_return"]["median"], theirs[name]["total_return"]["median"]
        rows.append({
            "window": name, "p13_base": left, "b_a3": right, "n_days": mine[name]["n_days"], "n_days_b_a3": theirs[name]["n_days"],
            "same_sign": (left > 0.0) == (right > 0.0) if left is not None and right is not None else None,
            "sharpe_p13_base": mine[name]["sharpe"]["median"], "sharpe_b_a3": theirs[name]["sharpe"]["median"], "descriptive": k == len(windows) - 1,
        })
    consistent = all(row["same_sign"] for row in rows if not row["descriptive"])
    return {"windows": rows, "consistent": consistent, "divergent": not consistent, "whole_same_sign": rows[-1]["same_sign"],
            "max_identity_error": abs(float(base["levels"][base["base_tag"]].get("max_identity_error") or 0.0))}


def _median_of(values: list[Any]) -> float | None:
    picked = [float(value) for value in values if not _blank(value)]
    return float(np.median(picked)) if picked else None


def p13_promotion(
    models: dict[str, dict[str, Any]], crashes: dict[str, dict[str, Any]], correlation: dict[str, Any], *, gate_1: str = "unknown",
) -> dict[str, Any]:
    """规格书第 5 节的 6 项事前登记晋级标准，逐候选判定；全部满足才提名。只用未四舍五入的数值。"""
    base = models[P13_BASE]

    def sharpe(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]])

    def spread(model: dict[str, Any]) -> float | None:
        values = [model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]]
        return max(values) - min(values) if values and not any(_blank(value) for value in values) else None

    def turnover(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_turnover_annual"][group][BASE_TAG] for group in model["seeds"]])

    base_sharpe, base_spread, base_turnover = sharpe(base), spread(base), turnover(base)
    luna = next(name for name, _, _ in P13_CRASHES if name == "LUNA")
    base_luna = crashes[P13_BASE][luna]["total_return"]["median"]
    out: dict[str, Any] = {"base": {"sharpe": base_sharpe, "spread": base_spread, "turnover": base_turnover, "luna_return": base_luna}, "candidates": {}}
    for code in P13_CANDIDATES:
        model = models[code]
        value, candidate_spread, candidate_turnover = sharpe(model), spread(model), turnover(model)
        candidate_luna = crashes[code][luna]["total_return"]["median"]
        cut = (candidate_luna - base_luna) / -base_luna if base_luna is not None and base_luna < 0.0 and candidate_luna is not None else None
        gain = None if value is None or base_sharpe is None else value - base_sharpe
        rho = correlation["max_abs_median"][code]
        checks = {
            "sharpe_gain": {"label": "净夏普较 P13_BASE 提升 ≥ +0.15", "value": gain, "threshold": P13_PROMOTION["sharpe_gain"],
                            "passed": gain is not None and gain >= P13_PROMOTION["sharpe_gain"]},
            "seed_range": {"label": "种子组夏普极差低于 P13_BASE", "value": candidate_spread, "threshold": base_spread,
                           "passed": candidate_spread is not None and base_spread is not None and candidate_spread < base_spread},
            "luna_loss_cut": {"label": "LUNA 切片亏损较 P13_BASE 至少收窄 40%", "value": cut, "threshold": P13_PROMOTION["luna_loss_cut"],
                              "base": base_luna, "candidate": candidate_luna,
                              "passed": cut is not None and cut >= P13_PROMOTION["luna_loss_cut"]},
            "turnover": {"label": "年化换手不超过 1.15 × P13_BASE", "value": candidate_turnover, "ceiling": None if base_turnover is None else base_turnover * P13_PROMOTION["turnover_ratio"],
                         "passed": candidate_turnover is not None and base_turnover is not None and candidate_turnover <= base_turnover * P13_PROMOTION["turnover_ratio"]},
            "corr": {"label": "与 T3_ASVOL 日收益相关性 |ρ| ≤ 0.20", "value": rho, "threshold": P13_PROMOTION["abs_corr"],
                     "passed": correlation["complete"] and rho is not None and rho <= P13_PROMOTION["abs_corr"]},
            "gate_1": {"label": "反泄露测试与封存红线测试 100% 绿灯", "value": gate_1, "passed": gate_1 == "passed"},
        }
        out["candidates"][code] = {"checks": checks, "n_passed": sum(1 for check in checks.values() if check["passed"]),
                                   "nominated": all(check["passed"] for check in checks.values())}
    out["nominated"] = [code for code in P13_CANDIDATES if out["candidates"][code]["nominated"]]
    return out


def build_p13_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成阶段十三-A 的横向对比报告（规格书第 4 节的五项诊断 + 第 5 节的晋级判定）；返回 ``{"markdown", "data"}``。

    数据来源：四场运行的入库汇总（日收益序列就在汇总里）；与 ``T3_ASVOL`` 的相关性读它的本地逐日净值（先与入库汇总交叉核对），只在
    :data:`P13_RULE_SEGMENT` 这一段重叠窗上算；崩盘切片的拦截次数读各候选本地的逐笔防线事件；``P13_BASE`` 的趋势核对读 ``B_A3`` 的入库汇总。
    不重跑、不重训、不调参；晋级只按规格书第 5 节的原文判定。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    models = {code: load_p13_run(code, run_id, root) for code, run_id in P13_RUNS}
    facts = check_p13_runs(models, root)
    window = facts["window"]
    rule_runs = {run.code: run for run in RULE_RUNS}
    if rule_runs[P13_RULE_ANCHOR].run_id != P13_RULE_RUN:
        raise ValueError(f"T3_ASVOL 的 run_id 登记不符：{rule_runs[P13_RULE_ANCHOR].run_id} != {P13_RULE_RUN}")
    t3 = load_rule_run(rule_runs[P13_RULE_ANCHOR], root)
    rules: dict[str, Any] = {}
    rules[P13_RULE_SEGMENT] = None if t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = p13_correlation(models, rules)
    eras = {code: p13_slices(model, P13_ERAS) for code, model in models.items()}
    crashes = {code: p13_slices(model, P13_CRASHES) for code, model in models.items()}
    events = {code: load_crash_events(root, models[code]) for code in P13_CANDIDATES}
    blocks = {code: {name: p13_crash_blocks(events[code], start, end) for name, start, end in P13_CRASHES} for code in P13_CANDIDATES}
    blind_ai = load_p11_run(*P13_BLIND_AI, root)
    trend = p13_trend(models[P13_BASE], blind_ai)
    promotion = p13_promotion(models, crashes, correlation, gate_1=gate_1)
    aux_coverage = load_aux_coverage(root)
    flat = {code: load_flat_facts(root, model, facts["thresholds"]["entry_thresh"]) for code, model in models.items()}
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(models), "facts": facts,
        "window_note": "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
        "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
        "runs": {code: _p11_public(model) for code, model in models.items()},
        "rules": {P13_RULE_ANCHOR: {key: value for key, value in t3.items() if key not in ("daily",)}},
        "blind_ai": {key: value for key, value in blind_ai.items() if key not in ("daily", "series")},
        "eras": eras, "crashes": crashes, "crash_blocks": blocks, "correlation": correlation,
        "importance": {code: p13_importance(models[code]) for code in ("P13_F2", "P13_F3")},
        "trend": trend, "promotion": promotion, "aux_coverage": aux_coverage, "flat": flat,
        "thresholds": {"promotion": P13_PROMOTION, "crash_guard": P13_CRASH_GUARD, "train_pool": P13_TRAIN_POOL,
                       "ensemble_groups": [list(group) for group in P11_LOCKED_GROUPS], "funding_cap": P11_FUNDING_CAP},
    }
    nominated = promotion["nominated"]
    header = [
        "# 阶段十三-A · 独立 AI 线特征、币池与风控升级：P13_BASE / P13_F1 / P13_F2 / P13_F3 横向对比", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）；"
        f"四场同为 3 组不重叠 3 种子 [42, 1042, 2042] / [1024, 2024, 3024] / [2026, 3026, 4026] 的集成，每格是跨组中位数 [min, max]。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：四场取自已入库的运行汇总 `reports/indep_ai/<run_id>/summary.json`（日收益序列就在汇总里）。与 `T3_ASVOL` 的日收益"
        "相关性读它的本地逐日净值 `outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（读前与入库汇总交叉核对），只在两者的重叠窗"
        f"（{_p13_rule_window(correlation)}）上计算；崩盘切片的拦截次数读各候选本地的逐笔崩盘防线事件。本报告不重跑、不重训、不调参。",
        f"- 晋级判定（规格书第 5 节，六项须同时满足）：{'提名 ' + '、'.join(f'`{code}`' for code in nominated) + ' 作为 Phase 14 一次性解封盲测的候选冠军' if nominated else '**没有任何候选满足全部六项，不提名**'}"
        + ("；逐候选通过项数：" + "、".join(f"`{code}` {promotion['candidates'][code]['n_passed']} / 6" for code in P13_CANDIDATES) if nominated else "。"),
        f"- 趋势核对（任务书的停止条件）：`P13_BASE` 与盲测窗上的 `B_A3` 在两个日历段上{'净收益同号，没有趋势背离' if trend['consistent'] else '**净收益异号，出现趋势背离（停止条件触发，请研发团队裁定）**'}"
        f"（整个 2021-03 ~ 2022-10 子区间两者{'同号' if trend['whole_same_sign'] else '也异号'}）。",
    ]
    return {"markdown": p13_markdown(data, header), "data": data}


P13_ACTIONS = ((bt.BLOCK_OPEN, "拦截新开多"), (bt.DEGRADE_REVERSE, "反手降级"), (bt.CANCEL_PENDING, "撤销顺延指令"))  # (动作, 表头)


def _p13_rule_window(correlation: dict[str, Any]) -> str:
    """相关性实际用到的重叠窗（共同日期的首尾；本地规则明细缺失时如实说明）。"""
    block = correlation["segments"][P13_RULE_SEGMENT]
    spans = [item["window"] for item in block.values()] if block else []
    return f"{spans[0][0]} ~ {spans[0][-1]}" if spans and spans[0] else "无法确定：T3_ASVOL 的本地逐日净值缺失"


def _p13_main_sections(data: dict[str, Any]) -> list[Block]:
    two = lambda value: fmt(value, 2)  # noqa: E731
    rows = []
    for code in data["codes"]:
        run = data["runs"][code]
        cells = []
        for tag, _ in LEVELS:
            values = [run["seed_levels"][group][tag]["sharpe"] for group in run["seeds"]]
            cells.append(_median_text(values, two))
        base = [run["seed_levels"][group][BASE_TAG]["sharpe"] for group in run["seeds"]]
        rows.append([code, *cells, fmt(max(base) - min(base), 2), _median_text([run["seed_levels"][group][BASE_TAG]["max_drawdown"] for group in run["seeds"]], lambda v: pct(v)),
                     _median_text([run["seed_levels"][group][BASE_TAG]["ann_return"] for group in run["seeds"]], lambda v: pct(v)),
                     _median_text([run["seed_turnover_annual"][group][BASE_TAG] for group in run["seeds"]], lambda v: fmt(v, 1)),
                     _median_text([_fee_drag(run, group) for group in run["seeds"]], lambda v: pct(v)),
                     _median_text([run["seed_ic"][group]["mean_rank_ic"] for group in run["seeds"]], lambda v: fmt(v, 4)),
                     _median_text([run["seed_ic"][group]["icir"] for group in run["seeds"]], lambda v: fmt(v, 3))])
    header = ["实验", *(f"净夏普 · {LEVEL_LABELS[tag]}" for tag, _ in LEVELS), "夏普极差（max − min）", "日线 MDD", "年化收益", "年化换手（单边）", "手续费拖拽 / 年",
              "RankIC", "ICIR"]
    note = ("每格是 3 个集成组的中位数 [min, max]（极差 / RankIC / ICIR 只记中位数）。除「净夏普 · 各档」外的各列都在 0.08% 基准档上；"
            "年化换手 = 月度单边换手 × 12；手续费拖拽 / 年 = 基准档手续费合计 ÷ 年数（净值单位）。净夏普在日权益序列上按 365 天年化，"
            "各档均已扣除真实资金费率。")
    return [("1. 21 折全窗总表（2021-03 ~ 2026-05）", note, header, rows)]


def _median_text(values: list[Any], render) -> str:
    """跨组 ``中位 [min, max]``；任何一组缺失记 -。"""
    picked = [float(value) for value in values if not _blank(value)]
    return f"{render(float(np.median(picked)))} [{render(min(picked))}, {render(max(picked))}]" if len(picked) == len(values) and picked else DASH


def _fee_drag(run: dict[str, Any], group: str) -> float | None:
    """基准档手续费合计摊到每年（净值单位）。"""
    fees = run["seed_fees"][group][BASE_TAG]
    return None if _blank(fees) else float(fees) / (int(run["window"]["n_days"]) / 365.0)


def _p13_era_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for name, start, end in P13_ERAS:
        for code in data["codes"]:
            block = data["eras"][code][name]
            rows.append([name, code, start, end, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)), span(block["sharpe"], lambda v: fmt(v, 2)),
                         span(block["max_drawdown"], lambda v: pct(v))])
    return [(
        "2. 三段时代稳定性拆解（0.08% 基准档）",
        "每格是 3 个集成组的中位数 [min, max]；切片收益 = 切片内日收益复利，夏普与日线 MDD 都只在切片内计算（切片首日的净值记 1）。",
        ["时代", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], rows,
    )]


def _p13_crash_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for name, start, end in P13_CRASHES:
        for code in data["codes"]:
            block = data["crashes"][code][name]
            counts = data["crash_blocks"].get(code, {}).get(name)
            cells = [str(counts["total"][key]) if counts else DASH for key, _ in P13_ACTIONS]
            rows.append([name, start, end, code, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                         span(block["max_drawdown"], lambda v: pct(v)), *cells])
    note = ("切片按规格书 4.3 的日期闭区间；每格是 3 个集成组的中位数 [min, max]。拦截次数 = 切片内三组合计的逐笔防线事件"
            "（基准档；`P13_BASE` 没有开防线，记 -）。")
    return [("3. 三大历史崩盘切片（0.08% 基准档）与崩盘防线拦截", note,
                  ["切片", "起", "止", "实验", "天数", "切片净收益", "切片日线最大回撤", *(label for _, label in P13_ACTIONS)], rows)]


def _p13_corr_section(data: dict[str, Any]) -> list[Block]:
    rows = []
    name = f"{P13_RULE_SEGMENT}（{_p13_rule_window(data['correlation'])}）"
    block = data["correlation"]["segments"].get(P13_RULE_SEGMENT)
    for code in data["codes"]:
        if not block:
            rows.append([name, code, DASH, DASH, DASH, DASH])
            continue
        item = block[code]
        rows.append([name, code, str(item["n_days"]), _median_text([item["groups"][group] for group in data["runs"][code]["seeds"]], lambda v: _signed(v, _two)),
                     fmt(item["median"], 3), fmt(item["max_abs"], 3)])
    note = ("日收益的皮尔逊相关系数：每格是 3 个集成组的中位数 [min, max]。只在四场与 `T3_ASVOL` 的重叠窗上计算——现役最优纯规则的入库运行"
            "从 2023-12-01 起，开发验证窗的前半段（2021-03 ~ 2023-11）没有任何已入库的 `T3_ASVOL` 逐日净值，所以规格书写的「在 21 折开发窗上"
            "计算」只做到了后段——**口径说明，请研发团队确认**。同一套规则在早期历史盲测窗上的单跑是联合层产物，独立 AI 线的隔离锁不允许本模块"
            "读它，所以没有拿它充当早段的参照。晋级标准第 5 项就取这一段的 abs(中位 ρ)。")
    return [("4. 与纯规则 T3_ASVOL 的日收益相关性（0.08% 基准档）", note, ["重叠窗", "实验", "共同天数", "ρ（跨组）", "中位 ρ", "max abs(ρ)（跨组）"], rows)]


def _p13_importance_sections(data: dict[str, Any]) -> list[Block]:
    blocks = []
    for code in ("P13_F2", "P13_F3"):
        item = data["importance"][code]
        if item is None:
            continue
        kinds = list(item["top"][0]["by_model"]) if item["top"] else []
        rows = [
            [str(row["rank"]), f"`{row['name']}`", row["group"], pct(row["mean"]), *(pct(row["by_model"][kind]) for kind in kinds)]
            for row in item["top"]
        ]
        blocks.append((
            f"5. 特征重要性 Top-15 · {code}（跨子模型、种子与折的平均 gain 占比）",
            f"占比平均覆盖 {'、'.join(f'{kind} {n} 个' for kind, n in item['n_models'].items())} (子模型, 种子, 折)；Top-15 合计 {pct(item['top_share'])}，其中 20 维扩展特征 "
            f"{item['n_extended_in_top']} 个；全部 20 维扩展特征的合计占比 {pct(item['extended_share'])}。LightGBM 是分裂增益占比；"
            "CatBoost 没有 gain 接口，取它自己的 `PredictionValuesChange` 占比（两者来源不同，跨子模型的平均只作定性参考）；"
            "缺失原样留 NaN 的特征（BTC 窗口不合格 / 扩展面板没有记录）占比天然偏低。",
            ["排名", "特征", "维度组", "平均占比", *(f"{kind} 占比" for kind in kinds)], rows,
        ))
    return blocks


def _p13_trend_section(data: dict[str, Any]) -> list[Block]:
    trend = data["trend"]
    rows = [
        [row["window"], str(row["n_days"]), pct(row["p13_base"]), pct(row["b_a3"]), fmt(row["sharpe_p13_base"], 2), fmt(row["sharpe_b_a3"], 2),
         "同号" if row["same_sign"] else "异号"]
        for row in trend["windows"]
    ]
    note = (
        "`B_A3` 是同一套 A3 配置在早期历史盲测窗（2021-02 ~ 2022-10）上训练并回放的账本，`P13_BASE` 在这里是在 21 折开发窗上滚动训练的账本；"
        "两者训练集不同，只核对净收益的方向是否一致（每格是 3 个集成组的中位数）。事前写进对比模块的核对是前两个日历段都同号；最后一行是任务书"
        f"字面的整个 2021-03 ~ 2022-10 子区间，只描述。`P13_BASE` 的账务恒等式误差最大 {trend['max_identity_error']:.1e}（任务书：> 1e-10 才算），"
        "反泄露与封存测试的结论见 Gate 1。"
    )
    if trend["divergent"]:
        note += (
            "两个日历段里有净收益异号：按事前的核对记作趋势背离（停止条件触发）。任务书的原文是「趋势严重背离（排除起点差 1 个月的合理差异后，"
            "如账本核算误差 > 1e-10 或因果泄露测试失败）」，而整个子区间两者" + ("同号" if trend["whole_same_sign"] else "也异号")
            + "——是否构成「严重背离」，请研发团队裁定。"
        )
    return [("6. P13_BASE 对盲测窗 B_A3 的趋势核对（任务书的停止条件）", note,
             ["日历段", "天数", "P13_BASE 净收益", "B_A3 净收益", "P13_BASE 夏普", "B_A3 夏普", "方向"], rows)]


def _p13_mark(ok: bool | None) -> str:  # 与裁决 2 的 _mark（达成 / 未达成）不同名：同名会把阶段十 / 十一的入库对比改掉
    return {True: "✓", False: "✗", None: "-"}[ok]


def _p13_verdict_sections(data: dict[str, Any]) -> list[Block]:
    promotion, base = data["promotion"], data["promotion"]["base"]
    rows = []
    for code in P13_CANDIDATES:
        item = promotion["candidates"][code]
        rows.append([code, f"{item['n_passed']} / 6", "**提名**" if item["nominated"] else "不提名"])
    checks = [
        ["1", "净夏普较 P13_BASE 提升 ≥ +0.15", "sharpe_gain"],
        ["2", "种子组夏普极差低于 P13_BASE", "seed_range"],
        ["3", "LUNA 切片亏损较 P13_BASE 至少收窄 40%", "luna_loss_cut"],
        ["4", "年化换手不超过 1.15 × P13_BASE", "turnover"],
        ["5", "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20", "corr"],
        ["6", "全部反泄露测试与封存红线测试 100% 绿灯（Gate 1）", "gate_1"],
    ]
    detail = []
    for number, label, key in checks:
        cells = []
        for code in P13_CANDIDATES:
            check = promotion["candidates"][code]["checks"][key]
            value = check["value"]
            if key == "gate_1":
                text = GATE_1_LABELS.get(str(value), str(value))
            elif key == "luna_loss_cut":
                text = DASH if value is None else f"减亏 {pct(value)}"
            elif key in ("sharpe_gain", "seed_range", "corr"):
                text = fmt(value, 3)
            else:
                text = fmt(value, 1)
            cells.append(f"{_p13_mark(check['passed'])} {text}")
        detail.append([number, label, *cells])
    base_cells = (
        f"P13_BASE：0.08% 档中位净夏普 {fmt(base['sharpe'], 3)}、夏普极差 {fmt(base['spread'], 3)}、年化换手 {fmt(base['turnover'], 1)}、"
        f"LUNA 切片净收益 {pct(base['luna_return'])}"
    )
    return [
        ("7. 事前登记晋级判定（规格书第 5 节）", "六项须同时满足才提名；判定只用未四舍五入的入库数值。" + base_cells + "。", ["候选", "通过项数", "结论"], rows),
        (
            "7b. 逐项判定",
            "第 3 项：减亏比例 = (候选切片净收益 − P13_BASE 切片净收益) ÷ abs(P13_BASE 切片净收益)；P13_BASE 在 LUNA 切片没有亏损时"
            "该项无法判定、按不通过处理。第 5 项只在四场与 T3_ASVOL 的重叠窗上计算（本地规则明细缺失时同样无法判定）。第 6 项取调用方"
            "如实告知的 Gate 1 结论。", ["项", "标准", *P13_CANDIDATES], detail,
        ),
    ]


def p13_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = _p13_main_sections(data) + _p13_era_sections(data) + _p13_crash_sections(data) + _p13_corr_section(data) + _p13_importance_sections(data)
    blocks += _p13_trend_section(data) + _p13_verdict_sections(data) + [_p13_coverage_section(data), _p13_flat_section(data), _p13_note_section(data)]
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return _NEGATIVE_ZERO.sub("0.00", "\n".join(lines))


def _p13_coverage_section(data: dict[str, Any]) -> Block:
    coverage, columns = data["aux_coverage"], [name for name, _ in P13_AUX_COLUMNS]
    if coverage is None:
        rows: list[list[str]] = []
        note = f"本地扩展面板 `{P13_AUX_DIR}` 不在，无法统计 5m 微结构列的覆盖。"
    else:
        rows = [
            [name, fmt(block["n_rows"], 0), *(DASH if block[column] is None else pct(block[column]) for column in columns)]
            for name, block in coverage.items()
        ]
        first = coverage[P13_ERAS[0][0]]
        sparse = [(column, first[column] or 0.0) for column in columns if (first[column] or 0.0) < P13_AUX_SPARSE]
        note = (
            "按面板全部 (合约, 小时) 行计算（不看币池与决策时钟），只用来说明缺失从哪里来，不进入任何判定：这些列来自 Binance 的 5m metrics "
            "归档，更早的月份没有记录；缺失原样留 NaN 交给树模型，没有记录的月份里对应的扩展特征不起作用。第一段时代里非空占比不足 "
            + pct(P13_AUX_SPARSE) + " 的列：" + ("、".join(f"`{column}`（{pct(share)}）" for column, share in sparse) if sparse else "无")
            + "——比较三段时代时要把这一点考虑进去。**口径说明，请研发团队确认**。"
        )
    return (
        "8. 5m 微结构特征的覆盖（扩展面板各时代内的非空占比）", note,
        ["时代", "面板行数", *(f"`{column}` → {feature}" for column, feature in P13_AUX_COLUMNS)], rows,
    )


def _p13_flat_section(data: dict[str, Any]) -> Block:
    rows = []
    for code in data["codes"]:
        facts = data["flat"].get(code)
        if facts is None:
            rows.append([code, DASH, DASH, DASH, DASH, DASH])
            continue
        share = facts["flat_hour_share"]
        rows.append([
            code, f"{pct(share['median'])} [{pct(share['min'])}, {pct(share['max'])}]", _month_ranges(facts["no_fill_months_any"]),
            _month_ranges(facts["no_fill_months_all"]), "、".join(facts["below_entry_folds"]) or DASH, "、".join(facts["early_stop_folds"]) or DASH,
        ])
    return (
        "8b. 空仓月份与早停折（基准档；只描述，不进入任何判定）",
        "空仓小时 = 本地逐小时账本里多头与空头持仓数都为 0 的小时；没有成交的月份 = 样本外窗内该月一次成交都没有。预测整折低于开仓门槛 = "
        "本地样本外预测在某一折内单时点去均值后的最大绝对值小于开仓 / 反手门槛（状态机不开新仓，旧仓随后按维持门槛离场）；早停折 = 全体成员"
        f"的最佳提升轮都不超过 {P13_EARLY_STOP_ROUNDS}。早停后只剩很少提升轮的折里预测幅度塌到门槛以下，AI 腿会整月空仓——全窗的净夏普、换手与"
        "种子组夏普极差都要连同这段空仓一起读。本地明细缺失的场记 -。",
        ["实验", "空仓小时占比（跨组中位 [min, max]）", "任一集成组没有成交的月份", "全部集成组都没有成交的月份", "预测整折低于开仓门槛的测试窗",
         "早停折的测试窗"], rows,
    )


def _p13_note_section(data: dict[str, Any]) -> Block:
    rows = [
        ["窗口性质", data["window_note"]],
        ["与 T3_ASVOL 的相关性", "没有一份贯穿 21 折开发窗的 T3_ASVOL 逐日净值（入库运行从 2023-12-01 起），相关性只在它与四场运行的重叠窗"
         "（2023-12 ~ 2026-05）上计算；开发验证窗的前半段没有参照——**口径说明，请研发团队确认**。同一套规则在早期历史盲测窗上的单跑是联合层"
         "产物，独立 AI 线的隔离锁不允许本模块读它，所以没有拿它充当早段的参照。"],
        ["横截面排名的参照池", "P13_F2 / P13_F3 登记为 `train`：排名特征在样本表于决策时点的全部行（训练池 Top-50）内计算；规格书只写「当期活跃池内」，"
         "另一种读法是只在 Top-20 交易池内排名（开关 `window.cs_rank_pool: trade`，默认关闭）——**口径说明，请研发团队确认**。"],
        ["排序高斯标签的折内尺度", "「折内 fit 段标签横截面标准差中位数」读作原始 24H 标签的横截面样本标准差（ddof=1）在各决策时点上的中位数，乘在无量纲的 Z 值上——"
         "**口径说明，请研发团队确认**。"],
        ["CatBoost 的 gain 占比", "CatBoost 没有 gain 接口，取 `PredictionValuesChange` 的占比代替；与 LightGBM 的分裂增益来源不同。"],
        ["崩盘防线的撤销顺延指令", "锁定的 24H 决策 + 24h 缺线作废下，顺延的建腿指令活不到下一个决策点，`cancel_pending` 分支实际不触发（测试在放宽缺线作废的场景里覆盖了它）。"],
    ]
    return ("9. 口径说明", "", ["项目", "说明"], rows)

# --------------------------------------------------------------------------------------
# 阶段十三-A2：独立 AI 线三点精准手术的横向对比（docs/PHASE13A2_SPEC.md 第 3 ~ 4 节）
# --------------------------------------------------------------------------------------
P13A2_OUT_DIR = "reports/indep_ai/phase13a2_precision_upgrade"
P13A2_RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)：任务书点名的三个参照（阶段十三-A 已入库）+ 本轮三场
    ("P13_BASE", "p13a_base"), ("P13_F1", "p13a_f1_pool_guard"), ("P13_F3", "p13a_f3_rank_blend"),
    ("P13A2_S1", "p13a2_s1_roll_weight"), ("P13A2_S2", "p13a2_s2_pruned_zscore"), ("P13A2_S3", "p13a2_s3_rank_blend_zscore"),
)
P13A2_REFERENCE: tuple[str, ...] = ("P13_BASE", "P13_F1", "P13_F3")  # 只作参照，不参与晋级判定
P13A2_CANDIDATES: tuple[str, ...] = ("P13A2_S1", "P13A2_S2", "P13A2_S3")
P13A2_BASE, P13A2_LUNA = "P13_BASE", "LUNA"
P13A2_RECENT = P13_ERAS[2][0]  # 晋级标准第 2 项的子时代：2023-12 ~ 2026-05
P13A2_PROMOTION: dict[str, float] = {"sharpe_gain": 0.15, "recent_sharpe": 0.80, "luna_loss_cut": 0.40, "turnover_max": 90.0, "abs_corr": 0.20}  # 规格书 4
P13A2_ROLLING_MONTHS = 24  # 规格书 2.1
P13A2_TIER_WEIGHTS: dict[str, float] = {"trade_pool": 1.0, "extra_pool": 0.3}  # 规格书 2.2
P13A2_FEATURE_GROUPS: tuple[str, ...] = ("btc_rel", "cs_rank", "basis")  # 规格书 2.3：只追加前 3 组共 14 维
P13A2_N_EXTENDED = 14
P13A2_THRESHOLDS: dict[str, float] = {"entry_thresh": 1.00, "exit_thresh": 0.25}  # 规格书 2.4：cs_zscore 的开仓 / 反手与维持门槛
P13A2_EXPANDING_THRESHOLDS: dict[str, float] = {"entry_thresh": 0.0020, "exit_thresh": 0.0004}  # 阶段十三-A 三场沿用至今的绝对门槛
P13A2_ZSCORE_RUNS: tuple[str, ...] = ("P13A2_S2", "P13A2_S3")  # 只有这两场把 signal_mode 换成 cs_zscore
P13A2_SWITCHES: dict[str, tuple[bool, ...]] = {  # (训练池解耦, 崩盘防线, 扩展特征, 双树集成, 滑动训练窗, 分层加权)
    "P13_BASE": (False, False, False, False, False, False),
    "P13_F1": (True, True, False, False, False, False),
    "P13_F3": (True, True, True, True, False, False),
    "P13A2_S1": (True, True, False, False, True, True),
    "P13A2_S2": (True, True, True, False, True, True),
    "P13A2_S3": (True, True, True, True, True, True),
}
P13A2_TIER_ROW_KEYS = ("fold", "n_fit", "n_val", "tier_counts", "weight_sum_fit", "weight_sum_val", "val_loss", "val_loss_weighted")  # 逐 (成员, 折) 登记里与分层加权有关的键
P13A2_TIER_COUNTS = ("fit_trade", "fit_extra", "val_trade", "val_extra")  # tier_counts 里的四格：拟合段 / 验证段 × 交易池 / 扩展池


def load_p13a2_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """阶段十三-A2 横向对比的一场：:func:`load_p13_run` 的全部内容，外加阶段、三点手术的登记（滑动窗 / 分层权重 / 特征分组）、
    逐折分区行，以及逐 (集成组, 成员, 折) 的分层计数与权重和（阶段十三-A 的三场没有这些登记，记 None）。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    run = load_p13_run(code, run_id, root)
    upgrade = run["upgrade"] or {}
    run.update(
        stage=summary.get("stage"), rolling_fit_months=upgrade.get("rolling_fit_months"), tier_weights=upgrade.get("tier_weights"),
        feature_groups=upgrade.get("feature_groups"), fold_rows=[dict(fold) for fold in summary.get("folds") or []],
        tier_folds={
            f"{group}:{member}": [{key: fold.get(key) for key in P13A2_TIER_ROW_KEYS} for fold in folds]
            for group in summary["seeds"] for member, folds in (summary["runs"][group]["training"].get("members") or {}).items()
        },
    )
    return run


def _snapshot_folds(root_path: Path, run_id: str) -> tuple[ds.FoldParams, dict[str, Any]]:
    """从入库快照的 ``resolved.folds`` 还原切分参数（ISO 时间串 → datetime），连同原始字典一起返回。"""
    resolved = yaml.safe_load((root_path / AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]["folds"]
    times = {key: datetime.fromisoformat(str(value)) for key, value in resolved.items() if key in ("fit_start", "oos_start", "oos_end")}
    return ds.FoldParams(**{key: value for key, value in resolved.items() if key not in times}, **times), resolved


def check_p13a2_runs(models: dict[str, dict[str, Any]], root_path: Path) -> dict[str, Any]:
    """六场的受控实验自洽核对（阶段、窗口、映射、集成分组、开关登记、规格书锁定的手术常数、逐折分区、分层登记、封存声明）；
    任何一项对不上直接报错。通过即说明六场的 ``sealed_from`` / 数据右端都封在封存起点之前（晋级标准第 7 项的封存部分）。"""
    windows = {(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_folds"]) for run in models.values()}
    if len(windows) != 1 or len(models) != len(P13A2_RUNS) or list(models) != [code for code, _ in P13A2_RUNS]:
        raise ValueError("阶段十三-A2 六场的样本外窗口 / 折数不一致，或场次与登记不符，不能同台对比")
    window = next(iter(models.values()))["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], window["n_folds"]) != (P13_DEV_START, P13_DEV_END, P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if any(not run["mapping"] or run["upgrade"] is None for run in models.values()):
        raise ValueError("入库汇总缺少 mapping 或 upgrade 段，不能核对交易映射与开关登记")
    mappings = {json.dumps({key: value for key, value in run["mapping"].items() if key != "signal_mode"}, sort_keys=True) for run in models.values()}
    if len(mappings) != 1:
        raise ValueError("六场的交易映射开关（signal_mode 除外）不一致，不是同一套映射下的受控实验")
    base_mapping = models[P13A2_BASE]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("weight_state_mode"), base_mapping.get("net_exposure_cap")) != (24, "mtm", 0.20) \
            or base_mapping.get("portfolio_vol_target_ann") != 0.15:
        raise ValueError(f"交易映射不是规格书 2.4 要求保持原样的 24H 决策 + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    thresholds: dict[str, dict[str, float]] = {}
    signal_modes: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for code, run in models.items():
        upgrade = run["upgrade"]
        pool, guard, extended, blend, rolling, tiers = P13A2_SWITCHES[code]
        stage = STAGE_P13A2 if code in P13A2_CANDIDATES else STAGE_P13
        if run["stage"] != stage:
            raise ValueError(f"{code} 没有登记为{'阶段十三-A2' if code in P13A2_CANDIDATES else '阶段十三-A'} 的运行：{run['stage']!r}")
        on = (
            upgrade["train_pool"] is not None, upgrade["crash_guard"] is not None, upgrade["extended_features"] is not None,
            upgrade["blend"] is not None, upgrade.get("rolling_fit_months") is not None, upgrade.get("tier_weights") is not None,
        )
        if on != (pool, guard, extended, blend, rolling, tiers):
            raise ValueError(f"{code} 的开关与登记不符（训练池 / 防线 / 扩展特征 / 双树集成 / 滑动窗 / 分层加权 = {on}，应为 {(pool, guard, extended, blend, rolling, tiers)}）")
        if pool and upgrade["train_pool"] != P13_TRAIN_POOL:
            raise ValueError(f"{code} 的训练池登记 {upgrade['train_pool']} 不是规格书锁定的 {P13_TRAIN_POOL}")
        if guard and {key: upgrade["crash_guard"][key] for key in P13_CRASH_GUARD} != P13_CRASH_GUARD:
            raise ValueError(f"{code} 的崩盘防线阈值不是锁定的 {P13_CRASH_GUARD}")
        if extended and (upgrade["extended_features"]["cs_rank_pool"] != "train" or run["feature_importance"] is None):
            raise ValueError(f"{code} 的横截面排名参照池不是 train，或没有特征重要性（规格书 2.3 / 任务书的 Top-15 表）")
        if rolling and upgrade["rolling_fit_months"] != P13A2_ROLLING_MONTHS:
            raise ValueError(f"{code} 的滑动窗 {upgrade['rolling_fit_months']} 个自然月不是规格书锁定的 {P13A2_ROLLING_MONTHS}")
        if tiers and upgrade["tier_weights"] != P13A2_TIER_WEIGHTS:
            raise ValueError(f"{code} 的分层权重 {upgrade['tier_weights']} 不是规格书锁定的 {P13A2_TIER_WEIGHTS}")
        groups = list(P13A2_FEATURE_GROUPS) if extended and rolling else None  # P13_F3 是阶段十三-A 的全 20 维，没有分组登记
        if upgrade.get("feature_groups") != groups:
            raise ValueError(f"{code} 的扩展特征分组登记 {upgrade.get('feature_groups')!r} 与登记的 {groups!r} 不符")
        if groups:
            block = upgrade["extended_features"]
            if (block["n_base"], block["n_extended"], block["names"]) != (28, P13A2_N_EXTENDED, list(ds.extended_names(P13A2_FEATURE_GROUPS))):
                raise ValueError(f"{code} 的扩展特征不是精简的 14 维 {P13A2_FEATURE_GROUPS}")
        if upgrade["label_mode"] != ("cs_rank_gauss" if blend else "cs_residual"):
            raise ValueError(f"{code} 的标签口径 {upgrade['label_mode']!r} 与登记不符")
        if [tuple(group["seeds"]) for group in run["ensemble"]["groups"]] != list(P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与规格书锁定的三组不符")
        if (run["funding_filter_block"] or {}).get("cap") != P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值不是沿用的 {P11_FUNDING_CAP}")
        snapshot = yaml.safe_load((root_path / AI_DIR / run["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        if str(snapshot["data"].get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snapshot["data"].get("end", ""))[:10] != P13_DEV_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if snapshot["data"].get("panel_dir") != "outputs/p13a_dev_panels/panel":
            raise ValueError(f"{run['run_id']} 的面板目录 {snapshot['data'].get('panel_dir')!r} 不是 data_ext 导出的开发验证面板")
        if datetime.fromisoformat(str(run["window"]["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run['run_id']} 的样本外窗口右端 {run['window']['panel_end']} 不在封存起点之前")
        trading = snapshot.get("trading") or {}
        if trading.get("rebalance_deadband") != 0.03:
            raise ValueError(f"{run['run_id']} 的 rebalance_deadband {trading.get('rebalance_deadband')!r} 不是规格书 2.4 要求保持的 0.03")
        mode = "cs_zscore" if code in P13A2_ZSCORE_RUNS else "cs_demean"
        expected = P13A2_THRESHOLDS if mode == "cs_zscore" else P13A2_EXPANDING_THRESHOLDS
        if run["mapping"].get("signal_mode") != mode or {key: trading.get(key) for key in expected} != expected:
            raise ValueError(f"{code} 的信号口径 {run['mapping'].get('signal_mode')!r} / 门槛 {trading.get('entry_thresh')!r} / {trading.get('exit_thresh')!r} 与登记的 {mode} {expected} 不符")
        thresholds[code], signal_modes[code], kinds[code] = dict(expected), mode, run["kind"]
        params, resolved_folds = _snapshot_folds(root_path, run["run_id"])
        if (resolved_folds.get("rolling_fit_months") == P13A2_ROLLING_MONTHS) is not rolling:
            raise ValueError(f"{run['run_id']} 的配置快照里 folds.rolling_fit_months 与开关登记不符")
        folds = [dict(row, fold_id=k) for k, row in enumerate(ds.fold_row(fold) for fold in ds.build_folds(params))]
        if run["fold_rows"] != folds:
            raise ValueError(f"{run['run_id']} 的逐折分区与 folds 配置算出来的不一致（滑动窗 / 扩张窗的拟合段起点对不上）")
        members = run["tier_folds"].values()
        if tiers:
            for rows in members:
                if len(rows) != len(folds):
                    raise ValueError(f"{code} 的分层登记不是每折一行")
                for row in rows:
                    counts = row["tier_counts"]
                    if min(counts[name] for name in P13A2_TIER_COUNTS) <= 0:
                        raise ValueError(f"{code} 第 {row['fold']} 折有一层没有样本，分层权重无从谈起：{counts}")
                    if counts["fit_trade"] + counts["fit_extra"] != row["n_fit"] or counts["val_trade"] + counts["val_extra"] != row["n_val"]:
                        raise ValueError(f"{code} 第 {row['fold']} 折的分层计数与样本数对不上")
                    weight = counts["fit_trade"] * P13A2_TIER_WEIGHTS["trade_pool"] + counts["fit_extra"] * P13A2_TIER_WEIGHTS["extra_pool"]
                    if abs(row["weight_sum_fit"] - weight) > 1e-9 * max(1.0, weight) or not isinstance(row["val_loss_weighted"], float):
                        raise ValueError(f"{code} 第 {row['fold']} 折的权重和 / 加权验证损失登记不自洽")
        elif any(row.get("tier_counts") for rows in members for row in rows):
            raise ValueError(f"{code} 没有开分层加权，汇总里却有分层登记")
    if len({kinds[code] for code in ("P13_BASE", "P13_F1", "P13A2_S1", "P13A2_S2")}) != 1 or kinds["P13_F3"] != kinds["P13A2_S3"]:
        raise ValueError("模型登记不符：P13_BASE / P13_F1 / P13A2_S1 / P13A2_S2 应同为 B2 LightGBM，P13_F3 / P13A2_S3 应同为双树集成")
    for left, right in (("P13_BASE", "P13_F1"), ("P13_BASE", "P13A2_S1"), ("P13_BASE", "P13A2_S2"), ("P13_F3", "P13A2_S3")):
        if models[left]["params"] != models[right]["params"]:
            raise ValueError(f"{left} 与 {right} 的模型超参不一致（规格书 3：各场只改登记的手术开关）")
    return {"window": dict(window), "kinds": kinds, "thresholds": thresholds, "signal_modes": signal_modes, "sealed": True}


def load_signal_facts(root: Path, model: dict[str, Any], entry_thresh: float) -> dict[str, Any] | None:
    """cs_zscore 场的截面事实（只读本地 ``outputs/<run_id>/predictions_<组>.parquet``；不是 cs_zscore、或明细缺失时返回 None）：
    逐集成组的决策时点数、有效预测数与截面样本标准差（ddof=1）的最小值、落进退化分支（成员 < :data:`bt.CS_ZSCORE_MIN_MEMBERS`
    或标准差不超过 :data:`bt.CS_ZSCORE_STD_FLOOR`）的时点数，以及最大 |z| 超过 ``entry_thresh`` 的时点数（按与状态机相同的
    截面 Z-score 口径）。只描述，不进入任何判定。"""
    if model["mapping"].get("signal_mode") != "cs_zscore":
        return None
    folder = root / DETAILS_DIR / model["run_id"]
    paths = {group: folder / f"predictions_{group}.parquet" for group in model["seeds"]}
    if not all(path.exists() for path in paths.values()):
        return None
    groups: dict[str, Any] = {}
    for group, path in paths.items():
        z = (pl.col("y_hat") - pl.col("y_hat").mean().over("timestamp")) / pl.col("y_hat").std(ddof=1).over("timestamp")
        stats = (
            pl.read_parquet(path, columns=["timestamp", "y_hat"]).filter(pl.col("y_hat").is_finite()).with_columns(z.abs().alias("abs_z"))
            .group_by("timestamp").agg(pl.len().alias("members"), pl.col("y_hat").std(ddof=1).alias("sigma"), pl.col("abs_z").max().alias("max_abs_z"))
        )
        degenerate = (pl.col("members") < bt.CS_ZSCORE_MIN_MEMBERS) | ~(pl.col("sigma") > bt.CS_ZSCORE_STD_FLOOR)
        flags = stats.select(degenerate.alias("degenerate"), (~degenerate & (pl.col("max_abs_z") > entry_thresh)).alias("active")).sum()
        groups[group] = {
            "n_timestamps": int(stats.height), "min_members": int(stats["members"].min()), "min_sigma": float(stats["sigma"].min()),
            "n_degenerate": int(flags["degenerate"][0]), "max_abs_z": float(stats["max_abs_z"].max()), "n_active": int(flags["active"][0]),
        }
    return {
        "groups": groups, "n_timestamps": sum(block["n_timestamps"] for block in groups.values()),
        "min_members": min(block["min_members"] for block in groups.values()),
        "min_sigma": min(block["min_sigma"] for block in groups.values()),
        "n_degenerate": sum(block["n_degenerate"] for block in groups.values()),
        "n_active": sum(block["n_active"] for block in groups.values()), "max_abs_z": max(block["max_abs_z"] for block in groups.values()),
        "entry_thresh": entry_thresh,
    }


def p13a2_promotion(
    models: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], crashes: dict[str, dict[str, Any]], correlation: dict[str, Any], *,
    gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """规格书第 4 节的 7 项事前登记晋级标准，逐候选判定；全部满足才提名。唯一参照是 ``P13_BASE``，只用未四舍五入的数值。

    ``sealed`` 来自 :func:`check_p13a2_runs`（六场的 ``sealed_from`` / 数据右端 / 样本外右端都封在封存起点之前）；第 7 项要求 Gate 1
    通过且 ``sealed`` 为真。
    """
    base = models[P13A2_BASE]

    def sharpe(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]])

    def spread(model: dict[str, Any]) -> float | None:
        values = [model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]]
        return max(values) - min(values) if values and not any(_blank(value) for value in values) else None

    def turnover(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_turnover_annual"][group][BASE_TAG] for group in model["seeds"]])

    base_sharpe, base_spread, base_turnover = sharpe(base), spread(base), turnover(base)
    base_luna = crashes[P13A2_BASE][P13A2_LUNA]["total_return"]["median"]
    base_recent = eras[P13A2_BASE][P13A2_RECENT]["sharpe"]["median"]
    out: dict[str, Any] = {
        "base": {"sharpe": base_sharpe, "recent_sharpe": base_recent, "spread": base_spread, "turnover": base_turnover, "luna_return": base_luna},
        "recent_era": P13A2_RECENT, "sealed": sealed, "candidates": {},
    }
    for code in P13A2_CANDIDATES:
        model = models[code]
        value, candidate_spread, candidate_turnover = sharpe(model), spread(model), turnover(model)
        candidate_recent = eras[code][P13A2_RECENT]["sharpe"]["median"]
        candidate_luna = crashes[code][P13A2_LUNA]["total_return"]["median"]
        cut = (candidate_luna - base_luna) / -base_luna if base_luna is not None and base_luna < 0.0 and candidate_luna is not None else None
        gain = None if value is None or base_sharpe is None else value - base_sharpe
        rho = correlation["max_abs_median"][code]
        segment = correlation["segments"].get(P13_RULE_SEGMENT) or {}
        checks = {
            "sharpe_gain": {"label": "21 折 0.08% 档中位净夏普较 P13_BASE 提升 ≥ +0.15", "value": gain, "threshold": P13A2_PROMOTION["sharpe_gain"],
                            "passed": gain is not None and gain >= P13A2_PROMOTION["sharpe_gain"]},
            "recent_sharpe": {"label": f"{P13A2_RECENT} 子时代 0.08% 档中位净夏普 ≥ 0.80", "value": candidate_recent,
                              "threshold": P13A2_PROMOTION["recent_sharpe"], "passed": candidate_recent is not None and candidate_recent >= P13A2_PROMOTION["recent_sharpe"]},
            "seed_range": {"label": "种子组夏普极差（max − min）低于 P13_BASE", "value": candidate_spread, "threshold": base_spread,
                           "passed": candidate_spread is not None and base_spread is not None and candidate_spread < base_spread},
            "luna_loss_cut": {"label": "LUNA 切片（2022-05-07 ~ 18）较 P13_BASE 至少减亏 40%", "value": cut, "threshold": P13A2_PROMOTION["luna_loss_cut"],
                              "base": base_luna, "candidate": candidate_luna, "passed": cut is not None and cut >= P13A2_PROMOTION["luna_loss_cut"]},
            "turnover": {"label": "21 折年化单边换手 ≤ 90.0×", "value": candidate_turnover, "ceiling": P13A2_PROMOTION["turnover_max"],
                         "passed": candidate_turnover is not None and candidate_turnover <= P13A2_PROMOTION["turnover_max"]},
            "corr": {"label": "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）", "value": rho, "threshold": P13A2_PROMOTION["abs_corr"],
                     "signed": (segment.get(code) or {}).get("median"),
                     "passed": correlation["complete"] and rho is not None and rho <= P13A2_PROMOTION["abs_corr"]},
            "gate_1": {"label": "Gate 1 全部绿灯且封存断言（max(timestamp) < 2026-06-01）100% 通过", "value": gate_1, "sealed": sealed,
                       "passed": gate_1 == "passed" and sealed},
        }
        out["candidates"][code] = {"sharpe": value, "recent_sharpe": candidate_recent, "checks": checks,
                                   "n_passed": sum(1 for check in checks.values() if check["passed"]),
                                   "nominated": all(check["passed"] for check in checks.values())}
    out["nominated"] = [code for code in P13A2_CANDIDATES if out["candidates"][code]["nominated"]]
    return out


def build_p13a2_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成阶段十三-A2 的横向对比报告（任务书 Step 3 的六场并列 + 规格书第 4 节的 7 项晋级判定）；返回 ``{"markdown", "data"}``。

    数据来源：六场运行的入库汇总（日收益序列就在汇总里）；与 ``T3_ASVOL`` 的相关性读它的本地逐日净值（先与入库汇总交叉核对），只在
    :data:`P13_RULE_SEGMENT` 这一段重叠窗上算；崩盘切片的拦截次数读各候选本地的逐笔防线事件；空仓事实与截面 Z-score 的事实读各场本地的
    基准档账本与样本外预测。不重跑、不重训、不调参；晋级只按规格书第 4 节的原文判定。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    models = {code: load_p13a2_run(code, run_id, root) for code, run_id in P13A2_RUNS}
    facts = check_p13a2_runs(models, root)
    window = facts["window"]
    rule_runs = {run.code: run for run in RULE_RUNS}
    if rule_runs[P13_RULE_ANCHOR].run_id != P13_RULE_RUN:
        raise ValueError(f"T3_ASVOL 的 run_id 登记不符：{rule_runs[P13_RULE_ANCHOR].run_id} != {P13_RULE_RUN}")
    t3 = load_rule_run(rule_runs[P13_RULE_ANCHOR], root)
    rules: dict[str, Any] = {}
    rules[P13_RULE_SEGMENT] = None if t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = p13_correlation(models, rules)
    eras = {code: p13_slices(model, P13_ERAS) for code, model in models.items()}
    crashes = {code: p13_slices(model, P13_CRASHES) for code, model in models.items()}
    events = {code: load_crash_events(root, models[code]) for code in models if code != P13A2_BASE}
    blocks = {code: {name: p13_crash_blocks(events[code], start, end) for name, start, end in P13_CRASHES} for code in events}
    flat = {
        code: load_flat_facts(root, model, facts["thresholds"][code]["entry_thresh"], signal_mode=facts["signal_modes"][code]) for code, model in models.items()
    }
    signals = {code: load_signal_facts(root, models[code], facts["thresholds"][code]["entry_thresh"]) if code in P13A2_ZSCORE_RUNS else None for code in models}
    promotion = p13a2_promotion(models, eras, crashes, correlation, gate_1=gate_1, sealed=facts["sealed"])
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(models),
        "reference": list(P13A2_REFERENCE), "candidates": list(P13A2_CANDIDATES), "facts": facts,
        "window_note": "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
        "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
        "runs": {code: _p11_public(model) for code, model in models.items()},
        "rules": {P13_RULE_ANCHOR: {key: value for key, value in t3.items() if key not in ("daily",)}},
        "eras": eras, "crashes": crashes, "crash_blocks": blocks, "correlation": correlation,
        "importance": {code: p13_importance(models[code]) for code in ("P13_F3", "P13A2_S2", "P13A2_S3")},
        "promotion": promotion, "signals": signals, "flat": flat, "aux_coverage": load_aux_coverage(root),
        "thresholds": {"promotion": P13A2_PROMOTION, "rolling_fit_months": P13A2_ROLLING_MONTHS, "tier_weights": P13A2_TIER_WEIGHTS,
                       "feature_groups": list(P13A2_FEATURE_GROUPS), "crash_guard": P13_CRASH_GUARD, "train_pool": P13_TRAIN_POOL,
                       "ensemble_groups": [list(group) for group in P11_LOCKED_GROUPS], "funding_cap": P11_FUNDING_CAP},
    }
    nominated = promotion["nominated"]
    per_candidate = {code: promotion["candidates"][code] for code in P13A2_CANDIDATES}
    header = [
        "# 阶段十三-A2 · 独立 AI 线三点精准手术：P13A2_S1 / P13A2_S2 / P13A2_S3 对 P13_BASE / P13_F1 / P13_F3 横向对比", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）；"
        "六场同为 3 组不重叠 3 种子 [42, 1042, 2042] / [1024, 2024, 3024] / [2026, 3026, 4026] 的集成，每格是跨组中位数 [min, max]。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：六场取自已入库的运行汇总 `reports/indep_ai/<run_id>/summary.json`（日收益序列就在汇总里）。与 `T3_ASVOL` 的日收益"
        "相关性读它的本地逐日净值 `outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（读前与入库汇总交叉核对），只在两者的重叠窗"
        f"（{_p13_rule_window(correlation)}）上计算；崩盘切片的拦截次数、空仓事实与截面 Z-score 的事实读各场本地的逐笔明细。"
        "本报告不重跑、不重训、不调参。",
        "- 晋级判定（规格书第 4 节，七项须同时满足，唯一参照 P13_BASE）："
        + ("提名 " + "、".join(f"`{code}`" for code in nominated) + " 作为 Phase 14 半年盲测的候选冠军" if nominated
           else "**没有任何候选满足全部七项，不提名**")
        + "；逐候选通过项数：" + "、".join(f"`{code}` {per_candidate[code]['n_passed']} / 7" for code in P13A2_CANDIDATES) + "。",
    ]
    return {"markdown": p13a2_markdown(data, header), "data": data}


P13A2_CHECKS: tuple[tuple[str, str], ...] = (  # (键, 晋级标准第 N 项的表头)：顺序即规格书第 4 节的 1 ~ 7
    ("sharpe_gain", "21 折 0.08% 档中位净夏普较 P13_BASE 提升 ≥ +0.15"),
    ("recent_sharpe", "2023-12 ~ 2026-05 子时代 0.08% 档中位净夏普 ≥ 0.80（近期体制不哑火）"),
    ("seed_range", "种子组夏普极差（max − min）低于 P13_BASE"),
    ("luna_loss_cut", "LUNA 切片（2022-05-07 ~ 18）较 P13_BASE 至少减亏 40%"),
    ("turnover", "21 折年化单边换手 ≤ 90.0×"),
    ("corr", "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）"),
    ("gate_1", "Gate 1 全部绿灯且封存断言（max(timestamp) < 2026-06-01）100% 通过"),
)


def _p13a2_stage(code: str) -> str:
    return "十三-A（参照）" if code in P13A2_REFERENCE else "十三-A2（候选）"


def _p13a2_crash_section(data: dict[str, Any]) -> Block:
    rows = []
    for name, start, end in P13_CRASHES:
        for code in data["codes"]:
            block = data["crashes"][code][name]
            counts = data["crash_blocks"].get(code, {}).get(name)
            cells = [str(counts["total"][key]) if counts else DASH for key, _ in P13_ACTIONS]
            rows.append([name, start, end, code, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                         span(block["max_drawdown"], lambda v: pct(v)), *cells])
    note = ("切片沿用阶段十三-A 规格书 4.3 的日期闭区间（本轮规格书第 4 节点名的 LUNA 切片 2022-05-07 ~ 18 与之相同）；每格是 3 个集成组的中位数 [min, max]。"
            "拦截次数 = 切片内三组合计的逐笔崩盘防线事件（基准档；`P13_BASE` 没有开防线，记 -）。晋级标准第 4 项只看 LUNA 行的切片净收益中位数。")
    return [("3. 三大历史崩盘切片（0.08% 基准档）与崩盘防线拦截", note,
             ["切片", "起", "止", "实验", "天数", "切片净收益", "切片日线最大回撤", *(label for _, label in P13_ACTIONS)], rows)]


def _p13a2_corr_section(data: dict[str, Any]) -> list[Block]:
    rows = []
    name = f"{P13_RULE_SEGMENT}（{_p13_rule_window(data['correlation'])}）"
    block = data["correlation"]["segments"].get(P13_RULE_SEGMENT)
    for code in data["codes"]:
        if not block:
            rows.append([name, code, DASH, DASH, DASH, DASH])
            continue
        item = block[code]
        rows.append([name, code, str(item["n_days"]), _median_text([item["groups"][group] for group in data["runs"][code]["seeds"]], lambda v: _signed(v, _two)),
                     fmt(item["median"], 3), fmt(item["max_abs"], 3)])
    note = ("日收益的皮尔逊相关系数：每格是 3 个集成组的中位数 [min, max]。只在六场与 `T3_ASVOL` 的重叠窗上计算——现役最优纯规则的入库运行"
            "从 2023-12-01 起，开发验证窗的前半段（2021-03 ~ 2023-11）没有任何已入库的 `T3_ASVOL` 逐日净值；规格书第 4 节第 6 项写的重叠窗"
            "（2023-12 ~ 2026-05）正好就是这一段。同一套规则在早期历史盲测窗上的单跑是联合层产物，独立 AI 线的隔离锁不允许本模块读它。"
            "晋级标准第 6 项取跨组中位 ρ 的绝对值；本地规则明细缺失时整段记 -、该项无法判定。")
    return [("4. 与纯规则 T3_ASVOL 的日收益相关性（0.08% 基准档）", note, ["重叠窗", "实验", "共同天数", "ρ（跨组）", "中位 ρ", "max abs(ρ)（跨组）"], rows)]


def _p13a2_importance_sections(data: dict[str, Any]) -> list[Block]:
    blocks = []
    extended = {name for _, members in P13_FEATURE_GROUPS for name in members}
    for mark, code in zip(("a", "b", "c"), ("P13_F3", "P13A2_S2", "P13A2_S3"), strict=True):
        item = data["importance"][code]
        if item is None:
            continue
        n_extended = sum(name in extended for name in data["runs"][code]["feature_importance"]["names"])
        kinds = list(item["top"][0]["by_model"]) if item["top"] else []
        rows = [
            [str(row["rank"]), f"`{row['name']}`", row["group"], pct(row["mean"]), *(pct(row["by_model"][kind]) for kind in kinds)] for row in item["top"]
        ]
        blocks.append((
            f"5{mark}. 特征重要性 Top-15 · {code}（跨子模型、种子与折的平均 gain 占比）",
            f"占比平均覆盖 {'、'.join(f'{kind} {n} 个' for kind, n in item['n_models'].items())} (子模型, 种子, 折)；Top-15 合计 {pct(item['top_share'])}，"
            f"其中 {n_extended} 维扩展特征里的 {item['n_extended_in_top']} 个；全部 {n_extended} 维扩展特征的合计占比 {pct(item['extended_share'])}。"
            + ("本轮只选入 btc_rel / cs_rank / basis 三组，没有 micro_5m（规格书 2.3）。" if code != "P13_F3" else "阶段十三-A 的全 4 组，其中 micro_5m 6 维。")
            + "LightGBM 是分裂增益占比；CatBoost 没有 gain 接口，取它自己的 `PredictionValuesChange` 占比（两者来源不同，跨子模型的平均只作定性参考）；"
            "缺失原样留 NaN 的特征（BTC 窗口不合格 / 扩展面板没有记录）占比天然偏低。",
            ["排名", "特征", "维度组", "平均占比", *(f"{kind} 占比" for kind in kinds)], rows,
        ))
    return blocks


def _p13a2_surgery_sections(data: dict[str, Any]) -> list[Block]:
    facts, rows = data["facts"], []
    for code in data["codes"]:
        run = data["runs"][code]
        upgrade = run["upgrade"]
        rolling, tiers = run["rolling_fit_months"], run["tier_weights"]
        extended = upgrade["extended_features"]
        entry, exit_ = facts["thresholds"][code]["entry_thresh"], facts["thresholds"][code]["exit_thresh"]
        zscore = facts["signal_modes"][code] == "cs_zscore"
        rows.append([
            code, _p13a2_stage(code),
            f"滑动 {rolling} 个自然月" if rolling else f"扩张窗（{run['fold_rows'][0]['fit_start'][:10]} 起，逐折只增不减）",
            f"交易池 {tiers['trade_pool']:g} / 扩展池 {tiers['extra_pool']:g}" if tiers else DASH,
            DASH if not extended else (
                f"{extended['n_extended']} 维（btc_rel 4 / cs_rank 6 / basis 4）" if run["feature_groups"] else f"{extended['n_extended']} 维（全部 4 组，含 micro_5m 6）"
            ),
            upgrade["label_mode"], run["kind"], facts["signal_modes"][code],
            f"abs(z) > {entry:.2f}σ" if zscore else f"±{entry:.4%}", f"abs(z) < {exit_:.2f}σ" if zscore else f"±{exit_:.4%}",
        ])
    note = (
        "六场共用：同一份开发验证面板、21 折切分、3 组不重叠 3 种子集成、5 档成本、Top-20 交易池、24H 决策、`mtm` 状态、净敞口上限 0.20、"
        "组合波动目标 0.15、8 bps 资金费过滤与 `rebalance_deadband` 0.03。受控增量（规格书第 3 节）：`P13A2_S1` = `P13_F1` + 滑动窗 + 分层加权；"
        "`P13A2_S2` = `P13A2_S1` + 精简 14 维扩展特征 + 截面 Z-score 门槛；`P13A2_S3` = `P13A2_S2` + 排序高斯标签 + 双树集成。"
        "`cs_demean` 场的门槛是单时点去均值后预测的绝对门槛，`cs_zscore` 场的门槛是同一截面内 Z-score 的 σ 倍数。"
    )
    expanding, sliding = data["runs"]["P13_F1"]["fold_rows"], data["runs"]["P13A2_S1"]["fold_rows"]
    members = list(data["runs"]["P13A2_S1"]["tier_folds"].values())
    fold_rows, truncated = [], 0
    for wide, roll in zip(expanding, sliding, strict=True):
        k = int(wide["fold_id"])
        fits = [table[k]["n_fit"] for table in members]
        shares = [table[k]["tier_counts"]["fit_extra"] / table[k]["n_fit"] for table in members]
        truncated += roll["fit_start"] == wide["fit_start"]
        fold_rows.append([
            str(int(wide["fold_id"]) + 1), f"{wide['test_start'][:10]} ~ {wide['test_end'][:10]}", wide["fit_start"][:10], roll["fit_start"][:10],
            _p13a2_range(fits, lambda v: f"{v:,}"), _p13a2_range(shares, lambda v: f"{v:.1%}"),
        ])
    return [
        ("6a. 三点手术的受控增量（六场开关登记，全部取自入库汇总）", note,
         ["实验", "阶段", "拟合段训练窗", "训练池分层权重（拟合与早停同权）", "扩展特征（在 28 维之上）", "标签", "模型", "信号", "开仓 / 反手门槛", "维持门槛"], rows),
        (
            "6b. 逐折拟合段：扩张窗与 24 个月滑动窗的拟合段起点",
            f"滑动窗的拟合段起点 = max(folds.fit_start, val_start − 24 个自然月)；前 {truncated} 折历史不足 24 个月，截断在 folds.fit_start。"
            "拟合段右端（val_start − 24h Purge）、验证段与测试段在两种训练窗下完全相同（逐折分区与 folds 配置逐行核对过）。"
            "后两列取 `P13A2_S1` 的逐 (集成组成员, 折) 登记：拟合段样本数在 9 个成员之间的最小 ~ 最大，扩展池样本占比（只在 Top-50 训练扩展池里、"
            "不在当月 Top-20 交易池里的样本 ÷ 拟合段样本）同样跨成员取最小 ~ 最大。",
            ["折", "测试窗", "拟合段起点（扩张窗：P13 三场）", "拟合段起点（滑动 24 个月：A2 三场）", "拟合段样本数（S1，成员间）", "扩展池样本占比（S1，成员间）"],
            fold_rows,
        ),
    ]


def _p13a2_range(values: list[float], render) -> str:
    """跨成员的「最小 ~ 最大」；各成员取值相同（样本表在成员之间共用）时只写一个数。"""
    low, high = min(values), max(values)
    return render(low) if low == high else f"{render(low)} ~ {render(high)}"


def p13a2_check_text(key: str, check: dict[str, Any]) -> str:
    value = check["value"]
    if key == "gate_1":
        return GATE_1_LABELS.get(str(value), str(value))
    if key == "luna_loss_cut":
        return DASH if value is None else f"减亏 {pct(value)}"
    if key == "sharpe_gain":
        return _signed(value, lambda v: fmt(v, 3))
    return fmt(value, 3) if key in ("recent_sharpe", "seed_range", "corr") else fmt(value, 1)


def _p13a2_verdict_sections(data: dict[str, Any]) -> list[Block]:
    promotion, base = data["promotion"], data["promotion"]["base"]
    rows = [
        [code, f"{promotion['candidates'][code]['n_passed']} / 7", "**提名**" if promotion["candidates"][code]["nominated"] else "不提名"]
        for code in P13A2_CANDIDATES
    ]
    detail = []
    for number, (key, label) in enumerate(P13A2_CHECKS, start=1):
        cells = []
        for code in P13A2_CANDIDATES:
            check = promotion["candidates"][code]["checks"][key]
            cells.append(f"{_p13_mark(check['passed'])} {p13a2_check_text(key, check)}")
        detail.append([str(number), label, *cells])
    base_cells = (
        f"P13_BASE：0.08% 档中位净夏普 {fmt(base['sharpe'], 3)}（提升 +0.15 即 ≥ {fmt((base['sharpe'] or 0.0) + P13A2_PROMOTION['sharpe_gain'], 3)}）、"
        f"2023-12 ~ 2026-05 子时代中位净夏普 {fmt(base['recent_sharpe'], 3)}、夏普极差 {fmt(base['spread'], 3)}、年化换手 {fmt(base['turnover'], 1)}、"
        f"LUNA 切片净收益 {pct(base['luna_return'])}"
    )
    return [
        ("7a. 事前登记晋级判定（规格书第 4 节）", "七项须同时满足才提名进入 Phase 14 半年盲测；判定只用未四舍五入的入库数值。" + base_cells + "。",
         ["候选", "通过项数", "结论"], rows),
        (
            "7b. 逐项判定",
            "第 2 项：子时代切片夏普 = 第 2 节第三段时代的切片净夏普（切片首日的净值记 1）在 3 个集成组上的中位数。第 4 项：减亏比例 = "
            "(候选切片净收益 − P13_BASE 切片净收益) ÷ abs(P13_BASE 切片净收益)；P13_BASE 在 LUNA 切片没有亏损时该项无法判定、按不通过处理。"
            "第 6 项取重叠窗上跨组中位 ρ 的绝对值（本地规则明细缺失时无法判定）。第 7 项取调用方如实告知的 Gate 1 结论；封存部分由六场的配置快照"
            "与样本外窗口逐场核对——任何一场的数据右端不在 2026-06-01 之前就直接报错，出不了这份报告。",
            ["项", "标准", *P13A2_CANDIDATES], detail,
        ),
    ]


def _p13a2_signal_section(data: dict[str, Any]) -> Block:
    rows = []
    for code in P13A2_ZSCORE_RUNS:
        facts = data["signals"][code]
        if facts is None:
            rows.append([code, DASH, DASH, DASH, DASH, DASH, DASH, DASH])
            continue
        for group, block in facts["groups"].items():
            rows.append([code, group, str(block["n_timestamps"]), str(block["min_members"]), f"{block['min_sigma']:.3e}", str(block["n_degenerate"]),
                         fmt(block["max_abs_z"], 3), str(block["n_active"])])
    known = [facts for facts in data["signals"].values() if facts]
    how = (
        "只读本地样本外预测（`outputs/<run_id>/predictions_<组>.parquet`，基准档与各压力档共用同一份预测），按与状态机相同的口径统计："
        "成员数 = 同一决策时点内交易池的有效预测个数；截面标准差 = 这些预测的样本标准差（ddof=1）；退化时点 = 成员数 < "
        f"{bt.CS_ZSCORE_MIN_MEMBERS} 或截面标准差 ≤ {bt.CS_ZSCORE_STD_FLOOR:g} 的决策时点（不进入状态机、旧仓顺延）；可开仓时点 = 最大 abs(z) > "
        f"开仓门槛 {P13A2_THRESHOLDS['entry_thresh']:.2f} 的决策时点数（z 是同一截面内的 Z-score）。"
    )
    if not known:
        note = how + " 本地样本外预测缺失，无法统计。"
    else:
        degenerate = sum(facts["n_degenerate"] for facts in known)
        note = how + (
            f"两场全部集成组的决策时点里退化分支一次都没有触发（0 个；成员数最少 {min(facts['min_members'] for facts in known)}、截面标准差最小 "
            f"{min(facts['min_sigma'] for facts in known):.3e}）：规格书 2.4 写的退化截面（信号记 0.0、已持仓按维持门槛自然离场）与本模块复用的"
            "阶段十二-A `cs_zscore` 实现（退化时点跳过状态机、旧仓顺延；标准差下限 1e-8 对规格书的 1e-12）在这份预测上不可达，两处字面差异不影响"
            "任何一个数值——**口径说明，请研发团队确认**。"
            if degenerate == 0 else
            f"两场共有 {degenerate} 个决策时点落进了退化分支：规格书 2.4（信号记 0.0、已持仓按维持门槛自然离场）与复用的阶段十二-A `cs_zscore` 实现"
            "（跳过状态机、旧仓顺延；标准差下限 1e-8 对规格书的 1e-12）在这些时点上的处置不同——**口径说明，请研发团队确认**。"
        ) + "本地明细缺失的行记 -。"
    return ("8. 截面 Z-score 的退化分支核对（P13A2_S2 / P13A2_S3；只描述，不进入任何判定）", note,
            ["实验", "集成组", "决策时点数", "成员数最少", "截面标准差最小", "退化时点数", "最大 abs(z)", "可开仓时点数"], rows)


def _p13a2_flat_section(data: dict[str, Any]) -> Block:
    rows = []
    for code in data["codes"]:
        facts = data["flat"].get(code)
        if facts is None:
            rows.append([code, DASH, DASH, DASH, DASH, DASH])
            continue
        share = facts["flat_hour_share"]
        rows.append([
            code, f"{pct(share['median'])} [{pct(share['min'])}, {pct(share['max'])}]", _month_ranges(facts["no_fill_months_any"]),
            _month_ranges(facts["no_fill_months_all"]), "、".join(facts["below_entry_folds"]) or DASH, "、".join(facts["early_stop_folds"]) or DASH,
        ])
    return (
        "9. 空仓月份与早停折（基准档；只描述，不进入任何判定）",
        "空仓小时 = 本地逐小时账本里多头与空头持仓数都为 0 的小时；没有成交的月份 = 样本外窗内该月一次成交都没有。预测整折低于开仓门槛 = "
        "本地样本外预测在某一折内的信号最大绝对值小于开仓 / 反手门槛（`cs_demean` 场是单时点去均值后的预测，`cs_zscore` 场是截面 Z-score；"
        "状态机不开新仓，旧仓随后按维持门槛离场）；早停折 = 全体成员的最佳提升轮都不超过 "
        f"{P13_EARLY_STOP_ROUNDS}。早停后只剩很少提升轮的折里预测幅度塌到门槛以下，AI 腿会整月空仓——全窗的净夏普、换手与种子组夏普极差都要连同"
        "这段空仓一起读；规格书第 4 节第 5 项的 90.0× 上限注明是「扣除旧基线 21% 空仓假象后的真实合理上限」。本地明细缺失的场记 -。",
        ["实验", "空仓小时占比（跨组中位 [min, max]）", "任一集成组没有成交的月份", "全部集成组都没有成交的月份", "预测整折低于开仓门槛的测试窗",
         "早停折的测试窗"], rows,
    )


def _p13a2_coverage_section(data: dict[str, Any]) -> Block:
    coverage, columns = data["aux_coverage"], [name for name, _ in P13_AUX_COLUMNS]
    reference = data["importance"].get("P13_F3")
    micro_in_top = None if reference is None else sum(row["group"] == "5m 微结构" for row in reference["top"])
    if coverage is None:
        rows: list[list[str]] = []
        note = f"本地扩展面板 `{P13_AUX_DIR}` 不在，无法统计 5m 微结构列的覆盖。"
    else:
        rows = [
            [name, fmt(block["n_rows"], 0), *(DASH if block[column] is None else pct(block[column]) for column in columns)]
            for name, block in coverage.items()
        ]
        first = coverage[P13_ERAS[0][0]]
        sparse = [(column, first[column] or 0.0) for column in columns if (first[column] or 0.0) < P13_AUX_SPARSE]
        note = (
            "按面板全部 (合约, 小时) 行计算（不看币池与决策时钟），只用来说明缺失从哪里来，不进入任何判定：这些列来自 Binance 的 5m metrics "
            "归档，更早的月份没有记录。阶段十三-A 的 `P13_F2` / `P13_F3` 把它们原样留 NaN 交给树模型"
            + (f"，`P13_F3` 的特征重要性 Top-15 里 micro_5m 有 {micro_in_top} 个" if micro_in_top is not None else "")
            + "；本轮规格书 2.3 据此把三点手术的扩展特征收缩到 btc_rel / cs_rank / basis 三组 14 维（`P13A2_S2` / `P13A2_S3`），三场手术里"
            "没有任何一场读这 6 维。第一段时代里非空占比不足 " + pct(P13_AUX_SPARSE) + " 的列："
            + ("、".join(f"`{column}`（{pct(share)}）" for column, share in sparse) if sparse else "无") + "——比较三段时代时要把这一点考虑进去。"
            "**口径说明，请研发团队确认**。"
        )
    return (
        "10. 5m 微结构特征的覆盖（扩展面板各时代内的非空占比；本轮三场都没有选入）", note,
        ["时代", "面板行数", *(f"`{column}` → {feature}" for column, feature in P13_AUX_COLUMNS)], rows,
    )


def _p13a2_note_section(data: dict[str, Any]) -> Block:
    truncated = sum(
        roll["fit_start"] == wide["fit_start"]
        for roll, wide in zip(data["runs"]["P13A2_S1"]["fold_rows"], data["runs"]["P13_F1"]["fold_rows"], strict=True)
    )
    rows = [
        ["窗口性质", data["window_note"]],
        ["cs_zscore 的退化截面", "规格书 2.4：成员 < 4 或标准差 ≤ 1e-12 时该时点信号记 0.0（不新开仓，已持仓按维持门槛自然离场）。实现复用阶段十二-A "
         "已入库、有测试锁定的 `cs_zscore`（标准差下限 1e-8；退化时点不进入状态机、旧仓顺延）。第 8 节按入库预测逐时点核对退化分支是否触发"
         "——**口径说明，请研发团队确认**。"],
        ["cs_zscore 的成员集合", "规格书 2.4 写「当月 Top-20 交易池内有有效预测值的合约集合」；样本外预测本来就只对 Top-20 交易池出，Z-score 的成员就是"
         "该决策时点交易池内的全部有效预测（与 `cs_demean` 的成员口径相同）。"],
        ["与 T3_ASVOL 的相关性", "没有一份贯穿 21 折开发窗的 T3_ASVOL 逐日净值（入库运行从 2023-12-01 起），相关性只在它与六场运行的重叠窗"
         "（2023-12 ~ 2026-05）上计算；规格书第 4 节第 6 项写的重叠窗正是这一段。同一套规则在早期历史盲测窗上的单跑是联合层产物，独立 AI 线的"
         "隔离锁不允许本模块读它，所以没有拿它充当早段的参照。"],
        ["晋级标准第 2 项", "「2023-12 ~ 2026-05 子时代中位净夏普」读作第 2 节三段时代的第三段：切片内日收益的夏普（切片首日的净值记 1）在 3 个"
         "集成组上的中位数——**口径说明，请研发团队确认**。"],
        ["晋级标准第 5 项", "「年化单边换手 ≤ 90.0×」是规格书给的绝对上限（基准档月度单边换手 × 12，跨组中位数），与阶段十三-A 的 1.15 × P13_BASE "
         "相对口径不同。"],
        ["分层加权的实现", "权重按样本所在月份的因果币池判定（Top-20 交易池成员 1.0、只在 Top-50 训练扩展池里的 0.3），拟合段与早停验证段同权；"
         "LightGBM 走 `sample_weight` / `eval_sample_weight`，CatBoost 走 `sample_weight` 与 `Pool(..., weight=)`（CatBoost 的 Pool 把特征、标签与"
         "权重存成 float32，是库的行为）。汇总里的 `val_loss` 仍是不加权的 Huber 验证损失（跨场可比），加权后的另记 `val_loss_weighted`。"],
        ["滑动窗的自然月", f"「val_start − 24 个自然月」按日历月减法（共享底座 `add_months`），目标月没有这一天时取月末；前 {truncated} 折历史不足 24 个月，"
         "截断在 folds.fit_start（2020-07-01），见 6b。"],
        ["CatBoost 的 gain 占比", "CatBoost 没有 gain 接口，取 `PredictionValuesChange` 的占比代替；与 LightGBM 的分裂增益来源不同。"],
        ["崩盘防线的撤销顺延指令", "锁定的 24H 决策 + 24h 缺线作废下，顺延的建腿指令活不到下一个决策点，`cancel_pending` 分支实际不触发（测试在放宽缺线作废的场景里覆盖了它）。"],
        ["参照场的性质", "`P13_BASE` / `P13_F1` / `P13_F3` 是阶段十三-A 已入库的运行，只作参照；晋级判定的唯一参照是 `P13_BASE`（规格书第 4 节）。"],
    ]
    return ("11. 口径说明", "", ["项目", "说明"], rows)


def p13a2_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = _p13_main_sections(data) + _p13_era_sections(data) + _p13a2_crash_section(data) + _p13a2_corr_section(data)
    blocks += _p13a2_importance_sections(data) + _p13a2_surgery_sections(data) + _p13a2_verdict_sections(data)
    blocks += [_p13a2_signal_section(data), _p13a2_flat_section(data), _p13a2_coverage_section(data), _p13a2_note_section(data)]
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return _NEGATIVE_ZERO.sub("0.00", "\n".join(lines))



# ======================================================================================
# 阶段十四-G2 第二代 AI 量化研究横向对比（docs/PHASE14_G2_SPEC.md 第 5 节；入口 scripts/compare_phase14_g2.py）
# ======================================================================================
# 只读入库汇总与本地明细，不重跑、不重训、不调参。六场核心格（G2-0 / G2-D / G2-S / G2-P / G2-PD + 影子 G2-D_F1）的
# 日收益就在入库汇总里；与 T3_ASVOL 的相关性读它的本地逐日净值（读前与入库汇总交叉核对，口径与阶段十三-A 相同）；D1 的
# 被拦截 / 新增开仓归因读各场本地的基准档成交明细与样本外预测；F1 2×2 的四场复用已有入库运行。晋级判定只看规格书第 5 节。
P14_OUT_DIR = "reports/indep_ai/phase14_g2_eval"
P14_RUNS: tuple[tuple[str, str], ...] = (  # 六场核心格（含影子对照 G2-D_F1）
    ("G2-0", "p13a_base"), ("G2-D", "p14_g2_d"), ("G2-S", "p14_g2_s"), ("G2-P", "p14_g2_p"), ("G2-PD", "p14_g2_pd"),
    ("G2-D_F1", "p14_g2_d_f1"),
)
P14_F1_RUNS: tuple[tuple[str, str], ...] = (  # F1 混淆变量 2×2（训练池 Top-20 / Top-50 × 崩盘防线 关 / 开）
    ("P13_BASE", "p13a_base"), ("P14_F1_TOP20_GUARD", "p14_f1_top20_guard"), ("P13_F1", "p13a_f1_pool_guard"),
    ("P14_F1_TOP50_NOGUARD", "p14_f1_top50_noguard"),
)
P14_BASE = "G2-0"
P14_CANDIDATES: tuple[str, ...] = ("G2-D", "G2-S", "G2-P", "G2-PD")  # 不含 crash_guard 的纯 G2 候选（规格书 5.2）
P14_SHADOW = "G2-D_F1"
P14_SHADOW_BASE = "P13_F1"
P14_RECENT = P13_ERAS[2][0]  # 晋级标准第 2 项的子时代：2023-12 ~ 2026-05
P14_LUNA = "LUNA"
P14_PROMOTION: dict[str, float] = {"sharpe_gain": 0.15, "recent_sharpe": 0.80, "turnover_max": 90.0, "abs_corr": 0.20, "luna_loss_cut": 0.40}
P14_BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}  # 规格书 5.1 锁定的重采样口径
P14_CAL_LOCKED: dict[str, Any] = {"beta_min": 0.0, "beta_max": 2.0, "min_days": 60, "min_samples": 600, "hour": 0}  # 规格书 3.1 锁定值
P14_MLP_PARAMS_LOCKED: dict[str, Any] = {
    "hidden1": 96, "hidden2": 64, "dropout": 0.20, "lr": 1e-3, "weight_decay": 1e-3, "batch_size": 256, "max_epochs": 30,
    "patience": 6, "grad_clip": 1.0, "smooth_l1_beta": 1.0, "aux_weight": 0.25, "device": "auto",
}
P14_N_PARAMS: dict[str, int] = {"mlp_single": 9377, "mlp_multitask": 9637}
P14_VERIFY_RUN_IDS: dict[str, str] = {  # 第 7 项只读验证（候选预测 + crash_guard，零重训）的 run_id；只在核心六项通过后才会存在
    "G2-D": "p14_g2_d_guard", "G2-S": "p14_g2_s_guard", "G2-P": "p14_g2_p_guard", "G2-PD": "p14_g2_pd_guard",
}
P14_CHECKS: tuple[tuple[str, str], ...] = (  # 规格书 5.2 的六项核心标准（顺序即 1 ~ 6）+ 5.3 第 7 项的展示位置
    ("sharpe_gain", "21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +0.15"),
    ("recent_sharpe", "2023-12 ~ 2026-05 子时代 0.08% 档中位净夏普 ≥ 0.80"),
    ("seed_range", "种子组净夏普极差（max − min）低于 G2-0"),
    ("turnover", "年化单边换手 ≤ 90.0×"),
    ("corr", "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）"),
    ("gate_1", "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过"),
)
P14_SEVEN_LABEL = "LUNA 崩盘防御（判胜出候选叠加 crash_guard 的只读验证：LUNA 较 G2-0 减亏 ≥ 40%）"


def _daily_total(returns: Any) -> float:
    values = np.asarray(returns, dtype=float)
    return float(np.prod(1.0 + values) - 1.0) if values.size else 0.0


def _block_totals(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """循环区块重采样样本上的复利净收益（每条序列一个重采样样本 = 一个 ``[n]`` 下标行）。"""
    return np.prod(1.0 + values[index], axis=1) - 1.0


def _paired_boot(
    left: dict[str, tuple[list[str], list[float]]], right: dict[str, tuple[list[str], list[float]]], *, metric: str,
    block_days: int = BLOCK_DAYS, n_boot: int = BOOT_B, seed: int = BOOT_SEED, confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """两条策略（各若干重复单元/集成组）的日收益对齐到共同日期，共用同一组循环区块重采样，统计量是「左侧重复单元中位数 −
    右侧重复单元中位数」：``metric`` 为 ``sharpe`` 时逐重采样样本重算净夏普（日线 365 天年化），为 ``total_return`` 时取
    重采样路径的复利净收益。90% 置信区间取分布的 5% / 95% 分位；点估计是原始序列的对应统计量之差（与入库汇总同一口径）。"""
    left_seeds, right_seeds = sorted(left), sorted(right)
    if not left_seeds or not right_seeds:
        raise ValueError("两侧都要有至少一个重复单元的日收益序列")
    source = {f"left:{name}": left[name] for name in left_seeds}
    source.update({f"right:{name}": right[name] for name in right_seeds})
    names = list(source)
    _, aligned = align_series(source)
    n, cut = aligned[names[0]].size, len(left_seeds)
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    if metric == "sharpe":
        per_sample = np.vstack([_block_sharpes(aligned[name], index, n_boot) for name in names])
        point_of = lambda values: float(bt.sharpe_of(values))  # noqa: E731
    elif metric == "total_return":
        per_sample = np.vstack([_block_totals(aligned[name], index) for name in names])
        point_of = _daily_total
    else:
        raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    diff = np.median(per_sample[:cut], axis=0) - np.median(per_sample[cut:], axis=0)
    bounds = _interval(diff, (1.0 - confidence) / 2.0)
    left_point = float(np.median([point_of(aligned[name]) for name in names[:cut]]))
    right_point = float(np.median([point_of(aligned[name]) for name in names[cut:]]))
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "metric": metric, "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence,
        "n_series": len(names), "left": left_point, "right": right_point, "point": left_point - right_point,
        "ci_low": low, "ci_high": high, "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
        "uncertain": not (low is not None and high is not None and (low > 0.0 or high < 0.0)),
    }


def _fill_entries(root: Path, run_id: str, group: str) -> pl.DataFrame | None:
    """基准档成交明细里的开仓 / 反手事件（每个决策日同一合约至多一笔）：时间归到 UTC 当日 00:00、方向取 qty_delta 符号。"""
    path = root / DETAILS_DIR / run_id / f"fills_base_{group}.csv"
    if not path.exists():
        return None
    frame = pl.read_csv(path, schema_overrides={"time": pl.Datetime("ms", "UTC")})
    entries = frame.filter(pl.col("kind").is_in([bt.OPEN, bt.REVERSE]))
    return entries.select(
        pl.col("time").dt.date().cast(pl.Datetime("ms", "UTC")).alias("timestamp"), "symbol", "kind",
        pl.when(pl.col("qty_delta") < 0).then(pl.lit(-1, dtype=pl.Int32)).otherwise(pl.lit(1, dtype=pl.Int32)).alias("direction"),
        "notional", "weight",
    )


def _entry_stats(frame: pl.DataFrame, fee_two_way: float) -> dict[str, Any]:
    """一组成交事件的方向 × 未来 24H 含资金费收益（``frame`` 已带 direction / kind / y_true）：拦下的亏损 vs 错过的盈利。"""
    gross = (frame["direction"].cast(pl.Float64) * frame["y_true"]).to_numpy().astype(float)
    finite = np.isfinite(gross)
    gross = gross[finite]
    directions = frame["direction"].to_numpy()[finite]
    kinds = frame["kind"].to_numpy()[finite]
    if not gross.size:
        return {"n": 0, "n_open": 0, "n_reverse": 0, "n_long": 0, "n_short": 0, "gross_mean": None, "gross_median": None,
                "net_mean": None, "win_rate": None, "n_loss": 0, "loss_mean": None, "loss_sum": None, "n_profit": 0, "profit_mean": None,
                "profit_sum": None}
    loss = gross < 0.0
    profit = gross > 0.0
    return {
        "n": int(gross.size), "n_open": int((kinds == bt.OPEN).sum()), "n_reverse": int((kinds == bt.REVERSE).sum()),
        "n_long": int((directions > 0).sum()), "n_short": int((directions < 0).sum()),
        "gross_mean": float(gross.mean()), "gross_median": float(np.median(gross)), "net_mean": float(gross.mean() - fee_two_way),
        "win_rate": float(profit.mean()), "n_loss": int(loss.sum()), "loss_mean": float(gross[loss].mean()) if loss.any() else None,
        "loss_sum": float(gross[loss].sum()) if loss.any() else 0.0, "n_profit": int(profit.sum()),
        "profit_mean": float(gross[profit].mean()) if profit.any() else None, "profit_sum": float(gross[profit].sum()) if profit.any() else 0.0,
    }


def _blocked_added(
    left: pl.DataFrame, right: pl.DataFrame, truth: pl.DataFrame | None, *, fee_two_way: float,
) -> dict[str, Any]:
    """``left``（D0）与 ``right``（D1）的基准档开仓 / 反手事件按 (决策日, 合约) 集合求差：``blocked`` = 只在 D0 的、``added`` = 只在 D1 的。"""
    l_keys = {(row[0], row[1]) for row in left.select("timestamp", "symbol").iter_rows()}
    r_keys = {(row[0], row[1]) for row in right.select("timestamp", "symbol").iter_rows()}
    l_kind = {(row[0], row[1]): row[2] for row in left.select("timestamp", "symbol", "kind").iter_rows()}
    r_kind = {(row[0], row[1]): row[2] for row in right.select("timestamp", "symbol", "kind").iter_rows()}
    out: dict[str, Any] = {"n_left": len(l_keys), "n_right": len(r_keys), "n_common": len(l_keys & r_keys),
                           "n_kind_switch": sum(1 for key in l_keys & r_keys if l_kind[key] != r_kind[key])}
    for name, keys, src in (("blocked", sorted(l_keys - r_keys), left), ("added", sorted(r_keys - l_keys), right)):
        if not keys:
            out[name] = {"n": 0}
            continue
        df = pl.DataFrame(keys, schema=["timestamp", "symbol"], orient="row").with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        joined = df.join(src.select("timestamp", "symbol", "kind", "direction"), on=["timestamp", "symbol"], how="left")
        if truth is not None:
            joined = joined.join(truth.select("timestamp", "symbol", "y_true"), on=["timestamp", "symbol"], how="left")
        else:
            joined = joined.with_columns(pl.lit(None, dtype=pl.Float64).alias("y_true"))
        joined = joined.filter(pl.col("direction").is_not_null() & pl.col("y_true").is_not_null() & pl.col("y_true").is_finite())
        out[name] = _entry_stats(joined, fee_two_way)
        out[name]["n_missing_truth"] = int(len(keys) - joined.height)
    return out


def p14_attribution(root: Path, code_left: str, code_right: str, run_left: str, run_right: str, groups: tuple[str, ...]) -> dict[str, Any] | None:
    """D1 专项归因（规格书 3.2）：相对 D0 的被拦截交易（拦下的亏损 vs 错过的盈利）与新增开仓的笔数和未来 24H 损益。

    读两场本地的基准档成交明细 ``outputs/<run_id>/fills_base_<组>.csv`` 与 D0 的样本外预测
    ``outputs/<run_id>/predictions_<组>.parquet``（D1 复用的是同一份预测，真实 24H 含资金费收益相同）。任何一组缺文件时该组记
    None、全部缺失时整节返回 None（如实标注缺失，绝不反推）。未来 24H 损益 = 事件方向 × 真实 24H 含资金费收益；净损益再扣
    0.08% 双边费（0.16%）。只按事件计数（同一合约同一决策日至多一笔，不分持仓权重大小）。"""
    per_group: dict[str, Any] = {}
    fee_two_way = 2.0 * 0.0008  # 0.08% 基准档双边费（规格书 2.1 的「扣 0.08% 双边费后」）
    for group in groups:
        left, right = _fill_entries(root, run_left, group), _fill_entries(root, run_right, group)
        pred_path = root / DETAILS_DIR / run_left / f"predictions_{group}.parquet"
        if left is None or right is None or not pred_path.exists():
            per_group[group] = None
            continue
        truth = pl.read_parquet(pred_path, columns=["timestamp", "symbol", "y_true"])
        per_group[group] = _blocked_added(left, right, truth, fee_two_way=fee_two_way)
    if any(block is None for block in per_group.values()):
        return None if all(block is None for block in per_group.values()) else {"complete": False, "groups": per_group}

    def pooled(key: str) -> dict[str, Any]:
        block = [per_group[g][key] for g in groups]
        if not any(item["n"] for item in block):
            return {"n": 0}
        total = sum(item["n"] for item in block)
        result: dict[str, Any] = {"n": int(total)}
        for field in ("n_open", "n_reverse", "n_long", "n_short", "n_loss", "n_profit"):
            result[field] = int(sum(item.get(field, 0) for item in block))
        for field in ("loss_sum", "profit_sum"):
            result[field] = float(sum(item.get(field, 0.0) or 0.0 for item in block))
        for field in ("gross_mean", "gross_median", "net_mean", "win_rate", "loss_mean", "profit_mean"):
            weighted = [item.get(field) for item in block if item.get(field) is not None and item.get("n")]
            result[field] = float(np.median(weighted)) if weighted else None
        return result

    returned = {
        "left": code_left, "right": code_right, "left_run": run_left, "right_run": run_right, "complete": True,
        "fee_two_way": fee_two_way, "groups": per_group,
        "blocked": pooled("blocked"), "added": pooled("added"),
        "summary": {
            "n_left": int(sum(per_group[g]["n_left"] for g in groups)), "n_right": int(sum(per_group[g]["n_right"] for g in groups)),
            "n_common": int(sum(per_group[g]["n_common"] for g in groups)), "n_kind_switch": int(sum(per_group[g]["n_kind_switch"] for g in groups)),
        },
    }
    return returned


def _causal_vol_scaled(returns: np.ndarray, target_vol: float, *, lookback: int = 20, min_days: int = 15, scale_min: float = 0.25,
                       scale_max: float = 2.0) -> np.ndarray:
    """因果历史波动率缩放（只读对照）：第 d 天的权重只用第 d − 1 天及之前已实现的日收益（回看 ``lookback`` 天，至少 ``min_days``
    天；前 ``min_days − 1`` 天权重记 1），``w = clip(target_vol / (std_prev × sqrt(365)), scale_min, scale_max)``，样本标准差为 0 时
    权重记 1。无任何未来信息；``scale_max = 2.0`` 是展示缩放上限（口径说明）。"""
    values = np.asarray(returns, dtype=float)
    out = values.copy()
    for k in range(len(values)):
        if k < min_days:
            continue
        window = values[max(0, k - lookback):k]
        window = window[np.isfinite(window)]
        if window.size < min_days:
            continue
        sigma = float(np.std(window, ddof=1))
        if sigma <= 0.0:
            continue
        weight = float(np.clip(target_vol / (sigma * math.sqrt(365.0)), scale_min, scale_max))
        out[k] = values[k] * weight
    return out


def p14_equal_risk(model_base: dict[str, Any], model_d1: dict[str, Any]) -> dict[str, Any]:
    """D1 显著降低年化波动时的只读等风险对照（规格书 3.2）：同一批日期上比较 G2-0 / D1 的 (a) 原始序列、(b) 把 D1 日收益按
    「基准年化波动 ÷ D1 年化波动」的常数比例放大到同一风险刻度（夏普不变，只把收益换到同一刻度）、(c) 两条序列各自做因果历史
    波动率缩放（20 天回看 / 至少 15 天 / 权重截断 [0.25, 2.0]，目标年化波动 15% —— 阶段十锁定的组合波动目标）后的统计。"""
    groups = [str(g) for g in model_d1["seeds"]]
    per_group: dict[str, Any] = {}
    causal_base: dict[str, Any] = {}
    causal_d1: dict[str, Any] = {}
    for group in groups:
        dates, r0 = model_base["daily"][group]
        dates1, r1 = model_d1["daily"][group]
        table = {day: value for day, value in zip(dates, r0, strict=True)}
        pairs = [(day, table[day], value) for day, value in zip(dates1, r1, strict=True) if day in table]
        d = [p[0] for p in pairs]
        a = np.asarray([p[1] for p in pairs], dtype=float)
        b = np.asarray([p[2] for p in pairs], dtype=float)
        vol0 = float(np.std(a, ddof=1) * math.sqrt(365.0))
        vol1 = float(np.std(b, ddof=1) * math.sqrt(365.0))
        k = (vol0 / vol1) if vol1 > 0 else 1.0
        scaled = b * k
        per_group[group] = {
            "n_days": len(d), "vol_base": vol0, "vol_d1": vol1, "vol_ratio": (vol1 / vol0) if vol0 > 0 else None,
            "total_return_base": _daily_total(a), "total_return_d1": _daily_total(b),
            "sharpe_base": float(bt.sharpe_of(a)), "sharpe_d1": float(bt.sharpe_of(b)),
            "constant_scale": k, "scaled_total_return_d1": _daily_total(scaled),
            "scaled_ann_return_d1": float(np.mean(scaled) * 365.0),
        }
        cb = _causal_vol_scaled(a, 0.15)
        cd = _causal_vol_scaled(b, 0.15)
        causal_base[group] = {"n_days": len(d), "total_return": _daily_total(cb), "sharpe": float(bt.sharpe_of(cb)),
                              "ann_vol": float(np.std(cb, ddof=1) * math.sqrt(365.0))}
        causal_d1[group] = {"n_days": len(d), "total_return": _daily_total(cd), "sharpe": float(bt.sharpe_of(cd)),
                            "ann_vol": float(np.std(cd, ddof=1) * math.sqrt(365.0))}

    def median(block: dict[str, Any], key: str) -> float | None:
        values = [block[g][key] for g in groups if block[g].get(key) is not None]
        return float(np.median(values)) if values else None

    ratios = [per_group[g]["vol_ratio"] for g in groups if per_group[g]["vol_ratio"] is not None]
    vol_ratio_median = float(np.median(ratios)) if ratios else None
    return {
        "groups": per_group, "vol_ratio_median": vol_ratio_median, "vol_reduced": bool(vol_ratio_median is not None and vol_ratio_median <= 0.90),
        "constant_scale": {
            "sharpe_base": median(per_group, "sharpe_base"), "sharpe_d1": median(per_group, "sharpe_d1"),
            "total_return_base": median(per_group, "total_return_base"), "total_return_d1": median(per_group, "total_return_d1"),
            "scaled_total_return_d1": median(per_group, "scaled_total_return_d1"),
        },
        "causal": {
            "base": {"total_return": median(causal_base, "total_return"), "sharpe": median(causal_base, "sharpe"),
                     "ann_vol": median(causal_base, "ann_vol")},
            "d1": {"total_return": median(causal_d1, "total_return"), "sharpe": median(causal_d1, "sharpe"),
                   "ann_vol": median(causal_d1, "ann_vol")},
        },
    }


def p14_calibration_facts(root: Path, model: dict[str, Any]) -> dict[str, Any] | None:
    """D1 校准登记（规格书 3.1 的单列要求）：逐折 ``beta``（3 个集成组 + 跨组中位数 [min, max]）、冷启动天数 / 样本数与覆盖折。
    没开校准的运行返回 None。"""
    summary = _read_summary(root / AI_DIR / model["run_id"] / "summary.json")
    cal = summary.get("calibration")
    if not cal:
        return None
    units = sorted(cal["by_unit"])
    folds_by = {unit: cal["by_unit"][unit]["by_hour"]["0"]["folds"] for unit in units}
    rows = []
    for k in range(int(cal["n_folds"])):
        betas = [float(folds_by[unit][k]["beta"]) for unit in units]
        rows.append({
            "fold": k, "fold_id": k + 1, "betas": betas, "median": float(np.median(betas)), "min": float(min(betas)), "max": float(max(betas)),
            "n_days_min": int(min(folds_by[unit][k]["n_days"] for unit in units)),
            "n_samples_min": int(min(folds_by[unit][k]["n_samples"] for unit in units)),
        })
    coverage = {unit: sorted(int(k) for k in cal["by_unit"][unit]["by_hour"]["0"]["coverage_folds"]) for unit in units}
    return {
        "params": cal["params"], "hold_hours": int(cal["hold_hours"]), "hours": [int(h) for h in cal["hours"]], "n_folds": int(cal["n_folds"]),
        "units": units, "folds": rows, "coverage_folds": coverage,
        "coverage": {unit: len(folds) for unit, folds in coverage.items()},
    }


def check_p14_runs(models: dict[str, dict[str, Any]], root: Path, *, shadow: bool = False) -> dict[str, Any]:
    """受控实验自洽核对（阶段十四-G2）：窗口 / 折数 / 映射 / 集成分组 / 封存声明 / 开关登记与快照逐项核对，任何一项对不上直接报错。"""
    expected = {  # (模型 kind, 校准 D1 开, 防线开, 复用源)
        "G2-0": ("lgbm", False, False, None), "G2-D": ("lgbm", True, False, "p13a_base"),
        "G2-S": ("mlp_single", False, False, None), "G2-P": ("mlp_multitask", False, False, None),
        "G2-PD": ("mlp_multitask", True, False, "p14_g2_p"), "G2-D_F1": ("lgbm", True, True, "p13a_f1_pool_guard"),
    }
    codes = list(models)
    if len({(m["window"]["oos_start"], m["window"]["oos_end"], m["window"]["n_folds"]) for m in models.values()}) != 1:
        raise ValueError("六场核心格的样本外窗口 / 折数不一致，不能同台对比")
    window = next(iter(models.values()))["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (P13_DEV_START, P13_DEV_END, P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    base_mapping = models["G2-0"]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("signal_mode"), base_mapping.get("weight_state_mode"),
            base_mapping.get("net_exposure_cap"), base_mapping.get("portfolio_vol_target_ann")) != (24, "cs_demean", "mtm", 0.20, 0.15):
        raise ValueError(f"交易映射不是锁定的 24H 决策 + cs_demean + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    details: dict[str, Any] = {"window": dict(window), "kinds": {}, "calibration": {}, "sealed": True, "runs": {}}
    for code in codes:
        want_kind, want_cal, want_guard, want_reuse = expected[code]
        run = models[code]
        if run["kind"] != want_kind:
            raise ValueError(f"{code} 的模型 {run['kind']!r} 不是登记的 {want_kind!r}")
        if run["mapping"] != base_mapping:
            raise ValueError(f"{code} 的交易映射与 G2-0 不一致：{run['mapping']}")
        if [tuple(g["seeds"]) for g in run["ensemble"]["groups"]] != list(P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与锁定的三组不符")
        if (run["funding_filter_block"] or {}).get("cap") != P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值不是沿用的 {P11_FUNDING_CAP}")
        cal_facts = p14_calibration_facts(root, run)
        if (cal_facts is not None) != want_cal:
            raise ValueError(f"{code} 的 D1 校准登记（{'有' if cal_facts else '无'}）与登记的 {want_cal} 不符")
        if cal_facts is not None:
            if cal_facts["params"] != P14_CAL_LOCKED:
                raise ValueError(f"{code} 的 D1 校准常数 {cal_facts['params']} 不是规格书 3.1 锁定的 {P14_CAL_LOCKED}")
            if cal_facts["hours"] != list(bt.PHASE_HOURS) or cal_facts["n_folds"] != P13_N_FOLDS:
                raise ValueError(f"{code} 的 D1 校准登记没有覆盖全部 6 相位 / 21 折")
            if any(cal_facts["coverage"][unit] != P13_N_FOLDS - 1 for unit in cal_facts["units"]):
                raise ValueError(f"{code} 的 D1 校准覆盖折数不是 20 / 21：{cal_facts['coverage']}")
        guard = (run.get("upgrade") or {}).get("crash_guard")
        if (guard is not None) != want_guard:
            raise ValueError(f"{code} 的崩盘防线登记（{'开' if guard else '关'}）与登记的 {want_guard} 不符")
        if guard is not None and {key: guard[key] for key in P13_CRASH_GUARD} != P13_CRASH_GUARD:
            raise ValueError(f"{code} 的崩盘防线阈值不是规格书锁定的 {P13_CRASH_GUARD}")
        reused = run.get("reused_predictions_from")
        if want_reuse is None:
            if reused is not None:
                raise ValueError(f"{code} 应为本场训练（无预测复用），却登记了复用来源 {reused.get('dir')}")
        else:
            if reused is None or Path(str(reused.get("dir", ""))).name != want_reuse:
                raise ValueError(f"{code} 的预测复用来源不是 {want_reuse}：{reused}")
        snapshot = yaml.safe_load((root / AI_DIR / run["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        data = snapshot.get("data") or {}
        if str(data.get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(data.get("end", ""))[:10] != P13_DEV_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if data.get("panel_dir") != "outputs/p13a_dev_panels/panel":
            raise ValueError(f"{run['run_id']} 的面板目录 {data.get('panel_dir')!r} 不是 data_ext 导出的开发验证面板")
        if datetime.fromisoformat(str(run["window"].get("panel_end") or window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run['run_id']} 的样本外窗口右端 {run['window'].get('panel_end') or window['panel_end']} 不在封存起点之前")
        for field in ("oos_start", "oos_end", "n_folds"):
            if run["window"].get(field) != window.get(field):
                raise ValueError(f"{run['run_id']} 的样本外窗口 {field} 与 G2-0 不一致")
        trading = snapshot.get("trading") or {}
        if trading.get("rebalance_deadband") != 0.03 or float(trading.get("entry_thresh", 0)) != 0.002 or float(trading.get("exit_thresh", 0)) != 0.0004:
            raise ValueError(f"{run['run_id']} 的 D0 状态机常数不是规格书锁定的 0.0020 / 0.0004 / 0.03")
        if want_kind.startswith("mlp_"):
            model = snapshot.get("model") or {}
            if model.get("kind") != want_kind:
                raise ValueError(f"{run['run_id']} 的 model.kind {model.get('kind')!r} 不是 {want_kind!r}")
            if model.get("params") != P14_MLP_PARAMS_LOCKED:
                raise ValueError(f"{run['run_id']} 的 MLP 超参不是规格书 4.1 锁定的：{model.get('params')}")
            if int(run["n_params"] or 0) != P14_N_PARAMS[want_kind]:
                raise ValueError(f"{run['run_id']} 的参数量 {run['n_params']} 不是 {P14_N_PARAMS[want_kind]}")
        if code in ("G2-0", "G2-D", "G2-S", "G2-P") and models[code]["kind"] == "lgbm":
            if models[code]["params"] != models["G2-0"]["params"]:
                raise ValueError(f"{code} 的 LightGBM 超参与 G2-0 不一致")
        details["kinds"][code] = run["kind"]
        details["calibration"][code] = cal_facts
        details["runs"][code] = {"reuse": None if reused is None else str(reused.get("dir"))}
        if code == "G2-0":
            # G2-0 = P13_BASE：取入库汇总的 stage 与升级登记（阶段十三-A 的 0.0800% 中位净夏普应恰为 0.963）
            summary = _read_summary(root / AI_DIR / run["run_id"] / "summary.json")
            details["runs"][code]["stage"] = summary.get("stage")
            details["runs"][code]["upgrade"] = summary.get("upgrade")
    return details


def p14_promotion(
    models: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], crashes: dict[str, dict[str, Any]], correlation: dict[str, Any], *,
    gate_1: str = "unknown", sealed: bool = False, f1_guard_effective: bool | None = None,
    verification: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """规格书第 5 节：六项核心晋级标准（纯 G2 候选）逐候选判定 + 第 7 项解耦校验（LUNA 崩盘防御）。

    ``verification`` 是核心六项全过的候选按规格书 5.3 自动追加的只读验证结果（胜出候选预测 + crash_guard，零重训）：
    ``{候选: {"luna_return": ..., "n_guard_events": ..., "run_id": ...}}``；没有跑（或没通过核心六项）记 None。
    第 7 项只在「通过核心六项 且 独立防线有效 且 只读验证叠加后 LUNA 较 G2-0 减亏 >= 40%」时算达成。"""
    base = models[P14_BASE]

    def sharpe(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]])

    def spread(model: dict[str, Any]) -> float | None:
        values = [model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]]
        return max(values) - min(values) if values and not any(_blank(value) for value in values) else None

    def turnover(model: dict[str, Any]) -> float | None:
        return _median_of([model["seed_turnover_annual"][group][BASE_TAG] for group in model["seeds"]])

    base_sharpe, base_spread, base_turnover = sharpe(base), spread(base), turnover(base)
    base_luna = crashes[P14_BASE][P14_LUNA]["total_return"]["median"]
    base_recent = eras[P14_BASE][P14_RECENT]["sharpe"]["median"]
    out: dict[str, Any] = {
        "base": {"sharpe": base_sharpe, "recent_sharpe": base_recent, "spread": base_spread, "turnover": base_turnover, "luna_return": base_luna},
        "recent_era": P14_RECENT, "sealed": sealed, "gate_1": gate_1, "f1_guard_effective": f1_guard_effective, "candidates": {},
    }
    for code in P14_CANDIDATES:
        model = models[code]
        value, candidate_spread, candidate_turnover = sharpe(model), spread(model), turnover(model)
        candidate_recent = eras[code][P14_RECENT]["sharpe"]["median"]
        candidate_luna = crashes[code][P14_LUNA]["total_return"]["median"]
        cut = (candidate_luna - base_luna) / -base_luna if base_luna is not None and base_luna < 0.0 and candidate_luna is not None else None
        gain = None if value is None or base_sharpe is None else value - base_sharpe
        rho = correlation["max_abs_median"][code]
        checks = {
            "sharpe_gain": {"label": "21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +0.15", "value": gain, "threshold": P14_PROMOTION["sharpe_gain"],
                            "passed": gain is not None and gain >= P14_PROMOTION["sharpe_gain"]},
            "recent_sharpe": {"label": "2023-12 ~ 2026-05 子时代 0.08% 档中位净夏普 ≥ 0.80", "value": candidate_recent,
                              "threshold": P14_PROMOTION["recent_sharpe"], "passed": candidate_recent is not None and candidate_recent >= P14_PROMOTION["recent_sharpe"]},
            "seed_range": {"label": "种子组净夏普极差（max − min）低于 G2-0", "value": candidate_spread, "threshold": base_spread,
                           "passed": candidate_spread is not None and base_spread is not None and candidate_spread < base_spread},
            "turnover": {"label": "21 折年化单边换手 ≤ 90.0×", "value": candidate_turnover, "ceiling": P14_PROMOTION["turnover_max"],
                         "passed": candidate_turnover is not None and candidate_turnover <= P14_PROMOTION["turnover_max"]},
            "corr": {"label": "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）", "value": rho, "threshold": P14_PROMOTION["abs_corr"],
                     "passed": correlation["complete"] and rho is not None and rho <= P14_PROMOTION["abs_corr"]},
            "gate_1": {"label": "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过", "value": gate_1, "sealed": sealed,
                       "passed": gate_1 == "passed" and sealed},
        }
        n_core = sum(1 for check in checks.values() if check["passed"])
        core_ok = n_core == len(checks)
        check_ver = None if verification is None else verification.get(code)
        ver_luna = None if check_ver is None else check_ver.get("luna_return")
        ver_cut = (ver_luna - base_luna) / -base_luna if base_luna is not None and base_luna < 0.0 and ver_luna is not None else None
        if not core_ok:
            seven_status = "未达核心六项，不触发第 7 项"
        elif not f1_guard_effective:
            seven_status = "核心六项已过，但独立 crash_guard 未被证明有效，不触发第 7 项"
        elif check_ver is None:
            seven_status = "核心六项已过且防线有效，待追加只读验证（候选预测 + crash_guard）"
        else:
            seven_status = "只读验证完成：" + ("减亏达标（7/7）" if ver_cut is not None and ver_cut >= P14_PROMOTION["luna_loss_cut"] else "减亏未到 40%")
        seven_ok = bool(core_ok and f1_guard_effective and ver_cut is not None and ver_cut >= P14_PROMOTION["luna_loss_cut"])
        luna_block = {
            "label": "LUNA 崩盘防御（第 7 项解耦校验）", "candidate_return": candidate_luna, "base_return": base_luna,
            "cut": cut, "threshold": P14_PROMOTION["luna_loss_cut"],
            "reported": True,  # 所有 G2 候选都必报 519 / LUNA / FTX 切片
            "verification": check_ver, "verification_cut": ver_cut, "seven_status": seven_status, "seven_of_seven": seven_ok,
        }
        out["candidates"][code] = {
            "sharpe": value, "recent_sharpe": candidate_recent, "spread": candidate_spread, "turnover": candidate_turnover,
            "luna_return": candidate_luna, "checks": checks, "n_core_passed": n_core,
            "nominated_core": core_ok, "seven_of_seven": seven_ok, "luna_gate": luna_block,
        }
    core_pass = [code for code in P14_CANDIDATES if out["candidates"][code]["nominated_core"]]
    out["core_nominated"] = core_pass
    out["nominated"] = [code for code in core_pass if out["candidates"][code]["seven_of_seven"]]  # 七项全达才提名
    return out


def _p14_base_series(models: dict[str, dict[str, Any]], code: str) -> dict[str, tuple[list[str], list[float]]]:
    return {group: models[code]["daily"][group] for group in models[code]["seeds"]}


def p14_bootstrap(
    models: dict[str, dict[str, Any]], *, base: str = P14_BASE, codes: tuple[str, ...] = P14_CANDIDATES,
    block_days: int = int(P14_BOOT["block_days"]), n_boot: int = int(P14_BOOT["n_boot"]), seed: int = int(P14_BOOT["seed"]),
    confidence: float = float(P14_BOOT["confidence"]),
) -> dict[str, Any]:
    """相对 G2-0 的配对区块重采样（规格书 5.1）：每个候选对 G2-0 的 3 组日收益共用同一组 10 天循环区块（10,000 次、种子 20261215），
    净夏普差（跨组中位数之差）与净收益差（跨组复利净收益中位数之差）的 90% 置信区间；区间含 0 标「增益仍不确定」。"""
    left = _p14_base_series(models, base)
    out: dict[str, Any] = {"base": base, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "pairs": {}}
    for code in codes:
        right = _p14_base_series(models, code)
        sharpe = _paired_boot(right, left, metric="sharpe", block_days=block_days, n_boot=n_boot, seed=seed, confidence=confidence)
        total = _paired_boot(right, left, metric="total_return", block_days=block_days, n_boot=n_boot, seed=seed, confidence=confidence)
        out["pairs"][code] = {"sharpe": sharpe, "total_return": total}
    return out


def p14_gate_1_components(root: Path, models: dict[str, dict[str, Any]], *, gate_1: str) -> dict[str, Any]:
    """晋级标准第 6 项的分项证据（可读部分）：逐场基准档的账本恒等式最大误差（要求 < 1e-9）、封存声明（数据右端与 sealed_from）
    由 :func:`check_p14_runs` 逐场核对，未来扰动与反泄露测试属 ``tests/test_anti_leakage.py`` 与 ``tests/test_phase14_g2.py``
    的 Gate 1 结论（由调用方如实告知 ``gate_1``）。"""
    identity = {}
    for code, model in models.items():
        summary = _read_summary(root / AI_DIR / model["run_id"] / "summary.json")
        errors = [float(level.get("identity_error") or 0.0) for block in summary["runs"].values() for level in block["levels"].values()]
        identity[code] = {"max_identity_error": max(errors) if errors else None, "under_1e9": bool(errors) and max(errors) < 1e-9}
    ok = gate_1 == "passed" and all(item["under_1e9"] for item in identity.values())
    return {"gate_1": gate_1, "identity_error": identity, "passed": ok}


def _p14_row(code: str, run: dict[str, Any]) -> list[str]:
    """总表一行：5 档净夏普中位 [min, max]、极差、日线 MDD、年化收益、年化换手、手续费拖拽、RankIC、ICIR。"""
    cells = []
    for tag, _ in LEVELS:
        values = [run["seed_levels"][group][tag]["sharpe"] for group in run["seeds"]]
        cells.append(_median_text(values, lambda v: fmt(v, 2)))
    base = [run["seed_levels"][group][BASE_TAG]["sharpe"] for group in run["seeds"]]
    return [
        code, *cells, fmt(max(base) - min(base), 2),
        _median_text([run["seed_levels"][group][BASE_TAG]["max_drawdown"] for group in run["seeds"]], lambda v: pct(v)),
        _median_text([run["seed_levels"][group][BASE_TAG]["ann_return"] for group in run["seeds"]], lambda v: pct(v)),
        _median_text([run["seed_turnover_annual"][group][BASE_TAG] for group in run["seeds"]], lambda v: fmt(v, 1)),
        _median_text([_fee_drag(run, group) for group in run["seeds"]], lambda v: pct(v)),
        _median_text([run["seed_ic"][group]["mean_rank_ic"] for group in run["seeds"]], lambda v: fmt(v, 4)),
        _median_text([run["seed_ic"][group]["icir"] for group in run["seeds"]], lambda v: fmt(v, 3)),
    ]


def _p14_main_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for code in data["codes"]:
        run = data["runs"][code]
        rows.append([*_p14_row(code, run), run["kind"], fmt(run["n_params"], 0) if run.get("n_params") is not None else DASH])
    note = (
        "每格是 3 个集成组的中位数 [min, max]（极差 / RankIC / ICIR 只记中位数）。除「净夏普 · 各档」外的各列都在 0.08% 基准档上；"
        "年化换手 = 月度单边换手 × 12；手续费拖拽 / 年 = 基准档手续费合计 ÷ 年数（净值单位）。净夏普在日权益序列上按 365 天年化，"
        "各档都已扣除真实资金费率。`G2-D_F1` 是只读影子对照（挂在 `P13_F1` 的预测上，检验 `D1` 在无空仓塌缩模型上的效果），"
        "不参与晋级判定；`G2-S` / `G2-P` / `G2-PD` 的参数量由闭式核对（9,377 / 9,637）。"
    )
    header = ["实验", *(f"净夏普 · {LEVEL_LABELS[tag]}" for tag, _ in LEVELS), "夏普极差（max − min）", "日线 MDD", "年化收益", "年化换手（单边）",
              "手续费拖拽 / 年", "RankIC", "ICIR", "模型", "参数量"]
    return [("1. 21 折全窗总表（2021-03 ~ 2026-05；G2-0 / G2-D / G2-S / G2-P / G2-PD + 影子 G2-D_F1）", note, header, rows)]


def _p14_f1_sections(data: dict[str, Any]) -> list[Block]:
    f1 = data["f1_2x2"]
    rows = []
    for code in ("P13_BASE", "P14_F1_TOP20_GUARD", "P13_F1", "P14_F1_TOP50_NOGUARD"):
        block = f1["cells"][code]
        rows.append([
            code, block["pool"], block["guard"], _median_text(block["sharpe"], lambda v: fmt(v, 3)),
            _median_text(block["sharpe_stress"], lambda v: fmt(v, 2)),
            _median_text(block["mdd"], lambda v: pct(v)),
            _median_text(block["turnover"], lambda v: fmt(v, 1)),
            _median_text(block["luna"], lambda v: pct(v)),
            str(block["guard_events"]),
        ])
    effects = []
    for label, left, right in f1["effects"]:
        effects.append([label, f"{left} − {right}", _signed(f1["effect_values"][label]["sharpe"], lambda v: fmt(v, 3)),
                        _signed(f1["effect_values"][label]["luna"], lambda v: pct(v)),
                        _signed(f1["effect_values"][label]["turnover"], lambda v: fmt(v, 1))])
    note = (
        "F1 混淆变量 2×2（零重训）：四个格子 = 训练池（Top-20 / Top-50）× 崩盘防线（关 / 开）。`P14_F1_TOP20_GUARD` 复用 `P13_BASE` 预测"
        "只开防线，`P14_F1_TOP50_NOGUARD` 复用 `P13_F1` 预测只关防线（启动前 SHA-256 指纹校验、预测逐位相同）。每格给 0.08% 基准档"
        "净夏普 / 0.10% 净夏普 / 日线 MDD / 年化换手 / LUNA 切片净收益的中位数 [min, max] 与基准档防线事件合计（3 组合计）。"
        "与阶段十三-A 的读法相比：那里 `P13_F1` 同时改了训练池与防线，这里的 2×2 才能把两者分开。"
    )
    return [
        ("2. F1 混淆变量 2×2 拆解（训练池 × 崩盘防线；零重训复用预测）", note,
         ["实验", "训练池", "崩盘防线", "净夏普 0.08%", "净夏普 0.10%", "日线 MDD", "年化换手", "LUNA 切片净收益", "防线事件（3 组合计）"], rows),
        ("2b. 2×2 因子差（行差 = 防线效应；列差 = 训练池效应）", "差值为「左 − 右」的中位净夏普 / LUNA 切片净收益 / 年化换手（未取整的入库数值相减）。",
         ["因子差", "对比", "Δ 净夏普 0.08%", "Δ LUNA 切片净收益", "Δ 年化换手"], effects),
    ]


def _p14_phase_sections(data: dict[str, Any]) -> list[Block]:
    codes = data["codes"]
    hours = list(data["runs"][codes[0]]["phases"])
    rows = []
    for code in codes:
        model = data["runs"][code]
        medians = [(model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in hours]
        known = [v for v in medians if not _blank(v)]
        rows.append([code, *(span(model["phases"][hour]["metrics"].get("sharpe"), _two) for hour in hours),
                     fmt(max(known) - min(known), 2) if known else DASH, fmt(min(known), 2) if known else DASH])
    return [(
        "5. 6 相位日频敏感性（基准成本档；同一份样本外预测，每天只在一个固定的 UTC 小时决策；每格：跨组中位数 [min, max]）",
        "阶段十的主回测就是 00:00 相位（每天只在 00:00 UTC 决策）；中位极差 = 6 个相位中位净夏普的最大值 − 最小值；越大说明结果对决策时点的重叠方式越敏感。"
        "D1 的校准斜率按「折 × 决策小时」各自估计（6 相位各自只用本相位的样本外截面）。",
        ["实验", *(f"{int(hour):02d}:00" for hour in hours), "中位极差", "全相位中位最小值"], rows,
    )]


def _p14_era_crash_sections(data: dict[str, Any]) -> list[Block]:
    codes = data["codes"]
    era_rows = []
    for name, start, end in P13_ERAS:
        for code in codes:
            block = data["eras"][code][name]
            era_rows.append([name, code, start, end, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                             span(block["sharpe"], lambda v: fmt(v, 2)), span(block["max_drawdown"], lambda v: pct(v))])
    crash_rows = []
    for name, start, end in P13_CRASHES:
        for code in codes:
            block = data["crashes"][code][name]
            crash_rows.append([name, start, end, code, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                               span(block["max_drawdown"], lambda v: pct(v))])
    note = ("每格是 3 个集成组的中位数 [min, max]；切片收益 = 切片内日收益复利，夏普与日线 MDD 都只在切片内计算（切片首日的净值记 1）。"
            "三大历史崩盘切片沿用阶段十三-A 的日期闭区间：519（2021-05-12 ~ 25）、LUNA（2022-05-07 ~ 18）、FTX（2022-11-06 ~ 16）。"
            "规格书 5.3：所有 G2 候选均须必报 519 / LUNA / FTX 切片（本节覆盖全部六格）。")
    return [
        ("3. 三段时代稳定性拆解（0.08% 基准档）", "每格是 3 个集成组的中位数 [min, max]。", ["时代", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], era_rows),
        ("4. 三大历史崩盘切片（0.08% 基准档）", note, ["切片", "起", "止", "实验", "天数", "切片净收益", "切片日线最大回撤"], crash_rows),
    ]


def _p14_corr_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    name = f"{P13_RULE_SEGMENT}（{_p13_rule_window(data['correlation'])}）"
    block = data["correlation"]["segments"].get(P13_RULE_SEGMENT)
    for code in data["codes"]:
        if not block:
            rows.append([name, code, DASH, DASH, DASH, DASH])
            continue
        item = block[code]
        rows.append([name, code, str(item["n_days"]), _median_text([item["groups"][group] for group in data["runs"][code]["seeds"]], lambda v: _signed(v, _two)),
                     fmt(item["median"], 3), fmt(item["max_abs"], 3)])
    note = ("日收益的皮尔逊相关系数：每格是 3 个集成组的中位数 [min, max]。只在六格与 `T3_ASVOL` 的重叠窗上计算——现役最优纯规则的入库运行"
            "从 2023-12-01 起，开发验证窗的前半段没有任何已入库的 `T3_ASVOL` 逐日净值；规格书 5.2 第 5 项写的窗口正是这一段。晋级标准第 5 项"
            "取跨组中位 ρ 的绝对值；本地规则明细缺失时整段记 -、该项无法判定。")
    return [("6. 与纯规则 T3_ASVOL 的日收益相关性（0.08% 基准档）", note, ["重叠窗", "实验", "共同天数", "ρ（跨组）", "中位 ρ", "max abs(ρ)（跨组）"], rows)]


def _p14_calibration_sections(data: dict[str, Any]) -> list[Block]:
    facts = {code: data["facts"]["calibration"].get(code) for code in data["codes"]}
    base_block = facts.get("G2-D")
    if base_block is None:
        return [("7. D1 因果校准斜率登记（逐折 beta）", "没有开启 D1 的运行。", ["项目"], [[DASH]])]
    rows = []
    for row in base_block["folds"]:
        rows.append([str(row["fold"]), str(row["fold_id"]), *(_signed(v, lambda x: fmt(x, 3)) for v in row["betas"]),
                     fmt(row["median"], 3), fmt(row["min"], 3), fmt(row["max"], 3), str(row["n_days_min"]), str(row["n_samples_min"])])
    units = " / ".join(f"`{u}`" for u in base_block["units"])
    params = base_block["params"]
    cov = "、".join(f"{code}：{sum(data['facts']['calibration'][code]['coverage'].values()) // len(base_block['units'])} 折×3 组" for code in data["codes"] if facts[code])
    return [(
        "7. D1 因果校准斜率登记（逐折 beta；规格书 3.1）",
        f"参数量：`beta_k = clip(mean_t mean_i(s*y_res) / (mean_t mean_i(s^2) + 1e-12), {params['beta_min']:g}, {params['beta_max']:g})`，"
        f"逐决策时点等权；冷启动：更早决策日 ≥ {params['min_days']} 天且有效样本 ≥ {params['min_samples']} 时拟合，否则 `beta = 1.0`（等价 D0）；"
        f"折内固定不更新。只用更早测试折、同一 UTC 小时（主回测 00:00；6 相位各自本小时）且 `t + {base_block['hold_hours']}h ≤ T_test(k)` 的截面。"
        f"下表为主回测 00:00 小时的逐折 beta（3 个集成组 {units}；第 0 折因更早决策日不足 {params['min_days']} 天走冷启动 beta = 1.0）；"
        f"n_days / n_samples 是跨组最小值。校准摘要覆盖：" + f"{cov}。" + "本地样本外预测与逐折测试窗复算核对过（见单测）。",
        ["折（0 起）", "折（1 起）", "beta g1", "beta g2", "beta g3", "中位 beta", "min beta（跨组）", "max beta（跨组）", "有效日数（跨组最小）",
         "有效样本（跨组最小）"], rows,
    )]


def _p14_attr_sections(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = []
    for label, key in (
        ("G2-D 对 G2-0（P13_BASE 预测）", "G2-D"),
        ("G2-D_F1 对 P13_F1（影子对照，P13_F1 预测）", "G2-D_F1"),
    ):
        item = data["attribution"].get(key)
        if item is None or not item.get("complete"):
            blocks.append((f"8{'' if key == 'G2-D' else 'b'}. D1 专项归因 · {label}",
                           "本地基准档成交明细或样本外预测缺失，无法统计（如实标注，不反推）。", ["项目"], [[DASH]]))
            continue
        rows = []
        for name, tag in (("blocked", "被拦截（仅 D0 有：拦下的亏损 vs 错过的盈利）"), ("added", "新增开仓（仅 D1 有）")):
            b = item[name]
            if not b.get("n"):
                rows.append([tag, "0", DASH, DASH, DASH, DASH, DASH, DASH])
                continue
            rows.append([
                tag, str(b["n"]), f"{b.get('n_open', 0)} / {b.get('n_reverse', 0)}", f"{b.get('n_long', 0)} / {b.get('n_short', 0)}",
                _signed(b.get("gross_mean"), lambda v: pct(v)), _signed(b.get("net_mean"), lambda v: pct(v)),
                pct(b.get("win_rate")), f"{b.get('n_loss', 0)}（{_signed(b.get('loss_mean'), lambda v: pct(v))}）/ {b.get('n_profit', 0)}（{_signed(b.get('profit_mean'), lambda v: pct(v))}）",
            ])
        note = (
            f"相对 D0（`{item['left']}`）与 D1（`{item['right']}`）的基准档开仓 / 反手事件按 (决策日, 合约) 集合求差：被拦截 = 只在 D0 出现的事件，"
            f"新增 = 只在 D1 出现的事件（另记同一事件的种类切换 开仓↔反手：{item['summary']['n_kind_switch']} 笔，不计入拦截 / 新增）。"
            f"未来 24H 损益 = 事件方向 × 真实 24H 含资金费收益（D1 复用同一份预测，真实收益不变）；净损益再扣 {item['fee_two_way']:.2%} 双边费。"
            "每笔事件同等计权（不按权重）：拦下的亏损 vs 错过的盈利、新增开仓的盈亏都直接列出。逐组明细在 `comparison.json`。"
        )
        blocks.append((
            f"8{'' if key == 'G2-D' else 'b'}. D1 专项归因 · {label}",
            note,
            ["类别", "笔数", "开仓 / 反手", "多 / 空", "未来 24H 毛均值", "未来 24H 净均值", "毛胜率", "亏损笔（均值）/ 盈利笔（均值）"], rows,
        ))
    return blocks


def _p14_risk_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for key, label in (("G2-D", "G2-D 对 G2-0"), ("G2-D_F1", "G2-D_F1 对 P13_F1")):
        item = data["equal_risk"].get(key)
        if item is None:
            rows.append([label, DASH, DASH, DASH, DASH, DASH, DASH, DASH, DASH])
            continue
        cs, ca = item["constant_scale"], item["causal"]
        rows.append([
            label, pct(item["vol_ratio_median"]), "是" if item["vol_reduced"] else "否",
            fmt(cs["sharpe_base"], 3), fmt(cs["sharpe_d1"], 3),
            pct(cs["total_return_base"]), pct(cs["total_return_d1"]), pct(cs["scaled_total_return_d1"]),
            f"{pct(ca['base']['total_return'])} / {pct(ca['d1']['total_return'])}",
        ])
    return [(
        "9. D1 等风险对照（只读；规格书 3.2：D1 显著降低年化波动时）",
        "三条对照（都在同一批共同日期上，3 个集成组的中位数）：(a) 原始序列的净夏普与复利净收益；(b) 常数比例放大：把 D1 日收益按"
        "「基准年化波动 ÷ D1 年化波动」整体放大到同一风险刻度（夏普不变，只看收益是否跟上）；(c) 因果历史波动率缩放：两条序列各自用"
        "「截至前一日已实现的日收益（20 天回看、至少 15 天）」把年化波动缩放到 15%（权重截断 [0.25, 2.0]，无前视），比较缩放后的净收益。"
        "「年化波动比」= D1 年化波动 ÷ 基准年化波动，中位数 ≤ 0.90 记「显著降低」。",
        ["对照", "年化波动比（中位）", "显著降低", "夏普·基准", "夏普·D1", "净收益·基准", "净收益·D1", "净收益·D1 常数放大",
         "因果波动缩放净收益·基准 / D1"], rows,
    )]


def _p14_boot_sections(data: dict[str, Any]) -> list[Block]:
    boot = data["bootstrap"]
    rows = []
    for code, pair in boot["pairs"].items():
        for metric, label in (("sharpe", "净夏普差"), ("total_return", "净收益差")):
            item = pair[metric]
            uncertain = item["uncertain"]
            rows.append([
                code, label, fmt(item["left"], 4) if metric == "sharpe" else pct(item["left"]),
                fmt(item["right"], 4) if metric == "sharpe" else pct(item["right"]),
                (_signed(item["point"], lambda v: fmt(v, 3))) if metric == "sharpe" else _signed(item["point"], lambda v: pct(v)),
                (f"[{_signed(item['ci_low'], lambda v: fmt(v, 3))}, {_signed(item['ci_high'], lambda v: fmt(v, 3))}]") if metric == "sharpe"
                else f"[{_signed(item['ci_low'], lambda v: pct(v))}, {_signed(item['ci_high'], lambda v: pct(v))}]",
                "是" if not uncertain else "否", "**增益仍不确定**" if uncertain else ("区间 > 0" if item["point"] > 0 else "区间 < 0"),
            ])
    return [(
        "10. 配对区块 Bootstrap（相对 G2-0；10 天循环区块 × 10,000 次，固定种子 20261215，90% 置信区间）",
        "每个候选与 G2-0 的 3 组日收益对齐到共同日期，共用同一组循环区块（每次有放回抽 ⌈n/10⌉ 个连续 10 天区块，首尾相接，截回 n 天）；"
        "每个重采样样本上先算各组的净夏普（日线 365 天年化）或复利净收益，取「候选 3 组中位数 − G2-0 3 组中位数」，90% 区间取 5% / 95% 分位。"
        "点估计是原始序列中位数之差（与入库汇总同口径）。区间含 0 判「增益仍不确定」。",
        ["候选", "指标", "候选（3 组中位）", "G2-0（3 组中位）", "差（候选 − G2-0）", "90% 置信区间", "区间不含 0", "判读"], rows,
    )]


def _p14_mlp_sections(data: dict[str, Any]) -> list[Block]:
    rows = []
    for code in ("G2-S", "G2-P", "G2-PD"):
        info = data["mlp"].get(code)
        if info is None:
            rows.append([code, DASH, DASH, DASH, DASH, DASH, DASH, DASH, DASH])
            continue
        rows.append([
            code, fmt(info["n_params"], 0), info["device"], fmt(info["seconds_median"], 1), fmt(info["seconds_total"], 0),
            fmt(info["best_epoch_median"], 1), fmt(info["best_epoch_min"], 0), fmt(info["best_epoch_max"], 0),
            f"{info['n_early_1']} / {info['n_fits']}", fmt(info["peak_gpu_mb"], 0) if info["peak_gpu_mb"] is not None else DASH,
        ])
    return [(
        "11. MLP 训练诊断（G2-S / G2-P / G2-PD；逐种子 × 折）",
        "参数量 = 闭式核对（单任务 9,377 / 多任务 9,637；实测与闭式一致才允许训练）。最佳训练轮 = 验证段主任务 Huber 损失最低的轮"
        "（早停耐心 6 轮，恢复最优权重）；「第 1 轮即最优」= 最佳轮为 1 的折次；显存峰值 = 全部折次最大值；秒数含每折训练 + 测试预测。"
        "G2-PD 不训练（复用 G2-P 的逐折预测），它的数字就是 G2-P 源运行的同一份逐折训练诊断（照录，不是独立训练）。",
        ["实验", "参数量", "设备", "单折秒数（中位）", "训练秒数合计", "最佳轮（中位）", "最佳轮最小", "最佳轮最大", "第 1 轮即最优（折次）", "显存峰值 MB"], rows,
    )]


def p14_check_text(key: str, check: dict[str, Any]) -> str:
    value = check["value"]
    if key == "gate_1":
        return GATE_1_LABELS.get(str(value), str(value))
    if key == "sharpe_gain":
        return _signed(value, lambda v: fmt(v, 3))
    if key == "recent_sharpe":
        return fmt(value, 3)
    if key == "seed_range":
        return fmt(value, 3)
    if key == "turnover":
        return fmt(value, 1)
    if key == "corr":
        return fmt(value, 3)
    return str(value)


def _p14_verdict_sections(data: dict[str, Any]) -> list[Block]:
    promotion = data["promotion"]
    base = promotion["base"]
    rows = []
    for code in P14_CANDIDATES:
        item = promotion["candidates"][code]
        luna = item["luna_gate"]
        rows.append([
            code, f"{item['n_core_passed']} / 6", "**提名（7/7）**" if item["seven_of_seven"] else ("核心六项通过" if item["nominated_core"] else "不提名"),
            f"{_p13_mark(item['nominated_core'])}",
            _signed(luna["cut"], lambda v: pct(v)) if luna["cut"] is not None else DASH,
            f"{pct(luna['candidate_return'])} vs {pct(luna['base_return'])}",
            luna["seven_status"],
        ])
    detail = []
    for number, (key, label) in enumerate(P14_CHECKS, start=1):
        cells = [f"{_p13_mark(promotion['candidates'][code]['checks'][key]['passed'])} {p14_check_text(key, promotion['candidates'][code]['checks'][key])}"
                 for code in P14_CANDIDATES]
        detail.append([f"{number}", label, *cells])
    base_cells = (
        f"G2-0：0.08% 档中位净夏普 {fmt(base['sharpe'], 3)}（提升 +0.15 即 ≥ {fmt(base['sharpe'] + P14_PROMOTION['sharpe_gain'], 3)}）、"
        f"2023-12 ~ 2026-05 子时代中位净夏普 {fmt(base['recent_sharpe'], 3)}、夏普极差 {fmt(base['spread'], 3)}、年化换手 {fmt(base['turnover'], 1)}、"
        f"LUNA 切片净收益 {pct(base['luna_return'])}"
    )
    guard = data["f1_guard"]
    return [
        ("12a. 规格书第 5 节晋级判定（六项核心标准，只用未取整的入库数值）",
         "六项须同时满足才可视为核心通过；" + base_cells + "。第 6 项取调用方如实告知的 Gate 1 结论（pytest 全绿、Ruff 零新增、"
         "反泄露测试与封存红线通过），封存声明由 `check_p14_runs` 逐场核对（数据右端与 sealed_from 不在 2026-06-01 之后），否则报告生成即报错。",
         ["候选", "核心通过项数", "结论（含第 7 项）", "六项全过", "LUNA 较 G2-0 减亏（候选自身切片）", "LUNA 切片净收益（候选 vs 基准）", "第 7 项状态"], rows),
        ("12b. 逐项判定", "第 4 项：年化单边换手 = 月度单边换手 × 12，取 3 组中位数。第 7 项（规格书 5.3）：所有候选必报 519 / LUNA / FTX 切片（见第 4 节）；"
         "若某候选通过核心六项且 `P14_F1_TOP20_GUARD` 证明独立 `crash_guard` 有效，才自动追加一次只读验证（胜出候选预测 + crash_guard，"
         "零重训）检验叠加后 LUNA 较 G2-0 减亏 ≥ 40%。", ["项", "标准", *P14_CANDIDATES], detail),
        ("12c. 第 7 项解耦校验的判据与证据（F1 2×2 的独立 crash_guard 效应）",
         f"独立 crash_guard 的效应由 F1 2×2 读出：固定 Top-20 训练预测时 `P14_F1_TOP20_GUARD` 相对 `P13_BASE` 的 LUNA 切片净收益 "
         f"{pct(guard['top20_base_luna'])} → {pct(guard['top20_guard_luna'])}（减亏 {pct(guard['top20_cut'])}），0.08% 净夏普 "
         f"{fmt(guard['top20_base_sharpe'], 3)} → {fmt(guard['top20_guard_sharpe'], 3)}；固定 Top-50 训练预测时 `P13_F1` 相对 "
         f"`P14_F1_TOP50_NOGUARD` 的 LUNA {pct(guard['top50_noguard_luna'])} → {pct(guard['top50_guard_luna'])}（减亏 {pct(guard['top50_cut'])}），"
         f"净夏普 {fmt(guard['top50_noguard_sharpe'], 3)} → {fmt(guard['top50_guard_sharpe'], 3)}。判定「防线有效」沿用第 7 项同一阈值："
         f"独立防线使 LUNA 切片亏损至少收窄 40% —— 现实测 Top-20 为 {pct(guard['top20_cut'])}、Top-50 为 {pct(guard['top50_cut'])}，"
         f"**{'有效' if guard['effective'] else '未证明有效'}**（**口径说明，请研发团队确认**：规格书 5.3 只说「证明独立 crash_guard 有效」，"
         "没有给数值门槛，本报告取与第 7 项相同的 40% 减亏线，并同时给出净夏普与 LUNA 切片原值供对照）。"
         "阶段十三-A 里 `P13_F1` 相对 `P13_BASE` 的 LUNA 改善（-8.17% → -1.98%）来自训练池解耦而不是防线：Top-50 训练池在无防线时 "
         "LUNA 已是 -1.98%。",
         ["对照", "训练池", "防线", "净夏普 0.08%", "LUNA 切片净收益", "减亏"], [
             ["P13_BASE", "Top-20", "关", fmt(guard["top20_base_sharpe"], 3), pct(guard["top20_base_luna"]), "—"],
             ["P14_F1_TOP20_GUARD", "Top-20", "开", fmt(guard["top20_guard_sharpe"], 3), pct(guard["top20_guard_luna"]), pct(guard["top20_cut"])],
             ["P14_F1_TOP50_NOGUARD", "Top-50", "关", fmt(guard["top50_noguard_sharpe"], 3), pct(guard["top50_noguard_luna"]), "—"],
             ["P13_F1", "Top-50", "开", fmt(guard["top50_guard_sharpe"], 3), pct(guard["top50_guard_luna"]), pct(guard["top50_cut"])],
         ]),
        ("12d. 第 6 项的分项证据（Gate 1 与账本恒等式）",
         "账本恒等式最大误差取每场基准档（0.08%）逐组汇总的 `identity_error`（要求 < 1e-9；实测 ~1e-14）。未来扰动与反泄露测试属"
         " `tests/test_anti_leakage.py` 与 `tests/test_phase14_g2.py`；封存声明由 `check_p14_runs` 逐场核对。"
         + f"本次 Gate 1 结论：{_gate_text(data['gate_1'], data['gate_1_note'])}。",
         ["实验", "账本恒等式最大误差", "< 1e-9"],
         [[code, f"{data['gate_components']['identity_error'][code]['max_identity_error']:.2e}",
           "是" if data["gate_components"]["identity_error"][code]["under_1e9"] else "否"] for code in data["codes"]]),
    ]


def _p14_note_section(data: dict[str, Any]) -> Block:
    rows = [
        ["窗口性质", data["window_note"]],
        ["G2-0 的定义", "直接复用阶段十三-A 已入库的 `P13_BASE`（LightGBM + D0），不重跑；其余五格也都不训练新模型之外的任何规则，"
         "D0 状态机的门槛、死区与资金费过滤完全沿用（由 `check_p14_runs` 逐场核对快照）。"],
        ["D1 的实现口径", "校准作用在截面去均值后的预测分数上（`tilde_s = beta_k * s_i`），再送入原 D0 状态机；`beta = 1.0` 时与 D0 逐位相同"
         "（第 0 折冷启动即 `beta = 1.0`）。5 档成本共用同一阈值 `0.0020` / `0.0004`。校准时只读更早测试折的样本外预测与真实 24H 含资金费标签，"
         "按折 × 决策小时估计；`beta` 截断 [0, 2.0]。"],
        ["D1 的归因单位", "被拦截 / 新增事件按 (决策日, 合约) 集合求差（同一合约同一决策日至多一笔开仓 / 反手）；不计同一事件从反手变成开仓的"
         "种类切换（另列计数）。未来 24H 损益用真实收益，净损益扣 0.08% 双边费。"],
        ["MLP 的归一化与因果", "表格特征用 `TableScaler` 只在拟合段拟合（中位数填补 + 标准化 + [-5, 5] 截断）；5 个目标各自在拟合段上估计"
         "均值 / 标准差并标准化后再训练；推理时主任务输出还原回收益单位。辅助标签缺失只屏蔽对应头的损失。所有标签终点 ≤ t + 24h，"
         "与 purge = 24h 一致（单测校验）。"],
        ["MLP 的随机性与设备", "固定种子 `torch.manual_seed` + `np.random.seed`，`torch.use_deterministic_algorithms(True)`、关闭 TF32 / cuDNN "
         "benchmark；自动选 CUDA，RTX 3060 上顺序训练（378 次拟合）；同种子逐位可复现由单测校验。"],
        ["等风险对照的口径", "规格书 3.2 写「若 D1 显著降低年化波动，额外输出一份因果历史波动率等风险对照」，没有给显著性与缩放上限；本报告取"
         "「D1 年化波动 ÷ 基准年化波动中位数 ≤ 0.90 记显著降低」、因果波动率缩放目标 15%（阶段十锁定的组合波动目标）、权重截断 [0.25, 2.0]，"
         "并同时给出常数比例放大到同波动刻度的一列 —— **口径说明，请研发团队确认**。"],
        ["配对区块 Bootstrap", "10 天循环区块、10,000 次重采样、固定种子 20261215、90% 置信区间；净夏普与净收益分别重采样，"
         "统计量都是「候选 3 组中位数 − G2-0 3 组中位数」；区间含 0 标「增益仍不确定」。"],
        ["晋级与盲测封存", "阶段十四-G2 全程只读开发与内部验证池（2020-01-01 ~ 2026-05-31 23:00 UTC），`2026-06-01` 起的封存盲测集一个字节"
         "都没有读；即使某候选达标也不得解封，提交报告等待主研与用户书面冻结后再进入盲测。"],
        ["参照场性质", "`P13_BASE` / `P13_F1` 是阶段十三-A 已入库的运行，作参照与 2×2 的两个格子；晋级判定的唯一参照是 `G2-0`（= `P13_BASE`）。"],
    ]
    return ("13. 口径说明", "", ["项目", "说明"], rows)


def p14_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = _p14_main_sections(data) + _p14_f1_sections(data) + _p14_era_crash_sections(data) + _p14_phase_sections(data)
    blocks += _p14_corr_sections(data) + _p14_calibration_sections(data) + _p14_attr_sections(data) + _p14_risk_sections(data)
    blocks += _p14_boot_sections(data) + _p14_mlp_sections(data) + _p14_verdict_sections(data) + [ _p14_note_section(data) ]
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return _NEGATIVE_ZERO.sub("0.00", "\n".join(lines))


def _p14_mlp_facts(root: Path, run: dict[str, Any], code: str) -> dict[str, Any] | None:
    """G2-S / G2-P 的逐折训练诊断（G2-PD 复用预测、不训练，返回 None）。"""
    summary = _read_summary(root / AI_DIR / run["run_id"] / "summary.json")
    if run["kind"] not in ("mlp_single", "mlp_multitask"):
        return None
    folds = [fold for member in summary["runs"].values() for member_folds in (member["training"].get("members") or {}).values()
             for fold in member_folds]
    epochs = [int(fold["best_epoch"]) for fold in folds if fold.get("best_epoch") is not None]
    seconds = [float(fold["seconds"]) for fold in folds if fold.get("seconds") is not None]
    gpu = [float(fold["peak_gpu_mb"]) for fold in folds if fold.get("peak_gpu_mb") is not None]
    devices = sorted({str(fold.get("device")) for fold in folds if fold.get("device")})
    return {
        "n_params": int(run["n_params"]), "device": "/".join(devices) if devices else DASH,
        "seconds_median": float(np.median(seconds)) if seconds else None, "seconds_total": float(np.sum(seconds)) if seconds else None,
        "best_epoch_median": float(np.median(epochs)) if epochs else None,
        "best_epoch_min": int(min(epochs)) if epochs else None, "best_epoch_max": int(max(epochs)) if epochs else None,
        "n_early_1": int(sum(1 for e in epochs if e == 1)), "n_fits": len(epochs),
        "peak_gpu_mb": float(max(gpu)) if gpu else None,
    }


def build_p14_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总与本地明细，生成阶段十四-G2 的横向对比报告（规格书第 5 节）；返回 ``{"markdown", "data"}``。

    数据来源：`G2-0 / G2-D / G2-S / G2-P / G2-PD / G2-D_F1` 与 F1 2×2 四场的入库汇总（日收益序列就在汇总里）；与 `T3_ASVOL` 的相关性读
    它的本地逐日净值（先与入库汇总交叉核对）；D1 归因读各场本地的基准档成交明细与样本外预测；防线事件读本地逐笔事件表。
    不重跑、不重训、不调参；晋级只按规格书第 5 节的原文判定。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    models = {code: load_p13_run(code, run_id, root) for code, run_id in P14_RUNS}
    facts = check_p14_runs(models, root)
    window = facts["window"]
    f1_models = {code: load_p13_run(code, run_id, root) for code, run_id in P14_F1_RUNS if code not in models}
    rule_runs = {run.code: run for run in RULE_RUNS}
    if rule_runs[P13_RULE_ANCHOR].run_id != P13_RULE_RUN:
        raise ValueError("T3_ASVOL 的 run_id 登记不符")
    t3 = load_rule_run(rule_runs[P13_RULE_ANCHOR], root)
    rules: dict[str, Any] = {}
    rules[P13_RULE_SEGMENT] = None if t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = p13_correlation(models, rules)
    eras = {code: p13_slices(model, P13_ERAS) for code, model in models.items()}
    crashes = {code: p13_slices(model, P13_CRASHES) for code, model in models.items()}
    bootstrap = p14_bootstrap(models)
    gate_components = p14_gate_1_components(root, models, gate_1=gate_1)
    # F1 2×2
    f1_cells: dict[str, Any] = {}
    for code in ("P13_BASE", "P14_F1_TOP20_GUARD", "P13_F1", "P14_F1_TOP50_NOGUARD"):
        model = models[code] if code in models else f1_models[code]
        crash = [p13_slices(model, P13_CRASHES)[P14_LUNA]["total_return"]["median"]]
        guard_total = sum(int(((model["seed_crash"][g][BASE_TAG] or {}).get("n_block_open", 0)) + ((model["seed_crash"][g][BASE_TAG] or {}).get("n_degrade_reverse", 0)))
                          for g in model["seeds"])
        f1_cells[code] = {
            "pool": "Top-20" if code in ("P13_BASE", "P14_F1_TOP20_GUARD") else "Top-50",
            "guard": "开" if code in ("P14_F1_TOP20_GUARD", "P13_F1") else "关",
            "sharpe": [model["seed_levels"][g][BASE_TAG]["sharpe"] for g in model["seeds"]],
            "sharpe_stress": [model["seed_levels"][g][STRESS_TAG]["sharpe"] for g in model["seeds"]],
            "mdd": [model["seed_levels"][g][BASE_TAG]["max_drawdown"] for g in model["seeds"]],
            "turnover": [model["seed_turnover_annual"][g][BASE_TAG] for g in model["seeds"]],
            "luna": crash, "guard_events": guard_total,
        }

    def _med(values: list[Any]) -> float:
        return float(np.median([float(v) for v in values if v is not None and math.isfinite(float(v))]))

    effect_defs = (
        ("防线效应 · Top-20", "P14_F1_TOP20_GUARD", "P13_BASE"),
        ("防线效应 · Top-50", "P13_F1", "P14_F1_TOP50_NOGUARD"),
        ("训练池效应 · 无防线", "P14_F1_TOP50_NOGUARD", "P13_BASE"),
        ("训练池效应 · 有防线", "P13_F1", "P14_F1_TOP20_GUARD"),
    )
    effects, effect_values = [], {}
    for label, left, right in effect_defs:
        lg, rg = f1_cells[left], f1_cells[right]
        values = {
            "sharpe": _med(lg["sharpe"]) - _med(rg["sharpe"]), "luna": _med(lg["luna"]) - _med(rg["luna"]),
            "turnover": _med(lg["turnover"]) - _med(rg["turnover"]),
        }
        effect_values[label] = values
        effects.append((label, left, right))
    top20_cut = (f1_cells["P14_F1_TOP20_GUARD"]["luna"][0] - f1_cells["P13_BASE"]["luna"][0]) / -f1_cells["P13_BASE"]["luna"][0] if f1_cells["P13_BASE"]["luna"][0] < 0 else None
    top50_cut = (f1_cells["P13_F1"]["luna"][0] - f1_cells["P14_F1_TOP50_NOGUARD"]["luna"][0]) / -f1_cells["P14_F1_TOP50_NOGUARD"]["luna"][0] if f1_cells["P14_F1_TOP50_NOGUARD"]["luna"][0] < 0 else None
    f1_guard = {
        "top20_base_luna": f1_cells["P13_BASE"]["luna"][0], "top20_guard_luna": f1_cells["P14_F1_TOP20_GUARD"]["luna"][0], "top20_cut": top20_cut,
        "top20_base_sharpe": _med(f1_cells["P13_BASE"]["sharpe"]), "top20_guard_sharpe": _med(f1_cells["P14_F1_TOP20_GUARD"]["sharpe"]),
        "top50_noguard_luna": f1_cells["P14_F1_TOP50_NOGUARD"]["luna"][0], "top50_guard_luna": f1_cells["P13_F1"]["luna"][0], "top50_cut": top50_cut,
        "top50_noguard_sharpe": _med(f1_cells["P14_F1_TOP50_NOGUARD"]["sharpe"]), "top50_guard_sharpe": _med(f1_cells["P13_F1"]["sharpe"]),
        "threshold": P14_PROMOTION["luna_loss_cut"],
        "effective": bool(top20_cut is not None and top20_cut >= P14_PROMOTION["luna_loss_cut"]),
    }
    attribution = {
        "G2-D": p14_attribution(root, "G2-0", "G2-D", "p13a_base", "p14_g2_d", tuple(models["G2-0"]["seeds"])),
        "G2-D_F1": p14_attribution(root, "P13_F1", "G2-D_F1", "p13a_f1_pool_guard", "p14_g2_d_f1", tuple(models["G2-D_F1"]["seeds"])),
    }
    equal_risk = {
        "G2-D": p14_equal_risk(models["G2-0"], models["G2-D"]),
        "G2-D_F1": p14_equal_risk(f1_models["P13_F1"], models["G2-D_F1"]),
    }
    # 第 7 项的只读验证（规格书 5.3）：只有通过核心六项的候选（且独立防线被证明有效）才自动追加一次
    # 「候选预测 + crash_guard」零重训运行（run_id 登记在 P14_VERIFY_RUN_IDS）；本轮若是没有候选通过核心六项，则一次都不跑。
    core_preview = p14_promotion(models, eras, crashes, correlation, gate_1=gate_1, sealed=facts["sealed"], f1_guard_effective=f1_guard["effective"])
    verification: dict[str, dict[str, Any] | None] = {}
    for code in P14_CANDIDATES:
        verification[code] = None
        if not (code in core_preview["core_nominated"] and f1_guard["effective"]):
            continue
        run_id = P14_VERIFY_RUN_IDS[code]
        summary_path = root / AI_DIR / run_id / "summary.json"
        if not summary_path.exists():
            continue
        summary = _read_summary(summary_path)
        luna_values = []
        for seed in summary["seeds"]:
            level = summary["runs"][seed]["levels"][BASE_TAG]
            dates = np.asarray([str(day) for day in level["daily_dates"]])
            returns = np.asarray(level["daily_returns"], dtype=float)
            picked = returns[(dates >= P13_CRASHES[1][1]) & (dates <= P13_CRASHES[1][2])]
            luna_values.append(float(np.prod(1.0 + picked) - 1.0) if picked.size else None)
        guard = [int(((summary["runs"][seed]["levels"][BASE_TAG].get("crash_guard") or {}).get("n_block_open", 0))
                     + ((summary["runs"][seed]["levels"][BASE_TAG].get("crash_guard") or {}).get("n_degrade_reverse", 0))) for seed in summary["seeds"]]
        snapshot = yaml.safe_load((root / AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        if str(snapshot["data"].get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snapshot["data"].get("end", ""))[:10] != P13_DEV_END:
            raise ValueError(f"{run_id} 的配置没有把数据右端封在 {P13_DEV_END}")
        verification[code] = {
            "run_id": run_id, "luna_return": float(np.median([v for v in luna_values if v is not None])) if any(v is not None for v in luna_values) else None,
            "luna_by_seed": luna_values, "n_guard_events": int(sum(guard)),
        }
    promotion = p14_promotion(
        models, eras, crashes, correlation, gate_1=gate_1, sealed=facts["sealed"], f1_guard_effective=f1_guard["effective"], verification=verification,
    )
    mlp = {code: _p14_mlp_facts(root, models[code], code) for code in ("G2-S", "G2-P", "G2-PD")}
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(models),
        "candidates": list(P14_CANDIDATES), "base": P14_BASE, "shadow": P14_SHADOW, "shadow_base": P14_SHADOW_BASE,
        "window_note": "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
        "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
        "facts": facts, "runs": {code: _p11_public(model) for code, model in models.items()},
        "rules": {P13_RULE_ANCHOR: {key: value for key, value in t3.items() if key not in ("daily",)}},
        "f1_2x2": {"cells": f1_cells, "effects": effects, "effect_values": effect_values},
        "eras": eras, "crashes": crashes, "correlation": correlation, "bootstrap": bootstrap, "gate_components": gate_components,
        "attribution": attribution, "equal_risk": equal_risk, "f1_guard": f1_guard, "promotion": promotion, "mlp": mlp,
        "thresholds": {
            "promotion": P14_PROMOTION, "bootstrap": P14_BOOT, "calibration": P14_CAL_LOCKED, "mlp_params": P14_MLP_PARAMS_LOCKED,
            "n_params": P14_N_PARAMS, "crash_guard": P13_CRASH_GUARD, "train_pool": P13_TRAIN_POOL,
            "ensemble_groups": [list(group) for group in P11_LOCKED_GROUPS], "funding_cap": P11_FUNDING_CAP,
        },
    }
    nominated = promotion["nominated"]
    core = promotion["core_nominated"]
    header = [
        "# 阶段十四-G2 · 第二代 AI 量化研究：法医诊断后的核心五格（G2-0 / G2-D / G2-S / G2-P / G2-PD）+ F1 2×2 拆解", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）；"
        "全部实验同为 3 组不重叠 3 种子 [42, 1042, 2042] / [1024, 2024, 3024] / [2026, 3026, 4026] 的集成，每格是跨组中位数 [min, max]。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        "- 数据来源：`G2-0` 取阶段十三-A 已入库的 `P13_BASE`；`G2-D` / `G2-D_F1` / `G2-PD` 复用对应源的预测（启动前 SHA-256 指纹校验，"
        "`reused_predictions_from` 已登记在汇总里）；`G2-S` / `G2-P` 为本轮 GPU 顺序训练（21 折 × 9 种子各 189 次拟合）。日收益序列就在入库汇总里。"
        "与 `T3_ASVOL` 的相关性读它的本地逐日净值 `outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（读前与入库汇总交叉核对）；"
        "D1 归因读各场本地的基准档成交明细与样本外预测；防线事件读本地逐笔事件表。本报告不重跑、不重训、不调参。",
        "- 晋级判定（规格书第 5 节，六项核心标准为纯 G2 候选 G2-D / G2-S / G2-P / G2-PD；第 7 项为 LUNA 崩盘防御解耦校验）："
        + (("**提名** " + "、".join(f"`{code}`" for code in nominated) + "（七项全达）") if nominated
           else ("**核心六项通过：" + "、".join(f"`{code}`" for code in core) + "**（第 7 项 LUNA 只读验证见 12c / 12b）" if core
                 else "**没有任何候选通过全部六项核心标准，不提名**"))
        + "；逐候选核心通过项数：" + "、".join(f"`{code}` {promotion['candidates'][code]['n_core_passed']} / 6" for code in P14_CANDIDATES) + "。",
    ]
    return {"markdown": p14_markdown(data, header), "data": data}


# --------------------------------------------------------------------------------------
# 阶段十五-B：多任务 MLP 扩容与 5 分钟衍生品时序验证的横向对比（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md 第 4 节）
# --------------------------------------------------------------------------------------
P15_OUT_DIR = "reports/indep_ai/phase15b_mlp_5m"
P15_COVERAGE = "reports/indep_ai/phase15b_mlp_5m/metrics_5m_coverage.json"  # 规格书 3.1 的覆盖率报告（本包自己的入库汇总，只读）
P15_GRID_DIR = "outputs/p15_dev_5m_grid"  # 5 分钟网格导出产物（本地明细；第二批三场快照登记的就是它，本模块只核对登记、不读它）
P15_RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)：两条只读参照 + 第一批四场 + 第二批三场
    ("G2-0", "p13a_base"), ("M0", "p14_g2_p"),
    ("M1", "p15_m1_mlp_192"), ("M2", "p15_m2_mlp_384"), ("A0", "p15_a0_mlp_96_micro"), ("A1", "p15_a1_mlp_192_micro"),
    ("S0", "p15_s0_tcn_dual_zero"), ("S1", "p15_s1_tcn_dual_hour_mean"), ("S2", "p15_s2_tcn_dual_raw"),
)
P15_BASE, P15_MLP_BASE = "G2-0", "M0"  # 晋级判定的唯一参照（= P13_BASE）/ 衡量扩容与新信息增量的参照（= G2-P）
P15_BATCH1: tuple[str, ...] = ("M1", "M2", "A0", "A1")
P15_BATCH2: tuple[str, ...] = ("S0", "S1", "S2")
P15_CANDIDATES: tuple[str, ...] = (*P15_BATCH1, *P15_BATCH2)  # 六项核心标准的判定对象：第一批四场 + 第二批三场
P15_SLICE: tuple[str, str, str] = ("2022-12 ~ 2026-05（补充切片）", "2022-12-01", "2026-05-31")  # 规格书 4 的完整覆盖补充切片（只披露）
P15_RECENT = P13_ERAS[2][0]  # 晋级标准第 2 项的子时代：2023-12 ~ 2026-05
P15_PROMOTION: dict[str, float] = {key: P14_PROMOTION[key] for key in ("sharpe_gain", "recent_sharpe", "turnover_max", "abs_corr")}  # 沿用 G2 六项
P15_BOOT: dict[str, Any] = dict(P14_BOOT)  # 同一套重采样口径：10 天循环区块 × 10,000 次、种子 20261215、90% 置信区间
P15_CHECKS: tuple[tuple[str, str], ...] = P14_CHECKS  # 六项核心标准的原文（对照 G2-0）
P15_SPECS: dict[str, dict[str, Any]] = {  # 规格书 2 / 3.2 登记的结构常数
    "G2-0": {"kind": "lgbm"},
    "M0": {"kind": "mlp_multitask", "n_features": 28, "hidden1": 96, "hidden2": 64, "n_params": 9637, "micro": False},
    "M1": {"kind": "mlp_multitask", "n_features": 28, "hidden1": 192, "hidden2": 128, "n_params": 31557, "micro": False},
    "M2": {"kind": "mlp_multitask", "n_features": 28, "hidden1": 384, "hidden2": 256, "n_params": 112261, "micro": False},
    "A0": {"kind": "mlp_multitask", "n_features": 34, "hidden1": 96, "hidden2": 64, "n_params": 10213, "micro": True},
    "A1": {"kind": "mlp_multitask", "n_features": 34, "hidden1": 192, "hidden2": 128, "n_params": 32709, "micro": True},
    "S0": {"kind": dual.TCN_DUAL, "n_features": 28, "n_params": dual.param_count(), "micro": False, "view": g5.VIEW_ZERO},
    "S1": {"kind": dual.TCN_DUAL, "n_features": 28, "n_params": dual.param_count(), "micro": False, "view": g5.VIEW_HOUR_MEAN},
    "S2": {"kind": dual.TCN_DUAL, "n_features": 28, "n_params": dual.param_count(), "micro": False, "view": g5.VIEW_RAW},
}
P15_WIDTH_KEYS: tuple[str, ...] = ("hidden1", "hidden2")  # 第一批各场相对 G2-P 锁定超参只差这两个键
P15_CONTRASTS: tuple[tuple[str, tuple[tuple[int, str], ...]], ...] = (  # (名称, 「符号 × 实验」)：规格书要求全披露的对照（不择优单报）
    ("M1 − M0（主容量检验）", ((1, "M1"), (-1, "M0"))),
    ("M2 − M1（继续扩容边际收益）", ((1, "M2"), (-1, "M1"))),
    ("A0 − M0（小模型新增信息效应）", ((1, "A0"), (-1, "M0"))),
    ("A1 − M1（主聚合特征检验）", ((1, "A1"), (-1, "M1"))),
    ("(A1 − M1) − (A0 − M0)（更宽网络是否更能吸收 6 维微结构）", ((1, "A1"), (-1, "M1"), (-1, "A0"), (1, "M0"))),
    ("S1 − S0", ((1, "S1"), (-1, "S0"))),
    ("S2 − S0", ((1, "S2"), (-1, "S0"))),
    ("S2 − S1（主比较：小时内轨迹相对小时均值的增量）", ((1, "S2"), (-1, "S1"))),
    *((f"{code} − G2-0（晋级标准第 1 项）", ((1, code), (-1, P15_BASE))) for code in P15_CANDIDATES),
)
P15_QUOTED: dict[str, dict[str, float]] = {  # 规格书 1.1 抄录的两条参照数字（全期 0.08% 净夏普 / 近期 / 年化换手）：与入库汇总对一遍
    "G2-0": {"sharpe": 0.963, "recent_sharpe": 1.286, "turnover": 66.9}, "M0": {"sharpe": 1.040, "recent_sharpe": 0.641, "turnover": 126.7},
}
P15_QUOTED_TOL: dict[str, float] = {"sharpe": 5e-4, "recent_sharpe": 5e-4, "turnover": 5e-2}  # 抄录容差 = 半个末位（净夏普抄 3 位小数，换手抄 1 位）
P15_BATCH2_DEFERRAL: dict[str, str] = {  # 研发团队 2026-12-17 的裁定（阶段十六任务书 Step 0）：第二批三场暂缓、工程底座保留
    "ruled_on": "2026-12-17",
    "reason": "第一批的瓶颈在换手与监督目标（逐样本标签缺少时间 / 成本的全局视角），在换手归因与交易成本感知训练完成之前，继续投入 5 分钟序列训练的优先级低",
    "kept": "双分支 TCN 的代码、配置、单测与 5 分钟网格导出产物全部原样保留（不删代码、不删测试）；恢复时按折完成标记续跑，落盘后本报告自动补全第二批",
}
P15_DEFERRED_LABEL = "未执行（第二批暂缓）"


def p15_batch2_status(root: Path | str) -> dict[str, Any]:
    """第二批三场的落盘状态：有入库汇总的算已落盘，没有的算暂缓（研发团队 2026-12-17 的裁定，见 :data:`P15_BATCH2_DEFERRAL`）；
    ``status`` 取 landed / partial / deferred。两条参照与第一批四场必须齐全，不在此列（缺失即报错）。"""
    run_of = dict(P15_RUNS)
    landed = tuple(code for code in P15_BATCH2 if (Path(root) / AI_DIR / run_of[code] / "summary.json").exists())
    deferred = tuple(code for code in P15_BATCH2 if code not in landed)
    status = "landed" if not deferred else ("deferred" if not landed else "partial")
    return {"status": status, "landed": landed, "deferred": deferred, "ruling": None if not deferred else dict(P15_BATCH2_DEFERRAL)}


def load_p15_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场阶段十五-B 运行（或只读参照）的入库汇总：:func:`load_p13_run` 的全部内容，外加阶段十五-B 的登记——真实输入宽度、
    分钟分支结构（第二批）、同口径训练曲线汇总与「无法估计的附加列」（有则照录，没有记 None）。"""
    run = load_p13_run(code, run_id, root)
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    run.update(
        n_features=summary["model"].get("n_features"), minute_branch=summary.get("minute_branch"),
        training_curves=summary.get("training_curves"), unestimatable=summary.get("unestimatable_columns"),
    )
    return run


def p15_levels(model: dict[str, Any]) -> dict[str, Any]:
    """一场运行的总览数：0.08% 档跨组中位净夏普、夏普极差、年化换手（跨组中位）。"""
    sharpes = [model["seed_levels"][group][BASE_TAG]["sharpe"] for group in model["seeds"]]
    turnover = [model["seed_turnover_annual"][group][BASE_TAG] for group in model["seeds"]]
    return {
        "sharpe": _median_of(sharpes), "spread": (max(sharpes) - min(sharpes)) if not any(_blank(v) for v in sharpes) else None,
        "turnover": _median_of(turnover),
    }


def check_p15_runs(models: dict[str, dict[str, Any]], root: Path, *, deferred: tuple[str, ...] = ()) -> dict[str, Any]:
    """受控实验自洽核对（阶段十五-B）：窗口 / 折数 / 映射 / 集成分组 / 封存声明 / D0 状态机常数 / 模型结构常数逐场核对，并把规格书
    1.1 抄录的两条参照数字与入库汇总对一遍；任何一项对不上直接报错。``deferred`` 是暂缓（没有入库汇总）的第二批代号，其余必须齐全。"""
    if not set(deferred) <= set(P15_BATCH2):
        raise ValueError(f"暂缓的只能是第二批三场 {P15_BATCH2}，收到 {deferred}")
    expected = [code for code, _ in P15_RUNS if code not in deferred]
    if list(models) != expected:
        raise ValueError(f"阶段十五-B 的实验集合不是登记的 {expected}")
    windows = {(m["window"]["oos_start"], m["window"]["oos_end"], m["window"]["n_folds"]) for m in models.values()}
    if len(windows) != 1:
        raise ValueError("各场的样本外窗口 / 折数不一致，不能同台对比")
    window = next(iter(models.values()))["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (P13_DEV_START, P13_DEV_END, P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    base_mapping = models[P15_BASE]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("signal_mode"), base_mapping.get("weight_state_mode"),
            base_mapping.get("net_exposure_cap"), base_mapping.get("portfolio_vol_target_ann")) != (24, "cs_demean", "mtm", 0.20, 0.15):
        raise ValueError(f"交易映射不是锁定的 24H 决策 + cs_demean + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    details: dict[str, Any] = {"window": dict(window), "kinds": {}, "n_params": {}, "n_features": {}, "sealed": True, "runs": {}, "quoted": {}}
    for code, run in models.items():
        spec = P15_SPECS[code]
        if run["kind"] != spec["kind"]:
            raise ValueError(f"{code} 的模型 {run['kind']!r} 不是登记的 {spec['kind']!r}")
        if run["mapping"] != base_mapping:
            raise ValueError(f"{code} 的交易映射与 G2-0 不一致：{run['mapping']}")
        if [tuple(g["seeds"]) for g in run["ensemble"]["groups"]] != list(P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与锁定的三组不符")
        if (run["funding_filter_block"] or {}).get("cap") != P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值不是沿用的 {P11_FUNDING_CAP}")
        if (run.get("upgrade") or {}).get("crash_guard") is not None:
            raise ValueError(f"{code} 登记了崩盘防线，阶段十五-B 的决策规则应全部固定为 D0（关闭 crash_guard）")
        if run.get("reused_predictions_from") is not None:
            raise ValueError(f"{code} 应为本场训练（无预测复用），却登记了复用来源 {run['reused_predictions_from']}")
        summary = _read_summary(root / AI_DIR / run["run_id"] / "summary.json")
        if summary.get("calibration"):
            raise ValueError(f"{code} 登记了 D1 校准，阶段十五-B 的决策规则应全部固定为 D0（关闭 D1）")
        snapshot = yaml.safe_load((root / AI_DIR / run["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        data = snapshot.get("data") or {}
        if str(data.get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(data.get("end", ""))[:10] != P13_DEV_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if data.get("panel_dir") != "outputs/p13a_dev_panels/panel":
            raise ValueError(f"{run['run_id']} 的面板目录 {data.get('panel_dir')!r} 不是 data_ext 导出的开发验证面板")
        if datetime.fromisoformat(str(run["window"].get("panel_end") or window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run['run_id']} 的样本外窗口右端 {run['window'].get('panel_end') or window['panel_end']} 不在封存起点之前")
        for field in ("oos_start", "oos_end", "n_folds"):
            if run["window"].get(field) != window.get(field):
                raise ValueError(f"{run['run_id']} 的样本外窗口 {field} 与 G2-0 不一致")
        trading = snapshot.get("trading") or {}
        if trading.get("rebalance_deadband") != 0.03 or float(trading.get("entry_thresh", 0)) != 0.002 or float(trading.get("exit_thresh", 0)) != 0.0004:
            raise ValueError(f"{run['run_id']} 的 D0 状态机常数不是规格书锁定的 0.0020 / 0.0004 / 0.03")
        model, window_block = snapshot.get("model") or {}, snapshot.get("window") or {}
        if model.get("kind") != spec["kind"] or ("n_params" in spec and int(run["n_params"] or 0) != spec["n_params"]):
            raise ValueError(f"{run['run_id']} 的 model.kind / 参数量 {model.get('kind')!r} / {run['n_params']} 不是登记的 {spec['kind']!r} / {spec.get('n_params')}")
        if spec["kind"] == dual.TCN_DUAL:
            if model.get("params") != {**dataclasses.asdict(dual.DualParams()), "minute_view": spec["view"]}:
                raise ValueError(f"{run['run_id']} 的双分支 TCN 超参不是规格书 3.2 锁定的（分钟视图 {spec['view']}）：{model.get('params')}")
            if data.get("grid_5m_dir") != P15_GRID_DIR or window_block.get("extended_features"):
                raise ValueError(f"{run['run_id']} 应只读登记的 5 分钟网格导出产物，且不带入第一批的 6 维聚合特征")
            branch = run["minute_branch"] or {}
            if branch.get("view") != spec["view"] or sum(branch.get("n_params_by_branch", {}).values()) != spec["n_params"]:
                raise ValueError(f"{run['run_id']} 的分钟分支登记与规格书不符：{branch}")
            locked = dual.DualParams()  # 上面已核对配置快照的超参 = 锁定超参 + 分钟视图：入库汇总登记的执行口径必须与之一致
            if branch.get("execution") != {"mixed_precision": locked.mixed_precision, "cudnn_benchmark": locked.cudnn_benchmark,
                                          "deterministic": locked.deterministic, "eval_batch": dual.EVAL_BATCH}:
                raise ValueError(f"{run['run_id']} 登记的执行口径与配置里的工程提速参数不符：{branch.get('execution')}")
        elif spec["kind"] != "lgbm":
            if model.get("params") != {**P14_MLP_PARAMS_LOCKED, **{key: spec[key] for key in P15_WIDTH_KEYS}}:
                raise ValueError(f"{run['run_id']} 的 MLP 超参不是「G2-P 锁定超参只换隐藏层宽度」：{model.get('params')}")
            if run["n_features"] != spec["n_features"]:
                raise ValueError(f"{run['run_id']} 的输入宽度 {run['n_features']} 不是登记的 {spec['n_features']}")
            if bool(window_block.get("extended_features")) != spec["micro"]:
                raise ValueError(f"{run['run_id']} 的 window.extended_features 与登记的「是否带 6 维 micro_5m」不符")
            groups = list(window_block.get("extended_feature_groups") or [])
            if spec["micro"] and (groups != ["micro_5m"] or data.get("aux_panel_dir") != P13_AUX_DIR):
                raise ValueError(f"{run['run_id']} 的扩展特征分组 {groups} / 扩展面板 {data.get('aux_panel_dir')!r} 不是登记的 [micro_5m] / {P13_AUX_DIR}")
            if not spec["micro"] and groups:
                raise ValueError(f"{run['run_id']} 不应登记扩展特征分组：{groups}")
        details["kinds"][code], details["n_params"][code], details["n_features"][code] = run["kind"], run["n_params"], run["n_features"]
        details["runs"][code] = {"stage": summary.get("stage"), "training_curves": bool(run["training_curves"]), "minute_view": spec.get("view")}
    for code, quoted in P15_QUOTED.items():
        levels = p15_levels(models[code])
        got = {**levels, "recent_sharpe": p13_slices(models[code], (P13_ERAS[2],))[P15_RECENT]["sharpe"]["median"]}
        for key, value in quoted.items():
            if got[key] is None or abs(float(got[key]) - value) > P15_QUOTED_TOL[key] + 1e-9:
                raise ValueError(f"规格书 1.1 抄录的 {code} {key} = {value} 与入库汇总 {got[key]} 不符（容差 {P15_QUOTED_TOL[key]}）")
        details["quoted"][code] = got
    return details

def p15_resamples(
    models: dict[str, dict[str, Any]], metric: str, *, block_days: int, n_boot: int, seed: int,
) -> dict[str, Any]:
    """全部实验的 3 组日收益对齐到共同日期、共用同一组循环区块；逐实验给每个集成组在每个重采样样本上的统计量 ``[组, 重采样]``
    与原始序列的点统计量（``metric`` = ``sharpe`` / ``total_return``，与 :func:`_paired_boot` 用同一对原语）。"""
    source = {f"{code}|{group}": models[code]["daily"][group] for code in models for group in models[code]["seeds"]}
    _, aligned = align_series(source)
    n = aligned[next(iter(aligned))].size
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    per: dict[str, Any] = {}
    for code, model in models.items():
        names = [f"{code}|{group}" for group in model["seeds"]]
        if metric == "sharpe":
            per[code] = {"samples": np.vstack([_block_sharpes(aligned[name], index, n_boot) for name in names]),
                         "points": [float(bt.sharpe_of(aligned[name])) for name in names]}
        elif metric == "total_return":
            per[code] = {"samples": np.vstack([_block_totals(aligned[name], index) for name in names]),
                         "points": [_daily_total(aligned[name]) for name in names]}
        else:
            raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    return {"metric": metric, "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "per": per}


def p15_contrast(res: dict[str, Any], terms: tuple[tuple[int, str], ...], *, confidence: float) -> dict[str, Any]:
    """一项对照 ``Σ 符号 × 实验``：逐重采样样本先取各实验的跨组中位数再加权求和（各项共用同一组区块）；点估计是原始序列的
    同一统计量（与入库汇总同口径）。置信区间取分布的两端分位；只有两项时与 :func:`_paired_boot` 逐位相同。"""
    if not terms:
        raise ValueError("对照至少要有一项")
    diff, point, levels = np.zeros(res["n_boot"]), 0.0, {}
    for sign, code in terms:
        entry = res["per"][code]
        diff = diff + sign * np.median(entry["samples"], axis=0)
        levels[code] = float(np.median(entry["points"]))
        point += sign * levels[code]
    bounds = _interval(diff, (1.0 - confidence) / 2.0)
    low, high = bounds["ci_low"], bounds["ci_high"]
    excludes = low is not None and high is not None and (low > 0.0 or high < 0.0)
    return {
        "metric": res["metric"], "terms": [[sign, code] for sign, code in terms], "levels": levels, "point": point,
        "ci_low": low, "ci_high": high, "excludes_zero": excludes, "uncertain": not excludes,
        "n_days": res["n_days"], "block_days": res["block_days"], "n_boot": res["n_boot"], "seed": res["seed"], "confidence": confidence,
    }


def p15_bootstrap(
    models: dict[str, dict[str, Any]], *, block_days: int = int(P15_BOOT["block_days"]), n_boot: int = int(P15_BOOT["n_boot"]),
    seed: int = int(P15_BOOT["seed"]), confidence: float = float(P15_BOOT["confidence"]),
) -> dict[str, Any]:
    """规格书 4 的配对区块 Bootstrap：:data:`P15_CONTRASTS` 的每一项对照（含双重差分）在净夏普与复利净收益两个统计量上的
    点估计与置信区间；全部对照共用同一组 10 天循环区块。区间含 0 标「证据不足」。第二批暂缓（没有入库汇总）时，涉及它的对照
    两个统计量都记 None 并在 ``missing`` 里列出缺席的代号，其余对照照算（区块与落全时相同）。"""
    res = {metric: p15_resamples(models, metric, block_days=block_days, n_boot=n_boot, seed=seed) for metric in ("sharpe", "total_return")}
    contrasts: dict[str, Any] = {}
    for name, terms in P15_CONTRASTS:
        missing = sorted({code for _, code in terms if code not in models})
        contrasts[name] = (
            {metric: p15_contrast(res[metric], terms, confidence=confidence) for metric in res} if not missing
            else {**{metric: None for metric in res}, "missing": missing}
        )
    return {"block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "n_days": res["sharpe"]["n_days"], "contrasts": contrasts}


def p15_fit_facts(root: Path, run: dict[str, Any]) -> dict[str, Any] | None:
    """逐种子 × 折的训练诊断（M0 / 第一批 / 第二批；LightGBM 参照返回 None）：主任务验证损失（早停盯着的同一个量，最佳轮上）、
    最佳轮分布、「第 1 轮即最优」与早停折次、单折秒数与显存峰值；有同口径训练曲线汇总的另照录拟合段 / 验证段主任务损失。"""
    if run["kind"] == "lgbm":
        return None
    summary = _read_summary(root / AI_DIR / run["run_id"] / "summary.json")
    folds = [fold for member in summary["runs"].values() for member_folds in (member["training"].get("members") or {}).values() for fold in member_folds]
    epochs = [int(fold["best_epoch"]) for fold in folds if fold.get("best_epoch") is not None]
    losses = [float(fold["val_loss"]) for fold in folds if fold.get("val_loss") is not None]
    seconds = [float(fold["seconds"]) for fold in folds if fold.get("seconds") is not None]
    gpu = [float(fold["peak_gpu_mb"]) for fold in folds if fold.get("peak_gpu_mb") is not None]
    max_epochs = int(run["params"].get("max_epochs", 0) or 0)
    curves = run.get("training_curves") or None

    def spread(values: list[float]) -> dict[str, Any]:
        return {"median": float(np.median(values)), "min": min(values), "max": max(values)} if values else {"median": None, "min": None, "max": None}

    return {
        "n_params": int(run["n_params"]), "n_features": run["n_features"], "n_fits": len(epochs),
        "val_loss": spread(losses), "best_epoch": spread([float(value) for value in epochs]),
        "n_first_epoch_best": int(sum(1 for value in epochs if value == 1)),
        "n_early_stopped": int(sum(1 for fold in folds if max_epochs and (fold.get("n_epochs") or 0) < max_epochs)), "max_epochs": max_epochs,
        "seconds_median": float(np.median(seconds)) if seconds else None, "seconds_total": float(np.sum(seconds)) if seconds else None,
        "peak_gpu_mb": float(max(gpu)) if gpu else None, "devices": sorted({str(fold.get("device")) for fold in folds if fold.get("device")}),
        "curves": None if curves is None else {
            "n_runs": int(curves["n_runs"]), "fit_main": dict(curves["median_fit_main"]), "val_main": dict(curves["median_val_main"]),
            "gap_val_minus_fit": dict(curves["median_gap_val_minus_fit"]), "basis": str(curves["basis"]),
        },
    }


def p15_promotion(
    models: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], correlation: dict[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """规格书 4 的晋级判定：六项核心标准沿用 G2（唯一参照 G2-0 = P13_BASE）逐候选判定；达标只进复核名单，封存盲测集照旧封存。
    第二批暂缓的候选不判定、记在 ``deferred`` 里。"""
    base = p15_levels(models[P15_BASE])
    base.update(recent_sharpe=eras[P15_BASE][P15_RECENT]["sharpe"]["median"], sharpe_floor=None if base["sharpe"] is None else base["sharpe"] + P15_PROMOTION["sharpe_gain"])
    candidates = [code for code in P15_CANDIDATES if code in models]
    out: dict[str, Any] = {"base": base, "recent_era": P15_RECENT, "sealed": sealed, "gate_1": gate_1, "candidates": {},
                           "deferred": [code for code in P15_CANDIDATES if code not in models]}
    for code in candidates:
        levels = p15_levels(models[code])
        recent = eras[code][P15_RECENT]["sharpe"]["median"]
        gain = None if levels["sharpe"] is None or base["sharpe"] is None else levels["sharpe"] - base["sharpe"]
        rho = correlation["max_abs_median"][code]
        checks = {
            "sharpe_gain": {"label": f"21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +{P15_PROMOTION['sharpe_gain']:.2f}", "value": gain,
                            "threshold": P15_PROMOTION["sharpe_gain"], "passed": gain is not None and gain >= P15_PROMOTION["sharpe_gain"]},
            "recent_sharpe": {"label": f"{P15_RECENT_LABEL} 子时代 0.08% 档中位净夏普 ≥ {P15_PROMOTION['recent_sharpe']:.2f}", "value": recent,
                              "threshold": P15_PROMOTION["recent_sharpe"], "passed": recent is not None and recent >= P15_PROMOTION["recent_sharpe"]},
            "seed_range": {"label": "种子组净夏普极差（max − min）低于 G2-0", "value": levels["spread"], "threshold": base["spread"],
                           "passed": levels["spread"] is not None and base["spread"] is not None and levels["spread"] < base["spread"]},
            "turnover": {"label": f"21 折年化单边换手 ≤ {P15_PROMOTION['turnover_max']:.1f}×", "value": levels["turnover"],
                         "ceiling": P15_PROMOTION["turnover_max"], "passed": levels["turnover"] is not None and levels["turnover"] <= P15_PROMOTION["turnover_max"]},
            "corr": {"label": f"与 T3_ASVOL 日收益相关性 abs(ρ) ≤ {P15_PROMOTION['abs_corr']:.2f}（重叠窗 {P13_RULE_SEGMENT}）", "value": rho,
                     "threshold": P15_PROMOTION["abs_corr"], "passed": correlation["complete"] and rho is not None and rho <= P15_PROMOTION["abs_corr"]},
            "gate_1": {"label": "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过", "value": gate_1, "sealed": sealed,
                       "passed": gate_1 == "passed" and sealed},
        }
        n_core = sum(1 for check in checks.values() if check["passed"])
        out["candidates"][code] = {
            "sharpe": levels["sharpe"], "recent_sharpe": recent, "spread": levels["spread"], "turnover": levels["turnover"],
            "checks": checks, "n_core_passed": n_core, "review": n_core == len(checks),
        }
    out["review_list"] = [code for code in candidates if out["candidates"][code]["review"]]
    return out


P15_SIG_POS, P15_SIG_NEG, P15_WEAK_POS, P15_NOT_POS, P15_UNKNOWN = (
    "区间不含 0（显著为正）", "区间不含 0（显著为负）", "方向为正但区间含 0（证据不足）", "方向不为正（点估计 ≤ 0）", "无法判定",
)


def p15_direction(item: dict[str, Any] | None) -> str:
    """一项对照的机械判读：区间不含 0 → 显著为正 / 显著为负；含 0 且点估计 > 0 → 方向为正但证据不足；否则方向不为正。"""
    if item is None or _blank(item.get("point")):
        return P15_UNKNOWN
    if not item["uncertain"]:
        return P15_SIG_POS if item["point"] > 0 else P15_SIG_NEG
    return P15_WEAK_POS if item["point"] > 0 else P15_NOT_POS


def p15_coverage_facts(root: Path) -> dict[str, Any] | None:
    """规格书 3.1 覆盖率报告里的三个数（只读本包自己的入库汇总）：第 1 折 / 第 21 折拟合段里带分钟分支输入的样本占比，
    以及补充切片里样本外样本的占比；报告缺失时如实记 None。"""
    path = root / P15_COVERAGE
    if not path.exists():
        return None
    coverage = json.loads(path.read_text(encoding="utf-8"))["coverage"]
    folds = coverage.get("folds", {}).get("train_4h") or []
    if len(folds) < 2:
        return None
    return {
        "first_fold_fit_any": float(folds[0]["fit"]["any"]["valid_ratio"]), "last_fold_fit_any": float(folds[-1]["fit"]["any"]["valid_ratio"]),
        "slice_test_any": float(coverage["selections"]["train_4h"]["slice_test"]["any"]["valid_ratio"]),
        "n_folds": len(folds), "source": P15_COVERAGE,
    }

(P15_C_M1M0, P15_C_M2M1, P15_C_A0M0, P15_C_A1M1, P15_C_DID, P15_C_S1S0, P15_C_S2S0, P15_C_S2S1) = [name for name, _ in P15_CONTRASTS[:8]]
P15_WHOLE = "2021-03 ~ 2026-05（全窗）"
P15_RECENT_LABEL, P15_SLICE_LABEL = "2023-12 ~ 2026-05", "2022-12 ~ 2026-05"  # 表头用的短标签（切分名本身带括号说明）


def p15_answers(
    bootstrap: dict[str, Any], models: dict[str, dict[str, Any]], fits: dict[str, Any], eras: dict[str, dict[str, Any]],
    promotion: dict[str, Any], coverage: dict[str, Any] | None,
) -> dict[str, Any]:
    """首页一页摘要的四个直答：全部由入库汇总与配对 Bootstrap 的数字机械生成，判读规则写在各键的 ``rule`` 里（不手写任何数字）。"""
    contrasts = bootstrap["contrasts"]

    def brief(name: str) -> dict[str, Any]:
        item = contrasts[name]["sharpe"]
        if item is None:  # 第二批暂缓：对照没有执行
            return {"point": None, "ci_low": None, "ci_high": None, "uncertain": True, "direction": P15_UNKNOWN}
        return {**{key: item[key] for key in ("point", "ci_low", "ci_high", "uncertain")}, "direction": p15_direction(item)}

    m1, m2 = brief(P15_C_M1M0), brief(P15_C_M2M1)
    val = {code: (fits[code]["val_loss"] or {}).get("median") for code in ("M0", "M1", "M2")}
    first = {code: fits[code]["n_first_epoch_best"] / max(int(fits[code]["n_fits"]), 1) for code in ("M0", "M1", "M2")}
    lower = all(value is not None for value in val.values()) and val["M1"] < val["M0"]
    if m1["direction"] == P15_SIG_POS and lower:
        verdict = "有欠拟合证据"
    elif m1["direction"] == P15_SIG_POS:
        verdict = "净夏普显著改善但主任务验证损失没有下降"
    elif m1["point"] > 0:
        verdict = "方向一致但证据不足"
    else:
        verdict = "没有欠拟合证据"
    underfit = {
        "verdict": verdict, "rule": "「有欠拟合证据」= M1 − M0 的净夏普 90% 区间不含 0 且为正，同时 M1 的主任务验证损失（种子 × 折中位）低于 M0；"
                                    "「方向一致但证据不足」= 点估计为正但区间含 0；「没有欠拟合证据」= 点估计 ≤ 0",
        "m1_minus_m0": m1, "m2_minus_m1": m2, "val_loss": val, "first_epoch_share": first,
        "m1_reaches_promotion_line": bool(m1["point"] >= P15_PROMOTION["sharpe_gain"]),
    }
    a0, a1, did = brief(P15_C_A0M0), brief(P15_C_A1M1), brief(P15_C_DID)
    if a0["direction"] == P15_SIG_POS and a1["direction"] == P15_SIG_POS:
        verdict = "扣费后有净增益"
    elif a0["point"] > 0 and a1["point"] > 0:
        verdict = "方向为正但证据不足"
    else:
        verdict = "没有净增益"
    micro = {
        "verdict": verdict, "rule": "「扣费后有净增益」= A0 − M0 与 A1 − M1 的净夏普 90% 区间都不含 0 且为正；「方向为正但证据不足」= 两项点估计都为正"
                                    "但至少一项区间含 0；「没有净增益」= 至少一项点估计 ≤ 0",
        "a0_minus_m0": a0, "a1_minus_m1": a1, "difference_in_differences": did,
    }
    s10, s20, s21 = brief(P15_C_S1S0), brief(P15_C_S2S0), brief(P15_C_S2S1)
    verdicts = {
        P15_SIG_POS: "小时内轨迹相对小时均值有显著增量", P15_SIG_NEG: "小时内轨迹相对小时均值显著更差",
        P15_WEAK_POS: "方向为正但证据不足", P15_NOT_POS: "方向不为正", P15_UNKNOWN: "无法判定",
    }
    deferred = [code for code in P15_BATCH2 if code not in models]
    minute = {
        "verdict": "无法判定（第二批暂缓）" if deferred else verdicts[s21["direction"]],
        "rule": ("第二批三场经研发团队裁定暂缓、没有入库汇总：主比较 S2 − S1 等对照未执行，直答「无法判定」，不拿第一批的数字代替；落盘后按同一规则判定。"
                 if deferred else
                 "只看主比较 S2 − S1 的净夏普 90% 区间：不含 0 且为正 → 有显著增量；不含 0 且为负 → 显著更差；含 0 且点估计 > 0 → 方向为正但证据不足；"
                 "点估计 ≤ 0 → 方向不为正"),
        "s2_minus_s1": s21, "s1_minus_s0": s10, "s2_minus_s0": s20, "deferred": deferred,
        "sharpe_by_window": {
            code: {
                P15_WHOLE: p15_levels(models[code])["sharpe"], P15_SLICE[0]: eras[code][P15_SLICE[0]]["sharpe"]["median"],
                P15_RECENT: eras[code][P15_RECENT]["sharpe"]["median"],
            }
            for code in P15_BATCH2 if code in models
        },
        "coverage": coverage,
    }
    keep = {
        "review_list": list(promotion["review_list"]),
        "n_core_passed": {code: promotion["candidates"][code]["n_core_passed"] for code in promotion["candidates"]},
        "deferred": list(promotion.get("deferred") or []),
        "rule": "六项核心标准全达的候选只进复核名单（不等于晋级，也不解封 2026-06-01 起的封存盲测集）；其余不留；暂缓的第二批不判定",
        "gate_1": promotion["gate_1"],
    }
    return {"underfit": underfit, "micro": micro, "minute": minute, "keep": keep}


def _p15_brief_text(label: str, item: dict[str, Any]) -> str:
    """首页一格里的对照数字；没有执行（第二批暂缓）的对照如实写明，不留空。"""
    if _blank(item.get("point")):
        return f"{label} {P15_DEFERRED_LABEL}"
    return f"{label} {_p15_ci(item, lambda v: fmt(v, 3))}（{item['direction']}）"


def _p15_ci(item: dict[str, Any], render) -> str:
    return f"{_signed(item['point'], render)} [{_signed(item['ci_low'], render)}, {_signed(item['ci_high'], render)}]"


def _p15_summary_section(data: dict[str, Any]) -> Block:
    underfit, micro, minute, keep = (data["answers"][key] for key in ("underfit", "micro", "minute", "keep"))
    three = lambda v: fmt(v, 3)  # noqa: E731
    val, share, by_window, coverage = underfit["val_loss"], underfit["first_epoch_share"], minute["sharpe_by_window"], minute["coverage"]
    coverage_text = (
        f"分钟分支输入在拟合段样本里的占比：第 1 折 {pct(coverage['first_fold_fit_any'])} → 第 {coverage['n_folds']} 折 {pct(coverage['last_fold_fit_any'])}；"
        f"补充切片（{P15_SLICE_LABEL}）的样本外样本里 {pct(coverage['slice_test_any'])}（见覆盖率报告）" if coverage else "覆盖率报告缺失"
    )
    rows = [
        [
            "① 9,637 参数多任务 MLP（M0）欠拟合证据", f"**{underfit['verdict']}**",
            f"M1 − M0 净夏普 {_p15_ci(underfit['m1_minus_m0'], three)}（{underfit['m1_minus_m0']['direction']}）；M2 − M1 {_p15_ci(underfit['m2_minus_m1'], three)}"
            f"（{underfit['m2_minus_m1']['direction']}）。主任务验证损失（种子 × 折中位）M0 {fmt(val.get('M0'), 4)} → M1 {fmt(val.get('M1'), 4)} → M2 {fmt(val.get('M2'), 4)}；"
            f"「第 1 轮即最优」的折次占比 M0 {pct(share.get('M0'))} → M1 {pct(share.get('M1'))} → M2 {pct(share.get('M2'))}。"
            + ("M1 − M0 已达 +0.15 的晋级线" if underfit["m1_reaches_promotion_line"] else f"M1 − M0 未到 +{P15_PROMOTION['sharpe_gain']:.2f} 的晋级线") + "。",
        ],
        [
            "② 6 维 micro_5m 聚合特征扣费后的净增益", f"**{micro['verdict']}**",
            f"A0 − M0 {_p15_ci(micro['a0_minus_m0'], three)}（{micro['a0_minus_m0']['direction']}）；A1 − M1 {_p15_ci(micro['a1_minus_m1'], three)}"
            f"（{micro['a1_minus_m1']['direction']}）；双重差分 (A1 − M1) − (A0 − M0) {_p15_ci(micro['difference_in_differences'], three)}"
            f"（{micro['difference_in_differences']['direction']}）",
        ],
        [
            "③ 288 槽 5 分钟原始轨迹 vs 小时均值", f"**{minute['verdict']}**",
            "；".join((
                _p15_brief_text("S2 − S1", minute["s2_minus_s1"]), _p15_brief_text("S1 − S0", minute["s1_minus_s0"]),
                _p15_brief_text("S2 − S0", minute["s2_minus_s0"]),
            )) + "。"
            + (f"第二批 {' / '.join(f'`{code}`' for code in minute['deferred'])} 经研发团队 {P15_BATCH2_DEFERRAL['ruled_on']} 裁定暂缓、没有入库汇总，"
               "工程底座全部保留，落盘后本报告自动补全。" if minute["deferred"] else
               "净夏普（全窗 / 补充切片 " + P15_SLICE_LABEL + " / 近期 " + P15_RECENT_LABEL + "）：" + "；".join(
                   f"{code} {fmt(by_window[code][P15_WHOLE], 2)} / {fmt(by_window[code][P15_SLICE[0]], 2)} / {fmt(by_window[code][P15_RECENT], 2)}"
                   for code in P15_BATCH2 if code in by_window
               ) + "。")
            + coverage_text,
        ],
        [
            "④ 去留与提名", ("**入复核名单：" + "、".join(f"`{code}`" for code in keep["review_list"]) + "**") if keep["review_list"] else "**没有候选进入复核名单**",
            "六项核心标准通过项数：" + "、".join(f"`{code}` {keep['n_core_passed'][code]} / 6" for code in keep["n_core_passed"])
            + ("" if not keep.get("deferred") else "；" + "、".join(f"`{code}`" for code in keep["deferred"]) + " 暂缓、不判定")
            + "。达标只进复核名单，不等于晋级；封存盲测集（2026-06-01 起）一个字节都没有读，继续封存。",
        ],
    ]
    note = (
        "每格的净夏普差都是 0.08% 基准档跨 3 个集成组中位数之差（点估计）与 10 天循环区块 × 10,000 次配对 Bootstrap 的 90% 置信区间"
        f"（种子 {int(P15_BOOT['seed'])}）；区间含 0 一律标「证据不足」。判读规则写在各键的 `rule` 里（`comparison.json` 的 `answers`），"
        "全部由入库汇总机械生成。"
    )
    return ("0. 一页摘要：四个核心问题", note, ["问题", "直答", "关键数字"], rows)


def _p15_row(code: str, run: dict[str, Any]) -> list[str]:
    """:func:`_p14_row` 的全部列，外加最差自然月、真实输入宽度与参数量。"""
    return [
        *_p14_row(code, run),
        _median_text([run["seed_levels"][group][BASE_TAG]["worst_month"] for group in run["seeds"]], lambda v: pct(v)),
        str(run["n_features"]) if run.get("n_features") is not None else DASH,
        fmt(run["n_params"], 0) if run.get("n_params") is not None else DASH,
    ]


def _p15_main_section(data: dict[str, Any]) -> Block:
    rows = [[*_p15_row(code, data["runs"][code]), data["facts"]["kinds"][code]] for code in data["codes"]]
    deferred = data["batch2_status"]["deferred"]
    note = (
        "每格是 3 个集成组的中位数 [min, max]；夏普极差 = 3 组 0.08% 档净夏普的 max − min（单个数）。除「净夏普 · 各档」外的各列都在 0.08% 基准档上；"
        "年化换手 = 月度单边换手 × 12；手续费拖拽 / 年 = 基准档手续费合计 ÷ 年数（净值单位）。净夏普在日权益序列上按 365 天年化，各档都已扣除真实资金费率。"
        "`G2-0`（= 阶段十三-A 的 `P13_BASE`）与 `M0`（= 阶段十四的 `G2-P`）是只读参照，不参与判定。"
        + ("" if not deferred else f"第二批 {' / '.join(f'`{code}`' for code in deferred)} 经研发团队 {P15_BATCH2_DEFERRAL['ruled_on']} 裁定暂缓，没有入库汇总，不在表内（见第 3 节）。")
    )
    header = [
        "实验", *(f"净夏普 · {LEVEL_LABELS[tag]}" for tag, _ in LEVELS), "夏普极差（max − min）", "日线 MDD", "年化收益", "年化换手（单边）",
        "手续费拖拽 / 年", "RankIC", "ICIR", "最差自然月", "输入宽度", "参数量", "模型",
    ]
    batch2 = ("第一批封口：两条参照 + 第一批四场；第二批三场暂缓" if len(deferred) == len(P15_BATCH2)
              else ("第一批封口：两条参照 + 第一批四场 + 第二批部分落盘" if deferred else "两条参照 + 第一批四场 + 第二批三场"))
    return (f"1. 21 折全窗总表（2021-03 ~ 2026-05；{batch2}）", note, header, rows)


def _p15_sides(terms: list[list[Any]]) -> tuple[list[str], list[str]]:
    return [code for sign, code in terms if sign > 0], [code for sign, code in terms if sign < 0]


def _p15_side_cell(codes: list[str], cells: dict[str, str], render=None) -> str:
    """一侧只有一场时取它在这一列的格子（传 ``render`` 时先格式化数值）；一侧含多场（双重差分）记 -。"""
    if len(codes) != 1:
        return DASH
    value = cells[codes[0]]
    return value if render is None else render(value)


def _p15_contrast_rows(names: tuple[str, ...], data: dict[str, Any]) -> list[list[str]]:
    runs, eras, three = data["runs"], data["eras"], (lambda v: fmt(v, 3))
    rows = []
    for name in names:
        item, total = (data["bootstrap"]["contrasts"][name][metric] for metric in ("sharpe", "total_return"))
        if item is None:
            rows.append([name, *(DASH for _ in P15_CONTRAST_HEADER[1:5]), P15_DEFERRED_LABEL, *(DASH for _ in P15_CONTRAST_HEADER[6:])])
            continue
        left, right = _p15_sides(item["terms"])
        levels, turnover, recent = item["levels"], {}, {}
        for code in (*left, *right):
            turnover[code] = fmt(p15_levels(runs[code])["turnover"], 1)
            recent[code] = fmt(eras[code][P15_RECENT]["sharpe"]["median"], 2)
        rows.append([
            name, _p15_side_cell(left, levels, three), _p15_side_cell(right, levels, three),
            _signed(item["point"], lambda v: fmt(v, 3)),
            f"[{_signed(item['ci_low'], lambda v: fmt(v, 3))}, {_signed(item['ci_high'], lambda v: fmt(v, 3))}]", p15_direction(item),
            _p15_ci(total, lambda v: pct(v)), f"{_p15_side_cell(left, turnover)} → {_p15_side_cell(right, turnover)}",
            f"{_p15_side_cell(left, recent)} → {_p15_side_cell(right, recent)}",
        ])
    return rows


P15_CONTRAST_HEADER = [
    "对照", "左 0.08% 净夏普", "右 0.08% 净夏普", "净夏普差（点估计）", "90% 置信区间", "判读", "净收益差 [90% 区间]", "年化换手 左 → 右",
    f"近期（{P15_RECENT_LABEL}）净夏普 左 → 右",
]


def _p15_batch1_section(data: dict[str, Any]) -> Block:
    note = (
        "对照 = 左 − 右（跨 3 组中位数之差）；双重差分 = (A1 − M1) − (A0 − M0)，四场共用同一组区块。年化换手与近期子时代净夏普各自取跨组中位数；"
        "双重差分两侧各含两场，不列单项。净收益差是 21 折复利净收益的同一口径对照。"
    )
    return (
        "2. 第一批：MLP 容量 × 6 维聚合特征（规格书 2 的全部对照，不择优单报）", note, P15_CONTRAST_HEADER,
        _p15_contrast_rows(tuple(name for name, _ in P15_CONTRASTS[:5]), data),
    )

def _p15_batch2_sections(data: dict[str, Any]) -> list[Block]:
    landed = [code for code in P15_BATCH2 if code in data["runs"]]
    if not landed:
        return [(
            "3. 第二批：暂缓（研发团队 2026-12-17 裁定，未执行）",
            f"第二批三场没有入库汇总：经研发团队 {P15_BATCH2_DEFERRAL['ruled_on']} 裁定暂缓——{P15_BATCH2_DEFERRAL['reason']}（阶段十六任务书）。"
            f"{P15_BATCH2_DEFERRAL['kept']}。规格书 3.2 的三组对照（`S1 − S0` / `S2 − S0` / 主比较 `S2 − S1`）都没有执行，问题 ③ 直答「无法判定」。",
            ["实验", "分钟分支输入（登记）", "状态"],
            [[code, f"`{P15_SPECS[code]['view']}`", "暂缓：没有入库汇总"] for code in P15_BATCH2],
        )]
    note = (
        "对照 = 左 − 右（跨 3 组中位数之差）；主比较是 S2 − S1（小时内轨迹相对小时均值的增量），同时披露 S1 − S0 与 S2 − S0。"
        "S0 的分钟分支数值与掩码全置零（阻断缺失模式泄露年代），S1 / S2 共用同一份通道与掩码。其余各列口径同第 2 节。"
        + ("" if len(landed) == len(P15_BATCH2) else f"{' / '.join(f'`{code}`' for code in P15_BATCH2 if code not in landed)} 暂缓，涉及的对照未执行。")
    )
    contrast = (
        "3. 第二批：288 槽 5 分钟轨迹 vs 小时均值（规格书 3.2 的三组对照，不择优单报）", note, P15_CONTRAST_HEADER,
        _p15_contrast_rows(tuple(name for name, _ in P15_CONTRASTS[5:8]), data),
    )
    rows = []
    for code in landed:
        run, eras = data["runs"][code], data["eras"][code]  # eras 已是这一场的切片：下面不再按代号取
        branch, levels = run["minute_branch"] or {}, p15_levels(run)
        empty = branch.get("n_empty_minute_window") or {}
        rows.append([
            code, str(branch.get("view_label") or DASH), fmt(levels["sharpe"], 3), fmt(eras[P15_SLICE[0]]["sharpe"]["median"], 3),
            fmt(eras[P15_RECENT]["sharpe"]["median"], 3), fmt(levels["turnover"], 1),
            f"{empty.get('fit', DASH)} / {empty.get('val', DASH)} / {empty.get('test', DASH)}",
            str((branch.get("n_params_by_branch") or {}).get("hour", DASH)), str((branch.get("n_params_by_branch") or {}).get("minute", DASH)),
            str((branch.get("n_params_by_branch") or {}).get("fusion_and_heads", DASH)),
        ])
    detail = (
        "3b. 第二批三组的窗口拆解与分钟分支登记（0.08% 基准档）",
        "净夏普是跨 3 组中位数：全窗、规格书 4 的补充切片（2022-12 ~ 2026-05，5 分钟数据完整覆盖的时段）与近期子时代"
        f"（{P15_RECENT_LABEL}）。「整窗全屏蔽样本」= 窗口 [t − 24h, t) 内没有任何有效槽的样本数（分钟分支输出硬置零），按第一个重复单元的"
        "拟合 / 验证 / 测试段合计；参数量按分支登记（小时行情分支 / 5 分钟分支 / 融合层与 5 个线性头），总和 = 闭式核对的总参数量。"
        + _p15_execution_note(data),
        ["实验", "分钟分支输入", "净夏普 · 全窗", f"净夏普 · 补充切片 {P15_SLICE_LABEL}", f"净夏普 · 近期 {P15_RECENT_LABEL}", "年化换手（单边）", "整窗全屏蔽样本 拟合 / 验证 / 测试",
         "参数量 · 小时分支", "参数量 · 分钟分支", "参数量 · 融合与头"],
        rows,
    )
    return [contrast, detail]


def _p15_execution_note(data: dict[str, Any]) -> str:
    """第二批三组登记的执行口径（研发团队 2026-12-17 的工程提速，只描述）：混合精度 / cudnn.benchmark / 确定性算法 / 评估批量，以及被短路掉的
    训练微批数（第一个重复单元的逐折合计）。入库汇总没有登记时如实说明。"""
    parts = []
    for code in P15_BATCH2:
        if code not in data["runs"]:
            continue
        branch = data["runs"][code]["minute_branch"] or {}
        item, skipped = branch.get("execution") or {}, branch.get("n_minute_skipped_batches") or {}
        if not item:
            continue
        parts.append(
            f"{code} {'bf16 autocast' if item.get('mixed_precision') else 'float32'} / cudnn.benchmark {'开' if item.get('cudnn_benchmark') else '关'} / "
            f"确定性算法 {'开' if item.get('deterministic') else '关'} / 评估批量 {item.get('eval_batch', DASH)} / 分钟分支被短路的训练微批 "
            f"{skipped.get('fit', DASH)} / {skipped.get('fit_total', DASH)}"
        )
    if not parts:
        return "执行口径：入库汇总没有登记。"
    return "执行口径（三组同口径；输入张量留在 CPU 逐微批 pin_memory 送设备）——" + "；".join(parts) + "。"


def _p15_fit_section(data: dict[str, Any]) -> Block:
    rows, deferred = [], data["batch2_status"]["deferred"]
    for code in data["codes"]:
        info = data["fits"].get(code)
        if info is None:
            continue
        curves = info["curves"]
        rows.append([
            code, fmt(info["n_params"], 0), span(info["val_loss"], lambda v: fmt(v, 4)), span(info["best_epoch"], lambda v: fmt(v, 1)),
            f"{info['n_first_epoch_best']} / {info['n_fits']}", f"{info['n_early_stopped']} / {info['n_fits']}",
            span(curves["fit_main"], lambda v: fmt(v, 4)) if curves else DASH, span(curves["val_main"], lambda v: fmt(v, 4)) if curves else DASH,
            span(curves["gap_val_minus_fit"], lambda v: _signed(v, lambda x: fmt(x, 4))) if curves else DASH,
            fmt(info["seconds_median"], 1) if info["seconds_median"] is not None else DASH,
            fmt(info["peak_gpu_mb"], 0) if info["peak_gpu_mb"] is not None else DASH, "/".join(info["devices"]) or DASH,
        ])
    note = (
        "逐种子 × 折（每场 189 次拟合）的统计。主任务验证损失 = 早停盯着的验证段主任务 Huber 损失（最佳轮上，折内标准化尺度；各场同一份目标与"
        "同一套切分，可以互比）。最佳轮 = 验证主任务损失最低的轮（最多 30 轮、耐心 6 轮）；「第 1 轮即最优」= 最佳轮为 1 的折次；"
        "「早停折次」= 没有跑满 30 轮的折次。同口径训练曲线 = eval 模式（Dropout 关闭）、最优轮权重上的拟合段 / 验证段主任务损失，"
        "取种子 × 折的中位 [min, max]——第一批逐轮记录；"
        + ("" if not deferred else f"第二批 {' / '.join(f'`{code}`' for code in deferred)} 暂缓、本节没有它的行（恢复后的口径：")
        + "第二批的验证段逐轮照记、拟合段只在恢复最优权重之后算一次（`curve_best`）"
        + ("；" if not deferred else "）；")
        + "`M0` 是阶段十四入库的运行、当时还没有这个开关，如实记 -。秒数与显存只作参考：`M0` 是阶段十四的逐批搬运实现，第一批是 GPU 常驻的 "
        "float32 确定性实现"
        + ("，第二批是留在 CPU 逐微批 pin_memory 送设备 + CUDA bf16 autocast 的工程提速实现，不可直接比快慢。" if not deferred
           else "；第二批暂缓（若恢复，是留在 CPU 逐微批 pin_memory 送设备 + CUDA bf16 autocast 的工程提速实现），不可直接比快慢。")
    )
    scope = "M0 / 第一批 / 第二批" if not deferred else ("M0 / 第一批" if len(deferred) == len(P15_BATCH2) else "M0 / 第一批 / 第二批（部分）")
    return (
        f"4. 主任务验证损失与训练诊断（{scope}）", note,
        ["实验", "参数量", "主任务验证损失", "最佳轮", "第 1 轮即最优（折次）", "早停折次", "同口径 · 拟合段主任务损失", "同口径 · 验证段主任务损失",
         "同口径 · 验证 − 拟合", "单折秒数（中位）", "显存峰值 MB", "设备"], rows,
    )


def _p15_tier_section(data: dict[str, Any]) -> Block:
    rows = []
    for code in data["codes"]:
        run = data["runs"][code]
        for tag, _ in LEVELS:
            levels = [run["seed_levels"][group][tag] for group in run["seeds"]]
            rows.append([
                code, LEVEL_LABELS[tag], _median_text([level["sharpe"] for level in levels], lambda v: fmt(v, 2)),
                _median_text([level["max_drawdown"] for level in levels], lambda v: pct(v)),
                _median_text([run["seed_turnover_annual"][group][tag] for group in run["seeds"]], lambda v: fmt(v, 1)),
                _median_text([run["seed_fees"][group][tag] for group in run["seeds"]], lambda v: fmt(v, 3)),
            ])
    note = (
        "每格是 3 个集成组的中位数 [min, max]；阶段十映射开启后组合波动缩放让各档账本各有自己的路径，所以换手与手续费合计都随档位变化"
        "（同一份预测，成本只改账本；净值单位，初始净值 1）。Maker 档：常规调仓 0.03%、缺线强平 0.08%。"
    )
    return ("5. 5 档成本 × 日线 MDD × 换手 × 手续费", note, ["实验", "成本档", "净夏普", "日线 MDD", "年化换手（单边）", "手续费合计（净值单位）"], rows)


def _p15_phase_section(data: dict[str, Any]) -> Block:
    codes, rows = data["codes"], []
    for code in codes:
        model = data["runs"][code]
        hours = list(model["phases"])
        medians = [(model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in hours]
        known = [v for v in medians if not _blank(v)]
        rows.append([code, *(span(model["phases"][hour]["metrics"].get("sharpe"), _two) for hour in hours),
                     fmt(max(known) - min(known), 2) if known else DASH, fmt(min(known), 2) if known else DASH])
    return [(
        "6. 6 相位日频敏感性（基准成本档；同一份样本外预测，每天只在一个固定的 UTC 小时决策；每格：跨组中位数 [min, max]）",
        "阶段十的主回测就是 00:00 相位（每天只在 00:00 UTC 决策，上表全部数字都取这一相位）；中位极差 = 6 个相位中位净夏普的最大值 − 最小值；"
        "越大说明结果对决策时点的重叠方式越敏感。6 相位只用来看敏感性，不择优。",
        ["实验", *(f"{int(hour):02d}:00" for hour in list(data["runs"][codes[0]]["phases"])), "中位极差", "全相位中位最小值"], rows,
    )]


def _p15_era_crash_sections(data: dict[str, Any]) -> list[Block]:
    codes, era_rows, crash_rows = data["codes"], [], []
    for name, start, end in (*P13_ERAS, P15_SLICE):
        for code in codes:
            block = data["eras"][code][name]
            era_rows.append([name, code, start, end, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                             span(block["sharpe"], lambda v: fmt(v, 2)), span(block["max_drawdown"], lambda v: pct(v))])
    for name, start, end in P13_CRASHES:
        for code in codes:
            block = data["crashes"][code][name]
            crash_rows.append([name, start, end, code, str(block["n_days"]), span(block["total_return"], lambda v: pct(v)),
                               span(block["max_drawdown"], lambda v: pct(v))])
    return [
        ("7. 三段时代稳定性拆解 + 2022-12 ~ 2026-05 补充切片（0.08% 基准档）",
         "每格是 3 个集成组的中位数 [min, max]；切片收益 = 切片内日收益复利，夏普与日线 MDD 都只在切片内计算（切片首日的净值记 1）。"
         "补充切片是规格书点名的完整覆盖时段（5 分钟 metrics 从 2022-12 起四个通道齐全），只披露、不缩短主计分窗，也不进入任何判定。",
         ["时代 / 切片", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], era_rows),
        ("8. 三大历史崩盘切片（0.08% 基准档）",
         "每格是 3 个集成组的中位数 [min, max]；日期闭区间沿用阶段十三-A：519（2021-05-12 ~ 25）、LUNA（2022-05-07 ~ 18）、FTX（2022-11-06 ~ 16）。",
         ["切片", "起", "止", "实验", "天数", "切片净收益", "切片日线最大回撤"], crash_rows),
    ]


def _p15_corr_section(data: dict[str, Any]) -> Block:
    rows = []
    name = f"{P13_RULE_SEGMENT}（{_p13_rule_window(data['correlation'])}）"
    block = data["correlation"]["segments"].get(P13_RULE_SEGMENT)
    for code in data["codes"]:
        if not block:
            rows.append([name, code, DASH, DASH, DASH, DASH])
            continue
        item = block[code]
        rows.append([name, code, str(item["n_days"]), _median_text([item["groups"][group] for group in data["runs"][code]["seeds"]], lambda v: _signed(v, _two)),
                     fmt(item["median"], 3), fmt(item["max_abs"], 3)])
    note = (
        "日收益的皮尔逊相关系数：每格是 3 个集成组的中位数 [min, max]。只在各场与 `T3_ASVOL` 的重叠窗上计算——现役最优纯规则的入库运行"
        "从 2023-12-01 起，开发验证窗的前半段没有任何已入库的 `T3_ASVOL` 逐日净值（独立 AI 线的隔离锁不允许本模块读联合层产物）。"
        "晋级标准第 5 项取跨组中位 ρ 的绝对值；本地规则明细缺失时整段记 -、该项无法判定。"
    )
    return [("9. 与纯规则 T3_ASVOL 的日收益相关性（0.08% 基准档）", note, ["重叠窗", "实验", "共同天数", "ρ（跨组）", "中位 ρ", "max abs(ρ)（跨组）"], rows)]


def _p15_metric_render(metric: str):
    """净夏普保留 3 位小数、净收益写成百分比。"""
    return (lambda v: fmt(v, 3)) if metric == "sharpe" else pct


def _p15_boot_section(data: dict[str, Any]) -> Block:
    rows, unexecuted = [], []
    for name, pair in data["bootstrap"]["contrasts"].items():
        if pair["sharpe"] is None:
            unexecuted.append(name)
            continue
        for metric, label in (("sharpe", "净夏普差"), ("total_return", "净收益差")):
            item = pair[metric]
            left, right = _p15_sides(item["terms"])
            render = _p15_metric_render(metric)
            rows.append([
                name, label, _p15_side_cell(left, item["levels"], render), _p15_side_cell(right, item["levels"], render),
                _signed(item["point"], render), f"[{_signed(item['ci_low'], render)}, {_signed(item['ci_high'], render)}]",
                "是" if not item["uncertain"] else "否", p15_direction(item),
            ])
    return [(
        f"10. 配对区块 Bootstrap 全表（10 天循环区块 × {int(data['bootstrap']['n_boot']):,} 次，固定种子 {int(data['bootstrap']['seed'])}，90% 置信区间）",
        "每一项对照的全部实验共用同一组循环区块；统计量是「跨 3 组中位数」的加权差（双重差分 = 四场共用区块）。区间含 0 标「证据不足」。"
        "「左 / 右」是各实验原始序列的跨组中位数（净夏普或 21 折复利净收益）；双重差分两侧各含两场，记 -。"
        + ("" if not unexecuted else "未执行的对照（" + "、".join(unexecuted) + "）：涉及暂缓的第二批，不重采样、不补算。"),
        ["对照", "指标", "左（3 组中位）", "右（3 组中位）", "差（点估计）", "90% 置信区间", "区间不含 0", "判读"], rows,
    )]

def _p15_verdict_sections(data: dict[str, Any]) -> list[Block]:
    promotion, base = data["promotion"], data["promotion"]["base"]
    candidates = list(promotion["candidates"])
    deferred = list(promotion.get("deferred") or [])
    rows = []
    for code in candidates:
        item = promotion["candidates"][code]
        rows.append([
            code, f"{item['n_core_passed']} / 6", "**入复核名单**" if item["review"] else "不留", _p13_mark(item["review"]), fmt(item["sharpe"], 3),
            fmt(item["recent_sharpe"], 3), fmt(item["spread"], 3), fmt(item["turnover"], 1), fmt(data["correlation"]["max_abs_median"][code], 3),
        ])
    detail = []
    for number, (key, label) in enumerate(P15_CHECKS, start=1):
        cells = [
            f"{_p13_mark(promotion['candidates'][code]['checks'][key]['passed'])} {p14_check_text(key, promotion['candidates'][code]['checks'][key])}"
            for code in candidates
        ]
        detail.append([str(number), label, *cells])
    base_cells = (
        f"G2-0：0.08% 档中位净夏普 {fmt(base['sharpe'], 3)}（提升 +0.15 即 ≥ {fmt(base['sharpe_floor'], 3)}；规格书写作 ≥ 1.113）、"
        f"{P15_RECENT_LABEL} 子时代中位净夏普 {fmt(base['recent_sharpe'], 3)}、夏普极差 {fmt(base['spread'], 3)}（规格书写作 < 0.275）、"
        f"年化换手 {fmt(base['turnover'], 1)}"
    )
    scope = "" if not deferred else "本报告只判定已落盘的候选；" + "、".join(f"`{code}`" for code in deferred) + " 经研发团队 2026-12-17 裁定暂缓，不判定、不补算。"
    return [
        (
            "11a. 规格书第 4 节晋级判定（六项核心标准沿用 G2，只用未取整的入库数值）",
            "六项须同时满足才进复核名单；" + base_cells + "。第 6 项取调用方如实告知的 Gate 1 结论（pytest 全绿、Ruff 零新增、反泄露测试与封存红线通过），"
            "封存声明由 `check_p15_runs` 逐场核对（数据右端与 sealed_from 不在 2026-06-01 之后），否则报告生成即报错。达标只入复核名单，"
            "`2026-06-01` 起的封存盲测集照旧封存。" + scope,
            ["候选", "核心通过项数", "结论", "六项全过", "净夏普 0.08%", f"近期净夏普（{P15_RECENT_LABEL}）", "夏普极差", "年化换手", "abs(ρ) 中位"], rows,
        ),
        (
            "11b. 逐项判定",
            "第 1 项：相对 G2-0 的 0.08% 档跨组中位净夏普之差 ≥ +0.15；第 3 项：种子组净夏普极差（max − min）低于 G2-0；第 4 项：年化单边换手 = "
            "月度单边换手 × 12，取 3 组中位数；第 5 项只在重叠窗上计算。",
            ["项", "标准", *candidates], detail,
        ),
        (
            "11c. 第 6 项的分项证据（Gate 1 与账本恒等式）",
            "账本恒等式最大误差取每场基准档（0.08%）逐组汇总的 `identity_error`（要求 < 1e-9）。未来扰动与反泄露测试属 "
            "`tests/test_anti_leakage.py` 与 `tests/test_phase15b_mlp_5m.py`；封存声明由 `check_p15_runs` 逐场核对。"
            + f"本次 Gate 1 结论：{_gate_text(data['gate_1'], data['gate_1_note'])}。",
            ["实验", "账本恒等式最大误差", "< 1e-9"],
            [[code, f"{data['gate_components']['identity_error'][code]['max_identity_error']:.2e}",
              "是" if data["gate_components"]["identity_error"][code]["under_1e9"] else "否"] for code in data["codes"]],
        ),
    ]


def _p15_note_section(data: dict[str, Any]) -> Block:
    spec = dual.DualParams()
    deferred = data["batch2_status"]["deferred"]
    unestimatable = {code: (data["runs"][code].get("unestimatable") or {}) for code in ("A0", "A1")}
    coverage = data["answers"]["minute"]["coverage"]
    rows = [
        ["窗口性质", data["window_note"]],
        ["两条参照的性质", "`G2-0` 直接复用阶段十三-A 已入库的 `P13_BASE`（LightGBM + D0），`M0` 直接复用阶段十四已入库的 `G2-P`（9,637 参数多任务 MLP + D0），"
         "都不重跑；`M0` 是阶段十四的逐批搬运实现跑出来的，阶段十五-B 的 GPU 常驻实现在真实面板的折上与它预测逐位相同、训练历史逐位相同"
         "（`tests/test_phase15b_mlp_5m.py`）。"],
        *([] if not deferred else [[
            "第二批的暂缓",
            f"研发团队 {P15_BATCH2_DEFERRAL['ruled_on']} 裁定（阶段十六任务书 Step 0）：第二批 {' / '.join(f'`{code}`' for code in deferred)} 暂缓——"
            f"{P15_BATCH2_DEFERRAL['reason']}。{P15_BATCH2_DEFERRAL['kept']}。暂缓的场次没有生成任何入库汇总、也没有读取任何绩效数字；"
            "主比较 `S2 − S1` 缺席时问题 ③ 直答「无法判定」。",
        ]]),
        ["第一批的工程口径", "动态输入宽度：模型构建、输入校验、参数量统计与摘要统一读取真实特征维度；参数量 = 实际可训练张量元素总数，训练函数里与闭式"
         "核对相等才允许训练。`run.fold_cache`（按折完成标记 + 输入指纹，断点续跑）与 `diagnostics.training_curves`（同口径训练曲线）都是"
         "默认关闭的新开关，都不改任何训练数值；指纹只哈希这一类模型的训练路径模块（模型、数据集、稠密面板；第二批另加 5 分钟网格模块）。"],
        ["同口径训练曲线的范围", "第一批四场（`M1` / `M2` / `A0` / `A1`）逐轮记录拟合段与验证段；"
         + ("" if not deferred else "第二批暂缓、没有入库汇总，下面是它恢复后的登记口径：")
         + "第二批三场（`S0` / `S1` / `S2`）的验证段逐轮照记，"
         "拟合段只在早停结束、恢复最优权重之后算一次（`curve_best`，研发团队 2026-12-17 工程提速的第 4 项），所以第 4 节的三列取的都是最优轮"
         "权重上的值、口径一致；`M0` 是阶段十四入库的运行、当时还没有这个开关，如实记 -。曲线开关不改任何训练数值。"],
        ["6 维 micro_5m 聚合特征", "`A0` / `A1` 只开 `window.extended_features` 且只选 `window.extended_feature_groups: [micro_5m]`："
         + "、".join(f"`{name}`" for name in ds.MICRO_FEATURES) + "（阶段十三-A 的扩展面板）；折内只用拟合段估计中位数填补与标准化统计量，"
         "拟合段整列缺失的附加列对全部行固定填 0.0 并单列登记（`A0` / `A1` 登记的列：" + "；".join(
             f"`{code}` {len(block.get('columns') or [])} 列" for code, block in unestimatable.items()
         ) + "）；不按 5 分钟覆盖率重新筛币或删月份。"],
        ["5 分钟网格的导出口径", "由联合层的只读适配器从开发期原始 `metrics_5m` 导出（审计随代码入库），独立 AI 线只读导出产物、不导入数据扩展底座或联合层。"
         "严格 5 分钟槽（非整 5 分钟的记录单独计数并剔除，绝不就近吸附）、按 (合约, 槽位) 去重、沿用合约生命周期与 `_OLD` 断层拆分规则；"
         "差分通道只在相邻两槽恰差 5 分钟且两者都为正且有限时计算，窗口首槽与任何缺口后的首槽强制屏蔽；某小时有效 OI 记录不足 "
         f"{g5.GRID_MIN_VALID_OI} 条时整小时屏蔽。**口径说明，请研发团队确认**：OI 取合约张数 `sum_open_interest`（不是名义金额 "
         "`sum_open_interest_value`）。"],
        ["分钟分支的标准化与三种视图", "先完成差分与标准化（折内只用拟合段有效槽估计通道均值 / 标准差，截断 ±5），再构造视图：`S2` 完整 288 槽；`S1` 每小时内"
         "各通道的有效槽替换为该小时有效槽均值（按取值升序排序后累加，同一小时内交换两个有效槽逐位不变）；`S0` 数值与掩码全置零。"
         "整窗没有任何有效槽时分钟分支的输出固定为 0（模型里硬置零）。"],
        ["双分支 TCN 的结构常数", f"在任何结果出来之前事前登记：小时行情分支 {spec.channels_hour} 通道、{len(dual.DILATIONS_HOUR)} 个因果残差块"
         f"（膨胀 {'/'.join(str(d) for d in dual.DILATIONS_HOUR)}，感受野 {dual.RECEPTIVE_FIELD_HOUR}h）；5 分钟分支 {spec.channels_minute} 通道、"
         f"{len(dual.DILATIONS_MINUTE)} 个因果残差块（膨胀 {'/'.join(str(d) for d in dual.DILATIONS_MINUTE)}，感受野 {dual.RECEPTIVE_FIELD_MINUTE} 槽 ≥ "
         f"{g5.WINDOW_SLOTS} 槽）；融合层 {spec.fusion} 维；5 个线性头与 `M0` 完全相同；总参数量 {dual.param_count():,}（闭式 = 实际可训练张量元素总数，"
         f"落在规格书锁定的 {dual.PARAM_RANGE[0]:,} ~ {dual.PARAM_RANGE[1]:,}）。三组 `accum_steps` 都是 {spec.accum_steps}（没有用梯度累积）。"
         "**口径说明，请研发团队确认（工程提速，研发团队 2026-12-17 指示）**：输入张量全程留在 CPU、逐微批 `pin_memory()` 后 `non_blocking` 送设备"
         f"（不整折常驻显存），评估批量 {dual.EVAL_BATCH}；三组统一在 CUDA 上开 bf16 autocast（评估仍用 float32）、`cudnn.benchmark`、关闭确定性算法"
         "（`mixed_precision` / `cudnn_benchmark` / `deterministic` 三个参数登记在配置快照里）——网络结构、损失与种子都不变，`S0` / `S1` / `S2` 仍是"
         "同口径对照，但同一份配置跨进程不再保证逐位相同（按折完成标记续跑时，补上的折与不中断时可能有浮点末位差异）；`S0` 与整批都没有有效"
         "分钟槽的微批短路分钟分支（表征恒为 0，与原式完全相同，不前向也不反向）。"],
        ["覆盖率的口径", "「先看覆盖再训练」的报告是 `metrics_5m_coverage.md`：样本外起点前的样本只会进拟合段；样本外窗内的样本在唯一一折里是测试样本、"
         "也是更晚各折的训练来源；逐折表的拟合 / 验证 / 测试与训练用同一套切分。分钟分支输入在拟合段样本里的占比从第 1 折的 "
         f"{pct(coverage['first_fold_fit_any']) if coverage else DASH} 升到第 {coverage['n_folds'] if coverage else DASH} 折的 "
         f"{pct(coverage['last_fold_fit_any']) if coverage else DASH}：早期的折几乎学不到分钟分支，`S0` 的零输入正是为了阻断缺失模式泄露年代。"]
        if coverage else ["覆盖率的口径", "覆盖率报告缺失（如实标注）。"],
        ["配对区块 Bootstrap", f"10 天循环区块、{int(P15_BOOT['n_boot']):,} 次重采样、固定种子 {int(P15_BOOT['seed'])}、90% 置信区间；净夏普与净收益分别重采样，"
         "统计量都是「跨 3 组中位数」的差，全部对照共用同一组区块。区间含 0 一律标「证据不足」。**口径说明，请研发团队确认**：规格书只对成对对照"
         "点名了配对 Bootstrap，双重差分 (A1 − M1) − (A0 − M0) 与各候选对 G2-0 的差按同一口径一并给出。"],
        ["晋级判定的口径", f"六项核心标准沿用 G2、唯一参照 `G2-0`：净夏普提升 ≥ +{P15_PROMOTION['sharpe_gain']:.2f}、{P15_RECENT_LABEL} 子时代净夏普 ≥ "
         f"{P15_PROMOTION['recent_sharpe']:.2f}、夏普极差低于 G2-0、年化换手 ≤ {P15_PROMOTION['turnover_max']:.0f}×、与 T3_ASVOL 的 abs(ρ) ≤ "
        f"{P15_PROMOTION['abs_corr']:.2f}、Gate 1 与封存全绿；判定用未取整的入库数值（规格书里的 1.113 / 0.275 是取整后的写法）。"
        + ("**口径说明，请研发团队确认**：判定对象是第一批四场 + 第二批三场共七场（`S0` 在规格书里是「小时行情 + 28 维表格基线」，这里同样按六项判一遍）。"
           if not deferred else "本报告只判定已落盘的第一批四场；第二批暂缓的候选不判定，落盘后按同一标准补判。")
        + "达标只入复核名单，不解封 `2026-06-01` 起的封存盲测集。"],
        ["主任务验证损失的可比性", "各场同一份目标（24H 含资金费横截面残差收益）、同一套折内标准化（目标只在拟合段上标准化）与同一套切分，所以第 4 节的"
         "验证损失可以在 `M0` / 第一批 / 第二批之间互比；它不是扣费后的交易指标，只说明拟合质量。"],
        ["相关性窗口", "与 `T3_ASVOL` 的相关性只在重叠窗上计算：开发验证窗的前半段没有任何已入库的 `T3_ASVOL` 逐日净值，同一套规则在早期历史盲测窗上的"
         "单跑是联合层产物，独立 AI 线的隔离锁不允许本模块读它。"],
        ["计时与显存", "`M0` 是阶段十四的逐批搬运实现、第一批是 GPU 常驻实现"
         + ("、第二批是留在 CPU 逐微批 pin_memory 送设备 + CUDA bf16 autocast 的工程提速实现（带 5 分钟分支）" if not deferred
            else "；第二批暂缓（若恢复，是留在 CPU 逐微批 pin_memory 送设备 + CUDA bf16 autocast 的工程提速实现，带 5 分钟分支）")
         + "；第 4 节的秒数与显存只作工程参考，不进入任何判定。"],
    ]
    return ("12. 口径说明", "", ["项目", "说明"], rows)


def p15_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks = [_p15_summary_section(data), _p15_main_section(data), _p15_batch1_section(data), *_p15_batch2_sections(data), _p15_fit_section(data)]
    blocks += [_p15_tier_section(data), *_p15_phase_section(data), *_p15_era_crash_sections(data), *_p15_corr_section(data), *_p15_boot_section(data)]
    blocks += [*_p15_verdict_sections(data), _p15_note_section(data)]
    for title, note, table_header, rows in blocks:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(md_table(table_header, rows))
    lines.append("")
    return _NEGATIVE_ZERO.sub("0.00", "\n".join(lines))


def build_p15_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总与本地明细，生成阶段十五-B 的横向对比报告（规格书第 4 节）；返回 ``{"markdown", "data"}``。

    数据来源：两条只读参照（`G2-0` / `M0`）、第一批四场与第二批三场的入库汇总（日收益序列就在汇总里）；与 `T3_ASVOL` 的相关性读它的
    本地逐日净值（先与入库汇总交叉核对）；覆盖率读本包自己的入库汇总。不重跑、不重训、不调参；晋级只按规格书第 4 节的原文判定。
    第二批没有入库汇总的场次按研发团队 2026-12-17 的裁定记「暂缓」：不进任何表、不判定，涉及的对照不补算，报告里如实标注。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    batch2 = p15_batch2_status(root)
    models = {code: load_p15_run(code, run_id, root) for code, run_id in P15_RUNS if code not in batch2["deferred"]}
    facts = check_p15_runs(models, root, deferred=batch2["deferred"])
    window = facts["window"]
    rule_runs = {run.code: run for run in RULE_RUNS}
    if rule_runs[P13_RULE_ANCHOR].run_id != P13_RULE_RUN:
        raise ValueError("T3_ASVOL 的 run_id 登记不符")
    t3 = load_rule_run(rule_runs[P13_RULE_ANCHOR], root)
    rules: dict[str, Any] = {}
    rules[P13_RULE_SEGMENT] = None if t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = p13_correlation(models, rules)
    eras = {code: p13_slices(model, (*P13_ERAS, P15_SLICE)) for code, model in models.items()}
    crashes = {code: p13_slices(model, P13_CRASHES) for code, model in models.items()}
    bootstrap = p15_bootstrap(models)
    fits = {code: p15_fit_facts(root, model) for code, model in models.items()}
    promotion = p15_promotion(models, eras, correlation, gate_1=gate_1, sealed=facts["sealed"])
    gate_components = p14_gate_1_components(root, models, gate_1=gate_1)
    answers = p15_answers(bootstrap, models, fits, eras, promotion, p15_coverage_facts(root))
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(models),
        "candidates": list(P15_CANDIDATES), "base": P15_BASE, "mlp_base": P15_MLP_BASE, "batch1": list(P15_BATCH1), "batch2": list(P15_BATCH2),
        "batch2_status": batch2,
        "window_note": "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
        "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
        "facts": facts, "runs": {code: _p11_public(model) for code, model in models.items()},
        "rules": {P13_RULE_ANCHOR: {key: value for key, value in t3.items() if key not in ("daily",)}},
        "eras": eras, "crashes": crashes, "correlation": correlation, "bootstrap": bootstrap, "fits": fits, "gate_components": gate_components,
        "promotion": promotion, "answers": answers,
        "thresholds": {"promotion": P15_PROMOTION, "bootstrap": P15_BOOT, "mlp_params": P14_MLP_PARAMS_LOCKED, "dual_params": dataclasses.asdict(dual.DualParams())},
    }
    review = promotion["review_list"]
    deferred = batch2["deferred"]
    judged = list(promotion["candidates"])
    groups = " / ".join(f"[{', '.join(str(seed) for seed in group)}]" for group in P11_LOCKED_GROUPS)
    header = [
        ("# 阶段十五-B · 多任务 MLP 扩容与 5 分钟衍生品时序验证：第一批（M0 / M1 / M2 / A0 / A1）+ 第二批（S0 / S1 / S2）" if not deferred else
         "# 阶段十五-B · 多任务 MLP 扩容与 5 分钟衍生品时序验证：第一批封口对比（M0 / M1 / M2 / A0 / A1；第二批 "
         + " / ".join(deferred) + " 经研发团队裁定暂缓）"), "",
        f"- 窗口性质：{data['window_note']}",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）；"
        f"全部实验同为 3 组不重叠 3 种子 {groups} 的集成，每格是跨组中位数 [min, max]。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{_gate_text(gate_1, gate_1_note)}",
        *([] if not deferred else [
            f"- 第二批状态：**暂缓**——{' / '.join(f'`{code}`' for code in deferred)} 经研发团队 {P15_BATCH2_DEFERRAL['ruled_on']} 裁定暂缓"
            f"（{P15_BATCH2_DEFERRAL['reason']}）；{P15_BATCH2_DEFERRAL['kept']}。涉及第二批的对照与判定都没有执行，问题 ③ 直答「无法判定」。",
        ]),
        "- 数据来源：`G2-0` 取阶段十三-A 已入库的 `P13_BASE`、`M0` 取阶段十四已入库的 `G2-P`（都只读复用，不重跑）；"
        + ("第一批四场与第二批三场为本轮 GPU 顺序训练" if not deferred else "第一批四场为本轮 GPU 顺序训练")
        + "（21 折 × 9 种子各 189 次拟合，各只跑一次、零调参）。与 `T3_ASVOL` 的相关性读它的本地逐日净值 "
        "`outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（读前与入库汇总交叉核对）；覆盖率读本包自己的入库汇总。本报告不重跑、不重训、不调参。",
        "- 晋级判定（规格书第 4 节：沿用 G2 六项核心标准，唯一参照 `G2-0`；达标只入复核名单）："
        + (("**入复核名单：**" + "、".join(f"`{code}`" for code in review)) if review else "**没有任何候选通过全部六项核心标准，不入复核名单**")
        + "；逐候选核心通过项数：" + "、".join(f"`{code}` {promotion['candidates'][code]['n_core_passed']} / 6" for code in judged)
        + ("。" if not deferred else "；" + "、".join(f"`{code}`" for code in deferred) + " 暂缓、未判定。"),
    ]
    return {"markdown": p15_markdown(data, header), "data": data}

__all__ = [
    "AI_OUT_DIR", "AI_RUNS", "RULE_OUT_DIR", "RULE_RUNS", "align_series", "block_bootstrap", "build_comparison", "config_diff", "correlation_matrix",
    "load_ai_run", "load_rule_run", "next_step", "rule_markdown", "rule_quad", "t3_context", "verdict_capacity", "verdict_n2_expansion",
    "verdict_valid_baseline", "write_report",
    # 阶段十 Round 1.5
    "MAPPING_BETA_CAP", "MAPPING_B3_SHARPE_FLOOR", "MAPPING_MDD_FLOOR", "P10_FOCUS_MONTH", "P10_ORIGINALS", "P10_OUT_DIR",
    "P10_RESIDUAL_PAIRS", "P10_RULES", "P10_RUNS", "R15_LEVERAGE_CEILING", "R15_VOL_CEILING", "build_p10_comparison", "check_p10_runs",
    "complementarity", "equal_vol_blend", "flat_stretch", "load_p10_run", "mapping_changes", "p10_markdown", "paired_block_bootstrap", "rule_context",
    "verdict_mapping_repair", "verdict_residual_gain", "verdict_round15_baseline",
    # 阶段十一 双路归因
    "BASELINE_CHECK_LABELS", "BUCKET_KEYS", "FILTER_KEYS", "P11_ACTIVE_PAIRS", "P11_ACTIVE_RUNS", "P11_ACTIVE_START",
    "P11_APPENDIX_WINDOW", "P11_DD_WINDOW", "P11_DIAG_CODES", "P11_ENTRY_THRESH", "P11_FOCUS_MONTH", "P11_FUNDING_CAP",
    "P11_LOCKED_GROUPS", "P11_OUT_DIR", "P11_PAIRS", "P11_REFERENCE", "P11_RN2_APPENDIX", "P11_RN2_CHANNELS",
    "P11_RN3_CHANNELS", "P11_RULE_ANCHOR", "P11_RULE_RUN", "P11_RUNS", "P11_TREE_MODELS", "PNL_KEYS",
    "PREDICTION_COLUMNS_P11", "RECON_KEYS", "SHOCK_KEYS", "VERDICT_LABELS",
    "active_period", "appendix_block", "build_p11_comparison", "check_p11_runs", "load_local_appendix", "load_p11_run",
    "median_fold_seconds", "median_sharpe_interval", "p11_buckets", "p11_complementarity", "p11_conclusions",
    "p11_dispersion", "p11_ensemble_verdict", "p11_funding_verdict", "p11_markdown", "p11_pairs", "p11_reconciliation",
    "peak_gpu_mb", "phase_summary", "signal_funnel", "training_seconds", "verdict_n3_capacity",
    # 阶段十三-A 特征、币池与风控升级
    "P13_BASE", "P13_CANDIDATES", "P13_CRASHES", "P13_CRASH_GUARD", "P13_DEV_END", "P13_DEV_START", "P13_ERAS",
    "P13_FEATURE_GROUPS", "P13_N_FOLDS", "P13_OUT_DIR", "P13_PROMOTION", "P13_RUNS", "P13_RULE_ANCHOR",
    "P13_RULE_RUN", "P13_RULE_SEGMENT", "P13_BLIND_AI", "P13_AUX_COLUMNS", "P13_AUX_DIR", "P13_TRAIN_POOL", "P13_TREND_WINDOWS", "build_p13_comparison", "check_p13_runs",
    "load_aux_coverage", "load_crash_events", "load_flat_facts", "load_p13_run", "p13_correlation", "p13_crash_blocks", "p13_importance", "p13_markdown",
    "p13_promotion", "p13_slices", "p13_trend",
    # 阶段十三-A2 独立 AI 线三点精准手术
    "P13A2_BASE", "P13A2_CANDIDATES", "P13A2_CHECKS", "P13A2_EXPANDING_THRESHOLDS", "P13A2_FEATURE_GROUPS", "P13A2_LUNA",
    "P13A2_N_EXTENDED", "P13A2_OUT_DIR", "P13A2_PROMOTION", "P13A2_RECENT", "P13A2_REFERENCE", "P13A2_ROLLING_MONTHS", "P13A2_RUNS",
    "P13A2_SWITCHES", "P13A2_THRESHOLDS", "P13A2_TIER_COUNTS", "P13A2_TIER_ROW_KEYS", "P13A2_TIER_WEIGHTS", "P13A2_ZSCORE_RUNS", "build_p13a2_comparison",
    "check_p13a2_runs", "load_p13a2_run", "load_signal_facts", "p13a2_check_text", "p13a2_markdown", "p13a2_promotion",
    # 阶段十四-G2 第二代 AI 量化研究
    "P14_BASE", "P14_BOOT", "P14_CAL_LOCKED", "P14_CANDIDATES", "P14_CHECKS", "P14_F1_RUNS", "P14_LUNA", "P14_MLP_PARAMS_LOCKED",
    "P14_N_PARAMS", "P14_OUT_DIR", "P14_PROMOTION", "P14_RECENT", "P14_RUNS", "P14_SEVEN_LABEL", "P14_SHADOW", "P14_SHADOW_BASE",
    "P14_VERIFY_RUN_IDS", "build_p14_comparison", "check_p14_runs", "p14_attribution", "p14_bootstrap", "p14_calibration_facts",
    "p14_check_text", "p14_equal_risk", "p14_gate_1_components", "p14_markdown", "p14_promotion",
    # 阶段十五-B 多任务 MLP 扩容与 5 分钟衍生品时序验证
    "P15_BASE", "P15_BATCH1", "P15_BATCH2", "P15_BATCH2_DEFERRAL", "P15_BOOT", "P15_CANDIDATES", "P15_CHECKS", "P15_CONTRASTS", "P15_COVERAGE", "P15_DEFERRED_LABEL", "P15_GRID_DIR", "P15_MLP_BASE", "P15_OUT_DIR", "P15_PROMOTION", "P15_QUOTED", "P15_QUOTED_TOL", "P15_RECENT", "P15_RUNS", "P15_SLICE", "P15_SPECS", "build_p15_comparison", "check_p15_runs", "load_p15_run", "p15_answers", "p15_batch2_status", "p15_bootstrap", "p15_contrast", "p15_coverage_facts", "p15_direction", "p15_fit_facts", "p15_levels", "p15_markdown", "p15_promotion", "p15_resamples",
]


