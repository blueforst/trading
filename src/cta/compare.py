"""【分支一 · 纯规则 CTA】三场 CTA 受控基线实验的横向对比（docs/PHASE4_CTA_SPEC.md 第 4 节）。

脚本入口见 ``scripts/compare_cta.py``。只读取已落盘的 ``reports/cta/<run_id>/summary.json``，生成同台对比报告
``comparison.md`` / ``comparison.json``（默认写入 ``reports/cta/phase4_cta_baseline/``）。本模块只做汇总与排版：
不重跑任何实验、不重算回测、不提供调参入口，也不依赖任何路线 A 的代码或本地产物。

同台对比的对象
--------------
* **P4-Run1 / Run2 / Run3**：阶段四三场 CTA（多空双向 / 纯多头 / 多空 + 资金费率防拥挤），各带四档成本压力测试、
  交易统计、多空分腿、分年度净值与逐币贡献；
* **BTC 买入持有参照**：取自 P4-Run1 汇总里的 ``btc_buy_and_hold``（三场 CTA 的该参照完全相同，它不依赖交易规则）；
* **路线 A 最优 Exp E**（``p1v2_expE_net_24h_ema``，可选历史对照）：只从归档快照
  ``archive/route_a_xs/reports/phase3_v2_ablation/comparison.json`` 照录当时入库的数字，不重跑、不读本地明细。
  快照不存在（或其中没有 Exp E）时自动跳过，报告里如实注明，其余对象照常对比。

标注与口径差异
--------------
* 快照里 :data:`EXPOSURE_KEYS` 三项（realized BTC beta 等）是路线 A 归档时由本地明细补算后入库的，这里照录并标 †；
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
  三场 CTA 的 Gate 3 取自各自汇总里的验收判定，Exp E 的 Gate 2 / Gate 3 取自快照；
* CTA 与 BTC 买入持有的 ``realized_btc_beta`` 是日权益（UTC 每日 23:00）对 BTC 日收盘收益的回归斜率，
  Exp E 的是裁判层口径（按入账损益的时钟窗口取 BTC 开盘价），两者只能看量级；
* Exp E 的样本外区间止于 2026-11-29 00:00（最后一个 24H 调仓信号），CTA 到 2026-11-30 23:00；
* Exp E 是每日调仓的组合，没有逐笔交易统计；它的多空分腿是“逐期目标权重简单加总”，单位与 CTA 的逐笔加总同为初始净值，
  资金费率在快照里以“付息 > 0”记录，这里统一换算成“收入 > 0”。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import UTC
from .backtester import LONG, SHORT
from .pipeline import PERFORMANCE_KEYS, TOP_SYMBOLS

REPORT_FILES: tuple[str, ...] = ("comparison.md", "comparison.json")
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
STRESS_COSTS: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
BASE_COST = 0.0008
EXPOSURE_KEYS: tuple[str, ...] = ("realized_btc_beta", "btc_daily_return_correlation", "n_btc_days")  # 市场暴露三项
MARK = "†"  # 归档快照里由路线 A 本地明细补算后入库的数值
DASH = "-"
REPORTS_DIR = "reports/cta"
OUT_DIR = "reports/cta/phase4_cta_baseline"
EXP_E_RUN_ID = "p1v2_expE_net_24h_ema"
EXP_E_SNAPSHOT = "archive/route_a_xs/reports/phase3_v2_ablation/comparison.json"  # 路线 A 归档的对比矩阵（含 Exp E 两个相位）
BTC_LABEL = "BTC 买入持有"
EXP_E_LABEL = "Exp E"
PERIODS: tuple[str, ...] = ("2023-12", "2024", "2025", "2026-01~11")  # 规格书 4.4 要求的分年度区间


@dataclass(frozen=True)
class CtaRun:
    run_id: str
    label: str
    change: str


CTA_RUNS: tuple[CtaRun, ...] = (
    CtaRun("p4_cta_long_short", "P4-Run1", "多空双向趋势 CTA（allow_short=true，funding_crowd_guard=false）"),
    CtaRun("p4_cta_long_only", "P4-Run2", "相对 Run1：关闭空头腿（纯多头）"),
    CtaRun("p4_cta_ls_fguard", "P4-Run3", "相对 Run1：打开资金费率防拥挤减仓（funding_crowd_guard=true）"),
)


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _cost_key(cost: float) -> float:
    return round(float(cost), 6)


def _stress_index(rows: list[dict[str, Any]]) -> dict[float, dict[str, Any]]:
    return {_cost_key(row["cost_one_way"]): row for row in rows}


def _read_summary(reports_dir: Path, run_id: str) -> dict[str, Any]:
    path = reports_dir / run_id / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {path}（该实验尚未运行，或 run_id 不符）")
    return json.loads(path.read_text(encoding="utf-8"))


def load_cta_run(run: CtaRun, reports_dir: Path) -> dict[str, Any]:
    """一场 CTA 实验的对比指标（取自其 ``summary.json``）。"""
    summary = _read_summary(reports_dir, run.run_id)
    if summary.get("smoke"):
        raise ValueError(f"{run.run_id} 的汇总来自冒烟测试（合成面板），不能进入对比报告")
    return {
        "run_id": run.run_id,
        "label": run.label,
        "change": run.change,
        "config_line": summary["config_line"],
        "window": summary["window"],
        "metrics": {key: summary["metrics"].get(key) for key in PERFORMANCE_KEYS},
        "stress": _stress_index(summary["stress"]),
        "trades": summary["trades"],
        "legs": summary["legs"],
        "yearly": summary["yearly"],
        "symbols": summary["symbols"],
        "btc_buy_and_hold": {
            "stress": _stress_index(summary["btc_buy_and_hold"]["stress"]),
            "yearly": summary["btc_buy_and_hold"].get("yearly", []),
        },
        "acceptance": summary["acceptance"],
        "gate_3": bool(summary["gates"]["gate_3"]),
        "summary_path": str(reports_dir / run.run_id / "summary.json"),
    }


def load_exp_e(snapshot: Path | None) -> dict[str, Any] | None:
    """路线 A 最优 Exp E 的对比指标（两个相位各一行），照录归档快照里的数字；快照不可用时返回 ``None``（跳过）。

    ``snapshot`` 是路线 A 归档的对比矩阵 ``comparison.json``；文件不存在、或其中没有 Exp E 时返回 ``None``。
    绩效取基准成本档（与快照里该相位的 ``net_*`` 指标相同）；市场暴露三项在快照里记为“由本地明细补算”，这里照录并标 †。
    """
    if snapshot is None or not Path(snapshot).exists():
        return None
    experiments = json.loads(Path(snapshot).read_text(encoding="utf-8")).get("experiments", [])
    experiment = next((exp for exp in experiments if exp.get("run_id") == EXP_E_RUN_ID), None)
    if experiment is None:
        return None
    phases = experiment["phases"]
    supplemented = list(EXPOSURE_KEYS) if "realized_btc_beta" in phases["offset_0"].get("supplemented_from_outputs", []) else []
    offsets: list[dict[str, Any]] = []
    for key, phase in phases.items():
        base = next(row for row in phase["stress"] if _cost_key(row["cost_one_way"]) == BASE_COST)
        offsets.append(
            {
                "offset_hours": int(key.split("_")[1]),
                "total_return": base["total_return"],
                "ann_return": base["ann_return"],
                "ann_vol": base["ann_vol"],
                "sharpe": base["sharpe"],
                "calmar": base["calmar"],
                "max_drawdown": base["max_drawdown"],
                "daily_turnover": phase["daily_turnover"],
                "exposure": {name: phase.get(name) for name in EXPOSURE_KEYS},
                "supplemented_from_outputs": list(supplemented),
                "stress": _stress_index(phase["stress"]),
                "yearly": [{"year": int(row["year"]), "nav": row["net_nav"]} for row in phase["yearly"]],
                "legs": {
                    side: {
                        "n_positions": leg["n_positions"],
                        "sum_price_pnl": leg["sum_price_pnl"],
                        "sum_funding_pnl": -leg["sum_funding_paid"],  # 快照里“付息 > 0”，这里统一成“收入 > 0”
                    }
                    for side, leg in phase["legs"].items()
                },
            }
        )
    offsets.sort(key=lambda row: row["offset_hours"])
    return {
        "run_id": EXP_E_RUN_ID,
        "offsets": offsets,
        "gate_2": bool(experiment["gates"]["gate_2"]),
        "gate_3": bool(experiment["gates"]["gate_3"]),
        "trend_daily_return_correlation": experiment.get("trend_daily_return_correlation"),
        "snapshot_path": Path(snapshot).as_posix(),  # 入库报告里的路径统一用正斜杠，与操作系统无关
    }


def build_cta_comparison(
    reports_dir: Path,
    *,
    exp_e_snapshot: Path | None = None,
    gate_1: str = "unknown",
    gate_1_note: str = "",
) -> dict[str, Any]:
    """读取三场 CTA 的汇总与路线 A 的归档快照，整理成对比报告的数据（见 :func:`comparison_markdown`）。

    ``exp_e_snapshot`` 为 ``None`` 或快照不可用时 ``exp_e`` 为 ``None``，报告里跳过 Exp E（见 :func:`load_exp_e`）。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    runs = [load_cta_run(run, reports_dir) for run in CTA_RUNS]
    windows = {(row["window"]["oos_start"], row["window"]["oos_end"], row["window"]["n_days"]) for row in runs}
    if len(windows) != 1:
        raise ValueError(f"三场 CTA 的样本外窗口不一致: {sorted(windows)}")
    exp_e = load_exp_e(exp_e_snapshot)
    return {
        "title": "阶段四 CTA 纯规则基线横向对比（P4-Run1 / Run2 / Run3 + BTC 买入持有" + (" + 阶段一最优 Exp E）" if exp_e else "）"),
        "generated_at": datetime.now(UTC).isoformat(),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "window": runs[0]["window"],
        "cta_runs": runs,
        "btc_buy_and_hold": {"label": BTC_LABEL, **runs[0]["btc_buy_and_hold"], "source_run": runs[0]["run_id"]},
        "exp_e": exp_e,
        "reports_dir": str(reports_dir),
        "exp_e_snapshot": Path(exp_e_snapshot).as_posix() if exp_e_snapshot is not None else None,
    }


# --------------------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------------------
def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def _num(value: Any, digits: int = 2) -> str:
    return DASH if _blank(value) else f"{value:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return DASH if _blank(value) else f"{value:.{digits}%}"


def _x(value: Any, digits: int = 4) -> str:
    return DASH if _blank(value) else f"{value:.{digits}f}x"


def _marked(value: Any, flag: bool, digits: int = 2) -> str:
    """格式化数值；``flag`` 为真（该值取自归档快照里的补算值）且数值存在时加 †。"""
    text = _num(value, digits)
    return f"{text}{MARK}" if flag and text != DASH else text


def _pass(flag: bool) -> str:
    return "通过" if flag else "未通过"


GATE_1_LABELS = {"passed": "通过", "failed": "未通过", "unknown": "未知"}


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _clock(iso: str) -> str:
    return iso.replace("T", " ")[:16]


def _perf_row(label: str, metrics: dict[str, Any], *, exposure: dict[str, Any] | None = None, mark: bool = False) -> list[str]:
    exposure = exposure or {}
    beta = exposure.get("realized_btc_beta", metrics.get("realized_btc_beta"))
    corr = exposure.get("btc_daily_return_correlation", metrics.get("btc_daily_return_correlation"))
    return [
        label, _pct(metrics.get("total_return")), _pct(metrics.get("ann_return")), _pct(metrics.get("ann_vol")),
        _num(metrics.get("sharpe")), _num(metrics.get("calmar")), _pct(metrics.get("max_drawdown")),
        _marked(beta, mark), _marked(corr, mark),
    ]


def _exp_e_label(row: dict[str, Any]) -> str:
    return f"{EXP_E_LABEL}（相位 {row['offset_hours']}）"


def _stress_cells(stress: dict[float, dict[str, Any]]) -> list[str]:
    cells = []
    for cost in STRESS_COSTS:
        row = stress.get(_cost_key(cost))
        cells.append(f"{_num(row['sharpe'])} / {_pct(row['max_drawdown'])} / {_pct(row['ann_return'])}" if row else DASH)
    return cells


def _yearly_cells(rows: list[dict[str, Any]]) -> list[str]:
    """按 :data:`PERIODS` 取分年度倍数并连乘出全期；``rows`` 的键是区间标签（CTA）或年份（Exp E）。"""
    by_period = {row["period"]: row["nav"] for row in rows if "period" in row}
    by_year = {int(row["year"]): row["nav"] for row in rows if "year" in row}
    cells, total = [], 1.0
    for period in PERIODS:
        value = by_period[period] if period in by_period else by_year.get(int(period.split("-")[0]))
        cells.append(_x(value))
        total = total * value if value is not None else float("nan")
    return [*cells, _x(total)]


def _leg_cells(legs: dict[str, dict[str, Any]]) -> list[str]:
    cells: list[str] = []
    for side in (LONG, SHORT):
        leg = legs.get(side) or {}
        count = leg.get("n_trades", leg.get("n_positions"))
        cells += [
            f"{count:,}" if count is not None else DASH, _pct(leg.get("sum_price_pnl")), _pct(leg.get("sum_funding_pnl")),
            _pct(leg.get("win_rate")) if "win_rate" in leg else DASH,
        ]
    return cells


def _symbol_rows(runs: list[dict[str, Any]]) -> list[list[str]]:
    """逐币贡献表：各场前 N 个合约的并集，行按三场交易次数合计降序；某场没把它列进前 N 时显示 ``-``。"""
    per_run = [{row["symbol"]: row for row in run["symbols"]} for run in runs]
    totals: dict[str, int] = {}
    for mapping in per_run:
        for symbol, row in mapping.items():
            totals[symbol] = totals.get(symbol, 0) + row["n_trades"]
    cells: list[list[str]] = []
    for symbol in sorted(totals, key=lambda name: (-totals[name], name)):
        row = [symbol.split("/")[0]]
        for mapping in per_run:
            entry = mapping.get(symbol)
            row += [str(entry["n_trades"]), _pct(entry["sum_net_pnl"])] if entry else [DASH, DASH]
        cells.append(row)
    return cells


def _exp_e_source_line(report: dict[str, Any]) -> str:
    """报告抬头里说明 Exp E 取自哪里；没有快照时如实写明已跳过。"""
    exp_e, snapshot = report["exp_e"], report["exp_e_snapshot"]
    if exp_e:
        return f"- 历史参照 Exp E：照录路线 A 归档快照 `{exp_e['snapshot_path']}`，不重跑"
    missing = f"未找到归档快照 `{snapshot}`" if snapshot else "未提供归档快照"
    return f"- 历史参照 Exp E：{missing}，本次对比已跳过"


def comparison_markdown(report: dict[str, Any]) -> str:
    runs: list[dict[str, Any]] = report["cta_runs"]
    window, exp_e, gate = report["window"], report["exp_e"], report["gate_1"]
    btc = report["btc_buy_and_hold"]
    btc_base = btc["stress"].get(_cost_key(BASE_COST), {})
    have_exp_e = exp_e is not None  # 快照可用时各表追加 Exp E 两行，并在说明里带上它的口径
    offsets = exp_e["offsets"] if exp_e else []
    gate_note = f"；{gate['note']}" if gate["note"] else ""
    lines = [f"# {report['title']}", ""]
    lines += [
        f"- 生成时间：{report['generated_at']}",
        f"- Gate 1（防泄露与账务单元测试全绿）：**{GATE_1_LABELS[gate['status']]}**（{gate['status']}{gate_note}）",
        f"- 样本外窗口（三场 CTA 与 BTC 买入持有）：{_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} UTC，"
        f"{window['n_days']} 天，{window['n_months']} 次月初币池刷新",
        f"- 成本：单边手续费 + 滑点（基准 {BASE_COST:.2%}，压力测试 {' / '.join(f'{c:.2%}' for c in STRESS_COSTS)}）+ 真实资金费率"
        + (f"；{MARK} 取自路线 A 归档快照（当时由本地明细补算后入库的数值）" if have_exp_e else ""),
        _exp_e_source_line(report),
        "",
        "## 实验矩阵",
        "",
    ]
    lines += _table(
        ["实验", "run_id", "关键设置", "Gate 3"],
        [[row["label"], f"`{row['run_id']}`", row["change"], _pass(row["gate_3"])] for row in runs]
        + (
            [[EXP_E_LABEL, f"`{exp_e['run_id']}`", "阶段一最优（路线 A：24H 横截面多空，LightGBM 18 因子），不重跑", _pass(exp_e["gate_3"])]]
            if have_exp_e
            else []
        ),
    )
    lines += ["", "## 样本外表现（基准成本档：单边 0.08% + 真实资金费率）", ""]
    lines += _table(
        ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "realized BTC beta", "BTC 日收益相关系数"],
        [_perf_row(row["label"], row["metrics"]) for row in runs]
        + [_perf_row(BTC_LABEL, btc_base)]
        + [
            _perf_row(_exp_e_label(row), row, exposure=row["exposure"], mark=bool(row["supplemented_from_outputs"]))
            for row in offsets
        ],
    )
    lines += [
        "",
        "CTA 的夏普 / 回撤 / Calmar 在日权益序列（UTC 每日 23:00）上按 365 天年化，定义与裁判层一致。CTA 与 BTC 买入持有的 "
        "realized BTC beta 是日权益对 BTC 日收盘收益的回归斜率"
        + ("；Exp E 的是裁判层口径（按入账损益的时钟窗口取 BTC 开盘价），只能看量级。" if have_exp_e else "。"),
        "",
        "## 成本压力测试（净夏普 / 最大回撤 / 净年化，各档均已扣除真实资金费率）",
        "",
    ]
    lines += _table(
        ["实验", *[f"{cost:.2%}" for cost in STRESS_COSTS]],
        [[row["label"], *_stress_cells(row["stress"])] for row in runs]
        + [[BTC_LABEL, *_stress_cells(btc["stress"])]]
        + [[_exp_e_label(row), *_stress_cells(row["stress"])] for row in offsets],
    )
    lines += [
        "",
        "每一档都独立重跑 CTA 的完整账本（费用影响权益，进而影响之后的定仓）；BTC 买入持有只差首尾两次成本"
        + ("；Exp E 为账本上线性折算。" if have_exp_e else "。"),
        "",
        "## 交易统计（基准成本档）",
        "",
    ]
    trade_rows: list[list[str]] = []
    for row in runs:
        stats = row["trades"]
        trade_rows.append(
            [
                row["label"], str(stats["n_trades"]), _x(stats["one_way_notional_multiple"], 2),
                _pct(stats["monthly_one_way_turnover"]), _pct(stats["win_rate"]), _num(stats["profit_factor"]),
                _num(stats["avg_holding_hours"], 1), _pct(stats["exit_share_stop"]), _pct(stats["exit_share_decay"]),
                _pct(stats["exit_share_stale"]),
            ]
        )
    btc_win = 1.0 if (btc_base.get("total_return") or 0.0) > 0 else 0.0
    trade_rows.append(
        [BTC_LABEL, "1（持有到底）", _x(1.0, 2), _pct(1.0 / window["n_months"]), _pct(btc_win), DASH, str(window["n_days"] * 24), DASH, DASH, DASH]
    )
    for row in offsets:
        trade_rows.append([_exp_e_label(row), "—（每日调仓组合）", DASH, DASH, DASH, DASH, "24", DASH, DASH, DASH])
    lines += _table(
        ["实验", "已平仓笔数", "单边成交额倍数", "月均单边换手", "胜率", "盈亏比", "平均持仓小时", "止损出场占比", "趋势衰减出场占比", "缺线强平占比"],
        trade_rows,
    )
    lines += [
        "",
        "只计已平仓交易；单笔净损益 = 价格损益 − 开平仓费用 + 资金费率收支（初始净值单位）；胜率按净损益 > 0 计，"
        "盈亏比 = 平均盈利 / |平均亏损|；单边成交额倍数 = Σ(成交名义 / 成交前权益) / 2。"
        + (
            f"Exp E 是每日调仓的组合，没有逐笔统计，其日均换手为 {' / '.join(_pct(row['daily_turnover']) for row in offsets)}。"
            if have_exp_e
            else ""
        ),
        "",
        "## 多空分腿（基准成本档，初始净值单位；资金费率收支 + 为收入）",
        "",
    ]
    lines += _table(
        ["实验", "多头笔数", "多头累计价格 PnL", "多头累计资金费率收支", "多头胜率", "空头笔数", "空头累计价格 PnL", "空头累计资金费率收支", "空头胜率"],
        [[row["label"], *_leg_cells(row["legs"])] for row in runs]
        + ([[_exp_e_label(row), *_leg_cells(row["legs"])] for row in offsets] if have_exp_e else []),
    )
    lines += [
        "",
        "CTA 的累计各项是逐笔加总"
        + ("；Exp E 是逐期目标权重简单加总，“笔数”是截面-持仓次数，没有逐笔胜率。" if have_exp_e else "。")
        + "P4-Run2 关闭了空头腿，它的空头一行全为 0。",
        "",
        "## 分年度净值倍数（基准成本档）",
        "",
    ]
    btc_yearly = [[BTC_LABEL, *_yearly_cells(btc["yearly"])]] if btc["yearly"] else []
    lines += _table(
        ["实验", *PERIODS, "全期"],
        [[row["label"], *_yearly_cells(row["yearly"])] for row in runs]
        + btc_yearly
        + ([[_exp_e_label(row), *_yearly_cells(row["yearly"])] for row in offsets] if have_exp_e else []),
    )
    lines += [
        "",
        "倍数 = 区间末权益 / 区间首权益（首段年初取初始权益），全期 = 各段连乘。"
        + ("Exp E 的 2023 年只有 12 月、2026 年到 11 月，与 CTA 同区间。" if have_exp_e else ""),
        "",
        f"## 逐币贡献（各场交易最频繁的前 {TOP_SYMBOLS} 个合约的并集，基准成本档）",
        "",
    ]
    lines += _table(
        ["合约"] + [f"{row['label']} {name}" for row in runs for name in ("交易次数", "累计净损益")],
        _symbol_rows(runs),
    )
    lines += [
        "",
        "交易次数与累计净损益只计已平仓交易，净损益为初始净值单位（+ 为收入）；合约按三场合计交易次数降序，"
        "某场没有把它列进前 N 时显示 -。",
        "",
        "## 口径说明",
        "",
        "- 三场 CTA 的规则常数全部来自锁定配置（规格书第 1–3 节），没有搜参；Gate 3 = 基准成本档下 3 年样本外净夏普 ≥ 1.5 且最大回撤 ≤ 20%。",
        "- 月度 Top 10 币池按规格书 1.1 在**满足条件的合约**里按 ADV 取前 10。裁判层 ``add_universe_mask`` 是先对全部合约排名再筛选，"
        "被剔除的高 ADV 合约（如上市不满 30 天的新合约）会占掉名次；两种口径不一致的成员行数见各场汇总的 "
        "``window.n_pool_rows_outside_judge_mask``。",
        "- 开仓指令若到下一个 4H 决策点仍未成交则作废（跳过开仓），平仓委托保留到成交；窗口末未平仓的仓位按最后有效收盘价入表，不计平仓费。",
    ]
    if have_exp_e:
        lines.append(f"- Exp E 的样本外区间止于其最后一个 24H 调仓信号（2026-11-29 00:00），CTA 到 {_clock(window['oos_end'])} UTC。")
    lines += [
        "- 三场 CTA 的样本外窗口、成本档与 BTC 买入持有参照完全相同，差别只在 ``rules.allow_short`` 与 ``rules.funding_crowd_guard``。",
        "",
    ]
    return "\n".join(lines)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"
