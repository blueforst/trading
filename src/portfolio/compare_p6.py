"""【统一账户组合层 · 阶段六】七场实验的横向对比（docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节）。

脚本入口见 ``scripts/compare_phase6.py``。只读取已落盘的 ``reports/<branch>/<run_id>/summary.json``，生成同台对比报告
``comparison.md`` / ``comparison.json``（默认写入 ``reports/portfolio/phase6_tri_pillar/``）。本模块只做汇总与排版：
不重跑任何实验、不重算回测、不提供调参入口。

同台对比的对象
--------------
* **C1**：离散成熟 CTA 单支柱（阶段五）；**Y1**：Delta 中性期现套利单支柱（阶段五）；
* **P1**：统一账户双支柱（Carry 45% + C1，总杠杆上限 1.0，阶段五）——三支柱的对照基线；
* **O1 / O2**：支柱 C「OI 爆仓出清 / 拥挤反转」单支柱（多空双向 / 纯多头），总杠杆上限 0.90；
* **T1 / T2**：统一账户三支柱（Carry 45% + CTA C1 总杠杆上限 0.90 + OI_Rev O1 / O2 总杠杆上限 0.60）；
* **BTC 买入持有参照**：取自 C1 汇总里的 ``btc_buy_and_hold``（各场共用同一份，它不依赖交易规则）。

标注与口径差异
--------------
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
* 资金费净收入与手续费：统一账户（P1 / T1 / T2）取账户账本的累计流量；C1 / Y1 取各自汇总里 ``flows`` / ``pnl`` 的
  ``*_all`` 项，O1 / O2 取 ``pnl`` 的累计项——都含期末未平仓的仓位，口径一致；
* ``reports/health/metrics_health/metrics_health.json`` 存在时，报告开头附一份 metrics 面板体检摘要；没有则该节显示 -。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..carry import metrics as cm
from ..carry import report as cr
from ..config import REPO_ROOT, UTC

REPORT_FILES: tuple[str, ...] = ("comparison.md", "comparison.json")
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
STRESS_COSTS: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
BASE_COST = 0.0008
DASH = "-"
OUT_DIR = "reports/portfolio/phase6_tri_pillar"
BTC_LABEL = "BTC 买入持有"
PERIODS: tuple[str, ...] = ("2023-12", "2024", "2025", "2026-01~11")  # 规格书第 5 节要求的分年度区间
FOCUS_YEARS: tuple[int, ...] = (2025, 2026)  # 任务书要求单独汇报的两个年度
HEALTH_FILE = "reports/health/metrics_health/metrics_health.json"
GATE_1_LABELS = {"passed": "通过", "failed": "未通过", "unknown": "未知"}
PAIRS: tuple[tuple[str, str], ...] = (("cta", "carry"), ("cta", "oi"), ("carry", "oi"))
PAIR_LABELS: dict[str, str] = {"cta|carry": "ρ(CTA, Carry)", "cta|oi": "ρ(CTA, OI_Rev)", "carry|oi": "ρ(Carry, OI_Rev)"}


@dataclass(frozen=True)
class P6Run:
    code: str
    run_id: str
    folder: str  # reports/ 下的分支目录
    kind: str  # cta / carry / oi_rev / portfolio
    change: str


RUNS: tuple[P6Run, ...] = (
    P6Run("C1", "p5_cta_c1_mature_r2", "reports/cta", "cta", "离散突破 CTA + 月度 Top 10（上市满 180 天）——阶段五的单支柱对照"),
    P6Run("Y1", "p5_carry_y1_baseline", "reports/carry", "carry", "Delta 中性期现资金费率套利单支柱：5 对 × 12% = 最高 60% 现货——阶段五"),
    P6Run(
        "P1", "p5_port_p1_carry_c1", "reports/portfolio", "portfolio",
        "统一账户双支柱：Carry 5 × 9% = 45% + 离散成熟 CTA（C1，总杠杆上限 1.0）——阶段五，三支柱的对照基线",
    ),
    P6Run("O1", "p6_oirev_o1_baseline", "reports/oi_rev", "oi_rev", "OI 爆仓出清 / 拥挤反转单支柱（多空双向），总杠杆上限 0.90"),
    P6Run("O2", "p6_oirev_o2_long_only", "reports/oi_rev", "oi_rev", "OI 爆仓出清单支柱（纯多头，关闭做空机制 B），总杠杆上限 0.90"),
    P6Run(
        "T1", "p6_port_t1_tri_pillar_o1", "reports/portfolio", "portfolio",
        "统一账户三支柱：Carry 45% + CTA C1（总杠杆上限 0.90）+ OI_Rev O1（多空双向，总杠杆上限 0.60）",
    ),
    P6Run(
        "T2", "p6_port_t2_tri_pillar_o2", "reports/portfolio", "portfolio",
        "统一账户三支柱：Carry 45% + CTA C1（总杠杆上限 0.90）+ OI_Rev O2（纯多头，总杠杆上限 0.60）",
    ),
)


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _cost_key(cost: float) -> float:
    return round(float(cost), 6)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def _relative(path: Path) -> str:
    """仓库里的路径记成相对仓库根目录的形式（入库的对比报告不写本机绝对路径）；仓库之外的原样记录。"""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _num(value: Any, digits: int = 2) -> str:
    return DASH if _blank(value) else f"{value:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return DASH if _blank(value) else f"{value:.{digits}%}"


def _x(value: Any, digits: int = 4) -> str:
    return DASH if _blank(value) else f"{value:.{digits}f}x"


def _pass(flag: Any) -> str:
    return "通过" if flag else "未通过"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _clock(iso: str) -> str:
    return iso.replace("T", " ")[:16]


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {path}（该实验尚未运行，或 run_id 不符）")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke"):
        raise ValueError(f"{path} 的汇总来自冒烟测试（合成数据），不能进入对比报告")
    return summary


def _metrics_of(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in cm.PERFORMANCE_KEYS}


def _concentration_rows(label: str, audit: dict[str, Any] | None, *, unit: str) -> list[str]:
    """利润集中度审计一行；没有审计时整行显示 ``-``。"""
    if not audit:
        return [label, unit, *(["-"] * 10)]
    top, trade = audit.get("top_symbol") or {}, audit.get("top_trade") or {}
    return [
        label, unit, str(audit["n_symbols"]), str(audit["n_trades"]), str(top.get("symbol", DASH)),
        _pct(top.get("sum_net_pnl")), _pct(top.get("share_of_net")), _pct(top.get("share_of_gross_profit")),
        _pct(audit.get("top5_symbols_share_of_gross_profit")),
        f"{trade.get('symbol') or trade.get('perp_symbol') or DASH} {_pct(trade.get('net_pnl'))}",
        _pct(audit.get("top5_trades_share_of_net")),
        DASH if _blank(audit.get("min_listing_days_at_entry")) else f"{audit['min_listing_days_at_entry']:.0f}",
    ]


def load_run(run: P6Run, root: Path) -> dict[str, Any]:
    """一场实验的对比指标（取自其 ``summary.json``）。"""
    path = root / run.folder / run.run_id / "summary.json"
    summary = _read_summary(path)
    stress = {
        _cost_key(row["cost_one_way"]): {**_metrics_of(row), **{k: v for k, v in row.items() if k.startswith("n_trades")}}
        for row in summary["stress"]
    }
    maker = summary.get("maker_stress")
    rho_by_year = {
        block["year"]: block["rho"]  # 阶段五的双支柱汇总把分年度的 ρ(CTA, Carry) 放在 pillars 下，年度行里没有
        for block in ((summary.get("pillars") or {}).get("correlation") or {}).get("by_year", [])
        if "rho" in block
    }
    yearly: list[dict[str, Any]] = []
    for row in summary["yearly"]:
        entry: dict[str, Any] = {"period": row["period"], "nav": row["nav"]}
        for key in ("cta_contribution", "carry_contribution", "oi_contribution", "n_trades", "long_net_pnl", "short_net_pnl", "win_rate"):
            if key in row:
                entry[key] = row[key]
        pairs = (row.get("correlation") or {}).get("pairs")
        if pairs is None and row.get("year") in rho_by_year:
            pairs = {"cta|carry": rho_by_year[row["year"]]}
        entry["correlation"] = pairs
        yearly.append(entry)
    pnl, concentration = summary.get("pnl") or {}, summary.get("concentration")
    oi_names = ("pnl", "legs", "exits", "trades", "leverage")
    if run.kind == "oi_rev":  # 单支柱 O1 / O2：OI 腿的各项统计直接挂在汇总顶层
        oi = {name: summary.get(name) for name in oi_names}
        oi["concentration"] = concentration
    elif run.kind == "portfolio":  # 统一账户 P1 / T1 / T2：OI 腿的各项统计挂在 oi_rev 键下（P1 没有这一腿，取到 None）
        oi = {name: (summary.get(name) or {}).get("oi_rev") for name in oi_names}
        oi["concentration"] = (concentration or {}).get("oi_rev")
    else:  # C1 / Y1 没有 OI 腿
        oi = dict.fromkeys((*oi_names, "concentration"))
    return {
        "code": run.code,
        "run_id": run.run_id,
        "kind": run.kind,
        "change": run.change,
        "config_line": summary["config_line"],
        "window": summary["window"],
        "metrics": _metrics_of(summary["metrics"]),
        "stress": stress,
        "maker_stress": None if not maker else {**_metrics_of(maker), **{k: v for k, v in maker.items() if k.startswith("n_trades")}},
        "yearly": yearly,
        "trades": summary.get("trades"),
        "pnl": pnl,
        "oi": oi,
        "flows": summary.get("flows"),
        "account": summary.get("account"),
        "pillars": summary.get("pillars"),
        "concentration": concentration,
        "acceptance": summary.get("acceptance"),
        "gate_3": bool((summary.get("gates") or {}).get("gate_3")),
        "btc_buy_and_hold": summary.get("btc_buy_and_hold"),
        "summary_path": path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix(),
    }


def load_health(root: Path) -> dict[str, Any] | None:
    """metrics 面板体检摘要（``metrics_health.json``，去掉逐月明细）；文件不存在时为 ``None``。"""
    path = root / HEALTH_FILE
    if not path.exists():
        return None
    health = json.loads(path.read_text(encoding="utf-8"))
    health.pop("monthly", None)
    health.pop("per_symbol", None)
    return health


def build_comparison(root: Path, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """读取七场的汇总，整理成对比报告的数据（见 :func:`comparison_markdown`）。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    runs = [load_run(run, root) for run in RUNS]
    windows = {(row["window"]["oos_start"], row["window"]["oos_end"], row["window"]["n_days"]) for row in runs}
    if len(windows) != 1:
        raise ValueError(f"各场的样本外窗口不一致: {sorted(windows)}")
    c1 = next(row for row in runs if row["code"] == "C1")
    return {
        "title": "阶段六三支柱横向对比（C1 / Y1 / P1 / O1 / O2 / T1 / T2 + BTC 买入持有）",
        "generated_at": datetime.now(UTC).isoformat(),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "window": runs[0]["window"],
        "runs": runs,
        "btc_buy_and_hold": {"label": BTC_LABEL, **c1["btc_buy_and_hold"], "source_run": c1["run_id"]},
        "metrics_health": load_health(root),
        "reports_root": _relative(root),
    }


# --------------------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------------------
def _perf_row(label: str, metrics: dict[str, Any]) -> list[str]:
    return [
        label, _pct(metrics.get("total_return")), _pct(metrics.get("ann_return")), _pct(metrics.get("ann_vol")),
        _num(metrics.get("sharpe")), _num(metrics.get("calmar")), _pct(metrics.get("max_drawdown")),
        _num(metrics.get("realized_btc_beta"), 3), _num(metrics.get("btc_daily_return_correlation"), 3),
    ]


def _stress_cells(run: dict[str, Any]) -> list[str]:
    cells = []
    for cost in STRESS_COSTS:
        row = run["stress"].get(_cost_key(cost))
        cells.append(f"{_num(row['sharpe'])} / {_pct(row['max_drawdown'])} / {_pct(row['ann_return'])}" if row else DASH)
    maker = run["maker_stress"]
    cells.append(f"{_num(maker['sharpe'])} / {_pct(maker['max_drawdown'])} / {_pct(maker['ann_return'])}" if maker else DASH)
    return cells


def _yearly_cells(rows: list[dict[str, Any]]) -> list[str]:
    """按 :data:`PERIODS` 取分年度倍数并连乘出全期。"""
    nav = {row["period"]: row["nav"] for row in rows}
    cells, total = [], 1.0
    for period in PERIODS:
        value = nav.get(period)
        cells.append(_x(value))
        total = total * value if value is not None else float("nan")
    return [*cells, _x(total)]


def _account_cells(run: dict[str, Any]) -> list[str]:
    """统一账户诊断一行：三支柱归因、资金费、手续费、现货占用、保证金与名义杠杆。"""
    pillars, account = run["pillars"], run["account"]
    return [
        run["code"], _pct(pillars["cta_pnl"]), _pct(pillars["carry_pnl"]), _pct(pillars.get("oi_pnl")),
        _pct(pillars["funding_net_total"]), _pct(pillars["fees_total"]),
        _pct(pillars["cta_sum_funding_pnl"]), _pct(pillars["cta_sum_fees"]),
        _pct(pillars["carry_sum_funding_pnl"]), _pct(pillars["carry_sum_fees_spot"] + pillars["carry_sum_fees_perp"]),
        _pct(pillars.get("oi_sum_funding_pnl")), _pct(pillars.get("oi_sum_fees")),
        _pct(account["avg_spot_utilization"]), _pct(account["max_spot_utilization"]), _num(account["min_margin_ratio"], 4),
        str(account["margin_guard_hours"]), str(account["n_halvings"]), _num(account.get("max_cta_gross_leverage"), 4),
        _num(account.get("max_oi_gross_leverage"), 4), _num(account["max_perp_gross_leverage"], 4),
    ]


def _standalone_cells(run: dict[str, Any]) -> list[str]:
    """单支柱一行（C1 / Y1 / O1 / O2）：只填自己那一支柱的列，其余为 ``-``。"""
    if run["kind"] == "carry":
        pnl = run["pnl"]
        row = [run["code"], DASH, _pct(pnl["sum_net_pnl_all"]), DASH, _pct(pnl["sum_funding_pnl_all"]), _pct(pnl["sum_fees_all"]),
               DASH, DASH, _pct(pnl["sum_funding_pnl_all"]), _pct(pnl["sum_fees_all"]), DASH, DASH]
    elif run["kind"] == "oi_rev":
        pnl = run["oi"]["pnl"] or {}
        net = sum(pnl.get(key) or 0.0 for key in ("sum_net_pnl", "open_net_pnl_end"))
        row = [run["code"], DASH, DASH, _pct(net), _pct(pnl.get("sum_funding_pnl")), _pct(pnl.get("sum_fees")),
               DASH, DASH, DASH, DASH, _pct(pnl.get("sum_funding_pnl")), _pct(pnl.get("sum_fees"))]
    else:
        flows = run["flows"]
        cta_pnl = flows["sum_realized_pnl"] - flows["sum_fees"] + flows["sum_funding_pnl"] + flows["unrealized_end"]
        row = [run["code"], _pct(cta_pnl), DASH, DASH, _pct(flows["sum_funding_pnl"]), _pct(flows["sum_fees"]),
               _pct(flows["sum_funding_pnl"]), _pct(flows["sum_fees"]), DASH, DASH, DASH, DASH]
    account = run.get("account") or {}
    return [
        *row, _pct(account.get("avg_spot_utilization")), _pct(account.get("max_spot_utilization")),
        _num(account.get("min_margin_ratio"), 4), str(account.get("margin_guard_hours", DASH)), str(account.get("n_halvings", DASH)),
        _num(account.get("max_cta_gross_leverage"), 4), _num(account.get("max_oi_gross_leverage"), 4),
        _num(account.get("max_perp_gross_leverage"), 4),
    ]


ACCOUNT_HEADER = [
    "实验", "CTA 累计损益", "Carry 累计损益", "OI_Rev 累计损益", "全账户资金费净收入", "全账户手续费", "CTA 资金费净收入", "CTA 手续费",
    "Carry 资金费收入", "Carry 四腿手续费", "OI_Rev 资金费率收支", "OI_Rev 手续费", "平均现货占用率", "最高现货占用率",
    "最低期货保证金率", "保证金警戒小时数", "Carry 减半次数", "CTA 名义杠杆最高", "OI_Rev 名义杠杆最高", "全账户永续名义杠杆最高",
]


def _matrix_table(label: str, matrix: list[list[Any]] | None, labels: list[str]) -> list[str]:
    if not matrix:
        return [f"**{label}**：-", ""]
    rows = [[name, *(_num(cell, 3) for cell in line)] for name, line in zip(labels, matrix, strict=True)]
    return [f"**{label}**", "", *_table(["", *labels], rows), ""]


def _health_lines(health: dict[str, Any] | None) -> list[str]:
    """metrics 面板体检摘要；没有体检文件时说明一句。"""
    if not health:
        return [f"- 体检文件 `{HEALTH_FILE}` 不存在，本节从略。", ""]
    boundary = health.get("boundary") or {}
    lines = [
        "| 项目 | 取值 |", "| :--- | ---: |",
        f"| 合约数 | {health.get('n_symbols', DASH)} |",
        f"| 总行数（1H） | {health.get('n_rows', DASH)} |",
        f"| 时间范围（UTC） | {_clock(health.get('first_ts') or '')} ~ {_clock(health.get('last_ts') or '')} |",
        f"| 面板内重复键（必须为 0） | {health.get('n_duplicate_keys', DASH)} |",
        f"| 币本位持仓量无效行（必须为 0） | {health.get('n_invalid_oi_rows', DASH)} |",
        f"| 首末行之间的小时格缺线率 | {_pct(health.get('missing_rate'), 4)} |",
        f"| 有有效 K 线却没有 metrics 的小时占比 | {_pct(health.get('kline_missing_rate'), 4)} |",
        f"| 原始 5 分钟行数 / 去重去掉 / 其中跨日重复 | {health.get('n_raw_rows', DASH)} / {health.get('n_duplicates_removed', DASH)} / "
        f"{health.get('n_cross_day_duplicates', DASH)} |",
        f"| 被 [H:00, H:55] 截断剔除的行 | {health.get('n_outside_window', DASH)} |",
    ]
    for key, name in (("week_before", "边界前 7 天"), ("week_after", "边界起 7 天"), ("seam_pm2h", "边界 ±2 小时")):
        block = boundary.get(key) or {}
        if block:
            lines.append(
                f"| {name}（{boundary.get('date', DASH)}）metrics 小时数 / 12 个样本占比 / 不足 11 个样本占比 / K 线有而 metrics 缺的占比 | "
                f"{block.get('n_hours', DASH)} / {_pct(block.get('share_12_samples'), 2)} / {_pct(block.get('share_lt_11_samples'), 4)} / "
                f"{_pct(block.get('kline_missing_rate'), 4)} |"
            )
    return lines


def comparison_markdown(report: dict[str, Any]) -> str:
    runs: list[dict[str, Any]] = report["runs"]
    window, gate, btc = report["window"], report["gate_1"], report["btc_buy_and_hold"]
    by_code = {row["code"]: row for row in runs}
    btc_base = next((row for row in btc["stress"] if _cost_key(row["cost_one_way"]) == BASE_COST), {})
    btc_stress = {_cost_key(row["cost_one_way"]): row for row in btc["stress"]}
    gate_note = f"；{gate['note']}" if gate["note"] else ""
    lines = [f"# {report['title']}", ""]
    lines += [
        f"- 生成时间：{report['generated_at']}",
        f"- Gate 1（防泄露与账务单元测试全绿）：**{GATE_1_LABELS[gate['status']]}**（{gate['status']}{gate_note}）",
        f"- 样本外窗口（各场与 BTC 买入持有相同）：{_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} UTC，{window['n_days']} 天",
        f"- 成本：基准档永续单边 {BASE_COST:.2%}（Carry 现货单边 = 1.25 ×），压力测试永续 "
        f"{' / '.join(f'{c:.2%}' for c in STRESS_COSTS)}，全部扣除真实资金费率",
        "",
        "## 实验矩阵",
        "",
    ]
    lines += _table(
        ["实验", "run_id", "策略构成", "Gate 3"],
        [[row["code"], f"`{row['run_id']}`", row["change"], _pass(row["gate_3"])] for row in runs],
    )
    lines += [
        "",
        "T1 / T2 的三条腿分别与 C1、Y1（经 P1 的 Carry 段）、O1 / O2 只差规格书第 4 节的三项常数：CTA 总杠杆上限 1.5 → 0.90、"
        "Carry 现货配额 9% / 45%、OI_Rev 总杠杆上限 0.90 → 0.60。P1 相对 T1 / T2 只是没有 OI 腿且 CTA 总杠杆上限为 1.0。",
        "",
        "## 支柱 C 数据底座：metrics 面板体检摘要",
        "",
    ]
    lines += _health_lines(report.get("metrics_health"))
    lines += ["## 核心 OOS 绩效（基准成本档：永续 0.08% / Carry 现货 0.10% + 真实资金费率）", ""]
    lines += _table(
        ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "realized BTC beta", "BTC 日收益相关系数"],
        [_perf_row(row["code"], row["metrics"]) for row in runs] + [_perf_row(BTC_LABEL, btc_base)],
    )
    lines += [
        "",
        "绩效指标在日权益序列（UTC 每日 23:00）上按 365 天年化，定义与裁判层一致；统一账户（P1 / T1 / T2）是三条腿在同一现金与"
        "保证金池里联合回放的结果，不是各策略收益率的事后线性相加。",
        "",
        "## 统一账户诊断：三支柱归因、资金费、手续费、保证金与名义杠杆（基准成本档，初始净值单位）",
        "",
    ]
    lines += _table(
        ACCOUNT_HEADER,
        [_standalone_cells(by_code[code]) for code in ("C1", "Y1", "O1", "O2")]
        + [_account_cells(by_code[code]) for code in ("P1", "T1", "T2")],
    )
    lines += [
        "",
        "累计损益 = 已实现损益 − 手续费 + 资金费率收支 + 期末浮动，全部含期末未平仓的仓位；单支柱各行只填自己那一支柱的列"
        "（P1 没有 OI 腿，该列为 -）。期货保证金率 = Futures_Equity / 全账户永续名义（Futures_Equity = USDT 现金 + 全部永续浮盈，"
        "现货市值不计入；名义是 Carry 空头 + CTA + OI_Rev 的合计）；盘后低于 30% 时下一小时开盘只把 Carry 配对减半。",
        "",
        "## 三支柱日收益相关系数矩阵（统一账户，基准成本档）",
        "",
    ]
    for code in ("P1", "T1", "T2"):
        corr = by_code[code]["pillars"]["correlation"]
        matrix = corr.get("matrix")
        labels = corr.get("labels") or ["CTA", "Carry"]
        if matrix is None:  # 阶段五的双支柱汇总只有两支柱的相关系数
            matrix = [[1.0, corr.get("rho")], [corr.get("rho"), 1.0]]
        lines += _matrix_table(f"{code}（全样本，{corr.get('n_days', 0)} 天）", matrix, labels)
    lines += ["日收益 = 该支柱当日损益 / 前一日收盘总权益；某一支柱在窗口内没有盈亏（方差为 0）时它与别人的相关系数记 -。", ""]
    year_rows = []
    for code in ("P1", "T1", "T2"):
        for row in by_code[code]["yearly"]:
            pairs = row.get("correlation") or {}
            year_rows.append([code, row["period"], *(_num(pairs.get(key), 3) for key in PAIR_LABELS)])
    lines += ["分年度的两两相关系数：", ""]
    lines += _table(["实验", "区间", *PAIR_LABELS.values()], year_rows)
    lines += [
        "",
        "## 分年度三支柱贡献（统一账户，基准成本档）",
        "",
    ]
    lines += _table(
        ["实验", "区间", "净值倍数", "CTA 贡献", "Carry 贡献", "OI_Rev 贡献"],
        [
            [code, row["period"], _x(row["nav"]), _pct(row.get("cta_contribution")), _pct(row.get("carry_contribution")),
             _pct(row.get("oi_contribution"))]
            for code in ("P1", "T1", "T2") for row in by_code[code]["yearly"]
        ],
    )
    lines += [
        "",
        "贡献 = 该支柱当年损益 / 年初总权益，三者之和 = 当年净值倍数 − 1。",
        "",
        "## 成本压力测试与小资金 Maker 调仓专项档（净夏普 / 最大回撤 / 净年化，各档均已扣除真实资金费率）",
        "",
    ]
    lines += _table(
        ["实验", *[f"{cost:.2%}" for cost in STRESS_COSTS], "Maker 专项档"],
        [[row["code"], *_stress_cells(row)] for row in runs]
        + [[BTC_LABEL, *(
            [f"{_num(btc_stress[c]['sharpe'])} / {_pct(btc_stress[c]['max_drawdown'])} / {_pct(btc_stress[c]['ann_return'])}"
             if c in btc_stress else DASH for c in map(_cost_key, STRESS_COSTS)]
        ), DASH]],
    )
    lines += [
        "",
        "每一档都独立重跑完整账本。Maker 专项档：常规调仓永续 0.03% / Carry 现货 0.075%，紧急平仓（CTA 与 OI_Rev 的止损和缺线强平、"
        "期现脱锚、保证金减半）永续 0.08% / Carry 现货 0.10%；各腿的常规调仓同样在下一根 1H open 以市价成交，按 Maker 费率计是"
        "规格书给定的乐观假设。",
        "",
        "## 分年度净值倍数（基准成本档）",
        "",
    ]
    lines += _table(
        ["实验", *PERIODS, "全期"],
        [[row["code"], *_yearly_cells(row["yearly"])] for row in runs] + [[BTC_LABEL, *_yearly_cells(btc["yearly"])]],
    )
    lines += [
        "",
        "倍数 = 区间末权益 / 区间首权益（首段年初取初始净值），全期 = 各段连乘。",
        "",
        "## 支柱 C 独立质量：O1（多空双向）vs O2（纯多头）（基准成本档）",
        "",
    ]
    quality_rows: list[list[str]] = []

    def quality_cell(value: Any, kind: str = "pct") -> str:
        return _pct(value) if kind == "pct" else _num(value) if kind == "num" else str(value)

    def exits_share(oi: dict[str, Any]) -> str:
        return " / ".join(_pct(row.get("share"), 1) for row in (oi["exits"] or []) if row.get("exit_reason") != "delisted_or_stale")

    def leg_value(oi: dict[str, Any], leg: str, key: str) -> str:
        return _pct((oi["legs"] or {}).get(leg, {}).get(key))

    def legs_count(oi: dict[str, Any], leg: str) -> str:
        return str((oi["legs"] or {}).get(leg, {}).get("n_trades", DASH))

    for name, picker in (
        ("已平仓笔数（多 / 空）", lambda oi: f"{oi['trades'].get('n_trades')}（{legs_count(oi, 'long')} / {legs_count(oi, 'short')}）"),
        ("期末未平仓", lambda oi: str(oi["trades"].get("n_open_end"))),
        ("胜率", lambda oi: quality_cell(oi["trades"].get("win_rate"))),
        ("盈亏比（总盈利 ÷ 总亏损绝对值）", lambda oi: quality_cell(oi["trades"].get("profit_factor"), "num")),
        ("平均盈利 ÷ 平均亏损绝对值", lambda oi: quality_cell(oi["trades"].get("payoff_ratio"), "num")),
        ("平均持仓小时", lambda oi: quality_cell(oi["trades"].get("avg_holding_hours"), "num")),
        ("三种离场的笔数占比（EMA20 止盈 / 72h 时间止损 / 2.5×ATR 硬止损）", exits_share),
        ("多头腿（机制 A）净损益", lambda oi: leg_value(oi, "long", "sum_net_pnl")),
        ("空头腿（机制 B）净损益", lambda oi: leg_value(oi, "short", "sum_net_pnl")),
        ("累计价格损益", lambda oi: quality_cell((oi["pnl"] or {}).get("sum_price_pnl"))),
        ("累计资金费率收支", lambda oi: quality_cell((oi["pnl"] or {}).get("sum_funding_pnl"))),
        ("累计手续费", lambda oi: quality_cell((oi["pnl"] or {}).get("sum_fees"))),
        ("已平仓累计净损益", lambda oi: quality_cell((oi["pnl"] or {}).get("sum_net_pnl"))),
        ("全程同时持仓数的最大值", lambda oi: str(oi["trades"].get("max_positions_held"))),
        ("有新开仓的决策点名义杠杆最大值", lambda oi: quality_cell((oi["leverage"] or {}).get("max_alloc_gross_leverage"), "num")),
        ("最大单币占全部净利", lambda oi: quality_cell(((oi["concentration"] or {}).get("top_symbol") or {}).get("share_of_net"), "pct")),
        ("前 5 个币占盈利合约净利合计", lambda oi: quality_cell((oi["concentration"] or {}).get("top5_symbols_share_of_gross_profit"))),
    ):
        quality_rows.append([name, *[picker(by_code[code]["oi"]) for code in ("O1", "O2")]])
    lines += _table(["项目", "O1", "O2"], quality_rows)
    lines += ["", "只计已平仓的记录；单位为初始净值，资金费率收支 + 为收入、- 为付息。集中度占比的分母是全部已平仓净损益"
              "（或盈利合约净损益合计），净损益合计不为正时为 -。", ""]
    focus_rows = []
    for code in ("O1", "O2", "T1", "T2"):
        for row in by_code[code]["yearly"]:
            if int(str(row["period"]).split("-")[0]) in FOCUS_YEARS:
                if code in ("O1", "O2"):
                    focus_rows.append([
                        code, row["period"], str(row.get("n_trades", DASH)), _pct(row.get("long_net_pnl")), _pct(row.get("short_net_pnl")),
                        _pct(row.get("win_rate")), _x(row["nav"]),
                    ])
                else:
                    focus_rows.append([
                        code, row["period"], DASH, _pct(row.get("cta_contribution")), _pct(row.get("carry_contribution")),
                        _pct(row.get("oi_contribution")), _x(row["nav"]),
                    ])
    lines += ["2025 与 2026 两个年度的单独对照（O1 / O2：已平仓笔数、多头腿与空头腿净损益；T1 / T2：三支柱贡献）：", ""]
    lines += _table(["实验", "区间", "已平仓笔数", "多头腿 / CTA", "空头腿 / Carry", "OI_Rev 贡献或胜率", "净值倍数"], focus_rows)
    lines += [
        "",
        "## 单币 / 单笔利润集中度审计（基准成本档，全部已平仓记录）",
        "",
    ]
    conc_header = [
        "对象", "单位", "标的数", "记录数", "净利最大的标的", "标的累计净损益", "占全部净利", "占盈利标的净利合计",
        "前 5 标的占盈利合计", "净利最大的单笔", "前 5 笔占全部净利", "开仓距首根 K 线最小天数",
    ]
    conc_rows: list[list[str]] = [_concentration_rows("C1", by_code["C1"]["concentration"], unit="合约")]
    conc_rows += [_concentration_rows("Y1", by_code["Y1"]["concentration"], unit="配对")]
    conc_rows += [_concentration_rows(code, by_code[code]["oi"]["concentration"], unit="合约") for code in ("O1", "O2")]
    for code in ("P1", "T1", "T2"):
        conc = by_code[code]["concentration"] or {}
        conc_rows += [_concentration_rows(f"{code} · CTA 腿", conc.get("cta"), unit="合约")]
        conc_rows += [_concentration_rows(f"{code} · Carry 腿", conc.get("carry"), unit="配对")]
        if conc.get("oi_rev") is not None:
            conc_rows += [_concentration_rows(f"{code} · OI_Rev 腿", conc.get("oi_rev"), unit="合约")]
    lines += _table(conc_header, conc_rows)
    top_notes = []
    for code in ("O1", "O2"):
        audit = by_code[code]["oi"]["concentration"]
        if audit and audit.get("top_symbol"):
            top_notes.append(f"{code}：{audit['top_symbol']['symbol']} 占全部净利 {_pct(audit['top_symbol']['share_of_net'], 1)}")
    lines += [
        "",
        "占比的分母是全部已平仓净损益（或盈利标的净损益合计），净损益合计不为正时为 -。"
        + ("；".join(top_notes) + "。" if top_notes else "")
        + "“开仓距首根 K 线最小天数”核对上市门槛：C1 / O1 / O2 / T1 / T2 的各腿要求合约在月初决策时已上市满 180 天。",
        "",
        "## Gate 3 正式判定（基准成本档：永续 0.08% / Carry 现货 0.10%）",
        "",
    ]
    gate_rows = []
    for row in runs:
        acceptance = row["acceptance"] or {}
        m = row["metrics"]
        gate_rows.append([
            row["code"], _num(m.get("sharpe")), _pass(acceptance.get("sharpe_ge_1.5")), _pct(m.get("max_drawdown")),
            _pass(acceptance.get("max_drawdown_within_20pct")), _pass(row["gate_3"]),
        ])
    lines += _table(["实验", "净夏普", "净夏普 ≥ 1.5", "最大回撤", "最大回撤 ≤ 20%", "Gate 3"], gate_rows)
    lines += [
        "",
        "Gate 3 = 3 年样本外净夏普 ≥ 1.5 且最大回撤 ≤ 20%；规格书的判定对象是三支柱统一账户（T1 / T2），其余各行只作对照"
        "（单支柱 O1 / O2 另看已平仓笔数与单币集中度，见上两节）。",
        "",
        "## 口径说明",
        "",
        "- 七场实验的规则常数全部来自锁定配置，没有搜参；各场的样本外窗口、成本档与 BTC 买入持有参照完全相同。",
        "- 统一账户里三条腿都按账户总权益定仓；账户级 2.2× 永续名义上限在决策时点约束各腿的新增加仓；保证金率低于 30% 时只把",
        "  Carry 配对减半，CTA 与 OI_Rev 不因此减仓。三条腿各自全额计费，同一币种上的相反仓位不做撮合省费。",
        "- Carry 的资金费：结算小时结束时仍持有的空头入账，结算小时开盘才建仓的配对不计当小时；CTA 与 OI_Rev 的资金费：结算小时",
        "  结束时仍持有的仓位入账，在结算小时开盘建仓的仓位承担当小时结算（与分支一同一口径）。",
        "- OI_Rev 的 4H 信号只用决策时刻之前已闭合的 4H 柱；metrics 小时 H 只用标签落在 [H:00, H:55] 的 5 分钟样本，2026-06-25",
        "  `create_time` 语义变更前后的跨日衔接见上面的体检摘要。",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(cr.jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"


__all__ = [
    "ACCOUNT_HEADER", "BASE_COST", "BTC_LABEL", "FOCUS_YEARS", "GATE_1_STATUSES", "HEALTH_FILE", "OUT_DIR", "PAIR_LABELS", "PAIRS", "PERIODS",
    "P6Run", "REPORT_FILES", "RUNS", "STRESS_COSTS", "build_comparison", "comparison_markdown", "load_health", "load_run", "write_report",
]
