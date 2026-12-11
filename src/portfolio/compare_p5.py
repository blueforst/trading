"""【统一账户组合层 · 阶段五】五场受控实验的横向对比（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）。

脚本入口见 ``scripts/compare_phase5.py``。只读取已落盘的 ``reports/<branch>/<run_id>/summary.json``，生成同台对比报告
``comparison.md`` / ``comparison.json``（默认写入 ``reports/portfolio/phase5_dual_pillar/``）。本模块只做汇总与排版：
不重跑任何实验、不重算回测、不提供调参入口。

同台对比的对象
--------------
* **R2**（阶段四 Stage 2 的离散突破 CTA，上市门槛 30 天）：对照基线；
* **C1 / C2**：离散成熟 CTA / 连续缓冲带 CTA（上市门槛 180 天）；
* **Y1**：Delta 中性期现资金费率套利单支柱；
* **P1 / P2**：统一账户双支柱（Carry 45% + C1 / C2）；
* **BTC 买入持有参照**：取自 C1 汇总里的 ``btc_buy_and_hold``（各场共用同一份，它不依赖交易规则）。

标注与口径差异
--------------
* R2 的汇总早于阶段五，没有利润集中度审计；调用方可以通过命令行给出 R2 的本地逐笔文件（``outputs/p4s2_cta_r2_micro/trades.csv``），
  由本模块用与 C1 / C2 同一个函数补算并标 †；没有给出时 R2 的审计一格显示 ``-``，其余对象照常对比；
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
* 资金费净收入与手续费：统一账户（P1 / P2）取账户账本的累计流量；C1 / C2 / Y1 取各自汇总里 ``flows`` / ``pnl`` 的
  ``*_all`` 项——两者都含期末未平仓的仓位，口径一致。R2 的汇总没有这一项，显示 ``-``；
* 连续模式（C2 / P2）的一段持仓记一条交易记录，止损离场占比与离散模式不是同一种东西（见各自汇总的“阶段五”小节）。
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
MARK = "†"  # 由本地产物（R2 的逐笔文件）补算的数值
DASH = "-"
OUT_DIR = "reports/portfolio/phase5_dual_pillar"
BTC_LABEL = "BTC 买入持有"
PERIODS: tuple[str, ...] = ("2023-12", "2024", "2025", "2026-01~11")  # 规格书第 5 节要求的分年度区间
GATE_1_LABELS = {"passed": "通过", "failed": "未通过", "unknown": "未知"}


@dataclass(frozen=True)
class P5Run:
    code: str
    run_id: str
    folder: str  # reports/ 下的分支目录
    kind: str  # cta / carry / portfolio
    change: str


RUNS: tuple[P5Run, ...] = (
    P5Run("R2", "p4s2_cta_r2_micro", "reports/cta", "cta", "离散突破 CTA + 月度 Top 10（上市满 30 天）——阶段四 Stage 2 的对照基线"),
    P5Run("C1", "p5_cta_c1_mature_r2", "reports/cta", "cta", "R2 + 上市门槛 30 天 → 180 天（其余常数逐字相同）"),
    P5Run("C2", "p5_cta_c2_continuous", "reports/cta", "cta", "C1 + rules.mode: continuous（连续预测 + ±15% 惰性缓冲带）"),
    P5Run("Y1", "p5_carry_y1_baseline", "reports/carry", "carry", "Delta 中性期现资金费率套利单支柱：5 对 × 12% = 最高 60% 现货"),
    P5Run("P1", "p5_port_p1_carry_c1", "reports/portfolio", "portfolio", "统一账户：Carry 5 × 9% = 45% + 离散成熟 CTA（C1，总杠杆上限 1.0）"),
    P5Run("P2", "p5_port_p2_carry_c2", "reports/portfolio", "portfolio", "统一账户：Carry 45% + 连续缓冲带 CTA（C2，总杠杆上限 1.0）"),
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


def _concentration_rows(label: str, audit: dict[str, Any] | None, *, unit: str, mark: bool = False) -> list[list[str]]:
    """利润集中度审计一行；没有审计时整行显示 ``-``。"""
    if not audit:
        return [[label, unit, *(["-"] * 10)]]
    top, trade = audit.get("top_symbol") or {}, audit.get("top_trade") or {}
    flag = MARK if mark else ""
    return [[
        f"{label}{flag}", unit, str(audit["n_symbols"]), str(audit["n_trades"]), str(top.get("symbol", DASH)),
        _pct(top.get("sum_net_pnl")), _pct(top.get("share_of_net")), _pct(top.get("share_of_gross_profit")),
        _pct(audit.get("top5_symbols_share_of_gross_profit")),
        f"{trade.get('symbol') or trade.get('perp_symbol') or DASH} {_pct(trade.get('net_pnl'))}",
        _pct(audit.get("top5_trades_share_of_net")),
        DASH if _blank(audit.get("min_listing_days_at_entry")) else f"{audit['min_listing_days_at_entry']:.0f}",
    ]]


def _r2_audit(trades_path: Path | None) -> dict[str, Any] | None:
    """用 R2 的本地逐笔文件补算利润集中度审计（与 C1 / C2 同一个函数）；没有给出文件时返回 ``None``。"""
    if trades_path is None or not Path(trades_path).exists():
        return None
    import polars as pl  # 局部导入：只有补算 R2 审计时才需要读表

    from ..cta.pipeline import concentration_audit

    return concentration_audit(pl.read_csv(trades_path))


def load_run(run: P5Run, root: Path) -> dict[str, Any]:
    """一场实验的对比指标（取自其 ``summary.json``）。"""
    path = root / run.folder / run.run_id / "summary.json"
    summary = _read_summary(path)
    stress = {_cost_key(row["cost_one_way"]): {**_metrics_of(row), **{k: v for k, v in row.items() if k.startswith("n_trades")}} for row in summary["stress"]}
    maker = summary.get("maker_stress")
    yearly: list[dict[str, Any]] = []
    for row in summary["yearly"]:
        entry: dict[str, Any] = {"period": row["period"], "nav": row["nav"]}
        for key in ("cta_contribution", "carry_contribution"):
            if key in row:
                entry[key] = row[key]
        yearly.append(entry)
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
        "pnl": summary.get("pnl"),
        "flows": summary.get("flows"),
        "account": summary.get("account"),
        "pillars": summary.get("pillars"),
        "concentration": summary.get("concentration"),
        "phase5": summary.get("phase5"),
        "acceptance": summary.get("acceptance"),
        "gate_3": bool((summary.get("gates") or {}).get("gate_3")),
        "btc_buy_and_hold": summary.get("btc_buy_and_hold"),
        "summary_path": path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix(),
    }


def build_comparison(
    root: Path, *, gate_1: str = "unknown", gate_1_note: str = "", r2_trades: Path | None = None
) -> dict[str, Any]:
    """读取六场的汇总，整理成对比报告的数据（见 :func:`comparison_markdown`）。

    ``r2_trades`` 给出且文件存在时，用它补算 R2 的利润集中度审计并在报告里标 †；否则 R2 的审计一格显示 ``-``。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    runs = [load_run(run, root) for run in RUNS]
    windows = {(row["window"]["oos_start"], row["window"]["oos_end"], row["window"]["n_days"]) for row in runs}
    if len(windows) != 1:
        raise ValueError(f"各场的样本外窗口不一致: {sorted(windows)}")
    c1 = next(row for row in runs if row["code"] == "C1")
    return {
        "title": "阶段五双支柱横向对比（R2 / C1 / C2 / Y1 / P1 / P2 + BTC 买入持有）",
        "generated_at": datetime.now(UTC).isoformat(),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "window": runs[0]["window"],
        "runs": runs,
        "r2_concentration": _r2_audit(r2_trades),
        "r2_trades": None if r2_trades is None else _relative(r2_trades),
        "btc_buy_and_hold": {"label": BTC_LABEL, **c1["btc_buy_and_hold"], "source_run": c1["run_id"]},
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


def _pillar_cells(run: dict[str, Any]) -> list[str]:
    """统一账户诊断一行：两支柱归因、资金费、手续费、现货占用、保证金与相关性。"""
    pillars, account = run["pillars"], run["account"]
    corr = pillars["correlation"]
    return [
        run["code"], _pct(pillars["cta_pnl"]), _pct(pillars["carry_pnl"]), _pct(pillars["funding_net_total"]),
        _pct(pillars["fees_total"]), _pct(pillars["cta_sum_funding_pnl"]), _pct(pillars["cta_sum_fees"]),
        _pct(pillars["carry_sum_funding_pnl"]), _pct(pillars["carry_sum_fees_spot"] + pillars["carry_sum_fees_perp"]),
        _pct(account["avg_spot_utilization"]), _pct(account["max_spot_utilization"]), _num(account["min_margin_ratio"], 4),
        str(account["margin_guard_hours"]), str(account["n_halvings"]), _num(corr["rho"], 3), _pct(corr["both_negative_share"], 1),
    ]


def _standalone_pillar_cells(run: dict[str, Any]) -> list[str]:
    """单支柱一行（Y1 / C1 / C2）：只填自己那一支柱的列，其余为 ``-``。"""
    if run["kind"] == "carry":
        pnl = run["pnl"]
        row = [run["code"], DASH, _pct(pnl["sum_net_pnl_all"]), _pct(pnl["sum_funding_pnl_all"]), _pct(pnl["sum_fees_all"]),
               DASH, DASH, _pct(pnl["sum_funding_pnl_all"]), _pct(pnl["sum_fees_all"])]
    else:
        flows = run["flows"]
        cta_pnl = flows["sum_realized_pnl"] - flows["sum_fees"] + flows["sum_funding_pnl"] + flows["unrealized_end"]
        row = [run["code"], _pct(cta_pnl), DASH, _pct(flows["sum_funding_pnl"]), _pct(flows["sum_fees"]),
               _pct(flows["sum_funding_pnl"]), _pct(flows["sum_fees"]), DASH, DASH]
    account = run.get("account") or {}
    return [
        *row, _pct(account.get("avg_spot_utilization")), _pct(account.get("max_spot_utilization")),
        _num(account.get("min_margin_ratio"), 4), str(account.get("margin_guard_hours", DASH)), str(account.get("n_halvings", DASH)),
        DASH, DASH,
    ]


DIAG_HEADER = [
    "实验", "CTA 累计损益", "Carry 累计损益", "全账户资金费净收入", "全账户手续费", "CTA 资金费净收入", "CTA 手续费",
    "Carry 资金费收入", "Carry 四腿手续费", "平均现货占用率", "最高现货占用率", "最低期货保证金率", "保证金警戒小时数",
    "Carry 减半次数", "ρ(CTA, Carry)", "同日都亏占比",
]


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
    lines += ["", "## 核心 OOS 绩效（基准成本档：永续 0.08% / Carry 现货 0.10% + 真实资金费率）", ""]
    lines += _table(
        ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "realized BTC beta", "BTC 日收益相关系数"],
        [_perf_row(row["code"], row["metrics"]) for row in runs] + [_perf_row(BTC_LABEL, btc_base)],
    )
    lines += [
        "",
        "绩效指标在日权益序列（UTC 每日 23:00）上按 365 天年化，定义与裁判层一致；统一账户（P1 / P2）是两条腿在同一现金与"
        "保证金池里联合回放的结果，不是两条策略收益率的事后线性相加。连续缓冲带 CTA 的单币年化波动预算只有 6%，"
        "它的收益与波动天然小于离散突破 CTA，两者应比夏普与回撤而不是绝对收益。",
        "",
        "## 统一账户诊断：两支柱归因、资金费、手续费、现货占用与保证金（基准成本档，初始净值单位）",
        "",
    ]
    lines += _table(
        DIAG_HEADER,
        [_standalone_pillar_cells(by_code[code]) for code in ("C1", "C2", "Y1")]
        + [_pillar_cells(by_code[code]) for code in ("P1", "P2")],
    )
    lines += [
        "",
        "累计损益 = 已实现损益 − 手续费 + 资金费率收支 + 期末浮动，全部含期末未平仓的仓位；单支柱各行只填自己那一支柱的列。"
        "现货占用率 = 现货市值 / 总权益；期货保证金率 = Futures_Equity / 全账户永续名义（Futures_Equity = USDT 现金 + 全部永续浮盈，"
        "现货市值不计入）；日收益 = 该支柱当日损益 / 前一日收盘总权益，ρ 是两者的相关系数。",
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
        "每一档都独立重跑完整账本。Maker 专项档：常规调仓永续 0.03% / Carry 现货 0.075%，紧急平仓（CTA 止损与缺线强平、"
        "期现脱锚、缺线强平、保证金减半）永续 0.08% / Carry 现货 0.10%；CTA 的常规调仓同样在下一根 1H open 以市价成交，"
        "按 Maker 费率计是规格书给定的乐观假设。",
        "",
        "## 分年度净值倍数（基准成本档）",
        "",
    ]
    lines += _table(
        ["实验", *PERIODS, "全期"],
        [[row["code"], *_yearly_cells(row["yearly"])] for row in runs] + [[BTC_LABEL, *_yearly_cells(btc["yearly"])]],
    )
    lines += ["", "倍数 = 区间末权益 / 区间首权益（首段年初取初始权益），全期 = 各段连乘。", ""]
    lines += ["## 分年度两支柱贡献与相关性（统一账户，基准成本档）", ""]
    for code in ("P1", "P2"):
        run = by_code[code]
        corr = {(row["year"]): row for row in run["pillars"]["correlation"]["by_year"]}
        rows = []
        for row in run["yearly"]:
            year = int(str(row["period"]).split("-")[0])
            rho = corr.get(year, {})
            rows.append([
                row["period"], _pct(row.get("cta_contribution")), _pct(row.get("carry_contribution")), _x(row["nav"]),
                _num(rho.get("rho"), 3), str(rho.get("n_days", DASH)),
                "CTA" if (row.get("cta_contribution") or 0.0) >= (row.get("carry_contribution") or 0.0) else "Carry",
                "是" if (row.get("cta_contribution") or 0.0) * (row.get("carry_contribution") or 0.0) < 0 else "否",
            ])
        lines += [f"**{code}**", ""]
        lines += _table(["区间", "CTA 贡献", "Carry 贡献", "净值倍数", "ρ(CTA, Carry)", "天数", "贡献较大的一侧", "两支柱盈亏互补"], rows)
        lines.append("")
    lines += [
        "贡献 = 该支柱当年损益 / 年初总权益，两者之和 = 当年净值倍数 − 1；“盈亏互补”指当年一支柱盈利、另一支柱亏损。",
        "",
        "## 单币 / 单笔利润集中度审计（基准成本档，全部已平仓记录）",
        "",
    ]
    conc_header = [
        "对象", "单位", "标的数", "记录数", "净利最大的标的", "标的累计净损益", "占全部净利", "占盈利标的净利合计",
        "前 5 标的占盈利合计", "净利最大的单笔", "前 5 笔占全部净利", "开仓距首根 K 线最小天数",
    ]
    conc_rows: list[list[str]] = []
    r2 = report["r2_concentration"]
    conc_rows += _concentration_rows("R2", r2, unit="合约", mark=True) if r2 else [["R2", "合约", *(["-"] * 10)]]
    for code in ("C1", "C2"):
        conc_rows += _concentration_rows(code, by_code[code]["concentration"], unit="合约")
    conc_rows += _concentration_rows("Y1", by_code["Y1"]["concentration"], unit="配对")
    for code in ("P1", "P2"):
        conc = by_code[code]["concentration"] or {}
        conc_rows += _concentration_rows(f"{code} · CTA 腿", conc.get("cta"), unit="合约")
        conc_rows += _concentration_rows(f"{code} · Carry 腿", conc.get("carry"), unit="配对")
    lines += _table(conc_header, conc_rows)
    top_notes = []
    for code in ("R2", "C1", "C2"):
        audit = r2 if code == "R2" else by_code[code]["concentration"]
        if audit and audit.get("top_symbol"):
            top_notes.append(f"{code}：{audit['top_symbol']['symbol']} 占全部净利 {_pct(audit['top_symbol']['share_of_net'], 1)}")
    lines += [
        "",
        f"占比的分母是全部已平仓净损益（或盈利标的净损益合计），净损益合计不为正时为 -。{'；'.join(top_notes) if top_notes else ''}"
        + (
            f"。{MARK} R2 的汇总早于阶段五，这一行由本地逐笔文件 `{report['r2_trades']}` 用与 C1 / C2 同一个函数补算，"
            "没有上市天数一项。"
            if r2
            else "。R2 的汇总里没有审计，也未提供本地逐笔文件，这一行显示 -。"
        ),
        "“开仓距首根 K 线最小天数”核对上市门槛：C1 / C2 要求合约在月初决策时已上市满 180 天。",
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
        "Gate 3 = 3 年样本外净夏普 ≥ 1.5 且最大回撤 ≤ 20%；规格书的判定对象是统一账户组合（P1 / P2），其余各行只作对照。",
        "",
        "## 口径说明",
        "",
        "- 五场实验的规则常数全部来自锁定配置，没有搜参；各场的样本外窗口、成本档与 BTC 买入持有参照完全相同。",
        "- C1 相对 R2 只改上市门槛；C2 相对 C1 只改规则模式（离散突破专用的几道开关显式关掉）；P1 / P2 的两条腿分别与 C1 / C2、Y1 "
        "只差规格书第 4 节的三项常数（Carry 现货配额 9% / 45%、CTA 总杠杆上限 1.0）。",
        "- 统一账户里 CTA 腿按账户总权益定仓；账户级 2.2× 永续名义上限只约束 CTA 的新增加仓；保证金率低于 30% 时只把 Carry 配对减半。",
        "- Carry 的资金费：结算小时结束时仍持有的空头入账，结算小时开盘才建仓的配对不计当小时；期现脱锚（|基差| > 3%）在 8 小时"
        "决策点检查，缺线保护按小时检查。",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(cr.jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"


__all__ = [
    "BASE_COST", "BTC_LABEL", "GATE_1_STATUSES", "OUT_DIR", "PERIODS", "P5Run", "REPORT_FILES", "RUNS", "STRESS_COSTS",
    "build_comparison", "comparison_markdown", "load_run", "write_report",
]
