"""【统一账户组合层 · 阶段八】P1 微观结构实验的横向对比与预登记裁决（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 第 2、3 节）。

脚本入口见 ``scripts/compare_phase8.py``。只读取已入库的 ``reports/<branch>/<run_id>/summary.json``、``config_snapshot.yaml`` 与
P0 体检汇总 ``reports/portfolio/phase8_p0_audit/p0_audit.json``，生成一页对照 ``comparison.md`` / ``comparison.json``
（默认写入 ``reports/portfolio/phase8_micro_audit/``）。本模块只做汇总与排版：不重跑任何实验、不重算回测、不提供调参入口。

同台对比的对象
--------------
* **#06 现货 vs 永续主动订单流背离过滤**：``S0``（可匹配现货的成熟 Top-10 上的原版 C1，对照）与 ``S1``（S0 + 现货同向确认）；
* **#08 去杠杆冲击后收益来自大盘择时还是山寨选币**：``O2``（原山寨选币，基线）、``M1``（BTC/ETH 纯大盘择时）与 ``M2``（现货承接选币）；
* **P0-03 纯对照**：``P1_09``（CTA 总杠杆上限 1.0 → 0.90，不挂 OI 腿）与 ``T2_PSVOL``（T2 只改 ``s_vol_source: pillar``），不裁决。

预登记裁决（规格书 2.1 / 2.2；规格书没有量化的地方按下面的事前口径，报告里逐条注明）
------------------------------------------------------------------------------------
* **S1**：基准 0.08% 档净夏普较 S0 提升 ≥ +0.10、最大回撤不恶化、前 5% 大盈利交易保留率 ≥ 75% → 通过（继续验证）；
  夏普提升 < +0.05 或前 5% 大盈利被误杀超过 30%（保留率 < 70%）→ 失败（否定，停止扩展）；其余 → 证据不足。
  保留率 = S0 净利最高的前 5% 交易（笔数向上取整）里开仓信号柱现货同向确认的占比（按笔数计）。
* **M1**：净夏普与「剔除 Top-2 事件后的净夏普」都不低于 O2 → 继续验证（支柱 C 的本质是大盘去杠杆择时）；只满足其一 →
  证据不足；都不满足 → 停止（后两档是工程口径，规格书只写了「追平或超过」）。
* **M2**：规格书只写了检验目的（显著压低 O2 的硬止损率并提升 2024 / 2026 表现），没有数值门槛；工程口径取
  「硬止损占比 ≤ O2 的硬止损占比 − 5pp，且 2024、2026 两年的净值倍数都不低于 O2」为通过，只满足其一为证据不足。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..carry import report as cr
from . import audit_p0 as p0
from . import compare_p6 as p6

OUT_DIR = "reports/portfolio/phase8_micro_audit"
AUDIT_JSON = f"reports/portfolio/{p0.AUDIT_FOLDER}/{p0.AUDIT_NAME}.json"
GATE_1_STATUSES: tuple[str, ...] = p6.GATE_1_STATUSES  # Gate 1（防泄露与账务单元测试）的状态由调用方如实告知
TITLE = "阶段八微观结构实验对照（S0 / S1 / M1 / M2 + 纯对照 P1_09 / T2_PSVOL）"
WINDOW_LABEL = "历史研究对照窗（P0-05：2023-12-01 ~ 2026-11-30 已被前七阶段反复检视，不再视为未见样本外）"
CONTINUE, INSUFFICIENT, STOP = "继续验证", "证据不足", "停止"
S1_SHARPE_GAIN_PASS, S1_SHARPE_GAIN_FAIL = 0.10, 0.05  # 净夏普较 S0 的提升
S1_RETENTION_PASS, S1_RETENTION_FAIL = 0.75, 0.70  # 前 5% 大盈利交易的保留率
M2_STOP_RATE_DROP = 0.05  # M2 的硬止损占比须比 O2 低至少 5 个百分点（工程口径）
M2_YEARS: tuple[int, ...] = (2024, 2026)  # M2 须不低于 O2 的两个净值低谷年
TOL = 1e-12  # 「不恶化」「不低于」比较的浮点容差


@dataclass(frozen=True)
class Row:
    """一页对照表里的一场实验：类别、基线与相对基线的改动；``verdict`` 是裁决函数的键（纯对照为 None）。"""

    code: str
    group: str
    baseline: str
    change: str
    verdict: str | None


RUNS: tuple[p6.P6Run, ...] = (
    p6.P6Run("C1", "p5_cta_c1_mature_r2", "reports/cta", "cta", "离散突破 CTA + 月度 Top 10（上市满 180 天）——阶段五的单支柱基线"),
    p6.P6Run("O2", "p6_oirev_o2_long_only", "reports/oi_rev", "oi_rev", "OI 爆仓出清单支柱（纯多头），总杠杆上限 0.90——阶段六"),
    p6.P6Run("S0", "p8_cta_s0_spot_matched", "reports/cta", "cta", "C1 + 币池只收当月有已验证现货匹配的成熟合约"),
    p6.P6Run("S1", "p8_cta_s1_spot_confirm", "reports/cta", "cta", "S0 + 入场要求现货 4H 主动买卖失衡与方向同号"),
    p6.P6Run("M1", "p8_oirev_m1_btc_eth_timing", "reports/oi_rev", "oi_rev", "纯大盘择时：币池内同步出清 ≥ 2 个时只买 BTC / ETH"),
    p6.P6Run("M2", "p8_oirev_m2_spot_absorb", "reports/oi_rev", "oi_rev", "O2 + 机制 A 要求信号柱现货主动承接 spot_delta_ratio > 0"),
    p6.P6Run("P1", "p5_port_p1_carry_c1", "reports/portfolio", "portfolio", "统一账户双支柱：Carry 45% + C1（总杠杆上限 1.0）——阶段五"),
    p6.P6Run("P1_09", "p8_ctrl_p1_cta09", "reports/portfolio", "portfolio", "P1 的 CTA 总杠杆上限 1.0 → 0.90（不挂 OI 腿）"),
    p6.P6Run("T2", "p6_port_t2_tri_pillar_o2", "reports/portfolio", "portfolio", "统一账户三支柱，s_vol 按账户总权益——阶段六"),
    p6.P6Run("T2_PSVOL", "p8_ctrl_t2_pillar_svol", "reports/portfolio", "portfolio", "T2 只改 s_vol_source: account → pillar"),
    p6.P6Run("T3", "p7_port_t3_rp_base", "reports/portfolio", "portfolio", "风险平价三支柱（各支柱目标波动 10%）——阶段七"),
)

TABLE: tuple[Row, ...] = (
    Row("S0", "#06 现货流 · 对照组", "C1", "币池只收当月有已验证现货匹配的成熟 Top-10（universe.require_spot_match: true）", None),
    Row("S1", "#06 现货流 · 实验组", "S0", "唯一改动：rules.require_spot_delta_confirm: false → true", "s1"),
    Row("M1", "#08 择时 / 选币 · 纯大盘择时", "O2", "只多四项：rules.timing_mode = btc_eth_breadth、timing_symbols、timing_min_breadth = 2、timing_max_single_weight = 0.30", "m1"),
    Row("M2", "#08 择时 / 选币 · 现货承接选币", "O2", "只改三项：data.spot_panel_dir、rules.require_spot_absorb = true、universe.spot_ratio_*（匹配口径，不改币池）", "m2"),
    Row("P1_09", "P0-03 纯对照", "P1", "唯一改动：cta.sizing.max_gross_leverage: 1.0 → 0.90（不挂 OI 腿）", None),
    Row("T2_PSVOL", "P0-03 纯对照", "T2", "唯一改动：portfolio.s_vol_source: account → pillar", None),
)


def _run_of(code: str) -> p6.P6Run:
    return next(run for run in RUNS if run.code == code)


# --------------------------------------------------------------------------------------
# 预登记裁决（纯函数：输入各指标的数值，输出裁决与逐条判断）
# --------------------------------------------------------------------------------------
def _not_less(value: float | None, floor: float | None) -> bool:
    """``value >= floor``（任一缺失记为不满足）。"""
    return value is not None and floor is not None and value >= floor - TOL


def verdict_s1(sharpe_gain: float | None, dd_worse: bool | None, retention: float | None) -> dict[str, Any]:
    """#06 的预登记裁决：S1 相对 S0 的净夏普提升、最大回撤是否恶化、前 5% 大盈利交易的保留率。"""
    gain_pass, gain_fail = _not_less(sharpe_gain, S1_SHARPE_GAIN_PASS), sharpe_gain is not None and sharpe_gain < S1_SHARPE_GAIN_FAIL - TOL
    keep_pass = _not_less(retention, S1_RETENTION_PASS)
    kill_fail = retention is not None and retention < S1_RETENTION_FAIL - TOL
    dd_ok = dd_worse is False
    conditions = {
        "净夏普提升 >= +0.10": gain_pass, "最大回撤不恶化": dd_ok, "前 5% 大盈利保留率 >= 75%": keep_pass,
        "净夏普提升 < +0.05": gain_fail, "前 5% 大盈利保留率 < 70%": kill_fail,
    }
    if gain_fail or kill_fail:
        why = [name for name, flag in (("净夏普提升 < +0.05", gain_fail), ("前 5% 大盈利保留率 < 70%", kill_fail)) if flag]
        verdict, reason = STOP, "触发失败判据（" + "、".join(why) + "）：明确记录「否定」并停止扩展"
    elif gain_pass and dd_ok and keep_pass:
        verdict, reason = CONTINUE, "三项通过判据同时满足"
    else:
        why = [name for name, flag in (("净夏普提升 >= +0.10", gain_pass), ("最大回撤不恶化", dd_ok), ("前 5% 大盈利保留率 >= 75%", keep_pass)) if not flag]
        verdict, reason = INSUFFICIENT, "未触发失败判据，但" + "、".join(why) + "没有达到"
    return {"verdict": verdict, "reason": reason, "conditions": conditions, "sharpe_gain": sharpe_gain, "dd_worse": dd_worse, "retention": retention}


def verdict_m1(sharpe: float | None, sharpe_base: float | None, leave_top2: float | None, leave_top2_base: float | None) -> dict[str, Any]:
    """#08 的预登记裁决（M1）：净夏普与「剔除 Top-2 事件后的净夏普」都追平或超过 O2 才算通过。"""
    conditions = {"净夏普 >= O2": _not_less(sharpe, sharpe_base), "剔除 Top-2 事件后的净夏普 >= O2": _not_less(leave_top2, leave_top2_base)}
    if all(conditions.values()):
        verdict, reason = CONTINUE, "两项都追平或超过 O2：支柱 C 的本质更像是大盘去杠杆择时，后续可切换为 BTC/ETH 择时腿"
    elif any(conditions.values()):
        verdict, reason = INSUFFICIENT, "只满足其一（" + "、".join(name for name, flag in conditions.items() if flag) + "）"
    else:
        verdict, reason = STOP, "两项都低于 O2"
    return {"verdict": verdict, "reason": reason, "conditions": conditions, "sharpe": sharpe, "sharpe_base": sharpe_base,
            "leave_top2": leave_top2, "leave_top2_base": leave_top2_base}


def verdict_m2(
    stop_rate: float | None, stop_rate_base: float | None, nav: dict[int, float], nav_base: dict[int, float]
) -> dict[str, Any]:
    """#08 的预登记裁决（M2，工程口径）：硬止损占比 <= O2 − 5pp，且 2024、2026 两年的净值倍数都不低于 O2。"""
    lower = stop_rate is not None and stop_rate_base is not None and stop_rate <= stop_rate_base - M2_STOP_RATE_DROP + TOL
    years = {year: {"nav": nav.get(year), "nav_base": nav_base.get(year), "not_worse": _not_less(nav.get(year), nav_base.get(year))} for year in M2_YEARS}
    years_ok = all(item["not_worse"] for item in years.values())
    conditions = {"硬止损占比 <= O2 − 5pp": lower, "2024 / 2026 净值倍数都不低于 O2": years_ok}
    if lower and years_ok:
        verdict, reason = CONTINUE, "两项都满足"
    elif lower or years_ok:
        verdict, reason = INSUFFICIENT, "只满足其一（" + "、".join(name for name, flag in conditions.items() if flag) + "）"
    else:
        verdict, reason = STOP, "两项都不满足"
    return {"verdict": verdict, "reason": reason, "conditions": conditions, "stop_rate": stop_rate, "stop_rate_base": stop_rate_base, "years": years}


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def load_experiment(run: p6.P6Run, root: Path) -> dict[str, Any]:
    """一场实验的对比指标（阶段六 :func:`compare_p6.load_run` 的全部字段）外加原始汇总里阶段八要用的几块。"""
    entry = p6.load_run(run, root)
    summary = p6._read_summary(root / run.folder / run.run_id / "summary.json")
    trades = summary["trades"] if run.kind == "oi_rev" else (summary.get("trades") or {}).get("oi_rev") or {}
    entry.update(
        data=summary.get("data") or {},
        created_at=summary.get("created_at"),
        spot_flow=summary.get("spot_flow"),
        timing=summary.get("timing"),
        spot_absorb=summary.get("spot_absorb"),
        stop_rate=(trades["n_exit_stop"] / trades["n_trades"]) if trades.get("n_trades") else None,
        nav_by_year={int(row["year"]): float(row["nav"]) for row in summary.get("yearly") or [] if "year" in row},
        concentration=summary.get("concentration"),
    )
    return entry


def load_audit(root: Path) -> dict[str, Any] | None:
    """P0 体检汇总（事件数、Top 事件占比、剔除 Top-2 后的夏普都在里面）；没有入库时为 None。"""
    path = root / AUDIT_JSON
    if not path.exists():
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("smoke"):
        raise ValueError(f"{path} 来自冒烟测试（合成数据），不能进入对比报告")
    return audit


def event_facts(audit: dict[str, Any] | None, code: str) -> dict[str, Any]:
    """一场 OI 实验的事件诊断：独立事件数、Top-1 / Top-2 事件占全腿净利、剔除 Top-2 事件后的净夏普。

    P0 体检汇总没有入库（或里面缺这一场的事件诊断）时各项为 None：缺失一律记「无从比较」，不当作 0。
    """
    names = ("n_events", "top1_share", "top2_share", "leave_top2_sharpe")
    if audit is None:
        return dict.fromkeys(names)
    if code.upper() == "O2":
        block = (audit.get("p0_02") or {}).get("o2") or {}
        replays = block.get("replays") or []
        shares = (block.get("top_share") or {}).get("top1") or {}
        return {
            "n_events": block.get("n_events"), "top1_share": shares.get("share_of_net"),
            "top2_share": (((block.get("top_share") or {}).get("top2") or {}).get("share_of_net")),
            "leave_top2_sharpe": _replay_sharpe(replays, p0.MICRO_LEAVE_TOP_K),
        }
    block = (audit.get("micro_events") or {}).get(code.lower()) or {}
    return {
        "n_events": block.get("n_events"), "top1_share": None, "top2_share": block.get("top2_share_of_net"),
        "leave_top2_sharpe": (block.get("leave_top2") or {}).get("sharpe"),
    }


def _replay_sharpe(replays: list[dict[str, Any]], k: int) -> float | None:
    """剔除前 ``k`` 个事件那次重放的净夏普（没有那次重放为 None）。"""
    return next((row.get("sharpe") for row in replays if row.get("k") == k), None)


def data_range(entry: dict[str, Any]) -> str:
    """一页对照表的「数据范围」：各面板的行数 / 合约数 + 样本外窗口。"""
    data, window = entry["data"], entry["window"]
    parts = []
    if data.get("n_rows"):
        parts.append(f"永续 {data['n_rows']:,} 行 / {data['n_symbols']} 合约")
    if data.get("n_perp_rows"):
        parts.append(f"永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 合约")
    if data.get("n_spot_rows"):
        parts.append(f"现货 {data['n_spot_rows']:,} 行 / {data.get('n_spot_symbols', '-')} 对")
    if data.get("n_metrics_rows"):
        parts.append(f"metrics {data['n_metrics_rows']:,} 行 / {data['n_metrics_symbols']} 合约")
    parts.append(f"{window['oos_start'][:10]} ~ {window['oos_end'][:10]}（{window['n_days']} 天，{window['n_months']} 次月初刷新）")
    return "；".join(parts)


def stress_cell(entry: dict[str, Any]) -> str:
    """各成本档的净夏普：0.05% / 0.08% / 0.10% / 0.15% / Maker。"""
    cells = [p6._num((entry["stress"].get(p6._cost_key(cost)) or {}).get("sharpe")) for cost in p6.STRESS_COSTS]
    return " / ".join((*cells, p6._num((entry["maker_stress"] or {}).get("sharpe"))))


def concentration_cell(entry: dict[str, Any], facts: dict[str, Any], code: str) -> str:
    """「最大事件贡献」：OI 实验给 Top-1 / Top-2 事件占全腿净利；CTA 实验给前 5 笔占净利与净利最大单笔；统一账户的纯对照不给。"""
    if code in ("O2", "M1", "M2"):
        return f"Top-1 事件 {p6._pct(facts['top1_share'], 1)} / Top-2 事件 {p6._pct(facts['top2_share'], 1)}"
    if entry["kind"] != "cta":
        return p6.DASH
    block = entry.get("concentration") or {}
    return f"前 5 笔占净利 {p6._pct(block.get('top5_trades_share_of_net'), 1)} / 最大单笔 {p6._pct((block.get('top_trade') or {}).get('share_of_net'), 1)}"


def build_comparison(root: Path | str, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """读取各场入库的汇总与 P0 体检汇总，整理成一页对照与预登记裁决（见 :func:`comparison_markdown`）。"""
    if gate_1 not in p6.GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {p6.GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    root = Path(root)
    runs = {run.code: load_experiment(run, root) for run in RUNS}
    audit = load_audit(root)
    facts = {code: event_facts(audit, code) for code in ("O2", "M1", "M2")}
    s0, s1, o2, m1, m2 = (runs[code] for code in ("S0", "S1", "O2", "M1", "M2"))
    gain = _diff(s1["metrics"].get("sharpe"), s0["metrics"].get("sharpe"))
    dd_worse = _diff(s1["metrics"].get("max_drawdown"), s0["metrics"].get("max_drawdown"))
    dd_worse = None if dd_worse is None else dd_worse < -TOL
    retention = s0["spot_flow"].get("top_profit_retention") if s0.get("spot_flow") else None
    verdicts: dict[str, Any] = {
        "s1": verdict_s1(gain, dd_worse, retention),
        "m1": verdict_m1(m1["metrics"].get("sharpe"), o2["metrics"].get("sharpe"), facts["M1"]["leave_top2_sharpe"], facts["O2"]["leave_top2_sharpe"]),
        "m2": verdict_m2(m2["stop_rate"], o2["stop_rate"], m2["nav_by_year"], o2["nav_by_year"]),
        "controls": "P1_09 与 T2_PSVOL 是纯对照，不是新策略，不裁决",
    }
    if facts["M1"]["leave_top2_sharpe"] is None or facts["O2"]["leave_top2_sharpe"] is None:
        # 剔除 Top-2 后的净夏普无从比较：M1 的第二道判据不能裁决。缺失不是「停止」，改记证据不足并在报告里说明原因
        verdicts["m1"] = {
            **verdicts["m1"], "verdict": INSUFFICIENT,
            "reason": "P0 体检汇总里没有剔除 Top-2 事件后的净夏普，M1 的第二道判据无从比较：体检入库后须重新出对比报告",
        }
    metrics = {code: runs[code]["metrics"] for code in p0.P0_03_RUNS}
    configs = {
        code: yaml.safe_load((root / _run_of(code).folder / _run_of(code).run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        for code in p0.P0_03_RUNS
    }
    bridge = p0.bridge_rows(metrics, {(a, b): p0.config_changes(configs[a], configs[b]) for a, b in p0.BRIDGE})
    table: list[dict[str, Any]] = []
    for spec in TABLE:
        entry, m = runs[spec.code], runs[spec.code]["metrics"]
        verdict = verdicts.get(spec.verdict or "", {"verdict": "对照组" if spec.code == "S0" else "纯对照，不裁决", "reason": ""})
        table.append({
            "code": spec.code, "group": spec.group, "baseline": spec.baseline, "change": spec.change, "run_id": _run_of(spec.code).run_id,
            "data_range": data_range(entry), "n_events": facts.get(spec.code, {}).get("n_events"), "metrics": m, "stress": stress_cell(entry),
            "concentration": concentration_cell(entry, facts.get(spec.code, {}), spec.code),
            "verdict": verdict["verdict"], "verdict_reason": verdict["reason"],
        })
    return {
        "title": TITLE, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "window_label": WINDOW_LABEL,
        "gate_1": gate_1, "gate_1_note": gate_1_note, "audit_source": AUDIT_JSON if audit is not None else None,
        "table": table, "runs": runs, "events": facts, "verdicts": verdicts, "bridge": bridge,
        "spot_flow": {"s0": s0.get("spot_flow"), "s1": s1.get("spot_flow")},
    }


def _diff(value: Any, base: Any) -> float | None:
    return None if value is None or base is None else float(value) - float(base)


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _flag(flag: Any) -> str:
    return "-" if flag is None else "满足" if flag else "不满足"


def _verdict_table(name: str, verdict: dict[str, Any], values: dict[str, str]) -> list[str]:
    """一项裁决的条件表 + 结论行。``values`` 是各条件对应的「数值 / 门槛」文本。"""
    rows = [[condition, values.get(condition, p6.DASH), _flag(flag)] for condition, flag in verdict["conditions"].items()]
    return [f"### {name}的预登记裁决", "", *p6._table(["判据", "数值 / 门槛", "判断"], rows), "", f"**{name}结论：{verdict['verdict']}**——{verdict['reason']}。", ""]


def comparison_markdown(report: dict[str, Any]) -> str:
    """一页对照 + 分项诊断与预登记裁决的 Markdown（``comparison.md``）。"""
    runs, facts, verdicts, flow = report["runs"], report["events"], report["verdicts"], report["spot_flow"]
    lines = [
        f"# {TITLE}", "", f"- 窗口：{report['window_label']}",
        f"- 生成时间：{report['created_at']}",
        f"- Gate 1（防泄露与账务单元测试）：{report['gate_1']}" + (f"（{report['gate_1_note']}）" if report["gate_1_note"] else ""),
        "- 事件诊断来源：" + (
            report["audit_source"] if report["audit_source"] else "P0 体检汇总尚未入库（缺少 reports/portfolio/phase8_p0_audit/p0_audit.json），独立事件数与剔除 Top-2 各格为 -"
        ),
        "- 全部数字取自已入库的运行汇总（基准成本档：永续单边 0.08% + 真实资金费率）；本报告不重跑、不重算、不调参。", "",
        "## 一页对照", "",
    ]
    header = [
        "类别", "实验", "run_id", "数据范围", "基线", "相对基线的改动", "独立事件数", "净夏普", "净年化", "总收益", "日线最大回撤",
        "小时级最大回撤", "净夏普 @ 0.05% / 0.08% / 0.10% / 0.15% / Maker", "最大事件 / 集中度", "结论",
    ]
    rows = []
    for item in report["table"]:
        m = item["metrics"]
        rows.append([
            item["group"], item["code"], item["run_id"], item["data_range"], item["baseline"], item["change"],
            p6._num(item["n_events"], 0), p6._num(m.get("sharpe")), p6._pct(m.get("ann_return")), p6._pct(m.get("total_return")),
            p6._pct(m.get("max_drawdown")), p6._pct(m.get("max_drawdown_hourly")), item["stress"], item["concentration"],
            item["verdict"] + (f"（{item['verdict_reason']}）" if item["verdict_reason"] else ""),
        ])
    lines += [*p6._table(header, rows), ""]

    lines += ["## 成本压力测试（每档都独立重跑完整账本；Maker 档 = 常规调仓 0.03% + 紧急平仓 0.08%）", ""]
    header = ["实验", "档位", "净夏普", "净年化", "最大回撤", "小时级最大回撤", "已平仓笔数"]
    rows = []
    for code in ("S0", "S1", "O2", "M1", "M2", "P1_09", "T2_PSVOL"):
        entry = runs[code]
        for cost in p6.STRESS_COSTS:
            row = entry["stress"].get(p6._cost_key(cost)) or {}
            rows.append([code, f"{cost:.2%}", p6._num(row.get("sharpe")), p6._pct(row.get("ann_return")), p6._pct(row.get("max_drawdown")),
                         p6._pct(row.get("max_drawdown_hourly")), p6._num(row.get("n_trades"), 0)])
        maker = entry["maker_stress"] or {}
        rows.append([code, "Maker", p6._num(maker.get("sharpe")), p6._pct(maker.get("ann_return")), p6._pct(maker.get("max_drawdown")),
                     p6._pct(maker.get("max_drawdown_hourly")), p6._num(maker.get("n_trades"), 0)])
    lines += [*p6._table(header, rows), ""]

    s0, s1 = flow["s0"] or {}, flow["s1"] or {}
    lines += ["## 实验 #06：现货同向确认组 vs 仅永续背离组（S0 的已平仓交易，按开仓信号柱分组，基准成本档）", ""]
    if s0:
        header = ["分组", "笔数", "24 小时前向净收益（均值）", "止损离场率", "胜率", "盈亏比", "累计净损益"]

        def group(item: dict[str, Any]) -> list[str]:
            return [
                item["label"], str(item["n_trades"]), p6._pct(item["avg_forward_net_return"]), p6._pct(item["exit_share_stop"], 1),
                p6._pct(item["win_rate"], 1), p6._num(item["profit_factor"]), p6._pct(item["sum_net_pnl"]),
            ]

        rows = [group({"label": "现货同向确认组", **s0["confirmed"]}), group({"label": "仅永续背离组", **s0["perp_only"]})]
        lines += [*p6._table(header, rows), ""]
    lines += [
        f"- S0 前 5% 大盈利交易：{s0.get('n_top_profit', '-')} 笔，其中开仓信号柱现货同向确认 {s0.get('n_top_profit_confirmed', '-')} 笔，"
        f"保留率 {p6._pct(s0.get('top_profit_retention'), 1)}；被拦下的大盈利交易占 S0 全部净利 {p6._pct(s0.get('top_profit_killed_share_of_net'))}。",
        f"- 仅永续背离组里该柱现货缺失的笔数：{s0.get('n_perp_only_missing_spot', '-')}；币池信号柱的现货覆盖率：{p6._pct(s0.get('signal_bar_coverage'))}。",
        f"- S1：被现货确认拦下的候选开仓 {s1.get('n_blocked_spot', '-')} 个，已平仓 {s1.get('n_trades', '-')} 笔。",
        "",
    ]
    v = verdicts["s1"]
    lines += _verdict_table(
        "S1（#06 现货同向确认）", v,
        {
            "净夏普提升 >= +0.10": f"{p6._num(v['sharpe_gain'], 3)}（S1 − S0）",
            "最大回撤不恶化": "日线最大回撤 S1 − S0 = " + ("-" if v["dd_worse"] is None else "恶化" if v["dd_worse"] else "未恶化"),
            "前 5% 大盈利保留率 >= 75%": p6._pct(v["retention"], 1),
            "净夏普提升 < +0.05": f"{p6._num(v['sharpe_gain'], 3)}（S1 − S0）",
            "前 5% 大盈利保留率 < 70%": p6._pct(v["retention"], 1),
        },
    )

    lines += ["## 实验 #08：O2（山寨选币）vs M1（BTC/ETH 大盘择时）vs M2（现货承接选币），基准成本档", ""]
    header = ["指标", "O2（基线）", "M1", "M2"]

    codes = ("O2", "M1", "M2")

    def metric_row(name: str, values: list[Any], kind: str) -> list[str]:
        fmt = {"pct": p6._pct, "pct1": lambda value: p6._pct(value, 1), "num": p6._num, "int": lambda value: p6._num(value, 0)}[kind]
        return [name, *(fmt(value) for value in values)]

    rows = [
        metric_row("净夏普", [runs[c]["metrics"].get("sharpe") for c in codes], "num"),
        metric_row("净年化", [runs[c]["metrics"].get("ann_return") for c in codes], "pct"),
        metric_row("日线最大回撤", [runs[c]["metrics"].get("max_drawdown") for c in codes], "pct"),
        metric_row("小时级最大回撤", [runs[c]["metrics"].get("max_drawdown_hourly") for c in codes], "pct"),
        metric_row("已平仓笔数", [runs[c]["trades"]["n_trades"] for c in codes], "int"),
        metric_row("硬止损占比", [runs[c]["stop_rate"] for c in codes], "pct1"),
        metric_row("独立事件数（相邻入场 ≤ 24 小时）", [facts[c]["n_events"] for c in codes], "int"),
        metric_row("Top-2 事件占全腿净利", [facts[c]["top2_share"] for c in codes], "pct1"),
        metric_row("剔除 Top-2 事件后的净夏普", [facts[c]["leave_top2_sharpe"] for c in codes], "num"),
    ]
    for year in (2024, 2025, 2026):
        rows.append([f"{year} 年净值倍数", *(p6._x(runs[c]["nav_by_year"].get(year)) for c in ("O2", "M1", "M2"))])
    lines += [*p6._table(header, rows), ""]
    v = verdicts["m1"]
    lines += _verdict_table(
        "M1（#08 纯大盘择时）", v,
        {
            "净夏普 >= O2": f"M1 {p6._num(v['sharpe'])} / O2 {p6._num(v['sharpe_base'])}",
            "剔除 Top-2 事件后的净夏普 >= O2": f"M1 {p6._num(v['leave_top2'])} / O2 {p6._num(v['leave_top2_base'])}",
        },
    )
    v = verdicts["m2"]
    lines += _verdict_table(
        "M2（#08 现货承接选币）", v,
        {
            "硬止损占比 <= O2 − 5pp": f"M2 {p6._pct(v['stop_rate'], 1)} / O2 {p6._pct(v['stop_rate_base'], 1)}（门槛 {p6._pct(v['stop_rate_base'] - M2_STOP_RATE_DROP if v['stop_rate_base'] is not None else None, 1)}）",
            "2024 / 2026 净值倍数都不低于 O2": "；".join(
                f"{year}：M2 {p6._x(item['nav'])} / O2 {p6._x(item['nav_base'])}（{'不低于' if item['not_worse'] else '低于'}）"
                for year, item in v["years"].items()
            ),
        },
    )

    lines += ["## P0-03 纯对照的归因桥接（基准成本档；完整拆解见 reports/portfolio/phase8_p0_audit/p0_audit.md）", ""]
    header = ["实验", "净夏普", "净年化", "日线最大回撤", "小时级最大回撤"]
    rows = [
        [code, p6._num(runs[code]["metrics"].get("sharpe")), p6._pct(runs[code]["metrics"].get("ann_return")),
         p6._pct(runs[code]["metrics"].get("max_drawdown")), p6._pct(runs[code]["metrics"].get("max_drawdown_hourly"))]
        for code in p0.P0_03_RUNS
    ]
    lines += [*p6._table(header, rows), ""]
    header = ["桥接", "配置差异（逐键）", "Δ净夏普", "Δ净年化", "Δ日线最大回撤"]
    rows = [
        [f"{row['from']} → {row['to']}", p0.summarize_changes(row["config_changes"]), p6._num(row["diff_sharpe"]),
         p6._pct(row["diff_ann_return"]), p6._pct(row["diff_max_drawdown"])]
        for row in report["bridge"]
    ]
    lines += [*p6._table(header, rows), ""]
    lines += [
        "## 口径说明", "",
        "* 以上窗口已被前七阶段反复检视，按 P0-05 标为历史研究对照窗；无论裁决如何，最终实盘裁决须留待 2026-12 之后的新增前向数据验证。",
        "* S1 的「前 5% 大盈利交易保留率」= S0 净利最高的前 5% 交易（笔数向上取整）里开仓信号柱现货同向确认的占比，按笔数计；"
        "被拦下的大盈利交易占 S0 全部净利的比例另列在上面的分组诊断里。",
        "* M1 的「只满足其一记证据不足、都不满足记停止」与 M2 的全部门槛是运行前定下的工程口径（规格书对 M1 只写了「追平或超过」，"
        "对 M2 没有给数值门槛）；独立事件、Top-2 占比与剔除 Top-2 后的夏普取自 P0 体检的同一套聚类与屏蔽口径。",
        "* P1_09 与 T2_PSVOL 只用来拆增量，不是候选策略，不设通过 / 失败判据。",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写 ``comparison.md`` / ``comparison.json``，返回 Markdown 的路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(cr.jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"


__all__ = [
    "AUDIT_JSON", "CONTINUE", "GATE_1_STATUSES", "INSUFFICIENT", "M2_STOP_RATE_DROP", "M2_YEARS", "OUT_DIR", "RUNS", "S1_RETENTION_FAIL",
    "S1_RETENTION_PASS", "S1_SHARPE_GAIN_FAIL", "S1_SHARPE_GAIN_PASS", "STOP", "TABLE", "TITLE", "WINDOW_LABEL", "Row", "build_comparison",
    "comparison_markdown", "concentration_cell", "data_range", "event_facts", "load_audit", "load_experiment", "stress_cell", "verdict_m1",
    "verdict_m2", "verdict_s1", "write_report",
]
