"""【联合统一账户层 · 阶段十二-A · 报告渲染】单场四支柱汇总的小节模型与 Markdown（终端表格与 Markdown 共用）。

本模块不含任何计算口径，只负责把 :func:`src.joint.quad_pipeline.build_summary` 算好的汇总排成表格：四支柱口径的小节（表现、
成本压力、Gate 3、四腿归因与相关、AI 腿诊断、账户与 ``2.2×`` 约束、分年度、双冲击压力重放）在这里渲染；三条规则腿的交易统计、
多空分腿、离场方式与利润集中度小节直接取自三支柱汇总的 :func:`src.portfolio.tri_pipeline.report_sections`（中位重复单元）。
报告抬头的「窗口性质」一行与各分支、组合层的实现同一口径（阶段八 P0-05），另认 ``p12a_*`` 这种带字母后缀的阶段号。
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any

from ..carry import report as cr
from ..indep_ai import backtester as bt
from ..portfolio import pipeline as pp
from ..portfolio import tri_pipeline as tq
from . import quad_pipeline as qd
from . import quad_pillar as qp

RESEARCH_WINDOW_NOTE = pp.RESEARCH_WINDOW_NOTE
WINDOW_LABEL = "历史研究对照窗（2023-12-01 ~ 2026-11-30 UTC）"
RESEARCH_WINDOW_FROM_PHASE = pp.RESEARCH_WINDOW_FROM_PHASE
DASH = "-"
RENDER = {
    "num": lambda value: cr.fmt(value, 2), "num3": lambda value: cr.fmt(value, 3), "num4": lambda value: cr.fmt(value, 4),
    "pct": lambda value: cr.fmt(value, 2, pct=True), "pct1": lambda value: cr.fmt(value, 1, pct=True), "int": lambda value: cr.fmt(value, 0),
}
METRIC_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_return", "净收益", "pct"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("sharpe", "净夏普", "num"),
    ("sortino", "索提诺", "num"), ("max_drawdown", "日线最大回撤", "pct"), ("max_drawdown_hourly", "小时级最大回撤", "pct"),
    ("calmar", "Calmar", "num"), ("win_rate", "日胜率", "pct"),
)
STRESS_KEYS: tuple[tuple[str, str], ...] = (
    ("total_return", "pct"), ("ann_return", "pct"), ("ann_vol", "pct"), ("sharpe", "num"), ("max_drawdown", "pct"),
    ("max_drawdown_hourly", "pct"), ("calmar", "num"),
)
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}
PILLAR_NAMES: tuple[tuple[str, str], ...] = (("cta", "CTA"), ("carry", "Carry"), ("oi", "OI_Rev"), ("ai", "AI"))
# 三支柱汇总里由本模块换成四支柱口径的小节（按标题前缀识别）；其余小节原样保留
TRI_REPLACED: tuple[str, ...] = (
    "样本外表现", "费率压力测试", "三支柱收益归因", "三支柱日收益相关系数矩阵", "账户与保证金", "分年度净值倍数", "Gate 3 正式判定",
)
RULE_PILLARS: tuple[tuple[str, str], ...] = PILLAR_NAMES[:3]  # 不挂 AI 腿（Q0）时表格只列规则三腿


def research_window_note(summary: dict[str, Any]) -> str | None:
    """阶段八及以后的正式运行，样本外窗口碰到「历史研究对照窗」时，返回报告抬头用的窗口性质说明（与组合层同一口径）。

    冒烟（合成行情）、更早阶段的运行与完全落在对照窗之后的窗口返回 None。``run_id`` 取阶段号：形如 ``p9_*``，阶段号后可以带一个
    小写字母后缀（``p12a_*``）。只影响 Markdown 报告的抬头：汇总 JSON 与任何计算不变。阶段十二-B 的盲测运行由编排层在汇总里写下
    ``window_kind``（``{label, note, gate_note}``：窗口名称、性质说明与 Gate 3 行的说明），优先于按阶段号的推断。
    """
    if summary.get("smoke"):
        return None
    if summary.get("window_kind"):
        return str(summary["window_kind"]["note"])
    phase = re.match(r"p(\d+)(?:[a-z])?_", str(summary.get("run_id") or ""))
    if phase is None or int(phase.group(1)) < RESEARCH_WINDOW_FROM_PHASE:
        return None
    start = datetime.fromisoformat(str(summary["window"]["oos_start"]))
    end = datetime.fromisoformat(str(summary["window"]["oos_end"]))
    return RESEARCH_WINDOW_NOTE if start <= pp.RESEARCH_WINDOW_END and end >= pp.RESEARCH_WINDOW_START else None


def gate_note(summary: dict[str, Any], *, header: bool = False) -> str:
    """Gate 3 那一行 / 抬头那一行的窗口说明：冒烟没有实际意义；盲测窗（阶段十二-B）只是 5 个候选之一、阶段判决在横向对比报告里；
    其余是历史研究对照窗上的研究对照，不构成验收（表格行与报告抬头是阶段十二-A 定稿时的两句原话，逐字保留）。"""
    if summary.get("smoke"):
        return "合成行情冒烟，判定没有实际意义"
    if summary.get("window_kind"):
        return str(summary["window_kind"]["gate_note"])
    return f"{WINDOW_LABEL}上的判定只是研究对照，不构成验收" if header else f"{WINDOW_LABEL}上的研究对照，不构成验收"


def _clock(iso: Any) -> str:
    return "-" if iso is None else str(iso)[:16].replace("T", " ")


def _tiny(value: Any) -> str:
    """浮点舍入量级的恒等式误差：科学计数法。"""
    return DASH if value is None else f"{float(value):.1e}"


def _spread(stats: dict[str, Any] | None, render: Any, *, single: bool = False) -> str:
    """``中位 [最小, 最大]``；只有一个重复单元时直接写取值。"""
    if not stats or stats.get("median") is None or not math.isfinite(float(stats["median"])):
        return DASH
    if single:
        return render(stats["median"])
    return f"{render(stats['median'])} [{render(stats['min'])}, {render(stats['max'])}]"


def _rho(value: Any) -> str:
    return cr.fmt(value, 3)


def _passed(flag: Any) -> str:
    return DASH if flag is None else ("通过" if flag else "未通过")


def _unit_names(summary: dict[str, Any]) -> list[str]:
    return list(summary["units"])


def _unit(summary: dict[str, Any], unit: str, tag: str) -> dict[str, Any]:
    return summary["groups"][unit]["levels"][tag]


def _aggregate(summary: dict[str, Any], group: str, tag: str, key: str) -> dict[str, Any]:
    return summary["aggregate"][group][tag][key]


def _level_label(tag: str) -> str:
    return LEVEL_LABELS.get(tag, tag)


def report_sections(summary: dict[str, Any], params: qd.QuadParams) -> tuple[cr.Section, ...]:
    """单场汇总的全部小节（终端表格与 Markdown 共用）。前八节是四支柱口径（挂了 AI 腿：各集成组一列 + 跨集成组中位数与最小 ~ 最大；
    不挂 AI 腿：只有规则三腿一条账本），随后是三支柱汇总里原样保留的规则腿小节（中位重复单元），再往后是双冲击压力重放
    （挂了 AI 腿才有），最后是口径说明。"""
    tri = params.tri
    units, median = _unit_names(summary), summary["median_unit"]
    enabled = summary.get("ai") is not None
    single = len(units) == 1
    word = "集成组"  # 挂了 AI 腿时的重复单元；不挂时只有规则三腿一条账本，表头与标题另行措辞
    columns = [f"{word} {unit}" for unit in units] if enabled else ["规则三腿"]
    base = qd.tier_tag(tri.carry.cost.fee_perp_one_way)
    spread_col = f"{word}中位数（最小 ~ 最大）" if not single else f"{word}中位数"  # 不挂 AI 腿时没有跨集成组的统计，表里不留这一列
    tags = list(summary["aggregate"]["levels"])
    legs = ("cta", "carry", "oi", "ai") if enabled else ("cta", "carry", "oi")
    # 标题里的「各集成组一列，末列是跨集成组中位数（最小 ~ 最大）」：不挂 AI 腿时改写成一句话
    scope = f"各{word}一列，末列是跨{word}中位数（最小 ~ 最大）" if enabled else "不挂 AI 腿，只有规则三腿一条账本"
    across = f"跨{word}中位数" if enabled else "规则三腿"

    def unit_cell(unit: str, key: str, kind: str, tag: str = base) -> str:
        return RENDER[kind](_unit(summary, unit, tag)["metrics"].get(key))

    def spread(group: str, key: str, kind: str, tag: str = base) -> str:
        return _spread(_aggregate(summary, group, tag, key), RENDER[kind], single=single)

    performance = cr.Section(
        f"样本外表现（统一账户，基准成本档 + 真实资金费率；{scope}）",
        ("指标", *columns, *((spread_col,) if enabled else ())),
        (
            *(
                (label, *(unit_cell(unit, key, kind) for unit in units), *((spread("levels", key, kind),) if enabled else ()))
                for key, label, kind in METRIC_ROWS
            ),
            ("交易日数", str(summary["metrics"]["n_days"]), *(DASH for _ in units[1:]), *((DASH,) if enabled else ())),
        ),
        note="绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时账户权益计算（含初始权益点）。"
        + (f"末列是各{word}同一指标的中位数与最小 ~ 最大；" if enabled else "")
        + "各腿损益加总的口径见「收益归因」一节。",
    )

    def spot_fee(tag: str) -> float | None:
        if tag == bt.MAKER:
            return tri.carry.cost.maker.spot_one_way if tri.carry.cost.maker is not None else None
        return tri.carry.cost.at(_unit(summary, median, tag)["cost_perp_one_way"]).spot_one_way

    stress = cr.Section(
        f"费率压力测试（{'四条腿' if enabled else '三条腿'}共用的永续单边 / Carry 现货单边；"
        + (f"每格：{across}与最小 ~ 最大" if enabled else "不挂 AI 腿") + "；各档均已扣除真实资金费率）",
        ("档位", "永续单边", "Carry 现货单边", "净收益", "净年化", "年化波动", "净夏普", "日线最大回撤", "小时级最大回撤", "Calmar",
         " / ".join(qp.QUAD_LABELS[leg] for leg in legs) + " 已平仓 / 成交"),
        tuple(
            (
                _level_label(tag), cr.fmt(_unit(summary, median, tag)["cost_perp_one_way"], 4, pct=True), cr.fmt(spot_fee(tag), 4, pct=True),
                *(spread("levels", key, kind, tag) for key, kind in STRESS_KEYS),
                " / ".join(
                    DASH if _unit(summary, median, tag)["n_trades"][leg] is None else str(_unit(summary, median, tag)["n_trades"][leg]) for leg in legs
                ),
            )
            for tag in tags
        ),
        note="四档成本：Carry 现货单边 = 1.25 × 永续单边，CTA、OI_Rev 与 AI 腿单边 = 永续单边。每一档都独立重跑完整账本（笔数与成交数取"
        "中位重复单元；AI 腿记指令成交笔数，缺线强平另计）。Maker 专项档：常规调仓永续 0.03% / Carry 现货 0.075%，紧急平仓永续 0.08% / "
        "现货 0.10%；AI 腿资金费过滤阈值在全部成本档上不变。",
    )
    gate = summary["gate_3"]
    sharpe_ok = gate["median_sharpe"] is not None and gate["median_sharpe"] >= gate["sharpe_floor"]
    drawdown_ok = gate["median_max_drawdown"] is not None and gate["median_max_drawdown"] >= gate["max_drawdown_floor"]
    smoke = bool(summary.get("smoke"))
    gate_rows: list[tuple[str, str, str]] = [
        (
            f"{across}净夏普 ≥ {gate['sharpe_floor']:g}", _passed(sharpe_ok),
            _spread({"median": gate["median_sharpe"], "min": gate["median_sharpe_range"][0], "max": gate["median_sharpe_range"][1]},
                    RENDER["num"], single=single),
        ),
        (
            f"{across}日线最大回撤 ≤ {abs(gate['max_drawdown_floor']):.0%}", _passed(drawdown_ok),
            _spread({"median": gate["median_max_drawdown"], "min": gate["median_max_drawdown_range"][0], "max": gate["median_max_drawdown_range"][1]},
                    RENDER["pct"], single=single),
        ),
        (
            "Gate 3（上两项同时满足）", _passed(sharpe_ok and drawdown_ok), gate_note(summary),
        ),
    ]
    if enabled:  # 不挂 AI 腿时只有一条账本，上面的判定就是它自己的判定
        gate_rows += [
            *(
                (f"{word} {unit} 自身是否同时满足", _passed(item["passed"]),
                 f"净夏普 {RENDER['num'](item['sharpe'])}，日线最大回撤 {RENDER['pct'](item['max_drawdown'])}")
                for unit, item in gate["units"].items()
            ),
            (f"全部{word}都通过", _passed(gate["passed_every_unit"]), DASH),
        ]
    gate_section = cr.Section(
        f"Gate 3 正式判定（基准成本档 {base}；按{across}判定，docs/PHASE12A_QUAD_AND_TCN_SPEC.md 1.1）",
        ("门槛", "结果", "取值"),
        tuple(gate_rows),
        note="合成行情冒烟：以下判定只是走通流程，没有实际意义" if smoke else
        str(summary["window_kind"]["gate_note"]) if summary.get("window_kind") else
        "该窗口已被阶段四 ~ 十二反复检视，只是研究对照；Gate 3 的最终裁决留待 2026-12 之后的新增前向数据（P0-05）。",
    )
    pillars = summary["pillars"]
    shown = PILLAR_NAMES if enabled else RULE_PILLARS  # 归因与分年度表里列出的腿
    pillar_rows = [  # 每行三个格；不挂 AI 腿时第 3 格（跨集成组统计）在生成小节时去掉
        ("全期净损益", RENDER["pct"](pillars["total_pnl"]), spread("pillars", "total_pnl", "pct")),
        *(
            (f"{label} 累计损益（占全期净损益）",
             f"{RENDER['pct'](pillars[f'{key}_pnl'])}（{RENDER['pct1'](pillars[f'{key}_share_of_pnl'])}）", spread("pillars", f"{key}_pnl", "pct"))
            for key, label in shown
        ),
        ("CTA：已实现价格损益 / 资金费率收支 / 费用",
         " / ".join(RENDER["pct"](pillars[name]) for name in ("cta_sum_realized_pnl", "cta_sum_funding_pnl", "cta_sum_fees")), DASH),
        ("Carry：基差损益 / 资金费率收入 / 四腿费用",
         " / ".join(RENDER["pct"](pillars[name]) for name in ("carry_sum_basis_pnl", "carry_sum_funding_pnl", "carry_sum_fees_spot", "carry_sum_fees_perp")), DASH),
        ("OI_Rev：价格损益 / 资金费率收支 / 费用",
         " / ".join(RENDER["pct"](pillars[name]) for name in ("oi_sum_realized_pnl", "oi_sum_funding_pnl", "oi_sum_fees")), DASH),
        *(
            [("AI：价格损益 / 资金费率收支 / 费用",
              " / ".join(RENDER["pct"](pillars[name]) for name in ("ai_sum_realized_pnl", "ai_sum_funding_pnl", "ai_sum_fees")), DASH)]
            if enabled else []
        ),
        ("全账户资金费率净收入 / 全部手续费",
         f"{RENDER['pct'](pillars['funding_net_total'])} / {RENDER['pct'](pillars['fees_total'])}", DASH),
        (f"{'四' if enabled else '三'}条腿同日都亏损的天数占比",
         RENDER["pct1"](pillars["correlation"]["all_negative_share" if enabled else "rule_negative_share"]), DASH),
        (f"{'四' if enabled else '三'}腿归因恒等式最大误差（equity − E0 − CTA − Carry − OI_Rev{' − AI' if enabled else ''}）",
         _tiny(summary["account"]["max_attribution_error"]), DASH),
    ]
    word4 = "四" if enabled else "三"
    whose = f"中位{word} {median}" if enabled else "规则三腿"  # 这些单账本小节展示的是哪一条账本
    pillar_section = cr.Section(
        f"{word4}支柱收益归因（基准成本档，初始净值单位；第 2 列是{whose}"
        + (f"，第 3 列是跨{word}中位数与最小 ~ 最大）" if enabled else "）"),
        ("项目", whose, *((spread_col,) if enabled else ())), tuple(row if enabled else row[:2] for row in pillar_rows),
        note="各支柱累计损益 = 已实现损益 − 费用 + 资金费率收支 + 期末浮动；各条腿各自全额收取手续费并结算真实资金费，即使同一小时对同一"
        "合约持相反方向也不做撮合省费（保守独立计费）。日收益 = 该腿当日损益 / 前一日收盘总权益。占比的分母是账户全期净损益，不为正时记 -。",
    )
    corr = pillars["correlation"]
    matrix = cr.Section(
        f"{word4}支柱日收益相关系数矩阵（全样本，基准成本档；{whose}）",
        ("", *corr["labels"][: len(shown)]),
        tuple(
            (label, *(_rho(cell) for cell in row))
            for label, row in [(label, row[: len(shown)]) for label, row in zip(corr["labels"], corr["matrix"] or [], strict=True)][: len(shown)]
        ) if corr.get("matrix") else (),
        note="日收益 = 该腿当日损益 / 前一日收盘总权益。某一条腿在窗口内没有盈亏（方差为 0）时它与别人的相关系数记 -。",
    )
    risks = summary.get("risks") or {}
    risk_section = cr.Section(
        f"各腿自身年化波动与波动贡献占比（基准成本档；{whose}）",
        ("项目", *(label for _, label in shown)),
        (
            ("自身归因日收益的年化波动", *(RENDER["pct"]((risks.get(key) or {}).get("ann_vol")) for key, _ in shown)),
            ("波动贡献占比 cov(r, r_total) / var(r_total)", *(RENDER["pct1"]((risks.get(key) or {}).get("vol_contribution")) for key, _ in shown)),
        ),
        note="r_p 是各腿当日损益 / 前一日收盘总权益，r_total 是账户日收益；各腿的波动贡献占比之和为 1（已计入腿之间的相关）。",
    )
    sections: list[cr.Section] = [performance, stress, gate_section, pillar_section, matrix, risk_section]
    account = {unit: _unit(summary, unit, base)["account"] for unit in units}
    deleverage_mode = "deleverage_n_triggers" in account[units[0]]  # 阶段十二-B：all_perp_deleverage 的运行才有降杠杆统计

    def account_cell(name: str, kind: str = "num4") -> tuple[str, ...]:
        return tuple(RENDER[kind](account[unit].get(name)) for unit in units)

    account_rows = [
        ("全程最低期货保证金率", *account_cell("min_margin_ratio")),
        ("平均期货保证金率（有永续仓位的小时）", *account_cell("avg_margin_ratio")),
        ("保证金警戒的小时数", *account_cell("margin_guard_hours", "int")),
        ("全程 Carry 配对部分减仓次数" if deleverage_mode else "全程 Carry 配对减半次数", *account_cell("n_halvings", "int")),
        ("平均 / 最高现货占用率", *(f"{RENDER['pct'](account[u]['avg_spot_utilization'])} / {RENDER['pct'](account[u]['max_spot_utilization'])}" for u in units)),
        ("CTA 名义杠杆：最高 / 平均", *(f"{RENDER['num4'](account[u]['max_cta_gross_leverage'])} / {RENDER['num4'](account[u]['avg_cta_gross_leverage'])}" for u in units)),
        ("OI_Rev 名义杠杆：最高 / 平均", *(f"{RENDER['num4'](account[u]['max_oi_gross_leverage'])} / {RENDER['num4'](account[u]['avg_oi_gross_leverage'])}" for u in units)),
    ]
    if enabled:
        account_rows.append(("AI 腿名义杠杆（/ 账户总权益）：最高 / 平均",
                             *(f"{RENDER['num4'](account[u]['max_ai_gross_leverage'])} / {RENDER['num4'](account[u]['avg_ai_gross_leverage'])}" for u in units)))
    leverage_cap = tri.carry.account.max_futures_leverage
    account_rows += [
        (f"全账户永续名义杠杆最高（/ 总权益；决策时点上限 {leverage_cap:g}×）", *account_cell("max_perp_gross_leverage")),
        ("全账户永续名义 / 期货保证金权益 最高（盘后）", *account_cell("max_perp_gross_over_futures_equity")),
        (f"盘后名义 / 期货保证金权益 超过 {leverage_cap:g}× 的小时数", *account_cell("hours_perp_gross_above_cap", "int")),
        ("最低期货保证金权益 / 最低总权益", *(f"{RENDER['num4'](account[u]['min_futures_equity'])} / {RENDER['num4'](account[u]['min_equity'])}" for u in units)),
        ("资产负债表恒等式最大误差 / 归因恒等式最大误差",
         *(f"{_tiny(account[u]['max_balance_sheet_error'])} / {_tiny(account[u]['max_attribution_error'])}" for u in units)),
    ]
    if enabled:
        account_rows.append(("触及 2.2× 上限：AI 新开 / 加仓被缩减的决策点数 / 被缩减名义合计",
                             *(f"{account[u]['n_cap_decisions']} / {RENDER['pct'](account[u]['cap_scaled_notional'])}" for u in units)))
    if deleverage_mode:  # 阶段十二-B 2.2：all_perp_deleverage 的降杠杆统计（未开启时没有这几行）
        target = account[units[0]]["deleverage_target_leverage"]

        def held(unit: str, key: str, kind: str = "num4") -> str:
            return RENDER[kind](account[unit].get(f"deleverage_{key}"))

        account_rows += [
            ("降杠杆触发次数（其中：保证金率条件 / 杠杆条件）",
             *(f"{account[u]['deleverage_n_triggers']}（{account[u]['deleverage_n_by_margin_ratio']} / {account[u]['deleverage_n_by_leverage']}）" for u in units)),
            ("降杠杆执行次数 / 窗口末尾已触发但无下一小时可执行", *(f"{account[u]['deleverage_n_executions']} / {account[u]['deleverage_n_unexecuted_end']}" for u in units)),
            ("触发时盘后 名义 / 期货保证金权益 最高 / 触发时最低期货保证金率",
             *(f"{held(u, 'max_leverage_after_hours_at_trigger')} / {held(u, 'min_margin_ratio_at_trigger')}" for u in units)),
            (f"减仓系数 最小 / 中位（减到 {target:g}×）", *(f"{held(u, 'factor_min')} / {held(u, 'factor_median')}" for u in units)),
            (f"执行小时收账后 名义 / 期货保证金权益 最高（目标 {target:g}×）/ 其中仍高于目标(含容差)的次数",
             *(f"{held(u, 'max_leverage_after_hours_post_execution')} / {account[u]['deleverage_n_executions_above_target']}" for u in units)),
            ("降杠杆额外手续费 " + " / ".join(qp.QUAD_LABELS[leg] for leg in qp.QUAD_PILLARS) + "（合计）",
             *(f"{' / '.join(held(u, f'fees_{leg}', 'pct') for leg in qp.QUAD_PILLARS)}（{held(u, 'fees_total', 'pct')}）" for u in units)),
            ("降杠杆落袋的价格损益 " + " / ".join(qp.QUAD_LABELS[leg] for leg in qp.QUAD_PILLARS),
             *(" / ".join(held(u, f"realized_{leg}", "pct") for leg in qp.QUAD_PILLARS) for u in units)),
        ]
    account_section = cr.Section(
        f"账户与保证金（基准成本档；每列一个{word}）" if enabled else "账户与保证金（基准成本档；规则三腿）",
        ("项目", *columns), tuple(account_rows),
        note="期货保证金率 = Futures_Equity / Perp_Gross_Notional（Futures_Equity = USDT_Cash + 全部四条永续腿的浮盈，现货市值不计入）；"
        + (
            "all_perp_deleverage：盘后期货保证金率 < 30% 或全账户永续名义 / 期货保证金权益 > 2.50× 时，下一小时开盘把四条永续腿按同一系数等比减到 "
            "2.0×（有有效 K 线的按 1H open、没有的按最后有效 close，全部按紧急 Taker 费率），取代原先只减半 Carry 的动作；各腿仍在排队的新开指令不改写。"
            if deleverage_mode else
            "盘后低于 30% 时下一小时开盘把全部 Carry 配对减半，CTA、OI_Rev 与 AI 腿不因此减仓。"
        )
        + "额度只在决策点检查并为开仓费预留权益，盘中价格漂移可以让盘后的名义杠杆略高于上限。各腿名义杠杆 = 该腿总名义 / 账户总权益。",
    )
    yearly = summary["yearly"]
    yearly_section = cr.Section(
        f"分年度净值倍数与{word4}支柱贡献（基准成本档；{whose}）",
        ("区间", "天数", "净值倍数", *(f"{label} 贡献" for _, label in shown),
         *((f"ρ({label}, AI)" for _, label in RULE_PILLARS) if enabled else ()), "起始日", "截止日"),
        (
            *(
                (
                    row["period"], DASH if row["n_days"] is None else str(row["n_days"]), f"{row['nav']:.4f}x",
                    *(cr.fmt(row[f"{key}_contribution"], 2, pct=True) for key, _ in shown),
                    *(_rho(row["correlation"].get("pairs", {}).get(f"{key}|ai")) for key, _ in (RULE_PILLARS if enabled else ())),
                    row["start_date"], row["end_date"],
                )
                for row in yearly
            ),
            (
                "全期", str(summary["metrics"]["n_days"]), f"{1.0 + (summary['metrics']['total_return'] or 0.0):.4f}x",
                *(cr.fmt(pillars[f"{key}_pnl"], 2, pct=True) for key, _ in shown), *(DASH for _ in (RULE_PILLARS if enabled else ())),
                yearly[0]["start_date"] if yearly else DASH, yearly[-1]["end_date"] if yearly else DASH,
            ),
        ),
        note="贡献 = 该腿当年损益 / 年初总权益，各腿之和 = 当年净值倍数 − 1；全期行是初始净值单位。ρ 是当年日收益的相关系数"
        "（某一条腿当年没有盈亏时记 -）。",
    )
    sections += [ai_leg_section(summary, units, median, columns, word, single)] if enabled else []
    sections += [account_section, *phase24_sections(summary, units, single), yearly_section]
    sections += [section for section in tq.report_sections(summary, tri) if not section.title.startswith(TRI_REPLACED)]
    if summary.get("stress_replays") is not None:
        sections.append(stress_section(summary, word, single))
    sections.append(conventions_section(summary))
    return tuple(sections)


CONVENTIONS: tuple[tuple[str, str], ...] = (
    (
        "规则腿的开仓额度扣掉 AI 腿",
        "CTA / OI_Rev / Carry 的账户级额度公式里「其它腿已持仓 + 仍在排队的开仓名义」包含 AI 腿（三支柱账户原本就是三条腿互相扣减，"
        "这里按同一机制扩成四条腿），让「账户全部 4 条永续腿的总名义不得超过 2.2 × Futures_Equity」在每个决策点上都成立；"
        "规格书只写明了「超限时仅等比缩减 AI 当次新开仓」，这一条请研发团队确认",
    ),
    ("AI 腿定仓与账面权重按账户总权益", "目标名义 = 目标权重 × 决策时点账户总权益（与三条规则腿同一口径），0.60× / 1.00× 是相对账户总权益的风险预算"),
    (
        "AI 腿的组合波动缩放读自身归因日收益",
        "s_vol_ai = clip(ai_target_vol_ann / sigma_20d, 0.25, 1.00)，sigma_20d 是 r_ai,d = AI 当日损益 / 前一日收盘账户总权益 的最近 20 个"
        "已闭合日的样本标准差 × √365（不足 15 天或波动近零时取 1）；规则三腿的 s_vol 仍读四支柱账户总权益的日收益",
    ),
    (
        "2.2× 约束只在决策点检查",
        "额度按上一小时收盘的盯市口径计算并为 AI 腿自己的成交费预留权益；缺线顺延的指令到成交时仍按决策时点（已缩减后）的目标名义成交，"
        "它的名义在别的腿的额度里一直被扣着；盘中价格漂移可以让盘后的名义杠杆略高于上限（另报超限小时数，不作断言）",
    ),
    ("AI 腿的盯市名义杠杆", "= AI 腿总名义 / 账户总权益（单跑的 AI 线是除以自己的权益）"),
    (
        "Gate 3 的判定口径",
        "按跨重复单元的中位数判定（净夏普 ≥ 1.50 且日线最大回撤 ≤ 20%，基准成本档），另列每个重复单元自身是否通过；"
        "窗口是历史研究对照窗，判定只是研究对照，不构成验收",
    ),
)


def conventions_section(summary: dict[str, Any]) -> cr.Section:
    """口径说明（工程侧确定，请研发团队确认）与 Q0 零回归自检的核对项。"""
    rows = list(CONVENTIONS)
    if budget := (summary.get("ai") or {}).get("budget"):
        scaled = budget["target_vol_ann"] < 0.149  # Q1：规格书 1.1 表的 0.60×
        if scaled and budget["portfolio_vol_target_ann"] < 0.149:  # 阶段十二-B 的 Q1_VFIX：第五个键也跟着缩放
            tail = "阶段十二-B 的 Q1_VFIX：portfolio_vol_target_ann 随 0.60× 同步缩放为 0.09（规格书 2.1），五个键与 A3 的比例一致"
        elif scaled:
            tail = ("规格书 1.1 表的 0.60× 只列出前四个键；portfolio_vol_target_ann（s_vol_ai 的目标波动）规格书没有列入，本场沿用 A3 的 0.15，"
                    "没有跟着乘 0.60，这一条请研发团队确认")
        else:
            tail = "与 A3 逐键相同（1.00×）"
        rows.append(("AI 腿的风险预算", "本场：" + "、".join(f"{key} {value:g}" for key, value in budget.items()) + "。" + tail))
    if "deleverage_n_triggers" in (summary.get("account") or {}):
        rows.append((
            "盘后全永续腿保证金警戒（all_perp_deleverage）",
            "盘后期货保证金率 < 30% 或全账户永续名义 / 期货保证金权益 > 2.50× 时触发，下一小时开盘把四条永续腿按 "
            "f = min(1, 2.0 × Futures_Equity / Perp_Gross_Notional) 等比减仓（盘后取值，全部按紧急 Taker 费率），取代原先只减半 Carry 的动作；"
            "各腿仍在排队的新开指令不改写。Carry 的「部分减仓次数」在本模式里即降杠杆对 Carry 配对的减仓次数；OI_Rev 引擎没有部分减仓字段，"
            "降杠杆落袋的损益与费用由联合层记账并在回放结束后并回它的逐笔表",
        ))
    if (summary.get("ai_leg") or {}).get("execution_delay"):
        hours = summary["ai_leg"]["execution_delay"]["execution_delay_hours"]
        rows.append((
            "AI 腿延迟成交", f"阶段十二-B 2.3 的压测开关：决策不变，排队指令最早在「决策时刻 + {hours} 小时」的 1H open 成交（到点没有有效 K 线则照常顺延）",
        ))
    ai_block = summary.get("ai") or {}
    if ai_block.get("group_preds_mode"):  # 阶段二十四 Track 3 (A)：以下四条都只在对应开关打开时出现（旧运行的口径说明逐字节不变）
        rows.append((
            "AI 腿的预测来源（组级预测的尾部子窗闸）",
            "阶段二十四 Track 3（ai.group_preds_mode，口径 K18）：读预测源 predictions_g1/g2/g3.parquet 的尾部子窗而不重新训练；本场 AI 段与源配置只允许 "
            "data.start / folds.fit_start / folds.oos_start / folds.n_folds 四个键不同且必须是源的尾部，复用前在源运行自己的数据世界上过 AI 线既有的组级复用闸，"
            "尾部各折与回放世界逐行核对，三份组级文件的 SHA-256 与配置钉的期望值逐个相同"
            + ("（冒烟模式没有可核对的预测源：退回进程内训练）" if ai_block["group_preds_mode"] == qd.GROUP_MODE_SMOKE else ""),
        ))
    if ai_block.get("regime"):
        rows.append((
            "AI 腿的因果 Regime 缩放",
            f"trading.regime_scale_mode: {ai_block['regime']['mode']}（阶段二十三 Track 0 的 R0_DEF / R0_SYM，阶段二十四 Track 3 起可挂到 AI 腿）："
            "决策时点把组合目标的波动率定仓乘上 m_t（由 Batch 2 市场级面板因果生成，与 AI 腿稠密面板同一小时轴）",
        ))
    if summary.get("netting"):
        rows.append((
            "跨支柱内部轧差",
            "阶段二十四 Track 3（carry.account.internal_netting，缺省关闭）：同一撮合小时、同一合约上两条永续腿方向相反的 1H open 常规单配对，"
            "min(买量, 卖量) 的部分按 2 × Q_match × P × min(买侧成交量加权费率, 卖侧成交量加权费率) 把手续费返还现金（独立科目）；各腿的持仓与自己的费用科目不动，"
            "账本多出 netting_notional_saved / netting_fee_rebate 两列，全期恒等式另加 Σ 返还",
        ))
    if summary.get("maker_fill_model"):
        rows.append((
            "Maker 档触价撮合",
            f"阶段二十四 Track 3（cost.maker_fill_model: {summary['maker_fill_model']['model']}，缺省 ideal）：只在 Maker 专项档生效——买入 low < open、"
            "卖出 high > open 严格击穿才按 1H open + Maker 费率成交，否则按该小时 close + Taker 费率回退（数量按「目标名义 ÷ 成交价」重算）；"
            "紧急成交（止损 / 缺线强平 / 盘后降杠杆）与 CTA 的限价分批止盈不进模型，四个 Taker 档逐位不变",
        ))
    if zero := summary.get("zero_regression"):
        local = zero.get("local") or {}
        hourly = zero.get("max_abs_equity_diff")  # 冒烟：进程内重跑的逐小时权益；正式：本地留存的 T3_ASVOL 逐小时账本
        if hourly is None and local.get("hourly_ledger") is not None:
            hourly = local["hourly_ledger"].get("max_abs_equity_diff")
        rows += [
            ("Q0 零回归自检 · 核对方式", "冒烟：进程内用三支柱原路径重跑基准档并逐位比较账本与三条腿的逐笔记录" if zero["mode"] == "smoke_in_process"
                                     else "正式：与已入库的 T3_ASVOL 汇总逐档比较绩效指标，并与本地留存的 hourly_ledger.csv / daily_nav.csv 逐小时、逐日比较权益"),
            ("Q0 零回归自检 · 逐小时权益最大偏差", "-" if hourly is None else f"{hourly:.2e}"),
            ("Q0 零回归自检 · 绩效指标最大偏差", f"{zero['max_abs_metric_diff']:.2e}"),
            ("Q0 零回归自检 · 账本 / 逐笔记录逐位相同", "-" if "ledger_identical" not in zero else f"{zero['ledger_identical']} / {zero['trades_identical']}"),
            ("Q0 零回归自检 · 本地 hourly_ledger.csv / daily_nav.csv", "本地明细不存在，未核对" if not local else " / ".join(
                f"{name}：{'未核对' if item is None else ('一致' if item['matched'] else '**不一致**')}" for name, item in local.items()
            )),
        ]
    if summary.get("stress_replays") is not None:
        rows.append((
            "双冲击压力重放", "只读诊断，不改正式账本、不进入任何裁决与计分；AI 强制空仓窗口只能由诊断命令行传入（配置里没有对应的键），"
            "OI 事件窗口取自阶段十一已公布的 T3_ASVOL 审计汇总（冒烟模式在进程内归组）",
        ))
    return cr.Section("口径说明（工程侧确定，请研发团队确认）", ("项目", "说明"), rows)


def phase24_sections(summary: dict[str, Any], units: list[str], single: bool) -> list[cr.Section]:
    """阶段二十四 Track 3 的两张披露表（对应开关关闭时汇总里没有这两个键，一张都不出；旧运行的报告逐字节不变）。

    * 跨支柱内部轧差：各成本档的返还手续费、节省名义、占四腿手续费的比例、有配对的小时数与恒等式误差（跨重复单元的中位数 ``[最小, 最大]``）；
    * Maker 档触价撮合（``cost.maker_fill_model: bar_touch_fallback``）：各重复单元 × 各腿的常规单笔数、Maker 成交率（按名义）、回退 Taker 的
      逆向滑点与相对理想 Maker 多付的手续费。
    """
    out: list[cr.Section] = []
    netting = summary.get("netting")
    if netting:
        def cell(tag: str, key: str, render: Any) -> str:
            return _spread(netting[tag].get(key), render, single=single)

        out.append(
            cr.Section(
                "跨支柱内部轧差（carry.account.internal_netting；返还 = 2 × min(买量, 卖量) × 开盘价 × min(买侧加权费率, 卖侧加权费率)）",
                ("成本档", "返还手续费", "节省名义", "占四腿手续费", "有配对的小时数", "配对的合约小时数", "全期恒等式误差"),
                tuple(
                    (
                        LEVEL_LABELS[tag], cell(tag, "netting_fee_rebate", RENDER["pct"]), cell(tag, "netting_notional_saved", RENDER["pct"]),
                        cell(tag, "netting_share_of_fees", RENDER["pct1"]), cell(tag, "netting_n_hours_with_netting", RENDER["int"]),
                        cell(tag, "netting_n_symbol_hours", RENDER["int"]),
                        _tiny(netting[tag]["netting_identity_error"]["max"] if netting[tag].get("netting_identity_error") else None),
                    )
                    for tag in netting
                ),
                note="同一撮合小时、同一合约上两条永续腿方向相反的 1H open 常规单才配对（止损 / 缺线强平 / 盘后降杠杆与 Carry 现货腿不进配对池）；"
                "返还直接计入 USDT_Cash，各腿的持仓与自己的费用科目不动。全期恒等式 equity_end − E0 = CTA + Carry + OI_Rev + AI + Σ 返还 的误差取各重复单元的最大值"
                + _netting_bound_note(summary),
            )
        )
    model = summary.get("maker_fill_model")
    if model and model.get("units"):
        def terms(unit: str, leg: str) -> str:
            stats = model["units"][unit][leg]
            bps = stats["adverse_slippage_bps"]
            return (
                f"{RENDER['pct1'](stats['maker_fill_rate_by_notional'])} / {DASH if bps is None else f'{bps:.2f}'} / "
                f"{RENDER['pct'](stats['extra_fee_vs_ideal'])}（{stats['n_regular']:,}）"
            )

        out.append(
            cr.Section(
                f"Maker 档触价撮合（cost.maker_fill_model: {model['model']}；只影响 Maker 专项档，四个 Taker 档逐位不变）",
                ("腿", *(f"{unit}：Maker 成交率 / 回退的逆向滑点（bps）/ 相对理想 Maker 多付的手续费（常规单笔数）" for unit in units)),
                tuple((label, *(terms(unit, leg) for unit in units)) for leg, label in (*PILLAR_NAMES, ("total", "四腿合计"))),
                note="买入 low < open、卖出 high > open 严格击穿才按 1H open + Maker 费率成交，否则按该小时 close + Taker 费率回退（数量按「目标名义 ÷ 成交价」重算）；"
                "止损 / 缺线强平 / 盘后降杠杆等紧急成交不进模型。Maker 成交率按成交名义计；逆向滑点 = Σ (成交价 − 开盘价) × 带符号数量 / 常规单名义，"
                "买入在更高的 close、卖出在更低的 close 成交为正（不利）；多付的手续费 = 实付 − 同一笔单若按开盘价以 Maker 成交本该付的。Carry 只计永续腿。",
            )
        )
    return out


def ai_leg_section(summary: dict[str, Any], units: list[str], median: str, columns: list[str], word: str, single: bool) -> cr.Section:
    """AI 腿在四支柱账户里的诊断（基准成本档）：损益拆解、归因日收益、换手、杠杆、波动缩放、资金费过滤与 ``2.2×`` 触限。"""
    legs = {unit: _unit(summary, unit, qd.tier_tag(summary["cost"]["fee_perp_one_way"])).get("ai_leg") or {} for unit in units}

    def cells(pick: Any) -> tuple[str, ...]:
        return tuple(pick(legs[unit]) for unit in units)

    def split(leg: dict[str, Any], names: tuple[str, ...], kind: str) -> str:
        return " / ".join(RENDER[kind]((leg.get("pnl") or {}).get(name)) for name in names)

    def scale(leg: dict[str, Any]) -> str:
        block = leg.get("vol_scale") or {}
        if not block:
            return DASH
        share = RENDER["pct1"](block["n_scaled"] / block["n_decisions"]) if block.get("n_decisions") else DASH
        return f"{RENDER['num4'](block['min'])} / {RENDER['num4'](block['median'])} / {RENDER['num4'](block['mean'])}；{share}"

    def coin(leg: dict[str, Any], k: int) -> str:
        block = (leg.get("concentration") or {}).get(f"top{k}")
        if not block or not block.get("symbols"):
            return DASH
        share = block.get("share_of_net")
        return f"{' / '.join(block['symbols'][:3])}（{RENDER['pct'](block['net_pnl'])}" + (f"，占 {RENDER['pct1'](share)}）" if share is not None else "）")

    def counts(leg: dict[str, Any], keys: tuple[str, ...]) -> str:
        return " / ".join(str((leg.get("counts") or {}).get(key)) for key in keys)

    filt = summary["ai_leg"].get("funding_filter") if summary.get("ai_leg") else None
    rows = [
        ("净损益（价格损益 + 资金费 − 费用 + 期末浮动）", *cells(lambda leg: RENDER["pct"]((leg.get("pnl") or {}).get("net")))),
        ("价格损益 / 资金费率收支 / 费用 / 期末浮动", *cells(lambda leg: split(leg, ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end"), "pct"))),
        (
            "自身归因日收益：年化波动 / 净夏普 / 全期合计",
            *cells(lambda leg: " / ".join((RENDER["pct"]((leg.get("attributed") or {}).get("ann_vol")), RENDER["num"]((leg.get("attributed") or {}).get("sharpe")),
                                          RENDER["pct"]((leg.get("attributed") or {}).get("sum"))))),
        ),
        ("月均单边换手", *cells(lambda leg: RENDER["pct"]((leg.get("turnover") or {}).get("monthly_one_way_turnover")))),
        ("决策时点目标杠杆最高 / 盯市名义杠杆最高（相对账户总权益）",
         *cells(lambda leg: f"{RENDER['num4'](leg.get('max_target_leverage'))} / {RENDER['num4'](leg.get('max_mtm_leverage'))}")),
        ("组合波动缩放 s_vol：最小 / 中位 / 均值；缩放生效的决策点占比", *cells(scale)),
    ]
    if summary["ai_leg"] and summary["ai_leg"].get("max_net_exposure") is not None:
        rows.append(("约束后净敞口绝对值最高", *cells(lambda leg: RENDER["num4"](leg.get("max_net_exposure")))))
    if filt is not None:
        keys = ("n_blocked_open", "n_degraded_reverse", "n_missing_fallback", "affected_notional")
        rows.append((
            f"资金费过滤：拦截开仓 / 反手降级 / 回看窗口缺失回退 / 受影响名义（阈值 {filt['cap']:.4%}）",
            *cells(lambda leg: " / ".join((*(str((leg.get("funding_filter") or {}).get(key)) for key in keys[:3]), RENDER["pct"]((leg.get("funding_filter") or {}).get(keys[3]))))),
        ))
    rows += [
        ("决策点 / 指令 / 成交 / 缺线强平 / 退池平仓", *cells(lambda leg: counts(leg, ("n_decisions", "n_orders", "n_fills", "n_stale_closes", "n_exit_pool")))),
        ("期末未平仓合约数", *cells(lambda leg: counts(leg, ("n_open_end",)))),
        ("净损益最大的前 1 个合约（占全部净损益）", *cells(lambda leg: coin(leg, 1))),
        ("净损益最大的前 3 个合约（占全部净损益）", *cells(lambda leg: coin(leg, 3))),
    ]
    if any(leg.get("execution_delay") for leg in legs.values()):  # 阶段十二-B 2.3：延迟成交开启时才有这一行
        rows.append((
            "成交延迟（小时）/ 因延迟顺延的（指令, 小时）次数",
            *cells(lambda leg: f"{(leg.get('execution_delay') or {}).get('execution_delay_hours')} / {(leg.get('execution_delay') or {}).get('n_delay_deferred')}"),
        ))
    return cr.Section(
        f"AI 腿诊断（基准成本档；第 2 列是中位{word}，其余各列是各{word}自己的取值）", ("项目", *columns), tuple(rows),
        note="AI 腿按账户总权益定仓；组合波动缩放只读 AI 腿自身的归因日收益（当日损益 / 前一日收盘账户总权益）的最近 20 个已闭合日。"
        "占比的分母是 AI 腿自己的全期净损益，不为正时记 -。",
    )


def stress_section(summary: dict[str, Any], word: str, single: bool) -> cr.Section:
    """双冲击联合压力测试：每个场景各重复单元完整重放的净夏普、回撤与四腿累计损益（跨重复单元中位数与最小 ~ 最大）。"""
    block = summary["stress_replays"]
    shown_for_stress = PILLAR_NAMES  # 压力重放只在挂了 AI 腿时才有，四腿齐全
    keys: tuple[tuple[str, str], ...] = (("sharpe", "num"), ("ann_return", "pct"), ("ann_vol", "pct"), ("max_drawdown", "pct"), ("max_drawdown_hourly", "pct"))
    header = ("场景", "净夏普", "净年化", "年化波动", "日线最大回撤", "小时级最大回撤", *(f"{label} 累计损益" for _, label in shown_for_stress), "账户累计损益")
    rows = [
        ("原账本（基准成本档，不屏蔽任何窗口）", *(_spread(_aggregate(summary, "levels", block["cost_tag"], key), RENDER[kind], single=single) for key, kind in keys),
         *(_spread(_aggregate(summary, "pillars", block["cost_tag"], f"{p}_pnl"), RENDER["pct"], single=single) for p, _ in shown_for_stress),
         _spread(_aggregate(summary, "pillars", block["cost_tag"], "total_pnl"), RENDER["pct"], single=single))
    ]
    reasons = []
    for name, label in qd.SCENARIO_LABELS.items():
        scenario = block["scenarios"].get(name)
        if scenario is None:
            if name != "oi_top2" and not block.get("ai_flat_windows"):
                reasons.append(f"「{label}」没有做：诊断命令行没有给出 AI 强制空仓窗口")
            elif name != "ai_flat" and not block.get("oi_windows"):
                reasons.append(f"「{label}」没有做：OI 事件不足 2 个，没有可屏蔽的窗口")
            rows.append((label, *(DASH for _ in header[1:])))
            continue
        rows.append((
            label, *(_spread(scenario["metrics"][key], RENDER[kind], single=single) for key, kind in keys),
            *(_spread(scenario["pillars"][f"{p}_pnl"], RENDER["pct"], single=single) for p, _ in shown_for_stress),
            _spread(scenario["pillars"]["total_pnl"], RENDER["pct"], single=single),
        ))
    source = (block.get("oi_window_source") or {}).get("source")
    source_text = (
        "冒烟模式在进程内由不挂 AI 腿的基准档重放归组" if source in (None, "in_process_smoke")
        else f"阶段十一已公布的 T3_ASVOL 审计汇总（{source}）"
    )
    flats = "、".join(f"{first[:10]} ~ {_last_day(last)}" for first, last in block.get("ai_flat_windows") or [])
    note = (
        "只读诊断，不改正式账本、不进入任何裁决与计分：每个场景都从初始现金完整重放统一账户（基准成本档），被屏蔽窗口之外一切照旧，"
        f"其后的仓位与权益路径随重放自然演变。OI 事件窗口取自{source_text}"
        + (f"（{len(block['oi_windows'])} 个事件，按首笔入场 ~ 末笔入场归组）" if block.get("oi_windows") else "（没有可屏蔽的事件）")
        + (f"；AI 强制空仓窗口（含止日全天）来自诊断命令行：{flats}" if flats else "")
        + "。" + ("；".join(reasons) + "。" if reasons else "")
    )
    return cr.Section(
        f"双冲击联合压力测试（基准成本档，完整重放；每格：{word}中位数与最小 ~ 最大）", header, tuple(rows), note=note,
    )


def _last_day(iso: str) -> str:
    """强制空仓窗口在联合层汇总里记成展开后的半开区间 ``[起, 止)``（命令行给的止日已含全天）：最后一个被屏蔽的小时是 ``止 − 1h``。"""
    return (datetime.fromisoformat(iso) - timedelta(hours=1)).date().isoformat()


def _prediction_source_line(provenance: dict[str, Any] | None) -> str:
    """汇总抬头「AI 腿预测来自哪里」的一句：冒烟（现场训练）/ 逐种子复用（阶段十一、十二）/ 组级预测的尾部子窗（阶段二十四 Track 3，口径 K18）。"""
    if not provenance:
        return "冒烟模式：在合成面板上把配置里的模型各训一遍"
    if provenance.get("mode") == qd.q24.GROUP_MODE:
        tail = provenance.get("tail_subwindow") or {}
        return (
            f"复用 `{provenance['dir']}`（run_id `{provenance['run_id']}`）的**组级**样本外预测（predictions_g*.parquet，本场没有重新训练）的尾部子窗："
            f"本场 {provenance['n_folds']} 折 = 源 {provenance['n_folds_source']} 折的第 {int(tail.get('fold_offset', 0)) + 1} ~ {provenance['n_folds_source']} 折"
            f"（折号偏移 {tail.get('fold_offset')}；本场 AI 段与源配置只差 {' / '.join(provenance.get('allowed_differences') or [])} 四个键）；复用前已在源运行"
            f"自己的数据世界上过 AI 线既有的组级复用闸，尾部各折与回放世界逐行核对，每个集成组 {provenance['n_predictions_per_group']:,} 行预测完整，"
            + ("三份组级文件的 SHA-256 与配置钉的期望值逐个相同" if provenance.get("sha256_pinned") else "三份组级文件的 SHA-256 已登记")
        )
    return (
        f"复用 `{provenance['dir']}`（run_id `{provenance['run_id']}`）的样本外预测，本场没有重新训练；复用前已核对 "
        f"{' / '.join(provenance['config_sections'])} 六段配置逐键一致，每个种子 {provenance['n_predictions_per_seed']:,} 行预测完整"
    )


def _netting_bound_note(summary: dict[str, Any]) -> str:
    """轧差恒等式误差的上限说明：近期窗（21,912 小时、期末权益不超过 2.8 倍初始净值）上就是注册常数 ``NETTING_TOL``，文字与阶段二十四逐字节相同；
    窗口更长或期末权益更高时上限按两者放大（阶段二十六口径 K26-17），这里给出本场各重复单元里最大的那个上限。"""
    hours = int(summary["window"]["n_hours"])
    top = max(qp.netting_identity_tol(hours, 1.0 + float(level["metrics"]["total_return"])) for block in summary["groups"].values() for level in block["levels"].values())
    if top == qp.NETTING_TOL:
        return f"（上限 {qp.NETTING_TOL:g}）。"
    return (
        f"（上限 {qp.NETTING_TOL:g} × max(1, 小时数 / {qp.NETTING_TOL_HOURS:,}) × max(1, 期末权益 / {qp.NETTING_TOL_EQUITY:g})，本场各重复单元的最大上限 {top:.3g}；"
        "阶段二十六口径 K26-17）。"
    )


def summary_markdown(summary: dict[str, Any], params: qd.QuadParams) -> str:
    """单场汇总的 Markdown（报告抬头含 P0-05「窗口性质」一行、规则与 AI 腿摘要、预测来源、Q0 零回归自检与 Gate 3 结论）。"""
    data, window = summary["data"], summary["window"]
    enabled = summary.get("ai") is not None
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data_line = (
            f"`{data['source']}`，永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，现货 {data['n_spot_rows']:,} 行 / "
            f"{data['n_spot_symbols']} 个现货对，metrics {data['n_metrics_rows']:,} 行 / {data['n_metrics_symbols']} 个合约（零新下载，只读本地面板）"
        )
    header = [
        f"# {summary['run_name']} — {summary['stage']}样本外报告", "",
        f"- run_id：`{summary['run_id']}`",
        f"- 数据：{data_line}",
        f"- 面板读取：{_clock(window['panel_start'])} ~ {_clock(window['panel_end'])} UTC；样本外窗口：{_clock(window['oos_start'])} ~ "
        f"{_clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_months']} 次月初币池刷新）。样本外起点之前的数据只作预热",
        f"- 规则：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_perp_one_way']:.3%}（四条腿共用的常规调仓档）/ Carry 现货单边 {summary['cost']['fee_spot_one_way']:.3%}"
        f"（压力测试永续 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}）+ 真实资金费率",
    ]
    if note := research_window_note(summary):
        header.insert(5, f"- 窗口性质：{note.removeprefix('窗口性质：')}")  # 紧跟「面板读取 / 样本外窗口」一行；前缀只在这里加一次
    if summary.get("maker_stress"):
        row = summary["maker_stress"]
        header.append(
            f"- 小资金 Maker 调仓专项档：常规调仓永续 {row['cost_one_way']:.3%} / Carry 现货 {row['fee_spot_one_way']:.3%}，"
            f"紧急平仓永续 {row['fee_taker_one_way']:.3%}（另跑一条完整账本）"
        )
    units, word = summary["units"], ("集成组" if enabled else "规则三腿")
    header.append(
        f"- 重复单元：{len(units)} 个（{' / '.join(units)}），各出一条账本；中位重复单元 `{summary['median_unit']}`（基准档净夏普居中）"
        if enabled else "- 重复单元：不挂 AI 腿，只有规则三腿一条账本（即 T3_ASVOL）"
    )
    if enabled:
        ai_block = summary["ai"]
        header.append(
            "- AI 腿预测："
            + _prediction_source_line(ai_block.get("reused_predictions_from"))
            + f"；{ai_block['model']['label']}，{len(ai_block['ensemble_groups'])} 组不重叠的原始预测等权集成 {ai_block['ensemble_groups']}，"
            f"每组 {next(group['n_predictions'] for group in ai_block['groups']):,} 行样本外预测"
        )
    if zero := summary.get("zero_regression"):
        candidates = [zero.get("max_abs_equity_diff"), zero.get("max_abs_metric_diff")]
        candidates += [item.get("max_abs_equity_diff") for item in (zero.get("local") or {}).values() if item]
        biggest = max((value for value in candidates if value is not None), default=None)
        detail = "" if biggest is None else f"（最大偏差 {biggest:.2e}；核对项见「口径说明」一节）"
        header.append(f"- Q0 零回归自检：通过——不挂 AI 腿的联合账户与 {zero['reference']} 逐小时一致{detail}")
    gate = summary["gate_3"]
    units_line = f"{'全部' if gate['passed_every_unit'] else '并非全部'}重复单元都通过。" if enabled else ""
    header.append(
        f"- Gate 3（基准成本档，{'跨' + word + '中位数' if enabled else '规则三腿'}）：{_passed(gate['passed'])}——净夏普 "
        f"{RENDER['num'](gate['median_sharpe'])}（门槛 ≥ {gate['sharpe_floor']:g}）、日线最大回撤 {RENDER['pct'](gate['median_max_drawdown'])}"
        f"（门槛 ≤ {abs(gate['max_drawdown_floor']):.0%}）；{units_line}" + gate_note(summary, header=True)
    )
    return cr.markdown_report(header, report_sections(summary, params))


__all__ = [
    "CONVENTIONS", "RESEARCH_WINDOW_NOTE", "WINDOW_LABEL", "conventions_section", "gate_note", "report_sections", "research_window_note",
    "stress_section", "summary_markdown",
]
