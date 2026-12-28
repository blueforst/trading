"""【宏观择时 · 报告】运行汇总（``summary.md``）与触发判定（``trigger.md``）的 Markdown；全部由汇总 JSON 插值，不写死任何数字。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MAKER = "maker"
SIGNS = {1.0: "+", -1.0: "−"}


def _num(value: Any, digits: int = 3, signed: bool = False) -> str:
    return "—" if value is None else format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    return "—" if value is None else (format(float(value), f"+.{digits}%") if signed else format(float(value), f".{digits}%"))


def _int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def _table(header: tuple[str, ...] | list[str], rows: list[tuple[str, ...]], *, left: int = 1) -> list[str]:
    """Markdown 表：前 ``left`` 列左对齐，其余右对齐。"""
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _tier_order(tags: list[str]) -> list[str]:
    return sorted(tags, key=lambda tag: (tag == MAKER, float(tag.rstrip("%")) / 100.0 if tag != MAKER else 0.0))


def _level_row(tag: str, block: Mapping[str, Any]) -> tuple[str, ...]:
    metrics, segments, turnover = block["metrics"], block["segments"], block["turnover"]
    early = (segments or {}).get("early_era") or {}
    recent = (segments or {}).get("recent_era") or {}
    return (
        tag, _num(metrics.get("sharpe")), _pct(metrics.get("ann_return"), signed=True), _pct(metrics.get("max_drawdown")), _pct(metrics.get("total_return"), signed=True),
        _num(early.get("sharpe")), _num(recent.get("sharpe")), _num(turnover.get("annual_one_way_turnover"), 2), _int(turnover.get("n_fills")),
    )


def summary_markdown(summary: Mapping[str, Any]) -> str:
    """运行汇总的 Markdown（``summary.md``）。"""
    levels, base_tag = summary["levels"], summary["cost"]["base_tag"]
    base = levels[base_tag]
    strategy = summary["strategy"]
    window = summary["window"]
    rows: list[str] = [f"# 宏观择时 · `{summary['run_id']}` · 模式 `{strategy['mode']}`", ""]
    rows += [
        f"- 窗口：{window['start'][:10]} ~ {window['end'][:10]}（面板 {window['panel_start'][:16].replace('T', ' ')} ~ {window['panel_end'][:16].replace('T', ' ')} UTC；{window['sealed_from'][:10]} 起封存）",
        "- 合成得分：" + "、".join(f"`{item['col']}` ({SIGNS[item['sign']]})" + (f" 经 `{item['transform']}`" if item.get("transform") else "") for item in strategy["indicators"]),
        "- 门槛：" + "、".join(f"`{key}` = {value}" for key, value in strategy["thresholds"].items())
        + (f"；趋势窗口 {strategy['trend_lookbacks_days']} 天、追踪止损 {strategy['trailing_stop_atr_mult']} × ATR（{strategy['atr_days']} 天）" if strategy["mode"] == "hybrid_macro_trend" else ""),
        f"- 定仓：|w| = min({summary['rules']['max_single_weight']:.2f}, {summary['rules']['target_vol_ann']:.2f} / 2 / σ)，σ = 前 {summary['rules']['vol_lookback_hours']} 小时 1H 对数收益年化波动；总杠杆上限 {summary['rules']['max_gross_leverage']:.2f}×、死区 {summary['rules']['rebalance_deadband']:.2f}、缺线 {summary['rules']['stale_hours']}h 强平",
        "",
    ]
    rows += ["## 成本档（相位 00:00 UTC、FRED T−2）", ""]
    rows += _table(
        ("档", "净夏普", "年化", "最大回撤", "累计", "早期夏普", "近期夏普", "年化单边换手", "成交笔数"),
        [_level_row(tag, levels[tag]) for tag in _tier_order(list(levels))],
    )
    rows += ["", "## UTC 相位敏感性（基准档）", ""]
    rows += _table(
        ("相位", "净夏普", "年化", "最大回撤", "累计", "早期夏普", "近期夏普", "年化单边换手", "成交笔数"),
        [(f"{int(phase):02d}:00",) + _level_row(str(phase), block)[1:] for phase, block in sorted(summary["phases"].items(), key=lambda item: int(item[0]))],
    )
    rows += ["", "## FRED 观测滞后敏感性（基准档、相位 00:00）" + ("" if summary.get("has_fred") else "（本场合成得分不含 FRED 指标，两套滞后逐位相同）"), ""]
    rows += _table(
        ("滞后", "净夏普", "年化", "最大回撤", "累计", "早期夏普", "近期夏普", "年化单边换手", "成交笔数"),
        [("T−2（正式）" if lag == "t2" else "T−3",) + _level_row(lag, block)[1:] for lag, block in sorted(summary["fred_lag"].items())],
    )
    signals = summary["signals"]
    rows += [
        "", "## 信号与持仓", "",
        f"- 决策点 {_int(signals['n_decisions'])} 个；参与指标数分布 " + "、".join(f"{key} 个：{_int(value)}" for key, value in sorted(signals["n_active_hist"].items()))
        + "；合成得分分位 " + "、".join(f"{key} = {_num(value)}" for key, value in signals["score_quantiles"].items()),
        f"- BTC 状态（决策点）：多 {_int(signals['state_days_btc']['long'])} / 空 {_int(signals['state_days_btc']['short'])} / 空仓 {_int(signals['state_days_btc']['flat'])}",
        f"- 持仓小时占比 {_pct(base['exposure']['held_share'])}，持仓时平均总敞口 {_pct(base['exposure']['mean_gross_when_held'])}，最长连续空仓 {_int(base['exposure']['longest_flat_hours'])} 小时、最长连续持仓 {_int(base['exposure']['longest_held_hours'])} 小时",
        f"- 成交：开仓 {_int(base['turnover']['n_open_fills'])} / 反手 {_int(base['turnover']['n_reverse_fills'])} / 平仓 {_int(base['turnover']['n_exit_fills'])} / 止损 {_int(base['turnover']['n_stop_fills'])} / 调仓 {_int(base['turnover']['n_resize_fills'])}；缺线顺延 {_int(base['counts']['n_deferred'])}、缺线强平 {_int(base['counts']['n_stale_closes'])}"
        + (f"；Maker 档成交 {(_int(levels[MAKER]['turnover']['n_fills']))} 笔里按 Maker 费成交 {_int(levels[MAKER]['counts']['n_maker_fills'])} 笔" if MAKER in levels else ""),
        f"- 损益拆解（基准档，初始净值 1.0）：价格 {_num(base['pnl']['sum_price_pnl'], 4, True)}、资金费 {_num(base['pnl']['sum_funding'], 4, True)}、手续费 {_num(base['pnl']['sum_fees'], 4)}、期末浮动 {_num(base['pnl']['unrealized_end'], 4, True)}、净 {_num(base['pnl']['net'], 4, True)}；账务恒等式误差最大 {_format_exp(summary['identity_error_max'])}",
        f"- 决策时点目标总敞口最大 {_num(base['max_target_leverage'])}、盯市总敞口最大 {_num(base['max_mtm_leverage'])}",
        "",
    ]
    rows += ["## 分年度净值倍数（基准档）", ""]
    rows += _table(("年", "天数", "净值倍数"), [(str(item["year"]), str(item["n_days"]), _num(item["nav"])) for item in base["yearly"]])
    rows.append("")
    return "\n".join(rows)


def _format_exp(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1e}"


def _mark(ok: bool | None) -> str:
    return "✓" if ok else "✗"


def trigger_markdown(trigger: Mapping[str, Any]) -> str:
    """触发判定的 Markdown（``trigger.md``）。"""
    gate = trigger["gate"]
    rows: list[str] = [
        f"# `K_MACRO29` 触发判定 · {trigger['stage']}", "",
        f"- 判定：{'过线' if trigger['passed_any'] else '不过线'}；`Macro_best` = " + (f"`{trigger['macro_best']}`" if trigger.get("macro_best") else "无"),
        f"- 门槛：5 年 {trigger['base_tag']} 净夏普 ≥ {gate['min_sharpe_008_5y']}；近期段 ≥ {gate['min_sharpe_008_recent']}；5 年日线最大回撤 ≤ {gate['max_drawdown_5y']:.0%} 且 "
        f"{trigger['stress_tag']} 档 ≥ {gate['min_sharpe_015_5y']}；年化单边换手 ≤ {gate['max_ann_turnover']}×；对 `REGIME_D`（三组配对中位数）与 `p26_t3_5y` 的 |ρ| 均 ≤ {gate['max_abs_corr_vs_regime_d']}",
        "",
    ]
    table: list[tuple[str, ...]] = []
    for run_id, verdict in trigger["runs"].items():
        checks = verdict["checks"]
        table.append(
            (
                f"`{run_id}`",
                f"{_mark(checks['1_sharpe_008_5y']['passed'])} {_num(checks['1_sharpe_008_5y']['value'])}",
                f"{_mark(checks['2_sharpe_008_recent']['passed'])} {_num(checks['2_sharpe_008_recent']['value'])}",
                f"{_mark(checks['3a_max_drawdown_5y']['passed'])} {_pct(checks['3a_max_drawdown_5y']['value'])} / {_mark(checks['3b_sharpe_015_5y']['passed'])} {_num(checks['3b_sharpe_015_5y']['value'])}",
                f"{_mark(checks['4_ann_turnover']['passed'])} {_num(checks['4_ann_turnover']['value'], 1)}×",
                f"{_mark(checks['5a_abs_corr_regime_d']['passed'])} {_num(checks['5a_abs_corr_regime_d']['value'])} / {_mark(checks['5b_abs_corr_t3_5y']['passed'])} {_num(checks['5b_abs_corr_t3_5y']['value'])}",
                f"{verdict['n_passed']} / 5",
                "过线" if verdict["passed"] else "不过线",
            )
        )
    rows += _table(
        ("运行", "① 5 年夏普", "② 近期夏普", "③ 回撤 / 0.15% 夏普", "④ 换手", "⑤ \\|ρ\\| REGIME_D / T3", "通过", "判定"), table, left=1,
    )
    refs = trigger.get("references") or {}
    t3 = refs.get("t3_5y")
    rows += [
        "",
        f"- 参照：`REGIME_D` = `{refs['regime_d']['path']}`（SHA-256 `{refs['regime_d']['sha256'][:16]}…`）；`p26_t3_5y` = "
        + (f"`{t3['path']}` 列 `{t3['column']}`（重算夏普 {_num(t3.get('sharpe_recomputed'))}，入库 {_num(t3.get('sharpe_registered'))}）" if t3 else "缺证（日净值文件不在）"),
        f"- 规则：{trigger['rule']}",
        "",
    ]
    return "\n".join(rows)


__all__ = ["summary_markdown", "trigger_markdown"]
