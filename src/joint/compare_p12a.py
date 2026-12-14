"""【联合统一账户层 · 阶段十二-A · 横向对比】（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1.4 / 2.3 节；任务书 docs/TASK_BRIEF_PHASE12A.md；
入口 scripts/compare_phase12a.py）

只读已入库的运行汇总与本地明细，不重跑、不重训、不调参，生成 ``reports/joint/phase12a_quad_and_tcn/comparison.md`` /
``comparison.json``：

* 任务一（四支柱统一账户）：``Q0``（零回归自检）/ ``Q1``（AI 0.60×）/ ``Q2``（AI 1.00×）对 ``T3_ASVOL`` 的同台对照（5 档成本、
  跨集成组中位数与区间）、Gate 3、``Q1 − T3_ASVOL`` / ``Q2 − T3_ASVOL`` 在 0.08% 与 0.10% 档的 10 天循环区块配对重采样
  （B = 1000、种子 42、90% 置信区间）、双冲击联合压力重放、四腿逐年损益拆解、账户保证金率 / 永续名义杠杆 / ``2.2×`` 触限计数；
* 任务二（TCN 零重训复活）：``N2_F`` / ``N2_ZF`` 对 ``R_N2`` 与 ``A3`` 的 7 项 AI 有效基线、6 相位、配对重采样、只读附录
  （「删日重算」与「完整重放」分表），以及它们与 ``A3`` 及 ``T3_ASVOL`` 的日收益相关系数矩阵。

``T3_ASVOL`` 的入库汇总里没有日收益序列：各档一律取 ``Q0`` 入库汇总里的规则账本日收益（``Q0`` 的零回归自检保证它与
``T3_ASVOL`` 逐小时逐位一致），读入时再与 ``T3_ASVOL`` 自己的入库指标、本地逐日净值 ``outputs/<run_id>/daily_nav.csv`` 各核对一次。
缺任何一场的入库汇总、或与登记对不上时直接报错。
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import REPO_ROOT, UTC
from ..indep_ai import backtester as bt
from ..indep_ai import compare_p9 as cp
from ..indep_ai import report as ar
from . import quad_pipeline as qd
from . import report as qr

OUT_DIR = "reports/joint/phase12a_quad_and_tcn"
JOINT_DIR = "reports/joint"
QUAD_RUNS: tuple[tuple[str, str], ...] = (("Q0", "p12a_quad_q0_rule_only"), ("Q1", "p12a_quad_q1_ai06"), ("Q2", "p12a_quad_q2_ai10"))
AI_RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)：TCN 零重训复活的两场与两场参照
    ("R_N2", "p10_ai_r_n2_tcn100k"), ("N2_F", "p12a_ai_n2_fund"), ("N2_ZF", "p12a_ai_n2_zscore_fund"), ("A3", "p11_ai_a3_rb2_ens_fund"),
)
T3_CODE, T3_RUN = "T3_ASVOL", "p9_ctrl_t3_acct_svol"
QUAD_LABELS: dict[str, str] = {"Q0": "Q0（零回归自检，不挂 AI 腿）", "Q1": "Q1（AI 0.60×）", "Q2": "Q2（AI 1.00×）"}
AI_LABELS: dict[str, str] = {
    "R_N2": "R_N2（残差标签 TCN，阶段十原口径）", "N2_F": "N2_F（R_N2 + 资金费过滤）",
    "N2_ZF": "N2_ZF（R_N2 + 横截面 Z 分数 + 资金费过滤）", "A3": "A3（R_B2 预测集成 × 资金费过滤）",
}
AI_CODES: tuple[str, ...] = tuple(code for code, _ in AI_RUNS)
QUAD_PAIRS: tuple[tuple[str, str, str], ...] = (("Q1 − T3_ASVOL", "Q1", "Q0"), ("Q2 − T3_ASVOL", "Q2", "Q0"))
AI_PAIRS: tuple[tuple[str, str, str], ...] = (("N2_F − R_N2", "N2_F", "R_N2"), ("N2_ZF − N2_F", "N2_ZF", "N2_F"), ("N2_ZF − R_N2", "N2_ZF", "R_N2"))
PAIR_TAGS: tuple[tuple[str, str], ...] = (("base", cp.BASE_TAG), ("stress", cp.STRESS_TAG))  # (数据里的键, 成本档)
METRICS: tuple[tuple[str, str, str], ...] = (
    ("sharpe", "净夏普", "num"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("max_drawdown", "日线最大回撤", "pct"),
    ("max_drawdown_hourly", "小时最大回撤", "pct"), ("calmar", "Calmar", "num"), ("total_return", "净收益", "pct"),
)
LEG_ROWS: tuple[tuple[str, str], ...] = (
    ("cta_pnl", "CTA 累计净损益"), ("carry_pnl", "Carry 累计净损益"), ("oi_pnl", "OI_Rev 累计净损益"), ("ai_pnl", "AI 腿累计净损益"),
    ("total_pnl", "账户累计净损益"),
)
DETAIL_ROWS: tuple[tuple[str, str], ...] = (  # 各腿的恒等式：净损益 = 价格损益 + 资金费净收支 − 手续费 + 期末浮动
    ("cta_sum_realized_pnl", "CTA：价格损益"), ("cta_sum_funding_pnl", "CTA：资金费净收支"), ("cta_sum_fees", "CTA：手续费（支出为正）"),
    ("cta_unrealized_end", "CTA：期末浮动"),
    ("carry_sum_basis_pnl", "Carry：价差（基差）损益"), ("carry_sum_funding_pnl", "Carry：资金费净收支"),
    ("carry_sum_fees_spot", "Carry：现货腿手续费（支出为正）"), ("carry_sum_fees_perp", "Carry：永续腿手续费（支出为正）"),
    ("carry_unrealized_end", "Carry：期末浮动（含现货腿）"),
    ("oi_sum_realized_pnl", "OI_Rev：价格损益"), ("oi_sum_funding_pnl", "OI_Rev：资金费净收支"), ("oi_sum_fees", "OI_Rev：手续费（支出为正）"),
    ("oi_unrealized_end", "OI_Rev：期末浮动"),
    ("ai_sum_realized_pnl", "AI 腿：价格损益"), ("ai_sum_funding_pnl", "AI 腿：资金费净收支"), ("ai_sum_fees", "AI 腿：手续费（支出为正）"),
    ("ai_unrealized_end", "AI 腿：期末浮动"),
    ("funding_net_total", "账户：资金费净收支合计"), ("fees_total", "账户：手续费合计（支出为正）"),
)
ACCOUNT_ROWS: tuple[tuple[str, str, str], ...] = (  # (键, 文字, 渲染)
    ("min_margin_ratio", "全程最低期货保证金率", "pct"),
    ("margin_guard_hours", "期货保证金率低于 {floor:.0%} 的小时数", "int"), ("n_halvings", "Carry 配对减半次数", "int"),
    ("max_perp_gross_leverage", "全账户永续名义杠杆最高（/ 总权益）", "num"),
    ("max_perp_gross_over_futures_equity", "盘后永续名义 / 期货保证金权益 最高", "num"),
    ("hours_perp_gross_above_cap", "盘后永续名义超过 {cap:g}× 期货保证金权益的小时数", "int"),
    ("n_cap_decisions", "AI 腿当次新开 / 加仓被 {cap:g}× 上限缩减的决策点数", "int"),
    ("cap_scaled_notional", "被 {cap:g}× 上限缩减掉的 AI 名义合计（初始权益 = 1）", "num4"),
    ("max_ai_gross_leverage", "AI 腿名义杠杆最高（/ 总权益）", "num"), ("avg_ai_gross_leverage", "AI 腿名义杠杆平均（/ 总权益）", "num"),
    ("max_cta_gross_leverage", "CTA 名义杠杆最高（/ 总权益）", "num"), ("max_oi_gross_leverage", "OI_Rev 名义杠杆最高（/ 总权益）", "num"),
    ("max_spot_utilization", "现货占用率最高", "pct"),
    ("max_balance_sheet_error", "逐小时资产负债表恒等式最大误差", "sci"), ("max_attribution_error", "逐小时归因恒等式最大误差", "sci"),
)
STRESS_ROWS: tuple[tuple[str, str, str], ...] = (
    ("sharpe", "净夏普", "num"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("max_drawdown", "日线最大回撤", "pct"),
    ("max_drawdown_hourly", "小时最大回撤", "pct"), ("cta_pnl", "CTA 累计净损益", "pct"), ("carry_pnl", "Carry 累计净损益", "pct"),
    ("oi_pnl", "OI_Rev 累计净损益", "pct"), ("ai_pnl", "AI 腿累计净损益", "pct"), ("total_pnl", "账户累计净损益", "pct"),
)
FILTER_COUNT_KEYS: tuple[str, ...] = ("n_blocked_open", "n_degraded_reverse", "affected_notional")
AI_ACCOUNT_KEYS: frozenset[str] = frozenset({"max_ai_gross_leverage", "avg_ai_gross_leverage", "n_cap_decisions", "cap_scaled_notional"})
PNL_KEYS: tuple[str, ...] = ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")  # 独立 AI 线基准档的逐重复损益拆解
DUPLICATE_RHO, RELATED_RHO = 0.70, 0.30  # 相关系数的描述性分档阈值（工程侧口径，请研发团队确认）：≥ 0.70 高度同向；< 0.30 相关较低
CORRELATION_LABELS: tuple[tuple[float, str], ...] = (
    (DUPLICATE_RHO, "高度同向（接近重复品）"), (RELATED_RHO, "中度同向"), (-RELATED_RHO, "相关较低"), (-math.inf, "反向"),  # 按日收益相关系数分档
)
DASH = "-"


_NEGATIVE_ZERO = re.compile(r"(?<![\d.\-])-0(?:\.0+)?(?![\d.])")  # 「-0.00」「-0.00%」：数值上是极小负数，展示时写成 0.00（JSON 里仍记原值）


def _clean(text: str) -> str:
    return _NEGATIVE_ZERO.sub("0", text)


def _render(kind: str, value: Any) -> str:
    """按单场报告的同一口径渲染一格；``sci`` 用于恒等式误差（科学计数）。"""
    if kind != "sci":
        return _clean(qr.RENDER[kind](value))
    return DASH if value is None or not math.isfinite(float(value)) else _clean(f"{float(value):.1e}")


def _spread(stats: dict[str, Any] | None, kind: str) -> str:
    """``{median, min, max}`` → ``中位 [最小, 最大]``（与各分支报告同一写法；区间退化为一点时只写中位数）。"""
    if not stats or stats.get("median") is None:
        return DASH
    mid, low, high = (_render(kind, stats[key]) for key in ("median", "min", "max"))
    return mid if low == high else f"{mid} [{low}, {high}]"


# ======================================================================================
# 读取
# ======================================================================================
def _series(block: dict[str, Any], sharpe: Any, label: str) -> tuple[list[str], list[float]]:
    """一个重复单元在某档成本上的日收益（入库的日收益必须复现入库净夏普，对不上就不能用于重采样与相关性）。"""
    returns = np.asarray(block["daily"]["returns"], dtype=float)
    if abs(bt.sharpe_of(returns) - float(sharpe)) > 1e-9:
        raise ValueError(f"{label} 的日收益序列与入库净夏普对不上，不能用于重采样与相关性")
    return [str(day) for day in block["daily"]["dates"]], [float(value) for value in returns]


def load_quad_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场联合层运行的入库汇总：中位重复单元的完整四支柱小节原样保留，``groups`` 是各重复单元的紧凑摘要（不含日收益），
    ``daily`` 是各成本档上逐重复单元的日收益。"""
    summary = cp._read_summary(root / JOINT_DIR / run_id / "summary.json")
    if summary["run_id"] != run_id or summary.get("stage") != qd.STAGE:
        raise ValueError(
            f"{(root / JOINT_DIR / run_id).as_posix()} 的汇总不是阶段十二-A 联合层的 {run_id}"
            f"（run_id {summary['run_id']!r}，阶段 {summary.get('stage')!r}）"
        )
    account = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]["carry"]["account"]
    units, groups, daily = [str(unit) for unit in summary["units"]], {}, {}
    for unit in units:
        groups[unit] = {}
        for tag, block in summary["groups"][unit]["levels"].items():
            daily.setdefault(str(tag), {})[unit] = _series(block, block["metrics"]["sharpe"], f"{run_id} 重复 {unit} 的 {tag} 档")
            groups[unit][str(tag)] = {key: value for key, value in block.items() if key != "daily"}
    return {
        "code": code, "run_id": run_id, "enabled": summary["ai"] is not None, "units": units, "median_unit": str(summary["median_unit"]),
        "window": dict(summary["window"]), "cost": dict(summary["cost"]), "base_tag": qd.tier_tag(float(summary["cost"]["fee_perp_one_way"])),
        "config_line": summary["config_line"], "metrics": dict(summary["metrics"]), "pillars": dict(summary["pillars"]),
        "cap": float(account["max_futures_leverage"]), "margin_floor": float(account["margin_ratio_floor"]),
        "account": dict(summary["account"]), "yearly": summary["yearly"], "risks": summary.get("risks"), "ai": summary.get("ai"),
        "ai_leg": summary.get("ai_leg"), "gate_3": summary.get("gate_3"), "zero_regression": summary.get("zero_regression"),
        "stress_replays": summary.get("stress_replays"), "aggregate": summary["aggregate"], "groups": groups, "daily": daily,
        "elapsed_sec": summary.get("elapsed_sec"),
    }


def load_t3(root: Path, rule: dict[str, Any]) -> dict[str, Any]:
    """``T3_ASVOL`` 的入库汇总（指标、三腿拆解、账户统计、逐年表），读入时与 ``Q0`` 的规则账本做两道核对：各档入库指标一致；
    本地逐日净值 ``outputs/<run_id>/daily_nav.csv``（基准档）逐日一致。本地文件不在时第二道记 None（第一道照做）。"""
    summary = cp._read_summary(root / cp.RULE_DIR / T3_RUN / "summary.json")
    if summary["run_id"] != T3_RUN:
        raise ValueError(f"reports/portfolio/{T3_RUN} 的汇总 run_id 是 {summary['run_id']!r}，登记不符")
    tiers = {qd.tier_tag(row["cost_one_way"]) if row.get("tag") != "maker" else bt.MAKER: row for row in summary["stress"]}
    if summary.get("maker_stress"):
        tiers[bt.MAKER] = summary["maker_stress"]
    ours = rule["groups"][qd.RULE_ONLY]
    if set(tiers) != set(ours):
        raise ValueError(f"Q0 与 T3_ASVOL 的成本档不一致，不能同台对比：{sorted(ours)} vs {sorted(tiers)}")
    for tag, row in tiers.items():  # Q0 的零回归自检保证逐小时逐位一致：这里的入库指标必须对得上（容差与零回归自检同一常数）
        for key in ("sharpe", "total_return", "max_drawdown"):
            if abs(float(ours[tag]["metrics"][key]) - float(row[key])) > qd.a0.BASELINE_TOL:
                raise ValueError(
                    f"Q0 的 {tag} 档 {key}（{ours[tag]['metrics'][key]!r}）与 T3_ASVOL 的入库汇总（{row[key]!r}）对不上，零回归自检与入库产物不一致"
                )
    check: dict[str, Any] = {"tiers_matched": sorted(tiers), "local_daily_nav": None}
    local = cp._daily_nav(root / cp.DETAILS_DIR / T3_RUN / "daily_nav.csv", summary)
    if local is not None:
        dates, returns = rule["daily"][cp.BASE_TAG][qd.RULE_ONLY]
        gap = float(np.max(np.abs(cp._daily_returns(local["nav"]) - np.asarray(returns)))) if local["dates"] == dates else None
        if gap is None or gap > 1e-12:
            raise ValueError(f"Q0 的规则账本日收益与 T3_ASVOL 的本地逐日净值 outputs/{T3_RUN}/daily_nav.csv 对不上（最大偏差 {gap!r}）")
        check["local_daily_nav"] = {"file": f"{cp.DETAILS_DIR}/{T3_RUN}/daily_nav.csv", "n_days": len(dates), "max_abs_diff": gap}
    return {
        "run_id": T3_RUN, "window": dict(summary["window"]), "metrics": dict(summary["metrics"]), "pillars": dict(summary["pillars"]),
        "account": dict(summary["account"]), "yearly": summary["yearly"], "gates": dict(summary["gates"]), "acceptance": dict(summary["acceptance"]),
        "tiers": {tag: {key: row[key] for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "total_return")} for tag, row in tiers.items()},
        "check": check,
    }


def load_ai_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场独立 AI 线运行的入库汇总（:func:`cp.load_p10_run` 的全部内容），外加只读附录的完整重放、资金费过滤的登记与逐重复触发
    计数、逐重复 RankIC。"""
    summary = cp._read_summary(root / cp.AI_DIR / run_id / "summary.json")
    if summary["run_id"] != run_id:
        raise ValueError(f"reports/indep_ai/{run_id} 的汇总 run_id 是 {summary['run_id']!r}，登记不符")
    model = cp.load_p10_run(code, run_id, root)
    runs, base = summary["runs"], model["base_tag"]
    model.update(
        appendix=summary.get("flat_window_replay"), funding_filter=summary.get("funding_filter"), ensemble=summary.get("ensemble"),
        rank_ic_seeds={seed: runs[seed]["diagnostics"]["global"]["rank_ic"]["mean_rank_ic"] for seed in model["seeds"]},
        rank_ic=cp._seed_stats(runs[seed]["diagnostics"]["global"]["rank_ic"]["mean_rank_ic"] for seed in model["seeds"]),
        seed_pnl={seed: {key: runs[seed]["levels"][base]["pnl"].get(key) for key in PNL_KEYS} for seed in model["seeds"]},
        seed_turnover={seed: runs[seed]["levels"][base]["turnover"].get("monthly_one_way_turnover") for seed in model["seeds"]},
        filter_counts={
            seed: {key: (runs[seed]["levels"][base].get("funding_filter") or {}).get(key) for key in FILTER_COUNT_KEYS} for seed in model["seeds"]
        },
    )
    return model


# ======================================================================================
# 登记核对与只读分析
# ======================================================================================
EXPECTED_SWITCHES: dict[str, tuple[bool, str, str | None]] = {  # 代号 → (资金费过滤是否打开, 映射模式, 零重训复用的预测来源 run_id；None = 自己训练)
    "R_N2": (False, "cs_demean", None), "N2_F": (True, "cs_demean", "p10_ai_r_n2_tcn100k"),
    "N2_ZF": (True, "cs_zscore", "p10_ai_r_n2_tcn100k"), "A3": (True, "cs_demean", "p10_ai_r_b2_lgbm + p11_ai_rb2_seeds_ext"),
}
MAPPING_KEYS: tuple[str, ...] = (  # 除 signal_mode 之外、R_N2 / N2_F / N2_ZF / A3 必须完全一致的映射键
    "decision_hours", "weight_state_mode", "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days",
    "portfolio_vol_min_days", "portfolio_vol_scale_min", "portfolio_vol_scale_max",
)
AI_FUNDING_CAP = 0.0008  # A3 与 N2_F / N2_ZF 共用的资金费过滤阈值；Q1 / Q2 的 AI 腿沿用 A3，同样必须是这个值


def check_runs(quads: dict[str, dict[str, Any]], models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """登记核对（对不上就报错，不做同台对比）：Q0 不挂 AI 腿、Q1 / Q2 挂 AI 腿；Q1 / Q2 的集成组与 ``A3`` 的集成组同一组种子，AI 腿沿用
    A3 的映射与资金费过滤；``N2_F`` / ``N2_ZF`` 必须零重训复用 ``R_N2`` 的预测，只差资金费过滤与横截面 Z 分数两个开关，映射的其余键
    与 ``R_N2`` / ``A3`` 一致；基准成本档一致。"""
    if quads["Q0"]["enabled"] or not all(quads[code]["enabled"] for code in ("Q1", "Q2")):
        raise ValueError("登记不符：Q0 不挂 AI 腿，Q1 / Q2 挂 AI 腿")
    if quads["Q1"]["units"] != quads["Q2"]["units"] or set(quads["Q1"]["units"]) != set(models["A3"]["seeds"]):
        raise ValueError(f"Q1 / Q2 的集成组 {quads['Q1']['units']} 与 A3 的重复组 {models['A3']['seeds']} 不一致，不能按组配对")
    locked = [(str(group["id"]), [int(seed) for seed in group["seeds"]]) for group in models["A3"]["ensemble"]["groups"]]

    def groups(code: str) -> list[tuple[str, list[int]]]:
        return [(str(group["id"]), [int(seed) for seed in group["seeds"]]) for group in quads[code]["ai"]["groups"]]

    for code in ("Q1", "Q2"):
        trading = quads[code]["ai"]["trading"]
        if groups(code) != locked:
            raise ValueError(f"{code} 的 AI 集成组 {groups(code)} 与 A3 的集成组 {locked} 不一致，不是同一组预测")
        if trading.get("signal_mode") != "cs_demean" or trading.get("funding_filter_24h_cap") != AI_FUNDING_CAP:
            raise ValueError(f"{code} 的 AI 腿没有沿用 A3 的映射（signal_mode {trading.get('signal_mode')!r}）与资金费过滤（{trading.get('funding_filter_24h_cap')!r}）")
    tags = {run["base_tag"] for run in (*quads.values(), *models.values())}
    if tags != {cp.BASE_TAG}:
        raise ValueError(f"各场的基准成本档不一致，不能同台对比：{sorted(tags)}")
    caps = {(run["cap"], run["margin_floor"]) for run in quads.values()}
    if len(caps) != 1:
        raise ValueError(f"Q0 / Q1 / Q2 的账户级永续名义上限或保证金警戒线不一致，不能同台对比：{sorted(caps)}")
    cap, floor = caps.pop()
    out: dict[str, Any] = {
        "quad_groups": locked, "quad_ai_budget": {code: dict(quads[code]["ai"]["budget"]) for code in ("Q1", "Q2")},
        "account": {"max_futures_leverage": cap, "margin_ratio_floor": floor}, "ai": {},
    }
    reference = {key: models["A3"]["mapping"].get(key) for key in MAPPING_KEYS}
    for code, (filtered, mode, reused) in EXPECTED_SWITCHES.items():
        model = models[code]
        mapping = model["mapping"] or {}
        cap = None if model["funding_filter"] is None else float(model["funding_filter"]["cap"])
        source = None if model["reused_predictions_from"] is None else str(model["reused_predictions_from"]["run_id"])
        rest = {key: mapping.get(key) for key in MAPPING_KEYS}
        if (cap is not None) != filtered or mapping.get("signal_mode") != mode or source != reused:
            raise ValueError(
                f"{code} 的开关登记不符：资金费过滤 {cap!r}（应为{'打开' if filtered else '关闭'}），映射模式 {mapping.get('signal_mode')!r}"
                f"（应为 {mode}），预测来源 {source!r}（应为 {reused}）"
            )
        if rest != reference:
            raise ValueError(f"{code} 的映射与 A3 不一致（除 signal_mode 之外只允许完全相同）：{rest} vs {reference}")
        out["ai"][code] = {"funding_filter_cap": cap, "signal_mode": mode, "reused_from": source, "mapping": rest}
    return out


def _paired(
    left: dict[str, float], right: dict[str, float], left_series: dict[str, tuple[list[str], list[float]]],
    right_series: dict[str, tuple[list[str], list[float]]],
) -> dict[str, Any]:
    """两条策略各若干重复单元的配对区块重采样（口径与阶段十 / 十一相同：10 天循环区块、B = 1000、种子 42、90% 区间；点估计 = 左侧
    跨重复中位净夏普 − 右侧）。``improved`` / ``worsened``：点估计为正 / 为负，且区间不含 0。"""
    boot = cp.paired_block_bootstrap(left_series, right_series)
    first, second = float(np.median(list(left.values()))), float(np.median(list(right.values())))
    if abs((first - second) - boot["point"]) > 1e-9:
        raise ValueError("入库净夏普与入库日收益序列对不上，不能做配对重采样")
    return {
        "sharpe_left": left, "sharpe_right": right, "median_sharpe_left": first, "median_sharpe_right": second, "gain": first - second,
        "bootstrap": boot, "n_left_better": sum(1 for value in left.values() if value > second), "n_left": len(left),
        "improved": boot["point"] > 0.0 and boot["excludes_zero"], "worsened": boot["point"] < 0.0 and boot["excludes_zero"],
    }


def quad_pairs(quads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``Q1 − T3_ASVOL`` / ``Q2 − T3_ASVOL``：``T3_ASVOL`` 的日收益取 ``Q0`` 的规则账本（零回归自检保证与 ``T3_ASVOL`` 逐小时逐位一致）。"""
    out: dict[str, Any] = {}
    for name, left, right in QUAD_PAIRS:
        first, second = quads[left], quads[right]
        item: dict[str, Any] = {"left": left, "right": T3_CODE, "right_source": f"{second['run_id']} 的规则账本"}
        for label, tag in PAIR_TAGS:
            item[label] = _paired(
                {unit: float(first["groups"][unit][tag]["metrics"]["sharpe"]) for unit in first["units"]},
                {unit: float(second["groups"][unit][tag]["metrics"]["sharpe"]) for unit in second["units"]},
                first["daily"][tag], second["daily"][tag],
            )
            item[label]["tag"] = tag
        out[name] = item
    return out


def ai_pairs(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``N2_F − R_N2`` / ``N2_ZF − N2_F`` / ``N2_ZF − R_N2``（同号种子、同一份预测，差别只在交易映射与资金费过滤）。"""
    out: dict[str, Any] = {}
    for name, left, right in AI_PAIRS:
        first, second = models[left], models[right]
        item: dict[str, Any] = {"left": left, "right": right}
        for label, tag in PAIR_TAGS:
            item[label] = _paired(
                {seed: float(first["seed_levels"][seed][tag]["sharpe"]) for seed in first["seeds"]},
                {seed: float(second["seed_levels"][seed][tag]["sharpe"]) for seed in second["seeds"]},
                first["series"][tag], second["series"][tag],
            )
            item[label]["tag"] = tag
        out[name] = item
    return out


def leg_block(quads: dict[str, dict[str, Any]], models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """四腿归因（基准档）：``T3_ASVOL``（经 ``Q0``）/ ``Q1`` / ``Q2`` 的累计净损益与逐腿拆解，``Q1`` / ``Q2`` 给跨集成组的中位数与区间；另把
    账户内 AI 腿的净损益与单独跑 ``A3`` 的净损益按集成组配对（同一组预测、同一套映射规则，Q2 的风险预算也与 ``A3`` 相同，差别只来自
    统一账户：定仓基数、``2.2×`` 上限、规则腿对开仓额度的占用；``Q1`` 的 AI 预算是 ``A3`` 的 0.60×，其差额里含预算缩减）。"""
    base, keys = cp.BASE_TAG, [key for key, _ in (*LEG_ROWS, *DETAIL_ROWS)]
    out: dict[str, Any] = {"tag": base, "runs": {}, "ai_leg": {}}
    for code in ("Q0", "Q1", "Q2"):
        blocks = [quads[code]["groups"][unit][base]["pillars"] for unit in quads[code]["units"]]
        out["runs"][code] = {key: cp._seed_stats(block.get(key) for block in blocks) for key in keys}
    reference = models["A3"]
    for code in ("Q1", "Q2"):
        inside = {unit: float(quads[code]["groups"][unit][base]["pillars"]["ai_pnl"]) for unit in quads[code]["units"]}
        alone = {unit: float(reference["seed_net"][unit]) for unit in quads[code]["units"]}
        gap = {unit: inside[unit] - alone[unit] for unit in inside}
        out["ai_leg"][code] = {
            "inside": inside, "standalone": alone, "difference": gap,
            "stats": {name: cp._seed_stats(values.values()) for name, values in (("inside", inside), ("standalone", alone), ("difference", gap))},
        }
    return out


def account_block(quads: dict[str, dict[str, Any]], t3: dict[str, Any]) -> dict[str, Any]:
    """账户统计（基准档）：保证金率、保证金警戒、永续名义杠杆、账户级上限触限计数与恒等式误差。``T3_ASVOL`` 的入库汇总早于
    「盘后名义 / 期货保证金权益」两项统计量：``Q0`` 与它逐小时逐位一致，缺的键用 ``Q0`` 的值补上（AI 腿专属的键除外，记 None）。"""
    keys = [key for key, _, _ in ACCOUNT_ROWS]
    out: dict[str, Any] = {"tag": cp.BASE_TAG, "runs": {T3_CODE: {key: t3["account"].get(key) for key in keys}}}
    for code in ("Q0", "Q1", "Q2"):
        blocks = [quads[code]["groups"][unit][cp.BASE_TAG]["account"] for unit in quads[code]["units"]]
        out["runs"][code] = {key: cp._seed_stats(block.get(key) for block in blocks) for key in keys}
    for key in keys:
        if out["runs"][T3_CODE][key] is None and key not in AI_ACCOUNT_KEYS and out["runs"]["Q0"][key]["median"] is not None:
            out["runs"][T3_CODE][key] = out["runs"]["Q0"][key]["median"]
            out.setdefault("filled_from_q0", []).append(key)
    return out


def stress_block(quads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """双冲击联合压力重放（基准档、完整重放）：正式账本与三个场景的净夏普 / 回撤 / 四腿累计净损益，跨集成组的中位数与区间。三个场景由
    运行时的只读诊断命令行触发，缺任何一个都不进入对比。"""
    base, out = cp.BASE_TAG, {}
    for code in ("Q1", "Q2"):
        run, replays = quads[code], quads[code]["stress_replays"]
        if not replays or replays.get("cost_tag") != base or any(replays["scenarios"].get(name) is None for name in ("ai_flat", "oi_top2", "both")):
            raise ValueError(f"{code} 的双冲击压力重放缺失、不在基准档或场景不全（命令行没有给出 AI 强制空仓窗口，或没有可屏蔽的 OI 事件）")
        cells: dict[str, dict[str, Any]] = {
            FORMAL: {
                **{key: run["aggregate"]["levels"][base].get(key) for key, _, _ in METRICS},
                **{key: run["aggregate"]["pillars"][base].get(key) for key, _ in LEG_ROWS},
            }
        }
        counts: dict[str, Any] = {}
        for name, scenario in replays["scenarios"].items():
            cells[scenario["label"]] = {
                **{key: scenario["metrics"].get(key) for key, _, _ in METRICS}, **{key: scenario["pillars"].get(key) for key, _ in LEG_ROWS}
            }
            counts[name] = {
                "label": scenario["label"],
                "units": {
                    unit: {key: item[key] for key in ("n_signals_blocked", "n_ai_opened_inside", "n_ai_hours_holding_inside")}
                    for unit, item in scenario["units"].items()
                },
            }
        out[code] = {
            "rows": {label: {key: block.get(key) for key, _, _ in STRESS_ROWS} for label, block in cells.items()},
            "windows": {"ai_flat": replays.get("ai_flat_windows"), "oi": replays.get("oi_windows"), "oi_source": replays.get("oi_window_source")},
            "counts": counts,
        }
    return out


def yearly_block(quads: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """逐年净值倍数（``Q0`` 即 ``T3_ASVOL``、``Q1``、``Q2`` 的中位集成组）与 ``Q1`` / ``Q2`` 中位集成组的四腿贡献。"""
    rows = quads["Q0"]["yearly"]
    shape = [(row["period"], row["n_days"]) for row in rows]
    for code in ("Q1", "Q2"):
        if [(row["period"], row["n_days"]) for row in quads[code]["yearly"]] != shape:
            raise ValueError(f"{code} 的逐年区间与 Q0 不一致，不能同台对比")
    return [
        {
            "period": row["period"], "n_days": row["n_days"], "nav": {code: quads[code]["yearly"][i]["nav"] for code in ("Q0", "Q1", "Q2")},
            "contribution": {
                code: {leg: quads[code]["yearly"][i][f"{leg}_contribution"] for leg, _ in qr.PILLAR_NAMES} for code in ("Q1", "Q2")
            },
        }
        for i, row in enumerate(rows)
    ]


def correlation_block(models: dict[str, dict[str, Any]], rule_series: tuple[list[str], list[float]]) -> dict[str, Any]:
    """``R_N2`` / ``N2_F`` / ``N2_ZF`` / ``A3`` 与 ``T3_ASVOL`` 的日收益相关系数（基准档）。矩阵用各场的中位重复；另对每一对给出全部
    重复两两组合的区间，免得只看中位重复漏掉离散度。"""
    names = (*AI_CODES, T3_CODE)
    members: dict[str, dict[str, tuple[list[str], list[float]]]] = {code: models[code]["daily"] for code in AI_CODES}
    members[T3_CODE] = {qd.RULE_ONLY: rule_series}
    medians = {code: members[code][models[code]["median_seed"]] for code in AI_CODES}
    medians[T3_CODE] = rule_series
    dates, returns = cp.align_series(medians)
    matrix = cp.correlation_matrix(returns)
    pairs: dict[str, Any] = {}
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            cells = {}
            for first, series_a in members[left].items():
                for second, series_b in members[right].items():
                    _, pair = cp.align_series({left: series_a, right: series_b})
                    value = float(np.corrcoef(pair[left], pair[right])[0, 1])
                    cells[f"{first} × {second}"] = None if not math.isfinite(value) else value
            pairs[f"{left} × {right}"] = {"median_repeat": matrix[left][right], "stats": cp._seed_stats(cells.values()), "cells": cells}
    return {"tag": cp.BASE_TAG, "n_days": len(dates), "names": list(names), "matrix": matrix, "pairs": pairs}


def correlation_label(value: Any) -> str:
    """日收益相关系数的描述性分档（工程侧口径，请研发团队确认）：ρ ≥ 0.70 高度同向；0.30 ≤ ρ < 0.70 中度同向；−0.30 < ρ < 0.30
    相关较低；ρ ≤ −0.30 反向。"""
    if value is None or not math.isfinite(float(value)):
        return DASH
    return next(label for floor, label in CORRELATION_LABELS if float(value) >= floor)


# --------------------------------------------------------------------------------------
# 结论文字（事实陈述：阈值只用已锁定的 Gate 3、7 项 AI 有效基线与配对区间）
# --------------------------------------------------------------------------------------
def pair_text(item: dict[str, Any]) -> str:
    """一组配对的一行文字：两侧的跨重复中位净夏普、点估计与 90% 区块重采样区间（右侧为负时加括号，免得出现「a − -b」）。"""
    boot = item["bootstrap"]
    word = "改善成立" if item["improved"] else ("恶化成立" if item["worsened"] else "证据不足")
    left, right = item["median_sharpe_left"], item["median_sharpe_right"]
    shown = f"{right:.2f}" if right >= 0 else f"（{right:.2f}）"
    return (
        f"净夏普 {left:.2f} − {shown} = {_signed(item['gain'])}，90% 区块重采样区间 "
        f"[{_signed(boot['ci_low'])}, {_signed(boot['ci_high'])}] {'不含' if boot['excludes_zero'] else '含'} 0（{word}）"
    )


def gate_summary(run: dict[str, Any]) -> dict[str, Any]:
    """Gate 3 的逐项读数：跨集成组中位净夏普与中位日线最大回撤各自是否达标。判定沿用运行时登记的 ``passed``，这里只拆开陈述，
    并核对它与登记的门槛自洽。"""
    gate = run["gate_3"]
    if not gate or gate.get("cost_tag") != cp.BASE_TAG:
        raise ValueError(f"{run['run_id']} 没有 Gate 3 判定，或判定不在基准档")
    sharpe_ok, mdd_ok = gate["median_sharpe"] >= gate["sharpe_floor"], gate["median_max_drawdown"] >= gate["max_drawdown_floor"]
    if gate["passed"] != (sharpe_ok and mdd_ok):
        raise ValueError(f"{run['run_id']} 的 Gate 3 判定与登记的门槛对不上")
    return {
        **gate, "sharpe_ok": sharpe_ok, "mdd_ok": mdd_ok,
        "text": (
            f"跨集成组中位净夏普 {gate['median_sharpe']:.2f}（门槛 ≥ {gate['sharpe_floor']:.2f}，{'达成' if sharpe_ok else '未达成'}）；"
            f"中位日线最大回撤 {_render('pct', gate['median_max_drawdown'])}（门槛不深于 {abs(gate['max_drawdown_floor']):.0%}，"
            f"{'达成' if mdd_ok else '未达成'}）；Gate 3 {'通过' if gate['passed'] else '未通过'}"
        ),
    }


def tcn_conclusions(
    models: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]], pairs: dict[str, Any], correlation: dict[str, Any]
) -> dict[str, Any]:
    """两场 TCN 复活实验的读数：7 项基线达成情况、相对各自对照的配对区间、与 A3 / T3_ASVOL 的相关系数及描述性分档，以及资金费、
    换手、盯市杠杆的跨种子中位数（规格书第 2 节点名要看的三个量）。只陈述事实，裁决留给研发团队。"""
    out: dict[str, Any] = {}
    for code, name in (("N2_F", "N2_F − R_N2"), ("N2_ZF", "N2_ZF − N2_F")):
        model = models[code]
        checks = baseline[code]["checks"]
        failed = [key for key, ok in checks.items() if not ok]
        with_a3, with_rule = correlation["pairs"][f"{code} × A3"], correlation["pairs"][f"{code} × T3_ASVOL"]
        rho, low, high = with_a3["median_repeat"], with_a3["stats"]["min"], with_a3["stats"]["max"]
        # 分档只描述「像不像 A3」，不构成接入建议：相关低不等于这条腿自己可用，所以每条读数都附上它自己的 7 项基线达成情况
        standing = (
            "自身 7 项 AI 有效基线全部达成" if baseline[code]["passed"]
            else "自身 7 项 AI 有效基线只达成 " + f"{len(checks) - len(failed)} / {len(checks)}（未达成："
            + "、".join(cp.BASELINE_CHECK_LABELS[key] for key in failed) + "）"
        )
        if rho is None:
            category, reading = "unknown", f"与 A3 的日收益相关系数无法计算（有重复全窗口没有盈亏）；{standing}"
        elif rho >= DUPLICATE_RHO and low is not None and low >= DUPLICATE_RHO:
            category = "duplicate"  # duplicate / complementary / inverse / in_between / unknown（描述性分类，阈值见口径说明）
            reading = (
                f"与 A3 高度同向（中位重复 ρ = {rho:+.2f}，全部重复两两组合都不低于 {low:+.2f}）：日收益层面接近 A3 的重复品；{standing}"
            )
        elif abs(rho) < RELATED_RHO and high is not None and high < DUPLICATE_RHO:
            category = "complementary"
            reading = (
                f"与 A3 相关较低（中位重复 ρ = {rho:+.2f}，全部重复两两组合都不高于 {high:+.2f}）：日收益层面不是 A3 的重复品；{standing}"
            )
        elif rho <= -RELATED_RHO and high is not None and high <= -RELATED_RHO:
            category = "inverse"
            reading = (
                f"与 A3 稳定反向（中位重复 ρ = {rho:+.2f}，全部重复两两组合都不高于 {high:+.2f}）：不是重复品，方向与 A3 相反；{standing}"
            )
        else:
            category = "in_between"
            reading = f"与 A3 中度同向（中位重复 ρ = {rho:+.2f}，重复两两组合 {low:+.2f} ~ {high:+.2f}）：介于重复品与互补之间；{standing}"
        out[code] = {
            "baseline_passed": baseline[code]["passed"], "n_checks_passed": len(checks) - len(failed), "n_checks": len(checks),
            "failed_checks": failed, "pair_base": pair_text(pairs[name]["base"]), "pair_stress": pair_text(pairs[name]["stress"]),
            "pair_improved_base": pairs[name]["base"]["improved"], "pair_worsened_base": pairs[name]["base"]["worsened"],
            "category": category, "rho_a3": rho, "rho_a3_range": [low, high], "label_a3": correlation_label(rho),
            "rho_t3": with_rule["median_repeat"], "label_t3": correlation_label(with_rule["median_repeat"]), "reading": reading,
            "funding": cp._seed_stats(model["seed_pnl"][seed]["sum_funding"] for seed in model["seeds"]),
            "fees": cp._seed_stats(model["seed_pnl"][seed]["sum_fees"] for seed in model["seeds"]),
            "turnover": cp._seed_stats(model["seed_turnover"][seed] for seed in model["seeds"]),
            "max_mtm_leverage": cp._risk(model, cp.BASE_TAG, "max_mtm_leverage"),
        }
    return out


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写 ``comparison.md`` / ``comparison.json``（与阶段九 ~ 十一的对比入口同一落盘口径），返回 Markdown 的路径。"""
    return cp.write_report(report, out_dir)


def _public(run: dict[str, Any]) -> dict[str, Any]:
    """落盘到 comparison.json 的运行摘要（逐重复明细与日收益已进入各个分析小节，这里不再重复）。"""
    return {key: value for key, value in run.items() if key not in ("groups", "daily", "stress_replays", "yearly", "pillars", "account")}


def _public_ai(model: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in model.items() if key not in ("daily", "series", "training", "appendix", "yearly", "diagnostics")}


def build_p12a_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总，生成阶段十二-A 的横向对比报告；返回 ``{"markdown", "data"}``，落盘用 :func:`cp.write_report`。

    数据来源：``Q0`` / ``Q1`` / ``Q2``（``reports/joint/<run_id>/summary.json`` 与配置快照）、``R_N2`` / ``N2_F`` / ``N2_ZF`` / ``A3``
    （``reports/indep_ai/<run_id>/summary.json``）与 ``T3_ASVOL`` 的入库汇总；``T3_ASVOL`` 的日收益取 ``Q0`` 的规则账本，另与它的本地
    逐日净值核对。不重跑、不重训、不调参；读入时逐项核对登记（开关、集成组、成本档、窗口），对不上直接报错。
    """
    if gate_1 not in cp.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {cp.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    quads = {code: load_quad_run(code, run_id, root) for code, run_id in QUAD_RUNS}
    t3 = load_t3(root, quads["Q0"])
    models = {code: load_ai_run(code, run_id, root) for code, run_id in AI_RUNS}
    windows = {(run["window"]["oos_start"], run["window"]["oos_end"], run["window"]["n_days"]) for run in (*quads.values(), t3, *models.values())}
    if len(windows) != 1:
        raise ValueError(f"Q0 / Q1 / Q2、T3_ASVOL 与四场 AI 运行的样本外窗口不一致，不能同台对比：{sorted(windows)}")
    window = dict(t3["window"])
    note = qr.research_window_note({"run_id": "p12a_compare", "smoke": False, "window": {"oos_start": window["oos_start"], "oos_end": window["oos_end"]}})
    check = check_runs(quads, models)
    baseline = {code: cp.verdict_round15_baseline(model) for code, model in models.items()}
    gates = {code: gate_summary(quads[code]) for code in ("Q1", "Q2")}
    q_pairs, a_pairs = quad_pairs(quads), ai_pairs(models)
    stress, legs, account, yearly = stress_block(quads), leg_block(quads, models), account_block(quads, t3), yearly_block(quads)
    correlation = correlation_block(models, quads["Q0"]["daily"][cp.BASE_TAG][qd.RULE_ONLY])
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "research_window_note": note,
        "runs": {code: _public(run) for code, run in quads.items()},
        "t3": {key: value for key, value in t3.items() if key != "yearly"},
        "ai": {code: _public_ai(model) for code, model in models.items()},
        "check": check, "gate_3": gates, "quad_pairs": q_pairs, "stress": stress, "legs": legs, "account": account, "yearly": yearly,
        "baseline": {"models": baseline, "passed": [code for code, item in baseline.items() if item["passed"]]},
        "phase_summary": {code: cp.phase_summary(model) for code, model in models.items()},
        "sharpe_ci": {code: cp.median_sharpe_interval(model["daily"]) for code, model in models.items()},
        "ai_pairs": a_pairs, "appendix": cp.appendix_block(models, cp.load_local_appendix(root, models["R_N2"])), "correlation": correlation,
        "conclusions": tcn_conclusions(models, baseline, a_pairs, correlation),
        "thresholds": {
            "gate_3": {"sharpe_floor": gates["Q1"]["sharpe_floor"], "max_drawdown_floor": gates["Q1"]["max_drawdown_floor"], "cost_tag": cp.BASE_TAG},
            "valid_baseline": {
                "sharpe_floor": cp.VALID_SHARPE_FLOOR, "mdd_ceiling": cp.VALID_MDD_CEILING, "vol_ceiling": cp.R15_VOL_CEILING,
                "leverage_ceiling": cp.R15_LEVERAGE_CEILING,
            },
            "bootstrap": {"block_days": cp.BLOCK_DAYS, "n_boot": cp.BOOT_B, "seed": cp.BOOT_SEED, "confidence": cp.BOOT_CONFIDENCE},
            "correlation": {"duplicate_rho": DUPLICATE_RHO, "related_rho": RELATED_RHO}, "funding_cap": AI_FUNDING_CAP,
        },
    }
    return {"markdown": p12a_markdown(data, header_lines(data)), "data": data}


# --------------------------------------------------------------------------------------
# 报告：任务一（统一账户四支柱）
# --------------------------------------------------------------------------------------
QUAD_CODES = ("Q0", "Q1", "Q2")
FORMAL = "正式账本"  # 压力重放表里原账本那一行的名字
GATE_COLUMNS = ["项目", T3_CODE, "Q0", "Q1", "Q2"]


def _signed(value: Any, digits: int = 2) -> str:
    return DASH if value is None else _clean(f"{float(value):+.{digits}f}")


def _day(value: Any) -> str:
    return str(value)[:10]


def _flat_windows(windows: Any) -> str:
    """联合层汇总登记的 AI 强制空仓窗口是展开后的半开区间 ``[起, 止)``（命令行给的止日已含全天）：显示成 ``起日 ~ 止日 − 1``。"""
    return "、".join(
        f"{_day(first)} ~ {_day(datetime.fromisoformat(str(last)) - timedelta(hours=1))}" for first, last in (windows or [])
    ) or DASH


def _windows(windows: Any, clock: bool = False) -> str:
    """落盘的窗口列表 → ``起 ~ 止``；``clock`` 为真时显示到小时（OI 事件的屏蔽窗常常首尾同一天）。"""
    def show(value: Any) -> str:
        text = str(value)
        return text[:16].replace("T", " ") if clock else text[:10]

    return "、".join(f"{show(first)} ~ {show(last)}" for first, last in (windows or [])) or DASH


def _level_cell(run: dict[str, Any], tag: str, key: str, kind: str) -> str:
    return _spread(run["aggregate"]["levels"][tag].get(key), kind)


def _pair_rows(pairs: dict[str, Any], names: tuple[str, ...]) -> list[list[str]]:
    rows = []
    for name in names:
        item = pairs[name]
        for label, _ in PAIR_TAGS:
            part, boot = item[label], item[label]["bootstrap"]
            word = "改善成立" if part["improved"] else ("恶化成立" if part["worsened"] else "证据不足")
            rows.append(
                [
                    f"`{name}`", cp.LEVEL_LABELS[part["tag"]], _render("num", part["median_sharpe_left"]), _render("num", part["median_sharpe_right"]),
                    _signed(part["gain"]), f"[{_signed(boot['ci_low'])}, {_signed(boot['ci_high'])}]", "是" if boot["excludes_zero"] else "否", word,
                    f"{part['n_left_better']} / {part['n_left']}",
                ]
            )
    return rows


PAIR_HEADER = ["配对", "成本档", "左侧中位净夏普", "右侧中位净夏普", "差（点估计）", "90% 区块重采样区间", "区间不含 0", "读法", "左侧更好的重复数"]
PAIR_NOTE = (
    f"口径与阶段十 / 十一相同：10 天循环区块重采样，B = {cp.BOOT_B}，种子 {cp.BOOT_SEED}，90% 置信区间；每次重采样对每条日收益序列重算净夏普，"
    "统计量 = 左侧跨重复中位净夏普 − 右侧跨重复中位净夏普。「改善成立 / 恶化成立」= 点估计为正 / 为负且区间不含 0，否则记「证据不足」。"
)


def _quad_sections(data: dict[str, Any]) -> list[cp.Block]:
    runs, t3, base = data["runs"], data["t3"], cp.BASE_TAG
    account = data["check"]["account"]
    blocks: list[cp.Block] = []
    rows = [
        [label, _render(kind, t3["metrics"].get(key)), *(_level_cell(runs[code], base, key, kind) for code in QUAD_CODES)]
        for key, label, kind in METRICS
    ]
    blocks.append((
        "一、统一账户四支柱 vs T3_ASVOL（基准成本档 0.08%；每格：跨集成组中位数 [min, max]）",
        f"`{T3_CODE}` 与 `Q0` 是同一条规则账本（Q0 不挂 AI 腿，运行时的零回归自检保证它与 T3_ASVOL 逐小时逐位一致）；`Q1` / `Q2` 每格是 3 个预测"
        "集成组（g1 / g2 / g3，同一组样本外预测）的中位数与区间。净夏普在日权益序列上按 365 天年化；全部数字取自已入库的汇总。",
        ["项目", T3_CODE, "Q0", "Q1", "Q2"], rows,
    ))
    picked = (METRICS[0], METRICS[1], METRICS[3])
    rows = [
        [cp.LEVEL_LABELS[tag], label, _render(kind, t3["tiers"][tag].get(key)), *(_level_cell(runs[code], tag, key, kind) for code in QUAD_CODES)]
        for tag in runs["Q0"]["aggregate"]["levels"] for key, label, kind in picked
    ]
    blocks.append((
        "二、5 档成本下的净夏普 / 净年化 / 日线最大回撤（每格：跨集成组中位数 [min, max]）",
        "永续单边 0.05% / 0.08%（基准）/ 0.10% / 0.15% 与 Maker 档各做一次完整重放；现货费率与 Maker 特例沿用 T3_ASVOL 的配置，AI 腿的资金费"
        "过滤阈值在全部成本档上不变。T3_ASVOL 一列取自它自己的入库汇总。",
        ["成本档", "指标", T3_CODE, "Q0", "Q1", "Q2"], rows,
    ))
    gates = data["gate_3"]
    rows = [
        ["跨集成组中位净夏普（门槛 ≥ {:.2f}）".format(gates["Q1"]["sharpe_floor"]), _render("num", t3["metrics"]["sharpe"]),
         _render("num", runs["Q0"]["metrics"]["sharpe"]), *(
             f"{_render('num', gates[code]['median_sharpe'])} [{_render('num', gates[code]['median_sharpe_range'][0])}, "
             f"{_render('num', gates[code]['median_sharpe_range'][1])}]" for code in ("Q1", "Q2")
         )],
        ["中位日线最大回撤（门槛不深于 {:.0%}）".format(abs(gates["Q1"]["max_drawdown_floor"])), _render("pct", t3["metrics"]["max_drawdown"]),
         _render("pct", runs["Q0"]["metrics"]["max_drawdown"]), *(
             f"{_render('pct', gates[code]['median_max_drawdown'])} [{_render('pct', gates[code]['median_max_drawdown_range'][0])}, "
             f"{_render('pct', gates[code]['median_max_drawdown_range'][1])}]" for code in ("Q1", "Q2")
         )],
        ["Gate 3（基准档两项同时达成）", "通过" if t3["acceptance"]["passed"] else "未通过", "通过" if t3["acceptance"]["passed"] else "未通过",
         *("通过" if gates[code]["passed"] else "未通过" for code in ("Q1", "Q2"))],
        ["各集成组自身是否通过", "只有一条规则账本", "只有一条规则账本", *(
            "；".join(f"{unit} {'通过' if item['passed'] else '未通过'}" for unit, item in gates[code]["units"].items()) for code in ("Q1", "Q2")
        )],
    ]
    blocks.append((
        "三、Gate 3 正式判定（基准成本档；按跨集成组中位数判定）",
        "Gate 3 = 0.08% 基准档跨集成组中位净夏普 ≥ 1.50 且中位日线最大回撤不深于 20%，两项同时达成才算通过；不用单个集成组的最好成绩判定。"
        f"判定取自各场运行时登记的结果，这里只拆开陈述：Q1 —— {gates['Q1']['text']}；Q2 —— {gates['Q2']['text']}。",
        GATE_COLUMNS, rows,
    ))
    rows = _pair_rows(data["quad_pairs"], tuple(name for name, _, _ in QUAD_PAIRS))
    zero = runs["Q0"]["zero_regression"] or {}
    hourly = (zero.get("local") or {}).get("hourly_ledger") or {}
    blocks.append((
        "四、配对区块重采样：Q1 − T3_ASVOL、Q2 − T3_ASVOL（0.08% 与 0.10% 档）",
        PAIR_NOTE + " T3_ASVOL 的日收益取 Q0 入库汇总里的规则账本（Q0 运行时的零回归自检"
        + (f"：与 T3_ASVOL 本地逐小时账本 {hourly.get('n_rows')} 行的权益最大偏差 {_render('sci', hourly.get('max_abs_equity_diff'))}" if hourly else "")
        + "）。",
        PAIR_HEADER, rows,
    ))
    for code in ("Q1", "Q2"):
        block = data["stress"][code]
        formal = block["rows"][FORMAL]["sharpe"]
        rows = [
            [label, *(_spread(cells[key], kind) for key, _, kind in STRESS_ROWS),
             DASH if label == FORMAL else _signed(cells["sharpe"]["median"] - formal["median"])]
            for label, cells in block["rows"].items()
        ]
        counts = block["counts"]
        blocked = sorted({item["n_signals_blocked"] for name in ("oi_top2", "both") for item in counts.get(name, {"units": {}})["units"].values()})
        holding = {
            name: " / ".join(str(item["n_ai_hours_holding_inside"]) for item in counts[name]["units"].values()) for name in ("ai_flat", "both") if name in counts
        }
        source = (block["windows"]["oi_source"] or {}).get("source") or DASH
        blocks.append((
            f"{'五' if code == 'Q1' else '五之二'}、{code} 的双冲击联合压力重放（基准成本档；每格：跨集成组中位数 [min, max]）",
            "每个场景都从初始现金完整重放统一账户，只读诊断，不进入任何计分。AI 腿强制空仓窗口（只能由运行时的诊断命令行给出）："
            f"{_flat_windows(block['windows']['ai_flat'])}；被屏蔽的 OI 事件（取自 {source}）：{_windows(block['windows']['oi'], clock=True)}，共屏蔽 "
            f"{' / '.join(str(value) for value in blocked)} 个 OI_Rev 开仓信号；重放断言被屏蔽时段内没有任何 OI_Rev 开仓、AI 强制空仓窗口内没有任何开仓 / "
            f"反手 / 调仓成交。「窗口内仍在持仓的小时数」（缺线顺延、尚未平掉的持仓；按集成组顺序）：{_windows_text(holding)}。",
            ["场景", *(label for _, label, _ in STRESS_ROWS), "净夏普相对正式账本的变化"], rows,
        ))
    legs = data["legs"]
    rows = [
        [label, _render("pct", t3["pillars"].get(key)), *(_spread(legs["runs"][code][key], "pct") for code in QUAD_CODES)]
        for key, label in (*LEG_ROWS, *DETAIL_ROWS)
    ]
    blocks.append((
        "六、四腿损益拆解（基准成本档；初始权益 = 1；每格：跨集成组中位数 [min, max]）",
        "每条腿的恒等式：累计净损益 = 价格损益 + 资金费净收支 − 手续费 + 期末浮动；四腿之和 = 账户累计净损益（逐小时归因恒等式误差见第七节）。"
        "四条腿各自全额计费并结算真实资金费率，即使同一小时对同一币种持相反方向也不做撮合抵消。",
        ["项目", T3_CODE, "Q0", "Q1", "Q2"], rows,
    ))
    ai_leg = legs["ai_leg"]
    units = runs["Q1"]["units"]
    rows = [
        [f"`{unit}`", *(f"{_render('pct', ai_leg[code]['inside'][unit])} / {_render('pct', ai_leg[code]['standalone'][unit])} / "
                        f"{_signed(ai_leg[code]['difference'][unit] * 100, 2)} pp" for code in ("Q1", "Q2"))]
        for unit in units
    ]
    rows.append(
        ["中位数 [min, max]", *(f"{_spread(ai_leg[code]['stats']['inside'], 'pct')} / {_spread(ai_leg[code]['stats']['standalone'], 'pct')} / "
                                f"{_signed(ai_leg[code]['stats']['difference']['median'] * 100, 2)} pp" for code in ("Q1", "Q2"))]
    )
    blocks.append((
        "六之二、账户内 AI 腿 vs 单独跑 A3（基准成本档；每格：账户内 / 单独跑 / 差额）",
        "同一组样本外预测、同一套交易映射与资金费过滤。Q2 的 AI 风险预算与单独跑 A3 相同，差额只来自统一账户（定仓基数、"
        f"{account['max_futures_leverage']:g}× 上限、规则腿对开仓额度的占用）；Q1 的 AI 预算是 A3 的 0.60×，差额里含预算缩减。",
        ["集成组", "Q1：账户内 / 单独跑 / 差额", "Q2：账户内 / 单独跑 / 差额"], rows,
    ))
    rows = [
        [label.format(cap=account["max_futures_leverage"], floor=account["margin_ratio_floor"]), *(
            _render(kind, data["account"]["runs"][T3_CODE][key]) if code == T3_CODE else _spread(data["account"]["runs"][code][key], kind)
            for code in (T3_CODE, *QUAD_CODES)
        )]
        for key, label, kind in ACCOUNT_ROWS
    ]
    blocks.append((
        "七、账户与保证金、永续名义杠杆、账户级上限触限计数（基准成本档；每格：跨集成组中位数 [min, max]）",
        f"账户级永续名义上限 {account['max_futures_leverage']:g} × Futures_Equity 只在各腿的决策时点检查（按成交后预留开仓费的权益口径）：超限时只等比缩减 AI 腿"
        "当次的新开 / 加仓，平仓、减仓、缺线强平与 Carry 永不受限。同一小时内的价格漂移、缺线顺延的平仓会让盘后名义一度越过上限，所以「盘后越过上限的"
        "小时数」可以大于 0，它不是约束失效（不挂 AI 腿的 T3_ASVOL 自身也有这样的小时，见 Q0 一列）。T3_ASVOL 的入库汇总早于「盘后名义 / "
        "期货保证金权益」两项，这两格取自与它逐小时逐位一致的 Q0；AI 腿的杠杆与触限计数对不挂 AI 腿的 T3_ASVOL / Q0 记 -。",
        GATE_COLUMNS, rows,
    ))
    return blocks


def _windows_text(holding: dict[str, Any]) -> str:
    """压力重放的逐场景计数（场景名 → 按集成组顺序的「仍在持仓的小时数」）。"""
    return "；".join(f"{name}：{value}" for name, value in holding.items()) or DASH


def _yearly_sections(data: dict[str, Any]) -> list[cp.Block]:
    rows = data["yearly"]
    legs = qr.PILLAR_NAMES
    return [
        (
            "八、逐年净值倍数（基准成本档；T3_ASVOL = Q0；Q1 / Q2 取中位集成组）",
            "净值倍数 = 该区间最后一个净值 / 上一个区间最后一个净值；Q1 / Q2 是基准档净夏普居中的那个集成组的账本，不是跨集成组中位数。",
            ["区间", "天数", f"{T3_CODE}（= Q0）", "Q1", "Q2"],
            [[row["period"], str(row["n_days"]), *(f"{row['nav'][code]:.4f}" for code in ("Q0", "Q1", "Q2"))] for row in rows],
        ),
        (
            "八之二、Q1 / Q2 各腿对区间净值的贡献（基准成本档；中位集成组）",
            "各腿贡献之和 = 该区间的净值倍数 − 1（逐小时归因恒等式）。",
            ["区间", *(f"{code}：{name}" for code in ("Q1", "Q2") for _, name in legs)],
            [[row["period"], *(_render("pct", row["contribution"][code][leg]) for code in ("Q1", "Q2") for leg, _ in legs)] for row in rows],
        ),
    ]


# --------------------------------------------------------------------------------------
# 报告：任务二（TCN 零重训复活）
# --------------------------------------------------------------------------------------
def _range(stats: dict[str, Any], digits: int = 2) -> str:
    if not stats or stats.get("min") is None:
        return DASH
    return "{:+.{d}f} ~ {:+.{d}f}".format(stats["min"], stats["max"], d=digits)


def _ai_sections(data: dict[str, Any]) -> list[cp.Block]:
    models, switches, base, stress = data["ai"], data["check"]["ai"], cp.BASE_TAG, cp.STRESS_TAG
    blocks: list[cp.Block] = []

    def cell(model: dict[str, Any], tag: str, key: str, kind: str) -> str:  # 独立 AI 线的跨重复统计住在 aggregate.levels[tag]["metrics"] 里
        return _spread((model["levels"][tag].get("metrics") or {}).get(key), kind)

    rows = []
    for code in AI_CODES:
        model, phases = models[code], data["phase_summary"][code]
        item = data["baseline"]["models"][code]
        rows.append(
            [
                f"`{code}`", "开" if switches[code]["funding_filter_cap"] is not None else "关", f"`{switches[code]['signal_mode']}`",
                cell(model, base, "sharpe", "num"), cell(model, stress, "sharpe", "num"), cell(model, base, "ann_return", "pct"),
                cell(model, base, "ann_vol", "pct"), cell(model, base, "max_drawdown", "pct"), cell(model, base, "max_drawdown_hourly", "pct"),
                f"{phases['mean']:.2f}（{_range(phases)}）" if phases["mean"] is not None else DASH, _spread(model["rank_ic"], "num3"),
                f"{item['values']['n_seeds_positive']} / {item['values']['n_seeds']}", "是" if item["passed"] else "否",
            ]
        )
    blocks.append((
        "九、TCN 零重训复活：N2_F / N2_ZF 对 R_N2 与 A3（每格：跨重复中位数 [min, max]）",
        "`R_N2` / `N2_F` / `N2_ZF` 每格是 3 个固定种子 [42, 1024, 2026] 的中位数 [min, max]，三场用同一份样本外预测（后两场零重训复用）；"
        "`A3` 每格是 3 个预测集成组（g1 / g2 / g3）的中位数 [min, max]，属于类比评价。「6 相位」= 6 个决策相位各自的中位净夏普的均值与极值；"
        "RankIC 取各场入库的诊断；盯市杠杆与月度单边换手见下一节。",
        ["代号", "资金费过滤", "映射模式", "基准净夏普（0.08%）", "压力净夏普（0.10%）", "基准净年化", "基准年化波动", "基准日线最大回撤",
         "基准小时最大回撤", "6 相位中位净夏普：均值（最小 ~ 最大）", "RankIC 中位", "基准档为正的重复", "7 项基线全部达成"], rows,
    ))
    rows = []
    for code in AI_CODES:
        model = models[code]
        pnl = {key: cp._seed_stats(model["seed_pnl"][seed][key] for seed in model["seeds"]) for key in ("sum_price_pnl", "sum_funding", "sum_fees", "net")}
        counts = {key: cp._seed_stats(model["filter_counts"][seed][key] for seed in model["seeds"]) for key in FILTER_COUNT_KEYS}
        rows.append(
            [
                f"`{code}`", _spread(pnl["sum_price_pnl"], "pct"), _spread(pnl["sum_funding"], "pct"), _spread(pnl["sum_fees"], "pct"),
                _spread(pnl["net"], "pct"), _spread(counts["n_blocked_open"], "int"), _spread(counts["n_degraded_reverse"], "int"),
                _spread(counts["affected_notional"], "num"), _spread(cp._seed_stats(model["seed_turnover"][seed] for seed in model["seeds"]), "num"),
                _spread(cp._risk(model, base, "max_mtm_leverage"), "num3"),
            ]
        )
    blocks.append((
        "九之二、TCN 复活的三个看点：资金费、换手、盯市杠杆（基准成本档；每格：跨重复中位数 [min, max]）",
        "资金费净收支与手续费都是初始权益 = 1 口径下的全期合计；「拦截开仓 / 反手降级」是资金费过滤的触发次数（没有开过滤的场记 -），"
        "阈值 8 bps 在全部成本档上不变；月度单边换手与盯市名义杠杆取自各场入库的账本统计。",
        ["代号", "价格损益", "资金费净收支", "手续费", "净损益", "资金费过滤拦截开仓次数", "反手降级次数", "受影响名义", "月度单边换手", "盯市名义杠杆最高"],
        rows,
    ))
    baseline = data["baseline"]
    limits = data["thresholds"]["valid_baseline"]
    rows = [
        [label, *("达成" if baseline["models"][code]["checks"][key] else "未达成" for code in AI_CODES)] for key, label in cp.BASELINE_CHECK_LABELS.items()
    ]
    rows.append(["7 项全部达成", *("是" if baseline["models"][code]["passed"] else "否" for code in AI_CODES)])
    blocks.append((
        "十、7 项 AI 有效基线（与阶段十 / 十一同一套判定；按未四舍五入的入库数值）",
        f"门槛：0.08% 中位净夏普 ≥ {limits['sharpe_floor']:.2f} 且至少 2/3 重复为正；0.10% 中位净夏普 > 0 且日线最大回撤不深于 "
        f"{limits['mdd_ceiling']:.0%}；6 相位全部为正；年化波动 ≤ {limits['vol_ceiling']:.0%}、盯市名义杠杆最高 ≤ {limits['leverage_ceiling']:.2f}x"
        "（后两项按每一个重复判定）。基线成立只表示值得进入前向验证，不等于验收。",
        ["项目", *AI_CODES], rows,
    ))
    rows = _pair_rows(data["ai_pairs"], tuple(name for name, _, _ in AI_PAIRS))
    blocks.append((
        "十一、TCN 配对区块重采样：N2_F − R_N2、N2_ZF − N2_F、N2_ZF − R_N2（0.08% 与 0.10% 档）",
        PAIR_NOTE + " 三场用同一份预测与同号种子，「左侧更好的重复数」按同号种子配对计数。",
        PAIR_HEADER, rows,
    ))
    appendix = data["appendix"]
    first, last = appendix["window"]
    rows = []
    for code in AI_CODES:
        block = appendix["dropped"][code]
        full, dropped = block["full"], block["dropped"]
        rows.append(
            [f"`{code}`", _spread(block["window_return"], "pct"), _spread(block["n_days"], "int"), _spread(full["sharpe"], "num"),
             _spread(dropped["sharpe"], "num"), _spread(full["ann_return"], "pct"), _spread(dropped["ann_return"], "pct"), _spread(full["ann_vol"], "pct"),
             _spread(dropped["ann_vol"], "pct"), _spread(full["max_drawdown"], "pct"), _spread(dropped["max_drawdown"], "pct")]
        )
    blocks.append((
        f"十二、只读附录 · 表 1「删日重算」：{first} ~ {last} 的贡献（基准成本档；每格：中位数 [min, max]）",
        "只做算术：把这几天从各重复的日收益序列里删掉后重算指标（不是重放）。这组日期只是复核对象，严禁写入任何交易或训练的过滤逻辑；"
        "与阶段十一的附录是同一个窗口、同一张表，便于与 A3 对照。",
        ["代号", "窗口内复利收益", "窗口天数", "原账本净夏普", "删日后净夏普", "原账本净年化", "删日后净年化", "原账本年化波动", "删日后年化波动",
         "原账本日线最大回撤", "删日后日线最大回撤"], rows,
    ))
    rows = []
    for code in AI_CODES:
        block = appendix["replay"][code]
        if block is None:
            rows.append([f"`{code}`", "没有做窗口内强制空仓的重放", *(4 * [DASH])])
            continue
        gain = block["sharpe"]["median"] - appendix["dropped"][code]["full"]["sharpe"]["median"]
        rows.append(
            [f"`{code}`", appendix["replay_source"][code], _spread(block["sharpe"], "num"), _signed(gain), _spread(block["ann_return"], "pct"),
             _spread(block["max_drawdown"], "pct")]
        )
    blocks.append((
        f"十二之二、只读附录 · 表 2「完整重放」：{first} ~ {last} 窗口内强制空仓（基准成本档；每格：中位数 [min, max]）",
        "窗口之内每个决策点都强制空仓，窗口之外一切照旧，其后的仓位、权益路径与组合波动缩放都随重放自然演变——与表 1 的删日重算是两回事。"
        "重放用同一份样本外预测，由各场运行时的只读诊断命令行触发，窗口不写在任何配置或策略规则里，也不进入任何计分。"
        "来源一栏写 summary.json 的取自该场入库汇总；`R_N2` 的重放取自本地只读诊断产物（不入库），读入时核对该产物的正式账本与入库的 "
        "`R_N2` 逐项一致；本机没有这份产物时记为没有做重放。",
        ["代号", "重放结果来源", "强制空仓后净夏普", "相对原账本的变化", "强制空仓后净年化", "强制空仓后日线最大回撤"], rows,
    ))
    correlation = data["correlation"]
    names = correlation["names"]
    rows = [[f"`{name}`", *(DASH if name == other else _render("num3", correlation["matrix"][name][other]) for other in names)] for name in names]
    blocks.append((
        f"十三、日收益相关系数矩阵（基准成本档；各场的中位重复；共同日期 {correlation['n_days']} 天）",
        "Pearson 相关系数。AI 各场取基准档净夏普居中的那个重复；T3_ASVOL 取 Q0 的规则账本（与 T3_ASVOL 逐小时逐位一致）。",
        ["中位重复", *names], rows,
    ))
    rows = [
        [name, _render("num3", item["median_repeat"]), _range(item["stats"], 3), correlation_label(item["median_repeat"])]
        for name, item in correlation["pairs"].items()
    ]
    readings = "；".join(f"`{code}` {data['conclusions'][code]['reading']}" for code in ("N2_F", "N2_ZF"))
    blocks.append((
        "十三之二、全部重复两两组合的相关系数区间，以及「重复品还是第二条 AI 腿」的读数",
        f"「中位重复」= 上一张矩阵里的格子；「区间」= 两个代号全部重复两两组合（种子 × 种子，或集成组 × 种子）的相关系数的最小值与最大值。"
        f"描述性分档（**工程侧口径，请研发团队确认**）：ρ ≥ {DUPLICATE_RHO:.2f} 高度同向，{RELATED_RHO:.2f} ≤ ρ < {DUPLICATE_RHO:.2f} 中度同向，"
        f"−{RELATED_RHO:.2f} < ρ < {RELATED_RHO:.2f} 相关较低，ρ ≤ −{RELATED_RHO:.2f} 反向。读数：{readings}。",
        ["配对", "中位重复 ρ", "区间（最小 ~ 最大）", "分档"], rows,
    ))
    return blocks


def _notes(data: dict[str, Any]) -> cp.Block:
    t3, check = data["t3"], data["check"]
    budget = check["quad_ai_budget"]
    local = (t3["check"].get("local_daily_nav") or {}).get("max_abs_diff")
    rows = [
        ["窗口性质", f"{data['research_window_note']}。本报告的全部结论都需要 2026-12 之后的前向数据验证，不构成验收。"],
        ["T3_ASVOL 的日收益", "取 Q0 入库汇总里的规则账本（Q0 运行时的零回归自检逐小时逐位一致）；读入时另与 T3_ASVOL 的入库指标逐档核对、"
                              + (f"与它的本地逐日净值逐日核对（最大偏差 {_render('sci', local)}）。" if local is not None else "本地逐日净值不在，未做第二道核对。")],
        ["重复单元", "Q1 / Q2 的重复是 3 个预测集成组（g1 / g2 / g3）；A3 同；R_N2 / N2_F / N2_ZF 的重复是 3 个固定种子。每格的中位数与区间都按入库数值计算。"],
        ["Gate 3", f"按跨集成组中位数判定：{data['gate_3']['Q1']['text']}；{data['gate_3']['Q2']['text']}。"],
        ["AI 腿的风险预算", "Q1 把 A3 的四个预算键缩到 0.60×（" + "、".join(f"`{key}` {budget['Q2'][key]:g} → {budget['Q1'][key]:g}" for key in Q1_BUDGET_KEYS)
                           + "；Q2 与 A3 相同）；`portfolio_vol_target_ann` 不在规格书 1.1 表的 0.60× 清单里，Q1 保持 A3 的取值"
                           + f"（{budget['Q1']['portfolio_vol_target_ann']:g}）——**口径说明（工程侧确定，请研发团队确认）**。"],
        ["账户级上限与规则腿的额度", f"规则三腿（CTA / OI_Rev / Carry）的账户级开仓额度扣掉 AI 腿已持有的名义与当次待成交的加仓名义；AI 腿的 {check['account']['max_futures_leverage']:g}× "
                                        "上限按成交后的期货保证金权益计算（含同一小时规则腿待成交开仓的费用）——**口径说明（工程侧确定，请研发团队确认）**，"
                                        "与各场单场汇总的口径说明一致。"],
        ["压力重放与附录窗口", "AI 腿强制空仓窗口与 OI 事件屏蔽窗都只来自运行时的诊断命令行或已公布的审计汇总，不写在任何配置或策略规则里，不进入任何计分。"],
        ["相关系数分档", f"ρ ≥ {DUPLICATE_RHO:.2f} / {RELATED_RHO:.2f} 两档阈值是工程侧为回答「重复品还是第二条 AI 腿」给出的描述性口径，"
                          "**请研发团队确认**；全部重复两两组合的区间一并列出，裁决以研发团队为准。"],
        ["不做的事", "不重跑、不重训、不调参；本报告没有任何新的回测。"],
    ]
    return ("十四、口径说明", "逐条列出本报告里由工程侧确定、需要研发团队确认的口径；其余口径沿用规格书与各场单场汇总。", ["事项", "说明"], rows)


Q1_BUDGET_KEYS: tuple[str, ...] = ("target_vol_ann", "max_gross_leverage", "max_single_weight", "net_exposure_cap")  # 规格书 1.1 表里 Q1 缩到 0.60× 的四个键


def header_lines(data: dict[str, Any]) -> list[str]:
    """报告抬头：窗口性质、Gate 1、数据来源、口径与结论摘要（全部由落盘的数据字典插值，不手写数字）。"""
    window, check, gates, runs = data["window"], data["check"], data["gate_3"], data["runs"]
    conclusions, account = data["conclusions"], check["account"]
    passed = data["baseline"]["passed"]
    passed_text = "、".join(f"`{code}`" for code in passed) if passed else "没有一场"
    both = data["stress"]
    gate_text = "；".join(
        f"{code} {'通过' if gates[code]['passed'] else '未通过'}（中位净夏普 {gates[code]['median_sharpe']:.2f}、中位日线最大回撤 "
        f"{_render('pct', gates[code]['median_max_drawdown'])}）" for code in ("Q1", "Q2")
    )
    pair_line = "；".join(f"{name}：{pair_text(item['base'])}" for name, item in data["quad_pairs"].items())
    shock_text = "；".join(
        f"{code} 净夏普 {_spread(both[code]['rows'][qd.SCENARIO_LABELS['both']]['sharpe'], 'num')}" for code in ("Q1", "Q2")
    )
    tcn_line = "；".join(f"`{code}` {pair_text(data['ai_pairs'][name]['base'])}" for code, name in (("N2_F", "N2_F − R_N2"), ("N2_ZF", "N2_ZF − N2_F")))
    rho_text = "，".join(
        f"`{code}` ρ = {conclusions[code]['rho_a3']:+.2f}（{conclusions[code]['label_a3']}）" for code in ("N2_F", "N2_ZF") if conclusions[code]["rho_a3"] is not None
    )
    return [
        "# 阶段十二-A 横向对比：统一账户四支柱（T3_ASVOL + A3）与 TCN 零重训复活", "",
        f"- 窗口性质：{data['research_window_note']}。**本报告的全部结论都需要 2026-12 之后的前向数据验证，不构成验收。**",
        f"- 样本外窗口：{ar.clock(window['oos_start'])} ~ {ar.clock(window['oos_end'])} UTC（{window['n_days']} 天；Q0 / Q1 / Q2、`T3_ASVOL` 与四场 AI "
        f"运行同窗，标注为「{qr.WINDOW_LABEL}」）",
        f"- 生成时间：{data['created_at']}",
        f"- Gate 1（工程与因果硬门槛）：{cp._gate_text(data['gate_1'], data['gate_1_note'])}",
        "- 数据来源：`Q0` / `Q1` / `Q2` 取自已入库的运行汇总 `reports/joint/<run_id>/summary.json` 与配置快照；`R_N2` / `N2_F` / `N2_ZF` / `A3` 取自 "
        "`reports/indep_ai/<run_id>/summary.json`（日收益序列都在汇总里）；`T3_ASVOL` 的指标取自其入库汇总，日收益取 `Q0` 的规则账本"
        f"（零回归自检逐小时逐位一致；Q0 运行时与 `T3_ASVOL` 的 5 档入库指标最大偏差 {_render('sci', (runs['Q0']['zero_regression'] or {}).get('max_abs_metric_diff'))}）。"
        "只读、不重跑、不重训、不调参。",
        "- 口径：统一账户四条腿（CTA / Carry / OI_Rev / AI）共用一张资产负债表与一份现金、保证金池，逐小时按 CTA（4H）→ Carry（8H）→ "
        "OI_Rev（4H）→ AI（每日 00:00 UTC）推进，先减后加、各自全额计费并结算真实资金费率；账户全部永续名义在决策时点不超过 "
        f"{account['max_futures_leverage']:g} × Futures_Equity（只等比缩减 AI 腿当次的新开 / 加仓）。`Q1` / `Q2` 每格是 3 个预测集成组的中位数 "
        "[min, max]；`R_N2` / `N2_F` / `N2_ZF` 每格是 3 个固定种子的中位数 [min, max]；`A3` 的重复是集成组，属类比评价。基准成本档为永续单边 "
        "0.08% + 真实资金费率；净夏普在日权益序列上按 365 天年化；Gate 3 与 7 项基线都用未四舍五入的入库数值判定。",
        "- 结论摘要（历史对照窗内的事实，需前向验证）："
        f"Gate 3 —— {gate_text}；配对重采样（0.08% 档，{cp.BLOCK_DAYS} 天循环区块、90% 区间）—— {pair_line}；"
        f"双冲击压力（{qd.SCENARIO_LABELS['both']}，0.08% 档）—— {shock_text}；"
        f"TCN 零重训复活（0.08% 档）—— {tcn_line}；7 项 AI 有效基线全部达成：{passed_text}；"
        f"与 `A3` 的日收益相关（中位重复）—— {rho_text or DASH}。",
    ]


def p12a_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    for title, note, table_header, rows in [*_quad_sections(data), *_yearly_sections(data), *_ai_sections(data), _notes(data)]:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(ar.md_table(table_header, rows))
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "AI_CODES", "AI_FUNDING_CAP", "AI_LABELS", "AI_PAIRS", "AI_RUNS", "OUT_DIR", "QUAD_LABELS", "QUAD_PAIRS", "QUAD_RUNS", "T3_CODE", "T3_RUN",
    "build_p12a_comparison", "check_runs", "correlation_block", "correlation_label", "gate_summary", "header_lines", "load_ai_run", "load_quad_run",
    "load_t3", "p12a_markdown", "pair_text", "quad_pairs", "ai_pairs", "write_report",
]
