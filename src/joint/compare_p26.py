"""【联合层 · 阶段二十六】横向对比（docs/PHASE26_REGISTER.md 第 3 ~ 7 节、规格书第 5 节）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* Track 1：两场干净版 Carry 10% 的入库汇总（``reports/carry/p26_carry_*_econ10/``）与各成本档的逐小时账本 → 三段指标与 ``K_CARRY26`` 判定
  （``reports/carry/phase26_carry_5y/``），基准 ``p25_carry_base_5y`` 由同一套函数重算；
* Track 2：慢周期 72H / 168H 的入库运行（四场 LightGBM、两场单时点成本感知 MLP、两场异构融合）、六个零重训格
  （``reports/indep_ai/phase26_slow/runs/``）与 ``K_SLOW`` 判定；
* Track 3：五场无监督统计套利与最佳场的 Regime 叠加格（``reports/stat_arb/``）与 ``K_STATARB`` 判定；
* Track 4：完整 5 年的 ``T3_ASVOL`` / ``Q1_GUARD`` 原型 / ``Q_v2`` 与条件触发的 ``Q_v3`` 联合运行（``reports/joint/p26_*``）、容量审计。

读任何汇总之前先核登记（配置快照的键、规则、窗口与封存）；带日收益序列的档逐档由日收益重算指标。判决全部是纯函数：三个独立门槛
（``K_CARRY26`` / ``K_SLOW`` / ``K_STATARB``）的复核、联合账户 ``Q_v3`` 的五条晋级门禁与最新 DSR 试验池的 ``N_eff``。
条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝生成报告。

入口 ``scripts/compare_phase26.py``；产出 ``reports/joint/phase26_slow_statarb_carry/comparison.{md,json}``。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..carry import metrics as cm
from ..carry import pipeline as cpl
from ..config import DEV_SEALED_FROM, REPO_ROOT
from ..indep_ai import batch2_features as b2f
from ..indep_ai import cells as ce
from ..indep_ai import compare_p9 as c9
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p22 as c22
from ..indep_ai import compare_p23 as c23
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..indep_ai.report import jsonable
from ..judge import metrics as mt
from ..stat_arb import backtester as sbt
from ..stat_arb import pipeline as spl
from . import compare_p24 as c24
from . import compare_p25 as c25
from . import quad_p24 as q24
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "OUT_DIR", "STAGE", "build_carry26", "build_p26_report", "capacity_audit", "capacity_object", "carry_inputs26", "check_ai_input26", "check_joint_run26", "check_rule_run26",
    "joint_specs26", "k_carry26_verdict", "leg_fills", "load_statarb_summary", "p26_answers", "p26_decisions", "q3_plan26", "q_v3_promotion26", "registered_run26", "render_carry26_markdown",
    "book_check26", "capacity_existing", "quoted_match", "render_capacity_markdown", "render_p26_markdown", "render_statarb_markdown", "run_segments",
    "statarb_best_run", "statarb_trigger", "t3_daily", "trigger_consistency",
    "window_stats", "write_capacity_outputs", "write_carry26_outputs", "write_statarb_outputs",
]

STAGE = "阶段二十六 干净版 Carry 10% / 慢周期 72H·168H 异构 AI / PCA·OU 统计套利 / 5 年 Q_v2·Q_v3 大考与容量审计 · 横向对比"
OUT_DIR = "reports/joint/phase26_slow_statarb_carry"
MATRIX_PATH = "docs/phase26_matrix.yaml"
POOL_UNTIL = "阶段二十六"  # 第七项的试验池只计本阶段及更早入库的运行
BASE_TAG: str = c25.BASE_TAG
STRESS_TAG = "0.1500%"
MAKER_TAG = str(c25.MAKER_TAG)
GROUPS: tuple[str, ...] = c25.GROUPS
RECENT: str = c25.RECENT

_num, _pct, _int, _yes, _table = c25._num, c25._pct, c25._int, c25._yes, c25._table


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX_PATH).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Track 1：干净版 Carry 10% 的三段指标（口径 K26-2）与 K_CARRY26
# --------------------------------------------------------------------------------------
CARRY_DIR = "reports/carry"
CARRY26_RUNS: tuple[str, ...] = ("p25_carry_base_5y", "p26_carry_t15_econ10", "p26_carry_t20_econ10")
CARRY26_BASE = CARRY26_RUNS[0]
CARRY26_OUT = "reports/carry/phase26_carry_5y"
CARRY26_SEGMENTS_MD, CARRY26_SEGMENTS_JSON, CARRY26_TRIGGER = "segments.md", "segments.json", "trigger.json"
CARRY26_FILES: tuple[str, ...] = (CARRY26_SEGMENTS_MD, CARRY26_SEGMENTS_JSON, CARRY26_TRIGGER)
CARRY26_TRIGGER_RUN = "p26_q3_carry"
CARRY26_STAGES: dict[str, str] = {"p25_": cpl.STAGE_P25, "p26_": cpl.STAGE_P26}
# 任务书第 1 节引用的基准读数（登记第 0.1 节已对入库文件逐项核实）：重算结果与它们对不上即报错
CARRY26_BOOK = {"early_era": 0.1540, "recent_era": 0.0835, "full_5y": 0.2504, "cum_ret_015": 0.2359}
K_CARRY26_LIMITS: dict[str, Any] = {  # docs/phase26_matrix.yaml track1_clean_carry_5y.pass_gate_k_carry26 的逐字抄录（矩阵读不到时的缺省）
    "beat_base_early_cum_ret": True, "beat_base_recent_cum_ret": True, "min_full_5y_cum_ret_gain_pct": 2.5, "beat_base_015_stress": True,
    "max_5y_drawdown": 0.01, "min_5y_sharpe": 4.5, "max_stale_exits": 0, "max_emergency_basis_exits": 0, "min_margin_ratio": 0.27, "max_halvings_5y": 25,
}


def check_carry_run26(root: Path, run_id: str, summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场 5 年 Carry 的登记核对（任何一项不符即报错）：运行名 / 阶段（基准是阶段二十五、候选是阶段二十六）/ 仓库相对路径、完整 5 年窗、
    面板右端不晚于 2026-05-31 23:00 UTC、账务恒等式误差、全窗汇总的指标与日净值文件重算的一致。返回封存核验记录。"""
    label = f"Carry {run_id}"
    stage = CARRY26_STAGES.get(run_id[:4])
    if summary.get("run_id") != run_id or stage is None or summary.get("stage") != stage or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的登记阶段运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != c25.CARRY_WINDOW or int(window["n_days"]) != c25.CARRY_SEGMENTS[0][3]:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的完整 5 年窗")
    if datetime.fromisoformat(str(data["end"])) >= DEV_SEALED_FROM or datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    if str(data.get("source")) != "outputs/p25_dev_carry_5y_panels/panel":
        raise ValueError(f"{label} 的面板来源 {data.get('source')!r} 不是登记的纯开发窗导出面板（或没有写成仓库相对路径）")
    account = summary["account"]
    if account["max_balance_sheet_error"] > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的资产负债表恒等式最大误差 {account['max_balance_sheet_error']:.3e} 超过 {c24.IDENTITY_TOL:.0e}")
    nav = pl.read_csv(root / "outputs" / run_id / "daily_nav.csv")
    column = f"carry_{float(summary['cost']['fee_perp_one_way']):.4f}"
    daily = nav[column].to_numpy().astype(float)
    compounded = float(np.prod(1.0 + cm.daily_returns(daily, initial_equity=c25._carry_initial(root, run_id)))) - 1.0
    metrics = summary["metrics"]
    if abs(compounded - float(metrics["total_return"])) > c24.METRIC_TOL or nav.height != c25.CARRY_SEGMENTS[0][3]:
        raise ValueError(f"{label} 的全窗总收益 {metrics['total_return']!r} 与日净值文件复利的 {compounded!r} 对不上，或天数 {nav.height} 不是 1,918")
    return {"run_id": run_id, "stage": stage, "right_edge": str(data["end"]), "panel_end": str(window["panel_end"]), "source": str(data["source"]), "n_days": int(nav.height)}


def carry_inputs26(root: Path, *, seals: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """基准与两场候选的三段指标（各成本档的逐小时账本按段起点重新基化，算法与阶段二十五逐字相同）：每场每段每档一行，基准档另带现货利用率、
    保证金率与退出原因；基准的重算读数须与任务书引用值在 0.005 个百分点内一致。``seals`` 给出时逐场追加封存核验记录。"""
    out: dict[str, Any] = {}
    for run_id in CARRY26_RUNS:
        summary = ec._read_summary(root / CARRY_DIR / run_id / "summary.json")
        check = check_carry_run26(root, run_id, summary)
        base_tag = c25.carry_tag(summary["cost"]["fee_perp_one_way"])
        ledgers = c25.carry_tier_ledgers(root, run_id, summary)
        last_hours = [str(ledger["timestamp"][-1])[:10] for ledger in ledgers.values()]
        if any(day > str(summary["window"]["oos_end"])[:10] or day > c9.P13_DEV_END for day in last_hours) or not all(ledger.height for ledger in ledgers.values()):
            raise ValueError(f"Carry {run_id} 的账本右端 {last_hours} 越过样本外窗右端或封存起点")
        if seals is not None:
            seals.append({"label": f"Carry {run_id}", "right_edge": str(summary["data"]["end"]), "n_series": len(ledgers), "max_end": max(last_hours)})
        trades = pl.read_csv(root / "outputs" / run_id / "trades.csv")
        initial = c25._carry_initial(root, run_id)
        rows: dict[str, Any] = {}
        for name, start, end, n_days in c25.CARRY_SEGMENTS:
            first = start == str(summary["window"]["oos_start"])[:10]
            tiers = {
                tag: c25.carry_segment(ledger, start, end, initial=initial if first else None, trades=trades if tag == base_tag else None)
                for tag, ledger in ledgers.items()
            }
            if any(block["n_days"] != n_days for block in tiers.values()):
                raise ValueError(f"Carry {run_id} 的 {name} 段天数 {[block['n_days'] for block in tiers.values()]} 不是登记的 {n_days} 天")
            if any(not np.isfinite(block[key]) for block in tiers.values() for key in ("total_return", "sharpe", "max_drawdown")):
                raise ValueError(f"Carry {run_id} 的 {name} 段有非有限指标")
            rows[name] = {"tiers": tiers, "base": tiers[base_tag]}
        out[run_id] = {
            "config_line": summary["config_line"], "segments": rows, "check": check,
            "full_window": {key: summary["metrics"].get(key) for key in ("total_return", "ann_return", "sharpe", "max_drawdown")},
            "account": {key: summary["account"].get(key) for key in ("min_margin_ratio", "avg_spot_utilization", "max_spot_utilization", "max_perp_gross_leverage", "n_halvings", "margin_guard_hours")},
            "universe": {key: summary["window"].get(key) for key in ("pool_size_min", "pool_size_median", "pool_size_max", "n_pairs_traded")},
        }
    base = out[CARRY26_BASE]["segments"]
    for name, key in (("early_era", "early_era"), ("recent_era", "recent_era"), ("full_5y", "full_5y")):
        got = base[name]["base"]["total_return"]
        if abs(got - CARRY26_BOOK[key]) > 5e-5:
            raise ValueError(f"基准 {CARRY26_BASE} 的 {name} 段累计净收益重算值 {got!r} 与任务书引用值 {CARRY26_BOOK[key]!r} 对不上")
    got = base["full_5y"]["tiers"][STRESS_TAG]["total_return"]
    if abs(got - CARRY26_BOOK["cum_ret_015"]) > 5e-5:
        raise ValueError(f"基准 {CARRY26_BASE} 的 0.15% 档 5 年累计净收益重算值 {got!r} 与任务书引用值 {CARRY26_BOOK['cum_ret_015']!r} 对不上")
    return {"segments": [dict(zip(("name", "start", "end", "n_days"), item, strict=True)) for item in c25.CARRY_SEGMENTS], "labels": dict(c25.CARRY_SEGMENT_LABELS), "runs": out}


def k_carry26_verdict(data: Mapping[str, Any], matrix: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``K_CARRY26``（规格书第 1 节，纯函数）：两个候选各对基准 ``p25_carry_base_5y`` 核五条；都过时取完整 5 年累计净收益更高者为 ``Track1_best``。"""
    limits = dict(matrix["track1_clean_carry_5y"]["pass_gate_k_carry26"]) if matrix is not None else dict(K_CARRY26_LIMITS)
    runs = data["runs"]
    base = runs[CARRY26_BASE]
    candidates: dict[str, Any] = {}
    for run_id in runs:
        if run_id == CARRY26_BASE:
            continue
        mine = runs[run_id]["segments"]
        theirs = base["segments"]
        values = {
            "early_cum_ret": mine["early_era"]["base"]["total_return"], "base_early_cum_ret": theirs["early_era"]["base"]["total_return"],
            "recent_cum_ret": mine["recent_era"]["base"]["total_return"], "base_recent_cum_ret": theirs["recent_era"]["base"]["total_return"],
            "full_cum_ret": mine["full_5y"]["base"]["total_return"], "base_full_cum_ret": theirs["full_5y"]["base"]["total_return"],
            "full_sharpe": mine["full_5y"]["base"]["sharpe"], "full_max_drawdown": mine["full_5y"]["base"]["max_drawdown"],
            "min_margin_ratio": mine["full_5y"]["base"]["min_margin_ratio"], "base_min_margin_ratio": theirs["full_5y"]["base"]["min_margin_ratio"],
            "cum_ret_015": mine["full_5y"]["tiers"][STRESS_TAG]["total_return"], "base_cum_ret_015": theirs["full_5y"]["tiers"][STRESS_TAG]["total_return"],
            "n_exit_stale": int(mine["full_5y"]["base"].get("n_exit_stale") or 0), "n_exit_basis": int(mine["full_5y"]["base"].get("n_exit_basis") or 0),
            "n_halvings": int(mine["full_5y"]["base"]["n_halvings"]),
        }
        values["full_cum_ret_gain"] = values["full_cum_ret"] - values["base_full_cum_ret"]
        checks = {
            "beat_base_early_cum_ret": values["early_cum_ret"] > values["base_early_cum_ret"],
            "beat_base_recent_cum_ret": values["recent_cum_ret"] > values["base_recent_cum_ret"],
            "gain_and_stress": values["full_cum_ret_gain"] >= float(limits["min_full_5y_cum_ret_gain_pct"]) / 100.0 and values["cum_ret_015"] > values["base_cum_ret_015"],
            "drawdown_sharpe_exits": abs(float(values["full_max_drawdown"])) <= float(limits["max_5y_drawdown"]) and values["full_sharpe"] >= float(limits["min_5y_sharpe"])
            and values["n_exit_stale"] <= int(limits["max_stale_exits"]) and values["n_exit_basis"] <= int(limits["max_emergency_basis_exits"]),
            "margin_and_halvings": values["min_margin_ratio"] is not None and values["min_margin_ratio"] >= float(limits["min_margin_ratio"])
            and values["n_halvings"] <= int(limits["max_halvings_5y"]),
        }
        candidates[run_id] = {"values": values, "checks": checks, "passed": all(checks.values()), "failed": [key for key, ok in checks.items() if not ok]}
    passed = [run_id for run_id, block in candidates.items() if block["passed"]]
    best = max(passed, key=lambda run_id: (candidates[run_id]["values"]["full_cum_ret"], -list(candidates).index(run_id))) if passed else None
    return {
        "stage": STAGE, "gate": "K_CARRY26", "base": CARRY26_BASE, "thresholds": limits, "candidates": candidates, "passed": bool(best), "track1_best": best,
        "trigger_run": CARRY26_TRIGGER_RUN,
        "rule": "五条同时满足才算过线（两者都过时取 5 年累计净收益更高者）；未过线时联合运行 p26_q3_carry 严禁补跑。取数口径见登记 K26-2",
        "conventions": {"segments": "各成本档的逐小时账本按段起点重新基化（与阶段二十五 K25-10 同一算法）", "margin": "完整 5 年基准档段内持仓小时的最低期货保证金率",
                        "exits": "缺线强平 / 紧急基差退出按平仓时刻落在 5 年窗内计数（基准档的逐配对记录）", "halvings": "逐小时的保证金减半次数求和"},
    }


def carry26_failure_labels(block: Mapping[str, Any], limits: Mapping[str, Any]) -> list[str]:
    """一个候选没有过的那几条，写成带取值的中文（只给横向对比报告用）。"""
    value = block["values"]
    labels = {
        "beat_base_early_cum_ret": f"早期段累计净收益 {_pct(value['early_cum_ret'], signed=True)} 没有高于基准 {_pct(value['base_early_cum_ret'], signed=True)}",
        "beat_base_recent_cum_ret": f"近期段累计净收益 {_pct(value['recent_cum_ret'], signed=True)} 没有高于基准 {_pct(value['base_recent_cum_ret'], signed=True)}",
        "gain_and_stress": f"5 年提升 {_pct(value['full_cum_ret_gain'], signed=True)}（门槛 +{float(limits['min_full_5y_cum_ret_gain_pct']):.1f}%）或 0.15% 档 {_pct(value['cum_ret_015'], signed=True)} 对 {_pct(value['base_cum_ret_015'], signed=True)} 不过线",
        "drawdown_sharpe_exits": f"5 年回撤 {_pct(value['full_max_drawdown'])} / 净夏普 {_num(value['full_sharpe'])} / 缺线强平 {value['n_exit_stale']} / 紧急基差退出 {value['n_exit_basis']} 不过线",
        "margin_and_halvings": f"最低保证金率 {_pct(value['min_margin_ratio'])}（门槛 {float(limits['min_margin_ratio']):.0%}）或减半 {value['n_halvings']} 次（上限 {int(limits['max_halvings_5y'])}）不过线",
    }
    return [labels[key] for key in block["failed"]]


def render_carry26_markdown(data: Mapping[str, Any], trigger: Mapping[str, Any], *, title: bool = True) -> list[str]:
    """Track 1 的三段指标与 K_CARRY26 判定（``segments.md``；全部由 ``data`` / ``trigger`` 插值）。``title=False`` 时不写一级标题（嵌进横向对比时用）。"""
    limits = trigger["thresholds"]
    lines = [f"# 阶段二十六 Track 1 · 干净版 Carry 10% 成本回本线 · 三段指标与 {trigger['gate']} 判定", ""] if title else []
    lines += [
        f"- 基准：`{CARRY26_BASE}`（现役 T3_ASVOL 原配 Carry，完整 5 年窗）；候选：" + "、".join(f"`{run_id}`" for run_id in trigger["candidates"]),
        "- 窗口：完整 5 年 2021-03-01 ~ 2026-05-31（1,918 天）= 早期牛熊段 1,005 天 + 近期开发段 913 天；面板 `outputs/p25_dev_carry_5y_panels`"
        "（2020-07-01 ~ 2026-05-31 23:00 UTC，封存盲测集一个字节都没有读）",
        "- 口径（K26-2）：各成本档的逐小时账本按段起点重新基化，累计净收益 = 段末权益 / 段初权益 − 1；最低保证金率取段内持仓小时；"
        "缺线强平 / 紧急基差退出按平仓时刻落在段内计数（基准档）；保证金减半次数对逐小时计数求和。",
        f"- **{trigger['gate']}：{'过线，Track1_best = ' + str(trigger['track1_best']) if trigger['passed'] else '不过线'}**"
        + (f"（触发条件联合运行 `{trigger['trigger_run']}`）" if trigger["passed"] else f"（`{trigger['trigger_run']}` 不跑）") + "。",
        "",
    ]
    header = ("运行", "段", "天数", "净夏普", "年化收益", "累计净收益", "日线最大回撤", "平均现货利用率", "最低保证金率", "紧急基差退出", "缺线强平退出", "保证金减半次数")
    rows = []
    for run_id, block in data["runs"].items():
        for item in data["segments"]:
            name, base = item["name"], block["segments"][item["name"]]["base"]
            rows.append((
                f"`{run_id}`" if name == "full_5y" else "", data["labels"][name], _int(base.get("n_days")), _num(base.get("sharpe")), _pct(base.get("ann_return")),
                _pct(base.get("total_return"), signed=True), _pct(base.get("max_drawdown")), _pct(base.get("avg_spot_utilization")), _pct(base.get("min_margin_ratio")),
                _int(base.get("n_exit_basis")), _int(base.get("n_exit_stale")), _int(base.get("n_halvings")),
            ))
    lines += _table(header, rows)
    lines += ["", "各成本档的累计净收益（同一段起点重新基化）：", ""]
    tags = sorted(next(iter(data["runs"].values()))["segments"]["full_5y"]["tiers"], key=lambda tag: float(tag.rstrip("%")) / 100.0)
    rows = [
        [f"`{run_id}`" if item["name"] == "full_5y" else "", data["labels"][item["name"]], *[_pct(block["segments"][item["name"]]["tiers"][tag]["total_return"], signed=True) for tag in tags]]
        for run_id, block in data["runs"].items() for item in data["segments"]
    ]
    lines += _table(("运行", "段", *tags), rows, left=2)
    lines += ["", f"## {trigger['gate']}（候选相对 `{CARRY26_BASE}`，五条全满足才算过线）", ""]
    rows = []
    for run_id, block in trigger["candidates"].items():
        value = block["values"]
        rows.append((
            f"`{run_id}`",
            f"{_pct(value['early_cum_ret'], signed=True)} 对 {_pct(value['base_early_cum_ret'], signed=True)}（{_yes(block['checks']['beat_base_early_cum_ret'])}）",
            f"{_pct(value['recent_cum_ret'], signed=True)} 对 {_pct(value['base_recent_cum_ret'], signed=True)}（{_yes(block['checks']['beat_base_recent_cum_ret'])}）",
            f"提升 {_pct(value['full_cum_ret_gain'], signed=True)}（≥ +{float(limits['min_full_5y_cum_ret_gain_pct']):.1f}%）且 0.15% 档 {_pct(value['cum_ret_015'], signed=True)}"
            f" 对 {_pct(value['base_cum_ret_015'], signed=True)}（{_yes(block['checks']['gain_and_stress'])}）",
            f"回撤 {_pct(value['full_max_drawdown'])}（≤ {float(limits['max_5y_drawdown']):.1%}）/ 夏普 {_num(value['full_sharpe'])}（≥ {float(limits['min_5y_sharpe']):.1f}）"
            f"/ 缺线 {_int(value['n_exit_stale'])} / 基差 {_int(value['n_exit_basis'])}（{_yes(block['checks']['drawdown_sharpe_exits'])}）",
            f"保证金率 {_pct(value['min_margin_ratio'])}（≥ {float(limits['min_margin_ratio']):.0%}）/ 减半 {_int(value['n_halvings'])}（≤ {int(limits['max_halvings_5y'])}）"
            f"（{_yes(block['checks']['margin_and_halvings'])}）",
            "过线" if block["passed"] else "不过线",
        ))
    lines += _table(
        ("运行", "① 早期段", "② 近期段", "③ 5 年提升与 0.15% 档", "④ 回撤 / 夏普 / 退出", "⑤ 保证金率 / 减半", "判定"), rows,
    )
    lines += [""]
    return lines


def write_carry26_outputs(root: Path, data: Mapping[str, Any], trigger: Mapping[str, Any]) -> list[Path]:
    """落盘 Track 1 的三段指标与触发判定（只写一次；三个文件里有任何一个已经存在即拒绝覆写）。"""
    folder = root / CARRY26_OUT
    existing = [name for name in CARRY26_FILES if (folder / name).exists()]
    if existing:
        raise FileExistsError(f"{CARRY26_OUT} 里已经有 {existing}：三段指标与触发判定只写一次")
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in (
        (CARRY26_SEGMENTS_MD, "\n".join(render_carry26_markdown(data, trigger)) + "\n"),
        (CARRY26_SEGMENTS_JSON, json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n"),
        (CARRY26_TRIGGER, json.dumps(jsonable(trigger), ensure_ascii=False, indent=2) + "\n"),
    ):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


def build_carry26(root: Path, *, seals: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """三段指标与 K_CARRY26 判定（不落盘）。"""
    data = carry_inputs26(root, seals=seals)
    return data, k_carry26_verdict(data, load_matrix(root))


# --------------------------------------------------------------------------------------
# Track 3：无监督统计套利的读数核验、最佳场选取与 K_STATARB（口径 K26-8）
# --------------------------------------------------------------------------------------
STATARB_DIR = "reports/stat_arb"
STATARB_SECTION = "track3_pca_statarb"
STATARB_OUT = "reports/stat_arb/phase26_statarb"
STATARB_RUNS_DIR = f"{STATARB_OUT}/runs"
STATARB_BEST_PLACEHOLDER = "statarb_best_run"
STATARB_BEST_CELL = "p26_statarb_best_reg"
STATARB_TRIGGER_RUN = "p26_q3_statarb"
STATARB_MD, STATARB_TRIGGER = "statarb.md", "trigger.json"
STATARB_FILES: tuple[str, ...] = (STATARB_MD, STATARB_TRIGGER)
STATARB_RECENT_START = "2023-12-01"
STATARB_PANEL = "outputs/p13a_dev_panels/panel"
STATARB_WINDOW: tuple[str, str] = ("2021-03-01T00:00:00+00:00", "2026-05-31T23:00:00+00:00")
K_STATARB_LIMITS: dict[str, Any] = {  # docs/phase26_matrix.yaml track3_pca_statarb.pass_gate_k_statarb 的逐字抄录（矩阵读不到时的缺省）
    "min_sharpe_008_5y": 0.85, "min_sharpe_008_recent": 0.7, "max_drawdown_5y": 0.18, "min_sharpe_015_5y": 0.55, "max_ann_turnover": 80.0,
    "max_abs_corr_vs_regime_d": 0.3, "max_abs_corr_vs_t3": 0.3,
}


def statarb_run_order(matrix: Mapping[str, Any] | None = None) -> list[str]:
    if matrix is None:
        matrix = load_matrix(REPO_ROOT)
    return [str(item["id"]) for item in matrix[STATARB_SECTION]["mandatory_runs"]]


def load_statarb_summary(root: Path, name: str, *, cell: bool = False) -> dict[str, Any]:
    """一场统计套利（或 Regime 叠加格）的登记核对（任何一项不符即报错）：运行名 / 阶段 / 格代号、完整 5 年窗、面板右端不晚于 2026-05-31 23:00 UTC、
    面板来源、每一档的账务恒等式误差、带日收益序列的每一档由日收益重算净夏普与累计净收益。"""
    path = root / (STATARB_RUNS_DIR if cell else STATARB_DIR) / name / "summary.json"
    summary = ec._read_summary(path)
    label = f"统计套利 {name}"
    if summary.get("run_id") != name or summary.get("stage") != spl.STAGE or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {name} 的登记阶段运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    if bool(summary.get("cell")) != cell or (cell and summary.get("cell") != name):
        raise ValueError(f"{label} 的格代号 {summary.get('cell')!r} 与读取方式（{'格' if cell else '必跑运行'}）不一致")
    if (cell and summary.get("regime") is None) or (not cell and summary.get("regime") is not None):
        raise ValueError(f"{label} 的 Regime 记录与读取方式不一致（{'格必须带 Regime' if cell else '必跑运行不带 Regime'}）")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != STATARB_WINDOW or int(window["n_days"]) != c25.CARRY_SEGMENTS[0][3]:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的完整 5 年窗")
    if datetime.fromisoformat(str(data["end"])) >= DEV_SEALED_FROM or datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    if str(data.get("source")) != STATARB_PANEL:
        raise ValueError(f"{label} 的面板来源 {data.get('source')!r} 不是登记的开发面板（或没有写成仓库相对路径）")
    tolerance = float(summary["identity_tolerance"])
    for tag, block in summary["levels"].items():
        if float(block["identity_error"]) > tolerance:
            raise ValueError(f"{label} 的 {tag} 档账务恒等式误差 {block['identity_error']:.3e} 超过 {tolerance:.0e}")
        dates, returns = list(block["daily_dates"]), np.asarray(block["daily_returns"], dtype=float)
        if len(dates) != c25.CARRY_SEGMENTS[0][3] or dates[0] != STATARB_WINDOW[0][:10] or dates[-1] > c9.P13_DEV_END or returns.size != len(dates):
            raise ValueError(f"{label} 的 {tag} 档日收益序列不是开发窗内的完整 1,918 天（首 {dates[:1]} 末 {dates[-1:]}，{len(dates)} 天）")
        sharpe, total = sbt.sharpe_of(returns), float(np.prod(1.0 + returns)) - 1.0
        if abs(sharpe - float(block["metrics"]["sharpe"])) > c24.METRIC_TOL or abs(total - float(block["metrics"]["total_return"])) > c24.METRIC_TOL:
            raise ValueError(f"{label} 的 {tag} 档净夏普 {block['metrics']['sharpe']!r} / 累计净收益 {block['metrics']['total_return']!r} 与日收益重算的 {sharpe!r} / {total!r} 对不上")
    return summary


def statarb_best_run(root: Path, matrix: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """口径 K26-8：``statarb_best_run`` = 5 场必跑运行里 5 年 0.08% 档净夏普的机械最大者（Regime 叠加格的来源；同分取登记顺序靠前的）。"""
    order = statarb_run_order(matrix)
    scored = {run: float(load_statarb_summary(root, run)["levels"][BASE_TAG]["metrics"]["sharpe"]) for run in order}
    return {"placeholder": STATARB_BEST_PLACEHOLDER, "run": max(order, key=lambda run: (scored[run], -order.index(run))), "order": order, "scored": scored}


def statarb_daily(summary: Mapping[str, Any], tag: str) -> tuple[list[str], np.ndarray]:
    block = summary["levels"][tag]
    return list(block["daily_dates"]), np.asarray(block["daily_returns"], dtype=float)


def _aligned_corr(dates: Sequence[str], returns: np.ndarray, other_dates: Sequence[str], other_returns: np.ndarray, *, start: str | None, label: str) -> float:
    """两条日收益序列在 ``start`` 起重叠窗上的 Pearson 相关：重叠窗 = 两条完整日历序列在 ``start`` 之后共同覆盖的连续日期
    （起点取两者较晚的那一天）；日期向量必须完全相同（严禁事后取交集拼凑）。"""
    first = 0 if start is None else next((k for k, day in enumerate(dates) if day >= start), len(dates))
    first_other = 0 if start is None else next((k for k, day in enumerate(other_dates) if day >= start), len(other_dates))
    if first >= len(dates) or first_other >= len(other_dates):
        raise ValueError(f"{label}：{start} 起没有重叠的日收益")
    day = max(dates[first], other_dates[first_other])
    first = next((k for k, item in enumerate(dates) if item >= day), len(dates))
    first_other = next((k for k, item in enumerate(other_dates) if item >= day), len(other_dates))
    if first >= len(dates) or first_other >= len(other_dates):
        raise ValueError(f"{label}：两条日收益序列没有重叠的日收益（较晚的起点 {day} 不在另一条序列里）")
    mine, theirs = dates[first:], other_dates[first_other:]
    if mine != theirs or not mine:
        raise ValueError(f"{label}：日收益的日期向量与参照对不上（{len(mine)} 对 {len(theirs)} 天），无法逐日对齐")
    return abs(float(np.corrcoef(returns[first:], other_returns[first_other:])[0, 1]))


def statarb_trigger(root: Path, matrix: Mapping[str, Any] | None = None, *, seals: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """``K_STATARB``（规格书第 3.5 节，只读）：候选集 = 5 场必跑运行 + ``p26_statarb_best_reg`` 格（6 个），七条同时满足才算过线；
    ``Track3_best`` = 过线者里 5 年 0.08% 档净夏普最高者。参照 ``p23_ref_t3_dev`` 缺证时对 T3 的那一条暂停判定、不记通过。"""
    matrix = load_matrix(root) if matrix is None else matrix
    gate = matrix[STATARB_SECTION]["pass_gate_k_statarb"]
    best = statarb_best_run(root, matrix)
    registered = matrix[STATARB_SECTION]["mandatory_cells"]
    if len(registered) != 1 or str(registered[0]["id"]) != STATARB_BEST_CELL or str(registered[0]["source"]) != STATARB_BEST_PLACEHOLDER:
        raise ValueError(f"track3_pca_statarb 的 mandatory_cells 登记变了：期望恰好一格 {STATARB_BEST_CELL}（来源 {STATARB_BEST_PLACEHOLDER}），得到 {registered!r}")
    reference = ec._read_summary(root / ce.P23_RUNS_DIR / ce.P25_REGIME_D_RUN / "summary.json")
    t3, t3_evidence = c23.rule_reference(root)
    t3_days = [day for day in t3["dates"] if day >= STATARB_RECENT_START] if t3 is not None else []
    t3_overlap = {"start": t3_days[0], "end": t3_days[-1], "n_days": len(t3_days)} if t3_days else None  # 参照从 2023-12-02 起才有日收益（首日没有前值）
    candidates: dict[str, Any] = {}
    for name in [*best["order"], STATARB_BEST_CELL]:
        cell = name == STATARB_BEST_CELL
        summary = load_statarb_summary(root, name, cell=cell)
        base = summary["levels"][BASE_TAG]
        dates, returns = statarb_daily(summary, BASE_TAG)
        if cell and (summary.get("source_run") != best["run"] or summary["regime"]["code"] != b2f.REGIME_MODE_LABELS[b2f.REGIME_DEFENSIVE]):
            raise ValueError(f"{STATARB_BEST_CELL} 的来源运行 {summary.get('source_run')!r} / Regime {summary['regime']['code']!r} 与登记（{best['run']} / R0_DEF）不一致")
        correlations = []
        for group in GROUPS:
            other_dates, other_returns = statarb_daily(reference["groups"][group], BASE_TAG)
            correlations.append(_aligned_corr(dates, returns, other_dates, other_returns, start=None, label=f"{name} 对 REGIME_D 组 {group}"))
        if seals is not None:
            seals.append({"label": f"统计套利 {name}", "right_edge": str(summary["data"]["end"]), "n_series": len(summary["levels"]), "max_end": dates[-1]})
        values: dict[str, Any] = {
            "sharpe_008_5y": float(base["metrics"]["sharpe"]),
            "sharpe_008_recent": float(base["segments"]["recent_era"]["sharpe"]),
            "max_drawdown_5y": abs(float(base["metrics"]["max_drawdown"])),
            "sharpe_015_5y": float(summary["levels"][STRESS_TAG]["metrics"]["sharpe"]),
            "ann_turnover": float(base["turnover"]["annual_one_way_turnover"]),
            "abs_corr_vs_regime_d": float(np.median(correlations)),
            "abs_corr_vs_t3": None if t3 is None else _aligned_corr(dates, returns, t3["dates"], np.asarray(t3["returns"], dtype=float), start=STATARB_RECENT_START, label=f"{name} 对 T3"),
        }
        suspended = t3 is None
        checks = {
            "sharpe_008_5y": values["sharpe_008_5y"] >= float(gate["min_sharpe_008_5y"]),
            "sharpe_008_recent": values["sharpe_008_recent"] >= float(gate["min_sharpe_008_recent"]),
            "max_drawdown_5y": values["max_drawdown_5y"] <= float(gate["max_drawdown_5y"]),
            "sharpe_015_5y": values["sharpe_015_5y"] >= float(gate["min_sharpe_015_5y"]),
            "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
            "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"]),
            "abs_corr_vs_t3": None if suspended else values["abs_corr_vs_t3"] <= float(gate["max_abs_corr_vs_t3"]),
        }
        failed = [key for key, ok in checks.items() if ok is False]
        candidates[name] = {
            "kind": "cell" if cell else "run", "source": str(summary.get("source_run") or name), "mode": str(summary["regime"]["code"]) if cell else "off",
            "signals": summary["signals"]["kind"], "n_components": summary["signals"]["n_components"],
            "signal_label": str(summary["signals"]["kind"]) + ("" if summary["signals"]["n_components"] is None else f"（K = {summary['signals']['n_components']}）"),
            "decision_hours": int(summary["trading"]["decision_hours"]),
            "total_return_008_5y": float(base["metrics"]["total_return"]), "recent_total_return_008": float(base["segments"]["recent_era"]["total_return"]),
            "corr_vs_regime_d_by_group": dict(zip(GROUPS, correlations, strict=True)), **values,
            "checks": checks, "failed": failed, "suspended": suspended, "passed": not failed and not suspended,
        }
    passed = [name for name, item in candidates.items() if item["passed"]]
    track3_best = max(passed, key=lambda name: (candidates[name]["sharpe_008_5y"], -list(candidates).index(name))) if passed else None
    return {
        "stage": STAGE, "track": "statarb", "gate": "K_STATARB", "base_tag": BASE_TAG, "thresholds": gate,
        "best_run": {key: best[key] for key in ("placeholder", "run", "order", "scored")}, "best_cell": STATARB_BEST_CELL,
        "candidates": candidates, "n_passed": len(passed), "passed": track3_best is not None, "track3_best": track3_best, "trigger_run": STATARB_TRIGGER_RUN,
        "rule": "七条同时满足才算过线；Track3_best = 过线者里 5 年 0.08% 档净夏普最高者；都不满足则 K_STATARB 不过线，联合运行 p26_q3_statarb 与 p26_q3_full 严禁补跑、Q_v3 不挂统计套利腿",
        "conventions": {
            "ledger": "统计套利每档只有一条账本（没有种子组），净夏普 / 回撤 / 换手都取该档的 5 年全期；回撤取日线最大回撤的绝对值",
            "recent": f"近期段 = {STATARB_RECENT_START} ~ 2026-05-31 的日收益按段起点重新基化后的净夏普",
            "corr_regime_d": f"对 {ce.P25_REGIME_D_RUN} 的 {BASE_TAG} 档日收益按集成组配对、21 折全窗 Pearson 相关，三个配对的 |ρ| 取中位数",
            "corr_t3": f"对 {c9.P23_RULE_RUN} 的日收益在两个序列重叠的近期窗（{STATARB_RECENT_START} ~ 2026-05-31）上的 |ρ|；参照缺证时该条暂停判定、不记通过",
        },
        "evidence": {"rule_reference": {key: t3_evidence[key] for key in ("status", "reason", "label")}, "t3_source": None if t3 is None else t3["source"], "t3_overlap": t3_overlap},
    }


def render_statarb_markdown(trigger: Mapping[str, Any], *, title: bool = True) -> list[str]:
    """Track 3 的候选表与 K_STATARB 判定（``statarb.md``；全部由 ``trigger`` 插值）。``title=False`` 时不写一级标题（嵌进横向对比时用）。"""
    limits = trigger["thresholds"]
    candidates = trigger["candidates"]
    lines = [*([f"# 阶段二十六 Track 3 · 无监督 PCA / OU 统计套利 · {trigger['gate']} 判定", ""] if title else []),
        "- 候选：" + "、".join(f"`{name}`" for name in candidates) + f"；`statarb_best_run` = `{trigger['best_run']['run']}`（5 场里 5 年 0.08% 档净夏普最高的一场，Regime 叠加格的来源）",
        "- 窗口：完整 5 年 2021-03-01 ~ 2026-05-31（1,918 天）；月度成熟 Top-20 永续池；面板 `outputs/p13a_dev_panels/panel`（封存盲测集一个字节都没有读）",
        "- 口径（K26-8）：每档只有一条账本（没有种子组）；净夏普 / 回撤 / 换手取该档的 5 年全期；近期段 = 2023-12-01 ~ 2026-05-31；"
        f"对 `{ce.P25_REGIME_D_RUN}` 的 |ρ| 取三个集成组配对的中位数；对 `{c9.P23_RULE_RUN}` 取近期重叠窗。",
        f"- **{trigger['gate']}：{'过线，Track3_best = ' + str(trigger['track3_best']) if trigger['passed'] else '不过线'}**"
        + (f"（触发条件联合运行 `{trigger['trigger_run']}`）" if trigger["passed"] else f"（`{trigger['trigger_run']}` 不跑，Q_v3 不挂统计套利腿）") + "。",
        "",
    ]
    rows = []
    for name, item in candidates.items():
        rows.append((
            f"`{name}`" + ("（格）" if item["kind"] == "cell" else ""), item["signal_label"], f"{item['decision_hours']}H",
            _num(item["sharpe_008_5y"]), _num(item["sharpe_008_recent"]), _pct(-item["max_drawdown_5y"]), _num(item["sharpe_015_5y"]), f"{_num(item['ann_turnover'], 1)}×",
            _num(item["abs_corr_vs_regime_d"]), "缺证" if item["abs_corr_vs_t3"] is None else _num(item["abs_corr_vs_t3"]),
            f"{_int(sum(value is True for value in item['checks'].values()))} / {sum(value is not None for value in item['checks'].values())}"
            + ("（T3 那条暂停）" if item["suspended"] else ""), "过线" if item["passed"] else "不过线",
        ))
    lines += _table(
        ("候选", "信号", "决策", "净夏普 0.08%（5 年）", "净夏普 0.08%（近期）", "日线最大回撤（5 年）", "净夏普 0.15%（5 年）", "年化单边换手", "相关系数绝对值 对 REGIME_D", "相关系数绝对值 对 T3", "过线条数", "判定"),
        rows, left=3,
    )
    lines += [
        "",
        f"门槛：净夏普 0.08%（5 年）≥ {float(limits['min_sharpe_008_5y']):.2f}、近期 ≥ {float(limits['min_sharpe_008_recent']):.2f}、日线最大回撤 ≤ {float(limits['max_drawdown_5y']):.0%}、"
        f"净夏普 0.15% ≥ {float(limits['min_sharpe_015_5y']):.2f}、年化单边换手 ≤ {float(limits['max_ann_turnover']):.0f}×、|ρ| 对 REGIME_D ≤ {float(limits['max_abs_corr_vs_regime_d']):.2f}、"
        f"|ρ| 对 T3 ≤ {float(limits['max_abs_corr_vs_t3']):.2f}；七条同时满足才算过线。", "",
    ]
    return lines


def write_statarb_outputs(root: Path, trigger: Mapping[str, Any]) -> list[Path]:
    """落盘 Track 3 的候选表与触发判定（只写一次；两个文件里有任何一个已经存在即拒绝覆写）。"""
    folder = root / STATARB_OUT
    existing = [name for name in STATARB_FILES if (folder / name).exists()]
    if existing:
        raise FileExistsError(f"{STATARB_OUT} 里已经有 {existing}：K_STATARB 判定只写一次")
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in (
        (STATARB_MD, "\n".join(render_statarb_markdown(trigger)) + "\n"),
        (STATARB_TRIGGER, json.dumps(jsonable(trigger), ensure_ascii=False, indent=2) + "\n"),
    ):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


# --------------------------------------------------------------------------------------
# Track 4C：资金容量与市场冲击审计（规格书 4.3，口径 K26-14；只读）
# --------------------------------------------------------------------------------------
CAP_TIERS: tuple[int, ...] = (1_000, 10_000, 100_000, 500_000, 1_000_000)
SQRT_IMPACT_COEF = 0.50
MAX_SHARPE_DECAY = 0.15
SIGMA_WINDOW_HOURS = 24
CAPACITY_BASELINE = "p24_q_regd_10_net"
CAPACITY_MD, CAPACITY_JSON = "capacity_audit.md", "capacity_audit.json"
PANEL_5Y = "outputs/p25_dev_carry_5y_panels"
MS_PER_HOUR, MS_PER_DAY = 3_600_000, 86_400_000
FILL_TS_FORMAT = "%Y-%m-%dT%H:%M:%S%.f%z"  # 联合层成交 / 逐笔记录的时间戳格式（polars 写出的带毫秒与 +0000 偏移）
LEG_LABELS: dict[str, str] = {"cta": "CTA", "carry_perp": "Carry 永续腿", "carry_spot": "Carry 现货腿", "oi": "OI_Rev", "ai": "AI 腿", "xai": "扩展 AI 腿"}
JOINT_DIR = "reports/joint"
MarketTable = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # (小时毫秒, 收盘价, 1H 成交额, 收盘价有效位)


def _epoch_ms(values: pl.Series) -> np.ndarray:
    return values.str.to_datetime(format=FILL_TS_FORMAT, time_unit="ms", time_zone="UTC").to_physical().to_numpy().astype(np.int64)


def _day_number(day: str) -> int:
    """``YYYY-MM-DD`` → 绝对 UTC 日序（1970-01-01 起算）。"""
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() // 86_400)


def leg_fills(root: Path, run_id: str, group: str, base_tag: str = BASE_TAG) -> pl.DataFrame:
    """一场联合运行在基准档、指定集成组的四条腿逐笔成交（初始净值单位）。CTA / OI_Rev 取逐笔记录的开仓与平仓（数量 × 成交价；期末未平仓的只有开仓；
    分批止盘没有记录成交时刻，出现即报错），Carry 取逐腿成交文件（现货腿一并计入），AI 腿取该集成组的成交文件（主腿与扩展腿）。
    返回 ``time_ms / leg / market / symbol / notional``（``notional`` 取绝对值）。"""
    folder = root / "outputs" / run_id
    tag = f"cost{base_tag.rstrip('%')}"
    frames: list[pl.DataFrame] = []

    def add(time: pl.Series, leg: str, market: str, symbol: pl.Series, notional: np.ndarray) -> None:
        frames.append(pl.DataFrame({
            "time_ms": _epoch_ms(time), "leg": pl.Series([leg] * time.len(), dtype=pl.String), "market": market,
            "symbol": symbol.cast(pl.String), "notional": np.abs(np.asarray(notional, dtype=float)),
        }))

    for name, leg in (("cta_trades.csv", "cta"), ("oi_trades.csv", "oi")):
        trades = pl.read_csv(folder / name)
        if "partial_tp_hit" in trades.columns and bool(trades["partial_tp_hit"].any()):
            raise ValueError(f"{run_id} 的 {name} 里有分批止盘的逐笔记录（成交时刻没有落盘），容量审计无法把平仓拆成两笔")
        qty = np.abs(trades["qty"].to_numpy().astype(float))
        if not np.allclose(qty * trades["entry_price"].to_numpy().astype(float), trades["notional"].to_numpy().astype(float), rtol=1e-9, atol=1e-12):
            raise ValueError(f"{run_id} 的 {name} 的 notional 列与 数量 × 开仓价 对不上")
        add(trades["entry_time"], leg, "perp", trades["symbol"], qty * trades["entry_price"].to_numpy())
        closed = ~trades["is_open"].to_numpy().astype(bool)
        add(trades["exit_time"].filter(closed), leg, "perp", trades["symbol"].filter(closed), (qty * trades["exit_price"].to_numpy())[closed])
    carry = pl.read_csv(folder / "carry_fills.csv")
    spot = (carry["leg"] == "spot").to_numpy().astype(bool)
    add(carry["time"].filter(~spot), "carry_perp", "perp", carry["perp_symbol"].filter(~spot), carry["notional"].filter(~spot).to_numpy())
    add(carry["time"].filter(spot), "carry_spot", "spot", carry["spot_symbol"].filter(spot), carry["notional"].filter(spot).to_numpy())
    main = f"{group}_ai_fills_{tag}.csv"
    for path in sorted(folder.glob(f"*{group}_ai_fills_{tag}.csv")):
        fills = pl.read_csv(path)
        add(fills["time"], "ai" if path.name == main else "xai", "perp", fills["symbol"], fills["notional"].to_numpy())
    if not frames:
        raise ValueError(f"{run_id} 在 {folder.as_posix()} 下没有任何成交文件")
    return pl.concat(frames).sort("time_ms")


def _market_tables(root: Path, fills: pl.DataFrame, seals: list[dict[str, Any]] | None) -> dict[str, dict[str, MarketTable]]:
    """成交涉及的 (标的, 小时) 在 5 年纯开发窗面板里的 1H 成交额与收盘价：按市场 → 标的 → ``(小时毫秒, 收盘价, 成交额, 有效位)``。
    读入前先断言整份面板的最大时刻早于封存起点；面板里找不到的标的如实留空。"""
    tables: dict[str, dict[str, MarketTable]] = {}
    for market in ("perp", "spot"):
        symbols = sorted(set(fills.filter(pl.col("market") == market)["symbol"].to_list()))
        if not symbols:
            tables[market] = {}
            continue
        column = "symbol" if market == "perp" else "spot_symbol"
        pattern = "year=*/month=*/data.parquet" if market == "perp" else "*/*/data.parquet"
        scan = pl.scan_parquet(str(root / PANEL_5Y / ("panel" if market == "perp" else "spot_panel") / pattern))
        latest = scan.select(pl.col("timestamp").max()).collect().item()
        if latest is None or latest.astimezone(UTC) >= DEV_SEALED_FROM:
            raise ValueError(f"容量审计的 {market} 面板最大时刻 {latest} 越过封存起点 {DEV_SEALED_FROM}")
        frame = scan.select(column, "timestamp", "close", "quote_volume").filter(pl.col(column).is_in(symbols)).sort("timestamp").collect()
        table: dict[str, MarketTable] = {}
        for (symbol,), part in frame.group_by(column, maintain_order=True):
            close = part["close"].to_numpy().astype(float)
            table[str(symbol)] = (
                part["timestamp"].to_physical().to_numpy().astype(np.int64), close, part["quote_volume"].to_numpy().astype(float), np.isfinite(close) & (close > 0.0),
            )
        if seals is not None:
            seals.append({
                "label": f"容量审计 {market} 面板", "right_edge": latest.isoformat(), "n_series": len(table),
                "n_symbols_not_in_panel": len(set(symbols) - set(table)),
            })
        tables[market] = table
    return tables


def _attach_market(fills: pl.DataFrame, tables: Mapping[str, Mapping[str, MarketTable]]) -> dict[str, np.ndarray]:
    """逐笔成交在成交小时的 1H 成交额 ``V`` 与前 24 根已闭合 1H 对数收益的样本标准差 ``sigma``（无效小时跳过；不足 2 笔收益记缺失）。"""
    n = fills.height
    times = fills["time_ms"].to_numpy()
    volume, sigma = np.full(n, np.nan), np.full(n, np.nan)
    symbol_all = np.asarray(fills["symbol"].to_list())
    market_all = np.asarray(fills["market"].to_list())
    for symbol in dict.fromkeys(fills["symbol"].to_list()):
        for market in ("perp", "spot"):
            rows = np.flatnonzero((symbol_all == symbol) & (market_all == market))
            if rows.size == 0 or symbol not in tables[market]:
                continue
            hours, close, quote_volume, valid = tables[market][symbol]
            for k in rows:
                index = int(np.searchsorted(hours, times[k]))
                if index >= hours.size or hours[index] != times[k]:
                    continue
                volume[k] = quote_volume[index]
                first = int(np.searchsorted(hours, times[k] - SIGMA_WINDOW_HOURS * MS_PER_HOUR))
                window = close[first:index][valid[first:index]]
                if window.size >= 3:
                    sigma[k] = float(np.std(np.diff(np.log(window)), ddof=1))
    return {"volume": volume, "sigma": sigma}


def _percentiles(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)), "max": float(values.max())}


def capacity_audit(root: Path, run_id: str, *, seals: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """一场联合运行的容量审计（只读；口径 K26-14）：账本取集成组里 0.08% 档净夏普居中的那一组（``median_unit``，并列取代号居中）的基准档，
    四条腿的成交全部计入；五档资金各算逐笔单量占成交小时 1H 市场成交额的比例、平方根冲击成本、年化冲击成本与扣冲击净夏普。"""
    summary = ec._read_summary(root / JOINT_DIR / run_id / "summary.json")
    if summary.get("run_id") != run_id or summary.get("smoke") is not False:
        raise ValueError(f"联合运行 {run_id} 的汇总不是 {run_id} 的正式运行（run_id {summary.get('run_id')!r}）")
    group = str(summary["median_unit"])
    level = summary["groups"][group]["levels"][BASE_TAG]
    dates = [str(day) for day in level["daily"]["dates"]]
    returns = np.asarray(level["daily"]["returns"], dtype=float)
    base_sharpe = float(mt.performance_metrics(returns, 365)["sharpe"])
    if abs(base_sharpe - float(level["metrics"]["sharpe"])) > c24.METRIC_TOL:
        raise ValueError(f"{run_id} 组 {group} 的 {BASE_TAG} 档净夏普 {level['metrics']['sharpe']!r} 与日收益重算的 {base_sharpe!r} 对不上")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))
    equity0 = float(snapshot["config"]["carry"]["account"]["initial_equity"])
    fills = leg_fills(root, run_id, group)
    market = _attach_market(fills, _market_tables(root, fills, seals))
    notional = fills["notional"].to_numpy()
    n_days = len(dates)
    day_index = fills["time_ms"].to_numpy() // MS_PER_DAY - _day_number(dates[0])
    if day_index.max() >= n_days or day_index.min() < 0:
        raise ValueError(f"{run_id} 的成交日期越出基准档日收益的日期向量 {dates[0]} ~ {dates[-1]}")
    volume, sigma = market["volume"], market["sigma"]
    volume_ok = np.isfinite(volume) & (volume > 0.0)
    sigma_ok = np.isfinite(sigma)
    both = volume_ok & sigma_ok
    by_leg: dict[str, dict[str, Any]] = {}
    for (leg,), part in fills.group_by("leg", maintain_order=True):
        by_leg[str(leg)] = {"n_fills": int(part.height), "notional": float(part["notional"].sum()), "label": LEG_LABELS.get(str(leg), str(leg))}
    years = n_days / 365.0
    tiers: list[dict[str, Any]] = []
    for capital in CAP_TIERS:
        size = np.where(volume_ok, notional * float(capital) / equity0, np.nan)
        participation = np.where(volume_ok, size / np.where(volume_ok, volume, 1.0), np.nan)
        impact = np.where(both, SQRT_IMPACT_COEF * np.where(sigma_ok, sigma, 0.0) * np.sqrt(np.where(np.isfinite(participation), participation, 0.0)), np.nan)
        cost = np.where(both, notional * impact, 0.0)
        day_cost = np.bincount(day_index[both], weights=cost[both], minlength=n_days)
        sharpe_net = float(mt.performance_metrics(returns - day_cost, 365)["sharpe"])
        known = np.isfinite(participation)
        missing_share = float(notional[~both].sum() / notional.sum()) if notional.sum() > 0 else None
        tiers.append({
            "capital_usd": int(capital), "n_fills": int(fills.height), "n_with_market_data": int(both.sum()), "notional_share_without_market_data": missing_share,
            "participation": _percentiles(participation[known]),
            "share_p_gt_1pct": float((participation[known] > 0.01).mean()) if known.any() else None,
            "share_p_gt_5pct": float((participation[known] > 0.05).mean()) if known.any() else None,
            "impact_cost_total": float(cost.sum()), "impact_cost_annual": float(cost.sum() / years),
            "sharpe_net": sharpe_net, "sharpe_decay": base_sharpe - sharpe_net, "within_decay_limit": bool(base_sharpe - sharpe_net <= MAX_SHARPE_DECAY),
        })
    passing = [item for item in tiers if item["within_decay_limit"]]
    failing = [item for item in tiers if not item["within_decay_limit"]]
    if not passing:
        cap: dict[str, Any] = {"capital_usd": None, "bracket": None, "note": f"最小一档 {CAP_TIERS[0]:,} U 的净夏普衰减已超过 {MAX_SHARPE_DECAY}：按本模型没有无衰减容量"}
    elif not failing:
        cap = {"capital_usd": None, "bracket": None, "note": f"最大一档 {CAP_TIERS[-1]:,} U 的净夏普衰减仍不超过 {MAX_SHARPE_DECAY}：按本模型容量不低于 {CAP_TIERS[-1]:,} U（未触顶）"}
    else:
        low, high = passing[-1], failing[0]
        share = (MAX_SHARPE_DECAY - low["sharpe_decay"]) / (high["sharpe_decay"] - low["sharpe_decay"])
        cap = {
            "capital_usd": float(10.0 ** (math.log10(low["capital_usd"]) + share * (math.log10(high["capital_usd"]) - math.log10(low["capital_usd"])))),
            "bracket": [low["capital_usd"], high["capital_usd"]],
            "note": f"最大一档 {low['capital_usd']:,} U 的净夏普衰减 {low['sharpe_decay']:.3f} 不超过 {MAX_SHARPE_DECAY}、相邻的 {high['capital_usd']:,} U 档为 {high['sharpe_decay']:.3f}；两档之间按资金的常用对数线性插值给出连续估计",
        }
    return {
        "stage": STAGE, "run_id": run_id, "group": group, "base_tag": BASE_TAG, "window": {"start": dates[0], "end": dates[-1], "n_days": n_days},
        "initial_equity": equity0, "base_sharpe": base_sharpe, "sqrt_impact_coef": SQRT_IMPACT_COEF, "max_sharpe_decay": MAX_SHARPE_DECAY,
        "sigma_window_hours": SIGMA_WINDOW_HOURS, "fills": by_leg, "n_fills": int(fills.height), "sum_notional": float(notional.sum()),
        "coverage": {
            "n_with_volume": int(volume_ok.sum()), "n_without_volume": int((~volume_ok).sum()), "n_with_sigma": int(sigma_ok.sum()), "n_without_sigma": int((~sigma_ok).sum()),
            "n_with_both": int(both.sum()), "n_without_both": int((~both).sum()),
            "notional_share_with_both": None if notional.sum() <= 0 else float(notional[both].sum() / notional.sum()),
            "notional_share_without_both": None if notional.sum() <= 0 else float(notional[~both].sum() / notional.sum()),
        },
        "tiers": tiers, "capacity_cap": cap,
        "conventions": {
            "ledger": f"集成组 {group}（0.08% 档净夏普居中，并列取代号居中）的基准档日收益；四条腿的成交全部计入（Carry 的现货腿一并计入）",
            "size": "各档单量（USDT）= 落盘成交名义（初始净值单位）× 资金档 ÷ 初始权益",
            "volume": "V = 成交所在小时的 1H 成交额（永续腿读 5 年面板 outputs/p25_dev_carry_5y_panels/panel，现货腿读现货面板同一小时）",
            "sigma": "σ_1h = 成交小时之前 24 根已闭合 1H 对数收益的样本标准差（无效小时跳过，不足 2 笔收益记缺失并如实计数）",
            "impact": "单笔冲击成本（占该笔名义）= 0.50 × σ_1h × sqrt(单量 / V)；扣冲击日收益 = 基准日收益 − 当日全部成交的冲击成本（初始净值单位）",
            "decay": "衰减 = 零冲击净夏普 − 扣冲击净夏普；容量上限 = 五档里衰减 ≤ 0.15 的最大一档，另在相邻两档之间按资金的常用对数线性插值",
            "missing": "面板里找不到成交小时 / 标的或 σ 缺失的成交不计冲击成本，笔数与名义占比如实登记（不填零）",
        },
    }


def capacity_object(promotion: Mapping[str, Any] | None) -> dict[str, Any]:
    """审计对象（口径 K26-14）：五条门禁全过的 Q_v3 里近期 0.08% 档净夏普最高的一场，没有则 ``p24_q_regd_10_net``。"""
    winners = list((promotion or {}).get("passed_all") or [])
    if winners:
        best = max(winners, key=lambda item: float(item["recent_sharpe_008"]))
        return {"run_id": str(best["run_id"]), "basis": "五条门禁全过的 Q_v3 里近期 0.08% 档跨组中位净夏普最高的一场", "passed_all": [str(item["run_id"]) for item in winners]}
    return {"run_id": CAPACITY_BASELINE, "basis": f"没有五条门禁全过的 Q_v3：按登记回落到 Q_v2 基线 `{CAPACITY_BASELINE}`", "passed_all": []}


def _tier_money(value: Any) -> str:
    return "—" if value is None else f"{float(value):,.0f}"


def _tier_label(capital: int) -> str:
    """资金档的短标签：1k / 10k / 100k / 500k / 1M。"""
    return f"{capital // 1_000_000}M" if capital >= 1_000_000 else f"{capital // 1000}k"


def render_capacity_markdown(audit: Mapping[str, Any], *, title: bool = True) -> list[str]:
    """容量审计的 Markdown（全部由 ``audit`` 插值）。``title=False`` 时不写一级标题（嵌进横向对比时用）。"""
    cap, coverage = audit["capacity_cap"], audit["coverage"]

    def share(value: Any) -> str:  # 占比统一留 4 位小数（低资金档的 p 只有万分之几）
        return "—" if value is None else format(float(value), ".4%")

    lines = [*([f"# 阶段二十六 Track 4C · 资金容量与市场冲击审计 · `{audit['run_id']}`", ""] if title else []),
        f"- 对象：`{audit['run_id']}`；账本 = {audit['conventions']['ledger']}；窗口 {audit['window']['start']} ~ {audit['window']['end']}（{audit['window']['n_days']:,} 天）；"
        f"零冲击净夏普 {_num(audit['base_sharpe'])}",
        f"- 成交 {audit['n_fills']:,} 笔、名义合计 {audit['sum_notional']:.2f}（初始净值 {audit['initial_equity']:g} 的单位）：" + "、".join(
            f"{item['label']} {item['n_fills']:,} 笔" for item in audit["fills"].values()
        ),
        f"- 覆盖：成交小时的成交额与 σ 都齐全 {coverage['n_with_both']:,} 笔（名义占比 {share(coverage['notional_share_with_both'])}）；缺成交额 {coverage['n_without_volume']:,} 笔、"
        f"缺 σ {coverage['n_without_sigma']:,} 笔（这些成交不计冲击成本，名义占比 {share(coverage['notional_share_without_both'])}，不填零）",
        f"- 模型：单笔冲击成本 = {audit['sqrt_impact_coef']:.2f} × σ_1h × sqrt(单量 / V)，σ_1h = 前 {audit['sigma_window_hours']} 根已闭合 1H 对数收益的样本标准差；"
        f"扣冲击日收益 = 基准日收益 − 当日冲击成本；净夏普衰减 ≤ {audit['max_sharpe_decay']:.2f} 算无衰减",
        f"- **容量上限：{_tier_money(cap['capital_usd']) + ' U' if cap['capital_usd'] is not None else '见说明'}**——{cap['note']}。",
        "",
    ]
    rows = []
    for item in audit["tiers"]:
        p = item["participation"]
        rows.append((
            f"{item['capital_usd']:,}", _int(item["n_with_market_data"]), share(item["notional_share_without_market_data"]), share(p["p50"]), share(p["p95"]), share(p["p99"]),
            share(p["max"]), share(item["share_p_gt_1pct"]), share(item["share_p_gt_5pct"]),
        ))
    lines += _table(("资金档（U）", "有市场数据的成交", "缺市场数据的名义占比", "p P50", "p P95", "p P99", "p Max", "p > 1% 占比", "p > 5% 占比"), rows)
    lines += ["", "各档的冲击成本与扣冲击净夏普：", ""]
    rows = [
        (
            f"{item['capital_usd']:,}", _num(item["impact_cost_total"], 4), _pct(item["impact_cost_annual"]), _num(audit["base_sharpe"]),
            _num(item["sharpe_net"]), _num(item["sharpe_decay"]), _yes(item["within_decay_limit"]),
        )
        for item in audit["tiers"]
    ]
    lines += _table(("资金档（U）", "冲击成本合计（初始净值）", "年化冲击成本", "零冲击净夏普", "扣冲击净夏普", "净夏普衰减", "衰减 ≤ 0.15"), rows)
    lines += ["", "口径：" + "；".join(str(value) for value in audit["conventions"].values()) + "。", ""]
    lines += ["- 纯只读审计：平方根冲击只是情景模型，不是成交仿真；面板里找不到的成交小时 / 标的如实留空、不填零。", ""]
    return lines


def capacity_existing(root: Path) -> list[str]:
    """已经落盘的容量审计文件名（空 = 还没有）；:func:`write_capacity_outputs` 与入口的预先拒绝共用。"""
    folder = root / OUT_DIR
    return [name for name in (CAPACITY_MD, CAPACITY_JSON) if (folder / name).exists()]


def write_capacity_outputs(root: Path, audit: Mapping[str, Any]) -> list[Path]:
    """落盘容量审计（只写一次；两个文件里有任何一个已经存在即拒绝覆写）。"""
    folder = root / OUT_DIR
    if existing := capacity_existing(root):
        raise FileExistsError(f"{OUT_DIR} 里已经有 {existing}：容量审计只写一次")
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in (
        (CAPACITY_MD, "\n".join(render_capacity_markdown(audit)) + "\n"),
        (CAPACITY_JSON, json.dumps(jsonable(audit), ensure_ascii=False, indent=2) + "\n"),
    ):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written

# --------------------------------------------------------------------------------------
# Track 4A / 4B：联合运行的登记核对、分段指标、Q_v3 的条件运行与五条晋级门禁
# --------------------------------------------------------------------------------------
JOINT_TAGS: tuple[str, ...] = c24.JOINT_TAGS
TAKER_TAGS: tuple[str, ...] = c24.TAKER_TAGS
LEVEL_TAGS: tuple[str, ...] = c24.LEVEL_TAGS
FIVE_Y_OOS: tuple[str, str] = ("2021-03-01T00:00:00+00:00", c24.DEV_END_ISO)
WINDOWS: dict[str, dict[str, Any]] = {
    "recent": {"label": "近期窗 2023-12-01 ~ 2026-05-31", "oos": c24.JOINT_OOS, "n_days": c24.JOINT_DAYS, "n_folds": 10, "fold_offset": 11, "calendar": list(c24.JOINT_CALENDAR)},
    "five_year": {"label": "5 年窗 2021-03-01 ~ 2026-05-31", "oos": FIVE_Y_OOS, "n_days": int(c25.CARRY_SEGMENTS[0][3]), "n_folds": 21, "fold_offset": 0, "calendar": list(c22.DEV_CALENDAR)},
}
SEGMENTS26: tuple[tuple[str, str, str, int], ...] = tuple(item for name in ("early_era", "recent_era", "full_5y") for item in c25.CARRY_SEGMENTS if item[0] == name)
SEGMENT_LABELS26: dict[str, str] = c25.CARRY_SEGMENT_LABELS
WINDOW_LABELS26: dict[str, str] = {"recent": "近期窗", "five_year": "5 年窗"}
GATE_OF: dict[str, str] = {"p26_q3_carry": "K_CARRY26", "p26_q3_slow": "K_SLOW", "p26_q3_statarb": "K_STATARB"}
Q3_RECENT: tuple[str, ...] = ("p26_q3_carry", "p26_q3_slow", "p26_q3_statarb")
Q3_FULL, Q3_MK, Q3_5Y = "p26_q3_full", "p26_q3_best_mk", "p26_q3_best_5y"
Q3_LABELS: dict[str, str] = {
    "p26_q3_carry": "Q_v2 的 Carry 段换成 Track1_best（干净版 Carry 10%）", "p26_q3_slow": "Q_v2 另挂 0.50x 慢周期扩展 AI 腿（Track2_best）",
    "p26_q3_statarb": "Q_v2 另挂统计套利腿（Track3_best；本轮未实现）", Q3_FULL: "全部过线支柱合体",
    Q3_MK: "胜出 Q_v3 的 1H 触价回退 Maker 核验（近期窗）", Q3_5Y: "胜出 Q_v3 在 5 年窗 + 1H 触价回退 Maker",
}
T3_5Y = "p26_t3_5y"
T3_5Y_DIR = "reports/portfolio/p26_t3_5y"
T3_5Y_AUDIT = "reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.json"
BASELINE_RECENT, BASELINE_RECENT_MK = c24.NETTING_RUN, c24.BAR_TOUCH_RUN
BASELINE_5Y, Q_BASE_5Y = "p26_q_v2_5y", "p26_q_base_a3_5y"
BASELINE_BOOK: dict[str, float] = {  # 矩阵 promotion_gates_q_v3_dev_only 里引用的基线读数：报告逐项与重算结果核对并如实披露（门槛仍按登记值判定）
    "recent_sharpe_008": 2.309, "recent_ann_return": 0.4268, "recent_mdd": 0.1173, "recent_sharpe_015": 2.05, "recent_touch_maker_sharpe": 2.38,
}
BOOK_LABELS: dict[str, str] = {
    "recent_sharpe_008": "近期 0.08% 档净夏普", "recent_ann_return": "近期年化收益", "recent_mdd": "近期日线最大回撤", "recent_sharpe_015": "近期 0.15% 档净夏普",
    "recent_touch_maker_sharpe": "近期触价 Maker 档净夏普",
}


def quoted_match(value: Any, quoted: float) -> bool:
    """重算值按引用值的小数位数四舍五入后是否等于引用值（引用值是任务书里的有限小数：2.309 三位、2.38 两位）；``value`` 缺失即不一致。"""
    if value is None or not np.isfinite(float(value)):
        return False
    decimals = len(f"{float(quoted):.10f}".rstrip("0").partition(".")[2])  # 引用位数（最多看 10 位）
    return round(float(value), decimals) == round(float(quoted), decimals)


def book_check26(got: Mapping[str, Any], book: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """任务书引用的基线读数逐项核对：每项给出引用值、重算值与是否一致（按引用位数四舍五入）；不一致的只披露，不改门槛、不拒绝出报告。"""
    return {key: {"quoted": float(value), "recomputed": None if got.get(key) is None else float(got[key]), "consistent": quoted_match(got.get(key), float(value))} for key, value in book.items()}
PROMOTION_ITEMS: tuple[tuple[str, str], ...] = (
    ("a", "① 近期 0.08% 档跨组中位净夏普 > 2.309 且年化收益 ≥ 42.68%"),
    ("b", "② 近期日线最大回撤浅于 -11.73%（或卡玛提升 ≥ +0.30 且最大回撤 ≤ 12.0%）"),
    ("c", "③ 近期 0.15% 档净夏普 ≥ 2.05 且触价 Maker 档净夏普 ≥ 2.38"),
    ("d", "④ 完整 5 年 0.08% 档净夏普 ≥ p26_q_v2_5y 且早期段净夏普退步不超过 0.05（只对跑过 5 年窗的胜出 Q_v3 判定）"),
    ("e", "⑤ 最低保证金率 ≥ 35%、降杠杆触发（近期）≤ 6 次、Gate 1 v4 干净通过且封存零越界"),
)
P26_CAVEATS: tuple[str, ...] = (
    "全部判决只描述、都在开发与内部验证池上得出；本阶段绝不解封 2026-06-01 起的封存盲测集与实盘前瞻封存区，不触发盲测解封。",
    "K26-12 末句关于 Maker 撮合的勘误见登记追加 1：p26_q_v2_5y 按矩阵开 1H 触价回退 Maker（只在 Maker 档生效）。",
    "5 年窗的规则面板起点 2020-07-01 是训练面板 2020-01-01 的同源截短（panel_variant 已声明）；组级预测在源运行自己的数据世界上过复用闸，尾部各折再与回放世界逐行核对。",
    "联合账户的夏普、回撤与配对区间都在账户日收益上计算，与独立 AI 线 21 折窗的数字不可直接比较；Carry 的三段指标由各档逐小时账本按段起点重新基化。",
    "容量审计的平方根冲击只是情景模型，不是成交仿真；面板里找不到的成交小时 / 标的如实留空、不填零。",
    "轧差恒等式的断言上限在 5 年窗上按窗口小时数与期末权益放大（口径 K26-17，登记追加 5）：注册常数 1e-13 是阶段二十四近期窗（21,912 小时、期末权益不超过 2.8 倍初始净值）"
    "的绝对误差上限；p26_q3_best_5y 首次启动时 g2 组 0.08% 档的残差 1.2967e-13 超过它、被引擎拒绝（15 个单元 × 档里两个超过，其余 1.8e-14 ~ 8.2e-14；对同一账本用 40 位十进制"
    "重算仍是 1.24e-13——残差在账本各列自身的舍入里、随权益量级放大：权益 1 ~ 2 倍的小时 ≤ 3.8e-14，4 ~ 5 倍的小时到 1.3e-13；近期窗各场 1.7e-14 ~ 4.0e-14）。上限改为 "
    "1e-13 × max(1, 小时数 / 21,912) × max(1, 期末权益 / 3)（5 年窗本场 2.9e-13 ~ 4.1e-13），近期窗上不变；任何损益数字不受影响，是否认可请研发团队裁定。",
)


def q3_plan26(passed: Mapping[str, bool]) -> list[str]:
    """条件运行的机械清单（登记第 5 节）：各轨过线才有它的近期窗 Q_v3 场；过线轨数 ≥ 2 另加合体场；存在任一近期窗 Q_v3 场则另加 best_mk 与 best_5y。"""
    gates = ("K_CARRY26", "K_SLOW", "K_STATARB")
    recent = [run for run, gate in zip(Q3_RECENT, gates, strict=True) if passed[gate]]
    if sum(bool(passed[gate]) for gate in gates) >= 2:
        recent.append(Q3_FULL)
    return [*recent, *([Q3_MK, Q3_5Y] if recent else [])]


def trigger_consistency(gate: str, landed: Mapping[str, Any] | None, recomputed: Mapping[str, Any], *, best_key: str) -> dict[str, Any]:
    """落盘的触发判定与重算的逐项核对：过线与否、候选清单、逐候选判据、胜出者。"""
    if landed is None:
        raise FileNotFoundError(f"{gate} 的触发判定尚未落盘")
    landed_best = landed.get(best_key)
    best_landed = None if landed_best is None else (landed_best if isinstance(landed_best, str) else landed_best.get("candidate"))
    recomputed_best = recomputed.get(best_key)
    best_recomputed = None if recomputed_best is None else (recomputed_best if isinstance(recomputed_best, str) else recomputed_best.get("candidate"))
    checks = {
        "passed": landed["passed"] == recomputed["passed"],
        "candidates": list(landed["candidates"]) == list(recomputed["candidates"]),
        "checks": {name: item["checks"] for name, item in landed["candidates"].items()} == {name: item["checks"] for name, item in recomputed["candidates"].items()},
        "best": best_landed == best_recomputed,
    }
    return {"gate": gate, "consistent": all(checks.values()), "checks": checks, "landed_passed": landed["passed"], "landed_best": best_landed, "recomputed_best": best_recomputed}


def check_joint_run26(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场阶段二十六联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口与折号、AI 源与规则、预算档、轧差与 Maker 模型的披露、配置快照里的
    保证金警戒、逐组逐档的指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致；另核 Carry 段是否换成 Track1_best、扩展腿的名单。"""
    label = f"联合运行 {run_id}"
    window_spec = WINDOWS[str(spec["window"])]
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P26 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十六联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    if [str(unit) for unit in summary["units"]] != list(GROUPS):
        raise ValueError(f"{label} 的重复单元 {summary['units']!r} 不是 {list(GROUPS)}")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != tuple(window_spec["oos"]) or int(window["n_days"]) != int(window_spec["n_days"]):
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的 {window_spec['label']}")
    if str(window["panel_end"]) > c24.DEV_END_ISO or str(data["end"]) > c24.DEV_END_ISO:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    ai_block = summary["ai"]
    provenance = ai_block["reused_predictions_from"]
    if not ai_block.get("enabled") or ai_block.get("group_preds_mode") != q24.GROUP_MODE:
        raise ValueError(f"{label} 的 AI 腿没有按组级预测尾部子窗闸读取（group_preds_mode = {ai_block.get('group_preds_mode')!r}）")
    if (str(provenance.get("run_id")) not in spec["ai_sources"] or provenance.get("mode") != q24.GROUP_MODE or provenance.get("sha256_pinned") is not True
            or int(provenance.get("n_folds") or 0) != int(window_spec["n_folds"]) or int(provenance.get("fold_offset") or 0) != int(window_spec["fold_offset"])):
        raise ValueError(f"{label} 的 AI 预测源 / 子窗闸登记与登记不符：{provenance.get('run_id')!r} / {provenance.get('n_folds')!r} 折 / 偏移 {provenance.get('fold_offset')!r}")
    budget = spec["budget"]
    if any(not c24._close(ai_block["budget"].get(key), value, 1e-12) for key, value in budget.items()):
        raise ValueError(f"{label} 的 AI 风险预算 {ai_block['budget']} 不是登记的 {spec['budget_name']} 档 {budget}")
    trading = ai_block["trading"]
    preset = c24.AI_RULE_PRESETS[str(spec["ai_rules"])]
    switches = {key: trading.get(key) for key in c22.P0_SWITCHES}
    if any(bool(value) is not preset["switches"] for value in switches.values()):
        raise ValueError(f"{label} 的统一 P0 执行开关 {switches} 与规则 {spec['ai_rules']} 不符")
    if trading.get("regime_scale_mode") != preset["regime"] or trading.get("resize_fraction") != preset["resize"] or trading.get("execution_watch") is not False:
        raise ValueError(f"{label} 的 Regime / D 路径 / execution_watch 与规则 {spec['ai_rules']} 不符（K19：联合 AI 段不写 execution_watch）")
    if (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])) != c24.TIER_DB03:
        raise ValueError(f"{label} 的 AI 执行档 {(trading.get('entry_thresh'), trading.get('exit_thresh'), trading.get('rebalance_deadband'))} 不是 db03")
    if trading.get("signal_mode") != "cs_demean" or trading.get("weight_state_mode") != "mtm" or int(trading.get("decision_hours") or 0) != 24:
        raise ValueError(f"{label} 的 AI 交易映射不是阶段十的（cs_demean / mtm / 24H 决策）")
    if any(not c24._close(trading.get(key), value, 1e-12) for key, value in budget.items()):
        raise ValueError(f"{label} 汇总里登记的 AI 规则预算键与 {spec['budget_name']} 档不符")
    cost = summary["cost"]
    if not c24._close(cost["fee_perp_one_way"], 0.0008, 1e-12) or [float(value) for value in cost["stress_levels"]] != [0.0005, 0.0008, 0.001, 0.0015]:
        raise ValueError(f"{label} 的成本档不是登记的四档 Taker（基准 0.08%）")
    netting, maker = summary.get("netting"), summary.get("maker_fill_model")
    if (netting is not None) is not bool(spec["netting"]):
        raise ValueError(f"{label} 的轧差披露{'有' if netting is not None else '没有'}，登记的是 internal_netting = {spec['netting']}")
    if (maker is not None) is not (spec["maker"] != qp.MAKER_IDEAL) or (maker is not None and maker.get("model") != spec["maker"]):
        raise ValueError(f"{label} 的 Maker 撮合模型披露与登记的 {spec['maker']!r} 不符")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))
    resolved = snapshot["resolved"]
    if bool(resolved.get("internal_netting", False)) is not bool(spec["netting"]) or resolved.get("maker_fill_model", qp.MAKER_IDEAL) != spec["maker"]:
        raise ValueError(f"{label} 的配置快照里轧差 / Maker 撮合模型的登记与登记不符")
    guard = resolved.get("margin_guard") or {}
    if guard.get("mode") != c24.MARGIN_GUARD["mode"] or any(not c24._close(guard.get(key), value, 1e-12) for key, value in c24.MARGIN_GUARD.items() if key != "mode"):
        raise ValueError(f"{label} 的保证金警戒 {guard!r} 不是登记的 all_perp_deleverage（2.5× 触发、减到 2.0×）")
    carry_rules = snapshot["config"]["carry"]["rules"]
    want_carry = dict(spec["carry_rules"])
    if any(not c24._close(float(carry_rules.get(key)), float(value), 1e-12) for key, value in want_carry.items()):
        raise ValueError(f"{label} 的 Carry 段 {dict(want_carry)} 与登记不符（实际 { {key: carry_rules.get(key) for key in want_carry} }）")
    landed_legs = sorted(summary.get("extra_ai_legs") or {})
    if landed_legs != sorted(str(name) for name, _ in spec.get("extra_legs") or ()):
        raise ValueError(f"{label} 的扩展 AI 腿 {landed_legs} 与登记的 {[name for name, _ in spec.get('extra_legs') or ()]} 不符")
    identity = netting_error = 0.0
    netting_tol: list[float] = []  # 逐组逐档的轧差恒等式上限（口径 K26-17：注册常数按窗口小时数与期末权益放大；近期窗上恒等于 NETTING_TOL）
    verified = 0
    for unit in GROUPS:
        for tag in LEVEL_TAGS:
            block = summary["groups"][unit]["levels"][tag]
            name = f"{label} 的 {unit} 组 {tag} 档"
            values = np.asarray(block["daily"]["returns"], dtype=float)
            base = mt.performance_metrics(values, 365)
            recomputed = {key: float(base[key]) for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")}
            recomputed["total_return"] = float(np.cumprod(1.0 + values)[-1] - 1.0)
            gaps = {key: abs(value - float(block["metrics"][key])) for key, value in recomputed.items()
                    if np.isfinite(value) and np.isfinite(float(block["metrics"][key]))}
            if not gaps or not max(gaps.values()) <= c24.METRIC_TOL:
                raise ValueError(f"{name} 的登记指标与由日收益重算的相差 {max(gaps.values()):.3e}（上限 {c24.METRIC_TOL:.0e}）")
            verified += 1
            account = block["account"]
            identity = max(identity, float(account.get("max_attribution_error") or 0.0))
            if netting is not None:
                error = float(account.get("netting_identity_error") or 0.0)
                tol = qp.netting_identity_tol(int(window["n_days"]) * 24, 1.0 + float(block["metrics"]["total_return"]))  # 与引擎断言同一个数
                netting_error, netting_tol = max(netting_error, error), [*netting_tol, tol]
                if error > tol:
                    raise ValueError(
                        f"{name} 的轧差恒等式最大误差 {error:.3e} 超过 {tol:.3e}（注册常数 {c24.NETTING_TOL:.0e} 按窗口小时数与期末权益放大，口径 K26-17）"
                    )
            if maker is not None and tag == MAKER_TAG and set(block.get("maker_fill_model") or {}) != {leg for leg, _ in c24.MAKER_LEGS}:
                raise ValueError(f"{name} 没有逐腿的触价撮合披露")
    if identity > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的四支柱账务恒等式最大误差 {identity:.3e} 超过 {c24.IDENTITY_TOL:.0e}")
    if netting is not None and netting_error > max(netting_tol):
        raise ValueError(f"{label} 的轧差恒等式最大误差 {netting_error:.3e} 超过 {max(netting_tol):.3e}")
    if max(float((summary["groups"][unit]["levels"][BASE_TAG].get("ai_leg") or {}).get("identity_error") or 0.0) for unit in GROUPS) > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的 AI 腿账务恒等式误差超过 {c24.IDENTITY_TOL:.0e}")
    seals.append(seal_record26(label, window["oos_end"], [
        (f"{label} 的 {unit} 组 {tag} 档", summary["groups"][unit]["levels"][tag]["daily"]["dates"], summary["groups"][unit]["levels"][tag]["daily"]["returns"],
         summary["groups"][unit]["levels"][tag]["metrics"]["total_return"])
        for unit in GROUPS for tag in LEVEL_TAGS
    ], window_spec["calendar"]))
    for tag in LEVEL_TAGS:  # 跨组汇总 = 逐组的中位数
        for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown"):
            if not c24._close(summary["aggregate"]["levels"][tag][key]["median"], c24._median([summary["groups"][unit]["levels"][tag]["metrics"][key] for unit in GROUPS]), 1e-12):
                raise ValueError(f"{label} 的 {tag} 档 {key} 跨组中位数与逐组不符")
    return {
        "identity": identity, "netting_identity": None if netting is None else netting_error, "n_verified": verified,
        "netting_identity_tol": None if netting is None else {"min": min(netting_tol), "max": max(netting_tol), "registered": float(c24.NETTING_TOL)},
        "ai_source": spec["ai_sources"][0], "ai_rules": spec["ai_rules"], "budget": spec["budget_name"], "netting": bool(spec["netting"]),
        "maker": spec["maker"], "n_days": int(window["n_days"]), "window": str(spec["window"]), "extra_legs": landed_legs,
        "carry_rules": want_carry, "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"),
    }


def seal_record26(label: str, right_edge: Any, series: Sequence[tuple[str, Sequence[Any], Sequence[Any], Any]], calendar: Sequence[str]) -> dict[str, Any]:
    """联合层一份输入的封存核验记录（与阶段二十四 ``compare_p24._joint_seal_record`` 同构，日历按窗口取近期窗 913 天或 5 年窗 1,918 天）。"""
    if right_edge is None or datetime.fromisoformat(str(right_edge)) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的右端 {right_edge} 越过了封存起点，或没有登记可核验的右端")
    if not series:
        raise ValueError(f"{label} 没有任何逐组逐档的日收益序列，封存核验漏检")
    ends: list[str] = []
    for name, dates, returns, total in series:
        days = [str(day)[:10] for day in dates]
        if len(returns) != len(days):
            raise ValueError(f"trailing_zero：{name} 的日收益 {len(returns)} 个与日期 {len(days)} 个不是一对一")
        if days != list(calendar):
            raise ValueError(f"{name} 的日收益日历不是登记窗口的 {len(calendar)} 天（{days[:1]} ~ {days[-1:]}，{len(days)} 天）")
        values = np.asarray(returns, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} 的日收益含 NaN / Inf")
        compounded = float(np.prod(1.0 + values)) - 1.0
        if ec._blank(total) or abs(compounded - float(total)) > c22.COMPOUND_TOL:
            raise ValueError(f"{name} 的日收益复利总收益 {compounded!r} 与入库的 {total!r} 对不上")
        ends.append(days[-1])
    return {"label": label, "right_edge": str(right_edge)[:10], "n_series": len(series), "max_end": max(ends)}


def joint_specs26(matrix: Mapping[str, Any], matrix24: Mapping[str, Any], plan: Sequence[str], best_q3: str | None, *, slow_source: str | None) -> dict[str, dict[str, Any]]:
    """阶段二十六每一场联合运行的登记（窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / Carry 段 / 扩展腿）：Track 4A 两场 5 年窗 + 条件触发的 Q_v3。"""
    base24 = c24.joint_expectations(matrix24)
    carry_best = {"entry_ann_fund_7d": 0.10, "entry_ann_fund_3d": 0.10, "exit_ann_fund_7d": 0.03}
    carry_base = {"entry_ann_fund_7d": 0.15, "entry_ann_fund_3d": 0.15, "exit_ann_fund_7d": 0.05}
    item = matrix["track4a_5y_full_stress"]["mandatory_runs"]
    for run_id, source in ((Q_BASE_5Y, "p24_q_base_a3"), (BASELINE_5Y, "p24_q_regd_10_net")):
        registered = next((entry for entry in item if str(entry["id"]) == run_id), None)
        if registered is None:
            raise ValueError(f"矩阵 track4a_5y_full_stress 没有登记必跑联合运行 {run_id}")
        if registered["ai_source"] != base24[source]["ai_sources"][0] or bool(registered["internal_netting"]) != base24[source]["netting"] \
                or str(registered["maker_fill_model"]) != (base24[source]["maker"] if run_id == Q_BASE_5Y else qp.BAR_TOUCH) or str(registered.get("ai_rules", base24[source]["ai_rules"])) != str(base24[source]["ai_rules"]):
            raise ValueError(f"矩阵登记的 {run_id} 与模板 {source} 的 AI 源 / 规则 / 轧差 / Maker 不一致")
    spec = {
        Q_BASE_5Y: {**base24["p24_q_base_a3"], "window": "five_year", "conditional": False, "carry_rules": carry_base, "extra_legs": ()},
        BASELINE_5Y: {**base24["p24_q_regd_10_net"], "window": "five_year", "maker": qp.BAR_TOUCH, "conditional": False, "carry_rules": carry_base, "extra_legs": ()},
    }
    v2 = {**base24["p24_q_regd_10_net"], "window": "recent", "conditional": True}
    if "p26_q3_carry" in plan:
        spec["p26_q3_carry"] = {**v2, "carry_rules": carry_best, "extra_legs": ()}
    if "p26_q3_slow" in plan:
        spec["p26_q3_slow"] = {**v2, "carry_rules": carry_base, "extra_legs": (("slow_ai", slow_source),)}
    if "p26_q3_statarb" in plan:
        raise NotImplementedError("K_STATARB 过线：统计套利腿 statarb_leg 须按登记 K26-13 实现并接入后才能生成报告")
    if Q3_FULL in plan:
        spec[Q3_FULL] = {**v2, "carry_rules": carry_best, "extra_legs": (("slow_ai", slow_source),) if "p26_q3_slow" in plan else ()}
    if best_q3 is not None:
        if best_q3 not in (run_id for run_id, item in spec.items() if item["conditional"] and item["window"] == "recent" and run_id != Q3_MK):
            raise ValueError(f"胜出 Q_v3 {best_q3!r} 不在触发的近期窗联合运行里")
        spec[Q3_MK] = {**spec[best_q3], "maker": qp.BAR_TOUCH}
        spec[Q3_5Y] = {**spec[best_q3], "window": "five_year", "maker": qp.BAR_TOUCH}
    if sorted(run_id for run_id, item in spec.items() if item["conditional"]) != sorted(plan):
        raise ValueError(f"条件触发的联合运行登记 {sorted(run_id for run_id, item in spec.items() if item['conditional'])} 与触发清单 {sorted(plan)} 不符")
    return spec


def window_stats(dates: Sequence[str], returns: Sequence[float], start: str, end: str) -> dict[str, Any]:
    """一段日收益（按段起点重新基化）的指标：天数、累计 / 年化收益、年化波动、净夏普、日线最大回撤（含段起点）、卡玛。"""
    picked = [k for k, day in enumerate(dates) if start <= str(day) <= end]
    values = np.asarray(returns, dtype=float)[picked]
    if values.size == 0:
        raise ValueError(f"{start} ~ {end} 段没有任何日收益")
    metrics = mt.performance_metrics(values, 365)
    total = float(np.cumprod(1.0 + values)[-1] - 1.0)
    return {
        "n_days": int(values.size), "total_return": total, "ann_return": float(metrics["ann_return"]), "ann_vol": float(metrics["ann_vol"]),
        "sharpe": float(metrics["sharpe"]), "max_drawdown": float(metrics["max_drawdown"]),
        "calmar": float(metrics["ann_return"]) / abs(float(metrics["max_drawdown"])) if float(metrics["max_drawdown"]) < 0 else None,
    }


def _median_stats(blocks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    keys = ("total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar")
    out: dict[str, Any] = {key: c24._median([block[key] for block in blocks.values()]) for key in keys}
    out["n_days"] = next(iter(blocks.values()))["n_days"]
    return out


def run_segments(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], windows: Sequence[tuple[str, str, str, int]]) -> dict[str, dict[str, Any]]:
    """一条账本组（各集成组的 (日期, 日收益)）在各窗口上的指标：跨组中位数 + 逐组。"""
    out: dict[str, dict[str, Any]] = {}
    for name, start, end, _ in windows:
        blocks = {unit: window_stats(dates, values, start, end) for unit, (dates, values) in daily.items()}
        out[name] = {**_median_stats(blocks), "groups": blocks}
    return out


def t3_daily(root: Path, run_id: str) -> dict[str, tuple[list[str], list[float]]]:
    """纯规则参照（单条账本）各成本档的 (日期, 日收益)：读本地 ``daily_nav.csv``（每个样本外日一行、行值是当日收盘权益），日收益 ``E_d / E_{d-1} − 1``
    的首日前值取配置快照里的初始权益（与三支柱汇总自己的算法相同）；日历与 5 年窗逐日核对、右端不晚于 2026-05-31。"""
    path = root / "outputs" / run_id / "daily_nav.csv"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {run_id} 的本地逐日净值 {path.as_posix()}（不入库的明细）")
    resolved = yaml.safe_load((root / T3_5Y_DIR / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    initial = float(resolved["carry"]["account"]["initial_equity"])
    nav = pl.read_csv(path)
    days = [str(day)[:10] for day in nav["date"].to_list()]
    if days != list(WINDOWS["five_year"]["calendar"]):
        raise ValueError(f"{run_id} 的逐日净值日历不是 5 年窗的 1,918 天（{days[:1]} ~ {days[-1:]}，{len(days)} 天）")
    tag_of = {f"portfolio_{float(tag.rstrip('%')) / 100.0:.4f}": tag for tag in TAKER_TAGS}
    tag_of["portfolio_maker"] = MAKER_TAG
    missing = [column for column in tag_of if column not in nav.columns]
    if missing:
        raise ValueError(f"{run_id} 的逐日净值缺成本档列 {missing}")
    out: dict[str, tuple[list[str], list[float]]] = {}
    for column, tag in tag_of.items():
        values = nav[column].to_numpy().astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"{run_id} 的 {tag} 档逐日净值含 NaN / Inf")
        out[tag] = (days, cm.daily_returns(values, initial_equity=initial).tolist())
    return out


def cut_daily(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], *, start: str | None, end: str | None) -> dict[str, tuple[list[str], list[float]]]:
    """把各组的日收益截到 ``start`` ~ ``end``（给只有 ``start`` 参数的配对 Bootstrap 用）。"""
    out: dict[str, tuple[list[str], list[float]]] = {}
    for unit, (dates, values) in daily.items():
        picked = [k for k, day in enumerate(dates) if (start is None or str(day) >= start) and (end is None or str(day) <= end)]
        out[unit] = ([str(dates[k]) for k in picked], [float(values[k]) for k in picked])
    return out


def joint_views26(summary: Mapping[str, Any], tag: str, *, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """一场联合运行在某一档的视图（阶段二十四 ``joint_view`` 同构），日收益可截到一段。"""
    view = c24.joint_view(summary, tag)
    view["daily"] = cut_daily(view["daily"], start=start, end=end)
    return view


def rule_view(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], tag: str, run_id: str, *, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """单条账本的纯规则参照改写成与联合视图同构的视图（唯一的「集成组」代号 ``rule``），供分段指标与配对 Bootstrap 使用。"""
    dates, values = cut_daily(daily, start=start, end=end)[tag]
    metrics = mt.performance_metrics(np.asarray(values, dtype=float), 365)
    total = float(np.cumprod(1.0 + np.asarray(values, dtype=float))[-1] - 1.0)
    return {
        "run_id": run_id, "tag": tag, "groups": ["rule"], "daily": {"rule": (dates, values)}, "sharpe": float(metrics["sharpe"]), "spread": 0.0,
        "group_sharpes": {"rule": float(metrics["sharpe"])}, "ann_return": float(metrics["ann_return"]), "ann_vol": float(metrics["ann_vol"]), "total_return": total,
        "max_drawdown": float(metrics["max_drawdown"]), "sortino": float(metrics["sortino"]), "calmar": float(metrics["calmar"]), "win_rate": float(metrics["win_rate"]),
    }


def q_v3_promotion26(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], five_year: Mapping[str, Mapping[str, Any]], candidates: Sequence[str], *, best_q3: str | None,
    limits: Mapping[str, Any], gate_1: str, sealed: bool,
) -> dict[str, Any]:
    """Q_v3 的五条晋级门禁（规格书 4.2，纯函数；口径 K26-15）。近期指标取基准档跨组中位数；卡玛 = 年化收益 ÷ |日线最大回撤|；③ 的触价 Maker 与 ④ 的 5 年窗
    只对胜出候选判定（它才有 ``p26_q3_best_mk`` / ``p26_q3_best_5y``），其余候选那两条记「不可判定」、不记通过。"""
    def margin_block(run_id: str) -> tuple[float | None, float | None]:
        view = by_tag[BASE_TAG][run_id]
        return view["min_margin_ratio"], view["n_triggers"]

    out: dict[str, Any] = {"thresholds": dict(limits), "gate_1": gate_1, "sealed": sealed, "best_q3": best_q3, "candidates": {}, "passed_all": []}
    for run_id in candidates:
        view, stress = by_tag[BASE_TAG][run_id], by_tag[STRESS_TAG][run_id]
        margin, triggers = margin_block(run_id)
        drawdown = abs(float(view["max_drawdown"])) if view["max_drawdown"] is not None else None
        calmar = None if view["ann_return"] is None or not drawdown else float(view["ann_return"]) / drawdown
        base = by_tag[BASE_TAG][BASELINE_RECENT]
        base_drawdown = abs(float(base["max_drawdown"]))
        base_calmar = float(base["ann_return"]) / base_drawdown
        alt = limits["recent_mdd_better_than_or_calmar_jump"]
        winner = run_id == best_q3
        maker = by_tag[MAKER_TAG].get(Q3_MK) if winner else None
        five = five_year.get(Q3_5Y) if winner else None
        checks: dict[str, Any] = {
            "a": {"sharpe": view["sharpe"], "ann_return": view["ann_return"],
                  "passed": view["sharpe"] is not None and float(view["sharpe"]) > float(limits["recent_sharpe_008_strictly_above"])
                  and view["ann_return"] is not None and float(view["ann_return"]) >= float(limits["recent_ann_return_min"])},
            "b": {"max_drawdown": view["max_drawdown"], "calmar": calmar, "baseline_calmar": base_calmar, "calmar_gain": None if calmar is None else calmar - base_calmar,
                  "passed": drawdown is not None and (drawdown < float(alt["mdd_target"]) or (
                      calmar is not None and calmar - base_calmar >= float(alt["alt_calmar_gain_min"]) and drawdown <= float(alt["alt_mdd_cap"])))},
            "c": {"sharpe_015": stress["sharpe"], "touch_maker_sharpe": None if maker is None else maker["sharpe"],
                  "passed": stress["sharpe"] is not None and float(stress["sharpe"]) >= float(limits["recent_sharpe_015_min"])
                  and maker is not None and maker["sharpe"] is not None and float(maker["sharpe"]) >= float(limits["recent_touch_maker_sharpe_min"]),
                  "determinable": maker is not None},
            "d": {"passed": five is not None and five["segments"][BASE_TAG]["full_5y"]["sharpe"] >= five_year[BASELINE_5Y]["segments"][BASE_TAG]["full_5y"]["sharpe"]
                  and five["segments"][BASE_TAG]["early_era"]["sharpe"] - five_year[BASELINE_5Y]["segments"][BASE_TAG]["early_era"]["sharpe"] >= -float(limits["early_era_sharpe_drop_max"]),
                  "determinable": five is not None,
                  **({} if five is None else {
                      "full_5y_sharpe": five["segments"][BASE_TAG]["full_5y"]["sharpe"], "baseline_full_5y_sharpe": five_year[BASELINE_5Y]["segments"][BASE_TAG]["full_5y"]["sharpe"],
                      "early_sharpe": five["segments"][BASE_TAG]["early_era"]["sharpe"], "baseline_early_sharpe": five_year[BASELINE_5Y]["segments"][BASE_TAG]["early_era"]["sharpe"]})},
            "e": {"min_margin_ratio": margin, "n_deleverage_triggers": triggers, "gate_1": gate_1, "sealed": sealed,
                  "passed": margin is not None and float(margin) >= float(limits["min_margin_ratio_floor"]) and triggers is not None
                  and float(triggers) <= float(limits["max_deleverage_triggers_recent"]) and gate_1 == "passed" and sealed},
        }
        failed = [key for key in checks if not checks[key]["passed"]]
        undeterminable = [key for key in ("c", "d") if not checks[key]["determinable"]]
        out["candidates"][run_id] = {
            "checks": checks, "n_passed": len(checks) - len(failed), "passed": not failed, "failed": failed, "undeterminable": undeterminable,
            "recent_sharpe_008": view["sharpe"], "recent_ann_return": view["ann_return"], "recent_max_drawdown": view["max_drawdown"],
        }
        if not failed:
            out["passed_all"].append({"run_id": run_id, "recent_sharpe_008": view["sharpe"]})
    return out

# --------------------------------------------------------------------------------------
# 横向对比：读入与核对 → 首页五问（``comparison.md`` / ``comparison.json``）
# --------------------------------------------------------------------------------------
def registered_run26(matrix: Mapping[str, Any], name: str) -> tuple[dict[str, Any], tuple[str, ...]]:
    """矩阵 ``track2_slow_horizon_ai.mandatory_runs`` 的一条登记 → ``(登记项, 融合的两个源；训练场为空)``。融合运行没有自己的标签跨度——它的配置就是
    第一个源的训练配置只改运行名，所以标签跨度 / 清洗 / purge / 特征组都从第一个源的登记取。"""
    registered = {str(item["id"]): item for item in matrix[ce.P26_SECTION]["mandatory_runs"]}
    spec = registered.get(name)
    if spec is None:
        raise ValueError(f"矩阵 {ce.P26_SECTION}.mandatory_runs 没有登记 {name}")
    sources = tuple(str(item) for item in spec.get("sources", ()))
    if sources:
        if sources[0] not in registered or "hold_hours" not in registered[sources[0]]:
            raise ValueError(f"融合运行 {name} 登记的第一个源 {sources[0]!r} 不是一场登记在册的训练场")
        return registered[sources[0]], sources
    return spec, ()


def check_ai_input26(root: Path, name: str, kind: str, matrix: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 2 的一个候选（训练场 / 融合运行 / 零重训格）的登记核对（任何一项不符即报错）：窗口 / 阶段、集成组与成本档、逐档指标重算、
    账务恒等式、封存核验记录，另核配置快照里的登记键（标签跨度 / 清洗 / purge / strict_v2 / 统一 P0 基线 / db03 执行档 / 集成分组）与格的定义。
    训练场 / 融合的汇总带面板来源与 ``smoke`` 标记、成本档清单在 ``cost.order``；格的汇总没有面板来源（沿用来源运行的）、窗口键是 ``start`` / ``end``、
    成本档清单在 ``cost.levels``。"""
    label = f"{'格' if kind == 'cell' else '运行'} {name}"
    summary = ce.p26_load_candidate(root, matrix, name, kind)
    window = summary["window"]
    if summary.get("stage") != ce.P26_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P26_STAGE!r}")
    if kind == "cell":
        if (c22._day(window["start"]), c22._day(window["end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS) or int(window["n_days"]) != len(c22.DEV_CALENDAR):
            raise ValueError(f"格 {name} 的窗口 {window['start']} ~ {window['end']} / {window['n_days']} 天 / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    else:
        if (c22._day(window["oos_start"]), c22._day(window["oos_end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
            raise ValueError(f"{label} 的窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
        if summary.get("smoke") is not False:
            raise ValueError(f"{label} 的 smoke 标记是 {summary.get('smoke')!r}，不是正式运行")
        if (summary.get("data") or {}).get("source") != c25.PANEL_TEXT or str(window.get("panel_end", ""))[:10] > c9.P13_DEV_END:
            raise ValueError(f"{label} 的面板来源 {(summary.get('data') or {}).get('source')!r} 不是 {c25.PANEL_TEXT!r}，或面板右端越过开发窗")
    cost = summary["cost"]
    tags = [str(tag) for tag in (cost["levels"] if kind == "cell" else cost["order"])]
    c22.check_cost_tiers(label, {"levels": tags, "base_tag": cost["base_tag"]}, LEVEL_TAGS)
    units = list(GROUPS)
    blocks_by_unit = summary.get("groups") or summary.get("runs") or {}
    if list(blocks_by_unit) != units:
        raise ValueError(f"{label} 的集成组 {list(blocks_by_unit)} 不是 {units}")
    blocks = {unit: blocks_by_unit[unit]["levels"] for unit in units}
    identity = max(c22._identity_error(blocks[unit][tag], f"{name} 的 {unit} / {tag} 档") for unit in units for tag in tags)
    if identity > c22.IDENTITY_TOL:
        raise ValueError(f"{label} 的账务恒等式最大误差 {identity:.3e} 超过 {c22.IDENTITY_TOL:.0e}")
    right_edge = window["end"] if kind == "cell" else window["oos_end"]
    seals.append(c22._seal_record(label, right_edge, [
        (f"{name} 的 {unit} 组 {tag} 档", blocks[unit][tag]["daily_dates"], blocks[unit][tag]["daily_returns"], blocks[unit][tag]["metrics"].get("total_return"))
        for unit in units for tag in tags
    ]))
    verified = sum(c22.verify_tier_metrics(f"{name} 的 {unit} 组", blocks[unit], tags) for unit in units)
    snapshot = root / (ce.P26_RUNS_DIR if kind == "cell" else ec.AI_DIR) / name / "config_snapshot.yaml"
    flat = c20._flat(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["config"])  # 登记键核的是配置原文（与阶段二十三 / 二十四同一口径），不是解析后的参数
    source = str(summary.get("prediction_run") or name)
    want: dict[str, Any] = {
        "run.name": source, "model.params.boundary_version": "strict_v2", "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT,
        "run.ensemble_groups": c23.ENSEMBLE, "trading.entry_thresh": c23.TIER_DB03[0], "trading.exit_thresh": c23.TIER_DB03[1], "trading.rebalance_deadband": c23.TIER_DB03[2],
        **{f"trading.{key}": True for key in c22.P0_SWITCHES},
    }
    if kind == "cell":
        spec = next(item for item in matrix[ce.P26_SECTION]["mandatory_cells"] if str(item["id"]) == name)
        for attribute, key in (("path", "path"), ("mode", "regime"), ("stride", "stride"), ("prediction_run", "source")):
            if str(summary.get(attribute)) != str(spec[key]):
                raise ValueError(f"{label} 汇总的 {attribute} 是 {summary.get(attribute)!r}，登记是 {spec[key]!r}")
        if str(summary.get("rules_source")) != f"configs/indep_ai/{spec['source']}.yaml":
            raise ValueError(f"{label} 的规则来源 {summary.get('rules_source')!r} 不是登记的来源运行配置")
        if (summary["tier"]["entry"], summary["tier"]["exit"], summary["tier"]["deadband"]) != c23.TIER_DB03:
            raise ValueError(f"{label} 的执行档 {summary['tier']!r} 不是登记的 db03")
        switches = summary["switches"]
        if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != "cs_demean" or switches.get("weight_state_mode") != "mtm":
            raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是阶段十的）：{switches}")
        run_spec, _ = registered_run26(matrix, str(spec["source"]))
        want["trading.execution_watch"] = True
    else:
        run_spec, sources = registered_run26(matrix, name)
        want["model.kind"] = "lgbm" if kind == "blend" else str(run_spec["model"])
        want["diagnostics.training_curves"] = True
        want["trading.execution_watch"] = True
        want["run.fold_cache"] = True
        if kind == "blend":
            block = summary.get("blend")
            landed_sources = block.get("sources") if isinstance(block, dict) else None
            if not isinstance(landed_sources, list) or [str(item.get("run_id")) for item in landed_sources] != list(sources):
                raise ValueError(f"{label} 的融合源 {landed_sources!r} 不是登记的 {list(sources)}")
    want.update({
        "window.hold_hours": int(run_spec["hold_hours"]), "folds.purge_hours": int(run_spec["purge_hours"]), "window.label_clip": float(run_spec["label_clip"]),
        "window.batch2_feature_groups": run_spec.get("batch2_feature_groups"),
    })
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    model = summary.get("model")
    return {
        "identity": identity, "n_verified": verified, "kind": kind, "source": source, "elapsed_sec": summary.get("elapsed_sec"), "workers": int(summary.get("workers") or 1),
        "model": model.get("label") if isinstance(model, dict) else None, "blend": summary.get("blend") if kind == "blend" else None,
        "n_features": model.get("n_features") if isinstance(model, dict) else None,
    }


def check_rule_run26(root: Path, summary: Mapping[str, Any], daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """5 年纯规则参照 ``p26_t3_5y`` 的登记核对：运行名 / 窗口 / 右端、各档由逐日净值重算的指标与入库汇总一致，留封存核验记录。"""
    label = f"纯规则参照 {T3_5Y}"
    window = summary["window"]
    if summary.get("run_id") != T3_5Y or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {T3_5Y} 的正式运行（run_id {summary.get('run_id')!r}）")
    if (c22._day(window["oos_start"]), c22._day(window["oos_end"]), int(window["n_days"])) != (SEGMENTS26[2][1], SEGMENTS26[2][2], int(SEGMENTS26[2][3])):
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的 5 年窗")
    if str(window["panel_end"]) > c24.DEV_END_ISO or str(summary["data"]["end"]) > c24.DEV_END_ISO:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {summary['data']['end']} 越过 2026-05-31 23:00 UTC")
    source = str(summary["data"].get("source") or "").replace("\\", "/")
    if not source.endswith(PANEL_5Y + "/panel"):
        raise ValueError(f"{label} 的规则面板来源 {summary['data'].get('source')!r} 不是登记的 5 年开发面板 {PANEL_5Y}/panel")
    rows = {f"{float(row['cost_one_way']):.4%}": row for row in summary["stress"]}
    maker = summary.get("maker_stress")
    if isinstance(maker, dict):
        rows[MAKER_TAG] = maker
    elif isinstance(maker, list) and maker:
        rows[MAKER_TAG] = maker[0]
    series = []
    for tag in (*TAKER_TAGS, MAKER_TAG):
        dates, values = daily[tag]
        stats = window_stats(dates, values, *SEGMENTS26[2][1:3])
        row = rows.get(tag)
        if row is None:
            raise ValueError(f"{label} 的汇总里没有 {tag} 档")
        gaps = {key: abs(stats[key] - float(row[key])) for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown")}
        if not max(gaps.values()) <= c24.METRIC_TOL:
            raise ValueError(f"{label} 的 {tag} 档指标与由逐日净值重算的相差 {max(gaps.values()):.3e}（上限 {c24.METRIC_TOL:.0e}）")
        series.append((f"{label} 的 {tag} 档", dates, values, float(row["total_return"])))
    seals.append(seal_record26(label, window["oos_end"], series, WINDOWS["five_year"]["calendar"]))
    return {"n_days": int(window["n_days"]), "n_series": len(series), "sharpe_008": float(rows[BASE_TAG]["sharpe"]), "sharpe_015": float(rows[STRESS_TAG]["sharpe"]),
            "max_drawdown": float(rows[BASE_TAG]["max_drawdown"]), "total_return": float(rows[BASE_TAG]["total_return"]), "sharpe_maker": float(rows[MAKER_TAG]["sharpe"]),
            "total_return_maker": float(rows[MAKER_TAG]["total_return"]), "max_drawdown_maker": float(rows[MAKER_TAG]["max_drawdown"]), "source": source,
            "panel": PANEL_5Y + "/panel"}  # 报告里写相对仓根路径（入库汇总的 data.source 是本机绝对路径）


def _contrast_entry(
    views: Mapping[str, Mapping[str, Mapping[str, Any]]], weights: Mapping[str, float], settings: Mapping[str, Any], tags: Sequence[str], cache: dict[Any, Any], scope: str,
) -> dict[str, Any]:
    """一个登记对照在各档上的配对 Bootstrap。``c20.paired_contrast`` 的重采样缓存只按（场次集合, 起始日）取键，不含成本档与截止日——所以 ``cache``
    必须按 ``(scope, tag)`` 隔离（``scope`` 区分近期窗 / 5 年窗全期 / 早期段 / 近期段），否则第二个档会读到第一个档的对齐数据。"""
    entry: dict[str, Any] = {"weights": dict(weights)}
    for tag in tags:
        entry[tag] = {metric: c20.paired_contrast(views[tag], weights, metric=metric, start=None, boot=settings, cache=cache.setdefault((scope, tag), {})) for metric in ("sharpe", "total_return")}
    return entry


def build_p26_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十六横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    三个触发判定落盘的与重算的逐项比对；条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝。``scan``（DSR 的试验池扫描）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix = load_matrix(root)
    seals: list[dict[str, Any]] = []
    cache: dict[Any, Any] = {}

    # Track 1 / Track 3：三段指标与触发判定（落盘的与重算的逐项比对）
    carry = carry_inputs26(root, seals=seals)
    carry_trigger = k_carry26_verdict(carry, matrix)
    carry_consistency = trigger_consistency("K_CARRY26", json.loads((root / CARRY26_OUT / CARRY26_TRIGGER).read_text(encoding="utf-8")), carry_trigger, best_key="track1_best")
    statarb = statarb_trigger(root, matrix, seals=seals)
    statarb_consistency = trigger_consistency("K_STATARB", json.loads((root / STATARB_OUT / STATARB_TRIGGER).read_text(encoding="utf-8")), statarb, best_key="track3_best")

    # Track 2：14 个候选的登记核对与 K_SLOW
    slow = ce.p26_slow_trigger(root, matrix)
    order26 = ce.p26_candidate_order(matrix)
    slow_checks = {name: check_ai_input26(root, name, kind, matrix, seals) for name, kind in order26}
    slow_consistency = trigger_consistency("K_SLOW", json.loads((root / ce.P26_OUT_DIR / ce.P26_TRIGGER_FILE).read_text(encoding="utf-8")), slow, best_key="best")
    consistencies = {"K_CARRY26": carry_consistency, "K_SLOW": slow_consistency, "K_STATARB": statarb_consistency}
    drifted = [f"{gate}（{'、'.join(key for key, same in item['checks'].items() if not same)}）" for gate, item in consistencies.items() if not item["consistent"]]
    if drifted:
        raise ValueError(f"落盘的触发判定与按落盘汇总重算的不一致（过线与否 / 候选清单 / 逐候选判据 / 胜出者）：{'；'.join(drifted)}")

    # Track 4：条件触发的 Q_v3（未触发却落了盘、达触发却没跑齐，都拒绝）与 5 年窗
    passed = {"K_CARRY26": bool(carry_trigger["passed"]), "K_SLOW": bool(slow["passed"]), "K_STATARB": bool(statarb["passed"])}
    plan = q3_plan26(passed)
    landed_joint = sorted(path.name for path in (root / JOINT_DIR).glob("p26_q3_*") if path.is_dir())
    if landed_joint != sorted(plan):
        raise FileNotFoundError(f"Q_v3 联合运行的落盘与触发判定不符：已落盘 {landed_joint}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）")
    for run_id in (BASELINE_5Y, Q_BASE_5Y):
        if not (root / JOINT_DIR / run_id / "summary.json").is_file():
            raise FileNotFoundError(f"Track 4A 的必跑联合运行 {run_id} 尚未落盘")
    matrix24 = yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8"))
    expected24 = c24.joint_expectations(matrix24)
    recent_candidates = [run_id for run_id in plan if run_id not in (Q3_MK, Q3_5Y)]
    recent_sharpes = {
        run_id: c24._median([ec._read_summary(root / JOINT_DIR / run_id / "summary.json")["groups"][unit]["levels"][BASE_TAG]["metrics"].get("sharpe") for unit in GROUPS])
        for run_id in recent_candidates
    }
    best_q3 = max(recent_candidates, key=lambda run_id: (recent_sharpes[run_id], -recent_candidates.index(run_id))) if recent_candidates else None
    slow_source = str(slow["best"]["source"]) if slow["passed"] else None
    specs = joint_specs26(matrix, matrix24, plan, best_q3, slow_source=slow_source)
    all_runs = [BASELINE_RECENT, BASELINE_RECENT_MK, *specs]
    summaries = {run_id: ec._read_summary(root / JOINT_DIR / run_id / "summary.json") for run_id in all_runs}
    joint_checks: dict[str, Any] = {run_id: c24.check_joint_run(root, run_id, expected24[run_id], summaries[run_id], seals) for run_id in (BASELINE_RECENT, BASELINE_RECENT_MK)}
    joint_checks.update({run_id: check_joint_run26(root, run_id, specs[run_id], summaries[run_id], seals) for run_id in specs})
    for block in joint_checks.values():  # 阶段二十四的核对块不带逐档上限：两场基线都在近期窗上，上限就是注册常数（口径 K26-17）
        if block.get("netting_identity") is not None:
            block["netting_identity_tol"] = {"min": qp.NETTING_TOL, "max": qp.NETTING_TOL, "registered": qp.NETTING_TOL}
    by_tag: dict[str, dict[str, Any]] = {tag: {run_id: c24.joint_view(summaries[run_id], tag) for run_id in all_runs} for tag in JOINT_TAGS}
    if best_q3 is not None:
        identical = c24.taker_tiers_identical(summaries[Q3_MK], summaries[best_q3])
        if not identical["equal"]:
            raise ValueError(f"{Q3_MK} 的四个 Taker 档与 {best_q3} 不逐位相同（触价模型只在 Maker 档生效）")
    else:
        identical = None

    # 5 年窗：纯规则参照 + 两场 Q_v2（+ 胜出 Q_v3）的早期 / 近期 / 全期与三大崩盘切片
    rule_summary = json.loads((root / T3_5Y_DIR / "summary.json").read_text(encoding="utf-8"))
    rule = t3_daily(root, T3_5Y)
    rule_check = check_rule_run26(root, rule_summary, rule, seals)
    five_runs = [T3_5Y, Q_BASE_5Y, BASELINE_5Y, *([Q3_5Y] if best_q3 is not None else [])]
    five_year: dict[str, dict[str, Any]] = {}
    for run_id in five_runs:
        segments: dict[str, Any] = {}
        for tag in JOINT_TAGS:
            daily = {"rule": rule[tag]} if run_id == T3_5Y else by_tag[tag][run_id]["daily"]
            segments[tag] = run_segments(daily, SEGMENTS26)
        daily = {"rule": rule[BASE_TAG]} if run_id == T3_5Y else by_tag[BASE_TAG][run_id]["daily"]
        five_year[run_id] = {"segments": segments, "slices": {name: run_segments(daily, [(name, start, end, 0)])[name] for name, start, end in c9.P13_CRASHES}}
    rule_audit = json.loads((root / T3_5Y_AUDIT).read_text(encoding="utf-8"))
    for run_id in (Q_BASE_5Y, BASELINE_5Y, *([Q3_5Y] if best_q3 is not None else [])):
        early = c24._median([five_year[run_id]["segments"][BASE_TAG]["early_era"]["groups"][unit]["n_days"] for unit in GROUPS])
        if int(early) != int(SEGMENTS26[0][3]) or int(five_year[run_id]["segments"][BASE_TAG]["recent_era"]["n_days"]) != int(SEGMENTS26[1][3]):
            raise ValueError(f"{run_id} 的早期 / 近期段天数不是登记的 {SEGMENTS26[0][3]} / {SEGMENTS26[1][3]} 天")

    # 登记对照的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）
    early_end = SEGMENTS26[0][2]
    spans: dict[str, dict[str, dict[str, Any]]] = {"full_5y": by_tag, "early_era": {tag: {run_id: joint_views26(summary, tag, end=early_end) for run_id, summary in summaries.items()} for tag in JOINT_TAGS},
                                                  "recent_era": {tag: {run_id: joint_views26(summary, tag, start=RECENT) for run_id, summary in summaries.items()} for tag in JOINT_TAGS}}
    for tag in JOINT_TAGS:  # 纯规则参照只有一条账本：各段按同一条日收益截取
        for span, start, end in (("full_5y", None, None), ("early_era", None, early_end), ("recent_era", RECENT, None)):
            spans[span][tag][T3_5Y] = rule_view(rule, tag, T3_5Y, start=start, end=end)
    contrasts: dict[str, dict[str, float]] = {f"{run_id} − {BASELINE_RECENT}": {run_id: 1.0, BASELINE_RECENT: -1.0} for run_id in recent_candidates}
    bootstrap: dict[str, Any] = {name: _contrast_entry(by_tag, weights, settings, JOINT_TAGS, cache, "recent") for name, weights in contrasts.items()}
    if best_q3 is not None:
        bootstrap[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = _contrast_entry(by_tag, {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}, settings, (MAKER_TAG,), cache, "recent_mk")
    five_contrasts: dict[str, dict[str, float]] = {f"{BASELINE_5Y} − {Q_BASE_5Y}": {BASELINE_5Y: 1.0, Q_BASE_5Y: -1.0}, f"{BASELINE_5Y} − {T3_5Y}": {BASELINE_5Y: 1.0, T3_5Y: -1.0}}
    if best_q3 is not None:
        five_contrasts[f"{Q3_5Y} − {BASELINE_5Y}"] = {Q3_5Y: 1.0, BASELINE_5Y: -1.0}
    bootstrap_five = {name: {span: _contrast_entry(spans[span], weights, settings, JOINT_TAGS, cache, span) for span in ("full_5y", "early_era", "recent_era")} for name, weights in five_contrasts.items()}
    matrix_boot = matrix["promotion_gates_q_v3_dev_only"].get("bootstrap") or {}
    if boot is None and (  # 正式报告（没有注入设置）的 Bootstrap 必须与矩阵登记同值；测试注入的小样本除外
        (int(matrix_boot.get("block_days", 0)), int(matrix_boot.get("resamples", 0)), int(matrix_boot.get("seed", 0))) != (settings["block_days"], settings["n_boot"], settings["seed"])
        or abs(float(matrix_boot.get("ci_level", 0.0)) - settings["confidence"]) > 1e-12
    ):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")

    # 封存核验：每一份进入报告的输入都留有核验记录（Carry 3 + Track 2 的 14 个 + 统计套利 6 + 联合运行 + 纯规则参照 1）
    expected_inputs = len(CARRY26_RUNS) + len(order26) + len(statarb["candidates"]) + len(all_runs) + 1
    seal = c22.seal_verdict(seals, expected_inputs)
    baseline_view = by_tag[BASE_TAG][BASELINE_RECENT]
    got_book = {
        "recent_sharpe_008": baseline_view["sharpe"], "recent_ann_return": baseline_view["ann_return"], "recent_mdd": abs(float(baseline_view["max_drawdown"])),
        "recent_sharpe_015": by_tag[STRESS_TAG][BASELINE_RECENT]["sharpe"], "recent_touch_maker_sharpe": by_tag[MAKER_TAG][BASELINE_RECENT_MK]["sharpe"],
    }
    book_check = book_check26(got_book, BASELINE_BOOK)  # 任务书引用值与重算不符的如实披露（登记追加 7），门槛仍按矩阵登记值判定
    limits = dict(matrix["promotion_gates_q_v3_dev_only"]["criteria"])
    promotion = q_v3_promotion26(by_tag, five_year, recent_candidates, best_q3=best_q3, limits=limits, gate_1=gate_1, sealed=seal["sealed"])
    object_ = capacity_object(promotion)
    capacity = capacity_audit(root, str(object_["run_id"]))
    capacity["basis"] = object_["basis"]
    capacity["passed_all"] = object_["passed_all"]

    # 第七项观察：最新 DSR 试验池（只计本阶段及更早入库的运行）
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    scanned = {run["run_id"] for run in scan_data["included"]}
    gate7_codes = {name: name for name, kind in order26 if kind != "cell" and name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}
    composite = next(factor for factor in rule_audit["factors"] if factor["kind"] == "composite")

    def spec_view(spec: Mapping[str, Any], window: str) -> dict[str, Any]:
        return {"window": window, "ai_source": spec["ai_sources"][0], "ai_rules": spec["ai_rules"], "budget": spec["budget_name"], "netting": bool(spec["netting"]),
                "maker": spec["maker"], "carry_rules": None if spec.get("carry_rules") is None else dict(spec["carry_rules"]),
                "extra_legs": [list(item) for item in spec.get("extra_legs") or ()]}

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "recent": WINDOWS["recent"]["label"], "five_year": WINDOWS["five_year"]["label"]}, "boot": settings,
        "boot_registered": boot is None,  # 正式报告没有注入设置：Bootstrap 与矩阵登记同值（上面已核对）
        "track1": {"segments": carry, "trigger": carry_trigger, "landed_trigger": carry_consistency, "out_dir": CARRY26_OUT},
        "track2": {"trigger": slow, "landed_trigger": slow_consistency, "checks": slow_checks, "order": [list(item) for item in order26], "out_dir": ce.P26_OUT_DIR},
        "track3": {"trigger": statarb, "landed_trigger": statarb_consistency, "out_dir": STATARB_OUT},
        "track4a": {
            "runs": five_runs, "five_year": five_year, "rule_check": rule_check, "rule_audit": {
                "window": rule_audit["window"], "n_decision_days": rule_audit["n_decision_days"], "n_neutral_days": rule_audit["n_neutral_days"],
                "composite": composite["buckets"], "factors": [{key: factor[key] for key in ("name", "label")} for factor in rule_audit["factors"]], "formula_version": rule_audit["formula_version"],
            },
            "contrasts": {name: dict(weights) for name, weights in five_contrasts.items()}, "bootstrap": bootstrap_five, "taker_identical": identical,
        },
        "track4b": {
            "plan": plan, "best_q3": best_q3, "passed": dict(passed), "recent_candidates": recent_candidates, "recent_sharpes": recent_sharpes,
            "runs": joint_checks, "baseline": BASELINE_RECENT, "baseline_mk": BASELINE_RECENT_MK, "promotion": promotion, "baseline_book": got_book,
            "book_check": book_check,
            "contrasts": {name: dict(weights) for name, weights in contrasts.items()}, "bootstrap": bootstrap,
            "views": {tag: {run_id: {key: value for key, value in view.items() if key != "daily"} for run_id, view in by_tag[tag].items()} for tag in JOINT_TAGS},
            "specs": {run_id: spec_view(spec, str(spec["window"])) for run_id, spec in specs.items()},
            "baseline_specs": {run_id: spec_view(expected24[run_id], "recent") for run_id in (BASELINE_RECENT, BASELINE_RECENT_MK)},
        },
        "track4c": capacity,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7,
                  "not_in_scan": [name for name, kind in order26 if kind != "cell" and name not in scanned]},
        "checks": {
            "joint": joint_checks, "identity_max": max(block["identity"] for block in (*slow_checks.values(), *joint_checks.values())),
            "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_max": max(((block.get("netting_identity_tol") or {}).get("max") or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_registered": float(c24.NETTING_TOL),
            "n_verified_series": sum(block["n_verified"] for block in (*slow_checks.values(), *joint_checks.values())),
            "triggers_consistent": all(item["consistent"] for item in (carry_consistency, slow_consistency, statarb_consistency)),
        },
        "seal_check": seal, "caveats": list(P26_CAVEATS),
    }
    data["decisions"] = p26_decisions(data)
    data["answers"] = p26_answers(data)
    return {"markdown": render_p26_markdown(data), "data": jsonable(data)}


def p26_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部判决（只描述；由各段数据机械导出，不在渲染里另算）。"""
    promotion, capacity = data["track4b"]["promotion"], data["track4c"]
    return {
        "K_CARRY26": {"passed": data["track1"]["trigger"]["passed"], "best": data["track1"]["trigger"]["track1_best"], "trigger_run": data["track1"]["trigger"]["trigger_run"]},
        "K_SLOW": {"passed": data["track2"]["trigger"]["passed"], "best": data["track2"]["trigger"]["best"], "trigger_run": ce.P26_TRIGGER_RUN},
        "K_STATARB": {"passed": data["track3"]["trigger"]["passed"], "best": data["track3"]["trigger"]["track3_best"], "trigger_run": STATARB_TRIGGER_RUN},
        "q_v3": {"best_q3": promotion["best_q3"], "passed_all": promotion["passed_all"], "candidates": {run_id: {"n_passed": item["n_passed"], "passed": item["passed"], "failed": item["failed"], "undeterminable": item["undeterminable"]} for run_id, item in promotion["candidates"].items()}},
        "capacity": {"run_id": capacity["run_id"], "capital_usd": capacity["capacity_cap"]["capital_usd"], "note": capacity["capacity_cap"]["note"]},
        "nomination": "none",
    }


def p26_answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页五问直答（全部由 ``data`` 插值）。"""
    carry, slow, statarb, joint, capacity = data["track1"]["trigger"], data["track2"]["trigger"], data["track3"]["trigger"], data["track4b"], data["track4c"]
    five, promotion = data["track4a"]["five_year"], joint["promotion"]
    out: list[dict[str, str]] = []
    out.append({
        "q": "Q1 · 干净版 Carry 10% 能不能替换现役 Carry？",
        "a": (f"{'能：' if carry['passed'] else '不能：'}K_CARRY26 {'过线' if carry['passed'] else '不过线'}，Track1_best = `{carry['track1_best']}`；"
              + "；".join(
                  f"`{run_id}` 早期段 {_pct(block['values']['early_cum_ret'], signed=True)} 对基准 {_pct(block['values']['base_early_cum_ret'], signed=True)}、"
                  f"近期段 {_pct(block['values']['recent_cum_ret'], signed=True)} 对 {_pct(block['values']['base_recent_cum_ret'], signed=True)}、"
                  f"5 年 {_pct(block['values']['full_cum_ret'], signed=True)} 对 {_pct(block['values']['base_full_cum_ret'], signed=True)}"
                  f"（回撤 {_pct(block['values']['full_max_drawdown'])}，缺线强平 {block['values']['n_exit_stale']}，保证金减半 {block['values']['n_halvings']}）→ "
                  + ("过线" if block["passed"] else "不过线（" + "、".join(block["failed"]) + "）")
                  for run_id, block in carry["candidates"].items()
              ) + f"。联合运行 `{carry['trigger_run']}` {'触发' if carry['passed'] else '不跑'}。"),
    })
    best_slow = slow["best"]
    out.append({
        "q": "Q2 · 72H / 168H 慢周期异构 AI 能不能成为新支柱？",
        "a": (f"{'能：' if slow['passed'] else '不能：'}K_SLOW {'过线' if slow['passed'] else '不过线'}（14 个候选里过线 {slow['n_passed']} 个）；"
              + (f"Track2_best = `{best_slow['candidate']}`（0.08% 档跨组中位净夏普 {_num(best_slow['median_sharpe_008'])}、种子组极差 {_num(best_slow['seed_range_008'])}）。" if best_slow else "没有同时满足五条且种子组极差 ≤ 0.30 的候选。")
              + "各场：" + "；".join(
                  f"`{name}` {_num(item['median_sharpe_008'])} / 换手 {_num(item['ann_turnover'], 1)}×" for name, item in slow["candidates"].items() if item["kind"] != "cell"
              )
              + f"（换手上限 {float(slow['thresholds']['max_ann_turnover']):.0f}×；六个零重训格见下表）。"
              + f"联合运行 `{ce.P26_TRIGGER_RUN}` {'触发' if slow['passed'] else '不跑'}。"),
    })
    out.append({
        "q": "Q3 · 无监督 PCA / OU 统计套利有没有独立价值？",
        "a": (f"{'有：' if statarb['passed'] else '没有：'}K_STATARB {'过线' if statarb['passed'] else '不过线'}（6 个候选里过线 {statarb['n_passed']} 个）；"
              f"最好的是 `{statarb['best_run']['run']}`，5 年 0.08% 档净夏普 {_num(statarb['candidates'][statarb['best_run']['run']]['sharpe_008_5y'])}（门槛 "
              f"{float(statarb['thresholds']['min_sharpe_008_5y']):.2f}）；与 REGIME_D / T3 的相关性都很低（"
              + "、".join(f"{_num(item['abs_corr_vs_regime_d'])} / {_num(item['abs_corr_vs_t3'])}" for item in statarb["candidates"].values()) + "）。"
              f"联合运行 `{STATARB_TRIGGER_RUN}` 与统计套利腿{'启用' if statarb['passed'] else '不启用'}。"),
    })
    base5, qbase = five[BASELINE_5Y]["segments"], five[Q_BASE_5Y]["segments"]
    out.append({
        "q": "Q4 · 5 年全牛熊大考与 Q_v3 晋级：现役 Q_v2 站得住吗？新支柱接得进来吗？",
        "a": (f"5 年窗：`{Q_BASE_5Y}` 早期 / 近期 / 全期 0.08% 档净夏普 {_num(qbase[BASE_TAG]['early_era']['sharpe'])} / {_num(qbase[BASE_TAG]['recent_era']['sharpe'])} / {_num(qbase[BASE_TAG]['full_5y']['sharpe'])}，"
              f"`{BASELINE_5Y}` {_num(base5[BASE_TAG]['early_era']['sharpe'])} / {_num(base5[BASE_TAG]['recent_era']['sharpe'])} / {_num(base5[BASE_TAG]['full_5y']['sharpe'])}"
              f"（全期累计 {_pct(base5[BASE_TAG]['full_5y']['total_return'], signed=True)}、日线最大回撤 {_pct(base5[BASE_TAG]['full_5y']['max_drawdown'])}）。"
              + ("近期窗没有触发任何 Q_v3 联合运行。" if not joint["recent_candidates"] else
                 "近期窗 Q_v3：" + "；".join(
                     f"`{run_id}` 0.08% 档净夏普 {_num(data['track4b']['views'][BASE_TAG][run_id]['sharpe'])}（对基线 `{BASELINE_RECENT}` 的 {_num(data['track4b']['views'][BASE_TAG][BASELINE_RECENT]['sharpe'])}），五条门禁过 {item['n_passed']} / 5"
                     + (f"（{'、'.join(item['failed'])} 未过" + (f"；{'、'.join(item['undeterminable'])} 不可判定" if item['undeterminable'] else "") + "）" if not item["passed"] else "")
                     for run_id, item in promotion["candidates"].items()
                 ) + "。")
              + (f"胜出 Q_v3 = `{joint['best_q3']}`。" if joint["best_q3"] else "")
              + ("五条门禁全过的 Q_v3：" + "、".join(f"`{item['run_id']}`" for item in promotion["passed_all"]) + "（只描述，不触发盲测解封）。" if promotion["passed_all"] else "没有五条门禁全过的 Q_v3。")),
    })
    cap = capacity["capacity_cap"]
    out.append({
        "q": "Q5 · 1k ~ 1M USDT 的容量上限是多少？",
        "a": (f"审计对象 `{capacity['run_id']}`（{capacity['basis']}）：零冲击净夏普 {_num(capacity['base_sharpe'])}，五档净夏普衰减 "
              + " / ".join(f"{_tier_label(item['capital_usd'])} {_num(item['sharpe_decay'])}" for item in capacity["tiers"])
              + f"（衰减 ≤ {capacity['max_sharpe_decay']:.2f} 算无衰减）；容量上限 {_tier_money(cap['capital_usd']) + ' U' if cap['capital_usd'] is not None else '未触顶 / 低于最小档'}——{cap['note']}。"),
    })
    return out

# --------------------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------------------
def _book_note26(check: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """任务书引用的基线读数核对：全部一致时一句话；有不一致时逐项列出引用值与重算值，并写明门槛仍按登记值判定。"""
    def shown(item: Mapping[str, Any]) -> str:
        return "缺证" if item["recomputed"] is None else f"{item['recomputed']:.4f}"

    wrong = [key for key, item in check.items() if not item["consistent"]]
    if not wrong:
        return [f"任务书引用的基线读数核对：{len(check)} 项都与重算一致（按各自的引用位数四舍五入）。"]
    return [
        f"任务书引用的基线读数核对：{len(check) - len(wrong)} 项与重算一致，**{len(wrong)} 项不一致**——"
        + "；".join(f"{BOOK_LABELS[key]} 引用 {check[key]['quoted']:g}，重算 {shown(check[key])}" for key in wrong)
        + "。门槛仍按矩阵登记值判定（没有改写），是否为笔误请研发团队裁定。",
    ]


def _ci26(block: Mapping[str, Any], *, pct: bool = False) -> str:
    """配对 Bootstrap 的一格：点估计 [90% 区间]（``pct`` 时累计净收益差按百分比）。"""
    if ec._blank(block.get("ci_low")) or ec._blank(block.get("ci_high")):
        return "—"
    if pct:
        return f"{_pct(block['point'], 2, signed=True)} [{_pct(block['ci_low'], 2, signed=True)}, {_pct(block['ci_high'], 2, signed=True)}]"
    return f"{float(block['point']):+.3f} [{float(block['ci_low']):+.3f}, {float(block['ci_high']):+.3f}]"


def _ci_table(contrasts: Mapping[str, Mapping[str, Any]], tags: Sequence[str], metric: str) -> list[str]:
    """一组登记对照在 ``metric`` 上的配对 Bootstrap 表（逐档点估计与 90% 区间）。"""
    pct = metric == "total_return"
    unit = "累计净收益差" if pct else "净夏普差"
    rows = [(name, *[_ci26(entry[tag][metric], pct=pct) for tag in tags]) for name, entry in contrasts.items()]
    return _table(("对照", *[f"{tag} 档{unit} [90% 区间]" for tag in tags]), rows, left=1)


def _bootstrap26(contrasts: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """各登记对照 × 各档的配对 Bootstrap（只列该对照真正算过的档）。"""
    lines: list[str] = []
    for name, entry in contrasts.items():
        tags = [tag for tag in JOINT_TAGS if tag in entry]
        lines += [f"**{name}**", ""]
        for metric in ("sharpe", "total_return"):
            lines += [*_ci_table({name: entry}, tags, metric), ""]
    return lines


def _embedded(lines: list[str]) -> list[str]:
    """把 Track 1 / 3 / 4C 的独立 Markdown（去掉一级标题之后）嵌进横向对比：它们自己的二级标题降为三级。"""
    return [line if not line.startswith("## ") else "#" + line for line in lines]


def render_p26_markdown(data: Mapping[str, Any]) -> str:
    """横向对比的 Markdown（全部由 ``data`` 插值，不写死任何数字）。"""
    boot, seal, decisions, checks = data["boot"], data["seal_check"], data["decisions"], data["checks"]
    t1, t2, t3, t4a, t4b, cap = data["track1"], data["track2"], data["track3"], data["track4a"], data["track4b"], data["track4c"]
    ai_window = data["window"]["ai"]
    consistent = "一致" if checks["triggers_consistent"] else "**不一致**"
    sealed_text = "零越界" if data["sealed"] else "**未通过**"
    lines = [
        "# 阶段二十六 横向对比 · 干净版 Carry 10% / 慢周期 72H·168H 异构 AI / PCA·OU 统计套利 / 5 年 Q_v2·Q_v3 大考与容量审计", "",
        f"- 生成时间：{data['created_at']}；Gate 1 测试记录：**{data['gate_1']}**" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else ""),
        f"- 窗口：独立 AI 线 / Carry / 统计套利的 21 折开发验证窗 {ai_window['start']} ~ {ai_window['end']}（{ai_window['n_folds']} 折）；联合账户的 {data['window']['recent']}、"
        f"{data['window']['five_year']}",
        f"- 封存核验：{sealed_text}——{seal['checked_inputs']} / {seal['expected_inputs']} 份输入留有核验记录、{int(seal['n_series']):,} 条日收益序列，最晚的末日 {seal['max_end']}"
        "（开发与内部验证池的右端 2026-05-31；2026-06-01 起的封存盲测集与实盘前瞻封存区一个字节都没有读）",
        f"- 配对 Bootstrap：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']} × {float(boot['confidence']):.0%} 区间"
        + ("（与矩阵登记同值）" if data["boot_registered"] else "（测试注入的小样本设置）"), "",
        "## 首页五问", "",
    ]
    for item in data["answers"]:
        lines += [f"**{item['q']}**", "", item["a"], ""]

    # 判决一览
    slow_best = decisions["K_SLOW"]["best"]
    promotion = decisions["q_v3"]
    verdict_rows = [
        (
            "K_CARRY26", "过线" if decisions["K_CARRY26"]["passed"] else "不过线",
            f"{sum(item['passed'] for item in t1['trigger']['candidates'].values())} / {len(t1['trigger']['candidates'])}",
            (f"Track1_best = `{decisions['K_CARRY26']['best']}`，" if decisions["K_CARRY26"]["best"] else "")
            + f"联合运行 `{decisions['K_CARRY26']['trigger_run']}` {'触发' if decisions['K_CARRY26']['passed'] else '不跑'}",
        ),
        (
            "K_SLOW", "过线" if decisions["K_SLOW"]["passed"] else "不过线", f"{t2['trigger']['n_passed']} / {len(t2['trigger']['candidates'])}",
            (f"Track2_best = `{slow_best['candidate']}`（种子组极差 {_num(slow_best['seed_range_008'])}），" if slow_best else "")
            + f"联合运行 `{decisions['K_SLOW']['trigger_run']}` {'触发' if decisions['K_SLOW']['passed'] else '不跑'}",
        ),
        (
            "K_STATARB", "过线" if decisions["K_STATARB"]["passed"] else "不过线", f"{t3['trigger']['n_passed']} / {len(t3['trigger']['candidates'])}",
            (f"Track3_best = `{decisions['K_STATARB']['best']}`，" if decisions["K_STATARB"]["best"] else f"没有过线的候选（5 年净夏普最高的是 `{t3['trigger']['best_run']['run']}`），")
            + f"联合运行 `{decisions['K_STATARB']['trigger_run']}` {'触发' if decisions['K_STATARB']['passed'] else '不跑'}",
        ),
        (
            "Q_v3 五条晋级门禁", "—", f"全过 {len(promotion['passed_all'])} / {len(promotion['candidates'])}",
            ("、".join(f"`{item['run_id']}`" for item in promotion["passed_all"]) if promotion["passed_all"] else f"没有五条全过的 Q_v3（近期窗胜出候选 `{promotion['best_q3']}`）")
            + "；只描述，不触发盲测解封",
        ),
        (
            "容量审计对象", "—", "—", f"`{decisions['capacity']['run_id']}`（{cap['basis']}）；容量上限 "
            + ("未触顶" if decisions["capacity"]["capital_usd"] is None else f"{_tier_money(decisions['capacity']['capital_usd'])} U"),
        ),
    ]
    lines += ["## 判决一览（只描述，不触发盲测解封）", ""]
    lines += _table(("门槛", "判定", "过线", "胜出者 → 触发的联合运行"), verdict_rows, left=1)
    lines += [
        "",
        f"- 三个触发判定落盘的与重算的逐项{consistent}；账务恒等式最大误差 {checks['identity_max']:.1e}、轧差恒等式最大误差 {checks['netting_identity_max']:.1e}"
        f"（逐组逐档的上限 {checks['netting_identity_tol_max']:.1e}：注册常数 {checks['netting_identity_tol_registered']:.0e}，近期窗上就是它，"
        "5 年窗按窗口小时数与期末权益放大——口径 K26-17，见「口径与说明」）；"
        f"由日收益重算过指标的序列 {int(checks['n_verified_series']):,} 条。",
        "",
        "## 输入与封存核验", "",
    ]
    lines += _table(("输入", "登记右端", "序列条数", "最晚末日"), [(item["label"], item["right_edge"], _int(item["n_series"]), item["max_end"]) for item in seal["inputs"]], left=3)
    lines += ["", "联合运行的登记核对（运行名 / 阶段 / 窗口、AI 源与规则、预算档、轧差与 Maker 模型、配置快照里的保证金警戒与 Carry 段、逐组逐档的指标重算与恒等式）：", ""]
    rows = [
        (
            f"`{run_id}`", WINDOW_LABELS26[block.get("window", "recent")], f"`{block['ai_source']}`", f"`{block['ai_rules']}`", block["budget"], "是" if block["netting"] else "否",
            "1H 触价回退" if block["maker"] == qp.BAR_TOUCH else "理想",
            "、".join(block.get("extra_legs") or ()) or "—", _int(block["n_days"]), _int(block["n_verified"]), f"{block['identity']:.1e}",
            "—" if block.get("netting_identity") is None else f"{block['netting_identity']:.1e}",
            "—" if block.get("netting_identity_tol") is None else f"{block['netting_identity_tol']['max']:.1e}", _num(block.get("elapsed_sec"), 0),
        )
        for run_id, block in checks["joint"].items()
    ]
    lines += _table(
        ("运行", "窗口", "AI 预测源", "AI 规则", "预算", "轧差", "Maker 模型", "扩展 AI 腿", "天数", "重算过指标的序列", "账务恒等式最大误差", "轧差恒等式最大误差", "轧差恒等式上限", "用时（秒）"),
        rows, left=5,
    )

    # Track 1
    lines += [
        "", "## Track 1 · 干净版 Carry 10%", "",
        f"- 落盘的触发判定（`{t1['out_dir']}/trigger.json`）与重算逐项{'一致' if t1['landed_trigger']['consistent'] else '**不一致**'}。", "",
        *_embedded(render_carry26_markdown(t1["segments"], t1["trigger"], title=False)), "",
    ]

    # Track 2
    trigger, limits = t2["trigger"], t2["trigger"]["thresholds"]
    kinds = {"run": "训练场", "blend": "融合", "cell": "格"}
    lines += [
        "", "## Track 2 · 慢周期 72H / 168H 异构 AI", "",
        f"- 落盘的触发判定（`{t2['out_dir']}/trigger.json`）与重算逐项{'一致' if t2['landed_trigger']['consistent'] else '**不一致**'}；"
        f"候选 {len(trigger['candidates'])} 个（4 场 LightGBM + 2 场 MLP + 2 场融合 + 6 个零重训格），过线 {trigger['n_passed']} 个。", "",
    ]
    rows = []
    for name, item in trigger["candidates"].items():
        execution = f"{item['path']} 路径"
        if item["mode"] != "off":
            execution += f" + {item['mode']}"
        if int(item["stride"]) != 1:
            execution += f" / 每 {item['stride']} 日决策"
        rows.append((
            f"`{name}`", kinds[item["kind"]], execution, _num(item["median_sharpe_008"]), _num(item["median_sharpe_015"]), _num(item["recent10_sharpe_008"]),
            _num(item["seed_range_008"]), f"{_num(item['ann_turnover'], 1)}×", _num(item["abs_corr_vs_regime_d"]), f"{sum(bool(value) for value in item['checks'].values())} / {len(item['checks'])}",
            "过线" if item["passed"] else "不过线", "是" if item["q3_eligible"] else "否",
        ))
    lines += _table(
        ("候选", "类别", "执行", "净夏普 0.08%（中位）", "净夏普 0.15%（中位）", "近 10 折净夏普", "种子组极差", "年化单边换手", "对 REGIME_D 的相关系数绝对值", "K_SLOW 五条", "判定", "可进 Q_v3"),
        rows, left=3,
    )
    lines += [
        "",
        f"门槛：净夏普 0.08% ≥ {float(limits['min_sharpe_008']):.2f}、0.15% ≥ {float(limits['min_sharpe_015']):.2f}、近 10 折 ≥ {float(limits['min_recent10_sharpe_008']):.2f}、"
        f"年化单边换手 ≤ {float(limits['max_ann_turnover']):.0f}×、对 REGIME_D 的相关系数绝对值 ≤ {float(limits['max_abs_corr_vs_regime_d']):.2f}；"
        f"进 Q_v3 另要求种子组极差 ≤ {float(limits[ce.P26_MAX_SEED_RANGE]):.2f}。", "",
        "登记核对与训练 / 回放诊断：", "",
    ]
    rows = []
    for name, item in t2["checks"].items():
        rows.append((
            f"`{name}`", kinds[item["kind"]], f"`{item['source']}`" + ("" if item["model"] is None else f"（{item['model']}，{item['n_features']} 维）"),
            _num(item["elapsed_sec"], 0), _int(item["workers"]), _int(item["n_verified"]), f"{item['identity']:.1e}",
        ))
    lines += _table(("候选", "类别", "预测源 / 模型", "用时（秒）", "进程数", "重算过指标的序列", "账务恒等式最大误差"), rows, left=3)
    gate7 = data["gate7"]
    lines += [
        "",
        f"第七项观察门槛（只观察、不作一票否决）：最新 DSR 试验池 {int(gate7['pool']['n_runs'])} 场、`n_raw` {int(gate7['pool']['n_raw'])}、`N_eff` {_num(gate7['pool']['n_eff'], 4)}"
        f"（只计本阶段及更早入库的运行：{gate7['pool_until']}）；中位集成组 `DSR(N_eff)` ≥ {gate7['threshold']} 的训练场 / 融合 {gate7['n_passed']} / {len(gate7['by_code'])}，"
        f"三个集成组全过 {gate7['n_all_groups_passed']} / {len(gate7['by_code'])}"
        + (f"；不在试验池扫描里的：{'、'.join(gate7['not_in_scan'])}" if gate7["not_in_scan"] else "") + "。",
    ]
    if gate7["by_code"]:
        lines += ["", *_table(
            ("候选", "中位集成组", "DSR(N_eff)", "DSR(N_raw)", "过线的集成组"),
            [(f"`{name}`", item["unit"], _num(item["dsr_neff"], 4), _num(item["dsr_nraw"], 4), f"{item['n_passed']} / {item['n_units']}") for name, item in gate7["by_code"].items()], left=2,
        )]

    # Track 3
    lines += [
        "", "## Track 3 · 无监督 PCA / OU 统计套利", "",
        f"- 落盘的触发判定（`{t3['out_dir']}/trigger.json`）与重算逐项{'一致' if t3['landed_trigger']['consistent'] else '**不一致**'}。", "",
        *_embedded(render_statarb_markdown(t3["trigger"], title=False)), "",
    ]

    # Track 4A
    five, audit, rule_check = t4a["five_year"], t4a["rule_audit"], t4a["rule_check"]
    labels = {T3_5Y: "T3_ASVOL（纯规则三支柱）", Q_BASE_5Y: "Q1_GUARD 原型（T3_ASVOL + 0.60x p13a_base）", BASELINE_5Y: "Q_v2（T3_ASVOL + 1.00x REGIME_D，轧差，触价 Maker）", Q3_5Y: "胜出 Q_v3（5 年窗 + 触价 Maker）"}
    lines += [
        "", "## Track 4A · 完整 5 年全牛熊大考", "",
        f"- 纯规则参照 `{T3_5Y}`：0.08% 档净夏普 {_num(rule_check['sharpe_008'])}、0.15% 档 {_num(rule_check['sharpe_015'])}、Maker 档 {_num(rule_check['sharpe_maker'])}、"
        f"0.08% 档累计净收益 {_pct(rule_check['total_return'], signed=True)}、日线最大回撤 {_pct(rule_check['max_drawdown'])}（{rule_check['n_days']:,} 天；由逐日净值重算，与入库汇总一致；面板 `{rule_check['panel']}`）。",
        f"- {WINDOWS['five_year']['label']} = 早期段 {SEGMENTS26[0][1]} ~ {SEGMENTS26[0][2]}（{SEGMENTS26[0][3]:,} 天）+ 近期段 {SEGMENTS26[1][1]} ~ {SEGMENTS26[1][2]}（{SEGMENTS26[1][3]:,} 天）；"
        "指标由各集成组 × 各档的日收益按段起点重新基化（跨组中位数）；纯规则参照只有一条账本。", "",
    ]
    tiers = ((BASE_TAG, "0.08%"), (STRESS_TAG, "0.15%"), (MAKER_TAG, "Maker"))
    rows = []
    for run_id in t4a["runs"]:
        for tag, suffix in tiers:
            for name, _, _, _ in SEGMENTS26:
                block = five[run_id]["segments"][tag][name]
                first = tag == BASE_TAG and name == SEGMENTS26[0][0]
                rows.append((
                    f"`{run_id}`" if first else "", labels.get(run_id, run_id) if first else "", suffix, SEGMENT_LABELS26[name], _num(block["sharpe"]), _pct(block["ann_return"]),
                    _pct(block["total_return"], signed=True), _pct(block["max_drawdown"]), _num(block["calmar"]),
                ))
    lines += _table(("运行", "构成", "成本档", "段", "净夏普", "年化收益", "累计净收益", "日线最大回撤", "卡玛"), rows, left=4)
    lines += ["", "三大崩盘切片（基准档，按切片起点重新基化）：", ""]
    rows = []
    for run_id in t4a["runs"]:
        for index, (name, start, end) in enumerate(c9.P13_CRASHES):
            block = five[run_id]["slices"][name]
            rows.append((f"`{run_id}`" if index == 0 else "", f"{name}（{start} ~ {end}）", _num(block["sharpe"]), _pct(block["total_return"], signed=True), _pct(block["max_drawdown"])))
    lines += _table(("运行", "切片", "净夏普", "累计净收益", "日线最大回撤"), rows, left=2)
    composite = audit["composite"]
    lines += [
        "",
        f"分支柱复核表（`{T3_5Y_AUDIT}`，只读诊断；{audit['window']['start']} ~ {audit['window']['end']}，{int(audit['n_decision_days']):,} 个决策日，合成得分取中性的 {int(audit['n_neutral_days']):,} 天）："
        "`R0_DEF` 合成得分的三分位 × 支柱年化夏普 / 日均 bps，是阶段二十四 Track 2 复核表的 5 年窗版本——阶段二十四只在近期窗上看过「CTA 低得分强、Carry 高得分强」，"
        "这张表看它在完整的 2021 ~ 2026 上是否同样成立。", "",
    ]
    pillars = (("total", "总账户"), ("cta", "CTA"), ("carry", "Carry"), ("oi", "OI_Rev"))
    rows = []
    for bucket in ("low", "mid", "high", "na"):
        rows.append((
            c24.BUCKET_LABELS[bucket], *[_num(composite[pillar][bucket]["sharpe"], 2) for pillar, _ in pillars], *[_num(composite[pillar][bucket]["mean_bps"], 1) for pillar, _ in pillars],
            *[_int(composite[pillar][bucket]["n_days"]) for pillar, _ in pillars],
        ))
    lines += _table(("得分桶", *[f"{label} 夏普" for _, label in pillars] + [f"{label} 日均 bps" for _, label in pillars] + [f"{label} 天数" for _, label in pillars]), rows, left=1)
    lines += ["", "5 年窗登记对照的配对 Bootstrap（全期 / 早期段 / 近期段）：", ""]
    for span, title in (("full_5y", "全期"), ("early_era", "早期段"), ("recent_era", "近期段")):
        lines += [f"**{title}**", ""]
        for metric in ("sharpe", "total_return"):
            lines += [*_ci_table({name: entry[span] for name, entry in t4a["bootstrap"].items()}, JOINT_TAGS, metric), ""]
    if t4a["taker_identical"] is not None:
        lines += [f"- `{Q3_MK}` 的四个 Taker 档与胜出候选逐位相同（触价模型只在 Maker 档生效）：{'是' if t4a['taker_identical']['equal'] else '**否**'}。", ""]

    # Track 4B
    promotion, specs, views = t4b["promotion"], t4b["specs"], t4b["views"]
    plan_text = "、".join(f"`{run}`" for run in t4b["plan"]) or "（空：没有任何 Q_v3 联合运行被触发）"
    lines += [
        "", "## Track 4B · 双窗 Q_v3 联合验收（近期窗对照 `p24_q_regd_10_net`）", "",
        f"- 触发清单：{plan_text}"
        + (f"；近期窗胜出 Q_v3 = `{t4b['best_q3']}`（近期窗 0.08% 档跨组中位净夏普最高）。" if t4b["best_q3"] is not None else "。"), "",
    ]
    if t4b["plan"]:
        base_spec = t4b["baseline_specs"][BASELINE_RECENT]
        rows = []
        for run_id in (BASELINE_RECENT, *t4b["recent_candidates"]):
            spec = specs.get(run_id, base_spec)
            view, stress, maker = views[BASE_TAG][run_id], views[STRESS_TAG][run_id], views[MAKER_TAG][run_id]
            label = f"Q_v2 基线（AI 腿 `{spec['ai_source']}`，规则 `{spec['ai_rules']}`）" if run_id == BASELINE_RECENT else Q3_LABELS.get(run_id, run_id)
            rows.append((
                f"`{run_id}`", WINDOWS[spec["window"]]["label"], spec["budget"], "是" if spec["netting"] else "否", spec["maker"].replace("_", " "), label, _num(view["sharpe"]),
                _pct(view["ann_return"]), _pct(view["total_return"], signed=True), _pct(view["max_drawdown"]), _num(stress["sharpe"]), _num(maker["sharpe"]), _pct(view["min_margin_ratio"]),
                _num(view["n_triggers"], 1),
            ))
        lines += _table(
            ("运行", "窗口", "AI 预算", "轧差", "Maker 模型", "构成", "净夏普 0.08%", "年化收益", "累计净收益", "日线最大回撤", "净夏普 0.15%", "净夏普 Maker", "最低保证金率", "降杠杆触发"),
            rows, left=6,
        )
        if Q3_MK in t4b["plan"]:
            lines += [
                "",
                f"- `{Q3_MK}`（胜出 Q_v3 的触价 Maker 核验）：Maker 档净夏普 {_num(views[MAKER_TAG][Q3_MK]['sharpe'])}；同一配置的 Taker 档与胜出候选逐位相同"
                f"（{'是' if t4a['taker_identical']['equal'] else '**否**'}），基线的触价核验 `{BASELINE_RECENT_MK}` 为 {_num(views[MAKER_TAG][BASELINE_RECENT_MK]['sharpe'])}"
                f"（理想 Maker 档 {_num(views[MAKER_TAG][BASELINE_RECENT]['sharpe'])}）。", "",
            ]
        lines += ["Q_v3 五条晋级门禁（纯开发窗；③ 的触价 Maker 与 ④ 的 5 年窗只对胜出候选判定）：", ""]
        rows = []
        for run_id, item in promotion["candidates"].items():
            c = item["checks"]
            third = f"{_num(c['c']['sharpe_015'], 4)} / " + ("未跑触价 Maker，不可判定" if not c["c"]["determinable"] else f"{_num(c['c']['touch_maker_sharpe'], 4)}")
            third += f"（{_yes(c['c']['passed']) if c['c']['determinable'] else '—'}）"
            fourth = ("未跑 5 年窗，不可判定" if not c["d"]["determinable"] else
                      f"5 年 {_num(c['d']['full_5y_sharpe'], 4)} 对基线 {_num(c['d']['baseline_full_5y_sharpe'], 4)}；早期段 {_num(c['d']['early_sharpe'], 4)} 对 {_num(c['d']['baseline_early_sharpe'], 4)}")
            fourth += f"（{_yes(c['d']['passed']) if c['d']['determinable'] else '—'}）"
            rows.append((
                f"`{run_id}`",
                f"{_num(c['a']['sharpe'], 4)} / {_pct(c['a']['ann_return'])}（{_yes(c['a']['passed'])}）",
                f"{_pct(c['b']['max_drawdown'])} / 卡玛 {_num(c['b']['calmar'], 3)}（基线 {_num(c['b']['baseline_calmar'], 3)}；{_yes(c['b']['passed'])}）",
                third, fourth,
                f"{_pct(c['e']['min_margin_ratio'])} / {_int(c['e']['n_deleverage_triggers'])} / Gate 1 {c['e']['gate_1']} / 封存{'零越界' if c['e']['sealed'] else '越界'}（{_yes(c['e']['passed'])}）",
                f"{item['n_passed']} / {len(c)}", "全过" if item["passed"] else "不全过",
            ))
        lines += _table(("候选", "① 近期净夏普 / 年化", "② 回撤 / 卡玛", "③ 0.15% / 触价 Maker", "④ 5 年窗", "⑤ 保证金率 / 降杠杆 / Gate 1 / 封存", "过线", "判定"), rows, left=1)
        book = t4b["baseline_book"]
        lines += [
            "",
            "门槛：" + "；".join(text for _, text in PROMOTION_ITEMS) + "。", "",
            f"基线 `{BASELINE_RECENT}` 的读数（重算）：近期 0.08% 档净夏普 {_num(book['recent_sharpe_008'], 4)}、年化收益 {_pct(book['recent_ann_return'])}、"
            f"日线最大回撤 {_pct(-float(book['recent_mdd']))}、0.15% 档 {_num(book['recent_sharpe_015'], 4)}、触价 Maker {_num(book['recent_touch_maker_sharpe'], 4)}。",
            *_book_note26(t4b["book_check"]),
            "",
            "近期窗登记对照的配对 Bootstrap：", "",
        ]
        lines += _bootstrap26(t4b["bootstrap"])
    lines += ["", "## Track 4C · 资金容量与市场冲击审计", ""]
    lines += _embedded(render_capacity_markdown(cap, title=False))
    lines += ["## 口径与说明", "", *[f"- {text}" for text in data["caveats"]], ""]
    return "\n".join(lines)
