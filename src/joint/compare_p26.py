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
from collections.abc import Mapping, Sequence
from datetime import datetime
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
from ..indep_ai import compare_p23 as c23
from ..indep_ai import eval_common as ec
from ..indep_ai.report import jsonable
from ..stat_arb import backtester as sbt
from ..stat_arb import pipeline as spl
from . import compare_p24 as c24
from . import compare_p25 as c25

__all__ = [
    "OUT_DIR", "STAGE", "build_carry26", "carry_inputs26", "k_carry26_verdict", "load_statarb_summary", "render_carry26_markdown", "render_statarb_markdown",
    "statarb_best_run", "statarb_trigger", "write_carry26_outputs", "write_statarb_outputs",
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


def render_carry26_markdown(data: Mapping[str, Any], trigger: Mapping[str, Any]) -> list[str]:
    """Track 1 的三段指标与 K_CARRY26 判定（``segments.md``；全部由 ``data`` / ``trigger`` 插值）。"""
    limits = trigger["thresholds"]
    lines = [f"# 阶段二十六 Track 1 · 干净版 Carry 10% 成本回本线 · 三段指标与 {trigger['gate']} 判定", ""]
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
    first, first_other = next(k for k, item in enumerate(dates) if item >= day), next(k for k, item in enumerate(other_dates) if item >= day)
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


def render_statarb_markdown(trigger: Mapping[str, Any]) -> list[str]:
    """Track 3 的候选表与 K_STATARB 判定（``statarb.md``；全部由 ``trigger`` 插值）。"""
    limits = trigger["thresholds"]
    candidates = trigger["candidates"]
    lines = [
        f"# 阶段二十六 Track 3 · 无监督 PCA / OU 统计套利 · {trigger['gate']} 判定", "",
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
