"""【阶段四 Stage 2】纯规则 CTA v2 与 AI Meta-Labeling 的双分支横向对比与擂台裁决（docs/PHASE4_STAGE2_SPEC.md 第 4 节）。

脚本入口见 ``scripts/compare_phase4_s2.py``。只读取已落盘的汇总，不重跑、不重算回测、不调参：

* **分支一**（含 Stage 1 基线）：``reports/cta/<run_id>/summary.json``——P4-Run3、R1、R2、R3；
* **分支二**：``reports/meta_ai/<run_id>/summary.json``（经 ``run_phase4_cta.py --entry-multipliers`` 回放的统一账本）
  与同目录的 ``ai_diagnostics.json``（训练侧诊断：逐折 AUC / Brier、校准分箱、取舍、特征重要性）。

本模块属于分支一，**不导入** ``src.meta_ai``：分支二的数字全部来自上述 JSON 文件（文件接口）。

门槛与裁决（规格书第 4 节）
--------------------------
* **Gate 1**：``uv run pytest -q`` 全绿——汇总文件里没有，由调用方经命令行如实告知；
* **最低交易线**：3 年样本外已平仓笔数 ``>= 300``，低于 300 笔标注「交易数不足（未通过）」；
* **Gate 3**：净夏普 ``>= 1.5`` 且最大回撤 ``<= 20%`` 且交易笔数 ``>= 300``；
* **双分支优胜判据**：AI 实验必须同时满足——(1) ``>= 300`` 笔；(2) **同等回撤**：最大回撤不深于最优纯规则分支；
  (3) 净夏普高出最优纯规则分支至少 ``+0.15``；(4) OOS AUC ``> 0.53``。任一不满足即「优先采用纯规则分支」。
  「最优纯规则分支」取满足最低交易线的纯规则实验里净夏普最高的一场（都不满足时取净夏普最高的一场并注明）。
* **夏普弹性**（只读诊断）：各实验在单边 ``0.05%`` 与基准 ``0.08%`` 两档成本下的净夏普之差。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, UTC
from .compare import (
    BASE_COST, BTC_LABEL, GATE_1_LABELS, GATE_1_STATUSES, PERIODS, STRESS_COSTS, _clock, _cost_key, _num, _pct, _read_summary,
    _stress_cells, _stress_index, _table, _yearly_cells,
)

REPORT_FILES: tuple[str, ...] = ("comparison.md", "comparison.json")
CTA_REPORTS_DIR = "reports/cta"
AI_REPORTS_DIR = "reports/meta_ai"
OUT_DIR = "reports/cta/phase4_stage2_dual_branch"
RULE, AI = "rule", "ai"
MIN_TRADES = 300
GATE3_SHARPE = 1.5
GATE3_MAX_DRAWDOWN = -0.20
AI_SHARPE_EDGE = 0.15
AI_AUC_FLOOR = 0.53
CHEAP_COST = 0.0005
TRADE_LINE_FAIL = "交易数不足（未通过）"
CORE_KEYS: tuple[str, ...] = (
    "total_return", "ann_return", "ann_vol", "sharpe", "calmar", "max_drawdown", "realized_btc_beta",
)
TRADE_KEYS: tuple[str, ...] = ("n_trades", "win_rate", "profit_factor", "sum_price_pnl", "sum_funding_pnl", "sum_fees")
FOLD_KEYS: tuple[str, ...] = (
    "fold", "test_start", "test_end", "n_train", "n_purged", "train_base_rate", "fallback", "n_test", "n_test_labeled",
    "test_win_rate", "auc", "brier",
)


@dataclass(frozen=True)
class S2Run:
    run_id: str
    label: str
    branch: str  # rule = 分支一纯规则（含 Stage 1 基线）；ai = 分支二（经统一账本回放）
    change: str


RUNS: tuple[S2Run, ...] = (
    S2Run("p4_cta_ls_fguard", "P4-Run3", RULE, "Stage 1 基线：多空趋势 CTA + 资金费率防拥挤减仓（无波动率目标）"),
    S2Run("p4s2_cta_r1_slow", "R1", RULE, "相对 P4-Run3：Donchian 60、TSMOM 30/90/240、k_atr 4.0、止损后冷静期 6 根、目标波动 18%"),
    S2Run("p4s2_cta_r2_micro", "R2", RULE, "相对 R1：主动买卖失衡确认、min_er_20 0.20、防追高 3.5ATR、拥挤仓位直接跳过"),
    S2Run("p4s2_cta_r3_partial_tp", "R3", RULE, "相对 R2：+2R 分批止盈 50% 并把止损推到保本位"),
    S2Run("p4s2_ai_a1_filter", "A1", AI, "接在 P4-Run3 候选池上：LightGBM 盈利概率 p ≥ 0.38 放行、否则跳过；目标波动 18%"),
    S2Run("p4s2_ai_a2_sizing", "A2", AI, "同上，连续缩放 meta_mult = clip((p − 0.30) / 0.25, 0, 1)"),
)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def _display(path: Path) -> str:
    """入库报告里的路径统一成相对仓库根目录的正斜杠形式（与操作系统、当前工作目录无关）；仓库之外的原样用正斜杠。"""
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else resolved.as_posix()


def _score(value: Any) -> float:
    """用于比较大小的净夏普：缺失按负无穷。"""
    return float("-inf") if _blank(value) else float(value)


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def load_run(run: S2Run, cta_reports_dir: Path, ai_reports_dir: Path) -> dict[str, Any]:
    """一场实验的对比指标：纯规则取 ``reports/cta``，AI 取 ``reports/meta_ai``（回放汇总 + 训练诊断）。"""
    reports_dir = ai_reports_dir if run.branch == AI else cta_reports_dir
    summary = _read_summary(reports_dir, run.run_id)
    if summary.get("smoke"):
        raise ValueError(f"{run.run_id} 的汇总来自冒烟测试（合成面板），不能进入对比报告")
    row: dict[str, Any] = {
        "run_id": run.run_id,
        "label": run.label,
        "branch": run.branch,
        "change": run.change,
        "config_line": summary["config_line"],
        "reports_dir": _display(reports_dir),
        "window": {key: summary["window"].get(key) for key in ("oos_start", "oos_end", "n_days", "n_months")},
        "metrics": {key: summary["metrics"].get(key) for key in CORE_KEYS},
        "stress": list(summary["stress"]),
        "trades": {key: summary["trades"].get(key) for key in TRADE_KEYS},
        "yearly": summary["yearly"],
        "acceptance": summary["acceptance"],
    }
    if run.branch == AI:
        path = reports_dir / run.run_id / "ai_diagnostics.json"
        if not path.exists():
            raise FileNotFoundError(f"缺少分支二的训练诊断: {path}（先运行 scripts/run_phase4_meta_ai.py）")
        diagnostics = json.loads(path.read_text(encoding="utf-8"))
        if diagnostics.get("smoke"):
            raise ValueError(f"{run.run_id} 的训练诊断来自冒烟测试，不能进入对比报告")
        consumed = (summary.get("stage2") or {}).get("entry_multipliers", {}).get("n_rows")
        produced = diagnostics["mapping_stats"]["n_rows"]
        if consumed != produced:
            raise ValueError(f"{run.run_id} 的回放读入了 {consumed} 行乘数，但训练产出的是 {produced} 行：回放与乘数表不是同一次产物")
        for key in ("oos_start", "oos_end"):
            if diagnostics["window"][key] != summary["window"][key]:
                raise ValueError(f"{run.run_id} 的训练窗口与回放窗口不一致（{key}）")
        row["ai"] = {
            "mapping": diagnostics["params"]["mapping"],
            "mapping_stats": diagnostics["mapping_stats"],
            "n_folds": int(diagnostics["window"]["n_folds"]),
            "oos": diagnostics["oos"],
            "folds": [{key: fold.get(key) for key in FOLD_KEYS} for fold in diagnostics["folds"]],
            "calibration": diagnostics["calibration"],
            "selection": diagnostics["selection"],
            "tail_audit": diagnostics["tail_audit"],
            "importance": diagnostics["importance"],
        }
    return row


def run_gates(metrics: dict[str, Any], n_trades: Any) -> dict[str, Any]:
    """最低交易线与 Gate 3（基准成本档）。"""
    sharpe, drawdown = metrics.get("sharpe"), metrics.get("max_drawdown")
    enough = n_trades is not None and int(n_trades) >= MIN_TRADES
    return {
        "n_trades": int(n_trades) if n_trades is not None else None,
        "enough_trades": bool(enough),
        "sharpe_ge_1.5": bool(sharpe is not None and sharpe >= GATE3_SHARPE),
        "max_drawdown_within_20pct": bool(drawdown is not None and drawdown >= GATE3_MAX_DRAWDOWN),
        "gate_3": bool(
            enough and sharpe is not None and sharpe >= GATE3_SHARPE and drawdown is not None and drawdown >= GATE3_MAX_DRAWDOWN
        ),
    }


def adjudicate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """双分支优胜裁决（见模块文档）。给每场实验补上 ``gates``，返回最优纯规则、各 AI 实验的逐项判定与最终结论。"""
    for row in runs:
        row["gates"] = run_gates(row["metrics"], row["trades"]["n_trades"])
    rules = [row for row in runs if row["branch"] == RULE]
    eligible = [row for row in rules if row["gates"]["enough_trades"]] or rules
    best = max(eligible, key=lambda row: _score(row["metrics"]["sharpe"]))
    best_sharpe, best_drawdown = best["metrics"]["sharpe"], best["metrics"]["max_drawdown"]
    verdicts = []
    for row in (item for item in runs if item["branch"] == AI):
        sharpe, drawdown, auc = row["metrics"]["sharpe"], row["metrics"]["max_drawdown"], row["ai"]["oos"]["auc"]
        checks = {
            "enough_trades": row["gates"]["enough_trades"],
            "same_drawdown": bool(drawdown is not None and best_drawdown is not None and drawdown >= best_drawdown),
            "sharpe_edge": bool(sharpe is not None and sharpe >= _score(best_sharpe) + AI_SHARPE_EDGE),
            "auc_above_floor": bool(auc is not None and auc > AI_AUC_FLOOR),
        }
        verdicts.append(
            {
                "run_id": row["run_id"], "label": row["label"], "sharpe": sharpe, "max_drawdown": drawdown, "oos_auc": auc,
                "best_rule": best["label"], "best_rule_sharpe": best_sharpe, "best_rule_max_drawdown": best_drawdown,
                **checks, "ai_wins": all(checks.values()),
            }
        )
    winner = max((item for item in verdicts if item["ai_wins"]), key=lambda item: _score(item["sharpe"]), default=None)
    return {
        "best_rule": {
            "run_id": best["run_id"], "label": best["label"], "sharpe": best_sharpe, "max_drawdown": best_drawdown,
            "meets_trade_line": best["gates"]["enough_trades"],
        },
        "ai": verdicts,
        "winner": winner["label"] if winner else None,
    }


def build_s2_comparison(
    cta_reports_dir: Path, ai_reports_dir: Path, *, gate_1: str = "unknown", gate_1_note: str = ""
) -> dict[str, Any]:
    """读取六场实验的汇总与分支二诊断，整理成对比报告的数据（见 :func:`comparison_markdown`）。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    runs = [load_run(run, cta_reports_dir, ai_reports_dir) for run in RUNS]
    windows = {(row["window"]["oos_start"], row["window"]["oos_end"], row["window"]["n_days"]) for row in runs}
    if len(windows) != 1:
        raise ValueError(f"六场实验的样本外窗口不一致: {sorted(windows)}")
    verdict = adjudicate(runs)
    base_summary = _read_summary(cta_reports_dir, RUNS[0].run_id)  # BTC 买入持有参照取自 P4-Run3 的汇总（它不依赖交易规则）
    btc_stress = base_summary["btc_buy_and_hold"]["stress"]

    def elasticity(label: str, run_id: str, stress: list[dict[str, Any]]) -> dict[str, Any]:
        indexed = _stress_index(stress)
        return {
            "label": label, "run_id": run_id,
            "sharpe_cheap": indexed.get(_cost_key(CHEAP_COST), {}).get("sharpe"),
            "sharpe_base": indexed.get(_cost_key(BASE_COST), {}).get("sharpe"),
            "delta": _sharpe_delta(stress),
        }

    # 四档成本一律保存成“带 cost_one_way 的行列表”（与各场 summary.json 相同）：JSON 往返无损，读回来能原样重排报告
    return {
        "title": "阶段四 Stage 2 双分支横向对比（纯规则 CTA v2：P4-Run3 / R1 / R2 / R3；AI Meta-Labeling：A1 / A2）",
        "generated_at": datetime.now(UTC).isoformat(),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "window": runs[0]["window"],
        "runs": runs,
        "btc_buy_and_hold": {"label": BTC_LABEL, "stress": btc_stress, "yearly": base_summary["btc_buy_and_hold"].get("yearly", [])},
        "sharpe_elasticity": [elasticity(row["label"], row["run_id"], row["stress"]) for row in runs]
        + [elasticity(BTC_LABEL, "btc_buy_and_hold", btc_stress)],
        "verdict": verdict,
        "decision": decision_text(verdict, gate_1),
        "thresholds": {
            "min_trades": MIN_TRADES, "gate_3_sharpe": GATE3_SHARPE, "gate_3_max_drawdown": GATE3_MAX_DRAWDOWN,
            "ai_sharpe_edge": AI_SHARPE_EDGE, "ai_auc_floor": AI_AUC_FLOOR,
        },
        "cta_reports_dir": _display(cta_reports_dir),
        "ai_reports_dir": _display(ai_reports_dir),
    }


def _sharpe_delta(stress: list[dict[str, Any]]) -> float | None:
    """单边 0.05% 与基准 0.08% 两档的净夏普之差（任一档缺失为 ``None``）。"""
    indexed = _stress_index(stress)
    cheap, base = indexed.get(_cost_key(CHEAP_COST), {}).get("sharpe"), indexed.get(_cost_key(BASE_COST), {}).get("sharpe")
    return None if _blank(cheap) or _blank(base) else float(cheap) - float(base)


def decision_text(verdict: dict[str, Any], gate_1: str) -> str:
    best = verdict["best_rule"]
    if gate_1 == "failed":
        return "Gate 1 未通过：本轮不产生任何实盘候选，也不做分支取舍"
    conditions = f"≥ {MIN_TRADES} 笔、回撤不深于最优纯规则、净夏普高出 ≥ {AI_SHARPE_EDGE:g}、OOS AUC > {AI_AUC_FLOOR:g}"
    if verdict["winner"]:
        return f"AI 分支胜出：{verdict['winner']}（同时满足{conditions}）；对照的最优纯规则分支是 {best['label']}"
    return f"优先采用纯规则分支：{best['label']}（没有任何 AI 实验同时满足{conditions}）"


# --------------------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------------------
def _pass(flag: Any) -> str:
    return "通过" if flag else "未通过"


def _line(row: dict[str, Any]) -> str:
    return "通过" if row["gates"]["enough_trades"] else TRADE_LINE_FAIL


def comparison_markdown(report: dict[str, Any]) -> str:
    runs: list[dict[str, Any]] = report["runs"]
    window, gate, verdict = report["window"], report["gate_1"], report["verdict"]
    btc = report["btc_buy_and_hold"]
    btc_stress = _stress_index(btc["stress"])
    btc_base = btc_stress.get(_cost_key(BASE_COST), {})
    ai_runs = [row for row in runs if row["branch"] == AI]
    gate_note = f"；{gate['note']}" if gate["note"] else ""
    lines = [f"# {report['title']}", ""]
    lines += [
        f"- 生成时间：{report['generated_at']}",
        f"- Gate 1（防泄露与账务单元测试全绿）：**{GATE_1_LABELS[gate['status']]}**（{gate['status']}{gate_note}）",
        f"- 样本外窗口（六场实验与 BTC 买入持有）：{_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} UTC，{window['n_days']} 天，"
        f"{window['n_months']} 次月初币池刷新",
        f"- 成本：单边手续费 + 滑点（基准 {BASE_COST:.2%}，压力测试 {' / '.join(f'{c:.2%}' for c in STRESS_COSTS)}）+ 真实资金费率",
        f"- **裁决：{report['decision']}**",
        "",
        "## 实验矩阵",
        "",
    ]
    lines += _table(
        ["实验", "run_id", "分支", "变更项", f"最低交易线（≥ {MIN_TRADES} 笔）", "Gate 3"],
        [
            [row["label"], f"`{row['run_id']}`", "AI Meta-Labeling" if row["branch"] == AI else "纯规则 CTA", row["change"], _line(row),
             _pass(row["gates"]["gate_3"])]
            for row in runs
        ],
    )
    lines += ["", "### 核心 OOS 指标（基准成本档：单边 0.08% + 真实资金费率）", ""]
    lines += _table(
        ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "BTC Beta", "已平仓笔数", "胜率", "盈亏比",
         "Σ 价格 PnL", "Σ 资金费", "Σ 费用"],
        [_core_row(row["label"], row["metrics"], row["trades"]) for row in runs]
        + [[
            BTC_LABEL, _pct(btc_base.get("total_return")), _pct(btc_base.get("ann_return")), _pct(btc_base.get("ann_vol")),
            _num(btc_base.get("sharpe")), _num(btc_base.get("calmar")), _pct(btc_base.get("max_drawdown")), _num(1.0, 3),
            "1（持有到底）", _pct(1.0 if (btc_base.get("total_return") or 0.0) > 0 else 0.0), "-",
            _pct(_btc_price_pnl(btc_base)), _pct(btc_base.get("sum_funding_pnl")), _pct(btc_base.get("sum_fees")),
        ]],
    )
    lines += [
        "",
        "绩效指标在日权益序列（UTC 每日 23:00）上按 365 天年化，定义与裁判层一致；BTC Beta 是日权益对 BTC 日收盘收益的回归斜率"
        "（BTC 买入持有本身记 1）。交易统计只计已平仓交易，Σ 各项为初始净值单位、资金费 + 为收入。"
        "BTC 买入持有的 Σ 价格 PnL = 总收益 − 资金费收支 + 费用（只有首尾各一次成本）。",
        "",
        "## 成本压力测试（净夏普 / 最大回撤 / 净年化，各档均已扣除真实资金费率）",
        "",
    ]
    lines += _table(
        ["实验", *[f"{cost:.2%}" for cost in STRESS_COSTS]],
        [[row["label"], *_stress_cells(_stress_index(row["stress"]))] for row in runs] + [[BTC_LABEL, *_stress_cells(btc_stress)]],
    )
    lines += ["", "### 夏普弹性：单边 0.05% 相对基准 0.08%（只读诊断）", ""]
    lines += _table(
        ["实验", "净夏普 @ 0.05%", "净夏普 @ 0.08%", "Δ（0.05% − 0.08%）", "相对变化"],
        [
            [item["label"], _num(item["sharpe_cheap"]), _num(item["sharpe_base"]), _num(item["delta"]),
             _pct(_relative(item["delta"], item["sharpe_base"]))]
            for item in report["sharpe_elasticity"]
        ],
    )
    lines += [
        "",
        "每一档都独立重跑完整账本（费用影响权益，进而影响之后的定仓），不是在基准账本上线性折算；BTC 买入持有只差首尾两次成本。"
        "相对变化 = Δ ÷ 基准档净夏普的绝对值。",
        "",
        f"## 分年度净值倍数（基准成本档：{PERIODS[0]} / {PERIODS[1]} / {PERIODS[2]} / {PERIODS[3]}）",
        "",
    ]
    btc_yearly = [[BTC_LABEL, *_yearly_cells(btc["yearly"])]] if btc["yearly"] else []
    lines += _table(
        ["实验", *PERIODS, "全期"],
        [[row["label"], *_yearly_cells(row["yearly"])] for row in runs] + btc_yearly,
    )
    lines += ["", "倍数 = 区间末权益 / 区间首权益（首段年初取初始权益），全期 = 各段连乘。", ""]
    lines += _ai_sections(ai_runs)
    best = verdict["best_rule"]
    lines += [
        "## 门槛与双分支裁决（基准成本档，规格书第 4 节）",
        "",
    ]
    lines += _table(
        ["实验", "已平仓笔数", f"最低交易线（≥ {MIN_TRADES} 笔）", "净夏普 ≥ 1.5", "最大回撤 ≤ 20%", "Gate 3"],
        [
            [row["label"], str(row["gates"]["n_trades"]), _line(row), _pass(row["gates"]["sharpe_ge_1.5"]),
             _pass(row["gates"]["max_drawdown_within_20pct"]), _pass(row["gates"]["gate_3"])]
            for row in runs
        ],
    )
    lines += ["", f"**Gate 1（pytest 全绿）：{GATE_1_LABELS[gate['status']]}**", ""]
    lines += _table(
        ["AI 实验", "净夏普", "最优纯规则净夏普", "夏普领先 ≥ 0.15", "最大回撤（最优纯规则）", "回撤不更深", "已平仓笔数 ≥ 300",
         "OOS AUC", "AUC > 0.53", "AI 胜出"],
        [
            [
                item["label"], _num(item["sharpe"]), _num(item["best_rule_sharpe"]), _pass(item["sharpe_edge"]),
                f"{_pct(item['max_drawdown'])}（{_pct(item['best_rule_max_drawdown'])}）", _pass(item["same_drawdown"]),
                _pass(item["enough_trades"]), _num(item["oos_auc"]), _pass(item["auc_above_floor"]), _pass(item["ai_wins"]),
            ]
            for item in verdict["ai"]
        ],
    )
    lines += [
        "",
        f"- **裁决：{report['decision']}**",
        f"- 最优纯规则分支：{best['label']}（净夏普 {_num(best['sharpe'])}，最大回撤 {_pct(best['max_drawdown'])}，"
        + ("满足" if best["meets_trade_line"] else "**不满足**")
        + "最低交易线）",
        "",
        "## 口径说明",
        "",
        "- 全部规则常数、特征公式、HMM 与 LightGBM 超参、映射阈值均由规格书事前锁定，零搜参；本报告只汇总已落盘的汇总，不重跑、不调参。",
        "- A1 / A2 直接接在 Stage 1 P4-Run3 的候选池上（不叠加 R1 / R2 的硬规则），乘数表经 "
        "``run_phase4_cta.py --entry-multipliers`` 回放：回放里出现、但乘数表里没有的候选开仓一律跳过"
        "（见各场汇总的 ``stage2.entries.n_blocked_no_multiplier``）。",
        "- 「同等回撤」按字面从严执行：AI 实验的最大回撤不得深于最优纯规则分支；没有另设容忍带。",
        "- 夏普弹性、肥尾审计与“被跳过 / 放行”都是只读诊断，不参与任何训练、映射或裁决。",
        "",
    ]
    return "\n".join(lines)


def _relative(delta: Any, base: Any) -> float | None:
    return None if _blank(delta) or _blank(base) or base == 0 else float(delta) / abs(float(base))


def _btc_price_pnl(row: dict[str, Any]) -> float | None:
    if _blank(row.get("total_return")) or _blank(row.get("sum_funding_pnl")) or _blank(row.get("sum_fees")):
        return None
    return float(row["total_return"]) - float(row["sum_funding_pnl"]) + float(row["sum_fees"])


def _core_row(label: str, metrics: dict[str, Any], trades: dict[str, Any]) -> list[str]:
    return [
        label, _pct(metrics.get("total_return")), _pct(metrics.get("ann_return")), _pct(metrics.get("ann_vol")),
        _num(metrics.get("sharpe")), _num(metrics.get("calmar")), _pct(metrics.get("max_drawdown")),
        _num(metrics.get("realized_btc_beta"), 3),
        str(trades.get("n_trades")) if trades.get("n_trades") is not None else "-", _pct(trades.get("win_rate")),
        _num(trades.get("profit_factor")), _pct(trades.get("sum_price_pnl")), _pct(trades.get("sum_funding_pnl")),
        _pct(trades.get("sum_fees")),
    ]


def _mapping_name(mapping: dict[str, Any]) -> str:
    if mapping["kind"] == "hard_filter":
        return f"硬过滤 p ≥ {mapping['threshold']:g}"
    return f"线性缩放 ({mapping['floor']:g} ~ {mapping['floor'] + mapping['span']:g})"


def _ai_sections(ai_runs: list[dict[str, Any]]) -> list[str]:
    if not ai_runs:
        return []
    lines = ["## AI 分支专项诊断（分支二的训练侧，来自各场 ``ai_diagnostics.json``）", ""]
    lines += _table(
        ["实验", "映射规则", "折数", "降级折数", "样本外已平仓候选单", "候选池胜率", "OOS AUC", "OOS Brier", "乘数表行数",
         "为 0 / 部分 / 满仓"],
        [
            [
                row["label"], _mapping_name(row["ai"]["mapping"]), str(row["ai"]["n_folds"]),
                str(sum(1 for fold in row["ai"]["folds"] if fold["fallback"])), str(row["ai"]["oos"]["n"]),
                _pct(row["ai"]["oos"]["base_rate"]), _num(row["ai"]["oos"]["auc"], 4), _num(row["ai"]["oos"]["brier"], 4),
                str(row["ai"]["mapping_stats"]["n_rows"]),
                f"{row['ai']['mapping_stats']['n_zero']} / {row['ai']['mapping_stats']['n_partial']} / {row['ai']['mapping_stats']['n_full']}",
            ]
            for row in ai_runs
        ],
    )
    lines += [
        "",
        "AUC / Brier 在 12 折样本外预测拼接后的全部已平仓候选单上统计；降级折（训练样本 < 100 或单一类别）输出训练集基础胜率、不训练模型。",
        "",
        "### 逐折 OOS AUC / Brier",
        "",
    ]
    lines += _table(
        ["实验", "折", "测试起点", "测试终点", "训练笔数", "被 Purge 剔除", "测试笔数", "测试已平仓", "测试胜率", "AUC", "Brier", "降级原因"],
        [
            [
                row["label"], str(fold["fold"]), fold["test_start"][:10], fold["test_end"][:10], str(fold["n_train"]),
                str(fold["n_purged"]), str(fold["n_test"]), str(fold["n_test_labeled"]), _pct(fold["test_win_rate"]),
                _num(fold["auc"], 4), _num(fold["brier"], 4), fold["fallback"] or "-",
            ]
            for row in ai_runs
            for fold in row["ai"]["folds"]
        ],
    )
    lines += ["", "### 预测概率与真实胜率的校准分箱（等频 5 档）", ""]
    lines += _table(
        ["实验", "档", "笔数", "预测概率区间", "平均预测概率", "真实胜率", "差值（真实 − 预测）"],
        [
            [row["label"], str(item["bin"]), str(item["n"]), f"[{item['p_lo']:.3f}, {item['p_hi']:.3f}]", _num(item["mean_p"], 4),
             _pct(item["win_rate"]), _num(item["gap"], 4)]
            for row in ai_runs
            for item in row["ai"]["calibration"]
        ],
    )
    lines += ["", "### 被跳过单 vs 放行单（候选池自己的账本：未乘 AI 乘数、未做波动率目标）", ""]
    lines += _table(
        ["实验", "组", "笔数", "真实胜率", "平均单笔净损益", "累计净损益"],
        [
            [row["label"], label, str(row["ai"]["selection"][key]["n"]), _pct(row["ai"]["selection"][key]["win_rate"]),
             _num(row["ai"]["selection"][key]["avg_net_pnl"], 5), _pct(row["ai"]["selection"][key]["sum_net_pnl"])]
            for row in ai_runs
            for key, label in (("skipped", "被跳过（meta_mult ≤ 0）"), ("passed", "放行（meta_mult > 0）"))
        ],
    )
    lines += ["", "### 肥尾审计：大盈利单有没有被当成低分单剔掉", ""]
    lines += _table(
        ["实验", "大盈利单口径", "笔数", "保留", "剔除", "被剔除的累计净损益", "被剔除的平均单笔净损益"],
        [
            [row["label"], label, str(part["n_big"]), str(part["kept"]["n"]), str(part["killed"]["n"]),
             _pct(part["killed"]["sum_net_pnl"]), _num(part["killed"]["avg_net_pnl"], 5)]
            for row in ai_runs
            for key, label in (("top_5pct", "净损益排名前 5%"), ("above_3pct", "单笔净损益 > +3%"), ("union", "两者并集"))
            for part in [row["ai"]["tail_audit"].get(key)]
            if part is not None
        ],
    )
    lines += ["", f"### LightGBM 平均特征重要性 Top {max(len(row['ai']['importance']) for row in ai_runs)}（各折增益占比的平均）", ""]
    shares = [{item["feature"]: item["mean_gain_share"] for item in row["ai"]["importance"]} for row in ai_runs]
    order = sorted({feature for mapping in shares for feature in mapping}, key=lambda feature: (-max(mapping.get(feature, 0.0) for mapping in shares), feature))
    lines += _table(
        ["特征", *[f"{row['label']} 平均增益占比" for row in ai_runs]],
        [[feature, *[_num(mapping.get(feature), 4) for mapping in shares]] for feature in order],
    )
    lines += [""]
    return lines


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


def write_s2_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"


__all__ = [
    "AI", "AI_AUC_FLOOR", "AI_REPORTS_DIR", "AI_SHARPE_EDGE", "CORE_KEYS", "CTA_REPORTS_DIR", "FOLD_KEYS", "GATE3_MAX_DRAWDOWN",
    "GATE3_SHARPE", "MIN_TRADES", "OUT_DIR", "REPORT_FILES", "RULE", "RUNS", "S2Run", "TRADE_KEYS", "TRADE_LINE_FAIL",
    "adjudicate", "build_s2_comparison", "comparison_markdown", "decision_text", "load_run", "run_gates", "write_s2_report",
]
