#!/usr/bin/env python
"""阶段十九 第 3 节 · 24H 双路径增量价值奖励引擎的验收报告（docs/PHASE19_REGISTER.md 第 3 节）。

在合成面板上运行 ``src/indep_ai/decision_reward.py``：
1. 三条手算验收例（空仓拟开 +10% × 行情 +6 bp / +30 bp；持多 +10% 拟反手至 −10% × 行情 −12 bp）：
   A / B / Y 与手算值逐项一致（容差 1e-9）、分解恒等式与账务恒等式逐笔 ≤ 1e-9；
2. 两条路径完全相同时 Y = 0（无候选的决策点不产生虚构行）；无资金费 / 滑点 / 期末清算时手续费差 = 0.8 bp；
3. 风险项与清仓敏感性字段（Yrisk = Y − λ × (D_A − D_B)，λ = 0 时等于 Y；liq_value 按同一费率期末清仓）；
4. 真实数据的一小段只读核对（C0-seq 组级预测的前 3 个决策日，开发面板，封存断言）：
   逐笔奖励行的账务恒等式与分解残差 ≤ 1e-9、路径 A 的逐日权益与整段连续重放一致。

写 ``reports/indep_ai/phase19_reward/reward_acceptance.{md,json}``（随代码入库）。不重训、不调参、不改任何阈值。
用法：uv run python scripts/report_phase19_reward_acceptance.py [--smoke-test]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_SEALED_FROM, REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import decision_reward as dr  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import turnover as tv  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402

STAGE = "阶段十九 第 3 节 · 24H 双路径增量价值奖励引擎验收"
OUT_DIR = "reports/indep_ai/phase19_reward"
REPORT_NAME = "reward_acceptance"
TOL_BP = 1e-9
SYMBOLS = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT")
START = datetime(2021, 3, 1, tzinfo=timezone.utc)
HOURS = 80
SIGMA_10PCT = (0.15 / math.sqrt(365.0)) / (0.10 * math.sqrt(6.0))
SCOPE_NOTE = (
    "前三条为设计文档第 3 节手算验收例在真实引擎（src/indep_ai/decision_reward.py + backtester.py + order_review.py）上的合成输入复现；"
    "第四章\"真实数据只读核对\"只读开发验证面板的三个 24H 决策窗口（2021-03-01 起 3 个决策日），封存盲测集（2026-06-01 起）与实盘前瞻封存区"
    "（2026-12-01 起）一个字节都没有读；奖励行是历史回放生成的监督标签（不是可交易收益）。"
)
WINDOW_NOTE = (
    "合成输入与开发验证窗起点（2021-03）：按 AGENTS.md 第 6 节属于开发与内部验证池，仅用于验收引擎口径，不是未见样本外证据。"
)


def _make_dense(closes: np.ndarray, funding: np.ndarray | None = None) -> un.DensePanel:
    open_ = closes.copy()
    open_[:, 1:] = closes[:, :-1]
    open_[:, 0] = closes[:, 0]
    fr = np.zeros(closes.shape) if funding is None else funding
    return un.DensePanel(
        symbols=SYMBOLS, start=START, open=open_, high=np.maximum(open_, closes), low=np.minimum(open_, closes), close=closes,
        quote_volume=np.zeros(closes.shape), taker_buy_quote_volume=np.zeros(closes.shape), funding_rate=fr,
        valid=np.ones(closes.shape, dtype=bool),
    )


def _pools() -> dict[datetime, list[str]]:
    return {stamp: list(SYMBOLS) for stamp in un.month_starts(START, START + timedelta(hours=HOURS))}


def _preds(scores: dict[tuple[int, int], float]) -> bt.Predictions:
    keys = sorted(scores)
    return bt.Predictions(
        np.array([h for h, _ in keys], dtype=np.int64), np.array([j for _, j in keys], dtype=np.int64),
        np.array([scores[k] for k in keys], dtype=np.float64), np.array([SIGMA_10PCT] * len(keys), dtype=np.float64),
    )


def _bp(value: float, equity0: float) -> float:
    return dr.REWARD_SCALE * value / equity0


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _row_dict(row: dr.RewardRow, equity0: float) -> dict[str, Any]:
    a_bp = _bp(row.equity_a - equity0, equity0)
    b_bp = _bp(row.equity_b - equity0, equity0)
    return {
        "symbol": row.symbol, "kind": row.kind, "target_weight": _round(row.target_weight), "held_weight": _round(row.held_weight),
        "equity_a": _round(row.equity_a, 12), "equity_b": _round(row.equity_b, 12), "a_bp": _round(a_bp), "b_bp": _round(b_bp),
        "reward_y_bp": _round(row.reward_y_bp), "price_diff_bp": _round(row.price_diff_bp), "funding_diff_bp": _round(row.funding_diff_bp),
        "fee_diff_bp": _round(row.fee_diff_bp), "delta_bp": _round(row.delta_bp), "drawdown_a_bp": _round(row.drawdown_a_bp),
        "drawdown_b_bp": _round(row.drawdown_b_bp), "reward_yrisk_bp": _round(row.reward_yrisk_bp),
        "liq_value_a_bp": _round(row.liq_value_a_bp), "liq_value_b_bp": _round(row.liq_value_b_bp), "reward_y_liq_bp": _round(row.reward_y_liq_bp),
        "identity_error_bp": float(row.identity_error_bp), "decomp_residual_bp": float(row.decomp_residual_bp), "n_fills_a": row.n_fills_a,
        "n_fills_b": row.n_fills_b, "horizon_hours": row.horizon_hours,
    }


def run_hand_checks(rules: bt.TradingRules, cost: bt.CostSpec) -> dict[str, Any]:
    """三条手算验收例 + 零差异 + 分解校验；全部在合成面板上跑真实引擎。"""
    out: dict[str, Any] = {}

    # 例 1 / 例 2：空仓拟开 +10%，行情 +6 bp / +30 bp
    for label, expected_y, price_bp in (("open_plus_6bp", -0.2, 6.0), ("open_plus_30bp", +2.2, 30.0)):
        closes = np.ones((3, HOURS))
        closes[0, 23] = 1.0 + price_bp / 10000.0
        closes[:, 24:] = closes[:, 23:24]
        dense = _make_dense(closes)
        rows, _ = dr.evaluate_day(dense, _pools(), _preds({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules, cost, state0=None, hour=0)
        row = next(r for r in rows if r.symbol == SYMBOLS[0] and r.kind == bt.OPEN)
        a_bp = _bp(row.equity_a - 1.0, 1.0)
        b_bp = _bp(row.equity_b - 1.0, 1.0)
        expected_a = round(expected_y, 10)
        out[label] = {
            "name": f"空仓拟开 +10%，行情 +{price_bp:g} bp", "expected_a_bp": expected_a, "expected_b_bp": 0.0, "expected_y_bp": expected_y,
            "row": _row_dict(row, 1.0), "a_bp": a_bp, "b_bp": b_bp,
            "passed": bool(abs(a_bp - expected_a) <= TOL_BP and abs(b_bp) <= TOL_BP and abs(row.reward_y_bp - expected_y) <= TOL_BP
                           and abs(row.decomp_residual_bp) <= TOL_BP and abs(row.identity_error_bp) <= TOL_BP),
        }

    # 例 3：已持 +10%，拟反手至 −10%，行情 −12 bp；决策前账户快照为合成的 E₀ = 1.0、持多 +10% 且均价 = 现价（未实现 0）
    closes = np.ones((3, HOURS))
    closes[0, 24:48] = 1.0 - 0.0012
    closes[0, 48:] = 1.0 - 0.0012
    dense = _make_dense(closes)
    preds = _preds({(24, 0): -0.0061, (24, 1): -0.0005, (24, 2): -0.0005})
    state1 = bt.BacktestState(
        positions={0: bt._Pos(qty=0.10, avg_cost=1.0, last_price=1.0, w_cur=0.10)}, pending={}, cash=1.0, day_equity=(),
    )
    e0 = dr.state_equity(state1, rules)
    rows, _ = dr.evaluate_day(dense, _pools(), preds, rules, cost, state0=state1, hour=24)
    row = next(r for r in rows if r.symbol == SYMBOLS[0] and r.kind == bt.REVERSE)
    a_bp = _bp(row.equity_a - e0, e0)
    b_bp = _bp(row.equity_b - e0, e0)
    out["reverse_minus_12bp"] = {
        "name": "已持 +10% 拟反手至 −10%，行情 −12 bp（路径 B = 拒绝新腿、旧仓仍退出）",
        "expected_a_bp": -0.4, "expected_b_bp": -0.8, "expected_y_bp": +0.4,
        "row": _row_dict(row, e0), "a_bp": a_bp, "b_bp": b_bp, "held_weight": _round(row.held_weight),
        "passed": bool(abs(a_bp - (-0.4)) <= TOL_BP and abs(b_bp - (-0.8)) <= TOL_BP and abs(row.reward_y_bp - 0.4) <= TOL_BP
                       and abs(row.decomp_residual_bp) <= TOL_BP and abs(row.identity_error_bp) <= TOL_BP),
    }

    # 零差异 + 无候选时不虚构 0 样本
    closes = np.ones((3, HOURS))
    dense = _make_dense(closes)
    flat_rows, _ = dr.evaluate_day(dense, _pools(), _preds({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules, cost, state0=None, hour=0)
    flat = next(r for r in flat_rows if r.symbol == SYMBOLS[0])
    none_rows, _ = dr.evaluate_day(dense, _pools(), _preds({(0, 0): 0.0001, (0, 1): 0.0, (0, 2): 0.0}), rules, cost, state0=None, hour=0)
    out["zero_difference"] = {
        "no_price_move_open_y_bp": flat.reward_y_bp, "no_price_move_open_fee_bp": flat.fee_diff_bp,
        "no_price_move_price_bp": flat.price_diff_bp, "identity_error_bp": flat.identity_error_bp,
        "no_candidate_rows": len(none_rows),
        "passed": bool(abs(flat.reward_y_bp - (-0.8)) <= TOL_BP and flat.price_diff_bp == 0.0 and none_rows == []),
    }

    # 风险项 λ=0 / λ=1 与清仓敏感性
    closes = np.ones((3, HOURS))
    closes[0, 23] = 1.0006
    closes[:, 24:] = closes[:, 23:24]
    dense = _make_dense(closes)
    rows_l0, _ = dr.evaluate_day(dense, _pools(), _preds({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules, cost, state0=None, hour=0, risk_lambda=0.0)
    rows_l1, _ = dr.evaluate_day(dense, _pools(), _preds({(0, 0): 0.0061, (0, 1): 0.001, (0, 2): 0.001}), rules, cost, state0=None, hour=0, risk_lambda=1.0)
    a0, a1 = next(r for r in rows_l0 if r.symbol == SYMBOLS[0]), next(r for r in rows_l1 if r.symbol == SYMBOLS[0])
    out["risk_and_liquidation"] = {
        "lambda0_yrisk_equals_y": a0.reward_yrisk_bp == a0.reward_y_bp, "lambda0_y_bp": a0.reward_y_bp,
        "lambda1_yrisk_formula_error": abs(a1.reward_yrisk_bp - (a1.reward_y_bp - (a1.drawdown_a_bp - a1.drawdown_b_bp))),
        "drawdown_a_bp": a0.drawdown_a_bp, "drawdown_b_bp": a0.drawdown_b_bp, "liq_value_a_bp": a0.liq_value_a_bp,
        "liq_value_b_bp": a0.liq_value_b_bp, "reward_y_liq_bp": a0.reward_y_liq_bp,
        "passed": bool(a0.reward_yrisk_bp == a0.reward_y_bp and abs(a1.reward_yrisk_bp - (a1.reward_y_bp - (a1.drawdown_a_bp - a1.drawdown_b_bp))) <= TOL_BP),
    }
    out["passed"] = all(item["passed"] for key, item in out.items() if isinstance(item, dict) and "passed" in item)
    return out


def run_real_sanity(root: Path) -> dict[str, Any]:
    """真实开发面板上的前 3 个决策日（2021-03-01 起）只读核对：C0-seq 组级预测（p18_or_c0_seq / g1）。"""
    snapshot = yaml.safe_load((root / "reports" / "indep_ai" / "p18_or_c0_seq" / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    params = ai.load_params(snapshot)
    dense = tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM)
    folds = ai.build_folds(params.folds)
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    preds = tv.load_group_predictions(root / "outputs" / "p18_or_c0_seq" / "predictions_g1.parquet", dense)
    rules = dataclasses.replace(params.rules, order_review_conservative=True)
    cost = params.cost.levels[params.cost.base_tag]
    start = folds[0].test_start
    hour = int(dense.hour_index(start))
    state = None
    rows: list[dict[str, Any]] = []
    daily: list[dict[str, Any]] = []
    for _ in range(3):
        day_rows, next_state = dr.evaluate_day(dense, pools, preds, rules, cost, state0=state, hour=hour)
        equity0 = dr.state_equity(state, rules)
        daily.append({
            "hour_idx": hour, "time": dense.time_of(hour).isoformat(), "equity_start": _round(equity0, 10),
            "equity_end": _round(dr.state_equity(next_state, rules), 10), "n_candidates": len(day_rows),
            "candidates": [_row_dict(r, equity0) for r in day_rows],
        })
        rows.extend(_row_dict(r, equity0) for r in day_rows)
        state = next_state
        hour += dr.HORIZON_HOURS
    # 路径 A 与整段连续重放的一致性（同 24H 窗口）
    end_hour = hour - 1
    cont = bt.run_backtest(dense, pools, preds, rules, cost, start=start, end=dense.time_of(end_hour))
    max_daily_diff = max(abs(d["equity_end"] - float(cont.ledger["equity"][min(24 * (k + 1) - 1, cont.ledger.height - 1)]))
                         for k, d in enumerate(daily))
    ids = [abs(r["identity_error_bp"]) for r in rows]
    res = [abs(r["decomp_residual_bp"]) for r in rows]
    return {
        "source": "p18_or_c0_seq / g1（组级样本外预测，冻结；只读）", "panel": str(params.panel_dir).replace(str(root), "").replace("\\", "/").lstrip("/"),
        "window": {"start": dense.time_of(hour - 3 * dr.HORIZON_HOURS).isoformat(), "end": dense.time_of(end_hour).isoformat(), "n_decisions": 3},
        "n_rows": len(rows), "max_identity_error_bp": max(ids, default=0.0), "max_decomp_residual_bp": max(res, default=0.0),
        "max_daily_equity_vs_continuous": max_daily_diff, "daily": daily,
        "passed": bool(max(ids, default=0.0) <= TOL_BP and max(res, default=0.0) <= TOL_BP and max_daily_diff <= 1e-9),
    }


def _render(data: dict[str, Any]) -> str:
    hc = data["hand_checks"]
    lines = [
        "# 阶段十九 第 3 节 · 24H 双路径增量价值奖励引擎验收",
        "",
        f"- 生成时间：{data['created_at']}",
        f"- 阶段：{data['stage']}",
        f"- 口径：{data['scope_note']}",
        f"- 窗口性质：{data['window_note']}",
        "- 引擎：`src/indep_ai/decision_reward.py`，回测器只读钩子 `reward_probe` / `reward_reject`（缺省 None / 空，关闭时不改变任何既有路径）；"
        "单元测试 `tests/test_phase19_reward.py`。",
        "",
        "## 一、三条手算验收例（单边 8 bp、无资金费 / 滑点 / 期末清算；除行情外单位为账户权益基点）",
        "",
        "| 验收例 | 期望 A | 期望 B | 期望 Y | 实测 A | 实测 B | 实测 Y | 价格差 | 手续费差 | 分解残差 | 恒等式误差 | 结论 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for key in ("open_plus_6bp", "open_plus_30bp", "reverse_minus_12bp"):
        item = hc[key]
        r = item["row"]
        lines.append(
            f"| {item['name']} | {item['expected_a_bp']:+.4f} | {item['expected_b_bp']:+.4f} | {item['expected_y_bp']:+.4f} | "
            f"{item['a_bp']:+.4f} | {item['b_bp']:+.4f} | {r['reward_y_bp']:+.4f} | {r['price_diff_bp']:+.4f} | {r['fee_diff_bp']:+.4f} | "
            f"{r['decomp_residual_bp']:.2e} | {r['identity_error_bp']:.2e} | {'通过' if item['passed'] else '未通过'} |"
        )
    z = hc["zero_difference"]
    lines += [
        "",
        f"- 三条手算验收例与引擎输出逐项一致（容差 `1e-9` 权益基点）：**{hc['passed']}**。",
        "- 分解恒等式：`E_A − E_B = 价格损益差 + 资金费净收入差 − 手续费差`；其中 `fee_diff = A 付的手续费 − B 付的手续费`，"
        "`E_A − E_B` 里是 `−fee_diff`。三条验收例的分解残差均 ≤ `1e-9`。",
        "",
        "## 二、零差异与无候选",
        "",
        f"- 无行情变动、空仓拟开 +10%（只有手续费）：`Y = {z['no_price_move_open_y_bp']:+.4f}` bp（= −0.8 bp 单边费），价格差 `{z['no_price_move_price_bp']:+.4f}` bp，"
        f"恒等式误差 `{z['identity_error_bp']:.2e}` bp。",
        f"- 没有候选的决策日不产生虚构的 0 样本：行数 = `{z['no_candidate_rows']}`（两条路径本来就相同，不发明奖励）。",
        "- 路径 B 语义由 `tests/test_phase19_reward.py` 直接核对：`open` 拒绝 → 保持空仓并撤销同合约旧开仓单；`reverse` 拒绝 → 降级为只平旧仓的 `exit`；"
        "拒绝别的合约不影响该合约的成交；只读钩子缺省不改账本 / 成交 / 权益。",
        "",
        "## 三、风险项与期末清仓敏感性",
        "",
    ]
    risk = hc["risk_and_liquidation"]
    lines += [
        f"- 首版 `Yrisk = Y − λ × (D_A − D_B)`，`λ = 0` 时 `Yrisk = Y`：`{risk['lambda0_yrisk_equals_y']}`（Y = {risk['lambda0_y_bp']:+.4f} bp）。",
        f"- `λ = 1` 的公式核对误差：`{risk['lambda1_yrisk_formula_error']:.2e}` bp；该例 `D_A = {risk['drawdown_a_bp']:.4f}` bp、`D_B = {risk['drawdown_b_bp']:.4f}` bp。",
        f"- 期末清仓敏感性（不进入正式奖励）：`liq_value_A = {risk['liq_value_a_bp']:+.4f}` bp、`liq_value_B = {risk['liq_value_b_bp']:+.4f}` bp、"
        f"`Y_liq = {risk['reward_y_liq_bp']:+.4f}` bp —— 只描述，不扣任何虚构期末清算费。",
        "",
        "## 四、真实数据只读核对（C0-seq 前 3 个决策日）",
        "",
        f"- 来源：{data['real']['source']}；窗口 `{data['real']['window']['start']} ~ {data['real']['window']['end']}`（{data['real']['window']['n_decisions']} 个 UTC 00 决策日）。",
        f"- 共 {data['real']['n_rows']} 条奖励行；账务恒等式最大误差 `{data['real']['max_identity_error_bp']:.2e}` bp，分解残差最大 `{data['real']['max_decomp_residual_bp']:.2e}` bp；"
        f"路径 A 逐日权益与同一窗口整段连续重放的最大偏差 `{data['real']['max_daily_equity_vs_continuous']:.2e}`。",
        f"- 结论：**{'通过' if data['real']['passed'] else '未通过'}**。",
        "",
        "| 决策日 | 起点权益 | 终点权益 | 候选数 | 标签 Y (bp) 范围 | 价格差中位 | 手续费差中位 |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    for day in data["real"]["daily"]:
        ys = [c["reward_y_bp"] for c in day["candidates"]]
        ps = sorted(c["price_diff_bp"] for c in day["candidates"])
        fs = sorted(c["fee_diff_bp"] for c in day["candidates"])
        med = lambda values: 0.5 * (values[(len(values) - 1) // 2] + values[len(values) // 2]) if values else float("nan")  # noqa: E731
        rng = f"[{min(ys):+.4f}, {max(ys):+.4f}]" if ys else "-"
        lines.append(
            f"| {day['time']} | {day['equity_start']:.6f} | {day['equity_end']:.6f} | {day['n_candidates']} | {rng} | {med(ps):+.4f} | {med(fs):+.4f} |"
        )
    lines += [
        "",
        "## 五、结论",
        "",
        f"- 手算验收例与合成核对全部通过：**{data['hand_checks']['passed']}**；真实数据只读核对通过：**{data['real']['passed']}**。",
        "- 奖励行是历史回放生成的反事实监督标签（比较同一账户接受 / 拒绝一笔可选新腿的两条 24H 路径），不是可交易收益；"
        "逐笔奖励有交互作用，不能相加充当策略总收益。",
        "",
    ]
    return "\n".join(lines)


def build_report(root: Path, *, created_at: str | None = None) -> tuple[str, dict[str, Any]]:
    snapshot = yaml.safe_load((root / "reports" / "indep_ai" / "p18_or_c0_seq" / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    rules = ai.load_params(snapshot).rules
    cost = bt.CostSpec(0.0008, 0.0008)
    data = {
        "created_at": created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": STAGE, "scope_note": SCOPE_NOTE, "window_note": WINDOW_NOTE, "tolerance_bp": TOL_BP,
        "hand_checks": run_hand_checks(rules, cost),
        "real": run_real_sanity(root),
    }
    return _render(data), data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十九 第 3 节奖励引擎验收报告")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("--smoke-test", action="store_true", help="只跑合成手算验收，跳过真实数据只读核对（仍写 outputs/_p19_smoke）")
    args = parser.parse_args(argv)
    if args.smoke_test:  # 只写 outputs/_p19_smoke/，不写 reports/
        from scripts.report_phase19_reward_acceptance import run_hand_checks as _hc  # noqa: F401

        snapshot = yaml.safe_load((REPO_ROOT / "reports" / "indep_ai" / "p18_or_c0_seq" / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        rules = ai.load_params(snapshot).rules
        data = {"hand_checks": run_hand_checks(rules, bt.CostSpec(0.0008, 0.0008))}
        folder = Path(args.root) / "outputs" / "_p19_smoke"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{REPORT_NAME}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(folder / f"{REPORT_NAME}.json")
        return 0
    markdown, data = build_report(Path(args.root))
    folder = Path(args.root) / OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{REPORT_NAME}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / f"{REPORT_NAME}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(folder / f"{REPORT_NAME}.md")
    print(f"hand_checks={data['hand_checks']['passed']} real={data['real']['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
