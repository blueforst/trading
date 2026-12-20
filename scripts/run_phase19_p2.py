#!/usr/bin/env python
"""阶段十九 P2 · 冻结 C0-seq 预测上的 24H 增量价值拒单模型（docs/PHASE19_REGISTER.md 第 4.3 节）。

固定预测（``p18_or_c0_seq`` 的三个组级样本外预测，即 C0-seq 的组级折外预测），零重训：
在 P0 验收后的回测器规则（D0 状态机、基准 0.08% 档、保守订单复核）上逐日接力重放，按第 3 节的 24H 双路径引擎为每个候选新腿生成
``Y``，前 4 折只积累样本（不训练），第 5 折起每折开始前只用标签终点严格早于当前测试折的已完成样本拟合岭回归（λ = 1）并冻结，
三个独立账户（① 原策略 / ② 纯规则对照 / ③ 模型拒单）+ 配对诊断 ④ 各自维护。只写 ``reports/indep_ai/p19_p2/``（汇总 JSON + Markdown）
与本地明细 ``outputs/p19_p2/``（逐日 / 逐笔拒单 / 分桶 / 拟合诊断）；不重训、不调参、不改任何阈值。

用法：
    uv run python scripts/run_phase19_p2.py
    uv run python scripts/run_phase19_p2.py --smoke-test    # 合成世界 2 折，只写 outputs/_p19_smoke/p19_p2/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_SEALED_FROM, REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import reject_model as rm  # noqa: E402
from src.indep_ai import turnover as tv  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

STAGE = rm.STAGE
SOURCE_RUN = "p18_or_c0_seq"  # 冻结预测器：C0-seq 的组级折外预测（p18 新基线规则下复用 p16_c0_seq 预测）
SOURCE_PRED_DIR = "outputs/p16_c0_seq"  # 组级预测的本地来源（与 p18_or_c0_seq 的 predictions_g*.parquet 相同）
OUT_DIR = "reports/indep_ai/p19_p2"
REPORT_NAME = "p2_reject_model"
DETAIL_DIR = "outputs/p19_p2"
SMOKE_DIR = "outputs/_p19_smoke/p19_p2"
ACTIVE_START = "2022-03-01"  # 第 5 折测试起点（2021-03 起每 3 个月一折 → 第 5 折在 2022-03）
RECENT_START = "2023-12-01"  # 近 10 折
WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，窗口后段同时是历史研究"
    "对照窗；上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"
)
SCOPE_NOTE = (
    "固定预测器（p18_or_c0_seq 入库运行已落盘的组级预测，来自 p16_c0_seq），零重训；在 P0 验收后的回测器规则（D0 状态机 + 缩放后死区 + "
    "订单复核 + 保守订单复核，基准 0.08% 档）上逐日接力重放，用第 3 节的 24H 双路径引擎为每个候选生成监督标签 Y。"
    "前 4 折只积累样本不干预，第 5 折起每折开始前只用标签终点严格早于当前测试折的已完成样本拟合岭回归并冻结。不调参、不改任何阈值。"
)


def _rules(params: ai.AiParams) -> bt.TradingRules:
    """冻结预测器（p18_or_c0_seq，入库时保守复核尚未实现）配置的规则 + P0 验收后的保守订单复核（登记 0.4：新实验显式三开关全开）。"""
    rules = params.rules
    if not (rules.deadband_post_scale and rules.order_risk_review):
        raise ValueError(
            f"{SOURCE_RUN} 的规则不是阶段十八新基线（deadband_post_scale / order_risk_review 必须全开）："
            f"{rules.deadband_post_scale}, {rules.order_risk_review}"
        )
    return dataclasses.replace(rules, order_review_conservative=True)


def run_group(dense: Any, pools: Any, params: ai.AiParams, folds: list[Any], pred_path: Path) -> dict[str, Any]:
    """一个集成组的逐日重放（真实预测或冒烟合成预测）。"""
    rules = _rules(params)
    preds = tv.load_group_predictions(pred_path, dense)
    btc = bt.btc_daily_returns(dense, params.btc_symbol, folds[0].test_start, folds[-1].test_end)
    return rm.replay_group(dense, pools, preds, rules, params.cost.levels[params.cost.base_tag], folds, btc_ret=btc)


def run_all(root: Path) -> dict[str, Any]:
    """真实数据：装载 p18_or_c0_seq 的入库配置快照与三个组级预测，逐组重放 → 汇总。"""
    snapshot_path = root / "reports" / "indep_ai" / SOURCE_RUN / "config_snapshot.yaml"
    summary_path = root / "reports" / "indep_ai" / SOURCE_RUN / "summary.json"
    if not snapshot_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"缺少 {SOURCE_RUN} 的入库汇总或配置快照（{snapshot_path}）")
    params = ai.load_params(yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))["config"])
    _rules(params)
    start, end = params.folds.oos_start, params.folds.oos_end
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if str(summary["window"]["oos_start"])[:10] != str(start)[:10] or str(summary["window"]["oos_end"])[:10] != str(end)[:10]:
        raise ValueError(f"{SOURCE_RUN} 的样本外窗口与配置不一致：{summary['window']}")
    dense = tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM)
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    folds = ai.build_folds(params.folds)
    groups: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    for rep in params.repetitions:
        started = time.perf_counter()
        pred_path = root / SOURCE_PRED_DIR / f"predictions_{rep}.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(f"缺少 {rep} 组的冻结预测：{pred_path}")
        groups[rep] = run_group(dense, pools, params, folds, pred_path)
        seconds[rep] = time.perf_counter() - started
    folded = rm.evaluate_p2(groups, active_start=ACTIVE_START, recent_start=RECENT_START, end_date=end.date().isoformat())
    details = {
        "run_id": SOURCE_RUN, "groups": {
            rep: {"rejections": groups[rep]["rejections"], "fits": groups[rep]["fits"], "bucket_rows": groups[rep]["bucket_rows"]} for rep in groups
        },
        "seconds": seconds,
    }
    return {"folded": folded, "details": details, "window": dict(summary["window"]), "groups": list(groups)}


def smoke_bundle(root: Path) -> dict[str, Any]:
    """合成世界：p19_b1_vol 的规则与切分 → 短日历 2 折（warmup_folds=1）；合成预测。只写 outputs/_p19_smoke/p19_p2/。"""
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / "p19_b1_vol.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    folds = world.folds
    groups: dict[str, Any] = {}
    for k, rep in enumerate(params.repetitions[:2]):
        preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=71 + 11 * k)
        groups[rep] = rm.replay_group(
            dense, pools, preds, params.rules, params.cost.levels[params.cost.base_tag], folds, warmup_folds=1, with_paired=True,
        )
    folded = rm.evaluate_p2(groups, active_start=str(folds[1].test_start.date()), recent_start=str(folds[1].test_start.date()),
                            end_date=str(folds[-1].test_end.date()))
    return {"folded": folded, "details": {"run_id": "smoke", "groups": {rep: {"rejections": groups[rep]["rejections"], "fits": groups[rep]["fits"]} for rep in groups}},
            "window": {"oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_folds": len(folds)},
            "groups": list(groups)}


def _f(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.{digits}f}"


def _ci(block: dict[str, Any] | None, digits: int = 3) -> str:
    if block is None:
        return "-"
    p, lo, hi = block.get("point"), block.get("ci_low"), block.get("ci_high")
    if p is None:
        return "-"
    return f"{p:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]" if lo is not None and hi is not None else f"{p:+.{digits}f}"


def _span(item: Any, digits: int = 3) -> str:
    if not item or item.get("median") is None:
        return "-"
    return f"{item['median']:.{digits}f} [{item['min']:.{digits}f}, {item['max']:.{digits}f}]"


def render_markdown(data: dict[str, Any]) -> str:
    f = data
    acc, boot, verdict = f["accounts"], f["bootstrap"], f["verdict"]
    lines = [
        "# 阶段十九 P2 · 冻结 C0-seq 预测上的 24H 增量价值拒单模型", "",
        f"- 生成时间：{data['created_at']}",
        f"- 阶段：{STAGE}",
        f"- 样本外窗口：{data['window']['oos_start']} ~ {data['window']['oos_end']}（{data['window']['n_folds']} 折）",
        f"- 窗口性质：{WINDOW_NOTE}",
        f"- 口径：{SCOPE_NOTE}",
        "- 四条规则：① 原策略（无拒单）；② 纯规则对照：有候选的当天最弱候选的绝对信号若处于过去 60 个已完成决策日同类候选的最低 10% 即拒绝"
        "（历史不足 60 日不拒）；③ 模型：给当日全部可选新腿估计 Ŷ，最低值 < 0 时最多拒绝这一笔；④ 配对诊断：在 ③ 触发的日期用同日最弱信号"
        "候选替代 ③ 的选择。②③④ 都从第 5 折起干预；前 4 折一条账本逐位相同（已断言）。",
        f"- 训练规则：{rm.MODEL_RULE}；特征（{rm.N_FEATURES} 维，决策时点已知）：{', '.join(rm.FEATURE_NAMES)}。",
        "",
        "## 一、首页回答（问题 ③：拒单的盈利是否超过错失的机会）", "",
        f"**{verdict['text']}**", "",
        f"- 主比较 ③ 对 ①（全期 21 折）：{verdict['primary_full']['label']}；近 10 折点估计差（③ − ①）：净夏普 {_f(verdict['recent_point_diff'].get('sharpe'), 4)}、"
        f"累计净收益 {_f(verdict['recent_point_diff'].get('total_return'), 4)}。",
        f"- 生效期（{ACTIVE_START} 起，后 17 折）：③ 对 ① 净夏普差 {_ci(boot.get('model_vs_base_active', {}).get('sharpe'))}、累计净收益差 "
        f"{_ci(boot.get('model_vs_base_active', {}).get('total_return'))}。",
        f"- ③ 对 ② 全期：净夏普差 {_ci(boot.get('model_vs_rule_full', {}).get('sharpe'))}、累计净收益差 {_ci(boot.get('model_vs_rule_full', {}).get('total_return'))}；"
        f"④ 配对对 ③ 全期：净夏普差 {_ci(boot.get('paired_vs_model_full', {}).get('sharpe'))}。",
        "- 被拒候选的真实增量：",
        "",
    ]
    rej = f["rejections"]
    lines += [
        "| 项 | 中位数 [min, max]（跨 3 组） |", "| :--- | ---: |",
        f"| 被拒候选笔数 | {_span(rej['median']['n_rejected'], 1)} |",
        f"| 其中真实盈利单（Y > 0，错失机会） | {_span(rej['median']['n_actual_profitable'], 1)} |",
        f"| 其中真实亏损单（Y < 0，避免损失） | {_span(rej['median']['n_actual_losing'], 1)} |",
        f"| 真实增量合计（bp；被拒候选的 Y 之和，正 = 错失正增量） | {_span(rej['median']['sum_actual_y_bp'], 2)} |",
        f"| 费前损益差 + 资金费差（bp） | {_span(rej['median']['price_plus_funding_bp'], 2)} |",
        f"| 手续费差（bp） | {_span(rej['median']['fee_diff_bp'], 2)} |",
        f"| 被拒多头笔数 / 合计 Y（bp） | {_span(rej['long']['n'], 1)} / {_span(rej['long']['sum_actual_y_bp'], 2)} |",
        f"| 被拒空头笔数 / 合计 Y（bp） | {_span(rej['short']['n'], 1)} / {_span(rej['short']['sum_actual_y_bp'], 2)} |",
        f"| 逐笔奖励行最大账务恒等式误差 / 分解残差（bp） | {rej['max_identity_error_bp']:.2e} / {rej['max_decomp_residual_bp']:.2e} |",
        "",
        "说明：三项分解（真实增量合计、费前损益差 + 资金费差、手续费差）逐组满足「真实增量 = 费前损益差 + 资金费差 − 手续费差」，"
        "但各自的中位数 [min, max] 可能来自不同的组，中位数之间不可逐项相加；本报告各表的方括号是跨组范围，不是 Bootstrap 区间"
        "（只有第四节配对 Bootstrap 表的方括号是 90% 区间）。",
        "",
        "## 二、四个账户的绩效（基准 0.08% 档；跨 3 个集成组的中位数 [min, max]）", "",
        "| 路径 | 净夏普 | 累计净收益 | 日线最大回撤 | 最差月 | 年化单边换手 | 按成交前权益折算换手 | 平均总敞口 | 持仓小时占比 | 最长空仓（天） | 拒单笔数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in rm.ACCOUNTS:
        if code not in acc:
            continue
        m = acc[code]["median"]
        lines.append(
            f"| {acc[code]['label']} | {_span(m['sharpe'])} | {_span(m['total_return'])} | {_span(m['max_drawdown'])} | {_span(m['worst_month'])} | "
            f"{_span(m['turnover_annual'], 1)} | {_span(m['turnover_scaled'], 1)} | {_span(m['avg_gross_exposure'])} | {_span(m['holding_share'])} | "
            f"{_span(m['longest_flat_stretch_days'], 1)} | {_span(m['n_rejects'], 1)} |"
        )
    lines += [
        "",
        "## 三、生效期（后 17 折，2022-03 ~ 2026-05）与全 21 折、近 10 折（2023-12 ~ 2026-05）", "",
        "| 路径 | 区间 | 天数 | 净夏普（中位） | 累计净收益（中位） | 日线最大回撤（中位） |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for code in rm.ACCOUNTS:
        if code not in acc:
            continue
        full_med, active_med, recent_med = acc[code]["median"], acc[code]["active"]["median"], acc[code]["recent"]["median"]
        lines.append(f"| {acc[code]['label']} | 全 21 折 | - | {_span(full_med['sharpe'])} | {_span(full_med['total_return'])} | "
                     f"{_span(full_med['max_drawdown'])} |")
        for name, block in (("生效期（后 17 折）", active_med), ("近 10 折", recent_med)):
            nd = block["n_days"]["median"]
            lines.append(f"| {acc[code]['label']} | {name}（{nd:.0f} 天） | {nd:.0f} | {_span(block['sharpe'])} | {_span(block['total_return'])} | "
                         f"{_span(block['max_drawdown'])} |")
    lines += [
        "",
        "## 四、配对 Bootstrap（10 天循环区块 × 10,000 次、种子 20261215、90% 区间；各集成组对齐同一日历，先重算再取跨组中位数之差）", "",
        "| 对照 | 区间 | 净夏普差 [90% 区间] | 累计净收益差 [90% 区间] |", "| :--- | :--- | ---: | ---: |",
    ]
    for name, label in (("model_vs_base", "③ 模型 − ① 原策略"), ("model_vs_rule", "③ 模型 − ② 纯规则"), ("paired_vs_model", "④ 配对 − ③ 模型"),
                        ("rule_vs_base", "② 纯规则 − ① 原策略")):
        for span, span_label in (("full", "全 21 折"), ("active", "生效期（后 17 折）"), ("recent", "近 10 折")):
            block = boot.get(f"{name}_{span}")
            if block is None:
                continue
            lines.append(f"| {label} | {span_label} | {_ci(block.get('sharpe'))} | {_ci(block.get('total_return'))} |")
    lines += [
        "",
        "## 五、预测增量 Ŷ 分桶（生效期全部带估计的候选；真实 Y 与 Ŷ 同单位：账户权益基点）", "",
        "| Ŷ 分桶 | 候选笔数（中位） | 真实 Y 均值（中位） | 真实 Y 中位 | 真实 Y 合计（中位） | 真实 Y < 0 占比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in rm.BUCKET_LABELS:
        b = f["buckets"][label]["median"]
        lines.append(
            f"| {label} | {_span(b['n'], 1)} | {_span(b['mean_actual_y_bp'], 3)} | {_span(b['median_actual_y_bp'], 3)} | "
            f"{_span(b['sum_actual_y_bp'], 2)} | {_span(b['share_negative'], 3)} |"
        )
    lines += [
        "",
        "## 六、强制减仓与训练诊断", "",
        "- 强制减仓变化（③ 相对 ①；中位数 [min, max] 跨 3 组）：" + "；".join(
            f"{key} = {_span(f['forced_changes']['median'][key], 2)}" for key in f["forced_changes"]["median"]
        ) + "。",
        f"- 预热期（前 4 折）逐位相同：`{f['warmup_equal']}`；全部账户账务恒等式最大误差 {f['max_identity_error']:.2e}。",
        f"- 岭回归逐折拟合次数：{f['training']['n_fits']}（3 组 × 17 折 = 51 次；每折只用标签终点严格早于当前测试折的已完成样本）。",
        "",
        "| 组 | 折 | 拟合样本数（候选行） | 训练决策日数 | 权重 L2 范数 | 截距 |", "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in data["groups"]:
        for fit in f["training"]["groups"][g]:
            lines.append(f"| {g} | {fit['fold']} | {fit.get('n_samples')} | {fit.get('n_train_days')} | {_f(fit.get('weight_norm'), 3)} | {_f(fit.get('intercept'), 3)} |")
    lines += [
        "",
        "## 七、口径说明", "",
        "1. 预测器是冻结的 C0-seq 组级折外预测（p18_or_c0_seq / 来源 p16_c0_seq）；三个集成组的每组一条独立账户（g1 / g2 / g3），"
        "四类路径（① / ② / ③ / ④）各自维护账户，逐日（UTC 00 决策）接力；不重训、不调参、不改任何阈值。",
        "2. 监督标签 Y 是同一账户快照下「接受该候选新腿」与「拒绝该候选新腿」两条 24H 路径的权益基点差（第 3 节引擎）；逐笔奖励有交互作用，"
        "不能相加充当策略总收益；被拒候选的 Y 之和只是被拒机会的事后价值汇总，不等于路径 ③ 与 ① 的净值差（后者见第五节）。",
        "3. 「稳定改善 / 稳定退步 / 证据不足」为登记第 5 节口径：全期净夏普差与累计净收益差的 90% 区间下界都 > 0 且近 10 折两项点估计都不退步"
        "才叫稳定改善；两项全期区间上界都 < 0 为稳定退步；区间跨 0 为证据不足。",
        "4. 前 4 折只积累样本、不干预（② / ③ / ④ 与 ① 逐位相同，已断言）；生效期（后 17 折）单列，不能靠前 4 折相同掩盖退步。",
        "5. 本报告只描述与按登记口径判定，不改现役账户、不解封盲测集（2026-06-01 起）。",
        "",
    ]
    return "\n".join(lines)


def build_report(root: Path | None = None, *, bundle: dict[str, Any] | None = None, created_at: str | None = None) -> tuple[str, dict[str, Any]]:
    from datetime import UTC, datetime

    if bundle is None:
        root = Path(REPO_ROOT if root is None else root)
        bundle = run_all(root)
    folded = bundle["folded"]
    data = {
        "created_at": created_at or datetime.now(tz=UTC).isoformat(timespec="seconds"), "stage": STAGE, "source": SOURCE_RUN,
        "window": bundle["window"], "groups": bundle["groups"], "window_note": WINDOW_NOTE, "scope_note": SCOPE_NOTE,
        "rules": {"model": rm.MODEL_RULE, "rule": rm.RULE_RULE, "paired": rm.PAIRED_RULE},
        "features": list(rm.FEATURE_NAMES), "warmup_folds": rm.WARMUP_FOLDS, "ridge_lambda": rm.RIDGE_LAMBDA,
        "rule_history_days": rm.RULE_HISTORY_DAYS, "rule_quantile": rm.RULE_QUANTILE, "active_start": ACTIVE_START, "recent_start": RECENT_START,
        "accounts": folded["accounts"], "bootstrap": folded["bootstrap"], "buckets": folded["buckets"], "rejections": folded["rejections"],
        "forced_changes": folded["forced_changes"], "training": folded["training"], "verdict": folded["verdict"],
        "warmup_equal": folded["warmup_equal"], "max_identity_error": folded["max_identity_error"],
        "bootstrap_settings": folded["bootstrap_settings"], "smoke": False,
    }
    return render_markdown(data), data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十九 P2 · 冻结 C0-seq 预测上的 24H 增量价值拒单模型（CPU）")
    parser.add_argument("--smoke-test", action="store_true", help="合成世界 2 折走完整条链路，只写 outputs/_p19_smoke/p19_p2/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    started = time.perf_counter()
    if args.smoke_test:
        bundle, folder, detail_root = smoke_bundle(root), root / SMOKE_DIR, root / SMOKE_DIR / "details"
    else:
        bundle, folder, detail_root = run_all(root), root / OUT_DIR, root / DETAIL_DIR
    detail_root.mkdir(parents=True, exist_ok=True)
    for rep, part in bundle["details"]["groups"].items():
        (detail_root / f"rejections_{rep}.json").write_text(json.dumps(jsonable(part["rejections"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        (detail_root / f"fits_{rep}.json").write_text(json.dumps(jsonable(part["fits"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        if "bucket_rows" in part:
            (detail_root / f"bucket_rows_{rep}.json").write_text(json.dumps(jsonable(part["bucket_rows"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    markdown, data = build_report(root, bundle=bundle)
    if args.smoke_test:
        data["smoke"] = True
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{REPORT_NAME}.json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / f"{REPORT_NAME}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(folder / f"{REPORT_NAME}.md")
    print(f"seconds={time.perf_counter() - started:.1f} warmup_equal={data['warmup_equal']} max_identity={data['max_identity_error']:.2e}")
    print(data["verdict"]["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
