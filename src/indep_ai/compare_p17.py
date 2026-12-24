"""【独立 AI 线 · 阶段十七-ENG】缩放后死区修复（``trading.deadband_post_scale``）的零重训验证报告（修复 1，P0 执行层 Bug）。

根因：阶段十交易映射里状态机在账户级约束（净敞口上限 → 组合波动缩放 → 总名义杠杆上限）之前，拿未缩放的定仓权重去比缩放后的仓位，
触发 ``RESIZE``；随后账户级缩放把目标缩回死区内，只剩一笔中位名义不到死区一半的「空转」成交。开关打开后死区比较挪到缩放之后。

本报告只读：四对运行（修复前 = 源运行，修复后 = ``p17_db_*``——只多打开这一个开关，复用源运行的集成组级样本外预测）的入库汇总与
本地基准档明细（组级预测带追踪重放 → 与入库汇总对账 → 拆腿归因）；不重跑训练、不调参、不改任何阈值。

强制验收（规格书修复 1）：开关打开后机械自磨损的笔数与手续费全部归 0。验收口径是**严格口径**——状态机给出的同向调仓里，缩放后的
最终目标权重与当前权重之差不超过 ``rebalance_deadband`` 的那一类（开关抑制的正是这一类，:func:`src.indep_ai.turnover.classify_legs`
的 ``cancelled_by_scaling=True``）。阶段十六 Step 1 的标签「同向调仓 · 状态机：与缩放后的仓位比较出了死区」是启发式近似（定仓权重
变化与盯市漂移都不超死区即计入），默认行为原样保留；本报告把两种口径并列。
规格书：docs/PHASE17_ENG_FIX_SPEC.md 修复 1 与第 2 节验收 1。全部数字从汇总与明细里取，报告文字只做插值。
"""
from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import DEV_SEALED_FROM
from . import backtester as bt
from . import compare_p9 as c9
from . import eval_common as ec
from . import pipeline as ai
from . import turnover as tv
from .report import clock, fmt, md_table, mult, pct, span

STAGE = "阶段十七-ENG · 缩放后死区修复的零重训验证"
OUT_DIR = "reports/indep_ai/phase17_eng_fix"
REPORT = "deadband_fix_verification"  # reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}
SWITCH = "deadband_post_scale"
# (代号, 修复前 = 源运行, 修复后 = 只打开开关的零重训回放)
P17_RUNS: tuple[tuple[str, str, str], ...] = (
    ("G2-0", "p13a_base", "p17_db_g2_0"), ("M0", "p14_g2_p", "p17_db_m0"), ("M2", "p15_m2_mlp_384", "p17_db_m2"), ("C0-seq", "p16_c0_seq", "p17_db_c0_seq"),
)
P17_CODES = tuple(code for code, _, _ in P17_RUNS)
P17_BASE = "G2-0"
P17_PROMOTION: dict[str, float] = dict(ec.G2_PROMOTION)  # 任务书：6 项 G2 门槛核对沿用原 G2 六项核心标准
P17_RECENT = c9.P14_RECENT  # 2023-12 ~ 2026-05
P17_BOOT: dict[str, Any] = dict(c9.P14_BOOT)  # 10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间
SIDES = ("before", "after")
MODES = ("phase16", "precise")  # 阶段十六原标签 / 精确的「被账户级缩放抵消」分类
BUCKET_KEYS = ("n_fills", "n_legs", "fees", "realized", "share_fees", "median_notional_per_fill")
EMPTY_BUCKET: dict[str, Any] = {"n_fills": 0, "n_legs": 0, "fees": 0.0, "realized": 0.0, "share_fees": 0.0, "median_notional_per_fill": 0.0}
WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，窗口后段同时是历史研究对照窗，"
    "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。"
)

__all__ = [
    "MODES", "OUT_DIR", "P17_BASE", "P17_BOOT", "P17_CODES", "P17_PROMOTION", "P17_RECENT", "P17_RUNS", "REPORT", "SIDES", "STAGE", "SWITCH", "build_deadband_report",
    "P17_CAVEATS", "WINDOW_NOTE", "check_attribution", "check_p17_runs", "load_p17_run", "make_replayer", "mechanical_verdict", "p17_answers", "p17_promotion", "performance",
    "render_deadband_markdown", "replay_attribution", "turnover_facts",
]


def load_p17_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场源运行或修复后运行的入库汇总：:func:`src.indep_ai.compare_p9.load_p15_run` 的全部内容，外加缩放后死区的登记块
    （``summary.deadband_post_scale``，源运行没有这个块）与预测复用来源。"""
    run = c9.load_p15_run(code, run_id, root)
    summary = ec._read_summary(root / c9.AI_DIR / run_id / "summary.json")
    run.update(deadband_block=summary.get(SWITCH), reused=summary.get("reused_predictions_from"), counts={group: summary["runs"][group]["levels"][run["base_tag"]]["counts"] for group in run["seeds"]})
    return run


def _flat(document: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _snapshot_config(root: Path, run_id: str) -> dict[str, Any]:
    return _flat(yaml.safe_load((root / c9.AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"])


def check_p17_runs(models: dict[str, dict[str, dict[str, Any]]], root: Path) -> dict[str, Any]:
    """受控验证自洽核对：窗口 / 折数 / 交易映射 / 集成分组 / 封存声明逐场核对；每一对运行的配置只差 ``run.name`` 与
    ``trading.deadband_post_scale``，修复后的一场必须登记复用源运行的集成组级预测、登记块里三个集成组都有被抑制的调仓决策；
    修复前的一场不得有登记块。任何一项对不上直接报错；返回 ``{window, kinds, sealed, pairs}``。"""
    if set(models) != set(SIDES) or any(list(models[side]) != list(P17_CODES) for side in SIDES):
        raise ValueError(f"实验集合不是登记的 {P17_CODES} × 修复前 / 修复后")
    every = [models[side][code] for side in SIDES for code in P17_CODES]
    windows = {(m["window"]["oos_start"], m["window"]["oos_end"], m["window"]["n_folds"]) for m in every}
    if len(windows) != 1:
        raise ValueError("各场的样本外窗口 / 折数不一致，不能同台对比")
    window = dict(every[0]["window"])
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    base_mapping = models["before"][P17_BASE]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("signal_mode"), base_mapping.get("weight_state_mode"),
            base_mapping.get("net_exposure_cap"), base_mapping.get("portfolio_vol_target_ann")) != (24, "cs_demean", "mtm", 0.20, 0.15):
        raise ValueError(f"交易映射不是锁定的 24H 决策 + cs_demean + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    details: dict[str, Any] = {"window": window, "kinds": {}, "sealed": True, "pairs": {}}
    for model in every:
        code, run_id = model["code"], model["run_id"]
        details["kinds"][f"{model['side']}:{code}"] = model["kind"]
        if model["mapping"] != base_mapping:
            raise ValueError(f"{run_id} 的交易映射与 G2-0 不一致：{model['mapping']}")
        if [tuple(g["seeds"]) for g in model["ensemble"]["groups"]] != list(c9.P11_LOCKED_GROUPS):
            raise ValueError(f"{run_id} 的集成分组与锁定的三组不符")
        snapshot = _snapshot_config(root, run_id)
        if str(snapshot.get("data.sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snapshot.get("data.end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{run_id} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if window.get("panel_end") and datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run_id} 的样本外窗口右端 {window['panel_end']} 不在封存起点之前")
        if (snapshot.get("trading.rebalance_deadband"), float(snapshot.get("trading.entry_thresh", 0)), float(snapshot.get("trading.exit_thresh", 0))) != (0.03, 0.002, 0.0004):
            raise ValueError(f"{run_id} 的 D0 状态机常数不是锁定的 0.0020 / 0.0004 / 0.03")
        if snapshot.get("trading.no_reversal"):
            raise ValueError(f"{run_id} 打开了不反手对照：本轮验证只在原状态机上")
    for code, before, after in P17_RUNS:
        left, right = models["before"][code], models["after"][code]
        if left["kind"] != right["kind"] or left["params"] != right["params"]:
            raise ValueError(f"{code} 修复前后的模型不一致，不是同一组预测")
        source = _snapshot_config(root, before)
        if left["deadband_block"] is not None or source.get(f"trading.{SWITCH}") is not None:
            raise ValueError(f"源运行 {before} 不应登记缩放后死区")
        turned = _snapshot_config(root, after)
        block = right["deadband_block"]
        if turned.get(f"trading.{SWITCH}") is not True or block is None or block.get("rebalance_deadband") != 0.03:
            raise ValueError(f"{after} 没有打开 {SWITCH} 或没有登记块")
        diff = {key for key in set(source) | set(turned) if source.get(key) != turned.get(key)}
        if diff != {"run.name", f"trading.{SWITCH}"}:
            raise ValueError(f"{after} 的配置与源运行 {before} 的差异不是只有 run.name 与 trading.{SWITCH}：{sorted(diff)}")
        reused = right["reused"]
        if not reused or reused.get("run_id") != before or reused.get("granularity") != "ensemble_group":
            raise ValueError(f"{after} 没有登记复用源运行 {before} 的集成组级预测")
        suppressed = block.get("n_suppressed_resize") or {}
        if set(suppressed) != set(right["seeds"]) or any(int(value) <= 0 for value in suppressed.values()):
            raise ValueError(f"{after} 的登记块里三个集成组都应有被抑制的调仓决策：{suppressed}")
        if any(int(right["counts"][group].get("n_suppressed_resize", 0)) != int(suppressed[group]) for group in right["seeds"]):
            raise ValueError(f"{after} 的登记块与各集成组基准档的计数对不上")
        if any(int(left["counts"][group].get("n_suppressed_resize", 0)) != 0 for group in left["seeds"]):
            raise ValueError(f"源运行 {before} 的基准档计数里出现了被抑制的调仓决策")
        details["pairs"][code] = {
            "before": before, "after": after, "kind": right["kind"], "reused_dir": reused.get("dir"), "n_predictions_per_group": reused.get("n_predictions_per_group"),
            "n_suppressed_resize": {group: int(suppressed[group]) for group in right["seeds"]},
        }
    return details


def performance(model: dict[str, Any]) -> dict[str, Any]:
    """一场运行在基准档与 Maker 档上的绩效总览（逐集成组 + 跨组中位数 [min, max]）：净夏普、年化单边换手、手续费、毛盈亏与净盈亏
    （初始净值单位；毛盈亏 = 净盈亏 + 手续费，含期末浮动）。"""

    def stats(values: list[Any]) -> dict[str, Any]:
        clean = [None if value is None or not math.isfinite(float(value)) else float(value) for value in values]
        if not clean or any(value is None for value in clean):
            return {"median": None, "min": None, "max": None, "values": clean}
        return {"median": float(np.median(clean)), "min": min(clean), "max": max(clean), "values": clean}

    tag = c9.BASE_TAG
    net = [model["seed_pnl"][group][tag]["net"] for group in model["seeds"]]
    fees = [model["seed_fees"][group][tag] for group in model["seeds"]]
    return {
        "run_id": model["run_id"], "base_tag": tag,
        "sharpe": stats([model["seed_levels"][group][tag]["sharpe"] for group in model["seeds"]]),
        "maker_sharpe": stats([model["seed_levels"][group]["maker"]["sharpe"] for group in model["seeds"]]),
        "turnover": stats([model["seed_turnover_annual"][group][tag] for group in model["seeds"]]),
        "fees": stats(fees), "net": stats(net), "gross": stats([None if n is None or f is None else n + f for n, f in zip(net, fees, strict=True)]),
    }


def _dense_for(root: Path, run_id: str) -> Any:
    snapshot = yaml.safe_load((root / c9.AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
    params = ai.load_params(snapshot)
    return tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM)


def replay_attribution(root: Path, run_id: str, dense: Any) -> dict[str, dict[str, Any]]:
    """一场运行三个集成组在两种口径下的换手归因（带追踪重放 → 与入库汇总对账 → 拆腿；对账不过直接报错）。只保留报告用的字段。"""
    replayed = tv.replay_legs(root, run_id, dense=dense)
    legs, results, params = replayed["legs"], replayed["results"], replayed["params"]
    deadband = params.rules.rebalance_deadband
    keep = ("n_fills", "fees", "share_fees")
    out: dict[str, dict[str, Any]] = {}
    for group, frame in legs.items():
        out[group] = {}
        for mode in MODES:
            attribution = tv.aggregate(tv.classify_legs(frame, deadband=deadband, cancelled_by_scaling=mode == "precise"), results[group].fills, deadband=deadband)
            out[group][mode] = {
                "n_fills": attribution["n_fills"], "fees": attribution["fees"], "notional": attribution["notional"], "identity": attribution["identity"],
                "n_label_mismatch": attribution["n_label_mismatch"], "n_unmatched": attribution["n_unmatched"],
                "by_group": {name: {key: item[key] for key in keep} for name, item in attribution["by_group"].items()},
                "by_kind": {name: {key: item[key] for key in keep} for name, item in attribution["by_kind"].items()},
                "by_trigger": {name: {key: item[key] for key in BUCKET_KEYS} for name, item in attribution["by_trigger"].items()},
            }
    return out


def make_replayer(root: Path) -> Callable[[Path, str], dict[str, dict[str, Any]]]:
    """默认的归因重放：稠密面板只装一次（八场运行的配置只有 run.name 与开关不同，面板、切分与币池相同）。"""
    holder: list[Any] = []

    def replay(root_: Path, run_id: str) -> dict[str, dict[str, Any]]:
        if not holder:
            holder.append(_dense_for(root_, run_id))
        return replay_attribution(root_, run_id, holder[0])

    return replay


def _bucket(attribution: dict[str, Any], label: str) -> dict[str, Any]:
    item = attribution["by_trigger"].get(label)
    return dict(EMPTY_BUCKET) if item is None else {key: item[key] for key in BUCKET_KEYS}


def turnover_facts(groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """一场运行的换手归因摘要（逐集成组 + 合计）：总手续费与五组占比、同向调仓、机械自磨损（严格口径）、阶段十六原标签的同一标签、
    以及修复后仍要发出的「两次决策之间账户级缩放变了」那一类。"""
    out: dict[str, Any] = {"n_fills": {}, "fees": {}, "by_group": {}, "resize": {}, "mechanical": {}, "legacy_label": {}, "rescale": {}}
    for group, modes in groups.items():
        precise, legacy = modes["precise"], modes["phase16"]
        out["n_fills"][group], out["fees"][group] = int(precise["n_fills"]), float(precise["fees"])
        out["by_group"][group] = {name: {"n_fills": int(item["n_fills"]), "fees": float(item["fees"]), "share_fees": float(item["share_fees"])} for name, item in precise["by_group"].items()}
        out["resize"][group] = {key: precise["by_kind"].get(bt.RESIZE, EMPTY_BUCKET)[key] for key in ("n_fills", "fees", "share_fees")}
        out["mechanical"][group] = _bucket(precise, tv.T_RESIZE_OTHER)
        out["legacy_label"][group] = _bucket(legacy, tv.T_RESIZE_OTHER)
        out["rescale"][group] = _bucket(precise, tv.T_RESIZE_RESCALE)
    if any(abs(float(item["identity"]["fees"])) > 1e-12 for modes in groups.values() for item in modes.values()):
        raise ValueError("触发原因汇总的手续费之和与成交明细对不上")
    fees = math.fsum(out["fees"].values())
    mechanical = math.fsum(part["fees"] for part in out["mechanical"].values())
    legacy = math.fsum(part["fees"] for part in out["legacy_label"].values())
    out["totals"] = {
        "n_fills": sum(out["n_fills"].values()), "fees": fees,
        "mechanical_n_legs": sum(int(part["n_legs"]) for part in out["mechanical"].values()), "mechanical_n_fills": sum(int(part["n_fills"]) for part in out["mechanical"].values()),
        "mechanical_fees": mechanical, "mechanical_share": mechanical / fees if fees else 0.0,
        "mechanical_realized": math.fsum(float(part["realized"]) for part in out["mechanical"].values()),
        "mechanical_median_notional": float(np.median([float(part["median_notional_per_fill"]) for part in out["mechanical"].values()])) if out["mechanical"] else 0.0,
        "legacy_n_legs": sum(int(part["n_legs"]) for part in out["legacy_label"].values()), "legacy_fees": legacy, "legacy_share": legacy / fees if fees else 0.0,
        "resize_fees": math.fsum(part["fees"] for part in out["resize"].values()),
    }
    return out


def mechanical_verdict(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """强制验收（规格书修复 1）：开关打开后机械自磨损的笔数与手续费全部为 0，且修复前每个模型、每个集成组都确有这一类成交。"""
    n_ledgers = sum(len(item["mechanical"]) for item in after.values())
    legs_after = [int(part["n_legs"]) for item in after.values() for part in item["mechanical"].values()]
    fees_after = [float(part["fees"]) for item in after.values() for part in item["mechanical"].values()]
    legs_before = [int(part["n_legs"]) for item in before.values() for part in item["mechanical"].values()]
    parts = [part for item in before.values() for part in item["mechanical"].values()]
    return {
        "n_ledgers": n_ledgers, "passed": bool(n_ledgers and all(n == 0 for n in legs_after) and all(f == 0.0 for f in fees_after) and all(n > 0 for n in legs_before)),
        "before": {"n_legs": sum(legs_before), "n_fills": sum(int(part["n_fills"]) for part in parts), "fees": math.fsum(float(part["fees"]) for part in parts),
                   "realized": math.fsum(float(part["realized"]) for part in parts),
                   "median_notional_per_fill": float(np.median([float(part["median_notional_per_fill"]) for part in parts])) if parts else 0.0},
        "after": {"n_legs": sum(legs_after), "n_fills": sum(int(part["n_fills"]) for item in after.values() for part in item["mechanical"].values()),
                  "fees": math.fsum(fees_after)},
    }


def check_attribution(attribution: dict[str, dict[str, dict[str, Any]]]) -> None:
    """两种口径之间的自洽核对（对不上直接报错）：修复前的每一组，严格口径的机械自磨损必须是阶段十六原标签的子集（原标签是上界）；
    修复后的每一组，严格口径为 0，原标签的残余必须逐腿等于「两次决策之间账户级缩放变了」那一类（否则说明分类与开关的行为不一致）。"""
    for code in P17_CODES:
        before, after = attribution["before"][code], attribution["after"][code]
        for group in before["mechanical"]:
            if int(before["mechanical"][group]["n_legs"]) > int(before["legacy_label"][group]["n_legs"]):
                raise ValueError(f"{code} {group} 修复前：严格口径的机械自磨损超过了阶段十六原标签，两种口径不自洽")
            if int(after["mechanical"][group]["n_legs"]) != 0 or float(after["mechanical"][group]["fees"]) != 0.0:
                raise ValueError(f"{code} {group} 修复后仍有机械自磨损：{after['mechanical'][group]}")
            if int(after["legacy_label"][group]["n_legs"]) != int(after["rescale"][group]["n_legs"]):
                raise ValueError(f"{code} {group} 修复后：阶段十六原标签的残余与精确分类的「缩放变了」对不上")
            if abs(float(after["legacy_label"][group]["fees"]) - float(after["rescale"][group]["fees"])) > 1e-12:
                raise ValueError(f"{code} {group} 修复后：两种口径的手续费对不上")


def p17_promotion(
    models: dict[str, dict[str, dict[str, Any]]], eras: dict[str, dict[str, dict[str, Any]]], correlation: dict[str, Any], *, gate_1: str, sealed: bool,
) -> dict[str, Any]:
    """任务书的「6 项 G2 门槛核对」：原 G2 六项核心标准（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`），三组参照并列——

    * ``vs_g2_0``：四个修复后的运行相对 **G2-0 修复后**（同一套执行规则下的模型对照）；
    * ``vs_registered``：相对已登记的参照 G2-0 = 已入库 ``P13_BASE``（修复前），与阶段十四 ~ 十六的判定同一参照；
    * ``own``：每个模型修复后相对**自己修复前**（修复本身对六项的影响）。

    达标只表示通过门槛核对，不构成提名：本轮是执行层修复的验证，不是候选评选。"""

    def core(side: str, cand: str, ref_side: str, ref: str) -> dict[str, Any]:
        base, levels = c9.p15_levels(models[ref_side][ref]), c9.p15_levels(models[side][cand])
        gain = None if levels["sharpe"] is None or base["sharpe"] is None else levels["sharpe"] - base["sharpe"]
        recent = eras[side][cand][P17_RECENT]["sharpe"]["median"]
        checks = ec.g2_core_checks(
            gain=gain, recent=recent, spread=levels["spread"], base_spread=base["spread"], turnover=levels["turnover"], rho=correlation["max_abs_median"][(side, cand)],
            correlation_complete=correlation["complete"], gate_1=gate_1, sealed=sealed, thresholds=P17_PROMOTION,
            recent_label=c9.P15_RECENT_LABEL, overlap_label=c9.P13_RULE_SEGMENT,
        )
        passed = sum(1 for check in checks.values() if check["passed"])
        return {"sharpe": levels["sharpe"], "recent_sharpe": recent, "spread": levels["spread"], "turnover": levels["turnover"], "gain": gain,
                "checks": checks, "n_core_passed": passed, "passed": passed == len(checks)}

    out: dict[str, Any] = {"recent_era": P17_RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": P17_PROMOTION, "reference": {}, "candidates": {code: {} for code in P17_CODES}}
    for name, side, ref_side, ref in (
        ("vs_g2_0", "after", "after", P17_BASE), ("vs_registered", "after", "before", P17_BASE),
    ):
        base = models[ref_side][ref]
        out["reference"][name] = {**c9.p15_levels(base), "recent_sharpe": eras[ref_side][ref][P17_RECENT]["sharpe"]["median"], "run_id": base["run_id"]}
        for cand in P17_CODES:
            out["candidates"][cand][name] = core(side, cand, ref_side, ref)
    for cand in P17_CODES:
        base = models["before"][cand]
        out["reference"][f"own:{cand}"] = {**c9.p15_levels(base), "recent_sharpe": eras["before"][cand][P17_RECENT]["sharpe"]["median"], "run_id": base["run_id"]}
        out["candidates"][cand]["own"] = core("after", cand, "before", cand)
    return out


def build_deadband_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    replay: Callable[[Path, str], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """只读八场的入库汇总与本地基准档明细，生成缩放后死区修复的验证报告；返回 ``{"markdown", "data"}``。

    数据来源：四对运行的入库汇总（绩效、日收益序列、登记块）；组级预测带追踪重放后的拆腿归因（先与入库汇总对账，对不上直接报错）；
    与 ``T3_ASVOL`` 的相关性读它的本地逐日净值（读前交叉核对）。``replay`` 缺省是真实的带追踪重放（稠密面板只装一次）；测试可以注入
    伪造的归因结果。不重跑训练、不调参、不改任何阈值；任何一场没有入库汇总即报错（不补算、不猜）。"""
    if gate_1 not in c9.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {c9.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(timezone.utc)).isoformat()
    missing = [run_id for _, before, after in P17_RUNS for run_id in (before, after) if not (root / c9.AI_DIR / run_id / "summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"缺少已入库汇总：{', '.join(missing)}（四对运行必须齐全，不补算、不猜）")
    models: dict[str, dict[str, dict[str, Any]]] = {"before": {}, "after": {}}
    for code, before, after in P17_RUNS:
        for side, run_id in (("before", before), ("after", after)):
            model = load_p17_run(code, run_id, root)
            model["side"] = side
            models[side][code] = model
    facts = check_p17_runs(models, root)
    t3, t3_evidence = c9.rule_reference(root)  # 来源越过封存起点 / 无法核验：不读，T3 相关性缺证（t3 为 None）
    rules: dict[str, Any] = {}
    rules[c9.P13_RULE_SEGMENT] = None if t3 is None or t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = c9.p13_correlation({(side, code): model for side in SIDES for code, model in models[side].items()}, rules)
    if t3_evidence["status"] != "ok":
        correlation["evidence"] = t3_evidence  # 阶段二十二-FIX P0-2：缺证如实标注，第 ⑤ 项（相关性）暂停判定、不记通过
    eras = {side: {code: c9.p13_slices(model, c9.P13_ERAS) for code, model in models[side].items()} for side in SIDES}
    promotion = p17_promotion(models, eras, correlation, gate_1=gate_1, sealed=facts["sealed"])
    boot: dict[str, Any] = {}
    for code, _, _ in P17_RUNS:
        left = {group: models["after"][code]["daily"][group] for group in models["after"][code]["seeds"]}
        right = {group: models["before"][code]["daily"][group] for group in models["before"][code]["seeds"]}
        boot[code] = {
            metric: ec._paired_boot(left, right, metric=metric, block_days=int(P17_BOOT["block_days"]), n_boot=int(P17_BOOT["n_boot"]), seed=int(P17_BOOT["seed"]),
                                    confidence=float(P17_BOOT["confidence"]))
            for metric in ("sharpe", "total_return")
        }
    do_replay = replay if replay is not None else make_replayer(root)
    attribution = {
        side: {code: turnover_facts(do_replay(root, before if side == "before" else after)) for code, before, after in P17_RUNS} for side in SIDES
    }
    check_attribution(attribution)
    perf = {side: {code: performance(model) for code, model in models[side].items()} for side in SIDES}
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "stage": STAGE, "switch": SWITCH, "rule": bt.DEADBAND_POST_SCALE_RULE,
        "rebalance_deadband": 0.03, "window": facts["window"], "window_note": WINDOW_NOTE, "codes": list(P17_CODES), "base": P17_BASE,
        "pairs": facts["pairs"], "kinds": facts["kinds"], "sealed": facts["sealed"],
        "performance": perf, "attribution": attribution, "mechanical": mechanical_verdict(attribution["before"], attribution["after"]),
        "eras": {side: {code: eras[side][code][P17_RECENT] for code in P17_CODES} for side in SIDES},
        "correlation": {"complete": correlation["complete"], "max_abs_median": {f"{side}:{code}": value for (side, code), value in correlation["max_abs_median"].items()},
                       **({"evidence": t3_evidence} if t3_evidence["status"] != "ok" else {})},
        "bootstrap": boot, "promotion": promotion,
        "rules": {c9.P13_RULE_ANCHOR: None if t3 is None else {key: value for key, value in t3.items() if key != "daily"}},
        "thresholds": {"promotion": P17_PROMOTION, "bootstrap": P17_BOOT},
        "caveats": list(P17_CAVEATS),
    }
    data["answers"] = p17_answers(data)  # 首页四问的直答（纯函数，文字只做插值）
    return {"markdown": render_deadband_markdown(data), "data": data}


P17_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    "① 强制验收按**严格口径**判定：状态机给出的同向调仓里，「缩放后的最终目标权重与当前权重之差 ≤ rebalance_deadband（0.03）」的那一类才是开关抑制的对象。"
    "阶段十六 Step 1 的 `turnover.py` 标签「同向调仓 · 状态机：与缩放后的仓位比较出了死区」是启发式近似（定仓权重变化与盯市漂移都不超死区即计入），"
    "修复后仍会落在缩放后确实出了死区的调仓上——这些调仓按规格书的规则必须发出，不是机械自磨损；原标签的默认行为不变（阶段十六已入库的归因报告逐字节复现），"
    "精确分类是默认关闭的 `cancelled_by_scaling`。",
    "② 因此阶段十六归因报告里「同向调仓 20.6%（其中机械调仓 14.4%）」的手续费占比是按原标签算的上界：严格口径下机械自磨损的手续费占比见上表"
    "「修复前严格口径」一列；阶段十六的 `turnover_{attribution,control,detail}` 本轮没有重生成，是否用精确分类重出留研发团队裁定。",
    "③ 汇总登记块里的 `n_suppressed_resize` 是决策时钟（4H）上被抑制的**决策次数**，归因表里的腿数是实际成交的**腿数**（一笔成交拆成一或两腿）；"
    "两者口径不同，不要求相等。",
    "④ 「6 项 G2 门槛核对」沿用原 G2 六项核心标准（纯函数 `eval_common.g2_core_checks`），三组参照并列：`vs_g2_0`（相对 G2-0 修复后，同一套执行规则下的模型对照）、"
    "`vs_registered`（相对已登记的 G2-0 = 已入库 P13_BASE，与阶段十四 ~ 十六同一参照，只进 JSON）、`own`（相对自己修复前）。本轮是执行层修复的验证，达标不构成提名。",
    "⑤ 毛盈亏 = 净盈亏 + 手续费（初始净值单位，含期末浮动）；年化单边换手 = 12 × 月度单边换手，取跨集成组中位数。净夏普差与净收益差的 90% 区间是"
    " 10 天循环区块 × 10,000 次 × 种子 20261215 的配对 Bootstrap（修复后对修复前，逐集成组日收益中位数之差）。",
    "⑥ 开关默认关闭：关闭时账本、成交明细、决策追踪与配置快照逐字节不变（`tests/test_phase17_eng_fix.py` 的黄金摘要）；本轮只验证执行层修复，"
    "是否把 `deadband_post_scale` 设为新默认、现役冠军是否换账本，留研发团队裁定。封存盲测集（2026-06-01 起）一个字节都没有读。",
)


def _pair(before: Any, after: Any, render) -> str:
    return f"{render(before)} → {render(after)}"


def p17_answers(data: dict[str, Any]) -> dict[str, str]:
    """首页四问的直答（纯函数；文字里的数全部来自 ``data``，不手打）。"""
    verdict, attribution, perf = data["mechanical"], data["attribution"], data["performance"]
    legs = {code: [int(part["n_legs"]) for part in attribution["before"][code]["mechanical"].values()] for code in P17_CODES}
    fees_before = math.fsum(float(item["totals"]["fees"]) for item in attribution["before"].values())
    answers: dict[str, str] = {}
    answers["mechanical"] = (
        f"**{'通过' if verdict['passed'] else '未通过'}**。{verdict['n_ledgers']} 条基准档账本上，机械自磨损（严格口径）修复前合计 "
        f"{verdict['before']['n_fills']:,} 笔成交 / {verdict['before']['n_legs']:,} 腿、手续费 {verdict['before']['fees']:.4f}（占这四场修复前手续费合计的 "
        f"{pct(verdict['before']['fees'] / fees_before)}），这些成交的已实现价格损益合计 {verdict['before']['realized']:+.4f}、单笔成交名义中位数 "
        f"{verdict['before']['median_notional_per_fill']:.4f}（初始净值单位，不到死区 0.03 的一半）；修复后 {verdict['after']['n_fills']} 笔 / "
        f"{verdict['after']['n_legs']} 腿、手续费 {verdict['after']['fees']:.4f}。"
        "逐模型逐集成组的腿数（修复前 → 修复后）：" + "；".join(f"`{code}` {'/'.join(f'{n:,}' for n in legs[code])} → 0" for code in P17_CODES) + "。"
    )
    legacy = [f"`{code}` {'/'.join(str(int(part['n_legs'])) for part in attribution['after'][code]['legacy_label'].values())} 腿（手续费 {attribution['after'][code]['totals']['legacy_fees']:.4f}）" for code in P17_CODES]
    answers["legacy"] = (
        "阶段十六的原标签是启发式近似，修复后仍会落在一些缩放后**确实**出了死区的调仓上——这些调仓按规格书的规则必须发出，不是机械自磨损。"
        "修复后带这个标签的腿数（逐集成组）：" + "；".join(legacy) + "。精确分类把这一类记为「两次决策之间账户级缩放变了」，腿数与原标签逐组相同。"
    )
    cells = []
    for code in P17_CODES:
        left, right = perf["before"][code], perf["after"][code]
        boot, total = data["bootstrap"][code]["sharpe"], data["bootstrap"][code]["total_return"]
        cells.append(
            f"`{code}` 0.08% 档中位净夏普 {fmt(left['sharpe']['median'], 3)} → {fmt(right['sharpe']['median'], 3)}（{boot['point']:+.3f}，90% 区间 "
            f"[{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]{'，不含 0' if boot['excludes_zero'] else '，含 0'}），年化单边换手 {mult(left['turnover']['median'], 1)} → "
            f"{mult(right['turnover']['median'], 1)}，手续费 {fmt(left['fees']['median'], 4)} → {fmt(right['fees']['median'], 4)}，净盈亏 "
            f"{fmt(left['net']['median'], 4)} → {fmt(right['net']['median'], 4)}（复利净收益差 {total['point']:+.4f}，90% 区间 [{total['ci_low']:+.4f}, {total['ci_high']:+.4f}]"
            f"{'，不含 0' if total['excludes_zero'] else '，含 0'}）"
        )
    ups = sum(1 for code in P17_CODES if data["bootstrap"][code]["sharpe"]["point"] > 0.0)
    excluding = [code for code in P17_CODES if data["bootstrap"][code]["sharpe"]["excludes_zero"]]
    answers["performance"] = (
        "修复前后（同一组样本外预测、只多打开这一个开关）：" + "；".join(cells) + "。"
        f"四个模型里净夏普上升的 {ups} 个；净夏普差的 90% 区间不含 0 的模型：{'、'.join(f'`{code}`' for code in excluding) if excluding else '无'}——"
        + ("机械自磨损归零是确定性的账务事实，净绩效的变化在配对重采样下没有定论。" if not excluding else "机械自磨损归零是确定性的账务事实，净绩效的变化须连同上面的区间一起读。")
    )
    gates = []
    for code in P17_CODES:
        blocks = {name: data["promotion"]["candidates"][code][name] for name in ("vs_g2_0", "own")}
        failed = {name: "、".join(key for key, check in block["checks"].items() if not check["passed"]) for name, block in blocks.items()}
        gates.append(
            f"`{code}` 相对 G2-0 修复后 {blocks['vs_g2_0']['n_core_passed']} / 6（未过：{failed['vs_g2_0'] or '无'}），相对自己修复前 "
            f"{blocks['own']['n_core_passed']} / 6（未过：{failed['own'] or '无'}）"
        )
    answers["gates"] = "；".join(gates) + "。达标只表示通过门槛核对，不构成提名。"
    return answers


def _check_cell(check: dict[str, Any], kind: str) -> str:
    value = check["value"]
    if value is None:
        return "✗ —"
    if kind == "gate":
        return ("✓ " if check["passed"] else "✗ ") + str(value)
    return ("✓ " if check["passed"] else "✗ ") + (f"{value:.2f}×" if kind == "turnover" else f"{value:+.3f}" if kind == "gain" else f"{value:.3f}")


def render_deadband_markdown(data: dict[str, Any]) -> str:
    answers, perf, attribution = data["answers"], data["performance"], data["attribution"]
    lines = [
        f"# {STAGE}", "",
        f"- 生成时间：{clock(data['created_at'])}",
        f"- Gate 1：{data['gate_1']}（{data['gate_1_note']}）",
        f"- 开关：`trading.{SWITCH}: true`（默认关闭；只与阶段十交易映射同时使用）——{data['rule']}；死区 `rebalance_deadband = {data['rebalance_deadband']}`。",
        f"- 窗口性质：{data['window_note']}",
        "- 数据来源：八场运行的入库汇总（`reports/indep_ai/<run_id>/summary.json`）；四对运行的本地基准档明细——组级样本外预测带追踪重放后与入库汇总逐组对账、"
        "拆腿归因（`turnover.py`，修复前后各一遍）；与 `T3_ASVOL` 的相关性读它的本地逐日净值（读前交叉核对）。修复后的四场只多打开这一个开关，"
        "复用源运行的集成组级样本外预测，零重训、零调参，各只回放一次。",
        "- 守则：只读、不重跑训练、不调参、不改任何阈值；本报告是执行层修复的验证，窗口后段是历史研究对照窗，读数不构成验收或提名。",
        "", "## 结论直答", "",
        "① 机械自磨损是否归零（强制验收）：" + answers["mechanical"], "",
        "② 修复后仍在发出的「状态机调仓」：" + answers["legacy"], "",
        "③ 修复前后的绩效：" + answers["performance"], "",
        "④ 6 项 G2 门槛核对：" + answers["gates"], "",
        "## 一、换手归因：修复前后（基准档 0.08%，逐集成组）", "",
        "机械自磨损 = 严格口径（状态机给出的同向调仓里，缩放后的最终目标权重与当前权重之差 ≤ 死区 0.03 的那一类，正是开关抑制的对象）；"
        "阶段十六标签 = `turnover.py` 原有的启发式标签「同向调仓 · 状态机：与缩放后的仓位比较出了死区」。金额都是初始净值单位。",
    ]
    rows = []
    for code in P17_CODES:
        left, right = attribution["before"][code], attribution["after"][code]
        for group in left["n_fills"]:
            a, b = left["mechanical"][group], right["mechanical"][group]
            rows.append([
                code if group == next(iter(left["n_fills"])) else "", group,
                f"{left['n_fills'][group]:,} → {right['n_fills'][group]:,}", _pair(left["fees"][group], right["fees"][group], lambda v: fmt(v, 4)),
                _pair(left["resize"][group]["fees"], right["resize"][group]["fees"], lambda v: fmt(v, 4)),
                f"{a['n_fills']:,} → {b['n_fills']}", f"{a['n_legs']:,} → {b['n_legs']}", _pair(a["fees"], b["fees"], lambda v: fmt(v, 4)),
                f"{left['legacy_label'][group]['n_legs']:,} → {right['legacy_label'][group]['n_legs']:,}",
            ])
        rows.append([
            f"**{code} 合计**", "3 组", f"{left['totals']['n_fills']:,} → {right['totals']['n_fills']:,}",
            _pair(left['totals']['fees'], right['totals']['fees'], lambda v: fmt(v, 4)),
            _pair(left['totals']['resize_fees'], right['totals']['resize_fees'], lambda v: fmt(v, 4)),
            f"{left['totals']['mechanical_n_fills']:,} → {right['totals']['mechanical_n_fills']}",
            f"{left['totals']['mechanical_n_legs']:,} → {right['totals']['mechanical_n_legs']}",
            f"{fmt(left['totals']['mechanical_fees'], 4)}（占本场手续费 {pct(left['totals']['mechanical_share'])}；已实现价格损益 {left['totals']['mechanical_realized']:+.4f}；"
            f"单笔成交名义中位数 {fmt(left['totals']['mechanical_median_notional'], 4)}） → {fmt(right['totals']['mechanical_fees'], 4)}",
            f"{left['totals']['legacy_n_legs']:,} → {right['totals']['legacy_n_legs']:,}",
        ])
    lines += ["", md_table(
        ["模型", "集成组", "成交笔数 前 → 后", "手续费 前 → 后", "其中同向调仓 前 → 后", "机械自磨损成交 前 → 后", "机械自磨损腿数 前 → 后", "机械自磨损手续费 前 → 后", "阶段十六标签腿数 前 → 后"],
        rows,
    ), ""]
    lines += ["## 二、绩效对照：修复前后（跨集成组中位数 [min, max]）", ""]
    rows = []
    for code in P17_CODES:
        left, right = perf["before"][code], perf["after"][code]
        boot = data["bootstrap"][code]["sharpe"]
        rows.append([
            f"`{code}`（{data['kinds']['after:' + code]}）", _pair(span(left["sharpe"], lambda v: fmt(v, 3)), span(right["sharpe"], lambda v: fmt(v, 3)), str),
            _pair(span(left["maker_sharpe"], lambda v: fmt(v, 3)), span(right["maker_sharpe"], lambda v: fmt(v, 3)), str),
            _pair(span(left["turnover"], lambda v: mult(v, 1)), span(right["turnover"], lambda v: mult(v, 1)), str),
            _pair(span(left["fees"], lambda v: fmt(v, 4)), span(right["fees"], lambda v: fmt(v, 4)), str),
            _pair(span(left["gross"], lambda v: fmt(v, 4)), span(right["gross"], lambda v: fmt(v, 4)), str),
            _pair(span(left["net"], lambda v: fmt(v, 4)), span(right["net"], lambda v: fmt(v, 4)), str),
            f"{boot['point']:+.3f} [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]{'（不含 0）' if boot['excludes_zero'] else '（含 0）'}",
        ])
    lines += [md_table(
        ["模型", "0.08% 档净夏普", "Maker 档净夏普", "年化单边换手", "手续费", "毛盈亏（扣费前）", "净盈亏", "净夏普差 修复后 − 修复前（90% 区间）"], rows,
    ), ""]
    lines += ["## 三、6 项 G2 门槛核对", "",
              "原 G2 六项核心标准（纯函数 `eval_common.g2_core_checks`，常数 " + "、".join(f"{key} = {value}" for key, value in data["thresholds"]["promotion"].items()) + "）。"
              "`相对 G2-0 修复后` 是同一套执行规则下的模型对照（G2-0 自己是参照，增益与种子极差两项记「参照」）；`相对自己修复前` 是修复本身对六项的影响。"
              "相对已登记 G2-0（已入库 `P13_BASE`，与阶段十四 ~ 十六同一参照）的一组只进 JSON（`promotion.candidates.<模型>.vs_registered`）。", ""]
    order = ("sharpe_gain", "recent_sharpe", "seed_range", "turnover", "corr", "gate_1")
    kinds = {"sharpe_gain": "gain", "recent_sharpe": "num", "seed_range": "num", "turnover": "turnover", "corr": "num", "gate_1": "gate"}
    rows = []
    for code in P17_CODES:
        for name, title in (("vs_g2_0", "相对 G2-0 修复后"), ("own", "相对自己修复前")):
            block = data["promotion"]["candidates"][code][name]
            reference = name == "vs_g2_0" and code == data["base"]
            cells = ["参照" if reference and key in ("sharpe_gain", "seed_range") else _check_cell(block["checks"][key], kinds[key]) for key in order]
            rows.append([f"`{code}`" if name == "vs_g2_0" else "", title, *cells, f"{block['n_core_passed']} / 6"])
    lines += [md_table(["模型", "参照", "① 净夏普提升 ≥ +0.15", f"② {c9.P15_RECENT_LABEL} 子时代净夏普 ≥ 0.80", "③ 种子组极差低于参照", "④ 年化换手 ≤ 90×", "⑤ 与 T3_ASVOL 相关性 ≤ 0.20", "⑥ Gate 1 与封存", "通过项"], rows), ""]
    lines += ["## 口径说明", ""] + ([ec.t3_evidence_line(data["correlation"]["evidence"])] if data["correlation"].get("evidence") else [])
    lines += [f"- {item}" for item in data["caveats"]] + [""]
    return "\n".join(lines)
