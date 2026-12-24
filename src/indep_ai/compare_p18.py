"""【独立 AI 线 · 阶段十八 P1】训练安排、主动调仓频率与预测跨度的横向对比（只读；docs/PHASE18_REGISTER.md 第 3 ~ 5 节；任务书第 3、4、6 节）。

全部场次都在阶段十八 P0 锁定的新基线上（D0 规则 + 缩放后死区 + 订单复核）：四个零重训参照（``p18_or_*``，复用已入库的组级预测）、
六场新训练（M2-seq / T256 / B-shuffle / H24 / H48 / H72）与五场零重训的主动调仓日历回放（``p18_fr_*``，冻结 C0-seq 的 24H 预测）。

本报告只读：入库汇总、本地基准档账本 / 成交明细 / 组级预测、与 ``T3_ASVOL`` 的日收益相关性（读它的本地逐日净值，读前交叉核对）。
不重跑训练、不调参、不改任何阈值；读之前逐场核对登记（窗口 / 映射 / 集成分组 / 配置差异 / 复用来源），对不上直接报错。

首页四问（任务书第 6 节）：哪种训练安排值得保留？扩容是否有增量？降低调仓频率和拉长预测周期各贡献多少？是否有候选通过六项？
「稳定改善」只按登记的口径称呼（全期净夏普差与累计净收益差的 90% 区间下界都高于 0，且近期两项点估计都没有退步）；
其余比较一律标「探索性」。G2 六项用两套参照并列（已登记的 G2-0 = ``p13a_base``；修复后同规则的 G2-0 = ``p18_or_g2_0``）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM
from . import backtester as bt
from . import compare_p9 as c9
from . import compare_p16 as cp16
from . import eval_common as ec
from . import exposure_audit as ea
from . import pipeline as ai
from . import turnover as tv
from .report import md_table


STAGE = "阶段十八 P1 · 训练安排、主动调仓频率与预测跨度"


OUT_DIR = ea.OUT_DIR  # reports/indep_ai/phase18


REPORT = "comparison"  # reports/indep_ai/phase18/comparison.{md,json}


RUNS: dict[str, str] = {  # 代码 → run_id
    "G2-0": "p18_or_g2_0", "M0": "p18_or_m0", "M2": "p18_or_m2", "C0-seq": "p18_or_c0_seq",
    "M2-seq": "p18_m2_seq", "T256": "p18_t256", "B-shuffle": "p18_bshuffle", "H24": "p18_h24", "H48": "p18_h48", "H72": "p18_h72",
    "FR-2d": "p18_fr_c0_seq_2d", "FR-2d-ph1": "p18_fr_c0_seq_2d_ph1", "FR-3d": "p18_fr_c0_seq_3d", "FR-3d-ph1": "p18_fr_c0_seq_3d_ph1",
    "FR-3d-ph2": "p18_fr_c0_seq_3d_ph2",
}


BASELINES = ("G2-0", "M0", "M2", "C0-seq")  # 新基线上的四个零重训参照


TRAINING = ("M2-seq", "T256", "B-shuffle", "H24", "H48", "H72")  # 新训练


FREQUENCY = ("FR-2d", "FR-2d-ph1", "FR-3d", "FR-3d-ph1", "FR-3d-ph2")  # 冻结 C0-seq 预测的主动调仓日历


CANDIDATES = (*TRAINING, "FR-2d", "FR-3d")  # 进 G2 六项核对的候选（相位 1 / 2 的降频回放只做探索性对照）


REGISTERED = "G2-0-registered"  # 已入库的 p13a_base（旧死区）：G2 六项的正式参照


REGISTERED_RUN = "p13a_base"
# 代码 → (基线运行 = 配置对照的底稿, 与基线配置快照允许的差异键)


DIFFS: dict[str, tuple[str, set[str]]] = {
    **{code: (f"p17_db_{run_id[7:]}", {"run.name", "trading.order_risk_review"}) for code, run_id in ((c, RUNS[c]) for c in BASELINES)},
    "M2-seq": ("p18_or_c0_seq", {"run.name", "model.params.hidden1", "model.params.hidden2", "diagnostics.training_curves"}),
    "T256": ("p18_or_m0", {"run.name", "model.params.sample_order", "run.fold_cache", "diagnostics.training_curves"}),
    "B-shuffle": ("p18_or_c0_seq", {"run.name", "model.params.cost_aware.shuffle_chunks", "diagnostics.training_curves"}),
    **{code: ("p18_or_c0_seq", {"run.name", "folds.purge_hours", "model.params.label_horizon_hours", "diagnostics.training_curves"}) for code in ("H24", "H48", "H72")},
    "FR-2d": ("p18_or_c0_seq", {"run.name", "trading.decision_stride_days"}),
    "FR-2d-ph1": ("p18_or_c0_seq", {"run.name", "trading.decision_stride_days", "trading.decision_day_phase"}),
    "FR-3d": ("p18_or_c0_seq", {"run.name", "trading.decision_stride_days"}),
    "FR-3d-ph1": ("p18_or_c0_seq", {"run.name", "trading.decision_stride_days", "trading.decision_day_phase"}),
    "FR-3d-ph2": ("p18_or_c0_seq", {"run.name", "trading.decision_stride_days", "trading.decision_day_phase"}),
}
# 预登记的比较：名称 → (登记性质, 权重 {代码: 系数}；统计量 = Σ 系数 × 该场跨组中位数)


CONTRASTS: dict[str, tuple[str, dict[str, float]]] = {
    "M2-seq−C0-seq": ("主比较", {"M2-seq": 1.0, "C0-seq": -1.0}),
    "interaction": ("主比较（交互）", {"M2-seq": 1.0, "M2": -1.0, "C0-seq": -1.0, "M0": 1.0}),  # (M2-seq − M2) − (C0-seq − M0)
    "T256−M0": ("探索性", {"T256": 1.0, "M0": -1.0}),
    "B-shuffle−C0-seq": ("探索性", {"B-shuffle": 1.0, "C0-seq": -1.0}),
    "FR-2d−C0-seq": ("登记对照", {"FR-2d": 1.0, "C0-seq": -1.0}),
    "FR-2d-ph1−C0-seq": ("探索性（相位）", {"FR-2d-ph1": 1.0, "C0-seq": -1.0}),
    "FR-3d−C0-seq": ("登记对照", {"FR-3d": 1.0, "C0-seq": -1.0}),
    "FR-3d-ph1−C0-seq": ("探索性（相位）", {"FR-3d-ph1": 1.0, "C0-seq": -1.0}),
    "FR-3d-ph2−C0-seq": ("探索性（相位）", {"FR-3d-ph2": 1.0, "C0-seq": -1.0}),
    "H72−H24": ("主比较", {"H72": 1.0, "H24": -1.0}),
    "H48−H24": ("探索性", {"H48": 1.0, "H24": -1.0}),
    "H24−C0-seq": ("探索性（隔离带）", {"H24": 1.0, "C0-seq": -1.0}),
}
# 登记第 3 节 D 批（条件触发）：仅当主比较 H72 − H24 是稳定改善才补做的两场零重训回放。代码 → (run_id, 冻结预测的来源运行, 日频参照的代码)


CONDITIONAL: dict[str, tuple[str, str, str]] = {"FR-H24-3d": ("p18_fr_h24_3d", "p18_h24", "H24"), "FR-H72-3d": ("p18_fr_h72_3d", "p18_h72", "H72")}


CONDITIONAL_DIFF: frozenset[str] = frozenset({"run.name", "trading.decision_stride_days"})


CONDITIONAL_CONTRASTS: dict[str, tuple[str, dict[str, float]]] = {  # 触发后才进报告
    "H72-3d−H24-3d": ("登记对照（条件触发）", {"FR-H72-3d": 1.0, "FR-H24-3d": -1.0}),
    "H×F": ("登记对照（条件触发 · 交互）", {"FR-H72-3d": 1.0, "FR-H24-3d": -1.0, "H72": -1.0, "H24": 1.0}),  # (H72 − H24)|每 3 日 − (H72 − H24)|日频
}


PHASE_TWINS: dict[str, dict[str, int]] = {"FR-2d": {"FR-2d-ph1": 1}, "FR-3d": {"FR-3d-ph1": 1, "FR-3d-ph2": 2}}  # 主回放汇总里的相位敏感性 ↔ 单独回放的相位场
CONTRAST_LABELS: dict[str, str] = {"interaction": "(M2-seq − M2) − (C0-seq − M0)", "H×F": "（H72 − H24）每 3 日 −（H72 − H24）日频"}  # 表头里的对照全称（不含竖线）


TIER_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}
# 任务书第 1 节的起点（Phase 17 开启缩放后死区的四组回放，旧死区之外的旧规则）：(全期净夏普, 近期净夏普, 年化单边换手, 年化净收益)，跨组中位数


ORIGIN_RUNS: dict[str, str] = {"G2-0": "p17_db_g2_0", "M0": "p17_db_m0", "M2": "p17_db_m2", "C0-seq": "p17_db_c0_seq"}


ORIGIN_TABLE: dict[str, tuple[float, float, float, float]] = {
    "G2-0": (0.973, 1.321, 64.14, 0.1228), "M0": (1.001, 0.471, 114.27, 0.1546), "M2": (1.126, 0.953, 154.49, 0.1747),
    "C0-seq": (1.209, 1.076, 106.87, 0.1903),
}


ORIGIN_SUPPLEMENT: dict[str, float] = {"point": 0.083, "ci_low": -0.466, "ci_high": 0.425, "n_days": 1918}  # 任务书第 1 节：C0-seq − M2 的全期净夏普差与 90% 区间


ORIGIN_TOLERANCE: dict[str, float] = {  # 容差 = 引用值末位的半个单位
    "sharpe": 0.0005, "recent_sharpe": 0.0005, "turnover": 0.005, "ann_return": 0.00005, "point": 0.0005, "ci_low": 0.0005, "ci_high": 0.0005, "n_days": 0.0,
}


RECENT = c9.P14_RECENT  # 近 10 折：2023-12 ~ 2026-05


BOOT: dict[str, Any] = dict(c9.P14_BOOT)  # 10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间


ENTRY_THRESH = 0.0020  # D0 的开仓 / 反手门槛（信号越线率用）


TRAIN_CODES = ("M0", "M2", "C0-seq", *TRAINING)  # 有自己的训练、进「训练安排」一节的场次


def load_p18_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场运行的入库汇总：:func:`src.indep_ai.compare_p9.load_p15_run` 的全部内容，外加阶段十八的登记块（订单复核、训练安排、
    主动调仓日历）、预测复用来源、基准档计数与逐成员的逐折训练登记。"""
    run = c9.load_p15_run(code, run_id, root)
    summary = ec._read_summary(root / c9.AI_DIR / run_id / "summary.json")
    training = {group: summary["runs"][group]["training"] for group in run["seeds"]}
    run.update(
        order_review=summary.get("order_review"), schedule=summary.get("train_schedule"), reused=summary.get("reused_predictions_from"),
        calendar=summary.get("rebalance_calendar"), phase_sensitivity=summary.get("day_phase_sensitivity"), n_params=summary["model"].get("n_params"),
        counts={group: summary["runs"][group]["levels"][run["base_tag"]]["counts"] for group in run["seeds"]},
        fit={group: [row for folds in (part.get("members") or {"": part["folds"]}).values() for row in folds] for group, part in training.items()},
    )
    return run


def _flat(document: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _snapshot_config(root: Path, run_id: str) -> dict[str, Any]:
    return _flat(yaml.safe_load((root / c9.AI_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"])


SCHEDULES: dict[str, tuple[str, int | None, bool]] = {  # 打开了训练安排开关、汇总里带登记块的场次：(样本次序, 主标签跨度, 打乱块序)
    "T256": ("time", None, False), "B-shuffle": ("shuffle", None, True),
    "H24": ("shuffle", 24, False), "H48": ("shuffle", 48, False), "H72": ("shuffle", 72, False),
}  # M2-seq 不设训练开关（与 C0-seq 同一时间块路径，只改隐藏层宽度）：没有登记块，每轮步数取逐折的 cost_aware.n_chunks


CALENDARS: dict[str, tuple[int, int]] = {"FR-2d": (2, 0), "FR-2d-ph1": (2, 1), "FR-3d": (3, 0), "FR-3d-ph1": (3, 1), "FR-3d-ph2": (3, 2)}


def check_p18_runs(models: dict[str, dict[str, Any]], registered: dict[str, Any], root: Path) -> dict[str, Any]:
    """受控实验自洽核对（任何一项对不上直接报错）：场次齐全；窗口 / 折数 / 交易映射 / 集成分组 / 封存声明 / D0 常数逐场一致；
    每一场的配置与登记的底稿只差登记的键，且都打开缩放后死区与订单复核；登记块（订单复核 / 训练安排 / 主动调仓日历 / 复用来源）
    与登记逐项相符。返回 ``{"window", "sealed", "snapshots"}``。"""
    extra = [code for code in CONDITIONAL if code in models]
    if list(models) != [*RUNS, *extra] or extra not in ([], list(CONDITIONAL)):
        raise ValueError(f"实验集合不是登记的 {list(RUNS)}（条件触发的 {list(CONDITIONAL)} 要么都不在、要么都按顺序排在最后），得到 {list(models)}")
    every = [*models.values(), registered]
    windows = {(m["window"]["oos_start"], m["window"]["oos_end"], m["window"]["n_folds"]) for m in every}
    if len(windows) != 1:
        raise ValueError("各场的样本外窗口 / 折数不一致，不能同台对比")
    window = dict(every[0]["window"])
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    base_mapping = models["G2-0"]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("signal_mode"), base_mapping.get("weight_state_mode"),
            base_mapping.get("net_exposure_cap"), base_mapping.get("portfolio_vol_target_ann")) != (24, "cs_demean", "mtm", 0.20, 0.15):
        raise ValueError(f"交易映射不是锁定的 24H 决策 + cs_demean + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    if registered["run_id"] != REGISTERED_RUN or registered["order_review"] is not None:
        raise ValueError(f"正式参照必须是已入库的 {REGISTERED_RUN}（旧死区），得到 {registered['run_id']}")
    snapshots = {code: _snapshot_config(root, model["run_id"]) for code, model in models.items()}
    for model in every:
        run_id = model["run_id"]
        if model["mapping"] != base_mapping:
            raise ValueError(f"{run_id} 的交易映射与 G2-0 不一致：{model['mapping']}")
        if [tuple(group["seeds"]) for group in model["ensemble"]["groups"]] != list(c9.P11_LOCKED_GROUPS):
            raise ValueError(f"{run_id} 的集成分组与锁定的三组不符")
        snapshot = snapshots.get(model["code"]) or _snapshot_config(root, run_id)
        if str(snapshot.get("data.sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(snapshot.get("data.end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{run_id} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if window.get("panel_end") and datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run_id} 的样本外窗口右端 {window['panel_end']} 不在封存起点之前")
        if (snapshot.get("trading.rebalance_deadband"), float(snapshot.get("trading.entry_thresh", 0)), float(snapshot.get("trading.exit_thresh", 0))) != (0.03, 0.002, 0.0004):
            raise ValueError(f"{run_id} 的 D0 状态机常数不是锁定的 0.0020 / 0.0004 / 0.03")
        if snapshot.get("trading.no_reversal"):
            raise ValueError(f"{run_id} 打开了不反手对照：本轮全部在原状态机上")
    for code, model in models.items():
        base_id, allowed = DIFFS.get(code) or (CONDITIONAL[code][1], CONDITIONAL_DIFF)
        source, turned = _snapshot_config(root, base_id), snapshots[code]
        diff = {key for key in set(source) | set(turned) if source.get(key) != turned.get(key)}
        if diff != set(allowed):
            raise ValueError(f"{model['run_id']} 的配置与底稿 {base_id} 的差异不是登记的 {sorted(allowed)}：{sorted(diff)}")
        if turned.get("trading.deadband_post_scale") is not True or turned.get("trading.order_risk_review") is not True:
            raise ValueError(f"{model['run_id']} 没有打开缩放后死区与订单复核（新基线）")
    for code, model in models.items():  # 登记块逐场核对
        block = model["order_review"]
        if block is None or (block.get("net_exposure_cap"), block.get("max_gross_leverage")) != (0.20, 1.0) or set(block["base"]) != set(model["seeds"]):
            raise ValueError(f"{model['run_id']} 没有完整的订单复核登记块")
        if any(int(block["base"][group]["n_eff_breach"]) != int(block["base"][group]["n_infeasible"]) for group in model["seeds"]):
            raise ValueError(f"{model['run_id']} 的订单复核登记里仍有可避免的超限")
        schedule = model["schedule"]
        if code in SCHEDULES or code in CONDITIONAL:
            want = SCHEDULES[code if code in SCHEDULES else CONDITIONAL[code][2]]  # D 批的配置沿用其预测来源运行的训练安排（复用校验要求 model 段一致）
            if schedule is None or (schedule["sample_order"], schedule["label_horizon_hours"], schedule["shuffle_chunks"]) != want:
                raise ValueError(f"{model['run_id']} 的训练安排登记与登记表不符：{schedule}")
            if code in CONDITIONAL:  # 零重训回放：登记块照写，逐折登记是预测来源运行的原样照录——必须与来源运行的登记块完全相同（没有任何新拟合）
                origin = models[CONDITIONAL[code][2]]
                if origin["schedule"] is None or schedule["units"] != origin["schedule"]["units"]:
                    raise ValueError(f"{model['run_id']} 是零重训回放，训练安排登记必须与预测来源 {origin['run_id']} 的登记块完全相同")
            elif any("train_schedule" not in row for rows in model["fit"].values() for row in rows):
                raise ValueError(f"{model['run_id']} 的逐折登记里没有训练安排")
        elif schedule is not None:
            raise ValueError(f"{model['run_id']} 不应登记训练安排")
        calendar = model["calendar"]
        wanted = CALENDARS.get(code) or ((3, 0) if code in CONDITIONAL else None)
        origin = "p16_c0_seq" if code not in CONDITIONAL else CONDITIONAL[code][1]
        if wanted is not None:
            if calendar is None or (calendar.get("stride_days"), calendar.get("day_phase")) != wanted:
                raise ValueError(f"{model['run_id']} 的主动调仓日历登记与登记表不符：{calendar}")
            if not model["reused"] or model["reused"].get("run_id") != origin or model["reused"].get("granularity") != "ensemble_group":
                raise ValueError(f"{model['run_id']} 没有登记复用 {origin} 的组级预测")
        elif calendar is not None:
            raise ValueError(f"{model['run_id']} 不应登记主动调仓日历")
    for main, twins in PHASE_TWINS.items():  # 单独回放的相位场必须与主回放汇总里登记的同相位重放逐组一致（同一引擎、同一输入）
        block = models[main]["phase_sensitivity"] or {}
        for code, phase in twins.items():
            for group in models[main]["seeds"]:
                left = (block.get(group) or {}).get(str(phase))
                if left is None or abs(float(left["metrics"]["sharpe"]) - float(models[code]["seed_levels"][group][ec.BASE_TAG]["sharpe"])) > 1e-9 \
                        or abs(float(left["pnl"]["net"]) - float(models[code]["seed_pnl"][group][ec.BASE_TAG]["net"])) > 1e-12:
                    raise ValueError(f"{models[code]['run_id']} 的 {group} 组与 {models[main]['run_id']} 汇总里登记的相位 {phase} 重放对不上")
    return {"window": window, "sealed": True, "snapshots": {code: {key: value for key, value in item.items() if key.startswith(("trading.", "model.", "folds."))} for code, item in snapshots.items()}}


def _resample_engine(
    models: Mapping[str, Mapping[str, Any]], codes: Sequence[str], start: str | None, boot: Mapping[str, Any],
) -> dict[str, Any]:
    """一组场次在同一起点上的共用重采样引擎：各场各组基准档日收益对齐到共同日期（``start`` 给出时只取该日及之后），只抽一组循环区块，
    每条序列的净夏普与复利净收益各算一遍（同一对照的两个指标、同一场次的多个对照共用，不重复重采样）。"""
    source: dict[str, tuple[list[str], list[float]]] = {}
    spans: dict[str, list[int]] = {}
    for code in codes:
        series = models[code]["series"][c9.BASE_TAG]
        spans[code] = []
        for group in sorted(series):
            dates, values = series[group]
            if start is not None:
                picked = [k for k, day in enumerate(dates) if day >= start]
                dates, values = [dates[k] for k in picked], [values[k] for k in picked]
            spans[code].append(len(source))
            source[f"{code}|{group}"] = (dates, values)
    names = list(source)
    dates, aligned = ec.align_series(source)
    n_boot = int(boot["n_boot"])
    n = aligned[names[0]].size
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = ec._block_index(n, int(boot["block_days"]), n_boot, int(boot["seed"]))
    return {
        "start": start, "dates": dates, "n": n, "names": names, "spans": spans,
        "per_sample": {
            "sharpe": {name: ec._block_sharpes(aligned[name], index, n_boot) for name in names},
            "total_return": {name: ec._block_totals(aligned[name], index) for name in names},
        },
        "point": {
            "sharpe": {name: float(bt.sharpe_of(aligned[name])) for name in names},
            "total_return": {name: ec._daily_total(aligned[name]) for name in names},
        },
    }


def contrast_boot(
    models: Mapping[str, Mapping[str, Any]], weights: Mapping[str, float], *, metric: str, start: str | None = None, boot: Mapping[str, Any] = BOOT,
    cache: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """一个登记对照的配对 Bootstrap：各场各组基准档日收益对齐到共同日期，共用同一组循环区块重采样；统计量 = Σ 系数 × 该场跨组中位数
    （``sharpe`` 逐样本重算净夏普，``total_return`` 取重采样路径的复利净收益），90% 区间取分布的 5% / 95% 分位，点估计是原始序列的对应
    统计量。只有两场、系数 +1 / −1 时与 :func:`src.indep_ai.eval_common._paired_boot` 逐位相同；``cache`` 给出时同一组场次、同一起点的
    重采样只做一次（纯加速，结果逐位不变）。"""
    if metric not in ("sharpe", "total_return"):
        raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    key = (tuple(sorted(weights)), start)
    engine = None if cache is None else cache.get(key)
    if engine is None:
        engine = _resample_engine(models, sorted(weights), start, boot)
        if cache is not None:
            cache[key] = engine
    stat, point, levels = np.zeros(int(boot["n_boot"])), 0.0, {}
    for code, coefficient in weights.items():
        rows = engine["spans"][code]
        stat = stat + coefficient * np.median(np.vstack([engine["per_sample"][metric][engine["names"][k]] for k in rows]), axis=0)
        levels[code] = float(np.median([engine["point"][metric][engine["names"][k]] for k in rows]))
        point += coefficient * levels[code]
    bounds = ec._interval(stat, (1.0 - float(boot["confidence"])) / 2.0)
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "metric": metric, "start": start, "n_days": engine["n"], "block_days": int(boot["block_days"]),
        "n_boot": int(boot["n_boot"]), "seed": int(boot["seed"]), "confidence": float(boot["confidence"]), "n_series": len(engine["names"]),
        "levels": levels, "point": point, "ci_low": low, "ci_high": high,
        "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
    }


def local_facts(root: Path, run_id: str, groups: Sequence[str]) -> dict[str, Any]:
    """一场运行基准档的「防空仓降换手」清单与补充计数（逐集成组 + 跨组中位数）。账本 / 成交明细先由
    :func:`src.indep_ai.compare_p16.useless_facts` 与入库汇总交叉核对（对不上直接报错）；这里另加开仓笔数、按成交前权益折算的年化换手
    （Σ 成交名义 / 成交前一小时末的权益 ÷ 年数；成交名义之和同样与入库汇总核对）与订单复核的动作计数。"""
    facts = cp16.useless_facts(root, {"run_id": run_id, "seeds": list(groups)})
    folder = root / c9.DETAILS_DIR / run_id
    summary = ec._read_summary(root / c9.AI_DIR / run_id / "summary.json")
    extra: dict[str, Any] = {}
    for group in groups:
        ledger = pl.read_csv(folder / f"ledger_base_{group}.csv", try_parse_dates=True)
        fills = pl.read_csv(folder / f"fills_base_{group}.csv", try_parse_dates=True)
        level = summary["runs"][group]["levels"][ec.BASE_TAG]
        stamps, equity = ledger["timestamp"].to_list(), ledger["equity"].to_numpy()
        before = np.concatenate(([1.0], equity[:-1]))  # 成交前权益 = 上一小时末的权益（第一个小时是初始权益）
        hours = np.rint(np.asarray([(stamp - stamps[0]).total_seconds() / 3600.0 for stamp in fills["time"].to_list()])).astype(int)
        notional = np.abs(fills["notional"].to_numpy().astype(float))  # 成交明细的名义带符号（买正卖负）：单边成交名义之和取绝对值
        if hours.size and (hours.min() < 0 or hours.max() >= equity.size):
            raise ValueError(f"{run_id} 的 {group} 组有成交落在账本的小时轴之外")
        traded = float(level["turnover"]["one_way_traded_multiple"])
        if abs(float(notional.sum()) - traded) > 1e-9:
            raise ValueError(f"{run_id} 的 {group} 组成交名义之和 {float(notional.sum())} 与入库汇总的 {traded} 对不上")
        scaled = float((notional / before[hours]).sum()) if hours.size else 0.0
        extra[group] = {
            "n_opens": int((fills["kind"] == bt.OPEN).sum()), "n_fills": int(fills.height), "one_way_scaled_multiple": scaled,
            "turnover_scaled": scaled / (int(level["metrics"]["n_days"]) / 365.0),
            "review": {key: int(level["counts"].get(key, 0)) for key in ("n_review_compressed", "n_review_cut", "n_review_forced")},
        }
    keys = ("n_opens", "n_fills", "one_way_scaled_multiple", "turnover_scaled")
    return {
        **facts, "extra": extra,
        "extra_median": {key: ec._median_of([extra[group][key] for group in groups]) for key in keys},
        "review_median": {key: ec._median_of([extra[group]["review"][key] for group in groups]) for key in ("n_review_compressed", "n_review_cut", "n_review_forced")},
    }


def signal_facts(path: Path, *, entry: float = ENTRY_THRESH) -> dict[str, Any]:
    """一组样本外预测的信号统计（只读 ``predictions_<组>.parquet``，只看 UTC 00 的主决策时点）：跨日稳定度 = 相邻两个决策日共同合约
    预测的秩相关的平均；另报横截面去均值后信号的分位数、越线率（|信号| ≥ 开仓 / 反手门槛的 (时点, 合约) 占比）与开仓门槛上穿次数
    （同一合约在相邻两个决策日之间从线下到线上的次数，只数决策日相邻的行）。"""
    frame = pl.read_parquet(path).filter(pl.col("timestamp").dt.hour() == 0).sort("timestamp", "symbol")
    frame = frame.with_columns((pl.col("y_hat") - pl.col("y_hat").mean().over("timestamp")).alias("signal"))
    wide = frame.pivot(values="y_hat", index="timestamp", on="symbol").drop("timestamp").to_numpy().astype(float)
    rhos: list[float] = []
    for left, right in pairwise(wide):
        mask = np.isfinite(left) & np.isfinite(right)
        if int(mask.sum()) < 5:
            continue
        a, b = left[mask], right[mask]
        if a.std() == 0.0 or b.std() == 0.0:
            continue
        rhos.append(float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]))
    signal = frame["signal"].to_numpy()
    ordered = (  # 开仓门槛上穿：同一合约在相邻两个决策日之间从线下到线上
        frame.select("symbol", "timestamp", "signal").sort("symbol", "timestamp").with_columns(
            (pl.col("signal").abs() >= entry).alias("above"),
            (pl.col("timestamp").diff().over("symbol").dt.total_days() == 1).fill_null(False).alias("adjacent"),
        ).with_columns((pl.col("above") & ~pl.col("above").shift(1, fill_value=False).over("symbol") & pl.col("adjacent")).alias("up"))
    )
    up = int(ordered["up"].sum())
    return {
        "n_days": int(wide.shape[0]), "n_rows": int(signal.size), "day_to_day_rho": float(np.mean(rhos)) if rhos else None, "n_pairs": len(rhos),
        "quantiles": {str(q): float(np.quantile(signal, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "crossing_rate": float((np.abs(signal) >= entry).mean()) if signal.size else None, "mean_abs_signal": float(np.abs(signal).mean()) if signal.size else None,
        "entry_upcrossings": up, "entry_upcrossings_per_100_days": (100.0 * up / signal.size) if signal.size else None,
    }


DELAY_KEYS: tuple[str, ...] = ("delayed_entry", "delayed_exit", "missed", "opposite")


def _episodes(dense: Any, fills: pl.DataFrame) -> list[tuple[str, int, int, int, float]]:
    """(合约, 方向, 入场小时, 离场小时, 建仓权重) 列表；建仓权重 = 建仓那一腿的名义（反手按新旧两腿数量的比例拆分）。"""
    frame = tv.holding_episodes(dense, fills)
    if frame.height == 0:
        return []
    before, after = bt.fill_quantities(fills)
    entry_weight: dict[tuple[str, int], float] = {}
    for k, row in enumerate(fills.iter_rows(named=True)):
        b, a, notional = before[k], after[k], abs(float(row["notional"]))
        if a == 0.0:
            continue
        share = 1.0 if b == 0.0 else abs(a) / (abs(a) + abs(b))  # 反手：新腿按数量比例分这笔成交的名义
        entry_weight[(row["symbol"], dense.hour_index(row["time"]))] = notional * share
    out = []
    for row in frame.iter_rows(named=True):
        entry = dense.hour_index(row["entry_time"])
        out.append((row["symbol"], int(row["direction"]), entry, entry + round(float(row["holding_hours"])),
                    entry_weight.get((row["symbol"], entry), float("nan"))))
    return out


def delay_facts(dense: Any, reference: pl.DataFrame, alternative: pl.DataFrame) -> dict[str, Any]:
    """延迟入场 / 退出的损益估计（只读）：把日频参照与降频路径在同一合约上的持仓段按时间配对。降频路径的同向段入场更晚 → 「延迟入场」，
    损益 = 方向 × 参照段建仓权重 × (较晚入场价 / 参照入场价 − 1)；同向段离场更晚 → 「延迟退出」，损益 = 方向 × 降频段建仓权重 ×
    (较晚离场价 / 参照离场价 − 1)；参照段在降频路径里没有同向段 → 「错过」（参照段自己的价格损益）；降频路径在参照段里是反向段 → 「反向」。
    价格一律取开盘价；不含费用、资金费与段内调仓，是量级估计，不与账目恒等。"""
    index_of = {symbol: j for j, symbol in enumerate(dense.symbols)}

    def price(symbol: str, hour: int) -> float:
        j = index_of.get(symbol)
        if j is None or not 0 <= hour < dense.n_hours:
            return float("nan")
        return float(dense.open[j, hour])

    def side(key: str) -> dict[str, Any]:
        return {"key": key, "n": 0, "pnl": 0.0}

    out = {key: side(key) for key in DELAY_KEYS}
    out["n_reference"], out["n_no_price"] = 0, 0
    other_by_symbol: dict[str, list[tuple[str, int, int, int, float]]] = {}
    for item in _episodes(dense, alternative):
        other_by_symbol.setdefault(item[0], []).append(item)
    for symbol, direction, entry, exit_, weight in _episodes(dense, reference):
        out["n_reference"] += 1
        overlaps = [item for item in other_by_symbol.get(symbol, ()) if item[2] < exit_ and item[3] > entry]
        same = [item for item in overlaps if item[1] == direction]
        entry_price, exit_price = price(symbol, entry), price(symbol, exit_)
        if same:
            other = same[0]
            if other[2] > entry:  # 延迟入场：参照入场价 → 降频入场价这一段没有持有
                later = price(symbol, other[2])
                if math.isfinite(entry_price) and math.isfinite(later) and math.isfinite(weight):
                    out["delayed_entry"]["n"] += 1
                    out["delayed_entry"]["pnl"] += direction * weight * (later / entry_price - 1.0)
                else:
                    out["n_no_price"] += 1
            if other[3] > exit_:  # 延迟退出：参照离场价 → 降频离场价这一段多持有
                later = price(symbol, other[3])
                if math.isfinite(exit_price) and math.isfinite(later) and math.isfinite(other[4]):
                    out["delayed_exit"]["n"] += 1
                    out["delayed_exit"]["pnl"] += direction * other[4] * (later / exit_price - 1.0)
                else:
                    out["n_no_price"] += 1
            continue
        if overlaps:  # 反向：降频路径在参照段里持有相反方向
            other = overlaps[0]
            first, last = price(symbol, max(entry, other[2])), price(symbol, min(exit_, other[3]))
            if math.isfinite(first) and math.isfinite(last) and math.isfinite(weight):
                out["opposite"]["n"] += 1
                out["opposite"]["pnl"] -= direction * weight * (last / first - 1.0)
            else:
                out["n_no_price"] += 1
            continue
        if math.isfinite(entry_price) and math.isfinite(exit_price) and math.isfinite(weight):  # 错过：参照段的价格损益整段没有拿到
            out["missed"]["n"] += 1
            out["missed"]["pnl"] += direction * weight * (exit_price / entry_price - 1.0)
        else:
            out["n_no_price"] += 1
    return out


# --------------------------------------------------------------------------------------
# 判定（纯函数）与报告装配
# --------------------------------------------------------------------------------------


def stable_gain(full: Mapping[str, Any], recent: Mapping[str, Any]) -> dict[str, Any]:
    """登记的「稳定改善」判定：全期净夏普差与累计净收益差的 90% 区间下界都高于 0，且近期两项点估计都没有退步。区间跨 0 记「证据不足」；
    两项全期区间的上界都低于 0 记「稳定退步」（停止条件 3 的口径）。"""
    def low(block: Mapping[str, Any], key: str) -> bool:
        return block[key]["ci_low"] is not None and block[key]["ci_low"] > 0.0

    def high_below_zero(block: Mapping[str, Any], key: str) -> bool:
        return block[key]["ci_high"] is not None and block[key]["ci_high"] < 0.0

    both_low, both_down = all(low(full, key) for key in ("sharpe", "total_return")), all(high_below_zero(full, key) for key in ("sharpe", "total_return"))
    recent_ok = recent["sharpe"]["point"] >= 0.0 and recent["total_return"]["point"] >= 0.0
    if both_low and recent_ok:
        label, code = "稳定改善", "stable"
    elif both_low:
        label, code = "全期区间下界都高于 0，但近期点估计退步——不叫稳定改善", "recent_worse"
    elif both_down:
        label, code = "稳定退步", "regression"
    else:
        label, code = "证据不足（区间跨 0）", "insufficient"
    return {"label": label, "code": code, "stable": code == "stable", "regression": code == "regression"}


def p18_promotion(
    models: Mapping[str, Mapping[str, Any]], recent: Mapping[str, Mapping[str, Any]], correlation: Mapping[str, Any], *, gate_1: str, sealed: bool,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`，未舍入数值），两套参照并列：``vs_registered``（已登记的 G2-0 =
    ``p13a_base``，旧死区）与 ``vs_new_baseline``（修复后同规则的 G2-0 = ``p18_or_g2_0``）。两套判定有分歧时逐项列出来源，不选择性切换参照。
    达标只进入复核名单，继续封存。"""
    thresholds = dict(ec.G2_PROMOTION)

    def core(cand: str, ref: str) -> dict[str, Any]:
        base, levels = c9.p15_levels(models[ref]), c9.p15_levels(models[cand])
        gain = None if levels["sharpe"] is None or base["sharpe"] is None else levels["sharpe"] - base["sharpe"]
        checks = ec.g2_core_checks(
            gain=gain, recent=recent[cand]["sharpe"]["median"], spread=levels["spread"], base_spread=base["spread"], turnover=levels["turnover"],
            rho=correlation["max_abs_median"][cand], correlation_complete=correlation["complete"], gate_1=gate_1, sealed=sealed, thresholds=thresholds,
            recent_label=c9.P15_RECENT_LABEL, overlap_label=c9.P13_RULE_SEGMENT,
        )
        passed = sum(1 for check in checks.values() if check["passed"])
        return {
            "sharpe": levels["sharpe"], "recent_sharpe": recent[cand]["sharpe"]["median"], "spread": levels["spread"], "turnover": levels["turnover"],
            "gain": gain, "checks": checks, "n_core_passed": passed, "passed": passed == len(checks), "failed": [key for key, check in checks.items() if not check["passed"]],
        }

    out: dict[str, Any] = {
        "recent_era": RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": thresholds, "candidates": {}, "divergence": {}, "review_list": {},
    }
    for name, ref in (("vs_registered", REGISTERED), ("vs_new_baseline", "G2-0")):
        base = models[ref]
        out[name] = {"run_id": base["run_id"], **c9.p15_levels(base), "recent_sharpe": recent[ref]["sharpe"]["median"]}
        for cand in CANDIDATES:
            out["candidates"].setdefault(cand, {})[name] = core(cand, ref)
        out["review_list"][name] = [cand for cand in CANDIDATES if out["candidates"][cand][name]["passed"]]
    for cand in CANDIDATES:
        left, right = out["candidates"][cand]["vs_registered"], out["candidates"][cand]["vs_new_baseline"]
        if left["passed"] != right["passed"]:
            out["divergence"][cand] = {
                "vs_registered": left["failed"], "vs_new_baseline": right["failed"],
                "source": "两套参照的 G2-0 净夏普 / 近期净夏普 / 极差不同（旧死区与修复后同规则）",
            }
    return out


def same_risk(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """同风险对照（只依据历史波动；平均总敞口或持仓小时占比相对参照下降 ≥ 5% 时补做）：各集成组在同一批日期上比较参照与候选的
    (a) 原始累计净收益、(b) 候选按「参照年化波动 / 候选年化波动」常数放大后的累计净收益（净夏普不变）、(c) 两条序列各自做因果历史波动
    缩放（与阶段十四的等风险对照同一函数 ``compare_p9._causal_vol_scaled``：20 天回看 / 至少 15 天 / 权重截断 [0.25, 2.0]，目标 15%）后的
    净夏普与累计净收益；各项取跨组中位数。"""
    rows: dict[str, Any] = {}
    for group in candidate["seeds"]:
        table = {day: value for day, value in zip(*reference["series"][c9.BASE_TAG][group], strict=True)}
        pairs = [(table[day], value) for day, value in zip(*candidate["series"][c9.BASE_TAG][group], strict=True) if day in table]
        a, b = (np.asarray([pair[k] for pair in pairs], dtype=float) for k in (0, 1))
        vol_a, vol_b = float(a.std(ddof=1) * math.sqrt(365.0)), float(b.std(ddof=1) * math.sqrt(365.0))
        ratio = vol_a / vol_b if vol_b > 0.0 else 1.0
        ca, cb = c9._causal_vol_scaled(a, 0.15), c9._causal_vol_scaled(b, 0.15)
        rows[group] = {
            "n_days": int(a.size), "vol_reference": vol_a, "vol_candidate": vol_b, "constant_scale": ratio,
            "total_return_reference": ec._daily_total(a), "total_return_candidate": ec._daily_total(b), "scaled_total_return_candidate": ec._daily_total(b * ratio),
            "causal_sharpe_reference": float(bt.sharpe_of(ca)), "causal_sharpe_candidate": float(bt.sharpe_of(cb)),
            "causal_total_return_reference": ec._daily_total(ca), "causal_total_return_candidate": ec._daily_total(cb),
        }

    def median(key: str) -> float | None:
        return ec._median_of([rows[group][key] for group in rows])

    return {"groups": rows, "median": {key: median(key) for key in next(iter(rows.values()))} if rows else {}}


def performance(model: Mapping[str, Any], recent: Mapping[str, Any] | None, facts: Mapping[str, Any] | None) -> dict[str, Any]:
    """一场运行的绩效与防空仓清单（基准档；逐集成组 + 跨组中位数 [min, max]）。"""
    def stats(values: Sequence[Any]) -> dict[str, Any]:
        clean = [None if value is None or not math.isfinite(float(value)) else float(value) for value in values]
        if not clean or any(value is None for value in clean):
            return {"median": None, "min": None, "max": None, "values": clean}
        return {"median": float(np.median(clean)), "min": min(clean), "max": max(clean), "values": clean}

    tag, groups = c9.BASE_TAG, list(model["seeds"])
    net = [model["seed_pnl"][group][tag]["net"] for group in groups]
    fees = [model["seed_pnl"][group][tag]["sum_fees"] for group in groups]
    anti, extra = (facts or {}).get("median") or {}, (facts or {}).get("extra_median") or {}
    review = model["order_review"]["base"]
    return {
        "run_id": model["run_id"], "n_params": model.get("n_params"),
        "sharpe": stats([model["seed_levels"][group][tag]["sharpe"] for group in groups]),
        "recent_sharpe": (recent or {}).get("sharpe"), "recent_total_return": (recent or {}).get("total_return"),
        "ann_return": stats([model["seed_levels"][group][tag]["ann_return"] for group in groups]), "net": stats(net),
        "gross": stats([None if n is None or f is None else n + f for n, f in zip(net, fees, strict=True)]), "fees": stats(fees),
        "funding": stats([model["seed_pnl"][group][tag]["sum_funding"] for group in groups]),
        "max_drawdown": stats([model["seed_levels"][group][tag]["max_drawdown"] for group in groups]),
        "worst_month": stats([model["seed_levels"][group][tag]["worst_month"] for group in groups]),
        "turnover": stats([model["seed_turnover_annual"][group][tag] for group in groups]),
        "turnover_scaled": extra.get("turnover_scaled"), "n_opens": extra.get("n_opens"),
        "rank_ic": ec._median_of([model["seed_rank_ic"][group] for group in groups]),
        "anti_flat": {key: anti.get(key) for key in ("avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "avg_holding_hours", "median_holding_hours",
                                                       "net_per_traded", "flat_days", "n_episodes")},
        "review_counts": dict((facts or {}).get("review_median") or {}),
        "order_review": {
            "n_pre_breach": ec._median_of([review[group]["n_pre_breach"] for group in groups]),
            "n_eff_breach": ec._median_of([review[group]["n_eff_breach"] for group in groups]),
            "max_pre_net": ec._median_of([review[group]["max_pre_net"] for group in groups]),
            "max_eff_net": ec._median_of([review[group]["max_eff_net"] for group in groups]),
        },
    }


def training_facts(model: Mapping[str, Any], signals: Mapping[str, Any] | None) -> dict[str, Any]:
    """一场有训练的运行的训练安排摘要：验证主任务损失（最佳轮）、逐折的最佳轮 / 每轮更新步数 / 累计步数（最佳轮 × 每轮步数）的中位数与范围、
    同口径曲线里拟合段的主任务损失（登记了 training_curves 才有）、H 标签的三段覆盖（打开了跨度才有）。"""
    rows = [row for group in model["seeds"] for row in model["fit"][group]]
    if not rows:
        raise ValueError(f"{model['run_id']} 没有逐折训练登记")

    def updates(row: Mapping[str, Any]) -> int:
        if "train_schedule" in row:
            return int(row["train_schedule"]["updates_per_epoch"])
        if row.get("cost_aware"):
            return int(row["cost_aware"]["n_chunks"])  # 时间块路径：一块一步
        return (int(row["n_fit"]) + 255) // 256  # 标准小批量：256 行一步

    def spread(values: Sequence[float]) -> dict[str, float]:
        return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}

    fit_losses = [row["curve"]["best"]["fit"]["main_loss"] for row in rows if (row.get("curve") or {}).get("best")]
    schedule = model["schedule"]
    coverage = None
    if schedule and schedule["units"]:
        parts = [unit["label_coverage"] for unit in schedule["units"].values() if unit.get("label_coverage")]
        if parts:
            coverage = {part: {"n": int(sum(item[part]["n"] for item in parts)), "n_labeled": int(sum(item[part]["n_labeled"] for item in parts))} for part in ("fit", "val", "test")}
    return {
        "run_id": model["run_id"], "n_params": model.get("n_params"), "n_fits": len(rows), "n_fits_per_group": len(model["fit"][model["seeds"][0]]),
        "val_loss": spread([float(row["val_loss"]) for row in rows if row.get("val_loss") is not None]),
        "fit_loss": spread([float(value) for value in fit_losses]) if fit_losses else None,
        "best_epoch": spread([float(row["best_epoch"]) for row in rows]), "updates_per_epoch": spread([float(updates(row)) for row in rows]),
        "cumulative_steps": spread([float(row["best_epoch"]) * updates(row) for row in rows]),
        "schedule": None if schedule is None else {key: schedule[key] for key in ("sample_order", "label_horizon_hours", "shuffle_chunks", "purge_hours")},
        "label_coverage": coverage, "rank_ic": ec._median_of([model["seed_rank_ic"][group] for group in model["seeds"]]),
        "signal": None if not signals else {key: (signals.get("median") or {}).get(key) for key in SIGNAL_KEYS},
    }


# --------------------------------------------------------------------------------------
# 报告装配
# --------------------------------------------------------------------------------------


SHIFT_KEYS: tuple[str, ...] = ("net", "gross", "fees_before", "fees_after", "fees_relief", "residual")


P2_STATUS: dict[str, str] = {  # 第二批 S0 / S1 / S2 的启动条件（任务书第 5 节）与本轮的状态
    "status": "deferred",
    "reason": "P2 只在 P0、训练编排与长周期主比较完成、且执行规则经研发团队冻结之后启动；本轮执行规则仍是「默认关闭、留研发团队裁定」，"
              "所以 S0 / S1 / S2 继续暂缓（阶段十五-B 第二批的按折完成标记原样保留），不补算、不判定。",
}


SPLIT_KEYS: tuple[str, ...] = ("signal_days", "skipped_days", "diff_signal_days", "diff_skipped_days", "diff_all")


def _pivot_group(block: Mapping[str, Any], key: str, groups: Sequence[str]) -> str:
    """跨组中位数所在的那个集成组（按取值排序后取中间一组；组数为偶数时取靠后的一个）。
    要逐项相加的拆分（损益变化、按日历日类型的日收益差、延迟估计）各项必须取同一组：中位数之间不可加，
    各项分别取中位数时相加的结果不等于合计的中位数。"""
    return sorted(groups, key=lambda group: (float(block[group][key]), group))[len(groups) // 2]


def frequency_facts(
    models: Mapping[str, Mapping[str, Any]], delays: Callable[[str, str], Mapping[str, Any]], pairs: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """降频回放各自对日频参照的事实（``pairs``：降频代码 → 日频参照代码；B 批全部对 C0-seq 新基线，D 批各对自己的日频 H24 / H72）：
    相邻路径的损益分解（净损益变化 = 费前损益变化 + 旧手续费 − 新手续费，逐组核对到 1e-9，对不上直接报错）、按日历日类型精确拆分的
    日收益差（信号日 / 跳过日；逐日 (降频 − 日频) 之和，两部分相加 = 全期差）、延迟入场 / 退出的损益估计（``delays(run_id, 参照 run_id)``
    给出逐组的 :func:`delay_facts` 结果）。要逐项相加的拆分各项取同一个集成组——跨组中位数所在的组（:func:`_pivot_group`），
    逐项相加才等于合计；各项的跨组中位数另存 ``shift_median`` / ``split_median`` / ``delay.median``，逐组数值存 ``groups``）。"""
    tag = c9.BASE_TAG
    out: dict[str, dict[str, Any]] = {}
    for code, reference_code in pairs.items():
        reference, model, groups = models[reference_code], models[code], list(models[code]["seeds"])
        stride, phase = CALENDARS.get(code) or (3, 0)
        shifts = {group: ea.pnl_shift({"pnl": reference["seed_pnl"][group][tag]}, {"pnl": model["seed_pnl"][group][tag]}) for group in groups}
        if any(abs(float(item["residual"])) > 1e-9 for item in shifts.values()):
            raise ValueError(f"{model['run_id']} 的净损益变化不能由「费前损益 + 手续费」解释：{shifts}")
        split: dict[str, Any] = {}
        for group in groups:
            table = {day: value for day, value in zip(*reference["series"][tag][group], strict=True)}
            signal_sum = skipped_sum = 0.0
            n_signal = n_skipped = 0
            for day, value in zip(*model["series"][tag][group], strict=True):
                if day not in table:
                    continue
                if (datetime.strptime(day, "%Y-%m-%d").date() - bt.REBALANCE_ANCHOR).days % stride == phase:
                    signal_sum, n_signal = signal_sum + value - table[day], n_signal + 1
                else:
                    skipped_sum, n_skipped = skipped_sum + value - table[day], n_skipped + 1
            split[group] = {
                "signal_days": n_signal, "skipped_days": n_skipped, "diff_signal_days": signal_sum, "diff_skipped_days": skipped_sum,
                "diff_all": signal_sum + skipped_sum,
            }
        delay = delays(model["run_id"], reference["run_id"])
        if set(delay) != set(groups):
            raise ValueError(f"{model['run_id']} 的延迟入场 / 退出估计没有覆盖全部集成组")

        def med(block: Mapping[str, Any], key: str, groups: Sequence[str] = groups) -> float | None:
            return ec._median_of([block[group][key] for group in groups])

        def pick(block: Mapping[str, Any], group: str, keys: Sequence[str]) -> dict[str, float | int]:
            return {key: int(block[group][key]) if isinstance(block[group][key], int) else float(block[group][key]) for key in keys}

        pivot = _pivot_group(shifts, "net", groups)  # 损益变化与日收益差取同一组：逐项相加等于合计
        legs = {group: {"pnl": sum(float(delay[group][key]["pnl"] or 0.0) for key in DELAY_KEYS)} for group in groups}
        delay_pivot = _pivot_group(legs, "pnl", groups)
        out[code] = {
            "stride": stride, "phase": phase, "run_id": model["run_id"], "reference": reference_code, "reference_run_id": reference["run_id"],
            "shift": pick(shifts, pivot, SHIFT_KEYS), "shift_group": pivot,
            "shift_median": {key: med(shifts, key) for key in SHIFT_KEYS},
            "split": pick(split, pivot, SPLIT_KEYS), "split_group": pivot,
            "split_median": {key: med(split, key) for key in SPLIT_KEYS},
            "delay": {
                "n_reference": sum(int(delay[group]["n_reference"]) for group in groups),
                "n_no_price": sum(int(delay[group]["n_no_price"]) for group in groups),
                "group": delay_pivot,
                **{key: {"n": int(delay[delay_pivot][key]["n"] or 0), "pnl": float(delay[delay_pivot][key]["pnl"] or 0.0)} for key in DELAY_KEYS},
                "median": {key: {"n": float(ec._median_of([delay[group][key]["n"] for group in groups])),
                                 "pnl": float(ec._median_of([delay[group][key]["pnl"] for group in groups]))} for key in DELAY_KEYS},
            },
            "groups": {group: {"shift": pick(shifts, group, SHIFT_KEYS), "split": pick(split, group, SPLIT_KEYS)} for group in groups},
        }
    return out


def make_delay_loader(root: Path, models: Mapping[str, Mapping[str, Any]]) -> Callable[[str, str], dict[str, dict[str, Any]]]:
    """真实的延迟入场 / 退出估计：稠密面板只装一次（全部场次共用同一面板），日频参照与降频路径各读本地基准档成交明细。返回
    ``load(run_id, 参照 run_id)`` → 逐组的 :func:`delay_facts`；参照运行必须在 ``models`` 里（读它的集成组与面板配置）。"""
    holder: list[Any] = []
    references = {model["run_id"]: model for model in models.values()}

    def dense() -> Any:
        if not holder:
            source = next(iter(references.values()))
            snapshot = yaml.safe_load((root / c9.AI_DIR / source["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
            params = ai.load_params(snapshot)
            holder.append(tv.load_dense(params.panel_dir, params.data_start, params.data_end, sealed_from=DEV_SEALED_FROM))
        return holder[0]

    def read(run_id: str, group: str) -> pl.DataFrame:
        return pl.read_csv(root / c9.DETAILS_DIR / run_id / f"fills_base_{group}.csv", try_parse_dates=True)

    def load(run_id: str, reference_run_id: str) -> dict[str, dict[str, Any]]:
        if reference_run_id not in references:
            raise ValueError(f"延迟估计的日频参照 {reference_run_id} 不在本次对比的场次里")
        reference = references[reference_run_id]
        return {group: delay_facts(dense(), read(reference_run_id, group), read(run_id, group)) for group in reference["seeds"]}

    return load


SIGNAL_KEYS: tuple[str, ...] = (  # 信号统计里跨组取中位数的键
    "day_to_day_rho", "crossing_rate", "mean_abs_signal", "n_days", "n_rows", "n_pairs", "entry_upcrossings", "entry_upcrossings_per_100_days",
)


def signal_groups(folder: Path, run_id: str, groups: Sequence[str]) -> dict[str, Any]:
    """一场运行各集成组的信号统计与跨组中位数（分位数逐位取中位数）。"""
    parts = {group: signal_facts(Path(folder) / c9.DETAILS_DIR / run_id / f"predictions_{group}.parquet") for group in groups}
    quantiles = tuple(parts[groups[0]]["quantiles"])
    return {
        "groups": parts, "median": {key: ec._median_of([parts[group][key] for group in groups]) for key in SIGNAL_KEYS},
        "quantiles": {key: ec._median_of([parts[group]["quantiles"][key] for group in groups]) for key in quantiles},
    }


RISK_REFERENCE: dict[str, str] = {  # 同风险对照的参照（平均总敞口或持仓小时占比相对它下降 ≥ 5% 时补做）
    "M2-seq": "C0-seq", "T256": "M0", "B-shuffle": "C0-seq", "FR-2d": "C0-seq", "FR-3d": "C0-seq", "H24": "C0-seq", "H48": "H24", "H72": "H24",
}


def build_p18_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    facts: Callable[[Path, str, Sequence[str]], dict[str, Any]] | None = None, signals: Callable[[Path, str, Sequence[str]], dict[str, Any]] | None = None,
    delays: Callable[[str, str], Mapping[str, Any]] | None = None, equivalence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段十八 P1 的实验报告，返回 ``{"markdown", "data"}``。数据来源：十五场新基线运行与正式参照 ``p13a_base`` 的入库汇总；
    本地基准档账本 / 成交明细 / 组级预测（防空仓清单、开仓笔数、信号统计、延迟入场 / 退出估计）；与 ``T3_ASVOL`` 的日收益相关性。
    ``facts`` / ``signals`` / ``delays`` 缺省是真实读取（测试可以注入）；``equivalence`` 缺省读已落盘的批量与更新频率等价性诊断 JSON。
    登记的 D 批（H24 / H72 冻结预测的 3 日回放）只在主比较 H72 − H24 是稳定改善时纳入：触发了却没跑齐即报错，没触发却有入库汇总也报错。
    不重跑训练、不调参、不改任何阈值；任何一场没有入库汇总即报错（不补算、不猜）。"""
    if gate_1 not in c9.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {c9.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    missing = [run_id for run_id in (*RUNS.values(), REGISTERED_RUN) if not (root / c9.AI_DIR / run_id / "summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"缺少已入库汇总：{', '.join(missing)}（登记的场次必须齐全，不补算、不猜）")
    models = {code: load_p18_run(code, run_id, root) for code, run_id in RUNS.items()}
    registered = load_p18_run(REGISTERED, REGISTERED_RUN, root)
    checked = check_p18_runs(models, registered, root)
    facts_of = facts or (lambda folder, run_id, groups: local_facts(folder, run_id, groups))
    signals_of = signals or (lambda folder, run_id, groups: signal_groups(folder, run_id, groups))
    era = c9.P13_ERAS[2]
    if era[0] != RECENT:
        raise ValueError("近期子时代的登记变了")
    recent = {code: c9.p13_slices(model, (era,))[RECENT] for code, model in models.items()}
    recent[REGISTERED] = c9.p13_slices(registered, (era,))[RECENT]
    t3, t3_evidence = c9.rule_reference(root)  # 来源越过封存起点 / 无法核验：不读，T3 相关性缺证（t3 为 None）
    rules: dict[str, Any] = {
        c9.P13_RULE_SEGMENT: None if t3 is None or t3["daily"] is None else {
            "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
        },
    }
    correlation = c9.p13_correlation(models, rules)
    if t3_evidence["status"] != "ok":
        correlation["evidence"] = t3_evidence  # 阶段二十二-FIX P0-2：缺证如实标注，第 ⑤ 项（相关性）暂停判定、不记通过
    promotion = p18_promotion({**models, REGISTERED: registered}, recent, correlation, gate_1=gate_1, sealed=checked["sealed"])
    engines: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] = {}

    def boot_block(name: str, kind: str, weights: Mapping[str, float]) -> None:
        boot[name] = {
            "kind": kind, "weights": dict(weights),
            **{window: {metric: contrast_boot(models, weights, metric=metric, start=start, boot=BOOT, cache=engines) for metric in ("sharpe", "total_return")}
               for window, start in (("full", None), ("recent", era[1]))},
        }
        boot[name]["stable"] = stable_gain(boot[name]["full"], boot[name]["recent"])

    boot: dict[str, Any] = {}
    for name, (kind, weights) in CONTRASTS.items():
        boot_block(name, kind, weights)
    landed = [code for code, (run_id, _, _) in CONDITIONAL.items() if (root / c9.AI_DIR / run_id / "summary.json").exists()]
    triggered = bool(boot["H72−H24"]["stable"]["stable"])
    if triggered and landed != list(CONDITIONAL):
        raise FileNotFoundError(f"H72 − H24 是稳定改善，登记的 D 批必须齐全，缺少：{[CONDITIONAL[code][0] for code in CONDITIONAL if code not in landed]}")
    if not triggered and landed:
        raise ValueError(f"H72 − H24 不是稳定改善，登记的 D 批不该做，却发现入库汇总：{[CONDITIONAL[code][0] for code in landed]}")
    conditional: dict[str, Any] = {
        "status": "landed" if triggered else "not_triggered", "runs": {code: CONDITIONAL[code][0] for code in CONDITIONAL} if triggered else {},
    }
    pairs = {code: "C0-seq" for code in FREQUENCY}
    if triggered:
        models.update({code: load_p18_run(code, run_id, root) for code, (run_id, _, _) in CONDITIONAL.items()})
        checked = check_p18_runs(models, registered, root)
        recent.update({code: c9.p13_slices(models[code], (era,))[RECENT] for code in CONDITIONAL})
        for name, (kind, weights) in CONDITIONAL_CONTRASTS.items():
            boot_block(name, kind, weights)
        pairs.update({code: reference for code, (_, _, reference) in CONDITIONAL.items()})
    fact_data = {code: facts_of(root, model["run_id"], model["seeds"]) for code, model in models.items()}
    signal_data = {code: signals_of(root, RUNS[code], models[code]["seeds"]) for code in TRAIN_CODES}
    perf = {code: performance(models[code], recent[code], fact_data[code]) for code in models}
    training = {code: training_facts(models[code], signal_data[code]) for code in TRAIN_CODES}
    frequency = frequency_facts(models, delays if delays is not None else make_delay_loader(root, models), pairs)
    risk: dict[str, Any] = {}
    conditional_risk = {code: reference for code, (_, _, reference) in CONDITIONAL.items()} if triggered else {}
    for code, ref in {**RISK_REFERENCE, **conditional_risk}.items():
        verdict = cp16.p16_exposure_verdict(fact_data[code]["median"], fact_data[ref]["median"])
        risk[code] = {
            "reference": ref, "verdict": verdict,
            "equal_risk": same_risk(models[ref], models[code]) if verdict["lower_exposure"] else None,
        }
    robust = {code: robustness_facts(models[code]) for code in models}
    origin = origin_check(root)
    if equivalence is None and (root / OUT_DIR / "batch_equivalence.json").exists():
        equivalence = json.loads((root / OUT_DIR / "batch_equivalence.json").read_text(encoding="utf-8"))
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "stage": STAGE,
        "runs": {code: model["run_id"] for code, model in models.items()},
        "registered": {"code": REGISTERED, "run_id": REGISTERED_RUN}, "conditional": conditional,
        "window": checked["window"], "sealed": checked["sealed"], "recent": RECENT, "boot": BOOT,
        "contrasts": {name: {"kind": kind, "weights": weights} for name, (kind, weights) in {**CONTRASTS, **(CONDITIONAL_CONTRASTS if triggered else {})}.items()},
        "performance": perf, "facts": {code: {"median": item["median"], "extra_median": item["extra_median"], "review_median": item["review_median"]} for code, item in fact_data.items()},
        "training": training, "signals": {code: {"median": item["median"], "quantiles": item["quantiles"]} for code, item in signal_data.items()},
        "bootstrap": boot, "frequency": frequency, "promotion": promotion, "robustness": robust, "origin": origin,
        "correlation": {"complete": correlation["complete"], "max_abs_median": dict(correlation["max_abs_median"]),
                       **({"evidence": t3_evidence} if t3_evidence["status"] != "ok" else {})},
        "risk": risk, "equivalence": None if equivalence is None else dict(equivalence), "p2": dict(P2_STATUS),
        "rules": {c9.P13_RULE_ANCHOR: None if t3 is None else {key: value for key, value in t3.items() if key != "daily"}},
        "snapshots": checked["snapshots"],
        "caveats": list(P18_CAVEATS),
    }
    data["answers"] = p18_answers(data)  # 首页四问与下一步裁决（纯函数，文字只做插值）
    return {"markdown": render_p18_markdown(data), "data": data}


def robustness_facts(model: Mapping[str, Any]) -> dict[str, Any]:
    """一场运行在主回测之外的只读复核（登记第 4 节「防空仓降换手」的复核清单）：五档成本（含原 Maker 档）的净夏普 / 年化单边换手 /
    累计净收益、6 个日内相位的净夏普、三段时代与三大崩盘切片的累计净收益 / 净夏普 / 日线最大回撤。每格是三个集成组的中位数 [min, max]。"""

    def stats(values: Sequence[Any]) -> dict[str, Any]:
        clean = [None if value is None or not math.isfinite(float(value)) else float(value) for value in values]
        if not clean or any(value is None for value in clean):
            return {"median": None, "min": None, "max": None}
        return {"median": float(np.median(clean)), "min": min(clean), "max": max(clean)}

    groups, tiers = list(model["seeds"]), list(model["series"])
    if tiers != list(TIER_LABELS):
        raise ValueError(f"{model['run_id']} 的成本档不是登记的五档：{tiers}")
    cost = {
        tier: {
            "sharpe": stats([model["seed_levels"][group][tier]["sharpe"] for group in groups]),
            "turnover": ec._median_of([model["seed_turnover_annual"][group][tier] for group in groups]),
            "net": stats([model["seed_pnl"][group][tier]["net"] for group in groups]),
        }
        for tier in tiers
    }
    phases = {
        hour: {key: (model["phases"][hour]["metrics"].get("sharpe") or {}).get(key) for key in ("median", "min", "max")} for hour in model["phases"]
    }
    known = [block["median"] for block in phases.values() if block["median"] is not None]
    keys = ("total_return", "sharpe", "max_drawdown", "n_days")
    return {
        "cost": cost, "phases": phases, "phase_range": (max(known) - min(known)) if known else None, "phase_min": min(known) if known else None,
        "eras": {name: {key: block[key] for key in keys} for name, block in c9.p13_slices(model, c9.P13_ERAS).items()},
        "crashes": {name: {key: block[key] for key in keys} for name, block in c9.p13_slices(model, c9.P13_CRASHES).items()},
    }


def origin_check(root: Path) -> dict[str, Any]:
    """任务书第 1 节的起点与方法核对（只读）：用已入库的 Phase 17 四场缩放后死区回放（旧规则，仅作起点）重算表里的四个数与
    C0-seq − M2 的配对检验，与任务书引用值逐项比较（容差 = 引用值末位的半个单位）。缺本地逐日明细（克隆仓库）时如实记「无法核对」，不猜。
    只说明本模块的读数与配对统计和任务书同口径，不进入任何判定。"""
    missing = [run_id for run_id in ORIGIN_RUNS.values() if not (root / c9.DETAILS_DIR / run_id).exists()]
    if missing:
        return {"available": False, "reason": f"缺本地逐日明细：{'、'.join(missing)}", "rows": {}, "supplement": None, "all_match": None}
    models = {code: c9.load_p15_run(code, run_id, root) for code, run_id in ORIGIN_RUNS.items()}
    rows = {}
    for code, model in models.items():
        levels = c9.p15_levels(model)
        measured = {
            "sharpe": levels["sharpe"], "recent_sharpe": c9.p13_slices(model, (c9.P13_ERAS[2],))[RECENT]["sharpe"]["median"],
            "turnover": levels["turnover"],
            "ann_return": ec._median_of([model["seed_levels"][group][c9.BASE_TAG]["ann_return"] for group in model["seeds"]]),
        }
        quoted = dict(zip(("sharpe", "recent_sharpe", "turnover", "ann_return"), ORIGIN_TABLE[code], strict=True))
        rows[code] = {
            "run_id": ORIGIN_RUNS[code],
            **{key: {"measured": value, "quoted": quoted[key], "tolerance": ORIGIN_TOLERANCE[key], "match": abs(float(value) - quoted[key]) <= ORIGIN_TOLERANCE[key]}
               for key, value in measured.items()},
        }
    boot = ec._paired_boot(models["C0-seq"]["series"][c9.BASE_TAG], models["M2"]["series"][c9.BASE_TAG], metric="sharpe", **BOOT)
    measured = {"point": boot["point"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "n_days": boot["n_days"]}
    supplement = {
        key: {"measured": value, "quoted": ORIGIN_SUPPLEMENT[key], "tolerance": ORIGIN_TOLERANCE[key],
              "match": value is not None and abs(float(value) - ORIGIN_SUPPLEMENT[key]) <= ORIGIN_TOLERANCE[key]}
        for key, value in measured.items()
    }
    cells = [item for row in rows.values() for item in row.values() if isinstance(item, dict)] + list(supplement.values())
    return {"available": True, "reason": "", "rows": rows, "supplement": supplement, "all_match": all(item["match"] for item in cells)}


P18_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    ("① 全部场次都在阶段十八 P0 的新基线上（D0 规则 + 缩放后死区 + 订单复核，两个开关在配置里显式打开）；`p18_or_*` 四场是零重训的预测复用回放"
    "（复用已入库的组级预测，每场只回放一次），新训练与降频回放都只和修复后的同规则参照比较。Phase 17 的 106.87× 与 1.209 只作起点，不进任何判定。"),
    ("② 「稳定改善」是研究假设的口径（登记第 4 节）：全期净夏普差与累计净收益差的 90% 区间下界都高于 0，且近期（2023-12 ~ 2026-05）两项点估计都没有退步；"
    "区间跨 0 记「证据不足」，两项全期区间的上界都低于 0 记「稳定退步」。配对统计是循环区块 10 天 × 10,000 次 × 种子 20261215，同一次抽样所有场次与集成组"
    "共享日期，先各组重算指标再取组中位数之差；交互效应 (M2-seq − M2) − (C0-seq − M0) 在同一次抽样上计算。"),
    ("③ 换手：原口径 = 账本成交名义之和（单边，含缺线强平）÷ 初始权益再年化（12 × 月度单边换手），判定用原口径；另报按成交前权益折算的换手"
    "（Σ 成交名义 / 成交前一小时末的权益 ÷ 年数），避免净值增长造成误判。`净损益变化 = 费前损益变化 + 旧手续费 − 新手续费` 按定义恒等"
    "（费前损益 = 净损益 + 手续费），报告里逐组核对的只是浮点残差（≤ 1e-9）；独立核对在账本对账——每场每个集成组的最终权益 / 手续费 / 资金费 / "
    "成交名义 / 成交笔数都先与入库汇总对上，对不上直接报错。"),
    ("④ 延迟入场 / 退出的损益是估计值：把日频参照与降频路径在同一合约上的持仓段按时间配对，只看开盘价、按参照段的建仓权重折算，不含费用、资金费与段内调仓，"
    "不与账目恒等；按日历日类型（信号日 / 跳过日）拆分的日收益差是精确的（两部分相加 = 全期日收益差之和，不是复利净收益差）。"),
    ("⑤ 信号统计只看 UTC 00 的主决策时点：跨日稳定度 = 相邻两个决策日共同合约预测的秩相关的平均（一组内再对全部相邻日取平均，三组取中位数）；"
    "越线率 = 横截面去均值后的信号绝对值 ≥ 开仓 / 反手门槛 0.0020 的 (时点, 合约) 占比；H 小时标签按登记乘 24 / H，与 24H 预测同在日均尺度上比较。"
    "「开仓门槛穿越次数」在这里报两列：信号统计里的开仓门槛上穿次数（同一合约在相邻两个决策日之间从线下到线上，每百币日）与基准档的开仓成交笔数。"),
    ("⑥ G2 六项核心门槛用未舍入数值、两套参照并列（`vs_registered` = 已登记的 G2-0 = `p13a_base`，旧死区；`vs_new_baseline` = 修复后同规则的 G2-0 = "
    "`p18_or_g2_0`）；两套判定有分歧时列出来源，不选择性切换参照。平均总敞口或持仓小时占比相对参照下降 ≥ 5% 的候选补做同风险对照（只依据历史波动）。"
    "全部通过只进入复核，继续封存；封存盲测集（2026-06-01 起）一个字节都没有读。"),
    ("⑦ 模型对比里的「近 10 折」= 2023-12 ~ 2026-05（开发验证窗的后 10 个折）；开发验证窗按 AGENTS.md 第 6 节属于开发与内部验证池，这里的任何结论都只是"
    "开发期对照，不是未见样本外的证据。"),
    ("⑧ 登记第 3 节 D 批（H72 / H24 冻结预测的 3 日主动调仓）只在主比较 H72 − H24 是稳定改善时才做：触发了却没跑齐、或没触发却有入库汇总，本报告都直接报错；"
    "没有触发时第 4.1 节只写一行结论，不补算、不判定。"),
    ("⑨ 稳健性复核（五档成本 + Maker、6 相位、三段时代、三大崩盘切片）只描述，不进任何判定；单独回放的相位场与主回放汇总里登记的同相位重放逐组核对"
    "（净夏普 1e-9、净损益 1e-12），对不上直接报错。"),
    ("⑩ 第 7 节的起点核对只说明本模块的读数与配对统计和任务书第 1 节同口径（容差 = 引用值末位的半个单位）；Phase 17 的旧规则回放只作起点，不进任何判定。"),
)


def _finite(value: Any) -> Any:
    """非有限值（nan / inf）按缺失处理：表格与文字里不出现 nan（例如切片内日收益零波动时的夏普）。"""
    if value is None or isinstance(value, (str, bool, Mapping)):
        return value
    return value if math.isfinite(float(value)) else None


def _signed(value: Any, digits: int = 3) -> str:
    value = _finite(value)
    return "-" if value is None else f"{float(value):+.{digits}f}"


def _plain(value: Any, digits: int = 3) -> str:
    value = _finite(value)
    return "-" if value is None else f"{float(value):.{digits}f}"


def _ci(block: Mapping[str, Any], digits: int = 3) -> str:
    low, high = _finite(block["ci_low"]), _finite(block["ci_high"])
    if low is None or high is None:
        return f"{_signed(block['point'], digits)}（区间不可估）"
    return (
        f"{_signed(block['point'], digits)}，90% 区间 [{float(low):+.{digits}f}, {float(high):+.{digits}f}]"
        f"{'，不含 0' if block['excludes_zero'] else '，含 0'}"
    )


def p18_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问与下一步裁决（纯函数；文字里的数全部来自 ``data``，不手打、不加粗）。"""
    boot, perf, promotion, frequency, training = data["bootstrap"], data["performance"], data["promotion"], data["frequency"], data["training"]

    def diff(name: str, window: str, metric: str, digits: int = 3) -> str:
        return _ci(boot[name][window][metric], digits)

    def label(name: str) -> str:
        return boot[name]["stable"]["label"]

    def turn(code: str) -> str:
        return _one(perf[code]["turnover"]["median"], lambda v: f"{v:.1f}×")

    def pair(left: Any, right: Any, render: Callable[[Any], str]) -> str:
        return f"{_one(left, render)} 对 {_one(right, render)}"

    def up(side: Mapping[str, Any]) -> str:  # 开仓门槛穿越次数：次数与每百币日频率都给
        return f"{_one(side.get('entry_upcrossings'), lambda v: f'{int(v):,}')} 次（每百币日 {_one(side.get('entry_upcrossings_per_100_days'), lambda v: f'{v:.2f}')}）"

    def retention(left: str, right: str) -> str:  # 任务书第 3 节的保留条件：七项同时检查
        a, b = training[left], training[right]
        sa, sb = a["signal"] or {}, b["signal"] or {}
        return (
            f"保留条件七项（{left} 对 {right}）：验证主任务损失 {pair(a['val_loss']['median'], b['val_loss']['median'], lambda v: f'{v:.4f}')}；拟合段损失（最佳轮）"
            f"{pair((a['fit_loss'] or {}).get('median'), (b['fit_loss'] or {}).get('median'), lambda v: f'{v:.4f}')}；RankIC {pair(a['rank_ic'], b['rank_ic'], lambda v: f'{v:.4f}')}；"
            f"信号跨日稳定度 {pair(sa.get('day_to_day_rho'), sb.get('day_to_day_rho'), lambda v: f'{v:.3f}')}；开仓门槛上穿 "
            f"{up(sa)} 对 {up(sb)}；净收益 "
            f"{pair(perf[left]['net']['median'], perf[right]['net']['median'], lambda v: f'{v:.4f}')}；净夏普 "
            f"{pair(perf[left]['sharpe']['median'], perf[right]['sharpe']['median'], lambda v: f'{v:.3f}')}；换手 {turn(left)} 对 {turn(right)}。"
        )

    answers: dict[str, str] = {}
    main = boot["M2-seq−C0-seq"]
    answers["schedule"] = (
        f"主比较 M2-seq − C0-seq（同一新基线、同一批种子）：全期净夏普差 {diff('M2-seq−C0-seq', 'full', 'sharpe')}；累计净收益差 "
        f"{diff('M2-seq−C0-seq', 'full', 'total_return', 4)}；近 10 折净夏普差 {diff('M2-seq−C0-seq', 'recent', 'sharpe')}；累计净收益差 "
        f"{diff('M2-seq−C0-seq', 'recent', 'total_return', 4)}——登记口径下「{label('M2-seq−C0-seq')}」。"
        + ("按停止条件 2，后续训练安排保留开销较低的 C0-seq（20 日时间块、按时间顺序逐块一步），M2-seq 不提名。"
           if not main["stable"]["stable"] else "M2-seq 在登记口径下是稳定改善，进入复核名单。")
        + retention("M2-seq", "C0-seq") + retention("T256", "M0") + retention("B-shuffle", "C0-seq")
        + f"探索性：T256 − M0 全期净夏普差 {diff('T256−M0', 'full', 'sharpe')}（{label('T256−M0')}）；B-shuffle − C0-seq 全期净夏普差 "
        f"{diff('B-shuffle−C0-seq', 'full', 'sharpe')}（{label('B-shuffle−C0-seq')}）。"
        + (
            f"批量与更新频率诊断：整块一步与按时间顺序的 256 行累计梯度一步在浮点容差内一致（float32 梯度相对误差 "
            f"{float(data['equivalence']['float32']['grads']['norm_rel']):.1e}），C0-seq 与标准小批量训练的差别只在每轮更新次数（逐折中位数：C0-seq 每轮 "
            f"{training['C0-seq']['updates_per_epoch']['median']:g} 次，M0 每轮 {training['M0']['updates_per_epoch']['median']:g} 次）；T256 对 C0-seq 只能说明批量与更新频率的联合影响。"
            if data["equivalence"] and data["equivalence"].get("passed") else "批量与更新频率诊断的报告没有落盘或自检未过，这一问不引用它。"
        )
    )
    answers["capacity"] = (
        f"扩容的增量就是同一个主比较：M2-seq 对 C0-seq 的全期净夏普差 {diff('M2-seq−C0-seq', 'full', 'sharpe')}；交互效应 (M2-seq − M2) − (C0-seq − M0)：全期净夏普差 "
        f"{diff('interaction', 'full', 'sharpe')}；累计净收益差 {diff('interaction', 'full', 'total_return', 4)}（{label('interaction')}）。原训练方式下宽网络对"
        f"小网络的差距 M2 − M0 = {perf['M2']['sharpe']['median'] - perf['M0']['sharpe']['median']:+.3f}（跨组中位数之差，新基线）。"
        + ("没有证据表明宽网络从分块训练里得到更多收益。" if not boot["interaction"]["stable"]["stable"] else "宽网络从分块训练里得到的增量在登记口径下是稳定改善。")
    )

    def freq(code: str, name: str) -> str:
        item, delay = frequency[code], frequency[code]["delay"]
        shift, split = item["shift"], item["split"]
        legs = "、".join(
            f"{text} {_signed(delay[key]['pnl'], 4)}（{int(delay[key]['n'] or 0)} 段）"
            for key, text in (("delayed_entry", "延迟入场"), ("delayed_exit", "延迟退出"), ("missed", "错过"), ("opposite", "反向"))
        )
        return (
            f"每 {item['stride']} 日（相位 {item['phase']}）：年化单边换手 {turn(item['reference'])} → {turn(code)}，净损益变化 {_signed(shift['net'], 4)}"
            f"（费前 {_signed(shift['gross'], 4)}；手续费 {shift['fees_before']:.4f} → {shift['fees_after']:.4f}，少付 {_signed(shift['fees_relief'], 4)}；取净损益变化为跨组中位数的集成组 {item['shift_group']}）；"
            f"全期净夏普差 {diff(name, 'full', 'sharpe')}；近 10 折净夏普差 {diff(name, 'recent', 'sharpe')}（{label(name)}）；日收益差（降频 − 日频）合计 "
            f"{_signed(split['diff_all'], 4)}，其中跳过日 {_signed(split['diff_skipped_days'], 4)}（{int(split['skipped_days'])} 天）、信号日 "
            f"{_signed(split['diff_signal_days'], 4)}（{int(split['signal_days'])} 天）；延迟估计：{legs}"
        )

    answers["frequency"] = (
        "冻结 C0-seq 的 24H 预测、只换主动调仓日历（跳过日仍执行退池、账户级约束、顺延挂单、资金费与缺线保护）："
        + "；".join(freq(code, f"{code}−C0-seq") for code in ("FR-2d", "FR-3d")) + "。其余相位（探索性）："
        + "、".join(f"{code} 全期净夏普差 {diff(f'{code}−C0-seq', 'full', 'sharpe')}" for code in ("FR-2d-ph1", "FR-3d-ph1", "FR-3d-ph2")) + "。"
    )
    answers["horizon"] = (
        f"C0-seq 骨架、三组统一 76H 隔离，日均尺度 = 标签 × 24 / H：主比较 H72 − H24 全期净夏普差 {diff('H72−H24', 'full', 'sharpe')}；累计净收益差 "
        f"{diff('H72−H24', 'full', 'total_return', 4)}；近 10 折净夏普差 {diff('H72−H24', 'recent', 'sharpe')}（{label('H72−H24')}）；探索性 H48 − H24 全期净夏普差 "
        f"{diff('H48−H24', 'full', 'sharpe')}（{label('H48−H24')}）；只差隔离带的 H24 − C0-seq 全期净夏普差 {diff('H24−C0-seq', 'full', 'sharpe')}；累计净收益差 "
        f"{diff('H24−C0-seq', 'full', 'total_return', 4)}（{label('H24−C0-seq')}）。年化单边换手 C0-seq {turn('C0-seq')}、H24 {turn('H24')}、H48 {turn('H48')}、H72 {turn('H72')}。"
    )

    answers["horizon"] += (  # 登记的 D 批：只在主比较 H72 − H24 是稳定改善时才做
        f"条件触发的 D 批（H72 − H24 是稳定改善；冻结预测、每 3 日主动调仓）：换手 H72 {turn('FR-H72-3d')}、H24 {turn('FR-H24-3d')}；每 3 日执行下的主比较 "
        f"H72 − H24 全期净夏普差 {diff('H72-3d−H24-3d', 'full', 'sharpe')}（{label('H72-3d−H24-3d')}）；交互（3 日下的跨度差 − 日频下的跨度差）全期净夏普差 "
        f"{diff('H×F', 'full', 'sharpe')}、累计净收益差 {diff('H×F', 'full', 'total_return', 4)}（{label('H×F')}）。"
        if data["conditional"]["status"] == "landed" else "条件触发的 D 批（H72 / H24 × 日频 / 3 日）不触发：H72 − H24 不是稳定改善，按登记不补做、不补算。"
    )

    def gates(name: str) -> str:
        passed = promotion["review_list"][name]
        return (f"通过的是 {'、'.join(passed)}" if passed else "没有候选通过") + f"（{len(CANDIDATES)} 个候选里 {len(passed)} 个）"

    answers["gates"] = (
        f"G2 六项核心门槛（未舍入数值）：相对登记的正式参照 G2-0（`p13a_base`，旧死区）{gates('vs_registered')}；相对修复后同规则的 G2-0（`p18_or_g2_0`）"
        f"{gates('vs_new_baseline')}。逐候选通过项数（对正式参照 / 对新基线）："
        + "、".join(
            f"{code} {promotion['candidates'][code]['vs_registered']['n_core_passed']}/6 对 {promotion['candidates'][code]['vs_new_baseline']['n_core_passed']}/6"
            for code in CANDIDATES
        )
        + ("" if not promotion["divergence"] else "。两套参照的判定有分歧的候选：" + "、".join(
            f"{code}（对正式参照未过 {len(item['vs_registered'])} 项、对新基线未过 {len(item['vs_new_baseline'])} 项；{item['source']}）"
            for code, item in promotion["divergence"].items()
        ))
        + "。全部通过只进入复核，继续封存。"
    )
    answers["ruling"] = next_step_ruling(data)
    answers["p2"] = f"P2（原始 5 分钟序列 S0 / S1 / S2）：{data['p2']['status']}——{data['p2']['reason']}"
    return answers


def next_step_ruling(data: Mapping[str, Any]) -> str:
    """下一步裁决（继续 / 暂缓 / 停止）的依据：全部由登记的停止条件、六项核对与条件触发的交互对照推出（纯函数）。"""
    boot, promotion, conditional = data["bootstrap"], data["promotion"], data["conditional"]
    formal, fresh = promotion["review_list"]["vs_registered"], promotion["review_list"]["vs_new_baseline"]
    review = [code for code in CANDIDATES if code in formal or code in fresh]
    parts = [
        "继续：对新基线参照（修复后同规则的 G2-0）通过六项核心门槛、进入复核名单：" + ("、".join(fresh) or "没有候选")
        + "；对正式参照（已登记的 G2-0）通过：" + ("、".join(formal) or "没有候选")
        + "（只复核，继续封存；解封须主研与用户书面冻结之后一次性单程跑完）。" if review
        else "没有候选通过六项核心门槛（两套参照下都没有），本轮不提名、不换现役冠军。"
    ]
    gates = promotion["candidates"]
    only_turnover = [code for code in CANDIDATES if "turnover" in gates[code]["vs_new_baseline"]["failed"] and not set(gates[code]["vs_new_baseline"]["failed"]) - {"turnover"}]
    if only_turnover:
        parts.append(
            f"对新基线参照仍只有换手未达标的候选：{'、'.join(only_turnover)}——按任务书，下一步优先根据修复后的账本区分短持仓开平、反手和必要减仓"
            "（工程报告 exposure_audit.md 第 5 节给出新基线的精确费用归因）。"
        )
    else:  # 没有只差换手的候选：登记第 5 节第 4 条不触发，如实写明，不留给读者去猜
        parts.append("没有「对新基线只差换手」的候选，登记第 5 节第 4 条（按修复后账本区分短持仓开平、反手和必要减仓）不触发；新基线的精确费用归因已在工程报告 exposure_audit.md 第 5 节给出。")
    if not boot["M2-seq−C0-seq"]["stable"]["stable"]:
        parts.append(f"训练安排：M2-seq 相对 C0-seq 没有稳定的扣费后优势（{boot['M2-seq−C0-seq']['stable']['label']}），停止条件 2 生效——后续优先使用开销较低的 C0-seq。")
    regressions = [name for name in ("FR-2d−C0-seq", "FR-3d−C0-seq", "H72−H24", "H48−H24") if boot[name]["stable"]["regression"]]
    if regressions:
        parts.append(f"降频 / 长跨度候选扣费后收益稳定退步（{'、'.join(regressions)}），停止条件 3 生效——停止继续压低交易次数，回到信号有效期研究。")
    insufficient = [name for name in ("FR-2d−C0-seq", "FR-3d−C0-seq", "H72−H24", "H48−H24") if boot[name]["stable"]["code"] == "insufficient"]
    if insufficient:
        parts.append(f"区间跨 0、证据不足的对照：{'、'.join(insufficient)}——不据此继续降频，也不据此否定。")
    title = "条件触发的交互对照（H24 / H72 × 日频 / 3 日）"
    if conditional["status"] != "landed":
        parts.append(f"{title}不触发：H72 − H24 没有获得稳定净收益增量（{boot['H72−H24']['stable']['label']}），按登记不补做、不补算。")
    else:
        cross, span = boot["H×F"]["stable"], boot["H72-3d−H24-3d"]["stable"]
        reading = ("3 日执行下 H72 相对 H24 的增量比日频下更大（稳定为正）——长跨度与降频互补" if cross["stable"] else
                   "3 日执行下 H72 相对 H24 的增量比日频下更小（稳定为负）——降频对长跨度的代价更大" if cross["regression"] else
                   "交互的证据不足（区间跨 0）——降频对 H24 与 H72 的影响没有可分辨的差别")
        parts.append(f"{title}已按登记补做（H72 − H24 是稳定改善）：{reading}；每 3 日执行下的主比较 H72 − H24 是「{span['label']}」（见第 4.1 节）。")
    parts.append("执行规则：`trading.order_risk_review` 与缩放后死区保持默认关闭；是否设为新默认、现役冠军是否换账本，留研发团队裁定（见工程报告 exposure_audit.md）。")
    return "".join(parts)


def _span(stats: Mapping[str, Any] | None, render: Callable[[Any], str]) -> str:
    median, low, high = (None if not stats else _finite(stats.get(key)) for key in ("median", "min", "max"))
    if median is None:
        return "-"
    return render(median) + ("" if low is None or high is None else f" [{render(low)}, {render(high)}]")


def _one(value: Any, render: Callable[[Any], str]) -> str:
    value = _finite(value)
    return "-" if value is None else render(value)


def _kind(code: str, training: Mapping[str, Mapping[str, Any]]) -> str:
    schedule = training[code]["schedule"]
    if schedule is None:
        return "标准小批量（打乱）" if code in ("M0", "M2") else "时间块（时间顺序）"
    order = {"time": "标准小批量（按时间）", "shuffle": "时间块（打乱块序）" if schedule["shuffle_chunks"] else "时间块（时间顺序）"}[schedule["sample_order"]]
    return order + ("" if schedule["label_horizon_hours"] is None else f"；主标签 {schedule['label_horizon_hours']}h；隔离带 {schedule['purge_hours']}h")


def _overview_table(data: Mapping[str, Any]) -> str:
    header = (
        "代码", "run_id", "参数量", "净夏普", "近 10 折净夏普", "净收益", "费前损益", "手续费", "资金费", "年化单边换手", "换手（按成交前权益）", "日线最大回撤",
        "最差月", "平均总敞口", "持仓小时占比", "最长连续空仓 天", "平均持仓 小时", "每 1× 成交净收益", "开仓笔数", "超限决策点 复核前 → 后",
    )
    rows = []
    for code in data["runs"]:
        item, anti = data["performance"][code], data["performance"][code]["anti_flat"]
        review = item["order_review"]
        rows.append((
            code, item["run_id"], "-" if item["n_params"] is None else f"{int(item['n_params']):,}", _span(item["sharpe"], lambda v: f"{v:.3f}"),
            _span(item["recent_sharpe"], lambda v: f"{v:.3f}"), _span(item["net"], lambda v: f"{v:.4f}"), _span(item["gross"], lambda v: f"{v:.4f}"),
            _span(item["fees"], lambda v: f"{v:.4f}"), _span(item["funding"], lambda v: f"{v:.4f}"),
            _span(item["turnover"], lambda v: f"{v:.1f}×"), _one(item["turnover_scaled"], lambda v: f"{v:.1f}×"),
            _span(item["max_drawdown"], lambda v: f"{v:.2%}"), _span(item["worst_month"], lambda v: f"{v:.2%}"),
            _one(anti.get("avg_gross_exposure"), lambda v: f"{v:.4f}"), _one(anti.get("holding_share"), lambda v: f"{v:.1%}"),
            _one(anti.get("longest_flat_stretch_days"), lambda v: f"{v:.1f}"), _one(anti.get("avg_holding_hours"), lambda v: f"{v:.1f}"),
            _one(anti.get("net_per_traded"), lambda v: f"{v:.4f}"), "-" if item["n_opens"] is None else f"{int(item['n_opens']):,}",
            f"{int(review['n_pre_breach'] or 0):,} → {int(review['n_eff_breach'] or 0):,}",
        ))
    note = ("新基线（D0 规则 + 缩放后死区 + 订单复核）；每格是三个集成组的中位数 [min, max]。净收益 / 费前损益 / 手续费 / 资金费 / 每 1× 成交净收益都是"
            "初始净值单位；换手的原口径判定用，按成交前权益的一列只作参考；超限决策点 = 复核前 / 复核后的有效订单组合超限次数（跨组中位数）。"
            "各列分别取跨组中位数，列之间不保证逐项相加（净收益 + 手续费 = 费前损益只在同一集成组内成立）。")
    return md_table(header, rows) + "\n\n" + note


def _training_table(data: Mapping[str, Any], codes: Sequence[str]) -> str:
    header = (
        "代码", "训练安排", "验证主任务损失（最佳轮）", "拟合段主任务损失（最佳轮）", "RankIC", "跨日稳定度", "信号越线率", "门槛上穿 每百币日", "开仓笔数",
        "每轮更新步数", "最佳轮", "累计更新步数", "净夏普", "年化单边换手",
    )
    rows = []
    for code in codes:
        item, signal, perf = data["training"][code], data["training"][code]["signal"] or {}, data["performance"][code]
        rows.append((
            code, _kind(code, data["training"]), _one(item["val_loss"]["median"], lambda v: f"{v:.4f}"),
            "-" if item["fit_loss"] is None else _one(item["fit_loss"]["median"], lambda v: f"{v:.4f}"), _one(item["rank_ic"], lambda v: f"{v:.4f}"),
            _one(signal.get("day_to_day_rho"), lambda v: f"{v:.3f}"), _one(signal.get("crossing_rate"), lambda v: f"{v:.1%}"),
            _one(signal.get("entry_upcrossings_per_100_days"), lambda v: f"{v:.2f}"), "-" if perf["n_opens"] is None else f"{int(perf['n_opens']):,}",
            _one(item["updates_per_epoch"]["median"], lambda v: f"{v:g}"), _one(item["best_epoch"]["median"], lambda v: f"{v:g}"),
            _one(item["cumulative_steps"]["median"], lambda v: f"{v:g}"), _one(perf["sharpe"]["median"], lambda v: f"{v:.3f}"),
            _one(perf["turnover"]["median"], lambda v: f"{v:.1f}×"),
        ))
    return md_table(header, rows) + (
        "\n\n验证损失是最佳轮上验证段主任务 Huber 损失的跨折中位数（集成组取各成员）；拟合段损失只在登记了同口径曲线（`diagnostics.training_curves`）的场次才有，"
        "其余记 -；门槛上穿 = 横截面去均值后的信号在同一合约相邻两个决策日之间从线下（< 0.0020）到线上（≥ 0.0020）的次数（每百币日，跨组中位数）；"
        "开仓笔数 = 基准档开仓成交笔数；累计更新步数 = 最佳轮 × 每轮更新步数。"
    )


def _contrast_table(data: Mapping[str, Any], names: Sequence[str]) -> str:
    header = ("对照", "登记性质", "全期净夏普差 [90% 区间]", "全期累计净收益差 [90% 区间]", "近 10 折净夏普差", "近 10 折累计净收益差", "登记口径的判定")
    rows = []
    for name in names:
        item = data["bootstrap"][name]
        rows.append((
            CONTRAST_LABELS.get(name, name), item["kind"], _ci(item["full"]["sharpe"]), _ci(item["full"]["total_return"], 4), _ci(item["recent"]["sharpe"]),
            _ci(item["recent"]["total_return"], 4), item["stable"]["label"],
        ))
    return md_table(header, rows) + (
        f"\n\n配对 Bootstrap：{data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']}，"
        "同一次抽样各场共享日期，统计量 = Σ 系数 × 该场跨组中位数。"
    )


QUANTILES: tuple[str, ...] = ("0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99")


CHECK_NAMES: dict[str, str] = {
    "sharpe_gain": "净夏普提升", "recent_sharpe": "近期净夏普", "seed_range": "种子组极差", "turnover": "换手", "corr": "与 T3_ASVOL 相关", "gate_1": "Gate 1",
}


def _signal_table(data: Mapping[str, Any], codes: Sequence[str]) -> str:
    header = ("代码", "主标签跨度", "信号越线率", "门槛上穿 次数 / 每百币日", "平均 abs(信号)", *(f"信号分位数 {q}" for q in QUANTILES),
              "平均总敞口", "H 标签有效占比 拟合 / 验证 / 测试")
    rows = []
    for code in codes:
        item, signal = data["training"][code], data["signals"].get(code) or {}
        median, coverage = signal.get("median") or {}, item["label_coverage"]
        share = "-" if not coverage else " / ".join(
            f"{coverage[part]['n_labeled'] / coverage[part]['n']:.2%}（{coverage[part]['n_labeled']:,} / {coverage[part]['n']:,}）" if coverage[part]["n"] else "-"
            for part in ("fit", "val", "test")
        )
        rows.append((
            code, f"{(item['schedule'] or {}).get('label_horizon_hours') or 24}h", _one(median.get("crossing_rate"), lambda v: f"{v:.1%}"),
            f"{_one(median.get('entry_upcrossings'), lambda v: f'{int(v):,}')} / {_one(median.get('entry_upcrossings_per_100_days'), lambda v: f'{v:.2f}')}",
            _one(median.get("mean_abs_signal"), lambda v: f"{v:.5f}"),
            *(_one((signal.get("quantiles") or {}).get(q), lambda v: f"{v:.5f}") for q in QUANTILES),
            _one(data["performance"][code]["anti_flat"].get("avg_gross_exposure"), lambda v: f"{v:.4f}"), share,
        ))
    return md_table(header, rows) + (
        "\n\n信号 = 横截面去均值后的组级预测（UTC 00 主决策时点，日均尺度）；越线率 = abs(信号) ≥ 0.0020 的 (时点, 合约) 占比；门槛上穿 = 同一合约在相邻两个决策日之间"
        "从线下到线上的次数；H 标签有效占比按全部拟合的样本合计（测试段缺标签的样本照常出预测、照常记账）。"
    )


def _frequency_table(data: Mapping[str, Any], codes: Sequence[str] = FREQUENCY) -> str:
    header = (
        "回放", "步长 / 相位", "日频参照", "年化单边换手", "净损益变化", "费前损益变化", "手续费 旧 → 新（少付）", "跳过日日收益差（天数）", "信号日日收益差（天数）",
        "延迟入场 估计（段）", "延迟退出 估计（段）", "错过整段 估计（段）", "反向 估计（段）", "净夏普", "近 10 折净夏普",
    )
    rows = []
    for code in codes:
        item, delay, perf = data["frequency"][code], data["frequency"][code]["delay"], data["performance"][code]
        shift, split = item["shift"], item["split"]
        rows.append((
            code, f"{item['stride']} 日 / 相位 {item['phase']}", item["reference"], _one(perf["turnover"]["median"], lambda v: f"{v:.1f}×"), _signed(shift["net"], 4),
            _signed(shift["gross"], 4), f"{shift['fees_before']:.4f} → {shift['fees_after']:.4f}（{_signed(shift['fees_relief'], 4)}）",
            f"{_signed(split['diff_skipped_days'], 4)}（{int(split['skipped_days'])}）", f"{_signed(split['diff_signal_days'], 4)}（{int(split['signal_days'])}）",
            *(
                f"{_signed(delay[key]['pnl'], 4)}（{int(delay[key]['n'] or 0)}）" for key in ("delayed_entry", "delayed_exit", "missed", "opposite")
            ),
            _one(perf["sharpe"]["median"], lambda v: f"{v:.3f}"), _one(perf["recent_sharpe"]["median"], lambda v: f"{v:.3f}"),
        ))
    reference = data["frequency"][codes[0]]["reference"] if codes else "C0-seq"
    return md_table(header, rows) + (
        f"\n\n每格的日频参照是「日频参照」一列的那一场（换手 {_one(data['performance'][reference]['turnover']['median'], lambda v: f'{v:.1f}×')}）。"
        "净损益变化 = 费前损益变化 + 旧手续费 − 新手续费（逐集成组核对）；日收益差按日历日类型精确拆分（初始净值单位的逐日差之和），"
        "信号日 + 跳过日两部分相加 = 全期差。这两组拆分取同一个集成组（净损益变化为跨组中位数的组），延迟估计四项取同一个集成组"
        "（四项损益估计合计为跨组中位数的组）——中位数之间不可加，所以不在各项之间分别取中位数；逐组数值与各项的跨组中位数见 JSON"
        "（`groups` / `shift_median` / `split_median` / `delay.median`）。延迟入场 / 退出 / 错过 / 反向是估计值（见口径说明 ④）。"
    )


def _promotion_table(data: Mapping[str, Any]) -> str:
    promotion, correlation = data["promotion"], data["correlation"]
    header = ("候选", "对正式参照 通过项数", "未过项（正式参照）", "对新基线 通过项数", "未过项（新基线）", "净夏普差 对正式 / 对新基线", "近 10 折净夏普", "年化单边换手", "与 T3_ASVOL 的 abs(ρ)")
    rows = []
    for code in CANDIDATES:
        left, right = promotion["candidates"][code]["vs_registered"], promotion["candidates"][code]["vs_new_baseline"]
        rows.append((
            code, f"{left['n_core_passed']} / 6", "、".join(CHECK_NAMES[key] for key in left["failed"]) or "-", f"{right['n_core_passed']} / 6",
            "、".join(CHECK_NAMES[key] for key in right["failed"]) or "-", f"{_signed(left['gain'])} / {_signed(right['gain'])}",
            _signed(left["recent_sharpe"]), _one(left["turnover"], lambda v: f"{v:.1f}×"), _one(correlation["max_abs_median"].get(code), lambda v: f"{v:.3f}"),
        ))
    lines = [md_table(header, rows), ""]
    for name, title in (("vs_registered", "正式参照（已登记的 G2-0 = `p13a_base`，旧死区）"), ("vs_new_baseline", "新基线参照（修复后同规则的 G2-0 = `p18_or_g2_0`）")):
        ref = promotion[name]
        lines.append(
            f"- {title}：净夏普 {_signed(ref['sharpe'])}、近 10 折净夏普 {_signed(ref['recent_sharpe'])}、种子组极差 {_signed(ref['spread'])}、年化单边换手 "
            f"{_one(ref['turnover'], lambda v: f'{v:.1f}×')}；进入复核名单：{'、'.join(promotion['review_list'][name]) or '没有候选'}。"
        )
    if promotion["divergence"]:
        lines.append("- 两套参照的判定有分歧：" + "；".join(
            f"{code}：对正式参照未过 {'、'.join(CHECK_NAMES[key] for key in item['vs_registered']) or '0 项'}，对新基线未过 "
            f"{'、'.join(CHECK_NAMES[key] for key in item['vs_new_baseline']) or '0 项'}" for code, item in promotion["divergence"].items()
        ) + "。来源：" + next(iter(promotion["divergence"].values()))["source"] + "。")
    lines.append("- 门槛：净夏普提升 ≥ +0.15、近 10 折净夏普 ≥ 0.80、种子组极差低于参照、年化单边换手 ≤ 90×、与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20、Gate 1 与封存检查通过；未舍入数值。")
    if correlation.get("evidence"):
        lines.append(ec.t3_evidence_line(correlation["evidence"]))
    return "\n".join(lines)


def _risk_table(data: Mapping[str, Any], codes: Sequence[str] | None = None) -> str:
    picked = {code: item for code, item in data["risk"].items() if (codes is None or code in codes) and item["verdict"]["lower_exposure"]}
    if not picked:
        return "没有候选的平均总敞口或持仓小时占比相对参照下降 ≥ 5%，不补做同风险对照。"
    header = (
        "候选", "参照", "集成组", "平均总敞口变化", "持仓小时占比变化", "放大倍数（参照波动 / 候选波动）", "原始累计净收益 参照 / 候选", "候选按常数放大后",
        "因果波动缩放后净夏普 参照 / 候选", "因果波动缩放后累计净收益 参照 / 候选",
    )
    rows = []
    for code, item in picked.items():
        verdict, groups = item["verdict"], (item["equal_risk"] or {}).get("groups") or {}
        for group, row in groups.items():  # 逐集成组列出：原始 / 放大后 / 因果缩放后的数取自同一组才可比（中位数之间不可加）
            rows.append((
                code, item["reference"], group, _one(verdict["exposure_change"], lambda v: f"{v:.1%}"), _one(verdict["holding_share_change"], lambda v: f"{v:.1%}"),
                _one(row["constant_scale"], lambda v: f"{v:.3f}×"), f"{_signed(row['total_return_reference'], 4)} / {_signed(row['total_return_candidate'], 4)}",
                _signed(row["scaled_total_return_candidate"], 4), f"{_signed(row['causal_sharpe_reference'])} / {_signed(row['causal_sharpe_candidate'])}",
                f"{_signed(row['causal_total_return_reference'], 4)} / {_signed(row['causal_total_return_candidate'], 4)}",
            ))
    return md_table(header, rows) + (
        "\n\n「暴露下降」= 平均总敞口或持仓小时占比的跨组中位数相对参照下降超过 5%（阈值由工程侧登记；只描述，不进入判定），这两列对同一候选的三个集成组相同。"
        "同风险对照只依据历史波动（见口径说明 ⑥）：放大倍数 = 同一批日期上参照与候选基准档日收益的年化波动之比，候选的日收益按这个常数放大后复利"
        "（净夏普不变）；因果波动缩放 = 双方各自做 20 天回看（至少 15 天、权重截断 [0.25, 2.0]、目标 15%）的历史波动缩放后再比较。累计净收益是初始净值单位。"
    )


def _cost_table(data: Mapping[str, Any]) -> str:
    header = ("代码", *(f"净夏普 {label}" for label in TIER_LABELS.values()), "换手 0.08%", "换手 0.15%", "换手 Maker", "Maker 档 − 0.08% 档净夏普")
    rows = []
    for code, item in data["robustness"].items():
        cost = item["cost"]
        gap = None if cost["maker"]["sharpe"]["median"] is None or cost["0.0800%"]["sharpe"]["median"] is None else cost["maker"]["sharpe"]["median"] - cost["0.0800%"]["sharpe"]["median"]
        rows.append((
            code, *(_span(cost[tier]["sharpe"], lambda v: f"{v:.3f}") for tier in TIER_LABELS),
            *(_one(cost[tier]["turnover"], lambda v: f"{v:.1f}×") for tier in ("0.0800%", "0.1500%", "maker")), _one(gap, lambda v: f"{v:+.3f}"),
        ))
    return md_table(header, rows) + (
        "\n\n五档成本 = 单边 0.05% / 0.08% / 0.10% / 0.15% 与原 Maker 档（Maker 成交 0.03%、吃单 0.08%）；每格是三个集成组的中位数 [min, max]。"
        "判定只用 0.08% 基准档，其余四档只复核结论对成本的敏感性。"
    )


def _phase_table(data: Mapping[str, Any]) -> str:
    hours = list(next(iter(data["robustness"].values()))["phases"])
    header = ("代码", *(f"{int(hour):02d}:00" for hour in hours), "中位极差", "全相位中位最小值")
    rows = [
        (code, *(_span(item["phases"][hour], lambda v: f"{v:.3f}") for hour in hours), _one(item["phase_range"], lambda v: f"{v:.3f}"),
         _one(item["phase_min"], lambda v: f"{v:.3f}"))
        for code, item in data["robustness"].items()
    ]
    return md_table(header, rows) + (
        "\n\n6 相位日频敏感性（基准成本档；同一份样本外预测，每天只在一个固定的 UTC 小时决策）：主回测是 00:00 相位；"
        "中位极差 = 6 个相位中位净夏普的最大值 − 最小值。只看敏感性，不择优。"
    )


def _slice_tables(data: Mapping[str, Any]) -> str:
    out = []
    for key, windows in (("eras", c9.P13_ERAS), ("crashes", c9.P13_CRASHES)):
        header = ("切片", "起", "止", "代码", "天数", "累计净收益", "净夏普", "日线最大回撤")
        rows = []
        for name, start, end in windows:
            for code, item in data["robustness"].items():
                block = item[key][name]
                rows.append((
                    name, start, end, code, _one(block["n_days"], lambda v: str(v)), _span(block["total_return"], lambda v: f"{v:.2%}"),
                    _span(block["sharpe"], lambda v: f"{v:.3f}"), _span(block["max_drawdown"], lambda v: f"{v:.2%}"),
                ))
        out.append(md_table(header, rows))
    return (
        out[0] + "\n\n三段时代（0.08% 基准档）：切片收益 = 切片内日收益复利，夏普与日线最大回撤都只在切片内计算；每格是三个集成组的中位数 [min, max]。\n\n"
        + out[1] + "\n\n三大历史崩盘切片（0.08% 基准档；日期闭区间沿用阶段十三-A：519、LUNA、FTX）：只复核极端行情下的回撤，不进入判定。"
    )


def _conditional_section(data: Mapping[str, Any]) -> list[str]:
    """第 4.1 节：登记的 D 批（H24 / H72 × 日频 / 3 日）。没有触发时只写一行结论，不留空表。"""
    conditional, perf = data["conditional"], data["performance"]
    title = "### 4.1 条件触发的交互对照（D 批：H24 / H72 × 日频 / 每 3 日）"
    if conditional["status"] != "landed":
        return [title, "", f"不触发：主比较 H72 − H24 在登记口径下是「{data['bootstrap']['H72−H24']['stable']['label']}」，按登记不补做 H24 / H72 冻结预测的 3 日回放，不补算、不判定。", ""]
    header = ("预测跨度", "执行频率", "代码", "净夏普", "近 10 折净夏普", "累计净收益", "年化单边换手", "平均总敞口", "持仓小时占比")
    rows = []
    for span, daily, third in (("H24", "H24", "FR-H24-3d"), ("H72", "H72", "FR-H72-3d")):
        for code, label in ((daily, "日频"), (third, "每 3 日")):
            item, anti = perf[code], perf[code]["anti_flat"]
            rows.append((
                span, label, code, _span(item["sharpe"], lambda v: f"{v:.3f}"), _span(item["recent_sharpe"], lambda v: f"{v:.3f}"),
                _span(item["net"], lambda v: f"{v:.4f}"), _span(item["turnover"], lambda v: f"{v:.1f}×"),
                _one(anti.get("avg_gross_exposure"), lambda v: f"{v:.4f}"), _one(anti.get("holding_share"), lambda v: f"{v:.1%}"),
            ))
    return [
        title, "",
        "触发条件成立（H72 − H24 是稳定改善），两场零重训回放各只做一次：冻结 H72 / H24 的样本外预测，只把主动调仓日历换成每 3 日（相位 0）。", "",
        md_table(header, rows), "", _contrast_table(data, tuple(CONDITIONAL_CONTRASTS)), "", _frequency_table(data, tuple(CONDITIONAL)), "",
        _risk_table(data, tuple(CONDITIONAL)),
    ]


def _origin_section(data: Mapping[str, Any]) -> list[str]:
    """第 7 节：任务书第 1 节引用值的只读核对。"""
    origin = data["origin"]
    lines = ["## 7. 起点与方法核对（任务书第 1 节的引用值；只读，不进任何判定）", ""]
    if not origin["available"]:
        return [*lines, f"无法核对：{origin['reason']}（克隆仓库没有本地逐日明细时不猜、不补）。", ""]
    header = ("代码", "run_id", "全期净夏普 实测 / 引用", "近期净夏普 实测 / 引用", "年化单边换手 实测 / 引用", "年化净收益 实测 / 引用", "四项全部一致")
    renders = {"sharpe": "{:.4f}", "recent_sharpe": "{:.4f}", "turnover": "{:.2f}×", "ann_return": "{:.3%}"}
    rows = []
    for code, row in origin["rows"].items():
        cells = [
            (f"{renders[key].format(row[key]['measured'])} / {renders[key].format(row[key]['quoted'])}" + ("" if row[key]["match"] else "（不一致）"))
            if row[key]["measured"] is not None else "- / " + renders[key].format(row[key]["quoted"]) + "（无法实测）"
            for key in renders
        ]
        rows.append((code, row["run_id"], *cells, "是" if all(row[key]["match"] for key in renders) else "否"))
    item = origin["supplement"]

    def pair(key: str, render: str) -> str:
        block = item[key]
        measured = "-" if block["measured"] is None else render.format(block["measured"])
        return f"{measured} / {render.format(block['quoted'])}" + ("" if block["match"] else "（不一致）")

    lines += [
        md_table(header, rows), "",
        f"Phase 17 开启缩放后死区的四组回放（旧规则，仅作起点；不进任何判定）。配对检验 C0-seq − M2（与本报告同一方法：{BOOT['block_days']} 天循环区块 × "
        f"{BOOT['n_boot']:,} 次 × 种子 {BOOT['seed']}）：全期净夏普差 实测 / 引用 {pair('point', '{:+.3f}')}，90% 区间下界 {pair('ci_low', '{:+.3f}')}、"
        f"上界 {pair('ci_high', '{:+.3f}')}，共同日期 {pair('n_days', '{:.0f}')} 天。容差 = 引用值末位的半个单位；"
        + ("全部一致。" if origin["all_match"] else "存在不一致项（口径说明，请研发团队确认）。"), "",
    ]
    return lines


def _check_tables(text: str) -> str:
    """渲染后的自检：Markdown 表格每一行的竖线数都与表头相同（单元格里的一个竖线就会把这一行拆成多余的列，宽表靠肉眼核对不可靠）。"""
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("| ") and k + 1 < len(lines) and lines[k + 1].startswith("| ---"):
            width, row = line.count("|"), k
            while row < len(lines) and lines[row].startswith("|"):
                if lines[row].count("|") != width:
                    raise ValueError(f"第 {row + 1} 行的列数与表头不一致：{lines[row][:80]}")
                row += 1
    return text


def render_p18_markdown(data: Mapping[str, Any]) -> str:
    """实验报告（Markdown）。全部数字来自 ``data``。"""
    answers = data["answers"]
    boot = data["boot"]
    lines = [
        f"# {STAGE}：实验报告", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 阶段：{data['stage']} ｜ 执行规则：新基线（D0 规则 + 缩放后死区 + 订单复核，两个开关在配置里显式打开）",
        f"- 窗口：{data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}（{data['window']['n_folds']} 折）；基准档 0.08%、每日 UTC 00 主决策；集成组 g1、g2、g3",
        f"- Gate 1（pytest 全绿 + Ruff 零新增告警）：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}",
        "- 数据来源：十五场新基线运行与正式参照 `p13a_base` 的入库汇总，本地基准档账本 / 成交明细 / 组级预测；读之前逐场核对登记（窗口 / 映射 / 集成分组 / 配置差异 / 复用来源）。"
        "不重跑训练、不调参、不改任何阈值。",
        "- 性质：开发验证窗上的只读对比。开发验证窗按 AGENTS.md 第 6 节属于开发与内部验证池，上面的任何结论都只是开发期对照，不是未见样本外的证据；"
        "封存盲测集（2026-06-01 起）一个字节都没有读。", "",
        "## 0. 首页直答", "",
        f"① 哪种训练安排值得保留：{answers['schedule']}", "",
        f"② 扩容是否有增量：{answers['capacity']}", "",
        "③ 降低调仓频率和拉长预测周期各贡献多少：", f"- 降低调仓频率：{answers['frequency']}", f"- 拉长预测周期：{answers['horizon']}", "",
        f"④ 是否有候选通过六项：{answers['gates']}", "",
        f"下一步裁决：{answers['ruling']}", "", answers["p2"], "",
        "## 1. 全部场次（基准档 0.08%；跨集成组中位数 [min, max]）", "", _overview_table(data), "",
        "## 2. 训练安排（A 批：顺序 / 批量 / 容量）", "", _training_table(data, ("M0", "M2", "C0-seq", "M2-seq", "T256", "B-shuffle")), "",
        _contrast_table(data, ("M2-seq−C0-seq", "interaction", "T256−M0", "B-shuffle−C0-seq")), "",
        "## 3. 预测跨度（C 批：H24 / H48 / H72）", "", _training_table(data, ("C0-seq", "H24", "H48", "H72")), "",
        _signal_table(data, ("C0-seq", "H24", "H48", "H72")), "", _contrast_table(data, ("H72−H24", "H48−H24", "H24−C0-seq")), "",
        "## 4. 主动调仓频率（B 批：冻结 C0-seq 的 24H 预测，锚点 2021-03-01 UTC）", "", _frequency_table(data), "",
        _contrast_table(data, ("FR-2d−C0-seq", "FR-2d-ph1−C0-seq", "FR-3d−C0-seq", "FR-3d-ph1−C0-seq", "FR-3d-ph2−C0-seq")), "",
        *_conditional_section(data), "",
        "## 5. G2 六项核心门槛（两套参照并列）与同风险对照", "", _promotion_table(data), "", _risk_table(data), "",
        f"配对 Bootstrap 口径：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']}，90% 区间。", "",
        "## 6. 稳健性复核（五档成本 + Maker、6 相位、三段时代、三大崩盘切片）", "", _cost_table(data), "", _phase_table(data), "",
        _slice_tables(data), "",
        *_origin_section(data),
        "## 8. 口径说明", "", *(f"- {item}" for item in data["caveats"]), "",
    ]
    return _check_tables("\n".join(lines))


__all__ = [
    "BOOT", "CALENDARS", "CANDIDATES", "CONDITIONAL", "CONDITIONAL_CONTRASTS", "CONTRASTS", "CONTRAST_LABELS", "DIFFS", "FREQUENCY", "ORIGIN_RUNS", "ORIGIN_SUPPLEMENT",
    "ORIGIN_TABLE", "OUT_DIR", "P18_CAVEATS", "P2_STATUS", "RECENT", "REGISTERED", "REGISTERED_RUN", "REPORT", "RISK_REFERENCE", "RUNS", "SCHEDULES",
    "STAGE", "TRAINING", "build_p18_report", "check_p18_runs", "contrast_boot", "delay_facts", "frequency_facts", "load_p18_run", "local_facts",
    "make_delay_loader", "next_step_ruling", "origin_check", "p18_answers", "p18_promotion", "performance", "render_p18_markdown", "robustness_facts",
    "same_risk", "signal_facts", "signal_groups", "stable_gain", "training_facts",
]
