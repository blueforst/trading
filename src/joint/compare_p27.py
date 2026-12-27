"""【联合层 · 阶段二十七】横向对比（docs/PHASE27_REGISTER.md 第 3 ~ 7 节、规格书第 5 节）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* Track 1 / Track 2：18 个慢周期候选（Track 1 的 8 个零重训格、Track 2 的 6 场训练 / 融合运行与 4 个格）与 ``K_SLOW27`` 判定
  （``reports/indep_ai/phase27_slow/``）；
* Track 3：闲置保证金机会型 Carry 副档的三场联合运行（近期窗 / 5 年窗 / 统一保证金只读参考）与 ``K_CARRY_IDLE`` 判定；
* Track 4：条件触发的双周期 ``Q_v3``、五条晋级门禁与容量审计；另按规格书第 5 节给出「周期定律总表」（4H → 336H）与
  ``p27_h168_mlp_scaled`` 对 ``p26_h168_mlp_28`` 的配对 Bootstrap。

读任何汇总之前先核登记（配置快照的键、规则、窗口与封存）；带日收益序列的档逐档由日收益重算指标。判决全部是纯函数：两个独立门槛的复核、
``Q_v3`` 的五条晋级门禁与最新 DSR 试验池的 ``N_eff``。条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝生成报告。

入口 ``scripts/compare_phase27.py``；产出 ``reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`` 与
``carry_idle_trigger.json`` / ``capacity_audit.{md,json}``。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import REPO_ROOT
from ..indep_ai import cells as ce
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p22 as c22
from ..indep_ai import compare_p23 as c23
from ..indep_ai import compare_p9 as c9
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..indep_ai.report import jsonable
from ..judge import metrics as mt
from . import compare_p24 as c24
from . import compare_p25 as c25
from . import compare_p26 as c26
from . import quad_p24 as q24
from . import quad_p27 as q27
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "OUT_DIR", "STAGE", "build_p27_report", "capacity_existing", "carry_idle_inputs27", "check_ai_input27", "check_joint_run27", "horizon_rows27",
    "build_carry_idle_trigger", "joint_specs27", "mlp_contrast27", "p27_answers", "p27_decisions", "q3_plan27", "q_v3_promotion27", "render_p27_markdown", "slow_inputs27", "source_rows27",
    "render_p27_markdown", "slow_inputs27", "write_capacity_outputs", "write_carry_idle_trigger",
]

STAGE = "阶段二十七 慢周期量纲修复与 336H 周期探顶 · 闲置保证金机会型 Carry · 双周期 Q_v3 双窗大考与容量审计 · 横向对比"
OUT_DIR = "reports/joint/phase27_slow_scale_and_horizon"
CARRY_IDLE_TRIGGER = "carry_idle_trigger.json"
POOL_UNTIL = "阶段二十七"  # 第七项的试验池只计本阶段及更早入库的运行
BASE_TAG: str = c25.BASE_TAG
STRESS_TAG = "0.1500%"
MAKER_TAG = str(c25.MAKER_TAG)
GROUPS: tuple[str, ...] = c25.GROUPS
RECENT: str = c25.RECENT
JOINT_TAGS: tuple[str, ...] = c24.JOINT_TAGS
TAKER_TAGS: tuple[str, ...] = c24.TAKER_TAGS
LEVEL_TAGS: tuple[str, ...] = c24.LEVEL_TAGS
WINDOWS: dict[str, dict[str, Any]] = c26.WINDOWS
SEGMENTS27: tuple[tuple[str, str, str, int], ...] = c26.SEGMENTS26  # 早期段 / 近期段 / 全期（与阶段二十六同一组窗口）
AI_DIR = ec.AI_DIR
JOINT_DIR = "reports/joint"
CARRY_IDLE, CARRY_IDLE_5Y, CARRY_PM75 = q27.CARRY_IDLE_RUNS
DUAL_05, DUAL_075, Q3_FULL, Q3_MK, Q3_5Y = "p27_q3_dual_ai_05", "p27_q3_dual_ai_075", "p27_q3_full", "p27_q3_best_mk", "p27_q3_best_5y"
CLASSIC_RECENT: tuple[str, ...] = (CARRY_IDLE, DUAL_05, DUAL_075, Q3_FULL)  # 近期窗 Classic Q_v3 的全部候选（不含 _ro / _mk）
Q3_LABELS: dict[str, str] = {
    CARRY_IDLE: "机会型 Carry 副档", CARRY_IDLE_5Y: "机会型 Carry 副档（5 年窗）", CARRY_PM75: "统一保证金只读参考（Carry 10%）",
    DUAL_05: "双周期 AI（主 1.00× + slow_ai 0.50×）", DUAL_075: "双周期 AI（主 0.75× + slow_ai 0.50×）", Q3_FULL: "双周期 AI + 机会型 Carry 副档",
    Q3_MK: "胜出候选的触价 Maker 核验", Q3_5Y: "胜出候选的 5 年窗",
}
BASELINE_RECENT, BASELINE_RECENT_MK = c24.NETTING_RUN, c24.BAR_TOUCH_RUN  # p24_q_regd_10_net / p24_q_regd_10_net_mk
BASELINE_5Y = "p26_q_v2_5y"
CARRY10_RECENT, CARRY10_5Y = "p26_q3_carry", "p26_q3_best_5y"  # 阶段二十六的全量 Carry 10% Q_v3（机会型副档的对照）
BASELINE_BOOK: dict[str, float] = {  # 矩阵 promotion_gates_q_v3_dev_only 里引用的基线读数：报告逐项与重算结果核对并如实披露（门槛仍按登记值判定）
    "recent_sharpe_008": 2.309, "recent_ann_return": 0.4268, "recent_mdd": 0.1173, "recent_sharpe_015": 2.041, "recent_touch_maker_sharpe": 2.375,
    "five_year_sharpe_008": 1.996, "five_year_early_sharpe": 1.578,
}
MAIN_BUDGET = {"target_vol_ann": 0.15, "max_single_weight": 0.15, "max_gross_leverage": 1.00, "net_exposure_cap": 0.20, "portfolio_vol_target_ann": 0.15}
SLOW_BUDGET = {key: 0.5 * value for key, value in MAIN_BUDGET.items()}
MAIN_BUDGET_075 = {key: 0.75 * value for key, value in MAIN_BUDGET.items()}
CARRY_BASE = {"entry_ann_fund_7d": 0.15, "entry_ann_fund_3d": 0.15, "exit_ann_fund_7d": 0.05}
CARRY_BEST10 = {"entry_ann_fund_7d": 0.10, "entry_ann_fund_3d": 0.10, "exit_ann_fund_7d": 0.03}
HORIZON_FAMILY: tuple[tuple[int, str, str, str, bool], ...] = (  # 周期定律总表：(周期, 运行, 特征, 类别, 是否任务书引用序列上的那一场)
    (4, "p25_h4_lgbm_pm", "36 维（P+M）", "LGBM", True), (8, "p25_h8_lgbm_28", "28 维", "LGBM", True),
    (24, "p23_blend_base_v2_r1", "28 维", "融合", True), (24, "p23_lgbm_base_v2", "28 维", "LGBM 对照", False),
    (72, "p26_h72_blend_28", "28 维", "融合", True), (72, "p26_h72_lgbm_28", "28 维", "LGBM 对照", False),
    (168, "p26_h168_blend_28", "28 维", "融合", True), (168, "p26_h168_lgbm_28", "28 维", "LGBM 对照", False),
    (336, "p27_h336_blend_28", "28 维", "融合", True), (336, "p27_h336_lgbm_28", "28 维", "LGBM 对照", False),
)
HORIZON_BOOK: dict[int, float] = {4: 0.042, 8: 0.056, 24: 0.103, 72: 0.119, 168: 0.1464}  # 任务书第 0 节引用的 RankIC 序列（4H / 8H 没有融合场，取 LightGBM）
P27_CAVEATS: tuple[str, ...] = (
    "全部判决只描述开发与内部验证池上的已入库结果，不触发盲测解封；条件触发的运行未触发不补跑、触发了必须跑齐。",
    "统一保证金只读参考 p27_q3_carry_pm75_ro（spot_collateral_ratio 0.75）单独成表，不进主晋级榜、不与 Classic 场混排。",
    "配对 Bootstrap 只对净夏普与累计净收益两个可由日收益逐样本重算的统计量给出；换手是整段账本的汇总量、种子组极差是跨集成组的离散度，只报点估计与逐组范围。",
)

_num, _pct, _int, _yes, _table = c25._num, c25._pct, c25._int, c25._yes, c25._table


def _load(root: Path, rel: str) -> dict[str, Any]:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _load_matrix(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return q27.load_matrix27(root), c26.load_matrix(root), yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Track 1 / Track 2：18 个慢周期候选的登记核对与 K_SLOW27
# --------------------------------------------------------------------------------------
def cell_spec27(matrix: Mapping[str, Any], name: str) -> tuple[dict[str, Any], bool]:
    """零重训格的登记项（Track 1 或 Track 2 的 mandatory_cells）→ ``(登记项, 是否 Track 1)``。"""
    for section, track1 in ((ce.P27_T1_SECTION, True), (ce.P27_T2_SECTION, False)):
        for item in matrix[section]["mandatory_cells"]:
            if str(item["id"]) == name:
                return dict(item), track1
    raise ValueError(f"矩阵 {ce.P27_T1_SECTION} / {ce.P27_T2_SECTION} 的 mandatory_cells 没有登记格 {name}")


def source_spec27(matrix: Mapping[str, Any], matrix26: Mapping[str, Any], source: str) -> dict[str, Any]:
    """一个预测源（运行名或 ``outputs/<运行名>``）的登记项：阶段二十七矩阵优先，否则是阶段二十六的慢周期运行。"""
    name = str(source).replace("\\", "/").rsplit("/", 1)[-1]
    mine = {str(item["id"]): item for item in matrix[ce.P27_T2_SECTION]["mandatory_runs"]}
    if name in mine:
        return dict(mine[name])
    spec, _ = c26.registered_run26(matrix26, name)
    return dict(spec)


def _tier_of(spec: Mapping[str, Any]) -> tuple[float, float, float]:
    return float(spec["entry_thresh"]), float(spec["exit_thresh"]), float(c23.TIER_DB03[2])


def check_ai_input27(root: Path, name: str, kind: str, matrix: Mapping[str, Any], matrix26: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 1 / Track 2 的一个候选（训练场 / 融合运行 / 零重训格）的登记核对（任何一项不符即报错）：窗口 / 阶段、集成组与成本档、逐档指标重算、
    账务恒等式、封存核验记录，另核配置快照里的登记键（标签跨度 / 清洗 / purge / strict_v2 / 统一 P0 基线 / 执行档 / 集成分组 / 折缓存 / 训练曲线）、
    融合的两个源、MLP 的单时点成本感知与代理温度，以及格的全部覆写键（信号模式 / 门槛 / 预测平滑 / D 路径 / R0_DEF）。"""
    label = f"{'格' if kind == 'cell' else '运行'} {name}"
    summary = ce.p27_load_candidate(root, matrix, name, kind)
    window = summary["window"]
    if summary.get("stage") != ce.P27_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P27_STAGE!r}")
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
    snapshot = root / (ce.P27_RUNS_DIR if kind == "cell" else AI_DIR) / name / "config_snapshot.yaml"
    flat = c20._flat(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["config"])  # 登记键核的是配置原文（与阶段二十三 / 二十四同一口径），不是解析后的参数
    source = str(summary.get("prediction_run") or name).replace("\\", "/").rsplit("/", 1)[-1]
    want: dict[str, Any] = {
        "run.name": source, "model.params.boundary_version": "strict_v2", "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT,
        "run.ensemble_groups": c23.ENSEMBLE, **{f"trading.{key}": True for key in c22.P0_SWITCHES}, "trading.execution_watch": True,
    }
    model_kind, blend = None, None
    if kind == "cell":
        spec, track1 = cell_spec27(matrix, name)
        registered_source = str(spec["source"]).replace("\\", "/").rsplit("/", 1)[-1]
        for attribute, value in (("path", "D"), ("mode", str(spec["regime"])), ("stride", 1), ("prediction_run", registered_source), ("signal_mode", str(spec["signal_mode"]))):
            if summary.get(attribute) != value:
                raise ValueError(f"{label} 汇总的 {attribute} 是 {summary.get(attribute)!r}，登记是 {value!r}")
        if summary.get("pred_ema_halflife_days") != spec.get("pred_ema_halflife_days"):
            raise ValueError(f"{label} 的预测平滑 {summary.get('pred_ema_halflife_days')!r} 不是登记的 {spec.get('pred_ema_halflife_days')!r}")
        if str(summary.get("rules_source")) != f"configs/indep_ai/{registered_source}.yaml":
            raise ValueError(f"{label} 的规则来源 {summary.get('rules_source')!r} 不是登记的来源运行配置")
        entry, exit_, deadband = (float(spec["entry_thresh"]), float(spec["exit_thresh"]), float(c23.TIER_DB03[2]))
        if (summary["tier"]["entry"], summary["tier"]["exit"], summary["tier"]["deadband"]) != (entry, exit_, deadband):
            raise ValueError(f"{label} 的执行档 {summary['tier']!r} 不是登记的 {(entry, exit_, deadband)}")
        switches, rules = summary["switches"], summary.get("rules") or {}
        if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != str(spec["signal_mode"]) or switches.get("weight_state_mode") != "mtm":
            raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是登记的）：{switches}")
        if float(rules.get("resize_fraction")) != float(spec["resize_fraction"]) or rules.get("regime_scale_mode") != str(spec["regime"]) or int(rules.get("regime_defillama_lag") or 0) != 1:
            raise ValueError(f"{label} 的 D 路径 / R0_DEF 规则 {({key: rules.get(key) for key in ('resize_fraction', 'regime_scale_mode', 'regime_defillama_lag')})!r} 与登记不符")
        run_spec = source_spec27(matrix, matrix26, registered_source)
        if int(spec["hold_hours"]) != int(run_spec["hold_hours"]):
            raise ValueError(f"{label} 登记的周期 {spec['hold_hours']} 与预测源 {registered_source} 的 {run_spec['hold_hours']} 不同")
    else:
        run_spec = source_spec27(matrix, matrix26, name)
        if str(run_spec["id"]) != name:
            raise ValueError(f"矩阵 {ce.P27_T2_SECTION}.mandatory_runs 没有登记 {name}")
        is_blend = kind == "blend"
        if is_blend != bool(run_spec.get("sources")):
            raise ValueError(f"{label} 的类别 {kind!r} 与登记（融合 = {bool(run_spec.get('sources'))}）不符")
        kind_model = "lgbm" if is_blend else str(run_spec["model"])
        want["model.kind"] = kind_model
        want["diagnostics.training_curves"] = True
        want["run.fold_cache"] = True
        entry, exit_, deadband = _tier_of(run_spec)
        want.update({"trading.entry_thresh": entry, "trading.exit_thresh": exit_, "trading.rebalance_deadband": deadband})
        if kind_model == "mlp_multitask":
            # 登记的「单时点 utc00」= 不写 trade_phases / select_by_trade 的默认单时点时间块成本感知路径（阶段二十六口径 K26-3），没有单独的键
            if flat.get("model.params.cost_aware.trade_phases") is not None or flat.get("model.params.cost_aware.select_by_trade") is not None:
                raise ValueError(f"{label} 的成本感知训练不是登记的单时点 utc00 路径（trade_phases / select_by_trade 应不写）")
            want["model.params.cost_aware.surrogate_tau"] = float(run_spec["surrogate_tau"])
            if int(summary.get("workers") or 1) != int(run_spec["workers"]):
                raise ValueError(f"{label} 的 workers 是 {summary.get('workers')!r}，登记是 {run_spec['workers']}")
        model_kind = kind_model
        if is_blend:
            block = summary.get("blend")
            landed_sources = block.get("sources") if isinstance(block, dict) else None
            sources = [str(item).replace("\\", "/").rsplit("/", 1)[-1] for item in run_spec["sources"]]
            if not isinstance(landed_sources, list) or [str(item.get("run_id")) for item in landed_sources] != sources:
                raise ValueError(f"{label} 的融合源 {landed_sources!r} 不是登记的 {sources}")
            blend = block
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
        "model": model.get("label") if isinstance(model, dict) else None, "model_kind": model_kind, "blend": blend,
        "n_features": model.get("n_features") if isinstance(model, dict) else None,
        # 执行档（与登记核对过的值）：落盘的 trigger.json 只给格写了执行档（训练场 / 融合运行的汇总没有顶层 rules，那里是 null），报告的门槛列从这里取
        "tier": {"entry": entry, "exit": exit_, "deadband": deadband},
    }


def slow_inputs27(root: Path, matrix: Mapping[str, Any], matrix26: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 1 / Track 2：K_SLOW27 的重算与落盘判定的逐项核对、18 个候选的登记核对。"""
    trigger = ce.p27_slow_trigger(root, matrix)
    order = ce.p27_candidate_order(matrix)
    landed = _load(root, f"{ce.P27_OUT_DIR}/{ce.P27_TRIGGER_FILE}")
    consistency = c26.trigger_consistency("K_SLOW27", landed, trigger, best_key="best")
    checks = {name: check_ai_input27(root, name, kind, matrix, matrix26, seals) for name, kind in order}
    return {"trigger": trigger, "landed_trigger": consistency, "checks": checks, "order": [list(item) for item in order], "out_dir": ce.P27_OUT_DIR}


def _horizon_facts(root: Path, name: str, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场训练场的周期定律各列（跨集成组中位数）：RankIC / ICIR / 残差 RMSE 来自 ``diagnostics.global``，换手与各档净夏普来自基准档回放。"""
    summary = _load(root, f"{AI_DIR}/{name}/summary.json")
    if summary.get("smoke") is not False or c22._day(summary["window"]["oos_end"]) != c9.P13_DEV_END:
        raise ValueError(f"{name} 不是开发验证窗内的正式运行（smoke {summary.get('smoke')!r}，右端 {summary['window']['oos_end']}）")
    units = list(GROUPS)
    if list(summary["runs"]) != units:
        raise ValueError(f"{name} 的集成组 {list(summary['runs'])} 不是 {units}")
    global_blocks = [summary["runs"][unit]["diagnostics"]["global"] for unit in units]
    flat = c20._flat(yaml.safe_load((root / AI_DIR / name / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"])
    tags = [str(tag) for tag in summary["cost"]["order"]]
    seals.append(c22._seal_record(f"周期定律 {name}", summary["window"]["oos_end"], [
        (f"{name} 的 {unit} 组 {tag} 档", summary["runs"][unit]["levels"][tag]["daily_dates"], summary["runs"][unit]["levels"][tag]["daily_returns"],
         summary["runs"][unit]["levels"][tag]["metrics"].get("total_return"))
        for unit in units for tag in tags
    ]))
    return {
        "run_id": name, "hold_hours": int(flat["window.hold_hours"]), "n_features": (summary.get("model") or {}).get("n_features"),
        "signal_mode": flat.get("trading.signal_mode"), "entry_thresh": flat.get("trading.entry_thresh"), "exit_thresh": flat.get("trading.exit_thresh"),
        "rank_ic": c24._median([block["rank_ic"]["mean_rank_ic"] for block in global_blocks]),
        "icir": c24._median([block["rank_ic"]["icir"] for block in global_blocks]),
        "rmse_residual": c24._median([block["rmse_residual"] for block in global_blocks]),
        "ann_turnover": ce.p25_turnover(summary, BASE_TAG),
        "sharpe_008": ce.p25_median_sharpe(summary, BASE_TAG), "sharpe_015": ce.p25_median_sharpe(summary, STRESS_TAG),
        "sharpe_maker": ce.p25_median_sharpe(summary, MAKER_TAG) if MAKER_TAG in tags else None,
        "abs_corr_vs_regime_d": ce.p25_abs_corr_vs_regime_d(root, summary, BASE_TAG),
        "recent10_sharpe_008": ce.p25_recent_sharpe(summary, BASE_TAG, start=ce.P27_RECENT_START),
    }


def horizon_rows27(root: Path, seals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """「周期定律总表」：4H → 336H 逐周期一行（只描述；各周期的执行档随周期对齐，见每行的门槛）。任务书第 0 节引用的 RankIC 序列在有融合场的周期上取的是
    融合运行（24H / 72H / 168H），这里沿用它作主干（``primary``），另列同周期的 LightGBM 训练场作对照；引用值与重算值逐项核对、如实披露。"""
    rows = []
    for hours, name, features, label, primary in HORIZON_FAMILY:
        row = _horizon_facts(root, name, seals)
        if row["hold_hours"] != hours:
            raise ValueError(f"周期定律总表：{name} 的标签跨度 {row['hold_hours']} 不是 {hours}")
        row.update(features=features, label=label, primary=primary)
        if primary and hours in HORIZON_BOOK:
            row["quoted_rank_ic"] = HORIZON_BOOK[hours]
            row["quoted_consistent"] = c26.quoted_match(row["rank_ic"], HORIZON_BOOK[hours])
        rows.append(row)
    return rows


def _ai_views(root: Path, name: str, tag: str) -> dict[str, Any]:
    """一场训练场在某一档上供配对 Bootstrap 用的视图（各集成组的 (日期, 日收益)）。"""
    summary = _load(root, f"{AI_DIR}/{name}/summary.json")
    return {"groups": list(GROUPS), "daily": {unit: ([str(day) for day in summary["runs"][unit]["levels"][tag]["daily_dates"]], [float(v) for v in summary["runs"][unit]["levels"][tag]["daily_returns"]]) for unit in GROUPS}}


def mlp_contrast27(root: Path, left: str, right: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """``p27_h168_mlp_scaled``（量纲对齐训练）对 ``p26_h168_mlp_28``（24H 门槛训练）：净夏普 / 累计净收益的配对 Bootstrap（10 天循环区块），
    换手与种子组极差只报点估计（它们不是可由日收益逐样本重算的统计量）。"""
    out: dict[str, Any] = {"left": left, "right": right, "levels": {}}
    weights = {left: 1.0, right: -1.0}
    for tag in (BASE_TAG, STRESS_TAG):
        views = {name: _ai_views(root, name, tag) for name in (left, right)}
        out[tag] = {metric: c20.paired_contrast(views, weights, metric=metric, start=None, boot=dict(settings), cache={}) for metric in ("sharpe", "total_return")}
    for name in (left, right):
        summary = _load(root, f"{AI_DIR}/{name}/summary.json")
        out["levels"][name] = {
            "sharpe_008": ce.p25_median_sharpe(summary, BASE_TAG), "sharpe_015": ce.p25_median_sharpe(summary, STRESS_TAG),
            "group_sharpes_008": {unit: summary["runs"][unit]["levels"][BASE_TAG]["metrics"]["sharpe"] for unit in GROUPS},
            "seed_range_008": ce.p25_seed_range(summary, BASE_TAG), "ann_turnover": ce.p25_turnover(summary, BASE_TAG),
            "recent10_sharpe_008": ce.p25_recent_sharpe(summary, BASE_TAG, start=ce.P27_RECENT_START),
            "total_return_008": c24._median([summary["runs"][unit]["levels"][BASE_TAG]["metrics"]["total_return"] for unit in GROUPS]),
            "elapsed_sec": summary.get("elapsed_sec"),
        }
    for key in ("sharpe_008", "sharpe_015", "seed_range_008", "ann_turnover", "recent10_sharpe_008"):
        out[f"delta_{key}"] = out["levels"][left][key] - out["levels"][right][key]
    return out


# --------------------------------------------------------------------------------------
# Track 3：机会型 Carry 副档的三场联合运行与 K_CARRY_IDLE
# --------------------------------------------------------------------------------------
def carry_trigger_consistency(landed: Mapping[str, Any] | None, recomputed: Mapping[str, Any]) -> dict[str, Any]:
    """落盘的 ``K_CARRY_IDLE`` 与重算的逐项核对：过线与否、四条判据、两场的读数。"""
    if landed is None:
        raise FileNotFoundError("K_CARRY_IDLE 的触发判定尚未落盘")
    checks = {
        "passed": landed["passed"] == recomputed["passed"], "checks": landed["checks"] == recomputed["checks"],
        "recent": landed["recent"] == recomputed["recent"], "five_year": landed["five_year"] == recomputed["five_year"],
        "thresholds": landed["thresholds"] == recomputed["thresholds"],
    }
    return {"gate": "K_CARRY_IDLE", "consistent": all(checks.values()), "checks": checks, "landed_passed": landed["passed"]}


def build_carry_idle_trigger(root: Path, matrix: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Track 3 的一步：两场联合运行落盘之后重算 K_CARRY_IDLE（只读汇总；不写文件）。"""
    matrix = q27.load_matrix27(root) if matrix is None else matrix
    return q27.carry_idle_trigger(_load(root, f"{JOINT_DIR}/{CARRY_IDLE}/summary.json"), _load(root, f"{JOINT_DIR}/{CARRY_IDLE_5Y}/summary.json"), matrix)


def carry_idle_inputs27(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Track 3：K_CARRY_IDLE 的重算与落盘判定的逐项核对（只读两场联合运行的汇总）。"""
    trigger = build_carry_idle_trigger(root, matrix)
    landed = _load(root, f"{OUT_DIR}/{CARRY_IDLE_TRIGGER}")
    return {"trigger": trigger, "landed_trigger": carry_trigger_consistency(landed, trigger), "out_dir": OUT_DIR}


def write_carry_idle_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """K_CARRY_IDLE 的触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / OUT_DIR / CARRY_IDLE_TRIGGER
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path.as_posix()} 已经存在：触发判定只写一次")
    text = json.dumps(trigger, ensure_ascii=False, indent=1) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------------------
# Track 4：条件触发的双周期 Q_v3、晋级门禁与容量审计
# --------------------------------------------------------------------------------------
def q3_plan27(passed: Mapping[str, bool], classic_recent: Sequence[str], best_classic: str | None) -> list[str]:
    """条件运行的机械清单（登记第 5 节）：``K_SLOW27`` 过线 → 两场双周期；``K_SLOW27`` 与 ``K_CARRY_IDLE`` 都过线 → 合体场；
    存在任一近期窗 Classic ``Q_v3`` 场（含必跑的机会型 Carry）→ 胜出候选的触价 Maker 核验；且胜出者不是机会型 Carry 场 → 另跑 5 年窗。"""
    slow = bool(passed["K_SLOW27"])
    any_classic = bool(classic_recent)
    want = {
        DUAL_05: slow, DUAL_075: slow, Q3_FULL: slow and bool(passed["K_CARRY_IDLE"]), Q3_MK: any_classic,
        Q3_5Y: any_classic and best_classic != CARRY_IDLE,
    }
    return [name for name in (DUAL_05, DUAL_075, Q3_FULL, Q3_MK, Q3_5Y) if want[name]]


def best_classic_q3_27(recent_sharpes: Mapping[str, float | None]) -> str | None:
    """近期窗 Classic ``Q_v3`` 场里 ``0.08%`` 档跨组中位净夏普最高的一场（同分取登记顺序靠前；不含 ``_ro`` / ``_mk``）。"""
    order = [run_id for run_id in CLASSIC_RECENT if run_id in recent_sharpes and recent_sharpes[run_id] is not None]
    return max(order, key=lambda run_id: (recent_sharpes[run_id], -order.index(run_id))) if order else None


def _idle_carry_rules(matrix: Mapping[str, Any]) -> dict[str, Any]:
    idle = matrix["track3_idle_carry"]["idle_tier_params"]
    return {**CARRY_BASE, **{key: float(idle[key]) for key in q27.IDLE_KEYS}}


def joint_specs27(
    matrix: Mapping[str, Any], matrix24: Mapping[str, Any], plan: Sequence[str], best_classic: str | None, slow_best: Mapping[str, Any] | None,
    best_dual: str | None = None,
) -> dict[str, dict[str, Any]]:
    """阶段二十七每一场联合运行的登记（窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / Carry 段 / 扩展腿 / 质押折算）：Track 3 三场必跑 + 条件触发的
    Track 4。全部以 ``p24_q_regd_10_net`` 为模板（阶段二十四的登记核对沿用）。``best_dual`` 是合体场沿用的双周期配比（两场双周期里近期 ``0.08%``
    档跨组中位净夏普较高的一场）。"""
    base24 = c24.joint_expectations(matrix24)
    v2 = base24[BASELINE_RECENT]
    dual_plans = [name for name in (DUAL_05, DUAL_075) if name in plan]
    if any(name in plan for name in (*dual_plans, Q3_FULL)) and slow_best is None:
        raise ValueError("双周期 Q_v3 触发了，但没有 Slow_best 的登记")
    slow_leg = (("slow_ai", str(slow_best["source"])),) if slow_best is not None else ()
    spec: dict[str, dict[str, Any]] = {
        CARRY_IDLE: {**v2, "window": "recent", "conditional": False, "carry_rules": _idle_carry_rules(matrix), "extra_legs": (), "spot_collateral": 0.0, "budget_name": "1.00x"},
        CARRY_IDLE_5Y: {**v2, "window": "five_year", "conditional": False, "maker": qp.BAR_TOUCH, "carry_rules": _idle_carry_rules(matrix), "extra_legs": (), "spot_collateral": 0.0, "budget_name": "1.00x"},
        CARRY_PM75: {**v2, "window": "recent", "conditional": False, "carry_rules": CARRY_BEST10, "extra_legs": (), "spot_collateral": 0.75, "budget_name": "1.00x", "read_only": True},
    }
    for name, budget, label in ((DUAL_05, MAIN_BUDGET, "1.00x"), (DUAL_075, MAIN_BUDGET_075, "0.75x")):
        if name in plan:
            spec[name] = {**v2, "budget": budget, "window": "recent", "conditional": True, "carry_rules": CARRY_BASE, "extra_legs": slow_leg, "spot_collateral": 0.0, "budget_name": label}
    if Q3_FULL in plan:
        if best_dual is None or best_dual not in dual_plans:
            raise ValueError(f"合体场 {Q3_FULL} 触发了，但 best_dual_ai {best_dual!r} 不在已触发的双周期场 {dual_plans} 里")
        spec[Q3_FULL] = {
            **v2, "budget": MAIN_BUDGET if best_dual == DUAL_05 else MAIN_BUDGET_075, "budget_name": "1.00x" if best_dual == DUAL_05 else "0.75x",
            "window": "recent", "conditional": True, "carry_rules": _idle_carry_rules(matrix), "extra_legs": slow_leg, "spot_collateral": 0.0,
        }
    if best_classic is not None:
        if best_classic not in spec:
            raise ValueError(f"胜出的近期窗 Classic Q_v3 {best_classic!r} 没有登记")
        spec[Q3_MK] = {**spec[best_classic], "maker": qp.BAR_TOUCH, "window": "recent", "conditional": True}
        if Q3_5Y in plan:
            spec[Q3_5Y] = {**spec[best_classic], "window": "five_year", "maker": qp.BAR_TOUCH, "conditional": True}
    conditional = sorted(run_id for run_id, item in spec.items() if item["conditional"])
    if conditional != sorted(plan):
        raise ValueError(f"条件触发的联合运行登记 {conditional} 与触发清单 {sorted(plan)} 不符")
    return spec


def check_joint_run27(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], slow_best: Mapping[str, Any] | None, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场阶段二十七联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口与折号、AI 源与规则、预算档、轧差与 Maker 模型的披露、配置快照里的
    保证金警戒 / Carry 段（主档 + 机会型副档）/ 质押折算 / 扩展腿、逐组逐档的指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    window_spec = c26.WINDOWS[str(spec["window"])]
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P27 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十七联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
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
    if (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])) != c23.TIER_DB03:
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
    ratio = float(spec.get("spot_collateral") or 0.0)
    if (summary.get("spot_collateral_ratio") is not None) is not (ratio != 0.0):
        raise ValueError(f"{label} 的统一保证金参考披露{'有' if summary.get('spot_collateral_ratio') is not None else '没有'}，登记的是 spot_collateral_ratio = {ratio}")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))
    resolved = snapshot["resolved"]
    if bool(resolved.get("internal_netting", False)) is not bool(spec["netting"]) or resolved.get("maker_fill_model", qp.MAKER_IDEAL) != spec["maker"]:
        raise ValueError(f"{label} 的配置快照里轧差 / Maker 撮合模型的登记与登记不符")
    if not c24._close(resolved.get("spot_collateral_ratio", 0.0), ratio, 1e-12) or (resolved["carry"]["rules"].get("idle_entry_ann_fund") is None) is not (not _has_idle(spec["carry_rules"])):
        raise ValueError(f"{label} 的配置快照里质押折算 / 机会型副档的登记与登记不符")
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
    for name, source in spec.get("extra_legs") or ():
        leg = summary["extra_ai_legs"][name]
        if not str(leg.get("source", "")).replace("\\", "/").endswith(source) or str(leg.get("budget")) != "0.50x":
            raise ValueError(f"{label} 的扩展 AI 腿 {name} 的来源 / 预算 {leg.get('source')!r} / {leg.get('budget')!r} 与登记不符")
        if any(not c24._close(leg["budget_values"].get(key), value, 1e-12) for key, value in SLOW_BUDGET.items()):
            raise ValueError(f"{label} 的扩展 AI 腿 {name} 的预算键 {leg['budget_values']} 不是 0.50x 档")
        resolved_leg = next(item for item in resolved.get("extra_ai_legs") or [] if item.get("name") == name)
        leg_trading = resolved_leg["trading"]
        if slow_best is None:
            raise ValueError(f"{label} 挂了扩展 AI 腿但没有 Slow_best 的登记可核")
        want_leg = {  # Slow_best 的规则 + 0.50× 预算（口径 K27-11）：格带自己的 D 路径 / Regime 覆写键，训练场 / 融合运行就是它自己的交易规则
            "signal_mode": slow_best["signal_mode"], "entry_thresh": slow_best["tier"]["entry"], "exit_thresh": slow_best["tier"]["exit"],
            "pred_ema_halflife_days": slow_best["pred_ema_halflife_days"], "resize_fraction": 0.5 if str(slow_best.get("path") or "A") == "D" else None,
            "regime_scale_mode": str(slow_best.get("mode") or "off"), "decision_hours": 24, "weight_state_mode": "mtm", **SLOW_BUDGET,
        }
        wrong = {key: (leg_trading.get(key), value) for key, value in want_leg.items() if leg_trading.get(key) != value}
        if wrong:
            raise ValueError(f"{label} 的扩展 AI 腿 {name} 的交易规则与「Slow_best 的规则 + 0.50× 预算」不符：{wrong}")
        if int(resolved_leg["window"]["hold_hours"]) == 24:
            raise ValueError(f"{label} 的扩展 AI 腿 {name} 的预测跨度必须不同于主腿的 24H")
    identity = netting_error = 0.0
    netting_tol: list[float] = []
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
                tol = qp.netting_identity_tol(int(window["n_days"]) * 24, 1.0 + float(block["metrics"]["total_return"]))
                netting_error, netting_tol = max(netting_error, error), [*netting_tol, tol]
                if error > tol:
                    raise ValueError(f"{name} 的轧差恒等式最大误差 {error:.3e} 超过 {tol:.3e}（口径 K26-17）")
    if identity > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的四支柱账务恒等式最大误差 {identity:.3e} 超过 {c24.IDENTITY_TOL:.0e}")
    if netting is not None and netting_error > max(netting_tol):
        raise ValueError(f"{label} 的轧差恒等式最大误差 {netting_error:.3e} 超过 {max(netting_tol):.3e}")
    for leg_name, leg in (summary.get("extra_ai_legs") or {}).items():
        if float(leg.get("identity_error") or 0.0) > c24.IDENTITY_TOL:
            raise ValueError(f"{label} 的扩展 AI 腿 {leg_name} 账务恒等式误差超过 {c24.IDENTITY_TOL:.0e}")
    seals.append(c26.seal_record26(label, window["oos_end"], [
        (f"{label} 的 {unit} 组 {tag} 档", summary["groups"][unit]["levels"][tag]["daily"]["dates"], summary["groups"][unit]["levels"][tag]["daily"]["returns"],
         summary["groups"][unit]["levels"][tag]["metrics"]["total_return"])
        for unit in GROUPS for tag in LEVEL_TAGS
    ], window_spec["calendar"]))
    for tag in LEVEL_TAGS:
        for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown"):
            if not c24._close(summary["aggregate"]["levels"][tag][key]["median"], c24._median([summary["groups"][unit]["levels"][tag]["metrics"][key] for unit in GROUPS]), 1e-12):
                raise ValueError(f"{label} 的 {tag} 档 {key} 跨组中位数与逐组不符")
    counts = (summary.get("counts") or {}).get("carry") or {}
    return {
        "identity": identity, "netting_identity": None if netting is None else netting_error, "n_verified": verified,
        "netting_identity_tol": None if netting is None else {"min": min(netting_tol), "max": max(netting_tol), "registered": float(c24.NETTING_TOL)},
        "ai_source": spec["ai_sources"][0], "ai_rules": spec["ai_rules"], "budget": spec["budget_name"], "netting": bool(spec["netting"]),
        "maker": spec["maker"], "n_days": int(window["n_days"]), "window": str(spec["window"]), "extra_legs": landed_legs,
        "carry_rules": want_carry, "spot_collateral_ratio": ratio, "carry_counts": dict(counts), "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"),
    }


def _has_idle(carry_rules: Mapping[str, Any]) -> bool:
    return "idle_entry_ann_fund" in carry_rules


def q_v3_promotion27(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], five_year: Mapping[str, Mapping[str, Any]], candidates: Sequence[str], *, best_q3: str | None,
    limits: Mapping[str, Any], gate_1: str, sealed: bool, maker_run: Mapping[str, str], five_run: Mapping[str, str], accounts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """``Q_v3`` 的五条晋级门禁（登记第 3.5 节，纯函数；口径 K27-13）。近期指标取基准档 ``0.08%`` 跨组中位数；卡玛 = 年化收益 ÷ |日线最大回撤|；
    ⑤ 的最低保证金率与降杠杆触发取中位集成组（净夏普居中的那一组）的账块 ``accounts[运行]``（``summary["account"]``，不是跨组中位数）；
    ③ 的触价 Maker 档与 ④ 的 5 年窗只对有对应衍生场的候选判定（``maker_run`` / ``five_run``：候选 → 衍生场），其余记「不可判定」、不记通过。
    ④ 的 5 年全期门槛取登记的绝对值，早期段门槛 = 基线早期段净夏普 − 登记的允许退步。"""
    def margin_block(run_id: str) -> tuple[float | None, float | None]:
        block = accounts[run_id]
        return block.get("min_margin_ratio"), block.get("deleverage_n_triggers")

    baseline_early = five_year[BASELINE_5Y]["segments"][BASE_TAG]["early_era"]["sharpe"]
    early_floor = baseline_early - float(limits["early_era_sharpe_drop_max"])
    out: dict[str, Any] = {
        "thresholds": {**dict(limits), "early_era_sharpe_floor": early_floor}, "gate_1": gate_1, "sealed": sealed, "best_q3": best_q3, "candidates": {}, "passed_all": [],
    }
    for run_id in candidates:
        view, stress = by_tag[BASE_TAG][run_id], by_tag[STRESS_TAG][run_id]
        margin, triggers = margin_block(run_id)
        drawdown = abs(float(view["max_drawdown"])) if view["max_drawdown"] is not None else None
        calmar = None if view["ann_return"] is None or not drawdown else float(view["ann_return"]) / drawdown
        base = by_tag[BASE_TAG][BASELINE_RECENT]
        base_drawdown = abs(float(base["max_drawdown"]))
        base_calmar = float(base["ann_return"]) / base_drawdown
        alt = limits["recent_mdd_better_than_or_calmar_jump"]
        maker = by_tag[MAKER_TAG].get(maker_run[run_id]) if run_id in maker_run else None
        five = five_year.get(five_run[run_id]) if run_id in five_run else None
        checks: dict[str, Any] = {
            "a": {"sharpe": view["sharpe"], "ann_return": view["ann_return"],
                  "passed": view["sharpe"] is not None and float(view["sharpe"]) > float(limits["recent_sharpe_008_strictly_above"])
                  and view["ann_return"] is not None and float(view["ann_return"]) >= float(limits["recent_ann_return_min"])},
            "b": {"max_drawdown": view["max_drawdown"], "calmar": calmar, "baseline_calmar": base_calmar, "calmar_gain": None if calmar is None else calmar - base_calmar,
                  "passed": drawdown is not None and (drawdown < float(alt["mdd_target"]) or (
                      calmar is not None and calmar - base_calmar >= float(alt["alt_calmar_gain_min"]) and drawdown <= float(alt["alt_mdd_cap"])))},
            "c": {"sharpe_015": stress["sharpe"], "touch_maker_sharpe": None if maker is None else maker["sharpe"], "maker_run": maker_run.get(run_id),
                  "passed": stress["sharpe"] is not None and float(stress["sharpe"]) >= float(limits["recent_sharpe_015_min"])
                  and maker is not None and maker["sharpe"] is not None and float(maker["sharpe"]) >= float(limits["recent_touch_maker_sharpe_min"]),
                  "determinable": maker is not None},
            "d": {"passed": five is not None and five["segments"][BASE_TAG]["full_5y"]["sharpe"] >= float(limits["full_5y_sharpe_008_min"])
                  and five["segments"][BASE_TAG]["early_era"]["sharpe"] >= early_floor,
                  "determinable": five is not None, "five_run": five_run.get(run_id),
                  **({} if five is None else {
                      "full_5y_sharpe": five["segments"][BASE_TAG]["full_5y"]["sharpe"], "baseline_full_5y_sharpe": five_year[BASELINE_5Y]["segments"][BASE_TAG]["full_5y"]["sharpe"],
                      "early_sharpe": five["segments"][BASE_TAG]["early_era"]["sharpe"], "baseline_early_sharpe": baseline_early})},
            "e": {"min_margin_ratio": margin, "n_deleverage_triggers": triggers, "gate_1": gate_1, "sealed": sealed,
                  "passed": margin is not None and float(margin) >= float(limits["min_margin_ratio_floor"]) and triggers is not None
                  and float(triggers) <= float(limits["max_deleverage_triggers_recent"]) and gate_1 == "passed" and sealed},
        }
        failed = [key for key in checks if not checks[key]["passed"]]
        out["candidates"][run_id] = {
            "checks": checks, "n_passed": len(checks) - len(failed), "passed": not failed, "failed": failed,
            "undeterminable": [key for key in ("c", "d") if not checks[key]["determinable"]],
            "recent_sharpe_008": view["sharpe"], "recent_ann_return": view["ann_return"], "recent_max_drawdown": view["max_drawdown"],
        }
        if not failed:
            out["passed_all"].append({"run_id": run_id, "recent_sharpe_008": view["sharpe"]})
    return out


PROMOTION_ITEMS: tuple[tuple[str, str], ...] = (
    ("a", "① 近期 0.08% 档跨组中位净夏普 > 2.309 且年化收益 ≥ 42.68%"),
    ("b", "② 近期日线最大回撤浅于 -11.73%（或卡玛提升 ≥ +0.30 且最大回撤 ≤ 12.0%）"),
    ("c", "③ 近期 0.15% 档净夏普 ≥ 2.041 且 1H 触价 Maker 档 ≥ 2.375（只对有 _mk 衍生场的候选判定）"),
    ("d", "④ 5 年全期 0.08% 档净夏普 ≥ 1.996 且早期段（21-03 ~ 23-11）不退步超过 0.05（只对有 5 年窗衍生场的候选判定）"),
    ("e", "⑤ 最低保证金率 ≥ 35%、近期降杠杆触发 ≤ 6 次、游离 HEAD Gate 1 v4 干净通过且封存核验零越界"),
)


# --------------------------------------------------------------------------------------
# 横向对比：读入与核对 → 首页四问（``comparison.md`` / ``comparison.json``）
# --------------------------------------------------------------------------------------
def build_p27_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十七横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    两个触发判定落盘的与重算的逐项比对；条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝。``scan``（DSR 的试验池扫描）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix, matrix26, matrix24 = _load_matrix(root)
    matrix_boot = matrix["promotion_gates_q_v3_dev_only"].get("bootstrap") or {}
    if boot is None and (  # 正式报告（没有注入设置）的 Bootstrap 必须与矩阵登记同值；测试注入的小样本除外
        (int(matrix_boot.get("block_days", 0)), int(matrix_boot.get("resamples", 0)), int(matrix_boot.get("seed", 0))) != (settings["block_days"], settings["n_boot"], settings["seed"])
        or abs(float(matrix_boot.get("ci_level", 0.0)) - settings["confidence"]) > 1e-12
    ):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")
    seals: list[dict[str, Any]] = []
    cache: dict[Any, Any] = {}

    # Track 1 / Track 2：18 个候选的登记核对与 K_SLOW27（落盘的与重算的逐项比对）
    slow = slow_inputs27(root, matrix, matrix26, seals)
    slow["sources"] = source_rows27(root, SOURCE_RUNS, seals)  # Track 1 八个格的三个预测源（阶段二十六已入库）
    slow_consistency = slow["landed_trigger"]
    # Track 3：K_CARRY_IDLE
    carry = carry_idle_inputs27(root, matrix)
    carry_consistency = carry["landed_trigger"]
    consistencies = {"K_SLOW27": slow_consistency, "K_CARRY_IDLE": carry_consistency}
    drifted = [f"{gate}（{'、'.join(key for key, same in item['checks'].items() if not same)}）" for gate, item in consistencies.items() if not item["consistent"]]
    if drifted:
        raise ValueError(f"落盘的触发判定与按落盘汇总重算的不一致（过线与否 / 候选清单 / 逐候选判据 / 胜出者 / 读数）：{'；'.join(drifted)}")

    # Track 3 / Track 4：三场必跑 + 条件触发的 Q_v3（未触发却落了盘、达触发却没跑齐，都拒绝）
    passed = {"K_SLOW27": bool(slow["trigger"]["passed"]), "K_CARRY_IDLE": bool(carry["trigger"]["passed"])}
    mandatory = [CARRY_IDLE, CARRY_IDLE_5Y, CARRY_PM75]
    for run_id in mandatory:
        if not (root / JOINT_DIR / run_id / "summary.json").is_file():
            raise FileNotFoundError(f"Track 3 的必跑联合运行 {run_id} 尚未落盘")
    conditional_landed = sorted(path.name for path in (root / JOINT_DIR).glob("p27_q3_*") if path.is_dir() and path.name not in mandatory)
    classic_landed = [run_id for run_id in CLASSIC_RECENT if run_id == CARRY_IDLE or run_id in conditional_landed]
    recent_sharpes = {
        run_id: c24._median([_load(root, f"{JOINT_DIR}/{run_id}/summary.json")["groups"][unit]["levels"][BASE_TAG]["metrics"].get("sharpe") for unit in GROUPS])
        for run_id in classic_landed
    }
    best_q3 = best_classic_q3_27(recent_sharpes)
    plan = q3_plan27(passed, classic_landed, best_q3)
    if conditional_landed != sorted(plan):
        raise FileNotFoundError(
            f"Q_v3 联合运行的落盘与触发判定不符：已落盘 {conditional_landed}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）"
        )
    slow_best = slow["trigger"]["best"] if passed["K_SLOW27"] else None
    dual = [run_id for run_id in (DUAL_05, DUAL_075) if run_id in conditional_landed]
    best_dual = max(dual, key=lambda run_id: (recent_sharpes[run_id], -dual.index(run_id))) if dual else None
    specs = joint_specs27(matrix, matrix24, plan, best_q3, slow_best, best_dual)
    expected24 = c24.joint_expectations(matrix24)
    matrix24_spec = {BASELINE_RECENT: expected24[BASELINE_RECENT], BASELINE_RECENT_MK: expected24[BASELINE_RECENT_MK]}
    landed26 = sorted(path.name for path in (root / JOINT_DIR).glob("p26_q3_*") if path.is_dir())
    refs26 = c26.joint_specs26(matrix26, matrix24, landed26, c26.Q3_RECENT[0] if c26.Q3_RECENT[0] in landed26 else None, slow_source=None)
    references = [BASELINE_5Y, CARRY10_RECENT, CARRY10_5Y]
    all_runs = [*matrix24_spec, *references, *specs]
    summaries = {run_id: _load(root, f"{JOINT_DIR}/{run_id}/summary.json") for run_id in all_runs}
    joint_checks: dict[str, Any] = {run_id: c24.check_joint_run(root, run_id, matrix24_spec[run_id], summaries[run_id], seals) for run_id in matrix24_spec}
    joint_checks.update({run_id: c26.check_joint_run26(root, run_id, refs26[run_id], summaries[run_id], seals) for run_id in references})
    joint_checks.update({run_id: check_joint_run27(root, run_id, specs[run_id], summaries[run_id], slow_best, seals) for run_id in specs})
    for block in joint_checks.values():  # 阶段二十四的核对块不带逐档上限：两场基线都在近期窗上，上限就是注册常数（口径 K26-17）；阶段二十六 / 二十七的块自带按窗口与期末权益放大的逐档上限，不覆盖
        if block.get("netting_identity") is not None and block.get("netting_identity_tol") is None:
            block["netting_identity_tol"] = {"min": qp.NETTING_TOL, "max": qp.NETTING_TOL, "registered": float(qp.NETTING_TOL)}
    by_tag: dict[str, dict[str, Any]] = {tag: {run_id: c24.joint_view(summaries[run_id], tag) for run_id in all_runs} for tag in JOINT_TAGS}
    accounts = {run_id: {key: summaries[run_id]["account"].get(key) for key in ACCOUNT_KEYS} for run_id in all_runs}  # 中位集成组基准档账块
    pillars_mid = {run_id: {key: summaries[run_id]["pillars"].get(key) for key in c24.PILLAR_KEYS} for run_id in all_runs}  # 中位集成组基准档的逐支柱净损益（与登记追加 1 的表同一个读数）
    if best_q3 is not None and Q3_MK in specs:
        identical = c24.taker_tiers_identical(summaries[Q3_MK], summaries[best_q3])
        if not identical["equal"]:
            raise ValueError(f"{Q3_MK} 的四个 Taker 档与 {best_q3} 不逐位相同（触价模型只在 Maker 档生效）")
    else:
        identical = None
    five_runs = [run_id for run_id in (BASELINE_5Y, CARRY10_5Y, CARRY_IDLE_5Y, Q3_5Y) if run_id in summaries]
    five_year: dict[str, dict[str, Any]] = {}
    for run_id in five_runs:
        segments: dict[str, Any] = {}
        for tag in JOINT_TAGS:
            segments[tag] = c26.run_segments(by_tag[tag][run_id]["daily"], SEGMENTS27)
        five_year[run_id] = {"segments": segments, "slices": {name: c26.run_segments(by_tag[BASE_TAG][run_id]["daily"], [(name, start, end, 0)])[name] for name, start, end in c9.P13_CRASHES}}
        if int(c24._median([segments[BASE_TAG]["early_era"]["groups"][unit]["n_days"] for unit in GROUPS])) != int(SEGMENTS27[0][3]) or int(segments[BASE_TAG]["recent_era"]["n_days"]) != int(SEGMENTS27[1][3]):
            raise ValueError(f"{run_id} 的早期 / 近期段天数不是登记的 {SEGMENTS27[0][3]} / {SEGMENTS27[1][3]} 天")

    # 登记对照的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）
    early_end = SEGMENTS27[0][2]
    spans: dict[str, dict[str, dict[str, Any]]] = {
        "full_5y": {tag: {run_id: by_tag[tag][run_id] for run_id in five_runs} for tag in JOINT_TAGS},
        "early_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, end=early_end) for run_id in five_runs} for tag in JOINT_TAGS},
        "recent_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, start=RECENT) for run_id in five_runs} for tag in JOINT_TAGS},
    }
    recent_candidates = [run_id for run_id in classic_landed]
    contrasts: dict[str, dict[str, float]] = {f"{run_id} − {BASELINE_RECENT}": {run_id: 1.0, BASELINE_RECENT: -1.0} for run_id in recent_candidates}
    contrasts[f"{CARRY_IDLE} − {CARRY10_RECENT}"] = {CARRY_IDLE: 1.0, CARRY10_RECENT: -1.0}
    contrasts[f"{CARRY_PM75} − {CARRY10_RECENT}（只读参考，不进主榜）"] = {CARRY_PM75: 1.0, CARRY10_RECENT: -1.0}
    bootstrap: dict[str, Any] = {name: c26._contrast_entry(by_tag, weights, settings, JOINT_TAGS, cache, "recent") for name, weights in contrasts.items()}
    if Q3_MK in specs:
        bootstrap[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = c26._contrast_entry(
            by_tag, {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}, settings, (MAKER_TAG,), cache, "recent_mk"
        )
    five_contrasts: dict[str, dict[str, float]] = {
        f"{CARRY_IDLE_5Y} − {BASELINE_5Y}": {CARRY_IDLE_5Y: 1.0, BASELINE_5Y: -1.0}, f"{CARRY_IDLE_5Y} − {CARRY10_5Y}": {CARRY_IDLE_5Y: 1.0, CARRY10_5Y: -1.0},
    }
    if Q3_5Y in summaries:
        five_contrasts[f"{Q3_5Y} − {BASELINE_5Y}"] = {Q3_5Y: 1.0, BASELINE_5Y: -1.0}
    bootstrap_five = {name: {span: c26._contrast_entry(spans[span], weights, settings, JOINT_TAGS, cache, span) for span in ("full_5y", "early_era", "recent_era")} for name, weights in five_contrasts.items()}

    horizon = horizon_rows27(root, seals)  # 周期定律总表的各场也各留一份封存核验记录
    # 封存核验：每一份进入报告的输入都留有核验记录（18 个候选 + 周期定律总表的各行 + 联合运行）
    expected_inputs = len(slow["order"]) + len(SOURCE_RUNS) + len(HORIZON_FAMILY) + len(all_runs)
    seal = c22.seal_verdict(seals, expected_inputs)
    baseline_view = by_tag[BASE_TAG][BASELINE_RECENT]
    got_book = {
        "recent_sharpe_008": baseline_view["sharpe"], "recent_ann_return": baseline_view["ann_return"], "recent_mdd": abs(float(baseline_view["max_drawdown"])),
        "recent_sharpe_015": by_tag[STRESS_TAG][BASELINE_RECENT]["sharpe"], "recent_touch_maker_sharpe": by_tag[MAKER_TAG][BASELINE_RECENT_MK]["sharpe"],
        "five_year_sharpe_008": five_year[BASELINE_5Y]["segments"][BASE_TAG]["full_5y"]["sharpe"], "five_year_early_sharpe": five_year[BASELINE_5Y]["segments"][BASE_TAG]["early_era"]["sharpe"],
    }
    book_check = c26.book_check26(got_book, BASELINE_BOOK)  # 任务书引用值与重算不符的如实披露，门槛仍按矩阵登记值判定
    limits = dict(matrix["promotion_gates_q_v3_dev_only"]["criteria"])
    maker_run = {best_q3: Q3_MK} if best_q3 is not None and Q3_MK in specs else {}
    five_run = {CARRY_IDLE: CARRY_IDLE_5Y}
    if Q3_5Y in specs:
        five_run[best_q3] = Q3_5Y
    promotion = q_v3_promotion27(
        by_tag, five_year, recent_candidates, best_q3=best_q3, limits=limits, gate_1=gate_1, sealed=seal["sealed"], maker_run=maker_run, five_run=five_run, accounts=accounts,
    )
    object_ = c26.capacity_object(promotion)
    capacity = c26.capacity_audit(root, str(object_["run_id"]))
    capacity["stage"] = STAGE  # 与阶段二十六逐项同口径（K27-12），只有阶段标签是本轮的
    capacity["basis"] = object_["basis"]
    capacity["passed_all"] = object_["passed_all"]

    # 第七项观察：最新 DSR 试验池（只计本阶段及更早入库的运行）
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    scanned = {run["run_id"] for run in scan_data["included"]}
    gate7_codes = {name: name for name, kind in slow["order"] if kind != "cell" and name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}

    def view_of(run_id: str, tag: str) -> dict[str, Any]:
        return {key: value for key, value in by_tag[tag][run_id].items() if key != "daily"}

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "recent": WINDOWS["recent"]["label"], "five_year": WINDOWS["five_year"]["label"]}, "boot": settings,
        "boot_registered": boot is None,
        "slow": {"trigger": slow["trigger"], "landed_trigger": slow_consistency, "checks": slow["checks"], "order": slow["order"], "out_dir": slow["out_dir"], "sources": slow["sources"]},
        "horizon": {"family": horizon, "labels": {run_id: f"{hours}H" for hours, run_id, *_ in HORIZON_FAMILY}},
        "mlp_contrast": mlp_contrast27(root, "p27_h168_mlp_scaled", "p26_h168_mlp_28", settings),
        "carry_idle": {"trigger": carry["trigger"], "landed_trigger": carry_consistency, "out_dir": carry["out_dir"]},
        "track4": {
            "plan": plan, "best_q3": best_q3, "best_dual": best_dual, "passed": dict(passed), "recent_candidates": recent_candidates, "recent_sharpes": recent_sharpes,
            "runs": joint_checks, "baseline": BASELINE_RECENT, "baseline_mk": BASELINE_RECENT_MK, "promotion": promotion, "baseline_book": got_book, "book_check": book_check,
            "contrasts": {name: dict(weights) for name, weights in contrasts.items()}, "bootstrap": bootstrap, "five_year": five_runs, "contrasts_five": {name: dict(weights) for name, weights in five_contrasts.items()},
            "bootstrap_five": bootstrap_five, "taker_identical": identical,
            "views": {tag: {run_id: view_of(run_id, tag) for run_id in all_runs} for tag in JOINT_TAGS},
            "segments": five_year, "labels": Q3_LABELS, "mandatory": mandatory, "read_only": CARRY_PM75, "accounts": accounts, "pillars_mid": pillars_mid,
        },
        "track4c": capacity,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7,
                  "not_in_scan": [name for name, kind in slow["order"] if kind != "cell" and name not in scanned]},
        "checks": {
            "joint": joint_checks, "identity_max": max(block["identity"] for block in (*slow["checks"].values(), *joint_checks.values())),
            "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_max": max(((block.get("netting_identity_tol") or {}).get("max") or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_registered": float(c24.NETTING_TOL),
            "n_verified_series": sum(block["n_verified"] for block in (*slow["checks"].values(), *joint_checks.values())),
            "triggers_consistent": all(item["consistent"] for item in consistencies.values()),
        },
        "seal_check": seal, "caveats": list(P27_CAVEATS),
    }
    data["decisions"] = p27_decisions(data)
    data["answers"] = p27_answers(data)
    return {"markdown": render_p27_markdown(data), "data": jsonable(data)}


def p27_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部判决（只描述；由各段数据机械导出，不在渲染里另算）。"""
    promotion, capacity = data["track4"]["promotion"], data["track4c"]
    return {
        "K_SLOW27": {"passed": data["slow"]["trigger"]["passed"], "best": data["slow"]["trigger"]["best"], "trigger_run": ce.P27_TRIGGER_RUN},
        "K_CARRY_IDLE": {"passed": data["carry_idle"]["trigger"]["passed"], "trigger_run": data["carry_idle"]["trigger"]["recent"]["run_id"]},
        "q_v3": {"candidates": {run_id: {"n_passed": item["n_passed"], "passed": item["passed"], "failed": item["failed"], "undeterminable": item["undeterminable"]} for run_id, item in promotion["candidates"].items()},
                 "passed_all": promotion["passed_all"], "best_q3": promotion["best_q3"]},
        "capacity": {"run_id": capacity["run_id"], "capital_usd": capacity.get("capital_usd"), "note": capacity["basis"]},
    }


TRACK1_CELLS: tuple[str, ...] = (
    "p27_h168_blend_sqrt_d", "p27_h168_blend_sqrt_ema3", "p27_h168_blend_z100_d", "p27_h168_blend_z125_d", "p27_h168_blend_z100_ema3",
    "p27_h168_pm_sqrt_d", "p27_h72_blend_sqrt_d", "p27_h72_blend_z100_d",
)
SOURCE_RUNS: tuple[str, ...] = ("p26_h168_blend_28", "p26_h72_blend_28", "p26_h168_lgbm_pm")  # Track 1 八个格的三个预测源（阶段二十六已入库）
MLP_LEFT, MLP_RIGHT = "p27_h168_mlp_scaled", "p26_h168_mlp_28"  # 规格书第 5 节的配对对照：量纲对齐重训 vs 24H 门槛训练


def source_rows27(root: Path, names: Sequence[str], seals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Track 1 各格的预测源运行（阶段二十六已入库的训练 / 融合运行）在基准档上的读数：信号 / 门槛、各档净夏普、近 10 折、换手、|ρ|、种子组极差。"""
    rows = []
    for name in names:
        path = root / f"{AI_DIR}/{name}/summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"预测源运行 {name} 尚未落盘（{path.as_posix()}）")
        summary = json.loads(path.read_text(encoding="utf-8"))
        tags = [str(tag) for tag in summary["cost"]["order"]]
        seals.append(c22._seal_record(f"预测源 {name}", summary["window"]["oos_end"], [
            (f"{name} 的 {unit} 组 {tag} 档", summary["runs"][unit]["levels"][tag]["daily_dates"], summary["runs"][unit]["levels"][tag]["daily_returns"],
             summary["runs"][unit]["levels"][tag]["metrics"].get("total_return"))
            for unit in GROUPS for tag in tags
        ]))
        rules = yaml.safe_load((root / AI_DIR / name / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]["trading"]
        rows.append({
            "run_id": name, "stage": str(summary.get("stage")), "signal_mode": rules.get("signal_mode"), "entry_thresh": rules.get("entry_thresh"), "exit_thresh": rules.get("exit_thresh"),
            "median_sharpe_008": ce.p25_median_sharpe(summary, BASE_TAG), "median_sharpe_015": ce.p25_median_sharpe(summary, STRESS_TAG),
            "median_sharpe_maker": ce.p25_median_sharpe(summary, MAKER_TAG) if MAKER_TAG in tags else None,
            "recent10_sharpe_008": ce.p25_recent_sharpe(summary, BASE_TAG, start=ce.P27_RECENT_START), "ann_turnover": ce.p25_turnover(summary, BASE_TAG),
            "abs_corr_vs_regime_d": ce.p25_abs_corr_vs_regime_d(root, summary, BASE_TAG), "seed_range_008": ce.p25_seed_range(summary, BASE_TAG),
        })
    return rows


def _cap_of(data: Mapping[str, Any], run_id: str) -> int | None:
    """一场联合运行基准档中位集成组账块的封顶压缩次数（``ai_leg.cap.n_cap_decisions``）。"""
    return (data["track4"]["accounts"].get(run_id) or {}).get("n_cap_decisions")


def p27_answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页四问（全部用报告的 data 插值；判决不在渲染里另算）。"""
    trigger, contrast, carry = data["slow"]["trigger"], data["mlp_contrast"], data["carry_idle"]["trigger"]
    candidates = trigger["candidates"]
    views = data["track4"]["views"]
    baseline_id = data["track4"]["baseline"]
    baseline, carry10_view = views[BASE_TAG][baseline_id], views[BASE_TAG][CARRY10_RECENT]
    best_t1 = max(TRACK1_CELLS, key=lambda name: (candidates[name]["median_sharpe_008"], -TRACK1_CELLS.index(name)))
    turnover = {name: candidates[name]["ann_turnover"] for name in TRACK1_CELLS}
    sources = {row["run_id"]: row for row in data["slow"]["sources"]}
    left, right, ci = contrast["levels"][contrast["left"]], contrast["levels"][contrast["right"]], contrast[BASE_TAG]["sharpe"]
    law = {row["hold_hours"]: row for row in data["horizon"]["family"] if row["primary"]}
    recent, five = carry["recent"], carry["five_year"]
    track4, capacity, promotion = data["track4"], data["track4c"], data["track4"]["promotion"]
    idle_counts = data["checks"]["joint"][CARRY_IDLE]["carry_counts"]
    pillars = ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl")
    gate_lines = "；".join(f"`{run_id}` {item['n_passed']} / 5" for run_id, item in promotion["candidates"].items())
    source_turnover = "、".join(f"`{name}` {_num(sources[name]['ann_turnover'], 1)}×" for name in sorted(sources))
    passed_names = "、".join(f"`{item['run_id']}`" for item in promotion["passed_all"]) or "没有"
    return [
        {
            "q": "Q1 · 零重训量纲修复（√(H/24) 门槛 / cs_zscore / 预测平滑）能否把 168H 换手压回 ≤ 45× 并通过 K_SLOW27？",
            "a": (
                f"Track 1 的 8 个格里换手过线的 {sum(candidates[name]['checks']['ann_turnover'] for name in TRACK1_CELLS)} 个、五条全过的 "
                f"{sum(candidates[name]['passed'] for name in TRACK1_CELLS)} 个，8 格换手 {_num(min(turnover.values()), 1)}× ~ {_num(max(turnover.values()), 1)}×"
                f"（预测源 {source_turnover}）；"
                f"0.08% 档跨组中位净夏普最高的是 `{best_t1}`（{_num(candidates[best_t1]['median_sharpe_008'])}，换手 {_num(candidates[best_t1]['ann_turnover'], 1)}×，近 10 折 "
                f"{_num(candidates[best_t1]['recent10_sharpe_008'])}，|ρ| {_num(candidates[best_t1]['abs_corr_vs_regime_d'])}，种子组极差 {_num(candidates[best_t1]['seed_range_008'])}）。"
                f"K_SLOW27（18 个候选同池）{'过线' if trigger['passed'] else '不过线'}：过线 {trigger['n_passed']} / {len(candidates)}"
                + (f"，Slow_best = `{trigger['best']['candidate']}`" if trigger["passed"] else "") + "。"
            ),
        },
        {
            "q": "Q2 · ① 量纲对齐重训的 168H MLP 能否比错配训练版压低换手、压紧极差？② 336H 的 RankIC 是继续攀升还是见顶？",
            "a": (
                f"① `{contrast['left']}` 对 `{contrast['right']}`：换手 {_num(left['ann_turnover'], 1)}× 对 {_num(right['ann_turnover'], 1)}×（Δ {_num(contrast['delta_ann_turnover'], 1, signed=True)}×）、"
                f"种子组极差 {_num(left['seed_range_008'])} 对 {_num(right['seed_range_008'])}（Δ {_num(contrast['delta_seed_range_008'], signed=True)}）、"
                f"0.08% 档净夏普 {_num(left['sharpe_008'])} 对 {_num(right['sharpe_008'])}（Δ {float(ci['point']):+.3f}，90% 区间 [{float(ci['ci_low']):+.3f}, {float(ci['ci_high']):+.3f}]，"
                f"{'不含 0' if ci['excludes_zero'] else '含 0'}）、近 10 折 {_num(left['recent10_sharpe_008'])} 对 {_num(right['recent10_sharpe_008'])}。"
                f"② 任务书引用序列上的 RankIC（有融合场的周期取融合运行，同周期的 LightGBM 训练场另列在周期定律总表）：" + " → ".join(f"{hours}H {_num(law[hours]['rank_ic'], 4)}" for hours in sorted(law))
                + f"；336H 相对 168H {'继续攀升' if law[336]['rank_ic'] > law[168]['rank_ic'] else '没有超过 168H'}；残差 RMSE "
                + " → ".join(f"{hours}H {_pct(law[hours]['rmse_residual'], 2)}" for hours in sorted(law)) + "。"
            ),
        },
        {
            "q": "Q3 · 闲置保证金机会型 Carry 能否在不挤出 CTA / AI 的前提下成为联合账户的纯正增量？",
            "a": (
                f"近期窗 `{CARRY_IDLE}`：0.08% 档跨组中位净夏普 {_num(recent['sharpe'])}（基线 `{baseline_id}` {_num(baseline['sharpe'])}，全量 Carry 10% 的 `{CARRY10_RECENT}` {_num(carry10_view['sharpe'])}）、"
                f"累计 {_pct(recent['total_return'], 2, signed=True)}、日线最大回撤 {_pct(recent['max_drawdown'])}；封顶压缩 {_int(_cap_of(data, CARRY_IDLE))} 次"
                f"（基线 {_int(_cap_of(data, baseline_id))}、全量 Carry 10% {_int(_cap_of(data, CARRY10_RECENT))}）；机会型副档放行成交 {_int(idle_counts.get('n_idle_opens'))} 对、"
                f"因杠杆 / 现货占用闸拦截 {_int(idle_counts.get('n_idle_blocked_leverage'))} 个候选；逐支柱净损益（中位集成组）CTA {_num(_pillars_of(data, CARRY_IDLE)['cta_pnl'], 4)} / Carry "
                f"{_num(_pillars_of(data, CARRY_IDLE)['carry_pnl'], 4)} / OI {_num(_pillars_of(data, CARRY_IDLE)['oi_pnl'], 4)} / AI {_num(_pillars_of(data, CARRY_IDLE)['ai_pnl'], 4)}"
                f"（基线 {' / '.join(_num(_pillars_of(data, baseline_id)[key], 4) for key in pillars)}）。5 年窗 `{CARRY_IDLE_5Y}`：0.08% 档跨组中位净夏普 {_num(five['sharpe'])}、"
                f"封顶压缩 {_int(five['n_cap_decisions'])} 次。K_CARRY_IDLE {'过线' if carry['passed'] else '不过线'}；统一保证金只读参考见单列附录（不进主榜）。"
            ),
        },
        {
            "q": "Q4 · 双周期异构 AI 的 Q_v3 能否在近期窗 + 5 年窗 + 触价 Maker + 容量审计上挑战现役 Q_v2？",
            "a": (
                f"条件触发：K_SLOW27 {'过线' if track4['passed']['K_SLOW27'] else '不过线'}、K_CARRY_IDLE {'过线' if track4['passed']['K_CARRY_IDLE'] else '不过线'} → 落盘的条件运行 "
                + ("、".join(f"`{name}`" for name in track4["plan"]) or "无")
                + f"；五条晋级门禁全过：{passed_names}（{gate_lines}）。"
                f"容量审计对象 `{capacity['run_id']}`："
                + (f"容量上限 {float(capacity['capital_usd']):,.0f} U" if capacity.get("capital_usd") is not None else "在登记的资金档内未触顶")
                + "；全部判决只描述，不触发盲测解封。"
            ),
        },
    ]


def _slow_table(data: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    candidates = data["slow"]["trigger"]["candidates"]
    rows = []
    for name in names:
        item = candidates[name]
        tier = data["slow"]["checks"].get(name, {}).get("tier") or item["tier"]
        rows.append([
            f"`{name}`", {"run": "训练", "blend": "融合", "cell": "格"}[item["kind"]], str(item["signal_mode"]).replace("cs_", ""), f"{float(tier['entry']):g} / {float(tier['exit']):g}",
            _num(item["pred_ema_halflife_days"], 1) if item.get("pred_ema_halflife_days") is not None else "关",
            _num(item["median_sharpe_008"]), _num(item["median_sharpe_015"]), _num(item["recent10_sharpe_008"]), f"{_num(item['ann_turnover'], 1)}×",
            _num(item["abs_corr_vs_regime_d"]), _num(item["seed_range_008"]), f"{sum(item['checks'].values())} / 5" + ("（可进 Q_v3）" if item["q3_eligible"] else ""),
        ])
    return _table(("候选", "类别", "信号", "门槛", "预测平滑(天)", "0.08%", "0.15%", "近 10 折", "换手", "|ρ|(24H)", "极差", "K_SLOW27"), rows, left=1)


def _joint_table(data: Mapping[str, Any], run_ids: Sequence[str]) -> list[str]:
    """联合运行总表：绩效取跨集成组中位数；封顶压缩、最低保证金率与降杠杆触发取中位集成组账块（与 K_CARRY_IDLE / 晋级门禁 ⑤ 同一个读数，口径 K27-10 / K27-13）。"""
    views = data["track4"]["views"]
    rows = []
    for run_id in run_ids:
        base, stress, maker = views[BASE_TAG][run_id], views[STRESS_TAG][run_id], views[MAKER_TAG][run_id]
        account = data["track4"]["accounts"].get(run_id) or {}
        rows.append([
            f"`{run_id}`", data["track4"]["labels"].get(run_id, "基线 / 参照"), _num(base["sharpe"]), _pct(base["ann_return"], 2, signed=True), _pct(base["total_return"], 2, signed=True),
            _pct(base["max_drawdown"]), _num(stress["sharpe"]), _num(maker["sharpe"]), _int(_cap_of(data, run_id)), _num(account.get("min_margin_ratio"), 4),
            _int(account.get("deleverage_n_triggers")),
        ])
    return _table(("运行", "说明", "0.08% 净夏普", "年化", "累计", "日线最大回撤", "0.15%", "Maker", "封顶压缩", "最低保证金率(中位组)", "降杠杆触发(中位组)"), rows, left=2)


def _pillars_of(data: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """逐支柱净损益：中位集成组基准档（``summary["pillars"]``）；没有登记这一块的合成数据退回跨组视图。"""
    mid = (data["track4"].get("pillars_mid") or {}).get(run_id)
    return dict(mid) if mid else data["track4"]["views"][BASE_TAG][run_id]["pillars"]


def _pillar_table(data: Mapping[str, Any], run_ids: Sequence[str]) -> list[str]:
    rows = []
    base_id = run_ids[0]
    for run_id in run_ids:
        pillars, base_pillars = _pillars_of(data, run_id), _pillars_of(data, base_id)
        delta = " / ".join(_num(pillars[key] - base_pillars[key], 4, signed=True) for key in ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl"))
        rows.append([f"`{run_id}`", *(_num(pillars[key], 4) for key in ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl", "total_pnl")), delta])
    return _table(("运行", "CTA", "Carry", "OI_Rev", "AI", "合计", "对首行各支柱的差（CTA / Carry / OI / AI）"), rows, left=1)


def _promotion_table(data: Mapping[str, Any]) -> list[str]:
    promotion = data["track4"]["promotion"]
    limits = promotion["thresholds"]
    rows = []
    for run_id, item in promotion["candidates"].items():
        checks = item["checks"]
        rows.append([
            f"`{run_id}`", _yes(checks["a"]["passed"]), _yes(checks["b"]["passed"]),
            _yes(checks["c"]["passed"]) if checks["c"]["determinable"] else "未跑 _mk、不可判定",
            _yes(checks["d"]["passed"]) if checks["d"]["determinable"] else "未跑 5 年窗、不可判定", _yes(checks["e"]["passed"]), f"{item['n_passed']} / 5",
        ])
    lines = [
        "门槛：" + "；".join(label for _, label in PROMOTION_ITEMS) + f"；④ 的早期段下限 = 基线早期段净夏普 − {_num(limits['early_era_sharpe_drop_max'], 2)} = {_num(limits['early_era_sharpe_floor'])}。", "",
        *_table(("候选", PROMOTION_ITEMS[0][1].split("（")[0].strip(), PROMOTION_ITEMS[1][1].split("（")[0].strip(), "③ 0.15% 与触价 Maker", "④ 5 年窗", "⑤ 保证金 / 降杠杆 / Gate 1", "合计"), rows, left=1),
    ]
    return lines


def _five_year_table(data: Mapping[str, Any]) -> list[str]:
    rows = []
    for run_id in data["track4"]["five_year"]:
        seg = data["track4"]["segments"][run_id]["segments"][BASE_TAG]
        rows.append([
            f"`{run_id}`", _num(seg["early_era"]["sharpe"]), _num(seg["recent_era"]["sharpe"]), _num(seg["full_5y"]["sharpe"]), _pct(seg["full_5y"]["total_return"], 2, signed=True),
            _pct(seg["full_5y"]["max_drawdown"]), _pct(seg["early_era"]["total_return"], 2, signed=True), _pct(seg["recent_era"]["total_return"], 2, signed=True),
        ])
    return _table(("运行", "早期段净夏普", "近期段净夏普", "全期净夏普", "全期累计", "全期最大回撤", "早期段累计", "近期段累计"), rows, left=1)


def render_p27_markdown(data: Mapping[str, Any]) -> str:
    """``comparison.md`` 的正文（全部由 data 插值）。"""
    lines: list[str] = []
    add = lines.append
    track4, trigger, carry, contrast = data["track4"], data["slow"]["trigger"], data["carry_idle"]["trigger"], data["mlp_contrast"]
    add(f"# {STAGE}")
    add("")
    add(f"生成时刻 {data['created_at']}；Gate 1：**{data['gate_1']}**{'（' + data['gate_1_note'] + '）' if data['gate_1_note'] else ''}；封存核验：{'零越界' if data['sealed'] else '**未通过**'}"
        f"（{data['seal_check']['checked_inputs']} / {data['seal_check']['expected_inputs']} 份输入、{data['seal_check']['n_series']:,} 条日收益序列，右端最晚 {data['seal_check']['max_end']}）；"
        f"配对 Bootstrap {data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × {data['boot']['confidence']:.0%} 区间"
        f"{'（矩阵登记同值）' if data['boot_registered'] else '（测试注入的小样本）'}。")
    add("")
    add("## 首页四问")
    add("")
    for item in data["answers"]:
        add(f"**{item['q']}**")
        add("")
        add(item["a"])
        add("")
    add("## 一、输入与核验")
    add("")
    rows = [(f"AI 候选 {name}", f"{block['identity']:.1e}", f"{block['n_verified']} 档 × 组") for name, block in data["slow"]["checks"].items()]
    rows += [(f"联合运行 {run_id}", f"{block['identity']:.1e}" + ("" if block.get("netting_identity") is None else f" / 轧差 {block['netting_identity']:.1e}"), f"{block['n_verified']} 档 × 组")
             for run_id, block in data["checks"]["joint"].items()]
    add("\n".join(_table(("输入", "账务恒等式最大误差", "由日收益重算的序列"), [list(row) for row in rows], left=1)))
    add("")
    add(f"- 落盘的触发判定与重算{'全部一致' if data['checks']['triggers_consistent'] else '**有不一致**'}（K_SLOW27：{data['slow']['landed_trigger']['checks']}；"
        f"K_CARRY_IDLE：{data['carry_idle']['landed_trigger']['checks']}）。")
    add("- 任务书引用的基线读数逐项核对（按引用位数四舍五入）：" + "；".join(
        f"{key} 引用 {_num(item['quoted'], 4)} / 重算 {_num(item['recomputed'], 4)}{'✓' if item['consistent'] else '✗'}" for key, item in track4["book_check"].items()
    ) + "。")
    add("")
    add("## 二、Track 1 · 零重训量纲修复（8 格，复用已落盘预测）")
    add("")
    add("\n".join(_slow_table(data, TRACK1_CELLS)))
    add("")
    add("预测源运行（阶段二十六已入库；门槛沿用 24H 数值，即量纲错配的来源）：")
    add("")
    add("\n".join(_table(
        ("运行", "信号", "门槛", "0.08%", "0.15%", "Maker", "近 10 折", "换手", "|ρ|(24H)", "极差"),
        [[f"`{row['run_id']}`", str(row["signal_mode"]).replace("cs_", ""), f"{float(row['entry_thresh']):g} / {float(row['exit_thresh']):g}", _num(row["median_sharpe_008"]),
          _num(row["median_sharpe_015"]), _num(row["median_sharpe_maker"]), _num(row["recent10_sharpe_008"]), f"{_num(row['ann_turnover'], 1)}×", _num(row["abs_corr_vs_regime_d"]),
          _num(row["seed_range_008"])] for row in data["slow"]["sources"]], left=1,
    )))
    add("")
    add("## 三、Track 2 · 量纲对齐重训的 168H MLP 与 336H 周期探顶")
    add("")
    add("\n".join(_slow_table(data, [name for name, _ in data["slow"]["order"] if name not in TRACK1_CELLS])))
    add("")
    left, right = contrast["levels"][contrast["left"]], contrast["levels"][contrast["right"]]
    add(f"**量纲对齐重训 `{contrast['left']}` 对错配训练 `{contrast['right']}`**（换手与极差只报点估计）：")
    add("")
    add("\n".join(_table(
        ("", contrast["left"], contrast["right"], "Δ"),
        [["0.08% 档净夏普", _num(left["sharpe_008"]), _num(right["sharpe_008"]), _num(contrast["delta_sharpe_008"], signed=True)],
         ["0.15% 档净夏普", _num(left["sharpe_015"]), _num(right["sharpe_015"]), _num(contrast["delta_sharpe_015"], signed=True)],
         ["近 10 折 0.08% 档净夏普", _num(left["recent10_sharpe_008"]), _num(right["recent10_sharpe_008"]), _num(contrast["delta_recent10_sharpe_008"], signed=True)],
         ["年化单边换手", f"{_num(left['ann_turnover'], 1)}×", f"{_num(right['ann_turnover'], 1)}×", f"{_num(contrast['delta_ann_turnover'], 1, signed=True)}×"],
         ["种子组净夏普极差", _num(left["seed_range_008"]), _num(right["seed_range_008"]), _num(contrast["delta_seed_range_008"], signed=True)],
         ["0.08% 档累计净收益", _pct(left["total_return_008"], 2, signed=True), _pct(right["total_return_008"], 2, signed=True), "—"],
         ["训练墙钟（分钟）", _num(None if left["elapsed_sec"] is None else left["elapsed_sec"] / 60, 1), _num(None if right["elapsed_sec"] is None else right["elapsed_sec"] / 60, 1), "—"]], left=1,
    )))
    add("")
    add("\n".join(c26._bootstrap26({f"{contrast['left']} − {contrast['right']}": {tag: contrast[tag] for tag in (BASE_TAG, STRESS_TAG)}})))
    add("### 周期定律总表（4H → 336H；只描述；主干 = 任务书引用序列上的那一场——有融合场的周期取融合运行，另列同周期的 LightGBM 训练场作对照）")
    add("")
    add("\n".join(_table(
        ("周期", "运行", "类别 / 特征", "RankIC", "ICIR", "残差 RMSE", "换手", "0.08%", "0.15%", "Maker", "近 10 折", "|ρ|(24H)", "信号 / 门槛"),
        [[f"{row['hold_hours']}H", f"`{row['run_id']}`", f"{row['label']} / {row['features']}", _num(row["rank_ic"], 4), _num(row["icir"], 3), _pct(row["rmse_residual"], 2),
          f"{_num(row['ann_turnover'], 1)}×", _num(row["sharpe_008"]), _num(row["sharpe_015"]), _num(row["sharpe_maker"]), _num(row["recent10_sharpe_008"]),
          _num(row["abs_corr_vs_regime_d"]), f"{str(row['signal_mode']).replace('cs_', '')} {float(row['entry_thresh']):g} / {float(row['exit_thresh']):g}"]
         for row in data["horizon"]["family"]], left=3,
    )))
    add("")
    quoted = [row for row in data["horizon"]["family"] if row["primary"] and "quoted_rank_ic" in row]
    add("- 任务书引用的 RankIC 序列逐项核对（按引用位数四舍五入）：" + "；".join(
        f"{row['hold_hours']}H 引用 {_num(row['quoted_rank_ic'], 4)} / 重算 {_num(row['rank_ic'], 4)}{'✓' if row['quoted_consistent'] else '✗'}" for row in quoted
    ) + "；336H 是本轮新训练的场，没有引用值。")
    add("")
    add("## 四、K_SLOW27 判定（18 个候选同池）")
    add("")
    best_tier = (data["slow"]["checks"].get(trigger["best"]["candidate"], {}).get("tier") if trigger["passed"] else None) or (trigger["best"]["tier"] if trigger["passed"] else {})
    add(f"- 过线 {trigger['n_passed']} / {len(trigger['candidates'])}；K_SLOW27 **{'过线' if trigger['passed'] else '不过线'}**"
        + (f"；Slow_best = `{trigger['best']['candidate']}`（{trigger['best']['kind']}，预测源 `{trigger['best']['source']}`，{trigger['best']['signal_mode']} "
           f"{float(best_tier['entry']):g} / {float(best_tier['exit']):g}）" if trigger["passed"] else "") + "。")
    add("- 判据：" + "；".join(f"{label} {direction} {threshold}" for label, direction, threshold in (
        ("① 0.08% 档跨组中位净夏普", "≥", _num(trigger["thresholds"]["min_sharpe_008"], 2)), ("② 0.15% 档", "≥", _num(trigger["thresholds"]["min_sharpe_015"], 2)),
        ("③ 近 10 折", "≥", _num(trigger["thresholds"]["min_recent10_sharpe_008"], 2)), ("④ 年化单边换手", "≤", f"{_num(trigger['thresholds']['max_ann_turnover'], 1)}×"),
        ("⑤ |ρ|(24H REGIME_D)", "≤", _num(trigger["thresholds"]["max_abs_corr_vs_regime_d"], 2)),
    )) + f"；另要求种子组极差 ≤ {_num(trigger['thresholds'][P27_MAX_SEED_RANGE_KEY], 2)} 才能进 Q_v3。")
    add("")
    add("## 五、Track 3 · 闲置保证金机会型 Carry")
    add("")
    add("\n".join(_joint_table(data, [track4["baseline"], CARRY10_RECENT, CARRY_IDLE])))
    add("")
    add("### 逐支柱净损益（近期窗 0.08% 档，中位集成组；初始净值单位；上表的绩效是跨组中位数，封顶压缩 / 最低保证金率 / 降杠杆触发与这张表同取中位集成组账块）")
    add("")
    add("\n".join(_pillar_table(data, [track4["baseline"], CARRY10_RECENT, CARRY_IDLE])))
    add("")
    idle_counts = data["checks"]["joint"][CARRY_IDLE]["carry_counts"]
    add("- 机会型副档的计数（中位集成组基准档）：" + "、".join(
        f"{label} {_int(idle_counts.get(key))}" for key, label in (
            ("n_idle_entry_signals", "机会型候选 (配对, 决策点)"), ("n_idle_blocked_leverage", "杠杆 / 现货占用闸拦截"), ("n_idle_blocked_spot", "机会型现货封顶拦截"), ("n_idle_opens", "成交的机会型配对"),
        )
    ) + "。")
    add("- 5 年窗：" + "；".join(
        f"`{run_id}` 全期 0.08% 档净夏普 {_num(seg['full_5y']['sharpe'])}（早期段 {_num(seg['early_era']['sharpe'])}、近期段 {_num(seg['recent_era']['sharpe'])}）"
        for run_id in track4["five_year"] for seg in [track4["segments"][run_id]["segments"][BASE_TAG]]
    ) + f"；`{CARRY_IDLE_5Y}` 中位集成组封顶压缩 {_int(carry['five_year']['n_cap_decisions'])} 次。")
    add("- K_CARRY_IDLE **" + ("过线" if carry["passed"] else "不过线") + "**：" + "；".join(
        f"{label}{'✓' if carry['checks'][key] else '✗'}" for key, label in (
            ("recent_sharpe_strictly_above", "① 近期净夏普 > 阈值"), ("recent_return_or_mdd", "① 累计 ≥ 阈值 或 回撤浅于阈值"), ("five_year_sharpe_min", "② 5 年净夏普 ≥ 阈值"),
            ("five_year_cap_decisions_below", "② 封顶压缩 < 阈值"),
        )
    ) + f"；阈值：近期净夏普 > {_num(carry['thresholds']['recent_sharpe_008_strictly_above'], 3)}、累计 ≥ {_pct(carry['thresholds']['recent_cum_ret_min'], 2, signed=True)} 或 回撤 > {_pct(carry['thresholds']['recent_mdd_better_than'])}、"
      f"5 年净夏普 ≥ {_num(carry['thresholds']['full_5y_sharpe_008_min'], 3)}、封顶压缩 < {_int(carry['thresholds']['full_5y_max_cap_decisions'])}。")
    add("")
    add("### 只读附录 · 统一保证金现货质押折算 75%（不进主晋级榜、不与 Classic 场混排）")
    add("")
    add("\n".join(_joint_table(data, [CARRY10_RECENT, CARRY_PM75])))
    add("")
    add("## 六、Track 4 · 条件触发的双周期 Q_v3、晋级门禁与容量审计")
    add("")
    add("- 触发清单：" + ("、".join(f"`{name}`（{track4['labels'][name]}）" for name in track4["plan"]) or "无（K_SLOW27 未过线）") + "。")
    add((f"- 胜出的近期窗 Classic Q_v3：`{track4['best_q3']}`（0.08% 档跨组中位净夏普 {_num(track4['recent_sharpes'][track4['best_q3']])}）。" if track4["best_q3"] else "- 近期窗没有 Classic Q_v3。"))
    recent_plan = [name for name in track4["plan"] if name not in track4["five_year"]]
    if recent_plan:
        add("")
        add("\n".join(_joint_table(data, [name for name in (track4["baseline"], track4["baseline_mk"], CARRY_IDLE, *recent_plan) if name in data["track4"]["views"][BASE_TAG]])))
        add("")
    add("### Q_v3 五条晋级门禁（纯开发窗、Classic 口径；只描述，不触发盲测解封）")
    add("")
    lines.extend(_promotion_table(data))
    add("")
    if track4["five_year"]:
        add("### 5 年窗三段（0.08% 档，跨组中位数）")
        add("")
        add("\n".join(_five_year_table(data)))
        add("")
    add("### 容量审计（Track 4C）")
    add("")
    lines.extend(c26.render_capacity_markdown(data["track4c"], title=False))
    add("")
    add(f"## 七、登记对照的配对 Bootstrap（{data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × {data['boot']['confidence']:.0%} 区间）")
    add("")
    add("**近期窗**")
    add("")
    add("\n".join(c26._bootstrap26(track4["bootstrap"])))
    add("**5 年窗（全期 / 早期段 / 近期段；净夏普差）**")
    add("")
    for name, entry in track4["bootstrap_five"].items():
        add(f"**{name}**")
        add("")
        for span, label in (("full_5y", "全期"), ("early_era", "早期段"), ("recent_era", "近期段")):
            add(f"- {label}：" + "；".join(f"{tag} 档 {c26._ci26(entry[span][tag]['sharpe'])}" for tag in JOINT_TAGS if tag in entry[span]) + "。")
        add("")
    add("## 八、第七项观察门槛（DSR）与最新试验池")
    add("")
    gate7 = data["gate7"]
    pool = gate7["pool"]
    add(f"- 试验池（只计 {gate7['pool_until']} 及更早入库的运行）：{int(pool['n_runs'])} 场、n_raw {int(pool['n_raw'])}、n_eff {_num(pool['n_eff'], 4)}、"
        f"期望最大夏普（年化）按 n_raw {_num(pool['expected_max_sr']['n_raw']['annual'], 4)}、按 n_eff {_num(pool['expected_max_sr']['n_eff']['annual'], 4)}；门槛 中位集成组 DSR(N_eff) ≥ {_num(gate7['threshold'], 2)}："
        f"过 {gate7['n_passed']} / {len(gate7['by_code'])}，三个集成组全过 {gate7['n_all_groups_passed']}（只观察，不作一票否决）。")
    if gate7["by_code"]:
        add("")
        add("\n".join(_table(("运行", "中位组 DSR(N_eff)", "DSR(N_raw)", "三组全过"), [[f"`{code}`", _num(item["dsr_neff"], 4), _num(item["dsr_nraw"], 4), _yes(item["all_groups_passed"])] for code, item in gate7["by_code"].items()], left=1)))
    add("")
    add("## 九、稳健性与备注")
    add("")
    lines.extend(f"- {note}" for note in data["caveats"])
    add("")
    return "\n".join(lines)


P27_MAX_SEED_RANGE_KEY = "max_seed_range_for_q3"


ACCOUNT_KEYS: tuple[str, ...] = (
    "n_cap_decisions", "deleverage_n_triggers", "deleverage_n_executions", "min_margin_ratio", "min_futures_equity", "max_perp_gross_over_futures_equity",
    "hours_perp_gross_above_cap", "max_spot_utilization", "avg_spot_utilization", "n_halvings", "margin_guard_hours",
)


def capacity_existing(root: Path) -> list[str]:
    """阶段二十七产出目录里已经落盘的容量审计文件（只写一次）。"""
    folder = Path(root) / OUT_DIR
    return sorted(name for name in ("capacity_audit.md", "capacity_audit.json") if (folder / name).is_file())


def write_capacity_outputs(root: Path, audit: Mapping[str, Any]) -> list[Path]:
    """Track 4C 的容量审计落盘到阶段二十七的产出目录（只写一次；渲染复用阶段二十六的同一函数，口径 K27-12）。"""
    path = root / OUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ("capacity_audit.md", "capacity_audit.json") if (path / name).exists()]
    if existing:
        raise FileExistsError(f"{OUT_DIR} 里已经有 {existing}：容量审计只写一次")
    written = []
    for name, text in (
        ("capacity_audit.md", "\n".join([f"# 阶段二十七 Track 4C · 资金容量与市场冲击审计 · `{audit['run_id']}`", ""] + c26.render_capacity_markdown(audit, title=False)) + "\n"),
        ("capacity_audit.json", json.dumps(jsonable(audit), ensure_ascii=False, indent=1) + "\n"),
    ):
        target = path / name
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written
