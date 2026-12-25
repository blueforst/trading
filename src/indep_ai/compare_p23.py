"""【独立 AI 线 · 阶段二十三】横向对比（docs/PHASE23_REGISTER.md 第 5 节、口径 K6 / K7 / K11 与文末追加记录）。

只读四样东西：九场 Track 1 运行（六场新训练 + 三场并行选轮评估）与融合场的入库汇总（``reports/indep_ai/p23_*/``）、Track 0 / 1 / 2 的
零重训格（``reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/``）、参照的入库汇总与本地逐日净值（``p13a_base``、Phase 19 的 P0 重放、
``p22_r1_six`` / ``p22_r2_six``、纯开发窗的 ``p23_ref_t3_dev``）与 21 折开发池的入库汇总（DSR 试验池）。不重跑训练、不调参、不改任何阈值；
缺任何一份、任何一项核对不符即报错。

* 读任何格的汇总之前先核落盘状态（完成标记）；每一份汇总都核登记（配置快照的键、规则、预测文件的 SHA-256）；带日收益序列的档逐档由
  日收益重算指标（``fake_sharpe`` 口径）、账务恒等式误差上限 1e-9、每条序列的末日不晚于 2026-05-31（封存核验留记录，``sealed`` 只由这些
  记录产出）。
* 判决全部是纯函数：Track 0 的 K6（三式同时成立才放行）、Track 1 的 K7 ``batch2_blend`` 触发条件、G2 六项核心门槛（两套参照并列，第 5 项
  用 ``p23_ref_t3_dev`` 恢复合规）。条件触发的场次由 :func:`plan` 按登记机械判定——触发而没跑齐、没触发却落了盘，都拒绝。
* 即使出现双参照 6 / 6 的候选，也只写入「复核提名名单」（登记第 5 节第 4 条）；本阶段绝不解封 ``2026-06-01`` 起的封存盲测集。

入口 ``scripts/compare_phase23.py``（``--plan`` 只打印触发判定与应有的落盘清单，不生成报告）。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import backtester as bt
from . import batch2_features as b2f
from . import cells as ce
from . import compare_p19 as c19
from . import compare_p20 as c20
from . import compare_p21 as c21
from . import compare_p22 as c22
from . import compare_p9 as c9
from . import dsr
from . import eval_common as ec
from . import pipeline as ai
from .report import jsonable

STAGE = "阶段二十三 Batch 2 正交扩维、因果 Regime 缩放与异构预测融合 · 横向对比"
OUT_DIR = ce.P23_OUT_DIR
RUNS_DIR = ce.P23_RUNS_DIR
REPORT = "comparison"
DECAY_REPORT = "regime_decay_audit"
MATRIX_PATH = "docs/phase23_matrix.yaml"
BASE_TAG: str = c20.BASE_TAG
STRESS_TAG = "0.1500%"
BOOT: dict[str, Any] = dict(c20.BOOT)
RECENT: str = c20.RECENT
RECENT_START, RECENT_END = c20.RECENT_START, c20.RECENT_END
LEVEL_TAGS: tuple[str, ...] = c20.LEVEL_TAGS
TURNOVER_CAP = float(ec.G2_PROMOTION["turnover_max"])
DSR_PASS = float(dsr.DSR_PASS)
PHASE_FLOOR_TARGET = 0.90  # 6 相位下限的观察目标（只观察、不作一票否决）
IDENTITY_TOL = 1e-9  # 账务恒等式误差的上限（登记第 5 节第 4 条：≥ 1e-9 即中止）
POOL_KEYS: tuple[str, ...] = c21.POOL_KEYS
POOL_UNTIL = "阶段二十三"  # 第七项的试验池只计本阶段及更早入库的运行
DEV_END_TEXT, SEAL_TEXT = "2026-05-31 23:00:00", "2026-06-01 00:00:00"
GROUPS = ("g1", "g2", "g3")
ENSEMBLE = [[42, 1042, 2042], [1024, 2024, 3024], [2026, 3026, 4026]]
TIER_DB03 = (0.0020, 0.0004, 0.03)

# Track 1：代号 → 运行名
LGBM_RUNS: dict[str, str] = {"L0_v2": "p23_lgbm_base_v2", "L_P": "p23_lgbm_p", "L_PM": "p23_lgbm_pm"}
MLP_RUNS: dict[str, str] = {"M0_v2": "p23_mlp_base_v2", "M_P": "p23_mlp_p", "M_PM": "p23_mlp_pm"}
MLP_ALT_RUNS: dict[str, str] = {"M0_v2_R2": "p23_mlp_base_v2_r2", "M_P_R2": "p23_mlp_p_r2", "M_PM_R2": "p23_mlp_pm_r2"}
TRAINING_RUNS: dict[str, str] = {**LGBM_RUNS, **MLP_RUNS}
ALL_RUNS: dict[str, str] = {**TRAINING_RUNS, **MLP_ALT_RUNS}
CODE_OF_RUN: dict[str, str] = {run_id: code for code, run_id in ALL_RUNS.items()}
R2_OF: dict[str, str] = {"M0_v2_R2": "M0_v2", "M_P_R2": "M_P", "M_PM_R2": "M_PM"}
FAMILIES: dict[str, dict[str, Any]] = {  # K7 的 batch2_blend 按家族判定（MLP 取 R1 主评估；R2 视图只披露）
    "lgbm": {"base": "L0_v2", "candidates": ("L_P", "L_PM")},
    "mlp": {"base": "M0_v2", "candidates": ("M_P", "M_PM")},
}
FAMILIES_R2: dict[str, dict[str, Any]] = {"mlp": {"base": "M0_v2_R2", "candidates": ("M_P_R2", "M_PM_R2")}}
TRACK1_CANDIDATES: tuple[str, ...] = ("L_P", "L_PM", "M_P", "M_PM")
TRACK1_R2_VIEW: tuple[str, ...] = ("M_P_R2", "M_PM_R2")
REF_RUNS: dict[str, str] = {"G2-0-new": "p18_or_g2_0"}  # 新基线：Phase 19 的 P0 重放（统一 P0 执行基线上的 G2-0）
LEGACY_RUNS: dict[str, str] = {"R1-db03": "p22_r1_six", "R2-db03": "p22_r2_six"}  # K11 的 legacy 同 28 维对照
REGISTERED, REGISTERED_RUN = "G2-0-registered", "p13a_base"
RULE_RUN = c9.P23_RULE_RUN

# Track 2：必跑两场；条件触发的场次由 plan 判定后才有
MANDATORY_BLENDS: dict[str, str] = {"BL_28_R1": "p23_blend_base_v2_r1", "BL_28_R2": "p23_blend_base_v2_r2"}
B2_BLENDS: dict[str, str] = {"BL_B2_R1": "p23_blend_b2_r1", "BL_B2_R2": "p23_blend_b2_r2"}
BLEND_SIDE_OF: dict[str, tuple[str, str]] = {  # 必跑两场照录矩阵：(左侧 A = LGBM, 右侧 B = MLP)
    "p23_blend_base_v2_r1": ("p23_lgbm_base_v2", "p23_mlp_base_v2"), "p23_blend_base_v2_r2": ("p23_lgbm_base_v2", "p23_mlp_base_v2_r2"),
}
REGIME_RUN = ce.P23_REGIME_OVERLAY_RUN
REGIME_CELLS = (f"{REGIME_RUN}_a", f"{REGIME_RUN}_d")
REGIME_CODES = {f"{REGIME_RUN}_a": "REGIME_A", f"{REGIME_RUN}_d": "REGIME_D"}

# K6：对每个模式单独判定，三式同时成立才放行
K6: dict[str, float] = {"min_positive_anchors": 2, "stress_collapse_tol": 0.10, "mean_gain_min": 0.02, "upper_bound_min": 0.10}
K7_RECENT_MIN = 0.80
REGIME_MODE_OF: dict[str, str] = {code: mode for mode, code in b2f.REGIME_MODE_LABELS.items()}  # 胜出模式的代号 → 开关取值（R0_DEF → defensive）
OBS: dict[str, float] = {"reject_notional_max": 0.01, "constrained_drawdown_max": 0.10, "neff_baseline": 2.78}  # 矩阵 evaluation.observation_targets

P23_CAVEATS: tuple[str, ...] = (
    "D-G3F3 锚点按登记走 D 路径（resize_fraction 0.5），Track 0 的基准 / 两模式 / T−2 共 5 格都是 D；其余两个锚点走 A 路径。",
    "锚点执行档：db03 取矩阵 tier_db03，D-G3F3 取 db06_p21 = entry 0.0030 / exit 0.0006 / 死区 0.06（裁决 K2）。",
    "G2-0-new 的规则取 p18_or_c0_seq 并打开保守订单复核（与 Phase 22 cells.object_rules 同一做法）；六段核对用 p18_or_g2_0。",
    "K6 的三式（至少 2 个锚点 ΔSharpe > 0、0.15% 档回撤不超过 0.10、均值 > +0.02 且至少 1 个锚点的 90% 区间上界 > +0.10）是研发团队"
    "对 promotion_rule 的补齐读法；本报告同时列出各锚点 × 模式的 0.08% / 0.15% 原始数与配对区间。",
    "K7 的 batch2_blend：每个家族的「最佳 Batch 2 版本」按主评估（A 路径、db03、基准档、跨组中位）全期净夏普取最高的一场；MLP 取 R1 主评估，"
    "R2 视图只披露。达标 = 对同家族 strict_v2 28 维基线的 ΔSharpe 点估计 > 0 且近 10 折净夏普 ≥ 0.80。",
    "K11：strict_v2 − legacy 的三条并列对照是 L0_v2 − G2-0-new、M0_v2 的 R1 / R2 − R1-db03 / R2-db03、L0_v2 − p13a_base，读法见登记。",
    "第五项相关性用纯开发窗的 p23_ref_t3_dev（2023-12 ~ 2026-05 重叠窗）恢复合规判定；旧报告里含封存期的相关性数字不改写。",
    "全部判决只描述；即使出现双参照 6 / 6 的候选也只进「复核提名名单」，封存盲测集（2026-06-01 起）与实盘前瞻封存区一个字节都没有读。",
)


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX_PATH).read_text(encoding="utf-8"))


def boot_settings(boot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    source = BOOT if boot is None else boot
    return {key: float(value) if key == "confidence" else int(value) for key, value in source.items()}


def _median(values: Sequence[Any]) -> float | None:
    clean = [float(value) for value in values if value is not None and not (isinstance(value, float) and np.isnan(value))]
    return float(np.median(clean)) if clean else None


# --------------------------------------------------------------------------------------
# 读入与核对：先核落盘状态与登记，再读字节
# --------------------------------------------------------------------------------------
def registered_cells(
    matrix: Mapping[str, Any], *, blend_runs: Sequence[str] = (), regime_blend: str | None = None, regime_mode: str | None = None
) -> list[ce.Cell23]:
    return ce.p23_all_cells(matrix, blend_runs=tuple(blend_runs), regime_blend=regime_blend, regime_mode=regime_mode)


def load_cells(root: Path, cells: Sequence[ce.Cell23], *, exact: bool = True) -> dict[str, dict[str, Any]]:
    """Phase 23 零重训格的入库汇总（格 → ``summary.json``）：任何一格不是 completed 即拒绝，读任何一格之前先核落盘状态。
    ``exact``（整份报告用）另要求格目录里没有登记之外的格；只读一部分格（如 Track 0 的触发判定）时传 False。"""
    runs = root / RUNS_DIR
    for cell in cells:
        state = ce.cell_state(runs / cell.id)
        if state["state"] != ce.STATE_COMPLETED:
            raise FileNotFoundError(f"格 {cell.id} 的落盘状态是 {state['state']}（{state.get('marker')}），不是 {ce.STATE_COMPLETED}：不读取它的汇总")
    summaries: dict[str, dict[str, Any]] = {}
    for cell in cells:
        summary = ec._read_summary(runs / cell.id / "summary.json")
        if str(summary.get("cell")) != cell.id:
            raise ValueError(f"格 {cell.id} 的汇总 cell 是 {summary.get('cell')!r}")
        summaries[cell.id] = summary
    extra = sorted({path.name for path in runs.iterdir() if path.is_dir()} - set(summaries))
    if extra and exact:
        raise FileNotFoundError(f"格目录里多出登记之外的格：{extra}")
    return summaries


def check_cell(root: Path, matrix: Mapping[str, Any], cell: ce.Cell23, summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一个格的登记核对（任何一项不符即报错）：窗口 / 阶段 / 路径 / 模式、规则与登记格定义逐键相同、集成组与成本档、恒等式、逐档指标重算、
    封存核验记录、全账户事后敞口观测齐全、预测文件的 SHA-256 与格汇总登记的相同；基准格另有 K4 核对。返回按资金档归一的恒等式最大误差等。"""
    label = f"格 {cell.id}"
    window = summary["window"]
    if (c22._day(window["start"]), c22._day(window["end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"{label} 的窗口 {window['start']} ~ {window['end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if summary.get("stage") != ce.P23_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P23_STAGE!r}")
    for key in ("track", "kind", "path", "mode", "defillama_lag", "constrained"):
        if summary.get(key) != getattr(cell, key):
            raise ValueError(f"{label} 汇总的 {key} 是 {summary.get(key)!r}，登记格是 {getattr(cell, key)!r}")
    if (summary.get("anchor") or "") != cell.anchor or (summary.get("prediction_run") or "") != cell.prediction_run:
        raise ValueError(f"{label} 的锚点 / 预测集与登记格不同")
    switches = summary["switches"]
    if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != "cs_demean" or switches.get("weight_state_mode") != "mtm":
        raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是阶段十的）：{switches}")
    expected = jsonable(ce._rules_dict(ce.p23_rules(root, matrix, cell)))
    landed = summary["rules"]
    unknown = sorted(set(landed) - set(expected))
    differ = [key for key, value in landed.items() if key in expected and value != expected[key]]
    if unknown or differ:
        raise ValueError(f"{label} 登记的规则与登记格定义算出的不同（多出 {unknown}，不同 {differ}）")
    single = cell.constrained
    tags = [BASE_TAG] if single else list(LEVEL_TAGS)
    groups = list(summary["groups"])
    c22.check_groups(label, groups, GROUPS)
    c22.check_cost_tiers(label, summary["cost"], tags)
    capital = float(summary["capital"])
    for group in groups:
        c22.require_series(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags)
    identity = max(c22._identity_error(summary["groups"][g]["levels"][t], f"{label} 的 {g} / {t} 档", capital) for g in groups for t in tags)
    if identity > IDENTITY_TOL:
        raise ValueError(f"{label} 的账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    seals.append(c22._seal_record(
        label, window["end"],
        [(f"{label} 的 {group} 组 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return"))
         for group in groups for tag in tags for block in (summary["groups"][group]["levels"][tag],)],
    ))
    verified = sum(c22.verify_tier_metrics(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags) for group in groups)
    watch = {group: block.get("exposure_watch") for group, block in summary["execution"].items()} if single else summary.get("execution_watch") or {}
    if set(watch) != set(GROUPS) or not all((watch[group] or {}).get("observed") for group in groups):
        raise ValueError(f"{label} 没有逐组的全账户事后敞口观测（execution_watch）")
    source, alt = ce.p23_prediction_source(root, matrix, cell)
    prefix = "predictions_alt_" if alt else "predictions_"
    for group in groups:
        path = source / f"{prefix}{group}.parquet"
        if not path.exists() or ai.sha256_file(path) != (summary.get("prediction_sha256") or {}).get(group):
            raise ValueError(f"{label} 的 {group} 组预测文件与汇总登记的 SHA-256 对不上：{path.as_posix()}")
    if cell.kind == "regime":
        if cell.mode == b2f.REGIME_OFF:
            check = summary.get("base_cross_check") or {}
            if check.get("anchor") != cell.anchor or not float(check.get("max_abs_diff", 1.0)) <= ce.P23_BASE_TOL:
                raise ValueError(f"{label} 是基准格，却没有通过 K4 基准核对：{check}")
        else:
            block = summary.get("regime") or {}
            if block.get("code") != bt.REGIME_CODE[cell.mode] or int(block.get("defillama_lag") or 0) != int(cell.defillama_lag):
                raise ValueError(f"{label} 的 Regime 登记与格定义不同：{block.get('code')} / T−{block.get('defillama_lag')}")
    return {"identity": identity, "n_verified": verified, "path": cell.path, "mode": cell.mode, "lag": int(cell.defillama_lag)}


def _expected_of(run_id: str) -> dict[str, Any]:
    """一场运行登记的配置要点（登记第 4.2 / 4.3 节）：模型类别、Batch 2 特征组、输入宽度；R2 评估与融合场另带来源。"""
    table: dict[str, dict[str, Any]] = {
        "p23_lgbm_base_v2": {"kind": "lgbm", "groups": None, "width": 28},
        "p23_lgbm_p": {"kind": "lgbm", "groups": ["pack_p"], "width": 31},
        "p23_lgbm_pm": {"kind": "lgbm", "groups": ["pack_p", "pack_m"], "width": 36},
        "p23_mlp_base_v2": {"kind": "mlp_multitask", "groups": None, "width": 28, "mlp": True},
        "p23_mlp_p": {"kind": "mlp_multitask", "groups": ["pack_p"], "width": 31, "mlp": True},
        "p23_mlp_pm": {"kind": "mlp_multitask", "groups": ["pack_p", "pack_m"], "width": 36, "mlp": True},
    }
    if run_id in table:
        return dict(table[run_id])
    alt = {"p23_mlp_base_v2_r2": "p23_mlp_base_v2", "p23_mlp_p_r2": "p23_mlp_p", "p23_mlp_pm_r2": "p23_mlp_pm"}
    if run_id in alt:
        return {**table[alt[run_id]], "alt": alt[run_id]}
    if run_id in BLEND_SIDE_OF:
        return {**table["p23_lgbm_base_v2"], "sides": BLEND_SIDE_OF[run_id]}
    if run_id in B2_BLENDS.values():
        return {**table["p23_lgbm_base_v2"], "b2": True}  # 两个源由 plan 按触发条件定（check_run 的 sides）
    raise KeyError(f"没有登记的运行：{run_id}")


def check_run(
    root: Path, run_id: str, summary: Mapping[str, Any], seals: list[dict[str, Any]], *, panel: Mapping[str, Any] | None,
    sides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """一场入库运行的登记核对：集成组 / 成本档 / 逐档指标重算 / 恒等式 / 封存（:func:`compare_p22.check_run_series`）之上，再核配置快照的
    登记键（strict_v2、统一 P0 基线、execution_watch、db03 执行档、特征组、集成分组）、汇总的输入宽度与 Batch 2 面板身份、R2 的来源与
    融合场的两个源（含组级预测文件的 SHA-256）。"""
    label = f"运行 {run_id}"
    expected = _expected_of(run_id)
    identity, seal, verified = c22.check_run_series(run_id, summary, GROUPS, label)
    seals.append(seal)
    flat = c20._snapshot_flat(root, run_id)
    want: dict[str, Any] = {
        "run.name": run_id, "model.kind": expected["kind"], "model.params.boundary_version": "strict_v2", "run.fold_cache": True,
        "diagnostics.training_curves": True, "trading.execution_watch": True, "trading.weak_entry_filter_quantile": 0.0,
        "data.end": DEV_END_TEXT, "data.sealed_from": SEAL_TEXT, "run.ensemble_groups": ENSEMBLE,
        "trading.entry_thresh": TIER_DB03[0], "trading.exit_thresh": TIER_DB03[1], "trading.rebalance_deadband": TIER_DB03[2],
        **{f"trading.{key}": True for key in c22.P0_SWITCHES},
    }
    if expected.get("mlp"):
        want.update({
            "model.params.short_slope_fixed": True, "model.params.cost_aware.lambda_fee": 0.30, "model.params.cost_aware.lambda_gross": 0.03,
            "model.params.trade_phases": [0, 4, 8, 12, 16, 20], "model.params.select_by_trade": True,
        })
        if "alt" not in expected and int(summary.get("workers") or 1) != 3:
            raise ValueError(f"{label} 没有用 --workers 3 跑（登记 K15）：workers = {summary.get('workers')!r}")
    if flat.get("window.batch2_feature_groups") != expected["groups"]:
        raise ValueError(f"{label} 的 Batch 2 特征组是 {flat.get('window.batch2_feature_groups')!r}，登记是 {expected['groups']!r}")
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    if summary.get("stage") != ai.STAGE_P23 or int(summary["model"]["n_features"]) != int(expected["width"]):
        raise ValueError(f"{label} 的阶段标注 / 输入宽度 {summary.get('stage')!r} / {summary['model']['n_features']} 不是 {ai.STAGE_P23!r} / {expected['width']}")
    batch2 = summary.get("batch2")
    if expected["groups"] is None:
        if batch2 is not None:
            raise ValueError(f"{label} 没有声明 Batch 2 特征组，汇总却登记了 {batch2!r}")
    else:
        if not batch2 or list(batch2.get("groups") or []) != expected["groups"]:
            raise ValueError(f"{label} 的汇总没有登记 Batch 2 特征组 {expected['groups']}")
        if panel is not None and (batch2.get("panel") or {}).get("identity") != panel:
            raise ValueError(f"{label} 读过的 Batch 2 面板与当前面板不是同一份（面板重新导出过）")
    reuse = summary.get("reused_predictions_from") or {}
    if "alt" in expected and (summary.get("reused_alt") is not True or str(reuse.get("run_id")) != expected["alt"] or reuse.get("alt") is not True):
        raise ValueError(f"{label} 应当是 {expected['alt']} 的并行选轮评估（--reuse-preds --reuse-alt），汇总登记的是 {reuse!r} / reused_alt = {summary.get('reused_alt')!r}")
    blend = summary.get("blend") or {}
    sources = blend.get("sources") or []
    if "sides" in expected or sides is not None:
        want_sides = list(sides) if sides is not None else list(expected["sides"])
        if [str(source.get("run_id")) for source in sources] != want_sides:
            raise ValueError(f"{label} 的两个源是 {[source.get('run_id') for source in sources]}，登记是 {want_sides}")
    for source in sources:
        folder = root / c9.DETAILS_DIR / str(source["run_id"])
        for group, digest in (source.get("prediction_sha256") or {}).items():
            path = folder / f"predictions_{group}.parquet"
            if not path.exists() or ai.sha256_file(path) != digest:
                raise ValueError(f"{label} 的源 {source['run_id']} 的 {group} 组预测文件与融合时读的不是同一份：{path.as_posix()}")
    return {
        "identity": identity, "n_verified": verified, "n_features": int(summary["model"]["n_features"]), "workers": int(summary.get("workers") or 1),
        "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"), "model": summary["model"].get("label"),
        "batch2": None if batch2 is None else {"groups": list(batch2["groups"]), "names": list(batch2.get("names") or [])},
        "sides": [str(source.get("run_id")) for source in sources] or None,
        "skipped_timestamps": {group: int(block.get("n_skipped_few_members", 0)) + int(block.get("n_skipped_flat", 0)) for group, block in (blend.get("groups") or {}).items()}
        if blend else None,
    }


def load_runs(
    root: Path, run_ids: Mapping[str, str], seals: list[dict[str, Any]], *, panel: Mapping[str, Any] | None,
    sides: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """多场入库运行的汇总与核对记录（缺任何一场即报错）。"""
    summaries = {code: ec._read_summary(root / ec.AI_DIR / run_id / "summary.json") for code, run_id in run_ids.items()}
    for code, run_id in run_ids.items():
        if str(summaries[code].get("run_id")) != run_id:
            raise ValueError(f"{code} 的汇总 run_id 是 {summaries[code].get('run_id')!r}，不是 {run_id!r}")
    checked = {code: check_run(root, run_id, summaries[code], seals, panel=panel, sides=None if sides is None else sides.get(code)) for code, run_id in run_ids.items()}
    return summaries, checked


def check_reference(root: Path, code: str, run_id: str, seals: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """参照的入库汇总（``p13a_base``、``p22_r1_six`` / ``p22_r2_six``）：与阶段二十二同一道核对。"""
    summary = ec._read_summary(root / ec.AI_DIR / run_id / "summary.json")
    identity, seal, verified = c22.check_run_series(run_id, summary, GROUPS, f"参照 {code}")
    seals.append(seal)
    return summary, {"identity": identity, "n_verified": verified}


def rule_reference(root: Path, run_id: str = RULE_RUN) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """T3_ASVOL 作为相关性参照的 (逐日序列, 证据状态)：与 :func:`compare_p19.rule_reference` 同一个转换，只是显式点名纯开发窗的
    ``p23_ref_t3_dev``（登记册 :data:`compare_p9.RULE_DEV_SOURCES`）；来源核验不通过照旧返回 ``(None, 证据)``，严禁从跨窗文件现切一段。"""
    t3, evidence = c9.rule_reference(root, run_id=run_id)
    if t3 is None or t3["daily"] is None:
        return None, evidence
    nav, dates = np.asarray(t3["daily"]["nav"], dtype=float), list(t3["daily"]["dates"])
    return {"dates": dates[1:], "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": t3["daily_source"]}, evidence


# --------------------------------------------------------------------------------------
# 视图与统计
# --------------------------------------------------------------------------------------
def contrast_set(
    views: Mapping[str, Mapping[str, Any]], contrasts: Mapping[str, Mapping[str, float]], settings: Mapping[str, Any], cache: dict[Any, Any],
) -> dict[str, Any]:
    """若干登记对照的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）：全期与近 10 折各有净夏普差与累计净收益差，
    另给登记口径的稳定性读法（:func:`compare_p19.stable_gain`）。"""
    out: dict[str, Any] = {}
    for name, weights in contrasts.items():
        entry: dict[str, Any] = {"weights": dict(weights)}
        for span, start in (("full", None), ("recent", RECENT_START)):
            entry[span] = {metric: c20.paired_contrast(views, weights, metric=metric, start=start, boot=settings, cache=cache) for metric in ("sharpe", "total_return")}
        entry["stable"] = c19.stable_gain(entry["full"], entry["recent"])
        out[name] = entry
    return out


def p23_promotion(
    views: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Any], correlation: Mapping[str, Any], candidates: Sequence[str], *,
    gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`eval_common.g2_core_checks`，未舍入数值），两套参照并列：``vs_registered`` = 正式参照 ``p13a_base``，
    ``vs_new_baseline`` = 统一 P0 执行基线上的 ``G2-0-new``（Phase 19 的 P0 重放）。"""
    thresholds = dict(ec.G2_PROMOTION)
    bases = {
        "vs_registered": {"run_id": REGISTERED_RUN, **c20._core(registered)},
        "vs_new_baseline": {"run_id": REF_RUNS["G2-0-new"], **c20._core(views["G2-0-new"])},
    }
    suspended = not bool(correlation.get("complete"))
    evidence = dict(correlation.get("evidence") or {})
    out: dict[str, Any] = {
        "recent_era": RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": thresholds, "candidates": {}, "divergence": {}, "item_divergence": {},
        "review_list": {}, "pending_review": {},
        "suspension": {"active": suspended, "item": "corr", "label": evidence.get("label") or c19.T3_MISSING_EVIDENCE,
                       "status": evidence.get("status") or "missing", "reason": evidence.get("reason") or ""},
        **bases,
    }
    for name, base in bases.items():
        for cand in candidates:
            stats = c20._core(views[cand])
            gain = None if stats["sharpe"] is None or base["sharpe"] is None else stats["sharpe"] - base["sharpe"]
            rho = (correlation.get("by_code", {}).get(cand) or {}).get("max_abs")
            checks = ec.g2_core_checks(
                gain=gain, recent=stats["recent_sharpe"], spread=stats["spread"], base_spread=base["spread"], turnover=stats["turnover"],
                rho=rho, correlation_complete=bool(correlation.get("complete")), gate_1=gate_1, sealed=sealed, thresholds=thresholds,
                recent_label=c9.P15_RECENT_LABEL, overlap_label=c9.P13_RULE_SEGMENT,
            )
            if suspended:
                checks["corr"] = {**checks["corr"], "suspended": True}
            passed = sum(1 for check in checks.values() if check["passed"])
            pending = [key for key, check in checks.items() if check.get("suspended")]
            out["candidates"].setdefault(cand, {})[name] = {
                "sharpe": stats["sharpe"], "recent_sharpe": stats["recent_sharpe"], "spread": stats["spread"], "turnover": stats["turnover"],
                "gain": gain, "checks": checks, "n_core_passed": passed, "passed": passed == len(checks), "pending": pending,
                "n_core_judged": len(checks) - len(pending),
                "failed": [key for key, check in checks.items() if not check["passed"] and not check.get("suspended")],
            }
        out["review_list"][name] = [cand for cand in candidates if out["candidates"][cand][name]["passed"]]
        out["pending_review"][name] = [cand for cand in candidates if out["candidates"][cand][name]["pending"] and not out["candidates"][cand][name]["failed"]]
    for cand in candidates:
        left, right = out["candidates"][cand]["vs_registered"], out["candidates"][cand]["vs_new_baseline"]
        if left["passed"] != right["passed"]:
            out["divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": c20.DIVERGENCE_SOURCE}
        elif left["failed"] != right["failed"]:
            out["item_divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": c20.DIVERGENCE_SOURCE}
    return out


# --------------------------------------------------------------------------------------
# Track 0：因果 Regime 风险缩放
# --------------------------------------------------------------------------------------
def track0_rows(matrix: Mapping[str, Any], views: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """三个锚点 × {基准, R0_DEF, R0_SYM} 的基准档 / 0.15% 档跨组中位净夏普与 ΔSharpe（Regime − 同锚点基准格）。"""
    rows: list[dict[str, Any]] = []
    for code, short in ce.P23_ANCHOR_SHORT.items():
        row: dict[str, Any] = {"anchor": code, "short": short, "base": f"p23_r0_base_{short}"}
        for tag in ("def", "sym"):
            row[tag] = f"p23_r0_{tag}_{short}"
        row["t2"] = {tag: f"p23_r0_{tag}_d_g3f3_t2" for tag in ("def", "sym")} if short == "d_g3f3" else None
        for key in ("base", "def", "sym"):
            view = views[row[key]]
            row[f"{key}_sharpe"], row[f"{key}_stress"], row[f"{key}_recent"] = view["sharpe"], view["cost"][STRESS_TAG]["sharpe"], view["recent_sharpe"]
            row[f"{key}_turnover"], row[f"{key}_drawdown"] = view["turnover"], view["max_drawdown"]
        for tag in ("def", "sym"):
            row[f"delta_{tag}"] = row[f"{tag}_sharpe"] - row["base_sharpe"]
            row[f"delta_stress_{tag}"] = row[f"{tag}_stress"] - row["base_stress"]
        rows.append(row)
    return rows


def track0_contrasts() -> dict[str, dict[str, float]]:
    """登记第 5 节第 3 条的 Track 0 对照：各锚点 R0_DEF − Base、R0_SYM − Base、T−2 − T−1（D-G3F3 × 两模式）。"""
    out: dict[str, dict[str, float]] = {}
    for code, short in ce.P23_ANCHOR_SHORT.items():
        for tag, name in (("def", "R0_DEF"), ("sym", "R0_SYM")):
            out[f"{name} − Base（{code}）"] = {f"p23_r0_{tag}_{short}": 1.0, f"p23_r0_base_{short}": -1.0}
    for tag, name in (("def", "R0_DEF"), ("sym", "R0_SYM")):
        out[f"T−2 − T−1（D-G3F3，{name}）"] = {f"p23_r0_{tag}_d_g3f3_t2": 1.0, f"p23_r0_{tag}_d_g3f3": -1.0}
    return out


def k6_verdict(rows: Sequence[Mapping[str, Any]], bootstrap: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """K6：对每个模式单独判定，(a)(b)(c) 三式同时成立才放行；两模式都放行时取三锚点均值 ΔSharpe 较大者为胜出模式。另核登记的停止判据。"""
    out: dict[str, Any] = {"rule": dict(K6), "modes": {}}
    for tag, name in (("def", "R0_DEF"), ("sym", "R0_SYM")):
        gains = [float(row[f"delta_{tag}"]) for row in rows]
        stress = [float(row[f"delta_stress_{tag}"]) for row in rows]
        upper = [bootstrap[f"{name} − Base（{row['anchor']}）"]["full"]["sharpe"]["ci_high"] for row in rows]
        a = sum(1 for gain in gains if gain > 0.0) >= int(K6["min_positive_anchors"])
        b = all(value >= -K6["stress_collapse_tol"] for value in stress)
        mean = float(np.mean(gains))
        c = mean > K6["mean_gain_min"] and any(value is not None and value > K6["upper_bound_min"] for value in upper)
        out["modes"][name] = {
            "n_positive_anchors": sum(1 for gain in gains if gain > 0.0), "a": a, "stress_deltas": stress, "b": b,
            "mean_gain": mean, "upper_bounds": upper, "c": c, "passed": bool(a and b and c),
        }
    passed = [name for name in ("R0_DEF", "R0_SYM") if out["modes"][name]["passed"]]
    out["passed_modes"] = passed
    out["winner"] = max(passed, key=lambda name: out["modes"][name]["mean_gain"]) if passed else None
    six = [entry["full"]["sharpe"] for name, entry in bootstrap.items() if "− Base" in name]
    median_gain = _median([block["point"] for block in six])
    out["stop_rule"] = {  # 三个锚点在两个模式上的配对区间全部跨 0 且中位增量 ≤ 0 → 证伪因果宏观择时
        "all_cross_zero": all(not block["excludes_zero"] for block in six), "median_gain": median_gain,
        "hit": bool(six) and all(not block["excludes_zero"] for block in six) and (median_gain is not None and median_gain <= 0.0),
    }
    out["promoted"] = bool(passed) and not out["stop_rule"]["hit"]
    return out


def track0_inputs(root: Path, matrix: Mapping[str, Any], seals: list[dict[str, Any]], settings: Mapping[str, Any], cache: dict[Any, Any]) -> dict[str, Any]:
    """Track 0 的 11 格：核落盘与登记 → 视图 → 登记对照的配对 Bootstrap → K6；另读衰减审计的入库 JSON。"""
    cells = {cell.id: cell for cell in registered_cells(matrix) if cell.track == "0"}
    summaries = load_cells(root, list(cells.values()), exact=False)
    checked = {cell_id: check_cell(root, matrix, cell, summaries[cell_id], seals) for cell_id, cell in cells.items()}
    views = {cell_id: c22.cell_view(summary) for cell_id, summary in summaries.items()}
    rows = track0_rows(matrix, views)
    for row in rows:  # 逐格登记：Regime 系数在回放窗口上的分布、事后敞口观测、K4 核对
        for key in ("base", "def", "sym"):
            summary = summaries[row[key]]
            row[f"{key}_regime"] = None if "regime" not in summary else {name: summary["regime"].get(name) for name in REGIME_STATS}
            row[f"{key}_k4"] = (summary.get("base_cross_check") or {}).get("max_abs_diff")
            watch = summary["execution_watch"]
            row[f"{key}_watch"] = {
                "complete": all(block["complete"] for block in watch.values()), "hours": sum(int(block["hours"]) for block in watch.values()),
                "longest": max(int(block["longest_hours"]) for block in watch.values()), "max_excess": max(float(block["max_excess"]) for block in watch.values()),
            }
        if row["t2"]:
            row["t2_sharpe"] = {tag: views[row["t2"][tag]]["sharpe"] for tag in ("def", "sym")}
            row["t2_regime"] = {tag: {name: summaries[row["t2"][tag]]["regime"].get(name) for name in REGIME_STATS} for tag in ("def", "sym")}
    bootstrap = contrast_set(views, track0_contrasts(), settings, cache)
    audit_path = root / OUT_DIR / f"{DECAY_REPORT}.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"缺少 Track 0 的衰减审计：{audit_path.as_posix()}")
    return {
        "cells": cells, "summaries": summaries, "checked": checked, "views": views,
        "facts": {"rows": rows, "paths": {row["short"]: cells[row["base"]].path for row in rows}, "contrasts": track0_contrasts(), "bootstrap": bootstrap,
                  "k6": k6_verdict(rows, bootstrap)},
        "decay": decay_summary(json.loads(audit_path.read_text(encoding="utf-8"))),
    }


REGIME_STATS = ("code", "defillama_lag", "mean", "p10", "p50", "p90", "share_at_low", "share_at_high", "share_neutral")


def decay_summary(audit: Mapping[str, Any]) -> dict[str, Any]:
    """全窗事后分位 vs 因果滚动分位衰减审计（只读入库 JSON）的要点：合成得分、两模式系数、逐指标与已实现三分位分离度
    （三个锚点基准格 0.08% 日收益按得分三分位分桶，高桶 − 低桶夏普差；因果对全窗）。"""
    realized = audit.get("realized") or {}

    def separation(block: Mapping[str, Any]) -> dict[str, Any]:
        causal, full = block["causal"], block["fullsample"]
        gap = full["high_minus_low_sharpe"] - causal["high_minus_low_sharpe"]
        return {
            "causal": causal["high_minus_low_sharpe"], "fullsample": full["high_minus_low_sharpe"], "gap": gap,
            "causal_low_high": [causal["buckets"]["low"]["sharpe"], causal["buckets"]["high"]["sharpe"]],
            "fullsample_low_high": [full["buckets"]["low"]["sharpe"], full["buckets"]["high"]["sharpe"]],
        }

    return {
        "generated_at": audit.get("generated_at"), "inputs": {key: (audit.get("inputs") or {}).get(key) for key in ("n_market_rows", "oos_start", "oos_end")},
        "score": (audit.get("score") or {}).get("all"), "score_eras": (audit.get("score") or {}).get("eras"),
        "multipliers": {mode: ((audit.get("multipliers") or {}).get(mode) or {}).get("all") for mode in ("defensive", "symmetric")},
        "indicators": [
            {"name": item["name"], "all": item["all"], "eras": [{key: era.get(key) for key in ("label", "spearman", "same_tercile")} for era in item.get("eras") or []]}
            for item in audit.get("indicators") or []
        ],
        "realized": {short: {group: separation(block) for group, block in groups.items()} for short, groups in realized.items()},
    }


# --------------------------------------------------------------------------------------
# Track 1：精简正交扩维
# --------------------------------------------------------------------------------------
def track1_contrasts() -> dict[str, dict[str, float]]:
    """登记第 5 节第 3 条的 Track 1 对照：各家族 Pack P − Base_v2、Pack PM − Base_v2、Pack PM − Pack P（MLP 的 R2 视图另列），K11 的四条。"""
    out: dict[str, dict[str, float]] = {}
    families = (("LGBM", ("L0_v2", "L_P", "L_PM")), ("MLP R1", ("M0_v2", "M_P", "M_PM")), ("MLP R2", ("M0_v2_R2", "M_P_R2", "M_PM_R2")))
    for family, (base, pack_p, pack_pm) in families:
        for name, (plus, minus) in (("Pack P − Base_v2", (pack_p, base)), ("Pack PM − Base_v2", (pack_pm, base)), ("Pack PM − Pack P", (pack_pm, pack_p))):
            out[f"{name}（{family}）"] = {plus: 1.0, minus: -1.0}
    out["strict_v2 − legacy：L0_v2 − G2-0-new"] = {"L0_v2": 1.0, "G2-0-new": -1.0}
    out["strict_v2 − legacy：M0_v2 − R1-db03"] = {"M0_v2": 1.0, "R1-db03": -1.0}
    out["strict_v2 − legacy：M0_v2_R2 − R2-db03"] = {"M0_v2_R2": 1.0, "R2-db03": -1.0}
    out["strict_v2 − legacy：L0_v2 − p13a_base"] = {"L0_v2": 1.0, REGISTERED: -1.0}  # 权重一律按视图的键（代号）
    return out


def k7_batch2(views: Mapping[str, Mapping[str, Any]], families: Mapping[str, Mapping[str, Any]] = FAMILIES) -> dict[str, Any]:
    """K7 的 ``batch2_blend`` 触发判定（纯函数）：每个家族的「最佳 Batch 2 版本」= 主评估（A 路径、db03、基准档、跨组中位）全期净夏普最高的那一场；
    它对同家族 strict_v2 28 维基线的 ΔSharpe 点估计 > 0 且近 10 折净夏普 ≥ 0.80 即该家族达标。任一家族达标 → 触发；融合的左右两侧各取达标
    家族的最佳版本，否则取 28 维基线。"""
    out: dict[str, Any] = {"recent_min": K7_RECENT_MIN, "families": {}, "triggered": False}
    picks: dict[str, str] = {}
    for family, block in families.items():
        scores = {code: views[code]["sharpe"] for code in block["candidates"]}
        best = max(scores, key=lambda code: (scores[code] is not None, scores[code] or 0.0))
        gain = None if scores[best] is None or views[block["base"]]["sharpe"] is None else scores[best] - views[block["base"]]["sharpe"]
        recent = views[best]["recent_sharpe"]
        ok = gain is not None and gain > 0.0 and recent is not None and recent >= K7_RECENT_MIN
        out["families"][family] = {"base": block["base"], "candidates": list(block["candidates"]), "scores": scores, "best": best, "gain": gain,
                                   "recent": recent, "qualified": bool(ok)}
        picks[family] = best if ok else block["base"]
    out["triggered"] = any(block["qualified"] for block in out["families"].values())
    if set(picks) == {"lgbm", "mlp"}:  # 只有一个家族的视图（MLP 的 R2 披露视图）不定义融合的两侧
        out["left"], out["right"] = picks["lgbm"], picks["mlp"]
    return out


def current_panel(root: Path) -> dict[str, dict[str, Any]]:
    """本机当前 Batch 2 面板的身份：与 :func:`batch2_features.default_panel_dir` 同一个位置，只是相对给定的仓库根
    （各场汇总登记的是它当时读过的那一份；重新导出过就对不上，报告拒绝生成）。"""
    return b2f.panel_identity(Path(root) / b2f.LOCAL_ROOT / b2f.PANEL_SUBDIR)


def track1_inputs(root: Path, seals: list[dict[str, Any]], panel: Mapping[str, Any]) -> dict[str, Any]:
    """Track 1 的九场运行（六场新训练 + 三场并行选轮评估）：核登记 → 视图。"""
    summaries, checked = load_runs(root, ALL_RUNS, seals, panel=panel)
    return {"summaries": summaries, "checked": checked, "views": {code: c20.summary_view(summary) for code, summary in summaries.items()}}


def decide(k6: Mapping[str, Any], views: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """条件触发的机械判定与**应有**的融合场清单（纯函数）：必跑两场照录矩阵；``batch2_blend`` 触发时另加 ``p23_blend_b2_r1`` / ``_r2``
    （左侧取达标的 LGBM 家族最佳版本、否则 ``L0_v2``；右侧取达标的 MLP 家族最佳版本、否则 ``M0_v2``，R2 用对应的并行选轮评估）；
    Track 0 放行时记下胜出模式——胜出融合（已跑融合里主评估全期净夏普最高的一场）要等融合场落盘之后才定。"""
    k7, k7_r2 = k7_batch2(views), k7_batch2(views, FAMILIES_R2)
    blends = dict(MANDATORY_BLENDS)
    sides: dict[str, tuple[str, str]] = {code: BLEND_SIDE_OF[run_id] for code, run_id in MANDATORY_BLENDS.items()}
    if k7["triggered"]:
        left, right = TRAINING_RUNS[k7["left"]], TRAINING_RUNS[k7["right"]]
        blends.update(B2_BLENDS)
        sides["BL_B2_R1"], sides["BL_B2_R2"] = (left, right), (left, MLP_ALT_RUNS[f"{k7['right']}_R2"])
    return {
        "k7": k7, "k7_r2": k7_r2, "blends": blends, "sides": sides,
        "regime": {"triggered": bool(k6["promoted"]), "code": k6["winner"], "mode": None if k6["winner"] is None else REGIME_MODE_OF[k6["winner"]]},
    }


def landed_blends(root: Path) -> dict[str, bool]:
    """已落盘的融合场（``reports/indep_ai/p23_blend_*/`` 里有 ``summary.json`` 的）→ 运行名 → True（只看目录与文件在不在，不读内容）。"""
    return {path.name: True for path in (root / ec.AI_DIR).glob("p23_blend_*") if path.is_dir() and (path / "summary.json").exists()}


def plan(root: Path, matrix: Mapping[str, Any] | None = None, *, panel: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Step 4 的运行清单：读 Track 0 的 11 格与 Track 1 的九场（核落盘与登记），算 K6 与 K7 的触发判定，给出应有的融合场、两个源、Regime 叠加、
    应有的零重训格数与各融合场的已落盘情况。``panel`` 缺省取当前 Batch 2 面板的身份（测试里注入）。"""
    matrix = load_matrix(root) if matrix is None else matrix
    seals: list[dict[str, Any]] = []
    settings, cache = boot_settings(), {}
    track0 = track0_inputs(root, matrix, seals, settings, cache)
    track1 = track1_inputs(root, seals, panel if panel is not None else current_panel(root))
    k6 = track0["facts"]["k6"]
    out = decide(k6, track1["views"])
    landed = landed_blends(root)
    # 只为数出应有的格：Regime 叠加的两格在 Track 0 放行时必有（胜出融合是哪一场要等融合场落盘之后才定，这里拿必跑的第一场占位）
    cells = registered_cells(matrix, blend_runs=tuple(out["blends"].values()), regime_blend=MANDATORY_BLENDS["BL_28_R1"] if out["regime"]["triggered"] else None,
                             regime_mode=out["regime"]["mode"])
    out.update({
        "k6": k6, "inputs": {"n_seals": len(seals), "sealed": c22.seal_verdict(seals, len(seals))["sealed"]},
        "landed": {run_id: landed.get(run_id, False) for run_id in out["blends"].values()},
        "landed_unexpected": sorted(set(landed) - set(out["blends"].values())),
        "cells": {"track0": len(track0["cells"]), "track1": sum(1 for cell in cells if cell.track == "1"),
                  "track2": sum(1 for cell in cells if cell.track == "2" and not cell.id.startswith(REGIME_RUN)), "regime_overlay": 2 if out["regime"]["triggered"] else 0},
    })
    return out


def track2_contrasts(
    blends: Mapping[str, str], sides: Mapping[str, tuple[str, str]], regime: Mapping[str, Any] | None,
) -> dict[str, dict[str, float]]:
    """登记第 5 节第 3 条的 Track 2 对照：各融合场 Blend − LGBM、Blend − MLP、Blend_D − Blend_A；触发时 Blend_B2 − Blend_28d（R1 对 R1、R2 对 R2）
    与 Regime 叠加两格对胜出融合的同路径主评估 / D 格。"""
    out: dict[str, dict[str, float]] = {}
    for code, run_id in blends.items():
        left, right = sides[code]
        out[f"Blend − LGBM（{code}）"] = {code: 1.0, CODE_OF_RUN[left]: -1.0}
        out[f"Blend − MLP（{code}）"] = {code: 1.0, CODE_OF_RUN[right]: -1.0}
        out[f"Blend_D − Blend_A（{code}）"] = {f"p23_d_{run_id[len('p23_'):]}": 1.0, code: -1.0}
    if "BL_B2_R1" in blends:
        out["Blend_B2 − Blend_28d（R1）"] = {"BL_B2_R1": 1.0, "BL_28_R1": -1.0}
        out["Blend_B2 − Blend_28d（R2）"] = {"BL_B2_R2": 1.0, "BL_28_R2": -1.0}
    if regime:
        code = regime["blend_code"]
        out["Regime_A − Blend_A（胜出融合）"] = {REGIME_CELLS[0]: 1.0, code: -1.0}
        out["Regime_D − Blend_D（胜出融合）"] = {REGIME_CELLS[1]: 1.0, f"p23_d_{regime['blend'][len('p23_'):]}": -1.0}
    return out


def overlay_facts(
    code: str, run_id: str, view_a: Mapping[str, Any], cell_views: Mapping[str, Mapping[str, Any]], cell_summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """一套预测的零重训叠加（K8 / 矩阵 zero_retrain_overlays）：D 路径连续数量格 + 1,000 U × 5 U / 10 U × A / D 四格受限。受限格报相对同路径
    连续数量的净夏普回撤、拒单名义占比（跨组中位）、残仓小时与全账户事后敞口观测（没量过不填零）；三项观察目标各自过线与否只描述。"""
    short = run_id[len("p23_"):]
    d = f"p23_d_{short}"
    out: dict[str, Any] = {"code": code, "run_id": run_id, "a": c20._kpi(view_a), "d": c20._kpi(cell_views[d]), "constrained": {}}
    for path in ("a", "d"):
        continuous = view_a if path == "a" else cell_views[d]
        for unit in (5, 10):
            cell_id = f"p23_{path}_{short}_k1000_u{unit}"
            summary, view = cell_summaries[cell_id], cell_views[cell_id]
            stats = summary["execution"]
            watch = {group: stats[group].get("exposure_watch") or {} for group in stats}
            reject = _median([stats[group]["rejected"]["share_of_requested"] for group in stats])
            drawdown = None if view["sharpe"] is None or continuous["sharpe"] is None else continuous["sharpe"] - view["sharpe"]
            complete = all(bool(watch[group].get("observed")) and bool(watch[group].get("complete")) for group in watch)
            measured = [group for group in watch if watch[group].get("observed")]
            out["constrained"][f"{path.upper()}_u{unit}"] = {
                "cell": cell_id, "sharpe": view["sharpe"], "recent_sharpe": view["recent_sharpe"], "drawdown": drawdown, "reject_share": reject,
                "reject_count": sum(int(stats[group]["rejected"]["count"]) for group in stats),
                "orders": sum(int(stats[group]["n_orders_requested"]) for group in stats), "fills": sum(int(stats[group]["fills"]["count"]) for group in stats),
                "watch_complete": complete,
                "watch_hours": sum(int(watch[group]["hours"]) for group in measured) if measured else None,
                "watch_longest": max((int(watch[group]["longest_hours"]) for group in measured), default=None),
                "watch_max_excess": max((float(watch[group]["max_excess"]) for group in measured), default=None),
                "residual_hours": _median([stats[group]["residual"]["hours"] for group in stats]),
                "pass": {
                    "reject": reject is not None and reject < OBS["reject_notional_max"],
                    "drawdown": drawdown is not None and drawdown <= OBS["constrained_drawdown_max"], "watch": complete,
                },
            }
    return out


def check_replay_run(replay: Mapping[str, Any], run_id: str, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Phase 19 P0 重放里的一场（新基线 ``G2-0-new``）：集成组、成本档与基准档逐组日收益的封存核验记录，基准档指标由日收益重算
    （与阶段二十二 :func:`compare_p22.build_p22_report` 的同一道核对；P0 重放只有基准档的逐组日收益）。"""
    label, run = f"P0 重放 {run_id}", replay["runs"][run_id]
    aggregate = run["aggregate"]
    c22.check_groups(label, aggregate["groups"], GROUPS)
    c22.check_cost_tiers(label, {"levels": aggregate["levels"], "base_tag": BASE_TAG}, LEVEL_TAGS)
    seals.append(c22._seal_record(
        label, run["window"]["oos_end"],
        [(f"{run_id} 的 {group} 组基准档", aggregate["per_group"][group]["daily_dates"], aggregate["per_group"][group]["daily_returns"],
          aggregate["per_group"][group]["levels"][BASE_TAG]["total_return"]) for group in aggregate["groups"]],
    ))
    for group in aggregate["groups"]:
        c22.verify_series_metrics(
            f"{label} 的 {group} 组基准档", {**aggregate["per_group"][group]["levels"][BASE_TAG], "daily_returns": aggregate["per_group"][group]["daily_returns"]}
        )
    return {"n_series": len(aggregate["groups"]), "right_edge": str(run["window"]["oos_end"])[:10]}


def build_p23_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, t3: dict[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
    panel: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十三横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错。
    ``t3`` / ``scan`` / ``panel``（相关性参照的逐日序列、DSR 的试验池扫描、Batch 2 面板的身份）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = boot_settings(boot)
    matrix = load_matrix(root)
    seals: list[dict[str, Any]] = []
    cache: dict[Any, Any] = {}
    panel = current_panel(root) if panel is None else panel
    track0 = track0_inputs(root, matrix, seals, settings, cache)
    track1 = track1_inputs(root, seals, panel)
    views: dict[str, dict[str, Any]] = dict(track1["views"])
    references: dict[str, dict[str, Any]] = {}
    references[REGISTERED], registered_check = check_reference(root, REGISTERED, REGISTERED_RUN, seals)
    views[REGISTERED] = registered = c20.summary_view(references[REGISTERED])
    replay = c20.load_p0_replay(root)
    views["G2-0-new"] = c20.replay_view(replay["runs"][REF_RUNS["G2-0-new"]])
    replay_check = check_replay_run(replay, REF_RUNS["G2-0-new"], seals)
    legacy: dict[str, Any] = {}
    for code, run_id in LEGACY_RUNS.items():
        references[code], legacy[code] = check_reference(root, code, run_id, seals)
        views[code] = c20.summary_view(references[code])
    # 条件触发：先判 K7（只要 Track 0 / 1 的数字），再读融合场；触发而没跑齐、没触发却落了盘，都拒绝
    decision = decide(track0["facts"]["k6"], track1["views"])
    blends, sides = decision["blends"], decision["sides"]
    blend_summaries, blend_checked = load_runs(root, blends, seals, panel=panel, sides=sides)
    blend_views = {code: c20.summary_view(summary) for code, summary in blend_summaries.items()}
    views.update(blend_views)
    landed = sorted(landed_blends(root))
    if landed != sorted(blends.values()):
        raise FileNotFoundError(f"融合场的落盘与触发判定不一致：已落盘 {landed}，应有 {sorted(blends.values())}（未触发严禁补跑，达触发必须跑齐）")
    regime = None
    if decision["regime"]["triggered"]:
        winner = max(blends, key=lambda code: (blend_views[code]["sharpe"] is not None, blend_views[code]["sharpe"] or 0.0))
        regime = {"blend": blends[winner], "blend_code": winner, "mode": decision["regime"]["mode"], "code": decision["regime"]["code"],
                  "sharpe": blend_views[winner]["sharpe"]}
    cells = registered_cells(matrix, blend_runs=list(blends.values()), regime_blend=None if regime is None else regime["blend"],
                             regime_mode=None if regime is None else regime["mode"])
    cell_summaries = load_cells(root, cells)
    cell_views, cell_checks = dict(track0["views"]), dict(track0["checked"])
    for cell in cells:
        if cell.track == "0":
            continue
        cell_checks[cell.id] = check_cell(root, matrix, cell, cell_summaries[cell.id], seals)
        cell_views[cell.id] = c22.cell_view(cell_summaries[cell.id])
    views.update(cell_views)
    if regime:
        views["REGIME_A"], views["REGIME_D"] = (cell_views[cell_id] for cell_id in REGIME_CELLS)
    # 参照证据、相关性与 G2 六项（两套参照并列）；sealed 只由封存核验记录产出
    t3_data, t3_evidence = rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    seal = c22.seal_verdict(seals, 1 + len(LEGACY_RUNS) + 1 + len(ALL_RUNS) + len(blends) + len(cells))
    seal["rule_reference"] = {key: t3_evidence[key] for key in ("status", "reason", "label")}
    correlation = c20.correlation_facts(views, t3_data, [*TRACK1_CANDIDATES, *TRACK1_R2_VIEW, *blends, *REGIME_CODES.values()], evidence=t3_evidence)
    promotion_1 = p23_promotion(views, registered, correlation, (*TRACK1_CANDIDATES, *TRACK1_R2_VIEW), gate_1=gate_1, sealed=seal["sealed"])
    promotion_2 = p23_promotion(views, registered, correlation, (*blends, *REGIME_CODES.values()), gate_1=gate_1, sealed=seal["sealed"])
    # 登记对照的配对 Bootstrap
    contrasts_1, contrasts_2 = track1_contrasts(), track2_contrasts(blends, sides, regime)
    bootstrap_1 = contrast_set(views, contrasts_1, settings, cache)
    bootstrap_2 = contrast_set(views, contrasts_2, settings, cache)
    # 零重训叠加、训练诊断、防空仓清单、6 相位下限
    overlays = {code: overlay_facts(code, run_id, views[code], cell_views, cell_summaries) for code, run_id in MLP_RUNS.items()}
    overlays.update({code: overlay_facts(code, run_id, views[code], cell_views, cell_summaries) for code, run_id in MLP_ALT_RUNS.items()})
    overlays.update({code: overlay_facts(code, run_id, blend_views[code], cell_views, cell_summaries) for code, run_id in blends.items()})
    training = {code: c20.training_facts(track1["summaries"][code], run_id) for code, run_id in TRAINING_RUNS.items()}
    local: dict[str, Any] = {code: c20.local_facts(root, run_id, track1["summaries"][code]) for code, run_id in ALL_RUNS.items()}
    local.update({code: c20.local_facts(root, run_id, blend_summaries[code]) for code, run_id in blends.items()})
    local.update({code: c20.local_facts(root, run_id, summary) for code, run_id, summary in (
        *((REGISTERED, REGISTERED_RUN, references[REGISTERED]),), *((code, run_id, references[code]) for code, run_id in LEGACY_RUNS.items()),
    )})
    local["G2-0-new"] = c20._replay_local(replay["runs"][REF_RUNS["G2-0-new"]])
    if regime:  # Regime 叠加格的逐单明细在阶段二十三的格明细目录（outputs/p23_cells/<格>/），读前同样与入库汇总交叉核对
        local.update({code: c22.cell_local_facts(root, cell_summaries[cell_id], ce.P23_DETAIL_DIR) for code, cell_id in zip(("REGIME_A", "REGIME_D"), REGIME_CELLS, strict=True)})
    table_1, table_2 = (REGISTERED, "G2-0-new", *LEGACY_RUNS, *ALL_RUNS), (*blends, *REGIME_CODES.values())
    flat = {code: c20.anti_flat(views[code], local.get(code)) for code in (*table_1, *table_2)}
    # 第七项观察门槛：试验池与 DSR
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    gate7 = c21.gate7_facts(scan_data, pool, {**ALL_RUNS, **blends})
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"start": c9.P13_DEV_START, "end": c9.P13_DEV_END, "n_folds": c9.P13_N_FOLDS}, "recent": RECENT, "boot": settings,
        "turnover_cap": TURNOVER_CAP, "identity_tol": IDENTITY_TOL, "phase_floor_target": PHASE_FLOOR_TARGET, "observation_targets": dict(OBS),
        "runs": dict(ALL_RUNS), "blends": dict(blends), "blend_sides": {code: list(side) for code, side in sides.items()},
        "blend_sources": {code: blend_checked[code]["sides"] for code in blends}, "blend_skipped_timestamps": {code: blend_checked[code]["skipped_timestamps"] for code in blends},
        "ref_runs": dict(REF_RUNS), "legacy_runs": dict(LEGACY_RUNS), "registered_run": {"code": REGISTERED, "run_id": REGISTERED_RUN},
        "rule_run": RULE_RUN, "batch2_panel": panel,
        "track0": {"rows": track0["facts"]["rows"], "paths": track0["facts"]["paths"], "contrasts": track0["facts"]["contrasts"],
                   "bootstrap": track0["facts"]["bootstrap"], "k6": track0["facts"]["k6"], "decay": track0["decay"],
                   "cells": {cell_id: cell_checks[cell_id] for cell_id in track0["cells"]}, "n_cells": len(track0["cells"])},
        "track1": {"contrasts": contrasts_1, "bootstrap": bootstrap_1, "promotion": promotion_1, "candidates": list(TRACK1_CANDIDATES),
                   "r2_view": list(TRACK1_R2_VIEW), "training": training, "overlays": {code: overlays[code] for code in overlays if code in ALL_RUNS}},
        "track2": {"contrasts": contrasts_2, "bootstrap": bootstrap_2, "promotion": promotion_2, "candidates": list(table_2),
                   "overlays": {code: overlays[code] for code in blends}, "regime": regime},
        "decision": decision,
        "kpi": {code: c20._kpi(views[code]) for code in (*table_1, *table_2)}, "table_codes_1": list(table_1), "table_codes_2": list(table_2),
        "cell_kpi": {cell.id: c20._kpi(cell_views[cell.id]) for cell in cells},  # 全部零重训格的总览数（Regime 叠加格另以代号出现在 kpi 里）
        "phase_floor": {code: c22.phase_floor(views[code]) for code in (*table_1, *table_2)},
        "robustness": {code: c20.robustness_facts(views[code]) for code in (*table_1, *table_2)},
        "anti_flat": flat, "local_facts_complete": {code: local.get(code) is not None for code in flat},
        "correlation": {"complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"], "evidence": correlation["evidence"],
                        "rule": {"run_id": RULE_RUN, "source": (t3_data or {}).get("source"), "n_days": len((t3_data or {}).get("returns") or [])}},
        "checks": {"runs": {**track1["checked"], **blend_checked}, "cells": cell_checks, "registered": registered_check, "legacy": legacy, "replay": replay_check,
                  "identity_max": max(block["identity"] for block in (*track1["checked"].values(), *blend_checked.values(), *cell_checks.values(), registered_check, *legacy.values())),
                  "n_verified_series": sum(block["n_verified"] for block in (*track1["checked"].values(), *blend_checked.values(), *cell_checks.values(), registered_check, *legacy.values()))
                  + replay_check["n_series"]},
        "gate7": {"threshold": DSR_PASS, "pool": {key: pool[key] for key in POOL_KEYS} | {"n_days": pool["window"]["n_days"]},
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7),
                  "n_passed_nraw": sum(gate7[code]["passed_nraw"] for code in gate7), "by_code": gate7},
        "seal_check": seal,
        "caveats": list(P23_CAVEATS),
    }
    data["decisions"] = p23_decisions(data)
    data["answers"] = p23_answers(data)
    return {"markdown": render_p23_markdown(data), "data": data}


# --------------------------------------------------------------------------------------
# 判决与首页四问（全部由 data 插值；不手打数字、不加粗结论）
# --------------------------------------------------------------------------------------
def p23_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """只描述的判决汇总：Track 0 的 K6、两个条件触发、两条线各自对两套参照的复核名单与「双参照都过」的候选（只进复核提名名单）。"""
    review: dict[str, Any] = {}
    for track, block in (("track1", data["track1"]), ("track2", data["track2"])):
        lists = block["promotion"]["review_list"]
        review[track] = {
            "vs_registered": list(lists["vs_registered"]), "vs_new_baseline": list(lists["vs_new_baseline"]),
            "dual_reference": [code for code in lists["vs_registered"] if code in lists["vs_new_baseline"]],
            "pending_review": {name: list(block["promotion"]["pending_review"][name]) for name in ("vs_registered", "vs_new_baseline")},
            "divergence": {code: dict(item) for code, item in block["promotion"]["divergence"].items()},
            "item_divergence": {code: dict(item) for code, item in block["promotion"]["item_divergence"].items()},
        }
    k6, k7 = data["track0"]["k6"], data["decision"]["k7"]
    return {
        "track0": {"passed_modes": list(k6["passed_modes"]), "winner": k6["winner"], "promoted": k6["promoted"], "stop_rule": dict(k6["stop_rule"])},
        "batch2_blend": {"triggered": k7["triggered"], "left": k7["left"], "right": k7["right"],
                         "families": {name: {key: block[key] for key in ("base", "best", "gain", "recent", "qualified")} for name, block in k7["families"].items()}},
        "regime_overlay": dict(data["decision"]["regime"]) | {"winner_blend": (data["track2"]["regime"] or {}).get("blend")},
        "review_list": review,
        "nomination": "只写入复核提名名单（不构成提名或晋级判定）",
        "scope": "单场汇总与单格汇总只描述；判决只在本横向对比里给出——是否进入盲测解封评审由研发团队书面决定，本阶段绝不解封 2026-06-01 起的封存盲测集。",
    }


def _n(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _s(value: Any, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):+.{digits}f}"


def _p(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{float(value):.{digits}%}"


def _ci(block: Mapping[str, Any]) -> str:
    if block.get("point") is None or block.get("ci_low") is None or block.get("ci_high") is None:
        return "—"
    return f"{float(block['point']):+.4f} [{float(block['ci_low']):+.4f}, {float(block['ci_high']):+.4f}]"


def _rng(block: Mapping[str, Any] | None) -> str:
    """跨集成组 / 跨折的中位数 [min, max]（``compare_p20._spread`` / ``eval_common._across_groups`` 的产物）。"""
    if not block or block.get("median") is None:
        return "—"
    return f"{float(block['median']):.4g} [{float(block['min']):.4g}, {float(block['max']):.4g}]"


def _yes(value: Any) -> str:
    return "是" if value else "否"


def _names(codes: Sequence[str]) -> str:
    return "、".join(codes) if codes else "无"


def _mark(check: Mapping[str, Any]) -> str:
    return "暂停判定" if check.get("suspended") else ("过" if check["passed"] else "未过")


def _cell(check: Mapping[str, Any], text: str) -> str:
    return f"{text}（{_mark(check)}）"


def p23_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问的直答（全部由 data 插值）。"""
    k6, boot0, decay, rows0 = data["track0"]["k6"], data["track0"]["bootstrap"], data["track0"]["decay"], data["track0"]["rows"]
    k7, promo_2 = data["decision"]["k7"], data["track2"]["promotion"]
    tol, gain_min, bound_min = float(K6["stress_collapse_tol"]), float(K6["mean_gain_min"]), float(K6["upper_bound_min"])

    def mode_line(name: str) -> str:
        block, tag = k6["modes"][name], ("def" if name == "R0_DEF" else "sym")
        upper = " / ".join(_s(boot0[f"{name} − Base（{row['anchor']}）"]["full"]["sharpe"]["ci_high"], 4) for row in rows0)
        return (
            f"{name}：(a) {_yes(block['a'])}（{block['n_positive_anchors']} / 3 个锚点 ΔSharpe > 0："
            + "、".join(f"{row['anchor']} {_s(row['delta_' + tag], 4)}" for row in rows0)
            + f"）；(b) {_yes(block['b'])}（0.15% 档 ΔSharpe，下限 −{tol:.2f}："
            + "、".join(f"{row['anchor']} {_s(row['delta_stress_' + tag], 4)}" for row in rows0)
            + f"）；(c) {_yes(block['c'])}（均值 {_s(block['mean_gain'], 4)}，门槛 > +{gain_min:.2f}；90% 区间上界 {upper}，门槛至少一个 > +{bound_min:.2f}）"
            + f" → {'放行' if block['passed'] else '不放行'}"
        )

    realized = [block for groups in decay["realized"].values() for block in groups.values()]
    ratios = [block["causal"] / block["fullsample"] for block in realized if block["fullsample"]]
    regime = ("放行" if k6["promoted"] else "不放行") + (f"，胜出模式 {k6['winner']}" if k6["winner"] else "") + "。"
    regime += mode_line("R0_DEF") + "。" + mode_line("R0_SYM") + "。"
    regime += f"停止判据（六个配对区间全部跨 0 且中位增量 ≤ 0）{'成立' if k6['stop_rule']['hit'] else '不成立'}（中位增量 {_s(k6['stop_rule']['median_gain'], 4)}）。"
    regime += (
        f"因果衰减：因果滚动分位对全窗事后分位，合成得分 Spearman {_n(decay['score']['spearman'], 4)}、同三分位 {_p(decay['score']['same_tercile'], 1)}，"
        + "、".join(f"{mode} 系数 Spearman {_n(block['spearman'], 4)} / 同三分位 {_p(block['same_tercile'], 1)}" for mode, block in decay["multipliers"].items())
        + "；三个锚点基准格上按得分三分位分桶的已实现高 − 低夏普差（9 条集成组账本），因果 "
        + f"{_n(min(block['causal'] for block in realized), 3)} ~ {_n(max(block['causal'] for block in realized), 3)}、"
        f"全窗 {_n(min(block['fullsample'] for block in realized), 3)} ~ {_n(max(block['fullsample'] for block in realized), 3)}，"
        f"因果 / 全窗的中位比 {_n(_median(ratios), 3)}。"
    )

    boot_1 = data["track1"]["bootstrap"]

    def family_line(family: str) -> str:
        parts = []
        for name in ("Pack P − Base_v2", "Pack PM − Base_v2"):
            entry = boot_1[f"{name}（{family}）"]
            parts.append(f"{name} {_ci(entry['full']['sharpe'])}（近 10 折 {_ci(entry['recent']['sharpe'])}）")
        return "；".join(parts)

    pool = data["gate7"]["pool"]
    features = (
        f"LGBM：{family_line('LGBM')}。MLP（R1 主评估）：{family_line('MLP R1')}。MLP（R2 并行选轮视图，只披露）：{family_line('MLP R2')}。"
        f"试验池加入 Phase 23 后 N_eff {float(pool['n_eff']):.4f}（n_raw {int(pool['n_raw'])}，基线 {OBS['neff_baseline']:.2f}）→ "
        + ("突破" if float(pool["n_eff"]) > OBS["neff_baseline"] else "没有突破")
        + f"；K7 batch2_blend {'触发' if k7['triggered'] else '不触发'}（左侧 {k7['left']}、右侧 {k7['right']}）。"
    )

    def pierce(code: str) -> dict[str, bool]:
        item = promo_2["candidates"][code]

        def both(key: str) -> bool:
            return bool(item["vs_registered"]["checks"][key]["passed"] and item["vs_new_baseline"]["checks"][key]["passed"])

        floor = data["phase_floor"].get(code)
        return {"sharpe": both("sharpe_gain"), "spread": both("seed_range"), "floor": floor is not None and floor >= PHASE_FLOOR_TARGET}

    boot_2 = data["track2"]["bootstrap"]
    parts = []
    for code in data["blends"]:
        left, right = data["blend_sides"][code]
        hit = pierce(code)
        parts.append(
            f"{code}（{left} + {right}）基准档净夏普 {_n(data['kpi'][code]['sharpe'])}，对左侧 LGBM {_ci(boot_2[f'Blend − LGBM（{code}）']['full']['sharpe'])}、"
            f"对右侧 MLP {_ci(boot_2[f'Blend − MLP（{code}）']['full']['sharpe'])}；夏普（对两套参照都 ≥ +0.15）{_yes(hit['sharpe'])}、"
            f"极差（对两套参照都更低）{_yes(hit['spread'])}、6 相位下限 {_n(data['phase_floor'].get(code), 3)}（目标 {PHASE_FLOOR_TARGET:.2f}）"
            f"→ 三项同时成立 {_yes(all(hit.values()))}"
        )
    if data["track2"]["regime"]:
        cell = data["track2"]["regime"]
        parts.append(
            f"Regime 叠加（{cell['code']}，{cell['blend']}）A 格 {_ci(boot_2['Regime_A − Blend_A（胜出融合）']['full']['sharpe'])}、"
            f"D 格 {_ci(boot_2['Regime_D − Blend_D（胜出融合）']['full']['sharpe'])}"
        )
    blend = "；".join(parts) + "。" if parts else "没有已落盘的融合场。"
    review = data["decisions"]["review_list"]
    review_parts = []
    for track, label in (("track1", "Track 1"), ("track2", "Track 2")):
        block = review[track]
        review_parts.append(
            f"{label}：对正式参照六项全过 {len(block['vs_registered'])} 个（{_names(block['vs_registered'])}），对新基线六项全过 "
            f"{len(block['vs_new_baseline'])} 个（{_names(block['vs_new_baseline'])}），双参照都过 {len(block['dual_reference'])} 个"
            f"（{_names(block['dual_reference'])}）→ 只写入复核提名名单"
        )
    return {"regime": regime, "features": features, "blend": blend, "review": "；".join(review_parts) + "。判决只描述；封存盲测集与实盘前瞻封存区一个字节都没有读。"}


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
KPI_HEADER: tuple[str, str] = (
    "| 代号 | 运行 | 全期净夏普 | 近 10 折净夏普 | 种子组极差 | 年化单边换手 | 累计净收益 | 日线最大回撤 | 6 相位下限 | max abs ρ（T3） | G2 六项（正式 / 新基线） |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
)
CONTRAST_HEADER: tuple[str, str] = (
    "| 对照 | 全期净夏普差 [90% 区间] | 近 10 折净夏普差 [90% 区间] | 全期累计净收益差 [90% 区间] | 稳定性读法 |",
    "| :--- | ---: | ---: | ---: | ---: |",
)
CHECK_HEADER: tuple[str, str] = (
    "| 候选 | 参照 | ① ΔSharpe ≥ +0.15 | ② 近 10 折 ≥ 0.80 | ③ 极差低于参照 | ④ 换手 ≤ 90× | ⑤ max abs ρ ≤ 0.20 | ⑥ Gate 1 与封存 | 过 / 判定项 |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
)
OVERLAY_HEADER: tuple[str, str] = (
    "| 受限格 | 格 | 净夏普 | 相对同路径连续数量的回撤 | 拒单名义占比（笔数 / 请求） | 残仓小时（跨组中位） | 事后敞口观测（覆盖完整 / 超限小时 / 最长连续 / 最大越限） |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
)


def _kpi_row(data: Mapping[str, Any], code: str) -> str:
    view = data["kpi"][code]
    promo = next((block["promotion"]["candidates"][code] for block in (data["track1"], data["track2"]) if code in block["promotion"]["candidates"]), None)
    passed = "—" if promo is None else f"{promo['vs_registered']['n_core_passed']} / {promo['vs_new_baseline']['n_core_passed']}"
    rho = (data["correlation"]["by_code"].get(code) or {}).get("max_abs")
    return (
        f"| {code} | `{view['run_id']}` | {_n(view['sharpe'], 4)} | {_n(view['recent_sharpe'], 4)} | {_n(view['spread'], 4)} | {_n(view['turnover'], 1)}× | "
        f"{_p(view['total_return'])} | {_p(view['max_drawdown'])} | {_n(data['phase_floor'].get(code), 3)} | {_n(rho)} | {passed} |"
    )


def _contrast_rows(block: Mapping[str, Any]) -> list[str]:
    return [
        f"| {name} | {_ci(entry['full']['sharpe'])} | {_ci(entry['recent']['sharpe'])} | {_ci(entry['full']['total_return'])} | {entry['stable']['label']} |"
        for name, entry in block.items()
    ]


def _check_rows(data: Mapping[str, Any], promo: Mapping[str, Any], codes: Sequence[str]) -> list[str]:
    rows = []
    for code in codes:
        for name, label in (("vs_registered", "正式参照 `p13a_base`"), ("vs_new_baseline", "新基线 `G2-0-new`")):
            item = promo["candidates"][code][name]
            checks = item["checks"]
            rows.append(
                f"| {code} | {label}（净夏普 {_n(promo[name]['sharpe'], 4)}、极差 {_n(promo[name]['spread'], 4)}） | "
                f"{_cell(checks['sharpe_gain'], _s(item['gain']))} | {_cell(checks['recent_sharpe'], _n(item['recent_sharpe'], 2))} | "
                f"{_cell(checks['seed_range'], _n(item['spread'], 4))} | {_cell(checks['turnover'], _n(item['turnover'], 1) + '×')} | "
                f"{_cell(checks['corr'], _n(checks['corr']['value']))} | {_cell(checks['gate_1'], ec.GATE_1_LABELS[data['gate_1']])} | {item['n_core_passed']} / {len(checks)} |"
            )
    return rows


def _overlay_rows(block: Mapping[str, Any]) -> list[str]:
    rows = []
    for key, part in block["constrained"].items():
        flag = part["pass"]
        watch = "—（没量过）" if part["watch_hours"] is None else (
            f"{_yes(part['watch_complete'])} / {part['watch_hours']} / {part['watch_longest']} / {_usdt(part['watch_max_excess'])}"
        )
        rows.append(
            f"| {key} | `{part['cell']}` | {_n(part['sharpe'], 4)} | {_s(part['drawdown'], 4)}（{'过' if flag['drawdown'] else '未过'}） | "
            f"{_p(part['reject_share'])}（{part['reject_count']} / {part['orders']}，{'过' if flag['reject'] else '未过'}） | {_n(part['residual_hours'], 0)} | {watch} |"
        )
    return rows


def _usdt(value: Any) -> str:
    """初始净值单位下的越限幅度（事后敞口观测）：不足 0.1 U 的保留四位小数，免得四舍五入成「0.00 U」像是没有越限。"""
    return "—" if value is None else f"{float(value):,.2f} U" if float(value) >= 0.1 else f"{float(value):.4f} U"


def _k4(value: Any) -> str:
    """K4 基准核对的最大绝对差：恰为 0 写作 0，否则一位小数的科学计数。"""
    return "—" if value is None else "0" if float(value) == 0.0 else f"{float(value):.1e}"


def _slice_header(kind: str) -> tuple[str, str]:
    names = [name for name, _, _ in (c9.P13_ERAS if kind == "eras" else c9.P13_CRASHES)]
    return "| 代号 | " + " | ".join(f"{name}（净夏普 / 累计净收益）" for name in names) + " |", "| :--- | " + " | ".join("---:" for _ in names) + " |"


def _slice_rows(data: Mapping[str, Any], codes: Sequence[str], kind: str) -> list[str]:
    rows = []
    for code in codes:
        cells = [
            f"{_n(data['robustness'][code][kind][name]['sharpe']['median'], 3)} / {_p(data['robustness'][code][kind][name]['total_return']['median'])}"
            for name, _, _ in (c9.P13_ERAS if kind == "eras" else c9.P13_CRASHES)
        ]
        rows.append(f"| {code} | " + " | ".join(cells) + " |")
    return rows


def render_p23_markdown(data: Mapping[str, Any]) -> str:
    answers, k6, boot = data["answers"], data["track0"]["k6"], data["boot"]
    seal, checks, t1, t2 = data["seal_check"], data["checks"], data["track1"], data["track2"]
    lines: list[str] = [
        f"# {STAGE}", "",
        f"> 生成时刻 {data['created_at']}。窗口性质：历史研究对照窗——21 折开发验证窗 {c9.P13_DEV_START} ~ {c9.P13_DEV_END}，按 AGENTS.md 属于开发与内部验证池。"
        " 只读入库汇总与零重训格，不重跑训练、不调参；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。"
        f" Gate 1：{ec.GATE_1_LABELS[data['gate_1']]}" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else "")
        + f"；封存核验 `sealed` = {_yes(data['sealed'])}（{seal['checked_inputs']} / {seal['expected_inputs']} 份输入、{seal['n_series']:,} 条逐组逐档日收益序列，"
        f"最晚末日 {seal['max_end']}）；账务恒等式最大误差 {checks['identity_max']:.3e}（上限 {IDENTITY_TOL:.0e}）；"
        f"由日收益重算过指标的序列 {checks['n_verified_series']} 条。", "",
        "## 首页四问", "",
        f"① **因果 Regime 缩放是否有效、因果衰减多大**：{answers['regime']}", "",
        f"② **Batch 2 正交特征在 LGBM 与 MLP 上各自带来多少增量、N_eff 是否突破 {OBS['neff_baseline']:.2f}**：{answers['features']}", "",
        f"③ **异构预测级融合能否同时击穿夏普、极差与 6 相位下限**：{answers['blend']}", "",
        f"④ **哪些候选进入复核名单**：{answers['review']}", "",
        f"配对 Bootstrap：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']} × {boot['confidence']:.0%} 区间；"
        "净夏普与累计净收益差都按跨集成组中位数计；「稳定改善 / 稳定退步 / 证据不足」沿用登记的读法。", "",
        "## 登记核对", "",
        f"- 输入：Track 0 的 {data['track0']['n_cells']} 格、Track 1 的 {len(data['runs'])} 场运行、参照 `{data['registered_run']['run_id']}` / "
        f"`{data['ref_runs']['G2-0-new']}`（Phase 19 P0 重放）/ {' / '.join(f'`{run_id}`' for run_id in data['legacy_runs'].values())}、"
        f"融合场 {' / '.join(f'`{run_id}`' for run_id in data['blends'].values())}、Track 1 / 2 的 {len(checks['cells']) - data['track0']['n_cells']} 个叠加格。",
        "- 每场运行都核了配置快照的登记键（strict_v2、统一 P0 基线、`execution_watch`、`db03` 执行档、Batch 2 特征组、集成分组）、输入宽度、"
        "汇总登记的 Batch 2 面板身份、R2 的来源、融合场两个源的组级预测 SHA-256；每个格都核了落盘状态、规则与登记格定义逐键相同、"
        "预测文件 SHA-256、逐档指标重算，基准格另核 K4。",
        "",
        "| 运行代号 | 运行 | 输入宽度 | 并行进程 | 恒等式最大误差 | 重算序列 | 用时（秒） |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {code} | `{run_id}` | {checked['n_features']} | {checked['workers']} | {checked['identity']:.3e} | {checked['n_verified']} | {_n(checked['elapsed_sec'], 0)} |"
            for code, run_id in data["runs"].items() for checked in (checks["runs"][code],)
        ),
        "",
        "| 融合 | 运行 | 两个源（A / B） | 恒等式最大误差 | 跳过的决策时点（成员不足 + 截面退化） |",
        "| :--- | :--- | :--- | ---: | ---: |",
        *(
            f"| {code} | `{data['blends'][code]}` | {' / '.join(f'`{side}`' for side in data['blend_sides'][code])} | {checks['runs'][code]['identity']:.3e} | "
            f"{sum(data['blend_skipped_timestamps'][code].values())} |" for code in data["blends"]
        ),
        "",
        "## Track 0 · 因果 Regime 风险缩放（零重训 11 格）", "",
        "| 锚点 | 路径 | 基准 0.08% | 基准 0.15% | R0_DEF 0.08% | R0_DEF 0.15% | R0_SYM 0.08% | R0_SYM 0.15% | ΔSharpe DEF / SYM（0.08%） | K4 基准核对 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {row['anchor']} | {data['track0']['paths'][row['short']]} | {_n(row['base_sharpe'], 4)} | {_n(row['base_stress'], 4)} | {_n(row['def_sharpe'], 4)} | "
            f"{_n(row['def_stress'], 4)} | {_n(row['sym_sharpe'], 4)} | {_n(row['sym_stress'], 4)} | {_s(row['delta_def'], 4)} / {_s(row['delta_sym'], 4)} | "
            f"{_k4(row['base_k4'])} |" for row in data["track0"]["rows"]
        ),
    ]
    lag = next((row for row in data["track0"]["rows"] if row["t2"]), None)
    if lag:
        lines.append(
            f"| T−2 滞后敏感性格（{lag['anchor']}，D 路径） | D | {_n(lag['base_sharpe'], 4)} | {_n(lag['base_stress'], 4)} | {_n(lag['t2_sharpe']['def'], 4)} | — | "
            f"{_n(lag['t2_sharpe']['sym'], 4)} | — | 对 T−1 {_s(lag['t2_sharpe']['def'] - lag['def_sharpe'], 4)} / {_s(lag['t2_sharpe']['sym'] - lag['sym_sharpe'], 4)} | — |"
        )
    lines += ["", *CONTRAST_HEADER, *_contrast_rows(data["track0"]["bootstrap"]), ""]
    for name in ("R0_DEF", "R0_SYM"):
        block = k6["modes"][name]
        lines.append(
            f"- K6 {name}：(a) {_yes(block['a'])}（{block['n_positive_anchors']} / 3）；(b) {_yes(block['b'])}；(c) {_yes(block['c'])}"
            f"（均值 {_s(block['mean_gain'], 4)}；区间上界 {' / '.join(_s(value, 4) for value in block['upper_bounds'])}）→ {'放行' if block['passed'] else '不放行'}。"
        )
    lines += [
        "", f"**K6 判定**：放行模式 {', '.join(k6['passed_modes']) or '无'}；胜出模式 {k6['winner'] or '无'}；停止判据"
        f"{'成立' if k6['stop_rule']['hit'] else '不成立'}（六个配对区间全部跨 0：{_yes(k6['stop_rule']['all_cross_zero'])}；中位增量 {_s(k6['stop_rule']['median_gain'], 4)}）。", "",
    ]
    decay = data["track0"]["decay"]
    lines += [
        f"衰减审计（全窗事后分位对因果滚动分位；只读诊断，生成于 {decay['generated_at'] or '—'}）：", "",
        "| 对象 | 小时数 | Spearman | 平均绝对差 | 同三分位 |", "| :--- | ---: | ---: | ---: | ---: |",
        f"| 合成得分 | {decay['score']['n']} | {_n(decay['score']['spearman'], 4)} | {_n(decay['score']['mean_abs_diff'], 4)} | {_p(decay['score']['same_tercile'], 1)} |",
        *(
            f"| 系数 {mode} | {block['n']} | {_n(block['spearman'], 4)} | {_n(block['mean_abs_diff'], 4)} | {_p(block['same_tercile'], 1)} |"
            for mode, block in decay["multipliers"].items()
        ),
        *(
            f"| 指标 {item['name']} | {item['all']['n']} | {_n(item['all']['spearman'], 4)} | {_n(item['all']['mean_abs_diff'], 4)} | {_p(item['all']['same_tercile'], 1)} |"
            for item in decay["indicators"]
        ),
        "", "| 已实现高 − 低三分位夏普差（逐集成组账本，因果 / 全窗） | g1 | g2 | g3 |", "| :--- | ---: | ---: | ---: |",
        *(f"| {short} | " + " | ".join(f"{_n(groups[g]['causal'], 3)} / {_n(groups[g]['fullsample'], 3)}" for g in GROUPS) + " |" for short, groups in decay["realized"].items()),
    ]
    coefficients = [
        (cell_id, block) for row in data["track0"]["rows"] for cell_id, block in (
            *((row[tag], row[f"{tag}_regime"]) for tag in ("def", "sym")),
            *(((row["t2"][tag], row["t2_regime"][tag]) for tag in ("def", "sym")) if row["t2"] else ()),
        )
    ]
    lines += [
        "", "Regime 系数（回放窗口上的分布）：", "",
        "| 格 | 均值 | P10 / P50 / P90 | 贴下限 | 贴上限 | 中性得分 |", "| :--- | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| `{cell_id}` | {_n(block['mean'], 4)} | {_n(block['p10'], 4)} / {_n(block['p50'], 4)} / {_n(block['p90'], 4)} | "
            f"{_p(block['share_at_low'])} | {_p(block['share_at_high'])} | {_p(block['share_neutral'])} |" for cell_id, block in coefficients
        ),
    ]
    watch = [row[f"{key}_watch"] for row in data["track0"]["rows"] for key in ("base", "def", "sym")]
    lines += [
        "", f"事后敞口观测（`execution_watch`，只观测；9 个主格）：覆盖完整 {_yes(all(block['complete'] for block in watch))}，超限小时合计 "
        f"{sum(block['hours'] for block in watch)}、最长连续 {max(block['longest'] for block in watch)} 小时、最大越限 {max(block['max_excess'] for block in watch):.4f}（初始净值单位）。",
        "",
        "## Track 1 · 精简正交扩维（strict_v2：LGBM × 3 + 六时点成本感知 MLP × 3，MLP 各带并行选轮评估 R2）", "",
        *KPI_HEADER, *(_kpi_row(data, code) for code in data["table_codes_1"]),
        "",
        "参照：`p13a_base`（正式参照，旧执行路径）、`G2-0-new`（Phase 19 的 P0 重放，统一 P0 执行基线上的新基线）、"
        "`R1-db03` / `R2-db03`（K11 的 legacy 同 28 维对照，已在 P0 基线上）。`M*_R2` 是同一场训练的并行选轮视图，只披露。",
        "", "### 登记对照的配对 Bootstrap", "", *CONTRAST_HEADER, *_contrast_rows(t1["bootstrap"]),
        "", "### G2 六项核心门槛（两套参照并列）", "", *CHECK_HEADER, *_check_rows(data, t1["promotion"], (*t1["candidates"], *t1["r2_view"])),
        "",
        f"- 复核名单：对正式参照 {_names(t1['promotion']['review_list']['vs_registered'])}；对新基线 {_names(t1['promotion']['review_list']['vs_new_baseline'])}；"
        f"双参照都过 {_names(data['decisions']['review_list']['track1']['dual_reference'])}（只写入复核提名名单）。",
        "- 第 5 项相关性：" + (
            f"合规判定（`{RULE_RUN}`，{data['correlation']['segment']}）" if data["correlation"]["complete"]
            else f"{data['correlation']['evidence'].get('label') or ''}——第 5 项暂停判定、不计通过"
        ) + "。",
        "", "### 第七项观察门槛（DSR，只观察）", "",
        "| 代号 | 中位集成组 DSR(N_eff) | DSR(N_raw) | PSR | 过线集成组 |", "| :--- | ---: | ---: | ---: | ---: |",
        *(
            f"| {code} | {_n(part['dsr_neff'], 4)} | {_n(part['dsr_nraw'], 4)} | {_n(part['psr'], 4)} | {part['n_passed']} / {part['n_units']} |"
            for code, part in data["gate7"]["by_code"].items()
        ),
        "",
        f"试验池（只计本阶段及更早入库的运行）：{data['gate7']['pool']['n_runs']} 场、n_raw {data['gate7']['pool']['n_raw']}、N_eff {float(data['gate7']['pool']['n_eff']):.4f}"
        f"（基线 {OBS['neff_baseline']:.2f}）、日频夏普方差 {float(data['gate7']['pool']['sr_var_daily']):.4e}、期望最大夏普（年化）按 N_eff "
        f"{float(data['gate7']['pool']['expected_max_sr']['n_eff']['annual']):.4f}、按 n_raw {float(data['gate7']['pool']['expected_max_sr']['n_raw']['annual']):.4f}；"
        f"门槛 DSR(N_eff) ≥ {DSR_PASS:.2f}：中位集成组过线 {data['gate7']['n_passed']} / {len(data['gate7']['by_code'])} 场，三个集成组全过 "
        f"{data['gate7']['n_all_groups_passed']} 场，DSR(N_raw) 过线 {data['gate7']['n_passed_nraw']} 场。",
    ]
    for track, title in ((t1, "Track 1 · MLP 六套预测"), (t2, "Track 2 · 融合场")):
        lines += ["", f"### 零重训叠加：{title}（D 路径连续数量 + 1,000 U 受限格）", ""]
        for code, block in track["overlays"].items():
            lines += [
                f"**{code}**（`{block['run_id']}`）：A 路径连续数量 净夏普 {_n(block['a'].get('sharpe'), 4)}、D 路径连续数量 净夏普 {_n(block['d'].get('sharpe'), 4)}"
                f"（年化单边换手 {_n(block['a'].get('turnover'), 1)}× → {_n(block['d'].get('turnover'), 1)}×）", "",
                *OVERLAY_HEADER, *_overlay_rows(block), "",
            ]
    lines += [
        "### 训练诊断（逐折登记；LGBM 在 CPU、MLP 在 CUDA 上以 3 个子进程按集成组并行）", "",
        "| 代号 | 拟合次数 | 参数量 | 用时（秒） | 训练秒数合计 | 验证损失中位 [min, max] | 最佳轮中位 [min, max] | 首轮即最佳的折 | 显存峰值（MB） | 费用 / 预测梯度比 | 总名义 / 预测梯度比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {code} | {facts['n_fits']} | {_n(facts['n_params'], 0)} | {_n(facts['elapsed_sec'], 0)} | {_n(facts['train_seconds'], 0)} | "
            f"{_rng(facts['val_loss'])} | {_rng(facts['best_epoch'])} | {facts['n_first_epoch_best']} | {_n(facts['peak_gpu_mb'], 0)} | "
            f"{_n((facts.get('grad') or {}).get('fee_over_pred'))} | {_n((facts.get('grad') or {}).get('gross_over_pred'))} |"
            for code, facts in t1["training"].items()
        ),
        "",
        "### 防空仓清单与 6 相位下限（跨组中位；本地账本缺失记「—」）", "",
        "| 代号 | 平均总敞口 | 持仓小时占比 | 最长空仓（天） | 按成交前权益折算的年化换手 | 成交明细行数 | 6 相位下限 | 本地账本 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        *(
            f"| {code} | {_n(data['anti_flat'][code]['avg_gross_exposure'])} | {_p(data['anti_flat'][code]['holding_share'], 1)} | "
            f"{_n(data['anti_flat'][code]['longest_flat_stretch_days'], 1)} | {_n(data['anti_flat'][code]['turnover_scaled'], 1)}× | "
            f"{_n(data['anti_flat'][code]['n_fills'], 0)} | {_n(data['phase_floor'].get(code), 3)} | {'齐全' if data['local_facts_complete'][code] else '缺'} |"
            for code in (*data["table_codes_1"], *data["table_codes_2"])
        ),
        "",
        "## Track 2 · 异构预测级融合（零重训）", "",
        f"触发判定：`batch2_blend` {_yes(data['decision']['k7']['triggered'])}（左侧 {data['decision']['k7']['left']}、右侧 {data['decision']['k7']['right']}）；"
        f"`regime_overlay` {_yes(data['decision']['regime']['triggered'])}"
        + (f"（胜出融合 `{t2['regime']['blend']}`，模式 {t2['regime']['code']} = `{t2['regime']['mode']}`）" if t2["regime"] else "") + "。",
        "",
        "公式：每个决策时点的截面上两侧各做 Z-score 后 50 / 50；评估档 db03；A 路径连续数量的主评估就是融合场自己的入库汇总。",
        "", *KPI_HEADER, *(_kpi_row(data, code) for code in data["table_codes_2"]),
        "", "### 登记对照的配对 Bootstrap", "", *CONTRAST_HEADER, *_contrast_rows(t2["bootstrap"]),
        "", "### G2 六项核心门槛（两套参照并列）", "", *CHECK_HEADER, *_check_rows(data, t2["promotion"], t2["candidates"]),
        "",
        f"- 复核名单：对正式参照 {_names(t2['promotion']['review_list']['vs_registered'])}；对新基线 {_names(t2['promotion']['review_list']['vs_new_baseline'])}；"
        f"双参照都过 {_names(data['decisions']['review_list']['track2']['dual_reference'])}（只写入复核提名名单）。",
        f"- Regime 叠加：{'已落盘' if t2['regime'] else '未触发、不补跑'}。",
    ]
    codes = (*data["table_codes_1"], *data["table_codes_2"])
    lines += [
        "", "## 稳健性复核（基准档日收益；跨集成组中位数）", "", "### 五档成本（含 Maker）的净夏普", "",
        "| 代号 | " + " | ".join(LEVEL_TAGS) + " | 年化单边换手 |", "| :--- | " + " | ".join("---:" for _ in LEVEL_TAGS) + " | ---: |",
        *(
            f"| {code} | " + " | ".join(_n(data['robustness'][code]['cost'][tag]['sharpe'], 3) if tag in data['robustness'][code]['cost'] else "—" for tag in LEVEL_TAGS)
            + f" | {_n(data['kpi'][code]['turnover'], 1)}× |" for code in codes
        ),
        "", "### 6 个相位（UTC）的净夏普", "",
        "| 代号 | " + " | ".join(f"UTC {hour:02d}" for hour in bt.PHASE_HOURS) + " | 6 相位下限 |",
        "| :--- | " + " | ".join("---:" for _ in bt.PHASE_HOURS) + " | ---: |",
        *(
            f"| {code} | " + " | ".join(_n(data['robustness'][code]['phases'].get(str(hour)), 3) for hour in bt.PHASE_HOURS)
            + f" | {_n(data['phase_floor'].get(code), 3)} |" for code in codes
        ),
        "", "### 三段时代（重点 2022-12 ~ 2023-11 低波动期）", "", *_slice_header("eras"), *_slice_rows(data, codes, "eras"),
        "", "### 三大崩盘切片", "", *_slice_header("crashes"), *_slice_rows(data, codes, "crashes"),
        "", "## 口径说明", "", *(f"{index}. {text}" for index, text in enumerate(data["caveats"], start=1)),
        "", "## 复现", "", "```bash",
        "uv run python scripts/compare_phase23.py --plan            # 只打印触发判定与应有的落盘清单，不生成报告",
        "uv run python scripts/compare_phase23.py --gate-1 passed --test-record <测试记录.json>   # 正式对比报告（测试记录由本入口 --record-tests 产出）", "```", "",
    ]
    return "\n".join(lines) + "\n"
