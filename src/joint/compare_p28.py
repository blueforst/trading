"""【联合层 · 阶段二十八】横向对比与 Track 4 的条件场（docs/PHASE28_REGISTER.md 第 3.4 / 3.5 节、第 5 节、口径 K28-13 ~ K28-17）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* 独立 AI 线：``K_AI28`` 的 19 个候选（Track 1 的 6 个零重训格、Track 2 的 4 场 LightGBM、Track 3 的 3 场 MLP + 3 场融合 + 3 个格）的登记核对与
  落盘 ``trigger.json`` 对重算结果的逐项一致性；规格书第 5 节的登记对照（零重训大小周期融合对 ``REGIME_D``、14 维特征的纯增量、端到端门控对纯多周期
  表征、适度扩容 + 原生多尺度对现役 28d 基线）各附 10 天循环区块 × 10,000 次配对 Bootstrap；
* Track 4：条件触发的 ``Q_v3``（``trigger.json`` 机械触发；未触发却落了盘、达触发却没有跑齐都拒绝——唯一例外是登记的 ``p28_q3_ms_aux`` 被联合层
  K26-13 的既有校验拒绝、且拒绝有留档）、五条晋级门禁、容量审计；另报第七项观察门槛（最新 DSR 试验池）。

Track 4 的条件触发只看 ``reports/indep_ai/phase28_multiscale/trigger.json``：

* ``MH_best`` 存在 → ``p28_q3_mh_replace``（近期窗 Classic，AI 腿 1.00× = MH_best 的组级预测 + 它实际使用的规则）；
* ``MS_best`` 存在 → ``p28_q3_ms_replace``；
* ``MS_aux`` 存在且 ``MS_best`` 不存在 → ``p28_q3_ms_aux``（主腿 24H REGIME_D 0.75× + 扩展腿 0.50× MS_aux，``shared_universe: true``）；
* 存在任一近期窗 ``Q_v3`` → ``p28_q3_best_mk``（胜出者的触价 Maker）与 ``p28_q3_best_5y``（胜出者的 5 年窗 + 触价 Maker）。

未触发的不补跑、触发了的必须跑齐。AI 段的六段配置取自预测源自己的配置，窗口换成近期窗的尾部子窗（口径 K18）；``trading`` = 来源配置的 ``trading`` 段
（K19：不写 ``execution_watch``）+ 格的覆写键（D 路径 / ``R0_DEF``），是训练 / 融合运行时就是它自己的 ``trading`` 段。入口 ``scripts/compare_phase28.py``；
产出 ``reports/joint/phase28_multiscale_native/comparison.{md,json}`` 与 ``capacity_audit.{md,json}``。
"""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..config import REPO_ROOT
from ..indep_ai import cells as ce
from ..indep_ai import compare_p9 as c9
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p22 as c22
from ..indep_ai import compare_p23 as c23
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..judge import metrics as mt
from . import compare_p24 as c24
from . import compare_p25 as c25
from . import compare_p26 as c26
from . import compare_p27 as c27
from . import quad_p24 as q24
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "AUX_BUDGET", "AUX_NAME", "BASE_TAG", "BASELINE_5Y", "BASELINE_RECENT", "BASELINE_RECENT_MK", "CLASSIC_RECENT", "MAIN_BUDGET", "MAIN_BUDGET_075", "MH_REPLACE", "MS_AUX",
    "MS_REPLACE", "OUT_DIR", "OVERRIDE_KEYS", "Q3_5Y", "Q3_LABELS", "Q3_MK", "REGIME_D_RUN", "STAGE", "TEMPLATES", "ai_inputs28", "ai_section28", "best_classic_q3_28",
    "build_p28_report", "capacity_existing28", "candidate28", "check_ai_input28", "check_joint_run28", "config28", "joint_specs28", "make_config28", "p28_answers",
    "p28_decisions", "plan_state28", "q3_plan28", "refusal28", "render_p28_markdown", "sha256_of", "trigger_consistency28", "trigger_path28", "write_capacity_outputs28",
]

STAGE = "阶段二十八 零重训信号层大小周期融合、14 维跨尺度长周期特征与适度扩容原生多尺度神经网络 mlp_multiscale · 双窗 Q_v3 联合大考与容量审计 · 横向对比"
OUT_DIR = "reports/joint/phase28_multiscale_native"
JOINT_DIR = "reports/joint"
REFUSAL_FILE = "ms_aux_refusal.json"  # p28_q3_ms_aux 触发了却被联合层既有校验拒绝时的留档（登记追加 2）
BASE_TAG: str = c24.BASE_TAG
MH_REPLACE, MS_REPLACE, MS_AUX = "p28_q3_mh_replace", "p28_q3_ms_replace", "p28_q3_ms_aux"
Q3_MK, Q3_5Y = "p28_q3_best_mk", "p28_q3_best_5y"
CLASSIC_RECENT: tuple[str, ...] = (MH_REPLACE, MS_REPLACE, MS_AUX)  # 近期窗 Classic Q_v3 的全部候选（不含 _mk / _5y 衍生场）
Q3_LABELS: dict[str, str] = {
    MH_REPLACE: "MH_best 主替换（AI 腿 1.00×）", MS_REPLACE: "MS_best 主替换（AI 腿 1.00×）", MS_AUX: "主 24H REGIME_D 0.75× + 扩展腿 0.50× MS_aux",
    Q3_MK: "胜出候选的触价 Maker 核验", Q3_5Y: "胜出候选的 5 年窗",
}
TEMPLATES: dict[str, str] = {"recent": "configs/joint/p24_q_regd_10_net.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"}
MAIN_BUDGET = {"target_vol_ann": 0.15, "max_single_weight": 0.15, "max_gross_leverage": 1.00, "net_exposure_cap": 0.20, "portfolio_vol_target_ann": 0.15}
MAIN_BUDGET_075 = {"target_vol_ann": 0.1125, "max_single_weight": 0.1125, "max_gross_leverage": 0.75, "net_exposure_cap": 0.15, "portfolio_vol_target_ann": 0.1125}  # 登记 3.5 / K28-14 的显式数值
AUX_BUDGET = {"target_vol_ann": 0.075, "max_single_weight": 0.075, "max_gross_leverage": 0.50, "net_exposure_cap": 0.10, "portfolio_vol_target_ann": 0.075}  # 0.50×，阶段二十六 K26-13 的同一组显式数值
AUX_NAME = "ms_aux"
AI_SECTIONS: tuple[str, ...] = ("run", "data", "universe", "folds", "window", "model")  # 尾部子窗闸逐键核对的六段（seeds 在 run 里）
AI_OPTIONAL: tuple[str, ...] = ("cost", "diagnostics")
OVERRIDE_KEYS: tuple[str, ...] = ("resize_fraction", "regime_scale_mode", "regime_defillama_lag")  # 零重训格叠在来源规则上的覆写键（D 路径 / R0_DEF；K28-14）
SPOT_COLLATERAL_CLASSIC = 0.0  # Classic：分离钱包，现货不做质押折算
# 横向对比
POOL_UNTIL = "阶段二十八"  # 第七项的试验池只计本阶段及更早入库的运行
STRESS_TAG = "0.1500%"
MAKER_TAG: str = c25.MAKER_TAG
GROUPS: tuple[str, ...] = c25.GROUPS
RECENT: str = c25.RECENT
JOINT_TAGS: tuple[str, ...] = c24.JOINT_TAGS
TAKER_TAGS: tuple[str, ...] = c24.TAKER_TAGS
LEVEL_TAGS: tuple[str, ...] = c24.LEVEL_TAGS
WINDOWS: dict[str, dict[str, Any]] = c26.WINDOWS
SEGMENTS28: tuple[tuple[str, str, str, int], ...] = c26.SEGMENTS26  # 早期段 / 近期段 / 全期（与阶段二十六 / 二十七同一组窗口）
AI_DIR = ec.AI_DIR
REGIME_D_RUN = ce.P25_REGIME_D_RUN  # 对照的参照：Phase 23 的 Top-20 24H REGIME_D 格
BASELINE_RECENT, BASELINE_RECENT_MK = c27.BASELINE_RECENT, c27.BASELINE_RECENT_MK  # p24_q_regd_10_net / p24_q_regd_10_net_mk
BASELINE_5Y = c27.BASELINE_5Y  # p26_q_v2_5y
BASELINE_BOOK: dict[str, float] = dict(c27.BASELINE_BOOK)
ACCOUNT_KEYS: tuple[str, ...] = c27.ACCOUNT_KEYS
CHECK_NAMES: dict[str, str] = {
    "sharpe_008_or_low_mdd": "① 0.08% ≥ 1.65（或 ≥ 1.58 且回撤 > -12%）", "sharpe_015": "② 0.15% ≥ 1.45", "recent10_sharpe_008": "③ 近 10 折 ≥ 1.95",
    "ann_turnover": "④ 换手 ≤ 65×", "abs_corr_vs_t3": "⑤ |ρ| T3 ≤ 0.15", "seed_range": "⑥ 极差 ≤ 0.25",
}
CONTRAST_GROUPS: tuple[tuple[str, str], ...] = (  # 规格书第 5 节的登记对照（四组）
    ("mh_vs_regime_d", "① 零重训大小周期融合（MH 6 格）− REGIME_D"),
    ("feature_increment", "② 14 维长周期特征的纯增量：p28_ms_lgbm_24h − p28_base_lgbm_p168；p28_ms_mlp_gate − p28_ms_mlp_28d_ablation"),
    ("gating_vs_representation", "③ 端到端动态门控 − 纯多周期表征反传：p28_ms_mlp_gate − p28_ms_mlp_24h"),
    ("native_vs_incumbent", "④ 适度扩容 + 原生多尺度对现役 28d 基线：p28_ms_blend_gate_reg_d − REGIME_D；双窗 Q_v3 − Q_v2"),
)
P28_CAVEATS: tuple[str, ...] = (
    "全部判决只描述开发与内部验证池上的已入库结果，不触发盲测解封；条件触发的运行未触发不补跑、触发了必须跑齐（p28_q3_ms_aux 被联合层 K26-13 既有校验拒绝的情形另以留档说明）。",
    "K_AI28 / K_AI28_AUX 的 ⑤ 以 p23_ref_t3_dev 为参照：候选的每个集成组与参照在共同日期上逐日对齐后取相关系数的绝对值，三个配对取中位数；参照缺证时不可判定、不算通过。",
    "配对 Bootstrap 只对净夏普与累计净收益两个可由日收益逐样本重算的统计量给出；换手是整段账本的汇总量、种子组极差是跨集成组的离散度，只报点估计与逐组范围。",
    "DSR 试验池只扫 reports/indep_ai/ 一级目录：Track 1 的 6 格与 Track 3 的 3 格在 phase28_*/runs/ 子目录、不进试验池（研发团队裁决 4 认可的既有口径）。",
)

_num, _pct, _int, _yes, _table = c25._num, c25._pct, c25._int, c25._yes, c25._table


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml(root: Path, rel: str) -> dict[str, Any]:
    return yaml.safe_load((root / rel).read_text(encoding="utf-8"))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def trigger_path28(root: Path) -> Path:
    return root / ce.P28_MS_OUT_DIR / ce.P28_MS_TRIGGER_FILE


# --------------------------------------------------------------------------------------
# Track 4：条件触发的机械清单
# --------------------------------------------------------------------------------------
def q3_plan28(trigger: Mapping[str, Any], classic_landed: Sequence[str]) -> list[str]:
    """条件运行的机械清单（登记第 5 节）：三个主替换 / 辅助场各看 trigger.json 的三个胜出者；存在任一近期窗 ``Q_v3``（已落盘的
    ``CLASSIC_RECENT``）→ 胜出候选的触价 Maker 核验与 5 年窗。返回按登记顺序的去重清单。"""
    mh, ms = trigger.get("MH_best") is not None, trigger.get("MS_best") is not None
    aux = trigger.get("MS_aux") is not None and not ms
    any_recent = bool(classic_landed)
    want = {MH_REPLACE: mh, MS_REPLACE: ms, MS_AUX: aux, Q3_MK: any_recent, Q3_5Y: any_recent}
    return [name for name in (MH_REPLACE, MS_REPLACE, MS_AUX, Q3_MK, Q3_5Y) if want[name]]


def best_classic_q3_28(recent_sharpes: Mapping[str, float | None]) -> str | None:
    """近期窗 Classic ``Q_v3`` 场里 ``0.08%`` 档跨组中位净夏普最高的一场（同分取登记顺序靠前；不含 ``_mk`` / ``_5y``）。"""
    order = [run_id for run_id in CLASSIC_RECENT if run_id in recent_sharpes and recent_sharpes[run_id] is not None]
    return max(order, key=lambda run_id: (recent_sharpes[run_id], -order.index(run_id))) if order else None


def joint_landed(root: Path, run_id: str) -> bool:
    """一场联合运行是否已经落盘（``reports/joint/<运行>/summary.json`` 存在；只有 ``outputs/`` 目录不算）。"""
    return (root / JOINT_DIR / run_id / "summary.json").is_file()


def _joint_median_sharpe(root: Path, run_id: str) -> float:
    summary = _load_json(root / JOINT_DIR / run_id / "summary.json")
    values = [float(summary["groups"][unit]["levels"][BASE_TAG]["metrics"]["sharpe"]) for unit in summary["groups"]]
    return float(statistics.median(values))


def refusal28(root: Path) -> dict[str, Any] | None:
    """``p28_q3_ms_aux`` 触发了却被联合层既有校验（K26-13）拒绝时的留档；没有即 ``None``。"""
    path = root / OUT_DIR / REFUSAL_FILE
    return _load_json(path) if path.is_file() else None


def plan_state28(root: Path) -> dict[str, Any]:
    """只读的触发清单：trigger.json 的三个胜出者、已落盘的 ``p28_q3_*``、近期窗 Classic 的胜出者、每一场条件运行的状态
    （landed / configured / pending / not_triggered / refused）。"""
    path = trigger_path28(root)
    if not path.is_file():
        raise SystemExit(f"K_AI28 的触发判定还没有落盘（{path.relative_to(root).as_posix()}）：Track 4 只在 trigger.json 写出之后判定")
    trigger = _load_json(path)
    landed = sorted(item.name for item in (root / JOINT_DIR).glob("p28_q3_*") if item.is_dir() and joint_landed(root, item.name))
    stale = sorted(item.name for item in (root / JOINT_DIR).glob("p28_q3_*") if item.is_dir() and not joint_landed(root, item.name))
    classic = [run_id for run_id in CLASSIC_RECENT if run_id in landed]
    sharpes = {run_id: _joint_median_sharpe(root, run_id) for run_id in classic}
    best = best_classic_q3_28(sharpes)
    plan = q3_plan28(trigger, classic)
    refused = refusal28(root)

    def status(name: str) -> str:
        if name not in plan:
            return "not_triggered"
        if name in landed:
            return "landed"
        if name == MS_AUX and refused is not None:
            return "refused"
        return "configured" if (root / "configs/joint" / f"{name}.yaml").is_file() else "pending"

    return {
        "trigger": trigger, "best_recent": {key: trigger.get(key) for key in ("MH_best", "MS_best", "MS_aux")}, "landed": landed, "stale": stale,
        "classic": classic, "sharpes": sharpes, "best": best, "plan": plan, "refused": refused,
        "status": {name: status(name) for name in (MH_REPLACE, MS_REPLACE, MS_AUX, Q3_MK, Q3_5Y)},
    }


# --------------------------------------------------------------------------------------
# Track 4：预测源 → AI 段 → 配置
# --------------------------------------------------------------------------------------
def candidate28(root: Path, best: Mapping[str, Any]) -> dict[str, Any]:
    """trigger.json 里一个胜出者的预测源登记（口径 K28-14）→ ``{"candidate", "track", "kind", "source", "dir", "rules", "config"}``：

    * Track 1 的 ``weighted`` 格：预测源是这一格自己落盘的 ``outputs/<格 ID>/``（``predictions_g*.parquet`` + 它的配置快照），规则 = 格汇总的 ``rules``；
    * Track 3 的格：预测源是它的融合运行 ``outputs/<prediction_run>/``，规则 = 格汇总的 ``rules``（含 D 路径 / Regime 覆写键）；
    * 训练 / 融合运行：预测源 ``outputs/<运行名>/``，规则 = 其配置的 ``trading`` 段。
    Track 1 的 ``macro_gate`` 格没有自己的组级预测文件（联合层的 ``entry_gate`` 接线未登记触发），按登记拒绝。"""
    name, kind, track = str(best["candidate"]), str(best["kind"]), str(best["track"])
    if kind == "cell":
        folder = ce.P28_MH_RUNS_DIR if track == "t1" else ce.P28_MS_RUNS_DIR
        summary = _load_json(root / folder / name / "summary.json")
        if track == "t1":
            if (summary.get("multi_horizon") or {}).get("mode") != "weighted":
                raise SystemExit(f"{name} 是 Track 1 的 macro_gate 格：联合层的 entry_gate 接线只在 MH_best 为 macro_gate 格时登记，本轮未触发，不能生成配置")
            source, config = name, f"{ce.LOCAL_ROOT}/{name}/config_snapshot.yaml"
        else:
            source, config = str(summary["prediction_run"]), f"configs/indep_ai/{summary['prediction_run']}.yaml"
        rules = dict(summary["rules"])
    else:
        source, config = name, f"configs/indep_ai/{name}.yaml"
        rules = dict(_load_yaml(root, config)["trading"])
    folder = root / ce.LOCAL_ROOT / source
    if not (folder / "summary.json").is_file() or not (folder / "config_snapshot.yaml").is_file():
        raise FileNotFoundError(f"{name} 的预测源 {folder.relative_to(root).as_posix()} 不完整（缺 summary.json 或 config_snapshot.yaml）")
    return {"candidate": name, "track": track, "kind": kind, "source": source, "dir": f"{ce.LOCAL_ROOT}/{source}", "rules": rules, "config": config}


def ai_section28(root: Path, cand: Mapping[str, Any], *, budget: Mapping[str, float], template: str = "recent") -> dict[str, Any]:
    """K28-14 的 AI 段：六段配置取自预测源自己的配置快照 / 配置，窗口换成模板的尾部子窗键（``data.start``、``folds.fit_start`` /
    ``oos_start`` / ``n_folds``，口径 K18）；``trading`` = 来源配置的 ``trading`` 段 + 格的覆写键（D 路径 ``resize_fraction`` / ``R0_DEF`` 两个
    Regime 键，只在预测源是格时叠加），五个预算键换成 ``budget``（与来源的 1.00× 预算核对）；按阶段二十四 K19 的既有口径不写
    ``execution_watch``（只观测、不改任何成交；独立 AI 线的格里它是登记的）。``reuse_preds`` 钉预测源目录，``reuse_preds_sha256`` 钉三份组级文件的 SHA-256。"""
    cfg = _load_yaml(root, str(cand["config"]))
    if "config" in cfg and "run" not in cfg:  # 配置快照文档：取 config 段
        cfg = cfg["config"]
    tpl = _load_yaml(root, TEMPLATES[template])["ai"]
    section: dict[str, Any] = {key: copy.deepcopy(cfg[key]) for key in AI_SECTIONS if key in cfg}
    for key in AI_OPTIONAL:
        if key in cfg:
            section[key] = copy.deepcopy(cfg[key])
    source_rules = dict(cand["rules"])
    for key, value in MAIN_BUDGET.items():
        if key not in source_rules or abs(float(source_rules[key]) - value) > 1e-12:
            raise SystemExit(f"{cand['candidate']} 的来源规则 {key} = {source_rules.get(key)!r} 不是 1.00× 预算的 {value!r}，不能按预算缩放")
    trading = {key: value for key, value in cfg["trading"].items() if key != "execution_watch"}
    if cand["kind"] == "cell":
        for key in OVERRIDE_KEYS:
            value = source_rules.get(key)
            if value is not None and value != ce.REGIME_OFF and not (key == "regime_defillama_lag" and int(value) == 1):
                trading[key] = value
    section["trading"] = {**trading, **{key: float(value) for key, value in budget.items()}}
    section["run"] = {**section["run"], "name": str(cand["source"])}
    section["data"] = {**section["data"], "start": tpl["data"]["start"]}
    section["folds"] = {**section["folds"], "fit_start": tpl["folds"]["fit_start"], "oos_start": tpl["folds"]["oos_start"], "n_folds": tpl["folds"]["n_folds"]}
    source_dir = root / str(cand["dir"])
    reps = ("g1", "g2", "g3")
    for rep in reps:
        if not (source_dir / f"predictions_{rep}.parquet").is_file():
            raise FileNotFoundError(f"{cand['candidate']} 的预测源 {cand['dir']} 里缺少 predictions_{rep}.parquet")
    return {
        "enabled": True, "reuse_preds": [str(cand["dir"])], "group_preds_mode": True,
        "reuse_preds_sha256": {rep: sha256_of(source_dir / f"predictions_{rep}.parquet") for rep in reps},
        **section,
    }


def _with_classic(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg["carry"]["account"]["spot_collateral_ratio"] = SPOT_COLLATERAL_CLASSIC  # Classic：显式写出 0.0（缺省值相同）
    return cfg


def config28(root: Path, name: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """一场条件运行的完整配置（内存里；常数只来自模板、trigger.json 与预测源）。"""
    best = state["best_recent"]
    if name in (MH_REPLACE, MS_REPLACE, MS_AUX):
        cfg = _with_classic(_load_yaml(root, TEMPLATES["recent"]))
        cfg.pop("extra_ai_legs", None)
        if name in (MH_REPLACE, MS_REPLACE):
            winner = best["MH_best"] if name == MH_REPLACE else best["MS_best"]
            if winner is None:
                raise SystemExit(f"{name} 触发了，但 trigger.json 里没有对应的胜出者")
            cfg["ai"] = ai_section28(root, candidate28(root, winner), budget=MAIN_BUDGET)
        else:
            if best["MS_aux"] is None or best["MS_best"] is not None:
                raise SystemExit(f"{name} 触发了，但 trigger.json 里 MS_aux = {best['MS_aux']}、MS_best = {best['MS_best']}")
            cfg["ai"]["trading"] = {**cfg["ai"]["trading"], **MAIN_BUDGET_075}
            leg = ai_section28(root, candidate28(root, best["MS_aux"]), budget=AUX_BUDGET)
            leg.pop("enabled")
            leg["run"] = {**leg["run"], "name": f"xai_{AUX_NAME}"}
            cfg["extra_ai_legs"] = [{"name": AUX_NAME, "budget": "0.50x", "shared_universe": True, **leg}]
    elif name == Q3_MK:
        if state["best"] is None:
            raise SystemExit(f"{name} 触发了，但没有已落盘的近期窗 Q_v3 胜出者")
        cfg = _with_classic(_load_yaml(root, f"configs/joint/{state['best']}.yaml"))
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
    elif name == Q3_5Y:
        if state["best"] is None:
            raise SystemExit(f"{name} 触发了，但没有已落盘的近期窗 Q_v3 胜出者")
        cfg = _with_classic(_load_yaml(root, f"configs/joint/{state['best']}.yaml"))
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
        five = _load_yaml(root, TEMPLATES["five_year"])
        for section in ("data", "panel_variant"):
            cfg[section] = copy.deepcopy(five[section])
        cfg["ai"]["data"]["start"] = five["ai"]["data"]["start"]
        cfg["ai"]["folds"] = copy.deepcopy(five["ai"]["folds"])
        for leg in cfg.get("extra_ai_legs") or []:
            leg["data"]["start"] = five["ai"]["data"]["start"]
            leg["folds"] = copy.deepcopy(five["ai"]["folds"])
    else:
        raise SystemExit(f"未登记的条件场 {name}")
    cfg["run"]["name"] = name
    return cfg


def make_config28(root: Path, name: str, state: Mapping[str, Any]) -> Path:
    """为触发了、但还没有配置的条件场生成 ``configs/joint/<名>.yaml``（只生成不存在的）。"""
    path = root / "configs/joint" / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的配置：{path.as_posix()}")
    cfg = config28(root, name, state)
    best = state["best_recent"]
    winners = "、".join(f"{key} = {(value or {}).get('candidate')}" for key, value in best.items())
    header = (
        f"crypto_xs_quant — 阶段二十八 Track 4 · 条件联合运行 · {name}\n"
        f"登记：docs/PHASE28_REGISTER.md 第 3.5 节 / 第 5 节、口径 K28-14；由 scripts/run_phase28_track4.py --make-configs 按 trigger.json（K_AI28）机械生成\n"
        f"（{winners}；{Q3_LABELS[name]}）。全部 Classic（spot_collateral_ratio 0.0）、内部轧差、盘后全永续腿保证金警戒；不做任何调参。\n"
        f"2026-06-01 起封存，一个字节都不读。\n"
        f"运行（串行、只跑一次；--no-stress）：uv run python scripts/run_phase12a_quad.py --config configs/joint/{name}.yaml --run-id {name} --no-stress\n"
    )
    path.write_text("# " + header.strip("\n").replace("\n", "\n# ") + "\n" + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------------------
# 独立 AI 线：19 个候选的登记核对与 K_AI28
# --------------------------------------------------------------------------------------
def _items(matrix: Mapping[str, Any], section: str, listed: str) -> dict[str, dict[str, Any]]:
    """矩阵某一节里一个清单（``mandatory_cells`` / ``mandatory_runs`` / …）→ ``{id: 登记项}``。"""
    return {str(item["id"]): dict(item) for item in matrix[section][listed]}


def _tier_ok(tier: Mapping[str, Any], entry: float, exit_: float, deadband: float) -> bool:
    return (float(tier["entry"]), float(tier["exit"]), float(tier["deadband"])) == (float(entry), float(exit_), float(deadband))


def check_ai_input28(root: Path, name: str, kind: str, folder: str, matrix: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一个候选（Track 1 / Track 3 的零重训格、Track 2 / Track 3 的训练场、Track 3 的融合运行）的登记核对（任何一项不符即报错）：窗口 / 阶段、
    集成组与成本档、逐档指标重算、账务恒等式、封存核验记录，另核配置快照里的登记键（标签跨度 / 清洗 / purge / strict_v2 / 统一 P0 基线 / 执行档 /
    集成分组 / 折缓存 / 训练曲线 / 14 维特征开关 / 融合模式 / 参数量）、融合的两个源、格的全部覆写键（信号模式 / 门槛 / D 路径 / R0_DEF / 多周期模式）。"""
    label = f"{'格' if kind == 'cell' else '运行'} {name}"
    summary = ce.p28_load_candidate(root, name, kind, folder)
    window = summary["window"]
    if summary.get("stage") != ce.P28_MH_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P28_MH_STAGE!r}")
    dev = (c22._day(window["start" if kind == "cell" else "oos_start"]), c22._day(window["end" if kind == "cell" else "oos_end"]), int(window["n_folds"]))
    if dev != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS) or (kind == "cell" and int(window["n_days"]) != len(c22.DEV_CALENDAR)):
        raise ValueError(f"{label} 的窗口 {dev} 不是登记的 21 折开发验证窗")
    if kind != "cell":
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
    snapshot = root / folder / name / "config_snapshot.yaml"
    flat = c20._flat(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["config"])  # 登记键核的是配置原文，不是解析后的参数
    model = summary.get("model") or {}
    want: dict[str, Any] = {
        "model.params.boundary_version": "strict_v2", "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT,
        "run.ensemble_groups": c23.ENSEMBLE, **{f"trading.{key}": True for key in c22.P0_SWITCHES}, "trading.execution_watch": True,
    }
    entry, exit_, deadband = (float(c23.TIER_DB03[0]), float(c23.TIER_DB03[1]), float(c23.TIER_DB03[2]))
    mode = fusion = None
    tier = None
    if kind == "cell":
        is_t1 = folder == ce.P28_MH_RUNS_DIR
        spec = (_items(matrix, ce.P28_MH_SECTION, "mandatory_cells") if is_t1 else _items(matrix, ce.P28_MS_SECTION, "mandatory_cells"))[name]
        source = str(summary["prediction_run"]).replace("\\", "/").rsplit("/", 1)[-1]
        rules_source = str(summary["rules_source"]).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".yaml")
        want["run.name"] = name if is_t1 else rules_source  # Track 1 的格快照登记的是格 ID（p28_mh_cell_snapshot），Track 3 的格登记的是融合运行
        signal_mode = "cs_demean"
        want.update({"window.hold_hours": 24, "trading.entry_thresh": entry, "trading.exit_thresh": exit_, "trading.rebalance_deadband": deadband})
        signal_mode = str(spec["signal_mode"]) if is_t1 else "cs_demean"  # Track 1 的 z100 格登记的是 cs_zscore 1.00 / 0.25
        for attribute, value in (("path", "D"), ("mode", ce.REGIME_DEFENSIVE), ("defillama_lag", 1), ("stride", 1), ("signal_mode", signal_mode), ("hold_hours", 24), ("kind", "cell")):
            if summary.get(attribute) != value:
                raise ValueError(f"{label} 汇总的 {attribute} 是 {summary.get(attribute)!r}，登记是 {value!r}")
        if not _tier_ok(summary["tier"], spec.get("entry_thresh", entry), spec.get("exit_thresh", exit_), deadband):
            raise ValueError(f"{label} 的执行档 {summary['tier']!r} 不是登记的 db03")
        switches, rules = summary["switches"], summary.get("rules") or {}
        if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != signal_mode or switches.get("weight_state_mode") != "mtm":
            raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是登记的）：{switches}")
        if float(rules.get("resize_fraction") or 0.0) != float(spec.get("resize_fraction") if spec.get("resize_fraction") is not None else 0.5) or rules.get("regime_scale_mode") != ce.REGIME_DEFENSIVE or int(rules.get("regime_defillama_lag") or 0) != 1:
            raise ValueError(f"{label} 的 D 路径 / R0_DEF 规则与登记不符：{ {key: rules.get(key) for key in OVERRIDE_KEYS} }")
        tier = {"entry": float(summary["tier"]["entry"]), "exit": float(summary["tier"]["exit"]), "deadband": float(summary["tier"]["deadband"])}
        if is_t1:
            expected_source = name if str(spec["mode"]) == "weighted" else str(matrix[ce.P28_MH_SECTION]["sources"][spec["main"]]).rsplit("/", 1)[-1]  # macro_gate 格没有自己的组级预测，预测源就是主源
            if summary.get("track") != "t1_mh" or rules_source != ce.P28_MH_RULES_CONFIG.rsplit("/", 1)[-1].removesuffix(".yaml") or source != expected_source:
                raise ValueError(f"{label} 的轨道 / 规则来源 / 预测源 {summary.get('track')!r} / {rules_source!r} / {source!r} 与登记不符")
            multi = summary.get("multi_horizon") or {}
            if multi.get("mode") != str(spec["mode"]) or (str(spec["mode"]) == "weighted" and multi.get("weights") != spec.get("weights")):
                raise ValueError(f"{label} 的多周期模式 / 权重 {multi.get('mode')!r} / {multi.get('weights')!r} 不是登记的 {spec['mode']!r} / {spec.get('weights')!r}")
            if str(spec["mode"]) == "macro_gate" and (multi.get("gate_source") != spec.get("gate_source") or multi.get("gate_min_z") != spec.get("gate_min_z")):
                raise ValueError(f"{label} 的门控源 / 阈值 {multi.get('gate_source')!r} / {multi.get('gate_min_z')!r} 不是登记的")
            want["folds.purge_hours"] = 24
            want["window.label_clip"] = 0.25
            mode = str(spec["mode"])
        else:
            blend_spec = _items(matrix, ce.P28_MS_SECTION, "mandatory_blends")[source]
            blend_cfg = c20._flat(_load_yaml(root, f"configs/indep_ai/{source}.yaml"))
            want.update({"model.kind": "lgbm", "folds.purge_hours": 168, "window.label_clip": 0.25, "window.multiscale_features": blend_cfg.get("window.multiscale_features"),
                         "window.batch2_feature_groups": blend_cfg.get("window.batch2_feature_groups")})
            if source != str(spec["source"]).replace("\\", "/").rsplit("/", 1)[-1] or summary.get("track") != ce.P28_MS_TRACK or rules_source != source:
                raise ValueError(f"{label} 的预测源 / 轨道 / 规则来源 {source!r} / {summary.get('track')!r} / {rules_source!r} 与登记不符")
            if not blend_spec:
                raise ValueError(f"{label} 的预测源 {source} 不在矩阵的 mandatory_blends 里")
            mode = "cell_t3"
    else:
        run_spec = _items(matrix, ce.P28_T2_SECTION, "mandatory_runs").get(name)
        want["run.name"] = name
        if run_spec is not None:  # Track 2 的 LightGBM
            want.update({
                "model.kind": "lgbm", "diagnostics.training_curves": True, "run.fold_cache": True, "window.hold_hours": int(run_spec["hold_hours"]),
                "folds.purge_hours": int(run_spec["purge_hours"]), "window.label_clip": float(run_spec["label_clip"]),
                "window.multiscale_features": bool(run_spec["multiscale_features"]), "window.batch2_feature_groups": run_spec.get("batch2_feature_groups"),
                "trading.entry_thresh": float(run_spec["entry_thresh"]), "trading.exit_thresh": float(run_spec["exit_thresh"]), "trading.rebalance_deadband": deadband,
            })
            extra = 8 if run_spec.get("batch2_feature_groups") else 0
            if int(model.get("n_features") or 0) != 28 + (14 if run_spec["multiscale_features"] else 0) + extra:
                raise ValueError(f"{label} 的特征维数 {model.get('n_features')} 不是登记的 {28 + (14 if run_spec['multiscale_features'] else 0) + extra}")
            tier = {"entry": float(run_spec["entry_thresh"]), "exit": float(run_spec["exit_thresh"]), "deadband": deadband}
        else:  # Track 3 的原生多尺度 MLP 或融合运行
            gpu = _items(matrix, ce.P28_MS_SECTION, "mandatory_gpu_runs").get(name)
            blends = _items(matrix, ce.P28_MS_SECTION, "mandatory_blends").get(name)
            want.update({"diagnostics.training_curves": True, "run.fold_cache": True, "window.hold_hours": 24, "folds.purge_hours": 168, "window.label_clip": 0.25,
                         "trading.entry_thresh": entry, "trading.exit_thresh": exit_, "trading.rebalance_deadband": deadband})
            if gpu is not None:
                want.update({
                    "model.kind": "mlp_multiscale", "model.params.fusion_mode": str(gpu["fusion_mode"]), "model.params.short_slope_fixed": True,
                    "model.params.cost_aware.surrogate_tau": 0.0004, "model.params.cost_aware.lambda_fee": 0.30, "model.params.cost_aware.lambda_gross": 0.03,
                    "window.multiscale_features": bool(gpu["multiscale_features"]), "window.batch2_feature_groups": None,
                })
                fusion = str(gpu["fusion_mode"])
                if model.get("kind") != "mlp_multiscale" or int(model.get("n_params") or 0) != int(gpu["expected_params"]):
                    raise ValueError(f"{label} 的模型 {model.get('kind')!r} / 参数量 {model.get('n_params')} 不是登记的 mlp_multiscale / {gpu['expected_params']}")
                if int(summary.get("workers") or 1) != int(gpu["workers"]) or (summary.get("multiscale") or {}).get("fusion_mode") != fusion:
                    raise ValueError(f"{label} 的 workers {summary.get('workers')!r} / 融合模式 {(summary.get('multiscale') or {}).get('fusion_mode')!r} 与登记不符")
                if int(model.get("n_features") or 0) != (42 if gpu["multiscale_features"] else 28):
                    raise ValueError(f"{label} 的特征维数 {model.get('n_features')} 与登记不符")
            elif blends is not None:
                sources = [str(item).replace("\\", "/").rsplit("/", 1)[-1] for item in blends["sources"]]
                landed_sources = (summary.get("blend") or {}).get("sources") or []
                if [str(item.get("run_id")) for item in landed_sources] != sources:
                    raise ValueError(f"{label} 的融合源 {[item.get('run_id') for item in landed_sources]!r} 不是登记的 {sources}")
                side_a = c20._flat(_load_yaml(root, f"configs/indep_ai/{sources[0]}.yaml"))
                want.update({"model.kind": "lgbm", "window.multiscale_features": side_a.get("window.multiscale_features"), "window.batch2_feature_groups": side_a.get("window.batch2_feature_groups")})
                fusion = "blend"
            else:
                raise ValueError(f"矩阵的 track2 / track3 里没有登记运行 {name}")
            tier = {"entry": entry, "exit": exit_, "deadband": deadband}
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    return {
        "identity": identity, "n_verified": verified, "kind": kind, "folder": folder, "source": str(summary.get("prediction_run") or name),
        "elapsed_sec": summary.get("elapsed_sec"), "workers": int(summary.get("workers") or 1), "model": model.get("label") if isinstance(model, dict) else None,
        "model_kind": model.get("kind") if isinstance(model, dict) else None, "n_features": model.get("n_features") if isinstance(model, dict) else None,
        "n_params": model.get("n_params") if isinstance(model, dict) else None, "tier": tier, "mode": mode, "fusion": fusion,
        "multiscale": summary.get("multiscale") or None,
    }


def ai_view28(summary: Mapping[str, Any], tag: str, root: Path, t3_daily: tuple[list[str], list[float]] | None) -> dict[str, Any]:
    """一个候选在某一档的只读视图（跨集成组中位数与逐组读数；⑤ / 辅助门槛的两个相关也在这里算）。"""
    corr_t3, overlap = ce.p28_abs_corr_vs_t3(summary, tag, t3_daily)
    sharpes = ce._p25_sharpes(summary, tag)
    return {
        "groups": list(ce._p25_units(summary)), "group_sharpes": dict(zip(ce._p25_units(summary), sharpes, strict=True)),
        "sharpe": ce.p25_median_sharpe(summary, tag), "seed_range": max(sharpes) - min(sharpes), "ann_return": float(np.median([float(block["levels"][tag]["metrics"]["ann_return"]) for block in ce._p25_units(summary).values()])),
        "max_drawdown": ce.p25_median_mdd(summary, tag), "ann_turnover": ce.p25_turnover(summary, tag), "recent10_sharpe": ce.p25_recent_sharpe(summary, tag, start=ce.P28_RECENT_START),
        "abs_corr_vs_t3": corr_t3, "abs_corr_vs_regime_d": ce.p25_abs_corr_vs_regime_d(root, summary, tag), "t3_overlap_days": overlap,
    }


def trigger_consistency28(landed: Mapping[str, Any] | None, recomputed: Mapping[str, Any]) -> dict[str, Any]:
    """落盘的 ``trigger.json`` 与按落盘汇总重算的判定逐项比对（过线数、逐候选六项 / 辅助六项与读数、三个胜出者、阈值、T3 参照状态）。"""
    checks: dict[str, bool] = {}
    diffs: list[str] = []
    if not isinstance(landed, Mapping):
        return {"consistent": False, "checks": {"landed": False}, "diff": ["trigger.json 不存在或不是映射"]}
    checks["thresholds"] = landed.get("thresholds") == recomputed.get("thresholds")
    checks["n_passed"] = landed.get("n_passed") == recomputed["n_passed"] and landed.get("n_candidates") == recomputed["n_candidates"]
    for key in ("MH_best", "MS_best", "MS_aux"):
        checks[key] = (landed.get(key) or {}).get("candidate") == (recomputed.get(key) or {}).get("candidate") if landed.get(key) or recomputed.get(key) else True
    landed_c, recomputed_c = landed.get("candidates") or {}, recomputed["candidates"]
    checks["candidates"] = set(landed_c) == set(recomputed_c)
    if checks["candidates"]:
        for name, item in recomputed_c.items():
            other = landed_c[name]
            if other.get("checks") != item["checks"] or other.get("passed") != item["passed"] or other.get("aux_checks") != item["aux_checks"] or other.get("aux_passed") != item["aux_passed"]:
                diffs.append(f"{name} 的判据")
            for key, value in item.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and other.get(key) is not None and value is not None:
                    if abs(float(other[key]) - float(value)) > 1e-12:
                        diffs.append(f"{name}.{key}")
                elif key in ("abs_corr_vs_t3", "abs_corr_vs_regime_d", "recent10_sharpe_008") and (other.get(key) is None) != (value is None):
                    diffs.append(f"{name}.{key}")
    ref_l, ref_r = landed.get("t3_reference") or {}, recomputed["t3_reference"]
    checks["t3_reference"] = (ref_l.get("status"), ref_l.get("n_days")) == (ref_r.get("status"), ref_r.get("n_days"))
    checks["readings"] = not diffs
    return {"consistent": all(checks.values()), "checks": checks, "diff": diffs}


def ai_inputs28(root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """独立 AI 线：19 个候选的登记核对、K_AI28 的重算与落盘判定的逐项核对、各档视图与配对 Bootstrap 用的逐组日收益。"""
    trigger = ce.p28_ai28_trigger(root, matrix, t3_daily, t3_evidence)
    order = ce.p28_candidate_order(matrix)
    landed = _load_json(trigger_path28(root))
    consistency = trigger_consistency28(landed, trigger)
    checks = {name: check_ai_input28(root, name, kind, folder, matrix, seals) for name, kind, folder in order}
    summaries = {name: ce.p28_load_candidate(root, name, kind, folder) for name, kind, folder in order}
    views = {tag: {name: ai_view28(summary, tag, root, t3_daily) for name, summary in summaries.items()} for tag in JOINT_TAGS}
    daily = {tag: {name: {"groups": views[tag][name]["groups"], "daily": ce.p25_daily(summary, tag)} for name, summary in summaries.items()} for tag in JOINT_TAGS}
    return {"trigger": trigger, "landed_trigger": consistency, "checks": checks, "order": [list(item) for item in order], "views": views, "daily": daily, "summaries": summaries,
            "t3_reference": {"run": ce.P28_T3_RULE_RUN, "status": None if t3_evidence is None else t3_evidence.get("status"), "reason": None if t3_evidence is None else t3_evidence.get("reason"),
                             "n_days": None if t3_daily is None else len(t3_daily[0])},
            "out_dir": ce.P28_MS_OUT_DIR}


def regime_d28(root: Path, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """对照的参照 ``p23_blend_best_regime_d``（阶段二十三已入库的零重训格）：恒等式、封存核验记录与各档视图。"""
    path = root / ce.P23_RUNS_DIR / REGIME_D_RUN / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少参照 {path.relative_to(root).as_posix()}")
    summary = _load_json(path)
    units = list(GROUPS)
    blocks = {unit: summary["groups"][unit]["levels"] for unit in units}
    tags = [str(tag) for tag in summary["cost"]["levels"]]
    identity = max(c22._identity_error(blocks[unit][tag], f"{REGIME_D_RUN} 的 {unit} / {tag} 档") for unit in units for tag in tags)
    if identity > c22.IDENTITY_TOL:
        raise ValueError(f"{REGIME_D_RUN} 的账务恒等式最大误差 {identity:.3e} 超过 {c22.IDENTITY_TOL:.0e}")
    seals.append(c22._seal_record(REGIME_D_RUN, summary["window"]["end"], [
        (f"{REGIME_D_RUN} 的 {unit} 组 {tag} 档", blocks[unit][tag]["daily_dates"], blocks[unit][tag]["daily_returns"], blocks[unit][tag]["metrics"].get("total_return"))
        for unit in units for tag in tags
    ]))
    return {"run": REGIME_D_RUN, "identity": identity, "summary": summary, "views": {tag: ai_view28(summary, tag, root, None) for tag in JOINT_TAGS},
            "daily": {tag: {"groups": units, "daily": ce.p25_daily(summary, tag)} for tag in JOINT_TAGS}}


# --------------------------------------------------------------------------------------
# Track 4：联合运行的登记核对
# --------------------------------------------------------------------------------------
def _spec_from_config(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    window = "five_year" if name == Q3_5Y else "recent"
    trading = cfg["ai"]["trading"]
    return {
        "window": window, "label": Q3_LABELS[name], "ai_sources": [str(item).replace("\\", "/").rsplit("/", 1)[-1] for item in cfg["ai"]["reuse_preds"]],
        "budget": {key: float(trading[key]) for key in MAIN_BUDGET}, "budget_name": "0.75x" if name == MS_AUX else "1.00x",
        "regime": str(trading.get("regime_scale_mode") or "off"), "resize": trading.get("resize_fraction"),
        "tier": (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])),
        "netting": bool((cfg["carry"].get("account") or {}).get("internal_netting", False)), "maker": str(cfg["cost"].get("maker_fill_model") or qp.MAKER_IDEAL),
        "spot_collateral": float((cfg["carry"].get("account") or {}).get("spot_collateral_ratio") or 0.0),
        "extra_legs": [
            (str(leg["name"]), str(leg["reuse_preds"][0]).replace("\\", "/").rsplit("/", 1)[-1], {key: float(leg["trading"][key]) for key in MAIN_BUDGET}, int(leg["window"]["hold_hours"]))
            for leg in cfg.get("extra_ai_legs") or []
        ],
        "config": copy.deepcopy(dict(cfg)),
    }


def joint_specs28(root: Path, state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """每一场已落盘的阶段二十八联合运行的登记（由 :func:`config28` 机械导出：窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / 扩展腿 / Classic / 完整配置）。"""
    return {name: _spec_from_config(config28(root, name, state), name) for name in state["landed"]}


def check_joint_run28(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场阶段二十八联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口与折号、AI 源与规则、预算档、轧差与 Maker 模型的披露、配置快照与
    登记生成的配置逐键相同、保证金警戒、逐组逐档的指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    window_spec = WINDOWS[str(spec["window"])]
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P28 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十八联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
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
    switches = {key: trading.get(key) for key in c22.P0_SWITCHES}
    if any(value is not True for value in switches.values()):
        raise ValueError(f"{label} 的统一 P0 执行开关 {switches} 没有全部打开")
    if trading.get("regime_scale_mode") != spec["regime"] or trading.get("resize_fraction") != spec["resize"] or trading.get("execution_watch") is not False:
        raise ValueError(f"{label} 的 Regime / D 路径 / execution_watch 与登记不符（K19：联合 AI 段不写 execution_watch）")
    if (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])) != tuple(spec["tier"]):
        raise ValueError(f"{label} 的 AI 执行档 {(trading.get('entry_thresh'), trading.get('exit_thresh'), trading.get('rebalance_deadband'))} 不是登记的 {tuple(spec['tier'])}")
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
    if summary.get("spot_collateral_ratio") is not None or spec["spot_collateral"] != 0.0:
        raise ValueError(f"{label} 必须是 Classic（spot_collateral_ratio 0.0）：汇总披露 {summary.get('spot_collateral_ratio')!r}，登记 {spec['spot_collateral']!r}")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))
    if snapshot["config"] != spec["config"]:
        raise ValueError(f"{label} 的配置快照与登记生成的配置不逐键相同")
    resolved = snapshot["resolved"]
    if bool(resolved.get("internal_netting", False)) is not bool(spec["netting"]) or resolved.get("maker_fill_model", qp.MAKER_IDEAL) != spec["maker"]:
        raise ValueError(f"{label} 的配置快照里轧差 / Maker 撮合模型的登记与登记不符")
    if not c24._close(resolved.get("spot_collateral_ratio", 0.0), 0.0, 1e-12):
        raise ValueError(f"{label} 的配置快照里质押折算 {resolved.get('spot_collateral_ratio')!r} 不是 Classic")
    guard = resolved.get("margin_guard") or {}
    if guard.get("mode") != c24.MARGIN_GUARD["mode"] or any(not c24._close(guard.get(key), value, 1e-12) for key, value in c24.MARGIN_GUARD.items() if key != "mode"):
        raise ValueError(f"{label} 的保证金警戒 {guard!r} 不是登记的 all_perp_deleverage（2.5× 触发、减到 2.0×）")
    landed_legs = sorted(summary.get("extra_ai_legs") or {})
    if landed_legs != sorted(name for name, *_ in spec["extra_legs"]):
        raise ValueError(f"{label} 的扩展 AI 腿 {landed_legs} 与登记的 {[name for name, *_ in spec['extra_legs']]} 不符")
    for leg_name, source, leg_budget, hold_hours in spec["extra_legs"]:
        leg = summary["extra_ai_legs"][leg_name]
        if not str(leg.get("source", "")).replace("\\", "/").endswith(source) or str(leg.get("budget")) != "0.50x":
            raise ValueError(f"{label} 的扩展 AI 腿 {leg_name} 的来源 / 预算 {leg.get('source')!r} / {leg.get('budget')!r} 与登记不符")
        if any(not c24._close(leg["budget_values"].get(key), value, 1e-12) for key, value in leg_budget.items()):
            raise ValueError(f"{label} 的扩展 AI 腿 {leg_name} 的预算键 {leg['budget_values']} 不是 0.50x 档")
        resolved_leg = next(item for item in resolved.get("extra_ai_legs") or [] if item.get("name") == leg_name)
        if int(resolved_leg["window"]["hold_hours"]) != int(hold_hours) or int(hold_hours) == 24:
            raise ValueError(f"{label} 的扩展 AI 腿 {leg_name} 的预测跨度 {hold_hours} 与登记不符（K26-13：必须不同于主腿的 24H）")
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
            gaps = {key: abs(value - float(block["metrics"][key])) for key, value in recomputed.items() if np.isfinite(value) and np.isfinite(float(block["metrics"][key]))}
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
        "ai_source": spec["ai_sources"][0], "budget": spec["budget_name"], "regime": spec["regime"], "resize": spec["resize"], "netting": bool(spec["netting"]),
        "maker": spec["maker"], "n_days": int(window["n_days"]), "window": str(spec["window"]), "extra_legs": landed_legs,
        "spot_collateral_ratio": spec["spot_collateral"], "carry_counts": dict(counts), "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"),
    }


# --------------------------------------------------------------------------------------
# 横向对比：读入与核对 → 首页四问
# --------------------------------------------------------------------------------------
def build_p28_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十八横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    落盘的触发判定与重算逐项比对；条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝（唯一例外：留档的 K26-13 拒绝）。``scan`` 缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix = ce.p28_mh_load_matrix(root)
    matrix24 = yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8"))
    matrix_boot = matrix["promotion_gates_q_v3_dev_only"].get("bootstrap") or {}
    if boot is None and (  # 正式报告（没有注入设置）的 Bootstrap 必须与矩阵登记同值；测试注入的小样本除外
        (int(matrix_boot.get("block_days", 0)), int(matrix_boot.get("resamples", 0)), int(matrix_boot.get("seed", 0))) != (settings["block_days"], settings["n_boot"], settings["seed"])
        or abs(float(matrix_boot.get("ci_level", 0.0)) - settings["confidence"]) > 1e-12
    ):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")
    seals: list[dict[str, Any]] = []
    cache: dict[Any, Any] = {}

    # 独立 AI 线：19 个候选的登记核对与 K_AI28（落盘的与重算的逐项比对）
    t3, t3_evidence = c23.rule_reference(root)
    t3_daily = None if t3 is None else (t3["dates"], t3["returns"])
    ai = ai_inputs28(root, matrix, t3_daily, t3_evidence, seals)
    if not ai["landed_trigger"]["consistent"]:
        raise ValueError(f"落盘的触发判定与按落盘汇总重算的不一致：{ai['landed_trigger']['diff'] or [key for key, ok in ai['landed_trigger']['checks'].items() if not ok]}")
    reference = regime_d28(root, seals)
    trigger = ai["trigger"]
    candidates = trigger["candidates"]

    # Track 4：条件触发的 Q_v3（未触发却落了盘、达触发却没跑齐，都拒绝；留档的 K26-13 拒绝除外）
    state = plan_state28(root)
    landed = state["landed"]
    plan = state["plan"]
    refused = state["refused"]
    missing = sorted(set(plan) - set(landed))
    if refused is not None and (refused.get("run") != MS_AUX or MS_AUX not in missing or "shared_universe" not in str(refused.get("error", ""))):
        raise ValueError(f"拒绝留档 {refused} 不是 p28_q3_ms_aux 被 K26-13 拒绝的记录")
    if sorted(set(landed) - set(plan)) or sorted(set(plan) - set(landed) - ({MS_AUX} if refused is not None else set())):
        raise FileNotFoundError(f"Q_v3 联合运行的落盘与触发判定不符：已落盘 {landed}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）")
    specs = joint_specs28(root, state)
    expected24 = c24.joint_expectations(matrix24)
    matrix24_spec = {BASELINE_RECENT: expected24[BASELINE_RECENT], BASELINE_RECENT_MK: expected24[BASELINE_RECENT_MK]}
    landed26 = sorted(path.name for path in (root / JOINT_DIR).glob("p26_q3_*") if path.is_dir())
    refs26 = c26.joint_specs26(c26.load_matrix(root), matrix24, landed26, c26.Q3_RECENT[0] if c26.Q3_RECENT[0] in landed26 else None, slow_source=None)
    references = [BASELINE_5Y]
    all_runs = [*matrix24_spec, *references, *specs]
    summaries = {run_id: _load_json(root / JOINT_DIR / run_id / "summary.json") for run_id in all_runs}
    joint_checks: dict[str, Any] = {run_id: c24.check_joint_run(root, run_id, matrix24_spec[run_id], summaries[run_id], seals) for run_id in matrix24_spec}
    joint_checks.update({run_id: c26.check_joint_run26(root, run_id, refs26[run_id], summaries[run_id], seals) for run_id in references})
    joint_checks.update({run_id: check_joint_run28(root, run_id, specs[run_id], summaries[run_id], seals) for run_id in specs})
    for block in joint_checks.values():
        if block.get("netting_identity") is not None and block.get("netting_identity_tol") is None:
            block["netting_identity_tol"] = {"min": qp.NETTING_TOL, "max": qp.NETTING_TOL, "registered": float(qp.NETTING_TOL)}
    by_tag: dict[str, dict[str, Any]] = {tag: {run_id: c24.joint_view(summaries[run_id], tag) for run_id in all_runs} for tag in JOINT_TAGS}
    accounts = {run_id: {key: summaries[run_id]["account"].get(key) for key in ACCOUNT_KEYS} for run_id in all_runs}
    pillars_mid = {run_id: {key: summaries[run_id]["pillars"].get(key) for key in c24.PILLAR_KEYS} for run_id in all_runs}
    best_q3 = state["best"]
    if best_q3 is not None and Q3_MK in specs:
        identical = c24.taker_tiers_identical(summaries[Q3_MK], summaries[best_q3])
        if not identical["equal"]:
            raise ValueError(f"{Q3_MK} 的四个 Taker 档与 {best_q3} 不逐位相同（触价模型只在 Maker 档生效）")
    else:
        identical = None
    five_runs = [run_id for run_id in (BASELINE_5Y, Q3_5Y) if run_id in summaries]
    five_year: dict[str, dict[str, Any]] = {}
    for run_id in five_runs:
        segments: dict[str, Any] = {}
        for tag in JOINT_TAGS:
            segments[tag] = c26.run_segments(by_tag[tag][run_id]["daily"], SEGMENTS28)
        five_year[run_id] = {"segments": segments, "slices": {name: c26.run_segments(by_tag[BASE_TAG][run_id]["daily"], [(name, start, end, 0)])[name] for name, start, end in c9.P13_CRASHES}}
        if int(c24._median([segments[BASE_TAG]["early_era"]["groups"][unit]["n_days"] for unit in GROUPS])) != int(SEGMENTS28[0][3]) or int(segments[BASE_TAG]["recent_era"]["n_days"]) != int(SEGMENTS28[1][3]):
            raise ValueError(f"{run_id} 的早期 / 近期段天数不是登记的 {SEGMENTS28[0][3]} / {SEGMENTS28[1][3]} 天")

    # 独立 AI 线的登记对照（规格书第 5 节；全部附配对 Bootstrap）
    ai_daily = {**ai["daily"][BASE_TAG], REGIME_D_RUN: reference["daily"][BASE_TAG]}
    ai_views = {tag: {**ai["daily"][tag], REGIME_D_RUN: reference["daily"][tag]} for tag in JOINT_TAGS}
    t1_cells = [name for name, kind, _ in ai["order"] if kind == "cell" and candidates[name]["track"] == "t1"]
    mh_best = (trigger["MH_best"] or {}).get("candidate") or t1_cells[0]
    groups: dict[str, dict[str, dict[str, float]]] = {
        "mh_vs_regime_d": {f"{cell} − REGIME_D": {cell: 1.0, REGIME_D_RUN: -1.0} for cell in t1_cells},
        "feature_increment": {"p28_ms_lgbm_24h − p28_base_lgbm_p168": {"p28_ms_lgbm_24h": 1.0, "p28_base_lgbm_p168": -1.0},
                              "p28_ms_mlp_gate − p28_ms_mlp_28d_ablation": {"p28_ms_mlp_gate": 1.0, "p28_ms_mlp_28d_ablation": -1.0}},
        "gating_vs_representation": {"p28_ms_mlp_gate − p28_ms_mlp_24h": {"p28_ms_mlp_gate": 1.0, "p28_ms_mlp_24h": -1.0}},
        "native_vs_incumbent": {"p28_ms_blend_gate_reg_d − REGIME_D": {"p28_ms_blend_gate_reg_d": 1.0, REGIME_D_RUN: -1.0}},
    }
    extra = {  # 另披露（不在登记的四组里）：融合对它的 LightGBM 侧、格对融合、原生多尺度融合格对 MH_best
        "p28_ms_blend_24h − p28_ms_lgbm_24h": {"p28_ms_blend_24h": 1.0, "p28_ms_lgbm_24h": -1.0},
        "p28_ms_blend_gate − p28_ms_lgbm_24h": {"p28_ms_blend_gate": 1.0, "p28_ms_lgbm_24h": -1.0},
        "p28_ms_blend_28d_ablation − p28_base_lgbm_p168": {"p28_ms_blend_28d_ablation": 1.0, "p28_base_lgbm_p168": -1.0},
        "p28_ms_blend_gate_reg_d − p28_ms_blend_gate": {"p28_ms_blend_gate_reg_d": 1.0, "p28_ms_blend_gate": -1.0},
        f"p28_ms_blend_gate_reg_d − {mh_best}": {"p28_ms_blend_gate_reg_d": 1.0, mh_best: -1.0},
    }
    contrasts = {name: dict(weights) for group in groups.values() for name, weights in group.items()}
    group_contrasts = {key: list(group) for key, group in groups.items()}
    bootstrap = {name: c26._contrast_entry(ai_views, weights, settings, JOINT_TAGS, cache, "ai_full") for name, weights in contrasts.items()}
    bootstrap.update({name: c26._contrast_entry(ai_views, weights, settings, JOINT_TAGS, cache, "ai_full") for name, weights in extra.items()})

    # Track 4 的登记对照：近期窗 Q_v3 − Q_v2（基线 p24_q_regd_10_net）、触价 Maker 档、5 年窗三段
    recent_candidates = list(state["classic"])
    joint_contrasts: dict[str, dict[str, float]] = {f"{run_id} − {BASELINE_RECENT}（Q_v3 − Q_v2）": {run_id: 1.0, BASELINE_RECENT: -1.0} for run_id in recent_candidates}
    joint_boot = {name: c26._contrast_entry(by_tag, weights, settings, JOINT_TAGS, cache, "recent") for name, weights in joint_contrasts.items()}
    if best_q3 is not None and Q3_MK in specs:
        joint_contrasts[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}
        joint_boot[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = c26._contrast_entry(by_tag, {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}, settings, (MAKER_TAG,), cache, "recent_mk")
    early_end = SEGMENTS28[0][2]
    spans: dict[str, dict[str, dict[str, Any]]] = {
        "full_5y": {tag: {run_id: by_tag[tag][run_id] for run_id in five_runs} for tag in JOINT_TAGS},
        "early_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, end=early_end) for run_id in five_runs} for tag in JOINT_TAGS},
        "recent_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, start=RECENT) for run_id in five_runs} for tag in JOINT_TAGS},
    }
    five_contrasts: dict[str, dict[str, float]] = {f"{Q3_5Y} − {BASELINE_5Y}": {Q3_5Y: 1.0, BASELINE_5Y: -1.0}} if Q3_5Y in summaries else {}
    bootstrap_five = {name: {span: c26._contrast_entry(spans[span], weights, settings, JOINT_TAGS, cache, span) for span in ("full_5y", "early_era", "recent_era")} for name, weights in five_contrasts.items()}

    # 封存核验：每一份进入报告的输入都留有核验记录（19 个候选 + REGIME_D 参照 + 联合运行）
    seal = c22.seal_verdict(seals, len(ai["order"]) + 1 + len(all_runs))  # 19 个候选 + REGIME_D 参照 + 联合运行
    baseline_view = by_tag[BASE_TAG][BASELINE_RECENT]
    got_book = {
        "recent_sharpe_008": baseline_view["sharpe"], "recent_ann_return": baseline_view["ann_return"], "recent_mdd": abs(float(baseline_view["max_drawdown"])),
        "recent_sharpe_015": by_tag[STRESS_TAG][BASELINE_RECENT]["sharpe"], "recent_touch_maker_sharpe": by_tag[MAKER_TAG][BASELINE_RECENT_MK]["sharpe"],
        "five_year_sharpe_008": five_year[BASELINE_5Y]["segments"][BASE_TAG]["full_5y"]["sharpe"], "five_year_early_sharpe": five_year[BASELINE_5Y]["segments"][BASE_TAG]["early_era"]["sharpe"],
    }
    book_check = c26.book_check26(got_book, BASELINE_BOOK)
    limits = dict(matrix["promotion_gates_q_v3_dev_only"]["criteria"])
    maker_run = {best_q3: Q3_MK} if best_q3 is not None and Q3_MK in specs else {}
    five_run = {best_q3: Q3_5Y} if best_q3 is not None and Q3_5Y in specs else {}
    promotion = c27.q_v3_promotion27(
        by_tag, five_year, recent_candidates, best_q3=best_q3, limits=limits, gate_1=gate_1, sealed=seal["sealed"], maker_run=maker_run, five_run=five_run, accounts=accounts,
    )
    object_ = c26.capacity_object(promotion)
    capacity = c26.capacity_audit(root, str(object_["run_id"]))
    capacity["stage"] = STAGE
    capacity["basis"] = object_["basis"]
    capacity["passed_all"] = object_["passed_all"]

    # 第七项观察：最新 DSR 试验池（只计本阶段及更早入库的运行）
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    scanned = {run["run_id"] for run in scan_data["included"]}
    gate7_codes = {name: name for name, kind, _ in ai["order"] if kind != "cell" and name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}

    def view_of(run_id: str, tag: str) -> dict[str, Any]:
        return {key: value for key, value in by_tag[tag][run_id].items() if key != "daily"}

    gate_weights = {name: (block["multiscale"] or {}).get("gate_weights") for name, block in ai["checks"].items() if block["multiscale"]}
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "recent": WINDOWS["recent"]["label"], "five_year": WINDOWS["five_year"]["label"]}, "boot": settings, "boot_registered": boot is None,
        "ai": {
            "trigger": trigger, "landed_trigger": ai["landed_trigger"], "checks": {name: {key: value for key, value in block.items() if key != "multiscale"} for name, block in ai["checks"].items()},
            "order": ai["order"], "out_dir": ai["out_dir"], "t3_reference": ai["t3_reference"], "views": ai["views"],
            "gate_weights": gate_weights, "multiscale": {name: block["multiscale"] for name, block in ai["checks"].items() if block["multiscale"]},
            "contrast_groups": CONTRAST_GROUPS, "group_contrasts": group_contrasts, "contrasts": {name: dict(weights) for name, weights in contrasts.items()}, "extra_contrasts": {name: dict(weights) for name, weights in extra.items()},
            "bootstrap": bootstrap, "mh_best": mh_best, "check_names": CHECK_NAMES,
        },
        "regime_d": {"run": REGIME_D_RUN, "identity": reference["identity"], "views": reference["views"]},
        "track4": {
            "plan": plan, "landed": landed, "status": state["status"], "refused": refused, "best_q3": best_q3, "best_recent": state["best_recent"], "recent_candidates": recent_candidates,
            "recent_sharpes": state["sharpes"], "runs": joint_checks, "baseline": BASELINE_RECENT, "baseline_mk": BASELINE_RECENT_MK, "promotion": promotion,
            "baseline_book": got_book, "book_check": book_check, "contrasts": {name: dict(weights) for name, weights in joint_contrasts.items()}, "bootstrap": joint_boot,
            "five_year": five_runs, "contrasts_five": {name: dict(weights) for name, weights in five_contrasts.items()}, "bootstrap_five": bootstrap_five, "taker_identical": identical,
            "views": {tag: {run_id: view_of(run_id, tag) for run_id in all_runs} for tag in JOINT_TAGS}, "segments": five_year, "labels": Q3_LABELS, "accounts": accounts,
            "pillars_mid": pillars_mid, "limits": limits,
        },
        "track4c": capacity,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7,
                  "not_in_scan": [name for name, kind, _ in ai["order"] if kind != "cell" and name not in scanned]},
        "checks": {
            "joint": joint_checks, "identity_max": max(block["identity"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_max": max(((block.get("netting_identity_tol") or {}).get("max") or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_registered": float(c24.NETTING_TOL),
            "n_verified_series": sum(block["n_verified"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "trigger_consistent": ai["landed_trigger"]["consistent"],
        },
        "seal_check": seal, "caveats": list(P28_CAVEATS),
    }
    data["decisions"] = p28_decisions(data)
    data["answers"] = p28_answers(data)
    return {"markdown": render_p28_markdown(data), "data": ec.jsonable(data)}


def _tick(value: Any) -> str:
    return "无" if value is None else f"`{value}`"


def _list(names: Sequence[str]) -> str:
    return "、".join(f"`{name}`" for name in names)


def _verdict(entry: Mapping[str, Any], tag: str = BASE_TAG) -> str:
    """一个对照的机械判词（基准档净夏普差）：区间不含 0 看方向，含 0 记证据不足；只算过 Maker 档的对照（触价核验）看 Maker 档。"""
    block = entry[tag if tag in entry else MAKER_TAG]["sharpe"]
    if ec._blank(block.get("ci_low")):
        return "不可判定"
    if not block["excludes_zero"]:
        return "证据不足"
    return "稳定改善" if float(block["point"]) > 0 else "稳定退步"


def p28_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部判决（只描述；由各段数据机械导出，不在渲染里另算）。"""
    ai, track4, capacity = data["ai"], data["track4"], data["track4c"]
    trigger, boot = ai["trigger"], ai["bootstrap"]
    promotion = track4["promotion"]
    t1 = [name for name, item in trigger["candidates"].items() if item["track"] == "t1"]
    best_mh = max((name for name in t1 if trigger["candidates"][name]["passed"]), key=lambda name: ai["views"][BASE_TAG][name]["sharpe"], default=None)
    native_vs_mh = f"p28_ms_blend_gate_reg_d − {ai['mh_best']}"
    return {
        "K_AI28": {"n_passed": trigger["n_passed"], "n_candidates": trigger["n_candidates"], "MH_best": trigger["MH_best"], "MS_best": trigger["MS_best"], "MS_aux": trigger["MS_aux"],
                   "t3_reference": ai["t3_reference"], "passed": sorted(name for name, item in trigger["candidates"].items() if item["passed"])},
        "ablation": {
            "mh_vs_regime_d": {name: _verdict(boot[name]) for name in ai["group_contrasts"]["mh_vs_regime_d"]},
            "best_mh": best_mh, "regime_d_sharpe": data["regime_d"]["views"][BASE_TAG]["sharpe"],
            "feature_increment": {name: _verdict(boot[name]) for name in ai["group_contrasts"]["feature_increment"]},
            "gating_vs_representation": _verdict(boot["p28_ms_mlp_gate − p28_ms_mlp_24h"]),
            "native_vs_incumbent": _verdict(boot["p28_ms_blend_gate_reg_d − REGIME_D"]),
            "native_vs_mh_best": _verdict(boot[native_vs_mh]),
        },
        "q_v3": {"passed_all": promotion["passed_all"], "candidates": {run_id: {"n_passed": item["n_passed"], "passed": item["passed"], "failed": item["failed"]} for run_id, item in promotion["candidates"].items()},
                 "best_q3": track4["best_q3"], "plan": track4["plan"], "landed": track4["landed"], "refused": track4["refused"],
                 "recent": {name: _verdict(track4["bootstrap"][name]) for name in track4["bootstrap"]},
                 "five_year": {name: {span: _verdict(entry) for span, entry in spans.items()} for name, spans in track4["bootstrap_five"].items()}},
        "capacity": {"run_id": capacity["run_id"], "capital_usd": (capacity.get("capacity_cap") or {}).get("capital_usd"), "basis": capacity["basis"], "passed_all": capacity["passed_all"]},
        "gate7": {"n_passed": data["gate7"]["n_passed"], "n_codes": len(data["gate7"]["by_code"]), "n_all_groups_passed": data["gate7"]["n_all_groups_passed"]},
    }


def p28_answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页四问（全部用报告的 data 插值；每条 ``a`` 自带加粗的问题）。"""
    ai, track4, decisions = data["ai"], data["track4"], data["decisions"]
    boot, views = ai["bootstrap"], ai["views"][BASE_TAG]
    reg_d = data["regime_d"]["views"][BASE_TAG]
    ab = decisions["ablation"]
    span_names = {"full_5y": "全期", "early_era": "早期段", "recent_era": "近期段"}

    def cell(name: str, tag: str = BASE_TAG) -> str:
        return c26._ci26(boot[name][tag]["sharpe"])

    def tick(value: Any) -> str:
        return "无" if value is None else f"`{value}`"

    best_mh = ab["best_mh"]
    mh_text = "—"
    if best_mh:
        mh_text = f"`{best_mh}` 0.08% 档跨组中位 {views[best_mh]['sharpe']:.4f}（种子组极差 {views[best_mh]['seed_range']:.3f}、换手 {views[best_mh]['ann_turnover']:.1f}×、近 10 折 {views[best_mh]['recent10_sharpe']:.3f}）"
    passed_mh = [name for name, item in ai["trigger"]["candidates"].items() if item["track"] == "t1" and item["passed"]]
    joint_name = f"{MH_REPLACE} − {BASELINE_RECENT}（Q_v3 − Q_v2）"
    joint_mh = track4["bootstrap"].get(joint_name)
    joint_text = f"联合账户里 `{MH_REPLACE}` 对 `{BASELINE_RECENT}` 的近期 0.08% 档差 {c26._ci26(joint_mh[BASE_TAG]['sharpe'])}（{decisions['q_v3']['recent'].get(joint_name, '—')}）" if joint_mh else "联合账户的 MH 替换场没有触发"
    q1 = (
        f"**Q1 · 零重训信号层大小周期能否打赢 REGIME_D（{reg_d['sharpe']:.4f}）？** 6 格里 0.08% 档跨组中位最高的是 {mh_text}；K_AI28 六项全过的 Track 1 候选 {len(passed_mh)} 个"
        f"（{'、'.join(f'`{name}`' for name in passed_mh) or '无'}），MH_best = {tick((ai['trigger']['MH_best'] or {}).get('candidate'))}。配对 Bootstrap（基准档净夏普差 [90% 区间]）："
        + "；".join(f"`{name.split(' − ')[0]}` {cell(name)}" for name in ai["group_contrasts"]["mh_vs_regime_d"])
        + f"。{joint_text}。只描述，不构成提名。"
    )
    feat = ab["feature_increment"]
    q2 = (
        f"**Q2 · 14 维跨尺度长周期特征在同隔离带 LightGBM 对照下是否带来真实增量？** LightGBM：`p28_ms_lgbm_24h` {views['p28_ms_lgbm_24h']['sharpe']:.4f} 对 `p28_base_lgbm_p168` "
        f"{views['p28_base_lgbm_p168']['sharpe']:.4f}，配对差 {cell('p28_ms_lgbm_24h − p28_base_lgbm_p168')}（{feat.get('p28_ms_lgbm_24h − p28_base_lgbm_p168', '—')}）；"
        f"MLP 侧：`p28_ms_mlp_gate` 对 `p28_ms_mlp_28d_ablation` 的配对差 {cell('p28_ms_mlp_gate − p28_ms_mlp_28d_ablation')}（{feat.get('p28_ms_mlp_gate − p28_ms_mlp_28d_ablation', '—')}）；"
        f"另加 Batch 2 的 `p28_ms_lgbm_24h_pm` {views['p28_ms_lgbm_24h_pm']['sharpe']:.4f}、168H 标签的 `p28_ms_lgbm_168h` {views['p28_ms_lgbm_168h']['sharpe']:.4f}。"
    )
    gate_w = ai["gate_weights"].get("p28_ms_mlp_gate") or {}
    gate_text = "、".join(f"g{h} 中位 {item['median']:.3f} [{item['min']:.3f}, {item['max']:.3f}]" for h, item in gate_w.items()) or "—"
    mh_best = ai["mh_best"]
    native_vs_mh = cell(f"p28_ms_blend_gate_reg_d − {mh_best}")
    q3 = (
        f"**Q3 · 原生多尺度网络（~55k）能否战胜 Track 1 的免费零重训融合与 REGIME_D？** `p28_ms_mlp_24h` {views['p28_ms_mlp_24h']['sharpe']:.4f}、`p28_ms_mlp_gate` "
        f"{views['p28_ms_mlp_gate']['sharpe']:.4f}、`p28_ms_mlp_28d_ablation` {views['p28_ms_mlp_28d_ablation']['sharpe']:.4f}（0.08% 档跨组中位）；门控 − 纯表征 {cell('p28_ms_mlp_gate − p28_ms_mlp_24h')}"
        f"（{ab['gating_vs_representation']}）；样本外门控权重（每折测试段均值的分布）：{gate_text}；融合 + D/R0_DEF 格 `p28_ms_blend_gate_reg_d` {views['p28_ms_blend_gate_reg_d']['sharpe']:.4f}，"
        f"对 REGIME_D {cell('p28_ms_blend_gate_reg_d − REGIME_D')}（{ab['native_vs_incumbent']}），对 MH_best `{mh_best}` {native_vs_mh}（{ab['native_vs_mh_best']}）；"
        f"K_AI28 六项全过的 Track 2 / 3 候选 {sum(1 for item in ai['trigger']['candidates'].values() if item['track'] != 't1' and item['passed'])} 个，MS_best = {tick((ai['trigger']['MS_best'] or {}).get('candidate'))}、MS_aux = {tick((ai['trigger']['MS_aux'] or {}).get('candidate'))}。"
    )
    qv = decisions["q_v3"]
    promo_text = "、".join(f"`{run_id}` {item['n_passed']} / 5" for run_id, item in qv["candidates"].items()) or "（近期窗没有候选）"
    five_text = "；".join(
        f"5 年窗 `{name.split(' − ')[0]}` 对 `{name.split(' − ')[1]}`：" + "、".join(f"{span_names[span]} {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['five_year'][name][span]}）" for span, entry in spans.items())
        for name, spans in track4["bootstrap_five"].items()
    ) or "5 年窗场没有触发"
    refused_text = f"；`{MS_AUX}` 触发了但被联合层 K26-13 既有校验拒绝（{str((track4['refused'] or {}).get('error', ''))[:160]}），未运行、留研发团队裁定" if track4["refused"] else ""
    cap = decisions["capacity"]
    passed_all_text = "、".join(f"`{item['run_id']}`" for item in qv["passed_all"]) or "没有"
    cap_text = f"容量上限 {float(cap['capital_usd']):,.0f} U" if cap["capital_usd"] is not None else "在登记的资金档内未触顶"
    q4 = (
        f"**Q4 · 双窗 Q_v3 联合大考与容量审计** 近期窗 Classic Q_v3 候选 {('、'.join(f'`{run_id}`' for run_id in track4['recent_candidates'])) or '无'}，胜出 `{track4['best_q3'] or '无'}`；"
        f"对 Q_v2 基线 `{BASELINE_RECENT}`（{track4['views'][BASE_TAG][BASELINE_RECENT]['sharpe']:.4f}）的基准档差 "
        + ("；".join(f"`{name.split(' − ')[0]}` {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['recent'][name]}）" for name, entry in track4["bootstrap"].items() if "仅 Maker" not in name) or "—")
        + f"。五条晋级门禁：{promo_text}，全过 {passed_all_text}；{five_text}{refused_text}；"
        f"容量审计对象 `{cap['run_id']}`（{cap['basis']}）：{cap_text}。只描述，不触发盲测解封。"
    )
    return [{"q": f"Q{index}", "a": text} for index, text in enumerate((q1, q2, q3, q4), start=1)]


def render_p28_markdown(data: Mapping[str, Any]) -> str:
    """横向对比的 Markdown（全部由 ``data`` 插值，不写死任何数字）。"""
    boot, seal, decisions, checks = data["boot"], data["seal_check"], data["decisions"], data["checks"]
    ai, track4, cap = data["ai"], data["track4"], data["track4c"]
    views, trigger = ai["views"][BASE_TAG], ai["trigger"]
    reg_d = data["regime_d"]["views"][BASE_TAG]
    consistent = "一致" if checks["trigger_consistent"] else "**不一致**"
    sealed_text = "零越界" if data["sealed"] else "**未通过**"
    book_gaps = [(key, item) for key, item in track4["book_check"].items() if not item["consistent"]]
    book_text = "全部一致" if not book_gaps else "有出入（如实披露，门槛仍按登记值判定）：" + "；".join(f"{key} 引用 {item['quoted']} 对重算 {item['recomputed']}" for key, item in book_gaps)
    lines = [
        "# 阶段二十八 横向对比 · 零重训信号层大小周期融合、14 维跨尺度长周期特征与适度扩容原生多尺度网络 mlp_multiscale · 双窗 Q_v3 联合大考与容量审计", "",
        f"- 生成时间：{data['created_at']}；Gate 1 测试记录：**{data['gate_1']}**" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else ""),
        f"- 窗口：独立 AI 线的 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（{data['window']['ai']['n_folds']} 折）；联合账户的 {data['window']['recent']}、{data['window']['five_year']}",
        f"- 封存核验：{sealed_text}——{seal['checked_inputs']} / {seal['expected_inputs']} 份输入留有核验记录、{int(seal['n_series']):,} 条日收益序列，最晚的末日 {seal['max_end']}"
        "（开发与内部验证池的右端 2026-05-31；2026-06-01 起的封存盲测集与实盘前瞻封存区一个字节都没有读）",
        f"- 配对 Bootstrap：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']} × {float(boot['confidence']):.0%} 区间"
        + ("（与矩阵登记同值）" if data["boot_registered"] else "（测试注入的小样本设置）"), "",
        "## 首页四问", "",
    ]
    for item in data["answers"]:
        lines += [item["a"], ""]

    # 判决一览
    k = decisions["K_AI28"]
    passed_k = "、".join(f"`{name}`" for name in k["passed"]) or "无"
    passed_all = "、".join(f"`{item['run_id']}`" for item in decisions["q_v3"]["passed_all"]) or "没有"
    lines += [
        "## 判决一览（只描述）", "",
        f"- K_AI28：19 个候选里六项全过 {k['n_passed']} 个（{passed_k}）；MH_best = {_tick((k['MH_best'] or {}).get('candidate'))}、"
        f"MS_best = {_tick((k['MS_best'] or {}).get('candidate'))}、MS_aux = {_tick((k['MS_aux'] or {}).get('candidate'))}；⑤ 的参照 `p23_ref_t3_dev` {ai['t3_reference']['status'] or '—'}"
        f"（{ai['t3_reference']['n_days'] if ai['t3_reference']['n_days'] is not None else '—'} 天）；落盘判定与重算{consistent}。",
        f"- Q_v3 五条门禁全过：{passed_all}"
        + (f"；触发清单 {_list(track4['plan'])}，已落盘 {_list(track4['landed'])}" if track4["plan"] else "；没有触发任何条件场") + "。",
        f"- 容量审计对象 `{decisions['capacity']['run_id']}`：" + (f"容量上限 {float(decisions['capacity']['capital_usd']):,.0f} U" if decisions["capacity"]["capital_usd"] is not None else "在登记的资金档内未触顶") + f"——{decisions['capacity']['basis']}",
        f"- 第七项观察（DSR）：试验池 {data['gate7']['pool']['n_runs'] if 'n_runs' in data['gate7']['pool'] else '—'} 场、N_eff {float(data['gate7']['pool'].get('n_eff', float('nan'))):.4f}；中位集成组 DSR(N_eff) ≥ {data['gate7']['threshold']} 的候选 {data['gate7']['n_passed']} / {len(data['gate7']['by_code'])}。",
        "",
    ]

    # 独立 AI 线：19 个候选
    lines += ["## 独立 AI 线 · 19 个候选（21 折开发验证窗；0.08% 档）", "", f"参照 `{REGIME_D_RUN}`：净夏普 {reg_d['sharpe']:.4f}、种子组极差 {reg_d['seed_range']:.3f}、近 10 折 {reg_d['recent10_sharpe']:.2f}、换手 {reg_d['ann_turnover']:.1f}×。", ""]
    rows = []
    for name, kind, _ in ai["order"]:
        item, view, check = trigger["candidates"][name], views[name], ai["checks"][name]
        rows.append((
            name, {"t1": "Track 1", "t2": "Track 2", "t3": "Track 3"}[item["track"]], {"cell": "格", "run": "训练场", "blend": "融合"}[kind],
            check.get("mode") or check.get("fusion") or "—", f"{view['sharpe']:.4f}", _pct(view["ann_return"]), _pct(view["max_drawdown"]), f"{view['ann_turnover']:.1f}×",
            f"{view['recent10_sharpe']:.2f}", f"{view['seed_range']:.3f}", "—" if view["abs_corr_vs_t3"] is None else f"{view['abs_corr_vs_t3']:.3f}",
            "—" if view["abs_corr_vs_regime_d"] is None else f"{view['abs_corr_vs_regime_d']:.3f}", _yes(item["passed"]),
        ))
    lines += [
        *_table(("候选", "轨道", "类别", "模式", "净夏普", "年化收益", "日线最大回撤", "年化单边换手", "近 10 折", "种子组极差", "|ρ| T3", "|ρ| REGIME_D", "K_AI28"), rows),
        "", f"成本档（基准 {BASE_TAG}）：另报 0.15% 压力档与 Maker 档，见 `comparison.json` 的 `ai.views`。", "",
        "### K_AI28 / K_AI28_AUX 逐项（阈值取自矩阵 `pass_gates_ai28`）", "",
    ]
    rows = []
    for name, kind, _ in ai["order"]:
        item = trigger["candidates"][name]
        marks = "".join("✓" if item["checks"][key] else "✗" for key in CHECK_NAMES)
        aux = "—" if item["aux_checks"] is None else "".join("✓" if item["aux_checks"][key] else "✗" for key in ("abs_corr_vs_regime_d", "sharpe_008", "sharpe_015", "recent10_sharpe_008", "ann_turnover", "seed_range"))
        rows.append((name, marks, aux, _yes(item["passed"])))
    lines += [
        *_table(("候选", "①②③④⑤⑥", "辅助（相关 0.08 0.15 近段 换手 极差）", "六项全过"), rows), "",
        "⑥ = 三个集成组 0.08% 档净夏普 max − min；辅助列只对未走主替换的 Track 2 / 3 候选判定（K_AI28_AUX）。", "",
    ]

    # 登记对照
    lines += ["## 规格书第 5 节的登记对照（独立 AI 线；10 天循环区块 × 10,000 次配对 Bootstrap，基准档净夏普差 [90% 区间]）", ""]
    for key, title in CONTRAST_GROUPS:
        lines += [f"**{title}**", ""]
        if key == "gating_vs_representation":
            lines += c26._ci_table({name: ai["bootstrap"][name] for name in ai["group_contrasts"][key]}, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe")
            weights = ai["gate_weights"]
            if weights:
                lines += ["", "样本外门控权重（每折测试段的 [g24, g72, g168] 均值在全部种子 × 折上的分布）：", ""]
                lines += _table(
                    ("运行", "周期", "中位", "min", "max", "逐列标准差的中位"),
                    [(run, f"{hours}H", f"{item['median']:.3f}", f"{item['min']:.3f}", f"{item['max']:.3f}", f"{ai['multiscale'][run]['gate_std_median'][hours]:.3f}") for run, columns in weights.items() for hours, item in columns.items()],
                )
                lines += ["", "`head_24h` 的权重是固定的 [1, 0, 0]（交易预测 = 24H 头）；`scale_gate` 的权重由门控网络在每个决策时点按截面给出（逐列标准差 = 同一决策时点截面上的权重离散度）。", ""]
        else:
            lines += c26._ci_table({name: ai["bootstrap"][name] for name in ai["group_contrasts"][key]}, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe")
            if key == "native_vs_incumbent":
                lines += ["", "双窗 Q_v3 − Q_v2 的配对 Bootstrap 在 Track 4 一节。", ""]
        lines += [""]
    lines += ["**另披露（不在登记的四组里）**", "", *c26._ci_table({name: ai["bootstrap"][name] for name in ai["extra_contrasts"]}, (BASE_TAG,), "sharpe"), ""]

    # Track 4
    t4 = track4
    lines += [
        "## Track 4 · 双窗 Q_v3 联合大考（Classic）", "",
        f"- 触发清单 {_list(t4['plan']) or '无'}；已落盘 {_list(t4['landed']) or '无'}；胜出 `{t4['best_q3'] or '无'}`"
        + (f"；`{MS_AUX}` 触发了但被联合层 K26-13 既有校验拒绝（{str((t4['refused'] or {}).get('error', ''))[:200]}），未运行" if t4["refused"] else "") + "。",
        "",
    ]
    if t4["recent_candidates"]:
        recent_runs = [t4["baseline"], *t4["recent_candidates"]]
        v = t4["views"]
        rows = [(run_id, t4["labels"].get(run_id, "Q_v2 基线"), f"{v[BASE_TAG][run_id]['sharpe']:.4f}", _pct(v[BASE_TAG][run_id]['ann_return']), _pct(v[BASE_TAG][run_id]['max_drawdown']),
                 f"{v[STRESS_TAG][run_id]['sharpe']:.4f}", f"{v[MAKER_TAG][run_id]['sharpe']:.4f}", "—" if v[BASE_TAG][run_id]['min_margin_ratio'] is None else f"{v[BASE_TAG][run_id]['min_margin_ratio']:.2%}",
                 "—" if v[BASE_TAG][run_id]['n_triggers'] is None else f"{int(v[BASE_TAG][run_id]['n_triggers'])}", f"{v[BASE_TAG][run_id]['ai_leg']['turnover']:.1f}×" if v[BASE_TAG][run_id]['ai_leg']['turnover'] is not None else "—")
                for run_id in recent_runs]
        lines += [*_table(("运行", "说明", "净夏普 0.08%", "年化收益", "日线最大回撤", "净夏普 0.15%", "净夏普 Maker", "最低保证金率", "降杠杆触发", "AI 腿年化单边换手"), rows), ""]
        taker_boot = {name: entry for name, entry in t4["bootstrap"].items() if BASE_TAG in entry}  # 只算过 Maker 档的触价核验另列在下面的要点里
        lines += ["配对 Bootstrap（近期窗；净夏普差 [90% 区间]）：", "", *c26._ci_table(taker_boot, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe"), ""]
        if t4["taker_identical"] is not None:
            lines += [f"- `{Q3_MK}` 的四个 Taker 档与胜出候选逐位相同（触价模型只在 Maker 档生效）；Maker 档差 {c26._ci26(t4['bootstrap'][f'{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）'][MAKER_TAG]['sharpe']) if f'{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）' in t4['bootstrap'] else '—'}。", ""]
    promo = t4["promotion"]
    rows = []
    for run_id, item in promo["candidates"].items():
        rows.append((run_id, *(("✓" if item["checks"][key]["passed"] else ("—" if not item["checks"][key].get("determinable", True) else "✗")) for key in ("a", "b", "c", "d", "e")), f"{item['n_passed']} / 5", _yes(item["passed"])))
    lines += ["### Q_v3 五条晋级门禁（纯开发窗、Classic；门槛取自矩阵）", "", *_table(("候选", "①", "②", "③", "④", "⑤", "通过", "五条全过"), rows, left=1), "", "✓ 通过、✗ 未过、— 不可判定（没有对应的派生场）。", ""]
    lines += [f"- {key}：{text}" for key, text in c27.PROMOTION_ITEMS] + [""]
    for run_id, item in promo["candidates"].items():
        c_ = item["checks"]
        lines += [
            f"- `{run_id}`：① 净夏普 {_num(c_['a']['sharpe'], 4)} / 年化 {_pct(c_['a']['ann_return'])}；② 回撤 {_pct(promo['candidates'][run_id]['recent_max_drawdown'])}、卡玛 {_num(c_['b']['calmar'])}"
            f"（基线 {_num(c_['b']['baseline_calmar'])}）；③ 0.15% 档 {_num(c_['c']['sharpe_015'], 4)}、触价 Maker {_num(c_['c']['touch_maker_sharpe'], 4)}；④ 5 年全期 {_num(c_['d'].get('full_5y_sharpe'), 4)} / 早期段 {_num(c_['d'].get('early_sharpe'), 4)}"
            f"（下限 {_num(promo['thresholds']['early_era_sharpe_floor'], 3)}）；⑤ 最低保证金率 {_pct(c_['e']['min_margin_ratio'])}、降杠杆 {c_['e']['n_deleverage_triggers']} 次、Gate 1 {c_['e']['gate_1']}、封存{'零越界' if c_['e']['sealed'] else '未通过'}。",
        ]
    lines += ["", "### 5 年窗（早期段 / 近期段 / 全期 + 崩盘切片）", ""]
    if t4["five_year"]:
        seg = t4["segments"]
        rows = [(run_id, *(f"{seg[run_id]['segments'][BASE_TAG][span]['sharpe']:.4f}" for span in ("early_era", "recent_era", "full_5y")),
                 _pct(seg[run_id]['segments'][BASE_TAG]['full_5y']['total_return']), _pct(seg[run_id]['segments'][BASE_TAG]['full_5y']['max_drawdown']),
                 *(f"{seg[run_id]['slices'][name]['sharpe']:.3f}" for name, *_ in c9.P13_CRASHES)) for run_id in t4["five_year"]]
        lines += [*_table(("运行", "早期段", "近期段", "5 年全期", "5 年累计", "5 年最大回撤", *(f"{name} 净夏普" for name, *_ in c9.P13_CRASHES)), rows), ""]
        lines += ["配对 Bootstrap（5 年窗三段；净夏普差 [90% 区间]）：", "", *c26._ci_table({name: entry["full_5y"] for name, entry in t4["bootstrap_five"].items()}, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe"), ""]
        for span, label in (("early_era", "早期段"), ("recent_era", "近期段")):
            lines += [f"{label}：", "", *c26._ci_table({name: entry[span] for name, entry in t4["bootstrap_five"].items()}, (BASE_TAG,), "sharpe"), ""]
    else:
        lines += ["5 年窗场没有触发。", ""]
    lines += ["### 四支柱归因（中位集成组、基准档）", ""]
    rows = [(run_id, *(f"{value:+.4f}" if value is not None else "—" for value in t4["pillars_mid"][run_id].values())) for run_id in t4["views"][BASE_TAG]]
    lines += [*_table(("运行", *c24.PILLAR_KEYS), rows), "", "### 容量审计（Track 4C）", "", *c26.render_capacity_markdown(cap, title=False), ""]

    # 第七项 / 核对
    gate7 = data["gate7"]
    lines += [
        "### 第七项观察 · 最新 DSR 试验池", "",
        f"- 试验池（只计 {gate7['pool_until']} 及更早入库的运行）：{gate7['pool']['n_runs']} 场、`n_raw` {gate7['pool']['n_raw']}、`N_eff` {float(gate7['pool']['n_eff']):.4f}、"
        f"`sr_var_daily` {float(gate7['pool']['sr_var_daily']):.4e}、期望最大夏普（年化）按 `n_raw` {float(gate7['pool']['expected_max_sr']['n_raw']['annual']):.4f} / 按 `n_eff` {float(gate7['pool']['expected_max_sr']['n_eff']['annual']):.4f}、{int(gate7['pool']['n_days']):,} 天。",
        f"- 中位集成组 DSR(N_eff) ≥ {gate7['threshold']}：{gate7['n_passed']} / {len(gate7['by_code'])}；三个集成组全过 {gate7['n_all_groups_passed']}。只观察，不作一票否决。",
        "",
        "## 核对", "",
        f"- 独立 AI 线：19 个候选的登记核对全部通过；落盘的触发判定与重算{consistent}；账务恒等式最大误差 {checks['identity_max']:.2e}；逐档由日收益重算的序列 {int(checks['n_verified_series']):,} 条。",
        f"- 联合运行：四支柱恒等式最大误差 {max(block['identity'] for block in checks['joint'].values()):.2e}；轧差恒等式最大误差 {checks['netting_identity_max']:.2e}"
        f"（逐档上限的最大值 {checks['netting_identity_tol_max']:.2e}）；登记引用值与重算的出入见 `book_check`。",
        "- 任务书引用值核对：" + book_text,
    ]
    if t4["refused"]:
        lines += [f"- `p28_q3_ms_aux` 的拒绝留档：`{(t4['refused'] or {}).get('file', REFUSAL_FILE)}`（{str((t4['refused'] or {}).get('error', ''))[:240]}）。"]
    lines += ["", "## 注意", ""] + [f"- {text}" for text in data["caveats"]] + [""]
    return "\n".join(lines)


def capacity_existing28(root: Path) -> list[str]:
    """阶段二十八产出目录里已经落盘的容量审计文件（只写一次）。"""
    folder = Path(root) / OUT_DIR
    return sorted(name for name in ("capacity_audit.md", "capacity_audit.json") if (folder / name).is_file())


def write_capacity_outputs28(root: Path, audit: Mapping[str, Any]) -> list[Path]:
    """Track 4C 的容量审计落盘到阶段二十八的产出目录（只写一次；渲染复用阶段二十六的同一函数，口径 K28-15）。"""
    path = root / OUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ("capacity_audit.md", "capacity_audit.json") if (path / name).exists()]
    if existing:
        raise FileExistsError(f"{OUT_DIR} 里已经有 {existing}：容量审计只写一次")
    written = []
    for name, text in (
        ("capacity_audit.md", "\n".join([f"# 阶段二十八 Track 4C · 资金容量与市场冲击审计 · `{audit['run_id']}`", ""] + c26.render_capacity_markdown(audit, title=False)) + "\n"),
        ("capacity_audit.json", json.dumps(ec.jsonable(audit), ensure_ascii=False, indent=1) + "\n"),
    ):
        target = path / name
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written
