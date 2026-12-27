"""【联合层 · 阶段二十八】横向对比与 Track 4 的条件场（docs/PHASE28_REGISTER.md 第 3.5 节、第 5 节、口径 K28-14 / K28-15 / K28-17）。

只读已落盘的产物，不重跑、不调参、不改任何阈值。本文件先落 Track 4 的机械判定与条件场配置生成（:func:`plan_state28` /
:func:`make_config28`），横向对比报告的读入与核对在阶段二十八 Step 5 补齐。

Track 4 的条件触发只看 ``reports/indep_ai/phase28_multiscale/trigger.json``（``K_AI28`` / ``K_AI28_AUX`` 的机械判定）：

* ``MH_best`` 存在 → ``p28_q3_mh_replace``（近期窗 Classic，AI 腿 1.00× = MH_best 的组级预测 + 它实际使用的规则）；
* ``MS_best`` 存在 → ``p28_q3_ms_replace``；
* ``MS_aux`` 存在且 ``MS_best`` 不存在 → ``p28_q3_ms_aux``（主腿 24H REGIME_D 0.75× + 扩展腿 0.50× MS_aux，``shared_universe: true``）；
* 存在任一近期窗 ``Q_v3`` → ``p28_q3_best_mk``（胜出者的触价 Maker）与 ``p28_q3_best_5y``（胜出者的 5 年窗 + 触价 Maker）。

未触发的不补跑、触发了的必须跑齐。AI 段的六段配置取自预测源自己的配置，窗口换成近期窗的尾部子窗（口径 K18）；预测源是零重训格时
规则取该格汇总登记的 ``rules``（含格的覆写键），是训练 / 融合运行时取其配置的 ``trading`` 段。
"""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ..indep_ai import cells as ce
from . import compare_p24 as c24
from . import quad_pillar as qp

__all__ = [
    "AUX_BUDGET", "AUX_NAME", "BASE_TAG", "CLASSIC_RECENT", "MAIN_BUDGET", "MAIN_BUDGET_075", "MH_REPLACE", "MS_AUX", "MS_REPLACE", "OUT_DIR", "Q3_5Y", "Q3_LABELS",
    "Q3_MK", "STAGE", "TEMPLATES", "ai_section28", "best_classic_q3_28", "candidate28", "make_config28", "plan_state28", "q3_plan28", "sha256_of", "trigger_path28",
]

STAGE = "阶段二十八 零重训信号层大小周期融合、14 维跨尺度长周期特征与适度扩容原生多尺度神经网络 mlp_multiscale · 双窗 Q_v3 联合大考与容量审计 · 横向对比"
OUT_DIR = "reports/joint/phase28_multiscale_native"
JOINT_DIR = "reports/joint"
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
SPOT_COLLATERAL_CLASSIC = 0.0  # Classic：分离钱包，现货不做质押折算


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


def plan_state28(root: Path) -> dict[str, Any]:
    """只读的触发清单：trigger.json 的三个胜出者、已落盘的 ``p28_q3_*``、近期窗 Classic 的胜出者、每一场条件运行的状态
    （landed / configured / pending / not_triggered）。"""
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
    return {
        "trigger": trigger, "best_recent": {key: trigger.get(key) for key in ("MH_best", "MS_best", "MS_aux")}, "landed": landed, "stale": stale,
        "classic": classic, "sharpes": sharpes, "best": best, "plan": plan,
        "status": {
            name: (
                "not_triggered" if name not in plan else "landed" if name in landed
                else "configured" if (root / "configs/joint" / f"{name}.yaml").is_file() else "pending"
            )
            for name in (MH_REPLACE, MS_REPLACE, MS_AUX, Q3_MK, Q3_5Y)
        },
    }


# --------------------------------------------------------------------------------------
# Track 4：预测源 → AI 段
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
            if summary.get("multi_horizon", {}).get("mode") != "weighted":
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
    ``oos_start`` / ``n_folds``，口径 K18）；``trading`` = 该候选实际使用的规则，五个预算键换成 ``budget``（与来源的 1.00× 预算核对）；
    ``reuse_preds`` 钉预测源目录，``reuse_preds_sha256`` 钉三份组级文件的 SHA-256。"""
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
    trading = {**source_rules, **{key: float(value) for key, value in budget.items()}}
    section["trading"] = trading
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


def make_config28(root: Path, name: str, state: Mapping[str, Any]) -> Path:
    """为触发了、但还没有配置的条件场生成 ``configs/joint/<名>.yaml``（只生成不存在的；全部常数只来自模板、trigger.json 与预测源）。"""
    path = root / "configs/joint" / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的配置：{path.as_posix()}")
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
