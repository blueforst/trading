#!/usr/bin/env python
"""阶段二十七 Track 4：条件触发的机械判定与条件场配置的生成（docs/PHASE27_REGISTER.md 第 3.5 节、口径 K27-11）。

只读两份触发判定（``reports/indep_ai/phase27_slow/trigger.json`` 的 ``K_SLOW27`` 与
``reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json`` 的 ``K_CARRY_IDLE``）和已落盘的联合运行，按登记第 5 节机械决定哪些条件场触发；
未触发的不补跑、触发了的必须跑齐。不重跑、不调参、不改任何阈值。

用法：
    uv run python scripts/run_phase27_track4.py --plan            只读：打印触发清单与每一场的落盘状态（不写任何文件）
    uv run python scripts/run_phase27_track4.py --make-configs    为触发了、但还没有配置的条件场生成 configs/joint/<名>.yaml（只生成不存在的）
    uv run python scripts/run_phase27_track4.py --make-configs --only p27_q3_dual_ai_05,p27_q3_dual_ai_075    只生成这两场（胜出者要等它们落盘才定）
启动各场（串行、只跑一次）：uv run python scripts/run_phase12a_quad.py --config configs/joint/<名>.yaml --run-id <名> --no-stress
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.indep_ai import cells as ce  # noqa: E402
from src.joint import compare_p27 as cp  # noqa: E402
from src.joint import quad_pillar as qp  # noqa: E402

TEMPLATES = {
    "recent": "configs/joint/p24_q_regd_10_net.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml",
    "idle_recent": cp.CARRY_IDLE, "idle_five_year": cp.CARRY_IDLE_5Y,
}
BUDGET_KEYS = cp.MAIN_BUDGET


def _load(root: Path, rel: str) -> dict[str, Any]:
    return yaml.safe_load((root / rel).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_state(root: Path) -> dict[str, Any]:
    """只读的触发清单：两个门槛的过线与否、近期窗 Classic Q_v3 的落盘与胜出者、每一场条件运行的状态（landed / configured / pending / not_triggered）。"""
    slow_path, carry_path = root / ce.P27_OUT_DIR / ce.P27_TRIGGER_FILE, root / cp.OUT_DIR / cp.CARRY_IDLE_TRIGGER
    for path, gate in ((slow_path, "K_SLOW27"), (carry_path, "K_CARRY_IDLE")):
        if not path.is_file():
            raise SystemExit(f"{gate} 的触发判定还没有落盘（{path.relative_to(root).as_posix()}）：Track 4 只在两份 trigger.json 都写出之后判定")
    slow = json.loads(slow_path.read_text(encoding="utf-8"))
    carry = json.loads(carry_path.read_text(encoding="utf-8"))
    passed = {"K_SLOW27": bool(slow["passed"]), "K_CARRY_IDLE": bool(carry["passed"])}
    for run_id in cp.q27.CARRY_IDLE_RUNS:
        if not (root / cp.JOINT_DIR / run_id / "summary.json").is_file():
            raise FileNotFoundError(f"Track 3 的必跑联合运行 {run_id} 尚未落盘：先跑完 Track 3 再做 Track 4 的判定")
    landed = sorted(path.name for path in (root / cp.JOINT_DIR).glob("p27_q3_*") if path.is_dir())
    classic = [run_id for run_id in cp.CLASSIC_RECENT if run_id in landed]
    sharpes = {
        run_id: cp.c24._median([
            json.loads((root / cp.JOINT_DIR / run_id / "summary.json").read_text(encoding="utf-8"))["groups"][unit]["levels"][cp.BASE_TAG]["metrics"].get("sharpe") for unit in cp.GROUPS
        ])
        for run_id in classic
    }
    best = cp.best_classic_q3_27(sharpes)
    plan = cp.q3_plan27(passed, classic, best)
    return {
        "passed": passed, "slow_best": slow["best"], "landed": landed, "classic": classic, "sharpes": sharpes, "best": best, "plan": plan,
        "status": {
            name: ("not_triggered" if name not in plan else "landed" if name in landed else "configured" if (root / "configs/joint" / f"{name}.yaml").is_file() else "pending")
            for name in (cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL, cp.Q3_MK, cp.Q3_5Y)
        },
        "note": "best_5y 在胜出者是机会型 Carry 场时不跑（直接复用 p27_q3_carry_idle_5y）",
    }


def _slow_leg(root: Path, best: Mapping[str, Any]) -> dict[str, Any]:
    """slow_ai 扩展腿（口径 K27-11）：预测源 = Slow_best 的预测源运行；交易规则 = 该候选实际使用的规则（格：汇总的 rules；训练 / 融合：配置的 trading 段），
    再把五个预算键缩到 0.50×；六段配置取自预测源运行的配置，窗口换成近期窗的尾部子窗（K18）。"""
    source = str(best["source"]).replace("\\", "/").rsplit("/", 1)[-1]
    if best["kind"] == "cell":
        summary = json.loads((root / ce.P27_RUNS_DIR / str(best["candidate"]) / "summary.json").read_text(encoding="utf-8"))
        trading = dict(summary["rules"])
    else:
        trading = dict(_load(root, f"configs/indep_ai/{source}.yaml")["trading"])
    for key in BUDGET_KEYS:
        trading[key] = 0.5 * float(trading[key])
    assert all(abs(float(trading[key]) - value) < 1e-12 for key, value in cp.SLOW_BUDGET.items()), {key: trading[key] for key in BUDGET_KEYS}
    config = _load(root, f"configs/indep_ai/{source}.yaml")
    leg: dict[str, Any] = {
        "name": "slow_ai", "reuse_preds": [f"outputs/{source}"], "group_preds_mode": True,
        "reuse_preds_sha256": {f"g{k}": _sha256(root / "outputs" / source / f"predictions_g{k}.parquet") for k in (1, 2, 3)},
        "budget": "0.50x", "shared_universe": True, "run": {**copy.deepcopy(config["run"]), "name": "xai_slow_ai"},
        **{section: copy.deepcopy(config[section]) for section in ("data", "universe", "folds", "window", "model", "trading")},
    }
    leg["trading"] = trading
    for section in ("cost", "diagnostics"):
        if section in config:
            leg[section] = copy.deepcopy(config[section])
    template = _load(root, TEMPLATES["recent"])
    leg["data"]["start"] = template["ai"]["data"]["start"]
    leg["folds"].update(fit_start=template["ai"]["folds"]["fit_start"], oos_start=template["ai"]["folds"]["oos_start"], n_folds=template["ai"]["folds"]["n_folds"])
    return leg


def _set_budget(cfg: dict[str, Any], budget: Mapping[str, float]) -> None:
    for key, value in budget.items():
        cfg["ai"]["trading"][key] = value


def _idle_tier(cfg: dict[str, Any], root: Path) -> None:
    idle_cfg = _load(root, f"configs/joint/{cp.CARRY_IDLE}.yaml")
    cfg["carry"]["rules"] = copy.deepcopy(idle_cfg["carry"]["rules"])


def make_config(root: Path, name: str, state: Mapping[str, Any]) -> Path:
    path = root / "configs/joint" / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的配置：{path.as_posix()}")
    best = state["best"]
    if name in (cp.DUAL_05, cp.DUAL_075, cp.Q3_FULL):
        if state["slow_best"] is None:
            raise SystemExit(f"{name} 触发了，但 trigger.json 里没有 Slow_best")
        cfg = _load(root, TEMPLATES["recent"])
        cfg["extra_ai_legs"] = [_slow_leg(root, state["slow_best"])]
        if name == cp.DUAL_075:
            _set_budget(cfg, cp.MAIN_BUDGET_075)
        if name == cp.Q3_FULL:
            dual = [run_id for run_id in (cp.DUAL_05, cp.DUAL_075) if run_id in state["landed"]]
            if len(dual) != 2:
                raise SystemExit(f"{cp.Q3_FULL} 需要两场双周期先落盘（当前 {dual}）")
            winner = max(dual, key=lambda run_id: (state["sharpes"][run_id], -dual.index(run_id)))
            _set_budget(cfg, cp.MAIN_BUDGET if winner == cp.DUAL_05 else cp.MAIN_BUDGET_075)
            _idle_tier(cfg, root)
    elif name == cp.Q3_MK:
        cfg = _load(root, f"configs/joint/{best}.yaml")
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
    elif name == cp.Q3_5Y:
        if best == cp.CARRY_IDLE:
            raise SystemExit("胜出者是机会型 Carry 场：按登记直接复用 p27_q3_carry_idle_5y，不生成 p27_q3_best_5y")
        cfg = _load(root, f"configs/joint/{best}.yaml")
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
        five = _load(root, TEMPLATES["five_year"])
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
    header = (
        f"crypto_xs_quant — 阶段二十七 Track 4 · 条件联合运行 · {name}\n"
        f"登记：docs/PHASE27_REGISTER.md 第 3.5 节、口径 K27-11；由 scripts/run_phase27_track4.py --make-configs 按两份 trigger.json 机械生成"
        f"（K_SLOW27 {'过线' if state['passed']['K_SLOW27'] else '不过线'}、K_CARRY_IDLE {'过线' if state['passed']['K_CARRY_IDLE'] else '不过线'}；胜出的近期窗 Classic Q_v3 = {best}）。\n"
        f"不做任何调参。2026-06-01 起封存，一个字节都不读。\n"
        f"运行（只跑一次；--no-stress）：uv run python scripts/run_phase12a_quad.py --config configs/joint/{name}.yaml --run-id {name} --no-stress\n"
    )
    path.write_text("# " + header.strip("\n").replace("\n", "\n# ") + "\n" + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十七 Track 4：条件触发的机械判定与条件场配置生成")
    parser.add_argument("--plan", action="store_true", help="只读：打印触发清单与落盘状态")
    parser.add_argument("--make-configs", action="store_true", help="为触发了、但还没有配置的条件场生成配置（只生成不存在的）")
    parser.add_argument("--only", default="", help="与 --make-configs 连用：只生成逗号分隔的这几个条件场（都必须在触发清单里；双周期场先跑、胜出者定了再派生 _mk / _5y）")
    parser.add_argument("--root", default=str(_ROOT), help="仓库根目录")
    args = parser.parse_args(argv)
    if not (args.plan or args.make_configs):
        parser.error("需要 --plan 或 --make-configs")
    root = Path(args.root)
    state = plan_state(root)
    print(f"K_SLOW27 {'过线' if state['passed']['K_SLOW27'] else '不过线'}；K_CARRY_IDLE {'过线' if state['passed']['K_CARRY_IDLE'] else '不过线'}；"
          f"近期窗 Classic Q_v3 已落盘 {state['classic']}，胜出 {state['best']}；触发清单 {state['plan']}")
    for name, status in state["status"].items():
        print(f"  {name}: {status}")
    if args.only:
        wanted = [item.strip() for item in args.only.split(",") if item.strip()]
        unknown = [name for name in wanted if name not in state["plan"]]
        if unknown or not args.make_configs:
            parser.error(f"--only 只能列触发清单里的条件场并对 --make-configs 使用：不在清单里的是 {unknown}")
        for name in wanted:
            if state["status"][name] == "pending":
                print("wrote", make_config(root, name, state).as_posix())
    elif args.make_configs:
        for name in state["plan"]:
            if state["status"][name] == "pending":
                print("wrote", make_config(root, name, state).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
