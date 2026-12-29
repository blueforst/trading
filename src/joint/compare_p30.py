"""【联合层 · 阶段三十】横向对比与 Track 4 的条件场（docs/PHASE30_REGISTER.md 第 3.7 节、第 5 节、规格书第 6 ~ 7 节、口径 K30-14 ~ K30-18）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* 全部独立 AI 线候选与对照的登记核对（Track 0B 的两场交叉融合与两格、Track 1 的四个慢入快出格、Track 2 的三场 LightGBM / 一场 MLP / 一场融合与格、
  Track 3 的 FiLM MLP / 融合与两格，另读入 Phase 23 / 28 的对照）与四项架构物理体检表（六 UTC 时点稳健性、季度内老化 M1 / M2 / M3、五大反转窗口、
  FiLM 内部表征分化与跨家族相关矩阵；口径 K30-1 / K30-2 / K30-15）；
* Track 0B 的 2×2 归因（LGBM 侧 / MLP 侧主效应与交互项，附配对 Bootstrap）；
* 三个 AI 线门禁（``K_EXEC30`` / ``K_ADAPT30`` / ``K_FILM30``）：三份 ``trigger.json`` 按落盘汇总重算并逐项核对；
* Track 4：条件触发的经典双窗 ``Q_v4``（``reports/joint/p30_q4_*/``，基准 ``Q_v3``）、五条晋级门禁与容量审计（口径 K30-14 / K30-18）；
* 另报第七项观察门槛（最新 DSR 试验池，只计本阶段及更早入库的运行）。

Track 4 的条件触发只看三份 ``trigger.json`` 的机械判定：``K_EXEC30_24h_passed`` → ``p30_q4_exec``；``K_ADAPT30_passed`` → ``p30_q4_adapt``；
``K_FILM30_passed`` → ``p30_q4_film``；过线 ≥ 2 项 → ``p30_q4_combo``；存在任一近期窗 ``Q_v4`` → ``p30_q4_best_mk`` 与 ``p30_q4_best_5y``。
未触发的不补跑、触发了的必须跑齐。入口 ``scripts/compare_phase30.py``；产出 ``reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}``
与 ``capacity_audit.{md,json}``。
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
from ..indep_ai.pipeline import runs_all
from ..judge import metrics as mt
from . import compare_p24 as c24
from . import compare_p25 as c25
from . import compare_p26 as c26
from . import compare_p27 as c27
from . import compare_p29 as c29
from . import quad_p24 as q24
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "OUT_DIR", "STAGE", "TEMPLATES", "MATRIX_PATH", "BASE_TAG", "STRESS_TAG", "MAKER_TAG", "GROUPS", "RECENT", "JOINT_TAGS", "TAKER_TAGS", "LEVEL_TAGS",
    "WINDOWS", "SEGMENTS", "BOOT", "POOL_UNTIL", "Q4_ALL", "CLASSIC_RECENT", "Q4_LABELS", "EXEC_KEYS", "BASELINE_BOOK", "REVERSAL_LABELS", "PROMOTION_ITEMS30",
    "build_p30_report", "capacity_existing", "capacity_object30", "config30", "joint_specs30", "make_config30", "p30_answers", "p30_decisions",
    "plan_state30", "q4_plan30", "render_p30_markdown", "write_capacity_outputs", "check_joint_run30", "check_ai_object30", "ai_objects30", "ai_inputs30",
    "trigger_consistency30", "baseline_specs30", "q_v4_promotion30", "window_facts30", "reversal30", "daily_corr30", "diag22_weights30", "ai_contrasts30",
    "film_facts30", "sha256_of",
]

STAGE = "阶段三十 研究纲领 v3.0 架构重构第一弹：外审缺陷清零、慢入快出、月度滚动与指数时间衰减、体制内化 FiLM MLP 与 Q_v4 条件运行 · 横向对比"
OUT_DIR = "reports/joint/phase30_arch_v3_adaptation_exec"
JOINT_DIR = "reports/joint"
TEMPLATES: dict[str, str] = {"recent": "configs/joint/p29_q3_barbell.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"}
MATRIX_PATH = ce.P30_MATRIX_PATH
BASE_TAG: str = c24.BASE_TAG
STRESS_TAG = "0.1500%"
MAKER_TAG: str = c25.MAKER_TAG
GROUPS: tuple[str, ...] = c25.GROUPS
RECENT: str = c25.RECENT
JOINT_TAGS: tuple[str, ...] = c24.JOINT_TAGS
TAKER_TAGS: tuple[str, ...] = c24.TAKER_TAGS
LEVEL_TAGS: tuple[str, ...] = c24.LEVEL_TAGS
WINDOWS: dict[str, dict[str, Any]] = c26.WINDOWS
SEGMENTS: tuple[tuple[str, str, str, int], ...] = c26.SEGMENTS26
BOOT: dict[str, Any] = dict(c20.BOOT)
DSR_PASS = float(dsr.DSR_PASS)
POOL_UNTIL = "阶段三十"
REVERSAL_LABELS: tuple[str, ...] = ce.P30_REVERSAL_LABELS
HOURS: tuple[int, ...] = ce.P30_HOURS
IDENTITY_TOL = float(c22.IDENTITY_TOL)
METRIC_TOL = float(c24.METRIC_TOL)
SPOT_COLLATERAL_CLASSIC = 0.0
# Track 4 的六场条件运行（矩阵 track4_joint_qv4.conditional_runs 的登记顺序）
Q4_EXEC, Q4_ADAPT, Q4_FILM, Q4_COMBO, Q4_MK, Q4_5Y = "p30_q4_exec", "p30_q4_adapt", "p30_q4_film", "p30_q4_combo", "p30_q4_best_mk", "p30_q4_best_5y"
Q4_ALL: tuple[str, ...] = (Q4_EXEC, Q4_ADAPT, Q4_FILM, Q4_COMBO, Q4_MK, Q4_5Y)
CLASSIC_RECENT: tuple[str, ...] = (Q4_EXEC, Q4_ADAPT, Q4_FILM, Q4_COMBO)
Q4_LABELS: dict[str, str] = {
    Q4_EXEC: "Q_v3 + AI 腿打开 Exec_best 的两个慢入快出键",
    Q4_ADAPT: "Q_v3 + AI 腿换用 Adapt_best（月度滚动 / 指数衰减后的融合预测 + D + R0_DEF）",
    Q4_FILM: "Q_v3 + AI 腿换用 Film_best（体制内化 FiLM 融合预测 + D [+ R0_DEF]）",
    Q4_COMBO: "过线项叠加（Exec_best 的两个键 + Adapt / Film 里 UTC 00 0.08% 档净夏普较高的 AI 预测）",
    Q4_MK: "胜出候选的触价 Maker 核验",
    Q4_5Y: "胜出候选的 5 年窗",
}
EXEC_KEYS: tuple[str, ...] = ("open_fraction", "resize_reduce_fraction")
BASELINE_RECENT, BASELINE_RECENT_MK, BASELINE_5Y = "p29_q3_barbell", "p29_q3_best_mk", "p29_q3_best_5y"
# 矩阵 incumbent_references 里引用的 Q_v3 读数：报告逐项与重算结果核对并如实披露（门槛仍按登记值判定）
BASELINE_BOOK: dict[str, float] = {
    "recent_sharpe_008": 2.4431, "recent_ann_return": 0.4337, "recent_mdd": 0.1157, "recent_sharpe_015": 2.2354, "recent_touch_maker_sharpe": 2.5170,
    "five_year_sharpe_008": 2.0910, "five_year_early_sharpe": 1.5866,
}
PROMOTION_ITEMS30: tuple[tuple[str, str], ...] = (
    ("a", "① 近期 0.08% 档跨组中位净夏普 > 2.4431 且年化收益 ≥ 43.37%"),
    ("b", "② 近期日线最大回撤浅于 -11.57%（或卡玛提升 ≥ +0.25 且最大回撤 ≤ 12.0%）"),
    ("c", "③ 近期 0.15% 档净夏普 ≥ 2.2354 且 1H 触价 Maker 档 ≥ 2.5170（只对有 _mk 衍生场的候选判定）"),
    ("d", "④ 5 年全期 0.08% 档净夏普 ≥ 2.0910 且早期段 ≥ 1.5366 且五大反转窗口合计严格优于 Q_v3（只对有 5 年窗衍生场的候选判定）"),
    ("e", "⑤ 最低保证金率 ≥ 35%、近期降杠杆触发 ≤ 6 次、游离 HEAD Gate 1 v4 干净通过且封存核验零越界"),
)
REGIME_D_RUN = ce.P25_REGIME_D_RUN
MH_RUN = ce.P30_MH_RUN
AI30_RUNS_DIR = "reports/indep_ai"
DIAG_BLEND_DIR = f"{ce.P30_OUT_DIR['0b']}/blends"
STAGE2A_MODES: tuple[str, ...] = ce.P30_STAGE2A_MODES
ADAPT_BLEND, FILM_BLEND, ADAPT_MLP, FILM_MLP = "p30_blend_adapt_r1", "p30_blend_film_raw", "p30_mlp_adapt", "p30_mlp_film_ctx"
LGBM_BASE, MLP_BASE, BLEND_BASE = "p23_lgbm_base_v2", "p23_mlp_base_v2", "p23_blend_base_v2_r1"
DIAG_A, DIAG_B, DIAG_C, DIAG_D = "p28_ms_blend_28d_reg_d", "p30_diag_lgbm28_mlp42_reg_d", "p30_diag_lgbm42_mlp28_reg_d", "p28_ms_blend_gate_reg_d"
AI30_TRACKS: tuple[str, ...] = ("exec", "adapt", "film")
TRACK_TEXT = {"exec": "Track 1", "adapt": "Track 2B", "film": "Track 3"}
DEV_OOS_START = "2021-03-01"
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


def _joint_landed(root: Path, run_id: str) -> bool:
    return (root / JOINT_DIR / run_id / "summary.json").is_file()


def _joint_median_sharpe(root: Path, run_id: str) -> float:
    summary = _load_json(root / JOINT_DIR / run_id / "summary.json")
    values = [float(summary["groups"][unit]["levels"][BASE_TAG]["metrics"]["sharpe"]) for unit in summary["groups"]]
    return float(statistics.median(values))


def _months_until_dev_end(oos_start: str) -> int:
    """样本外起点到开发窗右端（2026-05 为最后一折）的自然月数：2021-03 → 63、2023-12 → 30。"""
    year, month = int(str(oos_start)[:4]), int(str(oos_start)[5:7])
    return (2026 - year) * 12 + (6 - month)


# --------------------------------------------------------------------------------------
# Track 4：条件触发的机械清单与配置生成
# --------------------------------------------------------------------------------------
def q4_plan30(trigger: Mapping[str, Any], classic_landed: Sequence[str]) -> list[str]:
    """条件运行的机械清单（登记第 3.7 节）：三个 AI 线门禁的 24H / 融合格过线各决定一场；过线 ≥ 2 项 → 合体场；存在任一近期窗 ``Q_v4``
    （已落盘的 ``CLASSIC_RECENT``）→ 胜出候选的触价 Maker 核验与 5 年窗。返回按登记顺序的去重清单。"""
    exec_on, adapt, film = (bool(trigger.get(key)) for key in ("exec", "adapt", "film"))
    passed = [name for name, on in ((Q4_EXEC, exec_on), (Q4_ADAPT, adapt), (Q4_FILM, film)) if on]
    if len(passed) >= 2:
        passed.append(Q4_COMBO)
    any_recent = bool(classic_landed)
    want = {Q4_EXEC: exec_on, Q4_ADAPT: adapt, Q4_FILM: film, Q4_COMBO: Q4_COMBO in passed, Q4_MK: any_recent, Q4_5Y: any_recent}
    return [name for name in Q4_ALL if want[name]]


def best_classic_q4_30(recent_sharpes: Mapping[str, float | None]) -> str | None:
    """近期窗 Classic ``Q_v4`` 场里 ``0.08%`` 档跨组中位净夏普最高的一场（同分取登记顺序靠前；不含 ``_mk`` / ``_5y``）。"""
    order = [run_id for run_id in CLASSIC_RECENT if run_id in recent_sharpes and recent_sharpes[run_id] is not None]
    return max(order, key=lambda run_id: (recent_sharpes[run_id], -order.index(run_id))) if order else None


def combo_winner30(trigger: Mapping[str, Any]) -> dict[str, Any] | None:
    """``p30_q4_combo`` 的 AI 预测（口径 K30-14）：Adapt / Film 同过线时取 UTC 00 0.08% 档净夏普较高的一条（同分取登记顺序靠前的 Adapt）；
    只过线一条就是它；一条都没有（只有 Exec 过线）→ ``None``（合体场不触发）。"""
    winners = [trigger.get(key) for key in ("Adapt_best", "Film_best") if trigger.get(key)]
    if not winners:
        return None
    return max(winners, key=lambda item: (float(item["utc00_08"]), -winners.index(item)))


def _exec_keys_of(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any] | None:
    """``K_EXEC30`` 的 24H 过线格的执行开关（两个键 + 格名）；触发判定未落盘或 24H 组没过线时 ``None``。"""
    return ce.p30_exec_best_of(root, matrix)


def plan_state30(root: Path) -> dict[str, Any]:
    """只读的触发清单：三份 trigger.json 的三个判定与胜出者、已落盘的 ``p30_q4_*``、近期窗 Classic 的胜出者、每一场条件运行的状态。"""
    paths = {track: root / ce.P30_OUT_DIR[track] / ce.P30_TRIGGER_FILE for track in AI30_TRACKS}
    for track, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{TRACK_TEXT[track]} 的触发判定还没有落盘（{path.as_posix()}）：Track 4 只在三份 trigger.json 写出之后判定")
    exec_t, adapt_t, film_t = (_load_json(paths[track]) for track in AI30_TRACKS)
    trigger = {
        "exec": bool(exec_t.get("K_EXEC30_24h_passed")), "adapt": bool(adapt_t.get("K_ADAPT30_passed")), "film": bool(film_t.get("K_FILM30_passed")),
        "Exec_best": exec_t.get("Exec_best"), "Adapt_best": adapt_t.get("Adapt_best"), "Film_best": film_t.get("Film_best"),
    }
    landed = sorted(item.name for item in (root / JOINT_DIR).glob("p30_q4_*") if item.is_dir() and _joint_landed(root, item.name))
    stale = sorted(item.name for item in (root / JOINT_DIR).glob("p30_q4_*") if item.is_dir() and not _joint_landed(root, item.name))
    classic = [run_id for run_id in CLASSIC_RECENT if run_id in landed]
    sharpes = {run_id: _joint_median_sharpe(root, run_id) for run_id in classic}
    best = best_classic_q4_30(sharpes)
    plan = q4_plan30(trigger, classic)

    def status(name: str) -> str:
        if name not in plan:
            return "not_triggered"
        if name in landed:
            return "landed"
        return "configured" if (root / "configs/joint" / f"{name}.yaml").is_file() else "pending"

    return {
        "trigger": trigger, "landed": landed, "stale": stale, "classic": classic, "sharpes": sharpes, "best": best, "plan": plan,
        "status": {name: status(name) for name in Q4_ALL}, "exec": exec_t, "adapt": adapt_t, "film": film_t,
        "exec_best": _exec_keys_of(root, ce.p30_load_matrix(root)),
    }


def _ai_section30(root: Path, template: Mapping[str, Any], matrix: Mapping[str, Any], *, winner: Mapping[str, Any] | None, exec_best: Mapping[str, Any] | None) -> dict[str, Any]:
    """联合配置的 ``ai`` 段（口径 K30-14）：没有胜者 → 模板的 AI 腿原样（``Q_v3`` 的组级预测 + 路径 D + R0_DEF）；胜者（``Adapt_best`` / ``Film_best`` 的
    trigger 登记项）→ 格的预测源（``outputs/<融合运行名>`` 的组级预测，三份文件 SHA-256 钉进配置）+ 格的覆写键；``exec_best`` 给出时另加两个慢入快出键。
    折网格取预测源自己的 ``test_months``，折数按本场样本外起点重算（63 折月度源在近期窗是 30 折、在 5 年窗是 63 折；尾部子窗闸要求 ``test_months``
    与源相同、末折对齐）。规则段取预测源配置的 trading（不带 execution_watch，口径 K19）再覆写格的键。"""
    cfg = copy.deepcopy(dict(template))
    trading = {key: value for key, value in (cfg.get("trading") or {}).items()}
    if winner is not None:
        cell = ce.p30_find_cell(matrix, str(winner["cell"]), exec_best=exec_best)
        summary = ce.p30_load_summary(root, cell)
        source_run = str(summary.get("prediction_run") or "")
        if not source_run:
            raise SystemExit(f"{cell.id} 的汇总里没有 prediction_run（零重训格的预测源）")
        source = f"outputs/{source_run}"
        source_dir = root / source
        for rep in ("g1", "g2", "g3"):
            if not (source_dir / f"predictions_{rep}.parquet").is_file():
                raise FileNotFoundError(f"{cell.id} 的预测源 {source} 缺少 predictions_{rep}.parquet")
        source_cfg_path = root / "configs/indep_ai" / f"{source_run}.yaml"
        if not source_cfg_path.is_file():
            raise FileNotFoundError(f"预测源 {source_run} 的配置不存在：{source_cfg_path.as_posix()}")
        source_cfg = _load_yaml(root, f"configs/indep_ai/{source_run}.yaml")
        snapshot = source_dir / "config_snapshot.yaml"
        doc = yaml.safe_load(snapshot.read_text(encoding="utf-8")) if snapshot.is_file() else {"config": source_cfg}
        src = doc.get("config", source_cfg) if isinstance(doc, dict) and "config" in doc else source_cfg
        keys = ("run", "data", "universe", "folds", "window", "model")
        cfg = {key: copy.deepcopy(src[key]) for key in keys if key in src}
        for key in ("cost", "diagnostics"):
            if key in src:
                cfg[key] = copy.deepcopy(src[key])
        trading = {key: value for key, value in (src.get("trading") or {}).items() if key != "execution_watch"}
        rules = dict(summary.get("rules") or {})
        for key in ("resize_fraction", "regime_scale_mode", "regime_defillama_lag", *EXEC_KEYS):
            value = rules.get(key)
            if value is None or value == "off" or (key == "regime_defillama_lag" and int(value) == 1):
                trading.pop(key, None)
            else:
                trading[key] = value
        cfg["run"] = {**cfg["run"], "name": source_run}
        cfg["data"] = {**cfg["data"], "start": template["data"]["start"]}
        test_months = int(cfg["folds"]["test_months"])
        if test_months not in (1, 3):
            raise SystemExit(f"预测源 {source_run} 的 folds.test_months = {test_months!r} 不是登记的 1 / 3")
        cfg["folds"] = {
            **cfg["folds"], "fit_start": template["folds"]["fit_start"], "oos_start": template["folds"]["oos_start"],
            "n_folds": _months_until_dev_end(str(template["folds"]["oos_start"])) // test_months,
        }
        cfg = {
            "enabled": True, "reuse_preds": [source], "group_preds_mode": True,
            "reuse_preds_sha256": {rep: sha256_of(source_dir / f"predictions_{rep}.parquet") for rep in ("g1", "g2", "g3")}, **cfg,
        }
    if exec_best is not None:
        for key in EXEC_KEYS:
            trading[key] = float(exec_best[key])
    cfg["trading"] = trading
    return cfg


def _with_classic(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg["carry"]["account"]["spot_collateral_ratio"] = SPOT_COLLATERAL_CLASSIC
    return cfg


def config30(root: Path, name: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """一场条件运行的完整配置（内存里；常数只来自模板、三份 trigger.json 与预测源）。"""
    matrix = ce.p30_load_matrix(root)
    trigger, exec_best = state["trigger"], state.get("exec_best")
    if name in CLASSIC_RECENT:
        cfg = _with_classic(_load_yaml(root, TEMPLATES["recent"]))
        if name == Q4_EXEC:
            if not trigger["exec"] or exec_best is None:
                raise SystemExit(f"{name} 在本轮没有触发（K_EXEC30 的 24H 组没有过线格；条件场只在过线时实现与生成）")
            winner = None
        else:
            if name == Q4_COMBO:
                if sum(1 for key in ("exec", "adapt", "film") if trigger[key]) < 2:
                    raise SystemExit(f"{name} 在本轮没有触发（过线不足 2 项；条件场只在过线时实现与生成）")
                winner = combo_winner30(trigger)
                if winner is None:
                    raise SystemExit(f"{name} 触发了，但 Adapt / Film 都没有胜者（只组合 Exec 不构成合体场）")
            else:
                key = "Adapt_best" if name == Q4_ADAPT else "Film_best"
                winner = trigger.get(key)
                if winner is None:
                    raise SystemExit(f"{name} 在本轮没有触发（条件场只在相应门槛过线时实现与生成）")
            exec_best = exec_best if trigger["exec"] else None
        cfg["ai"] = _ai_section30(root, cfg["ai"], matrix, winner=winner, exec_best=exec_best)
    elif name == Q4_MK:
        if state["best"] is None:
            raise SystemExit(f"{name} 触发了，但没有已落盘的近期窗 Q_v4 胜出者")
        cfg = _with_classic(_load_yaml(root, f"configs/joint/{state['best']}.yaml"))
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
    elif name == Q4_5Y:
        if state["best"] is None:
            raise SystemExit(f"{name} 触发了，但没有已落盘的近期窗 Q_v4 胜出者")
        cfg = _with_classic(_load_yaml(root, f"configs/joint/{state['best']}.yaml"))
        cfg["cost"]["maker_fill_model"] = qp.BAR_TOUCH
        five = _load_yaml(root, TEMPLATES["five_year"])
        for section in ("data", "panel_variant"):
            cfg[section] = copy.deepcopy(five[section])
        cfg["ai"]["data"] = {**cfg["ai"]["data"], "start": five["ai"]["data"]["start"]}
        test_months = int(cfg["ai"]["folds"]["test_months"])
        cfg["ai"]["folds"] = {
            **cfg["ai"]["folds"], "fit_start": five["ai"]["folds"]["fit_start"], "oos_start": five["ai"]["folds"]["oos_start"],
            "n_folds": _months_until_dev_end(str(five["ai"]["folds"]["oos_start"])) // test_months,
        }
    else:
        raise SystemExit(f"未登记的条件场 {name}")
    cfg["run"]["name"] = name
    return cfg


def make_config30(root: Path, name: str, state: Mapping[str, Any]) -> Path:
    """为触发了、但还没有配置的条件场生成 ``configs/joint/<名>.yaml``（只生成不存在的）。"""
    path = root / "configs/joint" / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的配置：{path.as_posix()}")
    cfg = config30(root, name, state)
    trigger = state["trigger"]
    flags = "、".join(f"{key} = {trigger[key]}" for key in ("exec", "adapt", "film"))
    bests = "、".join(f"{key} = {(trigger.get(key) or {}).get('cell') if isinstance(trigger.get(key), Mapping) else trigger.get(key) or '无'}" for key in ("Exec_best", "Adapt_best", "Film_best"))
    header = (
        f"crypto_xs_quant — 阶段三十 Track 4 · 条件联合运行 · {name}\n"
        f"登记：docs/PHASE30_REGISTER.md 第 3.7 节 / 第 5 节、口径 K30-14；由 scripts/run_phase30_track4.py --make-configs 按三份 trigger.json 机械生成\n"
        f"（{flags}；{bests}；{Q4_LABELS[name]}）。全部 Classic（spot_collateral_ratio 0.0）、内部轧差、盘后全永续腿保证金警戒、保留 Q_v3 的规则杠铃开关；不做任何调参。\n"
        f"2026-06-01 起封存，一个字节都不读。\n"
        f"运行（串行、只跑一次；--no-stress）：uv run python scripts/run_phase12a_quad.py --config configs/joint/{name}.yaml --run-id {name} --no-stress\n"
    )
    path.write_text("# " + header.strip("\n").replace("\n", "\n# ") + "\n" + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------------------
# Track 4：联合运行的登记核对
# --------------------------------------------------------------------------------------
def _spec_from_config(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    window = "five_year" if name == Q4_5Y else "recent"
    trading = cfg["ai"]["trading"]
    portfolio = cfg.get("portfolio") or {}
    folds = cfg["ai"]["folds"]
    test_months, n_folds = int(folds["test_months"]), int(folds["n_folds"])
    source_n_folds = _months_until_dev_end(DEV_OOS_START) // test_months
    return {
        "window": window, "label": Q4_LABELS[name],
        "ai_sources": [str(item).replace("\\", "/").rsplit("/", 1)[-1] for item in cfg["ai"]["reuse_preds"]],
        "budget": {key: float(trading[key]) for key in c24.AI_BUDGET_KEYS}, "budget_name": "1.00x",
        "regime": str(trading.get("regime_scale_mode") or "off"), "resize": trading.get("resize_fraction"),
        "tier": (float(trading["entry_thresh"]), float(trading["exit_thresh"]), float(trading["rebalance_deadband"])),
        "netting": bool((cfg["carry"].get("account") or {}).get("internal_netting", False)),
        "maker": str(cfg["cost"].get("maker_fill_model") or qp.MAKER_IDEAL),
        "spot_collateral": float((cfg["carry"].get("account") or {}).get("spot_collateral_ratio") or 0.0),
        "barbell": {
            "cta_inverse_r_scale": bool(portfolio.get("cta_inverse_r_scale", False)),
            "oi_dvol_gate_min_pct": None if portfolio.get("oi_dvol_gate_min_pct") is None else float(portfolio["oi_dvol_gate_min_pct"]),
            "tradfi_guard": bool(portfolio.get("tradfi_guard", False)),
        },
        "exec": {key: trading.get(key) for key in EXEC_KEYS},
        "grid": {"test_months": test_months, "n_folds": n_folds, "fold_offset": source_n_folds - n_folds, "source_n_folds": source_n_folds},
        "config": copy.deepcopy(dict(cfg)),
    }


def joint_specs30(root: Path, state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """每一场已落盘的阶段三十联合运行的登记（由 :func:`config30` 机械导出：窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / 杠铃开关 / Classic / 执行键 / 折网格 / 完整配置）。"""
    return {name: _spec_from_config(config30(root, name, state), name) for name in state["landed"]}


def check_joint_run30(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场阶段三十联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口与天数、AI 源与尾部子窗闸的折网格、AI 腿的两个慢入快出键、预算档、
    轧差与 Maker 模型的披露、配置快照与登记生成的配置逐键相同、保证金警戒、规则腿杠铃开关（快照 resolved.portfolio 与汇总 regime_overlay 的
    barbell 块）、逐组逐档的指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    window_spec = WINDOWS[str(spec["window"])]
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P30 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段三十联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    if [str(unit) for unit in summary["units"]] != list(GROUPS):
        raise ValueError(f"{label} 的重复单元 {summary['units']!r} 不是 {list(GROUPS)}")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != tuple(window_spec["oos"]) or int(window["n_days"]) != int(window_spec["n_days"]):
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的 {window_spec['label']}")
    if str(window["panel_end"]) > c24.DEV_END_ISO or str(data["end"]) > c24.DEV_END_ISO:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    ai_block = summary["ai"]
    provenance = ai_block["reused_predictions_from"]
    grid = spec["grid"]
    if not ai_block.get("enabled") or ai_block.get("group_preds_mode") != q24.GROUP_MODE:
        raise ValueError(f"{label} 的 AI 腿没有按组级预测尾部子窗闸读取（group_preds_mode = {ai_block.get('group_preds_mode')!r}）")
    if (str(provenance.get("run_id")) not in spec["ai_sources"] or provenance.get("mode") != q24.GROUP_MODE or provenance.get("sha256_pinned") is not True
            or int(provenance.get("n_folds") or 0) != int(grid["n_folds"]) or int(provenance.get("fold_offset") or 0) != int(grid["fold_offset"])
            or int(provenance.get("n_folds_source") or 0) != int(grid["source_n_folds"])):
        raise ValueError(
            f"{label} 的 AI 预测源 / 子窗闸登记与登记不符：{provenance.get('run_id')!r} / {provenance.get('n_folds')!r} 折 / 偏移 {provenance.get('fold_offset')!r} / "
            f"源 {provenance.get('n_folds_source')!r} 折（登记 {grid}）"
        )
    budget = spec["budget"]
    if any(not c24._close(ai_block["budget"].get(key), value, 1e-12) for key, value in budget.items()):
        raise ValueError(f"{label} 的 AI 风险预算 {ai_block['budget']} 不是登记的 {spec['budget_name']} 档 {budget}")
    trading = ai_block["trading"]
    switches = {key: trading.get(key) for key in c22.P0_SWITCHES}
    if any(value is not True for value in switches.values()):
        raise ValueError(f"{label} 的统一 P0 执行开关 {switches} 没有全部打开")
    if trading.get("regime_scale_mode") != spec["regime"] or trading.get("resize_fraction") != spec["resize"] or trading.get("execution_watch") is not False:
        raise ValueError(f"{label} 的 Regime / D 路径 / execution_watch 与登记不符（K19：联合 AI 段不写 execution_watch）")
    exec_got = {key: trading.get(key) for key in EXEC_KEYS}
    if any(not c24._close(exec_got[key], value, 1e-12) for key, value in spec["exec"].items()):
        raise ValueError(f"{label} 的 AI 腿慢入快出键 {exec_got} 不是登记的 {spec['exec']}")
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
    want_barbell = dict(spec["barbell"])
    rp = resolved.get("portfolio") or {}
    overlay = summary.get("regime_overlay") or {}
    if not overlay:
        raise ValueError(f"{label} 登记了 Q_v3 的规则杠铃开关 {want_barbell}，但汇总没有 regime_overlay 登记块")
    barbell = overlay.get("barbell") or {}
    got = {
        "cta_inverse_r_scale": "cta_inverse_r_scale" in barbell,
        "oi_dvol_gate_min_pct": (barbell.get("oi_dvol_gate_min_pct") or {}).get("threshold") if "oi_dvol_gate_min_pct" in barbell else None,
        "tradfi_guard": "tradfi_guard" in barbell,
    }
    if got != want_barbell:
        raise ValueError(f"{label} 的汇总 regime_overlay.barbell 开关 {got} 不是登记的 {want_barbell}")
    if bool(rp.get("cta_inverse_r_scale", False)) != want_barbell["cta_inverse_r_scale"] or rp.get("oi_dvol_gate_min_pct") != want_barbell["oi_dvol_gate_min_pct"] or bool(rp.get("tradfi_guard", False)) != want_barbell["tradfi_guard"]:
        raise ValueError(f"{label} 的配置快照 resolved.portfolio {rp} 不是登记的杠铃开关 {want_barbell}")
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
            if not gaps or not max(gaps.values()) <= METRIC_TOL:
                raise ValueError(f"{name} 的登记指标与由日收益重算的相差 {max(gaps.values()):.3e}（上限 {METRIC_TOL:.0e}）")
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
    seals.append(c26.seal_record26(label, window["oos_end"], [
        (f"{label} 的 {unit} 组 {tag} 档", summary["groups"][unit]["levels"][tag]["daily"]["dates"], summary["groups"][unit]["levels"][tag]["daily"]["returns"],
         summary["groups"][unit]["levels"][tag]["metrics"]["total_return"])
        for unit in GROUPS for tag in LEVEL_TAGS
    ], window_spec["calendar"]))
    for tag in LEVEL_TAGS:
        for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown"):
            if not c24._close(summary["aggregate"]["levels"][tag][key]["median"], c24._median([summary["groups"][unit]["levels"][tag]["metrics"][key] for unit in GROUPS]), 1e-12):
                raise ValueError(f"{label} 的 {tag} 档 {key} 跨组中位数与逐组不符")
    return {
        "identity": identity, "netting_identity": None if netting is None else netting_error, "n_verified": verified,
        "netting_identity_tol": None if netting is None else {"min": min(netting_tol), "max": max(netting_tol), "registered": float(c24.NETTING_TOL)},
        "ai_source": spec["ai_sources"][0], "budget": spec["budget_name"], "regime": spec["regime"], "resize": spec["resize"], "netting": bool(spec["netting"]),
        "maker": spec["maker"], "n_days": int(window["n_days"]), "window": str(spec["window"]), "barbell": want_barbell, "exec": dict(spec["exec"]), "grid": dict(grid),
        "spot_collateral_ratio": spec["spot_collateral"], "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"),
    }



def baseline_specs30(root: Path) -> dict[str, dict[str, Any]]:
    """三份 ``Q_v3`` 基线（近期 ``p29_q3_barbell``、触价 Maker ``p29_q3_best_mk``、5 年 ``p29_q3_best_5y``）的登记：按阶段二十九的 ``joint_specs29`` 导出
    （同一个 :func:`src.joint.compare_p29.check_joint_run29` 核对）。"""
    state = c29.plan_state29(root)
    specs = c29.joint_specs29(root, state)
    missing = [name for name in (BASELINE_RECENT, BASELINE_RECENT_MK, BASELINE_5Y) if name not in specs]
    if missing:
        raise FileNotFoundError(f"缺少 Q_v3 基线的联合运行：{missing}")
    return {name: specs[name] for name in (BASELINE_RECENT, BASELINE_RECENT_MK, BASELINE_5Y)}


# --------------------------------------------------------------------------------------
# 独立 AI 线：候选清单、登记核对、触发判定的一致性
# --------------------------------------------------------------------------------------
def ai_objects30(matrix: Mapping[str, Any], *, exec_best: Mapping[str, Any] | None) -> dict[str, dict[str, str]]:
    """报告读入的全部独立 AI 线对象（登记顺序）：对照（Phase 23 / 28 已入库）、Track 0B（两场交叉融合 + 两格 + 两个对角格）、Track 1 四格、
    Track 2（三场 LightGBM / MLP / 融合 + 格；``p30_adapt_exec_reg_d`` 只在 Exec_best 存在时登记）、Track 3（MLP / 融合 + 两格）。
    ``exec_best`` = ``K_EXEC30`` 24H 过线格的执行开关（None = 没有过线）。"""
    objects: dict[str, dict[str, str]] = {}

    def add(name: str, kind: str, folder: str, track: str, label: str) -> None:
        if name in objects:
            raise ValueError(f"独立 AI 线对象重复登记：{name}")
        objects[name] = {"kind": kind, "folder": folder, "track": track, "label": label}

    add(REGIME_D_RUN, "cell", ce.P23_RUNS_DIR, "ref", "REGIME_D（Q_v3 的 AI 腿；Track 1 / 2B / 3 的对照）")
    add(MH_RUN, "cell", ce.P28_MH_RUNS_DIR, "ref", "MH 70 / 30 多周期（MH 族的对照）")
    add(LGBM_BASE, "run", AI30_RUNS_DIR, "ref", "28 维 LightGBM 21 折（Stage 2A 的对照）")
    add(MLP_BASE, "run", AI30_RUNS_DIR, "ref", "M0 多任务 MLP 21 折（Track 2B / 3 的单模对照）")
    add(BLEND_BASE, "run", AI30_RUNS_DIR, "ref", "28 维 LGBM × MLP 融合 21 折（Q_v3 AI 腿的预测源）")
    add(DIAG_A, "cell", ce.P28_MS_RUNS_DIR, "ref", "Phase 28 对角 LGBM 28 × MLP 28（+ D + R0_DEF；Track 0B 的对角）")
    add(DIAG_D, "cell", ce.P28_MS_RUNS_DIR, "ref", "Phase 28 对角 LGBM 42 × MLP 42（+ D + R0_DEF；Track 0B 的对角）")
    for cell in ce.p30_diag_cells(matrix):
        side = "28 × 42" if "lgbm28" in cell.id else "42 × 28"
        add(cell.prediction_run, "run", DIAG_BLEND_DIR, "0b", f"交叉融合 LGBM {side}（原始）")
        add(cell.id, "cell", ce.P30_RUNS_DIR["0b"], "0b", f"交叉融合 LGBM {side}（+ D + R0_DEF）")
    for cell in ce.p30_exec_cells(matrix):
        parts = [f"开仓 {_fmt(cell.open_fraction, 1)}×", f"同向加仓 {_fmt(cell.resize_fraction, 1)}×", f"同向减仓 {_fmt(cell.resize_reduce_fraction, 1)}×"]
        add(cell.id, "cell", ce.P30_RUNS_DIR["exec"], "exec", f"慢入快出（{' / '.join(part for part in parts if '—' not in part)}）")
    for mode in STAGE2A_MODES:
        add(f"p30_lgbm_{mode}", "run", AI30_RUNS_DIR, "adapt", f"Stage 2A LightGBM（{mode}）")
    add(ADAPT_MLP, "run", AI30_RUNS_DIR, "adapt", "Stage 2B 六时点成本感知 MLP（Adapt_mode）")
    add(ADAPT_BLEND, "run", AI30_RUNS_DIR, "adapt", "Stage 2B 融合（Adapt_mode LGBM × Adapt MLP）")
    for cell in ce.p30_adapt_cells(matrix, exec_best=exec_best):
        add(cell.id, "cell", ce.P30_RUNS_DIR["adapt"], "adapt", "Track 2B 融合格（+ D + R0_DEF" + (" + Exec_best 两个键）" if cell.open_fraction is not None else "）"))
    add(FILM_MLP, "run", AI30_RUNS_DIR, "film", "体制内化 FiLM × 截面上下文 MLP（单模）")
    add(FILM_BLEND, "run", AI30_RUNS_DIR, "film", "28 维 LightGBM × FiLM MLP 融合（原始）")
    for cell in ce.p30_film_cells(matrix):
        add(cell.id, "cell", ce.P30_RUNS_DIR["film"], "film", "FiLM 融合格（+ D" + (" + R0_DEF）" if cell.mode != ce.REGIME_OFF else "）"))
    return objects


def _stage2a_grid(matrix: Mapping[str, Any], mode: str) -> dict[str, Any]:
    for item in matrix["track2_debt4_adaptation"]["stage2a_lgbm_runs"]["runs"]:
        if str(item["id"]) == f"p30_lgbm_{mode}":
            return {"test_months": int(item["test_months"]), "n_folds": int(item["n_folds"]), "half_life": None if item["time_decay_half_life_days"] is None else float(item["time_decay_half_life_days"])}
    raise ValueError(f"矩阵 stage2a_lgbm_runs 里没有 {mode}")


def _adapt_mode(root: Path, matrix: Mapping[str, Any]) -> str:
    path = root / matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["record_path"]
    if not path.is_file():
        raise FileNotFoundError(f"Stage 2A 的机械选型记录不在：{path.as_posix()}")
    return str(_load_json(path)["Adapt_mode"])


def _expected_grid30(root: Path, matrix: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Phase 30 训练场 / 融合运行登记的折网格与时间衰减半衰期（None = 关闭）。"""
    quarterly = {"test_months": 3, "n_folds": 21, "half_life": None}
    if name.startswith("p30_lgbm_"):
        return _stage2a_grid(matrix, name[len("p30_lgbm_"):])
    if name in (ADAPT_MLP, ADAPT_BLEND):
        return _stage2a_grid(matrix, _adapt_mode(root, matrix))
    if name in (FILM_MLP, FILM_BLEND) or name.startswith("p30_diag_blend_"):
        return dict(quarterly)
    raise ValueError(f"没有登记折网格的运行 {name}")


def blend_decay_ok30(block: Any, inherited: Any) -> bool:
    """融合运行不训练：``summary.time_decay`` 只能是空的（缺省 / 非字典 / ``n_runs`` = 0），或逐位等于 A 侧源运行（树模型）自己的登记汇总
    （``pipeline`` 对带半衰期的 LightGBM 正文配置照常汇总复用来源的逐折登记，融合的汇总因此是继承来的，不是它训练出来的）。"""
    empty = block is None or not isinstance(block, dict) or int(block.get("n_runs") or 0) == 0
    return empty or (inherited is not None and block == inherited)


def check_ai_object30(root: Path, name: str, obj: Mapping[str, Any], matrix: Mapping[str, Any], seals: list[dict[str, Any]], *, exec_best: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """一个独立 AI 线对象（训练场 / 融合运行 / 零重训格 / 已入库对照）的登记核对（任何一项不符即报错）：阶段、窗口与折网格、集成组与成本档、
    逐档指标重算、账务恒等式、封存核验记录，另核 Phase 30 配置快照里的登记键（封存声明 / 统一 P0 基线 / strict_v2 / 运行名 / 折网格 / 时间衰减 / 模型类别）
    与格的全部覆写键（预测源 / D 路径 / 两个慢入快出键 / Regime / DefiLlama 滞后）。对照（``track == "ref"``）只核窗口 / 档 / 恒等式 / 封存。"""
    label = f"{'格' if obj['kind'] == 'cell' else '运行'} {name}"
    path = root / obj["folder"] / name / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"{label} 尚未落盘（{path.as_posix()}）")
    summary = _load_json(path)
    kind, window = obj["kind"], summary["window"]
    if obj["track"] != "ref" and summary.get("stage") != ce.P30_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P30_STAGE!r}")
    if kind == "run" and summary.get("smoke") is not False:
        raise ValueError(f"{label} 的 smoke 标记是 {summary.get('smoke')!r}，不是正式运行")
    start, end = (window["start"], window["end"]) if kind == "cell" else (window["oos_start"], window["oos_end"])
    if (c22._day(start), c22._day(end), int(window["n_days"])) != (c9.P13_DEV_START, c9.P13_DEV_END, len(c22.DEV_CALENDAR)):
        raise ValueError(f"{label} 的窗口 {start} ~ {end} / {window['n_days']} 天不是登记的 21 折开发验证窗日历（1,918 天）")
    if str(window.get("panel_end", ""))[:10] > c9.P13_DEV_END:
        raise ValueError(f"{label} 的面板右端 {window.get('panel_end')!r} 越过开发窗")
    units = list(ce._p25_units(summary))
    if units != list(GROUPS):
        raise ValueError(f"{label} 的集成组 {units} 不是 {list(GROUPS)}")
    cost = summary["cost"]
    tags = [str(tag) for tag in (cost["levels"] if kind == "cell" else cost["order"])]
    blocks = {unit: ce._p25_units(summary)[unit]["levels"] for unit in units}
    used = [tag for tag in tags if tag in blocks[units[0]]]
    if str(cost["base_tag"]) != BASE_TAG or not set(LEVEL_TAGS) <= set(used):
        raise ValueError(f"{label} 的成本档 {tags} / 基准档 {cost['base_tag']!r} 不是登记的 {list(LEVEL_TAGS)} + Maker")
    identity = max(c22._identity_error(blocks[unit][tag], f"{name} 的 {unit} / {tag} 档") for unit in units for tag in used)
    if identity > IDENTITY_TOL:
        raise ValueError(f"{label} 的账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    seals.append(c22._seal_record(label, end, [
        (f"{name} 的 {unit} 组 {tag} 档", blocks[unit][tag]["daily_dates"], blocks[unit][tag]["daily_returns"], blocks[unit][tag]["metrics"].get("total_return"))
        for unit in units for tag in used
    ]))
    verified = sum(c22.verify_tier_metrics(f"{name} 的 {unit} 组", blocks[unit], used) for unit in units)
    n_folds = int(window["n_folds"])
    if obj["track"] != "ref":
        flat = c20._flat(yaml.safe_load((root / obj["folder"] / name / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"])
        want: dict[str, Any] = {
            "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT, **{f"trading.{key}": True for key in c22.P0_SWITCHES},
        }
        if kind == "run":
            grid = _expected_grid30(root, matrix, name)
            want.update({
                "run.name": name, "model.params.boundary_version": "strict_v2", "trading.execution_watch": True, "folds.n_folds": grid["n_folds"], "folds.test_months": grid["test_months"],
            })
            if (grid["test_months"], grid["n_folds"]) not in ((3, 21), (1, 63)) or n_folds != grid["n_folds"]:
                raise ValueError(f"{label} 的折网格 {grid} 不是登记的 21 折季度 / 63 折月度，或与汇总的 {n_folds} 折不符")
            decay = flat.get("folds.time_decay_half_life_days")
            if (decay is None) != (grid["half_life"] is None) or (decay is not None and abs(float(decay) - grid["half_life"]) > 1e-12):
                raise ValueError(f"{label} 的时间衰减半衰期 {decay!r} 不是登记的 {grid['half_life']!r}")
            if summary.get("blend"):  # 融合运行不训练：summary.time_decay 只能是空的，或逐位等于 A 侧源运行（树模型）的登记汇总（继承自复用来源）
                source = next((item for item in summary["blend"]["sources"] if item.get("side") == "A"), None)
                inherited = None if source is None else _load_json(root / "reports/indep_ai" / str(source["run_id"]) / "summary.json").get("time_decay")
                if not blend_decay_ok30(summary.get("time_decay"), inherited):
                    raise ValueError(f"{label} 是融合运行，summary.time_decay {summary.get('time_decay')!r} 不是空、也不等于 A 侧源 {None if source is None else source['run_id']} 的登记 {inherited!r}")
            elif flat.get("model.kind") == "lgbm":  # 树模型：逐折权重登记汇总在 summary.time_decay（口径 K30-6）
                block = summary.get("time_decay")
                has = isinstance(block, dict) and int(block.get("n_runs") or 0) > 0
                if has != (grid["half_life"] is not None) or (has and abs(float(block["half_life_days"]) - grid["half_life"]) > 1e-12):
                    raise ValueError(f"{label} 汇总的 time_decay 登记 {block!r} 与折网格的半衰期 {grid['half_life']!r} 不符")
            else:  # 成本感知 MLP：逐折登记在 cost_aware.time_decay（口径 K30-7）
                blocks = [(row.get("cost_aware") or {}).get("time_decay") for unit in summary["runs"].values() for member in runs_all(unit["training"] or {}) for row in member]
                has = bool(blocks) and all(block is not None for block in blocks)
                if has != (grid["half_life"] is not None) or (has and any(abs(float(block["half_life_days"]) - grid["half_life"]) > 1e-12 for block in blocks)):
                    raise ValueError(f"{label} 逐折 cost_aware.time_decay 登记（{len(blocks)} 折，{sum(block is not None for block in blocks)} 折有）与折网格的半衰期 {grid['half_life']!r} 不符")
        else:
            cell = ce.p30_find_cell(matrix, name, exec_best=exec_best)
            rules = summary.get("rules") or {}
            source_config = _load_yaml(root, cell.config)
            want.update({"run.name": str(source_config["run"]["name"]), "trading.execution_watch": True, "folds.n_folds": n_folds})
            regime_off = cell.mode in (None, "off")  # 不叠加 Regime 的格：引擎里两个 regime 键都是 None（开关关闭时的登记值）
            for key, expected in (("resize_fraction", cell.resize_fraction), ("open_fraction", cell.open_fraction), ("resize_reduce_fraction", cell.resize_reduce_fraction),
                                  ("regime_scale_mode", None if regime_off else cell.mode), ("regime_defillama_lag", None if regime_off else int(cell.defillama_lag))):
                if rules.get(key) != expected:
                    raise ValueError(f"{label} 的规则键 {key} = {rules.get(key)!r} 不是登记的 {expected!r}")
            if summary.get("prediction_run") != cell.prediction_run or summary.get("kind") != "cell" or summary.get("signal_mode") != "cs_demean":
                raise ValueError(f"{label} 的类别 / 信号模式 / 预测源 {summary.get('prediction_run')!r} 与登记不符")
            if (summary.get("path") == "D") != (cell.resize_fraction is not None):
                raise ValueError(f"{label} 的路径 {summary.get('path')!r} 与登记的 resize_fraction = {cell.resize_fraction!r} 不符")
            switches = summary.get("switches") or {}
            if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != "cs_demean" or switches.get("weight_state_mode") != "mtm":
                raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是登记的）：{switches}")
            source = ce.p30_load_run(root, cell.prediction_run) if (root / AI30_RUNS_DIR / cell.prediction_run / "summary.json").is_file() else None
            if source is not None and int(source["window"]["n_folds"]) != n_folds:
                raise ValueError(f"{label} 的折数 {n_folds} 与预测源 {cell.prediction_run} 的 {source['window']['n_folds']} 折不符")
        wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
        if wrong:
            raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    return {"identity": identity, "n_verified": verified, "kind": kind, "folder": obj["folder"], "track": obj["track"], "n_folds": n_folds, "elapsed_sec": summary.get("elapsed_sec")}


def trigger_consistency30(landed: Mapping[str, Any] | None, recomputed: Mapping[str, Any]) -> dict[str, Any]:
    """落盘的 ``trigger.json`` 与按落盘汇总重算的门禁判定逐项比对（阈值、过线数、三个触发标志与胜出者、逐候选判据与读数、T3 参照状态、FiLM 的单模判据）。"""
    checks: dict[str, bool] = {}
    diffs: list[str] = []
    if not isinstance(landed, Mapping):
        return {"consistent": False, "checks": {"landed": False}, "diff": ["trigger.json 不存在或不是映射"]}
    checks["thresholds"] = landed.get("thresholds") == recomputed.get("thresholds")
    checks["counts"] = landed.get("n_passed") == recomputed["n_passed"] and landed.get("n_candidates") == recomputed["n_candidates"]
    for flag in ("K_EXEC30_24h_passed", "K_ADAPT30_passed", "K_FILM30_passed"):
        if flag in recomputed:
            checks[flag] = bool(landed.get(flag)) == bool(recomputed[flag])
    for best in ("Exec_best", "Adapt_best", "Film_best"):
        if best in recomputed:
            checks[best] = landed.get(best) == recomputed[best]
    landed_c, recomputed_c = landed.get("candidates") or {}, recomputed["candidates"]
    checks["candidates"] = set(landed_c) == set(recomputed_c)
    for name, item in recomputed_c.items():
        other = landed_c.get(name) or {}
        if other.get("checks") != item["checks"] or other.get("passed") != item["passed"]:
            diffs.append(f"{name} 的判据")
        for key, value in item.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None:
                if other.get(key) is None or abs(float(other[key]) - float(value)) > 1e-12:
                    diffs.append(f"{name}.{key}")
            elif key in ("abs_corr_vs_t3",) and (other.get(key) is None) != (value is None):
                diffs.append(f"{name}.{key}")
    if "single" in recomputed:
        single_l = landed.get("single") or {}
        checks["single"] = single_l.get("checks") == recomputed["single"]["checks"] and single_l.get("passed") == recomputed["single"]["passed"]
    if recomputed.get("t3_reference") is not None:
        ref_l, ref_r = landed.get("t3_reference") or {}, recomputed["t3_reference"]
        checks["t3_reference"] = (ref_l.get("status"), ref_l.get("evidence")) == (ref_r.get("status"), ref_r.get("evidence"))
    checks["readings"] = not diffs
    return {"consistent": all(checks.values()), "checks": checks, "diff": diffs}


def _rank_ic(root: Path, name: str, obj: Mapping[str, Any], summary: Mapping[str, Any], objects: Mapping[str, Mapping[str, Any]] | None = None) -> float | None:
    """RankIC（3 集成组中位，口径 K30-15 / D03）：训练场 / 融合运行读自己的汇总；零重训格读预测源的汇总（同一份预测：先按对象登记找，再按
    reports/indep_ai/<预测源>/ 找）；对照没有登记时 ``None``。"""
    if obj["kind"] == "run":
        value = ((summary.get("aggregate") or {}).get("diagnostics", {}) or {}).get("mean_rank_ic", {}).get("median")
        return None if value is None else float(value)
    source = str(summary.get("prediction_run") or "")
    if not source:
        return None
    candidates = [root / objects[source]["folder"] / source / "summary.json"] if objects and source in objects else []
    candidates.append(root / AI30_RUNS_DIR / source / "summary.json")
    for path in candidates:
        if path.is_file():
            value = (((_load_json(path).get("aggregate") or {}).get("diagnostics", {}) or {}).get("mean_rank_ic") or {}).get("median")
            return None if value is None else float(value)
    return None


def ai_inputs30(root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """独立 AI 线：三个门禁的重算与落盘判定的逐项核对、全部对象的登记核对、各档视图（口径 K30-1 / K30-2 的读数 + RankIC + 两个相关）与逐组日收益。"""
    exec_best = _exec_keys_of(root, matrix)
    triggers = {
        "exec": ce.p30_exec_trigger(root, matrix), "adapt": ce.p30_adapt_trigger(root, matrix, t3_daily, t3_evidence),
        "film": ce.p30_film_trigger(root, matrix, t3_daily, t3_evidence),
    }
    landed = {track: _load_json(root / ce.P30_OUT_DIR[track] / ce.P30_TRIGGER_FILE) for track in AI30_TRACKS}
    consistency = {track: trigger_consistency30(landed[track], triggers[track]) for track in AI30_TRACKS}
    if not all(item["consistent"] for item in consistency.values()):
        bad = {track: item["diff"] or [key for key, ok in item["checks"].items() if not ok] for track, item in consistency.items() if not item["consistent"]}
        raise ValueError(f"AI 线门禁的落盘触发判定与按落盘汇总重算的不一致：{bad}")
    conditional = ce.P30_RUNS_DIR["adapt"] + "/p30_adapt_exec_reg_d"
    if (root / conditional / "summary.json").is_file() != (exec_best is not None):
        raise ValueError(f"条件格 p30_adapt_exec_reg_d 的落盘状态与 K_EXEC30 的 24H 组判定不符（Exec_best {'存在' if exec_best else '不存在'}）")
    objects = ai_objects30(matrix, exec_best=exec_best)
    checks = {name: check_ai_object30(root, name, obj, matrix, seals, exec_best=exec_best) for name, obj in objects.items()}
    summaries = {name: _load_json(root / obj["folder"] / name / "summary.json") for name, obj in objects.items()}
    windows = matrix["physical_diagnostics"]["reversal_windows"]
    facts: dict[str, dict[str, Any]] = {}
    for name, summary in summaries.items():
        corr, overlap = ce.p28_abs_corr_vs_t3(summary, BASE_TAG, t3_daily)
        facts[name] = {
            **ce.p30_candidate_facts(summary, windows), "rank_ic": _rank_ic(root, name, objects[name], summary, objects), "abs_corr_vs_t3": corr, "t3_overlap_days": overlap,
            "abs_corr_vs_regime_d": None if name == REGIME_D_RUN else ce.p25_abs_corr_vs_regime_d(root, summary, BASE_TAG),
        }
    daily = {tag: {name: {"groups": list(GROUPS), "daily": ce.p25_daily(summary, tag)} for name, summary in summaries.items()} for tag in JOINT_TAGS}
    return {"triggers": triggers, "landed": landed, "consistency": consistency, "exec_best": exec_best, "order": list(objects), "objects": objects, "checks": checks,
            "summaries": summaries, "facts": facts, "daily": daily, "t3_reference": triggers["adapt"]["t3_reference"]}


def diag22_weights30() -> dict[str, dict[str, float]]:
    """Track 0B 的 2×2 归因对照（口径：格 = 融合 + D + R0_DEF）：A = 28×28、B = 28×42、C = 42×28、D = 42×42。主效应 = 两个简单效应的平均
    （LGBM 侧：mean(C − A, D − B)；MLP 侧：mean(B − A, D − C)）；交互项 = (D − C) − (B − A)；另报两个交叉格各自对对角 28×28。"""
    return {
        "LGBM 侧 42 维对 28 维（主效应）": {DIAG_A: -0.5, DIAG_B: -0.5, DIAG_C: 0.5, DIAG_D: 0.5},
        "MLP 侧 42 维对 28 维（主效应）": {DIAG_A: -0.5, DIAG_C: -0.5, DIAG_B: 0.5, DIAG_D: 0.5},
        "交互项 (42×42 − 42×28) − (28×42 − 28×28)": {DIAG_A: 1.0, DIAG_B: -1.0, DIAG_C: -1.0, DIAG_D: 1.0},
        "交叉 LGBM 28 × MLP 42 − 对角 28 × 28": {DIAG_A: -1.0, DIAG_B: 1.0},
        "交叉 LGBM 42 × MLP 28 − 对角 28 × 28": {DIAG_A: -1.0, DIAG_C: 1.0},
    }


def ai_contrasts30(matrix: Mapping[str, Any], *, exec_best: Mapping[str, Any] | None) -> dict[str, dict[str, float]]:
    """独立 AI 线的登记对照（登记顺序；Track 0B 的 2×2 → Track 1 各格对各自对照 → Track 2 三场 LightGBM / MLP / 融合对各自 21 折对照与格对 REGIME_D →
    Track 3 单模 / 融合对各自对照与两格对 REGIME_D）。系数作用在各集成组基准档日收益上。"""
    contrasts = diag22_weights30()
    for cell in ce.p30_exec_cells(matrix):
        contrasts[f"{cell.id} − {cell.anchor}"] = {cell.id: 1.0, str(cell.anchor): -1.0}
    for mode in STAGE2A_MODES:
        contrasts[f"p30_lgbm_{mode} − {LGBM_BASE}"] = {f"p30_lgbm_{mode}": 1.0, LGBM_BASE: -1.0}
    contrasts[f"{ADAPT_MLP} − {MLP_BASE}"] = {ADAPT_MLP: 1.0, MLP_BASE: -1.0}
    contrasts[f"{ADAPT_BLEND} − {BLEND_BASE}"] = {ADAPT_BLEND: 1.0, BLEND_BASE: -1.0}
    for cell in ce.p30_adapt_cells(matrix, exec_best=exec_best):
        contrasts[f"{cell.id} − {REGIME_D_RUN}"] = {cell.id: 1.0, REGIME_D_RUN: -1.0}
    contrasts[f"{FILM_MLP} − {MLP_BASE}"] = {FILM_MLP: 1.0, MLP_BASE: -1.0}
    contrasts[f"{FILM_BLEND} − {BLEND_BASE}"] = {FILM_BLEND: 1.0, BLEND_BASE: -1.0}
    for cell in ce.p30_film_cells(matrix):
        contrasts[f"{cell.id} − {REGIME_D_RUN}"] = {cell.id: 1.0, REGIME_D_RUN: -1.0}
    return contrasts


def film_facts30(summary: Mapping[str, Any]) -> dict[str, Any]:
    """FiLM 内部表征的分化（规格书第 6 节第 4 项；口径 K30-12）：``abs(tanh(cs_alpha))`` 的分布与按原始市场上下文分组的 ``gamma`` / ``beta``
    （截面均值与时序标准差，全体折的中位），另给两组对照的均值差（高波动突变 − 低波动、广度 > 0.7 − < 0.3）。"""
    block = summary.get("film_ctx") or {}
    groups = dict(block.get("test", {}).get("groups", {}) or {})
    if not groups:
        raise ValueError(f"{summary.get('run_id')} 的汇总没有 film_ctx 的分组诊断")

    def contrast(left: str, right: str, key: str) -> float | None:
        a, b = groups.get(left, {}).get(key), groups.get(right, {}).get(key)
        return None if a is None or b is None else float(a) - float(b)

    return {
        "n_runs": int(block.get("n_runs") or 0), "n_params_added": block.get("n_params_added"), "ctx_names": list(block.get("ctx_names") or []),
        "cs_alpha_abs_mean": dict(block.get("cs_alpha_abs_mean") or {}), "cs_alpha_abs_max": dict(block.get("cs_alpha_abs_max") or {}),
        "groups": groups, "n_sections": int((block.get("test") or {}).get("n_sections") or 0),
        "contrast": {
            "vol_high_minus_low": {key: contrast("vol_ratio_ge_1", "vol_ratio_lt_1", key) for key in ("gamma_mean", "beta_mean", "gamma_time_std", "beta_time_std")},
            "breadth_high_minus_low": {key: contrast("breadth_gt_0_7", "breadth_lt_0_3", key) for key in ("gamma_mean", "beta_mean", "gamma_time_std", "beta_time_std")},
        },
        "note": block.get("note"),
    }


# --------------------------------------------------------------------------------------
# 五大反转窗口 / 跨家族相关 / 五条晋级门禁 / 容量审计对象
# --------------------------------------------------------------------------------------
def window_facts30(dates: Sequence[str], returns: np.ndarray, windows: Mapping[str, Sequence[str]]) -> dict[str, dict[str, Any]]:
    """口径 K30-2：每个窗口（两端含）的累计净收益 ``Π(1 + r) − 1`` 与窗口内最大回撤深度（窗口内净值 / 窗口内运行最高 − 1 的最小值）。
    联合层的近期窗（2023-12 起）覆盖不了前两个窗口：没有一天落在窗口里时记 ``n_days = 0``、两个读数为 ``None``（不填零、不报错）。"""
    days = np.asarray([str(day)[:10] for day in dates])
    values = np.asarray(returns, dtype=np.float64)
    out: dict[str, dict[str, Any]] = {}
    for label, (start, end) in windows.items():
        picked = values[(days >= str(start)) & (days <= str(end))]
        if picked.size == 0:
            out[label] = {"total_return": None, "max_drawdown": None, "n_days": 0}
            continue
        nav = np.cumprod(1.0 + picked)
        out[label] = {"total_return": float(nav[-1] - 1.0), "max_drawdown": float((nav / np.maximum.accumulate(nav) - 1.0).min()), "n_days": int(picked.size)}
    return out


def reversal30(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]], windows: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """一条账本组（各集成组的 (日期, 日收益)）的五大反转窗口读数：每窗累计净收益的跨组中位数与逐组（另带窗口内最大回撤深度）、五窗算术和。
    任一组覆盖不了全部五个窗口（近期窗账本）时「五窗之和」记 ``None``，另报覆盖的窗口数。"""
    per_unit = {unit: window_facts30(dates, np.asarray(values, dtype=np.float64), windows) for unit, (dates, values) in daily.items()}
    complete = {unit: all(block[label]["n_days"] > 0 for label in windows) for unit, block in per_unit.items()}
    sums = {unit: (sum(float(block[label]["total_return"]) for label in windows) if complete[unit] else None) for unit, block in per_unit.items()}
    covered = [unit for unit, ok in complete.items() if ok]

    def med(label: str, key: str = "total_return") -> float | None:
        values = [per_unit[unit][label][key] for unit in daily if per_unit[unit][label][key] is not None]
        return float(np.median(values)) if values else None

    return {
        "windows": {
            label: {
                "start": str(pair[0]), "end": str(pair[1]), "n_days": {unit: per_unit[unit][label]["n_days"] for unit in per_unit}, "median": med(label),
                "groups": {unit: {"total_return": per_unit[unit][label]["total_return"], "max_drawdown": per_unit[unit][label]["max_drawdown"]} for unit in per_unit},
            } for label, pair in windows.items()
        },
        "sum": {"median": float(np.median([sums[unit] for unit in covered])) if covered else None, "groups": sums, "n_complete_groups": len(covered)},
    }


def _mean_series(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]]) -> tuple[np.ndarray, np.ndarray]:
    dates = np.asarray([str(day)[:10] for day in next(iter(daily.values()))[0]])
    values = np.mean([np.asarray(returns, dtype=np.float64) for _, returns in daily.values()], axis=0)
    return dates, values


def daily_corr30(left: Mapping[str, Any], right: Mapping[str, Any]) -> float | None:
    """两条账本（各集成组日收益先逐日平均；或 ``{"daily": (日期, 日收益)}`` 的单条序列）在共同日期上的 Pearson 相关；共同日期不足 60 天记 ``None``。"""
    def series(item: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(item.get("daily"), tuple):
            return np.asarray([str(day)[:10] for day in item["daily"][0]]), np.asarray(item["daily"][1], dtype=np.float64)
        return _mean_series(item["daily"])

    (days_a, values_a), (days_b, values_b) = series(left), series(right)
    common, index_a, index_b = np.intersect1d(days_a, days_b, return_indices=True)
    if common.size < 60:
        return None
    return float(np.corrcoef(values_a[index_a], values_b[index_b])[0, 1])


def q_v4_promotion30(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], five_year: Mapping[str, Mapping[str, Any]], reversal: Mapping[str, Mapping[str, Any]], candidates: Sequence[str], *,
    best_q4: str | None, limits: Mapping[str, Any], gate_1: str, sealed: bool, maker_run: Mapping[str, str], five_run: Mapping[str, str], accounts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """``Q_v4`` 的五条晋级门禁（登记第 3.7 节，纯函数；矩阵 ``promotion_gates_Q_v4``）。近期指标取基准档 ``0.08%`` 跨组中位数；卡玛 = 年化收益 ÷ |日线最大回撤|；
    ⑤ 的最低保证金率与降杠杆触发取中位集成组（净夏普居中的那一组）的账块 ``accounts[运行]``（``summary["account"]``，不是跨组中位数，口径 K27-13）；
    ③ 的触价 Maker 档与 ④ 的 5 年窗只对有对应衍生场的候选判定（``maker_run`` / ``five_run``：候选 → 衍生场），其余记「不可判定」、不记通过。
    ④ 另要求五大反转窗口合计（5 年窗基准档、跨组中位，口径 K30-2）严格优于 ``Q_v3`` 的 5 年场。"""
    def margin_block(run_id: str) -> tuple[float | None, float | None]:
        block = accounts[run_id]
        return block.get("min_margin_ratio"), block.get("deleverage_n_triggers")

    base = by_tag[BASE_TAG][BASELINE_RECENT]
    base_drawdown = abs(float(base["max_drawdown"]))
    base_calmar = float(base["ann_return"]) / base_drawdown
    baseline_five = five_year[BASELINE_5Y]["segments"][BASE_TAG]
    baseline_reversal = float(reversal[BASELINE_5Y]["sum"]["median"])
    out: dict[str, Any] = {"thresholds": {**dict(limits), "baseline_reversal_sum_5y": baseline_reversal}, "gate_1": gate_1, "sealed": sealed, "best_q4": best_q4, "candidates": {}, "passed_all": []}
    for run_id in candidates:
        view, stress = by_tag[BASE_TAG][run_id], by_tag[STRESS_TAG][run_id]
        margin, triggers = margin_block(run_id)
        drawdown = abs(float(view["max_drawdown"])) if view["max_drawdown"] is not None else None
        calmar = None if view["ann_return"] is None or not drawdown else float(view["ann_return"]) / drawdown
        maker = by_tag[MAKER_TAG].get(maker_run[run_id]) if run_id in maker_run else None
        five = five_year.get(five_run[run_id]) if run_id in five_run else None
        reversal_sum = None if five is None else float(reversal[five_run[run_id]]["sum"]["median"])
        checks: dict[str, Any] = {
            "a": {"sharpe": view["sharpe"], "ann_return": view["ann_return"],
                  "passed": view["sharpe"] is not None and float(view["sharpe"]) > float(limits["gate1_recent_sharpe_gt"])
                  and view["ann_return"] is not None and float(view["ann_return"]) >= float(limits["gate1_recent_ann_ret_ge"])},
            "b": {"max_drawdown": view["max_drawdown"], "calmar": calmar, "baseline_calmar": base_calmar, "calmar_gain": None if calmar is None else calmar - base_calmar,
                  "passed": drawdown is not None and (drawdown < abs(float(limits["gate2_recent_mdd_better_than"])) or (
                      calmar is not None and calmar - base_calmar >= float(limits["gate2_alt_calmar_gain_ge"]) and drawdown <= abs(float(limits["gate2_alt_mdd_max"]))))},
            "c": {"sharpe_015": stress["sharpe"], "touch_maker_sharpe": None if maker is None else maker["sharpe"], "maker_run": maker_run.get(run_id),
                  "passed": stress["sharpe"] is not None and float(stress["sharpe"]) >= float(limits["gate3_recent_stress15_ge"])
                  and maker is not None and maker["sharpe"] is not None and float(maker["sharpe"]) >= float(limits["gate3_touch_maker_ge"]),
                  "determinable": maker is not None},
            "d": {"passed": five is not None and five["segments"][BASE_TAG]["full_5y"]["sharpe"] >= float(limits["gate4_5y_sharpe_ge"])
                  and five["segments"][BASE_TAG]["early_era"]["sharpe"] >= float(limits["gate4_early_min"])
                  and bool(limits["gate4_reversal_sum_better_than_qv3"] is False or (reversal_sum is not None and reversal_sum > baseline_reversal)),
                  "determinable": five is not None, "five_run": five_run.get(run_id),
                  **({} if five is None else {
                      "full_5y_sharpe": five["segments"][BASE_TAG]["full_5y"]["sharpe"], "baseline_full_5y_sharpe": baseline_five["full_5y"]["sharpe"],
                      "early_sharpe": five["segments"][BASE_TAG]["early_era"]["sharpe"], "baseline_early_sharpe": baseline_five["early_era"]["sharpe"],
                      "reversal_sum": reversal_sum, "baseline_reversal_sum": baseline_reversal})},
            "e": {"min_margin_ratio": margin, "n_deleverage_triggers": triggers, "gate_1": gate_1, "sealed": sealed,
                  "passed": margin is not None and float(margin) >= float(limits["gate5_min_margin_ge"]) and triggers is not None
                  and float(triggers) <= float(limits["gate5_max_deleverage"]) and (limits["gate5_gate1_v4_passed"] is False or gate_1 == "passed")
                  and (limits["gate5_seal_zero_leak"] is False or sealed)},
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


def capacity_object30(recent_sharpes: Mapping[str, float | None]) -> dict[str, Any]:
    """审计对象（口径 K30-18）：近期窗 ``0.08%`` 档跨组中位净夏普最高的 Q_v4 运行（不问是否五条全过），没有触发的运行则回落 ``p29_q3_barbell``。"""
    best = best_classic_q4_30(recent_sharpes)
    if best is not None:
        return {"run_id": best, "basis": "近期窗 0.08% 档跨组中位净夏普最高的 Q_v4 运行（口径 K30-18，不问五条门禁是否全过）", "passed_all": []}
    return {"run_id": BASELINE_RECENT, "basis": f"没有触发的近期窗 Q_v4：按登记回落到 Q_v3 旗舰 `{BASELINE_RECENT}`", "passed_all": []}


# --------------------------------------------------------------------------------------
# 横向对比：读入与核对 → 首页四问（``comparison.md`` / ``comparison.json``）
# --------------------------------------------------------------------------------------
def build_p30_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None, seals: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """只读生成阶段三十横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    三份 trigger.json 落盘的与重算逐项比对；条件触发的联合运行未触发却落了盘、达触发却没有跑齐，都拒绝。``scan``（DSR 试验池扫描）与 ``seals``
    缺省从本机读取 / 新建，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix = ce.p30_load_matrix(root)
    matrix_boot = matrix["physical_diagnostics"]["bootstrap"]
    if boot is None and (
        (int(matrix_boot["block_days"]), int(matrix_boot["n_resamples"]), int(matrix_boot["seed"])) != (settings["block_days"], settings["n_boot"], settings["seed"])
        or abs(float(matrix_boot["ci_level"]) - settings["confidence"]) > 1e-12
    ):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")
    windows = {str(key): [str(value) for value in pair] for key, pair in matrix["physical_diagnostics"]["reversal_windows"].items()}
    seals_list: list[dict[str, Any]] = list(seals or [])
    cache: dict[Any, Any] = {}

    t3, t3_evidence = c23.rule_reference(root)
    t3_daily = None if t3 is None else (t3["dates"], t3["returns"])
    ai = ai_inputs30(root, matrix, t3_daily, t3_evidence, seals_list)
    facts, summaries = ai["facts"], ai["summaries"]
    stage2a_path = root / matrix["track2_debt4_adaptation"]["stage2b_selection_rule"]["record_path"]
    if not stage2a_path.is_file():
        raise FileNotFoundError(f"Stage 2A 的机械选型记录不在：{stage2a_path.as_posix()}")
    stage2a = _load_json(stage2a_path)

    # Track 4：条件触发（未触发却落盘、达触发未跑齐都拒绝）
    state = plan_state30(root)
    landed, plan = state["landed"], state["plan"]
    if sorted(set(landed) - set(plan)) or sorted(set(plan) - set(landed)):
        raise FileNotFoundError(f"Q_v4 联合运行的落盘与触发判定不符：已落盘 {landed}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）")
    specs = joint_specs30(root, state)
    baseline_specs = baseline_specs30(root)
    all_runs = [*baseline_specs, *specs]
    summaries_joint = {run_id: _load_json(root / JOINT_DIR / run_id / "summary.json") for run_id in all_runs}
    joint_checks = {run_id: c29.check_joint_run29(root, run_id, baseline_specs[run_id], summaries_joint[run_id], seals_list) for run_id in baseline_specs}
    joint_checks.update({run_id: check_joint_run30(root, run_id, specs[run_id], summaries_joint[run_id], seals_list) for run_id in specs})
    for block in joint_checks.values():
        if block.get("netting_identity") is not None and block.get("netting_identity_tol") is None:
            block["netting_identity_tol"] = {"min": float(c24.NETTING_TOL), "max": float(c24.NETTING_TOL), "registered": float(c24.NETTING_TOL)}
    by_tag = {tag: {run_id: c24.joint_view(summaries_joint[run_id], tag) for run_id in all_runs} for tag in JOINT_TAGS}
    accounts = {run_id: {key: summaries_joint[run_id]["account"].get(key) for key in c27.ACCOUNT_KEYS} for run_id in all_runs}
    pillars_mid = {run_id: {key: summaries_joint[run_id]["pillars"].get(key) for key in c24.PILLAR_KEYS} for run_id in all_runs}
    best_q4 = state["best"]
    if best_q4 is not None and Q4_MK in specs:
        identical = c24.taker_tiers_identical(summaries_joint[Q4_MK], summaries_joint[best_q4])
        if not identical["equal"]:
            raise ValueError(f"{Q4_MK} 的四个 Taker 档与 {best_q4} 不逐位相同（触价模型只在 Maker 档生效）")
    else:
        identical = None
    five_runs = [run_id for run_id in (BASELINE_5Y, Q4_5Y) if run_id in summaries_joint]
    five_year: dict[str, dict[str, Any]] = {}
    reversal: dict[str, dict[str, Any]] = {}
    for run_id in five_runs:
        segments = {tag: c26.run_segments(by_tag[tag][run_id]["daily"], SEGMENTS) for tag in JOINT_TAGS}
        five_year[run_id] = {"segments": segments, "slices": {name: c26.run_segments(by_tag[BASE_TAG][run_id]["daily"], [(name, start, end, 0)])[name] for name, start, end in c9.P13_CRASHES}}
        reversal[run_id] = reversal30(by_tag[BASE_TAG][run_id]["daily"], windows)
        if int(c24._median([segments[BASE_TAG]["early_era"]["groups"][unit]["n_days"] for unit in GROUPS])) != int(SEGMENTS[0][3]) or int(segments[BASE_TAG]["recent_era"]["n_days"]) != int(SEGMENTS[1][3]):
            raise ValueError(f"{run_id} 的早期 / 近期段天数不是登记的 {SEGMENTS[0][3]} / {SEGMENTS[1][3]} 天")
    reversal[BASELINE_RECENT] = reversal30(by_tag[BASE_TAG][BASELINE_RECENT]["daily"], windows)
    for run_id in state["classic"]:
        reversal[run_id] = reversal30(by_tag[BASE_TAG][run_id]["daily"], windows)

    # 独立 AI 线的登记对照（全部附配对 Bootstrap）
    contrasts = ai_contrasts30(matrix, exec_best=ai["exec_best"])
    ai_boot = {name: c26._contrast_entry(ai["daily"], weights, settings, JOINT_TAGS, cache, "ai30") for name, weights in contrasts.items()}
    # 跨家族相关矩阵（规格书第 6 节第 4 项）：新模型 × 四个参照（3 组均值日收益的 Pearson 相关，共同日期）
    family_rows = [name for name in (FILM_MLP, FILM_BLEND, ADAPT_MLP, ADAPT_BLEND, *(f"p30_lgbm_{mode}" for mode in STAGE2A_MODES))]
    family_cols = (LGBM_BASE, MLP_BASE, REGIME_D_RUN, "T3")
    family_objects = {**ai["daily"][BASE_TAG], "T3": {"daily": t3_daily} if t3_daily is not None else {}}
    correlation = {name: {col: daily_corr30(family_objects[name], family_objects[col]) for col in family_cols} for name in family_rows}
    film = film_facts30(summaries[FILM_MLP])

    # Track 4 的登记对照：近期窗 Q_v4 − Q_v3（基线 p29_q3_barbell）、触价 Maker 档、5 年窗三段
    recent_candidates = list(state["classic"])
    joint_contrasts: dict[str, dict[str, float]] = {f"{run_id} − {BASELINE_RECENT}（Q_v4 − Q_v3）": {run_id: 1.0, BASELINE_RECENT: -1.0} for run_id in recent_candidates}
    joint_boot = {name: c26._contrast_entry(by_tag, weights, settings, JOINT_TAGS, cache, "recent") for name, weights in joint_contrasts.items()}
    if best_q4 is not None and Q4_MK in specs:
        joint_contrasts[f"{Q4_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = {Q4_MK: 1.0, BASELINE_RECENT_MK: -1.0}
        joint_boot[f"{Q4_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = c26._contrast_entry(by_tag, {Q4_MK: 1.0, BASELINE_RECENT_MK: -1.0}, settings, (MAKER_TAG,), cache, "recent_mk")
    early_end = SEGMENTS[0][2]
    spans: dict[str, dict[str, dict[str, Any]]] = {
        "full_5y": {tag: {run_id: by_tag[tag][run_id] for run_id in five_runs} for tag in JOINT_TAGS},
        "early_era": {tag: {run_id: c26.joint_views26(summaries_joint[run_id], tag, end=early_end) for run_id in five_runs} for tag in JOINT_TAGS},
        "recent_era": {tag: {run_id: c26.joint_views26(summaries_joint[run_id], tag, start=RECENT) for run_id in five_runs} for tag in JOINT_TAGS},
    }
    five_contrasts: dict[str, dict[str, float]] = {f"{Q4_5Y} − {BASELINE_5Y}": {Q4_5Y: 1.0, BASELINE_5Y: -1.0}} if Q4_5Y in summaries_joint else {}
    bootstrap_five = {name: {span: c26._contrast_entry(spans[span], weights, settings, JOINT_TAGS, cache, span) for span in ("full_5y", "early_era", "recent_era")} for name, weights in five_contrasts.items()}

    # 封存核验：全部独立 AI 线对象 + 3 个 Q_v3 基线 + 触发了的联合运行
    expected_seals = len(ai["checks"]) + len(baseline_specs) + len(specs)
    seal = c22.seal_verdict(seals_list, expected_seals)
    baseline_view = by_tag[BASE_TAG][BASELINE_RECENT]
    five_baseline = five_year[BASELINE_5Y]["segments"][BASE_TAG]
    got_book = {
        "recent_sharpe_008": baseline_view["sharpe"], "recent_ann_return": baseline_view["ann_return"], "recent_mdd": abs(float(baseline_view["max_drawdown"])),
        "recent_sharpe_015": by_tag[STRESS_TAG][BASELINE_RECENT]["sharpe"], "recent_touch_maker_sharpe": by_tag[MAKER_TAG][BASELINE_RECENT_MK]["sharpe"],
        "five_year_sharpe_008": five_baseline["full_5y"]["sharpe"], "five_year_early_sharpe": five_baseline["early_era"]["sharpe"],
    }
    book_check = c26.book_check26(got_book, BASELINE_BOOK)
    limits = dict(matrix["track4_joint_qv4"]["promotion_gates_Q_v4"])
    if [item["id"] for item in matrix["track4_joint_qv4"]["conditional_runs"]] != list(Q4_ALL) or matrix["track4_joint_qv4"]["capacity_fallback"] != BASELINE_RECENT:
        raise ValueError("矩阵 track4_joint_qv4 的条件运行登记与 compare_p30 的 Q4_ALL / 容量回落不一致")
    maker_run = {best_q4: Q4_MK} if best_q4 is not None and Q4_MK in specs else {}
    five_run = {best_q4: Q4_5Y} if best_q4 is not None and Q4_5Y in specs else {}
    promotion = q_v4_promotion30(
        by_tag, five_year, reversal, recent_candidates, best_q4=best_q4, limits=limits, gate_1=gate_1, sealed=seal["sealed"], maker_run=maker_run, five_run=five_run, accounts=accounts,
    )
    object_ = capacity_object30(state["sharpes"])
    capacity = c26.capacity_audit(root, str(object_["run_id"]))
    capacity["stage"] = STAGE
    capacity["basis"] = object_["basis"]
    capacity["passed_all"] = object_["passed_all"]

    # 第七项观察：最新 DSR 试验池（只计本阶段及更早入库的运行）
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    scanned = {run["run_id"] for run in scan_data["included"]}
    gate7_names = (LGBM_BASE, MLP_BASE, BLEND_BASE, ADAPT_MLP, ADAPT_BLEND, FILM_MLP, FILM_BLEND, *(f"p30_lgbm_{mode}" for mode in STAGE2A_MODES))  # 三份 21 折对照 + 本阶段七场训练 / 融合运行（零重训格在子目录、不进试验池）
    gate7_codes = {name: name for name in gate7_names if name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}

    def view_of(run_id: str, tag: str) -> dict[str, Any]:
        return {key: value for key, value in by_tag[tag][run_id].items() if key != "daily"}

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "recent": WINDOWS["recent"]["label"], "five_year": WINDOWS["five_year"]["label"]}, "boot": settings, "boot_registered": boot is None,
        "reversal_windows": windows,
        "ai": {
            "order": ai["order"], "objects": ai["objects"], "checks": ai["checks"], "facts": facts, "stage2a": stage2a, "t3_reference": ai["t3_reference"],
            "exec_best": ai["exec_best"], "consistency": ai["consistency"], "grids": {mode: _stage2a_grid(matrix, mode) for mode in STAGE2A_MODES},
            "triggers": {track: {key: value for key, value in ai["triggers"][track].items() if key != "markdown"} for track in AI30_TRACKS},
            "contrasts": {name: dict(weights) for name, weights in contrasts.items()}, "bootstrap": ai_boot, "correlation": {"rows": family_rows, "cols": list(family_cols), "values": correlation},
            "film": film,
        },
        "track4": {
            "plan": plan, "landed": landed, "status": state["status"], "trigger": state["trigger"], "best_q4": best_q4, "recent_candidates": recent_candidates,
            "recent_sharpes": state["sharpes"], "runs": joint_checks, "baseline": BASELINE_RECENT, "baseline_mk": BASELINE_RECENT_MK, "baseline_5y": BASELINE_5Y, "promotion": promotion,
            "baseline_book": got_book, "book_check": book_check, "contrasts": {name: dict(weights) for name, weights in joint_contrasts.items()}, "bootstrap": joint_boot,
            "five_year": five_runs, "contrasts_five": {name: dict(weights) for name, weights in five_contrasts.items()}, "bootstrap_five": bootstrap_five, "taker_identical": identical,
            "views": {tag: {run_id: view_of(run_id, tag) for run_id in all_runs} for tag in JOINT_TAGS}, "segments": five_year, "reversal": reversal, "labels": Q4_LABELS,
            "accounts": accounts, "pillars_mid": pillars_mid, "limits": limits,
        },
        "track4c": capacity,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7,
                  "not_in_scan": [name for name in gate7_names if name not in scanned]},
        "checks": {
            "joint": joint_checks, "identity_max": max(block["identity"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_max": max(((block.get("netting_identity_tol") or {}).get("max") or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_registered": float(c24.NETTING_TOL),
            "n_verified_series": sum(block["n_verified"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "trigger_consistent": all(item["consistent"] for item in ai["consistency"].values()),
        },
        "seal_check": seal, "caveats": list(P30_CAVEATS),
    }
    data["decisions"] = p30_decisions(data)
    data["answers"] = p30_answers(data)
    return {"markdown": render_p30_markdown(data), "data": ec.jsonable(data)}


P30_CAVEATS: tuple[str, ...] = (
    "全部判决只描述开发与内部验证池上的已入库结果，不触发盲测解封；条件触发的运行未触发不补跑、触发了必须跑齐。",
    "Track 1 的两个执行键（`trading.open_fraction` / `trading.resize_reduce_fraction`）代码缺省仍为关闭；联合层 AI 腿的透传只在条件联合运行的配置里显式打开。",
    "六时点中位 / 最差时点、M1 / M2 / M3 与五大反转窗口都按口径 K30-1 / K30-2 现算；门禁一律按本算式判定，矩阵引用值的出入如实披露。",
    "配对 Bootstrap 只对净夏普与累计净收益两个可由日收益逐样本重算的统计量给出；换手是整段账本的汇总量、种子组极差是跨集成组的离散度，只报点估计与逐组范围。",
    "DSR 试验池只扫 reports/indep_ai/ 一级目录里 21 折开发窗的运行：两场 63 折 LightGBM（以及 Adapt_mode 为月度折时的 p30_mlp_adapt 与其融合）按既有规则记为跳过、不进试验池；"
    "全部零重训格在 phase30_*/runs/ 子目录、不进试验池（口径 K30-17）。",
    "跨家族相关矩阵用三个集成组基准档日收益逐日平均后的单条序列在共同日期上算 Pearson 相关；T3 参照缺证时记空。",
)


# --------------------------------------------------------------------------------------
# 判决与首页四问
# --------------------------------------------------------------------------------------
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


def _gate_summary(trigger: Mapping[str, Any]) -> dict[str, Any]:
    candidates = trigger.get("candidates") or {}
    return {"gate": trigger.get("gate"), "n_passed": int(trigger.get("n_passed") or 0), "n_candidates": int(trigger.get("n_candidates") or 0),
            "passed": sorted(name for name, item in candidates.items() if item.get("passed"))}


def p30_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部判决（只描述；由各段数据机械导出，不在渲染里另算）。"""
    ai, track4, capacity, trig = data["ai"], data["track4"], data["track4c"], data["ai"]["triggers"]
    promotion = track4["promotion"]
    boot = ai["bootstrap"]
    return {
        "K_EXEC30": {**_gate_summary(trig["exec"]), "K_EXEC30_24h_passed": bool(trig["exec"].get("K_EXEC30_24h_passed")), "Exec_best": trig["exec"].get("Exec_best"), "MH_passed": trig["exec"].get("MH_passed")},
        "K_ADAPT30": {**_gate_summary(trig["adapt"]), "K_ADAPT30_passed": bool(trig["adapt"].get("K_ADAPT30_passed")), "Adapt_best": trig["adapt"].get("Adapt_best")},
        "K_FILM30": {**_gate_summary(trig["film"]), "K_FILM30_passed": bool(trig["film"].get("K_FILM30_passed")), "Film_best": trig["film"].get("Film_best"), "single": trig["film"].get("single")},
        "diag22": {name: _verdict(boot[name]) for name in diag22_weights30()},
        "ai_contrasts": {name: _verdict(boot[name]) for name in ai["contrasts"] if name not in diag22_weights30()},
        "stage2a": {"Adapt_mode": data["ai"]["stage2a"].get("Adapt_mode"), "rule_branch": data["ai"]["stage2a"].get("rule_branch"), "six_phase_median": data["ai"]["stage2a"].get("six_phase_median")},
        "q_v4": {"passed_all": promotion["passed_all"],
                 "candidates": {run_id: {"n_passed": item["n_passed"], "passed": item["passed"], "failed": item["failed"]} for run_id, item in promotion["candidates"].items()},
                 "best_q4": track4["best_q4"], "plan": track4["plan"], "landed": track4["landed"],
                 "recent": {name: _verdict(track4["bootstrap"][name]) for name in track4["bootstrap"]},
                 "five_year": {name: {span: _verdict(entry) for span, entry in spans.items()} for name, spans in track4["bootstrap_five"].items()}},
        "capacity": {"run_id": capacity["run_id"], "capital_usd": (capacity.get("capacity_cap") or {}).get("capital_usd"), "basis": capacity["basis"], "passed_all": capacity["passed_all"]},
        "gate7": {"n_passed": data["gate7"]["n_passed"], "n_codes": len(data["gate7"]["by_code"]), "n_all_groups_passed": data["gate7"]["n_all_groups_passed"]},
    }


def p30_answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页四问（全部用报告的 data 插值；每条 ``a`` 自带加粗的问题）。"""
    ai, track4, decisions, facts = data["ai"], data["track4"], data["decisions"], data["ai"]["facts"]
    boot, trig = ai["bootstrap"], ai["triggers"]
    k_exec, k_adapt, k_film = decisions["K_EXEC30"], decisions["K_ADAPT30"], decisions["K_FILM30"]
    reg_d = facts[REGIME_D_RUN]
    stage2a = ai["stage2a"]

    def ci(name: str, tag: str = BASE_TAG) -> str:
        return c26._ci26(boot[name][tag]["sharpe"])

    # Q1：Track 0B 的 2×2 归因
    cell = lambda key: f"`{key}` {facts[key]['utc00_08']:.4f}"  # noqa: E731
    diag = decisions["diag22"]
    q1 = (
        f"**Q1 · Track 0B · Phase 28 的 42 维增益来自 LGBM 侧还是 MLP 侧？** 2×2 的 UTC 00 0.08% 档：{cell(DIAG_A)}、{cell(DIAG_B)}、{cell(DIAG_C)}、{cell(DIAG_D)}；"
        f"LGBM 侧主效应 {ci('LGBM 侧 42 维对 28 维（主效应）')}（{diag['LGBM 侧 42 维对 28 维（主效应）']}）、MLP 侧主效应 {ci('MLP 侧 42 维对 28 维（主效应）')}（{diag['MLP 侧 42 维对 28 维（主效应）']}）、"
        f"交互项 {ci('交互项 (42×42 − 42×28) − (28×42 − 28×28)')}（{diag['交互项 (42×42 − 42×28) − (28×42 − 28×28)']}）。纯诊断、不进 DSR 试验池、不构成提名。"
    )

    # Q2：Track 1 慢入快出
    exec_cells = [name for name in trig["exec"].get("candidates", {})]
    exec_rows = "；".join(
        f"`{name}` {facts[name]['utc00_08']:.4f} / 六时点中位 {facts[name]['six_phase_median']:.3f} / 回撤 {facts[name]['mdd']:.2%} / 换手 {facts[name]['ann_turnover']:.1f}× / 极差 {facts[name]['seed_range']:.3f}"
        for name in exec_cells
    ) or "—"
    exec_boot = "；".join(f"{name.split(' − ')[0]} {ci(name)}（{decisions['ai_contrasts'][name]}）" for name in ai["contrasts"] if name.split(" − ")[0] in exec_cells) or "—"
    q2 = (
        f"**Q2 · Track 1 · 不对称执行「慢入快出」能否在物理上成立并保住时点？** K_EXEC30 过线 {k_exec['n_passed']} / {k_exec['n_candidates']}，`K_EXEC30_24h_passed` = {k_exec['K_EXEC30_24h_passed']}，"
        f"Exec_best = {_tick((k_exec['Exec_best'] or {}).get('cell'))}；四格（UTC 00 0.08% / 六时点中位 / 回撤 / 换手 / 极差）：{exec_rows}；对照 `{REGIME_D_RUN}` {reg_d['utc00_08']:.4f} / {reg_d['six_phase_median']:.3f} / "
        f"{reg_d['mdd']:.2%} / {reg_d['ann_turnover']:.1f}×。对各自对照的基准档净夏普差：{exec_boot}。"
    )

    # Q3：Track 2 月度滚动 + 指数衰减
    modes = " / ".join(f"`{mode}` {float(stage2a['six_phase_median'][mode]):.4f}" for mode in stage2a["six_phase_median"])
    adapt_boot = "；".join(f"{name} {ci(name)}（{decisions['ai_contrasts'][name]}）" for name in ai["contrasts"] if any(token in name for token in ("p30_lgbm_", "p30_mlp_adapt", "p30_blend_adapt_r1", "p30_adapt_")))
    adapt_names = [name for name in (ADAPT_MLP, ADAPT_BLEND, *trig["adapt"].get("candidates", {})) if name in facts]
    adapt_rows = "；".join(
        f"`{name}` {facts[name]['utc00_08']:.4f} / 六时点中位 {facts[name]['six_phase_median']:.3f} / M1 {facts[name]['m123']['M1']:.3f} / M3 {facts[name]['m123']['M3']:.3f}"
        f"（落差 {facts[name]['m123']['gap']:.3f}）/ 极差 {facts[name]['seed_range']:.3f}" for name in adapt_names
    ) or "（Stage 2B 尚未落盘）"
    q3 = (
        f"**Q3 · Track 2 · 月度 63 折滚动 + 540 天指数衰减能否压平季度内老化并提升全时点稳健性？** Stage 2A 六时点中位（0.08% 档）：{modes} → `Adapt_mode` = `{stage2a.get('Adapt_mode')}`（{stage2a.get('rule_branch')}）；"
        f"对照 `{LGBM_BASE}` 六时点中位 {facts[LGBM_BASE]['six_phase_median']:.4f}、`{MLP_BASE}` {facts[MLP_BASE]['six_phase_median']:.4f}。Stage 2B：{adapt_rows}；"
        f"K_ADAPT30 过线 {k_adapt['n_passed']} / {k_adapt['n_candidates']}，Adapt_best = {_tick((k_adapt['Adapt_best'] or {}).get('cell'))}。登记对照（基准档净夏普差）：{adapt_boot}。"
    )

    # Q4：Track 3 + Track 4
    film = ai["film"]
    contrast = film["contrast"]
    groups = film["groups"]

    def _value(group: str, key: str) -> str:
        value = (groups.get(group) or {}).get(key)
        return "—" if value is None else f"{float(value):+.4f}"

    def _diff(name: str, key: str) -> str:
        value = (contrast.get(name) or {}).get(key)
        return "—" if value is None else f"{float(value):+.4f}"

    single = trig["film"].get("single") or {}
    film_rows = "；".join(
        f"`{name}` {facts[name]['utc00_08']:.4f} / 六时点中位 {facts[name]['six_phase_median']:.3f} / 0.15% {facts[name]['utc00_15']:.4f} / 换手 {facts[name]['ann_turnover']:.1f}× / 极差 {facts[name]['seed_range']:.3f}"
        for name in trig["film"].get("candidates", {}) if name in facts
    ) or "（Track 3 的格尚未落盘）"
    film_boot = "；".join(f"{name} {ci(name)}（{decisions['ai_contrasts'][name]}）" for name in ai["contrasts"] if "film" in name) or "—"
    single_text = (
        f"单模 `{FILM_MLP}` 六时点中位 {facts[FILM_MLP]['six_phase_median']:.4f} 对 `{MLP_BASE}` {facts[MLP_BASE]['six_phase_median']:.4f}（单模判据{'过' if single.get('passed') else '不过'}）；"
        if FILM_MLP in facts else f"单模 `{FILM_MLP}` 尚未落盘；"
    )
    alpha_mean = film["cs_alpha_abs_mean"].get("median")
    qv = decisions["q_v4"]
    promo_text = "、".join(f"`{run_id}` {item['n_passed']} / 5" for run_id, item in qv["candidates"].items()) or "（近期窗没有候选）"
    passed_all_text = "、".join(f"`{item['run_id']}`" for item in qv["passed_all"]) or "没有"
    recent_boot = "；".join(f"`{name.split(' − ')[0]}` {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['recent'][name]}）" for name, entry in track4["bootstrap"].items() if "仅 Maker" not in name) or "—"
    five_text = "；".join(
        f"5 年窗 `{name.split(' − ')[0]}` 对 `{name.split(' − ')[1]}`：" + "、".join(f"{span} {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['five_year'][name][span]}）" for span, entry in spans.items())
        for name, spans in track4["bootstrap_five"].items()
    ) or "5 年窗场没有触发"
    promo_sentence = f"五条晋级门禁 {promo_text}，全过 {passed_all_text}" if qv["candidates"] else "五条晋级门禁：近期窗没有候选，无从判定"
    cap = decisions["capacity"]
    cap_text = f"容量上限 {float(cap['capital_usd']):,.0f} U" if cap["capital_usd"] is not None else "在登记的资金档内未触顶"
    q4 = (
        f"**Q4 · Track 3 · 体制内化 FiLM × 截面上下文 MLP 的内部表征是否随市场状态分化、融合后能否过 K_FILM30，并带动 Q_v4？** {single_text}"
        f"表征分化：abs(tanh(cs_alpha)) 均值 {_fmt(alpha_mean)}，gamma 均值 高波动突变 {_value('vol_ratio_ge_1', 'gamma_mean')} 对 低波动 {_value('vol_ratio_lt_1', 'gamma_mean')}"
        f"（差 {_diff('vol_high_minus_low', 'gamma_mean')}）、beta 差 {_diff('vol_high_minus_low', 'beta_mean')}；广度 > 0.7 对 < 0.3 的 gamma 差 {_diff('breadth_high_minus_low', 'gamma_mean')}。"
        f"融合格：{film_rows}；K_FILM30 过线 {k_film['n_passed']} / {k_film['n_candidates']}，Film_best = {_tick((k_film['Film_best'] or {}).get('cell'))}；登记对照：{film_boot}。"
        f"**Track 4 · Q_v4**：触发清单 {_list(track4['plan']) or '无'}，已落盘 {_list(track4['landed']) or '无'}，胜出 `{track4['best_q4'] or '无'}`；对 Q_v3 旗舰 `{BASELINE_RECENT}`（{track4['views'][BASE_TAG][BASELINE_RECENT]['sharpe']:.4f}）的基准档差 {recent_boot}；"
        f"{promo_sentence}；{five_text}；容量审计对象 `{cap['run_id']}`（{cap['basis']}）：{cap_text}。只描述，不触发盲测解封。"
    )
    return [{"q": f"Q{index}", "a": text} for index, text in enumerate((q1, q2, q3, q4), start=1)]


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
def _t3_status_text(ref: Mapping[str, Any] | None) -> str:
    """T3 参照的可判定状态：触发判定里 ``status`` 为 None 即可判定（登记惯例），缺证时写原因与来源。"""
    ref = ref or {}
    evidence = ref.get("evidence") or {}
    status = ref.get("status") or ("可判定" if evidence.get("status") == "ok" else str(evidence.get("status") or "缺证"))
    return str(status) + (f"（{evidence['reason']}）" if evidence.get("reason") else "") + (f"（{evidence['source']}）" if evidence.get("source") else "")


def _fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    return "—" if value is None else format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _section_physical(data: Mapping[str, Any]) -> list[str]:
    """四项架构物理体检表（规格书第 6 节）：六时点、老化、反转窗口、内部表征与相关矩阵。全部独立 AI 候选与对照并列。"""
    ai, facts = data["ai"], data["ai"]["facts"]
    order = ai["order"]
    objects = ai["objects"]
    lines = [
        "## 架构物理体检（四项；全部独立 AI 候选与对照，0.08% 基准档）", "",
        "### 1. 全 6 UTC 决策时点稳健性总表（D03：UTC 00:00 / 六时点中位 / 最差时点并列；RankIC = 3 集成组中位）", "",
    ]
    rows = []
    for name in order:
        item = facts[name]
        per = item["six_phase_per_phase"]
        rows.append((
            name, objects[name]["label"], *[f"{per[str(hour)]:.3f}" for hour in HOURS], f"{item['six_phase_median']:.4f}", f"{item['six_phase_min']:.4f}",
            f"{item['utc00_15']:.4f}", _fmt(item["rank_ic"]), f"{item['mdd']:.2%}", f"{item['ann_turnover']:.1f}×", f"{item['seed_range']:.3f}",
            "—" if item["abs_corr_vs_t3"] is None else f"{item['abs_corr_vs_t3']:.3f}", "—" if item["abs_corr_vs_regime_d"] is None else f"{item['abs_corr_vs_regime_d']:.3f}",
        ))
    lines += [
        *_table(("对象", "说明", *[f"{hour:02d}:00" for hour in HOURS], "六时点中位", "最差时点", "UTC 00 0.15%", "RankIC（3 集成组中位）", "日线最大回撤", "年化单边换手", "种子组极差", "\\|ρ\\| T3", "\\|ρ\\| REGIME_D"), rows), "",
        "- 六时点中位 = 六个相位各自跨集成组中位净夏普的中位数、最差时点 = 同一组六个数的最小值（口径 K30-1）；换手 / 极差 / 回撤取跨集成组中位数；RankIC 读训练场或预测源的汇总。", "",
        "### 2. 季度内老化斜率表（三组均值日收益在自然月桶上的年化夏普；M1 ∈ {3, 6, 9, 12}、M2 ∈ {4, 7, 10, 1}、M3 ∈ {5, 8, 11, 2}）", "",
    ]
    anchor = facts[REGIME_D_RUN]["m123"]
    rows = []
    for name in order:
        m = facts[name]["m123"]
        rows.append((name, f"{m['M1']:.3f}", f"{m['M2']:.3f}", f"{m['M3']:.3f}", f"{m['gap']:.3f}", f"{m['M3'] - anchor['M3']:+.3f}",
                     f"{(anchor['gap'] - m['gap']) / anchor['gap']:+.1%}" if anchor["gap"] > 0 else "—"))
    lines += [*_table(("对象", "M1", "M2", "M3", "M1 − M3 落差", "M3 相对 REGIME_D", "落差相对 REGIME_D 收窄"), rows), "",
              f"- 对照 `{REGIME_D_RUN}` 的落差 {anchor['gap']:.3f}；收窄 = (对照落差 − 本对象落差) / 对照落差。", "",
              "### 3. 五大历史反转拐点窗口（两端含；基准档日收益复合 − 1，跨集成组中位）", ""]
    rows = []
    for name in order:
        item = facts[name]["reversal"]
        rows.append((name, *[f"{item['windows'][label]['median']:+.2%}" for label in REVERSAL_LABELS], f"{item['sum']['median']:+.2%}"))
    lines += [*_table(("对象", *REVERSAL_LABELS, "五窗之和"), rows), "", "联合层的五大窗口（Taker 0.08% 档总账户；每格 = 累计净收益 / 窗口内最大回撤深度，跨组中位；近期窗账本覆盖不了的窗口记 —）：", ""]
    rows = []
    for run_id, block in data["track4"]["reversal"].items():
        cells = []
        for label in REVERSAL_LABELS:
            window = block["windows"][label]
            depths = [group["max_drawdown"] for group in window["groups"].values() if group["max_drawdown"] is not None]
            cells.append("—" if window["median"] is None else f"{window['median']:+.2%} / {float(np.median(depths)):.2%}")
        rows.append((run_id, *cells, f"{block['sum']['median']:+.2%}" if block["sum"]["median"] is not None else f"—（覆盖 {block['sum']['n_complete_groups']} / 3 组）"))
    lines += [*_table(("联合运行", *REVERSAL_LABELS, "五窗之和"), rows), "",
              "### 4. 内部表征分化与跨家族相关矩阵", "",
              f"- `{FILM_MLP}`：abs(tanh(cs_alpha)) 均值 {_fmt(data['ai']['film']['cs_alpha_abs_mean'].get('median'))}（全体折 [{_fmt(data['ai']['film']['cs_alpha_abs_mean'].get('min'))}, {_fmt(data['ai']['film']['cs_alpha_abs_mean'].get('max'))}]）、"
              f"最大值 {_fmt(data['ai']['film']['cs_alpha_abs_max'].get('median'))}；新增参数 {data['ai']['film']['n_params_added']} 个；测试段截面 {int(data['ai']['film']['n_sections']):,} 个。", ""]
    film = data["ai"]["film"]
    rows = []
    for key, label in (("vol_ratio_ge_1", "高波动突变（mkt_vol_ratio ≥ 1.0）"), ("vol_ratio_lt_1", "低波动（< 1.0）"), ("breadth_gt_0_7", "广度 > 0.7"), ("breadth_lt_0_3", "广度 < 0.3"), ("all", "全部")):
        group = film["groups"].get(key) or {}
        rows.append((label, _int(group.get("n_sections")), _fmt(group.get("gamma_mean"), 4, True), _fmt(group.get("gamma_time_std")), _fmt(group.get("beta_mean"), 4, True), _fmt(group.get("beta_time_std"))))
    lines += [*_table(("市场状态分组（原始上下文）", "截面数", "gamma 均值", "gamma 时序 std", "beta 均值", "beta 时序 std"), rows), ""]
    contrast = film["contrast"]
    lines += [
        f"- 分化度（组均值差）：高波动突变 − 低波动 gamma {_fmt((contrast.get('vol_high_minus_low') or {}).get('gamma_mean'), 4, True)} / beta {_fmt((contrast.get('vol_high_minus_low') or {}).get('beta_mean'), 4, True)}；"
        f"广度 > 0.7 − < 0.3 gamma {_fmt((contrast.get('breadth_high_minus_low') or {}).get('gamma_mean'), 4, True)} / beta {_fmt((contrast.get('breadth_high_minus_low') or {}).get('beta_mean'), 4, True)}。{film['note']}", "",
        "跨家族相关矩阵（三个集成组基准档日收益逐日平均后的 Pearson 相关，共同日期）：", "",
    ]
    corr = data["ai"]["correlation"]
    rows = [(row, *[("—" if corr["values"][row][col] is None else f"{float(corr['values'][row][col]):+.3f}") for col in corr["cols"]]) for row in corr["rows"]]
    lines += [*_table(("新模型", *corr["cols"]), rows), "", f"- T3 参照 `{c23.RULE_RUN}`：{_t3_status_text(data['ai']['t3_reference'])}；参照缺证时相关记 —。", ""]
    return lines


def _section_diag(data: Mapping[str, Any]) -> list[str]:
    ai = data["ai"]
    facts = ai["facts"]
    check = {key: facts[key] for key in (DIAG_A, DIAG_B, DIAG_C, DIAG_D)}
    rows = [(label, key, f"{check[key]['utc00_08']:.4f}", f"{check[key]['six_phase_median']:.4f} / {check[key]['six_phase_min']:.4f}", f"{check[key]['m123']['M1']:.3f} / {check[key]['m123']['M2']:.3f} / {check[key]['m123']['M3']:.3f}",
             f"{check[key]['reversal_sum']:+.2%}", f"{check[key]['mdd']:.2%}", f"{check[key]['ann_turnover']:.1f}×", f"{check[key]['seed_range']:.3f}")
            for label, key in (("LGBM 28 × MLP 28（对角）", DIAG_A), ("LGBM 28 × MLP 42（交叉）", DIAG_B), ("LGBM 42 × MLP 28（交叉）", DIAG_C), ("LGBM 42 × MLP 42（对角）", DIAG_D))]
    lines = [
        "## Track 0B · Phase 28 2×2 交叉融合诊断（纯诊断，不进 DSR 试验池）", "",
        "- 对角线两项与矩阵引用逐项一致（`reports/indep_ai/phase30_diag/diag_check.json`）；交叉格与对角格规则逐键相同。", "",
        *_table(("2×2（+ D + R0_DEF）", "格", "UTC 00 净夏普 0.08%", "六时点中位 / 最差", "M1 / M2 / M3", "五窗之和", "日线最大回撤", "换手", "极差"), rows), "",
        "### 归因（配对 Bootstrap；基准档净夏普差 [90% 区间]）", "",
        *c26._ci_table({name: ai["bootstrap"][name] for name in diag22_weights30()}, (BASE_TAG, STRESS_TAG), "sharpe"), "",
    ]
    verdicts = data["decisions"]["diag22"]
    lines += [f"- {name}：{verdicts[name]}。" for name in diag22_weights30()] + [""]
    return lines


def _section_exec(data: Mapping[str, Any]) -> list[str]:
    ai = data["ai"]
    trigger = ai["triggers"]["exec"]
    anchors = trigger["anchors"]
    rows = []
    for name, item in trigger["candidates"].items():
        anchor = anchors[item["anchor"]]
        checks = item["checks"]
        rows.append((
            name, item["family"], f"`{item['anchor']}`", f"{item['utc00_08']:.4f} / {anchor['utc00_08']:.4f}", f"{item['six_phase_median']:.4f} / {anchor['six_phase_median']:.4f}",
            f"{item['reversal_sum']:+.2%} / {anchor['reversal_sum']:+.2%}", f"{item['mdd']:.2%} / {anchor['mdd']:.2%}", f"{item['utc00_15']:.4f} / {anchor['utc00_15']:.4f}",
            f"{item['ann_turnover']:.1f}×", f"{item['seed_range']:.3f}", "✓" if checks["physical"] else "✗", "✓" if checks["sharpe_rule"] else "✗",
            "✓" if checks["stress_15"] and checks["turnover"] and checks["seed_range"] else "✗", "过线" if item["passed"] else "不过线",
        ))
    lines = [
        "## Track 1 · 不对称执行「慢入快出」四格（K_EXEC30；对照的读数全部来自入库汇总）", "",
        f"- 过线 {trigger['n_passed']} / {trigger['n_candidates']}；`K_EXEC30_24h_passed` = {trigger['K_EXEC30_24h_passed']}；`Exec_best` = {_tick((trigger.get('Exec_best') or {}).get('cell'))}"
        + (f"；仅 MH 组过线：{_list(trigger['MH_passed'])}" if trigger.get("MH_passed") and not trigger.get("Exec_best") else ""), "",
        *_table(("格", "族", "对照", "UTC 00 净夏普 0.08%（格 / 对照）", "六时点中位（格 / 对照）", "五窗之和（格 / 对照）", "日线最大回撤（格 / 对照）", "0.15% 档（格 / 对照）",
                 "换手", "极差", "① 物理", "② 时点", "③ 底线", "结论"), rows, left=1), "",
        f"- 判定规则：{trigger['rule']}", "",
        "登记对照（配对 Bootstrap；基准档净夏普差 [90% 区间]）：", "",
        *c26._ci_table({name: ai["bootstrap"][name] for name in ai["contrasts"] if name.split(" − ")[0] in trigger["candidates"]}, (BASE_TAG, STRESS_TAG), "sharpe"), "",
    ]
    return lines


def _section_adapt(data: Mapping[str, Any]) -> list[str]:
    ai, facts = data["ai"], data["ai"]["facts"]
    stage2a, trigger = ai["stage2a"], ai["triggers"]["adapt"]
    anchor = trigger["anchor"]
    rows = []
    for mode in STAGE2A_MODES:
        name = f"p30_lgbm_{mode}"
        grid = ai["grids"][mode]
        grid_text = f"{grid['n_folds']} 折 / " + ("无衰减" if grid["half_life"] is None else f"半衰期 {grid['half_life']:.0f} 天")
        item = facts[name]
        rows.append((name, grid_text, f"{item['utc00_08']:.4f}", f"{item['utc00_15']:.4f}",
                     f"{item['six_phase_median']:.4f} / {item['six_phase_min']:.4f}", f"{item['m123']['M1']:.3f} / {item['m123']['M2']:.3f} / {item['m123']['M3']:.3f}", f"{item['m123']['gap']:.3f}",
                     f"{float(stage2a['six_phase_median'][mode]):.4f}", f"{item['reversal_sum']:+.2%}", f"{item['mdd']:.2%}", f"{item['ann_turnover']:.1f}×", f"{item['seed_range']:.3f}"))
    base = facts[LGBM_BASE]
    lines = [
        "## Track 2 · 月度滚动与指数时间衰减（Debt-4）", "",
        f"### Stage 2A · 三场 LightGBM（基线 `{LGBM_BASE}`：UTC 00 {base['utc00_08']:.4f} / 六时点中位 {base['six_phase_median']:.4f} / M1 {base['m123']['M1']:.3f} / M3 {base['m123']['M3']:.3f} / 落差 {base['m123']['gap']:.3f}）", "",
        *_table(("运行", "折网格", "UTC 00 0.08%", "UTC 00 0.15%", "六时点中位 / 最差", "M1 / M2 / M3", "落差", "六时点中位（选型读数）", "五窗之和", "回撤", "换手", "极差"), rows), "",
        f"- 机械选型（口径 K30-8）：`Adapt_mode` = `{stage2a['Adapt_mode']}`（{stage2a['rule_branch']}；并列容差 {stage2a['tie_tol']}），记录 `reports/indep_ai/phase30_adapt/stage2a_select.json`。", "",
        "### Stage 2B · 六时点成本感知 MLP、融合与格（K_ADAPT30）", "",
    ]
    rows = []
    for name in (ADAPT_MLP, ADAPT_BLEND, *trigger["candidates"]):
        item = facts[name]
        rows.append((name, f"{item['utc00_08']:.4f}", f"{item['utc00_15']:.4f}", f"{item['six_phase_median']:.4f} / {item['six_phase_min']:.4f}", f"{item['m123']['M1']:.3f} / {item['m123']['M2']:.3f} / {item['m123']['M3']:.3f}",
                     f"{item['reversal_sum']:+.2%}", f"{item['mdd']:.2%}", f"{item['ann_turnover']:.1f}×", f"{item['seed_range']:.3f}", _fmt(item["rank_ic"]),
                     "—" if item["abs_corr_vs_t3"] is None else f"{item['abs_corr_vs_t3']:.3f}"))
    lines += [*_table(("运行 / 格", "UTC 00 0.08%", "UTC 00 0.15%", "六时点中位 / 最差", "M1 / M2 / M3", "五窗之和", "回撤", "换手", "极差", "RankIC（3 集成组中位）", "\\|ρ\\| T3"), rows), ""]
    rows = []
    for name, item in trigger["candidates"].items():
        checks = item["checks"]
        rows.append((name, f"{item['m3_gain']:+.3f}", f"{item['aging_gap_reduction']:+.1%}", *(("✓" if checks[key] else ("缺证" if checks[key] is None else "✗")) for key in (
            "m3_gain", "aging_gap_reduction", "reversal_sum_better", "six_phase_median", "six_phase_min", "utc00_08", "utc00_15", "turnover", "seed_range", "abs_corr_vs_t3")), f"{trigger['n_passed'] and item['passed'] and '过线' or '不过线'}"))
    lines += [
        f"- K_ADAPT30 过线 {trigger['n_passed']} / {trigger['n_candidates']}，Adapt_best = {_tick((trigger.get('Adapt_best') or {}).get('cell'))}；对照 `{trigger['anchor_name']}`：M3 {anchor['m123']['M3']:.3f} / 落差 {anchor['m123']['gap']:.3f} / 六时点中位 {anchor['six_phase_median']:.4f} / 最差 {anchor['six_phase_min']:.4f} / UTC 00 {anchor['utc00_08']:.4f} / 0.15% {anchor['utc00_15']:.4f} / 五窗之和 {anchor['reversal_sum']:+.2%}。", "",
        *_table(("格", "M3 提升", "落差收窄", "① M3 提升", "① 落差收窄", "① 五窗更好", "② 六时点中位", "② 最差时点", "③ UTC 00 0.08%", "③ UTC 00 0.15%", "③ 换手", "③ 极差", "③ \\|ρ\\| T3", "结论"), rows, left=1), "",
        f"- 判定规则：{trigger['rule']}", "",
        "登记对照（配对 Bootstrap；基准档净夏普差 [90% 区间]）：", "",
        *c26._ci_table({name: ai["bootstrap"][name] for name in ai["contrasts"] if any(token in name for token in ("p30_lgbm_", "p30_mlp_adapt", "p30_blend_adapt_r1", "p30_adapt_"))}, (BASE_TAG, STRESS_TAG), "sharpe"), "",
    ]
    return lines


def _section_film(data: Mapping[str, Any]) -> list[str]:
    ai, facts = data["ai"], data["ai"]["facts"]
    trigger = ai["triggers"]["film"]
    single, anchor = trigger["single"], trigger["single_anchor"]
    rows = [(FILM_MLP, f"{facts[FILM_MLP]['utc00_08']:.4f}", f"{single['six_phase_median']:.4f} / {single['reversal_sum']:+.2%}", f"{anchor['six_phase_median']:.4f} / {anchor['reversal_sum']:+.2%}",
             "✓" if single["checks"]["six_phase_median"] else "✗", "✓" if single["checks"]["reversal_sum_better"] else "✗", "过" if single["passed"] else "不过")]
    lines = [
        "## Track 3 · 体制内化 FiLM × 截面上下文 MLP（Debt-1 / 2 前哨；K_FILM30）", "",
        "### 单模判据（对照 `p23_mlp_base_v2`）", "",
        *_table(("单模", "UTC 00 0.08%", "六时点中位 / 五窗之和", "对照 六时点中位 / 五窗之和", "六时点中位更高", "五窗更好", "单模判据"), rows), "",
        "### 融合格", "",
    ]
    rows = []
    for name, item in trigger["candidates"].items():
        checks = item["checks"]
        rows.append((name, f"{item['utc00_08']:.4f}", f"{item['utc00_15']:.4f}", f"{item['six_phase_median']:.4f} / {item['six_phase_min']:.4f}", f"{item['m123']['M1']:.3f} / {item['m123']['M2']:.3f} / {item['m123']['M3']:.3f}",
                     f"{item['reversal_sum']:+.2%}", f"{item['mdd']:.2%}", f"{item['ann_turnover']:.1f}×", f"{item['seed_range']:.3f}",
                     *(("✓" if checks[key] else ("缺证" if checks[key] is None else "✗")) for key in ("utc00_08", "six_phase_median", "utc00_15", "turnover", "seed_range", "abs_corr_vs_t3")),
                     "过线" if item["passed"] else "不过线"))
    lines += [
        *_table(("格", "UTC 00 0.08%", "UTC 00 0.15%", "六时点中位 / 最差", "M1 / M2 / M3", "五窗之和", "回撤", "换手", "极差", "② UTC 00", "② 六时点中位", "② 0.15%", "② 换手", "② 极差", "② \\|ρ\\| T3", "结论"), rows, left=1), "",
        f"- K_FILM30 过线 {trigger['n_passed']} / {trigger['n_candidates']}，Film_best = {_tick((trigger.get('Film_best') or {}).get('cell'))}；`K_FILM30_passed` = {trigger['K_FILM30_passed']}（单模判据与任一格过线同时成立）。", "",
        f"- 判定规则：单模 {trigger['thresholds']['single_mlp_rule']}；格 UTC 00 0.08% ≥ {trigger['thresholds']['cell_utc00_08_ge']}、六时点中位 ≥ {trigger['thresholds']['cell_six_ph_med_ge']}、0.15% ≥ {trigger['thresholds']['cell_utc00_15_ge']}、换手 ≤ {trigger['thresholds']['max_turnover']}×、极差 ≤ {trigger['thresholds']['max_seed_range']}、|ρ| T3 ≤ {trigger['thresholds']['max_abs_rho_t3']}。", "",
        "登记对照（配对 Bootstrap；基准档净夏普差 [90% 区间]）：", "",
        *c26._ci_table({name: ai["bootstrap"][name] for name in ai["contrasts"] if "film" in name}, (BASE_TAG, STRESS_TAG), "sharpe"), "",
    ]
    return lines


def _section_joint(data: Mapping[str, Any]) -> list[str]:
    t4 = data["track4"]
    lines = [
        "## Track 4 · 以 Q_v3 为基准的条件双窗联合大考 Q_v4（Classic：`spot_collateral_ratio: 0.0`；保留 Q_v3 的规则杠铃开关）", "",
        f"- 触发清单 {_list(t4['plan']) or '无'}；已落盘 {_list(t4['landed']) or '无'}；胜出 `{t4['best_q4'] or '无'}`；三份触发判定的 24H / 融合格标志："
        f"K_EXEC30_24h_passed = {t4['trigger']['exec']}、K_ADAPT30_passed = {t4['trigger']['adapt']}、K_FILM30_passed = {t4['trigger']['film']}", "",
    ]
    if t4["recent_candidates"]:
        recent_runs = [t4["baseline"], *t4["recent_candidates"]]
        v = t4["views"]
        rows = [(run_id, t4["labels"].get(run_id, "Q_v3 旗舰"), f"{v[BASE_TAG][run_id]['sharpe']:.4f}", _pct(v[BASE_TAG][run_id]['ann_return']), _pct(v[BASE_TAG][run_id]['max_drawdown']),
                 f"{v[STRESS_TAG][run_id]['sharpe']:.4f}", f"{v[MAKER_TAG][run_id]['sharpe']:.4f}", "—" if v[BASE_TAG][run_id]['min_margin_ratio'] is None else f"{v[BASE_TAG][run_id]['min_margin_ratio']:.2%}",
                 "—" if v[BASE_TAG][run_id]['n_triggers'] is None else f"{int(v[BASE_TAG][run_id]['n_triggers'])}",
                 f"{v[BASE_TAG][run_id]['ai_leg']['turnover']:.1f}×" if v[BASE_TAG][run_id]['ai_leg']['turnover'] is not None else "—")
                for run_id in recent_runs]
        lines += [*_table(("运行", "说明", "净夏普 0.08%", "年化收益", "日线最大回撤", "净夏普 0.15%", "净夏普 Maker", "最低保证金率（跨组中位）", "降杠杆触发", "AI 腿年化单边换手"), rows), ""]
        taker_boot = {name: entry for name, entry in t4["bootstrap"].items() if BASE_TAG in entry}
        lines += ["配对 Bootstrap（近期窗；净夏普差 [90% 区间]）：", "", *c26._ci_table(taker_boot, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe"), ""]
        if t4["taker_identical"] is not None:
            name = f"{Q4_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"
            lines += [f"- `{Q4_MK}` 的四个 Taker 档与胜出候选逐位相同（触价模型只在 Maker 档生效）；Maker 档差 {c26._ci26(t4['bootstrap'][name][MAKER_TAG]['sharpe']) if name in t4['bootstrap'] else '—'}。", ""]
    else:
        lines += ["近期窗没有触发任何 Q_v4 条件场。", ""]
    promo = t4["promotion"]
    lines += ["### Q_v4 五条晋级门禁（纯开发窗、Classic；门槛取自矩阵 `promotion_gates_Q_v4`）", ""]
    if promo["candidates"]:
        rows = []
        for run_id, item in promo["candidates"].items():
            rows.append((run_id, *(("✓" if item["checks"][key]["passed"] else ("—" if not item["checks"][key].get("determinable", True) else "✗")) for key in ("a", "b", "c", "d", "e")), f"{item['n_passed']} / 5", _yes(item["passed"])))
        lines += [*_table(("候选", "①", "②", "③", "④", "⑤", "通过", "五条全过"), rows, left=1), "", "✓ 通过、✗ 未过、— 不可判定（没有对应的派生场）。", ""]
    else:
        lines += ["近期窗没有触发的 Q_v4 候选，五条门禁无从判定（没有触发任何条件场）。", ""]
    lines += [f"- {text}" for _, text in PROMOTION_ITEMS30] + [""]
    for run_id, item in promo["candidates"].items():
        c_ = item["checks"]
        lines += [
            f"- `{run_id}`：① 净夏普 {_num(c_['a']['sharpe'], 4)} / 年化 {_pct(c_['a']['ann_return'])}；② 回撤 {_pct(item['recent_max_drawdown'])}、卡玛 {_num(c_['b']['calmar'])}"
            f"（基线 {_num(c_['b']['baseline_calmar'])}）；③ 0.15% 档 {_num(c_['c']['sharpe_015'], 4)}、触价 Maker {_num(c_['c']['touch_maker_sharpe'], 4)}；④ 5 年全期 {_num(c_['d'].get('full_5y_sharpe'), 4)} / 早期段 {_num(c_['d'].get('early_sharpe'), 4)}"
            f"（下限 {promo['thresholds']['gate4_early_min']}）/ 五窗之和 {_pct(c_['d'].get('reversal_sum'), 2, True)} 对 Q_v3 {_pct(c_['d'].get('baseline_reversal_sum'), 2, True)}；"
            f"⑤ 最低保证金率 {_pct(c_['e']['min_margin_ratio'])}（中位集成组的账块，口径 K27-13；跨组中位 {_pct(t4['views'][BASE_TAG][run_id]['min_margin_ratio'])}）、降杠杆 {c_['e']['n_deleverage_triggers']} 次、Gate 1 {c_['e']['gate_1']}、封存{'零越界' if c_['e']['sealed'] else '未通过'}。",
        ]
    lines += ["", "### 5 年窗（早期段 / 近期段 / 全期 + 崩盘切片）", ""]
    if t4["five_year"]:
        seg = t4["segments"]
        rows = [(run_id, *(f"{seg[run_id]['segments'][BASE_TAG][span]['sharpe']:.4f}" for span in ("early_era", "recent_era", "full_5y")),
                 _pct(seg[run_id]['segments'][BASE_TAG]['full_5y']['total_return']), _pct(seg[run_id]['segments'][BASE_TAG]['full_5y']['max_drawdown']),
                 *(f"{seg[run_id]['slices'][name]['sharpe']:.3f}" for name, *_ in c9.P13_CRASHES)) for run_id in t4["five_year"]]
        lines += [*_table(("运行", "早期段", "近期段", "5 年全期", "5 年累计", "5 年最大回撤", *(f"{name} 净夏普" for name, *_ in c9.P13_CRASHES)), rows), ""]
        if t4["bootstrap_five"]:
            lines += ["配对 Bootstrap（5 年窗三段；净夏普差 [90% 区间]）：", "", *c26._ci_table({name: entry["full_5y"] for name, entry in t4["bootstrap_five"].items()}, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe"), ""]
            for span, label in (("early_era", "早期段"), ("recent_era", "近期段")):
                lines += [f"{label}：", "", *c26._ci_table({name: entry[span] for name, entry in t4["bootstrap_five"].items()}, (BASE_TAG,), "sharpe"), ""]
        else:
            lines += ["5 年窗没有 Q_v4 候选（胜出候选的 5 年窗场没有触发），没有配对对照。", ""]
    else:
        lines += ["5 年窗场没有触发。", ""]
    runs = [t4["baseline"], *t4["recent_candidates"]]
    lines += ["### 四支柱归因（中位集成组、基准档）", ""]
    rows = [(run_id, *(f"{value:+.4f}" if value is not None else "—" for value in t4["pillars_mid"][run_id].values())) for run_id in runs]
    lines += [*_table(("运行", *c24.PILLAR_KEYS), rows), "", "### 容量审计（Track 4）", "", *c26.render_capacity_markdown(data["track4c"], title=False), ""]
    return lines


def _render_p30_markdown(data: Mapping[str, Any]) -> list[str]:
    boot, seal, decisions, checks = data["boot"], data["seal_check"], data["decisions"], data["checks"]
    lines = [
        f"# {STAGE}", "",
        f"- 生成时间：{data['created_at']}；Gate 1 测试记录：**{data['gate_1']}**" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else ""),
        f"- 窗口：独立 AI 线的 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（{data['window']['ai']['n_folds']} 折；月度网格 63 折）；联合账户的 {data['window']['recent']}、{data['window']['five_year']}",
        f"- 封存核验：{'零越界' if data['sealed'] else '**未通过**'}——{seal['checked_inputs']} / {seal['expected_inputs']} 份输入留有核验记录、{int(seal['n_series']):,} 条日收益序列，最晚的末日 {seal['max_end']}"
        "（开发与内部验证池的右端 2026-05-31；2026-06-01 起的封存盲测集与实盘前瞻封存区一个字节都没有读）",
        f"- 配对 Bootstrap：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']} × {float(boot['confidence']):.0%} 区间"
        + ("（与矩阵登记同值）" if data["boot_registered"] else "（测试注入的小样本设置）"), "",
        "## 首页四问", "",
    ]
    for item in data["answers"]:
        lines += [item["a"], ""]
    k_exec, k_adapt, k_film = decisions["K_EXEC30"], decisions["K_ADAPT30"], decisions["K_FILM30"]
    passed_all = "、".join(f"`{item['run_id']}`" for item in decisions["q_v4"]["passed_all"]) or "没有"
    lines += [
        "## 判决一览（只描述）", "",
        f"- K_EXEC30：过线 {k_exec['n_passed']} / {k_exec['n_candidates']}（24H 组 {k_exec['K_EXEC30_24h_passed']}），Exec_best = {_tick((k_exec['Exec_best'] or {}).get('cell'))}；"
        f"K_ADAPT30：过线 {k_adapt['n_passed']} / {k_adapt['n_candidates']}，Adapt_best = {_tick((k_adapt['Adapt_best'] or {}).get('cell'))}；"
        f"K_FILM30：过线 {k_film['n_passed']} / {k_film['n_candidates']}（单模判据 {'成立' if (k_film['single'] or {}).get('passed') else '不成立'}），Film_best = {_tick((k_film['Film_best'] or {}).get('cell'))}。",
        f"- Q_v4 五条门禁全过：{passed_all}" + (f"；触发清单 {_list(decisions['q_v4']['plan'])}，已落盘 {_list(decisions['q_v4']['landed'])}" if decisions["q_v4"]["plan"] else "；没有触发任何条件场") + "。",
        f"- 容量审计对象 `{decisions['capacity']['run_id']}`：" + (f"容量上限 {float(decisions['capacity']['capital_usd']):,.0f} U" if decisions["capacity"]["capital_usd"] is not None else "在登记的资金档内未触顶") + f"——{decisions['capacity']['basis']}",
        f"- 第七项观察（DSR）：试验池 {data['gate7']['pool'].get('n_runs', '—')} 场、N_eff {float(data['gate7']['pool'].get('n_eff', float('nan'))):.4f}；中位集成组 DSR(N_eff) ≥ {data['gate7']['threshold']} 的候选 {data['gate7']['n_passed']} / {len(data['gate7']['by_code'])}。", "",
    ]
    lines += _section_physical(data)
    lines += _section_diag(data)
    lines += _section_exec(data)
    lines += _section_adapt(data)
    lines += _section_film(data)
    lines += _section_joint(data)
    gate7 = data["gate7"]
    lines += [
        "### 第七项观察 · 最新 DSR 试验池", "",
        f"- 试验池（只计 {gate7['pool_until']} 及更早入库的运行）：{gate7['pool']['n_runs']} 场、`n_raw` {gate7['pool']['n_raw']}、`N_eff` {float(gate7['pool']['n_eff']):.4f}、"
        f"`sr_var_daily` {float(gate7['pool']['sr_var_daily']):.4e}、期望最大夏普（年化）按 `n_raw` {float(gate7['pool']['expected_max_sr']['n_raw']['annual']):.4f} / 按 `n_eff` {float(gate7['pool']['expected_max_sr']['n_eff']['annual']):.4f}、{int(gate7['pool']['n_days']):,} 天。",
        f"- 中位集成组 DSR(N_eff) ≥ {gate7['threshold']}：{gate7['n_passed']} / {len(gate7['by_code'])}；三个集成组全过 {gate7['n_all_groups_passed']}；不进试验池（子目录格 / 63 折月度网格）：{'、'.join(f'`{n}`' for n in gate7['not_in_scan']) or '无'}。只观察，不作一票否决。",
        "",
        "## 核对", "",
        f"- 独立 AI 线：{len(data['ai']['checks'])} 个对象的登记核对全部通过；三份落盘触发判定与重算{'全部一致' if checks['trigger_consistent'] else '**不一致**'}；账务恒等式最大误差 {checks['identity_max']:.2e}；逐档由日收益重算的序列 {int(checks['n_verified_series']):,} 条。",
        f"- 联合运行：四支柱恒等式最大误差 {max(block['identity'] for block in checks['joint'].values()):.2e}；轧差恒等式最大误差 {checks['netting_identity_max']:.2e}"
        f"（逐档上限的最大值 {checks['netting_identity_tol_max']:.2e}）；Q_v3 引用值核对：" + ("全部一致" if all(item["consistent"] for item in data["track4"]["book_check"].values()) else "有出入（如实披露，门槛仍按登记值判定）：" + "；".join(
            f"{key} 引用 {item['quoted']} 对重算 {item['recomputed']}" for key, item in data["track4"]["book_check"].items() if not item["consistent"])),
    ]
    lines += ["", "## 注意", ""] + [f"- {text}" for text in data["caveats"]] + [""]
    return lines


def render_p30_markdown(data: Mapping[str, Any]) -> str:
    """横向对比的 Markdown（全部由 ``data`` 插值，不写死任何数字）。"""
    return "\n".join(_render_p30_markdown(data))


# --------------------------------------------------------------------------------------
# 容量审计输出（只写一次）
# --------------------------------------------------------------------------------------
def capacity_existing(root: Path) -> list[str]:
    """阶段三十产出目录里已经落盘的容量审计文件（只写一次）。"""
    folder = Path(root) / OUT_DIR
    return sorted(name for name in ("capacity_audit.md", "capacity_audit.json") if (folder / name).is_file())


def write_capacity_outputs(root: Path, audit: Mapping[str, Any]) -> list[Path]:
    """Track 4 的容量审计落盘到阶段三十的产出目录（只写一次；渲染复用阶段二十六的同一函数，口径 K30-18）。"""
    path = root / OUT_DIR
    existing = [name for name in ("capacity_audit.md", "capacity_audit.json") if (path / name).exists()]
    if existing:
        raise FileExistsError(f"{OUT_DIR} 里已经有 {existing}：容量审计只写一次")
    path.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, text in (
        ("capacity_audit.md", "\n".join([f"# 阶段三十 Track 4 · 资金容量与市场冲击审计 · `{audit['run_id']}`", ""] + c26.render_capacity_markdown(audit, title=False)) + "\n"),
        ("capacity_audit.json", json.dumps(ec.jsonable(audit), ensure_ascii=False, indent=1) + "\n"),
    ):
        target = path / name
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written
