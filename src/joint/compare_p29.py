"""【联合层 · 阶段二十九】横向对比与 Track 4 的条件场（docs/PHASE29_REGISTER.md 第 3.5 节、第 5 节、口径 K29-20 ~ K29-23）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* Track 2：四场纯规则宏观 / 衍生品择时支柱 D 的 5 年成绩与相关性矩阵（``reports/macro_timing/phase29_macro/``）；
* Track 3：四场跨体制组合层杠铃 / TradFi 压力防御的 5 年三段对照（``reports/portfolio/phase29_barbell/``）；
* Track 4A：独立 AI 线三候选（两个零重训格 + 一场 40 维 LightGBM 训练场）的登记核对与 ``K_AI29``（``reports/indep_ai/phase29_b3/``）；
* Track 4B：条件触发的经典双窗 ``Q_v3``（``reports/joint/p29_q3_*/``）、五条晋级门禁与 Track 4C 容量审计；
* 另报 Batch 3 数据审计摘要、配对 Bootstrap、第七项观察门槛（最新 DSR 试验池）。

Track 4 的条件触发只看三份 ``trigger.json`` 的机械判定：``Macro_best`` 存在 → ``p29_q3_macro``；``Barbell_best`` 存在 → ``p29_q3_barbell``；
``AI29_best`` 存在 → ``p29_q3_r1b3``；过线 ≥ 2 项 → ``p29_q3_full``；存在任一近期窗 ``Q_v3`` → ``p29_q3_best_mk`` 与 ``p29_q3_best_5y``。
未触发的不补跑、触发了的必须跑齐。入口 ``scripts/compare_phase29.py``；产出 ``reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}``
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
from ..judge import metrics as mt
from . import compare_p24 as c24
from ..portfolio import barbell as bb
from . import compare_p25 as c25
from . import compare_p26 as c26
from . import compare_p27 as c27
from . import quad_p24 as q24
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "OUT_DIR", "STAGE", "TEMPLATES", "MACRO_OUT", "BARBELL_OUT", "AI29_OUT", "BASE_TAG", "STRESS_TAG", "MAKER_TAG", "GROUPS", "RECENT",
    "JOINT_TAGS", "TAKER_TAGS", "LEVEL_TAGS", "WINDOWS", "SEGMENTS29", "BOOT", "POOL_UNTIL", "Q3_ALL", "CLASSIC_RECENT",
    "MACRO_RUNS", "BARBELL_RUNS", "AI29_PRIMARY", "AI29_COUNTERPART", "AI29_SOURCE",
    "build_p29_report", "capacity_existing", "capacity_object29", "config29", "joint_specs29", "make_config29", "p29_answers",
    "p29_decisions", "plan_state29", "q3_plan29", "render_p29_markdown", "write_capacity_outputs", "check_joint_run29", "check_ai_input29",
    "ai_inputs29", "regime_d29", "ai_view29", "trigger_consistency29", "sha256_of",
]

STAGE = "阶段二十九 跨市场正交数据源（Batch 3）、纯规则宏观 / 衍生品择时支柱 D、跨体制组合层杠铃、R1_B3 跨市场 Regime 缩放与 Q_v3 条件运行 · 横向对比"
OUT_DIR = "reports/joint/phase29_cross_market_orthogonal"
JOINT_DIR = "reports/joint"
TEMPLATES: dict[str, str] = {"recent": "configs/joint/p24_q_regd_10_net.yaml", "five_year": "configs/joint/p26_q_v2_5y.yaml"}
MACRO_OUT = "reports/macro_timing/phase29_macro"
BARBELL_OUT = "reports/portfolio/phase29_barbell"
AI29_OUT = ce.P29_OUT_DIR
BASE_TAG: str = c24.BASE_TAG
STRESS_TAG = "0.1500%"
MAKER_TAG: str = c25.MAKER_TAG
GROUPS: tuple[str, ...] = c25.GROUPS
RECENT: str = c25.RECENT
JOINT_TAGS: tuple[str, ...] = c24.JOINT_TAGS
TAKER_TAGS: tuple[str, ...] = c24.TAKER_TAGS
LEVEL_TAGS: tuple[str, ...] = c24.LEVEL_TAGS
WINDOWS: dict[str, dict[str, Any]] = c26.WINDOWS
SEGMENTS29: tuple[tuple[str, str, str, int], ...] = c26.SEGMENTS26
BOOT: dict[str, Any] = dict(c20.BOOT)
DSR_PASS = float(dsr.DSR_PASS)
POOL_UNTIL = "阶段二十九"
# Batch 3 审计的正交性表里面不是候选特征列的那些：重算进宏面板的两个 Batch 2 市场级列（只作参照）、数据层登记的诊断列与可得掩码列。
# 横向对比的「对 28 维同源特征的最大 |Spearman|」只在其余 30 个候选特征列里排名——诊断列 ``binance_btc_fund_24h`` 就是 28 维里的 ``fund_sum_24h``，
# 对它必然是 1.000，排进「前三」会读成 Batch 3 与旧特征完全共线（与 ``src/data_ext/batch3_features.py`` 的 DIAG_COLUMNS / AVAIL_FLAGS 逐项相同，见测试）。
B3_REFERENCE_COLUMNS: tuple[str, ...] = (
    "cb_btc_prem_z_168h", "eth_btc_dvol_spread",
    "btc_front_dte", "eth_front_dte", "btc_n_valid_contracts", "deribit_btc_interest_24h", "deribit_eth_interest_24h", "binance_btc_fund_24h",
    "defi_tvl_level", "dex_vol_level", "fred_vix_avail_ms",
    "fred_avail", "cm_avail", "funding_avail", "defillama_avail",
)
IDENTITY_TOL = 1e-9
NETTING_TOL = float(qp.NETTING_TOL)
METRIC_TOL = 1e-9
BASELINE_RECENT, BASELINE_RECENT_MK = "p24_q_regd_10_net", "p24_q_regd_10_net_mk"
BASELINE_5Y = "p26_q_v2_5y"
BASELINE_BOOK: dict[str, float] = dict(c27.BASELINE_BOOK)
ACCOUNT_KEYS: tuple[str, ...] = c27.ACCOUNT_KEYS
PILLAR_KEYS: tuple[str, ...] = c24.PILLAR_KEYS
NETTING_KEYS: tuple[str, ...] = c24.NETTING_KEYS
SPOT_COLLATERAL_CLASSIC = 0.0
# Track 4B 的六场条件运行（登记顺序）
Q3_MACRO, Q3_BARBELL, Q3_R1B3, Q3_FULL, Q3_MK, Q3_5Y = (
    "p29_q3_macro", "p29_q3_barbell", "p29_q3_r1b3", "p29_q3_full", "p29_q3_best_mk", "p29_q3_best_5y",
)
Q3_ALL: tuple[str, ...] = (Q3_MACRO, Q3_BARBELL, Q3_R1B3, Q3_FULL, Q3_MK, Q3_5Y)
CLASSIC_RECENT: tuple[str, ...] = (Q3_MACRO, Q3_BARBELL, Q3_R1B3, Q3_FULL)
Q3_LABELS: dict[str, str] = {
    Q3_MACRO: "宏观测支柱 D（macro_leg = Macro_best，0.50× 预算）",
    Q3_BARBELL: "规则腿换用 Barbell_best 的开关组合",
    Q3_R1B3: "AI 腿换用 AI29_best（1.00× 预算）",
    Q3_FULL: "全部过线升级模块合体",
    Q3_MK: "胜出候选的触价 Maker 核验",
    Q3_5Y: "胜出候选的 5 年窗",
}
# Track 2 / 3 的登记清单
MACRO_RUNS: tuple[str, ...] = ("p29_macro_liq_ls", "p29_macro_liq_lo", "p29_macro_deriv_curve", "p29_macro_hybrid_trend")
BARBELL_RUNS: tuple[str, ...] = bb.RUN_IDS
BASELINE_T3 = "p26_t3_5y"
AI29_PRIMARY = "0.0800%"
AI29_COUNTERPART: dict[str, str] = dict(ce.P29_COUNTERPART)
REGIME_D_RUN = ce.P25_REGIME_D_RUN  # 对照的参照：Phase 23 的 Top-20 24H REGIME_D 格
AI29_SOURCE: dict[str, str] = {
    "p29_ai_r1b3_24h": "p23_blend_base_v2_r1", "p29_ai_r1b3_mh7030": "p28_mh_24_168_7030", "p29_lgbm_b3_24h": "p29_lgbm_b3_24h",
}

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


def _trigger_path(root: Path, folder: str) -> Path:
    return root / folder / "trigger.json"


def _joint_landed(root: Path, run_id: str) -> bool:
    return (root / JOINT_DIR / run_id / "summary.json").is_file()


def _joint_median_sharpe(root: Path, run_id: str) -> float:
    summary = _load_json(root / JOINT_DIR / run_id / "summary.json")
    values = [float(summary["groups"][unit]["levels"][BASE_TAG]["metrics"]["sharpe"]) for unit in summary["groups"]]
    return float(statistics.median(values))


# --------------------------------------------------------------------------------------
# Track 4B：条件触发的机械清单与配置生成
# --------------------------------------------------------------------------------------
def q3_plan29(trigger: Mapping[str, Any], classic_landed: Sequence[str]) -> list[str]:
    """条件运行的机械清单（登记第 5 节）：三份 trigger.json 的三个胜出者各决定一场；过线 ≥ 2 项 → 合体场；
    存在任一近期窗 ``Q_v3``（已落盘的 ``CLASSIC_RECENT``）→ 胜出候选的触价 Maker 核验与 5 年窗。返回按登记顺序的去重清单。"""
    macro = trigger.get("macro_best") is not None
    barbell = trigger.get("barbell_best") is not None
    ai = trigger.get("AI29_best") is not None
    passed = [Q3_MACRO for gate in (macro,) if gate] + [Q3_BARBELL for gate in (barbell,) if gate] + [Q3_R1B3 for gate in (ai,) if gate]
    if sum(1 for gate in (macro, barbell, ai) if gate) >= 2:
        passed.append(Q3_FULL)
    any_recent = bool(classic_landed)
    want = {Q3_MACRO: macro, Q3_BARBELL: barbell, Q3_R1B3: ai, Q3_FULL: Q3_FULL in passed, Q3_MK: any_recent, Q3_5Y: any_recent}
    return [name for name in Q3_ALL if want[name]]


def best_classic_q3_29(recent_sharpes: Mapping[str, float | None]) -> str | None:
    """近期窗 Classic ``Q_v3`` 场里 ``0.08%`` 档跨组中位净夏普最高的一场（同分取登记顺序靠前；不含 ``_mk`` / ``_5y``）。"""
    order = [run_id for run_id in CLASSIC_RECENT if run_id in recent_sharpes and recent_sharpes[run_id] is not None]
    return max(order, key=lambda run_id: (recent_sharpes[run_id], -order.index(run_id))) if order else None


def plan_state29(root: Path) -> dict[str, Any]:
    """只读的触发清单：三份 trigger.json 的三个胜出者、已落盘的 ``p29_q3_*``、近期窗 Classic 的胜出者、每一场条件运行的状态。"""
    paths = {
        "macro": _trigger_path(root, MACRO_OUT), "barbell": _trigger_path(root, BARBELL_OUT), "ai": _trigger_path(root, AI29_OUT),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{label} 的触发判定还没有落盘（{path.as_posix()}）：Track 4 只在三份 trigger.json 写出之后判定")
    macro, barbell, ai = (_load_json(paths[key]) for key in ("macro", "barbell", "ai"))
    trigger = {
        "macro_best": macro.get("macro_best"), "barbell_best": barbell.get("barbell_best"),
        "AI29_best": (ai.get("AI29_best") or {}).get("candidate"),
    }
    landed = sorted(item.name for item in (root / JOINT_DIR).glob("p29_q3_*") if item.is_dir() and _joint_landed(root, item.name))
    stale = sorted(item.name for item in (root / JOINT_DIR).glob("p29_q3_*") if item.is_dir() and not _joint_landed(root, item.name))
    classic = [run_id for run_id in CLASSIC_RECENT if run_id in landed]
    sharpes = {run_id: _joint_median_sharpe(root, run_id) for run_id in classic}
    best = best_classic_q3_29(sharpes)
    plan = q3_plan29(trigger, classic)

    def status(name: str) -> str:
        if name not in plan:
            return "not_triggered"
        if name in landed:
            return "landed"
        return "configured" if (root / "configs/joint" / f"{name}.yaml").is_file() else "pending"

    return {
        "trigger": trigger, "landed": landed, "stale": stale, "classic": classic, "sharpes": sharpes, "best": best, "plan": plan,
        "status": {name: status(name) for name in Q3_ALL}, "macro": macro, "barbell": barbell, "ai": ai,
    }


def _barbell_switches(root: Path, state: Mapping[str, Any]) -> dict[str, Any]:
    """``Barbell_best`` 对应的三个开关（读 ``reports/portfolio/phase29_barbell/trigger.json`` 里那场的 ``switches``）。"""
    best = state["barbell"].get("barbell_best")
    if best is None:
        raise SystemExit(f"{Q3_BARBELL} 触发了，但 trigger.json 里没有 barbell_best")
    runs = state["barbell"].get("runs") or {}
    block = runs.get(best)
    if not block or not block.get("switches"):
        raise SystemExit(f"barbell trigger.json 里没有 {best} 的 switches 登记")
    return dict(block["switches"])


def _ai_section29(root: Path, state: Mapping[str, Any]) -> dict[str, Any]:
    """``AI29_best`` → 联合配置的 ``ai`` 段（口径 K29-20）：格 → 源运行的组级预测 + 格的覆写键；训练场 → ``outputs/<运行名>/predictions_g*.parquet``。

    阶段二十九只登记了两类胜出者：零重训格（预测源是另一个已入库运行，规则 = 预测来源的 trading 段 + 格的覆写键）与训练场（预测源就是它自己，
    规则 = 它的配置 trading 段）。本模块按胜出者的 ``kind`` 机械拼装（与阶段二十八 ai_section28 同一口径）。"""
    winner = state["trigger"].get("AI29_best")
    if winner is None:
        raise SystemExit(f"{Q3_R1B3} 触发了，但 trigger.json 里没有 AI29_best")
    kind = "run" if winner == ce.P29_TRAIN_RUN else "cell"
    folder = ce.P29_RUNS_DIR if kind == "cell" else ce.P29_TRAIN_FOLDER
    summary = _load_json(root / folder / winner / "summary.json")
    if kind == "cell":
        source_run = str(summary.get("prediction_run") or "")
        if not source_run:
            raise SystemExit(f"{winner} 的汇总里没有 prediction_run（零重训格的预测源）")
        source = f"outputs/{source_run}"
        source_cfg_path = root / "configs/indep_ai" / f"{source_run}.yaml"
        if not source_cfg_path.is_file():
            raise SystemExit(f"预测源 {source_run} 的配置不存在：{source_cfg_path.as_posix()}")
        source_cfg = _load_yaml(root, f"configs/indep_ai/{source_run}.yaml")
        rules = dict(summary.get("rules") or {})
    else:
        source = f"outputs/{winner}"
        source_cfg = _load_yaml(root, f"configs/indep_ai/{winner}.yaml")
        rules = dict(source_cfg.get("trading") or {})
    source_dir = root / source
    for rep in ("g1", "g2", "g3"):
        if not (source_dir / f"predictions_{rep}.parquet").is_file():
            raise FileNotFoundError(f"{winner} 的预测源 {source} 缺少 predictions_{rep}.parquet")
    tpl = _load_yaml(root, TEMPLATES["recent"])["ai"]
    source_snapshot = root / source / "config_snapshot.yaml"
    doc = yaml.safe_load(source_snapshot.read_text(encoding="utf-8")) if source_snapshot.is_file() else {"config": source_cfg}
    cfg = doc.get("config", source_cfg) if isinstance(doc, dict) and "config" in doc else source_cfg
    keys = ("run", "data", "universe", "folds", "window", "model")
    section: dict[str, Any] = {key: copy.deepcopy(cfg[key]) for key in keys if key in cfg}
    for key in ("cost", "diagnostics"):
        if key in cfg:
            section[key] = copy.deepcopy(cfg[key])
    trading = {key: value for key, value in (cfg.get("trading") or {}).items() if key != "execution_watch"}
    if kind == "cell":
        for key in ("resize_fraction", "regime_scale_mode", "regime_defillama_lag"):
            value = rules.get(key)
            if value is not None and value != "off" and not (key == "regime_defillama_lag" and int(value) == 1):
                trading[key] = value
    section["trading"] = trading
    section["run"] = {**section["run"], "name": source_run if kind == "cell" else winner}
    section["data"] = {**section["data"], "start": tpl["data"]["start"]}
    section["folds"] = {**section["folds"], "fit_start": tpl["folds"]["fit_start"], "oos_start": tpl["folds"]["oos_start"], "n_folds": tpl["folds"]["n_folds"]}
    return {
        "enabled": True, "reuse_preds": [source], "group_preds_mode": True,
        "reuse_preds_sha256": {rep: sha256_of(source_dir / f"predictions_{rep}.parquet") for rep in ("g1", "g2", "g3")},
        **section,
    }


def _with_classic(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg["carry"]["account"]["spot_collateral_ratio"] = SPOT_COLLATERAL_CLASSIC
    return cfg


def config29(root: Path, name: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """一场条件运行的完整配置（内存里；常数只来自模板、三份 trigger.json 与预测源）。"""
    if name == Q3_BARBELL:
        cfg = _with_classic(_load_yaml(root, TEMPLATES["recent"]))
        cfg.pop("extra_ai_legs", None)
        switches = _barbell_switches(root, state)
        portfolio = cfg.setdefault("portfolio", {"s_vol_source": "account"})
        portfolio["cta_inverse_r_scale"] = bool(switches.get("cta_inverse_r_scale", False))
        if switches.get("oi_dvol_gate_min_pct") is not None:
            portfolio["oi_dvol_gate_min_pct"] = float(switches["oi_dvol_gate_min_pct"])
        portfolio["tradfi_guard"] = bool(switches.get("tradfi_guard", False))
        if portfolio["tradfi_guard"]:
            portfolio["batch3_market_panel"] = "outputs/p29_dev_batch3_panel/macro_1h.parquet"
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
    elif name in (Q3_MACRO, Q3_R1B3, Q3_FULL):
        raise SystemExit(f"{name} 在阶段二十九本轮没有触发（条件场只在相应门槛过线时才实现与生成）")
    else:
        raise SystemExit(f"未登记的条件场 {name}")
    cfg["run"]["name"] = name
    return cfg


def make_config29(root: Path, name: str, state: Mapping[str, Any]) -> Path:
    """为触发了、但还没有配置的条件场生成 ``configs/joint/<名>.yaml``（只生成不存在的）。"""
    path = root / "configs/joint" / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"拒绝覆盖已存在的配置：{path.as_posix()}")
    cfg = config29(root, name, state)
    macro = state["trigger"].get("macro_best") or "无"
    barbell = state["trigger"].get("barbell_best") or "无"
    ai = state["trigger"].get("AI29_best") or "无"
    header = (
        f"crypto_xs_quant — 阶段二十九 Track 4B · 条件联合运行 · {name}\n"
        f"登记：docs/PHASE29_REGISTER.md 第 3.5 节 / 第 5 节、口径 K29-20；由 scripts/run_phase29_track4.py --make-configs 按三份 trigger.json 机械生成\n"
        f"（Macro_best = {macro}、Barbell_best = {barbell}、AI29_best = {ai}；{Q3_LABELS[name]}）。全部 Classic（spot_collateral_ratio 0.0）、内部轧差、盘后全永续腿保证金警戒；不做任何调参。\n"
        f"2026-06-01 起封存，一个字节都不读。\n"
        f"运行（串行、只跑一次；--no-stress）：uv run python scripts/run_phase12a_quad.py --config configs/joint/{name}.yaml --run-id {name} --no-stress\n"
    )
    path.write_text("# " + header.strip("\n").replace("\n", "\n# ") + "\n" + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8", newline="\n")
    return path


# --------------------------------------------------------------------------------------
# Track 4：联合运行的登记核对
# --------------------------------------------------------------------------------------
def _spec_from_config(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    window = "five_year" if name == Q3_5Y else "recent"
    trading = cfg["ai"]["trading"]
    portfolio = cfg.get("portfolio") or {}
    return {
        "window": window, "label": Q3_LABELS[name],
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
        "config": copy.deepcopy(dict(cfg)),
    }


def joint_specs29(root: Path, state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """每一场已落盘的阶段二十九联合运行的登记（由 :func:`config29` 机械导出：窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / 杠铃开关 / Classic / 完整配置）。"""
    return {name: _spec_from_config(config29(root, name, state), name) for name in state["landed"]}


def check_joint_run29(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场阶段二十九联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 窗口与折号、AI 源与规则、预算档、轧差与 Maker 模型的披露、
    配置快照与登记生成的配置逐键相同、保证金警戒、规则腿杠铃开关（快照 resolved.portfolio 与汇总 regime_overlay 的 barbell 块）、逐组逐档的
    指标重算 / 四支柱恒等式 / 轧差恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    window_spec = WINDOWS[str(spec["window"])]
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P29 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十九联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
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
    want_barbell = dict(spec["barbell"])
    rp = resolved.get("portfolio") or {}
    overlay = summary.get("regime_overlay") or {}
    if not any(value for value in want_barbell.values()):
        if overlay or rp.get("cta_inverse_r_scale") or rp.get("oi_dvol_gate_min_pct") is not None or rp.get("tradfi_guard"):
            raise ValueError(f"{label} 没有登记任何杠铃开关，但汇总 / 快照里出现了 regime_overlay 或开关")
    else:
        if not overlay:
            raise ValueError(f"{label} 登记了杠铃开关 {want_barbell}，但汇总没有 regime_overlay 登记块")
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
        "maker": spec["maker"], "n_days": int(window["n_days"]), "window": str(spec["window"]), "barbell": want_barbell,
        "spot_collateral_ratio": spec["spot_collateral"], "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"),
    }


# --------------------------------------------------------------------------------------
# Track 4A：独立 AI 线三候选的登记核对（K_AI29）
# --------------------------------------------------------------------------------------
def _items29(matrix: Mapping[str, Any], listed: str) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): dict(item) for item in matrix[ce.P29_AI_SECTION][listed]}


def _tier_ok(tier: Mapping[str, Any], entry: float, exit_: float, deadband: float) -> bool:
    return (float(tier["entry"]), float(tier["exit"]), float(tier["deadband"])) == (float(entry), float(exit_), float(deadband))


def check_ai_input29(root: Path, name: str, kind: str, folder: str, matrix: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一个 Track 4A 候选（两个零重训格 + 一场 40 维 LightGBM 训练场）的登记核对（任何一项不符即报错）：窗口 / 阶段、集成组与成本档、
    逐档指标重算、账务恒等式、封存核验记录，另核配置快照里的登记键（strict_v2 / 统一 P0 基线 / execution_watch / db03 执行档 / D 路径 /
    R1_B3 / 特征组 / 项种子分组）。"""
    label = f"{'格' if kind == 'cell' else '运行'} {name}"
    summary = ce.p28_load_candidate(root, name, kind, folder)
    window = summary["window"]
    if summary.get("stage") != ce.P29_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P29_STAGE!r}")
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
    flat = c20._flat(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["config"])
    model = summary.get("model") or {}
    want: dict[str, Any] = {
        "model.params.boundary_version": "strict_v2", "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT,
        "run.ensemble_groups": c23.ENSEMBLE, **{f"trading.{key}": True for key in c22.P0_SWITCHES}, "trading.execution_watch": True,
    }
    entry, exit_, deadband = (float(c23.TIER_DB03[0]), float(c23.TIER_DB03[1]), float(c23.TIER_DB03[2]))
    mode = None
    tier = None
    if kind == "cell":
        spec = _items29(matrix, "track4a_ai_runs")[name]
        source = str(summary["prediction_run"]).replace("\\", "/").rsplit("/", 1)[-1]
        rules_source = str(summary["rules_source"]).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".yaml")
        regime_mode = str(spec["regime_mode"])
        want.update({"run.name": ce.P29_RULES_CONFIG.rsplit("/", 1)[-1].removesuffix(".yaml"), "window.hold_hours": 24, "folds.purge_hours": 24, "window.label_clip": 0.25,
                     "trading.entry_thresh": entry, "trading.exit_thresh": exit_, "trading.rebalance_deadband": deadband})
        for attribute, value in (("path", "D"), ("mode", regime_mode), ("defillama_lag", 1), ("stride", 1), ("signal_mode", "cs_demean"), ("hold_hours", 24)):
            if summary.get(attribute) != value:
                raise ValueError(f"{label} 汇总的 {attribute} 是 {summary.get(attribute)!r}，登记是 {value!r}")
        if not _tier_ok(summary["tier"], entry, exit_, deadband):
            raise ValueError(f"{label} 的执行档 {summary['tier']!r} 不是登记的 db03")
        switches, rules = summary["switches"], summary.get("rules") or {}
        if not all(switches.get(key) is True for key in c22.P0_SWITCHES) or switches.get("signal_mode") != "cs_demean" or switches.get("weight_state_mode") != "mtm":
            raise ValueError(f"{label} 没有显式打开统一 P0 执行基线（或交易映射不是登记的）：{switches}")
        if float(rules.get("resize_fraction") or 0.0) != float(spec["resize_fraction"]) or rules.get("regime_scale_mode") != regime_mode or int(rules.get("regime_defillama_lag") or 0) != 1:
            raise ValueError(f"{label} 的 D 路径 / R1_B3 规则与登记不符：{ {key: rules.get(key) for key in ce.P29_OVERRIDDEN_RULE_KEYS} }")
        if source != str(spec["source"]).replace("\\", "/").rsplit("/", 1)[-1] or summary.get("track") != ce.P29_TRACK or rules_source != ce.P29_RULES_CONFIG.rsplit("/", 1)[-1].removesuffix(".yaml"):
            raise ValueError(f"{label} 的轨道 / 规则来源 / 预测源 {summary.get('track')!r} / {rules_source!r} / {source!r} 与登记不符")
        regime = summary.get("regime") or {}
        if str(regime.get("code")) != "R1_B3" or int(regime.get("defillama_lag") or 0) != 1:
            raise ValueError(f"{label} 的 Regime 登记不是 R1_B3：{regime.get('code')!r}")
        tier = {"entry": float(summary["tier"]["entry"]), "exit": float(summary["tier"]["exit"]), "deadband": float(summary["tier"]["deadband"])}
        mode = regime_mode
    else:
        run_spec = _items29(matrix, "track4a_ai_runs")[name]
        want.update({"run.name": name, "model.kind": "lgbm", "diagnostics.training_curves": True, "run.fold_cache": True,
                     "window.hold_hours": int(run_spec["hold_hours"]), "folds.purge_hours": int(run_spec["purge_hours"]), "window.label_clip": 0.25,
                     "window.batch2_feature_groups": ["pack_p", "pack_m", "b3_core"],
                     "trading.entry_thresh": float(run_spec["entry_thresh"]), "trading.exit_thresh": float(run_spec["exit_thresh"]), "trading.rebalance_deadband": deadband})
        if model.get("kind") != "lgbm" or int(model.get("n_features") or 0) != 40:
            raise ValueError(f"{label} 的模型 {model.get('kind')!r} / 特征维数 {model.get('n_features')} 不是登记的 lgbm / 40")
        tier = {"entry": float(run_spec["entry_thresh"]), "exit": float(run_spec["exit_thresh"]), "deadband": deadband}
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    return {
        "identity": identity, "n_verified": verified, "kind": kind, "folder": folder,
        "source": str(summary.get("prediction_run") or summary.get("run_id") or name),
        "elapsed_sec": summary.get("elapsed_sec"), "model_kind": model.get("kind") if isinstance(model, dict) else None,
        "n_features": model.get("n_features") if isinstance(model, dict) else None, "tier": tier, "mode": mode,
    }


def ai_view29(summary: Mapping[str, Any], tag: str, root: Path, t3_daily: tuple[list[str], list[float]] | None) -> dict[str, Any]:
    """一个 Track 4A 候选在某一档的只读视图（跨集成组中位数与逐组读数；K_AI29 的读数与两个相关也在这里算）。"""
    corr_t3, overlap = ce.p28_abs_corr_vs_t3(summary, tag, t3_daily)
    sharpes = ce._p25_sharpes(summary, tag)
    return {
        "groups": list(ce._p25_units(summary)), "group_sharpes": dict(zip(ce._p25_units(summary), sharpes, strict=True)),
        "sharpe": ce.p25_median_sharpe(summary, tag), "seed_range": max(sharpes) - min(sharpes),
        "ann_return": float(np.median([float(block["levels"][tag]["metrics"]["ann_return"]) for block in ce._p25_units(summary).values()])),
        "max_drawdown": ce.p25_median_mdd(summary, tag), "ann_turnover": ce.p25_turnover(summary, tag),
        "recent10_sharpe": ce.p25_recent_sharpe(summary, tag, start=ce.P29_RECENT_START),
        "abs_corr_vs_t3": corr_t3, "abs_corr_vs_regime_d": ce.p25_abs_corr_vs_regime_d(root, summary, tag), "t3_overlap_days": overlap,
    }


def trigger_consistency29(landed: Mapping[str, Any] | None, recomputed: Mapping[str, Any]) -> dict[str, Any]:
    """落盘的 ``trigger.json`` 与按落盘汇总重算的 K_AI29 判定逐项比对（阈值、过线数、逐候选六项与读数、AI29_best、T3 参照状态）。"""
    checks: dict[str, bool] = {}
    diffs: list[str] = []
    if not isinstance(landed, Mapping):
        return {"consistent": False, "checks": {"landed": False}, "diff": ["trigger.json 不存在或不是映射"]}
    checks["thresholds"] = landed.get("thresholds") == recomputed.get("thresholds")
    checks["n_passed"] = landed.get("n_passed") == recomputed["n_passed"] and landed.get("n_candidates") == recomputed["n_candidates"]
    checks["AI29_best"] = (landed.get("AI29_best") or {}).get("candidate") == (recomputed.get("AI29_best") or {}).get("candidate") if landed.get("AI29_best") or recomputed.get("AI29_best") else True
    landed_c, recomputed_c = landed.get("candidates") or {}, recomputed["candidates"]
    checks["candidates"] = set(landed_c) == set(recomputed_c)
    if checks["candidates"]:
        for name, item in recomputed_c.items():
            other = landed_c[name]
            if other.get("checks") != item["checks"] or other.get("passed") != item["passed"]:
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


def ai_inputs29(root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """独立 AI 线：3 个候选的登记核对、K_AI29 的重算与落盘判定的逐项核对、各档视图与配对 Bootstrap 用的逐组日收益。"""
    trigger = ce.p29_ai29_trigger(root, matrix, t3_daily, t3_evidence)
    order = ce.p29_candidate_order(matrix)
    landed = _load_json(root / AI29_OUT / ce.P29_TRIGGER_FILE)
    consistency = trigger_consistency29(landed, trigger)
    checks = {name: check_ai_input29(root, name, kind, folder, matrix, seals) for name, kind, folder in order}
    summaries = {name: ce.p28_load_candidate(root, name, kind, folder) for name, kind, folder in order}
    views = {tag: {name: ai_view29(summary, tag, root, t3_daily) for name, summary in summaries.items()} for tag in JOINT_TAGS}
    daily = {tag: {name: {"groups": views[tag][name]["groups"], "daily": ce.p25_daily(summary, tag)} for name, summary in summaries.items()} for tag in JOINT_TAGS}
    return {"trigger": trigger, "landed_trigger": consistency, "checks": checks, "order": [list(item) for item in order], "views": views, "daily": daily,
            "summaries": summaries, "t3_reference": trigger["t3_reference"], "out_dir": AI29_OUT}


def regime_d29(root: Path, seals: list[dict[str, Any]]) -> dict[str, Any]:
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
    return {"run": REGIME_D_RUN, "identity": identity, "summary": summary, "views": {tag: ai_view29(summary, tag, root, None) for tag in JOINT_TAGS},
            "daily": {tag: {"groups": units, "daily": ce.p25_daily(summary, tag)} for tag in JOINT_TAGS}}


# --------------------------------------------------------------------------------------
# Track 2 / Track 3：读入与核对（落盘触发判定与重算逐项比对）
# --------------------------------------------------------------------------------------
BARBELL_TAGS = ("0.0800%", "0.1500%", "maker")
BARBELL_SWITCH_KEYS = ("cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard")
CHECK_NAMES = {
    "sharpe_008": "① 0.08% 档中位 > 1.644 且严格高于对照", "sharpe_015": "② 0.15% 档中位 ≥ 1.47",
    "recent10_sharpe_008": "③ 近 10 折 ≥ 2.00", "ann_turnover": "④ 年化单边换手 ≤ 60×", "seed_range": "⑤ 种子组极差 ≤ 0.25",
    "abs_corr_vs_t3": "⑥ |ρ| T3 ≤ 0.15",
}
MACRO_GATE_KEYS = ("min_sharpe_008_5y", "min_sharpe_008_recent", "max_drawdown_5y", "min_sharpe_015_5y", "max_ann_turnover", "max_abs_corr_vs_regime_d", "max_abs_corr_vs_t3_5y")


def _load_macro_runs(root: Path, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 2 的四场汇总（含 5 年三段指标、5 档 + Maker、6 相位、FRED T−3）、落盘触发判定与逐场核对。"""
    summaries: dict[str, dict[str, Any]] = {}
    tags = [str(tag) for tag in ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")]
    for run_id in MACRO_RUNS:
        path = root / MACRO_OUT / "runs" / run_id / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"缺少 Track 2 的 {run_id} 汇总：{path.as_posix()}")
        summary = _load_json(path)
        if summary.get("stage") != "阶段二十九 Track 2：纯规则宏观 / 衍生品择时支柱 D（纯开发窗 2021-03 ~ 2026-05）":
            raise ValueError(f"Track 2 的 {run_id} 阶段标注不是阶段二十九 Track 2")
        window = summary["window"]
        if c22._day(window["start"]) != c9.P13_DEV_START or c22._day(window["end"]) != c9.P13_DEV_END:
            raise ValueError(f"Track 2 的 {run_id} 窗口 {window['start']} ~ {window['end']} 不是登记的 5 年窗")
        levels = summary["levels"]
        if [str(tag) for tag in levels] != tags or str(summary["cost"]["base_tag"]) != BASE_TAG:
            raise ValueError(f"Track 2 的 {run_id} 成本档 {list(levels)} 不是登记的 {tags}")
        series = []
        for tag in tags:
            block = levels[tag]
            if float(block.get("identity_error") or 0.0) > 1e-12:
                raise ValueError(f"Track 2 的 {run_id} {tag} 档账务恒等式误差超过 1e-12")
            again = c22.recomputed_metrics(block["daily_returns"])
            for key, value in again.items():
                if key in block["metrics"] and abs(float(block["metrics"][key]) - value) > c22.METRIC_TOL:
                    raise ValueError(f"Track 2 的 {run_id} {tag} 档 {key} 与日收益重算的不一致")
            series.append((f"{run_id} 的 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return")))
        seals.append(c22._seal_record(f"Track 2 {run_id}", window["end"], series))
        summaries[run_id] = summary
    trigger = _load_json(root / MACRO_OUT / "trigger.json")
    if dict(trigger.get("gate") or {}) != {key: float(v) for key, v in _macro_gate_from_matrix(root).items()}:
        raise ValueError(f"Track 2 触发判定的门槛与矩阵登记不同：{trigger.get('gate')}")
    # 落盘判定与重算逐项比对（逐场的 conditions / n_passed / passed / correlations）
    for run_id, summary in summaries.items():
        landed = (trigger.get("runs") or {}).get(run_id) or {}
        base = summary["levels"][BASE_TAG]
        rec = c22.recomputed_metrics(base["daily_returns"])
        if abs(float(landed.get("sharpe_008_5y") or 0.0) - rec["sharpe"]) > 1e-12:
            raise ValueError(f"Track 2 的 {run_id} 落盘触发判定的 0.08% 净夏普与汇总重算不一致")
        if landed.get("n_passed") != sum(1 for ok in landed.get("conditions", {}).values() if ok):
            raise ValueError(f"Track 2 的 {run_id} 落盘触发判定的过线数与逐条条件不一致")
        if summary["strategy"]["mode"] not in ("liq_long_short", "liq_long_only", "deriv_long_short", "hybrid_macro_trend"):
            raise ValueError(f"Track 2 的 {run_id} 策略模式未登记：{summary['strategy']['mode']!r}")
    best = trigger.get("macro_best")
    passers = [run_id for run_id in MACRO_RUNS if ((trigger.get("runs") or {}).get(run_id) or {}).get("passed")]
    expected_best = max(passers, key=lambda run_id: (float(trigger["runs"][run_id]["sharpe_008_5y"]), run_id)) if passers else None
    if best != expected_best:
        raise ValueError(f"Track 2 的 Macro_best {best!r} 不是过线者里 0.08% 净夏普最高的一场（重算 {expected_best!r}）")
    return {"summaries": summaries, "trigger": trigger, "best": best}


def _macro_gate_from_matrix(root: Path) -> dict[str, float]:
    matrix = yaml.safe_load((root / "docs/phase29_matrix.yaml").read_text(encoding="utf-8"))
    return {key: float(value) for key, value in matrix["track2_macro_timing_pillar"]["pass_gate_k_macro29"].items()}


def _load_barbell_runs(root: Path, seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 3 的四场 5 年回测（逐日净值重算三段指标）+ 落盘触发判定核对（基线与候选的读数逐项）。"""
    trigger = _load_json(root / BARBELL_OUT / "trigger.json")
    if dict(trigger.get("gate") or {}) != bb.GATE:
        raise ValueError("Track 3 触发判定的门槛与登记常数不同")
    matrix = yaml.safe_load((root / "docs/phase29_matrix.yaml").read_text(encoding="utf-8"))
    if dict(trigger["gate"]) != matrix["track3_cross_regime_barbell"]["pass_gate_k_barbell29"]:
        raise ValueError("Track 3 触发判定的门槛与矩阵不同")
    matrix_runs = {str(item["id"]): item for item in matrix["track3_cross_regime_barbell"]["mandatory_runs"]}
    if list(BARBELL_RUNS) != list(matrix_runs):
        raise ValueError(f"Track 3 的运行 {list(BARBELL_RUNS)} 不是矩阵的 mandatory_runs")
    views: dict[str, dict[str, Any]] = {}
    all_daily: dict[str, Any] = {}
    series = []
    for run_id in (bb.BASELINE, *BARBELL_RUNS):
        report_dir = root / "reports/portfolio" / run_id if run_id == bb.BASELINE else root / BARBELL_OUT / "runs" / run_id  # 基线是阶段二十六的入库运行，不在本阶段的 runs/ 下
        _load_json(report_dir / "summary.json")
        nav_path = root / "outputs" / run_id / "daily_nav.csv"
        nav = bb.load_nav(nav_path, initial_equity=bb.initial_equity_of(report_dir / "config_snapshot.yaml"))
        views[run_id] = bb.views_by_segment(nav)
        all_daily[run_id] = nav
        for tag in TAKER_TAGS:
            dates, returns = nav[tag]
            series.append((f"{run_id} 的 {tag} 档", dates, returns, float(np.prod(1.0 + np.asarray(returns, dtype=float)) - 1.0)))
    seals.append(c22._seal_record("Track 3 的 4 场 5 年回测（基线 + 四候选的逐日净值）", f"{views[bb.BASELINE][BASE_TAG]['full_5y']['end']}T23:00:00+00:00", series))
    # 落盘触发判定与重算逐项比对
    baseline_recomputed = trigger.get("baseline_recomputed") or {}
    base_views = views[bb.BASELINE]
    recomputed_base = {
        "beat_base_early_sharpe_008": base_views[BASE_TAG]["early_era"]["sharpe"],
        "beat_base_recent_sharpe_008": base_views[BASE_TAG]["recent_era"]["sharpe"],
        "beat_base_015_5y": base_views[STRESS_TAG]["full_5y"]["sharpe"],
        "mdd_target": abs(float(base_views[BASE_TAG]["full_5y"]["max_drawdown"])),
    }
    for key, value in recomputed_base.items():
        if value is None or abs(float(value) - float(baseline_recomputed[key])) > 1e-12:
            raise ValueError(f"Track 3 基线重算的 {key} = {value!r} 与落盘触发判定的 {baseline_recomputed.get(key)!r} 不一致")
    if abs(float(base_views[BASE_TAG]["full_5y"]["sharpe"]) - float(trigger["baseline_views"][BASE_TAG]["full_5y"]["sharpe"])) > 1e-12:
        raise ValueError("Track 3 的基线段指标与落盘触发判定不同")
    for run_id in BARBELL_RUNS:
        landed = trigger["runs"][run_id]
        if dict(landed.get("switches") or {}) != dict(bb.RUNS[run_id]):
            raise ValueError(f"Track 3 的 {run_id} 落盘开关 {landed.get('switches')} 不是登记的 {bb.RUNS[run_id]}")
        again = bb.evaluate_gate(views[run_id], baseline_calmar=base_views[BASE_TAG]["full_5y"]["calmar"])
        if again["conditions"] != landed["conditions"] or again["n_passed"] != landed["n_passed"] or again["passed"] != landed["passed"]:
            raise ValueError(f"Track 3 的 {run_id} 落盘触发判定与按逐日净值重算的不一致")
        landed_seg = landed["segments"][BASE_TAG]
        for span in ("early_era", "recent_era", "full_5y"):
            if abs(float(landed_seg[span]["sharpe"]) - float(views[run_id][BASE_TAG][span]["sharpe"])) > 1e-12:
                raise ValueError(f"Track 3 的 {run_id} {span} 净夏普与逐日净值重算不一致")
    passers = [run_id for run_id in BARBELL_RUNS if trigger["runs"][run_id]["passed"]]
    best = trigger.get("barbell_best")
    expected = max(passers, key=lambda run_id: (float(trigger["runs"][run_id]["sharpe_008_full_5y"]), run_id)) if passers else None
    if best != expected:
        raise ValueError(f"Track 3 的 Barbell_best {best!r} 不是过线者里 5 年 0.08% 净夏普最高的一场（重算 {expected!r}）")
    return {
        "trigger": trigger, "views": views, "daily": all_daily, "best": best, "baseline": bb.BASELINE,
        "segments": {run_id: {tag: views[run_id][tag] for tag in ("0.0800%", "0.1500%", "maker")} for run_id in (bb.BASELINE, *BARBELL_RUNS)},
    }


def _b3_ranked(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Batch 3 候选特征列按对 28 维同源特征的最大 |Spearman| 降序（``B3_REFERENCE_COLUMNS`` 里的参照列不参与；没有有限值的行不排；同值按列名）。"""
    return sorted(
        (row for row in rows if row["column"] not in B3_REFERENCE_COLUMNS and row.get("max_abs_rho_vs_28") is not None),
        key=lambda row: (-abs(float(row["max_abs_rho_vs_28"])), str(row["column"])),
    )


def _load_batch3_audit(root: Path) -> dict[str, Any]:
    path = root / "reports/data_ext/batch3_audit.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 Batch 3 审计：{path.as_posix()}")
    audit = _load_json(path)
    if audit.get("degraded"):
        raise ValueError(f"Batch 3 审计登记了降级源：{audit['degraded']}")
    if int(audit.get("panel", {}).get("n_rows") or 0) != 56_232:
        raise ValueError(f"Batch 3 面板行数 {audit.get('panel', {}).get('n_rows')} 不是登记的 56,232")
    return audit


# --------------------------------------------------------------------------------------
# 横向对比：读入与核对 → 首页四问（``comparison.md`` / ``comparison.json``）
# --------------------------------------------------------------------------------------
def build_p29_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None, seals: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十九横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    三份 trigger.json 落盘的与重算逐项比对；条件触发的联合运行未触发却落了盘、达触发却没有跑齐，都拒绝。``scan`` 缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c24.boot_settings(boot)
    matrix = ce.p29_load_matrix(root)
    matrix_boot = matrix["promotion_gates_q_v3_dev_only"].get("bootstrap") or {}
    if boot is None and (
        (int(matrix_boot.get("block_days", 0)), int(matrix_boot.get("resamples", 0)), int(matrix_boot.get("seed", 0))) != (settings["block_days"], settings["n_boot"], settings["seed"])
        or abs(float(matrix_boot.get("ci_level", 0.0)) - settings["confidence"]) > 1e-12
    ):
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")
    seals_list: list[dict[str, Any]] = list(seals or [])
    cache: dict[Any, Any] = {}

    batch3 = _load_batch3_audit(root)  # 只取数据事实；Batch 3 审计自己的 Gate 1 依据由 scripts/data_ext/audit_batch3.py 在同一份记录产出后重生成时写入，不进这里
    macro = _load_macro_runs(root, seals_list)
    barbell = _load_barbell_runs(root, seals_list)

    # Track 4A：三个候选的登记核对与 K_AI29（落盘判定与重算逐项比对）
    t3, t3_evidence = c23.rule_reference(root)
    t3_daily = None if t3 is None else (t3["dates"], t3["returns"])
    ai = ai_inputs29(root, matrix, t3_daily, t3_evidence, seals_list)
    if not ai["landed_trigger"]["consistent"]:
        raise ValueError(f"K_AI29 的落盘触发判定与按落盘汇总重算的不一致：{ai['landed_trigger']['diff'] or [key for key, ok in ai['landed_trigger']['checks'].items() if not ok]}")
    reference = regime_d29(root, seals_list)
    trigger = ai["trigger"]

    # Track 4B：条件触发（未触发却落盘、达触发未跑齐都拒绝）
    state = plan_state29(root)
    landed, plan = state["landed"], state["plan"]
    if sorted(set(landed) - set(plan)) or sorted(set(plan) - set(landed)):
        raise FileNotFoundError(f"Q_v3 联合运行的落盘与触发判定不符：已落盘 {landed}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）")
    specs = joint_specs29(root, state)
    expected24 = c24.joint_expectations(yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8")))
    matrix24_spec = {BASELINE_RECENT: expected24[BASELINE_RECENT], BASELINE_RECENT_MK: expected24[BASELINE_RECENT_MK]}
    references = [BASELINE_5Y]
    all_runs = [*matrix24_spec, *references, *specs]
    summaries = {run_id: _load_json(root / JOINT_DIR / run_id / "summary.json") for run_id in all_runs}
    joint_checks: dict[str, Any] = {run_id: c24.check_joint_run(root, run_id, matrix24_spec[run_id], summaries[run_id], seals_list) for run_id in matrix24_spec}
    # 5 年基线 p26_q_v2_5y：按阶段二十六的股权登记核对（复用其 spec 的窗口 / 规则 / 预算 / 轧差 / Maker）
    base26_spec = _baseline_5y_spec(root)
    joint_checks[BASELINE_5Y] = _check_joint_reference(root, BASELINE_5Y, base26_spec, summaries[BASELINE_5Y], seals_list)
    joint_checks.update({run_id: check_joint_run29(root, run_id, specs[run_id], summaries[run_id], seals_list) for run_id in specs})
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
            segments[tag] = c26.run_segments(by_tag[tag][run_id]["daily"], SEGMENTS29)
        five_year[run_id] = {"segments": segments, "slices": {name: c26.run_segments(by_tag[BASE_TAG][run_id]["daily"], [(name, start, end, 0)])[name] for name, start, end in c9.P13_CRASHES}}
        if int(c24._median([segments[BASE_TAG]["early_era"]["groups"][unit]["n_days"] for unit in GROUPS])) != int(SEGMENTS29[0][3]) or int(segments[BASE_TAG]["recent_era"]["n_days"]) != int(SEGMENTS29[1][3]):
            raise ValueError(f"{run_id} 的早期 / 近期段天数不是登记的 {SEGMENTS29[0][3]} / {SEGMENTS29[1][3]} 天")

    # 独立 AI 线的登记对照（规格书第 5 节；全部附配对 Bootstrap）：R1_B3 格 / 训练场对各自的 R0_DEF 对照
    ai_views = {tag: {**ai["daily"][tag], REGIME_D_RUN: reference["daily"][tag]} for tag in JOINT_TAGS}
    for cname, folder in ce.P29_COUNTERPART_FOLDER.items():
        cs = ce.p28_load_candidate(root, cname, "counterpart", folder)
        for tag in JOINT_TAGS:
            ai_views[tag][cname] = {"groups": list(ce._p25_units(cs)), "daily": ce.p25_daily(cs, tag)}
    ai_contrasts: dict[str, dict[str, float]] = {}  # 登记对照：每个候选对各自的 R0_DEF 对照（口径 K29-19 ① 的同一对照），登记顺序
    for name in ai["order"]:
        counterpart = AI29_COUNTERPART[name[0]]
        ai_contrasts[f"{name[0]} − {counterpart}"] = {name[0]: 1.0, counterpart: -1.0}
    ai_boot = {name: c26._contrast_entry(ai_views, weights, settings, JOINT_TAGS, cache, "ai_full") for name, weights in ai_contrasts.items()}

    # Track 4 的登记对照：近期窗 Q_v3 − Q_v2（基线 p24_q_regd_10_net）、触价 Maker 档、5 年窗三段
    recent_candidates = list(state["classic"])
    joint_contrasts: dict[str, dict[str, float]] = {f"{run_id} − {BASELINE_RECENT}（Q_v3 − Q_v2）": {run_id: 1.0, BASELINE_RECENT: -1.0} for run_id in recent_candidates}
    joint_boot = {name: c26._contrast_entry(by_tag, weights, settings, JOINT_TAGS, cache, "recent") for name, weights in joint_contrasts.items()}
    if best_q3 is not None and Q3_MK in specs:
        joint_contrasts[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}
        joint_boot[f"{Q3_MK} − {BASELINE_RECENT_MK}（仅 Maker 档）"] = c26._contrast_entry(by_tag, {Q3_MK: 1.0, BASELINE_RECENT_MK: -1.0}, settings, (MAKER_TAG,), cache, "recent_mk")
    early_end = SEGMENTS29[0][2]
    spans: dict[str, dict[str, dict[str, Any]]] = {
        "full_5y": {tag: {run_id: by_tag[tag][run_id] for run_id in five_runs} for tag in JOINT_TAGS},
        "early_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, end=early_end) for run_id in five_runs} for tag in JOINT_TAGS},
        "recent_era": {tag: {run_id: c26.joint_views26(summaries[run_id], tag, start=RECENT) for run_id in five_runs} for tag in JOINT_TAGS},
    }
    five_contrasts: dict[str, dict[str, float]] = {f"{Q3_5Y} − {BASELINE_5Y}": {Q3_5Y: 1.0, BASELINE_5Y: -1.0}} if Q3_5Y in summaries else {}
    bootstrap_five = {name: {span: c26._contrast_entry(spans[span], weights, settings, JOINT_TAGS, cache, span) for span in ("full_5y", "early_era", "recent_era")} for name, weights in five_contrasts.items()}

    # 封存核验：Batch 3 审计 + Track 2 四场 + Track 3 五场 + 3 个 AI 候选 + REGIME_D + 2 个基线 + 触发了的联合运行
    expected_seals = 1 + len(MACRO_RUNS) + 1 + 3 + 1 + 2 + len(specs)
    seal = c22.seal_verdict(seals_list, expected_seals)
    baseline_view = by_tag[BASE_TAG][BASELINE_RECENT]
    five_baseline_segments = five_year[BASELINE_5Y]["segments"][BASE_TAG]
    got_book = {
        "recent_sharpe_008": baseline_view["sharpe"], "recent_ann_return": baseline_view["ann_return"], "recent_mdd": abs(float(baseline_view["max_drawdown"])),
        "recent_sharpe_015": by_tag[STRESS_TAG][BASELINE_RECENT]["sharpe"], "recent_touch_maker_sharpe": by_tag[MAKER_TAG][BASELINE_RECENT_MK]["sharpe"],
        "five_year_sharpe_008": five_baseline_segments["full_5y"]["sharpe"], "five_year_early_sharpe": five_baseline_segments["early_era"]["sharpe"],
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
    gate7_codes = {name: name for name in ai["summaries"] if name in scanned}
    gate7 = c21.gate7_facts(scan_data, pool, gate7_codes) if gate7_codes else {}

    def view_of(run_id: str, tag: str) -> dict[str, Any]:
        return {key: value for key, value in by_tag[tag][run_id].items() if key != "daily"}

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "recent": WINDOWS["recent"]["label"], "five_year": WINDOWS["five_year"]["label"]}, "boot": settings, "boot_registered": boot is None,
        "batch3": {
            "file": batch3["panel"]["file"], "n_rows": int(batch3["panel"]["n_rows"]), "n_columns": len(batch3["panel"]["columns"]),
            "window": batch3["window"], "causal": batch3["causal"], "n_columns_with_proof": int(batch3["causal"]["n_columns_with_proof"]),
            "max_available_minus_t_ms": int(batch3["causal"]["max_available_minus_t_ms"]),
            "orthogonality_rows": batch3["orthogonality"]["rows"], "orthogonality_reference_columns": list(B3_REFERENCE_COLUMNS),
            "coverage_sources": batch3["coverage_sources"],
            "publication_check": batch3["publication_check"], "terciles": batch3["terciles"],
        },
        "macro": {
            "runs": MACRO_RUNS, "trigger": macro["trigger"], "best": macro["best"], "gate": _macro_gate_from_matrix(root),
            "facts": {run_id: _macro_fact(macro["summaries"][run_id]) for run_id in MACRO_RUNS},
        },
        "barbell": {
            "runs": list(BARBELL_RUNS), "baseline": bb.BASELINE, "trigger": barbell["trigger"], "best": barbell["best"], "gate": bb.GATE,
            "views": barbell["segments"], "switches": {run_id: dict(bb.RUNS[run_id]) for run_id in BARBELL_RUNS},
            "overlay": {run_id: _barbell_overlay_fact(root, run_id) for run_id in BARBELL_RUNS},
            "barbell_best_switches": dict(bb.RUNS.get(barbell["best"] or "", {})),
        },
        "ai": {
            "trigger": trigger, "landed_trigger": ai["landed_trigger"], "checks": ai["checks"], "order": ai["order"], "out_dir": ai["out_dir"],
            "t3_reference": ai["t3_reference"], "views": ai["views"], "check_names": CHECK_NAMES,
            "contrasts": {name: dict(weights) for name, weights in ai_contrasts.items()},
            "bootstrap": ai_boot,
        },
        "regime_d": {"run": REGIME_D_RUN, "identity": reference["identity"], "views": reference["views"]},
        "track4": {
            "plan": plan, "landed": landed, "status": state["status"], "best_q3": best_q3, "best_recent": state["trigger"], "recent_candidates": recent_candidates,
            "recent_sharpes": state["sharpes"], "runs": joint_checks, "baseline": BASELINE_RECENT, "baseline_mk": BASELINE_RECENT_MK, "promotion": promotion,
            "baseline_book": got_book, "book_check": book_check, "contrasts": {name: dict(weights) for name, weights in joint_contrasts.items()}, "bootstrap": joint_boot,
            "five_year": five_runs, "contrasts_five": {name: dict(weights) for name, weights in five_contrasts.items()}, "bootstrap_five": bootstrap_five, "taker_identical": identical,
            "views": {tag: {run_id: view_of(run_id, tag) for run_id in all_runs} for tag in JOINT_TAGS}, "segments": five_year, "labels": Q3_LABELS, "accounts": accounts,
            "pillars_mid": pillars_mid, "limits": limits,
        },
        "track4c": capacity,
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]}, "pool_until": POOL_UNTIL,
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7,
                  "not_in_scan": [name for name in ai["summaries"] if name not in scanned]},
        "checks": {
            "joint": joint_checks, "identity_max": max(block["identity"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "netting_identity_max": max((block["netting_identity"] or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_max": max(((block.get("netting_identity_tol") or {}).get("max") or 0.0) for block in joint_checks.values()),
            "netting_identity_tol_registered": float(c24.NETTING_TOL),
            "n_verified_series": sum(block["n_verified"] for block in (*ai["checks"].values(), *joint_checks.values())),
            "trigger_consistent": ai["landed_trigger"]["consistent"],
        },
        "seal_check": seal, "caveats": list(P29_CAVEATS),
    }
    data["decisions"] = p29_decisions(data)
    data["answers"] = p29_answers(data)
    return {"markdown": render_p29_markdown(data), "data": ec.jsonable(data)}


def _baseline_5y_spec(root: Path) -> dict[str, Any]:
    """5 年基线 ``p26_q_v2_5y`` 的登记（与阶段二十六 ``joint_specs26`` / 阶段二十八同一份口径：阶段二十六已落盘的 Q_v3 清单 → AI 源 / 规则 / 预算 /
    轧差 / Maker / 窗口 / 无扩展腿）。"""
    matrix = c26.load_matrix(root)
    matrix24 = yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8"))
    landed26 = sorted(path.name for path in (root / JOINT_DIR).glob("p26_q3_*") if path.is_dir())
    refs = c26.joint_specs26(matrix, matrix24, landed26, c26.Q3_RECENT[0] if c26.Q3_RECENT[0] in landed26 else None, slow_source=None)
    return dict(refs[BASELINE_5Y])


def _check_joint_reference(root: Path, run_id: str, spec: Mapping[str, Any], summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """5 年基线 ``p26_q_v2_5y`` 的登记核对（委托阶段二十六 ``check_joint_run26``，另把窗口 / baseline 金额改成当前口径）。"""
    return c26.check_joint_run26(root, run_id, spec, summary, seals)


def _macro_fact(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Track 2 单场的读数（基准档指标 / 三段 / 相关性 / 换手 / 六相位 / T−3）。"""
    base = summary["levels"][BASE_TAG]
    stress = summary["levels"][STRESS_TAG]
    maker = summary["levels"].get("maker")
    phases = {str(k): float(v["metrics"]["sharpe"]) for k, v in (summary.get("phases") or {}).items()}
    fred = {str(k): float(v["metrics"]["sharpe"]) for k, v in (summary.get("fred_lag") or {}).items()}
    return {
        "run_id": summary["run_id"], "strategy": summary["strategy"], "metrics": base["metrics"],
        "segments": {name: {"sharpe": base["segments"][name]["sharpe"], "total_return": base["segments"][name]["total_return"]} for name in ("early_era", "recent_era")},
        "stress_sharpe": stress["metrics"]["sharpe"], "maker_sharpe": None if maker is None else maker["metrics"]["sharpe"],
        "ann_turnover": base["turnover"]["annual_one_way_turnover"], "pnl": base["pnl"], "counts": base["counts"], "exposure": base["exposure"],
        "phases": phases, "fred_lag": fred, "has_fred": bool(summary.get("has_fred")),
        "signals": summary.get("signals"),
    }


def _barbell_overlay_fact(root: Path, run_id: str) -> dict[str, Any]:
    """Track 3 单场汇总的 ``regime_overlay`` 块（逐开关窗口统计、新开仓缩放计数、被拦下的零乘数新开仓数）。"""
    summary = _load_json(root / BARBELL_OUT / "runs" / run_id / "summary.json")
    block = summary.get("regime_overlay") or {}
    return {"mode": block.get("mode"), "barbell": block.get("barbell"), "n_scaled_entries": block.get("n_scaled_entries"), "window": block.get("window")}


P29_CAVEATS: tuple[str, ...] = (
    "全部判决只描述开发与内部验证池上的已入库结果，不触发盲测解封；条件触发的运行未触发不补跑、触发了必须跑齐。",
    "Track 3 的三个开关（`cta_inverse_r_scale` / `oi_dvol_gate_min_pct` / `tradfi_guard`）代码缺省仍为关闭；`Barbell_best` 只在条件联合运行 `p29_q3_barbell` 的配置里显式打开。",
    "K_AI29 的 ⑥ 以 `p23_ref_t3_dev` 为参照：候选的每个集成组与参照在共同日期上逐日对齐后取相关系数的绝对值，三个配对取中位数；参照缺证时不可判定、不算通过。",
    "配对 Bootstrap 只对净夏普与累计净收益两个可由日收益逐样本重算的统计量给出；换手是整段账本的汇总量、种子组极差是跨集成组的离散度，只报点估计与逐组范围。",
    "DSR 试验池只扫 reports/indep_ai/ 一级目录：Track 4A 的两个零重训格在 phase29_b3/runs/ 子目录、不进试验池（研发团队裁决 4 认可的既有口径）；一场训练 `p29_lgbm_b3_24h` 进池。",
    "Track 4B 的 `p29_q3_barbell` 的规则腿开关来自 `Barbell_best`；`p29_q3_macro` / `p29_q3_r1b3` / `p29_q3_full` 不触发（K_MACRO29 0 / 4、K_AI29 0 / 3、过线 1 < 2），未补跑。",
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


def p29_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部判决（只描述；由各段数据机械导出，不在渲染里另算）。"""
    ai, macro, barbell, track4, capacity = data["ai"], data["macro"], data["barbell"], data["track4"], data["track4c"]
    trigger, boot = ai["trigger"], ai["bootstrap"]
    promotion = track4["promotion"]
    return {
        "K_MACRO29": {"passed_any": macro["trigger"]["passed_any"], "best": macro["best"], "n_passed": {run_id: int(macro["trigger"]["runs"][run_id]["n_passed"]) for run_id in MACRO_RUNS}},
        "K_BARBELL29": {"passed_any": barbell["trigger"]["passed_any"], "best": barbell["best"], "n_passed": {run_id: int(barbell["trigger"]["runs"][run_id]["n_passed"]) for run_id in BARBELL_RUNS},
                        "best_switches": barbell["barbell_best_switches"]},
        "K_AI29": {"n_passed": trigger["n_passed"], "n_candidates": trigger["n_candidates"], "AI29_best": trigger["AI29_best"],
                   "t3_reference": ai["t3_reference"], "passed": sorted(name for name, item in trigger["candidates"].items() if item["passed"])},
        "ai_contrasts": {name: _verdict(boot[name]) for name in ai["contrasts"]},
        "q_v3": {"passed_all": promotion["passed_all"],
                 "candidates": {run_id: {"n_passed": item["n_passed"], "passed": item["passed"], "failed": item["failed"]} for run_id, item in promotion["candidates"].items()},
                 "best_q3": track4["best_q3"], "plan": track4["plan"], "landed": track4["landed"],
                 "recent": {name: _verdict(track4["bootstrap"][name]) for name in track4["bootstrap"]},
                 "five_year": {name: {span: _verdict(entry) for span, entry in spans.items()} for name, spans in track4["bootstrap_five"].items()}},
        "capacity": {"run_id": capacity["run_id"], "capital_usd": (capacity.get("capacity_cap") or {}).get("capital_usd"), "basis": capacity["basis"], "passed_all": capacity["passed_all"]},
        "gate7": {"n_passed": data["gate7"]["n_passed"], "n_codes": len(data["gate7"]["by_code"]), "n_all_groups_passed": data["gate7"]["n_all_groups_passed"]},
    }


def p29_answers(data: Mapping[str, Any]) -> list[dict[str, str]]:
    """首页四问（全部用报告的 data 插值；每条 ``a`` 自带加粗的问题）。"""
    macro, barbell, ai, track4, decisions = data["macro"], data["barbell"], data["ai"], data["track4"], data["decisions"]
    boot, views = ai["bootstrap"], ai["views"][BASE_TAG]
    trig = ai["trigger"]
    mtrig, btrig = macro["trigger"], barbell["trigger"]
    best_macro = macro["best"]
    best_barbell = barbell["best"]
    span_names = {"full_5y": "全期", "early_era": "早期段", "recent_era": "近期段"}

    def cell(name: str, tag: str = BASE_TAG) -> str:
        return c26._ci26(boot[name][tag]["sharpe"])

    # Q1：Batch 3
    b3 = data["batch3"]
    causal_ok = "零泄漏" if b3["max_available_minus_t_ms"] <= 0 else "**有泄漏**"
    ranked = _b3_ranked(b3["orthogonality_rows"])
    top_rho = "、".join(f"`{row['column']}` {float(row['max_abs_rho_vs_28']):.3f}" for row in ranked[:3])
    same_source = next((row for row in b3["orthogonality_rows"] if row["column"] == "binance_btc_fund_24h" and row.get("max_abs_rho_vs_28") is not None), None)
    reference_note = (
        f"（只看 {len(ranked)} 个候选特征列；资金费剪刀差里重算的 Binance 腿 `binance_btc_fund_24h` 就是 28 维里的 `{same_source['most_correlated_28']}`，"
        f"对它 {float(same_source['max_abs_rho_vs_28']):.3f}，连同重算的 Batch 2 市场级列与诊断 / 可得掩码列一起只作参照、不参与排名）"
        if same_source is not None else "（只看候选特征列；重算的 Batch 2 市场级列与诊断 / 可得掩码列只作参照、不参与排名）"
    )
    q1 = (
        f"**Q1 · Track 1 · Batch 3 四大全新外部跨市场数据源的覆盖、因果与正交性？** 四个零 API Key 源（FRED / Binance CM 季度合约 / Deribit 资金费 / DefiLlama）全部落盘、无降级"
        f"（发布检查脚本退出码都是 0）；面板 {int(b3['n_rows']):,} 行 × {int(b3['n_columns'])} 列（{b3['window']['start'][:10]} ~ {b3['window']['end'][:10]}），"
        f"{int(b3['n_columns_with_proof'])} 列有因果证明、`max(available_time − t) = {int(b3['max_available_minus_t_ms'])} ms`（{causal_ok}）；"
        f"候选特征列对 28 维同源特征的最大 |Spearman| 前三：{top_rho}{reference_note}；其余候选都更低（逐列见第 1 节与 `reports/data_ext/batch3_audit.json`）。"
    )

    # Q2：macro timing
    macro_facts = macro["facts"]
    best_macro_sharpe = None if not best_macro else macro_facts[best_macro]["metrics"]["sharpe"]
    macro_rows = "；".join(
        f"`{run_id}` 0.08% 档 {macro_facts[run_id]['metrics']['sharpe']:.3f} / 近期 {macro_facts[run_id]['segments']['recent_era']['sharpe']:.3f} / 换手 {macro_facts[run_id]['ann_turnover']:.1f}×"
        f"（{mtrig['runs'][run_id]['n_passed']} / 5）" for run_id in MACRO_RUNS
    )
    q2 = (
        f"**Q2 · Track 2 · 纯规则宏观 / 衍生品择时支柱 D 能否跑出与 REGIME_D、T3_ASVOL 双低相关的正交收益？** K_MACRO29 过线 {sum(1 for r in MACRO_RUNS if mtrig['runs'][r]['passed'])} / 4，"
        f"Macro_best = {_tick(best_macro)}（{('5 年 0.08% 档净夏普 ' + format(best_macro_sharpe, '.4f')) if best_macro_sharpe is not None else '无过线者'}）。四场：{macro_rows}。"
        f"五条门槛：① 5 年 ≥ {macro['gate']['min_sharpe_008_5y']}、② 近期 ≥ {macro['gate']['min_sharpe_008_recent']}、③ 回撤 ≤ {macro['gate']['max_drawdown_5y']:.0%} 且 0.15% ≥ {macro['gate']['min_sharpe_015_5y']}、"
        f"④ 换手 ≤ {macro['gate']['max_ann_turnover']:.0f}×、⑤ |ρ| REGIME_D / T3 ≤ {macro['gate']['max_abs_corr_vs_regime_d']} / {macro['gate']['max_abs_corr_vs_t3_5y']}。"
    )

    # Q3：barbell
    bviews = barbell["views"]
    bbase = bviews[barbell["baseline"]]
    barbell_rows = "；".join(
        f"`{run_id}` 早期 {bviews[run_id][BASE_TAG]['early_era']['sharpe']:.3f} / 近期 {bviews[run_id][BASE_TAG]['recent_era']['sharpe']:.3f} / 5 年 {bviews[run_id][BASE_TAG]['full_5y']['sharpe']:.3f} / 回撤 {bviews[run_id][BASE_TAG]['full_5y']['max_drawdown']:.2%}"
        f"（{btrig['runs'][run_id]['n_passed']} / 4）" for run_id in BARBELL_RUNS
    )
    q3 = (
        f"**Q3 · Track 3 · 跨体制组合层杠铃 + TradFi 压力防御能否在早晚两个独立时代双双提升 T3_ASVOL？** K_BARBELL29 过线 {sum(1 for r in BARBELL_RUNS if btrig['runs'][r]['passed'])} / 4，"
        f"Barbell_best = {_tick(best_barbell)}。基线 `{barbell['baseline']}`：早期 {bbase[BASE_TAG]['early_era']['sharpe']:.3f} / 近期 {bbase[BASE_TAG]['recent_era']['sharpe']:.3f} / 5 年 {bbase[BASE_TAG]['full_5y']['sharpe']:.3f} / 回撤 {bbase[BASE_TAG]['full_5y']['max_drawdown']:.2%}。"
        f"四场：{barbell_rows}。门槛：① 早期 > {barbell['gate']['beat_base_early_sharpe_008']}、② 近期 > {barbell['gate']['beat_base_recent_sharpe_008']}、③ 5 年 ≥ {barbell['gate']['min_full_5y_sharpe_008']} 且 0.15% > {barbell['gate']['beat_base_015_5y']}、"
        f"④ 回撤浅于 -{barbell['gate']['mdd_better_than_or_calmar_gain']['mdd_target']:.2%}（或卡玛提升 ≥ {barbell['gate']['mdd_better_than_or_calmar_gain']['alt_calmar_gain_min']} 且 MDD ≤ {barbell['gate']['mdd_better_than_or_calmar_gain']['alt_mdd_cap']:.0%}）。"
    )

    # Q4：AI + joint
    reg_d = data["regime_d"]["views"][BASE_TAG]
    passed_ai = decisions["K_AI29"]["passed"]
    ai_rows = "；".join(
        f"`{name}` 0.08% 档 {views[name]['sharpe']:.4f}（对照 `{trig['candidates'][name]['counterpart']}` {trig['candidates'][name]['counterpart_median_sharpe_008']:.4f}，"
        f"{cell(name + ' − ' + trig['candidates'][name]['counterpart'])}）" for name in trig["candidates"]
    )
    qv = decisions["q_v3"]
    promo_text = "、".join(f"`{run_id}` {item['n_passed']} / 5" for run_id, item in qv["candidates"].items()) or "（近期窗没有候选）"
    passed_all_text = "、".join(f"`{item['run_id']}`" for item in qv["passed_all"]) or "没有"
    recent_boot = track4["bootstrap"]
    recent_text = "；".join(
        f"`{name.split(' − ')[0]}` {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['recent'][name]}）" for name, entry in recent_boot.items() if "仅 Maker" not in name
    ) or "—"
    five_text = "；".join(
        f"5 年窗 `{name.split(' − ')[0]}` 对 `{name.split(' − ')[1]}`：" + "、".join(f"{span_names[span]} {c26._ci26(entry[BASE_TAG]['sharpe'])}（{qv['five_year'][name][span]}）" for span, entry in spans.items())
        for name, spans in track4["bootstrap_five"].items()
    ) or "5 年窗场没有触发"
    cap = decisions["capacity"]
    cap_text = f"容量上限 {float(cap['capital_usd']):,.0f} U" if cap["capital_usd"] is not None else "在登记的资金档内未触顶"
    q4 = (
        f"**Q4 · Track 4 · Batch 3 宏观升级 AI 线 + 双窗 Q_v3 联合大考与容量审计？** K_AI29 六项全过 {trig['n_passed']} / {trig['n_candidates']}（{'、'.join(f'`{n}`' for n in passed_ai) or '无'}），"
        f"AI29_best = {_tick((trig['AI29_best'] or {}).get('candidate'))}（参照 `{REGIME_D_RUN}` 0.08% 档 {reg_d['sharpe']:.4f}）：{ai_rows}。"
        f"近期窗 Classic Q_v3 候选 {('、'.join(f'`{r}`' for r in track4['recent_candidates'])) or '无'}，胜出 `{track4['best_q3'] or '无'}`；对 Q_v2 基线 `{BASELINE_RECENT}`（{track4['views'][BASE_TAG][BASELINE_RECENT]['sharpe']:.4f}）的基准档差 {recent_text}。"
        f"五条晋级门禁：{promo_text}，全过 {passed_all_text}；{five_text}；容量审计对象 `{cap['run_id']}`（{cap['basis']}）：{cap_text}。只描述，不触发盲测解封。"
    )
    return [{"q": f"Q{index}", "a": text} for index, text in enumerate((q1, q2, q3, q4), start=1)]


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
def _section_batch3(data: Mapping[str, Any]) -> list[str]:
    b3 = data["batch3"]
    lines = [
        "## Track 1 · Batch 3 跨市场数据源覆盖、因果与正交性（只读摘要）", "",
        f"- 面板 `{b3['file']}`：{int(b3['n_rows']):,} 行 × {int(b3['n_columns'])} 列；窗口 {b3['window']['start']} ~ {b3['window']['end']}（封存起点 {b3['window']['sealed_from']}）",
        f"- 因果证明：{int(b3['n_columns_with_proof'])} / {int(b3['causal']['n_columns'])} 列；`max(available_time − t) = {int(b3['max_available_minus_t_ms'])} ms`",
        "- 发布检查（脚本退出码）：" + "、".join(f"{item['source']} {item['exit_code']}" for item in b3["publication_check"]), "",
    ]
    rows = []
    for source, block in b3["coverage_sources"].items():
        rows.append((source, block.get("dataset") or "—", _int(block.get("n_rows")), str(block.get("n_groups")), str(block.get("first") or "—"), str(block.get("last") or "—")))
    lines += [*_table(("源", "数据集", "行数", "组数", "起点", "终点"), rows), "", "### 候选特征列对 28 维同源特征的最大 |Spearman|（前 12 列）", ""]
    ranked = _b3_ranked(b3["orthogonality_rows"])
    rows = []
    for row in ranked[:12]:
        rows.append((row["column"], f"{float(row['max_abs_rho_vs_28']):.3f}", row.get("most_correlated_28") or "—", f"{float(row.get('max_abs_rho_vs_batch2') or 0.0):.3f}", row.get("most_correlated_batch2") or "—"))
    lines += [*_table(("候选列", "max \\|ρ\\| vs 28 维", "最相关旧特征", "max \\|ρ\\| vs Batch 2", "最相关 Batch 2"), rows), ""]
    reference = sorted(
        (row for row in b3["orthogonality_rows"] if row["column"] in B3_REFERENCE_COLUMNS and row.get("max_abs_rho_vs_28") is not None),
        key=lambda row: -abs(float(row["max_abs_rho_vs_28"])),
    )
    if reference:
        lines += [
            "- 不参与排名的参照列（对 28 维同源特征的最大 |Spearman|）：" + "、".join(
                f"`{row['column']}` {float(row['max_abs_rho_vs_28']):.3f}（最像 `{row.get('most_correlated_28') or '—'}`）" for row in reference[:4]
            ) + f"；共 {len(b3['orthogonality_rows']) - len(ranked)} 列，逐列见 `reports/data_ext/batch3_audit.json`。", "",
        ]
    return lines


def _section_macro(data: Mapping[str, Any]) -> list[str]:
    macro = data["macro"]
    rows = []
    for run_id in MACRO_RUNS:
        f = macro["facts"][run_id]
        seg = f["segments"]
        corr = macro["trigger"]["runs"][run_id]["correlations"]
        rows.append((
            run_id, f"{f['metrics']['sharpe']:.4f}", _pct(f["metrics"]["total_return"]), _pct(f["metrics"]["max_drawdown"]),
            f"{f['stress_sharpe']:.4f}", "—" if f["maker_sharpe"] is None else f"{f['maker_sharpe']:.4f}", f"{f['ann_turnover']:.1f}×",
            f"{seg['early_era']['sharpe']:.3f}", f"{seg['recent_era']['sharpe']:.3f}",
            f"{abs(corr['regime_d']['median']):.3f}", "—" if corr["t3_5y"] is None else f"{abs(corr['t3_5y']):.3f}",
            f"{macro['trigger']['runs'][run_id]['n_passed']} / 5",
        ))
    lines = [
        "## Track 2 · 纯规则宏观 / 衍生品择时支柱 D（5 年窗 1,918 天；0.08% 基准档）", "",
        f"- `K_MACRO29`：过线 {sum(1 for r in MACRO_RUNS if macro['trigger']['runs'][r]['passed'])} / 4，`Macro_best` = {_tick(macro['best'])}",
        f"- 门槛：5 年 ≥ {macro['gate']['min_sharpe_008_5y']}、近期 ≥ {macro['gate']['min_sharpe_008_recent']}、回撤 ≤ {macro['gate']['max_drawdown_5y']:.0%} 且 0.15% ≥ {macro['gate']['min_sharpe_015_5y']}、"
        f"换手 ≤ {macro['gate']['max_ann_turnover']:.0f}×、|ρ| REGIME_D / T3 ≤ {macro['gate']['max_abs_corr_vs_regime_d']} / {macro['gate']['max_abs_corr_vs_t3_5y']}", "",
        *_table(("运行", "0.08% 净夏普", "累计", "最大回撤", "0.15% 档", "Maker 档", "年化单边换手", "早期", "近期", "\\|ρ\\| REGIME_D", "\\|ρ\\| T3 5y", "通过"), rows), "",
    ]
    phases = {run_id: macro["facts"][run_id]["phases"] for run_id in MACRO_RUNS}
    if all(phases.values()):
        rows = [(run_id, *[f"{phases[run_id][key]:.3f}" for key in sorted(phases[run_id], key=int)]) for run_id in MACRO_RUNS]
        lines += ["### 6 相位（基准档净夏普）", "", *_table(("运行", *[f"{int(k):02d}:00" for k in sorted(phases[MACRO_RUNS[0]], key=int)]), rows), ""]
    rows = [(run_id, f"{macro['facts'][run_id]['fred_lag'].get('t2', float('nan')):.4f}", f"{macro['facts'][run_id]['fred_lag'].get('t3', float('nan')):.4f}", _yes(macro["facts"][run_id]["has_fred"])) for run_id in MACRO_RUNS]
    lines += ["### FRED 滞后敏感性（基准档净夏普：T−2 正式 对 T−3）", "", *_table(("运行", "T−2", "T−3", "含 FRED"), rows), ""]
    return lines


def _switch_text(sw: Mapping[str, Any]) -> str:
    """一行开关取值：`cta_inverse_r_scale ✓ / oi_dvol_gate_min_pct 0.33 / tradfi_guard ✗`。"""
    gate = sw.get("oi_dvol_gate_min_pct")
    return (
        f"cta_inverse_r_scale {'✓' if sw.get('cta_inverse_r_scale') else '✗'} / oi_dvol_gate_min_pct {'—' if gate is None else f'{float(gate):g}'} / "
        f"tradfi_guard {'✓' if sw.get('tradfi_guard') else '✗'}"
    )


def _pair(block: Mapping[str, Any] | None, left: str = "cta", right: str = "oi") -> str:
    """CTA / OI_Rev 两个计数的一行写法（缺腿记 —）。"""
    block = block or {}
    return f"{_int(block.get(left))} / {_int(block.get(right))}"


def _section_barbell(data: Mapping[str, Any]) -> list[str]:
    barbell = data["barbell"]
    rows = []
    for run_id in (barbell["baseline"], *barbell["runs"]):
        v = barbell["views"][run_id]
        b = v[BASE_TAG]
        tr = barbell["trigger"]["runs"].get(run_id) or {}
        rows.append((
            run_id, f"{b['early_era']['sharpe']:.4f}", f"{b['recent_era']['sharpe']:.4f}", f"{b['full_5y']['sharpe']:.4f}", _pct(b["full_5y"]["total_return"]),
            _pct(b["full_5y"]["max_drawdown"]), f"{b['full_5y']['calmar']:.3f}", f"{v[STRESS_TAG]['full_5y']['sharpe']:.4f}", f"{v[MAKER_TAG]['full_5y']['sharpe']:.4f}",
            "—" if run_id == barbell["baseline"] else f"{tr['n_passed']} / 4",
        ))
    lines = [
        "## Track 3 · 跨体制组合层杠铃 + TradFi 压力防御（5 年窗，基线 `p26_t3_5y`）", "",
        f"- `K_BARBELL29`：过线 {sum(1 for r in BARBELL_RUNS if barbell['trigger']['runs'][r]['passed'])} / 4，`Barbell_best` = {_tick(barbell['best'])}，开关 {_switch_text(barbell['barbell_best_switches']) if barbell['best'] else '—'}",
        "",
        *_table(("运行", "早期 0.08%", "近期 0.08%", "5 年 0.08%", "累计", "最大回撤", "卡玛", "0.15% 档", "Maker 档", "通过"), rows), "",
    ]
    rows = []
    for run_id, sw in barbell["switches"].items():
        ov = barbell["overlay"][run_id]
        b = barbell["trigger"]["runs"][run_id]["switches"]
        rows.append((
            run_id, _switch_text(sw),
            "—" if ov.get("barbell") is None else _pair(ov.get("n_scaled_entries")),
            "—" if ov.get("barbell") is None else _pair((ov.get("barbell") or {}).get("n_blocked_zero")),
        ))
    lines += ["### 三个开关（`cta_inverse_r_scale` / `oi_dvol_gate_min_pct` / `tradfi_guard`）", "", *_table(("运行", "开关取值", "新开仓缩放数（CTA / OI）", "零乘数拦下（n_blocked_zero）"), rows), ""]
    return lines


def _section_ai(data: Mapping[str, Any]) -> list[str]:
    ai = data["ai"]
    trigger, views = ai["trigger"], ai["views"][BASE_TAG]
    rows = []
    for name, kind, _ in ai["order"]:
        item, view = trigger["candidates"][name], views[name]
        checks = "".join("✓" if item["checks"][key] else "✗" for key in CHECK_NAMES)
        rows.append((
            name, "格" if kind == "cell" else "训练场", f"{view['sharpe']:.4f}", _pct(view["ann_return"]), _pct(view["max_drawdown"]), f"{view['ann_turnover']:.1f}×",
            f"{view['recent10_sharpe']:.3f}", f"{view['seed_range']:.3f}", "—" if view["abs_corr_vs_t3"] is None else f"{view['abs_corr_vs_t3']:.3f}",
            f"{view['abs_corr_vs_regime_d']:.3f}" if view["abs_corr_vs_regime_d"] is not None else "—",
            f"{item['counterpart_median_sharpe_008']:.4f}", checks, _yes(item["passed"]),
        ))
    lines = [
        "## Track 4A · 独立 AI 线三候选（21 折开发验证窗；0.08% 基准档）", "",
        f"- `K_AI29`：过线 {trigger['n_passed']} / {trigger['n_candidates']}，`AI29_best` = {_tick((trigger['AI29_best'] or {}).get('candidate'))}；⑥ 的参照 `p23_ref_t3_dev` {ai['t3_reference']['status'] or '—'}（{ai['t3_reference']['n_days'] or 0} 天）；落盘判定与重算{'一致' if data['checks']['trigger_consistent'] else '**不一致**'}",
        "",
        *_table(("候选", "类别", "净夏普", "年化收益", "日线最大回撤", "年化单边换手", "近 10 折", "种子组极差", "\\|ρ\\| T3", "\\|ρ\\| REGIME_D", "对照 0.08%", "①②③④⑤⑥", "六项全过"), rows), "",
        f"六项门禁：① 0.08% 档中位 > {trigger['thresholds']['min_sharpe_008']} 且严格高于对照；② 0.15% 档 ≥ {trigger['thresholds']['min_sharpe_015']}；③ 近 10 折 ≥ {trigger['thresholds']['min_recent10_sharpe_008']}；"
        f"④ 换手 ≤ {trigger['thresholds']['max_ann_turnover']}×；⑤ 极差 ≤ {trigger['thresholds']['max_seed_range']}；⑥ |ρ| T3 ≤ {trigger['thresholds']['max_abs_corr_vs_t3']}", "",
    ]
    lines += ["### 登记对照（配对 Bootstrap；基准档净夏普差 [90% 区间]）", ""]
    lines += c26._ci_table({name: ai["bootstrap"][name] for name in ai["contrasts"]}, (BASE_TAG, STRESS_TAG, MAKER_TAG), "sharpe")
    lines += [""]
    return lines


def _section_joint(data: Mapping[str, Any]) -> list[str]:
    t4 = data["track4"]
    lines = [
        "## Track 4B · 双窗 Q_v3 联合大考（Classic：`spot_collateral_ratio: 0.0`）", "",
        f"- 触发清单 {_list(t4['plan']) or '无'}；已落盘 {_list(t4['landed']) or '无'}；胜出 `{t4['best_q3'] or '无'}`", "",
    ]
    if t4["recent_candidates"]:
        recent_runs = [t4["baseline"], *t4["recent_candidates"]]
        v = t4["views"]
        rows = [(run_id, t4["labels"].get(run_id, "Q_v2 基线"), f"{v[BASE_TAG][run_id]['sharpe']:.4f}", _pct(v[BASE_TAG][run_id]['ann_return']), _pct(v[BASE_TAG][run_id]['max_drawdown']),
                 f"{v[STRESS_TAG][run_id]['sharpe']:.4f}", f"{v[MAKER_TAG][run_id]['sharpe']:.4f}", "—" if v[BASE_TAG][run_id]['min_margin_ratio'] is None else f"{v[BASE_TAG][run_id]['min_margin_ratio']:.2%}",
                 "—" if v[BASE_TAG][run_id]['n_triggers'] is None else f"{int(v[BASE_TAG][run_id]['n_triggers'])}",
                 f"{v[BASE_TAG][run_id]['ai_leg']['turnover']:.1f}×" if v[BASE_TAG][run_id]['ai_leg']['turnover'] is not None else "—")
                for run_id in recent_runs]
        lines += [*_table(("运行", "说明", "净夏普 0.08%", "年化收益", "日线最大回撤", "净夏普 0.15%", "净夏普 Maker", "最低保证金率（跨组中位）", "降杠杆触发", "AI 腿年化单边换手"), rows), ""]
        taker_boot = {name: entry for name, entry in t4["bootstrap"].items() if BASE_TAG in entry}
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
            f"- `{run_id}`：① 净夏普 {_num(c_['a']['sharpe'], 4)} / 年化 {_pct(c_['a']['ann_return'])}；② 回撤 {_pct(item['recent_max_drawdown'])}、卡玛 {_num(c_['b']['calmar'])}"
            f"（基线 {_num(c_['b']['baseline_calmar'])}）；③ 0.15% 档 {_num(c_['c']['sharpe_015'], 4)}、触价 Maker {_num(c_['c']['touch_maker_sharpe'], 4)}；④ 5 年全期 {_num(c_['d'].get('full_5y_sharpe'), 4)} / 早期段 {_num(c_['d'].get('early_sharpe'), 4)}"
            f"（下限 {_num(promo['thresholds']['early_era_sharpe_floor'], 3)}）；⑤ 最低保证金率 {_pct(c_['e']['min_margin_ratio'])}（中位集成组的账块，口径 K27-13；跨组中位 {_pct(t4['views'][BASE_TAG][run_id]['min_margin_ratio'])}）、降杠杆 {c_['e']['n_deleverage_triggers']} 次、Gate 1 {c_['e']['gate_1']}、封存{'零越界' if c_['e']['sealed'] else '未通过'}。",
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
    lines += [*_table(("运行", *c24.PILLAR_KEYS), rows), "", "### 容量审计（Track 4C）", "", *c26.render_capacity_markdown(data["track4c"], title=False), ""]
    return lines


def render_p29_markdown(data: Mapping[str, Any]) -> str:
    """横向对比的 Markdown（全部由 ``data`` 插值，不写死任何数字）。"""
    boot, seal, decisions, checks = data["boot"], data["seal_check"], data["decisions"], data["checks"]
    lines = [
        "# 阶段二十九 横向对比 · Batch 3 跨市场正交数据源、纯规则宏观 / 衍生品择时支柱 D、跨体制组合层杠铃、R1_B3 跨市场 Regime 缩放与双窗 Q_v3 条件运行与容量审计", "",
        f"- 生成时间：{data['created_at']}；Gate 1 测试记录：**{data['gate_1']}**" + (f"（{data['gate_1_note']}）" if data["gate_1_note"] else ""),
        f"- 窗口：独立 AI 线的 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（{data['window']['ai']['n_folds']} 折）；联合账户的 {data['window']['recent']}、{data['window']['five_year']}",
        f"- 封存核验：{'零越界' if data['sealed'] else '**未通过**'}——{seal['checked_inputs']} / {seal['expected_inputs']} 份输入留有核验记录、{int(seal['n_series']):,} 条日收益序列，最晚的末日 {seal['max_end']}"
        "（开发与内部验证池的右端 2026-05-31；2026-06-01 起的封存盲测集与实盘前瞻封存区一个字节都没有读）",
        f"- 配对 Bootstrap：{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次 × 种子 {boot['seed']} × {float(boot['confidence']):.0%} 区间"
        + ("（与矩阵登记同值）" if data["boot_registered"] else "（测试注入的小样本设置）"), "",
        "## 首页四问", "",
    ]
    for item in data["answers"]:
        lines += [item["a"], ""]
    k_macro, k_bar, k_ai = decisions["K_MACRO29"], decisions["K_BARBELL29"], decisions["K_AI29"]
    passed_all = "、".join(f"`{item['run_id']}`" for item in decisions["q_v3"]["passed_all"]) or "没有"
    lines += [
        "## 判决一览（只描述）", "",
        f"- K_MACRO29：过线 {sum(1 for r in MACRO_RUNS if k_macro['n_passed'][r] == 5)} / 4，Macro_best = {_tick(k_macro['best'])}；K_BARBELL29：过线 {sum(1 for r in BARBELL_RUNS if k_bar['n_passed'][r] == 4)} / 4，Barbell_best = {_tick(k_bar['best'])}；"
        f"K_AI29：六项全过 {k_ai['n_passed']} / {k_ai['n_candidates']}，AI29_best = {_tick((k_ai['AI29_best'] or {}).get('candidate'))}。",
        f"- Q_v3 五条门禁全过：{passed_all}" + (f"；触发清单 {_list(decisions['q_v3']['plan'])}，已落盘 {_list(decisions['q_v3']['landed'])}" if decisions["q_v3"]["plan"] else "；没有触发任何条件场") + "。",
        f"- 容量审计对象 `{decisions['capacity']['run_id']}`：" + (f"容量上限 {float(decisions['capacity']['capital_usd']):,.0f} U" if decisions["capacity"]["capital_usd"] is not None else "在登记的资金档内未触顶") + f"——{decisions['capacity']['basis']}",
        f"- 第七项观察（DSR）：试验池 {data['gate7']['pool'].get('n_runs', '—')} 场、N_eff {float(data['gate7']['pool'].get('n_eff', float('nan'))):.4f}；中位集成组 DSR(N_eff) ≥ {data['gate7']['threshold']} 的候选 {data['gate7']['n_passed']} / {len(data['gate7']['by_code'])}。", "",
    ]
    lines += _section_batch3(data)
    lines += _section_macro(data)
    lines += _section_barbell(data)
    lines += _section_ai(data)
    lines += _section_joint(data)

    gate7 = data["gate7"]
    lines += [
        "### 第七项观察 · 最新 DSR 试验池", "",
        f"- 试验池（只计 {gate7['pool_until']} 及更早入库的运行）：{gate7['pool']['n_runs']} 场、`n_raw` {gate7['pool']['n_raw']}、`N_eff` {float(gate7['pool']['n_eff']):.4f}、"
        f"`sr_var_daily` {float(gate7['pool']['sr_var_daily']):.4e}、期望最大夏普（年化）按 `n_raw` {float(gate7['pool']['expected_max_sr']['n_raw']['annual']):.4f} / 按 `n_eff` {float(gate7['pool']['expected_max_sr']['n_eff']['annual']):.4f}、{int(gate7['pool']['n_days']):,} 天。",
        f"- 中位集成组 DSR(N_eff) ≥ {gate7['threshold']}：{gate7['n_passed']} / {len(gate7['by_code'])}；三个集成组全过 {gate7['n_all_groups_passed']}；不进试验池（子目录格）：{'、'.join(f'`{n}`' for n in gate7['not_in_scan']) or '无'}。只观察，不作一票否决。",
        "",
        "## 核对", "",
        f"- 独立 AI 线：3 个候选的登记核对全部通过；落盘的触发判定与重算{'一致' if checks['trigger_consistent'] else '**不一致**'}；账务恒等式最大误差 {checks['identity_max']:.2e}；逐档由日收益重算的序列 {int(checks['n_verified_series']):,} 条。",
        f"- 联合运行：四支柱恒等式最大误差 {max(block['identity'] for block in checks['joint'].values()):.2e}；轧差恒等式最大误差 {checks['netting_identity_max']:.2e}"
        f"（逐档上限的最大值 {checks['netting_identity_tol_max']:.2e}）；登记引用值与重算的出入见 `book_check`。",
        "- 任务书引用值核对：" + ("全部一致" if all(item["consistent"] for item in data["track4"]["book_check"].values()) else "有出入（如实披露，门槛仍按登记值判定）：" + "；".join(
            f"{key} 引用 {item['quoted']} 对重算 {item['recomputed']}" for key, item in data["track4"]["book_check"].items() if not item["consistent"])),
    ]
    lines += ["", "## 注意", ""] + [f"- {text}" for text in data["caveats"]] + [""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Track 4C：容量审计输出（只写一次）
# --------------------------------------------------------------------------------------
def capacity_existing(root: Path) -> list[str]:
    """阶段二十九产出目录里已经落盘的容量审计文件（只写一次）。"""
    folder = Path(root) / OUT_DIR
    return sorted(name for name in ("capacity_audit.md", "capacity_audit.json") if (folder / name).is_file())


def write_capacity_outputs(root: Path, audit: Mapping[str, Any]) -> list[Path]:
    """Track 4C 的容量审计落盘到阶段二十九的产出目录（只写一次；渲染复用阶段二十六的同一函数，口径 K29-21）。"""
    path = root / OUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ("capacity_audit.md", "capacity_audit.json") if (path / name).exists()]
    if existing:
        raise FileExistsError(f"{OUT_DIR} 里已经有 {existing}：容量审计只写一次")
    written = []
    for name, text in (
        ("capacity_audit.md", "\n".join([f"# 阶段二十九 Track 4C · 资金容量与市场冲击审计 · `{audit['run_id']}`", ""] + c26.render_capacity_markdown(audit, title=False)) + "\n"),
        ("capacity_audit.json", json.dumps(ec.jsonable(audit), ensure_ascii=False, indent=1) + "\n"),
    ):
        target = path / name
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written


def capacity_object29(promotion: Mapping[str, Any] | None) -> dict[str, Any]:
    """审计对象（口径 K29-21）：五条门禁全过的 Q_v3 里近期 0.08% 档净夏普最高的一场，没有则 ``p24_q_regd_10_net``。"""
    return c26.capacity_object(promotion)
