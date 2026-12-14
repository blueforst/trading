"""【联合统一账户层 · 阶段十二-B · 实验块 2：2020–2022 早期历史零调参终极盲测的流水线】（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md
第 3 节；修订 docs/PHASE12B_AMENDMENT_01.md 第 4、5 节；入口 scripts/run_phase12b_blind.py）

绝对零调参、先立及格线再开箱。四步，每一步都只读上一步落盘的东西：

1. :func:`preflight`：在适配器导出的面板上盘点逐月的四条腿币池人数、Carry 的现货匹配、OI_Rev 币池的有效 metrics 覆盖与 AI 每折的
   拟合 / 验证 / 测试样本数——**不回放任何交易、不看任何盈亏**。按事前登记（``configs/joint/p12b_blind_registry.yaml``）的可行性
   门槛定出可执行起点，写入 ``blind_window_lock.json``（已存在即拒绝覆盖），同时记下登记文件、各候选配置与三套面板的 SHA-256。
2. :func:`train`：B_A3 的 9 个种子各训一遍（独立 AI 线的入口；只训练一次）。
3. :func:`replay`：五个候选各回放一次（B_A3 与四个联合候选都复用上一步的预测，零重训）。配置或面板自预检后有任何一个字节的改动、
   或者该候选已经跑过，直接报错。
4. 横向对比与判决在 :mod:`src.joint.compare_p12b`（只读已落盘的汇总与本地账本）。

封存：盲测的六份配置把面板读取窗口硬性截在 2022-11-30 23:00 UTC，本模块不读取 2022-12 之后的任何数据（磁盘上的导出面板覆盖
2020-01 ~ 2026-11，是给旧窗的数据修订敏感性对照用的；2026-12-01 起的数据不在任何面板里）；实验块 3 不在本阶段范围内。
冒烟（``smoke=True``）用独立 AI 线的合成日历把同一套编排跑进临时工作区，不读本地面板、不写 ``reports/`` 与 ``outputs/``。
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl
import yaml
from rich.console import Console

from ..config import REPO_ROOT, UTC, load_config, parse_utc
from ..cta import universe as cun
from ..carry import universe as cu
from ..carry.spot_data import pair_candidates
from ..indep_ai import backtester as bt
from ..indep_ai import dataset as ds
from ..indep_ai import pipeline as ai
from ..indep_ai import report as ar
from ..oi_rev import universe as ou
from . import quad_pipeline as qd
from . import report as qr

# --------------------------------------------------------------------------------------
# 事前登记：与 configs/joint/p12b_blind_registry.yaml 逐项核对，对不上直接报错
# --------------------------------------------------------------------------------------
STAGE = "阶段十二-B 实验块 2：2020–2022 早期历史零调参终极盲测"
REGISTRY = "configs/joint/p12b_blind_registry.yaml"
REPORT_DIR = "reports/joint/phase12b_blind_and_risk"
LOCK_NAME = "blind_window_lock.json"
PREFLIGHT_NAME = "blind_preflight.md"
PANEL_ROOT = "outputs/data_ext_panels_2020_2026"
ADAPTER_AUDIT = f"{REPORT_DIR}/adapter_audit.json"
PANEL_NAMES: tuple[str, ...] = ("panel", "spot_panel", "metrics_panel")
BLIND_LABEL = "早期历史盲测窗"
AI_STAGE_PREFIX = "阶段十二-B 早期历史盲测 · "

WINDOW_SPEC: dict[str, Any] = {
    "data_start": "2020-01-01 00:00:00", "inventory_start": "2020-07-01 00:00:00", "oos_start": "2021-02-01 00:00:00",
    "scoring_end": "2022-10-31 23:00:00", "replay_end": "2022-11-30 23:00:00", "n_folds": 7, "ai_fit_start": "2020-07-01 00:00:00",
    "ai_n_folds": 8,
}
THRESHOLD_SPEC: dict[str, Any] = {
    "ai": {"fit_min_samples": 5000, "fit_min_symbols": 5, "fit_min_days": 120, "val_min_samples": 500, "val_min_symbols": 3, "test_min_windows": 500},
    "carry_min_pairs": 1,
}
SLICE_SPEC: dict[str, tuple[str, str, bool]] = {  # 代号 → (起, 止, 是否计分)
    "c519": ("2021-05-12 00:00:00", "2021-05-25 23:00:00", True),
    "luna": ("2022-05-07 00:00:00", "2022-05-18 23:00:00", True),
    "ftx": ("2022-11-06 00:00:00", "2022-11-16 23:00:00", False),
}
VERDICT_SPEC: dict[str, Any] = {
    "base_tag": "0.0800%",
    "survival": {"daily_mdd_max": 0.25, "guard_min_margin_ratio": 0.25, "identity_error_max": 1.0e-10},
    "strong": {"sharpe_min": 1.00, "corr_abs_max": 0.30},
    "conditional": {"sharpe_min": 0.60},
    "alpha_fail_b_a3_total_return_max": 0.0,
}
CANDIDATE_SPEC: tuple[tuple[str, str, str, str, bool, bool], ...] = (  # (代号, 类型, run_id, 配置, 挂 AI 腿, GUARD)
    ("B_T3", "joint", "p12b_blind_t3", "configs/joint/p12b_blind_t3.yaml", False, False),
    ("B_A3", "ai_line", "p12b_blind_b_a3", "configs/indep_ai/p12b_blind_b_a3.yaml", True, False),
    ("B_Q1", "joint", "p12b_blind_q1", "configs/joint/p12b_blind_q1.yaml", True, False),
    ("B_Q1G", "joint", "p12b_blind_q1_guard", "configs/joint/p12b_blind_q1_guard.yaml", True, True),
    ("B_Q2G", "joint", "p12b_blind_q2_guard", "configs/joint/p12b_blind_q2_guard.yaml", True, True),
)
TRAINING_SPEC: tuple[str, str] = ("p12b_blind_b_a3_seeds", "configs/indep_ai/p12b_blind_b_a3_seeds.yaml")  # B_A3 的 9 个种子（只训练一次）
PRIMARY = "B_Q1"
CODES: tuple[str, ...] = tuple(row[0] for row in CANDIDATE_SPEC)
JOINT_CODES: tuple[str, ...] = tuple(row[0] for row in CANDIDATE_SPEC if row[1] == "joint")  # 统一账户四支柱逐小时联合回放的候选
SMOKE_THRESHOLDS: dict[str, Any] = {  # 冒烟：合成日历只有两个月，样本数门槛按同比例缩小（只影响合成行情的冒烟，正式登记不变）
    "ai": {"fit_min_samples": 500, "fit_min_symbols": 3, "fit_min_days": 5, "val_min_samples": 100, "val_min_symbols": 2, "test_min_windows": 100},
    "carry_min_pairs": 1,
}


def _console(console: Console | None) -> Console:
    """没给控制台时用一个不打印的（测试与编排内部调用）；给了就原样用（命令行入口要把逐场汇总打到终端）。"""
    if console is not None:
        return console
    quiet = ar.make_console()
    quiet.quiet = True
    return quiet


def _stamp(value: Any) -> datetime:
    moment = parse_utc(value)
    assert moment is not None
    return moment


def candidate(registry: dict[str, Any], code: str) -> dict[str, Any]:
    found = [item for item in registry["candidates"] if item["code"] == code]
    if len(found) != 1:
        raise ValueError(f"登记里没有候选 {code!r}（只有 {CODES}）")
    return found[0]


def config_paths(registry: dict[str, Any]) -> list[str]:
    return [item["config"] for item in registry["candidates"]] + [registry["training"]["config"]]


def load_registry(root: Path | str = REPO_ROOT, *, smoke: bool = False) -> dict[str, Any]:
    """读登记文件并逐项与上面的 SPEC 常数核对。``smoke`` 时窗口与切片换成独立 AI 线的合成日历（切片落在合成样本外窗口内，三个都算）。"""
    root = Path(root)
    document = yaml.safe_load((root / REGISTRY).read_text(encoding="utf-8"))
    if document.get("window") != WINDOW_SPEC or document.get("thresholds") != THRESHOLD_SPEC or document.get("verdict") != VERDICT_SPEC:
        raise ValueError(f"{REGISTRY} 的窗口 / 门槛 / 判决阈值与本模块的事前登记常数不一致")
    rows = [
        (item["code"], item["kind"], item["run_id"], item["config"], bool(item["ai"]), bool(item["guard"])) for item in document.get("candidates", [])
    ]
    training = document["candidates"][1].get("training") or {}
    if (
        tuple(rows) != CANDIDATE_SPEC or document.get("primary") != PRIMARY or document.get("panel_root") != PANEL_ROOT
        or document.get("adapter_audit") != ADAPTER_AUDIT
        or (training.get("run_id"), training.get("config")) != TRAINING_SPEC or document["candidates"][1]["code"] != "B_A3"
    ):
        raise ValueError(f"{REGISTRY} 的候选名单 / 训练配置 / 主候选 / 面板路径与本模块的事前登记常数不一致")
    slices = document.get("slices") or []
    if {item["name"]: (item["start"], item["end"], bool(item["scored"])) for item in slices} != SLICE_SPEC or len(slices) != len(SLICE_SPEC):
        raise ValueError(f"{REGISTRY} 的崩盘切片与本模块的事前登记常数不一致")
    registry: dict[str, Any] = {
        "smoke": smoke, "root": root, "panel_root": PANEL_ROOT, "adapter_audit": ADAPTER_AUDIT,
        "window": {key: (_stamp(value) if key.endswith(("start", "end")) else value) for key, value in WINDOW_SPEC.items()},
        "thresholds": copy.deepcopy(THRESHOLD_SPEC), "verdict": copy.deepcopy(VERDICT_SPEC),
        "slices": [{"name": item["name"], "label": str(item["label"]), "start": _stamp(item["start"]), "end": _stamp(item["end"]),
                    "scored": bool(item["scored"])} for item in slices],
        "candidates": [
            {"code": code, "kind": kind, "run_id": run_id, "config": config, "ai": has_ai, "guard": guard, "label": str(item["label"]),
             "training": None}
            for item, (code, kind, run_id, config, has_ai, guard) in zip(document["candidates"], CANDIDATE_SPEC, strict=True)
        ],
        "training": {"run_id": TRAINING_SPEC[0], "config": TRAINING_SPEC[1], "label": "B_A3 的 9 个种子（只训练一次，只供复用预测，不计分）"},
        "primary": PRIMARY,
    }
    if not smoke:
        return registry
    settings = ai.smoke_params(ai.load_params(load_config(root / TRAINING_SPEC[1])))
    folds, first = settings.folds, settings.folds.oos_start
    registry["window"] = {
        "data_start": settings.data_start, "inventory_start": folds.fit_start, "oos_start": folds.oos_start, "scoring_end": folds.oos_end,
        "replay_end": folds.oos_end, "n_folds": len(ai.build_folds(folds)), "ai_fit_start": folds.fit_start, "ai_n_folds": len(ai.build_folds(folds)),
    }
    registry["slices"] = [  # 三个切片都落在合成样本外窗口内（含不计分的补充观察），起止随样本外起点平移
        {**item, "label": f"{item['label']}（合成窗口）", "start": first + timedelta(days=offset), "end": first + timedelta(days=offset + 3, hours=23)}
        for item, offset in zip(registry["slices"], (5, 25, 45), strict=True)
    ]
    registry["thresholds"] = copy.deepcopy(SMOKE_THRESHOLDS)
    return registry


def _config(registry: dict[str, Any], relative: str, hook: Callable[[dict[str, Any]], dict[str, Any]] | None) -> dict[str, Any]:
    cfg = load_config(registry["root"] / relative)
    return cfg if hook is None else hook(cfg)


# --------------------------------------------------------------------------------------
# 预检之后不允许再变的东西：SHA-256
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(folder: Path) -> dict[str, Any]:
    """一个目录下全部文件的聚合摘要（按相对路径排序，逐个喂入「相对路径 + 文件 SHA-256」）；空目录报错。"""
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if not files:
        raise FileNotFoundError(f"{folder.as_posix()} 下没有任何文件")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return {"n_files": len(files), "n_bytes": sum(path.stat().st_size for path in files), "sha256": digest.hexdigest()}


def input_digests(registry: dict[str, Any]) -> dict[str, Any]:
    """登记文件、适配器审计、全部候选配置与三套导出面板的 SHA-256（冒烟不记：没有真实的面板与审计）。"""
    if registry["smoke"]:
        return {}
    root = registry["root"]
    return {
        "registry": sha256_file(root / REGISTRY), "adapter_audit": sha256_file(root / ADAPTER_AUDIT),
        "configs": {relative: sha256_file(root / relative) for relative in config_paths(registry)},
        "panels": {name: tree_digest(root / PANEL_ROOT / name) for name in PANEL_NAMES},
    }


def public(value: Any) -> Any:
    """登记字典 → 可直接比较与落盘的 JSON 结构。"""
    return json.loads(json.dumps(ar.jsonable(value), ensure_ascii=False))


def load_lock(home: Path) -> dict[str, Any]:
    path = Path(home) / LOCK_NAME
    if not path.exists():
        raise RuntimeError(f"缺少预检锁 {path.as_posix()}：先执行 scripts/run_phase12b_blind.py preflight（只看币池与样本数，不看盈亏）")
    return json.loads(path.read_text(encoding="utf-8"))


def check_lock(registry: dict[str, Any], lock: dict[str, Any]) -> None:
    """训练与回放之前：登记逐项没变、配置 / 审计 / 面板自预检后没有一个字节改动，否则报错（冒烟只核对登记）。"""
    if lock.get("registry") != public({key: value for key, value in registry.items() if key != "root"}):
        raise RuntimeError("登记与预检锁里的不一致：预检之后不得改动登记、窗口、门槛或候选名单")
    if registry["smoke"] or not lock.get("digests"):
        return
    fresh = input_digests(registry)
    changed = [key for key in ("registry", "adapter_audit") if fresh[key] != lock["digests"][key]]
    changed += [f"配置 {key}" for key, value in fresh["configs"].items() if lock["digests"]["configs"].get(key) != value]
    changed += [f"面板 {key}" for key, value in fresh["panels"].items() if (lock["digests"]["panels"].get(key) or {}).get("sha256") != value["sha256"]]
    if changed:
        raise RuntimeError(f"预检之后下列输入发生了改动，盲测不能开跑：{changed}")


# --------------------------------------------------------------------------------------
# 预检：逐月币池、现货匹配、metrics 覆盖与逐折样本数（只看人数与样本数，不回放任何交易）
# --------------------------------------------------------------------------------------
def _by_month(frame: pl.DataFrame, **expressions: pl.Expr) -> dict[datetime, dict[str, Any]]:
    if frame.height == 0:
        return {}
    table = frame.group_by("month_start").agg(**expressions).sort("month_start")
    return {row["month_start"]: {key: row[key] for key in expressions} for row in table.iter_rows(named=True)}


def rule_months(markets: qd.Markets, tri: Any, first: datetime, last: datetime) -> list[dict[str, Any]]:
    """规则三腿逐月的币池人数与候选 / 合格数——与正式回放同一组币池函数、同样只用各月月初之前的历史。Carry / OI_Rev 的「合格」是
    有排名的全部合格数，「币池人数」是其中名次 ≤ Top N 的当月成员数。Carry 另报「数据有效」的候选配对（上市满期且两边缺线达标）
    与其中价格比落在 [ratio_min, ratio_max] 的「现货匹配」对数；OI_Rev 另报币池成员在月初之前 ``missing_window_bars`` 小时内的
    有效 metrics 覆盖（均值与最低）。"""
    cta, carry, oi = tri.cta.universe, tri.carry.universe, tri.oi.universe
    stamps = cu.month_starts(first, last)
    eligible = {stamp: int(cun.monthly_pool(markets.perp, stamp, cta)["eligible"].fill_null(False).sum()) for stamp in stamps}
    cta_pool = _by_month(cun.monthly_pools(markets.perp, first, last, cta), n=pl.len())
    pairs = pair_candidates(markets.perp["symbol"].unique().to_list(), markets.spot["spot_symbol"].unique().to_list())
    valid = (
        (pl.col("n_bars_cum").fill_null(0) >= carry.min_list_bars) & (pl.col("missing_ratio_perp") <= carry.max_missing_ratio)
        & (pl.col("missing_ratio_spot") <= carry.max_missing_ratio)
    )
    matched = valid & (pl.col("n_matched") > 0) & pl.col("ratio_median").is_between(carry.ratio_min, carry.ratio_max).fill_null(False)
    carry_stats = _by_month(
        cu.monthly_universes(markets.perp, markets.spot, pairs, first, last, carry),
        candidates=pl.len(), valid=valid.sum(), matched=matched.sum(), eligible=pl.col("eligible").fill_null(False).sum(),
        pool=(pl.col("pool_rank") <= carry.top_n).sum(),
    )
    in_pool = pl.col("pool_rank") <= oi.top_n
    coverage = (1.0 - pl.col("missing_ratio_metrics")).filter(in_pool)
    oi_stats = _by_month(
        ou.monthly_universes(markets.perp, markets.metrics, first, last, oi), candidates=pl.len(), eligible=pl.col("eligible").fill_null(False).sum(),
        pool=in_pool.sum(), coverage_mean=coverage.mean(), coverage_min=coverage.min(),
    )
    rows: list[dict[str, Any]] = []
    for stamp in stamps:
        c, o = carry_stats.get(stamp, {}), oi_stats.get(stamp, {})
        row: dict[str, Any] = {
            "month": stamp.isoformat(), "cta_pool": int(cta_pool.get(stamp, {}).get("n", 0)), "cta_eligible": eligible[stamp],
            "carry_candidates": int(c.get("candidates", 0)), "carry_valid": int(c.get("valid", 0)), "carry_matched": int(c.get("matched", 0)),
            "carry_match_rate": (c["matched"] / c["valid"]) if c.get("valid") else None,
            "carry_eligible": int(c.get("eligible", 0)), "carry_pool": int(c.get("pool", 0)),
            "oi_candidates": int(o.get("candidates", 0)), "oi_eligible": int(o.get("eligible", 0)), "oi_pool": int(o.get("pool", 0)),
            "oi_metrics_coverage": o.get("coverage_mean"), "oi_metrics_coverage_min": o.get("coverage_min"),
        }
        rows.append(row)
    return rows


def ai_fold_rows(world: ai.World) -> list[dict[str, Any]]:
    """AI 腿逐折的拟合 / 验证 / 测试样本数：带标签样本数（测试段是全部入窗样本窗口数）、覆盖的合约数与自然日数——与训练时
    :func:`src.indep_ai.dataset.split_indices` 取的是同一批行。"""
    table = world.table
    day0 = np.datetime64(table.start.replace(tzinfo=None), "us")

    def block(rows: np.ndarray) -> dict[str, int]:
        if not rows.size:
            return {"n_samples": 0, "n_symbols": 0, "n_days": 0}
        days = (day0 + (table.hour_idx[rows] * 3_600_000_000).astype("timedelta64[us]")).astype("datetime64[D]")
        return {"n_samples": int(rows.size), "n_symbols": int(np.unique(table.symbol_idx[rows]).size), "n_days": int(np.unique(days).size)}

    out: list[dict[str, Any]] = []
    for fold in world.folds:
        fit, val, test = ds.split_indices(table, world.codes, fold.index)
        out.append({
            "fold_id": fold.index, **{name: getattr(fold, name).isoformat() for name in ("fit_start", "fit_end", "val_start", "val_end", "test_start", "test_end")},
            "fit": block(fit), "val": block(val), "test": block(test),
        })
    return out


def feasibility(registry: dict[str, Any], months: list[dict[str, Any]], folds: list[dict[str, Any]]) -> dict[str, Any]:
    """可执行起点与逐折计分判定（修订 01 第 4.2 节）——只看币池人数与样本数。

    * 可执行起点 = 四条腿的月度币池首次全部非空的那个月（Carry 以现货匹配计）；
    * 一折「可执行」当且仅当 AI 的拟合 / 验证 / 测试样本数达到门槛，且该折第一个测试月月初 CTA 与 OI_Rev 的币池非空、Carry 至少有
      1 对现货匹配、数据有效的候选配对；
    * 测试段起点早于「可执行起点与样本外起点中的较晚者」的折整折顺延、不计分，原因逐折记录；之后的折里没达到门槛的只如实标注
      （中间某个月币池为空属于策略在真实数据上的结果，不构成顺延理由）；
    * 测试段起点晚于登记计分终点的折（只供 FTX 补充观察的那一折）永不计分，记在 ``supplementary``；
    * 主计分窗 = 第一个计分折的测试段起点 ~ 登记的计分终点。
    """
    window, th = registry["window"], registry["thresholds"]
    by_month = {row["month"]: row for row in months}
    ready = [
        row["month"] for row in months
        if row["cta_pool"] > 0 and row["oi_pool"] > 0 and row["carry_matched"] >= th["carry_min_pairs"] and row["ai_pool"] > 0
    ]
    if not ready:
        raise RuntimeError("盘点期内没有任何一个月四条腿的币池同时非空：盲测没有可执行起点")
    executable = _stamp(ready[0])
    gated = max(executable, window["oos_start"])
    rows, deferred, caveats, extra = [], [], [], []
    for fold in folds:
        month = max(key for key in by_month if _stamp(key) <= _stamp(fold["test_start"]))
        m, a = by_month[month], th["ai"]
        checks = (
            ("AI 拟合段带标签样本", fold["fit"]["n_samples"], a["fit_min_samples"]), ("AI 拟合段覆盖的合约数", fold["fit"]["n_symbols"], a["fit_min_symbols"]),
            ("AI 拟合段覆盖的自然日数", fold["fit"]["n_days"], a["fit_min_days"]), ("AI 验证段带标签样本", fold["val"]["n_samples"], a["val_min_samples"]),
            ("AI 验证段覆盖的合约数", fold["val"]["n_symbols"], a["val_min_symbols"]), ("AI 测试段币池样本窗口", fold["test"]["n_samples"], a["test_min_windows"]),
            ("CTA 币池人数", m["cta_pool"], 1), ("OI_Rev 币池人数", m["oi_pool"], 1), ("Carry 现货匹配且数据有效的配对", m["carry_matched"], th["carry_min_pairs"]),
        )
        reasons = [f"{label} {value:,} < {limit:,}" for label, value, limit in checks if value < limit]
        start = _stamp(fold["test_start"])
        before, beyond = start < gated, start > _stamp(window["scoring_end"])
        row = {**fold, "first_test_month": month, "executable": not reasons, "reasons": reasons, "scored": not reasons and not before and not beyond}
        rows.append(row)
        if before:
            deferred.append({"fold_id": fold["fold_id"], "test_start": fold["test_start"], "reasons": ["测试段起点早于可执行起点", *reasons]})
        elif beyond:
            extra.append({"fold_id": fold["fold_id"], "test_start": fold["test_start"], "note": "测试段起点晚于计分终点：只供补充观察，永不计分"})
        elif reasons:
            caveats.append({"fold_id": fold["fold_id"], "test_start": fold["test_start"], "reasons": reasons})
    scored = [row for row in rows if row["scored"]]
    if not scored:
        raise RuntimeError(f"没有任何一折可执行（可执行起点 {executable.isoformat()}）：盲测无法计分")
    return {
        "executable_start": executable.isoformat(), "gated_start": gated.isoformat(), "scoring_start": scored[0]["test_start"],
        "scoring_end": window["scoring_end"].isoformat(), "n_scored_folds": len(scored), "folds": rows, "deferred": deferred, "caveats": caveats, "supplementary": extra,
    }


def inventory(registry: dict[str, Any], *, console: Console | None = None, config_hook: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """预检的计算部分（**不落盘**）：逐月盘点四条腿的币池与样本数、逐折门槛与可执行起点——不回放任何交易、不看任何盈亏。四条腿的币池用
    B_Q1 那份配置里的同一组参数。:func:`preflight` 把返回的字典原样写成预检锁。"""
    con, window = _console(console), registry["window"]
    params = qd.load_quad_params(_config(registry, candidate(registry, "B_Q1")["config"], config_hook), run_id="preflight")
    if registry["smoke"]:
        markets, params = qd.smoke_windows(params, qd.synthetic_markets(params.tri.seed))
        settings = ai.smoke_params(params.ai)
    else:
        markets, settings = qd.load_markets(params), params.ai
    assert settings is not None and params.tri.oi is not None
    con.print(f"[1/2] 逐月盘点 {window['inventory_start']:%Y-%m-%d} ~ {window['replay_end']:%Y-%m-%d}：CTA / Carry / OI_Rev / AI 四条腿的币池与样本数 ...")
    months = rule_months(markets, params.tri, window["inventory_start"], window["replay_end"])
    world = ai.build_world(settings, smoke=registry["smoke"], panel=markets.perp)
    counts = ds.sample_inventory(world.table, world.universe, world.folds, settings.window, settings.universe.top_n)
    ai_months = {row["month_start"]: row for row in counts["months"]}
    for row in months:  # AI 腿的逐月币池（月初刷新，与训练时同一组函数）
        info = ai_months.get(row["month"])
        row.update(ai_candidates=info["candidates"] if info else 0, ai_qualified=info["qualified"] if info else 0, ai_pool=info["members"] if info else 0)
    folds = ai_fold_rows(world)
    con.print(f"[2/2] 逐折门槛：{len(folds)} 折 × 拟合 / 验证 / 测试样本数 → 可执行起点与主计分窗 ...")
    decision = feasibility(registry, months, folds)
    info = qd.data_info(markets, smoke=registry["smoke"], source=params.tri.carry.perp_panel_dir)
    return {
        "stage": STAGE, "smoke": registry["smoke"], "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "registry": public({key: value for key, value in registry.items() if key != "root"}), "digests": input_digests(registry),
        "data": {key: info[key] for key in ("source", "n_perp_rows", "n_perp_symbols", "n_spot_rows", "n_metrics_rows", "start", "end")},
        "pool_caps": {"cta": params.tri.cta.universe.top_n, "carry": params.tri.carry.universe.top_n, "oi": params.tri.oi.universe.top_n, "ai": settings.universe.top_n},
        "thresholds": registry["thresholds"], "months": months, "ai_funnel": counts["totals"], "pnl_computed": False, **decision,
    }


def preflight(registry: dict[str, Any], home: Path, *, console: Console | None = None, config_hook: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """盲测预检：盘点逐月币池与逐折样本数（**不回放任何交易、不看任何盈亏**），按登记的门槛定出可执行起点与主计分窗，写成预检锁
    ``<home>/blind_window_lock.json`` 与 ``<home>/blind_preflight.md``；锁已存在即拒绝（计算在 :func:`inventory`，落盘之前不碰 ``home``）。"""
    home = Path(home)
    if (home / LOCK_NAME).exists():
        raise RuntimeError(
            f"{(home / LOCK_NAME).as_posix()} 已存在：可执行起点一经预检产出即锁定，之后不得改动（确需重做预检，须研发团队确认后先移走旧锁）"
        )
    lock = inventory(registry, console=console, config_hook=config_hook)
    decision = {key: lock[key] for key in ("executable_start", "scoring_start", "scoring_end", "n_scored_folds", "deferred")}
    home.mkdir(parents=True, exist_ok=True)
    (home / LOCK_NAME).write_text(json.dumps(public(lock), ensure_ascii=False, indent=2), encoding="utf-8")
    (home / PREFLIGHT_NAME).write_text(preflight_markdown(lock), encoding="utf-8")
    _console(console).print(
        f"      可执行起点 {decision['executable_start'][:10]}；主计分窗 {decision['scoring_start'][:10]} ~ {decision['scoring_end'][:10]}"
        f"（{decision['n_scored_folds']} 折计分，{len(decision['deferred'])} 折顺延）；预检锁已写入 {(home / LOCK_NAME).as_posix()}"
    )
    return lock


def _int(value: Any) -> str:
    return "-" if value is None else f"{int(value):,}"


def _num(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def pool_span(lock: dict[str, Any]) -> str:
    """主计分窗内各腿月度币池人数的最小值 ~ 最大值，以及不足规模上限 Top N 的月份数（只数主计分窗内的月份）。"""
    caps = lock["pool_caps"]
    inside = [row for row in lock["months"] if _stamp(lock["scoring_start"]) <= _stamp(row["month"]) <= _stamp(lock["scoring_end"])]
    parts = []
    for leg, label in (("cta", "CTA"), ("carry", "Carry"), ("oi", "OI_Rev"), ("ai", "AI")):
        sizes = [row[f"{leg}_pool"] for row in inside]
        short = sum(size < caps[leg] for size in sizes)
        parts.append(f"{label} {min(sizes)} ~ {max(sizes)}" + (f"（{short} 个月不足 Top {caps[leg]}）" if short else ""))
    return "；".join(parts)


def preflight_markdown(lock: dict[str, Any]) -> str:
    """预检报告：逐月盘点与逐折门槛两张表（只有人数与样本数，不含任何盈亏）。"""
    window, months, caps = lock["registry"]["window"], lock["months"], lock["pool_caps"]
    head = [
        "# 阶段十二-B 盲测预检：逐月币池与逐折样本数（只看人数与样本数，不含任何盈亏）", "",
        f"- 生成时间：{lock['created_at']}；预检不回放任何交易，也不提供任何修改规则的入口。",
        f"- 盘点区间：{window['inventory_start'][:10]} ~ {window['replay_end'][:10]}；主计分窗的标称起点 {window['oos_start'][:10]}。",
        f"- 可执行起点（四条腿的月度币池首次全部非空的月份，Carry 以现货匹配计）：**{lock['executable_start'][:10]}**；"
        f"主计分窗：**{lock['scoring_start'][:10]} ~ {lock['scoring_end'][:10]}**（{lock['n_scored_folds']} 折计分）。",
        "- 可行性门槛（工程侧预登记，请研发团队确认）："
        + json.dumps(lock["thresholds"], ensure_ascii=False),
    ]
    if lock["deferred"]:
        head.append("- 整折顺延、不计分：" + "；".join(f"第 {row['fold_id'] + 1} 折（{row['test_start'][:10]} 起）——{'、'.join(row['reasons'])}" for row in lock["deferred"]))
    if lock["caveats"]:
        head.append(
            "- 主计分窗内未达门槛、如实标注的折（不计入计分折数，但它的小时照常落在主计分窗的净值路径里）："
            + "；".join(f"第 {row['fold_id'] + 1} 折——{'、'.join(row['reasons'])}" for row in lock["caveats"])
        )
    if lock.get("supplementary"):
        head.append("- 不计分的补充观察折：" + "；".join(f"第 {row['fold_id'] + 1} 折（{row['test_start'][:10]} 起）——{row['note']}" for row in lock["supplementary"]))
    head.append("- 主计分窗内各腿月度币池人数（最小 ~ 最大；不足规模上限 Top N 的月份数）：" + pool_span(lock))
    monthly = [
        [
            row["month"][:10], _int(row["cta_pool"]), _int(row["cta_eligible"]), _int(row["carry_candidates"]), _int(row["carry_valid"]),
            _int(row["carry_matched"]), "-" if row["carry_match_rate"] is None else f"{100 * row['carry_match_rate']:.1f}%", _int(row["carry_eligible"]),
            _int(row["carry_pool"]), _int(row["oi_candidates"]), _int(row["oi_eligible"]), _int(row["oi_pool"]),
            f"{_num(row['oi_metrics_coverage'], 3)} / {_num(row['oi_metrics_coverage_min'], 3)}", _int(row["ai_candidates"]),
            _int(row["ai_qualified"]), _int(row["ai_pool"]),
        ]
        for row in months
    ]
    folds = [
        [
            str(row["fold_id"] + 1), f"{row['test_start'][:10]} ~ {row['test_end'][:10]}",
            f"{_int(row['fit']['n_samples'])} / {_int(row['fit']['n_symbols'])} / {_int(row['fit']['n_days'])}",
            f"{_int(row['val']['n_samples'])} / {_int(row['val']['n_symbols'])}", _int(row["test"]["n_samples"]), row["first_test_month"][:10],
            "是" if row["executable"] else "否",
            "计分" if row["scored"] else ("顺延" if row["test_start"] < lock["gated_start"] else ("补充观察" if row["test_start"] > lock["scoring_end"] else "标注")),
            "、".join(row["reasons"]) if row["reasons"] else "-",
        ]
        for row in lock["folds"]
    ]
    lines = [*head, "", "## 一、逐月盘点（CTA / Carry / OI_Rev / AI 的月度币池人数与候选、合格数）", "",
             "Carry 的「现货匹配」= 上市满期且两边缺线达标的候选配对里，月初之前 30 天价格比中位数落在 [0.85, 1.15] 的对数；"
             "OI_Rev 的「有效 metrics 覆盖」= 当月币池成员在月初之前 720 小时内币本位持仓量为正的小时占比（均值 / 最低）。", "",
             ar.md_table(
                 [
                     "月份", f"CTA 币池（Top {caps['cta']}）", "CTA 合格", "Carry 候选", "Carry 数据有效", "Carry 现货匹配", "匹配率", "Carry 合格",
                     f"Carry 套利池（Top {caps['carry']}）", "OI 候选", "OI 合格", f"OI 币池（Top {caps['oi']}）", "OI 成员 metrics 覆盖（均 / 低）",
                     "AI 候选", "AI 合格", f"AI 币池（Top {caps['ai']}）",
                 ], monthly,
             ), "", "## 二、逐折门槛（AI 的拟合 / 验证 / 测试样本数与首个测试月的规则腿币池）", "",
             ar.md_table(
                 ["折", "测试段", "AI 拟合：样本 / 合约 / 自然日", "AI 验证：样本 / 合约", "AI 测试窗口", "首个测试月", "可执行", "处置", "未达门槛项"],
                 folds,
             ), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 训练与回放：每个候选只跑一次
# --------------------------------------------------------------------------------------
def window_kind(registry: dict[str, Any], lock: dict[str, Any]) -> dict[str, str]:
    """各场汇总报告抬头用的窗口性质与判决说明。盲测窗不是历史研究对照窗：单场汇总里的 Gate 3 只是描述，判决只在横向对比里。"""
    window = registry["window"]
    note = (  # 不带「窗口性质：」前缀：各报告模块在抬头自己加（与 research_window_note 的口径一致）
        f"盲测窗——主计分窗 {ar.clock(lock['scoring_start'])} ~ {ar.clock(window['scoring_end'].isoformat())} UTC 事前锁定，从未检视、从未调参；"
        f"回放跨度 {ar.clock(window['oos_start'].isoformat())} ~ {ar.clock(window['replay_end'].isoformat())}"
        + ("" if window["replay_end"] == window["scoring_end"] else "（最后一段只供 FTX 补充观察，永不计分）")
        + (f"；测试段起点早于可执行起点 {ar.clock(lock['gated_start'])} 的 {len(lock['deferred'])} 折整折顺延、不计分" if lock["deferred"] else "")
        + "。"
    )
    gate = (
        "盲测窗上的 Gate 3 只是按阶段十二-A 的及格线做的描述（覆盖整个回放跨度，含补充观察段），不构成验收；阶段十二-B 的判决只看 "
        f"{REPORT_DIR}/comparison.md（0.08% 基准档、主计分窗、事前锁死的 Strong Pass / Conditional Pass / Fail 门槛）"
    )
    return {"label": BLIND_LABEL, "note": note, "gate_note": gate}


def _assert_unrun(run_id: str, *folders: Path) -> None:
    existing = [folder.as_posix() for folder in folders if folder.exists()]
    if existing:
        raise RuntimeError(
            f"{run_id} 已经运行过（{'、'.join(existing)}）：预登记的盲测候选只跑一次，不覆盖。若因工程缺陷（不是结果好坏）必须重跑，"
            "先把旧目录改名留档再重新执行——重跑原因与前后两份结果都要如实写进对比报告"
        )


def _ai_report_dir(registry: dict[str, Any], settings: ai.AiParams, run_id: str, home: Path) -> Path:
    """AI 线汇总的落盘目录：正式运行是 ``reports/indep_ai/<run_id>/``（随代码入库）；冒烟只在临时工作区的 ``home/indep_ai/``。"""
    return Path(home) / "indep_ai" / run_id if registry["smoke"] else settings.reports_dir / run_id


def joint_report_dir(registry: dict[str, Any], params: qd.QuadParams, run_id: str, home: Path) -> Path:
    """联合层汇总的落盘目录：正式运行是 ``reports/joint/<run_id>/``（随代码入库）；冒烟只在临时工作区的 ``home/joint/``。"""
    return Path(home) / "joint" / run_id if registry["smoke"] else params.tri.reports_dir / run_id


def _settings(registry: dict[str, Any], cfg: dict[str, Any]) -> ai.AiParams:
    formal = ai.load_params(cfg)
    return ai.smoke_params(formal) if registry["smoke"] else formal


def _settle(registry: dict[str, Any], settings: ai.AiParams, summary: dict[str, Any], run_id: str) -> Path:
    """独立 AI 线入口落盘的目录 → ``<output_dir>/<run_id>``。冒烟时入口写的是按模型种类共享的 ``smoke_<kind>``，这里整目录挪到本运行名下
    （链上的下一步按运行名复用预测）。返回最终目录。"""
    written, target = settings.output_dir / str(summary["run_id"]), settings.output_dir / run_id
    if written != target:
        assert registry["smoke"]
        _assert_unrun(run_id, target)
        shutil.move(str(written), str(target))
    return target


def _land_ai_report(
    registry: dict[str, Any], lock: dict[str, Any], home: Path, cfg: dict[str, Any], settings: ai.AiParams, run_id: str, summary: dict[str, Any],
    out_dir: Path, label: str,
) -> dict[str, Any]:
    """AI 线汇总的抬头：标阶段十二-B、写窗口性质与判决说明（独立 AI 线的报告模块原样不动，这里只在前面加一段并改 ``stage``）。"""
    kind = window_kind(registry, lock)
    summary["stage"] = f"{AI_STAGE_PREFIX}{label} · {summary.get('stage') or ar.STAGE_P9}"
    summary["window_kind"] = dict(kind)
    markdown = (
        f"> **窗口性质：{kind['note'].removeprefix('窗口性质：')}**\n>\n> **{kind['gate_note']}**\n>\n"
        "> 本场的全部指标覆盖整个回放跨度；主计分窗上的指标与阶段判决只在横向对比里计算。\n\n" + ar.summary_markdown(summary)
    )
    for folder in (_ai_report_dir(registry, settings, run_id, home), out_dir):
        ai.write_summary_files(folder, summary, markdown, cfg, settings)
    return summary


def train(
    registry: dict[str, Any], lock: dict[str, Any], home: Path, *, console: Console | None = None,
    config_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """B_A3 的 9 个种子各训一遍（独立 AI 线的入口，按单模型逐种子落盘样本外预测）；只训练一次——已经跑过、或预检之后输入有任何改动即报错。"""
    con, spec = _console(console), registry["training"]
    check_lock(registry, lock)
    cfg = _config(registry, spec["config"], config_hook)
    settings = _settings(registry, cfg)
    out_dir, report_dir = settings.output_dir / spec["run_id"], _ai_report_dir(registry, settings, spec["run_id"], home)
    _assert_unrun(spec["run_id"], out_dir, report_dir)
    con.print(f"[1/2] {spec['label']}：{len(ai.build_folds(settings.folds))} 折 × {len(settings.seeds)} 个种子滚动训练 ...")
    summary = ai.run_indep_ai(cfg, smoke=registry["smoke"], console=con, write_report=False)
    out_dir = _settle(registry, settings, summary, spec["run_id"])
    return _land_ai_report(registry, lock, home, cfg, settings, spec["run_id"], summary, out_dir, spec["label"])


def _file_tag(tag: str) -> str:
    return tag if tag == bt.MAKER else f"cost{tag.rstrip('%')}"


def _gap(left: Any, right: Any) -> float:
    if left is None or right is None:
        return 0.0 if left is right else float("inf")
    return abs(float(left) - float(right))


def land_tier_ledgers(
    registry: dict[str, Any], formal: ai.AiParams, settings: ai.AiParams, seeds_dir: Path, out_dir: Path, summary: dict[str, Any],
) -> dict[str, Any]:
    """B_A3 各档账本落盘。独立 AI 线的入口只落盘基准档账本；这里用同一份集成预测、同一套规则与费率把各档账本各重放一遍**只为落盘**
    （横向对比要在主计分窗——截尾的权益路径——上算各档指标）。两道核对，任何一处对不上即报错：基准档重放的账本与正式运行落盘的
    ``ledger_base_<组>.csv`` 逐位相同；每一档重放的指标与刚生成的汇总里的指标逐位相同。复用预测照旧过两道闸（配置闸用正式参数
    ``formal``，与独立 AI 线入口的 ``--reuse-preds`` 相同）。"""
    world = ai.build_world(settings, smoke=registry["smoke"])
    members, _ = ai.load_reused_members(world, settings, [(seeds_dir, ai.check_reuse_config(formal, seeds_dir))], smoke=registry["smoke"])
    table, base, landed = world.table, settings.cost.base_tag, {}
    keys = ("sharpe", "ann_vol", "total_return", "max_drawdown", "max_drawdown_hourly")
    for rep, group in zip(settings.repetitions, settings.ensemble_groups or (), strict=True):
        ensemble = ai.ensemble_predictions(table, [members[seed] for seed in group], seeds=group)
        rows = np.asarray(ensemble["rows"])
        preds = bt.Predictions(table.hour_idx[rows], table.symbol_idx[rows], ensemble["pred"], table.sigma_day[rows])
        for tag, cost in settings.cost.levels.items():
            result = bt.run_backtest(world.dense, world.universe.pools, preds, settings.rules, cost, start=world.oos_start, end=world.oos_end)
            metrics = bt.evaluate(result, btc_ret=world.btc_ret, shock_top_quantile=settings.shock_top_quantile)["metrics"]
            theirs = summary["runs"][rep]["levels"][tag]["metrics"]
            gap = max(_gap(metrics[key], theirs.get(key)) for key in keys)
            if gap != 0.0:
                raise RuntimeError(f"B_A3 {rep} 的 {tag} 档重放与正式运行的指标对不上（最大偏差 {gap!r}）：各档账本不能落盘")
            path = out_dir / (f"ledger_base_{rep}.csv" if tag == base else f"ledger_{_file_tag(tag)}_{rep}.csv")
            equity = result.ledger["equity"].to_numpy()
            if tag == base:
                stored = pl.read_csv(path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
                if stored.height != result.ledger.height or not np.array_equal(stored["equity"].to_numpy(), equity):
                    raise RuntimeError(f"B_A3 {rep} 的基准档重放与正式运行落盘的 {path.name} 对不上：各档账本不能落盘")
            else:
                result.ledger.write_csv(path)
            landed[f"{tag}|{rep}"] = {"file": path.name, "n_rows": int(result.ledger.height)}
    return landed


def _replay_ai(
    registry: dict[str, Any], lock: dict[str, Any], home: Path, cand: dict[str, Any], con: Console,
    config_hook: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    cfg = _config(registry, cand["config"], config_hook)
    settings, run_id = _settings(registry, cfg), cand["run_id"]
    seeds = settings.output_dir / registry["training"]["run_id"]
    if not (seeds / "summary.json").exists():
        raise RuntimeError(f"缺少 {seeds.as_posix()}：先执行 scripts/run_phase12b_blind.py train（B_A3 的 9 个种子只训练一次）")
    out_dir, report_dir = settings.output_dir / run_id, _ai_report_dir(registry, settings, run_id, home)
    _assert_unrun(run_id, out_dir, report_dir)
    con.print(f"[1/2] {cand['label']}：复用 {seeds.as_posix()} 的样本外预测（两道闸），{len(settings.ensemble_groups or ())} 个集成组 × 5 档成本 ...")
    summary = ai.run_indep_ai(cfg, smoke=registry["smoke"], console=con, write_report=False, reuse_preds=seeds)
    out_dir = _settle(registry, settings, summary, run_id)
    con.print("[2/2] 各档账本落盘（基准档与正式运行逐位核对）...")
    summary["tier_ledgers"] = land_tier_ledgers(registry, ai.load_params(cfg), settings, seeds, out_dir, summary)
    return _land_ai_report(registry, lock, home, cfg, settings, run_id, summary, out_dir, cand["label"])


def _replay_joint(
    registry: dict[str, Any], lock: dict[str, Any], home: Path, cand: dict[str, Any], con: Console,
    config_hook: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    cfg, run_id = _config(registry, cand["config"], config_hook), cand["run_id"]
    params = qd.load_quad_params(cfg, run_id=run_id)
    _assert_unrun(run_id, params.tri.output_dir / run_id, joint_report_dir(registry, params, run_id, home))
    con.print(f"[1/1] {cand['label']}：四支柱统一账户逐小时联合回放 × 5 档成本 × {len(params.units)} 个重复单元 ...")
    summary = qd.run_phase12a_quad(
        cfg, smoke=registry["smoke"], run_id=run_id, console=con, stress=False, zero_check=False,  # 不做双冲击压力重放；盲测窗不是 T3_ASVOL 那一窗
        window_kind=window_kind(registry, lock), write_report=not registry["smoke"],
    )
    if registry["smoke"]:  # 冒烟：把汇总落进临时工作区，让横向对比的读取路径也跑一遍（不写 reports/）
        _, params = qd.smoke_windows(qd.load_quad_params(cfg, run_id=run_id), qd.synthetic_markets(params.tri.seed))
        qd._write_summary_files(joint_report_dir(registry, params, run_id, home), params, summary, qr.summary_markdown(summary, params), cfg)
    return summary


def replay(
    registry: dict[str, Any], lock: dict[str, Any], home: Path, code: str, *, console: Console | None = None,
    config_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """回放一个已登记的候选（只跑一次）：B_A3 复用 ``train`` 落盘的预测；四个联合候选同样复用这份预测。预检之后登记、配置或面板有
    任何改动，或者该候选已经跑过，直接报错。不做双冲击压力重放（OI 事件窗口只属于历史研究对照窗的审计）。"""
    if code not in CODES:
        raise ValueError(f"未登记的候选 {code!r}：只有 {CODES}")
    check_lock(registry, lock)
    cand, con = candidate(registry, code), _console(console)
    if cand["kind"] == "ai_line":
        return _replay_ai(registry, lock, home, cand, con, config_hook)
    return _replay_joint(registry, lock, home, cand, con, config_hook)


def run_state(registry: dict[str, Any], home: Path, config_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, Any]:
    """各步是否已经落盘（只读）：预检锁、训练运行与五个候选各自的明细 / 汇总目录。"""
    home = Path(home)
    folders: dict[str, tuple[Path, ...]] = {"preflight": (home / LOCK_NAME,)}
    settings = _settings(registry, _config(registry, registry["training"]["config"], config_hook))
    folders[registry["training"]["run_id"]] = (
        settings.output_dir / registry["training"]["run_id"], _ai_report_dir(registry, settings, registry["training"]["run_id"], home),
    )
    for cand in registry["candidates"]:
        if cand["kind"] == "ai_line":
            settings = _settings(registry, _config(registry, cand["config"], config_hook))
            folders[cand["code"]] = (settings.output_dir / cand["run_id"], _ai_report_dir(registry, settings, cand["run_id"], home))
        else:
            params = qd.load_quad_params(_config(registry, cand["config"], config_hook), run_id=cand["run_id"])
            folders[cand["code"]] = (params.tri.output_dir / cand["run_id"], joint_report_dir(registry, params, cand["run_id"], home))
    return {name: {"done": all(folder.exists() for folder in paths), "folders": [folder.as_posix() for folder in paths]} for name, paths in folders.items()}


def smoke_workspace(
    folder: Path, root: Path | str = REPO_ROOT,
) -> tuple[dict[str, Any], Path, Callable[[dict[str, Any]], dict[str, Any]]]:
    """冒烟工作区：``<folder>/outputs``（明细）与 ``<folder>/home``（预检锁与冒烟汇总）；配置钩子把全部输出目录指到工作区。
    返回 ``(合成日历的登记, home, 配置钩子)``。"""
    folder = Path(folder).resolve()
    home, outputs = folder / "home", folder / "outputs"
    home.mkdir(parents=True, exist_ok=False)
    outputs.mkdir()

    def hook(cfg: dict[str, Any]) -> dict[str, Any]:
        cfg = copy.deepcopy(cfg)
        cfg["run"] = {**cfg["run"], "output_dir": str(outputs), "reports_dir": str(folder / "reports")}
        if isinstance(cfg.get("ai"), dict) and isinstance(cfg["ai"].get("run"), dict):
            cfg["ai"]["run"] = {**cfg["ai"]["run"], "output_dir": str(outputs), "reports_dir": str(folder / "reports")}
        return cfg

    return load_registry(root, smoke=True), home, hook


__all__ = [
    "ADAPTER_AUDIT", "AI_STAGE_PREFIX", "BLIND_LABEL", "CANDIDATE_SPEC", "CODES", "LOCK_NAME", "PANEL_NAMES", "PANEL_ROOT", "PREFLIGHT_NAME", "PRIMARY",
    "JOINT_CODES", "REGISTRY", "REPORT_DIR", "SLICE_SPEC", "STAGE", "THRESHOLD_SPEC", "TRAINING_SPEC", "VERDICT_SPEC", "WINDOW_SPEC", "ai_fold_rows",
    "candidate", "check_lock", "config_paths", "inventory", "joint_report_dir", "feasibility", "input_digests", "land_tier_ledgers", "load_lock", "load_registry", "preflight",
    "preflight_markdown", "pool_span", "public", "replay", "rule_months", "run_state", "sha256_file", "smoke_workspace", "train", "tree_digest", "window_kind",
]


