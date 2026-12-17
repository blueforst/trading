"""【CS_BASIS · 横向对比】R15_B1 / R15_B2 / R15_B3 三场受控实验的同台对比与六项独立通关准入门槛判定
（docs/PHASE15A_CS_BASIS_SPEC.md 第 5 节；脚本入口 ``scripts/compare_phase15_basis_ls.py``）。

只读已入库的运行汇总与本地明细，不重跑、不重算回测、不调参，生成 ``reports/basis_ls/phase15a_cs_basis/comparison.md`` 与
``comparison.json``：

* 总表：5 档成本净夏普、全窗 / 近期 0.08% 基准净夏普、日线最大回撤、年化收益、年化单边换手、手续费拖拽、账本恒等式误差；
* 三段时代与三大历史崩盘切片（519 / LUNA / FTX）、相位敏感性（24H 报 6 个 UTC 小时，72H 报 3 个日历起始相位）；
* 与现役纯规则冠军 ``T3_ASVOL``（重叠窗 2023-12 ~ 2026-05）及与 ``P13_BASE``（全窗、3 个集成组）的日收益相关性；
* 规格书第 5 节的六项准入门槛逐场判定（开发验证窗 ``2021-03 ~ 2026-05``、0.08% 基准档；通过也不解封 ``2026-06-01+``）。

数据来源与分支隔离的唯一例外
----------------------------
本包不得导入其他分支，所以本模块只读两处**已落盘产物**：``T3_ASVOL`` 的入库汇总与本地逐日净值
（``reports/portfolio/p9_ctrl_t3_acct_svol`` + ``outputs/p9_ctrl_t3_acct_svol/daily_nav.csv``，读前交叉核对）与 ``P13_BASE`` 的入库汇总
（``reports/indep_ai/p13a_base/summary.json``，日收益序列就在汇总里）。这是 ``src/basis_ls`` 里唯一出现其他分支 ``reports/`` /
``outputs/`` 路径的模块（``tests/test_phase15a_basis_ls.py`` 的 AST 静态测试据此登记）。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 与 ``P13_BASE`` 的相关性：``P13_BASE`` 有 3 个集成组账本，门槛取 ``|跨组中位 ρ| <= 0.25``（与阶段十三 / 十四的晋级判定同一口径），
   表里另报逐组 ρ 与 max abs；
2. 年化单边换手 = 月度单边换手 × 12（与独立 AI 线同一算式）；近期夏普只在切片内计算（切片首日净值记 1）；
3. 门槛第 6 项里的 Gate 1（全量测试与 Ruff）由调用方如实告知（``--gate-1``），本模块只复核封存声明与账本恒等式误差。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC
from . import report as rp
from .backtester import DAY_PHASES, HOUR_PHASES, sharpe_of

Block = rp.Block  # 一张表：(标题, 说明, 表头, 行)

OUT_DIR = "reports/basis_ls/phase15a_cs_basis"
RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)
    ("R15_B1", "r15_b1_funding_cs"), ("R15_B2", "r15_b2_basis_cs"), ("R15_B3", "r15_b3_composite_72h"),
)
T3_CODE, T3_RUN_ID, T3_NAV_COLUMN = "T3_ASVOL", "p9_ctrl_t3_acct_svol", "portfolio_0.0008"
P13_CODE, P13_RUN_ID = "P13_BASE", "p13a_base"
P13_SUMMARY = "reports/indep_ai/p13a_base/summary.json"  # 只读例外：P13_BASE 的入库汇总
T3_SUMMARY = "reports/portfolio/p9_ctrl_t3_acct_svol/summary.json"  # 只读例外：T3_ASVOL 的入库汇总
T3_DAILY_NAV = "outputs/p9_ctrl_t3_acct_svol/daily_nav.csv"  # 只读例外：T3_ASVOL 的本地逐日净值（基准成本档）
BASE_TAG = "0.0800%"
LEVEL_TAGS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}
SCORE_START, SCORE_END, N_DAYS = "2021-03-01", "2026-05-31", 1918
RECENT: tuple[str, str, str] = ("2023-12 ~ 2026-05（近期）", "2023-12-01", "2026-05-31")
ERAS: tuple[tuple[str, str, str], ...] = (
    ("2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX）", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11（低波动震荡筑底）", "2022-12-01", "2023-11-30"), RECENT,
)
CRASHES: tuple[tuple[str, str, str], ...] = (("519", "2021-05-12", "2021-05-25"), ("LUNA", "2022-05-07", "2022-05-18"), ("FTX", "2022-11-06", "2022-11-16"))
GATE: dict[str, float] = {  # 规格书第 5 节的六项门槛（第 6 项的账本恒等式上限在这里，其余由 Gate 1 / 封存声明组成）
    "full_sharpe": 0.80, "recent_sharpe": 0.60, "mdd": 0.20, "turnover": 60.0, "corr_t3": 0.20, "corr_p13": 0.25, "identity": 1e-9,
}
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
GATE_1_LABELS: dict[str, str] = {"passed": "通过", "failed": "未通过", "unknown": "未知"}
LOCKED: dict[str, Any] = {  # 规格书第 2 ~ 4 节锁定的常数（逐场快照核对）
    "universe": {"min_list_bars": 4320, "adv_window_bars": 720, "min_adv_usd": 50_000_000.0, "top_n": 20, "missing_window_bars": 168, "max_missing_ratio": 0.05},
    "signals": {"funding_window_bars": 72, "basis_window_bars": 24, "winsor": [0.05, 0.95], "min_members": 6, "vol_window_bars": 480},
    "per_run": {
        "R15_B1": {"factors": ["funding"], "weights": [1.0], "rebalance_hours": 24, "signal_clock_hours": 4},
        "R15_B2": {"factors": ["basis"], "weights": [1.0], "rebalance_hours": 24, "signal_clock_hours": 4},
        "R15_B3": {"factors": ["funding", "basis"], "weights": [0.5, 0.5], "rebalance_hours": 72, "signal_clock_hours": 24},
    },
    "trading": {
        "entry_z": 0.85, "exit_z": 0.20, "rebalance_deadband": 0.03, "target_vol_ann": 0.12, "n_eff": 6.0, "max_single_weight": 0.15,
        "max_gross_leverage": 1.00, "net_exposure_cap": 0.15, "sigma_min": 0.01, "sigma_max": 0.30, "stale_hours": 24,
        "portfolio_vol_target_ann": 0.12, "portfolio_vol_lookback_days": 20, "portfolio_vol_min_days": 15, "portfolio_vol_scale_min": 0.25,
        "portfolio_vol_scale_max": 1.00,
    },
    "cost": {"fee_one_way": 0.0008, "stress_levels": [0.0005, 0.0008, 0.0010, 0.0015], "maker_one_way": 0.0003, "maker_taker_one_way": 0.0008},
}
CHECKS: tuple[tuple[str, str], ...] = (  # (键, 门槛第 N 项的表头)：顺序即规格书第 5 节的 1 ~ 6
    ("full_sharpe", "全窗 0.08% 基准净夏普 ≥ 0.80"),
    ("recent_sharpe", "近期（2023-12 ~ 2026-05）0.08% 基准净夏普 ≥ 0.60"),
    ("mdd", "全窗日线最大回撤 ≤ 20.0%"),
    ("turnover", "年化单边换手率 ≤ 60.0×"),
    ("corr", "与 T3_ASVOL（重叠窗）相关性绝对值 ≤ 0.20 且与 P13_BASE（全窗）≤ 0.25"),
    ("hard", "Gate 1、封存红线、AST 隔离与账本恒等式（< 1e-9）100% 通过"),
)


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少入库汇总：{path.as_posix()}")
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(root: Path, folder: str, run_id: str) -> dict[str, Any]:
    path = root / folder / run_id / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"缺少配置快照：{path.as_posix()}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        raise ValueError(f"{path.as_posix()} 的 config 段不是配置映射")
    return config


def _slice(dates: list[str], returns: list[float], start: str, end: str) -> dict[str, Any]:
    """一段闭区间上的日收益统计：天数、复利净收益、年化夏普、区间内日线最大回撤。"""
    values = np.asarray([value for day, value in zip(dates, returns, strict=True) if start <= day <= end], dtype=float)
    if not values.size:
        return {"n_days": 0, "total_return": None, "sharpe": None, "max_drawdown": None}
    nav = np.concatenate(([1.0], np.cumprod(1.0 + values)))
    return {
        "n_days": int(values.size), "total_return": float(nav[-1] - 1.0), "sharpe": float(sharpe_of(values)) if values.size >= 2 else None,
        "max_drawdown": float(np.min(nav / np.maximum.accumulate(nav) - 1.0)),
    }


def _rho(left: tuple[list[str], list[float]], right: tuple[list[str], list[float]]) -> tuple[float | None, int, list[str]]:
    """两组日收益在共同日期上的皮尔逊相关系数、共同天数与共同日期（不足 3 天或任一侧方差为 0 时系数记 None）。"""
    table = {day: value for day, value in zip(*left, strict=True)}
    pairs = [(day, table[day], value) for day, value in zip(*right, strict=True) if day in table]
    if len(pairs) < 3:
        return None, len(pairs), [day for day, _, _ in pairs]
    a, b = (np.asarray([pair[k] for pair in pairs], dtype=float) for k in (1, 2))
    if a.std() == 0.0 or b.std() == 0.0:
        return None, len(pairs), [day for day, _, _ in pairs]
    return float(np.corrcoef(a, b)[0, 1]), len(pairs), [day for day, _, _ in pairs]


def _med(values: list[float | None]) -> float | None:
    picked = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.median(picked)) if picked else None


def _pct(value: Any, digits: int = 2) -> str:
    return rp.pct(value, digits)


def _signed(value: Any, digits: int = 3) -> str:
    return rp.DASH if value is None or not math.isfinite(float(value)) else f"{float(value):+.{digits}f}"


def _num(value: Any, digits: int = 2) -> str:
    return rp.fmt(value, digits)


# --------------------------------------------------------------------------------------
# 读取与核对
# --------------------------------------------------------------------------------------
def load_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场 CS_BASIS 实验的入库汇总与配置快照（日收益序列就在汇总里）。"""
    summary = _read_summary(root / rp.STAGE_DIR / run_id / "summary.json")
    config = _snapshot(root, rp.STAGE_DIR, run_id)
    base = summary["levels"][BASE_TAG]
    return {
        "code": code, "run_id": run_id, "stage": summary.get("stage"), "smoke": summary.get("smoke"), "window": dict(summary["window"]),
        "signals": dict(summary["signals"]), "trading": {key: summary["trading"].get(key) for key in (
            "rebalance_hours", "phase_order", "entry_z", "exit_z", "rebalance_deadband", "net_exposure_cap", "max_gross_leverage",
            "portfolio_vol_target_ann")}, "config": config, "levels": summary["levels"], "phases": summary["phases"],
        "phase_order": list(summary["trading"]["phase_order"]), "series": ([str(day) for day in base["daily_dates"]], list(base["daily_returns"])),
        "coverage": dict(summary["coverage"]), "pool": dict(summary["pool"]), "created_at": summary.get("created_at"),
    }


def _public(run: dict[str, Any]) -> dict[str, Any]:
    """进 comparison.json 的部分：不带各档 / 各相位的日收益序列（明细留在入库汇总与本地产物里）。"""
    out = {key: value for key, value in run.items() if key not in ("levels", "phases", "series")}
    out["config"] = {name: run["config"].get(name) for name in ("run", "window", "signals")}
    strip = lambda block: {k: v for k, v in block.items() if k not in ("daily_dates", "daily_returns")}  # noqa: E731
    out["levels"] = {tag: strip(block) for tag, block in run["levels"].items()}
    out["phases"] = {name: strip(block) for name, block in run["phases"].items()}
    return out


def _identity_errors(run: dict[str, Any]) -> list[float]:
    return [float(block.get("identity_error") or 0.0) for block in (*run["levels"].values(), *run["phases"].values())]


def check_runs(runs: dict[str, dict[str, Any]], root: Path) -> dict[str, Any]:
    """受控实验自洽核对：窗口、阶段、封存声明、全部锁定常数与账本恒等式逐场核对；任何一项对不上直接报错。"""
    if list(runs) != [code for code, _ in RUNS]:
        raise ValueError(f"三场的代号与登记不符：{list(runs)}")
    windows = {(run["window"]["score_start"], run["window"]["score_end"], run["window"]["n_days"]) for run in runs.values()}
    if len(windows) != 1:
        raise ValueError("三场的计分窗口不一致，不能同台对比")
    window = dict(next(iter(runs.values()))["window"])
    if (str(window["score_start"])[:10], str(window["score_end"])[:10], int(window["n_days"])) != (SCORE_START, SCORE_END, N_DAYS):
        raise ValueError(f"计分窗口 {window['score_start']} ~ {window['score_end']} / {window['n_days']} 天不是登记的 2021-03-01 ~ 2026-05-31（1,918 天）")
    identity: dict[str, Any] = {}
    for code, run in runs.items():
        if run["smoke"] or run["stage"] != rp.STAGE:
            raise ValueError(f"{code} 不是阶段十五-A 的正式运行（smoke={run['smoke']}，stage={run['stage']!r}）")
        data = run["config"].get("data") or {}
        if str(data.get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(data.get("end", ""))[:10] != SCORE_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {SCORE_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if data.get("panel_dir") != "outputs/p13a_dev_panels/panel" or data.get("aux_panel_dir") != "outputs/p13a_dev_panels/aux_panel":
            raise ValueError(f"{run['run_id']} 的面板目录不是开发验证面板 outputs/p13a_dev_panels/{{panel,aux_panel}}")
        universe = dict(run["config"].get("universe") or {})
        bases = universe.pop("stablecoin_bases", None)
        if universe != LOCKED["universe"] or not bases or len(bases) != 20:
            raise ValueError(f"{run['run_id']} 的币池常数不是与 P13_BASE 逐项一致的 {LOCKED['universe']}")
        signals = dict(run["config"].get("signals") or {})
        if {key: signals.get(key) for key in LOCKED["signals"]} != LOCKED["signals"]:
            raise ValueError(f"{run['run_id']} 的信号常数不是规格书第 3 节锁定的 {LOCKED['signals']}，得到 {signals}")
        per_run = LOCKED["per_run"][code]  # rebalance_hours 属于 trading 段，在下面与交易规则一起核对
        signal_keys = ("factors", "weights", "signal_clock_hours")
        if {key: signals.get(key) for key in signal_keys} != {key: per_run[key] for key in signal_keys}:
            raise ValueError(f"{run['run_id']} 的因子 / 权重 / 决策时钟不是登记的 {per_run}，得到 {signals}")
        trading = dict(run["config"].get("trading") or {})
        if {key: trading.get(key) for key in LOCKED["trading"]} != LOCKED["trading"] or trading.get("rebalance_hours") != LOCKED["per_run"][code]["rebalance_hours"]:
            raise ValueError(f"{run['run_id']} 的交易规则不是规格书第 4 节锁定的常数：{trading}")
        cost = dict(run["config"].get("cost") or {})
        maker = cost.pop("maker", {})
        if cost != {k: v for k, v in LOCKED["cost"].items() if k not in ("maker_one_way", "maker_taker_one_way")} or maker != {
            "one_way": LOCKED["cost"]["maker_one_way"], "taker_one_way": LOCKED["cost"]["maker_taker_one_way"]}:
            raise ValueError(f"{run['run_id']} 的成本档不是规格书锁定的 5 档：{run['config'].get('cost')}")
        phases = HOUR_PHASES if trading["rebalance_hours"] == 24 else DAY_PHASES
        if len(run["phase_order"]) != len(phases):
            raise ValueError(f"{run['run_id']} 的相位数不是 {len(phases)}")
        errors = _identity_errors(run)
        identity[code] = {"max_identity_error": max(errors) if errors else None, "under_1e9": bool(errors) and max(errors) < GATE["identity"], "n_ledgers": len(errors)}
    return {
        "window": window, "sealed": True, "identity": identity, "kinds": {code: run["config"]["signals"]["factors"] for code, run in runs.items()},
        "rebalance_hours": {code: run["config"]["trading"]["rebalance_hours"] for code, run in runs.items()},
        "basis_min_valid_bars": {code: run["config"]["signals"]["basis_min_valid_bars"] for code, run in runs.items()},
        "n_members_gate": {code: run["config"]["signals"]["min_members"] for code, run in runs.items()},
    }


def load_t3(root: Path) -> dict[str, Any] | None:
    """``T3_ASVOL`` 的本地逐日净值（基准成本档），与入库汇总交叉核对；文件不在时返回 None（如实标注缺失，绝不反推）。"""
    summary = _read_summary(root / T3_SUMMARY)
    path = root / T3_DAILY_NAV
    if not path.exists():
        return None
    frame = pl.read_csv(path, columns=["date", T3_NAV_COLUMN])
    nav = frame[T3_NAV_COLUMN].to_numpy().astype(float)
    metrics, window = summary["metrics"], summary["window"]
    end = 1.0 + float(metrics["total_return"])
    if len(nav) != int(window["n_days"]) or abs(float(nav[-1]) - end) > 1e-9:
        raise ValueError(f"{path.as_posix()} 与入库汇总对不上（天数 {len(nav)} vs {window['n_days']}；期末净值 {nav[-1]!r} vs {end!r}）")
    return {
        "code": T3_CODE, "run_id": T3_RUN_ID, "dates": [str(day) for day in frame["date"].to_list()[1:]],  # 第 d 天的收益记在第 d 天
        "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": T3_DAILY_NAV, "window": dict(window),
    }


def load_p13(root: Path) -> dict[str, Any]:
    """``P13_BASE`` 的入库汇总：3 个集成组基准档的日收益序列（就在汇总里）。"""
    summary = _read_summary(root / P13_SUMMARY)
    groups: dict[str, tuple[list[str], list[float]]] = {}
    for seed in summary["seeds"]:
        level = summary["runs"][str(seed)]["levels"][BASE_TAG]
        if "daily_dates" not in level or "daily_returns" not in level:
            raise ValueError(f"{P13_RUN_ID} 的入库汇总里 {seed} 的基准档没有日收益序列")
        groups[str(seed)] = ([str(day) for day in level["daily_dates"]], list(level["daily_returns"]))
    return {"code": P13_CODE, "run_id": P13_RUN_ID, "groups": groups, "window": dict(summary["window"]), "stage": summary.get("stage")}


def correlation(runs: dict[str, dict[str, Any]], t3: dict[str, Any] | None, p13: dict[str, Any]) -> dict[str, Any]:
    """各实验与 ``T3_ASVOL``（只在日期重叠的窗上算）及与 ``P13_BASE``（全窗、逐集成组）的日收益相关系数。"""
    out: dict[str, Any] = {"t3": {}, "p13": {}}
    for code, run in runs.items():
        if t3 is None:
            out["t3"][code] = None
        else:
            rho, n, days = _rho(run["series"], (t3["dates"], t3["returns"]))
            out["t3"][code] = {"rho": rho, "n_days": n, "window": [days[0], days[-1]] if days else []}
        per_group = {group: _rho(run["series"], series) for group, series in p13["groups"].items()}
        rhos = [value for value, _, _ in per_group.values() if value is not None]
        out["p13"][code] = {
            "groups": {group: value for group, (value, _, _) in per_group.items()},
            "n_days": max((n for _, n, _ in per_group.values()), default=0),
            "median": _med(rhos), "max_abs": float(max(abs(value) for value in rhos)) if rhos else None,
        }
    out["complete"] = t3 is not None and all(block["median"] is not None for block in out["p13"].values())
    return out


def p15a_promotion(
    runs: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], corr: dict[str, Any], facts: dict[str, Any], *, gate_1: str = "unknown",
) -> dict[str, Any]:
    """规格书第 5 节：六项独立通关准入门槛逐场判定（0.08% 基准档、开发验证窗）。通过只表示获准进入未来的联合多支柱组合评估。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    out: dict[str, Any] = {"gate_1": gate_1, "sealed": facts["sealed"], "thresholds": GATE, "candidates": {}}
    for code, run in runs.items():
        base = run["levels"][BASE_TAG]
        full, mdd = base["metrics"].get("sharpe"), base["metrics"].get("max_drawdown")
        recent, turnover = eras[code][RECENT[0]]["sharpe"], base["turnover"].get("annual_one_way_turnover")
        t3, p13 = corr["t3"][code], corr["p13"][code]
        t3_ok = bool(t3 and t3["rho"] is not None and abs(t3["rho"]) <= GATE["corr_t3"])
        p13_ok = bool(p13["median"] is not None and abs(p13["median"]) <= GATE["corr_p13"])
        checks = {
            "full_sharpe": {"label": CHECKS[0][1], "value": full, "threshold": GATE["full_sharpe"], "passed": full is not None and full >= GATE["full_sharpe"]},
            "recent_sharpe": {"label": CHECKS[1][1], "value": recent, "threshold": GATE["recent_sharpe"],
                              "passed": recent is not None and recent >= GATE["recent_sharpe"]},
            "mdd": {"label": CHECKS[2][1], "value": mdd, "threshold": GATE["mdd"], "passed": mdd is not None and abs(float(mdd)) <= GATE["mdd"]},
            "turnover": {"label": CHECKS[3][1], "value": turnover, "threshold": GATE["turnover"],
                         "passed": turnover is not None and turnover <= GATE["turnover"]},
            "corr": {"label": CHECKS[4][1], "value": {"t3_rho": None if not t3 else t3["rho"], "p13_median_rho": p13["median"], "p13_max_abs": p13["max_abs"]},
                     "threshold": {"t3": GATE["corr_t3"], "p13": GATE["corr_p13"]}, "passed": t3_ok and p13_ok,
                     "t3_passed": t3_ok, "p13_passed": p13_ok},
            "hard": {"label": CHECKS[5][1], "value": {"gate_1": gate_1, "max_identity_error": facts["identity"][code]["max_identity_error"]},
                     "threshold": {"identity": GATE["identity"]},
                     "passed": gate_1 == "passed" and facts["sealed"] and facts["identity"][code]["under_1e9"]},
        }
        n_passed = sum(1 for check in checks.values() if check["passed"])
        out["candidates"][code] = {"checks": checks, "n_passed": n_passed, "admitted": n_passed == len(checks)}
    out["admitted"] = [code for code, item in out["candidates"].items() if item["admitted"]]
    return out


def _fee_drag(run: dict[str, Any]) -> float | None:
    fees = run["levels"][BASE_TAG]["pnl"].get("sum_fees")
    return None if fees is None else float(fees) / (int(run["window"]["n_days"]) / 365.0)


def _mark(ok: bool | None) -> str:
    return {True: "✓", False: "✗", None: "-"}[ok]


def _check_text(key: str, check: dict[str, Any]) -> str:
    """门槛判定表的一格：``✓ / ✗`` 加上门槛口径下的取值文本。"""
    value = check["value"]
    if key in ("full_sharpe", "recent_sharpe"):
        text = _num(value)
    elif key == "mdd":
        text = _pct(value)
    elif key == "turnover":
        text = f"{_num(value, 1)}×"
    elif key == "corr":
        text = f"T3 {_signed(value['t3_rho'])} / P13 {_signed(value['p13_median_rho'])}（max abs {_signed(value['p13_max_abs'])}）"
    else:
        text = f"Gate 1 {GATE_1_LABELS[value['gate_1']]}；恒等式误差 {_signed(value['max_identity_error'], 12)}"
    return f"{_mark(check['passed'])} {text}"


def p15a_blocks(data: dict[str, Any]) -> list[Block]:
    """横向对比的全部小节：(标题, 说明, 表头, 行)。"""
    codes, runs = data["codes"], data["runs"]
    rows = []
    for code in codes:
        run, level = runs[code], runs[code]["levels"]
        rows.append([
            code, *(_num(level[tag]["metrics"].get("sharpe")) for tag in LEVEL_TAGS), _num(data["eras"][code][RECENT[0]]["sharpe"]),
            _pct(level[BASE_TAG]["metrics"].get("max_drawdown")), _pct(level[BASE_TAG]["metrics"].get("ann_return")),
            _num(level[BASE_TAG]["turnover"].get("annual_one_way_turnover"), 1), _pct(_fee_drag(run)),
            _signed(data["facts"]["identity"][code]["max_identity_error"], 12),
        ])
    blocks: list[Block] = [(
        "1. 总表（开发验证窗 2021-03 ~ 2026-05，1,918 天；单条账本，没有种子）",
        "除「净夏普 · 各档」外的各列都在 0.08% 基准档上；近期 = 2023-12 ~ 2026-05 切片内夏普；年化换手 = 月度单边换手 × 12；"
        "手续费拖拽 / 年 = 基准档手续费合计 ÷ 年数（净值单位）；账本恒等式误差 = 期末净值 − 初始净值 − (Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动)，要求 < 1e-9。"
        "净夏普在日权益序列上按 365 天年化，各档都已扣除真实资金费率。",
        ["实验", *(f"净夏普 · {LEVEL_LABELS[tag]}" for tag in LEVEL_TAGS), "近期净夏普", "日线 MDD", "年化收益", "年化换手（单边）", "手续费拖拽 / 年", "账本恒等式误差"],
        rows,
    )]
    rows = []
    for name, start, end in ERAS:
        for code in codes:
            block = data["eras"][code][name]
            rows.append([name, code, start, end, str(block["n_days"]), _pct(block["total_return"]), _num(block["sharpe"]), _pct(block["max_drawdown"])])
    blocks.append((
        "2. 三段时代稳定性拆解（0.08% 基准档）",
        "切片收益 = 切片内日收益复利，夏普与日线 MDD 都只在切片内计算（切片首日的净值记 1）。",
        ["时代", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], rows,
    ))
    rows = []
    for name, start, end in CRASHES:
        for code in codes:
            block = data["crashes"][code][name]
            rows.append([name, code, start, end, str(block["n_days"]), _pct(block["total_return"]), _num(block["sharpe"]), _pct(block["max_drawdown"])])
    blocks.append((
        "3. 三大历史崩盘切片（0.08% 基准档；只描述）", "与第 2 节同一口径；三大崩盘都落在开发验证窗内。",
        ["崩盘", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], rows,
    ))
    rows = []
    for code in codes:
        for name in runs[code]["phase_order"]:
            block = runs[code]["phases"][name]
            rows.append([code, name, _num(block["metrics"].get("sharpe")), _pct(block["metrics"].get("ann_return")), _pct(block["metrics"].get("max_drawdown")),
                         _num(block["turnover"].get("annual_one_way_turnover"), 1)])
    blocks.append((
        "4. 相位敏感性（0.08% 基准档；同一份信号，只平移决策时点）",
        "R15_B1 / R15_B2 每天 00:00 UTC 决策，6 个相位把决策时点平移到每天固定的另一个 UTC 小时；R15_B3 每 3 天 00:00 UTC 决策，"
        "3 个相位把起始日平移到 day_idx % 3 的另外两个取值（day_idx = 距 1970-01-01 的自然日数）。全部如实报告，不挑最佳相位。",
        ["实验", "相位", "净夏普", "净年化", "日线 MDD", "年化换手（单边）"], rows,
    ))
    rows = []
    for code in codes:
        t3, p13 = data["correlation"]["t3"][code], data["correlation"]["p13"][code]
        rows.append([
            code, _signed(t3["rho"]) if t3 else rp.DASH, f"{t3['n_days']}（{t3['window'][0]} ~ {t3['window'][-1]}）" if t3 and t3["window"] else rp.DASH,
            *( _signed(p13["groups"][group]) for group in sorted(p13["groups"])), _signed(p13["median"]), _signed(p13["max_abs"]),
        ])
    blocks.append((
        "5. 日收益相关性（0.08% 基准档）",
        "与 `T3_ASVOL` 只在日期重叠的窗（2023-12 ~ 2026-05）上算；`P13_BASE` 在全窗上逐集成组各算一个 ρ（门槛取跨组中位数，另报 max abs）。",
        ["实验", "与 T3_ASVOL ρ（重叠窗）", "重叠天数（窗）", *(f"与 P13_BASE ρ · {group}" for group in data["references"]["p13_groups"]),
         "P13 跨组中位 ρ", "P13 max abs ρ"], rows,
    ))
    rows = []
    for code in codes:
        item = data["promotion"]["candidates"][code]
        rows.append([code, *(_check_text(key, check) for key, check in item["checks"].items()), f"{item['n_passed']} / 6", "准入" if item["admitted"] else "不准入"])
    blocks.append((
        "6. 独立通关准入门槛判定（规格书第 5 节；开发验证窗、0.08% 基准档）",
        "六项全部满足才获准进入未来的联合多支柱组合评估（仍不解封 2026-06-01 起）。第 6 项里的 Gate 1（全量测试与 Ruff、AST 隔离）由调用方如实告知；"
        "封存声明与账本恒等式由本报告逐场复核。",
        ["实验", *(label for _, label in CHECKS), "通过项数", "结论"], rows,
    ))
    return blocks


def p15a_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    for title, note, table_header, rows in p15a_blocks(data):
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(rp.md_table(table_header, rows))
    lines += ["", "## 7. 口径说明（工程侧确定，请研发团队确认）", ""]
    lines += [f"{number}. {text}" for number, text in enumerate(data["notes"], start=1)]
    lines.append("")
    return "\n".join(lines)


NOTES: tuple[str, ...] = (  # 口径说明（工程侧确定，请研发团队确认）：随报告原样列出
    "基差因子的有效小时门槛：规格书里窗口是 24 小时，却写「有效小时 < 48 记 NaN」——24 小时的窗口最多只有 24 个有效小时，按字面该因子恒为 NaN、"
    "`R15_B2` / `R15_B3` 永不交易。工程侧按等比例落地为 `signals.basis_min_valid_bars = 16`（24 × 2/3，与「72 小时窗口至少 48 个有效小时」同一比例）；"
    "研发团队已于 2026-12-16 裁定按 16 执行（只定这个配置常数，不动代码），本条口径照裁定保留在报告里。",
    "「20 日已实现日波动率」= 最近 480 个小时槽位上有效 1H 对数收益的样本标准差（ddof = 1）× sqrt(24)，有效收益不足 2 个时该合约当期不进状态机；"
    "截断 [0.01, 0.30] 在定仓时做。",
    "`|S_t| < 6`（当期有效得分合约不足 6 个）的时点不进入状态机：不开新仓、已有持仓顺延到下一个有效决策点（退池与缺线强平照常）。",
    "状态机在规格书的开仓 / 维持门槛之外包含**反手**：已有多仓得分跌破 −0.85 时反手做空、已有空仓升破 +0.85 时反手做多（与独立 AI 线同一状态机结构）；"
    "资金费因子的求和只看有效 K 线槽位；截面 Winsorize 用线性插值分位，Z-score 用样本标准差（ddof = 1）。",
    "与 `P13_BASE` 的相关性：`P13_BASE` 有 3 个集成组账本，门槛取跨组中位 |ρ| ≤ 0.25（与阶段十三 / 十四的晋级判定同一口径），表里另报逐组 ρ 与 max abs；"
    "与 `T3_ASVOL` 只在日期重叠的窗（2023-12 ~ 2026-05）上算。",
    "72H 调仓的 `day_idx` = 距 1970-01-01 的自然日数（UTC）；默认相位 `day_idx % 3 == 0` 只是标签，三个相位全部如实报告、不挑最佳相位。",
    "年化单边换手 = 月度单边换手 × 12（与独立 AI 线同一算式）；近期夏普与切片 MDD 只在切片内计算（切片首日净值记 1）。",
    "`T3_ASVOL` 的日收益来自它的本地逐日净值 `outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（基准成本档，读前与入库汇总交叉核对）；"
    "本模块是 `src/basis_ls` 里唯一读取其他分支产物的模块，只读已落盘的汇总与净值，不重跑、不重算、不调参。",
)


def build_p15a_comparison(root: Path | str = REPO_ROOT, *, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """只读已入库的汇总与本地明细，生成阶段十五-A 的横向对比报告；返回 ``{"markdown", "data"}``。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    created = datetime.now(tz=UTC).isoformat()
    runs = {code: load_run(code, run_id, root) for code, run_id in RUNS}
    facts = check_runs(runs, root)
    window = facts["window"]
    t3, p13 = load_t3(root), load_p13(root)
    if (str(p13["window"].get("oos_start"))[:10], str(p13["window"].get("oos_end"))[:10]) != (SCORE_START, SCORE_END):
        raise ValueError(f"{P13_RUN_ID} 的样本外窗口 {p13['window'].get('oos_start')} ~ {p13['window'].get('oos_end')} 不是同一计分窗")
    corr = correlation(runs, t3, p13)
    eras = {code: {name: _slice(*run["series"], start, end) for name, start, end in ERAS} for code, run in runs.items()}
    crashes = {code: {name: _slice(*run["series"], start, end) for name, start, end in CRASHES} for code, run in runs.items()}
    promotion = p15a_promotion(runs, eras, corr, facts, gate_1=gate_1)
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(runs), "base_tag": BASE_TAG,
        "window_note": rp.DEV_WINDOW_NOTE + " 计分窗碰到历史研究对照窗（2023-12 ~ 2026-11），按 P0-05 只是研究对照，不视为未见样本外的证据。",
        "facts": facts, "runs": {code: _public(run) for code, run in runs.items()},
        "eras": eras, "crashes": crashes, "correlation": corr, "promotion": promotion, "notes": list(NOTES),
        "references": {
            "t3": None if t3 is None else {key: t3[key] for key in ("code", "run_id", "source", "window")},
            "p13": {key: p13[key] for key in ("code", "run_id", "window", "stage")}, "p13_groups": sorted(p13["groups"]),
        },
        "thresholds": {"gate": GATE, "locked": LOCKED},
    }
    admitted = promotion["admitted"]
    header = [
        "# 阶段十五-A · 纯规则新支柱 CS_BASIS：R15_B1（截面资金费）/ R15_B2（截面基差）/ R15_B3（等权复合 + 72H）", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 计分窗口：{window['score_start'][:16].replace('T', ' ')} ~ {window['score_end'][:16].replace('T', ' ')} UTC（{window['n_days']} 天，"
        "与 AI 线 21 折开发验证窗严格同窗）；三场都是单条确定性账本（纯规则、零训练、零种子）。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{GATE_1_LABELS[gate_1]}{('（' + gate_1_note + '）') if gate_1_note else ''}",
        "- 数据来源：三场的入库汇总 `reports/basis_ls/r15_b*/summary.json`（日收益序列就在汇总里）；与 `T3_ASVOL` 的相关性读它的本地逐日净值"
        " `outputs/p9_ctrl_t3_acct_svol/daily_nav.csv`（读前与入库汇总交叉核对），与 `P13_BASE` 的相关性读 `reports/indep_ai/p13a_base/summary.json`"
        " 里 3 个集成组的基准档日收益。本报告不重跑、不重算、不调参。",
        "- 准入判定（规格书第 5 节，六项全部满足才获准进入未来的联合多支柱组合评估，仍不解封 2026-06-01 起）："
        + (f"**准入：{'、'.join(f'`{code}`' for code in admitted)}**" if admitted else "**没有任何一场满足全部六项准入门槛，不准入**")
        + "；逐场通过项数：" + "、".join(f"`{code}` {promotion['candidates'][code]['n_passed']} / 6" for code, _ in RUNS) + ".",
    ]
    return {"markdown": p15a_markdown(data, header), "data": data}


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写一张报告的 ``comparison.md`` / ``comparison.json``，返回 Markdown 的路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(report["markdown"], encoding="utf-8", newline="\n")
    (out_dir / "comparison.json").write_text(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return out_dir / "comparison.md"


__all__ = [
    "BASE_TAG", "CHECKS", "CRASHES", "ERAS", "GATE", "GATE_1_STATUSES", "LEVEL_LABELS", "LEVEL_TAGS", "LOCKED", "NOTES",
    "OUT_DIR", "P13_CODE", "P13_RUN_ID", "P13_SUMMARY", "RECENT", "RUNS", "SCORE_END", "SCORE_START", "T3_CODE", "T3_DAILY_NAV", "T3_NAV_COLUMN",
    "T3_RUN_ID", "T3_SUMMARY",
    "build_p15a_comparison", "check_runs", "correlation", "load_p13", "load_run", "load_t3", "p15a_blocks", "p15a_markdown", "p15a_promotion",
    "write_report",
]
