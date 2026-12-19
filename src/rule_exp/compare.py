"""【RULE_EXP · 横向对比】四场纯规则快筛的同台对比、六项独立支柱准入门槛与同波动配对 Bootstrap
（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md 第 2 节；脚本入口 ``scripts/run_phase19r_rule_screen.py compare``）。

只读已入库的运行汇总与本地明细，不重跑、不重算回测、不调参，生成 ``reports/rule_exp/phase19r/comparison.md`` 与 ``comparison.json``：

* 首页四问直答：哪条过齐 6/6；滚仓对无滚仓的同波动配对（10 天循环区块 × 10,000 次、种子 20261215 的配对 Bootstrap 90% 区间）；
  五档成本 / 三段时代 / 三大崩盘切片；下一步建议；
* 总表、防空仓清单、分腿费用、三段时代、三大崩盘切片、与 ``T3_ASVOL`` 及 ``C0-seq`` 的日收益相关性；
* 沿用阶段十五-A 的六项独立支柱准入门槛逐场判定（开发验证窗 ``2021-03 ~ 2026-05``、0.08% 基准档；通过也不解封 ``2026-06-01+``）。

数据来源与分支隔离的唯一例外
----------------------------
本包不得导入其他分支，所以本模块只读两处**已落盘产物**：``T3_ASVOL`` 的入库汇总与本地逐日净值
（``reports/portfolio/p9_ctrl_t3_acct_svol`` + ``outputs/p9_ctrl_t3_acct_svol/daily_nav.csv``）与 ``C0-seq`` 的入库汇总
（``reports/indep_ai/p18_or_c0_seq/summary.json``，3 个集成组的基准档日收益序列就在汇总里）。这是 ``src/rule_exp`` 里唯一出现
其他分支 ``reports/`` / ``outputs/`` 路径的模块（``tests/test_phase19r_rule_screen.py`` 的 AST 静态测试据此登记）。

封存红线：``T3_ASVOL`` 的本地逐日净值覆盖到 2026-11-30，本模块只用 ``2026-05-31`` 及之前的行，交叉核对也只用 ``2025-12-31``
及之前各年的净值倍数（封存线之前的数据）；``2026-06-01`` 起的任何数字都不进入本报告。

口径说明（工程侧确定，请研发团队确认）
--------------------------------------
1. 与 ``C0-seq`` 的相关性：``p18_or_c0_seq`` 有 3 个集成组账本，门槛取 ``|跨组中位 ρ| <= 0.20``（与阶段十五-A 处理 ``P13_BASE``
   的方式同一口径），表里另报逐组 ρ 与 max abs；与 ``T3_ASVOL`` 只在日期重叠的窗（2023-12 ~ 2026-05）上算；
2. 年化单边换手 = 月度单边换手 × 12（初始净值单位的成交名义 ÷ 年数，与阶段十五-A 同一算式），门槛按它判定；按成交前权益折算的
   换手另报一列，两者判定不同时在报告里如实说明；
3. 同波动配对：夏普本身与尺度无关；「同波动缩放」把滚仓账本的日收益乘以 ``k = σ_flat / σ_pyr``（全窗日收益样本标准差之比），
   再比较年化收益与日线最大回撤。Bootstrap 的统计量是每次重采样内的 ΔSharpe 与重算 ``k`` 之后的年化收益差；
4. 门槛第 6 项里的 Gate 1（新增单测、AST 隔离、Ruff）由调用方如实告知（``--gate-1``），本模块只复核封存声明与账本恒等式误差。
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC
from . import report as rp
from .engine import sharpe_of

Block = rp.Block  # 一张表：(标题, 说明, 表头, 行)

OUT_DIR = "reports/rule_exp/phase19r"
CONFIG_DIR = "configs/rule_exp"
RUNS: tuple[tuple[str, str], ...] = (  # (代号, run_id)；代号沿用任务书第 1 节的编号
    ("R1", "r19_smart_ls"), ("R2", "r19_resid_mom"), ("R3-Flat", "r19_squeeze_flat"), ("R3-Pyr", "r19_squeeze_pyr"),
)
CONFIGS: dict[str, str] = {"R1": "r19_smart_ls.yaml", "R2": "r19_resid_mom.yaml", "R3-Flat": "r19_squeeze_flat.yaml", "R3-Pyr": "r19_squeeze_pyr.yaml"}
NAMES: dict[str, str] = {"R1": "筹码对手盘背离 SMART_LS", "R2": "7 ~ 14 日残差动量 RESID_MOM", "R3-Flat": "低波蓄势突破（无滚仓）SQUEEZE_FLAT", "R3-Pyr": "低波蓄势突破 + 保本倒金字塔滚仓 PYR_SQUEEZE"}
FLAT, PYR = "R3-Flat", "R3-Pyr"
T3_CODE, T3_RUN_ID, T3_NAV_COLUMN = "T3_ASVOL", "p9_ctrl_t3_acct_svol", "portfolio_0.0008"
T3_SUMMARY = "reports/portfolio/p9_ctrl_t3_acct_svol/summary.json"  # 只读例外：T3_ASVOL 的入库汇总
T3_DAILY_NAV = "outputs/p9_ctrl_t3_acct_svol/daily_nav.csv"  # 只读例外：T3_ASVOL 的本地逐日净值（基准成本档；只用 2026-05-31 及之前的行）
C0_CODE, C0_RUN_ID = "C0-seq", "p18_or_c0_seq"
C0_SUMMARY = "reports/indep_ai/p18_or_c0_seq/summary.json"  # 只读例外：C0-seq（新基线 p18_or_c0_seq）的入库汇总
BASE_TAG = "0.0800%"
LEVEL_TAGS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}
SCORE_START, SCORE_END, N_DAYS = "2021-03-01", "2026-05-31", 1918
T3_OVERLAP_DAYS = 913  # 与 T3_ASVOL 重叠的 2023-12-01 ~ 2026-05-31（它的本地逐日净值只解析这么多行）
T3_OVERLAP_DATES = [(date(2023, 12, 1) + timedelta(days=offset)).isoformat() for offset in range(T3_OVERLAP_DAYS)]
RECENT: tuple[str, str, str] = ("2023-12 ~ 2026-05（近期）", "2023-12-01", "2026-05-31")
ERAS: tuple[tuple[str, str, str], ...] = (
    ("2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX）", "2021-03-01", "2022-11-30"),
    ("2022-12 ~ 2023-11（低波动震荡筑底）", "2022-12-01", "2023-11-30"), RECENT,
)
CRASHES: tuple[tuple[str, str, str], ...] = (("519", "2021-05-12", "2021-05-25"), ("LUNA", "2022-05-07", "2022-05-18"), ("FTX", "2022-11-06", "2022-11-16"))
GATE: dict[str, float] = {  # 任务书第 2 节的六项门槛（第 6 项的账本恒等式上限在这里，其余由 Gate 1 / 封存声明组成）
    "full_sharpe": 0.80, "recent_sharpe": 0.60, "mdd": 0.20, "turnover": 60.0, "corr": 0.20, "identity": 1e-9,
}
BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90}  # 任务书：10 天区块 × 10,000 次 × 种子 20261215
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
GATE_1_LABELS: dict[str, str] = {"passed": "通过", "failed": "未通过", "unknown": "未知"}
CHECKS: tuple[str, ...] = (  # 门槛第 1 ~ 6 项的表头：顺序即任务书第 2 节
    "全窗 0.08% 基准净夏普 ≥ 0.80", "近期（2023-12 ~ 2026-05）0.08% 基准净夏普 ≥ 0.60", "全窗日线最大回撤 ≤ 20.0%",
    "年化单边换手 ≤ 60.0×", "与 T3_ASVOL（重叠窗）及 C0-seq（全窗、跨组中位）相关性绝对值 ≤ 0.20",
    "Gate 1、封存红线、AST 隔离与账本恒等式（< 1e-9）100% 通过",
)
_TARGET = {"target_vol_ann": 0.15, "n_eff": 6.0, "sigma_min": 0.01, "sigma_max": 0.30, "max_single_weight": 0.15, "net_exposure_cap": 0.20,
           "max_gross_leverage": 1.00, "rebalance_deadband": 0.03}
_SQUEEZE = {"risk_per_trade": 0.01, "stop_atr": 2.0, "trail_atr": 2.5, "max_gross_leverage": 1.50}
LOCKED: dict[str, Any] = {  # 任务书锁定的常数（逐场快照核对）；工程侧补定的常数见口径说明
    "data": {"start": "2020-01-01", "end": "2026-05-31 23:00:00", "panel_dir": "outputs/p13a_dev_panels/panel",
             "aux_panel_dir": "outputs/p13a_dev_panels/aux_panel", "sealed_from": "2026-06-01 00:00:00"},
    "window": {"score_start": "2021-03-01 00:00:00", "score_end": "2026-05-31 23:00:00"},
    "universe": {"min_list_bars": 4320, "adv_window_bars": 720, "min_adv_usd": 50_000_000.0, "missing_window_bars": 168, "max_missing_ratio": 0.05},
    "top_n": {"R1": 20, "R2": 20, "R3-Flat": 10, "R3-Pyr": 10},
    "strategy": {
        "smart_ls": {"kind": "smart_ls", "smart_ls": {"vol_window_bars": 480, "smart_z_window_bars": 180, "smart_z_min_valid_bars": 120, "oi_lookback_hours": 24}},
        "resid_mom": {"kind": "resid_mom", "resid_mom": {"vol_window_bars": 480, "beta_window_days": 30, "beta_min_obs": 20, "horizons_days": [7, 14],
                                                             "horizon_weights": [0.5, 0.5], "min_members": 6, "entry_quantile": 0.25}},
        "squeeze": {"kind": "squeeze", "squeeze": {"vol_window_bars": 480, "atr_bars": 20, "atr_min_valid_bars": 16, "compression_window_bars": 180,
                                                   "compression_min_valid_bars": 120, "compression_quantile": 0.25, "channel_bars": 20,
                                                   "channel_min_valid_bars": 16, "oi_lookback_hours": 24}},
    },
    "trading": {
        "R1": {"entry_z": 1.5, "exit_z": 0.5, **_TARGET}, "R2": dict(_TARGET),
        "R3-Flat": {**_SQUEEZE, "max_single_weight": 0.20, "pyramiding": False},
        "R3-Pyr": {**_SQUEEZE, "max_single_weight": 0.35, "pyramiding": True, "add_steps": [[2.0, 0.5], [4.0, 0.25]], "lock_atr": 1.5},
    },
    "ledger": {"stale_hours": 24, "initial_equity": 1.0, "periods_per_year": 365},
    "cost": {"fee_one_way": 0.0008, "stress_levels": [0.0005, 0.0008, 0.0010, 0.0015], "maker": {"one_way": 0.0003, "taker_one_way": 0.0008}},
}
KIND_OF: dict[str, str] = {"R1": "smart_ls", "R2": "resid_mom", "R3-Flat": "squeeze", "R3-Pyr": "squeeze"}


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少入库汇总：{path.as_posix()}")
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(root: Path, run_id: str) -> dict[str, Any]:
    path = root / rp.STAGE_DIR / run_id / "config_snapshot.yaml"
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


def _signed(value: Any, digits: int = 3) -> str:
    return rp.DASH if rp.blank(value) else f"{float(value):+.{digits}f}"


def _num(value: Any, digits: int = 2) -> str:
    return rp.fmt(value, digits)


def _check_tables(markdown: str) -> None:
    """渲染期自检：每张 Markdown 表的各行竖线数必须相同（单元格里的 ``|`` 会把一行拆成两行）。"""
    lines = markdown.splitlines()
    for k, line in enumerate(lines):
        if line.startswith("|") and k and lines[k - 1].startswith("|") and line.count("|") != lines[k - 1].count("|"):
            raise ValueError(f"Markdown 表格第 {k + 1} 行的列数与上一行不同：{line[:80]}")


# --------------------------------------------------------------------------------------
# 读取与核对
# --------------------------------------------------------------------------------------
def load_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场 RULE_EXP 实验的入库汇总与配置快照（日收益序列就在汇总里）。"""
    summary = _read_summary(root / rp.STAGE_DIR / run_id / "summary.json")
    base = summary["levels"][BASE_TAG]
    return {
        "code": code, "run_id": run_id, "stage": summary.get("stage"), "smoke": summary.get("smoke"), "window": dict(summary["window"]),
        "config": _snapshot(root, run_id), "levels": summary["levels"], "coverage": dict(summary["coverage"]), "pool": dict(summary["pool"]),
        "created_at": summary.get("created_at"), "series": ([str(day) for day in base["daily_dates"]], list(base["daily_returns"])),
    }


def _identity(run: dict[str, Any]) -> dict[str, Any]:
    errors = [float(block.get("identity_error") or 0.0) for block in run["levels"].values()]
    return {"max_identity_error": max(errors) if errors else None, "under_1e9": bool(errors) and max(errors) < GATE["identity"], "n_ledgers": len(errors)}


def check_runs(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """受控实验自洽核对：窗口、阶段、封存声明、全部锁定常数与账本恒等式逐场核对；任何一项对不上直接报错。"""
    if list(runs) != [code for code, _ in RUNS]:
        raise ValueError(f"四场的代号与登记不符：{list(runs)}")
    windows = {(run["window"]["score_start"], run["window"]["score_end"], run["window"]["n_days"]) for run in runs.values()}
    if len(windows) != 1:
        raise ValueError("四场的计分窗口不一致，不能同台对比")
    window = dict(next(iter(runs.values()))["window"])
    if (str(window["score_start"])[:10], str(window["score_end"])[:10], int(window["n_days"])) != (SCORE_START, SCORE_END, N_DAYS):
        raise ValueError(f"计分窗口 {window['score_start']} ~ {window['score_end']} / {window['n_days']} 天不是登记的 2021-03-01 ~ 2026-05-31（1,918 天）")
    identity: dict[str, Any] = {}
    for code, run in runs.items():
        if run["smoke"] or run["stage"] != rp.STAGE:
            raise ValueError(f"{code} 不是阶段十九-R 的正式运行（smoke={run['smoke']}，stage={run['stage']!r}）")
        config = run["config"]
        if {key: str(value) for key, value in config.get("data", {}).items() if key in LOCKED["data"]} != LOCKED["data"]:
            raise ValueError(f"{run['run_id']} 的数据段不是登记的开发验证面板与封存声明：{config.get('data')}")
        if config.get("window") != LOCKED["window"]:
            raise ValueError(f"{run['run_id']} 的计分窗配置不是登记的 {LOCKED['window']}")
        universe = {key: value for key, value in config.get("universe", {}).items() if key != "stablecoin_bases"}
        if universe != {**LOCKED["universe"], "top_n": LOCKED["top_n"][code]} or len(config["universe"].get("stablecoin_bases", [])) != 20:
            raise ValueError(f"{run['run_id']} 的币池常数不是与 P13_BASE 逐项一致的 {LOCKED['universe']}（top_n = {LOCKED['top_n'][code]}）")
        if config.get("strategy") != LOCKED["strategy"][KIND_OF[code]]:
            raise ValueError(f"{run['run_id']} 的信号常数不是任务书锁定的 {LOCKED['strategy'][KIND_OF[code]]}，得到 {config.get('strategy')}")
        if config.get("trading") != LOCKED["trading"][code]:
            raise ValueError(f"{run['run_id']} 的交易规则不是任务书锁定的常数：{config.get('trading')}")
        if config.get("ledger") != LOCKED["ledger"] or config.get("cost") != LOCKED["cost"]:
            raise ValueError(f"{run['run_id']} 的账本规则或成本档不是登记的 5 档：{config.get('ledger')} / {config.get('cost')}")
        if tuple(run["levels"]) != LEVEL_TAGS:
            raise ValueError(f"{run['run_id']} 的成本档不是登记的 5 档：{list(run['levels'])}")
        identity[code] = _identity(run)
    return {"window": window, "sealed": True, "identity": identity, "kinds": {code: KIND_OF[code] for code in runs}}


def load_t3(root: Path, details_root: Path) -> dict[str, Any] | None:
    """``T3_ASVOL`` 的本地逐日净值（基准成本档），**只用 2026-05-31 及之前的行**，与入库汇总里 2025 年及之前的年度净值倍数交叉核对；
    文件不在时返回 None（如实标注缺失，绝不反推）。"""
    summary = _read_summary(root / T3_SUMMARY)
    path = details_root / T3_DAILY_NAV
    window = summary["window"]
    if str(window["oos_start"])[:10] != "2023-12-01":
        raise ValueError(f"{T3_RUN_ID} 的样本外起点 {window['oos_start']} 不是 2023-12-01")
    if not path.exists():
        return None
    # 只解析登记重叠窗（2023-12-01 ~ 2026-05-31，共 913 行）用得到的前 913 行：2026-06-01 起的行不读入、不参与任何数字
    frame = pl.read_csv(path, columns=["date", T3_NAV_COLUMN], n_rows=T3_OVERLAP_DAYS).with_columns(pl.col("date").cast(pl.Utf8))
    days, nav = [str(day) for day in frame["date"].to_list()], frame[T3_NAV_COLUMN].to_numpy().astype(float)
    if len(nav) != T3_OVERLAP_DAYS or days != T3_OVERLAP_DATES:
        raise ValueError(
            f"{path.as_posix()} 的前 {T3_OVERLAP_DAYS} 行不是登记的重叠窗 2023-12-01 ~ {SCORE_END} 的逐日净值"
            f"（{len(nav)} 行，{days[:1]} ~ {days[-1:]}；文件须按日期升序）"
        )
    level, checked = 1.0, []
    for row in summary["yearly"]:
        if str(row["end_date"]) >= DEV_SEALED_FROM.date().isoformat():
            break  # 交叉核对只用封存线之前的年度
        level *= float(row["nav"])
        if abs(float(nav[days.index(str(row["end_date"]))]) - level) > 1e-9:
            raise ValueError(f"{path.as_posix()} 与入库汇总的年度净值倍数对不上：{row['period']} 期末 {nav[days.index(str(row['end_date']))]!r} vs {level!r}")
        checked.append(str(row["period"]))
    return {
        "code": T3_CODE, "run_id": T3_RUN_ID, "dates": days[1:],  # 第 d 天的收益记在第 d 天
        "returns": (nav[1:] / nav[:-1] - 1.0).tolist(), "source": T3_DAILY_NAV,
        "window": {"oos_start": window["oos_start"], "oos_end": window["oos_end"], "n_days_used": int(len(nav))}, "cross_check_years": checked,
    }


def load_c0(root: Path) -> dict[str, Any]:
    """``C0-seq`` 的入库汇总：3 个集成组基准档的日收益序列（就在汇总里）。"""
    summary = _read_summary(root / C0_SUMMARY)
    if (str(summary["window"].get("oos_start"))[:10], str(summary["window"].get("oos_end"))[:10]) != (SCORE_START, SCORE_END):
        raise ValueError(f"{C0_RUN_ID} 的样本外窗口 {summary['window'].get('oos_start')} ~ {summary['window'].get('oos_end')} 不是同一计分窗")
    groups: dict[str, tuple[list[str], list[float]]] = {}
    for seed in summary["seeds"]:
        level = summary["runs"][str(seed)]["levels"][BASE_TAG]
        if "daily_dates" not in level or "daily_returns" not in level:
            raise ValueError(f"{C0_RUN_ID} 的入库汇总里 {seed} 的基准档没有日收益序列")
        groups[str(seed)] = ([str(day) for day in level["daily_dates"]], list(level["daily_returns"]))
    return {
        "code": C0_CODE, "run_id": C0_RUN_ID, "groups": groups, "window": dict(summary["window"]), "stage": summary.get("stage"),
        "reused_predictions_from": summary.get("reused_predictions_from"),
    }


def correlation(runs: dict[str, dict[str, Any]], t3: dict[str, Any] | None, c0: dict[str, Any]) -> dict[str, Any]:
    """各实验与 ``T3_ASVOL``（只在日期重叠的窗上算）及与 ``C0-seq``（全窗、逐集成组，门槛取跨组中位）的日收益相关系数。"""
    out: dict[str, Any] = {"t3": {}, "c0": {}}
    for code, run in runs.items():
        if t3 is None:
            out["t3"][code] = None
        else:
            rho, n, days = _rho(run["series"], (t3["dates"], t3["returns"]))
            out["t3"][code] = {"rho": rho, "n_days": n, "window": [days[0], days[-1]] if days else []}
        per_group = {group: _rho(run["series"], series) for group, series in c0["groups"].items()}
        rhos = [value for value, _, _ in per_group.values() if value is not None]
        out["c0"][code] = {
            "groups": {group: value for group, (value, _, _) in per_group.items()},
            "n_days": max((n for _, n, _ in per_group.values()), default=0),
            "median": _med(rhos), "max_abs": float(max(abs(value) for value in rhos)) if rhos else None,
        }
    out["complete"] = t3 is not None and all(block["median"] is not None for block in out["c0"].values())
    return out


# --------------------------------------------------------------------------------------
# 同波动配对：循环区块配对 Bootstrap
# --------------------------------------------------------------------------------------
def block_index(n: int, block_days: int, n_boot: int, seed: int) -> np.ndarray:
    """循环区块重采样的下标 ``[n_boot, n]``：每次有放回抽 ``ceil(n / block_days)`` 个连续 ``block_days`` 天的区块（首尾相接），截回 ``n`` 天。"""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block_days)))
    return ((starts[:, :, None] + np.arange(block_days)) % n).reshape(n_boot, -1)[:, :n]


def _sharpe_rows(sample: np.ndarray) -> np.ndarray:
    """每个重采样样本 ``[n_boot, n]`` 上的净夏普（与 :func:`src.rule_exp.engine.sharpe_of` 同一公式；样本标准差为 0 记 NaN）。"""
    std = sample.std(axis=1, ddof=1)
    return np.divide(sample.mean(axis=1), std, out=np.full(sample.shape[0], np.nan), where=std > 0) * math.sqrt(365.0)


def _ann_rows(sample: np.ndarray) -> np.ndarray:
    """每个重采样样本上的年化收益（按复利，与锁定裁判层同一公式；净值归零记 −100%）。"""
    product = np.prod(1.0 + sample, axis=1)
    return np.where(product > 0.0, product ** (365.0 / sample.shape[1]) - 1.0, -1.0)


def _interval(values: np.ndarray, alpha: float) -> dict[str, Any]:
    """重采样分布的分位区间（NaN 的重采样不参与）与「区间是否不含 0」。"""
    finite = values[~np.isnan(values)]
    if not finite.size:
        return {"ci_low": None, "ci_high": None, "excludes_zero": False}
    low, high = (float(np.percentile(finite, 100.0 * q)) for q in (alpha, 1.0 - alpha))
    return {"ci_low": low, "ci_high": high, "excludes_zero": low > 0.0 or high < 0.0}


def _mdd(returns: np.ndarray) -> float:
    nav = np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(returns, dtype=float))))
    return float(np.min(nav / np.maximum.accumulate(nav) - 1.0))


def paired_bootstrap(
    left: tuple[list[str], list[float]], right: tuple[list[str], list[float]], *, block_days: int = 10, n_boot: int = 10_000, seed: int = 20261215,
    confidence: float = 0.90,
) -> dict[str, Any]:
    """两条同窗日收益序列的同波动配对（口径见模块文档）：``left`` 按重采样内的 ``k = σ_right / σ_left`` 缩放后与 ``right`` 比较。

    统计量：ΔSharpe（与尺度无关）与同波动缩放后的年化收益差；两条序列共用同一组循环区块。返回点估计与 ``confidence`` 分位区间。
    """
    table = {day: value for day, value in zip(*right, strict=True)}
    pairs = [(value, table[day]) for day, value in zip(*left, strict=True) if day in table]
    n = len(pairs)
    if n < 2:
        raise ValueError("配对 Bootstrap 需要至少 2 个共同交易日")
    a, b = (np.asarray([pair[k] for pair in pairs], dtype=float) for k in (0, 1))
    index = block_index(n, block_days, n_boot, seed)
    sa, sb = _sharpe_rows(a[index]), _sharpe_rows(b[index])
    with np.errstate(invalid="ignore", divide="ignore"):
        std_left = a[index].std(axis=1, ddof=1)
        scale_rows = np.where(std_left > 0, b[index].std(axis=1, ddof=1) / np.where(std_left > 0, std_left, 1.0), np.nan)
        scaled = a[index] * scale_rows[:, None]
    alpha = (1.0 - confidence) / 2.0
    scale = float(b.std(ddof=1) / a.std(ddof=1)) if a.std(ddof=1) > 0 else float("nan")
    matched = a * scale
    return {
        "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence,
        "vol": {"left": float(a.std(ddof=1) * math.sqrt(365.0)), "right": float(b.std(ddof=1) * math.sqrt(365.0)), "scale": scale},
        "sharpe": {"left": sharpe_of(a), "right": sharpe_of(b), "diff": sharpe_of(a) - sharpe_of(b), **_interval(sa - sb, alpha)},
        "return": {
            "left_matched_ann": float(_ann_rows(matched[None, :])[0]), "right_ann": float(_ann_rows(b[None, :])[0]),
            "diff": float(_ann_rows(matched[None, :])[0] - _ann_rows(b[None, :])[0]), **_interval(_ann_rows(scaled) - _ann_rows(b[index]), alpha),
        },
        "mdd": {"left": _mdd(a), "left_matched": _mdd(matched), "right": _mdd(b)},
    }


# --------------------------------------------------------------------------------------
# 六项独立支柱准入门槛（沿用阶段十五-A）
# --------------------------------------------------------------------------------------
def p19r_promotion(runs: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], corr: dict[str, Any], facts: dict[str, Any], *, gate_1: str = "unknown") -> dict[str, Any]:
    """六项独立支柱准入门槛逐场判定（0.08% 基准档、开发验证窗）。通过只表示获准进入未来的联合多支柱组合评估。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    out: dict[str, Any] = {"gate_1": gate_1, "sealed": facts["sealed"], "thresholds": GATE, "candidates": {}}
    for code, run in runs.items():
        base = run["levels"][BASE_TAG]
        full, mdd = base["metrics"].get("sharpe"), base["metrics"].get("max_drawdown")
        recent, turnover = eras[code][RECENT[0]]["sharpe"], base["turnover"].get("annual_one_way_turnover")
        turnover_eq = base["turnover"].get("annual_one_way_turnover_equity_scaled")
        t3, c0 = corr["t3"][code], corr["c0"][code]
        t3_ok = bool(t3 and t3["rho"] is not None and abs(t3["rho"]) <= GATE["corr"])
        c0_ok = bool(c0["median"] is not None and abs(c0["median"]) <= GATE["corr"])
        checks: dict[str, Any] = {
            "full_sharpe": {"label": CHECKS[0], "value": full, "threshold": GATE["full_sharpe"], "passed": full is not None and full >= GATE["full_sharpe"]},
            "recent_sharpe": {"label": CHECKS[1], "value": recent, "threshold": GATE["recent_sharpe"],
                              "passed": recent is not None and recent >= GATE["recent_sharpe"]},
            "mdd": {"label": CHECKS[2], "value": mdd, "threshold": GATE["mdd"], "passed": mdd is not None and abs(float(mdd)) <= GATE["mdd"]},
            "turnover": {"label": CHECKS[3], "value": turnover, "threshold": GATE["turnover"], "passed": turnover is not None and turnover <= GATE["turnover"],
                         "value_equity_scaled": turnover_eq,
                         "passed_equity_scaled": turnover_eq is not None and turnover_eq <= GATE["turnover"]},
            "corr": {"label": CHECKS[4], "value": {"t3_rho": None if not t3 else t3["rho"], "c0_median_rho": c0["median"], "c0_max_abs": c0["max_abs"],
                                                   "c0_groups": c0["groups"]},
                     "threshold": {"t3": GATE["corr"], "c0": GATE["corr"]}, "passed": t3_ok and c0_ok, "t3_passed": t3_ok, "c0_passed": c0_ok},
            "hard": {"label": CHECKS[5], "value": {"gate_1": gate_1, "max_identity_error": facts["identity"][code]["max_identity_error"]},
                     "threshold": {"identity": GATE["identity"]},
                     "passed": gate_1 == "passed" and facts["sealed"] and facts["identity"][code]["under_1e9"]},
        }
        n_passed = sum(1 for check in checks.values() if check["passed"])
        out["candidates"][code] = {"checks": checks, "n_passed": n_passed, "admitted": n_passed == len(checks)}
    out["admitted"] = [code for code, item in out["candidates"].items() if item["admitted"]]
    return out


def _mark(ok: bool | None) -> str:
    return {True: "✓", False: "✗", None: "-"}[ok]


def _check_text(key: str, check: dict[str, Any]) -> str:
    """门槛判定表的一格：``✓ / ✗`` 加上门槛口径下的取值文本。"""
    value = check["value"]
    if key in ("full_sharpe", "recent_sharpe"):
        text = _num(value)
    elif key == "mdd":
        text = rp.pct(value)
    elif key == "turnover":
        text = f"{_num(value, 1)}×（按权益 {_num(check['value_equity_scaled'], 1)}×）"
    elif key == "corr":
        text = f"T3 {_signed(value['t3_rho'])} / C0 {_signed(value['c0_median_rho'])}（max abs {_signed(value['c0_max_abs'])}）"
    else:
        text = f"Gate 1 {GATE_1_LABELS[value['gate_1']]}；恒等式误差 {_signed(value['max_identity_error'], 12)}"
    return f"{_mark(check['passed'])} {text}"


def _fee_drag(run: dict[str, Any]) -> float | None:
    fees = run["levels"][BASE_TAG]["pnl"].get("sum_fees")
    return None if fees is None else float(fees) / (int(run["window"]["n_days"]) / 365.0)


def _first_signal(run: dict[str, Any]) -> str:
    return rp.clock(run["coverage"]["first_signal"]) if run["coverage"].get("first_signal") else rp.DASH


def p19r_blocks(data: dict[str, Any]) -> list[Block]:
    """横向对比的全部小节：(标题, 说明, 表头, 行)。"""
    codes, runs = data["codes"], data["runs"]
    rows = []
    for code in codes:
        run, level = runs[code], runs[code]["levels"]
        rows.append([
            code, *(_num(level[tag]["metrics"].get("sharpe")) for tag in LEVEL_TAGS), _num(data["eras"][code][RECENT[0]]["sharpe"]),
            rp.pct(level[BASE_TAG]["metrics"].get("max_drawdown")), rp.pct(level[BASE_TAG]["metrics"].get("ann_return")),
            rp.pct(level[BASE_TAG]["metrics"].get("ann_vol")), _num(level[BASE_TAG]["turnover"].get("annual_one_way_turnover"), 1),
            _num(level[BASE_TAG]["turnover"].get("annual_one_way_turnover_equity_scaled"), 1), rp.pct(_fee_drag(run)), _first_signal(run),
            _signed(data["facts"]["identity"][code]["max_identity_error"], 12),
        ])
    blocks: list[Block] = [(
        "1. 总表（开发验证窗 2021-03 ~ 2026-05，1,918 天；单条账本，没有种子）",
        "除「净夏普 · 各档」外的各列都在 0.08% 基准档上；近期 = 2023-12 ~ 2026-05 切片内夏普；年化换手 = 月度单边换手 × 12（初始净值单位的成交名义），"
        "「按权益」= 按成交前权益折算的成交名义 ÷ 年数；手续费拖拽 / 年 = 基准档手续费合计 ÷ 年数；首个可用信号 = 数据覆盖允许的第一个决策时点；"
        "账本恒等式误差 = 期末净值 − 初始净值 − (Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动)，要求 < 1e-9。",
        ["实验", *(f"净夏普 · {LEVEL_LABELS[tag]}" for tag in LEVEL_TAGS), "近期净夏普", "日线 MDD", "年化收益", "年化波动", "年化换手（单边）",
         "年化换手（按权益）", "手续费拖拽 / 年", "首个可用信号", "账本恒等式误差"], rows,
    )]
    rows = []
    for code in codes:
        act = runs[code]["levels"][BASE_TAG]["activity"]
        rows.append([
            code, rp.pct(act["share_hours_with_position"], 1), _num(act["mean_gross_exposure"], 3), _num(act["median_gross_exposure"], 3),
            _num(act["longest_flat_streak_days"], 1), rp.clock(act["first_entry"]) if act["first_entry"] else rp.DASH, str(act["n_entries"]),
            str(act["n_episodes_closed"]), rp.pct(act["net_per_traded_multiple"], 3), rp.pct(act["win_rate"], 1), _num(act["payoff_ratio"]),
            _num(act["mean_episode_hours"], 1),
        ])
    blocks.append((
        "2. 防空仓清单（0.08% 基准档）",
        "持仓小时占比 = 有持仓的小时 ÷ 全部小时；总敞口 = Σ|qty × close| / 权益（只在有持仓的小时上平均）；最长连续空仓 = 最长的连续无持仓小时段 ÷ 24；"
        "每 1× 成交净收益 = 净损益 ÷ 单边成交倍数；胜率与盈亏比只看已平仓的持仓段。",
        ["实验", "持仓小时占比", "平均总敞口", "中位总敞口", "最长连续空仓（天）", "首笔开仓", "开仓笔数（含反手）", "已平仓持仓段", "每 1× 成交净收益", "胜率", "盈亏比",
         "平均持仓（小时）"], rows,
    ))
    rows = []
    for code in codes:
        for tag in LEVEL_TAGS:
            block, kinds = runs[code]["levels"][tag], runs[code]["levels"][tag]["activity"]["fills_by_kind"]
            rows.append([
                code, LEVEL_LABELS[tag], _num(block["metrics"].get("sharpe")), rp.pct(block["metrics"].get("ann_return")),
                rp.pct(block["metrics"].get("max_drawdown")), _num(block["turnover"].get("annual_one_way_turnover"), 1), rp.pct(block["pnl"].get("sum_fees"), 3),
                *(rp.pct(kinds.get(kind, {}).get("fees", 0.0), 3) for kind in ("open", "add", "stop")),
                str(kinds.get("add", {}).get("n", 0)), str(kinds.get("stop", {}).get("n", 0)),
            ])
    blocks.append((
        "3. 五档成本与分腿费用（每档一条完整独立重放）",
        "费用是初始净值单位；开仓 / 加仓腿按该档的常规单边费率，止损离场与缺线强平按该档的 Taker 费率（Maker 档为 0.08%）。成本只改变费用，不改变信号。",
        ["实验", "档位", "净夏普", "净年化", "日线 MDD", "年化换手（单边）", "Σ费用", "开仓腿费用", "加仓腿费用", "止损腿费用", "加仓笔数", "止损笔数"], rows,
    ))
    for number, title, key, spans, note in (
        ("4.", "三段时代稳定性拆解（0.08% 基准档）", "eras", ERAS, "切片收益 = 切片内日收益复利，夏普与日线 MDD 都只在切片内计算（切片首日的净值记 1）。"),
        ("5.", "三大历史崩盘切片（0.08% 基准档；只描述）", "crashes", CRASHES, "与第 4 节同一口径；三大崩盘都落在开发验证窗内。"),
    ):
        rows = []
        for name, start, end in spans:
            for code in codes:
                block = data[key][code][name]
                rows.append([name, code, start, end, str(block["n_days"]), rp.pct(block["total_return"]), _num(block["sharpe"]), rp.pct(block["max_drawdown"])])
        blocks.append((f"{number} {title}", note, ["区间", "实验", "起", "止", "天数", "切片净收益", "切片净夏普", "切片日线 MDD"], rows))
    rows = []
    for code in codes:
        t3, c0 = data["correlation"]["t3"][code], data["correlation"]["c0"][code]
        rows.append([
            code, _signed(t3["rho"]) if t3 else rp.DASH, f"{t3['n_days']}（{t3['window'][0]} ~ {t3['window'][-1]}）" if t3 and t3["window"] else rp.DASH,
            *(_signed(c0["groups"][group]) for group in data["references"]["c0_groups"]), _signed(c0["median"]), _signed(c0["max_abs"]),
        ])
    blocks.append((
        "6. 日收益相关性（0.08% 基准档）",
        "与 `T3_ASVOL` 只在日期重叠的窗（2023-12 ~ 2026-05）上算；`C0-seq` 在全窗上逐集成组各算一个 ρ（门槛取跨组中位数，另报 max abs）。",
        ["实验", "与 T3_ASVOL ρ（重叠窗）", "重叠天数（窗）", *(f"与 C0-seq ρ · {group}" for group in data["references"]["c0_groups"]),
         "C0 跨组中位 ρ", "C0 max abs ρ"], rows,
    ))
    boot = data["pair"]
    conf = int(round(boot["confidence"] * 100))
    rows = [
        ["年化波动（原始）", rp.pct(boot["vol"]["left"]), rp.pct(boot["vol"]["right"]), rp.DASH, rp.DASH],
        ["同波动缩放系数 k = σ(Flat) / σ(Pyr)（R3-Pyr 的日收益 × k 后与 R3-Flat 同波动）", f"{boot['vol']['scale']:.4f}", rp.DASH, rp.DASH, rp.DASH],
        ["净夏普（与尺度无关）", _num(boot["sharpe"]["left"]), _num(boot["sharpe"]["right"]), _signed(boot["sharpe"]["diff"]),
         f"[{_signed(boot['sharpe']['ci_low'])}, {_signed(boot['sharpe']['ci_high'])}]"],
        ["年化收益（R3-Pyr 为同波动缩放后）", rp.pct(boot["return"]["left_matched_ann"]), rp.pct(boot["return"]["right_ann"]),
         _signed(boot["return"]["diff"], 4), f"[{_signed(boot['return']['ci_low'], 4)}, {_signed(boot['return']['ci_high'], 4)}]"],
        ["日线最大回撤（原始）", rp.pct(boot["mdd"]["left"]), rp.pct(boot["mdd"]["right"]), rp.DASH, rp.DASH],
        ["日线最大回撤（R3-Pyr 同波动缩放后）", rp.pct(boot["mdd"]["left_matched"]), rp.pct(boot["mdd"]["right"]), rp.DASH, rp.DASH],
    ]
    blocks.append((
        f"7. 同波动配对：R3-Pyr 对 R3-Flat（{boot['block_days']} 天循环区块 × {boot['n_boot']:,} 次配对 Bootstrap，种子 {boot['seed']}，{conf}% 区间）",
        "两条账本共用同一组区块下标；差 = R3-Pyr − R3-Flat；年化收益差在每个重采样样本内重算缩放系数。区间含 0 表示证据不足，不等于「没有差别」的证据。",
        ["指标", "R3-Pyr", "R3-Flat", "差（Pyr − Flat）", f"差的 {conf}% 区间"], rows,
    ))
    rows = []
    for code in codes:
        item = data["promotion"]["candidates"][code]
        rows.append([code, *(_check_text(key, check) for key, check in item["checks"].items()), f"{item['n_passed']} / 6", "准入" if item["admitted"] else "不准入"])
    blocks.append((
        "8. 六项独立支柱准入门槛判定（沿用阶段十五-A；开发验证窗、0.08% 基准档）",
        "六项全部满足才获准进入未来的联合多支柱组合评估（仍不解封 2026-06-01 起）。第 6 项里的 Gate 1（新增单测、AST 隔离、Ruff）由调用方如实告知；"
        "封存声明与账本恒等式由本报告逐场复核。",
        ["实验", *CHECKS, "通过项数", "结论"], rows,
    ))
    return blocks


# --------------------------------------------------------------------------------------
# 首页四问直答
# --------------------------------------------------------------------------------------
def _verdict(diff: float | None, boot: dict[str, Any]) -> str:
    """配对差的文字结论：区间不含 0 且差为正 → 正增量；不含 0 且为负 → 显著为负；否则证据不足。"""
    if rp.blank(diff) or not boot["excludes_zero"]:
        return "证据不足（区间含 0）"
    return "有真实正增量" if float(diff) > 0 else "显著为负"


def _span_text(blocks: dict[str, dict[str, Any]], names: tuple[str, ...], key: str, render) -> str:
    return " / ".join(render(blocks[name][key]) for name in names)


def four_answers(data: dict[str, Any]) -> list[str]:
    """首页四问直答：每一行两段加粗（结论加粗），全部数字由数据插值。"""
    codes, runs, promotion, boot = data["codes"], data["runs"], data["promotion"], data["pair"]
    admitted = promotion["admitted"]
    passed = "、".join(f"`{code}` {promotion['candidates'][code]['n_passed']} / 6" for code in codes)
    head = f"**{'、'.join(f'`{code}`' for code in admitted)} 过齐 6/6**" if admitted else "**没有任何一条新支柱过齐 6/6**"
    answers = [f"{head}（逐场通过项数：{passed}；0.08% 基准档、开发验证窗 2021-03 ~ 2026-05）。"]
    sharpe, ret, scale = boot["sharpe"], boot["return"], boot["vol"]["scale"]
    answers.append(
        f"**{_verdict(sharpe['diff'], sharpe)}**：R3-Pyr（任务书的 R19_PYR_SQUEEZE）对 R3-Flat（R19_SQUEEZE_FLAT）的同波动配对 ΔSharpe = "
        f"{_signed(sharpe['diff'])}，{int(round(boot['confidence'] * 100))}% 区间 [{_signed(sharpe['ci_low'])}, {_signed(sharpe['ci_high'])}]；"
        f"把 R3-Pyr 的日收益乘以 k = {scale:.3f}（σ(Flat) / σ(Pyr)）之后，年化收益差 {_signed(ret['diff'], 4)}"
        f"（区间 [{_signed(ret['ci_low'], 4)}, {_signed(ret['ci_high'], 4)}]），同波动下日线 MDD 为 R3-Pyr {rp.pct(boot['mdd']['left_matched'])} 对 "
        f"R3-Flat {rp.pct(boot['mdd']['right'])}（原始 {rp.pct(boot['mdd']['left'])} / {rp.pct(boot['mdd']['right'])}）。"
    )
    cost = "；".join(
        f"`{code}` " + " / ".join(_num(runs[code]["levels"][tag]["metrics"].get("sharpe")) for tag in LEVEL_TAGS) for code in codes
    )
    eras = "；".join(f"`{code}` " + _span_text(data["eras"][code], tuple(name for name, _, _ in ERAS), "sharpe", _num) for code in codes)
    crashes = "；".join(f"`{code}` " + _span_text(data["crashes"][code], tuple(name for name, _, _ in CRASHES), "total_return", rp.pct) for code in codes)
    squeeze = [code for code in codes if data["facts"]["kinds"][code] == "squeeze"]

    def leg_fees(code: str, tag: str) -> float:
        kinds = runs[code]["levels"][tag]["activity"]["fills_by_kind"]
        return float(sum(kinds.get(kind, {}).get("fees", 0.0) for kind in ("add", "stop")))

    parts = []
    for code in squeeze:
        total = float(runs[code]["levels"]["0.1500%"]["pnl"]["sum_fees"] or 0.0)
        share = rp.pct(leg_fees(code, "0.1500%") / total, 1) if total > 0 else rp.DASH
        parts.append(f"`{code}` 0.15% 档 {rp.pct(leg_fees(code, '0.1500%'), 3)}（占 Σ费用 {share}）、0.08% 档 {rp.pct(leg_fees(code, BASE_TAG), 3)}")
    stress = "；".join(parts) if parts else "本组没有止损 / 滚仓腿"
    answers.append(
        f"**五档成本 / 三段时代 / 三大崩盘**：净夏普按 0.05 / 0.08 / 0.10 / 0.15 / Maker 依次为 {cost}；三段时代（2021-03 ~ 2022-11 / "
        f"2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）净夏普 {eras}；三大崩盘切片（519 / LUNA / FTX）净收益 {crashes}；"
        f"止损与滚仓加仓两条腿的费用 {stress}。"
    )
    pyr = promotion["candidates"][PYR]["checks"]
    positive = _verdict(sharpe["diff"], sharpe) == "有真实正增量"
    if admitted:
        rec = f"**{'、'.join(f'`{code}`' for code in admitted)} 过齐六项，值得进入 `src/portfolio/` 的联合多支柱组合评估**"
    else:
        rec = "**没有候选过齐六项，本轮不建议接入 `src/portfolio/`**"
    satellite_ok = positive and pyr["mdd"]["passed"] and pyr["corr"]["passed"]
    sat = (
        "**建议作为 20% 卫星滚仓腿立项评估**（R3-Pyr 对 R3-Flat 的 ΔSharpe 区间不含 0 且为正，且 R3-Pyr 的回撤与相关性两项门槛通过）"
        if satellite_ok else "**不建议作为 20% 卫星滚仓腿立项**（须同时满足：ΔSharpe 区间不含 0 且为正、R3-Pyr 的回撤与相关性门槛通过）"
    )
    answers.append(f"{rec}；滚仓腿：{sat}。下一步只是工程侧建议，交研发团队裁定。")
    for line in answers:
        if line.count("**") < 2 or line.count("**") % 2:
            raise ValueError(f"四问直答的每一行至少要有一段成对的加粗结论：{line[:60]}")
    return [f"{number} {line}" for number, line in enumerate(answers, start=1)]


def p19r_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    lines += ["", "## 首页四问直答", "", *data["answers"], ""]
    for title, note, table_header, rows in p19r_blocks(data):
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(rp.md_table(table_header, rows))
    lines += ["", "## 9. 口径说明（工程侧确定，请研发团队确认）", ""]
    lines += [f"{number}. {text}" for number, text in enumerate(data["notes"], start=1)]
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 口径说明、组装与落盘
# --------------------------------------------------------------------------------------
def p19r_notes(runs: dict[str, dict[str, Any]], n_groups: int) -> list[str]:
    """口径说明（工程侧确定，请研发团队确认）：随报告原样列出；涉及数据覆盖的日期由各场汇总插值。"""
    first = {code: _first_signal(run) for code, run in runs.items()}
    r1, flat = runs["R1"]["coverage"], runs[FLAT]["coverage"]
    leverage = " / ".join(f"`{code}` {_num(runs[code]['levels'][BASE_TAG]['max_mtm_leverage'], 3)}" for code, _ in RUNS)
    return [
        "数据覆盖：5m metrics 的小时聚合在 2021-12 之前只有 BTC、大户持仓比（`m5_top_ls_pos_close`）在 2022-12 之前基本缺失。"
        f"`R1` 的滚动 Z-score 在 2021-12 之前只算得出 BTC 一个成员、2021-12 ~ 2022-11 大部分决策时点没有可计算成员（全窗 {r1['n_skipped_clock']} 个时点整点跳过、"
        f"平均每个时点 {_num(r1['avg_valid_per_clock'], 1)} 个成员可计算），2022-12 起才是完整的 20 成员截面；SQUEEZE 的 OI 闸门在 2021-12 之前只可能在 BTC 上通过"
        f"（`R3-Flat` 全窗 {flat['n_trigger']} 个触发里 {flat['n_trigger_gated']} 个通过）；`R2` 只用价格，不受影响。"
        f"各场的第一个可用信号是 R1 {first['R1']}、R2 {first['R2']}、R3-Flat {first['R3-Flat']}、R3-Pyr {first['R3-Pyr']}（UTC）。"
        "这是数据覆盖造成的，不是策略选择；六项门槛仍按任务书在整段 1,918 天上判定，防空仓清单如实报出空仓占比。",
        "SMART_LS：`top_ls_pos_ratio` / `all_ls_acc_ratio` / OI 取扩展面板的小时聚合 `m5_top_ls_pos_close` / `m5_global_ls_acc_close` / `m5_oi_close`"
        "（该小时最后一条有效 5m 记录），4H 柱内取最后一条有效小时记录；Z-score 用样本标准差，窗口内有效柱不足 120（180 × 2/3）记 NaN；"
        "OI 闸门同样约束反手的新腿（闸门不过就只平旧仓）；逆波动定仓沿用 CS_BASIS / P13_BASE 的算式，任务书没有给的 N_eff 取 6.0。",
        "RESID_MOM：日收益 = 每个 UTC 自然日最后一根有效 1H close 对前一日；OLS 窗口 [d − 29, d] 至少 20 对有效收益；"
        "波动率调整残差动量 = 窗口内残差均值 ÷ 样本标准差（7 日至少 5 个、14 日至少 10 个有效残差），等权复合后只对同一决策日的币池成员去均值；"
        "上 / 下四分位取线性插值分位，成员不足 6 个的时点不开新仓；已有多仓落到下四分位反手做空、跌破 0（中位数）平仓。",
        "SQUEEZE：4H 柱按 UTC 对齐且四根 1H 都有效；ATR_20 = 最近 20 柱真实波幅的均值（至少 16 柱有效）；低波压缩 = 当期 ATR / close "
        "不高于 [b − 179, b] 内有效值的线性插值 25% 分位（至少 120 柱有效；用秩计数实现，逐点等价于「严格小于当期值的个数 ≤ floor(0.25 (n − 1))」）；"
        "唐奇安通道 = 前 20 柱（不含当期）的最高价 / 最低价，**收盘价**突破才触发，向上做多、向下做空（任务书没有限定方向）；"
        "底仓权重 = min(单币上限, 1% / (2.0 × ATR_20 / 决策时收盘价))。",
        "SQUEEZE 的止损：成交后止损 = 成交价 ∓ 2.0 × 入场时的 ATR_20；移动止损 = 入场以来已闭合 4H 柱的最高价（空：最低价）− 2.5 × 当前 ATR_20，"
        "只朝有利方向移动；止损在每小时用该小时 high / low 触碰检查，跳空穿越按开盘价成交（单笔风险因此可能略超 1%），整笔持仓一次离场并计该档的 Taker 费。",
        "滚仓（R3-Pyr）：浮盈 = 4H 收盘对底仓成交价的变动，以入场时的 ATR_20 为固定单位 N；每一级只触发一次，先上移止损（保本 / 锁定 1.5 × N）"
        "再按该级比例 × 底仓数量加仓，受单币总上限 35% 与总杠杆上限 1.50× 约束（后者只等比压缩当次新开与加仓）；加仓在触发后的下一小时开盘价成交。",
        "两族共同的账本规则：决策时点的指令在该小时 1H open 成交；结算小时结束时仍持仓则记资金费；连续缺线 24 小时按最后有效 close 强平（Taker 费）；"
        "持仓合约在月初退池时于下一个决策时点平仓（R1 / R2 每日 UTC 00，SQUEEZE 每 4H）。账户级净敞口与总杠杆上限只在决策时点约束目标权重，"
        f"两次决策之间的价格漂移可以使盯市名义杠杆高于上限（四场的盯市名义杠杆最高依次为 {leverage}）。",
        f"相关性：与 `C0-seq`（`{C0_RUN_ID}`，{n_groups} 个集成组）取跨组中位 |ρ| ≤ 0.20（与阶段十五-A 处理 `P13_BASE` 的方式同一口径），"
        f"与 `T3_ASVOL` 只在日期重叠的窗（2023-12 ~ 2026-05）上算；`T3_ASVOL` 的本地逐日净值只用 2026-05-31 及之前的行，交叉核对只用 2025 年及"
        "之前的年度净值倍数（封存线之前的数据）。",
        "换手：门槛按「年化单边换手 = 月度单边换手 × 12」（初始净值单位的成交名义 ÷ 年数，与阶段十五-A 同一算式）判定；按成交前权益折算的换手另报，"
        "两者判定不同时第 8 节的该格同时列出两个数。",
        f"同波动配对：{BOOT['block_days']} 天循环区块 × {BOOT['n_boot']:,} 次、种子 {BOOT['seed']}、两条账本共用同一组区块下标；"
        "ΔSharpe 与尺度无关，年化收益差在每个重采样样本内把 R3-Pyr 的日收益乘以重算的 k = σ(Flat) / σ(Pyr)；区间含 0 只表示证据不足。",
        "六项门槛沿用阶段十五-A：全窗净夏普 ≥ 0.80、近期净夏普 ≥ 0.60、日线最大回撤 ≤ 20%、年化单边换手 ≤ 60×、相关性 |ρ| ≤ 0.20、Gate 1 与账本恒等式 < 1e-9；"
        "通过只表示获准进入未来的联合多支柱组合评估，仍不解封 2026-06-01 起。",
    ]


def _strip(block: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in block.items() if key not in ("daily_dates", "daily_returns")}


def build_comparison(
    root: Path | str = REPO_ROOT, *, details_root: Path | str | None = None, gate_1: str = "unknown", gate_1_note: str = "",
) -> dict[str, Any]:
    """只读已入库的汇总与本地明细，生成阶段十九-R 的横向对比报告；返回 ``{"markdown", "data"}``。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(root)
    details = Path(details_root) if details_root else root
    created = datetime.now(tz=UTC).isoformat()
    runs = {code: load_run(code, run_id, root) for code, run_id in RUNS}
    facts = check_runs(runs)
    window = facts["window"]
    t3, c0 = load_t3(root, details), load_c0(root)
    corr = correlation(runs, t3, c0)
    eras = {code: {name: _slice(*run["series"], start, end) for name, start, end in ERAS} for code, run in runs.items()}
    crashes = {code: {name: _slice(*run["series"], start, end) for name, start, end in CRASHES} for code, run in runs.items()}
    pair = paired_bootstrap(
        runs[PYR]["series"], runs[FLAT]["series"], block_days=BOOT["block_days"], n_boot=BOOT["n_boot"], seed=BOOT["seed"], confidence=BOOT["confidence"],
    )
    promotion = p19r_promotion(runs, eras, corr, facts, gate_1=gate_1)
    public = {
        code: {**{key: value for key, value in run.items() if key not in ("levels", "series")}, "levels": {tag: _strip(block) for tag, block in run["levels"].items()},
               "series": run["series"]}
        for code, run in runs.items()
    }
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(runs), "base_tag": BASE_TAG,
        "names": NAMES, "boot": BOOT,
        "window_note": rp.DEV_WINDOW_NOTE + "计分窗碰到历史研究对照窗（2023-12 ~ 2026-11），按 P0-05 只是研究对照，不视为未见样本外的证据。",
        "facts": facts, "runs": public, "eras": eras, "crashes": crashes, "correlation": corr, "pair": pair, "promotion": promotion,
        "references": {
            "t3": None if t3 is None else {key: t3[key] for key in ("code", "run_id", "source", "window", "cross_check_years")},
            "c0": {key: c0[key] for key in ("code", "run_id", "window", "stage", "reused_predictions_from")}, "c0_groups": sorted(c0["groups"]),
        },
        "thresholds": {"gate": GATE, "locked": LOCKED},
    }
    data["answers"] = four_answers(data)
    data["notes"] = p19r_notes(runs, len(c0["groups"]))
    admitted = promotion["admitted"]
    header = [
        "# 阶段十九-R · 纯规则新支柱快筛：R1 SMART_LS / R2 RESID_MOM / R3-Flat SQUEEZE / R3-Pyr SQUEEZE_PYR", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 计分窗口：{window['score_start'][:16].replace('T', ' ')} ~ {window['score_end'][:16].replace('T', ' ')} UTC（{window['n_days']} 天，"
        "与 AI 线 21 折开发验证窗严格同窗）；四场都是单条确定性账本（纯规则、零训练、零种子）。",
        f"- 生成时间：{created}",
        f"- Gate 1（新增单测 + 账本恒等式 + AST 隔离 + 封存断言 + Ruff）：{GATE_1_LABELS[gate_1]}{('（' + gate_1_note + '）') if gate_1_note else ''}",
        "- 数据来源：四场的入库汇总 `reports/rule_exp/r19_*/summary.json`（日收益序列就在汇总里）；与 `T3_ASVOL` 的相关性读它的本地逐日净值"
        f" `{T3_DAILY_NAV}`（只解析 2023-12-01 ~ 2026-05-31 的前 {T3_OVERLAP_DAYS} 行，读前与入库汇总交叉核对），与 `C0-seq` 的相关性读 `{C0_SUMMARY}`"
        f" 里 {len(c0['groups'])} 个集成组的基准档日收益。本报告不重跑、不重算、不调参。",
        "- 准入判定（沿用阶段十五-A 的六项独立支柱准入门槛，六项全部满足才获准进入未来的联合多支柱组合评估，仍不解封 2026-06-01 起）："
        + (f"**准入：{'、'.join(f'`{code}`' for code in admitted)}**" if admitted else "**没有任何一场满足全部六项准入门槛，不准入**")
        + "；逐场通过项数：" + "、".join(f"`{code}` {promotion['candidates'][code]['n_passed']} / 6" for code, _ in RUNS) + "。",
    ]
    markdown = p19r_markdown(data, header)
    _check_tables(markdown)
    return {"markdown": markdown, "data": data}


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写一张报告的 ``comparison.md`` / ``comparison.json``，返回 Markdown 的路径。"""
    _check_tables(report["markdown"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(report["markdown"], encoding="utf-8", newline="\n")
    (out_dir / "comparison.json").write_text(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return out_dir / "comparison.md"


__all__ = [
    "BASE_TAG", "BOOT", "C0_CODE", "C0_RUN_ID", "C0_SUMMARY", "CHECKS", "CONFIGS", "CONFIG_DIR", "CRASHES", "ERAS", "FLAT", "GATE", "GATE_1_STATUSES",
    "KIND_OF", "LEVEL_LABELS", "LEVEL_TAGS", "LOCKED", "NAMES", "N_DAYS", "OUT_DIR", "PYR", "RECENT", "RUNS", "SCORE_END", "SCORE_START", "T3_CODE",
    "T3_DAILY_NAV", "T3_NAV_COLUMN", "T3_RUN_ID", "T3_SUMMARY", "block_index", "build_comparison", "check_runs", "correlation", "four_answers",
    "load_c0", "load_run", "load_t3", "p19r_blocks", "p19r_markdown", "p19r_notes", "p19r_promotion", "paired_bootstrap", "write_report",
]
