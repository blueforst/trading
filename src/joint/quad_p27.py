"""【联合统一账户层 · 阶段二十七 Track 3 / Track 4】四支柱联合统一账户在编排层的那一半（docs/PHASE27_REGISTER.md 第 3.4 / 3.5 节、口径 K27-8 ~ K27-11）。

全部默认关闭，关闭时 :mod:`src.joint.quad_pipeline` 与 :mod:`src.joint.quad_pillar` 的代码路径与阶段二十六逐位相同：

* **配置键**（:func:`pop_phase27_keys`）：``carry.account.spot_collateral_ratio``（统一保证金账户的现货质押折算比例，缺省 ``0.0`` = Classic
  分离钱包）由联合层自己取出，不进入 ``src/carry`` 的 ``AccountParams``——非零值只有四支柱账户实现（``futures_equity`` 另加 ``ratio × 现货市值``，
  账本行、30% 保证金警戒线、``all_perp_deleverage`` 的 2.5× 杠杆线与两条「买现货占用期货保证金权益」的折算都读同一个比例）；单支柱账本与
  三支柱账户的配置里出现这个键，会被各自的解析器当作未知键拒绝。只读情景参考专用（主 ``Q_v3`` 竞争与晋级门禁一律 ``0.0``）；
* **闲置保证金机会型 Carry 副档**在 Carry 引擎里（``src/carry/backtester.py``，四个 ``idle_*`` 规则键），账户协议 ``current_perp_leverage()``
  由单支柱账本与四支柱账户各实现一份；
* **`K_CARRY_IDLE`**（:func:`carry_idle_trigger`）：只读两场已落盘的联合运行汇总（近期窗 ``p27_q3_carry_idle`` 与 5 年窗 ``p27_q3_carry_idle_5y``），
  跨集成组中位数逐项对照登记的阈值，纯函数、不重跑。
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import quad_pillar as qp

__all__ = [
    "BASE_TAG", "CARRY_IDLE_RUNS", "IDLE_KEYS", "JOINT_DIR", "MATRIX_PATH", "carry_idle_trigger", "check_idle_rules", "load_matrix27", "pop_phase27_keys",
]

MATRIX_PATH = "docs/phase27_matrix.yaml"
JOINT_DIR = "reports/joint"
BASE_TAG = "0.0800%"
IDLE_KEYS: tuple[str, ...] = ("idle_entry_ann_fund", "idle_exit_ann_fund_7d", "idle_max_perp_leverage", "idle_max_spot_weight")
CARRY_IDLE_RUNS: tuple[str, ...] = ("p27_q3_carry_idle", "p27_q3_carry_idle_5y", "p27_q3_carry_pm75_ro")


def pop_phase27_keys(cfg: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """取出 ``carry.account.spot_collateral_ratio`` 并校验；返回 ``(去掉这个键的配置副本, 质押折算比例)``。

    原配置字典不被改动（快照里写的仍是运行时读到的原始配置）。键缺省即 ``0.0``（Classic 分离钱包）。"""
    out = copy.deepcopy(cfg)
    account = out.get("carry", {}).get("account") if isinstance(out.get("carry"), dict) else None
    raw = account.pop("spot_collateral_ratio", 0.0) if isinstance(account, dict) else 0.0
    return out, qp.check_spot_collateral_ratio(raw)


def load_matrix27(root: Path) -> dict[str, Any]:
    return yaml.safe_load((Path(root) / MATRIX_PATH).read_text(encoding="utf-8"))


def check_idle_rules(rules: Mapping[str, Any], idle: Mapping[str, Any]) -> None:
    """核对一份配置的 ``carry.rules`` 段里机会型副档的四个键与主档键都等于登记的常数（任何一项不符即报错）。"""
    want = {key: float(idle[key]) for key in IDLE_KEYS}
    want.update({
        "entry_ann_fund_7d": float(idle["primary_entry_ann_fund_7d"]), "entry_ann_fund_3d": float(idle["primary_entry_ann_fund_3d"]),
        "max_positions": int(idle["primary_max_positions"]), "max_total_spot_weight": float(idle["primary_max_total_spot_weight"]),
    })
    got = {key: rules.get(key) for key in want}
    bad = {key: (got[key], value) for key, value in want.items() if got[key] is None or not math.isclose(float(got[key]), value, rel_tol=0.0, abs_tol=1e-12)}
    if bad:
        raise ValueError(f"Carry 段的机会型副档 / 主档键与登记不符：{bad}")


def _median(summary: Mapping[str, Any], tag: str, key: str) -> float:
    """某一档某一指标的跨集成组中位数（由逐组指标直接算，并与汇总里的 ``aggregate`` 交叉核对）。"""
    units = [str(unit) for unit in summary["units"]]
    values = [float(summary["groups"][unit]["levels"][tag]["metrics"][key]) for unit in units]
    if not all(np.isfinite(values)):
        raise ValueError(f"{summary.get('run_id')} 的 {tag} 档 {key} 含非有限值：{values}")
    median = float(np.median(values))
    landed = float(summary["aggregate"]["levels"][tag][key]["median"])
    if abs(median - landed) > 1e-12:
        raise ValueError(f"{summary.get('run_id')} 的 {tag} 档 {key} 跨组中位数 {median!r} 与汇总登记的 {landed!r} 不符")
    return median


def carry_idle_trigger(recent: Mapping[str, Any], five_year: Mapping[str, Any], matrix: Mapping[str, Any]) -> dict[str, Any]:
    """``K_CARRY_IDLE`` 的机械判定（口径 K27-10；只读两场联合运行的汇总，不重跑）。

    ① 近期窗 ``p27_q3_carry_idle`` 基准档 ``0.08%`` 的跨集成组中位数：净夏普严格高于 ``2.309`` **且**（累计收益 ≥ ``1.4329`` **或**
    日线最大回撤浅于 ``-0.1173`` 且净夏普不低于 ``2.309``）；② 5 年窗 ``p27_q3_carry_idle_5y`` 同档跨组中位净夏普 ≥ ``1.996`` **且**中位集成组
    账块的封顶压缩次数 ``n_cap_decisions`` < ``65``。两条都满足才算过线。阈值全部取自登记的参数矩阵 ``track3_idle_carry.pass_gate_k_carry_idle``。"""
    gate = matrix["track3_idle_carry"]["pass_gate_k_carry_idle"]
    sharpe_line, pair, five_line, cap_line = (
        float(gate["recent_sharpe_008_strictly_above"]), gate["recent_cum_ret_min_or_mdd_better"], float(gate["full_5y_sharpe_008_min"]),
        float(gate["full_5y_max_cap_decisions"]),
    )
    if recent.get("run_id") != CARRY_IDLE_RUNS[0] or five_year.get("run_id") != CARRY_IDLE_RUNS[1]:
        raise ValueError(f"K_CARRY_IDLE 的输入必须是 {CARRY_IDLE_RUNS[0]} 与 {CARRY_IDLE_RUNS[1]} 的汇总，得到 {recent.get('run_id')!r} / {five_year.get('run_id')!r}")
    recent_facts = {key: _median(recent, BASE_TAG, key) for key in ("sharpe", "total_return", "max_drawdown", "ann_return")}
    unit = str(five_year["median_unit"])
    cap_block = five_year["groups"][unit]["levels"][BASE_TAG].get("ai_leg") or {}
    caps = cap_block.get("cap", {}).get("n_cap_decisions")
    if caps is None:
        raise ValueError(f"{CARRY_IDLE_RUNS[1]} 的中位集成组 {unit} 账块没有 ai_leg.cap.n_cap_decisions")
    five_facts = {
        "sharpe": _median(five_year, BASE_TAG, "sharpe"), "total_return": _median(five_year, BASE_TAG, "total_return"),
        "max_drawdown": _median(five_year, BASE_TAG, "max_drawdown"), "ann_return": _median(five_year, BASE_TAG, "ann_return"),
        "median_unit": unit, "n_cap_decisions": int(caps),
    }
    by_return = recent_facts["total_return"] >= float(pair["cum_ret"])
    by_drawdown = recent_facts["max_drawdown"] > -float(pair["mdd"]) and recent_facts["sharpe"] >= sharpe_line
    checks = {
        "recent_sharpe_strictly_above": recent_facts["sharpe"] > sharpe_line,
        "recent_return_or_mdd": bool(by_return or by_drawdown),
        "five_year_sharpe_min": five_facts["sharpe"] >= five_line,
        "five_year_cap_decisions_below": five_facts["n_cap_decisions"] < cap_line,
    }
    return {
        "gate": "pass_gate_k_carry_idle", "passed": all(checks.values()), "checks": checks,
        "thresholds": {
            "recent_sharpe_008_strictly_above": sharpe_line, "recent_cum_ret_min": float(pair["cum_ret"]), "recent_mdd_better_than": -float(pair["mdd"]),
            "full_5y_sharpe_008_min": five_line, "full_5y_max_cap_decisions": cap_line,
        },
        "recent": {"run_id": recent["run_id"], "tag": BASE_TAG, **recent_facts, "via_return": bool(by_return), "via_drawdown": bool(by_drawdown)},
        "five_year": {"run_id": five_year["run_id"], "tag": BASE_TAG, **five_facts},
        "rule": (
            "① 近期窗 0.08% 档跨组中位净夏普 > 阈值 且（累计收益 ≥ 阈值 或 最大回撤浅于阈值 且 净夏普不低于阈值）；"
            "② 5 年窗 0.08% 档跨组中位净夏普 ≥ 阈值 且 中位集成组封顶压缩次数 < 阈值；两条都满足才过线"
        ),
    }
