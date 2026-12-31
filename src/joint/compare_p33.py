"""阶段三十三横向对比与一页决策摘要（docs/PHASE33_REGISTER.md 口径 K33-8 / K33-9；修订 01 返工单 R2 重写）。

只读已落盘的产物：Track 1B 的 16 场逐币过滤器矩阵（filter_matrix.json）、Track 1A 的 4 场连续联合运行（p33_q3_perp_* / p33_q3_vip0_*）、
Track 2A 的 5 个 AI 结构精简格与 Track 2B 的 5 个遗留线索终局格（含匹配对照）。写
``reports/joint/phase33_smallcap_perp/comparison.md`` 与 ``.json``。全部只读、零重训。

返工单 R2 的落点：
- ``K_SC_AI33`` 的 MDD 改善取 ``cand − base``（回撤为负数，正值 = 回撤更浅）、删去规格书未登记的 ``c > 1.0``；
- 六时点中位 / 最差 = 先按时点取三组中位、再跨六个时点取中位 / 最小（仓库统一口径）；
- LOYO 剔除的是候选相对基准增益 ``Δ_year`` 最大的同一年份（候选与基准剔同一年），连续与 ``$2,000 U`` 两口径都披露；
- ``K_SMALLCAP_JOINT33`` 五项标准全部实现并逐项 PASS / FAIL，另给累计修正 ``conservative_equity`` 的胜负；
- 配对 Bootstrap 的 50/50 融合格对现役基准 ``p33_ai_base_sc``（对照格只作附注）；
- ``exclude_top_adv_k`` 格另报实际交易子池（Rank 6–20）的样本外 RankIC；``p_sq_orth`` 只读诊断与 ``mean_factor_short_pred`` 尺度说明；
- 封存核验与输入核验 fail-closed（修订 01 Part B P0-2 / P1-2）：消费的每一格先过完成标记 + SHA-256，全部日收益序列与登记日历逐日相同。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import REPO_ROOT
from ..indep_ai import cells as ce
from ..indep_ai import compare_p23 as c23
from ..indep_ai import eval_common as ec
from . import compare_p32 as cp

STAGE = "阶段三十三 千 U 级纯永续实盘化与小资金专属增益 · 横向对比与一页决策摘要"
OUT_DIR = "reports/joint/phase33_smallcap_perp"
DEV_END = "2026-05-31"
GROUPS: tuple[str, ...] = ("g1", "g2", "g3")
HOURS: tuple[str, ...] = ("0", "4", "8", "12", "16", "20")
T2A_CELLS: tuple[str, ...] = ("p33_ai_base_sc", "p33_ai_ex_top5", "p33_ai_conc_neff4", "p33_ai_ex_top5_conc", "p33_ai_no_halfstep")
T2B_CELLS: tuple[str, ...] = ("p33_ai_short80_regd", "p33_asym_sqgate_orth", "p33_blend_asym_orth_regd", "p33_tcn_zscore", "p33_asym_orth_ctrl")
BASE_T2 = "p33_ai_base_sc"
MATRIX_PATH = f"{OUT_DIR}/filter_matrix.json"
WINDOWS: tuple[str, ...] = ("recent", "5y")
WINDOW_OF: dict[str, str] = {"recent": "recent", "5y": "full"}  # 矩阵 / 联合运行记的窗口名 → 登记的开发日历名（compare_p32.DEV_WINDOWS）
STRATEGIES: tuple[str, ...] = ("q3", "perp")
CAPITALS: tuple[int, ...] = (1000, 2000, 3000)
PROFILES: tuple[str, ...] = ("binance_usdm", "binance_usdm_u10")
CONTINUOUS_RUN_OF: dict[tuple[str, str], str] = {
    ("recent", "q3"): "p33_q3_vip0_recent", ("5y", "q3"): "p33_q3_vip0_5y", ("recent", "perp"): "p33_q3_perp_recent", ("5y", "perp"): "p33_q3_perp_5y",
}
TIERS: tuple[tuple[str, str], ...] = (("0.0800%", "0.08% Taker"), ("maker", "0.03% Maker"), ("vip0", "0.02% VIP0 Maker"))
T2_TIERS: tuple[tuple[str, str], ...] = (("0.0800%", "0.08% Taker"), ("maker_002", "0.02% Maker"))
T2_TAGS: tuple[str, ...] = tuple(tag for tag, _ in T2_TIERS)  # 读数必需的费率档键名（登记方案驱动的核验按它逐档要求）
GATE_CAPITALS: tuple[int, ...] = (1000, 2000)  # K_SC_AI33 登记的判定资金档（$1k / $2k × 两档费率）；$3k 只登记落盘、不进判定
SIX_PHASE_MEDIAN_MIN = 1.176  # K_SC_AI33 登记常数（= REGIME_D 的六时点中位）
SIX_PHASE_WORST_MIN = 0.959  # K_SC_AI33 登记常数（= REGIME_D 的六时点最差）
JOINT_THRESHOLDS: dict[str, float] = {"margin_ratio": 0.40, "deleverage_max": 3, "mdd_recent": -0.125, "mdd_5y": -0.135, "rejected_share": 0.03, "perp_edge": 0.05}
EX_TOP_K = 5
BOOT = dict(cp.BOOT)
POOL_UNTIL = "阶段三十三"


def run_id_of(window: str, strategy: str, capital: int, profile: str = "binance_usdm") -> str:
    return f"t1b_{window}_{strategy}_k{capital}_{profile}"


MATRIX_RUN_IDS: frozenset[str] = frozenset(
    run_id_of(window, strategy, capital, profile)
    for window in WINDOWS for strategy in STRATEGIES for capital in CAPITALS for profile in PROFILES if profile == "binance_usdm" or capital == 1000
)
MATRIX_CELLS: tuple[tuple[str, int, str], ...] = (
    *((window, 1000, "binance_usdm") for window in WINDOWS), *((window, 1000, "binance_usdm_u10") for window in WINDOWS),
    *((window, capital, "binance_usdm") for window in WINDOWS for capital in (2000, 3000)),
)


# --------------------------------------------------------------------------------------
# 读入与核验（fail-closed）
# --------------------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tier_block(rec: Mapping[str, Any], tier: str, group: str) -> Mapping[str, Any]:
    """矩阵一场里某组某档的读数块：0.08% / 0.03% Maker 在 ``groups[组].levels[档]``，0.02% VIP0 在 ``vip0_maker[组]``。"""
    if tier == "vip0":
        return rec["vip0_maker"][group]
    return rec["groups"][group]["levels"][tier]


def _cont_block(summary: Mapping[str, Any], tier: str, group: str) -> Mapping[str, Any]:
    """连续联合运行汇总里某组某档的读数块（键位与矩阵相同：``levels[档]`` 或 ``vip0_maker.groups[组]``）。"""
    if tier == "vip0":
        return summary["vip0_maker"]["groups"][group]
    return summary["groups"][group]["levels"][tier]


def _metric(block: Mapping[str, Any], key: str) -> Any:
    """读数块里的一个指标：三种块的键位不同（VIP0 的夏普在 ``metrics`` 下、保证金率在 ``account`` 下；矩阵档的夏普是平铺键）。"""
    if key in block:
        return block[key]
    if key in (block.get("metrics") or {}):
        return block["metrics"][key]
    return (block.get("account") or {}).get(key)


def _deleverage(block: Mapping[str, Any]) -> Any:
    value = _metric(block, "deleverage_n_triggers")
    return _metric(block, "n_halvings") if value is None else value


def _daily_dates(block: Mapping[str, Any]) -> list[str]:
    if "daily_dates" in block:
        return [str(day)[:10] for day in block["daily_dates"]]
    daily = block.get("daily")
    return [str(day)[:10] for day in daily["dates"]] if isinstance(daily, Mapping) else []


def _daily_returns(block: Mapping[str, Any]) -> list[float]:
    if "daily_returns" in block:
        return [float(v) for v in block["daily_returns"]]
    daily = block.get("daily")
    return [float(v) for v in daily["returns"]] if isinstance(daily, Mapping) else []


def _matrix_problems(matrix: Mapping[str, Any]) -> list[str]:
    """矩阵的完整核验：恰 16 场、每场每档日收益与登记日历逐日相同、累计保守修正带恒等式、AI 腿统计来自引擎。二次返工 V2-P0-2 / P0-4：另强校验每条记录
    的内部字段与外层字典键严格一致（``id`` / ``run_id_of(window, strategy, capital, profile)`` / ``carry_enabled == (strategy != "perp")``），纯永续
    ``perp`` 档三档费率（含 VIP0）的 ``carry_pnl`` 全为 0——同窗口同资金档的 ``q3`` 与 ``perp`` 整份记录互换（保留原字典键）必须被拦下。"""
    runs = matrix.get("runs") or {}
    problems: list[str] = []
    if set(runs) != set(MATRIX_RUN_IDS):
        missing, extra = sorted(set(MATRIX_RUN_IDS) - set(runs)), sorted(set(runs) - set(MATRIX_RUN_IDS))
        problems.append(f"filter_matrix.json 的场次集合不符（{len(runs)} 场；缺 {missing}、多 {extra}）")
    for rid in sorted(set(runs) & set(MATRIX_RUN_IDS)):
        rec = runs[rid]
        window = WINDOW_OF.get(rec.get("window"))
        if window is None:
            problems.append(f"{rid} 的窗口 {rec.get('window')!r} 不是登记的开发窗 {sorted(WINDOW_OF)}")
            continue
        if str(rec.get("right_boundary", "")) > DEV_END:
            problems.append(f"{rid} 的 right_boundary={rec.get('right_boundary')} > {DEV_END}")
        # V2-P0-4：记录内容必须与外层键一致（互换整份记录时内部字段对不上键）
        try:
            rebuilt = run_id_of(str(rec["window"]), str(rec["strategy"]), int(rec["capital"]), str(rec["profile"]))
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"{rid} 的 window / strategy / capital / profile 字段缺失或不成器（{exc}）")
        else:
            if str(rec.get("id")) != rid:
                problems.append(f"{rid} 的 id 字段是 {rec.get('id')!r}，与外层键不同（记录被互换或改写）")
            if rebuilt != rid:
                problems.append(f"{rid} 的内容字段拼出的是 {rebuilt}（window={rec.get('window')!r} strategy={rec.get('strategy')!r} capital={rec.get('capital')!r} profile={rec.get('profile')!r}），与外层键不同")
            if str(rec.get("strategy")) not in STRATEGIES:
                problems.append(f"{rid} 的 strategy {rec.get('strategy')!r} 不是 {STRATEGIES}")
            perp = str(rec.get("strategy")) == "perp"
            if not isinstance(rec.get("carry_enabled"), bool) or rec["carry_enabled"] != (not perp):
                problems.append(f"{rid} 的 carry_enabled={rec.get('carry_enabled')!r}，与 strategy={rec.get('strategy')!r} 不一致（纯永续必须 false、含现货必须 true）")
            if perp:
                for tier, _ in TIERS:
                    for group in GROUPS:
                        try:
                            value = _tier_block(rec, tier, group).get("carry_pnl")
                        except KeyError as exc:
                            problems.append(f"{rid} 缺键 {exc}")
                            continue
                        if not isinstance(value, (int, float)) or isinstance(value, bool) or float(value) != 0.0:
                            problems.append(f"{rid} 组 {group} 档 {tier} 的 carry_pnl={value!r}：纯永续档必须全为 0.0")
        try:
            for group in GROUPS:
                for tier, _ in TIERS:
                    block = _tier_block(rec, tier, group)
                    dates, returns = _daily_dates(block), _daily_returns(block)
                    problems.extend(cp.calendar_problems(dates, window, f"{rid} 组 {group} 档 {tier}"))
                    if len(returns) != len(dates) or not all(math.isfinite(v) for v in returns):
                        problems.append(f"{rid} 组 {group} 档 {tier} 的日收益与日期长度不符或含非有限值")
                    audit = block.get("filter_audit")
                    corrected = (audit or {}).get("conservative_equity")
                    if not isinstance(audit, Mapping) or not isinstance(audit.get("ai"), Mapping) or audit["ai"].get("source") != "DiscreteExecution.symbol_stats()":
                        problems.append(f"{rid} 组 {group} 档 {tier} 的逐腿过滤审计缺失或 AI 腿统计不是来自 DiscreteExecution.symbol_stats()")
                    if not isinstance(corrected, Mapping) or corrected.get("identity_error") is None or float(corrected["identity_error"]) > 1e-9 \
                            or corrected.get("removed_cumulative_end") is None or abs(float(corrected["removed_cumulative_end"]) - float(corrected["removed_net_pnl"])) > 1e-9:
                        problems.append(f"{rid} 组 {group} 档 {tier} 的累计保守修正缺失或恒等式误差 > 1e-9")
        except KeyError as exc:
            problems.append(f"{rid} 缺键 {exc}")
    return problems


def _verify_matrix(matrix: Mapping[str, Any]) -> None:
    problems = _matrix_problems(matrix)
    if problems:
        raise ValueError("filter_matrix.json 核验失败：" + "；".join(problems[:8]))


def registry_requirements(cell_id: str) -> dict[str, Any]:
    """登记方案（:func:`src.indep_ai.cells.p33_find_cell`）：这一格**必须**落盘的资金档 ``capitals``、费率档（``T2_TIERS`` 都在 ``cell.tiers`` 里）、
    集成组 ``GROUPS`` 与决策时点 ``HOURS``。只有登记里只跑 ``$2k`` 的 ``p33_ai_short80_regd`` 不含 ``$1k``；读数一律从这里取，不在读数处跳过 ``None``。"""
    cell = ce.p33_find_cell(cell_id)
    return {
        "cell_id": cell_id, "capitals": tuple(int(capital) for capital in cell.capitals), "tiers": T2_TAGS,
        "groups": tuple(cell.groups) if cell.groups else GROUPS, "hours": HOURS if cell.phases else (),
        "model_tiers": tuple(cell.tiers),
    }


def registry_problems(cell_id: str, summary: Mapping[str, Any]) -> list[str]:
    """一格汇总相对登记方案的缺证清单（二次返工 V2-P0-4）：缺任一登记资金档 / 费率档 / 集成组 / 时点，或多出未登记的资金档，都是问题。
    调用方拿到非空清单必须抛 :class:`ValueError`——严禁跳过缺失项继续算最差时点或缩减检查项数（删掉 ``$1k`` 与三组 ``20 UTC`` 曾把候选从 FAIL 翻成 PASS）。"""
    need = registry_requirements(cell_id)
    problems: list[str] = []
    if str(summary.get("cell") or "") != cell_id:
        problems.append(f"{cell_id} 汇总的 cell 字段是 {summary.get('cell')!r}")
    groups = summary.get("groups") or {}
    if not isinstance(groups, Mapping) or set(groups) != set(need["groups"]):
        problems.append(f"{cell_id} 的集成组 {sorted(groups) if isinstance(groups, Mapping) else type(groups).__name__} ≠ 登记 {sorted(need['groups'])}")
    missing_tiers = [tier for tier in need["tiers"] if tier not in need["model_tiers"]]
    if missing_tiers:
        problems.append(f"{cell_id} 登记的费率档 {need['model_tiers']} 不包含读数必需的 {missing_tiers}")
    for group in need["groups"]:
        block = groups.get(group) if isinstance(groups, Mapping) else None
        levels = (block or {}).get("levels") if isinstance(block, Mapping) else None
        absent = [tier for tier in need["tiers"] if not isinstance(levels, Mapping) or tier not in levels]
        if absent:
            problems.append(f"{cell_id} 组 {group} 缺登记费率档 {absent}")
        if need["hours"]:
            phases = (block or {}).get("phases") if isinstance(block, Mapping) else None
            absent_hours = [hour for hour in need["hours"] if not isinstance(phases, Mapping) or not isinstance(phases.get(hour), Mapping)
                            or not isinstance((phases[hour] or {}).get("metrics"), Mapping) or (phases[hour]["metrics"] or {}).get("sharpe") is None]
            if absent_hours:
                problems.append(f"{cell_id} 组 {group} 缺登记决策时点 {absent_hours}（或该时点没有夏普）")
    caps = summary.get("constrained")
    caps = caps if isinstance(caps, Mapping) else {}
    missing_caps = [str(capital) for capital in need["capitals"] if str(capital) not in caps]
    if missing_caps:
        problems.append(f"{cell_id} 缺登记资金档 {missing_caps}（登记方案 capitals={list(need['capitals'])}；只有 p33_ai_short80_regd 登记为只跑 $2k）")
    extra_caps = sorted(set(caps) - {str(capital) for capital in need["capitals"]})
    if extra_caps:
        problems.append(f"{cell_id} 多出未登记的资金档 {extra_caps}")
    for capital in need["capitals"]:
        part = caps.get(str(capital)) if isinstance(caps, Mapping) else None
        part_groups = (part or {}).get("groups") if isinstance(part, Mapping) else None
        for group in need["groups"]:
            block = part_groups.get(group) if isinstance(part_groups, Mapping) else None
            levels = (block or {}).get("levels") if isinstance(block, Mapping) else None
            absent = [tier for tier in need["tiers"] if not isinstance(levels, Mapping) or tier not in levels]
            if absent:
                problems.append(f"{cell_id} 资金档 {capital} U 组 {group} 缺登记费率档 {absent}")
            if not isinstance(block, Mapping) or not isinstance(block.get("execution"), Mapping):
                problems.append(f"{cell_id} 资金档 {capital} U 组 {group} 缺离散执行的拒单统计（execution）")
    return problems


def load_track2(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """读 Track 2A / 2B 的十个格：每一格先过 :func:`compare_p32.verify_landed_cell`（完成标记 + 三件套 + 明细 SHA-256），否则拒绝读取；
    读入后立刻按登记方案核验必需的资金档 / 费率档 / 组 / 时点（:func:`registry_problems`），缺任一项拒绝（二次返工 V2-P0-4）。"""
    t2a: dict[str, dict[str, Any]] = {}
    t2b: dict[str, dict[str, Any]] = {}
    for cell_id in T2A_CELLS:
        folder = cp.verify_landed_cell(root, ce.P33_T2A_DIR, cell_id)
        t2a[cell_id] = _load_json(folder / "summary.json")
    for cell_id in T2B_CELLS:
        folder = cp.verify_landed_cell(root, ce.P33_T2B_DIR, cell_id)
        t2b[cell_id] = _load_json(folder / "summary.json")
    problems = [problem for cell_id, summary in (*t2a.items(), *t2b.items()) for problem in registry_problems(cell_id, summary)]
    if problems:
        raise ValueError("Track 2 的格相对登记方案缺证：" + "；".join(problems[:8]))
    return t2a, t2b


def track2_trust(root: Path) -> dict[str, dict[str, Any]]:
    """十个 Track 2 格的可信状态（二次返工 V2-P1-1）：三件套是否通过 SHA-256、明细清单是否在并核验通过（历史格的标记可能不含 ``details``）、
    清单是否为事后补记及其说明。报告的输入核验一行必须按这里读到的**实际状态**措辞。"""
    return {
        **{cid: cp.landed_cell_trust(root, ce.P33_T2A_DIR, cid) for cid in T2A_CELLS},
        **{cid: cp.landed_cell_trust(root, ce.P33_T2B_DIR, cid) for cid in T2B_CELLS},
    }


DETAIL_TOL = 1e-8  # 明细 CSV 往返（有限位十进制）带来的舍入在 1e-12 量级；按 1e-8 × max(1, |x|) 判一致


def _close(a: Any, b: Any) -> bool:
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= DETAIL_TOL * max(1.0, abs(x), abs(y))


def _ledger_level_problems(ledger: Any, level: Mapping[str, Any], what: str, *, capital: float | None) -> list[str]:
    """账本 CSV 各列之和与汇总基准档登记的聚合读数逐项一致：手续费 / 价格损益 / 资金费；``traded_multiple`` = Σ traded（受限档再除以资金）。"""
    problems = []
    for key, column in (("sum_fees", "fees"), ("sum_price_pnl", "price_pnl"), ("sum_funding", "funding_pnl")):
        if column not in ledger.columns:
            problems.append(f"{what} 的账本没有 {column} 列")
        elif not _close(float(ledger[column].sum()), level.get(key)):
            problems.append(f"{what} 的账本 {column} 之和 {float(ledger[column].sum())!r} ≠ 汇总的 {key}={level.get(key)!r}")
    if "traded" in ledger.columns:
        traded = float(ledger["traded"].sum()) / (capital if capital else 1.0)
        if not _close(traded, level.get("traded_multiple")):
            problems.append(f"{what} 的账本 traded 之和（÷资金）{traded!r} ≠ 汇总的 traded_multiple={level.get('traded_multiple')!r}")
    return problems


def _fills_fee_problems(fills: Any, level: Mapping[str, Any], what: str) -> list[str]:
    """成交明细的手续费之和与汇总登记的 sum_fees 一致（成交与账本两份明细互相印证）。"""
    if "fee" not in fills.columns:
        return [f"{what} 的成交明细没有 fee 列"]
    total = float(fills["fee"].sum())
    return [] if _close(total, level.get("sum_fees")) else [f"{what} 的成交明细 fee 之和 {total!r} ≠ 汇总的 sum_fees={level.get('sum_fees')!r}"]


def detail_summary_problems(cell_id: str, summary: Mapping[str, Any], detail: Path) -> list[str]:
    """明细与**封存汇总**的交叉核验（二次返工 V2-P1-1：给历史格补记明细清单时的验真依据）。逐组：连续路径的 ``ledger_<组>.csv`` 各列之和、
    ``fills_<组>.csv`` 的手续费之和必须等于汇总基准档（``0.0800%``）登记的 ``sum_fees`` / ``sum_price_pnl`` / ``sum_funding`` / ``traded_multiple``；
    落了受限明细的资金档（``*_k<资金>.csv``）同样与 ``constrained`` 的基准档登记一致。汇总本身已由完成标记的 SHA-256 锁定，所以这是把明细
    绑定到封存汇总上的独立证据；任一项不符即返回问题清单（空 = 通过）。"""
    cell = ce.p33_find_cell(cell_id)
    problems: list[str] = []
    for group in GROUPS:
        ledger_path, fills_path = detail / f"ledger_{group}.csv", detail / f"fills_{group}.csv"
        if not ledger_path.is_file() or not fills_path.is_file():
            problems.append(f"{cell_id} 组 {group} 缺连续路径的 ledger / fills 明细")
            continue
        try:
            level = summary["groups"][group]["levels"][ce.P33_PRIMARY]
            problems += _ledger_level_problems(pl.read_csv(ledger_path), level, f"{cell_id} 组 {group} 连续", capital=None)
            problems += _fills_fee_problems(pl.read_csv(fills_path), level, f"{cell_id} 组 {group} 连续")
            for capital in cell.capitals:
                fills_k = detail / f"fills_{group}_k{capital}.csv"
                if not fills_k.is_file():
                    continue  # 受限明细只落最小资金档（p33_run_cell 的登记行为）
                level_k = summary["constrained"][str(capital)]["groups"][group]["levels"][ce.P33_PRIMARY]
                what = f"{cell_id} 组 {group} 受限 {capital} U"
                ledger_k = detail / f"ledger_{group}_k{capital}.csv"
                if ledger_k.is_file():
                    problems += _ledger_level_problems(pl.read_csv(ledger_k), level_k, what, capital=float(capital))
                problems += _fills_fee_problems(pl.read_csv(fills_k), level_k, what)
        except (KeyError, TypeError) as exc:
            problems.append(f"{cell_id} 组 {group} 的汇总缺少交叉核验需要的登记（{exc}）")
    return problems


BACKFILL_METHOD = "明细与封存汇总交叉核验：逐组 ledger 各列之和 / fills 手续费之和 / traded_multiple（受限档 ÷ 资金）与完成标记锁定的 summary.json 基准档登记一致（容差 1e-8 × max(1, |x|)）"
TRACK2_DETAIL_CELLS: tuple[tuple[str, str, str], ...] = tuple(
    (cid, ce.P33_T2A_DIR, ce.P33_T2A_DETAIL) for cid in T2A_CELLS
) + tuple((cid, ce.P33_T2B_DIR, ce.P33_T2B_DETAIL) for cid in T2B_CELLS)


def backfill_detail_manifests(root: Path, cells: Sequence[tuple[str, str, str]] = TRACK2_DETAIL_CELLS, *, note: str) -> dict[str, Any]:
    """给历史格补记明细清单（二次返工 V2-P1-1）：``cells`` 是 ``(格 id, 入库目录, 明细目录)``；每一格先过三件套核验，再做 :func:`detail_summary_problems`
    的交叉核验，**全部通过才写**（任一格不通过：一个字节不写、抛 :class:`ValueError`）；已有清单的格原样跳过。"""
    pending: list[tuple[str, Path, Path]] = []
    skipped: list[str] = []
    problems: list[str] = []
    for cell_id, folder, detail_dir in cells:
        trust = cp.landed_cell_trust(root, folder, cell_id)
        if trust["details"] == cp.DETAIL_VERIFIED:
            skipped.append(cell_id)
            continue
        detail = root / detail_dir / cell_id
        summary = _load_json(trust["cell_dir"] / "summary.json")
        found = detail_summary_problems(cell_id, summary, detail)
        problems += found
        if not found:
            pending.append((cell_id, trust["cell_dir"], detail))
    if problems:
        raise ValueError("明细与封存汇总的交叉核验没有全部通过，一个清单都不补记：" + "；".join(problems[:8]))
    out: dict[str, Any] = {"skipped_already_registered": skipped, "registered": {}, "method": BACKFILL_METHOD, "note": note}
    for cell_id, runs, detail in pending:
        extra = ce.register_detail_manifest(root, runs, detail, note=note, method=BACKFILL_METHOD)
        out["registered"][cell_id] = {"n_details": len(extra["details"]), "detail_dir": extra["detail_dir"], "at": extra["detail_manifest_backfill"]["at"]}
    return out


def load_continuous(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """四场连续联合运行的汇总（不是格，没有完成标记：记下每个文件的 SHA-256 进报告，缺文件即拒绝）。"""
    out: dict[str, dict[str, Any]] = {}
    inputs: dict[str, str] = {}
    for rid in CONTINUOUS_RUN_OF.values():
        path = root / "reports" / "joint" / rid / "summary.json"
        if not path.is_file():
            raise ValueError(f"连续联合运行 {rid} 的 summary.json 不在（缺证），拒绝读取")
        inputs[path.relative_to(root).as_posix()] = _sha256(path)
        out[rid] = _load_json(path)
    return out, inputs


def _seal_check(summaries: Mapping[str, Mapping[str, Any]], registry: Mapping[str, str] | None = None) -> dict[str, Any]:
    """封存核验（修订 01 Part B P1-2 完整日历）：每个汇总的评估窗必须是登记的开发窗之一；逐组、逐档（含各资金档的受限格与 VIP0 档）的
    日收益日期向量都与该窗的登记日历逐日相同——拒绝空序列、截断、缺日、重复、乱序，以及把 ``2026-06-01`` 藏在序列任意位置的越界。

    ``registry``（二次返工 V2-P0-4）：``{汇总代号: 登记格 id}``——登记过的格另按登记方案核验必需的资金档 / 费率档 / 组 / 时点
    （:func:`registry_problems`），缺任一项记为封存核验问题。"""
    problems: list[str] = []
    right: dict[str, str] = {}
    for code, summary in summaries.items():
        if registry and code in registry:
            problems.extend(registry_problems(registry[code], summary))
        window = summary.get("window") or {}
        end = str(window.get("end") or window.get("oos_end") or "")[:10]
        right[code] = end
        panel_end = str(window.get("panel_end") or "")[:10]
        if panel_end and panel_end > DEV_END:
            problems.append(f"{code} 面板右边界 {panel_end} > {DEV_END}")
        if end and end > DEV_END:
            problems.append(f"{code} 评估窗右边界 {end} > {DEV_END}")
        name = cp.window_of(summary)
        if name is None:
            problems.append(f"{code} 评估窗 {window.get('start') or window.get('oos_start')} ~ {end} 不是登记的开发窗 {sorted(cp.DEV_WINDOWS)}")
            continue
        blocks: list[tuple[str, Mapping[str, Any]]] = []
        for group, block in (summary.get("groups") or {}).items():
            blocks.extend((f"组 {group} 档 {tag}", level) for tag, level in (block.get("levels") or {}).items())
        for capital, part in (summary.get("constrained") or {}).items():
            for group, block in (part.get("groups") or {}).items():
                blocks.extend((f"{capital} U 组 {group} 档 {tag}", level) for tag, level in (block.get("levels") or {}).items())
        vip0 = summary.get("vip0_maker")
        if isinstance(vip0, Mapping):
            blocks.extend((f"VIP0 组 {group}", block) for group, block in (vip0.get("groups") or {}).items())
        if not blocks:
            problems.append(f"{code} 没有任何日收益序列")
        for label, block in blocks:
            problems.extend(cp.calendar_problems(_daily_dates(block), name, f"{code} {label}"))
    return {"sealed": not problems, "problems": problems, "right_boundaries": right}


# --------------------------------------------------------------------------------------
# 读数
# --------------------------------------------------------------------------------------
def _median(values: Sequence[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.median(clean)) if clean else None


def _group_median(summary: Mapping[str, Any], tag: str, key: str = "sharpe") -> float:
    """三组读数的中位；任一组缺这一档 / 这一指标直接抛 :class:`ValueError`（二次返工 V2-P0-4：不靠 ``_median`` 跳过 ``None`` 少算一组）。"""
    values = []
    for g in GROUPS:
        value = ((summary.get("groups") or {}).get(g, {}).get("levels", {}).get(tag, {}) or {}).get("metrics", {}).get(key)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"{summary.get('cell')} 组 {g} 档 {tag} 的 {key} 缺失或不是有限数（{value!r}），拒绝读数")
        values.append(float(value))
    return float(np.median(values))


def _t2_facts(summary: Mapping[str, Any], cell_id: str, tag: str = "0.0800%") -> dict[str, Any]:
    """一个格在基准档的读数。六时点中位 / 最差（返工单 R2-2）：先按时点取三组中位，再跨六个时点取中位 / 最小。

    二次返工 V2-P0-4：``cell_id`` 必须是登记的格；读数前先按登记方案核验（:func:`registry_problems`）——缺任一登记组 / 时点 / 费率档直接抛
    :class:`ValueError`，不跳过 ``None`` 继续算（旧写法把缺失的时点 / 组从 ``present`` 里剔掉，最差时点与检查项数随之缩水）。"""
    problems = registry_problems(cell_id, summary)
    if problems:
        raise ValueError(f"{cell_id} 相对登记方案缺证，拒绝读数：" + "；".join(problems[:6]))
    groups = summary["groups"]
    present = list(GROUPS)

    def sharpe_of(block: Mapping[str, Any] | None, what: str) -> float:
        value = ((block or {}).get("metrics") or {}).get("sharpe")
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"{cell_id} 的 {what} 没有有限夏普（{value!r}），拒绝读数")
        return float(value)

    by_hour = {h: _median([sharpe_of(groups[x]["phases"][h], f"组 {x} 时点 {h}") for x in present]) for h in HOURS}
    hourly = [v for v in by_hour.values() if v is not None]
    # 拒单统计只来自登记的受限格（连续数量路径的 groups[*] 不落 execution）：取判定资金档里最先登记的一档；登记方案没有资金档的格（Phase 32 收口
    # 遗产的四个格）没有这项读数，如实记 None 并写明原因——不在读数处临时挑一个落了的资金档。
    need = registry_requirements(cell_id)
    rejected: list[float] = []
    rejected_capital = next((capital for capital in GATE_CAPITALS if capital in need["capitals"]), need["capitals"][0] if need["capitals"] else None)
    if rejected_capital is not None:
        part = summary["constrained"][str(rejected_capital)]["groups"]
        for x in present:
            value = ((part[x].get("execution") or {}).get(tag, {}) or {}).get("rejected", {}).get("share_of_requested")
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"{cell_id} 资金档 {rejected_capital} U 组 {x} 档 {tag} 的拒单占比缺失或不是有限数（{value!r}），拒绝读数")
            rejected.append(float(value))
    return {
        "sharpe": _group_median(summary, tag), "mdd": _group_median(summary, tag, "max_drawdown"), "ann_return": _group_median(summary, tag, "ann_return"),
        "phases_by_hour": by_hour, "phases_median": _median(hourly), "phases_min": min(hourly) if hourly else None,
        "rejected_share": _median(rejected) if rejected else None,
        "rejected_share_capital": rejected_capital,
        "rejected_share_note": f"取自登记的 {rejected_capital} U 受限格" if rejected_capital is not None else "登记方案没有受限格（capitals=()），没有这项读数",
        "rank_ic": _median([groups[x].get("rank_ic") for x in present]),
        "sharpe_by_group": {x: groups[x]["levels"][tag]["metrics"]["sharpe"] for x in present},
        "n_groups": len(present),
    }


def _daily_of(summary: Mapping[str, Any], tag: str = "0.0800%") -> dict[str, tuple[list[str], list[float]]]:
    """连续数量路径各组基准档的日收益（``{组: (日期, 收益)}``）。"""
    out: dict[str, tuple[list[str], list[float]]] = {}
    for group in GROUPS:
        block = (summary.get("groups") or {}).get(group, {}).get("levels", {}).get(tag)
        if block is not None:
            out[group] = (_daily_dates(block), _daily_returns(block))
    return out


def _daily_of_cap(summary: Mapping[str, Any], capital: int, tag: str = "0.0800%") -> dict[str, tuple[list[str], list[float]]] | None:
    """某资金档受限格各组基准档的日收益；这一格没有该资金档 → ``None``。"""
    part = (summary.get("constrained") or {}).get(str(capital))
    if not part:
        return None
    out: dict[str, tuple[list[str], list[float]]] = {}
    for group in GROUPS:
        block = (part.get("groups") or {}).get(group, {}).get("levels", {}).get(tag)
        if block is not None:
            out[group] = (_daily_dates(block), _daily_returns(block))
    return out or None


def _matrix_daily(rec: Mapping[str, Any], tier: str) -> dict[str, tuple[list[str], list[float]]]:
    return {g: (_daily_dates(_tier_block(rec, tier, g)), _daily_returns(_tier_block(rec, tier, g))) for g in GROUPS}


def _same_calendar(left: Mapping[str, Any], right: Mapping[str, Any], what: str) -> None:
    if set(left) != set(right):
        raise ValueError(f"{what}：候选与基准的集成组集合不同（{sorted(left)} 对 {sorted(right)}）")
    for group in left:
        if left[group][0] != right[group][0]:
            raise ValueError(f"{what}：组 {group} 的日收益日期向量与基准不一致")


def loyo_after_drop_best(cand_daily: Mapping[str, Any], base_daily: Mapping[str, Any]) -> dict[str, Any]:
    """返工单 R2-3 的防单年检验：逐年夏普在三组均值日收益上算，``Δ_year = cand_year_sharpe − base_year_sharpe``；剔除 ``Δ_year`` 最大的
    **同一年份**（平手取更早年）后，候选与基准各自重算剩余样本的全窗夏普，``LOYO ΔSharpe = cand_loyo − base_loyo``。"""
    _same_calendar(cand_daily, base_daily, "LOYO")
    cand, base = cp.yearly_loyo(cand_daily), cp.yearly_loyo(base_daily)
    years = [str(y) for y in cp.YEARS]
    delta = {y: cand["years"][y]["mean_sharpe"] - base["years"][y]["mean_sharpe"] for y in years if cand["years"][y]["mean_sharpe"] is not None and base["years"][y]["mean_sharpe"] is not None}
    if not delta:
        raise ValueError("LOYO：没有一年同时有候选与基准的夏普")
    dropped = max(sorted(delta), key=lambda y: (delta[y], -int(y)))
    loyo = {y: cand["loyo"][y]["mean_sharpe"] - base["loyo"][y]["mean_sharpe"] for y in years}
    return {
        "delta_year": delta, "dropped_year": dropped, "max_delta_year": delta[dropped], "loyo_delta": loyo[dropped], "loyo_by_year": loyo, "loyo_min": min(loyo.values()),
        "cand_year_sharpe": {y: cand["years"][y]["mean_sharpe"] for y in years}, "base_year_sharpe": {y: base["years"][y]["mean_sharpe"] for y in years},
        "cand_loyo": {y: cand["loyo"][y]["mean_sharpe"] for y in years}, "base_loyo": {y: base["loyo"][y]["mean_sharpe"] for y in years},
        "definition": "三组均值日收益上的逐年夏普；dropped_year = argmax(cand − base)；LOYO ΔSharpe = 同剔该年后候选全窗夏普 − 基准全窗夏普",
    }


def _paired(left: Mapping[str, Any], right: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return ec.paired_block_bootstrap(_daily_of(left), _daily_of(right), block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])


def _med_cap(block: Mapping[str, Any], tag: str, key: str = "sharpe") -> float:
    """一个资金档三组读数的中位；任一组缺这一档 / 这一指标直接抛 :class:`ValueError`（二次返工 V2-P0-4）。"""
    values = []
    for g in GROUPS:
        value = ((block.get(g) or {}).get("levels", {}).get(tag, {}) or {}).get("metrics", {}).get(key)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"资金档组 {g} 档 {tag} 的 {key} 缺失或不是有限数（{value!r}），拒绝读数")
        values.append(float(value))
    return float(np.median(values))


def _rejected_share(block: Mapping[str, Any], tag: str, what: str) -> float:
    """一个资金档三组 AI 腿被拒名义占比的中位；任一组缺统计直接抛 :class:`ValueError`。"""
    values = []
    for g in GROUPS:
        value = ((block.get(g) or {}).get("execution") or {}).get(tag, {})
        value = (value.get("rejected") or {}).get("share_of_requested") if isinstance(value, Mapping) else None
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"{what} 组 {g} 档 {tag} 的被拒名义占比缺失或不是有限数（{value!r}），拒绝读数")
        values.append(float(value))
    return float(np.median(values))


def _gate_t2(candidate: Mapping[str, Any], base: Mapping[str, Any], *, cell_id: str, base_id: str = BASE_T2) -> dict[str, Any]:
    """K_SC_AI33（docs/PHASE33_REGISTER.md 0.5；返工单 R2 修正符号、六时点与 LOYO）。

    二次返工 V2-P0-4：候选与基准先各过一遍登记核验（:func:`registry_problems`），缺任一登记资金档 / 费率档 / 组 / 时点直接抛 :class:`ValueError`；
    判定用的资金档是 K_SC_AI33 登记的 :data:`GATE_CAPITALS` 与格登记资金档的交集（Track 2A 五格都是 ``$1k / $2k``，只有登记里只跑 ``$2k`` 的
    ``p33_ai_short80_regd`` 不含 ``$1k``），每个判定资金档 × 两档费率各一项「严格优于基准」，``$1k`` 另有一项被拒名义占比。
    ``n_checks`` 随结果落盘，与登记推出的 ``expected_checks`` 必须相等（T2A 九项、short80 六项）。"""
    for what, summary, cid in (("候选", candidate, cell_id), ("基准", base, base_id)):
        problems = registry_problems(cid, summary)
        if problems:
            raise ValueError(f"{what} {cid} 相对登记方案缺证，拒绝判定：" + "；".join(problems[:6]))
    need = registry_requirements(cell_id)
    capitals = tuple(capital for capital in GATE_CAPITALS if capital in need["capitals"])
    if 2000 not in capitals:
        raise ValueError(f"{cell_id} 的登记资金档 {list(need['capitals'])} 不含判定的 $2k")
    checks: list[dict[str, Any]] = []
    caps, base_caps = candidate["constrained"], base["constrained"]
    for capital in capitals:
        cand_b, base_b = caps[str(capital)]["groups"], base_caps[str(capital)]["groups"]
        for tag, name in T2_TIERS:
            c, b = _med_cap(cand_b, tag), _med_cap(base_b, tag)
            checks.append({"name": f"{capital} U {name} 严格优于基准", "ok": c > b + 1e-12, "value": c, "reference": b, "delta": c - b})
    cand_2k, base_2k = caps["2000"]["groups"], base_caps["2000"]["groups"]
    d2 = _med_cap(cand_2k, "0.0800%") - _med_cap(base_2k, "0.0800%")
    # 返工单 R2-1：max_drawdown 为负数，cand − base 为正 = 回撤更浅 = 改善（旧版写成 base − cand，改善 / 恶化判反）；删去未登记的 c > 1.0
    mdd_imp = _med_cap(cand_2k, "0.0800%", "max_drawdown") - _med_cap(base_2k, "0.0800%", "max_drawdown")
    ok_delta = d2 >= 0.05 or (mdd_imp >= 0.01 and d2 >= 0.0)
    checks.append({"name": "2k 0.08% ΔSharpe ≥ +0.05 或 MDD 改善 ≥ 1.0% 且夏普不降", "ok": bool(ok_delta), "value": d2, "mdd_improvement": mdd_imp,
                   "threshold": {"delta_sharpe": 0.05, "mdd_improvement": 0.01}})
    cont = _t2_facts(candidate, cell_id)
    checks.append({"name": f"连续 6 时点中位 ≥ {SIX_PHASE_MEDIAN_MIN}", "ok": cont["phases_median"] is not None and cont["phases_median"] >= SIX_PHASE_MEDIAN_MIN, "value": cont["phases_median"], "threshold": SIX_PHASE_MEDIAN_MIN, "phases_by_hour": cont["phases_by_hour"]})
    checks.append({"name": f"连续 6 时点最差 ≥ {SIX_PHASE_WORST_MIN}", "ok": cont["phases_min"] is not None and cont["phases_min"] >= SIX_PHASE_WORST_MIN, "value": cont["phases_min"], "threshold": SIX_PHASE_WORST_MIN})
    if 1000 in capitals:  # 只有登记里含 $1k 的格才有这一项（登记方案里只跑 $2k 的 p33_ai_short80_regd 不含）
        rej_c = _rejected_share(caps["1000"]["groups"], "0.0800%", f"{cell_id} 1000 U")
        rej_b = _rejected_share(base_caps["1000"]["groups"], "0.0800%", f"{base_id} 1000 U")
        checks.append({"name": "1k 被拒名义占比 < 3.0% 且低于基准", "ok": rej_c < JOINT_THRESHOLDS["rejected_share"] and rej_c < rej_b, "value": rej_c, "reference": rej_b, "threshold": JOINT_THRESHOLDS["rejected_share"]})
    # 返工单 R2-3：剔除 Δ_year 最大的同一年份；连续与 $2,000 U 两口径都披露、都要求 ≥ 0
    loyo_cont = loyo_after_drop_best(_daily_of(candidate), _daily_of(base))
    cand_2k_daily, base_2k_daily = _daily_of_cap(candidate, 2000), _daily_of_cap(base, 2000)
    if cand_2k_daily is None or base_2k_daily is None:
        raise ValueError(f"{cell_id} / {base_id} 的 2k U 受限格没有基准档日收益，LOYO 无法计算")
    loyo_2k = loyo_after_drop_best(cand_2k_daily, base_2k_daily)
    ok_loyo = loyo_cont["loyo_delta"] >= 0.0 and loyo_2k["loyo_delta"] >= 0.0
    checks.append({"name": "剔除 Δ_year 最大单年后的 LOYO ΔSharpe ≥ 0.0（连续与 2k U）", "ok": bool(ok_loyo), "continuous": {"dropped_year": loyo_cont["dropped_year"], "loyo_delta": loyo_cont["loyo_delta"], "max_delta_year": loyo_cont["max_delta_year"]},
                   "cap_2000": {"dropped_year": loyo_2k["dropped_year"], "loyo_delta": loyo_2k["loyo_delta"], "max_delta_year": loyo_2k["max_delta_year"]}})
    expected_checks = len(capitals) * len(T2_TAGS) + 4 + (1 if 1000 in capitals else 0)
    if len(checks) != expected_checks:
        raise AssertionError(f"{cell_id} 的检查项 {len(checks)} ≠ 登记方案推出的 {expected_checks}")
    return {"checks": checks, "n_checks": len(checks), "expected_checks": expected_checks, "registered_capitals": list(need["capitals"]), "gate_capitals": list(capitals),
            "n_passed": sum(bool(c["ok"]) for c in checks), "passed": all(bool(c["ok"]) for c in checks),
            "six_phase": {"median": cont["phases_median"], "min": cont["phases_min"], "by_hour": cont["phases_by_hour"]},
            "loyo": {"continuous": loyo_cont, "cap_2000": loyo_2k}, "mdd_improvement": mdd_imp, "delta_2k": d2}


def _conservative(block: Mapping[str, Any]) -> Mapping[str, Any] | None:
    audit = block.get("filter_audit")
    corrected = (audit or {}).get("conservative_equity") if isinstance(audit, Mapping) else None
    return corrected if isinstance(corrected, Mapping) else None


def _conservative_med(rec: Mapping[str, Any], tier: str, key: str) -> dict[str, Any]:
    """累计修正后的保守指标（跨组中位）。二次返工 V2-P1-4：任一组资不抵债（``insolvent`` 为真 / ``conservative`` 读数为空）即如实记
    ``any_insolvent`` 与破产组名单，``median`` 只描述幸存组——胜负判定（:func:`_joint_gate`）在 ``any_insolvent`` 时不得靠幸存组的夏普判胜。"""
    values: list[float] = []
    insolvent_groups: list[str] = []
    missing: list[str] = []
    for g in GROUPS:
        corrected = _conservative(_tier_block(rec, tier, g))
        if corrected is None:
            missing.append(g)
            continue
        if corrected.get("insolvent") is True:
            insolvent_groups.append(g)
            continue
        part = corrected.get("conservative")
        value = part.get(key) if isinstance(part, Mapping) else None
        if value is None or not math.isfinite(float(value)):
            missing.append(g)
        else:
            values.append(float(value))
    return {"median": float(np.median(values)) if values else None, "any_insolvent": bool(insolvent_groups), "insolvent_groups": insolvent_groups,
            "missing_groups": missing, "n_groups": len(values)}


def _ai_rejected_share(rec: Mapping[str, Any], tier: str) -> float | None:
    values = []
    for g in GROUPS:
        stats = _tier_block(rec, tier, g).get("ai_execution") or {}
        requested = float(stats.get("requested_notional") or 0.0)
        values.append(float(stats["rejected_notional"]) / requested if requested > 0.0 else None)
    return _median(values)


def _win_cell(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """累计修正保守夏普的逐格胜负（二次返工 V2-P1-4）：任一方任一组资不抵债 → ``adjudicable`` 为假、``win`` 为假（不靠仅剩幸存组的夏普判胜）；
    ``q3`` / ``perp`` 只在中位读数存在时给出数值。"""
    adjudicable = not a["any_insolvent"] and not b["any_insolvent"] and a["median"] is not None and b["median"] is not None and not a["missing_groups"] and not b["missing_groups"]
    return {"q3": a["median"], "perp": b["median"], "win": bool(adjudicable and b["median"] > a["median"]), "adjudicable": bool(adjudicable),
            "any_insolvent": bool(a["any_insolvent"] or b["any_insolvent"]), "insolvent_groups": {"q3": a["insolvent_groups"], "perp": b["insolvent_groups"]}}


def _joint_gate(matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K_SMALLCAP_JOINT33（docs/PHASE33_REGISTER.md 0.5；返工单 R2-4）：Q_v3_perp 对 Q_v3 的五项标准逐项 PASS / FAIL，另给累计修正
    ``conservative_equity`` 的逐格胜负。读数全部是 ``binance_usdm`` 档、跨集成组中位。"""
    rows = matrix["runs"]
    thresholds = dict(JOINT_THRESHOLDS)

    def pair(window: str, capital: int) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        return rows[run_id_of(window, "q3", capital)], rows[run_id_of(window, "perp", capital)]

    # 标准 1：$1k / $2k × 0.02% VIP0 触价 Maker / 0.08% Taker × 双窗净夏普不逊于 Q_v3；且至少 $1k 净夏普高 ≥ +0.05 或保守过滤后胜出
    pair_tiers: tuple[tuple[str, str], ...] = (("0.0800%", "0.08% Taker"), ("vip0", "0.02% VIP0 Maker"))
    items_1: list[dict[str, Any]] = []
    conservative_wins: list[dict[str, Any]] = []
    for window in WINDOWS:
        q3_1k, perp_1k = pair(window, 1000)
        for tier, name in pair_tiers:
            a, b = _conservative_med(q3_1k, tier, "sharpe"), _conservative_med(perp_1k, tier, "sharpe")
            conservative_wins.append({**_win_cell(a, b), "window": window, "tier": name})
        for capital in (1000, 2000):
            q3, perp = pair(window, capital)
            for tier, name in pair_tiers:
                sa, sb = _median([_metric(_tier_block(q3, tier, g), "sharpe") for g in GROUPS]), _median([_metric(_tier_block(perp, tier, g), "sharpe") for g in GROUPS])
                items_1.append({"kind": "pair", "name": f"{window} {capital}U {name} Q_v3_perp ≥ Q_v3", "ok": sb is not None and sa is not None and sb >= sa - 1e-12, "value": sb, "reference": sa,
                                "delta": None if sb is None or sa is None else sb - sa, "window": window, "capital": capital, "tier": name})
    ok_pairs = all(item["ok"] for item in items_1)
    edges = [item["delta"] for item in items_1 if item["capital"] == 1000 and item["delta"] is not None]
    edge_ok = bool(edges) and max(edges) >= thresholds["perp_edge"]
    cons_ok = all(item["win"] for item in conservative_wins)
    items_1.append({"kind": "edge", "name": "至少 $1k 净夏普高 ≥ +0.05", "ok": edge_ok, "value": max(edges) if edges else None, "threshold": thresholds["perp_edge"]})
    items_1.append({"kind": "wins", "name": "或保守过滤后 $1k 胜出（累计修正保守夏普四格全胜）", "ok": cons_ok, "value": sum(item["win"] for item in conservative_wins), "reference": len(conservative_wins), "cells": conservative_wins})
    ok_1 = ok_pairs and (edge_ok or cons_ok)

    # 标准 2：最低保证金率中位 ≥ 40%（且比含现货 Q_v3 更宽裕）、降杠杆次数 ≤ 3
    items_2: list[dict[str, Any]] = []
    for window in WINDOWS:
        for capital in (1000, 2000):
            q3, perp = pair(window, capital)
            for tier, name in pair_tiers:
                margin = _median([_metric(_tier_block(perp, tier, g), "min_margin_ratio") for g in GROUPS])
                deleverage = _median([_deleverage(_tier_block(perp, tier, g)) for g in GROUPS])
                margin_q3 = _median([_metric(_tier_block(q3, tier, g), "min_margin_ratio") for g in GROUPS])
                ok = margin is not None and deleverage is not None and margin_q3 is not None and margin >= thresholds["margin_ratio"] and deleverage <= thresholds["deleverage_max"] and margin > margin_q3
                items_2.append({"kind": "margin", "name": f"{window} {capital}U {name} 最低保证金率中位 ≥ 40% 且降杠杆 ≤ 3", "ok": bool(ok), "min_margin_ratio": margin, "deleverage_n_triggers": deleverage,
                                "q3_min_margin_ratio": margin_q3, "threshold": {"margin_ratio": thresholds["margin_ratio"], "deleverage_max": thresholds["deleverage_max"]}})

    # 标准 3：近期 MDD ≥ -0.125 且 5Y MDD ≥ -0.135
    items_3: list[dict[str, Any]] = []
    for window in WINDOWS:
        floor = thresholds["mdd_recent"] if window == "recent" else thresholds["mdd_5y"]
        for capital in (1000, 2000):
            _, perp = pair(window, capital)
            for tier, name in pair_tiers:
                mdd = _median([_metric(_tier_block(perp, tier, g), "max_drawdown") for g in GROUPS])
                items_3.append({"kind": "floor", "name": f"{window} {capital}U {name} MDD ≥ {floor:.3f}", "ok": mdd is not None and mdd >= floor, "value": mdd, "threshold": floor})

    # 标准 4：AI 腿 $1k 被拒名义占比 < 3.0%，BTC/ETH 步长拒单得到明确量化
    items_4: list[dict[str, Any]] = []
    for window in WINDOWS:
        q3, perp = pair(window, 1000)
        rejected = _ai_rejected_share(perp, "0.0800%")
        rejected_q3 = _ai_rejected_share(q3, "0.0800%")
        focus: dict[str, Any] = {}
        quantified = True
        for symbol in ("BTC", "ETH"):
            per_symbol = [((_tier_block(perp, "0.0800%", g).get("filter_audit") or {}).get("ai") or {}).get(symbol) for g in GROUPS]
            if any(part is None for part in per_symbol):
                quantified = False
                continue
            focus[symbol] = {"n_orders": _median([p.get("n_orders") for p in per_symbol]), "n_rejected_min_notional": _median([p.get("n_rejected_min_notional") for p in per_symbol]),
                             "n_step_rounded": _median([p.get("n_step_rounded") for p in per_symbol]), "step_dev_median": _median([p.get("step_dev_median") for p in per_symbol]),
                             "step_dev_p95": _median([p.get("step_dev_p95") for p in per_symbol]), "residual_hours": _median([p.get("residual_hours") for p in per_symbol])}
        items_4.append({"kind": "reject", "name": f"{window} 1000U AI 腿被拒名义占比 < 3.0% 且 BTC/ETH 步长拒单已量化", "ok": rejected is not None and rejected_q3 is not None and rejected < thresholds["rejected_share"] and quantified,
                        "value": rejected, "reference": rejected_q3, "threshold": thresholds["rejected_share"], "btc_eth_quantified": quantified, "focus": focus})

    # 标准 5：剔除 Δ_year 最大单年后的 LOYO 净夏普在两窗均保持稳健（候选与基准剔同一年；ΔSharpe ≥ 0）
    items_5: list[dict[str, Any]] = []
    for window in WINDOWS:
        for capital in (1000, 2000):
            q3, perp = pair(window, capital)
            for tier, name in pair_tiers:
                loyo = loyo_after_drop_best(_matrix_daily(perp, tier), _matrix_daily(q3, tier))
                items_5.append({"kind": "loyo", "name": f"{window} {capital}U {name} 剔除 Δ_year 最大单年后 LOYO ΔSharpe ≥ 0", "ok": loyo["loyo_delta"] >= 0.0, "loyo_delta": loyo["loyo_delta"],
                                "dropped_year": loyo["dropped_year"], "max_delta_year": loyo["max_delta_year"], "delta_year": loyo["delta_year"]})

    criteria = [
        {"id": 1, "name": "双窗 $1k / $2k × 0.08% Taker / 0.02% VIP0 Maker 净夏普不逊于 Q_v3，且 $1k 高 ≥ +0.05 或保守过滤后胜出", "ok": ok_1, "items": items_1},
        {"id": 2, "name": "最低保证金率中位 ≥ 40%（比 Q_v3 宽裕）、降杠杆次数 ≤ 3", "ok": all(item["ok"] for item in items_2), "items": items_2},
        {"id": 3, "name": "近期 MDD ≥ -0.125 且 5Y MDD ≥ -0.135", "ok": all(item["ok"] for item in items_3), "items": items_3},
        {"id": 4, "name": "AI 腿 $1k 被拒名义占比 < 3.0%，BTC/ETH 步长拒单已明确量化", "ok": all(item["ok"] for item in items_4), "items": items_4},
        {"id": 5, "name": "剔除 Δ_year 最大单年后的 LOYO 净夏普在两窗均保持稳健", "ok": all(item["ok"] for item in items_5), "items": items_5},
    ]
    # 累计修正 conservative_equity 的逐格胜负（8 个格 × 三档费率 = 24 格；每格 Q_v3 与 Q_v3_perp 各一场）
    conservative: list[dict[str, Any]] = []
    for window, capital, profile in MATRIX_CELLS:
        q3, perp = rows[run_id_of(window, "q3", capital, profile)], rows[run_id_of(window, "perp", capital, profile)]
        for tier, name in TIERS:
            a = {"sharpe": _conservative_med(q3, tier, "sharpe"), "ann_return": _conservative_med(q3, tier, "ann_return")}
            b = {"sharpe": _conservative_med(perp, tier, "sharpe"), "ann_return": _conservative_med(perp, tier, "ann_return")}
            conservative.append({**_win_cell(a["sharpe"], b["sharpe"]), "window": window, "capital": capital, "profile": profile, "tier": name, "q3": a, "perp": b})
    wins = sum(1 for item in conservative if item["win"])
    not_adjudicable = sum(1 for item in conservative if not item["adjudicable"])
    return {"criteria": criteria, "n_passed": sum(1 for c in criteria if c["ok"]), "passed": all(c["ok"] for c in criteria), "thresholds": thresholds,
            "conservative": {"cells": conservative, "wins": wins, "losses": sum(1 for item in conservative if item["adjudicable"] and not item["win"]),
                             "not_adjudicable": not_adjudicable, "any_insolvent": any(item["any_insolvent"] for item in conservative), "n": len(conservative)}}


def sub_pool_rank_ic(world: Any, worlds: Any, run: str, *, k: int = EX_TOP_K, groups: Sequence[str] = GROUPS) -> dict[str, Any]:
    """只读：把 ``run`` 的组级样本外预测限制在 ``exclude_top_adv_k = k`` 实际交易的子池（月初因果 30d ADV 名次 > k，即 Rank k+1–20）上重算
    RankIC（流水线同一口径 ``ai._diagnostics``）；另给被剔除的前 k 名子池的 RankIC 作对照。"""
    from ..indep_ai import pipeline as ai

    table, pools = world.table, world.universe.pools
    stamps = np.datetime64(table.start.replace(tzinfo=None), "ms") + np.asarray(table.hour_idx, dtype=np.int64).astype("timedelta64[h]")
    months = np.datetime_as_string(stamps.astype("datetime64[M]"), unit="M")  # 每个样本行所在月（'YYYY-MM'）
    keys = sorted(pools)
    key_months = np.array([f"{key.year:04d}-{key.month:02d}" for key in keys])
    order = {f"{key.year:04d}-{key.month:02d}": {name: i for i, name in enumerate(pools[key])} for key in keys}
    out: dict[str, Any] = {"k": k, "run": run, "groups": {}, "rule": f"子池 = 月初币池（因果 30d ADV 升序）去掉前 {k} 名后的 Rank {k + 1}–20 成员行"}
    for group in groups:
        member = worlds.members_for(run, alt=False, world=world)[group]
        rows = np.asarray(member["rows"], dtype=np.int64)
        pred = np.asarray(member["pred"], dtype=np.float64)
        folds = np.asarray(member["fold_ids"])
        month_of = months[rows]
        pool_month = key_months[np.searchsorted(key_months, month_of)]
        if not np.array_equal(pool_month, month_of):
            raise ValueError(f"{run} 组 {group}：有样本行所在的月份没有币池")
        rank = np.array([order[m].get(table.symbols[j], -1) for m, j in zip(month_of.tolist(), table.symbol_idx[rows].tolist(), strict=True)], dtype=np.int64)
        if (rank < 0).any():
            raise ValueError(f"{run} 组 {group}：有样本行不在当月币池里")
        keep = rank >= k

        def ic(mask: np.ndarray, *, rows=rows, pred=pred, folds=folds) -> float | None:
            value = ai._diagnostics(table, rows[mask], pred[mask], folds[mask])["global"]["rank_ic"]["mean_rank_ic"]
            return None if value is None or not np.isfinite(value) else float(value)

        out["groups"][group] = {"sub_pool": ic(keep), "excluded_top": ic(~keep), "all": ic(np.ones(rows.size, dtype=bool)), "n_sub_pool": int(keep.sum()), "n_excluded": int((~keep).sum())}
    out["median"] = {key: _median([item[key] for item in out["groups"].values()]) for key in ("sub_pool", "excluded_top", "all")}
    return out


def orth_squeeze_diagnostics(root: Path, world: Any, worlds: Any) -> dict[str, Any]:
    """只读：``p_sq_orth``（K33-6 逐时点截面去波动率残差）对 ``p_sq`` 的样本外挤空诊断——全量 OOS 与 ``pred < 0`` 空头候选子集的 AUROC / Brier /
    Top-10% Lift（标签与训练同一口径 ``als.squeeze_labels``），加最差 1% 空头持仓段损益与门控因子的尺度分解（说明 ``mean_factor_short_pred``
    为什么只有 1% 量级的收缩）。不覆写任何已落盘的格。"""
    from ..indep_ai import models_asym_ls as als
    from ..indep_ai.dataset import TABLE_FEATURES

    run = ce.P33_ASYM_RUN
    dense, table = world.dense, world.table
    residual = getattr(table, "y_residual", None)
    if residual is None:
        raise ValueError(f"{run}：样本表没有 y_residual（挤空诊断必须读训练侧未截尾残差标签）")
    residual = np.asarray(residual, dtype=np.float64)
    out: dict[str, Any] = {"run": run, "groups": {}, "label_unit": "table.y_residual"}
    for group in GROUPS:
        member = worlds.members_for(run, alt=False, world=world)[group]
        rows = np.asarray(member["rows"], dtype=np.int64)
        folds = np.asarray(member["fold_ids"])
        pred = np.asarray(member["pred"], dtype=np.float64)
        p_sq = np.asarray(worlds.squeeze_probs(run, alt=False, world=world)[group]["p_sq"], dtype=np.float64)
        hours, syms = table.hour_idx[rows], table.symbol_idx[rows]
        vol = np.asarray(table.tab[rows][:, TABLE_FEATURES.index("vol_168h")], dtype=np.float64)
        p_orth = ce.p33_orth_residual(p_sq, vol, hours)
        labels = als.squeeze_labels(residual[rows], als.forward_mup_24h(dense, syms, hours))
        short = pred < 0.0

        def metrics(prob: np.ndarray, mask: np.ndarray, *, labels=labels) -> dict[str, Any] | None:
            ok = mask & np.isfinite(labels) & np.isfinite(prob)
            y, q = labels[ok], prob[ok]
            if y.size == 0 or len(np.unique(y)) < 2:
                return None
            top = q >= np.quantile(q, 0.90)
            return {"auroc": float(als.auroc(q, y)), "brier": float(als.brier(q, y)), "n": int(y.size), "n_pos": int(y.sum()), "base_rate": float(y.mean()),
                    "top10_hit_rate": float(y[top].mean()) if top.any() else None, "top10_lift": (float(y[top].mean()) / float(y.mean())) if top.any() and y.mean() > 0 else None}

        thresholds = ce.p33_orth_thresholds(p_orth, folds)
        factors = ce.p33_orth_factors(p_orth, folds, thresholds)
        gated = factors < 1.0
        excess = np.array([p_orth[i] - thresholds[int(folds[i])] for i in np.flatnonzero(gated)], dtype=np.float64)
        unit = np.array([(p_orth[i] - thresholds[int(folds[i])]) / max(1.0 - thresholds[int(folds[i])], 1e-6) for i in np.flatnonzero(gated)], dtype=np.float64)
        valid = np.isfinite(p_sq) & np.isfinite(p_orth)
        out["groups"][group] = {
            "p_sq": {"all": metrics(p_sq, np.ones(rows.size, dtype=bool)), "short_candidate": metrics(p_sq, short)},
            "p_sq_orth": {"all": metrics(p_orth, np.ones(rows.size, dtype=bool)), "short_candidate": metrics(p_orth, short)},
            "n_short_pred": int(short.sum()), "share_p_orth_nan": float(np.isnan(p_orth).mean()),
            "spearman_p_sq_p_orth": float(_spearman(p_sq[valid], p_orth[valid])),
            "scale": {
                "thresholds_median": _median([v for v in thresholds.values() if v is not None]), "n_rows_gated": int(gated.sum()), "share_rows_gated": float(gated.mean()),
                "mean_factor_all": float(factors.mean()), "mean_factor_short_pred": float(factors[short].mean()) if short.any() else None, "mean_factor_gated": float(factors[gated].mean()) if gated.any() else None,
                "excess_over_tau_mean": float(excess.mean()) if excess.size else None, "excess_over_tau_p95": float(np.quantile(excess, 0.95)) if excess.size else None,
                "unit_g_mean": float(unit.mean()) if unit.size else None, "unit_g_max": float(unit.max()) if unit.size else None, "unit_g_share_at_one": float((unit >= 1.0).mean()) if unit.size else None,
                "abs_p_orth_median_valid": float(np.nanmedian(np.abs(p_orth[valid]))) if valid.any() else None,
            },
        }
    first = next(iter(out["groups"].values()), None)
    out["totals"] = {"n": None if first is None else first["p_sq"]["all"]["n"], "n_pos": None if first is None else first["p_sq"]["all"]["n_pos"], "per_group_same_rows": True}
    out["median"] = {
        "auroc": {name: _median([item[name]["all"]["auroc"] for item in out["groups"].values() if item[name]["all"]]) for name in ("p_sq", "p_sq_orth")},
        "brier": {name: _median([item[name]["all"]["brier"] for item in out["groups"].values() if item[name]["all"]]) for name in ("p_sq", "p_sq_orth")},
        "top10_lift": {name: _median([item[name]["all"]["top10_lift"] for item in out["groups"].values() if item[name]["all"]]) for name in ("p_sq", "p_sq_orth")},
        "short_auroc": {name: _median([item[name]["short_candidate"]["auroc"] for item in out["groups"].values() if item[name]["short_candidate"]]) for name in ("p_sq", "p_sq_orth")},
        "short_brier": {name: _median([item[name]["short_candidate"]["brier"] for item in out["groups"].values() if item[name]["short_candidate"]]) for name in ("p_sq", "p_sq_orth")},
        "short_top10_lift": {name: _median([item[name]["short_candidate"]["top10_lift"] for item in out["groups"].values() if item[name]["short_candidate"]]) for name in ("p_sq", "p_sq_orth")},
        "mean_factor_short_pred": _median([item["scale"]["mean_factor_short_pred"] for item in out["groups"].values()]),
        "mean_factor_gated": _median([item["scale"]["mean_factor_gated"] for item in out["groups"].values()]),
        "excess_over_tau_mean": _median([item["scale"]["excess_over_tau_mean"] for item in out["groups"].values()]),
        "unit_g_mean": _median([item["scale"]["unit_g_mean"] for item in out["groups"].values()]),
        "thresholds_median": _median([item["scale"]["thresholds_median"] for item in out["groups"].values() if item["scale"]["thresholds_median"] is not None]),
        "abs_p_orth_median_valid": _median([item["scale"]["abs_p_orth_median_valid"] for item in out["groups"].values() if item["scale"]["abs_p_orth_median_valid"] is not None]),
    }
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float(np.dot(ra, rb) / math.sqrt(float(np.dot(ra, ra)) * float(np.dot(rb, rb))))


def worst_short_legs_of(root: Path, world: Any, cells: Mapping[str, Mapping[str, Any]], detail_dirs: Mapping[str, str]) -> dict[str, Any]:
    """各格空头持仓段的最差 1%（完整段净贡献，初始净值 bp）：阶段三十三格读 ``outputs/p33_p32_closure_cells``，阶段三十二的 M3 / CTRL 读各自明细目录。"""
    dense = world.dense
    out: dict[str, Any] = {}
    for code, summary in cells.items():
        equity = float(summary["rules"]["initial_equity"])
        legs = []
        for group in GROUPS:
            path = root / detail_dirs[code] / code / f"fills_{group}.csv"
            if not path.is_file():
                raise ValueError(f"{code} 组 {group} 的成交明细 {path.relative_to(root).as_posix()} 不在：空头持仓段体检缺证，拒绝静默少算一组")
            legs.extend(cp._legs_net(dense, ce.p32_read_detail(path)))
        out[code] = cp.worst_short_legs(legs, equity)
    return out


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def build_p33_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, strict: bool = True, extra_diagnostics: bool = True, world: Any = None,
) -> dict[str, Any]:
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = c23.boot_settings(boot)
    inputs: dict[str, str] = {}
    matrix_path = root / MATRIX_PATH
    if not matrix_path.is_file():
        raise ValueError(f"{MATRIX_PATH} 不在（缺证），拒绝生成报告")
    inputs[MATRIX_PATH] = _sha256(matrix_path)
    matrix = _load_json(matrix_path)
    _verify_matrix(matrix)
    t2a, t2b = load_track2(root)
    for folder, ids in ((ce.P33_T2A_DIR, T2A_CELLS), (ce.P33_T2B_DIR, T2B_CELLS)):
        for cid in ids:
            path = root / folder / cid / "summary.json"
            inputs[path.relative_to(root).as_posix()] = _sha256(path)
    continuous, cont_inputs = load_continuous(root)
    inputs.update(cont_inputs)
    trust = track2_trust(root)  # 二次返工 V2-P1-1：每个格的三件套 / 明细清单实际核验状态随报告落盘，措辞按实际状态来

    # 封存核验：Track 2 格 + 连续联合运行 + 矩阵（逐组逐档完整日历）
    seal = _seal_check({**t2a, **t2b, **continuous}, registry={cid: cid for cid in (*T2A_CELLS, *T2B_CELLS)})  # V2-P0-4：登记过的格另按登记方案核验资金档 / 费率档 / 组 / 时点
    for rid, rec in matrix["runs"].items():
        for tier, _ in TIERS:
            for group in GROUPS:
                block = _tier_block(rec, tier, group)
                seal["problems"].extend(cp.calendar_problems(_daily_dates(block), WINDOW_OF[str(rec["window"])], f"{rid} VIP0 组 {group}" if tier == "vip0" else f"{rid} 组 {group} 档 {tier}"))
    seal["sealed"] = not seal["problems"]
    if strict and not seal["sealed"]:
        raise ValueError(f"封存核验失败：{seal['problems'][:5]}")

    base = t2a[BASE_T2]
    gates = {cid: _gate_t2(t2a[cid], base, cell_id=cid) for cid in T2A_CELLS if cid != BASE_T2}
    gates["p33_ai_short80_regd"] = _gate_t2(t2b["p33_ai_short80_regd"], base, cell_id="p33_ai_short80_regd")
    base_six = _t2_facts(base, BASE_T2)
    tcn_facts = _t2_facts(t2b["p33_tcn_zscore"], "p33_tcn_zscore")
    tcn_bar = {"passed": tcn_facts["sharpe"] is not None and tcn_facts["sharpe"] >= 1.0, "sharpe": tcn_facts["sharpe"], "threshold": 1.00}
    candidates_passed = [cid for cid, g in gates.items() if g["passed"]]
    joint_gate = _joint_gate(matrix)
    joint_gate["track2_passed"] = candidates_passed

    # 自举：候选 vs 基准；正交门控 / 融合 vs 匹配对照与现役基准（返工单 R2-4：融合格的主配对是 p33_ai_base_sc）
    boot_out: dict[str, Any] = {}
    for cid in (*T2A_CELLS[1:], "p33_ai_short80_regd", "p33_tcn_zscore"):
        cell = t2a[cid] if cid in t2a else t2b[cid]
        boot_out[f"{cid} - p33_ai_base_sc"] = _paired(cell, base, settings)
    boot_out["p33_asym_sqgate_orth - p33_ai_base_sc"] = _paired(t2b["p33_asym_sqgate_orth"], base, settings)
    boot_out["p33_blend_asym_orth_regd - p33_ai_base_sc"] = _paired(t2b["p33_blend_asym_orth_regd"], base, settings)
    boot_out["p33_asym_sqgate_orth - p33_asym_orth_ctrl"] = _paired(t2b["p33_asym_sqgate_orth"], t2b["p33_asym_orth_ctrl"], settings)
    boot_out["p33_blend_asym_orth_regd - p33_asym_orth_ctrl"] = _paired(t2b["p33_blend_asym_orth_regd"], t2b["p33_asym_orth_ctrl"], settings)
    boot_out["p33_asym_orth_ctrl - p33_ai_base_sc"] = _paired(t2b["p33_asym_orth_ctrl"], base, settings)
    # 返工单 R2-4 附注：融合格对现役基准另给逐集成组的配对 Bootstrap（返工单引用的 +0.0840 [-0.3670, +0.5454] 就是 g2 这一组；主口径仍是跨组中位之差）
    blend_daily, base_daily = _daily_of(t2b["p33_blend_asym_orth_regd"]), _daily_of(base)
    boot_by_group = {
        g: ec.paired_block_bootstrap({g: blend_daily[g]}, {g: base_daily[g]}, block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])
        for g in GROUPS
    }
    for window in WINDOWS:
        q3, perp = continuous[CONTINUOUS_RUN_OF[(window, "q3")]], continuous[CONTINUOUS_RUN_OF[(window, "perp")]]
        boot_out[f"q3 - perp ({window}, 0.0800%)"] = ec.paired_block_bootstrap(_daily_of(q3), _daily_of(perp), block_days=settings["block_days"], n_boot=settings["n_boot"], seed=settings["seed"], confidence=settings["confidence"])

    # 逐年 / LOYO（剔除 Δ_year 最大年）
    yearly: dict[str, Any] = {}
    for cid in (*T2A_CELLS, *T2B_CELLS):
        cell = t2a.get(cid) or t2b[cid]
        lo = loyo_after_drop_best(_daily_of(cell), _daily_of(base))
        yearly[cid] = {"years": lo["cand_year_sharpe"], "loyo": lo["cand_loyo"], "loyo_min": lo["loyo_min"], "dropped_year": lo["dropped_year"], "loyo_delta": lo["loyo_delta"], "delta_year": lo["delta_year"]}
    yearly_delta = {cid: {"loyo_delta": yearly[cid]["loyo_delta"], "dropped_year": yearly[cid]["dropped_year"], "years_delta": yearly[cid]["delta_year"]} for cid in (*T2A_CELLS[1:], "p33_ai_short80_regd", "p33_tcn_zscore")}

    # 逐币过滤摘要（BTC / ETH / other / total 跨组中位；0.08% 档）
    per_symbol: dict[str, Any] = {}
    for rid, rec in matrix["runs"].items():
        legs: dict[str, list[Mapping[str, Any]]] = {}
        for g in GROUPS:
            audit = _tier_block(rec, "0.0800%", g)["filter_audit"]
            for leg, parts in audit["legs"].items():
                for sym in ("BTC", "ETH", "other", "total"):
                    if parts.get(sym) is not None:
                        legs.setdefault(f"{leg}.{sym}", []).append(parts[sym])
                    blocked = (parts.get("blocked_entries") or {}).get(sym)
                    if blocked is not None:
                        legs.setdefault(f"{leg}.{sym}.blocked", []).append(blocked)
            for sym in ("BTC", "ETH", "other", "total"):
                if audit["ai"].get(sym) is not None:
                    legs.setdefault(f"ai.{sym}", []).append(audit["ai"][sym])
        per_symbol[rid] = {key: {name: _median([x.get(name) for x in items]) for name in items[0]} for key, items in legs.items()}

    # 只读附加诊断：子池 RankIC 与 p_sq_orth（都要建样本世界；合成树 / 干跑可关）
    sub_pool: dict[str, Any] = {}
    orth: dict[str, Any] = {"cells": {cid: t2b[cid].get("orth") for cid in ("p33_asym_sqgate_orth", "p33_blend_asym_orth_regd")}, "squeeze": None, "worst_short": {}}
    if extra_diagnostics:
        if world is None:
            world = cp._p32_world(root)[1]
        worlds = ce.P32Worlds(root)
        ex_cells = [cid for cid in T2A_CELLS if int(t2a[cid]["rules"]["exclude_top_adv_k"]) > 0]
        if ex_cells:
            k = int(t2a[ex_cells[0]]["rules"]["exclude_top_adv_k"])
            sub_pool = sub_pool_rank_ic(world, worlds, t2a[ex_cells[0]]["prediction_run"], k=k)
            sub_pool["cells"] = ex_cells
        orth["squeeze"] = orth_squeeze_diagnostics(root, world, worlds)
        cells = {"p33_asym_sqgate_orth": t2b["p33_asym_sqgate_orth"], "p33_asym_orth_ctrl": t2b["p33_asym_orth_ctrl"]}
        orth["worst_short"] = worst_short_legs_of(root, world, cells, {c: ce.P33_T2B_DETAIL for c in cells})
        for code in ("p32_mlp_asym_sqgate", "p32_mlp_asym_unif_short"):  # 阶段三十二的 M3 / CTRL（同一 world，只读各自明细目录）
            legs = [leg for part in cp.fills_of(root, code).values() for leg in cp._legs_net(world.dense, part)]
            orth["worst_short"][code] = cp.worst_short_legs(legs, float(cp.load_summaries(root, [code])[code]["rules"]["initial_equity"]))
        # 二次返工 V2-P1-1：依赖明细的 worst_short 诊断逐格标注明细是否经过清单哈希核验（阶段三十二的明细目录没有清单 → 如实标未核验）
        orth["worst_short_detail_trust"] = {code: (trust[code]["details"] if code in trust else "阶段三十二明细目录无清单核验") for code in orth["worst_short"]}

    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"], "seal_problems": seal["problems"], "seal_right_boundaries": seal["right_boundaries"],
        "window": {"dev_end": DEV_END}, "boot": settings, "matrix_n_runs": len(matrix["runs"]), "inputs": inputs,
        "input_trust": {"cells": {cid: {key: value for key, value in item.items() if key != "cell_dir"} for cid, item in trust.items()},
                        "details_verified": sorted(cid for cid, item in trust.items() if item["details"] == cp.DETAIL_VERIFIED),
                        "legacy_manifest": sorted(cid for cid, item in trust.items() if item["details"] == cp.DETAIL_LEGACY), "backfill_method": BACKFILL_METHOD},
        "t2a": {cid: _t2_facts(s, cid) for cid, s in t2a.items()}, "t2b": {cid: _t2_facts(s, cid) for cid, s in t2b.items()},
        "registry": {cid: {key: list(value) if isinstance(value, tuple) else value for key, value in registry_requirements(cid).items()} for cid in (*T2A_CELLS, *T2B_CELLS)},
        "gates": gates, "base_six_phase": {"median": base_six["phases_median"], "min": base_six["phases_min"], "by_hour": base_six["phases_by_hour"],
                                           "registered": {"median": SIX_PHASE_MEDIAN_MIN, "min": SIX_PHASE_WORST_MIN}},
        "tcn_bar": tcn_bar, "joint_gate": joint_gate, "bootstrap": boot_out, "bootstrap_by_group": {"p33_blend_asym_orth_regd - p33_ai_base_sc": boot_by_group},
        "yearly": yearly, "yearly_delta": yearly_delta, "per_symbol": per_symbol, "sub_pool_rank_ic": sub_pool, "orth": orth,
        "matrix_table": _matrix_table(matrix), "continuous_table": _continuous_table(continuous),
        "continuous": {rid: {"sharpe_median": _group_median(s, "0.0800%"), "mdd_median": _group_median(s, "0.0800%", "max_drawdown"), "window": str((s.get("window") or {}).get("oos_start", ""))[:10] + " ~ " + str((s.get("window") or {}).get("oos_end", ""))[:10]}
                       for rid, s in continuous.items()},
    }
    data["answers"] = _answers(data)
    data = ec.jsonable(data)
    return {"markdown": render_p33(data), "data": data}


def _matrix_table(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    """K33-9 全维度表（受限格）：窗口 × 资金档（含 $1k u10）× 三档费率 → Q_v3 / Q_v3_perp 的原始与累计修正保守夏普、年化、回撤、保证金率、降杠杆、AI 拒单。"""
    rows = matrix["runs"]
    table: list[dict[str, Any]] = []
    for window, capital, profile in MATRIX_CELLS:
        q3, perp = rows[run_id_of(window, "q3", capital, profile)], rows[run_id_of(window, "perp", capital, profile)]
        for tier, name in TIERS:
            item: dict[str, Any] = {"window": window, "capital": capital, "profile": profile, "tier": name, "tier_key": tier}
            for side, rec in (("q3", q3), ("perp", perp)):
                item[side] = {key: _median([_metric(_tier_block(rec, tier, g), key) for g in GROUPS]) for key in ("sharpe", "ann_return", "max_drawdown", "total_return", "min_margin_ratio")}
                item[side]["deleverage_n_triggers"] = _median([_deleverage(_tier_block(rec, tier, g)) for g in GROUPS])
                item[side]["carry_pnl"] = _median([_tier_block(rec, tier, g).get("carry_pnl") for g in GROUPS])
                item[side]["ai_rejected_share"] = _ai_rejected_share(rec, tier)
                item[side]["residual_hours"] = _median([((_tier_block(rec, tier, g).get("filter_audit") or {}).get("ai", {}).get("total") or {}).get("residual_hours") for g in GROUPS])
                conservative = {key: _conservative_med(rec, tier, key) for key in ("sharpe", "ann_return", "max_drawdown", "total_return")}
                item[side]["conservative"] = {key: part["median"] for key, part in conservative.items()}
                item[side]["conservative_insolvent_groups"] = sorted({group for part in conservative.values() for group in part["insolvent_groups"]})
                item[side]["removed_share_of_total_pnl"] = _median([(_conservative(_tier_block(rec, tier, g)) or {}).get("removed_share_of_total_pnl") for g in GROUPS])
            item["delta"] = None if item["perp"]["sharpe"] is None or item["q3"]["sharpe"] is None else item["perp"]["sharpe"] - item["q3"]["sharpe"]
            table.append(item)
    return table


def _continuous_table(continuous: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """连续数量路径（无离散过滤器 → 保守修正 = 原始）：两窗 × 三档费率的 Q_v3 / Q_v3_perp 跨组中位。"""
    table: list[dict[str, Any]] = []
    for window in WINDOWS:
        q3, perp = continuous[CONTINUOUS_RUN_OF[(window, "q3")]], continuous[CONTINUOUS_RUN_OF[(window, "perp")]]
        for tier, name in TIERS:
            item: dict[str, Any] = {"window": window, "capital": None, "profile": "continuous", "tier": name, "tier_key": tier}
            for side, summary in (("q3", q3), ("perp", perp)):
                item[side] = {key: _median([_metric(_cont_block(summary, tier, g), key) for g in GROUPS]) for key in ("sharpe", "ann_return", "max_drawdown", "total_return", "min_margin_ratio")}
                item[side]["deleverage_n_triggers"] = _median([_deleverage(_cont_block(summary, tier, g)) for g in GROUPS])
                item[side]["conservative"] = {key: item[side][key] for key in ("sharpe", "ann_return", "max_drawdown", "total_return")}
                item[side]["removed_share_of_total_pnl"] = 0.0
                item[side]["ai_rejected_share"] = 0.0
                item[side]["residual_hours"] = None
            item["delta"] = item["perp"]["sharpe"] - item["q3"]["sharpe"]
            table.append(item)
    return table


# --------------------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------------------
def _n(v: Any, fmt: str = ".3f") -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(float(v), fmt)


def _pct(v: Any, digits: int = 2, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return (format(float(v) * 100, f"+.{digits}f") if sign else format(float(v) * 100, f".{digits}f")) + "%"


def _signed(v: Any, fmt: str = "+.3f") -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(float(v), fmt)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return []
    out = ["| " + " | ".join(str(h).replace("|", "\\|") for h in headers) + " |", "|" + "|".join([":---"] + ["---:"] * (len(headers) - 1)) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return out


def _ci(block: Mapping[str, Any]) -> str:
    if not block:
        return "—"
    return f"{block['point']:+.3f} [{block['ci_low']:+.3f}, {block['ci_high']:+.3f}]" + ("" if block["excludes_zero"] else " 跨零")


def _cell_label(capital: Any, profile: str) -> str:
    return "连续" if capital is None else f"${int(capital):,}" + ("" if profile == "binance_usdm" else f" {profile.replace('binance_usdm_', '')}")


def _answers(data: Mapping[str, Any]) -> list[str]:
    cells = {(item["window"], item["capital"], item["profile"], item["tier_key"]): item for item in data["matrix_table"]}
    cont = {(item["window"], item["tier_key"]): item for item in data["continuous_table"]}

    def cell(window: str, capital: int, profile: str, tier: str) -> Mapping[str, Any]:
        return cells[(window, capital, profile, tier)]

    def both(window: str, capital: int, profile: str, tier: str) -> tuple[float, float]:
        item = cell(window, capital, profile, tier)
        return item["q3"]["sharpe"], item["perp"]["sharpe"]

    a1 = (f"**Q1 纯永续 3 支柱（砍 Carry）**：5Y $1k 连续 {_n(cont[('5y', '0.0800%')]['q3']['sharpe'], '.3f')} → {_n(cont[('5y', '0.0800%')]['perp']['sharpe'], '.3f')}（Q_v3 → Q_v3_perp，ΔSharpe {_signed(cont[('5y', '0.0800%')]['delta'])}），"
          f"近期 {_n(cont[('recent', '0.0800%')]['q3']['sharpe'], '.3f')} → {_n(cont[('recent', '0.0800%')]['perp']['sharpe'], '.3f')}；5Y $1k `binance_usdm` 0.08% 档 {_n(both('5y', 1000, 'binance_usdm', '0.0800%')[0], '.3f')} → {_n(both('5y', 1000, 'binance_usdm', '0.0800%')[1], '.3f')}，"
          f"最低保证金率 {_pct(cell('5y', 1000, 'binance_usdm', '0.0800%')['q3']['min_margin_ratio'], 1)} → {_pct(cell('5y', 1000, 'binance_usdm', '0.0800%')['perp']['min_margin_ratio'], 1)}，降杠杆 {_n(cell('5y', 1000, 'binance_usdm', '0.0800%')['q3']['deleverage_n_triggers'], '.0f')} → {_n(cell('5y', 1000, 'binance_usdm', '0.0800%')['perp']['deleverage_n_triggers'], '.0f')} 次，"
          f"Carry 腿净利 {_n(cell('5y', 1000, 'binance_usdm', '0.0800%')['q3']['carry_pnl'], '.4f')} → {_n(cell('5y', 1000, 'binance_usdm', '0.0800%')['perp']['carry_pnl'], '.4f')}（U，账本计价货币、跨组中位；砍掉 Carry 少赚但保证金充裕度大幅提升、零降杠杆）。")
    c5 = cell("5y", 1000, "binance_usdm", "0.0800%")
    c5u = cell("5y", 1000, "binance_usdm_u10", "0.0800%")
    a2 = (f"**Q2 千 U 币安过滤器**：5Y $1k Q_v3 连续 {_n(cont[('5y', '0.0800%')]['q3']['sharpe'], '.3f')} → `binance_usdm` {_n(c5['q3']['sharpe'], '.3f')}（过滤损失 {_signed(c5['q3']['sharpe'] - cont[('5y', '0.0800%')]['q3']['sharpe'])}）；"
          f"Q_v3_perp 连续 {_n(cont[('5y', '0.0800%')]['perp']['sharpe'], '.3f')} → `binance_usdm` {_n(c5['perp']['sharpe'], '.3f')}、VIP0 Maker {_n(cell('5y', 1000, 'binance_usdm', 'vip0')['perp']['sharpe'], '.3f')}；"
          f"`binance_usdm_u10` 压力档 Q_v3 {_n(c5u['q3']['sharpe'], '.3f')} / Q_v3_perp {_n(c5u['perp']['sharpe'], '.3f')}。AI 腿被拒名义占比（$1k 0.08%）Q_v3 {_pct(c5['q3']['ai_rejected_share'])} / Q_v3_perp {_pct(c5['perp']['ai_rejected_share'])}，u10 档 {_pct(c5u['perp']['ai_rejected_share'])}；"
          f"CTA BTC 入场被 `minNotional` 拦下（`blocked_entries`）5Y $1k Q_v3 中位 {_n(data['per_symbol'].get('t1b_5y_q3_k1000_binance_usdm', {}).get('cta.BTC.blocked', {}).get('n'), '.0f')} 笔 / Q_v3_perp {_n(data['per_symbol'].get('t1b_5y_perp_k1000_binance_usdm', {}).get('cta.BTC.blocked', {}).get('n'), '.0f')} 笔；"
          f"逐币卡单见「逐币过滤」表（BTC $100 / ETH $20 门槛下各腿 `all_fills_below_min` 与 `blocked_entries` 分列、AI 腿统计来自 `DiscreteExecution.symbol_stats()`）。")
    passed = [cid for cid, g in data["gates"].items() if g["passed"]]
    boot = data["bootstrap"]
    orth = data["orth"]
    sq = (orth.get("squeeze") or {}).get("median") or {}
    scale = (orth.get("cells", {}).get("p33_asym_sqgate_orth") or {})
    mfs = _median([part.get("mean_factor_short_pred") for part in scale.values() if isinstance(part, Mapping)]) if scale else None
    a3 = (f"**Q3 Track 2 遗产**：`K_SC_AI33` 通过者 {passed or '无'}（`p33_ai_ex_top5` / `p33_ai_conc_neff4` / `p33_ai_ex_top5_conc` / `p33_ai_no_halfstep` / `p33_ai_short80_regd` 受检）；"
          f"`p33_tcn_zscore` 0.08% 净夏普 {_n(data['tcn_bar']['sharpe'], '.3f')}（门槛 1.00，{'过线' if data['tcn_bar']['passed'] else '不过线'}）；"
          f"`p33_asym_sqgate_orth` 对匹配对照 {_ci(boot.get('p33_asym_sqgate_orth - p33_asym_orth_ctrl', {}))}、对现役基准 {_ci(boot.get('p33_asym_sqgate_orth - p33_ai_base_sc', {}))}；"
          f"50/50 融合 `p33_blend_asym_orth_regd` 对现役基准 `p33_ai_base_sc`（跨组中位之差）{_ci(boot.get('p33_blend_asym_orth_regd - p33_ai_base_sc', {}))}，逐组 ΔSharpe "
          + " / ".join(f"{g} {_signed(item['point'])} [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}]" for g, item in (data.get("bootstrap_by_group") or {}).get("p33_blend_asym_orth_regd - p33_ai_base_sc", {}).items())
          + f"（对单腿对照只作附注 {_ci(boot.get('p33_blend_asym_orth_regd - p33_asym_orth_ctrl', {}))}）；"
          + (f"`p_sq_orth` 对 `p_sq` 的全量 OOS AUROC {_n(sq['auroc']['p_sq_orth'], '.3f')} 对 {_n(sq['auroc']['p_sq'], '.3f')}、空头候选子集 {_n(sq['short_auroc']['p_sq_orth'], '.3f')} 对 {_n(sq['short_auroc']['p_sq'], '.3f')}；" if sq else "")
          + f"`p33_asym_sqgate_orth` 的空头预测行平均门控因子 {_n(mfs, '.4f')}（只缩 {_pct(1.0 - mfs, 2) if mfs is not None else '—'}：残差尺度远小于 1、除以 `1 − τ_k` 后落在单位区间的比例极小——尺度说明见正交化一节）。")
    jg = data["joint_gate"]
    ok_ids = [c["id"] for c in jg["criteria"] if c["ok"]]
    cons = jg["conservative"]
    a4 = ("**Q4 千 U 实盘最优配置**：Track 2 无候选过 `K_SC_AI33` → 无 `Q_v3_perp_sc` 联合运行；"
          f"`K_SMALLCAP_JOINT33` 五项通过 {jg['n_passed']} / {len(jg['criteria'])}（通过项 {ok_ids or '无'}；逐项 PASS / FAIL 见门槛一节）；累计修正保守夏普 Q_v3_perp 对 Q_v3 {cons['wins']} 胜 / {cons['losses']} 负（{cons['n']} 格）。"
          + ("" if jg["passed"] else "千 U 档不立档 `Q_v3_sc`；") + "下一步建议：保留 `Q_v3` 机构口径不变；千 U 档是否以 `Q_v3_perp` 单独立档待研发团队裁定。")
    return [a1, a2, a3, a4]


def _trust_line(data: Mapping[str, Any]) -> str:
    """输入核验一行按读到的**实际**可信状态措辞（二次返工 V2-P1-1）：完成标记不含明细清单的历史格绝不能被写成「含明细」。"""
    cells = data["input_trust"]["cells"]
    verified = [cid for cid, item in cells.items() if item["details"] == cp.DETAIL_VERIFIED]
    legacy = [cid for cid, item in cells.items() if item["details"] == cp.DETAIL_LEGACY]
    backfilled = [cid for cid in verified if cells[cid]["detail_manifest_backfill"]]
    n_files = sum(int(item["n_details"]) for item in cells.values())
    text = f"Track 2 {len(cells)} 格全部通过完成标记 + 三件套 SHA-256"
    if len(verified) == len(cells):
        text += f"，明细清单 SHA-256 全部核验通过（{len(verified)} / {len(cells)} 格、{n_files} 个明细文件，文件集合 / 大小 / 哈希与标记严格一致）"
        if backfilled:
            whom = f"全部 {len(backfilled)} 个历史格" if len(backfilled) == len(cells) else f"{len(backfilled)} 个历史格（{', '.join(backfilled)}）"
            text += f"；其中{whom}的完成标记原不含明细清单，清单为二次返工补记：补记前逐格做{BACKFILL_METHOD}，全部一致才写入标记，自补记时刻起冻结后续变动"
    else:
        text += f"；明细清单核验通过 {len(verified)} / {len(cells)} 格；{len(legacy)} 个历史格（{', '.join(legacy)}）的完成标记不含明细清单——三件套通过 SHA-256，明细未核验"
    # 依赖明细的 worst_short 诊断读四格：Track 2 的格来自上面的清单核验；Phase 32 的明细目录没有清单，如实写「未经清单核验」
    trust = data["orth"].get("worst_short_detail_trust") or {}
    unverified = sorted(code for code, state in trust.items() if state != cp.DETAIL_VERIFIED)
    if legacy:
        text += "，依赖明细的 `worst_short` 诊断对这些格标注「未核验明细哈希」"
    if trust:
        text += (f"。依赖明细的 `worst_short` 诊断读的 {len(trust)} 格明细全部经清单核验" if not unverified
                 else f"。依赖明细的 `worst_short` 诊断：Track 2 的格读的是清单核验过的明细；Phase 32 的 {', '.join(unverified)} 明细目录没有清单（阶段三十二落盘器不登记明细哈希），按入库原件读取、未经清单核验")
    return text


def render_p33(data: Mapping[str, Any]) -> str:
    lines = ["# 阶段三十三 千 U 级纯永续实盘化与小资金专属增益 · 横向对比", "",
             f"- 生成时间 {data['created_at']}；Gate 1：{data['gate_1']}（{data['gate_1_note'] or '—'}）；封存核验 {'零越界（全部日收益序列与登记日历逐日相同）' if data['sealed'] else '未通过'}（右边界 ≤ {data['window']['dev_end']}）。",
             f"- 输入核验：{_trust_line(data)}；矩阵 {data['matrix_n_runs']} 场逐档完整日历；{len(data['inputs'])} 个输入文件的 SHA-256 见 `comparison.json` 的 `inputs`。", ""]
    lines += ["## 一页决策摘要（千 U 实盘 4 问）", ""]
    for line in data["answers"]:
        lines += [line, ""]
    lines += _section_k339(data)
    lines += _section_filters(data)
    lines += _section_track2(data)
    lines += _section_bootstrap(data)
    lines += _section_yearly(data)
    lines += _section_orth(data)
    lines += _section_joint(data)
    return "\n".join(lines)


def _section_k339(data: Mapping[str, Any]) -> list[str]:
    lines = ["## 双窗 × 连续 / 多资金 × 多费率：Q_v3 vs Q_v3_perp（K33-9 全维度；跨组中位）", "",
             "受限格的「保守」= 累计修正 `conservative_equity`（被拦规则腿成交按离场日累计扣除；AI 腿不修正）；连续数量路径没有离散过滤，保守 = 原始。", ""]
    rows = []
    for item in (*data["continuous_table"], *data["matrix_table"]):
        label = _cell_label(item["capital"], item["profile"])
        rows.append((item["window"], label, item["tier"], _n(item["q3"]["sharpe"], ".3f"), _n(item["perp"]["sharpe"], ".3f"), _signed(item["delta"]), _n(item["q3"]["ann_return"], ".2%"), _n(item["perp"]["ann_return"], ".2%"),
                     _n(item["q3"]["max_drawdown"], ".2%"), _n(item["perp"]["max_drawdown"], ".2%"), _n(item["q3"]["conservative"]["sharpe"], ".3f"), _n(item["perp"]["conservative"]["sharpe"], ".3f"), _n(item["perp"]["conservative"]["ann_return"], ".2%")))
    lines += [*_table(("窗口", "资金", "费率", "Q_v3 夏普", "Q_v3_perp 夏普", "Δ", "Q_v3 年化", "perp 年化", "Q_v3 MDD", "perp MDD", "保守 Q_v3 夏普", "保守 perp 夏普", "保守 perp 年化"), rows), ""]
    rows = []
    for item in (*data["continuous_table"], *[x for x in data["matrix_table"] if x["tier_key"] in ("0.0800%", "vip0")]):
        rows.append((item["window"], _cell_label(item["capital"], item["profile"]), item["tier"], _pct(item["perp"]["min_margin_ratio"], 1), _pct(item["q3"]["min_margin_ratio"], 1), _n(item["perp"]["deleverage_n_triggers"], ".0f"), _n(item["q3"]["deleverage_n_triggers"], ".0f"),
                     _pct(item["perp"]["ai_rejected_share"]), _pct(item["q3"]["ai_rejected_share"]), _n(item["perp"]["residual_hours"], ".0f"), _pct(item["perp"]["removed_share_of_total_pnl"])))
    lines += ["保证金 / 降杠杆 / AI 腿拒单（0.08% Taker 与 0.02% VIP0 Maker）：", "",
              *_table(("窗口", "资金", "费率", "perp 最低保证金率", "Q_v3 最低保证金率", "perp 降杠杆", "Q_v3 降杠杆", "perp AI 拒单占比", "Q_v3 AI 拒单占比", "perp AI 残仓小时", "perp 保守修正占比"), rows), ""]
    return lines


def _section_filters(data: Mapping[str, Any]) -> list[str]:
    lines = ["## 逐币交易所过滤器（0.08% 档跨组中位；规则腿 `all_fills_below_min` 与 `blocked_entries` 分列，AI 腿统计来自 `DiscreteExecution.symbol_stats()`）", ""]
    rows = []
    for rid in ("t1b_5y_q3_k1000_binance_usdm", "t1b_5y_perp_k1000_binance_usdm", "t1b_recent_q3_k1000_binance_usdm", "t1b_recent_perp_k1000_binance_usdm", "t1b_5y_q3_k1000_binance_usdm_u10", "t1b_5y_perp_k1000_binance_usdm_u10"):
        for key in ("ai.BTC", "ai.ETH", "ai.other", "cta.BTC", "cta.ETH", "cta.other", "oi.BTC", "oi.ETH", "carry.BTC", "carry.ETH"):
            item = data["per_symbol"].get(rid, {}).get(key)
            if not item:
                continue
            blocked = data["per_symbol"].get(rid, {}).get(f"{key}.blocked") or {}
            if key.startswith("ai."):
                rows.append((rid, key, _n(item.get("n_orders"), ".0f"), _n(item.get("n_filled"), ".0f"), _n(item.get("n_rejected_min_notional"), ".0f"), "—", _n(item.get("step_dev_median"), ".1f"), _n(item.get("step_dev_p95"), ".1f"), _n(item.get("residual_hours"), ".0f")))
            else:
                share = item.get("below_min_share")
                if share is None:
                    share = item.get("all_notional_below_min") / item["notional"] if item.get("notional") else None
                rows.append((rid, key, _n(item.get("n_fills"), ".0f"), _n(item.get("n_all_fills_below_min"), ".0f"), _n(blocked.get("n"), ".0f"), _pct(share), _n(item.get("n_step_rounded"), ".0f"), _n(item.get("step_dev_median"), ".1f"), _n(item.get("step_dev_p95"), ".1f")))
    lines += [*_table(("场", "腿.币", "成交笔 / 指令数", "全低于 minNotional 笔 / 成交笔", "入场被拦笔（规则腿）", "全低于门槛名义占比", "步长量化笔", "量化偏差中位 U", "P95 U"), rows), "",
              "AI 腿一行：指令数 / 成交笔 / `minNotional` 拒单 / 量化偏差中位 / P95 / 残仓小时（AI 腿的拒单在离散执行器里已经发生，不存在「入场被拦」）；规则腿一行：成交笔 / 全低于门槛笔（含减仓）/ 入场被拦（0 < 名义 < 门槛、从未成交）/ 量化偏差。", ""]
    return lines


def _section_track2(data: Mapping[str, Any]) -> list[str]:
    lines = ["## Track 2A / 2B 全表（0.08% 基准档；六时点中位 / 最差 = 先按时点跨组中位、再跨时点取中位 / 最小；RankIC 跨组中位；`K_SC_AI33` 过项）", ""]
    sub = data["sub_pool_rank_ic"]
    sub_cells = set(sub.get("cells") or [])
    rows = []
    for cid in (*T2A_CELLS, *T2B_CELLS):
        f = data["t2a"].get(cid) or data["t2b"][cid]
        gate = data["gates"].get(cid)
        sub_ic = _n(sub.get("median", {}).get("sub_pool"), ".4f") if cid in sub_cells else "—"
        rows.append((cid, _n(f["sharpe"], ".4f"), _n(f["mdd"], ".4f"), _n(f["phases_median"], ".4f"), _n(f["phases_min"], ".4f"), _n(f["rank_ic"], ".4f"), sub_ic, _pct(f["rejected_share"]),
                     f"{gate['n_passed']} / {len(gate['checks'])}" if gate else ("基准" if cid == BASE_T2 else "不判"), *((str(data["yearly"][cid]["dropped_year"]), _signed(data["yearly"][cid]["loyo_delta"])) if gate else ("—", "—")),
                     *((str(gate["loyo"]["cap_2000"]["dropped_year"]), _signed(gate["loyo"]["cap_2000"]["loyo_delta"])) if gate and gate["loyo"].get("cap_2000") else ("—", "—"))))
    lines += [*_table(("格", "0.08% 净夏普", "MDD", "六时点中位", "最差时点", "RankIC", "子池 RankIC（Rank 6–20）", "受限格被拒名义占比", "K_SC_AI33", "LOYO 剔年（连续）", "LOYO ΔSharpe（连续）", "LOYO 剔年（$2k）", "LOYO ΔSharpe（$2k）"), rows), ""]
    if sub:
        lines += [f"- `exclude_top_adv_k = {sub['k']}` 的格（{'、'.join('`' + c + '`' for c in sub.get('cells') or [])}）实际交易子池的样本外 RankIC（跨组中位）：子池 {_n(sub['median']['sub_pool'], '.4f')}、被剔除的前 {sub['k']} 名 {_n(sub['median']['excluded_top'], '.4f')}、全池 {_n(sub['median']['all'], '.4f')}（同一份预测，只换样本行）。", ""]
    lines += ["### `K_SC_AI33` 逐项", ""]
    rows = []
    for cid, gate in data["gates"].items():
        for i, check in enumerate(gate["checks"]):
            value = check.get("value")
            text = _signed(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"
            if "mdd_improvement" in check:
                text = f"ΔSharpe {_signed(check['value'])} / MDD 改善 {_signed(check['mdd_improvement'])}"
            elif "被拒名义占比" in check["name"] and isinstance(value, (int, float)):
                text = f"被拒 {_pct(value)}（基准 {_pct(check.get('reference'))}，门槛 < {_pct(check['threshold'])}）"
            elif isinstance(check.get("reference"), (int, float)) and isinstance(value, (int, float)):
                text = f"{_signed(value)} 对基准 {_signed(check['reference'])}（Δ {_signed(check['delta'])}）"
            elif "continuous" in check:
                text = f"连续 剔 {check['continuous']['dropped_year']} {_signed(check['continuous']['loyo_delta'])}；$2k 剔 {check['cap_2000']['dropped_year']} {_signed(check['cap_2000']['loyo_delta'])}" if check.get("cap_2000") else f"剔 {check['continuous']['dropped_year']} {_signed(check['continuous']['loyo_delta'])}"
            rows.append((cid if i == 0 else "", check["name"], text, "✓" if check["ok"] else "✗"))
    lines += [*_table(("格", "判据", "读数", "过"), rows), "",
              f"- 基准 `p33_ai_base_sc` 的六时点中位 / 最差 = {_n(data['base_six_phase']['median'], '.4f')} / {_n(data['base_six_phase']['min'], '.4f')}（登记常数 {_n(data['base_six_phase']['registered']['median'], '.3f')} / {_n(data['base_six_phase']['registered']['min'], '.3f')}）。", ""]
    lines += ["### `tcn_ca cs_zscore` 自检", "", f"- `p33_tcn_zscore` 0.08% 净夏普 {_n(data['tcn_bar']['sharpe'], '.4f')}（诊断门槛 1.00，{'过线' if data['tcn_bar']['passed'] else '不过线'}）。", ""]
    return lines


def _section_bootstrap(data: Mapping[str, Any]) -> list[str]:
    rows = [("`" + k + "`", f"{v['point']:+.4f}", f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]", "跨零" if not v["excludes_zero"] else ("改善" if v["point"] > 0 else "退步")) for k, v in data["bootstrap"].items()]
    lines = ["## 配对 Bootstrap（10 天循环区块 × 10,000 × 种子 20261215 × 90% CI）", "",
             "融合格 `p33_blend_asym_orth_regd` 的主配对是现役基准 `p33_ai_base_sc`（REGIME_D）；对单腿对照 `p33_asym_orth_ctrl` 只作附注。统计量 = 两侧各自跨集成组中位净夏普之差（仓库统一口径）。", "",
             *_table(("对照（左 − 右）", "点估计", "90% CI", "判定"), rows), ""]
    by_group = (data.get("bootstrap_by_group") or {}).get("p33_blend_asym_orth_regd - p33_ai_base_sc") or {}
    if by_group:
        lines += ["`p33_blend_asym_orth_regd − p33_ai_base_sc` 逐集成组（返工单引用的 +0.0840 [-0.3670, +0.5454] 是 g2 这一组；三组区间都跨零）：", "",
                  *_table(("集成组", "ΔSharpe", "90% CI", "判定"), [(g, f"{item['point']:+.4f}", f"[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}]", "跨零" if not item["excludes_zero"] else ("改善" if item["point"] > 0 else "退步")) for g, item in by_group.items()]), ""]
    return lines


def _section_yearly(data: Mapping[str, Any]) -> list[str]:
    rows = []
    for cid, item in data["yearly_delta"].items():
        yrs = item["years_delta"]
        rows.append((cid, *((_n(yrs.get(y), ".3f") if yrs.get(y) is not None else "—") for y in map(str, cp.YEARS)), str(item["dropped_year"]), _signed(item["loyo_delta"])))
    return ["## 逐年 ΔSharpe vs 基准（2021 ~ 2026）与 LOYO（剔除 Δ_year 最大的同一年份）", "",
            *_table(("候选 Δ vs 基准", *(str(y) for y in cp.YEARS), "剔除年（argmax Δ）", "LOYO ΔSharpe"), rows), ""]


def _section_orth(data: Mapping[str, Any]) -> list[str]:
    lines = ["## 正交化挤空门控（`p_sq_orth` 只读诊断；`p33_asym_sqgate_orth` / blend / ctrl）", ""]
    rows = []
    for cid in ("p33_asym_sqgate_orth", "p33_blend_asym_orth_regd", "p33_asym_orth_ctrl", "p33_ai_base_sc"):
        f = data["t2b"].get(cid) or data["t2a"][cid]
        gate = data["gates"].get(cid)
        rows.append((cid, _n(f["sharpe"], ".4f"), _n(f["mdd"], ".4f"), _n(f["phases_median"], ".3f"), _n(f["phases_min"], ".3f"), _n(f["rank_ic"], ".4f"), f"{gate['n_passed']} / {len(gate['checks'])}" if gate else ("基准" if cid == BASE_T2 else "不判")))
    lines += [*_table(("格", "0.08% 净夏普", "MDD", "六时点中位", "最差时点", "RankIC", "K_SC_AI33"), rows), ""]
    sq = (data["orth"].get("squeeze") or {})
    if sq:
        med = sq["median"]
        lines += ["`p_sq_orth`（逐时点截面去 `vol_168h` 残差）对 `p_sq`（跨组中位；标签 `e_sq` 与训练同一口径）：", ""]
        rows = [
            ("全量 OOS", _n(med["auroc"]["p_sq"], ".4f"), _n(med["auroc"]["p_sq_orth"], ".4f"), _n(med["brier"]["p_sq"], ".4f"), _n(med["brier"]["p_sq_orth"], ".4f"), _n(med["top10_lift"]["p_sq"], ".3f"), _n(med["top10_lift"]["p_sq_orth"], ".3f")),
            ("`pred < 0` 空头候选", _n(med["short_auroc"]["p_sq"], ".4f"), _n(med["short_auroc"]["p_sq_orth"], ".4f"), _n(med["short_brier"]["p_sq"], ".4f"), _n(med["short_brier"]["p_sq_orth"], ".4f"), _n(med["short_top10_lift"]["p_sq"], ".3f"), _n(med["short_top10_lift"]["p_sq_orth"], ".3f")),
        ]
        lines += [*_table(("子集", "AUROC p_sq", "AUROC p_sq_orth", "Brier p_sq", "Brier p_sq_orth", "Top-10% Lift p_sq", "Top-10% Lift p_sq_orth"), rows), ""]
        ws = data["orth"].get("worst_short") or {}
        trust = data["orth"].get("worst_short_detail_trust") or {}
        rows = [(code, _n(item.get("mean_loss"), "+.1f"), _n(item.get("n_legs"), ".0f"), _n(item.get("n_symbols"), ".0f"), _n(item.get("n_events"), ".0f"), _n(item.get("n_short"), ".0f"), _n(item.get("short_net_bp"), "+.1f"),
                 "清单核验通过" if trust.get(code) == cp.DETAIL_VERIFIED else ("无清单（阶段三十二），未核验" if code in trust else "—"))
                for code, item in ws.items() if item]
        lines += ["空头持仓段最差 1%（完整段净贡献，初始净值 bp；最后一列 = 这一格的明细文件是否经完成标记里的明细清单核验）：", "",
                  *_table(("格", "最差 1% 平均损益", "段数", "币种数", "独立事件数", "空头段总数", "空头段合计", "明细清单"), rows), ""]
        scale = sq.get("median") or {}
        lines += ["门控因子尺度（说明 `mean_factor_short_pred` 为什么只有 1% 量级）：", "",
                  f"- 因子 ``f = 1 − κ·clip((p_orth − τ_k) / (1 − τ_k), 0, 1)``，κ = 0.75，τ_k 为更早各折有效残差的 80% 分位（跨组中位 {_n(scale.get('thresholds_median'), '.4f')}）。残差 ``p_orth`` 的量级远小于 1（有效行 |p_orth| 中位 {_n(scale.get('abs_p_orth_median_valid'), '.4f')}），"
                  f"被门控行超出阈值的量 ``p_orth − τ_k`` 均值只有 {_n(scale.get('excess_over_tau_mean'), '.4f')}，除以 ``1 − τ_k`` 后落在单位区间的比例 ``g`` 均值 {_n(scale.get('unit_g_mean'), '.4f')}——于是被门控行的平均因子仍是 {_n(scale.get('mean_factor_gated'), '.4f')}，"
                  f"空头预测行平均因子（落盘登记值，跨组中位）{_n(scale.get('mean_factor_short_pred'), '.4f')}：只缩了 {_pct(1.0 - scale['mean_factor_short_pred'], 2) if scale.get('mean_factor_short_pred') is not None else '—'}。这是 `p33_asym_sqgate_orth` 与匹配对照几乎同账的原因；已落盘的格原样保留、不覆写。", ""]
    return lines


def _section_joint(data: Mapping[str, Any]) -> list[str]:
    lines = ["## `K_SMALLCAP_JOINT33`（Q_v3_perp 对 Q_v3 的千 U 实盘立档门槛，五项逐项 PASS / FAIL）", ""]
    jg = data["joint_gate"]
    for criterion in jg["criteria"]:
        lines += [f"### 标准 {criterion['id']} · {criterion['name']} → **{'PASS' if criterion['ok'] else 'FAIL'}**", ""]
        rows = []
        for item in criterion["items"]:
            kind = item["kind"]
            if kind == "pair":
                text = f"perp {_n(item['value'], '.3f')} 对 Q_v3 {_n(item['reference'], '.3f')}（Δ {_signed(item['delta'])}）"
            elif kind == "edge":
                text = f"$1k 四格最大 ΔSharpe {_signed(item['value'])}（门槛 ≥ {_n(item['threshold'], '.2f')}）"
            elif kind == "wins":
                text = f"累计修正保守夏普 $1k 四格 Q_v3_perp 胜 {_n(item['value'], '.0f')} / {_n(item['reference'], '.0f')}"
            elif kind == "margin":
                text = f"保证金率 {_pct(item['min_margin_ratio'], 1)}（Q_v3 {_pct(item['q3_min_margin_ratio'], 1)}）/ 降杠杆 {_n(item['deleverage_n_triggers'], '.0f')}（门槛 ≥ {_pct(item['threshold']['margin_ratio'], 0)}、≤ {_n(item['threshold']['deleverage_max'], '.0f')}）"
            elif kind == "floor":
                text = f"MDD {_n(item['value'], '.2%')}（门槛 ≥ {_n(item['threshold'], '.1%')}）"
            elif kind == "reject":
                text = f"AI 拒单 {_pct(item['value'])}（Q_v3 {_pct(item['reference'])}，门槛 < {_pct(item['threshold'], 1)}）；BTC/ETH 量化 {'有' if item['btc_eth_quantified'] else '缺'}"
            else:
                text = f"剔 {item['dropped_year']}（Δ_year {_signed(item['max_delta_year'])}）→ LOYO ΔSharpe {_signed(item['loyo_delta'])}"
            rows.append((item["name"], text, "✓" if item["ok"] else "✗"))
        lines += [*_table(("判据", "读数", "过"), rows), ""]
    cons = jg["conservative"]
    insolvent_note = f"；{cons['not_adjudicable']} 格因任一组修正后资不抵债不可判（不靠幸存组判胜）" if cons.get("not_adjudicable") else ""
    lines += [f"- 汇总：五项通过 {jg['n_passed']} / {len(jg['criteria'])} → `K_SMALLCAP_JOINT33` **{'通过' if jg['passed'] else '不通过'}**；Track 2 过 `K_SC_AI33` 候选：{jg['track2_passed'] or '无'}。", "",
              f"- 累计修正 `conservative_equity` 胜负（{cons['n']} 格 = 8 个格 × 三档费率，保守夏普 Q_v3_perp > Q_v3 记胜）：Q_v3_perp {cons['wins']} 胜 / {cons['losses']} 负{insolvent_note}。", ""]
    rows = [(item["window"], _cell_label(item["capital"], item["profile"]), item["tier"], _n(item["q3"]["sharpe"]["median"], ".3f"), _n(item["q3"]["ann_return"]["median"], ".2%"),
             _n(item["perp"]["sharpe"]["median"], ".3f"), _n(item["perp"]["ann_return"]["median"], ".2%"),
             "胜" if item["win"] else ("负" if item["adjudicable"] else "不可判（资不抵债）")) for item in cons["cells"]]
    lines += [*_table(("窗口", "资金", "费率", "保守 Q_v3 夏普", "保守 Q_v3 年化", "保守 perp 夏普", "保守 perp 年化", "胜负"), rows), ""]
    return lines
