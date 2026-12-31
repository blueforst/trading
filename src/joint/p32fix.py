"""阶段三十二修订 01（P32-FIX）重算模块：修复 5 项评估与归因缺陷，生成 ``comparison_p32fix.{md,json}``。

只读已落盘的 Phase 32 产物（不改写原 ``comparison.{md,json}``、不改任何交易账本 / 夏普 / 门禁）：
1. 挤空分类诊断改用 ``table.y_residual``（按唯一主键对齐，逐折断言 = 训练汇总 OOS 记录，229,433 / 14,662）；
2. 暴跌触发日敞口掩码逐小时（无 ``.any(axis=0)``），并报总敞口均值与 ``notional_cut = |w_before − w_after| × equity_dec``；
3. 持仓段左闭右开、空窗口全零 + 365 触发日逐日四桶 vs 当日权益增量对账；
4. Phase 32 M3 / CTRL 去均值前缩负分导致的翻号次数、日均空头敞口、尾部时段敞口、正常日空头敞口保留率与多头敞口变化；
5. 单位与日期口径统一。

阶段三十三返工单 R3 的重算：
- 修复 3 的逐日对账改用 ``equity[h+23] − equity[h−1]``（账本 ``equity[t]`` 是第 t 小时**末**净值，决策日 ``[h, h+24)`` 的权益增量是这两个数的差；
  ``h`` 是账本首小时时前值取 ``initial_equity``；旧版 ``equity[h+24] − equity[h]`` 错位一小时），并断言 365 触发日 × 3 组的最大绝对误差 ≤ 1e-10 USDT；
- 修复 4 的四项指标全部重做：预测级翻号（原始 ``y_hat`` 与缩放后 ``y_scaled`` 各自做截面去均值后比较符号与 ``±entry_thresh``）、客观尾部风险日
  （挤空发生率 Top 10% 交易日，另报 BTC 单日 |涨跌幅| Top 5%）、敞口严格除以逐小时权益并断言 ≤ ``max_gross_leverage`` + 容差、
  正常日空头盈利保留率（非尾部日空头持仓段净损益之比，敞口比另列）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import REPO_ROOT
from ..indep_ai import backtester as bt
from ..indep_ai import cells as ce
from . import compare_p32 as cp

OUT_FIX_DIR = "reports/joint/phase32_arch_breakthrough"
FIX_MD = "comparison_p32fix.md"
FIX_JSON = "comparison_p32fix.json"
OLD_JSON = "comparison.json"
RECONCILE_TOL_USDT = 1e-10  # 返工单 R3-1：365 触发日 × 3 组逐日对账的最大绝对误差上限（USDT）
EXPOSURE_TOL = 0.10  # 返工单 R3-2：事后总敞口（盯市名义 / 权益）对 max_gross_leverage 的容差——上限约束的是决策目标与成交，成交之后价格漂移会把盯市敞口推到限外
# （阶段二十二-FIX 勘误 01 已登记：连续数量格结算之后仍超限的小时）；本格三组实测超出 0.9% ~ 5.9%，与引擎自己登记的 max_mtm_leverage 逐位相同
TAIL_SQUEEZE_QUANTILE = 0.10  # 返工单 R3-2：尾部风险日 = 挤空发生率 Top 10% 交易日
TAIL_BTC_QUANTILE = 0.05  # 另报：BTC 单日 |涨跌幅| Top 5% 交易日


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.floating):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def build_p32fix(root: Path | str | None = None, *, world: Any = None, created_at: datetime | None = None) -> dict[str, Any]:
    """重算修订 01 的五项读数并生成 markdown / json（只读）。"""
    root = Path(REPO_ROOT if root is None else root)
    old_path = root / OUT_FIX_DIR / OLD_JSON
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.is_file() else {}
    data: dict[str, Any] = {"created_at": (created_at or datetime.now(UTC)).isoformat(), "stage": "阶段三十二 修订 01（P32-FIX）",
                             "old_report_untouched": old_path.is_file(), "fixes": {}}
    if world is None:
        params, world_obj = cp._p32_world(root)
    else:
        params, world_obj = (world if isinstance(world, tuple) else (None, world))
    dense = world_obj.dense
    equity = float(cp._load_json(cp.object_path(root, "REGIME_D"))["capital"])

    # ---- 修复 1：挤空分类诊断（y_residual）----
    squeeze = cp.squeeze_diagnostics(world_obj, ce.P32_ASYM_RUN, root)
    old_sq = ((old.get("asym") or {}).get("squeeze") or {})
    data["fixes"]["squeeze_y_residual"] = {"new": squeeze, "old_median_auroc": old_sq.get("median_auroc"), "old_median_brier": old_sq.get("median_brier"),
                                           "old_median_top10_lift": old_sq.get("median_top10_lift")}

    # ---- 修复 2/3：触发日掩码、notional_cut、持仓段边界、逐日对账 ----
    days = ce.p32_trigger_days(dense, world_obj.universe.pools, bt.causal_btc_168h_returns(dense, params.btc_symbol),
                               dense.hour_index(world_obj.oos_start), dense.hour_index(world_obj.oos_end), params.btc_symbol)
    cells = old.get("selloff", {}).get("cells", {})
    selloff_fix: dict[str, Any] = {"days": {k: days[k] for k in ("n_days", "n_trigger", "n_v", "n_non_v", "rule")}, "cells": {}}
    for code, ref in cp.SELLOFF_REFERENCE.items():
        if code not in cells:
            continue
        events = {g: ce.p32_read_detail(root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1b"] / code / f"selloff_events_{g}.csv") for g in cp.GROUPS}
        bill = ce.p32_selloff_bill(dense, days, events, cp.fills_of(root, code), cp.fills_of(root, ref), cp.ledger_of(root, code), cp.ledger_of(root, ref), equity)
        old_bill = cells[code]["bill"]
        diff = {}
        for g in cp.GROUPS:
            gnew, gold = bill["groups"][g], old_bill["groups"][g]
            diff[g] = {
                "gross_mean_cell_old": gold["exposure"]["gross_mean_cell"], "gross_mean_cell_new": gnew["exposure"]["gross_mean_cell"],
                "gross_mean_ref_old": gold["exposure"]["gross_mean_ref"], "gross_mean_ref_new": gnew["exposure"]["gross_mean_ref"],
                "relative_change_old": gold["exposure"]["relative_change"], "relative_change_new": gnew["exposure"]["relative_change"],
                "gross_leverage_mean_cell_new": gnew["exposure"].get("gross_leverage_mean_cell"), "gross_leverage_mean_ref_new": gnew["exposure"].get("gross_leverage_mean_ref"),
                "notional_cut_all_old": gold["all"]["notional_cut"], "notional_cut_all_new": gnew["all"]["notional_cut"],
                "delta_same_old": gold["all"]["delta_same"], "delta_same_new": gnew["all"]["delta_same"],
                "delta_next_old": gold["all"]["delta_next"], "delta_next_new": gnew["all"]["delta_next"],
                "delta_full_old": gold["all"]["delta_full"], "delta_full_new": gnew["all"]["delta_full"],
            }
        recon = _daily_reconcile(dense, days, cp.fills_of(root, "REGIME_D"), cp.ledger_of(root, "REGIME_D"), equity) if code == "p32_selloff_open50_regd" else None
        selloff_fix["cells"][code] = {"bill": bill, "diff": diff, "reconcile": recon}
    data["fixes"]["selloff"] = selloff_fix

    # ---- 修复 4：去均值前后空头隔离核验 ----
    data["fixes"]["short_isolation"] = _short_isolation(dense, root, world_obj, params=params)

    # ---- 修复 5：单位 / 标题口径 ----
    # 二次返工第三节 2：不能只印两句定义——对每一个 Track 1B 格 × 参照、逐组，在触发日上实际计算并并列「日收益率差直接相加」与
    # 「乘日初净值的初始净值贡献」两种单位（对象 = 格 − 参照；分组 = g1 / g2 / g3；单位 = bp = ×1e4）
    summaries = cp.load_summaries(root, sorted({code for pair in cp.SELLOFF_REFERENCE.items() for code in pair}))
    two_units: dict[str, Any] = {}
    for code, ref in cp.SELLOFF_REFERENCE.items():
        if code in summaries and ref in summaries:
            two_units[f"{code} − {ref}"] = trigger_day_two_units(
                cp.daily_of(summaries[code]), cp.daily_of(summaries[ref]), cp.ledger_of(root, code), cp.ledger_of(root, ref), days,
                initial_equity=float(summaries[code]["rules"]["initial_equity"]),
            )
    data["fixes"]["units"] = {
        "trigger_day_delta": "日收益率直接相加（bp = ×1e4），不带日初净值权重",
        "initial_nav_contribution": "乘日初净值的初始净值贡献（bp），另列",
        "trigger_days_label": "365 触发日（153 V 日 + 212 非 V 触发日；含 2021-03-01 / 03-02 两天）",
        "table_definition": ("对象 = 格 − 参照（格 / 参照各自的和另列）；分组 = g1 / g2 / g3；单位 = bp = ×1e4。直接相加 = Σ_触发日 r_d；"
                             "初始净值贡献 = Σ_触发日 E_{d−1}·r_d = Σ_触发日 (E_d − E_{d−1})，E 取账本每日最后小时的权益、首日前值取 initial_equity；"
                             "NAV 恒等式 = max |E_{d−1}·r_d − (E_d − E_{d−1})|（汇总 daily_returns 与账本权益的一致性，应 ≤ 1e-12）"),
        "trigger_day_table": two_units,
    }
    return {"markdown": render_p32fix(data), "data": _jsonable(data)}


def _daily_nav(ledger: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    """账本（逐小时 ``timestamp`` / ``equity``）→ 每个 UTC 自然日最后小时的权益：``([ISO 日期], E)``。"""
    if ledger.height == 0:
        return [], np.zeros(0, dtype=np.float64)
    dates = ledger["timestamp"].dt.date()
    is_last = (dates != dates.shift(-1)).fill_null(True).to_numpy()
    return [day.isoformat() for day in dates.filter(is_last).to_list()], np.asarray(ledger["equity"].to_numpy(), dtype=np.float64)[is_last]


def trigger_day_two_units(
    daily_cell: Mapping[str, tuple[Sequence[str], Any]], daily_ref: Mapping[str, tuple[Sequence[str], Any]],
    ledger_cell: Mapping[str, pl.DataFrame], ledger_ref: Mapping[str, pl.DataFrame], days: Mapping[str, Any], *, initial_equity: float,
) -> dict[str, Any]:
    """修订 5（二次返工第三节 2）：触发日上「日收益率差直接相加」与「乘日初净值的初始净值贡献」的逐组对照。

    * 直接相加：``Σ_触发日 r_d``（``r`` 取汇总登记的 ``daily_returns``，与 :func:`compare_p32._trigger_day_delta` 同一口径），单位 bp；
    * 初始净值贡献：``Σ_触发日 (E_d − E_{d−1})``（``E`` 取账本每日最后小时的权益，首日前值取 ``initial_equity``），单位 bp；
    * 两者各自给格 / 参照 / 差三列；另记触发日的日初净值范围与 NAV 恒等式最大绝对误差（``E_{d−1}·r_d`` 对 ``E_d − E_{d−1}``）。"""
    flags = np.zeros(len(days["dates"]), dtype=bool)
    for i, on in enumerate(days["trigger"]):
        flags[i] = bool(on)
    out: dict[str, Any] = {"n_trigger_days": int(flags.sum()), "groups": {}}
    for group, (dates_c, returns_c) in daily_cell.items():
        if group not in daily_ref or group not in ledger_cell or group not in ledger_ref:
            continue
        dates_r, returns_r = daily_ref[group]
        if [str(d)[:10] for d in dates_r] != [str(d)[:10] for d in dates_c]:
            raise ValueError(f"{group} 的日收益日期向量与参照不一致")
        nav_dates_c, nav_c = _daily_nav(ledger_cell[group])
        nav_dates_r, nav_r = _daily_nav(ledger_ref[group])
        if nav_dates_c != [str(d)[:10] for d in dates_c] or nav_dates_r != nav_dates_c:
            raise ValueError(f"{group} 的账本日权益日期与汇总日收益日期不一致")
        rc, rr = np.asarray(returns_c, dtype=np.float64)[flags], np.asarray(returns_r, dtype=np.float64)[flags]
        prev_c, prev_r = np.r_[initial_equity, nav_c[:-1]], np.r_[initial_equity, nav_r[:-1]]
        delta_c, delta_r = (nav_c - prev_c)[flags], (nav_r - prev_r)[flags]
        identity = float(np.max(np.abs(prev_c[flags] * rc - delta_c))) if rc.size else 0.0
        if identity > 1e-9:
            raise AssertionError(f"{group}：汇总 daily_returns 与账本权益对不上（E_{{d−1}}·r_d 对 E_d − E_{{d−1}} 的最大绝对误差 {identity:.3e}）")
        out["groups"][group] = {
            "direct_sum_bp": {"cell": math.fsum(rc) * 1e4, "ref": math.fsum(rr) * 1e4, "delta": math.fsum(rc - rr) * 1e4},
            "nav_contribution_bp": {"cell": math.fsum(delta_c) * 1e4, "ref": math.fsum(delta_r) * 1e4, "delta": math.fsum(delta_c - delta_r) * 1e4},
            "nav_start_min": float(min(prev_c[flags].min(), prev_r[flags].min())), "nav_start_max": float(max(prev_c[flags].max(), prev_r[flags].max())),
            "nav_identity_max_abs": identity,
        }
    return out


def ledger_hourly_legs(dense: bt.DensePanel, fills: pl.DataFrame, start_hour: int, end_hour: int) -> list[dict[str, Any]]:
    """从成交明细还原与账本**逐小时归因完全一致**的逐持仓段损益（返工单 R3-1；只读）。

    :func:`ce.p32_leg_pnl` 的窗口口径是「段在窗口内终于成交则取成交价、恰在窗口右端点 ``b`` 成交的了结也记进本窗口、恰在左端点 ``a`` 了结的段整个
    归上一个窗口」——那是阶段三十二触发日四桶的口径，与账本对成交的归因 hour 并不一致：账本在成交所在的那一个小时才实现 ``close[t−1] → 成交价``
    的差并扣那笔手续费。这里改按账本的归因逐小时算：每个小时 ``t`` 的成交按先后顺序逐笔实现（当前持仓量 × (成交价 − 价格游标)，成交后游标 = 成交价、
    持仓量 = 成交后的绝对持仓），小时末持仓量 × (mark_t − 游标)，手续费随成交，结算小时末仍持仓再记 ``−qty × close × rate``；``mark_t`` 取
    ``dense.valid`` 为真的 ``close``、否则沿用上一小时（与回测器盯市同一规则）。每个数值片归属于设置当前持仓量的那一笔成交所在的持仓段
    （反手那一笔的实现归旧腿、新腿从成交价起算；纯平仓那一笔的手续费归被平的旧腿）。于是 ``Σ 段 pnl[t] = equity[t] − equity[t−1]`` 逐小时成立。"""
    out: list[dict[str, Any]] = []
    n = end_hour - start_hour + 1
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for leg in ce.p32_leg_table(dense, fills):
        by_symbol.setdefault(leg["symbol"], []).append(leg)
    for sym_legs in by_symbol.values():
        j = sym_legs[0]["j"]
        hours, qty, price, fee = (np.asarray(sym_legs[0]["legs"][key]) for key in ("hour", "qty", "price", "fee"))
        owner = np.full(hours.size, -1, dtype=np.int64)
        closing_owner: dict[int, int] = {}
        for i, leg in enumerate(sym_legs):
            owner[leg["first"]:leg["last"] + 1] = i
            if leg["last"] + 1 < hours.size and qty[leg["last"] + 1] == 0.0:
                closing_owner[int(leg["last"] + 1)] = i
        close = np.asarray(dense.close[j], dtype=np.float64)
        valid = np.asarray(dense.valid[j], dtype=bool)
        lo = max(start_hour - 1, 0)  # 窗口首小时之前的那一个小时末估值（start_hour == 0 时没有历史：之前不可能有持仓，记 NaN 即可）
        marks = np.where(valid[lo:end_hour + 1], close[lo:end_hour + 1], np.nan)
        if start_hour == 0:
            marks = np.concatenate(([np.nan], marks))
        last = np.maximum.accumulate(np.where(np.isfinite(marks), np.arange(marks.size), -1))  # 缺线小时沿用上一有效 close（回测器 last_price 的规则）
        marks = np.where(last >= 0, marks[np.maximum(last, 0)], np.nan)
        rate = np.asarray(dense.funding_rate[j], dtype=np.float64)
        pnl = {i: np.zeros(n, dtype=np.float64) for i in range(len(sym_legs))}
        pointer, q_cur, owner_cur = 0, 0.0, -1
        while pointer < hours.size and int(hours[pointer]) < start_hour:  # 评估窗之前已持有的仓位：只接力持仓量与归属，不计损益
            q_cur, owner_cur = float(qty[pointer]), int(owner[pointer])
            pointer += 1
        for t in range(start_hour, end_hour + 1):
            cursor = float(marks[t - start_hour])
            while pointer < hours.size and int(hours[pointer]) <= t:
                k = pointer
                if q_cur != 0.0 and owner_cur >= 0:
                    pnl[owner_cur][t - start_hour] += q_cur * (float(price[k]) - cursor)
                cursor, q_cur = float(price[k]), float(qty[k])
                closed = int(k) in closing_owner
                pnl[closing_owner[int(k)] if closed else int(owner[k])][t - start_hour] -= float(fee[k])
                owner_cur = int(owner[k]) if not closed else owner_cur
                pointer += 1
            if q_cur != 0.0 and owner_cur >= 0:
                pnl[owner_cur][t - start_hour] += q_cur * (float(marks[t + 1 - start_hour]) - cursor)
                r = float(rate[t])
                if r == r and r != 0.0:
                    pnl[owner_cur][t - start_hour] += -q_cur * float(close[t]) * r
        for i, leg in enumerate(sym_legs):
            out.append({**leg, "hourly_pnl": pnl[i]})
    return out


def _daily_reconcile(dense: bt.DensePanel, days: Mapping[str, Any], fills_by_group: Mapping[str, pl.DataFrame], ledger_by_group: Mapping[str, pl.DataFrame],
                     initial_equity: float, *, tol: float = RECONCILE_TOL_USDT) -> dict[str, Any]:
    """365 触发日逐组、逐日「当日 24H 全部持仓段损益之和（按五桶分列）」vs「当日权益增量」对账（初始净值 bp；返工单 R3-1）。

    账本 ``equity[t]`` 是第 ``t`` 小时**末**的净值，所以决策日 ``[h, h+24)`` 的权益增量是 ``equity[h+23] − equity[h−1]``；``h`` 是账本首小时
    （或 0）时前值取 ``initial_equity``。旧版写成 ``equity[h+24] − equity[h]``（错位整整一小时）。持仓段的损益按 :func:`ledger_hourly_legs`
    （账本逐小时归因）算，所以恰在决策日首小时了结的持仓段也在当日（阶段三十二四桶口径里这一桶被整个漏掉——单列 ``EXIT_AT_H``）。
    逐组断言最大绝对误差（USDT）≤ ``tol``。"""
    hours = days["hours"]
    scale = 1e4 / float(initial_equity)
    out: dict[str, Any] = {"n_trigger": int(days["n_trigger"]), "groups": {}, "tol_usdt": tol, "unit": "初始净值 bp",
                           "alignment": "equity[h+23] − equity[h−1]（h 为账本首小时或 0 时前值取 initial_equity）",
                           "attribution": "ledger_hourly_legs：按账本逐小时归因（成交小时实现 close[t−1] → 成交价并扣费；缺线沿用上一有效 close）",
                           "note": "full 段按触发事件采样，非账户累计损益；对账只用 same（当日 24H）"}
    for group, fills in fills_by_group.items():
        ledger = ledger_by_group.get(group)
        if ledger is None or not ledger.height:
            raise ValueError(f"组 {group} 没有账本，无法对账")
        stamps = [dense.hour_index(t) for t in ledger["timestamp"].to_list()]
        eq = {h: float(e) for h, e in zip(stamps, ledger["equity"].to_list(), strict=True)}
        first_hour = min(eq)
        legs = ledger_hourly_legs(dense, fills, hours[0], hours[-1] + 23)
        buckets = ("CARRIED", "OPEN_LONG", "OPEN_SHORT", "FLIP_NEW", "EXIT_AT_H")
        diffs: list[float] = []
        per_bucket = {bucket: 0.0 for bucket in buckets}
        n_bucket = {bucket: 0 for bucket in buckets}
        for i, h in enumerate(hours):
            if not days["trigger"][i]:
                continue
            if h + 23 not in eq:
                raise ValueError(f"组 {group} 触发日 {days['dates'][i]} 的日末小时 {h + 23} 不在账本里")
            same_sum = 0.0
            for leg in legs:
                entry, exit_hour = leg["entry_hour"], leg["exit_hour"]
                part = float(np.sum(leg["hourly_pnl"][h - hours[0]:h + 24 - hours[0]]))
                if part == 0.0:
                    continue
                if entry < h and exit_hour == h:
                    bucket = "EXIT_AT_H"  # 决策日首小时了结的存量持仓（旧四桶口径漏掉的那一桶）
                elif entry < h and (exit_hour is None or exit_hour > h):
                    bucket = "CARRIED"  # 决策前已有存量持仓
                elif h <= entry < h + 24:
                    bucket = ("OPEN_LONG" if leg["direction"] > 0 else "OPEN_SHORT") if leg["prior"] == 0 else "FLIP_NEW"
                else:
                    raise AssertionError(f"组 {group}：持仓段 {leg['symbol']} {entry}~{exit_hour} 在触发日 {h} 有损益却不属于任何桶")
                per_bucket[bucket] += part
                n_bucket[bucket] += 1
                same_sum += part
            previous = float(initial_equity) if (h == 0 or h - 1 < first_hour) else eq[h - 1]
            diffs.append(same_sum - (eq[h + 23] - previous))
        max_err = max((abs(d) for d in diffs), default=None)
        if max_err is None or max_err > tol:
            raise ValueError(f"组 {group} 的 365 触发日逐日对账最大绝对误差 {max_err} USDT 超过 {tol}（对账日 {len(diffs)} 个）")
        out["groups"][group] = {"n_days": len(diffs), "max_abs_err_usdt": max_err, "median_abs_err_usdt": float(np.median([abs(d) for d in diffs])),
                                "median_abs_err_bp": float(np.median([abs(d) for d in diffs])) * scale, "max_abs_err_bp": max_err * scale,
                                "buckets_bp": {bucket: value * scale for bucket, value in per_bucket.items()}, "bucket_legs": dict(n_bucket)}
    return out


def _cs_demean_by_hour(values: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """同一决策时点截面内去均值 ``y − fsum(y) / n``（与 :func:`bt.demean_scores` 同一算式；成员不足 2 个的时点记 NaN）。"""
    values, hours = np.asarray(values, dtype=np.float64), np.asarray(hours, dtype=np.int64)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if hours.size == 0:
        return out
    order = np.argsort(hours, kind="stable")
    sorted_hours = hours[order]
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(sorted_hours)) + 1, [hours.size]))
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        idx = order[a:b]
        if idx.size < 2:
            continue
        mean = math.fsum(values[idx].tolist()) / idx.size
        out[idx] = values[idx] - mean
    return out


def prediction_flip_counts(root: Path, world: Any, worlds: Any, *, entry_thresh: float, exit_thresh: float) -> dict[str, Any]:
    """返工单 R3-2 之一：Phase 32 M3（``sqgate``）/ CTRL（``unif_short``）在「去均值前缩负分」路径上的**预测级**翻号统计。
    直接读 ``p32_mlp_asym_ls`` 的原始 ``y_hat`` 与按 ``ce.p32_asym_transform`` 缩放后的 ``y_scaled``，各自在同一决策时点截面内去均值
    （``bt.demean_scores`` 同一算式）后逐行比较：去均值后正翻负 / 负翻正的行数（另分「自身被缩放」与「自身未被缩放、只是截面均值移动」），
    以及跨过 ``±entry_thresh`` 的交易方向翻转（多头开仓 ↔ 空头开仓、空头开仓 → 不开仓、不开仓 → 空头开仓）。"""
    run = ce.P32_ASYM_RUN
    members = worlds.members_for(run, alt=False, world=world)
    squeeze = worlds.squeeze_probs(run, alt=False, world=world)
    table = world.table
    out: dict[str, Any] = {"run": run, "entry_thresh": entry_thresh, "exit_thresh": exit_thresh, "modes": {},
                           "definition": {"pos_to_neg": "cs_demean(y_hat) > 0 且 cs_demean(y_scaled) < 0", "neg_to_pos": "cs_demean(y_hat) < 0 且 cs_demean(y_scaled) > 0",
                                          "long_entry_to_short_entry": f"cs_demean(y_hat) ≥ +{entry_thresh} 且 cs_demean(y_scaled) ≤ −{entry_thresh}",
                                          "short_entry_to_long_entry": f"cs_demean(y_hat) ≤ −{entry_thresh} 且 cs_demean(y_scaled) ≥ +{entry_thresh}",
                                          "short_entry_to_no_entry": f"cs_demean(y_hat) ≤ −{entry_thresh} 且 |cs_demean(y_scaled)| < {entry_thresh}（空头开仓信号消失、也没有反向开仓）",
                                          "no_entry_to_short_entry": f"|cs_demean(y_hat)| < {entry_thresh} 且 cs_demean(y_scaled) ≤ −{entry_thresh}"}}
    for mode in ("sqgate", "unif_short"):
        groups: dict[str, Any] = {}
        for group, member in members.items():
            rows = np.asarray(member["rows"], dtype=np.int64)
            y_hat = np.asarray(member["pred"], dtype=np.float64)
            folds = np.asarray(member["fold_ids"])
            consts = ce.p32_asym_constants(root, run, group)
            y_scaled = ce.p32_asym_transform(y_hat, squeeze[group]["p_sq"], folds, mode, consts)
            hours = table.hour_idx[rows]
            d0, d1 = _cs_demean_by_hour(y_hat, hours), _cs_demean_by_hour(y_scaled, hours)
            ok = np.isfinite(d0) & np.isfinite(d1)
            scaled = y_scaled != y_hat
            pos_to_neg = ok & (d0 > 0.0) & (d1 < 0.0)
            neg_to_pos = ok & (d0 < 0.0) & (d1 > 0.0)
            groups[group] = {
                "n_rows": int(rows.size), "n_rows_finite": int(ok.sum()), "n_rows_scaled": int(scaled.sum()),
                "pos_to_neg": int(pos_to_neg.sum()), "pos_to_neg_own_row_scaled": int((pos_to_neg & scaled).sum()), "pos_to_neg_own_row_untouched": int((pos_to_neg & ~scaled).sum()),
                "neg_to_pos": int(neg_to_pos.sum()), "neg_to_pos_own_row_scaled": int((neg_to_pos & scaled).sum()), "neg_to_pos_own_row_untouched": int((neg_to_pos & ~scaled).sum()),
                "long_entry_to_short_entry": int((ok & (d0 >= entry_thresh) & (d1 <= -entry_thresh)).sum()),
                "short_entry_to_long_entry": int((ok & (d0 <= -entry_thresh) & (d1 >= entry_thresh)).sum()),
                "short_entry_to_no_entry": int((ok & (d0 <= -entry_thresh) & (np.abs(d1) < entry_thresh)).sum()),
                "no_entry_to_short_entry": int((ok & (np.abs(d0) < entry_thresh) & (d1 <= -entry_thresh)).sum()),
                "sign_flips_total": int((pos_to_neg | neg_to_pos).sum()),
            }
        out["modes"][mode] = {"groups": groups, "totals": {key: int(sum(item[key] for item in groups.values())) for key in ("n_rows", "n_rows_scaled", "pos_to_neg", "neg_to_pos", "sign_flips_total", "long_entry_to_short_entry", "short_entry_to_long_entry", "short_entry_to_no_entry", "no_entry_to_short_entry")}}
    return out


def tail_days(world: Any, btc_symbol: str, start_hour: int, end_hour: int, *, squeeze_quantile: float = TAIL_SQUEEZE_QUANTILE, btc_quantile: float = TAIL_BTC_QUANTILE) -> dict[str, Any]:
    """返工单 R3-2 之二：客观定义的尾部风险日（评估窗内每个 UTC 日一个标记；不再按 ``tail[-120:]`` 硬切最后 5 天）。
    ① ``squeeze_top10``：当日样本表币池成员里挤空事件 ``e_sq = 1`` 的占比（标签与训练同一口径 ``als.squeeze_labels``；有效样本 ≥ 1 的日子才参与分位）
       不低于 ``(1 − squeeze_quantile)`` 分位的日子；② ``btc_abs_top5``：BTC 当日 |涨跌幅| 不低于 ``(1 − btc_quantile)`` 分位的日子。"""
    from ..indep_ai import models_asym_ls as als

    dense, table = world.dense, world.table
    hours = list(range(start_hour, end_hour + 1, 24))
    rows_hour = np.asarray(table.hour_idx, dtype=np.int64)
    rows = np.flatnonzero((rows_hour >= start_hour) & (rows_hour <= end_hour))
    residual = getattr(table, "y_residual", None)
    if residual is None:
        raise ValueError("样本表没有 y_residual（尾部风险日的挤空发生率必须读训练侧未截尾残差标签）")
    labels = als.squeeze_labels(np.asarray(residual, dtype=np.float64)[rows], als.forward_mup_24h(dense, table.symbol_idx[rows], rows_hour[rows]))
    day_of_row = (rows_hour[rows] - start_hour) // 24
    n_valid = np.bincount(day_of_row[np.isfinite(labels)], minlength=len(hours))
    n_pos = np.bincount(day_of_row[np.isfinite(labels) & (labels == 1.0)], minlength=len(hours))
    rate = np.where(n_valid > 0, n_pos / np.maximum(n_valid, 1), np.nan)
    finite = np.isfinite(rate)
    squeeze_threshold = float(np.quantile(rate[finite], 1.0 - squeeze_quantile)) if finite.any() else float("nan")
    squeeze_tail = finite & (rate >= squeeze_threshold)
    cache: dict[int, np.ndarray] = {}
    btc = dense.index_of(btc_symbol)
    btc_abs = np.asarray([abs(ce._p32_value(dense, btc, cache, i + 24) / ce._p32_value(dense, btc, cache, i) - 1.0) if np.isfinite(ce._p32_value(dense, btc, cache, i)) and ce._p32_value(dense, btc, cache, i) > 0 else np.nan for i in hours], dtype=np.float64)
    finite_btc = np.isfinite(btc_abs)
    btc_threshold = float(np.quantile(btc_abs[finite_btc], 1.0 - btc_quantile)) if finite_btc.any() else float("nan")
    btc_tail = finite_btc & (btc_abs >= btc_threshold)
    return {"hours": hours, "dates": [dense.time_of(i).date().isoformat() for i in hours], "squeeze_rate": rate, "squeeze_threshold": squeeze_threshold, "squeeze_top10": squeeze_tail,
            "btc_abs_ret": btc_abs, "btc_threshold": btc_threshold, "btc_abs_top5": btc_tail,
            "n_squeeze_top10": int(squeeze_tail.sum()), "n_btc_abs_top5": int(btc_tail.sum()), "n_days": len(hours),
            "definition": f"尾部风险日 = 挤空发生率（当日币池成员 e_sq=1 占比）Top {squeeze_quantile:.0%} 的 UTC 日（主口径，{int(squeeze_tail.sum())} 天）；另报 BTC 单日 |涨跌幅| Top {btc_quantile:.0%}（{int(btc_tail.sum())} 天）。"
                          "旧版 tail[-120:] = 2026 年 5 月最后 5 天，已废弃。"}


def _exposure_series(dense: bt.DensePanel, fills: pl.DataFrame, ledger: pl.DataFrame | None, start_hour: int, end_hour: int, *, max_gross_leverage: float | None = None,
                      engine_max: float | None = None, tol: float = EXPOSURE_TOL) -> dict[str, Any]:
    """逐小时空头 / 多头敞口（名义 ÷ 第 t 小时末权益，与 ``ce.p33_short_exposure`` 同一口径；返工单 R3-2 之三）。给了 ``max_gross_leverage`` 时断言
    ``short + long ≤ max_gross_leverage + tol``（容差只覆盖成交之后的价格漂移）；给了 ``engine_max``（引擎登记的 ``max_mtm_leverage``）时断言还原值
    不超过引擎记录 + 1e-9。"""
    rows = ce.position_rows(dense, fills, start_hour, end_hour)
    n = end_hour - start_hour + 1
    short = np.zeros(n, dtype=np.float64)
    long_ = np.zeros(n, dtype=np.float64)
    for qty, close in rows.values():
        neg = np.where(qty < 0.0, -qty * close, 0.0)
        pos = np.where(qty > 0.0, qty * close, 0.0)
        short += np.where(np.isfinite(neg), neg, 0.0)
        long_ += np.where(np.isfinite(pos), pos, 0.0)
    equity = np.full(n, np.nan, dtype=np.float64)
    if ledger is not None and ledger.height:
        stamps = np.asarray([dense.hour_index(t) for t in ledger["timestamp"].to_list()], dtype=np.int64)
        values = ledger["equity"].to_numpy().astype(np.float64)
        inside = (stamps >= start_hour) & (stamps <= end_hour)
        equity[stamps[inside] - start_hour] = values[inside]
    if np.isnan(equity).any():
        raise ValueError("账本没有覆盖整个评估窗（权益序列有缺口），无法按权益归一化敞口")
    ok = equity > 0.0
    se = np.where(ok, short / np.where(ok, equity, 1.0), 0.0)
    le = np.where(ok, long_ / np.where(ok, equity, 1.0), 0.0)
    gross = se + le
    if max_gross_leverage is not None and float(gross.max()) > float(max_gross_leverage) + tol:
        raise ValueError(f"事后总敞口（盯市名义 / 权益）最大 {float(gross.max()):.4f} 超过 max_gross_leverage {max_gross_leverage} + 容差 {tol}")
    if engine_max is not None and float(gross.max()) > float(engine_max) + 1e-9:
        raise ValueError(f"还原的事后总敞口最大 {float(gross.max()):.6f} 超过引擎登记的 max_mtm_leverage {engine_max}（还原口径与引擎不一致）")
    return {"short": se, "long": le, "gross": gross, "max_gross": float(gross.max())}


def _daily_short_pnl(dense: bt.DensePanel, fills: pl.DataFrame, hours: Sequence[int]) -> np.ndarray:
    """空头持仓段在每个 UTC 日 ``[h, h+24)`` 内的净损益之和（按 :func:`ledger_hourly_legs` 的账本逐小时归因；多头段不计）。"""
    out = np.zeros(len(hours), dtype=np.float64)
    if not hours:
        return out
    first = hours[0]
    for leg in ledger_hourly_legs(dense, fills, first, hours[-1] + 23):
        if leg["direction"] < 0:
            daily = leg["hourly_pnl"].reshape(-1, 24).sum(axis=1)
            out[:daily.size] += daily
    return out


def _short_isolation(dense: bt.DensePanel, root: Path, world: Any, *, params: Any = None, worlds: Any = None) -> dict[str, Any]:
    """Phase 32 M3(sqgate) 与 CTRL(unif_short) 相对原始 ``dir`` 的空头隔离核验（返工单 R3-2 的四项指标）：预测级翻号、敞口 ÷ 权益、
    客观尾部日的敞口、正常日空头盈利保留率（敞口比另列）。"""
    btc_symbol = getattr(params, "btc_symbol", None) or str(cp._load_json(cp.object_path(root, "REGIME_D")).get("btc_symbol", "BTC/USDT:USDT"))
    start_hour, end_hour = dense.hour_index(world.oos_start), dense.hour_index(world.oos_end)
    if worlds is None:
        worlds = ce.P32Worlds(root)
    summaries = cp.load_summaries(root, ["p32_mlp_asym_dir", "p32_mlp_asym_sqgate", "p32_mlp_asym_unif_short"])
    entry_thresh = float(summaries["p32_mlp_asym_sqgate"]["rules"]["entry_thresh"])
    exit_thresh = float(summaries["p32_mlp_asym_sqgate"]["rules"]["exit_thresh"])
    out: dict[str, Any] = {"cells": {}, "prediction_flips": prediction_flip_counts(root, world, worlds, entry_thresh=entry_thresh, exit_thresh=exit_thresh),
                           "note": "Phase 32 旧格（p32_mlp_asym_*）；Phase 33 的正交门控改在去均值之后只减不增，无翻号"}
    tail = tail_days(world, btc_symbol, start_hour, end_hour)
    squeeze_tail, btc_tail = np.asarray(tail["squeeze_top10"], dtype=bool), np.asarray(tail["btc_abs_top5"], dtype=bool)
    # 逐小时敞口序列用的是小时下标：把日标记按 24 小时展开
    squeeze_tail_h, btc_tail_h, normal_h = np.repeat(squeeze_tail, 24), np.repeat(btc_tail, 24), np.repeat(~squeeze_tail, 24)
    out["tail_days"] = {key: tail[key] for key in ("dates", "squeeze_threshold", "n_squeeze_top10", "btc_threshold", "n_btc_abs_top5", "n_days", "definition")}
    out["tail_days"]["squeeze_top10"] = squeeze_tail
    out["tail_days"]["btc_abs_top5"] = btc_tail
    out["tail_days"]["squeeze_rate"] = np.asarray(tail["squeeze_rate"], dtype=np.float64)
    normal = ~squeeze_tail
    hours = tail["hours"]
    base_fills = cp.fills_of(root, "p32_mlp_asym_dir")
    base_ledgers = cp.ledger_of(root, "p32_mlp_asym_dir")
    base_exp = {g: _exposure_series(dense, f, base_ledgers.get(g), start_hour, end_hour) for g, f in base_fills.items()}
    base_pnl = {g: _daily_short_pnl(dense, f, hours) for g, f in base_fills.items()}
    for code, mode in (("p32_mlp_asym_sqgate", "sqgate"), ("p32_mlp_asym_unif_short", "unif_short"), ("p32_mlp_asym_dir", "dir")):
        try:
            fills = cp.fills_of(root, code)
        except Exception:
            continue
        ledgers = cp.ledger_of(root, code)
        max_gross = float(summaries[code]["rules"]["max_gross_leverage"]) if code in summaries else None
        per_group = {}
        for g, f in fills.items():
            engine_max = float(summaries[code]["groups"][g]["levels"]["0.0800%"]["max_mtm_leverage"]) if code in summaries else None
            exp = _exposure_series(dense, f, ledgers.get(g), start_hour, end_hour, max_gross_leverage=max_gross, engine_max=engine_max)
            pnl = _daily_short_pnl(dense, f, hours)
            base_s, base_p = base_exp.get(g), base_pnl.get(g)
            normal_pnl, base_normal_pnl = float(pnl[normal].sum()), None if base_p is None else float(base_p[normal].sum())
            per_group[g] = {
                "max_gross_leverage": exp["max_gross"], "max_gross_leverage_limit": max_gross, "engine_max_mtm_leverage": engine_max,
                "excess_over_limit": None if max_gross is None else exp["max_gross"] - max_gross,
                "mean_short": float(exp["short"].mean()), "mean_long": float(exp["long"].mean()),
                "tail_mean_short": float(exp["short"][squeeze_tail_h].mean()), "tail_mean_long": float(exp["long"][squeeze_tail_h].mean()),
                "btc_tail_mean_short": float(exp["short"][btc_tail_h].mean()), "btc_tail_mean_long": float(exp["long"][btc_tail_h].mean()),
                "normal_mean_short": float(exp["short"][normal_h].mean()), "normal_mean_long": float(exp["long"][normal_h].mean()),
                "exposure_ratio_normal": None if base_s is None or base_s["short"][normal_h].mean() <= 1e-12 else float(exp["short"][normal_h].mean() / base_s["short"][normal_h].mean()),
                "normal_day_short_pnl": normal_pnl, "normal_day_short_pnl_base": base_normal_pnl,
                "normal_day_short_pnl_retention": None if base_normal_pnl is None or abs(base_normal_pnl) < 1e-12 else normal_pnl / base_normal_pnl,
                "tail_day_short_pnl": float(pnl[squeeze_tail].sum()), "tail_day_short_pnl_base": None if base_p is None else float(base_p[squeeze_tail].sum()),
                "n_normal_days": int(normal.sum()),
            }
        out["cells"][code] = {"mode": mode, "groups": per_group}
    return out


def _f(value: Any, fmt: str = ".4f", dash: str = "—") -> str:
    return dash if value is None or (isinstance(value, float) and not math.isfinite(value)) else format(float(value), fmt)


def render_p32fix(data: Mapping[str, Any]) -> str:
    lines = ["# 阶段三十二 修订 01（P32-FIX）重算报告", "",
             f"- 生成时间 {data['created_at']}；原 `comparison.{{md,json}}` 原样保留未覆盖；本报告仅重算 5 项事后诊断与归因读数。",
             "- 对 Phase 32 交易账本、夏普与四道门禁判定零影响（`Q_v3` 卫冕不变）。",
             "- 阶段三十三返工单 R3：修复 3 的逐日对账改按 `equity[h+23] − equity[h−1]` 对齐并断言 ≤ 1e-10 USDT；修复 4 的四项指标重做（预测级翻号、客观尾部日、敞口 ÷ 权益、正常日空头盈利保留率）。", ""]
    f1 = data["fixes"]["squeeze_y_residual"]
    sq = f1["new"]
    lines += ["## 修订 1 · 挤空分类诊断改用 `table.y_residual`", "",
              f"- 三组合计 {sq['totals']['n']} 样本 / {sq['totals']['n_pos']} 正例（{sq['totals']['n_pos'] / max(sq['totals']['n'], 1):.2%}）；逐折与 `p32_mlp_asym_ls` 训练汇总 OOS 记录严格一致。",
              "", "| 集成组 | AUROC | Brier | Top-10% Lift | 样本 | 正例 | 空头候选 AUROC | 空头候选样本 |", "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, it in sq["groups"].items():
        sc = it.get("short_candidate") or {}
        lines.append(f"| {g} | {it['auroc']:.4f} | {it['brier']:.4f} | {_f(it['top10_lift'], '.3f')} | {it['n']} | {it['n_pos']} | {_f(sc.get('auroc'))} | {sc.get('n', '—')} |")
    lines += ["", f"- 旧读数（误用绝对收益 `y_true`）：AUROC {_f(f1['old_median_auroc'])}、Brier {_f(f1['old_median_brier'])}、Lift {_f(f1['old_median_top10_lift'], '.3f')} → 新中位 AUROC {_f(sq['median_auroc'])}、Brier {_f(sq['median_brier'])}、Lift {_f(sq['median_top10_lift'], '.3f')}、空头候选 AUROC {_f(sq.get('median_short_auroc'))}。", ""]
    s = data["fixes"]["selloff"]
    lines += ["## 修订 2 / 3 / 5 · 触发日敞口掩码、`notional_cut`、持仓段左闭右开与单位口径", "",
              f"- 触发日向量：{s['days']['n_days']} 天、触发 {s['days']['n_trigger']}（V {s['days']['n_v']} + 非 V {s['days']['n_non_v']}）；365 触发日覆盖 8,760 小时。", "",
              "| 格 | 组 | 触发日名义均值 旧→新 | 总敞口均值（gross/equity）账本 / 参照 | notional_cut 旧→新 | 相对变化 旧→新 | 四桶当日和（same）旧→新 |",
              "|:---|---:|---:|---:|---:|---:|---:|"]
    for code, item in s["cells"].items():
        for g, d in item["diff"].items():
            lines.append(f"| `{code}` | {g} | {d['gross_mean_cell_old']:.4f} → {d['gross_mean_cell_new']:.4f} | {d['gross_leverage_mean_cell_new']:.3f} / {d['gross_leverage_mean_ref_new']:.3f} | {d['notional_cut_all_old']:.1f} → {d['notional_cut_all_new']:.1f} | {d['relative_change_old']:.2%} → {d['relative_change_new']:.2%} | {d['delta_same_old']:.1f} → {d['delta_same_new']:.1f} |")
    lines += ["", f"- 365 触发日逐日全部持仓段（same；按账本逐小时归因 `{_first_reconcile(data)['attribution']}`）之和 vs 当日权益增量对账（REGIME_D，初始净值 bp；"
              f"对齐 `{_first_reconcile(data)['alignment']}`，断言最大绝对误差 ≤ {_first_reconcile(data)['tol_usdt']:g} USDT；`EXIT_AT_H` = 决策日首小时了结的存量持仓，阶段三十二四桶口径里这一桶被整个漏掉）："]
    for g, r in (_first_reconcile(data).get("groups") or {}).items():
        lines.append(f"  - {g}: {r['n_days']} 天，最大绝对误差 {r['max_abs_err_usdt']:.3e} USDT（{r['max_abs_err_bp']:.3e} bp）、中位 {r['median_abs_err_bp']:.3e} bp；五桶当日和（bp）"
                     + "、".join(f"{key} {value:+.1f}（{r['bucket_legs'][key]} 段）" for key, value in r["buckets_bp"].items()))
    si = data["fixes"]["short_isolation"]
    pf = si["prediction_flips"]
    lines += ["", "## 修订 4 · 去均值前后空头隔离核验（Phase 32 M3 / CTRL）", "",
              "预测级翻号（原始 `y_hat` 与缩放后 `y_scaled` 各自截面去均值后逐行比较；三组合计）：", "",
              "| 变换 | 被缩放行 | 正翻负 | 其中自身被缩放 / 自身未动 | 负翻正 | 其中自身被缩放 / 自身未动 | 多开→空开 | 空开→多开 | 空开→不开 | 不开→空开 |",
              "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, block in pf["modes"].items():
        t = block["totals"]
        scaled_split = {key: sum(item[key] for item in block["groups"].values()) for key in ("pos_to_neg_own_row_scaled", "pos_to_neg_own_row_untouched", "neg_to_pos_own_row_scaled", "neg_to_pos_own_row_untouched")}
        lines.append(f"| `{mode}` | {t['n_rows_scaled']} | {t['pos_to_neg']} | {scaled_split['pos_to_neg_own_row_scaled']} / {scaled_split['pos_to_neg_own_row_untouched']} | {t['neg_to_pos']} | "
                     f"{scaled_split['neg_to_pos_own_row_scaled']} / {scaled_split['neg_to_pos_own_row_untouched']} | {t['long_entry_to_short_entry']} | {t['short_entry_to_long_entry']} | {t['short_entry_to_no_entry']} | {t['no_entry_to_short_entry']} |")
    tail = si["tail_days"]
    lines += ["", f"尾部风险日（客观定义，不再切最后 5 天）：{tail['definition']}", "",
              "| 格 | 组 | 事后最大总敞口（上限 + 0.10；括号内为引擎登记的 max_mtm_leverage） | 日均空头敞口 / 权益 | 日均多头敞口 / 权益 | 尾部日空头敞口 | 尾部日多头敞口 | 正常日空头敞口（对 dir 的比） | 正常日空头净损益（dir） | 正常日空头盈利保留率 |",
              "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for code, item in si["cells"].items():
        for g, x in item["groups"].items():
            lines.append(f"| `{code}`（{item['mode']}） | {g} | {x['max_gross_leverage']:.4f}（{_f(x['engine_max_mtm_leverage'], '.4f')}） | {x['mean_short']:.4f} | {x['mean_long']:.4f} | {x['tail_mean_short']:.4f} | {x['tail_mean_long']:.4f} | "
                         f"{x['normal_mean_short']:.4f}（{_f(x['exposure_ratio_normal'], '.3f')}） | {_f(x['normal_day_short_pnl'], '+.2f')} / {_f(x['normal_day_short_pnl_base'], '+.2f')} | {_f(x['normal_day_short_pnl_retention'], '.3f')} |")
    lines += ["", "## 修订 5 · 单位与日期口径", f"- {data['fixes']['units']['trigger_day_delta']}；{data['fixes']['units']['initial_nav_contribution']}。",
              f"- 触发日标题统一为：{data['fixes']['units']['trigger_days_label']}。",
              f"- 对照表口径：{data['fixes']['units']['table_definition']}。", "",
              "| 对象（格 − 参照） | 组 | 触发日数 | 日收益率差直接相加（bp）：格 / 参照 / 差 | 乘日初净值的初始净值贡献（bp）：格 / 参照 / 差 | 触发日日初净值范围 | NAV 恒等式最大绝对误差 |",
              "|:---|:---:|---:|---:|---:|---:|---:|"]
    for pair, block in data["fixes"]["units"].get("trigger_day_table", {}).items():
        for g, x in block["groups"].items():
            direct, nav = x["direct_sum_bp"], x["nav_contribution_bp"]
            lines.append(f"| `{pair}` | {g} | {block['n_trigger_days']} | {direct['cell']:+.1f} / {direct['ref']:+.1f} / {direct['delta']:+.1f} | "
                         f"{nav['cell']:+.1f} / {nav['ref']:+.1f} / {nav['delta']:+.1f} | {x['nav_start_min']:.3f} ~ {x['nav_start_max']:.3f} | {x['nav_identity_max_abs']:.1e} |")
    lines.append("")
    return "\n".join(lines)


def _first_reconcile(data: Mapping[str, Any]) -> Mapping[str, Any]:
    return next((item.get("reconcile") for item in data["fixes"]["selloff"]["cells"].values() if item.get("reconcile")), {"groups": {}, "alignment": "—", "tol_usdt": None})
