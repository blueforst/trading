"""【模拟盘 v2 · runner_v2】离线闭环：``freeze_v2 → replay → ledger_v2.jsonl → --replay-booked → --verify-chain``（docs/PHASE34_REGISTER.md 口径 K34-6）。

全部离线：合成行情（``src.data.synthetic.make_synthetic_panel``，与独立 AI 线冒烟同一份 30 币 × 263 天面板）、冻结模型在这份面板的冒烟折上训练
（训练窗右端登记进冻结清单、硬断言早于 ``sealed_from``）、每日 UTC 00 决策一次；四条腿的信号是**合成规则的占位实现**（CTA = 72H 趋势 × 前 30 天
成交额 Top-N；OI = 成交额 3 倍放量后的反向；Carry = 24H 资金费为正时空永续 + 多现货；AI = 冻结模型对 28 维表格特征的预测截面去均值后截断）——
目的只是让双影子离散执行、动态腿集合、冻结契约与哈希链在端到端闭环里过检，不构成任何策略结论。零外网请求、零 ``src/paper`` 依赖。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import yaml

from src.config import REPO_ROOT
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import dataset as ds
from src.indep_ai import exchange_filters as xf
from src.indep_ai import models_mlp as mlp
from src.indep_ai import models_tree as tr
from src.indep_ai import pipeline as ai
from src.indep_ai import train_schedule as ts
from src.indep_ai.universe import HOUR, DensePanel
from src.paper_v2 import config_v2 as cf
from src.paper_v2 import freeze_v2 as fz
from src.paper_v2 import reporter_v2 as rp
from src.paper_v2 import shadow_ledger_v2 as sl

ADV_HOURS, TREND_HOURS, OI_LOOKBACK, OI_MULTIPLE = 720, 72, 168, 3.0
AI_SCORE_SCALE = 0.02  # 预测 24H 残差收益 2% 对应满仓权重（合成占位）


# --------------------------------------------------------------------------------------
# 合成世界与冻结
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class SmokeWorldV2:
    dense: DensePanel
    params: dict[str, ai.AiParams]  # 成员名 → 冒烟参数
    tables: dict[str, Any]  # 成员名 → 样本表（训练用）

    @property
    def start(self) -> dt.datetime:
        return self.dense.start

    @property
    def n_hours(self) -> int:
        return self.dense.n_hours

    def bars_at(self, hour: int) -> dict[str, sl.BarsV2]:
        out: dict[str, sl.BarsV2] = {}
        for j, symbol in enumerate(self.dense.symbols):
            if not self.dense.valid[j, hour]:
                out[symbol] = sl.BarsV2(None, None, None, None, float(self.dense.funding_rate[j, hour]) if math.isfinite(self.dense.funding_rate[j, hour]) else 0.0)
                continue
            out[symbol] = sl.BarsV2.synthetic(self.dense.open[j, hour], self.dense.high[j, hour], self.dense.low[j, hour], self.dense.close[j, hour], hour, float(self.dense.funding_rate[j, hour]))
        return out


def build_smoke_world(cfg: cf.PaperConfigV2) -> SmokeWorldV2:
    panel = make_synthetic_panel(n_symbols=cfg.smoke.n_symbols, n_hours=cfg.smoke.n_hours, start=cfg.smoke.start, seed=cfg.smoke.seed)
    params, tables, dense = {}, {}, None
    for member in cfg.members:
        loaded = yaml_load(member.config)
        p = ai.smoke_params(ai.load_params(loaded, run_id=f"paper_v2_{member.name}"))
        world = ai.build_world(p, smoke=True, panel=panel)
        dense = world.dense
        params[member.name], tables[member.name] = p, world.table
    assert dense is not None
    return SmokeWorldV2(dense=dense, params=params, tables=tables)


def yaml_load(path: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8"))


def train_member(cfg: cf.PaperConfigV2, world: SmokeWorldV2, member: cf.ModelMemberV2, folder: Path, *, seed: int = 42) -> fz.MemberV2:
    """在合成面板的冒烟折 0 上训练一个成员并写进 ``folder/members``；缩放器与目标统计用训练器同一套助手重算（确定性）。"""
    params, table = world.params[member.name], world.tables[member.name]
    folds = ai.build_folds(params.folds)
    fit, val, test = ts.split_rows(table, ds.split_codes(table, folds), folds[0], params.train_schedule, params.window.hold_hours)
    train_max_ts = fz.train_max_ts_of(table.hour_idx, world.start, np.concatenate([fit, val]))
    if member.kind == "lgbm":
        result = tr.fit_predict_lgbm(table.tab, table.y_fit, fit, val, test, params.model_params, seed, label_clip=params.window.label_clip, return_model=True)
        model = result.model
        scaler = fz.ScalerV2(median=np.zeros(table.tab.shape[1]), mean=np.zeros(table.tab.shape[1]), std=np.ones(table.tab.shape[1]), clip=math.inf, all_nan=None)  # 树模型不缩放
    else:
        aux_labels = ds.forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours)
        captured: list = []
        build = mlp.build_mlp

        def capture(*args: Any, **kwargs: Any) -> Any:
            net = build(*args, **kwargs)
            captured.append(net)
            return net

        with patch.object(mlp, "build_mlp", capture):
            mlp.fit_predict_mlp(table.tab, table.y_fit, dict(aux_labels), fit, val, test, params.model_params, mlp.MLP_MULTITASK, seed,
                                label_clip=params.window.label_clip, table_clip=params.window.table_clip)
        if len(captured) != 1:
            raise RuntimeError(f"{member.name}：期望恰一个网络实例，得到 {len(captured)}")
        model = captured[0]
        scaler_fit = ds.TableScaler.fit(table.tab, fit, params.window.table_clip, zero_unestimatable=True)
        _, mu, std = mlp._scale_target(table.y_fit, fit, (mlp.MAIN_CLIP_FLOOR, mlp.MAIN_CLIP_CEIL))
        scaler = fz.ScalerV2.from_table_scaler(scaler_fit, target_mu=mu, target_std=std)
    names = tuple(ai.load_params(yaml_load(member.config)).table_feature_names)
    if names != tuple(ds.TABLE_FEATURES):
        raise ValueError(f"{member.name} 的训练配置不是 28 维基线特征（{len(names)} 列）：模拟盘 v2 的离线冒烟只登记 28 维")
    return fz.freeze_member(folder, kind=member.kind, name=member.name, model=model, scaler=scaler, feature_names=names, train_max_ts=train_max_ts, source_run=member.name,
                            params={} if member.kind == "lgbm" else dataclasses.asdict(params.model_params))


def freeze_for(cfg: cf.PaperConfigV2, world: SmokeWorldV2, folder: Path) -> fz.FrozenV2:
    if (folder / fz.MANIFEST_NAME).exists():
        return fz.load_frozen_v2(folder, sealed_from=cfg.sealed_from)
    members = tuple(train_member(cfg, world, member, folder) for member in cfg.members)
    return fz.save_frozen_v2(folder, sealed_from=cfg.sealed_from, model_kind=cfg.model_kind, members=members, weights=cfg.weights)


# --------------------------------------------------------------------------------------
# 合成信号（占位）→ 指令流
# --------------------------------------------------------------------------------------
def _valid_symbols(dense: DensePanel, hour: int) -> list[str]:
    return [symbol for j, symbol in enumerate(dense.symbols) if dense.valid[j, hour] and not symbol.startswith("USDC")]


def _ret(dense: DensePanel, j: int, hour: int, span: int) -> float:
    a, b = dense.close[j, hour - span], dense.close[j, hour]
    return float(b / a - 1.0) if math.isfinite(a) and math.isfinite(b) and a > 0 else 0.0


def signals_for_hour(cfg: cf.PaperConfigV2, world: SmokeWorldV2, frozen: fz.FrozenV2, hour: int, models: dict[str, fz.MemberModelV2]) -> list[sl.OrderV2]:
    """决策时点 ``hour``（只用 ``< hour`` 的已闭合 K 线）的四条腿目标权重 → 指令流（每条腿对自己的每个候选合约出一笔指令，未选中 = 目标 0）。"""
    dense, prev = world.dense, hour - 1
    symbols = _valid_symbols(dense, prev)
    index = {symbol: j for j, symbol in enumerate(dense.symbols)}
    orders: list[sl.OrderV2] = []
    # CTA：前 30 天成交额 Top-N × 72H 趋势方向
    adv = sorted(symbols, key=lambda s: -float(np.nansum(dense.quote_volume[index[s], max(prev - ADV_HOURS, 0):prev])) if dense.valid[index[s], prev] else 0.0)
    for symbol in symbols:
        weight = cfg.cta_weight * (1.0 if _ret(dense, index[symbol], prev, TREND_HOURS) > 0 else -1.0) if symbol in adv[: cfg.cta_top_n] else 0.0
        orders.append(sl.OrderV2(hour, cf.LEG_CTA, symbol, weight, "resize"))
    # OI：成交额 3 倍放量后的反向
    for symbol in symbols:
        j = index[symbol]
        window = dense.quote_volume[j, max(prev - OI_LOOKBACK, 0):prev]
        shocked = window.size > 24 and dense.quote_volume[j, prev] > OI_MULTIPLE * float(np.nanmean(window))
        weight = -cfg.oi_weight * (1.0 if _ret(dense, j, prev, 24) > 0 else -1.0) if shocked else 0.0
        orders.append(sl.OrderV2(hour, cf.LEG_OI, symbol, weight, "resize"))
    if cfg.carry_enabled:  # Carry：24H 资金费为正 → 空永续 + 多现货；为负 → 多永续 + 空现货
        for symbol in symbols:
            j = index[symbol]
            window = dense.funding_rate[j, max(prev - 24, 0):prev]
            weight = cfg.carry_weight * (-1.0 if float(np.nansum(window)) > 0 else 1.0)
            orders.append(sl.OrderV2(hour, cf.LEG_CARRY, symbol, weight, "resize"))
    # AI：冻结模型预测 → 同一决策时点截面去均值 → 截断到 ±ai_max_weight
    stamp = dense.start + hour * HOUR
    window = dataclasses.replace(next(iter(world.params.values())).window, decision_hours=24)
    table = ds.build_samples(dense, {stamp: symbols}, stamp, stamp, window)
    scores = fz.predict_frozen(frozen, table.tab, table.hour_idx, models=models)
    finite = np.isfinite(scores)
    demeaned = np.full(scores.shape, np.nan)
    if finite.sum() >= 2:
        demeaned[finite] = scores[finite] - float(np.mean(scores[finite]))
    for row in np.flatnonzero(finite):
        weight = float(np.clip(demeaned[row] / AI_SCORE_SCALE, -1.0, 1.0)) * cfg.ai_max_weight
        orders.append(sl.OrderV2(hour, cf.LEG_AI, dense.symbols[int(table.symbol_idx[row])], weight, "resize"))
    return orders


# --------------------------------------------------------------------------------------
# 回放 → 记录 → 账本
# --------------------------------------------------------------------------------------
def _accounting_dict(hour: sl.HourAccountingV2) -> dict[str, Any]:
    return {
        "equity_prev": hour.equity_prev, "equity_close": hour.equity_close, "mark_pnl": hour.mark_pnl, "spot_pnl": hour.spot_pnl, "funding_pnl": hour.funding_pnl,
        "fees": hour.fees, "identity_error": hour.identity_error, "gross_exposure": hour.gross_exposure, "n_maker": hour.n_maker, "n_taker": hour.n_taker,
        "fills": [dataclasses.asdict(fill) for fill in hour.fills], "rejects": [dataclasses.asdict(reject) for reject in hour.rejects],
        "legs": {leg: block.as_dict() for leg, block in hour.by_leg.items()},
    }


def replay(cfg: cf.PaperConfigV2, world: SmokeWorldV2, frozen: fz.FrozenV2, *, first_hour: int, n_hours: int) -> list[dict[str, Any]]:
    """逐小时回放 ``n_hours`` 小时（从 ``first_hour`` 起）：账本 A / B 同一指令流、各自的离散裁决与撮合模型；返回逐小时记录。"""
    models = {member.name: fz.MemberModelV2(frozen, member) for member in frozen.members}
    filter_of = lambda symbol: xf.filter_for(cfg.exchange_filter_profile, symbol)  # noqa: E731
    fees = sl.FeeScheduleV2(taker_one_way=cf.TAKER_ONE_WAY, maker_one_way=cfg.maker_one_way)
    ledgers = {
        "a": sl.ShadowLedgerV2(capital=cfg.capital, legs=cfg.legs_enabled, filter_of=filter_of, fees=fees, mode=sl.MODE_TAKER, affordability_mode=cfg.affordability_mode, max_single_weight=cfg.ai_max_weight),
        "b": sl.ShadowLedgerV2(capital=cfg.capital, legs=cfg.legs_enabled, filter_of=filter_of, fees=fees, mode=sl.MODE_VIP0, affordability_mode=cfg.affordability_mode, max_single_weight=cfg.ai_max_weight),
    }
    records: list[dict[str, Any]] = []
    for hour in range(first_hour, first_hour + n_hours):
        bars = world.bars_at(hour)
        orders = signals_for_hour(cfg, world, frozen, hour, models) if (hour - world.start.hour) % cfg.decision_hours == 0 and hour >= OI_LOOKBACK + 24 else []
        equity_ref = ledgers["a"].equity_prev  # 两条账本按同一份决策权益（账本 A 的上一小时收盘）出指令，差异只来自撮合与费率
        blocks = {key: ledger.on_hour(hour, orders, bars, equity_ref=equity_ref) for key, ledger in ledgers.items()}
        records.append({"utc_ts": (world.start + hour * HOUR).isoformat(), **{key: _accounting_dict(block) for key, block in blocks.items()}})
    return records


def oos_window(cfg: cf.PaperConfigV2, world: SmokeWorldV2) -> tuple[int, int]:
    params = next(iter(world.params.values()))
    first = int(world.dense.hour_index(params.folds.oos_start))
    last = int(world.dense.hour_index(params.folds.oos_end)) + 1
    return first, last - first


def run_smoke(cfg: cf.PaperConfigV2, workspace: Path | None = None, *, n_hours: int | None = None) -> dict[str, Any]:
    """完整闭环：快照 → 冻结 → 回放 → 哈希链入账 → 校验 → 看板。返回汇总（含链尾哈希与恒等式最大误差）。"""
    ws = cf.safe_workspace(workspace or cfg.workspace)
    snapshot_path, snapshot_sha = cf.write_snapshot(cfg, ws)
    world = build_smoke_world(cfg)
    frozen = freeze_for(cfg, world, ws / "frozen_v2")
    expect = {"manifest_sha256": frozen.manifest_sha256, "config_snapshot_sha256": snapshot_sha, "legs_enabled": list(cfg.legs_enabled)}
    first, total = oos_window(cfg, world)
    records = replay(cfg, world, frozen, first_hour=first, n_hours=total if n_hours is None else n_hours)
    ledger_path = ws / rp.LEDGER_NAME
    booked = rp.update_ledger_v2(ledger_path, records, expect=expect)
    chain = rp.verify_chain_v2(ledger_path.read_text(encoding="utf-8"), expect=expect)
    status = rp.build_status_v2(chain, config=cfg.as_dict(), manifest_sha256=frozen.manifest_sha256, config_snapshot_sha256=snapshot_sha)
    (ws / rp.STATUS_JSON).write_text(json.dumps(status, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (ws / rp.STATUS_MD).write_text(rp.status_markdown_v2(status), encoding="utf-8", newline="\n")
    return {"workspace": ws.as_posix(), "ledger": ledger_path.as_posix(), "n_hours": len(chain), "booked": booked, "status": status, "expect": expect,
            "frozen": {"manifest_sha256": frozen.manifest_sha256, "model_kind": frozen.model_kind, "members": [m.name for m in frozen.members], "in_features": frozen.in_features}}


def bound_snapshot_sha(cfg: cf.PaperConfigV2, ws: Path) -> str:
    """账本绑定的配置快照哈希；当前源配置的规范化快照必须与它逐字相同（冻结 / 入账之后改过配置即拒绝）。"""
    _, snapshot_sha = cf.load_snapshot(ws / cf.SNAPSHOT_NAME)
    if cf.snapshot_text(cfg)[1] != snapshot_sha:
        raise RuntimeError("当前配置与账本绑定的配置快照不符：冻结 / 入账之后配置改过，拒绝")
    return snapshot_sha


def replay_booked(cfg: cf.PaperConfigV2, workspace: Path | None = None) -> dict[str, Any]:
    """只读重放已入账的小时：按账本里的冻结清单与配置快照重建世界、重新回放同样多个小时，逐条比对哈希；零追加、零外网。"""
    ws = cf.safe_workspace(workspace or cfg.workspace)
    snapshot_sha = bound_snapshot_sha(cfg, ws)
    frozen = fz.load_frozen_v2(ws / "frozen_v2", sealed_from=cfg.sealed_from)
    expect = {"manifest_sha256": frozen.manifest_sha256, "config_snapshot_sha256": snapshot_sha, "legs_enabled": list(cfg.legs_enabled)}
    ledger_path = ws / rp.LEDGER_NAME
    booked = rp.verify_chain_v2(ledger_path.read_text(encoding="utf-8"), expect=expect)
    world = build_smoke_world(cfg)
    first, _ = oos_window(cfg, world)
    records = replay(cfg, world, frozen, first_hour=first, n_hours=len(booked))
    mismatches = [i for i, (new, old) in enumerate(zip(records, booked, strict=True)) if rp.record_hash({"schema_version": rp.SCHEMA_VERSION, **rp.clean(new), **expect}, old["prev_hash"]) != old["hash"]]
    if mismatches:
        raise RuntimeError(f"--replay-booked：第 {mismatches[:5]} 条重算结果与已入账记录不一致（冻结模型 / 行情 / 配置变了，或账本被改写）")
    return {"workspace": ws.as_posix(), "n_booked": len(booked), "n_matched": len(booked) - len(mismatches), "last_hash": booked[-1]["hash"] if booked else rp.GENESIS,
            "appended": 0, "manifest_sha256": frozen.manifest_sha256}


def verify_chain(cfg: cf.PaperConfigV2, workspace: Path | None = None) -> dict[str, Any]:
    ws = cf.safe_workspace(workspace or cfg.workspace)
    snapshot_sha = bound_snapshot_sha(cfg, ws)
    frozen = fz.load_frozen_v2(ws / "frozen_v2", sealed_from=cfg.sealed_from)
    expect = {"manifest_sha256": frozen.manifest_sha256, "config_snapshot_sha256": snapshot_sha, "legs_enabled": list(cfg.legs_enabled)}
    records = rp.verify_chain_v2((ws / rp.LEDGER_NAME).read_text(encoding="utf-8"), expect=expect)
    return {"workspace": ws.as_posix(), "n_records": len(records), "last_hash": records[-1]["hash"] if records else rp.GENESIS, "ok": True}


__all__ = ["SmokeWorldV2", "bound_snapshot_sha", "build_smoke_world", "train_member", "freeze_for", "signals_for_hour", "replay", "oos_window", "run_smoke", "replay_booked", "verify_chain"]
