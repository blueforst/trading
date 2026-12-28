"""【实验层 · 阶段六】统一账户三支柱端到端编排：面板 → 三条腿各自的币池 / 信号 / 行情 → 同一现金与保证金池里逐小时
联合回放（四档成本 + 小资金 Maker 专项档）→ 三支柱归因、3×3 日收益相关系数矩阵、分年度贡献、保证金极值 → 指标与报告。

脚本入口见 ``scripts/run_phase6_tri_pillar.py``。全部口径来自锁定配置 ``configs/portfolio/p6_*.yaml``（常数即规格书事前
锁定的值），本模块不提供任何调参入口。配置把三条腿各自的常数段（``cta:`` / ``carry:`` / ``oi_rev:``）完整写出，解析后
分别交给 :func:`src.cta.pipeline.load_cta_params`、:func:`src.carry.pipeline.load_carry_params` 与
:func:`src.oi_rev.pipeline.load_oi_params` 校验，与单支柱实验 ``C1``、``Y1``、``O1 / O2`` 用的是同一套解析；
``tests/test_phase6_tri_pillar.py`` 核对它们只差规格书第 4 节指明的常数（CTA 总杠杆上限 0.90、Carry 现货配额 9% / 45%、
OI 腿总杠杆上限 0.60）。

产物分两处：
* ``outputs/<run_id>/``（不入库）：账户逐小时账本、日净值（各成本档 + Maker 档）、三条腿各自的逐笔记录与成交明细、币池截面；
* ``reports/portfolio/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

汇总字典沿用阶段五（:mod:`src.portfolio.pipeline`）的全部键，OI 腿的统计挂在 ``trades["oi_rev"]``、``pnl["oi_rev"]``、
``legs["oi_rev"]``、``exits``、``leverage`` 等键下，``pillars`` 的归因与相关系数扩成三支柱。

阶段八（腿的现货开关默认关闭，关闭时读取、账本与汇总文件同阶段六 / 七）
------------------------------------------------------------------------
CTA 腿的 ``universe.require_spot_match`` / ``rules.require_spot_delta_confirm`` 与 OI 腿的 ``rules.require_spot_absorb`` 打开时，
该腿才拿到 ``data.spot_panel_dir`` 并用自己分支的读取逻辑读现货（Carry 的读取器不取主动买入成交额）；汇总多出
``spot_flow`` / ``oi_timing`` / ``oi_spot_absorb`` 三个可选键，各沿用单支柱报告的小节。OI 腿的 ``rules.timing_mode``
只是规则常数，不需要额外的数据。

阶段二十四 Track 2（外部体制叠加，默认关闭，关闭时汇总 / 快照 / 报告文本与阶段六 ~ 二十三逐字节相同）
------------------------------------------------------------------------
``portfolio.regime_scale_mode``（缺省 ``"off"``；允许 ``"defensive"`` = R0_DEF）打开时，:func:`build_regime_overlay`
读市场级面板（:data:`src.portfolio.regime.MARKET_PANEL` 缺省，``portfolio.regime_market_panel`` 可改）生成与回放窗口
同一小时轴的逐小时乘数序列，交给统一账户；``portfolio.regime_targets``（缺省空；``["cta"]`` 或 ``["cta", "oi_rev"]``）
决定乘数命中哪几条腿的**新开仓**目标权重（Carry 不动）。叠加打开时汇总多出 ``regime_overlay`` 键（模式、目标、市场
面板身份、样本外窗口决策小时的系数统计、被缩放的开仓数），报告头部与配置快照同步登记；关闭时这些键一律不出现。
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

import polars as pl
import yaml
from rich.console import Console

from ..carry import backtester as cb
from ..carry import metrics as cm
from ..carry import pipeline as lv
from ..carry import report as cr
from ..carry.spot_data import SMOKE_HOURS, make_synthetic_markets, read_spot_panel
from ..config import UTC, repo_path_text, resolve_path
from ..cta import pipeline as cp
from ..cta import universe as cu
from ..data.panel_builder import read_panel
from ..oi_rev import pipeline as ov
from ..oi_rev import universe as ou
from ..oi_rev.metrics_data import METRICS_COLUMNS, make_synthetic_metrics, read_metrics_panel
from . import regime as rg
from . import tri_pillar as tp
from .pipeline import research_window_note, synthetic_leg_spot

SHARPE_FLOOR = 1.5  # 验收门槛（docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节）
MAX_DRAWDOWN_FLOOR = -0.20
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
TOP_KEYS: tuple[str, ...] = ("run", "data", "cost", "cta", "carry", "oi_rev", "portfolio")  # portfolio 段是阶段七新增的（可省略）
PORTFOLIO_KEYS: tuple[str, ...] = (
    "s_vol_source", "regime_scale_mode", "regime_targets", "regime_market_panel",  # 后三个是阶段二十四 Track 2（可省略）
    *rg.BARBELL_SWITCHES, "batch3_market_panel",  # 阶段二十九 Track 3 的三个默认关闭开关 + Batch 3 宏面板路径（可省略）
)
REGIME_MODES: tuple[str, ...] = (rg.REGIME_OFF, rg.REGIME_DEFENSIVE)  # Track 2 只登记 off / defensive（R0_DEF）
REGIME_TARGETS: tuple[str, ...] = ("cta", "oi_rev")  # 配置里的目标支柱名（账户支柱名是 cta / oi，见 REGIME_TARGET_PILLARS）
REGIME_TARGET_PILLARS: dict[str, str] = {"cta": "cta", "oi_rev": "oi"}
REGIME_TARGET_LABELS: dict[str, str] = {"cta": "CTA", "oi_rev": "OI_Rev"}
CTA_SECTION_KEYS: tuple[str, ...] = ("universe", "signals", "rules", "sizing", "engine", "continuous")
CARRY_SECTION_KEYS: tuple[str, ...] = ("universe", "signals", "rules", "account")
OI_SECTION_KEYS: tuple[str, ...] = ("universe", "signals", "rules", "sizing", "engine")  # OI 腿的 run / data / cost 与另两条腿共用
DATA_KEYS: tuple[str, ...] = (
    "panel_dir", "spot_panel_dir", "metrics_panel_dir", "start", "end", "oos_start", "oos_end", "smoke_warmup_days", "btc_symbol",
    "periods_per_year",
)
CTA_TRADE_KEYS: tuple[str, ...] = cp.TRADE_KEYS
ACCOUNT_KEYS: tuple[str, ...] = (
    *lv.ACCOUNT_KEYS, "max_cta_gross_leverage", "avg_cta_gross_leverage", "max_oi_gross_leverage", "avg_oi_gross_leverage",
    "max_attribution_error",
)
OI = "oi_rev"  # 汇总里 OI 腿各统计的键名


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriParams:
    run_id: str
    run_name: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存运行汇总，随代码入库
    audit_concentration: bool  # 是否输出三条腿各自的利润集中度审计
    cta: cp.CtaParams  # CTA 腿（sizing.max_gross_leverage 即三支柱的 0.90）
    carry: lv.CarryParams  # Carry 腿（account 即账户级参数；rules 里的现货配额取 9% / 45%；cost 即三条腿共用的成本段）
    oi: ov.OiParams | None  # OI 反转腿；None = 不挂（此时账户退回阶段五的双支柱）
    cta_maker_cost: cp.MakerCost | None = None  # CTA 腿的 Maker 专项档费率（取自 cost.maker 的永续费率）
    s_vol_source: str = "account"  # 阶段七：CTA 与 OI_Rev 的 s_vol 用账户总权益（默认）还是各支柱自身的归因日收益（"pillar"）
    # 阶段二十四 Track 2（默认关闭；新字段只追加在末位，不打乱既有字段顺序）：
    regime_scale_mode: str = rg.REGIME_OFF  # 外部体制叠加：off = 关闭（缺省）；defensive = R0_DEF
    regime_targets: tuple[str, ...] = ()  # 配置里的目标支柱（cta / oi_rev）子集；非空只在模式打开时允许
    regime_market_panel: Path = Path(rg.MARKET_PANEL)  # 市场级面板路径（只在叠加打开时读取；load_tri_params 解析成绝对路径）
    # 阶段二十九 Track 3（默认关闭；只追加在末位）：
    cta_inverse_r_scale: bool = False  # CTA 新开仓 × clip(1.50 − R_t, 0.50, 1.00)
    oi_dvol_gate_min_pct: float | None = None  # OI_Rev 新开仓的 btc_dvol_chg_24h 因果分位门控阈值（None = 关闭）
    tradfi_guard: bool = False  # CTA + OI_Rev 新开仓 × clip(0.50 + S_tradfi, 0.50, 1.00)
    batch3_market_panel: Path = Path(rg.BATCH3_PANEL)  # Batch 3 宏面板路径（只在 tradfi_guard 打开时读取）

    def barbell_components(self) -> tuple[str, ...]:
        """打开的阶段二十九 Track 3 开关（按 :data:`src.portfolio.regime.BARBELL_SWITCHES` 的固定顺序）。"""
        return tuple(
            switch
            for switch, on in ((rg.CTA_INVERSE_R, self.cta_inverse_r_scale), (rg.OI_DVOL_GATE, self.oi_dvol_gate_min_pct is not None), (rg.TRADFI_GUARD, self.tradfi_guard))
            if on
        )

    @property
    def n_months(self) -> int:
        """样本外窗口覆盖的自然月数。"""
        return self.carry.n_months


def _check_keys(mapping: Any, allowed: tuple[str, ...], name: str) -> dict[str, Any]:
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} 必须是映射，得到 {type(mapping).__name__}")
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(f"{name} 含不认识的参数: {unknown}（只允许 {allowed}）")
    return dict(mapping)


def load_tri_params(cfg: dict[str, Any], *, run_id: str | None = None) -> TriParams:
    """把 YAML 配置解析成参数对象：``cta:`` / ``carry:`` / ``oi_rev:`` 三段分别交给各分支的解析器校验，再核对三腿窗口与初始净值一致。

    ``oi_rev`` 段缺省（或为空）即双支柱：此时 ``oi`` 为 ``None``，账户与阶段五的 ``P1`` 逐位一致。
    """
    top = _check_keys(cfg, TOP_KEYS, "配置顶层")
    run = _check_keys(top.get("run"), ("name", "seed", "output_dir", "reports_dir", "audit_concentration"), "run 段")
    data = _check_keys(top.get("data"), DATA_KEYS, "data 段")
    cta_section = _check_keys(top.get("cta"), CTA_SECTION_KEYS, "cta 段")
    carry_section = _check_keys(top.get("carry"), CARRY_SECTION_KEYS, "carry 段")
    oi_section = _check_keys(top.get("oi_rev"), OI_SECTION_KEYS, "oi_rev 段")
    cost = _check_keys(top.get("cost"), ("fee_perp_one_way", "spot_fee_multiple", "stress_levels", "maker"), "cost 段")
    portfolio = _check_keys(top.get("portfolio"), PORTFOLIO_KEYS, "portfolio 段")
    s_vol_source = str(portfolio.get("s_vol_source", tp.S_VOL_SOURCES[0]))
    if s_vol_source not in tp.S_VOL_SOURCES:
        raise ValueError(f"portfolio.s_vol_source 只能是 {tp.S_VOL_SOURCES} 之一，得到 {s_vol_source!r}")
    if s_vol_source == "pillar" and not oi_section:
        raise ValueError("portfolio.s_vol_source = 'pillar'（独立波动率定仓）需要配置 oi_rev 段")
    # 阶段二十四 Track 2：外部体制叠加（默认关闭；取值与组合口径见模块文档）
    regime_mode = str(portfolio.get("regime_scale_mode", rg.REGIME_OFF))
    if regime_mode not in REGIME_MODES:
        raise ValueError(f"portfolio.regime_scale_mode 只能是 {REGIME_MODES} 之一，得到 {regime_mode!r}")
    targets_raw = portfolio.get("regime_targets", [])
    if isinstance(targets_raw, str) or not isinstance(targets_raw, list):
        raise ValueError(f"portfolio.regime_targets 必须是 {REGIME_TARGETS} 的子集列表，得到 {targets_raw!r}")
    regime_targets = tuple(str(item) for item in targets_raw)
    if len(set(regime_targets)) != len(regime_targets):
        raise ValueError(f"portfolio.regime_targets 不能重复，得到 {list(regime_targets)!r}")
    if unknown := sorted(set(regime_targets) - set(REGIME_TARGETS)):
        raise ValueError(f"portfolio.regime_targets 只能是 {REGIME_TARGETS} 的子集，含不认识的支柱 {unknown}")
    if regime_targets and regime_mode == rg.REGIME_OFF:
        raise ValueError("portfolio.regime_targets 只在 regime_scale_mode 打开时允许非空（off = 全关）")
    if regime_mode != rg.REGIME_OFF and not regime_targets:
        raise ValueError("portfolio.regime_scale_mode 打开时必须给出至少一个 regime_targets 目标支柱")
    regime_panel = resolve_path(portfolio.get("regime_market_panel") or rg.MARKET_PANEL)
    # 阶段二十九 Track 3：三个默认关闭的零参数开关（口径 K29-14）
    cta_inverse_r_scale = portfolio.get("cta_inverse_r_scale", False)
    tradfi_guard = portfolio.get("tradfi_guard", False)
    if not isinstance(cta_inverse_r_scale, bool) or not isinstance(tradfi_guard, bool):
        raise ValueError("portfolio.cta_inverse_r_scale / tradfi_guard 必须是 true / false（缺省 false）")
    dvol_gate_raw = portfolio.get("oi_dvol_gate_min_pct")
    if dvol_gate_raw is not None and (isinstance(dvol_gate_raw, bool) or not isinstance(dvol_gate_raw, (int, float)) or not 0.0 < float(dvol_gate_raw) < 1.0):
        raise ValueError(f"portfolio.oi_dvol_gate_min_pct 必须是 (0, 1) 内的阈值或 null（关闭），得到 {dvol_gate_raw!r}")
    dvol_gate = None if dvol_gate_raw is None else float(dvol_gate_raw)
    batch3_panel = resolve_path(portfolio.get("batch3_market_panel") or rg.BATCH3_PANEL)
    # 阶段八：CTA / OI 腿启用了现货开关时才把 data.spot_panel_dir 交给该腿（没启用时两腿的解析结果与阶段六 / 七相同）
    cta_spot = bool(
        (cta_section.get("universe") or {}).get("require_spot_match") or (cta_section.get("rules") or {}).get("require_spot_delta_confirm")
    )
    oi_spot = bool((oi_section.get("rules") or {}).get("require_spot_absorb"))
    name = str(run.get("name", "p6_tri_pillar"))
    seed = int(run.get("seed", 42))
    output_dir, reports_dir = resolve_path(run.get("output_dir", "outputs")), resolve_path(run.get("reports_dir", "reports/portfolio"))
    cta_run = {"name": f"{name}_cta", "seed": seed, "output_dir": str(output_dir), "reports_dir": str(reports_dir)}
    cta_excluded = ("metrics_panel_dir",) if cta_spot else ("spot_panel_dir", "metrics_panel_dir")
    cta_params = cp.load_cta_params(
        {"run": cta_run, "data": {key: data[key] for key in DATA_KEYS if key in data and key not in cta_excluded}, **cta_section},
        run_id=run_id,
    )
    carry_data = {key: data[key] for key in DATA_KEYS if key in data and key != "metrics_panel_dir"}
    carry_data["perp_panel_dir"] = data.get("panel_dir", "data/panel")
    carry_params = lv.load_carry_params(
        {"run": {**cta_run, "name": f"{name}_carry"}, "data": carry_data, **carry_section, "cost": cost}, run_id=run_id
    )
    oi_params = None
    if oi_section:
        oi_data = {
            key: data[key] for key in DATA_KEYS if key in data and key not in (("panel_dir",) if oi_spot else ("panel_dir", "spot_panel_dir"))
        }
        oi_data["perp_panel_dir"] = data.get("panel_dir", "data/panel")
        oi_cost = {"fee_one_way": cost.get("fee_perp_one_way", 0.0008), "stress_levels": cost.get("stress_levels")}
        if cost.get("maker") is not None:
            oi_cost["maker"] = {
                "fee_one_way": cost["maker"].get("perp_one_way", 0.0003), "fee_taker_one_way": cost["maker"].get("perp_taker_one_way", 0.0008),
            }
        oi_params = ov.load_oi_params(
            {"run": {**cta_run, "name": f"{name}_oirev", "audit_concentration": False}, "data": oi_data, **oi_section, "cost": oi_cost},
            run_id=run_id,
        )
    for label, left, right in (
        ("样本外起点", cta_params.oos_start, carry_params.oos_start), ("样本外终点", cta_params.oos_end, carry_params.oos_end),
        ("面板读取起点", cta_params.panel_start, carry_params.panel_start), ("面板读取终点", cta_params.panel_end, carry_params.panel_end),
    ):
        if left != right:
            raise ValueError(f"CTA 与 Carry 的{label}必须相同：CTA {left} vs Carry {right}")
    if cta_params.engine.initial_equity != carry_params.account.initial_equity:
        raise ValueError("CTA 与 Carry 必须共用同一个初始净值（engine.initial_equity 与 account.initial_equity）")
    if oi_params is not None:
        for label, left, right in (
            ("样本外起点", carry_params.oos_start, oi_params.oos_start), ("样本外终点", carry_params.oos_end, oi_params.oos_end),
            ("面板读取起点", carry_params.panel_start, oi_params.panel_start), ("面板读取终点", carry_params.panel_end, oi_params.panel_end),
        ):
            if left != right:
                raise ValueError(f"Carry 与 OI_Rev 的{label}必须相同：Carry {left} vs OI_Rev {right}")
        if oi_params.engine.initial_equity != carry_params.account.initial_equity:
            raise ValueError("OI_Rev 必须与另两条腿共用同一个初始净值")
    maker = carry_params.cost.maker
    return TriParams(
        run_id=run_id or f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        run_name=name,
        seed=seed,
        output_dir=output_dir,
        reports_dir=reports_dir,
        audit_concentration=bool(run.get("audit_concentration", False)),
        cta=cta_params,
        carry=carry_params,
        oi=oi_params,
        cta_maker_cost=None if maker is None else cp.MakerCost(fee_one_way=maker.perp_one_way, fee_taker_one_way=maker.perp_taker_one_way),
        s_vol_source=s_vol_source,
        regime_scale_mode=regime_mode,
        regime_targets=regime_targets,
        regime_market_panel=regime_panel,
        cta_inverse_r_scale=cta_inverse_r_scale,
        oi_dvol_gate_min_pct=dvol_gate,
        tradfi_guard=tradfi_guard,
        batch3_market_panel=batch3_panel,
    )


def config_line(params: TriParams) -> str:
    """关键规则摘要：三条腿 + 账户级上限（+ 阶段七的独立波动率定仓）。"""
    cta_line = "连续缓冲带 CTA" if params.cta.rules.mode == "continuous" else "离散突破 CTA"
    rules = params.carry.rules
    cta_notes = []
    if not params.cta.rules.allow_short:
        cta_notes.append("纯多头")
    if params.cta.rules.short_btc_regime_gate:
        cta_notes.append(f"BTC 收在 EMA{params.cta.rules.short_btc_ema_bars} 之下才开空单")
    if params.cta.spot_match.require:  # 阶段八（默认关闭时摘要不变）
        cta_notes.append("币池只收可匹配现货的合约")
    if params.cta.rules.require_spot_delta_confirm:
        cta_notes.append("现货主动订单流同向确认")
    cta_note = f"，{'，'.join(cta_notes)}" if cta_notes else ""
    if params.oi is None:
        oi_line = "OI 反转腿未挂载"
    else:
        oi_line = (
            f"OI 反转（{'多空双向' if params.oi.rules.allow_short else '只做多'}，Top {params.oi.universe.top_n}，总杠杆上限 "
            f"{params.oi.sizing.max_gross_leverage:g}×）"
        )
        if ov.timing_used(params.oi):  # 阶段八（默认关闭时摘要不变）
            oi_line = (
                f"OI 反转（纯大盘择时，同步出清 ≥ {params.oi.rules.timing_min_breadth} 个时只买 "
                f"{' / '.join(s.split('/')[0] for s in params.oi.rules.timing_symbols)}，Top {params.oi.universe.top_n} 币池数广度，"
                f"总杠杆上限 {params.oi.sizing.max_gross_leverage:g}×）"
            )
        elif ov.spot_used(params.oi):
            oi_line = oi_line[:-1] + "，现货主动承接确认）"
    pricing = "，停牌腿基差锚定定价" if rules.suspended_perp_pricing != cb.LAST_CLOSE else ""
    parity = (
        f"；各支柱独立波动率定仓（CTA 目标 {params.cta.sizing.vol_target_ann:.0%}、OI_Rev 目标 {params.oi.sizing.vol_target_ann:.0%}）"
        if params.s_vol_source == "pillar" and params.oi is not None else ""
    )
    regime = (
        f"；外部体制叠加 {rg.REGIME_CODE[params.regime_scale_mode]}（目标 "
        f"{'、'.join(REGIME_TARGET_LABELS[target] for target in params.regime_targets)} 的新开仓目标权重 × m_t；{rg.REGIME_RULE}）"
        if params.regime_scale_mode != rg.REGIME_OFF else ""
    )
    barbell = "".join(f"；{rg.BARBELL_RULE[switch]}" + (f"（阈值 {params.oi_dvol_gate_min_pct:g}）" if switch == rg.OI_DVOL_GATE else "") for switch in params.barbell_components())
    return (
        f"统一账户：{cta_line}（Top {params.cta.universe.top_n}，上市满 {params.cta.universe.min_list_bars // 24} 天，"
        f"总杠杆上限 {params.cta.sizing.max_gross_leverage:g}×{cta_note}）+ 期现套利（Top {params.carry.universe.top_n}，"
        f"最多 {rules.max_positions} 对 × {rules.pair_spot_weight:.0%}，现货上限 {rules.max_total_spot_weight:.0%}{pricing}）+ {oi_line}；"
        f"账户级永续名义上限 {params.carry.account.max_futures_leverage:g}×，保证金率 < {params.carry.account.margin_ratio_floor:.0%} 减半 Carry"
        f"{parity}{regime}{barbell}"
    )


# --------------------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriLevel:
    """某一档费率下的一遍三支柱统一账户完整回放及其绩效指标。"""

    cost_perp_one_way: float  # 三条腿共用的永续单边费率（常规调仓）
    tag: str  # ``"stress"``（四档成本）或 ``"maker"``（小资金 Maker 专项档）
    result: tp.TriPillarResult
    metrics: dict[str, Any]

    def row(self) -> dict[str, Any]:
        """成本档一行：费率 + 绩效指标 + 三条腿的已平仓笔数。"""
        result = self.result
        return {
            "cost_one_way": self.cost_perp_one_way, "fee_spot_one_way": result.carry_cost.spot_one_way,
            "fee_taker_one_way": result.cta_fee_taker, "tag": self.tag,
            **{key: self.metrics.get(key) for key in cm.PERFORMANCE_KEYS},
            "n_trades_cta": cp.closed_trades(result.cta_result.trades).height,
            "n_trades_carry": lv.closed_trades(result.carry_result.trades).height,
            "n_trades_oi_rev": ov.closed_trades(result.oi_result.trades).height if result.oi_result is not None else 0,
        }


def run_tri_level(
    cta_inputs: cp.CtaInputs, params: TriParams, carry_inputs: lv.CarryInputs, carry_cost: cb.CarryCost, oi_inputs: ov.OiInputs | None = None,
    *, cta_cost: float, cta_fee_taker: float | None = None, oi_cost: float | None = None, oi_fee_taker: float | None = None,
    tag: str = "stress", regime_overlay: rg.RegimeOverlay | None = None,
) -> TriLevel:
    """用给定费率跑一遍三支柱统一账户回放并计算绩效指标。"""
    carry_params = params.carry
    result = tp.run_tri_pillar(
        cta_inputs, params.cta, carry_inputs, carry_params, carry_cost, oi_inputs, params.oi, cta_cost=cta_cost, cta_fee_taker=cta_fee_taker,
        oi_cost=oi_cost, oi_fee_taker=oi_fee_taker, s_vol_source=params.s_vol_source, regime_overlay=regime_overlay,
    )
    metrics = cm.evaluate(
        result.timestamps, result.equity, cta_inputs.btc_ret, initial_equity=carry_params.account.initial_equity,
        periods_per_year=carry_params.periods_per_year,
    )
    return TriLevel(cta_cost, tag, result, metrics)


def run_tri_levels(
    cta_inputs: cp.CtaInputs, params: TriParams, carry_inputs: lv.CarryInputs, oi_inputs: ov.OiInputs | None = None,
    *, regime_overlay: rg.RegimeOverlay | None = None,
) -> tuple[dict[float, TriLevel], TriLevel | None]:
    """四档成本各跑一遍完整回放，外加（配置了的话）小资金 Maker 专项档。"""
    cost = params.carry.cost
    levels = {
        level: run_tri_level(cta_inputs, params, carry_inputs, cost.at(level), oi_inputs, cta_cost=level, oi_cost=level, regime_overlay=regime_overlay)
        for level in cost.all_levels
    }
    maker_cost, maker_cta = cost.maker_cost, params.cta_maker_cost
    maker = None
    if maker_cost is not None and maker_cta is not None:
        maker = run_tri_level(
            cta_inputs, params, carry_inputs, maker_cost, oi_inputs, cta_cost=maker_cta.fee_one_way, cta_fee_taker=maker_cta.fee_taker_one_way,
            oi_cost=maker_cta.fee_one_way, oi_fee_taker=maker_cta.fee_taker_one_way, tag="maker", regime_overlay=regime_overlay,
        )
    return levels, maker


def build_regime_overlay(params: TriParams, bars: Any, *, smoke: bool = False) -> tuple[rg.RegimeOverlay | None, dict[str, Any]]:
    """阶段二十四 Track 2：解析叠加开关 → ``(RegimeOverlay, 市场面板登记)``；关闭时 ``(None, {})``。

    正式运行只读 :func:`src.portfolio.regime.load_market_panel`（读入前硬断言封存）；冒烟用合成市场级面板。
    乘数序列的起点与小时数取自回放窗口的 1H K 线数组（与三条腿的窗口完全一致）。"""
    components = params.barbell_components()
    if params.regime_scale_mode == rg.REGIME_OFF and not components:
        return None, {}
    if smoke:
        market = rg.synthetic_market(bars.start, bars.n_hours, seed=params.seed) if (params.regime_scale_mode != rg.REGIME_OFF or components) else None
        batch3 = rg.synthetic_batch3_market(bars.start, bars.n_hours, seed=params.seed) if rg.TRADFI_GUARD in components else None
        registry: dict[str, Any] = {"source": "synthetic", "sha256": None, "size": None}
        batch3_registry: dict[str, Any] = {"source": "synthetic", "sha256": None, "size": None}
    else:
        market = None
        registry = {}
        batch3_registry = {}
        if params.regime_scale_mode != rg.REGIME_OFF or any(switch != rg.TRADFI_GUARD for switch in components):
            market = rg.load_market_panel(params.regime_market_panel)
            registry = {"source": repo_path_text(params.regime_market_panel), **rg.file_identity(params.regime_market_panel)}
        batch3 = None
        if rg.TRADFI_GUARD in components:
            batch3 = rg.load_batch3_panel(params.batch3_market_panel)
            batch3_registry = {"source": repo_path_text(params.batch3_market_panel), **rg.file_identity(params.batch3_market_panel)}
    scale: rg.RegimeScale | None = None
    if params.regime_scale_mode != rg.REGIME_OFF:
        assert market is not None
        scale = rg.regime_scale(market, params.regime_scale_mode, start=bars.start, n_hours=bars.n_hours)
    targets = {REGIME_TARGET_PILLARS[target] for target in params.regime_targets}
    series: dict[str, list[np.ndarray]] = {}
    if scale is not None:  # 阶段二十四 Track 2：同一条乘数序列命中每个目标支柱
        for pillar in sorted(targets):
            series.setdefault(pillar, []).append(scale.multipliers)
    scales: dict[str, rg.RegimeScale] = {}
    for switch in components:  # 阶段二十九 Track 3：每个开关一条序列，命中登记的目标支柱
        table = batch3 if switch == rg.TRADFI_GUARD else market
        assert table is not None
        scales[switch] = rg.barbell_scale(table, switch, start=bars.start, n_hours=bars.n_hours, gate_min_pct=params.oi_dvol_gate_min_pct)
        for pillar in rg.BARBELL_TARGETS[switch]:
            targets.add(pillar)
            series.setdefault(pillar, []).append(scales[switch].multipliers)
    pillar_multipliers = {pillar: np.prod(np.vstack(stack), axis=0) for pillar, stack in series.items()} if components else None
    representative = scale if scale is not None else next(iter(scales.values()))  # 轴核对 / 既有统计用：阶段二十四的序列优先，否则第一个开关的序列
    overlay = rg.RegimeOverlay(
        scale=representative, targets=tuple(sorted(targets)), pillar_multipliers=pillar_multipliers, components=components, component_scales=scales or None
    )
    if components:
        registry = {**registry, "batch3_panel": batch3_registry if rg.TRADFI_GUARD in components else None, "components": {switch: rg.BARBELL_RULE[switch] for switch in components}}
    return overlay, registry


def regime_summary_block(
    params: TriParams, levels: dict[float, TriLevel], overlay: rg.RegimeOverlay | None, registry: dict[str, Any], *, bar_hours: int = 4
) -> dict[str, Any] | None:
    """叠加打开时的汇总登记（``summary.json`` 的 ``regime_overlay`` 键；关闭时 ``None`` = 不出现这个键）。

    统计只读：样本外窗口内全部 4H 决策小时上的系数均值 / 分位 / 贴上下限占比 / 中性得分占比，以及基准档账本里
    被乘数缩放过的新开仓指令数（两条腿各自的引擎只读计数）。"""
    if overlay is None:
        return None
    base = levels[params.carry.cost.fee_perp_one_way]
    timestamps = base.result.timestamps
    if timestamps.len() and timestamps.len() == overlay.scale.n_hours:
        mask = (
            (timestamps >= params.carry.oos_start) & (timestamps <= params.carry.oos_end) & (timestamps.dt.hour() % bar_hours == 0)
        ).to_numpy()
    else:  # 空账本的退化情形：按整段窗口的决策小时兜底
        mask = np.zeros(overlay.scale.n_hours, dtype=bool)
    scaled = {
        "cta": getattr(base.result.cta_result, "regime_scaled_entries", None),
        "oi": getattr(base.result.oi_result, "regime_scaled_entries", None) if base.result.oi_result is not None else None,
    }
    block: dict[str, Any] = {
        "mode": params.regime_scale_mode,
        "code": rg.REGIME_CODE.get(params.regime_scale_mode),
        "targets": sorted(overlay.targets) if overlay.components else list(params.regime_targets),
        "market_panel": {key: value for key, value in registry.items() if key not in ("batch3_panel", "components")},
        "window": rg.decision_stats(overlay.scale, mask),
        "n_scaled_entries": scaled,
    }
    if overlay.components:  # 阶段二十九 Track 3：逐开关的登记（决策小时上的系数统计、被拦下的新开仓候选数、命中的支柱）
        scales = overlay.component_scales or {}
        block["barbell"] = {
            switch: {
                "rule": rg.BARBELL_RULE[switch],
                "pillars": list(rg.BARBELL_TARGETS[switch]),
                **({"threshold": params.oi_dvol_gate_min_pct} if switch == rg.OI_DVOL_GATE else {}),
                "window": rg.decision_stats(scales[switch], mask),
            }
            for switch in overlay.components
        }
        block["barbell"]["n_blocked_zero"] = {
            "cta": getattr(base.result.cta_result, "regime_blocked_entries", None),
            "oi": getattr(base.result.oi_result, "regime_blocked_entries", None) if base.result.oi_result is not None else None,
        }
        block["batch3_panel"] = registry.get("batch3_panel")
    return block


def build_summary(
    params: TriParams, cta_inputs: cp.CtaInputs, carry_inputs: lv.CarryInputs, levels: dict[float, TriLevel], data_info: dict[str, Any],
    elapsed_sec: float, oi_inputs: ov.OiInputs | None = None, maker: TriLevel | None = None, listing: pl.DataFrame | None = None,
    *, regime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容；报告与对比脚本都从它取数）。

    ``regime`` 是阶段二十四 Track 2 的叠加登记块（:func:`regime_summary_block`）；``None`` = 关闭（缺省，
    ``summary.json`` 不出现 ``regime_overlay`` 键，与阶段六 ~ 二十三逐字节相同）。"""
    base = levels[params.carry.cost.fee_perp_one_way]
    result = base.result
    ledger, cta_res, carry_res, oi_res = result.ledger, result.cta_result, result.carry_result, result.oi_result
    assert cta_res is not None
    initial = params.carry.account.initial_equity
    n_days = int(base.metrics["n_days"])
    cta_stats = cp.trade_statistics(
        cta_res.trades, cta_res.ledger, n_months=params.n_months, n_days=n_days, initial_equity=initial,
        max_alloc_gross_leverage=cta_res.max_alloc_gross_leverage, n_expired_opens=cta_res.n_expired_opens,
    )
    carry_stats = lv.carry_statistics(carry_res.trades, ledger, n_months=params.n_months, initial_equity=initial)
    account = lv.account_statistics(ledger, carry_res.counts)
    account.update(
        max_cta_gross_leverage=cr.finite(ledger["cta_gross_leverage"].max()),
        avg_cta_gross_leverage=cr.finite(ledger["cta_gross_leverage"].mean()),
        max_oi_gross_leverage=cr.finite(ledger["oi_gross_leverage"].max()),
        avg_oi_gross_leverage=cr.finite(ledger["oi_gross_leverage"].mean()),
        max_attribution_error=tp.account_check(ledger, initial_equity=initial)["max_attribution_error"],
    )
    attribution = tp.pillar_attribution(ledger, initial_equity=initial)
    correlation = tp.pillar_correlation(result.timestamps, result.equity, ledger, initial_equity=initial)
    yearly = yearly_table(result, initial_equity=initial)
    sharpe, drawdown = base.metrics["sharpe"], base.metrics["max_drawdown"]
    acceptance = {
        "sharpe_ge_1.5": bool(sharpe is not None and sharpe >= SHARPE_FLOOR),
        "max_drawdown_within_20pct": bool(drawdown is not None and drawdown >= MAX_DRAWDOWN_FLOOR),
    }
    acceptance["passed"] = acceptance["sharpe_ge_1.5"] and acceptance["max_drawdown_within_20pct"]
    cta_sizes = pl.Series([len(group) for group in cta_inputs.members.values()], dtype=pl.Int32) if cta_inputs.members else pl.Series([], dtype=pl.Int32)
    carry_sizes = pl.Series([len(group) for group in carry_inputs.pools.values()], dtype=pl.Int32)
    oi_sizes = [len(group) for group in oi_inputs.pools.values()] if oi_inputs is not None else []
    concentration_oi = None
    if oi_res is not None:
        oi_stats = ov.trade_statistics(oi_res.trades, oi_res.ledger, n_months=params.n_months, initial_equity=initial, result=oi_res)
        oi_legs = ov.leg_breakdown(oi_res.trades)
        if params.audit_concentration:
            concentration_oi = ov.concentration_audit(oi_res.trades, listing=listing)
    else:
        oi_stats, oi_legs = dict.fromkeys(ov.TRADE_KEYS), {key: dict.fromkeys(ov.LEG_KEYS) for key in ("all", "long", "short")}
    summary: dict[str, Any] = {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": bool(data_info["smoke"]),
        "data": data_info,
        "window": {
            "panel_start": params.carry.panel_start.isoformat(), "panel_end": params.carry.panel_end.isoformat(),
            "oos_start": params.carry.oos_start.isoformat(), "oos_end": params.carry.oos_end.isoformat(),
            "n_hours": int(result.timestamps.len()), "n_days": n_days, "n_months": params.n_months,
            "n_cta_pool_symbols": int(cta_inputs.pools["symbol"].n_unique()) if cta_inputs.pools.height else 0,
            "cta_pool_size_min": int(cta_sizes.min()) if len(cta_sizes) else 0,
            "n_carry_pairs_traded": carry_inputs.n_pairs_traded,
            "carry_pool_size_min": int(carry_sizes.min()) if len(carry_sizes) else 0,
            "carry_pool_size_max": int(carry_sizes.max()) if len(carry_sizes) else 0,
            "n_oi_pool_symbols": oi_inputs.n_symbols if oi_inputs is not None else 0,
            "oi_pool_size_min": min(oi_sizes) if oi_sizes else 0,
            "oi_pool_size_max": max(oi_sizes) if oi_sizes else 0,
            "oi_leg_enabled": oi_res is not None,
        },
        "config_line": config_line(params),
        **({"regime_overlay": regime} if regime is not None else {}),  # 阶段二十四 Track 2：叠加打开时才有这个键
        "cost": {
            "fee_perp_one_way": params.carry.cost.fee_perp_one_way,
            "fee_spot_one_way": params.carry.cost.at(params.carry.cost.fee_perp_one_way).spot_one_way,
            "stress_levels": list(params.carry.cost.stress_levels),
            "all_levels": list(params.carry.cost.all_levels),
            "maker": None if params.carry.cost.maker is None else asdict(params.carry.cost.maker),
        },
        "metrics": {key: base.metrics.get(key) for key in cm.PERFORMANCE_KEYS},
        "stress": [levels[level].row() for level in sorted(levels)],
        "maker_stress": None if maker is None else maker.row(),
        "pillars": {**attribution, "correlation": correlation},
        "trades": {
            "cta": {key: cta_stats.get(key) for key in CTA_TRADE_KEYS}, "carry": {key: carry_stats.get(key) for key in lv.TRADE_KEYS},
            OI: {key: oi_stats.get(key) for key in ov.TRADE_KEYS},
        },
        "exits": {OI: ov.exit_breakdown(oi_res.trades)} if oi_res is not None else {OI: []},
        "legs": {OI: {label: {key: leg.get(key) for key in ov.LEG_KEYS} for label, leg in oi_legs.items()}},
        "pnl": {
            "cta": {key: cta_stats.get(key) for key in ("sum_price_pnl", "sum_funding_pnl", "sum_fees", "sum_net_pnl", "open_net_pnl_end")},
            "carry": {key: lv.pnl_breakdown(carry_res.trades).get(key) for key in lv.PNL_KEYS},
            OI: {key: ov.pnl_breakdown(oi_res.trades).get(key) for key in ov.PNL_KEYS} if oi_res is not None else dict.fromkeys(ov.PNL_KEYS),
        },
        "cta_legs": cp.leg_breakdown(cta_res.trades),
        "leverage": {OI: ov.leverage_statistics(oi_res)} if oi_res is not None else {OI: dict.fromkeys(ov.LEVERAGE_KEYS)},
        "account": {key: account.get(key) for key in ACCOUNT_KEYS},
        "counts": {
            "cta": dict(getattr(cta_res, "counts", None) or {}), "carry": dict(carry_res.counts),
            OI: dict(oi_res.counts) if oi_res is not None else {},
        },
        "phase5": cp.phase5_summary(params.cta, cta_res) if params.cta.rules.mode == "continuous" else None,
        "yearly": yearly,
        "cta_symbols": cp.symbol_contributions(cta_res.trades),
        "carry_symbols": lv.symbol_contributions(carry_res.trades),
        "oi_symbols": ov.symbol_contributions(oi_res.trades) if oi_res is not None else [],
        "cta_pools": cp.pool_history(cta_inputs.pools),
        "carry_pools": lv.pool_history(carry_inputs.universes, params.carry.universe.top_n),
        "oi_pools": ov.pool_history(oi_inputs.universes, params.oi.universe.top_n) if oi_inputs is not None and params.oi is not None else [],
        "oi_universe_reasons": ov.universe_reasons(oi_inputs.universes) if oi_inputs is not None else {},
        "acceptance": acceptance,
        "gates": {"gate_3": acceptance["passed"]},
        "elapsed_sec": elapsed_sec,
    }
    if params.audit_concentration:
        summary["concentration"] = {
            "cta": cp.concentration_audit(cta_res.trades, listing=listing),
            "carry": lv.concentration_audit(carry_res.trades, "perp_symbol", listing=None if listing is None else listing.rename({"symbol": "perp_symbol"})),
            OI: concentration_oi,
        }
    if params.s_vol_source == "pillar":  # 阶段七的独立波动率定仓（未启用时键集不变）：各腿的 s_vol 统计与三条腿的波动贡献
        assert oi_res is not None
        summary["vol_parity"] = tp.vol_parity_block(
            ledger, s_vol_source=params.s_vol_source, initial_equity=initial,
            cta={"history": cta_res.vol_history, "sizing": params.cta.sizing, "avg_weight": cta_stats.get("avg_weight")},
            oi={"history": oi_res.vol_history, "sizing": params.oi.sizing, "avg_weight": oi_stats.get("avg_weight")},
        )
    if cta_res.short_gate is not None:  # 阶段七的大盘门控做空（未开启时键集不变）
        summary["short_gate"] = cta_res.short_gate
    if cp.spot_used(params.cta):  # 阶段八：CTA 腿的现货主动订单流诊断（腿没启用现货开关时键集不变）
        summary["spot_flow"] = cp.spot_flow_audit(
            cta_res.trades, cta_inputs, params.cta, n_blocked_spot=int((getattr(cta_res, "entry_counts", None) or {}).get("n_blocked_spot", 0)),
        )
    if oi_res is not None and oi_inputs is not None and params.oi is not None:
        if ov.timing_used(params.oi):  # 阶段八：OI 腿的纯大盘择时诊断
            summary["oi_timing"] = ov.timing_audit(oi_res.trades, oi_res, params.oi.rules)
        if ov.spot_used(params.oi):  # 阶段八：OI 腿的现货承接过滤诊断
            summary["oi_spot_absorb"] = ov.spot_absorb_audit(oi_res, oi_inputs)
    return summary


def yearly_table(result: tp.TriPillarResult, *, initial_equity: float) -> list[dict[str, Any]]:
    """分年度：净值倍数 + 三支柱各自的贡献（各支柱当年损益 / 年初总权益，三者之和 = 倍数 − 1）+ 当年的相关系数矩阵。"""
    dates, daily = cm.daily_equity(result.timestamps, result.equity)
    labels = {row["year"]: row for row in cm.yearly_multiples(dates, daily, initial_equity=initial_equity)}
    correlation = tp.pillar_correlation(result.timestamps, result.equity, result.ledger, initial_equity=initial_equity)
    by_year = {row["year"]: row for row in correlation["by_year"]}
    rows: list[dict[str, Any]] = []
    for row in tp.yearly_pillars(result.timestamps, result.ledger, initial_equity=initial_equity):
        base = labels.get(row["year"], {})
        rows.append({
            "period": base.get("period", str(row["year"])), "year": row["year"], "n_days": base.get("n_days"), "nav": row["nav"],
            "cta_contribution": row["cta_contribution"], "carry_contribution": row["carry_contribution"],
            "oi_contribution": row["oi_contribution"], "start_date": row["start_date"], "end_date": row["end_date"],
            "correlation": by_year.get(row["year"], {}),
        })
    return rows


def _write_summary_files(folder: Path, params: TriParams, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    resolved = {"cta": _resolved(params.cta), "carry": lv.resolved_params(params.carry)}
    if params.oi is not None:  # 与单支柱 OI 报告同一规则：阶段八的可选字段未启用时不写
        resolved[OI] = ov.resolved_params(params.oi)
    if params.s_vol_source != tp.S_VOL_SOURCES[0]:  # 阶段七的独立波动率定仓写进快照；缺省的 account 模式不写
        resolved["portfolio"] = {"s_vol_source": params.s_vol_source}
    if params.regime_scale_mode != rg.REGIME_OFF:  # 阶段二十四 Track 2 的叠加写进快照；关闭时不写（键集与阶段六 ~ 二十三相同）
        resolved["portfolio"] = {
            **resolved.get("portfolio", {}),
            "regime_scale_mode": params.regime_scale_mode,
            "regime_targets": list(params.regime_targets),
            "regime_market_panel": repo_path_text(params.regime_market_panel),
        }
    if params.barbell_components():  # 阶段二十九 Track 3 的开关写进快照；全关时不写（键集与此前相同）
        resolved["portfolio"] = {
            **resolved.get("portfolio", {}),
            "cta_inverse_r_scale": params.cta_inverse_r_scale,
            "oi_dvol_gate_min_pct": params.oi_dvol_gate_min_pct,
            "tradfi_guard": params.tradfi_guard,
            "batch3_market_panel": repo_path_text(params.batch3_market_panel) if params.tradfi_guard else None,
        }
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数（cta / carry / oi_rev 三段分别经各分支的解析器校验）",
        "config": cr.yamlable(cfg),
        "resolved": resolved,
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(cr.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary, params), encoding="utf-8")


def _resolved(params: cp.CtaParams) -> dict[str, Any]:
    """CTA 腿的解析后参数（与单支柱 CTA 报告的快照同一规则：阶段五 / 七的可选字段未启用时不写）。"""
    return cr.yamlable(cp.prune_optional(cr.yamlable(asdict(params))))


def save_outputs(
    params: TriParams, summary: dict[str, Any], cfg: dict[str, Any], levels: dict[float, TriLevel], cta_inputs: cp.CtaInputs,
    carry_inputs: lv.CarryInputs, oi_inputs: ov.OiInputs | None = None, maker: TriLevel | None = None,
) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    base = levels[params.carry.cost.fee_perp_one_way]
    cta_res, carry_res, oi_res = base.result.cta_result, base.result.carry_result, base.result.oi_result
    out_dir = params.output_dir / params.run_id
    _write_summary_files(out_dir, params, summary, cfg)
    base.result.ledger.write_csv(out_dir / "hourly_ledger.csv")
    timestamps = base.result.timestamps
    nav = pl.DataFrame({"date": cm.daily_equity(timestamps, base.result.equity)[0]})
    for level in sorted(levels):
        nav = nav.with_columns(pl.Series(f"portfolio_{level:.4f}", cm.daily_equity(timestamps, levels[level].result.equity)[1]))
    if maker is not None:
        nav = nav.with_columns(pl.Series("portfolio_maker", cm.daily_equity(timestamps, maker.result.equity)[1]))
    nav.write_csv(out_dir / "daily_nav.csv")
    assert cta_res is not None
    cta_res.trades.write_csv(out_dir / "cta_trades.csv")
    cta_res.stops.write_csv(out_dir / "cta_stop_history.csv")
    if cta_res.fills is not None and cta_res.fills.height:
        cta_res.fills.write_csv(out_dir / "cta_fills.csv")
    carry_res.trades.write_csv(out_dir / "carry_trades.csv")
    carry_res.fills.write_csv(out_dir / "carry_fills.csv")
    cta_inputs.pools.write_csv(out_dir / "cta_monthly_pools.csv")
    carry_inputs.universes.write_csv(out_dir / "carry_monthly_pools.csv")
    if oi_res is not None:
        oi_res.trades.write_csv(out_dir / "oi_trades.csv")
        oi_res.vol_history.write_csv(out_dir / "oi_vol_scale_history.csv")
    if params.s_vol_source == "pillar":  # 阶段七：CTA 腿的 s_vol 历史也落盘，与 oi_vol_scale_history.csv 一起备查
        cta_res.vol_history.write_csv(out_dir / "cta_vol_scale_history.csv")
    if oi_inputs is not None:
        oi_inputs.universes.write_csv(out_dir / "oi_monthly_pools.csv")
    return out_dir


def save_report(params: TriParams, summary: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库；缺省 ``reports/portfolio/<run_id>/``），返回该目录。"""
    folder = params.reports_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    return folder


def spot_legs(params: TriParams) -> tuple[bool, bool]:
    """(CTA 腿, OI 腿) 是否启用了阶段八的现货开关（都没启用时不读现货、不传 ``spot``，行为与阶段六 / 七相同）。"""
    return cp.spot_used(params.cta), params.oi is not None and ov.spot_used(params.oi)


def prepare_oi_leg(
    perp: pl.DataFrame, metrics: pl.DataFrame | None, params: TriParams, *, console: Console | None = None, spot: pl.DataFrame | None = None
) -> ov.OiInputs | None:
    """OI 腿的币池 / 信号 / 行情（配置里没有 ``oi_rev`` 段即 ``None``）；``spot`` 是阶段八的现货面板（``require_spot_absorb`` 用）。"""
    if params.oi is None:
        return None
    if metrics is None:
        raise RuntimeError("配置里有 oi_rev 段，但没有 metrics 面板（data.metrics_panel_dir）")
    return ov.prepare_oi_inputs(perp, metrics, params.oi, console=console, spot=spot)


def run_phase6_tri_pillar(
    cfg: dict[str, Any],
    *,
    perp: pl.DataFrame | None = None,
    spot: pl.DataFrame | None = None,
    metrics: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    run_id: str | None = None,
    console: Console | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/portfolio/*.yaml`` 读出的配置。
        perp / spot / metrics: 直接给入永续 / 现货 / metrics 面板（测试用）；缺省从 ``data.*_panel_dir`` 读取。
        smoke: 冒烟模式——用合成行情跑通全流程，样本外窗口取预热之后的区间。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入
            ``reports/portfolio/<run_id>/``（随代码入库），冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        console: rich 输出对象；缺省新建。
        write_report: 是否把运行汇总写入 ``reports/``（命令行 ``--no-reports`` 关闭）。
    """
    con = console or cr.make_console()
    started = time.perf_counter()
    params = load_tri_params(cfg, run_id=run_id)
    cta_spot: pl.DataFrame | None = None  # 阶段八：CTA / OI 腿各自的现货面板（腿没启用现货开关时保持 None）
    oi_spot: pl.DataFrame | None = None
    if smoke:
        if perp is None or spot is None:
            perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
            perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
            spot = spot.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
        if params.oi is not None and metrics is None:
            metrics = make_synthetic_metrics(perp, seed=params.seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
        first, last = perp["timestamp"].min(), perp["timestamp"].max()
        warm = timedelta(days=params.carry.smoke_warmup_days)
        params = replace(
            params,
            cta=replace(params.cta, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
            carry=replace(params.carry, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
            oi=None if params.oi is None else replace(params.oi, panel_start=first, panel_end=last, oos_start=first + warm, oos_end=last),
        )
        cta_on, oi_on = spot_legs(params)
        if cta_on or oi_on:  # 阶段八：合成现货补上主动买入成交额后交给启用了现货开关的腿
            leg_spot = synthetic_leg_spot(spot, seed=params.seed)
            cta_spot, oi_spot = (leg_spot if cta_on else None), (leg_spot if oi_on else None)
    elif perp is None or spot is None:
        con.print("[1/6] 读取永续与现货面板 ...")
        perp = read_panel(params.cta.panel_dir, start=params.cta.panel_start, end=params.cta.panel_end)
        spot = read_spot_panel(params.carry.spot_panel_dir, start=params.cta.panel_start, end=params.cta.panel_end, columns=lv.SPOT_COLUMNS)
        if params.oi is not None:
            con.print("      读取 metrics 面板 ...")
            metrics = read_metrics_panel(params.oi.metrics_panel_dir, start=params.oi.panel_start, end=params.oi.panel_end, columns=METRICS_COLUMNS)
    if not smoke:  # 阶段八：只有启用了现货开关的腿才读现货面板，且用该分支自己的读取逻辑（Carry 的读取器不取主动买入成交额）
        cta_on, oi_on = spot_legs(params)
        if cta_on:
            con.print("      读取现货面板（CTA 腿的现货开关）...")
            cta_spot = cu.read_spot_panel(params.cta.spot_panel_dir, start=params.cta.panel_start, end=params.cta.panel_end)
        if oi_on:
            assert params.oi is not None
            con.print("      读取现货面板（OI 反转腿的现货承接）...")
            oi_spot = ou.read_spot_panel(params.oi.spot_panel_dir, start=params.oi.panel_start, end=params.oi.panel_end)
    if perp is None or spot is None:
        raise RuntimeError("永续面板与现货面板都必须给出")
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    if not (first <= params.carry.oos_start and last >= params.carry.oos_end):
        raise RuntimeError(
            f"永续面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {params.carry.oos_start:%Y-%m-%d %H:%M} ~ {params.carry.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    if metrics is not None:
        m_first, m_last = metrics["timestamp"].min(), metrics["timestamp"].max()
        if not (m_first <= params.carry.oos_start and m_last >= params.carry.oos_end):
            raise RuntimeError(
                f"metrics 面板时间范围 {m_first:%Y-%m-%d %H:%M} ~ {m_last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
                f"（请先执行 scripts/build_metrics.py --ingest）"
            )
    data_info = {
        "smoke": smoke,
        "source": "synthetic" if smoke else str(params.cta.panel_dir),
        "n_perp_rows": int(perp.height),
        "n_perp_symbols": int(perp["symbol"].n_unique()),
        "n_spot_rows": int(spot.height),
        "n_spot_symbols": int(spot["spot_symbol"].n_unique()),
        "n_metrics_rows": int(metrics.height) if metrics is not None else 0,
        "n_metrics_symbols": int(metrics["symbol"].n_unique()) if metrics is not None else 0,
        "start": first.isoformat(),
        "end": last.isoformat(),
    }
    con.print(
        f"[1/6] 面板就绪：永续 {data_info['n_perp_rows']:,} 行 / {data_info['n_perp_symbols']} 个合约，"
        f"现货 {data_info['n_spot_rows']:,} 行 / {data_info['n_spot_symbols']} 个现货对，"
        f"metrics {data_info['n_metrics_rows']:,} 行 / {data_info['n_metrics_symbols']} 个合约，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成行情）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print(f"[2/6] CTA 腿：月度 Top {params.cta.universe.top_n} 币池、{params.cta.signals.bar_hours}H 信号 ...")
    cta_inputs = cp.prepare_cta_inputs(perp, params.cta, console=con, spot=cta_spot)
    con.print(f"[3/6] Carry 腿：月度 Top {params.carry.universe.top_n} 套利池（{params.n_months} 次月初刷新）...")
    carry_inputs = lv.prepare_carry_inputs(perp, spot, params.carry, console=con)
    oi_inputs = None
    if params.oi is not None:
        con.print(f"[3/6] OI 反转腿：月度 Top {params.oi.universe.top_n} 币池、{params.oi.signals.bar_hours}H 信号 ...")
        oi_inputs = prepare_oi_leg(perp, metrics, params, console=con, spot=oi_spot)
    tiers = len(params.carry.cost.all_levels) + (1 if params.cta_maker_cost is not None else 0)
    con.print(f"[4/6] 统一账户逐小时联合回放 × {tiers} 档费率（{params.carry.oos_start:%Y-%m-%d} ~ {params.carry.oos_end:%Y-%m-%d}）...")
    overlay, regime_registry = build_regime_overlay(params, carry_inputs.bars, smoke=smoke)  # 阶段二十四 Track 2（关闭时 None）
    if overlay is not None:
        if params.regime_scale_mode != rg.REGIME_OFF:
            con.print(
                f"      外部体制叠加 {rg.REGIME_CODE[params.regime_scale_mode]}：目标 {'、'.join(params.regime_targets)}"
                f"（市场面板 {params.regime_market_panel.name}）"
            )
        for switch in overlay.components:  # 阶段二十九 Track 3
            con.print(f"      体制开关 {switch}：{rg.BARBELL_RULE[switch]}（目标 {'、'.join(rg.BARBELL_TARGETS[switch])}）")
    levels, maker = run_tri_levels(cta_inputs, params, carry_inputs, oi_inputs, regime_overlay=overlay)
    con.print("[5/6] 汇总完成")
    listing = cp.listing_table(perp) if params.audit_concentration else None
    summary = build_summary(
        params, cta_inputs, carry_inputs, levels, data_info, time.perf_counter() - started, oi_inputs, maker, listing,
        regime=regime_summary_block(params, levels, overlay, regime_registry, bar_hours=params.cta.signals.bar_hours),
    )
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    con.print("[6/6] 报告完成")
    for table in cr.rich_tables(report_sections(summary, params)):
        con.print(table)
    if save:
        out_dir = save_outputs(params, summary, cfg, levels, cta_inputs, carry_inputs, oi_inputs, maker)
        report_dir = None if smoke or not write_report else save_report(params, summary, cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        summary["output_dir"] = str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = str(report_dir)
    return summary


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _passed(flag: bool) -> str:
    return "通过" if flag else "未通过"


def _pair(name: str, value: Any, digits: int = 4, *, pct: bool = False) -> tuple[str, str]:
    """``(项目, 取值)``；字符串与整数原样输出。"""
    if isinstance(value, str):
        return name, value
    if isinstance(value, int):
        return name, f"{value:d}"
    return name, cr.fmt(value, digits, pct=pct)


def _pair_rows(pairs: list[tuple[str, Any, bool]]) -> tuple[tuple[str, ...], ...]:
    return tuple(_pair(name, value, 2 if pct else 4, pct=pct) for name, value, pct in pairs)


def _tiny(value: Any) -> str:
    """浮点舍入量级的恒等式误差：科学计数法。"""
    return "-" if value is None else f"{float(value):.1e}"


def _rho(value: Any) -> str:
    return cr.fmt(value, 3)


def _matrix_cells(matrix: list[list[Any]] | None, labels: list[str]) -> tuple[tuple[str, ...], ...]:
    """相关系数矩阵的行：行标签 + 各列。"""
    return tuple((label, *(_rho(cell) for cell in row)) for label, row in zip(labels, matrix, strict=False)) if matrix else tuple()


def report_sections(summary: dict[str, Any], params: TriParams) -> tuple[cr.Section, ...]:
    """运行汇总的各小节（终端表格与 Markdown 报告共用）。"""
    m, account, pillars = summary["metrics"], summary["account"], summary["pillars"]
    corr = pillars["correlation"]
    oi_on = summary["window"]["oi_leg_enabled"]
    legs, pnl_oi, t_oi, lev_oi = summary["legs"][OI], summary["pnl"][OI], summary["trades"][OI], summary["leverage"][OI]
    performance = cr.Section(
        "样本外表现（统一账户，基准成本档 + 真实资金费率）",
        ("总收益", "年化", "年化波动", "夏普", "索提诺", "最大回撤", "小时级最大回撤", "Calmar", "日胜率", "realized BTC beta",
         "BTC 日收益相关系数", "交易日数"),
        ((
            cr.fmt(m["total_return"], 2, pct=True), cr.fmt(m["ann_return"], 2, pct=True), cr.fmt(m["ann_vol"], 2, pct=True),
            cr.fmt(m["sharpe"], 2), cr.fmt(m["sortino"], 2), cr.fmt(m["max_drawdown"], 2, pct=True),
            cr.fmt(m["max_drawdown_hourly"], 2, pct=True), cr.fmt(m["calmar"], 2), cr.fmt(m["win_rate"], 1, pct=True),
            cr.fmt(m["realized_btc_beta"], 3), cr.fmt(m["btc_daily_return_correlation"], 3), str(m["n_days"]),
        ),),
        note="绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时权益计算（含初始权益点）。",
    )
    stress_rows = [stress_row(row) for row in summary["stress"]]
    if summary.get("maker_stress"):
        stress_rows.append(stress_row(summary["maker_stress"], label="Maker"))
    stress = cr.Section(
        "费率压力测试（三条腿共用的永续单边 / Carry 现货单边；各档均已扣除真实资金费率）",
        ("档位", "永续单边", "Carry 现货单边", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "CTA 已平仓", "Carry 已平仓", "OI_Rev 已平仓"),
        tuple(stress_rows),
        note=(
            "四档成本：Carry 现货单边 = 1.25 × 永续单边，CTA 与 OI_Rev 单边 = 永续单边。每一档都独立重跑完整账本。"
            "Maker 专项档：常规调仓永续 0.03% / Carry 现货 0.075%，紧急平仓（CTA 与 OI_Rev 的止损、缺线强平、期现脱锚、保证金减半）"
            "永续 0.08% / 现货 0.10%。"
        ),
    )
    pillar_rows = [
        ("全期净损益", cr.fmt(pillars["total_pnl"], 2, pct=True)),
        ("CTA 累计损益（占全期净损益）", f"{cr.fmt(pillars['cta_pnl'], 2, pct=True)}（{cr.fmt(pillars['cta_share_of_pnl'], 1, pct=True)}）"),
        ("Carry 累计损益（占全期净损益）", f"{cr.fmt(pillars['carry_pnl'], 2, pct=True)}（{cr.fmt(pillars['carry_share_of_pnl'], 1, pct=True)}）"),
        ("OI_Rev 累计损益（占全期净损益）", f"{cr.fmt(pillars['oi_pnl'], 2, pct=True)}（{cr.fmt(pillars['oi_share_of_pnl'], 1, pct=True)}）"),
        (
            "CTA：已实现价格损益 / 资金费率收支 / 费用",
            f"{cr.fmt(pillars['cta_sum_realized_pnl'], 2, pct=True)} / {cr.fmt(pillars['cta_sum_funding_pnl'], 2, pct=True)} / "
            f"{cr.fmt(pillars['cta_sum_fees'], 2, pct=True)}",
        ),
        (
            "Carry：基差损益 / 资金费率收入 / 四腿费用",
            f"{cr.fmt(pillars['carry_sum_basis_pnl'], 2, pct=True)} / {cr.fmt(pillars['carry_sum_funding_pnl'], 2, pct=True)} / "
            f"{cr.fmt(pillars['carry_sum_fees_spot'] + pillars['carry_sum_fees_perp'], 2, pct=True)}",
        ),
        (
            "OI_Rev：价格损益 / 资金费率收支 / 费用",
            f"{cr.fmt(pillars['oi_sum_realized_pnl'], 2, pct=True)} / {cr.fmt(pillars['oi_sum_funding_pnl'], 2, pct=True)} / "
            f"{cr.fmt(pillars['oi_sum_fees'], 2, pct=True)}",
        ),
        ("全账户资金费率净收入 / 全部手续费", f"{cr.fmt(pillars['funding_net_total'], 2, pct=True)} / {cr.fmt(pillars['fees_total'], 2, pct=True)}"),
        ("三支柱同日都亏损的天数占比", cr.fmt(corr.get("all_negative_share"), 1, pct=True)),
        ("归因恒等式最大误差（equity − E0 − CTA − Carry − OI_Rev）", _tiny(account["max_attribution_error"])),
    ]
    pillar_section = cr.Section(
        "三支柱收益归因（基准成本档，初始净值单位）", ("项目", "取值"), tuple(pillar_rows),
        note=(
            "各支柱累计损益 = 已实现损益 − 费用 + 资金费率收支 + 期末浮动。日收益 = 该支柱当日损益 / 前一日收盘总权益。"
            "OI 反转腿未挂载时（双支柱配置）这一支柱各格为 0，账户与阶段五的双支柱逐位相同。"
        ),
    )
    matrix_section = cr.Section(
        "三支柱日收益相关系数矩阵（全样本，基准成本档）",
        ("", *corr["labels"]),  # 首列是行标签
        _matrix_cells(corr.get("matrix"), corr["labels"]),
        note=(
            "日收益 = 该支柱当日损益 / 前一日收盘总权益。某一支柱在窗口内没有盈亏（方差为 0）时它与别人的相关系数记 -。"
        ),
    )
    account_section = cr.Section(
        "账户与保证金（基准成本档）", ("项目", "取值"),
        _pair_rows([
            ("全程最低期货保证金率", account["min_margin_ratio"], False),
            ("平均期货保证金率（有永续仓位的小时）", account["avg_margin_ratio"], False),
            ("保证金警戒的小时数", account["margin_guard_hours"], False),
            ("全程 Carry 配对减半次数", account["n_halvings"], False),
            ("平均 / 最高现货占用率", f"{cr.fmt(account['avg_spot_utilization'], 2, pct=True)} / {cr.fmt(account['max_spot_utilization'], 2, pct=True)}", False),
            ("CTA 名义杠杆：最高 / 平均", f"{cr.fmt(account['max_cta_gross_leverage'], 4)} / {cr.fmt(account['avg_cta_gross_leverage'], 4)}", False),
            ("OI_Rev 名义杠杆：最高 / 平均", f"{cr.fmt(account['max_oi_gross_leverage'], 4)} / {cr.fmt(account['avg_oi_gross_leverage'], 4)}", False),
            ("全账户永续名义杠杆最高", account["max_perp_gross_leverage"], False),
            ("最低期货保证金权益", account["min_futures_equity"], False),
            ("最低总权益", account["min_equity"], False),
            ("资产负债表恒等式最大误差", _tiny(account["max_balance_sheet_error"]), False),
        ]),
        note=(
            "期货保证金率 = Futures_Equity / Perp_Gross_Notional（Futures_Equity = USDT_Cash + 全部永续浮盈，现货市值不计入；"
            "名义是 Carry 空头 + CTA + OI_Rev 的合计）；盘后低于 30% 时下一小时开盘把全部 Carry 配对减半，CTA 与 OI_Rev 不因此减仓。"
            "全账户永续名义杠杆 / 总权益，决策时点上限 2.2×。"
        ),
    )
    yearly = cr.Section(
        "分年度净值倍数与三支柱贡献（基准成本档）",
        ("区间", "天数", "净值倍数", "CTA 贡献", "Carry 贡献", "OI_Rev 贡献", "ρ(CTA, Carry)", "ρ(CTA, OI_Rev)", "ρ(Carry, OI_Rev)", "起始日", "截止日"),
        (
            *(
                (
                    row["period"], str(row["n_days"]), f"{row['nav']:.4f}x", cr.fmt(row["cta_contribution"], 2, pct=True),
                    cr.fmt(row["carry_contribution"], 2, pct=True), cr.fmt(row["oi_contribution"], 2, pct=True),
                    _rho(row["correlation"].get("pairs", {}).get("cta|carry")), _rho(row["correlation"].get("pairs", {}).get("cta|oi")),
                    _rho(row["correlation"].get("pairs", {}).get("carry|oi")), row["start_date"], row["end_date"],
                )
                for row in summary["yearly"]
            ),
            (
                "全期", str(m["n_days"]), f"{1.0 + (m['total_return'] or 0.0):.4f}x", cr.fmt(pillars["cta_pnl"], 2, pct=True),
                cr.fmt(pillars["carry_pnl"], 2, pct=True), cr.fmt(pillars["oi_pnl"], 2, pct=True), "-", "-", "-",
                summary["yearly"][0]["start_date"] if summary["yearly"] else "-", summary["yearly"][-1]["end_date"] if summary["yearly"] else "-",
            ),
        ),
        note="贡献 = 该支柱当年损益 / 年初总权益，三者之和 = 当年净值倍数 − 1；全期行是初始净值单位。ρ 是当年日收益的相关系数。",
    )
    tc, tv = summary["trades"]["cta"], summary["trades"]["carry"]
    trades = cr.Section(
        "三条腿的交易统计（基准成本档）",
        ("项目", "CTA 腿", "Carry 腿", "OI_Rev 腿"),
        (
            ("已平仓笔数 / 配对段数", str(tc["n_trades"]), str(tv["n_trades"]), str(t_oi["n_trades"])),
            ("期末未平仓", str(tc["n_open_end"]), str(tv["n_open_end"]), str(t_oi["n_open_end"])),
            ("胜率", cr.fmt(tc["win_rate"], 2, pct=True), cr.fmt(tv["win_rate"], 2, pct=True), cr.fmt(t_oi["win_rate"], 2, pct=True)),
            ("盈亏比（总盈利 ÷ 总亏损绝对值）", cr.fmt(tc["profit_factor"], 2), "-", cr.fmt(t_oi["profit_factor"], 2)),
            ("平均持仓小时", cr.fmt(tc["avg_holding_hours"], 1), cr.fmt(tv["avg_holding_hours"], 1), cr.fmt(t_oi["avg_holding_hours"], 1)),
            ("止损（灾难止损）/ 缺线强平离场", f"{tc['n_exit_stop']} / {tc['n_exit_stale']}", f"{tv['n_exit_stale']}（期现脱锚 {tv['n_exit_basis']}）",
             f"{t_oi['n_exit_stop']} / {t_oi['n_exit_stale']}"),
            ("信号类常规离场", str(tc["n_exit_decay"]), str(tv["n_exit_signal"]), f"止盈 {t_oi['n_exit_tp']} / 时间止损 {t_oi['n_exit_time']}"),
            ("平均单币（配对 / 单笔）权重", cr.fmt(tc["avg_weight"], 2, pct=True), cr.fmt(tv["avg_weight"], 2, pct=True), cr.fmt(t_oi["avg_weight"], 2, pct=True)),
            ("月均单边换手", cr.fmt(tc["monthly_one_way_turnover"], 2, pct=True), cr.fmt(tv["monthly_one_way_turnover"], 2, pct=True),
             cr.fmt(t_oi["monthly_one_way_turnover"], 2, pct=True)),
            ("CTA：作废的开仓指令", str(tc["n_expired_opens"]), "-", "-"),
            ("Carry：保证金减半次数", "-", str(tv["n_halvings"]), "-"),
        ),
        note="各腿只计已平仓记录。",
    )
    sections = [performance, stress, pillar_section, matrix_section, account_section, yearly, trades]
    if summary.get("vol_parity"):  # 阶段七的独立波动率定仓（未启用时小节与顺序都不变）
        sections.insert(5, vol_parity_section(summary["vol_parity"]))
        sections.append(cta_legs_section(summary))
    if oi_on:
        exits = summary["exits"][OI]
        sections.append(cr.Section(
            "OI 反转腿：离场方式与多空分腿（基准成本档，已平仓）",
            ("项目", "笔数", "占比", "胜率", "盈亏比", "价格损益", "资金费率收支", "手续费", "净损益"),
            (
                *[
                    (
                        f"离场 · {row['label']}", str(row["n"]), f"{row['share']:.1%}", cr.fmt(row["win_rate"], 2, pct=True), "-",
                        "-", "-", "-", cr.fmt(row["sum_net_pnl"], 2, pct=True),
                    )
                    for row in exits
                ],
                *[
                    (
                        f"分腿 · {label}", str(legs[key]["n_trades"]), "-", cr.fmt(legs[key]["win_rate"], 2, pct=True),
                        cr.fmt(legs[key]["profit_factor"], 2), cr.fmt(legs[key]["sum_price_pnl"], 2, pct=True),
                        cr.fmt(legs[key]["sum_funding_pnl"], 2, pct=True), cr.fmt(legs[key]["sum_fees"], 2, pct=True),
                        cr.fmt(legs[key]["sum_net_pnl"], 2, pct=True),
                    )
                    for label, key in (("多头腿（机制 A 爆仓出清）", "long"), ("空头腿（机制 B 拥挤过热）", "short"))
                ],
            ),
            note=(
                f"OI_Rev 已平仓累计净损益 {cr.fmt(pnl_oi['sum_net_pnl'], 2, pct=True)}；有新开仓的决策点名义杠杆最大值 "
                f"{cr.fmt(lev_oi['max_alloc_gross_leverage'], 4)}，盯市最高 {cr.fmt(lev_oi['max_mtm_gross_leverage'], 4)}，"
                f"作废的开仓指令 {lev_oi['n_expired_opens']} 条。"
            ),
        ))
    if summary.get("concentration"):
        sections.append(cp.concentration_section(summary["concentration"]["cta"]))
        sections.append(lv.concentration_section(summary["concentration"]["carry"], "配对"))
        if summary["concentration"].get(OI) is not None:
            sections.append(ov.concentration_section(summary["concentration"][OI]))
    if summary.get("phase5"):
        sections.append(cp.phase5_section(summary["phase5"]))
    if summary.get("spot_flow"):  # 阶段八的可选小节（对应的腿启用了现货开关 / 纯大盘择时才出现，沿用各单支柱报告的小节）
        sections.append(cp.spot_flow_section(summary["spot_flow"], params.cta))
    if summary.get("oi_timing"):
        sections.append(ov.timing_section(summary["oi_timing"]))
    if summary.get("oi_spot_absorb") and params.oi is not None:
        sections.append(ov.spot_absorb_section(summary["oi_spot_absorb"], params.oi))
    acceptance = summary["acceptance"]
    spec = "docs/PHASE7_RISK_PARITY_SPEC.md 验收门槛" if summary.get("vol_parity") else "docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节"
    sections.append(cr.Section(
        f"Gate 3 正式判定（基准成本档，{spec}）",
        ("门槛", "结果", "备注"),
        (
            (f"3 年样本外净夏普 ≥ {SHARPE_FLOOR:g}", _passed(acceptance["sharpe_ge_1.5"]), f"净夏普 {cr.fmt(m['sharpe'], 2)}"),
            (
                f"最大回撤 ≤ {abs(MAX_DRAWDOWN_FLOOR):.0%}", _passed(acceptance["max_drawdown_within_20pct"]),
                f"最大回撤 {cr.fmt(m['max_drawdown'], 2, pct=True)}",
            ),
            ("Gate 3（上两项同时满足）", _passed(acceptance["passed"]), "基准成本档：永续 0.08% / 现货 0.10%"),
        ),
    ))
    return tuple(sections)


def vol_parity_section(block: dict[str, Any]) -> cr.Section:
    """各支柱独立波动率定仓的诊断（阶段七，``portfolio.s_vol_source = "pillar"`` 才出现）。"""
    cta, oi, carry = block["cta"], block["oi"], block["carry"]

    def pair(value: Any, digits: int = 4, *, pct: bool = False) -> str:
        return cr.fmt(value, digits, pct=pct)

    return cr.Section(
        "各支柱独立波动率定仓诊断（基准成本档，docs/PHASE7_RISK_PARITY_SPEC.md 2.3）",
        ("项目", "CTA 腿", "OI_Rev 腿", "Carry 腿"),
        (
            ("目标年化波动 / 回看完整日数", f"{cta['vol_target_ann']:.0%} / {cta['vol_lookback_days']} 天", f"{oi['vol_target_ann']:.0%} / {oi['vol_lookback_days']} 天", "不做波动率定仓"),
            ("缩放因子 s_vol：决策点数 / 其中预热期", f"{cta['n_decisions']} / {cta['n_decisions_warmup']}", f"{oi['n_decisions']} / {oi['n_decisions_warmup']}", "-"),
            ("s_vol：平均（预热期之后）", pair(cta["avg_scale_warm"]), pair(oi["avg_scale_warm"]), "-"),
            ("s_vol：最小 / 最大", f"{pair(cta['min_scale'])} / {pair(cta['max_scale'])}", f"{pair(oi['min_scale'])} / {pair(oi['max_scale'])}", "-"),
            ("已实现年化波动：预热期后各决策点的平均", pair(cta["avg_realized_vol_ann"], 2, pct=True), pair(oi["avg_realized_vol_ann"], 2, pct=True), "-"),
            ("已平仓平均权重", pair(cta["avg_weight"], 2, pct=True), pair(oi["avg_weight"], 2, pct=True), "-"),
            ("自身归因日收益的年化波动", pair(cta["ann_vol"], 2, pct=True), pair(oi["ann_vol"], 2, pct=True), pair(carry["ann_vol"], 2, pct=True)),
            (
                "波动贡献占比 cov(r_p, r_total) / var(r_total)",
                pair(cta["vol_contribution"], 2, pct=True), pair(oi["vol_contribution"], 2, pct=True), pair(carry["vol_contribution"], 2, pct=True),
            ),
        ),
        note=(
            "各腿的 s_vol 只用本支柱自身归因日收益（当日损益 / 前一日收盘总权益）的最近 N 个完整日，公式与单支柱引擎相同；"
            "预热期 = 完整日不足 vol_min_days，此时 s_vol 取 1。波动贡献占比的三项之和为 1，已计入支柱之间的相关。"
        ),
    )


def cta_legs_section(summary: dict[str, Any]) -> cr.Section:
    """CTA 腿的多空分腿与大盘门控诊断（阶段七的三支柱报告；关闭做空时空头腿各格为 0 / -，门控未开启时没有门控三行）。"""
    legs, gate = summary["cta_legs"], summary.get("short_gate")
    rows = [
        (
            label, str(leg["n_trades"]), cr.fmt(leg["win_rate"], 2, pct=True), cr.fmt(leg["sum_price_pnl"], 2, pct=True),
            cr.fmt(leg["sum_funding_pnl"], 2, pct=True), cr.fmt(leg["sum_fees"], 2, pct=True), cr.fmt(leg["sum_net_pnl"], 2, pct=True),
            cr.fmt(leg["avg_holding_hours"], 1), cr.fmt(leg["avg_weight"], 2, pct=True),
        )
        for label, leg in (("分腿 · 多头腿", legs["long"]), ("分腿 · 空头腿", legs["short"]))
    ]
    if gate is not None:
        below = gate["n_below"] / gate["n_decisions"] if gate["n_decisions"] else None
        rows += [
            ("门控 · 慢速 EMA 的 4H 柱数", str(gate["ema_bars"]), "-", "-", "-", "-", "-", "-", "-"),
            ("门控 · 4H 决策点：总数 / BTC 收在 EMA 下方", f"{gate['n_decisions']} / {gate['n_below']}（{cr.fmt(below, 2, pct=True)}）",
             "-", "-", "-", "-", "-", "-", "-"),
            ("门控 · BTC 当根缺失或均线在预热期的决策点", str(gate["n_missing"]), "-", "-", "-", "-", "-", "-", "-"),
            ("门控 · 被拦下的空头候选开仓数", str(gate["n_blocked"]), "-", "-", "-", "-", "-", "-", "-"),
        ]
    return cr.Section(
        "CTA 腿多空分腿与大盘门控（基准成本档，已平仓）",
        ("项目", "笔数", "胜率", "价格损益", "资金费率收支", "手续费", "净损益", "平均持仓小时", "平均单币权重"),
        tuple(rows),
        note=(
            "只计已平仓的记录，单位为初始净值。大盘门控只在刚闭合的 4H 柱上 BTC 收盘低于其慢速 EMA 时才允许新开空单；"
            "已持有的空单不因 BTC 重新站上均线而强平，多单逻辑不变。"
            if gate is not None
            else "只计已平仓的记录，单位为初始净值。"
        ),
    )


def stress_row(row: dict[str, Any], label: str | None = None) -> tuple[str, ...]:
    """成本档一行的表格单元（末三列是三条腿各自的已平仓笔数）。"""
    return (
        label or f"{row['cost_one_way']:.4%}", cr.fmt(row["cost_one_way"], 4, pct=True), cr.fmt(row["fee_spot_one_way"], 4, pct=True),
        cr.fmt(row["total_return"], 2, pct=True), cr.fmt(row["ann_return"], 2, pct=True), cr.fmt(row["ann_vol"], 2, pct=True),
        cr.fmt(row["sharpe"], 2), cr.fmt(row["max_drawdown"], 2, pct=True), cr.fmt(row["calmar"], 2),
        str(row["n_trades_cta"]), str(row["n_trades_carry"]), str(row["n_trades_oi_rev"]),
    )


def _clock(iso: str) -> str:
    """ISO 时间串 → ``YYYY-MM-DD HH:MM``。"""
    return iso[:16].replace("T", " ")


def summary_markdown(summary: dict[str, Any], params: TriParams) -> str:
    data = summary["data"]
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data_line = (
            f"`{data['source']}`，永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，"
            f"现货 {data['n_spot_rows']:,} 行 / {data['n_spot_symbols']} 个现货对，"
            f"metrics {data['n_metrics_rows']:,} 行 / {data['n_metrics_symbols']} 个合约"
        )
    window = summary["window"]
    phase7 = bool(summary.get("vol_parity"))
    header = [
        f"# {params.run_name} — {'阶段七风险平价' if phase7 else '阶段六'}统一账户三支柱组合样本外报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 面板读取：{_clock(window['panel_start'])} ~ {_clock(window['panel_end'])} UTC；样本外窗口：{_clock(window['oos_start'])} ~ "
        f"{_clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_months']} 次月初币池刷新）。样本外起点之前的数据只作预热",
        f"- 规则：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_perp_one_way']:.3%}（三条腿共用的常规调仓档）/ Carry 现货单边 "
        f"{summary['cost']['fee_spot_one_way']:.3%}（压力测试永续 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}）+ 真实资金费率",
    ]
    if note := research_window_note(summary):
        header.insert(5, f"- 窗口性质：{note}")  # 紧跟「面板读取 / 样本外窗口」一行
    if summary.get("vol_parity"):
        header.append(
            f"- 阶段七独立波动率定仓：CTA 与 OI_Rev 各按自身归因日收益计算 s_vol（目标波动 "
            f"{summary['vol_parity']['cta']['vol_target_ann']:.0%} / {summary['vol_parity']['oi']['vol_target_ann']:.0%}），公式与单支柱引擎相同"
        )
    if summary.get("maker_stress"):
        row = summary["maker_stress"]
        header.append(
            f"- 小资金 Maker 调仓专项档：常规调仓永续 {row['cost_one_way']:.3%} / Carry 现货 {row['fee_spot_one_way']:.3%}，"
            f"紧急平仓永续 {row['fee_taker_one_way']:.3%}（另跑一条完整账本）"
        )
    return cr.markdown_report(header, report_sections(summary, params))


__all__ = [
    "ACCOUNT_KEYS", "CTA_SECTION_KEYS", "CARRY_SECTION_KEYS", "DATA_KEYS", "OI", "OI_SECTION_KEYS", "PORTFOLIO_KEYS", "REGIME_MODES",
    "REGIME_TARGETS", "REPORT_FILES", "TOP_KEYS", "TriLevel", "TriParams", "build_regime_overlay", "build_summary", "config_line",
    "cta_legs_section", "load_tri_params", "prepare_oi_leg", "regime_summary_block", "report_sections", "run_phase6_tri_pillar",
    "run_tri_level", "run_tri_levels", "save_outputs", "save_report", "spot_legs", "stress_row", "summary_markdown",
    "vol_parity_section", "yearly_table",
]
