"""【联合统一账户层 · 阶段十二-A · 端到端编排】规则三支柱的输入 + 复用的 ``A3`` 样本外预测 → 四支柱统一账户逐小时联合回放
（5 档成本 × 各集成组）→ 双冲击压力重放 → 四腿归因、相关性与 ``2.2×`` 约束诊断 → 指标与报告
（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1 节；任务书 docs/TASK_BRIEF_PHASE12A.md）。

脚本入口见 ``scripts/run_phase12a_quad.py``。全部口径来自锁定配置 ``configs/joint/*.yaml``（常数即规格书事前锁定的值），
本模块不提供任何调参入口；每场正式实验只跑一次。

配置
----
一份联合配置 = ``T3_ASVOL`` 的三支柱配置（``run / data / portfolio / cta / carry / oi_rev / cost`` 七段，原样交给
:func:`src.portfolio.tri_pipeline.load_tri_params`` 校验）+ 一段 ``ai:``：

* ``ai.enabled: false``（``Q0``）：不挂 AI 腿，账户与 ``T3_ASVOL`` 逐小时逐位相同——零回归自检；
* ``ai.enabled: true``（``Q1 / Q2``）：``ai`` 段的其余键就是一份独立 AI 线的配置（``run / data / universe / folds / window /
  model / trading / cost / diagnostics``，交给 :func:`src.indep_ai.pipeline.load_params`` 校验），其中 ``data / universe / folds /
  window / model / seeds`` 六段与预测源逐键一致，交易规则只改风险预算；``ai.reuse_preds`` 列出本地预测源目录。

AI 腿的预测只读复用本地已校验的样本外预测（两道闸与阶段十一的 ``--reuse-preds`` 完全相同：六段配置逐键一致、预测文件完整），
再按 ``run.ensemble_groups`` 做原始预测等权平均；冒烟模式没有本地预测，改在合成面板上把配置里的模型各训一遍（2 折 × 各种子）。

只读压力重放（不改正式账本，基准成本档，每个集成组各完整重放一遍）
--------------------------------------------------------------------
* **AI 强制空仓**：``ai_flat_windows``（含两端的自然日，只能由命令行传入，配置里没有对应的键）内 AI 腿每个决策点全部持仓平掉、
  不建任何新仓，窗口之外一切照旧；其余三条腿的规则与风险预算不变，仓位随账户权益自然变化；
* **OI 事件屏蔽**：``T3_ASVOL`` 自身前 2 大 OI 事件——正式模式读阶段十一已公布的
  ``reports/portfolio/phase11_t3_asvol_audit/t3_asvol_audit.json``，冒烟模式在进程内由不挂 AI 腿的基准档重放归组；屏蔽沿用
  ``audit_p0`` 的 P0-02 工具（零遗漏断言：被屏蔽时段内不得有任何 OI_Rev 开仓）；
* **双冲击**：两者同时生效。每次重放后都断言逐小时账务恒等式成立、AI 强制空仓窗口内没有任何开仓 / 反手成交。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：各集成组各成本档的逐小时账本、三条规则腿的逐笔记录与成交明细、AI 腿的成交明细与资金费过滤
  事件、压力重放的账本与逐笔记录、币池截面；
* ``reports/joint/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
import yaml
from rich.console import Console

from ..carry import backtester as cb
from ..carry import metrics as cm
from ..carry import pipeline as lv
from ..carry import report as cr
from ..carry.spot_data import SMOKE_HOURS, make_synthetic_markets, read_spot_panel
from ..config import REPO_ROOT, parse_utc, repo_path_text
from ..cta import pipeline as cp
from ..data.panel_builder import read_panel
from ..indep_ai import backtester as bt
from ..indep_ai import pipeline as ai
from ..indep_ai import universe as un
from ..oi_rev import pipeline as ov
from ..oi_rev.metrics_data import METRICS_COLUMNS, make_synthetic_metrics, read_metrics_panel
from ..portfolio import audit_p0 as a0
from ..portfolio import audit_p11 as a11
from ..portfolio import tri_pillar as tp
from ..portfolio import regime as rg
from ..portfolio import tri_pipeline as tq
from . import quad_p24 as q24
from . import quad_p27 as q27
from . import quad_pillar as qp
from . import report as qr

SHARPE_FLOOR = 1.5  # Gate 3（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 1.1：与组合层阶段六的门槛相同）
MAX_DRAWDOWN_FLOOR = -0.20
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
STAGE = "阶段十二-A 统一账户四支柱联合回放"
STAGE_P12B = "阶段十二-B 统一账户四支柱联合回放（实盘风控补丁 / 延迟压测 / 早期历史盲测）"  # run_id 形如 p12b_* 的运行
STAGE_P14 = "阶段十四-G2 统一账户纯规则同风控对照"  # run_id 形如 p14_* 的运行（只改报告抬头的阶段标注）
STAGE_P24 = "阶段二十四 联合统一账户 Q_v2（纯开发窗；AI 腿规则对接 / 组级预测尾部子窗闸 / 跨支柱内部轧差 / 触价 Maker 撮合模型）"
STAGE_P25 = "阶段二十五 正交新支柱扩张与多支柱联合统一账户 Q_v3"  # run_id 形如 p25_* 的运行（前缀优先于开关标签）
STAGE_P26 = ai.STAGE_P26  # run_id 形如 p26_* 的运行记阶段二十六（docs/PHASE26_REGISTER.md 口径 K26-16：前缀优先于开关标签）
STAGE_P27 = ai.STAGE_P27  # run_id 形如 p27_* 的运行记阶段二十七（docs/PHASE27_REGISTER.md 口径 K27-14：前缀优先于开关标签）
STAGE_P28 = ai.STAGE_P28  # run_id 形如 p28_* 的运行记阶段二十八（docs/PHASE28_REGISTER.md 口径 K28-16：前缀优先于开关标签）
STAGE_P29 = ai.STAGE_P29  # run_id 形如 p29_* 的运行记阶段二十九（docs/PHASE29_REGISTER.md 口径 K29-22：前缀优先于开关标签）
STAGE_P30 = ai.STAGE_P30  # run_id 形如 p30_* 的运行记阶段三十（docs/PHASE30_REGISTER.md 口径 K30-14：前缀优先于开关标签）
GROUP_MODE_SMOKE = "in_process_smoke"  # 冒烟模式没有可核对的本地预测源：组级模式在冒烟里退回进程内训练（闸门由单测直接核对）
EARLY_BLIND_WINDOW_KIND: dict[str, str] = {  # 阶段十二-B 的早期历史盲测窗（2021-02-01 ~ 2022-10-31）在报告抬头用的窗口性质（阶段十四的纯规则同风控对照沿用）
    "label": "早期历史盲测窗（阶段十二-B 主计分窗，已检视）",
    "note": (
        "早期历史盲测窗（阶段十二-B 的主计分窗 2021-02-01 00:00 ~ 2022-10-31 23:00 UTC，回放到 2022-11-30；"
        "该窗已被阶段十二-B 检视，本场的纯规则同风控对照只是开发期对照，不构成验收）。"
    ),
    "gate_note": "早期历史盲测窗（已检视）上的研究对照，不构成验收；本场只是纯规则同风控对照。",
}
T3_ASVOL = a11.T3_ASVOL  # 规则三腿的来源实验（p9_ctrl_t3_acct_svol）
TRI_KEYS: tuple[str, ...] = ("run", "data", "portfolio", "cta", "carry", "oi_rev", "cost")  # 联合配置里属于三支柱的七段
AI_SECTION_KEYS: tuple[str, ...] = (
    "enabled", "reuse_preds", "execution_delay_hours",  # ai 段里阶段十二-A / 十二-B 新增的三个键；其余键是一份独立 AI 线配置
    "group_preds_mode", "reuse_preds_sha256",  # 阶段二十四 Track 3：组级预测的尾部子窗闸（口径 K18）与钉在配置里的三份组级文件 SHA-256
)
GUARD_KEYS: tuple[str, ...] = ("margin_guard_mode", "deleverage_trigger_leverage", "deleverage_target_leverage")  # carry.account 段里由联合层自己解析的三个键
AI_CONFIG_KEYS: frozenset[str] = frozenset({"run", "data", "universe", "folds", "window", "model", "trading", "cost", "diagnostics"})
XAI_SECTION_KEYS: tuple[str, ...] = (  # extra_ai_legs 条目里编排层自己的六个键；其余键是一份独立 AI 线配置（与主 ai 段同一组段名）
    "name", "reuse_preds", "group_preds_mode", "reuse_preds_sha256", "budget",
    "shared_universe",  # 阶段二十六（口径 K26-13）：缺省 / false = 扩展腿的币池必须与主腿不同；true = 允许同币池，但该腿的 window.hold_hours 必须不同
)
XAI_BUDGET_BASE: tuple[float, ...] = (0.15, 0.15, 1.00, 0.20, 0.15)  # budget "M x" ↔ 五个预算键 = M × 这组基准（1.00x 的取值）
XAI_MAX_LEGS = 2  # 除主 AI 腿外最多再挂 2 条扩展腿
AI_BUDGET_KEYS: tuple[str, ...] = (  # AI 腿的风险预算（汇总里如实登记取值）：规格书 1.1 表里 Q1 的 0.60× 只改前四个键
    "target_vol_ann", "max_single_weight", "max_gross_leverage", "net_exposure_cap",  # portfolio_vol_target_ann 不在表里，Q1 / Q2 都沿用 A3 的 0.15
    "portfolio_vol_target_ann",
)
RULE_ONLY = "rule"  # 不挂 AI 腿时（Q0）汇总里唯一的「重复单元」代号
LEVEL_METRICS: tuple[str, ...] = ("total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar", "win_rate")
GATE_METRICS: tuple[str, ...] = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "total_return", "calmar")
SCENARIO_LABELS: dict[str, str] = {
    "ai_flat": "只屏蔽 AI 腿（强制空仓窗口）", "oi_top2": "只屏蔽 T3_ASVOL 自身前 2 大 OI 事件", "both": "同时屏蔽两者",
}


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QuadParams:
    """一份联合配置解析后的参数：规则三支柱（与 ``T3_ASVOL`` 同一套解析）+ AI 腿（``None`` = ``ai.enabled: false``）。"""

    tri: tq.TriParams
    ai: ai.AiParams | None
    reuse_preds: tuple[Path, ...]
    cfg_ai: dict[str, Any]  # ai 段的原始配置（写快照用）
    guard: qp.MarginGuard | None = None  # 阶段十二-B：margin_guard_mode: all_perp_deleverage 时的盘后保证金警戒；None = 原规则
    execution_delay_hours: int = 0  # 阶段十二-B：AI 腿排队指令最早在「决策时刻 + N 小时」成交；0 = 原规则
    panel_variant: str | None = None  # 阶段十二-B 修订 3：规则三腿读的面板是 AI 腿预测源面板的一份数据修订变体时的说明；None = 同一份面板
    # 阶段二十四 Track 3（全部默认关闭）：
    group_preds: bool = False  # ai.group_preds_mode：按源折号直接读 predictions_g1/g2/g3.parquet 的尾部子窗（口径 K18）
    reuse_preds_sha256: dict[str, str] | None = None  # ai.reuse_preds_sha256：{组代号: 期望的 SHA-256}；None = 只登记不核对
    internal_netting: bool = False  # carry.account.internal_netting：跨支柱内部轧差（规格书第 5.1 节 B）
    maker_fill_model: str = qp.MAKER_IDEAL  # cost.maker_fill_model：maker 档的撮合模型（ideal / bar_touch_fallback）
    # 阶段二十七 Track 3（默认关闭）：统一保证金现货质押折算比例，只读情景参考专用（0.0 = Classic 分离钱包）
    spot_collateral_ratio: float = 0.0
    # 阶段二十五（全部默认关闭）：扩展 AI 腿（顶层键 extra_ai_legs 缺省 / 空列表 = 阶段二十四逐位相同）
    extra_ai: tuple[tuple[str, ai.AiParams], ...] = ()  # (名字, 该腿解析后的 AI 配置)
    extra_sources: tuple[Path, ...] = ()  # 每条扩展腿的预测源目录（各恰好一个）
    extra_cfg: tuple[dict[str, Any], ...] = ()  # 每条扩展腿的原始配置段（写快照用）
    extra_budget: tuple[str, ...] = ()  # 每条扩展腿的预算标签（"0.60x"，与 trading 段五个预算键互相核对）
    extra_sha256: tuple[dict[str, str], ...] = ()  # 每条扩展腿钉住的 {组代号: SHA-256}（缺省空 = 只登记不核对）
    # 阶段三十三（全部默认关闭 / 缺省 = 阶段三十二逐字节相同）：
    carry_enabled: bool = True  # carry.enabled：false = 跳过 Carry 全部 6 个钩子（纯永续 3 支柱 Q_v3_perp）
    smallcap_filter_profile: str | None = None  # 逐币交易所过滤器档案（规则腿只读审计 + AI 腿离散过滤器）
    vip0_maker_cost: cb.CarryCost | None = None  # cost.maker_vip0：0.02% VIP0 触价 Maker 档（额外读数）
    vip0_cta_maker_cost: cp.MakerCost | None = None

    @property
    def run_id(self) -> str:
        return self.tri.run_id

    @property
    def enabled(self) -> bool:
        return self.ai is not None

    @property
    def units(self) -> tuple[str, ...]:
        """汇总里的重复单元：挂了 AI 腿是各集成组的代号（g1 / g2 / g3），否则只有「规则三腿」一个。"""
        return self.ai.repetitions if self.ai is not None else (RULE_ONLY,)

    @property
    def stage(self) -> str:
        """汇总里的阶段名：``p25_*`` 的运行记阶段二十五（前缀优先于开关标签）；开了阶段二十四 Track 3 任一开关（组级预测尾部子窗闸 /
        跨支柱轧差 / 触价撮合模型）的运行记阶段二十四（看开关不看运行名——老配置换任何运行名重跑，阶段标注都不变）；``p12b_*`` 的运行记
        阶段十二-B，``p14_*`` 记阶段十四-G2，其余与阶段十二-A 相同。"""
        if str(self.run_id).startswith("p30_"):
            return STAGE_P30
        if str(self.run_id).startswith("p29_"):
            return STAGE_P29
        if str(self.run_id).startswith("p28_"):
            return STAGE_P28
        if str(self.run_id).startswith("p27_"):
            return STAGE_P27
        if str(self.run_id).startswith("p26_"):
            return STAGE_P26
        if str(self.run_id).startswith("p25_"):
            return STAGE_P25
        if self.group_preds or self.internal_netting or self.maker_fill_model != qp.MAKER_IDEAL:
            return STAGE_P24
        if str(self.run_id).startswith("p12b_"):
            return STAGE_P12B
        if str(self.run_id).startswith("p14_"):
            return STAGE_P14
        return STAGE


def _pop_margin_guard(cfg: dict[str, Any]) -> tuple[dict[str, Any], qp.MarginGuard | None]:
    """从 ``carry.account`` 段取出三个保证金键并由联合层自己解析（不进入 ``src/carry`` 的 ``AccountParams``）。

    返回 ``(去掉这三个键的配置副本, 警戒参数)``。``margin_guard_mode`` 缺省或为 ``carry_only`` 时警戒参数为 ``None``——代码路径与
    阶段十二-A 逐位相同；原配置字典不被改动（快照里写的仍是运行时读到的原始配置）。
    """
    out = copy.deepcopy(cfg)
    account = out.get("carry", {}).get("account") if isinstance(out.get("carry"), dict) else None
    if not isinstance(account, dict):
        return out, None
    guard = qp.MarginGuard(
        mode=str(account.get("margin_guard_mode", qp.CARRY_ONLY)),
        trigger_leverage=float(account.get("deleverage_trigger_leverage", 2.50)),
        target_leverage=float(account.get("deleverage_target_leverage", 2.00)),
    )
    for key in GUARD_KEYS:
        account.pop(key, None)
    return out, guard if guard.active else None


def _pop_carry_enabled(cfg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """阶段三十三 Track 1A：取出 ``carry.enabled``（缺省 ``true``）；原配置不被改动。"""
    out = copy.deepcopy(cfg)
    carry = out.get("carry") if isinstance(out.get("carry"), dict) else None
    raw = True
    if isinstance(carry, dict):
        raw = carry.pop("enabled", True)
    if not isinstance(raw, bool):
        raise ValueError(f"carry.enabled 只能是 true / false，得到 {raw!r}")
    return out, raw


def _pop_maker_vip0(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float] | None]:
    """阶段三十三 Track 1B（口径 K33-2）：取出可选的 ``cost.maker_vip0`` 档（缺省 None = 不跑 VIP0 读数）。"""
    out = copy.deepcopy(cfg)
    cost = out.get("cost") if isinstance(out.get("cost"), dict) else None
    raw = cost.pop("maker_vip0", None) if isinstance(cost, dict) else None
    if raw is None:
        return out, None
    if not isinstance(raw, dict):
        raise ValueError("cost.maker_vip0 必须是映射（perp_one_way / spot_one_way / perp_taker_one_way / spot_taker_one_way）")
    allowed = ("perp_one_way", "spot_one_way", "perp_taker_one_way", "spot_taker_one_way")
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(f"cost.maker_vip0 含不认识的键: {unknown}")
    values = {key: float(raw.get(key, 0.0)) for key in allowed}
    if min(values.values()) < 0.0:
        raise ValueError("cost.maker_vip0 的费率必须 >= 0")
    return out, values


def _check_keys(mapping: Any, allowed: Sequence[str], name: str) -> dict[str, Any]:
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise ValueError(f"{name} 必须是映射，得到 {type(mapping).__name__}")
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(f"{name} 含不认识的参数: {unknown}（只允许 {tuple(allowed)}）")
    return dict(mapping)


def _load_xai_entry(
    entry: Any, *, index: int, tri: tq.TriParams, variant: str | None, main: ai.AiParams, main_cfg: dict[str, Any],
) -> tuple[str, ai.AiParams, Path, dict[str, Any], str, dict[str, str]]:
    """解析 ``extra_ai_legs`` 的一个条目 → ``(名字, 该腿的 AI 配置, 预测源目录, 原始配置段, 预算标签, 钉住的组级 SHA-256)``。

    每条扩展腿的校验与主 AI 腿逐项相同（样本外窗口 / 初始净值 / 永续面板与面板读取窗口与规则三腿一致；``ensemble_groups`` 必给且与
    主腿**完全相同**——同号单元一起回放），另加：``budget`` 是 ``"<数>x"`` 形式的字符串且与该腿 trading 段五个预算键
    （= 倍数 × 1.00x 的基准 0.15 / 0.15 / 1.00 / 0.20 / 0.15，容差 1e-12）互相核对；``group_preds_mode: true`` 必须显式给出
    （正式模式强制组级预测的尾部子窗闸；冒烟模式在进程内训练，与主腿同一处理）；币池配置必须与主腿不同（每个月度币池是不同的池）——
    阶段二十六的腿键 ``shared_universe: true``（缺省不写 = 关）放行同币池，但要求该腿的 ``window.hold_hours`` 不同于主腿。
    """
    where = f"extra_ai_legs[{index}]"
    block = _check_keys(entry, (*XAI_SECTION_KEYS, *sorted(AI_CONFIG_KEYS)), f"{where} 条目")
    name = qp.check_xai_name(block.get("name"))
    sources = tuple(ai.resolve_sources(block.get("reuse_preds")))
    if len(sources) != 1:
        raise ValueError(f"{where}（{name}）的 reuse_preds 必须是恰好一个预测源目录（该运行 outputs/ 下的本地输出目录），得到 {len(sources)} 个")
    if block.get("group_preds_mode") is not True:
        raise ValueError(f"{where}（{name}）必须显式给出 group_preds_mode: true（正式模式强制组级预测的尾部子窗闸；冒烟模式退回进程内训练）")
    budget = block.get("budget")
    if not isinstance(budget, str) or not re.fullmatch(r"[0-9]+(\.[0-9]+)?x", budget):
        raise ValueError(f"{where}（{name}）的 budget 必须是 \"<数>x\" 形式的字符串（如 \"0.60x\"），得到 {budget!r}")
    pinned = block.get("reuse_preds_sha256")
    source = sources[0]
    xcfg = {key: value for key, value in block.items() if key in AI_CONFIG_KEYS}
    shared = block.get("shared_universe", False)
    if not isinstance(shared, bool):
        raise ValueError(f"{where}（{name}）的 shared_universe 只能是 true / false（缺省 = 关：币池必须与主腿不同）")
    if shared:  # 阶段二十六（口径 K26-13）：异周期共用同一个币池——只要求该腿的预测跨度不同于主腿
        mine, theirs = (xcfg.get("window") or {}).get("hold_hours"), (main_cfg.get("window") or {}).get("hold_hours")
        if mine is None or theirs is None or int(mine) == int(theirs):
            raise ValueError(f"{where}（{name}）的 shared_universe: true 要求该腿的 window.hold_hours（{mine!r}）不同于主 AI 腿（{theirs!r}）")
    elif xcfg.get("universe") == main_cfg.get("universe"):
        raise ValueError(f"{where}（{name}）的 universe 配置必须与主 AI 腿不同（扩展腿的每个月度币池是不同的池）")
    settings = ai.load_params(xcfg, run_id=f"{tri.run_id}_xai_{name}")
    multiplier = float(budget[:-1])
    for key, base in zip(AI_BUDGET_KEYS, XAI_BUDGET_BASE, strict=True):
        value = getattr(settings.rules, key)
        if value is None or not isinstance(value, (int, float)) or abs(float(value) - multiplier * base) > 1e-12:
            raise ValueError(
                f"{where}（{name}）的 budget {budget!r} 与 trading.{key} = {value!r} 不一致（{budget} 要求 {multiplier * base!r}，"
                f"即 1.00x 基准 {base!r} 的 {multiplier:g} 倍，容差 1e-12）"
            )
    for label, left, right in (
        ("样本外起点", tri.carry.oos_start, settings.folds.oos_start), ("样本外终点", tri.carry.oos_end, settings.folds.oos_end),
    ):
        if left != right:
            raise ValueError(f"扩展腿 {name} 与规则三腿的{label}必须相同：{left} vs {right}")
    if settings.rules.initial_equity != tri.carry.account.initial_equity:
        raise ValueError(f"扩展腿 {name} 与规则三腿必须共用同一个初始净值（trading.initial_equity 与 carry.account.initial_equity）")
    if settings.panel_dir != tri.carry.perp_panel_dir and not variant:
        raise ValueError(f"扩展腿 {name} 与规则三腿必须读同一份永续面板（或给出 panel_variant 说明）：{settings.panel_dir} vs {tri.carry.perp_panel_dir}")
    if settings.data_start != tri.carry.panel_start or settings.data_end != tri.carry.panel_end:
        raise ValueError(
            f"扩展腿 {name} 与规则三腿的面板读取窗口必须相同：{settings.data_start} ~ {settings.data_end} "
            f"vs {tri.carry.panel_start} ~ {tri.carry.panel_end}"
        )
    if settings.ensemble_groups is None or settings.ensemble_groups != main.ensemble_groups:
        raise ValueError(
            f"扩展腿 {name} 的 run.ensemble_groups 必须给出且与主 AI 腿完全相同（同号单元一起回放）："
            f"{settings.ensemble_groups} vs {main.ensemble_groups}"
        )
    if pinned is not None and (
        not isinstance(pinned, dict) or not pinned or set(pinned) != set(settings.repetitions)
        or any(not isinstance(rep, str) or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()) for rep, digest in pinned.items())
    ):
        raise ValueError(f"{where}（{name}）的 reuse_preds_sha256 只能是 {{组代号: 64 位十六进制 SHA-256}} 的非空映射，组代号 = {list(settings.repetitions)}")
    return name, settings, source, xcfg, budget, {rep: digest.lower() for rep, digest in (pinned or {}).items()}


def load_quad_params(cfg: dict[str, Any], *, run_id: str | None = None) -> QuadParams:
    """把一份联合配置解析成 :class:`QuadParams`：三支柱的七段与 AI 段分别交给各自的解析器校验，再核对窗口、初始净值与面板一致。

    阶段十二-B 的两个开关缺省关闭：``carry.account`` 里的三个保证金键由 :func:`_pop_margin_guard` 取出后剩下的段才交给 Carry 的
    解析器；``ai.execution_delay_hours`` 缺省 0。阶段二十五的 ``extra_ai_legs``（顶层键，缺省 / 空列表 = 阶段二十四逐位相同）
    每个条目由 :func:`_load_xai_entry` 解析校验。阶段二十七的 ``carry.account.spot_collateral_ratio``（缺省 ``0.0``）由
    :func:`src.joint.quad_p27.pop_phase27_keys` 取出后剩下的段才交给 Carry 的解析器。
    """
    top = _check_keys(cfg, (*TRI_KEYS, "ai", "panel_variant", "extra_ai_legs", "smallcap_filter_profile"), "配置顶层")
    section = _check_keys(top.get("ai"), (*AI_SECTION_KEYS, *sorted(AI_CONFIG_KEYS)), "ai 段")
    smallcap_profile = top.get("smallcap_filter_profile")
    if smallcap_profile is not None:
        from . import exchange_filters as _xf
        _xf.check_profile(smallcap_profile)
    stripped, guard = _pop_margin_guard(cfg)
    stripped, carry_enabled = _pop_carry_enabled(stripped)  # 阶段三十三 Track 1A：缺省 true = 原路径
    stripped, vip0 = _pop_maker_vip0(stripped)  # 阶段三十三 Track 1B：VIP0 0.02% Maker 档缺省 None
    stripped, netting, maker_model = q24.pop_phase24_keys(stripped)  # 阶段二十四 Track 3：两个新键缺省关闭
    stripped, spot_ratio = q27.pop_phase27_keys(stripped)  # 阶段二十七 Track 3：统一保证金参考键缺省关闭
    group_preds = section.get("group_preds_mode", False)
    if not isinstance(group_preds, bool):
        raise ValueError(f"ai.group_preds_mode 只能是 true / false，得到 {group_preds!r}")
    pinned = section.get("reuse_preds_sha256")
    if pinned is not None and (
        not group_preds or not isinstance(pinned, dict) or not pinned
        or any(
            not isinstance(rep, str) or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower())
            for rep, digest in pinned.items()
        )
    ):
        raise ValueError("ai.reuse_preds_sha256 只在 ai.group_preds_mode 打开时给出：{{组代号: 64 位十六进制 SHA-256}} 的非空映射")
    if maker_model != qp.MAKER_IDEAL and not _has_maker_tier(stripped):
        raise ValueError("cost.maker_fill_model: bar_touch_fallback 需要配置里有小资金 Maker 专项档（cost.maker）")
    tri = tq.load_tri_params({key: stripped[key] for key in TRI_KEYS if key in stripped}, run_id=run_id)
    sources = tuple(ai.resolve_sources(section.get("reuse_preds")))
    delay = section.get("execution_delay_hours", 0)
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
        raise ValueError(f"ai.execution_delay_hours 必须是非负整数，得到 {delay!r}")
    variant = top.get("panel_variant")
    if variant is not None and (not isinstance(variant, str) or not variant.strip()):
        raise ValueError("panel_variant 必须是一句非空的说明（规则三腿读的面板相对 AI 腿预测源面板差在哪里）")
    extras_cfg = top.get("extra_ai_legs", [])
    if not isinstance(extras_cfg, list) or not all(isinstance(entry, dict) for entry in extras_cfg):
        raise ValueError("extra_ai_legs 必须是条目列表（每个条目是一个映射；缺省 / 空列表 = 阶段二十四的行为）")
    if len(extras_cfg) > XAI_MAX_LEGS:
        raise ValueError(f"extra_ai_legs 最多 {XAI_MAX_LEGS} 条扩展 AI 腿，得到 {len(extras_cfg)} 条")
    if extras_cfg and not section.get("enabled", False):
        raise ValueError("extra_ai_legs 需要主 AI 腿（ai.enabled: true）：扩展腿是在主腿之上再挂的独立 AI 腿")
    if not section.get("enabled", False):
        if group_preds or pinned is not None:
            raise ValueError("ai.group_preds_mode / ai.reuse_preds_sha256 只在挂了 AI 腿（ai.enabled: true）时有意义")
        if sources:
            raise ValueError("ai.enabled 为 false 时不应给出 ai.reuse_preds（不挂 AI 腿就不需要预测源）")
        if delay:
            raise ValueError("ai.enabled 为 false 时不应给出 ai.execution_delay_hours（不挂 AI 腿就没有可以延迟的指令）")
        return QuadParams(
            tri=tri, ai=None, reuse_preds=(), cfg_ai=dict(section), guard=guard, internal_netting=netting, maker_fill_model=maker_model,
            spot_collateral_ratio=spot_ratio, carry_enabled=carry_enabled, smallcap_filter_profile=smallcap_profile,
            vip0_maker_cost=_vip0_carry_cost(vip0), vip0_cta_maker_cost=_vip0_cta_cost(vip0),
        )
    ai_cfg = {key: value for key, value in section.items() if key not in AI_SECTION_KEYS}
    if not sources:
        raise ValueError("ai.enabled 为 true 时必须给出 ai.reuse_preds（本地预测源目录，逗号分隔的列表）")
    params = ai.load_params(ai_cfg, run_id=f"{tri.run_id}_ai")
    if group_preds and len(sources) != 1:
        raise ValueError("ai.group_preds_mode 只接受一个预测源目录（ai.reuse_preds 给出该运行的本地输出目录）")
    if group_preds and pinned and set(pinned) != set(params.repetitions):
        raise ValueError(f"ai.reuse_preds_sha256 的组代号 {sorted(pinned)} 与集成组 {list(params.repetitions)} 不一致")
    for label, left, right in (
        ("样本外起点", tri.carry.oos_start, params.folds.oos_start), ("样本外终点", tri.carry.oos_end, params.folds.oos_end),
    ):
        if left != right:
            raise ValueError(f"规则三腿与 AI 腿的{label}必须相同：{left} vs {right}")
    if params.rules.initial_equity != tri.carry.account.initial_equity:
        raise ValueError("AI 腿与规则三腿必须共用同一个初始净值（trading.initial_equity 与 carry.account.initial_equity）")
    if params.panel_dir != tri.carry.perp_panel_dir and not variant:
        raise ValueError(f"AI 腿与规则三腿必须读同一份永续面板：{params.panel_dir} vs {tri.carry.perp_panel_dir}")
    if params.panel_dir != tri.carry.perp_panel_dir:
        # 阶段十二-B 修订 3：规则三腿读现有面板的一份数据修订变体，AI 腿复用的预测是在现有面板上做出的（复用的第一道闸要求 ai 段的
        # data 段与预测源逐键一致，所以它记的是预测源的面板）。AI 腿回放读的是编排层传入的、与规则三腿同一份的内存面板；预测与这份
        # 面板的决策时点 / 合约 / 折号 / 真实标签由第二道闸逐行核对，对不上即拒绝。只换 metrics 面板的变体永续面板不变，同样登记说明。
        assert variant is not None
    if params.data_start != tri.carry.panel_start or params.data_end != tri.carry.panel_end:
        raise ValueError(f"AI 腿与规则三腿的面板读取窗口必须相同：{params.data_start} ~ {params.data_end} vs {tri.carry.panel_start} ~ {tri.carry.panel_end}")
    if params.ensemble_groups is None:
        raise ValueError("联合账户的 AI 腿按集成组各出一条账本：ai.run.ensemble_groups 必须给出（如 A3 的 3 组 × 3 种子）")
    if tri.s_vol_source != tp.S_VOL_SOURCES[0]:
        raise ValueError("规则三腿的 s_vol 必须沿用 T3_ASVOL 的 portfolio.s_vol_source: account")
    if cp.spot_used(tri.cta) or tri.oi is None or ov.spot_used(tri.oi):
        raise ValueError("联合账户只支持 T3_ASVOL 的构成：挂 OI 腿，CTA 与 OI 腿的现货开关全部关闭")
    extra: list[tuple[str, ai.AiParams]] = []
    extra_sources: list[Path] = []
    extra_cfg: list[dict[str, Any]] = []
    extra_budget: list[str] = []
    extra_sha: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for index, entry in enumerate(extras_cfg):
        name, settings, source, xcfg, budget, pins = _load_xai_entry(entry, index=index, tri=tri, variant=variant, main=params, main_cfg=ai_cfg)
        if name in seen_names:
            raise ValueError(f"extra_ai_legs 的名字重复：{name!r}")
        seen_names.add(name)
        extra.append((name, settings))
        extra_sources.append(source)
        extra_cfg.append(xcfg)
        extra_budget.append(budget)
        extra_sha.append(pins)
    return QuadParams(
        tri=tri, ai=params, reuse_preds=sources, cfg_ai=dict(section), guard=guard, execution_delay_hours=delay, panel_variant=variant,
        group_preds=group_preds, reuse_preds_sha256={rep: digest.lower() for rep, digest in (pinned or {}).items()},
        internal_netting=netting, maker_fill_model=maker_model, spot_collateral_ratio=spot_ratio,
        extra_ai=tuple(extra), extra_sources=tuple(extra_sources),
        extra_cfg=tuple(extra_cfg), extra_budget=tuple(extra_budget), extra_sha256=tuple(extra_sha),
        carry_enabled=carry_enabled, smallcap_filter_profile=smallcap_profile,
        vip0_maker_cost=_vip0_carry_cost(vip0), vip0_cta_maker_cost=_vip0_cta_cost(vip0),
    )


def _vip0_carry_cost(vip0: dict[str, float] | None) -> cb.CarryCost | None:
    if vip0 is None:
        return None
    return cb.CarryCost(
        fee_perp_one_way=vip0["perp_one_way"], spot_fee_multiple=1.0, fee_perp_taker_one_way=vip0["perp_taker_one_way"],
        fee_spot_one_way=vip0["spot_one_way"], fee_spot_taker_one_way=vip0["spot_taker_one_way"],
    )


def _vip0_cta_cost(vip0: dict[str, float] | None) -> cp.MakerCost | None:
    if vip0 is None:
        return None
    return cp.MakerCost(fee_one_way=vip0["perp_one_way"], fee_taker_one_way=vip0["perp_taker_one_way"])


def _has_maker_tier(cfg: dict[str, Any]) -> bool:
    """配置里是否有小资金 Maker 专项档（三支柱的 cost.maker 或 CTA 段自己的 maker 费率）。"""
    cost = cfg.get("cost") if isinstance(cfg.get("cost"), dict) else None
    return isinstance(cost, dict) and isinstance(cost.get("maker"), dict)


def config_line(params: QuadParams) -> str:
    """报告抬头的规则摘要：规则三腿（与 T3_ASVOL 同一行）+ AI 腿的风险预算与预测来源（+ 阶段十二-B 的两个开关，开启时才写）。"""
    line = f"规则三腿（T3_ASVOL 原锁定配置）：{tq.config_line(params.tri)}"
    if params.guard is not None:
        line += (
            f"；盘后保证金警戒升级为四条永续腿等比降杠杆（盘后 Perp_Gross / Futures_Equity > {params.guard.trigger_leverage:g}× 或保证金率 < "
            f"{params.tri.carry.account.margin_ratio_floor:.0%} 时触发，减到 {params.guard.target_leverage:g}×，紧急 Taker 费率）"
        )
    carry_rules = params.tri.carry.rules
    carry_extra = ""  # 阶段二十七 Track 3：两个默认关闭的 Carry 开关只在打开时写
    if carry_rules.idle_tier:
        carry_extra += (
            f"；Carry 闲置保证金机会型副档（≥{carry_rules.idle_entry_ann_fund:.0%}，已持永续杠杆 ≤{carry_rules.idle_max_perp_leverage:.2f}× 且现货占用 < "
            f"{carry_rules.idle_max_spot_weight:.0%} 时放行，7 日离场线 {carry_rules.idle_exit_ann_fund_7d:.0%}）"
        )
    if params.spot_collateral_ratio != 0.0:
        carry_extra += f"；统一保证金现货质押折算 {params.spot_collateral_ratio:.0%}（只读情景参考）"
    if not params.carry_enabled:  # 阶段三十三 Track 1A（默认 true 时不写，报告抬头逐字节不变）
        carry_extra += "；Carry 已关闭（carry.enabled: false，纯永续 3 支柱 Q_v3_perp）"
    if params.smallcap_filter_profile is not None:  # 阶段三十三 Track 1B
        carry_extra += f"；逐币交易所过滤器 {params.smallcap_filter_profile}（AI 腿离散成交 + 规则腿只读审计）"
    if params.vip0_maker_cost is not None:
        carry_extra += f"；VIP0 0.02% 触价 Maker 读数 {params.vip0_maker_cost.fee_perp_one_way:.2%}"
    if params.ai is None:
        return line + carry_extra + "；AI 腿未挂载（ai.enabled: false）"
    rules = params.ai.rules
    out = (
        line + f"；AI 腿（A3，{len(params.ai.ensemble_groups or ())} 组不重叠的原始预测等权集成）：{rules.decision_hours}H 决策、"
        f"{rules.signal_mode}、{rules.weight_state_mode}，单币波动率定仓目标 {rules.target_vol_ann:.0%}、单币上限 {rules.max_single_weight:.2f}、"
        f"账户总杠杆上限 {rules.max_gross_leverage:.2f}、净敞口上限 {rules.net_exposure_cap}、组合波动目标 {rules.portfolio_vol_target_ann:.0%}"
        f"（读 AI 腿自身归因日收益）、资金费过滤阈值 {rules.funding_filter_24h_cap:.4%}"
        + (f"、成交延迟 {params.execution_delay_hours} 小时" if params.execution_delay_hours else "")
        + ("；组级预测的尾部子窗闸（K18）" if params.group_preds else "")
        + (f"；Regime 缩放 {bt.REGIME_CODE[rules.regime_scale_mode]}" if rules.regime_scale_mode != bt.REGIME_OFF else "")
        + (
            f"；D 路径部分调仓 {rules.resize_fraction:.2f}"
            if getattr(rules, "resize_fraction", None) is not None
            else ""
        )
        + ("；缩放后死区 / 订单复核（保守）开启" if (rules.deadband_post_scale and rules.order_risk_review) else "")
        + (f"；因果预测平滑 {rules.pred_ema_halflife_days:g} 天" if rules.pred_ema_halflife_days is not None else "")  # 阶段二十七 Track 1
        + carry_extra
    )
    if params.extra_ai:  # 阶段二十五：扩展 AI 腿（声明顺序；预算标签 + 预测源 + 各自的 Regime 开关）
        out += "；扩展 AI 腿：" + "、".join(
            f"{name}（预算 {budget}，来源 {source.as_posix()}"
            + (
                f"，Regime {bt.REGIME_CODE[xparams.rules.regime_scale_mode]}"
                if xparams.rules.regime_scale_mode != bt.REGIME_OFF
                else ""
            )
            + "）"
            for (name, xparams), source, budget in zip(params.extra_ai, params.extra_sources, params.extra_budget, strict=True)
        )
    return out
    if params.internal_netting:
        line += "；跨支柱内部轧差开启（同小时开盘成交的永续腿配对，保守手续费返还）"
    if params.maker_fill_model != qp.MAKER_IDEAL:
        line += f"；Maker 档撮合模型 {params.maker_fill_model}（1H 触价回退）"
    return line


# --------------------------------------------------------------------------------------
# 面板、规则三腿的输入与 AI 腿的预测
# --------------------------------------------------------------------------------------
@dataclass
class Markets:
    """联合回放用到的三份面板（冒烟模式是合成行情；四条腿共用同一份永续面板）。"""

    perp: pl.DataFrame
    spot: pl.DataFrame
    metrics: pl.DataFrame


def synthetic_markets(seed: int) -> Markets:
    """冒烟模式的合成「永续 + 现货」双市场与由它派生的 metrics 面板（成交额放大，让规则腿币池的 ADV 门槛不至于把所有合约挡在外面）。"""
    perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=seed)
    perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    spot = spot.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    return Markets(
        perp=perp, spot=spot, metrics=make_synthetic_metrics(perp, seed=seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
    )


def smoke_windows(params: QuadParams, markets: Markets) -> tuple[Markets, QuadParams]:
    """冒烟模式的窗口：挂了 AI 腿时样本外窗口取 AI 腿冒烟日历的那一段，三份面板裁到窗口终点（四条腿共用同一份合成行情）；
    不挂 AI 腿时取合成行情预热之后的区间（与三支柱冒烟相同）。"""
    tri = params.tri
    if params.ai is not None:
        first, oos_start, last = markets.perp["timestamp"].min(), ai.SMOKE_OOS_START, ai.SMOKE_OOS_END
    else:
        first, last = markets.perp["timestamp"].min(), markets.perp["timestamp"].max()
        oos_start = first + timedelta(days=tri.carry.smoke_warmup_days)

    def cut(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.filter(pl.col("timestamp") <= last)

    def fix(part: Any) -> Any:
        return replace(part, panel_start=first, panel_end=last, oos_start=oos_start, oos_end=last)

    return (
        Markets(perp=cut(markets.perp), spot=cut(markets.spot), metrics=cut(markets.metrics)),
        replace(params, tri=replace(tri, cta=fix(tri.cta), carry=fix(tri.carry), oi=fix(tri.oi))),
    )


def load_markets(params: QuadParams) -> Markets:
    """正式模式：只读本地面板（零新下载），窗口取三支柱配置的 data 段。"""
    tri = params.tri
    assert tri.oi is not None
    return Markets(
        perp=read_panel(tri.cta.panel_dir, start=tri.cta.panel_start, end=tri.cta.panel_end),
        spot=read_spot_panel(tri.carry.spot_panel_dir, start=tri.carry.panel_start, end=tri.carry.panel_end, columns=lv.SPOT_COLUMNS),
        metrics=read_metrics_panel(tri.oi.metrics_panel_dir, start=tri.oi.panel_start, end=tri.oi.panel_end, columns=METRICS_COLUMNS),
    )


def data_info(markets: Markets, *, smoke: bool, source: Any) -> dict[str, Any]:
    """汇总里的数据小节（与三支柱汇总的 data 段同一组键）。"""
    first, last = markets.perp["timestamp"].min(), markets.perp["timestamp"].max()
    return {
        "smoke": smoke, "source": "synthetic" if smoke else str(source),
        "n_perp_rows": int(markets.perp.height), "n_perp_symbols": int(markets.perp["symbol"].n_unique()),
        "n_spot_rows": int(markets.spot.height), "n_spot_symbols": int(markets.spot["spot_symbol"].n_unique()),
        "n_metrics_rows": int(markets.metrics.height), "n_metrics_symbols": int(markets.metrics["symbol"].n_unique()),
        "start": first.isoformat(), "end": last.isoformat(),
    }


def rule_inputs(markets: Markets, tri: tq.TriParams) -> dict[str, Any]:
    """规则三腿的币池 / 信号 / 行情（与三支柱实验、阶段八 / 十一审计同一组调用），键为 ``cta / carry / oi``。"""
    con = ov.make_quiet_console()
    assert tri.oi is not None
    return {
        "cta": cp.prepare_cta_inputs(markets.perp, tri.cta, console=con),
        "carry": lv.prepare_carry_inputs(markets.perp, markets.spot, tri.carry, console=con),
        "oi": ov.prepare_oi_inputs(markets.perp, markets.metrics, tri.oi, console=con),
    }


@dataclass
class AiInputs:
    """AI 腿的输入：稠密面板与月度币池、各集成组的样本外预测，以及预测来源的登记信息。"""

    dense: un.DensePanel
    pools: dict[datetime, list[str]]
    predictions: dict[str, bt.Predictions]  # 集成组代号 → 等权平均后的样本外预测
    groups: list[dict[str, Any]]  # 各集成组的成员种子、预测来源与预测行数
    provenance: dict[str, Any] | None  # --reuse-preds 的登记信息（冒烟模式在本场训练，为 None）
    info: dict[str, Any]
    params: ai.AiParams
    regime: Any = None  # 阶段二十四 Track 3 (A)：AI 腿的因果 Regime 缩放序列（trading.regime_scale_mode 关闭时 None）
    regime_panel: dict[str, Any] | None = None  # 市场级面板的登记（关闭时 None）


VARIANT_TOL = 1e-12  # 永续面板的数据修订变体 ↔ 预测源面板：标签只允许资金费累计和的浮点尾差（实测 <= 1e-16）


def variant_world_check(origin: ai.World, variant: ai.World, tol: float = VARIANT_TOL) -> dict[str, Any]:
    """修订 3 的永续面板变体与预测源面板的两份数据世界必须逐行同构：同样的合约、决策时点、入窗资格与波动率；标签只允许资金费
    累计和的浮点尾差（``cum_funding`` 末端相减，补入早期结算后之后的差值差一两个 ulp）。不同构即报错，不能复用预测。"""
    a, b = origin.table, variant.table
    sigma_gap = np.abs(np.nan_to_num(a.sigma_day, nan=-1.0) - np.nan_to_num(b.sigma_day, nan=-1.0)) if a.n == b.n else np.array([np.inf])
    if a.symbols != b.symbols or a.n != b.n or not np.array_equal(a.hour_idx, b.hour_idx) or not np.array_equal(a.symbol_idx, b.symbol_idx) \
            or not np.array_equal(a.eligible, b.eligible) or bool((sigma_gap > tol).any()):
        raise ValueError("回放读的永续面板变体与预测源面板的样本表不同构（合约 / 决策时点 / 入窗资格 / 波动率不一致），不能复用预测")
    gap = np.abs(np.nan_to_num(a.y, nan=0.0) - np.nan_to_num(b.y, nan=0.0))
    missing = np.isnan(a.y) != np.isnan(b.y)
    if bool(missing.any()) or bool((gap > tol).any()):
        raise ValueError(f"回放读的永续面板变体与预测源面板的标签不一致（最大偏差 {float(gap.max()) if a.n else 0.0:.3e}，缺失不一致 {int(missing.sum())} 行），不能复用预测")
    return {
        "n_rows": int(a.n), "n_label_dust_rows": int((gap > 0.0).sum()), "max_abs_label_diff": float(gap.max()) if a.n else 0.0,
        "max_abs_sigma_diff": float(sigma_gap.max()) if a.n else 0.0,
    }


def ai_inputs(params: QuadParams, *, smoke: bool, panel: pl.DataFrame | None = None) -> AiInputs:
    """AI 腿的预测：正式模式复用本地已校验的样本外预测（两道闸与阶段十一的 ``--reuse-preds`` 相同），冒烟模式在合成面板上
    把配置里的模型各训一遍；两种模式都按 ``run.ensemble_groups`` 做原始预测等权平均（主键逐条一致才放行）。

    修订 3 的永续面板变体（规则三腿读 ``outputs/`` 下的一份修订变体、AI 段登记的仍是预测源面板）另有一道核对：第二道闸按预测源
    面板核对预测（预测就是在它上面做出的），回放读的变体面板须与它逐行同构（:func:`variant_world_check`）。"""
    assert params.ai is not None
    return _leg_inputs(
        params.ai, cfg_ai=params.cfg_ai, group_preds=params.group_preds, sources=params.reuse_preds, pinned=params.reuse_preds_sha256,
        panel_variant=params.panel_variant, tri=params.tri, smoke=smoke, panel=panel,
    )


def _leg_inputs(
    formal: ai.AiParams, *, cfg_ai: dict[str, Any], group_preds: bool, sources: tuple[Path, ...], pinned: dict[str, str] | None,
    panel_variant: str | None, tri: tq.TriParams, smoke: bool, panel: pl.DataFrame | None,
) -> AiInputs:
    """:func:`ai_inputs` 的逐腿实现（主 AI 腿与阶段二十五的每条扩展腿共用同一套流程与两道闸；参数显式传入）。"""
    quiet = ov.make_quiet_console()
    settings = ai.smoke_params(formal) if smoke else formal
    world = ai.build_world(settings, smoke=smoke, panel=panel)
    table, provenance, gate_world, variant_check, origin = world.table, None, world, None, None
    if panel_variant:  # 修订 3：回放读的是规则三腿的那份变体面板，登记时如实写明（预测源面板另有其名）
        world.info["source"] = f"{world.info['source']}；回放读规则三腿的数据修订变体面板（{panel_variant}）"
        if not smoke and panel is not None and settings.panel_dir != tri.carry.perp_panel_dir:
            origin = ai.build_world(settings, smoke=False)
            gate_world = origin
            variant_check = variant_world_check(origin, world)
    predictions: dict[str, bt.Predictions] = {}
    groups: list[dict[str, Any]] = []
    if group_preds and not smoke:  # 阶段二十四 Track 3 (A)：组级预测的尾部子窗闸（口径 K18）
        source = sources[0]
        window = q24.tail_subwindow(cfg_ai, formal, source, smoke=False)
        if origin is not None:  # 第二道闸另建源运行的整块世界（2020 年起，十余 GB）：先放掉尾部闸世界，核对结果已经记在 variant_check 里
            del origin
            gate_world = None
        predictions, groups, provenance = q24.group_predictions(
            world, source, smoke=False, fold_offset=window["fold_offset"], n_folds=len(world.folds), expected_sha256=pinned,
            window=[formal.folds.oos_start.isoformat(), formal.folds.oos_end.isoformat()],
        )
        provenance["tail_subwindow"] = window
        if variant_check is not None:
            provenance["variant_check"] = variant_check
    else:
        if smoke:
            members = {seed: ai.seed_predictions(world, settings, seed, con=quiet) for seed in settings.seeds}
        else:
            checked = [(source, ai.check_reuse_config(formal, source, seeds_may_differ=len(sources) > 1)) for source in sources]
            members, provenance = ai.load_reused_members(gate_world, formal, checked, smoke=False)
        for rep, group in zip(settings.repetitions, settings.ensemble_groups or (), strict=True):
            ensemble = ai.ensemble_predictions(table, [members[seed] for seed in group], seeds=group)
            rows = np.asarray(ensemble["rows"])
            predictions[rep] = bt.Predictions(table.hour_idx[rows], table.symbol_idx[rows], ensemble["pred"], table.sigma_day[rows])
            groups.append({
                "id": rep, "seeds": list(group), "n_predictions": int(rows.size),
                "members": [{"seed": seed, "source": members[seed]["source"]} for seed in group],
            })
    group_note: dict[str, Any] | None = None
    if smoke and group_preds:  # 冒烟没有可核对的本地预测源：组级模式退回进程内训练（复用登记保持为空 = 冒烟现场训练；闸门由单测在真实预测源上核对）
        group_note = {"mode": GROUP_MODE_SMOKE, "note": "冒烟模式没有可核对的本地预测源：组级模式退回进程内训练（尾部子窗闸由单测直接核对）"}
    info: dict[str, Any] = {"n_symbols": int(world.dense.n_symbols), "n_hours": int(world.dense.n_hours), "n_rows": int(world.info["n_rows"])}
    if group_note is not None:
        info["group_preds_mode"] = group_note
    if variant_check is not None:
        info["variant_check"] = variant_check
    regime, regime_panel = q24.ai_regime(settings, world.dense, smoke=smoke)  # 阶段二十四 Track 3 (A)：关闭时 (None, None)
    return AiInputs(
        dense=world.dense, pools=world.universe.pools, predictions=predictions, groups=groups, provenance=provenance, info=info, params=settings,
        regime=regime, regime_panel=regime_panel,
    )


@dataclass(frozen=True)
class XaiUnit:
    """阶段二十五：一条扩展 AI 腿在编排层的输入与登记（名字 / 预测源 / 预算标签 / 冒烟或正式的 AI 配置）。"""

    name: str
    source: Path
    budget: str
    settings: ai.AiParams  # 冒烟模式是缩短日历后的参数（与主腿同一处理）；正式模式等于解析后的配置
    inputs: AiInputs  # 该腿自己的稠密面板 / 月度币池 / 各集成组预测 / Regime 序列


def xai_legs_inputs(params: QuadParams, *, smoke: bool, panel: pl.DataFrame | None = None) -> tuple[XaiUnit, ...]:
    """阶段二十五：逐条构建扩展 AI 腿的输入（:func:`_leg_inputs` 与主腿同一套两道闸；K18 用各腿自己的源目录与 SHA-256 钉值）。"""
    assert params.extra_ai and params.ai is not None
    out: list[XaiUnit] = []
    for (name, xparams), source, xcfg, budget, pins in zip(
        params.extra_ai, params.extra_sources, params.extra_cfg, params.extra_budget, params.extra_sha256, strict=True
    ):
        inputs = _leg_inputs(
            xparams, cfg_ai=xcfg, group_preds=True, sources=(source,), pinned=pins or None, panel_variant=params.panel_variant,
            tri=params.tri, smoke=smoke, panel=panel,
        )
        out.append(XaiUnit(name=name, source=source, budget=budget, settings=inputs.params, inputs=inputs))
    return tuple(out)


def flat_hours(dense: un.DensePanel, windows: Sequence[tuple[datetime, datetime]]) -> tuple[tuple[int, int], ...]:
    """只读压力重放的强制空仓窗口 → AI 腿的小时下标 ``[起, 止)``：止日给的是自然日（00:00）时含该日全天。"""
    return tuple(
        (dense.hour_index(first), dense.hour_index(last + (timedelta(hours=24) if last.hour == 0 and last.minute == 0 else timedelta(hours=1))))
        for first, last in windows
    )


def make_leg(
    settings: ai.AiParams, ai_in: AiInputs, unit: str, cost: bt.CostSpec, flat: Sequence[tuple[int, int]] = (), *, execution_delay_hours: int = 0,
    regime_scale: Any = None, name: str = qp.AI,
) -> qp.AiLeg:
    """新建一条 AI 腿（每遍重放各建一条；状态不跨重放共享）。``execution_delay_hours`` 是阶段十二-B 的延迟成交开关（缺省 0 = 原规则）；
    ``regime_scale`` 是阶段二十四 Track 3 的因果 Regime 缩放序列（``trading.regime_scale_mode`` 关闭时 None）；
    ``name`` 是阶段二十五的腿标签（主腿缺省 "ai"；扩展腿是配置里的名字，账户用它找本腿的日权益序列与账本列）。
    阶段三十二 Track 1B：``trading.selloff_open_fraction`` 打开时由本腿稠密面板与 BTC 标的现算因果 168h 收益序列（关闭时 None = 原路径）。"""
    selloff = bt.causal_btc_168h_returns(ai_in.dense, settings.btc_symbol) if settings.rules.selloff else None
    return qp.AiLeg(
        ai_in.dense, ai_in.pools, ai_in.predictions[unit], settings.rules, cost, flat_windows=flat, execution_delay_hours=execution_delay_hours,
        regime_scale=regime_scale, name=name, selloff_returns=selloff,
    )


def ai_cost(tri: tq.TriParams, tag: str, cost: float) -> bt.CostSpec:
    """AI 腿在某一档的费率：四档永续单边的缺线强平费率与常规调仓相同；Maker 专项档沿用 T3_ASVOL 配置的常规 / 紧急平仓两个永续费率。"""
    if tag == bt.MAKER:
        maker = tri.cta_maker_cost
        assert maker is not None
        return bt.CostSpec(maker.fee_one_way, maker.fee_taker_one_way, bt.MAKER)
    return bt.CostSpec(cost, cost)


def tier_tag(cost: float | None) -> str:
    return bt.MAKER if cost is None else f"{cost:.4%}"


# --------------------------------------------------------------------------------------
# 重放与单档摘要
# --------------------------------------------------------------------------------------
def quad_level(
    inputs: dict[str, Any], tri: tq.TriParams, carry_cost: cb.CarryCost, *, ai_leg: qp.AiLeg | None, cta_cost: float,
    cta_fee_taker: float | None = None, oi_cost: float | None = None, oi_fee_taker: float | None = None, tag: str = "stress",
    guard: qp.MarginGuard | None = None, netting: bool = False, fill_model: qp.BarTouchFillModel | None = None,
    extra_ai_legs: Sequence[tuple[str, qp.AiLeg]] = (), spot_collateral_ratio: float = 0.0, regime_overlay: Any = None,
    carry_enabled: bool = True, smallcap_filter_profile: str | None = None,
) -> tq.TriLevel:
    """用给定费率跑一遍四支柱统一账户回放并计算绩效指标；逐小时账务恒等式不成立时直接报错（账本有问题，结论作废）。

    ``guard`` 是阶段十二-B 的盘后保证金警戒（缺省 ``None`` = 原规则）；``netting`` / ``fill_model`` 是阶段二十四 Track 3 的跨支柱内部轧差与
    maker 档的触价撮合模型（缺省关闭）——轧差打开时另断言「四支柱 + 轧差」恒等式的绝对误差不超过 ``NETTING_TOL``（口径 K22；窗口长于近期窗或
    期末权益超过 3 倍时按 :func:`quad_pillar.netting_identity_tol` 放大，口径 K26-17）。
    ``extra_ai_legs`` 是阶段二十五的扩展 AI 腿（缺省空 = 阶段二十四逐位相同）；``spot_collateral_ratio`` 是阶段二十七 Track 3 的统一保证金
    现货质押折算比例（缺省 ``0.0`` = Classic，逐位不变）。``regime_overlay`` 是阶段二十九 Track 3 的规则腿体制叠加包
    （:class:`src.portfolio.regime.RegimeOverlay`；缺省 ``None`` = 关闭，引擎读不到新状态、逐位不变）。"""
    result = qp.run_quad(
        inputs["cta"], tri.cta, inputs["carry"], tri.carry, carry_cost, inputs["oi"], tri.oi, cta_cost=cta_cost, cta_fee_taker=cta_fee_taker,
        oi_cost=oi_cost, oi_fee_taker=oi_fee_taker, ai=ai_leg, guard=guard, netting=netting, fill_model=fill_model, extra_ai_legs=extra_ai_legs,
        spot_collateral_ratio=spot_collateral_ratio, regime_overlay=regime_overlay,
        carry_enabled=carry_enabled, smallcap_filter_profile=smallcap_filter_profile,
    )
    initial = tri.carry.account.initial_equity
    check = qp.quad_account_check(result.ledger, initial_equity=initial)
    netting_tol = qp.netting_identity_tol(result.ledger.height, float(result.ledger["equity"][-1]) / initial)  # 近期窗上恒等于 NETTING_TOL（口径 K26-17）
    scale = max(1.0, float(initial))  # 阶段三十三 Track 1B：千 U 资金档的账本以 USDT 计价，同一 1e-13 相对容差按初始资金放大（1.0 时逐位不变）
    if max(check.values()) / scale > a0.RECONSTRUCTION_TOL or check.get("max_netting_identity_error", 0.0) / scale > netting_tol:
        raise RuntimeError(f"四支柱账户的逐小时账务恒等式不成立：{check}（轧差恒等式上限 {netting_tol:.3e}）")
    metrics = cm.evaluate(
        result.timestamps, result.equity, inputs["cta"].btc_ret, initial_equity=initial, periods_per_year=tri.carry.periods_per_year
    )
    return tq.TriLevel(cta_cost, tag, result, metrics)


def replay_tiers(
    inputs: dict[str, Any], params: QuadParams, ai_in: AiInputs | None, unit: str, *, only_base: bool = False,
    fill_model: qp.BarTouchFillModel | None = None, xai: Sequence[XaiUnit] = (), rule_overlay: Any = None,
) -> tuple[dict[float, tq.TriLevel], tq.TriLevel | None]:
    """四档成本各跑一遍完整回放，外加（配置了的话）小资金 Maker 专项档；主 AI 腿与各扩展腿每遍各新建一条（扩展腿无成交延迟，
    各自的 Regime 序列随腿生效）。四档按永续单边费率为键（与 :func:`src.portfolio.tri_pipeline.run_tri_levels` 相同）。``only_base``
    只跑基准档（阶段十二-B 的延迟成交对照）；本场配置的保证金警戒与 AI 腿成交延迟在每一遍里都生效；阶段二十四 Track 3 的跨支柱轧差
    （``carry.account.internal_netting``）在每一遍里都生效，触价撮合模型（``cost.maker_fill_model: bar_touch_fallback``）只在 Maker
    专项档那一遍挂上（口径 K21：四个 Taker 档逐位不变）。``xai`` 是阶段二十五的扩展腿输入（缺省空 = 阶段二十四逐位相同）；
    阶段二十七的 ``carry.account.spot_collateral_ratio`` 在每一遍里都生效（缺省 0 = Classic）。"""
    tri, cost = params.tri, params.tri.carry.cost
    regime = None if ai_in is None else ai_in.regime  # 阶段二十四 Track 3 (A)：AI 腿的 Regime 序列（关闭时 None）
    netting = params.internal_netting  # 阶段二十四 Track 3 (B)

    def legs(tag: str, fee: float) -> tuple[qp.AiLeg | None, tuple[tuple[str, qp.AiLeg], ...]]:
        main = None if ai_in is None else make_leg(
            ai_in.params, ai_in, unit, ai_cost(tri, tag, fee), execution_delay_hours=params.execution_delay_hours, regime_scale=regime,
        )
        extras = tuple(
            (one.name, make_leg(one.settings, one.inputs, unit, ai_cost(tri, tag, fee), regime_scale=one.inputs.regime, name=one.name))
            for one in xai
        )
        return main, extras

    if only_base:
        main, extras = legs(tier_tag(cost.fee_perp_one_way), cost.fee_perp_one_way)
        return {cost.fee_perp_one_way: quad_level(
            inputs, tri, cost.at(cost.fee_perp_one_way), ai_leg=main, cta_cost=cost.fee_perp_one_way,
            oi_cost=cost.fee_perp_one_way, guard=params.guard, netting=netting, extra_ai_legs=extras,
            spot_collateral_ratio=params.spot_collateral_ratio, regime_overlay=rule_overlay,
            carry_enabled=params.carry_enabled, smallcap_filter_profile=params.smallcap_filter_profile,
        )}, None
    levels = {}
    for level in cost.all_levels:
        main, extras = legs(tier_tag(level), level)
        levels[level] = quad_level(
            inputs, tri, cost.at(level), ai_leg=main, cta_cost=level, oi_cost=level, guard=params.guard, netting=netting, extra_ai_legs=extras,
            spot_collateral_ratio=params.spot_collateral_ratio, regime_overlay=rule_overlay,
            carry_enabled=params.carry_enabled, smallcap_filter_profile=params.smallcap_filter_profile,
        )
    maker_cost, maker_cta = cost.maker_cost, tri.cta_maker_cost
    if maker_cost is None or maker_cta is None:
        return levels, None
    main, extras = legs(bt.MAKER, maker_cta.fee_one_way)
    maker = quad_level(
        inputs, tri, maker_cost, ai_leg=main, cta_cost=maker_cta.fee_one_way,
        cta_fee_taker=maker_cta.fee_taker_one_way, oi_cost=maker_cta.fee_one_way, oi_fee_taker=maker_cta.fee_taker_one_way, tag="maker",
        guard=params.guard, netting=netting, fill_model=fill_model, extra_ai_legs=extras, spot_collateral_ratio=params.spot_collateral_ratio,
        regime_overlay=rule_overlay, carry_enabled=params.carry_enabled, smallcap_filter_profile=params.smallcap_filter_profile,
    )
    return levels, maker


def replay_vip0(
    inputs: dict[str, Any], params: QuadParams, ai_in: AiInputs | None, unit: str, *,
    fill_model: qp.BarTouchFillModel | None = None, xai: Sequence[XaiUnit] = (), rule_overlay: Any = None,
) -> tq.TriLevel | None:
    """阶段三十三 Track 1B（口径 K33-2）：VIP0 0.02% 触价 Maker 档的额外单档完整重放（``cost.maker_vip0`` 缺省时 None）。
    全部常数来自配置（不调参）；规则三腿与 AI 腿的紧急平仓费率沿用该档的 Taker 费率，触价模型与常规 Maker 档同一个。"""
    if params.vip0_maker_cost is None or params.vip0_cta_maker_cost is None:
        return None
    tri = params.tri
    vip0, cta_cost = params.vip0_maker_cost, params.vip0_cta_maker_cost
    main = None if ai_in is None else make_leg(
        ai_in.params, ai_in, unit, bt.CostSpec(cta_cost.fee_one_way, cta_cost.fee_taker_one_way, bt.MAKER),
        execution_delay_hours=params.execution_delay_hours, regime_scale=None if ai_in is None else ai_in.regime,
    )
    extras = tuple(
        (one.name, make_leg(one.settings, one.inputs, unit, bt.CostSpec(cta_cost.fee_one_way, cta_cost.fee_taker_one_way, bt.MAKER), regime_scale=one.inputs.regime, name=one.name))
        for one in xai
    )
    return quad_level(
        inputs, tri, vip0, ai_leg=main, cta_cost=cta_cost.fee_one_way, cta_fee_taker=cta_cost.fee_taker_one_way,
        oi_cost=cta_cost.fee_one_way, oi_fee_taker=cta_cost.fee_taker_one_way, tag="maker_vip0",
        guard=params.guard, netting=params.internal_netting, fill_model=fill_model, extra_ai_legs=extras,
        spot_collateral_ratio=params.spot_collateral_ratio, regime_overlay=rule_overlay,
        carry_enabled=params.carry_enabled, smallcap_filter_profile=params.smallcap_filter_profile,
    )


def _spread(values: Sequence[Any]) -> dict[str, Any]:
    """一组重复单元上的 ``{median, min, max}``（缺失的单元不参与，全部缺失记 None）。"""
    numbers = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not numbers:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers)}


def daily_series(level: tq.TriLevel, *, initial_equity: float) -> dict[str, Any]:
    """某一档的日收益序列（UTC 每日 23:00 的权益对前一日，首日的前值取初始净值），给横向对比做配对区块重采样用。"""
    dates, daily = cm.daily_equity(level.result.timestamps, level.result.equity)
    return {"dates": [day.isoformat() for day in dates.to_list()], "returns": cm.daily_returns(daily, initial_equity=initial_equity).tolist()}


ACCOUNT_AI_KEYS: tuple[str, ...] = ("max_ai_gross_leverage", "avg_ai_gross_leverage", "n_cap_decisions", "cap_scaled_notional")
CAP_TOL = 1e-9  # 盘后名义杠杆「超过上限」的比较容差（浮点尾差）


def deleverage_account_keys(deleverage: dict[str, Any]) -> dict[str, Any]:
    """降杠杆统计（:meth:`src.joint.quad_pillar.QuadAccount.deleverage_stats`）→ 账户小节的平铺键：全部带 ``deleverage_`` 前缀，
    嵌套的各腿数字展开成 ``deleverage_<组>_<腿>``。逐次记录 ``events`` 与非数字项（模式名）不进汇总的小节。"""
    out: dict[str, Any] = {}
    for key, value in deleverage.items():
        if key == "events" or isinstance(value, str):
            continue
        if isinstance(value, dict):
            out.update({f"deleverage_{key}_{leg}": item for leg, item in value.items()})
        else:
            out[f"deleverage_{key}"] = value
    return out


def account_block(level: tq.TriLevel, *, leverage: float) -> dict[str, Any]:
    """某一档的账户与保证金统计：三支柱的全部键 + 盘后名义杠杆相对期货权益的最高值与超限小时数 + AI 腿的名义杠杆与 ``2.2×`` 诊断
    （挂了 AI 腿才有）+ 降杠杆统计（``all_perp_deleverage`` 模式才有，键带 ``deleverage_`` 前缀）。"""
    result, ledger = level.result, level.result.ledger
    account = lv.account_statistics(ledger, result.carry_result.counts)
    account.update(
        max_cta_gross_leverage=cr.finite(ledger["cta_gross_leverage"].max()), avg_cta_gross_leverage=cr.finite(ledger["cta_gross_leverage"].mean()),
        max_oi_gross_leverage=cr.finite(ledger["oi_gross_leverage"].max()), avg_oi_gross_leverage=cr.finite(ledger["oi_gross_leverage"].mean()),
        max_attribution_error=qp.quad_account_check(ledger, initial_equity=result.initial_equity)["max_attribution_error"],
        max_perp_gross_over_futures_equity=cr.finite((ledger["perp_gross_notional"] / ledger["futures_equity"]).max()) if ledger.height else None,
        hours_perp_gross_above_cap=int(((ledger["perp_gross_notional"] / ledger["futures_equity"]) > leverage * (1.0 + CAP_TOL)).sum()),
    )
    if result.deleverage is not None:  # 阶段十二-B：降杠杆统计（未开启时键集不变）
        account.update(deleverage_account_keys(result.deleverage))
    if result.netting is not None:  # 阶段二十四 Track 3 (B)：轧差的返还 / 节省名义 / 恒等式误差（未开启时键集不变）
        account.update(
            **{f"netting_{key}": value for key, value in result.netting.items() if key in ("n_hours_with_netting", "n_symbol_hours")},
            **qp.netting_totals(ledger, float(ledger["equity"][-1]) - result.initial_equity),
            netting_notional_saved_by_legs=result.netting["notional_saved_by_legs"],
        )
    if result.ai_result is not None:  # 挂了 AI 腿才有这几项（不挂时键集不变）
        account.update(
            max_ai_gross_leverage=cr.finite(ledger["ai_gross_leverage"].max()), avg_ai_gross_leverage=cr.finite(ledger["ai_gross_leverage"].mean()),
            n_cap_decisions=int(ledger["ai_cap_touched"].sum()), cap_scaled_notional=float(ledger["ai_cap_scaled_notional"].sum()),
        )
    return account


def ai_leg_block(result: qp.QuadResult, *, n_months: float) -> dict[str, Any]:
    """AI 腿在四支柱账户里的统计（基准口径同独立 AI 线的 ``evaluate``）：损益拆解、换手、杠杆、波动缩放、资金费过滤与归因日收益。"""
    leg, ledger = result.ai_result, result.ledger
    assert leg is not None
    traded = math.fsum(ledger["ai_traded_notional"])
    dates, _ = cm.daily_equity(ledger["timestamp"], ledger["equity"].to_numpy())
    n_days = len(dates)
    attributed = qp.daily_returns(ledger["timestamp"], ledger["equity"].to_numpy(), ledger, initial_equity=result.initial_equity)["ai_ret"].to_numpy()
    known = bool(np.isfinite(attributed).all()) and attributed.size > 1
    block: dict[str, Any] = {
        "pnl": dict(leg.pnl), "counts": dict(leg.counts), "identity_error": leg.identity_error,
        "max_target_leverage": leg.max_target_leverage, "max_mtm_leverage": leg.max_mtm_leverage,
        "turnover": {
            "one_way_traded_multiple": traded, "monthly_one_way_turnover": traded / n_months if n_months else None,
            "daily_one_way_turnover": traded / n_days if n_days else None,
        },
        "concentration": bt.concentration(leg.symbols),
        "n_symbols_traded": int(leg.symbols.height),
        "attributed": {  # AI 腿自身归因日收益（当日损益 / 前一日收盘账户总权益）的全期统计
            "ann_vol": float(np.std(attributed, ddof=1)) * math.sqrt(365.0) if known else None,
            "sharpe": cr.finite(bt.sharpe_of(attributed)) if known else None,
            "sum": float(np.sum(attributed)) if np.isfinite(attributed).all() else None,
        },
        "cap": dict(result.ai_cap or {}),
    }
    if result.ai_delay is not None:  # 阶段十二-B 的延迟成交（缺省 0 时没有这个键）
        block["execution_delay"] = dict(result.ai_delay)
    if result.deleverage is not None and result.deleverage.get("ai_n_deleverage_fills"):
        block["n_deleverage_fills"] = result.deleverage["ai_n_deleverage_fills"]
    scaled = leg.trace["s_vol"].to_numpy()
    block["vol_scale"] = {
        "n_decisions": int(leg.trace.height), "n_scaled": int((scaled < 1.0).sum()), "min": float(scaled.min()),
        "median": float(np.median(scaled)), "mean": float(scaled.mean()),
    }
    if leg.rules.net_exposure_cap is not None:
        block["max_net_exposure"] = float(np.abs(leg.trace["net_after"].to_numpy()).max(initial=0.0))
    if leg.funding_filter is not None:
        block["funding_filter"] = {
            "cap": leg.funding_filter["cap"], "window_hours": leg.funding_filter["window_hours"], **leg.funding_filter["counts"],
        }
    return block


def unit_block(levels: dict[str, tq.TriLevel], maker: tq.TriLevel | None, *, leverage: float, n_months: float) -> dict[str, Any]:
    """一个重复单元（集成组，或不挂 AI 腿时的「规则三腿」）的紧凑摘要：各成本档的指标、笔数、四腿归因、账户统计与日收益序列。"""
    initial = next(iter(levels.values())).result.initial_equity
    out: dict[str, Any] = {"levels": {}}
    for tag, level in [(tier_tag(cost), levels[cost]) for cost in sorted(levels)] + ([(bt.MAKER, maker)] if maker is not None else []):
        result = level.result
        assert result.oi_result is not None
        block: dict[str, Any] = {
            "cost_perp_one_way": level.cost_perp_one_way, "metrics": {key: level.metrics.get(key) for key in LEVEL_METRICS},
            "n_trades": {
                "cta": cp.closed_trades(result.cta_result.trades).height, "carry": lv.closed_trades(result.carry_result.trades).height,
                "oi": ov.closed_trades(result.oi_result.trades).height,
                "ai": None if result.ai_result is None else int(result.ai_result.counts["n_fills"]),
            },
            "pillars": qp.quad_attribution(result.ledger, initial_equity=initial),
            "account": account_block(level, leverage=leverage),
            "daily": daily_series(level, initial_equity=initial),
        }
        if result.ai_result is not None:
            block["ai_leg"] = ai_leg_block(result, n_months=n_months)
        if result.extra_ai_results:  # 阶段二十五：各扩展腿的逐腿事实（主腿单独 + 相关矩阵在 ai_legs_detail 里，同一套 ai_legs_attribution）
            detail = qp.ai_legs_attribution(result.ledger, initial_equity=initial, names=list(result.extra_ai_results))
            block["xai_legs"] = {
                name: {**facts, "identity_error": result.extra_ai_results[name].identity_error} for name, facts in detail["legs"].items() if name != "ai"
            }
            block["ai_legs_detail"] = detail
        if result.fill_model is not None:  # 阶段二十四 Track 3 (C)：触价撮合模型的逐腿披露（只有挂了模型的那一档才有）
            block["maker_fill_model"] = result.fill_model
        if result.filter_audit is not None:  # 阶段三十三 Track 1B：规则腿过滤器只读审计（profile 打开时才有）
            block["filter_audit"] = result.filter_audit
            if result.ai_execution is not None:
                block["ai_execution"] = result.ai_execution
        out["levels"][tag] = block
    return out


def _pick_metric(block: dict[str, Any], tag: str, key: str) -> Any:
    return block["levels"][tag]["metrics"].get(key)


def _pick_pillar(block: dict[str, Any], tag: str, key: str) -> Any:
    return block["levels"][tag]["pillars"].get(key)


def _pick_account(block: dict[str, Any], tag: str, key: str) -> Any:
    return block["levels"][tag]["account"].get(key)


# --------------------------------------------------------------------------------------
# Q0 零回归自检与 OI 事件窗口
# --------------------------------------------------------------------------------------
def zero_regression(
    params: QuadParams, inputs: dict[str, Any], levels: dict[float, tq.TriLevel], maker: tq.TriLevel | None, *, smoke: bool, root: Path,
) -> dict[str, Any]:
    """``ai.enabled: false`` 的运行必须逐小时复现 ``T3_ASVOL``（规格书 0.3）。任何一项对不上直接报错（零回归不成立，后面的实验不能开）。

    冒烟模式在进程内用三支柱原路径（:func:`src.portfolio.tri_pipeline.run_tri_level`）重跑基准档并逐位比较账本与三条腿的逐笔记录；
    正式模式与已入库的 ``T3_ASVOL`` 汇总逐档比较绩效指标（容差 :data:`src.portfolio.audit_p0.BASELINE_TOL`），并与本地留存的
    ``hourly_ledger.csv`` / ``daily_nav.csv`` 逐小时、逐日比较权益（必须恰好为 0）。
    """
    tri, cost = params.tri, params.tri.carry.cost
    fee = cost.fee_perp_one_way
    out: dict[str, Any] = {"reference": f"T3_ASVOL（{T3_ASVOL.run_id}）", "mode": "smoke_in_process" if smoke else "formal"}
    if smoke:
        reference = tq.run_tri_level(inputs["cta"], tri, inputs["carry"], cost.at(fee), inputs["oi"], cta_cost=fee, oi_cost=fee)
        quad = levels[fee].result
        stored = reference.result.ledger
        out["max_abs_equity_diff"] = float(np.abs(reference.result.equity - quad.equity).max())
        out["ledger_identical"] = bool(stored.equals(quad.ledger.select(stored.columns)))
        out["trades_identical"] = bool(
            reference.result.cta_result.trades.equals(quad.cta_result.trades) and reference.result.carry_result.trades.equals(quad.carry_result.trades)
            and reference.result.oi_result is not None and quad.oi_result is not None
            and reference.result.oi_result.trades.equals(quad.oi_result.trades)
        )
        out["max_abs_metric_diff"] = max(abs(float(levels[fee].metrics[key]) - float(reference.metrics[key])) for key in a0.METRIC_KEYS)
        out["passed"] = out["max_abs_equity_diff"] == 0.0 and out["ledger_identical"] and out["trades_identical"] and out["max_abs_metric_diff"] == 0.0
    else:
        path = root / "reports" / "portfolio" / T3_ASVOL.run_id / "summary.json"
        if not path.exists():
            raise RuntimeError(f"Q0 零回归自检需要已入库的 T3_ASVOL 运行汇总 {path.as_posix()}，请先跑 configs/portfolio/p9_ctrl_t3_acct_svol.yaml 的正式实验")
        committed = json.loads(path.read_text(encoding="utf-8"))
        rows = {tier_tag(row["cost_one_way"]) if row.get("tag") != "maker" else bt.MAKER: row for row in committed["stress"]}
        if committed.get("maker_stress"):
            rows[bt.MAKER] = committed["maker_stress"]
        diffs = {
            tag: {key: abs(float(level.metrics[key]) - float(rows[tag][key])) for key in a0.METRIC_KEYS if level.metrics.get(key) is not None}
            for tag, level in [(tier_tag(cost), levels[cost]) for cost in sorted(levels)] + ([(bt.MAKER, maker)] if maker is not None else [])
        }
        out["metric_diff"] = diffs
        out["max_abs_metric_diff"] = max(value for part in diffs.values() for value in part.values())
        out["committed_metrics_matched"] = out["max_abs_metric_diff"] <= a0.BASELINE_TOL
        out["local"] = {"hourly_ledger": None, "daily_nav": None}
        hourly = root / "outputs" / T3_ASVOL.run_id / "hourly_ledger.csv"
        if hourly.exists():  # 逐小时权益：必须恰好为 0
            stored = pl.read_csv(hourly, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
            equity = np.asarray(levels[fee].result.equity)
            same = stored.height == equity.size
            out["local"]["hourly_ledger"] = {
                "file": hourly.name, "n_rows": stored.height, "max_abs_equity_diff": float(np.abs(stored["equity"].to_numpy() - equity).max()) if same else None,
                "matched": bool(same and np.array_equal(stored["equity"].to_numpy(), equity)),
            }
        daily = root / "outputs" / T3_ASVOL.run_id / "daily_nav.csv"
        if daily.exists():  # 各档逐日权益：必须恰好为 0
            stored = pl.read_csv(daily)
            cells = {}
            for tag, level in [(tier_tag(cost), levels[cost]) for cost in sorted(levels)] + ([(bt.MAKER, maker)] if maker is not None else []):
                column = "portfolio_maker" if tag == bt.MAKER else f"portfolio_{level.cost_perp_one_way:.4f}"
                ours = cm.daily_equity(level.result.timestamps, level.result.equity)[1]
                theirs = stored[column].to_numpy().astype(float) if column in stored.columns else np.array([])
                cells[tag] = {"max_abs_diff": float(np.abs(theirs - ours).max()) if theirs.size == ours.size else None,
                              "matched": bool(theirs.size == ours.size and np.array_equal(theirs, ours))}
            out["local"]["daily_nav"] = {"file": daily.name, "levels": cells, "matched": all(cell["matched"] for cell in cells.values())}
        local = [item for item in out["local"].values() if item is not None]
        out["passed"] = bool(out["committed_metrics_matched"] and all(item["matched"] for item in local))
    if not out["passed"]:
        raise RuntimeError(f"Q0 零回归自检未通过：不挂 AI 腿的联合账户与 T3_ASVOL 对不上（{out}）")
    return out


def oi_top2_windows(root: Path, *, smoke: bool, rule_only: tq.TriLevel | None) -> tuple[list[tuple[datetime, datetime]], dict[str, Any]]:
    """``T3_ASVOL`` 自身前 2 大 OI 事件的屏蔽窗（首笔 ~ 末笔入场）。正式模式读阶段十一已公布的审计汇总；冒烟模式没有入库产物，
    由不挂 AI 腿的基准档重放（``rule_only``）归组得到。"""
    if smoke:
        if rule_only is None or rule_only.result.oi_result is None:
            raise ValueError("冒烟模式需要不挂 AI 腿的基准档重放来归组 OI 事件")
        return a11.top_windows(rule_only.result.oi_result.trades)[2], {"source": "in_process_smoke"}
    path = root / "reports" / "portfolio" / a11.AUDIT_FOLDER / f"{a11.AUDIT_NAME}.json"
    if not path.exists():
        raise RuntimeError(f"缺少阶段十一的 T3_ASVOL 审计汇总 {path.as_posix()}（双冲击压力重放的 OI 事件窗口取自这里）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = next(item for item in payload["replays"]["own"] if item["k"] == 2)
    windows = [(parse_utc(start), parse_utc(end)) for start, end in row["masked_events"]]
    return windows, {"source": path.relative_to(root).as_posix(), "published_n_signals_blocked": row["n_signals_blocked"]}


# --------------------------------------------------------------------------------------
# 双冲击联合压力重放（只读，不改正式账本）
# --------------------------------------------------------------------------------------
STRESS_PILLARS: tuple[str, ...] = ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl", "attribution_error")
AI_OPEN_KINDS: tuple[str, ...] = (bt.OPEN, bt.REVERSE, bt.RESIZE)


def stress_replays(
    inputs: dict[str, Any], params: QuadParams, ai_in: AiInputs, unit: str, *, oi_windows: Sequence[tuple[datetime, datetime]],
    flat: Sequence[tuple[int, int]], xai: Sequence[XaiUnit] = (), rule_overlay: Any = None,
) -> dict[str, Any]:
    """一个集成组的双冲击压力重放（基准成本档，每个场景都从初始现金完整重放统一账户）。

    ``oi_windows`` 为空时没有可屏蔽的 OI 事件（两个 OI 场景记 None）；``flat`` 为空时命令行没有给出 AI 强制空仓窗口（两个 AI 场景记
    None）。每次重放后断言：被屏蔽的 OI 事件时段内没有任何 OI_Rev 开仓、AI 强制空仓窗口内没有任何开仓 / 反手 / 调仓成交、逐小时账务
    恒等式成立。阶段二十五的扩展 AI 腿照常参与压力重放（强制空仓窗口只作用于主 AI 腿——那是命令行开关的既有语义）。
    """
    tri, cost = params.tri, params.tri.carry.cost
    fee, initial = cost.fee_perp_one_way, tri.carry.account.initial_equity
    masked, blocked = a0.mask_signal_windows(inputs["oi"].signals, oi_windows) if oi_windows else (inputs["oi"].signals, 0)
    variant = {**inputs, "oi": replace(inputs["oi"], signals=masked)} if oi_windows else inputs

    def fresh_extras() -> tuple[tuple[str, qp.AiLeg], ...]:
        # 每个场景从初始现金完整重放：主腿与各扩展腿都各建一条（状态不跨场景共享）
        return tuple((one.name, make_leg(one.settings, one.inputs, unit, ai_cost(tri, "", fee), name=one.name)) for one in xai)

    out: dict[str, Any] = {"scenarios": {}}
    for name, label in SCENARIO_LABELS.items():
        use_flat = name in ("ai_flat", "both")
        use_oi = name in ("oi_top2", "both")
        if (use_flat and not flat) or (use_oi and not oi_windows):
            out["scenarios"][name] = None
            continue
        leg = make_leg(
            ai_in.params, ai_in, unit, ai_cost(tri, "", fee), flat if use_flat else (), execution_delay_hours=params.execution_delay_hours
        )
        level = quad_level(
            variant if use_oi else inputs, tri, cost.at(fee), ai_leg=leg, cta_cost=fee, oi_cost=fee, guard=params.guard,
            extra_ai_legs=fresh_extras(), regime_overlay=rule_overlay,
        )
        result = level.result
        assert result.oi_result is not None and result.ai_result is not None
        if use_oi and a0.entries_in_windows(result.oi_result.trades["entry_time"], oi_windows):
            raise RuntimeError(f"{name} 的重放仍有 OI_Rev 开仓落在被屏蔽的事件时段内，屏蔽没有生效")
        opened = residual = 0
        if use_flat:
            stamps = result.ai_result.fills["time"]
            inside = np.zeros(stamps.len(), dtype=bool)
            hours = np.zeros(result.ledger.height, dtype=bool)
            for first, last in flat:
                inside |= ((stamps >= ai_in.dense.time_of(first)) & (stamps < ai_in.dense.time_of(last))).to_numpy()
                own = result.ledger["timestamp"]
                hours |= ((own >= ai_in.dense.time_of(first)) & (own < ai_in.dense.time_of(last))).to_numpy()
            opened = int((inside & result.ai_result.fills["kind"].is_in(AI_OPEN_KINDS).to_numpy()).sum())
            residual = int((hours & (result.ledger["ai_gross_notional"].to_numpy() > 0.0)).sum())  # 窗口内缺线顺延、尚未平掉的持仓小时数
        if opened:
            raise RuntimeError(f"{name} 的重放在 AI 强制空仓窗口内仍有 {opened} 笔开仓 / 反手 / 调仓成交，重放没有生效")
        attribution = qp.quad_attribution(result.ledger, initial_equity=initial)
        out["scenarios"][name] = {
            "label": label, "n_signals_blocked": blocked if use_oi else 0, "n_ai_opened_inside": opened, "n_ai_hours_holding_inside": residual,
            "metrics": {key: level.metrics.get(key) for key in GATE_METRICS}, "pillars": {key: attribution[key] for key in STRESS_PILLARS},
            "level": level,
        }
    return out


# --------------------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------------------
SHARE_KEYS: tuple[str, ...] = ("cta_share_of_pnl", "carry_share_of_pnl", "oi_share_of_pnl", "ai_share_of_pnl")
ACCOUNT_SPREAD_KEYS: tuple[str, ...] = (
    "min_margin_ratio", "margin_guard_hours", "n_halvings", "max_perp_gross_leverage", "max_perp_gross_over_futures_equity",
    "hours_perp_gross_above_cap", "max_cta_gross_leverage", "max_oi_gross_leverage",
)


def _compact(blocks: dict[str, Any], tag: str, keys: tuple[str, ...], group: str) -> dict[str, Any]:
    return {key: _spread([blocks[unit]["levels"][tag][group].get(key) for unit in blocks]) for key in keys}


def build_summary(
    params: QuadParams, inputs: dict[str, Any], runs: dict[str, tuple[dict[float, tq.TriLevel], tq.TriLevel | None]], *, smoke: bool,
    info: dict[str, Any], ai_in: AiInputs | None, zero: dict[str, Any] | None,
    stress: dict[str, dict[str, Any]] | None, oi_windows: Sequence[tuple[datetime, datetime]] | None, oi_source: dict[str, Any] | None,
    flat: Sequence[tuple[int, int]], elapsed: float, listing: pl.DataFrame | None, window_kind: dict[str, str] | None = None,
    xai: Sequence[XaiUnit] = (), rule_regime: dict[str, Any] | None = None,
    vip0: Mapping[str, tq.TriLevel] | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容）。

    顶层各小节是**中位重复单元**（基准档净夏普居中的集成组；不挂 AI 腿时就是规则三腿）的完整三支柱汇总（与 ``T3_ASVOL`` 同一
    ``build_summary``， pillars / account / yearly 换成四支柱口径）加 AI 腿小节；``groups`` 是各重复单元的紧凑摘要（含日收益序列）；
    ``aggregate`` 是跨重复单元的中位数与 ``[min, max]``；``gate_3`` 按跨重复单元的中位数判定，另列每个单元是否通过。
    ``window_kind``（``{"label", "note"}``）只给历史研究对照窗之外的窗口（阶段十二-B 盲测），写进汇总供报告抬头使用。
    """
    tri = params.tri
    units, fee = params.units, params.tri.carry.cost.fee_perp_one_way
    initial, leverage = tri.carry.account.initial_equity, tri.carry.account.max_futures_leverage
    base_tag = tier_tag(fee)
    blocks = {unit: unit_block(levels, maker, leverage=leverage, n_months=tri.n_months) for unit, (levels, maker) in runs.items()}
    tags = list(blocks[units[0]]["levels"])
    median_unit = ai.median_seed(blocks, units, base_tag)
    levels, maker = runs[median_unit]
    summary = tq.build_summary(tri, inputs["cta"], inputs["carry"], levels, info, elapsed, inputs["oi"], maker, listing)
    quad = levels[fee].result
    summary["pillars"] = {
        **qp.quad_attribution(quad.ledger, initial_equity=initial),
        "correlation": qp.pillar_correlation(quad.timestamps, quad.equity, quad.ledger, initial_equity=initial),
    }
    summary["account"] = account_block(levels[fee], leverage=leverage)
    summary["yearly"] = qp.yearly_table(quad.timestamps, quad.equity, quad.ledger, initial_equity=initial)
    summary["risks"] = qp.pillar_risks(quad.timestamps, quad.equity, quad.ledger, initial_equity=initial)
    summary["stage"] = params.stage
    summary["config_line"] = config_line(params)
    if rule_regime is not None:  # 阶段二十九 Track 3：规则腿的体制叠加登记（关闭时没有这个键，与阶段十二 ~ 二十八逐字节相同）
        summary["regime_overlay"] = rule_regime
    summary["units"], summary["median_unit"] = list(units), median_unit
    summary["window"]["n_units"] = len(units)
    if window_kind is not None:  # 阶段十二-B 盲测：报告抬头的窗口性质（历史研究对照窗之外的窗口才给）
        summary["window_kind"] = dict(window_kind)
    summary["ai"] = None if ai_in is None else {
        "enabled": True, "model": {"kind": ai_in.params.model_kind, "label": ai_in.params.model_label, "detail": ai_in.params.model_detail()},
        "budget": {key: getattr(ai_in.params.rules, key) for key in AI_BUDGET_KEYS}, "trading": dataclasses.asdict(ai_in.params.rules),
        "groups": ai_in.groups, "reused_predictions_from": ai_in.provenance, "data": ai_in.info, "s_vol_source": "ai_attributed",
        "ensemble_groups": [list(group) for group in ai_in.params.ensemble_groups or ()],
    }
    if ai_in is not None and params.group_preds:  # 阶段二十四 Track 3 (A)：组级预测的读取方式（正式 = 尾部子窗闸；冒烟 = 进程内训练）；关闭时没有这个键
        summary["ai"]["group_preds_mode"] = q24.GROUP_MODE if ai_in.provenance else GROUP_MODE_SMOKE
    if ai_in is not None and params.panel_variant:
        summary["ai"]["panel_variant"] = params.panel_variant
    if ai_in is not None and ai_in.regime is not None:  # 阶段二十四 Track 3 (A)：AI 腿的 Regime 序列在回放窗口上的只读描述（关闭时没有这个键）
        first, last = ai_in.dense.hour_index(tri.carry.oos_start), ai_in.dense.hour_index(tri.carry.oos_end)
        summary["ai"]["regime"] = {
            "mode": ai_in.regime.mode, "code": bt.REGIME_CODE[ai_in.regime.mode], "defillama_lag": ai_in.regime.defillama_lag, "rule": bt.REGIME_RULE,
            "panel": ai_in.regime_panel, **ai_in.regime.window(first, max(first, last)),
        }
    if params.internal_netting:  # 阶段二十四 Track 3 (B)：各重复单元各成本档的轧差返还与节省名义（跨组中位数与最小 ~ 最大）
        summary["netting"] = {
            tag: _compact(
                blocks, tag, ("netting_fee_rebate", "netting_notional_saved", "netting_share_of_fees", "netting_n_hours_with_netting", "netting_identity_error"), "account",
            )
            for tag in tags
        }
    if params.spot_collateral_ratio != 0.0:  # 阶段二十七 Track 3：统一保证金参考的登记（Classic 时没有这个键）
        summary["spot_collateral_ratio"] = {
            "ratio": params.spot_collateral_ratio, "read_only_reference": True,
            "rule": "futures_equity = USDT 现金 + ratio × 现货市值 + 全部永续腿浮盈；保证金率、30% 警戒线与 2.2× / 2.5× 杠杆线都读折算后的权益",
        }
    if params.maker_fill_model != qp.MAKER_IDEAL:  # 阶段二十四 Track 3 (C)：maker 档的触价撮合披露（ideal 时没有这个键）
        summary["maker_fill_model"] = {
            "model": params.maker_fill_model,
            "units": {unit: blocks[unit]["levels"][bt.MAKER].get("maker_fill_model") for unit in units} if bt.MAKER in tags else {},
            "rule": "买入 low < open / 卖出 high > open 严格击穿按 open + Maker 费率成交，否则按该小时 close + Taker 费率回退；紧急成交不变",
        }
    summary["ai_leg"] = blocks[median_unit]["levels"][base_tag].get("ai_leg")
    if params.extra_ai:  # 阶段二十五：扩展腿的登记（挂了才有这些键；summary["ai"] 仍是全部 AI 腿的聚合）
        summary["ai"]["n_legs"] = 1 + len(params.extra_ai)
        units_facts: dict[str, dict[str, dict[str, Any]]] = {}
        identity: dict[str, float] = {}
        for unit, block in blocks.items():
            for tag, level_block in block["levels"].items():
                for name, facts in level_block.get("xai_legs", {}).items():
                    units_facts.setdefault(name, {}).setdefault(unit, {})[tag] = facts
                    identity[name] = max(identity.get(name, 0.0), abs(float(facts.get("identity_error", 0.0))))
        summary["extra_ai_legs"] = {
            one.name: {
                "name": one.name, "source": one.source.as_posix(), "budget": one.budget,
                "budget_values": {key: getattr(one.settings.rules, key) for key in AI_BUDGET_KEYS},
                "regime": None if one.inputs.regime is None else {
                    "mode": one.inputs.regime.mode, "code": bt.REGIME_CODE[one.inputs.regime.mode],
                    "defillama_lag": one.inputs.regime.defillama_lag, "rule": bt.REGIME_RULE, "panel": one.inputs.regime_panel,
                    **one.inputs.regime.window(
                        one.inputs.dense.hour_index(tri.carry.oos_start),
                        max(one.inputs.dense.hour_index(tri.carry.oos_start), one.inputs.dense.hour_index(tri.carry.oos_end)),
                    ),
                },
                "reused_predictions_from": one.inputs.provenance,
                "units": units_facts.get(one.name, {}),
                "identity_error": identity.get(one.name, 0.0),
            }
            for one in xai
        }
        summary["ai_legs_detail"] = blocks[median_unit]["levels"][base_tag].get("ai_legs_detail")  # 主腿单独 + 各扩展腿 + 相关矩阵（基准档中位单元）
    summary["groups"] = blocks
    if vip0 is not None:  # 阶段三十三 Track 1B：VIP0 0.02% 触价 Maker 档的读数（配置了 cost.maker_vip0 才有这个键）
        vip_blocks: dict[str, Any] = {}
        for unit in units:
            level = vip0[unit]
            res = level.result
            blk: dict[str, Any] = {
                "cost_perp_one_way": level.cost_perp_one_way, "metrics": {key: level.metrics.get(key) for key in LEVEL_METRICS},
                "n_trades": {
                    "cta": cp.closed_trades(res.cta_result.trades).height, "carry": lv.closed_trades(res.carry_result.trades).height,
                    "oi": ov.closed_trades(res.oi_result.trades).height, "ai": None if res.ai_result is None else int(res.ai_result.counts["n_fills"]),
                },
                "pillars": qp.quad_attribution(res.ledger, initial_equity=initial),
                "account": account_block(level, leverage=leverage),
                "daily": daily_series(level, initial_equity=initial),
            }
            if res.ai_result is not None:
                blk["ai_leg"] = ai_leg_block(res, n_months=tri.n_months)
            if res.filter_audit is not None:
                blk["filter_audit"] = res.filter_audit
            if res.ai_execution is not None:
                blk["ai_execution"] = res.ai_execution
            if res.fill_model is not None:
                blk["maker_fill_model"] = res.fill_model
            vip_blocks[unit] = blk
        summary["vip0_maker"] = {"cost_perp_one_way": params.vip0_maker_cost.fee_perp_one_way if params.vip0_maker_cost else None, "groups": vip_blocks}
    account_keys = ACCOUNT_SPREAD_KEYS + (ACCOUNT_AI_KEYS if ai_in is not None else ())
    if params.guard is not None:  # 阶段十二-B：降杠杆统计的跨集成组中位数与最小 ~ 最大（未开启时键集不变）
        account_keys += tuple(key for key in blocks[units[0]]["levels"][base_tag]["account"] if key.startswith("deleverage_"))
    summary["aggregate"] = {
        "units": list(units), "median_unit": median_unit,
        "levels": {tag: _compact(blocks, tag, LEVEL_METRICS, "metrics") for tag in tags},
        "pillars": {tag: _compact(blocks, tag, (*STRESS_PILLARS[:5], *SHARE_KEYS), "pillars") for tag in tags},
        "account": {tag: _compact(blocks, tag, account_keys, "account") for tag in tags},
    }
    aggregate = summary["aggregate"]["levels"][base_tag]
    every = {}
    for unit in units:
        sharpe, drawdown = _pick_metric(blocks[unit], base_tag, "sharpe"), _pick_metric(blocks[unit], base_tag, "max_drawdown")
        every[unit] = {
            "sharpe": sharpe, "max_drawdown": drawdown,
            "passed": bool(sharpe is not None and sharpe >= SHARPE_FLOOR and drawdown is not None and drawdown >= MAX_DRAWDOWN_FLOOR),
        }
    summary["gate_3"] = {
        "sharpe_floor": SHARPE_FLOOR, "max_drawdown_floor": MAX_DRAWDOWN_FLOOR, "cost_tag": base_tag, "median_unit": median_unit,
        "median_sharpe": aggregate["sharpe"]["median"], "median_max_drawdown": aggregate["max_drawdown"]["median"],
        "median_sharpe_range": [aggregate["sharpe"]["min"], aggregate["sharpe"]["max"]],
        "median_max_drawdown_range": [aggregate["max_drawdown"]["min"], aggregate["max_drawdown"]["max"]],
        "passed": bool(
            aggregate["sharpe"]["median"] is not None and aggregate["sharpe"]["median"] >= SHARPE_FLOOR
            and aggregate["max_drawdown"]["median"] is not None and aggregate["max_drawdown"]["median"] >= MAX_DRAWDOWN_FLOOR
        ),
        "units": every, "passed_every_unit": all(item["passed"] for item in every.values()),
    }
    summary["zero_regression"] = zero
    summary["stress_replays"] = None if stress is None else {
        "cost_tag": base_tag, "oi_window_source": oi_source,
        "oi_windows": [[start.isoformat(), end.isoformat()] for start, end in oi_windows or ()],
        "ai_flat_windows": [[ai_in.dense.time_of(first).isoformat(), ai_in.dense.time_of(last).isoformat()] for first, last in flat] if flat else [],
        "scenarios": {},
    }
    if stress is not None:
        assert summary["stress_replays"] is not None
        for name, label in SCENARIO_LABELS.items():
            live = {unit: stress[unit]["scenarios"][name] for unit in units if stress[unit]["scenarios"][name] is not None}
            if not live:
                summary["stress_replays"]["scenarios"][name] = None  # 没有可屏蔽的窗口（命令行没给 AI 窗口，或 OI 事件不足 2 个）
                continue
            summary["stress_replays"]["scenarios"][name] = {
                "label": label, "units": {unit: {key: value for key, value in item.items() if key != "level"} for unit, item in live.items()},
                "metrics": {key: _spread([item["metrics"][key] for item in live.values()]) for key in GATE_METRICS},
                "pillars": {key: _spread([item["pillars"][key] for item in live.values()]) for key in STRESS_PILLARS[:5]},
            }
    return summary


# --------------------------------------------------------------------------------------
# 落盘与端到端入口
# --------------------------------------------------------------------------------------
def _resolved_cta(params: Any) -> dict[str, Any]:
    """CTA 腿的解析后参数（与单支柱 CTA 报告的快照同一规则：阶段五 / 七的可选字段未启用时不写）。"""
    return cr.yamlable(cp.prune_optional(cr.yamlable(dataclasses.asdict(params))))


def _resolved_ai_block(cfg_ai: dict[str, Any], settings: ai.AiParams) -> dict[str, Any]:
    """主 AI 腿（或一条扩展腿）解析后的参数块（快照 ``resolved`` 段；阶段十三-A / 十三-A2 的开关键只在配置声明了它们时才写，
    重新渲染仍与历史快照逐字节相同）。"""
    rules = settings.rules
    # 阶段十三-A 的开关键只在该配置声明了它们时才写入：阶段十二的配置与快照都没有这些键，重新渲染仍逐字节相同
    # （阶段十三-A2 的 folds / universe / window 新键同理，folds 段经 AI 线的 fold_section 裁剪）
    switches = ai.strip_phase13_keys(
        cfg_ai, {"universe": dataclasses.asdict(settings.universe), "window": dataclasses.asdict(settings.window), "trading": dataclasses.asdict(rules)}
    )
    return {
        "run": {"name": settings.run_name, "seeds": list(settings.seeds), "ensemble_groups": [list(group) for group in settings.ensemble_groups or ()]},
        "data": {"panel_dir": settings.panel_dir, "start": settings.data_start, "end": settings.data_end, "btc_symbol": settings.btc_symbol},
        "universe": switches["universe"], "folds": ai.fold_section(cfg_ai, settings.folds), "window": switches["window"],
        "model": {"kind": settings.model_kind, **dataclasses.asdict(settings.model_params)}, "trading": switches["trading"],
        "cost": dataclasses.asdict(settings.cost),
    }


def snapshot(cfg: dict[str, Any], params: QuadParams) -> str:
    """``config_snapshot.yaml`` 的正文：运行时读取的原始配置 + 解析后的全部参数（规则三腿各段经各分支的解析器校验，AI 腿经 AI 线解析）。"""
    tri = params.tri
    assert tri.oi is not None
    resolved: dict[str, Any] = {
        "cta": _resolved_cta(tri.cta), "carry": lv.resolved_params(tri.carry), "oi_rev": ov.resolved_params(tri.oi),
        "portfolio": {"s_vol_source": tri.s_vol_source},
    }
    if tri.regime_scale_mode != rg.REGIME_OFF or tri.barbell_components():  # 阶段二十九 Track 3：规则腿体制叠加只在打开时写进快照（全关时键集与此前逐字节相同）
        resolved["portfolio"] = {
            **resolved["portfolio"],
            **({"regime_scale_mode": tri.regime_scale_mode, "regime_targets": list(tri.regime_targets),
                "regime_market_panel": repo_path_text(tri.regime_market_panel)} if tri.regime_scale_mode != rg.REGIME_OFF else {}),
            **({"cta_inverse_r_scale": tri.cta_inverse_r_scale, "oi_dvol_gate_min_pct": tri.oi_dvol_gate_min_pct,
                "tradfi_guard": tri.tradfi_guard,
                "batch3_market_panel": repo_path_text(tri.batch3_market_panel) if tri.tradfi_guard else None} if tri.barbell_components() else {}),
        }
    if params.guard is not None:  # 阶段十二-B 的两个开关只在开启时写进快照（关闭时快照与阶段十二-A 逐字节相同）
        resolved["margin_guard"] = dataclasses.asdict(params.guard)
    if params.ai is not None:
        settings = params.ai
        resolved["ai"] = cr.yamlable(_resolved_ai_block(params.cfg_ai, settings))
        if params.execution_delay_hours:
            resolved["ai"]["execution_delay_hours"] = params.execution_delay_hours
        if params.group_preds:  # 阶段二十四 Track 3 的登记（关闭时快照与阶段十二-B 逐字节相同）
            resolved["ai"]["group_preds_mode"] = True
            if params.reuse_preds_sha256:
                resolved["ai"]["reuse_preds_sha256"] = dict(params.reuse_preds_sha256)
    if params.extra_ai:  # 阶段二十五：扩展腿的解析后参数（挂了才有这个键；路径经 cr.yamlable 记 POSIX 相对文本）
        resolved["extra_ai_legs"] = cr.yamlable([
            {
                "name": name, "reuse_preds": [source.as_posix()], "group_preds_mode": True,
                **({"reuse_preds_sha256": dict(pins)} if pins else {}), "budget": budget,
                **_resolved_ai_block(xcfg, xparams),
            }
            for (name, xparams), source, xcfg, budget, pins in zip(
                params.extra_ai, params.extra_sources, params.extra_cfg, params.extra_budget, params.extra_sha256, strict=True
            )
        ])
    if params.internal_netting:
        resolved["internal_netting"] = True
    if params.maker_fill_model != qp.MAKER_IDEAL:
        resolved["maker_fill_model"] = params.maker_fill_model
    if params.spot_collateral_ratio != 0.0:  # 阶段二十七 Track 3：Classic（0.0）时不写，快照与阶段二十六逐字节相同
        resolved["spot_collateral_ratio"] = params.spot_collateral_ratio
    if not params.carry_enabled:  # 阶段三十三 Track 1A：缺省 true 时不写，快照与阶段三十二逐字节相同
        resolved["carry_enabled"] = False
    if params.smallcap_filter_profile is not None:  # 阶段三十三 Track 1B
        resolved["smallcap_filter_profile"] = params.smallcap_filter_profile
    if params.vip0_maker_cost is not None:  # 阶段三十三 Track 1B（口径 K33-2）
        resolved["maker_vip0"] = {
            "perp_one_way": params.vip0_maker_cost.fee_perp_one_way, "spot_one_way": params.vip0_maker_cost.spot_one_way,
            "perp_taker_one_way": params.vip0_maker_cost.perp_taker_one_way, "spot_taker_one_way": params.vip0_maker_cost.spot_taker_one_way,
        }
    document = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数（cta / carry / oi_rev 三段分别经各分支的解析器校验，ai 段经 AI 线解析；"
                "冒烟运行时 resolved 是缩短后的合成日历）",
        # 阶段二十五：显式写了 ``extra_ai_legs: []`` 的配置与没写这个键的配置是同一个行为（解析器同值），快照也渲染成同一份——
        # 只有空列表被丢掉；任何已有键的取值一字不改（既有配置不含这个键，渲染与阶段二十四逐字节相同）。
        "config": cr.yamlable({key: value for key, value in cfg.items() if key != "extra_ai_legs" or value}), "resolved": resolved,
    }
    return yaml.safe_dump(document, allow_unicode=True, sort_keys=False)


def _write_summary_files(folder: Path, params: QuadParams, summary: dict[str, Any], markdown: str, cfg: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config_snapshot.yaml").write_text(snapshot(cfg, params), encoding="utf-8")
    # 阶段三十四 Step 0（口径 K34-0）：新运行写 summary.json 固定 LF 换行（任意检出 / 平台落盘字节相同）；不重跑、不覆写任何已入库历史 summary.json
    (folder / "summary.json").write_text(json.dumps(cr.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (folder / "summary.md").write_text(markdown, encoding="utf-8")


def _file_tag(tag: str) -> str:
    return tag if tag == bt.MAKER else f"cost{tag.rstrip('%')}"


def save_outputs(
    params: QuadParams, summary: dict[str, Any], runs: dict[str, tuple[dict[float, tq.TriLevel], tq.TriLevel | None]], inputs: dict[str, Any],
    ai_in: AiInputs | None, stress: dict[str, dict[str, Any]] | None, cfg: dict[str, Any], markdown: str,
    xai: Sequence[XaiUnit] = (),
) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。

    中位重复单元沿用三支柱实验的文件名（账户逐小时账本、各档逐日净值、三条规则腿的逐笔记录与成交明细、币池截面）；其余重复单元
    与其余成本档各写一份逐小时账本，AI 腿的成交明细与资金费过滤事件按重复单元、成本档各写一份；压力重放每个场景每个重复单元
    各写一份账本、AI 成交明细与 OI 逐笔记录。阶段二十五的每条扩展腿另写 ``<名字>_monthly_pools.csv`` 与按重复单元、成本档的
    ``<名字>_<单元>_hourly_ledger_<档>.csv``（该腿自己的 xai 列切片）、``<名字>_<单元>_ai_fills_<档>.csv``、
    ``<名字>_<单元>_ai_funding_filter_events_<档>.csv``。
    """
    tri, fee = params.tri, params.tri.carry.cost.fee_perp_one_way
    out_dir = tri.output_dir / tri.run_id
    _write_summary_files(out_dir, params, summary, markdown, cfg)
    median = summary["median_unit"]
    median_levels, median_maker = runs[median]
    base = median_levels[fee]
    result = base.result
    cta_res, carry_res, oi_res = result.cta_result, result.carry_result, result.oi_result
    assert cta_res is not None and oi_res is not None
    result.ledger.write_csv(out_dir / "hourly_ledger.csv")
    nav = pl.DataFrame({"date": cm.daily_equity(result.timestamps, result.equity)[0]})
    for cost, level in sorted(median_levels.items()):
        nav = nav.with_columns(pl.Series(f"portfolio_{cost:.4f}", cm.daily_equity(level.result.timestamps, level.result.equity)[1]))
    if median_maker is not None:
        nav = nav.with_columns(pl.Series("portfolio_maker", cm.daily_equity(median_maker.result.timestamps, median_maker.result.equity)[1]))
    nav.write_csv(out_dir / "daily_nav.csv")
    cta_res.trades.write_csv(out_dir / "cta_trades.csv")
    cta_res.stops.write_csv(out_dir / "cta_stop_history.csv")
    if cta_res.fills is not None and cta_res.fills.height:
        cta_res.fills.write_csv(out_dir / "cta_fills.csv")
    carry_res.trades.write_csv(out_dir / "carry_trades.csv")
    carry_res.fills.write_csv(out_dir / "carry_fills.csv")
    inputs["cta"].pools.write_csv(out_dir / "cta_monthly_pools.csv")
    inputs["carry"].universes.write_csv(out_dir / "carry_monthly_pools.csv")
    oi_res.trades.write_csv(out_dir / "oi_trades.csv")
    oi_res.vol_history.write_csv(out_dir / "oi_vol_scale_history.csv")
    inputs["oi"].universes.write_csv(out_dir / "oi_monthly_pools.csv")
    deleverage = base.result.deleverage
    if deleverage is not None and deleverage["events"]:  # 阶段十二-B：降杠杆的逐次记录（盘后取值、减仓系数、四条腿各自的落袋损益与费用）
        pl.DataFrame(deleverage["events"], orient="row").write_csv(out_dir / "deleverage_events.csv")
    if ai_in is not None:
        pl.DataFrame({
            "month_start": list(ai_in.pools), "members": [" ".join(members) for members in ai_in.pools.values()],
        }).write_csv(out_dir / "ai_monthly_pools.csv")
    for one in xai:  # 阶段二十五：每条扩展腿自己的月度币池（挂了才有文件）
        pl.DataFrame({
            "month_start": list(one.inputs.pools), "members": [" ".join(members) for members in one.inputs.pools.values()],
        }).write_csv(out_dir / f"{one.name}_monthly_pools.csv")
    for unit, (levels, maker) in runs.items():
        for tag, level in [(tier_tag(cost), levels[cost]) for cost in sorted(levels)] + ([(bt.MAKER, maker)] if maker is not None else []):
            if (unit, tag) != (median, tier_tag(fee)):
                level.result.ledger.write_csv(out_dir / f"{unit}_hourly_ledger_{_file_tag(tag)}.csv")
            leg = level.result.ai_result
            if leg is not None:
                leg.fills.write_csv(out_dir / f"{unit}_ai_fills_{_file_tag(tag)}.csv")
                if leg.funding_filter is not None and leg.funding_filter["events"].height:
                    leg.funding_filter["events"].write_csv(out_dir / f"{unit}_ai_funding_filter_events_{_file_tag(tag)}.csv")
            for name, extra in level.result.extra_ai_results.items():  # 阶段二十五：扩展腿的账本切片 / 成交明细 / 资金费过滤事件
                level.result.ledger.select(
                    "timestamp", "equity", "futures_equity", *(f"xai_{name}_{key}" for key in qp.XAI_FLOW_KEYS),
                ).write_csv(out_dir / f"{name}_{unit}_hourly_ledger_{_file_tag(tag)}.csv")
                extra.fills.write_csv(out_dir / f"{name}_{unit}_ai_fills_{_file_tag(tag)}.csv")
                if extra.funding_filter is not None and extra.funding_filter["events"].height:
                    extra.funding_filter["events"].write_csv(out_dir / f"{name}_{unit}_ai_funding_filter_events_{_file_tag(tag)}.csv")
    for unit, block in (stress or {}).items():
        for name, scenario in block["scenarios"].items():
            if scenario is None:
                continue
            replay = scenario["level"].result
            assert replay.ai_result is not None and replay.oi_result is not None
            replay.ledger.write_csv(out_dir / f"stress_{name}_{unit}_hourly_ledger.csv")
            replay.ai_result.fills.write_csv(out_dir / f"stress_{name}_{unit}_ai_fills.csv")
            replay.oi_result.trades.write_csv(out_dir / f"stress_{name}_{unit}_oi_trades.csv")
    return out_dir


def save_report(params: QuadParams, summary: dict[str, Any], markdown: str, cfg: dict[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库；缺省 ``reports/joint/<run_id>/``），返回该目录。"""
    folder = params.tri.reports_dir / params.tri.run_id
    _write_summary_files(folder, params, summary, markdown, cfg)
    return folder


def run_phase12a_quad(
    cfg: dict[str, Any], *, perp: pl.DataFrame | None = None, spot: pl.DataFrame | None = None, metrics: pl.DataFrame | None = None,
    smoke: bool = False, save: bool = True, run_id: str | None = None, console: Console | None = None, write_report: bool = True,
    ai_flat_windows: Sequence[tuple[datetime, datetime]] = (), root: Path | str | None = None, stress: bool = True, zero_check: bool = True,
    only_base: bool = False, window_kind: dict[str, str] | None = None,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/joint/*.yaml`` 读出的配置。
        perp / spot / metrics: 直接给入永续 / 现货 / metrics 面板（测试用）；缺省从 ``data.*_panel_dir`` 读取（冒烟模式合成）。
        smoke: 冒烟模式——用合成行情跑通全流程（挂了 AI 腿时在合成面板上把配置里的模型各训一遍），样本外窗口见 :func:`smoke_windows`。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入 ``reports/joint/<run_id>/``（随代码入库），
            冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        run_id: 输出子目录名；缺省为 ``<run_name>``。
        write_report: 是否把运行汇总写入 ``reports/``（命令行 ``--no-reports`` 关闭）。
        ai_flat_windows: 只读压力重放专用的 AI 强制空仓窗口（含两端的自然日）；只能由诊断命令行传入，配置里没有对应的键，
            不进入任何正式计分。缺省为空（不做 AI 强制空仓的两个场景）；不挂 AI 腿时给出窗口直接报错。
        root: 仓库根目录（Q0 自检与压力重放读已入库的 T3_ASVOL 汇总与阶段十一审计；测试时指向临时目录）。
        stress: 是否做双冲击压力重放（阶段十二-B 的实验块不做：OI 事件窗口来自历史研究对照窗的审计汇总）。
        zero_check: 不挂 AI 腿时是否做 Q0 零回归自检（样本外窗口不是 ``T3_ASVOL`` 那一窗的运行必须关掉）。
        only_base: 只跑基准成本档（阶段十二-B 的延迟成交对照）；其余时候跑全部成本档。
        window_kind: ``{"label", "note"}``——历史研究对照窗之外的窗口（阶段十二-B 盲测）在报告抬头用的窗口名称与性质说明。
    """
    started = time.perf_counter()
    root = Path(root).resolve() if root is not None else REPO_ROOT
    con = console or cr.make_console()
    params = load_quad_params(cfg, run_id=run_id)
    if ai_flat_windows and not params.enabled:
        raise ValueError("--ai-flat-window 只对挂了 AI 腿的运行（Q1 / Q2）有意义：本配置 ai.enabled 为 false，没有 AI 腿可以强制空仓")
    if smoke:
        if perp is None or spot is None or metrics is None:
            born = synthetic_markets(params.tri.seed)
            perp = born.perp if perp is None else perp
            spot = born.spot if spot is None else spot
            metrics = born.metrics if metrics is None else metrics
        markets, params = smoke_windows(params, Markets(perp=perp, spot=spot, metrics=metrics))
        perp, spot, metrics = markets.perp, markets.spot, markets.metrics
    elif perp is None or spot is None or metrics is None:
        markets = load_markets(params)
        perp, spot, metrics = markets.perp, markets.spot, markets.metrics
    tri = params.tri
    assert tri.oi is not None
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    if not (first <= tri.carry.oos_start and last >= tri.carry.oos_end):
        raise RuntimeError(
            f"永续面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {tri.carry.oos_start:%Y-%m-%d %H:%M} ~ {tri.carry.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    m_first, m_last = metrics["timestamp"].min(), metrics["timestamp"].max()
    if not (m_first <= tri.carry.oos_start and m_last >= tri.carry.oos_end):
        raise RuntimeError(
            f"metrics 面板时间范围 {m_first:%Y-%m-%d %H:%M} ~ {m_last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口（请先执行 scripts/build_metrics.py --ingest）"
        )
    info = data_info(Markets(perp=perp, spot=spot, metrics=metrics), smoke=smoke, source=tri.cta.panel_dir)
    con.print(
        f"[1/6] 面板就绪：永续 {info['n_perp_rows']:,} 行 / {info['n_perp_symbols']} 个合约，现货 {info['n_spot_rows']:,} 行 / "
        f"{info['n_spot_symbols']} 个现货对，metrics {info['n_metrics_rows']:,} 行 / {info['n_metrics_symbols']} 个合约，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成行情）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print(f"[2/6] 规则三腿：月度币池与信号（CTA Top {tri.cta.universe.top_n} / Carry Top {tri.carry.universe.top_n} / OI Top {tri.oi.universe.top_n}）...")
    inputs = rule_inputs(Markets(perp=perp, spot=spot, metrics=metrics), tri)
    ai_in = None
    xai: tuple[XaiUnit, ...] = ()
    if params.enabled:
        assert params.ai is not None
        con.print(
            f"      AI 腿：{'在合成面板上训练 ' if smoke else '复用本地预测 '}{params.ai.model_label}，{len(params.ai.repetitions)} 个集成组"
            + ("" if smoke else f"（{'、'.join(source.as_posix() for source in params.reuse_preds)}）") + " ..."
        )
        ai_in = ai_inputs(params, smoke=smoke, panel=perp)
        if params.extra_ai:  # 阶段二十五：扩展 AI 腿（与主腿同一套预测两道闸，各自的世界 / 币池 / Regime）
            xai = xai_legs_inputs(params, smoke=smoke, panel=perp)
            con.print(f"      扩展 AI 腿 × {len(xai)}：" + "、".join(f"{one.name}（{one.budget}）" for one in xai) + " ...")
    rule_overlay, rule_registry = tq.build_regime_overlay(tri, inputs["carry"].bars, smoke=smoke)  # 阶段二十九 Track 3：规则腿体制叠加（全关时 None）
    if rule_overlay is not None and not params.enabled and zero_check:
        raise ValueError("规则腿体制叠加打开时不挂 AI 腿的运行没有登记（Q0 零回归自检只对 T3_ASVOL 原配置有意义）")
    if rule_overlay is not None:  # 与三支柱运行的终端提示同一口径
        if tri.regime_scale_mode != rg.REGIME_OFF:
            con.print(
                f"      规则腿外部体制叠加 {rg.REGIME_CODE[tri.regime_scale_mode]}：目标 {'、'.join(tri.regime_targets)}"
                f"（市场面板 {tri.regime_market_panel.name}）"
            )
        for switch in rule_overlay.components:
            con.print(f"      规则腿体制开关 {switch}：{rg.BARBELL_RULE[switch]}（目标 {'、'.join(rg.BARBELL_TARGETS[switch])}）")
    fee = tri.carry.cost.fee_perp_one_way
    tiers = 1 if only_base else len(tri.carry.cost.all_levels) + int(tri.carry.cost.maker_cost is not None and tri.cta_maker_cost is not None)
    con.print(
        f"[3/6] 四支柱统一账户逐小时联合回放 × {tiers} 档费率 × {len(params.units)} 个重复单元（{tri.carry.oos_start:%Y-%m-%d} ~ {tri.carry.oos_end:%Y-%m-%d}）..."
    )
    fill_model = None  # 阶段二十四 Track 3 (C)：maker 档的触价撮合模型（只在该档生效；ideal 时不建）
    if params.maker_fill_model != qp.MAKER_IDEAL and not only_base:
        bars = inputs["carry"].bars
        fill_model = qp.build_bar_touch_model(perp, spot, start=bars.start, n_hours=bars.n_hours)
    runs = {unit: replay_tiers(inputs, params, ai_in, unit, only_base=only_base, fill_model=fill_model, xai=xai, rule_overlay=rule_overlay) for unit in params.units}
    vip0_runs: dict[str, tq.TriLevel] | None = None  # 阶段三十三 Track 1B：VIP0 0.02% 触价 Maker 单档读数（配置了才跑）
    if params.vip0_maker_cost is not None and not only_base:
        con.print("      VIP0 0.02% 触价 Maker 档（cost.maker_vip0）：额外单档完整重放 ...")
        vip0_runs = {}
        for unit in params.units:
            one = replay_vip0(inputs, params, ai_in, unit, fill_model=fill_model, xai=xai, rule_overlay=rule_overlay)
            if one is not None:
                vip0_runs[unit] = one
    zero, replays, oi_windows, oi_source = None, None, None, None  # replays 是压力重放的结果（别与开关参数 stress 重名）
    flat: tuple[tuple[int, int], ...] = ()
    if not params.enabled:
        if not zero_check:
            con.print("[4/6] 不挂 AI 腿：本场的样本外窗口不是 T3_ASVOL 那一窗，不做 Q0 零回归自检")
        else:
            con.print("[4/6] Q0 零回归自检：与 T3_ASVOL 逐小时比较 ...")
            zero = zero_regression(params, inputs, runs[RULE_ONLY][0], runs[RULE_ONLY][1], smoke=smoke, root=root)
    elif not stress:
        con.print("[4/6] 本场不做双冲击压力重放（阶段十二-B 的实验块；OI 事件窗口只属于历史研究对照窗的审计）")
    else:
        assert ai_in is not None
        con.print("[4/6] 双冲击压力重放（只读，不改正式账本）...")
        flat = flat_hours(ai_in.dense, ai_flat_windows)
        rule_only = quad_level(inputs, tri, tri.carry.cost.at(fee), ai_leg=None, cta_cost=fee, oi_cost=fee) if smoke else None
        oi_windows, oi_source = oi_top2_windows(root, smoke=smoke, rule_only=rule_only)
        replays = {unit: stress_replays(inputs, params, ai_in, unit, oi_windows=oi_windows or (), flat=flat, xai=xai, rule_overlay=rule_overlay) for unit in params.units}
    con.print("[5/6] 汇总完成")
    listing = cp.listing_table(perp) if tri.audit_concentration else None
    rule_regime = None
    if rule_overlay is not None:  # 阶段二十九 Track 3：叠加打开时才有这个登记块；中位重复单元与 build_summary 同一选法
        median_levels, _ = runs[ai.median_seed(
            {unit: unit_block(levels, maker, leverage=tri.carry.account.max_futures_leverage, n_months=tri.n_months) for unit, (levels, maker) in runs.items()},
            params.units, tier_tag(fee),
        )]
        rule_regime = tq.regime_summary_block(tri, median_levels, rule_overlay, rule_registry, bar_hours=tri.cta.signals.bar_hours)
    summary = build_summary(
        params, inputs, runs, smoke=smoke, info=info, ai_in=ai_in, zero=zero, stress=replays, oi_windows=oi_windows, oi_source=oi_source,
        flat=flat, elapsed=time.perf_counter() - started, listing=listing, window_kind=window_kind, xai=xai, rule_regime=rule_regime,
        vip0=vip0_runs,
    )
    summary["elapsed_sec"] = time.perf_counter() - started
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    if zero is not None:
        con.print(f"      Q0 零回归自检通过：与 T3_ASVOL 的最大偏差 {zero.get('max_abs_equity_diff', zero.get('max_abs_metric_diff')):.2e}")
    con.print("[6/6] 报告完成")
    for table in cr.rich_tables(qr.report_sections(summary, params)):
        con.print(table)
    if save:
        out_dir = save_outputs(params, summary, runs, inputs, ai_in, replays, cfg, qr.summary_markdown(summary, params), xai=xai)
        report_dir = None if smoke or not write_report else save_report(params, summary, qr.summary_markdown(summary, params), cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        # 阶段二十五 / 二十七：新运行的汇总里路径记仓库相对的 POSIX 文本（口径 K27-14；其余运行名一律原样）
        p25 = str(params.run_id).startswith(("p25_", "p27_"))
        summary["output_dir"] = repo_path_text(out_dir) if p25 else str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = repo_path_text(report_dir) if p25 else str(report_dir)
        if p25:
            summary["data"]["source"] = repo_path_text(summary["data"]["source"])
            for row in (summary.get("extra_ai_legs") or {}).values():
                row["source"] = repo_path_text(row["source"])
            provenance = (summary.get("ai") or {}).get("reused_predictions_from")
            if isinstance(provenance, dict) and isinstance(provenance.get("dir"), str):
                provenance["dir"] = repo_path_text(provenance["dir"])
    return summary


__all__ = [
    "ACCOUNT_AI_KEYS", "AI_BUDGET_KEYS", "GUARD_KEYS", "GATE_METRICS", "LEVEL_METRICS", "REPORT_FILES", "RULE_ONLY", "SCENARIO_LABELS", "STAGE",
    "STAGE_P12B", "STAGE_P25", "STAGE_P26", "STAGE_P27", "STAGE_P28", "STAGE_P29", "STAGE_P30", "T3_ASVOL", "XAI_BUDGET_BASE", "XAI_MAX_LEGS", "XAI_SECTION_KEYS",
    "AiInputs", "Markets", "QuadParams", "XaiUnit", "account_block", "ai_cost", "ai_inputs", "ai_leg_block", "build_summary", "config_line",
    "EARLY_BLIND_WINDOW_KIND", "STAGE_P14", "daily_series", "data_info", "deleverage_account_keys", "flat_hours", "load_markets", "load_quad_params", "make_leg", "oi_top2_windows",
    "quad_level", "replay_tiers", "replay_vip0", "rule_inputs", "run_phase12a_quad", "save_outputs", "save_report", "snapshot", "smoke_windows",
    "stress_replays", "synthetic_markets", "tier_tag", "unit_block", "xai_legs_inputs", "zero_regression",
]
