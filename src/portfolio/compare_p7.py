"""【统一账户组合层 · 阶段七】风险平价三支柱精修的横向对比（docs/PHASE7_RISK_PARITY_SPEC.md 第 3 节、任务书第 2 节）。

脚本入口见 ``scripts/compare_phase7.py``。只读取已落盘的 ``reports/<branch>/<run_id>/`` 下的 ``summary.json`` 与
``config_snapshot.yaml``，生成同台对比报告 ``comparison.md`` / ``comparison.json``（默认写入
``reports/portfolio/phase7_risk_parity/``）。本模块只做汇总与排版：不重跑任何实验、不重算回测、不提供调参入口。

同台对比的对象
--------------
* 单支柱：**C1**（阶段五）与 **C3**（C1 + 大盘体制门控做空）；**Y1**（阶段五）与 **Y2**（宽池低门槛高滞回 + 停牌腿基差锚定）；
  **O2**（阶段六，三支柱里 OI 腿的单支柱出处）；
* 统一账户：**P1**（双支柱，阶段五）、**T2**（三支柱，阶段六，``s_vol`` 按账户总权益）与 **T3 / T4 / T5**（阶段七，
  ``s_vol_source = "pillar"``）；
* **BTC 买入持有参照**：取自 C1 汇总里的 ``btc_buy_and_hold``（各场共用同一份，它不依赖交易规则）。

报告的四个部分对应任务书要求汇报的四项：**(a)** 单支柱升级验收（C3 vs C1、Y2 vs Y1）、**(b)** 纯风险平价的边际贡献
（T3 vs T2）、**(c)** 完整三支柱对比（T2 / T3 / T4 / T5）、**(d)** 成本压力测试与正式 Gate 3 判定。

带 † 的本地补算
--------------
阶段六的 T2 汇总里没有各腿的 ``s_vol`` 诊断，阶段五的 Y1 汇总里没有分年度明细；已入库的汇总不得改写，所以这两项由调用方
选择是否用本地 ``outputs/`` 明细补算（缺省不补，报告里带 † 的各格显示 -）：

* ``t2_ledger``：T2 的 ``hourly_ledger.csv``——按与引擎逐步相同的记账规则离线重算 CTA / OI_Rev 两条腿在 ``"account"`` 模式下的
  ``s_vol(t)`` 历史，得到与 T3 的 ``vol_parity`` 同口径的诊断（各腿的定仓参数取 T2 的运行配置快照）；
* ``y1_dir``：Y1 的 ``trades.csv`` 与 ``hourly_ledger.csv``——用与 Y2 汇总 ``yearly_detail`` 同一个函数补算分年度明细。

标注与口径差异
--------------
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
* 资金费净收入与手续费：统一账户（P1 / T2 ~ T5）取账户账本的累计流量；C1 / C3 取 ``flows``，Y1 / Y2 取 ``pnl`` 的 ``*_all``
  项，O2 取 ``pnl`` 的累计项——都含期末未平仓的仓位，口径一致。
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from ..carry import pipeline as lv
from ..carry import report as cr
from ..config import UTC
from ..cta import backtester as cta
from ..cta import pipeline as cp
from ..oi_rev import backtester as ob
from ..oi_rev import pipeline as ov
from . import compare_p6 as p6
from . import tri_pillar as tp
from . import tri_pipeline as tq

REPORT_FILES: tuple[str, ...] = p6.REPORT_FILES
GATE_1_STATUSES: tuple[str, ...] = p6.GATE_1_STATUSES
OUT_DIR = "reports/portfolio/phase7_risk_parity"
TITLE = "阶段七风险平价横向对比（C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5 + BTC 买入持有）"
DAGGER = "†"
FOCUS_YEARS: tuple[int, ...] = p6.FOCUS_YEARS
FOCUS_LABEL = f"{FOCUS_YEARS[0]}–{FOCUS_YEARS[1]} 合计"
PAIR_LABELS: dict[str, str] = p6.PAIR_LABELS
PERIODS: tuple[str, ...] = p6.PERIODS
SINGLE_CTA = ("C1", "C3")  # 单支柱 CTA：多空分腿挂在汇总顶层的 legs
CARRY_RUNS = ("Y1", "Y2")  # 单支柱 Carry
ACCOUNTS = ("P1", "T2", "T3", "T4", "T5")  # 统一账户
PARITY_RUNS = ("T2", "T3", "T4", "T5")  # 有两条方向性腿的统一账户：s_vol 与波动贡献诊断
TRI_RUNS = ("T2", "T3", "T4", "T5")  # 三支柱：CTA 腿多空分腿
GATE_3_RUNS = ("T3", "T4", "T5")  # 规格书的 Gate 3 判定对象
DIFF_PAIRS: tuple[tuple[str, str], ...] = (("C3", "C1"), ("Y2", "Y1"), ("T3", "T2"), ("T4", "T3"), ("T5", "T4"))  # (实验, 基线)
IGNORED_PARAM_KEYS: frozenset[str] = frozenset({"run_name", "run_id", "output_dir", "reports_dir", "audit_concentration", "audit_by_year"})
MISSING = object()  # 逐键比较时表示“一侧没有这个键”

RUNS: tuple[p6.P6Run, ...] = (
    p6.P6Run("C1", "p5_cta_c1_mature_r2", "reports/cta", "cta", "离散突破 CTA + 月度 Top 10（上市满 180 天）——阶段五的单支柱基线"),
    p6.P6Run("C3", "p7_cta_c3_asym_short", "reports/cta", "cta", "C1 + 大盘体制门控做空：BTC 4H 收盘 < EMA120 才允许新开空单"),
    p6.P6Run("Y1", "p5_carry_y1_baseline", "reports/carry", "carry", "Delta 中性期现套利单支柱：Top 15、15% 开仓、5 对 × 12%——阶段五"),
    p6.P6Run(
        "Y2", "p7_carry_y2_broad", "reports/carry", "carry",
        "宽池低门槛高滞回：Top 30、8% 开仓 / 2%·0% 平仓、最短持仓 7 天、6 对 × 10%、停牌腿基差锚定",
    ),
    p6.P6Run("O2", "p6_oirev_o2_long_only", "reports/oi_rev", "oi_rev", "OI 爆仓出清单支柱（纯多头），总杠杆上限 0.90——阶段六"),
    p6.P6Run(
        "P1", "p5_port_p1_carry_c1", "reports/portfolio", "portfolio",
        "统一账户双支柱：Carry 5 × 9% = 45% + C1（总杠杆上限 1.0）——阶段五",
    ),
    p6.P6Run(
        "T2", "p6_port_t2_tri_pillar_o2", "reports/portfolio", "portfolio",
        "统一账户三支柱：Carry 45% + CTA C1（上限 0.90、目标波动 18%）+ OI_Rev O2（上限 0.60、目标波动 12%），s_vol 按账户总权益——阶段六",
    ),
    p6.P6Run(
        "T3", "p7_port_t3_rp_base", "reports/portfolio", "portfolio",
        "Carry Y1 45% + CTA C1（目标波动 10%）+ OI_Rev O2（目标波动 10%），s_vol_source: pillar——纯风险平价对照",
    ),
    p6.P6Run(
        "T4", "p7_port_t4_rp_full", "reports/portfolio", "portfolio",
        "Carry Y2 48% + CTA C3（大盘门控做空，目标波动 10%）+ OI_Rev O2（目标波动 10%），s_vol_source: pillar——完整风险平价三支柱",
    ),
    p6.P6Run(
        "T5", "p7_port_t5_rp_long_cta", "reports/portfolio", "portfolio",
        "Carry Y2 48% + 纯多 CTA（allow_short: false，目标波动 10%）+ OI_Rev O2（目标波动 10%），s_vol_source: pillar——纯多 CTA 消融",
    ),
)

PERF_HEADER = ["实验", "总收益", "净年化", "年化波动", "净夏普", "Calmar", "最大回撤", "realized BTC beta", "BTC 日收益相关系数"]
LEG_HEADER = ["实验", "腿", "已平仓笔数", "胜率", "价格损益", "资金费率收支", "手续费", "累计净损益", "平均持仓小时", "平均单币权重"]
GATE_HEADER = ["实验", "慢速 EMA 的 4H 柱数", "4H 决策点数", "BTC 收在 EMA 下方", "BTC 当根缺失 / 均线预热期", "被拦下的空头候选开仓数"]
CARRY_HEADER = [
    "实验", "配对段数", "期末未平仓", "平均持仓小时", "平均持仓天数", "平均 / 最高现货占用率", "资金费率收入", "四腿手续费",
    "资金费收入 ÷ 手续费", "基差损益", "保证金减半次数",
]
DETAIL_HEADER = [
    "实验", "年度", "小时数", "开仓段数", "已平仓段数", "开仓配对的平均持仓天数", "平均现货占用率", "最高现货占用率", "资金费率收支",
    "四腿费用",
]
S_VOL_HEADER = [
    "实验", "s_vol 的日收益来源", "CTA 目标波动", "CTA s_vol 平均（预热后）", "CTA s_vol 最小 / 最高", "CTA 已平仓平均权重",
    "OI_Rev 目标波动", "OI_Rev s_vol 平均（预热后）", "OI_Rev s_vol 最小 / 最高", "OI_Rev 已平仓平均权重",
]
RISK_HEADER = [
    "实验", "CTA 年化波动", "Carry 年化波动", "OI_Rev 年化波动", "CTA 波动贡献占比", "Carry 波动贡献占比", "OI_Rev 波动贡献占比",
    "账户年化波动", "CTA 盈亏占比", "Carry 盈亏占比", "OI_Rev 盈亏占比",
]
FOCUS_HEADER = ["实验", "年度", "净值倍数", "CTA 贡献", "Carry 贡献", "OI_Rev 贡献", *PAIR_LABELS.values()]
CONC_HEADER = [
    "对象", "单位", "标的数", "记录数", "净利最大的标的", "标的累计净损益", "占全部净利", "占盈利标的净利合计",
    "前 5 标的占盈利合计", "净利最大的单笔", "前 5 笔占全部净利", "开仓距首根 K 线最小天数",
]
DASHES = p6.DASH


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _run_of(code: str) -> p6.P6Run:
    return next(run for run in RUNS if run.code == code)


def _summary_path(run: p6.P6Run, root: Path) -> Path:
    return root / run.folder / run.run_id / "summary.json"


def load_run(run: p6.P6Run, root: Path) -> dict[str, Any]:
    """一场实验的对比指标：阶段六 :func:`compare_p6.load_run` 的全部字段，外加阶段七的汇总才有的键（未启用时为 ``None``）。"""
    entry = p6.load_run(run, root)
    summary = p6._read_summary(_summary_path(run, root))  # 上面那次读取不返回原始汇总，这里再读一次
    legs = summary["legs"] if run.kind == "cta" else summary.get("cta_legs") if run.kind == "portfolio" else None
    detail = summary.get("yearly_detail")
    entry.update(
        legs=legs, short_gate=summary.get("short_gate"), vol_parity=summary.get("vol_parity"), yearly_detail=detail,
        yearly_detail_source="summary" if detail is not None else None,
    )
    return entry


def t2_account_vol_block(root: Path, ledger_path: Path, *, avg_cta_weight: float | None, avg_oi_weight: float | None) -> dict[str, Any]:
    """T2†：由 T2 的本地逐小时账本离线重算 ``"account"`` 模式下两条腿的 ``s_vol`` 诊断（与 T3 汇总里的 ``vol_parity`` 同构）。"""
    if not ledger_path.exists():
        raise FileNotFoundError(f"找不到 T2 的逐小时账本: {ledger_path}")
    snapshot_path = _summary_path(_run_of("T2"), root).parent / "config_snapshot.yaml"
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    params = tq.load_tri_params(snapshot["config"])  # 各腿的定仓参数取 T2 的运行配置快照（已入库）
    ledger = pl.read_csv(ledger_path, try_parse_dates=True)
    initial = params.carry.account.initial_equity
    equity, timestamps = ledger["equity"].to_numpy(), ledger["timestamp"]
    history = {
        "cta": tp.vol_history_from_equity(
            timestamps, equity, initial_equity=initial, bar_hours=params.cta.signals.bar_hours,
            vol_scale=partial(cta.vol_scale, sizing=params.cta.sizing),
        ),
        "oi": tp.vol_history_from_equity(
            timestamps, equity, initial_equity=initial, bar_hours=params.oi.signals.bar_hours,
            vol_scale=partial(ob.vol_scale, sizing=params.oi.sizing),
        ),
    }
    return tp.vol_parity_block(
        ledger, s_vol_source="account", initial_equity=initial,
        cta={"history": history["cta"], "sizing": params.cta.sizing, "avg_weight": avg_cta_weight},
        oi={"history": history["oi"], "sizing": params.oi.sizing, "avg_weight": avg_oi_weight},
    )


def y1_yearly_detail(folder: Path) -> list[dict[str, Any]]:
    """Y1†：由 Y1 的本地 ``trades.csv`` 与 ``hourly_ledger.csv`` 补算分年度明细（与 Y2 汇总里的 ``yearly_detail`` 同一个函数）。"""
    ledger_path, trades_path = folder / "hourly_ledger.csv", folder / "trades.csv"
    missing = [path for path in (ledger_path, trades_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"找不到 Y1 的本地明细: {missing}")
    return lv.yearly_detail(pl.read_csv(ledger_path, try_parse_dates=True), pl.read_csv(trades_path, try_parse_dates=True))


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def resolved_params(run: p6.P6Run, root: Path) -> dict[str, Any]:
    """某场已入库实验的解析后参数（点号路径 → 取值）：把 ``config_snapshot.yaml`` 的 ``config`` 段交给当前的参数解析器。"""
    path = _summary_path(run, root).parent / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"缺少实验的运行配置快照: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["config"]
    loader = {"cta": cp.load_cta_params, "carry": lv.load_carry_params, "oi_rev": ov.load_oi_params, "portfolio": tq.load_tri_params}[run.kind]
    return _flatten(cr.yamlable(asdict(loader(cfg))))


def _format_value(value: Any) -> str:
    if value is MISSING:
        return "（无此键）"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def param_differences(root: Path, base_code: str, code: str) -> list[dict[str, Any]]:
    """两场实验的解析后参数逐键比较，只列取值不同的键（运行信息类字段不计）——受控实验“只差哪几个常数”的核对表。"""
    base, new = resolved_params(_run_of(base_code), root), resolved_params(_run_of(code), root)
    return [
        {"pair": f"{code} vs {base_code}", "key": key, "base": base.get(key, MISSING), "new": new.get(key, MISSING)}
        for key in sorted(set(base) | set(new))
        if key.rsplit(".", 1)[-1] not in IGNORED_PARAM_KEYS and base.get(key, MISSING) != new.get(key, MISSING)
    ]


def build_comparison(
    root: Path, *, gate_1: str = "unknown", gate_1_note: str = "", t2_ledger: Path | None = None, y1_dir: Path | None = None,
) -> dict[str, Any]:
    """读取十场的汇总与配置快照，整理成对比报告的数据（见 :func:`comparison_markdown`）。

    Args:
        gate_1 / gate_1_note: Gate 1 的状态与备注（由调用方如实告知）。
        t2_ledger: T2 的本地 ``hourly_ledger.csv``；给出时补算 T2† 的 ``s_vol`` 诊断。
        y1_dir: Y1 的本地明细目录；给出时补算 Y1† 的分年度明细。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    runs = [load_run(run, root) for run in RUNS]
    windows = {(row["window"]["oos_start"], row["window"]["oos_end"], row["window"]["n_days"]) for row in runs}
    if len(windows) != 1:
        raise ValueError(f"各场的样本外窗口不一致: {sorted(windows)}")
    by_code = {row["code"]: row for row in runs}
    supplements: list[dict[str, str]] = []
    if t2_ledger is not None:
        t2 = by_code["T2"]
        t2["vol_parity"] = t2_account_vol_block(
            root, Path(t2_ledger), avg_cta_weight=t2["trades"]["cta"]["avg_weight"], avg_oi_weight=t2["trades"]["oi_rev"]["avg_weight"],
        )
        supplements.append({"code": "T2", "path": p6._relative(Path(t2_ledger)), "note": "两条腿的 s_vol 诊断由该逐小时账本离线重算"})
    if y1_dir is not None:
        by_code["Y1"].update(yearly_detail=y1_yearly_detail(Path(y1_dir)), yearly_detail_source="local")
        supplements.append({"code": "Y1", "path": p6._relative(Path(y1_dir)), "note": "分年度明细由该目录的逐笔记录与逐小时账本补算"})
    c1 = by_code["C1"]
    return {
        "title": TITLE,
        "generated_at": datetime.now(UTC).isoformat(),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "window": runs[0]["window"],
        "runs": runs,
        "btc_buy_and_hold": {"label": p6.BTC_LABEL, **c1["btc_buy_and_hold"], "source_run": c1["run_id"]},
        "supplements": supplements,
        "param_differences": [row for code, base in DIFF_PAIRS for row in param_differences(root, base, code)],
        "reports_root": p6._relative(root),
    }


# --------------------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------------------
_num, _pct, _x, _pass, _table = p6._num, p6._pct, p6._x, p6._pass, p6._table


def _signed(value: Any, digits: int = 2, suffix: str = "") -> str:
    return DASHES if p6._blank(value) else f"{value:+.{digits}f}{suffix}"


def _perf_row(code: str, run: dict[str, Any]) -> list[str]:
    return p6._perf_row(code, run["metrics"])


def _shift_note(label: str, base: dict[str, Any], new: dict[str, Any]) -> str:
    """两场实验的净夏普 / 最大回撤 / 年化对照（“T3 相对 T2”一类的边际变化）。"""
    old, fresh = base["metrics"], new["metrics"]
    blank = p6._blank
    sharpe = None if blank(old["sharpe"]) or blank(fresh["sharpe"]) else fresh["sharpe"] - old["sharpe"]
    drawdown = None if blank(old["max_drawdown"]) or blank(fresh["max_drawdown"]) else fresh["max_drawdown"] - old["max_drawdown"]
    return (
        f"- {label}：净夏普 {_num(old['sharpe'])} → {_num(fresh['sharpe'])}（{_signed(sharpe)}），最大回撤 {_pct(old['max_drawdown'])} → "
        f"{_pct(fresh['max_drawdown'])}（{_signed(None if drawdown is None else drawdown * 100.0)} 个百分点，正值为回撤变浅），"
        f"净年化 {_pct(old['ann_return'])} → {_pct(fresh['ann_return'])}，年化波动 {_pct(old['ann_vol'])} → {_pct(fresh['ann_vol'])}。"
    )


def _leg_rows(code: str, legs: dict[str, Any] | None) -> list[list[str]]:
    """某一实验 CTA 腿的多空两行。"""
    if not legs:
        return [[code, "多头腿 / 空头腿", *(["-"] * (len(LEG_HEADER) - 2))]]
    return [
        [
            code, label, str(leg["n_trades"]), _pct(leg["win_rate"]), _pct(leg["sum_price_pnl"]), _pct(leg["sum_funding_pnl"]),
            _pct(leg["sum_fees"]), _pct(leg["sum_net_pnl"]), _num(leg["avg_holding_hours"], 1), _pct(leg["avg_weight"]),
        ]
        for label, leg in (("多头腿", legs["long"]), ("空头腿", legs["short"]))
    ]


def _gate_row(code: str, gate: dict[str, Any] | None) -> list[str]:
    if not gate:
        return [code, *(["-"] * (len(GATE_HEADER) - 1))]
    below = gate["n_below"] / gate["n_decisions"] if gate["n_decisions"] else None
    return [
        code, str(gate["ema_bars"]), str(gate["n_decisions"]), f"{gate['n_below']}（{_pct(below)}）", str(gate["n_missing"]),
        str(gate["n_blocked"]),
    ]


def _carry_row(run: dict[str, Any]) -> list[str]:
    pnl, trades, account = run["pnl"], run["trades"], run["account"]
    hours = trades["avg_holding_hours"]
    ratio = pnl["sum_funding_pnl_all"] / pnl["sum_fees_all"] if pnl["sum_fees_all"] else None
    return [
        run["code"], str(trades["n_trades"]), str(trades["n_open_end"]), _num(hours, 1), _num(None if hours is None else hours / 24.0, 1),
        f"{_pct(account['avg_spot_utilization'])} / {_pct(account['max_spot_utilization'])}", _pct(pnl["sum_funding_pnl_all"]),
        _pct(pnl["sum_fees_all"]), _num(ratio, 2), _pct(pnl["sum_basis_pnl_all"]), str(trades["n_halvings"]),
    ]


def _detail_code(run: dict[str, Any]) -> str:
    """分年度明细的来源标记：汇总里自带的不加标记，由本地明细补算的记 †。"""
    return run["code"] if run.get("yearly_detail_source") == "summary" else f"{run['code']}{DAGGER}"


def _detail_cells(code: str, label: str, rows: list[dict[str, Any]]) -> list[str]:
    """若干年度明细行的合计：笔数与流量直接相加，平均持仓按开仓段数加权，平均现货占用率按小时数加权。"""
    n_entries = sum(row["n_entries"] for row in rows)
    hours = sum(row["n_hours"] for row in rows)
    holding = sum((row["avg_holding_days"] or 0.0) * row["n_entries"] for row in rows) / n_entries if n_entries else None
    utilization = sum((row["avg_spot_utilization"] or 0.0) * row["n_hours"] for row in rows) / hours if hours else None
    return [
        code, label, str(hours), str(n_entries), str(sum(row["n_exits"] for row in rows)), _num(holding, 1), _pct(utilization),
        _pct(max((row["max_spot_utilization"] for row in rows), default=None)), _pct(sum(row["sum_funding_pnl"] for row in rows)),
        _pct(sum(row["sum_fees"] for row in rows)),
    ]


def _detail_rows(run: dict[str, Any]) -> list[list[str]]:
    code, rows = _detail_code(run), run["yearly_detail"]
    if not rows:
        return [[code, *(["-"] * (len(DETAIL_HEADER) - 1))]]
    out = [
        [
            code, str(row["year"]), str(row["n_hours"]), str(row["n_entries"]), str(row["n_exits"]), _num(row["avg_holding_days"], 1),
            _pct(row["avg_spot_utilization"]), _pct(row["max_spot_utilization"]), _pct(row["sum_funding_pnl"]), _pct(row["sum_fees"]),
        ]
        for row in rows
    ]
    out.append(_detail_cells(code, FOCUS_LABEL, [row for row in rows if row["year"] in FOCUS_YEARS]))
    return out


def _parity_code(run: dict[str, Any]) -> str:
    block = run["vol_parity"]
    return run["code"] if block and block["s_vol_source"] == "pillar" else f"{run['code']}{DAGGER}"


def _s_vol_row(run: dict[str, Any]) -> list[str]:
    block = run["vol_parity"]
    if not block:
        return [_parity_code(run), *(["-"] * (len(S_VOL_HEADER) - 1))]
    cta_leg, oi_leg = block["cta"], block["oi"]
    return [
        _parity_code(run), "各支柱自身的归因日收益" if block["s_vol_source"] == "pillar" else "账户总权益的日收益",
        _pct(cta_leg["vol_target_ann"], 0), _num(cta_leg["avg_scale_warm"], 4),
        f"{_num(cta_leg['min_scale'], 4)} / {_num(cta_leg['max_scale'], 4)}", _pct(cta_leg["avg_weight"]),
        _pct(oi_leg["vol_target_ann"], 0), _num(oi_leg["avg_scale_warm"], 4),
        f"{_num(oi_leg['min_scale'], 4)} / {_num(oi_leg['max_scale'], 4)}", _pct(oi_leg["avg_weight"]),
    ]


def _risk_row(run: dict[str, Any]) -> list[str]:
    block = run["vol_parity"]
    if not block:
        return [_parity_code(run), *(["-"] * (len(RISK_HEADER) - 1))]
    pillars = run["pillars"]
    return [
        _parity_code(run), _pct(block["cta"]["ann_vol"]), _pct(block["carry"]["ann_vol"]), _pct(block["oi"]["ann_vol"]),
        _pct(block["cta"]["vol_contribution"]), _pct(block["carry"]["vol_contribution"]), _pct(block["oi"]["vol_contribution"]),
        _pct(run["metrics"]["ann_vol"]), _pct(pillars.get("cta_share_of_pnl")), _pct(pillars.get("carry_share_of_pnl")),
        _pct(pillars.get("oi_share_of_pnl")),
    ]


def _year(row: dict[str, Any]) -> int:
    return int(str(row["period"]).split("-")[0])


def _focus_row(run: dict[str, Any], row: dict[str, Any]) -> list[str]:
    pairs = row.get("correlation") or {}
    return [
        run["code"], row["period"], _x(row["nav"]), _pct(row.get("cta_contribution")), _pct(row.get("carry_contribution")),
        _pct(row.get("oi_contribution")), *(_num(pairs.get(key), 3) for key in PAIR_LABELS),
    ]


def _btc_stress_cells(btc: dict[str, Any]) -> list[str]:
    stress = {p6._cost_key(row["cost_one_way"]): row for row in btc["stress"]}
    return [
        f"{_num(stress[cost]['sharpe'])} / {_pct(stress[cost]['max_drawdown'])} / {_pct(stress[cost]['ann_return'])}"
        if cost in stress else DASHES
        for cost in map(p6._cost_key, p6.STRESS_COSTS)
    ]


def _concentration_rows(by_code: dict[str, dict[str, Any]]) -> list[list[str]]:
    rows = [
        p6._concentration_rows(code, by_code[code]["concentration"], unit="配对" if code in CARRY_RUNS else "合约")
        for code in ("C1", "C3", "Y1", "Y2", "O2")
    ]
    for code in ACCOUNTS:
        conc = by_code[code]["concentration"] or {}
        rows += [p6._concentration_rows(f"{code} · CTA 腿", conc.get("cta"), unit="合约")]
        rows += [p6._concentration_rows(f"{code} · Carry 腿", conc.get("carry"), unit="配对")]
        if conc.get("oi_rev") is not None:
            rows += [p6._concentration_rows(f"{code} · OI_Rev 腿", conc.get("oi_rev"), unit="合约")]
    return rows


def comparison_markdown(report: dict[str, Any]) -> str:
    runs: list[dict[str, Any]] = report["runs"]
    window, gate, btc = report["window"], report["gate_1"], report["btc_buy_and_hold"]
    by_code = {row["code"]: row for row in runs}
    btc_base = next((row for row in btc["stress"] if p6._cost_key(row["cost_one_way"]) == p6.BASE_COST), {})
    gate_note = f"；{gate['note']}" if gate["note"] else ""
    lines = [f"# {report['title']}", ""]
    lines += [
        f"- 生成时间：{report['generated_at']}",
        f"- Gate 1（防泄露与账务单元测试全绿）：**{p6.GATE_1_LABELS[gate['status']]}**（{gate['status']}{gate_note}）",
        f"- 样本外窗口（各场与 BTC 买入持有相同）：{p6._clock(window['oos_start'])} ~ {p6._clock(window['oos_end'])} UTC，"
        f"{window['n_days']} 天",
        f"- 成本：基准档永续单边 {p6.BASE_COST:.2%}（Carry 现货单边 = 1.25 ×），压力测试永续 "
        f"{' / '.join(f'{cost:.2%}' for cost in p6.STRESS_COSTS)}，全部扣除真实资金费率",
    ]
    if report["supplements"]:
        lines += [f"- {item['code']}{DAGGER} 本地补算：{item['note']}（`{item['path']}`，不入库的明细）" for item in report["supplements"]]
    else:
        lines.append(
            f"- 没有 {DAGGER} 本地补算：T2 的各腿 s_vol 诊断与 Y1 的分年度明细各格为 -（需要 T2 的逐小时账本与 Y1 的本地明细）"
        )
    lines += ["", "## 实验矩阵", ""]
    lines += _table(
        ["实验", "run_id", "策略构成", "Gate 3"],
        [[row["code"], f"`{row['run_id']}`", row["change"], _pass(row["gate_3"])] for row in runs],
    )
    lines += [
        "",
        "五场受控消融各自只相对基线改一组常数：C3 相对 C1 开大盘门控；Y2 相对 Y1 改币池、门槛、滞回与仓位并启用停牌腿基差锚定；"
        "T3 相对 T2 把 `s_vol` 改成各支柱自身口径并换定仓常数（策略规则不变）；T4 相对 T3 开大盘门控并把 Carry 换成 Y2；"
        "T5 相对 T4 关闭 CTA 做空。下表由各场入库的运行配置快照逐键比较得出，是这五组“只差哪些键”的核对结果。",
        "",
        "### 受控差异（两场实验的解析后参数逐键比较，只列取值不同的键；运行信息类字段不计）",
        "",
    ]
    lines += _table(
        ["对照", "参数", "基线取值", "本实验取值"],
        [[row["pair"], f"`{row['key']}`", _format_value(row["base"]), _format_value(row["new"])] for row in report["param_differences"]],
    )

    # ---- (a) 单支柱升级验收 ----
    lines += ["", "## (a) 单支柱升级验收", "", "### C3 vs C1：大盘体制门控做空（基准成本档）", ""]
    lines += _table(PERF_HEADER, [_perf_row(code, by_code[code]) for code in SINGLE_CTA])
    lines += ["", "C3 只在刚闭合的 4H 柱上 BTC 收盘低于 EMA120 时才允许新开空单；多单逻辑、定仓与币池都不变。", ""]
    lines += _table(LEG_HEADER, [cells for code in SINGLE_CTA for cells in _leg_rows(code, by_code[code]["legs"])])
    lines += [
        "",
        "只计已平仓的记录；单位为初始净值，资金费率收支 + 为收入、- 为付息。累计净损益 = 价格损益 + 资金费率收支 − 手续费。",
        "",
        "大盘门控的决策点计数：",
        "",
    ]
    lines += _table(GATE_HEADER, [_gate_row("C3", by_code["C3"]["short_gate"])])
    lines += [
        "",
        "被拦下的空头候选开仓数 = 已通过冷却期、趋势确认等其它过滤、走到定仓一步却因 BTC 没有收在 EMA 下方的空头开仓指令数"
        "（BTC 当根缺失或均线在预热期同样不放行）。",
        "",
        "### Y2 vs Y1：宽池低门槛高滞回（基准成本档）",
        "",
    ]
    lines += _table(CARRY_HEADER, [_carry_row(by_code[code]) for code in CARRY_RUNS])
    lines += [
        "",
        "资金费率收入与四腿手续费取汇总里的 `*_all` 项（含期末未平仓的配对），单位为初始净值；平均持仓按已平仓段数计算。",
        "",
        "分年度明细：",
        "",
    ]
    lines += _table(DETAIL_HEADER, [cells for code in CARRY_RUNS for cells in _detail_rows(by_code[code])])
    lines += [
        "",
        "开仓段数与平均持仓按开仓时刻所在年度统计；资金费率收支与四腿费用是该年度逐小时流量的合计；现货占用率 = 现货市值 / 总权益。"
        f"“{FOCUS_LABEL}”一行：笔数与流量相加，平均持仓按开仓段数加权，平均现货占用率按小时数加权。",
        "",
        "## (b) 纯风险平价的边际贡献（T3 vs T2）",
        "",
    ]
    lines += _table(PERF_HEADER, [_perf_row(code, by_code[code]) for code in ("T2", "T3")])
    lines += ["", _shift_note("T3 相对 T2（只改 s_vol 来源与两条方向性腿的定仓常数，策略规则不变）", by_code["T2"], by_code["T3"]), ""]
    lines += ["各腿的 `s_vol` 与平均权重（基准成本档）：", ""]
    lines += _table(S_VOL_HEADER, [_s_vol_row(by_code[code]) for code in PARITY_RUNS])
    lines += [
        "",
        "s_vol 平均取预热期（完整日不足 `vol_min_days`，此时 s_vol = 1）之后的全部 4H 决策点的算术平均；"
        "`account` 模式下两条腿都按账户总权益的日收益算 s_vol，`pillar` 模式下各按本支柱归因日收益算，缩放公式与单支柱引擎相同。",
        "",
        "自身波动与波动贡献占比（日收益 r_p = 支柱当日损益 / 前一日收盘总权益）：",
        "",
    ]
    lines += _table(RISK_HEADER, [_risk_row(by_code[code]) for code in PARITY_RUNS])
    lines += [
        "",
        "年化波动 = 该支柱归因日收益全程的样本标准差 × √365；波动贡献占比 = cov(r_p, r_total) / var(r_total)（r_total 是账户日收益），"
        "三条腿之和为 1，已计入支柱之间的相关；盈亏占比 = 该支柱累计损益 / 全账户累计损益。",
        "",
        "## (c) 完整三支柱对比（T2 / T3 / T4 / T5）",
        "",
        "### 核心 OOS 绩效（基准成本档：永续 0.08% / Carry 现货 0.10% + 真实资金费率）",
        "",
    ]
    lines += _table(PERF_HEADER, [p6._perf_row(row["code"], row["metrics"]) for row in runs] + [p6._perf_row(p6.BTC_LABEL, btc_base)])
    lines += [""]
    lines += [_shift_note(f"{code} 相对 T2", by_code["T2"], by_code[code]) for code in ("T3", "T4", "T5")]
    lines += [_shift_note("T5 相对 T4（彻底关闭 CTA 做空 vs 大盘门控做空）", by_code["T4"], by_code["T5"]), ""]
    lines += [
        "绩效指标在日权益序列（UTC 每日 23:00）上按 365 天年化，定义与裁判层一致；统一账户是三条腿在同一现金与保证金池里联合回放的"
        "结果，不是各策略收益率的事后线性相加。",
        "",
    ]
    lines += ["### 统一账户诊断：三支柱归因、资金费、手续费、保证金与名义杠杆（基准成本档，初始净值单位）", ""]
    lines += _table(
        p6.ACCOUNT_HEADER,
        [p6._standalone_cells(by_code[code]) for code in ("C1", "C3", "Y1", "Y2", "O2")]
        + [p6._account_cells(by_code[code]) for code in ACCOUNTS],
    )
    lines += [
        "",
        "累计损益 = 已实现损益 − 手续费 + 资金费率收支 + 期末浮动，全部含期末未平仓的仓位；单支柱各行只填自己那一支柱的列"
        "（P1 没有 OI 腿，该列为 -）。期货保证金率 = Futures_Equity / 全账户永续名义（Futures_Equity = USDT 现金 + 全部永续浮盈，"
        "现货市值不计入；名义是 Carry 空头 + CTA + OI_Rev 的合计）；盘后低于 30% 时下一小时开盘只把 Carry 配对减半。",
        "",
        "### 三支柱日收益相关系数矩阵（统一账户，全样本，基准成本档）",
        "",
    ]
    for code in ACCOUNTS:
        corr = by_code[code]["pillars"]["correlation"]
        matrix = corr.get("matrix")
        labels = corr.get("labels") or ["CTA", "Carry"]
        if matrix is None:  # 阶段五的双支柱汇总只有两支柱的相关系数
            matrix = [[1.0, corr.get("rho")], [corr.get("rho"), 1.0]]
        lines += p6._matrix_table(f"{code}（{corr.get('n_days', 0)} 天）", matrix, labels)
    lines += ["日收益 = 该支柱当日损益 / 前一日收盘总权益；某一支柱在窗口内没有盈亏（方差为 0）时它与别人的相关系数记 -。", ""]
    lines += ["分年度的两两相关系数：", ""]
    lines += _table(
        ["实验", "区间", *PAIR_LABELS.values()],
        [
            [code, row["period"], *(_num((row.get("correlation") or {}).get(key), 3) for key in PAIR_LABELS)]
            for code in ACCOUNTS for row in by_code[code]["yearly"]
        ],
    )
    lines += ["", "### 分年度三支柱贡献（统一账户，基准成本档）", ""]
    lines += _table(
        ["实验", "区间", "净值倍数", "CTA 贡献", "Carry 贡献", "OI_Rev 贡献"],
        [
            [code, row["period"], _x(row["nav"]), _pct(row.get("cta_contribution")), _pct(row.get("carry_contribution")),
             _pct(row.get("oi_contribution"))]
            for code in ACCOUNTS for row in by_code[code]["yearly"]
        ],
    )
    lines += [
        "",
        "贡献 = 该支柱当年损益 / 年初总权益，三者之和 = 当年净值倍数 − 1。",
        "",
        f"{FOCUS_YEARS[0]} 与 {FOCUS_YEARS[1]} 两个年度的单独对照（净值倍数、三支柱贡献与当年的两两相关系数）：",
        "",
    ]
    lines += _table(
        FOCUS_HEADER,
        [_focus_row(by_code[code], row) for code in TRI_RUNS for row in by_code[code]["yearly"] if _year(row) in FOCUS_YEARS],
    )
    lines += ["", "### 统一账户里 CTA 腿的多空分腿与大盘门控（基准成本档，已平仓）", ""]
    lines += _table(LEG_HEADER, [cells for code in TRI_RUNS for cells in _leg_rows(code, by_code[code]["legs"])])
    lines += ["", "CTA 腿已平仓记录的分腿统计，单位为初始净值；T5 的 CTA 腿关闭了做空，空头腿为 0 笔。", "", "大盘门控的决策点计数：", ""]
    lines += _table(GATE_HEADER, [_gate_row(code, by_code[code]["short_gate"]) for code in GATE_3_RUNS])
    lines += ["", "### 单币 / 单笔利润集中度审计（基准成本档，全部已平仓记录）", ""]
    lines += _table(CONC_HEADER, _concentration_rows(by_code))
    lines += [
        "",
        "占比的分母是全部已平仓净损益（或盈利标的净损益合计），净损益合计不为正时为 -。"
        "“开仓距首根 K 线最小天数”核对上市门槛：各腿都要求标的在月初决策时已上市满 180 天。",
        "",
        "## (d) 成本压力测试与小资金 Maker 调仓专项档（净夏普 / 最大回撤 / 净年化，各档均已扣除真实资金费率）",
        "",
    ]
    lines += _table(
        ["实验", *[f"{cost:.2%}" for cost in p6.STRESS_COSTS], "Maker 专项档"],
        [[row["code"], *p6._stress_cells(row)] for row in runs] + [[p6.BTC_LABEL, *_btc_stress_cells(btc), DASHES]],
    )
    lines += [
        "",
        "每一档都独立重跑完整账本。Maker 专项档：常规调仓永续 0.03% / Carry 现货 0.075%，紧急平仓（CTA 与 OI_Rev 的止损和缺线强平、"
        "期现脱锚、保证金减半）永续 0.08% / Carry 现货 0.10%；各腿的常规调仓同样在下一根 1H open 以市价成交，按 Maker 费率计是"
        "规格书给定的乐观假设。",
        "",
        "### Gate 3 正式判定（仅认基准成本档：永续 0.08% / Carry 现货 0.10%）",
        "",
    ]
    gate_rows = []
    for row in runs:
        acceptance = row["acceptance"] or {}
        m = row["metrics"]
        gate_rows.append([
            f"**{row['code']}**" if row["code"] in GATE_3_RUNS else row["code"], _num(m.get("sharpe")), _pass(acceptance.get("sharpe_ge_1.5")),
            _pct(m.get("max_drawdown")), _pass(acceptance.get("max_drawdown_within_20pct")), _pass(row["gate_3"]),
        ])
    lines += _table(["实验", "净夏普", "净夏普 ≥ 1.5", "最大回撤", "最大回撤 ≤ 20%", "Gate 3"], gate_rows)
    lines += [
        "",
        f"Gate 3 = 3 年样本外净夏普 ≥ 1.5 且最大回撤 ≤ 20%；规格书的判定对象是 {' / '.join(GATE_3_RUNS)} 的基准成本档，"
        "其余各行只作对照。",
        "",
        "## 分年度净值倍数（基准成本档）",
        "",
    ]
    lines += _table(
        ["实验", *PERIODS, "全期"],
        [[row["code"], *p6._yearly_cells(row["yearly"])] for row in runs] + [[p6.BTC_LABEL, *p6._yearly_cells(btc["yearly"])]],
    )
    lines += [
        "",
        "倍数 = 区间末权益 / 区间首权益（首段年初取初始净值），全期 = 各段连乘。",
        "",
        "## 口径说明",
        "",
        "- 十场实验的规则常数全部来自锁定配置，没有搜参；各场的样本外窗口、成本档与 BTC 买入持有参照完全相同。",
        "- T3 / T4 / T5 里 CTA 与 OI_Rev 的 `s_vol` 各按本支柱自身的归因日收益计算（当日损益 / 前一日收盘总权益，只看已结束的完整日），",
        "  Carry 不做波动率定仓；账户级 2.2× 永续名义上限在决策时点约束各腿的新增加仓，保证金率低于 30% 时只把 Carry 配对减半。",
        "- 大盘门控只用决策时刻之前已闭合的 4H 柱：BTC 收盘 < EMA120 才允许新开空单，BTC 当根缺失或均线在预热期不放行；"
        "已持有的空单不因此强平。",
        "- 停牌腿基差锚定（Y2 / T4 / T5）：永续腿停牌缺线而现货腿有效时，永续腿的强平价与盯市价 = 现货价 × M × (1 + 最后有效基差)；"
        "两条腿都缺线时仍按各自最后有效收盘价（Y1 / T2 / T3 的原口径）。",
        "- Carry 的资金费：结算小时结束时仍持有的空头入账，结算小时开盘才建仓的配对不计当小时；CTA 与 OI_Rev 的资金费：结算小时",
        "  结束时仍持有的仓位入账，在结算小时开盘建仓的仓位承担当小时结算（与分支一同一口径）。三条腿各自全额计费，同一币种上的",
        "  相反仓位不做撮合省费。",
        f"- {DAGGER} 补算只读本地 `outputs/` 明细、不改任何已入库汇总：T2 的 s_vol 诊断由其逐小时账本按引擎的记账规则离线重算"
        "（OI 腿与 T2 当时落盘的 `oi_vol_scale_history.csv` 逐行一致），Y1 的分年度明细用与 Y2 同一个函数。",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(cr.jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "comparison.md"


__all__ = [
    "ACCOUNTS", "CARRY_RUNS", "DIFF_PAIRS", "DAGGER", "FOCUS_YEARS", "GATE_1_STATUSES", "GATE_3_RUNS", "IGNORED_PARAM_KEYS", "MISSING",
    "OUT_DIR", "PARITY_RUNS", "PERIODS", "REPORT_FILES", "RUNS", "SINGLE_CTA", "TITLE", "TRI_RUNS", "build_comparison", "comparison_markdown",
    "load_run", "param_differences", "resolved_params", "t2_account_vol_block", "write_report", "y1_yearly_detail",
]
