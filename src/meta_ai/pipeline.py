"""【分支二 · AI Meta-Labeling / 体制识别】端到端编排：候选池 → 16 个因果特征 → Purged Walk-Forward → 乘数表 → 诊断报告。

脚本入口见 ``scripts/run_phase4_meta_ai.py``。全部常数来自锁定配置 ``configs/meta_ai/p4s2_ai_*.yaml``，本模块只负责把各步串起来
并落盘，不提供任何调参入口，也不回放账本。

分支隔离（文件接口）
--------------------
本模块**不导入 ``src.cta``**。它只读分支一导出的候选交易表 ``outputs/p4_cta_ls_fguard_fulltrain/trades.csv``
（P4-Run3 规则从 2023-01-01 起的全部已开仓候选单），产出 ``meta_multipliers.parquet``；回放由分支一的
``scripts/run_phase4_cta.py --entry-multipliers`` 完成，汇总写入 ``reports/meta_ai/<run_id>/``。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：``meta_multipliers.parquet``（给分支一回放的乘数表）、``oos_predictions.parquet``
  （样本外候选单的 16 个特征、所属折、盈利概率与标签）、诊断文件副本；
* ``reports/meta_ai/<run_id>/``（随代码入库）：``ai_diagnostics.json`` / ``ai_diagnostics.md``。

统计口径
--------
* 标签 ``y = 1[net_pnl > 0]`` 取候选池在基准成本（单边 0.08%）+ 真实资金费率下的已实现净损益；窗口末未平仓的候选单只预测、不计指标；
* AUC / Brier 在 12 折样本外预测拼接后的全部带标签候选单上统计，并逐折另报；
* “被跳过 / 放行”与肥尾审计都基于**候选池自己的账本**（未乘 AI 乘数、未做波动率目标），衡量的是映射规则对原始候选单的取舍；
  它们是只读诊断，不参与任何训练或映射。
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from ..config import UTC, get_section, load_config, parse_utc, resolve_path
from ..data.macro import MacroParams, add_macro_states, load_macro_daily, load_macro_params, make_synthetic_macro
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from . import train as mt
from .features import FEATURES, PANEL_COLUMNS, TS_US, BarParams, attach_features, btc_observations, symbol_table

SMOKE_SYMBOLS = 40
SMOKE_HOURS = 24 * 200
REPORT_FILES: tuple[str, ...] = ("ai_diagnostics.json", "ai_diagnostics.md")
DETAIL_FILES: tuple[str, ...] = ("meta_multipliers.parquet", "oos_predictions.parquet")
CANDIDATE_COLUMNS: tuple[str, ...] = ("symbol", "side", "signal_time", "exit_time", "net_pnl", "is_open")
MULTIPLIER_COLUMNS: tuple[str, ...] = ("symbol", "signal_time", "side", "meta_mult")
MAPPING_KEYS: tuple[str, ...] = ("kind", "threshold", "floor", "span")
TAIL_SHARE = 0.05  # 肥尾审计：按单笔净损益排名的前 5%
TAIL_BIG_PNL = 0.03  # 肥尾审计：单笔净损益 > 初始净值的 3%
TOP_IMPORTANCE = 10


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetaParams:
    """分支二配置：``run`` / ``data`` / ``signals`` / ``engine.btc_symbol`` 与 ``meta_ai`` 四段（回放所需的其余段由分支一读取）。"""

    run_id: str
    run_name: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存诊断汇总，随代码入库
    panel_dir: Path
    panel_start: datetime
    panel_end: datetime
    oos_start: datetime
    oos_end: datetime
    smoke_warmup_days: int
    candidates: Path  # 分支一经文件接口导出的候选交易表
    base_config: Path  # 宏观日线与对齐口径的唯一来源（configs/base.yaml）
    btc_symbol: str
    bars: BarParams
    hmm: mt.HmmParams
    walk_forward: mt.WalkForwardParams
    model: mt.ModelParams
    mapping: mt.MappingParams


def _section(cls: type, mapping: Any) -> dict[str, Any]:
    """配置段 → 冻结数据类的构造参数（按字段声明的类型转换），未知键报错。"""
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise ValueError(f"配置段必须是映射，得到 {type(mapping).__name__}")
    spec = cls.__dataclass_fields__
    unknown = sorted(set(mapping) - set(spec))
    if unknown:
        raise ValueError(f"配置段含 {cls.__name__} 不认识的参数: {unknown}")
    out = dict(mapping)
    for key, value in out.items():
        kind = str(spec[key].type)
        if value is None:
            if "None" in kind:
                continue
            raise ValueError(f"{cls.__name__}.{key} 不能为空")
        if kind.split("|")[0].strip() == "int":
            out[key] = int(value)
        elif kind.split("|")[0].strip() == "float":
            out[key] = float(value)
        elif kind.startswith("tuple["):
            out[key] = tuple(value)
    return out


def _whole_hour(ts: datetime, name: str) -> None:
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{name} 必须是 UTC 整点: {ts}")


def load_meta_params(cfg: dict[str, Any], *, run_id: str | None = None) -> MetaParams:
    """把分支二的 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。"""
    if "macro" in cfg:
        raise ValueError("分支配置里不得出现 macro 段：宏观日线与对齐口径只在共享配置 configs/base.yaml 里声明")
    run = get_section(cfg, "run", default={}) or {}
    data = get_section(cfg, "data", default={}) or {}
    panel_start, oos_start, oos_end = parse_utc(data.get("start")), parse_utc(data.get("oos_start")), parse_utc(data.get("oos_end"))
    panel_end = parse_utc(data.get("end"), default=oos_end)
    if panel_start is None or oos_start is None or oos_end is None:
        raise ValueError("配置需要 data.start、data.oos_start 与 data.oos_end")
    for name, ts in (("data.start", panel_start), ("data.oos_start", oos_start), ("data.oos_end", oos_end), ("data.end", panel_end)):
        _whole_hour(ts, name)
    if not panel_start <= oos_start <= oos_end <= panel_end:
        raise ValueError("需要 data.start <= data.oos_start <= data.oos_end <= data.end")
    if data.get("candidates") is None or data.get("base_config") is None:
        raise ValueError("配置需要 data.candidates（分支一导出的候选交易表）与 data.base_config（configs/base.yaml）")
    meta = get_section(cfg, "meta_ai", default={}) or {}
    if not meta.get("mapping"):
        raise ValueError("配置需要 meta_ai.mapping（盈利概率 → 入场权重乘数的映射规则）")
    # signals 段同时供分支一回放使用：entry_score / exit_score 只属于交易规则，与特征无关，这里不读
    signals = {key: value for key, value in (cfg.get("signals") or {}).items() if key not in ("entry_score", "exit_score")}
    btc_symbol = (get_section(cfg, "engine", default={}) or {}).get("btc_symbol")
    if not btc_symbol:
        raise ValueError("配置需要 engine.btc_symbol（HMM 观测与 btc_trend_align 的标的）")
    name = str(run.get("name", "p4s2_ai"))
    return MetaParams(
        run_id=run_id or f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        run_name=name,
        seed=int(run.get("seed", 42)),
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports/meta_ai")),
        panel_dir=resolve_path(data.get("panel_dir", "data/panel")),
        panel_start=panel_start,
        panel_end=panel_end,
        oos_start=oos_start,
        oos_end=oos_end,
        smoke_warmup_days=int(data.get("smoke_warmup_days", 62)),
        candidates=resolve_path(data["candidates"]),
        base_config=resolve_path(data["base_config"]),
        btc_symbol=str(btc_symbol),
        bars=BarParams(**_section(BarParams, signals)),
        hmm=mt.HmmParams(**_section(mt.HmmParams, meta.get("hmm"))),
        walk_forward=mt.WalkForwardParams(**_section(mt.WalkForwardParams, meta.get("walk_forward"))),
        model=mt.ModelParams(**_section(mt.ModelParams, meta.get("model"))),
        mapping=mt.MappingParams(**_section(mt.MappingParams, meta.get("mapping"))),
    )


def config_line(params: MetaParams) -> str:
    """关键设置摘要，如 ``4H · 12 折季度 Purged WF · 2 态高斯 HMM 前向过滤 · LightGBM · 硬过滤 p ≥ 0.38``。"""
    mapping = params.mapping
    rule = f"硬过滤 p ≥ {mapping.threshold:g}" if mapping.kind == mt.HARD_FILTER else f"线性缩放 ({mapping.floor:g}, {mapping.floor + mapping.span:g})"
    return f"{params.bars.bar_hours}H · 2 态高斯 HMM 前向过滤 · {mt.FOLD_MONTHS} 个月一折 Purged WF · LightGBM · {rule}"


# --------------------------------------------------------------------------------------
# 输入
# --------------------------------------------------------------------------------------
def load_candidates(source: str | Path | pl.DataFrame) -> pl.DataFrame:
    """读取分支一导出的候选交易表（CSV 或现成的表），整理成 ``CANDIDATE_COLUMNS``，时间统一成 UTC 毫秒精度。"""
    frame = source if isinstance(source, pl.DataFrame) else pl.read_csv(source, try_parse_dates=True)
    if missing := [name for name in CANDIDATE_COLUMNS if name not in frame.columns]:
        raise ValueError(f"候选交易表缺少列: {missing}（需要 {list(CANDIDATE_COLUMNS)}）")
    out = frame.select(
        pl.col("symbol").cast(pl.String),
        pl.col("side").cast(pl.String),
        pl.col("signal_time").cast(TS_US).cast(pl.Datetime("ms", "UTC")),
        pl.col("exit_time").cast(TS_US).cast(pl.Datetime("ms", "UTC")),
        pl.col("net_pnl").cast(pl.Float64),
        pl.col("is_open").cast(pl.Boolean),
    )
    if out.filter(pl.col("is_open").is_null() | ~pl.col("side").is_in(["long", "short"])).height:
        raise ValueError("候选交易表的 side 只能是 long / short，is_open 不能为空")
    if out.select(pl.struct("symbol", "signal_time", "side").n_unique()).item() != out.height:
        raise ValueError("候选交易表存在重复的 (symbol, signal_time, side)")
    return out


def prepare_candidates(trades: pl.DataFrame) -> pl.DataFrame:
    """候选交易表 → 训练用的行：补标签 ``label``（已平仓为 ``net_pnl > 0``，未平仓为 NaN），按 ``(signal_time, symbol, side)`` 升序。"""
    return trades.with_columns(
        pl.when(~pl.col("is_open")).then((pl.col("net_pnl") > 0).cast(pl.Float64)).otherwise(float("nan")).alias("label")
    ).sort(["signal_time", "symbol", "side"])


def macro_params(base_cfg: dict[str, Any], *, data_end: datetime, file: Path | None = None) -> MacroParams:
    """宏观参数只从共享配置 ``configs/base.yaml`` 解析（``file`` 仅冒烟模式改到临时位置用）。"""
    params = load_macro_params(base_cfg, data_end=data_end)
    return params if file is None else replace(params, file=file)


# --------------------------------------------------------------------------------------
# 只读诊断
# --------------------------------------------------------------------------------------
def _group_stats(frame: pl.DataFrame) -> dict[str, Any]:
    net = frame["net_pnl"]
    return {
        "n": int(frame.height),
        "win_rate": float((net > 0).mean()) if frame.height else None,
        "avg_net_pnl": float(net.mean()) if frame.height else None,
        "sum_net_pnl": float(net.sum()) if frame.height else 0.0,
    }


def selection_stats(oos: pl.DataFrame) -> dict[str, Any]:
    """被跳过单（``meta_mult <= 0``）与放行单（``meta_mult > 0``）在候选池账本上的真实胜率与净损益（只计已平仓）。"""
    closed = oos.filter(~pl.col("is_open")) if oos.height else oos
    return {
        "skipped": _group_stats(closed.filter(pl.col("meta_mult") <= 0)) if closed.height else _group_stats(closed),
        "passed": _group_stats(closed.filter(pl.col("meta_mult") > 0)) if closed.height else _group_stats(closed),
    }


def tail_audit(oos: pl.DataFrame) -> dict[str, Any]:
    """肥尾审计（只读诊断）：大盈利单里被映射规则保留多少笔、剔掉多少笔、被剔掉的那部分合计净损益是多少。

    大盈利单有三种口径：单笔净损益排名前 ``TAIL_SHARE``、单笔净损益 > ``TAIL_BIG_PNL``（初始净值单位）、两者的并集。
    """
    closed = oos.filter(~pl.col("is_open") & pl.col("meta_mult").is_not_null()) if oos.height else oos
    n = closed.height
    if n == 0:
        return {"n_closed": 0}
    pnl = closed["net_pnl"].to_numpy().astype(float)
    ranked = np.argsort(-pnl, kind="stable")[: max(1, math.ceil(TAIL_SHARE * n))]  # 净损益降序的前 ceil(5% × n) 笔
    top = ranked[pnl[ranked] > 0.0]  # 只有盈利单才算“大盈利单”
    big = np.nonzero(pnl > TAIL_BIG_PNL)[0]
    out: dict[str, Any] = {"n_closed": int(n), "top_count": int(top.size)}
    for name, rows in (("top_5pct", top), ("above_3pct", big), ("union", np.union1d(top, big))):
        part = closed[rows] if rows.size else closed.clear()
        kept = part.filter(pl.col("meta_mult") > 0)
        killed = part.filter(pl.col("meta_mult") <= 0)
        out[name] = {
            "n_big": int(part.height),
            "sum_net_pnl": float(part["net_pnl"].sum()) if part.height else 0.0,
            "kept": _group_stats(kept),
            "killed": _group_stats(killed),
        }
    return out


def mapping_stats(mult: np.ndarray) -> dict[str, Any]:
    """乘数表的分布：为 0 / 部分缩放 / 满仓的行数，以及正乘数的均值。"""
    values = np.asarray(mult, dtype=float)
    positive = values[values > 0.0]
    return {
        "n_rows": int(values.size),
        "n_zero": int((values <= 0.0).sum()),
        "n_partial": int(((values > 0.0) & (values < 1.0)).sum()),
        "n_full": int((values >= 1.0).sum()),
        "mean_positive": float(positive.mean()) if positive.size else None,
    }


# --------------------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------------------
def run_phase4_meta_ai(
    cfg: dict[str, Any],
    *,
    candidates: str | Path | pl.DataFrame | None = None,
    panel: pl.DataFrame | None = None,
    macro_daily: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    run_id: str | None = None,
    console: Console | None = None,
    write_report: bool = True,
    smoke_dir: str | Path | None = None,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回诊断字典（见 :func:`build_diagnostics`）。

    Args:
        cfg: ``configs/meta_ai/*.yaml`` 读出的配置。
        candidates: 候选交易表（CSV 路径或现成的表）；缺省读 ``data.candidates``。
        panel / macro_daily: 直接给入面板与宏观日线（测试用）；缺省从共享底座读取。
        smoke: 冒烟模式——合成面板 + 合成宏观日线跑通全流程，产物只写进 ``smoke_dir``（缺省一个用完即删的临时目录），
            绝不写 ``outputs/`` 与 ``reports/``。候选交易表仍需调用方提供（它来自分支一的 CLI）。
        save: 是否落盘。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        console: rich 输出对象；缺省新建。
        write_report: 是否把诊断汇总写入 ``reports/``（冒烟模式恒不写）。
        smoke_dir: 冒烟模式的产物目录。
    """
    con = console or make_console()
    started = time.perf_counter()
    params = load_meta_params(cfg, run_id=run_id)
    if smoke and candidates is None:
        raise ValueError("冒烟模式必须提供候选交易表（它由分支一的 CLI 在同一合成面板上生成，经文件接口传入）")
    with tempfile.TemporaryDirectory(prefix="p4s2_ai_smoke_") as scratch:
        if smoke:
            smoke_dir = Path(smoke_dir) if smoke_dir is not None else Path(scratch)
            params = replace(params, output_dir=smoke_dir, reports_dir=smoke_dir)
        base_cfg = load_config(params.base_config)
        if smoke:
            if panel is None:
                panel = make_synthetic_panel(n_symbols=SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
            first, last = panel["timestamp"].min(), panel["timestamp"].max()
            params = replace(
                params, panel_start=first, panel_end=last,
                oos_start=first + timedelta(days=params.smoke_warmup_days), oos_end=last,
            )
            if macro_daily is None:
                mp = macro_params(
                    base_cfg, data_end=params.panel_end, file=params.output_dir / "unused_macro.parquet",
                )
                macro_daily = add_macro_states(
                    make_synthetic_macro(replace(mp, start=(first - timedelta(days=120)).date()), seed=params.seed), mp
                )
        con.print(
            f"[1/5] 读取候选交易表 {params.candidates if candidates is None else ''} ..."
            + ("（合成面板冒烟，以下指标没有实际意义）" if smoke else "")
        )
        trades = load_candidates(params.candidates if candidates is None else candidates)
        if panel is None:
            con.print("      读取面板 ...")
            panel = read_panel(params.panel_dir, start=params.panel_start, end=params.panel_end, columns=PANEL_COLUMNS)
        if macro_daily is None:
            macro_daily = load_macro_daily(macro_params(base_cfg, data_end=params.panel_end))
        panel = panel.select(PANEL_COLUMNS)
        first, last = panel["timestamp"].min(), panel["timestamp"].max()
        earliest = trades["signal_time"].min()
        if not (first <= earliest and last >= params.oos_end):
            raise RuntimeError(
                f"面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 没有覆盖候选单与样本外窗口"
                f"（最早候选单 {earliest:%Y-%m-%d %H:%M}，样本外终点 {params.oos_end:%Y-%m-%d %H:%M}）"
            )
        frame = prepare_candidates(trades)
        if frame.height == 0:
            raise RuntimeError("候选交易表是空的：请先用分支一 CLI 导出候选池（p4_cta_ls_fguard_fulltrain --no-reports）")
        n_warm = int((frame["signal_time"] < params.oos_start).sum())
        con.print(
            f"      候选单 {frame.height:,} 笔（样本外起点之前 {n_warm:,} 笔只作初始训练集；未平仓 {int(frame['is_open'].sum()):,} 笔只预测不计指标）"
        )
        symbols = sorted(set(frame["symbol"].to_list()) | {params.btc_symbol})
        con.print(f"[2/5] {params.bars.bar_hours}H 柱与指标：{len(symbols)} 个合约（候选单合约 + {params.btc_symbol}）...")
        table = symbol_table(panel, symbols, params.bars)
        con.print("[3/5] 16 个因果特征（含逐折 HMM 前向过滤）+ Purged Walk-Forward ...")
        enriched = attach_features(frame, table, macro_daily, btc_symbol=params.btc_symbol)
        btc_time_us, btc_obs = btc_observations(table, params.btc_symbol)
        result = mt.walk_forward(
            enriched, btc_time_us, btc_obs, params.oos_start, params.oos_end + timedelta(hours=1),
            hmm=params.hmm, model=params.model, wf=params.walk_forward,
        )
        full = mt.finalize_predictions(enriched, result, params.mapping)
        oos = full.filter(pl.col("fold") > 0)
        elapsed = time.perf_counter() - started
        diagnostics = build_diagnostics(params, frame, full, result, macro_daily, elapsed, smoke=smoke)
        con.print(f"[4/5] 汇总完成（用时 {elapsed:.1f}s）")
        for item in render_diagnostics(diagnostics):
            con.print(item)
        if save:
            con.print("[5/5] 写入产物 ...")
            out_dir = save_outputs(params, diagnostics, oos)
            report_dir = save_report(params, diagnostics) if (write_report and not smoke) else None
            diagnostics["output_dir"] = str(out_dir)
            if report_dir is not None:
                diagnostics["report_dir"] = str(report_dir)
            # 落盘之后再记录路径：入库的 ai_diagnostics.json 与 outputs/ 里的内容逐字节相同
            for folder in filter(None, (out_dir, report_dir)):
                (folder / "ai_diagnostics.json").write_text(
                    json.dumps(_jsonable(diagnostics), ensure_ascii=False, indent=2), encoding="utf-8"
                )
            con.print(f"      明细已写入 {out_dir}（不入库）")
            if report_dir is not None:
                con.print(f"      诊断汇总已写入 {report_dir}（随代码入库）")
        return diagnostics


def build_diagnostics(
    params: MetaParams, frame: pl.DataFrame, full: pl.DataFrame, result: mt.WalkForwardResult,
    macro_daily: pl.DataFrame | None, elapsed_sec: float, *, smoke: bool = False,
) -> dict[str, Any]:
    """一次运行的诊断字典（``ai_diagnostics.json`` 的内容）。``frame`` 是全部候选单，``full`` 是带预测的完整表。"""
    oos = full.filter(pl.col("fold") > 0)
    closed = oos.filter(~pl.col("is_open")) if oos.height else oos
    mult = oos["meta_mult"].to_numpy().astype(float) if oos.height else np.array([])
    y = closed["label"].to_numpy().astype(float) if closed.height else np.array([])
    p = closed["p"].to_numpy().astype(float) if closed.height else np.array([])
    folds = result.folds
    panel_info = {
        "n_candidates": int(frame.height),
        "n_warmup": int((frame["signal_time"] < params.oos_start).sum()),
        "n_oos": int(oos.height),
        "n_oos_closed": int(closed.height),
        "n_oos_open": int(oos["is_open"].sum()) if oos.height else 0,
        "n_symbols": int(frame["symbol"].n_unique()),
        "oos_win_rate": float((closed["net_pnl"] > 0).mean()) if closed.height else None,
        "macro_last_date": str(macro_daily["date"].max()) if macro_daily is not None and macro_daily.height else None,
    }
    return {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": bool(smoke),
        "elapsed_sec": elapsed_sec,
        "config_line": config_line(params),
        "candidates": str(params.candidates),
        "window": {
            "panel_start": params.panel_start.isoformat(), "panel_end": params.panel_end.isoformat(),
            "oos_start": params.oos_start.isoformat(), "oos_end": params.oos_end.isoformat(), "n_folds": len(folds),
        },
        "params": {
            "hmm": asdict(params.hmm), "walk_forward": asdict(params.walk_forward), "model": asdict(params.model),
            "mapping": {key: getattr(params.mapping, key) for key in MAPPING_KEYS},
        },
        "features": list(FEATURES),
        "candidates_pool": panel_info,
        "folds": folds,
        "oos": mt.oos_summary(y, p),
        "calibration": mt.calibration_table(y, p),
        "importance": mt.importance_table(result.models)[:TOP_IMPORTANCE],
        "mapping_stats": mapping_stats(mult),
        "selection": selection_stats(oos),
        "tail_audit": tail_audit(oos),
    }


def save_outputs(params: MetaParams, diagnostics: dict[str, Any], oos: pl.DataFrame) -> Path:
    """把乘数表、样本外预测与诊断副本写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (
        oos.select(*MULTIPLIER_COLUMNS, "p", "fold", "net_pnl", "is_open").sort(["signal_time", "symbol", "side"])
        .with_columns(pl.col("signal_time").cast(pl.Datetime("ms", "UTC")))
        .write_parquet(out_dir / "meta_multipliers.parquet")
    )
    oos.write_parquet(out_dir / "oos_predictions.parquet")
    (out_dir / "ai_diagnostics.json").write_text(json.dumps(_jsonable(diagnostics), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "ai_diagnostics.md").write_text(diagnostics_markdown(diagnostics), encoding="utf-8")
    return out_dir


def save_report(params: MetaParams, diagnostics: dict[str, Any]) -> Path:
    """把诊断汇总写入 ``<reports_dir>/<run_id>/``（随代码入库），返回该目录。"""
    folder = params.reports_dir / params.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ai_diagnostics.json").write_text(json.dumps(_jsonable(diagnostics), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "ai_diagnostics.md").write_text(diagnostics_markdown(diagnostics), encoding="utf-8")
    return folder


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


# --------------------------------------------------------------------------------------
# 终端汇总与 Markdown 报告（同一份数据，两种渲染）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Block:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


def make_console() -> Console:
    """终端输出对象：输出被重定向时按 220 列排版；终端编码不了的字符用 ``?`` 代替而不是抛异常。"""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    console = Console()
    if not console.is_terminal:
        console.width = 220
    return console


def _fmt(value: Any, digits: int = 4, *, pct: bool = False, dash: str = "-") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{value:.{digits}%}" if pct else f"{value:.{digits}f}"


def diagnostic_blocks(diagnostics: dict[str, Any]) -> tuple[Block, ...]:
    oos, folds = diagnostics["oos"], diagnostics["folds"]
    fallbacks = sum(1 for row in folds if row["fallback"])
    overview = Block(
        "Walk-Forward 概览",
        ("样本外窗口", "折数", "降级折数", "样本外候选单", "其中已平仓", "样本外基础胜率", "OOS AUC", "OOS Brier", "平均预测概率"),
        (
            (
                f"{diagnostics['window']['oos_start'][:10]} ~ {diagnostics['window']['oos_end'][:10]}", str(len(folds)), str(fallbacks),
                str(diagnostics["candidates_pool"]["n_oos"]), str(oos["n"]), _fmt(oos["base_rate"], 2, pct=True),
                _fmt(oos["auc"]), _fmt(oos["brier"]), _fmt(oos["mean_p"]),
            ),
        ),
        note="AUC / Brier 在各折样本外预测拼接后的全部已平仓候选单上统计；降级折输出训练集基础胜率，不训练模型。",
    )
    fold_rows = tuple(
        (
            str(row["fold"]), row["test_start"][:10], row["test_end"][:10], str(row["n_train"]), _fmt(row["train_base_rate"], 3),
            str(row["n_test"]), str(row["n_test_labeled"]), _fmt(row["test_win_rate"], 3), _fmt(row["auc"]), _fmt(row["brier"]),
            row["fallback"] or "-", str(row["hmm"].get("n_iter", "-")) if row["hmm"].get("available") else "-",
        )
        for row in folds
    )
    fold_block = Block(
        "逐折 Purged Walk-Forward（每折：只用 exit_time < T_k 的已平仓单训练）",
        ("折", "测试起点", "测试终点", "训练笔数", "训练胜率", "测试笔数", "测试已平仓", "测试胜率", "AUC", "Brier", "降级原因", "HMM EM 轮数"),
        fold_rows,
        note="HMM 每折只用 T_k 之前闭合的 BTC 柱做 EM，状态 0 = chop（er_20 均值低）、状态 1 = trend；测试期只做 Forward-Only 过滤。",
    )
    selection, audit = diagnostics["selection"], diagnostics["tail_audit"]
    selection_block = Block(
        "映射规则对候选池的取舍（候选池自己的账本：未乘 AI 乘数、未做波动率目标）",
        ("组", "笔数", "真实胜率", "平均单笔净损益", "累计净损益"),
        (
            ("被跳过（meta_mult ≤ 0）", str(selection["skipped"]["n"]), _fmt(selection["skipped"]["win_rate"], 2, pct=True),
             _fmt(selection["skipped"]["avg_net_pnl"], 5), _fmt(selection["skipped"]["sum_net_pnl"], 2, pct=True)),
            ("放行（meta_mult > 0）", str(selection["passed"]["n"]), _fmt(selection["passed"]["win_rate"], 2, pct=True),
             _fmt(selection["passed"]["avg_net_pnl"], 5), _fmt(selection["passed"]["sum_net_pnl"], 2, pct=True)),
        ),
    )
    rows: list[tuple[str, ...]] = []
    for name, label in (("top_5pct", "净损益排名前 5%"), ("above_3pct", "单笔净损益 > +3%"), ("union", "两者并集")):
        part = audit.get(name)
        if part is None:
            continue
        rows.append((
            label, str(part["n_big"]), str(part["kept"]["n"]), str(part["killed"]["n"]), _fmt(part["kept"]["sum_net_pnl"], 2, pct=True),
            _fmt(part["killed"]["sum_net_pnl"], 2, pct=True), _fmt(part["killed"]["avg_net_pnl"], 5),
        ))
    audit_block = Block(
        "肥尾审计（只读诊断）：大盈利单有没有被当成低分单剔掉",
        ("大盈利单口径", "笔数", "保留", "剔除", "保留的累计净损益", "被剔除的累计净损益", "被剔除的平均单笔净损益"),
        tuple(rows),
        note="净损益为候选池账本的初始净值单位；净损益 ≤ 0 的单不会进入任何一种口径。",
    )
    return (overview, fold_block, selection_block, audit_block)


def render_diagnostics(diagnostics: dict[str, Any]) -> list[Table]:
    tables: list[Table] = []
    for block in diagnostic_blocks(diagnostics):
        table = Table(title=block.title, box=None)
        for name in block.header:
            table.add_column(name, justify="right")
        if block.note:
            table.caption = block.note
        for row in block.rows:
            table.add_row(*row)
        tables.append(table)
    return tables


def _md_table(header: tuple[str, ...], rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def diagnostics_markdown(diagnostics: dict[str, Any]) -> str:
    window, pool, stats = diagnostics["window"], diagnostics["candidates_pool"], diagnostics["mapping_stats"]
    header = [
        f"# {diagnostics['run_name']} — 阶段四 Stage 2 分支二 AI Meta-Labeling 诊断",
        "",
        f"- run_id：`{diagnostics['run_id']}`",
        "- 数据：" + ("**合成面板（冒烟测试，指标无实际意义）**" if diagnostics["smoke"] else f"候选池 `{diagnostics['candidates']}`"),
        f"- 样本外窗口：{window['oos_start'][:10]} ~ {window['oos_end'][:10]} UTC，{window['n_folds']} 折；"
        f"候选池共 {pool['n_candidates']:,} 笔（样本外起点之前 {pool['n_warmup']:,} 笔只作初始训练集，样本外 {pool['n_oos']:,} 笔，"
        f"其中已平仓 {pool['n_oos_closed']:,} 笔、期末未平仓 {pool['n_oos_open']:,} 笔只预测不计指标）",
        f"- 设置：{diagnostics['config_line']}",
        f"- 乘数表：{stats['n_rows']:,} 行，为 0 的 {stats['n_zero']:,} 行，部分缩放 {stats['n_partial']:,} 行，满仓 {stats['n_full']:,} 行",
        "",
    ]
    parts = list(header)
    for block in diagnostic_blocks(diagnostics):
        parts += [f"## {block.title}", ""]
        if block.note:
            parts += [block.note, ""]
        parts += [_md_table(block.header, block.rows), ""]
    calibration = diagnostics["calibration"]
    parts += ["## 预测概率校准（样本外已平仓候选单，等频分箱）", ""]
    parts += [_md_table(
        ("档", "笔数", "预测概率区间", "平均预测概率", "真实胜率", "差值（真实 − 预测）"),
        [(str(r["bin"]), str(r["n"]), f"[{r['p_lo']:.3f}, {r['p_hi']:.3f}]", _fmt(r["mean_p"], 3), _fmt(r["win_rate"], 3), _fmt(r["gap"], 3)) for r in calibration],
    ), ""]
    parts += ["## LightGBM 平均特征重要性（各折增益占比的平均，Top 10）", ""]
    parts += [_md_table(
        ("特征", "平均增益占比"),
        [(r["feature"], _fmt(r["mean_gain_share"], 4)) for r in diagnostics["importance"]],
    ), ""]
    parts += ["## 口径说明", "",
              "- 标签取候选池在基准成本（单边 0.08%）+ 真实资金费率下的已实现净损益是否为正；训练集严格满足 `signal_time < T_k` 且 `exit_time < T_k`。",
              "- HMM 每折独立做 EM 与标准化（只用 T_k 之前的 BTC 柱），按状态内 er_20 均值升序锁定编号（0 = chop），测试期只做 Forward-Only 过滤。",
              "- “被跳过 / 放行”与肥尾审计基于候选池自己的账本，衡量映射规则对原始候选单的取舍，不是回放后的组合绩效；回放结果见同目录的 summary。",
              ""]
    return "\n".join(parts)


__all__ = [
    "CANDIDATE_COLUMNS", "DETAIL_FILES", "MULTIPLIER_COLUMNS", "REPORT_FILES", "MetaParams", "build_diagnostics", "config_line",
    "diagnostic_blocks", "diagnostics_markdown", "load_candidates", "load_meta_params", "macro_params", "prepare_candidates",
    "render_diagnostics", "run_phase4_meta_ai", "save_outputs", "save_report", "selection_stats", "tail_audit",
]
