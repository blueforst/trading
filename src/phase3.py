"""阶段三端到端流程编排（实验层）。脚本入口见 ``scripts/run_phase3.py``。

流程：面板 + 宏观日线 → 内存常驻数据集（10 通道序列、裁判层标签、季度扩展滚动切分）→ 逐折（可选 Stage 1 预训练）
Stage 2 训练 → 测试窗推理 → 拼出各相位的样本外预测 → **锁定裁判层**（Top-K 多空 + 信号 EMA + 资金费率账本 + 四档成本
压力测试）→ 指标与报告。

模型只输出 ``(timestamp, symbol, score)``；从 :func:`src.pipeline.backtest_predictions` 起的评估与报告和阶段一共用同一套代码
（``src/pipeline.py``），所以两个阶段的样本外指标是同一口径、同一排版。本模块不做任何调参：全部超参来自配置文件。

断点续训（``--resume``）以折为单位：每折训练完立即落盘最优权重（``checkpoints/fold_XX.pt``）与该折的样本外预测；
续训时指纹（模型 / 损失 / 训练 / 切分参数 + 数据范围 + 种子）一致的已完成折直接读回，不再训练。

复用样本外预测（``--reuse-predictions <dir>``，docs/PHASE3_V2_SPEC.md 第 2 节）：两个配置只在 ``judge.portfolio``（或
``judge.cost``）上不同、模型与训练 / 切分的指纹完全一致时，可以从另一个运行的产物目录读回各折的样本外预测，只重跑
锁定裁判层的组合、账本与报告，不再训练；指纹不一致直接报错，不会悄悄回退去训练。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import yaml
from rich.console import Console

from .config import UTC, parse_utc, resolve_path
from .data.macro import MacroParams, add_macro_states, load_macro_daily, load_macro_params, make_synthetic_macro
from .data.panel_builder import read_panel
from .data.synthetic import make_synthetic_panel
from .dl.dataset import MAIN_HORIZON, NET_RETURN_COL, VOL_SCALED_CLIP, FoldSplit, PanelDataset, SampleParams, SplitParams
from .dl.losses import LossParams
from .dl.model import HEADS, ModelParams, STFModel
from .dl.pretrain import PretrainParams, pretrain_encoder
from .dl.train import VAL_METRIC_LABELS, TrainParams, fit_fold, predict, setup_runtime
from .factors.registry import compute_factors
from .judge import backtester as bt
from .judge import labels as lb
from .judge import metrics as mt
from .judge import portfolio as pf
from .judge import splitter as sp
from .judge import universe as un
from .pipeline import (
    OffsetResult,
    Section,
    WalkForwardResult,
    _acceptance_section,
    _fmt,
    _portfolio_label,
    _rich_table,
    _section,
    _test_window,
    backtest_predictions,
    build_summary,
    evaluate,
    evaluation_sections,
    fit_eval_window,
    make_console,
    markdown_report,
    nav_frame,
    previous_month_end,
    save_report,
    yearly_table,
)

BTC_SYMBOL = "BTC/USDT:USDT"
CHECKPOINT_FORMAT = 1
ACCEPTANCE_TITLE = "验收门槛（与阶段一相同的门槛，用于同口径对比）"
OOS_COLUMNS = ("timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok", "score")  # 各相位样本外预测的固定列
FUNDING_LAST_COL = "funding_last"  # 严格截至 t 的最近一次非零结算资金费率（空头负费率保护用）

# --smoke-test 的固定缩小配置（docs/PHASE3_STF_SPEC.md 第 4 节第 2 点）：合成面板 20 币、T = 64、2 轮、2 折。
# 合成面板只有 20 个币、可交易的一般不足 20 个，所以同时调低“不调仓”的门槛，让组合层真正被跑到。
SMOKE_SYMBOLS = 20
SMOKE_HOURS = 24 * 280  # 3 个月训练 + 2 个季度测试
SMOKE_SEQ_LEN = 64
SMOKE_EPOCHS = 2
SMOKE_FOLDS = 2
SMOKE_TRAIN_MONTHS = 3
SMOKE_MIN_UNIVERSE = 10
SMOKE_MACRO_WARMUP_DAYS = 130  # 20 日均线 + 60 日 Z-Score 窗口约需 115 个自然日

FOLD3_SCHEMA: dict[str, pl.DataType] = {
    "fold": pl.Int32,
    "train_start": pl.Datetime("us", "UTC"),
    "train_end": pl.Datetime("us", "UTC"),
    "test_start": pl.Datetime("us", "UTC"),
    "test_end": pl.Datetime("us", "UTC"),
    "n_train_sections": pl.Int64,
    "n_valid_sections": pl.Int64,
    "n_train": pl.Int64,  # 训练截面上 5 个目标齐全的 (截面, 合约) 数
    "n_test": pl.Int64,  # 该相位测试窗内的样本外行数
    "n_test_valid": pl.Int64,
    "best_epoch": pl.Int32,
    "epochs_run": pl.Int32,
    "valid_rank_ic": pl.Float64,
    "valid_metric": pl.Float64,  # 选最优轮所用的验证集指标（TrainParams.val_metric）在最优那一轮的取值
    "pretrain_epochs": pl.Int32,
    "pretrain_last_loss": pl.Float64,
    "pretrain_n_windows": pl.Int64,
    "test_rank_ic": pl.Float64,
    "test_net_rank_ic": pl.Float64,
    "elapsed_sec": pl.Float64,
    "peak_vram_mib": pl.Float64,
    "resumed": pl.Boolean,
}


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Phase3Params:
    panel_dir: Path
    eval_start: datetime
    eval_end: datetime
    offsets: tuple[int, ...]
    freq_hours: int
    label: lb.LabelParams
    universe: un.UniverseParams
    portfolio: pf.PortfolioParams
    cost: bt.CostParams
    macro: MacroParams
    model: ModelParams
    loss: LossParams
    train: TrainParams
    pretrain: PretrainParams
    split: SplitParams
    sample: SampleParams
    aux_horizons: tuple[int, ...]
    n_symbols_max: int
    run_name: str
    run_id: str
    seed: int
    output_dir: Path
    reports_dir: Path
    btc_symbol: str = BTC_SYMBOL
    max_folds: int | None = None  # 只跑前几折（冒烟测试用）；None = 全部


def load_phase3_params(
    cfg: dict[str, Any],
    *,
    offsets: Sequence[int] | None = None,
    run_id: str | None = None,
    smoke: bool = False,
    proxy: str | None = None,
) -> Phase3Params:
    """把阶段三的 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。``smoke=True`` 时套用缩小配置。"""
    if unknown := sorted(set(cfg) - {"run", "data", "macro", "judge", "phase3"}):
        raise ValueError(f"配置含阶段三不认识的顶层段: {unknown}")
    run, data, judge, p3 = (cfg.get(key) or {} for key in ("run", "data", "judge", "phase3"))
    p3_keys = {"offsets", "seq_len", "n_symbols_max", "aux_horizons", "splitter", "sample", "model", "loss", "train", "pretrain"}
    if unknown := sorted(set(p3) - p3_keys):
        raise ValueError(f"配置段 phase3 含不认识的参数: {unknown}")
    data_start = parse_utc(data.get("start"))
    if data_start is None:
        raise ValueError("配置缺少 data.start")
    eval_start = parse_utc(data.get("eval_start"), default=data_start)
    if eval_start < data_start:
        raise ValueError("data.eval_start 不能早于 data.start")
    eval_end = parse_utc(data.get("end")) or previous_month_end(datetime.now(UTC))
    if eval_end <= eval_start:
        raise ValueError("data.end 必须晚于评估起点 data.eval_start")
    universe = _section(un.UniverseParams, judge.get("universe"))
    universe["stablecoin_bases"] = frozenset(universe.get("stablecoin_bases", un.DEFAULT_STABLECOIN_BASES))
    label = lb.LabelParams(
        hold_hours=int(judge.get("hold_hours", MAIN_HORIZON)),
        exec_price=str(judge.get("exec_price", "open")),
        **_section(lb.LabelParams, {k: v for k, v in (judge.get("label") or {}).items() if k != "exec_price"}),
    )
    loss_sec = dict(p3.get("loss") or {})
    if "head_weights" in loss_sec:
        loss_sec["head_weights"] = tuple(float(w) for w in loss_sec["head_weights"])
    if "pnl_ret_clip" in loss_sec:
        loss_sec["pnl_ret_clip"] = tuple(float(v) for v in loss_sec["pnl_ret_clip"])
    model_sec = dict(p3.get("model") or {})
    if "seq_len" in model_sec:
        raise ValueError("序列长度请写在 phase3.seq_len，不要写在 phase3.model 里")
    cost = judge.get("cost") or {}
    name = str(run.get("name", "p3_stf"))
    params = Phase3Params(
        panel_dir=resolve_path(data.get("panel_dir", "data/panel")),
        eval_start=eval_start,
        eval_end=eval_end,
        offsets=tuple(int(o) for o in offsets)
        if offsets
        else tuple(int(o) for o in p3.get("offsets", (judge.get("offset_hours", 0),))),
        freq_hours=int(judge.get("freq_hours", MAIN_HORIZON)),
        label=label,
        universe=un.UniverseParams(**universe),
        portfolio=pf.PortfolioParams(**_section(pf.PortfolioParams, judge.get("portfolio"))),
        cost=bt.CostParams(
            fee_one_way=float(cost.get("fee_one_way", 0.0008)),
            stress_levels=tuple(float(c) for c in cost.get("stress_levels", bt.CostParams().stress_levels)),
        ),
        macro=load_macro_params(cfg, data_end=eval_end, proxy=proxy),
        model=ModelParams(seq_len=int(p3.get("seq_len", 168)), **_section(ModelParams, model_sec)),
        loss=LossParams(**_section(LossParams, loss_sec)),
        train=TrainParams(**_section(TrainParams, p3.get("train"))),
        pretrain=PretrainParams(**_section(PretrainParams, p3.get("pretrain"))),
        split=SplitParams(**_section(SplitParams, p3.get("splitter"))),
        sample=SampleParams(**_section(SampleParams, p3.get("sample"))),
        aux_horizons=tuple(sorted(int(h) for h in p3.get("aux_horizons", (8, 72)))),
        n_symbols_max=int(p3.get("n_symbols_max", 60)),
        run_name=name,
        run_id=run_id or f"{name}_{'smoke_' if smoke else ''}{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        seed=int(run.get("seed", 42)),
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports")),
        max_folds=SMOKE_FOLDS if smoke else None,
    )
    _validate(params)
    if smoke:
        params = replace(
            params,
            model=replace(params.model, seq_len=SMOKE_SEQ_LEN),
            train=replace(params.train, max_epochs=SMOKE_EPOCHS, patience=SMOKE_EPOCHS),
            pretrain=replace(params.pretrain, epochs=SMOKE_EPOCHS),
            split=replace(params.split, train_months=SMOKE_TRAIN_MONTHS, max_train_months=SMOKE_TRAIN_MONTHS),
            portfolio=replace(params.portfolio, min_universe=SMOKE_MIN_UNIVERSE),
        )
    return params


def _validate(params: Phase3Params) -> None:
    """跨配置段的相互约束（各数据类自己能校验的以外）。"""
    if params.label.hold_hours != MAIN_HORIZON or params.freq_hours != MAIN_HORIZON:
        raise ValueError(f"阶段三的主头持有期与调仓周期固定为 {MAIN_HORIZON}H（judge.hold_hours / judge.freq_hours）")
    if params.label.target_mode != "net_funding":
        raise ValueError("阶段三的主头预测资金费率后净收益：judge.label.target_mode 必须是 net_funding")
    longest = max(MAIN_HORIZON, *params.aux_horizons)
    if MAIN_HORIZON in params.aux_horizons or min(params.aux_horizons) < 1:
        raise ValueError(f"phase3.aux_horizons 不能包含主头持有期 {MAIN_HORIZON}，且都必须 >= 1")
    if params.split.embargo_hours < longest:
        raise ValueError(f"隔离期 embargo_hours={params.split.embargo_hours} 必须 >= 最长的持有期 {longest}H")
    if params.universe.top_n > params.n_symbols_max:
        raise ValueError(f"judge.universe.top_n={params.universe.top_n} 不能大于 phase3.n_symbols_max={params.n_symbols_max}")
    for offset in params.offsets:  # 每个相位都要落在采样网格上
        lb.rebalance_mask(params.freq_hours, offset)
        if offset % params.sample.train_stride_hours:
            raise ValueError(f"相位 offset={offset} 必须能被 phase3.sample.train_stride_hours={params.sample.train_stride_hours} 整除")


def fingerprint(params: Phase3Params, panel: pl.DataFrame, macro_daily: pl.DataFrame) -> str:
    """决定一折的训练结果能否被 ``--resume`` 复用的指纹：模型 / 损失 / 训练 / 切分参数、种子、数据范围与裁判层口径。"""
    universe = asdict(params.universe)
    universe["stablecoin_bases"] = sorted(params.universe.stablecoin_bases)  # 集合的顺序不能影响指纹
    payload = {
        "format": CHECKPOINT_FORMAT,
        "seed": params.seed,
        "eval": [params.eval_start, params.eval_end],
        "model": asdict(params.model),
        "loss": asdict(params.loss),
        "train": asdict(params.train),
        "pretrain": asdict(params.pretrain),
        "split": asdict(params.split),
        "sample": asdict(params.sample),
        "aux_horizons": params.aux_horizons,
        "n_symbols_max": params.n_symbols_max,
        "label": asdict(params.label),
        "universe": universe,
        "panel": [panel.height, panel["timestamp"].min(), panel["timestamp"].max(), panel["symbol"].n_unique()],
        "macro": [macro_daily.height, macro_daily["date"].min(), macro_daily["date"].max()],
        "macro_params": [params.macro.start, params.macro.end, params.macro.available_hour_utc, params.macro.z_window_days, params.macro.z_clip],
    }
    def plain(value: Any) -> Any:
        if isinstance(value, (datetime, Path)):
            return str(value)
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return str(value)

    text = json.dumps(payload, sort_keys=True, default=plain, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# 逐折训练
# --------------------------------------------------------------------------------------
@dataclass
class FoldRecord:
    """一折训练与推理的结果（训练信息与评估相位无关）。"""

    fold: sp.Fold
    split: FoldSplit
    oos: pl.DataFrame  # 该折测试窗内、全部评估相位的样本外行（带 fold 与 score 列）
    n_train: int  # 训练截面上 5 个目标齐全的样本数
    best_epoch: int
    epochs_run: int
    valid_rank_ic: float
    pretrain_epochs: int
    pretrain_last_loss: float | None
    pretrain_n_windows: int
    elapsed_sec: float
    peak_vram_mib: float
    resumed: bool
    valid_metric: float | None = None  # 选最优轮所用的验证集指标（TrainParams.val_metric）；v1 的检查点里没有这一项


def _load_checkpoint(path: Path, mark: str, fold_index: int) -> dict[str, Any] | None:
    """读取可复用的检查点；缺失、损坏或格式 / 指纹 / 折号不一致时返回 ``None``（按未完成处理）。"""
    if not path.exists():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 — 读不出来的一律视为不可用
        return None
    ok = (
        isinstance(blob, dict)
        and blob.get("format") == CHECKPOINT_FORMAT
        and blob.get("fingerprint") == mark
        and blob.get("fold") == fold_index
    )
    return blob if ok else None


def _record_from_checkpoint(blob: dict[str, Any], fold: sp.Fold, split: FoldSplit, oos: pl.DataFrame) -> FoldRecord:
    return FoldRecord(
        fold=fold,
        split=split,
        oos=oos,
        n_train=int(blob["n_train"]),
        best_epoch=int(blob["best_epoch"]),
        epochs_run=int(blob["epochs_run"]),
        valid_rank_ic=float(blob["valid_rank_ic"]),
        pretrain_epochs=int(blob["pretrain_epochs"]),
        pretrain_last_loss=blob["pretrain_last_loss"],
        pretrain_n_windows=int(blob["pretrain_n_windows"]),
        elapsed_sec=float(blob["elapsed_sec"]),
        peak_vram_mib=float(blob["peak_vram_mib"]),
        resumed=True,
        valid_metric=blob.get("valid_metric"),
    )


def _source_summary(source: Path | None) -> dict[str, Any] | None:
    """另一个运行的 ``summary.json``（没有或读不出来时为 ``None``）：用来核对指纹与记录来源。"""
    if source is None or not (source / "summary.json").exists():
        return None
    try:
        summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    except ValueError:
        return None
    return summary if isinstance(summary, dict) else None


def _record_from_source(
    source: Path, mark: str, fold: sp.Fold, split: FoldSplit, dataset: PanelDataset, test_sections: np.ndarray, *, save: bool,
    checkpoint: Path, oos_file: Path, con: Console,
) -> FoldRecord:
    """从另一个运行的产物目录读回一折的样本外预测与训练信息（``--reuse-predictions``）。

    检查点的指纹必须与当前配置一致，读回的样本外预测必须与当前数据集在该折测试截面上的成员及其收益列逐元素相同
    （评估相位或数据不同的预测不能复用）；任何一项不满足都报错，不回退去训练。
    """
    source_checkpoint = source / "checkpoints" / f"fold_{fold.index:02d}.pt"
    source_oos = source / "fold_oos" / f"oos_fold_{fold.index:02d}.parquet"
    blob = _load_checkpoint(source_checkpoint, mark, fold.index)
    if blob is None or not source_oos.exists():
        raise ValueError(
            f"--reuse-predictions：无法复用第 {fold.index} 折。{source} 里该折的检查点缺失或损坏，或者它的指纹与当前配置不一致"
            f"（当前 {mark}）。只有模型 / 损失 / 训练 / 切分 / 数据 / 种子完全相同、仅 judge.portfolio 或 judge.cost 不同的配置"
            "之间才能复用样本外预测。"
        )
    oos = pl.read_parquet(source_oos)
    expected = dataset.member_frame(test_sections).sort(["timestamp", "symbol"])
    # 源运行的评估相位可以是当前配置的超集：只取当前折的测试截面上的成员，其余列必须逐元素相同
    picked = (
        oos.join(expected.select("timestamp", "symbol"), on=["timestamp", "symbol"], how="semi").sort(["timestamp", "symbol"])
        if set(expected.columns) <= set(oos.columns)
        else None
    )
    if picked is None or not picked.select(expected.columns).equals(expected):
        raise ValueError(
            f"--reuse-predictions：{source_oos} 的样本外预测与当前数据集在第 {fold.index} 折测试截面上的成员或收益列不一致"
            "（评估相位 offsets 或面板数据不同），不能复用。"
        )
    record = _record_from_checkpoint(blob, fold, split, picked)  # 只保留当前评估相位上的样本外行
    if save:  # 本次的产物目录保持自洽：带上同一份检查点与本次用到的样本外预测，之后对本配置 --resume 仍然可用
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        oos_file.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.resolve() != source_checkpoint.resolve():
            shutil.copyfile(source_checkpoint, checkpoint)
        picked.write_parquet(oos_file)
    con.print(f"    fold {fold.index} 复用 {source} 的样本外预测（指纹一致，未重新训练；最优轮 {record.best_epoch}）")
    return record


def train_fold(
    params: Phase3Params,
    dataset: PanelDataset,
    split: FoldSplit,
    fold: sp.Fold,
    test_sections: np.ndarray,
    dev: torch.device,
    *,
    con: Console | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """一折的完整训练与测试窗打分（**不落盘**）：Stage 1（配置启用时）→ Stage 2 → 对 ``test_sections`` 的全部可交易成员打分。

    训练只接触 ``split`` 里的训练 / 验证截面，测试截面只在最后一步前向里出现。返回 ``(训练信息, 样本外分数)``；
    分数与 ``dataset.flat_members(test_sections)``（按时间升序）同序。正式运行与防泄露测试走的是这同一条代码路径。
    """
    con = con or Console(quiet=True)
    torch.manual_seed(params.seed + fold.index)  # 该折的模型初始化
    model = STFModel(params.model)
    info: dict[str, Any] = {
        "pretrain_epochs": 0,
        "pretrain_last_loss": None,
        "pretrain_n_windows": 0,
        "pretrain_state": None,
        "pretrain_history": None,
        "peak_vram_mib": 0.0,
    }
    if params.pretrain.enabled:
        pool = dataset.pretrain_pool(fold, params.pretrain.stride_hours)
        con.print(f"    fold {fold.index} Stage 1：全市场 Masked Patch 预训练，采样池 {pool.size:,} 个窗口")
        pretrained = pretrain_encoder(
            model,
            dataset,
            pool,
            params=params.pretrain,
            sequences_per_micro_batch=params.train.micro_batch_size * params.n_symbols_max,
            grad_accum_steps=params.train.grad_accum_steps,
            device=dev,
            seed=params.seed + 1_000 * fold.index + 1,
            amp_dtype=params.train.amp_dtype,
            console=con,
        )
        model.load_encoder(pretrained.encoder_state)
        info.update(
            pretrain_epochs=pretrained.epochs,
            pretrain_last_loss=pretrained.history[-1]["loss"],
            pretrain_n_windows=pretrained.n_windows_seen,
            pretrain_state=pretrained.encoder_state,
            pretrain_history=pretrained.history,
            peak_vram_mib=pretrained.peak_vram_mib,
        )
    fit = fit_fold(
        model,
        dataset,
        split,
        fold,
        loss_params=params.loss,
        train_params=params.train,
        device=dev,
        seed=params.seed + fold.index,
        pretrained_encoder=params.pretrain.enabled,
        console=con,
    )
    flat, scores = predict(
        model, dataset, test_sections, device=dev, batch_size=params.train.valid_batch_size, amp_dtype=params.train.amp_dtype
    )
    if flat.size != scores.size:
        raise RuntimeError("样本外打分的数量与成员数量不一致")
    info.update(
        best_epoch=fit.best_epoch,
        epochs_run=fit.epochs_run,
        valid_rank_ic=fit.best_valid_ic,
        valid_metric=fit.best_valid_metric,
        train_history=fit.history,
        model_state=fit.state,
        peak_vram_mib=max(info["peak_vram_mib"], fit.peak_vram_mib),
    )
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return info, scores


def _run_fold(
    params: Phase3Params,
    dataset: PanelDataset,
    fold: sp.Fold,
    oos_sections: np.ndarray,
    dev: torch.device,
    mark: str,
    folders: dict[str, Path],
    *,
    resume: bool,
    con: Console,
    reuse_from: Path | None = None,
    save: bool = True,
) -> FoldRecord:
    """一折：Stage 1（可选）→ Stage 2 → 测试窗推理 → 落盘检查点与样本外预测。

    ``reuse_from`` 给出另一个运行的产物目录时，本目录里没有可续训的已完成折就从这个目录读回样本外预测（不训练）。
    """
    started = time.perf_counter()
    split = dataset.fold_split(fold)
    test_sections = np.intersect1d(split.test, oos_sections)
    checkpoint = folders["checkpoints"] / f"fold_{fold.index:02d}.pt"
    oos_file = folders["fold_oos"] / f"oos_fold_{fold.index:02d}.parquet"
    n_train = int(dataset.mem_valid[dataset.flat_members(split.train)].sum())
    if resume and oos_file.exists() and (blob := _load_checkpoint(checkpoint, mark, fold.index)) is not None:
        con.print(f"    fold {fold.index} 已完成，读回检查点与样本外预测（最优轮 {blob['best_epoch']}）")
        return _record_from_checkpoint(blob, fold, split, pl.read_parquet(oos_file))
    if reuse_from is not None:
        return _record_from_source(
            reuse_from, mark, fold, split, dataset, test_sections, save=save, checkpoint=checkpoint, oos_file=oos_file, con=con
        )
    con.print(
        f"    fold {fold.index}：训练 {fold.train_start:%Y-%m-%d} ~ {fold.train_end:%Y-%m-%d %H:%M}，"
        f"测试 {fold.test_start:%Y-%m-%d} ~ {fold.test_end:%Y-%m-%d}；训练截面 {len(split.train):,}（样本 {n_train:,}），"
        f"验证截面 {len(split.valid):,}，测试截面 {len(split.test):,}"
    )
    info, scores = train_fold(params, dataset, split, fold, test_sections, dev, con=con)
    if info["pretrain_state"] is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"fingerprint": mark, "fold": fold.index, "history": info["pretrain_history"], "encoder_state": info["pretrain_state"]},
            checkpoint.with_name(f"fold_{fold.index:02d}_pretrain.pt"),
        )
    oos = dataset.member_frame(test_sections).with_columns(
        pl.Series("score", scores), pl.lit(fold.index, dtype=pl.Int32).alias("fold")
    )
    record = FoldRecord(
        fold=fold,
        split=split,
        oos=oos,
        n_train=n_train,
        best_epoch=info["best_epoch"],
        epochs_run=info["epochs_run"],
        valid_rank_ic=info["valid_rank_ic"],
        valid_metric=info["valid_metric"],
        pretrain_epochs=info["pretrain_epochs"],
        pretrain_last_loss=info["pretrain_last_loss"],
        pretrain_n_windows=info["pretrain_n_windows"],
        elapsed_sec=time.perf_counter() - started,
        peak_vram_mib=info["peak_vram_mib"],
        resumed=False,
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "fingerprint": mark,
            "fold": fold.index,
            "best_epoch": record.best_epoch,
            "epochs_run": record.epochs_run,
            "valid_rank_ic": record.valid_rank_ic,
            "valid_metric": record.valid_metric,
            "pretrain_epochs": record.pretrain_epochs,
            "pretrain_last_loss": record.pretrain_last_loss,
            "pretrain_n_windows": record.pretrain_n_windows,
            "n_train": record.n_train,
            "elapsed_sec": record.elapsed_sec,
            "peak_vram_mib": record.peak_vram_mib,
            "train_history": info["train_history"],
            "model_state": info["model_state"],
        },
        checkpoint,
    )
    oos_file.parent.mkdir(parents=True, exist_ok=True)
    oos.write_parquet(oos_file)
    con.print(
        f"    fold {fold.index} 完成：最优轮 {record.best_epoch}/{record.epochs_run}，验证 RankIC {record.valid_rank_ic:.4f}，"
        f"验证{VAL_METRIC_LABELS[params.train.val_metric]} {record.valid_metric:.4f}，"
        f"样本外 {oos.height:,} 行，用时 {record.elapsed_sec:.0f}s"
    )
    return record


def fold_table(params: Phase3Params, records: Sequence[FoldRecord], offset_hours: int) -> pl.DataFrame:
    """某个相位上的逐折表：训练信息（与相位无关）+ 该相位测试窗内的样本外 RankIC（价格口径与净收益口径）。"""
    rows = []
    for record in records:
        part = record.oos.filter((pl.col("timestamp").dt.hour() % params.freq_hours) == offset_hours)
        valid = part.filter(pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite())
        price_ic = mt.rank_ic_table(valid)["rank_ic"]
        net_ic = mt.rank_ic_table(valid.with_columns(lb.net_return_expr().alias(NET_RETURN_COL)), target_col=NET_RETURN_COL)["rank_ic"]
        rows.append(
            {
                "fold": record.fold.index,
                "train_start": record.fold.train_start,
                "train_end": record.fold.train_end,
                "test_start": record.fold.test_start,
                "test_end": record.fold.test_end,
                "n_train_sections": len(record.split.train),
                "n_valid_sections": len(record.split.valid),
                "n_train": record.n_train,
                "n_test": part.height,
                "n_test_valid": valid.height,
                "best_epoch": record.best_epoch,
                "epochs_run": record.epochs_run,
                "valid_rank_ic": record.valid_rank_ic,
                "valid_metric": record.valid_metric,
                "pretrain_epochs": record.pretrain_epochs,
                "pretrain_last_loss": record.pretrain_last_loss,
                "pretrain_n_windows": record.pretrain_n_windows,
                "test_rank_ic": float(price_ic.mean()) if price_ic.len() else None,
                "test_net_rank_ic": float(net_ic.mean()) if net_ic.len() else None,
                "elapsed_sec": record.elapsed_sec,
                "peak_vram_mib": record.peak_vram_mib,
                "resumed": record.resumed,
            }
        )
    return pl.DataFrame(rows, schema=FOLD3_SCHEMA, orient="row")


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def phase3_sections(params: Phase3Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> list[Section]:
    """阶段三报告的小节：与阶段一共用的评估小节 + 逐折训练概况 + 同一套验收门槛。"""
    return [
        *evaluation_sections(params, results, per="季度"),
        _training_section(params, results),
        _acceptance_section(params, summary, title=ACCEPTANCE_TITLE),
    ]


def _training_section(params: Phase3Params, results: Sequence[OffsetResult]) -> Section:
    metric = VAL_METRIC_LABELS[params.train.val_metric]
    folds = results[0].wf.folds  # 训练信息与评估相位无关：取第一个相位的折表
    rows = []
    for row in folds.sort("fold").iter_rows(named=True):
        rows.append(
            (
                str(row["fold"]),
                _test_window(row),
                f"{row['train_start']:%Y-%m}",
                f"{row['n_train_sections']:,}",
                f"{row['n_valid_sections']:,}",
                f"{row['n_train']:,}",
                f"{row['best_epoch']} / {row['epochs_run']}",
                _fmt(row["valid_rank_ic"], 4),
                _fmt(row.get("valid_metric"), 4),
                str(row["pretrain_epochs"]) if row["pretrain_epochs"] else "-",
                _fmt(row["pretrain_last_loss"], 4),
                _fmt(row["peak_vram_mib"], 0),
            )
        )
    return Section(
        title=f"逐折训练概况（Stage 2：按验证集{metric}早停；Stage 1：全市场 Masked Patch 预训练）",
        header=("折", "测试窗", "训练起点", "训练截面", "验证截面", "训练样本", "最优轮 / 轮数", "验证 RankIC",
                f"验证{metric}", "Stage 1 轮数", "Stage 1 末轮重建损失", "显存峰值 (MiB)"),
        rows=tuple(rows),
        left=("折", "测试窗", "训练起点"),
        note=f"训练样本 = 训练截面上 5 个目标齐全的 (截面, 合约) 数；验证 RankIC 与验证{metric}都是训练窗尾部 10% 截面上的"
            f"指标（{metric}用来选最优轮，只接触验证截面，不接触测试窗）；显存峰值为 Stage 1 与 Stage 2 的较大者。",
    )


def _target_label(params: Phase3Params) -> str:
    """报告头部的“训练目标”一栏。"""
    if params.sample.target_transform == "rank_norm":
        return "资金费率后净收益 net_fwd_ret 的截面 RankNorm 标签（裁判层 labels）"
    low, high = VOL_SCALED_CLIP
    return (
        "资金费率后净收益 net_fwd_ret 的非对称波动率缩放标签（截面去中位数 ÷ (σ·√h)，截断 "
        f"[{low:g}, +{high:g}]，不做 RankNorm；波动率 / 资金费率两个辅助头仍为截面 RankNorm）"
    )


def _loss_label(params: Phase3Params) -> str:
    loss = params.loss
    weights = " / ".join(f"{w:g}" for w in loss.head_weights)
    if loss.mode == "ic_huber":
        return f"NegPearsonIC + {loss.net_huber_weight:g}·Huber（收益头）与 Huber（辅助头），头权重 {weights}"
    return (
        f"主头为可微 Dollar-Neutral 组合净收益损失（τ = {loss.pnl_tau:g}，方差惩罚 {loss.pnl_var_weight:g}，下行惩罚 "
        f"{loss.pnl_downside_weight:g}，单币净收益截断 [{loss.pnl_ret_clip[0]:g}, +{loss.pnl_ret_clip[1]:g}]）+ "
        f"{loss.net_huber_weight:g}·Huber；8H / 72H 辅助收益头仍为 NegPearsonIC + {loss.net_huber_weight:g}·Huber；头权重 {weights}"
    )


def phase3_markdown(params: Phase3Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> str:
    """阶段三的 Markdown 报告（表格部分与阶段一共用同一套排版）。"""
    model, train, pretrain, split = params.model, params.train, params.pretrain, params.split
    if summary.get("smoke"):
        data_line = "**合成面板（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行"
    stage1 = (
        f"每折 {pretrain.epochs} 轮（步长 {pretrain.stride_hours}h，遮挡 {pretrain.mask_ratio:.0%} 的 Patch）"
        if pretrain.enabled
        else "未启用（纯 Stage 2）"
    )
    reused = summary.get("phase3", {}).get("reused_predictions")
    header = [
        f"# {params.run_name} — 阶段三 Crypto-STF 样本外报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 调仓周期 {params.freq_hours}H，相位 {list(params.offsets)}；评估区间 {params.eval_start:%Y-%m-%d} ~ {params.eval_end:%Y-%m-%d}（UTC）",
        f"- 模型：Crypto-STF（PatchTST 时序编码 {model.n_temporal_layers} 层 + FiLM 宏观调制 + 跨币种自注意力 {model.n_xs_layers} 层 + "
        f"{len(HEADS)} 个多任务头），{summary['phase3']['model']['n_parameters']:,} 个参数；输入 {model.seq_len}h × "
        f"{model.n_features} 通道，Patch {model.patch_len}/{model.stride}（{model.n_patches} 个），d_model {model.d_model}",
        f"- 训练：{split.test_months} 个月一折、共 {results[0].wf.folds.height} 折，扩展窗 {split.train_months} → {split.max_train_months} 个月，"
        f"隔离 {split.embargo_hours}h；训练截面步长 {params.sample.train_stride_hours}h，时间衰减半衰期 "
        f"{params.sample.decay_half_life_days:g} 天；Stage 1 预训练：{stage1}",
        f"- 优化：AdamW lr {train.lr:g}，dropout {model.dropout:g}，weight decay {train.weight_decay:g}，{train.max_epochs} 轮上限、"
        f"耐心 {train.patience}，按验证集{VAL_METRIC_LABELS[train.val_metric]}早停，micro-batch {train.micro_batch_size} × "
        f"累积 {train.grad_accum_steps}，{train.amp_dtype}；设备 {summary['phase3']['device']}",
        f"- 训练目标：{_target_label(params)}；损失：{_loss_label(params)}",
        f"- 组合：{_portfolio_label(params.portfolio)}",
    ]
    if reused:
        header.append(
            f"- 样本外预测复用自 `{reused['source_dir']}`（run_id `{reused['source_run_id'] or '未记录'}`，指纹一致，本次未训练）："
            "逐折的最优轮、验证指标与显存峰值是那次训练的记录，本次只重跑了裁判层的组合、账本与报告。"
        )
    return markdown_report(header, phase3_sections(params, results, summary))


# --------------------------------------------------------------------------------------
# 空头负费率保护用的 funding_last
# --------------------------------------------------------------------------------------
def funding_last_for(panel: pl.DataFrame, rows: pl.DataFrame, btc_symbol: str) -> pl.DataFrame:
    """``rows`` 里出现的每个 ``(timestamp, symbol)`` 上严格截至 t 的 ``funding_last``，返回 ``(timestamp, symbol, funding_last)``。

    与阶段一的空头保护是同一列、同一个实现：一期因子 ``funding_last``（截至 t 最近一次非零结算的资金费率，前向填充）的
    原始值，由 :func:`src.factors.registry.compute_factors` 计算——不是未来的 ``funding_hold``。只在启用
    ``short_min_funding`` 时调用（全面板上算一次约十几秒）。
    """
    wanted = rows.select("timestamp", "symbol").unique()
    return compute_factors(panel, names=[FUNDING_LAST_COL], btc_symbol=btc_symbol).join(
        wanted, on=["timestamp", "symbol"], how="semi"
    )


def attach_funding_last(oos: pl.DataFrame, panel: pl.DataFrame, btc_symbol: str) -> pl.DataFrame:
    """给样本外预测拼上 ``funding_last``（已有这一列时原样返回）。行序不保证，调用方随后须自行排序。"""
    if FUNDING_LAST_COL in oos.columns:
        return oos
    return oos.join(funding_last_for(panel, oos, btc_symbol), on=["timestamp", "symbol"], how="left")


# --------------------------------------------------------------------------------------
# 在已有样本外预测上重放裁判层（零重训）
# --------------------------------------------------------------------------------------
def short_guard_grid(unguarded: Phase3Params, guarded: Phase3Params, *, skip: int) -> list[tuple[str, Phase3Params]]:
    """空头毒区诊断的 4 组设置（docs/PHASE3_V2_SPEC.md 第 3 节）：``skip=0 / skip`` × ``无保护 / 双保护``。

    ``unguarded`` / ``guarded`` 是两次运行各自的参数（双保护的阈值取自启用保护的那份配置），这里只切换 ``short_rank_skip``。
    """
    if skip < 1:
        raise ValueError(f"诊断用的 skip 必须 >= 1（skip=0 就是原来的两组），得到 {skip}")
    return [
        (f"skip=0、{label}", replace(base, portfolio=replace(base.portfolio, short_rank_skip=0)))
        for label, base in (("无保护", unguarded), ("双保护", guarded))
    ] + [
        (f"skip={skip}、{label}", replace(base, portfolio=replace(base.portfolio, short_rank_skip=skip)))
        for label, base in (("无保护", unguarded), ("双保护", guarded))
    ]


def replay_portfolio(
    source: Path, settings: Sequence[tuple[str, Phase3Params]], *, panel: pl.DataFrame | None
) -> list[dict[str, Any]]:
    """在已有运行的样本外预测上重放锁定裁判层的组合与账本（零重训）。

    ``source`` 是某次运行的产物目录（``outputs/<run_id>/``），逐相位读取 ``offset_<h>/oos_predictions.parquet``；
    ``settings`` 是 ``(名称, 参数)`` 的列表，每组用自己的组合与成本。返回每个 (设置, 相位) 一行，指标与正式运行的汇总
    完全同口径（同一个 :func:`src.pipeline.backtest_predictions` 与 :func:`src.pipeline.evaluate`），所以
    “skip=0、无保护”那一组应当逐项等于源运行的汇总。

    启用 ``short_min_funding`` 的设置需要 ``panel``：用来拼接严格截至 t 的 ``funding_last``。
    """
    btc_open_of = (
        (lambda symbol: panel.filter(pl.col("symbol") == symbol).select("timestamp", "open")) if panel is not None else (lambda symbol: None)
    )
    funding: pl.DataFrame | None = None  # 各设置、各相位共用一份 funding_last：覆盖全部相位的样本外 (timestamp, symbol)
    rows: list[dict[str, Any]] = []
    for name, params in settings:
        guarded = params.portfolio.short_min_funding is not None
        btc_open = btc_open_of(params.btc_symbol)
        for offset in params.offsets:
            path = source / f"offset_{offset}" / "oos_predictions.parquet"
            if not path.exists():
                raise FileNotFoundError(f"{path} 不存在：{source} 不是一次完整运行的产物目录，无法重放")
            oos = pl.read_parquet(path)
            if guarded and FUNDING_LAST_COL not in oos.columns:
                if panel is None:
                    raise ValueError("重放启用 short_min_funding 的设置需要面板（用来拼接 funding_last）")
                if funding is None:
                    # 必须按全部相位的键一起算：只按第一个相位的截面算，其余相位一行都拼不上，保护会在那里悄悄失效
                    keys = (
                        pl.concat(
                            pl.read_parquet(source / f"offset_{other}" / "oos_predictions.parquet", columns=["timestamp", "symbol"])
                            for _, other_params in settings
                            for other in other_params.offsets
                        )
                        .unique()
                    )
                    funding = funding_last_for(panel, keys, params.btc_symbol)
                    if funding.height != keys.height:
                        raise ValueError(
                            f"样本外预测里有 {keys.height - funding.height} 个 (timestamp, symbol) 在面板中找不到，无法拼接 funding_last"
                        )
                oos = oos.join(funding, on=["timestamp", "symbol"], how="left")
            oos = oos.select(*OOS_COLUMNS, *([FUNDING_LAST_COL] if guarded else [])).sort(["timestamp", "symbol"])
            targets, backtest = backtest_predictions(oos, params, offset)
            metrics, _, _ = evaluate(oos, targets, backtest, params, btc_open=btc_open)
            rows.append(
                {
                    "setting": name,
                    "offset_hours": offset,
                    "short_rank_skip": params.portfolio.short_rank_skip,
                    "short_min_funding": params.portfolio.short_min_funding,
                    "short_max_vol_rank": params.portfolio.short_max_vol_rank,
                    "metrics": metrics,
                }
            )
    return rows


DIAGNOSTIC_RUNS: tuple[str, str] = ("p35_stf_pnl_loss", "p35_stf_pnl_guarded")  # 空头毒区诊断复用的两次运行：无保护 / 双保护
DIAGNOSTIC_SKIP = 5  # 诊断里“跳过底部极值”的 skip（docs/PHASE3_V2_SPEC.md 第 3 节）


def short_guard_diagnostic(
    reports_dir: Path,
    outputs_dir: Path,
    *,
    skip: int = DIAGNOSTIC_SKIP,
    source: str = DIAGNOSTIC_RUNS[0],
    guarded: str = DIAGNOSTIC_RUNS[1],
    panel: pl.DataFrame | None = None,
    panel_dir: Path | None = None,
) -> dict[str, Any]:
    """空头毒区诊断：在 ``source``（P3.5-Run2）的样本外预测上重放 ``skip=0 / skip`` × ``无保护 / 双保护`` 四组组合层设置。

    两份配置取自两次运行各自入库的 ``config_snapshot.yaml`` 里的 ``config``（运行时实际读取的原始配置），所以阈值与正式
    运行完全一致，``skip=0`` 的两组就是这两次运行本身。``panel`` 缺省从 ``panel_dir``（再缺省是配置里的 ``data.panel_dir``）
    读取：启用 ``short_min_funding`` 的设置要拼接 ``funding_last``。返回 ``{"source_run_id", "skip", "rows"}``，
    ``rows`` 见 :func:`replay_portfolio`。
    """
    params = {}
    for run_id in (source, guarded):
        path = Path(reports_dir) / run_id / "config_snapshot.yaml"
        if not path.exists():
            raise FileNotFoundError(f"缺少 {path}：空头毒区诊断要用 {source} / {guarded} 两次运行入库的配置快照")
        cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("config")
        if not cfg:
            raise ValueError(f"{path} 里没有 config 段，无法还原 {run_id} 的配置")
        params[run_id] = load_phase3_params(cfg, run_id=run_id)
    unguarded, protected = params[source], params[guarded]
    if panel is None:
        panel = read_panel(panel_dir or unguarded.panel_dir, end=unguarded.eval_end)
    rows = replay_portfolio(Path(outputs_dir) / source, short_guard_grid(unguarded, protected, skip=skip), panel=panel)
    return {"source_run_id": source, "skip": skip, "rows": rows}


# --------------------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------------------
def save_phase3_outputs(
    params: Phase3Params, results: Sequence[OffsetResult], summary: dict[str, Any], cfg: dict[str, Any]
) -> Path:
    """把汇总与各相位的明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    out_dir = params.output_dir / params.run_id
    # 汇总副本写进 outputs/，但快照仍按真实的 params 渲染：两处的三个汇总文件逐字节相同（与阶段一相同）
    save_report(params, results, summary, cfg, render=phase3_markdown, folder=out_dir)
    pl.concat(
        [r.wf.folds.with_columns(pl.lit(r.offset_hours, dtype=pl.Int32).alias("offset_hours")) for r in results], how="vertical"
    ).write_csv(out_dir / "folds.csv")
    ppy = mt.periods_per_year(params.freq_hours)
    for r in results:
        folder = out_dir / f"offset_{r.offset_hours}"
        folder.mkdir(exist_ok=True)
        r.wf.oos.write_parquet(folder / "oos_predictions.parquet")
        r.backtest.ledger.write_csv(folder / "ledger.csv")
        nav_frame(r.backtest).write_csv(folder / "nav.csv")
        r.targets.weights.write_csv(folder / "portfolio_weights.csv")
        r.targets.log.write_csv(folder / "portfolio_log.csv")
        if r.targets.rank_scores is not None:  # 仅启用信号平滑 / 空头保护时有
            r.targets.rank_scores.write_csv(folder / "rank_scores.csv")
        r.quantiles.write_csv(folder / "quantile_returns.csv")
        mt.quantile_summary(r.quantiles, ppy).write_csv(folder / "quantile_summary.csv")
        r.stress.write_csv(folder / "stress_test.csv")
        r.yearly.write_csv(folder / "yearly.csv")
    return out_dir


# --------------------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------------------
def run_phase3(
    cfg: dict[str, Any],
    *,
    offsets: Sequence[int] | None = None,
    run_id: str | None = None,
    panel: pl.DataFrame | None = None,
    macro_daily: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    resume: bool = False,
    device: str = "auto",
    proxy: str | None = None,
    console: Console | None = None,
    reuse_predictions: str | Path | None = None,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（阶段一共用的结构 + ``phase3`` 一节）。

    Args:
        cfg: ``configs/p3_*.yaml`` 读出的配置。
        offsets: 覆盖配置里的评估相位（如 ``[0, 12]``）。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        panel / macro_daily: 直接给入面板与宏观日线（测试用）；缺省从本地读取。
        smoke: 冒烟模式——合成面板与合成宏观日线、缩小配置跑通全流程，评估区间取面板的时间范围。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入 ``reports/<run_id>/``，
            冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        resume: 续训——指纹一致的已完成折读回检查点与样本外预测，不重新训练（需要 ``save=True``）。
        device: ``auto`` / ``cpu`` / ``cuda`` / ``cuda:0``。
        proxy: 拉取宏观数据用的代理（仅影响 ``macro.proxy`` 配置项的取值；训练只读本地文件）。
        reuse_predictions: 另一次运行的产物目录（``outputs/<run_id>/``）。给出时各折直接读回它的样本外预测，不训练，
            只重跑裁判层的组合、账本与报告；指纹或样本外成员与当前配置 / 数据不一致时报错。
    """
    con = console or make_console()
    started = time.perf_counter()
    params = load_phase3_params(cfg, offsets=offsets, run_id=run_id, smoke=smoke, proxy=proxy)
    dev = setup_runtime(device, params.seed)
    reuse_from = Path(reuse_predictions).resolve() if reuse_predictions is not None else None
    panel_passed = panel is not None
    if smoke:
        if panel is None:
            panel = make_synthetic_panel(n_symbols=SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
        params = replace(params, eval_start=panel["timestamp"].min(), eval_end=panel["timestamp"].max())
        macro_params = replace(
            params.macro,
            start=min(params.macro.start, (params.eval_start - timedelta(days=SMOKE_MACRO_WARMUP_DAYS)).date()),
            end=max(params.macro.end, params.eval_end.date()),
        )
        if macro_daily is None:
            macro_daily = add_macro_states(make_synthetic_macro(macro_params, seed=params.seed), macro_params)
    else:
        if panel is None:
            con.print("[1/6] 读取面板 ...")
            panel = read_panel(params.panel_dir, end=params.eval_end)
        if macro_daily is None:
            macro_daily = load_macro_daily(params.macro)
    params = fit_eval_window(panel, params)  # 末尾让出一个标签区间，保证最后的截面有平仓价与持仓期资金费率
    if params.eval_end < params.eval_start:
        raise RuntimeError("面板时间范围不足以覆盖评估区间（data.start ~ data.end）")
    con.print(
        f"[1/6] 数据就绪：面板 {panel.height:,} 行、{panel['symbol'].n_unique()} 个合约，"
        f"{panel['timestamp'].min():%Y-%m-%d %H:%M} ~ {panel['timestamp'].max():%Y-%m-%d %H:%M} UTC；"
        f"宏观日线 {macro_daily.height:,} 行；设备 {dev}"
        + ("（合成面板）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print("[2/6] 构建内存常驻数据集（10 通道序列、裁判层币池与标签、季度扩展滚动切分）...")
    dataset = PanelDataset.build(
        panel,
        universe=params.universe,
        label=params.label,
        macro_daily=macro_daily,
        seq_len=params.model.seq_len,
        split=params.split,
        sample=params.sample,
        aux_horizons=params.aux_horizons,
        btc_symbol=params.btc_symbol,
        eval_start=params.eval_start,
        eval_end=params.eval_end,
        console=con,
    )
    folds = dataset.folds[: params.max_folds] if params.max_folds else dataset.folds
    oos_sections = np.unique(np.concatenate([dataset.sections_at(offset, params.freq_hours) for offset in params.offsets]))
    mark = fingerprint(params, panel, macro_daily)
    source_summary = _source_summary(reuse_from)
    recorded = ((source_summary or {}).get("phase3") or {}).get("fingerprint")
    if reuse_from is not None and recorded is not None and recorded != mark:
        raise ValueError(  # 在创建任何目录之前拒绝：不会留下半截产物
            f"--reuse-predictions：{reuse_from} 的指纹 {recorded} 与当前配置的指纹 {mark} 不一致。"
            "只有模型 / 损失 / 训练 / 切分 / 数据 / 种子完全相同、仅 judge.portfolio 或 judge.cost 不同的配置之间才能复用。"
        )
    out_dir = params.output_dir / params.run_id
    folders = {"root": out_dir, "checkpoints": out_dir / "checkpoints", "fold_oos": out_dir / "fold_oos"}
    if save:
        folders["checkpoints"].mkdir(parents=True, exist_ok=True)
        folders["fold_oos"].mkdir(parents=True, exist_ok=True)

    con.print(
        f"[3/6] 复用 {reuse_from} 的样本外预测（共 {len(folds)} 折；指纹一致，不重新训练）..."
        if reuse_from is not None
        else f"[3/6] 逐折训练与推理（共 {len(folds)} 折；Stage 1 预训练{'启用' if params.pretrain.enabled else '未启用'}）..."
    )
    records = [
        _run_fold(
            params, dataset, fold, oos_sections, dev, mark, folders, resume=resume and save, con=con, reuse_from=reuse_from, save=save
        )
        for fold in folds
    ]

    con.print("[4/6] 裁判层评估：Top-K 多空 + 信号 EMA + 资金费率账本 + 四档成本压力测试 ...")
    btc_open = panel.filter(pl.col("symbol") == params.btc_symbol).select("timestamp", "open")
    all_oos = pl.concat([record.oos for record in records], how="vertical")
    guarded = params.portfolio.short_min_funding is not None
    if guarded and FUNDING_LAST_COL not in all_oos.columns:
        # 空头负费率保护要把严格截至 t 的 funding_last 带进组合层（与阶段一同一实现；绝不能换成未来的 funding_hold）
        con.print("    空头负费率保护：给样本外预测拼接严格截至 t 的 funding_last（一期因子的原始值）...")
        all_oos = attach_funding_last(all_oos, panel, params.btc_symbol)
    oos_columns = [*OOS_COLUMNS, *([FUNDING_LAST_COL] if guarded else [])]
    results: list[OffsetResult] = []
    for offset in params.offsets:
        started_offset = time.perf_counter()
        oos = (
            all_oos.filter((pl.col("timestamp").dt.hour() % params.freq_hours) == offset)
            .select(oos_columns)
            .sort(["timestamp", "symbol"])
        )
        targets, backtest = backtest_predictions(oos, params, offset)
        metrics, quantiles, stress = evaluate(oos, targets, backtest, params, btc_open=btc_open)
        results.append(
            OffsetResult(
                offset_hours=offset,
                n_samples=int(oos.height),
                wf=WalkForwardResult(oos=oos, folds=fold_table(params, records, offset), feature_importance=pl.DataFrame()),
                targets=targets,
                backtest=backtest,
                metrics=metrics,
                quantiles=quantiles,
                stress=stress,
                factor_ic=pl.DataFrame(),  # 深度模型没有单因子 IC 表
                yearly=yearly_table(backtest.ledger, params.cost.fee_one_way),
                elapsed_sec=time.perf_counter() - started_offset,
            )
        )

    con.print("[5/6] 汇总 ...")
    source = "synthetic" if smoke else (f"调用方传入的内存面板（{panel.height:,} 行）" if panel_passed else str(params.panel_dir))
    data_info = {
        "source": source,
        "n_rows": int(panel.height),
        "n_symbols": int(panel["symbol"].n_unique()),
        "start": panel["timestamp"].min(),
        "end": panel["timestamp"].max(),
    }
    summary = build_summary(params, results, data_info)
    elapsed = time.perf_counter() - started
    summary["phase3"] = {
        "model": {**asdict(params.model), "n_parameters": int(STFModel(params.model).n_parameters)},
        "loss": asdict(params.loss),
        "train": asdict(params.train),
        "pretrain": asdict(params.pretrain),
        "split": asdict(params.split),
        "sample": asdict(params.sample),
        "aux_horizons": list(params.aux_horizons),
        "n_symbols_max": params.n_symbols_max,
        "dataset": dataset.describe(),
        "macro": {
            "n_days": int(macro_daily.height),
            "first_date": macro_daily["date"].min(),
            "last_date": macro_daily["date"].max(),
            "available_hour_utc": params.macro.available_hour_utc,
            "z_window_days": params.macro.z_window_days,
            "z_clip": params.macro.z_clip,
        },
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "",
        "torch_version": torch.__version__,
        "deterministic_attention": True,
        "fingerprint": mark,
        "n_folds": len(folds),
        "n_folds_trained": sum(not record.resumed for record in records),  # 本次进程里真正训练过的折数（续训 / 复用时小于 n_folds）
        "reused_predictions": (
            {
                "source_dir": str(reuse_from),
                "source_run_id": (source_summary or {}).get("run_id"),
                "source_fingerprint": mark,  # 与当前配置一致（不一致时早已报错）
            }
            if reuse_from is not None
            else None
        ),
        "peak_vram_mib": max(record.peak_vram_mib for record in records),
        "elapsed_sec": elapsed,
    }
    trained = summary["phase3"]["n_folds_trained"]
    con.print(
        f"[6/6] 完成，总用时 {elapsed / 60:.1f} 分钟（本次训练 {trained}/{len(folds)} 折）"
        + (f"，显存峰值 {summary['phase3']['peak_vram_mib']:.0f} MiB" if dev.type == "cuda" and trained else "")
    )
    for section in phase3_sections(params, results, summary):
        con.print(_rich_table(section))
        for sub in section.subtables:
            if sub.rows:
                con.print(_rich_table(sub))

    if save:
        out_dir = save_phase3_outputs(params, results, summary, cfg)
        report_dir = None if smoke else save_report(params, results, summary, cfg, render=phase3_markdown)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        # 两处都写完之后再记录路径，保证入库的 summary.json 与 outputs/ 里的逐字节相同
        summary["output_dir"] = str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = str(report_dir)
    return summary
