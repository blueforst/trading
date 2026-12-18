"""【Q1_GUARD 只读前瞻模拟盘 · AI 冻结权重】``A3`` 的 9 个 LightGBM 种子在 ``<= 2026-11-30 23:00 UTC`` 的历史上一次性训练并冻结，
前瞻只做推理（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 3 节第 2 条）。

冻结（``--freeze-models``，只做一次）
------------------------------------
* 模型、特征、币池、标签与超参全部取自 ``configs/joint/p12b_quad_q1_guard.yaml`` 的 ``ai`` 段（``A3`` 的 28 维表格特征、成熟 Top-20 币池、
  ``cs_residual`` 标签、LightGBM Huber 与锁定的超参、9 个种子与 3×3 集成分组），训练函数就是 AI 线自己的
  :func:`src.indep_ai.models_tree.fit_predict_lgbm`（同一套代码路径，不另写一份）；
* 窗口是 ``A3`` 的「最后一个有效训练折」：拟合段 ``[fit_start, 2026-10-31 00:00]``、内部验证段是最后 30 天、两段之间留 24 小时隔离带；
  读入的 K 线右端是封存起点前最后一小时（``2026-11-30 23:00 UTC``），所以验证段里标签右端越过它的样本自然没有标签、不参与早停——
  **没有任何一行 ``2026-12-01`` 及之后的数据进入训练或早停**；
* 每个种子按 LightGBM 文本格式落盘并登记 SHA-256；``manifest.json`` 记 ``train_end_utc``、配置与模型文件的哈希、``git_commit``。
  ``manifest.json`` 已存在即拒绝覆盖（确需重做须研发团队确认后先移走旧目录）。

推理（每次运行）
----------------
:func:`load_frozen` 先校验 ``train_end_utc < 封存起点``、封存起点与本次运行一致、配置哈希与当前配置一致、每个模型文件的哈希一致，
任何一项不符都拒绝启动；随后 :func:`paper_ai_inputs` 用同一套特征函数在前瞻窗口上造样本，只对入窗样本打分，再按集成组做原始预测等权平均。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config import FORWARD_SEALED_FROM, REPO_ROOT, UTC, assert_sealed
from ..data.panel_builder import read_panel
from ..indep_ai import backtester as bt
from ..indep_ai import dataset as ds
from ..indep_ai import models_tree as tr
from ..indep_ai import pipeline as ai
from ..indep_ai import universe as un
from ..joint import quad_pipeline as qd

HOUR = timedelta(hours=1)
MANIFEST = "manifest.json"
SOURCE_CONFIG = "configs/joint/p12b_quad_q1_guard.yaml"  # 策略与 AI 线常数的唯一来源


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: Any) -> str:
    """配置段的规范串（键排序、中文原样、日期时间转 ISO 串）：配置哈希与落盘都用它。"""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=lambda item: item.isoformat() if hasattr(item, "isoformat") else str(item))


def git_commit(root: Path | None = None) -> str:
    """当前检出的提交哈希：直接读 ``.git``（目录，或 worktree / 子模块里指向 gitdir 的文件），不调用外部命令。读不到时返回 ``unknown``。"""
    base = root or REPO_ROOT
    try:
        dot = base / ".git"
        if dot.is_file():
            line = next((text[7:].strip() for text in dot.read_text(encoding="utf-8").splitlines() if text.startswith("gitdir:")), "")
            target = Path(line)
            dot = target if target.is_absolute() else base / target
        head = (dot / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:].strip()
        if (dot / ref).is_file():
            return (dot / ref).read_text(encoding="utf-8").strip()
        packed = dot / "packed-refs"
        if packed.is_file():
            for text in packed.read_text(encoding="utf-8").splitlines():
                if text.endswith(" " + ref) and not text.startswith("^"):
                    return text.split()[0]
    except OSError:
        pass
    return "unknown"


def ai_settings(cfg: dict[str, Any]) -> tuple[ai.AiParams, dict[str, Any]]:
    """联合配置的 ``ai`` 段 → AI 线参数（去掉联合层专有的 ``enabled / reuse_preds / execution_delay_hours``）。"""
    section = cfg["ai"]
    keys = {key: value for key, value in section.items() if key not in qd.AI_SECTION_KEYS}
    return ai.load_params(keys, run_id="paper_ai"), keys


@dataclass(frozen=True)
class FreezePlan:
    """冻结训练的全部口径：AI 线参数（面板右端压到封存起点前一小时）、最后一个有效训练折、用到的配置段与封存起点。"""

    settings: ai.AiParams
    fold: ds.Fold
    config: dict[str, Any]
    sealed_from: datetime

    @property
    def train_end_utc(self) -> datetime:
        """最后读入的 K 线开盘时刻：封存起点前一小时。"""
        return self.settings.data_end


def freeze_plan(cfg: dict[str, Any], *, sealed_from: datetime = FORWARD_SEALED_FROM) -> FreezePlan:
    """``A3`` 的最后一个有效训练折：验证段是封存起点之前最后 30 天，拟合段到 ``验证段起点 − 24h``，拟合段起点与验证 / 隔离天数
    沿用配置。测试段从封存起点起，只用到它的结构（折里不读封存之后的数据）。"""
    settings, config = ai_settings(cfg)
    if settings.model_kind != tr.LGBM:
        raise ValueError(f"模拟盘的 AI 腿只支持 A3 的 LightGBM 线，得到 {settings.model_kind!r}")
    if settings.ensemble_groups is None:
        raise ValueError("模拟盘的 AI 腿按 A3 的 3×3 集成分组推理，配置里必须给出 run.ensemble_groups")
    panel_end = min(settings.data_end, sealed_from - HOUR)
    settings = dataclasses.replace(settings, data_end=panel_end, sealed_from=sealed_from)
    purge = timedelta(hours=settings.folds.purge_hours)
    val_start = sealed_from - timedelta(days=settings.folds.val_days)
    fold = ds.Fold(
        index=0, test_start=sealed_from, test_end=sealed_from, val_start=val_start, val_end=sealed_from - purge,
        fit_start=settings.folds.fit_start, fit_end=val_start - purge,
    )
    if fold.fit_start > fold.fit_end:
        raise ValueError("拟合段为空：fit_start 晚于拟合段终点")
    return FreezePlan(settings=settings, fold=fold, config=config, sealed_from=sealed_from)


def _split_rows(table: ds.SampleTable, dense: un.DensePanel, low: datetime, high: datetime) -> np.ndarray:
    """``[low, high]`` 内入窗且训练目标有效的样本行（与 :func:`src.indep_ai.dataset.split_indices` 同一口径）。"""
    first, last = dense.hour_index(low), dense.hour_index(high)
    return np.flatnonzero((table.hour_idx >= first) & (table.hour_idx <= last) & table.eligible & np.isfinite(table.y_fit))


def train_and_freeze(plan: FreezePlan, model_dir: Path, *, log: Any = print, smoke_model: Any = None) -> dict[str, Any]:
    """一次性训练 9 个种子并冻结到 ``model_dir``（文本模型 + ``manifest.json``）；manifest 已存在即拒绝覆盖。

    ``smoke_model`` 只给冒烟测试用：替换 LightGBM 超参（缩短训练），其余流程相同。
    """
    manifest_path = model_dir / MANIFEST
    if manifest_path.exists():
        raise FileExistsError(f"{manifest_path} 已存在：冻结只做一次，确需重做须研发团队确认后先移走旧目录")
    params, fold = plan.settings, plan.fold
    if params.sealed_from != plan.sealed_from:
        raise ValueError("冻结计划的封存起点与 AI 线参数里的不一致")
    panel = read_panel(params.panel_dir, start=params.data_start, end=params.data_end, columns=list(un.DENSE_COLUMNS))
    assert_sealed(panel, plan.sealed_from, "冻结训练面板")
    dense = un.build_dense(panel, params.data_start, params.data_end)
    pools = un.monthly_pools(dense, fold.fit_start, fold.val_end, params.universe).pools
    table = ds.build_samples(dense, pools, fold.fit_start, fold.val_end, params.window)
    fit = _split_rows(table, dense, fold.fit_start, fold.fit_end)
    val = _split_rows(table, dense, fold.val_start, fold.val_end)
    if not fit.size or not val.size:
        raise ValueError(f"冻结训练的样本为空：拟合 {fit.size} 行、验证 {val.size} 行")
    horizon = dense.time_of(int(table.hour_idx[val].max())) + timedelta(hours=params.window.hold_hours)
    if horizon > dense.time_of(dense.n_hours - 1) or horizon > plan.sealed_from:
        raise RuntimeError(f"验证样本的标签右端 {horizon.isoformat()} 越过了封存起点，冻结被破坏")
    model_dir.mkdir(parents=True, exist_ok=True)
    spec = smoke_model if smoke_model is not None else params.model_params
    models: dict[str, Any] = {}
    for seed in params.seeds:
        result = tr.fit_predict_lgbm(
            table.tab, table.y_fit, fit, val, val, spec, seed, label_clip=params.window.label_clip, return_model=True
        )  # 测试段传验证段只为拿到拟合后的模型：这份预测不落盘、不使用
        assert result.model is not None
        target = model_dir / f"lgbm_seed{seed}.txt"
        result.model.booster_.save_model(str(target))
        models[str(seed)] = {
            "file": target.name, "sha256": sha256_file(target), "best_iteration": int(result.info["best_epoch"]),
            "n_estimators": int(result.info["n_epochs"]), "val_loss": float(result.info["val_loss"]),
        }
        log(f"[freeze] seed {seed}：最佳提升轮 {result.info['best_epoch']}，{result.info['seconds']:.1f} 秒 → {target.name}")
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "git_commit": git_commit(),
        "sealed_from": plan.sealed_from.isoformat(), "train_end_utc": plan.train_end_utc.isoformat(),
        "label_horizon_end_utc": horizon.isoformat(), "panel_start_utc": params.data_start.isoformat(),
        "source_config": SOURCE_CONFIG, "source_config_sha256": sha256_file(REPO_ROOT / SOURCE_CONFIG),
        "config": plan.config, "config_sha256": sha256_text(canonical(plan.config)),
        "smoke": smoke_model is not None,
        "fold": ds.fold_row(fold), "fit": {"n_rows": int(fit.size)}, "val": {"n_rows": int(val.size)},
        "table_features": list(ds.TABLE_FEATURES), "model_params": dataclasses.asdict(spec),
        "seeds": list(params.seeds), "ensemble_groups": [list(group) for group in params.ensemble_groups], "models": models,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    log(
        f"[freeze] {len(models)} 个种子已冻结：拟合 {fit.size:,} 行 / 验证 {val.size:,} 行，训练数据右端 {plan.train_end_utc.isoformat()}"
        f"（标签右端 {horizon.isoformat()}），早于封存起点 {plan.sealed_from.isoformat()}"
    )
    return manifest


@dataclass(frozen=True)
class Frozen:
    """通过校验的冻结模型：清单、``{种子: (Booster, 最佳提升轮)}``、AI 线参数与集成分组。"""

    manifest: dict[str, Any]
    models: dict[int, tuple[Any, int]]
    settings: ai.AiParams
    groups: tuple[tuple[int, ...], ...]

    @property
    def sealed_from(self) -> datetime:
        return datetime.fromisoformat(self.manifest["sealed_from"])

    @property
    def train_end_utc(self) -> datetime:
        return datetime.fromisoformat(self.manifest["train_end_utc"])


def load_frozen(model_dir: Path, cfg: dict[str, Any], *, sealed_from: datetime = FORWARD_SEALED_FROM, smoke: bool = False) -> Frozen:
    """读取并校验冻结模型：训练数据右端严格早于封存起点、封存起点与本次运行一致、配置哈希与当前配置一致、模型文件哈希一致。

    任何一项不符都 ``ValueError``（带具体原因），拒绝启动。冒烟模式允许读取冒烟冻结的模型，正式运行拒绝冒烟模型。
    """
    manifest_path = model_dir / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"未找到 {manifest_path}：请先运行 --freeze-models 一次性冻结 A3 的 9 个种子")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("smoke", False) != smoke:
        raise ValueError("冻结模型的冒烟标记与本次运行不一致：冒烟模型不能用于正式前瞻，正式模型也不能用于冒烟")
    if manifest["sealed_from"] != sealed_from.isoformat():
        raise ValueError(f"冻结模型的封存起点 {manifest['sealed_from']} 与本次运行的 {sealed_from.isoformat()} 不一致，拒绝启动")
    train_end = datetime.fromisoformat(manifest["train_end_utc"])
    if train_end >= sealed_from:
        raise ValueError(f"冻结模型的训练数据右端 {train_end.isoformat()} 不早于封存起点 {sealed_from.isoformat()}，拒绝启动")
    if datetime.fromisoformat(manifest["label_horizon_end_utc"]) > sealed_from:
        raise ValueError(f"冻结模型的标签右端 {manifest['label_horizon_end_utc']} 越过封存起点，拒绝启动")
    _, config = ai_settings(cfg)
    if sha256_text(canonical(config)) != manifest["config_sha256"]:
        raise ValueError("当前 AI 线配置与冻结时的配置不一致（模型、特征、币池、标签或超参变过），拒绝启动")
    if sha256_file(REPO_ROOT / SOURCE_CONFIG) != manifest["source_config_sha256"]:
        raise ValueError(f"{SOURCE_CONFIG} 自冻结之后有过改动，拒绝启动")
    from lightgbm import (
        Booster,  # 惰性导入：未装可选依赖时本模块的冻结 / 校验部分仍可用
    )

    if set(manifest["models"]) != {str(seed) for seed in manifest["seeds"]}:
        raise ValueError("冻结清单里的模型文件与种子清单对不上")
    models: dict[int, tuple[Any, int]] = {}
    for seed, info in manifest["models"].items():
        target = model_dir / info["file"]
        if not target.exists() or sha256_file(target) != info["sha256"]:
            raise ValueError(f"模型文件 {info['file']} 缺失或哈希与冻结清单不一致，拒绝启动")
        models[int(seed)] = (Booster(model_file=str(target)), int(info["best_iteration"]))
    settings, _ = ai_settings(cfg)
    return Frozen(
        manifest=manifest, models=models, settings=settings, groups=tuple(tuple(int(seed) for seed in group) for group in manifest["ensemble_groups"])
    )


def paper_ai_inputs(frozen: Frozen, perp: pl.DataFrame, *, panel_start: datetime, first: datetime, last: datetime) -> qd.AiInputs:
    """前瞻窗口 ``[first, last]`` 上的 AI 腿输入：同一套月度币池与特征函数 → 只对入窗样本用冻结模型打分 → 按集成组做原始预测等权平均。

    样本的输入窗口是 ``[t − 168h, t − 1h]``（与训练时完全相同），``panel_start`` 起的行情足够铺满最早一个决策时点的窗口。
    """
    settings = dataclasses.replace(
        frozen.settings, data_start=panel_start, data_end=last, sealed_from=None
    )  # 前瞻推理读的就是封存之后的数据：这里不做开发池封存断言
    dense = un.build_dense(perp, panel_start, last)
    pools = un.monthly_pools(dense, first, last, settings.universe).pools
    table = ds.build_samples(dense, pools, first, last, settings.window)
    rows = np.flatnonzero(table.eligible)
    if not rows.size:
        raise ValueError(f"前瞻窗口 [{first.isoformat()}, {last.isoformat()}] 上没有任何入窗样本，AI 腿无法推理")
    members = {}
    for seed, (booster, iteration) in frozen.models.items():
        members[seed] = {
            "rows": rows, "pred": np.asarray(booster.predict(table.tab[rows], num_iteration=iteration), dtype=np.float64),
            "fold_ids": np.zeros(rows.size, dtype=np.int32), "training": [], "source": "frozen_models",
        }
    predictions, groups = {}, []
    for rep, group in zip(settings.repetitions, settings.ensemble_groups, strict=True):
        ensemble = ai.ensemble_predictions(table, [members[seed] for seed in group], seeds=group)
        picked = np.asarray(ensemble["rows"])
        predictions[rep] = bt.Predictions(table.hour_idx[picked], table.symbol_idx[picked], ensemble["pred"], table.sigma_day[picked])
        groups.append({
            "id": rep, "seeds": list(group), "n_predictions": int(picked.size),
            "members": [{"seed": seed, "source": "frozen_models"} for seed in group],
        })
    info = {"n_symbols": int(dense.n_symbols), "n_hours": int(dense.n_hours), "n_rows": int(perp.height), "n_eligible": int(rows.size)}
    return qd.AiInputs(
        dense=dense, pools=pools, predictions=predictions, groups=groups, provenance=None, info=info, params=settings
    )


def feature_skew_check(frozen: Frozen, train_perp: pl.DataFrame, paper_perp: pl.DataFrame, *, days: int = 7) -> dict[str, Any]:
    """训练 / 推理特征一致性体检：封存起点之前最后 ``days`` 天的决策时点上，用训练面板与模拟盘面板各算一遍 28 维特征，
    同一 ``(决策时点, 合约)`` 的入窗资格必须一致、特征逐值相等（浮点尾差以内）。

    两侧各按自己真实的面板起点建稠密面板（训练面板从配置的 ``data.start`` 起，模拟盘面板从预热起点起）：上市天数与月度币池因此各算各的，
    起点不同带来的入窗资格差异会在这里暴露出来。
    """
    settings, seal = frozen.settings, frozen.sealed_from
    last = seal - timedelta(days=1)  # 决策时点不晚于封存前一天的 00:00：输入窗口整体落在封存之前
    first = last - timedelta(days=days)
    tables = []
    for frame in (train_perp, paper_perp):
        low = frame["timestamp"].min()
        dense = un.build_dense(frame.filter(pl.col("timestamp") <= seal - HOUR), low, seal - HOUR)
        pools = un.monthly_pools(dense, first, last, settings.universe).pools
        tables.append((dense, ds.build_samples(dense, pools, first, last, settings.window)))
    (dense_a, a), (dense_b, b) = tables
    # 键用决策的绝对时刻：两侧稠密面板的起点不同（训练面板从 data.start 起、模拟盘面板从预热起点起），hour_idx 各算各的、不能直接比
    def stamp(dense: Any, table: Any) -> list[datetime]:
        return [dense.start + int(h) * HOUR for h in table.hour_idx]

    key = lambda dense, table: {(s, dense.symbols[j]) for s, j in zip(stamp(dense, table), table.symbol_idx, strict=True)}
    keys_a, keys_b = key(dense_a, a), key(dense_b, b)
    common = keys_a & keys_b
    index_a = {(s, dense_a.symbols[j]): i for i, (s, j) in enumerate(zip(stamp(dense_a, a), a.symbol_idx, strict=True))}
    index_b = {(s, dense_b.symbols[j]): i for i, (s, j) in enumerate(zip(stamp(dense_b, b), b.symbol_idx, strict=True))}
    rows_a = np.array([index_a[k] for k in sorted(common)], dtype=np.int64)
    rows_b = np.array([index_b[k] for k in sorted(common)], dtype=np.int64)
    gap = np.abs(a.tab[rows_a] - b.tab[rows_b]) if common else np.zeros((1, 1))  # NaN − NaN 仍是 NaN：由下面的有限掩码与缺失模式计数分别处理
    finite = np.isfinite(gap)
    return {
        "n_days": days, "window": [first.isoformat(), last.isoformat()], "n_pairs_train": len(keys_a), "n_pairs_paper": len(keys_b),
        "n_pairs_common": len(common),
        "n_only_train": len(keys_a - keys_b), "n_only_paper": len(keys_b - keys_a),
        "n_eligibility_mismatch": int((a.eligible[rows_a] != b.eligible[rows_b]).sum()) if common else None,
        "max_abs_feature_gap": float(gap[finite].max()) if finite.any() else 0.0,
        "n_nan_pattern_mismatch": int((np.isnan(a.tab[rows_a]) != np.isnan(b.tab[rows_b])).sum()) if common else None,
    }


__all__ = [
    "MANIFEST",
    "SOURCE_CONFIG",
    "FreezePlan",
    "Frozen",
    "ai_settings",
    "canonical",
    "feature_skew_check",
    "freeze_plan",
    "git_commit",
    "load_frozen",
    "paper_ai_inputs",
    "sha256_file",
    "sha256_text",
    "train_and_freeze",
]
